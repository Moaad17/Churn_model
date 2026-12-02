import pandas as pd

from src import prepare_monitoring_data as monitoring_data
from src import run_pipeline
from src.clean_data import clean_data
from src.config import get_database_url


def test_database_url_uses_configuration(monkeypatch):
    monkeypatch.setenv("DB_HOST", "postgres")
    monkeypatch.setenv("DB_PORT", "5433")
    monkeypatch.setenv("DB_USER", "tester")
    monkeypatch.setenv("DB_PASSWORD", "secret")

    assert get_database_url("churn") == (
        "postgresql+psycopg://tester:secret"
        "@postgres:5433/churn"
    )


def test_database_url_prefers_database_specific_configuration(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://generic/db")
    monkeypatch.setenv(
        "EVIDENTLY_DATABASE_URL",
        "postgresql://monitoring/db",
    )

    assert get_database_url("churn") == "postgresql://generic/db"
    assert (
        get_database_url("evidently_demo")
        == "postgresql://monitoring/db"
    )


def test_monitoring_preparation_is_valid(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert callable(monitoring_data.prepare_monitoring_data)


def test_monitoring_uses_training_data_and_simulated_customers(
    monkeypatch,
):
    source = clean_data(
        pd.read_csv(monitoring_data.DATA_PATH)
    )
    simulated = source.iloc[:3].copy()
    captured = {}

    class FakeEngine:
        def connect(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def dispose(self):
            pass

    def fake_read_sql(query, connection):
        assert "customers_simulated" in str(query)
        return simulated.copy()

    def fake_to_sql(frame, table, engine, **kwargs):
        captured["frame"] = frame.copy()
        captured["table"] = table

    monkeypatch.setattr(
        monitoring_data,
        "create_engine",
        lambda url: FakeEngine(),
    )
    monkeypatch.setattr(
        monitoring_data,
        "get_database_url",
        lambda name: f"postgresql://{name}",
    )
    monkeypatch.setattr(pd, "read_sql", fake_read_sql)
    monkeypatch.setattr(pd.DataFrame, "to_sql", fake_to_sql)

    result = monitoring_data.prepare_monitoring_data()

    assert result["reference_rows"] == len(source)
    assert result["current_rows"] == len(simulated)
    assert result["current_source"] == "customers_simulated"
    assert captured["table"] == "customer_monitoring"
    assert (
        captured["frame"]["batch"].value_counts().to_dict()
        == {"reference": len(source), "current": len(simulated)}
    )


def test_drift_triggers_training_and_api_reload(monkeypatch):
    events = []
    monkeypatch.setattr(
        run_pipeline,
        "run_simulation",
        lambda **kwargs: {"inserted_new_customers": 10},
    )
    monkeypatch.setattr(
        run_pipeline,
        "prepare_monitoring_data",
        lambda: {"reference_rows": 100, "current_rows": 100},
    )
    monkeypatch.setattr(
        run_pipeline,
        "create_drift_report",
        lambda: {"dataset_drift": True, "path": "report.html"},
    )
    monkeypatch.setattr(
        run_pipeline,
        "run_training",
        lambda: events.append("train") or {"promoted": True},
    )
    monkeypatch.setattr(
        run_pipeline,
        "reload_api_model",
        lambda: events.append("reload") or {"status": "reloaded"},
    )

    result = run_pipeline.run_pipeline()

    assert events == ["train", "reload"]
    assert result["training"]["promoted"] is True
    assert result["api_reload"]["status"] == "reloaded"


def test_no_drift_skips_retraining(monkeypatch):
    events = []
    monkeypatch.setattr(
        run_pipeline,
        "run_simulation",
        lambda **kwargs: {"inserted_new_customers": 10},
    )
    monkeypatch.setattr(
        run_pipeline,
        "prepare_monitoring_data",
        lambda: {"reference_rows": 100, "current_rows": 100},
    )
    monkeypatch.setattr(
        run_pipeline,
        "create_drift_report",
        lambda: {"dataset_drift": False, "path": "report.html"},
    )
    monkeypatch.setattr(
        run_pipeline,
        "run_training",
        lambda: events.append("train") or {"promoted": True},
    )

    result = run_pipeline.run_pipeline()

    assert events == []
    assert "training" not in result
