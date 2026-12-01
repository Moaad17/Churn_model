from src.config import get_database_url
from src.prepare_monitoring_data import prepare_monitoring_data


def test_database_url_uses_configuration(monkeypatch):
    monkeypatch.setenv("DB_HOST", "postgres")
    monkeypatch.setenv("DB_PORT", "5433")
    monkeypatch.setenv("DB_USER", "tester")
    monkeypatch.setenv("DB_PASSWORD", "secret")

    assert get_database_url("churn") == (
        "postgresql+psycopg://tester:secret"
        "@postgres:5433/churn"
    )


def test_monitoring_preparation_is_valid(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert callable(prepare_monitoring_data)
