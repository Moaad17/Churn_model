import sqlite3
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from api import main as api_main
from api.main import app

client = TestClient(app)


def valid_customer():
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.5,
        "TotalCharges": 850.0
    }


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict():
    response = client.post(
        "/predict",
        json=valid_customer()
    )

    assert response.status_code == 200

    result = response.json()

    assert "churn_probability" in result
    assert 0 <= result["churn_probability"] <= 1


def test_predict_invalid_data():
    customer = valid_customer()
    customer["tenure"] = -5

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


def test_reload_swaps_model_only_after_success(monkeypatch):
    previous_model = object()
    reloaded_model = object()
    monkeypatch.setattr(api_main, "model", previous_model)
    monkeypatch.setattr(
        api_main,
        "load_model",
        lambda uri: reloaded_model,
    )

    response = client.post("/reload")

    assert response.status_code == 200
    assert api_main.model is reloaded_model


def test_reload_preserves_model_if_loading_fails(monkeypatch):
    previous_model = object()
    monkeypatch.setattr(api_main, "model", previous_model)

    def fail_to_load(uri):
        raise api_main.MlflowException("model not available")

    monkeypatch.setattr(api_main, "load_model", fail_to_load)
    response = client.post("/reload")

    assert response.status_code == 503
    assert api_main.model is previous_model


def test_predict_is_written_to_prediction_log(monkeypatch, tmp_path):
    class FakeModel:
        def predict_proba(self, frame):
            return np.array([[0.25, 0.75]])

    database_path = tmp_path / "predictions.db"
    monkeypatch.setattr(api_main, "model", FakeModel())
    monkeypatch.setattr(api_main, "loaded_model_uri", "models:/Telco-Churn/3")
    monkeypatch.setattr(api_main, "DATABASE_PATH", database_path)

    response = client.post("/predict", json=valid_customer())

    assert response.status_code == 200
    assert response.json()["churn_probability"] == 0.75
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT model_uri, input_json, churn_probability "
            "FROM prediction_logs"
        ).fetchone()
    assert row[0] == "models:/Telco-Churn/3"
    assert '"gender": "Male"' in row[1]
    assert row[2] == 0.75
