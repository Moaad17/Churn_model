
import json
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.exceptions import MlflowException
from mlflow.sklearn import load_model

import mlflow
from api.schema import CustomerInput

# Initialize FastAPI
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="API for predicting customer churn probability",
    version="1.0.0",
)

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "mlflow" / "mlflow.db"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{DATABASE_PATH.as_posix()}",
)
MODEL_NAME = "Telco-Churn"
MODEL_URI = os.getenv(
    "MODEL_URI",
    f"models:/{MODEL_NAME}@champion",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Load production model from MLflow
model = None
loaded_model_uri = MODEL_URI
model_lock = threading.Lock()

try:
    model = load_model(MODEL_URI)
except (MlflowException, OSError, ValueError) as e:
    print(f"Error loading model: {e}")
    legacy_model_uri = "models:/Telco-Churn-XGBoost@champion"
    if MODEL_URI == f"models:/{MODEL_NAME}@champion":
        try:
            model = load_model(legacy_model_uri)
            loaded_model_uri = legacy_model_uri
        except (MlflowException, OSError, ValueError) as legacy_error:
            print(f"Error loading legacy model: {legacy_error}")
            model = None


def log_prediction(
    customer_data: dict,
    probability: float,
    model_uri: str,
) -> int:
    """Persist the input and result of one prediction in the MLflow SQLite DB."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DATABASE_PATH, timeout=30) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_uri TEXT NOT NULL,
                input_json TEXT NOT NULL,
                churn_probability REAL NOT NULL
            )
            """
        )
        cursor = connection.execute(
            """
            INSERT INTO prediction_logs (
                created_at, model_uri, input_json, churn_probability
            ) VALUES (?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                model_uri,
                json.dumps(customer_data),
                probability,
            ),
        )
        return int(cursor.lastrowid)


# Health check endpoint
@app.get("/health")
def health_check():
    with model_lock:
        active_model = model
        active_model_uri = loaded_model_uri
    if active_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )

    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "version": "champion",
        "uri": active_model_uri,
    }


@app.post("/reload")
def reload_model():
    """Load the current champion and swap it in only after a successful load."""
    global model, loaded_model_uri
    try:
        reloaded_model = load_model(MODEL_URI)
    except (MlflowException, OSError, ValueError) as e:
        raise HTTPException(
            status_code=503,
            detail=f"Could not reload model: {e!s}",
        ) from e

    with model_lock:
        model = reloaded_model
        loaded_model_uri = MODEL_URI
    return {
        "status": "reloaded",
        "model": MODEL_NAME,
        "uri": MODEL_URI,
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerInput):
    with model_lock:
        active_model = model
        active_model_uri = loaded_model_uri
    if active_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )

    customer_df = pd.DataFrame(
        [customer.model_dump()]
    )

    try:
        probability = float(active_model.predict_proba(customer_df)[0, 1])

    except (ValueError, TypeError, AttributeError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {e!s}",
        ) from e

    try:
        prediction_id = log_prediction(
            customer_data=customer.model_dump(),
            probability=probability,
            model_uri=active_model_uri,
        )
    except (sqlite3.Error, OSError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not log prediction: {e!s}",
        ) from e

    return {
        "churn_probability": round(probability, 4),
        "prediction_id": prediction_id,
    }
