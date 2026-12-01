
import os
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
MODEL_NAME = "Telco-Churn-XGBoost"
MODEL_URI = os.getenv(
    "MODEL_URI",
    f"models:/{MODEL_NAME}@champion",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Load production model from MLflow
model = None

try:
    model = load_model(MODEL_URI)
except (MlflowException, OSError, ValueError) as e:
    print(f"Error loading model: {e}")
    model = None


# Health check endpoint
@app.get("/health")
def health_check():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )

    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "version": "champion",
        "uri": MODEL_URI,
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available",
        )

    customer_df = pd.DataFrame(
        [customer.model_dump()]
    )

    try:
        probability = model.predict_proba(customer_df)[0, 1]

    except (ValueError, TypeError, AttributeError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {e!s}",
        ) from e

    return {
        "churn_probability": round(float(probability), 4)
    }
