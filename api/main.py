import pandas as pd
from mlflow.sklearn import load_model  
from fastapi import FastAPI, HTTPException

from api.schema import CustomerInput


# Initialize FastAPI
app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="API for predicting customer churn probability",
    version="1.0.0"
)

from pathlib import Path
import mlflow
import mlflow.sklearn

# Chemin racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Connexion à la base MLflow du projet
DATABASE_PATH = PROJECT_ROOT / "mlflow" / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{DATABASE_PATH.as_posix()}"
)

# Load production model from MLflow
MODEL_URI = "models:/Telco-Churn-XGBoost@champion"

model = None

try:
    model = load_model(MODEL_URI)
except Exception as e:
    print(f"Error loading model: {e}")


# Health check endpoint
@app.get("/health")
def health_check():

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available"
        )

    return {
        "status": "healthy",
        "model": "Telco-Churn-XGBoost",
        "version": "champion"
    }


# Prediction endpoint
@app.post("/predict")
def predict(customer: CustomerInput):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available"
        )

    try:
        customer_df = pd.DataFrame(
            [customer.model_dump()]
        )

        probability = model.predict_proba(customer_df)[0, 1]

        return {
            "churn_probability": round(float(probability), 4)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )