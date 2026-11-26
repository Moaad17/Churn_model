from mlflow.sklearn import load_model
import pandas as pd


MODEL_URI = "models:/Telco-Churn-XGBoost@champion"


def load_production_model():
    """
    Load the champion model from MLflow Model Registry.
    """
    return load_model(MODEL_URI)


def predict_churn(model, customer_data):
    """
    Predict churn probabilities for new customers.
    """

    probabilities = model.predict_proba(customer_data)[:, 1]

    results = customer_data.copy()
    results["churn_probability"] = probabilities

    return results