from pathlib import Path

import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.sklearn import log_model
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import mlflow
from src.clean_data import clean_data
from src.preprocessing import build_preprocessor
from src.tracking import setup_mlflow, track_calibrated_model
from src.train import get_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco.csv"
MODEL_NAME = "Telco-Churn-XGBoost"
MINIMUM_ROC_AUC = 0.70


def load_training_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_PATH}"
        )
    return pd.read_csv(DATA_PATH)


def run_training() -> dict:
    setup_mlflow()

    df = clean_data(load_training_data())
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    xgb_model = get_models()["XGBoost"]
    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", xgb_model),
        ]
    )
    xgb_pipeline.fit(X_train, y_train)

    calibrated_model = CalibratedClassifierCV(
        estimator=xgb_pipeline,
        method="sigmoid",
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)

    metrics = track_calibrated_model(
        model=calibrated_model,
        model_name="XGBoost",
        method="Sigmoid",
        X_test=X_test,
        y_test=y_test,
    )

    roc_auc = float(metrics["roc_auc"])
    if roc_auc < MINIMUM_ROC_AUC:
        raise RuntimeError(
            f"Candidate ROC-AUC {roc_auc:.4f} is below "
            f"the minimum {MINIMUM_ROC_AUC:.4f}"
        )

    with mlflow.start_run(run_name="XGBoost_Sigmoid_Champion") as run:
        mlflow.log_param("model", "XGBoost")
        mlflow.log_param("calibration_method", "Sigmoid")
        mlflow.log_param("cv", 5)
        mlflow.log_metrics(metrics)

        model_info = log_model(
            sk_model=calibrated_model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(
                X_train,
                calibrated_model.predict_proba(X_train)[:, 1],
            ),
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
                "sklearn.calibration._CalibratedClassifier",
                "sklearn.calibration._SigmoidCalibration",
            ],
        )

    if not model_info.registered_model_version:
        raise RuntimeError("MLflow did not return a registered model version.")

    model_version = model_info.registered_model_version
    MlflowClient().set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=str(model_version),
    )

    return {
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "run_id": run.info.run_id,
        "metrics": metrics,
    }


if __name__ == "__main__":
    result = run_training()
    print(result)