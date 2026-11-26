import mlflow
from mlflow.sklearn import log_model

from mlflow.tracking import MlflowClient
from pathlib import Path

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def setup_mlflow():
    """
    Configure MLflow with:
    - SQLite database for metadata
    - Dedicated directory for model artifacts
    """

    # Project root directory
    project_root = Path(__file__).resolve().parent.parent

    # SQLite database location
    database_path = project_root / "mlflow" / "mlflow.db"
    database_path.parent.mkdir(parents=True, exist_ok=True)

    # Artifacts directory
    artifact_path = project_root / "mlflow" / "mlruns"
    artifact_path.mkdir(parents=True, exist_ok=True)

    # Configure tracking URI
    tracking_uri = f"sqlite:///{database_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    # Create or retrieve experiment
    client = MlflowClient()

    experiment_name = "Telco-Churn-Classification"

    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_path.resolve().as_uri()
        )

    mlflow.set_experiment(experiment_name)

    print("MLflow configured successfully.")
    print(f"Database: {database_path}")
    print(f"Artifacts: {artifact_path}")


def track_calibrated_model(
    model,
    model_name,
    method,
    X_test,
    y_test
):
    """
    Evaluate and track a calibrated model in MLflow.

    Parameters
    ----------
    model : sklearn estimator
        Trained model or calibrated model.

    model_name : str
        Name of the underlying model, e.g. "XGBoost".

    method : str
        Calibration method, e.g. "Original", "Sigmoid", "Isotonic".

    X_test : pandas.DataFrame
        Test features.

    y_test : pandas.Series
        Test target.

    Returns
    -------
    dict
        Computed evaluation metrics.
    """

    # Predictions
    y_pred = model.predict(X_test)

    # Churn probabilities
    y_proba = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    metrics = {
        "brier_score": brier_score_loss(y_test, y_proba),
        "log_loss": log_loss(y_test, y_proba),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0
        ),
        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0
        ),
        "f1_score": f1_score(
            y_test,
            y_pred,
            zero_division=0
        )
    }

    # Start MLflow run
    with mlflow.start_run(
        run_name=f"{model_name}_{method}"
    ):

        # Parameters
        mlflow.log_param("model", model_name)
        mlflow.log_param("calibration_method", method)

        if method in ["Sigmoid", "Isotonic"]:
            mlflow.log_param("cv", 5)

        # Metrics
        mlflow.log_metrics(metrics)

        # Save model artifact
        log_model(
            sk_model=model,
            artifact_path="model",
            skops_trusted_types=[
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
            "sklearn.calibration._CalibratedClassifier",
            "sklearn.calibration._SigmoidCalibration"
            ]
        )

    return metrics
