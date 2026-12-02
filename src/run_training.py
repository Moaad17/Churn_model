from pathlib import Path

import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.sklearn import load_model, log_model
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import mlflow
from src.clean_data import clean_data
from src.preprocessing import build_preprocessor
from src.tracking import evaluate_classifier, setup_mlflow
from src.train import get_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco.csv"
MODEL_NAME = "Telco-Churn"
LEGACY_MODEL_NAME = "Telco-Churn-XGBoost"
MINIMUM_ROC_AUC = 0.70


def load_training_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_PATH}"
        )
    return pd.read_csv(DATA_PATH)


def split_training_data(df: pd.DataFrame):
    """Create stratified 60/20/20 train, validation, and test splits."""
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train_validation, X_test, y_train_validation, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=42,
        stratify=y_train_validation,
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test


def load_champion(client: MlflowClient):
    """Load the current champion, including the previous registry name."""
    for model_name in (MODEL_NAME, LEGACY_MODEL_NAME):
        registered_models = client.search_registered_models(
            filter_string=f"name='{model_name}'"
        )
        if not registered_models:
            continue

        registered_model = registered_models[0]
        if "champion" not in (registered_model.aliases or {}):
            continue

        version = client.get_model_version_by_alias(
            name=model_name,
            alias="champion",
        )
        model_uri = f"models:/{model_name}/{version.version}"
        return load_model(model_uri), {
            "model_name": model_name,
            "model_version": version.version,
        }

    return None, None


def should_promote(candidate_metrics: dict, champion_metrics: dict | None) -> bool:
    """Require the quality floor and a strict test ROC-AUC improvement."""
    candidate_auc = float(candidate_metrics["roc_auc"])
    return (
        candidate_auc >= MINIMUM_ROC_AUC
        and (
            champion_metrics is None
            or candidate_auc > float(champion_metrics["roc_auc"])
        )
    )


def run_training() -> dict:
    setup_mlflow()

    df = clean_data(load_training_data())
    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = split_training_data(df)

    client = MlflowClient()
    champion_model, _ = load_champion(client)
    candidates = []
    for candidate_name, estimator in get_models().items():
        candidate_pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        candidate_pipeline.fit(X_train, y_train)
        validation_metrics = evaluate_classifier(
            candidate_pipeline,
            X_validation,
            y_validation,
        )
        with mlflow.start_run(
            run_name=f"{candidate_name}_validation"
        ):
            mlflow.log_param("model", candidate_name)
            mlflow.log_metrics(
                {
                    f"validation_{metric}": float(value)
                    for metric, value in validation_metrics.items()
                }
            )
        candidates.append(
            (candidate_name, estimator, validation_metrics["roc_auc"])
        )

    best_candidate_name, best_estimator, best_validation_auc = max(
        candidates,
        key=lambda candidate: candidate[2],
    )
    X_train_validation = pd.concat(
        [X_train, X_validation],
        axis=0,
    )
    y_train_validation = pd.concat(
        [y_train, y_validation],
        axis=0,
    )
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", best_estimator),
        ]
    )
    calibrated_model = CalibratedClassifierCV(
        estimator=final_pipeline,
        method="sigmoid",
        cv=5,
    )
    calibrated_model.fit(X_train_validation, y_train_validation)

    metrics = evaluate_classifier(calibrated_model, X_test, y_test)
    champion_metrics = (
        evaluate_classifier(champion_model, X_test, y_test)
        if champion_model is not None
        else None
    )
    promoted = should_promote(metrics, champion_metrics)
    promotion_reason = (
        "candidate exceeds the quality threshold and current champion"
        if promoted and champion_metrics is not None
        else "first champion meets the quality threshold"
        if promoted
        else "candidate does not meet the quality threshold"
        if metrics["roc_auc"] < MINIMUM_ROC_AUC
        else "candidate does not outperform the current champion on the test set"
    )

    with mlflow.start_run(
        run_name=f"{best_candidate_name}_candidate"
    ) as run:
        mlflow.log_param("model", best_candidate_name)
        mlflow.log_param("calibration_method", "Sigmoid")
        mlflow.log_param("cv", 5)
        mlflow.log_metric(
            "validation_roc_auc",
            float(best_validation_auc),
        )
        mlflow.log_metrics(
            {f"test_{key}": float(value) for key, value in metrics.items()}
        )
        if champion_metrics is not None:
            mlflow.log_metrics(
                {
                    f"champion_test_{key}": float(value)
                    for key, value in champion_metrics.items()
                }
            )

        model_info = log_model(
            sk_model=calibrated_model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(
                X_train_validation,
                calibrated_model.predict_proba(X_train_validation)[:, 1],
            ),
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
                "sklearn.tree._tree.Tree",
                "sklearn.calibration._CalibratedClassifier",
                "sklearn.calibration._SigmoidCalibration",
            ],
        )

    if not model_info.registered_model_version:
        raise RuntimeError("MLflow did not return a registered model version.")

    model_version = model_info.registered_model_version
    if promoted:
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="champion",
            version=str(model_version),
        )
    elif champion_model is None:
        raise RuntimeError(
            "No existing champion is available, and the candidate did not "
            f"meet the promotion criteria: {promotion_reason}."
        )

    return {
        "model_name": MODEL_NAME,
        "candidate": best_candidate_name,
        "model_version": model_version,
        "run_id": run.info.run_id,
        "promoted": promoted,
        "promotion_reason": promotion_reason,
        "validation_roc_auc": float(best_validation_auc),
        "metrics": metrics,
        "champion_metrics": champion_metrics,
    }


if __name__ == "__main__":
    result = run_training()
    print(result)