
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def evaluate_models(trained_models, X_test, y_test):
    """
    Evaluate trained models using test data.
    """

    results = []

    for name, pipeline in trained_models.items():

        # Generate predictions
        y_pred = pipeline.predict(X_test)

        # Generate probabilities for the positive class
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        # Calculate evaluation metrics
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba)
        }

        results.append(metrics)

    results_df = pd.DataFrame(results)

    return results_df
