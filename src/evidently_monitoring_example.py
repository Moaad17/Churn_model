import os
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "evidently_demo.html"


def create_drift_report(
    database_url: str | None = None,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> dict:
    """Compare training data with simulated customers and save a report."""
    database_url = (
        database_url
        or os.environ.get("EVIDENTLY_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
    )
    if not database_url:
        raise ValueError(
            "Set EVIDENTLY_DATABASE_URL to the evidently_demo PostgreSQL URL."
        )

    query = text(
        "SELECT * FROM customer_monitoring WHERE batch = :batch"
    )
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            reference = pd.read_sql(
                query,
                connection,
                params={"batch": "reference"},
            )
            current = pd.read_sql(
                query,
                connection,
                params={"batch": "current"},
            )
    finally:
        engine.dispose()

    if reference.empty or current.empty:
        raise ValueError(
            "Both reference and current cohorts must contain customer records."
        )

    columns_to_drop = ["customerid", "churn", "batch"]
    reference = reference.drop(columns=columns_to_drop)
    current = current.drop(columns=columns_to_drop)

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(
        reference_data=reference,
        current_data=current,
    )

    # Extract structured results from Evidently
    results = snapshot.dict()

    # Retrieve the global drift metric
    drift_metric = next(
        metric
        for metric in results["metrics"]
        if metric["metric_name"].startswith("DriftedColumnsCount")
    )

    # Extract the values
    drifted_columns = int(drift_metric["value"]["count"])
    drift_share = float(drift_metric["value"]["share"])
    drift_threshold = float(drift_metric["config"]["drift_share"])

    # Determine whether dataset drift is detected
    dataset_drift = drift_share >= drift_threshold

    print("\n===== DRIFT SUMMARY =====")
    print(f"Drifted columns: {drifted_columns}")
    print(f"Drift share: {drift_share:.2%}")
    print(f"Drift threshold: {drift_threshold:.2%}")
    print(f"Dataset drift: {dataset_drift}")

    if dataset_drift:
        print("🚨 ALERT: DATA DRIFT DETECTED")
    else:
        print("OK: NO SIGNIFICANT DATA DRIFT")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    return {
        "path": str(output_path),
        "dataset_drift": dataset_drift,
        "drifted_columns": drifted_columns,
        "drift_share": drift_share,
        "drift_threshold": drift_threshold,
    }


if __name__ == "__main__":
    print(create_drift_report())
