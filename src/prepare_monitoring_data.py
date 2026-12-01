from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.clean_data import clean_data
from src.config import get_database_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco.csv"


def prepare_monitoring_data() -> dict:
    frame = clean_data(pd.read_csv(DATA_PATH))
    reference = frame.iloc[: len(frame) // 2].copy()
    current = frame.iloc[len(frame) // 2 :].copy()

    reference["batch"] = "reference"
    current["batch"] = "current"
    monitoring = pd.concat([reference, current], ignore_index=True)
    monitoring.columns = [column.lower() for column in monitoring.columns]

    engine = create_engine(get_database_url("evidently_demo"))
    try:
        monitoring.to_sql(
            "customer_monitoring",
            engine,
            if_exists="replace",
            index=False,
        )
    finally:
        engine.dispose()

    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
    }


if __name__ == "__main__":
    print(prepare_monitoring_data())
