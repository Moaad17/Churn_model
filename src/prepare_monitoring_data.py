from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from src.clean_data import clean_data
from src.config import get_database_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco.csv"


def prepare_monitoring_data() -> dict:
    reference = clean_data(pd.read_csv(DATA_PATH))
    source_engine = create_engine(get_database_url("churn"))
    try:
        with source_engine.connect() as connection:
            current = pd.read_sql(
                text('SELECT * FROM "customers_simulated"'),
                connection,
            )
    finally:
        source_engine.dispose()
    current = clean_data(current)

    reference = reference.loc[:, current.columns]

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
        "reference_source": str(DATA_PATH),
        "current_source": "customers_simulated",
    }


if __name__ == "__main__":
    print(prepare_monitoring_data())
