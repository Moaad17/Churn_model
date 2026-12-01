from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.config import get_database_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco.csv"


def load_csv_to_postgres() -> int:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    frame = pd.read_csv(DATA_PATH)
    engine = create_engine(get_database_url("churn"))
    try:
        frame.to_sql(
            "customers_raw",
            engine,
            if_exists="replace",
            index=False,
        )
    finally:
        engine.dispose()
    return len(frame)


if __name__ == "__main__":
    print({"loaded_rows": load_csv_to_postgres()})
