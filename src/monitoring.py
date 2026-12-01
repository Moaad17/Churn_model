import os

import pandas as pd
from sqlalchemy import create_engine, text

DB_USER = os.getenv("DB_USER", "churn")
DB_PASSWORD = os.getenv("DB_PASSWORD", "20262027")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")


def load_monitoring_data():
    """
    Load reference and current datasets from PostgreSQL.
    """

    reference_engine = create_engine(
        f"postgresql+psycopg://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/churn"
    )

    current_engine = create_engine(
        f"postgresql+psycopg://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/evidently_demo"
    )

    try:
        with reference_engine.connect() as connection:
            result = connection.execute(
                text("SELECT * FROM public.customers_raw"),
            )
            reference_data = pd.DataFrame(
                result.fetchall(),
                columns=list(result.keys()),
            )

        with current_engine.connect() as connection:
            result = connection.execute(
                text(
                    "SELECT * FROM public.customer_monitoring "
                    "WHERE batch = :batch"
                ),
                {"batch": "current"},
            )
            current_data = pd.DataFrame(
                result.fetchall(),
                columns=list(result.keys()),
            )

    finally:
        reference_engine.dispose()
        current_engine.dispose()

    current_data = current_data.drop(
        columns=["batch", "prediction", "prediction_probability"]
    )
    current_data = current_data.rename(
        columns={
            column.lower(): column
            for column in reference_data.columns
        }
    )
    current_data = current_data.loc[:, reference_data.columns]

    return reference_data, current_data