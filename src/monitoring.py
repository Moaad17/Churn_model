import pandas as pd
from sqlalchemy import create_engine, text

from src.config import get_database_url


def load_monitoring_data():
    """
    Load reference and current datasets from PostgreSQL.
    """

    reference_engine = create_engine(
        get_database_url("churn")
    )

    current_engine = create_engine(
        get_database_url("evidently_demo")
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