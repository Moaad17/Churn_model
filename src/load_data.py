import os

import pandas as pd
from sqlalchemy import create_engine, text


def load_data_from_postgres(
    table_name: str = "customers_raw"
) -> pd.DataFrame:
    """
    Load data from a PostgreSQL table into a Pandas DataFrame.
    """

    # Create a connection to the PostgreSQL database
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        database_url = (
            "postgresql+psycopg://churn:20262027@localhost:5432/churn"
        )
    engine = create_engine(database_url)

    # Define the SQL query to retrieve all records
    query = text(f'SELECT * FROM "{table_name}"')

    # Execute the query and load the results into a DataFrame
    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    # Close the database engine
    engine.dispose()

    return df