import pandas as pd
from sqlalchemy import create_engine, text

from src.config import get_database_url


def load_data_from_postgres(
    table_name: str = "customers_raw"
) -> pd.DataFrame:
    """
    Load data from a PostgreSQL table into a Pandas DataFrame.
    """

    # Create a connection to the PostgreSQL database
    engine = create_engine(get_database_url())

    # Define the SQL query to retrieve all records
    query = text(f'SELECT * FROM "{table_name}"')

    # Execute the query and load the results into a DataFrame
    with engine.connect() as connection:
        df = pd.read_sql(query, connection)

    # Close the database engine
    engine.dispose()

    return df