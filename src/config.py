import os


def get_database_url(database_name: str = "churn") -> str:
    """Build the PostgreSQL URL used by local and Docker services."""
    configured_url = os.getenv("DATABASE_URL")
    if configured_url:
        return configured_url

    user = os.getenv("DB_USER", "churn")
    password = os.getenv("DB_PASSWORD", "20262027")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    return (
        f"postgresql+psycopg://{user}:{password}"
        f"@{host}:{port}/{database_name}"
    )
