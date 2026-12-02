import os


def get_database_url(database_name: str = "churn") -> str:
    """Build the PostgreSQL URL used by local and Docker services."""
    specific_url_name = (
        "EVIDENTLY_DATABASE_URL"
        if database_name == "evidently_demo"
        else f"{database_name.upper()}_DATABASE_URL"
    )
    configured_url = os.getenv(specific_url_name) or os.getenv("DATABASE_URL")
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
