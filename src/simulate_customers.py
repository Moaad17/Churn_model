import os
import random
import uuid
from typing import Any, Optional

import pandas as pd
from sqlalchemy import create_engine, inspect, text


SOURCE_TABLE = "customers_raw"
TARGET_TABLE = "customers_simulated"
MAX_NEW_CUSTOMERS = 20

CUSTOMER_COLUMNS = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

INTERNET_SERVICES = ("DSL", "Fiber optic", "No")
INTERNET_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def _change_internet_service(customer: dict, rng: random.Random) -> None:
    old_service = customer["InternetService"]
    new_service = rng.choice(
        [service for service in INTERNET_SERVICES if service != old_service]
    )
    customer["InternetService"] = new_service

    if new_service == "No":
        for addon in INTERNET_ADDONS:
            customer[addon] = "No internet service"
    else:
        for addon in INTERNET_ADDONS:
            customer[addon] = rng.choice(("Yes", "No"))

    if old_service == "No":
        customer["MonthlyCharges"] += rng.uniform(25, 35)
    elif new_service == "No":
        customer["MonthlyCharges"] -= rng.uniform(25, 35)
    elif old_service != new_service:
        customer["MonthlyCharges"] += rng.choice((-1, 1)) * rng.uniform(5, 15)


def _change_service(customer: dict, rng: random.Random) -> None:
    if rng.random() < 0.2:
        _change_internet_service(customer, rng)
        return

    available_addons = [
        addon
        for addon in INTERNET_ADDONS
        if customer[addon] in ("Yes", "No")
    ]
    if not available_addons:
        _change_internet_service(customer, rng)
        return

    addon = rng.choice(available_addons)
    if customer[addon] == "Yes":
        customer[addon] = "No"
        customer["MonthlyCharges"] -= 5
    else:
        customer[addon] = "Yes"
        customer["MonthlyCharges"] += 5

    customer["MonthlyCharges"] = max(0, customer["MonthlyCharges"])


def simulate_customer_batch(
    existing_customers: pd.DataFrame,
    new_customer_count: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return updated existing customers and a batch of new synthetic customers."""
    rng = rng or random.Random()
    if new_customer_count is None:
        new_customer_count = rng.randint(1, MAX_NEW_CUSTOMERS)
    if not 1 <= new_customer_count <= MAX_NEW_CUSTOMERS:
        raise ValueError(
            f"new_customer_count must be between 1 and {MAX_NEW_CUSTOMERS}."
        )

    missing_columns = set(CUSTOMER_COLUMNS) - set(existing_customers.columns)
    if missing_columns:
        raise ValueError(
            f"Customer data is missing columns: {sorted(missing_columns)}"
        )
    if existing_customers.empty:
        raise ValueError("At least one existing customer is required as a template.")
    if not set(existing_customers["Churn"].dropna().unique()).issubset(
        {"Yes", "No"}
    ):
        raise ValueError("Churn must contain only 'Yes' or 'No'.")

    updated_customers = existing_customers.copy(deep=True)
    churned_mask = updated_customers["Churn"] == "Yes"

    for index in updated_customers.index[~churned_mask]:
        customer = updated_customers.loc[index].to_dict()
        customer["tenure"] = int(customer["tenure"]) + 1

        if rng.random() < 0.05:
            contracts = ("Month-to-month", "One year", "Two year")
            old_contract = customer["Contract"]
            customer["Contract"] = rng.choice(
                [contract for contract in contracts if contract != customer["Contract"]]
            )
            if old_contract == "Month-to-month":
                customer["MonthlyCharges"] *= 0.95
            elif customer["Contract"] == "Month-to-month":
                customer["MonthlyCharges"] *= 1.05

        if rng.random() < 0.15:
            _change_service(customer, rng)

        customer["MonthlyCharges"] = round(
            max(0, float(customer["MonthlyCharges"])), 2
        )
        customer["TotalCharges"] = round(
            float(customer["TotalCharges"]) + customer["MonthlyCharges"], 2
        )
        updated_customers.loc[index, CUSTOMER_COLUMNS] = [
            customer[column] for column in CUSTOMER_COLUMNS
        ]

    existing_ids = set(existing_customers["customerID"].astype(str))
    new_customers = []
    for _ in range(new_customer_count):
        template_index = rng.randrange(len(existing_customers))
        customer = existing_customers.iloc[template_index].to_dict()

        customer_id = f"SIM-{uuid.uuid4().hex[:12].upper()}"
        while customer_id in existing_ids:
            customer_id = f"SIM-{uuid.uuid4().hex[:12].upper()}"
        existing_ids.add(customer_id)

        customer["customerID"] = customer_id
        customer["tenure"] = 0
        customer["TotalCharges"] = 0.0
        customer["Churn"] = "No"
        new_customers.append(
            {column: customer[column] for column in CUSTOMER_COLUMNS}
        )

    return updated_customers, pd.DataFrame(new_customers, columns=CUSTOMER_COLUMNS)


def _initialize_target_table(connection) -> None:
    inspector = inspect(connection)
    if inspector.has_table(TARGET_TABLE):
        return
    if not inspector.has_table(SOURCE_TABLE):
        raise RuntimeError(
            f"Source table '{SOURCE_TABLE}' does not exist; load the source data first."
        )

    connection.execute(
        text(
            f'CREATE TABLE "{TARGET_TABLE}" '
            f'(LIKE "{SOURCE_TABLE}" INCLUDING ALL)'
        )
    )
    connection.execute(
        text(
            f'INSERT INTO "{TARGET_TABLE}" '
            f'SELECT * FROM "{SOURCE_TABLE}"'
        )
    )


def run_simulation(
    database_url: Optional[str] = None,
    new_customer_count: Optional[int] = None,
) -> dict:
    """Run one simulation batch; suitable as an Airflow Python task callable."""
    database_url = database_url or os.environ.get("DATABASE_URL")
    if not database_url:
        raise ValueError("Set DATABASE_URL to the PostgreSQL connection URL.")

    engine = create_engine(database_url)
    try:
        with engine.begin() as connection:
            _initialize_target_table(connection)
            customers = pd.read_sql(
                text(f'SELECT * FROM "{TARGET_TABLE}"'),
                connection,
            )
            if tuple(customers.columns) != CUSTOMER_COLUMNS:
                raise ValueError(
                    f"Table '{TARGET_TABLE}' must have exactly these columns: "
                    f"{', '.join(CUSTOMER_COLUMNS)}"
                )

            updated_customers, new_customers = simulate_customer_batch(
                customers,
                new_customer_count=new_customer_count,
            )

            update_columns = [
                column for column in CUSTOMER_COLUMNS if column != "customerID"
            ]
            assignments = ", ".join(
                f'"{column}" = :{column}' for column in update_columns
            )
            update_statement = text(
                f'UPDATE "{TARGET_TABLE}" SET {assignments} '
                'WHERE "customerID" = :customerID AND "Churn" = \'No\''
            )
            updated_records: list[dict[str, Any]] = [
                {column: record[column] for column in CUSTOMER_COLUMNS}
                for record in updated_customers.loc[
                    updated_customers["Churn"] == "No",
                    list(CUSTOMER_COLUMNS),
                ].to_dict(orient="records")
            ]
            connection.execute(update_statement, updated_records)

            new_customers.to_sql(
                TARGET_TABLE,
                connection,
                if_exists="append",
                index=False,
            )
    finally:
        engine.dispose()

    return {
        "updated_active_customers": int((customers["Churn"] == "No").sum()),
        "preserved_churned_customers": int((customers["Churn"] == "Yes").sum()),
        "inserted_new_customers": len(new_customers),
        "table": TARGET_TABLE,
    }


if __name__ == "__main__":
    print(run_simulation())
