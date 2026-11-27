import random

import pandas as pd
import pytest

from src.simulate_customers import CUSTOMER_COLUMNS, simulate_customer_batch


def make_customer(customer_id, churn="No"):
    return {
        "customerID": customer_id,
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 30.0,
        "TotalCharges": 360.0,
        "Churn": churn,
    }


def test_new_customers_start_at_zero_tenure_and_charges():
    existing = pd.DataFrame([make_customer("C001")], columns=CUSTOMER_COLUMNS)

    _, new_customers = simulate_customer_batch(
        existing,
        new_customer_count=3,
        rng=random.Random(3),
    )

    assert len(new_customers) == 3
    assert (new_customers["tenure"] == 0).all()
    assert (new_customers["TotalCharges"] == 0).all()
    assert (new_customers["Churn"] == "No").all()
    assert new_customers["customerID"].is_unique


def test_churned_customer_is_preserved_without_changes():
    churned = make_customer("C002", churn="Yes")
    existing = pd.DataFrame(
        [make_customer("C001"), churned],
        columns=CUSTOMER_COLUMNS,
    )

    updated, _ = simulate_customer_batch(
        existing,
        new_customer_count=1,
        rng=random.Random(5),
    )

    pd.testing.assert_frame_equal(
        updated.loc[[1], list(CUSTOMER_COLUMNS)].reset_index(drop=True),
        pd.DataFrame([churned], columns=CUSTOMER_COLUMNS),
    )


def test_active_customer_tenure_and_total_charges_advance():
    existing = pd.DataFrame([make_customer("C001")], columns=CUSTOMER_COLUMNS)

    updated, _ = simulate_customer_batch(
        existing,
        new_customer_count=1,
        rng=random.Random(1),
    )

    assert updated.loc[0, "tenure"] == 13
    monthly_charges = float(updated["MonthlyCharges"].iloc[0])
    assert updated.loc[0, "TotalCharges"] == pytest.approx(
        360.0 + monthly_charges
    )


def test_new_customer_count_cannot_exceed_twenty():
    existing = pd.DataFrame([make_customer("C001")], columns=CUSTOMER_COLUMNS)

    with pytest.raises(ValueError, match="between 1 and 20"):
        simulate_customer_batch(existing, new_customer_count=21)
