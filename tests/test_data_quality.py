
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.clean_data import clean_data


EXPECTED_COLUMNS = {
    "customerID", "gender", "SeniorCitizen", "Partner",
    "Dependents", "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
}


def load_clean_data():
    raw_path = PROJECT_ROOT / "data" / "raw" / "telco.csv"
    df_raw = pd.read_csv(raw_path)
    return clean_data(df_raw)


def test_expected_columns():
    df = load_clean_data()

    assert set(df.columns) == EXPECTED_COLUMNS


def test_no_missing_values():
    df = load_clean_data()

    assert df.isna().sum().sum() == 0


def test_numeric_columns():
    df = load_clean_data()

    numeric_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numeric_columns:
        assert pd.api.types.is_numeric_dtype(df[column])


def test_no_duplicate_customers():
    df = load_clean_data()

    assert not df["customerID"].duplicated().any()


def test_valid_churn_values():
    df = load_clean_data()

    assert set(df["Churn"].unique()).issubset({"Yes", "No"})
