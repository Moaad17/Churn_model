import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.clean_data import (
    clean_data,
    convert_data_types,
    handle_missing_values,
    remove_duplicates,
)


def sample_data():
    return pd.DataFrame({
        "customerID": ["C001", "C002", "C002"],
        "SeniorCitizen": ["0", "1", "1"],
        "TotalCharges": ["100.5", "", ""],
        "tenure": [10, 0, 0],
    })


def test_remove_duplicates():
    df = sample_data()

    result = remove_duplicates(df)

    assert len(result) == 2
    assert not result["customerID"].duplicated().any()


def test_convert_data_types():
    df = sample_data()

    result = convert_data_types(df)

    assert pd.api.types.is_numeric_dtype(result["TotalCharges"])
    assert pd.api.types.is_integer_dtype(result["SeniorCitizen"])


def test_handle_missing_values():
    df = sample_data()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    result = handle_missing_values(df)

    assert result["TotalCharges"].isna().sum() == 0


def test_clean_data():
    df = sample_data()

    result = clean_data(df)

    assert len(result) == 2
    assert result["TotalCharges"].isna().sum() == 0
    assert not result["customerID"].duplicated().any()
