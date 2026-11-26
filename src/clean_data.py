import pandas as pd


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate records based on customerID.
    """

    df = df.copy()

    # Count duplicate customer IDs
    duplicates_count = df["customerID"].duplicated().sum()

    # Remove duplicate customer records
    df = df.drop_duplicates(
        subset=["customerID"],
        keep="first"
    )

    print(f"{duplicates_count} duplicate customers removed.")

    return df


def convert_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert columns to their appropriate data types.
    """

    df = df.copy()

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Convert SeniorCitizen to integer
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    """

    df = df.copy()

    # Replace missing TotalCharges with 0
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all data cleaning steps.
    """

    df = remove_duplicates(df)
    df = convert_data_types(df)
    df = handle_missing_values(df)

    return df