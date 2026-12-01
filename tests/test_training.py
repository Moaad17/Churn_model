import pytest
from sklearn.model_selection import train_test_split

from src.clean_data import clean_data
from src.run_training import load_training_data
from src.train import get_models


def test_training_data_is_loadable_and_clean():
    df = clean_data(load_training_data())

    assert len(df) > 100
    assert not df.isna().any().any()
    assert not df["customerID"].duplicated().any()
    assert set(df["Churn"].unique()).issubset({"Yes", "No"})


def test_training_split_is_stratified():
    df = clean_data(load_training_data())
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    assert len(X_test) > 0
    assert set(y_test) == {0, 1}


@pytest.mark.parametrize(
    "model_name",
    ["Logistic Regression", "Random Forest", "XGBoost"],
)
def test_expected_training_models_are_available(model_name):
    assert model_name in get_models()
