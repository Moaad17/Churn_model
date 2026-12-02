import pytest

from src.clean_data import clean_data
from src.run_training import (
    load_training_data,
    should_promote,
    split_training_data,
)
from src.train import get_models


def test_training_data_is_loadable_and_clean():
    df = clean_data(load_training_data())

    assert len(df) > 100
    assert not df.isna().any().any()
    assert not df["customerID"].duplicated().any()
    assert set(df["Churn"].unique()).issubset({"Yes", "No"})


def test_training_split_has_stratified_train_validation_and_test():
    df = clean_data(load_training_data())
    X_train, X_validation, X_test, y_train, y_validation, y_test = (
        split_training_data(df)
    )

    assert len(X_train) == pytest.approx(len(df) * 0.6, abs=1)
    assert len(X_validation) == pytest.approx(len(df) * 0.2, abs=1)
    assert len(X_test) == pytest.approx(len(df) * 0.2, abs=1)
    assert set(y_train) == set(y_validation) == set(y_test) == {0, 1}
    assert len(set(X_train.index) & set(X_validation.index)) == 0
    assert len(set(X_train.index) & set(X_test.index)) == 0
    assert len(set(X_validation.index) & set(X_test.index)) == 0
    assert len(X_test) > 0


@pytest.mark.parametrize(
    "model_name",
    ["Logistic Regression", "Random Forest", "XGBoost"],
)
def test_expected_training_models_are_available(model_name):
    assert model_name in get_models()


def test_candidate_must_beat_current_champion_and_threshold():
    assert should_promote(
        {"roc_auc": 0.82},
        {"roc_auc": 0.81},
    )
    assert not should_promote(
        {"roc_auc": 0.81},
        {"roc_auc": 0.81},
    )
    assert not should_promote(
        {"roc_auc": 0.80},
        {"roc_auc": 0.81},
    )


def test_first_champion_still_needs_quality_threshold():
    assert should_promote({"roc_auc": 0.70}, None)
    assert not should_promote({"roc_auc": 0.69}, None)
