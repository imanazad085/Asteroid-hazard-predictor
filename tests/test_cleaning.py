"""Tests for core/cleaning.py (owner: Bibi Amna Irshad)."""

from core.cleaning import DataCleaner
from core.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from core.loader import DataLoader


def clean(raw_sample):
    cleaner = DataCleaner()
    cleaned = cleaner.clean(DataLoader().standardise_column_names(raw_sample))
    return cleaner, cleaned


def test_no_missing_values_or_duplicates_in_model_columns(raw_sample):
    cleaner, cleaned = clean(raw_sample)
    model_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
    assert cleaned[model_columns].isna().sum().sum() == 0
    assert cleaned.duplicated().sum() == 0


def test_cleaning_report_and_conversions(raw_sample):
    cleaner, cleaned = clean(raw_sample)
    assert set(cleaned[TARGET].unique()) <= {0, 1}      # Y/N became 1/0
    assert "diameter" not in cleaned.columns              # mostly empty column dropped
    assert "id" not in cleaned.columns                    # identifier dropped
    assert cleaner.report["duplicates_removed"] == 2
    assert cleaner.report["rows_without_target"] == 1


def test_scaler_learns_from_training_rows_only(raw_sample):
    cleaner, cleaned = clean(raw_sample)
    X = cleaned[["h", "e"]]
    X_train, X_test = X.iloc[:60], X.iloc[60:]
    X_train_scaled, _ = cleaner.scale_features(X_train, X_test)
    # after scaling, the TRAINING rows have mean 0 (the test rows do not have to)
    assert abs(X_train_scaled["h"].mean()) < 1e-9
    assert abs(cleaner.scaler.mean_[0] - X_train["h"].mean()) < 1e-9
