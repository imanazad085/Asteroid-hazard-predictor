"""
cleaning.py - DataCleaner: fixes the problems in the data (requirement B3).

Steps in clean():
  1. drop columns we do not use (IDs, names, dates, uncertainty columns)
  2. drop columns that are mostly empty (more than 50% missing)
  3. remove duplicate rows
  4. convert types (text numbers -> numbers, pha Y/N -> 1/0)
  5. drop rows that have no target value
  6. fill the remaining missing values (median for numbers, most common value for text)

Two more methods are used by the model:
  encode_categories() - turns the text column "class" into 0/1 columns (one-hot encoding)
  scale_features()    - puts all numbers on the same scale (StandardScaler),
                        learning the scale from the TRAINING rows only (no data leakage)
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler

from core.base import BaseProcessor
from core.config import CATEGORICAL_FEATURES, KEEP_COLUMNS, MISSING_THRESHOLD, REQUIRED_COLUMNS, TARGET


class DataCleaner(BaseProcessor):
    """Cleans the asteroid data. Child class of BaseProcessor."""

    def __init__(self, missing_threshold=MISSING_THRESHOLD):
        super().__init__("DataCleaner")
        self.missing_threshold = missing_threshold
        self.scaler = None

    def process(self, df):
        return self.clean(df)

    def clean(self, df):
        """Run all cleaning steps in order and return the cleaned table."""
        self.check_dataframe(df)
        self.report = {}
        self.steps = []

        self.report["rows_before"] = len(df)
        self.report["columns_before"] = df.shape[1]
        self.report["missing_before"] = int(df.isna().sum().sum())

        df = self.drop_unused_columns(df)
        df = self.drop_mostly_empty_columns(df)
        df = self.remove_duplicates(df)
        df = self.convert_types(df)
        df = self.drop_rows_without_target(df)
        df = self.fill_missing_values(df)

        self.report["rows_after"] = len(df)
        self.report["columns_after"] = df.shape[1]
        self.report["missing_after"] = int(df.isna().sum().sum())
        self.add_step(f"Finished: {len(df)} rows and {df.shape[1]} columns, {self.report['missing_after']} missing values left")
        return df.reset_index(drop=True)

    # ---------- step 1 ----------
    def drop_unused_columns(self, df):
        keep = [column for column in KEEP_COLUMNS if column in df.columns]
        dropped = [column for column in df.columns if column not in keep]
        self.report["unused_columns_dropped"] = dropped
        self.add_step(f"Dropped {len(dropped)} columns we do not use (IDs, names, dates, uncertainties)")
        return df[keep].copy()

    # ---------- step 2 ----------
    def drop_mostly_empty_columns(self, df):
        percent_missing = df.isna().mean() * 100
        dropped = {}
        for column, percent in percent_missing.items():
            # Never drop a column the model needs, even if it has gaps
            if percent > self.missing_threshold and column not in REQUIRED_COLUMNS:
                dropped[column] = round(percent, 1)
        df = df.drop(columns=list(dropped))
        self.report["empty_columns_dropped"] = dropped
        if dropped:
            details = ", ".join(f"{column} ({percent}% empty)" for column, percent in dropped.items())
            self.add_step(f"Dropped columns more than {self.missing_threshold}% empty: {details}")
        else:
            self.add_step(f"No column was more than {self.missing_threshold}% empty")
        return df

    # ---------- step 3 ----------
    def remove_duplicates(self, df):
        count = int(df.duplicated().sum())
        self.report["duplicates_removed"] = count
        self.add_step(f"Removed {count} duplicate rows")
        return df.drop_duplicates()

    # ---------- step 4 ----------
    def convert_types(self, df):
        df = df.copy()
        # Every column except the text columns should be a number.
        # errors="coerce" turns bad values like "abc" into missing values (NaN).
        for column in df.columns:
            if column not in CATEGORICAL_FEATURES and column != TARGET:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        for column in CATEGORICAL_FEATURES:
            if column in df.columns:
                df[column] = df[column].astype("string").str.strip().str.upper()

        # Target: "Y" -> 1 and "N" -> 0 (skip if the file already has 1/0)
        if not pd.api.types.is_numeric_dtype(df[TARGET]):
            df[TARGET] = df[TARGET].astype("string").str.strip().str.upper().map({"Y": 1, "N": 0})
        self.add_step("Converted columns to numbers, and pha from Y/N to 1/0")
        return df

    # ---------- step 5 ----------
    def drop_rows_without_target(self, df):
        count = int(df[TARGET].isna().sum())
        df = df.dropna(subset=[TARGET]).copy()
        df[TARGET] = df[TARGET].astype(int)
        self.report["rows_without_target"] = count
        self.add_step(f"Dropped {count} rows with no pha value (we cannot learn from a row without an answer)")
        return df

    # ---------- step 6 ----------
    def fill_missing_values(self, df):
        df = df.copy()
        filled = {}
        for column in df.columns:
            missing = int(df[column].isna().sum())
            if missing == 0:
                continue
            if column in CATEGORICAL_FEATURES:
                value = df[column].mode()[0]          # most common value
                df[column] = df[column].fillna(value)
                filled[column] = f"{missing} filled with most common value '{value}'"
            else:
                value = df[column].median()            # middle value, not affected by outliers
                df[column] = df[column].fillna(value)
                filled[column] = f"{missing} filled with median {value:.3f}"
        self.report["values_filled"] = filled
        if filled:
            for column, text in filled.items():
                self.add_step(f"Missing values in {column}: {text}")
        else:
            self.add_step("No missing values left to fill")
        return df

    # ---------- used by the model ----------
    def encode_categories(self, X):
        """One-hot encoding: the column 'class' becomes class_APO, class_AMO, ... with 0/1 values."""
        columns = [column for column in CATEGORICAL_FEATURES if column in X.columns]
        return pd.get_dummies(X, columns=columns, prefix=columns, dtype=int)

    def scale_features(self, X_train, X_test):
        """Learn the scale (mean and std) from training rows ONLY, then apply it to both sets."""
        self.scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(self.scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(self.scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
        self.logger.info("Scaler fitted on training rows only")
        return X_train_scaled, X_test_scaled

    def scale_new_data(self, X):
        """Scale new rows (e.g. from the Predict page) with the scale learned during training."""
        if self.scaler is None:
            raise ValueError("The scaler has not been fitted yet. Train the model first.")
        return pd.DataFrame(self.scaler.transform(X), columns=X.columns, index=X.index)
