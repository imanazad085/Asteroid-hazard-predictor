"""
model.py - HazardModel: trains and tests one Scikit-learn model (requirement B6).

Steps in train():
  1. pick the feature columns (X) and the target column pha (y)
  2. one-hot encode the orbit class
  3. split into training rows and test rows (stratified, so both have hazardous asteroids)
  4. scale the numbers (the scaler learns from training rows only)
  5. fit a Random Forest with balanced class weights (hazardous asteroids are rare)
  6. predict the test rows and calculate accuracy, precision, recall and F1
  7. compare with a "baseline" that always says "not hazardous"
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from core.cleaning import DataCleaner
from core.config import (CATEGORICAL_FEATURES, DEFAULT_TEST_SIZE, DEFAULT_THRESHOLD, DEFAULT_TREES,
                         LEAKAGE_COLUMNS, NUMERIC_FEATURES, RANDOM_STATE, TARGET)
from core.logger import get_logger


def calculate_metrics(y_true, y_pred):
    """The four numbers we report. zero_division=0 avoids an error when nothing is predicted as hazardous."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


class HazardModel:
    """Random Forest that predicts whether a near-Earth asteroid is hazardous."""

    def __init__(self, n_trees=DEFAULT_TREES, test_size=DEFAULT_TEST_SIZE,
                 threshold=DEFAULT_THRESHOLD, use_leakage_column=False):
        self.n_trees = n_trees
        self.test_size = test_size
        self.threshold = threshold
        self.use_leakage_column = use_leakage_column

        # Normally we use only NUMERIC_FEATURES. The leakage experiment adds moid on purpose.
        self.features = NUMERIC_FEATURES + (LEAKAGE_COLUMNS if use_leakage_column else [])

        # Composition: the model HAS a DataCleaner and uses it for encoding and scaling
        self.cleaner = DataCleaner()
        self.logger = get_logger("HazardModel")

        self.model = None
        self.feature_columns = []
        self.metrics = {}
        self.baseline_metrics = {}

    def check_data(self, df):
        needed = self.features + CATEGORICAL_FEATURES + [TARGET]
        missing = [column for column in needed if column not in df.columns]
        if missing:
            raise ValueError(f"Cannot train: missing columns {missing}")
        if df[TARGET].nunique() < 2:
            raise ValueError("Cannot train: the data needs both hazardous and non-hazardous asteroids")

    def train(self, df):
        self.check_data(df)

        # 1-2. features and target, with one-hot encoding
        X = self.cleaner.encode_categories(df[self.features + CATEGORICAL_FEATURES])
        y = df[TARGET]
        self.feature_columns = list(X.columns)

        # 3. train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=RANDOM_STATE)
        self.train_rows = len(X_train)
        self.test_rows = len(X_test)

        # 4. scaling (fitted on training rows only)
        X_train, X_test = self.cleaner.scale_features(X_train, X_test)

        # 5. the model
        self.model = RandomForestClassifier(n_estimators=self.n_trees, class_weight="balanced",
                                            random_state=RANDOM_STATE, n_jobs=-1)
        self.model.fit(X_train, y_train)

        # 6. probabilities for the test rows (used by evaluate)
        self.y_test = y_test
        self.test_probabilities = self.model.predict_proba(X_test)[:, 1]

        # 7. baseline: always predicts the most common answer ("not hazardous")
        baseline = DummyClassifier(strategy="most_frequent")
        baseline.fit(X_train, y_train)
        self.baseline_predictions = baseline.predict(X_test)

        self.feature_importance = pd.Series(self.model.feature_importances_, index=self.feature_columns)
        self.feature_importance = self.feature_importance.sort_values(ascending=False)

        self.logger.info(f"Trained Random Forest: {self.n_trees} trees, {self.train_rows} train rows, "
                         f"{self.test_rows} test rows, features={self.features}")
        return self.evaluate()

    def evaluate(self, threshold=None):
        """Turn probabilities into yes/no with the threshold, then calculate the metrics."""
        if self.model is None:
            raise ValueError("Train the model first")
        if threshold is not None:
            self.threshold = threshold

        y_pred = (self.test_probabilities >= self.threshold).astype(int)
        self.metrics = calculate_metrics(self.y_test, y_pred)
        self.baseline_metrics = calculate_metrics(self.y_test, self.baseline_predictions)
        self.confusion = confusion_matrix(self.y_test, y_pred, labels=[0, 1])
        self.logger.info(f"Threshold {self.threshold}: {self.metrics}")
        return self.metrics

    def predict_one(self, values):
        """
        Predict one asteroid.
        values: dictionary like {"h": 21.5, "e": 0.4, ..., "class": "APO"}
        Returns (label, probability) where label is 1 = hazardous, 0 = not hazardous.
        """
        if self.model is None:
            raise ValueError("Train the model first")
        row = pd.DataFrame([values])
        X = self.cleaner.encode_categories(row[self.features + CATEGORICAL_FEATURES])
        # make sure the columns match training (e.g. class_ATE exists even if not chosen)
        X = X.reindex(columns=self.feature_columns, fill_value=0)
        X = self.cleaner.scale_new_data(X)

        probability = float(self.model.predict_proba(X)[0, 1])
        label = int(probability >= self.threshold)
        self.logger.info(f"Prediction: label={label}, probability={probability:.3f}")
        return label, probability
