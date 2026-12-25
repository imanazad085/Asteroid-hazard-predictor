"""
loader.py - DataLoader: reads a CSV file and checks it before we use it.

Checks (requirement B2):
  1. the file is a .csv file
  2. the file is not empty
  3. the file has all the columns we need
It also keeps only near-Earth asteroids (neo = "Y").
"""

import os

import pandas as pd

from core.config import DEFAULT_DATA_PATH, RAW_DATA_PATH, REQUIRED_COLUMNS
from core.logger import get_logger


class DataValidationError(Exception):
    """Raised when a file fails one of our checks. The message is shown to the user."""


class DataLoader:
    """Loads a CSV file and validates it."""

    def __init__(self, required_columns=None):
        self.required_columns = required_columns or REQUIRED_COLUMNS
        self.logger = get_logger("DataLoader")

    # ---------- the checks ----------
    def check_file_type(self, file_name):
        if not str(file_name).lower().endswith(".csv"):
            raise DataValidationError(f"'{file_name}' is not a CSV file. Please choose a .csv file.")

    def read_csv(self, source):
        try:
            return pd.read_csv(source, low_memory=False)
        except pd.errors.EmptyDataError:
            raise DataValidationError("The file is empty.")
        except Exception as error:
            raise DataValidationError(f"Could not read the file: {error}")

    def check_not_empty(self, df):
        if df.empty:
            raise DataValidationError("The file has column names but no rows of data.")

    def standardise_column_names(self, df):
        """Make column names lower case with no spaces, so 'H' and ' h ' both become 'h'."""
        df = df.copy()
        df.columns = [str(column).strip().lower() for column in df.columns]
        return df

    def check_required_columns(self, df):
        missing = [column for column in self.required_columns if column not in df.columns]
        if missing:
            raise DataValidationError(f"The file is missing these required columns: {', '.join(missing)}")

    # ---------- filtering ----------
    def filter_near_earth(self, df):
        """Keep only near-Earth objects. Our default file is already filtered, so this changes nothing there."""
        if "neo" not in df.columns:
            return df
        before = len(df)
        df = df[df["neo"].astype(str).str.strip().str.upper() == "Y"].copy()
        self.logger.info(f"Near-Earth filter kept {len(df)} of {before} rows")
        return df

    # ---------- main method ----------
    def load(self, source=None, file_name=None):
        """
        Load and validate a CSV file.
        source    : a file path, or an uploaded file. None means the default dataset.
        file_name : the name used for the file-type check (needed for uploaded files).
        """
        if source is None:
            source = DEFAULT_DATA_PATH
        if file_name is None:
            file_name = source if isinstance(source, str) else getattr(source, "name", "uploaded file")

        self.check_file_type(file_name)
        if isinstance(source, str) and not os.path.exists(source):
            raise DataValidationError(f"File not found: {source}")

        df = self.read_csv(source)
        self.check_not_empty(df)
        df = self.standardise_column_names(df)
        self.check_required_columns(df)
        df = self.filter_near_earth(df)
        if df.empty:
            raise DataValidationError("No near-Earth asteroids (neo = Y) were found in the file.")

        self.logger.info(f"Loaded {os.path.basename(str(file_name))}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df


def make_neo_subset(raw_path=RAW_DATA_PATH, output_path=DEFAULT_DATA_PATH, chunk_size=100_000):
    """
    Read the big Kaggle file (958,524 rows) in pieces of 100,000 rows,
    keep only near-Earth asteroids (neo = Y) and save them as a small CSV.
    Reading in pieces means even a laptop with little memory can do it.
    """
    logger = get_logger("make_neo_subset")
    if not os.path.exists(raw_path):
        raise DataValidationError(f"Raw dataset not found: {raw_path}. Download it from Kaggle first.")

    kept_parts = []
    total_rows = 0
    for chunk in pd.read_csv(raw_path, chunksize=chunk_size, low_memory=False):
        total_rows += len(chunk)
        kept_parts.append(chunk[chunk["neo"] == "Y"])

    subset = pd.concat(kept_parts, ignore_index=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    subset.to_csv(output_path, index=False)
    logger.info(f"Saved {len(subset)} near-Earth rows (out of {total_rows}) to {output_path}")
    return subset
