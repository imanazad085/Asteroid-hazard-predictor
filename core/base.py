"""
base.py - BaseProcessor, the parent class.

DataCleaner and DataAnalyzer both inherit from BaseProcessor (inheritance).
The parent gives them shared tools: a logger, a report and a check that the
data is a real, non-empty table. Each child writes its own process() method.
"""

import pandas as pd

from core.logger import get_logger


class BaseProcessor:
    """Parent class for every class that works on a DataFrame."""

    def __init__(self, name):
        self.name = name
        self.logger = get_logger(name)
        self.report = {}   # numbers we want to show later (e.g. "duplicates_removed": 3)
        self.steps = []    # plain-English list of what was done

    def check_dataframe(self, df):
        """Stop early with a clear message if the data is not usable."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{self.name} expected a pandas DataFrame, got {type(df).__name__}")
        if df.empty:
            raise ValueError(f"{self.name} received an empty table")

    def add_step(self, text):
        """Remember one step and write it to the log."""
        self.steps.append(text)
        self.logger.info(text)

    def get_report(self):
        """Return the report numbers and steps together."""
        report = dict(self.report)
        report["steps"] = list(self.steps)
        return report

    def process(self, df):
        """Each child class must write its own version of this method."""
        raise NotImplementedError("Child classes must define process()")
