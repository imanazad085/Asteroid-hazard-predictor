"""
analysis.py - DataAnalyzer: describes the cleaned data (requirement B4).

  describe()           - mean, median, min, max ... of every numeric column
  class_balance()      - how many asteroids are hazardous vs not
  correlation()        - how strongly the numeric columns move together
  find_outliers()      - outliers with the IQR rule
  remove_outliers()    - a copy of the data without the outliers of one column
  hazard_by_orbit_class() - hazardous share for each orbit class
  missing_values_table()  - missing values per column (used on the Data page)
  typical_asteroid() / example_asteroid() - values to fill the Predict form
"""

import pandas as pd

from core.base import BaseProcessor
from core.config import TARGET


class DataAnalyzer(BaseProcessor):
    """Analyses the cleaned data. Child class of BaseProcessor."""

    def __init__(self):
        super().__init__("DataAnalyzer")

    def process(self, df):
        """Run every analysis and return the results in one dictionary."""
        self.check_dataframe(df)
        results = {
            "describe": self.describe(df),
            "class_balance": self.class_balance(df),
            "correlation": self.correlation(df),
            "outliers": self.find_outliers(df),
            "by_orbit_class": self.hazard_by_orbit_class(df),
        }
        self.add_step("Calculated statistics, correlation, outliers and orbit-class summary")
        return results

    def numeric_columns(self, df):
        """All number columns except the target."""
        return [column for column in df.select_dtypes(include="number").columns if column != TARGET]

    def describe(self, df):
        table = df[self.numeric_columns(df)].describe().T
        table["median"] = df[self.numeric_columns(df)].median()
        return table.round(3)

    def class_balance(self, df):
        counts = df[TARGET].value_counts().sort_index()
        table = pd.DataFrame({
            "label": ["Not hazardous" if value == 0 else "Hazardous" for value in counts.index],
            "count": counts.values,
        })
        table["percent"] = (table["count"] / table["count"].sum() * 100).round(2)
        return table

    def correlation(self, df):
        return df[self.numeric_columns(df) + [TARGET]].corr().round(3)

    def iqr_limits(self, series):
        """IQR rule: a value is an outlier if it is below Q1 - 1.5*IQR or above Q3 + 1.5*IQR."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        return q1 - 1.5 * iqr, q3 + 1.5 * iqr

    def find_outliers(self, df, columns=None):
        columns = columns or self.numeric_columns(df)
        rows = []
        for column in columns:
            lower, upper = self.iqr_limits(df[column])
            count = int(((df[column] < lower) | (df[column] > upper)).sum())
            rows.append({
                "column": column,
                "lower_limit": round(lower, 3),
                "upper_limit": round(upper, 3),
                "outliers": count,
                "percent": round(count / len(df) * 100, 2),
            })
        return pd.DataFrame(rows).sort_values("outliers", ascending=False).reset_index(drop=True)

    def remove_outliers(self, df, column):
        lower, upper = self.iqr_limits(df[column])
        return df[(df[column] >= lower) & (df[column] <= upper)]

    def hazard_by_orbit_class(self, df):
        if "class" not in df.columns:
            return pd.DataFrame()
        table = df.groupby("class")[TARGET].agg(["count", "sum"]).reset_index()
        table.columns = ["orbit_class", "asteroids", "hazardous"]
        table["hazardous_percent"] = (table["hazardous"] / table["asteroids"] * 100).round(2)
        return table.sort_values("asteroids", ascending=False).reset_index(drop=True)

    def missing_values_table(self, df):
        """How many values are missing in each column (only columns with gaps)."""
        table = pd.DataFrame({"missing": df.isna().sum(), "percent": (df.isna().mean() * 100).round(2)})
        table = table[table["missing"] > 0].sort_values("missing", ascending=False)
        return table.rename_axis("column").reset_index()

    def typical_asteroid(self, df, features):
        """Median of every number column and the most common orbit class - a 'typical' asteroid."""
        values = {column: float(df[column].median()) for column in features if column != "class"}
        values["class"] = df["class"].mode()[0]
        return values

    def example_asteroid(self, df, hazardous, features):
        """Return one real asteroid (as a dictionary) to fill the Predict form."""
        group = df[df[TARGET] == (1 if hazardous else 0)]
        if group.empty:
            group = df
        # pick the asteroid whose brightness h is closest to the group's median
        middle = (group["h"] - group["h"].median()).abs().idxmin()
        return group.loc[middle, features].to_dict()
