"""Tests for core/analysis.py (owner: Iman Azad)."""

import pandas as pd

from core.analysis import DataAnalyzer


def test_finds_obvious_outlier():
    df = pd.DataFrame({"h": [20, 21, 22, 21, 20, 22, 21, 500], "pha": [0, 1, 0, 0, 1, 0, 0, 1]})
    table = DataAnalyzer().find_outliers(df)
    assert table.loc[table["column"] == "h", "outliers"].iloc[0] == 1

    without = DataAnalyzer().remove_outliers(df, "h")
    assert 500 not in without["h"].values


def test_statistics_and_correlation():
    df = pd.DataFrame({"h": [1, 2, 3, 4], "q": [2, 4, 6, 8], "pha": [0, 0, 1, 1]})
    analyzer = DataAnalyzer()
    corr = analyzer.correlation(df)
    assert corr.shape == (3, 3)
    assert corr.loc["h", "q"] == 1.0                       # q is exactly 2 x h
    balance = analyzer.class_balance(df)
    assert balance["count"].sum() == 4
    assert balance["percent"].sum() == 100
