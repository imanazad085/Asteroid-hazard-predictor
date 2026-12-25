"""
conftest.py - shared test data.

pytest automatically gives these "fixtures" to any test that asks for them by name.
The fake table is small (82 rows) so all tests finish in a few seconds,
and it contains problems on purpose: missing values, duplicates, a mostly-empty column.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_sample():
    """A small fake asteroid table that looks like the Kaggle file."""
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({
        "id": [f"a{i}" for i in range(n)],
        "full_name": [f"Asteroid {i}" for i in range(n)],
        "neo": ["Y"] * n,
        "pha": ["Y" if i % 4 == 0 else "N" for i in range(n)],
        "H": rng.uniform(15, 28, n),                                     # upper case, like the real file
        "diameter": [np.nan] * (n - 5) + list(rng.uniform(0.1, 5, 5)),  # 94% empty
        "e": rng.uniform(0, 0.9, n),
        "a": rng.uniform(0.6, 4, n),
        "q": rng.uniform(0.1, 1.3, n),
        "i": rng.uniform(0, 40, n),
        "om": rng.uniform(0, 360, n),
        "w": rng.uniform(0, 360, n),
        "ad": rng.uniform(1, 6, n),
        "per_y": rng.uniform(0.5, 8, n),
        "moid": rng.uniform(0, 0.5, n),
        "class": rng.choice(["APO", "AMO", "ATE"], n),
    })
    df.loc[3, "H"] = np.nan        # a missing number
    df.loc[5, "class"] = np.nan    # a missing category
    df.loc[7, "pha"] = np.nan      # a row with no answer
    df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)   # two duplicate rows
    return df


@pytest.fixture
def sample_csv(tmp_path, raw_sample):
    """The fake table saved as a CSV file in a temporary folder."""
    path = tmp_path / "sample.csv"
    raw_sample.to_csv(path, index=False)
    return str(path)
