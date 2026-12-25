"""Tests for core/loader.py (owner: Bibi Amna Irshad)."""

import pytest

from core.loader import DataLoader, DataValidationError


def test_rejects_wrong_file_type(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("h,e\n20,0.5\n")
    with pytest.raises(DataValidationError, match="not a CSV"):
        DataLoader().load(str(path))


def test_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(DataValidationError, match="empty"):
        DataLoader().load(str(empty))

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("h,e,a,q,i,om,w,ad,per_y,class,pha\n")
    with pytest.raises(DataValidationError, match="no rows"):
        DataLoader().load(str(header_only))


def test_rejects_missing_columns(tmp_path):
    path = tmp_path / "few_columns.csv"
    path.write_text("h,e\n20,0.5\n")
    with pytest.raises(DataValidationError, match="missing these required columns"):
        DataLoader().load(str(path))


def test_loads_valid_file(sample_csv):
    df = DataLoader().load(sample_csv)
    assert len(df) == 82
    assert "h" in df.columns   # 'H' was renamed to lower case
