"""Tests for core/model.py and core/pipeline.py (owner: Zoya Imran)."""

from core.cleaning import DataCleaner
from core.loader import DataLoader
from core.model import HazardModel
from core.pipeline import Pipeline


def cleaned_sample(raw_sample):
    return DataCleaner().clean(DataLoader().standardise_column_names(raw_sample))


def test_metrics_between_0_and_1_and_single_prediction(raw_sample):
    cleaned = cleaned_sample(raw_sample)
    model = HazardModel(n_trees=20)
    metrics = model.train(cleaned)
    for value in metrics.values():
        assert 0 <= value <= 1

    label, probability = model.predict_one(cleaned.iloc[0].to_dict())
    assert label in (0, 1)
    assert 0 <= probability <= 1


def test_model_never_uses_leakage_column(raw_sample):
    model = HazardModel(n_trees=10)
    model.train(cleaned_sample(raw_sample))
    assert "moid" not in model.feature_columns


def test_pipeline_runs_end_to_end(sample_csv):
    results = Pipeline().run(sample_csv, n_trees=10, save=False)
    assert results["cleaned"].isna().sum().sum() == 0
    assert "MODEL" in results["report_text"]
