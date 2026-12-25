"""
pipeline.py - Pipeline: runs every step from start to end (requirement B5).

    load -> validate -> clean -> analyze -> split/train/evaluate -> save output

Pipeline uses the other classes (composition): it HAS a DataLoader,
a DataCleaner, a DataAnalyzer and a HazardModel.
The website (app.py) only talks to this file and to the classes it returns.
"""

import os
from datetime import datetime

from core.analysis import DataAnalyzer
from core.cleaning import DataCleaner
from core.config import (DEFAULT_TEST_SIZE, DEFAULT_THRESHOLD, DEFAULT_TREES, MISSING_THRESHOLD,
                         OUTPUT_DIR)
from core.loader import DataLoader
from core.logger import get_logger
from core.model import HazardModel


class Pipeline:
    """Connects loader, cleaner, analyzer and model."""

    def __init__(self, missing_threshold=MISSING_THRESHOLD):
        self.loader = DataLoader()
        self.cleaner = DataCleaner(missing_threshold)
        self.analyzer = DataAnalyzer()
        self.model = None
        self.logger = get_logger("Pipeline")

    def load_data(self, source=None, file_name=None):
        return self.loader.load(source, file_name)

    def clean_data(self, df):
        return self.cleaner.clean(df)

    def load_and_clean(self, source=None, file_name=None):
        """Load + clean in one call. Returns (raw data, cleaned data, cleaning report)."""
        raw = self.load_data(source, file_name)
        cleaned = self.clean_data(raw)
        return raw, cleaned, self.cleaner.get_report()

    def analyze_data(self, df):
        return self.analyzer.process(df)

    def train_model(self, df, n_trees=DEFAULT_TREES, test_size=DEFAULT_TEST_SIZE,
                    threshold=DEFAULT_THRESHOLD, use_leakage_column=False):
        self.model = HazardModel(n_trees, test_size, threshold, use_leakage_column)
        self.model.train(df)
        return self.model

    def save_outputs(self, cleaned_df, report_text, folder=OUTPUT_DIR):
        """Save the cleaned data and the summary report as files."""
        os.makedirs(folder, exist_ok=True)
        data_path = os.path.join(folder, "cleaned_asteroids.csv")
        report_path = os.path.join(folder, "summary_report.txt")
        cleaned_df.to_csv(data_path, index=False)
        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report_text)
        self.logger.info(f"Saved outputs to {folder}")
        return data_path, report_path

    def run(self, source=None, file_name=None, n_trees=DEFAULT_TREES, test_size=DEFAULT_TEST_SIZE,
            threshold=DEFAULT_THRESHOLD, save=True):
        """Run the whole pipeline and return every result in one dictionary."""
        try:
            raw, cleaned, cleaning_report = self.load_and_clean(source, file_name)
            analysis = self.analyze_data(cleaned)
            model = self.train_model(cleaned, n_trees, test_size, threshold)
            report_text = build_summary_report(cleaning_report, analysis, model)
            paths = self.save_outputs(cleaned, report_text) if save else None
        except Exception as error:
            self.logger.error(f"Pipeline failed: {error}")
            raise

        self.logger.info("Pipeline finished")
        return {
            "raw": raw,
            "cleaned": cleaned,
            "cleaning_report": cleaning_report,
            "analysis": analysis,
            "model": model,
            "report_text": report_text,
            "saved_files": paths,
        }


def build_summary_report(cleaning_report, analysis, model):
    """Write a plain-text summary of the whole project run (used for the download button)."""
    lines = [
        "ASTEROID HAZARD PREDICTOR - SUMMARY REPORT",
        f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "1. DATA CLEANING",
        f"   Rows: {cleaning_report['rows_before']} -> {cleaning_report['rows_after']}",
        f"   Columns: {cleaning_report['columns_before']} -> {cleaning_report['columns_after']}",
    ]
    lines += [f"   - {step}" for step in cleaning_report["steps"]]

    lines += ["", "2. CLASS BALANCE"]
    for _, row in analysis["class_balance"].iterrows():
        lines.append(f"   {row['label']}: {row['count']} ({row['percent']}%)")

    lines += ["", "3. OUTLIERS (IQR rule, top 5 columns)"]
    for _, row in analysis["outliers"].head(5).iterrows():
        lines.append(f"   {row['column']}: {row['outliers']} outliers ({row['percent']}%)")

    if model is not None:
        lines += [
            "",
            "4. MODEL: Random Forest (balanced class weights)",
            f"   Features: {', '.join(model.features)} + orbit class",
            f"   Trees: {model.n_trees} | Test size: {model.test_size} | Threshold: {model.threshold}",
            f"   Training rows: {model.train_rows} | Test rows: {model.test_rows}",
            "",
            "   Metric       Model    Baseline (always 'not hazardous')",
        ]
        for name in ["accuracy", "precision", "recall", "f1"]:
            lines.append(f"   {name:<12} {model.metrics[name]:.3f}    {model.baseline_metrics[name]:.3f}")
        tn, fp, fn, tp = model.confusion.ravel()
        lines += [
            "",
            f"   Confusion matrix: correct safe={tn}, false alarms={fp}, missed hazardous={fn}, caught hazardous={tp}",
            "   Top 3 features: " + ", ".join(model.feature_importance.head(3).index),
            "",
            "5. NOTE ON DATA LEAKAGE",
            "   MOID is not used as a feature, because NASA uses it to define 'hazardous'.",
            "   The scaler is fitted on the training rows only.",
        ]
    return "\n".join(lines)


def run_pipeline(source=None, file_name=None, **settings):
    """Short way to run everything: results = run_pipeline()"""
    return Pipeline().run(source, file_name, **settings)
