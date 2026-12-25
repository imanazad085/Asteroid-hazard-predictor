"""
config.py - all settings in one place.

If a column name or a file path changes, we only change it here,
and every other module picks up the new value.
"""

import os

# ---------- Folders and files ----------
# PROJECT_ROOT is the main project folder (the folder that contains app.py).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "dataset.csv")   # full Kaggle file (not on GitHub)
DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "asteroids_neo.csv")  # near-Earth subset we use
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "reports", "outputs")              # pipeline saves its results here
LOG_FILE = os.path.join(PROJECT_ROOT, "logs", "app.log")                   # log messages go here

# ---------- Columns ----------
TARGET = "pha"  # Potentially Hazardous Asteroid: Y (hazardous) or N (not hazardous)

# Numeric columns the model learns from
NUMERIC_FEATURES = ["h", "e", "a", "q", "i", "om", "w", "ad", "per_y"]

# Text (categorical) column the model learns from
CATEGORICAL_FEATURES = ["class"]

# A file must have these columns, otherwise the loader rejects it
REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]

# Data leakage: NASA uses MOID (closest distance to Earth's orbit) to DEFINE "hazardous".
# If the model sees it, it just copies NASA's rule, so we never use it as a feature.
# We keep it in the cleaned data only to SHOW the leakage experiment.
LEAKAGE_COLUMNS = ["moid"]

# Columns that are kept after cleaning. Everything else (IDs, names, dates,
# uncertainty "sigma" columns) is dropped because it does not describe the asteroid.
KEEP_COLUMNS = ["h", "diameter", "albedo", "diameter_sigma", "e", "a", "q", "i",
                "om", "w", "ad", "per_y", "moid", "class", "pha"]

# A column with more missing values than this (in percent) is dropped
MISSING_THRESHOLD = 50

# ---------- Model settings ----------
RANDOM_STATE = 42       # fixed number so we get the same result every run
DEFAULT_TREES = 100     # number of trees in the Random Forest
DEFAULT_TEST_SIZE = 0.2  # 20% of rows are kept aside for testing
DEFAULT_THRESHOLD = 0.5  # probability needed to call an asteroid "hazardous"

# ---------- Friendly names for the website ----------
COLUMN_LABELS = {
    "h": "H - absolute magnitude (brightness)",
    "diameter": "Diameter (km)",
    "albedo": "Albedo (how reflective)",
    "diameter_sigma": "Diameter uncertainty (km)",
    "e": "e - eccentricity (how stretched the orbit is)",
    "a": "a - semi-major axis (AU)",
    "q": "q - closest distance to the Sun (AU)",
    "i": "i - inclination (degrees)",
    "om": "om - longitude of ascending node (degrees)",
    "w": "w - argument of perihelion (degrees)",
    "ad": "ad - farthest distance from the Sun (AU)",
    "per_y": "Orbital period (years)",
    "moid": "MOID - closest distance to Earth's orbit (AU)",
    "class": "Orbit class",
    "pha": "Hazardous (1 = yes, 0 = no)",
}

ORBIT_CLASS_NAMES = {
    "APO": "Apollo",
    "AMO": "Amor",
    "ATE": "Aten",
    "IEO": "Atira",
}
