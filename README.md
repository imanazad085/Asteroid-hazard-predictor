# ☄️ Asteroid Hazard Predictor

A data analytics web app for **near-Earth asteroids**. It loads and cleans NASA JPL asteroid data,
shows charts and statistics, and uses a **Random Forest** model to predict whether an asteroid is a
**Potentially Hazardous Asteroid (PHA)**.

*Programming for Artificial Intelligence - Lab 14 AI Mini Project (Semester III, AI & Robotics)*

## Team

| Member | Roll no. | Backend | Frontend |
|---|---|---|---|
| Bibi Amna Irshad | Fa25b2-rai-073 | `core/loader.py`, `core/cleaning.py`, loader + cleaning tests | Data page (upload, cleaning summary, download) |
| Iman Azad | Fa25b2-rai-085 | `core/analysis.py`, `core/plots.py`, analysis test | Explore page (charts, controls) |
| Zoya Imran | Fa25b2-rai-000 *(check roll no.)* | `core/model.py`, `core/pipeline.py`, model + pipeline tests | Model and Predict pages |

Shared: `core/base.py`, `core/config.py`, `core/logger.py`, README, report, viva preparation.

## Problem

NASA labels a small number of near-Earth asteroids as *potentially hazardous*, based on their size
(brightness) and how close their orbit comes to Earth's orbit. The raw catalogue is huge and full of
missing values. This app cleans the data, explains it with charts, and predicts the hazard label from
an asteroid's brightness and orbit. It is a learning and screening tool; NASA's official list decides.

## Dataset

| | |
|---|---|
| Name | NASA JPL Asteroid Dataset |
| Kaggle URL | https://www.kaggle.com/datasets/sakhawat18/asteroid-dataset |
| Author | Sakhawat18 (data from NASA JPL Small-Body Database) |
| Licence | Open Database License (ODbL) 1.0 - https://opendatacommons.org/licenses/odbl/1-0/ |
| Original size | 958,524 rows, 45 columns (`dataset.csv`, 456 MB unzipped) |
| Our subset | **22,895 rows, 45 columns** - near-Earth objects only (`neo = Y`), `data/asteroids_neo.csv` (10.9 MB) |
| Target | `pha` (Y / N) - binary classification |

**Why a subset?** The full file is too big for GitHub (100 MB limit) and too slow for a web app, and
our project is about near-Earth asteroids anyway. To re-create the subset, put the Kaggle
`dataset.csv` in `data/raw/` and run Part 2 of the notebook (it calls `make_neo_subset()` in
`core/loader.py`, which reads the big file in pieces of 100,000 rows and keeps rows with `neo = Y`).

### Data problems we found and how we fixed them

| Problem (real numbers) | Fix | Why |
|---|---|---|
| `diameter`, `albedo`, `diameter_sigma` are ~96% empty | Drop the column (rule: more than 50% empty) | Filling 96% of a column with a guess would invent most of it |
| `h` has 11 missing values | Fill with the median (23.1) | Few gaps; the median is not affected by outliers |
| 1 row has no `pha` label | Drop the row | We cannot learn from a row without an answer |
| 30 columns are IDs, names, dates or uncertainties | Drop them | They do not describe the asteroid |
| `pha` is text (Y/N), `class` is text | `pha` -> 1/0, `class` -> one-hot columns | Models need numbers |
| Duplicates | Checked: 0 found | - |
| Outliers (e.g. `i`: 815, `q`: 548, `a` up to 352 AU) | Detected with the IQR rule; can be hidden in charts; kept for the model | They are real asteroids, and Random Forests are not thrown off by extreme values |
| Imbalance: only 9% are hazardous | `class_weight="balanced"`, stratified split, report recall and F1 | Accuracy alone is misleading |

## Project structure

```
asteroid-hazard-predictor/
├── Asteroid_Hazard_Predictor.ipynb   # master notebook: writes every file and runs every step
├── app.py                            # Streamlit frontend (only calls the backend)
├── core/                             # backend package
│   ├── config.py     settings and column lists
│   ├── logger.py     logging to logs/app.log
│   ├── base.py       BaseProcessor (parent class)
│   ├── loader.py     DataLoader + validation + near-Earth filter
│   ├── cleaning.py   DataCleaner (child of BaseProcessor)
│   ├── analysis.py   DataAnalyzer (child of BaseProcessor)
│   ├── plots.py      all Matplotlib charts
│   ├── model.py      HazardModel (Random Forest)
│   └── pipeline.py   Pipeline (uses all classes above)
├── data/
│   ├── asteroids_neo.csv        near-Earth subset (default dataset)
│   ├── examples/                files to test the upload (good and bad)
│   └── raw/                     full Kaggle file (not on GitHub)
├── tests/                        12 pytest tests
├── reports/
│   ├── outputs/                  cleaned data + summary report saved by the pipeline
│   └── screenshots/              screenshots of the app
├── .streamlit/config.toml        app theme
├── requirements.txt
└── README.md
```

## How to run (Windows PowerShell)

You need **Python 3.11 or newer**.

```powershell
cd asteroid-hazard-predictor
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Notebook** (all the code and every step, top to bottom). Start it this way so it uses the venv's Python;
in VS Code, open the `.ipynb` file and pick the `venv` interpreter as the kernel:

```powershell
.\venv\Scripts\python.exe -m notebook Asteroid_Hazard_Predictor.ipynb
```

**Website** (opens in the browser at http://localhost:8501):

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

**Tests:**

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

## The app

The pages are in the menu bar at the top. The data is chosen on the Data page, and every other page uses that same data.

| Page | What it shows | Controls |
|---|---|---|
| Home | What the project does, key numbers, links to every step | - |
| Data | Cleaning steps, missing values, previews | "Choose your data" card: default data or CSV upload, missing-value slider; **download cleaned CSV** |
| Explore | Histogram, bar chart, scatter plot, box plot, correlation heatmap + statistics tables | Chart-type buttons, column dropdowns, "remove outliers" switch |
| Model | Accuracy, precision, recall, F1 vs baseline, confusion matrix, feature importance | Test-size, trees and threshold sliders, leakage-demo checkbox, **download summary report** |
| Predict | "Hazardous / Not hazardous" with probability, updated as you type | Inputs for every feature, example asteroids |

## Model and results

Random Forest (100 trees, `class_weight="balanced"`), stratified 80/20 split, threshold 0.5,
features `h, e, a, q, i, om, w, ad, per_y` + orbit class (one-hot).

| Metric (4,579 test rows) | Our model | Baseline (always "not hazardous") | With MOID (leakage demo) |
|---|---|---|---|
| Accuracy | 0.938 | 0.910 | 0.997 |
| Precision | 0.617 | 0.000 | 0.981 |
| Recall | 0.821 | 0.000 | 0.988 |
| F1-score | 0.705 | 0.000 | 0.984 |

- The baseline is 91% accurate while catching **zero** hazardous asteroids, which is why we look at recall and F1.
- Our model catches 339 of 413 hazardous test asteroids (recall 0.82), with 210 false alarms.
- Lowering the threshold to 0.3 raises recall to 0.97 but precision falls to 0.48.
- The most important feature is `h` (brightness). NASA's rule only counts asteroids with H ≤ 22 as hazardous, and the histogram on the Explore page shows this cut-off clearly.

## Data leakage - how we avoided it

1. **MOID is not a feature.** NASA defines "hazardous" partly with MOID (closest distance to Earth's orbit).
   With MOID the model scores 0.997, because it just copies NASA's rule. The app's leakage checkbox shows this.
2. **Scaling is fitted on training rows only** (`DataCleaner.scale_features`), then applied to the test rows.
3. Known small leak: the 11 missing `h` values are filled with the median of the whole dataset before the
   split. It affects 0.05% of the values, so the effect is negligible.

## Requirements checklist

| # | Where |
|---|---|
| B1 3+ classes, inheritance, composition | `DataLoader`, `BaseProcessor` -> `DataCleaner`, `DataAnalyzer` (inheritance); `Pipeline` and `HazardModel` use other classes (composition) |
| B2 Loading with validation | `core/loader.py`: file type, empty file, required columns |
| B3 Cleaning | `core/cleaning.py`: missing values, duplicates, type conversion, one-hot encoding, scaling |
| B4 Analysis | `core/analysis.py`: statistics, correlation, IQR outliers |
| B5 Pipeline | `core/pipeline.py`: load -> clean -> analyze -> train -> save output |
| B6 Scikit-learn model | `core/model.py`: train/test split, fit, predict, accuracy/precision/recall/F1 |
| B7 Exceptions, logging, modules | `DataValidationError`, try/except in loader, pipeline and app; `logs/app.log`; 9 modules |
| F1 Streamlit | `app.py` |
| F2 Upload or default data | Data page, "Choose your data" card |
| F3 4+ chart types | histogram, bar, scatter, box, heatmap (+ confusion matrix, feature importance) |
| F4 Interactive controls | dropdowns, sliders, checkbox, switch, chart-type buttons |
| F5 Results with metric | Model page and Predict page |
| F6 Download | cleaned CSV (Data page), summary report (Model page) |

## Limitations

- The model cannot see MOID, so it must guess the distance to Earth's orbit from the other orbit values.
  This is why it misses about 1 in 5 hazardous asteroids at threshold 0.5.
- The data is a 2020-era snapshot of the JPL catalogue.
- Results depend on library versions (a different scikit-learn gave different scores), so `requirements.txt` pins exact versions.

## AI tools and online sources (academic integrity)

> **Review and edit this section before submitting.**

- **Claude (Anthropic AI assistant)** was used to help plan the project, explore the dataset, write and
  explain the code, and draft this README. Every member has run the code, read their own modules line by
  line, and can explain them in the viva.
- Documentation used: pandas, Matplotlib, scikit-learn and Streamlit official docs.
- Dataset: Kaggle (link above).
