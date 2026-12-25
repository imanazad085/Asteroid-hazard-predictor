"""
app.py - the website (Streamlit frontend).

This file only SHOWS things. All the real work - loading, cleaning, analysis,
the model and the charts - is done by the backend in the core/ folder.
The app calls the backend through the Pipeline class (see core/pipeline.py).

The pages are in the menu bar at the top (st.navigation).
The data is chosen on the Data page, and every other page uses that same data.

Run it with:   streamlit run app.py
"""

import io

import matplotlib.pyplot as plt
import streamlit as st

from core import plots
from core.config import (COLUMN_LABELS, DEFAULT_TEST_SIZE, DEFAULT_THRESHOLD, DEFAULT_TREES,
                         MISSING_THRESHOLD, NUMERIC_FEATURES, ORBIT_CLASS_NAMES)
from core.loader import DataValidationError
from core.pipeline import Pipeline, build_summary_report

st.set_page_config(page_icon="☄️", layout="wide")

DEFAULT_SOURCE = "Default dataset"
UPLOAD_SOURCE = "My own CSV"

# The chart types on the Explore page, each with its icon
CHART_TYPES = {
    "Histogram": ":material/bar_chart:",
    "Bar chart": ":material/stacked_bar_chart:",
    "Scatter plot": ":material/scatter_plot:",
    "Box plot": ":material/candlestick_chart:",
    "Correlation heatmap": ":material/grid_on:",
}


# ------------------------------------------------------------------
# Backend calls. @st.cache_... remembers the result, so the work is
# not repeated every time the user clicks something.
# max_entries keeps only the last few results, so memory does not keep growing
# (every slider position would otherwise keep its own trained model in memory).
# ------------------------------------------------------------------
@st.cache_data(max_entries=3, show_spinner="Loading and cleaning the data...")
def load_and_clean(file_bytes, file_name, missing_threshold):
    source = io.BytesIO(file_bytes) if file_bytes is not None else None
    return Pipeline(missing_threshold).load_and_clean(source, file_name)


@st.cache_data(max_entries=3, show_spinner="Analysing the data...")
def analyze(cleaned):
    return Pipeline().analyze_data(cleaned)


@st.cache_resource(max_entries=3, show_spinner="Training the Random Forest...")
def train(cleaned, n_trees, test_size, use_leakage_column):
    return Pipeline().train_model(cleaned, n_trees, test_size, use_leakage_column=use_leakage_column)


def get_data():
    """Every page calls this. It loads and cleans the data chosen on the Data page.

    The choices are kept in st.session_state, so they stay the same when you change page.
    """
    source = st.session_state.get("data_source", DEFAULT_SOURCE)
    missing_threshold = st.session_state.get("missing_threshold", MISSING_THRESHOLD)
    upload = st.session_state.get("upload")   # the uploaded file, saved by the Data page

    if source == UPLOAD_SOURCE and upload is None:
        st.info("You chose to use your own CSV file, but no file is uploaded yet.",
                icon=":material/upload_file:")
        st.page_link(DATA_PAGE, label="Upload it on the Data page", icon=":material/arrow_forward:")
        st.stop()

    try:
        if source == UPLOAD_SOURCE:
            raw, cleaned, report = load_and_clean(upload["bytes"], upload["name"], missing_threshold)
            return raw, cleaned, report, upload["name"]
        raw, cleaned, report = load_and_clean(None, None, missing_threshold)
        return raw, cleaned, report, "default near-Earth dataset (data/asteroids_neo.csv)"
    except DataValidationError as error:
        st.error(str(error), title="This file cannot be used", icon=":material/error:")
        st.stop()


# ------------------------------------------------------------------
# Small helpers for the layout
# ------------------------------------------------------------------
def page_header(title, icon, subtitle):
    st.title(title, icon=icon)
    st.caption(subtitle)


def show_chart(fig, alt):
    st.pyplot(fig, alt=alt)
    plt.close(fig)   # free the memory used by the chart


def pretty(column):
    return COLUMN_LABELS.get(column, column)


def fill_form(values):
    """Put values into the Predict boxes."""
    for feature, value in values.items():
        st.session_state[f"input_{feature}"] = str(value) if feature == "class" else float(value)


# ------------------------------------------------------------------
# Page 0: Home
# ------------------------------------------------------------------
def home_page():
    st.title("Asteroid Hazard Predictor", icon="☄️")
    st.markdown("Can a computer tell which **near-Earth asteroids** could one day be dangerous for Earth? "
                "This website cleans NASA's asteroid data, shows it in charts, and trains a "
                "**Random Forest** that answers *hazardous* or *not hazardous*.")

    raw, cleaned, report, source_name = get_data()
    analysis = analyze(cleaned)
    balance = analysis["class_balance"].set_index("label")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Near-Earth asteroids", f"{len(cleaned):,}", icon=":material/public:", border=True)
    col2.metric("Hazardous", f"{balance.loc['Hazardous', 'count']:,}  ({balance.loc['Hazardous', 'percent']}%)",
                icon=":material/warning:", border=True)
    col3.metric("Orbit classes", cleaned["class"].nunique(), icon=":material/rocket_launch:", border=True)
    col4.metric("Missing values after cleaning", f"{report['missing_after']:,}",
                icon=":material/check_circle:", border=True)
    st.caption(f"Data in use: {source_name}. You can change it on the Data page.")

    st.subheader("How it works", icon=":material/lightbulb:")
    steps = [
        (DATA_PAGE, "1. Clean the data",
         "Use the NASA data or upload your own CSV, then see every cleaning step."),
        (EXPLORE_PAGE, "2. Explore",
         "Five chart types and statistics that compare hazardous and safe asteroids."),
        (MODEL_PAGE, "3. Train the model",
         "Move the sliders for trees, test size and threshold, and watch the scores change."),
        (PREDICT_PAGE, "4. Predict",
         "Type in the orbit of an asteroid and get the answer straight away."),
    ]
    for column, (page, title, text) in zip(st.columns(4), steps):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(text)
            st.space("stretch")
            st.page_link(page, label=f"Open {page.title}", icon=page.icon)

    st.caption("Team: Bibi Amna Irshad · Iman Azad · Zoya Imran. "
               "Data: NASA JPL Asteroid Dataset (Kaggle, Sakhawat18).")


# ------------------------------------------------------------------
# Page 1: Data
# ------------------------------------------------------------------
def data_page():
    page_header("Data", ":material/database:",
                "Choose the data, then see how it is checked, filtered to near-Earth asteroids and cleaned.")

    # ----- choose the data (default file or upload) -----
    # persist_state="session" keeps the choice when you go to another page and come back
    with st.container(border=True):
        st.markdown("**Choose your data**")
        left, right = st.columns(2, gap="large")
        with left:
            source = st.segmented_control("Data source", [DEFAULT_SOURCE, UPLOAD_SOURCE], default=DEFAULT_SOURCE,
                                          required=True, key="data_source", persist_state="session")
            if source == UPLOAD_SOURCE:
                # type=None on purpose: our own loader checks the file type and shows a clear message
                uploaded = st.file_uploader("Choose a CSV file", type=None)
                if uploaded is not None:
                    # keep the file in session_state, so the other pages can use it too
                    st.session_state["upload"] = {"name": uploaded.name, "bytes": uploaded.getvalue()}
                elif "upload" in st.session_state:
                    st.caption(f"Using **{st.session_state['upload']['name']}** (uploaded earlier). "
                               "Choose another file to replace it.")
        with right:
            st.slider("Drop columns more than this % empty", 10, 100, MISSING_THRESHOLD, 5,
                      key="missing_threshold", persist_state="session",
                      help="A column with more missing values than this is removed during cleaning.")

    if source == UPLOAD_SOURCE and "upload" not in st.session_state:
        st.info("Choose a CSV file above to start. You can try data/examples/sample_upload.csv.",
                icon=":material/upload_file:")
        return

    raw, cleaned, report, source_name = get_data()
    st.caption(f"Source: {source_name}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{report['rows_after']:,}", f"{report['rows_after'] - report['rows_before']:,} removed",
                delta_color="off", delta_arrow="off", border=True)
    col2.metric("Columns", report["columns_after"], f"{report['columns_after'] - report['columns_before']} dropped",
                delta_color="off", delta_arrow="off", border=True)
    col3.metric("Missing values", f"{report['missing_after']:,}", f"was {report['missing_before']:,}",
                delta_color="off", delta_arrow="off", border=True)
    col4.metric("Duplicates removed", report["duplicates_removed"], "found and dropped",
                delta_color="off", delta_arrow="off", border=True)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("What the cleaning did", icon=":material/cleaning_services:")
        for number, step in enumerate(report["steps"], start=1):
            st.markdown(f"**{number}.** {step}")
    with right:
        st.subheader("Missing values in the file", icon=":material/help:")
        missing = Pipeline().analyzer.missing_values_table(raw)
        if missing.empty:
            st.success("This file has no missing values.", icon=":material/check_circle:")
        else:
            st.dataframe(missing, hide_index=True, height=300, alt="Columns of the loaded file that have missing values")

    with st.expander("Preview: data as loaded (first 10 rows)", icon=":material/table_chart:"):
        st.dataframe(raw.head(10), alt="First 10 rows of the data as it was loaded")
    with st.expander("Preview: cleaned data (first 10 rows)", icon=":material/table_chart:", expanded=True):
        st.dataframe(cleaned.head(10), alt="First 10 rows of the cleaned data")

    st.download_button("Download cleaned data (CSV)", cleaned.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_asteroids.csv", mime="text/csv", type="primary",
                       icon=":material/download:")


# ------------------------------------------------------------------
# Page 2: Explore
# ------------------------------------------------------------------
def explore_page():
    raw, cleaned, report, source_name = get_data()
    analysis = analyze(cleaned)
    analyzer = Pipeline().analyzer
    page_header("Explore", ":material/query_stats:",
                "Charts and statistics of the cleaned data. Blue = not hazardous, orange = hazardous.")

    balance = analysis["class_balance"].set_index("label")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Near-Earth asteroids", f"{len(cleaned):,}", border=True, height="stretch")
    col2.metric("Hazardous", f"{balance.loc['Hazardous', 'count']:,}", f"{balance.loc['Hazardous', 'percent']}% of all",
                delta_color="off", delta_arrow="off", border=True, height="stretch")
    col3.metric("Orbit classes", cleaned["class"].nunique(), border=True, height="stretch")
    col4.metric("Columns with outliers", int((analysis["outliers"]["outliers"] > 0).sum()), border=True,
                height="stretch")

    # ----- controls: chart buttons, dropdowns and a toggle -----
    # persist_state="session" keeps your choices when you go to another page and come back
    numeric_columns = analyzer.numeric_columns(cleaned)
    with st.container(border=True):
        chart_type = st.segmented_control("Chart type", list(CHART_TYPES), default="Histogram", required=True,
                                          format_func=lambda name: f"{CHART_TYPES[name]} {name}",
                                          key="chart_type", persist_state="session")
        c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
        column = c1.selectbox("Column", numeric_columns, index=numeric_columns.index("h"), format_func=pretty,
                              key="column", persist_state="session")
        y_column = c2.selectbox("Y column (scatter plot)", numeric_columns, index=numeric_columns.index("q"),
                                format_func=pretty, disabled=chart_type != "Scatter plot",
                                key="y_column", persist_state="session")
        remove_outliers = c3.toggle("Remove outliers (IQR rule)", key="remove_outliers", persist_state="session",
                                    help="Hide rows whose value is an outlier in the chosen column(s)")

    data = cleaned
    if remove_outliers:
        data = analyzer.remove_outliers(data, column)
        if chart_type == "Scatter plot":
            data = analyzer.remove_outliers(data, y_column)
        removed_from = f"{column} and {y_column}" if chart_type == "Scatter plot" else column
        st.caption(f"Outliers in {removed_from} removed: showing {len(data):,} of {len(cleaned):,} rows.")

    # ----- the chart -----
    with st.container(border=True):
        if chart_type == "Histogram":
            show_chart(plots.histogram(data, column),
                       alt=f"How {pretty(column)} is spread for hazardous and not hazardous asteroids")
            st.caption("How many asteroids fall in each range of values, as a % of each group.")
        elif chart_type == "Bar chart":
            show_chart(plots.bar_by_orbit_class(data),
                       alt="Number of hazardous and not hazardous asteroids in each orbit class")
            st.caption("Orbit classes: " + ", ".join(f"{k} = {v}" for k, v in ORBIT_CLASS_NAMES.items()) + ".")
        elif chart_type == "Scatter plot":
            show_chart(plots.scatter(data, column, y_column),
                       alt=f"{pretty(column)} against {pretty(y_column)}, hazardous asteroids in orange")
            st.caption("Each dot is one asteroid. Look for areas where orange dots gather.")
        elif chart_type == "Box plot":
            show_chart(plots.box_plot(data, column),
                       alt=f"Median and spread of {pretty(column)} for hazardous and not hazardous asteroids")
            st.caption("The box holds the middle 50% of values, the line is the median, dots are outliers.")
        else:
            show_chart(plots.correlation_heatmap(analyzer.correlation(data)),
                       alt="How strongly each pair of numeric columns rises or falls together")
            st.caption("Blue = the two columns rise together, red = one rises when the other falls, grey = no link.")

    # ----- statistics tables -----
    tab1, tab2, tab3, tab4 = st.tabs([":material/table_chart: Descriptive statistics", ":material/filter_alt: Outliers (IQR)",
                                      ":material/grid_on: Correlation table", ":material/rocket_launch: By orbit class"])
    tab1.dataframe(analysis["describe"], alt="Count, mean, spread and range of every numeric column")
    tab2.dataframe(analysis["outliers"], hide_index=True, alt="Number of outliers in each numeric column")
    tab3.dataframe(analysis["correlation"], alt="Correlation between every pair of numeric columns")
    tab4.dataframe(analysis["by_orbit_class"], hide_index=True, alt="Share of hazardous asteroids in each orbit class")


# ------------------------------------------------------------------
# Page 3: Model
# ------------------------------------------------------------------
def model_page():
    raw, cleaned, report, source_name = get_data()
    analysis = analyze(cleaned)
    page_header("Model", ":material/model_training:",
                "A Random Forest learns from 80% of the asteroids and is tested on the other 20% it has never seen.")

    # persist_state="session" keeps the slider positions when you go to another page and come back
    with st.container(border=True):
        st.markdown("**Model settings.** Move a slider and the scores below update.")
        c1, c2, c3 = st.columns(3)
        test_size = c1.slider("Test size (share of rows kept for testing)", 0.1, 0.4, DEFAULT_TEST_SIZE, 0.05,
                              key="test_size", persist_state="session")
        n_trees = c2.slider("Number of trees", 10, 300, DEFAULT_TREES, 10, key="n_trees", persist_state="session")
        threshold = c3.slider("Decision threshold", 0.1, 0.9, DEFAULT_THRESHOLD, 0.05, key="threshold",
                              persist_state="session",
                              help="Probability needed to call an asteroid hazardous. Lower = catch more, but more false alarms.")
        leakage = st.checkbox("Leakage demo: also give the model MOID (the column NASA uses to define 'hazardous')",
                              key="leakage", persist_state="session")

    # remember the settings for the Predict page
    st.session_state["settings"] = {"n_trees": n_trees, "test_size": test_size, "threshold": threshold}

    model = train(cleaned, n_trees, test_size, leakage)
    metrics = model.evaluate(threshold)
    baseline = model.baseline_metrics

    if leakage:
        st.warning("The scores below look almost perfect because the model can see MOID, which is part of "
                   "NASA's definition of 'hazardous'. That is cheating, so our real model never uses it.",
                   title="Leakage demo is on", icon=":material/warning:")

    col1, col2, col3, col4 = st.columns(4)
    for col, name, title in [(col1, "accuracy", "Accuracy"), (col2, "precision", "Precision"),
                             (col3, "recall", "Recall"), (col4, "f1", "F1-score")]:
        col.metric(title, f"{metrics[name]:.3f}", f"{metrics[name] - baseline[name]:+.3f} vs baseline", border=True)
    st.caption(f"Trained on {model.train_rows:,} rows, tested on {model.test_rows:,} rows. "
               "Baseline = a model that always says 'not hazardous'.")

    tn, fp, fn, tp = model.confusion.ravel()
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            show_chart(plots.confusion_matrix_plot(model.confusion),
                       alt=f"The model caught {tp} hazardous asteroids, missed {fn}, and gave {fp} false alarms")
    with right:
        with st.container(border=True):
            show_chart(plots.feature_importance_plot(model.feature_importance),
                       alt="Which columns the model relies on most to decide")

    with st.expander("What do these numbers mean?", icon=":material/help:", expanded=True):
        st.markdown(f"""
- **Accuracy** - share of all test asteroids the model got right. The baseline already gets
  **{baseline['accuracy']:.1%}** by always saying "not hazardous", so accuracy alone is misleading.
- **Precision** - when the model says "hazardous", how often it is right ({tp} right, {fp} false alarms).
- **Recall** - of the truly hazardous asteroids, how many the model caught ({tp} caught, {fn} missed).
  This matters most: missing a dangerous asteroid is worse than a false alarm.
- **F1-score** - one number that balances precision and recall.
- **Where the model is weak:** it misses some hazardous asteroids and raises false alarms, because it cannot
  see MOID (the distance to Earth's orbit) and must guess it from the other orbit values.
""")

    summary = build_summary_report(report, analysis, model)
    st.download_button("Download summary report (TXT)", summary, file_name="summary_report.txt",
                       mime="text/plain", type="primary", icon=":material/download:")


# ------------------------------------------------------------------
# Page 4: Predict
# ------------------------------------------------------------------
def predict_page():
    raw, cleaned, report, source_name = get_data()
    page_header("Predict", ":material/online_prediction:",
                "Change any value of the asteroid and the model's answer on the right updates straight away.")

    settings = st.session_state.get("settings", {"n_trees": DEFAULT_TREES, "test_size": DEFAULT_TEST_SIZE,
                                                  "threshold": DEFAULT_THRESHOLD})
    model = train(cleaned, settings["n_trees"], settings["test_size"], False)
    model.evaluate(settings["threshold"])
    analyzer = Pipeline().analyzer
    features = NUMERIC_FEATURES + ["class"]

    classes = sorted(cleaned["class"].unique())

    # Buttons that fill the boxes. Each box keeps its value in st.session_state["input_<name>"].
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Fill the boxes with:**", width="content")
        typical_clicked = st.button("Typical values", icon=":material/restart_alt:", key="fill_typical")
        hazardous_clicked = st.button("A real hazardous asteroid", icon=":material/warning:", key="fill_hazardous")
        safe_clicked = st.button("A real safe asteroid", icon=":material/verified_user:", key="fill_safe")

    form_is_empty = any(f"input_{feature}" not in st.session_state for feature in features)
    if typical_clicked or form_is_empty or st.session_state["input_class"] not in classes:
        fill_form(analyzer.typical_asteroid(cleaned, features))
    if hazardous_clicked:
        fill_form(analyzer.example_asteroid(cleaned, True, features))
    if safe_clicked:
        fill_form(analyzer.example_asteroid(cleaned, False, features))

    inputs, result = st.columns([3, 2], gap="large")
    with inputs.container(border=True):
        st.markdown("**The asteroid**")
        values = {}
        boxes = st.columns(2)
        for index, feature in enumerate(NUMERIC_FEATURES):
            values[feature] = boxes[index % 2].number_input(pretty(feature), format="%.4f", key=f"input_{feature}")
        values["class"] = boxes[1].selectbox("Orbit class", classes, key="input_class",
                                             format_func=lambda c: f"{c} - {ORBIT_CLASS_NAMES.get(c, c)}")

    # the answer is worked out again every time a box changes
    label, probability = model.predict_one(values)
    with result.container(border=True):
        st.markdown("**The model's answer**")
        if label == 1:
            st.subheader(":orange[Potentially hazardous]", icon=":material/warning:")
        else:
            st.subheader(":green[Not hazardous]", icon=":material/check_circle:")
        st.metric("Probability of being hazardous", f"{probability:.1%}")
        st.progress(float(probability), text=f"The model says 'hazardous' from {model.threshold:.0%}")
        st.caption(f"Model: Random Forest, {model.n_trees} trees, recall {model.metrics['recall']:.2f} on test rows. "
                   "Change the settings on the Model page. This is a screening tool only - NASA's official "
                   "list decides which asteroids are hazardous.")


# ------------------------------------------------------------------
# The pages and the menu bar at the top
# ------------------------------------------------------------------
HOME_PAGE = st.Page(home_page, title="Home", icon=":material/home:", default=True,
                    help="What the project does, a few numbers about the data, and links to every step.")
DATA_PAGE = st.Page(data_page, title="Data", icon=":material/database:", url_path="data",
                    help="Choose the default data or upload a CSV, see the cleaning steps and download the result.")
EXPLORE_PAGE = st.Page(explore_page, title="Explore", icon=":material/query_stats:", url_path="explore",
                       help="Five chart types and statistics tables of the cleaned data.")
MODEL_PAGE = st.Page(model_page, title="Model", icon=":material/model_training:", url_path="model",
                     help="Train the Random Forest, compare it with the baseline and download the report.")
PREDICT_PAGE = st.Page(predict_page, title="Predict", icon=":material/online_prediction:", url_path="predict",
                       help="Enter the values of one asteroid and see if the model calls it hazardous.")

page = st.navigation([HOME_PAGE, DATA_PAGE, EXPLORE_PAGE, MODEL_PAGE, PREDICT_PAGE], position="top")

try:
    page.run()
except ValueError as error:
    st.error(str(error), icon=":material/error:")
