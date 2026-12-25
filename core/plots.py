"""
plots.py - every chart of the project (requirement F3).

Each function takes data, draws ONE Matplotlib chart and returns the figure.
The website and the notebook both call these functions, so the chart code
lives in the backend and not in the UI file.

Chart types: histogram, bar chart, scatter plot, box plot, heatmap
(plus a confusion-matrix heatmap and a feature-importance bar chart for the model).
Every chart has a title, axis labels and a legend (or a colour bar for heatmaps).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from core.config import COLUMN_LABELS, TARGET

# ---------- Theme (same colours as the website's dark "space" theme) ----------
SURFACE = "#131a2a"      # chart background
TEXT = "#e8ecf4"         # titles
TEXT_SOFT = "#9aa3b5"    # axis labels, ticks, legend
GRID = "#263048"         # grid lines
AXIS = "#3a4560"         # axis lines
SAFE_COLOR = "#338ced"   # blue  = not hazardous
HAZARD_COLOR = "#e76624"  # orange = hazardous

GROUP_COLORS = {0: SAFE_COLOR, 1: HAZARD_COLOR}
GROUP_NAMES = {0: "Not hazardous", 1: "Hazardous"}

# Blue <-> grey <-> red colour map for correlation (-1 to +1)
CORRELATION_COLORS = LinearSegmentedColormap.from_list("corr", ["#eb6263", "#383838", "#338ced"])
# Light-to-dark blue for counts (confusion matrix)
COUNT_COLORS = LinearSegmentedColormap.from_list("counts", ["#1b2540", "#1b64be", "#84b9f3"])


def label(column):
    """Friendly axis name, e.g. 'q' -> 'q - closest distance to the Sun (AU)'."""
    return COLUMN_LABELS.get(column, column)


def new_figure(width=7.5, height=4.4):
    fig, ax = plt.subplots(figsize=(width, height), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    return fig, ax


def style_axes(ax, title, xlabel, ylabel, grid_axis="y"):
    """Apply the same look to every chart."""
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel(xlabel, color=TEXT_SOFT, fontsize=9.5)
    ax.set_ylabel(ylabel, color=TEXT_SOFT, fontsize=9.5)
    ax.tick_params(colors=TEXT_SOFT, labelsize=8.5)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def style_legend(ax, **options):
    legend = ax.legend(frameon=False, fontsize=8.5, **options)
    for text in legend.get_texts():
        text.set_color(TEXT_SOFT)
    return legend


# ---------- 1. Histogram ----------
def histogram(df, column, bins=40):
    """Distribution of one column, hazardous and not hazardous drawn separately.
    The y-axis is a percentage of each group, so the small hazardous group is still visible."""
    fig, ax = new_figure()
    for group in [0, 1]:
        values = df.loc[df[TARGET] == group, column].dropna()
        if values.empty:
            continue
        weights = np.ones(len(values)) * 100 / len(values)   # each asteroid = its % of the group
        ax.hist(values, bins=bins, weights=weights, histtype="step", linewidth=2,
                color=GROUP_COLORS[group], label=f"{GROUP_NAMES[group]} ({len(values):,})")
    style_axes(ax, f"Distribution of {column}", label(column), "% of asteroids in the group")
    style_legend(ax)
    fig.tight_layout()
    return fig


# ---------- 2. Bar chart ----------
def bar_by_orbit_class(df):
    """Number of hazardous and non-hazardous asteroids in each orbit class."""
    fig, ax = new_figure()
    classes = df["class"].value_counts().index.tolist()   # biggest class first
    x = np.arange(len(classes))
    width = 0.36
    for shift, group in [(-width / 2, 0), (width / 2, 1)]:
        counts = [int(((df["class"] == c) & (df[TARGET] == group)).sum()) for c in classes]
        bars = ax.bar(x + shift, counts, width=width - 0.04, color=GROUP_COLORS[group], label=GROUP_NAMES[group])
        ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=3, color=TEXT_SOFT, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    style_axes(ax, "Asteroids per orbit class", "Orbit class", "Number of asteroids")
    style_legend(ax)
    fig.tight_layout()
    return fig


# ---------- 3. Scatter plot ----------
def scatter(df, x_column, y_column, max_points=4000):
    """Two columns against each other. A random sample keeps the chart fast and readable."""
    fig, ax = new_figure()
    sample = df.sample(min(len(df), max_points), random_state=42)
    for group in [0, 1]:   # hazardous drawn last so it sits on top
        part = sample[sample[TARGET] == group]
        ax.scatter(part[x_column], part[y_column], s=14, alpha=0.75, color=GROUP_COLORS[group],
                   edgecolors=SURFACE, linewidths=0.4, label=f"{GROUP_NAMES[group]} ({len(part):,})")
    style_axes(ax, f"{y_column} vs {x_column}  (random sample of {len(sample):,})",
               label(x_column), label(y_column), grid_axis="both")
    style_legend(ax, markerscale=1.5)
    fig.tight_layout()
    return fig


# ---------- 4. Box plot ----------
def box_plot(df, column):
    """Spread of one column for each group. Dots outside the whiskers are outliers."""
    fig, ax = new_figure()
    data = [df.loc[df[TARGET] == group, column].dropna() for group in [0, 1]]
    boxes = ax.boxplot(data, patch_artist=True, widths=0.45,
                       medianprops={"color": TEXT, "linewidth": 1.5},
                       whiskerprops={"color": TEXT_SOFT}, capprops={"color": TEXT_SOFT},
                       flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT_SOFT,
                                   "markeredgecolor": "none", "alpha": 0.5})
    for patch, group in zip(boxes["boxes"], [0, 1]):
        patch.set_facecolor(GROUP_COLORS[group])
        patch.set_edgecolor(GROUP_COLORS[group])
        patch.set_alpha(0.85)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([GROUP_NAMES[0], GROUP_NAMES[1]])
    style_axes(ax, f"Spread of {column} by group", "Group", label(column))
    handles = [Patch(color=GROUP_COLORS[g], label=GROUP_NAMES[g]) for g in [0, 1]]
    style_legend(ax, handles=handles)
    fig.tight_layout()
    return fig


# ---------- 5. Correlation heatmap ----------
def correlation_heatmap(corr):
    """Correlation between every pair of numeric columns. The colour bar is the legend."""
    fig, ax = new_figure(7.5, 6)
    image = ax.imshow(corr.values, cmap=CORRELATION_COLORS, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    style_axes(ax, "Correlation between columns", "Column", "Column", grid_axis=None)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Correlation  (-1 = opposite, 0 = none, +1 = together)", color=TEXT_SOFT, fontsize=8.5)
    colorbar.ax.tick_params(colors=TEXT_SOFT, labelsize=8)
    colorbar.outline.set_visible(False)
    fig.tight_layout()
    return fig


# ---------- Model charts ----------
def confusion_matrix_plot(confusion):
    """2x2 table of right and wrong answers on the test rows."""
    fig, ax = new_figure(5.6, 4.6)
    image = ax.imshow(confusion, cmap=COUNT_COLORS)
    names = [["Correct: safe", "False alarm"], ["Missed hazard", "Caught hazard"]]
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{confusion[row, col]:,}\n{names[row][col]}", ha="center", va="center",
                    color="#ffffff", fontsize=10, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Not hazardous", "Hazardous"])
    ax.set_yticklabels(["Not hazardous", "Hazardous"])
    style_axes(ax, "Confusion matrix (test rows)", "Predicted", "Actual", grid_axis=None)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Number of asteroids", color=TEXT_SOFT, fontsize=8.5)
    colorbar.ax.tick_params(colors=TEXT_SOFT, labelsize=8)
    colorbar.outline.set_visible(False)
    fig.tight_layout()
    return fig


def feature_importance_plot(importance, top=10):
    """Which columns the Random Forest used most."""
    fig, ax = new_figure(6.4, 4.6)
    data = importance.head(top)[::-1]    # biggest at the top
    bars = ax.barh(data.index, data.values, height=0.55, color=SAFE_COLOR, label="Importance in the model")
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in data.values], padding=3, color=TEXT_SOFT, fontsize=8)
    style_axes(ax, "Most important features", "Importance (all add up to 1)", "Feature", grid_axis="x")
    style_legend(ax, loc="lower right")
    fig.tight_layout()
    return fig
