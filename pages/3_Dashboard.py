"""
Dashboard Page.

Shows:
1. Total, Likely Real, Likely Fake, and Uncertain counts from SQLite history.
2. Dark-themed Matplotlib charts (saved prediction counts & model comparison).
3. Saved model metrics and confusion matrix images from reports/.
"""

from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import fetch_counts, is_cloud_environment
from src.ui import (
    ACCENT_CYAN,
    CARD_COLOR,
    COLOR_FAKE,
    COLOR_REAL,
    COLOR_UNCERTAIN,
    MUTED_TEXT,
    PRIMARY_COLOR,
    TEXT_COLOR,
    apply_theme,
    render_hero,
)

REPORTS_DIR = BASE_DIR / "reports"
METRICS_FILE = REPORTS_DIR / "model_metrics.json"
COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
BEST_CM_IMG = REPORTS_DIR / "best_model_confusion_matrix.png"
ALL_CM_IMG = REPORTS_DIR / "confusion_matrices.png"

st.set_page_config(
    page_title="Dashboard - Fake News Detector",
    page_icon="📊",
    layout="wide",
)

apply_theme()

render_hero(
    "Dashboard",
    "Overview of your saved analyses and the trained model's evaluation metrics.",
)


def style_dark_axes(fig, ax, title: str, ylabel: str = "") -> None:
    """Apply consistent dark-theme styling to Matplotlib charts."""
    fig.patch.set_facecolor(CARD_COLOR)
    ax.set_facecolor(CARD_COLOR)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED_TEXT, fontsize=10)
    ax.tick_params(colors=MUTED_TEXT, labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


# ---------------------------------------------------------
# 1. Analysis History Summary (from SQLite)
# ---------------------------------------------------------
st.subheader("Your Analysis Summary")
if is_cloud_environment():
    st.caption("Online session mode: counts reflect only your private browser session.")
else:
    st.caption("Local mode: counts are loaded from SQLite (`database/history.db`).")
counts = fetch_counts()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Analyses", counts["total"])
c2.metric("Likely Real", counts["Likely Real"])
c3.metric("Likely Fake", counts["Likely Fake"])
c4.metric("Uncertain", counts["Uncertain"])

st.markdown("#### Prediction Counts Chart")
if counts["total"] == 0:
    st.info(
        "No analyses saved yet. Run a prediction on **Text Analysis** or **Image Analysis** "
        "to populate this chart."
    )
else:
    labels = ["Likely Real", "Likely Fake", "Uncertain"]
    values = [counts[label] for label in labels]
    colors = [COLOR_REAL, COLOR_FAKE, COLOR_UNCERTAIN]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor="none")
    style_dark_axes(fig, ax, "Saved Predictions by Category", "Number of Analyses")
    ax.yaxis.get_major_locator().set_params(integer=True)

    max_val = max(values) if values else 1
    ax.set_ylim(0, max_val + max(1, max_val * 0.25))
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_val * 0.04,
            str(val),
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontweight="bold",
            fontsize=11,
        )

    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

# ---------------------------------------------------------
# 2. Saved Model Metrics (from reports/)
# ---------------------------------------------------------
st.divider()
st.subheader("Model Evaluation Metrics (Stage 2)")

if METRICS_FILE.exists():
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    best_model_name = metrics.get("best_model", "Unknown")
    best_stats = metrics.get("models", {}).get(best_model_name, {})

    st.write(f"**Selected Best Model:** {best_model_name}")
    st.caption(f"Selection rule: {metrics.get('selection_metric', 'Cross-validation F1')}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{best_stats.get('test_accuracy', 0) * 100:.2f}%")
    m2.metric("Test Precision", f"{best_stats.get('test_precision', 0) * 100:.2f}%")
    m3.metric("Test Recall", f"{best_stats.get('test_recall', 0) * 100:.2f}%")
    m4.metric("Test F1-Score", f"{best_stats.get('test_f1', 0) * 100:.2f}%")
else:
    metrics = None
    st.warning("Could not find `reports/model_metrics.json`.")

if COMPARISON_CSV.exists():
    st.markdown("#### Model Comparison Table")
    comp_df = pd.read_csv(COMPARISON_CSV)
    st.dataframe(comp_df, hide_index=True, width="stretch")

    # Dark-themed comparison chart for Test Accuracy vs Test F1
    if {"Model", "Test Accuracy", "Test F1"}.issubset(comp_df.columns):
        fig_comp, ax_comp = plt.subplots(figsize=(8.6, 4.0))
        x = np.arange(len(comp_df))
        bar_w = 0.34
        b1 = ax_comp.bar(x - bar_w / 2, comp_df["Test Accuracy"] * 100, bar_w, label="Test Accuracy", color=PRIMARY_COLOR)
        b2 = ax_comp.bar(x + bar_w / 2, comp_df["Test F1"] * 100, bar_w, label="Test F1", color=ACCENT_CYAN)
        style_dark_axes(fig_comp, ax_comp, "Model Test Scores (%)", "Score (%)")
        ax_comp.set_xticks(x)
        # Keep long model names readable without overlapping
        ax_comp.set_xticklabels(
            [str(m).replace("Calibrated Linear SVM", "Calibrated\nLinear SVM").replace("Logistic Regression", "Logistic\nRegression") for m in comp_df["Model"]],
            color=TEXT_COLOR,
            fontsize=9.5,
        )
        min_score = max(0, float(min(comp_df["Test Accuracy"].min(), comp_df["Test F1"].min()) * 100) - 3)
        ax_comp.set_ylim(min_score, 101.2)
        ax_comp.legend(facecolor=CARD_COLOR, edgecolor="#334155", labelcolor=TEXT_COLOR)

        for bars in (b1, b2):
            for bar in bars:
                ax_comp.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.18,
                    f"{bar.get_height():.2f}%",
                    ha="center",
                    va="bottom",
                    color=TEXT_COLOR,
                    fontsize=8.5,
                    fontweight="bold",
                )

        plt.tight_layout()
        st.pyplot(fig_comp, width="stretch")
        plt.close(fig_comp)

# ---------------------------------------------------------
# 3. Confusion Matrices (dark-themed 2x2 grid from reports/model_metrics.json)
# ---------------------------------------------------------
st.markdown("#### Confusion Matrices (Test Set)")

if metrics and metrics.get("models"):
    best_model_name = metrics.get("best_model", "")
    model_names = list(metrics["models"].keys())

    # Display in rows of 2 so all 4 confusion matrices stay large and readable
    for row_start in range(0, len(model_names), 2):
        row_names = model_names[row_start : row_start + 2]
        cm_cols = st.columns(2)
        for col, name in zip(cm_cols, row_names):
            cm = np.array(metrics["models"][name]["confusion_matrix"])
            fig_cm, ax_cm = plt.subplots(figsize=(4.6, 3.6))
            fig_cm.patch.set_facecolor(CARD_COLOR)
            ax_cm.set_facecolor(CARD_COLOR)

            ax_cm.imshow(cm, cmap="Purples", interpolation="nearest")
            title_suffix = " ★ BEST" if name == best_model_name else ""
            ax_cm.set_title(f"{name}{title_suffix}", color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=10)
            ax_cm.set_xticks([0, 1])
            ax_cm.set_yticks([0, 1])
            ax_cm.set_xticklabels(["Fake (0)", "Real (1)"], color=MUTED_TEXT)
            ax_cm.set_yticklabels(["Fake (0)", "Real (1)"], color=MUTED_TEXT)
            ax_cm.set_xlabel("Predicted", color=MUTED_TEXT, labelpad=6)
            ax_cm.set_ylabel("Actual", color=MUTED_TEXT, labelpad=6)

            threshold = cm.max() / 2.0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    val_color = "#FFFFFF" if cm[i, j] > threshold else "#0F172A"
                    ax_cm.text(
                        j, i, f"{int(cm[i, j]):,}",
                        ha="center", va="center",
                        color=val_color, fontsize=13, fontweight="bold",
                    )

            for spine in ax_cm.spines.values():
                spine.set_color("#334155")

            plt.tight_layout()
            with col:
                st.pyplot(fig_cm, width="stretch")
            plt.close(fig_cm)
else:
    # Fallback to saved PNGs if JSON is unavailable
    img_col1, img_col2 = st.columns([1, 1.4])
    with img_col1:
        if BEST_CM_IMG.exists():
            st.image(str(BEST_CM_IMG), caption="Best Model Confusion Matrix (Test Set)")
    with img_col2:
        if ALL_CM_IMG.exists():
            st.image(str(ALL_CM_IMG), caption="All Compared Models Confusion Matrices (Test Set)")
