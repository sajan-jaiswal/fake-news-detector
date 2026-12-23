"""
Streamlit Home Page for the AI-Based Fake News Detection System.

Run from the project root with:
    venv\\Scripts\\streamlit.exe run app.py
"""

from pathlib import Path
import json
import sys
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ui import (
    ICON_DASHBOARD,
    ICON_OCR,
    ICON_TEXT,
    apply_theme,
    render_disclaimer,
    render_feature_card,
    render_hero,
    render_local_svg,
)

METRICS_FILE = BASE_DIR / "reports" / "model_metrics.json"

st.set_page_config(
    page_title="Home - Fake News Detector",
    page_icon="🏠",
    layout="wide",
)

apply_theme()

# Gradient Hero Heading + local SVG banner
render_hero(
    "AI-Based Fake News Detection System",
    "Analyze English news writing patterns using NLP and Tesseract OCR.",
)

render_local_svg(
    "hero_banner.svg",
    alt="Illustration of news text and OCR flowing through an NLP engine into Likely Real, Likely Fake, or Uncertain verdicts",
    css_class="svg-banner-wrap",
)

render_disclaimer(
    "<strong>Important Note:</strong> This tool predicts whether English news text "
    "<em>looks</em> like real or fake news based on writing patterns learned from a dataset. "
    "<strong>It does NOT verify facts</strong>, check live sources, or guarantee truth."
)

# Three rounded feature cards with matching SVG icons
st.markdown("### What You Can Do")
f1, f2, f3 = st.columns(3)
with f1:
    render_feature_card(
        ICON_TEXT,
        "Text Analysis",
        "Paste any English headline, paragraph, or full article to get a prediction, "
        "confidence score, and the exact words that influenced the result.",
    )
with f2:
    render_feature_card(
        ICON_OCR,
        "Image Analysis (OCR)",
        "Upload a JPG, JPEG, or PNG news screenshot. Tesseract extracts the text so "
        "you can edit any typos before running the same AI model.",
    )
with f3:
    render_feature_card(
        ICON_DASHBOARD,
        "Dashboard & History",
        "Track your saved SQLite analyses with interactive counts, dark-themed charts, "
        "model evaluation metrics, and expandable full-text history.",
    )

# Active model summary
st.markdown("### Active Model Summary")
if METRICS_FILE.exists():
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    best_name = metrics.get("best_model", "Unknown")
    best_stats = metrics.get("models", {}).get(best_name, {})

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
    col1.metric("Selected Model", best_name)
    col2.metric("Test Accuracy", f"{best_stats.get('test_accuracy', 0) * 100:.2f}%")
    col3.metric("Test F1-Score", f"{best_stats.get('test_f1', 0) * 100:.2f}%")
    col4.metric("Total Dataset", f"{metrics.get('split', {}).get('total_articles', 0):,}")
else:
    st.warning("Model metrics file not found (`reports/model_metrics.json`).")

# Uncertain rule card
st.markdown(
    """
    <div class="ui-card" style="margin-top: 1.25rem;">
        <h4 style="margin-top:0; color:#F8FAFC;">When does the app show <span style="color:#F59E0B;">Uncertain</span>?</h4>
        <ul style="color:#CBD5E1; margin-bottom:0;">
            <li>When the input has <strong>fewer than 20 English words</strong> (too short to judge reliably)</li>
            <li>When the model's <strong>confidence is below 70%</strong></li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()
st.caption("Personal NLP & OCR Project • English only • Choose a page from the sidebar to begin")
