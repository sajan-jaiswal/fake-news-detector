"""
History Page.

Displays past analyses from SQLite (newest first) and lets the user open
each entry to view the full analyzed text.
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import fetch_history, is_cloud_environment
from src.predict import format_confidence
from src.ui import apply_theme, render_hero

st.set_page_config(
    page_title="History - Fake News Detector",
    page_icon="🕒",
    layout="wide",
)

apply_theme()

render_hero(
    "Analysis History",
    "Past predictions stored locally in SQLite, listed newest first.",
)

if is_cloud_environment():
    st.caption("Online session mode: history is private to your browser session and resets when you leave.")
else:
    st.caption("Local mode: history is stored in SQLite (`database/history.db`).")

records = fetch_history()

if not records:
    st.info(
        "No analysis history yet. Analyze an article on **Text Analysis** or "
        "**Image Analysis** to see it saved here."
    )
else:
    st.caption(f"Total saved records: **{len(records)}**")

    table_rows = []
    for rec in records:
        preview = rec["text"].replace("\n", " ")
        if len(preview) > 90:
            preview = preview[:90] + "..."
        table_rows.append(
            {
                "Date": rec["created_at"],
                "Input Type": rec["input_type"].capitalize(),
                "Prediction": rec["prediction"],
                "Confidence": format_confidence(rec["confidence"]),
                "Text Preview": preview,
            }
        )

    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Open Full Text")

    for rec in records:
        conf_text = format_confidence(rec["confidence"])
        header = (
            f"{rec['created_at']}  |  {rec['input_type'].capitalize()}  |  "
            f"{rec['prediction']} ({conf_text})"
        )
        with st.expander(header):
            col1, col2, col3, col4 = st.columns(4)
            col1.write(f"**Date:** {rec['created_at']}")
            col2.write(f"**Input Type:** {rec['input_type'].capitalize()}")
            col3.write(f"**Prediction:** {rec['prediction']}")
            col4.write(f"**Confidence:** {conf_text}")
            st.markdown("**Full Analyzed Text:**")
            st.write(rec["text"])
