"""
Text Analysis Page (Streamlit multipage app).

Allows the user to paste English news text and analyze it using the saved
model pipeline (models/best_model.joblib) via src/predict.py.
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import record_analysis
from src.predict import format_confidence, load_model, predict_news
from src.ui import apply_theme, render_disclaimer, render_hero, render_result_card

st.set_page_config(
    page_title="Text Analysis - Fake News Detector",
    page_icon="📝",
    layout="wide",
)

apply_theme()


@st.cache_resource
def get_cached_model():
    """Load the trained model only once so predictions stay fast."""
    return load_model()


render_hero(
    "Text Analysis",
    "Paste an English news headline, paragraph, or article to evaluate its writing pattern.",
)

render_disclaimer(
    "<strong>Disclaimer:</strong> This prediction is based on statistical writing patterns "
    "from past news data. <strong>It is NOT fact verification.</strong> Always verify important "
    "news with trusted primary sources."
)

# Input box
news_text = st.text_area(
    label="Enter news text (20+ English words recommended):",
    height=220,
    placeholder="Paste an English news headline, paragraph, or full article here...",
)

col_btn, col_info = st.columns([1, 3])
with col_btn:
    analyze_clicked = st.button("Analyze News", type="primary", width="stretch")
with col_info:
    if news_text.strip():
        st.caption(f"Current input length: {len(news_text.split())} whitespace-separated words")

# Run prediction when button is clicked
if analyze_clicked:
    try:
        model = get_cached_model()
        with st.spinner("Analyzing..."):
            result = predict_news(news_text, model=model, top_n=8)
    except ValueError as err:
        st.error(str(err))
    except FileNotFoundError as err:
        st.error(str(err))
    except Exception as err:
        st.error(f"Something went wrong while analyzing the text: {err}")
    else:
        # Save exactly one record when the user clicks Analyze (not on page refresh)
        try:
            record_analysis(
                text=news_text,
                input_type="text",
                prediction=result["label"],
                confidence=result["confidence_percent"],
            )
        except Exception as db_err:
            st.warning(f"Prediction finished, but could not save to history: {db_err}")

        st.divider()
        st.subheader("Prediction Result")

        label = result["label"]
        confidence_pct = result["confidence_percent"]
        confidence_text = format_confidence(confidence_pct)

        if label == "Likely Real":
            render_result_card(label, f"Writing style matches reporting patterns ({confidence_text} confidence).")
        elif label == "Likely Fake":
            render_result_card(label, f"Writing style matches unreliable/blog patterns ({confidence_text} confidence).")
        else:
            render_result_card(
                label,
                f"Raw lean was {result['raw_prediction']} ({confidence_text}), marked Uncertain for safety.",
            )
            for reason in result["uncertain_reasons"]:
                st.write(f"- {reason}")

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", label)
        m2.metric("Model Confidence", confidence_text)
        m3.metric("English Words Analyzed", result["word_count"])

        # Probability bars for both classes
        st.markdown("#### Class Probabilities")
        prob_col1, prob_col2 = st.columns(2)
        with prob_col1:
            st.write(f"**Fake:** {result['prob_fake'] * 100:.1f}%")
            st.progress(result["prob_fake"])
        with prob_col2:
            st.write(f"**Real:** {result['prob_real'] * 100:.1f}%")
            st.progress(result["prob_real"])

        # Words from the user's input that influenced the prediction
        st.divider()
        st.subheader("Words That Influenced This Result")
        st.caption(
            "These words or 2-word phrases appeared in your input and pushed the model "
            "score toward **Fake** (negative) or **Real** (positive)."
        )

        fake_words = result["fake_words"]
        real_words = result["real_words"]

        if not fake_words and not real_words:
            st.info(
                "No strong vocabulary words from the model's learned list were found in this text."
            )
        else:
            w_col1, w_col2 = st.columns(2)

            with w_col1:
                st.markdown("##### Pushed toward Fake")
                if fake_words:
                    fake_df = pd.DataFrame(
                        [{"Word / Phrase": w, "Impact": round(s, 4)} for w, s in fake_words]
                    )
                    st.dataframe(fake_df, hide_index=True, width="stretch")
                else:
                    st.write("No words in this input pushed toward Fake.")

            with w_col2:
                st.markdown("##### Pushed toward Real")
                if real_words:
                    real_df = pd.DataFrame(
                        [{"Word / Phrase": w, "Impact": round(s, 4)} for w, s in real_words]
                    )
                    st.dataframe(real_df, hide_index=True, width="stretch")
                else:
                    st.write("No words in this input pushed toward Real.")

        st.divider()
        st.caption(
            "Reminder: This app analyzes writing style patterns only and does NOT verify factual accuracy."
        )
