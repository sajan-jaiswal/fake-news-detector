"""
Image Analysis Page (OCR + Fake News Prediction).

Allows the user to:
1. Upload a JPG, JPEG, or PNG image of an English news article/screenshot.
2. View the uploaded image.
3. Extract text automatically using Tesseract OCR (src/ocr.py).
4. Review and edit the extracted text to fix any OCR typos.
5. Analyze the edited text using the same model pipeline (src/predict.py).
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.database import record_analysis
from src.ocr import extract_text_from_image
from src.predict import format_confidence, load_model, predict_news
from src.ui import apply_theme, render_disclaimer, render_hero, render_result_card

st.set_page_config(
    page_title="Image Analysis - Fake News Detector",
    page_icon="🖼️",
    layout="wide",
)

apply_theme()


@st.cache_resource
def get_cached_model():
    """Load the trained model only once so predictions stay fast."""
    return load_model()


render_hero(
    "Image Analysis (OCR)",
    "Upload a JPG, JPEG, or PNG image of English news text. Review and edit before analyzing.",
)

render_disclaimer(
    "<strong>Disclaimer:</strong> This prediction is based on statistical writing patterns "
    "from past news data. <strong>It is NOT fact verification.</strong> Always verify important "
    "news with trusted primary sources."
)

uploaded_file = st.file_uploader(
    "Upload a news screenshot or image (JPG, JPEG, or PNG):",
    type=["jpg", "jpeg", "png"],
)

# Track which image was last processed so OCR only re-runs when a NEW image is uploaded
if "ocr_file_id" not in st.session_state:
    st.session_state.ocr_file_id = None
if "ocr_text" not in st.session_state:
    st.session_state.ocr_text = ""
if "ocr_error" not in st.session_state:
    st.session_state.ocr_error = None
if "ocr_image" not in st.session_state:
    st.session_state.ocr_image = None

if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.ocr_file_id != file_id:
        st.session_state.ocr_file_id = file_id
        st.session_state.ocr_text = ""
        st.session_state.ocr_error = None
        st.session_state.ocr_image = None

        with st.spinner("Analyzing..."):
            try:
                image, extracted_text = extract_text_from_image(uploaded_file)
                st.session_state.ocr_image = image
                st.session_state.ocr_text = extracted_text
            except (ValueError, FileNotFoundError) as err:
                st.session_state.ocr_error = str(err)
            except Exception as err:
                st.session_state.ocr_error = f"Unexpected error while reading image: {err}"

    # Show the uploaded image if it loaded successfully
    if st.session_state.ocr_image is not None:
        st.subheader("Uploaded Image")
        st.image(st.session_state.ocr_image, width=600)

    # Show OCR error if image was invalid or had no readable text
    if st.session_state.ocr_error:
        st.error(st.session_state.ocr_error)
    else:
        st.subheader("Extracted Text (Editable)")
        st.caption(
            "Review the text below and fix any OCR mistakes before clicking **Analyze Extracted Text**."
        )

        edited_text = st.text_area(
            label="Extracted news text:",
            value=st.session_state.ocr_text,
            height=220,
            key=f"editable_ocr_{file_id}",
        )

        col_btn, col_info = st.columns([1.2, 2.8])
        with col_btn:
            analyze_clicked = st.button("Analyze Extracted Text", type="primary", width="stretch")
        with col_info:
            if edited_text.strip():
                st.caption(f"Current text length: {len(edited_text.split())} whitespace-separated words")

        if analyze_clicked:
            try:
                model = get_cached_model()
                with st.spinner("Analyzing..."):
                    result = predict_news(edited_text, model=model, top_n=8)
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
                        text=edited_text,
                        input_type="image",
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
                    render_result_card(
                        label,
                        f"Writing style matches reporting patterns ({confidence_text} confidence).",
                    )
                elif label == "Likely Fake":
                    render_result_card(
                        label,
                        f"Writing style matches unreliable/blog patterns ({confidence_text} confidence).",
                    )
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

                # Probability bars
                st.markdown("#### Class Probabilities")
                prob_col1, prob_col2 = st.columns(2)
                with prob_col1:
                    st.write(f"**Fake:** {result['prob_fake'] * 100:.1f}%")
                    st.progress(result["prob_fake"])
                with prob_col2:
                    st.write(f"**Real:** {result['prob_real'] * 100:.1f}%")
                    st.progress(result["prob_real"])

                # Influential words
                st.divider()
                st.subheader("Words That Influenced This Result")
                st.caption(
                    "These words or 2-word phrases appeared in your text and pushed the model "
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
else:
    st.session_state.ocr_file_id = None
    st.session_state.ocr_text = ""
    st.session_state.ocr_error = None
    st.session_state.ocr_image = None
