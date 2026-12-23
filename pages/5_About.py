"""
About Page.

Explains the project goal, technologies used, how the pipeline works,
and honest limitations for users and evaluators.
"""

from pathlib import Path
import json
import sys
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ui import apply_theme, render_disclaimer, render_hero, render_local_svg

METRICS_FILE = BASE_DIR / "reports" / "model_metrics.json"

st.set_page_config(
    page_title="About - Fake News Detector",
    page_icon="ℹ️",
    layout="wide",
)

apply_theme()

render_hero(
    "About This Project",
    "AI-Based Fake News Detection System Using NLP and OCR.",
)

render_local_svg(
    "about_illustration.svg",
    alt="Diagram showing Text or Image input flowing through OCR and cleaning, TF-IDF and SVM, to a verdict",
    css_class="svg-small-wrap",
)

st.markdown(
    """
    <div class="ui-card">
        This beginner-friendly web application analyzes <strong>English news text</strong>
        (pasted directly or extracted from an image) and predicts whether its
        <strong>writing pattern</strong> looks more like <strong>Likely Real</strong>,
        <strong>Likely Fake</strong>, or <strong>Uncertain</strong>.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 1. How It Works
# ---------------------------------------------------------
st.divider()
st.subheader("How It Works")
st.markdown(
    """
    1. **Input:** Paste English news text on **Text Analysis**, or upload a
       `JPG`, `JPEG`, or `PNG` image on **Image Analysis**.
    2. **OCR (Images only):** **Tesseract OCR** reads printed English text from the
       image and places it into an editable box so you can fix any typos.
    3. **Text Cleaning:** Links, `@mentions`, image credits (like *Featured image* or
       *Getty Images*), publisher names, `via`/`video`/`watch`/`factbox`/`wfb`,
       weekday names, and month names/abbreviations (keeping *"may"* and *"march"*)
       are removed so the model does not rely on obvious source shortcuts.
    4. **TF-IDF Feature Extraction:** Cleaned text (with NLTK English stopwords
       removed) is converted into numerical word and 2-word-phrase weights.
    5. **Classification:** The trained **Calibrated Linear SVM** pipeline (selected
       via 5-fold cross-validation on training data only) computes Fake vs. Real
       probabilities.
    6. **Safety & Explanation:**
       - Shows **Uncertain** if confidence is below **70%** or the input has fewer
         than **20 English words**.
       - Displays confidence above `99%` as **`>99%`**.
       - Lists the words/phrases from your input that pushed the score toward
         **Fake** or **Real**.
    7. **History & Dashboard:** When you click **Analyze**, one record is saved to a
       local **SQLite** database (`database/history.db`) for viewing on **History**
       and **Dashboard**.
    """
)

# ---------------------------------------------------------
# 2. Model Snapshot
# ---------------------------------------------------------
st.divider()
st.subheader("Active Model Snapshot")
if METRICS_FILE.exists():
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    best_model = metrics.get("best_model", "Unknown")
    best_stats = metrics.get("models", {}).get(best_model, {})
    split_info = metrics.get("split", {})

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    c1.metric("Selected Model", best_model)
    c2.metric("Test Accuracy", f"{best_stats.get('test_accuracy', 0) * 100:.2f}%")
    c3.metric("Test F1-Score", f"{best_stats.get('test_f1', 0) * 100:.2f}%")
    c4.metric("Cleaned Articles", f"{split_info.get('total_articles', 0):,}")
else:
    st.info("Model metrics file (`reports/model_metrics.json`) not found.")

# ---------------------------------------------------------
# 3. Technologies Used
# ---------------------------------------------------------
st.divider()
st.subheader("Technologies Used")
col_a, col_b = st.columns(2)

with col_a:
    st.markdown(
        """
        <div class="ui-card">
            <ul style="margin:0; color:#E2E8F0;">
                <li><strong>Python</strong> — Core programming language</li>
                <li><strong>Streamlit</strong> — Multi-page dark web interface</li>
                <li><strong>Pandas &amp; NumPy</strong> — Dataset loading and cleaning</li>
                <li><strong>NLTK</strong> — English stopwords corpus</li>
                <li><strong>Scikit-learn (TF-IDF + ML)</strong> — Leak-free pipeline &amp; Calibrated Linear SVM</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_b:
    st.markdown(
        """
        <div class="ui-card">
            <ul style="margin:0; color:#E2E8F0;">
                <li><strong>Tesseract OCR &amp; pytesseract</strong> — Extracting English text from images</li>
                <li><strong>Pillow (PIL)</strong> — Validating and preprocessing images</li>
                <li><strong>Matplotlib</strong> — Dark-themed charts &amp; confusion matrices</li>
                <li><strong>Joblib</strong> — Saving and loading the trained model pipeline</li>
                <li><strong>SQLite (<code>sqlite3</code>)</strong> — Local analysis history storage</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 4. Limitations
# ---------------------------------------------------------
st.divider()
st.subheader("Important Limitations")
render_disclaimer(
    """
    <strong>Please read these limitations carefully before interpreting any prediction:</strong>
    <ul style="margin:0.5rem 0 0 0;">
        <li><strong>It judges writing style, NOT facts.</strong> A well-written false claim
            can look <em>Likely Real</em>, and an informal true story can look <em>Likely Fake</em>.
            This app does not verify claims online against trusted sources.</li>
        <li><strong>Trained mostly on older US political news.</strong> The Kaggle dataset
            (<code>Fake.csv</code> and <code>True.csv</code>) mainly covers US news from around
            2015–2017. Newer topics or non-US outlets may behave differently.</li>
        <li><strong>OCR can make mistakes.</strong> Blurry photos, shadows, low contrast,
            stylized fonts, or cluttered screenshots can cause misreads. Always review and edit
            extracted text before analyzing.</li>
        <li><strong>English only.</strong> Articles written in other languages are not supported.</li>
        <li><strong>Short text is unreliable.</strong> Inputs under 20 English words (such as
            short headlines) are automatically labeled <strong>Uncertain</strong>.</li>
    </ul>
    """
)

st.divider()
st.caption("Disclaimer: For educational and portfolio demonstration purposes only.")
