"""
Stage 3: Prediction helper using the saved Stage 2 model pipeline.

This module loads models/best_model.joblib (without retraining) and provides
a simple predict_news() function that returns:
- label: "Likely Real", "Likely Fake", or "Uncertain"
- confidence: model confidence (0.0 to 1.0 and percentage)
- prob_fake / prob_real: class probabilities
- word_count: number of English words in the input
- uncertain_reasons: why the result was marked Uncertain (if applicable)
- fake_words / real_words: words from the user's input that influenced the result
"""

from pathlib import Path
import re
import sys
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV

# Add project root to sys.path so joblib can find "src.text_utils"
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.text_utils import ensure_nltk_stopwords, preprocess_text

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

# Threshold rules for showing "Uncertain"
CONFIDENCE_THRESHOLD = 0.70  # 70%
MIN_WORD_COUNT = 20          # At least 20 English words

# Regex to count readable English words
ENGLISH_WORD_PATTERN = re.compile(r"[A-Za-z]+")


def format_confidence(confidence_percent: float) -> str:
    """Format model confidence cleanly, displaying values above 99% as '>99%'."""
    if confidence_percent > 99.0:
        return ">99%"
    return f"{confidence_percent:.1f}%"


def load_model(model_path: Path = MODEL_PATH):
    """Ensure NLTK stopwords are available if missing, then load the saved Pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}\n"
            "Please run src/train_model.py first."
        )
    # Download NLTK stopwords automatically if missing (non-blocking if offline)
    ensure_nltk_stopwords()
    return joblib.load(model_path)


def validate_input(text) -> tuple[bool, str | None, int, str]:
    """
    Validate user input before running the model.

    Returns:
        (is_valid, error_message, word_count, cleaned_text)
    """
    if not isinstance(text, str):
        return False, "Invalid input. Please enter English news text as plain text.", 0, ""

    stripped = text.strip()
    if not stripped:
        return False, "Please enter a news headline, paragraph, or article before analyzing.", 0, ""

    # Check if the text is mostly non-English letters/scripts BEFORE counting ASCII words
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    ascii_alpha_chars = [ch for ch in alpha_chars if ch.isascii()]
    if alpha_chars and (len(ascii_alpha_chars) / len(alpha_chars)) < 0.70:
        return (
            False,
            "This app supports English news text only. Please enter an English headline or article.",
            0,
            "",
        )

    # Count readable English letter-words (ignores pure numbers or symbols like "12345 !!!")
    english_words = ENGLISH_WORD_PATTERN.findall(stripped)
    word_count = len(english_words)
    if word_count == 0:
        return (
            False,
            "Invalid input. No English words were found (only numbers, symbols, or punctuation). "
            "Please paste readable English news text.",
            0,
            "",
        )

    cleaned = preprocess_text(stripped)
    if not cleaned:
        return (
            False,
            "No usable words remained after removing links, symbols, and source tags. "
            "Please enter a longer English news snippet.",
            word_count,
            "",
        )

    return True, None, word_count, cleaned


def _get_linear_weights(classifier) -> np.ndarray | None:
    """Extract per-word weights from linear classifiers or calibrated Linear SVM."""
    if hasattr(classifier, "coef_"):
        return classifier.coef_[0]

    if isinstance(classifier, CalibratedClassifierCV):
        # Average weights across all calibrated LinearSVC folds
        coefs = [
            cal.estimator.coef_[0]
            for cal in classifier.calibrated_classifiers_
            if hasattr(cal.estimator, "coef_")
        ]
        if coefs:
            return np.mean(coefs, axis=0)

    if hasattr(classifier, "feature_log_prob_"):
        return classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]

    return None


def get_influential_words(
    model,
    cleaned_text: str,
    top_n: int = 8,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """
    Find words/phrases inside THIS input that pushed the prediction toward Fake or Real.

    Contribution for each word = (word TF-IDF score in this text) * (model weight).
      - Negative contribution -> pushes toward Fake (label 0)
      - Positive contribution -> pushes toward Real (label 1)
    """
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    weights = _get_linear_weights(classifier)
    if weights is None:
        return [], []

    feature_names = vectorizer.get_feature_names_out()
    tfidf_vector = vectorizer.transform([cleaned_text])

    # Only inspect words/phrases that actually appear in the user's input
    nonzero_indices = tfidf_vector.nonzero()[1]
    if len(nonzero_indices) == 0:
        return [], []

    contributions = []
    for idx in nonzero_indices:
        score = float(tfidf_vector[0, idx] * weights[idx])
        contributions.append((str(feature_names[idx]), score))

    # Split into Fake-leaning (negative) and Real-leaning (positive)
    fake_words = sorted(
        [(w, s) for w, s in contributions if s < 0],
        key=lambda item: item[1],  # Most negative first
    )[:top_n]

    real_words = sorted(
        [(w, s) for w, s in contributions if s > 0],
        key=lambda item: item[1],  # Most positive first
        reverse=True,
    )[:top_n]

    return fake_words, real_words


def predict_news(text: str, model=None, top_n: int = 8) -> dict:
    """
    Analyze English news text and return a structured result dictionary.

    Raises ValueError with a user-friendly message if the input is empty or invalid.
    """
    is_valid, error_message, word_count, cleaned_text = validate_input(text)
    if not is_valid:
        raise ValueError(error_message)

    if model is None:
        model = load_model()

    # Predict probabilities using the saved end-to-end Pipeline
    # Class 0 = Fake, Class 1 = Real
    probabilities = model.predict_proba([text])[0]
    prob_fake = float(probabilities[0])
    prob_real = float(probabilities[1])

    # Raw highest-probability class
    if prob_real >= prob_fake:
        raw_prediction = "Real"
        confidence = prob_real
    else:
        raw_prediction = "Fake"
        confidence = prob_fake

    # Apply the "Uncertain" rules
    uncertain_reasons = []
    if word_count < MIN_WORD_COUNT:
        uncertain_reasons.append(
            f"The text is very short ({word_count} words). "
            f"At least {MIN_WORD_COUNT} words are needed for a reliable estimate."
        )
    if confidence < CONFIDENCE_THRESHOLD:
        uncertain_reasons.append(
            f"Model confidence is low ({confidence * 100:.1f}%, below the {CONFIDENCE_THRESHOLD * 100:.0f}% threshold)."
        )

    if uncertain_reasons:
        label = "Uncertain"
    elif raw_prediction == "Real":
        label = "Likely Real"
    else:
        label = "Likely Fake"

    # Find which words from the input pushed the prediction toward Fake or Real
    fake_words, real_words = get_influential_words(model, cleaned_text, top_n=top_n)

    return {
        "label": label,
        "raw_prediction": raw_prediction,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100, 2),
        "prob_fake": prob_fake,
        "prob_real": prob_real,
        "word_count": word_count,
        "uncertain_reasons": uncertain_reasons,
        "fake_words": fake_words,
        "real_words": real_words,
    }
