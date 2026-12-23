"""
Evaluate all 4 models (Logistic Regression, Naive Bayes, Random Forest, and
Calibrated Linear SVM) using the CURRENT text cleaning (src/text_utils.py)
on the exact same 80/20 stratified train/test split.

IMPORTANT:
- Does NOT overwrite or modify models/best_model.joblib.
- Updates reports/model_comparison.csv, reports/model_metrics.json, and
  confusion matrix plots with all 4 models for the Dashboard.
"""

from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.text_utils import preprocess_batch

DATA_FILE = BASE_DIR / "data" / "cleaned_news.csv"
REPORTS_DIR = BASE_DIR / "reports"
METRICS_JSON_FILE = REPORTS_DIR / "model_metrics.json"
COMPARISON_CSV_FILE = REPORTS_DIR / "model_comparison.csv"
ALL_CM_PLOT_FILE = REPORTS_DIR / "confusion_matrices.png"
BEST_CM_PLOT_FILE = REPORTS_DIR / "best_model_confusion_matrix.png"

RANDOM_STATE = 42


def load_english_stopwords() -> list[str]:
    """Load NLTK English stopwords as a plain sorted list."""
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    return sorted(set(words))


def build_eval_pipeline(classifier, stop_words_list: list[str]) -> Pipeline:
    """Create the exact same leak-free TF-IDF + classifier Pipeline used in Stage 2."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words=stop_words_list,
                    ngram_range=(1, 2),
                    max_features=20000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def plot_confusion_matrices(results: dict, best_model_name: str) -> None:
    """Save a 2x2 plot of all 4 models' confusion matrices plus the best model plot."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle(
        "Confusion Matrices on Test Set (20% Held-Out Data — Current v2 Cleaning)",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (name, info) in zip(axes.flat, results.items()):
        cm = np.array(info["confusion_matrix"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fake (0)", "Real (1)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        title = f"{name}\n(Test F1: {info['test_f1']:.4f})"
        if name == best_model_name:
            title += "  ★ BEST (CV)"
        ax.set_title(title, fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ALL_CM_PLOT_FILE, dpi=150)
    plt.close(fig)

    best_cm = np.array(results[best_model_name]["confusion_matrix"])
    fig_best, ax_best = plt.subplots(figsize=(6, 5))
    disp_best = ConfusionMatrixDisplay(confusion_matrix=best_cm, display_labels=["Fake (0)", "Real (1)"])
    disp_best.plot(ax=ax_best, cmap="Blues", colorbar=False, values_format="d")
    ax_best.set_title(
        f"Best Model: {best_model_name}\n"
        f"(Test Accuracy: {results[best_model_name]['test_accuracy']:.4f}, "
        f"F1: {results[best_model_name]['test_f1']:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fig_best.savefig(BEST_CM_PLOT_FILE, dpi=150)
    plt.close(fig_best)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve top_words from existing metrics JSON so saved-model metadata stays intact
    existing_metrics = {}
    if METRICS_JSON_FILE.exists():
        existing_metrics = json.loads(METRICS_JSON_FILE.read_text(encoding="utf-8"))

    print("Loading data/cleaned_news.csv...", flush=True)
    df = pd.read_csv(DATA_FILE)
    X = df["content"].astype(str)
    y = df["label"].astype(int)

    # Exact same 80/20 stratified split as Stage 2
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(
        f"Split -> Train: {len(X_train)} (Fake: {(y_train==0).sum()}, Real: {(y_train==1).sum()}) | "
        f"Test: {len(X_test)} (Fake: {(y_test==0).sum()}, Real: {(y_test==1).sum()})",
        flush=True,
    )

    stop_words_list = load_english_stopwords()

    # Stateless regex cleaning (current src/text_utils.py) once per split for speed
    print("Applying current src/text_utils.py cleaning...", flush=True)
    X_train_clean = preprocess_batch(X_train)
    X_test_clean = preprocess_batch(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            LinearSVC(random_state=RANDOM_STATE),
            cv=3,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1"]

    results = {}
    print("\n=== 5-FOLD CROSS-VALIDATION & HELD-OUT TEST EVALUATION (ALL 4 MODELS) ===", flush=True)
    for name, clf in models.items():
        print(f"Evaluating {name}...", flush=True)
        # 1. 5-fold CV on training data only
        cv_pipe = build_eval_pipeline(clf, stop_words_list)
        scores = cross_validate(cv_pipe, X_train_clean, y_train, cv=cv, scoring=scoring, n_jobs=1)

        # 2. Fit on full 80% training split and evaluate on held-out 20% test split
        test_pipe = build_eval_pipeline(clf, stop_words_list)
        test_pipe.fit(X_train_clean, y_train)
        y_pred = test_pipe.predict(X_test_clean)
        cm = confusion_matrix(y_test, y_pred)

        info = {
            "cv_accuracy": float(np.mean(scores["test_accuracy"])),
            "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
            "cv_precision": float(np.mean(scores["test_precision"])),
            "cv_recall": float(np.mean(scores["test_recall"])),
            "cv_f1": float(np.mean(scores["test_f1"])),
            "cv_f1_std": float(np.std(scores["test_f1"])),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred)),
            "test_recall": float(recall_score(y_test, y_pred)),
            "test_f1": float(f1_score(y_test, y_pred)),
            "confusion_matrix": cm.tolist(),
        }
        results[name] = info

        print(
            f"  -> CV F1: {info['cv_f1']:.4f} (±{info['cv_f1_std']:.4f}) | "
            f"Test Acc: {info['test_accuracy']:.4f} | Prec: {info['test_precision']:.4f} | "
            f"Rec: {info['test_recall']:.4f} | F1: {info['test_f1']:.4f}",
            flush=True,
        )

    best_model_name = max(results, key=lambda n: results[n]["cv_f1"])
    print(f"\n>>> Highest CV F1-score: {best_model_name} (saved model file left UNCHANGED)", flush=True)

    # Save updated CSV with all 4 models
    rows = []
    for name, info in results.items():
        rows.append(
            {
                "Model": name,
                "CV Accuracy": round(info["cv_accuracy"], 4),
                "CV Precision": round(info["cv_precision"], 4),
                "CV Recall": round(info["cv_recall"], 4),
                "CV F1": round(info["cv_f1"], 4),
                "Test Accuracy": round(info["test_accuracy"], 4),
                "Test Precision": round(info["test_precision"], 4),
                "Test Recall": round(info["test_recall"], 4),
                "Test F1": round(info["test_f1"], 4),
                "Selected": "YES" if name == best_model_name else "",
            }
        )
    pd.DataFrame(rows).to_csv(COMPARISON_CSV_FILE, index=False)

    # Save updated JSON keeping existing top words intact
    metrics_payload = {
        "best_model": best_model_name,
        "selection_metric": "5-fold CV F1-score (training data only)",
        "label_mapping": {"0": "Fake", "1": "Real"},
        "split": {
            "total_articles": int(len(df)),
            "train_articles": int(len(X_train)),
            "train_fake": int((y_train == 0).sum()),
            "train_real": int((y_train == 1).sum()),
            "test_articles": int(len(X_test)),
            "test_fake": int((y_test == 0).sum()),
            "test_real": int((y_test == 1).sum()),
        },
        "models": results,
        "top_words_source": existing_metrics.get("top_words_source", best_model_name),
        "top_fake_words": existing_metrics.get("top_fake_words", []),
        "top_real_words": existing_metrics.get("top_real_words", []),
    }
    METRICS_JSON_FILE.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save updated 2x2 confusion matrix PNGs
    plot_confusion_matrices(results, best_model_name)

    print("\nUpdated reports:", flush=True)
    print(f"  - {COMPARISON_CSV_FILE}", flush=True)
    print(f"  - {METRICS_JSON_FILE}", flush=True)
    print(f"  - {ALL_CM_PLOT_FILE}", flush=True)
    print(f"  - {BEST_CM_PLOT_FILE}", flush=True)


if __name__ == "__main__":
    main()
