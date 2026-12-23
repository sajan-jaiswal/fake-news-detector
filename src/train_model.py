"""
Stage 2: Train, Compare, and Save Fake News Detection Models.

This script:
1. Loads data/cleaned_news.csv.
2. Splits 80% train / 20% test with stratification BEFORE fitting anything.
3. Builds a scikit-learn Pipeline with:
      - Text preprocessing (removes source clues, credits, publisher names, noise)
      - TF-IDF vectorization (with NLTK English stopwords)
      - Classifier
   Putting everything inside Pipeline prevents data leakage.
4. Compares 4 models using 5-fold cross-validation on the TRAINING set only:
      - Logistic Regression
      - Naive Bayes (MultinomialNB)
      - Random Forest
      - Calibrated Linear SVM (LinearSVC wrapped in CalibratedClassifierCV)
5. Picks the best model using training CV F1-score (no test-set peeking).
6. Fits all 4 models on the full training set and reports held-out test metrics.
7. Saves the best pipeline to models/best_model.joblib.
8. Saves metrics, comparison table, and confusion matrix plots to reports/.
9. Prints the top 20 words influencing Fake and Real predictions.
"""

from pathlib import Path
import json
import sys
import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so plots save cleanly to PNG
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

# Add project root to sys.path so "src.text_utils" is saved properly by joblib
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.text_utils import preprocess_batch

# Paths
DATA_FILE = BASE_DIR / "data" / "cleaned_news.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
V1_METRICS_FILE = REPORTS_DIR / "v1_backup" / "model_metrics.json"

BEST_MODEL_FILE = MODELS_DIR / "best_model.joblib"
METRICS_JSON_FILE = REPORTS_DIR / "model_metrics.json"
COMPARISON_CSV_FILE = REPORTS_DIR / "model_comparison.csv"
V1_VS_V2_CSV_FILE = REPORTS_DIR / "v1_vs_v2_comparison.csv"
ALL_CM_PLOT_FILE = REPORTS_DIR / "confusion_matrices.png"
BEST_CM_PLOT_FILE = REPORTS_DIR / "best_model_confusion_matrix.png"
TOP_WORDS_FILE = REPORTS_DIR / "top_words.txt"

RANDOM_STATE = 42


def load_english_stopwords() -> list[str]:
    """Download (if needed) and return NLTK English stopwords as a plain list."""
    try:
        words = stopwords.words("english")
    except LookupError:
        print("Downloading NLTK English stopwords...")
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")
    # Also ignore leftover contraction/artifact fragments
    return sorted(set(words))


def build_eval_pipeline(classifier, stop_words_list: list[str]) -> Pipeline:
    """Create a leak-free Pipeline for CV/training on already regex-cleaned text."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words=stop_words_list,
                    ngram_range=(1, 2),   # Single words and 2-word phrases
                    max_features=20000,   # Keep top 20,000 most useful features
                    min_df=2,             # Ignore words appearing in only 1 article
                    sublinear_tf=True,    # Smooth out very frequent words
                ),
            ),
            ("classifier", classifier),
        ]
    )


def wrap_full_pipeline(fitted_eval_pipeline: Pipeline) -> Pipeline:
    """Attach the stateless preprocessing step so the saved Pipeline accepts raw text."""
    return Pipeline(
        steps=[
            ("preprocess", FunctionTransformer(preprocess_batch, validate=False)),
            ("tfidf", fitted_eval_pipeline.named_steps["tfidf"]),
            ("classifier", fitted_eval_pipeline.named_steps["classifier"]),
        ]
    )


def get_top_words(pipeline: Pipeline, top_n: int = 20) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """
    Extract the top N words/phrases pushing predictions toward Fake (0) and Real (1).
    Works for Logistic Regression, Calibrated Linear SVM, and Multinomial Naive Bayes.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = np.array(vectorizer.get_feature_names_out())

    if hasattr(classifier, "coef_"):
        # Logistic Regression: negative = Fake (0), positive = Real (1)
        weights = classifier.coef_[0]
    elif isinstance(classifier, CalibratedClassifierCV):
        # Average the linear weights across the calibrated LinearSVC folds
        coefs = [
            cal.estimator.coef_[0]
            for cal in classifier.calibrated_classifiers_
            if hasattr(cal.estimator, "coef_")
        ]
        weights = np.mean(coefs, axis=0)
    elif hasattr(classifier, "feature_log_prob_"):
        # Multinomial Naive Bayes: log P(word|Real) - log P(word|Fake)
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    elif hasattr(classifier, "feature_importances_"):
        # Random Forest has unsigned importances only; cannot directly separate Fake vs Real
        top_idx = np.argsort(classifier.feature_importances_)[::-1][:top_n]
        items = [(str(feature_names[i]), float(classifier.feature_importances_[i])) for i in top_idx]
        return items, items
    else:
        return [], []

    # Most negative weights -> Fake (label 0)
    fake_indices = np.argsort(weights)[:top_n]
    fake_words = [(str(feature_names[i]), float(weights[i])) for i in fake_indices]

    # Most positive weights -> Real (label 1)
    real_indices = np.argsort(weights)[::-1][:top_n]
    real_words = [(str(feature_names[i]), float(weights[i])) for i in real_indices]

    return fake_words, real_words


def plot_confusion_matrices(results: dict, best_model_name: str) -> None:
    """Save a side-by-side plot of all trained models' confusion matrices and one for the best model."""
    num_models = len(results)
    cols = 2
    rows = (num_models + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(11, 5 * rows))
    axes_list = np.array(axes).reshape(-1)
    fig.suptitle("Confusion Matrices on Test Set (20% Held-Out Data — Improved v2)", fontsize=14, fontweight="bold")

    for ax, (name, info) in zip(axes_list, results.items()):
        cm = np.array(info["confusion_matrix"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fake (0)", "Real (1)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        title = f"{name}\n(Test F1: {info['test_f1']:.4f})"
        if name == best_model_name:
            title += "  ★ BEST (CV)"
        ax.set_title(title, fontsize=11)

    for ax in axes_list[num_models:]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(ALL_CM_PLOT_FILE, dpi=150)
    plt.close(fig)

    # Save a separate larger chart for the winning model
    best_cm = np.array(results[best_model_name]["confusion_matrix"])
    fig_best, ax_best = plt.subplots(figsize=(6, 5))
    disp_best = ConfusionMatrixDisplay(confusion_matrix=best_cm, display_labels=["Fake (0)", "Real (1)"])
    disp_best.plot(ax=ax_best, cmap="Blues", colorbar=False, values_format="d")
    ax_best.set_title(
        f"Best Model: {best_model_name}\n(Test Accuracy: {results[best_model_name]['test_accuracy']:.4f}, "
        f"F1: {results[best_model_name]['test_f1']:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fig_best.savefig(BEST_CM_PLOT_FILE, dpi=150)
    plt.close(fig_best)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned dataset from Stage 1
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {DATA_FILE}")

    print("Loading data/cleaned_news.csv...")
    df = pd.read_csv(DATA_FILE)
    X = df["content"].astype(str)
    y = df["label"].astype(int)

    # 2. Split 80/20 with stratification BEFORE fitting anything
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\n=== DATA SPLIT (80% Train / 20% Test, Stratified) ===")
    print(f"Training articles: {len(X_train)}  (Fake: {(y_train == 0).sum()}, Real: {(y_train == 1).sum()})")
    print(f"Test articles:     {len(X_test)}   (Fake: {(y_test == 0).sum()}, Real: {(y_test == 1).sum()})")

    # 3. Load NLTK stopwords once (saved as a plain list inside the pipeline)
    stop_words_list = load_english_stopwords()

    # Apply the stateless text cleaner once per split to speed up 5-fold CV.
    # Because preprocess_batch cleans each article independently using fixed regex
    # rules (it never learns from the data), there is zero data leakage.
    # TF-IDF and every classifier are still fit INSIDE the Pipeline on each fold.
    print("\nCleaning train and test text (removing source clues and publisher names)...", flush=True)
    X_train_clean = preprocess_batch(X_train)
    X_test_clean = preprocess_batch(X_test)

    # 4. Define the 2 models to retrain for Stage 2 v2
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Calibrated Linear SVM": CalibratedClassifierCV(
            LinearSVC(random_state=RANDOM_STATE),
            cv=3,
        ),
    }

    # 5. Cross-validate on TRAINING DATA ONLY to select the best model fairly
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1"]

    print("\n=== 5-FOLD CROSS-VALIDATION (TRAINING DATA ONLY) ===", flush=True)
    cv_summary = {}
    for name, clf in models.items():
        print(f"Running 5-fold CV for {name}...", flush=True)
        pipeline = build_eval_pipeline(clf, stop_words_list)
        scores = cross_validate(
            pipeline,
            X_train_clean,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,  # Safe on Windows; avoids duplicating large text arrays across processes
        )
        cv_summary[name] = {
            "cv_accuracy": float(np.mean(scores["test_accuracy"])),
            "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
            "cv_precision": float(np.mean(scores["test_precision"])),
            "cv_recall": float(np.mean(scores["test_recall"])),
            "cv_f1": float(np.mean(scores["test_f1"])),
            "cv_f1_std": float(np.std(scores["test_f1"])),
        }
        print(
            f"  -> CV Accuracy: {cv_summary[name]['cv_accuracy']:.4f} | "
            f"Precision: {cv_summary[name]['cv_precision']:.4f} | "
            f"Recall: {cv_summary[name]['cv_recall']:.4f} | "
            f"F1: {cv_summary[name]['cv_f1']:.4f} (±{cv_summary[name]['cv_f1_std']:.4f})",
            flush=True,
        )

    # Pick the best model strictly from training CV F1-score
    best_model_name = max(cv_summary, key=lambda n: cv_summary[n]["cv_f1"])
    print(f"\n>>> Best model selected by training CV F1-score: {best_model_name}", flush=True)

    # 6. Fit each model on the full 80% training set and evaluate on the held-out 20% test set
    print("\n=== HELD-OUT TEST SET RESULTS (20% UNSEEN DATA) ===", flush=True)
    results = {}
    fitted_pipelines = {}

    for name, clf in models.items():
        pipeline = build_eval_pipeline(clf, stop_words_list)
        pipeline.fit(X_train_clean, y_train)
        y_pred = pipeline.predict(X_test_clean)
        cm = confusion_matrix(y_test, y_pred)

        info = {
            **cv_summary[name],
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred)),
            "test_recall": float(recall_score(y_test, y_pred)),
            "test_f1": float(f1_score(y_test, y_pred)),
            "confusion_matrix": cm.tolist(),
        }
        results[name] = info
        fitted_pipelines[name] = pipeline

        print(
            f"{name:22s} | Acc: {info['test_accuracy']:.4f} | "
            f"Prec: {info['test_precision']:.4f} | "
            f"Rec: {info['test_recall']:.4f} | "
            f"F1: {info['test_f1']:.4f}",
            flush=True,
        )

    # 7. Wrap the winning pipeline with raw-text preprocessing and save it
    best_pipeline = wrap_full_pipeline(fitted_pipelines[best_model_name])
    joblib.dump(best_pipeline, BEST_MODEL_FILE)
    print(f"\nSaved best end-to-end pipeline to: {BEST_MODEL_FILE}", flush=True)

    # 8. Extract top 20 giveaway/influential words for Fake and Real
    fake_words, real_words = get_top_words(best_pipeline, top_n=20)
    top_words_source = best_model_name

    # If the winner is Random Forest, also inspect Logistic Regression weights for directional words
    if best_model_name == "Random Forest":
        fake_words, real_words = get_top_words(fitted_pipelines["Logistic Regression"], top_n=20)
        top_words_source = "Logistic Regression (used for Fake vs Real direction)"

    print(f"\n=== TOP 20 WORDS FOR FAKE (label 0) — from {top_words_source} ===")
    for rank, (word, weight) in enumerate(fake_words, start=1):
        print(f"{rank:2d}. {word:22s} ({weight:+.4f})")

    print(f"\n=== TOP 20 WORDS FOR REAL (label 1) — from {top_words_source} ===")
    for rank, (word, weight) in enumerate(real_words, start=1):
        print(f"{rank:2d}. {word:22s} ({weight:+.4f})")

    # 9. Save reports (CSV, JSON, top words text, and confusion matrix plots)
    comparison_rows = []
    for name, info in results.items():
        comparison_rows.append(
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
    pd.DataFrame(comparison_rows).to_csv(COMPARISON_CSV_FILE, index=False)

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
        "top_words_source": top_words_source,
        "top_fake_words": [{"word": w, "weight": round(val, 4)} for w, val in fake_words],
        "top_real_words": [{"word": w, "weight": round(val, 4)} for w, val in real_words],
    }
    METRICS_JSON_FILE.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Save readable text file of top 20 words
    lines = [
        f"Top 20 Influential Words ({top_words_source})",
        "=" * 55,
        "\nTop 20 Words for FAKE (label 0):",
    ]
    for rank, (word, weight) in enumerate(fake_words, start=1):
        lines.append(f"{rank:2d}. {word:22s} ({weight:+.4f})")
    lines.append("\nTop 20 Words for REAL (label 1):")
    for rank, (word, weight) in enumerate(real_words, start=1):
        lines.append(f"{rank:2d}. {word:22s} ({weight:+.4f})")
    TOP_WORDS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    plot_confusion_matrices(results, best_model_name)

    # 10. Compare new (v2) scores against backed-up old (v1) scores
    if V1_METRICS_FILE.exists():
        v1_data = json.loads(V1_METRICS_FILE.read_text(encoding="utf-8"))
        print("\n=== OLD (v1) vs NEW (v2) COMPARISON ===", flush=True)
        compare_rows = []
        for name, new_info in results.items():
            old_info = v1_data["models"].get(name)
            if not old_info:
                continue
            row = {
                "Model": name,
                "Old CV F1": round(old_info["cv_f1"], 4),
                "New CV F1": round(new_info["cv_f1"], 4),
                "Diff CV F1": round(new_info["cv_f1"] - old_info["cv_f1"], 4),
                "Old Test Acc": round(old_info["test_accuracy"], 4),
                "New Test Acc": round(new_info["test_accuracy"], 4),
                "Diff Test Acc": round(new_info["test_accuracy"] - old_info["test_accuracy"], 4),
                "Old Test F1": round(old_info["test_f1"], 4),
                "New Test F1": round(new_info["test_f1"], 4),
                "Diff Test F1": round(new_info["test_f1"] - old_info["test_f1"], 4),
            }
            compare_rows.append(row)
            print(
                f"{name:22s} | CV F1: {row['Old CV F1']:.4f} -> {row['New CV F1']:.4f} ({row['Diff CV F1']:+.4f}) | "
                f"Test Acc: {row['Old Test Acc']:.4f} -> {row['New Test Acc']:.4f} ({row['Diff Test Acc']:+.4f}) | "
                f"Test F1: {row['Old Test F1']:.4f} -> {row['New Test F1']:.4f} ({row['Diff Test F1']:+.4f})",
                flush=True,
            )
        pd.DataFrame(compare_rows).to_csv(V1_VS_V2_CSV_FILE, index=False)

    print("\nSaved reports to:")
    print(f"  - {COMPARISON_CSV_FILE}")
    print(f"  - {METRICS_JSON_FILE}")
    print(f"  - {TOP_WORDS_FILE}")
    print(f"  - {ALL_CM_PLOT_FILE}")
    print(f"  - {BEST_CM_PLOT_FILE}")
    if V1_METRICS_FILE.exists():
        print(f"  - {V1_VS_V2_CSV_FILE}")


if __name__ == "__main__":
    main()
