"""
Stage 1: Load and Clean the Fake and Real News Dataset.

This script:
1. Loads data/Fake.csv and data/True.csv (without changing the original files).
2. Adds a label column (0 = Fake, 1 = Real).
3. Combines title and text (and drops subject and date because they give away the label).
4. Removes Reuters tags, datelines, links, empty rows, and duplicate articles.
5. Saves the cleaned dataset to data/cleaned_news.csv.
6. Prints counts before and after cleaning, plus 3 cleaned examples of each class.
"""

from pathlib import Path
import re
import pandas as pd

# Project root folder (one level above src/)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

FAKE_FILE = DATA_DIR / "Fake.csv"
TRUE_FILE = DATA_DIR / "True.csv"
OUTPUT_FILE = DATA_DIR / "cleaned_news.csv"

# ---------------------------------------------------------
# Regular expression patterns for cleaning article text
# ---------------------------------------------------------

# Matches URLs like http://..., https://..., www.example.com, and pic.twitter.com/...
URL_PATTERN = re.compile(
    r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+)",
    flags=re.IGNORECASE,
)

# Matches datelines at the start of an article, for example:
#   "WASHINGTON (Reuters) - "
#   "NEW YORK/LONDON, Dec 31 (Reuters) - "
#   "GENEVA (Reuters) — "
#   "WASHINGTON (AP) - "
#   "PARIS, May 3 - "
DATELINE_PATTERN = re.compile(
    r"^\s*(?:[A-Z][A-Z\s./'-]{1,40})?"          # Optional ALL-CAPS city name(s)
    r"(?:,\s*[A-Za-z]{3,9}\.?\s+\d{1,2}(?:,\s*\d{4})?)?\s*"  # Optional date
    r"(?:\([^)]{1,30}\))?\s*"                    # Optional agency tag like (Reuters)
    r"[-–—]\s*"                                  # Dash separating dateline from body
)

# Matches datelines that are ONLY an ALL-CAPS city + agency tag (no dash needed)
REUTERS_DATELINE_PATTERN = re.compile(
    r"^\s*(?:[A-Z][A-Z\s./'-]{1,40}(?:,\s*[A-Za-z]{3,9}\.?\s+\d{1,2})?\s*)?"
    r"\(Reuters\)\s*[-–—:]?\s*",
    flags=re.IGNORECASE,
)

# Matches any remaining "Reuters" tag anywhere in the article text
REUTERS_TAG_PATTERN = re.compile(
    r"\(\s*Reuters\s*\)|\bReuters\b",
    flags=re.IGNORECASE,
)

# Matches multiple spaces, tabs, or newlines so we can collapse them to one space
MULTISPACE_PATTERN = re.compile(r"\s+")


def clean_body_text(text: str) -> str:
    """Clean the main body text of a news article."""
    if not isinstance(text, str):
        return ""

    # 1. Remove leading Reuters dateline (e.g., "WASHINGTON (Reuters) - ")
    text = REUTERS_DATELINE_PATTERN.sub("", text)

    # 2. Remove other leading datelines (e.g., "NEW YORK, Dec 5 (AP) - ")
    #    Only strip when the opening starts with an ALL-CAPS city or agency tag
    if re.match(r"^\s*[A-Z]{2,}(?:[\s./'-]+[A-Z]{2,})*\s*(?:,|\(|[-–—])", text):
        text = DATELINE_PATTERN.sub("", text, count=1)

    # 3. Remove any remaining Reuters tags or mentions
    text = REUTERS_TAG_PATTERN.sub(" ", text)

    # 4. Remove web links (URLs)
    text = URL_PATTERN.sub(" ", text)

    # 5. Collapse extra whitespace and trim leading/trailing spaces
    text = MULTISPACE_PATTERN.sub(" ", text).strip()

    # 6. Strip any leftover leading dash or colon after dateline removal
    text = re.sub(r"^[-–—:,;\s]+", "", text).strip()

    return text


def clean_title_text(title: str) -> str:
    """Clean the headline (title) of a news article."""
    if not isinstance(title, str):
        return ""

    # Remove Reuters tags and links from the headline as well
    title = REUTERS_TAG_PATTERN.sub(" ", title)
    title = URL_PATTERN.sub(" ", title)

    # Collapse extra spaces and trim
    title = MULTISPACE_PATTERN.sub(" ", title).strip()
    return title


def print_examples(df: pd.DataFrame, label_value: int, label_name: str, count: int = 3) -> None:
    """Print a few cleaned article examples (shortened for easy reading)."""
    print(f"\n--- {count} Cleaned {label_name} Examples ---")
    samples = df[df["label"] == label_value].head(count)
    for idx, row in enumerate(samples.itertuples(), start=1):
        preview = row.content[:260]
        if len(row.content) > 260:
            preview += "..."
        print(f"{idx}. {preview}\n")


def main() -> None:
    # 1. Check that both original CSV files exist
    if not FAKE_FILE.exists() or not TRUE_FILE.exists():
        raise FileNotFoundError(
            f"Could not find dataset files. Expected:\n  {FAKE_FILE}\n  {TRUE_FILE}"
        )

    print("Loading original dataset files...")
    fake_df = pd.read_csv(FAKE_FILE)
    true_df = pd.read_csv(TRUE_FILE)

    # Save original counts before any cleaning
    raw_fake_count = len(fake_df)
    raw_true_count = len(true_df)
    print("\n=== BEFORE CLEANING ===")
    print(f"Fake articles (label 0): {raw_fake_count}")
    print(f"Real articles (label 1): {raw_true_count}")
    print(f"Total articles:          {raw_fake_count + raw_true_count}")

    # 2. Add label column: 0 = Fake, 1 = Real
    fake_df["label"] = 0
    true_df["label"] = 1

    # 3. Combine both datasets and keep ONLY title, text, and label
    #    (We intentionally drop 'subject' and 'date' because they leak the label.)
    df = pd.concat([fake_df, true_df], ignore_index=True)
    df = df[["title", "text", "label"]].copy()

    # 4. Clean title and text separately
    print("\nCleaning text (removing Reuters tags, datelines, links)...")
    df["title"] = df["title"].fillna("").apply(clean_title_text)
    df["text"] = df["text"].fillna("").apply(clean_body_text)

    # 5. Remove empty rows (blank title+text, or blank body text)
    #    In Fake.csv, some rows have only spaces or a link as the body text.
    before_empty = len(df)
    df = df[(df["title"] != "") | (df["text"] != "")].copy()
    empty_removed = before_empty - len(df)

    before_empty_body = len(df)
    df = df[df["text"] != ""].copy()
    empty_body_removed = before_empty_body - len(df)

    # Combine cleaned title and body text into one 'content' column
    def combine_title_and_text(title: str, text: str) -> str:
        if title and text:
            if title[-1] in ".!?":
                return f"{title} {text}"
            return f"{title}. {text}"
        return title or text

    df["content"] = [
        combine_title_and_text(t, b) for t, b in zip(df["title"], df["text"])
    ]

    # Keep only the final columns needed for Stage 2
    df = df[["content", "label"]].copy()

    # 6. Remove duplicate articles (case-insensitive check using a helper column)
    df["dedup_key"] = df["content"].str.lower()

    # If the exact same text appears in BOTH Fake and Real, remove all copies
    # so the model does not get confused by conflicting labels
    label_counts = df.groupby("dedup_key")["label"].nunique()
    conflicting_keys = label_counts[label_counts > 1].index
    before_conflicts = len(df)
    df = df[~df["dedup_key"].isin(conflicting_keys)].copy()
    conflicts_removed = before_conflicts - len(df)

    # Remove remaining duplicate rows within the same class
    before_dupes = len(df)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first").copy()
    dupes_removed = before_dupes - len(df)

    # Drop the temporary helper column
    df = df.drop(columns=["dedup_key"])

    # Shuffle the rows once using a fixed seed so results are repeatable
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # 7. Save cleaned dataset without modifying the original CSV files
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    # 8. Print cleaning summary and final counts
    clean_fake_count = int((df["label"] == 0).sum())
    clean_true_count = int((df["label"] == 1).sum())

    print("\n=== CLEANING SUMMARY ===")
    print(f"Empty content rows removed:         {empty_removed}")
    print(f"Rows with empty body text removed:  {empty_body_removed}")
    print(f"Conflicting Fake/Real rows removed: {conflicts_removed}")
    print(f"Duplicate rows removed:             {dupes_removed}")

    print("\n=== AFTER CLEANING ===")
    print(f"Fake articles (label 0): {clean_fake_count}")
    print(f"Real articles (label 1): {clean_true_count}")
    print(f"Total articles:          {clean_fake_count + clean_true_count}")
    print(f"\nSaved cleaned dataset to: {OUTPUT_FILE}")

    # 9. Show 3 cleaned examples of each category
    print_examples(df, label_value=0, label_name="Fake", count=3)
    print_examples(df, label_value=1, label_name="Real", count=3)


if __name__ == "__main__":
    main()
