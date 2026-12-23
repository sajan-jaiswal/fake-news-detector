"""
Shared text preprocessing utilities for Stage 2 (training) and later stages (web app).

Keeping these functions in a separate module ensures that when we save the
scikit-learn Pipeline with joblib, any script (like the Streamlit app later)
can load the pipeline and run the exact same cleaning steps.
"""

import re

# ---------------------------------------------------------
# Patterns for removing source clues and noise
# ---------------------------------------------------------

# Web links (including incomplete bare prefixes like "http://" or "www.")
URL_PATTERN = re.compile(
    r"(https?://\S*|www\.\S*|pic\.twitter\.com/\S*)",
    flags=re.IGNORECASE,
)

# Twitter / social media handles such as "@realDonaldTrump"
MENTION_PATTERN = re.compile(r"@\w+")

# Common image/video credit phrases that strongly leak which CSV a row came from
CREDIT_PHRASES = [
    r"\bfeatured\s+image(?:\s+(?:via|from|credit|by)\s+[^.!?\n]{0,60})?",
    r"\b(?:image|photo|video|screen\s*capture|screenshot)\s+(?:via|by|credit|courtesy\s+of)\s+[^.!?\n]{0,60}",
    r"\b(?:photo|image|video)\s+credit\s*:?\s*[^.!?\n]{0,60}",
    r"\bscreen\s*capture\b",
    r"\bscreenshot\b",
    r"\bgetty\s+images\b",
    r"\bgetty\b",
    r"\bshutterstock\b",
    r"\bflickr\b",
    r"\bap\s+photo\b",
    r"\bfile\s+photo\b",
    r"\bread\s+more(?:\s+here)?\b",
    r"\bread\s+the\s+rest\b",
    r"\bshare\s+this\b",
    r"\bfollow\s+us\b",
    r"\bclick\s+here\b",
    r"\bsubscribe\b",
    r"\bwatch\s*:",
    r"\bbreaking\s*:",
    r"\bvideo\s*:",
    r"\bupdate\s*:",
    r"\bh/t\b",
]

# Common publisher, agency, and website names (fake-leaning and mainstream)
PUBLISHER_NAMES = [
    r"21st\s+century\s+wire",
    r"21wire",
    r"gateway\s+pundit",
    r"daily\s+caller",
    r"raw\s+story",
    r"addicting\s+info",
    r"occupy\s+democrats",
    r"truthfeed",
    r"zero\s+hedge",
    r"natural\s+news",
    r"before\s+it'?s\s+news",
    r"infowars",
    r"breitbart",
    r"usuncut",
    r"reuters",
    r"associated\s+press",
    r"new\s+york\s+times",
    r"washington\s+post",
    r"wall\s+street\s+journal",
    r"wsj",
    r"fox\s+news",
    r"nbc\s+news",
    r"cbs\s+news",
    r"abc\s+news",
    r"msnbc",
    r"cnbc",
    r"cnn",
    r"nbc",
    r"cbs",
    r"bbc",
    r"npr",
    r"politico",
    r"bloomberg",
    r"huffington\s+post",
    r"huffpost",
    r"buzzfeed",
    r"daily\s+mail",
    r"the\s+guardian",
    r"usa\s+today",
    r"los\s+angeles\s+times",
    r"talking\s+points\s+memo",
    r"mother\s+jones",
    r"the\s+hill",
    r"salon",
    r"slate",
    r"vox",
    r"afp",
    r"upi",
    r"youtube",
    r"twitter",
]

# Extra giveaway words spotted in Stage 2 (v1) top-word analysis
EXTRA_CLUES = [
    r"via",
    r"video",
    r"watch",
    r"factbox",
    r"wfb",
]

# Weekday names and common abbreviations
WEEKDAYS = [
    r"monday", r"tuesday", r"wednesday", r"thursday", r"friday", r"saturday", r"sunday",
    r"mon", r"tue", r"tues", r"wed", r"thu", r"thur", r"thurs", r"fri", r"sat", r"sun",
]

# Month names and common abbreviations
# NOTE: "may" and "march" are intentionally kept because they are ordinary English words.
MONTHS = [
    r"january", r"february", r"april", r"june", r"july", r"august",
    r"september", r"october", r"november", r"december",
    r"jan", r"feb", r"mar", r"apr", r"jun", r"jul", r"aug",
    r"sep", r"sept", r"oct", r"nov", r"dec",
]

CREDIT_PATTERN = re.compile(
    "(?:" + "|".join(CREDIT_PHRASES) + ")",
    flags=re.IGNORECASE,
)

PUBLISHER_PATTERN = re.compile(
    r"\b(?:" + "|".join(PUBLISHER_NAMES) + r")\b",
    flags=re.IGNORECASE,
)

# \b ensures whole words only (e.g., "mon" won't break "money", "nov" won't break "novel")
EXTRA_CLUES_PATTERN = re.compile(
    r"\b(?:" + "|".join(EXTRA_CLUES + WEEKDAYS + MONTHS) + r")\b",
    flags=re.IGNORECASE,
)

# Keep only lowercase English letters and spaces
NON_LETTER_PATTERN = re.compile(r"[^a-z\s]")

# Remove stray single-letter fragments (e.g., "s" from "Trump s", "t" from "didn t")
SINGLE_LETTER_PATTERN = re.compile(r"\b[a-z]\b")

# Collapse multiple spaces into one
MULTISPACE_PATTERN = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Clean a single news article string before TF-IDF vectorization."""
    if not isinstance(text, str):
        return ""

    # 1. Remove web links and @mentions
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)

    # 2. Remove image credits, "Featured image", "Read more", etc.
    text = CREDIT_PATTERN.sub(" ", text)

    # 3. Remove publisher and media outlet names
    text = PUBLISHER_PATTERN.sub(" ", text)

    # 4. Remove extra giveaway words, weekdays, and months (keeping "may" and "march")
    text = EXTRA_CLUES_PATTERN.sub(" ", text)

    # 5. Lowercase and keep only English letters
    text = text.lower()
    text = NON_LETTER_PATTERN.sub(" ", text)

    # 6. Remove leftover single letters and extra spaces
    text = SINGLE_LETTER_PATTERN.sub(" ", text)
    text = MULTISPACE_PATTERN.sub(" ", text).strip()

    return text


def preprocess_batch(texts):
    """Apply preprocess_text to a list/Series of texts (used inside Pipeline)."""
    return [preprocess_text(t) for t in texts]


def ensure_nltk_stopwords() -> list[str]:
    """
    Return NLTK English stopwords, downloading the corpus automatically if missing.

    Returns an empty list (without crashing) if the download fails offline.
    """
    import nltk
    from nltk.corpus import stopwords

    try:
        return sorted(set(stopwords.words("english")))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            return sorted(set(stopwords.words("english")))
        except Exception:
            return []
