"""
OCR helper using Tesseract OCR (English only).

Works on Linux (including Streamlit Community Cloud), macOS, and Windows:
1. Checks system PATH first ("tesseract")
2. Falls back to standard Linux paths (/usr/bin/tesseract, /usr/local/bin/tesseract)
3. Falls back to default Windows install locations on Windows only
"""

import os
from pathlib import Path
import re
import shutil
from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract

DEFAULT_WINDOWS_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)

DEFAULT_LINUX_PATHS = (
    Path("/usr/bin/tesseract"),
    Path("/usr/local/bin/tesseract"),
)

# Allowed image formats reported by Pillow (JPG and JPEG are both "JPEG")
ALLOWED_FORMATS = {"JPEG", "PNG"}

# Regex to verify at least some readable English letters were extracted
HAS_ENGLISH_LETTERS = re.compile(r"[A-Za-z]")


def find_tesseract_path() -> Path | None:
    """Return the Tesseract executable path from PATH or OS-specific defaults."""
    on_path = shutil.which("tesseract")
    if on_path:
        return Path(on_path)

    candidates = DEFAULT_WINDOWS_PATHS if os.name == "nt" else DEFAULT_LINUX_PATHS
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def check_tesseract_installed() -> Path:
    """Locate Tesseract, configure pytesseract, or raise a clear error if missing."""
    tesseract_path = find_tesseract_path()
    if tesseract_path is None:
        if os.name == "nt":
            hint = "Install it with: winget install --id UB-Mannheim.TesseractOCR"
        else:
            hint = (
                "Install it with: sudo apt install tesseract-ocr "
                "(or ensure packages.txt includes 'tesseract-ocr' on Streamlit Community Cloud)."
            )
        raise FileNotFoundError(
            f"Tesseract OCR was not found on PATH or in the default system location. {hint}"
        )
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_path)
    return tesseract_path


def load_and_validate_image(image_file) -> Image.Image:
    """
    Open an uploaded image file and verify it is a valid, uncorrupted JPG/JPEG/PNG.

    Raises ValueError with a clear message if the image is invalid or unreadable.
    """
    try:
        if hasattr(image_file, "seek"):
            image_file.seek(0)
        image = Image.open(image_file)
        image_format = (image.format or "").upper()
        # Force reading pixel data so corrupted files fail right away
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image."
        ) from exc

    if image_format not in ALLOWED_FORMATS:
        raise ValueError(
            f"Unsupported image format ({image_format or 'unknown'}). "
            "Please upload a JPG, JPEG, or PNG file."
        )

    # Fix rotated smartphone photos using EXIF orientation tags
    image = ImageOps.exif_transpose(image)
    return image


def extract_text_from_image(image_file) -> tuple[Image.Image, str]:
    """
    Validate an image and extract English text using Tesseract OCR.

    Returns:
        (image, extracted_text)

    Raises:
        FileNotFoundError: if Tesseract OCR is missing.
        ValueError: if the image is invalid or contains no readable English text.
    """
    check_tesseract_installed()
    image = load_and_validate_image(image_file)

    # Convert to grayscale for cleaner OCR accuracy on screenshots and scans
    ocr_image = image.convert("L")

    # Upscale very small images slightly so small text is easier for Tesseract to read
    width, height = ocr_image.size
    if 0 < width < 800:
        ocr_image = ocr_image.resize((width * 2, height * 2), Image.Resampling.LANCZOS)

    try:
        raw_text = pytesseract.image_to_string(ocr_image, lang="eng")
    except pytesseract.TesseractError as exc:
        raise ValueError(f"Tesseract could not read this image: {exc}") from exc

    # Clean excessive blank lines and trailing spaces while keeping paragraph breaks
    cleaned_lines = [line.strip() for line in raw_text.splitlines()]
    extracted_text = "\n".join(line for line in cleaned_lines if line)

    if not extracted_text or not HAS_ENGLISH_LETTERS.search(extracted_text):
        raise ValueError(
            "No readable English text was found in this image. "
            "Please try a clearer, sharper image containing printed English text."
        )

    return image, extracted_text
