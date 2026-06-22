"""Resume text extraction from PDFs.

The extractor prefers embedded text from PyMuPDF and falls back to OCR when a
page looks scanned or image-based.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

from .config import load_config


FileLike = Union[str, Path, bytes, BinaryIO]


def _read_pdf_source(source: FileLike) -> bytes:
    """Normalize input into raw PDF bytes."""

    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    return source.read()


def _ocr_page(page: fitz.Page) -> str:
    """Run OCR on a rendered page image.

    Tesseract is imported lazily so the rest of the app still works when OCR is
    not installed.
    """

    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    image = Image.open(BytesIO(pixmap.tobytes("png")))
    return pytesseract.image_to_string(image)


def extract_text_from_pdf(source: FileLike) -> str:
    """Extract text from a PDF file with an OCR fallback."""

    config = load_config()
    raw_pdf = _read_pdf_source(source)
    if not raw_pdf:
        return ""

    try:
        import fitz  # PyMuPDF
    except ImportError:
        try:
            import pymupdf as fitz
        except ImportError as exc:
            raise ImportError("PyMuPDF is required to extract text from PDFs.") from exc

    extracted_pages: list[str] = []
    document = fitz.open(stream=raw_pdf, filetype="pdf")

    for page in document:
        page_text = page.get_text("text").strip()
        if len(page_text) < config.ocr_min_text_length:
            ocr_text = _ocr_page(page).strip()
            page_text = page_text if len(page_text) >= len(ocr_text) else ocr_text
        extracted_pages.append(page_text)

    document.close()
    return "\n".join(part for part in extracted_pages if part).strip()


def extract_text_from_file(source: FileLike) -> str:
    """Extract text from either a PDF or a plain text file.

    The helper keeps the CLI convenient for sample `.txt` resumes while still
    supporting PDF uploads in the web app.
    """

    if isinstance(source, (str, Path)) and Path(source).suffix.lower() == ".txt":
        return Path(source).read_text(encoding="utf-8", errors="ignore")

    if isinstance(source, bytes):
        if source.lstrip().startswith(b"%PDF"):
            return extract_text_from_pdf(source)
        try:
            return source.decode("utf-8", errors="ignore")
        except Exception:
            return ""

    if hasattr(source, "name"):
        name = getattr(source, "name", "")
        if isinstance(name, str) and name.lower().endswith(".txt"):
            raw_text = source.read()
            if isinstance(raw_text, bytes):
                return raw_text.decode("utf-8", errors="ignore")
            return str(raw_text)

    return extract_text_from_pdf(source)
