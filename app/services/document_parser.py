
import re
from io import BytesIO
from zipfile import ZipFile, is_zipfile

from pypdf import PdfReader
from docx import Document


MAX_PAGES = 20
MAX_CHARACTERS = 20000

# Phase F2: some generators (e.g. the Google Docs PDF renderer) draw
# every word as a separate text object. pypdf's default extraction then
# returns one word per line, so numbered clauses can no longer be seen.
# Such pages are detected and re-read with pypdf's layout mode. Normal
# pages are extracted exactly as before.
FRAGMENTED_MIN_LINES = 40
FRAGMENTED_MAX_AVG_LINE = 12
LAYOUT_MAX_INDENT = 40


def _looks_fragmented(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if len(lines) < FRAGMENTED_MIN_LINES:
        return False

    average = sum(len(line) for line in lines) / len(lines)
    return average < FRAGMENTED_MAX_AVG_LINE


def _tidy_layout(text):
    """
    Keep line breaks and (capped) leading indentation, which mark
    clause structure; collapse the column padding inside lines.
    Only whitespace changes; the words are untouched.
    """
    lines = []

    for line in text.splitlines():
        if not line.strip():
            lines.append("")
            continue

        indent = len(line) - len(line.lstrip(" "))
        body = re.sub(r"[ \t]{2,}", " ", line.strip())
        lines.append(" " * min(indent, LAYOUT_MAX_INDENT) + body)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")


def _page_text(page):
    text = page.extract_text() or ""

    if _looks_fragmented(text):
        layout = page.extract_text(extraction_mode="layout") or ""

        if layout.strip():
            return _tidy_layout(layout)

    return text


def extract_pdf_text(file_bytes):
    return "\n\n".join(extract_pdf_pages(file_bytes))


def extract_pdf_pages(file_bytes):
    """Text of each PDF page (the same text extract_pdf_text joins)."""
    # Check if this is really a PDF
    if not file_bytes.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF file.")

    try:
        # Read the PDF from memory
        pdf = PdfReader(BytesIO(file_bytes))

        if pdf.is_encrypted:
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        if len(pdf.pages) > MAX_PAGES:
            raise ValueError(
                "PDF cannot exceed 20 pages."
            )

        text_parts = []

        # Extract text from each page
        for page in pdf.pages:
            page_text = _page_text(page)
            text_parts.append(page_text)

        return text_parts

    except ValueError:
        raise

    except Exception:
        raise ValueError(
            "Could not read this PDF document."
        )


def extract_docx_text(file_bytes):
    # DOCX is a ZIP-based file format
    if not is_zipfile(BytesIO(file_bytes)):
        raise ValueError("Invalid DOCX file.")

    # Check archive size before opening
    with ZipFile(BytesIO(file_bytes)) as archive:
        entries = archive.infolist()

        total_size = sum(
            entry.file_size for entry in entries
        )

        if len(entries) > 300 or total_size > 30_000_000:
            raise ValueError(
                "DOCX file is too complex or too large."
            )

        if "word/document.xml" not in archive.namelist():
            raise ValueError("Invalid Word document.")

    try:
        document = Document(BytesIO(file_bytes))

        text_parts = []

        # Extract normal paragraphs
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)

        # Extract text from tables
        for table in document.tables:
            for row in table.rows:
                cells = [
                    cell.text for cell in row.cells
                ]
                text_parts.append(" | ".join(cells))

        return "\n".join(text_parts)

    except Exception:
        raise ValueError(
            "Could not read this Word document."
        )


def extract_document_text(file_bytes, extension):
    return extract_document_text_and_pages(file_bytes, extension)[0]


def extract_document_text_and_pages(file_bytes, extension):
    """
    (text, pages). pages is the per-page text for PDFs (used for page
    references) and None for DOCX. text is validated exactly as before.
    """
    pages = None

    # Select parser based on file extension
    if extension == ".pdf":
        pages = extract_pdf_pages(file_bytes)
        text = "\n\n".join(pages)

    elif extension == ".docx":
        text = extract_docx_text(file_bytes)

    else:
        raise ValueError(
            "Only PDF and DOCX files are supported."
        )

    text = text.strip()

    if not text:
        raise ValueError(
            "No selectable text found. "
            "Scanned documents require OCR."
        )

    if len(text) > MAX_CHARACTERS:
        raise ValueError(
            "Extracted text exceeds 20,000 characters."
        )

    return text, pages
