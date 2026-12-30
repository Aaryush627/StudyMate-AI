"""Extract page text from PDFs and split it into page-aware chunks."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import re

from pypdf import PdfReader


CHUNK_SIZE_CHARS = 3_200
CHUNK_OVERLAP_CHARS = 600


@dataclass(frozen=True)
class PDFPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class PDFChunk:
    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def create_document_id(filename: str, pdf_bytes: bytes) -> str:
    """Return an ID that distinguishes both different content and filenames."""
    digest = sha256(filename.encode("utf-8") + b"\0" + pdf_bytes).hexdigest()
    return digest


def extract_pdf_pages(pdf_bytes: bytes) -> tuple[list[PDFPage], str | None]:
    """Extract text page by page, returning a friendly error for invalid PDFs."""
    if not pdf_bytes:
        return [], "The uploaded PDF is empty."

    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        return [], "This file is not a valid PDF. Please choose a PDF file."

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=False)

        if reader.is_encrypted and not reader.decrypt(""):
            return [], "This PDF is password-protected and cannot be read."

        pages = [
            PDFPage(page_number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
        return pages, None
    except Exception:
        return [], "The PDF is corrupted or cannot be read."


def format_pdf_text(pages: list[PDFPage]) -> str:
    """Join pages for the app's existing extracted-text preview."""
    return "\n\n".join(
        f"--- Page {page.page_number} ---\n{page.text}"
        for page in pages
    )


def split_pdf_into_chunks(
    pages: list[PDFPage], filename: str, document_id: str
) -> list[PDFChunk]:
    """Create overlapping, roughly 800-token chunks without crossing pages."""
    chunks = []

    for page in pages:
        text = re.sub(r"\s+", " ", page.text).strip()
        start = 0
        page_chunk_number = 0

        while start < len(text):
            end = min(start + CHUNK_SIZE_CHARS, len(text))

            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start + CHUNK_SIZE_CHARS // 2:
                    end = boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                page_chunk_number += 1
                chunks.append(
                    PDFChunk(
                        chunk_id=(
                            f"{document_id}-p{page.page_number}-c{page_chunk_number}"
                        ),
                        text=chunk_text,
                        metadata={
                            "document_id": document_id,
                            "filename": filename,
                            "page_number": page.page_number,
                        },
                    )
                )

            if end >= len(text):
                break

            start = max(end - CHUNK_OVERLAP_CHARS, start + 1)

    return chunks