"""Extract searchable text and tabular data from uploaded PDF documents."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pdfplumber
import pymupdf as fitz

logger = logging.getLogger(__name__)

MAX_DOCUMENT_CONTEXT_CHARS = 20_000


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no usable content."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class PDFExtraction:
    dataframe: pd.DataFrame
    document_text: str
    page_count: int
    table_count: int
    ocr_pages: list[int]
    dataframe_source: str


def _clean_cell(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _unique_headers(cells: list[str | None]) -> list[str]:
    headers: list[str] = []
    seen: dict[str, int] = {}
    for index, value in enumerate(cells):
        base = value or f"Column {index + 1}"
        count = seen.get(base.casefold(), 0) + 1
        seen[base.casefold()] = count
        headers.append(base if count == 1 else f"{base}_{count}")
    return headers


def _table_to_dataframe(rows: list[list[Any]]) -> pd.DataFrame | None:
    normalized_rows = [
        [_clean_cell(cell) for cell in row]
        for row in rows
        if any(_clean_cell(cell) is not None for cell in row)
    ]
    if len(normalized_rows) < 2:
        return None

    width = len(normalized_rows[0])
    if width == 0:
        return None

    raw_headers = normalized_rows[0]
    if any(
        any(value is not None for value in row[width:])
        for row in normalized_rows[1:]
    ):
        raise PDFProcessingError(
            "A PDF table contains rows with inconsistent column counts."
        )

    headers = _unique_headers(raw_headers)
    body = []
    for row in normalized_rows[1:]:
        padded_row = (row + [None] * width)[:width]
        if all(
            (value or "").casefold() == (header or "").casefold()
            for value, header in zip(padded_row, raw_headers)
        ):
            continue
        body.append(padded_row)
    dataframe = pd.DataFrame(body, columns=headers).dropna(how="all")
    if dataframe.empty:
        return None

    return dataframe


def extract_pdf(pdf_bytes: bytes) -> PDFExtraction:
    """Extract searchable text and structurally consistent PDF tables."""
    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError("The uploaded file is not a valid PDF.", 400) from exc

    try:
        if document.needs_pass:
            raise PDFProcessingError("Password-protected PDFs are not supported.", 400)
        if document.page_count == 0:
            raise PDFProcessingError("The PDF contains no pages.", 422)

        page_texts: list[str] = []
        for page in document:
            page_texts.append(page.get_text("text").strip())
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError("The PDF could not be read.") from exc
    finally:
        document.close()

    tables_by_headers: dict[tuple[str, ...], list[pd.DataFrame]] = {}
    table_count = 0
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                for rows in page.extract_tables() or []:
                    dataframe = _table_to_dataframe(rows)
                    if dataframe is None:
                        continue
                    table_count += 1
                    key = tuple(str(column) for column in dataframe.columns)
                    tables_by_headers.setdefault(key, []).append(dataframe)
    except PDFProcessingError:
        raise
    except Exception as exc:
        logger.exception("PDF table extraction failed")
        raise PDFProcessingError("Tables could not be extracted from this PDF.") from exc

    if not tables_by_headers:
        raise PDFProcessingError(
            "No usable tabular data was found in this PDF. Upload a PDF with selectable table text."
        )
    if len(tables_by_headers) > 1:
        raise PDFProcessingError(
            "This PDF contains tables with different column layouts. Upload a PDF with one consistent table structure."
        )

    matching_tables = next(iter(tables_by_headers.values()))
    dataframe = pd.concat(matching_tables, ignore_index=True)

    document_text = "\n\n".join(
        f"Page {page_number}\n{text}"
        for page_number, text in enumerate(page_texts, start=1)
        if text
    )
    if len(document_text) > MAX_DOCUMENT_CONTEXT_CHARS:
        document_text = (
            document_text[:MAX_DOCUMENT_CONTEXT_CHARS]
            + "\n[Document text truncated for AI analysis.]"
        )
    document_text = re.sub(r"\n{3,}", "\n\n", document_text).strip()

    return PDFExtraction(
        dataframe=dataframe,
        document_text=document_text,
        page_count=len(page_texts),
        table_count=table_count,
        ocr_pages=[],
        dataframe_source="tables",
    )
