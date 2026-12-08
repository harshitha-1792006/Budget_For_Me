"""Phase 1: Offline PyMuPDF PDF extraction, normalization, and table capture."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF

from src import config


class IngestionValidationError(Exception):
    """Raised when an input PDF fails integrity or readability validation (EC-ING-08)."""


# Matches legacy font-mapped rupee backtick glyphs before digits or amount words (EC-ING-03)
_RUPEE_BACKTICK_RE = re.compile(
    r"`\s*(?=\d|(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|lakh|crore)\b)",
    re.IGNORECASE,
)

# Matches standalone printed page numbers / roman numerals at top or bottom of page
_STANDALONE_PAGE_NUM_RE = re.compile(r"^(?:\d{1,3}|\([ivx]+\)|[ivx]+)$", re.IGNORECASE)

# Matches line-wrap hyphenation (word- \n continuation)
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")

# Matches standalone section/part headers at the top of a page (not mid-sentence references)
_PART_B_HEADER_RE = re.compile(r"^\s*PART\s*[-–—]?\s*B\b", re.IGNORECASE | re.MULTILINE)
_ANNEXURE_HEADER_RE = re.compile(
    r"^\s*(?:ANNEX(?:URE)?\s*[-–—]?\s*(?:[IVX]+|\d+|[A-E])|ANNEXURES?\s+TO\s+PART\b|Annex\s+to\s+Part)",
    re.IGNORECASE | re.MULTILINE,
)
_CONTENTS_RE = re.compile(r"^\s*CONTENTS\b|^\s*\(ii\)\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class PageRecord:
    """Cleaned, page-exact record extracted from an official Union Budget PDF."""

    id: str
    file_name: str
    fiscal_year: str
    budget_type: str
    pdf_page: int
    printed_page: str
    part: str
    section_heading: str
    text: str
    tables: list[dict[str, Any]]
    has_tables: bool
    char_count: int


def validate_pdf_file(pdf_path: Path) -> None:
    """Validate that a PDF file is non-empty and starts with the %PDF header (EC-ING-08)."""
    if not pdf_path.is_file():
        raise IngestionValidationError(f"PDF file not found: {pdf_path}")
    size = pdf_path.stat().st_size
    if size == 0:
        raise IngestionValidationError(f"Zero-byte PDF file detected: {pdf_path.name}")
    with pdf_path.open("rb") as fh:
        header = fh.read(5)
    if not header.startswith(b"%PDF-"):
        raise IngestionValidationError(f"Invalid PDF header in {pdf_path.name}: {header!r}")


def clean_page_text(raw_text: str) -> tuple[str, str]:
    """Normalize text, strip running page numbers, fix legacy rupee backticks & hyphenation.

    Returns:
        (cleaned_text, detected_printed_page)
    """
    if not raw_text:
        return "", ""

    # Strip replacement characters & control chars except \n and \t (EC-ING-04)
    text = raw_text.replace("\ufffd", "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Fix broken line-wrap hyphenations before line-by-line cleanup
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)

    lines = [line.strip() for line in text.split("\n")]
    # Drop leading/trailing empty lines
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()

    printed_page = ""
    # Check first and last non-empty lines for standalone printed page numbers (EC-ING-02)
    if lines and _STANDALONE_PAGE_NUM_RE.match(lines[0]):
        printed_page = lines.pop(0).strip("()")
    elif lines and _STANDALONE_PAGE_NUM_RE.match(lines[-1]):
        printed_page = lines.pop(-1).strip("()")

    cleaned_lines: list[str] = []
    for line in lines:
        if not line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        # Normalize legacy rupee backticks to ₹ (EC-ING-03)
        normalized = _RUPEE_BACKTICK_RE.sub("₹ ", line)
        # Collapse excessive internal spaces
        normalized = re.sub(r"[ \t]{2,}", " ", normalized).strip()
        if normalized:
            cleaned_lines.append(normalized)

    final_text = "\n".join(cleaned_lines).strip()
    return final_text, printed_page


def _serialize_table(raw_rows: list[list[str | None]]) -> dict[str, Any] | None:
    """Clean a PyMuPDF extracted table into headers + data rows."""
    cleaned_rows: list[list[str]] = []
    for row in raw_rows:
        cells = []
        for cell in row:
            val = (cell or "").replace("\ufffd", "").replace("\r\n", " ").replace("\n", " ")
            val = _RUPEE_BACKTICK_RE.sub("₹ ", val)
            val = re.sub(r"\s{2,}", " ", val).strip()
            cells.append(val)
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return None

    headers = cleaned_rows[0]
    rows = cleaned_rows[1:]
    return {"headers": headers, "rows": rows}


def _extract_tables_from_page(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Extract structured tables from a PyMuPDF page safely."""
    extracted: list[dict[str, Any]] = []
    try:
        finder = page.find_tables()
        for tbl in finder.tables:
            parsed = _serialize_table(tbl.extract())
            if parsed is not None:
                extracted.append(parsed)
    except Exception:
        # Fallback gracefully if table geometry on a decorative page cannot be parsed
        return []
    return extracted


def _detect_section_heading(text: str, current_heading: str) -> str:
    """Heuristically identify a genuine section heading on a page without grabbing wrapped prose."""
    for line in text.split("\n")[:12]:
        stripped = line.strip()
        if (
            4 <= len(stripped) <= 75
            and stripped[0].isupper()
            and not stripped.endswith((".", ",", ";", ":"))
            and "," not in stripped
            and not stripped.startswith("(")
            and stripped.upper() not in {"PART-A", "PART A", "PART - A", "PART-B", "PART B", "PART - B", "ANNEXURES"}
            and not _STANDALONE_PAGE_NUM_RE.match(stripped)
        ):
            words = stripped.split()
            if len(words) > 10:
                continue
            if stripped.lower() in {
                "government of india",
                "minister of finance",
                "hon’ble speaker,",
                "hon'ble speaker,",
                "contents",
                "speech",
                "nirmala sitharaman",
                "budget 2020-2021",
                "budget 2021-2022",
                "budget 2022-2023",
                "budget 2023-2024",
                "interim budget 2024-2025",
                "budget 2025-2026",
            }:
                continue
            return stripped
    return current_heading


def _update_part(text: str, pdf_page: int, current_part: str) -> str:
    """Track document division (Contents, Part A, Part B, Annexure) across pages."""
    is_speech_start = "Hon’ble Speaker" in text or "Hon'ble Speaker" in text
    if is_speech_start:
        return "Part A"
    if pdf_page <= 3 and (_CONTENTS_RE.search(text) or "Page No." in text):
        return "Contents"
    if pdf_page <= 3 and current_part == "Contents":
        return "Contents"
    top_block = "\n".join(text.split("\n")[:6])
    if _ANNEXURE_HEADER_RE.search(top_block):
        return "Annexure"
    if _PART_B_HEADER_RE.search(top_block) and current_part in {"Part A", "Contents"}:
        return "Part B"
    return current_part if current_part != "Contents" else "Part A"


def extract_pdf_pages(pdf_path: Path) -> list[PageRecord]:
    """Load, validate, and clean all non-blank pages from a single Union Budget PDF."""
    validate_pdf_file(pdf_path)

    meta = config.CORPUS_METADATA.get(
        pdf_path.name,
        {"fiscal_year": "Unknown", "budget_type": "Union Budget"},
    )
    fiscal_year = meta["fiscal_year"]
    budget_type = meta["budget_type"]
    file_stem = pdf_path.stem

    records: list[PageRecord] = []
    current_part = "Part A"
    current_heading = "Introduction"
    total_extracted_chars = 0

    with pymupdf.open(pdf_path) as doc:
        if doc.page_count == 0:
            raise IngestionValidationError(f"PDF has 0 pages: {pdf_path.name}")

        for page in doc:
            # 1-indexed physical PDF page number MUST be computed before filtering blank pages (EC-ING-01)
            pdf_page = page.number + 1
            raw_text = page.get_text("text") or ""
            cleaned_text, printed_page = clean_page_text(raw_text)
            tables = _extract_tables_from_page(page)

            # Skip blank / empty separator pages (EC-ING-01)
            if not cleaned_text and not tables:
                continue

            total_extracted_chars += len(cleaned_text)
            current_part = _update_part(cleaned_text, pdf_page, current_part)
            if current_part != "Contents":
                current_heading = _detect_section_heading(cleaned_text, current_heading)

            records.append(
                PageRecord(
                    id=f"{file_stem}_p{pdf_page:03d}",
                    file_name=pdf_path.name,
                    fiscal_year=fiscal_year,
                    budget_type=budget_type,
                    pdf_page=pdf_page,
                    printed_page=printed_page,
                    part=current_part,
                    section_heading=current_heading if current_part != "Contents" else "Contents",
                    text=cleaned_text,
                    tables=tables,
                    has_tables=len(tables) > 0,
                    char_count=len(cleaned_text),
                )
            )

    if total_extracted_chars == 0:
        raise IngestionValidationError(f"No readable text extracted from {pdf_path.name}")

    return records


def run_ingestion(
    pdf_paths: list[Path] | None = None,
    output_path: Path | None = None,
) -> tuple[list[PageRecord], Path]:
    """Run Phase 1 ingestion across all budget PDFs and persist to Data/processed/pages.jsonl."""
    targets = pdf_paths if pdf_paths is not None else config.discover_budget_pdfs()
    if not targets:
        raise IngestionValidationError("No Union Budget PDFs found to ingest.")

    out_file = output_path if output_path is not None else (config.PROCESSED_DIR / "pages.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    all_records: list[PageRecord] = []
    for pdf_path in targets:
        all_records.extend(extract_pdf_pages(pdf_path))

    with out_file.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    return all_records, out_file


if __name__ == "__main__":
    records, saved_path = run_ingestion()
    print(f"Saved {len(records)} cleaned page rows to {saved_path}")
