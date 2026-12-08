"""Phase 1 Verification Tests: PDF loading, cleaning, page offsets, and edge cases (EC-ING-*)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config, ingest


def test_clean_page_text_normalizes_rupee_and_strips_page_numbers() -> None:
    """Verify EC-ING-02 & EC-ING-03: running page numbers stripped, legacy backticks -> ₹."""
    raw = "27\n156. There will be no tax upto ` 12 lakh and `15 lakh crore.\n"
    cleaned, printed = ingest.clean_page_text(raw)
    assert printed == "27"
    assert not cleaned.startswith("27\n")
    assert "₹ 12 lakh" in cleaned
    assert "₹ 15 lakh crore" in cleaned
    assert "`" not in cleaned


def test_clean_page_text_strips_replacement_and_hyphenation() -> None:
    """Verify EC-ING-04: replacement glyphs removed and line-wrap hyphenation repaired."""
    raw = "4\ninfra-\nstructure and agri-\nculture \ufffd growth"
    cleaned, printed = ingest.clean_page_text(raw)
    assert printed == "4"
    assert "\ufffd" not in cleaned
    assert "infrastructure" in cleaned
    assert "agriculture" in cleaned


def test_zero_byte_pdf_raises_validation_error(tmp_path: Path) -> None:
    """Verify EC-ING-08: corrupt/zero-byte PDF fails loudly with IngestionValidationError."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"")
    with pytest.raises(ingest.IngestionValidationError, match="Zero-byte PDF"):
        ingest.extract_pdf_pages(bad_pdf)


def test_processed_pages_jsonl_integrity() -> None:
    """Verify full corpus ingestion output in Data/processed/pages.jsonl."""
    out_file = config.PROCESSED_DIR / "pages.jsonl"
    if not out_file.is_file():
        ingest.run_ingestion(output_path=out_file)

    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    # 325 total physical PDF pages minus blank separator pages (e.g. 9 blank pages -> 316 non-blank pages)
    assert 310 <= len(rows) <= 325
    assert all(row["char_count"] > 0 or row["has_tables"] for row in rows)
    assert all("\ufffd" not in row["text"] for row in rows)

    # Verify EC-ING-01 & EC-ING-02: bs2025_26.pdf printed page 1 maps to physical pdf_page 5
    fy2526_rows = [r for r in rows if r["file_name"] == "bs2025_26.pdf"]
    pdf_pages_2526 = {r["pdf_page"] for r in fy2526_rows}
    assert 2 not in pdf_pages_2526 and 4 not in pdf_pages_2526
    page5 = next(r for r in fy2526_rows if r["pdf_page"] == 5)
    assert "Budget 2025-2026" in page5["text"]

    # Verify EC-ING-05: Interim Budget 2024-25 tagged correctly
    fy2425_rows = [r for r in rows if r["file_name"] == "bs2024_25(I).pdf"]
    assert all(r["budget_type"] == "Interim Budget" for r in fy2425_rows)

    # Verify EC-ING-06: Contents pages tagged separately
    contents_rows = [r for r in rows if r["part"] == "Contents"]
    assert len(contents_rows) >= 6
