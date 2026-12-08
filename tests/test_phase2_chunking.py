"""Phase 2 Verification Tests: Hybrid page-bounded chunking & table linearization."""

from __future__ import annotations

import json

from src import chunking, config


def test_chunks_jsonl_exit_criteria() -> None:
    """Verify Data/processed/chunks.jsonl satisfies all Phase 2 exit criteria."""
    out_file = config.PROCESSED_DIR / "chunks.jsonl"
    chunks, _ = chunking.run_chunking(output_path=out_file)

    assert len(chunks) > 300
    seen_ids: set[str] = set()

    for ch in chunks:
        # Unique deterministic IDs
        assert ch.id not in seen_ids, f"Duplicate chunk ID: {ch.id}"
        seen_ids.add(ch.id)

        # Zero Contents chunks (EC-ING-06)
        assert ch.part != "Contents"

        # Required metadata populated
        assert ch.file_name in config.CORPUS_METADATA
        assert ch.fiscal_year
        assert isinstance(ch.pdf_page, int) and ch.pdf_page >= 1

        # Token ceiling strictly <= 450 (< 512 FastEmbed BGE limit, EC-CHK-03)
        assert ch.token_estimate <= 450, f"{ch.id} exceeded token ceiling: {ch.token_estimate}"

        # ChromaDB None-free metadata check (EC-EMB-05)
        meta = ch.to_chroma_metadata()
        assert all(v is not None for v in meta.values())


def test_prose_and_table_tracks_both_present() -> None:
    """Verify both Track A (prose) and Track B (header-preserving tables) are generated."""
    out_file = config.PROCESSED_DIR / "chunks.jsonl"
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    prose_rows = [r for r in rows if not r["is_table"]]
    table_rows = [r for r in rows if r["is_table"]]

    assert len(prose_rows) > 250
    assert len(table_rows) >= 60

    # Verify FY 2025-26 tax slab table retains column headers on bs2025_26.pdf PDF p. 50
    p50_tables = [r for r in table_rows if r["file_name"] == "bs2025_26.pdf" and r["pdf_page"] == 50]
    assert len(p50_tables) >= 1
    assert "Table Columns:" in p50_tables[0]["document"]
    assert "4,00,000" in p50_tables[0]["document"]


def test_continuation_table_header_carryover() -> None:
    """Verify EC-CHK-02: multi-page table continuation carries headers onto next page."""
    fake_pages = [
        {
            "file_name": "bs2025_26.pdf",
            "fiscal_year": "2025-26",
            "budget_type": "Union Budget",
            "pdf_page": 40,
            "printed_page": "36",
            "part": "Annexure",
            "section_heading": "Customs Duty",
            "text": "Table continues",
            "has_tables": True,
            "tables": [
                {
                    "headers": ["S. No.", "Commodity", "From", "To"],
                    "rows": [["1.", "Item A", "10", "5"]],
                }
            ],
        },
        {
            "file_name": "bs2025_26.pdf",
            "fiscal_year": "2025-26",
            "budget_type": "Union Budget",
            "pdf_page": 41,
            "printed_page": "37",
            "part": "Annexure",
            "section_heading": "Customs Duty",
            "text": "2. Item B 25 6.4",
            "has_tables": True,
            "tables": [
                {
                    "headers": ["2.", "Item B", "25", "6.4"],
                    "rows": [["3.", "Item C", "15", "5"]],
                }
            ],
        },
    ]
    chunks = chunking.build_chunks_from_pages(fake_pages)
    p41_tables = [c for c in chunks if c.pdf_page == 41 and c.is_table]
    assert len(p41_tables) == 1
    assert "Table Columns: S. No. | Commodity | From | To" in p41_tables[0].document
    assert "Commodity: Item B" in p41_tables[0].document
