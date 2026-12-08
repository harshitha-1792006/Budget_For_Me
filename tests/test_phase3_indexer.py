"""Phase 3 Verification Tests: FastEmbed BGE-small ONNX & local ChromaDB index."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import config, indexer


def test_missing_chroma_raises_index_not_ready(tmp_path: Path) -> None:
    """Verify EC-EMB-02: missing/empty ChromaDB raises IndexNotReadyError cleanly."""
    with pytest.raises(indexer.IndexNotReadyError):
        indexer.get_collection(chroma_dir=tmp_path / "empty_chroma")


def test_chromadb_count_dimensions_and_metadata() -> None:
    """Verify Phase 3 exit criteria: persisted count == 534 and 384-d embeddings."""
    chunks_file = config.PROCESSED_DIR / "chunks.jsonl"
    expected_count = sum(1 for line in chunks_file.read_text(encoding="utf-8").splitlines() if line.strip())

    collection = indexer.get_collection()
    assert collection.count() == expected_count == 534

    sample = collection.peek(limit=3)
    assert len(sample["embeddings"]) == 3
    assert len(sample["embeddings"][0]) == config.EMBEDDING_DIM == 384


def test_search_salaried_income_tax_and_metadata_filter() -> None:
    """Verify search returns top-5 relevant hits and supports fiscal_year filtering."""
    model = indexer.get_embedding_model()

    hits = indexer.search_index("income tax relief for salaried employees", top_k=5, model=model)
    assert len(hits) == 5
    for h in hits:
        assert h["file_name"] in config.CORPUS_METADATA
        assert isinstance(h["pdf_page"], int) and h["pdf_page"] >= 1
        assert h["similarity_score"] > 0.3
        assert h["document"].strip()

    # Metadata filter check for 2025-26
    fy_hits = indexer.search_index(
        "income tax relief for salaried employees",
        top_k=3,
        where={"fiscal_year": "2025-26"},
        model=model,
    )
    assert len(fy_hits) == 3
    assert all(h["fiscal_year"] == "2025-26" for h in fy_hits)
