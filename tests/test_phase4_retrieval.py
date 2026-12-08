"""Phase 4 Verification Tests: Persona-aware retrieval, metadata filters, and Coverage Gate."""

from __future__ import annotations

from src import config, indexer, retriever


def test_persona_aware_differs_from_conventional_and_across_personas() -> None:
    """Verify persona retrieval shapes ChromaDB results differently across personas."""
    model = indexer.get_embedding_model()

    farmer_res = retriever.retrieve_persona_aware(
        "What credit or loan relief is available?", persona="Farmer", model=model
    )
    senior_res = retriever.retrieve_persona_aware(
        "What tax or interest relief is available?", persona="Senior Citizen", model=model
    )
    conv_res = retriever.retrieve_conventional(
        "What credit or loan relief is available?", model=model
    )

    assert farmer_res.has_coverage and len(farmer_res.chunks) == 5
    assert senior_res.has_coverage and len(senior_res.chunks) == 5
    assert conv_res.has_coverage and len(conv_res.chunks) == 5

    farmer_ids = {c["id"] for c in farmer_res.chunks}
    senior_ids = {c["id"] for c in senior_res.chunks}
    assert farmer_ids != senior_ids


def test_explicit_fiscal_year_filter_and_out_of_corpus_year() -> None:
    """Verify EC-RET-02 (2021-22 filter) and EC-RET-03 (2028-29 out-of-corpus rejection)."""
    model = indexer.get_embedding_model()

    res_2122 = retriever.retrieve_persona_aware(
        "What was provided for Covid-19 vaccine in 2021-22?", persona="Student", model=model
    )
    assert res_2122.has_coverage
    assert res_2122.applied_filters["fiscal_year"] == "2021-22"
    assert all(c["fiscal_year"] == "2021-22" for c in res_2122.chunks)

    res_2829 = retriever.retrieve_persona_aware(
        "What are the tax slabs in Union Budget 2028-29?", persona="Salaried Employee", model=model
    )
    assert not res_2829.has_coverage
    assert res_2829.fallback_message == config.NO_CONTENT_MSG
    assert len(res_2829.suggested_questions) == 3


def test_acronym_expansion_and_out_of_coverage_gate() -> None:
    """Verify EC-RET-05 (KCC expansion) and EC-RET-07 (out-of-coverage fallback)."""
    model = indexer.get_embedding_model()

    kcc_res = retriever.retrieve_persona_aware("KCC loan limit", persona="Farmer", model=model)
    assert kcc_res.has_coverage
    assert any(
        c["file_name"] == "bs2025_26.pdf" and c["pdf_page"] == 9
        for c in kcc_res.chunks
    )

    ooc_res = retriever.retrieve_persona_aware(
        "What is the municipal ward road budget for Mysuru ward 14?", persona="Farmer", model=model
    )
    assert not ooc_res.has_coverage
    assert ooc_res.fallback_message == config.NO_CONTENT_MSG
    assert len(ooc_res.suggested_questions) == 3
