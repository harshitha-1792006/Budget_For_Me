"""Phase 5 Verification Tests: Groq Free Tier config, schema, failover, and scenarios."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from groq import RateLimitError

from src import config, generator, indexer, retriever


def _make_mock_client(responses: list[str | Exception]) -> SimpleNamespace:
    """Create a lightweight mock Groq client for deterministic offline testing."""
    calls: list[dict] = []

    def _create(**kwargs):
        calls.append(kwargs)
        next_item = responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=next_item))]
        )

    return SimpleNamespace(
        calls=calls,
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )


def test_env_and_config_model_parameters() -> None:
    """Verify .env / config matches openai/gpt-oss-20b, temperature=0.2, max_tokens=500."""
    assert config.PRIMARY_GROQ_MODEL == "openai/gpt-oss-20b"
    assert config.FALLBACK_GROQ_MODEL == "llama-3.1-8b-instant"
    assert config.LLM_TEMPERATURE == 0.2
    assert config.LLM_MAX_TOKENS == 500


def test_missing_groq_key_raises_config_error(monkeypatch) -> None:
    """Verify EC-GEN-08: empty GROQ_API_KEY fails cleanly without leaking secrets."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    dummy_ret = retriever.RetrievalResult(
        query="KCC loan limit",
        persona="Farmer",
        mode="persona_aware",
        has_coverage=True,
        chunks=[
            {
                "file_name": "bs2025_26.pdf",
                "pdf_page": 9,
                "fiscal_year": "2025-26",
                "section_heading": "Enhanced Credit through KCC",
                "document": "The loan limit under the Modified Interest Subvention Scheme will be enhanced from ₹ 3 lakh to 5 lakh.",
            }
        ],
    )
    with pytest.raises(generator.GeneratorConfigError):
        generator.generate_answer("KCC loan limit", "Farmer", dummy_ret)


def test_failover_on_rate_limit_and_fenced_json_parsing() -> None:
    """Verify EC-GEN-01 & EC-GEN-03: 429 on primary model fails over to fallback model."""
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    err_429 = RateLimitError("Rate limit exceeded", response=resp, body=None)

    fenced_payload = """```json
{
  "status": "answered",
  "not_found_message": null,
  "summary": "Budget 2025-26 expands KCC short-term credit limits for farmers.",
  "key_points": [
    {
      "explanation": "In FY 2025-26, the KCC loan limit under the Modified Interest Subvention Scheme increases from ₹ 3 lakh to ₹ 5 lakh.",
      "document_name": "bs2025_26.pdf",
      "page_number": 9,
      "evidence_quote": "The loan limit under the Modified Interest Subvention Scheme will be enhanced from ₹ 3 lakh to 5 lakh",
      "confidence_label": "Supported"
    }
  ],
  "unanswered_part": null,
  "what_this_means_for_you": "As a farmer, you can access higher subsidized short-term credit through KCC.\\nExtra line"
}
```"""
    mock_client = _make_mock_client([err_429, fenced_payload])

    ret = retriever.retrieve_persona_aware("KCC loan limit", persona="Farmer")
    ans = generator.generate_answer("KCC loan limit", "Farmer", ret, client=mock_client)

    assert len(mock_client.calls) == 2
    assert mock_client.calls[0]["model"] == "openai/gpt-oss-20b"
    assert mock_client.calls[0]["temperature"] == 0.2
    assert mock_client.calls[0]["max_tokens"] == 500
    assert mock_client.calls[1]["model"] == "llama-3.1-8b-instant"

    assert ans.status == "answered"
    assert ans.model_used == "llama-3.1-8b-instant"
    assert len(ans.key_points) == 1
    assert ans.key_points[0].document_name == "bs2025_26.pdf"
    assert ans.key_points[0].page_number == 9
    assert "\n" not in ans.what_this_means_for_you


def test_two_end_to_end_scenarios_retrieval_plus_generation() -> None:
    """Test Scenario 1 (Salaried tax slabs) & Scenario 2 (Out-of-coverage Not Found)."""
    model = indexer.get_embedding_model()

    # Scenario 1: Salaried Employee in 2025-26
    ret1 = retriever.retrieve_persona_aware(
        "What are the new income tax slabs and rebate in 2025-26?",
        persona="Salaried Employee",
        model=model,
    )
    assert ret1.has_coverage

    mock_salaried_json = json.dumps(
        {
            "status": "answered",
            "not_found_message": None,
            "summary": "Budget 2025-26 revises new regime slabs and raises the zero-tax rebate limit to ₹ 12 lakh.",
            "key_points": [
                {
                    "explanation": "In FY 2025-26, resident individuals under the new regime pay no tax up to ₹ 12 lakh (₹ 12.75 lakh for salaried with ₹ 75,000 standard deduction).",
                    "document_name": "bs2025_26.pdf",
                    "page_number": 32,
                    "evidence_quote": "To tax payers upto ₹ 12 lakh of normal income",
                    "confidence_label": "Supported",
                },
                {
                    "explanation": "New tax regime slabs range from Nil up to ₹ 4 lakh to 30% above ₹ 24 lakh.",
                    "document_name": "bs2025_26.pdf",
                    "page_number": 50,
                    "evidence_quote": "Upto ₹ 4,00,000 | Rate of tax: Nil",
                    "confidence_label": "Supported",
                },
            ],
            "unanswered_part": None,
            "what_this_means_for_you": "Salaried employees earning up to ₹ 12.75 lakh pay zero income tax under the revised 2025-26 new regime.",
        }
    )
    mock_client = _make_mock_client([mock_salaried_json])
    ans1 = generator.generate_answer(
        "What are the new income tax slabs and rebate in 2025-26?",
        "Salaried Employee",
        ret1,
        client=mock_client,
    )
    assert ans1.status == "answered"
    assert ans1.model_used == "openai/gpt-oss-20b"
    assert len(ans1.key_points) == 2

    # Scenario 2: Out-of-coverage query returns "Not found in the budget documents"
    ret2 = retriever.retrieve_persona_aware(
        "What is the municipal ward road budget for Mysuru ward 14?",
        persona="Farmer",
        model=model,
    )
    ans2 = generator.generate_answer(
        "What is the municipal ward road budget for Mysuru ward 14?",
        "Farmer",
        ret2,
        client=mock_client,
    )
    assert ans2.status == "no_content"
    assert ans2.not_found_message == "Not found in the budget documents"
    assert ans2.key_points == []
