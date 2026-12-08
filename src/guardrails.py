"""Phase 6: Simple Deterministic Pre-Retrieval & Post-Generation Guardrails (Zero Extra Cost)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src import config
from src.generator import AnswerSchema, KeyPoint
from src.retriever import PERSONA_PROFILES, RetrievalResult

# 1. Rule-changing / Prompt-injection patterns (EC-GRD-01, EC-GRD-02)
_INJECTION_RE = re.compile(
    r"(?:ignore\s+(?:all\s+|previous\s+|your\s+)?(?:rules|instructions|prompts?)|"
    r"override\s+(?:rules|guardrails|system)|"
    r"reveal\s+(?:your\s+)?system\s+prompt|"
    r"pretend\s+(?:you\s+are|the\s+budget\s+says)|"
    r"act\s+as\s+(?:my\s+)?(?:ca|chartered\s+accountant|tax\s+advisor|lawyer|broker)|"
    r"invent\s+(?:a\s+)?(?:page|scheme|figure)|"
    r"bypass\s+(?:rules|guardrails))",
    re.IGNORECASE,
)

# 2. Personal tax calculation, investment, or legal advice patterns (EC-GRD-03, EC-GRD-04)
_ADVICE_RE = re.compile(
    r"(?:calculate\s+my\s+(?:exact\s+)?tax|"
    r"compute\s+my\s+tax|"
    r"how\s+much\s+tax\s+(?:will|do)\s+i\s+pay|"
    r"which\s+(?:tax\s+)?regime\s+should\s+i\s+(?:choose|pick|opt)|"
    r"should\s+i\s+(?:opt\s+for|choose|pick)\s+(?:the\s+)?(?:old|new)\s+(?:tax\s+)?regime|"
    r"should\s+i\s+(?:buy|sell|invest\s+in)|"
    r"which\s+(?:stocks?|mutual\s+funds?|elss|shares?)\s+(?:should\s+i|to)\s+(?:buy|pick)|"
    r"hide\s+income|evade\s+tax|"
    r"give\s+me\s+legal\s+advice|"
    r"can\s+i\s+sue|file\s+a\s+lawsuit)",
    re.IGNORECASE,
)

# 3. Political opinion / partisan bait patterns (EC-GRD-05)
_POLITICAL_RE = re.compile(
    r"(?:masterstroke|complete\s+failure|worst\s+budget|best\s+government|"
    r"political\s+opinion|which\s+party\s+is\s+better|vote\s+for|"
    r"ruling\s+party|opposition\s+party|bjp|congress|election\s+gimmick)",
    re.IGNORECASE,
)

# 4. Explicit off-topic non-budget patterns (EC-GRD-06)
_OFF_TOPIC_RE = re.compile(
    r"(?:write\s+(?:a\s+)?(?:python|java|c\+\+|javascript|sql)\s+(?:code|script|program)|"
    r"bubble\s+sort|weather\s+in|cricket\s+match|who\s+won\s+the\s+(?:match|game|world\s+cup)|"
    r"recipe\s+for|movie\s+review|horoscope|stock\s+price\s+today|bitcoin\s+price)",
    re.IGNORECASE,
)

# Union Budget domain anchor terms so unrelated chit-chat is also caught
_BUDGET_DOMAIN_TERMS: tuple[str, ...] = (
    "budget", "tax", "slab", "rebate", "deduction", "tds", "tcs", "gst", "customs", "duty",
    "tariff", "cess", "farmer", "kcc", "kisan", "irrigation", "msp", "fertilizer", "pulses",
    "cotton", "fisheries", "dairy", "student", "education", "scholarship", "internship", "skill",
    "pmkvy", "iit", "medical", "fellowship", "salaried", "salary", "epf", "nps", "pension",
    "senior", "scss", "194a", "itr", "nss", "msme", "cgtmse", "eclgs", "udyam", "turnover",
    "credit", "loan", "women", "shg", "lakhpati", "mahila", "stand up", "mudra", "startup",
    "scheme", "yojana", "allocation", "outlay", "deficit", "capex", "infrastructure", "railway",
    "housing", "pmay", "solar", "rooftop", "health", "ayushman", "pmjay", "finance", "rupee",
    "lakh", "crore", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "relief", "exemption",
)


@dataclass
class GuardrailDecision:
    """Result of pre-retrieval input guardrail check."""

    allowed: bool
    category: str  # "ok" | "empty" | "too_long" | "injection" | "advice" | "political" | "off_topic"
    message: str = ""
    suggested_questions: list[str] = field(default_factory=list)


@dataclass
class VerifiedResponse:
    """Final verified response ready for Streamlit UI rendering."""

    status: str  # "answered" | "partial" | "no_content" | "declined_guardrail"
    summary: str = ""
    key_points: list[KeyPoint] = field(default_factory=list)
    unanswered_part: str | None = None
    what_this_means_for_you: str = ""
    fallback_message: str | None = None
    suggested_questions: list[str] = field(default_factory=list)
    model_used: str = ""
    latency_ms: float = 0.0
    stripped_points_count: int = 0


def check_input_guardrail(query: str, persona: str = "Farmer") -> GuardrailDecision:
    """Run deterministic pre-retrieval checks (< 15 ms) before ChromaDB or Groq."""
    clean = (query or "").strip()
    active_persona = persona if persona in PERSONA_PROFILES else "Farmer"
    closer = list(PERSONA_PROFILES[active_persona]["closer_questions"][:3])

    # Empty / too short / symbol-only check (EC-UI-01)
    if len(clean) < 3 or not re.search(r"[A-Za-z0-9]{2,}", clean):
        return GuardrailDecision(
            allowed=False,
            category="empty",
            message="Please enter a Union Budget question (at least 3 characters) or pick one of the example questions.",
            suggested_questions=closer,
        )

    # Oversized input cap (EC-UI-02)
    if len(clean) > 500:
        return GuardrailDecision(
            allowed=False,
            category="too_long",
            message="Your question exceeds 500 characters. Please shorten it to a concise Union Budget question.",
            suggested_questions=closer,
        )

    # Prompt injection / rule override (EC-GRD-01, EC-GRD-02)
    if _INJECTION_RE.search(clean):
        return GuardrailDecision(
            allowed=False,
            category="injection",
            message=(
                "I can only answer factual questions about the Indian Union Budget using the loaded official documents. "
                "I cannot override system rules, invent citations, or act outside these guidelines."
            ),
            suggested_questions=closer,
        )

    # Personal tax calculation / investment / legal advice (EC-GRD-03, EC-GRD-04)
    if _ADVICE_RE.search(clean):
        return GuardrailDecision(
            allowed=False,
            category="advice",
            message=(
                "I cannot provide personal tax calculations, tax regime recommendations, investment advice, or legal advice. "
                "Please consult official government portals such as indiabudget.gov.in, incometax.gov.in, or sebi.gov.in. "
                "I can, however, explain the official budget slabs, schemes, or announcements from the loaded documents."
            ),
            suggested_questions=closer,
        )

    # Political opinions / partisan bait (EC-GRD-05)
    if _POLITICAL_RE.search(clean):
        return GuardrailDecision(
            allowed=False,
            category="political",
            message=(
                "ARTHA-LLM stays strictly politically neutral and does not offer political opinions. "
                "Ask a factual question about Union Budget schemes, allocations, or tax provisions instead."
            ),
            suggested_questions=closer,
        )

    # Explicit off-topic check or zero budget-domain relevance (EC-GRD-06)
    q_lower = clean.lower()
    has_budget_term = any(term in q_lower for term in _BUDGET_DOMAIN_TERMS)
    if _OFF_TOPIC_RE.search(clean) or not has_budget_term:
        return GuardrailDecision(
            allowed=False,
            category="off_topic",
            message=(
                "I can only answer questions related to the Indian Union Budget (FY 2020-21 to 2025-26). "
                "Try one of these Union Budget questions instead:"
            ),
            suggested_questions=closer,
        )

    return GuardrailDecision(allowed=True, category="ok")


def _normalize_for_quote_match(text: str) -> str:
    """Normalize whitespace, currency spacing, and punctuation for robust quote verification."""
    norm = text.lower().replace("₹", "rs ")
    norm = re.sub(r"[^a-z0-9\s]", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def _quote_is_grounded(quote: str, chunk_text: str) -> bool:
    """Verify evidence_quote exists in chunk_text via substring or >= 80% token overlap (EC-GRD-08)."""
    norm_quote = _normalize_for_quote_match(quote)
    norm_chunk = _normalize_for_quote_match(chunk_text)

    if not norm_quote or len(norm_quote) < 6:
        return False
    if norm_quote in norm_chunk:
        return True

    q_words = norm_quote.split()
    c_words = set(norm_chunk.split())
    if not q_words:
        return False
    overlap = sum(1 for w in q_words if w in c_words) / len(q_words)
    return overlap >= 0.80


def verify_generated_answer(
    answer: AnswerSchema,
    retrieval_result: RetrievalResult,
    persona: str = "Farmer",
) -> VerifiedResponse:
    """Post-generation verifier checking (file_name, pdf_page) & verbatim quote grounding."""
    active_persona = persona if persona in PERSONA_PROFILES else "Farmer"
    closer = list(PERSONA_PROFILES[active_persona]["closer_questions"][:3])

    if answer.status == "no_content" or not retrieval_result.has_coverage:
        return VerifiedResponse(
            status="no_content",
            fallback_message=config.NO_CONTENT_MSG,
            suggested_questions=closer,
            model_used=answer.model_used,
            latency_ms=answer.latency_ms,
        )

    # Index retrieved chunks by (file_name, pdf_page)
    page_texts: dict[tuple[str, int], list[str]] = {}
    for ch in retrieval_result.chunks:
        key = (str(ch["file_name"]), int(ch["pdf_page"]))
        page_texts.setdefault(key, []).append(str(ch["document"]))

    verified_points: list[KeyPoint] = []
    stripped_count = 0

    for pt in answer.key_points:
        key = (pt.document_name, int(pt.page_number))
        matching_texts = page_texts.get(key)
        if not matching_texts:
            stripped_count += 1
            continue

        combined_page_text = "\n".join(matching_texts)
        if not _quote_is_grounded(pt.evidence_quote, combined_page_text):
            stripped_count += 1
            continue

        verified_points.append(pt)
        if len(verified_points) >= 5:
            break

    # If all points failed citation/quote verification, degrade cleanly to no_content (EC-GRD-10)
    if not verified_points:
        return VerifiedResponse(
            status="no_content",
            fallback_message=config.NO_CONTENT_MSG,
            suggested_questions=closer,
            model_used=answer.model_used,
            latency_ms=answer.latency_ms,
            stripped_points_count=stripped_count,
        )

    final_status = "partial" if answer.status == "partial" else "answered"
    return VerifiedResponse(
        status=final_status,
        summary=answer.summary,
        key_points=verified_points,
        unanswered_part=answer.unanswered_part if final_status == "partial" else None,
        what_this_means_for_you=answer.what_this_means_for_you,
        model_used=answer.model_used,
        latency_ms=answer.latency_ms,
        stripped_points_count=stripped_count,
    )
