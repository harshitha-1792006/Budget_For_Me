"""Phase 4: Zero-LLM, Metadata-Filtered Persona-Aware & Conventional Retrieval."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding

from src import config, indexer

MIN_COVERAGE_SCORE: float = 0.56
BORDERLINE_SCORE: float = 0.63

_STOPWORDS: frozenset[str] = frozenset(
    {
        "what", "is", "there", "for", "me", "about", "the", "a", "an", "in", "on", "of",
        "to", "and", "or", "are", "was", "were", "with", "how", "much", "under", "does",
        "do", "can", "i", "am", "my", "this", "that", "from", "by", "as", "at", "it",
        "budget", "union", "india", "indian", "tell", "give", "show", "explain", "new",
    }
)

PERSONA_PROFILES: dict[str, dict[str, Any]] = {
    "Farmer": {
        "keywords": (
            "agriculture credit Kisan Credit Card KCC PM-KISAN MSP irrigation "
            "micro-irrigation PM-KUSUM crop insurance Fasal Bima pulses cotton seeds fisheries dairy PACS"
        ),
        "closer_questions": [
            "What is the enhanced Kisan Credit Card (KCC) loan limit in Budget 2025-26?",
            "What irrigation and river-linking projects were announced for farmers?",
            "What support is announced for pulses, cotton, and high-yielding seeds?",
        ],
        "impact_queries": [
            "Kisan Credit Card KCC loan limit 5 lakh 2025-26",
            "Prime Minister Dhan-Dhaanya Krishi Yojana 100 districts",
            "Mission for Aatmanirbharta in Pulses and Cotton Productivity",
        ],
    },
    "Student": {
        "keywords": (
            "education NEP schools IIT medical seats Digital University internship "
            "apprenticeship stipend NATS NAPS Skill India PMKVY Atal Tinkering Labs AI education fellowship"
        ),
        "closer_questions": [
            "How many new medical seats and IIT capacity expansions are announced?",
            "What are the skilling and internship initiatives under Skill India and PMKVY?",
            "What digital education or AI Centre of Excellence initiatives are in the budget?",
        ],
        "impact_queries": [
            "Atal Tinkering Labs 50000 and Centre of Excellence AI for education",
            "IIT capacity expansion and medical education 10000 seats",
            "PM Research Fellowship and National Centres of Excellence for Skilling",
        ],
    },
    "Salaried Employee": {
        "keywords": (
            "personal income tax slabs new tax regime rebate 12 lakh 7 lakh "
            "standard deduction 75000 TDS TCS EPF NPS affordable housing"
        ),
        "closer_questions": [
            "What are the new income tax slabs and 12 lakh rebate in Budget 2025-26?",
            "What standard deduction is available for salaried taxpayers in the new tax regime?",
            "What changes were made to TDS on rent and leave encashment?",
        ],
        "impact_queries": [
            "no income tax payable upto 12 lakh 12.75 lakh standard deduction 75000",
            "new tax regime revised tax rate structure 0-4 lakh 24 lakh",
            "TDS on rent 6 lakh and SWAMIH Fund 2 middle class housing",
        ],
    },
    "Senior Citizen": {
        "keywords": (
            "senior citizen pension 75 years ITR exemption Senior Citizen Savings Scheme SCSS "
            "Monthly Income Account 194A interest TDS 1 lakh National Savings Scheme NSS healthcare"
        ),
        "closer_questions": [
            "What is the increased TDS threshold on interest for senior citizens?",
            "What is the maximum deposit limit for the Senior Citizen Savings Scheme (SCSS)?",
            "Which senior citizens are exempt from filing income tax returns?",
        ],
        "impact_queries": [
            "limit for tax deduction on interest for senior citizens 50000 to 1 lakh 194A",
            "Senior Citizen Savings Scheme 30 lakh and Monthly Income Account 9 lakh",
            "senior citizens 75 years pension interest income exemption from filing ITR",
        ],
    },
    "MSME Owner": {
        "keywords": (
            "MSME micro small medium enterprises classification investment turnover credit guarantee "
            "CGTMSE ECLGS RAMP credit cards Udyam presumptive taxation tax audit 43B timely payment"
        ),
        "closer_questions": [
            "How have MSME investment and turnover classification limits changed in Budget 2025-26?",
            "What credit guarantee enhancements and credit cards are available for MSMEs?",
            "What tax audit and presumptive taxation limits apply to MSMEs?",
        ],
        "impact_queries": [
            "MSME classification investment and turnover limits 2.5 and 2 times",
            "credit guarantee cover micro small enterprises 10 crore and credit cards 5 lakh",
            "presumptive taxation 3 crore and timely payments to MSMEs 43B",
        ],
    },
    "Women Entrepreneur": {
        "keywords": (
            "women entrepreneur Stand Up India first-time entrepreneurs 2 crore term loan "
            "Self Help Groups SHGs Lakhpati Didi Mudra Yojana Mahila Samman Savings Certificate Nari Shakti"
        ),
        "closer_questions": [
            "What is the new term loan scheme for 5 lakh women first-time entrepreneurs?",
            "What target was announced for Lakhpati Didi and women Self Help Groups?",
            "What are the features of the Mahila Samman Savings Certificate scheme?",
        ],
        "impact_queries": [
            "5 lakh women SC ST first-time entrepreneurs term loans 2 crore",
            "Lakhpati Didi 3 crore SHGs women rural socio-economic",
            "Mahila Samman Savings Certificate 2 lakh 7.5 per cent",
        ],
    },
}

ACRONYM_EXPANSIONS: dict[str, str] = {
    "kcc": "Kisan Credit Card",
    "scss": "Senior Citizen Savings Scheme",
    "cgtmse": "Credit Guarantee Trust for Micro and Small Enterprises",
    "eclgs": "Emergency Credit Line Guarantee Scheme",
    "aidc": "Agriculture Infrastructure and Development Cess",
    "pmfby": "PM Fasal Bima Yojana crop insurance",
    "pm-kusum": "solar pumps PM-KUSUM",
    "shg": "Self Help Groups",
    "shgs": "Self Help Groups",
    "tds": "Tax Deduction at Source",
    "tcs": "Tax Collection at Source",
    "nps": "National Pension System",
    "nss": "National Savings Scheme",
    "epf": "Employees Provident Fund",
    "itr": "Income Tax Return",
    "shree anna": "Millets Shree Anna",
    "muft bijli": "rooftop solarization free electricity",
    "lakhpati didi": "Lakhpati Didi SHG women",
}

_TABULAR_FACT_TERMS: tuple[str, ...] = (
    "slab", "slabs", "rate", "rates", "customs", "duty", "tariff", "allocation",
    "outlay", "budget estimate", "revised estimate", "be ", "re ", "threshold",
    "tds", "tcs", "percentage", "percent", "%", "lakh", "crore",
)

_FY_RANGE_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2,4})\b")
_SINGLE_YEAR_RE = re.compile(r"\b(20\d{2})\b")

_VALID_FY_BY_START: dict[int, str] = {
    2020: "2020-21",
    2021: "2021-22",
    2022: "2022-23",
    2023: "2023-24",
    2024: "2024-25",
    2025: "2025-26",
}


@dataclass
class RetrievalResult:
    """Structured output of Phase 4 zero-LLM retrieval."""

    query: str
    persona: str
    mode: str  # "persona_aware" | "conventional"
    has_coverage: bool
    chunks: list[dict[str, Any]] = field(default_factory=list)
    max_score: float = 0.0
    applied_filters: dict[str, Any] = field(default_factory=dict)
    fallback_message: str | None = None
    suggested_questions: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def parse_fiscal_year_filter(query: str, explicit_fy: str | None = None) -> tuple[str | None, bool]:
    """Parse fiscal year from explicit UI selection or query text.

    Returns:
        (fiscal_year_filter, is_out_of_corpus_year)
    """
    if explicit_fy and explicit_fy != "All Loaded Budgets":
        return explicit_fy, False

    q_lower = query.lower()
    if "interim budget" in q_lower:
        return "2024-25", False

    m_range = _FY_RANGE_RE.search(query)
    if m_range:
        start_yr = int(m_range.group(1))
        if start_yr in _VALID_FY_BY_START:
            return _VALID_FY_BY_START[start_yr], False
        return None, True  # Out-of-corpus FY like 2017-18 or 2028-29 (EC-RET-03)

    m_single = _SINGLE_YEAR_RE.search(query)
    if m_single:
        yr = int(m_single.group(1))
        if yr in _VALID_FY_BY_START:
            return _VALID_FY_BY_START[yr], False
        if yr == 2026:
            return "2025-26", False
        if yr < 2020 or yr > 2026:
            return None, True

    return None, False


def expand_acronyms(query: str) -> str:
    """Expand known Indian Union Budget acronyms & vernacular terms locally (EC-RET-05)."""
    q_lower = query.lower()
    additions: list[str] = []
    for abbr, expansion in ACRONYM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(abbr)}\b", q_lower):
            additions.append(expansion)
    if not additions:
        return query
    return f"{query} ({' '.join(additions)})"


def detect_fact_preference(query: str) -> bool:
    """Detect whether the query asks for tabular/numeric budget facts (slabs, rates, outlays)."""
    q_lower = query.lower()
    return any(term in q_lower for term in _TABULAR_FACT_TERMS)


def _content_tokens(text: str) -> set[str]:
    """Extract informative lowercase alphanumeric tokens for lightweight lexical overlap."""
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _query_chroma(
    collection: Any,
    embedder: TextEmbedding,
    text: str,
    n_results: int,
    where: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Execute a single ChromaDB vector query and return normalized candidate dicts."""
    q_vec = next(embedder.query_embed([text])).tolist()
    kwargs: dict[str, Any] = {
        "query_embeddings": [q_vec],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    res = collection.query(**kwargs)
    candidates: list[dict[str, Any]] = []
    for cid, doc, meta, dist in zip(
        res.get("ids", [[]])[0],
        res.get("documents", [[]])[0],
        res.get("metadatas", [[]])[0],
        res.get("distances", [[]])[0],
    ):
        candidates.append(
            {
                "id": cid,
                "file_name": meta.get("file_name", ""),
                "fiscal_year": meta.get("fiscal_year", ""),
                "budget_type": meta.get("budget_type", ""),
                "pdf_page": int(meta.get("pdf_page", 0)),
                "printed_page": meta.get("printed_page", ""),
                "part": meta.get("part", ""),
                "section_heading": meta.get("section_heading", ""),
                "is_table": bool(meta.get("is_table", False)),
                "raw_score": round(1.0 - float(dist), 4),
                "document": doc,
            }
        )
    return candidates


def _score_and_diversify(
    candidates: list[dict[str, Any]],
    raw_query: str,
    prefer_tables: bool,
    has_explicit_fy: bool,
    top_k: int,
) -> list[dict[str, Any]]:
    """Deduplicate, apply metadata/lexical boosts, and enforce max 2 chunks/page (EC-RET-08)."""
    q_tokens = _content_tokens(expand_acronyms(raw_query))
    by_id: dict[str, dict[str, Any]] = {}

    for item in candidates:
        cid = item["id"]
        if cid in by_id and item["raw_score"] <= by_id[cid]["raw_score"]:
            continue

        score = item["raw_score"]
        # Recency boost when user did not specify a fiscal year (EC-RET-01)
        if not has_explicit_fy and item["fiscal_year"] == "2025-26":
            score += 0.03
        # Tabular/fact metadata boost (Phase 4 fact filtering)
        if prefer_tables and (item["is_table"] or item["part"] in {"Part B", "Annexure"}):
            score += 0.04
        # Lightweight lexical overlap bonus
        if q_tokens:
            doc_tokens = _content_tokens(item["document"] + " " + item["section_heading"])
            overlap_ratio = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            score += min(0.06, overlap_ratio * 0.08)

        enriched = dict(item)
        enriched["similarity_score"] = round(min(1.0, score), 4)
        by_id[cid] = enriched

    ranked = sorted(by_id.values(), key=lambda x: x["similarity_score"], reverse=True)

    # Per-page diversity cap: max 2 chunks per (file_name, pdf_page)
    selected: list[dict[str, Any]] = []
    page_counts: dict[tuple[str, int], int] = {}
    for item in ranked:
        key = (item["file_name"], item["pdf_page"])
        if page_counts.get(key, 0) >= 2:
            continue
        selected.append(item)
        page_counts[key] = page_counts.get(key, 0) + 1
        if len(selected) >= top_k:
            break

    return selected


def _passes_coverage_gate(raw_candidates: list[dict[str, Any]], raw_query: str) -> bool:
    """Evaluate Coverage Gate strictly on raw_candidates so persona keywords cannot mask an uncovered query."""
    if not raw_candidates:
        return False
    best_raw = max(item["raw_score"] for item in raw_candidates)
    if best_raw < MIN_COVERAGE_SCORE:
        return False

    q_tokens = _content_tokens(expand_acronyms(raw_query))
    if best_raw < 0.72 and q_tokens:
        combined_text = " ".join(
            item["document"] + " " + item["section_heading"] for item in raw_candidates[:3]
        )
        doc_tokens = _content_tokens(combined_text)
        # Require at least one meaningful content word overlap if not a very strong semantic match
        if len(q_tokens & doc_tokens) == 0:
            return False
        # For specific proper-noun/entity queries with very low overlap ratio (< 0.25) and moderate score
        if best_raw < 0.68 and (len(q_tokens & doc_tokens) / len(q_tokens)) < 0.34:
            return False

    return True


def _no_coverage_result(
    query: str,
    persona: str,
    mode: str,
    applied_filters: dict[str, Any],
    start_ts: float,
    max_score: float = 0.0,
) -> RetrievalResult:
    """Build deterministic out-of-coverage result with exact required fallback copy."""
    profile = PERSONA_PROFILES.get(persona, PERSONA_PROFILES["Farmer"])
    return RetrievalResult(
        query=query,
        persona=persona,
        mode=mode,
        has_coverage=False,
        chunks=[],
        max_score=round(max_score, 4),
        applied_filters=applied_filters,
        fallback_message=config.NO_CONTENT_MSG,
        suggested_questions=list(profile["closer_questions"][:3]),
        latency_ms=round((time.perf_counter() - start_ts) * 1000, 2),
    )


def retrieve_persona_aware(
    query: str,
    persona: str,
    fiscal_year: str | None = None,
    top_k: int = 5,
    chroma_dir: Path | None = None,
    model: TextEmbedding | None = None,
) -> RetrievalResult:
    """Execute Persona-Aware Retrieval with metadata filters, hybrid blending, and Coverage Gate."""
    start_ts = time.perf_counter()
    clean_query = query.strip()
    active_persona = persona if persona in PERSONA_PROFILES else "Farmer"

    fy_filter, out_of_corpus = parse_fiscal_year_filter(clean_query, fiscal_year)
    applied_filters: dict[str, Any] = {"fiscal_year": fy_filter or "All"}

    if out_of_corpus:
        return _no_coverage_result(clean_query, active_persona, "persona_aware", applied_filters, start_ts)

    embedder = model if model is not None else indexer.get_embedding_model()
    collection = indexer.get_collection(chroma_dir=chroma_dir)

    where_clause = {"fiscal_year": fy_filter} if fy_filter else None
    prefer_tables = detect_fact_preference(clean_query)
    if prefer_tables:
        applied_filters["fact_preference"] = "tables_and_tax_parts"

    expanded_query = expand_acronyms(clean_query)
    persona_keywords = PERSONA_PROFILES[active_persona]["keywords"]
    persona_query = f"{expanded_query} | Context for {active_persona}: {persona_keywords}"

    # Hybrid candidate blending (EC-RET-04)
    cands_persona = _query_chroma(collection, embedder, persona_query, n_results=8, where=where_clause)
    cands_raw = _query_chroma(collection, embedder, expanded_query, n_results=4, where=where_clause)

    selected = _score_and_diversify(
        cands_persona + cands_raw,
        raw_query=clean_query,
        prefer_tables=prefer_tables,
        has_explicit_fy=fy_filter is not None,
        top_k=top_k,
    )

    best_raw = max((c["raw_score"] for c in cands_raw), default=0.0)
    if not _passes_coverage_gate(cands_raw, clean_query):
        return _no_coverage_result(
            clean_query, active_persona, "persona_aware", applied_filters, start_ts, max_score=best_raw
        )

    return RetrievalResult(
        query=clean_query,
        persona=active_persona,
        mode="persona_aware",
        has_coverage=True,
        chunks=selected,
        max_score=selected[0]["similarity_score"],
        applied_filters=applied_filters,
        latency_ms=round((time.perf_counter() - start_ts) * 1000, 2),
    )


def retrieve_conventional(
    query: str,
    fiscal_year: str | None = None,
    top_k: int = 5,
    chroma_dir: Path | None = None,
    model: TextEmbedding | None = None,
) -> RetrievalResult:
    """Execute Conventional RAG baseline (unmodified user query, no persona expansion)."""
    start_ts = time.perf_counter()
    clean_query = query.strip()

    fy_filter, out_of_corpus = parse_fiscal_year_filter(clean_query, fiscal_year)
    applied_filters: dict[str, Any] = {"fiscal_year": fy_filter or "All"}
    if out_of_corpus:
        return _no_coverage_result(clean_query, "General", "conventional", applied_filters, start_ts)

    embedder = model if model is not None else indexer.get_embedding_model()
    collection = indexer.get_collection(chroma_dir=chroma_dir)
    where_clause = {"fiscal_year": fy_filter} if fy_filter else None

    cands = _query_chroma(collection, embedder, clean_query, n_results=top_k, where=where_clause)
    for item in cands:
        item["similarity_score"] = item["raw_score"]

    best_raw = max((c["raw_score"] for c in cands), default=0.0)
    if not _passes_coverage_gate(cands, clean_query):
        return _no_coverage_result(
            clean_query, "General", "conventional", applied_filters, start_ts, max_score=best_raw
        )

    return RetrievalResult(
        query=clean_query,
        persona="General",
        mode="conventional",
        has_coverage=True,
        chunks=cands,
        max_score=cands[0]["similarity_score"],
        applied_filters=applied_filters,
        latency_ms=round((time.perf_counter() - start_ts) * 1000, 2),
    )


def get_top3_impact_highlights(
    persona: str,
    chroma_dir: Path | None = None,
    model: TextEmbedding | None = None,
) -> list[dict[str, Any]]:
    """Retrieve 3 verified high-impact highlights for the UI 'Top 3 for you' card."""
    active_persona = persona if persona in PERSONA_PROFILES else "Farmer"
    embedder = model if model is not None else indexer.get_embedding_model()
    collection = indexer.get_collection(chroma_dir=chroma_dir)

    highlights: list[dict[str, Any]] = []
    seen_pages: set[tuple[str, int]] = set()

    for seed_q in PERSONA_PROFILES[active_persona]["impact_queries"]:
        hits = _query_chroma(collection, embedder, seed_q, n_results=3, where=None)
        chosen = next(
            (h for h in hits if (h["file_name"], h["pdf_page"]) not in seen_pages),
            hits[0] if hits else None,
        )
        if chosen:
            seen_pages.add((chosen["file_name"], chosen["pdf_page"]))
            highlights.append(chosen)

    return highlights[:3]
