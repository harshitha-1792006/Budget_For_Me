"""Lightweight Starlette + Uvicorn server for ARTHA-LLM (BudgetForMe).

Serves ``UI/index.html`` at ``GET /`` and exposes stateless JSON endpoints
for persona highlights (``GET /api/persona/{persona}``) and grounded Q&A
(``POST /api/ask``). Caches FastEmbed and ChromaDB once in app lifespan to stay
well under Render's 512 MB RAM limit.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from src.config import NO_CONTENT_MSG, PERSONAS
from src.generator import GeneratorConfigError, generate_answer, generate_comparison
from src.guardrails import check_input_guardrail, verify_generated_answer
from src.indexer import get_collection, get_embedding_model
from src.jargon import extract_jargon_terms
from src.retriever import (
    PERSONA_PROFILES,
    get_top3_impact_highlights,
    retrieve_conventional,
    retrieve_persona_aware,
)

logger = logging.getLogger(__name__)
UI_INDEX_PATH = Path(__file__).resolve().parent / "UI" / "index.html"


def _ensure_resources(app: Starlette) -> tuple[Any, Any]:
    """Return cached (embedding_model, collection), loading once if needed."""
    model = getattr(app.state, "embedding_model", None)
    collection = getattr(app.state, "collection", None)
    if model is None:
        model = get_embedding_model()
        app.state.embedding_model = model
    if collection is None:
        collection = get_collection()
        app.state.collection = collection
    return model, collection


@asynccontextmanager
async def lifespan(app: Starlette):
    """Warm FastEmbed and ChromaDB once on server startup."""
    _ensure_resources(app)
    yield


def _serialize_verified_response(verified: Any) -> dict[str, Any]:
    """Convert a VerifiedResponse dataclass into a JSON-serializable dict."""
    return {
        "status": verified.status,
        "summary": verified.summary,
        "key_points": [
            {
                "point": kp.point,
                "document_name": kp.document_name,
                "page_number": kp.page_number,
                "evidence_quote": kp.evidence_quote,
                "confidence_label": kp.confidence_label,
            }
            for kp in verified.key_points
        ],
        "unanswered_part": verified.unanswered_part,
        "what_this_means_for_you": verified.what_this_means_for_you,
        "fallback_message": verified.fallback_message,
        "suggested_questions": list(verified.suggested_questions),
        "model_used": verified.model_used,
        "latency_ms": verified.latency_ms,
        "stripped_points_count": verified.stripped_points_count,
    }


async def homepage(request: Request) -> HTMLResponse:
    """Serve the Stitch-designed Flat Bento UI page."""
    if not UI_INDEX_PATH.exists():
        return HTMLResponse("<h1>UI/index.html not found</h1>", status_code=404)
    return HTMLResponse(UI_INDEX_PATH.read_text(encoding="utf-8"))


async def health(request: Request) -> JSONResponse:
    """Lightweight health check for Render and local probes."""
    return JSONResponse({"status": "ok"})


async def persona_info(request: Request) -> JSONResponse:
    """Return example questions, Top 3 highlights, and default jargon for a persona."""
    persona = request.path_params.get("persona", "")
    if persona not in PERSONAS:
        return JSONResponse(
            {"error": f"Unknown persona: {persona!r}. Must be one of {PERSONAS}."},
            status_code=400,
        )

    model, _ = _ensure_resources(request.app)
    profile = PERSONA_PROFILES[persona]
    highlights = get_top3_impact_highlights(persona, model=model)
    combined_text = " ".join(h.get("text", "") for h in highlights)
    jargon = [
        {"term": term, "definition": definition}
        for term, definition in extract_jargon_terms(combined_text, persona=persona, max_terms=4)
    ]

    return JSONResponse(
        {
            "persona": persona,
            "example_questions": list(profile["closer_questions"][:4]),
            "top_3_highlights": highlights,
            "jargon_terms": jargon,
        }
    )


async def ask_question(request: Request) -> JSONResponse:
    """Run input guardrails, retrieval, Groq generation, verification, and jargon extraction."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    query = str(payload.get("query", "")).strip()
    persona = str(payload.get("persona", "Farmer")).strip() or "Farmer"
    raw_fy = str(payload.get("fiscal_year", "all")).strip()
    fiscal_year = None if raw_fy.lower() in {"", "all", "none"} else raw_fy
    compare_mode = bool(payload.get("compare_mode", False))

    if persona not in PERSONAS:
        return JSONResponse(
            {"error": f"Unknown persona: {persona!r}. Must be one of {PERSONAS}."},
            status_code=400,
        )
    if not query:
        return JSONResponse({"error": "Please enter a budget question."}, status_code=400)

    decision = check_input_guardrail(query, persona=persona)
    if not decision.allowed:
        jargon = [
            {"term": t, "definition": d}
            for t, d in extract_jargon_terms(query, persona=persona, max_terms=3)
        ]
        return JSONResponse(
            {
                "status": "declined_guardrail",
                "persona": persona,
                "query": query,
                "fiscal_year": raw_fy or "all",
                "guardrail_category": decision.category,
                "guardrail_detail": decision.message,
                "fallback_message": NO_CONTENT_MSG,
                "suggested_questions": list(decision.suggested_questions),
                "jargon_terms": jargon,
                "compare": None,
            }
        )

    model, _ = _ensure_resources(request.app)
    persona_result = retrieve_persona_aware(
        query=query,
        persona=persona,
        fiscal_year=fiscal_year,
        top_k=5,
        model=model,
    )

    if not persona_result.has_matches or not persona_result.chunks:
        jargon = [
            {"term": t, "definition": d}
            for t, d in extract_jargon_terms(query, persona=persona, max_terms=3)
        ]
        return JSONResponse(
            {
                "status": "no_content",
                "persona": persona,
                "query": query,
                "fiscal_year": raw_fy or "all",
                "guardrail_category": "no_content",
                "guardrail_detail": "No matching clauses were found in the loaded Union Budget documents.",
                "fallback_message": NO_CONTENT_MSG,
                "suggested_questions": list(PERSONA_PROFILES[persona]["closer_questions"][:3]),
                "jargon_terms": jargon,
                "compare": None,
            }
        )

    groq_client = getattr(request.app.state, "groq_client", None)
    conventional_result = None
    compare_payload = None

    try:
        if compare_mode:
            conventional_result = retrieve_conventional(
                query=query,
                fiscal_year=fiscal_year,
                top_k=5,
                model=model,
            )
            comparison = generate_comparison(
                query=query,
                persona=persona,
                persona_result=persona_result,
                conventional_result=conventional_result,
                client=groq_client,
            )
            persona_answer = comparison["persona_aware"]
            conventional_verified = verify_generated_answer(
                comparison["conventional"], conventional_result, persona=persona
            )
            compare_payload = {
                "conventional": _serialize_verified_response(conventional_verified),
            }
        else:
            persona_answer = generate_answer(
                query=query,
                persona=persona,
                retrieval_result=persona_result,
                client=groq_client,
            )
    except GeneratorConfigError as exc:
        logger.warning("Groq configuration error: %s", exc)
        return JSONResponse(
            {
                "status": "config_error",
                "persona": persona,
                "query": query,
                "fiscal_year": raw_fy or "all",
                "error": str(exc),
                "fallback_message": NO_CONTENT_MSG,
                "suggested_questions": list(PERSONA_PROFILES[persona]["closer_questions"][:3]),
                "jargon_terms": [],
                "compare": None,
            },
            status_code=503,
        )
    except Exception as exc:
        logger.exception("Unexpected error during answer generation")
        return JSONResponse(
            {
                "status": "error",
                "persona": persona,
                "query": query,
                "error": f"Answer generation failed: {exc}",
                "fallback_message": NO_CONTENT_MSG,
                "suggested_questions": list(PERSONA_PROFILES[persona]["closer_questions"][:3]),
            },
            status_code=502,
        )

    verified = verify_generated_answer(persona_answer, persona_result, persona=persona)
    serialized = _serialize_verified_response(verified)
    if compare_payload is not None:
        compare_payload["persona_aware"] = serialized

    jargon_source = " ".join(
        [
            verified.summary,
            verified.what_this_means_for_you,
            *(kp.point for kp in verified.key_points),
        ]
    )
    jargon_terms = [
        {"term": t, "definition": d}
        for t, d in extract_jargon_terms(jargon_source, persona=persona, max_terms=4)
    ]

    return JSONResponse(
        {
            **serialized,
            "persona": persona,
            "query": query,
            "fiscal_year": raw_fy or "all",
            "jargon_terms": jargon_terms,
            "compare": compare_payload,
        }
    )


routes = [
    Route("/", homepage, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/persona/{persona:str}", persona_info, methods=["GET"]),
    Route("/api/ask", ask_question, methods=["POST"]),
]

app = Starlette(debug=False, routes=routes, lifespan=lifespan)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
