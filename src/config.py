"""Centralized configuration, paths, free-tier model constants, and corpus discovery."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Enforce 512 MB RAM thread bounds before ONNX / tokenizers initialize (EC-DEP-01)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ENV_FILE: Path = PROJECT_ROOT / ".env"

# Load secrets from .env if present (never committed)
load_dotenv(dotenv_path=ENV_FILE, override=False)


def _resolve_case_insensitive_dir(root: Path, candidates: tuple[str, ...]) -> Path:
    """Resolve directory safely across Windows NTFS and case-sensitive Linux (EC-ING-07)."""
    existing = {p.name.lower(): p for p in root.iterdir() if p.is_dir()}
    for candidate in candidates:
        match = existing.get(candidate.lower())
        if match is not None:
            return match
    target = root / candidates[0]
    target.mkdir(parents=True, exist_ok=True)
    return target


DATA_DIR: Path = _resolve_case_insensitive_dir(PROJECT_ROOT, ("Data", "data"))
DOCS_DIR: Path = _resolve_case_insensitive_dir(PROJECT_ROOT, ("Docs", "docs"))

RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CHROMA_DIR: Path = DATA_DIR / "chroma"

# Known official Union Budget PDF metadata catalog
CORPUS_METADATA: dict[str, dict[str, str]] = {
    "bs202021.pdf": {
        "fiscal_year": "2020-21",
        "budget_type": "Union Budget",
        "presentation_date": "2020-02-01",
    },
    "bs202122.pdf": {
        "fiscal_year": "2021-22",
        "budget_type": "Union Budget",
        "presentation_date": "2021-02-01",
    },
    "bs202223.pdf": {
        "fiscal_year": "2022-23",
        "budget_type": "Union Budget",
        "presentation_date": "2022-02-01",
    },
    "bs2023_24.pdf": {
        "fiscal_year": "2023-24",
        "budget_type": "Union Budget",
        "presentation_date": "2023-02-01",
    },
    "bs2024_25(I).pdf": {
        "fiscal_year": "2024-25",
        "budget_type": "Interim Budget",
        "presentation_date": "2024-02-01",
    },
    "bs2025_26.pdf": {
        "fiscal_year": "2025-26",
        "budget_type": "Union Budget",
        "presentation_date": "2025-02-01",
    },
}

# 6 Target Citizen Personas
PERSONAS: tuple[str, ...] = (
    "Farmer",
    "Student",
    "Salaried Employee",
    "Senior Citizen",
    "MSME Owner",
    "Women Entrepreneur",
)

# Free-Tier Models & Vector DB Settings
EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM: int = 384
CHROMA_COLLECTION_NAME: str = "artha_union_budget"

PRIMARY_GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
FALLBACK_GROQ_MODEL: str = os.getenv("GROQ_FALLBACK_MODEL", "llama-3.1-8b-instant").strip()
FALLBACK_GEMINI_MODEL: str = "gemini-2.5-flash"

LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "500"))
LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "4.0"))

# Mandatory Guardrail & UI Copy Constants (EC-DEP-05)
NO_CONTENT_MSG: str = "Sorry I am unable to get the content for this"
FOOTER_DISCLAIMER: str = (
    "Answers are generated from official Union Budget documents. "
    "This is an educational tool, not financial or tax advice."
)


def get_groq_api_key() -> str:
    """Return GROQ_API_KEY from environment (empty string if unset)."""
    return os.getenv("GROQ_API_KEY", "").strip()


def get_gemini_api_key() -> str:
    """Return optional GEMINI_API_KEY from environment (empty string if unset)."""
    return os.getenv("GEMINI_API_KEY", "").strip()


def discover_budget_pdfs() -> list[Path]:
    """Locate official Union Budget PDFs in Data/raw/ first, falling back to Data/."""
    raw_pdfs = sorted(RAW_DIR.glob("*.pdf")) if RAW_DIR.exists() else []
    if raw_pdfs:
        return raw_pdfs
    return sorted(DATA_DIR.glob("*.pdf"))

