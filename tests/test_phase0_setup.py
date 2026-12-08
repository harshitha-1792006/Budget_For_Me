"""Phase 0 Verification Test Suite: folders, corpus PDFs, .gitignore, .env, and free dependencies."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import fitz  # PyMuPDF

from src import config


def test_folder_structure_exists() -> None:
    """Verify all required offline/online directories exist."""
    assert config.PROJECT_ROOT.is_dir()
    assert config.DATA_DIR.is_dir()
    assert config.RAW_DIR.is_dir()
    assert config.PROCESSED_DIR.is_dir()
    assert config.CHROMA_DIR.is_dir()
    assert config.DOCS_DIR.is_dir()
    assert (config.PROJECT_ROOT / "src").is_dir()
    assert (config.PROJECT_ROOT / "tests").is_dir()


def test_gitignore_hides_env_and_venv() -> None:
    """Verify .gitignore explicitly protects .env secrets and .venv."""
    gitignore_path = config.PROJECT_ROOT / ".gitignore"
    assert gitignore_path.is_file(), ".gitignore must exist"
    lines = {line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()}
    assert ".env" in lines, ".gitignore must hide .env"
    assert ".venv/" in lines or ".venv" in lines, ".gitignore must hide .venv"
    assert "!.env.example" in lines, ".gitignore should keep .env.example trackable"


def test_env_files_and_dotenv_loading(monkeypatch) -> None:
    """Verify .env.example and .env exist and config helpers read environment keys."""
    assert (config.PROJECT_ROOT / ".env.example").is_file()
    assert config.ENV_FILE.is_file()

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key")
    assert config.get_groq_api_key() == "gsk_test_dummy_key"


def test_six_official_budget_pdfs_accessible() -> None:
    """Verify all 6 Union Budget Speech PDFs (325 total pages) are discoverable and readable."""
    pdfs: list[Path] = config.discover_budget_pdfs()
    names = [p.name for p in pdfs]
    assert len(pdfs) == 6, f"Expected 6 PDFs, found {len(pdfs)}: {names}"
    assert set(names) == set(config.CORPUS_METADATA.keys())

    total_pages = 0
    for pdf_path in pdfs:
        with fitz.open(pdf_path) as doc:
            assert doc.page_count > 0, f"{pdf_path.name} has 0 pages"
            total_pages += doc.page_count

    assert total_pages == 325, f"Expected 325 total PDF pages across corpus, got {total_pages}"


def test_free_dependencies_import_and_zero_pytorch() -> None:
    """Verify all free-tier libraries import cleanly and PyTorch is strictly absent."""
    required_modules = (
        "fitz",
        "fastembed",
        "onnxruntime",
        "chromadb",
        "groq",
        "google.genai",
        "streamlit",
        "dotenv",
        "pydantic",
    )
    for mod_name in required_modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None, f"Failed to import {mod_name}"

    # Hard 512 MB RAM constraint check: zero PyTorch / sentence-transformers
    assert importlib.util.find_spec("torch") is None, "PyTorch ('torch') must NOT be installed!"
    assert (
        importlib.util.find_spec("sentence_transformers") is None
    ), "'sentence_transformers' must NOT be installed!"

