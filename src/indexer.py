"""Phase 3: FastEmbed ONNX (BAAI/bge-small-en-v1.5) embeddings and local ChromaDB persistence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from fastembed import TextEmbedding

from src import config


class IndexNotReadyError(Exception):
    """Raised when the local ChromaDB collection is missing or empty (EC-EMB-02)."""


def get_embedding_model() -> TextEmbedding:
    """Initialize FastEmbed ONNX CPU model with single-thread RAM safety (EC-DEP-01)."""
    return TextEmbedding(model_name=config.EMBEDDING_MODEL_NAME, threads=1)


def get_chroma_client(chroma_dir: Path | None = None) -> chromadb.ClientAPI:
    """Return a local ChromaDB PersistentClient with telemetry disabled (EC-DEP-03)."""
    target_dir = chroma_dir if chroma_dir is not None else config.CHROMA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(target_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def _sanitize_metadata(raw_meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure ChromaDB metadata contains zero None values (EC-EMB-05)."""
    return {
        "file_name": str(raw_meta.get("file_name") or ""),
        "fiscal_year": str(raw_meta.get("fiscal_year") or ""),
        "budget_type": str(raw_meta.get("budget_type") or ""),
        "pdf_page": int(raw_meta.get("pdf_page") or 0),
        "printed_page": str(raw_meta.get("printed_page") or ""),
        "part": str(raw_meta.get("part") or ""),
        "section_heading": str(raw_meta.get("section_heading") or ""),
        "is_table": bool(raw_meta.get("is_table", False)),
        "token_estimate": int(raw_meta.get("token_estimate") or 0),
    }


def build_index(
    chunks_path: Path | None = None,
    chroma_dir: Path | None = None,
    rebuild: bool = True,
    batch_size: int = 64,
    model: TextEmbedding | None = None,
) -> tuple[int, Path]:
    """Embed all chunks with FastEmbed ONNX and persist into local ChromaDB."""
    in_file = chunks_path if chunks_path is not None else (config.PROCESSED_DIR / "chunks.jsonl")
    target_dir = chroma_dir if chroma_dir is not None else config.CHROMA_DIR

    if not in_file.is_file():
        raise FileNotFoundError(f"Chunks file not found: {in_file}. Run Phase 2 chunking first.")

    rows = [
        json.loads(line)
        for line in in_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No chunks found in {in_file}")

    embedder = model if model is not None else get_embedding_model()
    client = get_chroma_client(target_dir)

    if rebuild:
        existing_names = [c.name for c in client.list_collections()]
        if config.CHROMA_COLLECTION_NAME in existing_names:
            client.delete_collection(name=config.CHROMA_COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [row["id"] for row in rows]
    documents = [row["document"] for row in rows]
    metadatas = [_sanitize_metadata(row) for row in rows]

    # Batch-encode on CPU via FastEmbed ONNX
    embeddings = [vec.tolist() for vec in embedder.embed(documents, batch_size=batch_size)]

    # Upsert in batches to keep peak memory bounded
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return collection.count(), target_dir


def get_collection(chroma_dir: Path | None = None) -> chromadb.Collection:
    """Open the persisted ChromaDB collection and verify it is populated (EC-EMB-02)."""
    target_dir = chroma_dir if chroma_dir is not None else config.CHROMA_DIR
    client = get_chroma_client(target_dir)
    existing_names = [c.name for c in client.list_collections()]
    if config.CHROMA_COLLECTION_NAME not in existing_names:
        raise IndexNotReadyError(
            f"Collection '{config.CHROMA_COLLECTION_NAME}' not found in {target_dir}."
        )
    collection = client.get_collection(name=config.CHROMA_COLLECTION_NAME)
    if collection.count() == 0:
        raise IndexNotReadyError(f"Collection '{config.CHROMA_COLLECTION_NAME}' is empty.")
    return collection


def search_index(
    query: str,
    top_k: int = 5,
    where: dict[str, Any] | None = None,
    chroma_dir: Path | None = None,
    model: TextEmbedding | None = None,
) -> list[dict[str, Any]]:
    """Run cosine similarity search against local ChromaDB and return formatted results."""
    embedder = model if model is not None else get_embedding_model()
    collection = get_collection(chroma_dir=chroma_dir)

    query_vec = next(embedder.query_embed([query])).tolist()
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where

    res = collection.query(**query_kwargs)
    hits: list[dict[str, Any]] = []

    res_ids = res.get("ids", [[]])[0]
    res_docs = res.get("documents", [[]])[0]
    res_metas = res.get("metadatas", [[]])[0]
    res_dists = res.get("distances", [[]])[0]

    for cid, doc, meta, dist in zip(res_ids, res_docs, res_metas, res_dists):
        similarity = round(1.0 - float(dist), 4)
        hits.append(
            {
                "id": cid,
                "file_name": meta.get("file_name", ""),
                "fiscal_year": meta.get("fiscal_year", ""),
                "pdf_page": int(meta.get("pdf_page", 0)),
                "section_heading": meta.get("section_heading", ""),
                "is_table": bool(meta.get("is_table", False)),
                "similarity_score": similarity,
                "document": doc,
            }
        )

    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARTHA-LLM Phase 3 ChromaDB Indexer")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild ChromaDB collection from chunks.jsonl")
    parser.add_argument("--query", type=str, default="", help="Optional test query to run against ChromaDB")
    parser.add_argument("--top-k", type=int, default=5, help="Number of search results to return")
    args = parser.parse_args()

    embed_model = get_embedding_model()

    if args.rebuild or not (config.CHROMA_DIR / "chroma.sqlite3").is_file():
        count, saved_dir = build_index(rebuild=True, model=embed_model)
        print(f"Indexed {count} chunks into ChromaDB at {saved_dir}")

    if args.query:
        results = search_index(args.query, top_k=args.top_k, model=embed_model)
        print(f"\nTop {len(results)} results for: {args.query!r}")
        for idx, item in enumerate(results, 1):
            lines = [ln.strip() for ln in item["document"].splitlines() if ln.strip()]
            first_two = " / ".join(lines[:2])
            print(
                f"{idx}. [{item['file_name']} | PDF Page {item['pdf_page']} | "
                f"Section: {item['section_heading']} | Score: {item['similarity_score']}]\n"
                f"   {first_two}"
            )
