"""Phase 2: Page-Bounded, Structure-Aware Hybrid Chunking (Prose + Annexure Tables)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src import config

TARGET_MAX_TOKENS: int = 400
HARD_MAX_TOKENS: int = 440
MIN_ORPHAN_TOKENS: int = 30
MIN_PAGE_TOKENS: int = 25

# Splits on numbered budget speech paragraphs (e.g., "23 (3).", "156.")
_NUMBERED_PARA_RE = re.compile(r"(?m)(?=^\d{1,3}(?:\s*\(\d+\))?\.\s+)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class ChunkRecord:
    """Single page-bounded chunk ready for ONNX embedding and ChromaDB indexing."""

    id: str
    document: str
    file_name: str
    fiscal_year: str
    budget_type: str
    pdf_page: int
    printed_page: str
    part: str
    section_heading: str
    is_table: bool
    token_estimate: int

    def to_chroma_metadata(self) -> dict[str, str | int | bool]:
        """Return None-free metadata dictionary compatible with ChromaDB (EC-EMB-05)."""
        return {
            "file_name": self.file_name or "",
            "fiscal_year": self.fiscal_year or "",
            "budget_type": self.budget_type or "",
            "pdf_page": int(self.pdf_page),
            "printed_page": self.printed_page or "",
            "part": self.part or "",
            "section_heading": self.section_heading or "",
            "is_table": bool(self.is_table),
            "token_estimate": int(self.token_estimate),
        }


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (words * 1.33) keeping chunks safely < 512 BGE tokens."""
    words = len(text.split())
    return max(1, int(words * 1.33)) if words > 0 else 0


def _split_long_block(block: str, max_tokens: int, heading_prefix: str) -> list[str]:
    """Split an oversized single paragraph on sentence boundaries with 1-sentence overlap."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    if not sentences:
        return [block]

    chunks: list[str] = []
    current: list[str] = []

    for sent in sentences:
        candidate = " ".join(current + [sent])
        prefix_tokens = estimate_tokens(heading_prefix) if heading_prefix else 0
        if current and (estimate_tokens(candidate) + prefix_tokens) > max_tokens:
            chunk_body = " ".join(current)
            chunks.append(f"{heading_prefix}{chunk_body}" if heading_prefix and not chunk_body.startswith(heading_prefix.strip()) else chunk_body)
            # 1-sentence intra-page overlap
            overlap = current[-1]
            if estimate_tokens(overlap + " " + sent) + prefix_tokens <= max_tokens:
                current = [overlap, sent]
            else:
                current = [sent]
        else:
            current.append(sent)

    if current:
        chunk_body = " ".join(current)
        chunks.append(f"{heading_prefix}{chunk_body}" if heading_prefix and not chunk_body.startswith(heading_prefix.strip()) else chunk_body)

    return chunks


def _hard_cap_words(text: str, max_tokens: int) -> list[str]:
    """Last-resort word-window split if a single sentence/line has no punctuation."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    words = text.split()
    max_words = max(40, int(max_tokens / 1.35))
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_prose_page(page: dict[str, Any]) -> list[str]:
    """Track A: Split single-page speech prose along numbered paragraphs (EC-CHK-01, EC-CHK-04)."""
    text = (page.get("text") or "").strip()
    if not text:
        return []

    heading = (page.get("section_heading") or "").strip()
    heading_prefix = f"[{heading}]\n" if heading else ""

    raw_blocks = [b.strip() for b in _NUMBERED_PARA_RE.split(text) if b.strip()]
    if not raw_blocks:
        raw_blocks = [text]

    # Pre-split any single block exceeding TARGET_MAX_TOKENS
    normalized_blocks: list[str] = []
    for blk in raw_blocks:
        if estimate_tokens(blk) > TARGET_MAX_TOKENS:
            for sub in _split_long_block(blk, TARGET_MAX_TOKENS, heading_prefix):
                normalized_blocks.extend(_hard_cap_words(sub, HARD_MAX_TOKENS))
        else:
            normalized_blocks.append(blk)

    # Pack consecutive short paragraphs up to TARGET_MAX_TOKENS
    packed: list[str] = []
    current_parts: list[str] = []

    for blk in normalized_blocks:
        candidate = "\n\n".join(current_parts + [blk])
        if current_parts and estimate_tokens(candidate) > TARGET_MAX_TOKENS:
            packed.append("\n\n".join(current_parts))
            current_parts = [blk]
        else:
            current_parts.append(blk)

    if current_parts:
        packed.append("\n\n".join(current_parts))

    # Merge trailing orphan fragment (< 30 tokens) into preceding chunk on the same page (EC-CHK-04)
    if len(packed) >= 2 and estimate_tokens(packed[-1]) < MIN_ORPHAN_TOKENS:
        merged = f"{packed[-2]}\n\n{packed[-1]}"
        if estimate_tokens(merged) <= HARD_MAX_TOKENS:
            packed[-2] = merged
            packed.pop()

    return packed


def _looks_like_continuation_header(headers: list[str], prev_headers: list[str] | None) -> bool:
    """Detect whether PyMuPDF treated a continuation data row as a table header (EC-CHK-02)."""
    if not prev_headers or len(headers) != len(prev_headers):
        return False
    first_cell = headers[0].strip()
    # Continuation rows typically start with a serial number like "2.", "18.", "10", or "Spent..."
    if re.match(r"^\d{1,3}\.?$", first_cell):
        return True
    if any(ch.isdigit() for ch in headers[-1]) and not any(
        kw in " ".join(headers).lower() for kw in ("commodity", "rate", "sector", "ministry", "scheme", "sl.", "s. no")
    ):
        return True
    return False


def chunk_tables_on_page(
    page: dict[str, Any],
    prev_headers_by_file: dict[str, tuple[int, list[str]]],
) -> list[str]:
    """Track B: Linearize tables into <= 400-token row batches with column headers (EC-CHK-02)."""
    tables = page.get("tables") or []
    if not tables:
        return []

    file_name = page["file_name"]
    fiscal_year = page["fiscal_year"]
    pdf_page = int(page["pdf_page"])
    heading = (page.get("section_heading") or "Table").strip()

    prev_entry = prev_headers_by_file.get(file_name)
    prev_page, prev_hdrs = prev_entry if prev_entry else (-99, None)

    table_chunks: list[str] = []

    for tbl in tables:
        raw_headers: list[str] = [h.strip() for h in (tbl.get("headers") or [])]
        raw_rows: list[list[str]] = tbl.get("rows") or []

        if _looks_like_continuation_header(raw_headers, prev_hdrs) and pdf_page == prev_page + 1:
            headers = prev_hdrs  # type: ignore[assignment]
            rows = [raw_headers] + raw_rows
        else:
            headers = raw_headers
            rows = raw_rows

        prev_headers_by_file[file_name] = (pdf_page, headers)
        prev_page, prev_hdrs = pdf_page, headers

        clean_headers = [h if h else f"Col{i+1}" for i, h in enumerate(headers)]
        header_banner = (
            f"[{fiscal_year} | {file_name} | PDF Page {pdf_page} | {heading}]\n"
            f"Table Columns: {' | '.join(clean_headers)}"
        )

        current_rows: list[str] = []
        for row in rows:
            padded = row + [""] * max(0, len(clean_headers) - len(row))
            row_str = " | ".join(
                f"{col}: {val.strip()}" for col, val in zip(clean_headers, padded) if val.strip()
            )
            if not row_str:
                continue

            candidate = header_banner + "\n" + "\n".join(current_rows + [row_str])
            if current_rows and (len(current_rows) >= 10 or estimate_tokens(candidate) > TARGET_MAX_TOKENS):
                table_chunks.append(header_banner + "\n" + "\n".join(current_rows))
                current_rows = [row_str]
            else:
                current_rows.append(row_str)

        if current_rows:
            full_tbl_chunk = header_banner + "\n" + "\n".join(current_rows)
            table_chunks.extend(_hard_cap_words(full_tbl_chunk, HARD_MAX_TOKENS))

    return table_chunks


def build_chunks_from_pages(pages: list[dict[str, Any]]) -> list[ChunkRecord]:
    """Run the two-track page-bounded hybrid chunker over cleaned page records."""
    chunks: list[ChunkRecord] = []
    prev_headers_by_file: dict[str, tuple[int, list[str]]] = {}

    for page in pages:
        # Pre-filter Contents pages & ultra-short cover pages (EC-ING-06)
        if page.get("part") == "Contents":
            continue
        text = (page.get("text") or "").strip()
        has_tables = bool(page.get("has_tables"))
        if estimate_tokens(text) < MIN_PAGE_TOKENS and not has_tables:
            continue

        file_name = page["file_name"]
        file_stem = Path(file_name).stem
        pdf_page = int(page["pdf_page"])
        fiscal_year = page.get("fiscal_year") or ""
        budget_type = page.get("budget_type") or ""
        printed_page = page.get("printed_page") or ""
        part = page.get("part") or ""
        section_heading = page.get("section_heading") or ""

        chunk_idx = 1

        # Track A: Prose chunks
        for prose_text in chunk_prose_page(page):
            chunks.append(
                ChunkRecord(
                    id=f"{file_stem}_p{pdf_page:03d}_c{chunk_idx:02d}",
                    document=prose_text,
                    file_name=file_name,
                    fiscal_year=fiscal_year,
                    budget_type=budget_type,
                    pdf_page=pdf_page,
                    printed_page=printed_page,
                    part=part,
                    section_heading=section_heading,
                    is_table=False,
                    token_estimate=estimate_tokens(prose_text),
                )
            )
            chunk_idx += 1

        # Track B: Header-preserving Table chunks
        for table_text in chunk_tables_on_page(page, prev_headers_by_file):
            chunks.append(
                ChunkRecord(
                    id=f"{file_stem}_p{pdf_page:03d}_c{chunk_idx:02d}",
                    document=table_text,
                    file_name=file_name,
                    fiscal_year=fiscal_year,
                    budget_type=budget_type,
                    pdf_page=pdf_page,
                    printed_page=printed_page,
                    part=part,
                    section_heading=section_heading,
                    is_table=True,
                    token_estimate=estimate_tokens(table_text),
                )
            )
            chunk_idx += 1

    return chunks


def run_chunking(
    pages_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[list[ChunkRecord], Path]:
    """Load Data/processed/pages.jsonl, chunk all pages, and save Data/processed/chunks.jsonl."""
    in_file = pages_path if pages_path is not None else (config.PROCESSED_DIR / "pages.jsonl")
    out_file = output_path if output_path is not None else (config.PROCESSED_DIR / "chunks.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pages = [
        json.loads(line)
        for line in in_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    chunks = build_chunks_from_pages(pages)

    with out_file.open("w", encoding="utf-8") as fh:
        for ch in chunks:
            fh.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")

    return chunks, out_file


if __name__ == "__main__":
    all_chunks, saved_path = run_chunking()
    print(f"Saved {len(all_chunks)} chunks to {saved_path}")
