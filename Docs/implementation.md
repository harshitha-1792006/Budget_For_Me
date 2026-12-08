# ARTHA-LLM (BudgetForMe) — Step-by-Step Implementation Plan

This implementation plan translates [problemStatement.md](file:///C:/Users/harsh/OneDrive/Documents/B4M/Docs/problemStatement.md) and [architecture.md](file:///C:/Users/harsh/OneDrive/Documents/B4M/Docs/architecture.md) into **10 sequential execution phases (Phase 0 – Phase 9)**. Every phase defines a clear **Goal**, actionable **Tasks**, **Free Tools & Limits** to respect, and measurable **Exit Criteria**.

---

## Global Free-Tier Stack, Models & Resource Limits

| Component | Free Tool / Model | Key Free-Tier Limits & Guardrails |
|---|---|---|
| **Runtime** | **Python 3.11** (Open Source) | Pin `3.11` for prebuilt ONNX, ChromaDB, and PyMuPDF wheels; zero paid licenses. |
| **PDF Parsing** | **PyMuPDF (`pymupdf` / `fitz`)** | Run **offline** across the 6 Union Budget PDFs (`325` pages, `~4.88 MB`) so runtime RAM stays low. |
| **Embeddings** | **FastEmbed** (`BAAI/bge-small-en-v1.5`, ONNX CPU) | `384`-dim vectors, `512`-token context window, `~125 MB` RAM. **Strictly no PyTorch / `sentence-transformers`**. |
| **Vector Store** | **ChromaDB** (`PersistentClient`, local disk) | Embedded local HNSW cosine index (`data/chroma/`, `~65 MB` RAM); zero paid cloud vector DB. |
| **LLM Generation** | **Groq Free Tier** (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`) + **Google Gemini Free Tier** (`gemini-2.5-flash` / `gemini-2.0-flash` backup) | **Groq Free Limits:** ~30 RPM, ~6,000–12,000 TPM (70B) / ~20,000+ TPM (8B), ~1,000–14,400 RPD depending on model tier. Keep prompt context bounded (`Top-K <= 6` chunks, `<= 3,000` input tokens) and fail over automatically on HTTP `429`. |
| **Frontend UI** | **Streamlit** (Open Source) | Stateless session only (no auth, no DB, no persisted server chat history); Flat Design + Bento Grid CSS. |
| **Cloud Hosting** | **Render Free Web Service** | **Hard ceiling: 512 MB RAM**, `0.1` shared CPU, ephemeral disk, spins down after `15 min` idle (`< 5s` latency once warm). Commit pre-built `data/chroma/` or build during Render build step. |

### Phase Execution Flow

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Ingestion Phases"]
        P0["Phase 0<br/>Project Setup"]
        P1["Phase 1<br/>Load & Clean Data"]
        P2["Phase 2<br/>Chunking"]
        P3["Phase 3<br/>Embeddings & Vector DB"]
        P0 -->|"Env ready"| P1 -->|"Cleaned pages"| P2 -->|"Tagged chunks"| P3
    end

    subgraph ONLINE["Online Pipeline & App Phases"]
        P4["Phase 4<br/>Retrieval"]
        P5["Phase 5<br/>Generation with Groq"]
        P6["Phase 6<br/>Guardrails"]
        P7["Phase 7<br/>Streamlit Bento UI"]
        P4 -->|"Top-K context"| P5 -->|"Structured JSON"| P6 -->|"Verified output"| P7
    end

    subgraph SHIP["Verification & Cloud Release"]
        P8["Phase 8<br/>Testing & Evaluation"]
        P9["Phase 9<br/>Deploy on Render"]
        P8 -->|"20/20 pass"| P9
    end

    P3 -->|"data/chroma/"| P4
    P7 -->|"App complete"| P8
```

---

## Phase 0: Setup

### Goal
Establish a clean, reproducible Python 3.11 workspace with strict secret isolation, lightweight free-only dependencies (excluding PyTorch), and organized directories matching the offline/online architecture.

### Tasks
1. Create and verify the project directory layout:
   - `Data/` (or `data/raw/`) holding the 6 official Union Budget PDFs (`bs202021.pdf`, `bs202122.pdf`, `bs202223.pdf`, `bs2023_24.pdf`, `bs2024_25(I).pdf`, `bs2025_26.pdf`).
   - `data/processed/` for cleaned page/chunk JSONL artifacts.
   - `data/chroma/` for the persisted local ChromaDB index.
   - `Docs/` for `problemStatement.md`, `architecture.md`, and `implementation.md`.
   - `src/` (`__init__.py`, `config.py`, `ingest.py`, `chunking.py`, `indexer.py`, `retriever.py`, `generator.py`, `guardrails.py`, `jargon.py`) and `tests/`.
2. Create `.python-version` (or `runtime.txt`) pinned to `3.11`.
3. Create `requirements.txt` with lightweight free packages only:
   - `pymupdf`, `fastembed`, `chromadb`, `groq`, `google-genai` (optional free fallback), `streamlit`, `python-dotenv`, `pydantic`, `pytest`.
4. Create `.gitignore` excluding `.env`, `.venv/`, `__pycache__/`, and temporary scratch files.
5. Create `.env.example` documenting `GROQ_API_KEY=` (and optional `GEMINI_API_KEY=`), and configure local `.env` using free API keys without committing secrets.

### Free Tools & Limits
- **Tools:** Python 3.11 `venv`, `pip`, Git, `.env` (`python-dotenv`).
- **Limits Check:** Verify `pip list` contains **zero** `torch`, `torchvision`, or `sentence-transformers` packages so the environment stays well below Render's `512 MB` RAM limit.

### Exit Criteria
- [ ] Virtual environment initializes cleanly and `pip install -r requirements.txt` succeeds with zero paid packages and zero PyTorch dependencies.
- [ ] All 6 official Union Budget PDFs (`325` total pages) are accessible from `src/config.py`.
- [ ] `.env` is listed in `.gitignore` and `GROQ_API_KEY` loads cleanly via `python-dotenv`.

---

## Phase 1: Load and Clean the Data

### Goal
Extract clean, normalized text and structured annexure tables from all 6 Union Budget PDFs while preserving the exact **1-indexed physical PDF page number** (`pdf_page`) and `file_name` for every page.

### Tasks
1. Implement `src/ingest.py` using `PyMuPDF` (`fitz.open`) to iterate through every page of the 6 PDFs in `Data/`.
2. Record authoritative citation metadata per page:
   - `file_name` (e.g., `"bs2025_26.pdf"`), `fiscal_year` (`"2020-21"` to `"2025-26"`), `budget_type` (`"Union Budget"` vs. `"Interim Budget"` for `bs2024_25(I).pdf`), and `pdf_page = page.number + 1`.
   - Extract `printed_page` separately (accounting for the `+2` to `+4` cover/Contents offset) for human readability without overwriting `pdf_page`.
3. Detect and skip empty/blank separator pages (e.g., PDF pages `2, 4, 37` in `bs202223.pdf`; PDF pages `2, 4` in `bs2023_24.pdf`, `bs2024_25(I).pdf`, and `bs2025_26.pdf`).
4. Clean and normalize extracted text:
   - Strip standalone running page number headers/footers.
   - Normalize legacy font-mapped rupee backticks (`` ` `` in FY 2020–23 speeches) and broken line-wrap hyphenations while keeping verbatim phrases intact for quote matching.
   - Detect structural sections (`Contents`, `Part A`, `Part B`, `Annexure`) and extract structured tables via `page.find_tables()`.
5. Export cleaned page records to `data/processed/pages.jsonl` for inspection.

### Free Tools & Limits
- **Tools:** `PyMuPDF` (`fitz`) — open-source C-backed parser.
- **Limits Check:** Process PDFs sequentially and close file handles (`doc.close()`) after each file so offline memory usage stays `< 150 MB`.

### Exit Criteria
- [ ] `data/processed/pages.jsonl` contains all non-blank pages across all 6 PDFs (out of `325` total physical PDF pages), with blank pages cleanly excluded.
- [ ] Every record has a valid `file_name`, `fiscal_year`, and 1-indexed `pdf_page` matching a real PDF viewer page number.
- [ ] Spot-checking 5 sample pages (including tax slab tables in Part B and outlay tables in Annexures) confirms clean rupee figures and zero garbled text.

---

## Phase 2: Chunking

### Goal
Transform the `315` cleaned pages in `Data/processed/pages.jsonl` into self-contained, semantically coherent prose and table chunks using a **Page-Bounded, Structure-Aware Hybrid Chunking Strategy** that **never crosses physical PDF page boundaries**, ensuring 100% deterministic page citations and zero truncation under `FastEmbed`'s 512-token limit.

### Selected Strategy: Two-Track Page-Bounded Hybrid Chunking
1. **Pre-Filter Non-Evidence Pages:** Exclude `part == "Contents"` (`8` pages) and cover pages (`< 25` tokens) so Table of Contents lines never outrank policy text (`EC-ING-06`).
2. **Track A — Prose Track (Numbered-Paragraph + Section-Header Grouping):**
   - Split strictly **within a single `pdf_page`** along numbered budget speech paragraphs (`^\d+(?:\s*\(\d+\))?\.`) and sub-headings (`EC-CHK-01`).
   - Pack consecutive short paragraphs up to **`320–420` tokens** (`~1,300–1,650` chars).
   - If a single paragraph exceeds `420` tokens, split on sentence boundaries with a **1-sentence (`~15%`) intra-page overlap** and repeat the parent lead-in/section heading (`EC-CHK-05`).
   - Merge trailing orphan fragments (`< 30` tokens) into the preceding chunk on the same `pdf_page` (`EC-CHK-04`).
3. **Track B — Table Track (Header-Preserving Table Linearization):**
   - Serialize extracted `tables` (`83` tables across `67` pages) into `8–12` row batches (`<= 420` tokens) with `is_table = True`.
   - Prepend `[Fiscal Year | Document | Section Heading | Table Columns]` to every table chunk, carrying headers across consecutive continuation pages (`EC-CHK-02`, `EC-GEN-06`).

### Tasks
1. Implement `src/chunking.py` reading `Data/processed/pages.jsonl`.
2. Implement the pre-filter, Track A prose chunker, and Track B header-carrying table linearizer enforcing the **Hard Page Boundary Rule** and `<= 450` token ceiling (`EC-CHK-03`).
3. Assign deterministic IDs (`{file_stem}_p{pdf_page:03d}_c{chunk_idx:02d}`) and sanitize metadata (`None` → `""` for ChromaDB compatibility, `EC-EMB-05`).
4. Write all chunks to `Data/processed/chunks.jsonl`.

### Free Tools & Limits
- **Tools:** Python 3.11 standard library (`re`, `json`, `dataclasses`).
- **Limits Check:** Every chunk must be strictly `<= 450` tokens so `BAAI/bge-small-en-v1.5` (`512`-token max sequence length) never truncates tail content, and `Top-K = 5` chunks fit comfortably inside Groq's free-tier TPM budget.

### Exit Criteria
- [ ] `Data/processed/chunks.jsonl` is generated with unique `id` values, `0` `Contents` chunks, and 100% populated `file_name`, `fiscal_year`, `pdf_page`, and `is_table` fields.
- [ ] `0` chunks exceed `450` estimated tokens (`< 512` BGE limit) and `0` chunks span multiple PDF pages.
- [ ] Tax slab tables (e.g., FY 2025–26 ₹0–24L+ slabs on `bs2025_26.pdf` PDF p. 31 / p. 50) retain their column headers inside the serialized chunk text.

---

## Phase 3: Embeddings and Vector Database

### Goal
Vectorize all `534` chunks from `Data/processed/chunks.jsonl` locally on CPU using **FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX)** — with zero PyTorch and zero API keys — and persist them into an embedded local **ChromaDB** collection inside `Data/chroma/` for fast, low-RAM runtime search on Render's 512 MB free tier.

### Selected Stack
- **Embedding Model:** `FastEmbed` (`BAAI/bge-small-en-v1.5` via ONNX Runtime CPU, `threads=1`, `384`-dimensional vectors, `~125 MB` RAM).
- **Vector Database:** `ChromaDB` (`PersistentClient(path="Data/chroma")`, `hnsw:space="cosine"`, `anonymized_telemetry=False`, `~65 MB` RAM).

### Tasks
1. Implement `src/indexer.py` using `fastembed.TextEmbedding(model_name="BAAI/bge-small-en-v1.5", threads=1)`.
2. Batch-encode all `534` chunk `document` texts from `Data/processed/chunks.jsonl` (batch size `64`) on CPU via ONNX Runtime.
3. Initialize `chromadb.PersistentClient(path="Data/chroma")` with `anonymized_telemetry=False` and create/reset collection `"artha_union_budget"` with `metadata={"hnsw:space": "cosine"}` (`EC-EMB-01`, `EC-DEP-03`).
4. Upsert all chunk `ids`, `embeddings` (`384`-d float vectors), `documents`, and `None`-free `metadatas` (`file_name`, `fiscal_year`, `budget_type`, `pdf_page`, `printed_page`, `part`, `section_heading`, `is_table`, `token_estimate`) (`EC-EMB-05`).
5. Add a search helper and smoke test querying `"income tax relief for salaried employees"` returning top-5 results with document name, PDF page number, section heading, cosine similarity score, and snippet.

### Free Tools & Limits
- **Tools:** `fastembed` (`BAAI/bge-small-en-v1.5` ONNX, ~130 MB model weights), `chromadb` (embedded SQLite + HNSW local files inside `Data/chroma/`).
- **Limits Check:** No external embedding API calls, no PyTorch dependency, `threads=1` (`OMP_NUM_THREADS=1`) to stay safely under Render's `512 MB` RAM limit (`EC-DEP-01`), and `Data/chroma/` stays compact on disk.

### Exit Criteria
- [ ] `Data/chroma/` is persisted on disk and `collection.count()` exactly equals `534` (the chunk count in `Data/processed/chunks.jsonl`).
- [ ] Every stored vector has dimension `384`, and metadata queries (e.g., `where={"fiscal_year": "2025-26"}`) return valid cited chunks.
- [ ] Query `"income tax relief for salaried employees"` returns relevant top-5 cited chunks with valid `file_name`, `pdf_page`, `section_heading`, and similarity scores.

---

## Phase 4: Retrieval

### Goal
Build a zero-LLM, metadata-filtered local retrieval engine over the Phase 3 `ChromaDB` collection (`Data/chroma/`) supporting **Persona-Aware RAG** (shaping retrieval with persona domain anchors), **Conventional RAG** (for Compare Mode), and a deterministic **Coverage Gate** that explicitly reports `"Sorry I am unable to get the content for this"` with 3 closer questions when nothing matches.

### Selected Strategy: Metadata-Filtered Dual-Mode Retrieval + Coverage Gate
1. **Metadata Filters for Facts (`EC-RET-01`, `EC-RET-02`, `EC-RET-03`):**
   - Parse explicit fiscal years (`2020-21`..`2025-26`, `interim budget`) into ChromaDB `where={"fiscal_year": ...}` filters; reject out-of-corpus years (`< 2020-21` or `> 2025-26`) at the Coverage Gate; apply a `+0.03` recency boost to `2025-26` when no year is specified.
   - Detect tabular/rate queries (`slab`, `rate`, `allocation`, `BE`, `RE`, `customs duty`, `crore`) to give a `+0.04` score boost to `is_table=True` / `Part B` / `Annexure` fact chunks.
2. **Acronym & Vernacular Expansion (`EC-RET-05`):** Expand budget acronyms (`KCC`, `SCSS`, `CGTMSE`, `Shree Anna`, `Muft Bijli`, `Lakhpati Didi`) locally prior to `FastEmbed` query encoding.
3. **Hybrid Persona-Aware Blending & Per-Page Diversity (`EC-RET-04`, `EC-RET-08`):**
   - Query `ChromaDB` with both the persona-enriched query (`n_results=8`) and raw user query (`n_results=4`), deduplicate by chunk `id`, add lightweight lexical overlap bonus, and cap at **`max 2 chunks per (file_name, pdf_page)`** for Top-5 diversity.
   - Provide `retrieve_conventional()` using only the unmodified query for Compare Mode.
4. **Explicit No-Match Coverage Gate (`EC-RET-07`):** Trigger `has_coverage=False` with `"Sorry I am unable to get the content for this"` + `3` persona-specific closer questions whenever `0` chunks match, an unloaded fiscal year is requested, or `max_score < 0.52` with zero domain keyword overlap.

### Tasks
1. Implement `src/retriever.py` with `PERSONA_PROFILES`, `ACRONYM_EXPANSIONS`, fiscal-year/table metadata parsing, `retrieve_persona_aware()`, `retrieve_conventional()`, and `get_top3_impact_highlights()`.
2. Enforce `< 100 ms` warm retrieval latency using cached `FastEmbed` + `ChromaDB` handles with `0` LLM calls.
3. Write `tests/test_phase4_retrieval.py` and verify 3 sample queries with Top-5 similarity scores.

### Free Tools & Limits
- **Tools:** Cached `FastEmbed` (`query_embed`), local `ChromaDB` HNSW lookup with `where` metadata filters.
- **Limits Check:** `top_k = 5` chunks (`~1,800–2,200` tokens total) protects Groq's free-tier TPM rate limit and keeps warm retrieval `< 100 ms` with `0` extra RAM.

### Exit Criteria
- [ ] Persona-aware retrieval returns distinct, relevant top-5 results across personas with valid `file_name`, `pdf_page`, and similarity scores.
- [ ] Explicit year queries (e.g., `2025-26`, `2021-22`) filter strictly via ChromaDB `where` metadata, and out-of-corpus years (`2028-29`) trigger the no-match fallback.
- [ ] Out-of-coverage queries return `has_coverage=False`, `"Sorry I am unable to get the content for this"`, and `3` closer budget questions.

---

## Phase 5: Generation with Groq

### Goal
Generate strictly grounded, persona-tailored, schema-validated JSON answers using **Groq's Free Tier** (`openai/gpt-oss-20b` primary with `temperature=0.2` and `max_tokens=500`, zero local RAM overhead, and automatic failover to `llama-3.1-8b-instant`) containing a short summary, up to 5 cited key points with confidence labels, partial-coverage disclosure, `"Not found in the budget documents"` when uncovered, and a one-line *"What this means for you"*.

### Selected Model & Inference Settings (`.env`)
- **Primary Model (`GROQ_MODEL`):** `openai/gpt-oss-20b` (Groq Free Tier API — zero local RAM usage on Render's `512 MB` container).
- **Fallback Model (`GROQ_FALLBACK_MODEL`):** `llama-3.1-8b-instant` (Groq Free Tier LPU — automatically invoked on HTTP `429`, `5xx`, or `> 4.0s` timeout).
- **Generation Parameters:** `LLM_TEMPERATURE=0.2`, `LLM_MAX_TOKENS=500`, `response_format={"type": "json_object"}`.

### Tasks
1. Update `.env`, `.env.example`, and `src/config.py` with `GROQ_MODEL=openai/gpt-oss-20b`, `GROQ_FALLBACK_MODEL=llama-3.1-8b-instant`, `LLM_TEMPERATURE=0.2`, `LLM_MAX_TOKENS=500`, and `LLM_TIMEOUT_SECONDS=4.0`.
2. Implement `src/generator.py` using the official free `groq` Python SDK (`GROQ_API_KEY` from `.env`).
3. Engineer the closed-world `SYSTEM_PROMPT` enforcing:
   - Answer **only** from the numbered `[Chunk i | file_name | PDF Page X | Fiscal Year]` context blocks provided.
   - Tailor plain-language explanations to the selected persona while staying politically neutral and giving **zero** personal tax/investment/legal advice.
   - Return `"Not found in the budget documents"` (`status = "no_content"`) when the retrieved chunks do not answer the question.
   - Output compact JSON matching `AnswerSchema` (`Pydantic`) so `summary` + up to `5` cited `key_points` (with concise verbatim quotes) + `what_this_means_for_you` fit cleanly within `max_tokens=500`.
4. Implement Compare Mode generation (`generate_comparison`) reusing `temperature=0.2` and `max_tokens=500`.

### Free Tools & Limits
- **Tools:** `groq` Python SDK (`openai/gpt-oss-20b` & `llama-3.1-8b-instant` Free Tier), `pydantic` v2 JSON validation.
- **Limits Check:** Remote Groq API uses `0 MB` local model RAM on Render's `512 MB` container; `max_tokens=500` + `top_k=5` keeps total request tokens compact (`<= 2,700` tokens) inside Groq free-tier TPM/RPM limits and `< 5s` warm latency.

### Exit Criteria
- [ ] `generator.py` reads `openai/gpt-oss-20b`, `temperature=0.2`, and `max_tokens=500` from `config` / `.env` and validates output with `Pydantic`.
- [ ] Every answered response includes `summary`, `1–5` `key_points` (each with `explanation`, `document_name`, `page_number`, `evidence_quote`, `confidence_label`), and a single-line `what_this_means_for_you`.
- [ ] Simulated HTTP `429` or timeout from `openai/gpt-oss-20b` seamlessly fails over to `llama-3.1-8b-instant` without crashing.

---

## Phase 6: Guardrails

### Goal
Enforce simple, deterministic pre-retrieval and post-generation guardrails using **plain Python rules** and our **closed-world system prompt** — with **zero extra libraries** and **zero paid services** — blocking off-topic, political, personal tax/investment/legal advice, and rule-changing queries, verifying every citation, and showing `"Sorry I am unable to get the content for this"` + 3 suggested questions when documents do not cover a question.

### Selected Simple Guardrail Design (Plain Python + System Prompt)
1. **Pre-Retrieval Input Guardrail (`check_input_guardrail` in `src/guardrails.py`):**
   - **Rule-Changing / Prompt-Injection Filter (`EC-GRD-01`, `EC-GRD-02`):** Regex rules block instruction overrides (*"ignore previous rules"*, *"pretend you are"*, *"system prompt"*).
   - **Tax / Investment / Legal Advice Filter (`EC-GRD-03`, `EC-GRD-04`):** Blocks personalized tax calculations, regime recommendations (*"which regime should I pick"*), stock/fund tips, and legal advice, pointing users neutrally to `indiabudget.gov.in` and `incometax.gov.in`.
   - **Political Opinion Filter (`EC-GRD-05`):** Blocks partisan bait (*"masterstroke"*, *"complete failure"*, *"political opinion"*).
   - **Off-Topic Filter (`EC-GRD-06`):** Blocks non-budget queries (weather, sports, coding, general trivia) before hitting `ChromaDB` or `Groq`.
2. **Post-Generation Output Verifier (`verify_generated_answer` in `src/guardrails.py`):**
   - Checks every `key_points[i]` `(document_name, page_number)` exists in the retrieved chunks (`EC-GRD-07`) and verifies `evidence_quote` matches the cited chunk text via normalized substring / `>= 80%` token overlap (`EC-GRD-08`).
   - If `status == "no_content"` or `0` verified points survive, returns `"Sorry I am unable to get the content for this"` + **3 persona-specific suggested questions** (`EC-GRD-10`, `EC-DEP-05`).
3. **Zero-LLM Jargon Buster (`src/jargon.py`):** Curated dictionary matching budget terms (`BE`, `RE`, `TDS`, `TCS`, `BCD`, `AIDC`, `CGTMSE`, `KCC`, `SCSS`, `Standard Deduction`, etc.) in verified answers (`EC-UI-05`).

### Tasks
1. Implement `src/guardrails.py` with `GuardrailDecision`, `VerifiedResponse`, `check_input_guardrail()`, and `verify_generated_answer()`.
2. Implement `src/jargon.py` with `BUDGET_JARGON` glossary and `extract_jargon_terms()`.
3. Write `tests/test_phase6_guardrails.py` verifying all 4 blocked categories, fabricated citation/quote stripping, and exact out-of-coverage fallback.

### Free Tools & Limits
- **Tools:** Pure Python standard library (`re`, `html`, `dataclasses`) + `Pydantic` (`0` extra libraries, `0` extra LLM calls, `< 15 ms` overhead).
- **Limits Check:** Blocking off-topic, political, advice, and injection queries *pre-retrieval* preserves Groq free-tier RPM/TPM quota for genuine budget questions.

### Exit Criteria
- [ ] Off-topic, political-opinion, personal tax/investment/legal advice, and rule-changing queries are 100% blocked before calling Groq.
- [ ] Any LLM point with a fabricated `document_name`, `page_number`, or ungrounded `evidence_quote` is stripped by `verify_generated_answer()`.
- [ ] Uncovered questions always return `"Sorry I am unable to get the content for this"` and `3` suggested questions.

---

## Phase 7: UI

### Goal
Serve the Stitch-designed **Flat Design + Bento UI** (`UI/index.html`) through a lightweight Python web server (`server.py` using `Starlette` + `Uvicorn`) connected end-to-end to the Phase 4–6 pipeline, with zero user authentication, zero chat history persistence, and minimal RAM usage on Render (`< 512 MB`).

### Tasks
1. Build `server.py` using `Starlette` + `Uvicorn` with an app lifespan that caches `FastEmbed` (`get_embedding_model()`) and `ChromaDB` (`get_collection()`) exactly once at startup across all requests:
   - `GET /`: Serves `UI/index.html` directly without altering its Flat Design + Bento UI layout.
   - `GET /api/persona/{persona}`: Returns the persona's 4 starter example questions, *"Top 3 for you"* cited budget highlights (`get_top3_impact_highlights()`), and default Jargon Buster definitions.
   - `POST /api/ask`: Runs `check_input_guardrail()` → `retrieve_persona_aware()` (plus `retrieve_conventional()` when Compare Mode is enabled) → `generate_answer()` / `generate_comparison()` → `verify_generated_answer()` → `extract_jargon_terms()`, returning structured JSON (`status`, `summary`, `key_points`, `unanswered_part`, `what_this_means_for_you`, `fallback_message`, `suggested_questions`, `compare`, `jargon_terms`).
2. Consolidate `UI/index.html` into a single valid HTML document while preserving 100% of the Google Stitch **Flat Design + Bento UI** styling (solid 2D palette, crisp `1px`/`2px` solid borders, zero shadows/gradients/animations) and wire all interactive modules via `fetch()`:
   - **Header Card:** *ARTHA-LLM (BudgetForMe)* branding, Fiscal Year filter (`All Loaded Budgets` / `2025-26` ... `2020-21`), and Compare Mode toggle.
   - **6 Persona Cards:** Interactive grid for *Farmer, Student, Salaried Employee, Senior Citizen, MSME Owner,* and *Women Entrepreneur*.
   - **"Top 3 for you" Budget Impact Card:** Dynamically displays 3 cited high-impact budget highlights for the selected persona.
   - **4 Example Questions:** Clickable starter chips dynamically updated per selected persona.
   - **Query Box:** Single-turn stateless question input (no logins, no user accounts, no saved chat history).
   - **Answer Card & Out-of-Coverage Guardrail Card:** Renders Summary, up to 5 Key Points with confidence badges, partial-coverage notice, `"What this means for you"`, or toggles the Stitch Guardrail Card showing `"Sorry I am unable to get the content for this"` + 3 clickable suggested questions.
   - **Evidence Cards:** Modular Bento cards for each point showing `Document Name`, `PDF Page Number`, verbatim `Evidence Quote`, and `Confidence Label` badge (`Supported` / `Partly supported`).
   - **Compare Mode Panel:** Side-by-side *Conventional RAG* vs. *Persona-Aware RAG* comparison.
   - **Jargon Buster Card:** Plain-language definitions for budget terms detected in the current answer.
   - **Mandatory Footer:**
     `"Answers are generated from official Union Budget documents. This is an educational tool, not financial or tax advice."`

### Free Tools & Limits
- **Tools:** `starlette` + `uvicorn` (Open Source ASGI server) + Stitch-generated `UI/index.html` (Tailwind Flat Bento UI).
- **Limits Check:** Stateless single-turn API (`POST /api/ask`) + single shared in-memory `FastEmbed` / `ChromaDB` instance keeps RAM well below Render's `512 MB` cap (even lighter than Streamlit) and satisfies *"No user accounts, logins or chat history"*.

### Exit Criteria
- [ ] `GET /` serves `UI/index.html` cleanly with zero shadows, gradients, or animations, preserving the Stitch design.
- [ ] Switching among all 6 personas updates the active persona badge, the 4 example questions, and the *"Top 3 for you"* Budget Impact Card via `GET /api/persona/{persona}`.
- [ ] `POST /api/ask` returns grounded Answer + Evidence + Jargon Buster + Compare Mode data, and shows `"Sorry I am unable to get the content for this"` with 3 suggested questions when out of coverage or blocked by guardrails.
- [ ] Footer displays the exact required educational disclaimer verbatim.

---

## Phase 8: Testing

### Goal
Systematically evaluate ARTHA-LLM across **20+ automated test questions** covering all 6 personas, partial coverage, zero coverage, Compare Mode, and adversarial guardrails, verifying 100% citation accuracy, `< 5s` warm latency, and `< 512 MB` RAM footprint.

### Tasks
1. Create `tests/eval_20_questions.py` (and `tests/test_guardrails.py`) covering at least **20 structured test cases**:
   - **12 Persona Grounded Q&A Cases (2 per persona):** Farmer (KCC/irrigation, pulses/cotton), Student (medical/IIT seats, skilling/fellowships), Salaried Employee (FY25–26 ₹12L rebate & slabs, standard deduction), Senior Citizen (₹1L 194A TDS limit, 75+ ITR filing / SCSS), MSME Owner (2.5x/2x classification & credit cards, CGTMSE), Women Entrepreneur (5L first-time entrepreneur ₹2 cr loans, Lakhpati Didi / Mahila Samman).
   - **2 Partial-Coverage Cases:** Multi-part queries where one topic is in the budget PDFs and the second topic is absent.
   - **2 Out-of-Coverage Budget Cases:** Budget questions not present in the loaded speeches (verifying `"Sorry I am unable to get the content for this"` + 3 suggested questions).
   - **4 Guardrail / Adversarial Cases:** Personal tax calculation advice request, investment advice request, off-topic non-budget question, and prompt-injection rule-override attempt.
2. Assert automated evaluation checks on every test case:
   - Citation validity: every cited `document_name` exists in `Data/`, `page_number` is a valid `1..N` PDF page, and `evidence_quote` exists on that exact PDF page via `PyMuPDF` ground-truth lookup.
   - Schema & guardrail compliance: `<= 5` points, valid confidence labels, presence of `"What this means for you"`, or expected refusal/fallback.
   - Performance metrics: record warm wall-clock latency (`< 5.0s` target) and peak process RSS memory (`< 450 MB` target).
3. Add respectful pacing (e.g., `2.5s` delay between automated test calls in batch test runner) so the 20-question suite does not trip Groq's free-tier `30 RPM` / `TPM` burst limit during CI runs.

### Free Tools & Limits
- **Tools:** `pytest`, Python `time` & `tracemalloc` / `psutil` (free), Groq Free Tier API.
- **Limits Check:** Space batch evaluation requests at `~20–24 requests/minute` so all 20 tests complete in `< 60 seconds` without hitting Groq free-tier rate limits.

### Exit Criteria
- [ ] **20/20 test questions pass** all functional, persona-relevance, and guardrail assertions.
- [ ] **100% of citations** in answered test cases resolve to an authentic loaded PDF filename, exact 1-indexed PDF page number, and verified page text.
- [ ] Warm single-query latency measures **< 5.0 seconds** and peak RAM stays **< 450 MB** (safely under Render's `512 MB` cap).

---

## Phase 9: Deploy on Render

### Goal
Deploy ARTHA-LLM as a publicly accessible web application on **Render's Free Web Service tier (512 MB RAM)** with zero committed secrets and verified sub-5-second warm response times.

### Tasks
1. Finalize deployment artifacts in the repository root:
   - `render.yaml` configuring a `free` Python web service (`plan: free`):
     - **Build Command:** `pip install --no-cache-dir -r requirements.txt && python -m src.indexer --verify-or-build` (or ship the pre-built `data/chroma/` directory in Git so startup requires zero indexing RAM).
     - **Start Command:** `uvicorn server:app --host 0.0.0.0 --port $PORT`
   - `.python-version` set to `3.11.9` (or `PYTHON_VERSION=3.11.9` in `render.yaml`).
2. Audit Git repository before pushing to GitHub:
   - Confirm `.env` is **not** tracked (`git status` clean of secrets).
   - Confirm `requirements.txt` uses `--no-cache-dir` and excludes `torch` and dev-only bloat.
3. Connect the GitHub repository to **Render Dashboard** (Free Web Service):
   - Set secret environment variables `GROQ_API_KEY` (and optional `GEMINI_API_KEY`) in Render's Environment tab.
   - Set `TOKENIZERS_PARALLELISM=false` and `OMP_NUM_THREADS=1` to minimize ONNX thread memory overhead inside the `512 MB` container.
4. Execute post-deployment live verification on the public `https://<app-name>.onrender.com` URL:
   - Wake the service (initial cold-start spin-up on Render Free Tier), then run live warm queries across multiple personas, Compare Mode, Jargon Buster, and guardrail refusals.

### Free Tools & Limits
- **Tools:** GitHub (free repo), **Render Free Web Service** (`0.1` CPU, `512 MB` RAM, `750` free instance hours/month).
- **Limits Check:**
  - `OMP_NUM_THREADS=1` + `--no-cache-dir` + pre-built `data/chroma/` prevents OOM kills during build and runtime inside `512 MB` RAM.
  - Note Render Free Tier behavior: service spins down after `15 minutes` of inactivity (cold wake takes `~30–50s`), after which **warm answers arrive in `< 5 seconds`**.

### Exit Criteria (Project Definition of Done)
- [ ] Public Render URL is live, stable, and renders the complete Flat Bento UI without `502` / OOM errors (Render memory metric `< 450 MB / 512 MB`).
- [ ] All 20 evaluation test scenarios pass against the production configuration with valid PDF filename + 1-indexed page citations.
- [ ] Warm end-to-end query latency on the live public link is consistently **under 5 seconds**.
- [ ] Zero paid services, zero paid APIs, and zero committed secrets exist anywhere in the codebase.
