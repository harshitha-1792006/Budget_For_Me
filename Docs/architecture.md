# ARTHA-LLM (BudgetForMe) — System Architecture

This document defines the end-to-end technical architecture for **ARTHA-LLM** (*BudgetForMe*), derived from [problemStatement.md](file:///C:/Users/harsh/OneDrive/Documents/B4M/Docs/problemStatement.md).

The system is engineered around **100% free and open-source tools**, strict **closed-world grounding** over official Indian Union Budget PDFs (`FY 2020–21` to `FY 2025–26`), **sub-5-second warm response latency**, and a **512 MB RAM ceiling** on Render's free web service tier. To meet these constraints, the architecture is decoupled into two distinct lifecycle stages:
1. **Offline Ingestion Pipeline** (Build-Time / Pre-Deployment)
2. **Online Retrieval & Generation Pipeline** (Runtime / Request-Time)

---

## 1. High-Level Architecture Overview

Decoupling PDF parsing and batch vectorization (Offline) from query serving (Online) ensures the live Render container never loads heavy PDF extraction buffers or re-indexes the 325-page corpus at startup. The two stages communicate solely through the persisted local **ChromaDB** directory (`data/chroma/`) and processed metadata artifacts (`data/processed/`).

```mermaid
flowchart LR
    subgraph OFFLINE["Part 1: Offline Ingestion (Build-Time)"]
        PDFS["Official Union Budget PDFs<br/>6 Files | 325 PDF Pages<br/>Data/ or data/raw/"]
        INGEST["PDF Loader & Cleaner<br/>PyMuPDF (fitz)<br/>src/ingest.py"]
        CHUNK["Page-Bounded Chunker<br/>Prose & Annexure Tables<br/>src/chunking.py"]
        EMBED_OFF["Batch ONNX Embedder<br/>FastEmbed bge-small-en-v1.5<br/>src/indexer.py"]

        PDFS -->|"Read raw PDFs"| INGEST
        INGEST -->|"Cleaned pages + PDF page IDs"| CHUNK
        CHUNK -->|"Tagged chunks"| EMBED_OFF
    end

    subgraph STORAGE["Persisted Local Artifacts (Committed / Mounted)"]
        CHROMA["Local ChromaDB Store<br/>384-d HNSW Cosine Index<br/>data/chroma/"]
        META["Processed Chunks & Jargon<br/>chunks.jsonl + Glossary<br/>data/processed/"]
    end

    subgraph ONLINE["Part 2: Online Retrieval & Generation (Runtime - 512 MB RAM)"]
        USER["Citizen User<br/>Selects 1 of 6 Personas<br/>Asks Budget Question"]
        UI["Streamlit Flat Bento UI<br/>Stateless Session<br/>app.py"]
        GUARD_IN["Input Guardrails<br/>Domain, Advice & Injection Gate<br/>src/guardrails.py"]
        RET["Persona-Aware Retriever<br/>FastEmbed Query + Chroma Search<br/>src/retriever.py"]
        GEN["Grounded LLM Generator<br/>Gemini Free Tier to Groq Fallback<br/>src/generator.py"]
        GUARD_OUT["Output Citation Verifier<br/>Page, Quote & Jargon Matcher<br/>src/guardrails.py + src/jargon.py"]

        USER -->|"Persona + Question"| UI
        UI -->|"Raw request"| GUARD_IN
        GUARD_IN -->|"Validated query"| RET
        RET -->|"Top-K cited chunks"| GEN
        GEN -->|"Structured JSON draft"| GUARD_OUT
        GUARD_OUT -->|"Verified Answer + Evidence"| UI
    end

    EMBED_OFF -->|"Persist vectors + metadata"| CHROMA
    CHUNK -->|"Export audit & impact data"| META
    CHROMA -->|"ANN similarity lookup"| RET
    META -->|"Top-3 Impact & Jargon lookup"| UI
```

---

## 2. Part 1: Offline Ingestion Architecture

The **Offline Ingestion Pipeline** runs locally (or during the CI/build step) to transform raw Union Budget Speech PDFs from `indiabudget.gov.in` into a deterministic, page-indexed local vector store.

### 2.1 Offline Ingestion Flow

```mermaid
flowchart TD
    START_OFF["Raw PDF Corpus<br/>bs202021.pdf to bs2025_26.pdf<br/>6 PDFs | 325 Total Pages"]

    subgraph STEP1["1. Page-Exact Extraction & Cleaning (src/ingest.py)"]
        FITZ["PyMuPDF Page Reader<br/>Assigns 1-Indexed pdf_page<br/>Extracts Text & Table Blocks"]
        BLANK["Blank & Cover Filter<br/>Skips Empty Pages<br/>e.g. pp. 2, 4, 37"]
        NORM["Text & Symbol Normalizer<br/>Fixes Legacy Rupee Glyphs<br/>Strips Running Page Footers"]
        PART_TAG["Structural Classifier<br/>Detects Part A, Part B, Annexures<br/>Maps Printed vs PDF Page Offset"]

        FITZ -->|"Raw page blocks"| BLANK
        BLANK -->|"Non-empty pages"| NORM
        NORM -->|"Normalized text"| PART_TAG
    end

    subgraph STEP2["2. Structure-Aware Chunking (src/chunking.py)"]
        SPLIT_TYPE{"Content Type<br/>on PDF Page?"}
        PROSE_CHUNK["Speech Prose Chunker<br/>Splits on Numbered Paras<br/>300-450 Tokens | Page-Bounded"]
        TABLE_CHUNK["Annexure Table Linearizer<br/>Prepends Column Headers to Rows<br/>Sets is_table = True"]
        META_ATTACH["Metadata Enricher<br/>id, file_name, fiscal_year,<br/>pdf_page, part, section_heading"]

        SPLIT_TYPE -->|"Speech paragraphs"| PROSE_CHUNK
        SPLIT_TYPE -->|"Tax / Outlay tables"| TABLE_CHUNK
        PROSE_CHUNK -->|"Prose chunks"| META_ATTACH
        TABLE_CHUNK -->|"Table chunks"| META_ATTACH
    end

    subgraph STEP3["3. ONNX Embedding & Persistence (src/indexer.py)"]
        JSONL_OUT["Write Audit Artifact<br/>data/processed/chunks.jsonl"]
        ONNX_EMB["FastEmbed CPU Encoder<br/>BAAI/bge-small-en-v1.5 (ONNX)<br/>384-Dim Vectors | No PyTorch"]
        CHROMA_WRITE["ChromaDB PersistentClient<br/>Upserts IDs, Documents,<br/>Embeddings & Metadata<br/>data/chroma/"]

        ONNX_EMB -->|"384-d float vectors"| CHROMA_WRITE
    end

    START_OFF -->|"Open PDF binary"| FITZ
    PART_TAG -->|"Structured page objects"| SPLIT_TYPE
    META_ATTACH -->|"Save JSONL"| JSONL_OUT
    META_ATTACH -->|"Batch texts"| ONNX_EMB
```

### 2.2 Offline Pipeline Component Details

1. **Page-Exact PDF Extraction (`src/ingest.py` — `PyMuPDF`):**
   - Iterates over each PDF using `fitz.open(pdf_path)` and records `pdf_page = page.number + 1` (1-indexed physical PDF page) as the **immutable citation page number**.
   - Captures the printed header/footer number (`printed_page`) separately to account for the `+2` to `+4` page offset introduced by cover and Table of Contents pages across `bs202021.pdf`–`bs2025_26.pdf`.
   - Automatically drops blank separator pages (such as PDF pages `2, 4, 37` in `bs202223.pdf` and `2, 4` in `bs2023_24.pdf`, `bs2024_25(I).pdf`, and `bs2025_26.pdf`).
   - Normalizes legacy font-encoded rupee backticks (`` ` `` in older speeches) and broken hyphenations while preserving verbatim substrings required for exact quote verification.

2. **Page-Bounded, Structure-Aware Chunking (`src/chunking.py`):**
   - **Hard Page Boundary Rule:** Chunks never cross a physical PDF page boundary. Keeping every chunk strictly within a single `pdf_page` guarantees that every retrieved quote maps unambiguously to one verifiable PDF page number.
   - **Speech Prose:** Splits along numbered budget speech paragraphs (e.g., `23 (3).`, `156.`) and section headers into `300–450` token windows with a 1-sentence intra-page overlap.
   - **Annexure & Tax Slab Tables:** Uses PyMuPDF table detection (`page.find_tables()`) to serialize tabular rows (income tax slabs, customs duty revisions, ministry allocations) with their table title and column headers prepended so numeric rows never lose column context.

3. **Zero-PyTorch ONNX Embedding & Indexing (`src/indexer.py`):**
   - Generates 384-dimensional normalized embeddings locally via `FastEmbed` (`TextEmbedding(model_name="BAAI/bge-small-en-v1.5")`) backed by `onnxruntime`.
   - Upserts vectors, raw chunk text, and deterministic IDs (`{file_stem}_p{pdf_page:03d}_c{chunk_idx:02d}`) into `chromadb.PersistentClient(path="data/chroma")` configured with cosine distance (`hnsw:space = "cosine"`).

---

## 3. Part 2: Online Retrieval & Generation Architecture

The **Online Pipeline** runs inside the stateless Streamlit web service on Render (512 MB RAM). At startup, `@st.cache_resource` initializes a single shared instance of the `FastEmbed` ONNX model and a read-only `ChromaDB` collection handle.

### 3.1 Online Request Lifecycle Flow

```mermaid
flowchart TD
    REQ["User Input in Streamlit UI<br/>Selected Persona + Natural Language Query<br/>Optional: Compare Mode Toggle"]

    subgraph G1["1. Pre-Retrieval Input Guardrails (src/guardrails.py)"]
        INJ_CHK{"Prompt Injection or<br/>Rule Override?"}
        DOM_CHK{"About Indian<br/>Union Budget?"}
        ADV_CHK{"Personal Tax Calculation,<br/>Investment or Legal Advice?"}
        DECLINE["Guardrail Refusal Card<br/>Neutral Explanation + Official Portal Links<br/>indiabudget.gov.in | incometax.gov.in"]

        INJ_CHK -->|"Detected"| DECLINE
        INJ_CHK -->|"Clean"| DOM_CHK
        DOM_CHK -->|"Off-topic"| DECLINE
        DOM_CHK -->|"In-domain"| ADV_CHK
        ADV_CHK -->|"Advice requested"| DECLINE
    end

    subgraph R1["2. Persona-Aware Retrieval (src/retriever.py)"]
        EXPAND["Persona Query Augmentation<br/>Injects Persona Domain Keywords<br/>e.g. Farmer: KCC, irrigation, MSP"]
        Q_EMB["FastEmbed Query Encoder<br/>BAAI/bge-small-en-v1.5 (Cached ONNX)"]
        V_SEARCH["ChromaDB Local Query<br/>Top-K Cosine Similarity Lookup<br/>Returns Chunks + PDF Page Metadata"]
        COV_GATE{"Max Similarity At or Above<br/>Coverage Threshold?"}
        NO_CONT["Out-of-Coverage Fallback<br/>'Sorry I am unable to get the content for this'<br/>+ 3 Closer Budget Questions"]

        EXPAND -->|"Augmented query"| Q_EMB
        Q_EMB -->|"384-d query vector"| V_SEARCH
        V_SEARCH -->|"Scored chunks"| COV_GATE
        COV_GATE -->|"Below threshold"| NO_CONT
    end

    subgraph L1["3. Grounded Generation & Failover (src/generator.py)"]
        PROMPT["Closed-World Prompt Builder<br/>Persona Context + Numbered Evidence Chunks<br/>Enforces JSON Output Schema"]
        GEMINI["Primary LLM: Google Gemini Free Tier<br/>gemini-2.5-flash / gemini-2.0-flash<br/>Structured JSON Response"]
        LLM_OK{"HTTP 200 &<br/>Valid Response?"}
        GROQ["Fallback LLM: Groq Free Tier<br/>Llama-3.3-70B / Llama-3.1-8B<br/>Structured JSON Response"]

        PROMPT -->|"System + Evidence prompt"| GEMINI
        GEMINI -->|"Check status"| LLM_OK
        LLM_OK -->|"429 / Timeout / Error"| GROQ
    end

    subgraph V1["4. Post-Generation Verification & UI Render"]
        VERIFY["Citation & Hallucination Verifier<br/>Checks file_name & pdf_page in Retrieved Set<br/>Validates Quote Grounding & Max 5 Points"]
        JARGON["Jargon Buster Matcher<br/>Detects Fiscal Terms in Answer<br/>src/jargon.py"]
        RENDER["Flat Bento UI Cards<br/>Summary + Max 5 Cited Points + Evidence Cards<br/>'What this means for you' + Jargon Card"]

        VERIFY -->|"Verified payload"| JARGON
        JARGON -->|"Enriched response"| RENDER
    end

    REQ -->|"Submit"| INJ_CHK
    ADV_CHK -->|"Educational budget query"| EXPAND
    COV_GATE -->|"Sufficient evidence"| PROMPT
    LLM_OK -->|"Success"| VERIFY
    GROQ -->|"Fallback JSON"| VERIFY
```

### 3.2 Compare Mode Architecture (Conventional RAG vs. Persona-Aware RAG)

When the user activates **Compare Mode** in the Bento UI, the online pipeline executes two retrieval-and-generation branches side by side to demonstrate how persona-driven retrieval surfaces materially different budget provisions—not just different phrasing.

```mermaid
flowchart LR
    INPUT["User Question + Active Persona<br/>e.g. Persona: Senior Citizen<br/>Query: 'What tax relief is available?'"]

    subgraph CONV["Branch A: Conventional RAG"]
        RAW_Q["Unmodified Query Only<br/>'What tax relief is available?'"]
        CHROMA_A["ChromaDB Top-K Search<br/>Generic Tax Chunks"]
        GEN_A["Generic Neutral Prompt<br/>Gemini / Groq Free Tier"]
        OUT_A["Conventional Answer Card<br/>Broad Slabs & Corporate/General Tax<br/>With Page Citations"]

        RAW_Q -->|"Embed raw query"| CHROMA_A
        CHROMA_A -->|"Generic chunks"| GEN_A
        GEN_A -->|"Verified JSON"| OUT_A
    end

    subgraph PERS["Branch B: Persona-Aware RAG"]
        AUG_Q["Persona-Enriched Retrieval Query<br/>Query + 'senior citizen pension 75 years<br/>194A interest TDS SCSS NSS'"]
        CHROMA_B["ChromaDB Top-K Search<br/>Persona-Targeted Chunks"]
        GEN_B["Persona-Aware Grounded Prompt<br/>Gemini / Groq Free Tier"]
        OUT_B["Persona-Aware Answer Card<br/>194A ₹1L TDS Limit, 75+ ITR Exemption,<br/>SCSS ₹30L + 'What this means for you'"]

        AUG_Q -->|"Embed enriched query"| CHROMA_B
        CHROMA_B -->|"Persona-specific chunks"| GEN_B
        GEN_B -->|"Verified JSON"| OUT_B
    end

    INPUT -->|"Baseline path"| RAW_Q
    INPUT -->|"Persona path"| AUG_Q
```

### 3.3 Online Pipeline Component Details

1. **Pre-Retrieval Guardrails (`src/guardrails.py`):**
   - **Prompt-Injection Filter:** Rejects instruction-override patterns (*"ignore previous rules"*, *"pretend the budget says"*, *"act as a tax advisor"*).
   - **Domain & Advice Filter:** Declines non-Union Budget topics and refuses personal tax calculations, investment recommendations, or legal advice, pointing users to official portals (`indiabudget.gov.in`, `incometax.gov.in`).
   - Runs deterministically using fast regex/keyword rules (`< 15 ms`) before spending embedding or LLM quota.

2. **Persona-Aware Retrieval (`src/retriever.py`):**
   - Maintains a curated retrieval expansion map for all **6 personas** (*Farmer, Student, Salaried Employee, Senior Citizen, MSME Owner, Women Entrepreneur*).
   - Combines the user's natural-language question with persona-specific budget anchors during vector retrieval (and optional metadata filtering by `fiscal_year` when a user asks about a specific budget year such as *2025–26*).
   - **Coverage Gate:** Evaluates cosine similarity of retrieved chunks.
     - **No Coverage:** Immediately returns `"Sorry I am unable to get the content for this"` along with **3 closer questions** sampled from verified high-coverage topics for that persona.
     - **Partial Coverage:** Passes retrieved chunks to the generator with instructions to populate `unanswered_part` explicitly identifying which sub-question is absent from the loaded PDFs.

3. **Grounded Generation & Free-Tier Failover (`src/generator.py`):**
   - Uses **Google Gemini Free Tier** (`gemini-2.5-flash` / `gemini-2.0-flash`) with `response_mime_type="application/json"` for deterministic schema adherence.
   - Automatically fails over to **Groq Free Tier** (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`) with JSON mode if Gemini returns `429 Too Many Requests`, `5xx`, or exceeds a `3.5s` timeout.
   - Secrets (`GEMINI_API_KEY`, `GROQ_API_KEY`) are read exclusively from `.env` locally (`python-dotenv`) and Render environment variables in production.

4. **Post-Generation Citation & Quote Verifier (`src/guardrails.py`):**
   - Validates that every `key_points[i]` item contains:
     - `document_name` matching one of the retrieved chunk `file_name` values.
     - `page_number` matching the exact 1-indexed `pdf_page` of that retrieved chunk.
     - `evidence_quote` present in (or high-overlap normalized substring of) the retrieved chunk text on that page.
     - `confidence_label` strictly in `{"Supported", "Partly supported"}`.
   - Strips or downgrades any unverified point; if zero verified points survive, falls back cleanly to `"Sorry I am unable to get the content for this"` + 3 suggested questions.

5. **Flat Design + Bento UI (`app.py` — `Streamlit`):**
   - Custom CSS enforces **Flat Design** (solid 2D surfaces, crisp `1px`/`2px` borders, zero `box-shadow`, zero `linear-gradient`, zero CSS transitions/animations) arranged in a **Bento Grid**:
     - **Top Row:** Header + **6 Persona Cards** + **"Top 3 for you" Budget Impact Card**.
     - **Query Row:** **4 Persona Example Questions** + **Chat Input Box** + **Compare Mode Toggle**.
     - **Results Grid:** **Answer Card** (Summary, ≤5 Key Points, Partial-Coverage Notice, *"What this means for you"*) + **Evidence Cards** (Document Name, PDF Page, Verbatim Quote, Confidence Badge) + **Jargon Buster Card**.
     - **Footer:** *"Answers are generated from official Union Budget documents. This is an educational tool, not financial or tax advice."*

---

## 4. Resource Budgets (Free-Tier Hosting & Performance)

### 4.1 Render Free Web Service Memory Budget (512 MB RAM Limit)

| Runtime Component | Estimated Peak RAM | Optimization Strategy |
|---|---:|---|
| Python 3.11 Interpreter + Streamlit Server | ~110 MB | Stateless UI; no server-side chat history or session database |
| `FastEmbed` + `onnxruntime` (`bge-small-en-v1.5`) | ~125 MB | Singleton `@st.cache_resource`; **no PyTorch** (saves >600 MB RAM) |
| `ChromaDB` Embedded Reader (`data/chroma/`) | ~65 MB | Pre-built offline index (~1,200–1,600 chunks across 325 pages) |
| HTTP Clients (`google-genai` / `groq`) & JSON Buffers | ~25 MB | Lightweight REST clients; PDF binaries never loaded in online path |
| **Total Estimated Peak RSS** | **~325 MB** | **~187 MB safety headroom below Render's 512 MB hard limit** |

### 4.2 Warm Request Latency Budget (< 5.0 Seconds Target)

| Pipeline Stage | Target Latency | Notes |
|---|---:|---|
| 1. Input Guardrails (Injection, Domain, Advice checks) | `< 15 ms` | Deterministic local rule evaluation |
| 2. Persona Query Expansion + ONNX Query Embedding | `20 – 45 ms` | Warm `FastEmbed` CPU inference for single short query |
| 3. Local ChromaDB Top-K Vector Search | `10 – 25 ms` | In-process HNSW lookup on ~1.5k vectors |
| 4. LLM Structured JSON Generation (Gemini / Groq) | `1,200 – 2,800 ms` | Flash / Groq LPU inference with bounded Top-K context |
| 5. Post-Generation Citation Verification + Jargon Match | `< 20 ms` | Local substring & metadata verification |
| **Total End-to-End Warm Response Time** | **`~1.3 – 2.9 s`** | **Well within the `< 5 seconds` acceptance criterion** |
