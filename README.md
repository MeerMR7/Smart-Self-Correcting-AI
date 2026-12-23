# Smart Self-Correcting AI (CRAG + Self-RAG)

A full-stack, self-correcting Retrieval-Augmented Generation (RAG) question-answering system built with **LangGraph**, **FastAPI**, **FAISS**, **Next.js 14**, and **DeepEval**.

It combines **Corrective RAG (CRAG)** (automatic relevance grading, query rewriting, and live web-search fallback via Tavily) with **Self-RAG** (parallel hallucination/groundedness and answer-quality reflection with bounded regeneration), delivered over **token-by-token Server-Sent Events (SSE) streaming** with multi-turn conversation memory.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Pipeline Execution Flow](#pipeline-execution-flow)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [DeepEval Evaluation Framework](#deepeval-evaluation-framework)
- [Deployment](#deployment)
- [Running Tests](#running-tests)

---

## Key Features

- **Corrective RAG (CRAG)**:
  - Retrieves candidate chunks from a local **FAISS** vector store with scores clamped to `[0.0, 1.0]`.
  - Grades relevance using a fast-path similarity threshold (`FAST_GRADE_THRESHOLD`) or an LLM relevance grader.
  - When retrieved context is weak or empty, automatically rewrites the query (resolving follow-up pronouns from chat history) and triggers a **Tavily** web search fallback, replacing irrelevant local chunks and deduplicating new web knowledge back into FAISS.
- **Self-RAG Reflection Loop**:
  - Runs **groundedness (hallucination detection)** and **answer quality** checks **in parallel** (`ThreadPoolExecutor`) after generation.
  - If either check fails, regenerates an improved answer using the prior draft and context, bounded by `MAX_SELF_RAG_RETRIES`.
  - Surfaces a `low-confidence answer` badge in the UI if retries are exhausted.
- **Real-Time Token Streaming (SSE)**:
  - `POST /api/chat/stream` streams live pipeline `step`, `sources`, `token`, `retry`, and `done` events to the Next.js frontend.
  - Background startup warmup preloads FAISS, embeddings, and cached LLM clients (`@lru_cache`) to minimize first-token latency.
- **Multi-Turn Conversations & Persistence**:
  - Persists threads and messages in **SQLite** (`backend/conversations.db`).
  - Automatically titles `"New Chat"` threads from the first question and feeds recent conversation history into retrieval, grading, rewriting, generation, and quality checks.
- **Document Ingestion**:
  - Upload `.pdf`, `.txt`, or `.md` files or paste raw text directly from the UI (`IngestModal`) to chunk, embed, and persist into FAISS.
- **Isolated DeepEval Evaluation Suite**:
  - Supports all 5 standard DeepEval RAG metrics + 2 custom `GEval` metrics (`CRAG Correction Effectiveness` and `Self-RAG Reflection Effectiveness`), single and bounded-parallel batch evaluation over a 30-case JSONL dataset, initial-vs-final answer comparison, and JSON report export—completely isolated from normal chat inference.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend — Next.js 14 (App Router)"]
        UI["ChatInterface.tsx\n(Sidebar · Composer · Status Pill)"]
        Msg["MessageBubble.tsx\n(Markdown · Badges · Sources)"]
        Trace["ExecutionGraph.tsx\n(Live Trace Drawer)"]
        Modal["IngestModal.tsx\n(Text / PDF / MD Upload)"]
        API["lib/api.ts\n(REST + SSE ReadableStream Client)"]
        UI --> Msg
        UI --> Trace
        UI --> Modal
        UI --> API
    end

    subgraph Server["Backend — FastAPI (main.py)"]
        Routes["/api/chat · /api/chat/stream\n/api/conversations · /api/ingest\n/api/health · /api/evaluate*"]
        Warmup["Lifespan Startup Warmup\n(FAISS + Embeddings + LLM Cache)"]
        SQLite[("SQLite\nconversations.db")]
        FAISS[("FAISS Vector Store\nfaiss_index/")]
    end

    subgraph Pipeline["LangGraph CRAG + Self-RAG Pipeline (graph.py & nodes.py)"]
        Greet{"Greeting\nFast-Path?"}
        Retrieve["1. Retrieve\n(FAISS top-k)"]
        Grade{"2. Grade Relevance\n(Fast-Path / LLM)"}
        Rewrite["3. Rewrite Query\n(History-aware)"]
        Web["4. Tavily Web Search\n(Replace Context)"]
        Gen["5. Generate / Stream\nAnswer"]
        Reflect["6. Parallel Self-RAG\nGroundedness + Quality"]
        Retry{"Passed or\nMax Retries?"}

        Greet -- Yes --> Direct["Direct Welcome Stream"]
        Greet -- No --> Retrieve
        Retrieve --> Grade
        Grade -- Relevant --> Gen
        Grade -- Irrelevant --> Rewrite --> Web --> Gen
        Gen --> Reflect --> Retry
        Retry -- Retry --> Gen
        Retry -- Done --> Final["Final Answer + Trace"]
    end

    subgraph Eval["Isolated Evaluation (backend/evaluation/)"]
        DeepEval["DeepEval Metrics + GEval\n(Single · Batch · Initial vs Final)"]
        Dataset[("dataset.jsonl\n30 Test Cases")]
        Reports[("reports/*.json")]
        Dataset --> DeepEval --> Reports
    end

    API <-->|HTTP / SSE| Routes
    Routes <--> SQLite
    Routes --> Warmup
    Routes --> Greet
    Retrieve <--> FAISS
    Web -->|Persist New URLs| FAISS
    Routes -.->|Opt-in Only| DeepEval
```

---

## Pipeline Execution Flow

1. **Greeting Fast-Path**: Short greetings (e.g., `hi`, `hello`) bypass the RAG pipeline and stream an immediate welcome response while persisting to SQLite if a `thread_id` is active.
2. **Vector Retrieval (`retrieve_node`)**: Queries FAISS (`k * 2` candidates before soft-filtering, returning top `RETRIEVER_TOP_K` results with scores clamped to `[0.0, 1.0]`). For short follow-up questions, combines the previous user turn with the current query.
3. **Relevance Grading (`grade_documents_node`)**:
   - If `top_score >= FAST_GRADE_THRESHOLD` (default `0.52`), immediately approves context without an LLM call.
   - Otherwise, uses the configured LLM to grade relevance (`"yes"` / `"no"`).
4. **CRAG Web Fallback (`rewrite_query_node` → `web_search_node`)**:
   - Triggered when local documents are missing or graded `"no"`.
   - Rewrites the question into a focused search query (using conversation history if present), queries **Tavily** (`search_depth=basic`, `max_results=3`), replaces irrelevant local chunks with the web results, and deduplicates/persists new URLs into FAISS.
5. **Answer Generation (`generate_answer_node` / `stream_generate_answer`)**:
   - Streams tokens directly to the frontend as they arrive from Groq or OpenAI.
6. **Parallel Self-RAG Reflection (`run_parallel_reflection`)**:
   - Runs `check_groundedness_node` and `check_answer_quality_node` concurrently via `ThreadPoolExecutor(max_workers=2)`.
   - Degrades gracefully to a `"warning"` step if a reflection judge call fails transiently, preserving the streamed answer.
   - If either check returns `"no"` and `retry_count < MAX_SELF_RAG_RETRIES`, increments `retry_count` and regenerates.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Frontend** | Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Lucide Icons, `react-markdown` + `remark-gfm` |
| **Backend** | FastAPI, Uvicorn, Pydantic v2, LangGraph, LangChain |
| **LLM Inference** | Groq (`llama-3.3-70b-versatile` default) or OpenAI (`gpt-4o-mini`) |
| **Vector Store & Embeddings** | FAISS (`faiss-cpu`) + HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local default), Google Gemini (`text-embedding-004`), or OpenAI (`text-embedding-3-small`) |
| **Web Search Fallback** | Tavily Search API (`tavily-python`) |
| **Persistence** | SQLite (`conversations.db`) + local FAISS index (`faiss_index/`) |
| **Evaluation** | DeepEval `1.4.9` (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualRelevancyMetric`, `ContextualPrecisionMetric`, `ContextualRecallMetric`, `GEval`) |

---

## Project Structure

```text
crag-self-rag-system/
├── backend/
│   ├── evaluation/                # Isolated DeepEval evaluation package
│   │   ├── __init__.py
│   │   ├── config.py              # Independent EvalSettings & cached judge adapter
│   │   ├── custom_metrics.py      # GEval: CRAG Correction & Self-RAG Reflection
│   │   ├── dataset.jsonl          # 30 curated test cases across 7 categories
│   │   ├── dataset.py             # JSONL loader & Pydantic schema
│   │   ├── evaluator.py           # Single, batch, and initial-vs-final engine
│   │   ├── metrics.py             # 5 standard DeepEval RAG metric builders
│   │   └── report.py              # Aggregate summary & JSON report exporter
│   ├── scripts/
│   │   └── remove_chatgpt_from_faiss.py
│   ├── tests/
│   │   └── test_evaluation.py     # Unit, concurrency, and regression tests
│   ├── config.py                  # Settings, API key validation, LLM & embedding factories
│   ├── graph.py                   # LangGraph StateGraph + SSE stream runner
│   ├── main.py                    # FastAPI app, CORS, lifespan warmup, REST & SSE routes
│   ├── models.py                  # Pydantic request/response & GraphState models
│   ├── nodes.py                   # Retrieval, grading, rewrite, Tavily, generation, reflection
│   ├── retriever.py               # Thread-safe FAISS VectorStoreManager
│   ├── storage.py                 # SQLite CRUD for conversations and messages
│   ├── requirements.txt
│   ├── runtime.txt                # Python 3.11.9
│   ├── .env.example
│   ├── start.bat / start.sh       # One-command backend startup
├── frontend/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   ├── ChatInterface.tsx      # Main chat UI, sidebar, SSE consumer, abort handling
│   │   ├── ExecutionGraph.tsx     # Live Execution Trace drawer
│   │   ├── IngestModal.tsx        # Text & file (.pdf, .txt, .md) ingestion modal
│   │   └── MessageBubble.tsx      # Markdown rendering, badges, expandable sources
│   ├── lib/
│   │   ├── api.ts                 # Typed REST + SSE fetch client
│   │   └── types.ts               # Shared TypeScript interfaces
│   ├── .env.local.example
│   ├── next.config.js
│   ├── package.json
│   ├── tailwind.config.ts
│   └── start.bat / start.sh       # One-command frontend startup
├── BUGS.md                        # Documented bug audit & fixes
├── DEPLOY.md                      # Vercel + Render/Railway deployment guide
└── README.md
```

---

## Getting Started

### Quick Start (Recommended)

Run the backend and frontend in two separate terminals:

**Windows:**
```bat
:: Terminal 1 (Backend)
cd backend
start.bat

:: Terminal 2 (Frontend)
cd frontend
start.bat
```

**macOS / Linux:**
```bash
# Terminal 1 (Backend)
cd backend && ./start.sh

# Terminal 2 (Frontend)
cd frontend && ./start.sh
```

> On first run, the startup scripts automatically create `backend/.venv`, install Python & npm dependencies, and copy `.env.example` → `backend/.env` and `.env.local.example` → `frontend/.env.local`. Edit `backend/.env` to add your real `GROQ_API_KEY` (or `OPENAI_API_KEY`) and `TAVILY_API_KEY`.

- **Frontend UI:** `http://localhost:3000`
- **Backend API:** `http://localhost:8000`
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`

### Manual Setup

<details>
<summary>Manual backend & frontend setup instructions</summary>

1. **Backend**
   ```bash
   cd backend
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Frontend**
   ```bash
   cd frontend
   npm install
   cp .env.local.example .env.local
   npm run dev
   ```

</details>

---

## Environment Variables

### Backend (`backend/.env`)

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Chat LLM provider: `groq` or `openai` |
| `GROQ_API_KEY` | — | Groq API key (when `LLM_PROVIDER=groq`) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `OPENAI_API_KEY` | — | OpenAI API key (when `LLM_PROVIDER=openai` or `EMBEDDING_PROVIDER=openai`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (local), `google`, `openai`, or `huggingface_api` |
| `HF_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `TAVILY_API_KEY` | — | Tavily API key for CRAG web search fallback |
| `TAVILY_SEARCH_DEPTH` | `basic` | Tavily search depth (`basic` or `advanced`) |
| `FAISS_INDEX_DIR` | `./faiss_index` | Local directory for persisted FAISS index |
| `FAST_GRADE_THRESHOLD` | `0.52` | FAISS top score threshold to skip LLM grading |
| `MAX_SELF_RAG_RETRIES` | `2` | Max Self-RAG regeneration attempts |
| `RETRIEVER_TOP_K` | `4` | Number of chunks retrieved from FAISS |
| `FRONTEND_ORIGIN` | `http://localhost:3000` | Allowed CORS origin(s), comma-separated |
| `DEEPEVAL_MODEL_PROVIDER` | *(auto)* | Independent judge provider (`openai` or `groq`) |
| `DEEPEVAL_MODEL` | *(auto)* | Independent DeepEval judge model |
| `DEEPEVAL_API_KEY` | *(auto)* | Independent API key for DeepEval judge |
| `DEEPEVAL_THRESHOLD` | `0.5` | Pass/fail threshold for DeepEval metrics |
| `DEEPEVAL_MAX_WORKERS` | `4` | Bounded worker pool size for batch evaluation |

### Frontend (`frontend/.env.local`)

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | `http://localhost:8000` | Base URL of the FastAPI backend |

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | `GET` | Liveness, active LLM/embedding provider, `llm_configured`, and web search status |
| `/api/chat` | `POST` | Synchronous CRAG + Self-RAG pipeline (`{ query, thread_id? }`) |
| `/api/chat/stream` | `POST` | SSE streaming pipeline emitting `step`, `sources`, `token`, `retry`, `done`, `error` |
| `/api/conversations` | `GET` / `POST` | List all conversations or create a new thread (`{ title? }`) |
| `/api/conversations/{id}` | `GET` / `DELETE` | Fetch messages for a thread or delete a conversation (`404` if missing) |
| `/api/ingest` | `POST` | Multipart upload (`text`, `source_name`, `file`) for `.pdf`, `.txt`, `.md` into FAISS |
| `/api/evaluate` | `GET` / `POST` | Run DeepEval metrics on explicit inputs (or last exchange for `GET`) |
| `/api/evaluate/batch` | `POST` | Run bounded-parallel DeepEval batch evaluation on `dataset.jsonl` and export JSON report |

---

## DeepEval Evaluation Framework

Evaluation is completely **opt-in and isolated** from normal chat/streaming inference:

- **Standard RAG Metrics**:
  1. `FaithfulnessMetric` — detects hallucinations against `retrieval_context`.
  2. `AnswerRelevancyMetric` — checks whether the answer addresses `input`.
  3. `ContextualRelevancyMetric` — evaluates relevance of retrieved chunks.
  4. `ContextualPrecisionMetric` — evaluates retrieval ranking (only when `expected_output` is provided).
  5. `ContextualRecallMetric` — evaluates retrieval coverage (only when `expected_output` is provided).
- **Custom `GEval` Metrics**:
  6. **CRAG Correction Effectiveness** — evaluates grading, query rewriting, web fallback appropriateness, and context improvement.
  7. **Self-RAG Reflection Effectiveness** — evaluates groundedness, answer-quality decisions, regeneration improvement, and retry bounds.
- **Initial vs. Final Comparison**: `compare_initial_vs_final()` measures `Faithfulness` and `AnswerRelevancy` on both `initial_answer` and `final_answer` under identical conditions and computes score deltas.
- **Dataset**: 30 curated test cases in [backend/evaluation/dataset.jsonl](backend/evaluation/dataset.jsonl) covering `relevant_retrieval`, `irrelevant_retrieval`, `empty_context`, `hallucination_prone`, `web_fallback`, `no_web_fallback`, and `answer_relevance`.

---

## Deployment

See [DEPLOY.md](DEPLOY.md) for step-by-step deployment instructions:
- **Frontend (`frontend/`)**: Deploy on **Vercel**.
- **Backend (`backend/`)**: Deploy on **Render** or **Railway** (persistent Python 3.11 process with SSE streaming and disk storage for `faiss_index/` and `conversations.db`).

---

## Running Tests

```bash
cd backend
# Windows: .venv\Scripts\python.exe tests/test_evaluation.py -v
# macOS/Linux: .venv/bin/python tests/test_evaluation.py -v
```

Frontend type-check & production build:
```bash
cd frontend
npx tsc --noEmit && npm run build
```
