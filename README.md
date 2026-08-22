# Smart Self-Correcting AI QA System — CRAG + Self-RAG

A full-stack question-answering system that combines **Corrective RAG (CRAG)**
and **Self-RAG** as a deterministic **LangGraph** state machine, served by a
**FastAPI** backend and a **Next.js** chat UI.

```
┌────────────┐   retrieve    ┌──────────┐   yes    ┌──────────────────┐
│  FAISS     │──────────────▶│  Grade   │─────────▶│  Generate Answer  │
│  vectors   │               │ Relevance│          └─────────┬─────────┘
└────────────┘               └────┬─────┘                    │
                                   │ no                       ▼
                                   ▼                 ┌───────────────────┐
                          ┌─────────────────┐        │ Self-RAG Reflection│
                          │  Rewrite Query   │        │  • groundedness    │
                          └────────┬─────────┘        │  • answer quality  │
                                   ▼                  └─────┬──────────┬──┘
                          ┌─────────────────┐          pass │          │ fail
                          │  Tavily Web      │               ▼          ▼
                          │  Search Fallback │        ┌──────────┐  ┌─────────┐
                          └────────┬─────────┘        │  Final   │  │ Retry /  │
                                   └──────────────────▶│ Response │  │ Improve  │
                                     append to context  └──────────┘  └────┬────┘
                                                                            │
                                                              back to Generate Answer
```

## Stack

| Layer        | Tech                                                                 |
|--------------|-----------------------------------------------------------------------|
| Frontend     | Next.js 14 (App Router), TypeScript, Tailwind CSS, Lucide React       |
| Backend      | FastAPI, Pydantic, LangGraph, LangChain                              |
| Inference    | Groq `llama-3.3-70b-versatile` (default) or OpenAI `gpt-4o-mini`      |
| Vector store | FAISS + HuggingFace `all-MiniLM-L6-v2` (or OpenAI `text-embedding-3-small`) |
| Web fallback | Tavily Search API                                                     |
| Evaluation   | DeepEval — Faithfulness, Answer Relevancy, Contextual Precision       |

## Project layout

```
backend/
  config.py      # LLM_PROVIDER switch (Groq/OpenAI) + embeddings factory
  models.py      # Typed Pydantic request/response/state models
  retriever.py   # FAISS index load/create, ingest, retrieve
  nodes.py       # Every LangGraph node: grade, rewrite, search, generate, reflect
  graph.py       # StateGraph wiring: CRAG branch + Self-RAG reflection loop
  main.py        # FastAPI routes: /api/chat /api/ingest /api/evaluate /api/health
  requirements.txt
  .env.example

frontend/
  app/                     # Next.js App Router
  components/
    ChatInterface.tsx      # Main chat orchestration
    MessageBubble.tsx       # Markdown answers + expandable source citations
    ExecutionGraph.tsx      # Live pipeline status drawer
    IngestModal.tsx          # Document ingestion UI
  lib/
    api.ts                  # Typed fetch client for the FastAPI backend
    types.ts
```

## Running locally

### Quick start (recommended)

Two terminals, one command each:

```bash
# terminal 1
cd backend && ./start.sh        # Windows: start.bat
# add your GROQ_API_KEY / TAVILY_API_KEY to backend/.env after first run

# terminal 2
cd frontend && ./start.sh       # Windows: start.bat
```

The scripts create the venv / install npm packages / copy `.env` files
automatically on first run. Backend: `http://localhost:8000/docs`.
Frontend: `http://localhost:3000`.

### Manual setup

#### 1. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: set GROQ_API_KEY (or OPENAI_API_KEY + LLM_PROVIDER=openai) and TAVILY_API_KEY
uvicorn main:app --reload --port 8000
```

Backend runs at `http://localhost:8000`. Interactive docs at `/docs`.

#### 2. Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Frontend runs at `http://localhost:3000`.

## Switching LLM providers

Set in `backend/.env`:

```bash
LLM_PROVIDER=groq      # uses ChatGroq + GROQ_MODEL (default llama-3.3-70b-versatile)
# or
LLM_PROVIDER=openai    # uses ChatOpenAI + OPENAI_MODEL (default gpt-4o-mini)
```

No code changes required — `config.get_llm()` is the single factory used by
every node in `nodes.py`.

## API summary

| Route             | Method | Purpose                                                        |
|--------------------|--------|------------------------------------------------------------------|
| `/api/chat`        | POST   | Runs the full CRAG + Self-RAG graph, returns answer + trace steps |
| `/api/ingest`      | POST   | Chunk + embed + persist text or a file (.pdf/.txt/.md) into FAISS |
| `/api/evaluate`    | GET    | Runs DeepEval metrics against the last exchange (or `?query=&answer=`) |
| `/api/health`      | GET    | Reports active provider + web search availability                |

## Notes on the CRAG / Self-RAG loop

* **Grading** blends an LLM relevance judgment with the raw FAISS similarity
  score, so a single miscalibrated LLM call can't silently skip the web
  fallback.
* **CRAG loop** rewrites the query for search-engine phrasing, calls Tavily,
  and appends fresh results to the context (and best-effort persists them
  back into FAISS for future queries).
* **Self-RAG loop** runs two independent LLM checks — groundedness
  (hallucination detection against retrieved context) and answer quality
  (does it actually answer the question) — and regenerates the answer up to
  `MAX_SELF_RAG_RETRIES` times if either fails.
* Every node appends a `GraphStep` to the state, which the frontend renders
  live in the **Execution Trace** drawer.
