# Project Bug Report — CRAG + Self-RAG System

This document lists all bugs and backend–frontend connectivity issues identified across the `backend/` and `frontend/` codebases.

---

## 1. Backend–Frontend Connectivity Issues

1. **CORS blocks `http://127.0.0.1:3000` and alternate local origins (`backend/main.py`)**
   - `CORSMiddleware` only allows `[settings.frontend_origin, "http://localhost:3000", "https://smart-self-correcting-ai.vercel.app"]`.
   - Accessing the frontend via `http://127.0.0.1:3000` (or another local port such as `:3001`), or setting `FRONTEND_ORIGIN` with a trailing slash / comma-separated list, causes CORS preflight `OPTIONS` requests to fail with `400 Bad Request` and blocks all frontend `fetch()` calls.
2. **Backend startup binds only `127.0.0.1` (`backend/start.bat`, `backend/start.sh`)**
   - Running `uvicorn main:app --reload --port 8000` without `--host 0.0.0.0` binds only IPv4 loopback (`127.0.0.1`). On Windows, when `localhost` resolves to IPv6 `::1` or when accessed via `127.0.0.1`, connections can fail or stall.
3. **Frontend silently swallows backend connection errors (`frontend/components/ChatInterface.tsx`)**
   - `fetchHealth().catch(() => setHealth(null))` and `listConversations().catch(() => setConversations([]))` silently hide failures.
   - When the backend is down, unreachable, or blocked by CORS, no "Backend Disconnected" indicator or error banner is shown, and clicking **New Chat (`+`)** fails silently in `console.error`.
4. **Placeholder API keys treated as configured (`backend/config.py`, `backend/main.py`)**
   - `start.bat` / `start.sh` copy `.env.example` to `.env` with placeholder values like `gsk_your_groq_api_key_here`.
   - `/api/health` returns `"status": "ok"` even when the configured LLM provider's API key is missing or still a placeholder, and `get_llm()` only checks `if not settings.groq_api_key:`, leading to runtime 401 errors on `/api/chat`.

---

## 2. Backend Bugs

5. **`web_search_node` keeps irrelevant FAISS documents in `state.documents` (`backend/nodes.py`)**
   - When `grade_documents_node` grades local FAISS documents as `"no"` (irrelevant), `web_search_node` does `state.documents = state.documents + web_docs`.
   - The irrelevant local chunks remain in `state.documents`, polluting `generate_answer_node`, `check_groundedness_node`, and the `sources` returned to the frontend.
   - Additionally, if `web_docs` is empty (e.g., Tavily key missing or request fails), `generate_answer_node` runs with irrelevant or empty context without warning.
6. **Unvalidated LLM JSON outputs in Self-RAG nodes can crash LangGraph with `ValidationError` (`backend/nodes.py`)**
   - `check_groundedness_node` and `check_answer_quality_node` assign `parsed.get("grounded", "yes")` and `parsed.get("quality", "yes")` directly to `GraphState.groundedness` / `GraphState.answer_quality` (which are typed `Literal["yes", "no"]`) without normalizing case (e.g. `"Yes"`) or validating against `("yes", "no")`.
   - Similarly, `grade_documents_node` does not lowercase `llm_grade` before checking `in ("yes", "no")`.
7. **`_extract_json` fragility (`backend/nodes.py`)**
   - `_extract_json` assumes `text` is always a `str` and uses a greedy `re.search(r"\{.*\}", text, re.DOTALL)` fallback that can span across multiple JSON-like blocks.
8. **Greeting fast-path does not persist assistant reply (`backend/main.py`)**
   - In `/api/chat`, the user's message is saved to SQLite before `_GREETING_PATTERN` is checked, but the greeting branch returns early without saving `_GREETING_RESPONSE` to `storage.py`, leaving an orphaned user message in the conversation history.
9. **Thread-safety race condition in `VectorStoreManager` (`backend/retriever.py`)**
   - FastAPI runs synchronous routes (`/api/chat`) in a worker threadpool while `/api/ingest` mutates `VectorStoreManager._store` and writes `index.faiss` to disk without a lock. Concurrent requests can race on `_load_or_init()` and `save_local()`.
10. **Non-existent conversation IDs return `200 OK` (`backend/main.py`, `backend/storage.py`)**
    - `GET /api/conversations/{id}` and `DELETE /api/conversations/{id}` succeed with `200 OK` even when `id` does not exist.
11. **`/api/ingest` unhandled PDF/text concatenation issues (`backend/main.py`)**
    - Corrupt or invalid PDFs raise an unhandled 500 error in `_extract_pdf_text` instead of a 400 error.
    - When both `text` and `file` are provided, `content += ...` concatenates them without a newline separator.
12. **Deprecated `datetime.utcnow()` in `backend/storage.py`**
    - `create_conversation` and `add_message` use `datetime.utcnow()`, which is deprecated in Python 3.12+.

---

## 3. Frontend Bugs

13. **Undefined Tailwind color tokens (`frontend/components/ChatInterface.tsx`, `frontend/tailwind.config.ts`)**
    - `ChatInterface.tsx` uses `text-base-100`, `text-base-200`, and `text-base-400`, which are not defined in `tailwind.config.ts` (`base` only defines `500`–`950`).
    - `ExecutionGraph.tsx` uses `bg-base-900/98`, which is not a valid Tailwind v3 opacity utility (missing `/[0.98]`), causing the drawer background to be transparent.
14. **`IngestModal` ignores `sourceName` when uploading a file & doesn't reset input (`frontend/components/IngestModal.tsx`, `frontend/lib/api.ts`)**
    - `ingestFile(file)` hardcodes `file.name` as `source_name` even if the user typed a custom `sourceName`.
    - After a successful upload, `sourceName` and `fileInputRef.current.value` are not cleared, preventing re-uploading the same file.
15. **Stale `ExecutionGraph` trace when switching or creating conversations (`frontend/components/ChatInterface.tsx`)**
    - `handleNewChat` and `handleSelectConversation` do not clear `liveSteps`, so the Execution Trace panel continues showing steps from a previous chat.
16. **First message without clicking "New Chat" is never persisted (`frontend/components/ChatInterface.tsx`)**
    - When `activeConversationId` is `null`, sending a message passes `thread_id = undefined`, so the conversation is not created or saved in SQLite.
17. **Execution Trace drawer defaults to open on mobile screens (`frontend/components/ChatInterface.tsx`)**
    - `traceOpen` initializes to `true`, which covers the entire viewport on screens smaller than `lg` on initial load.
18. **Minor UI text typos (`frontend/app/layout.tsx`, `frontend/components/ChatInterface.tsx`)**
    - `layout.tsx` title has `"Smart Self -Correcting AI"` (extra space) and `ChatInterface.tsx` header has `"(CRaG & Self-RAG)"` (inconsistent casing).

---

## 4. Runtime RAG & Responsive Layout Bugs (Discovered During Live Execution)

19. **Negative FAISS relevance scores & `UserWarning` (`backend/retriever.py`)**
    - `similarity_search_with_relevance_scores` can return negative scores (e.g. `-0.19`) for distant vectors, emitting `UserWarning: Relevance scores must be between 0 and 1` and displaying negative scores in source cards.
20. **Soft `"chatgpt"` filter in `retrieve()` can starve results to 0 (`backend/retriever.py`)**
    - Fetching only `k` documents before filtering out chunks containing `"chatgpt"` caused `retrieve()` to return `0` documents even when other valid documents existed in the index.
21. **Duplicate web URLs persisted on repeated searches (`backend/retriever.py`)**
    - `add_web_results()` appended web documents without checking whether the `source` URL was already in the FAISS docstore.
22. **Chats sidebar inaccessible on mobile/tablet viewports (`frontend/components/ChatInterface.tsx`)**
    - The left sidebar used `hidden ... lg:flex` with no mobile toggle button or slide-over drawer.
23. **Mobile header crowding & `h-screen` viewport clipping (`frontend/components/ChatInterface.tsx`)**
    - Long header title without `truncate` and `h-screen` without `h-dvh` could crowd narrow mobile headers or clip the composer behind mobile browser bars.
24. **No backdrop to dismiss mobile Execution Trace drawer (`frontend/components/ChatInterface.tsx`)**
    - Tapping outside the `ExecutionGraph` drawer on mobile did not close it.
25. **Missing `min-w-0` / `break-words` on assistant `MessageBubble` (`frontend/components/MessageBubble.tsx`)**
    - Long unbroken URLs or wide markdown content inside `max-w-[85%] w-full` could cause horizontal overflow.

---

## 5. Streaming & Conversation-Switching Bugs

26. **Switching chats mid-stream causes stale callbacks & false `"Pipeline failed"` errors (`frontend/components/ChatInterface.tsx`, `frontend/lib/api.ts`)**
    - `handleSelectConversation`, `handleNewChat`, and `handleDeleteConversation` did not abort in-flight `POST /api/chat/stream` requests or guard state updates with a request token. Switching away and back could leave `isSending=true`, mix steps/tokens across conversations, or trigger `"Pipeline failed"` on the reopened chat.
27. **Post-generation reflection error wipes out an already-streamed answer (`backend/nodes.py`, `frontend/components/ChatInterface.tsx`)**
    - If `run_parallel_reflection` raised an exception after tokens had already streamed, `/api/chat/stream` emitted `event: error` and `ChatInterface` replaced the entire streamed answer with `"⚠️ ..."`.
    - `run_parallel_reflection` now degrades reflection errors to `"warning"` steps, and `ChatInterface` preserves already-received tokens if a stream is interrupted.
28. **Noisy `UserWarning` in FAISS relevance search (`backend/retriever.py`)**
    - LangChain's `similarity_search_with_relevance_scores` logged full-document `UserWarning` tracebacks for out-of-range L2 scores before clamping.

---

## 6. Multi-Turn Follow-up & Sidebar Auto-Titling Bugs

29. **Follow-up questions in the same chat ignore conversation history (`backend/main.py`, `backend/graph.py`, `backend/nodes.py`, `backend/models.py`)**
    - `thread_id` was only used to save messages to SQLite; prior messages were never loaded or passed into `run_graph` / `run_graph_stream`. Follow-up questions (e.g., `"What did they win it for?"`) lacked context during retrieval, grading, query rewriting, generation, and quality checking.
30. **New chats stay permanently named `"New Chat"` in the sidebar (`backend/storage.py`, `backend/main.py`, `frontend/components/ChatInterface.tsx`)**
    - Clicking `+` created a `"New Chat"` thread, and sending the first question never updated the title in SQLite or the sidebar list.

---

## 7. Markdown Table Overflow & Short-Acknowledgment Fallback Bugs

31. **GFM Markdown tables overflow the assistant `MessageBubble` container (`frontend/components/MessageBubble.tsx`, `frontend/app/globals.css`)**
    - Wide Markdown tables rendered by `react-markdown` + `remark-gfm` had no horizontal scroll wrapper or table cell styles, causing tables to overflow outside the right border of the message bubble.
32. **Short conversational acknowledgments like `"AlRight"`, `"ok"`, `"thanks"` trigger unnecessary Tavily web search (`backend/main.py`)**
    - `_GREETING_PATTERN` only matched greetings (`hi`, `hello`, etc.), so conversational replies like `"AlRight"` fell through to FAISS + Tavily web search and returned unrelated company/web results. Added `_ACK_PATTERN` + `_conversational_fast_reply()` to handle short acknowledgments directly.
