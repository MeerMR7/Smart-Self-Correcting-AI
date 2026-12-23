# Deployment Guide — Smart Self-Correcting AI (CRAG + Self-RAG)

## Recommended Hosting Platforms

| Layer | Recommended Platform | Why |
|---|---|---|
| **Frontend** (`frontend/`) | **Vercel** | Native Next.js 14 App Router support, automatic HTTPS, global CDN, and zero-config builds. |
| **Backend** (`backend/`) | **Render** or **Railway** | Persistent Python 3.11 process for FastAPI + Uvicorn, supports SSE streaming (`/api/chat/stream`), and provides persistent disk for `faiss_index/` and `conversations.db`. *(Do not deploy the backend to Vercel Serverless Functions due to memory limits and serverless timeouts.)* |

---

## 1. Deploy the Backend (Render or Railway)

### Render (Web Service)
1. Go to [Render](https://render.com/) → **New +** → **Web Service** and connect the GitHub repo `MeerMR7/Smart-Self-Correcting-AI`.
2. Configure the service:
   - **Root Directory:** `backend`
   - **Runtime:** `Python 3` (uses `backend/runtime.txt` → `python-3.11.9`)
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
3. *(Optional, recommended)* Attach a **Persistent Disk** mounted at `/data` and set `FAISS_INDEX_DIR=/data/faiss_index` so ingested documents survive redeploys.
4. Add **Environment Variables**:
   - `LLM_PROVIDER` = `groq` *(or `openai`)*
   - `GROQ_API_KEY` = `<your-groq-api-key>`
   - `GROQ_MODEL` = `llama-3.3-70b-versatile`
   - `TAVILY_API_KEY` = `<your-tavily-api-key>`
   - `EMBEDDING_PROVIDER` = `huggingface` *(or `openai`)*
   - **Low-memory tip (512 MB instances):** Set `HF_API_TOKEN` = `<your-huggingface-token>` (or `EMBEDDING_PROVIDER=openai` + `OPENAI_API_KEY`) so the backend uses remote embeddings instead of loading PyTorch + `all-MiniLM-L6-v2` into local RAM.
   - `FRONTEND_ORIGIN` = `https://your-vercel-app.vercel.app` *(comma-separated if multiple origins)*
5. Deploy and verify `https://<your-backend-url>/api/health` returns `{"status": "ok", "llm_configured": true, ...}`.

### Railway (Alternative)
1. Create a new project in [Railway](https://railway.app/) from `MeerMR7/Smart-Self-Correcting-AI`.
2. Set **Root Directory** to `backend`, **Start Command** to `uvicorn main:app --host 0.0.0.0 --port $PORT`, and set the same environment variables listed above.

---

## 2. Deploy the Frontend (Vercel)

1. Go to [Vercel](https://vercel.com/) → **Add New Project** → import `MeerMR7/Smart-Self-Correcting-AI`.
2. Configure the project:
   - **Framework Preset:** `Next.js`
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build` *(default)*
   - **Install Command:** `npm install` *(default)*
3. Add **Environment Variable**:
   - `NEXT_PUBLIC_API_BASE_URL` = `https://<your-backend-url>` *(no trailing slash)*
4. Click **Deploy**.
5. Copy your live Vercel URL (e.g. `https://smart-self-correcting-ai.vercel.app`) and make sure it matches `FRONTEND_ORIGIN` on the backend.

---

## 3. Post-Deploy Verification

1. Open your Vercel URL and confirm the top-right status pill shows `groq` (and not `backend offline`).
2. Send a greeting (`hi`) to verify fast SSE streaming.
3. Ask a local RAG question (e.g. `"What is Corrective RAG?"`) and a web-fallback question (e.g. `"Who won the 2024 Nobel Prize in Physics?"`), then a follow-up question in the same chat to verify multi-turn context and sidebar auto-titling.
