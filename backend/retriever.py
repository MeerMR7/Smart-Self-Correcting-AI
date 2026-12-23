"""
retriever.py
------------
FAISS vector store management: ingestion (chunk + embed + persist) and
retrieval, wrapped behind a small singleton-style manager so main.py and
nodes.py can share a single loaded index in memory.
"""

from __future__ import annotations

import os
import threading
import warnings
from typing import Optional

# Defer importing the text splitter until instance initialization to avoid
# pulling in heavy dependencies at module import time.

from config import get_embeddings, get_settings

# Seed docs are lightweight strings at module import time; actual
# `Document` instances are created lazily when initializing the index so we
# avoid importing or constructing heavy objects during module import.
_SEED_DOCS_RAW = [
    (
        "Corrective RAG (CRAG) is a retrieval-augmented generation strategy "
        "that grades retrieved documents for relevance before generation. "
        "If retrieved context is weak or irrelevant, CRAG triggers a query "
        "rewrite and a web search fallback (e.g. via Tavily) to refresh the "
        "context before the LLM generates an answer.",
        {"source": "seed:crag-overview"},
    ),
    (
        "Self-RAG extends RAG with a reflection loop: after an answer is "
        "generated, the system checks groundedness (is the answer supported "
        "by the retrieved context, i.e. not hallucinated?) and answer "
        "quality (does it actually address the user's question?). If either "
        "check fails, the system regenerates or improves the answer, up to "
        "a maximum number of retries.",
        {"source": "seed:self-rag-overview"},
    ),
    (
        "LangGraph models an LLM application as a directed graph of nodes "
        "and conditional edges over a shared state object, which makes it "
        "well suited for building deterministic, inspectable CRAG and "
        "Self-RAG pipelines with explicit branching logic.",
        {"source": "seed:langgraph-overview"},
    ),
]


class VectorStoreManager:
    """Lazily loads / creates a FAISS index and exposes retrieve + ingest."""

    def __init__(self) -> None:
        self._store: Optional[FAISS] = None
        self._lock = threading.RLock()
        self._settings = get_settings()
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------
    def _index_path(self) -> str:
        return self._settings.faiss_index_dir

    def _load_or_init(self) -> FAISS:
        if self._store is not None:
            return self._store

        # Delay importing FAISS and Document until we actually need them so
        # module import remains fast and the server can bind to its port.
        from langchain_community.vectorstores import FAISS
        from langchain_core.documents import Document

        embeddings = get_embeddings()
        path = self._index_path()

        if os.path.isdir(path) and os.path.exists(os.path.join(path, "index.faiss")):
            self._store = FAISS.load_local(
                path, embeddings, allow_dangerous_deserialization=True
            )
        else:
            # Bootstrap the index with seed documents; create Document
            # objects only now.
            docs = [Document(page_content=txt, metadata=meta) for txt, meta in _SEED_DOCS_RAW]
            self._store = FAISS.from_documents(docs, embeddings)
            os.makedirs(path, exist_ok=True)
            self._store.save_local(path)

        return self._store

    # ------------------------------------------------------------------
    def retrieve(self, query: str, k: Optional[int] = None) -> list[dict]:
        k = k or self._settings.retriever_top_k
        with self._lock:
            store = self._load_or_init()
            # Fetch extra candidates so soft-filtering doesn't starve results
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Relevance scores must be between 0 and 1",
                    category=UserWarning,
                )
                results = store.similarity_search_with_relevance_scores(query, k=k * 2)
        docs = []
        for doc, score in results:
            # Soft filter: exclude any persisted chunk that mentions ChatGPT
            content = doc.page_content or ""
            if "chatgpt" in content.lower():
                # skip this chunk to avoid surfacing references to ChatGPT
                continue
            clamped_score = max(0.0, min(1.0, float(score)))
            docs.append(
                {
                    "content": content,
                    "source": doc.metadata.get("source", "unknown"),
                    "score": clamped_score,
                    "origin": "vectorstore",
                }
            )
            if len(docs) >= k:
                break
        return docs

    # ------------------------------------------------------------------
    def ingest_text(self, text: str, source_name: str) -> tuple[int, int]:
        chunks = self._splitter.split_text(text)
        from langchain_core.documents import Document

        docs = [Document(page_content=chunk, metadata={"source": source_name}) for chunk in chunks]
        with self._lock:
            store = self._load_or_init()
            if docs:
                store.add_documents(docs)
                store.save_local(self._index_path())

            total_vectors = store.index.ntotal if store.index is not None else 0
        return len(docs), total_vectors

    # ------------------------------------------------------------------
    def add_web_results(self, web_docs: list[dict]) -> None:
        """Optionally persist fresh web-search context back into the index
        so future queries benefit from it too."""
        if not web_docs:
            return
        from langchain_core.documents import Document

        with self._lock:
            store = self._load_or_init()
            existing_sources = set()
            doc_dict = getattr(getattr(store, "docstore", None), "_dict", None)
            if isinstance(doc_dict, dict):
                existing_sources = {
                    (d.metadata or {}).get("source")
                    for d in doc_dict.values()
                    if hasattr(d, "metadata")
                }

            docs = [
                Document(
                    page_content=d["content"],
                    metadata={"source": d.get("source", "web")},
                )
                for d in web_docs
                if d.get("source", "web") not in existing_sources
            ]
            if docs:
                store.add_documents(docs)
                store.save_local(self._index_path())


vector_store_manager = VectorStoreManager()
