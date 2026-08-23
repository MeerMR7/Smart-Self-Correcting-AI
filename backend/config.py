"""
config.py
---------
Centralized configuration and provider factories.

This module is responsible for:
  * Loading environment variables
  * Instantiating the correct chat LLM (Groq or OpenAI) based on
    the LLM_PROVIDER env var, so the rest of the codebase never has
    to know or care which provider is active.
  * Instantiating the correct embeddings backend.
  * Exposing tunable pipeline parameters (thresholds, retries, top_k).
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


class Settings(BaseModel):
    # --- Provider selection -------------------------------------------------
    llm_provider: str = os.getenv("LLM_PROVIDER", "groq").lower()

    # --- Groq -----------------------------------------------------------
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # --- OpenAI ---------------------------------------------------------
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )

    # --- Embeddings -------------------------------------------------------
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()
    hf_embedding_model: str = os.getenv(
        "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # --- Tavily -----------------------------------------------------------
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    # --- FAISS --------------------------------------------------------------
    faiss_index_dir: str = os.getenv("FAISS_INDEX_DIR", "./faiss_index")

    # --- Pipeline tuning ----------------------------------------------------
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.5"))
    max_self_rag_retries: int = int(os.getenv("MAX_SELF_RAG_RETRIES", "2"))
    retriever_top_k: int = int(os.getenv("RETRIEVER_TOP_K", "4"))

    # --- CORS -----------------------------------------------------------
    frontend_origin: str = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_llm(temperature: float = 0.0):
    """
    Returns a chat model instance based on LLM_PROVIDER.
    Supports "groq" (ChatGroq, default) and "openai" (ChatOpenAI).
    """
    settings = get_settings()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set but LLM_PROVIDER=openai")

        return ChatOpenAI(
            model=settings.openai_model,
            temperature=temperature,
            api_key=settings.openai_api_key,
        )

    # default -> groq
    from langchain_groq import ChatGroq

    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set but LLM_PROVIDER=groq (default)")

    return ChatGroq(
        model=settings.groq_model,
        temperature=temperature,
        api_key=settings.groq_api_key,
    )


def get_embeddings():
    """
    Returns an embeddings instance. Defaults to a local HuggingFace
    sentence-transformers model (all-MiniLM-L6-v2), free & offline.
    Set EMBEDDING_PROVIDER=openai to use text-embedding-3-small instead.
    """
    settings = get_settings()
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set but EMBEDDING_PROVIDER=openai"
            )
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model, api_key=settings.openai_api_key
        )

    # If HF_API_TOKEN is set, prefer the remote HuggingFace Inference API
    # embeddings implementation which does not require loading heavy models
    # into local memory. This is useful for low-memory deployment targets.
    hf_token = os.getenv("HF_API_TOKEN", "")
    if hf_token:
        try:
            # Use the langchain_huggingface package which targets the
            # current HuggingFace inference endpoints (avoids the retired
            # api-inference.huggingface.co domain used by older helpers).
            from langchain_huggingface import HuggingFaceEndpointEmbeddings
        except Exception as exc:  # pragma: no cover - runtime import
            raise RuntimeError(
                "langchain_huggingface is not installed; please install the package (e.g. add 'langchain-huggingface' to requirements.txt)"
            ) from exc

        # Try a few possible parameter names for compatibility across
        # different versions of the wrapper.
        try:
            return HuggingFaceEndpointEmbeddings(
                model_name=settings.hf_embedding_model,
                huggingfacehub_api_token=hf_token,
            )
        except TypeError:
            try:
                return HuggingFaceEndpointEmbeddings(
                    model_name=settings.hf_embedding_model,
                    hf_hub_api_token=hf_token,
                )
            except TypeError:
                try:
                    return HuggingFaceEndpointEmbeddings(
                        model_name=settings.hf_embedding_model, api_key=hf_token
                    )
                except TypeError as exc:
                    raise RuntimeError(
                        "Failed to construct HuggingFaceEndpointEmbeddings; constructor signature mismatch"
                    ) from exc

    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.hf_embedding_model)
