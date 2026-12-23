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
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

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
    hf_api_token: str = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

    # --- Google Gemini (free embeddings option) -----------------------------
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    google_embedding_model: str = os.getenv(
        "GOOGLE_EMBEDDING_MODEL", "models/text-embedding-004"
    )

    # --- Tavily -----------------------------------------------------------
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    # --- HuggingFace remote inference (optional) ----------------------------
    hf_api_token: str = os.getenv("HF_API_TOKEN", "")

    # --- FAISS --------------------------------------------------------------
    faiss_index_dir: str = os.getenv("FAISS_INDEX_DIR", "./faiss_index")

    # --- Pipeline tuning ----------------------------------------------------
    relevance_threshold: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.5"))
    fast_grade_threshold: float = float(os.getenv("FAST_GRADE_THRESHOLD", "0.52"))
    max_self_rag_retries: int = int(os.getenv("MAX_SELF_RAG_RETRIES", "2"))
    retriever_top_k: int = int(os.getenv("RETRIEVER_TOP_K", "4"))
    tavily_search_depth: str = os.getenv("TAVILY_SEARCH_DEPTH", "basic")

    # --- CORS -----------------------------------------------------------
    frontend_origin: str = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")


@lru_cache
def get_settings() -> Settings:
    return Settings()


_PLACEHOLDER_PREFIXES = (
    "gsk_your_",
    "sk-your_",
    "tvly_your_",
    "your_",
)


def is_valid_api_key(value: str | None) -> bool:
    """Return True if an API key is non-empty and not an unedited template placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return not any(cleaned.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.0):
    """
    Returns a chat model instance based on LLM_PROVIDER.
    Supports "groq" (ChatGroq, default) and "openai" (ChatOpenAI).
    """
    settings = get_settings()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        if not is_valid_api_key(settings.openai_api_key):
            raise RuntimeError("OPENAI_API_KEY is not configured (or is still a placeholder) for LLM_PROVIDER=openai")

        return ChatOpenAI(
            model=settings.openai_model,
            temperature=temperature,
            api_key=settings.openai_api_key,
        )

    # default -> groq
    from langchain_groq import ChatGroq

    if not is_valid_api_key(settings.groq_api_key):
        raise RuntimeError("GROQ_API_KEY is not configured (or is still a placeholder) for LLM_PROVIDER=groq")

    return ChatGroq(
        model=settings.groq_model,
        temperature=temperature,
        api_key=settings.groq_api_key,
    )


def get_embeddings():
    """
    Returns an embeddings instance.

    - "openai": OpenAI's hosted embedding API (text-embedding-3-small).
      Very cheap (fractions of a cent for typical usage), requires
      OPENAI_API_KEY with a small amount of billing enabled. Most reliable
      option for deployment.
    - "google": Google's Gemini embeddings via AI Studio (text-embedding-004).
      Free tier, no credit card required. Requires a free GOOGLE_API_KEY
      from https://aistudio.google.com/apikey
    - "huggingface_api": HuggingFace's hosted Inference API. NOTE: as of
      2026 the old serverless api-inference.huggingface.co endpoint has
      been retired in favor of a new router-based "Inference Providers"
      system, so this path may not work without further updates -- kept
      here for reference/future fixing, not recommended currently.
    - "huggingface" (default): runs the model locally via sentence-transformers.
      No API key needed, fully offline, but requires torch to be installed
      and enough RAM to load it -- fine for local development, often too
      heavy for free-tier hosting.
    """
    settings = get_settings()

    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        if not is_valid_api_key(settings.openai_api_key):
            raise RuntimeError(
                "OPENAI_API_KEY is not configured (or is still a placeholder) for EMBEDDING_PROVIDER=openai"
            )
        return OpenAIEmbeddings(
            model=settings.openai_embedding_model, api_key=settings.openai_api_key
        )

    if settings.embedding_provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not settings.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set but EMBEDDING_PROVIDER=google. "
                "Get a free key at https://aistudio.google.com/apikey"
            )
        return GoogleGenerativeAIEmbeddings(
            model=settings.google_embedding_model,
            google_api_key=settings.google_api_key,
        )

    if settings.embedding_provider == "huggingface_api":
        from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings

        if not settings.hf_api_token:
            raise RuntimeError(
                "HUGGINGFACEHUB_API_TOKEN is not set but "
                "EMBEDDING_PROVIDER=huggingface_api. Get a free token at "
                "https://huggingface.co/settings/tokens"
            )
        return HuggingFaceInferenceAPIEmbeddings(
            api_key=settings.hf_api_token,
            model_name=settings.hf_embedding_model,
        )

    from langchain_community.embeddings import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.hf_embedding_model)
