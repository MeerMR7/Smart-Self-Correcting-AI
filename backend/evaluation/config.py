"""Independent configuration and cached judge model factory for DeepEval."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel

from config import get_settings, is_valid_api_key


class EvalSettings(BaseModel):
    """Evaluation-specific settings independent from inference defaults."""

    model_config = {"protected_namespaces": ()}

    model_provider: str = os.getenv("DEEPEVAL_MODEL_PROVIDER", "").strip().lower()
    model_name: str = os.getenv("DEEPEVAL_MODEL", "").strip()
    api_key: str = os.getenv("DEEPEVAL_API_KEY", "").strip()
    threshold: float = float(os.getenv("DEEPEVAL_THRESHOLD", "0.5"))
    max_workers: int = int(os.getenv("DEEPEVAL_MAX_WORKERS", "4"))


@lru_cache(maxsize=1)
def get_eval_settings() -> EvalSettings:
    return EvalSettings()


class LangChainDeepEvalJudge(DeepEvalBaseLLM):
    """Adapts a LangChain chat model (OpenAI or Groq) to DeepEvalBaseLLM."""

    def __init__(self, chat_model: object, model_label: str) -> None:
        self._chat_model = chat_model
        self._model_label = model_label

    def load_model(self) -> object:
        return self._chat_model

    def generate(self, prompt: str, schema: Optional[type] = None) -> str:
        from langchain_core.messages import HumanMessage

        if schema is not None and hasattr(self._chat_model, "with_structured_output"):
            try:
                structured = self._chat_model.with_structured_output(schema)
                result = structured.invoke([HumanMessage(content=prompt)])
                if hasattr(result, "model_dump_json"):
                    return result.model_dump_json()
                return str(result)
            except Exception:
                pass
        response = self._chat_model.invoke([HumanMessage(content=prompt)])
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    async def a_generate(self, prompt: str, schema: Optional[type] = None) -> str:
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return self._model_label


def _resolve_provider_and_credentials() -> tuple[str, str, str]:
    eval_cfg = get_eval_settings()
    app_cfg = get_settings()

    provider = eval_cfg.model_provider
    if not provider:
        # Prefer OpenAI when configured because DeepEval's prompts are tuned for it,
        # otherwise fall back to the app's configured provider.
        if is_valid_api_key(app_cfg.openai_api_key):
            provider = "openai"
        else:
            provider = app_cfg.llm_provider

    if provider == "openai":
        api_key = eval_cfg.api_key or app_cfg.openai_api_key
        model_name = eval_cfg.model_name or app_cfg.openai_model or "gpt-4o-mini"
        return provider, model_name, api_key

    if provider == "groq":
        api_key = eval_cfg.api_key or app_cfg.groq_api_key
        model_name = eval_cfg.model_name or app_cfg.groq_model or "llama-3.3-70b-versatile"
        return provider, model_name, api_key

    raise RuntimeError(
        f"Unsupported DEEPEVAL_MODEL_PROVIDER '{provider}'. Supported: 'openai', 'groq'."
    )


@lru_cache(maxsize=1)
def get_eval_judge() -> DeepEvalBaseLLM:
    """Return a cached DeepEval judge model instance."""
    provider, model_name, api_key = _resolve_provider_and_credentials()

    if not is_valid_api_key(api_key):
        raise RuntimeError(
            f"Evaluation API key is not configured for provider '{provider}'. "
            "Set DEEPEVAL_API_KEY (or the corresponding provider API key)."
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        chat_model = ChatOpenAI(model=model_name, temperature=0.0, api_key=api_key)
        return LangChainDeepEvalJudge(chat_model, f"openai:{model_name}")

    from langchain_groq import ChatGroq

    chat_model = ChatGroq(model=model_name, temperature=0.0, api_key=api_key)
    return LangChainDeepEvalJudge(chat_model, f"groq:{model_name}")
