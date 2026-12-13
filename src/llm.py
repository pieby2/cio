"""LLM factory helpers supporting Google Gemini (default when key set) and OpenAI with fallback."""

from __future__ import annotations

import os
from typing import Any, TypeVar
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src import config

T = TypeVar("T", bound=BaseModel)


def _resolve_provider() -> str:
    provider = (os.getenv("LLM_PROVIDER") or config.LLM_PROVIDER or "auto").strip().lower()
    if provider in ("gemini", "google"):
        return "gemini"
    if provider == "openai":
        return "openai"
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "gemini"


def _gemini_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def get_fast_llm(temperature: float = 0.0) -> Any:
    """Return the fast/economical model for batch extraction and tool routing."""
    if _resolve_provider() == "gemini":
        model_name = os.getenv("GEMINI_FAST_MODEL", config.GEMINI_FAST_MODEL)
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            api_key=_gemini_api_key(),
            timeout=45,
            max_retries=2,
        )
    model_name = os.getenv("OPENAI_FAST_MODEL", config.OPENAI_FAST_MODEL)
    return ChatOpenAI(model=model_name, temperature=temperature, timeout=45, max_retries=2)


def get_strong_llm(temperature: float = 0.0) -> Any:
    """Return the high-reasoning model for intake, planning, and final brief synthesis."""
    if _resolve_provider() == "gemini":
        model_name = os.getenv("GEMINI_STRONG_MODEL", config.GEMINI_STRONG_MODEL)
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            api_key=_gemini_api_key(),
            timeout=60,
            max_retries=2,
        )
    model_name = os.getenv("OPENAI_STRONG_MODEL", config.OPENAI_STRONG_MODEL)
    return ChatOpenAI(model=model_name, temperature=temperature, timeout=60, max_retries=2)


def invoke_structured_with_fallback(
    schema_cls: type[T],
    messages: list[BaseMessage],
    primary_llm: Any | None = None,
    fallback_llm: Any | None = None,
) -> T:
    """Invoke structured output with automatic retries and fallback to a secondary model.

    If primary_llm returns malformed output or hits a transient API error, retries once
    and then falls back to fallback_llm (or fast model when primary is strong).
    """
    primary = primary_llm or get_strong_llm()
    secondary = fallback_llm or get_fast_llm()

    primary_chain = primary.with_structured_output(schema_cls).with_retry(
        stop_after_attempt=2
    )
    fallback_chain = secondary.with_structured_output(schema_cls).with_retry(
        stop_after_attempt=2
    )
    resilient_chain = primary_chain.with_fallbacks([fallback_chain])
    return resilient_chain.invoke(messages)
