"""LLM factory helpers with structured output retries and model fallbacks."""

from __future__ import annotations

from typing import Any, TypeVar
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config import OPENAI_FAST_MODEL, OPENAI_STRONG_MODEL

T = TypeVar("T", bound=BaseModel)


def get_fast_llm(temperature: float = 0.0) -> ChatOpenAI:
    """Return the fast/economical model for batch extraction and tool routing."""
    return ChatOpenAI(model=OPENAI_FAST_MODEL, temperature=temperature, timeout=45, max_retries=2)


def get_strong_llm(temperature: float = 0.0) -> ChatOpenAI:
    """Return the high-reasoning model for intake, planning, and final brief synthesis."""
    return ChatOpenAI(model=OPENAI_STRONG_MODEL, temperature=temperature, timeout=60, max_retries=2)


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
