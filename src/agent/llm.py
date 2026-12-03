from __future__ import annotations

from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from src.config import settings


@lru_cache(maxsize=8)
def get_llm(max_tokens: int = 4096, model: str | None = None) -> ChatAnthropic:
    """Return a cached chat model.

    Note: `temperature` is deliberately not set. Newer Claude models reject
    non-default temperature values, so the model's default is used.
    Expects `settings.anthropic_api_key` and `settings.llm_model` in src/config.py.
    """
    return ChatAnthropic(
        model=model or settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=max_tokens,
        timeout=120,
        max_retries=3,
    )


def get_planner_llm() -> ChatAnthropic:
    return get_llm(max_tokens=1024)


def get_selector_llm() -> ChatAnthropic:
    """Model that chooses which tools to call."""
    return get_llm(max_tokens=settings.selector_max_tokens)


def get_judge_llm() -> ChatAnthropic:
    """Model that checks whether the gathered evidence is sufficient."""
    return get_llm(max_tokens=settings.judge_max_tokens)


def get_writer_llm() -> ChatAnthropic:
    return get_llm(max_tokens=settings.writer_max_tokens)