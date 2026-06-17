"""Smoke tests for the credit-constrained provider detection in
gpt_researcher.actions.query_processing.
"""
import os
from types import SimpleNamespace

import pytest

from gpt_researcher.actions import query_processing


def _cfg(provider: str, with_base_url: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        strategic_llm_model="google/gemini-3.1-flash-lite",
        strategic_llm_provider=provider,
        strategic_token_limit=3000,
        smart_token_limit=4000,
        max_iterations=3,
        llm_kwargs={},
    )


def test_openrouter_is_credit_constrained() -> None:
    assert query_processing._is_credit_constrained_provider(_cfg("openrouter"))
    assert (
        query_processing._initial_subquery_max_tokens(_cfg("openrouter"))
        == 3000
    )


def test_openai_with_custom_base_url_is_credit_constrained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.freemodel.dev/v1")
    cfg = _cfg("openai")
    assert query_processing._is_credit_constrained_provider(cfg)
    assert query_processing._initial_subquery_max_tokens(cfg) == 3000
    # Fallback to smart LLM should be bounded to the strategic cap.
    assert query_processing._fallback_smart_max_tokens(cfg) == 3000


def test_openai_without_base_url_is_not_credit_constrained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = _cfg("openai")
    assert not query_processing._is_credit_constrained_provider(cfg)
    assert query_processing._initial_subquery_max_tokens(cfg) is None
    # Without credit constraint the smart LLM gets its full budget.
    assert query_processing._fallback_smart_max_tokens(cfg) == 4000


def test_other_providers_are_not_credit_constrained() -> None:
    assert not query_processing._is_credit_constrained_provider(_cfg("groq"))
    assert not query_processing._is_credit_constrained_provider(_cfg("anthropic"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
