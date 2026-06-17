from types import SimpleNamespace

import pytest

from gpt_researcher.actions import query_processing
from gpt_researcher.utils.llm import _is_non_retryable_llm_error


@pytest.mark.asyncio
async def test_openrouter_subquery_generation_uses_bounded_max_tokens(monkeypatch):
    calls = []

    async def fake_create_chat_completion(**kwargs):
        calls.append(kwargs)
        return '["one focused query"]'

    monkeypatch.setattr(
        query_processing,
        "create_chat_completion",
        fake_create_chat_completion,
    )

    cfg = SimpleNamespace(
        strategic_llm_model="google/gemini-3.1-flash-lite",
        strategic_llm_provider="openrouter",
        strategic_token_limit=4000,
        max_iterations=3,
        llm_kwargs={},
    )

    sub_queries = await query_processing.generate_sub_queries(
        query="test query",
        parent_query="",
        report_type="research_report",
        context=[],
        cfg=cfg,
    )

    assert sub_queries == ["one focused query"]
    assert calls[0]["max_tokens"] == 4000


def test_openrouter_payment_error_is_not_retryable():
    exc = Exception("Error code: 402 - {'error': {'message': 'Payment Required', 'code': 402}}")

    assert _is_non_retryable_llm_error(exc)
