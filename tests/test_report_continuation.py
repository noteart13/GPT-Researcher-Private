from types import SimpleNamespace

import pytest

from gpt_researcher.actions import report_generation


@pytest.mark.asyncio
async def test_generate_report_continues_incomplete_markdown_table(monkeypatch):
    responses = [
        "# Report\n\n| Hacking Approach | Description",
        " |\n| --- | --- |\n| Prompt injection | Hidden instructions alter model behavior. |\n\n## Conclusion\nDone.",
    ]
    calls = []

    async def fake_create_chat_completion(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    monkeypatch.setattr(
        report_generation,
        "create_chat_completion",
        fake_create_chat_completion,
    )

    cfg = SimpleNamespace(
        smart_llm_model="test-model",
        smart_llm_provider="test-provider",
        smart_token_limit=12000,
        llm_kwargs={},
        language="english",
    )

    report = await report_generation.generate_report(
        query="Describe real AI exploitation incidents.",
        context="context",
        agent_role_prompt="role",
        report_type="research_report",
        tone=None,
        report_source="web",
        websocket=None,
        cfg=cfg,
        custom_prompt="Write a report.",
    )

    assert len(calls) == 2
    assert "Continue the report from exactly where it stopped" in calls[1]["messages"][1]["content"]
    assert "| Hacking Approach | Description |" in report
    assert "| Prompt injection | Hidden instructions alter model behavior. |" in report


@pytest.mark.asyncio
async def test_generate_report_does_not_continue_complete_report(monkeypatch):
    calls = []

    async def fake_create_chat_completion(**kwargs):
        calls.append(kwargs)
        return "# Report\n\nComplete sentence.\n\n## Conclusion\nDone."

    monkeypatch.setattr(
        report_generation,
        "create_chat_completion",
        fake_create_chat_completion,
    )

    cfg = SimpleNamespace(
        smart_llm_model="test-model",
        smart_llm_provider="test-provider",
        smart_token_limit=12000,
        llm_kwargs={},
        language="english",
    )

    report = await report_generation.generate_report(
        query="Describe real AI exploitation incidents.",
        context="context",
        agent_role_prompt="role",
        report_type="research_report",
        tone=None,
        report_source="web",
        websocket=None,
        cfg=cfg,
        custom_prompt="Write a report.",
    )

    assert len(calls) == 1
    assert report.endswith("Done.")
