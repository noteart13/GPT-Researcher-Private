from gpt_researcher.utils.language import resolve_report_language
from gpt_researcher.config.config import Config
from gpt_researcher.config.variables.default import DEFAULT_CONFIG
from gpt_researcher.utils.language import language_matched_fallback


def test_resolve_report_language_keeps_explicit_language():
    assert resolve_report_language("vietnamese") == "vietnamese"


def test_resolve_report_language_auto_matches_query_language():
    instruction = resolve_report_language("auto")

    assert "same language" in instruction
    assert "original research query" in instruction
    assert "entire output exclusively" in instruction


def test_resolve_report_language_auto_anchors_to_original_query():
    instruction = resolve_report_language("auto", "The application of AI in real life")

    assert instruction == "English"


def test_resolve_report_language_auto_detects_vietnamese_query():
    instruction = resolve_report_language("auto", "Ứng dụng của AI trong đời sống thực tế")

    assert instruction == "Vietnamese"


def test_resolve_report_language_none_matches_query_language():
    instruction = resolve_report_language(None)

    assert "same language" in instruction
    assert "original research query" in instruction


def test_default_language_matches_query_language(monkeypatch):
    monkeypatch.delenv("LANGUAGE", raising=False)

    assert DEFAULT_CONFIG["LANGUAGE"] == "auto"
    assert Config().language == "auto"


def test_subtopics_prompt_receives_report_language():
    from gpt_researcher.prompts import PromptFamily

    prompt = PromptFamily.generate_subtopics_prompt().format(
        task="The application of AI in real life",
        data="research data",
        subtopics=[],
        max_subtopics=3,
        language=resolve_report_language("auto", "The application of AI in real life"),
        format_instructions="return JSON",
    )

    assert "Every subtopic title MUST be written" in prompt
    assert "English" in prompt


def test_report_system_role_contains_language_requirement():
    from gpt_researcher.actions.report_generation import _language_scoped_role

    role = _language_scoped_role(
        "You are an AI research assistant.",
        resolve_report_language("auto", "The application of AI in real life"),
    )

    assert "Language requirement" in role
    assert "exactly in this language: English" in role
    assert "Do not switch languages" in role
    assert "Ignore source language" in role


def test_auto_agent_prompt_keeps_role_prompt_language_neutral():
    from gpt_researcher.prompts import PromptFamily

    prompt = PromptFamily.auto_agent_instructions()

    assert "Write the server and agent_role_prompt in English" in prompt
    assert "must not instruct the final report to use any specific language" in prompt


def test_chat_empty_response_fallback_matches_vietnamese_message():
    fallback = language_matched_fallback("Vì sao báo cáo không trả lời bằng tiếng Việt?")

    assert fallback.startswith("Xin lỗi")
    assert "Please try" not in fallback
