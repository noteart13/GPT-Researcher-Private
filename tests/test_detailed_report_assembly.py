from types import SimpleNamespace

import pytest

from backend.report_type.detailed_report.detailed_report import DetailedReport
from gpt_researcher.actions.markdown_processing import add_references


@pytest.mark.asyncio
async def test_detailed_report_appends_sources_to_full_report_when_conclusion_is_empty():
    detailed = DetailedReport.__new__(DetailedReport)

    async def empty_conclusion(report_body):
        return ""

    detailed.gpt_researcher = SimpleNamespace(
        table_of_contents=lambda report_body: "## Table of Contents\n\n- First\n- Second",
        write_report_conclusion=empty_conclusion,
        get_used_source_urls=lambda: ["https://example.com/source"],
        visited_urls=set(),
        add_references=add_references,
    )

    report = await detailed._construct_detailed_report(
        "# Intro",
        "## First\n\nBody one.\n\n## Second\n\nBody two.",
    )

    assert "## First" in report
    assert "## Second" in report
    assert "## Sources" in report
    assert "https://example.com/source" in report


@pytest.mark.asyncio
async def test_detailed_report_strips_model_generated_references_from_conclusion():
    detailed = DetailedReport.__new__(DetailedReport)

    async def conclusion(report_body):
        return "## Conclusion\n\nDone.\n\n### References\n\n- [Fake](https://fake.example)"

    detailed.gpt_researcher = SimpleNamespace(
        table_of_contents=lambda report_body: "",
        write_report_conclusion=conclusion,
        get_used_source_urls=lambda: ["https://example.com/source"],
        visited_urls=set(),
        add_references=add_references,
    )

    report = await detailed._construct_detailed_report("# Intro", "## Body\n\nText.")

    assert "## Conclusion" in report
    assert "Fake" not in report
    assert "https://fake.example" not in report
    assert "https://example.com/source" in report
