from types import SimpleNamespace

import pytest

from gpt_researcher.actions.markdown_processing import add_references
from gpt_researcher.skills.researcher import ResearchConductor


def test_add_references_appends_clickable_sources():
    report = "# Report\n\nBody."
    updated = add_references(
        report,
        {
            "https://example.com/b",
            "not-a-url",
            "https://example.com/a",
            "https://example.com/a",
        },
    )

    assert "## Sources" in updated
    assert "1. [https://example.com/a](https://example.com/a)" in updated
    assert "2. [https://example.com/b](https://example.com/b)" in updated
    assert "not-a-url" not in updated


def test_add_references_keeps_report_when_no_valid_urls():
    report = "# Report\n\nBody."

    assert add_references(report, {"not-a-url"}) == report


def test_add_references_replaces_model_generated_reference_section():
    report = """# Report

Body with a claim ([Invented Title](https://example.com/root)).

***

### References and Source Links

* [Invented Title](https://example.com/root)
* [Another Invented Title](https://example.com/root)
"""

    updated = add_references(report, {"https://example.com/actual-source"})

    assert "References and Source Links" not in updated
    assert "Invented Title" not in updated
    assert "https://example.com/root" not in updated
    assert "## Sources" in updated
    assert "[https://example.com/actual-source](https://example.com/actual-source)" in updated


def test_add_references_normalizes_allowed_citation_labels_to_url():
    report = "# Report\n\nBody ([Invented Label](https://example.com/source))."

    updated = add_references(report, {"https://example.com/source"})

    assert "Invented Label" not in updated
    assert "Body ([https://example.com/source](https://example.com/source))." in updated


@pytest.mark.asyncio
async def test_prefetched_search_results_are_tracked_as_visited_urls():
    class FakeRetriever:
        def __init__(self, query, query_domains=None):
            self.query = query
            self.query_domains = query_domains

        def search(self, max_results=5):
            return [
                {
                    "href": "https://example.com/source",
                    "raw_content": "x" * 101,
                    "title": "Example Source",
                }
            ]

    research_sources = []
    researcher = SimpleNamespace(
        retrievers=[FakeRetriever],
        visited_urls=set(),
        cfg=SimpleNamespace(max_search_results_per_query=5),
        verbose=False,
        add_research_sources=lambda sources: research_sources.extend(sources),
    )
    conductor = ResearchConductor(researcher)

    new_urls, prefetched_content = await conductor._search_relevant_source_urls("query")

    assert new_urls == []
    assert prefetched_content == [{
        "url": "https://example.com/source",
        "raw_content": "x" * 101,
        "title": "Example Source",
    }]
    assert researcher.visited_urls == {"https://example.com/source"}
    assert research_sources == [{
        "url": "https://example.com/source",
        "raw_content": "x" * 101,
        "title": "Example Source",
    }]


@pytest.mark.asyncio
async def test_search_result_snippets_are_scraped_before_becoming_sources():
    class FakeRetriever:
        def __init__(self, query, query_domains=None):
            self.query = query
            self.query_domains = query_domains

        def search(self, max_results=5):
            return [
                {
                    "href": "https://example.com/snippet-only",
                    "body": "snippet " * 30,
                    "title": "Snippet Only",
                }
            ]

    research_sources = []
    researcher = SimpleNamespace(
        retrievers=[FakeRetriever],
        visited_urls=set(),
        cfg=SimpleNamespace(max_search_results_per_query=5),
        verbose=False,
        add_research_sources=lambda sources: research_sources.extend(sources),
    )
    conductor = ResearchConductor(researcher)

    new_urls, prefetched_content = await conductor._search_relevant_source_urls("query")

    assert new_urls == ["https://example.com/snippet-only"]
    assert prefetched_content == []
    assert research_sources == []
    assert researcher.visited_urls == {"https://example.com/snippet-only"}
