import re
import markdown
from typing import Any, Iterable, List, Dict
from urllib.parse import urlparse


_GENERATED_REFERENCES_RE = re.compile(
    r"""
    (?ims)
    \n{0,3}
    (?:[-*_]\s*){3,}\s*
    (?=\n{1,3}\s{0,3}\#{1,6}\s*(?:references(?:\s+and\s+source\s+links)?|source\s+links|sources)\b)
    .*$
    |
    \n{1,3}
    \s{0,3}\#{1,6}\s*(?:references(?:\s+and\s+source\s+links)?|source\s+links|sources)\b
    .*$
    """,
    re.VERBOSE,
)
_PARENTHESIZED_MARKDOWN_LINK_RE = re.compile(
    r"\s*\(\[([^\]]+)\]\((https?://[^)\s]+)\)\)"
)
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\((https?://[^)\s]+)\)")
_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((?:https?://|data:image/)[^)]+\)")
_MARKDOWN_HEADING_RE = re.compile(r"^(#{2,4})\s+(.+?)\s*$")

_IMAGE_EXCLUDED_HEADINGS = {
    "source",
    "sources",
    "reference",
    "references",
    "bibliography",
    "table of contents",
}

def extract_headers(markdown_text: str) -> List[Dict]:
    """
    Extract headers from markdown text.

    Args:
        markdown_text (str): The markdown text to process.

    Returns:
        List[Dict]: A list of dictionaries representing the header structure.
    """
    headers = []
    parsed_md = markdown.markdown(markdown_text)
    lines = parsed_md.split("\n")

    stack = []
    for line in lines:
        if line.startswith("<h") and len(line) > 2 and line[2].isdigit():
            level = int(line[2])
            header_text = line[line.index(">") + 1 : line.rindex("<")]

            while stack and stack[-1]["level"] >= level:
                stack.pop()

            header = {
                "level": level,
                "text": header_text,
            }
            if stack:
                stack[-1].setdefault("children", []).append(header)
            else:
                headers.append(header)

            stack.append(header)

    return headers

def extract_sections(markdown_text: str) -> List[Dict[str, str]]:
    """
    Extract all written sections from subtopic report.

    Args:
        markdown_text (str): Subtopic report text.

    Returns:
        List[Dict[str, str]]: List of sections, each section is a dictionary containing
        'section_title' and 'written_content'.
    """
    sections = []
    parsed_md = markdown.markdown(markdown_text)
    
    pattern = r'<h\d>(.*?)</h\d>(.*?)(?=<h\d>|$)'
    matches = re.findall(pattern, parsed_md, re.DOTALL)
    
    for title, content in matches:
        clean_content = re.sub(r'<.*?>', '', content).strip()
        if clean_content:
            sections.append({
                "section_title": title.strip(),
                "written_content": clean_content
            })
    
    return sections

def table_of_contents(markdown_text: str) -> str:
    """
    Generate a table of contents for the given markdown text.

    Args:
        markdown_text (str): The markdown text to process.

    Returns:
        str: The generated table of contents.
    """
    def generate_table_of_contents(headers, indent_level=0):
        toc = ""
        for header in headers:
            toc += " " * (indent_level * 4) + "- " + header["text"] + "\n"
            if "children" in header:
                toc += generate_table_of_contents(header["children"], indent_level + 1)
        return toc

    try:
        headers = extract_headers(markdown_text)
        toc = "## Table of Contents\n\n" + generate_table_of_contents(headers)
        return toc
    except Exception as e:
        print("table_of_contents Exception : ", e)
        return markdown_text

def _normalize_reference_urls(visited_urls: Iterable[str] | None) -> list[str]:
    urls = []
    seen = set()

    for raw_url in visited_urls or []:
        url = str(raw_url).strip()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        if url in seen:
            continue
        seen.add(url)
        urls.append(url)

    return sorted(urls)


def strip_generated_reference_section(report_markdown: str) -> str:
    """Remove a trailing model-generated references/sources section."""
    return _GENERATED_REFERENCES_RE.sub("", report_markdown).rstrip()


def sanitize_report_source_links(report_markdown: str, allowed_urls: Iterable[str] | None) -> str:
    """Keep citation links tied to known sources and make link text match href."""
    allowed = set(_normalize_reference_urls(allowed_urls))

    def replace_parenthesized_link(match: re.Match) -> str:
        url = match.group(2)
        if url not in allowed:
            return ""
        return f" ([{url}]({url}))"

    def replace_link(match: re.Match) -> str:
        label, url = match.groups()
        if url not in allowed:
            return label
        return f"[{url}]({url})"

    sanitized = _PARENTHESIZED_MARKDOWN_LINK_RE.sub(replace_parenthesized_link, report_markdown)
    return _MARKDOWN_LINK_RE.sub(replace_link, sanitized)


def _normalize_report_images(images: Iterable[Any] | None, max_images: int) -> list[dict[str, str]]:
    normalized = []
    seen = set()

    for index, image in enumerate(images or [], start=1):
        if isinstance(image, dict):
            url = str(
                image.get("url")
                or image.get("image_url")
                or image.get("src")
                or ""
            ).strip()
            title = str(
                image.get("title")
                or image.get("alt_text")
                or image.get("alt")
                or f"Research image {index}"
            ).strip()
        else:
            url = str(image or "").strip()
            title = f"Research image {index}"

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        if url in seen:
            continue

        seen.add(url)
        normalized.append({"url": url, "title": title or f"Research image {index}"})
        if len(normalized) >= max_images:
            break

    return normalized


def _is_image_eligible_heading(heading_text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9 ]+", "", heading_text.lower()).strip()
    return normalized not in _IMAGE_EXCLUDED_HEADINGS


def insert_images_into_report(
    report_markdown: str,
    images: Iterable[Any] | None,
    max_images: int = 4,
) -> str:
    """Insert selected research images when the model did not embed any."""
    try:
        if not report_markdown or _MARKDOWN_IMAGE_RE.search(report_markdown):
            return report_markdown

        normalized_images = _normalize_report_images(images, max_images)
        if not normalized_images:
            return report_markdown

        lines = report_markdown.splitlines()
        heading_indices = [
            index
            for index, line in enumerate(lines)
            if (match := _MARKDOWN_HEADING_RE.match(line))
            and _is_image_eligible_heading(match.group(2))
        ]

        if not heading_indices:
            insert_at = 1 if lines else 0
            image_block = "\n\n".join(
                f"![{image['title']}]({image['url']})" for image in normalized_images
            )
            lines.insert(insert_at, f"\n{image_block}\n")
            return "\n".join(lines).strip()

        chosen_indices = heading_indices[: len(normalized_images)]
        offset = 0
        for image, heading_index in zip(normalized_images, chosen_indices):
            insertion_index = heading_index + 1 + offset
            lines.insert(insertion_index, f"\n![{image['title']}]({image['url']})\n")
            offset += 1

        return "\n".join(lines).strip()
    except Exception as e:
        print(f"Encountered exception inserting report images : {e}")
        return report_markdown


def add_references(report_markdown: str, visited_urls: Iterable[str] | None) -> str:
    """
    Add references to the markdown report.

    Args:
        report_markdown (str): The existing markdown report.
        visited_urls (set): A set of URLs that have been visited during research.

    Returns:
        str: The updated markdown report with added references.
    """
    try:
        urls = _normalize_reference_urls(visited_urls)
        report_markdown = strip_generated_reference_section(report_markdown)
        report_markdown = sanitize_report_source_links(report_markdown, urls)
        if not urls:
            return report_markdown

        url_markdown = "\n\n\n## Sources\n\n"
        url_markdown += "".join(
            f"{index}. [{url}]({url})\n"
            for index, url in enumerate(urls, start=1)
        )
        return report_markdown.rstrip() + url_markdown
    except Exception as e:
        print(f"Encountered exception in adding source urls : {e}")
        return report_markdown
