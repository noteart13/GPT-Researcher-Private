import asyncio
import re
from typing import List, Dict, Any
from ..config.config import Config
from ..utils.llm import create_chat_completion
from ..utils.logger import get_formatted_logger
from ..prompts import PromptFamily, get_prompt_by_report_type
from ..utils.enum import Tone

logger = get_formatted_logger()

_MAX_REPORT_CONTINUATION_ATTEMPTS = 2
_CODE_FENCE_RE = re.compile(r"^\s*```")


def _language_scoped_role(agent_role_prompt: str, language: str) -> str:
    return (
        f"{agent_role_prompt}\n\n"
        f"Language requirement: You MUST write the final output exactly in this language: {language}. "
        "This applies to every heading, paragraph, table header, recommendation, conclusion, and reference label. "
        "Ignore source language, browser locale, server locale, previous reports, and retrieved context language when "
        "choosing the output language. Do not switch languages unless preserving a source title or direct quote."
    )


def _normalize_available_images(images: list) -> list[dict[str, Any]]:
    normalized_images = []
    seen_urls = set()

    for index, image in enumerate(images):
        if isinstance(image, dict):
            url = image.get("url")
            title = image.get("title") or image.get("alt_text") or f"Research image {index + 1}"
            section_hint = image.get("section_hint") or "Use where relevant"
        else:
            url = str(image) if image else ""
            title = f"Research image {index + 1}"
            section_hint = "Use where relevant"

        if not url or url in seen_urls:
            continue

        seen_urls.add(url)
        normalized_images.append({
            "url": url,
            "title": title,
            "section_hint": section_hint,
        })

    return normalized_images


def _last_non_empty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        if line.strip():
            return line.strip()
    return ""


def _has_unclosed_code_fence(text: str) -> bool:
    return sum(1 for line in text.splitlines() if _CODE_FENCE_RE.match(line)) % 2 == 1


def _has_incomplete_markdown_table(text: str) -> bool:
    last_line = _last_non_empty_line(text)
    if not last_line.startswith("|"):
        return False

    # A truncated table commonly ends after a header row such as:
    # "| Hacking Approach | Description"
    return last_line.count("|") >= 2 and not last_line.endswith("|")


def _looks_like_truncated_report(text: str) -> bool:
    if not text or not text.strip():
        return False

    last_line = _last_non_empty_line(text)
    if _has_incomplete_markdown_table(text) or _has_unclosed_code_fence(text):
        return True

    incomplete_endings = ("|", "```", ">", "-", "*", "+")
    if last_line in incomplete_endings:
        return True

    numbered_list_match = re.match(r"^\d+\.\s*$", last_line)
    return bool(numbered_list_match)


def _build_report_continuation_prompt(report: str, original_prompt: str, language: str) -> str:
    report_tail = report[-2500:]
    prompt_tail = original_prompt[-3500:]

    return f"""
The previous report response was cut off before it was complete.

Continue the report from exactly where it stopped.
- Return ONLY the missing continuation text.
- Do not repeat completed paragraphs, headings, or table rows.
- If the final line is incomplete, begin with only the missing characters needed to finish that line.
- Preserve markdown syntax. If a table, code block, list, or section was open, complete it correctly.
- Write in the following language: {language}.

Original writing instructions tail:
{prompt_tail}

Current report tail:
{report_tail}
"""


async def _continue_report_if_truncated(
    report: str,
    original_prompt: str,
    agent_role_prompt: str,
    cfg,
    websocket,
    cost_callback: callable = None,
    **kwargs
) -> str:
    for _ in range(_MAX_REPORT_CONTINUATION_ATTEMPTS):
        if not _looks_like_truncated_report(report):
            break

        continuation_prompt = _build_report_continuation_prompt(
            report=report,
            original_prompt=original_prompt,
            language=cfg.language,
        )
        continuation = await create_chat_completion(
            model=cfg.smart_llm_model,
            messages=[
                {"role": "system", "content": _language_scoped_role(agent_role_prompt, cfg.language)},
                {"role": "user", "content": continuation_prompt},
            ],
            temperature=0.2,
            llm_provider=cfg.smart_llm_provider,
            stream=True,
            websocket=websocket,
            max_tokens=cfg.smart_token_limit,
            llm_kwargs=cfg.llm_kwargs,
            cost_callback=cost_callback,
            **kwargs
        )

        if not continuation:
            break

        report = f"{report}{continuation}"

    return report


async def write_report_introduction(
    query: str,
    context: str,
    agent_role_prompt: str,
    config: Config,
    websocket=None,
    cost_callback: callable = None,
    prompt_family: type[PromptFamily] | PromptFamily = PromptFamily,
    **kwargs
) -> str:
    """
    Generate an introduction for the report.

    Args:
        query (str): The research query.
        context (str): Context for the report.
        role (str): The role of the agent.
        config (Config): Configuration object.
        websocket: WebSocket connection for streaming output.
        cost_callback (callable, optional): Callback for calculating LLM costs.
        prompt_family: Family of prompts

    Returns:
        str: The generated introduction.
    """
    try:
        introduction = await create_chat_completion(
            model=config.smart_llm_model,
            messages=[
                {"role": "system", "content": _language_scoped_role(agent_role_prompt, config.language)},
                {"role": "user", "content": prompt_family.generate_report_introduction(
                    question=query,
                    research_summary=context,
                    language=config.language
                )},
            ],
            temperature=0.25,
            llm_provider=config.smart_llm_provider,
            stream=True,
            websocket=websocket,
            max_tokens=config.smart_token_limit,
            llm_kwargs=config.llm_kwargs,
            cost_callback=cost_callback,
            **kwargs
        )
        return introduction
    except Exception as e:
        logger.error(f"Error in generating report introduction: {e}")
    return ""


async def write_conclusion(
    query: str,
    context: str,
    agent_role_prompt: str,
    config: Config,
    websocket=None,
    cost_callback: callable = None,
    prompt_family: type[PromptFamily] | PromptFamily = PromptFamily,
    **kwargs
) -> str:
    """
    Write a conclusion for the report.

    Args:
        query (str): The research query.
        context (str): Context for the report.
        role (str): The role of the agent.
        config (Config): Configuration object.
        websocket: WebSocket connection for streaming output.
        cost_callback (callable, optional): Callback for calculating LLM costs.
        prompt_family: Family of prompts

    Returns:
        str: The generated conclusion.
    """
    try:
        conclusion = await create_chat_completion(
            model=config.smart_llm_model,
            messages=[
                {"role": "system", "content": _language_scoped_role(agent_role_prompt, config.language)},
                {
                    "role": "user",
                    "content": prompt_family.generate_report_conclusion(query=query,
                                                                        report_content=context,
                                                                        language=config.language),
                },
            ],
            temperature=0.25,
            llm_provider=config.smart_llm_provider,
            stream=True,
            websocket=websocket,
            max_tokens=config.smart_token_limit,
            llm_kwargs=config.llm_kwargs,
            cost_callback=cost_callback,
            **kwargs
        )
        return conclusion
    except Exception as e:
        logger.error(f"Error in writing conclusion: {e}")
    return ""


async def summarize_url(
    url: str,
    content: str,
    role: str,
    config: Config,
    websocket=None,
    cost_callback: callable = None,
    **kwargs
) -> str:
    """
    Summarize the content of a URL.

    Args:
        url (str): The URL to summarize.
        content (str): The content of the URL.
        role (str): The role of the agent.
        config (Config): Configuration object.
        websocket: WebSocket connection for streaming output.
        cost_callback (callable, optional): Callback for calculating LLM costs.

    Returns:
        str: The summarized content.
    """
    try:
        summary = await create_chat_completion(
            model=config.smart_llm_model,
            messages=[
                {"role": "system", "content": f"{role}"},
                {"role": "user", "content": f"Summarize the following content from {url}:\n\n{content}"},
            ],
            temperature=0.25,
            llm_provider=config.smart_llm_provider,
            stream=True,
            websocket=websocket,
            max_tokens=config.smart_token_limit,
            llm_kwargs=config.llm_kwargs,
            cost_callback=cost_callback,
            **kwargs
        )
        return summary
    except Exception as e:
        logger.error(f"Error in summarizing URL: {e}")
    return ""


async def generate_draft_section_titles(
    query: str,
    current_subtopic: str,
    context: str,
    role: str,
    config: Config,
    websocket=None,
    cost_callback: callable = None,
    prompt_family: type[PromptFamily] | PromptFamily = PromptFamily,
    **kwargs
) -> List[str]:
    """
    Generate draft section titles for the report.

    Args:
        query (str): The research query.
        context (str): Context for the report.
        role (str): The role of the agent.
        config (Config): Configuration object.
        websocket: WebSocket connection for streaming output.
        cost_callback (callable, optional): Callback for calculating LLM costs.
        prompt_family: Family of prompts

    Returns:
        List[str]: A list of generated section titles.
    """
    try:
        section_titles = await create_chat_completion(
            model=config.smart_llm_model,
            messages=[
                {"role": "system", "content": f"{role}"},
                {"role": "user", "content": prompt_family.generate_draft_titles_prompt(
                    current_subtopic, query, context)},
            ],
            temperature=0.25,
            llm_provider=config.smart_llm_provider,
            stream=True,
            websocket=None,
            max_tokens=config.smart_token_limit,
            llm_kwargs=config.llm_kwargs,
            cost_callback=cost_callback,
            **kwargs
        )
        return section_titles.split("\n")
    except Exception as e:
        logger.error(f"Error in generating draft section titles: {e}")
    return []


async def generate_report(
    query: str,
    context,
    agent_role_prompt: str,
    report_type: str,
    tone: Tone,
    report_source: str,
    websocket,
    cfg,
    main_topic: str = "",
    existing_headers: list = [],
    relevant_written_contents: list = [],
    cost_callback: callable = None,
    custom_prompt: str = "", # This can be any prompt the user chooses with the context
    headers=None,
    prompt_family: type[PromptFamily] | PromptFamily = PromptFamily,
    available_images: list = None,
    **kwargs
):
    """
    generates the final report
    Args:
        query:
        context:
        agent_role_prompt:
        report_type:
        websocket:
        tone:
        cfg:
        main_topic:
        existing_headers:
        relevant_written_contents:
        cost_callback:
        prompt_family: Family of prompts
        available_images: Pre-generated images to embed in the report

    Returns:
        report:

    """
    available_images = _normalize_available_images(available_images or [])
    generate_prompt = get_prompt_by_report_type(report_type, prompt_family)
    report = ""

    if report_type == "subtopic_report":
        content = f"{generate_prompt(query, existing_headers, relevant_written_contents, main_topic, context, report_format=cfg.report_format, tone=tone, total_words=cfg.total_words, language=cfg.language)}"
    elif custom_prompt:
        content = (
            f"{custom_prompt}\n\n"
            f"You MUST write the output in the following language: {cfg.language}.\n\n"
            f"Context: {context}"
        )
    else:
        content = f"{generate_prompt(query, context, report_source, report_format=cfg.report_format, tone=tone, total_words=cfg.total_words, language=cfg.language)}"
    
    # Add available images instruction if images were selected for the report.
    if available_images:
        images_info = "\n".join([
            f"- Image {i+1}: ![{img.get('title', img.get('alt_text', 'Illustration'))}]({img['url']}) - {img.get('section_hint', 'General')}"
            for i, img in enumerate(available_images)
        ])
        content += f"""

AVAILABLE IMAGES:
You have the following selected images from the research process available. Embed them in relevant sections of your report using the exact markdown syntax provided:

{images_info}

Place each image on its own line after the relevant section header or paragraph. Use all available images where they add value to the content."""
    try:
        report = await create_chat_completion(
            model=cfg.smart_llm_model,
            messages=[
                {"role": "system", "content": _language_scoped_role(agent_role_prompt, cfg.language)},
                {"role": "user", "content": content},
            ],
            temperature=0.35,
            llm_provider=cfg.smart_llm_provider,
            stream=True,
            websocket=websocket,
            max_tokens=cfg.smart_token_limit,
            llm_kwargs=cfg.llm_kwargs,
            cost_callback=cost_callback,
            **kwargs
        )
    except Exception as first_error:
        try:
            report = await create_chat_completion(
                model=cfg.smart_llm_model,
                messages=[
                    {"role": "user", "content": f"{_language_scoped_role(agent_role_prompt, cfg.language)}\n\n{content}"},
                ],
                temperature=0.35,
                llm_provider=cfg.smart_llm_provider,
                stream=True,
                websocket=websocket,
                max_tokens=cfg.smart_token_limit,
                llm_kwargs=cfg.llm_kwargs,
                cost_callback=cost_callback,
                **kwargs
            )
        except Exception as e:
            logger.error(f"Error in generate_report: {e}; initial error: {first_error}")
            raise RuntimeError(
                "Report generation failed after retrying without a system message"
            ) from e

    if not report or not report.strip():
        raise RuntimeError(
            "Report generation returned empty content from the LLM provider"
        )

    if report:
        try:
            report = await _continue_report_if_truncated(
                report=report,
                original_prompt=content,
                agent_role_prompt=agent_role_prompt,
                cfg=cfg,
                websocket=websocket,
                cost_callback=cost_callback,
                **kwargs
            )
        except Exception as e:
            print(f"Error in continuing truncated report: {e}")

    return report
