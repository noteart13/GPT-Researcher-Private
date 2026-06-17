"""LLM utilities for GPT Researcher.

This module provides utility functions for interacting with various
LLM providers through a unified interface.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any
import asyncio

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

from gpt_researcher.llm_provider.generic.base import (
    NO_SUPPORT_TEMPERATURE_MODELS,
    SUPPORT_REASONING_EFFORT_MODELS,
    ReasoningEfforts,
)

from ..prompts import PromptFamily
from .costs import estimate_llm_cost
from .validators import Subtopics


_NON_RETRYABLE_ERROR_MARKERS = (
    "Error code: 400",
    "Error code: 401",
    "Error code: 402",
    "Error code: 403",
    "'code': 400",
    "'code': 401",
    "'code': 402",
    "'code': 403",
    '"code": 400',
    '"code": 401',
    '"code": 402',
    '"code": 403',
    "Payment Required",
    "Unauthorized",
    "Forbidden",
    "invalid_api_key",
)

# OpenRouter / FreeModel style error message:
#   "...You requested up to 6000 tokens, but can only afford 5219..."
# Capture the affordable token count so we can retry with a bounded value.
_AFFORDABLE_TOKENS_RE = re.compile(
    r"can only afford\s+(\d+)", flags=re.IGNORECASE
)


def _is_non_retryable_llm_error(exc: Exception) -> bool:
    error_text = str(exc)
    return any(marker in error_text for marker in _NON_RETRYABLE_ERROR_MARKERS)


def _websocket_is_closed(websocket: Any) -> bool:
    """Best-effort detection of a closed WebSocket.

    starlette / FastAPI WebSocket instances expose ``client_state`` with a
    ``CONNECTED`` value while alive. Anything else means the client has
    gone away, and we should stop wasting API calls.
    """
    state = getattr(websocket, "client_state", None)
    if state is None:
        return False
    name = getattr(state, "name", None) or str(state)
    return name != "CONNECTED"


def _extract_affordable_max_tokens(error_text: str) -> int | None:
    """Return the affordable max_tokens advertised by a 402-style error.

    The error message we expect comes from OpenRouter / FreeModel and reads
    like ``can only afford 5219``. Returns ``None`` if the value cannot be
    parsed.
    """
    match = _AFFORDABLE_TOKENS_RE.search(error_text or "")
    if not match:
        return None
    try:
        affordable = int(match.group(1))
    except (TypeError, ValueError):
        return None
    # Apply a small safety margin so we stay below the cap.
    return max(1, int(affordable * 0.95))


def get_llm(llm_provider: str, **kwargs):
    """Get an LLM provider instance.

    Args:
        llm_provider: The name of the LLM provider (e.g., 'openai', 'anthropic').
        **kwargs: Additional keyword arguments passed to the provider.

    Returns:
        A GenericLLMProvider instance configured for the specified provider.
    """
    from gpt_researcher.llm_provider import GenericLLMProvider
    return GenericLLMProvider.from_provider(llm_provider, **kwargs)


async def create_chat_completion(
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = 0.4,
        max_tokens: int | None = 4000,
        llm_provider: str | None = None,
        stream: bool = False,
        websocket: Any | None = None,
        llm_kwargs: dict[str, Any] | None = None,
        cost_callback: callable = None,
        reasoning_effort: str | None = ReasoningEfforts.Medium.value,
        **kwargs
) -> str:
    """Create a chat completion using the OpenAI API
    Args:
        messages (list[dict[str, str]]): The messages to send to the chat completion.
        model (str, optional): The model to use. Defaults to None.
        temperature (float, optional): The temperature to use. Defaults to 0.4.
        max_tokens (int, optional): The max tokens to use. Defaults to 4000.
        llm_provider (str, optional): The LLM Provider to use.
        stream (bool): Whether to stream the response. Defaults to False.
        webocket (WebSocket): The websocket used in the currect request,
        llm_kwargs (dict[str, Any], optional): Additional LLM keyword arguments. Defaults to None.
        cost_callback: Callback function for updating cost.
        reasoning_effort (str, optional): Reasoning effort for OpenAI's reasoning models. Defaults to 'low'.
        **kwargs: Additional keyword arguments.
    Returns:
        str: The response from the chat completion.
    """
    # validate input
    if model is None:
        raise ValueError("Model cannot be None")
    if max_tokens is not None and max_tokens > 32001:
        raise ValueError(
            f"Max tokens cannot be more than 32,000, but got {max_tokens}")

    # Get the provider from supported providers
    provider_kwargs = {'model': model}

    if llm_kwargs:
        provider_kwargs.update(llm_kwargs)

    if model in SUPPORT_REASONING_EFFORT_MODELS:
        provider_kwargs['reasoning_effort'] = reasoning_effort

    if model not in NO_SUPPORT_TEMPERATURE_MODELS:
        provider_kwargs['temperature'] = temperature
        provider_kwargs['max_tokens'] = max_tokens
    else:
        provider_kwargs['temperature'] = None
        provider_kwargs['max_tokens'] = None

    if llm_provider == "openai":
        base_url = os.environ.get("OPENAI_BASE_URL", None)
        if base_url:
            provider_kwargs['openai_api_base'] = base_url

    provider = get_llm(llm_provider, **provider_kwargs)
    response = ""
    # create response
    should_try_non_stream_fallback = bool(stream and websocket is not None)
    # When the client is connected over WebSocket we keep the retry budget
    # short so the user does not give up and close the tab. Without a live
    # client we can afford the longer backoff loop.
    has_live_client = websocket is not None
    max_attempts = 1 if should_try_non_stream_fallback else (3 if has_live_client else 10)
    last_exception: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        # Bail out early if the WebSocket client has gone away.
        if has_live_client and _websocket_is_closed(websocket):
            raise RuntimeError("Client disconnected before response was produced")
        try:
            response = await provider.get_chat_response(
                messages, stream, websocket, **kwargs
            )
        except Exception as exc:
            last_exception = exc
            if _is_non_retryable_llm_error(exc):
                # Special case: credit-constrained 402 errors (OpenRouter,
                # FreeModel, ...) tell us how many tokens the account can
                # actually afford. Retry once with a reduced budget instead
                # of failing the whole report.
                if "max_tokens" in provider_kwargs and provider_kwargs["max_tokens"]:
                    affordable = _extract_affordable_max_tokens(str(exc))
                    if affordable and affordable < provider_kwargs["max_tokens"]:
                        logging.getLogger(__name__).warning(
                            f"402 credit error; retrying once with "
                            f"max_tokens={affordable} (was "
                            f"{provider_kwargs['max_tokens']})"
                        )
                        provider_kwargs["max_tokens"] = affordable
                        try:
                            response = await provider.get_chat_response(
                                messages, stream, websocket, **kwargs
                            )
                        except Exception as retry_exc:
                            last_exception = retry_exc
                            logging.getLogger(__name__).error(
                                f"Non-retryable LLM error: {retry_exc}"
                            )
                            break
                        if response:
                            if cost_callback:
                                llm_costs = estimate_llm_cost(
                                    str(messages), response
                                )
                                cost_callback(llm_costs)
                            return response
                        break
                logging.getLogger(__name__).error(f"Non-retryable LLM error: {exc}")
                break
            logging.getLogger(__name__).warning(
                f"LLM request failed (attempt {attempt}/{max_attempts}): {exc}"
            )
            if attempt < max_attempts:
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
                continue
            break

        if not response:
            last_exception = RuntimeError("Empty response from LLM provider")
            logging.getLogger(__name__).warning(
                f"LLM returned empty response (attempt {attempt}/{max_attempts})"
            )
            if attempt < max_attempts:
                await asyncio.sleep(min(2 ** (attempt - 1), 8))
                continue
            break

        if cost_callback:
            llm_costs = estimate_llm_cost(str(messages), response)
            cost_callback(llm_costs)

        return response

    if should_try_non_stream_fallback:
        logging.getLogger(__name__).warning(
            "Streaming LLM response failed or was empty; retrying without streaming"
        )
        for attempt in range(1, 11):
            try:
                response = await provider.get_chat_response(
                    messages, False, None, **kwargs
                )
            except Exception as exc:
                last_exception = exc
                if _is_non_retryable_llm_error(exc):
                    logging.getLogger(__name__).error(f"Non-retryable LLM error: {exc}")
                    break
                logging.getLogger(__name__).warning(
                    f"Non-streaming LLM fallback failed (attempt {attempt}/10): {exc}"
                )
                if attempt < 10:
                    await asyncio.sleep(min(2 ** (attempt - 1), 8))
                    continue
                break

            if not response:
                last_exception = RuntimeError("Empty response from LLM provider")
                logging.getLogger(__name__).warning(
                    f"LLM returned empty non-streaming fallback response (attempt {attempt}/10)"
                )
                if attempt < 10:
                    await asyncio.sleep(min(2 ** (attempt - 1), 8))
                    continue
                break

            if websocket is not None:
                try:
                    await websocket.send_json({"type": "report", "output": response})
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        f"Failed to send non-streaming fallback response to websocket: {exc}"
                    )

            if cost_callback:
                llm_costs = estimate_llm_cost(str(messages), response)
                cost_callback(llm_costs)

            return response

    logging.error(f"Failed to get response from {llm_provider} API")
    raise RuntimeError(f"Failed to get response from {llm_provider} API") from last_exception


async def construct_subtopics(
    task: str,
    data: str,
    config,
    subtopics: list = [],
    prompt_family: type[PromptFamily] | PromptFamily = PromptFamily,
    **kwargs
) -> list:
    """
    Construct subtopics based on the given task and data.

    Args:
        task (str): The main task or topic.
        data (str): Additional data for context.
        config: Configuration settings.
        subtopics (list, optional): Existing subtopics. Defaults to [].
        prompt_family (PromptFamily): Family of prompts
        **kwargs: Additional keyword arguments.

    Returns:
        list: A list of constructed subtopics.
    """
    try:
        parser = PydanticOutputParser(pydantic_object=Subtopics)

        prompt = PromptTemplate(
            template=prompt_family.generate_subtopics_prompt(),
            input_variables=["task", "data", "subtopics", "max_subtopics", "language"],
            partial_variables={
                "format_instructions": parser.get_format_instructions()},
        )

        provider_kwargs = {'model': config.smart_llm_model}

        if config.llm_kwargs:
            provider_kwargs.update(config.llm_kwargs)

        if config.smart_llm_model in SUPPORT_REASONING_EFFORT_MODELS:
            provider_kwargs['reasoning_effort'] = ReasoningEfforts.High.value
        else:
            provider_kwargs['temperature'] = config.temperature
            provider_kwargs['max_tokens'] = config.smart_token_limit

        provider = get_llm(config.smart_llm_provider, **provider_kwargs)

        model = provider.llm

        chain = prompt | model | parser

        output = await chain.ainvoke({
            "task": task,
            "data": data,
            "subtopics": subtopics,
            "max_subtopics": config.max_subtopics,
            "language": config.language,
        }, **kwargs)

        return output

    except Exception as e:
        print("Exception in parsing subtopics : ", e)
        logging.getLogger(__name__).error("Exception in parsing subtopics : \n {e}")
        return subtopics
