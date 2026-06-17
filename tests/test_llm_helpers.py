"""Smoke test for the new helpers in gpt_researcher.utils.llm."""
from gpt_researcher.utils.llm import (
    _extract_affordable_max_tokens,
    _is_non_retryable_llm_error,
    _websocket_is_closed,
)


def test_parse_402_credit_error() -> None:
    err = (
        "Error code: 402 - {'error': {'message': 'This request requires more "
        "credits, or fewer max_tokens. You requested up to 6000 tokens, but "
        "can only afford 5219. To increase, visit "
        "https://openrouter.ai/settings/credits and upgrade to a paid "
        "account', 'code': 402}}"
    )
    n = _extract_affordable_max_tokens(err)
    assert n is not None
    # 5219 * 0.95 = 4958.05 -> int -> 4958
    assert 4900 <= n <= 5000, f"expected ~4958 got {n}"


def test_unparseable_message_returns_none() -> None:
    assert _extract_affordable_max_tokens("totally unrelated") is None
    assert _extract_affordable_max_tokens("") is None


def test_402_is_non_retryable() -> None:
    assert _is_non_retryable_llm_error(
        Exception("Error code: 402 - Payment Required")
    )


def test_transient_error_is_retryable() -> None:
    assert not _is_non_retryable_llm_error(
        Exception("Error 500 Internal Server Error")
    )
    assert not _is_non_retryable_llm_error(
        Exception("Upstream service temporarily unavailable")
    )


def test_websocket_state_detection() -> None:
    class _State:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeWSConnected:
        client_state = _State("CONNECTED")

    class FakeWSClosed:
        client_state = _State("DISCONNECTED")

    class FakeWSNoState:
        client_state = None

    assert not _websocket_is_closed(FakeWSConnected())
    assert _websocket_is_closed(FakeWSClosed())
    assert not _websocket_is_closed(FakeWSNoState())
    assert not _websocket_is_closed(None)


if __name__ == "__main__":
    test_parse_402_credit_error()
    test_unparseable_message_returns_none()
    test_402_is_non_retryable()
    test_transient_error_is_retryable()
    test_websocket_state_detection()
    print("all llm tests ok")
