import pytest

from gpt_researcher.utils import llm


class _Websocket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(payload)


class _Provider:
    def __init__(self):
        self.calls = []

    async def get_chat_response(self, messages, stream, websocket=None, **kwargs):
        self.calls.append((stream, websocket))
        if stream:
            return ""
        return "Generated report body"


@pytest.mark.asyncio
async def test_create_chat_completion_falls_back_when_streaming_is_empty(monkeypatch):
    provider = _Provider()
    websocket = _Websocket()

    monkeypatch.setattr(llm, "get_llm", lambda llm_provider, **kwargs: provider)

    response = await llm.create_chat_completion(
        messages=[{"role": "user", "content": "Write a report"}],
        model="test-model",
        llm_provider="test-provider",
        stream=True,
        websocket=websocket,
    )

    assert response == "Generated report body"
    assert provider.calls == [(True, websocket), (False, None)]
    assert websocket.messages == [
        {"type": "report", "output": "Generated report body"}
    ]
