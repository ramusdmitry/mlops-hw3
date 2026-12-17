"""Check the real parser with synthetic SSE frames and no network access."""
import json
import time

import httpx
import pytest

from nimbus_agent.agent_app.llm_client import LLMError, OpenAICompatibleLLMClient
from nimbus_agent.config import RuntimeSettings, load_agent_config


@pytest.mark.parametrize("finish", ["stop", "length", None])
async def test_provider_stream_completion(monkeypatch, finish):
    frames = [
        {"choices": [{"delta": {"content": "часть "}}]},
        {"choices": [{"delta": {"content": "ответа"}, "finish_reason": finish}]},
    ]
    text = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    if finish:
        text += "data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=text))
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=transport, **kw))
    config, _, _ = load_agent_config("baseline", RuntimeSettings())
    llm = OpenAICompatibleLLMClient(config, "offline")
    chunks = []

    async def on_text(piece):
        chunks.append(piece)

    call = llm.stream_chat([], [], on_text, time.monotonic() + 3)
    if finish == "stop":
        result = await call
        assert result.content == "часть ответа"
    else:
        with pytest.raises(LLMError, match="Incomplete provider stream"):
            await call
    assert chunks == ["часть ", "ответа"]
