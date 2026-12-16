"""Qwen3.5-35B-A3B payload, thinking switch, sampling and 400 fallback for `colab:`."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.config import Config
from freefall.providers import _http, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame

FRAME = Frame(b"jpg", 4, 2, 0.0)
MSGS = [Message("system", "sys"), Message("user", "do it")]
BASE = "https://abc.trycloudflare.com/v1"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in (
        "FREEFALL_COLAB_BASE_URL",
        "FREEFALL_COLAB_API_KEY",
        "COLAB_API_KEY",
        "FREEFALL_COLAB_THINK",
        "FREEFALL_COLAB_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(tmp_path / "none.json"))
    return monkeypatch


@pytest.fixture
def mock(monkeypatch):
    seen = []
    clients = []

    def install(handler):
        def wrapped(request):
            seen.append(request)
            return handler(request)

        c = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
        clients.append(c)
        monkeypatch.setattr(_http, "client", lambda base_url="": c)
        return seen

    return install


def sse(events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def collect(provider, images=(FRAME,), max_tokens=50):
    async def go():
        return [c async for c in provider.stream(MSGS, images=images, max_tokens=max_tokens)]

    return asyncio.run(go())


def payload_for(provider):
    return provider.payload(MSGS, [FRAME], 50)


def provider(clean_env, **cfg_kw):
    clean_env.setenv("FREEFALL_COLAB_BASE_URL", BASE)
    clean_env.setenv("FREEFALL_COLAB_API_KEY", "colab-key")
    return get_provider("colab:qwen3.5-35b-a3b", Config(**cfg_kw))


def test_non_thinking_payload_uses_qwen_sampling_and_keeps_image(clean_env):
    body = payload_for(provider(clean_env))
    assert body["model"] == "qwen3.5-35b-a3b"
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["max_tokens"] == 50
    assert body["temperature"] == 0.7
    assert body["top_p"] == 0.8 and body["top_k"] == 20 and body["presence_penalty"] == 1.5
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    last = body["messages"][-1]
    assert isinstance(last["content"], list)
    assert last["content"][0]["type"] == "image_url"
    assert last["content"][0]["image_url"]["url"] == FRAME.data_url()
    assert last["content"][1] == {"type": "text", "text": "do it"}
    assert body["messages"][0] == {"role": "system", "content": "sys"}


def test_thinking_mode_payload_has_no_enable_thinking_false(clean_env):
    body = payload_for(provider(clean_env, colab_think=True))
    assert body["temperature"] == 1.0 and body["top_p"] == 0.95
    assert body["top_k"] == 20 and body["presence_penalty"] == 1.5
    assert "chat_template_kwargs" not in body
    assert "enable_thinking" not in json.dumps(body)


def test_stream_sends_tuned_payload_and_ignores_reasoning_deltas(mock, clean_env):
    seen = mock(
        lambda r: sse(
            [
                {"choices": [{"delta": {"role": "assistant", "content": None, "reasoning_content": "hidden"}}]},
                {"choices": [{"delta": {"reasoning_content": "still hidden"}}]},
                {"choices": [{"delta": {"content": "click 640 "}}]},
                {"choices": [{"delta": {"content": "320\n"}}], "usage": {"prompt_tokens": 21, "completion_tokens": 4}},
            ]
        )
    )
    p = provider(clean_env)
    assert collect(p) == ["click 640 ", "320\n"]
    assert len(seen) == 1
    req = seen[0]
    assert str(req.url) == f"{BASE}/chat/completions"
    assert req.headers["authorization"] == "Bearer colab-key"
    body = json.loads(req.content)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["top_k"] == 20 and body["top_p"] == 0.8 and body["temperature"] == 0.7
    assert body["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert p.timing.first_token_at is not None and p.timing.done_at is not None
    assert (p.timing.input_tokens, p.timing.output_tokens) == (21, 4)


def test_400_retry_strips_optional_fields_once_and_remembers_plain_payload(mock, clean_env):
    seen_bodies = []

    def handler(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(400, json={"error": {"message": "unknown field top_k"}})
        return sse([{"choices": [{"delta": {"content": "click 10 20\n"}}]}])

    mock(handler)
    p = provider(clean_env)
    assert collect(p) == ["click 10 20\n"]
    assert len(seen_bodies) == 2
    tuned, fallback = seen_bodies
    assert tuned["chat_template_kwargs"] == {"enable_thinking": False}
    assert tuned["top_k"] == 20 and tuned["top_p"] == 0.8 and tuned["presence_penalty"] == 1.5
    assert "chat_template_kwargs" not in fallback
    for key in ("top_p", "top_k", "presence_penalty", "chat_template_kwargs"):
        assert key not in fallback
    # The base shape is kept: messages, image, stream, max_tokens, temperature.
    assert fallback["model"] == "qwen3.5-35b-a3b"
    assert fallback["stream"] is True and fallback["max_tokens"] == 50
    assert "temperature" in fallback and fallback["stream_options"] == {"include_usage": True}
    assert fallback["messages"][-1]["content"][0]["type"] == "image_url"

    # The next turn goes straight to the plain payload (no second 400).
    assert collect(p) == ["click 10 20\n"]
    assert len(seen_bodies) == 3
    assert "chat_template_kwargs" not in seen_bodies[2] and "top_k" not in seen_bodies[2]
    assert "temperature" in seen_bodies[2]


def test_second_400_is_not_retried_and_no_text_after_yield_is_retried(mock, clean_env):
    calls = []

    def always_400(request):
        calls.append(request)
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    mock(always_400)
    with pytest.raises(ProviderError, match="HTTP 400"):
        collect(provider(clean_env))
    assert len(calls) == 2  # one tuned attempt, one plain retry, then stop

    # A 400 or stream error after text was already yielded is never retried.
    seen = []

    def midstream(request):
        seen.append(request)
        return sse(
            [{"choices": [{"delta": {"content": "click 1 1\n"}}]}, {"error": {"message": "HTTP 400 from upstream"}}]
        )

    clean_env.setattr(_http, "client", lambda base_url="": httpx.AsyncClient(transport=httpx.MockTransport(midstream)))
    with pytest.raises(ProviderError, match="colab error"):
        collect(provider(clean_env))
    assert len(seen) == 1


def test_plain_fallback_still_works_when_thinking_was_requested(clean_env, mock):
    seen_bodies = []

    def handler(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(400, json={"error": {"message": "top_k unsupported"}})
        return sse([{"choices": [{"delta": {"content": 'done "ok"\n'}}]}])

    mock(handler)
    p = provider(clean_env, colab_think=True)
    assert collect(p) == ['done "ok"\n']
    assert seen_bodies[0]["temperature"] == 1.0 and "chat_template_kwargs" not in seen_bodies[0]
    assert "top_k" not in seen_bodies[1] and seen_bodies[1]["temperature"] == 1.0


def test_server_401_is_sanitized_and_not_retried(mock, clean_env):
    seen = mock(lambda r: httpx.Response(401, json={"error": {"message": "bad key colab-key"}}))
    p = provider(clean_env)
    with pytest.raises(ProviderError) as e:
        collect(p)
    assert "401" in str(e.value) and "colab-key" not in str(e.value)
    assert len(seen) == 1
