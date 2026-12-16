"""The colab: provider against a real local HTTP server that streams like llama-server.

No GPU or network: a stdlib server on 127.0.0.1 speaks the OpenAI chat
completions SSE format the way llama-server (and vLLM) do, including an empty
first delta, a usage chunk and `data: [DONE]`.
"""

import asyncio
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from freefall.colab import ColabProfile, save_profile
from freefall.providers import colab as colab_provider
from freefall.types import Frame, Message


class LlamaServerLike(BaseHTTPRequestHandler):
    requests: list = []
    reject_extras = False
    replies: list = []  # per request; default: one click
    key = "test-key-123"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/v1/models":
            if self.headers.get("Authorization") != f"Bearer {self.key}":
                return self._json(401, {"error": {"message": "Invalid API Key"}})
            return self._json(200, {"object": "list", "data": [{"id": "qwen3.5-35b-a3b", "object": "model"}]})
        self._json(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"auth": self.headers.get("Authorization"), "body": body})
        if self.headers.get("Authorization") != f"Bearer {self.key}":
            return self._json(401, {"error": {"message": "Invalid API Key", "type": "authentication_error"}})
        if type(self).reject_extras and "chat_template_kwargs" in body:
            return self._json(400, {"error": {"message": "unknown field chat_template_kwargs"}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        reply = type(self).replies.pop(0) if type(self).replies else "click 640 400\n"
        pieces = [reply[i : i + 7] for i in range(0, len(reply), 7)]
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]},
            *({"choices": [{"index": 0, "delta": {"content": p}}]} for p in pieces),
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 1234, "completion_tokens": 6}},
        ]
        for c in chunks:
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")

    def _json(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def server():
    LlamaServerLike.requests = []
    LlamaServerLike.reject_extras = False
    LlamaServerLike.replies = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), LlamaServerLike)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def frame():
    buf = io.BytesIO()
    Image.new("RGB", (64, 40), (30, 120, 200)).save(buf, "JPEG")
    return Frame(jpeg=buf.getvalue(), width=1280, height=800, t=0.0)


def collect(provider, images):
    async def go():
        msgs = [Message("system", "You control a Mac."), Message("user", "open Safari")]
        return "".join([t async for t in provider.stream(msgs, images=images)])

    return asyncio.run(go())


def test_saved_profile_drives_a_llama_server_like_endpoint(server, tmp_path, monkeypatch):
    for name in ("FREEFALL_COLAB_BASE_URL", "FREEFALL_COLAB_API_KEY", "COLAB_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(tmp_path / "colab.json"))
    save_profile(
        ColabProfile(
            base_url=server, api_key=LlamaServerLike.key, backend="llamacpp", gpu="Tesla T4", model="qwen3.5-35b-a3b"
        ),
        tmp_path / "colab.json",
    )
    provider = colab_provider.create("default")
    out = collect(provider, [frame()])
    assert out == "click 640 400\n"
    req = LlamaServerLike.requests[-1]
    assert req["auth"] == f"Bearer {LlamaServerLike.key}"
    body = req["body"]
    assert body["model"] == "qwen3.5-35b-a3b" and body["stream"] is True
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    images = [
        part
        for m in body["messages"]
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") == "image_url"
    ]
    assert len(images) == 1 and images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert provider.timing.input_tokens == 1234 and provider.timing.first_token_at is not None


def test_plain_retry_when_server_rejects_qwen_extras(server, monkeypatch):
    LlamaServerLike.reject_extras = True
    provider = colab_provider.ColabProvider("qwen3.5-35b-a3b", LlamaServerLike.key, server)
    assert collect(provider, [frame()]) == "click 640 400\n"
    bodies = [r["body"] for r in LlamaServerLike.requests]
    assert "chat_template_kwargs" in bodies[0] and "chat_template_kwargs" not in bodies[1]
    # Later turns go straight to the plain payload.
    collect(provider, [])
    assert "chat_template_kwargs" not in LlamaServerLike.requests[-1]["body"]


def test_wrong_key_is_reported_without_leaking_it(server):
    provider = colab_provider.ColabProvider("qwen3.5-35b-a3b", "wrong-key-should-not-print", server)
    with pytest.raises(Exception) as err:
        collect(provider, [])
    assert "401" in str(err.value) and "wrong-key-should-not-print" not in str(err.value)


def test_colab_connect_probes_the_endpoint(server, tmp_path, capsys, monkeypatch):
    from freefall.cli import main

    profile = tmp_path / "p.json"
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(profile))
    code = main(["colab", "connect", "--url", server, "--api-key", LlamaServerLike.key])
    out = capsys.readouterr().out
    assert code == 0, out
    assert profile.exists() and LlamaServerLike.key not in out


def test_brain_loop_plans_with_colab_qwen_and_acts_in_dry_run(server):
    """The whole planning loop: Qwen's streamed lines pass the gate and dispatch."""
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.decide.local import LocalDecider
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch
    from freefall.types import DisplayGeometry

    LlamaServerLike.replies = ['click 640 400\ntype "weather in Paris"\nkey return\ndone "searched"\n']
    clock = SessionClock()
    ring = FrameRing()
    f = frame()
    f.t = clock.now()
    f.display = DisplayGeometry(1, 0, 0, 1440, 900, 2.0)
    ring.push(f)
    backend = DryRunBackend()
    ks = KillSwitch()
    decider = LocalDecider()
    brain = Brain(
        provider=colab_provider.ColabProvider("qwen3.5-35b-a3b", LlamaServerLike.key, server),
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(max_turns=2),
        printer=lambda msg: None,
    )
    result = asyncio.run(brain.run("search the weather in Paris"))
    assert result.status == "done", result
    kinds = [e.kind for e in backend.posted]
    assert kinds[:3] == ["mouse_move", "mouse_down", "mouse_up"]
    assert "unicode" in kinds and "key_down" in kinds
    body = LlamaServerLike.requests[0]["body"]
    assert any(isinstance(m.get("content"), list) for m in body["messages"])  # the screenshot went along
