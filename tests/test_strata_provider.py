"""strata: provider: Strata's local Qwen server, through the real HTTP path."""

import asyncio
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from freefall.commands import NORM1000, PIXELS, model_space
from freefall.config import Config
from freefall.providers import get_provider
from freefall.providers.strata import DEFAULT_STRATA_URL, StrataProvider, strata_space
from freefall.types import Frame, Message


class StrataLike(BaseHTTPRequestHandler):
    requests: list = []
    key = ""
    word = "MAIL"  # what the fake "reads" on the test picture

    def log_message(self, *args):
        pass

    def _json(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.key and self.headers.get("Authorization") != f"Bearer {self.key}":
            return self._json(401, {"error": {"message": "invalid api key"}})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": "Qwen3.6-35B-A3B", "object": "model"}]})
        self._json(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"auth": self.headers.get("Authorization"), "body": body})
        if self.key and self.headers.get("Authorization") != f"Bearer {self.key}":
            raw = json.dumps({"error": {"message": "invalid api key"}}).encode()
            self.send_response(401)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        asks_word = "What word" in json.dumps(body["messages"])
        first, second = (self.word, "") if asks_word else ("click 500 ", "923\n")
        for c in (
            {"choices": [{"index": 0, "delta": {"content": first}}]},
            {"choices": [{"index": 0, "delta": {"content": second}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ):
            self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def server(monkeypatch):
    for name in ("FREEFALL_STRATA_API_KEY", "STRATA_API_KEY", "FREEFALL_STRATA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    StrataLike.requests, StrataLike.key, StrataLike.word = [], "", "MAIL"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), StrataLike)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def frame():
    buf = io.BytesIO()
    Image.new("RGB", (64, 40), (30, 120, 200)).save(buf, "JPEG")
    return Frame(jpeg=buf.getvalue(), width=1280, height=800, t=0.0)


def collect(provider):
    async def go():
        msgs = [Message("system", "You control a Mac."), Message("user", "open Notes")]
        return "".join([t async for t in provider.stream(msgs, images=[frame()])])

    return asyncio.run(go())


def test_spec_defaults_to_strata_on_its_own_port(monkeypatch):
    monkeypatch.delenv("FREEFALL_STRATA_BASE_URL", raising=False)
    p = get_provider("strata:", Config())
    assert isinstance(p, StrataProvider)
    assert p.name == "strata:strata" and p.base_url == DEFAULT_STRATA_URL
    assert p.supports_images and p.coordinate_space == NORM1000
    assert get_provider("strata:qwen36", Config()).name == "strata:qwen36"


def test_qwen_requests_with_thinking_off_and_the_screenshot(server):
    p = StrataProvider("strata", None, server)
    assert collect(p) == "click 500 923\n"
    body = StrataLike.requests[0]["body"]
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["stream"] is True
    parts = [part for m in body["messages"] if isinstance(m["content"], list) for part in m["content"]]
    assert any(part.get("type") == "image_url" for part in parts)
    assert StrataLike.requests[0]["auth"] is None  # no key configured, none sent


def test_key_comes_from_strata_api_key(server, monkeypatch):
    StrataLike.key = "k-123"
    monkeypatch.setenv("STRATA_API_KEY", "k-123")
    assert collect(StrataProvider("strata", None, server)) == "click 500 923\n"
    assert StrataLike.requests[0]["auth"] == "Bearer k-123"


def test_thinking_on_sends_no_switches(server):
    p = StrataProvider("strata", None, server, think=True)
    collect(p)
    body = StrataLike.requests[0]["body"]
    assert "reasoning_effort" not in body and "chat_template_kwargs" not in body


def test_config_base_url_and_coordinate_override(server, monkeypatch):
    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", server)
    cfg = Config()
    p = get_provider("strata:", cfg)
    assert p.base_url == server
    cfg.coordinate_space = "pixels"
    assert get_provider("strata:", cfg).coordinate_space == PIXELS


def test_remote_cleartext_strata_is_refused(monkeypatch):
    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", "http://192.168.1.20:8080/v1")
    monkeypatch.delenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", raising=False)
    with pytest.raises(Exception) as err:
        get_provider("strata:", Config())
    assert "cleartext" in str(err.value)


def test_coordinate_spaces_for_strata_models():
    for model in ("strata", "qwen36", "Qwen3.6-35B-A3B", "Qwen4-35B-A3B", "qwen3.8-flash-next"):
        assert strata_space(model) == NORM1000
    assert model_space("Qwen4-35B-A3B") == NORM1000
    assert strata_space("Inkling-2-Mini") == PIXELS


def test_strata_check_reports_model_pictures_and_grid(server, monkeypatch, capsys):
    from freefall.cli import main

    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", server)
    assert main(["strata", "check"]) == 0
    out = capsys.readouterr().out
    assert "Qwen3.6-35B-A3B" in out and "reads screenshots" in out and "norm1000" in out
    assert "freefall setup --planner strata" in out


def test_strata_check_explains_what_is_wrong(server, monkeypatch, capsys):
    from freefall import strata_cmd

    lines = []
    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", server)
    StrataLike.word = "I cannot see images"
    assert strata_cmd.check(Config(), lines.append) is False
    assert "--vision on" in lines[-1]
    StrataLike.key = "secret"
    lines.clear()
    assert strata_cmd.check(Config(), lines.append) is False
    assert "STRATA_API_KEY" in lines[0] and "secret" not in lines[0]
    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", "http://127.0.0.1:9/v1")
    lines.clear()
    assert strata_cmd.check(Config(), lines.append) is False
    assert "strata launch" in lines[0]


def test_setup_planner_strata_saves_and_checks(server, tmp_path, monkeypatch, capsys):
    from freefall.cli import main

    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", server)
    path = tmp_path / "config.toml"
    assert main(["setup", "--planner", "strata", "--no-gemini-link", "--config", str(path)]) == 0
    assert 'provider = "strata:"' in path.read_text()
    assert "max_edge = 1024" in path.read_text()  # fewer image tokens, faster Qwen steps
    assert "reads screenshots" in capsys.readouterr().out


def test_setup_keeps_a_screenshot_size_the_user_chose(server, tmp_path, monkeypatch):
    from freefall.cli import main

    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", server)
    path = tmp_path / "config.toml"
    path.write_text("max_edge = 1600\n")
    assert main(["setup", "--planner", "strata", "--no-gemini-link", "--config", str(path)]) == 0
    assert "max_edge = 1600" in path.read_text() and "1024" not in path.read_text()
