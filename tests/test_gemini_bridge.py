"""Offline tests for the Gemini account bridge CLI and tunnel helpers."""

from __future__ import annotations

import argparse
import io
import re
import time
from types import SimpleNamespace

import pytest

from freefall.gemini_bridge import (
    BridgeError,
    CloudflaredTunnel,
    TailscaleTunnel,
    add_parser,
    bridge_instructions,
    cloudflared_argv,
    cmd_gemini_bridge,
    generate_pin,
    parse_cloudflared_url,
    public_url_via_tunnel,
    serve_gemini_bridge,
    tailscale_funnel_argv,
    tailscale_url_from_status,
)


class FakeProc:
    def __init__(self, lines: list[str]):
        self.stdout = io.StringIO("\n".join(lines) + ("\n" if lines else ""))
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.argv_seen: list[str] | None = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode or 0

    def kill(self):
        self.killed = True
        self.returncode = -9


class BlockingStream:
    def readline(self):
        time.sleep(0.3)
        return ""

    def close(self):
        pass


class BlockingProc(FakeProc):
    def __init__(self):
        self.stdout = BlockingStream()
        self.returncode = None
        self.terminated = False
        self.killed = False

    def readline(self):  # pragma: no cover - not used
        return ""


def test_parse_cloudflared_url_and_argv():
    out = "INF +--------------------------------------------------------------------------------------------+\nINF |  https://Pretty-Blue-Cat-42.trycloudflare.com  |\n"
    assert parse_cloudflared_url(out) == "https://pretty-blue-cat-42.trycloudflare.com"
    assert parse_cloudflared_url("nothing here") is None
    assert parse_cloudflared_url("https://evil.example") is None
    assert parse_cloudflared_url("https://abc.trycloudflare.com.evil.example") is None
    assert parse_cloudflared_url("https://abc.trycloudflare.com/path") == "https://abc.trycloudflare.com"
    assert parse_cloudflared_url(None) is None  # type: ignore[arg-type]
    argv = cloudflared_argv(8766, "/opt/homebrew/bin/cloudflared")
    assert argv == [
        "/opt/homebrew/bin/cloudflared",
        "tunnel",
        "--url",
        "http://127.0.0.1:8766",
        "--no-autoupdate",
    ]


def test_cloudflared_tunnel_returns_url_and_stops_process():
    proc = FakeProc(["INF starting", "INF |  https://abc-try.trycloudflare.com  |", "later line"])
    seen: list[list[str]] = []

    def spawn(argv):
        seen.append(argv)
        proc.argv_seen = argv
        return proc

    tunnel = CloudflaredTunnel(8766, "/usr/bin/cloudflared", spawn=spawn, timeout=5)
    assert tunnel.start() == "https://abc-try.trycloudflare.com"
    assert tunnel.url == "https://abc-try.trycloudflare.com"
    assert seen == [["/usr/bin/cloudflared", "tunnel", "--url", "http://127.0.0.1:8766", "--no-autoupdate"]]
    tunnel.stop()
    assert proc.terminated and not proc.killed
    assert tunnel.proc is None
    tunnel.stop()  # idempotent


def test_cloudflared_tunnel_errors_are_plain():
    proc = FakeProc(["booting", "ERROR could not register tunnel"])
    with pytest.raises(BridgeError, match="stopped before printing a public URL"):
        CloudflaredTunnel(8766, "cloudflared", spawn=lambda argv: proc, timeout=5).start()
    assert proc.terminated

    with pytest.raises(BridgeError, match="did not print a public URL"):
        CloudflaredTunnel(8766, "cloudflared", spawn=lambda argv: BlockingProc(), timeout=0.05).start()

    def fail(argv):
        raise FileNotFoundError("cloudflared")

    with pytest.raises(BridgeError, match="could not start cloudflared"):
        CloudflaredTunnel(8766, "cloudflared", spawn=fail).start()


def test_tailscale_tunnel_uses_funnel_and_status():
    calls: list[list[str]] = []
    status = {"Self": {"DNSName": "my-mac.tail1234.ts.net."}}

    def run(argv, **kw):
        calls.append(argv)
        if argv[1:2] == ["status"]:
            return SimpleNamespace(returncode=0, stdout=__import__("json").dumps(status), stderr="")
        return SimpleNamespace(returncode=0, stdout="Funnel started", stderr="")

    t = TailscaleTunnel(8766, "/usr/bin/tailscale", run=run)
    assert t.start() == "https://my-mac.tail1234.ts.net"
    assert calls[0] == ["/usr/bin/tailscale", "funnel", "--bg", "--yes", "8766"]
    assert calls[1] == ["/usr/bin/tailscale", "status", "--json"]
    t.stop()
    assert calls[-1] == ["/usr/bin/tailscale", "funnel", "--bg", "--yes", "8766", "off"]
    t.stop()  # idempotent: no second off


def test_tailscale_helpers_and_failures():
    assert tailscale_url_from_status({"Self": {"DNSName": "Box.Example.ts.net."}}) == "https://box.example.ts.net"
    assert tailscale_url_from_status({"Self": {"DNSName": "-bad.ts.net"}}) is None
    assert tailscale_url_from_status({}) is None
    assert tailscale_funnel_argv(9, "ts") == ["ts", "funnel", "--bg", "--yes", "9"]

    def bad(argv, **kw):
        return SimpleNamespace(returncode=1, stdout="", stderr="funnel is not enabled for this tailnet")

    with pytest.raises(BridgeError, match="tailscale funnel failed: funnel is not enabled"):
        TailscaleTunnel(8766, "tailscale", run=bad).start()

    calls: list[list[str]] = []

    def bad_json(argv, **kw):
        calls.append(argv)
        if argv[1] == "funnel":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="not json", stderr="")

    t = TailscaleTunnel(8766, "tailscale", run=bad_json)
    with pytest.raises(BridgeError, match="MagicDNS"):
        t.start()
    assert not t.started
    # The background Funnel was turned off after the URL lookup failed.
    assert calls[-1] == ["tailscale", "funnel", "--bg", "--yes", "8766", "off"]


def test_public_url_via_tunnel_auto_and_errors():
    proc = FakeProc(["INF |  https://auto-pick.trycloudflare.com  |"])

    def spawn(argv):
        return proc

    url, handle, note = public_url_via_tunnel(
        8766,
        "auto",
        which=lambda n: "/usr/bin/cloudflared" if n == "cloudflared" else "/usr/bin/tailscale",
        spawn=spawn,
    )
    try:
        assert url == "https://auto-pick.trycloudflare.com"
        assert "changes each run" in note
    finally:
        handle.stop()

    with pytest.raises(BridgeError, match="no tunnel tool found"):
        public_url_via_tunnel(8766, "auto", which=lambda n: None)
    with pytest.raises(BridgeError, match="cloudflared was not found"):
        public_url_via_tunnel(8766, "cloudflared", which=lambda n: None)
    with pytest.raises(BridgeError, match="tailscale was not found"):
        public_url_via_tunnel(8766, "tailscale", which=lambda n: None)
    with pytest.raises(BridgeError, match="needs --public-url"):
        public_url_via_tunnel(8766, "none")
    with pytest.raises(BridgeError, match="unknown tunnel"):
        public_url_via_tunnel(8766, "wireguard")


def test_instructions_include_url_pin_and_gemini_steps():
    text = bridge_instructions("https://mac.tail.ts.net/", "123456", note="A note.")
    assert "MCP Server URL: https://mac.tail.ts.net/mcp" in text
    assert "Pairing PIN: 123456" in text
    assert "gemini.google.com/devmode" in text
    assert "not Antigravity quota" in text
    assert "Ctrl+C" in text and "Note: A note." in text
    with pytest.raises(ValueError):
        bridge_instructions("http://public.example")

    pins = {generate_pin() for _ in range(20)}
    assert all(re.fullmatch(r"\d{6}", p) for p in pins) and len(pins) > 1


def test_serve_gemini_bridge_with_manual_public_url(tmp_path):
    out = io.StringIO()
    served: list[object] = []

    def fake_serve(server):
        served.append(server)

    code = serve_gemini_bridge(
        public_url="https://my-mac.tailnet.ts.net",
        tunnel="none",
        port=8766,
        pin="",
        state_path=tmp_path / "oauth.json",
        serve=fake_serve,
        out=out,
    )
    assert code == 0 and len(served) == 1
    text = out.getvalue()
    pin = re.search(r"Pairing PIN: (\d{6})", text).group(1)
    assert "MCP Server URL: https://my-mac.tailnet.ts.net/mcp" in text
    assert "@Freefall" in text and "not Antigravity quota" in text
    server = served[0]
    provider = server.oauth_provider
    assert provider is not None
    assert provider.validate_access_token("nope") is None
    assert provider.authorization_server_metadata()["issuer"] == "https://my-mac.tailnet.ts.net"
    assert provider.protected_resource_metadata()["resource"] == "https://my-mac.tailnet.ts.net/mcp"
    # The PIN is not in the server's default state until someone completes OAuth.
    assert pin and "Pairing PIN" in text


def test_serve_gemini_bridge_with_fake_cloudflared_and_cleanup(tmp_path):
    proc = FakeProc(["INF starting", "INF |  https://bridge-test.trycloudflare.com  |"])
    out = io.StringIO()
    served: list[object] = []

    code = serve_gemini_bridge(
        tunnel="cloudflared",
        port=8766,
        state_path=tmp_path / "oauth.json",
        serve=lambda server: served.append(server),
        out=out,
        which=lambda name: "/usr/local/bin/cloudflared" if name == "cloudflared" else None,
        spawn=lambda argv: proc,
    )
    assert code == 0
    assert proc.terminated  # tunnel stopped after serve returned
    assert "MCP Server URL: https://bridge-test.trycloudflare.com/mcp" in out.getvalue()
    assert "URL changes each run" in out.getvalue()
    assert len(served) == 1
    assert served[0].oauth_provider.public_url == "https://bridge-test.trycloudflare.com"
    # Host header from the tunnel is allowed by MCP transport security, loopback still too.
    security = served[0].settings.transport_security
    assert security.enable_dns_rebinding_protection
    assert "bridge-test.trycloudflare.com" in security.allowed_hosts
    assert "bridge-test.trycloudflare.com:*" in security.allowed_hosts


def test_serve_gemini_bridge_errors_before_starting(tmp_path):
    called = []

    def fake_serve(server):  # pragma: no cover - must not run
        called.append(server)

    common = dict(state_path=tmp_path / "oauth.json", serve=fake_serve, out=io.StringIO())
    with pytest.raises(BridgeError, match="needs --public-url"):
        serve_gemini_bridge(tunnel="none", **common)
    with pytest.raises(BridgeError, match="either --public-url or a tunnel"):
        serve_gemini_bridge(tunnel="cloudflared", public_url="https://x.example.ts.net", **common)
    with pytest.raises(BridgeError, match="loopback"):
        serve_gemini_bridge(host="0.0.0.0", public_url="https://x.example.ts.net", **common)
    with pytest.raises(BridgeError, match="PIN"):
        serve_gemini_bridge(public_url="https://x.example.ts.net", pin="123", **common)
    with pytest.raises(BridgeError, match="no tunnel tool found"):
        serve_gemini_bridge(tunnel="auto", which=lambda n: None, **common)
    assert called == []


def test_cli_parser_hook_and_error_exit(tmp_path, capsys):
    parser = argparse.ArgumentParser(prog="freefall")
    sub = parser.add_subparsers(dest="command")
    add_parser(sub)
    args = parser.parse_args(
        ["gemini-bridge", "--port", "9999", "--tunnel", "none", "--public-url", "https://x.example/"]
    )
    assert args.command == "gemini-bridge" and args.port == 9999 and args.tunnel == "none"
    assert callable(args.func)

    # Missing public URL with tunnel none: plain error, exit code 2, nothing started.
    bad = parser.parse_args(["gemini-bridge", "--tunnel", "none", "--state-path", str(tmp_path / "s.json")])
    assert cmd_gemini_bridge(bad) == 2
    assert "error:" in capsys.readouterr().err

    default = parser.parse_args(["gemini-bridge"])
    assert default.host == "127.0.0.1" and default.port == 8766 and default.tunnel == "auto" and default.pin == ""
