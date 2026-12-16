"""Gemini account bridge: expose Freefall's MCP server to Gemini as a custom app.

Google's Gemini app can connect to a remote MCP server over public HTTPS with
OAuth 2.1. This helper starts a local OAuth-protected Freefall MCP server,
puts it behind a public HTTPS tunnel (Cloudflare quick tunnel or Tailscale
Funnel) or uses a public URL the user already has, and prints the MCP URL and
a one-time pairing PIN.

This is the workaround that uses the user's Gemini app (their Google account
and Gemini quota), not Antigravity quota: Gemini CLI's "Login with Google"
stopped serving consumer accounts on 18 June 2026. See
docs/gemini-account-bridge.md for limits and setup steps.
"""

from __future__ import annotations

import asyncio
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, TextIO

from .mcp.oauth import normalize_public_url

DEFAULT_PORT = 8766
DEFAULT_HOST = "127.0.0.1"
TUNNEL_CHOICES = ("auto", "cloudflared", "tailscale", "none")
TUNNEL_TIMEOUT_S = 40.0

_CLOUDFLARED_URL_RE = re.compile(
    r"https://[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.trycloudflare\.com(?![a-z0-9.-])", re.IGNORECASE
)


class BridgeError(RuntimeError):
    """A bridge setup problem explained in plain words."""


# --------------------------------------------------------------------- helpers
def parse_cloudflared_url(text: str) -> str | None:
    """First Cloudflare quick-tunnel URL in `text`, lowercased, or None."""
    if not isinstance(text, str):
        return None
    match = _CLOUDFLARED_URL_RE.search(text)
    return match.group(0).lower() if match else None


def cloudflared_argv(port: int, binary: str = "cloudflared") -> list[str]:
    return [binary, "tunnel", "--url", f"http://127.0.0.1:{int(port)}", "--no-autoupdate"]


def tailscale_funnel_argv(port: int, binary: str = "tailscale") -> list[str]:
    # --yes accepts first-run prompts non-interactively; --bg keeps it running.
    return [binary, "funnel", "--bg", "--yes", str(int(port))]


def tailscale_url_from_status(data: Any) -> str | None:
    """Public HTTPS URL from `tailscale status --json` (Self.DNSName), or None."""
    if not isinstance(data, dict):
        return None
    self_row = data.get("Self")
    dns = self_row.get("DNSName") if isinstance(self_row, dict) else None
    if not isinstance(dns, str):
        return None
    host = dns.strip().rstrip(".").lower()
    if not host or not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", host) or ".." in host:
        return None
    return f"https://{host}"


def generate_pin() -> str:
    return f"{secrets.randbelow(900000) + 100000}"


def _which(name: str, which: Callable[[str], str | None] | None = None) -> str | None:
    lookup = which or shutil.which
    try:
        return lookup(name)
    except Exception:
        return None


# --------------------------------------------------------------------- tunnels
class CloudflaredTunnel:
    """A `cloudflared tunnel --url ...` child process, stopped cleanly on exit."""

    def __init__(
        self,
        port: int,
        binary: str = "cloudflared",
        *,
        timeout: float = TUNNEL_TIMEOUT_S,
        spawn: Callable[[list[str]], Any] | None = None,
    ):
        self.port = int(port)
        self.argv = cloudflared_argv(self.port, binary)
        self.timeout = timeout
        self._spawn = spawn or self._default_spawn
        self.proc: Any = None
        self.url: str | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._tail: deque[str] = deque(maxlen=12)

    @staticmethod
    def _default_spawn(argv: list[str]) -> Any:
        return subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=(os.name == "posix"),
        )

    def _read(self) -> None:
        stream = getattr(self.proc, "stdout", None)
        try:
            if stream is not None:
                for line in iter(stream.readline, ""):
                    if line:
                        self._queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._queue.put(None)

    def start(self) -> str:
        try:
            self.proc = self._spawn(self.argv)
        except OSError as exc:
            raise BridgeError(
                "could not start cloudflared; install it (brew install cloudflared) or pass --public-url"
            ) from exc
        self._reader = threading.Thread(target=self._read, name="freefall-cloudflared-reader", daemon=True)
        self._reader.start()
        deadline = time.monotonic() + self.timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.stop()
                tail = " | ".join(list(self._tail)[-3:])[-300:]
                raise BridgeError(
                    "cloudflared did not print a public URL within "
                    f"{self.timeout:.0f} s" + (f" ({tail})" if tail else "")
                )
            try:
                line = self._queue.get(timeout=min(0.25, left))
            except queue.Empty:
                continue
            if line is None:
                self.stop()
                tail = " | ".join(list(self._tail)[-3:])[-300:]
                raise BridgeError("cloudflared stopped before printing a public URL" + (f" ({tail})" if tail else ""))
            self._tail.append(line.strip())
            url = parse_cloudflared_url(line)
            if url:
                self.url = url
                return url

    def stop(self) -> None:
        proc = self.proc
        if proc is None:
            return
        self.proc = None
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1)
                    except Exception:
                        pass
        except Exception:
            pass
        stream = getattr(proc, "stdout", None)
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        if self._reader is not None and self._reader is not threading.current_thread():
            self._reader.join(timeout=1)

    def __enter__(self) -> CloudflaredTunnel:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


class TailscaleTunnel:
    """Tailscale Funnel on a local port (stable HTTPS URL)."""

    def __init__(
        self,
        port: int,
        binary: str = "tailscale",
        *,
        run: Callable[..., Any] | None = None,
        timeout: float = 25.0,
    ):
        self.port = int(port)
        self.binary = binary
        self._run = run or subprocess.run
        self.timeout = timeout
        self.url: str | None = None
        self.started = False

    def _call(self, argv: list[str]) -> Any:
        try:
            r = self._run(argv, capture_output=True, text=True, timeout=self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise BridgeError(f"could not run {' '.join(argv[:2])}: {exc}") from exc
        if getattr(r, "returncode", 1) != 0:
            detail = " ".join(((r.stderr or "") + " " + (r.stdout or "")).split())[:240]
            raise BridgeError("tailscale funnel failed" + (f": {detail}" if detail else ""))
        return r

    def start(self) -> str:
        self._call(tailscale_funnel_argv(self.port, self.binary))
        self.started = True
        try:
            r = self._call([self.binary, "status", "--json"])
            try:
                import json

                data = json.loads(r.stdout or "")
            except (ValueError, TypeError):
                data = None
            url = tailscale_url_from_status(data)
            if not url:
                raise BridgeError(
                    "tailscale status did not report a MagicDNS name; enable HTTPS and MagicDNS for this tailnet"
                )
        except Exception:
            # Never leave a public Funnel running when we could not report its URL.
            self.stop()
            raise
        self.url = normalize_public_url(url)
        return self.url

    def stop(self) -> None:
        if not self.started:
            return
        self.started = False
        try:
            self._run(
                tailscale_funnel_argv(self.port, self.binary) + ["off"], capture_output=True, text=True, timeout=10
            )
        except Exception:
            pass

    def __enter__(self) -> TailscaleTunnel:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def public_url_via_tunnel(
    port: int,
    tunnel: str,
    *,
    which: Callable[[str], str | None] | None = None,
    spawn: Callable[[list[str]], Any] | None = None,
    run: Callable[..., Any] | None = None,
) -> tuple[str, Any, str]:
    """Start the chosen tunnel. Returns (public_url, tunnel_handle, note)."""
    if tunnel not in TUNNEL_CHOICES:
        raise BridgeError(f"unknown tunnel {tunnel!r}; use one of: {', '.join(TUNNEL_CHOICES)}")
    choice = tunnel
    if choice == "auto":
        if _which("cloudflared", which):
            choice = "cloudflared"
        elif _which("tailscale", which):
            choice = "tailscale"
        else:
            raise BridgeError(
                "no tunnel tool found. Install cloudflared (brew install cloudflared), use Tailscale Funnel, "
                "or pass --public-url with your own HTTPS reverse proxy."
            )
    if choice == "cloudflared":
        binary = _which("cloudflared", which)
        if not binary:
            raise BridgeError("cloudflared was not found; install it (brew install cloudflared) or pass --public-url")
        handle = CloudflaredTunnel(port, binary, spawn=spawn)
        try:
            url = handle.start()
            public = normalize_public_url(url)
        except BaseException:
            handle.stop()
            raise
        note = "Cloudflare quick tunnel URL changes each run; re-add or re-link the custom app when it changes. Use Tailscale Funnel or a named tunnel for a stable URL."
        return public, handle, note
    if choice == "tailscale":
        binary = _which("tailscale", which)
        if not binary:
            raise BridgeError("tailscale was not found; install Tailscale and enable Funnel, or pass --public-url")
        handle = TailscaleTunnel(port, binary, run=run)
        url = handle.start()
        return url, handle, "Tailscale Funnel is on; the HTTPS URL stays the same between runs."
    raise BridgeError("--tunnel none needs --public-url (an HTTPS URL that already reaches this Mac)")


# -------------------------------------------------------------------- guidance
def bridge_instructions(public_url: str, pin: str | None = None, *, note: str = "") -> str:
    """Plain instructions printed on the user's local terminal."""
    url = f"{normalize_public_url(public_url)}/mcp"
    lines = [
        "Freefall — Gemini account bridge",
        f"MCP Server URL: {url}",
    ]
    if pin:
        lines.append(f"Pairing PIN: {pin}    (shown only here; enter it once on Freefall's approval page)")
    lines += [
        "1. Open Gemini on the web (gemini.google.com) > Settings > Connected Apps > Custom apps, or",
        "   Gemini Apps Developer Mode (https://gemini.google.com/devmode) and add the URL above.",
        "2. Sign in with your personal Google account and approve the custom app.",
        "3. When Freefall's approval page opens, enter the Pairing PIN above and click Approve connection.",
        "4. In a Gemini chat, type @Freefall and ask it to do something on this Mac.",
        "   This uses your Gemini app quota, not Antigravity quota.",
        "Requires a personal Google account (18+, US, English, History on for custom apps). The Gemini Mac",
        "app does not document adding custom MCP apps itself; register in Gemini on the web first.",
        "Keep this terminal open. Ctrl+C stops the bridge and the tunnel.",
    ]
    if note:
        lines.append(f"Note: {note}")
    return "\n".join(lines) + "\n"


def _default_serve(server: Any) -> None:
    """Run the FastMCP HTTP app with uvicorn until Ctrl+C."""
    asyncio.run(server.run_streamable_http_async())


def _close_bridge(bridge: Any) -> None:
    if bridge is None:
        return
    close = getattr(bridge, "close", None)
    if not callable(close):
        return
    try:
        asyncio.run(close())
    except Exception:
        pass


def serve_gemini_bridge(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    tunnel: str = "auto",
    public_url: str = "",
    pin: str = "",
    state_path: str | Path | None = None,
    bridge: Any = None,
    serve: Callable[[Any], Any] | None = None,
    out: TextIO | None = None,
    allow_any_redirect: bool = False,
    which: Callable[[str], str | None] | None = None,
    spawn: Callable[[list[str]], Any] | None = None,
    run: Callable[..., Any] | None = None,
) -> int:
    """Start the OAuth-protected MCP bridge and serve until stopped.

    ``serve``, ``which``, ``spawn`` and ``run`` exist for offline tests. The
    default serve callback blocks on uvicorn. Returns 0 after Ctrl+C.
    """
    out = out or sys.stdout
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise BridgeError("the bridge binds to loopback only (127.0.0.1); use a tunnel or reverse proxy from there")
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise BridgeError("port must be between 1 and 65535")
    if tunnel not in TUNNEL_CHOICES:
        raise BridgeError(f"unknown tunnel {tunnel!r}; use one of: {', '.join(TUNNEL_CHOICES)}")
    if pin:
        # Validate before opening any tunnel (OAuthProvider enforces the same rule).
        if len(pin) < 6 or len(pin) > 128 or not pin.isprintable():
            raise BridgeError("the pairing PIN must be 6 to 128 printable characters")
    else:
        pin = generate_pin()
    manual_url = ""
    if public_url:
        if tunnel in ("cloudflared", "tailscale"):
            raise BridgeError("pass either --public-url or a tunnel choice, not both")
        manual_url = normalize_public_url(public_url)
    elif tunnel == "none":
        raise BridgeError("--tunnel none needs --public-url (an HTTPS URL that already reaches this Mac)")

    handle: Any = None
    note = ""
    try:
        if manual_url:
            url = manual_url
            note = "Using your existing public HTTPS URL; make sure it forwards to this Mac on the port below."
        else:
            # Port 0 cannot be printed in the URL; require a real port for tunnels.
            url, handle, note = public_url_via_tunnel(port, tunnel, which=which, spawn=spawn, run=run)

        from .mcp import Bridge, build

        own_bridge = bridge is None
        if own_bridge:
            bridge = Bridge()
        server = build(
            bridge,
            host=host,
            port=port,
            http=True,
            oauth=True,
            public_url=url,
            pin=pin,
            state_path=state_path,
            allow_any_redirect=allow_any_redirect,
        )
        out.write(bridge_instructions(url, pin, note=note))
        out.flush()
        runner = serve or _default_serve
        try:
            runner(server)
        except KeyboardInterrupt:
            pass
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass
        if bridge is not None:
            _close_bridge(bridge)


# ------------------------------------------------------------------------- CLI
def cmd_gemini_bridge(args: Any) -> int:
    try:
        return serve_gemini_bridge(
            host=args.host,
            port=args.port,
            tunnel=args.tunnel,
            public_url=args.public_url,
            pin=args.pin,
            state_path=args.state_path,
        )
    except (BridgeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def add_parser(sub: Any) -> Any:
    """Attach `freefall gemini-bridge` to the CLI subparsers."""
    p = sub.add_parser(
        "gemini-bridge",
        help="let your Gemini account control this Mac: public HTTPS MCP bridge with OAuth 2.1",
    )
    p.add_argument("--host", default=DEFAULT_HOST, help="bind address (loopback only; default 127.0.0.1)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="local port (default 8766)")
    p.add_argument(
        "--tunnel",
        choices=TUNNEL_CHOICES,
        default="auto",
        help="public HTTPS tunnel: auto (cloudflared, then tailscale), cloudflared, tailscale, or none with --public-url",
    )
    p.add_argument("--public-url", default="", help="existing public HTTPS base URL (no path); skips starting a tunnel")
    p.add_argument("--pin", default="", help="pairing PIN (default: random 6 digits, printed locally)")
    p.add_argument("--state-path", default=None, help="where OAuth clients and token hashes are kept")
    p.set_defaults(func=cmd_gemini_bridge)
    return p


def run_http_oauth(host: str, port: int, public_url: str, pin: str = "", state_path: str | Path | None = None) -> None:
    """Run the OAuth-protected HTTP MCP server on loopback (no tunnel helper)."""
    if not pin:
        raise ValueError("run_http_oauth needs a pairing PIN (6+ characters)")
    from .mcp import run

    run(f"{host}:{int(port)}", oauth=True, public_url=public_url, pin=pin, state_path=state_path)
