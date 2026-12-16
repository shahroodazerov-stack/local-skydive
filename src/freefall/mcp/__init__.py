"""Freefall MCP tools. The app is the only live input backend.

For remote clients (the Gemini app as a custom connected app), ``build(...,
http=True, oauth=True, public_url=..., pin=...)`` adds an OAuth 2.1 server
(Dynamic Client Registration, PKCE S256, pairing PIN) and protects ``/mcp``
with the issued bearer tokens. The default local HTTP mode keeps its static
``FREEFALL_MCP_TOKEN`` bearer check.
"""

import asyncio
import hmac
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ImageContent, TextContent, ToolAnnotations
from starlette.responses import Response
from pydantic import BaseModel, Field

from ..config import load_config
from ..server import Session, socket_path
from .oauth import OAuthProvider, bearer_from_headers, oauth_routes

Mode = Literal["dry-run", "background", "drive", "guide"]

# Gemini's Connected Apps safety gates read explicit annotations. Read-only
# tools never act; tools that touch the Mac say so. Every tool carries all
# four hints (omitted hints would be treated as destructive by MCP clients).
_READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
_SESSION_CONTROL = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
_STOP_TASK = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)
_ACTS_ON_MAC = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)


def _local_http_token() -> str:
    token = os.environ.get("FREEFALL_MCP_TOKEN", "")
    if len(token) < 32 or not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError("Set FREEFALL_MCP_TOKEN to a random token (32+ printable ASCII characters, no spaces)")
    return token


class LocalHTTP(FastMCP):
    def __init__(self, *args, oauth_provider: OAuthProvider | None = None, oauth_mode: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._freefall_oauth = oauth_provider
        self._freefall_oauth_mode = oauth_mode

    @property
    def oauth_provider(self) -> OAuthProvider | None:
        return getattr(self, "_freefall_oauth", None)

    def streamable_http_app(self):
        oauth = getattr(self, "_freefall_oauth", None)
        oauth_mode = getattr(self, "_freefall_oauth_mode", False) or oauth is not None
        if oauth_mode:
            # OAuth tokens are the main gate; a valid static token may still
            # be set for local admin calls, but it is never required.
            env_token = os.environ.get("FREEFALL_MCP_TOKEN", "")
            token = env_token if len(env_token) >= 32 else ""
        else:
            token = _local_http_token()
        expected = ("Bearer " + token).encode() if token else None
        app = super().streamable_http_app()
        if oauth is not None:
            for route in oauth_routes(oauth):
                app.router.routes.insert(0, route)

        def authenticate(next_app):
            async def handle(scope, receive, send):
                if scope["type"] == "http":
                    path = scope.get("path", "")
                    if oauth is not None:
                        if oauth.is_public_path(path):
                            return await next_app(scope, receive, send)
                        if oauth.is_oauth_namespace(path):
                            # Unknown OAuth/well-known paths end here with 404;
                            # only the fixed discovery/consent/token routes are public.
                            return await Response(status_code=404)(scope, receive, send)
                    headers = scope.get("headers") or []
                    values = [v for k, v in headers if k.lower() == b"authorization"]
                    ok = expected is not None and len(values) == 1 and hmac.compare_digest(values[0], expected)
                    if not ok and oauth is not None:
                        presented = bearer_from_headers(list(headers))
                        if presented is not None and oauth.validate_access_token(presented) is not None:
                            ok = True
                    if not ok:
                        challenge = {}
                        if oauth is not None:
                            challenge["WWW-Authenticate"] = f'Bearer resource_metadata="{oauth.protected_resource_url}"'
                        elif expected is not None:
                            challenge["WWW-Authenticate"] = "Bearer"
                        return await Response(status_code=401, headers=challenge)(scope, receive, send)
                await next_app(scope, receive, send)

            return handle

        app.add_middleware(authenticate)
        return app


class Decision(BaseModel):
    name: str
    kind: Literal["predicate", "choice", "score"]
    instructions: str
    options: list[str] | None = None
    levels: int | None = Field(None, ge=2, le=10)


class Bridge:
    def __init__(self):
        self.local = None

    async def close(self):
        if self.local:
            await self.local.close()
            self.local = None

    @staticmethod
    async def _open_windows(path):
        """(reader, writer, token) for the brain's loopback control port, or
        None when no brain is running (missing, stale or malformed endpoint)."""
        try:
            endpoint = json.loads(Path(path).read_text(encoding="utf-8"))
            port, token = int(endpoint["port"]), endpoint["token"]
            if not isinstance(token, str):
                return None
            reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port, limit=16 << 20), 5)
        except (OSError, ValueError, KeyError, TypeError, TimeoutError):
            return None
        return reader, writer, token

    async def call(self, op, **args):
        path = socket_path(int(os.getenv("FREEFALL_PORT", "8765")))
        conn = None
        if sys.platform == "win32":
            conn = await self._open_windows(path)
        else:
            try:
                reader, writer = await asyncio.open_unix_connection(path, limit=16 << 20)
                conn = reader, writer, None
            except (FileNotFoundError, ConnectionRefusedError):
                pass
        if conn is not None:
            reader, writer, token = conn
            request = dict(op=op, **args)
            if token is not None:
                request["token"] = token
            try:
                writer.write(json.dumps(request).encode() + b"\n")
                await writer.drain()
                response = json.loads(await reader.readline())
            finally:
                writer.close()
            if token is not None and response.get("error") == "unauthorized":
                response = {}  # endpoint file from an older run: use the local session
            if "error" in response:
                raise ValueError(response["error"])
            if "value" in response:
                await self.close()
                return response["value"]
        if not self.local:
            self.local = Session(load_config())
        return await self.local.call(op, **args)


def _oauth_transport_security(public_url: str) -> TransportSecuritySettings:
    """Allow the public tunnel host and loopback, keeping DNS-rebinding checks on."""
    parts = urlsplit(public_url)
    host = parts.hostname or ""
    origin = f"{parts.scheme}://{parts.netloc}"
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", host, f"{host}:*"]
    origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*", origin]
    if parts.port:
        origins.append(f"{parts.scheme}://{host}:{parts.port}")
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(dict.fromkeys(hosts)),
        allowed_origins=list(dict.fromkeys(origins)),
    )


def build(
    bridge=None,
    host="127.0.0.1",
    port=8766,
    *,
    http=False,
    oauth=False,
    public_url="",
    pin="",
    state_path=None,
    allow_any_redirect=False,
):
    if oauth and not http:
        raise ValueError("OAuth MCP requires HTTP mode (http=True)")
    bridge = bridge or Bridge()
    oauth_provider = (
        OAuthProvider(
            public_url=public_url,
            pin=pin,
            state_path=state_path,
            allow_any_redirect=allow_any_redirect,
        )
        if oauth
        else None
    )

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            await bridge.close()

    # Resolve the SDK lifespan forward reference before settings validation.
    Settings.model_rebuild()
    if http:
        m = LocalHTTP(
            "freefall",
            host=host,
            port=port,
            stateless_http=True,
            lifespan=None,
            oauth_provider=oauth_provider,
            oauth_mode=oauth,
            transport_security=_oauth_transport_security(oauth_provider.public_url) if oauth_provider else None,
        )
    else:
        m = FastMCP(
            "freefall",
            host=host,
            port=port,
            stateless_http=False,
            lifespan=lifespan,
        )

    @m.tool(annotations=_READ_ONLY)
    async def freefall_observe():
        """Return the latest JPEG, frame sequence, mode, label and task states."""
        data = await bridge.call("observe")
        jpeg = data.pop("jpeg")
        return [
            TextContent(type="text", text=json.dumps(data)),
            ImageContent(type="image", data=jpeg, mimeType="image/jpeg"),
        ]

    @m.tool(annotations=_ACTS_ON_MAC)
    async def freefall_run_task(
        text: str,
        mode: Mode | None = None,
        provider: str | None = None,
        decider: str | None = None,
    ) -> dict:
        """Start a task in `mode`, or in the app's current mode (Background by default; dry-run
        without the app). Poll freefall_task_status with task_id. Drive needs explicit app consent."""
        return await bridge.call("run_task", text=text, mode=mode, provider=provider, decider=decider)

    @m.tool(annotations=_READ_ONLY)
    async def freefall_task_status(id: int) -> dict:
        """Look up one task by numeric ID, including notes and completion state."""
        return await bridge.call("task_status", id=id)

    @m.tool(annotations=_READ_ONLY)
    async def freefall_tasks() -> list[dict]:
        """List this session's active, queued, done and stopped tasks."""
        return await bridge.call("tasks")

    @m.tool(annotations=_ACTS_ON_MAC)
    async def freefall_act(lines: list[str]) -> list[str]:
        """Run validated command lines in order through safety in the current mode. Coordinates are JPEG pixels."""
        return await bridge.call("act", lines=lines)

    @m.tool(annotations=_ACTS_ON_MAC)
    async def freefall_point(instruction: str) -> list[str]:
        """Hand one short mouse step, e.g. 'Click the "Apply" button', to the pointer lane (Dexter).
        Its clicks, moves and scrolls run through safety in the current mode. Needs FREEFALL_POINTER
        and a client capturing one target app."""
        quoted = instruction.replace("\\", "\\\\").replace('"', '\\"')
        return await bridge.call("act", lines=[f'point "{quoted}"'])

    @m.tool(annotations=_READ_ONLY)
    async def freefall_decide(questions: list[Decision]) -> list[dict]:
        """Ask predicate, choice (options) or score (levels) questions about the screen without acting."""
        return await bridge.call("decide", questions=[q.model_dump() for q in questions])

    @m.tool(annotations=_STOP_TASK)
    async def freefall_stop() -> dict:
        """Cancel the current task and pending commands. A fresh frame is required to resume."""
        return await bridge.call("stop")

    @m.tool(annotations=_SESSION_CONTROL)
    async def freefall_set_mode(mode: Mode) -> dict:
        """Select a supported input mode while idle. Only the app can grant drive consent."""
        return await bridge.call("set_mode", mode=mode)

    return m


def run(http, *, oauth=False, public_url="", pin="", state_path=None, allow_any_redirect=False):
    if not http:
        return build().run()
    host, port = http.rsplit(":", 1)
    if host != "127.0.0.1":
        raise ValueError("MCP HTTP requires 127.0.0.1")

    async def serve_http():
        # A shared local brain must survive individual stateless HTTP requests.
        bridge = Bridge()
        try:
            server = build(
                bridge,
                host,
                int(port),
                http=True,
                oauth=oauth,
                public_url=public_url,
                pin=pin,
                state_path=state_path,
                allow_any_redirect=allow_any_redirect,
            )
            await server.run_streamable_http_async()
        finally:
            await bridge.close()

    asyncio.run(serve_http())


def run_http_oauth(host, port, public_url, pin="", state_path=None, allow_any_redirect=False):
    """Run the HTTP MCP server with OAuth 2.1 on 127.0.0.1 (behind a tunnel or proxy)."""
    if host != "127.0.0.1":
        raise ValueError("MCP HTTP requires 127.0.0.1")
    run(
        f"{host}:{int(port)}",
        oauth=True,
        public_url=public_url,
        pin=pin,
        state_path=state_path,
        allow_any_redirect=allow_any_redirect,
    )
