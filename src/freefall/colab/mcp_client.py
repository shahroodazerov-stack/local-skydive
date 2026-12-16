"""MCP client for Google Colab: the hosted Colab MCP endpoint and the
open-source browser bridge (googlecolab/colab-mcp).

Only stdlib plus the already pinned ``mcp`` package are used. The heavy SDK
imports happen when a real session opens, never at module import, so
``freefall --help`` stays fast. Tests inject ``session_factory`` and never
start ``uvx`` or open a socket.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from contextlib import AsyncExitStack
from typing import Any, AsyncContextManager, Callable, Mapping

from .profile import ColabError

HOSTED_URL = "https://colaboratory.googleapis.com/mcp"
STDIO_COMMAND = "uvx --from git+https://github.com/googlecolab/colab-mcp colab-mcp"
MARKER = "FREEFALL_COLAB_READY"
PENDING_MARKER = "FREEFALL_COLAB_PENDING"
LAUNCHED_MARKER = "FREEFALL_COLAB_LAUNCHED"
STOPPED_MARKER = "FREEFALL_COLAB_STOPPED"
TRANSPORT_ENV = "FREEFALL_COLAB_MCP_TRANSPORT"
COMMAND_ENV = "FREEFALL_COLAB_MCP_COMMAND"
URL_ENV = "FREEFALL_COLAB_MCP_URL"
TOKEN_ENV = "FREEFALL_COLAB_ACCESS_TOKEN"
# Environment variables the stdio bridge may keep. API keys are not in this set.
_ENV_KEEP = {
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "TEMP",
    "TMP",
    # Windows needs these for uvx / Python to start at all.
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMDATA",
    "LANG",
    "TERM",
    "PATH",
    "UV_CACHE_DIR",
    "UV_PYTHON",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
}
_EXECUTE_NAMES = ("execute_code", "run_code", "exec_code", "colab_execute_code")
_SECRET_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
# Google's open-source browser bridge exposes notebook cell tools. Code must be
# added as a cell and that cell run; run_code_cell takes a cellId, not source.
_OPEN_BROWSER_TOOL = "open_colab_browser_connection"
_ADD_CELL_TOOL = "add_code_cell"
_RUN_BLOCKING_TOOL = "run_code_cell_blocking"
_RUN_CELL_TOOL = "run_code_cell"
_POLL_EXECUTION_TOOL = "get_code_execution"
_DELETE_CELL_TOOL = "delete_cell"


class ColabMCPError(ColabError):
    """An MCP or Colab provisioning error. Never contains a token."""


def _redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    out = str(text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[redacted]")
    return _SECRET_RE.sub(r"\1[redacted]", out)


def _safe_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    src = os.environ if env is None else env
    keep = {name.upper() for name in _ENV_KEEP}
    out = {k: v for k, v in src.items() if k.upper() in keep or k.upper().startswith("LC_")}
    out["PYTHONUNBUFFERED"] = "1"
    return out


def command_argv(env: Mapping[str, str] | None = None) -> list[str]:
    """The stdio command and arguments, from FREEFALL_COLAB_MCP_COMMAND or default."""
    src = os.environ if env is None else env
    raw = (src.get(COMMAND_ENV) or STDIO_COMMAND).strip()
    try:
        argv = shlex.split(raw)
    except ValueError:
        raise ColabMCPError(f"{COMMAND_ENV} has unmatched quotes") from None
    if not argv:
        raise ColabMCPError(f"{COMMAND_ENV} is empty")
    return argv


def resolve_transport(env: Mapping[str, str] | None = None, transport: str | None = None) -> str:
    """'http' or 'stdio'. Explicit argument wins, then env, then auto.

    Auto picks the hosted HTTP endpoint when a Colab access token is set
    (FREEFALL_COLAB_ACCESS_TOKEN), otherwise the local browser bridge on stdio.
    """
    src = os.environ if env is None else env
    choice = (transport or src.get(TRANSPORT_ENV) or "auto").strip().lower()
    if choice == "auto":
        return "http" if (src.get(TOKEN_ENV) or "").strip() else "stdio"
    if choice in ("stdio", "local", "bridge"):
        return "stdio"
    if choice in ("http", "https", "hosted", "remote"):
        return "http"
    raise ColabMCPError("unknown Colab MCP transport; use auto, stdio or http")


def parse_colab_endpoint(text: str) -> dict[str, Any] | None:
    """Extract the READY JSON object from MCP output, script logs or a state file."""
    if not isinstance(text, str) or MARKER not in text:
        return None

    # A tool result may be a JSON object whose "stdout"/"result"/"text" holds the logs.
    def find_nested(value: Any, depth: int = 0) -> dict[str, Any] | None:
        if depth > 8:
            return None
        if isinstance(value, str):
            if MARKER in value:
                return parse_colab_endpoint(value)
            return None
        if isinstance(value, dict):
            for nested in value.values():
                found = find_nested(nested, depth + 1)
                if found is not None:
                    return found
            return None
        if isinstance(value, list):
            for nested in value:
                found = find_nested(nested, depth + 1)
                if found is not None:
                    return found
        return None

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            wrapped = json.loads(stripped)
        except ValueError:
            wrapped = None
        if isinstance(wrapped, (dict, list)):
            found = find_nested(wrapped)
            if found is not None:
                return found
    decoder = json.JSONDecoder()
    start = 0
    while True:
        at = text.find(MARKER, start)
        if at < 0:
            return None
        brace = text.find("{", at + len(MARKER))
        line_end = text.find("\n", at + len(MARKER))
        if brace < 0 or (line_end >= 0 and brace > line_end):
            start = at + len(MARKER)
            continue
        try:
            data, _ = decoder.raw_decode(text[brace:])
        except ValueError:
            start = at + len(MARKER)
            continue
        if isinstance(data, dict) and isinstance(data.get("base_url"), str) and data["base_url"].strip():
            return data
        start = at + len(MARKER)


def tool_names(tools: Any) -> list[str]:
    """Names from normalized tool dicts or MCP Tool objects."""
    out = []
    for tool in tools or []:
        if isinstance(tool, dict):
            name = tool.get("name")
        else:
            name = getattr(tool, "name", None)
        if isinstance(name, str) and name:
            out.append(name)
    return out


def find_tools(tools: Any, *names: str) -> str | None:
    """First present tool among ``names`` (exact names)."""
    available = tool_names(tools)
    for name in names:
        if name in available:
            return name
    return None


def tool_schema(tools: Any, name: str) -> dict[str, Any]:
    """Best-effort JSON Schema of a tool's arguments."""
    for tool in tools or []:
        if isinstance(tool, dict):
            if tool.get("name") != name:
                continue
            schema = tool.get("inputSchema") or tool.get("input_schema") or {}
        else:
            if getattr(tool, "name", None) != name:
                continue
            schema = getattr(tool, "inputSchema", None) or {}
        return schema if isinstance(schema, dict) else {}
    return {}


def _schema_properties(tools: Any, name: str) -> dict[str, Any]:
    props = tool_schema(tools, name).get("properties")
    return props if isinstance(props, dict) else {}


def execute_tool_name(tools: Any) -> str | None:
    """A tool that accepts Python source directly (hosted ``execute_code`` or
    a direct runtime tool), or None. Cell tools such as the browser bridge's
    ``run_code_cell(cellId=...)`` are NOT direct code tools."""
    available = tool_names(tools)
    for name in _EXECUTE_NAMES:
        if name in available:
            return name
    for name in available:
        low = name.lower()
        if not (("execute" in low or "exec" in low or "run" in low) and "code" in low):
            continue
        props = _schema_properties(tools, name)
        if any(k == "code" or "source" == k.lower() or "code" in k.lower() for k in props):
            return name
        # An opaque fake/third-party tool with no schema and no cell concept.
        if not props and "cell" not in low:
            return name
    return None


def _first_with(names: Any, *words: str, avoid: tuple[str, ...] = ()) -> str | None:
    for name in names:
        low = name.lower()
        if all(w in low for w in words) and not any(a in low for a in avoid):
            return name
    return None


def browser_cell_tools(tools: Any) -> dict[str, str | None]:
    """Notebook cell tools of the open-source Colab browser bridge, when present.

    Official bridge: add_code_cell -> run_code_cell(cellId=...). Some forks add
    run_code_cell_blocking and get_code_execution (or get_cell_output) for
    non-blocking runs. Exact names win; otherwise a tool is matched by the
    words in its name, so a renamed tool in a newer bridge still works.
    """
    names = tool_names(tools)
    available = set(names)
    add = (
        _ADD_CELL_TOOL if _ADD_CELL_TOOL in available else _first_with(names, "add", "cell", avoid=("markdown", "text"))
    )
    if _RUN_BLOCKING_TOOL in available:
        run = _RUN_BLOCKING_TOOL
    elif _RUN_CELL_TOOL in available:
        run = _RUN_CELL_TOOL
    else:
        run = _first_with(names, "run", "cell", "block") or _first_with(names, "run", "cell", avoid=("all",))
    poll = (
        _POLL_EXECUTION_TOOL
        if _POLL_EXECUTION_TOOL in available
        else _first_with(names, "get", "execution") or _first_with(names, "cell", "output")
    )
    delete = _DELETE_CELL_TOOL if _DELETE_CELL_TOOL in available else _first_with(names, "delete", "cell")
    return {
        "add": add,
        "run": run,
        "poll": poll,
        "delete": delete,
        "open": _OPEN_BROWSER_TOOL if _OPEN_BROWSER_TOOL in available else None,
        "available": add is not None and run is not None,
    }


def _result_text(result: Any) -> str:
    """Plain text of an MCP CallToolResult-like object."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        if isinstance(result.get("text"), str):
            return result["text"]
        content = result.get("content")
        if isinstance(content, list):
            return _content_text(content)
        if isinstance(result.get("structuredContent"), dict):
            return json.dumps(result["structuredContent"])
        return json.dumps(result)
    content = getattr(result, "content", None)
    if isinstance(content, list):
        return _content_text(content)
    sc = getattr(result, "structuredContent", None)
    if isinstance(sc, dict):
        return json.dumps(sc)
    return str(result)


def _content_text(content: list[Any]) -> str:
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            text = item.get("text")
        else:
            text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def _error_result(result: Any) -> bool:
    if isinstance(result, dict):
        return bool(result.get("isError") or result.get("is_error"))
    return bool(getattr(result, "isError", False) or getattr(result, "is_error", False))


def _parse_result(result: Any, *, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
    """Turn an MCP CallToolResult into a dict without leaking tokens."""
    if isinstance(result, ColabMCPError):
        raise result
    if _error_result(result):
        text = _redact(_result_text(result), secrets)[:600]
        raise ColabMCPError("Colab MCP tool failed" + (f": {text}" if text else ""))
    # A fake/injected session may already return a plain dict of data.
    if isinstance(result, dict) and "content" not in result and "structuredContent" not in result:
        return dict(result)
    text = _result_text(result)
    sc = result.get("structuredContent") if isinstance(result, dict) else getattr(result, "structuredContent", None)
    out: dict[str, Any] = {}
    if isinstance(sc, dict):
        out.update(sc)
    if text.strip():
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            out.update(parsed)
            out.setdefault("text", text)
        else:
            out.setdefault("text", text)
    elif not out:
        out["text"] = ""
    return out


class ColabMCPClient:
    """Async context manager speaking MCP to a Colab server.

    Parameters
    ----------
    transport:
        ``"stdio"`` (browser bridge through ``uvx``), ``"http"`` (hosted Colab
        MCP endpoint) or ``"auto"`` (see :func:`resolve_transport`).
    command:
        Override the stdio argv string (default env FREEFALL_COLAB_MCP_COMMAND
        or the googlecolab/colab-mcp command).
    url, token:
        Hosted HTTP endpoint and OAuth bearer token. Defaults come from
        FREEFALL_COLAB_MCP_URL and FREEFALL_COLAB_ACCESS_TOKEN.
    session_factory:
        Tests/parents may inject an async context manager yielding an object
        with ``list_tools()`` and ``call_tool(name, arguments)``.
    """

    def __init__(
        self,
        *,
        transport: str | None = None,
        command: str | None = None,
        url: str | None = None,
        token: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        session_factory: Callable[[], AsyncContextManager[Any]] | None = None,
    ) -> None:
        self.env = dict(os.environ if env is None else env)
        self.transport = resolve_transport(self.env, transport)
        self.command = command
        self.url = (url or self.env.get(URL_ENV) or HOSTED_URL).strip()
        self.token = token if token is not None else self.env.get(TOKEN_ENV, "")
        self.timeout_s = timeout_s
        self._session_factory = session_factory
        self._stack: AsyncExitStack | None = None
        self.session: Any = None

    async def __aenter__(self) -> "ColabMCPClient":
        stack = AsyncExitStack()
        try:
            if self._session_factory is not None:
                self.session = await stack.enter_async_context(self._session_factory())
            elif self.transport == "stdio":
                argv = command_argv(self.env) if self.command is None else shlex.split(self.command)
                if not argv:
                    raise ColabMCPError("the Colab MCP stdio command is empty")
                from mcp import ClientSession, StdioServerParameters
                from mcp.client.stdio import stdio_client

                params = StdioServerParameters(
                    command=argv[0],
                    args=argv[1:],
                    env=_safe_env(self.env),
                )
                read, write = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self.session = session
            else:
                if not self.url:
                    raise ColabMCPError("no Colab MCP URL; set FREEFALL_COLAB_MCP_URL")
                if not self.token.strip():
                    raise ColabMCPError(
                        "the hosted Colab MCP endpoint needs a Google OAuth access token with the "
                        "colaboratory scope; set FREEFALL_COLAB_ACCESS_TOKEN or use the stdio browser bridge"
                    )
                import httpx
                from mcp import ClientSession
                from mcp.client.streamable_http import streamable_http_client

                # create_runtime waits for the GPU and tool calls can run for a
                # while: keep reads open up to 10 minutes, not httpx's default 5s.
                http_client = httpx.AsyncClient(
                    headers={"Authorization": f"Bearer {self.token.strip()}"},
                    timeout=httpx.Timeout(max(10.0, self.timeout_s), read=630.0),
                    follow_redirects=False,
                )
                await stack.enter_async_context(http_client)
                read, write, _ = await stack.enter_async_context(
                    streamable_http_client(self.url, http_client=http_client)
                )
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self.session = session
        except BaseException as exc:
            await stack.aclose()
            if isinstance(exc, ColabMCPError):
                raise
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            detail = _redact(str(exc), (self.token or "",))[:300]
            raise ColabMCPError(
                f"could not connect to Colab MCP ({type(exc).__name__})" + (f": {detail}" if detail else "")
            ) from None
        self._stack = stack
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        stack, self._stack = self._stack, None
        self.session = None
        if stack is not None:
            await stack.aclose()
        return False

    def _need_session(self) -> Any:
        if self.session is None:
            raise ColabMCPError("the Colab MCP client is not connected; use `async with ColabMCPClient(...)`")
        return self.session

    async def list_tools(self) -> list[dict[str, Any]]:
        """Tools the Colab server currently offers, normalized to plain dicts."""
        session = self._need_session()
        try:
            result = await session.list_tools()
        except ColabMCPError:
            raise
        except Exception as exc:
            detail = _redact(str(exc), (self.token or "",))[:300]
            raise ColabMCPError(
                f"listing Colab MCP tools failed ({type(exc).__name__})" + (f": {detail}" if detail else "")
            ) from None
        raw = getattr(result, "tools", None)
        if raw is None and isinstance(result, dict):
            raw = result.get("tools", [])
        out: list[dict[str, Any]] = []
        for tool in raw or []:
            if isinstance(tool, dict):
                name = tool.get("name")
                desc = tool.get("description", "")
                schema = tool.get("inputSchema") or tool.get("input_schema") or {}
            else:
                name = getattr(tool, "name", None)
                desc = getattr(tool, "description", "") or ""
                schema = getattr(tool, "inputSchema", None) or {}
            if isinstance(name, str) and name:
                out.append(
                    {"name": name, "description": str(desc), "inputSchema": schema if isinstance(schema, dict) else {}}
                )
        return out

    async def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Call one Colab MCP tool. Raises ColabMCPError on an error result."""
        if not isinstance(name, str) or not name.strip():
            raise ColabMCPError("tool name must be a non-empty string")
        session = self._need_session()
        args = dict(arguments or {})
        secrets = (self.token or "",) + tuple(str(v) for v in args.values() if isinstance(v, str) and len(v) >= 8)
        try:
            result = await session.call_tool(name, args)
        except ColabMCPError:
            raise
        except Exception as exc:
            detail = _redact(str(exc), secrets)[:400]
            raise ColabMCPError(
                f"Colab MCP tool {name!r} failed ({type(exc).__name__})" + (f": {detail}" if detail else "")
            ) from None
        return _parse_result(result, secrets=secrets)
