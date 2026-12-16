"""Connect to, provision and inspect a Colab-hosted Qwen endpoint.

High-level functions are synchronous for the CLI and callers without an event
loop; ``a*`` variants are the async cores. Every network/client dependency can
be injected so tests stay offline.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

from ..config import _is_loopback, check_base_url
from .mcp_client import (
    LAUNCHED_MARKER,
    ColabMCPClient,
    ColabMCPError,
    browser_cell_tools,
    execute_tool_name,
    find_tools,
    parse_colab_endpoint,
    resolve_transport,
    tool_schema,
)
from .profile import ColabError, ColabProfile, DEFAULT_MODEL, load_profile, save_profile

MIN_POLL_INTERVAL_S = 0.0
DEFAULT_POLL_INTERVAL_S = 8.0
DEFAULT_PROVISION_TIMEOUT_S = 2700.0  # a first llama.cpp build + model download on a T4
POLL_CODE = (
    "import pathlib\n"
    "p = pathlib.Path('/content/freefall-colab-state.json')\n"
    "print(p.read_text() if p.exists() else 'FREEFALL_COLAB_PENDING')\n"
)


def normalize_base_url(url: str) -> str:
    """Validate a Colab endpoint and append /v1 for a bare origin."""
    if not isinstance(url, str) or not url.strip():
        raise ColabError("a Colab endpoint URL is required (for example https://example.trycloudflare.com/v1)")
    raw = url.strip().rstrip("/")
    if any(ch.isspace() for ch in raw):
        raise ColabError("the Colab base URL must not contain spaces")
    try:
        check_base_url("colab", raw)
    except ValueError as exc:
        raise ColabError(str(exc)) from None
    from urllib.parse import urlsplit

    parts = urlsplit(raw)
    if parts.query or parts.fragment:
        raise ColabError("the Colab base URL must not have a query string or fragment")
    if parts.path in ("", "/"):
        raw = raw + "/v1"
    return raw


async def aprobe_endpoint(
    base_url: str, api_key: str = "", *, transport: Any = None, timeout: float = 5.0
) -> tuple[bool, list[str], str]:
    """(reachable, model ids, plain detail) for GET {base_url}/models. Never echoes the key."""
    import httpx

    url = base_url.rstrip("/") + "/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    loopback = _is_loopback(httpx.URL(base_url).host)
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            trust_env=not loopback,
            follow_redirects=False,
            headers=headers,
        ) as client:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        return (
            False,
            [],
            f"not reachable ({type(exc).__name__}); check the tunnel URL and that the Colab runtime is running",
        )
    host = httpx.URL(base_url).host
    if response.status_code in (401, 403):
        return (
            False,
            [],
            f"endpoint at {host} rejected the API key (HTTP {response.status_code}); check --api-key and the runtime state",
        )
    if response.status_code != 200:
        return False, [], f"endpoint at {host} answered HTTP {response.status_code}"
    try:
        data = response.json()
    except ValueError:
        return False, [], f"endpoint at {host} did not return JSON from /models"
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return False, [], f"endpoint at {host} did not return an OpenAI model list"
    ids = [str(row["id"]) for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)]
    return True, ids, f"reachable at {host} ({len(ids)} model{'s' if len(ids) != 1 else ''})"


async def aconnect_colab(
    base_url: str,
    *,
    api_key: str = "",
    model: str = DEFAULT_MODEL,
    profile_path_: str | os.PathLike[str] | None = None,
    probe: bool = True,
    transport: Any = None,
    timeout: float = 5.0,
) -> ColabProfile:
    url = normalize_base_url(base_url)
    key = (api_key or "").strip() or os.environ.get("FREEFALL_COLAB_API_KEY", "").strip()
    model_name = (model or "").strip() or DEFAULT_MODEL
    if probe:
        reachable, ids, detail = await aprobe_endpoint(url, key, transport=transport, timeout=timeout)
        if not reachable:
            raise ColabError(f"cannot use the Colab endpoint: {detail}")
        if ids and model_name not in ids:
            raise ColabError(
                f"the Colab endpoint is reachable but serves {', '.join(ids[:5])}, not {model_name!r}; "
                "pass --model with one of those ids"
            )
    profile = ColabProfile(base_url=url, api_key=key, model=model_name)
    save_profile(profile, profile_path_)
    return profile


def connect_colab(
    base_url: str,
    *,
    api_key: str = "",
    model: str = DEFAULT_MODEL,
    profile_path: str | os.PathLike[str] | None = None,
    probe: bool = True,
    transport: Any = None,
    timeout: float = 5.0,
) -> ColabProfile:
    """Validate (optionally probe) and save a Colab endpoint. Raises ColabError."""
    return _run(
        aconnect_colab(
            base_url,
            api_key=api_key,
            model=model,
            profile_path_=profile_path,
            probe=probe,
            transport=transport,
            timeout=timeout,
        )
    )


async def acolab_status(
    profile_path_: str | os.PathLike[str] | None = None,
    *,
    transport: Any = None,
    timeout: float = 3.0,
    profile: ColabProfile | None = None,
) -> dict[str, Any]:
    prof = profile if profile is not None else load_profile(profile_path_)
    if prof is None:
        return {
            "configured": False,
            "reachable": False,
            "base_url": None,
            "model": None,
            "models": [],
            "detail": "No Colab endpoint is saved. Run `freefall colab connect --url <url> --api-key <key>` or `freefall colab start`.",
        }
    reachable, ids, detail = await aprobe_endpoint(prof.base_url, prof.api_key, transport=transport, timeout=timeout)
    return {
        "configured": True,
        "reachable": reachable,
        "base_url": prof.base_url,
        "model": prof.model,
        "models": ids,
        "detail": detail,
    }


def colab_status(
    profile_path: str | os.PathLike[str] | None = None,
    *,
    transport: Any = None,
    timeout: float = 3.0,
    profile: ColabProfile | None = None,
) -> dict[str, Any]:
    """Configured/reachable summary for a Colab profile. Never includes the key."""
    return _run(acolab_status(profile_path_=profile_path, transport=transport, timeout=timeout, profile=profile))


# ------------------------------------------------------------------ provisioning helpers
def _runtime_name(entry: Any) -> str:
    if isinstance(entry, str):
        value = entry.strip()
        if value.startswith("{"):
            try:
                return _runtime_name(json.loads(value))
            except ValueError:
                return ""
        return value.split("/")[-1]
    if isinstance(entry, dict):
        name = entry.get("name") or entry.get("runtimeId") or entry.get("id")
        if isinstance(name, str) and name.strip():
            return name.split("/")[-1]
        for key in ("runtime", "result", "data"):
            nested = entry.get(key)
            if isinstance(nested, (dict, str)):
                found = _runtime_name(nested)
                if found:
                    return found
    return ""


def _runtime_entries(result: dict[str, Any]) -> list[Any]:
    for key in ("runtimes", "items", "data"):
        value = result.get(key)
        if isinstance(value, list):
            return value
    return []


def _spec_key(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    key = entry.get("key") if isinstance(entry.get("key"), dict) else entry.get("runtimeSpec")
    if isinstance(key, dict) and key.get("accelerator") and key.get("variant"):
        return {k: key[k] for k in ("variant", "accelerator", "shape") if isinstance(key.get(k), str) and key[k]}
    return None


def _runtime_spec_score(accelerator: str, shape: str = "") -> int:
    """Score a GPU spec for Qwen3.5-35B-A3B; 0 = not usable.

    40 GB+ GPUs (A100 40/80, H100, H200, L40S) run the GPTQ-Int4 checkpoint in
    vLLM and score highest. L4 (24 GB) and T4 (16 GB) run a GGUF quant in
    llama.cpp with part of the MoE experts in CPU RAM: slower, but they work,
    so they are kept as fallbacks. V100 and K80 are skipped.
    """
    acc = (accelerator or "").upper()
    shp = (shape or "").upper()
    if acc == "A100":
        # SHAPE_HIGHMEM is the 80 GB A100; standard is 40 GB.
        return 80 if "HIGHMEM" in shp else 70
    if acc in ("H100", "H200"):
        return 90 if "HIGHMEM" in shp else 85
    if acc in ("L40S", "A100-80"):
        return 75
    if acc == "L4":
        return 30
    if acc == "T4":
        return 20
    return 0


def choose_runtime_spec(specs: list[Any]) -> dict[str, Any] | None:
    """Best eligible GPU spec: A100/H100 class first, then L4, then T4."""
    candidates: list[tuple[int, dict[str, Any]]] = []
    for entry in specs:
        if not isinstance(entry, dict) or entry.get("eligible") is False:
            continue
        key = _spec_key(entry)
        if key is None or not key.get("variant", "").upper().startswith("VARIANT_GPU"):
            continue
        score = _runtime_spec_score(key.get("accelerator", ""), key.get("shape", ""))
        if score:
            candidates.append((score, key))
    if not candidates:
        return None
    candidates.sort(key=lambda row: row[0], reverse=True)
    return candidates[0][1]


def choose_runtime(runtimes: list[Any]) -> str:
    """Reuse a suitable running runtime; skip explicit small/CPU runtimes.

    Older/fake responses may omit runtimeSpec: reuse those rather than creating
    a duplicate runtime. Explicit T4/L4/V100/CPU entries are skipped so a small
    notebook runtime does not cause an avoidable out-of-memory failure.
    """
    fallback = ""
    best: tuple[int, str] | None = None
    for entry in runtimes:
        name = _runtime_name(entry)
        if not name:
            continue
        spec = entry.get("runtimeSpec") if isinstance(entry, dict) else None
        if not isinstance(spec, dict):
            fallback = fallback or name
            continue
        variant = str(spec.get("variant") or "").upper()
        acc = str(spec.get("accelerator") or "").upper()
        if variant and not variant.startswith("VARIANT_GPU"):
            continue
        score = _runtime_spec_score(acc, str(spec.get("shape") or ""))
        if score and (best is None or score > best[0]):
            best = (score, name)
    if best is not None:
        return best[1]
    return fallback


def _result_text(result: dict[str, Any]) -> str:
    parts = []
    for key in ("stdout", "result", "text", "stderr"):
        value = result.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
        elif value is not None and key == "result":
            parts.append(str(value))
    return "\n".join(parts)


def _check_exec_error(result: dict[str, Any]) -> None:
    err = result.get("executionError") or result.get("execution_error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("value") or json.dumps(err)
    elif err:
        msg = str(err)
    else:
        return
    raise ColabError("Colab code execution failed: " + " ".join(str(msg).split())[:500])


def _launch_code(bootstrap: str, *, port: int = 8000) -> str:
    """Colab code that writes the bootstrap script and starts it detached.

    A stale state file is removed before launch so the polling loop cannot
    mistake an old READY line for the new server. A live vLLM + tunnel state
    is kept so the bootstrap script can report the already-running endpoint.
    """
    encoded = base64.b64encode(bootstrap.encode("utf-8")).decode("ascii")
    return (
        "import base64, json, os, pathlib, subprocess, sys\n"
        "src = base64.b64decode('" + encoded + "')\n"
        "script = pathlib.Path('/content/freefall_qwen35_bootstrap.py')\n"
        "script.write_bytes(src)\n"
        "state = pathlib.Path('/content/freefall-colab-state.json')\n"
        "if state.exists():\n"
        "    try:\n"
        "        st = json.loads(state.read_text())\n"
        "        def live(key, word):\n"
        "            pid = int(st.get(key) or 0)\n"
        "            if pid <= 1:\n"
        "                return False\n"
        "            cmd = pathlib.Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\\0', b' ')\n"
        "            return word.encode() in cmd\n"
        "        server = live('vllm_pid', 'vllm') or live('server_pid', 'llama-server')\n"
        "        ok = server and (st.get('tunnel_pid') is None or live('tunnel_pid', 'cloudflared'))\n"
        "        if not ok:\n"
        "            state.unlink()\n"
        "    except Exception:\n"
        "        try: state.unlink()\n"
        "        except OSError: pass\n"
        "os.umask(0o077)\n"
        "log_path = '/content/freefall-qwen35-run.log'\n"
        "out = open(log_path, 'ab', buffering=0)\n"
        "try: os.chmod(log_path, 0o600)\n"
        "except OSError: pass\n"
        f"argv = [sys.executable, str(script), '--port', '{int(port)}']\n"
        "proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, "
        "cwd='/content', start_new_session=True)\n"
        "print('" + LAUNCHED_MARKER + "', proc.pid)\n"
    )


def _bootstrap_text(path: str | os.PathLike[str] | None = None) -> str:
    if path is not None:
        source = Path(path).expanduser()
        try:
            return source.read_text(encoding="utf-8")
        except OSError as exc:
            raise ColabError(f"cannot read the Colab bootstrap script ({type(exc).__name__})") from None
    packaged = Path(__file__).with_name("qwen35_bootstrap.py")
    try:
        return packaged.read_text(encoding="utf-8")
    except OSError as exc:
        raise ColabError(f"cannot read the packaged Colab bootstrap script ({type(exc).__name__})") from None


def _make_client(transport: str | None, env: Mapping[str, str] | None = None) -> ColabMCPClient:
    if env is None:
        return ColabMCPClient(transport=transport or "auto")
    return ColabMCPClient(transport=transport or "auto", env=env)


def _entered(client: Any):
    """Async context manager for an injected client, factory or fresh ColabMCPClient."""
    if client is None:
        return None
    if hasattr(client, "__aenter__"):
        return client
    if callable(client):
        made = client()
        if hasattr(made, "__aenter__"):
            return made
    raise ColabError("mcp_client must be a ColabMCPClient or a callable returning one")


async def _prepare_tools(client: Any, *, open_browser: bool = True) -> tuple[list[dict[str, Any]], bool]:
    """List tools, open the browser bridge when needed, and detect hosted mode."""
    tools = await client.list_tools()

    def is_hosted(items: list[dict[str, Any]]) -> bool:
        return bool(find_tools(items, "list_runtimes") and find_tools(items, "execute_code"))

    hosted = is_hosted(tools)
    if not hosted and open_browser:
        opener = find_tools(tools, "open_colab_browser_connection")
        if opener:
            await client.call_tool(opener, {})
            tools = await client.list_tools()
            hosted = is_hosted(tools)
    return tools, hosted


def _text_of(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(v) for v in value if isinstance(v, (str, int, float)))
    return ""


def _browser_output_dict(result: dict[str, Any]) -> dict[str, Any]:
    """Flatten Jupyter cell outputs into stdout/stderr/result/executionError."""
    outer = dict(result)
    payload: Any = result
    for _ in range(4):
        if not isinstance(payload, dict) or "outputs" in payload:
            break
        nxt: dict[str, Any] | None = None
        for key in ("result", "data"):
            value = payload.get(key)
            if isinstance(value, dict):
                nxt = value
                break
            if isinstance(value, str) and value.strip().startswith(("{", "[")):
                try:
                    parsed = json.loads(value)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    nxt = parsed
                    break
        if nxt is None:
            value = payload.get("text")
            if isinstance(value, str) and value.strip().startswith("{"):
                try:
                    parsed = json.loads(value)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    nxt = parsed
        if nxt is None:
            break
        payload = nxt
    if not isinstance(payload, dict) or not isinstance(payload.get("outputs"), list):
        return outer
    stdout: list[str] = []
    stderr: list[str] = []
    results: list[str] = []
    errors: list[dict[str, Any]] = []
    for item in payload["outputs"]:
        if not isinstance(item, dict):
            continue
        kind = item.get("output_type") or item.get("type")
        if kind == "stream":
            text = _text_of(item.get("text"))
            if item.get("name") == "stderr":
                stderr.append(text)
            else:
                stdout.append(text)
        elif kind in ("execute_result", "display_data", "update_display_data"):
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            text = _text_of(data.get("text/plain"))
            if text:
                results.append(text)
        elif kind == "error":
            errors.append(
                {
                    "name": str(item.get("ename") or "Error"),
                    "value": str(item.get("evalue") or ""),
                    "traceback": item.get("traceback") if isinstance(item.get("traceback"), list) else [],
                }
            )
    out: dict[str, Any] = {
        "stdout": "".join(stdout),
        "stderr": "".join(stderr),
        "result": "\n".join(results),
    }
    for key in ("status", "execution_id", "executionId", "cellId", "cell_id", "error"):
        if key in outer:
            out[key] = outer[key]
        elif key in payload:
            out[key] = payload[key]
    if errors:
        out["executionError"] = errors[0]
    elif outer.get("executionError") or outer.get("execution_error"):
        out["executionError"] = outer.get("executionError") or outer.get("execution_error")
    text_parts = [p for p in (out["stdout"], out["stderr"], out["result"]) if p]
    out["text"] = "\n".join(text_parts)
    status = str(out.get("status") or "").lower()
    if not errors and status in ("failed", "error", "cancelled"):
        out["executionError"] = {"name": "ExecutionError", "value": str(out.get("error") or out.get("text") or status)}
    return out


def _extract_cell_id(result: dict[str, Any]) -> str:
    def walk(value: Any, depth: int = 0) -> str:
        if depth > 6:
            return ""
        if isinstance(value, dict):
            for key in ("cellId", "cell_id", "newCellId", "new_cell_id"):
                found = value.get(key)
                if isinstance(found, str) and found.strip():
                    return found.strip()
            for key in ("result", "data", "text", "message"):
                nested = value.get(key)
                if isinstance(nested, (dict, list)):
                    found = walk(nested, depth + 1)
                    if found:
                        return found
                elif isinstance(nested, str) and nested.strip():
                    text = nested.strip()
                    if text.startswith(("{", "[")):
                        try:
                            found = walk(json.loads(text), depth + 1)
                        except ValueError:
                            found = ""
                        if found:
                            return found
                    elif re.fullmatch(r"[A-Za-z0-9_-]{3,80}", text):
                        return text
            for nested in value.values():
                if isinstance(nested, (dict, list)):
                    found = walk(nested, depth + 1)
                    if found:
                        return found
        elif isinstance(value, list):
            for nested in value:
                found = walk(nested, depth + 1)
                if found:
                    return found
        return ""

    return walk(result)


def _extract_execution_id(result: dict[str, Any]) -> str:
    for key in ("execution_id", "executionId"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


async def _poll_browser_execution(
    client: Any,
    tools: list[dict[str, Any]],
    poll_name: str,
    execution_id: str,
    initial: dict[str, Any],
    timeout_s: float = 120.0,
    cell_id: str = "",
) -> dict[str, Any]:
    """Poll a non-blocking browser run (forked bridges) until it ends."""
    props = tool_schema(tools, poll_name).get("properties")
    props = props if isinstance(props, dict) else {}
    cursor = 0
    pieces: list[str] = list(initial.pop("output_chunks", []) or [])
    base_text = str(initial.get("text") or "")
    if base_text:
        pieces.append(base_text)
    deadline = time.monotonic() + max(1.0, timeout_s)
    result = initial
    while time.monotonic() < deadline:
        args: dict[str, Any] = {}
        exec_key = next((k for k in props if "exec" in k.lower() and "id" in k.lower()), None)
        cell_key = next((k for k in ("cellId", "cell_id") if k in props), None)
        if "execution_id" in props or not props:
            args["execution_id"] = execution_id
        elif exec_key is not None:
            args[exec_key] = execution_id
        elif cell_key is not None and cell_id:
            args[cell_key] = cell_id  # get_cell_output-style tools key on the cell
        else:
            args["execution_id"] = execution_id
        if "cursor" in props:
            args["cursor"] = cursor
        if "wait_seconds" in props:
            args["wait_seconds"] = 5
        polled = await client.call_tool(poll_name, args)
        result = _browser_output_dict(polled)
        text = _result_text(result)
        if text:
            pieces.append(text)
        next_cursor = result.get("next_cursor") or result.get("cursor")
        if isinstance(next_cursor, int):
            cursor = next_cursor
        status = str(result.get("status") or "").lower()
        if result.get("executionError") or status in (
            "completed",
            "succeeded",
            "failed",
            "error",
            "cancelled",
            "timeout",
            "idle",
            "done",
            "finished",
        ):
            break
        if not status and text and not execution_id:
            break  # a cell-output tool without a status: the output is the answer
        await asyncio.sleep(0.2)
    else:
        raise ColabError(f"Colab cell {execution_id} did not finish within {timeout_s:.0f} s")
    result["text"] = "\n".join(p for p in pieces if p).strip()
    return result


async def _exec_browser_code(
    client: Any,
    tools: list[dict[str, Any]],
    code: str,
    cell_tools: dict[str, Any],
) -> dict[str, Any]:
    """Add a code cell, run it, collect outputs, delete the scratch cell."""
    add_name = str(cell_tools["add"])
    props = tool_schema(tools, add_name).get("properties")
    props = props if isinstance(props, dict) else {}
    args: dict[str, Any] = {}
    if props:
        code_key = next((k for k in props if k.lower() in ("code", "source")), None)
        if code_key is None:
            code_key = next((k for k in props if "code" in k.lower()), "code")
    else:
        code_key = "code"
    args[code_key] = code
    if not props or "language" in props:
        args["language"] = "python"
    index_key = next((k for k in ("cellIndex", "cell_index", "index") if k in props), None)
    if index_key:
        args[index_key] = -1
    added = await client.call_tool(add_name, args)
    cell_id = _extract_cell_id(added)
    if not cell_id:
        raise ColabError("add_code_cell did not return a cell id; update the Colab MCP browser bridge")
    try:
        run_name = str(cell_tools["run"])
        run_props = tool_schema(tools, run_name).get("properties")
        run_props = run_props if isinstance(run_props, dict) else {}
        id_key = next((k for k in ("cellId", "cell_id", "id") if k in run_props), "cellId")
        raw = await client.call_tool(run_name, {id_key: cell_id})
        result = _browser_output_dict(raw)
        execution_id = _extract_execution_id(result)
        status = str(result.get("status") or "").lower()
        poll_name = cell_tools.get("poll")
        running = status and status not in ("completed", "succeeded", "failed", "error", "idle", "done", "finished")
        if poll_name and execution_id and running:
            result = await _poll_browser_execution(client, tools, str(poll_name), execution_id, result)
        elif poll_name and not execution_id and (running or not _result_text(result).strip()):
            # Non-blocking bridges that report output per cell (get_cell_output).
            result = await _poll_browser_execution(client, tools, str(poll_name), "", result, cell_id=cell_id)
        return result
    finally:
        delete_name = cell_tools.get("delete")
        if delete_name:
            try:
                del_props = tool_schema(tools, str(delete_name)).get("properties")
                del_props = del_props if isinstance(del_props, dict) else {}
                del_key = next((k for k in ("cellId", "cell_id") if k in del_props), "cellId")
                await client.call_tool(str(delete_name), {del_key: cell_id})
            except Exception:
                pass


async def _exec_code(
    client: Any,
    tools: list[dict[str, Any]],
    code: str,
    *,
    hosted: bool,
    session: str = "",
    runtime: str = "",
) -> dict[str, Any]:
    if hosted:
        if not session and not runtime:
            raise ColabError("no Colab runtime or session is saved; pass --runtime-id or --session")
        args: dict[str, Any] = {"code": code, "executionId": str(uuid.uuid4())}
        if session:
            args["session"] = session
        else:
            args["runtime"] = runtime
        return await client.call_tool("execute_code", args)
    name = execute_tool_name(tools)
    if name is not None:
        schema = tool_schema(tools, name)
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        args = {}
        if "code" in props or not props:
            code_key = "code"
        else:
            code_key = next((k for k in props if "code" in k.lower()), "source" if "source" in props else "code")
        args[code_key] = code
        if "session" in props and session:
            args["session"] = session
        elif "runtime" in props and runtime:
            args["runtime"] = runtime
        elif "executionId" in props or "execution_id" in props:
            key = "executionId" if "executionId" in props else "execution_id"
            if key in (schema.get("required") or []):
                args[key] = str(uuid.uuid4())
        return await client.call_tool(name, args)
    cell_tools = browser_cell_tools(tools)
    if cell_tools.get("available"):
        return await _exec_browser_code(client, tools, code, cell_tools)
    raise ColabError(
        "this Colab MCP server exposes no code execution tool. For the open-source browser bridge, call "
        "`open_colab_browser_connection` and connect your Colab tab in the browser, then retry; or use the "
        "hosted endpoint with FREEFALL_COLAB_ACCESS_TOKEN."
    )


async def _wait_ready(
    client: Any,
    tools: list[dict[str, Any]],
    *,
    hosted: bool,
    session: str,
    runtime: str,
    timeout_s: float,
    poll_interval_s: float,
    poll_code: str | Callable[[], str] | None,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.0, timeout_s)
    sleep_for = max(MIN_POLL_INTERVAL_S, poll_interval_s)
    while True:
        code = poll_code() if callable(poll_code) else (poll_code or POLL_CODE)
        result = await _exec_code(client, tools, code, hosted=hosted, session=session, runtime=runtime)
        _check_exec_error(result)
        text = _result_text(result)
        endpoint = parse_colab_endpoint(text)
        if endpoint is not None:
            return endpoint
        if time.monotonic() >= deadline:
            raise ColabError(
                f"Qwen did not become ready in the Colab runtime within {timeout_s:.0f} s. "
                "The runtime may still be downloading the model: check /content/freefall-qwen35-run.log in Colab, "
                "or run `freefall colab status` after a minute."
            )
        await asyncio.sleep(min(sleep_for, max(0.0, deadline - time.monotonic())))


async def aprovision_colab(
    *,
    mcp_client: Any = None,
    runtime_id: str | None = None,
    session: str | None = None,
    mode: str = "mcp",
    profile_path: str | os.PathLike[str] | None = None,
    bootstrap_path: str | os.PathLike[str] | None = None,
    timeout_s: float = DEFAULT_PROVISION_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    poll_code: str | Callable[[], str] | None = None,
    port: int = 8000,
    transport: str | None = None,
    env: Mapping[str, str] | None = None,
    client_cm: Any = None,
) -> ColabProfile:
    """Provision Qwen3.5-35B-A3B in Colab through Google Colab MCP and save its profile.

    Hosted HTTP (``colaboratory.googleapis.com/mcp``) supports full runtime and
    session management; the open-source stdio browser bridge reuses the Colab
    session already open in the browser and needs only a code-execution tool.
    """
    if mode not in ("mcp", "auto"):
        raise ColabError("only MCP provisioning is supported; use mcp or auto")
    cm = _entered(client_cm if client_cm is not None else mcp_client)
    if cm is None:
        transport_name = resolve_transport(env, transport or "auto")
        cm = ColabMCPClient(transport=transport_name, env=env)
    bootstrap = _bootstrap_text(bootstrap_path)
    try:
        async with cm as client:
            if hasattr(client, "__aenter__") and not hasattr(client, "list_tools"):
                raise ColabError("the injected MCP client does not expose list_tools/call_tool")
            tools, hosted = await _prepare_tools(client)
            run_id = (runtime_id or "").split("/")[-1].strip() if runtime_id else ""
            session_name = (session or "").strip()
            existing = load_profile(profile_path)
            if hosted:
                if not run_id:
                    listed = await client.call_tool("list_runtimes", {})
                    entries = _runtime_entries(listed)
                    run_id = choose_runtime(entries)
                if not run_id:
                    specs_result = await client.call_tool("list_runtime_specs", {})
                    specs = (
                        specs_result.get("runtimeSpecs") if isinstance(specs_result.get("runtimeSpecs"), list) else []
                    )
                    key = choose_runtime_spec(specs)
                    if key is None:
                        raise ColabError(
                            "no eligible Colab GPU for Qwen3.5-35B-A3B was found (A100/H100/L40S, L4 or T4). "
                            "Your account may have no GPU quota right now; try again later or open a GPU "
                            "notebook in Colab and use the browser bridge (--transport stdio)."
                        )
                    created = await client.call_tool(
                        "create_runtime",
                        {"runtime": {"runtimeSpec": key}, "requestId": str(uuid.uuid4())},
                    )
                    run_id = _runtime_name(created)
                    if not run_id:
                        raise ColabError("create_runtime did not return a runtime name")
                parent = f"runtimes/{run_id}"
                if not session_name:
                    saved_session = existing.session if existing and existing.runtime_id == run_id else ""
                    if saved_session.startswith(parent + "/sessions/"):
                        session_name = saved_session
                if not session_name:
                    opened = await client.call_tool("create_session", {"parent": parent})
                    session_name = opened.get("name") if isinstance(opened.get("name"), str) else ""
                    if not session_name:
                        raise ColabError("create_session did not return a session name")
            else:
                if execute_tool_name(tools) is None and not browser_cell_tools(tools).get("available"):
                    raise ColabError(
                        "this Colab MCP server exposes no code execution tool. For the open-source browser bridge, "
                        "open colab.research.google.com and sign in, connect the Colab browser tab when it opens, then "
                        "retry; or use the hosted endpoint with FREEFALL_COLAB_ACCESS_TOKEN."
                    )

            launch = _launch_code(bootstrap, port=port)
            launched = await _exec_code(client, tools, launch, hosted=hosted, session=session_name, runtime=run_id)
            _check_exec_error(launched)
            endpoint = parse_colab_endpoint(_result_text(launched))
            # Relative redirects etc. are never expected from execute_code; only READY matters here.
            if endpoint is None:
                endpoint = await _wait_ready(
                    client,
                    tools,
                    hosted=hosted,
                    session=session_name,
                    runtime=run_id,
                    timeout_s=timeout_s,
                    poll_interval_s=poll_interval_s,
                    poll_code=poll_code,
                )
    except ColabMCPError as exc:
        raise ColabError(str(exc)) from None
    base_url = normalize_base_url(str(endpoint.get("base_url", "")))
    api_key = endpoint.get("api_key") if isinstance(endpoint.get("api_key"), str) else ""
    model = (
        endpoint.get("model") if isinstance(endpoint.get("model"), str) and endpoint["model"].strip() else DEFAULT_MODEL
    )
    prof = ColabProfile(
        base_url=base_url,
        api_key=api_key.strip(),
        model=model.strip(),
        runtime_id=run_id,
        session=session_name,
        backend=str(endpoint.get("backend") or "vllm"),
        gpu=str(endpoint.get("gpu") or ""),
    )
    save_profile(prof, profile_path)
    return prof


def provision_colab(**kwargs: Any) -> ColabProfile:
    """Synchronous wrapper for :func:`aprovision_colab`."""
    return _run(aprovision_colab(**kwargs))


async def astop_colab(
    *,
    mcp_client: Any = None,
    runtime_id: str | None = None,
    session: str | None = None,
    profile_path: str | os.PathLike[str] | None = None,
    transport: str | None = None,
    env: Mapping[str, str] | None = None,
    client_cm: Any = None,
) -> dict[str, Any]:
    """Stop vLLM and its tunnel in the Colab runtime. Runtime itself stays allocated."""
    prof = load_profile(profile_path)
    run_id = (runtime_id or (prof.runtime_id if prof else "") or "").split("/")[-1].strip()
    session_name = (session or (prof.session if prof else "") or "").strip()
    cm = _entered(client_cm if client_cm is not None else mcp_client)
    if cm is None:
        cm = ColabMCPClient(transport=resolve_transport(env, transport or "auto"), env=env)
    stop_code = (
        "import pathlib, subprocess, sys\n"
        "p = pathlib.Path('/content/freefall_qwen35_bootstrap.py')\n"
        "subprocess.run([sys.executable, str(p), '--stop']) if p.exists() else print('FREEFALL_COLAB_STOPPED')\n"
    )
    try:
        async with cm as client:
            tools, hosted = await _prepare_tools(client)
            result = await _exec_code(client, tools, stop_code, hosted=hosted, session=session_name, runtime=run_id)
            _check_exec_error(result)
            stopped = "FREEFALL_COLAB_STOPPED" in _result_text(result)
    except ColabMCPError as exc:
        raise ColabError(str(exc)) from None
    return {"stopped": stopped, "runtime_id": run_id, "session": session_name}


def stop_colab(**kwargs: Any) -> dict[str, Any]:
    """Synchronous wrapper for :func:`astop_colab`."""
    return _run(astop_colab(**kwargs))


def _run(coro: Awaitable[Any]) -> Any:
    return asyncio.run(coro)  # type: ignore[arg-type]
