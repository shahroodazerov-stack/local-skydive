"""Offline tests for the Colab MCP client, probing, provisioning and CLI hook."""

from __future__ import annotations

import argparse
import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from freefall.colab import (
    ColabError,
    ColabMCPClient,
    ColabMCPError,
    colab_status,
    connect_colab,
    load_profile,
    provision_colab,
)
from freefall.colab.cli import add_parser
from freefall.colab.mcp_client import (
    MARKER,
    browser_cell_tools,
    command_argv,
    execute_tool_name,
    parse_colab_endpoint,
    resolve_transport,
)
from freefall.colab.provision import choose_runtime, choose_runtime_spec, normalize_base_url

KEY = "colab-test-key-0123456789abcdef"
BASE = "https://demo.trycloudflare.com/v1"
READY = json.dumps(
    {
        "base_url": BASE,
        "api_key": KEY,
        "model": "qwen3.5-35b-a3b",
        "backend": "vllm",
        "gpu": "NVIDIA A100-SXM4-40GB",
    }
)


# ------------------------------------------------------------------ pure helpers
@pytest.mark.parametrize(
    "text",
    [
        f"{MARKER} {READY}\n",
        f"[freefall-colab] ready\n{MARKER} {READY}\ntrailing",
        json.dumps({"stdout": f"{MARKER} {READY}\n"}),
        json.dumps(
            {"result": {"outputs": [{"output_type": "stream", "name": "stdout", "text": [f"{MARKER} {READY}\n"]}]}}
        ),
    ],
)
def test_parse_ready_endpoint_variants(text):
    data = parse_colab_endpoint(text)
    assert data is not None and data["base_url"] == BASE and data["api_key"] == KEY


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no marker",
        f"{MARKER} not json",
        f'{MARKER} {{"base_url": ""}}',
        f'{MARKER}\n{{"base_url": "https://x/v1"}}',
    ],
)
def test_parse_ready_endpoint_rejects_bad_input(text):
    assert parse_colab_endpoint(text) is None


def test_transport_resolution_and_command_argv(monkeypatch):
    assert resolve_transport({}) == "stdio"
    assert resolve_transport({"FREEFALL_COLAB_ACCESS_TOKEN": "tok"}) == "http"
    assert resolve_transport({"FREEFALL_COLAB_ACCESS_TOKEN": "tok"}, "stdio") == "stdio"
    assert resolve_transport({"FREEFALL_COLAB_MCP_TRANSPORT": "hosted"}) == "http"
    with pytest.raises(ColabMCPError, match="transport"):
        resolve_transport({}, "carrier-pigeon")
    assert command_argv({})[:3] == ["uvx", "--from", "git+https://github.com/googlecolab/colab-mcp"]
    assert command_argv({"FREEFALL_COLAB_MCP_COMMAND": "python -m my_colab_mcp"}) == ["python", "-m", "my_colab_mcp"]
    with pytest.raises(ColabMCPError):
        command_argv({"FREEFALL_COLAB_MCP_COMMAND": "'unterminated"})


def test_execute_tool_discovery():
    tools = [{"name": "list_runtimes"}, {"name": "colab_run_code_tool"}, {"name": "nothing"}]
    assert execute_tool_name(tools) == "colab_run_code_tool"
    assert execute_tool_name([{"name": "list_runtimes"}]) is None
    # Browser bridge cell tools take a cellId, not code; they are not direct tools.
    browser = [
        {"name": "add_code_cell", "inputSchema": {"properties": {"code": {}, "cellIndex": {}, "language": {}}}},
        {"name": "run_code_cell", "inputSchema": {"properties": {"cellId": {}}}},
        {"name": "colab_run_code_tool", "inputSchema": {"properties": {"source": {}}}},
    ]
    assert execute_tool_name(browser[:2]) is None
    assert execute_tool_name(browser) == "colab_run_code_tool"
    cell = browser_cell_tools(
        [
            {"name": "open_colab_browser_connection"},
            {"name": "add_code_cell"},
            {"name": "run_code_cell"},
            {"name": "delete_cell"},
        ]
    )
    assert cell == {
        "add": "add_code_cell",
        "run": "run_code_cell",
        "poll": None,
        "delete": "delete_cell",
        "open": "open_colab_browser_connection",
        "available": True,
    }


def test_normalize_base_url_adds_v1_only_for_bare_origin():
    assert normalize_base_url("https://demo.trycloudflare.com/") == "https://demo.trycloudflare.com/v1"
    assert normalize_base_url("https://demo.trycloudflare.com/v1/") == "https://demo.trycloudflare.com/v1"
    assert normalize_base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    with pytest.raises(ColabError, match="cleartext"):
        normalize_base_url("http://colab.example.com/v1")
    with pytest.raises(ColabError):
        normalize_base_url("https://user:pass@example.com/v1")
    for bad in ("https://demo.example?x=1", "https://demo.example#frag", "https://demo.example /v1"):
        with pytest.raises(ColabError):
            normalize_base_url(bad)


# ------------------------------------------------------------------ MCP client
class FakeSession:
    def __init__(self, tools=None, replies=None):
        self._tools = tools or []
        self._replies = list(replies or [])
        self.calls = []

    async def list_tools(self):
        return {"tools": self._tools}

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        reply = self._replies.pop(0) if self._replies else {"text": "{}"}
        if callable(reply):
            reply = reply(name, arguments)
        if isinstance(reply, BaseException):
            raise reply
        return reply


class FakeMCP:
    """Async context manager pretending to be ColabMCPClient (hosted tools)."""

    def __init__(self, tools=None, replies=None):
        self.tools = (
            tools
            if tools is not None
            else [
                {"name": n, "inputSchema": {"type": "object"}}
                for n in ("list_runtimes", "list_runtime_specs", "create_runtime", "create_session", "execute_code")
            ]
        )
        self.replies = list(replies or [])
        self.calls = []
        self.session = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def list_tools(self):
        return self.tools

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        reply = self.replies.pop(0) if self.replies else {"text": "{}"}
        if isinstance(reply, BaseException):
            raise reply
        return reply


def test_client_injected_session_parses_results_and_redacts_errors():
    tools = [{"name": "execute_code", "description": "run", "inputSchema": {"type": "object"}}]

    def factory():
        session = FakeSession(
            tools=tools,
            replies=[
                {"content": [{"type": "text", "text": '{"stdout": "ok"}'}], "isError": False},
                {"content": [{"type": "text", "text": "plain text"}]},
                {"content": [{"type": "text", "text": f"bad token {KEY}"}], "isError": True},
                RuntimeError(f"boom {KEY}"),
            ],
        )

        @asynccontextmanager
        async def cm():
            yield session

        cm.session = session
        return cm

    async def go():
        cm = factory()
        async with ColabMCPClient(session_factory=cm, token=KEY) as client:
            listed = await client.list_tools()
            assert listed == [{"name": "execute_code", "description": "run", "inputSchema": {"type": "object"}}]
            assert await client.call_tool("execute_code", {"code": "print(1)"}) == {
                "stdout": "ok",
                "text": '{"stdout": "ok"}',
            }
            assert await client.call_tool("execute_code", {"code": "print(2)"}) == {"text": "plain text"}
            with pytest.raises(ColabMCPError) as err:
                await client.call_tool("execute_code", {"code": "x"})
            assert "failed" in str(err.value) and KEY not in str(err.value) and "[redacted]" in str(err.value)
            with pytest.raises(ColabMCPError) as err2:
                await client.call_tool("execute_code", {"code": "x"})
            assert KEY not in str(err2.value) and "RuntimeError" in str(err2.value)

    asyncio.run(go())


def test_client_outside_context_and_missing_http_token():
    async def go():
        client = ColabMCPClient(env={})
        with pytest.raises(ColabMCPError, match="not connected"):
            await client.list_tools()
        with pytest.raises(ColabMCPError, match="FREEFALL_COLAB_ACCESS_TOKEN"):
            async with ColabMCPClient(env={}, transport="http"):
                pass

    asyncio.run(go())


# ------------------------------------------------------------------ probing / connect
def handler(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/v1/models"
    if request.headers.get("authorization") == f"Bearer {KEY}":
        return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen3.5-35b-a3b"}]})
    return httpx.Response(401, json={"error": "bad key"})


def test_connect_probes_saves_and_status_never_leaks_key(tmp_path):
    profile = tmp_path / "colab.json"
    transport = httpx.MockTransport(handler)
    saved = connect_colab(BASE, api_key=KEY, profile_path=profile, transport=transport)
    assert saved.base_url == BASE and saved.api_key == KEY
    assert load_profile(profile) == saved
    status = colab_status(profile, transport=transport)
    assert status["configured"] and status["reachable"] and status["models"] == ["qwen3.5-35b-a3b"]
    assert KEY not in json.dumps(status)
    # Wrong key: clear error, profile untouched, key not echoed.
    bad = tmp_path / "bad.json"
    with pytest.raises(ColabError) as err:
        connect_colab(BASE, api_key="wrong-key", profile_path=bad, transport=transport)
    assert "401" in str(err.value) and "wrong-key" not in str(err.value)
    assert load_profile(bad) is None
    # Model must match what the endpoint serves.
    with pytest.raises(ColabError, match="serves qwen3.5-35b-a3b"):
        connect_colab(BASE, api_key=KEY, model="other-model", profile_path=tmp_path / "m.json", transport=transport)


def test_connect_no_probe_and_unconfigured_status(tmp_path):
    profile = tmp_path / "colab.json"
    status = colab_status(profile)
    assert status["configured"] is False and status["reachable"] is False and "No Colab endpoint" in status["detail"]
    saved = connect_colab("http://127.0.0.1:8000/", api_key="", profile_path=profile, probe=False)
    assert saved.base_url == "http://127.0.0.1:8000/v1"


# ------------------------------------------------------------------ provisioning
SPECS = {
    "runtimeSpecs": [
        {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}},
        {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
        {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}},
        {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}},
    ]
}


def hosted_replies(pending_first=True):
    poll = [{"stdout": "FREEFALL_COLAB_PENDING"}] if pending_first else []
    return [
        {"runtimes": []},  # list_runtimes
        SPECS,  # list_runtime_specs
        {"name": "runtimes/rt-1"},  # create_runtime
        {"name": "runtimes/rt-1/sessions/se-1"},  # create_session
        {"stdout": "FREEFALL_COLAB_LAUNCHED 4321\n"},  # execute_code launch
        *poll,
        {"stdout": f"[freefall-colab] vLLM ready\n{MARKER} {READY}\n", "executionError": ""},  # poll ready
    ]


def test_provision_hosted_mcp_full_flow(tmp_path):
    fake = FakeMCP(replies=hosted_replies())
    prof = provision_colab(
        mcp_client=fake,
        profile_path=tmp_path / "colab.json",
        poll_interval_s=0,
        timeout_s=2,
    )
    assert prof.base_url == BASE and prof.api_key == KEY and prof.runtime_id == "rt-1"
    assert prof.session == "runtimes/rt-1/sessions/se-1" and prof.gpu == "NVIDIA A100-SXM4-40GB"
    assert load_profile(tmp_path / "colab.json").api_key == KEY
    names = [name for name, _ in fake.calls]
    assert names[:4] == ["list_runtimes", "list_runtime_specs", "create_runtime", "create_session"]
    create = fake.calls[2][1]
    assert create["runtime"]["runtimeSpec"] == {
        "variant": "VARIANT_GPU",
        "accelerator": "A100",
        "shape": "SHAPE_HIGHMEM",
    }
    assert len(create["requestId"]) == 36  # UUID4
    assert fake.calls[3][1] == {"parent": "runtimes/rt-1"}
    assert names[4:] == ["execute_code", "execute_code", "execute_code"]
    launch, poll1, poll2 = [args for _, args in fake.calls[4:]]
    for call in (launch, poll1, poll2):
        assert call["session"] == "runtimes/rt-1/sessions/se-1" and call["executionId"]
    assert len({launch["executionId"], poll1["executionId"], poll2["executionId"]}) == 3
    assert "freefall_qwen35_bootstrap.py" in launch["code"] and "--port" in launch["code"]
    # The launch payload embeds a valid, decodable bootstrap script.
    import base64
    import re

    encoded = re.search(r"b64decode\('([^']+)'\)", launch["code"]).group(1)
    source = base64.b64decode(encoded).decode("utf-8")
    compile(source, "qwen35_bootstrap.py", "exec")
    assert "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4" in source


def test_provision_reuses_runtime_and_explicit_session(tmp_path):
    fake = FakeMCP(
        replies=[
            {"runtimes": [{"name": "runtimes/running-9"}]},
            {"name": "runtimes/running-9/sessions/s-2"},
            {"stdout": "FREEFALL_COLAB_LAUNCHED 1"},
            {"stdout": MARKER + " " + READY},
        ]
    )
    prof = provision_colab(mcp_client=fake, profile_path=tmp_path / "p.json", poll_interval_s=0, timeout_s=1)
    assert prof.runtime_id == "running-9"
    assert [n for n, _ in fake.calls][:3] == ["list_runtimes", "create_session", "execute_code"]
    assert not any(n in ("create_runtime", "list_runtime_specs") for n, _ in fake.calls)

    fake2 = FakeMCP(
        tools=[
            {
                "name": "execute_code",
                "inputSchema": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}, "session": {"type": "string"}},
                },
            }
        ],
        replies=[{"stdout": MARKER + " " + READY}],
    )
    prof2 = provision_colab(
        mcp_client=fake2,
        runtime_id="runtimes/rt-7",
        session="runtimes/rt-7/sessions/s-9",
        profile_path=tmp_path / "p2.json",
        timeout_s=1,
    )
    assert prof2.runtime_id == "rt-7" and prof2.session == "runtimes/rt-7/sessions/s-9"
    args = fake2.calls[0][1]
    assert args["session"] == "runtimes/rt-7/sessions/s-9" and "executionId" not in args  # bridge-style tool


def test_provision_refuses_when_no_big_gpu_and_reports_exec_errors(tmp_path):
    fake = FakeMCP(
        replies=[
            {"runtimes": []},
            {
                "runtimeSpecs": [
                    {
                        "eligible": True,
                        "key": {"variant": "VARIANT_GPU", "accelerator": "V100", "shape": "SHAPE_STANDARD"},
                    }
                ]
            },
        ]
    )
    with pytest.raises(ColabError, match="no eligible Colab GPU"):
        provision_colab(mcp_client=fake, profile_path=tmp_path / "p.json", timeout_s=1)
    assert "create_runtime" not in [n for n, _ in fake.calls]
    # L4 and T4 now run through llama.cpp: they are fallbacks, not refused.
    l4_only = [{"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}}]
    assert choose_runtime_spec(l4_only)["accelerator"] == "L4"

    fake2 = FakeMCP(
        replies=[
            {"runtimes": [{"name": "runtimes/r"}]},
            {"name": "runtimes/r/sessions/s"},
            {"stdout": "", "executionError": "T4 has 16 GB and cannot hold Qwen"},
        ]
    )
    with pytest.raises(ColabError, match="T4 has 16 GB"):
        provision_colab(mcp_client=fake2, profile_path=tmp_path / "p.json", timeout_s=1)
    assert load_profile(tmp_path / "p.json") is None


def test_provision_times_out_with_helpful_message(tmp_path):
    fake = FakeMCP(
        replies=[
            {"runtimes": [{"name": "runtimes/r"}]},
            {"name": "runtimes/r/sessions/s"},
            {"stdout": "launched"},
            {"stdout": "FREEFALL_COLAB_PENDING"},
            {"stdout": "FREEFALL_COLAB_PENDING"},
        ]
    )
    with pytest.raises(ColabError, match="did not become ready"):
        provision_colab(mcp_client=fake, profile_path=tmp_path / "p.json", poll_interval_s=0, timeout_s=0)


def test_choose_runtime_spec_prefers_big_gpus_then_l4_then_t4():
    chosen = choose_runtime_spec(SPECS["runtimeSpecs"])
    assert chosen["accelerator"] == "A100" and chosen["shape"] == "SHAPE_HIGHMEM"
    assert choose_runtime_spec(SPECS["runtimeSpecs"][:2])["accelerator"] == "L4"  # T4 and L4 only
    assert (
        choose_runtime_spec(
            [{"eligible": True, "key": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}}]
        )
        is None
    )
    assert (
        choose_runtime(
            [
                {"name": "runtimes/l4", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4"}},
                {"name": "runtimes/a100", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "A100"}},
            ]
        )
        == "a100"
    )
    assert choose_runtime([{"name": "runtimes/unknown"}]) == "unknown"
    assert choose_runtime([{"name": "runtimes/t4", "runtimeSpec": {"accelerator": "T4"}}]) == "t4"
    assert choose_runtime([{"name": "runtimes/v100", "runtimeSpec": {"accelerator": "V100"}}]) == ""


def test_provision_connects_with_configured_transport(monkeypatch, tmp_path):
    seen = {}

    class SpyMCP(FakeMCP):
        def __init__(self, *, transport=None, env=None):
            seen["transport"] = transport
            seen["env"] = env
            super().__init__(
                replies=[
                    {"runtimes": [{"name": "runtimes/r"}]},
                    {"name": "runtimes/r/sessions/s"},
                    {"stdout": MARKER + " " + READY},
                ]
            )

    monkeypatch.setattr("freefall.colab.provision.ColabMCPClient", SpyMCP)
    prof = provision_colab(profile_path=tmp_path / "p.json", env={"FREEFALL_COLAB_ACCESS_TOKEN": "tok"}, timeout_s=1)
    assert prof.base_url == BASE
    assert seen["transport"] == "http"


def test_provision_through_browser_bridge_cell_tools(tmp_path):
    class BrowserMCP:
        def __init__(self):
            self.connected = False
            self.calls = []
            self.run_count = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def list_tools(self):
            if not self.connected:
                return [{"name": "open_colab_browser_connection", "inputSchema": {"type": "object", "properties": {}}}]
            return [
                {
                    "name": "add_code_cell",
                    "inputSchema": {"type": "object", "properties": {"code": {}, "language": {}, "cellIndex": {}}},
                },
                {"name": "run_code_cell", "inputSchema": {"type": "object", "properties": {"cellId": {}}}},
                {"name": "delete_cell", "inputSchema": {"type": "object", "properties": {"cellId": {}}}},
            ]

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            if name == "open_colab_browser_connection":
                self.connected = True
                return {"result": True, "text": "true"}
            if name == "add_code_cell":
                return {"newCellId": "cell-1"}
            if name == "delete_cell":
                return {"text": "ok"}
            if name == "run_code_cell":
                assert arguments == {"cellId": "cell-1"}
                self.run_count += 1
                if self.run_count == 1:
                    return {
                        "outputs": [
                            {"output_type": "stream", "name": "stdout", "text": ["FREEFALL_COLAB_LAUNCHED 42\n"]}
                        ]
                    }
                return {
                    "result": {
                        "outputs": [{"output_type": "stream", "name": "stdout", "text": [MARKER + " " + READY + "\n"]}]
                    }
                }
            return {"text": "{}"}

    fake = BrowserMCP()
    prof = provision_colab(mcp_client=fake, profile_path=tmp_path / "b.json", poll_interval_s=0, timeout_s=2)
    assert prof.base_url == BASE and prof.api_key == KEY and prof.model == "qwen3.5-35b-a3b"
    assert load_profile(tmp_path / "b.json").api_key == KEY
    names = [n for n, _ in fake.calls]
    assert names == [
        "open_colab_browser_connection",
        "add_code_cell",
        "run_code_cell",
        "delete_cell",
        "add_code_cell",
        "run_code_cell",
        "delete_cell",
    ]
    add_args = fake.calls[1][1]
    assert "freefall_qwen35_bootstrap.py" in add_args["code"] and add_args["cellIndex"] == -1
    assert add_args["language"] == "python"
    assert fake.calls[2][1] == {"cellId": "cell-1"}


def test_browser_bridge_without_connection_explains_next_step(tmp_path):
    fake = FakeMCP(
        tools=[
            {"name": "open_colab_browser_connection", "inputSchema": {"type": "object", "properties": {}}},
            {"name": "add_code_cell", "inputSchema": {"type": "object", "properties": {"code": {}}}},
            {"name": "run_code_cell", "inputSchema": {"type": "object", "properties": {"cellId": {}}}},
        ],
        replies=[{"result": False, "text": "false"}],
    )

    # run_code_cell still has no code property but run_code_cell with a real
    # browser connection would work; simulate an empty tool list after open.
    async def no_tools():
        return [{"name": "open_colab_browser_connection"}]

    fake.list_tools = no_tools
    with pytest.raises(ColabError, match="open colab.research.google.com"):
        provision_colab(mcp_client=fake, profile_path=tmp_path / "x.json", timeout_s=1)


# ------------------------------------------------------------------ CLI hook
def parser():
    root = argparse.ArgumentParser(prog="freefall")
    sub = root.add_subparsers(dest="command")
    add_parser(sub)
    return root


def test_cli_parser_connect_notebook_status_and_no_key_printed(tmp_path, monkeypatch, capsys):
    root = parser()
    args = root.parse_args(
        ["colab", "connect", "--url", BASE, "--api-key", KEY, "--no-probe", "--profile", str(tmp_path / "p.json")]
    )
    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert BASE in out and KEY not in out and "colab:qwen3.5-35b-a3b" in out

    nb = tmp_path / "out" / "nb.ipynb"
    args = root.parse_args(["colab", "notebook", "--out", str(nb)])
    assert args.func(args) == 0
    assert nb.exists() and "nb.ipynb" in capsys.readouterr().out.lower()

    monkeypatch.setattr(
        "freefall.colab.provision.colab_status",
        lambda path: {
            "configured": True,
            "reachable": True,
            "base_url": BASE,
            "model": "qwen3.5-35b-a3b",
            "models": [],
            "detail": "reachable",
        },
    )
    args = root.parse_args(["colab", "status", "--json", "--profile", str(tmp_path / "p.json")])
    assert args.func(args) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["reachable"] is True and KEY not in json.dumps(printed)
    # No subcommand prints usage and exits 2.
    args = root.parse_args(["colab"])
    assert args.func(args) == 2


def test_cli_connect_failure_exit_code(tmp_path, capsys):
    root = parser()
    args = root.parse_args(["colab", "connect", "--url", "http://remote.example/v1", "--no-probe"])
    assert args.func(args) == 1
    assert "error:" in capsys.readouterr().out
