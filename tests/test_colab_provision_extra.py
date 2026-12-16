"""Extra offline coverage for Colab provisioning helpers and stop_colab."""

from __future__ import annotations

import pytest

from freefall.colab import provision as prov
from freefall.colab.mcp_client import ColabMCPError
from freefall.colab.profile import ColabError, ColabProfile


class FakeMCP:
    def __init__(self, tools=None, replies=None):
        self.tools = (
            tools
            if tools is not None
            else [
                {"name": "list_runtimes", "inputSchema": {"type": "object"}},
                {"name": "execute_code", "inputSchema": {"type": "object"}},
            ]
        )
        self.replies = list(replies or [])
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def list_tools(self):
        return self.tools

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        reply = self.replies.pop(0) if self.replies else {"text": "FREEFALL_COLAB_STOPPED"}
        if isinstance(reply, BaseException):
            raise reply
        return reply


def test_result_text_check_exec_error_and_bootstrap_text(tmp_path):
    assert prov._result_text({"stdout": "out", "result": {"a": 1}, "text": "txt", "stderr": "err"}) == (
        "out\n{'a': 1}\ntxt\nerr"
    )
    assert prov._result_text({"stdout": 5, "result": None, "text": "", "stderr": None}) == ""
    assert prov._result_text({"result": 7}) == "7"

    prov._check_exec_error({})
    prov._check_exec_error({"executionError": None})
    with pytest.raises(ColabError, match="Colab code execution failed: boom"):
        prov._check_exec_error({"executionError": {"message": "boom"}})
    with pytest.raises(ColabError, match="execution failed: value boom"):
        prov._check_exec_error({"execution_error": {"value": "value boom"}})
    with pytest.raises(ColabError, match='"code": 500'):
        prov._check_exec_error({"execution_error": {"code": 500}})
    with pytest.raises(ColabError, match="plain failure"):
        prov._check_exec_error({"execution_error": "plain failure"})

    text = prov._bootstrap_text()
    assert "FREEFALL_COLAB_READY" in text and "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4" in text
    custom = tmp_path / "bootstrap.py"
    custom.write_text("# custom bootstrap\n", encoding="utf-8")
    assert prov._bootstrap_text(custom) == "# custom bootstrap\n"
    with pytest.raises(ColabError, match="cannot read the Colab bootstrap script"):
        prov._bootstrap_text(tmp_path / "missing.py")


def test_launch_code_and_text_helpers():
    code = prov._launch_code("print('hello')\n", port=9000)
    assert "FREEFALL_COLAB_LAUNCHED" in code and "'--port', '9000'" in code
    assert "freefall_qwen35_bootstrap.py" in code and "os.umask(0o077)" in code
    assert prov.LAUNCHED_MARKER in code

    assert prov._text_of("plain") == "plain"
    assert prov._text_of(["a", 1, 2.5, None, {"x": 1}]) == "a12.5"
    assert prov._text_of({"not": "text"}) == ""
    assert prov._text_of(None) == ""


def test_runtime_scoring_and_selection():
    assert prov._runtime_name("runtimes/a") == "a"
    assert prov._runtime_name({"name": "runtimes/b"}) == "b"
    assert prov._runtime_name({"runtimeId": "c"}) == "c"
    assert prov._runtime_name({"name": 5}) == ""
    assert prov._runtime_name(None) == ""

    entries = [{"name": "runtimes/a"}]
    assert prov._runtime_entries({"runtimes": entries}) == entries
    assert prov._runtime_entries({"items": entries}) == entries
    assert prov._runtime_entries({"data": entries}) == entries
    assert prov._runtime_entries({}) == []

    assert prov._spec_key(None) is None
    assert prov._spec_key("not a dict") is None
    assert prov._spec_key({"key": {"accelerator": "A100"}}) is None
    assert prov._spec_key({"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}}) == {
        "variant": "VARIANT_GPU",
        "accelerator": "A100",
        "shape": "SHAPE_HIGHMEM",
    }
    assert prov._spec_key({"runtimeSpec": {"variant": "V", "accelerator": "H100", "ignored": 1}}) == {
        "variant": "V",
        "accelerator": "H100",
    }

    assert prov._runtime_spec_score("A100") == 70
    assert prov._runtime_spec_score("a100", "SHAPE_HIGHMEM") == 80
    assert prov._runtime_spec_score("H100") == 85
    assert prov._runtime_spec_score("h200", "shape_highmem") == 90
    assert prov._runtime_spec_score("L40S") == 75
    assert prov._runtime_spec_score("A100-80") == 75
    assert prov._runtime_spec_score("L4") == 30
    assert prov._runtime_spec_score("T4") == 20
    assert prov._runtime_spec_score("V100") == 0

    # Ineligible, CPU, and missing-key specs are skipped; highest GPU wins.
    chosen = prov.choose_runtime_spec(
        [
            "skip",
            {"eligible": False, "key": {"variant": "VARIANT_GPU", "accelerator": "H200"}},
            {"key": {"variant": "VARIANT_CPU", "accelerator": "A100"}},
            {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}},
            {"key": {"variant": "VARIANT_GPU", "accelerator": "H100"}},
        ]
    )
    assert chosen == {"variant": "VARIANT_GPU", "accelerator": "H100"}
    assert prov.choose_runtime_spec([{"key": {"variant": "VARIANT_CPU", "accelerator": "A100"}}]) is None

    # Runtime selection: prefer the best GPU spec, skip CPU, keep fallbacks.
    runtimes = [
        {"name": "runtimes/cpu", "runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "CPU"}},
        {"name": "runtimes/l4", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4"}},
        {"name": "runtimes/a100", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "A100"}},
        {"name": "runtimes/h100", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "H100"}},
    ]
    assert prov.choose_runtime(runtimes) == "h100"
    assert prov.choose_runtime(runtimes[:3]) == "a100"
    # Spec-less runtimes are reused as a fallback rather than creating a new one.
    assert prov.choose_runtime([{"name": "runtimes/legacy"}]) == "legacy"
    assert (
        prov.choose_runtime(
            [{"name": "runtimes/legacy"}, {"name": "runtimes/big", "runtimeSpec": {"accelerator": "H100"}}]
        )
        == "big"
    )
    assert prov.choose_runtime([{"name": "", "runtimeSpec": {}}]) == ""
    assert prov.choose_runtime([]) == ""


def test_entered_helper_accepts_client_factory_and_rejects_other():
    class DummyCM:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    cm = DummyCM()
    assert prov._entered(None) is None
    assert prov._entered(cm) is cm
    assert prov._entered(lambda: cm) is cm
    with pytest.raises(ColabError, match="mcp_client must be"):
        prov._entered(42)
    with pytest.raises(ColabError, match="mcp_client must be"):
        prov._entered(lambda: 42)


def test_prepare_tools_hosted_browser_and_no_opener():
    import asyncio

    class SimpleMCP:
        def __init__(self, tools):
            self.tools = list(tools)
            self.calls = []

        async def list_tools(self):
            return self.tools

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return {"text": "{}"}

    async def go():
        hosted = await prov._prepare_tools(SimpleMCP([{"name": "list_runtimes"}, {"name": "execute_code"}]))
        assert hosted[1] is True and len(hosted[0]) == 2

        browser = SimpleMCP([{"name": "add_code_cell"}, {"name": "run_code_cell"}])
        tools, is_hosted = await prov._prepare_tools(browser, open_browser=False)
        assert is_hosted is False and len(tools) == 2 and browser.calls == []

        no_opener = SimpleMCP([{"name": "add_code_cell"}])
        tools, is_hosted = await prov._prepare_tools(no_opener)
        assert is_hosted is False and no_opener.calls == []

        opened = SimpleMCP([{"name": "open_colab_browser_connection"}])
        opened.tools = [{"name": "open_colab_browser_connection"}]

        async def list_tools_after_open():
            if opened.calls:
                return [{"name": "list_runtimes"}, {"name": "execute_code"}]
            return opened.tools

        opened.list_tools = list_tools_after_open
        tools, is_hosted = await prov._prepare_tools(opened)
        assert is_hosted is True and opened.calls == [("open_colab_browser_connection", {})]

    asyncio.run(go())


def test_stop_colab_uses_profile_session_runtime_and_reports_errors(monkeypatch):
    profile = ColabProfile(
        base_url="https://demo.trycloudflare.com/v1",
        runtime_id="runtimes/rt-9",
        session="sess-1",
    )
    monkeypatch.setattr(prov, "load_profile", lambda path: profile)
    fake = FakeMCP(replies=[{"stdout": "FREEFALL_COLAB_STOPPED\n"}])
    result = prov.stop_colab(mcp_client=fake)
    assert result == {"stopped": True, "runtime_id": "rt-9", "session": "sess-1"}
    name, args = fake.calls[0]
    assert name == "execute_code" and args["session"] == "sess-1" and "runtime" not in args
    assert "--stop" in args["code"] and args["executionId"]

    # Explicit runtime wins, no session is saved; missing marker reports not stopped.
    monkeypatch.setattr(prov, "load_profile", lambda path: None)
    fake2 = FakeMCP(replies=[{"stdout": "nothing useful"}])
    result2 = prov.stop_colab(mcp_client=fake2, runtime_id="runtimes/rt-2")
    assert result2 == {"stopped": False, "runtime_id": "rt-2", "session": ""}
    assert fake2.calls[0][1]["runtime"] == "rt-2"

    # No saved runtime/session is a clear error.
    with pytest.raises(ColabError, match="no Colab runtime or session is saved"):
        prov.stop_colab(mcp_client=FakeMCP())

    # Execution errors and bridge errors surface as ColabError.
    with pytest.raises(ColabError, match="Colab code execution failed"):
        prov.stop_colab(
            mcp_client=FakeMCP(replies=[{"stdout": "partial", "executionError": {"message": "boom"}}]),
            runtime_id="rt-3",
        )
    with pytest.raises(ColabError, match="bridge offline"):
        prov.stop_colab(
            mcp_client=FakeMCP(replies=[ColabMCPError("bridge offline")]),
            runtime_id="rt-3",
        )


def test_browser_cell_tools_match_renamed_tools():
    from freefall.colab.mcp_client import browser_cell_tools

    tools = [
        {"name": "open_colab_browser_connection"},
        {"name": "insert_code_cell_add"},
        {"name": "add_markdown_cell"},
        {"name": "run_all_cells"},
        {"name": "run_cell"},
        {"name": "get_cell_output"},
        {"name": "remove_or_delete_cell"},
    ]
    found = browser_cell_tools(tools)
    assert found["add"] == "insert_code_cell_add"
    assert found["run"] == "run_cell" and found["poll"] == "get_cell_output"
    assert found["delete"] == "remove_or_delete_cell" and found["available"] is True
    exact = browser_cell_tools([{"name": "add_code_cell"}, {"name": "run_code_cell"}])
    assert exact["add"] == "add_code_cell" and exact["run"] == "run_code_cell" and exact["poll"] is None


def test_nonblocking_bridge_output_is_polled_by_cell_id(monkeypatch):
    import asyncio

    tools = [
        {"name": "add_code_cell", "inputSchema": {"properties": {"code": {}, "language": {}}}},
        {"name": "run_code_cell", "inputSchema": {"properties": {"cellId": {}}}},
        {"name": "get_cell_output", "inputSchema": {"properties": {"cellId": {}}}},
        {"name": "delete_cell", "inputSchema": {"properties": {"cellId": {}}}},
    ]
    calls = []
    outputs = iter(
        [{"status": "running"}, {"status": "running", "text": "FREEFALL_COLAB_PENDING"}, {"status": "completed"}]
    )

    class Client:
        async def call_tool(self, name, args):
            calls.append((name, args))
            if name == "add_code_cell":
                return {"cellId": "c1"}
            if name == "run_code_cell":
                return {"status": "running"}
            if name == "get_cell_output":
                return next(outputs)
            return {}

    real_sleep = asyncio.sleep
    monkeypatch.setattr(prov.asyncio, "sleep", lambda s: real_sleep(0))
    cell_tools = prov.browser_cell_tools(tools)
    result = asyncio.run(prov._exec_browser_code(Client(), tools, "print(1)", cell_tools))
    assert "FREEFALL_COLAB_PENDING" in result["text"]
    polls = [a for n, a in calls if n == "get_cell_output"]
    assert polls and all(a == {"cellId": "c1"} for a in polls)
    assert calls[-1] == ("delete_cell", {"cellId": "c1"})
