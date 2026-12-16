"""Offline tests for the `freefall colab` CLI handlers."""

from __future__ import annotations

import json
from types import SimpleNamespace

from freefall.colab import cli as colab_cli
from freefall.colab import mcp_client as colab_mcp
from freefall.colab import provision as colab_provision
from freefall.colab.profile import DEFAULT_MODEL, ColabError, ColabProfile

KEY = "super-secret-colab-key-123456"


def test_print_status_unconfigured_and_default_detail(capsys):
    colab_cli._print_status({"configured": False, "detail": ""})
    assert "No Colab endpoint is saved." in capsys.readouterr().out

    colab_cli._print_status({"configured": False, "detail": "custom detail"})
    assert "custom detail" in capsys.readouterr().out

    colab_cli._print_status(
        {
            "configured": True,
            "base_url": "https://demo.trycloudflare.com/v1",
            "model": "qwen3.5-35b-a3b",
            "reachable": True,
            "detail": "10 models",
            "models": [f"m{i}" for i in range(10)],
        }
    )
    out = capsys.readouterr().out
    assert "Colab endpoint: https://demo.trycloudflare.com/v1 (model qwen3.5-35b-a3b)" in out
    assert "Status: reachable - 10 models" in out
    assert "Models: m0, m1, m2, m3, m4, m5, m6, m7" in out and "m8" not in out

    colab_cli._print_status(
        {
            "configured": True,
            "base_url": "https://demo.trycloudflare.com/v1",
            "model": "qwen3.5-35b-a3b",
            "reachable": False,
            "detail": "connection refused",
            "models": [],
        }
    )
    out = capsys.readouterr().out
    assert "Status: NOT reachable - connection refused" in out and "Models:" not in out


def test_cmd_status_plain_and_json(monkeypatch, capsys):
    and_status = {
        "configured": True,
        "reachable": True,
        "base_url": "https://demo.trycloudflare.com/v1",
        "model": "qwen3.5-35b-a3b",
        "detail": "ok",
        "models": ["a", "b"],
    }
    seen = []
    monkeypatch.setattr(colab_provision, "colab_status", lambda profile: seen.append(profile) or and_status)
    args = SimpleNamespace(profile="p.json", json=False)
    assert colab_cli._cmd_status(args) == 0
    out = capsys.readouterr().out
    assert "Models: a, b" in out and seen == ["p.json"]

    args.json = True
    assert colab_cli._cmd_status(args) == 0
    assert json.loads(capsys.readouterr().out) == and_status

    monkeypatch.setattr(colab_provision, "colab_status", lambda profile: {"configured": False, "reachable": False})
    args.json = False
    assert colab_cli._cmd_status(args) == 1
    assert "No Colab endpoint is saved." in capsys.readouterr().out

    monkeypatch.setattr(
        colab_provision,
        "colab_status",
        lambda profile: {"configured": True, "reachable": False, "base_url": "x", "model": "m", "detail": "down"},
    )
    assert colab_cli._cmd_status(args) == 1
    assert "Status: NOT reachable - down" in capsys.readouterr().out


def test_cmd_connect_saves_without_printing_key(monkeypatch, capsys, tmp_path):
    calls = []
    profile_file = tmp_path / "colab.json"

    def fake_connect(url, **kwargs):
        calls.append((url, kwargs))
        return ColabProfile(
            base_url="https://demo.trycloudflare.com/v1",
            api_key=KEY,
            model="qwen-test",
            gpu="NVIDIA A100",
        )

    monkeypatch.setattr(colab_provision, "connect_colab", fake_connect)
    args = SimpleNamespace(
        url="https://demo.trycloudflare.com/v1",
        api_key="",
        model="",
        no_probe=True,
        profile=str(profile_file),
    )
    assert colab_cli._cmd_connect(args) == 0
    out = capsys.readouterr().out
    assert calls == [
        (
            "https://demo.trycloudflare.com/v1",
            {
                "api_key": "",
                "model": DEFAULT_MODEL,
                "profile_path": str(profile_file),
                "probe": False,
            },
        )
    ]
    assert "Saved the Colab endpoint for qwen-test" in out
    assert f"Profile: {profile_file}" in out and KEY not in out
    assert "--provider colab:qwen-test" in out

    monkeypatch.setattr(colab_provision, "connect_colab", lambda *a, **k: (_ for _ in ()).throw(ColabError("bad url")))
    assert colab_cli._cmd_connect(args) == 1
    assert "error: bad url" in capsys.readouterr().out


def test_cmd_notebook_success_and_error(monkeypatch, capsys, tmp_path):
    seen = []
    monkeypatch.setattr(colab_cli, "write_notebook", lambda target: seen.append(target) or target)
    target = tmp_path / "custom.ipynb"
    assert colab_cli._cmd_notebook(SimpleNamespace(out=str(target))) == 0
    out = capsys.readouterr().out
    assert seen == [target] and f"Wrote {target}" in out and "A100" in out and "T4" in out

    monkeypatch.setattr(colab_cli, "write_notebook", lambda path: (_ for _ in ()).throw(OSError("disk full")))
    assert colab_cli._cmd_notebook(SimpleNamespace(out=str(target))) == 1
    assert "could not write the notebook (OSError)" in capsys.readouterr().out

    seen.clear()
    monkeypatch.setattr(colab_cli, "write_notebook", lambda p: seen.append(p) or p)
    assert colab_cli._cmd_notebook(SimpleNamespace(out="")) == 0
    assert seen[0].name == colab_cli.NOTEBOOK_NAME


def test_cmd_start_hosted_bridge_and_errors(monkeypatch, capsys, tmp_path):
    profile_file = tmp_path / "colab.json"
    provision_calls = []

    def fake_provision(**kwargs):
        provision_calls.append(kwargs)
        return ColabProfile(
            base_url="https://demo.trycloudflare.com/v1",
            api_key=KEY,
            model="qwen3.5-35b-a3b",
            gpu="NVIDIA A100-SXM4-40GB",
        )

    monkeypatch.setattr(
        colab_mcp,
        "resolve_transport",
        lambda env, transport: "http" if transport == "auto" else transport,
    )
    monkeypatch.setattr(colab_provision, "provision_colab", fake_provision)
    args = SimpleNamespace(
        transport="auto",
        runtime_id="runtimes/rt-1",
        session="",
        timeout=12.5,
        profile=str(profile_file),
    )
    assert colab_cli._cmd_start(args) == 0
    out = capsys.readouterr().out
    assert "hosted Colab MCP endpoint" in out
    assert "local Colab MCP bridge" not in out
    assert provision_calls == [
        {
            "runtime_id": "runtimes/rt-1",
            "session": None,
            "profile_path": str(profile_file),
            "timeout_s": 12.5,
            "transport": None,
        }
    ]
    assert "Qwen is ready in Colab: https://demo.trycloudflare.com/v1" in out
    assert "Provider: colab:qwen3.5-35b-a3b" in out and KEY not in out
    assert '--text "open Safari"' in out

    # Explicit stdio transport picks the local bridge path.
    args_stdio = SimpleNamespace(transport="stdio", runtime_id="", session="sess-1", timeout=3.0, profile=None)
    assert colab_cli._cmd_start(args_stdio) == 0
    out = capsys.readouterr().out
    assert "local Colab MCP bridge" in out
    assert provision_calls[-1] == {
        "runtime_id": None,
        "session": "sess-1",
        "profile_path": None,
        "timeout_s": 3.0,
        "transport": "stdio",
    }

    # Provisioning failure and Ctrl-C are reported cleanly.
    monkeypatch.setattr(
        colab_provision, "provision_colab", lambda **kwargs: (_ for _ in ()).throw(ColabError("no runtime"))
    )
    assert colab_cli._cmd_start(args_stdio) == 1
    assert "error: no runtime" in capsys.readouterr().out

    monkeypatch.setattr(colab_provision, "provision_colab", lambda **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert colab_cli._cmd_start(args_stdio) == 130
    assert "Stopped." in capsys.readouterr().out

    monkeypatch.setattr(
        colab_mcp, "resolve_transport", lambda env, transport: (_ for _ in ()).throw(ColabError("bad transport"))
    )
    assert colab_cli._cmd_start(args_stdio) == 1
    assert "error: bad transport" in capsys.readouterr().out


def test_cmd_stop_results_forget_and_error(monkeypatch, capsys, tmp_path):
    calls = []
    monkeypatch.setattr(
        colab_provision,
        "stop_colab",
        lambda **kwargs: calls.append(kwargs) or {"stopped": True},
    )
    profile_file = tmp_path / "colab.json"
    args = SimpleNamespace(runtime_id="rt-1", session="", profile=str(profile_file), forget=True)
    monkeypatch.setattr(colab_cli, "clear_profile", lambda path: True)
    assert colab_cli._cmd_stop(args) == 0
    out = capsys.readouterr().out
    assert calls == [{"runtime_id": "rt-1", "session": None, "profile_path": str(profile_file)}]
    assert "Stopped vLLM and the tunnel" in out and "Removed the saved Colab profile." in out

    args.runtime_id = ""
    monkeypatch.setattr(colab_cli, "clear_profile", lambda path: False)
    monkeypatch.setattr(colab_provision, "stop_colab", lambda **kwargs: {"stopped": False})
    assert colab_cli._cmd_stop(args) == 0
    out = capsys.readouterr().out
    assert "did not confirm a stop" in out and "No saved Colab profile to remove." in out

    args.forget = False
    monkeypatch.setattr(
        colab_provision, "stop_colab", lambda **kwargs: (_ for _ in ()).throw(ColabError("bridge offline"))
    )
    assert colab_cli._cmd_stop(args) == 1
    assert "error: bridge offline" in capsys.readouterr().out


def test_cmd_doctor_profile_json_and_missing(monkeypatch, capsys, tmp_path):
    profile_file = tmp_path / "colab.json"
    profile = ColabProfile(
        base_url="https://demo.trycloudflare.com/v1",
        api_key=KEY,
        model="qwen3.5-35b-a3b",
        gpu="NVIDIA A100",
        runtime_id="runtimes/rt-1",
    )
    status = {
        "configured": True,
        "reachable": False,
        "base_url": profile.base_url,
        "model": profile.model,
        "detail": "timed out",
        "models": [],
    }
    monkeypatch.setattr(colab_cli, "load_profile", lambda path: profile)
    monkeypatch.setattr(colab_provision, "colab_status", lambda path: status)
    args = SimpleNamespace(profile=str(profile_file), json=False)
    assert colab_cli._cmd_doctor(args) == 0
    out = capsys.readouterr().out
    assert f"Colab profile: {profile_file} (found)" in out
    assert f"endpoint: {profile.base_url}" in out
    assert "model: qwen3.5-35b-a3b; API key: set; backend: vllm" in out
    assert "runtime: runtimes/rt-1; GPU: NVIDIA A100" in out
    assert "Status: NOT reachable - timed out" in out and KEY not in out

    args.json = True
    assert colab_cli._cmd_doctor(args) == 0
    assert json.loads(capsys.readouterr().out) == status

    # Missing profile still exits 0 and shows the unconfigured status.
    monkeypatch.setattr(colab_cli, "load_profile", lambda path: None)
    monkeypatch.setattr(
        colab_provision,
        "colab_status",
        lambda path: {"configured": False, "reachable": False, "detail": "No Colab endpoint is saved."},
    )
    args.json = False
    assert colab_cli._cmd_doctor(args) == 0
    out = capsys.readouterr().out
    assert "(not found)" in out and "No Colab endpoint is saved." in out


def test_dispatch_colab_with_and_without_subcommand(capsys):
    assert colab_cli._dispatch_colab(SimpleNamespace(colab_command=None)) == 2
    out = capsys.readouterr().out
    assert "usage: freefall colab {status,connect,notebook,start,stop,bench,doctor}" in out

    assert colab_cli._dispatch_colab(SimpleNamespace(colab_command="status", func=lambda args: 7)) == 7
    assert colab_cli._dispatch_colab(SimpleNamespace(colab_command="status", func=lambda args: None)) == 0
