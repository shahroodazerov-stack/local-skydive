"""CLI wiring for the new Colab, Gemini bridge and OAuth MCP commands."""

from __future__ import annotations

import json
import os
import stat

import pytest

from freefall.cli import APP_PROVIDERS, _key_vendor, build_parser, main, selected_key_report
from freefall.config import Config


def test_colab_aliases_need_no_provider_key():
    for spec in ("colab:qwen3.5-35b-a3b", "qwen-colab:qwen3.5-35b-a3b", "google-colab:", "colab-qwen:qwen3.5-35b-a3b"):
        assert _key_vendor(spec) is None
    assert APP_PROVIDERS["colab (qwen)"] == "colab"
    lines = selected_key_report(Config(provider="colab:qwen3.5-35b-a3b"), "Colab (Qwen)", None)
    assert "needs no key" in "\n".join(lines)


def test_parser_has_new_command_groups():
    parser = build_parser()
    help_text = parser.format_help()
    for command in ("colab", "gemini-bridge", "gemini-app"):
        assert command in help_text
    args = parser.parse_args(["colab", "status", "--json"])
    assert args.func.__name__ == "_cmd_status"
    args = parser.parse_args(["gemini-app", "guide", "--url", "https://bridge.example/mcp"])
    assert args.func.__name__ == "cmd_gemini_app_guide"


def test_colab_connect_saves_private_profile_without_printing_key(tmp_path, monkeypatch, capsys):
    profile = tmp_path / "colab.json"
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(profile))
    monkeypatch.setenv("FREEFALL_COLAB_API_KEY", "")
    code = main(
        [
            "colab",
            "connect",
            "--url",
            "https://colab.example.test/v1",
            "--api-key",
            "super-secret-colab-key",
            "--no-probe",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "super-secret-colab-key" not in out
    assert "https://colab.example.test/v1" in out
    saved = json.loads(profile.read_text())
    assert saved["base_url"] == "https://colab.example.test/v1"
    assert saved["api_key"] == "super-secret-colab-key"
    if os.name == "posix":
        assert stat.S_IMODE(profile.stat().st_mode) == 0o600


def test_colab_status_without_profile_says_not_configured(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(tmp_path / "missing.json"))
    code = main(["colab", "status"])
    out = capsys.readouterr().out
    assert code == 1
    assert "No Colab endpoint" in out


def test_colab_doctor_reports_missing_profile_and_succeeds(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(tmp_path / "missing.json"))
    code = main(["colab", "doctor"])
    out = capsys.readouterr().out
    assert code == 0
    assert "not found" in out
    assert "No Colab endpoint is saved" in out


def test_colab_notebook_writes_valid_notebook(tmp_path, capsys):
    target = tmp_path / "freefall.ipynb"
    code = main(["colab", "notebook", "--out", str(target)])
    assert code == 0
    data = json.loads(target.read_text())
    assert data["nbformat"] == 4
    assert data["cells"]
    assert "Wrote" in capsys.readouterr().out


def test_gemini_app_guide_prints_setup_and_no_antigravity(tmp_path, monkeypatch, capsys):
    code = main(["gemini-app", "guide", "--url", "https://bridge.example/mcp"])
    out = capsys.readouterr().out
    assert code == 0
    assert "https://bridge.example/mcp" in out
    assert "Connected Apps" in out
    assert "not Antigravity" in out or "NOT Antigravity" in out


def test_gemini_bridge_command_uses_hook(monkeypatch):
    calls = {}

    def fake_serve(**kwargs):
        calls.update(kwargs)
        return 0

    from freefall import gemini_bridge

    monkeypatch.setattr(gemini_bridge, "serve_gemini_bridge", fake_serve)
    code = main(
        [
            "gemini-bridge",
            "--tunnel",
            "none",
            "--public-url",
            "https://bridge.example",
            "--pin",
            "123456",
            "--port",
            "8767",
        ]
    )
    assert code == 0
    assert calls["tunnel"] == "none"
    assert calls["public_url"] == "https://bridge.example"
    assert calls["pin"] == "123456"
    assert calls["port"] == 8767


def test_mcp_oauth_flags_are_checked_and_forwarded(monkeypatch, capsys):
    from freefall import mcp as mcp_server

    assert main(["mcp", "--oauth"]) == 2
    assert "--oauth needs --http" in capsys.readouterr().err
    assert main(["mcp", "--http", "127.0.0.1:8766", "--oauth"]) == 2
    assert "--pin" in capsys.readouterr().err

    calls = {}
    monkeypatch.setattr(mcp_server, "run", lambda http, **kwargs: calls.update(http=http, **kwargs))
    code = main(
        [
            "mcp",
            "--http",
            "127.0.0.1:8766",
            "--oauth",
            "--public-url",
            "https://bridge.example",
            "--pin",
            "123456",
            "--state-path",
            "/tmp/freefall-oauth-test.json",
        ]
    )
    assert code == 0
    assert calls["http"] == "127.0.0.1:8766"
    assert calls["oauth"] is True
    assert calls["public_url"] == "https://bridge.example"
    assert calls["pin"] == "123456"
    assert calls["state_path"] == "/tmp/freefall-oauth-test.json"


def test_mcp_without_oauth_keeps_static_route(monkeypatch):
    from freefall import mcp as mcp_server

    calls = {}
    monkeypatch.setattr(mcp_server, "run", lambda http, **kwargs: calls.update(http=http, **kwargs))
    assert main(["mcp", "--http", "127.0.0.1:8766"]) == 0
    assert calls == {"http": "127.0.0.1:8766"}


@pytest.mark.parametrize("argv", [["gemini-app", "status"], ["colab", "--help"]])
def test_help_and_status_commands_do_not_crash(argv, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["freefall", *argv])
    try:
        main(argv)
    except SystemExit as exc:  # argparse help
        assert exc.code == 0
    out = capsys.readouterr().out
    assert out
