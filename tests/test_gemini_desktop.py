"""Offline tests for the Gemini desktop app and Gemini-account helpers."""

from __future__ import annotations

import argparse
import plistlib
import sys
from pathlib import Path

import pytest

from freefall import gemini_desktop
from freefall.gemini_desktop import (
    GeminiDesktop,
    account_route_summary,
    add_parser,
    find_gemini_app,
    find_tunnel_tools,
    gemini_bridge_status,
    setup_guide,
)


def make_app(folder: Path, plist: dict | None) -> Path:
    app = folder / "Gemini.app"
    contents = app / "Contents"
    contents.mkdir(parents=True)
    if plist is not None:
        (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
    return app


def test_missing_app_is_not_installed(tmp_path):
    found = find_gemini_app(search_dirs=[tmp_path / "Applications"])
    assert found == GeminiDesktop(installed=False, path=None, version=None, bundle_id=None)


def test_default_search_on_non_mac_is_safe(monkeypatch):
    # No explicit search dirs: non-macOS returns missing without touching /Applications.
    monkeypatch.setattr(gemini_desktop.sys, "platform", "linux")
    assert find_gemini_app().installed is False


def test_finds_app_and_reads_plist(tmp_path):
    applications = tmp_path / "Applications"
    app = make_app(
        applications,
        {
            "CFBundleShortVersionString": "1.2.3",
            "CFBundleVersion": "123",
            "CFBundleIdentifier": "com.google.GeminiMac",
        },
    )
    found = find_gemini_app(search_dirs=[applications])
    assert found.installed is True
    assert found.path == str(app)
    assert found.version == "1.2.3"
    assert found.bundle_id == "com.google.GeminiMac"


def test_home_search_and_direct_app_path(tmp_path):
    home = tmp_path / "home"
    app = make_app(home / "Applications", {"CFBundleVersion": "45", "CFBundleIdentifier": "com.example.gemini"})
    found = find_gemini_app(home=home)
    assert found.installed and found.path == str(app) and found.version == "45"
    direct = find_gemini_app(search_dirs=[app])
    assert direct.installed and direct.path == str(app) and direct.bundle_id == "com.example.gemini"


def test_first_existing_candidate_wins(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    make_app(first, {"CFBundleShortVersionString": "1.0"})
    make_app(second, {"CFBundleShortVersionString": "2.0"})
    assert find_gemini_app(search_dirs=[first, second]).version == "1.0"
    # A non-directory path is not an installed app.
    (tmp_path / "c" / "Gemini.app").parent.mkdir(parents=True)
    (tmp_path / "c" / "Gemini.app").write_text("not an app")
    assert find_gemini_app(search_dirs=[tmp_path / "c", second]).version == "2.0"


@pytest.mark.parametrize("plist", [None, "not a plist"])
def test_broken_or_missing_plist_still_installed(tmp_path, plist):
    applications = tmp_path / "Applications"
    app = applications / "Gemini.app"
    (app / "Contents").mkdir(parents=True)
    if plist is not None:
        (app / "Contents" / "Info.plist").write_text(plist, encoding="utf-8")
    found = find_gemini_app(search_dirs=[applications])
    assert found == GeminiDesktop(installed=True, path=str(app), version=None, bundle_id=None)


def test_plist_non_string_fields_are_ignored(tmp_path):
    applications = tmp_path / "Applications"
    make_app(applications, {"CFBundleShortVersionString": 12, "CFBundleIdentifier": ["x"]})
    found = find_gemini_app(search_dirs=[applications])
    assert found.installed and found.version is None and found.bundle_id is None


def test_injected_exists_avoids_filesystem(tmp_path):
    app = tmp_path / "Applications" / "Gemini.app"
    seen = []

    def exists(path: str) -> bool:
        seen.append(path)
        return path == str(app)

    found = find_gemini_app(search_dirs=[tmp_path / "Applications"], exists=exists)
    assert found.installed and found.path == str(app)
    assert seen == [str(app)]


def test_tunnel_tools_detection():
    found = find_tunnel_tools(which=lambda name: "/opt/bin/" + name if name == "cloudflared" else None)
    assert found == {"cloudflared": "/opt/bin/cloudflared", "tailscale": None}
    assert find_tunnel_tools(which=lambda name: "") == {"cloudflared": None, "tailscale": None}

    def broken(_name):
        raise OSError("boom")

    assert find_tunnel_tools(which=broken) == {"cloudflared": None, "tailscale": None}


def test_bridge_status_has_plain_facts_and_no_secrets():
    desktop = GeminiDesktop(installed=True, path="/Applications/Gemini.app", version="1.0", bundle_id="com.x")
    status = gemini_bridge_status(
        "https://bridge.example.test/mcp",
        tools={"cloudflared": None, "tailscale": "/usr/local/bin/tailscale"},
        desktop=desktop,
    )
    assert status["account"] == "Gemini Apps connected app (custom MCP)"
    assert status["uses_antigravity_quota"] is False
    assert status["oauth_required"] is True
    assert status["desktop"]["installed"] is True and status["desktop"]["version"] == "1.0"
    assert status["tunnels"] == {"cloudflared": None, "tailscale": "/usr/local/bin/tailscale"}
    assert status["recommended_tunnel"] == "tailscale"
    assert status["bridge_command"] == "freefall gemini-bridge --tunnel tailscale"
    assert status["public_url"] == "https://bridge.example.test/mcp"
    assert status["public_url_https"] is True and status["public_url_supplied"] is True
    assert status["desktop_custom_mcp_documented"] is False
    assert "token" not in repr(status).lower() and "secret" not in repr(status).lower()


def test_bridge_status_defaults_when_tools_missing():
    desktop = GeminiDesktop(installed=False)
    status = gemini_bridge_status(tools={}, desktop=desktop)
    assert status["public_url"] == "https://YOUR-BRIDGE-URL/mcp"
    assert status["public_url_supplied"] is False
    assert status["recommended_tunnel"] is None
    assert status["bridge_command"] == "freefall gemini-bridge --tunnel auto"
    assert status["missing_tunnels"] == ["cloudflared", "tailscale"]


def test_setup_guide_covers_the_account_route_and_limits():
    url = "https://abc.trycloudflare.com/mcp"
    guide = setup_guide(url)
    assert url in guide
    assert "freefall gemini-bridge --tunnel cloudflared" in guide
    assert "--tunnel tailscale" in guide and "--public-url https://..." in guide
    assert "Connected Apps" in guide and "Developer Mode" in guide and "gemini.google.com/devmode" in guide
    assert "pairing PIN" in guide and "OAuth 2.1" in guide and "PKCE" in guide
    assert "@Freefall observe my screen" in guide and "Esc twice" in guide and "Dry-run" in guide
    assert "personal Google Account" in guide and "18+" in guide and "English" in guide
    assert "History" in guide
    low = guide.lower()
    assert "not antigravity" in low
    assert "does not document" in low and "desktop app" in low
    assert "built-in computer use is separate" in low
    # Never promise that the desktop app lists custom MCP apps.
    assert "if the desktop app lists your google account's connected apps" in low
    assert "gemini cli consumer google login is not used" in low


def test_setup_guide_custom_app_name_and_placeholder():
    guide = setup_guide("", app_name="Mac Helper")
    assert "https://YOUR-BRIDGE-URL/mcp" in guide
    assert "@Mac Helper observe my screen" in guide
    assert "Mac Helper's safety gate" in guide


def test_account_route_summary_is_accurate():
    text = account_route_summary()
    assert "18 June 2026" in text
    assert "Gemini CLI" in text and "Antigravity" in text
    assert "NOT Antigravity quota" in text
    assert "connected app" in text.lower()
    assert "separate feature" in text and "desktop" in text.lower()


def run_cli(monkeypatch, capsys, argv, *, desktop=None, tools=None):
    """Parse through the same `add_parser(sub)` hook the real CLI uses."""
    parser = argparse.ArgumentParser(prog="freefall")
    sub = parser.add_subparsers(dest="command")
    add_parser(sub)
    monkeypatch.setattr(gemini_desktop, "find_gemini_app", lambda *a, **k: desktop or GeminiDesktop(installed=False))
    monkeypatch.setattr(
        gemini_desktop, "find_tunnel_tools", lambda *a, **k: tools or {"cloudflared": None, "tailscale": None}
    )
    args = parser.parse_args(argv)
    code = args.func(args)
    return code, capsys.readouterr().out


def test_cli_guide_prints_setup_steps(monkeypatch, capsys):
    code, out = run_cli(monkeypatch, capsys, ["gemini-app", "guide", "--url", "https://x.example/mcp"])
    assert code == 0
    assert "https://x.example/mcp" in out and "Connected Apps" in out and "NOT Antigravity quota" in out


def test_cli_status_prints_installed_app_and_tool_state(monkeypatch, capsys):
    desktop = GeminiDesktop(
        installed=True, path="/Applications/Gemini.app", version="2.1", bundle_id="com.google.Gemini"
    )
    tools = {"cloudflared": "/opt/homebrew/bin/cloudflared", "tailscale": None}
    code, out = run_cli(monkeypatch, capsys, ["gemini-app", "status"], desktop=desktop, tools=tools)
    assert code == 0
    assert "installed at /Applications/Gemini.app (version 2.1, com.google.Gemini)" in out
    assert "cloudflared: found" in out and "tailscale: missing" in out
    assert "Uses Antigravity quota: no" in out
    assert "freefall gemini-bridge --tunnel cloudflared" in out
    assert "Google does not document custom MCP registration inside the Mac app." in out
    assert "Next: freefall gemini-app guide" in out


def test_cli_status_missing_app(monkeypatch, capsys):
    code, out = run_cli(monkeypatch, capsys, ["gemini-app", "status"])
    assert code == 0
    assert "Gemini desktop app: not found" in out
    assert "cloudflared: missing, tailscale: missing" in out
    assert "freefall gemini-bridge --tunnel auto" in out


def test_cli_requires_a_subcommand(capsys):
    parser = argparse.ArgumentParser(prog="freefall")
    sub = parser.add_subparsers(dest="command")
    add_parser(sub)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["gemini-app"])
    assert exc.value.code == 2


@pytest.mark.skipif(sys.platform == "darwin" and Path("/Applications/Gemini.app").exists(), reason="real app present")
def test_status_is_non_destructive_on_this_machine():
    # Pure helper call: must never raise, whatever is installed on the machine.
    status = gemini_bridge_status()
    assert status["uses_antigravity_quota"] is False
    assert set(status["tunnels"]) == {"cloudflared", "tailscale"}
