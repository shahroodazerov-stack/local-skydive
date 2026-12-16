"""Gemini desktop app and Gemini-account route helpers.

Two different things share the name "Gemini" on a Mac:

1. The Gemini desktop app: a consumer app with its own Computer Use feature
   (isolated window, eligible personal Google accounts and plans). Google does
   not document a way to register custom MCP servers inside the Mac app.
2. Gemini Apps connected apps (custom MCP apps): added on the web at
   gemini.google.com (Settings > Connected Apps, or Developer Mode). They run
   on the user's personal Google Account and use Gemini Apps usage, not
   Antigravity quota.

Consumer Google-account sign-in for Gemini CLI stopped serving on 18 June 2026
(free, Google AI Pro and Ultra accounts moved to Antigravity CLI, which has its
own quota). Freefall therefore does not offer a "Gemini CLI Google login"
provider. The supported route is a remote MCP bridge exposed to the user's
Gemini Apps account as a custom connected app.

This module is stdlib-only and does no network or subprocess work at import.
"""

from __future__ import annotations

import dataclasses
import os
import plistlib
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

PLACEHOLDER_URL = "https://YOUR-BRIDGE-URL/mcp"
BRIDGE_COMMAND = "freefall gemini-bridge --tunnel auto"
TUNNEL_TOOLS = ("cloudflared", "tailscale")
ACCOUNT_ROUTE = "Gemini Apps connected app (custom MCP)"


@dataclass(frozen=True)
class GeminiDesktop:
    """What was found for the Gemini Mac app. Never starts the app."""

    installed: bool
    path: str | None = None
    version: str | None = None
    bundle_id: str | None = None


def _candidate_apps(search_dirs: Iterable[str | os.PathLike[str]] | None, home: Any) -> list[Path]:
    """Where Gemini.app can live, as app bundle paths in search order."""
    if search_dirs is not None:
        bases = [Path(os.fspath(d)).expanduser() for d in search_dirs]
    else:
        # Explicit injection (home) is for tests and unusual setups; without it
        # only macOS is searched. Never touch /Applications on Linux or Windows.
        if home is not None:
            bases = [Path(os.fspath(home)).expanduser() / "Applications"]
        elif sys.platform == "darwin":
            bases = [Path("/Applications"), Path.home() / "Applications"]
        else:
            return []
    apps: list[Path] = []
    for base in bases:
        # Accept either an Applications folder or a direct path to Gemini.app.
        apps.append(base if base.suffix.lower() == ".app" else base / "Gemini.app")
    return apps


def _read_bundle_info(app_path: Path) -> tuple[str | None, str | None]:
    """(version, bundle id) from Contents/Info.plist; (None, None) when unreadable."""
    try:
        raw = (app_path / "Contents" / "Info.plist").read_bytes()
        data = plistlib.loads(raw)
    except Exception:
        return None, None
    if not isinstance(data, dict):
        return None, None
    version = data.get("CFBundleShortVersionString") or data.get("CFBundleVersion")
    bundle_id = data.get("CFBundleIdentifier")
    if not isinstance(version, str) or not version.strip():
        version = None
    else:
        version = version.strip()
    if not isinstance(bundle_id, str) or not bundle_id.strip():
        bundle_id = None
    else:
        bundle_id = bundle_id.strip()
    return version, bundle_id


def find_gemini_app(
    search_dirs: Iterable[str | os.PathLike[str]] | None = None,
    home: Any = None,
    exists: Callable[[str], bool] | None = None,
) -> GeminiDesktop:
    """Find the Gemini Mac app without launching it.

    Default search is /Applications and ~/Applications, on macOS only.
    `search_dirs` (folders or a direct .app path) and `home` override the
    search, which tests use to avoid depending on the machine. A bundle with a
    missing or broken Info.plist still counts as installed, with no version or
    bundle id.
    """
    check = exists if exists is not None else (lambda p: os.path.isdir(p))
    for app_path in _candidate_apps(search_dirs, home):
        try:
            present = bool(check(str(app_path)))
        except Exception:
            present = False
        if not present:
            continue
        version, bundle_id = _read_bundle_info(app_path)
        return GeminiDesktop(installed=True, path=str(app_path), version=version, bundle_id=bundle_id)
    return GeminiDesktop(installed=False)


def find_tunnel_tools(which: Callable[[str], str | None] | None = None) -> dict[str, str | None]:
    """Absolute paths for useful tunnel tools, or None when not installed."""
    lookup = shutil.which if which is None else which
    out: dict[str, str | None] = {}
    for name in TUNNEL_TOOLS:
        try:
            found = lookup(name)
        except Exception:
            found = None
        out[name] = found if isinstance(found, str) and found else None
    return out


def _clean_url(public_url: str | None) -> str:
    return (public_url or "").strip()


def gemini_bridge_status(
    public_url: str = "",
    tools: Mapping[str, str | None] | None = None,
    *,
    desktop: GeminiDesktop | None = None,
) -> dict[str, Any]:
    """Plain facts about the Gemini-account bridge on this Mac. No secrets."""
    found_tools = find_tunnel_tools() if tools is None else {k: tools.get(k) for k in TUNNEL_TOOLS}
    tunnels = {k: (v if isinstance(v, str) and v else None) for k, v in found_tools.items()}
    found_desktop = find_gemini_app() if desktop is None else desktop
    recommended = next((name for name in TUNNEL_TOOLS if tunnels.get(name)), None)
    supplied = _clean_url(public_url)
    url = supplied or PLACEHOLDER_URL
    missing = [name for name in TUNNEL_TOOLS if not tunnels.get(name)]
    return {
        "account": ACCOUNT_ROUTE,
        "uses_antigravity_quota": False,
        "oauth_required": True,
        "desktop": dataclasses.asdict(found_desktop),
        "desktop_custom_mcp_documented": False,
        "tunnels": tunnels,
        "missing_tunnels": missing,
        "recommended_tunnel": recommended,
        "bridge_command": f"freefall gemini-bridge --tunnel {recommended}" if recommended else BRIDGE_COMMAND,
        "public_url": url,
        "public_url_supplied": bool(supplied),
        "public_url_https": url.startswith("https://"),
        "next_step": "freefall gemini-app guide",
    }


def account_route_summary() -> str:
    """One short paragraph: which Gemini account route Freefall uses, and why."""
    return (
        "Google stopped serving consumer Google-account sign-in (free, Google AI Pro and Ultra) for "
        "Gemini CLI on 18 June 2026; those accounts moved to Antigravity CLI, which has its own quota. "
        "Freefall does not use Antigravity for Gemini. Instead, Freefall's MCP bridge is added to your "
        "personal Google Account as a Gemini Apps custom connected app, so Gemini calls Freefall through "
        "that connected app and uses your Gemini Apps usage, NOT Antigravity quota. The Gemini desktop "
        "app's built-in Computer Use is a separate feature that Freefall does not drive or replace."
    )


def setup_guide(public_url: str = PLACEHOLDER_URL, app_name: str = "Freefall") -> str:
    """Plain step-by-step setup text for using Freefall from Gemini Apps."""
    url = _clean_url(public_url) or PLACEHOLDER_URL
    name = (app_name or "Freefall").strip() or "Freefall"
    return f"""Use {name} from your Gemini account (Gemini Apps connected app)

This makes {name} a custom connected app in Gemini. Gemini, signed in with your
personal Google Account, calls {name}'s tools on this Mac. It uses your Gemini
Apps connected-app usage, NOT Antigravity quota, and it does not use Gemini CLI.

1. Start the bridge on this Mac:
     freefall gemini-bridge --tunnel cloudflared
   Or use `--tunnel tailscale`, or `--public-url https://...` if you already have
   an HTTPS tunnel to local port 8766. If `freefall gemini-app status` says a
   tunnel tool is missing, install cloudflared or tailscale first.
   Copy the printed public MCP URL (it ends in /mcp), for example:
     {url}
   Keep the terminal open: the bridge is reachable only while it runs. Also copy
   the pairing PIN it prints; you need it once on the consent page.

2. Add it in Gemini on the web (registration needs a browser, not the phone app):
     Open gemini.google.com on a computer, then Settings > Connected Apps >
     Custom apps (or open Developer Mode at gemini.google.com/devmode and
     choose Create new).
     Paste the HTTPS MCP URL that ends in /mcp.
     When Gemini opens the OAuth consent page, enter the pairing PIN from the
     terminal and approve the connection. {name} asks before sending, deleting,
     paying or entering credentials; normal safety gates still apply.

3. Use it in Gemini chat:
     Type @ and pick {name}, then ask in plain words, for example:
       @{name} observe my screen
       @{name} run a task: open Safari and search for the weather
     Start with a simple read-only request or a dry-run task. Every action still
     goes through {name}'s safety gate and its Dry-run, Background, Drive or Guide
     mode. In the {name} app, press Esc twice to stop a running task. Use
     @{name} stop when you want Gemini to stop it.

4. About the Gemini desktop app for Mac:
     The desktop app's built-in Computer Use is separate from {name}.
     Google does not document custom MCP registration inside the Gemini
     desktop app. Add the connected app through Gemini on the web or Developer
     Mode. If the desktop app lists your Google Account's connected apps, pick
     @{name} there. If it does not, use gemini.google.com or the desktop app's
     own Computer Use. This bridge uses your Gemini Apps connected-app usage,
     NOT Antigravity quota. The Gemini CLI consumer Google login is not used.

5. Requirements and limits:
     Custom connected apps in Gemini Apps need a personal Google Account (not
     work or school), age 18+, United States, English, and History (Keep Activity)
     on. Availability can change; check the current Gemini Apps page for your
     account. Google's servers must reach the HTTPS URL, so use a stable URL for
     regular use (Tailscale Funnel or a named cloudflared tunnel); a quick tunnel
     gets a new URL on each start and must be re-added in Gemini.
     OAuth 2.1 (with PKCE and dynamic client registration) and the pairing PIN
     protect /mcp. The bridge exposes your screen and lets Gemini act on this Mac
     only while it is running. Press Ctrl+C in the terminal to stop it, and
     disconnect the app in Connected Apps or your Google Account connections when
     you no longer need it.

Check installed tools and the app with: freefall gemini-app status
See bridge options with: freefall gemini-bridge --help
"""


# ---------------------------------------------------------------------- CLI hook
def cmd_gemini_app_status(args: Any = None) -> int:
    """`freefall gemini-app status`: local checks only, no network."""
    status = gemini_bridge_status()
    desktop = status["desktop"]
    if desktop["installed"]:
        extra = []
        if desktop.get("version"):
            extra.append(f"version {desktop['version']}")
        if desktop.get("bundle_id"):
            extra.append(desktop["bundle_id"])
        where = f"installed at {desktop['path']}" + (f" ({', '.join(extra)})" if extra else "")
        print(f"Gemini desktop app: {where}")
    else:
        print("Gemini desktop app: not found (/Applications/Gemini.app or ~/Applications/Gemini.app)")
    tools = status["tunnels"]
    tool_line = ", ".join(f"{name}: {'found' if tools.get(name) else 'missing'}" for name in TUNNEL_TOOLS)
    print(f"Tunnel tools: {tool_line}")
    print(f"Account route: {status['account']}")
    print("Uses Antigravity quota: no")
    print("OAuth 2.1 required: yes")
    print(f"Bridge command: {status['bridge_command']}")
    print("Desktop custom MCP: Google does not document custom MCP registration inside the Mac app.")
    print("Add the app in Gemini on the web (or Developer Mode), then use @Freefall where available.")
    print(f"Next: {status['next_step']}")
    return 0


def cmd_gemini_app_guide(args: Any) -> int:
    """`freefall gemini-app guide`: print setup steps for the Gemini account route."""
    url = getattr(args, "url", None) or PLACEHOLDER_URL
    app_name = getattr(args, "app_name", None) or "Freefall"
    print(setup_guide(url, app_name))
    return 0


def add_parser(sub: Any) -> Any:
    """Attach `freefall gemini-app status|guide` to an argparse subparsers action."""
    parser = sub.add_parser(
        "gemini-app",
        help="Gemini desktop app and Gemini-account route: local status and setup guide",
        description=(
            "Check the Gemini Mac app and tunnel tools, or print how to use Freefall from your "
            "Gemini account as a custom connected app (Gemini quota, not Antigravity)."
        ),
    )
    actions = parser.add_subparsers(dest="gemini_app_action", required=True)
    status = actions.add_parser("status", help="check the Gemini app, tunnel tools and account route (no network)")
    status.set_defaults(func=cmd_gemini_app_status)
    guide = actions.add_parser("guide", help="print step-by-step setup for the Gemini connected-app bridge")
    guide.add_argument("--url", default=PLACEHOLDER_URL, help="public HTTPS bridge URL to show (ending in /mcp)")
    guide.add_argument("--app-name", default="Freefall", help="name shown in Gemini (default: Freefall)")
    guide.set_defaults(func=cmd_gemini_app_guide)
    return parser
