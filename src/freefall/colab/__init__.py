"""Google Colab integration: MCP client, secure profile and Qwen provisioning.

Imports stay light (no network, no MCP SDK) so `freefall --help` is fast and
`freefall.colab.profile` can be used by the colab provider at any time.
"""

from __future__ import annotations

from .profile import (
    ColabError,
    ColabProfile,
    DEFAULT_MODEL,
    DEFAULT_PROFILE_PATH,
    clear_profile,
    load_profile,
    profile_path,
    save_profile,
)

__all__ = [
    "ColabError",
    "ColabProfile",
    "ColabMCPClient",
    "ColabMCPError",
    "DEFAULT_MODEL",
    "DEFAULT_PROFILE_PATH",
    "add_parser",
    "clear_profile",
    "colab_status",
    "connect_colab",
    "load_profile",
    "profile_path",
    "provision_colab",
    "save_profile",
    "stop_colab",
]


def __getattr__(name: str):
    """Lazy re-exports for the heavier MCP/provisioning helpers."""
    if name in ("ColabMCPClient", "ColabMCPError"):
        from . import mcp_client

        return getattr(mcp_client, name)
    if name in ("colab_status", "connect_colab", "provision_colab", "stop_colab"):
        from . import provision

        return getattr(provision, name)
    if name == "add_parser":
        from .cli import add_parser

        return add_parser
    raise AttributeError(name)
