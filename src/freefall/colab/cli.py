"""`freefall colab` command handlers and parser hook.

Attached from src/freefall/cli.py with ``from .colab import add_parser``. All
network work happens inside a subcommand, never at import or parser build time.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .notebook import NOTEBOOK_NAME, write_notebook
from .profile import ColabError, DEFAULT_MODEL, clear_profile, load_profile, profile_path


def _print_status(status: dict[str, Any]) -> None:
    if not status.get("configured"):
        print(status.get("detail") or "No Colab endpoint is saved.")
        return
    print(f"Colab endpoint: {status.get('base_url')} (model {status.get('model')})")
    label = "reachable" if status.get("reachable") else "NOT reachable"
    print(f"Status: {label} - {status.get('detail')}")
    models = status.get("models") or []
    if models:
        print("Models: " + ", ".join(str(m) for m in models[:8]))


def _cmd_status(args: argparse.Namespace) -> int:
    from .provision import colab_status

    status = colab_status(getattr(args, "profile", None))
    if getattr(args, "json", False):
        print(json.dumps(status, ensure_ascii=True))
    else:
        _print_status(status)
    return 0 if (status.get("configured") and status.get("reachable")) else 1


def _cmd_connect(args: argparse.Namespace) -> int:
    from .provision import connect_colab

    try:
        prof = connect_colab(
            args.url,
            api_key=args.api_key or "",
            model=args.model or DEFAULT_MODEL,
            profile_path=getattr(args, "profile", None),
            probe=not args.no_probe,
        )
    except ColabError as exc:
        print(f"error: {exc}")
        return 1
    print(f"Saved the Colab endpoint for {prof.model}: {prof.base_url}")
    print(f"Profile: {profile_path(getattr(args, 'profile', None))} (private file; API key never printed)")
    print(f"Use it: freefall run --dry-run --provider colab:{prof.model} --decider local")
    return 0


def _cmd_notebook(args: argparse.Namespace) -> int:
    target = Path(args.out).expanduser() if args.out else Path.cwd() / NOTEBOOK_NAME
    try:
        written = write_notebook(target)
    except OSError as exc:
        print(f"error: could not write the notebook ({type(exc).__name__})")
        return 1
    print(f"Wrote {written}")
    print("Open it in Google Colab, pick a GPU (A100 fastest; T4 and L4 work through llama.cpp), and run all cells.")
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    from .mcp_client import resolve_transport
    from .provision import provision_colab

    transport = None if args.transport == "auto" else args.transport
    try:
        chosen = resolve_transport(None, transport or "auto")
    except ColabError as exc:
        print(f"error: {exc}")
        return 1
    if chosen == "http":
        print("Starting Qwen3.5-35B-A3B through the hosted Colab MCP endpoint (this can take 10-20 minutes)...")
    else:
        print("Starting Qwen3.5-35B-A3B through the local Colab MCP bridge (keep your Colab notebook open)...")
    try:
        prof = provision_colab(
            runtime_id=args.runtime_id or None,
            session=args.session or None,
            profile_path=getattr(args, "profile", None),
            timeout_s=float(args.timeout),
            transport=transport,
        )
    except ColabError as exc:
        print(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        print("Stopped. The Colab runtime may still be starting in the background; check it in Colab.")
        return 130
    print(f"Qwen is ready in Colab: {prof.base_url} (GPU {prof.gpu or 'unknown'})")
    print(f"Profile saved: {profile_path(getattr(args, 'profile', None))} (private file)")
    print(f"Provider: colab:{prof.model}")
    print(f'Try: freefall run --dry-run --provider colab:{prof.model} --decider local --text "open Safari"')
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    from .provision import stop_colab

    try:
        result = stop_colab(
            runtime_id=args.runtime_id or None,
            session=args.session or None,
            profile_path=getattr(args, "profile", None),
        )
    except ColabError as exc:
        print(f"error: {exc}")
        return 1
    if result.get("stopped"):
        print("Stopped vLLM and the tunnel in Colab. The runtime is still allocated: disconnect it in Colab when done.")
    else:
        print("The stop request ran, but the Colab runtime did not confirm a stop. Check the Colab tab.")
    if getattr(args, "forget", False):
        removed = clear_profile(getattr(args, "profile", None))
        print("Removed the saved Colab profile." if removed else "No saved Colab profile to remove.")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    """Run the click benchmark against the saved Colab endpoint."""
    from .. import clickbench
    from ..config import load_config
    from ..providers import get_provider
    from ..providers.colab import ColabProvider

    profile = getattr(args, "profile", None)
    if profile:
        prof = load_profile(profile)
        if prof is None:
            print(f"No Colab profile at {profile_path(profile)}.")
            return 1

        def make() -> Any:
            return ColabProvider(prof.model, prof.api_key, prof.base_url)
    else:
        cfg = load_config()
        if load_profile() is None and not os.environ.get("FREEFALL_COLAB_BASE_URL"):
            print(
                "No Colab endpoint yet: run `freefall colab start` or `freefall colab connect --url ... --api-key ...`."
            )
            return 1

        def make() -> Any:
            return get_provider("colab:", cfg)

    print("Colab click benchmark (dry run on a drawn test screen; nothing is clicked):")
    results = clickbench.run(
        make, clickbench.edges_of(args), clickbench.only_of(args), verbose=args.verbose, elements=args.elements
    )
    print(clickbench.VERDICT)
    return 0 if results and all(r["hits"] for r in results) else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Report the Colab profile and endpoint; always succeeds as a diagnostic."""
    from .provision import colab_status

    profile = getattr(args, "profile", None)
    if getattr(args, "json", False):
        print(json.dumps(colab_status(profile), ensure_ascii=True))
        return 0
    prof = load_profile(profile)
    print(f"Colab profile: {profile_path(profile)} ({'found' if prof else 'not found'})")
    if prof:
        print(f"  endpoint: {prof.base_url}")
        print(f"  model: {prof.model}; API key: {'set' if prof.api_key else 'not set'}; backend: {prof.backend}")
        print(f"  runtime: {prof.runtime_id or 'unknown'}; GPU: {prof.gpu or 'unknown'}")
    _print_status(colab_status(profile))
    return 0


def add_parser(sub: Any) -> Any:
    """Attach the `colab` subcommand group. Returns the parser it created."""
    p = sub.add_parser(
        "colab",
        help="run Qwen3.5-35B-A3B in Google Colab and connect Freefall to it (via Colab MCP or a saved endpoint)",
    )
    p.add_argument("--profile", default=None, help="path to the Colab profile (default ~/.freefall/colab.json)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", default=argparse.SUPPRESS, help="path to the Colab profile")
    cs = p.add_subparsers(dest="colab_command")
    p.set_defaults(func=_dispatch_colab)

    st = cs.add_parser("status", parents=[common], help="check the saved Colab endpoint and model")
    st.add_argument("--json", action="store_true", help="print JSON")
    st.set_defaults(func=_cmd_status)

    cn = cs.add_parser(
        "connect", parents=[common], help="save and check an existing Colab endpoint (base_url + API key)"
    )
    cn.add_argument(
        "--url", required=True, help="public Colab endpoint base URL, e.g. https://xxx.trycloudflare.com/v1"
    )
    cn.add_argument("--api-key", default="", help="API key of the vLLM server (or set FREEFALL_COLAB_API_KEY)")
    cn.add_argument("--model", default=DEFAULT_MODEL, help=f"served model name (default {DEFAULT_MODEL})")
    cn.add_argument("--no-probe", action="store_true", help="save without checking GET /models")
    cn.set_defaults(func=_cmd_connect)

    nb = cs.add_parser("notebook", parents=[common], help="write the self-contained Freefall Qwen3.5 Colab notebook")
    nb.add_argument("--out", default="", help=f"output path (default ./{NOTEBOOK_NAME})")
    nb.set_defaults(func=_cmd_notebook)

    start = cs.add_parser(
        "start", parents=[common], help="start Qwen3.5-35B-A3B through Google Colab MCP and save the endpoint"
    )
    start.add_argument(
        "--transport",
        choices=("auto", "stdio", "http"),
        default="auto",
        help="Colab MCP transport (auto: http with a token, else stdio browser bridge)",
    )
    start.add_argument("--runtime-id", default="", help="reuse this Colab runtime id (hosted MCP)")
    start.add_argument("--session", default="", help="reuse this Colab session name (hosted MCP)")
    start.add_argument(
        "--timeout", type=float, default=1500.0, help="seconds to wait for the model and tunnel to become ready"
    )
    start.set_defaults(func=_cmd_start)

    stop = cs.add_parser("stop", parents=[common], help="stop the Qwen server and tunnel in Colab through Colab MCP")
    stop.add_argument("--runtime-id", default="", help="Colab runtime id (default: from the saved profile)")
    stop.add_argument("--session", default="", help="Colab session name (default: from the saved profile)")
    stop.add_argument("--forget", action="store_true", help="also delete the saved local profile")
    stop.add_argument("--json", action="store_true", help="accepted for symmetry")
    stop.set_defaults(func=_cmd_stop)

    bench = cs.add_parser(
        "bench",
        parents=[common],
        help="click accuracy and seconds per step of your Colab Qwen (dry run on a drawn test screen)",
    )
    from .. import clickbench

    clickbench.add_arguments(bench)
    bench.set_defaults(func=_cmd_bench)

    doc = cs.add_parser("doctor", parents=[common], help="show the Colab profile and whether the endpoint answers")
    doc.add_argument("--json", action="store_true", help="print JSON status")
    doc.set_defaults(func=_cmd_doctor)
    return p


def _dispatch_colab(args: argparse.Namespace) -> int:
    """Default when `freefall colab` is called with no subcommand."""
    command = getattr(args, "colab_command", None)
    if command is None:
        print("usage: freefall colab {status,connect,notebook,start,stop,bench,doctor} ...")
        return 2
    return int(args.func(args) or 0)
