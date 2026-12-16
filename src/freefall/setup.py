"""`freefall setup`: one command for the Colab Qwen + Gemini desktop setup.

It writes a few top-level keys to ~/.config/freefall/config.toml (the file
the Freefall app's brain and the CLI both read), keeping every other line,
then checks each piece and prints exactly what is still missing:

* planner: Qwen3.5-35B-A3B in your Google Colab runtime (``colab:``);
* safety decider: ``local`` (no OpenAI key needed);
* Gemini Link: the brain reads the Gemini desktop app and starts tasks.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

from .config import CONFIG_PATHS

COLAB_PROVIDER = "colab:qwen3.5-35b-a3b"
STRATA_PROVIDER = "strata:"
# Screenshots for a Qwen planner on your own GPU or Colab. Measured with the
# real Qwen3.5-35B-A3B (scripts/dev/size_study.py): 8/11 clicks hit at 1024 px
# vs 9/11 at 1280 px, 28% less time per step; with the 4B, 896 px lost accuracy.
QWEN_MAX_EDGE = 1024

_KEY_LINE = re.compile(r"^\s*([A-Za-z0-9_\-]+)\s*=")
_TABLE_LINE = re.compile(r"^\s*\[")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value), ensure_ascii=False)


def set_top_level(text: str, values: dict[str, Any]) -> str:
    """Set top-level TOML keys in `text`, keeping comments, order and tables.

    Existing keys before the first [table] are replaced in place; new keys go
    just before the first table (or at the end). Only simple one-line values
    are written, which is all `setup` needs.
    """
    lines = text.splitlines()
    first_table = next((i for i, line in enumerate(lines) if _TABLE_LINE.match(line)), len(lines))
    remaining = dict(values)
    for i in range(first_table):
        m = _KEY_LINE.match(lines[i])
        if m and m.group(1) in remaining:
            key = m.group(1)
            lines[i] = f"{key} = {_toml_value(remaining.pop(key))}"
    if remaining:
        new = [f"{k} = {_toml_value(v)}" for k, v in remaining.items()]
        if first_table < len(lines) and new:
            new.append("")
        lines[first_table:first_table] = new
    out = "\n".join(lines)
    return out + "\n" if out else out


def config_path() -> Path:
    return CONFIG_PATHS[0]


def write_settings(values: dict[str, Any], path: Path | None = None) -> Path:
    import tomllib

    target = path or config_path()
    old = target.read_text(encoding="utf-8") if target.exists() else ""
    new = set_top_level(old, values)
    tomllib.loads(new)  # never leave a file the brain cannot read
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new, encoding="utf-8")
    return target


def _check(label: str, ok: bool, detail: str, out: Callable[[str], None]) -> bool:
    out(f"  [{'ok' if ok else '!!'}] {label}: {detail}")
    return ok


def check_colab(out: Callable[[str], None]) -> bool:
    try:
        from .colab import colab_status, load_profile
    except Exception as exc:  # pragma: no cover - import errors are environment bugs
        return _check("Colab Qwen", False, f"Colab support failed to load ({exc})", out)
    profile = load_profile()
    if profile is None:
        return _check(
            "Colab Qwen",
            False,
            "no endpoint saved yet. Run `freefall colab start` (Colab MCP) or open the notebook "
            "(`freefall colab notebook`) and run `freefall colab connect --url ... --api-key ...`",
            out,
        )
    try:
        status = colab_status(profile=profile)
    except Exception as exc:
        return _check("Colab Qwen", False, f"{profile.base_url} did not answer ({type(exc).__name__}: {exc})", out)
    ok = bool(status.get("reachable"))
    gpu = f" on {profile.gpu}" if profile.gpu else ""
    detail = f"{profile.model} ({profile.backend}) at {profile.base_url}{gpu}"
    if not ok:
        detail += f": not answering ({status.get('detail') or 'unreachable'}). Is the Colab runtime still running?"
    return _check("Colab Qwen", ok, detail, out)


def check_strata(args: Any, out: Callable[[str], None]) -> bool:
    from .config import load_config
    from .strata_cmd import check

    try:
        cfg = load_config(Path(args.config).expanduser() if args.config else None)
    except Exception as exc:
        return _check("Strata", False, f"could not read the config back: {exc}", out)
    return bool(check(cfg, out))


def check_gemini(out: Callable[[str], None]) -> bool:
    if sys.platform != "darwin":
        return _check("Gemini Link", False, "reads the Gemini desktop app, so it runs on macOS only", out)
    from .gemini_link import MacAXReader, MacOCRReader, find_gemini_process

    proc = find_gemini_process()
    if proc is None:
        return _check(
            "Gemini Link",
            False,
            "the Gemini app is not running. Install it from gemini.google/mac, sign in with your Google "
            "account, and open it (Option+Shift+Space). The brain starts watching as soon as it opens",
            out,
        )
    ax, ocr = MacAXReader().available(), MacOCRReader().available()
    if ax is None:
        return _check("Gemini Link", True, "Gemini app found; its conversation is readable (Accessibility)", out)
    if ocr is None:
        return _check("Gemini Link", True, f"Gemini app found; reading by on-device OCR ({ax})", out)
    return _check("Gemini Link", False, f"Gemini app found but cannot be read: {ax}; OCR: {ocr}", out)


def check_listen(cfg: Any, out: Callable[[str], None]) -> bool:
    from .gemini_link import listen_stt

    spec, why = listen_stt(cfg)
    if why is not None:
        return _check("Listening", False, why, out)
    return _check("Listening", True, f'hears "Freefall, ..." on the microphone with {spec}, on this Mac', out)


def ensure_speech_model(args: Any, out: Callable[[str], None]) -> None:
    """Download the listener's on-device speech model if it is missing.

    Voice mode is the point of Gemini Link: saying "Freefall" to Gemini must
    work after setup, without a second step. Only downloads; never raises.
    """
    from .audio import local_speech
    from .config import Config, load_config
    from .gemini_link import listen_stt

    try:
        path = Path(args.config).expanduser() if args.config else None
        cfg = Config() if path is not None and not path.exists() else load_config(path)
        spec, _why = listen_stt(cfg)
        if spec not in local_speech.MODELS or local_speech.installed(spec):
            return
        if not (local_speech.python_supported() and local_speech.runtime_available()):
            return  # check_listen explains what is missing
        size = sum(n for _, n, _ in local_speech.MODELS[spec].files.values()) / 1e6
        out(f"Downloading the on-device speech model {spec} ({size:.0f} MB) so Freefall can hear you...")
        shown = [-1]

        def progress(p: float) -> None:
            if int(p * 10) > shown[0]:
                shown[0] = int(p * 10)
                out(f"  {int(p * 100)}%")

        local_speech.install(spec, progress)
        out(f"  {spec} ready")
    except Exception as exc:
        out(f"  could not download the speech model: {exc} (retry: freefall speech-model install parakeet:v3)")


def _max_edge_is_default(args: Any) -> bool:
    """True unless the user already chose a screenshot size of their own."""
    from .config import Config, load_config

    try:
        cfg = load_config(Path(args.config).expanduser() if args.config else None)
    except Exception:
        return True
    return cfg.max_edge in (Config().max_edge, QWEN_MAX_EDGE)


def cmd_setup(args: Any) -> int:
    out = print
    values: dict[str, Any] = {}
    if args.planner == "colab":
        values["provider"] = COLAB_PROVIDER
    elif args.planner == "strata":
        values["provider"] = STRATA_PROVIDER
    elif args.planner:
        values["provider"] = args.planner
    if args.planner in ("colab", "strata") and _max_edge_is_default(args):
        values["max_edge"] = QWEN_MAX_EDGE
    if args.decider:
        values["decider"] = args.decider
    if args.gemini_link is not None:
        values["gemini_link"] = bool(args.gemini_link)
    if args.wake:
        values["gemini_link_wake"] = args.wake
    if args.local_voice:
        values["stt"] = "parakeet:v3"
    values["gemini_link_listen"] = bool(args.listen)
    if values and not args.check_only:
        try:
            path = write_settings(values, Path(args.config).expanduser() if args.config else None)
        except Exception as exc:
            out(f"error: could not write the config: {exc}")
            return 1
        out(f"Saved to {path}:")
        for key, value in values.items():
            out(f"  {key} = {_toml_value(value)}")
        out("")
    out("Checks:")
    ok = True
    if args.planner == "colab" or (values.get("provider", "").startswith("colab:")):
        ok = bool(check_colab(out)) and ok
    if values.get("provider", "").startswith("strata:"):
        ok = bool(check_strata(args, out)) and ok
    if values.get("gemini_link", False) or args.check_only:
        ok = bool(check_gemini(out)) and ok
    if values.get("gemini_link_listen", False) and values.get("gemini_link", False):
        from .config import Config, load_config

        if not args.check_only and not getattr(args, "no_download", False):
            ensure_speech_model(args, out)

        path = Path(args.config).expanduser() if args.config else None
        try:
            cfg = Config() if path is not None and not path.exists() else load_config(path)
        except Exception as exc:
            out(f"error: could not read the config back: {exc}")
            return 1
        ok = bool(check_listen(cfg, out)) and ok
    out("")
    out("Next:")
    out("  1. Restart the Freefall app (or run `freefall serve`) so the brain reads the new settings.")
    out("  2. Teach Gemini once: `freefall gemini-link prime`, paste it into a Gemini chat or Saved info.")
    out('  3. Say or type to Gemini: "Freefall, open Safari and search for the weather".')
    out("     Without the app: `freefall gemini-link --provider colab:qwen3.5-35b-a3b` in a terminal.")
    out("  Try a dry run first: freefall run --dry-run --provider colab:qwen3.5-35b-a3b --text 'open Safari'")
    return 0 if ok else 1


def add_parser(sub: Any) -> Any:
    p = sub.add_parser(
        "setup",
        help="one-step setup: Qwen in your Colab as planner + the Gemini desktop app as voice front end",
    )
    p.add_argument(
        "--planner",
        default="colab",
        help="'colab' (Qwen3.5-35B-A3B in your Colab, default), 'strata' (Strata's local Qwen server), "
        "any provider spec, or '' to keep the current one",
    )
    p.add_argument("--decider", default="local", help="safety decider (default local: no API key needed)")
    link = p.add_mutually_exclusive_group()
    link.add_argument("--gemini-link", dest="gemini_link", action="store_true", default=True)
    link.add_argument("--no-gemini-link", dest="gemini_link", action="store_false")
    p.add_argument("--wake", default="", help="comma-separated wake words for Gemini Link")
    p.add_argument("--local-voice", action="store_true", help="also use on-device speech-to-text (parakeet:v3)")
    listen = p.add_mutually_exclusive_group()
    listen.add_argument(
        "--listen",
        dest="listen",
        action="store_true",
        default=True,
        help='hear "Freefall" on the microphone while you talk to Gemini voice mode (default; on-device speech model)',
    )
    listen.add_argument("--no-listen", dest="listen", action="store_false", help="do not use the microphone")
    p.add_argument(
        "--no-download",
        action="store_true",
        help="do not download the on-device speech model the listener needs (about 670 MB)",
    )
    p.add_argument("--config", default="", help="config file to write (default ~/.config/freefall/config.toml)")
    p.add_argument("--check-only", action="store_true", help="only run the checks; change nothing")
    p.set_defaults(func=cmd_setup)
    return p
