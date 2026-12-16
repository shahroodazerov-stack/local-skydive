"""`freefall strata`: check a Strata server for planning (see providers/strata.py).

strata launch --family qwen36 --vision on     # Strata's own command, on this Mac or a GPU box
freefall strata check                         # reachable? which model? reads pictures? how fast?
freefall setup --planner strata               # plan with it from now on
"""

from __future__ import annotations

import asyncio
import io
import os
import time
from typing import Any, Callable

import httpx

from .config import Config, load_config

START_HINT = "Start Strata with: strata launch --family qwen36 --vision on   (github.com/Niko1221/Strata)"
KEY_HINT = "It wants an API key: export STRATA_API_KEY=$(strata launch --show-key)"


def _key(cfg: Config) -> str:
    try:
        return cfg.api_key("strata") or ""
    except Exception:
        return os.environ.get("FREEFALL_STRATA_API_KEY") or os.environ.get("STRATA_API_KEY") or ""


def strata_status(cfg: Config, *, timeout: float = 5.0) -> dict[str, Any]:
    """{"reachable", "base_url", "model", "detail"} without raising."""
    from .providers.strata import DEFAULT_STRATA_URL

    try:
        base = (cfg.base_url("strata") or DEFAULT_STRATA_URL).rstrip("/")
    except ValueError as exc:
        return {"reachable": False, "base_url": "", "model": "", "detail": str(exc)}
    out: dict[str, Any] = {"reachable": False, "base_url": base, "model": "", "detail": ""}
    key = _key(cfg)
    headers = {"authorization": f"Bearer {key}"} if key else {}
    try:
        r = httpx.get(f"{base}/models", headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        out["detail"] = f"nothing answers at {base} ({type(exc).__name__}). {START_HINT}"
        return out
    if r.status_code in (401, 403):
        out["detail"] = f"{base} refused the key (HTTP {r.status_code}). {KEY_HINT}"
        return out
    if r.status_code != 200:
        out["detail"] = f"{base}/models answered HTTP {r.status_code}"
        return out
    try:
        data = r.json().get("data") or []
    except ValueError:
        data = []
    out["model"] = str(data[0].get("id", "")) if data and isinstance(data[0], dict) else ""
    out["reachable"] = True
    out["detail"] = f"{out['model'] or 'a model'} at {base}"
    return out


def _picture() -> Any:
    from PIL import Image, ImageDraw, ImageFont

    from .types import Frame

    img = Image.new("RGB", (640, 400), (235, 235, 240))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(96)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    draw.rectangle((120, 120, 520, 280), fill=(20, 110, 220))
    draw.text((170, 150), "MAIL", font=font, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Frame(jpeg=buf.getvalue(), width=640, height=400, t=0.0)


async def probe(cfg: Config, spec: str = "strata:") -> dict[str, Any]:
    """One small request with a picture, as the planner sends it: does it read it, and how fast."""
    from .providers import get_provider
    from .types import Message

    provider = get_provider(spec, cfg)
    msgs = [
        Message("system", "You look at screenshots."),
        Message("user", "What word is written on the blue box? Answer with the word only."),
    ]
    t0 = time.perf_counter()
    text = "".join([t async for t in provider.stream(msgs, images=[_picture()], max_tokens=12)])
    timing = getattr(provider, "timing", None)
    return {
        "answer": text.strip(),
        "reads_pictures": "MAIL" in text.upper(),
        "seconds": time.perf_counter() - t0,
        "first_token_s": None
        if timing is None or timing.first_token_at is None
        else timing.first_token_at - timing.request_start,
        "space": getattr(provider, "coordinate_space", "pixels"),
    }


def check(cfg: Config, out: Callable[[str], None] = print, *, request: bool = True) -> bool:
    status = strata_status(cfg)
    if not status["reachable"]:
        out(f"  [!!] Strata: {status['detail']}")
        return False
    out(f"  [ok] Strata: {status['detail']}")
    if not request:
        return True
    try:
        result = asyncio.run(probe(cfg))
    except Exception as exc:
        out(f"  [!!] Strata request failed: {exc}")
        if "image" in str(exc).lower() or "vision" in str(exc).lower():
            out("       Freefall sends screenshots: restart Strata with --vision on")
        return False
    if not result["reads_pictures"]:
        out(
            f"  [!!] Strata answered {result['answer']!r} about a test picture that says MAIL. "
            "Is vision on (strata launch --vision on), and is the model one that reads pictures?"
        )
        return False
    first = result["first_token_s"]
    took = f"first token after {first:.1f} s" if first is not None else f"{result['seconds']:.1f} s"
    out(f"  [ok] reads screenshots ({took}); clicks are read on the {result['space']} grid")
    return True


def cmd_strata(args: Any) -> int:
    cfg = load_config(getattr(args, "config", None) or None)
    if getattr(args, "url", ""):
        os.environ["FREEFALL_STRATA_BASE_URL"] = args.url
    if getattr(args, "action", "check") == "bench":
        from . import clickbench
        from .providers import get_provider

        print("Strata click benchmark (dry run on a drawn test screen; nothing is clicked):")
        if not check(cfg, request=False):
            return 1
        clickbench.run(
            lambda: get_provider("strata:", cfg),
            clickbench.edges_of(args),
            clickbench.only_of(args),
            verbose=args.verbose,
            elements=args.elements,
        )
        print(clickbench.VERDICT)
        return 0
    print("Strata:")
    ok = check(cfg, request=not getattr(args, "no_request", False))
    if ok:
        print("\nPlan with it: freefall setup --planner strata   (or --provider strata: for one run)")
    return 0 if ok else 1


def add_parser(sub: Any) -> Any:
    from . import clickbench

    p = sub.add_parser("strata", help="check or benchmark a Strata server (local Qwen MoE engine) for planning")
    p.add_argument(
        "action",
        nargs="?",
        choices=("check", "bench"),
        default="check",
        help="check (default): server, model, reads a picture; bench: click accuracy and seconds per step",
    )
    clickbench.add_arguments(p)
    p.add_argument("--url", default="", help="Strata's address (default http://127.0.0.1:8080/v1)")
    p.add_argument("--no-request", action="store_true", help="only check that it answers; send no test picture")
    p.add_argument("--config", default="", help="TOML config path")
    p.set_defaults(func=cmd_strata)
    return p
