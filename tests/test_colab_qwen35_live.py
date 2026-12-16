"""Opt-in: a real Qwen3.5 model drives Freefall's planning loop, and its click lands.

Skipped unless all three are set:

    FREEFALL_TEST_LLAMA_SERVER=/path/to/llama-server
    FREEFALL_TEST_QWEN35_GGUF=/path/to/Qwen3.5-*.gguf    # any Qwen3.5; 4B runs on a laptop CPU
    FREEFALL_TEST_QWEN35_MMPROJ=/path/to/its-mmproj.gguf

(Docker Hub's ai/qwen3.5:4b-q4_K_M holds both files, as OCI layers.)

The real Brain (planner prompt, command parser, safety gate, dry-run
executor) plans against llama-server started with the Colab bootstrap's own
command line. Qwen3.5 points on a 0-1000 grid; this test caught Freefall
reading those numbers as pixels, which sent clicks off the screen.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import secrets
import signal
import socket
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from freefall.colab import qwen35_bootstrap as boot
from freefall.providers import colab as colab_provider
from freefall.types import DisplayGeometry, Frame

BINARY = os.environ.get("FREEFALL_TEST_LLAMA_SERVER", "")
MODEL = os.environ.get("FREEFALL_TEST_QWEN35_GGUF", "")
MMPROJ = os.environ.get("FREEFALL_TEST_QWEN35_MMPROJ", "")
FONTS = Path("/usr/share/fonts/truetype/dejavu")

pytestmark = pytest.mark.skipif(
    not all(p and Path(p).is_file() for p in (BINARY, MODEL, MMPROJ)),
    reason="set FREEFALL_TEST_LLAMA_SERVER, FREEFALL_TEST_QWEN35_GGUF and FREEFALL_TEST_QWEN35_MMPROJ",
)

KEY = secrets.token_hex(12)
NAME = "qwen3.5-35b-a3b"
APPS = [("Finder", (60, 140, 230)), ("Safari", (30, 160, 240)), ("Notes", (250, 210, 60)), ("Mail", (70, 130, 250))]


def font(bold: bool, size: int):
    path = FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size)


def desktop() -> tuple[bytes, dict[str, tuple[int, int, int, int]]]:
    """A 1280x800 desktop: menu bar and a Dock with labelled app icons."""
    img = Image.new("RGB", (1280, 800), (58, 90, 140))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1280, 24), fill=(236, 236, 236))
    draw.text((12, 4), "  Finder   File   Edit   View   Go   Window   Help", font=font(False, 14), fill=(0, 0, 0))
    draw.rounded_rectangle((330, 700, 830, 790), 18, fill=(225, 225, 230))
    boxes = {}
    for i, (name, color) in enumerate(APPS):
        x = 360 + i * 118
        draw.rounded_rectangle((x, 708, x + 60, 768), 14, fill=color)
        draw.text((x + 18, 722), name[0], font=font(True, 28), fill=(255, 255, 255))
        draw.text((x + 2, 771), name, font=font(False, 13), fill=(20, 20, 20))
        boxes[name] = (x, 708, x + 60, 785)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue(), boxes


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qwen35")
    mp = pytest.MonkeyPatch()
    for attr, name in (("KEY_FILE", "key.txt"), ("LLAMA_LOG", "server.log"), ("SERVER_PID", "server.pid")):
        mp.setattr(boot, attr, tmp / name)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = argparse.Namespace(port=port, served_model_name=NAME)
    argv = boot.llama_argv(BINARY, Path(MODEL), Path(MMPROJ), args, 16384, 0, boot.llama_help(BINARY))
    proc = boot.start_llama(argv, KEY)
    try:
        boot.wait_healthy(port, KEY, NAME, proc, 600.0, log_path=boot.LLAMA_LOG, label="llama-server")
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        proc.wait(timeout=30)
        mp.undo()


def test_real_qwen35_click_lands_on_the_target(base):
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.decide.local import LocalDecider
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch

    jpeg, boxes = desktop()
    clock = SessionClock()
    ring = FrameRing()
    frame = Frame(jpeg=jpeg, width=1280, height=800, t=clock.now())
    frame.display = DisplayGeometry(1, 0, 0, 1280, 800, 1.0)
    ring.push(frame)
    backend = DryRunBackend()
    killswitch = KillSwitch()
    decider = LocalDecider()
    brain = Brain(
        provider=colab_provider.ColabProvider(NAME, KEY, base),
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, killswitch),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=killswitch,
        config=BrainConfig(max_turns=1),
        printer=lambda message: None,
    )
    asyncio.run(brain.run("click the Notes icon in the Dock"))
    downs = [e for e in backend.posted if e.kind == "mouse_down"]
    assert downs, f"no click: {backend.posted}"
    x0, y0, x1, y1 = boxes["Notes"]
    assert x0 - 10 <= downs[0].x <= x1 + 10 and y0 - 10 <= downs[0].y <= y1 + 10, (downs[0], boxes["Notes"])
