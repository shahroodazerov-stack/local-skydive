"""Opt-in: a real vision model reads a screenshot sent by Freefall's Colab provider.

Skipped unless all three are set:

    FREEFALL_TEST_LLAMA_SERVER=/path/to/llama-server
    FREEFALL_TEST_VISION_GGUF=/path/to/model.gguf     # e.g. SmolVLM 500M (Docker Hub: ai/smolvlm)
    FREEFALL_TEST_MMPROJ=/path/to/mmproj.gguf         # its image encoder

llama-server runs with the bootstrap's own command line plus --mmproj, as on a
Colab T4/L4. The screenshot goes out the way the planner sends it (a JPEG data
URL), and the model must read the word on it: proof the image arrives intact.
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
from freefall.types import Frame, Message

BINARY = os.environ.get("FREEFALL_TEST_LLAMA_SERVER", "")
MODEL = os.environ.get("FREEFALL_TEST_VISION_GGUF", "")
MMPROJ = os.environ.get("FREEFALL_TEST_MMPROJ", "")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

pytestmark = pytest.mark.skipif(
    not all(p and Path(p).is_file() for p in (BINARY, MODEL, MMPROJ)),
    reason="set FREEFALL_TEST_LLAMA_SERVER, FREEFALL_TEST_VISION_GGUF and FREEFALL_TEST_MMPROJ",
)

KEY = secrets.token_hex(12)
NAME = "qwen3.5-35b-a3b"


def screenshot(word: str, color: tuple[int, int, int]) -> Frame:
    img = Image.new("RGB", (1280, 800), (235, 235, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1280, 40), fill=(200, 200, 205))  # a menu bar
    font = ImageFont.truetype(FONT, 120) if Path(FONT).is_file() else ImageFont.load_default(120)
    draw.rectangle((340, 300, 940, 500), fill=color)
    draw.text((380, 330), word, font=font, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return Frame(jpeg=buf.getvalue(), width=1280, height=800, t=0.0)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vision")
    mp = pytest.MonkeyPatch()
    for attr, name in (("KEY_FILE", "key.txt"), ("LLAMA_LOG", "server.log"), ("SERVER_PID", "server.pid")):
        mp.setattr(boot, attr, tmp / name)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = argparse.Namespace(port=port, served_model_name=NAME)
    argv = boot.llama_argv(BINARY, Path(MODEL), Path(MMPROJ), args, 4096, 0, boot.llama_help(BINARY))
    proc = boot.start_llama(argv, KEY)
    try:
        boot.wait_healthy(port, KEY, NAME, proc, 300.0, log_path=boot.LLAMA_LOG, label="llama-server")
        assert "loaded multimodal model" in boot.LLAMA_LOG.read_text(errors="replace")
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        proc.wait(timeout=30)
        mp.undo()


@pytest.mark.parametrize("word,color", [("SAFARI", (20, 110, 220)), ("NOTES", (200, 60, 40))])
def test_the_model_reads_the_screenshot_freefall_sends(base, word, color):
    provider = colab_provider.ColabProvider(NAME, KEY, base)

    async def go():
        msgs = [
            Message("system", "You look at screenshots."),
            Message("user", "What single word is written on the big button? Answer with the word only."),
        ]
        return "".join([t async for t in provider.stream(msgs, images=[screenshot(word, color)], max_tokens=10)])

    assert word in asyncio.run(go()).upper()
