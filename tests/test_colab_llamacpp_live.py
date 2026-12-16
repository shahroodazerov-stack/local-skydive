"""Opt-in: run a real llama-server with the exact command line the Colab bootstrap builds.

Skipped unless both variables are set:

    FREEFALL_TEST_LLAMA_SERVER=/path/to/llama-server
    FREEFALL_TEST_GGUF=/path/to/model.gguf      # any MoE GGUF; scripts/dev/tiny_moe_gguf.py makes one

This proves, against llama.cpp itself (not a fake), that the bootstrap's flags are
accepted (--api-key-file, --alias, --n-cpu-moe, -fa on, --jinja, q8_0 KV cache, ...),
that the key file gates the API, that the GGUF header parser agrees with a file
llama.cpp's own writer produced, and that Freefall's Colab provider streams from it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import signal
import socket
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from freefall.colab import qwen35_bootstrap as boot
from freefall.providers import colab as colab_provider
from freefall.types import Message

BINARY = os.environ.get("FREEFALL_TEST_LLAMA_SERVER", "")
GGUF = os.environ.get("FREEFALL_TEST_GGUF", "")

pytestmark = pytest.mark.skipif(
    not (BINARY and GGUF and Path(BINARY).is_file() and Path(GGUF).is_file()),
    reason="set FREEFALL_TEST_LLAMA_SERVER and FREEFALL_TEST_GGUF to run llama.cpp for real",
)

KEY = secrets.token_hex(12)  # made per run: nothing secret is committed
NAME = "qwen3.5-35b-a3b"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("llama")
    mp = pytest.MonkeyPatch()
    for attr, name in (("KEY_FILE", "key.txt"), ("LLAMA_LOG", "server.log"), ("SERVER_PID", "server.pid")):
        mp.setattr(boot, attr, tmp / name)
    model = Path(GGUF)
    blocks, experts, other = boot.moe_layout([model])
    # Ask for half the layers' experts on the CPU so --n-cpu-moe is really exercised.
    n_cpu = max(1, blocks // 2)
    args = argparse.Namespace(port=free_port(), served_model_name=NAME)
    argv = boot.llama_argv(BINARY, model, None, args, 2048, n_cpu, boot.llama_help(BINARY))
    argv[argv.index("-t") + 1] = "2"
    proc = boot.start_llama(argv, KEY)
    try:
        boot.wait_healthy(args.port, KEY, NAME, proc, 180.0, log_path=boot.LLAMA_LOG, label="llama-server")
        yield {"base": f"http://127.0.0.1:{args.port}", "blocks": blocks, "experts": experts, "other": other}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        proc.wait(timeout=30)
        mp.undo()


def get(url: str, key: str | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, {}


def test_parser_agrees_with_a_file_llama_cpp_loads(server):
    assert server["blocks"] > 0 and all(b > 0 for b in server["experts"])
    assert sum(server["experts"]) + server["other"] <= Path(GGUF).stat().st_size


def test_the_key_file_gates_the_api_and_the_alias_is_served(server):
    assert get(server["base"] + "/v1/models")[0] == 401
    assert get(server["base"] + "/v1/models", "wrong")[0] == 401
    status, body = get(server["base"] + "/v1/models", KEY)
    assert status == 200 and NAME in [m["id"] for m in body["data"]]


def test_freefall_provider_streams_from_real_llama_server(server):
    provider = colab_provider.ColabProvider(NAME, KEY, server["base"] + "/v1")

    async def go():
        msgs = [Message("system", "You control a Mac."), Message("user", "open Safari")]
        return [t async for t in provider.stream(msgs, max_tokens=16)]

    pieces = asyncio.run(go())
    assert pieces, "llama-server returned no tokens"
    assert provider.timing.first_token_at is not None


def test_offloaded_experts_are_not_memory_mapped(server):
    # llama.cpp warns when CPU-offloaded experts stay mmapped (no repacking, slower).
    log = boot.LLAMA_LOG.read_text(encoding="utf-8", errors="replace")
    assert "consider using --load-mode none" not in log and "consider using --no-mmap" not in log
