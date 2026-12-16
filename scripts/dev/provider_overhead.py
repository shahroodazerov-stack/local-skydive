"""How much time Freefall's Colab provider adds to each planning request.

    python scripts/dev/provider_overhead.py /path/to/llama-server model.gguf

Starts llama-server with the bootstrap's own command line, then compares a bare
HTTP request with Freefall's streaming provider (time to the first token) over
the same short prompt, all in one event loop as in the brain. The model's own
time cancels out; what remains is Freefall's cost per step.
"""

import argparse
import asyncio
import json
import os
import signal
import socket
import statistics
import sys
import time
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from freefall.colab import qwen35_bootstrap as boot
from freefall.providers import colab as cp
from freefall.types import Message

tmp = Path(tempfile.mkdtemp())
boot.KEY_FILE, boot.LLAMA_LOG, boot.SERVER_PID = tmp / "k", tmp / "l", tmp / "p"
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()
binary, model = sys.argv[1], Path(sys.argv[2])
argv = boot.llama_argv(
    binary, model, None, argparse.Namespace(port=port, served_model_name="q"), 4096, 2, boot.llama_help(binary)
)
argv[argv.index("-t") + 1] = "4"
proc = boot.start_llama(argv, "k")
try:
    boot.wait_healthy(port, "k", "q", proc, 120, boot.LLAMA_LOG, "llama-server")
    base = f"http://127.0.0.1:{port}/v1"
    sysprompt = "You control a Mac. " * 200  # ~1k tokens, like the planner prompt

    def server_ttft():
        body = json.dumps(
            {
                "model": "q",
                "stream": False,
                "max_tokens": 1,
                "messages": [{"role": "system", "content": sysprompt}, {"role": "user", "content": "open Safari"}],
            }
        ).encode()
        req = urllib.request.Request(
            base + "/chat/completions", body, {"Authorization": "Bearer k", "Content-Type": "application/json"}
        )
        t = time.perf_counter()
        r = json.loads(urllib.request.urlopen(req).read())
        w = (time.perf_counter() - t) * 1000
        tm = r.get("timings", {})
        return w, tm.get("prompt_ms", 0) + tm.get("predicted_ms", 0)

    async def provider_ttft(p):
        t = time.perf_counter()
        async for _tok in p.stream([Message("system", sysprompt), Message("user", "open Safari")], max_tokens=1):
            return (time.perf_counter() - t) * 1000

    p = cp.ColabProvider("q", "k", base)
    for _ in range(3):
        server_ttft()
        asyncio.run(provider_ttft(p))
    raw = [server_ttft() for _ in range(20)]

    async def many():
        for _ in range(3):
            await provider_ttft(p)
        return [await provider_ttft(p) for _ in range(20)]

    prov = asyncio.run(many())
    http_over = [w - c for w, c in raw]
    print(f"server compute (cached prompt) median {statistics.median(c for _, c in raw):.1f} ms")
    print(f"plain HTTP request overhead median {statistics.median(http_over):.1f} ms")
    print(f"Freefall provider first token median {statistics.median(prov):.1f} ms, p90 {sorted(prov)[17]:.1f} ms")
    print(
        f"=> Freefall's own cost over a bare request: {statistics.median(prov) - statistics.median(w for w, _ in raw):.1f} ms"
    )
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait()
