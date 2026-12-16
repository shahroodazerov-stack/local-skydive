#!/usr/bin/env python3
"""Run Qwen3.5-35B-A3B in a Google Colab runtime and expose it to Freefall.

Run this inside Colab (the notebook writes it to /content/qwen35_bootstrap.py):

    !python /content/qwen35_bootstrap.py --port 8000
    !python /content/qwen35_bootstrap.py --status
    !python /content/qwen35_bootstrap.py --stop

It starts vLLM with the GPTQ-Int4 checkpoint (about 22.8 GiB of weights, so an
A100 40 GB or newer GPU is required; a free 16 GB T4 and a 24 GB L4 are
refused with a clear message), protects it with a random API key, opens a Cloudflare quick
tunnel unless --tunnel-url is given, checks the public endpoint, then prints
one machine-readable line:

    FREEFALL_COLAB_READY {"base_url": "https://.../v1", "api_key": "...", ...}

`freefall colab start` reads that line through Google Colab MCP and saves the
endpoint for the `colab:` provider. Nothing here is imported by Freefall.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

STATE_PATH = Path("/content/freefall-colab-state.json")
VLLM_LOG = Path("/content/freefall-vllm.log")
TUNNEL_LOG = Path("/content/freefall-cloudflared.log")
VLLM_PID = Path("/content/freefall-vllm.pid")
TUNNEL_PID = Path("/content/freefall-cloudflared.pid")
CLOUDFLARED_BIN = Path("/content/cloudflared")
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-x86_64"
DEFAULT_HF_MODEL = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
DEFAULT_SERVED_NAME = "qwen3.5-35b-a3b"
MIN_VRAM_GB = 30.0
MARKER = "FREEFALL_COLAB_READY"
READY_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def log(message: str) -> None:
    print(f"[freefall-colab] {message}", flush=True)


def _request(url: str, *, api_key: str = "", timeout: float = 10.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(512 * 1024)
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read(64 * 1024) if exc.fp else b""


def _json_ids(body: bytes) -> list[str]:
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return []
    rows = data.get("data") if isinstance(data, dict) else None
    return [str(row.get("id")) for row in rows or [] if isinstance(row, dict) and row.get("id")]


def gpu_info() -> tuple[str, float]:
    """(GPU name, total VRAM in GiB). Uses nvidia-smi, then torch."""
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            ).stdout.strip()
            first = out.splitlines()[0]
            name, _, mib = first.rpartition(",")
            return (name.strip() or "unknown GPU", float(mib.strip()) / 1024.0)
        except Exception:
            pass
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return str(props.name), float(props.total_memory) / (1024.0**3)
    except Exception:
        pass
    return ("no GPU", 0.0)


def require_gpu(min_vram_gb: float = MIN_VRAM_GB) -> tuple[str, float]:
    name, vram = gpu_info()
    if not name or name == "no GPU" or vram <= 0:
        raise SystemExit(
            "No NVIDIA GPU found. In Colab choose Runtime > Change runtime type > GPU. "
            "Qwen3.5-35B-A3B needs an A100 40 GB or 80 GB GPU, not a CPU runtime. "
            "Free T4 (16 GB) and L4 (24 GB) runtimes are too small."
        )
    if vram < min_vram_gb:
        raise SystemExit(
            f"{name} has {vram:.1f} GB of GPU memory, but Qwen3.5-35B-A3B vision needs at least "
            f"{min_vram_gb:.0f} GB. The GPTQ-Int4 checkpoint is about 22.8 GiB before the vision encoder, "
            "KV cache and CUDA overhead. A free Colab T4 (16 GB) cannot hold it, and a 24 GB L4 reports "
            "only about 22.5 GiB usable, so it is too small as well. Switch to a Colab A100 40 GB or 80 GB "
            "runtime (Runtime > Change runtime type), or use a smaller Qwen model."
        )
    return name, vram


def _write_private(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def write_state(state: dict) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    _write_private(tmp, json.dumps(state, ensure_ascii=True))
    os.replace(tmp, STATE_PATH)
    try:
        STATE_PATH.chmod(0o600)
    except OSError:
        pass


def load_state() -> dict | None:
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("base_url"), str) else None


def emit_ready(state: dict) -> None:
    print(MARKER + " " + json.dumps(state, separators=(",", ":"), ensure_ascii=True), flush=True)


def _tail(path: Path, lines: int = 25) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _stop_pid(pid: int, must_contain: str) -> None:
    """Terminate the process group we started, only if its command line matches."""
    if not isinstance(pid, int) or pid <= 1 or not _alive(pid):
        return
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        cmdline = ""
    if must_contain and must_contain not in cmdline:
        return
    for sig, wait_s in ((signal.SIGTERM, 8.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, sig)
            except OSError:
                return
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if not _alive(pid):
                return
            time.sleep(0.2)


def stop_services() -> bool:
    state = load_state() or {}
    stopped = False
    for key in ("tunnel_pid", "vllm_pid"):
        pid = state.get(key)
        if isinstance(pid, int):
            _stop_pid(pid, "vllm" if key == "vllm_pid" else "cloudflared")
            stopped = True
    # Fall back to pid files if the state file was lost or corrupted.
    for path, must in ((TUNNEL_PID, "cloudflared"), (VLLM_PID, "vllm")):
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        _stop_pid(pid, must)
        stopped = True
    for path in (STATE_PATH, VLLM_PID, TUNNEL_PID):
        try:
            path.unlink()
        except OSError:
            pass
    return stopped


def _proc_matches(pid: int, word: str) -> bool:
    if not isinstance(pid, int) or pid <= 1 or not _alive(pid):
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        cmdline = ""
    return word in cmdline if cmdline else True


def state_services_alive(state: dict) -> bool:
    """True when the vLLM process (and quick tunnel, if any) is still running."""
    vllm_pid = state.get("vllm_pid")
    if not isinstance(vllm_pid, int) or not _proc_matches(vllm_pid, "vllm"):
        return False
    tunnel_pid = state.get("tunnel_pid")
    if isinstance(tunnel_pid, int) and not _proc_matches(tunnel_pid, "cloudflared"):
        return False
    return True


def wait_healthy(port: int, api_key: str, served_name: str, proc: subprocess.Popen | None, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    base = f"http://127.0.0.1:{port}"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = _tail(VLLM_LOG)
            raise SystemExit(
                "vLLM stopped before the model was ready (is the GPU big enough, or is the model gated?). "
                f"Last log lines:\n{tail}"
            )
        try:
            status, _ = _request(f"{base}/health", timeout=3.0)
            if status == 200:
                status, body = _request(f"{base}/v1/models", api_key=api_key, timeout=5.0)
                if status == 200:
                    ids = _json_ids(body)
                    if not ids or served_name in ids:
                        return
        except Exception:
            pass
        time.sleep(2.0)
    raise SystemExit(f"vLLM did not become ready in {timeout_s:.0f} s. Last log lines:\n{_tail(VLLM_LOG)}")


def vllm_argv(args: argparse.Namespace, api_key: str, max_len: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        args.served_model_name,
        "--max-model-len",
        str(max_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        "1",
        "--limit-mm-per-prompt",
        '{"image": 4, "video": 0}',
        "--trust-remote-code",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--quantization",
        "moe_wna16",
    ]


def start_vllm(args: argparse.Namespace, api_key: str, max_len: int) -> subprocess.Popen:
    _write_private(VLLM_LOG, "")
    log_file = open(VLLM_LOG, "ab", buffering=0)
    # vLLM reads VLLM_API_KEY from the environment, so the key never appears in
    # the process argument list or in crash dumps that print the command.
    env = dict(os.environ)
    env["VLLM_API_KEY"] = api_key
    try:
        proc = subprocess.Popen(
            vllm_argv(args, api_key, max_len),
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd="/content",
            start_new_session=True,
            env=env,
        )
    except OSError as exc:
        raise SystemExit(f"Could not start vLLM ({exc}). Install it with: pip install -U 'vllm>=0.17.0'") from None
    finally:
        log_file.close()
    _write_private(VLLM_PID, str(proc.pid))
    log(f"vLLM starting (pid {proc.pid}), log: {VLLM_LOG}")
    return proc


def ensure_cloudflared() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    if CLOUDFLARED_BIN.exists() and os.access(CLOUDFLARED_BIN, os.X_OK):
        return str(CLOUDFLARED_BIN)
    log("downloading cloudflared (Cloudflare quick tunnel client)")
    try:
        req = urllib.request.Request(CLOUDFLARED_URL, headers={"User-Agent": "freefall-colab/1"})
        with urllib.request.urlopen(req, timeout=90) as resp, open(CLOUDFLARED_BIN, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        CLOUDFLARED_BIN.chmod(0o755)
    except Exception as exc:
        raise SystemExit(
            "Could not download cloudflared. Pass --tunnel-url https://... using your own tunnel "
            f"(ngrok, Tailscale, localtunnel), or install cloudflared manually ({type(exc).__name__})."
        ) from None
    return str(CLOUDFLARED_BIN)


def normalize_tunnel_url(value: str) -> str:
    """Validate a user tunnel URL and return its /v1 base URL."""
    raw = (value or "").strip().rstrip("/")
    if not raw or any(ch.isspace() for ch in raw):
        raise SystemExit("--tunnel-url must be a single URL")
    try:
        parts = urlsplit(raw)
        _ = parts.port
    except ValueError:
        raise SystemExit("--tunnel-url is not a valid URL") from None
    host = (parts.hostname or "").rstrip(".").lower()
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise SystemExit("--tunnel-url must not contain credentials")
    if parts.query or parts.fragment:
        raise SystemExit("--tunnel-url must not contain a query string or fragment")
    if parts.scheme == "https" and host:
        pass
    elif parts.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        pass
    else:
        raise SystemExit("--tunnel-url must use https:// (http:// is allowed only for loopback 127.0.0.1/localhost)")
    base = raw if raw.rstrip("/").endswith("/v1") else raw + "/v1"
    return base


def wait_public(base_url: str, api_key: str, timeout_s: float = 45.0) -> None:
    """Confirm the public tunnel answers /models with our key before READY."""
    deadline = time.monotonic() + max(1.0, timeout_s)
    last = "no answer"
    while time.monotonic() < deadline:
        try:
            status, body = _request(f"{base_url.rstrip('/')}/models", api_key=api_key, timeout=8.0)
            if status == 200 and _json_ids(body):
                return
            last = f"HTTP {status}"
        except Exception as exc:
            last = type(exc).__name__
        time.sleep(2.0)
    raise SystemExit(
        f"The endpoint {base_url} did not answer /models with the API key ({last}). "
        "Check that your tunnel forwards to this runtime on the right port; Freefall never exposes an unchecked endpoint."
    )


def start_tunnel(args: argparse.Namespace, api_key: str) -> tuple[str, int | None]:
    """Return (base_url ending /v1, tunnel pid or None)."""
    if args.tunnel_url:
        base = normalize_tunnel_url(args.tunnel_url)
        log(f"using your tunnel: {base}")
        return base, None
    exe = ensure_cloudflared()
    _write_private(TUNNEL_LOG, "")
    log_file = open(TUNNEL_LOG, "ab", buffering=0)
    try:
        proc = subprocess.Popen(
            [exe, "tunnel", "--url", f"http://127.0.0.1:{args.port}", "--no-autoupdate"],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd="/content",
            start_new_session=True,
        )
    except OSError as exc:
        raise SystemExit(f"Could not start cloudflared: {exc}") from None
    finally:
        log_file.close()
    _write_private(TUNNEL_PID, str(proc.pid))
    try:
        deadline = time.monotonic() + 90.0
        url = ""
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"cloudflared stopped early. Last log lines:\n{_tail(TUNNEL_LOG)}")
            match = READY_RE.search(_tail(TUNNEL_LOG, 80))
            if match:
                url = match.group(0)
                break
            time.sleep(0.5)
        if not url:
            raise SystemExit(
                f"cloudflared did not print a trycloudflare.com URL within 90 s. Last log lines:\n{_tail(TUNNEL_LOG)}"
            )
        base = url + "/v1"
        log(f"public tunnel: {url}")
        # The quick tunnel takes a few seconds to route; confirm the endpoint answers.
        public_deadline = time.monotonic() + 90.0
        while time.monotonic() < public_deadline:
            try:
                status, body = _request(f"{base}/models", api_key=api_key, timeout=8.0)
                if status == 200 and _json_ids(body):
                    return base, proc.pid
            except Exception:
                pass
            time.sleep(2.0)
        raise SystemExit(
            "The tunnel opened but the public model endpoint did not answer. "
            "Freefall never exposes the endpoint without its API key. Check the tunnel log."
        )
    except BaseException:
        _stop_pid(proc.pid, "cloudflared")
        try:
            TUNNEL_PID.unlink()
        except OSError:
            pass
        raise


def build_state(
    args: argparse.Namespace,
    api_key: str,
    max_len: int,
    base_url: str,
    gpu: str,
    vram: float,
    vllm_pid: int,
    tunnel_pid: int | None,
) -> dict:
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": args.served_model_name,
        "served_model": args.model,
        "backend": "vllm",
        "gpu": gpu,
        "vram_gb": round(vram, 1),
        "max_model_len": max_len,
        "vllm_pid": vllm_pid,
        "tunnel_pid": tunnel_pid,
        "pid": os.getpid(),
        "ready_at": time.time(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve Qwen3.5-35B-A3B for Freefall in Google Colab")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model", default=DEFAULT_HF_MODEL, help="Hugging Face model id (default: the GPTQ-Int4 checkpoint)"
    )
    parser.add_argument("--served-model-name", default=DEFAULT_SERVED_NAME)
    parser.add_argument(
        "--max-model-len", type=int, default=0, help="context length; 0 = 16384 on 40 GB, 32768 on 70+ GB GPUs"
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument(
        "--min-vram-gb",
        type=float,
        default=MIN_VRAM_GB,
        help="minimum GPU memory in GB (default 30: allows 40 GB+ GPUs, refuses 24 GB L4 which is too tight)",
    )
    parser.add_argument("--start-timeout", type=float, default=1500.0)
    parser.add_argument(
        "--tunnel-url", default="", help="your own public tunnel URL, e.g. from ngrok or Tailscale Funnel"
    )
    parser.add_argument("--api-key", default="", help="override the random API key (not recommended)")
    parser.add_argument("--stop", action="store_true", help="stop the vLLM server and tunnel started here")
    parser.add_argument("--status", action="store_true", help="print the READY line if the server state is saved")
    args = parser.parse_args(argv)

    if args.stop:
        stop_services()
        print("FREEFALL_COLAB_STOPPED", flush=True)
        return 0
    if args.status:
        state = load_state()
        if state is None:
            print("FREEFALL_COLAB_PENDING", flush=True)
            return 1
        emit_ready(state)
        return 0

    existing = load_state()
    if existing is not None and state_services_alive(existing):
        # Already serving from this runtime: print the same READY line, never start a second copy.
        emit_ready(existing)
        return 0
    if existing is not None:
        # A previous run crashed or its tunnel died: clean up before starting fresh.
        stop_services()

    name, vram = require_gpu(args.min_vram_gb)
    log(f"GPU: {name} ({vram:.1f} GB)")
    api_key = args.api_key.strip() or secrets.token_hex(24)
    max_len = args.max_model_len or (16384 if vram < 70.0 else 32768)
    vllm = start_vllm(args, api_key, max_len)
    try:
        wait_healthy(args.port, api_key, args.served_model_name, vllm, args.start_timeout)
        base_url, tunnel_pid = start_tunnel(args, api_key)
        if tunnel_pid is None:
            # A user-supplied tunnel is not checked by start_tunnel; test it before READY.
            wait_public(base_url, api_key)
    except BaseException:
        _stop_pid(vllm.pid, "vllm")
        raise
    state = build_state(args, api_key, max_len, base_url, name, vram, vllm.pid, tunnel_pid)
    write_state(state)
    emit_ready(state)
    # A detached bootstrap exits now; vLLM and cloudflared stay in their own sessions.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
