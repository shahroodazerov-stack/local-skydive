#!/usr/bin/env python3
"""Run Qwen3.5-35B-A3B in a Google Colab runtime and expose it to Freefall.

Run this inside Colab (the notebook writes it to /content/qwen35_bootstrap.py):

    !python /content/qwen35_bootstrap.py --port 8000
    !python /content/qwen35_bootstrap.py --status
    !python /content/qwen35_bootstrap.py --stop

Two serving backends (``--backend auto`` picks one from the GPU):

* vLLM with the GPTQ-Int4 checkpoint (about 22.8 GiB of weights) on GPUs with
  30 GB or more (A100 40/80 GB, H100, L40S). Fastest. vLLM is installed on the
  first run if the runtime does not have it.
* llama.cpp (``llama-server``) with a GGUF quant and the MoE expert weights of
  the first layers kept in CPU RAM (``--n-cpu-moe``), so the same model runs on
  a free 16 GB T4 or a 24 GB L4. llama-server is compiled once for the GPU
  (about 5 to 12 minutes) and cached in Google Drive when Drive is mounted.

It protects the server with a random API key, opens a Cloudflare quick
tunnel unless --tunnel-url is given, checks the public endpoint, then prints
one machine-readable line:

    FREEFALL_COLAB_READY {"base_url": "https://.../v1", "api_key": "...", ...}

`freefall colab start` reads that line through Google Colab MCP and saves the
endpoint for the `colab:` provider. Nothing here is imported by Freefall.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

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
# llama.cpp backend (T4 / L4 / any GPU under 30 GB).
LLAMA_LOG = Path("/content/freefall-llama-server.log")
LLAMA_BUILD_LOG = Path("/content/freefall-llama-build.log")
SERVER_PID = Path("/content/freefall-llama-server.pid")
KEY_FILE = Path("/content/freefall-api-key.txt")
LLAMA_SRC = Path("/content/llama.cpp")
LLAMA_BIN_DIR = Path("/content/freefall-llama")
MODELS_DIR = Path("/content/freefall-models")
DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_CACHE = DRIVE_ROOT / "freefall-cache"
LLAMA_REPO_URL = "https://github.com/ggml-org/llama.cpp"
DEFAULT_GGUF_REPO = "unsloth/Qwen3.5-35B-A3B-GGUF"
HF_BASE = "https://huggingface.co"
SERVER_WORDS = {"vllm": "vllm", "llamacpp": "llama-server"}
# Best quality first. A quant that fits entirely on the GPU always wins; with
# offload, fewer CPU-resident experts matter more than a slightly better quant.
QUANT_PREFERENCE = (
    "Q8_0",
    "UD-Q6_K_XL",
    "Q6_K",
    "UD-Q5_K_XL",
    "Q5_K_M",
    "UD-Q4_K_XL",
    "Q4_K_M",
    "Q4_K_S",
    "IQ4_XS",
    "IQ4_NL",
    "UD-Q3_K_XL",
    "Q3_K_M",
    "Q3_K_S",
    "UD-IQ3_XXS",
    "UD-Q2_K_XL",
    "Q2_K",
)
QUANT_RE = re.compile(
    r"((?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K_[A-Z]+|Q\d_K|Q\d_\d|BF16|F16|F32|MXFP4(?:_MOE)?))(?:-\d{5}-of-\d{5})?\.gguf$",
    re.IGNORECASE,
)
SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
OOM_RE = re.compile(r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate", re.IGNORECASE)
GIB = 1024.0**3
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
            f"{name} has {vram:.1f} GB of GPU memory, but Qwen3.5-35B-A3B with vLLM needs at least "
            f"{min_vram_gb:.0f} GB. The GPTQ-Int4 checkpoint is about 22.8 GiB before the vision encoder, "
            "KV cache and CUDA overhead. A free Colab T4 (16 GB) cannot hold it, and a 24 GB L4 reports "
            "only about 22.5 GiB usable, so it is too small as well. Use --backend llamacpp (or the default "
            "--backend auto), which keeps part of the model in CPU RAM and runs on T4 and L4, or switch to a "
            "Colab A100 40 GB or 80 GB runtime (Runtime > Change runtime type)."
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
    for key, word in (("tunnel_pid", "cloudflared"), ("vllm_pid", "vllm"), ("server_pid", "llama-server")):
        pid = state.get(key)
        if isinstance(pid, int):
            _stop_pid(pid, word)
            stopped = True
    # Fall back to pid files if the state file was lost or corrupted.
    for path, must in ((TUNNEL_PID, "cloudflared"), (VLLM_PID, "vllm"), (SERVER_PID, "llama-server")):
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        _stop_pid(pid, must)
        stopped = True
    for path in (STATE_PATH, VLLM_PID, TUNNEL_PID, SERVER_PID, KEY_FILE):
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
    """True when the model server (and quick tunnel, if any) is still running."""
    vllm_pid = state.get("vllm_pid")
    server_pid = state.get("server_pid")
    if isinstance(vllm_pid, int):
        if not _proc_matches(vllm_pid, "vllm"):
            return False
    elif isinstance(server_pid, int):
        if not _proc_matches(server_pid, "llama-server"):
            return False
    else:
        return False
    tunnel_pid = state.get("tunnel_pid")
    if isinstance(tunnel_pid, int) and not _proc_matches(tunnel_pid, "cloudflared"):
        return False
    return True


def wait_healthy(
    port: int,
    api_key: str,
    served_name: str,
    proc: subprocess.Popen | None,
    timeout_s: float,
    log_path: Path | None = None,
    label: str = "vLLM",
) -> None:
    deadline = time.monotonic() + timeout_s
    base = f"http://127.0.0.1:{port}"
    log_path = log_path or VLLM_LOG
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = _tail(log_path)
            raise SystemExit(
                f"{label} stopped before the model was ready (is the GPU big enough, or is the model gated?). "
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
    raise SystemExit(f"{label} did not become ready in {timeout_s:.0f} s. Last log lines:\n{_tail(log_path)}")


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


def in_colab() -> bool:
    return Path("/content").is_dir() or bool(os.environ.get("COLAB_RELEASE_TAG"))


def _pip_install(*packages: str) -> None:
    log("installing " + " ".join(packages) + " (first run only, a few minutes)")
    done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], text=True)
    if done.returncode != 0:
        raise SystemExit(f"pip install {' '.join(packages)} failed (exit {done.returncode}); see the cell output.")


def ensure_vllm() -> None:
    """Install vLLM when this Colab runtime does not have it yet."""
    if importlib.util.find_spec("vllm") is not None or not in_colab():
        return
    _pip_install("vllm>=0.17.0")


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


# --------------------------------------------------------------------------
# llama.cpp backend


def memory_available_gb() -> float:
    """MemAvailable from /proc/meminfo in GiB; 0.0 when unknown."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024.0**2)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def cuda_arch() -> str:
    """Compute capability as CMake wants it, e.g. '75' for a T4, '89' for an L4."""
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            ).stdout.strip()
            cap = out.splitlines()[0].strip()
            if re.fullmatch(r"\d+\.\d+", cap):
                return cap.replace(".", "")
        except Exception:
            pass
    name, _ = gpu_info()
    for word, arch in (("T4", "75"), ("L4", "89"), ("A100", "80"), ("H100", "90"), ("V100", "70"), ("L40", "89")):
        if word in name.upper():
            return arch
    return "75"


def _run_logged(argv: list[str], log_path: Path, cwd: str | None = None, env: dict | None = None) -> None:
    with open(log_path, "ab", buffering=0) as fh:
        fh.write(("\n$ " + " ".join(argv) + "\n").encode())
        done = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    if done.returncode != 0:
        raise SystemExit(f"{argv[0]} failed (exit {done.returncode}). Last log lines:\n{_tail(log_path, 40)}")


def ensure_llama_server(arch: str, ref: str = "", jobs: int = 0) -> str:
    """Path to a CUDA llama-server for this GPU: cached, from Drive, or built now."""
    local = LLAMA_BIN_DIR / f"sm{arch}" / "llama-server"
    if local.exists() and os.access(local, os.X_OK):
        return str(local)
    cached = DRIVE_CACHE / f"llama-server-sm{arch}"
    local.parent.mkdir(parents=True, exist_ok=True)
    if cached.exists():
        shutil.copy2(cached, local)
        local.chmod(0o755)
        log(f"llama-server restored from Google Drive cache ({cached})")
        return str(local)
    if not shutil.which("cmake"):
        _pip_install("cmake")
    env = dict(os.environ)
    cuda_bin = "/usr/local/cuda/bin"
    if Path(cuda_bin).is_dir() and cuda_bin not in env.get("PATH", ""):
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
    if not shutil.which("nvcc", path=env.get("PATH")):
        raise SystemExit("nvcc (the CUDA compiler) was not found; this runtime cannot build llama.cpp with CUDA.")
    _write_private(LLAMA_BUILD_LOG, "")
    log(f"building llama.cpp for CUDA sm_{arch} (one time, about 5-12 minutes); log: {LLAMA_BUILD_LOG}")
    if not (LLAMA_SRC / "CMakeLists.txt").exists():
        clone = ["git", "clone", "--depth", "1"]
        if ref:
            clone += ["--branch", ref]
        _run_logged([*clone, LLAMA_REPO_URL, str(LLAMA_SRC)], LLAMA_BUILD_LOG, env=env)
    build = LLAMA_SRC / "build"
    _run_logged(
        [
            "cmake",
            "-S",
            str(LLAMA_SRC),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ],
        LLAMA_BUILD_LOG,
        env=env,
    )
    _run_logged(
        [
            "cmake",
            "--build",
            str(build),
            "--config",
            "Release",
            "-j",
            str(jobs or (os.cpu_count() or 2)),
            "--target",
            "llama-server",
        ],
        LLAMA_BUILD_LOG,
        env=env,
    )
    built = build / "bin" / "llama-server"
    if not built.exists():
        raise SystemExit(f"llama.cpp built but {built} is missing. Last log lines:\n{_tail(LLAMA_BUILD_LOG, 40)}")
    shutil.copy2(built, local)
    local.chmod(0o755)
    if DRIVE_ROOT.is_dir():
        try:
            DRIVE_CACHE.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, cached)
            log(f"llama-server cached in Google Drive: {cached}")
        except OSError as exc:
            log(f"could not cache llama-server in Drive ({exc}); the next runtime builds it again")
    return str(local)


def _hf_headers() -> dict:
    headers = {"User-Agent": "freefall-colab/1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def hf_tree(repo: str) -> list[tuple[str, int]]:
    """(path, size in bytes) of every file in a Hugging Face model repo."""
    url = f"{HF_BASE}/api/models/{quote(repo, safe='/')}/tree/main?recursive=true"
    req = urllib.request.Request(url, headers=_hf_headers())
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            rows = json.loads(resp.read(8 * 1024 * 1024).decode("utf-8"))
    except Exception as exc:
        raise SystemExit(f"Could not list {repo} on Hugging Face ({type(exc).__name__}: {exc}).") from None
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or row.get("type") != "file":
            continue
        path = row.get("path")
        lfs = row.get("lfs") if isinstance(row.get("lfs"), dict) else {}
        size = lfs.get("size") or row.get("size") or 0
        if isinstance(path, str) and isinstance(size, int):
            out.append((path, size))
    return out


def gguf_quants(files: list[tuple[str, int]]) -> dict[str, tuple[list[str], int]]:
    """Quant tag -> (sorted shard paths, total bytes). mmproj files excluded."""
    groups: dict[str, list[tuple[str, int]]] = {}
    for path, size in files:
        base = path.rsplit("/", 1)[-1]
        if not base.lower().endswith(".gguf") or base.lower().startswith("mmproj"):
            continue
        m = QUANT_RE.search(base)
        if not m:
            continue
        groups.setdefault(m.group(1).upper(), []).append((path, size))
    return {tag: (sorted(p for p, _ in rows), sum(s for _, s in rows)) for tag, rows in groups.items()}


def pick_mmproj(files: list[tuple[str, int]]) -> str | None:
    """The vision projector file, F16 preferred (a T4 has no fast BF16)."""
    names = [p for p, _ in files if p.rsplit("/", 1)[-1].lower().startswith("mmproj") and p.lower().endswith(".gguf")]

    def precision(path: str) -> str:
        base = path.rsplit("/", 1)[-1].lower()[: -len(".gguf")]
        return base.removeprefix("mmproj").lstrip("-_").rsplit("-", 1)[-1]

    for want in ("f16", "bf16", "f32"):
        for p in names:
            if precision(p) == want:
                return p
    return names[0] if names else None


def gpu_capacity_gb(vram_gb: float, overhead_gb: float) -> float:
    """GPU memory left for weights after the vision encoder, KV cache and buffers."""
    return max(0.0, vram_gb - overhead_gb)


def choose_quant(
    quants: dict[str, tuple[list[str], int]],
    vram_gb: float,
    ram_gb: float,
    overhead_gb: float,
    preferred: str = "",
) -> str:
    """Pick the quant to run, given GPU and free CPU memory."""
    if preferred:
        tag = preferred.upper()
        if tag not in quants:
            raise SystemExit(f"quant {preferred} is not in this repo; available: {', '.join(sorted(quants))}")
        return tag
    gpu = gpu_capacity_gb(vram_gb, overhead_gb)
    ram = max(0.0, ram_gb * 0.75)
    # Experts in CPU RAM run on Colab's few vCPUs: keep that share small.
    fast_ram = max(0.0, ram_gb * 0.6)
    ordered = [q for q in QUANT_PREFERENCE if q in quants]
    if not ordered:
        raise SystemExit(f"no known GGUF quant in this repo; found: {', '.join(sorted(quants)) or 'none'}")
    sizes = {q: quants[q][1] / GIB for q in ordered}
    for q in ordered:  # fits entirely on the GPU
        if sizes[q] <= gpu:
            return q
    for q in ordered:  # under 40% on the CPU, with RAM to spare
        cpu = sizes[q] - gpu
        if cpu <= 0.4 * sizes[q] and cpu <= fast_ram:
            return q
    for q in ordered:  # whatever fits at all
        if sizes[q] - gpu <= ram:
            return q
    smallest = min(ordered, key=lambda q: sizes[q])
    raise SystemExit(
        f"Not enough memory for Qwen3.5-35B-A3B: GPU {vram_gb:.1f} GB and {ram_gb:.1f} GB free RAM; the smallest "
        f"quant ({smallest}) is {sizes[smallest]:.1f} GB. Use a High-RAM or bigger GPU runtime."
    )


def download_hf(repo: str, path: str, dest_dir: Path) -> Path:
    """Download one repo file (resumable through huggingface_hub when present)."""
    dest = dest_dir / path
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if importlib.util.find_spec("hf_transfer") is not None:
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        return Path(hf_hub_download(repo_id=repo, filename=path, local_dir=str(dest_dir)))
    except ImportError:
        pass
    url = f"{HF_BASE}/{quote(repo, safe='/')}/resolve/main/{quote(path)}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, 8 * 1024 * 1024)
    os.replace(tmp, dest)
    return dest


# GGUF value types (gguf spec v3).
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _gguf_read(fh, fmt: str):
    size = struct.calcsize("<" + fmt)
    data = fh.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack("<" + fmt, data)[0]


def _gguf_string(fh) -> str:
    n = _gguf_read(fh, "Q")
    if n > 1 << 24:
        raise ValueError("GGUF string too long")
    return fh.read(n).decode("utf-8", "replace")


def _gguf_value(fh, vtype: int):
    if vtype in _GGUF_SCALARS:
        return _gguf_read(fh, _GGUF_SCALARS[vtype])
    if vtype == 8:
        return _gguf_string(fh)
    if vtype == 9:
        item_type = _gguf_read(fh, "I")
        count = _gguf_read(fh, "Q")
        if item_type in _GGUF_SCALARS:
            fmt = _GGUF_SCALARS[item_type]
            fh.seek(struct.calcsize("<" + fmt) * count, 1)  # arrays (vocab, scores) are skipped
            return None
        for _ in range(count):
            _gguf_value(fh, item_type)
        return None
    raise ValueError(f"unknown GGUF value type {vtype}")


def gguf_tensor_bytes(path: Path) -> tuple[dict[str, object], dict[str, int]]:
    """(metadata scalars, tensor name -> bytes) from a GGUF file's header."""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = _gguf_read(fh, "I")
        if version < 2:
            raise ValueError("GGUF v1 is not supported")
        n_tensors = _gguf_read(fh, "Q")
        n_kv = _gguf_read(fh, "Q")
        meta: dict[str, object] = {}
        for _ in range(n_kv):
            key = _gguf_string(fh)
            vtype = _gguf_read(fh, "I")
            value = _gguf_value(fh, vtype)
            if value is not None:
                meta[key] = value
        infos: list[tuple[str, int]] = []
        for _ in range(n_tensors):
            name = _gguf_string(fh)
            n_dims = _gguf_read(fh, "I")
            fh.seek(8 * n_dims + 4, 1)  # dims, type
            infos.append((name, _gguf_read(fh, "Q")))
        align = int(meta.get("general.alignment", 32) or 32)
        start = fh.tell()
        start += (-start) % align
    infos.sort(key=lambda row: row[1])
    out: dict[str, int] = {}
    data_size = size - start
    for i, (name, offset) in enumerate(infos):
        end = infos[i + 1][1] if i + 1 < len(infos) else data_size
        out[name] = max(0, end - offset)
    return meta, out


def moe_layout(paths: list[Path]) -> tuple[int, list[int], int]:
    """(block count, expert bytes per layer, non-expert bytes) over all shards."""
    blocks = 0
    per_layer: dict[int, int] = {}
    other = 0
    for path in paths:
        meta, tensors = gguf_tensor_bytes(path)
        for key, value in meta.items():
            if key.endswith(".block_count") and isinstance(value, int):
                blocks = max(blocks, value)
        for name, nbytes in tensors.items():
            m = re.match(r"blk\.(\d+)\..*_exps", name)
            if m:
                layer = int(m.group(1))
                per_layer[layer] = per_layer.get(layer, 0) + nbytes
            else:
                other += nbytes
    blocks = blocks or (max(per_layer) + 1 if per_layer else 0)
    return blocks, [per_layer.get(i, 0) for i in range(blocks)], other


def n_cpu_moe_for(expert_bytes: list[int], other_bytes: int, capacity_gb: float) -> int:
    """Fewest leading layers whose experts must live in CPU RAM to fit the GPU."""
    budget = capacity_gb * GIB - other_bytes
    total = sum(expert_bytes)
    for n in range(len(expert_bytes) + 1):
        if total - sum(expert_bytes[:n]) <= budget:
            return n
    return len(expert_bytes)


def llama_argv(
    binary: str,
    model: Path,
    mmproj: Path | None,
    args: argparse.Namespace,
    ctx: int,
    n_cpu_moe: int,
    help_text: str = "",
) -> list[str]:
    argv = [
        binary,
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--alias",
        args.served_model_name,
        "--api-key-file",
        str(KEY_FILE),
        "-c",
        str(ctx),
        "-ngl",
        "999",
        "--n-cpu-moe",
        str(n_cpu_moe),
        "-fa",
        "on",
        "--jinja",
        "-np",
        "1",
        "-t",
        str(max(1, os.cpu_count() or 2)),
        "-b",
        "2048",
        "-ub",
        "1024",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--reasoning-format",
        "deepseek",
        "--no-webui",
    ]
    if n_cpu_moe > 0:
        # Experts in CPU RAM run faster when llama.cpp may repack them, which it
        # only does for weights it loaded itself rather than memory-mapped.
        if "--load-mode" in help_text:
            argv += ["--load-mode", "none"]
        elif "--no-mmap" in help_text:
            argv.append("--no-mmap")
    if mmproj is not None:
        argv[3:3] = ["--mmproj", str(mmproj)]
    return argv


def llama_help(binary: str) -> str:
    """llama-server --help, to use only flags this build knows ("" if it will not run)."""
    try:
        out = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout + out.stderr


def start_llama(argv: list[str], api_key: str) -> subprocess.Popen:
    # The key sits in a 0600 file, never on the command line.
    _write_private(KEY_FILE, api_key + "\n")
    _write_private(LLAMA_LOG, "")
    log_file = open(LLAMA_LOG, "ab", buffering=0)
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd="/content" if Path("/content").is_dir() else None,
            start_new_session=True,
        )
    except OSError as exc:
        raise SystemExit(f"Could not start llama-server ({exc}).") from None
    finally:
        log_file.close()
    _write_private(SERVER_PID, str(proc.pid))
    log(f"llama-server starting (pid {proc.pid}), log: {LLAMA_LOG}")
    return proc


def prepare_llamacpp(args: argparse.Namespace, vram: float) -> tuple[str, Path, Path | None, str, int, int]:
    """Build/download everything: (binary, model, mmproj, quant, n_cpu_moe, ctx)."""
    arch = cuda_arch()
    binary = args.llama_server or ensure_llama_server(arch, args.llamacpp_ref)
    files = hf_tree(args.gguf_repo)
    quants = gguf_quants(files)
    ram = memory_available_gb()
    ctx = args.max_model_len or 16384
    overhead = args.gpu_overhead_gb
    quant = choose_quant(quants, vram, ram, overhead, args.quant)
    shards, total = quants[quant]
    mm = None if args.no_vision else pick_mmproj(files)
    if mm is None and not args.no_vision:
        log("warning: no mmproj file in the repo; Qwen will not see screenshots")
    log(f"downloading {args.gguf_repo} {quant} ({total / GIB:.1f} GiB) to {MODELS_DIR}")
    local = [download_hf(args.gguf_repo, path, MODELS_DIR) for path in shards]
    mmproj = download_hf(args.gguf_repo, mm, MODELS_DIR) if mm else None
    if args.n_cpu_moe >= 0:
        n_cpu = args.n_cpu_moe
    else:
        try:
            blocks, experts, other = moe_layout(local)
            n_cpu = n_cpu_moe_for(experts, other, gpu_capacity_gb(vram, overhead))
            log(f"{blocks} layers; experts of the first {n_cpu} stay in CPU RAM ({ram:.1f} GB free)")
        except (OSError, ValueError, struct.error) as exc:
            n_cpu = 99
            log(f"could not read the GGUF layout ({exc}); keeping all experts in CPU RAM")
    return binary, local[0], mmproj, quant, n_cpu, ctx


def run_llamacpp(args: argparse.Namespace, api_key: str, vram: float) -> tuple[subprocess.Popen, str, int, int]:
    """Start llama-server, adding CPU offload and retrying on out-of-memory."""
    binary, model, mmproj, quant, n_cpu, ctx = prepare_llamacpp(args, vram)
    help_text = llama_help(binary)
    attempts = 0
    while True:
        attempts += 1
        proc = start_llama(llama_argv(binary, model, mmproj, args, ctx, n_cpu, help_text), api_key)
        try:
            wait_healthy(
                args.port, api_key, args.served_model_name, proc, args.start_timeout, LLAMA_LOG, "llama-server"
            )
            return proc, quant, n_cpu, ctx
        except SystemExit:
            _stop_pid(proc.pid, "llama-server")
            if attempts >= 5 or not OOM_RE.search(_tail(LLAMA_LOG, 200)):
                raise
            n_cpu += 6
            log(f"GPU ran out of memory; retrying with experts of {n_cpu} layers in CPU RAM")


def build_state(
    args: argparse.Namespace,
    api_key: str,
    max_len: int,
    base_url: str,
    gpu: str,
    vram: float,
    vllm_pid: int,
    tunnel_pid: int | None,
    *,
    backend: str = "vllm",
    extra: dict | None = None,
) -> dict:
    state = {
        "base_url": base_url,
        "api_key": api_key,
        "model": args.served_model_name,
        "served_model": args.model if backend == "vllm" else getattr(args, "gguf_repo", DEFAULT_GGUF_REPO),
        "backend": backend,
        "gpu": gpu,
        "vram_gb": round(vram, 1),
        "max_model_len": max_len,
        "tunnel_pid": tunnel_pid,
        "pid": os.getpid(),
        "ready_at": time.time(),
    }
    state["vllm_pid" if backend == "vllm" else "server_pid"] = vllm_pid
    state.update(extra or {})
    return state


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
    parser.add_argument(
        "--backend",
        choices=("auto", "vllm", "llamacpp"),
        default="auto",
        help="auto: vLLM on GPUs with --min-vram-gb or more, llama.cpp with CPU expert offload below (T4, L4)",
    )
    parser.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO, help="llama.cpp: Hugging Face GGUF repo")
    parser.add_argument("--quant", default="", help="llama.cpp: GGUF quant, e.g. Q4_K_M (default: best that fits)")
    parser.add_argument(
        "--n-cpu-moe", type=int, default=-1, help="llama.cpp: layers whose experts stay in CPU RAM (-1 = computed)"
    )
    parser.add_argument(
        "--gpu-overhead-gb",
        type=float,
        default=3.2,
        help="llama.cpp: GPU memory kept for the vision encoder, KV cache and buffers",
    )
    parser.add_argument("--llama-server", default="", help="llama.cpp: use this llama-server binary (skip the build)")
    parser.add_argument("--llamacpp-ref", default="", help="llama.cpp: git tag or branch to build (default: latest)")
    parser.add_argument("--no-vision", action="store_true", help="llama.cpp: skip the mmproj vision encoder")
    parser.add_argument("--stop", action="store_true", help="stop the model server and tunnel started here")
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

    backend = args.backend
    if backend == "auto":
        name, vram = gpu_info()
        backend = "llamacpp" if 0.0 < vram < args.min_vram_gb else "vllm"
    if backend == "vllm":
        name, vram = require_gpu(args.min_vram_gb)
    else:
        name, vram = require_gpu(8.0)
    log(f"GPU: {name} ({vram:.1f} GB); backend: {backend}")
    api_key = args.api_key.strip() or secrets.token_hex(24)
    extra: dict = {}
    if backend == "vllm":
        max_len = args.max_model_len or (16384 if vram < 70.0 else 32768)
        ensure_vllm()
        server = start_vllm(args, api_key, max_len)
        word = "vllm"
    else:
        server, quant, n_cpu, max_len = run_llamacpp(args, api_key, vram)
        word = "llama-server"
        extra = {"quant": quant, "n_cpu_moe": n_cpu}
    try:
        if backend == "vllm":
            wait_healthy(args.port, api_key, args.served_model_name, server, args.start_timeout)
        base_url, tunnel_pid = start_tunnel(args, api_key)
        if tunnel_pid is None:
            # A user-supplied tunnel is not checked by start_tunnel; test it before READY.
            wait_public(base_url, api_key)
    except BaseException:
        _stop_pid(server.pid, word)
        raise
    state = build_state(
        args, api_key, max_len, base_url, name, vram, server.pid, tunnel_pid, backend=backend, extra=extra
    )
    write_state(state)
    emit_ready(state)
    # A detached bootstrap exits now; vLLM and cloudflared stay in their own sessions.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
