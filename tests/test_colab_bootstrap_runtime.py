"""Offline runtime checks for the Colab Qwen3.5 bootstrap script.

Everything external (GPU query, HTTP, processes, clocks) is faked, so these
tests run fast on Linux, macOS and Windows without a GPU or network.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import sys
import types

import pytest

from freefall.colab import qwen35_bootstrap as boot


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeProc:
    def __init__(self, pid: int = 777, exit_code: int | None = None):
        self.pid = pid
        self.exit_code = exit_code
        self.polled = 0

    def poll(self):
        self.polled += 1
        return self.exit_code


def test_request_sends_bearer_and_handles_http_error(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=0):
        seen["url"] = req.full_url
        seen["auth"] = req.headers.get("Authorization")
        seen["timeout"] = timeout
        return FakeResponse(b'{"data":[{"id":"qwen"}]}')

    monkeypatch.setattr(boot.urllib.request, "urlopen", fake_urlopen)
    assert boot._request("http://127.0.0.1:8000/v1/models", api_key="secret", timeout=2.5) == (
        200,
        b'{"data":[{"id":"qwen"}]}',
    )
    assert seen == {
        "url": "http://127.0.0.1:8000/v1/models",
        "auth": "Bearer secret",
        "timeout": 2.5,
    }

    def deny(req, timeout=0):
        raise boot.urllib.error.HTTPError(req.full_url, 401, "unauthorized", None, io.BytesIO(b"denied"))

    monkeypatch.setattr(boot.urllib.request, "urlopen", deny)
    assert boot._request("http://127.0.0.1:8000/health") == (401, b"denied")


def test_json_ids_handles_bad_and_mixed_rows():
    assert boot._json_ids(b"not json") == []
    assert boot._json_ids(b"[]") == []
    assert boot._json_ids(b'{"data":[{"id":"a"},{"id":5},{"x":1},"skip"]}') == ["a", "5"]


def test_gpu_info_reads_nvidia_smi_and_falls_back(monkeypatch):
    monkeypatch.setattr(boot.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        boot.subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout="NVIDIA A100-SXM4-40GB, 40960\n"),
    )
    assert boot.gpu_info() == ("NVIDIA A100-SXM4-40GB", 40.0)

    # A failing nvidia-smi (or no nvidia-smi) falls back to torch, then "no GPU".
    monkeypatch.setattr(boot.shutil, "which", lambda name: None)
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "torch":
            raise ImportError("no torch in this test")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert boot.gpu_info() == ("no GPU", 0.0)

    monkeypatch.setattr(boot.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(boot.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    assert boot.gpu_info() == ("no GPU", 0.0)


def test_require_gpu_rejects_cpu_only(monkeypatch):
    monkeypatch.setattr(boot, "gpu_info", lambda: ("no GPU", 0.0))
    with pytest.raises(SystemExit) as err:
        boot.require_gpu()
    assert "No NVIDIA GPU" in str(err.value) and "A100" in str(err.value)


def test_state_helpers_tail_and_bad_state(tmp_path, monkeypatch, capsys):
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(boot, "STATE_PATH", state_path)
    state_path.write_text("not json", encoding="utf-8")
    assert boot.load_state() is None
    state_path.write_text('{"base_url": 5}', encoding="utf-8")
    assert boot.load_state() is None

    boot.write_state({"base_url": "https://x.test/v1", "api_key": "k"})
    assert boot.load_state() == {"base_url": "https://x.test/v1", "api_key": "k"}

    missing = tmp_path / "missing.log"
    assert boot._tail(missing) == ""
    log = tmp_path / "run.log"
    log.write_text("\n".join(f"line {i}" for i in range(30)), encoding="utf-8")
    tail = boot._tail(log, lines=3)
    assert tail == "line 27\nline 28\nline 29"


def test_alive_and_proc_matches_handle_os_errors(monkeypatch):
    monkeypatch.setattr(boot.os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    assert boot._alive(123) is False
    monkeypatch.setattr(boot.os, "kill", lambda pid, sig: (_ for _ in ()).throw(PermissionError()))
    assert boot._alive(123) is True
    monkeypatch.setattr(boot.os, "kill", lambda pid, sig: (_ for _ in ()).throw(OSError()))
    assert boot._alive(123) is False
    monkeypatch.setattr(boot.os, "kill", lambda pid, sig: None)
    assert boot._alive(123) is True

    monkeypatch.setattr(boot, "_alive", lambda pid: True)
    monkeypatch.setattr(boot.Path, "read_bytes", lambda self: b"python\x00vllm\x00serve\x00")
    assert boot._proc_matches(10, "vllm") is True
    assert boot._proc_matches(10, "cloudflared") is False
    assert boot._proc_matches(1, "vllm") is False
    monkeypatch.setattr(boot, "_alive", lambda pid: False)
    assert boot._proc_matches(10, "vllm") is False


def test_stop_pid_only_touches_matching_process_groups(monkeypatch):
    monkeypatch.setattr(boot, "signal", types.SimpleNamespace(SIGTERM=15, SIGKILL=9))
    monkeypatch.setattr(boot.Path, "read_bytes", lambda self: b"python\x00vllm\x00serve\x00")
    calls: list[tuple[str, int, int]] = []

    alive = [True, False]
    monkeypatch.setattr(boot, "_alive", lambda pid: alive.pop(0) if alive else False)
    monkeypatch.setattr(boot.os, "killpg", lambda pid, sig: calls.append(("pg", pid, sig)), raising=False)
    boot._stop_pid(123, "vllm")
    assert calls == [("pg", 123, 15)]

    # Invalid pid, dead pid, or a different command line: no signal.
    calls.clear()
    boot._stop_pid(1, "vllm")
    boot._stop_pid(0, "vllm")
    monkeypatch.setattr(boot, "_alive", lambda pid: True)
    boot._stop_pid(123, "cloudflared")
    assert calls == []

    # If the process group call fails, fall back to the single pid.
    monkeypatch.setattr(boot.os, "killpg", lambda pid, sig: (_ for _ in ()).throw(OSError()), raising=False)
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(boot.os, "kill", lambda pid, sig: kills.append((pid, sig)))
    alive = [True, False]
    monkeypatch.setattr(boot, "_alive", lambda pid: alive.pop(0) if alive else False)
    boot._stop_pid(55, "vllm")
    assert kills == [(55, 15)]


def test_stop_services_uses_state_and_pid_files(tmp_path, monkeypatch):
    state_path = tmp_path / "state.json"
    vllm_pid = tmp_path / "vllm.pid"
    tunnel_pid = tmp_path / "tunnel.pid"
    monkeypatch.setattr(boot, "STATE_PATH", state_path)
    monkeypatch.setattr(boot, "VLLM_PID", vllm_pid)
    monkeypatch.setattr(boot, "TUNNEL_PID", tunnel_pid)
    stopped: list[tuple[int, str]] = []
    monkeypatch.setattr(boot, "_stop_pid", lambda pid, word: stopped.append((pid, word)))
    state_path.write_text(
        json.dumps({"base_url": "https://x.test/v1", "api_key": "k", "vllm_pid": 10, "tunnel_pid": 20}),
        encoding="utf-8",
    )
    vllm_pid.write_text("40", encoding="utf-8")
    tunnel_pid.write_text("30", encoding="utf-8")

    assert boot.stop_services() is True
    assert stopped == [(20, "cloudflared"), (10, "vllm"), (30, "cloudflared"), (40, "vllm")]
    assert not state_path.exists() and not vllm_pid.exists() and not tunnel_pid.exists()
    assert boot.stop_services() is False


def test_wait_healthy_success_early_exit_and_timeout(monkeypatch):
    calls: list[str] = []

    def healthy_request(url, *, api_key="", timeout=10.0):
        calls.append(url)
        if url.endswith("/health"):
            return 200, b"ok"
        return 200, b'{"data":[{"id":"qwen3.5-35b-a3b"}]}'

    monkeypatch.setattr(boot, "_request", healthy_request)
    monkeypatch.setattr(boot.time, "sleep", lambda s: None)
    boot.wait_healthy(8000, "key", "qwen3.5-35b-a3b", None, 2.0)
    assert calls == ["http://127.0.0.1:8000/health", "http://127.0.0.1:8000/v1/models"]

    proc = FakeProc(exit_code=1)
    monkeypatch.setattr(boot, "_tail", lambda path, lines=25: "last vllm log")
    with pytest.raises(SystemExit) as err:
        boot.wait_healthy(8000, "key", "qwen3.5-35b-a3b", proc, 2.0)
    assert "vLLM stopped before the model was ready" in str(err.value) and "last vllm log" in str(err.value)

    ticks = iter([0.0, 0.0, 100.0])
    monkeypatch.setattr(boot.time, "monotonic", lambda: next(ticks, 100.0))
    monkeypatch.setattr(boot, "_request", lambda *a, **k: (503, b""))
    with pytest.raises(SystemExit, match="did not become ready"):
        boot.wait_healthy(8000, "key", "qwen3.5-35b-a3b", None, 1.0)


def test_wait_public_returns_and_times_out(monkeypatch):
    responses = iter([(503, b""), (200, b'{"data":[{"id":"m"}]}')])
    monkeypatch.setattr(boot, "_request", lambda *a, **k: next(responses))
    monkeypatch.setattr(boot.time, "sleep", lambda s: None)
    monkeypatch.setattr(boot.time, "monotonic", lambda: 0.0)
    boot.wait_public("https://tunnel.example/v1", "key", timeout_s=1.0)

    ticks = iter([0.0, 200.0])
    monkeypatch.setattr(boot.time, "monotonic", lambda: next(ticks, 200.0))
    monkeypatch.setattr(boot, "_request", lambda *a, **k: (503, b""))
    with pytest.raises(SystemExit) as err:
        boot.wait_public("https://tunnel.example/v1", "key", timeout_s=1.0)
    assert "did not answer /models" in str(err.value)


def test_normalize_tunnel_url_edge_cases():
    credentials = "https://" + "user" + chr(64) + "tunnel.example"
    cases = [
        ("", "--tunnel-url must be a single URL"),
        ("https://tunnel.example/a b", "--tunnel-url must be a single URL"),
        ("https://tunnel.example:bad", "--tunnel-url is not a valid URL"),
        (credentials, "must not contain credentials"),
        ("https://tunnel.example/v1?x=1", "query string or fragment"),
        ("https://tunnel.example/v1#frag", "query string or fragment"),
        ("http://tunnel.example", "must use https://"),
    ]
    for value, message in cases:
        with pytest.raises(SystemExit, match=message):
            boot.normalize_tunnel_url(value)
    assert boot.normalize_tunnel_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert boot.normalize_tunnel_url("https://tunnel.example") == "https://tunnel.example/v1"
    assert boot.normalize_tunnel_url("https://tunnel.example/v1/") == "https://tunnel.example/v1"


def test_ensure_cloudflared_finds_existing_and_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(boot.shutil, "which", lambda name: "/usr/bin/cloudflared")
    assert boot.ensure_cloudflared() == "/usr/bin/cloudflared"

    target = tmp_path / "cloudflared"
    monkeypatch.setattr(boot, "CLOUDFLARED_BIN", target)
    monkeypatch.setattr(boot.shutil, "which", lambda name: None)
    target.write_bytes(b"existing")
    monkeypatch.setattr(boot.os, "access", lambda path, mode: True)
    assert boot.ensure_cloudflared() == str(target)

    downloaded = tmp_path / "downloaded" / "cloudflared"
    downloaded.parent.mkdir()
    monkeypatch.setattr(boot, "CLOUDFLARED_BIN", downloaded)
    monkeypatch.setattr(boot.os, "access", lambda path, mode: False)
    monkeypatch.setattr(boot.urllib.request, "urlopen", lambda req, timeout=0: FakeResponse(b"#!/bin/sh\n"))
    assert boot.ensure_cloudflared() == str(downloaded)
    assert downloaded.read_bytes() == b"#!/bin/sh\n"

    failed = tmp_path / "failed" / "cloudflared"
    failed.parent.mkdir()
    monkeypatch.setattr(boot, "CLOUDFLARED_BIN", failed)
    monkeypatch.setattr(
        boot.urllib.request,
        "urlopen",
        lambda req, timeout=0: (_ for _ in ()).throw(OSError("offline")),
    )
    with pytest.raises(SystemExit, match="Could not download cloudflared"):
        boot.ensure_cloudflared()


def test_start_tunnel_cloudflared_success_and_cleanup(tmp_path, monkeypatch):
    log_path = tmp_path / "tunnel.log"
    pid_path = tmp_path / "tunnel.pid"
    monkeypatch.setattr(boot, "TUNNEL_LOG", log_path)
    monkeypatch.setattr(boot, "TUNNEL_PID", pid_path)
    monkeypatch.setattr(boot, "ensure_cloudflared", lambda: "/content/cloudflared")
    spawned = []
    proc = FakeProc(pid=777)

    def fake_popen(argv, **kwargs):
        spawned.append((argv, kwargs))
        return proc

    monkeypatch.setattr(boot.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(boot, "_tail", lambda path, lines=25: "INF https://abc.trycloudflare.com ready")
    monkeypatch.setattr(boot, "_request", lambda *a, **k: (200, b'{"data":[{"id":"qwen"}]}'))
    monkeypatch.setattr(boot.time, "sleep", lambda s: None)
    monkeypatch.setattr(boot.time, "monotonic", lambda: 0.0)
    args = types.SimpleNamespace(tunnel_url="", port=8000)
    assert boot.start_tunnel(args, "key") == ("https://abc.trycloudflare.com/v1", 777)
    assert spawned[0][0] == ["/content/cloudflared", "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate"]
    assert pid_path.read_text(encoding="utf-8") == "777"

    # cloudflared exits immediately.
    early = FakeProc(pid=778, exit_code=1)
    monkeypatch.setattr(boot.subprocess, "Popen", lambda argv, **kwargs: early)
    stopped: list[tuple[int, str]] = []
    monkeypatch.setattr(boot, "_stop_pid", lambda pid, word: stopped.append((pid, word)))
    with pytest.raises(SystemExit, match="cloudflared stopped early"):
        boot.start_tunnel(args, "key")
    assert stopped == [(778, "cloudflared")] and not pid_path.exists()

    # It runs but never prints a tunnel URL before the deadline.
    slow = FakeProc(pid=779)
    monkeypatch.setattr(boot.subprocess, "Popen", lambda argv, **kwargs: slow)
    ticks = iter([0.0, 200.0])
    monkeypatch.setattr(boot.time, "monotonic", lambda: next(ticks, 200.0))
    monkeypatch.setattr(boot, "_tail", lambda path, lines=25: "still starting")
    stopped.clear()
    with pytest.raises(SystemExit, match="did not print a trycloudflare.com URL"):
        boot.start_tunnel(args, "key")
    assert stopped == [(779, "cloudflared")]

    # Popen itself fails.
    monkeypatch.setattr(boot.subprocess, "Popen", lambda argv, **kwargs: (_ for _ in ()).throw(OSError("no exec")))
    with pytest.raises(SystemExit, match="Could not start cloudflared"):
        boot.start_tunnel(args, "key")


def test_build_state_fields():
    args = types.SimpleNamespace(served_model_name="qwen3.5-35b-a3b", model="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")
    state = boot.build_state(args, "key", 16384, "https://x.test/v1", "NVIDIA A100", 40.04, 10, 20)
    assert state["base_url"] == "https://x.test/v1"
    assert state["api_key"] == "key" and state["model"] == "qwen3.5-35b-a3b"
    assert state["served_model"].startswith("Qwen/") and state["backend"] == "vllm"
    assert state["gpu"] == "NVIDIA A100" and state["vram_gb"] == 40.0
    assert state["max_model_len"] == 16384 and state["vllm_pid"] == 10 and state["tunnel_pid"] == 20
    assert isinstance(state["ready_at"], float)


def test_main_status_stop_existing_and_full_start(tmp_path, monkeypatch, capsys):
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(boot, "STATE_PATH", state_path)
    monkeypatch.setattr(boot, "VLLM_PID", tmp_path / "vllm.pid")
    monkeypatch.setattr(boot, "TUNNEL_PID", tmp_path / "tunnel.pid")

    assert boot.main(["--status"]) == 1
    assert "FREEFALL_COLAB_PENDING" in capsys.readouterr().out

    boot.write_state({"base_url": "https://x.test/v1", "api_key": "k"})
    assert boot.main(["--status"]) == 0
    ready_line = capsys.readouterr().out.strip()
    assert ready_line.startswith("FREEFALL_COLAB_READY ")
    assert json.loads(ready_line.split(" ", 1)[1])["base_url"] == "https://x.test/v1"

    stop_calls = []
    monkeypatch.setattr(boot, "stop_services", lambda: stop_calls.append(True) or True)
    assert boot.main(["--stop"]) == 0
    assert "FREEFALL_COLAB_STOPPED" in capsys.readouterr().out and stop_calls

    # Already serving state prints READY and does not start a second copy.
    existing = {"base_url": "https://existing.test/v1", "api_key": "k"}
    monkeypatch.setattr(boot, "load_state", lambda: existing)
    monkeypatch.setattr(boot, "state_services_alive", lambda state: True)
    monkeypatch.setattr(boot, "require_gpu", lambda *a: (_ for _ in ()).throw(AssertionError("must not start")))
    assert boot.main([]) == 0
    assert json.loads(capsys.readouterr().out.strip().split(" ", 1)[1])["base_url"] == "https://existing.test/v1"

    # Full start path with fakes: writes state and prints READY JSON.
    monkeypatch.setattr(boot, "load_state", lambda: None)
    monkeypatch.setattr(boot, "require_gpu", lambda min_vram: ("NVIDIA A100-SXM4-80GB", 80.0))
    started = {}

    def fake_start_vllm(args, api_key, max_len):
        started.update(api_key=api_key, max_len=max_len)
        return FakeProc(pid=4321)

    monkeypatch.setattr(boot, "start_vllm", fake_start_vllm)
    healthy = []
    monkeypatch.setattr(boot, "wait_healthy", lambda *a: healthy.append(a[2]))
    monkeypatch.setattr(boot, "wait_public", lambda base, key: None)
    code = boot.main(
        [
            "--port",
            "8001",
            "--api-key",
            "test-api-key",
            "--tunnel-url",
            "https://tunnel.example",
        ]
    )
    assert code == 0
    assert started == {"api_key": "test-api-key", "max_len": 32768}
    assert healthy == ["qwen3.5-35b-a3b"]
    out = capsys.readouterr().out
    ready_lines = [line for line in out.splitlines() if line.startswith(boot.MARKER + " ")]
    payload = json.loads(ready_lines[-1].split(" ", 1)[1])
    assert payload["base_url"] == "https://tunnel.example/v1" and payload["api_key"] == "test-api-key"
    assert payload["gpu"] == "NVIDIA A100-SXM4-80GB" and payload["vllm_pid"] == 4321
    assert payload["tunnel_pid"] is None and payload["max_model_len"] == 32768
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["base_url"] == payload["base_url"] and saved["api_key"] == "test-api-key"


def test_main_cleans_up_vllm_and_stale_state(tmp_path, monkeypatch):
    monkeypatch.setattr(boot, "STATE_PATH", tmp_path / "state.json")
    stopped: list[tuple[int, str]] = []
    monkeypatch.setattr(boot, "_stop_pid", lambda pid, word: stopped.append((pid, word)))
    monkeypatch.setattr(boot, "load_state", lambda: None)
    monkeypatch.setattr(boot, "require_gpu", lambda min_vram: ("NVIDIA A100", 40.0))
    monkeypatch.setattr(boot, "start_vllm", lambda args, key, max_len: FakeProc(pid=99))
    monkeypatch.setattr(boot, "wait_healthy", lambda *a: (_ for _ in ()).throw(RuntimeError("not healthy")))
    with pytest.raises(RuntimeError, match="not healthy"):
        boot.main([])
    assert stopped == [(99, "vllm")]

    stale_calls = []
    monkeypatch.setattr(boot, "load_state", lambda: {"base_url": "https://old.test/v1"})
    monkeypatch.setattr(boot, "state_services_alive", lambda state: False)
    monkeypatch.setattr(boot, "stop_services", lambda: stale_calls.append(True) or False)
    monkeypatch.setattr(boot, "require_gpu", lambda min_vram: (_ for _ in ()).throw(SystemExit("gpu check")))
    with pytest.raises(SystemExit, match="gpu check"):
        boot.main([])
    assert stale_calls


def test_script_metadata_works_when_frozen():
    # Colab-only helpers that must stay importable on any OS.
    assert boot.DEFAULT_SERVED_NAME == "qwen3.5-35b-a3b"
    assert boot.MIN_VRAM_GB >= 30.0
    assert "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4" in boot.DEFAULT_HF_MODEL
    assert sys.version_info >= (3, 10)
    assert os.name in ("posix", "nt")
