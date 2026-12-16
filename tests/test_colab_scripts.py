"""Static and offline checks for the Colab bootstrap script and notebook."""

from __future__ import annotations

import json
import py_compile
import types
from pathlib import Path

import pytest

from freefall.colab import qwen35_bootstrap as boot
from freefall.colab.notebook import build_notebook, write_notebook

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "colab" / "qwen35_bootstrap.py"
NOTEBOOK = ROOT / "scripts" / "colab" / "Freefall_Qwen35_Colab.ipynb"
PACKAGED = ROOT / "src" / "freefall" / "colab" / "qwen35_bootstrap.py"


def test_bootstrap_copies_match_and_compile():
    text_script = SCRIPT.read_text(encoding="utf-8")
    assert text_script == PACKAGED.read_text(encoding="utf-8")
    py_compile.compile(str(SCRIPT), doraise=True)
    compile(text_script, str(SCRIPT), "exec")
    for needle in (
        "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--limit-mm-per-prompt",
        "--quantization",
        "moe_wna16",
        "--api-key",
        "VLLM_API_KEY",
        "cloudflared",
        "trycloudflare",
        "FREEFALL_COLAB_READY",
        "--stop",
        "--status",
        "--max-model-len",
        "--tunnel-url",
        "T4",
        "L4",
        "A100",
    ):
        assert needle in text_script, needle


def test_bootstrap_help_runs_without_gpu(monkeypatch, capsys):
    with pytest.raises(SystemExit) as err:
        boot.main(["--help"])
    assert err.value.code == 0
    assert "--max-model-len" in capsys.readouterr().out


def test_t4_and_l4_are_refused_with_plain_advice(monkeypatch):
    monkeypatch.setattr(boot, "gpu_info", lambda: ("Tesla T4", 15.0))
    with pytest.raises(SystemExit) as err:
        boot.require_gpu()
    msg = str(err.value)
    assert "Tesla T4" in msg and "L4" in msg and "A100" in msg
    monkeypatch.setattr(boot, "gpu_info", lambda: ("NVIDIA L4", 22.5))
    with pytest.raises(SystemExit, match="A100"):
        boot.require_gpu()
    monkeypatch.setattr(boot, "gpu_info", lambda: ("NVIDIA A100-SXM4-40GB", 40.0))
    assert boot.require_gpu() == ("NVIDIA A100-SXM4-40GB", 40.0)


def test_vllm_argv_is_locked_down_and_serves_qwen(monkeypatch, tmp_path):
    args = types.SimpleNamespace(
        model=boot.DEFAULT_HF_MODEL,
        port=8000,
        served_model_name="qwen3.5-35b-a3b",
        gpu_memory_utilization=0.92,
    )
    argv = boot.vllm_argv(args, "secret-key", 16384)
    assert argv[:3] == [boot.sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    assert argv[argv.index("--host") + 1] == "127.0.0.1"  # never exposed directly on 0.0.0.0
    assert "--api-key" not in argv and "secret-key" not in argv  # key travels in VLLM_API_KEY
    assert argv[argv.index("--max-model-len") + 1] == "16384"
    assert argv[argv.index("--limit-mm-per-prompt") + 1] == '{"image": 4, "video": 0}'
    assert "--trust-remote-code" in argv and "--enable-auto-tool-choice" in argv

    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured.update(kwargs)
        return types.SimpleNamespace(pid=123)

    monkeypatch.setattr(boot.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(boot, "VLLM_LOG", tmp_path / "vllm.log")
    monkeypatch.setattr(boot, "VLLM_PID", tmp_path / "vllm.pid")
    assert boot.start_vllm(args, "secret-key", 16384).pid == 123
    assert (tmp_path / "vllm.pid").read_text(encoding="utf-8") == "123"
    assert captured["env"]["VLLM_API_KEY"] == "secret-key" and "secret-key" not in captured["cmd"]


def test_user_supplied_tunnel_url_normalized(monkeypatch):
    args = types.SimpleNamespace(tunnel_url="https://my-tunnel.example/", port=8000)
    base, pid = boot.start_tunnel(args, "key")
    assert base == "https://my-tunnel.example/v1" and pid is None
    args = types.SimpleNamespace(tunnel_url="https://my-tunnel.example/v1/", port=8000)
    assert boot.start_tunnel(args, "key")[0] == "https://my-tunnel.example/v1"
    credentials_url = "https://user:pw" + chr(64) + "tunnel.example"
    for bad in ("http://evil.example", "http://127.0.0.1.evil.example", credentials_url):
        args = types.SimpleNamespace(tunnel_url=bad, port=8000)
        with pytest.raises(SystemExit):
            boot.start_tunnel(args, "key")
    args = types.SimpleNamespace(tunnel_url="http://127.0.0.1:8000", port=8000)
    assert boot.start_tunnel(args, "key") == ("http://127.0.0.1:8000/v1", None)


def test_state_round_trip_and_ready_marker(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(boot, "STATE_PATH", tmp_path / "state.json")
    state = {"base_url": "https://x.trycloudflare.com/v1", "api_key": "k", "model": "qwen3.5-35b-a3b"}
    boot.write_state(state)
    assert boot.load_state() == state
    boot.emit_ready(state)
    line = capsys.readouterr().out.strip()
    assert line.startswith(boot.MARKER + " ")
    assert json.loads(line.split(" ", 1)[1]) == state


def test_existing_state_requires_live_vllm_and_tunnel(monkeypatch):
    state = {"vllm_pid": 10, "tunnel_pid": 11}
    monkeypatch.setattr(boot, "_proc_matches", lambda pid, word: pid in (10, 11) and word in ("vllm", "cloudflared"))
    assert boot.state_services_alive(state) is True
    assert boot.state_services_alive({"vllm_pid": 10, "tunnel_pid": 12}) is False
    monkeypatch.setattr(boot, "_proc_matches", lambda pid, word: False)
    assert boot.state_services_alive(state) is False
    assert boot.state_services_alive({"pid": 999}) is False  # old state used bootstrap pid


def test_committed_notebook_is_valid_and_reproducible(tmp_path):
    data = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert data["cells"] == build_notebook()["cells"]
    text = json.dumps(data)
    assert "vllm>=0.17.0" in text and "%%writefile /content/qwen35_bootstrap.py" in text
    assert "python /content/qwen35_bootstrap.py" in text and "L4" in text and "T4" in text and "A100" in text
    out = write_notebook(tmp_path / "nested" / "nb.ipynb")
    assert json.loads(out.read_text(encoding="utf-8"))["nbformat"] == 4
