"""llama.cpp backend of the Colab bootstrap: quant choice, GGUF layout, offload, start."""

import json
import struct
import types

import pytest

from freefall.colab import qwen35_bootstrap as boot

GIB = 1024**3


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, tensors, block_count, alignment=32):
    """A minimal GGUF v3 file: metadata + tensor infos + zero data."""
    kv = [
        (_s("general.architecture") + struct.pack("<I", 8) + _s("qwen35moe")),
        (_s("qwen35moe.block_count") + struct.pack("<I", 4) + struct.pack("<I", block_count)),
        (_s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", alignment)),
        # An array that must be skipped (like the vocabulary scores).
        (_s("tokenizer.ggml.scores") + struct.pack("<I", 9) + struct.pack("<IQ", 6, 3) + struct.pack("<3f", 1, 2, 3)),
        # A string array, skipped item by item.
        (_s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2) + _s("a") + _s("bc")),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv)
    offset = 0
    infos = b""
    for name, nbytes in tensors:
        infos += _s(name) + struct.pack("<I", 1) + struct.pack("<Q", nbytes) + struct.pack("<I", 0)
        infos += struct.pack("<Q", offset)
        offset += nbytes
    body = header + infos
    body += b"\0" * ((-len(body)) % alignment)
    path.write_bytes(body + b"\0" * offset)


def test_gguf_layout_and_offload(tmp_path):
    tensors = [("token_embd.weight", 1000)]
    for i in range(4):
        tensors += [(f"blk.{i}.attn_q.weight", 100), (f"blk.{i}.ffn_up_exps.weight", 3000 + i)]
        tensors += [(f"blk.{i}.ffn_down_exps.weight", 2000)]
    path = tmp_path / "m.gguf"
    write_gguf(path, tensors, 4)
    meta, sizes = boot.gguf_tensor_bytes(path)
    assert meta["qwen35moe.block_count"] == 4 and meta["general.architecture"] == "qwen35moe"
    assert sizes["blk.2.ffn_up_exps.weight"] == 3002 and sizes["token_embd.weight"] == 1000
    blocks, experts, other = boot.moe_layout([path])
    assert blocks == 4 and experts == [5000, 5001, 5002, 5003] and other == 1400
    # Capacity in GiB: express a budget of other + two layers of experts.
    cap = (other + 5002 + 5003) / GIB
    assert boot.n_cpu_moe_for(experts, other, cap) == 2
    assert boot.n_cpu_moe_for(experts, other, 1.0) == 0
    assert boot.n_cpu_moe_for(experts, other, 0.0) == 4


def test_gguf_rejects_other_files(tmp_path):
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"NOPE")
    with pytest.raises(ValueError):
        boot.gguf_tensor_bytes(bad)


FILES = [
    ("Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf", int(19.2 * GIB)),
    ("Qwen3.5-35B-A3B-Q4_K_M.gguf", int(21.2 * GIB)),
    ("Qwen3.5-35B-A3B-Q3_K_M.gguf", int(16.8 * GIB)),
    ("Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf", int(12.9 * GIB)),
    ("Q8_0/Qwen3.5-35B-A3B-Q8_0-00001-of-00002.gguf", int(18.5 * GIB)),
    ("Q8_0/Qwen3.5-35B-A3B-Q8_0-00002-of-00002.gguf", int(18.5 * GIB)),
    ("mmproj-BF16.gguf", int(0.9 * GIB)),
    ("mmproj-F16.gguf", int(0.9 * GIB)),
    ("README.md", 10),
]


def test_quants_group_shards_and_skip_mmproj():
    q = boot.gguf_quants(FILES)
    assert set(q) == {"UD-Q4_K_XL", "Q4_K_M", "Q3_K_M", "UD-Q2_K_XL", "Q8_0"}
    assert q["Q8_0"][0] == sorted(p for p, _ in FILES if "Q8_0" in p)
    assert q["Q8_0"][1] == int(18.5 * GIB) * 2
    assert boot.pick_mmproj(FILES) == "mmproj-F16.gguf"
    assert boot.pick_mmproj([("README.md", 1)]) is None


@pytest.mark.parametrize(
    "vram,ram,want",
    [
        (80.0, 80.0, "Q8_0"),  # fits entirely on an A100 80 GB
        (22.5, 50.0, "UD-Q4_K_XL"),  # L4 High-RAM: small offload of a Q4
        (15.0, 50.0, "UD-Q4_K_XL"),  # T4 High-RAM: under half on CPU
        (15.0, 11.0, "Q3_K_M"),  # free T4: Q4 offload would not fit in RAM
    ],
)
def test_choose_quant_for_colab_gpus(vram, ram, want):
    assert boot.choose_quant(boot.gguf_quants(FILES), vram, ram, 3.2) == want


def test_choose_quant_override_and_impossible():
    q = boot.gguf_quants(FILES)
    assert boot.choose_quant(q, 15.0, 11.0, 3.2, "q4_k_m") == "Q4_K_M"
    with pytest.raises(SystemExit, match="not in this repo"):
        boot.choose_quant(q, 15.0, 11.0, 3.2, "Q5_K_M")
    with pytest.raises(SystemExit, match="Not enough memory"):
        boot.choose_quant(q, 4.0, 2.0, 3.2)
    with pytest.raises(SystemExit, match="no known GGUF quant"):
        boot.choose_quant({}, 15.0, 11.0, 3.2)


def test_llama_argv_keeps_key_off_the_command_line(tmp_path):
    args = types.SimpleNamespace(port=8000, served_model_name="qwen3.5-35b-a3b")
    argv = boot.llama_argv("/bin/llama-server", tmp_path / "m.gguf", tmp_path / "mm.gguf", args, 16384, 21)
    assert argv[0] == "/bin/llama-server"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--n-cpu-moe") + 1] == "21"
    assert argv[argv.index("--mmproj") + 1].endswith("mm.gguf")
    assert argv[argv.index("--alias") + 1] == "qwen3.5-35b-a3b"
    assert "--api-key" not in argv and argv[argv.index("--api-key-file") + 1] == str(boot.KEY_FILE)
    assert "--jinja" in argv
    no_vision = boot.llama_argv("/bin/llama-server", tmp_path / "m.gguf", None, args, 8192, 0)
    assert "--mmproj" not in no_vision
    # Unknown builds get no loading flag at all; only flags --help lists are used.
    assert "--load-mode" not in argv and "--no-mmap" not in argv


def test_llama_argv_turns_off_mmap_only_when_experts_are_offloaded(tmp_path):
    args = types.SimpleNamespace(port=8000, served_model_name="q")
    new = "  -lm, --load-mode MODE   model loading mode"
    old = "  --no-mmap   do not memory-map model"
    argv = boot.llama_argv("/x", tmp_path / "m.gguf", None, args, 4096, 8, new)
    assert argv[argv.index("--load-mode") + 1] == "none"
    assert "--no-mmap" in boot.llama_argv("/x", tmp_path / "m.gguf", None, args, 4096, 8, old)
    on_gpu = boot.llama_argv("/x", tmp_path / "m.gguf", None, args, 4096, 0, new)
    assert "--load-mode" not in on_gpu


def test_llama_help_is_empty_when_the_binary_cannot_run(tmp_path, monkeypatch):
    assert boot.llama_help(str(tmp_path / "missing")) == ""
    monkeypatch.setattr(
        boot.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="usage --load-mode", stderr="")
    )
    assert "--load-mode" in boot.llama_help("/x")


def test_cuda_arch_from_nvidia_smi_and_name(monkeypatch):
    monkeypatch.setattr(boot.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(boot.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="8.9\n"))
    assert boot.cuda_arch() == "89"
    monkeypatch.setattr(boot.shutil, "which", lambda name: None)
    monkeypatch.setattr(boot, "gpu_info", lambda: ("Tesla T4", 15.0))
    assert boot.cuda_arch() == "75"


def test_memory_available_reads_meminfo(monkeypatch, tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 13000000 kB\nMemAvailable: 10485760 kB\n")
    real = boot.Path

    monkeypatch.setattr(boot, "Path", lambda p: real(meminfo) if p == "/proc/meminfo" else real(p))
    assert boot.memory_available_gb() == pytest.approx(10.0)


def test_hf_tree_parses_lfs_sizes(monkeypatch):
    rows = [
        {"type": "file", "path": "a-Q4_K_M.gguf", "size": 1, "lfs": {"size": 5 * GIB}},
        {"type": "directory", "path": "Q8_0"},
        {"type": "file", "path": "README.md", "size": 7},
    ]

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            return json.dumps(rows).encode()

    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        return Resp()

    monkeypatch.setattr(boot.urllib.request, "urlopen", fake_urlopen)
    assert boot.hf_tree("unsloth/Qwen3.5-35B-A3B-GGUF") == [("a-Q4_K_M.gguf", 5 * GIB), ("README.md", 7)]
    assert seen["url"].endswith("/api/models/unsloth/Qwen3.5-35B-A3B-GGUF/tree/main?recursive=true")


def test_run_llamacpp_retries_with_more_offload_on_oom(monkeypatch, tmp_path):
    monkeypatch.setattr(boot, "LLAMA_LOG", tmp_path / "server.log")
    monkeypatch.setattr(boot, "KEY_FILE", tmp_path / "key")
    monkeypatch.setattr(boot, "SERVER_PID", tmp_path / "pid")
    monkeypatch.setattr(
        boot, "prepare_llamacpp", lambda args, vram: ("/bin/ls", tmp_path / "m.gguf", None, "Q4_K_M", 10, 16384)
    )
    started, stopped = [], []

    def fake_start(argv, key):
        started.append(int(argv[argv.index("--n-cpu-moe") + 1]))
        (tmp_path / "server.log").write_text("CUDA error: out of memory" if len(started) < 3 else "ok")
        return types.SimpleNamespace(pid=100 + len(started))

    def fake_wait(*a, **k):
        if len(started) < 3:
            raise SystemExit("llama-server stopped")

    monkeypatch.setattr(boot, "start_llama", fake_start)
    monkeypatch.setattr(boot, "wait_healthy", fake_wait)
    monkeypatch.setattr(boot, "_stop_pid", lambda pid, word: stopped.append((pid, word)))
    args = types.SimpleNamespace(port=8000, served_model_name="q", start_timeout=5)
    proc, quant, n_cpu, ctx = boot.run_llamacpp(args, "key", 15.0)
    assert started == [10, 16, 22] and n_cpu == 22 and quant == "Q4_K_M" and proc.pid == 103
    assert stopped == [(101, "llama-server"), (102, "llama-server")]


def test_run_llamacpp_does_not_retry_other_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(boot, "LLAMA_LOG", tmp_path / "server.log")
    monkeypatch.setattr(boot, "prepare_llamacpp", lambda args, vram: ("/x", tmp_path / "m", None, "Q4_K_M", 0, 8192))
    monkeypatch.setattr(boot, "start_llama", lambda argv, key: types.SimpleNamespace(pid=7))
    (tmp_path / "server.log").write_text("error: unknown model architecture")
    monkeypatch.setattr(boot, "wait_healthy", lambda *a, **k: (_ for _ in ()).throw(SystemExit("stopped")))
    monkeypatch.setattr(boot, "_stop_pid", lambda pid, word: None)
    args = types.SimpleNamespace(port=8000, served_model_name="q", start_timeout=5)
    with pytest.raises(SystemExit, match="stopped"):
        boot.run_llamacpp(args, "key", 15.0)


def test_start_llama_writes_private_key_file(monkeypatch, tmp_path):
    monkeypatch.setattr(boot, "LLAMA_LOG", tmp_path / "server.log")
    monkeypatch.setattr(boot, "KEY_FILE", tmp_path / "key")
    monkeypatch.setattr(boot, "SERVER_PID", tmp_path / "pid")
    seen = {}
    monkeypatch.setattr(
        boot.subprocess, "Popen", lambda argv, **k: seen.update(argv=argv) or types.SimpleNamespace(pid=55)
    )
    assert boot.start_llama(["/bin/llama-server", "-m", "x"], "sekret").pid == 55
    assert (tmp_path / "key").read_text().strip() == "sekret"
    if boot.os.name == "posix":  # the bootstrap runs in Linux Colab; Windows has no 0600
        assert oct((tmp_path / "key").stat().st_mode & 0o777) == "0o600"
    assert "sekret" not in " ".join(seen["argv"])
    assert (tmp_path / "pid").read_text() == "55"


def test_main_auto_picks_llamacpp_on_a_t4(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(boot, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(boot, "load_state", lambda: None)
    monkeypatch.setattr(boot, "gpu_info", lambda: ("Tesla T4", 15.0))
    monkeypatch.setattr(boot, "ensure_vllm", lambda: (_ for _ in ()).throw(AssertionError("no vLLM on a T4")))
    monkeypatch.setattr(
        boot, "run_llamacpp", lambda args, key, vram: (types.SimpleNamespace(pid=77), "Q3_K_M", 18, 16384)
    )
    monkeypatch.setattr(boot, "wait_public", lambda base, key: None)
    assert boot.main(["--api-key", "k", "--tunnel-url", "https://t.example"]) == 0
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith(boot.MARKER)][-1]
    state = json.loads(line.split(" ", 1)[1])
    assert state["backend"] == "llamacpp" and state["server_pid"] == 77 and "vllm_pid" not in state
    assert state["quant"] == "Q3_K_M" and state["n_cpu_moe"] == 18 and state["gpu"] == "Tesla T4"
    assert state["served_model"] == boot.DEFAULT_GGUF_REPO


def test_state_alive_and_stop_cover_llama_server(monkeypatch, tmp_path):
    monkeypatch.setattr(boot, "_proc_matches", lambda pid, word: (pid, word) == (5, "llama-server"))
    assert boot.state_services_alive({"server_pid": 5, "tunnel_pid": None}) is True
    assert boot.state_services_alive({"server_pid": 6}) is False
    assert boot.state_services_alive({}) is False
    monkeypatch.setattr(boot, "STATE_PATH", tmp_path / "state.json")
    for name in ("VLLM_PID", "TUNNEL_PID", "SERVER_PID", "KEY_FILE"):
        monkeypatch.setattr(boot, name, tmp_path / name)
    boot.write_state({"base_url": "https://x/v1", "server_pid": 5})
    (tmp_path / "KEY_FILE").write_text("k")
    stopped = []
    monkeypatch.setattr(boot, "_stop_pid", lambda pid, word: stopped.append((pid, word)))
    assert boot.stop_services() is True
    assert stopped == [(5, "llama-server")] and not (tmp_path / "KEY_FILE").exists()


def test_ensure_vllm_installs_only_in_colab(monkeypatch):
    calls = []
    monkeypatch.setattr(boot, "_pip_install", lambda *p: calls.append(p))
    monkeypatch.setattr(boot.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(boot, "in_colab", lambda: False)
    boot.ensure_vllm()
    assert calls == []
    monkeypatch.setattr(boot, "in_colab", lambda: True)
    boot.ensure_vllm()
    assert calls == [("vllm>=0.17.0",)]
