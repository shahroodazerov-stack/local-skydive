import pytest

from freefall.setup import ensure_speech_model as real_ensure_speech_model
import tomllib

from freefall import setup as st
from freefall.cli import main


@pytest.fixture(autouse=True)
def _no_microphone_setup(monkeypatch):
    # Setup turns on listening by default; these tests never download a model.
    monkeypatch.setattr(st, "ensure_speech_model", lambda args, out: None)
    monkeypatch.setattr(st, "check_listen", lambda cfg, out: True)


def test_set_top_level_replaces_in_place_and_keeps_tables():
    old = '# my config\nprovider = "openai:x"  # old\nfps = 4.0\n\n[base_urls]\ncolab = "https://a/v1"\n'
    new = st.set_top_level(old, {"provider": "colab:qwen3.5-35b-a3b", "gemini_link": True})
    data = tomllib.loads(new)
    assert data["provider"] == "colab:qwen3.5-35b-a3b" and data["gemini_link"] is True
    assert data["fps"] == 4.0 and data["base_urls"] == {"colab": "https://a/v1"}
    assert new.startswith("# my config\nprovider = ")
    # The new key sits before the table, so it stays top-level.
    assert new.index("gemini_link") < new.index("[base_urls]")
    # A key that only exists inside a table is not touched.
    again = st.set_top_level(new, {"colab": "x"})
    assert tomllib.loads(again)["base_urls"]["colab"] == "https://a/v1" and tomllib.loads(again)["colab"] == "x"


def test_set_top_level_on_empty_and_escaping():
    out = st.set_top_level("", {"gemini_link_wake": 'jarvis, "hal"', "max_edge": 1024})
    assert tomllib.loads(out) == {"gemini_link_wake": 'jarvis, "hal"', "max_edge": 1024}


def test_setup_writes_config_and_reports_missing_pieces(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(st, "check_colab", lambda out: bool(out("  [!!] Colab Qwen: missing")))
    monkeypatch.setattr(st, "check_gemini", lambda out: True)
    cfg = tmp_path / "c.toml"
    cfg.write_text("fps = 2.0\n", encoding="utf-8")
    assert main(["setup", "--config", str(cfg), "--wake", "jarvis"]) == 1
    data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    assert data == {
        "fps": 2.0,
        "provider": "colab:qwen3.5-35b-a3b",
        "max_edge": 1024,
        "decider": "local",
        "gemini_link": True,
        "gemini_link_wake": "jarvis",
        "gemini_link_listen": True,
    }
    out = capsys.readouterr().out
    assert "Colab Qwen: missing" in out and "gemini-link prime" in out


def test_setup_check_only_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "check_colab", lambda out: True)
    monkeypatch.setattr(st, "check_gemini", lambda out: True)
    cfg = tmp_path / "c.toml"
    assert main(["setup", "--config", str(cfg), "--check-only"]) == 0
    assert not cfg.exists()


def test_check_colab_without_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(tmp_path / "none.json"))
    lines = []
    assert st.check_colab(lines.append) is False
    assert "freefall colab start" in lines[0]


def test_setup_downloads_the_listeners_speech_model_once(tmp_path, monkeypatch):
    import argparse

    from freefall.audio import local_speech

    have = {"parakeet:v3": False}
    installs = []
    monkeypatch.setattr(local_speech, "installed", lambda spec: have.get(spec, False))
    monkeypatch.setattr(local_speech, "python_supported", lambda: True)
    monkeypatch.setattr(local_speech, "runtime_available", lambda: True)

    def install(spec, progress):
        installs.append(spec)
        for p in (0.0, 0.5, 1.0):
            progress(p)
        have[spec] = True

    monkeypatch.setattr(local_speech, "install", install)
    args = argparse.Namespace(config=str(tmp_path / "c.toml"))
    lines: list[str] = []
    real_ensure_speech_model(args, lines.append)
    real_ensure_speech_model(args, lines.append)
    assert installs == ["parakeet:v3"]
    assert "Downloading the on-device speech model parakeet:v3" in lines[0] and lines[-1].endswith("ready")


def test_setup_turns_listening_on_by_default_and_off_on_request(tmp_path):
    cfg = tmp_path / "c.toml"
    main(["setup", "--config", str(cfg), "--planner", ""])
    assert tomllib.loads(cfg.read_text())["gemini_link_listen"] is True
    main(["setup", "--config", str(cfg), "--planner", "", "--no-listen"])
    assert tomllib.loads(cfg.read_text())["gemini_link_listen"] is False
