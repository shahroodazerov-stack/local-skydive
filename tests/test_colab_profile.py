"""Colab endpoint profile: private storage, redaction, and safe loading."""

from __future__ import annotations

import json
import stat
import sys

import pytest

from freefall.colab import ColabProfile, DEFAULT_MODEL, clear_profile, load_profile, profile_path, save_profile
from freefall.colab.profile import ColabError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file mode checks")


def test_round_trip_private_file_and_public_view(tmp_path):
    target = tmp_path / "data" / "colab.json"
    profile = ColabProfile(
        base_url="https://demo.trycloudflare.com/v1/",
        api_key="super-secret-colab-key-123",
        model=DEFAULT_MODEL,
        runtime_id="r1",
        session="runtimes/r1/sessions/s1",
        gpu="L4",
    )
    saved = save_profile(profile, target)
    assert saved == target
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700
    loaded = load_profile(target)
    assert loaded is not None
    assert loaded.base_url == "https://demo.trycloudflare.com/v1"
    assert loaded.api_key == "super-secret-colab-key-123"
    assert loaded.model == DEFAULT_MODEL
    assert loaded.runtime_id == "r1" and loaded.gpu == "L4"
    text = repr(loaded) + str(loaded) + json.dumps(loaded.public_dict())
    assert "super-secret-colab-key-123" not in text
    assert "[redacted]" in repr(loaded)
    assert loaded.public_dict()["api_key"] == "set"
    # Tightens a folder that already existed with looser permissions.
    target.parent.chmod(0o755)
    save_profile(profile, target)
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700


def test_env_override_and_missing_or_invalid_files(tmp_path, monkeypatch):
    override = tmp_path / "custom" / "profile.json"
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(override))
    assert profile_path() == override
    assert load_profile() is None
    assert clear_profile() is False
    override.parent.mkdir(parents=True)
    override.write_text("not json", encoding="utf-8")
    assert load_profile() is None
    override.write_text("[]", encoding="utf-8")
    assert load_profile() is None
    override.write_text('{"base_url": "", "api_key": "k"}', encoding="utf-8")
    assert load_profile() is None
    override.write_text('{"base_url": "https://x.test/v1", "api_key": 5}', encoding="utf-8")
    assert load_profile() is None
    save_profile(ColabProfile(base_url="https://x.test/v1", api_key="k"), override)
    assert clear_profile() is True
    assert not override.exists()


def test_symlink_target_is_refused(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(ColabError, match="symlink"):
        save_profile(ColabProfile(base_url="https://x.test/v1"), link)
    with pytest.raises(ColabError, match="symlink"):
        clear_profile(link)
    assert load_profile(link) is None


def test_save_requires_a_base_url(tmp_path):
    with pytest.raises(ColabError, match="base_url"):
        save_profile(ColabProfile(base_url="  "), tmp_path / "p.json")


def test_atomic_save_leaves_no_temp_file_and_never_prints_key(tmp_path):
    target = tmp_path / "colab.json"
    save_profile(ColabProfile(base_url="https://x.test/v1", api_key="k" * 30), target)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["colab.json"]
    assert "k" * 30 not in target.read_text(encoding="utf-8").split('"api_key":')[0]
