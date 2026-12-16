"""Provider registry, endpoint resolution and errors for Colab-hosted Qwen."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from freefall.commands import NORM1000, PIXELS, model_space
from freefall.config import Config
from freefall.providers import _http, get_provider
from freefall.providers.base import Message, Provider, ProviderError
from freefall.providers.colab import ColabProvider

MSGS = [Message("system", "sys"), Message("user", "do it")]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in (
        "FREEFALL_COLAB_BASE_URL",
        "FREEFALL_COLAB_API_KEY",
        "COLAB_API_KEY",
        "FREEFALL_COLAB_THINK",
        "FREEFALL_COLAB_PROFILE",
        "FREEFALL_ALLOW_CLEARTEXT_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    # Never read a real ~/.freefall/colab.json from the machine running tests.
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(tmp_path / "missing-profile.json"))
    return tmp_path


def write_profile(tmp_path, **fields):
    path = tmp_path / "profile.json"
    data = {
        "version": 1,
        "base_url": "https://profile.trycloudflare.com/v1",
        "api_key": "profile-key",
        "model": "qwen3.5-35b-a3b",
    }
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def collect(provider, images=()):
    async def go():
        return [c async for c in provider.stream(MSGS, images=images, max_tokens=20)]

    return asyncio.run(go())


def test_aliases_attributes_and_empty_or_default_model(monkeypatch):
    monkeypatch.setenv("FREEFALL_COLAB_BASE_URL", "https://abc.trycloudflare.com/v1")
    cfg = Config()
    for alias in ("colab", "qwen-colab", "google-colab", "colab-qwen"):
        p = get_provider(f"{alias}:Qwen/Qwen3.5-35B-A3B", cfg)
        assert isinstance(p, Provider) and isinstance(p, ColabProvider)
        assert p.name == "colab:Qwen/Qwen3.5-35B-A3B"
        assert p.vendor == "colab"
        assert p.model == "Qwen/Qwen3.5-35B-A3B"
        assert p.supports_images is True and p.supports_audio_in is False
        # Qwen3.5 points on a 0-1000 grid, like Qwen3-VL (checked on a real model).
        assert p.coordinate_space == model_space("Qwen/Qwen3.5-35B-A3B") == NORM1000
    for spec in ("colab:", "colab:default", "qwen-colab:"):
        p = get_provider(spec, cfg)
        assert p.name == "colab:qwen3.5-35b-a3b" and p.model == "qwen3.5-35b-a3b"
    # Qwen3-VL keeps its normalized grid through the same provider.
    assert get_provider("colab:qwen3-vl:8b", cfg).coordinate_space == model_space("qwen3-vl:8b")
    for model in ("qwen3.5-35b-a3b", "Qwen/Qwen3.5-4B", "qwen3.6-35b-a3b"):
        assert model_space(model) == NORM1000
    for model in ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen3-32b", "llava-1.6"):
        assert model_space(model) == PIXELS


def test_saved_profile_supplies_url_key_and_model(clean_env):
    path = write_profile(
        clean_env, base_url="https://saved.trycloudflare.com/v1/", api_key="saved-key", model="qwen3.5-35b-a3b-int4"
    )
    import os

    os.environ["FREEFALL_COLAB_PROFILE"] = str(path)
    p = get_provider("colab:", Config())
    assert p.base_url == "https://saved.trycloudflare.com/v1"
    assert p._key == "saved-key" and p.api_key == "saved-key"
    assert p.name == "colab:qwen3.5-35b-a3b-int4"
    # An explicit spec model wins over the profile's.
    p = get_provider("colab:Qwen/Qwen3.5-35B-A3B", Config())
    assert p.name == "colab:Qwen/Qwen3.5-35B-A3B"


def test_env_and_config_win_over_profile(clean_env, monkeypatch):
    path = write_profile(clean_env, model="profile-model")
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(path))
    monkeypatch.setenv("FREEFALL_COLAB_BASE_URL", "https://env.trycloudflare.com/v1/")
    monkeypatch.setenv("FREEFALL_COLAB_API_KEY", "env-key")
    p = get_provider("colab:", Config())
    assert p.base_url == "https://env.trycloudflare.com/v1"
    assert p._key == "env-key"
    assert p.model == "profile-model"  # profile still fills what env did not set

    # [base_urls] colab also works; FREEFALL_COLAB_BASE_URL wins over it;
    # COLAB_API_KEY is the second key name.
    monkeypatch.delenv("FREEFALL_COLAB_BASE_URL")
    monkeypatch.delenv("FREEFALL_COLAB_API_KEY")
    monkeypatch.setenv("COLAB_API_KEY", "second-key")
    cfg = Config()
    cfg.base_urls["colab"] = "https://config.trycloudflare.com/v1/"
    p = get_provider("colab:", cfg)
    assert p.base_url == "https://config.trycloudflare.com/v1"
    assert p._key == "second-key"

    monkeypatch.setenv("FREEFALL_COLAB_BASE_URL", "https://env2.trycloudflare.com/v1")
    p = get_provider("colab:", cfg)
    assert p.base_url == "https://env2.trycloudflare.com/v1"


def test_think_flag_from_config_and_env(clean_env, monkeypatch):
    monkeypatch.setenv("FREEFALL_COLAB_BASE_URL", "https://abc.trycloudflare.com/v1")
    assert get_provider("colab:", Config()).think is False
    assert get_provider("colab:", Config(colab_think=True)).think is True
    monkeypatch.setenv("FREEFALL_COLAB_THINK", "1")
    assert get_provider("colab:", Config()).think is True


def test_missing_endpoint_fails_only_when_the_model_is_called(clean_env):
    p = get_provider("colab:", Config())
    assert p.base_url == ""
    with pytest.raises(ProviderError) as e:
        collect(p)
    assert "freefall colab connect" in str(e.value) and "FREEFALL_COLAB_BASE_URL" in str(e.value)


def test_remote_cleartext_and_credentials_in_url_are_refused(clean_env, monkeypatch):
    monkeypatch.setenv("FREEFALL_COLAB_BASE_URL", "http://colab.example.com/v1")
    with pytest.raises(ProviderError, match="https://"):
        get_provider("colab:m", Config())

    # A saved profile with cleartext http to another host is refused too.
    path = write_profile(clean_env, base_url="http://colab.example.com/v1")
    monkeypatch.setenv("FREEFALL_COLAB_PROFILE", str(path))
    monkeypatch.delenv("FREEFALL_COLAB_BASE_URL")
    with pytest.raises(ProviderError, match="https://"):
        get_provider("colab:m", Config())

    monkeypatch.setenv("FREEFALL_COLAB_BASE_URL", "https://user:topsecret@example.com/v1")
    with pytest.raises(ProviderError) as e:
        get_provider("colab:m", Config())
    assert "topsecret" not in str(e.value) and "user" not in str(e.value)

    # Even a directly built provider re-checks before sending frames or keys.
    p = ColabProvider("m", "secret-key", "http://colab.example.com/v1")
    with pytest.raises(ProviderError, match="https://"):
        collect(p)


def test_loopback_http_is_allowed_and_no_key_is_sent_when_unset(clean_env, monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            monkeypatch.setattr(_http, "client", lambda base_url="": c)
            p = ColabProvider("m", None, "http://127.0.0.1:8000/v1")
            return [c async for c in p.stream(MSGS, max_tokens=10)]

    assert asyncio.run(go()) == []
    assert str(seen[0].url) == "http://127.0.0.1:8000/v1/chat/completions"
    assert "authorization" not in seen[0].headers


def test_warm_opens_models_connection_without_sending_chat_or_frames(clean_env, monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen3.5-35b-a3b"}]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            monkeypatch.setattr(_http, "client", lambda base_url="": c)
            p = ColabProvider("qwen3.5-35b-a3b", "k", "https://abc.trycloudflare.com/v1")
            await p.warm()

    asyncio.run(go())
    assert len(seen) == 1
    assert seen[0].method == "GET" and seen[0].url.path == "/v1/models"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert "/chat/completions" not in str(seen[0].url)


def test_warm_errors_are_safe_and_brief(clean_env, monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(503, text="loading")
        return httpx.Response(200, json={"data": []})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            monkeypatch.setattr(_http, "client", lambda base_url="": c)
            p = ColabProvider("m", "secret-key", "https://abc.trycloudflare.com/v1")
            with pytest.raises(ProviderError) as e:
                await p.warm()
            assert "503" in str(e.value) and "secret-key" not in str(e.value)
            # A later successful warm still works (no state kept from failure).
            p2 = ColabProvider("m", None, "https://abc.trycloudflare.com/v1")
            await p2.warm()

    asyncio.run(go())
    assert len(seen) == 2


def test_cloned_repo_cannot_turn_on_colab_thinking(clean_env, tmp_path, monkeypatch, capsys):
    import freefall.config as config

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "none.toml", config.CWD_CONFIG])
    monkeypatch.chdir(repo)
    (repo / "freefall.toml").write_text("colab_think = true\n", encoding="utf-8")
    cfg = config.load_config()
    assert cfg.colab_think is False
    assert "colab_think" in capsys.readouterr().err
    assert config.load_config(repo / "freefall.toml").colab_think is True
