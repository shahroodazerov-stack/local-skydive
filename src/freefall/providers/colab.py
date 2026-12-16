"""Qwen3.5-35B-A3B in the user's own Google Colab runtime (OpenAI-compatible).

`colab:<model>` (aliases `qwen-colab:`, `google-colab:`, `colab-qwen:`) talks
to a vLLM (or compatible) server started in Colab and reached through an HTTPS
tunnel. `freefall colab connect` saves the endpoint, key and model in
`~/.freefall/colab.json`; environment variables and config win over the saved
profile.

Qwen3.5 thinks before replying unless told otherwise. In a control loop that
adds seconds before the first command line, so thinking is off by default with
Qwen's recommended non-thinking sampling. A server that rejects those optional
fields gets one clean retry without them, and the provider remembers to use the
plain payload for later turns.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, AsyncIterator, Sequence

from ..config import Config, check_base_url
from ..redact import redact
from . import _http
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .openai_compatible import OpenAICompatibleProvider, build_payload

DEFAULT_COLAB_MODEL = "qwen3.5-35b-a3b"
# Qwen3.5-35B-A3B guidance: non-thinking mode for general tasks.
NON_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
}
# Thinking mode for hard tasks (opt-in with colab_think = true).
THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
}
NO_ENDPOINT = (
    "No Colab endpoint is configured. Run `freefall colab connect --url <https-url> --api-key <key>` "
    "or set FREEFALL_COLAB_BASE_URL."
)


def _clean(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _profile_value(profile: Any, key: str) -> str:
    if profile is None:
        return ""
    if isinstance(profile, Mapping):
        return _clean(profile.get(key))
    return _clean(getattr(profile, key, ""))


def _load_colab_profile() -> Any:
    """The saved Colab profile, or None. Imported lazily so this module never
    depends on the Colab package being importable first."""
    try:
        from ..colab import load_profile
    except Exception:
        return None
    try:
        return load_profile()
    except Exception:
        return None


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _explicit_base_url(config: Any) -> str:
    """FREEFALL_COLAB_BASE_URL or [base_urls] colab, validated. Empty if unset."""
    getter = getattr(config, "base_url", None)
    if not callable(getter):
        raw = _clean(os.environ.get("FREEFALL_COLAB_BASE_URL"))
        if not raw:
            return ""
        try:
            check_base_url("colab", raw)
        except ValueError as exc:
            raise ProviderError(str(exc)) from None
        return raw.rstrip("/")
    try:
        return (getter("colab") or "").strip().rstrip("/")
    except ValueError as exc:
        raise ProviderError(str(exc)) from None


def validate_base_url(base_url: str) -> str:
    """The endpoint, or ProviderError with a safe, actionable message."""
    url = _clean(base_url).rstrip("/")
    if not url:
        raise ProviderError(NO_ENDPOINT)
    try:
        check_base_url("colab", url)
    except ValueError as exc:
        raise ProviderError(str(exc)) from None
    return url


class ColabProvider(OpenAICompatibleProvider):
    """Streams command lines from Qwen in Colab; images travel as data URLs."""

    supports_images = True
    supports_audio_in = False
    vendor = "colab"

    def __init__(
        self,
        model: str = DEFAULT_COLAB_MODEL,
        api_key: str | None = None,
        base_url: str = "",
        *,
        think: bool = False,
        vendor: str | None = None,
        profile: Any = None,
    ) -> None:
        model = _clean(model) or DEFAULT_COLAB_MODEL
        super().__init__(model, api_key, _clean(base_url).rstrip("/"), vendor="colab")
        # Thinking off unless the user opted in; True keeps Qwen's own mode.
        self.think = bool(think)
        # Set after a plain-payload retry succeeds: later turns skip the
        # optional Qwen fields this server rejected once.
        self._plain = False
        self.profile = profile
        self.api_key = api_key or ""

    def headers(self) -> dict[str, str]:
        key = self._key or _clean(os.environ.get("FREEFALL_COLAB_API_KEY")) or _clean(os.environ.get("COLAB_API_KEY"))
        h = {"content-type": "application/json"}
        if key:
            h["authorization"] = f"Bearer {key}"
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        """Qwen3.5 payload: tuned sampling unless the server needed the plain shape."""
        p = build_payload(self.model, messages, images, max_tokens)
        if self._plain:
            # The optional fields were rejected; keep only the standard shape,
            # with the sampling temperature that fits this mode.
            p["temperature"] = (THINKING_SAMPLING if self.think else NON_THINKING_SAMPLING)["temperature"]
            return p
        if self.think:
            p.update(THINKING_SAMPLING)
        else:
            p.update(NON_THINKING_SAMPLING)
            # vLLM / SGLang / Transformers read this to skip Qwen3.5's default
            # thinking pass. Model Studio uses a top-level enable_thinking,
            # but Colab runs vLLM, which uses chat_template_kwargs.
            p["chat_template_kwargs"] = {"enable_thinking": False}
        return p

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        url = validate_base_url(self.base_url)
        self.timing = StreamTiming()
        while True:
            yielded = False
            payload = self.payload(messages, images, max_tokens)
            try:
                async for ev in _http.sse_json(
                    f"{url}/chat/completions",
                    headers=self.headers(),
                    payload=payload,
                    timing=self.timing,
                    base_url=url,
                ):
                    if "error" in ev:
                        err = ev["error"]
                        msg = err.get("message", "") if isinstance(err, dict) else str(err)
                        raise ProviderError(f"colab error: {redact(msg)[:200]}")
                    for choice in ev.get("choices") or []:
                        delta = choice.get("delta") or {}
                        # reasoning_content / thinking deltas never reach the
                        # command parser: only the visible answer text does.
                        text = delta.get("content")
                        if isinstance(text, str) and text:
                            self.timing.mark_token()
                            yielded = True
                            yield text
                    usage = ev.get("usage")
                    if usage:
                        self.timing.input_tokens = usage.get("prompt_tokens")
                        self.timing.output_tokens = usage.get("completion_tokens")
            except ProviderError as exc:
                if not yielded and not self._plain and str(exc).startswith("HTTP 400 from "):
                    # A plain OpenAI-compatible server may reject top_k,
                    # presence_penalty or chat_template_kwargs. Retry once with
                    # the standard payload, then remember that for next turns.
                    self._plain = True
                    self.timing = StreamTiming()
                    continue
                raise
            self.timing.mark_done()
            return


def create(model: str, config: Any = None, vendor: str | None = None) -> ColabProvider:
    """Build a Colab provider from spec, env/config and the saved profile."""
    cfg = config if config is not None else Config()
    profile = _load_colab_profile()

    explicit_url = _explicit_base_url(cfg)
    if explicit_url:
        base_url = validate_base_url(explicit_url)
    else:
        saved_url = _profile_value(profile, "base_url")
        # A saved profile is data from disk too: validate it the same way.
        base_url = validate_base_url(saved_url) if saved_url else ""

    key_getter = getattr(cfg, "api_key", None)
    key = key_getter("colab") if callable(key_getter) else None
    if not key:
        key = _profile_value(profile, "api_key") or None

    requested = _clean(model)
    if not requested or requested.lower() == "default":
        wanted = _profile_value(profile, "model") or DEFAULT_COLAB_MODEL
    else:
        wanted = requested

    think = bool(getattr(cfg, "colab_think", False)) or _env_true("FREEFALL_COLAB_THINK")
    return ColabProvider(wanted, key, base_url, think=think, vendor=vendor, profile=profile)
