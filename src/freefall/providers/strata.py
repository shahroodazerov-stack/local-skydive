"""Strata: Qwen mixture-of-experts models served on your own computer.

Strata (github.com/Niko1221/Strata, MIT) runs Qwen3.6-35B-A3B, Qwen4-35B-A3B,
Qwen3.8-Flash-Next and other MoE models on NVIDIA and AMD cards and on Apple
Silicon Macs, behind an OpenAI-compatible API. Start it with

    strata launch --family qwen36 --vision on

and plan with `--provider strata:` (or `provider = "strata:"`). Specs:

  strata:              the model Strata has loaded (it serves any model name)
  strata:<name>        the same; the name only shows in logs

The endpoint defaults to Strata's own http://127.0.0.1:8080/v1; set
FREEFALL_STRATA_BASE_URL or [base_urls] strata for another port or host
(https, or a tunnel, beyond this computer). The key, when the server has one,
comes from FREEFALL_STRATA_API_KEY or STRATA_API_KEY (`strata launch --show-key`).

Requests are the Qwen ones the Colab provider sends: tuned sampling, thinking
off (Strata thinks at "high" by default, which costs seconds per step) and a
plain-payload retry. Strata's Qwen models point on a 0-1000 grid, so clicks are
read that way unless `coordinate_space` in the config says otherwise.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

from ..commands import NORM1000, PIXELS, model_space
from ..config import Config
from .base import Frame, Message, ProviderError
from .colab import ColabProvider, _clean

DEFAULT_STRATA_URL = "http://127.0.0.1:8080/v1"
DEFAULT_STRATA_MODEL = "strata"
KEY_ENVS = ("FREEFALL_STRATA_API_KEY", "STRATA_API_KEY")
# Strata models that are not Qwen and point in pixels, if they read pictures at all.
_PIXEL_FAMILIES = ("qwen2.5-vl", "inkling", "hy4", "hunyuan", "llava")


def strata_space(model: str) -> str:
    """Strata serves Qwen3.6, Qwen3.8 and Qwen4 for pictures: a 0-1000 grid,
    also when the spec names no model."""
    name = model.lower()
    if any(f in name for f in _PIXEL_FAMILIES):
        return model_space(model)
    return NORM1000


class StrataProvider(ColabProvider):
    """Streams command lines from a Strata server."""

    vendor = "strata"

    def __init__(
        self,
        model: str = DEFAULT_STRATA_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_STRATA_URL,
        *,
        think: bool = False,
    ) -> None:
        model = _clean(model) or DEFAULT_STRATA_MODEL
        super().__init__(model, api_key, base_url or DEFAULT_STRATA_URL, think=think)
        self.vendor = "strata"
        self.name = f"strata:{model}"
        self.coordinate_space = strata_space(model)

    def headers(self) -> dict[str, str]:
        key = self._key or next((_clean(os.environ.get(n)) for n in KEY_ENVS if _clean(os.environ.get(n))), "")
        h = {"content-type": "application/json"}
        if key:
            h["authorization"] = f"Bearer {key}"
        return h

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens)
        if not self.think and not self._plain:
            # Strata's own switch; chat_template_kwargs (set by the Colab payload) works too.
            p["reasoning_effort"] = "none"
        return p


def create(model: str, config: Any = None, vendor: str | None = None) -> StrataProvider:
    cfg = config if config is not None else Config()
    getter = getattr(cfg, "base_url", None)
    try:
        base_url = (getter("strata") if callable(getter) else "") or DEFAULT_STRATA_URL
    except ValueError as exc:
        raise ProviderError(str(exc)) from None
    key_getter = getattr(cfg, "api_key", None)
    key = key_getter("strata") if callable(key_getter) else None
    requested = _clean(model)
    if requested.lower() == "default":
        requested = ""
    think = bool(getattr(cfg, "strata_think", False))
    p = StrataProvider(requested or DEFAULT_STRATA_MODEL, key, base_url.rstrip("/"), think=think)
    override = getattr(cfg, "coordinate_space", "auto")
    if override in (PIXELS, NORM1000):
        p.coordinate_space = override
    return p
