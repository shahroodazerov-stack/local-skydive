"""Saved Colab endpoint profile (``~/.freefall/colab.json``).

The profile holds where the user's Colab-hosted model listens (a public HTTPS
tunnel or a loopback address), which model to request, and the random bearer
key that protects that endpoint. It is stored like a secret: folder 0700, file
0600, atomic replace, no symlinks, and the key never appears in repr or logs.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "qwen3.5-35b-a3b"
DEFAULT_PROFILE_PATH = Path.home() / ".freefall" / "colab.json"
DEFAULT_PROFILE = DEFAULT_PROFILE_PATH
PROFILE_ENV = "FREEFALL_COLAB_PROFILE"
REDACTED = "[redacted]"


class ColabError(RuntimeError):
    """A Colab setup or provisioning error with a plain, safe message."""


def profile_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Where the Colab profile lives: explicit path, env override, or default."""
    if path is not None:
        return Path(path).expanduser()
    override = os.environ.get(PROFILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    # Resolve HOME at call time (tests and containers can change it).
    return Path.home() / ".freefall" / "colab.json"


@dataclass
class ColabProfile:
    base_url: str
    api_key: str = ""
    model: str = DEFAULT_MODEL
    runtime_id: str = ""
    session: str = ""
    backend: str = "vllm"
    gpu: str = ""
    updated_at: float = field(default_factory=time.time)

    def __repr__(self) -> str:
        key = REDACTED if self.api_key else "''"
        return (
            f"ColabProfile(base_url={self.base_url!r}, api_key={key}, model={self.model!r}, "
            f"runtime_id={self.runtime_id!r}, session={self.session!r}, backend={self.backend!r})"
        )

    __str__ = __repr__

    def public_dict(self) -> dict[str, Any]:
        """Safe to print or log: never includes the API key."""
        return {
            "base_url": self.base_url,
            "api_key": "set" if self.api_key else "not set",
            "model": self.model,
            "runtime_id": self.runtime_id,
            "session": self.session,
            "backend": self.backend,
            "gpu": self.gpu,
            "updated_at": self.updated_at,
        }

    def to_dict(self) -> dict[str, Any]:
        """On-disk form. Contains the key: only ever write it to a 0600 file."""
        return {
            "version": 1,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "model": self.model,
            "runtime_id": self.runtime_id,
            "session": self.session,
            "backend": self.backend,
            "gpu": self.gpu,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ColabProfile":
        base_url = data.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ColabError("the Colab profile has no base_url")
        api_key = data.get("api_key", "")
        model = data.get("model", "")
        runtime_id = data.get("runtime_id", "")
        session = data.get("session", "")
        backend = data.get("backend", "vllm")
        gpu = data.get("gpu", "")
        if not isinstance(api_key, str) or not isinstance(model, str) or not isinstance(runtime_id, str):
            raise ColabError("the Colab profile has an invalid string field")
        if not isinstance(session, str) or not isinstance(backend, str) or not isinstance(gpu, str):
            raise ColabError("the Colab profile has an invalid string field")
        updated = data.get("updated_at", time.time())
        if not isinstance(updated, (int, float)) or isinstance(updated, bool):
            updated = time.time()
        return cls(
            base_url=base_url.strip().rstrip("/"),
            api_key=api_key.strip(),
            model=model.strip() or DEFAULT_MODEL,
            runtime_id=runtime_id.strip(),
            session=session.strip(),
            backend=backend.strip() or "vllm",
            gpu=gpu.strip(),
            updated_at=float(updated),
        )


def _private_dir(path: Path) -> None:
    """Create the parent folder 0700; tighten it when we own it."""
    parent = path.parent
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        info = parent.stat()
    except OSError as exc:
        raise ColabError(f"cannot use the Colab profile folder ({type(exc).__name__})") from None
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise ColabError("the Colab profile folder is owned by another user")
    if info.st_mode & 0o077:
        try:
            parent.chmod(0o700)
        except OSError as exc:
            raise ColabError(f"cannot make the Colab profile folder private ({type(exc).__name__})") from None


def _check_target(path: Path) -> None:
    if path.is_symlink():
        raise ColabError("the Colab profile path must not be a symlink")


def load_profile(path: str | os.PathLike[str] | None = None) -> ColabProfile | None:
    """Read the saved Colab profile. Missing, invalid or unreadable -> None."""
    target = profile_path(path)
    try:
        _check_target(target)
        raw = target.read_text(encoding="utf-8")
    except ColabError:
        return None
    except (OSError, UnicodeError):
        return None
    if len(raw) > 64 * 1024:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        return ColabProfile.from_dict(data)
    except ColabError:
        return None


def _replace(src: str, target: Path) -> None:
    # Same retry as the model catalog cache: Windows can briefly hold the target.
    for delay in (0.001, 0.004, 0.016, 0.032):
        try:
            os.replace(src, target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32):
                raise
            time.sleep(delay)
    os.replace(src, target)


def save_profile(profile: ColabProfile, path: str | os.PathLike[str] | None = None) -> Path:
    """Atomically write the Colab profile with mode 0600 (folder 0700)."""
    if not isinstance(profile, ColabProfile):
        raise ColabError("save_profile expects a ColabProfile")
    if not isinstance(profile.base_url, str) or not profile.base_url.strip():
        raise ColabError("cannot save a Colab profile without a base_url")
    target = profile_path(path)
    _private_dir(target)
    _check_target(target)
    if target.exists() and target.is_dir():
        raise ColabError("the Colab profile path is a folder")
    payload = json.dumps(profile.to_dict(), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=target.name + ".", suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        _replace(tmp_name, target)
        tmp_name = None
        os.chmod(target, 0o600)
    except OSError as exc:
        raise ColabError(f"could not save the Colab profile ({type(exc).__name__})") from None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target


def clear_profile(path: str | os.PathLike[str] | None = None) -> bool:
    """Delete the saved Colab profile. True when a file was removed."""
    target = profile_path(path)
    try:
        _check_target(target)
        target.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ColabError(f"could not remove the Colab profile ({type(exc).__name__})") from None
