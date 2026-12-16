"""OAuth 2.1 authorization server for the remote Freefall MCP bridge.

Gemini Apps can connect to a custom remote MCP server over public HTTPS. It
discovers the authorization server from ``/.well-known/oauth-authorization-server``,
registers itself with Dynamic Client Registration (RFC 7591), and runs the
authorization code flow with PKCE (S256). This module supplies exactly that,
plus a pairing PIN that the user reads in their own terminal, so a public
tunnel URL alone is not enough to control the Mac.

Security notes
--------------
- Only high-entropy random values (client ids, PIN, auth codes, access and
  refresh tokens) are handled here. Tokens and codes are persisted as SHA-256
  hashes only, and never printed or logged.
- Redirect URIs allowed in Dynamic Client Registration are Google's Gemini
  OAuth callback hosts and loopback addresses (for local clients and tests).
- Refresh tokens are persistent and are NOT rotated on refresh, as Google's
  account-linking guide asks. Revoking a refresh token revokes every access
  token issued from it.
- Everything runs in one local process; state writes are atomic and the state
  file is private (0600).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, unquote, urlencode, urlsplit, urlunsplit

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

SCOPE = "freefall"
SUPPORTED_SCOPES = (SCOPE,)
# Identity scopes some MCP clients ask for along with the one real scope. They
# grant no extra ability here, but rejecting them would break an otherwise
# valid sign-in, so they are accepted and carried as labels.
IDENTITY_SCOPES = ("openid", "profile", "email")
ALLOWED_SCOPES = SUPPORTED_SCOPES + IDENTITY_SCOPES
ACCESS_TTL_S = 3600
REFRESH_TTL_S = 30 * 24 * 3600
CODE_TTL_S = 300
CSRF_TTL_S = 600
MAX_PIN_FAILURES = 5
PIN_LOCKOUT_S = 15 * 60
MAX_BODY_BYTES = 64 * 1024
MAX_CLIENTS = 200
MAX_PENDING_CODES = 500
MAX_ACCESS_TOKENS = 5000

GOOGLE_REDIRECT_HOSTS = frozenset(
    {
        "oauth-redirect.googleusercontent.com",
        "oauth-redirect-sandbox.googleusercontent.com",
        "oauth-redirect-test.googleusercontent.com",
    }
)
GOOGLE_REDIRECT_PREFIXES = ("/r/", "/a/")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Exactly the OAuth routes; nothing else is public without a bearer token.
PUBLIC_OAUTH_PATHS = frozenset(
    {
        "/oauth/register",
        "/oauth/authorize",
        "/oauth/token",
        "/oauth/revoke",
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp",
    }
)

_PKCE_RE = re.compile(r"^[A-Za-z0-9\-._~]{43,128}$")
_UNRESERVED_CLIENT_NAME = re.compile(r"[\x00-\x1f\x7f]")


class OAuthError(Exception):
    """An OAuth error that maps to a JSON response with an error code."""

    def __init__(self, error: str, description: str, status: int = 400, headers: Mapping[str, str] | None = None):
        super().__init__(f"{error}: {description}")
        self.error = error
        self.description = description
        self.status = status
        self.headers = dict(headers or {})


def _is_loopback_host(host: str | None) -> bool:
    return bool(host) and host.strip("[]").lower().rstrip(".") in LOOPBACK_HOSTS


def normalize_public_url(url: str) -> str:
    """Validate and normalize the public HTTPS base URL of the bridge.

    Returns the URL without a trailing slash. Non-loopback hosts must use
    HTTPS: a public tunnel or reverse proxy terminates TLS in front of us.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("a public URL is required for the Gemini MCP bridge (for example https://name.example.ts.net)")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError("public URL must not contain spaces or control characters")
    try:
        parts = urlsplit(raw)
        port = parts.port  # noqa: F841 - raises on a malformed port
    except ValueError:
        raise ValueError("public URL is not a valid URL") from None
    host = parts.hostname
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("public URL must not contain credentials")
    if not host:
        raise ValueError("public URL must include a host")
    loop = _is_loopback_host(host)
    if parts.scheme not in ("https", "http"):
        raise ValueError("public URL must start with https://")
    if parts.scheme == "http" and not loop:
        raise ValueError("public URL must use https:// for a public host (http:// is allowed only for loopback tests)")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("public URL must be a base URL without a path, query or fragment")
    return urlunsplit((parts.scheme, parts.netloc, "", "", "")).rstrip("/")


def redirect_uri_allowed(uri: Any, *, allow_any: bool = False) -> bool:
    """True for Google's Gemini redirect hosts and loopback redirect URIs."""
    if not isinstance(uri, str) or not uri or len(uri) > 2048:
        return False
    try:
        parts = urlsplit(uri)
        _ = parts.port
    except ValueError:
        return False
    if parts.username is not None or parts.password is not None or "@" in parts.netloc or parts.fragment:
        return False
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme == "https" and parts.netloc:
        if allow_any:
            return True
        if host in GOOGLE_REDIRECT_HOSTS:
            return parts.path.startswith(GOOGLE_REDIRECT_PREFIXES) and len(parts.path) > 3 and bool(parts.path[3:])
        return False
    if parts.scheme == "http" and _is_loopback_host(host):
        return parts.path.startswith("/")
    return False


def _hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def bearer_from_headers(headers: list[tuple[bytes, bytes]]) -> str | None:
    """The sole Bearer token in raw ASGI headers, or None (duplicates rejected)."""
    values = [v for k, v in headers if k.lower() == b"authorization"]
    if len(values) != 1:
        return None
    try:
        raw = values[0].decode("latin-1").strip()
    except UnicodeDecodeError:
        return None
    scheme, sep, token = raw.partition(" ")
    if not sep or scheme.lower() != "bearer" or not token or " " in token:
        return None
    return token


def clean_client_name(value: Any) -> str:
    if not isinstance(value, str):
        return "MCP client"
    text = " ".join(_UNRESERVED_CLIENT_NAME.sub(" ", value).split())
    return text[:120] or "MCP client"


@dataclass
class _Client:
    client_id: str
    client_name: str
    redirect_uris: list[str]
    grant_types: list[str]
    response_types: list[str]
    token_endpoint_auth_method: str
    scope: str
    issued_at: int


class OAuthProvider:
    """OAuth 2.1 + PKCE provider, with atomic hashed state on disk."""

    def __init__(
        self,
        public_url: str,
        pin: str,
        *,
        state_path: str | Path | None = None,
        allow_any_redirect: bool = False,
        clock: Callable[[], float] = time.time,
        token_factory: Callable[[int], str] | None = None,
    ):
        self.public_url = normalize_public_url(public_url)
        if not isinstance(pin, str) or len(pin) < 6:
            raise ValueError("the Gemini bridge needs a pairing PIN of at least 6 characters")
        if len(pin) > 128 or not pin.isprintable():
            raise ValueError("the pairing PIN must be 6 to 128 printable characters")
        self._pin = pin
        self.allow_any_redirect = allow_any_redirect
        self._clock = clock
        self._token_factory = token_factory or (lambda n: secrets.token_urlsafe(n))
        if state_path is None:
            state_path = Path.home() / ".freefall" / "mcp-oauth.json"
        self.state_path = Path(state_path).expanduser()
        self._lock = threading.RLock()
        self._failed_pin: dict[str, dict[str, float]] = {}
        self._csrf: dict[str, dict[str, Any]] = {}
        self._state = self._empty_state()
        self._load()
        self._cleanup()

    # ------------------------------------------------------------ public values
    @property
    def issuer(self) -> str:
        return self.public_url

    @property
    def resource(self) -> str:
        return f"{self.public_url}/mcp"

    @property
    def metadata_url(self) -> str:
        return f"{self.public_url}/.well-known/oauth-authorization-server"

    @property
    def protected_resource_url(self) -> str:
        return f"{self.public_url}/.well-known/oauth-protected-resource"

    def authorization_server_metadata(self) -> dict[str, Any]:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.public_url}/oauth/authorize",
            "token_endpoint": f"{self.public_url}/oauth/token",
            "registration_endpoint": f"{self.public_url}/oauth/register",
            "revocation_endpoint": f"{self.public_url}/oauth/revoke",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
            "revocation_endpoint_auth_methods_supported": ["none"],
            "scopes_supported": list(SUPPORTED_SCOPES),
        }

    def protected_resource_metadata(self) -> dict[str, Any]:
        return {
            "resource": self.resource,
            "authorization_servers": [self.issuer],
            "scopes_supported": list(SUPPORTED_SCOPES),
            "bearer_methods_supported": ["header"],
            "resource_name": "Freefall",
        }

    @staticmethod
    def _clean_public_path(path: str) -> str | None:
        raw = unquote(path or "")
        if "\x00" in raw or "\\" in raw:
            return None
        p = raw.rstrip("/") or "/"
        # Never let a dotted path ride a public prefix past auth.
        if any(seg in ("..", ".") for seg in p.split("/")):
            return None
        return p

    def is_public_path(self, path: str) -> bool:
        p = self._clean_public_path(path)
        return p in PUBLIC_OAUTH_PATHS

    def is_oauth_namespace(self, path: str) -> bool:
        """True for the OAuth/well-known namespaces, even unknown paths (404)."""
        p = self._clean_public_path(path)
        return bool(p and (p.startswith("/oauth/") or p.startswith("/.well-known/")))

    # -------------------------------------------------------------- state store
    @staticmethod
    def _empty_state() -> dict[str, Any]:
        return {"version": 1, "clients": {}, "codes": {}, "access_tokens": {}, "refresh_tokens": {}}

    def _load(self) -> None:
        path = self.state_path
        try:
            if path.is_symlink():
                raise ValueError("OAuth state file must not be a symlink")
            if not path.exists():
                return
            raw = path.read_bytes()
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("OAuth state file is too large")
            data = json.loads(raw.decode("utf-8"))
        except OSError as exc:
            raise ValueError(f"cannot read OAuth state file {path}: {exc.strerror or exc}") from None
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"OAuth state file {path} is not valid: {exc}") from None
        if not isinstance(data, dict) or not all(
            isinstance(data.get(k), dict) for k in ("clients", "codes", "access_tokens", "refresh_tokens")
        ):
            raise ValueError(f"OAuth state file {path} has an unexpected shape")
        # Tighten a state file left with loose permissions by an older run.
        try:
            if hasattr(os, "getuid") and path.stat().st_uid == os.getuid():
                path.chmod(0o600)
        except OSError:
            pass
        self._state = {
            "version": 1,
            "clients": data["clients"],
            "codes": data["codes"],
            "access_tokens": data["access_tokens"],
            "refresh_tokens": data["refresh_tokens"],
        }

    def _save(self) -> None:
        path = self.state_path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            if path.parent.stat().st_uid == os.getuid():
                path.parent.chmod(0o700)
        except (OSError, AttributeError):
            pass
        payload = json.dumps(self._state, separators=(",", ":"), sort_keys=True).encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                Path(tmp).unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _cleanup(self, now: float | None = None) -> None:
        now = self._clock() if now is None else now
        st = self._state
        for key in ("codes", "access_tokens", "refresh_tokens"):
            table = st[key]
            for digest in [
                d
                for d, row in table.items()
                if not isinstance(row, dict)
                or not isinstance(row.get("expires_at"), (int, float))
                or row["expires_at"] <= now
                or row.get("revoked") is True
            ]:
                table.pop(digest, None)
        for csrf, row in list(self._csrf.items()):
            if row["expires_at"] <= now:
                self._csrf.pop(csrf, None)
        for key, row in list(self._failed_pin.items()):
            if row.get("locked_until", 0) <= now and now - row.get("last", 0) > PIN_LOCKOUT_S:
                self._failed_pin.pop(key, None)

    # ------------------------------------------------------------ registration
    def register_client(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise OAuthError("invalid_client_metadata", "registration body must be a JSON object")
        redirects = body.get("redirect_uris")
        if not isinstance(redirects, list) or not redirects or not all(isinstance(u, str) for u in redirects):
            raise OAuthError("invalid_redirect_uri", "redirect_uris must be a non-empty list of strings")
        if len(redirects) > 10:
            raise OAuthError("invalid_redirect_uri", "too many redirect_uris")
        for uri in redirects:
            if not redirect_uri_allowed(uri, allow_any=self.allow_any_redirect):
                raise OAuthError(
                    "invalid_redirect_uri",
                    "redirect_uris may only use Google's Gemini OAuth redirect hosts or loopback addresses",
                )
        if len(set(redirects)) != len(redirects):
            raise OAuthError("invalid_redirect_uri", "redirect_uris must not repeat")
        grants = body.get("grant_types", ["authorization_code", "refresh_token"])
        if not isinstance(grants, list) or not grants or not all(isinstance(g, str) for g in grants):
            raise OAuthError("invalid_client_metadata", "grant_types must be a list of strings")
        if any(g not in ("authorization_code", "refresh_token") for g in grants):
            raise OAuthError(
                "invalid_client_metadata", "only authorization_code and refresh_token grants are supported"
            )
        if "authorization_code" not in grants:
            raise OAuthError("invalid_client_metadata", "the authorization_code grant is required")
        responses = body.get("response_types", ["code"])
        if not isinstance(responses, list) or "code" not in responses or any(r != "code" for r in responses):
            raise OAuthError("invalid_client_metadata", "response_types must be ['code']")
        auth_method = body.get("token_endpoint_auth_method", "none")
        if auth_method != "none":
            raise OAuthError(
                "invalid_client_metadata", "only public clients (token_endpoint_auth_method 'none') are supported"
            )
        scope = body.get("scope", SCOPE)
        if not isinstance(scope, str):
            raise OAuthError("invalid_client_metadata", "scope must be a string")
        scopes = scope.split()
        if not scopes:
            scopes = [SCOPE]
        if any(s not in ALLOWED_SCOPES for s in scopes):
            raise OAuthError("invalid_client_metadata", f"unsupported scope; supported: {', '.join(ALLOWED_SCOPES)}")
        now = int(self._clock())
        with self._lock:
            self._cleanup(now)
            clients = self._state["clients"]
            if len(clients) >= MAX_CLIENTS:
                oldest = min(clients, key=lambda k: clients[k].get("issued_at", 0))
                clients.pop(oldest, None)
            for attempt in range(1000):
                raw = self._token_factory(24).replace("-", "").replace("_", "")[:32]
                client_id = "ffc_" + (raw if attempt == 0 else f"{raw}{attempt}")
                if client_id not in clients:
                    break
            else:  # pragma: no cover - a token_factory that never varies
                raise OAuthError("server_error", "could not allocate a client id", status=500)
            row = {
                "client_id": client_id,
                "client_name": clean_client_name(body.get("client_name")),
                "redirect_uris": list(redirects),
                "grant_types": list(grants),
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "scope": " ".join(dict.fromkeys(scopes)),
                "issued_at": now,
            }
            clients[client_id] = row
            self._save()
        public = {k: v for k, v in row.items() if k != "issued_at"}
        return {**public, "client_id_issued_at": now}

    def get_client(self, client_id: Any) -> _Client | None:
        if not isinstance(client_id, str) or not client_id:
            return None
        row = self._state["clients"].get(client_id)
        if not isinstance(row, dict):
            return None
        try:
            return _Client(**{k: row[k] for k in _Client.__dataclass_fields__})
        except (KeyError, TypeError):
            return None

    # ---------------------------------------------------------------- authorize
    def validate_authorize(self, params: Mapping[str, Any]) -> tuple[_Client, dict[str, str]]:
        """Check an authorization request. Returns the client and clean params."""
        client = self.get_client(params.get("client_id"))
        if client is None:
            raise OAuthError("invalid_client", "unknown client_id", status=400)
        redirect_uri = params.get("redirect_uri")
        if not isinstance(redirect_uri, str) or redirect_uri not in client.redirect_uris:
            raise OAuthError("invalid_request", "redirect_uri is not registered for this client")
        if params.get("response_type") != "code":
            raise OAuthError("unsupported_response_type", "response_type must be code")
        challenge = params.get("code_challenge")
        if not isinstance(challenge, str) or not _PKCE_RE.match(challenge):
            raise OAuthError("invalid_request", "PKCE code_challenge is required (43-128 unreserved characters)")
        if params.get("code_challenge_method") != "S256":
            raise OAuthError("invalid_request", "code_challenge_method must be S256")
        raw_scope = params.get("scope") or client.scope or SCOPE
        if not isinstance(raw_scope, str):
            raise OAuthError("invalid_scope", "scope must be a string")
        scopes = raw_scope.split()
        if not scopes or any(s not in ALLOWED_SCOPES for s in scopes):
            raise OAuthError("invalid_scope", f"supported scopes: {', '.join(ALLOWED_SCOPES)}")
        registered = set(client.scope.split())
        # The core Freefall scope is always available; identity scopes are
        # labels only and never block a client that registered just those.
        if any(s not in registered and s not in IDENTITY_SCOPES and s != SCOPE for s in scopes):
            raise OAuthError("invalid_scope", "scope was not allowed when this client registered")
        clean = {
            "client_id": client.client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "scope": " ".join(dict.fromkeys(scopes)),
            "state": params.get("state", "") if isinstance(params.get("state"), str) else "",
            "resource": params.get("resource", "") if isinstance(params.get("resource"), str) else "",
        }
        if len(clean["state"]) > 1024:
            raise OAuthError("invalid_request", "state is too long")
        if clean["resource"] and clean["resource"].rstrip("/") not in (self.resource, self.public_url):
            raise OAuthError("invalid_target", "resource must be this MCP server's URL")
        return client, clean

    def _pin_key(self, client_id: str, ip: str) -> str:
        return f"{client_id}|{ip}"

    def _pin_locked(self, key: str, now: float) -> bool:
        row = self._failed_pin.get(key)
        return bool(row and row.get("locked_until", 0) > now)

    def _record_pin_failure(self, client_id: str, ip: str, now: float) -> bool:
        """Record a wrong PIN. Returns True when the key is now locked out."""
        locked = False
        for key in (self._pin_key(client_id, ip), f"*|{ip}"):
            row = self._failed_pin.setdefault(key, {"fails": 0.0, "first": now, "last": now, "locked_until": 0.0})
            if now - row["first"] > PIN_LOCKOUT_S:
                row.update(fails=0.0, first=now, locked_until=0.0)
            row["fails"] += 1
            row["last"] = now
            if row["fails"] >= MAX_PIN_FAILURES:
                row["locked_until"] = now + PIN_LOCKOUT_S
                locked = True
        return locked

    def _clear_pin_failures(self, client_id: str, ip: str) -> None:
        # A successful approval clears both the per-client and per-IP counters.
        self._failed_pin.pop(self._pin_key(client_id, ip), None)
        self._failed_pin.pop(f"*|{ip}", None)

    def _consent_page(
        self,
        *,
        client: _Client,
        params: Mapping[str, str],
        csrf: str,
        error: str = "",
        status: int = 200,
    ) -> HTMLResponse:
        esc = lambda v: html.escape(str(v), quote=True)  # noqa: E731
        redirect_host = ""
        try:
            redirect_host = urlsplit(params["redirect_uri"]).hostname or ""
        except ValueError:
            pass
        hidden = "".join(
            f'<input type="hidden" name="{esc(name)}" value="{esc(params[name])}">'
            for name in (
                "client_id",
                "redirect_uri",
                "state",
                "code_challenge",
                "code_challenge_method",
                "scope",
                "resource",
            )
        )
        message = f'<p class="error" role="alert">{esc(error)}</p>' if error else ""
        body = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Connect {esc(client.client_name)} to Freefall</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #101418; color: #eef2f5;
  display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; padding: 24px; box-sizing: border-box; }}
main {{ background: #1a2027; border: 1px solid #2c3640; border-radius: 16px; max-width: 460px; width: 100%; padding: 28px; }}
h1 {{ font-size: 20px; margin: 0 0 12px; }}
p {{ line-height: 1.5; color: #cbd5df; margin: 0 0 14px; }}
dl {{ background: #11161b; border-radius: 10px; padding: 12px 14px; margin: 0 0 18px; }}
dt {{ font-size: 12px; color: #8fa0b0; text-transform: uppercase; letter-spacing: .04em; }}
dd {{ margin: 2px 0 10px; word-break: break-all; }}
dd:last-child {{ margin-bottom: 2px; }}
label {{ display: block; font-weight: 600; margin: 0 0 6px; }}
input[type=password] {{ width: 100%; box-sizing: border-box; padding: 11px 12px; font-size: 17px; border-radius: 9px;
  border: 1px solid #3a4754; background: #0d1115; color: #eef2f5; letter-spacing: .08em; }}
button {{ width: 100%; padding: 12px; margin-top: 14px; font-size: 16px; font-weight: 600; border: 0; border-radius: 9px;
  background: #3b82f6; color: white; cursor: pointer; }}
small {{ display: block; margin-top: 14px; color: #8fa0b0; line-height: 1.45; }}
.error {{ background: #3b1d1d; border: 1px solid #7f3333; color: #ffd7d7; border-radius: 9px; padding: 10px 12px; }}
</style>
</head>
<body>
<main>
<h1>Connect {esc(client.client_name)} to Freefall</h1>
<p>Enter the pairing PIN shown in the Freefall terminal on the Mac this agent will control.</p>
<dl>
<dt>App</dt><dd>{esc(client.client_name)}</dd>
<dt>Returns to</dt><dd>{esc(redirect_host)}</dd>
<dt>Access</dt><dd>Observe the screen and run tasks through Freefall's safety gate</dd>
</dl>
{message}
<form method="post" action="/oauth/authorize" autocomplete="off">
{hidden}
<input type="hidden" name="csrf_token" value="{esc(csrf)}">
<label for="pin">Pairing PIN</label>
<input id="pin" name="pin" type="password" inputmode="text" autocomplete="off" autocapitalize="off" spellcheck="false" required autofocus>
<button type="submit">Approve connection</button>
</form>
<small>Only approve this if you just started the Freefall bridge and recognize the app. You can stop the bridge with Ctrl+C at any time.</small>
</main>
</body>
</html>"""
        headers = {
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
        }
        return HTMLResponse(body, status_code=status, headers=headers)

    def _issue_code(self, client: _Client, params: Mapping[str, str]) -> str:
        now = self._clock()
        with self._lock:
            self._cleanup(now)
            codes = self._state["codes"]
            if len(codes) >= MAX_PENDING_CODES:
                oldest = min(codes, key=lambda k: codes[k].get("issued_at", 0))
                codes.pop(oldest, None)
            code = self._token_factory(32)
            codes[_hash_secret(code)] = {
                "client_id": client.client_id,
                "redirect_uri": params["redirect_uri"],
                "code_challenge": params["code_challenge"],
                "scope": params["scope"],
                "resource": params.get("resource", ""),
                "issued_at": now,
                "expires_at": now + CODE_TTL_S,
            }
            self._save()
        return code

    def _redirect_with_code(self, params: Mapping[str, str], code: str) -> RedirectResponse:
        parts = urlsplit(params["redirect_uri"])
        query = parse_qs(parts.query, keep_blank_values=True)
        query["code"] = [code]
        if params.get("state"):
            query["state"] = [params["state"]]
        location = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query, doseq=True), ""))
        return RedirectResponse(
            location,
            status_code=302,
            headers={"Cache-Control": "no-store", "Pragma": "no-cache", "Referrer-Policy": "no-referrer"},
        )

    # -------------------------------------------------------------------- token
    def _issue_tokens(
        self, client: _Client, scope: str, now: float, refresh: tuple[str, str] | None = None
    ) -> dict[str, Any]:
        access = self._token_factory(32)
        access_hash = _hash_secret(access)
        st = self._state
        refresh_token: str | None = None
        refresh_hash: str | None = None
        if refresh is not None:
            refresh_token, refresh_hash = refresh
            st["refresh_tokens"][refresh_hash]["expires_at"] = now + REFRESH_TTL_S
        elif "refresh_token" in client.grant_types:
            refresh_token = self._token_factory(40)
            refresh_hash = _hash_secret(refresh_token)
            st["refresh_tokens"][refresh_hash] = {
                "client_id": client.client_id,
                "scope": scope,
                "issued_at": now,
                "expires_at": now + REFRESH_TTL_S,
                "revoked": False,
            }
        accesses = st["access_tokens"]
        if len(accesses) >= MAX_ACCESS_TOKENS:
            oldest = min(accesses, key=lambda k: accesses[k].get("issued_at", 0))
            accesses.pop(oldest, None)
        accesses[access_hash] = {
            "client_id": client.client_id,
            "scope": scope,
            "issued_at": now,
            "expires_at": now + ACCESS_TTL_S,
            "refresh_hash": refresh_hash,
            "revoked": False,
        }
        out = {
            "access_token": access,
            "token_type": "Bearer",
            "expires_in": ACCESS_TTL_S,
            "scope": scope,
        }
        if refresh_token is not None:
            out["refresh_token"] = refresh_token
        return out

    def exchange_token(self, body: Mapping[str, Any]) -> dict[str, Any]:
        grant = body.get("grant_type")
        if grant not in ("authorization_code", "refresh_token"):
            raise OAuthError("unsupported_grant_type", "grant_type must be authorization_code or refresh_token")
        client_id = body.get("client_id")
        now = self._clock()
        with self._lock:
            self._cleanup(now)
            client = self.get_client(client_id)
            if client is None:
                raise OAuthError("invalid_client", "unknown client_id", status=401)
            if grant == "authorization_code":
                return self._exchange_code(client, body, now)
            return self._refresh(client, body, now)

    def _exchange_code(self, client: _Client, body: Mapping[str, Any], now: float) -> dict[str, Any]:
        code = body.get("code")
        verifier = body.get("code_verifier")
        redirect_uri = body.get("redirect_uri")
        if not isinstance(code, str) or not code:
            raise OAuthError("invalid_request", "code is required")
        if not isinstance(verifier, str) or not _PKCE_RE.match(verifier):
            raise OAuthError("invalid_grant", "a valid PKCE code_verifier is required")
        if not isinstance(redirect_uri, str) or not redirect_uri:
            raise OAuthError("invalid_request", "redirect_uri is required")
        digest = _hash_secret(code)
        row = self._state["codes"].get(digest)
        if row is None:
            raise OAuthError("invalid_grant", "authorization code is unknown, used or expired")
        # Single use: a failed exchange burns the code too (prevents guessing).
        self._state["codes"].pop(digest, None)
        self._save()
        if row.get("revoked") is True or row.get("expires_at", 0) <= now:
            raise OAuthError("invalid_grant", "authorization code is expired")
        if row.get("client_id") != client.client_id:
            raise OAuthError("invalid_grant", "authorization code belongs to another client")
        if row.get("redirect_uri") != redirect_uri:
            raise OAuthError("invalid_grant", "redirect_uri does not match the authorization request")
        resource = body.get("resource")
        if isinstance(resource, str) and resource and resource.rstrip("/") not in (self.resource, self.public_url):
            raise OAuthError("invalid_target", "resource must be this MCP server's URL")
        expected = row.get("code_challenge", "")
        if not hmac.compare_digest(_pkce_challenge(verifier), expected):
            raise OAuthError("invalid_grant", "PKCE code_verifier does not match code_challenge")
        tokens = self._issue_tokens(client, row.get("scope", SCOPE), now)
        self._save()
        return tokens

    def _refresh(self, client: _Client, body: Mapping[str, Any], now: float) -> dict[str, Any]:
        token = body.get("refresh_token")
        if not isinstance(token, str) or not token:
            raise OAuthError("invalid_request", "refresh_token is required")
        digest = _hash_secret(token)
        row = self._state["refresh_tokens"].get(digest)
        if row is None or row.get("revoked") is True or row.get("expires_at", 0) <= now:
            raise OAuthError("invalid_grant", "refresh token is unknown, revoked or expired")
        if row.get("client_id") != client.client_id:
            raise OAuthError("invalid_grant", "refresh token belongs to another client")
        if "refresh_token" not in client.grant_types:
            raise OAuthError("unauthorized_client", "refresh_token grant was not registered for this client")
        scope = row.get("scope", SCOPE)
        requested = body.get("scope")
        if isinstance(requested, str) and requested.strip():
            asked = requested.split()
            if any(s not in scope.split() for s in asked):
                raise OAuthError("invalid_scope", "requested scope exceeds the original grant")
            scope = " ".join(dict.fromkeys(asked))
        # Persistent linking: the exact same refresh token is returned and kept.
        tokens = self._issue_tokens(client, scope, now, refresh=(token, digest))
        self._save()
        return tokens

    def revoke(self, body: Mapping[str, Any]) -> None:
        token = body.get("token")
        if not isinstance(token, str) or not token:
            raise OAuthError("invalid_request", "token is required")
        digest = _hash_secret(token)
        hint = body.get("token_type_hint")
        now = self._clock()
        with self._lock:
            self._cleanup(now)
            st = self._state
            order = (
                ("refresh_tokens", "access_tokens") if hint == "refresh_token" else ("access_tokens", "refresh_tokens")
            )
            changed = False
            for kind in order:
                row = st[kind].get(digest)
                if row is None:
                    continue
                changed = True
                if kind == "refresh_tokens":
                    row["revoked"] = True
                    for access in st["access_tokens"].values():
                        if access.get("refresh_hash") == digest:
                            access["revoked"] = True
                else:
                    row["revoked"] = True
                break
            if changed:
                self._save()

    def validate_access_token(self, token: str) -> dict[str, Any] | None:
        if not isinstance(token, str) or not token:
            return None
        digest = _hash_secret(token)
        now = self._clock()
        with self._lock:
            row = self._state["access_tokens"].get(digest)
            if not isinstance(row, dict) or row.get("revoked") is True or row.get("expires_at", 0) <= now:
                return None
            client = self.get_client(row.get("client_id"))
            if client is None:
                return None
            return {"client_id": client.client_id, "client_name": client.client_name, "scope": row.get("scope", SCOPE)}

    # ------------------------------------------------------------- HTTP handling
    @staticmethod
    def _json(data: Any, status: int = 200, headers: Mapping[str, str] | None = None) -> JSONResponse:
        out = {
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        }
        if headers:
            out.update(headers)
        return JSONResponse(data, status_code=status, headers=out)

    async def _body(self, request: Request) -> dict[str, Any]:
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            raise OAuthError("invalid_request", "request body is too large", status=413)
        ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if not raw:
            return {}
        if ctype == "application/json":
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise OAuthError("invalid_request", "body is not valid JSON") from None
            if not isinstance(data, dict):
                raise OAuthError("invalid_request", "body must be a JSON object")
            return data
        if ctype in ("application/x-www-form-urlencoded", ""):
            try:
                parsed = parse_qs(raw.decode("utf-8"), keep_blank_values=True, strict_parsing=False)
            except (ValueError, UnicodeDecodeError):
                raise OAuthError("invalid_request", "body is not valid form data") from None
            return {k: v[-1] for k, v in parsed.items() if v}
        raise OAuthError("invalid_request", "use application/x-www-form-urlencoded or application/json")

    def _ip(self, request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def _error_response(self, exc: OAuthError) -> Response:
        return self._json(
            {"error": exc.error, "error_description": exc.description}, status=exc.status, headers=exc.headers
        )

    async def handle_request(self, request: Request) -> Response:
        path = request.url.path.rstrip("/") or "/"
        method = request.method.upper()
        try:
            # --------------------------------------------------------- discovery
            if path in ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"):
                if method != "GET":
                    raise OAuthError("invalid_request", "use GET", status=405)
                return self._json(self.authorization_server_metadata())
            if path in ("/.well-known/oauth-protected-resource", "/.well-known/oauth-protected-resource/mcp"):
                if method != "GET":
                    raise OAuthError("invalid_request", "use GET", status=405)
                return self._json(self.protected_resource_metadata())
            # ------------------------------------------------------ registration
            if path == "/oauth/register":
                if method != "POST":
                    raise OAuthError("invalid_request", "use POST", status=405)
                body = await self._body(request)
                return self._json(self.register_client(body), status=201)
            # --------------------------------------------------------- authorize
            if path == "/oauth/authorize":
                if method == "GET":
                    params = {k: v for k, v in request.query_params.items()}
                    client, clean = self.validate_authorize(params)
                    with self._lock:
                        self._cleanup()
                        if len(self._csrf) >= 200:
                            oldest = min(self._csrf, key=lambda k: self._csrf[k]["expires_at"])
                            self._csrf.pop(oldest, None)
                        csrf = self._token_factory(24)
                        self._csrf[csrf] = {"params": dict(clean), "expires_at": self._clock() + CSRF_TTL_S}
                    return self._consent_page(client=client, params=clean, csrf=csrf)
                if method == "POST":
                    body = await self._body(request)
                    csrf = body.get("csrf_token")
                    with self._lock:
                        self._cleanup()
                        pending = self._csrf.get(csrf) if isinstance(csrf, str) else None
                    if not isinstance(pending, dict):
                        return self._json(
                            {
                                "error": "invalid_request",
                                "error_description": "consent form expired; reload the approval page",
                            },
                            status=400,
                        )
                    posted = {k: v for k, v in body.items() if k not in ("csrf_token", "pin")}
                    expected = pending["params"]
                    posted_clean = {
                        k: (posted.get(k) or "" if k in ("state", "resource") else posted.get(k)) for k in expected
                    }
                    if posted_clean != expected:
                        return self._json(
                            {
                                "error": "invalid_request",
                                "error_description": "authorization request changed; reload the approval page",
                            },
                            status=400,
                        )
                    client = self.get_client(expected.get("client_id"))
                    if client is None:
                        raise OAuthError("invalid_client", "unknown client_id")
                    now = self._clock()
                    ip = self._ip(request)
                    key = self._pin_key(client.client_id, ip)
                    with self._lock:
                        if self._pin_locked(key, now) or self._pin_locked(f"*|{ip}", now):
                            return self._consent_page(
                                client=client,
                                params=expected,
                                csrf=csrf,
                                error="Too many wrong PIN attempts. Wait 15 minutes, then reload this page and try again.",
                                status=429,
                            )
                        given = body.get("pin")
                        ok = isinstance(given, str) and hmac.compare_digest(
                            given.encode("utf-8"), self._pin.encode("utf-8")
                        )
                        if not ok:
                            locked = self._record_pin_failure(client.client_id, ip, now)
                            message = (
                                "Too many wrong PIN attempts. Wait 15 minutes, then reload this page and try again."
                                if locked
                                else "That PIN is not right. Check the Freefall terminal and try again."
                            )
                            return self._consent_page(
                                client=client, params=expected, csrf=csrf, error=message, status=429 if locked else 401
                            )
                        self._clear_pin_failures(client.client_id, ip)
                        self._csrf.pop(csrf, None)
                        code = self._issue_code(client, expected)
                    return self._redirect_with_code(expected, code)
                raise OAuthError("invalid_request", "use GET or POST", status=405)
            # ------------------------------------------------------------- token
            if path == "/oauth/token":
                if method != "POST":
                    raise OAuthError("invalid_request", "use POST", status=405)
                body = await self._body(request)
                return self._json(self.exchange_token(body))
            # ------------------------------------------------------------ revoke
            if path == "/oauth/revoke":
                if method != "POST":
                    raise OAuthError("invalid_request", "use POST", status=405)
                body = await self._body(request)
                self.revoke(body)
                return self._json({})
            raise OAuthError("not_found", "unknown OAuth endpoint", status=404)
        except OAuthError as exc:
            return self._error_response(exc)


def oauth_routes(provider: OAuthProvider) -> list[Any]:
    """Starlette routes for every OAuth/discovery path (with and without trailing slash)."""

    async def endpoint(request: Request) -> Response:
        return await provider.handle_request(request)

    from starlette.routing import Route

    paths = [
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp",
        "/oauth/register",
        "/oauth/authorize",
        "/oauth/token",
        "/oauth/revoke",
    ]
    routes: list[Any] = []
    for path in paths:
        for p in (path, path + "/"):
            routes.append(Route(p, endpoint=endpoint, methods=["GET", "POST", "OPTIONS"], include_in_schema=False))
    return routes


def install_oauth(app: Any, provider: OAuthProvider) -> Any:
    """Insert the OAuth/discovery routes at the front of a Starlette app's router."""
    for route in reversed(oauth_routes(provider)):
        app.router.routes.insert(0, route)
    return app
