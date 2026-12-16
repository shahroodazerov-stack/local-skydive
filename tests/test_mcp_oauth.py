"""Offline tests for the OAuth 2.1 MCP bridge used by Gemini custom apps."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from freefall.mcp import build
from freefall.mcp.oauth import (
    ACCESS_TTL_S,
    PIN_LOCKOUT_S,
    OAuthError,
    OAuthProvider,
    install_oauth,
    normalize_public_url,
    redirect_uri_allowed,
)

PUBLIC = "https://freefall-test.example.ts.net"
REDIRECT = "https://oauth-redirect.googleusercontent.com/r/freefall-test"
PIN = "246810"
VERIFIER = "v" * 64


def challenge(verifier: str = VERIFIER) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


@asynccontextmanager
async def oauth_app(tmp_path: Path, *, pin: str = PIN, clock=None, name: str = "state.json", **kw):
    kwargs = {"state_path": tmp_path / name}
    m = build(http=True, oauth=True, public_url=PUBLIC, pin=pin, **kwargs, **kw)
    if clock is not None:
        m.oauth_provider._clock = clock
    app = m.streamable_http_app()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=PUBLIC) as client:
            yield m, client


async def register(client: httpx.AsyncClient, redirect_uris=None, **extra) -> dict:
    body = {"client_name": "Gemini", "redirect_uris": redirect_uris or [REDIRECT], **extra}
    r = await client.post("/oauth/register", json=body)
    assert r.status_code == 201, r.text
    return r.json()


async def consent(client: httpx.AsyncClient, client_row: dict, *, redirect_uri: str = REDIRECT, scope="freefall"):
    params = {
        "response_type": "code",
        "client_id": client_row["client_id"],
        "redirect_uri": redirect_uri,
        "code_challenge": challenge(),
        "code_challenge_method": "S256",
        "scope": scope,
        "state": "xyz-state",
        "resource": f"{PUBLIC}/mcp",
    }
    r = await client.get("/oauth/authorize", params=params)
    assert r.status_code == 200, r.text
    csrf = re.search(r'name="csrf_token" value="([^"]+)"', r.text).group(1)
    form = {**params, "csrf_token": csrf, "pin": PIN}
    return params, csrf, form


async def authorize_code(client: httpx.AsyncClient, client_row: dict, **kw) -> tuple[dict, str]:
    params, _csrf, form = await consent(client, client_row, **kw)
    r = await client.post("/oauth/authorize", data=form)
    assert r.status_code == 302, r.text
    location = r.headers["location"]
    query = parse_qs(urlsplit(location).query)
    assert query["state"] == ["xyz-state"]
    return params, query["code"][0]


async def exchange(
    client: httpx.AsyncClient, client_id: str, params: dict, code: str, verifier: str = VERIFIER
) -> dict:
    r = await client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "redirect_uri": params["redirect_uri"],
            "code_verifier": verifier,
        },
    )
    assert r.status_code == 200, r.text
    return r.json()


async def mcp_tools(client: httpx.AsyncClient, token: str | None) -> httpx.Response:
    headers = [("Accept", "application/json, text/event-stream"), ("Content-Type", "application/json")]
    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))
    return await client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})


# --------------------------------------------------------------------- metadata
def test_public_url_validation():
    assert normalize_public_url("https://Example.ts.net/") == "https://Example.ts.net"
    assert normalize_public_url("http://127.0.0.1:8766/") == "http://127.0.0.1:8766"
    for bad in (
        "",
        "http://example.com",
        "https://x/path",
        "https://user:pw@x",
        "ftp://x",
        "https://x?q=1",
        "https://exa mple.com",
        "https://x.exa\nmple.com",
    ):
        with pytest.raises(ValueError):
            normalize_public_url(bad)


def test_redirect_uri_allowlist():
    for ok in (
        REDIRECT,
        "https://oauth-redirect.googleusercontent.com/a/123",
        "https://oauth-redirect-sandbox.googleusercontent.com/r/abc",
        "https://oauth-redirect-test.googleusercontent.com/a/x",
        "http://127.0.0.1:1234/cb",
        "http://localhost/cb",
        "http://[::1]:9999/cb",
    ):
        assert redirect_uri_allowed(ok), ok
    userinfo_redirect = "https://user" + chr(64) + "oauth-redirect.googleusercontent.com/r/x"
    for bad in (
        "https://evil.example/cb",
        "http://oauth-redirect.googleusercontent.com/r/abc",
        "https://oauth-redirect.googleusercontent.com/r/",
        "https://oauth-redirect.googleusercontent.com/other/x",
        "https://oauth-redirect.googleusercontent.com.evil.example/r/x",
        "http://127.0.0.1.evil.example/cb",
        "https://oauth-redirect.googleusercontent.com/r/x#frag",
        userinfo_redirect,
        "",
        42,
    ):
        assert not redirect_uri_allowed(bad), bad
    assert redirect_uri_allowed("https://anything.example/cb", allow_any=True)
    assert not redirect_uri_allowed("http://anything.example/cb", allow_any=True)


def test_provider_requires_a_real_pin(tmp_path):
    for bad in ("", "12345", "a" * 129, "abc\ndef12"):
        with pytest.raises(ValueError):
            OAuthProvider(PUBLIC, bad, state_path=tmp_path / "s.json")
    with pytest.raises(ValueError):
        OAuthProvider("http://public.example", "123456", state_path=tmp_path / "s.json")


def test_discovery_and_dcr_through_app(tmp_path):
    async def run():
        async with oauth_app(tmp_path) as (m, c):
            r = await c.get("/.well-known/oauth-authorization-server")
            assert r.status_code == 200
            meta = r.json()
            assert meta["issuer"] == PUBLIC
            assert meta["authorization_endpoint"] == PUBLIC + "/oauth/authorize"
            assert meta["token_endpoint"] == PUBLIC + "/oauth/token"
            assert meta["registration_endpoint"] == PUBLIC + "/oauth/register"
            assert "code" in meta["response_types_supported"]
            assert set(meta["grant_types_supported"]) >= {"authorization_code", "refresh_token"}
            assert meta["code_challenge_methods_supported"] == ["S256"]
            assert meta["scopes_supported"] == ["freefall"]
            assert r.headers["cache-control"] == "no-store"
            # Trailing slash and openid-configuration alias work too.
            assert (await c.get("/.well-known/oauth-authorization-server/")).json()["issuer"] == PUBLIC
            assert (await c.get("/.well-known/openid-configuration")).json()["issuer"] == PUBLIC
            pr = (await c.get("/.well-known/oauth-protected-resource")).json()
            assert pr["resource"] == PUBLIC + "/mcp" and pr["authorization_servers"] == [PUBLIC]
            assert (await c.get("/.well-known/oauth-protected-resource/mcp")).json()["resource"] == PUBLIC + "/mcp"

            row = await register(c)
            assert row["client_id"].startswith("ffc_")
            assert row["redirect_uris"] == [REDIRECT]
            assert row["token_endpoint_auth_method"] == "none"
            assert "client_id_issued_at" in row
            # loopback clients are allowed for local tools
            assert (
                await c.post("/oauth/register", json={"redirect_uris": ["http://127.0.0.1:9/cb"]})
            ).status_code == 201

            for body in (
                {"redirect_uris": ["https://evil.example/cb"]},
                {"redirect_uris": []},
                {"redirect_uris": [REDIRECT], "grant_types": ["client_credentials"]},
                {"redirect_uris": [REDIRECT], "response_types": ["token"]},
                {"redirect_uris": [REDIRECT], "token_endpoint_auth_method": "client_secret_basic"},
                {"redirect_uris": [REDIRECT], "scope": "admin"},
                {"redirect_uris": [REDIRECT, REDIRECT]},
            ):
                bad = await c.post("/oauth/register", json=body)
                assert bad.status_code == 400, (body, bad.text)
                assert bad.json()["error"].startswith("invalid_")
            assert (await c.get("/oauth/register")).status_code == 405
            assert (
                await c.post("/oauth/register", content=b"{bad", headers={"content-type": "application/json"})
            ).status_code == 400
            assert (await c.get("/oauth/nope")).status_code == 404

    asyncio.run(run())


# ----------------------------------------------------------------- full flow
def test_authorization_code_pkce_refresh_revoke_and_mcp_auth(tmp_path):
    async def run():
        async with oauth_app(tmp_path) as (m, c):
            row = await register(c, client_name="Gemini <script>alert(1)</script>")
            assert row["client_name"].startswith("Gemini")

            # /mcp is protected and points at protected-resource metadata.
            unauth = await mcp_tools(c, None)
            assert unauth.status_code == 401
            assert (
                f'resource_metadata="{PUBLIC}/.well-known/oauth-protected-resource"'
                in unauth.headers["www-authenticate"]
            )
            assert (await mcp_tools(c, "not-a-token")).status_code == 401

            # Consent page: escaped client name, PIN form, strict headers.
            params = {
                "response_type": "code",
                "client_id": row["client_id"],
                "redirect_uri": REDIRECT,
                "code_challenge": challenge(),
                "code_challenge_method": "S256",
                "scope": "freefall",
                "state": "s1",
            }
            page = await c.get("/oauth/authorize", params=params)
            assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
            assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
            assert "nosniff" == page.headers["x-content-type-options"]
            assert "<script>alert(1)</script>" not in page.text and "&lt;script&gt;" in page.text
            assert 'name="pin" type="password"' in page.text
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)

            # Wrong PIN: 401, page stays usable, no code issued.
            wrong = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": "000000"})
            assert wrong.status_code == 401 and "not right" in wrong.text
            # Bad CSRF / tampered request are refused.
            assert (
                await c.post("/oauth/authorize", data={**params, "csrf_token": "nope", "pin": PIN})
            ).status_code == 400
            tampered = {**params, "csrf_token": csrf, "pin": PIN, "scope": "other"}
            assert (await c.post("/oauth/authorize", data=tampered)).status_code == 400

            # Invalid authorize requests never reach the form.
            for bad in (
                {**params, "client_id": "ffc_unknown"},
                {**params, "redirect_uri": "https://evil.example/cb"},
                {**params, "response_type": "token"},
                {**params, "code_challenge": "too-short"},
                {**params, "code_challenge_method": "plain"},
                {**params, "scope": "admin"},
                {**params, "resource": "https://other.example/mcp"},
            ):
                r = await c.get("/oauth/authorize", params=bad)
                assert r.status_code == 400, bad

            good = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": PIN})
            assert good.status_code == 302
            location = good.headers["location"]
            assert location.startswith(REDIRECT + "?") and "state=s1" in location
            code = parse_qs(urlsplit(location).query)["code"][0]

            # PKCE / code checks.
            bad_verifier = await c.post(
                "/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": row["client_id"],
                    "code": code,
                    "redirect_uri": REDIRECT,
                    "code_verifier": "x" * 64,
                },
            )
            assert bad_verifier.status_code == 400 and bad_verifier.json()["error"] == "invalid_grant"
            # The failed exchange burned the single-use code.
            reused = await c.post(
                "/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": row["client_id"],
                    "code": code,
                    "redirect_uri": REDIRECT,
                    "code_verifier": VERIFIER,
                },
            )
            assert reused.status_code == 400 and reused.json()["error"] == "invalid_grant"

            params2, code2 = await authorize_code(c, row)
            tokens = await exchange(c, row["client_id"], params2, code2)
            assert tokens["token_type"] == "Bearer" and tokens["expires_in"] == ACCESS_TTL_S
            assert tokens["scope"] == "freefall" and tokens["refresh_token"] and tokens["access_token"]
            assert (await c.post("/oauth/token", data={"grant_type": "authorization_code"})).status_code == 401

            # Authorized /mcp sees all 9 tools with explicit Gemini-safe annotations.
            ok = await mcp_tools(c, tokens["access_token"])
            assert ok.status_code == 200, ok.text
            assert "freefall_observe" in ok.text and "freefall_run_task" in ok.text
            tools = json.loads(ok.text.split("data:", 1)[1])["result"]["tools"]
            assert len(tools) == 9
            by_name = {t["name"]: t for t in tools}
            for t in tools:
                ann = t["annotations"]
                for key in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"):
                    assert isinstance(ann[key], bool), (t["name"], key)
            assert by_name["freefall_observe"]["annotations"]["readOnlyHint"] is True
            assert by_name["freefall_run_task"]["annotations"]["destructiveHint"] is True
            assert by_name["freefall_run_task"]["annotations"]["openWorldHint"] is True
            assert by_name["freefall_act"]["annotations"]["destructiveHint"] is True
            assert by_name["freefall_point"]["annotations"]["openWorldHint"] is True
            assert by_name["freefall_stop"]["annotations"]["destructiveHint"] is True

            # Refresh: new access token, the exact same refresh token (persistent linking).
            refreshed = await c.post(
                "/oauth/token",
                data={
                    "grant_type": "refresh_token",
                    "client_id": row["client_id"],
                    "refresh_token": tokens["refresh_token"],
                },
            )
            assert refreshed.status_code == 200, refreshed.text
            new = refreshed.json()
            assert new["refresh_token"] == tokens["refresh_token"]
            assert new["access_token"] != tokens["access_token"]
            assert (await mcp_tools(c, new["access_token"])).status_code == 200
            # Wrong client cannot refresh or use the token.
            other = await register(c, redirect_uris=["http://localhost:5555/cb"])
            assert (
                await c.post(
                    "/oauth/token",
                    data={
                        "grant_type": "refresh_token",
                        "client_id": other["client_id"],
                        "refresh_token": tokens["refresh_token"],
                    },
                )
            ).status_code == 400

            # Revoke the refresh token: it and access tokens issued from it stop working.
            rv = await c.post(
                "/oauth/revoke", data={"token": tokens["refresh_token"], "token_type_hint": "refresh_token"}
            )
            assert rv.status_code == 200 and rv.json() == {}
            assert (await mcp_tools(c, new["access_token"])).status_code == 401
            again = await c.post(
                "/oauth/token",
                data={
                    "grant_type": "refresh_token",
                    "client_id": row["client_id"],
                    "refresh_token": tokens["refresh_token"],
                },
            )
            assert again.status_code == 400 and again.json()["error"] == "invalid_grant"
            # Unknown tokens revoke cleanly (RFC 7009).
            assert (await c.post("/oauth/revoke", json={"token": "unknown"})).status_code == 200

    asyncio.run(run())


def test_wrong_pin_locks_out_then_recovers(tmp_path):
    async def run():
        now = [1000.0]
        async with oauth_app(tmp_path, clock=lambda: now[0]) as (m, c):
            row = await register(c)
            params, _csrf, _form = await consent(c, row)
            r = await c.get("/oauth/authorize", params=params)
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', r.text).group(1)
            statuses = []
            for _ in range(5):
                rr = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": "999999"})
                statuses.append(rr.status_code)
            assert statuses == [401, 401, 401, 401, 429]
            # Even the right PIN is refused while locked.
            locked = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": PIN})
            assert locked.status_code == 429
            # After the lockout and a fresh consent page, the right PIN works.
            now[0] += PIN_LOCKOUT_S + 1
            r2 = await c.get("/oauth/authorize", params=params)
            csrf2 = re.search(r'name="csrf_token" value="([^"]+)"', r2.text).group(1)
            ok = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf2, "pin": PIN})
            assert ok.status_code == 302

    asyncio.run(run())


def test_access_token_expiry(tmp_path):
    now = [5000.0]

    def tick():
        return now[0]

    provider = OAuthProvider(PUBLIC, PIN, state_path=tmp_path / "state.json", clock=tick)
    row = provider.register_client({"redirect_uris": [REDIRECT]})
    client = provider.get_client(row["client_id"])
    assert client is not None
    # Exercise the token internals directly: issue a code, exchange, then expire it.
    params = {
        "client_id": row["client_id"],
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "code_challenge": challenge(),
        "code_challenge_method": "S256",
        "scope": "freefall",
        "state": "",
        "resource": "",
    }
    _c, clean = provider.validate_authorize(params)
    code = provider._issue_code(client, clean)
    tokens = provider.exchange_token(
        {
            "grant_type": "authorization_code",
            "client_id": row["client_id"],
            "code": code,
            "redirect_uri": REDIRECT,
            "code_verifier": VERIFIER,
        }
    )
    assert provider.validate_access_token(tokens["access_token"]) is not None
    now[0] += ACCESS_TTL_S + 1
    assert provider.validate_access_token(tokens["access_token"]) is None
    expired = provider.exchange_token(
        {"grant_type": "refresh_token", "client_id": row["client_id"], "refresh_token": tokens["refresh_token"]}
    )
    assert expired["refresh_token"] == tokens["refresh_token"]


def test_state_is_private_hashed_and_persisted(tmp_path):
    state = tmp_path / "private" / "oauth.json"
    provider = OAuthProvider(PUBLIC, PIN, state_path=state)
    row = provider.register_client({"redirect_uris": [REDIRECT], "client_name": "Gemini"})
    client = provider.get_client(row["client_id"])
    params = {
        "client_id": row["client_id"],
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "code_challenge": challenge(),
        "code_challenge_method": "S256",
        "scope": "freefall",
        "state": "",
        "resource": "",
    }
    _c, clean = provider.validate_authorize(params)
    code = provider._issue_code(client, clean)
    tokens = provider.exchange_token(
        {
            "grant_type": "authorization_code",
            "client_id": row["client_id"],
            "code": code,
            "redirect_uri": REDIRECT,
            "code_verifier": VERIFIER,
        }
    )
    raw = state.read_text(encoding="utf-8")
    for secret in (PIN, tokens["access_token"], tokens["refresh_token"], code):
        assert secret not in raw
    if os.name == "posix":
        assert state.stat().st_mode & 0o077 == 0
        assert state.parent.stat().st_mode & 0o077 == 0
    data = json.loads(raw)
    assert len(data["refresh_tokens"]) == 1 and len(data["access_tokens"]) == 1

    # A restarted bridge keeps clients, refresh tokens and access tokens.
    again = OAuthProvider(PUBLIC, PIN, state_path=state)
    assert again.get_client(row["client_id"]) is not None
    assert again.validate_access_token(tokens["access_token"]) is not None
    refreshed = again.exchange_token(
        {"grant_type": "refresh_token", "client_id": row["client_id"], "refresh_token": tokens["refresh_token"]}
    )
    assert refreshed["refresh_token"] == tokens["refresh_token"]
    # The old access token was persisted and still validates after restart (no revocation on refresh).
    assert again.validate_access_token(tokens["access_token"]) is not None
    assert again.validate_access_token(refreshed["access_token"]) is not None


def test_build_rejects_bad_oauth_configuration(tmp_path):
    with pytest.raises(ValueError, match="HTTP"):
        build(oauth=True, public_url=PUBLIC, pin=PIN, state_path=tmp_path / "s.json")
    with pytest.raises(ValueError):
        build(http=True, oauth=True, public_url="http://public.example", pin=PIN, state_path=tmp_path / "s.json")
    with pytest.raises(ValueError, match="PIN"):
        build(http=True, oauth=True, public_url=PUBLIC, pin="123", state_path=tmp_path / "s.json")
    # Static token mode is untouched: still needs FREEFALL_MCP_TOKEN.
    import os

    old = os.environ.pop("FREEFALL_MCP_TOKEN", None)
    try:
        with pytest.raises(ValueError, match="FREEFALL_MCP_TOKEN"):
            build(http=True).streamable_http_app()
    finally:
        if old is not None:
            os.environ["FREEFALL_MCP_TOKEN"] = old


def test_install_oauth_helper_reaches_routes(tmp_path):
    from starlette.applications import Starlette

    provider = OAuthProvider(PUBLIC, PIN, state_path=tmp_path / "s.json")
    app = Starlette()
    assert install_oauth(app, provider) is app
    assert sum(1 for r in app.router.routes if getattr(r, "path", "").startswith("/oauth/")) == 8


def test_oauth_routes_do_not_bypass_mcp_auth(tmp_path):
    async def run():
        async with oauth_app(tmp_path) as (m, c):
            # OAuth public endpoints are reachable without auth, /mcp is not.
            assert (await c.get("/oauth/token")).status_code == 405
            assert (await c.get("/.well-known/nope")).status_code == 404
            assert m.oauth_provider.is_public_path("/oauth/token")
            assert not m.oauth_provider.is_public_path("/oauth/not-a-route")
            assert not m.oauth_provider.is_public_path("/oauth/../mcp")
            assert not m.oauth_provider.is_public_path("/oauth/%2e%2e/mcp")
            assert not m.oauth_provider.is_public_path("/oauth/%252e%252e/mcp")
            assert not m.oauth_provider.is_public_path("/oauth\\..\\mcp")
            assert (await c.get("/oauth/%252e%252e/mcp")).status_code == 401
            assert (await c.get("/oauth/not-a-route")).status_code == 404
            r = await c.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={})
            assert r.status_code == 401
            # Static token mode still accepts its FREEFALL_MCP_TOKEN (tested in test_server.py).
            assert m.oauth_provider is not None

    asyncio.run(run())


def test_state_file_symlink_refused_and_loose_permissions_tightened(tmp_path):
    state = tmp_path / "oauth.json"
    provider = OAuthProvider(PUBLIC, PIN, state_path=state)
    row = provider.register_client({"redirect_uris": [REDIRECT]})
    if os.name == "posix":
        state.chmod(0o644)
    again = OAuthProvider(PUBLIC, PIN, state_path=state)
    assert again.get_client(row["client_id"]) is not None
    if os.name == "posix":
        assert state.stat().st_mode & 0o077 == 0

    link = tmp_path / "link.json"
    try:
        link.symlink_to(state)
    except OSError:
        pytest.skip("symlinks are not available here")
    with pytest.raises(ValueError, match="symlink"):
        OAuthProvider(PUBLIC, PIN, state_path=link)


def test_identity_only_registration_can_request_core_scope(tmp_path):
    provider = OAuthProvider(PUBLIC, PIN, state_path=tmp_path / "state.json")
    row = provider.register_client(
        {"redirect_uris": [REDIRECT], "client_name": "Gemini", "scope": "openid profile email"}
    )
    assert "issued_at" not in row and row["scope"] == "openid profile email"
    params = {
        "client_id": row["client_id"],
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "code_challenge": challenge(),
        "code_challenge_method": "S256",
        "scope": "freefall",
        "state": "s",
        "resource": f"{PUBLIC}/mcp",
    }
    client, clean = provider.validate_authorize(params)
    assert client.client_id == row["client_id"]
    assert clean["scope"] == "freefall"
    with pytest.raises(OAuthError) as exc:
        provider.validate_authorize({**params, "scope": "admin"})
    assert exc.value.error == "invalid_scope"


def test_client_without_refresh_grant_gets_no_refresh_token(tmp_path):
    now = [1000.0]
    provider = OAuthProvider(PUBLIC, PIN, state_path=tmp_path / "state.json", clock=lambda: now[0])
    row = provider.register_client({"redirect_uris": [REDIRECT], "grant_types": ["authorization_code"]})
    client = provider.get_client(row["client_id"])
    assert client is not None
    params = {
        "client_id": row["client_id"],
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "code_challenge": challenge(),
        "code_challenge_method": "S256",
        "scope": "freefall",
        "state": "",
        "resource": "",
    }
    _client, clean = provider.validate_authorize(params)
    code = provider._issue_code(client, clean)
    tokens = provider.exchange_token(
        {
            "grant_type": "authorization_code",
            "client_id": row["client_id"],
            "code": code,
            "redirect_uri": REDIRECT,
            "code_verifier": VERIFIER,
        }
    )
    assert "refresh_token" not in tokens and tokens["access_token"]

    # Even if a refresh token row exists, a client without the grant cannot use it.
    full = provider.register_client({"redirect_uris": [REDIRECT]})
    full_client = provider.get_client(full["client_id"])
    assert full_client is not None
    issued = provider._issue_tokens(full_client, "freefall", now[0])
    full_client.grant_types = ["authorization_code"]
    with pytest.raises(OAuthError) as exc:
        provider._refresh(full_client, {"refresh_token": issued["refresh_token"]}, now[0] + 1)
    assert exc.value.error == "unauthorized_client"


def test_successful_pin_clears_the_global_ip_counter(tmp_path):
    async def run():
        async with oauth_app(tmp_path) as (_m, c):
            row = await register(c)
            params, _csrf, _form = await consent(c, row)
            page = await c.get("/oauth/authorize", params=params)
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
            for _ in range(4):
                wrong = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": "999999"})
                assert wrong.status_code == 401
            page = await c.get("/oauth/authorize", params=params)
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
            ok = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": PIN})
            assert ok.status_code == 302
            # Four fresh wrong attempts must not immediately trip the IP lockout.
            page = await c.get("/oauth/authorize", params=params)
            csrf = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
            for _ in range(4):
                wrong = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": "999999"})
                assert wrong.status_code == 401
            last = await c.post("/oauth/authorize", data={**params, "csrf_token": csrf, "pin": "999999"})
            assert last.status_code == 429

    asyncio.run(run())


def test_access_token_table_is_bounded(tmp_path, monkeypatch):
    import freefall.mcp.oauth as oauth_mod

    monkeypatch.setattr(oauth_mod, "MAX_ACCESS_TOKENS", 2)
    now = [1000.0]
    provider = OAuthProvider(PUBLIC, PIN, state_path=tmp_path / "state.json", clock=lambda: now[0])
    row = provider.register_client({"redirect_uris": [REDIRECT], "grant_types": ["authorization_code"]})
    client = provider.get_client(row["client_id"])
    assert client is not None

    def issue():
        params = {
            "client_id": row["client_id"],
            "redirect_uri": REDIRECT,
            "response_type": "code",
            "code_challenge": challenge(),
            "code_challenge_method": "S256",
            "scope": "freefall",
            "state": "",
            "resource": "",
        }
        _c, clean = provider.validate_authorize(params)
        code = provider._issue_code(client, clean)
        now[0] += 1
        return provider.exchange_token(
            {
                "grant_type": "authorization_code",
                "client_id": row["client_id"],
                "code": code,
                "redirect_uri": REDIRECT,
                "code_verifier": VERIFIER,
            }
        )

    first, second, third = issue(), issue(), issue()
    assert provider.validate_access_token(first["access_token"]) is None
    assert provider.validate_access_token(second["access_token"]) is not None
    assert provider.validate_access_token(third["access_token"]) is not None
