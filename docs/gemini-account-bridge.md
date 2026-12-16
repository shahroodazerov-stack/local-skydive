# Use your Gemini account with Freefall (Gemini app bridge)

This guide lets the **Gemini app** on your Google account plan and start work on your Mac through Freefall. It uses the **Gemini app's own quota** (Google AI Plus, Pro, Ultra or an eligible free account), not Antigravity quota.

Freefall still does the acting. Every click, key and type command goes through Freefall's safety gate, works in Dry-run, Background, Drive or Guide mode, asks before sending, deleting, paying or entering credentials, and stops with Esc twice.

> Status as of 16 December 2026. Google changes Gemini's connected-app rules often. If a menu name has changed, use [Gemini Apps Developer Mode](https://gemini.google.com/devmode), which exposes the same custom MCP app flow.

## Why a bridge, not a Gemini login

Three facts shape this design:

1. **Gemini CLI does not serve consumer Google accounts.** Since 18 June 2026, Gemini CLI stopped accepting "Login with Google" for free, Google AI Pro and Google AI Ultra accounts. Those accounts were moved to Antigravity CLI (`agy`), which uses Antigravity quota. Freefall does not try to read or reuse Antigravity credentials, and it does not pretend a consumer Gemini CLI sign-in still works.
2. **Gemini Apps accepts custom remote MCP servers.** A Gemini account can add a custom connected app that points at a public HTTPS MCP endpoint. Gemini discovers OAuth 2.1 metadata, registers itself with Dynamic Client Registration (DCR), and runs an authorization code flow with PKCE (S256).
3. **The Gemini Mac app does not document adding custom MCP apps itself.** Google documents custom apps in Gemini on the web (`Settings > Connected Apps > Custom apps`) and in Gemini Apps Developer Mode (`gemini.google.com/devmode`). Connected apps belong to the Google Account, so they appear on whichever Gemini surfaces Google lists them on. If the Mac app does not show your Freefall custom app yet, register it on the web and use Gemini in the browser, or use Gemini's own built-in Computer Use. The built-in Computer Use is separate from Freefall and has its own plan and region requirements.

The bridge therefore flips the usual direction: **Gemini is the planner; Freefall is the local executor.** Gemini calls Freefall's MCP tools; Freefall executes them safely on your Mac.

## What you need

- A Mac with Freefall running: `freefall serve` or the Freefall app connected to a brain. `freefall gemini-bridge` starts its own local MCP bridge; with a brain connected, the tools drive the app. With no app connected, the bridge starts a local session (dry-run only unless the app grants a mode).
- A **personal Google account**, age 18+, using Gemini in English in the **United States** for custom apps (Google's current requirement; Developer Mode follows the same account rules). History must be on. Work and school accounts are not supported for custom apps.
- Gemini on the web open at [gemini.google.com](https://gemini.google.com) (or [Developer Mode](https://gemini.google.com/devmode)) to add the custom app.
- One public HTTPS route to this Mac:
  - **Cloudflare quick tunnel** (easiest): install `cloudflared` (`brew install cloudflared`), then `--tunnel cloudflared` or `--tunnel auto`.
  - **Tailscale Funnel** (stable URL): install Tailscale, enable HTTPS and MagicDNS, and Funnel for this Mac, then `--tunnel tailscale`.
  - **Your own HTTPS reverse proxy or named tunnel**: pass `--tunnel none --public-url https://your-host`.
- Python dependencies are already in Freefall; no new packages are needed.

## Start the bridge

```bash
freefall gemini-bridge --tunnel auto
```

A stable URL is better for day-to-day use because you add the custom app once:

```bash
freefall gemini-bridge --tunnel tailscale
# or, with a named Cloudflare tunnel / reverse proxy that forwards to 127.0.0.1:8766:
freefall gemini-bridge --tunnel none --public-url https://freefall.example.com
```

Before the server opens, the terminal prints:

```
Freefall — Gemini account bridge
MCP Server URL: https://your-host/mcp
Pairing PIN: 123456    (shown only here; enter it once on Freefall's approval page)
...
```

Keep this terminal open. `Ctrl+C` stops the bridge and the tunnel.

A Cloudflare **quick** tunnel gets a new `*.trycloudflare.com` URL every run. When the URL changes, add or re-link the custom app in Gemini with the new URL. Tailscale Funnel, a named Cloudflare tunnel and your own reverse proxy keep one stable URL.

### Add it in Gemini

1. Open Gemini on the web. Go to **Settings → Connected Apps → Custom apps** (wording may differ by rollout), or open **Gemini Apps Developer Mode** at <https://gemini.google.com/devmode> and choose **+ Create new**.
2. Enter the **MCP Server URL** printed by the bridge: `https://your-host/mcp`.
3. Leave client ID and secret empty. Freefall supports Dynamic Client Registration, which Gemini uses automatically. If you want to fill them in by hand, use a manually registered client from `POST /oauth/register`; an OAuth client secret is not required by this server.
4. Accept the security notice and choose **Connect**.
5. Gemini opens Freefall's approval page. Check that the app name and "Returns to" host are expected, enter the **Pairing PIN** from your terminal, and click **Approve connection**.
6. In a Gemini chat, type `@Freefall` and ask for something, for example `@Freefall take a screenshot and tell me what is on the screen`. Start with a read-only request (`freefall_observe`, `freefall_tasks`) before asking for actions.

The Gemini side shows Freefall's 9 tools with safety annotations: read-only tools are marked read-only; tools that act on your Mac are marked destructive and open-world, so Gemini's own safety layer can also ask before calling them.

## What the bridge exposes

| Endpoint | Purpose |
|---|---|
| `https://your-host/mcp` | MCP Streamable HTTP endpoint; requires `Authorization: Bearer <access token>` (or a valid `FREEFALL_MCP_TOKEN` if you set one) |
| `/.well-known/oauth-authorization-server` | OAuth 2.1 metadata Gemini discovers first (`issuer`, authorization/token/registration/revocation endpoints, `S256`, scopes) |
| `/.well-known/openid-configuration` | Same metadata for clients that try this alias |
| `/.well-known/oauth-protected-resource` (and `/mcp`) | Protected-resource metadata (`resource`, `authorization_servers`, scopes) |
| `POST /oauth/register` | Dynamic Client Registration; only Google's Gemini callback hosts and loopback redirects are accepted |
| `GET/POST /oauth/authorize` | Freefall's local consent page with the pairing PIN |
| `POST /oauth/token` | Authorization code + PKCE exchange, and refresh token grant |
| `POST /oauth/revoke` | Revoke an access or refresh token |

OAuth state lives in `~/.freefall/mcp-oauth.json` (folder `0700`, file `0600`). Only SHA-256 hashes of authorization codes, access tokens and refresh tokens are stored, so a restarted bridge keeps clients and refresh tokens without keeping usable secrets on disk. Access tokens last 1 hour. Refresh tokens last 30 days and are **not rotated** when refreshed, as Google's persistent-linking guide recommends. Revoking a refresh token also revokes every access token issued from it.

## Security

- **The PIN is the second factor.** A public tunnel URL alone cannot get an access token. The approval page asks for the PIN printed only on your Mac. Five wrong PIN attempts lock that client/IP out for 15 minutes. A new PIN is generated for each `freefall gemini-bridge` run unless you pass `--pin`.
- **Redirect allowlist.** Dynamic Client Registration accepts only Google's Gemini OAuth redirect hosts (`oauth-redirect.googleusercontent.com`, `-sandbox`, `-test`, paths `/r/...` and `/a/...`) and loopback redirects. All other redirect URIs are rejected.
- **PKCE S256 is mandatory.** Authorization codes are single-use and expire after 5 minutes. A failed code exchange burns the code.
- **Consent page protections.** The page shows the client name and return host, escapes all dynamic text, sends a CSRF token, and uses `Cache-Control: no-store`, a strict Content-Security-Policy, `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`.
- **Loopback only.** The local server binds to `127.0.0.1`. The tunnel or reverse proxy is the only public entrance. Stop the bridge (`Ctrl+C`) when you are done.
- **Freefall's safety stays in force.** OAuth tokens only let Gemini call the MCP tools. Those tools still use the connected app's mode (Dry-run, Background, Drive or Guide), the safety gate, confirmation prompts for irreversible actions, and Esc twice. `freefall_set_mode` never grants Drive consent. Use Dry-run or Background first. Anyone with a valid token can see screen captures through `freefall_observe`, so treat the pairing PIN like a password.
- **No secret logs.** Tokens, authorization codes and the PIN are never written to the OAuth state file, HTML or error messages. The PIN is printed once on your local terminal.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Gemini says it cannot connect to the MCP server | The bridge must be running and the tunnel must forward to `127.0.0.1:8766`. Open `https://your-host/.well-known/oauth-authorization-server` in a browser: it must return 200 JSON. |
| Gemini says OAuth discovery failed | Use the exact `https://.../mcp` URL printed by the bridge. Discovery must be reachable at the host root; `--public-url` must not include a path. |
| Approval page never opens or PIN fails | Open the `MCP Server URL` origin in a browser and finish the flow again from Gemini. Check the terminal for the current PIN. After five wrong PINs, wait 15 minutes (or restart the bridge for a new PIN) and reload the approval page. |
| Worked, then stopped after an hour | Access tokens expire after 1 hour. Gemini normally refreshes automatically. If it does not, remove and re-add the custom app, or reconnect it. |
| Quick tunnel URL changed | Add the new `https://...trycloudflare.com/mcp` URL in Gemini again, or switch to Tailscale Funnel / a named tunnel with `--public-url`. |
| `no tunnel tool found` | Install `cloudflared` (`brew install cloudflared`) or Tailscale with Funnel, or run with `--tunnel none --public-url https://your-host`. |
| Gemini app does not list Custom apps | Register the custom app in Gemini on the web or Developer Mode. The Mac app's own Computer Use is a separate Google feature; Freefall cannot enable or change it. |
| `freefall_run_task` says no app is connected | Start Freefall.app or `freefall serve` first so the bridge drives your real mode and screen. Without a connected app, the MCP server uses a local dry-run session. |

## What this is not

- It is not a way to use Antigravity quota, and it does not touch Antigravity's sign-in files.
- It is not a way to make the Gemini Mac app execute arbitrary code by itself. Gemini calls Freefall's MCP tools; Freefall executes them locally under its own safety rules.
- It is not a public service to leave running unattended. Run it when you need it and stop it with `Ctrl+C`.

## Related

- Freefall MCP tools and local stdio/HTTP setup: [README: Use it from other agents (MCP)](../README.md#use-it-from-other-agents-mcp)
- Freefall safety: [README: Safety](../README.md#safety)
- Google Connected Apps Platform: [OAuth 2.1 implementation guide](https://developers.google.com/connected-apps/mcp/oauth) and [Developer Mode](https://developers.google.com/connected-apps/mcp/dev-mode/usage)
- Google's Gemini CLI transition notice: [An important update: transitioning Gemini CLI to Antigravity CLI](https://developers.googleblog.com/an-important-update-transitioning-gemini-cli-to-antigravity-cli)
