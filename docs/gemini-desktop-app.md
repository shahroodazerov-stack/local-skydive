# Gemini desktop app and your Gemini account

This page explains how to use Freefall with a personal Gemini account, including
from the Gemini desktop app for Mac, without spending Antigravity quota.

## What works today

- **Gemini Link (new): the desktop app as your voice, Freefall as the hands.**
  `freefall gemini-link` (or `gemini_link = true` in the brain, set by
  `freefall setup`) reads the Gemini Mac app's conversation through
  Accessibility, with on-device OCR as a fallback, and turns "Freefall, ..."
  lines and Gemini's `FREEFALL:` replies into Freefall tasks planned by your
  configured model, such as Qwen in your Colab. It works in the desktop app,
  on your own account and Gemini plan, and only reads the app. See
  [gemini-link.md](gemini-link.md).
- **The Gemini desktop app's own Computer Use.** Google's Mac app can click,
  type and fill forms in its own isolated window. You start tasks in Gemini, not
  in Freefall. It requires an eligible personal Google Account and Google AI
  Plus, Pro or Ultra plan, is available in English in a limited set of
  countries (United States, India, Japan and Korea at launch), and is not a
  public API. Freefall does not control or replace it.
- **Freefall as a Gemini connected app.** Gemini Apps accepts custom connected
  apps that speak the Model Context Protocol (MCP). Freefall's MCP server can
  expose screen observation, task running, direct actions, task status, the
  decision helper and stop over MCP. When Gemini calls those tools, Freefall
  still runs its own safety gate, modes and confirmations on your Mac.
- **The Gemini Mac app and custom connected apps.** Google documents adding
  custom MCP apps through Gemini on the web: **Settings > Connected Apps >
  Custom apps**, or **Gemini Apps Developer Mode** at
  [gemini.google.com/devmode](https://gemini.google.com/devmode). Google does
  **not** document custom MCP registration inside the Mac desktop app. Add the
  app on the web or in Developer Mode first. If the desktop app then shows your
  Google Account's connected apps, use it there; if it does not, use
  `gemini.google.com` or the desktop app's own Computer Use.

## Why not a "Sign in with Google" Gemini CLI route?

On **18 June 2026**, Google stopped serving consumer Google-account sign-in for
Gemini CLI: free accounts, Google AI Pro and Google AI Ultra accounts could no
longer use **Login with Google** in Gemini CLI or the Gemini Code Assist IDE
extensions. Consumers were moved to the Antigravity family (`agy`), which uses
Antigravity quota. Existing Gemini Code Assist Standard/Enterprise seats, paid
Gemini API keys and Vertex AI kept working in Gemini CLI, but none of those is
the consumer Gemini plan the user wants to use here.

Freefall therefore does not offer a "Gemini CLI Google login" provider, and it
does not wrap Antigravity and call that Gemini. Instead, the Gemini account
route below connects Freefall to Gemini Apps as a custom connected app. That
runs on your normal Gemini Apps surface and does not use Antigravity quota.

Source: [Gemini Code Assist consumer accounts](https://developers.google.com/gemini-code-assist/docs/set-up-gemini)
and the [Gemini CLI headless docs](https://geminicli.com/docs/cli/headless).

## Route A (recommended): Freefall as a Gemini connected app

This flips the direction: Gemini is the assistant you talk to, and Freefall is
the local tool that sees your screen and acts on your Mac. Freefall does not
need a Gemini API key for this route.

### 1. Start the bridge on the Mac

```bash
freefall gemini-app status          # checks the Gemini app and tunnel tools
freefall gemini-bridge --tunnel cloudflared
```

`freefall gemini-bridge` starts the local Freefall MCP server with OAuth 2.1 and
opens a public HTTPS tunnel. You can also use `--tunnel tailscale`, or
`--public-url https://your-domain/mcp` when you already have an HTTPS reverse
proxy or tunnel to local port 8766. If `status` says `cloudflared` or `tailscale`
is missing, install one of them first.

The command prints two things you need:

1. **The public MCP URL**, which ends in `/mcp`, such as
   `https://abc-def.trycloudflare.com/mcp`.
2. **A pairing PIN**, shown only in your local terminal and asked once on the
   OAuth consent page.

Keep the terminal open. The bridge is reachable only while it runs. Use a stable
URL for everyday use: Tailscale Funnel or a named Cloudflare tunnel keeps the
same hostname. A Cloudflare quick tunnel gets a new hostname each start, so you
must reconnect the custom app in Gemini after a restart.

### 2. Add the custom app in Gemini

On a computer (the phone Gemini app cannot add custom MCP apps):

1. Open [gemini.google.com](https://gemini.google.com) and go to **Settings >
   Connected Apps > Custom apps**. If you are testing a new bridge, open
   **Developer Mode** at [gemini.google.com/devmode](https://gemini.google.com/devmode)
   and choose **Create new**.
2. Enter the public HTTPS MCP URL. It must start with `https://` and end in
   `/mcp`. OAuth credentials can stay empty when the server supports Dynamic
   Client Registration; Freefall's bridge does.
3. Review the warning that the app is not reviewed by Google, accept it, and
   continue.
4. Gemini opens Freefall's consent page in your browser. Check that it shows the
   app name and the Google redirect host, enter the **pairing PIN** from your
   terminal, and approve.
5. Gemini saves the app and lists Freefall's tools. If tools changed, use
   **Sync schema** in Developer Mode.

### 3. Use it in Gemini chat

Type `@` and pick Freefall, then ask for what you want:

```text
@Freefall observe my screen
@Freefall run a task: open Safari and search for the weather
@Freefall stop
```

Start with `observe` or a simple read-only request, then try a dry-run task.
Every action still goes through Freefall's safety gate: confirmations before
sending, deleting, paying or entering credentials; Dry-run, Background, Drive
and Guide modes; and password fields are never read. In the Freefall app, press
**Esc twice** to stop a running task. In Gemini, call `@Freefall stop` to stop
the planner and cancel pending commands.

### 4. Using the Gemini desktop app

- Add the custom app through Gemini on the web or Developer Mode first.
- If the Mac desktop app shows your account's connected apps, choose
  `@Freefall` there like on the web.
- If it does not, use `gemini.google.com` in your browser for the Freefall
  route, or use the desktop app's own Computer Use feature for tasks it covers.
- The desktop app's built-in Computer Use is separate from Freefall. It works in
  its own window with its own permissions and approvals; Freefall's bridge does
  not automate the desktop app's user interface to get around its limits.

### Requirements and limits

- Gemini Apps custom connected apps require a **personal Google Account** (not
  work or school), age **18+**, **United States**, **English**, and **History
  (Keep Activity)** on. These requirements come from Google's Connected Apps
  documentation and can change; check the current page for your account.
- Google's servers must reach the bridge's HTTPS URL from the public internet.
  Anyone who finds the URL still needs an OAuth token from the consent flow,
  which needs the pairing PIN.
- The bridge exposes screenshots of your screen and lets Gemini send input to
  your Mac through Freefall while it runs. Stop the bridge with `Ctrl+C` when
  you are done.
- Disconnect Freefall in Gemini's Connected Apps settings or in
  [your Google Account connections](https://myaccount.google.com/connections).
  The bridge supports token revocation; existing tokens stop working.
- `freefall gemini-bridge` and the OAuth endpoints are served by Freefall on
  `127.0.0.1`; the tunnel forwards only to that local server. OAuth uses PKCE
  (S256), Dynamic Client Registration, short-lived access tokens and refresh
  tokens, with the pairing PIN and rate limiting on the consent page.

Official references:
[Use Gemini to work with apps on your Mac](https://support.google.com/gemini/answer/18956635),
[Automate Mac tasks with Gemini computer use](https://blog.google/innovation-and-ai/products/gemini-app/computer-use-mac),
[Gemini Apps Developer Mode](https://developers.google.com/connected-apps/mcp/dev-mode/usage),
and the [Connected Apps OAuth 2.1 guide](https://developers.google.com/connected-apps/mcp/oauth).

## Route B: the Gemini desktop app's own Computer Use

If your account is eligible, you can use the Gemini Mac app directly:

1. Install the Gemini app from [gemini.google/desktop](https://gemini.google/desktop/).
2. Open **Gemini > Settings > Computer use** (or press `⌘,`) and allow Gemini to
   work with applications.
3. Give it a task in Gemini. It works in a separate live-preview window, pauses
   for logins and payments, and may ask for confirmation before sensitive
   actions.

At launch this needs a personal Google Account, age 18+, Google AI Plus, Pro or
Ultra, English, and one of the supported countries. It uses Gemini's own quota
and approvals, not Antigravity quota. It does not require Freefall. Freefall
cannot be configured as that feature's model or computer-use backend.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Gemini says it cannot reach the server or lists no tools | Is `freefall gemini-bridge` still running? Does the exact `https://.../mcp` URL respond from outside your Mac? Quick tunnel URLs die when the command stops. |
| OAuth 401 or reconnect loop | Re-add the custom app with the current URL. For a stable setup use Tailscale Funnel or a named tunnel so the URL does not change. Confirm the Mac's clock is correct. |
| Consent page rejects the PIN | The PIN is printed in the bridge terminal. Too many wrong entries pause PIN attempts for a while; restart the bridge only if needed, or wait and retry. |
| Freefall tools work, but no screen image | The Freefall app (or a running `freefall serve`) must be connected to the brain for `observe` to return a real frame. In dry-run, actions post nothing. |
| Desktop app does not show the custom app | Google does not document custom MCP registration inside the Mac app. Register it in Gemini on the web or Developer Mode, and use `gemini.google.com` for that route if the desktop app does not list it. |
| Phone Gemini app has no "Custom apps" button | The phone app cannot add custom MCP apps. Register on the web first. |
| Tunnel URL changed after restart | A Quick Tunnel gets a new URL each start. Reconnect the custom app, or switch to Tailscale Funnel / a named Cloudflare tunnel. |
| You expected your Google AI subscription to work through Gemini CLI | Consumer Google-account sign-in for Gemini CLI ended on 18 June 2026 and moved to Antigravity. Use this page's connected-app bridge or the desktop app's Computer Use instead. |

## Privacy and safety

- Freefall's MCP tools are the same tools documented in the main README: `observe`
  returns the latest JPEG, mode, label and task states; `run_task` asks the
  configured planner to act; `act` runs command lines through the safety gate;
  `stop` cancels work.
- With the bridge, Google receives the tool call arguments and results,
  including screenshots returned by `observe`. Freefall's own planner is not
  called for `observe`, but `run_task` uses the planner configured in Freefall.
- The bridge uses the same local brain and therefore the same mode and
  confirmation rules. Only the app connected to the brain can grant Drive
  consent; MCP cannot switch to Drive on its own.
- Never share the pairing PIN, tunnel logs or your OAuth tokens. Stop the bridge
  when you are not using it.
