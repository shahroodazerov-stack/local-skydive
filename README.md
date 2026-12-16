<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/freefall-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/freefall-logo-light.png">
    <img src="assets/freefall-logo-light.png" alt="Freefall" width="320">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/walidboulanouar/freefall/actions/workflows/ci.yml"><img src="https://github.com/walidboulanouar/freefall/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/macOS-14%2B-black?logo=apple" alt="macOS 14 or later">
</p>

<p align="center"><b>The #1 open-source alternative to OpenAI Skydive. Talk, it clicks.</b></p>

<p align="center">
  <img src="assets/freefall-hook-talk-small.gif" alt="Freefall in motion: you say what you want, and the Freefall companion flies to the right spot on screen and does it." width="420">
</p>

Freefall is a voice and screen agent for macOS that works with any model: OpenAI, Anthropic, Google Gemini, OpenRouter, Qwen3.5-35B-A3B in your own Google Colab runtime, or a model running on your own machine. It streams your screen and your voice, starts acting while you are still talking, and hands quick judgments to a fast decision model so the big model only plans.

## Set it up with an AI agent

Hand this section to a coding agent (Claude Code, Codex, Cursor...) running **in Terminal on your Mac**. It is written so the agent can follow it top to bottom. The agent does every step it can, and stops and asks you at the steps marked **[you]**: only a person can do those (signing in, clicking macOS permission switches, speaking).

> **Agent: read this first.**
> - Use this repository: `https://github.com/shahroodazerov-stack/local-skydive`. The DMG, Homebrew cask and `install.sh` links further down install the upstream Freefall, which lacks the Colab Qwen, Strata and Gemini voice-mode support this setup needs. Build from source here.
> - Run every `freefall` command from the clone with the virtual environment active (`source .venv/bin/activate`), or as `.venv/bin/freefall`.
> - Each step says what success looks like. If a step does not end that way, stop and fix it (the step's doc link has a troubleshooting table) before going on.

**0. Check the Mac.**
- macOS 14 or later.
- `xcode-select -p` prints a path. Otherwise run `xcode-select --install` and wait for **[you]** to finish the installer.
- Python 3.12 or 3.13, or [uv](https://docs.astral.sh/uv/), is installed (`brew install python@3.12` or `brew install uv`). On Python 3.11 or 3.14 the on-device speech model cannot run, and voice mode needs it.
- The Gemini Mac app is installed and **[you]** are signed in to it.
- **[you]** are signed in to https://colab.research.google.com in the default browser.

**1. Build Freefall.**

```bash
git clone https://github.com/shahroodazerov-stack/local-skydive freefall && cd freefall
make app                       # Python brain in .venv + Freefall.app; ends with "brain installed"
source .venv/bin/activate
freefall --help                # lists colab, setup, gemini-link
```

**2. Start Qwen3.5-35B-A3B in Colab.** Pick one route ([details](docs/google-colab-qwen35.md)).

```bash
# Route A, Colab MCP: opens a Colab tab in the browser. [you] switch that tab to a GPU runtime
# (Runtime > Change runtime type: A100, L4 or T4) within 60 seconds. Needs uv.
freefall colab start --transport stdio

# Route B, notebook: writes a notebook; [you] upload it to Colab, pick a GPU runtime and
# Run all, then give the agent the URL and key the last cell prints.
freefall colab notebook --out Freefall_Qwen35_Colab.ipynb
freefall colab connect --url https://<printed>.trycloudflare.com/v1 --api-key <printed key>
```

Success: `freefall colab doctor` says the endpoint answers. Optional: `freefall colab bench` measures click accuracy and seconds per step on a drawn test screen (no clicks on your screen). To run Qwen on the Mac with Strata instead of Colab, use `freefall setup --planner strata` ([Strata](docs/strata.md)).

**3. Configure.**

```bash
freefall setup                 # Qwen in Colab plans, Gemini Link + voice mode on, downloads the
                               # on-device speech model (~670 MB) if missing, then checks everything
freefall speech-model status   # parakeet:v3 installed
```

Success: setup's checks end without a failure. A failed check prints its fix.

**4. Teach Gemini once.**

```bash
freefall gemini-link prime     # copies one paragraph to the clipboard
```

**[you]** paste it into a new chat in the Gemini Mac app and send it.

**5. Open the app and grant permissions.**

```bash
open app/build/Freefall.app
```

**[you]** follow onboarding: allow **Accessibility**, **Screen Recording** and **Microphone** for Freefall in System Settings > Privacy & Security. macOS asks for each one, and the agent cannot click these switches. Then in Freefall, open **Settings > Voice**, select **Parakeet v3** as the speech model and turn on **Gemini voice mode**. If onboarding asks for a model, keep the one `freefall setup` chose (Colab Qwen).

**6. Verify.**

```bash
freefall gemini-link check           # with a Gemini chat window open: "Gemini app: running" and text read
freefall gemini-link check --voice   # [you] say "Freefall, open Safari" within 30 seconds
```

Success: the second command prints `OK: voice mode works. Saying this to Gemini voice mode would run: open Safari`. It runs nothing on screen. If it prints anything else, the line before it says why (microphone permission, input device, wake word or speech model). Fix that and run it again.

**7. Use it.** **[you]** open the Gemini app, start voice mode and say **"Freefall"**. After the short sound, say what to do (*"open Safari and search for the weather in Paris"*), or say it in one go (*"Freefall, open Notes and write a shopping list"*). *"Freefall, stop"* or pressing Esc twice stops it. If Gemini is still talking loudly through the speakers, wait for it to finish or use headphones; see [Gemini Link](docs/gemini-link.md).

## Quick start: Qwen in your Colab + the Gemini desktop app

The setup this fork is built around: **Qwen3.5-35B-A3B running in your own Google Colab** plans and sees the screen, and **the Gemini desktop app on your Mac**, signed in with your own Google account, is the voice you talk to. No Antigravity quota and no model API key.

```bash
# 1. Start Qwen in Colab. Any Colab GPU works: A100 (fastest, vLLM), L4 or the free T4 (llama.cpp).
freefall colab start                 # through Google Colab MCP; or:
freefall colab notebook --out Freefall_Qwen35_Colab.ipynb   # run it in Colab, then:
freefall colab connect --url https://<printed>.trycloudflare.com/v1 --api-key <printed key>

# 2. Make Qwen the planner and turn on Gemini voice mode (writes ~/.config/freefall/config.toml,
#    downloads the on-device speech model if needed, then checks everything)
freefall setup

# 3. Teach Gemini once to hand Mac tasks to Freefall (copies one paragraph to the clipboard)
freefall gemini-link prime
```

**Then, with your voice:** open the Gemini app, start voice mode and say **"Freefall"**. A short sound means Freefall heard you; now say what to do, e.g. *"open Safari and search for the weather in Paris"*. Or say it in one go: *"Freefall, open Notes and write a shopping list"*. Freefall hears it on your Mac's microphone (transcribed on the Mac, nothing else you say to Gemini is kept), and Qwen does it on your screen. *"Freefall, stop"* stops it. In the Mac app the same switch is **Settings > Voice > Gemini voice mode** (download a speech model in the same pane first). To try it first without anything happening on screen: `freefall gemini-link check --voice`, then say "Freefall, open Safari"; it prints what the Mac heard and the task it would run, or why it heard nothing.

Restart the Freefall app. Now, in the Gemini app (Option+Space or Option+Shift+Space), say or type **"Freefall, open Safari and search for the weather"**, or just ask Gemini to do something on your Mac: Gemini answers `FREEFALL: <task>`, Freefall picks it up within about a second and Qwen does the clicking, under the same safety gate, modes and Esc-twice stop. "Freefall, stop" stops it. Freefall listens on the microphone by default after `freefall setup` (`--no-listen` turns that off), so voice mode works whether or not the Gemini app shows a transcript. Without the app, run `freefall gemini-link --provider colab:qwen3.5-35b-a3b` next to `freefall serve`. Details: [Gemini Link](docs/gemini-link.md) and [Qwen in Colab](docs/google-colab-qwen35.md).

## Install

These downloads are the upstream Freefall builds and do not include this fork's Colab Qwen, Strata and Gemini voice mode. For those, build from source (below, or [Set it up with an AI agent](#set-it-up-with-an-ai-agent)).

macOS 14 or later. Windows and Linux are in preview: a Windows MSI (not signed yet) and a Linux AppImage are on the [releases page](https://github.com/walidboulanouar/freefall/releases).

<p>
  <a href="https://github.com/walidboulanouar/freefall/releases/latest/download/Freefall-macOS.dmg"><img src="https://img.shields.io/badge/Download-Freefall%20for%20macOS-black?style=for-the-badge&logo=apple" alt="Download Freefall for macOS (DMG)"></a>
</p>

One line in Terminal (checks the SHA-256 before it installs anything, no sudo):

```bash
curl -fsSL https://walidboulanouar.github.io/freefall/install.sh | sh
```

Homebrew:

```bash
brew install --cask walidboulanouar/freefall/freefall
```

From source (needs the Command Line Tools, `xcode-select --install`, no Xcode, and Python 3.11+ or [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/shahroodazerov-stack/local-skydive freefall && cd freefall
make app                      # Python brain in .venv + Freefall.app, one command
open app/build/Freefall.app
```

**First open of the DMG.** Freefall is not signed with an Apple Developer ID yet, so macOS blocks the first open:

1. Drag Freefall to Applications and open it once. macOS says it cannot check it.
2. Open System Settings > Privacy & Security and click **Open Anyway** (on macOS 14 you can instead right-click the app and choose **Open**).

Once is enough. The one-line installer skips this step: it checks the download against the release's `SHA256SUMS` first and only then clears the quarantine flag on Freefall.app.

The app starts its own brain. Onboarding asks for three permissions, lets you pick a model and paste its key (saved in your login Keychain), tells you plainly what it will send and to whom (see [What leaves your computer](#what-leaves-your-computer)), then runs a **dry run**: Freefall plans steps on your real screen and shows where it would act, and clicks nothing. No key yet? Pick **Demo**, a scripted model that needs no key and no network.

To try the same demo from the command line, run `freefall run --provider fake:demo --decider local --text hi`. If the demo's usual click falls outside the screenshot, it uses the center instead.

Terminal only, no app:

```bash
make demo                     # scripted dry run, no key needed
make doctor                   # what is missing, and how to fix it, in plain words
```

To test provider access, run `freefall doctor --ping`. This sends a short text request to each
supported provider with a key and may incur charges. It uses your configured model for a matching
text provider and defaults for the others. To test just one model, use
`freefall doctor --ping --ping-spec gemini:YOUR_MODEL_ID`. A ping that returns no text within
20 tokens is inconclusive about model access and appears as a failed check.

## Verify an install

From the repo root in a fresh virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
freefall --help                                           # lists colab, setup, gemini-link, gemini-bridge and gemini-app
freefall colab doctor                                     # Colab profile and endpoint check; exits 0 when none is saved
freefall gemini-app status                                # Mac app, tunnel tools and account route; no network
python scripts/bench_speed.py --runs 1 --scenario answer  # offline fake-model session; ends state=done
```

On macOS, build and test the app with `cd app && ./scripts/test.sh` (CI runs `make ci-swift` on a clean macOS runner; see `.github/workflows/ci.yml`). None of these commands needs a live Colab runtime or Gemini account.

## How it works

<p align="center">
  <img src="assets/freefall-feature-how-it-works.png" alt="How Freefall works: the screen stream and voice feed a planner model that writes one command per line, a fast decision model answers quick questions, each line passes a safety gate and goes to the executor on your Mac, and fresh frames flow back. Esc twice stops everything; touching the mouse or keyboard pauses it.">
</p>

```mermaid
flowchart LR
    S[Screen stream<br/>change-gated, timestamped] --> P
    V[Voice<br/>partial transcripts] --> D
    D{Decision model<br/>for me? done? risky?} --> P
    P[Planner model<br/>one command per line] -->|each line as it is written| G
    D --> G
    G[Safety gate<br/>rules, risk, confirmation] --> E[Executor<br/>mouse and keyboard]
    E --> M[Your Mac]
    M -->|fresh frames| S
    U[You: Esc twice,<br/>mouse or keyboard] -.->|stop or pause| E
```

## Features

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/freefall-readme-hero-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/freefall-readme-hero-light.png">
    <img src="assets/freefall-readme-hero-light.png" alt="Talk, it clicks. A spoken request, &quot;Find Jev in Directory&quot;, and the Freefall cursor moving to the search field of a contacts app on a Mac.">
  </picture>
</p>

- **Native macOS app.** A menu-bar app with push to talk (hold the talk shortcut, ⌃Space by default), an on-screen companion that shows where it is about to act, and four input modes: Dry-run, Background (works inside another app while your pointer stays put), Drive, and Guide (explains, points and draws, never acts). See [The macOS app](#the-macos-app).
- **Spoken replies, off by default.** Answers are written on screen. Turn on Speak replies (Settings > Voice) and every reply is spoken as it arrives, on your Mac with no key and no network. An OpenAI voice is optional. The talk shortcut (⌃Space by default) or Esc stops it at once.
- **Any model.** One `vendor:model` string picks the planner: OpenAI, Anthropic, Gemini, OpenRouter, Ollama, LM Studio, vLLM, Qwen3.5-35B-A3B in your own Google Colab runtime (`colab:`), or any OpenAI-compatible server. Or your ChatGPT plan, with no API key, through the Codex CLI you already signed in with. No vendor SDKs; every adapter is a thin HTTP client.
- **Continuous screen.** ScreenCaptureKit capture that only sends changed frames, downscaled and timestamped. Retina and multi-display aware. Hide any app from capture with `--exclude-app <bundle id>`.
- **Voice in.** Live microphone or a WAV file. Partial transcripts are checked while you speak, and the agent starts as soon as the request is complete.
- **Voice that stays on your Mac.** `--stt whisper-local` (Settings > Voice > "Voice stays on this Mac") turns speech into text on a local Whisper server on 127.0.0.1; other hosts, redirects and proxies are refused. See [Voice that stays on your Mac](#voice-that-stays-on-your-mac).
- **Speak your language.** `--stt-language es` (or fr, de, pt-BR, ar, hi, zh, ja, ko, ru ...) goes to speech-to-text and tells the planner how to read you; commands stay English.
- **Instant commands, no model.** "Scroll down", "next tab", "zoom in", "press cmd+t", "click", "type hello", "open Safari", and "again" or "a little more" after a scroll run in about a millisecond with no model call and no key, through the same safety gate and mode as everything else. Anything else goes to the model. See [Command grammar](#command-grammar).
- **Commands run as they stream.** The planner writes one command per line (`click`, `type`, `press`, `drag`, `scroll`, ...) and each line runs the moment it is complete.
- **Fast decision model.** Bounded questions (is this speech for me, is the step done, is this action risky, is the plan stale) go to a typed decision backend: OpenAI Decisions, structured output from any provider, TypeSafe, or an offline heuristic.
- **Realtime and computer-use models.** OpenAI Realtime, Gemini Live and Gemini Computer Use are supported providers.
- **Live mode (preview).** An always-on voice and screen session: one realtime model hears you, watches the screen and acts through tools while you talk. See [Live mode](#live-mode-preview).
- **Six clocks.** Every action logs observation, transport, inference, dispatch, app response and feedback time to local JSONL. `freefall replay` prints the table; `freefall bench` measures capture and provider latency.
- **MCP server and Gemini account bridge.** `freefall mcp` lets other agents (Claude Code, Codex, Cursor) watch the screen, start tasks and send commands through the same safety gate. `freefall gemini-bridge` exposes the same tools to your Gemini account as a custom connected app over public HTTPS with OAuth 2.1 and a pairing PIN, using Gemini quota, not Antigravity quota. See [MCP](#use-it-from-other-agents-mcp) and [Gemini](#use-your-gemini-account-not-antigravity-quota).
- **Brain server.** `freefall serve` runs the planner, decision model, safety gate and task list behind a local WebSocket. The macOS app streams frames and audio to it.
- **Out of your way.** The app acts in Background mode by default and asks only before sending, deleting, paying or entering a password. Esc twice stops everything. The command line stays dry-run unless you pass `--live`. See [Safety](#safety).

## Command line

`make app` (or `make brain-only` to skip the app) puts the `freefall` command in `.venv`. To install by hand instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"            # add ,voice for the microphone: ".[dev,voice]"
```

Grant Screen Recording, Accessibility and Input Monitoring to the terminal you run it from, then check your setup. `doctor` shows permissions, which API keys it can see (names only, never values), the selected model and whether its key is available (here, and in the app), and which models answer, then lists what to fix in plain words, with the exact System Settings page to open:

```bash
freefall doctor
```

Dry run on your real screen. It prints the commands and the OS events they would cause, and injects nothing:

```bash
export OPENROUTER_API_KEY=...       # and OPENAI_API_KEY for the decision model
freefall run --dry-run --text "search for Jev in the browser" \
  --provider openrouter:anthropic/claude-haiku-5.5 --decider openai:gpt-6-luna
```

When the dry run looks right, go live. Freefall asks you to confirm first. Press **Esc twice** within one second to stop everything; touching the mouse or keyboard pauses the agent.

```bash
freefall run --live --text "search for Jev in the browser" \
  --provider openrouter:anthropic/claude-haiku-5.5 --decider openai:gpt-6-luna
```

Talk instead of typing:

```bash
freefall run --voice --provider gemini:gemini-3.1-flash-lite           # microphone
freefall run --voice-file hello.wav --provider gemini:gemini-3.1-flash-lite
freefall run --voice-file hola.wav --stt whisper-local --stt-language es   # voice stays on this Mac (below)
freefall replay runs/                                                  # timing table of the last run
```

### Voice that stays on your Mac

`--stt whisper-local` (in the app: Settings > Voice > "Voice stays on this Mac") turns speech into text on a Whisper server on this Mac. Freefall sends the audio only to a literal loopback address (127.0.0.1 or ::1), never follows a redirect, ignores proxy settings for this call and sends no key. Live mode is refused while it is on, because Live streams the microphone to its model. The text of your request still goes to the model you picked. No model is bundled; install the server once (tested with whisper.cpp v1.9.5, commit `d1be6fde11ac6e0407606b4e42fe72d34add8037`):

```bash
git clone --depth 1 --branch v1.9.5 https://github.com/ggml-org/whisper.cpp
cmake -S whisper.cpp -B whisper.cpp/build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_SERVER=ON -DWHISPER_SDL2=OFF -DWHISPER_CURL=OFF
cmake --build whisper.cpp/build -j 8 --target whisper-server
curl -L --fail -o whisper.cpp/models/ggml-base.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin
shasum -a 256 whisper.cpp/models/ggml-base.bin   # 60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe
whisper.cpp/build/bin/whisper-server --host 127.0.0.1 --port 8178 \
  --inference-path /v1/audio/transcriptions -l auto -m whisper.cpp/models/ggml-base.bin
freefall doctor --stt whisper-local --stt-language es   # does the local server answer?
```

Use a multilingual model (not `.en`) for other languages, and `-l auto` (the server's own default is English). Another port: `FREEFALL_WHISPER_LOCAL_BASE_URL=http://127.0.0.1:PORT/v1`. `--stt-language` takes an ISO 639-1 code (`es`, `fr`, `de`, `pt-BR`, `ar`, `hi`, `zh`, `ja`, `ko`, `ru` ...).

Per-app notes are instructions the model follows in one app only. They are sent with a request only while that app is the target app or in front, never for other apps, and they never turn confirmations off. Up to 10 apps, 5 notes each; stored in `~/.freefall/app-notes.json`. In the app: Settings > Privacy > Notes for one app, which lists the apps that are running under the names your Mac gives them (so on a French Mac, Mail is Courrier). Set `app_notes = false` in the config to never send them:

```bash
freefall notes add Mail "Sign emails with 'Best, Sam'"
freefall notes                                                         # list them
freefall notes remove Mail                                             # or: freefall notes clear
```

## Live mode (preview)

Live mode keeps one realtime multimodal model connected: it hears you continuously, sees the screen as it changes (about one frame per second while you talk, fewer when idle) and acts through tool calls while you are still speaking. It is separate from the `--live` flag, which only turns off dry-run.

- **Tools.** `act` runs command lines, `find` resolves a described target from the target app's accessibility tree first and falls back to a grounding model, `check` asks the decision model whether something is done, `say` shows text in the speech bubble, and `task` hands longer multi-step work to the regular planner.
- **Same safety.** Every action goes through the same gate as the rest of Freefall: confirmation for sends, deletes, payments and credentials, the Dry-run, Background and Drive modes, and Esc twice. Raw coordinates are only accepted near something `find` returned.
- **Privacy.** Live streams your voice and the whole screen to the Live model while it is on. In Private mode only the app you pick is captured and read: accessibility lookups read that app only and anything outside its windows is masked out of the frames. Password field values are never read in either mode.
- **Providers.** `live_provider` in `freefall.toml`: `gemini-live:<model>` (default) or `openai-realtime:<model>`. `qwen:<model>` (Qwen Omni realtime) is experimental and untested: the CLI can use it, the app never offers it. `fake:fixture` runs offline for tests.

Turn it on with **Live** in the app's popover, or headless with `app/build/freefall-client connect --target-app FixtureApp --mode background --live`. `freefall bench live` compares Live mode with the planner loop on `FixtureApp`. It reports the runs, success rate, and median and p95 latencies. For the first action it also splits the time into capture to model response, model response to input posted, and posted to result back. Add `--clients headless,overlay` to run the same requests with the companion overlay the app shows. Every run, failures included, goes to `results.json`.

Live mode is a preview. Results with real models are still being measured, and the OpenAI Realtime backend has not been run against the live API yet.

## The macOS app

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/freefall-app-popover-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/freefall-app-popover-light.png">
    <img src="assets/freefall-app-popover-light.png" alt="The Freefall menu-bar popover: a field to ask Freefall to do something with a Control-Space hint, the Dry-run, Background and Drive mode switch, and a running task, Search for Jev, with its finished steps, a Press Search step waiting 3 seconds, and a Stop button." width="360">
  </picture>
  <img src="assets/freefall-app-onboarding-light.png" alt="Freefall onboarding, step 4 of 6: Pick a model, with a provider menu, the model name, a field to paste the key into the Keychain, and a link to use the Demo model instead." width="440">
</p>

Freefall for Mac is a menu-bar app in `app/` (Swift, macOS 14 or later). It captures the screen, streams it with your voice to the Freefall brain, and runs the brain's commands. Build it with the Command Line Tools; Xcode is not needed.

```bash
make app                             # .venv brain + app/build/Freefall.app, ad-hoc signed
make app-debug                       # same with a faster debug build
```

Every ad-hoc build has a new signature, and macOS ties Screen Recording, Accessibility, Input Monitoring and Microphone to it, so after a rebuild those permissions quietly stop working (System Settings still shows them on, for the old build). If you rebuild often, use `make app-stable`: it creates a self-signed signing identity in its own keychain on the first run (`app/scripts/local-identity.sh`) and signs every later build with it, so the permissions you grant once are kept. The identity stays on your Mac and is not a Developer ID. Switching an existing install from ad-hoc to `make app-stable` needs one last round of granting.

When nothing answers at the brain URL (`ws://127.0.0.1:8765/v1/session` by default), the app starts the brain from this folder's `.venv` (or with `uv run`) using the model you picked, and stops it when you quit. The key you paste in onboarding or Settings is stored in your login Keychain and handed only to that brain process, as its environment: never over the network, never to files or logs. Saving a key or picking another model restarts that brain, so a pasted key works right away. If something is missing, the popover says what to run. The brain's log is `~/Library/Logs/Freefall/brain.log`.

To run the brain yourself (another port, a remote machine, your own keys from the environment), start it first and the app uses it as is, or turn off "Start the brain automatically" in Settings. Keys saved in the app are not sent to a brain you started; export them before `freefall serve`:

```bash
freefall serve --provider openrouter:anthropic/claude-haiku-5.5 --decider openai:gpt-6-luna
```

**Talk: hold ⌃Space** (Control and Space) from any app, and let go when you are done. The default is ⌃⇧Space (Control+Shift+Space) on a Mac with more than one keyboard layout, because macOS switches the input source on ⌃Space there. Or type in the popover. The shortcut is shown on the last onboarding screen, under the popover's ask field and in Settings > Shortcuts. Before you have a model key, try an instant command such as "scroll down" from the onboarding dry run.

If short push-to-talk clips are transcribed in the wrong language, add an ISO 639-1 language code (such as `fr` for French or `zh` for Chinese) at the top level of the brain's `~/.config/freefall/config.toml`:

```toml
stt_language = "fr"
```

Restart the brain for the change to take effect (quit and reopen the app if it starts the brain for you). For a brain you start yourself, you can also set `FREEFALL_STT_LANGUAGE=fr`. The code goes to speech-to-text (OpenAI, Groq, a compatible server, whisper-local or Gemini) and tells the planner how to read you; Live mode detects the language itself. Leave it unset or empty to keep automatic language detection.

The on-device Canary model uses this setting for English (`en`), French (`fr`), German (`de`) and Spanish (`es`). With `auto` or another language, Canary keeps its usual language preference. On-device Parakeet and Whisper still detect the language themselves.

**Permissions.** Onboarding walks you through each one and opens the right System Settings page.

| Permission | Why |
|---|---|
| Screen Recording | frames for the model |
| Accessibility | pressing buttons, focusing fields and inserting text; posting input; noticing when you touch the mouse or keyboard |
| Microphone | push to talk, open only while the talk shortcut (⌃Space by default) is held |
| Input Monitoring | only if macOS refuses the listen-only input tap without it |

If screen capture cannot start, the overlay says why. Check Screen Recording for Freefall under System Settings > Privacy & Security; after granting it, quit and reopen Freefall, since macOS applies the permission only to a new launch. In Private mode, select an app and keep its window visible on the current desktop, then reconnect. Private mode never falls back to sharing your whole display.

**Four modes.** Pick one in the popover.

<p align="center">
  <img src="assets/freefall-feature-modes.png" alt="Three modes. Dry-run shows what it would do and clicks nothing. Background works inside the target app and your pointer never moves. Drive uses your real mouse and keyboard, and you move to take over. Esc twice stops everything.">
</p>

| Mode | What it does | Your pointer | When you touch the mouse or keyboard |
|---|---|---|---|
| Dry-run | Plans the input and shows the companion at the target. Posts nothing. | untouched | the current command stops |
| Background (app default) | Acts in the app it is working on through Accessibility (press, focus, insert text), else sends input to that app only. Another app can stay in front. | never moves | nothing: keep working in other apps |
| Drive | Uses the real mouse and keyboard, like a person. Needs "Allow Drive mode" in Settings. | moves | you take over: the command stops and held keys and buttons are released |
| Guide | Answers "how do I...?" out loud, then flies the companion to the right spot with a label and can circle, highlight or draw an arrow. Never clicks or types: the app refuses every acting command in this mode. | never moves | nothing: you are meant to follow along |

In Drive and Dry-run, moving the mouse or typing can interrupt a request while the model is still planning. Use the confirmation prompt normally when Freefall asks for approval.

In every mode, **Esc twice** within one second stops everything. Actions that need your confirmation show a countdown pill with Cancel and Now:

<p align="center">
  <img src="assets/freefall-app-confirm-light.png" alt="A confirmation pill over a Directory window: Press Search in 30 seconds, with Cancel and Now buttons, while the paused Freefall companion waits on the Search button." width="600">
</p>

The companion shows what Freefall is doing at a glance:

<p align="center">
  <img src="assets/freefall-app-states-dark.png" alt="The Freefall companion in seven states: Idle follows your cursor, Listening shows rings that follow your voice, Thinking shimmers, Working flies and leaves a trail, Paused is amber and still, Error shakes once with a plain message, Done has landed and verified.">
</p>

In Background mode, Freefall checks that Cmd+A selected the entire text field before replacing its contents.

Background mode is tested end to end against `FixtureApp`, a small test app in the package: Freefall typed into its search field and pressed Search, the result label read back "Results for Jev" through Accessibility, and the frontmost app stayed the same.

For scripts and CI there is a headless client with the same stack and no UI:

```bash
app/build/freefall-client doctor           # permissions, displays, keyboard layout
app/build/freefall-client connect --brain ws://127.0.0.1:8765 --mode background --target-app FixtureApp
```

Swift tests run offline (no capture, no microphone, no posted input; one test starts the brain from `.venv` on a free local port when it exists):

```bash
cd app && ./scripts/test.sh                # use this rather than plain `swift test` with only the Command Line Tools
```

## Use it from other agents (MCP)

`freefall mcp` serves MCP over stdio. For HTTP, set `FREEFALL_MCP_TOKEN` to a random secret generated with `openssl rand -hex 32`, start `freefall mcp --http 127.0.0.1:8766`, and send `Authorization: Bearer <token>` on every request to `http://127.0.0.1:8766/mcp`. Put your provider keys in the environment the server starts in. If a client cannot find `freefall`, use the full path from `command -v freefall`.

Claude Code:

```bash
claude mcp add freefall -- freefall mcp
```

Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.freefall]
command = "freefall"
args = ["mcp"]
```

Cursor (`.cursor/mcp.json`):

```json
{ "mcpServers": { "freefall": { "command": "freefall", "args": ["mcp"] } } }
```

Tools:

| Tool | What it does |
|---|---|
| `freefall_observe` | Latest screen frame plus label, mode and tasks |
| `freefall_run_task` | Start a task (`text`, `mode`, optional `provider` and `decider`); returns a task id |
| `freefall_task_status`, `freefall_tasks` | Follow one task or list them |
| `freefall_act` | Send command lines, validated and passed through the safety gate |
| `freefall_decide` | Ask the decision model typed questions about the current frame |
| `freefall_point` | Hand one mouse step (`Click the "Apply" button`) to the optional pointer lane |
| `freefall_stop` | Stop the planner and cancel pending commands |
| `freefall_set_mode` | Switch between `dry-run`, `background`, `drive` and `guide` while idle |

Run `freefall serve` with the app connected and the MCP server drives the app through the same brain. With no app connected, it captures the screen itself and runs in dry-run only.

## Qwen3.5-35B-A3B in your Google Colab

Freefall can use **Qwen3.5-35B-A3B** (vision and tool calling, 35B total / 3B active) running in your own Google Colab runtime as the planner. Qwen is served by vLLM (A100-class GPUs) or llama.cpp (T4, L4) behind an HTTPS tunnel protected by a random API key. Freefall sends screen frames to your Colab runtime, and your Mac still runs the same safety gate, modes and Esc-twice stop.

Three ways to connect:

1. **Google Colab MCP, hosted endpoint.** Get an OAuth access token with the `colaboratory` scope and a Google Cloud quota project, set `FREEFALL_COLAB_ACCESS_TOKEN`, then run `freefall colab start`. Freefall calls the Colab MCP tools (`list_runtimes`, `create_runtime`, `create_session`, `execute_code`) to pick an eligible GPU, start the model, wait for it and save the connection.
2. **Google Colab MCP, local browser bridge.** Install [`uv`](https://docs.astral.sh/uv/) and stay signed in to Colab. `freefall colab start --transport stdio` runs `googlecolab/colab-mcp`, which connects to a Colab tab in your browser, then starts the model there. The browser bridge needs an open GPU tab and has a short connect window; the hosted MCP endpoint or the notebook is more automatic.
3. **Notebook or your own endpoint.** Run `freefall colab notebook --out Freefall_Qwen35_Colab.ipynb`, open it in Colab with an eligible GPU, and run all cells. Copy the printed URL and API key into `freefall colab connect --url <https-url> --api-key <key>`.

Then use it:

```bash
freefall colab status
freefall run --dry-run --provider colab:qwen3.5-35b-a3b --decider local --text "open Safari"
# In the Mac app: Settings > Models > Colab (Qwen)
freefall colab stop            # stops vLLM and the tunnel in Colab
freefall colab stop --forget   # also removes the saved profile
freefall colab doctor          # profile fields (never the key) and endpoint check
freefall colab bench           # click accuracy and seconds per step on your GPU (dry run, nothing is clicked)
freefall colab bench --elements  # the same with the accessibility list the Mac app sends (click #N)
```

`colab:` and the aliases `qwen-colab:`, `google-colab:` and `colab-qwen:` use the saved profile model, or `qwen3.5-35b-a3b` by default. `FREEFALL_COLAB_BASE_URL`, `FREEFALL_COLAB_API_KEY` and `COLAB_API_KEY` override the saved profile. Thinking is off by default for fast command lines (`colab_think = true` or `FREEFALL_COLAB_THINK=1` turns it on); a server that rejects the optional Qwen sampling fields gets one automatic retry with a plain payload.

**Which GPU.** The bootstrap picks the server from the GPU (`--backend auto`):

| Colab GPU | Server | Notes |
|---|---|---|
| A100 40/80 GB, H100, L40S | vLLM, official GPTQ-Int4 checkpoint | Fastest. Installed on first use. 16k context on 40 GB, 32k on larger GPUs. |
| L4 24 GB | llama.cpp, Unsloth GGUF | A Q4 quant fits (almost) entirely on the GPU. |
| T4 16 GB (free) | llama.cpp, Unsloth GGUF | The MoE experts of the first layers stay in CPU RAM (`--n-cpu-moe`, computed from the GGUF headers, raised automatically on out-of-memory). Works, slower per step. High-RAM allows a Q4; the free tier gets a Q3. |

The first llama.cpp run compiles `llama-server` for your GPU (5-12 minutes) and caches it in Google Drive when Drive is mounted. Not yet tried on a real Colab GPU by this fork's author. The exact `llama-server` command line it builds is tested against a real llama.cpp build (CPU, a tiny random MoE model) by `tests/test_colab_llamacpp_live.py`: the key file, the alias, expert offload and Freefall's streaming provider all work there. `tests/test_colab_llamacpp_vision_live.py` adds a real vision model (SmolVLM with its `--mmproj` encoder): it reads the screenshots Freefall sends correctly. With a real Qwen3.5 model (4B, same family), Freefall's planning loop ran end to end and its click landed on the right icon. That check found, and Freefall now fixes, that Qwen3.5 points on a 0-1000 grid rather than in pixels. The real **Qwen3.5-35B-A3B** itself (CPU-only here) then passed all five task scenarios of `scripts/bench_speed.py --planner colab` (click, search, find bar, read back, scroll) through Freefall's full stack, after fixes for three things it exposed. See [the Colab guide](docs/google-colab-qwen35.md). If a step fails on Colab, the bootstrap prints the log tail, and `--backend`, `--quant`, `--n-cpu-moe` and `--llama-server` let you steer it.

The random tunnel key is saved in `~/.freefall/colab.json` (folder `0700`, file `0600`) and is never printed. Read the full guide: [docs/google-colab-qwen35.md](docs/google-colab-qwen35.md).

## Strata: Qwen on your own GPU or Mac

[Strata](https://github.com/Niko1221/Strata) runs Qwen mixture-of-experts models (Qwen3.6-35B-A3B, Qwen4-35B-A3B and others) on NVIDIA or AMD GPUs and Apple Silicon, with an OpenAI-compatible API. Freefall uses it as the planner with the `strata:` provider:

```bash
strata launch --family qwen36 --vision on            # on the machine with the GPU
export STRATA_API_KEY=$(strata launch --show-key)    # only if your Strata asks for a key
freefall strata check                                # server, model, reads a test picture, timing
freefall setup --planner strata
freefall strata bench                                # click accuracy and seconds per step (dry run)
```

Thinking is off by default for fast steps (`strata_think = true` turns it on), and clicks are read on Qwen's 0-1000 grid. Another machine: `--url https://...` or `FREEFALL_STRATA_BASE_URL`. See [docs/strata.md](docs/strata.md).

## Use your Gemini account, not Antigravity quota

Since **18 June 2026**, Gemini CLI does not serve the consumer Google-account sign-in (free, Google AI Pro, Google AI Ultra). Those accounts moved to Antigravity CLI (`agy`), which uses separate Antigravity quota. Freefall does not use Antigravity credentials or quota.

The supported route for your Gemini account is a **custom connected app** in Gemini Apps. Freefall exposes its MCP tools on a public HTTPS URL with OAuth 2.1 (Dynamic Client Registration and PKCE S256) and a pairing PIN. Gemini is the planner; Freefall executes safely on your Mac.

```bash
freefall gemini-app status                   # check the Mac app and tunnel tools
freefall gemini-bridge --tunnel cloudflared  # quick HTTPS tunnel; prints MCP URL and pairing PIN
# Stable URL instead: --tunnel tailscale, or --tunnel none --public-url https://your-host
```

Keep the terminal open. Copy the printed `MCP Server URL` (it ends in `/mcp`) and `Pairing PIN`. On a computer:

1. Open [gemini.google.com](https://gemini.google.com) > **Settings > Connected Apps > Custom apps**, or **Developer Mode** at [gemini.google.com/devmode](https://gemini.google.com/devmode).
2. Add a custom app with the HTTPS `/mcp` URL. Leave client ID and secret empty; Freefall supports Dynamic Client Registration.
3. On Freefall's approval page, enter the pairing PIN and approve.
4. In Gemini chat, mention `@Freefall` and ask, for example, `@Freefall observe my screen` first, then a task.

This uses the connected-app quota of your **Gemini account**, not Antigravity. Gemini's own safety layer also sees explicit annotations on the 9 Freefall tools. Requirements: personal Google Account, 18+, United States, English, Gemini Apps History on. Add custom apps on the web; the phone Gemini app cannot add them.

**Gemini desktop app as your voice: Gemini Link.** Google offers no API into the Mac app, so Freefall reads it: `freefall gemini-link` (or `gemini_link = true`, set by `freefall setup`, inside the app's brain) watches the Gemini app's conversation through macOS Accessibility, with on-device Apple Vision OCR as a fallback, and turns lines that start with "Freefall," (your words, typed or spoken) or Gemini's `FREEFALL:` replies into Freefall tasks. It only reads Gemini; it never types or clicks in it. This uses the Gemini app on your own account and quota, works with the desktop app's voice mode (from the visible transcript, or, with `gemini_link_listen = true`, by hearing "Freefall, ..." on the microphone with an on-device speech model), and lets your Colab Qwen (or any planner) do the work. `freefall gemini-link check` shows what it can read. Guide: [docs/gemini-link.md](docs/gemini-link.md).

**Gemini Mac desktop app and connected apps.** The desktop app has its own built-in Computer Use feature with separate plan and region rules. Google does not document adding custom MCP apps inside the Mac desktop app. Register Freefall on the web; connected apps belong to the Google Account and appear on surfaces where Google lists them. If the desktop app does not show Freefall yet, use gemini.google.com or the desktop app's own Computer Use. Read [docs/gemini-desktop-app.md](docs/gemini-desktop-app.md) and [docs/gemini-account-bridge.md](docs/gemini-account-bridge.md).

## Use any model

| Provider string | Uses |
|---|---|
| `openai:<model>` | OpenAI Responses API, streamed |
| `openai-realtime:<model>` | OpenAI Realtime over WebSocket |
| `anthropic:<model>` | Anthropic Messages API, streamed |
| `gemini:<model>` | Google Gemini, streamed |
| `gemini-live:<model>` | Gemini Live API (audio and frames in) |
| `gemini-computer-use:<model>` | Gemini Computer Use, actions converted to commands |
| `openrouter:<model id>` | any model on OpenRouter, e.g. `openrouter:anthropic/claude-haiku-5.5` |
| `deepseek:<model>` | DeepSeek Chat Completions, streamed with thinking off, e.g. `deepseek:deepseek-flash` (`deepseek-v4-pro` cannot read images) |
| `ollama:<model>`, `lmstudio:<model>`, `vllm:<model>`, `openai-compatible:<model>` | local or self-hosted servers |
| `colab:<model>` or `colab:` (`qwen-colab:`, `google-colab:`, `colab-qwen:`) | Qwen3.5-35B-A3B in your own Google Colab runtime over HTTPS, set up by `freefall colab start` or `freefall colab connect`. No provider API key; thinking off by default for fast replies. See [Qwen in Google Colab](#qwen35-35b-a3b-in-your-google-colab) |
| `strata:` or `strata:<model>` | Qwen MoE models on your own GPU or Mac through the [Strata](https://github.com/Niko1221/Strata) engine (`http://127.0.0.1:8080/v1` by default, key from `STRATA_API_KEY`). Thinking off by default. See [Strata](#strata-qwen-on-your-own-gpu-or-mac) |
| `chatgpt:` or `chatgpt:<model>` | your ChatGPT plan, no API key: runs the Codex CLI you installed and signed in with (`codex login`), locked down (no shell, apps, web search or MCP servers, read-only, ephemeral) to one tool that returns command lines. In the app: Settings > Models > Use my ChatGPT plan |

Decision models (`--decider`): `openai:gpt-6-luna` (OpenAI Decisions API), `structured:<provider string>` (JSON answers from any provider above), `jev` (TypeSafe), `jev:openrouter:typesafe/jev-1.14` (Jev through OpenRouter's Decisions API, same OpenRouter key as the planner), `nemotron` (NVIDIA Nemotron 3.5 Decision 8B on your own vLLM or SGLang server, no key, text only: frames are not sent, the safety gate keeps its offline check as a floor, a malformed or empty reply asks instead of running, and Live mode's `check` tool and MCP `decide` do not work; `FREEFALL_NEMOTRON_BASE_URL`, default `http://127.0.0.1:8000/v1`), `local` (offline heuristics, used when no key is set).

With `run --voice`, Freefall keeps listening if speech-to-text fails or the decision model cannot tell whether you were addressing it. While waiting for the first request, it reports each kind of failure once and points you to `--stt` or `--decider`.

With `run --voice-file`, the decision model checks whether you were addressing Freefall. If the model gives no answer, Freefall skips that utterance and keeps listening. When the file ends without an accepted request, the command exits with code 3 if transcription or a decision failed, or code 1 for silence or background speech alone.

Speech-to-text (`--stt`) for push to talk: `openai:gpt-4o-mini-transcribe` by default, `deepseek:asr`, `gemini:<model>`, or on this computer, with no key (table below). `freefall serve` and the app use `deepseek:asr` by themselves when DeepSeek is the model and no OpenAI key is set.

| Model | Download | Notes |
|---|---|---|
| `parakeet:v3` | 670 MB | recommended, 25 European languages |
| `canary:180m-flash` | 580 MB | English, French, German or Spanish, selected with `stt_language` or your system preference |
| `whisper:small` | 250 MB | 99 languages, weaker on single words |
| `whisper:turbo` | 1.1 GB | 99 languages, slow on Intel Macs |

In the app, download and pick one in Settings > Voice. From the command line: `freefall speech-model install parakeet:v3`, then `freefall serve --stt parakeet:v3`. The speech engine (ONNX Runtime, about 121 MB) comes with Freefall.dmg; a source install adds it when its Python is 3.12 or 3.13 (`make app`, or `pip install -e '.[local-stt]'`). Nothing installs Python packages later: Settings > Voice only downloads the model. While a model here is in use, your voice stays on this Mac and Live mode stays off. Files come from Hugging Face, pinned to a revision and checked by SHA-256; a copy already downloaded by Handy is reused. After that, transcription is offline. Parakeet and Canary are by NVIDIA (CC BY 4.0), Whisper by OpenAI; the ONNX files are by istupakov and onnx-community.

To remove a downloaded model, run `freefall speech-model remove <model>`, for example `freefall speech-model remove parakeet:v3`. If Windows says a file is in use, close the program using the model and retry. The command prints `missing` once the model folder is gone.

Provider keys are read from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, ...) at call time and never written to disk. Use another variable name with `--key-env anthropic=MY_CLAUDE_KEY`. `STRATA_API_KEY` (or `FREEFALL_STRATA_API_KEY`) works the same way for Strata. The optional Colab tunnel key is the exception: `freefall colab connect` saves it in a private `0600` file (`~/.freefall/colab.json`) so the `colab:` provider can use it. See `.env.example`.

Pointer lane (optional): with `FREEFALL_POINTER=dexter` and `FREEFALL_DEXTER_URL=ws://host:port/ws` pointing at a running Dexter-1 server, the planner can write `point "Click the \"Apply\" button"` and a small pointer model finds the target. The clicks, scrolls and drags it returns go through the same safety gate and modes. It only sees frames of the one app the client targets. On an M1 Pro (MLX) a step takes about 0.95 s; a 4090-class GPU is built for about 0.13 s. `freefall doctor` checks the connection. The instruction text and the app's frames go to that server: for a remote one use `wss://` or an SSH tunnel and set `DEXTER_SERVER_KEY` (server) and `FREEFALL_DEXTER_KEY` (Freefall); `ws://` to another host is refused unless `FREEFALL_DEXTER_ALLOW_CLEARTEXT=1`.

## Why it feels fast

- **Continuous screen, not screenshot turns.** Frames stream in as the screen changes, so the planner always sees a recent picture without waiting for a capture step.
- **Commands dispatched line by line.** The first click runs while the model is still writing the second line.
- **Quick judgments on a decision model.** Yes/no and pick-one questions go to a model built for them instead of the planner. On one screenshot, five typed judgments took 736 ms on the OpenAI Decisions API versus 2,619 ms to first text on the Responses API (single run, not a benchmark).
- **Risk checks overlap with streaming.** Each command is assessed as soon as its line arrives, so safety does not wait for the whole reply.
- **Connections are warmed while you speak.** For ChatGPT plan, local HTTP, Colab and Strata planners, a session opens the provider connection when it starts, and pooled HTTP connections stay open between turns. Warm-up normally finishes while you are still talking, so the first task does not pay for DNS, TCP and TLS setup. `warm()` sends `GET /models` only: no prompt, no screenshot, no tokens.
- **Live frames follow activity, not a polling clock.** The Live mode frame pacer waits on an event instead of waking every 100 ms, and mic voice, voice-activity detection and tool calls wake it at once while max FPS is still enforced.
- **Repeated pointing is cached.** In Live mode, a successful point on the same frame and target is reused without another model call, and identical concurrent lookups share one call. A new frame always misses the cache; failures are never cached.
- **Smaller screenshots for your own Qwen.** `freefall setup --planner colab` or `--planner strata` caps screenshots at 1024 px. With the real Qwen3.5-35B-A3B, 8 of 11 test clicks hit at 1024 px against 9 of 11 at 1280 px (the extra miss was 2 px off), and each step took 28% less time, because the screenshot is what the model processes each step (the planner prompt is cached). Details in [the Colab guide](docs/google-colab-qwen35.md#make-it-faster).
- **A label after a click is fine.** Qwen models sometimes write `click 750 534 save`, `click 615 110 left 1`, `click 65 13 [left]` or `click (615, 110)`. Freefall clicks the point instead of throwing the step away, and a `done` that follows a rejected line no longer ends the task; words that would change the click (`shift`, `hold`, `drag`) are still refused.
- **No settle wait after a turn that only speaks.** A turn that only says, notes or finishes does not wait the full 1.5 s screen-settle budget. Real clicks, typing and other acting commands still wait for a fresh frame and still refuse an unverified `done`.

## Freefall compared

<p align="center">
  <img src="assets/freefall-feature-compare.png" alt="Freefall compared with the two products in the table below on open source, models, platforms and price. Freefall: MIT, any model, macOS, free apart from your model usage.">
</p>

| | Freefall | OpenAI Skydive | HeyClicky |
|---|---|---|---|
| Open source | Yes, MIT | No | No (an old MIT snapshot exists) |
| Models | Any: OpenAI, Anthropic, Gemini, OpenRouter, local | OpenAI only | Chosen by the vendor |
| Platforms | macOS; Windows and Linux in preview | macOS | macOS and Windows |
| Price | Free, you pay your model usage | ChatGPT Pro, from $100 a month | Free tier, $20 and $100 plans |

Details for other products as of December 2026.

## Command grammar

```
move X Y            click X Y [left|right|middle] [xN]     double X Y
drag X1 Y1 X2 Y2    scroll X Y DX DY                        type "text"
press KEY[+KEY]     hold KEY | release KEY                  wait MS
hold mouse [left|right|middle] | release mouse
inspect X Y W H     say "short spoken reply"                done "summary"
task add "..." | task activate ID | task done ID | note "..."
point "Click the \"Apply\" button"   (pointer lane, when configured)
press #N            type #N "text"      focus #N             (accessibility element N)
open "Safari"       open "Downloads"                        (open an app or a folder)
open "https://example.com"   open "mailto:hello@example.com"  (Mac app, web page or mail draft)
point X Y ["label"] | point #N ["label"]                     (Guide mode: show, never act)
circle X Y R        arrow X1 Y1 X2 Y2   highlight X Y W H    clear   (ink on the overlay)
```

**Instant commands.** These requests skip the model: the brain matches them first and sends the lines above through the same safety gate and mode.

| Say or type | Runs |
|---|---|
| scroll up / down [N], scroll down a bit | `scroll` at the pointer (push to talk) or the screen centre |
| next tab, previous tab | `press control+tab`, `press control+shift+tab` |
| zoom in, zoom out | `press cmd+=`, `press cmd+-` |
| press cmd+t, press return | `press ...` |
| click, double click, right click | at the pointer when you release the talk shortcut (⌃Space by default) |
| type hello, type "see you at 5, ok" | `type "..."` (quote text that reads like a task) |
| open Safari, open the Downloads folder | `open "..."`: Background opens without taking focus, Drive brings it forward, Dry-run only checks the name |
| open example.com, open github.com/trending | The Mac app adds `https://` to a bare domain and opens it in the default browser. Private mode requires the shared browser. |
| open mailto:hello@example.com?subject=Hello%20there | Start a draft in the default mail app. Only `subject` and `body` are supported. Private mode refuses mail drafts. |
| again, a little more | repeats the last scroll (or half of it) within 15 seconds |

Coordinates are screenshot pixels; the executor maps them to screen points. When the app limits itself to one target app, each turn also lists that app's accessibility elements as `#N`, and the model can act on an element by its number instead of guessing pixels. The app checks the element again right before acting and refuses if it changed.

For models that use a 0–1000 grid, Guide scales each point of a pen or marker stroke to the screenshot. It clips the bounds of boxes, highlights, ellipses and eraser marks to the frame. If both ends of a line or arrow land on one pixel, Guide rejects it.

## What leaves your computer

While Freefall runs, it streams your screen to the model you pick, like other screen agents. The first time, one screen says so before any frame is sent: "Freefall sends your screen, your voice and the text of the app you are using to <provider>, while it is running." You accept it once. While it is connected, the menu bar shows what goes where: "Screen → OpenAI" while it works for you, "Shared with OpenAI when you ask" while idle, and "OpenRouter (Google model)" when a router passes your request on.

| What | Whole screen (default) | Private mode (one app) |
|---|---|---|
| Screen frames | Every window on the display you use | That app's windows only, the rest black |
| Voice | While you hold the talk shortcut (⌃Space by default), or always while Live is on | Same |
| Accessibility text | The app being acted on; never password fields | That app only; never password fields |

| Who gets it | What | How often |
|---|---|---|
| Your model (OpenRouter, OpenAI, Anthropic, Google, DeepSeek) | Newest frame, task, accessibility text, your notes for the app in use | Once per planning turn |
| Qwen3.5-35B-A3B in your Google Colab runtime | Same, sent through your HTTPS tunnel to Google Colab | Once per planning turn |
| Gemini Apps through `freefall gemini-bridge` | Tool calls and screen frames Gemini requests while the bridge runs | While you ask Gemini to act |
| Nobody: Gemini Link (`gemini_link = true`) | Reads the visible Gemini app conversation on this Mac to find task lines; only the task text goes to Freefall's own brain | Every 0.35 s while the Gemini app is open |
| Nobody: Gemini Link listening (`gemini_link_listen = true`) | Transcribes what the microphone hears with a speech model on this Mac and keeps only sentences that start with "Freefall,"; audio is never stored or sent | While the brain runs |
| Live model (Google by default, or OpenAI) | Voice and screen | While Live is on: about 1 frame a second while you talk |
| DeepSeek, if it is your model, no OpenAI key is saved and no speech model on this Mac is selected | Push-to-talk audio | Per push to talk |
| OpenAI, if its key is saved | Push-to-talk audio, unless a speech model on this Mac is selected; the action and frame for the safety check | Per push to talk; per click or typed text |

A local model keeps it all on your Mac. Qwen in Colab sends frames to your Google Colab runtime, not to a model vendor API. Settings > Privacy switches between the whole screen and Private mode.

## Safety

Freefall acts for you and stays out of your way, and you can always stop it:

- **Background by default in the app.** It acts in your apps while your pointer stays put. Dry-run (plans, posts nothing) and Drive (real mouse and keyboard, its own opt-in in Settings) are one click away. The command line stays dry-run unless you pass `--live` and confirm.
- **Asks only before what you cannot undo.** Sending a message or email, deleting, purchases and payments, and entering credentials ask first. Everything else runs without a prompt. Settings > Safety turns confirmations off entirely.
- **Esc twice stops everything.** Press it twice within one second; held keys are released. `--live` refuses to start if it cannot listen for this.
- **Your input wins.** In the CLI and in the app's Drive and Dry-run modes, moving the mouse or typing stops the agent. In Background mode you keep working in other apps while it acts, and Esc twice still stops it. With a gamepad, head pointer or other assistive pointer, set Settings > Safety > Pointer tolerance to Assistive: pointer drift no longer counts as taking over, while a deliberate move, a click or a key still does.
- **Passwords stay out.** Password and secure field values are never read or sent.
- **No telemetry.** Timing logs stay on your machine under `runs/`. Frames go only to the model providers you choose; use a local model if that is not acceptable.
- **MCP is local by default; the Gemini bridge is opt-in.** `freefall mcp --http` binds to `127.0.0.1` and requires a static bearer token. `freefall gemini-bridge` (or `mcp --http ... --oauth`) opens a public HTTPS tunnel with OAuth 2.1, a pairing PIN and revocable tokens, and serves only the MCP and OAuth routes. Anyone with a valid token can use the same brain and see screen images. Share it only with clients you trust, and stop the bridge with `Ctrl+C` when you are done.

Report vulnerabilities privately; see [SECURITY.md](SECURITY.md).

## FAQ

**Do I need an API key?** Not to try it: the Demo model is scripted and runs offline, a local model through Ollama needs no key, and Qwen3.5-35B-A3B in your Google Colab runtime uses a random tunnel key saved locally, not a provider account key. For hosted models, one OpenRouter key gives you most models; OpenAI, Anthropic and Gemini keys work directly.

**Where do my keys go?** The app keeps provider keys in your login Keychain and passes the ones the brain needs (your model's key, the Live model's key, and OpenAI's for voice) to the brain it starts, as environment variables of that one process. A brain you start yourself, and the command line, read your environment instead. Provider keys are never written to files or logs, and provider errors that echo a key back are scrubbed before they are shown or logged. Two new local-only state files exist for the optional features: `~/.freefall/colab.json` (mode `0600`) holds your Colab tunnel URL and random tunnel key, and `~/.freefall/mcp-oauth.json` (mode `0600`) holds the Gemini bridge's OAuth client metadata and token hashes, never plaintext tokens.

**What leaves my Mac?** Your whole screen while Freefall runs (or one app's windows in Private mode), your voice while you hold the talk shortcut (⌃Space by default) or while Live is on, and the text of the app you are using, sent to the providers you picked. See [What leaves your computer](#what-leaves-your-computer). There is no telemetry. Pick a local model if nothing should leave the machine.

**Will it take over my mouse?** Only in Drive mode, which you have to allow in Settings. Dry-run posts nothing, and Background acts in your apps while your pointer stays put. Esc twice stops everything in every mode.

**What does `network (cache write failed)` mean in `freefall models`?** The list is fresh, but Freefall could not save it for offline use. Check that the `catalog` folder under your configured `data_dir` is writable, then retry with `--refresh`.

**Do I need Xcode?** No. The Command Line Tools build and test everything.

**The app says it cannot find its brain.** Run `make app` in the Freefall folder (it records where the brain lives), then click Retry. `make doctor` explains anything else that is missing.

**Windows or Linux?** In preview. Freefall runs on macOS 14 or later, and v0.2.0 adds a Windows preview (an MSI installer, not signed yet) and a Linux preview (an AppImage for X11 and Wayland), on the [releases page](https://github.com/walidboulanouar/freefall/releases). Both still need more testing on real machines, so expect rough edges and please report what you find.

## Roadmap

- Signed and notarized app downloads, so you do not need to build the app yourself.
- MCP server: more tools, and a live check of the Gemini connected-app OAuth flow on Google's side.
- More providers and decision backends.
- Published latency benchmarks across models.

## Contributing

Pull requests are welcome. Tests run offline with no network and no real input. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the rules that keep this safe to run on people's machines.

```bash
make test                     # Python tests, then Swift tests (CI runs the same on macOS)
```

## License

MIT. See [LICENSE](LICENSE).

The optional pointer lane talks to [Dexter-1 0.8B](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) by Steelman Labs, whose model and [server code](https://github.com/Steelman-Labs/dexter) are licensed under Apache 2.0. Neither is bundled; you run the server yourself.
