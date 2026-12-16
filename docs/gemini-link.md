# Gemini Link: talk to the Gemini desktop app, Freefall does the work

Gemini Link lets you use the **Gemini app for Mac**, signed in with your own Google account, as the voice and chat front end for Freefall. You talk to Gemini as usual; when you ask for something on your Mac, Freefall's planner (for example **Qwen3.5-35B-A3B in your Google Colab**) sees the screen and does the clicking and typing.

- It uses the Gemini app on **your Google account and Gemini plan**. It does not use Antigravity, Gemini CLI or an API key.
- It only **reads** the Gemini app. It never types into Gemini, clicks in it or reads its network traffic.
- Every task goes through Freefall's normal safety gate: the current mode (Dry-run, Background, Drive, Guide), confirmations before sending, deleting, paying or entering credentials, and Esc twice to stop.

## Why it works this way

Google offers no API or plug-in point inside the Gemini Mac app, and consumer Google accounts can no longer sign in to Gemini CLI (since 18 June 2026; those accounts were moved to Antigravity and its separate quota). Custom connected apps (Freefall's `gemini-bridge`) work on gemini.google.com, but Google does not document them in the Mac app. What the Mac app does offer, like any Mac app, is its window: Gemini Link reads the conversation from it.

## Set it up

```bash
freefall setup               # planner = Colab Qwen, decider = local, gemini_link = true; then checks
freefall gemini-link prime   # copies a one-paragraph instruction for Gemini to the clipboard
freefall gemini-link check   # can Freefall read the Gemini app right now?
```

1. Install the Gemini app from [gemini.google/mac](https://gemini.google/mac/), sign in, and open a chat (Option+Shift+Space opens the full window, Option+Space the mini chat).
2. Paste the `prime` text into a new chat and send it. To make it stick for every chat, including voice, save it under Gemini's **Settings > Personal context / Saved info** (the name differs between rollouts).
3. Give the process that runs Freefall the **Accessibility** permission (System Settings > Privacy & Security > Accessibility): the Freefall app, or your terminal app for the CLI. For the OCR fallback also give it **Screen Recording**. The Freefall app asks for both during onboarding anyway.
4. Restart the Freefall app so its brain reads `gemini_link = true`. The brain waits quietly until Gemini is open and readable, then prints `Gemini Link: watching the Gemini app`.

Without the app, run the brain and the link yourself:

```bash
freefall serve &
freefall gemini-link --provider colab:qwen3.5-35b-a3b
```

## Use it

Two ways to start a task, in typed chat or in voice mode:

| You do | What Freefall sees | What happens |
|---|---|---|
| Say or type **"Freefall, open Safari and search for the weather"** | your own message starting with the wake word | Freefall runs `open Safari and search for the weather` |
| Ask Gemini naturally, e.g. "can you open my downloads folder?" (after priming) | Gemini's reply line `FREEFALL: open the Downloads folder in Finder` | Freefall runs that task |
| Say **"Freefall, stop"** (or Gemini replies `FREEFALL: stop`) | a stop line | the running task stops and queued tasks are dropped |

Wake words default to `freefall`, `free fall`, `skydive` and `sky dive`, followed by a comma, colon or similar (speech-to-text usually adds one), or preceded by "hey"/"ok" ("hey freefall open Mail"). Change them with `--wake jarvis,computer` or `gemini_link_wake = "jarvis"`.

Rules that keep it predictable:

- **History never runs.** Everything already visible when the link starts is ignored. Only new lines start tasks.
- **Streaming is waited out.** A line runs once it has stopped changing for 0.8 s (`--settle`), so a reply Gemini is still writing, or speech-to-text still revising, does not run half-finished.
- **Each line runs once.** A message that scrolls away and back is not run again. Saying the same command again ("Freefall, scroll down" twice) runs it again.
- **One task at a time.** A task that arrives while another runs is queued (up to 8) and starts when the first finishes.
- **The prompt box is ignored.** Text you are still typing in Gemini's input field never runs.
- **No double runs from Gemini's echo.** If you say "Freefall, open Safari" and Gemini also answers `FREEFALL: open Safari`, it runs once: a similar task from the other side within 30 seconds counts as the same request. (Gemini's marker is the capitalised `FREEFALL:`; your words are everything else.) The priming text also asks Gemini to stay quiet when you already used the wake word, and Gemini repeating the priming example never runs.
- **Your app comes back to the front.** Gemini Link remembers the app you were working in before you switched to Gemini and brings it back to the front just before the task starts, so the planner sees your work, not the Gemini window. Gemini is not hidden or closed, so a voice session keeps going. Turn this off with `--no-refocus` or `gemini_link_refocus = false`.

## Voice mode

Gemini Link reads the text Gemini shows. In typed chat, and in voice conversations whose transcript appears in the window, your words and Gemini's `FREEFALL:` lines are both visible and both work.

Freefall also **listens**: it hears "Freefall" on the Mac's microphone while you talk to Gemini, so voice mode works whether or not your Gemini app shows a transcript. macOS lets Gemini and Freefall use the microphone at the same time. `freefall setup` turns this on and downloads the on-device speech model (`parakeet:v3`, about 0.6 GB) if it is missing; `--no-listen` leaves the microphone alone. In the Mac app: **Settings > Voice**, download a speech model, then turn on **Gemini voice mode**.

The flow:

1. Open the Gemini app and start voice mode.
2. Say **"Freefall"**. A short sound (Tink) means Freefall heard it and is waiting for the next 8 seconds.
3. Say what to do: *"open Safari and search for the weather in Paris"*. A second sound (Pop) means the task went to Freefall, and it starts on your screen.

Or say it in one breath: *"Freefall, open Notes and write a shopping list"*. *"Freefall, stop"* (or "Freefall" ... "stop") stops a running task at once. Gemini, primed once with `freefall gemini-link prime`, just says "On it" instead of answering the request itself.

How it behaves:

- **Only wake-word sentences count.** Each thing you say is transcribed on the Mac and dropped unless it starts with a wake word, or follows "Freefall" said on its own within 8 seconds. "Freefall, open Safari" starts a task, and "Freefall, stop" stops one at once.
- **Nothing leaves the Mac.** The listener hears everything said near the Mac, so it refuses any speech-to-text that runs in the cloud. It uses `gemini_link_stt`, or your `stt` if that runs on this Mac, or else `parakeet:v3`. Any on-device model works: `parakeet:v3`, `canary:180m-flash`, `whisper:small`, `whisper:turbo` or a loopback `whisper-local` server.
- **One request runs once.** When the same request is also seen in Gemini's window, or Gemini reads it back aloud through the speakers, the duplicate is dropped.
- **It is fast.** It waits only for you to stop talking (about half a second) plus the transcription, about 0.15 s with Parakeet on a laptop CPU. It does not wait for Gemini's window to settle.
- **It forgives speech-to-text.** Spoken, "Freefall open Notes" works without the comma, and a misheard "Freeful" or "Free fall" still counts. "Freefall is great" and "free fall in physics class" do not. For the best results, make a tiny pause after "Freefall".
- **Tested with real speech recognition.** `scripts/dev/real_listen.py` speaks 21 sentences in two voices at two speeds through the VAD, Parakeet v3 and the parser, including "Freefall." and "Hey Freefall." said alone with the request as the next sentence. Across runs, 43 to 44 of 44 requests were caught and 0 of 40 other sentences fired; transcription took about 0.15 s per sentence.
- **Talking over Gemini.** If Gemini is still speaking when you say "Freefall", the speech model tends to write down only one of the two voices. A long stretch of audio with no wake word is transcribed again from each point where a louder voice starts, and there a garbled wake word ("Rayfall", "Free haul", "Pre call") also counts. `scripts/dev/talk_over_gemini.py` measures it: with Gemini at a third of your loudness, 12 to 15 of 16 interruptions are heard (none before); with Gemini as loud as you, 1 to 5 of 16; no false alarms. Headphones avoid the problem.
- **It needs the Microphone permission** for the process that runs Freefall: the Freefall app (which already asks for it for push to talk), or your terminal for `freefall gemini-link --listen`. It needs neither Accessibility nor Screen Recording, so it starts even while the screen reader is still waiting for them.

## How it reads Gemini

1. **Accessibility (default):** the text elements of the Gemini app's windows, in document order, without the editable prompt box. Fast (usually tens of milliseconds) and exact. It also switches on the accessibility tree for Chromium-based builds (`AXManualAccessibility`).
2. **On-device OCR (fallback):** when the accessibility tree has no conversation text, the Gemini window is captured with `screencapture -l <window>` and read with Apple Vision (`VNRecognizeTextRequest`), at most about once a second. Nothing leaves the Mac. Needs Screen Recording.

`--source ax` or `--source ocr` forces one of them; `freefall gemini-link check --verbose` prints what was read.

## Settings

| Setting | CLI flag | Default | Meaning |
|---|---|---|---|
| `gemini_link` | (brain) | `false` | The brain started by the app or `freefall serve` runs the link |
| `gemini_link_source` | `--source` | `auto` | `auto`, `ax` or `ocr` |
| `gemini_link_wake` | `--wake` | `freefall, free fall, skydive, sky dive` | comma-separated wake words |
| `gemini_link_refocus` | `--no-refocus` | `true` | bring back the app you were using before each task |
| `gemini_link_listen` | `--listen` / `--no-listen` | `false` (`freefall setup` turns it on) | hear "Freefall" on the microphone (voice mode); `freefall serve --gemini-voice` and the app's Gemini voice mode switch turn on the link and this |
| `gemini_link_stt` | `--stt` | `""` | on-device speech model for listening; `""` = `stt` if it runs on this Mac, else `parakeet:v3` |
| | `--settle` | `0.8` | seconds a line must hold still |
| | `--poll` | `0.35` | seconds between reads (slower automatically for huge chats) |
| | `--mode`, `--provider`, `--decider` | the session's | per-task overrides for the CLI link |
| | `--print-only` | | print tasks instead of running them (for testing) |

Every setting also works as an environment variable, e.g. `FREEFALL_GEMINI_LINK=1`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Missed when you talk over Gemini | When Gemini is still answering through the speakers, the microphone hears both voices. Freefall listens again from the moment your voice starts, which catches most requests when Gemini is quieter than you, but few when it is as loud. Wait for Gemini to finish, tap to interrupt it first, turn the speaker volume down, or use headphones. |
| Voice mode does nothing | Run `freefall gemini-link check --voice` and say "Freefall, open Safari". It prints every sentence the Mac heard, whether it counted as a task, and the reason when nothing came through (no microphone permission, wrong input device, no wake word, no speech model). It runs nothing on screen. |
| `the Gemini app is not running` | Open Gemini. The brain keeps waiting and starts by itself. |
| `Accessibility permission is off for this process` | Allow the Freefall app (or your terminal) in System Settings > Privacy & Security > Accessibility, then restart it. |
| `check` reads 0 text blocks | Open a chat window (not just the menu bar). If AX still reads nothing, allow Screen Recording so OCR can work, or try `--source ocr`. |
| Gemini explains how to do it instead of replying `FREEFALL:` | Run `freefall gemini-link prime` again in that chat, or save the text in Saved info. Or start your message with "Freefall," and skip Gemini's reply entirely. |
| A task does not start | `Gemini Link: could not start ...` in the brain log says why: usually the app is not connected, or the mode does not allow acting. Try `--print-only` to see what is parsed. |
| `Gemini Link is not listening: ... not downloaded` | Run `freefall speech-model install parakeet:v3` (or set `gemini_link_stt` to a model you have), then restart. |
| Listening hears nothing | Allow the Freefall app (or your terminal) under System Settings > Privacy & Security > Microphone. When macOS hands Freefall only silence, the app says so in its overlay ("the microphone gives only silence…") within a few seconds of starting, as it does when listening could not start at all. `freefall gemini-link --listen --print-only` prints each task it hears. |
| Tasks start twice | Possible only if the exact same line appears twice in the chat; that is treated as a repeated command. |

## Why Gemini routes the task and Qwen does the clicking

Gemini Link uses Gemini for what the Mac app is good at, and what your Gemini plan pays for: understanding you, by voice or text. The step-by-step screen work (see the screen, decide where to click, check the result, repeat) needs a model Freefall can call many times a second with screenshots, which the Gemini app does not offer. Driving the Gemini app's own window for every step (paste a screenshot, wait for the answer, read it back) would take several seconds per click, cover your screen with Gemini on every step, and break whenever the app's layout changes. So the fast loop runs on your own model, ideally Qwen in your Colab, and Gemini decides *what* to do. If you prefer Gemini to plan each step and have a Gemini API key, use a Gemini provider (`gemini:` or `gemini-computer-use:`), or connect Gemini on the web through `freefall gemini-bridge`.

## Privacy

Gemini Link reads the visible Gemini conversation on your Mac to find task lines. With listening on, it also transcribes what the microphone hears with a speech model on the Mac and drops every sentence that does not start with a wake word; the audio is never stored or sent. The text is not stored or sent anywhere by the link; only the task text is passed to Freefall's own brain, which then plans with your configured planner (for Colab Qwen: screen frames go to your Colab runtime). What you tell Gemini goes to Google under your account, as always.
