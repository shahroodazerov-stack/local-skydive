# Strata: Qwen MoE models on your own GPU or Mac

[Strata](https://github.com/Niko1221/Strata) (MIT) is a local inference engine for Qwen-family mixture-of-experts models: Qwen3.6-35B-A3B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and others. It runs on NVIDIA and AMD GPUs and on Apple Silicon, and serves an OpenAI-compatible API. Freefall can use it as the planner with the `strata:` provider. Use it when you have a machine that can run the model yourself, instead of (or as well as) [Qwen in Google Colab](google-colab-qwen35.md).

## Quick start

On the machine with the GPU (your Mac with Apple Silicon is fine):

```bash
strata launch --family qwen36 --vision on
```

`--vision on` matters: Freefall plans from screenshots, so the model must read images.

Then, on the Mac that Freefall controls:

```bash
export STRATA_API_KEY=$(strata launch --show-key)   # only if your Strata asks for a key
freefall strata check                               # server, model, reads a test picture, timing
freefall setup --planner strata                     # makes Strata the planner and checks again
```

For one run without changing your config: `freefall run --provider strata: --text "open Safari"`.

## What `freefall strata check` tells you

```
Strata:
  [ok] Strata: Qwen3.6-35B-A3B at http://127.0.0.1:8080/v1
  [ok] reads screenshots (first token after N s); clicks are read on the norm1000 grid
```

It asks `/v1/models` which model is loaded, then sends one small picture with a word on it and checks the answer. When something is wrong it says what to do:

- **Not reachable:** start it with `strata launch --family qwen36 --vision on`, or pass `--url`.
- **HTTP 401/403:** export `STRATA_API_KEY=$(strata launch --show-key)`. The key itself is never printed.
- **Does not read the picture:** relaunch with `--vision on`.

`freefall strata check --no-request` only checks the server and model, without a model request.

`freefall strata bench` measures click accuracy and seconds per step on a drawn Mac test screen (a dry run: nothing is clicked). `--edges 1024,1280` compares screenshot sizes; `-v` prints what the model wrote.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `FREEFALL_STRATA_BASE_URL` or `--url` | `http://127.0.0.1:8080/v1` | Strata's API address |
| `FREEFALL_STRATA_API_KEY` or `STRATA_API_KEY` | none | Bearer key, read from the environment at call time and never written to disk |
| `strata_think = true` in the config | `false` | Strata thinks at "high" by default. Freefall turns that off (`reasoning_effort: "none"` and `enable_thinking: false`) so each step returns a command line quickly. Turn it back on for hard tasks. |
| `max_edge` | `1024` after `setup --planner strata` | Screenshot size. Fewer image tokens, faster steps; see the size measurements in [the Colab guide](google-colab-qwen35.md#make-it-faster). |
| `strata:<model>` | `strata:` | Strata serves whatever it loaded; the name only changes how clicks are read (below). |

**Click coordinates.** Qwen3.5, Qwen3.6, Qwen4 and Qwen3-VL point on a 0-1000 grid, and Freefall reads `strata:` clicks that way. If you load a model that points in pixels (Qwen2.5-VL, for example), name it, e.g. `strata:qwen2.5-vl-7b`, or set `coordinate_space` in the config.

## Strata on another machine

Strata's `--access lan`, `--access tailscale` and `--access cloudflare` modes publish the API beyond the machine. Point Freefall at it with `--url` or `FREEFALL_STRATA_BASE_URL`. Screenshots of your Mac go to that address, so use an `https://` URL (Tailscale or Cloudflare) over any network you do not fully trust, and keep the API key on.

## How it was tested

`tests/test_strata_provider.py` runs Freefall against a fake Strata server: payload (thinking off, images as data URLs), key handling, `/v1/models`, every failure message of `freefall strata check`, and `freefall setup --planner strata`. `freefall strata check` was also run against a real llama.cpp server with a real Qwen3.5 vision model and the same API shape: it read the test picture, and a wrong key gave the 401 message. Strata itself has not yet been run by this fork's author; if `freefall strata check` fails on your setup, please open an issue with its output.
