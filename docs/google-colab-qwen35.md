# Qwen3.5-35B-A3B in Google Colab, through Colab MCP

Freefall can use **Qwen3.5-35B-A3B** (35B total / 3B active, multimodal MoE) running in your own Google Colab runtime as the planner for your Mac. This guide covers the two supported routes:

1. **Google Colab MCP** (`freefall colab start`): Freefall finds or creates a Colab runtime, starts the model and a tunnel, and saves the endpoint for you.
2. **Bring your own endpoint** (`freefall colab connect`): run the notebook or script yourself and paste the printed URL and API key.

The model stays in Colab; Freefall sends screen frames and commands to it over an HTTPS tunnel protected by a random API key. Your Mac still runs the same safety gate, modes (Dry-run, Background, Drive, Guide), and Esc-twice stop.

## Hardware: any Colab GPU with 15 GB or more

`--backend auto` (the default) picks the server from the GPU it finds:

| Colab GPU | Memory | Backend | What to expect |
|---|---|---|---|
| A100 40 GB / 80 GB, H100, L40S | 40-80 GB | **vLLM**, `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | Fastest. Whole model on the GPU; 16k context on 40 GB, 32k on 70 GB+. |
| L4 (Colab Pro) | 24 GB (about 22.5 GiB usable) | **llama.cpp**, GGUF from `unsloth/Qwen3.5-35B-A3B-GGUF` | A Q4 quant (about 19 GiB) fits almost or entirely on the GPU. Good speed. |
| T4 (free tier) | 16 GB | **llama.cpp**, GGUF | The MoE expert weights of the first layers stay in CPU RAM (`--n-cpu-moe`). Works; slower per step. On the free tier (about 12 GB RAM) a Q3 quant is picked; with **High-RAM** a Q4. |
| V100, CPU only | | | Not supported. |

How the llama.cpp route works:

- The first run compiles `llama-server` with CUDA for exactly your GPU (about 5 to 12 minutes). If Google Drive is mounted at `/content/drive` (the notebook's first cell has a switch), the binary is cached in `MyDrive/freefall-cache/` and the next runtime skips the build.
- It lists the GGUF repo through the Hugging Face API and picks the best quant that fits: entirely on the GPU if possible, otherwise one that keeps under 40 % of the weights in CPU RAM. `--quant Q4_K_M` overrides this.
- It reads the downloaded GGUF headers to compute exactly how many layers' experts must live in CPU RAM, starts `llama-server` with the vision projector (`mmproj`, F16), flash attention, an 8-bit KV cache and `--jinja`, and if the GPU still runs out of memory it retries with more layers offloaded.
- The API key is written to a `0600` key file (`--api-key-file`), never put on the command line.

What was checked against real files and models (Linux, CPU only; no Colab GPU):

- **The real Qwen3.5-35B-A3B Q4_K_M GGUF** (Docker Hub `ai/qwen3.5:35b-a3b-q4_K_M`, header only): 40 layers, 256 experts with 8 active. 18.12 GiB of expert weights plus 2.37 GiB of everything else add up to the 20.50 GiB file. With the default 3.2 GB overhead, the offload comes out as:

  | GPU | `--n-cpu-moe` | Expert weights in CPU RAM |
  |---|---|---|
  | T4 | 20 | 9.1 GiB, too much for the free tier's RAM, so a smaller quant is chosen there |
  | L4 | 3 | 1.4 GiB |
  | A100 | 0 | none |

- **llama.cpp itself:** `llama-server` built from source accepts every flag the bootstrap passes, enforces the key file, and streams to Freefall's provider (`tests/test_colab_llamacpp_live.py`).
- **A real vision model** (SmolVLM) reads the screenshots Freefall sends (`tests/test_colab_llamacpp_vision_live.py`).
- **A real Qwen3.5 model** (4B, same family, chat template and vision encoder) drives Freefall's planning loop, and its click lands on the right Dock icon (`tests/test_colab_qwen35_live.py`). This check found that Qwen3.5 points on a 0-1000 grid, not in pixels. Freefall now reads Qwen3.5 coordinates that way; before, clicks went to the wrong place.
- **Whole tasks through the full stack:** `scripts/bench_speed.py --planner colab` sends a spoken request through the brain's websocket, session, planner and safety gate to a simulated app. With real Qwen3.5-4B on a laptop CPU it passed 3 of 4 scenarios: clicking the Search button, typing a query and pressing Search, and reading the result label back. It missed "Open the find bar" (it typed "Find bar" instead of pressing cmd+f), which is the small model's mistake; 35B-A3B is far stronger. Each step took 15-30 s on the CPU. On a Colab GPU, prompt processing is tens of times faster.
- **The real Qwen3.5-35B-A3B** (Docker Hub `ai/qwen3.5:35b-a3b-q4_K_M`, checksum verified; run CPU-only and memory-mapped, with `--no-repack` to fit 15 GB of RAM) passed all five bench scenarios through the full stack: click, search (3 of 3 runs), open the find bar, read the label back, and scroll. Its first runs exposed three Freefall problems, now fixed:
  - it writes `click #2 left x1`, which Freefall used to reject;
  - it typed before focusing the field (the prompt now says to click the field first);
  - it once copied the `#N` placeholder literally (the prompt now gives a concrete example).

  On this CPU a step took 45-100 s, nearly all of it prompt processing for the screenshot and the planner prompt. A repeated identical step took 3 s thanks to llama.cpp's prompt cache. A Colab GPU does the same prompt processing tens of times faster.

Bootstrap flags for this route: `--backend llamacpp`, `--quant`, `--n-cpu-moe N`, `--gguf-repo`, `--gpu-overhead-gb` (default 3.2), `--llama-server /path` (skip the build), `--llamacpp-ref <tag>` (pin a llama.cpp version) and `--no-vision`.

The vLLM route uses vLLM 0.17 or newer with the official `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` checkpoint, `qwen3` reasoning parser, `qwen3_coder` tool parser, up to four images per prompt, one sequence, and `--trust-remote-code`. vLLM is installed automatically the first time if the runtime does not have it. Qwen thinks by default; the Freefall `colab:` provider sends `chat_template_kwargs: {"enable_thinking": false}` so command lines start sooner (both servers support it). Start with `decider=local` if you do not have an OpenAI key. The vLLM API key is passed in `VLLM_API_KEY`, not on the process command line.

## Route 1: Google Colab MCP (`freefall colab start`)

Freefall speaks MCP as a client to Google Colab. There are two Colab MCP servers:

| Transport | Server | When to use |
|---|---|---|
| `http` | Hosted endpoint `https://colaboratory.googleapis.com/mcp` | Full runtime management: lists/creates runtimes and sessions, executes code. Needs a Google OAuth access token with the `colaboratory` scope and a Google Cloud quota project. |
| `stdio` | Open-source bridge `googlecolab/colab-mcp` (`uvx --from git+https://github.com/googlecolab/colab-mcp colab-mcp`) | Bridges to a Colab tab in your browser. No OAuth token, but you must be signed in to Colab and the tab must run a GPU runtime (A100 fastest; L4 or T4 work through llama.cpp). If no tab is connected, Freefall calls `open_colab_browser_connection`, which opens a Colab scratch tab and waits up to 60 s; switch that tab to a GPU runtime before the wait ends. Then Freefall adds, runs and deletes a temporary code cell for each step. Tools appear after connection through `notifications/tools/list_changed`. For automatic runtime selection, use the hosted MCP endpoint or the notebook route. |

```bash
# Hosted endpoint (auto picks http when FREEFALL_COLAB_ACCESS_TOKEN is set)
export FREEFALL_COLAB_ACCESS_TOKEN="$(gcloud auth print-access-token --scopes=https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/cloud-platform)"
freefall colab start

# Local browser bridge (auto picks stdio when no token is set)
# 1. Install uv (https://docs.astral.sh/uv/) and sign in at https://colab.research.google.com.
# 2. Keep a GPU Colab tab connected (A100 fastest; L4/T4 work), or be ready to switch
#    the scratch tab that Freefall opens to a GPU runtime within 60 seconds.
# 3. Then:
freefall colab start --transport stdio

# Explicit choices and reuse
freefall colab start --transport http --runtime-id abc123 --timeout 1800
```

What `start` does:

1. Lists runtimes and reuses the best suitable one, or asks for eligible runtime specs in this order: H100/H200, A100 80 GB/40 GB, L40S, then L4, then T4 (V100 and CPU are skipped). A new runtime needs a fresh UUID as `requestId`.
2. Reuses the saved session when the runtime matches, or opens a Jupyter session on that runtime.
3. Uploads the bootstrap script to `/content/freefall_qwen35_bootstrap.py` and starts it detached (so the MCP tool's 600-second limit never cuts off the first model download). Each `execute_code` call uses a new `executionId` UUID. A stale state file from an older run is removed before launch. With the stdio browser bridge, Freefall adds and runs a temporary code cell and deletes it afterwards.
4. Polls `/content/freefall-colab-state.json` until the script prints `FREEFALL_COLAB_READY {...}`: base URL, random API key, model name, GPU. The bootstrap verifies the vLLM server and the public tunnel before it writes that line.
5. Saves the private profile to `~/.freefall/colab.json` (folder `0700`, file `0600`). It prints the provider spec:

```text
Qwen is ready in Colab: https://<random>.trycloudflare.com/v1 (GPU NVIDIA A100-SXM4-40GB)
Provider: colab:qwen3.5-35b-a3b
```

Use it:

```bash
freefall doctor
freefall colab status
freefall run --dry-run --provider colab:qwen3.5-35b-a3b --decider local --text "open Safari"
freefall run --live --provider colab:qwen3.5-35b-a3b --decider local --text "open Safari"
```

Other commands:

```bash
freefall colab stop             # stops vLLM and cloudflared inside Colab; runtime stays allocated
freefall colab stop --forget    # also deletes ~/.freefall/colab.json
freefall colab doctor           # shows profile fields (never the key) and probes the endpoint
```

After `stop`, disconnect or delete the runtime in Colab so it stops using compute units.

### Transport overrides

| Variable | Meaning |
|---|---|
| `FREEFALL_COLAB_MCP_TRANSPORT` | `auto` (default), `stdio` or `http` |
| `FREEFALL_COLAB_ACCESS_TOKEN` | Google OAuth token for the hosted endpoint (never printed, never written to the profile) |
| `FREEFALL_COLAB_MCP_URL` | Override the hosted MCP URL (default `https://colaboratory.googleapis.com/mcp`) |
| `FREEFALL_COLAB_MCP_COMMAND` | Override the stdio command (default `uvx --from git+https://github.com/googlecolab/colab-mcp colab-mcp`) |
| `FREEFALL_COLAB_PROFILE` | Override the profile path (default `~/.freefall/colab.json`) |

The stdio bridge needs client support for `notifications/tools/list_changed`; Freefall uses the official `mcp` Python SDK for `initialize`, `tools/list` and `tools/call`, and imports it only when a connection opens.

## Route 2: notebook, then `freefall colab connect`

```bash
freefall colab notebook --out Freefall_Qwen35_Colab.ipynb
```

Open the notebook in Google Colab. Pick **Runtime > Change runtime type** and a GPU (A100 is fastest; L4 and the free T4 work through llama.cpp), then run all cells. The notebook:

- lets you mount Google Drive to cache the llama.cpp build (optional);
- writes `/content/qwen35_bootstrap.py` (same file as `scripts/colab/qwen35_bootstrap.py`);
- starts vLLM (A100-class GPUs, installed on first use) or llama.cpp (T4, L4) on `127.0.0.1:8000` with a random API key;
- downloads `cloudflared` and opens a Cloudflare quick tunnel (or pass your own tunnel URL with `--tunnel-url`);
- prints one line:

```text
FREEFALL_COLAB_READY {"base_url":"https://xxxx.trycloudflare.com/v1","api_key":"...","model":"qwen3.5-35b-a3b","backend":"vllm","gpu":"NVIDIA A100-SXM4-40GB",...}
```

Copy `base_url` and `api_key` into Freefall:

```bash
freefall colab connect --url "https://xxxx.trycloudflare.com/v1" --api-key "<api_key>"
# or set FREEFALL_COLAB_API_KEY and omit --api-key
```

Useful bootstrap flags inside Colab:

```bash
!python /content/qwen35_bootstrap.py --help
!python /content/qwen35_bootstrap.py --port 8000 --max-model-len 16384
!python /content/qwen35_bootstrap.py --tunnel-url https://my-tunnel.example
!python /content/qwen35_bootstrap.py --status
!python /content/qwen35_bootstrap.py --stop
```

`--max-model-len` defaults to 16384 on 40 GB GPUs and 32768 on 70+ GB GPUs. A larger context needs more KV-cache memory.

## Make it faster

Each planning step sends one screenshot and waits for Qwen's first command line. What moves that time:

- **The GPU.** An A100 keeps the whole model on the GPU (vLLM); an L4 nearly so; a T4 runs part of the experts on Colab's CPU. That is the biggest factor.
- **Screenshot size: 1024 px.** Qwen spends roughly one token per 32x32 pixels of screenshot, so `freefall setup --planner colab` (or `strata`) caps screenshots at `max_edge = 1024` (default 1280) unless you chose a size of your own. Measured with Freefall's full planner on a Retina-like test desktop (`scripts/dev/size_study.py`, 11 targets: menu bar, sidebar, files, dialog buttons, Dock), on a CPU:

  | Model | 1024 px | 1280 px | 896 px |
  |---|---|---|---|
  | Qwen3.5-35B-A3B | 8/11 hits, 100 s per step | 9/11, 139 s | not run |
  | Qwen3.5-4B | 5/11, 21 s | 5/11, 35 s | 1/11, 18 s |

  The 35B's one extra miss at 1024 px landed 2 px below the target row. Two of the 11 targets are menu-bar items, which Freefall's prompt tells the model to reach by keyboard instead. A GPU is many times faster in absolute terms; the ratio between sizes is what carries over. Set `max_edge = 1280` for more detail on tiny targets. To measure your own GPU, run `freefall colab bench` (1024 px) or `freefall colab bench --edges 1024,1280`: it uses your saved Colab connection, clicks nothing, and prints hits and seconds per step for each size.

  **With the accessibility list.** On a Mac, Freefall also sends the model a numbered list of the buttons, fields and rows it reads through accessibility, so the model can answer `click #3` instead of guessing pixels. `freefall colab bench --elements` measures that path. The real Qwen3.5-35B-A3B at 1024 px, on a later version of the test screen where the save dialog no longer covers the Finder window: 8/11 hits from the screenshot alone (median 110 s per step on a CPU), 9/11 with the list (140 s; the longer prompt costs time). Its one other list miss was `click #2 "File" left 1`, a format Freefall now accepts, which makes 10/11. The run also found three click formats this model writes (`click X Y left 1`, `click X Y [left]`, `click #N "label"`); all are read now.
- **No memory-mapping for offloaded experts.** When some experts live in CPU RAM, the bootstrap loads them without memory-mapping (`--load-mode none`, or `--no-mmap` on older llama.cpp builds), so llama.cpp can repack them for faster CPU matrix maths. It only passes flags that `llama-server --help` lists.
- **Thinking off.** It is off by default (`colab_think = false`); turning it on adds seconds per step.
- **The planner prompt is cached.** Measured with llama-server: the first step processed all 1,918 prompt tokens, and every later step only about 735, because the 1,175-token planner prompt is reused. What is left per step is the screenshot and the request, so the screenshot size is the main lever.
- **Keep the runtime warm.** The first request after start loads caches; later steps are faster. The system prompt is reused between steps (the screenshot comes last), so llama.cpp and vLLM do not re-read it.
- **A stable tunnel.** A Cloudflare quick tunnel adds tens of milliseconds; your own named tunnel or Tailscale (`--tunnel-url`) is similar and keeps the URL across restarts.
- **Measure it.** `freefall bench` logs each clock (capture, request, first token, first action) under `runs/`.

Freefall itself is not the slow part. Against a real llama-server (`scripts/dev/provider_overhead.py`), the Colab provider reaches the first token about 1.5-2 ms later than a bare HTTP request to the same server. Per-step time is the GPU's prompt processing for the screenshot plus the tunnel's round trip.

## Security and privacy

- The vLLM endpoint uses a random 192-bit API key (`--api-key`), and Freefall sends it as `Authorization: Bearer`. The key is saved only in the private Colab profile (`0600`) and the runtime state file (`/content/freefall-colab-state.json`, `0600`). It is redacted from `repr()`, CLI output, status JSON and errors.
- A Cloudflare quick tunnel makes the endpoint reachable on the public internet; without the key, `/v1/models` answers 401. The URL is still public: stop the tunnel with `freefall colab stop` or close the Colab runtime when you are done. For a stable URL, use a named Cloudflare tunnel, Tailscale Funnel, ngrok or your own reverse proxy and pass `--tunnel-url`.
- Freefall refuses cleartext `http://` base URLs for non-loopback hosts and URLs with embedded credentials (`check_base_url`). Loopback `http://127.0.0.1:8000/v1` works for SSH port forwarding.
- Colab MCP's OAuth access token is read from `FREEFALL_COLAB_ACCESS_TOKEN` at connection time, never stored in the profile or printed. The stdio bridge gets a trimmed environment without Freefall API keys.
- Screen frames go to your Colab runtime. Do not put secrets in frames or prompts you would not send to Google Colab under your own account and quota.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `has 15.0 GB of GPU memory, but Qwen3.5-35B-A3B with vLLM needs at least 30 GB` | You forced `--backend vllm` on a small GPU. Use the default `--backend auto` (or `--backend llamacpp`), which runs on T4 and L4. |
| `Not enough memory for Qwen3.5-35B-A3B` | The GPU plus free RAM cannot hold even the smallest quant. Choose a High-RAM runtime or a bigger GPU. |
| llama.cpp build fails (`cmake ... failed`) | Read `/content/freefall-llama-build.log`. Pin a known-good version with `--llamacpp-ref b<NNNN>`, or pass your own binary with `--llama-server`. |
| Slow steps on a T4 | Expected: part of the experts run on Colab's CPU. Use High-RAM (allows a less-offloaded setup), an L4, or an A100 for the fastest loop. The READY line (and `--status` in Colab) shows the quant and `n_cpu_moe` chosen. |
| `no eligible Colab GPU for Qwen3.5-35B-A3B was found` | Your account has no GPU runtime available right now (quota or capacity). Try again later, or open a GPU notebook yourself and use `--transport stdio`. |
| `this Colab MCP server exposes no code execution tool` | The browser bridge opened before the Colab tab connected. Sign in to Colab in the browser tab it opened (or open your own GPU notebook), keep it open, then run `freefall colab start --transport stdio` again. |
| `Could not download cloudflared` | Download it manually into `/content/cloudflared`, or use `--tunnel-url` with your own HTTPS tunnel. |
| `cloudflared did not print a trycloudflare.com URL` | Check `/content/freefall-cloudflared.log`; retry or pass `--tunnel-url`. |
| `Qwen did not become ready within 1500 s` | The first run downloads about 24 GB of checkpoint files. Check `/content/freefall-qwen35-run.log` in Colab, then `freefall colab status` shortly after. |
| `endpoint ... rejected the API key (HTTP 401)` | Re-run `freefall colab connect` with the current key from a fresh `--status` line, or restart the tunnel. |
| `serves ..., not 'qwen3.5-35b-a3b'` | Pass `--model` with the id that `freefall colab status` lists. |
| `freefall colab start` waits on the browser bridge | The bridge opens a Colab scratch tab and waits up to 60 s for the browser connection. Sign in to Colab first, keep the tab open, and switch that tab to a GPU runtime (`Runtime > Change runtime type`). If it times out, retry; a new bridge opens a fresh tab with a fresh token. `uv` must be installed. |
| `has 0.0 GB of GPU memory` or `No NVIDIA GPU found` inside the browser tab | The scratch tab opened by the bridge uses a CPU runtime. Switch it to a GPU (T4, L4 or A100), or use the hosted MCP endpoint (`FREEFALL_COLAB_ACCESS_TOKEN`) which creates a GPU runtime for you. |
| `add_code_cell did not return a cell id` | Update the browser bridge (`uvx --refresh --from git+https://github.com/googlecolab/colab-mcp colab-mcp`); older bridge builds use different tool names. |
| First planner turn is slow | Model cold start and the first image prefill take seconds; later turns are faster. `freefall bench` logs each clock under `runs/`. |

## Files

- `src/freefall/colab/profile.py`: private profile storage and redaction.
- `src/freefall/colab/mcp_client.py`: MCP client for hosted HTTP and stdio bridge; READY parser.
- `src/freefall/colab/provision.py`: endpoint probing, runtime/session selection, launch + poll provisioning.
- `src/freefall/colab/qwen35_bootstrap.py`, `scripts/colab/qwen35_bootstrap.py`: Colab-side server launcher.
- `src/freefall/colab/notebook.py`, `scripts/colab/Freefall_Qwen35_Colab.ipynb`: self-contained notebook.
- `src/freefall/providers/colab.py` (separate provider work): the `colab:` provider that reads the saved profile.
