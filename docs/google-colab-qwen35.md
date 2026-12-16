# Qwen3.5-35B-A3B in Google Colab, through Colab MCP

Freefall can use **Qwen3.5-35B-A3B** (35B total / 3B active, multimodal MoE) running in your own Google Colab runtime as the planner for your Mac. This guide covers the two supported routes:

1. **Google Colab MCP** (`freefall colab start`): Freefall finds or creates a Colab runtime, starts the model and a tunnel, and saves the endpoint for you.
2. **Bring your own endpoint** (`freefall colab connect`): run the notebook or script yourself and paste the printed URL and API key.

The model stays in Colab; Freefall sends screen frames and commands to it over an HTTPS tunnel protected by a random API key. Your Mac still runs the same safety gate, modes (Dry-run, Background, Drive, Guide), and Esc-twice stop.

## Hardware: use A100 40 GB or 80 GB (not T4 or L4)

| Colab GPU | Memory | Works? |
|---|---|---|
| T4 (free tier) | 16 GB | **No.** The Int4 checkpoint alone is far larger than this. The bootstrap stops with a clear message instead of running out of memory. |
| L4 (Colab Pro) | 24 GB (about 22.5 GiB usable) | **No.** The `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` files total about 22.8 GiB before the vision encoder, KV cache and CUDA overhead, so a 24 GB L4 cannot hold the full model. The bootstrap refuses it rather than failing later with an OOM. |
| A100 40 GB / 80 GB | 40 / 80 GB | **Yes.** Choose A100 40 GB for a 16k context (default) or A100 80 GB for 32k; both fit the model with room for the vision encoder and KV cache. |
| H100 / H200 / L40S | 80 / 141 / 48 GB | Yes, if your Colab account offers them. |

The bootstrap uses vLLM 0.17 or newer with the official `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` checkpoint, `qwen3` reasoning parser, `qwen3_coder` tool parser, up to four images per prompt, one sequence, and `--trust-remote-code`. Qwen thinks by default; the Freefall `colab:` provider sends `chat_template_kwargs: {"enable_thinking": false}` so command lines start sooner. Start with `decider=local` if you do not have an OpenAI key. The vLLM API key is passed in `VLLM_API_KEY`, not on the process command line.

## Route 1: Google Colab MCP (`freefall colab start`)

Freefall speaks MCP as a client to Google Colab. There are two Colab MCP servers:

| Transport | Server | When to use |
|---|---|---|
| `http` | Hosted endpoint `https://colaboratory.googleapis.com/mcp` | Full runtime management: lists/creates runtimes and sessions, executes code. Needs a Google OAuth access token with the `colaboratory` scope and a Google Cloud quota project. |
| `stdio` | Open-source bridge `googlecolab/colab-mcp` (`uvx --from git+https://github.com/googlecolab/colab-mcp colab-mcp`) | Bridges to a Colab tab in your browser. No OAuth token, but you must be signed in to Colab and the tab must run an A100 40/80 GB runtime. If no tab is connected, Freefall calls `open_colab_browser_connection`, which opens a Colab scratch tab and waits up to 60 s; switch that tab to A100 before the wait ends. Then Freefall adds, runs and deletes a temporary code cell for each step. Tools appear after connection through `notifications/tools/list_changed`. For automatic runtime selection, use the hosted MCP endpoint or the notebook route. |

```bash
# Hosted endpoint (auto picks http when FREEFALL_COLAB_ACCESS_TOKEN is set)
export FREEFALL_COLAB_ACCESS_TOKEN="$(gcloud auth print-access-token --scopes=https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/cloud-platform)"
freefall colab start

# Local browser bridge (auto picks stdio when no token is set)
# 1. Install uv (https://docs.astral.sh/uv/) and sign in at https://colab.research.google.com.
# 2. Keep an A100 (40 GB or 80 GB) Colab tab connected, or be ready to switch the
#    scratch tab that Freefall opens to A100 within 60 seconds.
# 3. Then:
freefall colab start --transport stdio

# Explicit choices and reuse
freefall colab start --transport http --runtime-id abc123 --timeout 1800
```

What `start` does:

1. Lists runtimes and reuses a suitable one (40 GB+ GPU), or asks for eligible runtime specs (A100 80 GB/40 GB, H100/H200/L40S; T4, L4, V100 are skipped because they cannot hold the model). A new runtime needs a fresh UUID as `requestId`.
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

Open the notebook in Google Colab. Pick **Runtime > Change runtime type > A100 GPU (40 GB or 80 GB)** and run all cells. The notebook:

- installs `vllm>=0.17.0`;
- writes `/content/qwen35_bootstrap.py` (same file as `scripts/colab/qwen35_bootstrap.py`);
- starts vLLM on `127.0.0.1:8000` with a random API key;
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

## Security and privacy

- The vLLM endpoint uses a random 192-bit API key (`--api-key`), and Freefall sends it as `Authorization: Bearer`. The key is saved only in the private Colab profile (`0600`) and the runtime state file (`/content/freefall-colab-state.json`, `0600`). It is redacted from `repr()`, CLI output, status JSON and errors.
- A Cloudflare quick tunnel makes the endpoint reachable on the public internet; without the key, `/v1/models` answers 401. The URL is still public: stop the tunnel with `freefall colab stop` or close the Colab runtime when you are done. For a stable URL, use a named Cloudflare tunnel, Tailscale Funnel, ngrok or your own reverse proxy and pass `--tunnel-url`.
- Freefall refuses cleartext `http://` base URLs for non-loopback hosts and URLs with embedded credentials (`check_base_url`). Loopback `http://127.0.0.1:8000/v1` works for SSH port forwarding.
- Colab MCP's OAuth access token is read from `FREEFALL_COLAB_ACCESS_TOKEN` at connection time, never stored in the profile or printed. The stdio bridge gets a trimmed environment without Freefall API keys.
- Screen frames go to your Colab runtime. Do not put secrets in frames or prompts you would not send to Google Colab under your own account and quota.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `has 15.0 GB of GPU memory, but Qwen3.5-35B-A3B vision needs at least 30 GB` | Switch the Colab runtime to A100 40 GB/80 GB. The free T4 (16 GB) and L4 (24 GB, about 22.5 GiB usable) cannot hold the 22.8 GiB Int4 checkpoint plus the vision encoder and KV cache. |
| `no eligible Colab GPU with at least 40 GB VRAM` | Your account is not eligible for A100/H100/L40S right now (quota or capacity), or only T4/L4 specs are offered. Try again later, pick an A100 runtime in Colab manually, or use a smaller model. |
| `this Colab MCP server exposes no code execution tool` | The browser bridge opened before the Colab tab connected. Sign in to Colab in the browser tab it opened (or open your own A100 notebook), keep it open, then run `freefall colab start --transport stdio` again. |
| `Could not download cloudflared` | Download it manually into `/content/cloudflared`, or use `--tunnel-url` with your own HTTPS tunnel. |
| `cloudflared did not print a trycloudflare.com URL` | Check `/content/freefall-cloudflared.log`; retry or pass `--tunnel-url`. |
| `Qwen did not become ready within 1500 s` | The first run downloads about 24 GB of checkpoint files. Check `/content/freefall-qwen35-run.log` in Colab, then `freefall colab status` shortly after. |
| `endpoint ... rejected the API key (HTTP 401)` | Re-run `freefall colab connect` with the current key from a fresh `--status` line, or restart the tunnel. |
| `serves ..., not 'qwen3.5-35b-a3b'` | Pass `--model` with the id that `freefall colab status` lists. |
| `freefall colab start` waits on the browser bridge | The bridge opens a Colab scratch tab and waits up to 60 s for the browser connection. Sign in to Colab first, keep the tab open, and switch that tab to an A100 runtime (`Runtime > Change runtime type`). If it times out, retry; a new bridge opens a fresh tab with a fresh token. `uv` must be installed. |
| `has 0.0 GB of GPU memory` or T4/L4 error inside the browser tab | The scratch tab opened by the bridge uses a small default runtime. Switch it to A100 40 GB/80 GB, or use the hosted MCP endpoint (`FREEFALL_COLAB_ACCESS_TOKEN`) which creates an A100 runtime for you. |
| `add_code_cell did not return a cell id` | Update the browser bridge (`uvx --refresh --from git+https://github.com/googlecolab/colab-mcp colab-mcp`); older bridge builds use different tool names. |
| First planner turn is slow | Model cold start and the first image prefill take seconds; later turns are faster. `freefall bench` logs each clock under `runs/`. |

## Files

- `src/freefall/colab/profile.py`: private profile storage and redaction.
- `src/freefall/colab/mcp_client.py`: MCP client for hosted HTTP and stdio bridge; READY parser.
- `src/freefall/colab/provision.py`: endpoint probing, runtime/session selection, launch + poll provisioning.
- `src/freefall/colab/qwen35_bootstrap.py`, `scripts/colab/qwen35_bootstrap.py`: Colab-side server launcher.
- `src/freefall/colab/notebook.py`, `scripts/colab/Freefall_Qwen35_Colab.ipynb`: self-contained notebook.
- `src/freefall/providers/colab.py` (separate provider work): the `colab:` provider that reads the saved profile.
