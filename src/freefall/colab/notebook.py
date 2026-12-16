"""Build the self-contained Colab notebook for Qwen3.5-35B-A3B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NOTEBOOK_NAME = "Freefall_Qwen35_Colab.ipynb"


def bootstrap_source() -> str:
    """Read the packaged copy of the Colab bootstrap script."""
    return Path(__file__).with_name("qwen35_bootstrap.py").read_text(encoding="utf-8")


def _cell(kind: str, source: str) -> dict[str, Any]:
    lines = source.splitlines(keepends=True)
    if lines:
        # nbformat convention: every source line keeps its newline except the last.
        # This also matches what ruff format expects for notebook cells.
        lines[-1] = lines[-1].rstrip("\r\n")
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def build_notebook(bootstrap: str | None = None) -> dict[str, Any]:
    """Return an nbformat 4 notebook dict that runs the bootstrap (vLLM or llama.cpp)."""
    script = bootstrap if bootstrap is not None else bootstrap_source()
    cells = [
        _cell(
            "markdown",
            "# Run Qwen3.5-35B-A3B for Freefall in Google Colab\n"
            "\n"
            "This notebook serves **Qwen3.5-35B-A3B** (multimodal MoE, 35B total / 3B active) and opens a\n"
            "Cloudflare quick tunnel so your Mac can use it from Freefall.\n"
            "\n"
            "**GPU:** any Colab GPU with 15 GB or more works. **Runtime > Change runtime type**:\n"
            "- **A100 40/80 GB** (fastest): served by vLLM with the GPTQ-Int4 checkpoint.\n"
            "- **L4 24 GB** or free **T4 16 GB**: served by llama.cpp with a GGUF quant; the MoE expert weights of\n"
            "  the first layers stay in CPU RAM. Pick **High-RAM** if offered. The first run compiles llama.cpp\n"
            "  for your GPU (5-12 minutes); mount Google Drive in cell 1 to cache it for the next runtime.\n"
            "\n"
            "**Security:** the endpoint is protected by a random API key printed only in the last cell.\n"
            "Keep it private. Stop the runtime when you are done (Runtime > Disconnect and delete runtime)\n"
            "so Colab does not keep billing compute units.\n"
            "\n"
            "**Two ways to connect Freefall:**\n"
            "1. Copy the `base_url` and `api_key` from the last cell and run\n"
            "   `freefall colab connect --url <base_url> --api-key <api_key>` on your Mac.\n"
            "2. Or let Google Colab MCP do everything: `freefall colab start` (hosted endpoint with\n"
            "   `FREEFALL_COLAB_ACCESS_TOKEN`, or the local `googlecolab/colab-mcp` browser bridge).\n",
        ),
        _cell(
            "markdown",
            "## 1. Check the GPU (and optionally mount Drive)\n"
            "Mounting Google Drive lets the llama.cpp build be cached for the next runtime. It is optional.\n",
        ),
        _cell(
            "code",
            "!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
            "MOUNT_DRIVE = False  # set to True to cache the llama.cpp build in Drive\n"
            "if MOUNT_DRIVE:\n"
            "    from google.colab import drive\n"
            "\n"
            '    drive.mount("/content/drive")\n',
        ),
        _cell(
            "markdown",
            "## 2. Write the bootstrap script\nThis cell writes `/content/qwen35_bootstrap.py` (the same script as `scripts/colab/qwen35_bootstrap.py`).\n",
        ),
        _cell("code", "%%writefile /content/qwen35_bootstrap.py\n" + script.rstrip("\n") + "\n"),
        _cell(
            "markdown",
            "## 3. Start Qwen and the tunnel\n"
            "The first run installs vLLM or builds llama.cpp, downloads the model (about 17-24 GB) and can take\n"
            "10-25 minutes. Add `--backend llamacpp` or `--quant Q4_K_M` to choose yourself.\n"
            "Keep this tab open. The last line begins with `FREEFALL_COLAB_READY` and holds the JSON connection info.\n",
        ),
        _cell(
            "code",
            "!python /content/qwen35_bootstrap.py --port 8000\n",
        ),
        _cell(
            "markdown",
            "## 4. Check or stop later\n"
            "- Status (prints the READY line again): `!python /content/qwen35_bootstrap.py --status`\n"
            "- Stop the model server and the tunnel: `!python /content/qwen35_bootstrap.py --stop`\n"
            "- Freefall doctor: `freefall doctor` or `freefall colab status` on your Mac.\n",
        ),
    ]
    # Keys are kept in sorted order so `ruff format --check .` and the writer
    # agree on the notebook JSON without needing a notebook exclusion.
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": NOTEBOOK_NAME, "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def write_notebook(path: str | Path, bootstrap: str | None = None) -> Path:
    """Write the notebook JSON to ``path`` and return the path."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook(bootstrap)
    target.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
