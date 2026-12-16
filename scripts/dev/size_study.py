"""How small can screenshots get before a Qwen planner misses its clicks?

The benchmark itself is freefall.clickbench (also `freefall colab bench` and
`freefall strata bench`). This script points it at any OpenAI-compatible
Qwen server:

    python scripts/dev/size_study.py --url http://127.0.0.1:18080/v1 \\
        --key-file /tmp/key.txt --edges 1280,1024,896
"""

from __future__ import annotations

import argparse
from pathlib import Path

from freefall import clickbench
from freefall.providers.colab import ColabProvider


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--key-file", type=Path)
    ap.add_argument("--model", default="qwen3.5-35b-a3b")
    ap.add_argument("--save", type=Path, help="write each downscaled screenshot here")
    clickbench.add_arguments(ap)
    args = ap.parse_args()
    key = args.key_file.read_text().strip() if args.key_file else ""
    clickbench.run(
        lambda: ColabProvider(args.model, key, args.url),
        clickbench.edges_of(args),
        clickbench.only_of(args),
        verbose=args.verbose,
        save=args.save,
        elements=args.elements,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
