#!/usr/bin/env python3
"""Per-layer hidden/residual dump helper for a hooked 16-GPU GLM serve.

Without SGLANG_GLM53_QUALITY_DUMP=1 this only records the bisect plan.
If operator checks already failed, the first failing op is the first bad module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HOOK_ENV = "SGLANG_GLM53_QUALITY_DUMP"
DUMP_DIR = Path("/tmp/glm53_quality_layers")


def plan() -> dict:
    return {
        "env": HOOK_ENV,
        "dump_dir": str(DUMP_DIR),
        "request": {
            "input_ids": "fixed Hello ids from tokenizer",
            "max_new_tokens": 1,
            "temperature": 0,
        },
        "layers": [0, 3],
        "metrics": ["shape", "norm", "finite", "rank_max_diff", "cosine_vs_prev"],
        "stop": "first cosine < 1-1e-3 or NaN; suspect layer0 MHC+KDA or layer3 MoE+MLA",
    }


def collect_existing() -> list[str]:
    if not DUMP_DIR.exists():
        return []
    return sorted(str(p) for p in DUMP_DIR.glob("*.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", default="/tmp/glm53_quality_layer_bisect.json")
    args = parser.parse_args()
    files = collect_existing()
    out = {"plan": plan(), "existing_dumps": files, "ran_live": bool(files)}
    print(json.dumps(out, indent=2))
    Path(args.json_out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
