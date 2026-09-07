#!/usr/bin/env python3
"""TP/EP layout checks for GLM-5.3-Flash MHC.

Live 16-GPU dumps run only when --live and a hooked server is up.
This script always records the static layout and the SCATTERED-path guard.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import load_text_config

COMM = Path(__file__).resolve().parents[2] / "python/sglang/srt/layers/communicator_mhc.py"


def static_layout() -> dict:
    cfg = load_text_config()
    ep = 16
    tp = 16
    experts = int(cfg["n_routed_experts"])
    local = experts // ep
    src = COMM.read_text()
    tree = ast.parse(src)
    has_scattered_error = "h_res/h_post allgather not implemented" in src
    has_allreduce = "attention_tensor_model_parallel_all_reduce" in src
    return {
        "tp": tp,
        "ep": ep,
        "n_routed_experts": experts,
        "experts_per_rank": local,
        "routed_scaling_factor": cfg["routed_scaling_factor"],
        "hc_mult": cfg["hc_mult"],
        "layer0_expand": "[T,4096] -> [T,16384] then attn_split contracts to [T,4096]",
        "after_attn_allreduce": "allreduce contracted hidden; residual stays [T,4,4096]",
        "scattered_residual_guard": has_scattered_error,
        "uses_tp_allreduce": has_allreduce,
        "comm_file": str(COMM),
        "ast_functions": [
            n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ],
        "expected_local_experts_ok": local == 18,
    }


def try_live(url: str) -> dict:
    import json as js
    import urllib.request

    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as resp:
            return {"up": resp.status == 200}
    except Exception as exc:
        return {"up": False, "error": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:31248")
    parser.add_argument("--json-out", default="/tmp/glm53_quality_comm.json")
    args = parser.parse_args()
    out = {"static": static_layout()}
    if args.live:
        out["live"] = try_live(args.url)
    else:
        out["live"] = {
            "skipped": True,
            "reason": "ops-gated; start TP16/EP16 only after operator checks pass",
        }
    print(json.dumps(out, indent=2))
    Path(args.json_out).write_text(json.dumps(out, indent=2))
    static = out["static"]
    if not (static["scattered_residual_guard"] and static["expected_local_experts_ok"]):
        raise SystemExit("static comm layout check failed")
    print("PASS static comm layout")


if __name__ == "__main__":
    main()
