#!/usr/bin/env python3
"""Map checkpoint tensor names to Glm5Next packed_modules_mapping. No forward."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

KNOWN_PREFIXES = (
    "model.embed_tokens",
    "model.norm",
    "lm_head",
    "model.layers.",
    "visual.",
    "model.language_model.",
)


def main():
    path = Path("/mnt/nvme/13-AIModel/GLM-5.3-Flash/model.safetensors.index.json")
    idx = json.loads(path.read_text())
    names = list(idx["weight_map"].keys())
    shards = sorted(set(idx["weight_map"].values()))
    present = [s for s in shards if (path.parent / s).exists()]
    print("tensors", len(names), "shards", len(shards), "present", len(present))
    packed = Glm5NextForConditionalGeneration.packed_modules_mapping
    print("packed_modules_mapping", packed)
    kinds = Counter()
    unmapped = []
    for name in names:
        leaf = name.split(".")[-1]
        if leaf == "weight_scale_inv":
            kinds["fp8_scale"] += 1
        elif any(p in name for p in ("hc_attn", "hc_ffn")):
            kinds["mhc"] += 1
        elif "indexer" in name or "index_kpool" in name:
            kinds["indexer"] += 1
        elif any(x in name for x in ("q_conv1d", "k_conv1d", "v_conv1d", "qkv_conv1d", "A_log", "dt_bias")):
            kinds["kda"] += 1
        elif "experts" in name:
            kinds["moe_expert"] += 1
        elif "shared_experts" in name or "shared_expert" in name:
            kinds["shared_expert"] += 1
        elif any(x in name for x in ("q_a_proj", "q_b_proj", "kv_a_proj", "o_proj", "q_lora")):
            kinds["mla"] += 1
        else:
            kinds["other"] += 1
        if not name.startswith(KNOWN_PREFIXES) and not name.startswith("model."):
            unmapped.append(name)
    print("kinds", dict(kinds))
    print("unmapped_outside_model", len(unmapped))
    for n in unmapped[:20]:
        print(" ", n)
    missing = [s for s in shards if not (path.parent / s).exists()]
    print("missing_shards", missing)


if __name__ == "__main__":
    main()
