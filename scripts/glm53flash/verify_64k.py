#!/usr/bin/env python3
"""Needle-in-a-haystack + memory estimate for 65536-context F16 KV."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request


def predicted_bytes_per_seq() -> dict:
    mla_layers = 11
    kda_layers = 34
    latent = 512
    indexer_after_kpool = 16384
    index_dim = 128
    heads = 64
    head_dim = 128
    tp = 16
    seq = 65536
    mla = mla_layers * latent * 2 * seq
    indexer = mla_layers * indexer_after_kpool * index_dim * 2
    kda = kda_layers * heads * head_dim * head_dim * 4 / tp
    return {
        "mla_bytes": mla,
        "indexer_bytes": indexer,
        "kda_state_bytes_per_rank": kda,
        "total_gb": (mla + indexer + kda) / 1024**3,
    }


def haystack(needle: str, hay: str, n_tokens_approx: int) -> str:
    pad = (hay + " ") * max(1, n_tokens_approx // max(len(hay.split()), 1))
    mid = len(pad) // 2
    return pad[:mid] + f" The secret code is {needle}. " + pad[mid:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:31248/v1/chat/completions")
    parser.add_argument("--needle", default="ALPHA-65536")
    parser.add_argument("--approx-tokens", type=int, default=8192)
    parser.add_argument("--skip-http", action="store_true")
    args = parser.parse_args()
    pred = predicted_bytes_per_seq()
    print("predicted_64k", json.dumps(pred, indent=2))
    if pred["total_gb"] > 1.2:
        raise SystemExit(f"predicted KV {pred['total_gb']:.3f} GB exceeds 0.9±0.3 GB")
    print("max_position_embeddings=1048576 so --context-length 65536 needs no override of the model max")
    if args.skip_http:
        print("SKIP http needle")
        return
    prompt = haystack(args.needle, "lorem ipsum dolor sit amet", args.approx_tokens)
    body = json.dumps(
        {
            "model": "default",
            "messages": [
                {
                    "role": "user",
                    "content": prompt + "\nWhat is the secret code?",
                }
            ],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "clear_thinking": True,
            },
        }
    ).encode()
    req = urllib.request.Request(
        args.url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode())
    text = data["choices"][0]["message"].get("content") or ""
    print("reply", text[:400])
    if args.needle not in text:
        raise SystemExit("needle not found in reply")
    print("PASS needle")


if __name__ == "__main__":
    main()
