#!/usr/bin/env python3
"""Formal decode torch-profiler at a chosen concurrency.

Default is production-shaped: flush, long-prefix prefill, then profile
cached decode on the same prompt (no extra_key, so radix hits). Short
ctx=1 capture is still available with --prefix-len 0.

  PORT=31250 python3 scripts/q38flash/81-decode-profile-conc.py \
      --output-dir /tmp/m46-c1-32k --prefix-len 32768 --conc 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

UNIT = "The capital of France is Paris. "


def post_json(url: str, body: dict | None, timeout: float = 1800.0):
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    if not raw:
        return {}
    text = raw.decode("utf-8", errors="replace").strip()
    if not text or text[0] not in "{[":
        return {"_raw": text[:200]}
    return json.loads(text)


def prompt_for(n_tokens: int, tag: str) -> str:
    n_tokens = max(1, n_tokens)
    return (UNIT * ((n_tokens // 6) + 8)) + f" MARKER {tag}."


def generate(
    base: str,
    prompt: str,
    max_new: int,
    extra_key: str | None = None,
    timeout: float = 1800.0,
) -> dict:
    body = {
        "text": prompt,
        "sampling_params": {
            "max_new_tokens": max_new,
            "temperature": 0,
            "ignore_eos": True,
        },
    }
    if extra_key:
        body["extra_key"] = extra_key
    return post_json(base + "/generate", body, timeout=timeout)


def burst(
    base: str,
    prompts: list[str],
    max_new: int,
    extra_keys: list[str | None],
) -> list[dict]:
    with ThreadPoolExecutor(max_workers=max(1, len(prompts))) as ex:
        futs = [
            ex.submit(generate, base, prompts[i], max_new, extra_keys[i])
            for i in range(len(prompts))
        ]
        return [fut.result() for fut in futs]


def flush(base: str) -> None:
    last = {}
    for _ in range(40):
        last = post_json(base + "/flush_cache", None, timeout=120.0)
        text = str(last).lower()
        if last.get("success") is False or "pending" in text or "not flushed" in text:
            time.sleep(0.5)
            continue
        time.sleep(0.2)
        return
    raise RuntimeError(f"flush_cache did not clear: {last}")


def meta_summary(data: dict) -> dict:
    meta = data.get("meta_info") or {}
    return {
        "prompt_tokens": meta.get("prompt_tokens") or 0,
        "completion_tokens": meta.get("completion_tokens") or 0,
        "cached_tokens": meta.get("cached_tokens") or 0,
        "spec_accept_length": meta.get("spec_accept_length"),
        "spec_accept_rate": meta.get("spec_accept_rate"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:31250")
    parser.add_argument("--conc", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument(
        "--prefix-len",
        type=int,
        default=32768,
        help="Target prompt tokens to prefill before cached decode. 0 = short ctx=1.",
    )
    parser.add_argument(
        "--decode-input-len",
        type=int,
        default=None,
        help="Deprecated alias of --prefix-len; kept so old callers still work.",
    )
    parser.add_argument("--decode-output-len", type=int, default=64)
    parser.add_argument("--profile-prefix", default="decode")
    parser.add_argument("--no-flush", action="store_true")
    args = parser.parse_args()

    if args.decode_input_len is not None and args.decode_input_len != 1:
        args.prefix_len = args.decode_input_len

    base = args.url.rstrip("/")
    if base.rstrip("/").endswith(":31245") and os.environ.get("ALLOW_PROD", "0") != "1":
        print(
            "refusing port 31245 (production). Set ALLOW_PROD=1 to override.",
            file=sys.stderr,
        )
        return 2
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    short = args.prefix_len <= 0
    prompts = []
    extra_keys: list[str | None] = []
    for i in range(args.conc):
        tag = f"m46-c{args.conc}-p{args.prefix_len}-{i}"
        if short:
            prompts.append("profile")
            extra_keys.append(f"{tag}")
        else:
            prompts.append(prompt_for(args.prefix_len, tag))
            extra_keys.append(None if args.conc == 1 else tag)

    if not args.no_flush:
        flush(base)

    prefill_meta = []
    if not short:
        t_pre = time.perf_counter()
        pres = burst(base, prompts, 1, extra_keys)
        prefill_s = round(time.perf_counter() - t_pre, 3)
        prefill_meta = [meta_summary(p) for p in pres]
        print(
            json.dumps({"phase": "prefill", "wall_s": prefill_s, "meta": prefill_meta}),
            flush=True,
        )

    if args.warmup_steps > 0:
        burst(base, prompts, args.warmup_steps, extra_keys)

    payload = {
        "output_dir": str(out),
        "num_steps": str(args.num_steps),
        "activities": ["CPU", "GPU"],
        "profile_by_stage": False,
        "merge_profiles": False,
        "profile_prefix": f"{args.profile_prefix}-c{args.conc}-p{args.prefix_len}",
    }
    t0 = time.perf_counter()
    post_json(base + "/start_profile", payload, timeout=30.0)
    time.sleep(1.0)
    caps = burst(base, prompts, args.decode_output_len, extra_keys)
    stop_err = None
    try:
        post_json(base + "/stop_profile", None, timeout=300.0)
    except Exception as exc:
        stop_err = str(exc)
        print("stop_profile:", exc, file=sys.stderr)
    rec = {
        "conc": args.conc,
        "prefix_len": args.prefix_len,
        "output_dir": str(out),
        "wall_s": round(time.perf_counter() - t0, 3),
        "prefill": prefill_meta,
        "capture": [meta_summary(c) for c in caps],
        "stop_profile_error": stop_err,
    }
    print(json.dumps(rec, ensure_ascii=False))
    (out / "81-summary.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
