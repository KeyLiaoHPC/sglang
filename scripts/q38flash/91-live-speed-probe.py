#!/usr/bin/env python3
"""Production-shaped speed probe: long-context prefill then cached decode.

Matches the v2rc4 31245 live-log bar (conc=1, 8k/32k/64k-class context),
not the 58 short burst (ISL256/OSL128). Default port 31250. Refuses 31245
unless ALLOW_PROD=1.

  PORT=31250 python3 scripts/q38flash/91-live-speed-probe.py
  PORT=31250 CTX_LENS='8192 32768' OSL=64 python3 scripts/q38flash/91-live-speed-probe.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.request

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "31250"))
BASE = f"http://{HOST}:{PORT}"
OUT = os.environ.get("OUT", "/tmp/q38flash-live-speed.json")
OSL = int(os.environ.get("OSL", "64"))
CTX_LENS = [int(x) for x in os.environ.get("CTX_LENS", "8192 32768 65536").split()]
ALLOW_PROD = os.environ.get("ALLOW_PROD", "0") == "1"
UNIT = "The capital of France is Paris. "


def post(path: str, body: dict | None, timeout: int = 1800):
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    wall = time.perf_counter() - t0
    if not raw:
        return {"_wall_s": wall}
    text = raw.decode("utf-8", errors="replace").strip()
    if not text or text[0] not in "{[":
        return {"_wall_s": wall, "_raw": text[:200]}
    data = json.loads(text)
    data["_wall_s"] = wall
    return data


def flush() -> None:
    last = {}
    for _ in range(40):
        last = post("/flush_cache", None, timeout=120)
        text = str(last).lower()
        if last.get("success") is False or "pending" in text or "not flushed" in text:
            time.sleep(0.5)
            continue
        time.sleep(0.2)
        return
    raise RuntimeError(f"flush_cache did not clear: {last}")


def prompt_for(n_tokens: int, tag: str) -> str:
    return (UNIT * ((n_tokens // 6) + 8)) + f" MARKER {tag}."


def generate(text: str, max_new: int) -> dict:
    return post(
        "/generate",
        {
            "text": text,
            "sampling_params": {
                "max_new_tokens": max_new,
                "temperature": 0,
                "ignore_eos": True,
            },
        },
        timeout=1800,
    )


def summarize_meta(data: dict) -> dict:
    meta = data.get("meta_info") or {}
    return {
        "wall_s": round(data.get("_wall_s") or 0.0, 3),
        "prompt_tokens": meta.get("prompt_tokens") or 0,
        "completion_tokens": meta.get("completion_tokens") or 0,
        "cached_tokens": meta.get("cached_tokens") or 0,
        "spec_accept_length": meta.get("spec_accept_length"),
        "spec_accept_rate": meta.get("spec_accept_rate"),
    }


def tps(tokens: int, wall: float) -> float:
    return round(tokens / wall, 2) if wall else 0.0


def main() -> int:
    if PORT == 31245 and not ALLOW_PROD:
        print("refusing port 31245 (production). Set ALLOW_PROD=1 to override.", file=sys.stderr)
        return 2

    points = []
    for isl in CTX_LENS:
        tag = f"live-{isl}"
        text = prompt_for(isl, tag)
        flush()
        pre = summarize_meta(generate(text, 1))
        pre["input_tok_s"] = tps(pre["prompt_tokens"], pre["wall_s"])
        # Second call: same text, no extra_key, should hit radix for decode-dominated wall.
        dec = summarize_meta(generate(text, OSL))
        dec["output_tok_s"] = tps(dec["completion_tokens"], dec["wall_s"])
        rec = {
            "isl_target": isl,
            "osl_target": OSL,
            "prefill": pre,
            "decode_cached": dec,
        }
        points.append(rec)
        print(
            f"isl~{isl}: prefill prompt={pre['prompt_tokens']} cached={pre['cached_tokens']} "
            f"wall={pre['wall_s']}s in={pre['input_tok_s']} t/s | "
            f"decode cached={dec['cached_tokens']} comp={dec['completion_tokens']} "
            f"wall={dec['wall_s']}s out={dec['output_tok_s']} t/s "
            f"accept_len={dec.get('spec_accept_length')}",
            flush=True,
        )

    out = {
        "port": PORT,
        "ctx_lens": CTX_LENS,
        "osl": OSL,
        "points": points,
        "decode_output_tok_s_median": round(
            statistics.median([p["decode_cached"]["output_tok_s"] for p in points]),
            2,
        )
        if points
        else None,
        "note": (
            "prefill = flush + generate(max_new=1); "
            "decode = same prompt max_new=OSL (radix hit). "
            "Optimize against these, not 58 ISL256/OSL128."
        ),
    }
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
