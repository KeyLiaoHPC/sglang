#!/usr/bin/env python3
"""MTP bit-exact quality gate (local analogue of upstream 6e8a4abb5).

Two greedy generates of the same prompt must emit identical tokens. The
second call should be a radix hit. Default port 31250; refuses 31245.

  PORT=31250 python3 scripts/q38flash/83-mtp-bitexact.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "31250"))
BASE = f"http://{HOST}:{PORT}"
OUT = os.environ.get("OUT", "/tmp/q38flash-mtp-bitexact.json")
OSL = int(os.environ.get("OSL", "32"))
PROMPT = os.environ.get("PROMPT", "The capital of France is")
ALLOW_PROD = os.environ.get("ALLOW_PROD", "0") == "1"


def post(path: str, body: dict | None, timeout: int = 600):
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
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


def flush() -> None:
    for _ in range(40):
        last = post("/flush_cache", None, timeout=120)
        text = str(last).lower()
        if last.get("success") is False or "pending" in text or "not flushed" in text:
            continue
        return
    raise RuntimeError(f"flush_cache did not clear: {last}")


def generate(text: str) -> dict:
    return post(
        "/generate",
        {
            "text": text,
            "sampling_params": {
                "max_new_tokens": OSL,
                "temperature": 0,
                "ignore_eos": True,
            },
        },
    )


def tokens_of(data: dict) -> list:
    meta = data.get("meta_info") or {}
    ids = meta.get("output_ids")
    if isinstance(ids, list) and ids:
        return ids
    return list(data.get("text") or "")


def main() -> int:
    if PORT == 31245 and not ALLOW_PROD:
        print("refusing port 31245 (production).", file=sys.stderr)
        return 2
    flush()
    a = generate(PROMPT)
    b = generate(PROMPT)
    ta, tb = tokens_of(a), tokens_of(b)
    ma, mb = a.get("meta_info") or {}, b.get("meta_info") or {}
    rec = {
        "port": PORT,
        "prompt": PROMPT,
        "osl": OSL,
        "text_a": a.get("text"),
        "text_b": b.get("text"),
        "tokens_match": ta == tb and bool(ta),
        "cached_b": mb.get("cached_tokens"),
        "prompt_tokens_b": mb.get("prompt_tokens"),
        "spec_accept_length_a": ma.get("spec_accept_length"),
        "spec_accept_length_b": mb.get("spec_accept_length"),
        "paris_a": "Paris" in str(a.get("text") or ""),
    }
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, ensure_ascii=False)
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    return 0 if rec["tokens_match"] and rec["paris_a"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
