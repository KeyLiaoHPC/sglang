#!/usr/bin/env python3
"""Capture or compare greedy token sequences from a running serve.

Capture on one recipe, capture on another, then diff. A flush precedes every
prompt so radix reuse cannot make the comparison depend on request order.

    python scripts/q38flash/72-greedy-token-compare.py --port 31249 \
        --out /tmp/turbomind.json
    python scripts/q38flash/72-greedy-token-compare.py \
        --compare /tmp/turbomind.json /tmp/triton.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "Explain in one sentence why the sky is blue.",
    "List three prime numbers greater than 100.",
    "def fibonacci(n):",
    "Translate to French: the weather is nice today.",
    "1 + 1 = 2. 2 + 2 = 4. 4 + 4 =",
    "The three laws of robotics are",
    "A haiku about winter mountains:",
]


def post(base: str, path: str, body: dict | None, timeout: int = 600):
    data = b"" if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"{base}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"text": raw.decode(errors="replace")}


def get(base: str, path: str, timeout: int = 30):
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as response:
        return json.loads(response.read())


def flush(base: str, timeout: int = 120) -> None:
    """Retry until flush reports success.

    Overlap can leave running-req=1 on a non-zero rank after HTTP 200; a flush
    in that window returns success=false on that rank and the next decode hangs.
    """
    last = {}
    for _ in range(40):
        last = post(base, "/flush_cache", None, timeout=timeout)
        text = str(last).lower()
        ok = last.get("success")
        if ok is False or "pending" in text or "not flushed" in text:
            time.sleep(0.5)
            continue
        time.sleep(0.2)
        return
    raise RuntimeError(f"flush_cache did not clear pending requests: {last}")


def capture(base: str, model: str, max_tokens: int) -> dict:
    # Completions logprobs=1 on MTP EAGLE emits token_id out of vocab
    # ("NaN happened"). Use /generate output_ids instead.
    info = get(base, "/get_server_info")
    rows = []
    for prompt in PROMPTS:
        flush(base)
        data = post(
            base,
            "/generate",
            {
                "text": prompt,
                "sampling_params": {
                    "max_new_tokens": max_tokens,
                    "temperature": 0,
                    "top_k": -1,
                    "top_p": 1.0,
                },
            },
        )
        meta = data.get("meta_info") or {}
        text = data.get("text") or ""
        if isinstance(text, list):
            text = text[0] if text else ""
        output_ids = meta.get("output_ids") or data.get("output_ids") or []
        rows.append(
            {
                "prompt": prompt,
                "text": text,
                "tokens": output_ids,
                "output_ids": output_ids,
                "token_logprobs": None,
                "spec_accept_length": meta.get("spec_accept_length"),
                "spec_accept_rate": meta.get("spec_accept_rate"),
                "completion_tokens": meta.get("completion_tokens"),
            }
        )
        print(
            json.dumps(
                {
                    "prompt": prompt[:40],
                    "text": text[:70],
                    "n_ids": len(output_ids),
                    "spec_accept_length": meta.get("spec_accept_length"),
                }
            ),
            flush=True,
        )
        time.sleep(0.5)
    return {
        "max_total_num_tokens": info.get("max_total_num_tokens"),
        "cuda_graph_bs": info.get("cuda_graph_bs"),
        "max_tokens": max_tokens,
        "rows": rows,
    }


def row_tokens(row: dict):
    ids = row.get("output_ids") or row.get("tokens")
    if ids:
        return ids
    return None


def prefix_token_agree(gold_tokens, text: str):
    """Count gold string tokens that match a prefix of text."""
    pos = 0
    agree = 0
    diverge = None
    for i, tok in enumerate(gold_tokens):
        piece = str(tok)
        if text[pos : pos + len(piece)] == piece:
            pos += len(piece)
            agree += 1
        else:
            diverge = i
            break
    return agree, len(gold_tokens), diverge


def compare_pair(a: dict, b: dict):
    ta, tb = row_tokens(a), row_tokens(b)
    if ta and tb and type(ta[0]) is type(tb[0]):
        n = min(len(ta), len(tb))
        agree = 0
        diverge = None
        for i in range(n):
            if ta[i] == tb[i]:
                agree += 1
            else:
                diverge = i
                break
        else:
            if len(ta) != len(tb):
                diverge = n
        return agree, n, diverge
    sa, sb = a.get("text") or "", b.get("text") or ""
    if ta and isinstance(ta[0], str):
        return prefix_token_agree(ta, sb)
    if tb and isinstance(tb[0], str):
        return prefix_token_agree(tb, sa)
    n = min(len(sa), len(sb))
    agree = 0
    diverge = None
    for i in range(n):
        if sa[i] == sb[i]:
            agree += 1
        else:
            diverge = i
            break
    return agree, max(n, 1), diverge


def compare(left_path: str, right_path: str) -> int:
    left = json.loads(Path(left_path).read_text())
    right = json.loads(Path(right_path).read_text())
    total = matched = 0
    first_divergences = []
    for a, b in zip(left["rows"], right["rows"]):
        agree, n, diverge_at = compare_pair(a, b)
        total += n
        matched += agree
        first_divergences.append(
            {
                "prompt": a["prompt"][:40],
                "compared": n,
                "agree": agree,
                "first_divergence": diverge_at,
            }
        )
        print(json.dumps(first_divergences[-1]), flush=True)
    rate = matched / total if total else 0.0
    print(
        json.dumps(
            {
                "top1_agreement": round(rate, 6),
                "compared_tokens": total,
                "identical_prompts": sum(
                    1 for row in first_divergences if row["first_divergence"] is None
                ),
                "n_prompts": len(first_divergences),
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=31249)
    parser.add_argument("--model", default="default")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--out", default="")
    parser.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--min-agreement", type=float, default=0.0)
    args = parser.parse_args()

    if args.compare:
        code = compare(*args.compare)
        if args.min_agreement:
            left = json.loads(Path(args.compare[0]).read_text())
            right = json.loads(Path(args.compare[1]).read_text())
            total = matched = 0
            for a, b in zip(left["rows"], right["rows"]):
                agree, n, _ = compare_pair(a, b)
                total += n
                matched += agree
            rate = matched / total if total else 0.0
            if rate < args.min_agreement:
                print(f"FAIL agreement {rate} < {args.min_agreement}")
                return 2
        return code

    report = capture(f"http://{args.host}:{args.port}", args.model, args.max_tokens)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
