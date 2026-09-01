#!/usr/bin/env python3
"""Park MTP accept_length / accept_rate / histogram on a sibling port.

Uses /generate (not completions logprobs). Sampling is temperature=0 / top_k=-1 / top_p=1.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "31250"))
if PORT == 31245 and os.environ.get("ALLOW_PROD", "0") != "1":
    raise SystemExit("refusing port 31245 (production). Set ALLOW_PROD=1 to override.")
BASE = f"http://{HOST}:{PORT}"
OUT = os.environ.get("OUT", "/tmp/q38flash-mtp-accept.json")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "48"))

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


def generate(text: str, max_new: int) -> dict:
    return post(
        "/generate",
        {
            "text": text,
            "sampling_params": {
                "max_new_tokens": max_new,
                "temperature": 0,
                "top_k": -1,
                "top_p": 1.0,
            },
        },
    )


def extract_metrics(data: dict) -> dict:
    meta = data.get("meta_info") or {}
    text = data.get("text") or ""
    if isinstance(text, list):
        text = text[0] if text else ""
    hist = meta.get("spec_accept_histogram") or meta.get(
        "spec_correct_drafts_histogram"
    )
    return {
        "text": text,
        "spec_accept_length": meta.get("spec_accept_length"),
        "spec_accept_rate": meta.get("spec_accept_rate"),
        "spec_accept_histogram": hist,
        "spec_verify_ct": meta.get("spec_verify_ct"),
        "spec_num_correct_drafts": meta.get("spec_num_correct_drafts"),
        "spec_num_proposed_drafts": meta.get("spec_num_proposed_drafts"),
        "completion_tokens": meta.get("completion_tokens"),
    }


def position_break(hist) -> dict:
    """Histogram of num_correct_drafts per verify step.

    For draft-tokens=4, bins are typically [0,1,2,3] correct drafts (bonus separate).
    Token-1 / token-2 / token-3 holes: steps that stop before that draft.
    """
    if not hist:
        return {}
    if isinstance(hist, dict):
        counts = {int(k): int(v) for k, v in hist.items()}
    else:
        counts = {i: int(v) for i, v in enumerate(hist)}
    total = sum(counts.values()) or 1
    # P(correct drafts >= k) ≈ share of steps that accepted the k-th draft.
    ge = {}
    for k in range(1, 4):
        ge[k] = sum(v for n, v in counts.items() if n >= k) / total
    return {
        "raw": counts,
        "p_draft1_correct": round(ge.get(1, 0.0), 4),
        "p_draft2_correct": round(ge.get(2, 0.0), 4),
        "p_draft3_correct": round(ge.get(3, 0.0), 4),
        "hole": (
            "draft3"
            if ge.get(2, 0) - ge.get(3, 0) > ge.get(1, 0) - ge.get(2, 0)
            else "draft1_or_2"
        ),
    }


def burst_conc(n: int) -> dict:
    rows = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(generate, f"id={i}. The capital of France is", 16)
            for i in range(n)
        ]
        for fut in as_completed(futs):
            rows.append(extract_metrics(fut.result()))
    taus = [r["spec_accept_length"] for r in rows if r.get("spec_accept_length")]
    alphas = [r["spec_accept_rate"] for r in rows if r.get("spec_accept_rate") is not None]
    return {
        "n": n,
        "wall_s": round(time.perf_counter() - t0, 3),
        "texts": [r["text"][:40] for r in rows],
        "spec_accept_length_mean": round(statistics.mean(taus), 4) if taus else None,
        "spec_accept_rate_mean": round(statistics.mean(alphas), 4) if alphas else None,
        "paris": sum("Paris" in (r["text"] or "") for r in rows),
    }


def main() -> int:
    greedy = []
    for prompt in PROMPTS:
        flush()
        rec = extract_metrics(generate(prompt, MAX_TOKENS))
        rec["prompt"] = prompt
        greedy.append(rec)
        print(
            json.dumps(
                {
                    "prompt": prompt[:40],
                    "text": (rec["text"] or "")[:70],
                    "tau": rec["spec_accept_length"],
                    "alpha": rec["spec_accept_rate"],
                    "hist": rec["spec_accept_histogram"],
                    "verify_ct": rec["spec_verify_ct"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        time.sleep(0.3)

    taus = [r["spec_accept_length"] for r in greedy if r.get("spec_accept_length")]
    alphas = [r["spec_accept_rate"] for r in greedy if r.get("spec_accept_rate") is not None]
    hists = [r["spec_accept_histogram"] for r in greedy if r.get("spec_accept_histogram")]
    merged = {}
    for hist in hists:
        if isinstance(hist, dict):
            items = hist.items()
        else:
            items = enumerate(hist)
        for k, v in items:
            merged[int(k)] = merged.get(int(k), 0) + int(v)

    rec = {
        "port": PORT,
        "max_tokens": MAX_TOKENS,
        "greedy": greedy,
        "spec_accept_length_mean": round(statistics.mean(taus), 4) if taus else None,
        "spec_accept_length_range": [round(min(taus), 4), round(max(taus), 4)] if taus else None,
        "spec_accept_rate_mean": round(statistics.mean(alphas), 4) if alphas else None,
        "histogram_sum": merged,
        "position_break": position_break(merged),
        "conc": {n: burst_conc(n) for n in (1, 2, 4)},
    }
    print(json.dumps({k: rec[k] for k in rec if k != "greedy"}, indent=2, default=str))
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, ensure_ascii=False)
    print("wrote", OUT)
    if rec["spec_accept_length_mean"] is None:
        print("FAIL no spec_accept_length")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
