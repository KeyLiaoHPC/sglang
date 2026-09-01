#!/usr/bin/env python3
"""Quality + leftover on a chosen GPU island. Completions and chat conc 1/2/4 bang counts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "31250"))
if PORT == 31245 and os.environ.get("ALLOW_PROD", "0") != "1":
    raise SystemExit("refusing port 31245 (production). Set ALLOW_PROD=1 to override.")
BASE = f"http://{HOST}:{PORT}"
OUT = os.environ.get("OUT", "/tmp/q38flash-v1-quality.json")
NVIDIA_SMI_GPUS = os.environ.get("NVIDIA_SMI_GPUS", "8,9,10,11,12,13,14,15")
BANG_MAX = int(os.environ.get("BANG_MAX", "0"))


def leftover_gb() -> float:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            NVIDIA_SMI_GPUS,
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    frees = [float(x) for x in out.split() if x.strip()]
    return min(frees) / 1024.0


def get(path: str, timeout: int = 60):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as resp:
        return json.load(resp)


def post(path: str, body: dict, timeout: int = 180):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def bang_run(text: str) -> int:
    best = cur = 0
    for ch in text or "":
        if ch == "!":
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def completion_one(idx: int = 0):
    data = post(
        "/v1/completions",
        {
            "model": "default",
            "prompt": "The capital of France is",
            "max_tokens": 16,
            "temperature": 0,
        },
    )
    text = data["choices"][0].get("text") or ""
    return {"text": text, "bang_run": bang_run(text), "paris": "Paris" in text}


def chat_one(idx: int = 0):
    data = post(
        "/v1/chat/completions",
        {
            "model": "default",
            "messages": [
                {
                    "role": "user",
                    "content": f"id={idx}. Reply with the single word: Paris",
                }
            ],
            "max_tokens": 24,
            "temperature": 0,
            "top_k": -1,
            "top_p": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    msg = data["choices"][0].get("message") or {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    return {"text": text[:80], "bang_run": bang_run(text), "paris": "Paris" in text}


def burst(fn, n: int):
    rows = []
    errors = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(fn, i) for i in range(n)]
        for fut in as_completed(futs):
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
    return {
        "n": n,
        "ok": len(rows),
        "errors": errors[:2],
        "bang_run": max((r["bang_run"] for r in rows), default=0),
        "paris": sum(1 for r in rows if r.get("paris")),
        "heads": [r.get("text", "")[:40] for r in rows[:4]],
        "bang_each": [r.get("bang_run") for r in rows],
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    models = get("/v1/models")
    data0 = models["data"][0]
    info = {}
    try:
        info = get("/server_info", timeout=60)
    except Exception as exc:
        info = {"error": str(exc)}
    states = (info.get("internal_states") or [{}])[0] if isinstance(info, dict) else {}
    mem = states.get("memory_usage") or {}
    rec = {
        "model": data0.get("id"),
        "max_model_len": data0.get("max_model_len"),
        "leftover_gb": round(leftover_gb(), 2),
        "nvidia_smi_gpus": NVIDIA_SMI_GPUS,
        "memory_usage": mem,
        "max_total_num_tokens": mem.get("token_capacity") or info.get("max_total_num_tokens"),
        "cuda_graph_bs": info.get("cuda_graph_bs"),
    }
    seq = completion_one()
    rec["greedy_completion"] = seq
    rec["completions"] = {n: burst(completion_one, n) for n in (1, 2, 4)}
    try:
        req = urllib.request.Request(
            BASE + "/flush_cache",
            data=b"",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=120).read()
    except Exception:
        pass
    rec["chat"] = {n: burst(chat_one, n) for n in (1, 2, 4)}
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, ensure_ascii=False)
    print("wrote", OUT)
    bangs = []
    for kind in ("completions", "chat"):
        for n, row in rec[kind].items():
            if row["bang_run"] > BANG_MAX:
                bangs.append(f"{kind} conc={n} bang_run={row['bang_run']}")
            if row.get("paris", 0) < row.get("n", 0):
                bangs.append(
                    f"{kind} conc={n} paris={row.get('paris')}/{row.get('n')}"
                )
    if not seq.get("paris") or seq.get("bang_run", 0) > BANG_MAX:
        print("FAIL sequential greedy", seq)
        return 2
    if rec["leftover_gb"] < 3.0:
        print("FAIL leftover", rec["leftover_gb"])
        return 2
    if bangs:
        print("BANG", " | ".join(bangs))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
