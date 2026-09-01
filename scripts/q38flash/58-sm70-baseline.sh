#!/usr/bin/env bash
# Short-prompt microbench only: ISL 256 / OSL 128, conc 1/2/4.
# Not the production optimization bar. Use 90-serve-log-speed.py on the
# serve log and 91-live-speed-probe.py (8k/32k/64k cached decode) instead.
# Default port 31250. Refuses 31245 unless ALLOW_PROD=1.
set -euo pipefail
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-31250}"
OUT="${OUT:-/tmp/q38flash-sm70-baseline.json}"
if [[ "${PORT}" == "31245" && "${ALLOW_PROD:-0}" != "1" ]]; then
  printf 'refusing port 31245 (production). Set ALLOW_PROD=1 to override.\n' >&2
  exit 2
fi
python3 - <<'PY'
import json, os, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

host = os.environ.get("HOST", "127.0.0.1")
port = int(os.environ.get("PORT", "31249"))
out_path = os.environ.get("OUT", "/tmp/q38flash-sm70-baseline.json")
base = f"http://{host}:{port}"

def post(path, body, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    data["_wall_s"] = time.perf_counter() - t0
    return data

def generate(text, max_new, extra_key=None, timeout=600):
    body = {
        "text": text,
        "sampling_params": {
            "max_new_tokens": max_new,
            "temperature": 0,
            "ignore_eos": True,
        },
    }
    if extra_key:
        body["extra_key"] = extra_key
    return post("/generate", body, timeout=timeout)

def one_prompt(n_tokens, tag):
    unit = "The capital of France is Paris. "
    text = (unit * ((n_tokens // 6) + 8)) + f" MARKER {tag}."
    return text

def summarize(label, rows, isl, osl):
    walls = [r["_wall_s"] for r in rows]
    prompts = []
    comps = []
    cached = []
    for r in rows:
        m = r.get("meta_info") or {}
        prompts.append(m.get("prompt_tokens") or 0)
        comps.append(m.get("completion_tokens") or 0)
        cached.append(m.get("cached_tokens") or 0)
    wall = max(walls) if walls else 0.0
    in_tok = sum(prompts)
    out_tok = sum(comps)
    ttft = statistics.median(walls) if osl <= 1 else min(walls)
    in_tps = in_tok / wall if wall else 0.0
    out_tps = out_tok / wall if wall else 0.0
    rec = {
        "label": label,
        "n": len(rows),
        "isl_target": isl,
        "osl_target": osl,
        "prompt_tokens_mean": round(sum(prompts) / len(prompts), 1) if prompts else 0,
        "completion_tokens_mean": round(sum(comps) / len(comps), 1) if prompts else 0,
        "cached_tokens_mean": round(sum(cached) / len(cached), 1) if cached else 0,
        "wall_s": round(wall, 3),
        "p50_s": round(statistics.median(walls), 3) if walls else None,
        "ttft_proxy_s": round(ttft, 3),
        "input_tok_s": round(in_tps, 2),
        "output_tok_s": round(out_tps, 2),
    }
    print(
        f"{label}: n={rec['n']} prompt={rec['prompt_tokens_mean']} "
        f"comp={rec['completion_tokens_mean']} cached={rec['cached_tokens_mean']} "
        f"wall={rec['wall_s']}s p50={rec['p50_s']}s "
        f"in={rec['input_tok_s']} t/s out={rec['output_tok_s']} t/s"
    )
    return rec

results = {}

req = urllib.request.Request(base + "/server_info")
with urllib.request.urlopen(req, timeout=30) as resp:
    info = json.load(resp)
results["server_info"] = {
    "page_size": info.get("page_size"),
    "dp_size": info.get("dp_size"),
    "enable_dp_attention": info.get("enable_dp_attention"),
    "ep_size": info.get("ep_size"),
    "cuda_graph_bs": info.get("cuda_graph_bs"),
    "disable_radix_cache": info.get("disable_radix_cache"),
}

points = []

def run_conc(n, isl, osl, tag):
    prompt = one_prompt(isl, tag)
    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(generate, prompt, osl, extra_key=f"{tag}-c{n}-i{i}", timeout=600)
            for i in range(n)
        ]
        for fut in as_completed(futs):
            rows.append(fut.result())
    wall = time.perf_counter() - t0
    for r in rows:
        r["_wall_s"] = r.get("_wall_s", wall)
    rec = summarize(f"conc{n}_isl{isl}_osl{osl}", rows, isl, osl)
    rec["burst_wall_s"] = round(wall, 3)
    rec["burst_output_tok_s"] = round(
        sum((r.get("meta_info") or {}).get("completion_tokens") or 0 for r in rows) / wall,
        2,
    ) if wall else 0.0
    rec["burst_input_tok_s"] = round(
        sum((r.get("meta_info") or {}).get("prompt_tokens") or 0 for r in rows) / wall,
        2,
    ) if wall else 0.0
    print(
        f"  burst_wall={rec['burst_wall_s']}s "
        f"burst_in={rec['burst_input_tok_s']} t/s burst_out={rec['burst_output_tok_s']} t/s"
    )
    return rec

generate(one_prompt(64, "warmup"), 8, extra_key="warmup-sm70", timeout=180)

concs = [int(x) for x in os.environ.get("CONCS", "1 2 4").split()]
for n in concs:
    points.append(run_conc(n, 256, 128, f"c{n}"))
if os.environ.get("SKIP_PREFILL", "0") != "1":
    points.append(run_conc(1, 2048, 1, "prefill"))

results["points"] = points
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print("wrote", out_path)
PY
