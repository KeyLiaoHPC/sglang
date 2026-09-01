#!/usr/bin/env python3
"""Summarize Prefill/Decode tok/s from an sglang serve log (TP0 lines).

This is the production bar: scheduler `input throughput` / `gen throughput`,
not the short-prompt 58 burst. Filters timer artifacts.

  python3 scripts/q38flash/90-serve-log-speed.py --log /path/to/serve.log
  python3 scripts/q38flash/90-serve-log-speed.py --log FILE --since '2026-09-01 16:21:00'
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PRE_RE = re.compile(
    r"\[(.*?) TP0.*#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)"
    r".*#running-req: (\d+).*input throughput \(token/s\): ([0-9.]+)"
)
DEC_RE = re.compile(
    r"\[(.*?) TP0.*#running-req: (\d+), #full token: (\d+)"
    r".*accept len: ([0-9.]+), accept rate: ([0-9.]+)"
    r".*gen throughput \(token/s\): ([0-9.]+)"
)


def parse_ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def median_mean(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "median": round(statistics.median(xs), 2),
        "mean": round(statistics.mean(xs), 2),
        "min": round(min(xs), 2),
        "max": round(max(xs), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--since", default="")
    parser.add_argument("--until", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    lines = Path(args.log).read_text(errors="replace").splitlines()
    pre, dec = [], []
    for line in lines:
        if "Prefill batch" in line:
            m = PRE_RE.search(line)
            if m:
                pre.append(
                    {
                        "ts": m.group(1),
                        "nseq": int(m.group(2)),
                        "ntok": int(m.group(3)),
                        "cached": int(m.group(4)),
                        "run": int(m.group(5)),
                        "tps": float(m.group(6)),
                    }
                )
        elif "Decode batch" in line:
            m = DEC_RE.search(line)
            if m:
                dec.append(
                    {
                        "ts": m.group(1),
                        "run": int(m.group(2)),
                        "full": int(m.group(3)),
                        "accept_len": float(m.group(4)),
                        "accept_rate": float(m.group(5)),
                        "tps": float(m.group(6)),
                    }
                )

    def in_win(ts: str) -> bool:
        t = parse_ts(ts)
        if args.since and t < parse_ts(args.since):
            return False
        if args.until and t > parse_ts(args.until):
            return False
        return True

    pre = [p for p in pre if in_win(p["ts"])]
    dec = [d for d in dec if in_win(d["ts"])]

    real_pre = [
        p
        for p in pre
        if p["ntok"] >= 256 and p["cached"] == 0 and 100.0 < p["tps"] < 20000.0
    ]
    real_dec = [d for d in dec if d["tps"] >= 8.0]

    by_conc = defaultdict(list)
    for d in real_dec:
        by_conc[d["run"]].append(d)

    rec = {
        "log": str(Path(args.log).resolve()),
        "span": {
            "first": (pre + dec)[0]["ts"] if (pre or dec) else None,
            "last": (pre + dec)[-1]["ts"] if (pre or dec) else None,
        },
        "prefill_uncached_chunk": {
            **median_mean([p["tps"] for p in real_pre]),
            "note": "uncached new-token>=256 and 100<tps<20k; 2048-chunk is the real prefill",
        },
        "decode": {
            "all": {
                **median_mean([d["tps"] for d in real_dec]),
                "accept_len": median_mean([d["accept_len"] for d in real_dec]),
            },
            "by_conc": {},
        },
        "last_8_decode": real_dec[-8:],
        "last_8_prefill_raw": pre[-8:],
    }
    for conc, rows in sorted(by_conc.items()):
        fulls = [r["full"] for r in rows]
        rec["decode"]["by_conc"][str(conc)] = {
            **median_mean([r["tps"] for r in rows]),
            "accept_len": median_mean([r["accept_len"] for r in rows]),
            "ctx_min": min(fulls) if fulls else None,
            "ctx_max": max(fulls) if fulls else None,
            "ctx_median": int(statistics.median(fulls)) if fulls else None,
        }

    text = json.dumps(rec, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print("wrote", args.out)
    if args.json or args.out:
        if args.json:
            print(text)
    else:
        print(
            f"log {rec['log']}\nspan {rec['span']['first']} -> {rec['span']['last']}"
        )
        p = rec["prefill_uncached_chunk"]
        print(
            f"prefill uncached: n={p.get('n', 0)} median={p.get('median')} "
            f"mean={p.get('mean')} range={p.get('min')}-{p.get('max')} tok/s"
        )
        for conc, row in rec["decode"]["by_conc"].items():
            al = row.get("accept_len") or {}
            print(
                f"decode conc={conc}: n={row.get('n', 0)} tok/s median={row.get('median')} "
                f"mean={row.get('mean')} range={row.get('min')}-{row.get('max')} "
                f"accept_len median={al.get('median')} "
                f"ctx {row.get('ctx_min')}-{row.get('ctx_max')} (med {row.get('ctx_median')})"
            )
        print("last decode:")
        for d in rec["last_8_decode"]:
            print(
                f"  {d['ts']} conc={d['run']} ctx={d['full']} "
                f"{d['tps']:.1f} tok/s accept_len={d['accept_len']:.2f}"
            )
    return 0 if (real_pre or real_dec) else 2


if __name__ == "__main__":
    sys.exit(main())
