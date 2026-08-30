# DGX-2 Qwen3.8-Flash-Next v1 RC1

Handbook for the sm70 port on a 16×V100 DGX-2: how to run it, what was measured, what is still wrong, and where to dig next. Numbers are from 2026-08-29/30. Site paths are set by the one-key launcher, not by this repository.

**RC1 claim.** Sequential greedy and tools work on 16× V100-32GB. Concurrent chat conc=4 is not production-clean. High-batch decode is still eager when both DPs are busy. Do not put MTP, PP, or a new NCCL algo on port 31245 until a sibling passes the quality ladder and leftover stays ≥ 3 GB.

# 1 Scope and frozen rules

- **Host:** DGX-2 class node, 16× Tesla V100-SXM3-32GB, sm70, NV6 / NVSwitch. NUMA0 = GPU0–7, NUMA1 = GPU8–15. Six NVLink links per GPU at 25.781 GB/s.
- **Model:** Qwen3.8-Flash-Next, FP16, QSA + GDN + MoE 512e + PLE host n-gram + GR hc=4. Weights: `/mnt/nvme/13-AIModel/Qwen3.8-Flash-Next`.
- **Serve name / port:** `Qwen3.8-Flash-Next` on **31245**. Do not occupy 31247. Stop any job on GPUs 8–11 before a full 16-GPU start.
- **Mesh:** `--tp 16 --enable-dp-attention --dp 2 --ep-size 16`. TP16 without DP is impossible (24 heads % 16 ≠ 0). 8-GPU no-DP OOMs on weight load.
- **Fail-closed:** leftover after graph ≥ **3 GB**; sequential greedy for `The capital of France is` contains `Paris` and is not `!`; do not raise advertised KV above the measured single-request cap (235514) by lifting `--mem-fraction-static` above 0.72.
- **Kill ports with `fuser -k PORT/tcp`.** Never `pkill -f` (it matches SSH command lines and drops the session).

# 2 How to run

## 2.1 Environment

Expect Python 3.12, torch 2.9.1+cu128, triton 3.5.1, capability `(7, 0)`, and imports of `flash_attn_v100`, `flashinfer`, `tilelang`, `sgl_kernel`, `sglang`. The one-key launcher sets `HPCX_ENV_SCRIPT`, `SGLANG_VENV`, `ISOLATION_PY`, and `MODEL_PATH`. Do not write into the older 4-GPU DFlash stack on the same node.

## 2.2 Start and stop

On the DGX-2:

```bash
# Stop anything on the production port (not pkill -f)
fuser -k 31245/tcp
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits   # wait until ~0

nohup bash /mnt/nvme/hpckey/01-App/01-Script/sglang-serve-Qwen3.8-Flash-Next-DGX2-v1rc1.sh \
  > /tmp/sglang-qwen38-flash-next-v1rc1.log 2>&1 &

# Ready when this returns max_model_len 262144 (typically 8–15 min)
curl -fsS -m 3 http://127.0.0.1:31245/v1/models
```

The launcher exits 0 without starting a second copy if 31245 already serves `/v1/models`. From this repository, `scripts/sglang_serve_v100_qwen38_flash_next_v1.sh` is the portable entry (requires the env vars above).

**RC1 defaults inside the script (override via env, do not edit mesh/mem-fraction):**

| knob | RC1 value | meaning |
|---|---|---|
| `NCCL_P2P_LEVEL` | `NVL` | NVSwitch P2P; algo unset → RING_LL |
| `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` | `0` | JIT v2 illegal-addresses on sm70 |
| `SGLANG_SM70_ATTN_TP_CUSTOM_AR` | unset / False | attn-TP 1stage off in serve |
| `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` | `0` | `/health` generate is token-id 0 |
| `SGLANG_SM70_FP16_MOE` | `0` | Triton MoE; TurboMind convert OOMs or bangs |
| `SGLANG_QSA_SM70_FA_V100` | `1` | WMMA on CUDA-graph and eager `bs==1` |
| `SGLANG_SM70_UNPAD_DECODE` | `1` | SUM_LEN polarity graphs; no pad-to-8 on miss |
| `SGLANG_SM70_UNPAD_GRAPH_KEYS` | `4_dp0,8_dp0` | extra exact-signature keys |
| `CUDA_GRAPH_BS` | `1 8 16` | plus extras above |
| `--mem-fraction-static` | `0.72` | leftover ~3.2 GB |
| `--cuda-graph-bs` | `1 8 16` | captured keys listed in §3 |
| `--chat-template` | froggeric v22.4 jinja | XML tools, not JSON `qwen` |
| `--tool-call-parser` | `qwen3_coder` | |
| `--mamba-ssm-dtype` | `float32` | |
| `--ple-offload-embedding` | on | ~12.8 GB/rank host PLE shard |

CLI extras after the script name are forwarded to `sglang serve`.

## 2.3 Sanity checks

Leftover is min free VRAM across 16 GPUs, in GB:

```bash
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
  | awk 'BEGIN{m=1e18} {if($1<m)m=$1} END{printf "%.2f\n", m/1024}'
```

Greedy (must contain `Paris`, must not be `!`):

```bash
curl -sS http://127.0.0.1:31245/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "default",
  "prompt": "The capital of France is",
  "max_tokens": 16,
  "temperature": 0
}'
```

`/health` is a process check only. Do not enable generate-on-health.

Flush radix between concurrent quality runs:

```bash
curl -sS -X POST http://127.0.0.1:31245/flush_cache
```

(`GET /flush_cache` returns 400.)

## 2.4 Quality ladder (every serve after a code change)

On a live 31245, re-run the checks in this table (fail-closed; restore v1 defaults if any row fails). The measured RC1 numbers are in §3; intermediate ladder scripts were removed.

| check | pass |
|---|---|
| leftover | ≥ 3 GB |
| `/v1/models` `max_model_len` | ≥ 235514 (RC1 advertises 262144) |
| sequential greedy | `Paris`, bang_run < 4 |
| completions conc=1/2/4 | same tokens as sequential, bang_run < 4 |
| chat conc=2 | bang_run < 4 |
| chat conc=4 | must not worsen vs RC1 baseline bang_run=24 |
| 20-turn tools | `twenty_turn_ok` (XML `qwen3_coder`) |
| conc=1 decode | no regression vs ~19 tok/s (noise) |
| bench decode bs=1/4/8 | record; bs=4/8 should not collapse |

`python -m sglang.bench_one_batch_server` splits DPs (`[4,4]`, `[1,3]`). Same-prompt completions stay prefix-sticky on one DP (`[4,0]`) and can hit `4_dp0`.

## 2.5 NCCL / fabric (park 31245 first)

Do not set `NCCL_ALGO`, `NCCL_NVLS_ENABLE`, or a new `NCCL_P2P_LEVEL` on 31245 unless 16-rank 40 KB p99 beats Ring by ≥ 20% and the quality ladder holds on a sibling. Measured sweep: §3.4.

## 2.6 Sibling knobs (not 31245 defaults)

| env | purpose |
|---|---|
| `SGLANG_SM70_UNPAD_GRAPH_KEYS=""` | drop `4_dp0` / `8_dp0` |
| `SGLANG_QSA_SM70_FA_V100=0` | packed-varlen Triton decode |
| `SGLANG_SM70_ATTN_TP_CUSTOM_AR=1` | attn-TP custom AR (serve warmup still dies) |
| `Q38FLASH_MOE_GATHER_DROP_IDLE=1` | **forbidden** while 8/16 are MAX_LEN |

# 3 Evaluation

Figures below are the RC1 record. Intermediate JSON/log trees were dropped from the tree.

## 3.1 RC1 capture and memory

After start, rank0 logs:

```text
Capture cuda graph bs [1, 4, 8, 16]
Unpad CUDA graph keys: [16, '1_dp0', '1_dp1', '4_dp0', 8, '8_dp0']
max_total_num_tokens=235520  available_gpu_mem=3.51 GB
```

| field | pre-park v1 (1602) | RC1 candidate (1630) |
|---|---|---|
| leftover GB | 3.18 | **3.16** (later idle ~3.38) |
| weight / kv / graph GB | 16.61 / 2.87 / 0.84 | 16.61 / 2.87 / **0.95** |
| token_capacity | 235520 | 235520 |
| advertised `max_model_len` | 262144 | 262144 |
| single-request KV | 235514 | 235514 |

One graph key is one captured `(local_tokens, global_num_tokens_cpu)` vector. Miss → eager. Populate copies a live SUM_LEN vector and never `fill_` a different shape into that graph. Balanced 8/16 stay MAX_LEN `[bs,bs]`.

## 3.2 Quality

| check | pre-park v1 | RC1 |
|---|---|---|
| sequential greedy | `Paris…`, bang 0 | `Paris…`, bang 0 |
| completions conc 1/2/4 | Paris, bang 0 | Paris, bang 0; conc=4 `cuda graph: True` on DP0 |
| chat conc 1/2 | clean | clean |
| chat conc 4 bang_run | 24 | **24** (3/4 Paris vs 1/4) |
| 56 20-turn | (earlier cuts `thinking_tools_ok`) | `twenty_turn_ok` |

Chat conc=4 `!!!!` is a **gate**, not a promised fix. Completions conc=4 is the M23 bar (must match sequential).

## 3.3 Throughput

58-script: ISL~256 / OSL 128, unique `extra_key` (splits DP). Burst out tok/s:

| conc | pre-park v1 | RC1 | older pad-to-8 unpad (M21) |
|---|---|---|---|
| 1 | 17.88 | **19.47** | 17.87 |
| 8 | 26.48 | **28.64** | 68.73 |
| 16 | 47.45 | **52.27** | 90.36 |

`bench_one_batch_server` decode (in=1, out=128), output tok/s:

| bs | v1 224k matrix | pre-park 1602 | RC1 1630 | v2-nospec (unpad off) |
|---|---|---|---|---|
| 1 | 19.30 | 19.10 | **19.14** | 12.30 |
| 4 | 15.04 | 14.69 | **15.60** | 47.18 |
| 8 | 31.07 | 31.50 | **32.91** | 88.89 |

Prefill (v1, advertised 224000, use **223000** in because `input==max_model_len` is rejected): 8k **1698** tok/s; 223k **1511** tok/s (TTFT 147.6 s).

RC1 conc=1 decode did not regress vs ~19 tok/s. Bench/58-script bs=4/8 stay eager because those runs are split-DP (`[4,4]`, `[1,3]`), which have no captured key. Same-prompt `[4,0]` is the polarity path.

## 3.4 NCCL at serve sizes

fp16 hidden 2560: 1/4/8/16 token-rows = 5/20/40/80 KB, plus 16 MiB control. 20 iters, CUDA-event p50/p99.

16-rank 40 KB AllReduce (`allreduce_ok` on every finished row):

| config | p50 us | p99 us | vs Ring p99 |
|---|---|---|---|
| Ring + `NCCL_P2P_LEVEL=NVL` | 96.26 | **124.93** | — |
| PIX | 91.14 | 111.62 | −10.7% |
| Tree | 88.06 | 109.57 | −12.3% |
| P2P disable / PXB / SYS / CUMEM / min channels | — | worse | — |

Promote bar was p99 ≤ 99.94 us (20% vs Ring). No config met it. 8-rank Ring 40 KB p50/p99 = 70.66 / 78.85 us. 16 MiB Ring w16 ≈ 24.0 GB/s (CUDA event); 2026-08-29 host-timer `nccl-16.json` was 33.8 GB/s.

`NCCL_NVLS_ENABLE=1` on 8 ranks finished with Ring-like latency (documented no-op: NVLink SHARP is Hopper + 3rd-gen NVSwitch). On 16 ranks it died in `init_process_group` rendezvous after a long 16-rank series — that crash is not a measured “NVLS rejected sm70” message. NVLS cannot beat Ring on this box.

Serve AllReduce kernel p50 is ~63 us. Idle-DP last-arriver lag p50 is ~**52.9 ms**. The floor is gather shape, not the NV6 wire.

## 3.5 Layouts that are not RC1

| layout | result |
|---|---|
| v2-nospec, graph `8 16`, unpad off | leftover 3.15 GB, greedy Paris; conc=1 decode **slower** (12.3); large-batch faster (pad-to-8) |
| MTP-4 + draft CUDA graph | OOM (avail ~2.25 GB after target graph); leftover < 3 GB |
| NEXTN sibling | listed `/v1/models` then `spec_info is None` / QSA MTP index 8 vs 2 |
| PP2 × TP8 graph on | `cudaErrorInvalidDeviceFunction` at capture |
| PP2 × TP8 graph off | leftover 4.34 GB then PLE `invalid device function` |
| PP4 × TP4 | `total_rest_memory=-5.01 GB` |
| TP8 EP8 no DP | OOM during weight load |
| YaRN 512K / 1M | 262K YaRN greedy timed out; longer lengths not started |
| TurboMind FP16 MoE | full-matrix OOM; chunked convert → greedy `!` |
| Attn-TP custom AR in 16-GPU serve | warmup `invalid device function` / `invalid device ordinal` |

# 4 Current issues

**Quality.** Chat conc=4 still emits token-id 0 (`!!!!`). Completions conc=1/2/4 and chat conc=2 are clean. M24 cleared one same-DP chat set after the PLE slot-0 skip; the ladder chat prompt still bangs. OpenWebUI title/sidecar hits this path. Root cause is QSA / one-DP decode (`routed_dp_rank`, reserved token 0), not NCCL and not the old SUM_LEN-into-MAX_LEN mix.

**Split-DP batched decode.** Polarity graphs cover `[4,0]` / `[8,0]`. Bench and 58-script split DPs. No balanced graph `4`. Eager packed-varlen Triton for `bs>1` (FA-V100 WMMA is graph or eager `bs==1` only).

**16-way MoE wait.** Kernel is near the 110–133 us fabric floor. Serve time is idle-DP dummy gather. `Q38FLASH_MOE_GATHER_DROP_IDLE` stays off while 8/16 are MAX_LEN (would share graph 8 with conc=2).

**Conc=1 ~19 tok/s.** Better than pad-to-8 (~11–12), far from 27B DFlash ~74. Custom attn-TP AR off. MoE is Triton; some extend profiles still showed `[8, 2560]` experts after unpad.

**Context / health.** Advertised 262144 vs single-request 235514. `/health` generate stays off.

# 5 Development directions

Work in this order: **quality gate → graphs for shapes we actually run → drop dummy gather → leftover-hungry items (MTP, new kernels).** Do not change default mesh, mem-fraction, or leftover ≥ 3 GB until a sibling ladder is green.

## 5.1 Parallel layout

The only mesh that loads is DP2 × TP8 + EP16. NUMA already matches that split. Do not spend RC time on TP12, 8-GPU-only, or PP as a 31245 candidate.

Dig: (1) balanced graph `4` for `[4,4]` if `16` is dropped or leftover is re-measured; (2) `4_dp1` for DP1-sticky chat; (3) treat prefix-sticky `[4,0]` and unique-`extra_key` `[4,4]` as different contracts. PP2 only after `CUDA_LAUNCH_BLOCKING` names the first bad PLE/gather kernel.

## 5.2 Communication reduction (highest tok/s leverage after quality)

- Recapture 8/16 as SUM_LEN exact `[8,8]` / `[16,16]`, then try `Q38FLASH_MOE_GATHER_DROP_IDLE` on a sibling.
- Dummy local row only for captured `1_dp*`.
- Do not pin Tree, PIX, NVLS, or channel counts on 31245 without a 20% 40 KB p99 win plus ladder.
- 16-way MoE cannot use custom AR (`world_size>8`). Attn-TP 8-rank AR is a sibling after warmup no longer dies (`34-serve-q38flash-attn-ar.sh` + `CUDA_LAUNCH_BLOCKING`).
- `enable_fused_moe_sum_all_reduce` is a local `atomic_add`, not an NCCL fold.

## 5.3 NVLink

Fabric is already NV6 all-to-all, `NCCL_P2P_LEVEL=NVL`. 40 KB is latency-bound. Further env sweeps will not move serve p50. Useful work is **fewer token-rows** on the 16-way ring (drop idle, true 1-token MoE), not link tuning. Isolation 1stage AllReduce cubin is correct; the serve crash was async (PLE / device ordinal).

## 5.4 sm70 flash attention

WMMA is on CUDA-graph and eager `bs==1`. Eager `bs>1` is packed-varlen Triton. `FA_V100=0` did not clear chat conc=4 and illegal-addressed on a forced DP split.

Dig: WMMA on `4_dp0` / `8_dp0` replay (already graphs); a numerics sibling for eager local `bs≤4` with cosine vs Triton ≥ 1−1e-3; `tilelang_fa_v100` only if it beats Triton on bs=2/4 and does not regress token-id 0. Do not use FA as the chat-conc=4 fix.

## 5.5 Kernel fusion

- True 1-token `inplace_fused_experts` / Triton MoE (unpad gather-1 is wasted if MoE pads to 8).
- Keep HC on `torch.compile(_mix_compute)` (mix is ~0.33% after skipping the sm70-unsupported persistent kernel).
- TurboMind: retry only if a **full-matrix** convert fits leftover ≥ 3 GB and greedy is not `!`.
- Marlin V100 is a stub until `scripts/setup_v100_marlin.sh` produces a cubin that matches Triton tokens.
- Fuse along captured signatures (1 / 4 / 8 rows), not a generic pad-to-8 kernel.

## 5.6 Pipelining

Hardware PP is blocked. Dig software overlap: hide 16-way AllReduce behind the next layer on the busy DP; shrinking idle-DP dummy work is the real bubble. Two-batch / decode-prefill overlap only after chat conc=4 is stable.

## 5.7 MTP

Official MTP-4 + draft CUDA graph does not fit leftover ≥ 3 GB. v2-nospec **loses** conc=1 vs unpad v1.

Sibling order: (1) NEXTN warmup bugs with graph off; (2) MTP-2 / draft-tokens=2 without draft graph; (3) share target unpad graphs with the draft; (4) only then retry MTP-4. Do not move 31245 until accept length is near 2+ and leftover stays ≥ 3 GB.

## 5.8 Quality-first gate

Next probes: QSA `routed_dp_rank` when four requests sit on one DP; whether **graph-path** PLE still dumps into reserved slot 0 (M24 fixed eager); GDN `mamba_track_indices` on local `bs≥4` long chat. If `4_dp0` bangs completions conc=4, drop that key. Do not pad bangs back to 8.

# 6 Suggested sequence

1. Close or narrowly document chat conc=4.
2. Add balanced `4` (drop `16` if leftover requires it) so bench/58-script `[4,4]` graphs.
3. Recapture 8/16 as SUM_LEN and try drop-idle on a sibling.
4. True 1-token MoE.
5. Attn-TP custom AR in-graph, then MTP-2 without a draft graph.

Items 2–3 can move tok/s on this DGX-2 without new silicon features. NVLink env, NVLS, PP, and MTP-4 are low-yield until leftover and idle-DP gather are settled.

# 7 Reproduce map

| artifact | path |
|---|---|
| One-key on the DGX-2 | `/mnt/nvme/hpckey/01-App/01-Script/sglang-serve-Qwen3.8-Flash-Next-DGX2-v1rc1.sh` |
| Portable launch | `scripts/sglang_serve_v100_qwen38_flash_next_v1.sh` |
| Exact graph keys | `python/sglang/srt/model_executor/unpad_graph_keys.py` |
| This handbook | `docs/developer_guide/dgx2_qwen38_flash_next_v1_rc1.md` |
