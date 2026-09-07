#!/usr/bin/env bash
# Text-only GLM-5.3-Flash on 16 x V100, port 31248.
# Requires: source hpcx_cu128.sh && source venv-glm53/bin/activate
set -euo pipefail

MODEL="${SGLANG_GLM53_MODEL_PATH:-/mnt/nvme/13-AIModel/GLM-5.3-Flash}"
PORT="${SGLANG_GLM53_PORT:-31248}"
# 0.82 + CUDA graphs leaves too little HBM for Triton KDA autotune on T>=64.
MEM_FRACTION="${SGLANG_GLM53_MEM_FRACTION:-0.75}"
# Unchunked 2048-token prefills OOM MHC/MoE activations on 32 GB after the pool.
CHUNKED_PREFILL="${SGLANG_GLM53_CHUNKED_PREFILL:-512}"
# 32 GB V100 + TP16: default cuda_graph_max_bs=80 is too large for leftover HBM.
CUDA_GRAPH_MAX_BS="${SGLANG_GLM53_CUDA_GRAPH_MAX_BS:-4}"

export SGLANG_GLM53_DENSE_MLA="${SGLANG_GLM53_DENSE_MLA:-1}"
export SGLANG_GLM53_LANGUAGE_ONLY="${SGLANG_GLM53_LANGUAGE_ONLY:-1}"
export SGLANG_SM70_FP8_BACKEND="${SGLANG_SM70_FP8_BACKEND:-auto}"
# TurboMind grouped MoE does not apply swiglu_limit=10. Use Triton until it does.
export SGLANG_SM70_FP8_MOE_BACKEND="${SGLANG_SM70_FP8_MOE_BACKEND:-triton}"

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --tp-size 16 \
  --ep-size 16 \
  --port "$PORT" \
  --host 0.0.0.0 \
  --trust-remote-code \
  --kv-cache-dtype fp16 \
  --context-length 65536 \
  --mem-fraction-static "$MEM_FRACTION" \
  --chunked-prefill-size "$CHUNKED_PREFILL" \
  --cuda-graph-max-bs "$CUDA_GRAPH_MAX_BS" \
  --watchdog-timeout 1800 \
  --attention-backend flash_attn_v100 \
  --reasoning-parser glm53 \
  --tool-call-parser glm53 \
  --dtype float16 \
  "$@"
