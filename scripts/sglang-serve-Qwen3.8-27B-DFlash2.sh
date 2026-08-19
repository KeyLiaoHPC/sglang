#!/usr/bin/env bash
# ============================================================
# sglang-serve-Qwen3.8-27B-DFlash-s2.sh
# vol02: Qwen3.8-27B BF16 + z-lab DFlash2 draft
# GPUs 8-11, port 31246. CLI stays --speculative-algorithm DFLASH;
# the checkpoint opens grouped conv + candidate selector.
# ============================================================

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
  printf '[sglang-serve-Qwen3.8-27B-DFlash2] Do not source this file; run it.\n' >&2
  return 2
fi

export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export LLAMA_CPP=${LLAMA_CPP:-}
# shellcheck disable=SC1091
source /mnt/nvme/hpckey/01-App/01-Script/01-EnvScript/hpcx_cu128.sh
# shellcheck disable=SC1091
source /mnt/nvme/hpckey/01-App/sglang-v100/bin/activate

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-8,9,10,11}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export SGLANG_CUSTOM_ALLREDUCE_ALGO="${SGLANG_CUSTOM_ALLREDUCE_ALGO:-1stage}"
export SGLANG_MAMBA_CONV_DTYPE="${SGLANG_MAMBA_CONV_DTYPE:-float16}"
export SGLANG_MAMBA_SSM_DTYPE="${SGLANG_MAMBA_SSM_DTYPE:-float16}"
export SGLANG_ENABLE_SPEC_V2="${SGLANG_ENABLE_SPEC_V2:-1}"
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"

set -Eeuo pipefail

MODEL_PATH="${MODEL_PATH:-/mnt/nvme/13-AIModel/Qwen3.8-27B}"
DRAFT_PATH="${DRAFT_PATH:-/mnt/nvme/13-AIModel/Qwen3.8-27B-DFlash2_z-lab}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-31246}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-8192}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-1}"

exec sglang serve \
  --trust-remote-code \
  --model-path "$MODEL_PATH" \
  --speculative-draft-model-path "$DRAFT_PATH" \
  --dtype float16 \
  --attention-backend flash_attn_v100 \
  --tensor-parallel-size 4 \
  --host "$HOST" \
  --port "$PORT" \
  --mem-fraction-static "$MEM_FRACTION_STATIC" \
  --context-length "$CONTEXT_LENGTH" \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --chunked-prefill-size 4096 \
  --mamba-full-memory-ratio 0.1 \
  --mamba-scheduler-strategy extra_buffer \
  --cuda-graph-max-bs 1 \
  --cuda-graph-bs 1 \
  --speculative-algorithm DFLASH \
  --speculative-dflash-block-size 8 \
  --speculative-draft-model-quantization unquant \
  --reasoning-parser qwen3 \
  --served-model-name "vol02/Qwen3.8-27B-DFlash2" \
  "$@"
