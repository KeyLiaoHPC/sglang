#!/usr/bin/env bash
# Qwen3.8-Flash-Next v1 RC1 — 16×V100 DP2 × attn-TP8 + EP16
# Site paths come from the environment (see the one-key launcher).
# Do not use pkill -f to stop this serve.

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LLAMA_CPP="${LLAMA_CPP:-}"

if [[ -n "${HPCX_ENV_SCRIPT:-}" && -f "${HPCX_ENV_SCRIPT}" ]]; then
  # shellcheck disable=SC1090
  source "${HPCX_ENV_SCRIPT}"
fi
if [[ -n "${SGLANG_VENV:-}" && -f "${SGLANG_VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${SGLANG_VENV}/bin/activate"
fi

ISOLATION_PY="${ISOLATION_PY:-}"
if [[ -n "${ISOLATION_PY}" ]]; then
  export PYTHONPATH="${ISOLATION_PY}${PYTHONPATH:+:${PYTHONPATH}}"
fi

export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
export SGLANG_CUSTOM_ALLREDUCE_ALGO="${SGLANG_CUSTOM_ALLREDUCE_ALGO:-1stage}"
export SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2="${SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2:-0}"
export SGLANG_SORT_WEIGHT_FILES=1
export SGLANG_HC_MIX_CUDA=0
export SGLANG_ENABLE_BF16_SPLITK_GEMM=0
export SGLANG_HC_COMBINE_SPLIT=0
export SGLANG_QWEN_DSA_USE_FP8_INDEXER=0
export SGLANG_USE_ATTN_TP_NGRAM=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_SM70_FP16_MOE="${SGLANG_SM70_FP16_MOE:-0}"
export SGLANG_QSA_SM70_FA_V100="${SGLANG_QSA_SM70_FA_V100:-1}"
export SGLANG_SM70_UNPAD_DECODE="${SGLANG_SM70_UNPAD_DECODE:-1}"
export SGLANG_SM70_UNPAD_GRAPH_KEYS="${SGLANG_SM70_UNPAD_GRAPH_KEYS:-4_dp0,8_dp0}"

set -Eeuo pipefail

_THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-31245}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to the Qwen3.8-Flash-Next checkpoint}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${_THIS_DIR}/../examples/chat_template/qwen_fixed_chat_template.jinja}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.72}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.8-Flash-Next}"
read -r -a _CG_BS <<< "${CUDA_GRAPH_BS:-1 8 16}"

if command -v ss >/dev/null 2>&1; then
  if ss -ltn "( sport = :${PORT} )" 2>/dev/null | grep -q LISTEN; then
    if curl -fsS -m 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      printf '[sglang_serve_v100_qwen38_flash_next_v1] port %s already serving.\n' "${PORT}" >&2
      curl -fsS -m 3 "http://127.0.0.1:${PORT}/v1/models" || true
      exit 0
    fi
    printf '[sglang_serve_v100_qwen38_flash_next_v1] port %s is in use but /v1/models failed.\n' "${PORT}" >&2
    printf 'Stop the old serve first: fuser -k %s/tcp\n' "${PORT}" >&2
    exit 1
  fi
fi

exec sglang serve \
  --model-path "${MODEL_PATH}" \
  --dtype float16 \
  --attention-backend qsa \
  --tp 16 \
  --enable-dp-attention \
  --dp 2 \
  --ep-size 16 \
  --mamba-scheduler-strategy extra_buffer \
  --ple-offload-embedding \
  --mamba-ssm-dtype float32 \
  --host "${HOST}" \
  --port "${PORT}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  --cuda-graph-bs "${_CG_BS[@]}" \
  --chat-template "${CHAT_TEMPLATE}" \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --served-model-name "${SERVED_MODEL_NAME}" \
  "$@"
