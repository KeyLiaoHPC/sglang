#!/usr/bin/env bash
# v2rc4 nospec sibling. Same one-key minus EAGLE. GPU 8-15 / NUMA 1 / port 31249.
# Never fuser 31245. Stop with: fuser -k 31249/tcp
# Source HPCX/venv before `set -u`.

export HPCX_ENV_SCRIPT="${HPCX_ENV_SCRIPT:-/mnt/nvme/hpckey/01-App/01-Script/01-EnvScript/hpcx_cu128.sh}"
export SGLANG_VENV="${SGLANG_VENV:-/mnt/nvme/hpckey/01-App/venv-q38flash}"
export ISOLATION_PY="${ISOLATION_PY:-/mnt/nvme/hpckey/01-App/sglang-v100-q38flash/python}"
export MODEL_PATH="${MODEL_PATH:-/mnt/nvme/13-AIModel/Qwen3.8-Flash-Next-FP8}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-/mnt/nvme/13-AIModel/chat_template_qwen_v22.4.jinja}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-31249}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.8-Flash-Next}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-8,9,10,11,12,13,14,15}"
export NUMA_NODES="${NUMA_NODES-1 1 1 1 1 1 1 1}"

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LLAMA_CPP="${LLAMA_CPP:-}"
export PYTHONUNBUFFERED=1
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
export SGLANG_SM70_FP8_MOE="${SGLANG_SM70_FP8_MOE:-1}"
export SGLANG_ENABLE_SPEC_V2="${SGLANG_ENABLE_SPEC_V2:-0}"
export SGLANG_MOE_BLOCK_M="${SGLANG_MOE_BLOCK_M:-16}"
export SGLANG_MOE_BLOCK_N="${SGLANG_MOE_BLOCK_N:-128}"
export SGLANG_MOE_BLOCK_K="${SGLANG_MOE_BLOCK_K:-128}"
export SGLANG_QSA_SM70_FA_V100="${SGLANG_QSA_SM70_FA_V100:-1}"
export SGLANG_SM70_UNPAD_DECODE="${SGLANG_SM70_UNPAD_DECODE:-0}"
export SGLANG_SM70_PLE_PREFETCH="${SGLANG_SM70_PLE_PREFETCH:-0}"
export SGLANG_DISABLE_QSA_MTP_INDEX_SHARE="${SGLANG_DISABLE_QSA_MTP_INDEX_SHARE:-1}"
export SGLANG_SM70_TURBOMIND_OPS_PATH="${SGLANG_SM70_TURBOMIND_OPS_PATH:-${ISOLATION_PY}/sglang/jit_kernel/_sm70_turbomind_v100.so}"
unset SGLANG_SM70_UNPAD_GRAPH_KEYS

if [[ -n "${HPCX_ENV_SCRIPT}" && -f "${HPCX_ENV_SCRIPT}" ]]; then
  # shellcheck disable=SC1090
  source "${HPCX_ENV_SCRIPT}"
fi
if [[ -f "${SGLANG_VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${SGLANG_VENV}/bin/activate"
fi
export PYTHONPATH="${ISOLATION_PY}${PYTHONPATH:+:${PYTHONPATH}}"

set -Eeuo pipefail

if [[ ! -f "${SGLANG_SM70_TURBOMIND_OPS_PATH}" ]]; then
  printf "v2rc4-nospec: missing TurboMind ops %s\n" "${SGLANG_SM70_TURBOMIND_OPS_PATH}" >&2
  exit 1
fi
printf "v2rc4-nospec: GPU %s NUMA [%s] port %s\n" "${CUDA_VISIBLE_DEVICES}" "${NUMA_NODES}" "${PORT}"

_NUMA_ARGS=()
if [[ -n "${NUMA_NODES}" ]]; then
  # shellcheck disable=SC2206
  _NUMA_ARGS=(--numa-node ${NUMA_NODES})
fi

if command -v ss >/dev/null 2>&1; then
  if ss -ltn "( sport = :${PORT} )" 2>/dev/null | grep -q LISTEN; then
    printf "port %s already in use. Stop with: fuser -k %s/tcp\n" "${PORT}" "${PORT}" >&2
    exit 1
  fi
fi

exec sglang serve \
  --model-path "${MODEL_PATH}" \
  "${_NUMA_ARGS[@]}" \
  --dtype float16 \
  --attention-backend qsa \
  --tp 8 \
  --ep-size 8 \
  --mamba-scheduler-strategy extra_buffer \
  --ple-offload-embedding \
  --mamba-ssm-dtype float32 \
  --host "${HOST}" \
  --port "${PORT}" \
  --mem-fraction-static 0.68 \
  --cuda-graph-bs 1 2 4 \
  --chat-template "${CHAT_TEMPLATE}" \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --max-running-requests 4 \
  --context-length 208000 \
  --prefill-max-requests 1 \
  "$@"
