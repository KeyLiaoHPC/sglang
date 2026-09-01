#!/usr/bin/env bash
# Qwen3.8-Flash-Next FP8 v2 RC4 — portable one-file launcher.
# 8x V100, default GPU 0-7 / NUMA 0, TP8+EP8, EAGLE 3/1/3, CUDA graphs 1/2/4.
# TurboMind grouped FP8 MoE + MTP QSA index-share off + compiled HC RMSNorm.
# Site paths come from the environment. Stop with: fuser -k ${PORT}/tcp
# (never pkill -f). Unset NUMA_NODES to let sglang detect affinity.
# Source HPCX/venv before `set -u`: hpcx-init.sh may read unbound plugin flags.

export HPCX_ENV_SCRIPT="${HPCX_ENV_SCRIPT:-/path/to/hpcx/init/script}"
export SGLANG_VENV="${SGLANG_VENV:-/path/to/sglang-venv}"
export ISOLATION_PY="${ISOLATION_PY:-}"
export MODEL_PATH="${MODEL_PATH:-/path/to/Qwen3.8-Flash-Next-FP8}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-/path/to/chat_template_qwen_v22.4.jinja}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.8-Flash-Next}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUMA_NODES="${NUMA_NODES-0 0 0 0 0 0 0 0}"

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
export SGLANG_SM70_FP8_MOE_BACKEND="${SGLANG_SM70_FP8_MOE_BACKEND:-auto}"
export SGLANG_ENABLE_SPEC_V2="${SGLANG_ENABLE_SPEC_V2:-1}"
export SGLANG_MOE_BLOCK_M="${SGLANG_MOE_BLOCK_M:-16}"
export SGLANG_MOE_BLOCK_N="${SGLANG_MOE_BLOCK_N:-128}"
export SGLANG_MOE_BLOCK_K="${SGLANG_MOE_BLOCK_K:-128}"
export SGLANG_QSA_SM70_FA_V100="${SGLANG_QSA_SM70_FA_V100:-1}"
export SGLANG_SM70_UNPAD_DECODE="${SGLANG_SM70_UNPAD_DECODE:-0}"
export SGLANG_SM70_PLE_PREFETCH="${SGLANG_SM70_PLE_PREFETCH:-0}"
export SGLANG_SM70_TRITON_GROUPED_GEMMA_RMSNORM="${SGLANG_SM70_TRITON_GROUPED_GEMMA_RMSNORM:-0}"
export SGLANG_SM70_COMPILE_HC_NORM="${SGLANG_SM70_COMPILE_HC_NORM:-1}"
export SGLANG_SM70_HC_GEMM_AUTOTUNE="${SGLANG_SM70_HC_GEMM_AUTOTUNE:-0}"
export SGLANG_DISABLE_QSA_MTP_INDEX_SHARE="${SGLANG_DISABLE_QSA_MTP_INDEX_SHARE:-1}"
unset SGLANG_SM70_UNPAD_GRAPH_KEYS

if [[ -n "${HPCX_ENV_SCRIPT}" && -f "${HPCX_ENV_SCRIPT}" ]]; then
  # shellcheck disable=SC1090
  source "${HPCX_ENV_SCRIPT}"
fi
if [[ -f "${SGLANG_VENV}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${SGLANG_VENV}/bin/activate"
fi
if [[ -n "${ISOLATION_PY}" ]]; then
  export PYTHONPATH="${ISOLATION_PY}${PYTHONPATH:+:${PYTHONPATH}}"
  if [[ -z "${SGLANG_SM70_TURBOMIND_OPS_PATH:-}" && -f "${ISOLATION_PY}/sglang/jit_kernel/_sm70_turbomind_v100.so" ]]; then
    export SGLANG_SM70_TURBOMIND_OPS_PATH="${ISOLATION_PY}/sglang/jit_kernel/_sm70_turbomind_v100.so"
  fi
fi

set -Eeuo pipefail

printf "v2rc4: GPU %s NUMA [%s] port %s\n" "${CUDA_VISIBLE_DEVICES}" "${NUMA_NODES}" "${PORT}"
printf "v2rc4: FP8_MOE=%s BACKEND=%s MTP_INDEX_SHARE_OFF=%s SPEC_V2=%s COMPILE_HC_NORM=%s\n" \
  "${SGLANG_SM70_FP8_MOE}" \
  "${SGLANG_SM70_FP8_MOE_BACKEND}" \
  "${SGLANG_DISABLE_QSA_MTP_INDEX_SHARE}" \
  "${SGLANG_ENABLE_SPEC_V2}" \
  "${SGLANG_SM70_COMPILE_HC_NORM}"
printf "v2rc4: off PLE_PREFETCH=%s TRITON_RMSNORM=%s HC_GEMM_AUTOTUNE=%s UNPAD=%s\n" \
  "${SGLANG_SM70_PLE_PREFETCH}" \
  "${SGLANG_SM70_TRITON_GROUPED_GEMMA_RMSNORM}" \
  "${SGLANG_SM70_HC_GEMM_AUTOTUNE}" \
  "${SGLANG_SM70_UNPAD_DECODE}"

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
  --enable-multimodal \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 3 \
  --max-running-requests 4 \
  --context-length 208000 \
  --prefill-max-requests 1 \
  "$@"
