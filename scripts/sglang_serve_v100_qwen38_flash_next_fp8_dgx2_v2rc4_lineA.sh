#!/usr/bin/env bash
# Line A sibling: v2rc4 MTP + Triton grouped Gemma RMSNorm.
# GPU 8-15 / NUMA 1 / port 31251. Default env is off in published v2rc4.
# Stop with: fuser -k 31251/tcp. Never 31245.

export HPCX_ENV_SCRIPT="${HPCX_ENV_SCRIPT:-/mnt/nvme/hpckey/01-App/01-Script/01-EnvScript/hpcx_cu128.sh}"
export SGLANG_VENV="${SGLANG_VENV:-/mnt/nvme/hpckey/01-App/venv-q38flash}"
export ISOLATION_PY="${ISOLATION_PY:-/mnt/nvme/hpckey/01-App/sglang-v100-q38flash/python}"
export MODEL_PATH="${MODEL_PATH:-/mnt/nvme/13-AIModel/Qwen3.8-Flash-Next-FP8}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-/mnt/nvme/13-AIModel/chat_template_qwen_v22.4.jinja}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-31251}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.8-Flash-Next}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-8,9,10,11,12,13,14,15}"
export NUMA_NODES="${NUMA_NODES-1 1 1 1 1 1 1 1}"
export SGLANG_SM70_TRITON_GROUPED_GEMMA_RMSNORM="${SGLANG_SM70_TRITON_GROUPED_GEMMA_RMSNORM:-1}"

exec bash /mnt/nvme/hpckey/01-App/01-Script/sglang-serve-Qwen3.8-Flash-Next-FP8-DGX2-v2rc4.sh "$@"
