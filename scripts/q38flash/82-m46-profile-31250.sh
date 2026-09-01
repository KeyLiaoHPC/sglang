#!/usr/bin/env bash
# Run on Machine A. Profile cached decode on 31250 only. Never touch 31245.
set -Eeuo pipefail
ROOT=/mnt/nvme/hpckey/01-App/sglang-v100-q38flash
LOGROOT="${ROOT}/scripts/q38flash/logs/m46-profile-20260901"
ANALYZE="${ROOT}/.claude/skills/llm-torch-profiler-analysis/scripts/analyze_llm_torch_profile.py"
PY=/mnt/nvme/hpckey/01-App/venv-q38flash/bin/python3
mkdir -p "${LOGROOT}"
# Confirm 31245 still up; refuse if 31250 down.
if ! curl -sS --max-time 5 http://127.0.0.1:31250/v1/models >/dev/null; then
  echo "31250 not healthy" >&2
  exit 1
fi
if ! curl -sS --max-time 5 http://127.0.0.1:31245/v1/models >/dev/null; then
  echo "31245 not healthy; abort rather than disturb topology" >&2
  exit 1
fi
nvidia-smi -i 8,9,10,11,12,13,14,15 --query-gpu=memory.free --format=csv,noheader,nounits | awk 'BEGIN{m=999999} {if($1<m)m=$1} END{print "leftover_mib_min_8_15_idle", m}' | tee "${LOGROOT}/leftover-idle.txt"

run_one() {
  local name="$1" plen="$2" nsteps="$3"
  local out="${LOGROOT}/${name}"
  mkdir -p "${out}"
  echo "===== ${name} prefix=${plen} steps=${nsteps} ====="
  "${PY}" "${ROOT}/scripts/q38flash/81-decode-profile-conc.py" \
    --url http://127.0.0.1:31250 \
    --conc 1 \
    --prefix-len "${plen}" \
    --num-steps "${nsteps}" \
    --warmup-steps 8 \
    --decode-output-len 32 \
    --output-dir "${out}" \
    | tee "${out}/81-run.log"
  nvidia-smi -i 8,9,10,11,12,13,14,15 --query-gpu=memory.free --format=csv,noheader,nounits | awk -v n="${name}" 'BEGIN{m=999999} {if($1<m)m=$1} END{print n, "leftover_mib_min", m}' | tee -a "${LOGROOT}/leftover-idle.txt"
  "${PY}" "${ANALYZE}" --framework sglang --input "${out}" --kernel-table-limit 0 \
    | tee "${out}/analyze.log"
}

run_one c1-32k 32768 5
run_one c1-64k 65536 3
echo DONE
