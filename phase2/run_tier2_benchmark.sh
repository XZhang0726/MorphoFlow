#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MORPHOFLOW_DATA_ROOT:-./data}"
if [[ "${DATA_ROOT}" != /* ]]; then
  DATA_ROOT="$(pwd)/${DATA_ROOT#./}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Phase 2 & 3 Comprehensive Tier-2 Benchmark Suite START ==="
echo "PID: $$ | PPID: $PPID | GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u "${REPO_ROOT}/phase2/run_tier2_benchmark.py" \
  --storage-root "${DATA_ROOT}" \
  --out-json "${DATA_ROOT}/results/tier2_benchmark_report.json" \
  --save-ckpt-dir "${DATA_ROOT}/checkpoints/tier2_morphoflow_pre" \
  --device cuda \
  --n-seeds 3 \
  --n-ensemble 5 \
  --epochs 28 \
  --only all

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Phase 2 & 3 Comprehensive Tier-2 Benchmark Suite COMPLETE ==="
