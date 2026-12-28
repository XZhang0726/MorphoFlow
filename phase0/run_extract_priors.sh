#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MORPHOFLOW_DATA_ROOT:-./data}"
if [[ "${DATA_ROOT}" != /* ]]; then
  DATA_ROOT="$(pwd)/${DATA_ROOT#./}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-${DATA_ROOT}/hf_cache}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Stage 0 Offline Pretrained Prior Extraction START ==="
echo "PID: $$ | PPID: $PPID | GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/extract_prior_embeddings.py" \
  --storage-root "${DATA_ROOT}" \
  --device cuda \
  --chemberta-batch-size 512 \
  --rdkit-workers 16 \
  --only all

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Stage 0 Offline Pretrained Prior Extraction COMPLETE ==="
