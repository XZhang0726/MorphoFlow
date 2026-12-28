#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MORPHOFLOW_DATA_ROOT:-./data}"
if [[ "${DATA_ROOT}" != /* ]]; then
  DATA_ROOT="$(pwd)/${DATA_ROOT#./}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-16}"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Tier-2 128D Zero-Leakage Harmonization START ==="
echo "PID: $$ | PPID: $PPID | DATA_ROOT: ${DATA_ROOT}"

"${PYTHON_BIN}" -u "${REPO_ROOT}/phase1/build_128d_harmonized_space.py" --storage-root "${DATA_ROOT}"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Tier-2 128D Zero-Leakage Harmonization COMPLETE ==="
