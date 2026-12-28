#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MORPHOFLOW_DATA_ROOT:-./data}"
if [[ "${DATA_ROOT}" != /* ]]; then
  DATA_ROOT="$(pwd)/${DATA_ROOT#./}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-12}"
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1
export MORPHOFLOW_DATA_ROOT="${DATA_ROOT}"

cd "${REPO_ROOT}"
echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] STEP 1: Track 3 Clean B3 & Track 5 Gate 2.3 Cross-Lineage Conformal Refinement ==="
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase2/refine_track3_and_track5_conformal.py"

echo ""
echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] STEP 2: Phase 4 Full-Proteome + Clinical Drug Virtual Screen & Air-Gapped CMap Bridge ==="
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase4/run_virtual_screen_and_cmap_bridge.py" \
  --storage-root "${DATA_ROOT}" \
  --ckpt-dir "${DATA_ROOT}/checkpoints/tier2_morphoflow_pre" \
  --out-dir "${DATA_ROOT}/results/phase4_virtual_screen" \
  --device cuda \
  --n-doses 24 \
  --batch-size 2048

echo ""
echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] STEP 3: Full End-to-End Anti-Leakage, Air-Gap & Lyso=NaN Verification ==="
"${PYTHON_BIN}" -u "${REPO_ROOT}/tests/test_anti_leakage_audit.py"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] ALL PHASE 4 + REFINEMENTS + AUDITS COMPLETE ==="
