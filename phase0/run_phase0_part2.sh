#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MORPHOFLOW_DATA_ROOT:-./data}"
if [[ "${DATA_ROOT}" != /* ]]; then
  DATA_ROOT="$(pwd)/${DATA_ROOT#./}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
REG="${REPO_ROOT}/configs/dataset_registry.yaml"
GATES="${REPO_ROOT}/configs/go_nogo_gates.yaml"

export MORPHOFLOW_DATA_ROOT="${DATA_ROOT}"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Phase 0 Part 2: cpg0016 + Global Splits + Gates 0.2/0.3 + Tier-1 3-Plate Real Smoke START ==="
echo "PID: $$ | PPID: $PPID | DATA_ROOT: ${DATA_ROOT}"

echo "--- STEP A: cpg0016-jump-assembled Dual-Track Parquet (CRISPR + ORF + COMPOUND) ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/ingest_tier2_tier3.py" --registry-yaml "${REG}" --only cpg0016

echo "--- STEP B: Global Zero-Leakage Splits (HGNC paralog + Bemis-Murcko/LeaderPicker) & Gates 0.2/0.3 ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/build_phase0_splits_and_gates.py" --registry-yaml "${REG}" --gates-yaml "${GATES}" --reuse-splits

echo "--- STEP C: Real 3-Plate Single-Cell SQLite Streaming Smoke (1 A549 CPJUMP1 + 1 U2OS CPJUMP1 + 1 A549 LINCS) ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/run_tier1_stage1a.py" --registry-yaml "${REG}" --gates-yaml "${GATES}" --smoke-only --workers 2

echo "--- STEP D: Automated Phase 0 Full Verification (verify_phase0_data.py --require-splits) ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/verify_phase0_data.py" \
  --data-root "${DATA_ROOT}" \
  --gates-yaml "${GATES}" \
  --registry-yaml "${REG}" \
  --out-json "${DATA_ROOT}/manifests/phase0_verify_report.json" \
  --require-splits

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Phase 0 Part 2 COMPLETE ==="
