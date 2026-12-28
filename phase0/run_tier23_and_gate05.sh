#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MORPHOFLOW_DATA_ROOT:-./data}"
if [[ "${DATA_ROOT}" != /* ]]; then
  DATA_ROOT="$(pwd)/${DATA_ROOT#./}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
REG="${REPO_ROOT}/configs/dataset_registry.yaml"
LOGDIR="${DATA_ROOT}/logs"
mkdir -p "${LOGDIR}"

export MORPHOFLOW_DATA_ROOT="${DATA_ROOT}"

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] MorphoFlow-Pre Phase 0 Tier2/3 + Gate 0.5 Job START ==="
echo "PID: $$ | PPID: $PPID | DATA_ROOT: ${DATA_ROOT}"

echo "--- STEP 1: aux + airgap (Cell Health, LINCS CP well, Repurposing Hub, HGNC, L1000 gene_info, GSE309480) ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/ingest_tier2_tier3.py" --registry-yaml "${REG}" --only aux

echo "--- STEP 2: Gate 0.5 Pre-Specified GSE309480 Transcriptome Power Audit ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/audit_gse309480_power.py" \
  --fpkm-gz "${DATA_ROOT}/airgapped_eval_only/gse309480_rna/GSE309480_FPKM_all_samples.txt.gz" \
  --gene-map-tsv "${DATA_ROOT}/manifests/entity_maps/hgnc_ensembl_chrom_map.tsv" \
  --l1000-lm-txt "${DATA_ROOT}/airgapped_eval_only/lincs_l1000/l1000_lm_978.txt" \
  --l1000-bing-txt "${DATA_ROOT}/airgapped_eval_only/lincs_l1000/l1000_bing_10174.txt" \
  --out-dir "${DATA_ROOT}/airgapped_eval_only/gse309480_rna/gate_0_5_audit"

echo "--- STEP 3: Tier 1 S3 Plate & Platemap Manifests (cpg0000 + cpg0004) ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/ingest_tier2_tier3.py" --registry-yaml "${REG}" --only manifests

echo "--- STEP 4: DepMap 24Q4 + 24Q2 Programmatic Quarantine ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/ingest_tier2_tier3.py" --registry-yaml "${REG}" --only depmap --include-depmap-24q2

echo "--- STEP 5: RxRx3-core HUVEC Embeddings ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/ingest_tier2_tier3.py" --registry-yaml "${REG}" --only rxrx3

echo "--- STEP 6: cpg0016-jump-assembled Dual-Track Parquet (Pre-Sphering + Harmony) ---"
"${PYTHON_BIN}" -u "${REPO_ROOT}/phase0/ingest_tier2_tier3.py" --registry-yaml "${REG}" --only cpg0016

echo "=== [$(date -u +"%Y-%m-%dT%H:%M:%SZ")] MorphoFlow-Pre Phase 0 Tier2/3 + Gate 0.5 Job COMPLETE ==="
