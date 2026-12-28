# Reproducibility Guide (`MorphoFlow-Pre`)

This document provides the complete technical contract for reproducing every benchmark, statistical audit, supplementary table, and publication figure reported in:

> **Air-gapped multimodal flow matching defines cross-lineage transfer limits and hypotheses in *NLRP7*-mutant iPSCs**

For zero-download CPU demos (`< 15 s`), see Section 3 of [README.md](README.md).

---

## 1. Environment Variable Contract

All shell entrypoints and Python pipelines resolve storage paths exclusively through environment variables (zero hardcoded machine-specific paths):

| Variable | Default | Purpose |
|---|---|---|
| `MORPHOFLOW_DATA_ROOT` | `./data` | Root directory for downloaded public cohorts, harmonized 128D Parquets, zero-leakage split tables, pretrained prior embeddings, model checkpoints, and full-pipeline JSON/Parquet outputs. |
| `MORPHOFLOW_RAW_HCA_ZIP` | `./data/raw_hca_microscopy.zip` | Local path to the archival 16-bit patient-and-control iPSC MetaSeries TIFF archive (only required if re-running raw Cellpose-SAM image segmentation via `phase4/extract_endogenous_ipsc_raw16.py` or regenerating the raw 16-bit microscopy insets in `paper/scripts/generate_fig8_endogenous_ipsc.py` [Panels 8a and 8d1]; unnecessary when using the de-identified single-cell Parquets for all statistical audits and other figures). |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device index used by Phase 0 prior extraction, Phase 1 single-cell OT-CFM training, Phase 2 well-level ensemble training, and Phase 4 GPU screening/transport. |
| `PYTHON_BIN` | `python` | Python executable invoked by shell launchers (`phase0/*.sh`, `phase1/*.sh`, `phase2/*.sh`, `phase4/*.sh`). |
| `HF_HOME` | `${MORPHOFLOW_DATA_ROOT}/hf_cache` | Optional local cache directory for Hugging Face weights (`ChemBERTa-77M-MTR`, `ESM-2 650M`) and `recursionpharma/rxrx3-core`. |
| `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` | `8`–`16` | CPU BLAS thread count for harmonization and NumPy/SciPy matrix routines. |

Example setup:

```bash
export MORPHOFLOW_DATA_ROOT=/path/to/morphoflow_data
export CUDA_VISIBLE_DEVICES=0
export PYTHON_BIN="$(which python)"
```

---

## 2. Expected Directory Layout Under `$MORPHOFLOW_DATA_ROOT`

Public cohorts are defined programmatically in [configs/dataset_registry.yaml](configs/dataset_registry.yaml), and pre-specified quantitative falsification thresholds are defined in [configs/go_nogo_gates.yaml](configs/go_nogo_gates.yaml). Populating `$MORPHOFLOW_DATA_ROOT` (either from scratch via Phase 0 or by unpacking the Zenodo archival bundle) produces the following layout:

```text
${MORPHOFLOW_DATA_ROOT}/
├── tier1_single_cell/                      # Real streamed single-cell Parquets (1,506,605 QC cells)
│   ├── cpg0000_cpjump1/                    #   BR00117008 (A549), BR00117011 (U2OS)
│   ├── cpg0004_lincs_sc/                   #   SQ00015116 (LINCS A549 6-dose)
│   └── cell_health_sc/                     #   Cell Health metadata & well assays
├── tier2_well_level/                       # Harmonized source cohorts (5 lineages / 7 public cohorts)
│   ├── cpg0016_jump_assembled/             #   JUMP-CP U2OS CRISPR / ORF / Compound (pre-sphering + Harmony)
│   ├── cpg0004_lincs_well/                 #   LINCS A549 6-dose Cell Painting (morphology only)
│   └── rxrx3_core_huvec/                   #   RxRx3-core primary non-cancer HUVEC + OpenPhenom
├── tier3_priors/                           # Pre-perturbation prior stores (strict air-gap compliant)
│   ├── depmap_24q4_quarantined/            #   1,173 non-benchmark lines (0 benchmark lines; HUVEC absent)
│   ├── repurposing_hub/                    #   Broad Drug Repurposing Hub (6,652 compounds: launched, clinical, & preclinical)
│   └── embeddings_v2/                      #   ChemBERTa-77M-MTR, ESM-2 650M, STRING v12.0, GO, RDKit
├── tier2_harmonized_128d/                  # Train-only orthogonal PCA basis + 7 cohort 128D Parquets (161,407 rows)
├── manifests/
│   ├── entity_maps/                        #   HGNC complete set & Ensembl/chromosome maps
│   └── splits/                             #   Frozen Bemis-Murcko (118,070) & hgnc_gene_group_v1 (6,968 / 19,299)
├── checkpoints/
│   └── tier2_morphoflow_pre/               #   13 persisted production checkpoints (all airgap_mode_id == 0)
│       ├── u2os_5ens/                      #     5-member JUMP-CP U2OS well-level ensemble
│       ├── multilin_phase4_5ens/           #     5-member multi-lineage well-level ensemble (warm-start & screen)
│       ├── tier1_sc_ens/                   #     3-member warm-started single-cell OT-CFM ensemble
│       └── proj_mod_train_only.joblib      #     Fold-isolated U2OS training-only slot projectors
├── results/                                # Full-run JSONs & Stage-A/B screening Parquets
│   ├── tier1_single_cell_benchmark.json
│   ├── tier2_benchmark_report.json
│   ├── track3_track5_refined_report.json
│   └── phase4_virtual_screen/
└── airgapped_eval_only/                    # STRICT L1000 AIR-GAP: NEVER read by MorphoFlow-Pre training loaders
    ├── lincs_l1000/                        #   Broad L1000 A549 24h profiles (post-hoc Stage-B bridge only)
    └── gse309480_rna/                      #   NCBI GEO GSE309480 patient NLRP7-R693Q autosomal FPKM & Gate 0.5
```

> **Shortcut via Zenodo archive**: Researchers reproducing downstream virtual screening, conditional iPSC density matching, anti-leakage auditing, or full figure regeneration without re-downloading ~115 GB of raw S3/SQLite corpora can unpack the Zenodo archival package directly into `${MORPHOFLOW_DATA_ROOT}` (harmonized 128D Parquets, frozen splits, `proj_mod_train_only.joblib`, and all 13 `.pt` checkpoints), `results_synced/phase4_virtual_screen/` (Phase 4 Parquets required by full-Parquet `export_publication_tables.py` mode and Figs. 7–8), and `data_endogenous_ipsc/raw16_single_cell/` (10 de-identified patient-and-control iPSC single-cell Parquets, `123 MB`; archived for peer review and to be deposited on Zenodo upon publication). Because the seven compact `.npz` probe bundles (`~1.29 MB`) are tracked directly in `paper/figures/dl_candidates/data/`, **Figs. 1–6**, **Supplementary Figs. 1–4**, and the 16-sheet (48-panel) `Source_Data_Nature_Communications.xlsx` regenerate out-of-the-box from a fresh `git clone` with zero external downloads. Note that regenerating the raw 16-bit microscopy insets in `generate_fig8_endogenous_ipsc.py` (Panels 8a and 8d1) additionally requires `MORPHOFLOW_RAW_HCA_ZIP`, and `results_synced/` preserves the unmodified timestamped JSON outputs from the original GPU runs (`2026-11-27`–`2026-11-30`) without manual post-editing (post-run audit keys such as `in_domain_mondrian_strict_md5_half`, `loco_target_val_calibrated_huvec_val_only`, `scaffold_cluster_in_train`, and supratherapeutic `therapeutic_index_proxy` bounds are generated when re-running `phase2/refine_track3_and_track5_conformal.py` and `phase4/` scripts).

---

## 3. End-to-End Pipeline Execution Sequence

> **Dependency Note**: Phase 1 single-cell warm-starting (`phase1/train_eval_tier1_single_cell.py`) initializes from the multi-lineage well-level checkpoints produced by Phase 2 (`phase2/run_tier2_benchmark.sh`). Follow the exact order below (`Phase 0 -> Phase 1a Harmonization -> Phase 2 Well-Level -> Phase 1b Single-Cell -> Phase 4 -> Audit -> Tables/Figures`).

### Step 1 — Phase 0: Public Cohort Ingestion, Gate 0.5 Audit, Zero-Leakage Splits & Prior Extraction

```bash
# 1a. Ingest Cell Health, LINCS CP well, Repurposing Hub, HGNC, quarantined DepMap 24Q4/24Q2,
#     RxRx3-core HUVEC, cpg0016 JUMP-CP, and run the air-gapped GSE309480 Gate 0.5 audit
bash phase0/run_tier23_and_gate05.sh

# 1b. Build immutable zero-leakage splits (118,070 compounds via Bemis-Murcko scaffolds;
#     19,299 genes via 6,968 curated HGNC paralog/complex groups `hgnc_gene_group_v1`),
#     stream the 3 real single-cell Broad microplates (1,506,605 QC cells), and run Phase 0 verification
bash phase0/run_phase0_part2.sh

# 1c. Extract offline pretrained pre-perturbation priors (ChemBERTa-77M-MTR, ESM-2 650M,
#     STRING v12.0 physical spectral, GO TF-IDF SVD, RDKit physicochemical/PAINS/Brenk/CAD)
bash phase0/run_extract_priors.sh
```

### Step 2 — Phase 1a: Train-Only 128D Channel-Orthogonal Harmonization

```bash
# Fits the 128D channel-orthogonal residual PCA basis strictly on 3-modality-balanced U2OS
# training profiles (SHA-256 checksummed), projects all 7 public cohorts (161,407 profiles across
# 5 lineages), and enforces runtime lysosomal indices 124-127 ([124:128]) == NaN across 100% of public rows
bash phase1/run_build_128d.sh
```

### Step 3 — Phase 2: Multi-Lineage Well-Level Benchmarks (Tracks 1–5) & Conformal Refinement

```bash
# Train & evaluate Tracks 1-5 (Cell Health 2x2 LOGO & LOCO, JUMP-CP U2OS 5 regimes,
# LINCS A549 6-dose, primary HUVEC RxRx3-core OpenPhenom Mantel & MOA retrieval,
# Mondrian & cross-lineage split conformal) and persist `u2os_5ens` + `multilin_phase4_5ens`
bash phase2/run_tier2_benchmark.sh

# Run Track 3 clean entity-grouped ridge & Track 5 Gate 2.3 conformal refinement (Failure Mode 1)
python phase2/refine_track3_and_track5_conformal.py
```

### Step 4 — Phase 1b: Single-Cell Distributional OT-CFM Benchmark (`1,506,605` Real Cells)

```bash
# Train & evaluate all 9 single-cell models (B0-B7, MorphoFlow_Scratch, and 3-member
# MorphoFlow_WarmStart initialized from multi-lineage well-level checkpoints) across 113 unseen
# test conditions (57 active) with 2,000-rep entity-clustered paired bootstrap tests
python phase1/train_eval_tier1_single_cell.py \
  --storage-root "${MORPHOFLOW_DATA_ROOT}" \
  --ckpt-dir "${MORPHOFLOW_DATA_ROOT}/checkpoints/tier2_morphoflow_pre" \
  --out-json "${MORPHOFLOW_DATA_ROOT}/results/tier1_single_cell_benchmark.json" \
  --device cuda \
  --epochs 25 \
  --n-eval 500 \
  --n-draws 10 \
  --n-proj 512 \
  --n-ensemble 3 \
  --accum-steps 8 \
  --seed 42
```

### Step 5 — Phase 4: Air-Gapped Translational Screen, Post-Hoc L1000 Bridge & Endogenous iPSC Validation

```bash
# 5a. Run Track 3/5 refinement, Stage-A morphology-only virtual screen (6,652 Repurposing Hub compounds x 24 doses
#     + 38,598 whole-proteome genes), Stage-B air-gapped L1000 x GSE309480 orthogonal bridge
#     (Failure Mode 2), and automated anti-leakage audit
bash phase4/run_phase4_and_refinements.sh

# 5b. (Optional — only if holding local raw 16-bit archival TIFF ZIP; otherwise use Zenodo Parquets)
python phase4/extract_endogenous_ipsc_raw16.py \
  --zip-path "${MORPHOFLOW_RAW_HCA_ZIP:-./data/raw_hca_microscopy.zip}" \
  --out-dir data_endogenous_ipsc/raw16_single_cell \
  --device auto

# 5c. Run 10-plate conditional 8D overlap-weighted density matching (645,319 cells), Gate 4.1 rank stability
#     (Failure Mode 3), zero-shot single-cell patient OT-CFM transport (tau = 0), and wet-lab CCCP control
python phase4/run_endogenous_ipsc_gate41_and_cccp.py \
  --ipsc-parquet-dir data_endogenous_ipsc/raw16_single_cell \
  --storage-root "${MORPHOFLOW_DATA_ROOT}" \
  --ckpt-dir "${MORPHOFLOW_DATA_ROOT}/checkpoints/tier2_morphoflow_pre" \
  --phase4-dir "${MORPHOFLOW_DATA_ROOT}/results/phase4_virtual_screen" \
  --out-json "${MORPHOFLOW_DATA_ROOT}/results/phase4_virtual_screen/endogenous_ipsc_gate41_and_cccp_report.json" \
  --device cuda \
  --n-boot 1000 \
  --n-sc-cells 1536 \
  --seed 42
```

> **Bootstrap resolution note**: Under `--n-boot 1000`, unmatched FOV and 1:1 caliper paired bootstraps run all `1,000` replicates ($P_{\min} = 0.0020$), whereas propensity-refitted overlap-weighting (OW) FOV-cluster bootstraps apply an internal runtime cap of `min(n_boot, 200) = 200` replicates ($P_{\min} = 2/201 = 0.010$).

### Step 6 — Automated Anti-Leakage, Air-Gap & Observability-Mask Verification

```bash
# Verifies static air-gap isolation, runtime checkpoint airgap_mode_id == 0 across all 13 .pt files,
# 0 cross-split entity overlap (118,070 compounds & 19,299 genes), DepMap 24Q4 quarantine (1,173 lines),
# and 100% lysosomal indices 124-127 ([124:128]) == NaN across all 7 Tier-2 Parquets (161,407 rows) & 4 Phase-4 Parquets
python tests/test_anti_leakage_audit.py
```

### Step 7 — Deterministic Publication Table & Figure Regeneration

```bash
# Regenerate publication CSV tables (paper/tables/TableS1a..TableS6) from results_synced/
# (JSON-backed tables S1a, S1b [108 rows, zero hardcoded fallbacks], S5 [14 gate rows + 12 archived
#  figure-audit snapshot rows unless paper/figures/audit/*.json exist], and S6 run zero-download;
#  Parquet-backed S2, S2b, S3, S4 regenerate automatically when Phase 4 Parquets are present.
#  Pass --out-dir /tmp/test_tables to validate without overwriting tracked tables.)
python paper/scripts/export_publication_tables.py

# Rebuild the consolidated 16-sheet (48-panel) Source Data workbook directly from tracked CSVs, JSONs, and .npz probes:
python paper/scripts/export_source_data_xlsx.py

# Zero-external-data figures (run out-of-the-box from tracked results_synced/*.json and paper/figures/dl_candidates/data/*.npz):
python paper/scripts/generate_fig1_morphoflow_overview.py
python paper/scripts/generate_fig2_single_cell_otcfm.py
python paper/scripts/generate_fig3_neural_ode_flow.py
python paper/scripts/generate_fig4_multimodal_router.py
python paper/scripts/generate_fig5_latent_manifold_dose.py
python paper/scripts/generate_fig6_cross_lineage_conformal.py
python paper/scripts/generate_ed_fig1_uot_solver.py
python paper/scripts/generate_ed_fig2_cka_moe_simplex.py
python paper/scripts/generate_ed_fig3_spatiotemporal_attention.py
python paper/scripts/generate_ed_fig4_ood_spd_conformal.py

# Translational & endogenous patient iPSC figures (require Zenodo Phase 4 / single-cell Parquets;
# `generate_fig8_endogenous_ipsc.py` additionally requires `MORPHOFLOW_RAW_HCA_ZIP` for raw 16-bit insets):
python paper/scripts/generate_fig7_nlrp7_screen.py
python paper/scripts/generate_fig8_endogenous_ipsc.py
```

Checksum provenance for all eight supplementary CSV tables (`Supplementary Tables 1–8`) is documented in [paper/tables/supplementary_tables_summary.md](paper/tables/supplementary_tables_summary.md), and the consolidated Nature Communications source-data workbook is stored at [paper/Source_Data_Nature_Communications.xlsx](paper/Source_Data_Nature_Communications.xlsx).

---

## 4. Hardware & Recorded Runtime Budget

Wall-clock timings below reflect actual recorded runtimes archived in `results_synced/` and [data_endogenous_ipsc/raw16_single_cell/extraction_summary.json](data_endogenous_ipsc/raw16_single_cell/extraction_summary.json):

| Stage | Script / Entrypoint | Recommended Hardware | Recorded Runtime | Primary Output |
|---|---|---|---:|---|
| Quick Demos & Offline Tests | `examples/verify_synced_results.py`, `examples/quick_cpu_demo.py`, `pytest` | Standard CPU (4+ cores, 8 GB RAM) | `< 30 s` total | Verification summary & test pass |
| Phase 0 Ingestion & Splits | `phase0/run_tier23_and_gate05.sh` + `phase0/run_phase0_part2.sh` | 8–16 CPU cores, 64 GB RAM, broadband network | `~45–90 min` (I/O bound) | Public cohorts, splits, 3-plate 1.51M Parquets |
| Phase 0 Prior Extraction | `phase0/run_extract_priors.sh` | 1× 24+ GB CUDA GPU + 16 CPU cores | `~25–45 min` | ChemBERTa, ESM-2, STRING, GO, RDKit stores |
| Phase 1a 128D Harmonization | `phase1/run_build_128d.sh` | 16 CPU cores, 32 GB RAM | `187.9 s` (`3.1 min`) | 7 cohort 128D Parquets (`161,407` rows) |
| Phase 2 Well-Level Tracks 1–5 | `phase2/run_tier2_benchmark.sh` | 1× 24+ GB CUDA GPU | `2,462.8 s` (`41.0 min`) | `tier2_benchmark_report.json` + 10 `.pt` ckpts |
| Phase 2 Track 3/5 Conformal | `phase2/refine_track3_and_track5_conformal.py` | Standard CPU | `7.3 s` | `track3_track5_refined_report.json` |
| Phase 1b Single-Cell OT-CFM | `phase1/train_eval_tier1_single_cell.py` | 1× 24+ GB CUDA GPU | `10,911.5 s` (`3.03 h`) | `tier1_single_cell_benchmark.json` + 3 `.pt` ckpts |
| Phase 4 Virtual Screen + L1000 | `phase4/run_virtual_screen_and_cmap_bridge.py` | 1× 24+ GB CUDA GPU | `64.1 s` (`1.1 min`) | 159,648 drug–dose & 38,598 gene screens + bridge |
| Phase 4 Raw 16-bit iPSC Extraction | `phase4/extract_endogenous_ipsc_raw16.py` | Apple Silicon MPS or 1× CUDA GPU | `2,358.1 s` (`39.3 min`) | 10 single-cell Parquets (`645,319` QC cells) |
| Phase 4 Endogenous Audit & CCCP | `phase4/run_endogenous_ipsc_gate41_and_cccp.py` | 1× CUDA GPU + 8+ CPU cores | `637.1 s` (`10.6 min`) | `endogenous_ipsc_gate41_and_cccp_report.json` |
| Anti-Leakage Audit & Table Export | `tests/test_anti_leakage_audit.py` + `export_publication_tables.py` | Standard CPU | `< 20 s` | Audit pass + `paper/tables/TableS*.csv` |

---

## 5. Verification of Checkpoint Parameter Accounting (`3,938,284` Active / `4,070,380` Total)

Persisted `MorphoFlow-Pre` checkpoints (`allow_rna_slot=False`, `airgap_mode_id=0`) contain **`4,070,380`** stored parameters, of which **`3,938,284`** are active trainable diagonal-SPD parameters and **`132,096`** belong to an inactive zero-initialized low-rank projection buffer (`calibrator.u_head`, positioned at an exact zero-gradient quadratic stationary point under first-order optimization, remaining identically `0.0` across all 13 persisted checkpoints):

| Module (`models/morphoflow.py`) | Active Parameters | Inactive `u_head` Buffer | Total Stored Parameters |
|---|---:|---:|---:|
| `dose_enc` (`DoseModeEncoder`) | `7,140` | `0` | `7,140` |
| `router` (`CompartmentGatedRouter`, 3 prior slots) | `723,507` | `0` | `723,507` |
| `calibrator` (`SetContextCalibrator`, ISAB/PMA + Diag SPD) | `380,128` | `132,096` | `512,224` |
| DiT backbone + readout heads (4 blocks `2,271,488`; projections `104,112`; 3 `FinalAdaLNLayer` heads `247,040`; `priv_head` `138,560`; `viability_head` `66,309`) | `2,827,509` | `0` | `2,827,509` |
| **Total (`MorphoFlow-Pre`)** | **`3,938,284`** | **`132,096`** | **`4,070,380`** |

Run the snippet below on any CPU environment with PyTorch installed to verify both a freshly instantiated model and any persisted `.pt` checkpoint:

```python
import torch
from models.morphoflow import MorphoFlow

model = MorphoFlow(allow_rna_slot=False)
total_params = sum(p.numel() for p in model.parameters())
inactive_u_head = sum(p.numel() for n, p in model.named_parameters() if "calibrator.u_head" in n)
active_params = total_params - inactive_u_head

assert int(model.airgap_mode_id.item()) == 0
assert total_params == 4_070_380
assert inactive_u_head == 132_096
assert active_params == 3_938_284
assert model.calibrator.u_head.weight.abs().max().item() == 0.0
assert model.calibrator.u_head.bias.abs().max().item() == 0.0
print(f"Verified MorphoFlow-Pre: active={active_params:,} | inactive_u_head={inactive_u_head:,} | total={total_params:,}")
```
