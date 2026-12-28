# MorphoFlow-Pre

**Air-gapped multimodal flow matching defines cross-lineage transfer limits and hypotheses in *NLRP7*-mutant iPSCs**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python >=3.10](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB.svg)](pyproject.toml)
[![PyTorch >=2.1](https://img.shields.io/badge/PyTorch-%E2%89%A52.1-EE4C2C.svg)](requirements.txt)
[![CI: CPU Reproducibility](https://img.shields.io/badge/CI-CPU%20Reproducibility-2088FF.svg)](.github/workflows/ci.yml)

Official implementation for **MorphoFlow-Pre**, an air-gapped, dual-granularity optimal-transport conditional flow-matching (OT-CFM) and split conformal framework across `161,407` public Cell Painting profiles (`5` lineages), `1.51M` single cells, and `645,319` iPSCs reanalyzed from raw 16-bit microscopy images of one *NLRP7*-R693Q patient (`FAHZJUi001-A`) and one non-isogenic wild-type control donor (`345,590` WT and `299,729` R693Q).

![MorphoFlow-Pre overview](docs/Fig1_MorphoFlow_Overview.png)

## Highlights

- **Leak-free multi-cohort harmonization**: 128D channel-orthogonal morphology space across `U2OS`, `A549`, `ES2`, `HCC44`, and primary `HUVEC` with strict L1000 transcriptomic air-gapping (`allow_rna_slot=False`) and runtime lysosomal masking (`[124:128] = NaN`).
- **Dual-granularity flow transport (`3.94M` active parameters)**: Multi-lineage well-level pretraining + semi-relaxed Sinkhorn UOT-CFM cuts unseen active single-cell energy distance by `20.0%` ($P = 0.0015$; cytotoxicity `AUROC = 0.964`) and reaches `4.5×` unseen CRISPR skill over matched MLPs.
- **Explicit transfer & falsification boundaries**: Quantifies primary-cell genetic vs. chemical transfer (`HUVEC` CRISPR Mantel $\rho = 0.246, P = 0.001$ vs. small molecules $P = 0.057$, non-significant) and exposes cross-lineage conformal collapse, weak wet-lab imaging–L1000 coupling, and iPSC colony-crowding confounding.

## Requirements & Installation

- **OS & Python**: Linux (`x86_64`) or macOS (`arm64` / `x86_64`), Python `>= 3.10`, PyTorch `>= 2.1`.
- **Hardware**: Standard CPU (`>= 4` cores, `8 GB` RAM) for all demos, unit tests, and figure/table scripts; `1×` CUDA GPU (`>= 24 GB` VRAM) + `64 GB` RAM for full Phase 0–4 training.
- **Install** (typical time: `~2–4 min`):

```bash
git clone https://github.com/XZhang0726/MorphoFlow.git MorphoFlow-Pre
cd MorphoFlow-Pre

# Option A: Conda
conda env create -f environment.yml && conda activate morphoflow-pre
pip install -e ".[dev]"

# Option B: pip (lightweight CPU verification)
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"
pip install -e ".[dev]"   # use ".[all]" for GPU + RDKit/Transformers + Cellpose/TIFF extras
```

## Quickstart (CPU, Zero External Downloads)

All commands below run offline in `< 15 s` against tracked artifacts in `results_synced/`, `paper/tables/`, and `paper/figures/dl_candidates/data/`:

```bash
# 1. Verify synced benchmark JSONs, headline metrics, and all 8 CSV SHA-256 checksums (< 1 s)
python examples/verify_synced_results.py

# 2. Run a real CPU forward pass + K=12 RK2 ODE rollout verifying all 6 architectural invariants (< 5 s)
python examples/quick_cpu_demo.py

# 3. Run the offline unit-test & anti-leakage suite
pytest -q tests/

# 4. Rebuild the 16-sheet (48-panel, Figs. 1–8 & Supp. Figs. 1–4) Source Data workbook or zero-download figures (Figs. 1–6 & Supp. Figs. 1–4)
python paper/scripts/export_source_data_xlsx.py
python paper/scripts/generate_fig2_single_cell_otcfm.py
```

Expected demo result: `verify_synced_results.py` exits with `Verification : 0 errors`, and `quick_cpu_demo.py` prints `ALL 6 ARCHITECTURAL & ODE INVARIANTS VERIFIED ON CPU`.

## Full Reproduction & Data

- **End-to-end training & screening (`Phase 0 -> 1a -> 2 -> 1b -> 4`)**: Set `export MORPHOFLOW_DATA_ROOT=/path/to/data` and follow the step-by-step commands and runtime table in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
- **Public & archival data**: Public dataset URLs/S3 paths are listed in [configs/dataset_registry.yaml](configs/dataset_registry.yaml) (including `GEO: GSE309480`). Processed 128D manifests, splits, `.pt` checkpoints, and de-identified single-cell iPSC Parquets (`645,319` cells: `345,590` WT and `299,729` R693Q) are archived for peer review and will be deposited openly on Zenodo upon publication (`[Zenodo archival DOI to be inserted prior to publication]`). `results_synced/` stores unmodified JSON outputs from the original GPU runs.
- **Endogenous iPSC cohort & ethics**: Provenance, 10-plate optical metadata, and controlled-access governance for the archival `2,486` raw 16-bit TIFF images (`FAHZJUi001-A` and non-isogenic wild-type iPSCs) are documented in [data_endogenous_ipsc/README.md](data_endogenous_ipsc/README.md).
- **Supplementary Tables 1–8**: CSV files and SHA-256 checksums are in [paper/tables/supplementary_tables_summary.md](paper/tables/supplementary_tables_summary.md).

## Repository Layout

```text
MorphoFlow-Pre/
├── configs/                # Dataset registry, 128D feature schema, & Go/No-Go gates
├── models/                 # MorphoFlow-Pre architecture (DiT, MoE router, SetContextCalibrator, UOT)
├── baselines/              # Matched Ridge, MLP, Gaussian Affine OT, & Monge-Gap baselines
├── metrics/                # Unbiased ED, SW2, MMD, 1D-W1, Sinkhorn, Bures, & bootstrap/conformal metrics
├── phase0/                 # Public ingestion, GSE309480 audit, zero-leakage splits, & prior extraction
├── phase1/                 # Train-only 128D harmonization & 1.51M single-cell OT-CFM benchmark
├── phase2/                 # Multi-lineage well-level Tracks 1–5 & split conformal refinement
├── phase4/                 # Virtual screen, L1000 bridge, raw 16-bit iPSC extraction, & conditional matching
├── examples/               # Zero-download CPU verification demos (< 10 s)
├── tests/                  # Reproducibility, smoke, & anti-leakage unit tests
├── data_endogenous_ipsc/   # 10-plate raw 16-bit patient-and-control iPSC manifest & governance docs
├── results_synced/         # Immutable timestamped GPU benchmark JSON reports
└── paper/                  # 16-sheet Source Data .xlsx, CSV tables, .npz probes, & figure scripts
```

## License & Citation

Authored by Xiao Zhang (Zhejiang Chinese Medical University, Hangzhou, Zhejiang, China). Released under the [MIT License](LICENSE) (see [CITATION.cff](CITATION.cff); insert archival repository URL/DOI upon publication).

```bibtex
@software{morphoflow_pre,
  title   = {MorphoFlow-Pre: Air-gapped multimodal flow matching defines cross-lineage transfer limits and hypotheses in {NLRP7}-mutant iPSCs},
  author  = {Zhang, Xiao},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/XZhang0726/MorphoFlow}
}
```
