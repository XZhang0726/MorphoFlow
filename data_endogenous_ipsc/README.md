# Endogenous *NLRP7*-R693Q Patient and Control iPSC Raw 16-Bit Single-Cell Cohort

This directory stores the verified extraction manifest — and serves as the local target directory — for the **ten-plate, three-date, 24-well** raw 16-bit high-content fluorescence microscopy cohort comparing homozygous *NLRP7*-R693Q patient-derived human induced pluripotent stem cells (`FAHZJUi001-A`) against healthy-donor wild-type (WT) iPSCs.

## 1. Tracked Artifact in Git

- [`raw16_single_cell/extraction_summary.json`](raw16_single_cell/extraction_summary.json): Complete per-plate provenance manifest recording XML-verified MetaSeries optical calibration (`0.709 µm/px`), excitation/emission channel wavelengths (`DAPI 447 nm`, `FITC 536 nm`, `Cy3 593 nm`, `Texas Red 624 nm`), FOV counts (`1,120` total FOVs; `1,115` QC-populated FOVs across `2,486` uncompressed 16-bit TIFF images), raw segmented nuclei (`803,625`), QC-passing single cells (**`645,319`** total: `345,590` WT and `299,729` *NLRP7*-R693Q), retention fractions, and extraction wall time (`2,358.05 s` on Apple Silicon MPS).

### Per-Plate Summary (`extraction_summary.json`)

| Plate Tag | Date | Assay (XML-Verified Channels) | Wells (WT / R693Q) | FOVs (QC-Pop.) | WT QC Cells | R693Q QC Cells | Total QC Cells | Key Audit Role |
|---|---|---|---:|---:|---:|---:|---:|---|
| `20250618_P34_MitoLyso` | 2025-06-18 | MitoTracker + LysoTracker (DAPI 447, FITC 536, Texas Red 624 nm) | `B03` / `C03` | 146 (141) | 1,024 | 32,089 | 33,113 | Primary co-stain baseline (29-fold R693Q/WT endpoint FOV cell-count ratio; Failure Mode 3 crowding audit & single-cell OT-CFM) |
| `20250605_P3_Mito` | 2025-06-05 | MitoTracker (DAPI 447, FITC 536 nm) | `B03` / `D03` | 50 (50) | 15,728 | 12,134 | 27,862 | Naturally density-balanced cross-date mitochondrial replication (`OW -0.23 SD, P = 0.010`) |
| `20250605_P4_Lyso` | 2025-06-05 | LysoTracker (DAPI 447, Texas Red 624 nm) | `B04` / `D04` | 50 (50) | 15,245 | 19,918 | 35,163 | Balanced lysosomal replication (`OW +0.07 SD, P = 0.080`, 19-fold smaller than Plate 34) |
| `20250605_P6_JC1` | 2025-06-05 | JC-1 Baseline (DAPI 447, Cy3 593, FITC 536 nm) | `B05` / `D05` | 50 (50) | 21,246 | 15,597 | 36,843 | Baseline $\Delta\Psi_m$: null red J-aggregates (`P = 0.97`) with lower cytoplasmic green monomer loading |
| `20250605_P5_JC1_CCCP` | 2025-06-05 | JC-1 + Acute CCCP (DAPI 447, Cy3 593, FITC 536 nm) | `C02` / `C04` | 50 (50) | 13,290 | 18,123 | 31,413 | Wet-lab uncoupling control (`68,256` cells across P5+P6; confirms $\Delta\Psi_m$-independent monomer uptake/efflux offset) |
| `20250605_P2_TMRM` | 2025-06-05 | TMRM (DAPI 447, Cy3 593 nm) | `B02` / `D02` | 50 (50) | 18,738 | 12,278 | 31,016 | Independent $\Delta\Psi_m$ probe: concordantly null after density matching (`OW P = 0.26`) |
| `20250613_P21_Calcein` | 2025-06-13 | Calcein-AM (DAPI 447, FITC 536 nm) | `B02,B03` / `C02,C03` | 204 (204) | 141,644 | 62,920 | 204,564 | Multi-well (`2+2`) replicate viability loss (`OW -0.46 SD, P = 0.010`, concordant across columns) |
| `20250613_P22_MitoSOX` | 2025-06-13 | MitoSOX Red (DAPI 447, Cy3 593 nm) | `B04,B05` / `C04,C05` | 216 (216) | 111,232 | 61,013 | 172,245 | Diagnosed `~1.15 SD` column-04 vs. column-05 batch offset; disqualified from ROS attribution |
| `20250618_P35_Caspase3` | 2025-06-18 | Cleaved Caspase-3 (DAPI 447, FITC 536 nm) | `B02` / `C02` | 146 (146) | 6,079 | 18,337 | 24,416 | Elevated perinuclear apoptosis signal corroborating Plate 21 Calcein-AM viability loss |
| `20250618_P33_EdU` | 2025-06-18 | EdU Incorporation (DAPI 447, Texas Red 624 nm) | `B02` / `C02` | 158 (158) | 1,364 | 47,320 | 48,684 | Auxiliary S-phase nuclear probe (extranuclear halo sensitive to `50-px` disk background subtraction at 35-fold crowding) |
| **Total (10 plates)** | **3 dates** | **2,486 raw 16-bit MetaSeries TIFFs** | **24 wells** | **1,120 (1,115)** | **345,590** | **299,729** | **645,319** | **All 10 plates achieve `OW max SMD <= 0.0065` on 8D exogenous colony geometry** |

## 2. Archival Distribution (Why Parquets & Raw Images Are Not Committed to GitHub)

1. **De-identified single-cell Parquet tables (`10` files, `~123 MB` combined)**: The extracted per-plate `.parquet` files (`20250618_P34_MitoLyso.parquet` through `20250618_P33_EdU.parquet`) exceed GitHub's recommended repository size budget; they are archived for peer review and will be deposited openly on Zenodo upon publication (`[Zenodo archival DOI to be inserted prior to publication]`). After obtaining the archive, place all ten `.parquet` files inside `data_endogenous_ipsc/raw16_single_cell/` to reproduce all ten-plate conditional density-matching, Gate 4.1, patient OT-CFM, and CCCP analyses directly without re-segmenting raw images.
2. **Raw 16-bit iPSC microscopy image archives (`2,486` uncompressed TIFFs)**: Full-resolution raw 16-bit iPSC microscopy TIFF archives are governed by institutional human genetic resource regulations (not redistributed on GitHub for privacy governance and storage-size compliance) and are available from the corresponding author upon reasonable academic request subject to institutional data-use approval. Aggregate single-cell summary statistics and per-plate conditional density-matching outputs are fully audited in [`../results_synced/phase4_virtual_screen/endogenous_ipsc_gate41_and_cccp_report.json`](../results_synced/phase4_virtual_screen/endogenous_ipsc_gate41_and_cccp_report.json) and [`../paper/tables/TableS6_Endogenous_iPSC_10Plate_Audit_and_Gate41.csv`](../paper/tables/TableS6_Endogenous_iPSC_10Plate_Audit_and_Gate41.csv).

## 3. Ethical Governance & Biological Provenance

- **Cell-line provenance**: No new human participants were recruited and no new biological tissue sampling was performed for this computational study. Previously established homozygous *NLRP7*-R693Q patient-derived iPSCs (`FAHZJUi001-A`, Cai et al. 2026) and non-isogenic healthy-donor WT human iPSCs and archival 16-bit high-content fluorescence microscopy datasets (Wan et al. 2026) were derived from donor tissue obtained under written informed consent in compliance with the Declaration of Helsinki and International Society for Stem Cell Research (ISSCR) guidelines, under protocol approval by the Clinical Research Ethics Committee of The First Affiliated Hospital, Zhejiang University School of Medicine (`[Approval No. and explicit scope covering original derivation and secondary archival reuse to be inserted by authors prior to submission]`):
  - Cai, L. et al. Generation and characterization of human iPSC lines (FAHZJUi001-A and FAHZJUi002-A) from two familial recurrent hydatidiform mole patients carrying homozygous mutation in the *NLRP7* gene. *Hum. Cell* **39**, 34 (2026).
  - Wan, J., Li, T., Cai, L., Zhao, Y. & Qian, J. Artificial intelligence-driven high-content imaging decodes for *NLRP7*-mutant recurrent hydatidiform moles. *iScience* **29**, 115479 (2026).
- **Important experimental scope & SAGER sex disclosure**: Both `FAHZJUi001-A` (derived from a female familial recurrent hydatidiform mole patient) and the non-isogenic healthy-donor WT control line are `46,XX` female human iPSC lines (`n = 1` donor pair) exhibiting differential X-chromosome inactivation erosion (*XIST* `223.38` FPKM in R693Q vs. `35.04` FPKM in WT in paired bulk RNA-seq `GSE309480`), with one well per genotype on eight of ten plates. Independent biological replication within this dataset therefore rests on column-concordant multi-well Plate 21 (`2+2` wells) and cross-date Plate 3, while definitive mechanistic confirmation requires isogenic CRISPR-corrected iPSCs.

## 4. Re-Running Raw 16-Bit Extraction & Conditional Density Auditing Locally

### Step A — Raw 16-Bit Cellpose-SAM Extraction (Requires Local Microscopy Archive)

If you hold a local copy of the archival uncompressed 16-bit MetaSeries TIFF ZIP, run [`../phase4/extract_endogenous_ipsc_raw16.py`](../phase4/extract_endogenous_ipsc_raw16.py) via the `MORPHOFLOW_RAW_HCA_ZIP` environment variable:

```bash
export MORPHOFLOW_RAW_HCA_ZIP=/path/to/raw_hca_microscopy.zip
python phase4/extract_endogenous_ipsc_raw16.py \
  --zip-path "${MORPHOFLOW_RAW_HCA_ZIP}" \
  --out-dir data_endogenous_ipsc/raw16_single_cell \
  --device auto
```

Key extraction invariants enforced programmatically:
- **Segmentation**: Frozen pretrained `Cellpose-SAM` (`cpsam_v2`) applied to raw 16-bit Hoechst/DAPI (`w1`) images.
- **Linear photometry (zero CLAHE)**: Runtime MetaSeries XML channel/wavelength verification (`0.709 µm/px`), `50-px`-radius (`101×101` ellipse, `71.6 µm` diameter) morphological disk-opening background estimation (`cv2.MORPH_OPEN`), and non-overlapping `12-px` extranuclear Euclidean Voronoi perinuclear rings (also storing un-subtracted ring means for sensitivity checks).
- **Pre-QC 10D spatial microenvironment**: Computed across all non-debris segmented nuclei (`area >= 20 px`) prior to QC filtering to prevent selection-induced density bias.
- **Physical QC filters**: Nuclear area `50–4,000 px`, bounding-box border clearance `>= 8 px`, raw DAPI SNR `>= 3.0`, and perinuclear ring area `>= 20 px`.

### Step B — Ten-Plate Conditional Density Matching, Gate 4.1 Stability, Patient OT-CFM & CCCP Control

Once the ten single-cell `.parquet` files are present in `data_endogenous_ipsc/raw16_single_cell/`, run [`../phase4/run_endogenous_ipsc_gate41_and_cccp.py`](../phase4/run_endogenous_ipsc_gate41_and_cccp.py):

```bash
# Full 4-module audit (CPU Modules 1-2 + GPU Modules 3-4)
python phase4/run_endogenous_ipsc_gate41_and_cccp.py \
  --ipsc-parquet-dir data_endogenous_ipsc/raw16_single_cell \
  --storage-root "${MORPHOFLOW_DATA_ROOT:-./data}" \
  --ckpt-dir "${MORPHOFLOW_DATA_ROOT:-./data}/checkpoints/tier2_morphoflow_pre" \
  --phase4-dir "${MORPHOFLOW_DATA_ROOT:-./data}/results/phase4_virtual_screen" \
  --out-json "${MORPHOFLOW_DATA_ROOT:-./data}/results/phase4_virtual_screen/endogenous_ipsc_gate41_and_cccp_report.json" \
  --device cuda --n-boot 1000 --n-sc-cells 1536 --seed 42

# CPU-only Modules 1-2 audit (10-plate conditional density matching + Gate 4.1 rank stability)
python phase4/run_endogenous_ipsc_gate41_and_cccp.py \
  --ipsc-parquet-dir data_endogenous_ipsc/raw16_single_cell \
  --phase4-dir "${MORPHOFLOW_DATA_ROOT:-./data}/results/phase4_virtual_screen" \
  --skip-gpu-modules --n-boot 1000 --seed 42
```

> **Bootstrap resolution note**: Under `--n-boot 1000`, unmatched FOV and 1:1 caliper paired bootstraps run all `1,000` replicates ($P_{\min} = 0.0020$), whereas propensity-refitted overlap-weighting (OW) FOV-cluster bootstraps apply an internal runtime cap of `min(n_boot, 200) = 200` replicates ($P_{\min} = 2/201 = 0.010$).
