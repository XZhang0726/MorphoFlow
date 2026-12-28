# Security Policy

## Scope & Data Governance Posture

**MorphoFlow-Pre** is an open-source research codebase for air-gapped multimodal morphological flow matching and reproducible benchmarking. This repository contains strictly:

- Source code, configuration manifests (`configs/`), and automated verification tests (`tests/`).
- Aggregate, anonymized benchmark summaries (`results_synced/`), publication table exports (`paper/tables/`), and the overview schematic (`docs/Fig1_MorphoFlow_Overview.png`).
- XML optical-calibration and QC-count metadata for archival microscopy extraction (`data_endogenous_ipsc/raw16_single_cell/extraction_summary.json`).

This repository contains **zero credentials, API tokens, private server hostnames, or patient-identifiable raw microscopy or sequencing files**.

## Supported Versions

Security and reproducibility fixes are maintained on the current release branch:

| Version / Branch | Supported |
|---|---|
| `1.0.x` / `main` | Yes |

## Reporting a Vulnerability or Data-Governance Concern

If you discover a security vulnerability in the codebase, a dependency supply-chain issue, a checkpoint integrity concern, or any potential data-privacy/governance issue, please report it **privately** rather than opening a public GitHub issue.

Please submit a private report via GitHub Security Advisories (`Security -> Report a vulnerability`) or contact the corresponding author listed in the accompanying manuscript (Xiao Zhang, Zhejiang Chinese Medical University; `[corresponding author email to be inserted]`).

Please include a concise description of the issue, affected file path(s) or artifact checksum(s), and reproduction steps. We aim to acknowledge receipt within **5 business days** and coordinate a timely fix and public advisory where warranted.

## Safe Handling of External Artifacts & Checkpoints

When downloading archived model checkpoints (`.pt`), feature projectors (`.joblib`), or Parquet datasets from external archival repositories (Zenodo or public S3/Hugging Face mirrors):

1. Verify published SHA-256 checksums before loading artifacts.
2. Prefer `torch.load(..., map_location=..., weights_only=True)` for pure tensor state dictionaries whenever PyTorch compatibility allows, and load pickled scikit-learn/joblib objects strictly from trusted archival releases.
3. Never commit downloaded credentials (`~/.aws/credentials`, Hugging Face tokens) or local data directories into Git.
