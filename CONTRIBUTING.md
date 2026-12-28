# Contributing to MorphoFlow-Pre

We welcome bug reports, reproducibility checks, documentation improvements, and method extensions from the computational biology and machine learning communities. Because **MorphoFlow-Pre** underpins a peer-reviewed scientific manuscript with strict anti-leakage and observability guarantees, all contributions must adhere to the technical and scientific standards below.

## 1. Reporting Issues & Scientific Questions

Before opening an issue, please check existing issues and consult [README.md](README.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

- **Bug reports**: Include your operating system, Python and PyTorch versions, exact command executed, full stack trace, and a minimal self-contained reproducer.
- **Reproducibility or methodological questions**: Cite the relevant pipeline phase (`phase0`–`phase4`), script path, and synced result artifact in `results_synced/` or [paper/tables/supplementary_tables_summary.md](paper/tables/supplementary_tables_summary.md).
- **Security or data-governance reports**: Do **not** open a public issue; follow the private disclosure channel in [SECURITY.md](SECURITY.md).

## 2. Pull Request Workflow

1. Fork the repository and create a descriptive feature branch from `main` (for example, `fix/conformal-edge-case` or `docs/clarify-phase2-flags`).
2. Keep pull requests focused, atomic, and well-documented.
3. Add or update unit tests covering any bug fix or new capability.
4. Run the offline verification suite locally before submitting:
   ```bash
   pytest -v tests/test_cpu_reproducibility.py
   pytest -v tests/test_phase0_smoke.py tests/test_phase1_models_smoke.py tests/test_phase4_screen_smoke.py tests/test_prior_extraction_smoke.py tests/test_tier1_single_cell_smoke.py
   python examples/verify_synced_results.py
   python examples/quick_cpu_demo.py
   ```
5. If you modify data-handling or model modules and have `$MORPHOFLOW_DATA_ROOT` populated locally, also run:
   ```bash
   python tests/test_anti_leakage_audit.py
   ```

## 3. Non-Negotiable Scientific Invariants

Contributions to core modeling, data ingestion, or evaluation scripts **must preserve** all four methodological invariants audited by [tests/test_anti_leakage_audit.py](tests/test_anti_leakage_audit.py):

1. **Strict L1000 Transcriptomic Air Gap**: `MorphoFlow-Pre` (`allow_rna_slot=False`, `airgap_mode_id=0`) instantiates only three pre-perturbation prior slots (`chem_struct`/sequence, static STRING/GO pathways, and quarantined DepMap 24Q4 Chronos). No training, harmonization, conformal, or morphology-screening module may import or read files under `airgapped_eval_only/` (`L1000` or `GSE309480`).
2. **Runtime Lysosomal Observability Mask (`Lyso = NaN`)**: Reserved lysosomal indices `124–127` (Python slice `[124:128]`, `UNMODELED_LYSO_INDICES`) must remain `NaN` with observability mask `0` and zero backpropagation gradient across all public five-channel Cell Painting cohorts and Stage-A screening outputs.
3. **Zero-Leakage Entity Partitioning & DepMap Quarantine**: Compounds (`118,070` standardized `InChIKey_14`) remain disjoint across splits by Bemis–Murcko scaffolds, genes (`19,299` protein-coding HGNC symbols) remain disjoint across `6,968` curated HGNC paralog/complex gene groups (`hgnc_gene_group_v1`), and DepMap Chronos priors exclude all benchmark cancer lines (`A549`, `ES2`, `HCC44`, `U2OS`, and HeLa subclones) with verified `HUVEC` absence.
4. **No Private Paths or Raw Patient Data**: Never commit absolute local filesystem paths, credentials, large binary checkpoints (`.pt`, `.joblib`), or raw patient microscopy images (`.tif`, `.zip`) into Git history.

## 4. Code Style & Licensing

- Target **Python `>=3.10`** with explicit type annotations (`from __future__ import annotations`) and deterministic random seeding.
- Format code cleanly following PEP 8 (`<= 120` character line width, sorted imports, clear docstrings).
- By submitting a pull request, you agree that your contribution is licensed under the repository's [MIT License](LICENSE).
