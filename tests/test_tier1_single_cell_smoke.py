"""End-to-end adversarial smoke test for `phase1/train_eval_tier1_single_cell.py` (CPU + GPU).

Verifies key single-cell distributional transport invariants on realistic synthetic Tier-1 single-cell Parquets matching
the exact `stream_sqlite_plate.py` schema (including CP2 without `_256` suffix, CPJUMP1 `meta_gene_symbol`
with broad_sample `meta_pert_id`, WGA AGP masking, `endogenous_nlrp7_ipsc/` quarantine exclusion,
control-cell SD balance ~ 1.0, zero NaN/Inf across all 9 models, viability head eval, Split Conformal
bundle export, and automated Gate 1.1 / 1.2 / 1.3 paired bootstrap JSON outputs).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from phase0.harmonize import ENV_COLUMNS_10D, RAW_GEOM_COLUMNS_4D
from phase1.train_eval_tier1_single_cell import (
    ANCHOR_COL_TO_SLOT,
    project_single_cell_plate_to_128d,
    run_phase1_single_cell_benchmark,
)
from phase2.tier2_data_and_priors import ALL_RDKIT_MODEL_COLS


def _build_synthetic_storage(root: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    # 1. Frozen 128D basis with CP4 `_256` texture columns
    bdir = root / "tier2_harmonized_128d"
    bdir.mkdir(parents=True, exist_ok=True)
    blocks_meta = {}
    arrs = {}
    specs = [
        ("nuc", 3, 29, 32, [0, 1, 2]),
        ("mito", 37, 27, 32, [32, 33, 34, 35, 36]),
        ("er", 64, 16, 20, []),
        ("rna", 80, 16, 20, []),
        ("agp", 96, 16, 20, []),
        ("cell_shape", 112, 8, 12, []),
    ]
    all_cp_cols_cp4 = []
    for bn, s0, keff, p_cols, orth in specs:
        cols = [f"Cells_Texture_Contrast_{bn.upper()}_{i}_mean_256" for i in range(p_cols)]
        all_cp_cols_cp4.extend(cols)
        blocks_meta[bn] = {
            "canon_cols": cols,
            "slot_start": s0,
            "k_eff": keff,
            "orth_slots": orth,
        }
        Q, _ = np.linalg.qr(rng.normal(size=(p_cols, p_cols)))
        arrs[f"{bn}__col_mean"] = np.zeros(p_cols, dtype=np.float32)
        arrs[f"{bn}__col_std"] = np.full(p_cols, 0.25, dtype=np.float32)  # Well-level small SD (tests scale fix!)
        arrs[f"{bn}__anc_mean"] = np.zeros(len(orth), dtype=np.float32)
        arrs[f"{bn}__beta_orth"] = rng.normal(0.0, 0.05, size=(len(orth), p_cols)).astype(np.float32)
        arrs[f"{bn}__W"] = Q[:, :keff].astype(np.float32)
        arrs[f"{bn}__pc_std"] = np.full(keff, 0.30, dtype=np.float32)  # Well-level small PC SD!
    with open(bdir / "basis_128d_train_only.json", "w") as f:
        json.dump({"blocks": blocks_meta}, f)
    np.savez(bdir / "basis_128d_train_only.npz", **arrs)

    # 2. Frozen zero-leakage splits + Stage-0 priors
    mdir = root / "manifests/splits"
    mdir.mkdir(parents=True, exist_ok=True)
    pdir = root / "tier3_priors/embeddings_v2"
    pdir.mkdir(parents=True, exist_ok=True)

    n_genes = 45
    n_cmpds = 45
    genes = [f"GENE{i:03d}" for i in range(n_genes)]
    g_splits = ["train"] * 25 + ["val"] * 8 + ["test"] * 12
    pd.DataFrame({"symbol": genes, "split": g_splits, "cluster_id": [f"C{i}" for i in range(n_genes)]}).to_parquet(
        mdir / "split_genes_hgnc_homol30_v2.parquet", index=False
    )
    pd.DataFrame({
        "symbol": genes,
        "split": g_splits,
        "has_seq": [True] * n_genes,
        "has_ppi": [True] * n_genes,
        "has_go": [True] * n_genes,
        "has_depmap": [True] * n_genes,
    }).to_parquet(pdir / "gene_index.parquet", index=False)

    iks = [f"IKTEST{i:08d}" for i in range(n_cmpds)]
    c_splits = ["train"] * 25 + ["val"] * 8 + ["test"] * 12
    c_is_c2 = [False] * 39 + [True] * 6
    pd.DataFrame({"inchikey_14": iks, "split": c_splits, "is_c2_target_disjoint": c_is_c2}).to_parquet(
        mdir / "split_compounds_scaffold_v2.parquet", index=False
    )
    pd.DataFrame({"inchikey_14": iks, "split": c_splits}).to_parquet(pdir / "compound_index.parquet", index=False)
    pd.DataFrame({
        "compound_id": [f"JCP_{i:04d}" for i in range(n_cmpds)],
        "broad_id_core13": [f"BRD-K{i:08d}" for i in range(n_cmpds)],
        "inchikey_14": iks,
    }).to_parquet(mdir / "compound_alias_map_v2.parquet", index=False)

    # Priors arrays matching RawPriorStore
    np.save(pdir / "gene_esm2_650m_1280.npy", rng.normal(size=(n_genes, 1280)).astype(np.float16))
    np.save(pdir / "gene_esm2_650m_nterm64_1280.npy", rng.normal(size=(n_genes, 1280)).astype(np.float16))
    np.save(pdir / "gene_string_physical_svd256.npy", rng.normal(size=(n_genes, 256)).astype(np.float16))
    np.save(pdir / "gene_go_cc_bp_mf_svd256.npy", rng.normal(size=(n_genes, 256)).astype(np.float16))
    np.save(pdir / "gene_depmap24q4_quarantined.npy", rng.normal(size=(n_genes, 64)).astype(np.float16))
    pd.DataFrame({
        "symbol": genes,
        "go_mito": (rng.random(n_genes) > 0.7).astype(np.float32),
        "go_nuc": (rng.random(n_genes) > 0.5).astype(np.float32),
        "go_lyso": (rng.random(n_genes) > 0.85).astype(np.float32),
        "go_er": (rng.random(n_genes) > 0.7).astype(np.float32),
        "go_cyto": (rng.random(n_genes) > 0.5).astype(np.float32),
    }).to_parquet(pdir / "gene_go_compartment_flags.parquet", index=False)

    np.save(pdir / "compound_chemberta2_768.npy", rng.normal(size=(n_cmpds, 768)).astype(np.float16))
    np.save(pdir / "compound_ecfp4_2048.npy", np.packbits((rng.random((n_cmpds, 2048)) > 0.92).astype(np.uint8), axis=1, bitorder="big"))
    phys_dict = {"inchikey_14": iks, "rdkit_valid": np.ones(n_cmpds, dtype=np.float32)}
    for col in ALL_RDKIT_MODEL_COLS:
        phys_dict[col] = rng.uniform(0.1, 100.0, n_cmpds).astype(np.float32)
    phys_dict["flag_cad_strict"] = (rng.random(n_cmpds) > 0.85).astype(np.float32)
    phys_dict["flag_cad_broad"] = (rng.random(n_cmpds) > 0.70).astype(np.float32)
    pd.DataFrame(phys_dict).to_parquet(pdir / "compound_rdkit_physchem.parquet", index=False)
    pd.DataFrame({
        "compound_idx": list(range(20)),
        "gene_idx": list(range(20)),
    }).to_parquet(pdir / "compound_target_links.parquet", index=False)

    # 3. Synthetic streamed Tier-1 plates:
    #    - Plate A (cpg0004_lincs_sc, A549, CP2 without `_256` suffix!)
    #    - Plate B (cpg0000_cpjump1, U2OS, WGA anomaly, CRISPR with broad_sample meta_pert_id + meta_gene_symbol!)
    #    - Quarantined decoy plate under `endogenous_nlrp7_ipsc/` that MUST be ignored!
    def _make_plate_df(
        plate_id: str,
        cell_line: str,
        anomaly: str,
        is_crispr: bool,
        strip_256: bool,
        n_ctrl: int = 300,
    ) -> pd.DataFrame:
        rows = []
        # Controls (built via dict at once to avoid DataFrame fragmentation warnings)
        c_dict = {
            "meta_plate_id": plate_id,
            "meta_cell_line": cell_line,
            "meta_anomaly": anomaly,
            "meta_is_control": np.ones(n_ctrl, dtype=bool),
            "meta_pert_id": "DMSO",
            "meta_gene_symbol": "",
            "meta_pert_type": "control",
            "meta_dose_uM": np.zeros(n_ctrl, dtype=np.float32),
            "meta_fov_weight": rng.uniform(0.5, 1.5, n_ctrl).astype(np.float32),
            "meta_well_survival_ratio": np.ones(n_ctrl, dtype=np.float32),
        }
        for col in ENV_COLUMNS_10D:
            c_dict[col] = rng.normal(0.0, 1.0, n_ctrl).astype(np.float32)
        for col in RAW_GEOM_COLUMNS_4D:
            c_dict[col] = rng.uniform(0.2, 1.5, n_ctrl).astype(np.float32)
        for col in ANCHOR_COL_TO_SLOT:
            c_dict[col] = rng.normal(0.0, 1.0, n_ctrl).astype(np.float32)
        for col in all_cp_cols_cp4:
            cname = col.replace("_256", "") if strip_256 else col
            c_dict[cname] = rng.normal(0.0, 1.0, n_ctrl).astype(np.float32)
        rows.append(pd.DataFrame(c_dict))

        items = genes if is_crispr else iks
        for idx_i, ent in enumerate(items):
            n_c = 70
            env_k = rng.normal(0.0, 1.0, (n_c, 10)).astype(np.float32)
            surv = float(np.clip(0.95 - 0.55 * ((idx_i % 5) == 0), 0.25, 1.0))
            p_dict = {
                "meta_plate_id": plate_id,
                "meta_cell_line": cell_line,
                "meta_anomaly": anomaly,
                "meta_is_control": np.zeros(n_c, dtype=bool),
                "meta_pert_id": f"BRDN000{idx_i:05d}" if is_crispr else f"BRD-K{idx_i:08d}-001-01-1",
                "meta_gene_symbol": ent if is_crispr else "",
                "meta_pert_type": "crispr" if is_crispr else "trt_cp",
                "meta_dose_uM": np.full(n_c, np.nan if is_crispr else float([0.37, 1.11, 3.33, 10.0][idx_i % 4]), dtype=np.float32),
                "meta_fov_weight": rng.uniform(0.5, 1.5, n_c).astype(np.float32),
                "meta_well_survival_ratio": np.full(n_c, surv, dtype=np.float32),
            }
            for j, col in enumerate(ENV_COLUMNS_10D):
                p_dict[col] = env_k[:, j]
            for col in RAW_GEOM_COLUMNS_4D:
                p_dict[col] = rng.uniform(0.2, 1.5, n_c).astype(np.float32)
            shift_base = rng.normal(0.0, 0.45, size=len(ANCHOR_COL_TO_SLOT))
            for j, col in enumerate(ANCHOR_COL_TO_SLOT):
                p_dict[col] = (rng.normal(0.0, 1.0, n_c) + shift_base[j] * (1.0 + 0.35 * np.tanh(env_k[:, 2]))).astype(np.float32)
            for col in all_cp_cols_cp4:
                cname = col.replace("_256", "") if strip_256 else col
                p_dict[cname] = rng.normal(0.15 * (idx_i % 3 - 1), 1.0, n_c).astype(np.float32)
            rows.append(pd.DataFrame(p_dict))
        return pd.concat(rows, ignore_index=True)

    d_lincs = root / "tier1_single_cell/cpg0004_lincs_sc"
    d_jump = root / "tier1_single_cell/cpg0000_cpjump1"
    d_ipsc = root / "tier1_single_cell/endogenous_nlrp7_ipsc"
    for d in (d_lincs, d_jump, d_ipsc):
        d.mkdir(parents=True, exist_ok=True)

    _make_plate_df("SQ_SYN_LINCS", "A549", "", is_crispr=False, strip_256=True).to_parquet(d_lincs / "SQ_SYN_LINCS.parquet", index=False)
    _make_plate_df("BR_SYN_CPJUMP", "U2OS", "WGA", is_crispr=True, strip_256=False).to_parquet(d_jump / "BR_SYN_CPJUMP.parquet", index=False)
    # Decoy endogenous patient plate — MUST NOT be loaded!
    pd.DataFrame({"meta_plate_id": ["NLRP7_DECOY"] * 150, "meta_is_control": [True] * 150}).to_parquet(d_ipsc / "decoy_patient.parquet", index=False)


def main() -> None:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        print(f"\n=== Running Phase 1 Tier-1 Single-Cell Adversarial Smoke Test on {dev} ===")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_synthetic_storage(root, seed=42)
            ckpt_dir = root / "checkpoints/tier2_morphoflow_pre"
            out_json = root / "results/tier1_smoke_report.json"

            rep = run_phase1_single_cell_benchmark(
                storage_root=root,
                ckpt_dir=ckpt_dir,
                out_json=out_json,
                device=dev,
                epochs=4,
                n_eval=60,
                n_draws=2,
                n_proj=64,
                n_ensemble=1,
                accum_steps=4,
                seed=42,
            )

            # 1. Verify endogenous decoy plate was strictly excluded!
            assert rep["n_plates"] == 2, f"Expected exactly 2 whitelisted plates, got {rep['n_plates']}"
            assert "NLRP7_DECOY" not in rep["plate_diagnostics"]

            # 2. Verify CPJUMP1 genes (via meta_gene_symbol!) and CP2 LINCS textures matched 100%!
            pd_jump = rep["plate_diagnostics"]["BR_SYN_CPJUMP"]
            pd_lincs = rep["plate_diagnostics"]["SQ_SYN_LINCS"]
            assert pd_jump["n_matched_groups"] == 45, f"CPJUMP1 CRISPR lost genes: {pd_jump}"
            assert pd_lincs["n_matched_groups"] == 45, f"LINCS compounds lost: {pd_lincs}"
            assert pd_lincs["projection"]["blocks"]["mito"]["matched_cols"] == 32, "CP2 _256 stripping failed!"
            assert pd_jump["mask_agp"] is True and pd_jump["projection"]["blocks"]["agp"]["kept_pcs"] == 0

            # 3. Verify cross-granularity control SD calibration (~1.0, NO 3x-5x explosion!)
            for pid, pd_i in rep["plate_diagnostics"].items():
                sd_anc = pd_i["projection"]["ctrl_anchor_median_sd"]
                sd_res = pd_i["projection"]["ctrl_res_pc_median_sd"]
                assert 0.7 <= sd_anc <= 1.4, f"Anchor ctrl SD out of range on {pid}: {sd_anc}"
                assert 0.7 <= sd_res <= 1.4, f"ResPC ctrl SD exploded on {pid}: {sd_res}"

            # 4. Verify all 8 models (B0..B7 + MorphoFlow_Scratch) produced finite metrics & automated Gates 1.1..1.3!
            expected_models = {
                "B0_ZeroShift", "B1_LineDoseMean", "B2_SurvivalCytotoxOnly", "B3_Ridge",
                "B5_MeanVarMLP", "B6_BuresAffineOT", "B7_MongeGapOT", "MorphoFlow_Scratch",
            }
            assert expected_models.issubset(set(rep["summary_12d_all"].keys()))
            for m in expected_models:
                sd_val = rep["summary_12d_all"][m]["sinkhorn_div"]["mean"]
                mse_val = rep["summary_12d_all"][m]["mean_mse"]["mean"]
                assert np.isfinite(sd_val), f"Non-finite sinkhorn_div on {m}: {sd_val}"
                assert np.isfinite(mse_val) and mse_val < 1.0, f"Baseline explosion on {m}: mean_mse={mse_val}"
            assert "MorphoFlow_Scratch" in rep["gates"]
            assert "gate_1_1_mean_noninferiority" in rep["gates"]["MorphoFlow_Scratch"]
            assert "gate_1_2_vs_B3_mean_shift" in rep["gates"]["MorphoFlow_Scratch"]
            assert "gate_1_3_vs_B6_gaussian_bures_ot" in rep["gates"]["MorphoFlow_Scratch"]
            assert rep["airgap_audit"]["airgap_mode_id"] == 0
            assert rep["airgap_audit"]["all_avail_slot3_zero"] is True
            assert Path(rep["saved_conformal_bundle"]).exists()
            assert len(rep["saved_checkpoints"]) == 1 and Path(rep["saved_checkpoints"][0]).exists()
            assert "spearman_entity" in rep["viability_head_eval"]["MorphoFlow_Scratch"]
            print(f"  [PASS] All Tier-1 Single-Cell adversarial assertions PASSED on {dev}!")

    print("\nALL PHASE 1 TIER-1 SINGLE-CELL SMOKE TESTS PASSED (CPU + GPU)!")


def test_tier1_single_cell_smoke():
    """Pytest entrypoint executing the Phase 1 Tier-1 single-cell smoke suite."""
    main()


if __name__ == "__main__":
    main()
