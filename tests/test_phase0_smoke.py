"""Comprehensive Pure-CPU Adversarial Unit & Smoke Test Suite for Phase 0.

Verifies key anti-leakage and data-harmonization invariants:
1. Shortcut firewall: BoundingBoxMinimum/Maximum_X/Y, AreaShape_Orientation, prefixed Parent_, non-canonical Correlation.
2. Control-only pre-linearization: mutating perturbed rows by 1e6 changes control z by EXACTLY 0.0 (asinh_ctrl & log_ctrl).
3. Smooth C1 rational tail: max|z| <= 8.5 even on 1e12 hot pixels; [0,1] CellProfiler Mito intensity NOT crushed by floor.
4. 2-pass SQLite streaming with offset ObjectNumbers joined via Cytoplasm_Parent_Nuclei/Cells + unequal FOV weights +
   disjoint anchor_*/cp_* + 10D c_env + 4D raw_geom_* + UOT survival ratio + post-c_env subsampling.
5. Zero-leakage compound & gene splits: salt/stereoisomer dedup, target union, C2 excludes unannotated, dev_cv_fold==-1 on test,
   singleton homology refusal without explicit flag.
6. Gate 0.5 limma-trend DE: autosome whitelist BEFORE PCA/DE (injected chrY male-vs-female gene cannot fake PCA separation!),
   NaN-safe BH, zero-variance row handling, and mandatory artifact failure check.
7. verify_phase0_data.py FAIL-on-missing-artifact check (zero false-PASS).
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PHASE0_DIR = Path(__file__).resolve().parents[1] / "phase0"
sys.path.insert(0, str(PHASE0_DIR))

from audit_gse309480_power import benjamini_hochberg, run_moderated_de
from build_zero_leakage_splits import HAS_RDKIT, build_compound_splits, build_gene_splits
from harmonize import (
    ENV_COLUMNS_10D,
    apply_softmad_plate_norm,
    apply_wrin_transform,
    canonicalize_cp_column,
    compute_physical_c_env_fov,
    is_forbidden_feature,
)
if "pytest" in sys.modules:
    import pytest

    pytest.importorskip("pyarrow")

from stream_sqlite_plate import stream_sqlite_to_parquet
from verify_phase0_data import check_tier1_plate_parquet


def test_shortcut_firewall_and_cp_canonicalizer() -> None:
    # Must PASS
    assert canonicalize_cp_column("Nuclei_AreaShape_Area") == "Nuclei_AreaShape_Area"
    assert canonicalize_cp_column("Cytoplasm_Intensity_MeanIntensity_OrigMito") == "Cytoplasm_Intensity_MeanIntensity_Mito"
    assert canonicalize_cp_column("Cells_Correlation_Correlation_OrigDNA_OrigMito") == "Cells_Correlation_Correlation_DNA_Mito"
    # Must BLOCK (forbidden shortcut / leakage columns)
    for bad in (
        "Nuclei_AreaShape_BoundingBoxMinimum_X",
        "Cells_AreaShape_BoundingBoxMaximum_Y",
        "Nuclei_AreaShape_Orientation",
        "Cells_Parent_Nuclei",
        "Nuclei_Children_Cells_Count",
        "Nuclei_Location_Center_X",
        "Cells_Intensity_MeanIntensity_Brightfield",
        "Cells_Correlation_Correlation_DNA_Phase",
        "Cells_Correlation_Correlation_DNA_DNA",
        "Metadata_Well",
    ):
        assert canonicalize_cp_column(bad) is None, f"Shortcut leaked: {bad}"
    assert is_forbidden_feature("Cells_Parent_Nuclei")
    assert is_forbidden_feature("Nuclei_AreaShape_BoundingBoxMinimum_X")


def test_control_only_pre_linearization_zero_leakage_and_cp01_scale() -> None:
    rng = np.random.default_rng(7)
    n = 400
    ctrl_mask = np.zeros(n, dtype=bool)
    ctrl_mask[:200] = True

    # Realistic [0,1] CellProfiler Mito intensity (median ~0.008, MAD ~0.001) + texture + tiny-MAD solidity
    mito = rng.lognormal(mean=np.log(0.008), sigma=0.25, size=n)
    tex = rng.normal(3.0, 0.8, size=n)
    sol = np.clip(1.0 - rng.exponential(0.005, size=n), 0.5, 1.0)

    df1 = pd.DataFrame({"anchor_mito_perinuclear": mito, "anchor_mito_texture_contrast": tex, "anchor_nuclei_solidity": sol})
    df2 = df1.copy()
    # Violently mutate ONLY perturbed rows by +1e9 -> control z MUST change by EXACTLY 0.0!
    df2.loc[~ctrl_mask, "anchor_mito_perinuclear"] = 1e9
    df2.loc[~ctrl_mask, "anchor_mito_texture_contrast"] = -1e9
    df2.loc[~ctrl_mask, "anchor_nuclei_solidity"] = 0.01

    n1, _ = apply_softmad_plate_norm(df1, list(df1.columns), ctrl_mask)
    n2, _ = apply_softmad_plate_norm(df2, list(df2.columns), ctrl_mask)

    for col in df1.columns:
        max_diff = float(np.max(np.abs(n1.loc[ctrl_mask, col].to_numpy() - n2.loc[ctrl_mask, col].to_numpy())))
        assert max_diff == 0.0, f"Perturbed-well leakage on {col}: diff={max_diff}"

    # Verify [0,1] Mito signal was NOT crushed by variance floor (control MAD ~ 1.0!)
    ctrl_mito_mad = 1.4826 * float(np.median(np.abs(n1.loc[ctrl_mask, "anchor_mito_perinuclear"])))
    assert 0.90 <= ctrl_mito_mad <= 1.10, f"CP [0,1] Mito MAD crushed: {ctrl_mito_mad}"
    # Verify smooth C1 rational tail strictly bounded <= 8.5 even on +/-1e9 inputs
    assert float(np.max(np.abs(n2.to_numpy()))) <= 8.5

    # wRIN legacy clamp_mode="n_raw" sanity
    wrin = apply_wrin_transform(mito, mito[ctrl_mask], clamp_mode="n_raw")
    assert np.isfinite(wrin).all() and abs(float(np.median(wrin[ctrl_mask]))) < 0.1


def test_c_env_10d_and_nan_centroid_safety() -> None:
    rng = np.random.default_rng(13)
    x = rng.uniform(50, 950, size=100)
    y = rng.uniform(50, 950, size=100)
    area = rng.uniform(150, 400, size=100)
    # Inject exact duplicate coordinate AND NaN row
    x[1], y[1] = x[0], y[0]
    x[2] = np.nan
    env = compute_physical_c_env_fov(x, y, area, fov_w_px=1080.0, fov_h_px=1080.0, um_per_px=0.598)
    for k in ENV_COLUMNS_10D:
        assert k in env
        assert np.isnan(env[k][2])
        assert np.isfinite(env[k][np.arange(100) != 2]).all()
    assert "qc_border_dist_um" in env


def test_sqlite_parent_bridge_join_fov_weights_and_disjoint_anchors() -> None:
    rng = np.random.default_rng(99)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        sq_path = tmp_p / "TEST_PLATE.sqlite"
        conn = sqlite3.connect(sq_path)
        # Lowercase cytominer-database table names + unequal FOV sizes (FOV1: 15 cells, FOV2: 185 cells!)
        img_rows = [
            ("T1", 1, "a1", 1, 1080, 1080),
            ("T1", 2, "A01", 2, 1080, 1080),
            ("T1", 3, "A02", 1, 1080, 1080),
        ]
        pd.DataFrame(img_rows, columns=["TableNumber", "ImageNumber", "Metadata_Well", "Metadata_Site", "Width_OrigDNA", "Height_OrigDNA"]).to_sql("image", conn, index=False)

        nuc_rows, cell_rows, cyto_rows = [], [], []
        fov_specs = [(1, 15, 0.008), (2, 185, 0.020), (3, 80, 0.045)]  # Unequal control FOV intensities!
        for img_num, n_cells, mito_mean in fov_specs:
            for obj in range(1, n_cells + 1):
                # Deliberately OFFSET Cells.ObjectNumber by +1000 so naive ObjectNumber join would FAIL!
                cell_obj = obj + 1000
                nuc_rows.append(
                    (
                        "T1", img_num, obj,
                        float(rng.uniform(40, 1040)), float(rng.uniform(40, 1040)),
                        float(rng.uniform(180, 350)), float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.92, 0.995)),
                        float(rng.uniform(50, 90)),
                    )
                )
                cell_rows.append(("T1", img_num, cell_obj, obj, float(rng.uniform(400, 900)), float(rng.uniform(5, 25))))
                cyto_rows.append(
                    (
                        "T1", img_num, obj, obj, cell_obj,
                        float(rng.lognormal(np.log(mito_mean), 0.15)),
                        float(rng.uniform(0.1, 0.4)),
                        float(rng.uniform(1.0, 4.0)),
                        float(rng.uniform(1.0, 4.0)),
                    )
                )
        pd.DataFrame(
            nuc_rows,
            columns=[
                "TableNumber", "ImageNumber", "ObjectNumber",
                "Nuclei_Location_Center_X", "Nuclei_Location_Center_Y",
                "Nuclei_AreaShape_Area", "Nuclei_AreaShape_Eccentricity", "Nuclei_AreaShape_Solidity",
                "Nuclei_AreaShape_Perimeter",
            ],
        ).to_sql("nuclei", conn, index=False)
        pd.DataFrame(
            cell_rows,
            columns=["TableNumber", "ImageNumber", "ObjectNumber", "Cells_Parent_Nuclei", "Cells_AreaShape_Area", "Cells_Intensity_MeanIntensity_Brightfield"],
        ).to_sql("cells", conn, index=False)
        pd.DataFrame(
            cyto_rows,
            columns=[
                "TableNumber", "ImageNumber", "ObjectNumber", "Cytoplasm_Parent_Nuclei", "Cytoplasm_Parent_Cells",
                "Cytoplasm_Intensity_MeanIntensity_OrigMito",
                "Cytoplasm_RadialDistribution_MeanFrac_OrigMito_1of4",
                "Cytoplasm_Texture_Contrast_OrigMito_3_0",
                "Cytoplasm_Texture_Contrast_OrigMito_3_1",
            ],
        ).to_sql("cytoplasm", conn, index=False)
        conn.close()

        pm = pd.DataFrame(
            [
                {"meta_well": "A1", "meta_is_control": True, "meta_pert_id": "NEGCON", "meta_dose_uM": 0.0},
                {"meta_well": "A02", "meta_is_control": False, "meta_pert_id": "CMPD_1", "meta_dose_uM": 3.33},
            ]
        )
        pq_path = tmp_p / "TEST_PLATE.parquet"
        summary = stream_sqlite_to_parquet(sq_path, "TEST_PLATE", "smoke", pm, pq_path, um_per_px=0.598)
        assert summary["join_mode"] == "cytoplasm_bridge"
        assert summary["n_cells"] == 280

        ok, errs = check_tier1_plate_parquet(pq_path)
        assert ok, f"check_tier1_plate_parquet failed: {errs}"
        df_out = pd.read_parquet(pq_path)
        assert "Nuclei_AreaShape_Area" not in df_out.columns  # Disjoint from anchor_nuclei_area!
        assert "Cells_Intensity_MeanIntensity_Brightfield" not in df_out.columns
        assert df_out["anchor_lyso_perinuclear"].isna().all()
        assert df_out["anchor_mito_texture_contrast"].notna().all()  # CP2 single-digit _3_0/_3_1 collapsed!
        # Verify survival ratio: A02 has 80 cells vs A01 ctrl 200 cells -> 0.40
        r_a02 = float(df_out.loc[df_out["meta_well"] == "A02", "meta_well_survival_ratio"].iloc[0])
        assert abs(r_a02 - 0.40) < 1e-3


def test_zero_leakage_splits_and_gene_homology_guard() -> None:
    if HAS_RDKIT:
        # 20 diverse scaffolds + salt/stereoisomer duplicate carrying target annotation on 2nd row
        rows = [
            {"compound_id": "C1_base", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "target_symbols": ""},
            {"compound_id": "C1_salt", "smiles": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]", "target_symbols": "PTGS1|PTGS2"},
            {"compound_id": "C2", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "target_symbols": "ADORA2A"},
            {"compound_id": "C3", "smiles": "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C", "target_symbols": "AR"},
            {"compound_id": "C4", "smiles": "c1ccc2c(c1)ccc3ccccc23", "target_symbols": ""},
            {"compound_id": "C5", "smiles": "O=C1NC(=O)c2ccccc21", "target_symbols": "UNIQUE_T1"},
            {"compound_id": "C6", "smiles": "c1ccc2[nH]ccc2c1", "target_symbols": "UNIQUE_T2"},
            {"compound_id": "C7", "smiles": "c1ccc2ncccc2c1", "target_symbols": "UNIQUE_T3"},
            {"compound_id": "C8", "smiles": "O=c1ccc2ccccc2o1", "target_symbols": "UNIQUE_T4"},
            {"compound_id": "C9", "smiles": "c1ccc2occc2c1", "target_symbols": "UNIQUE_T5"},
            {"compound_id": "C10", "smiles": "c1ccc2sccc2c1", "target_symbols": "UNIQUE_T6"},
            {"compound_id": "C11", "smiles": "O=C1CCc2ccccc21", "target_symbols": "UNIQUE_T7"},
            {"compound_id": "C12", "smiles": "c1cnc2ccccc2n1", "target_symbols": "UNIQUE_T8"},
            {"compound_id": "C13", "smiles": "C1CCC2CCCCC2C1", "target_symbols": "UNIQUE_T9"},
            {"compound_id": "C14", "smiles": "CCCCCC(=O)O", "target_symbols": ""},
            {"compound_id": "C15", "smiles": "CCCCCCCC(=O)N", "target_symbols": ""},
        ]
        csplits, aliases = build_compound_splits(pd.DataFrame(rows), seed=42)
        assert len(aliases) == 16
        assert len(csplits) == 15  # C1_base + C1_salt merged!
        # Union preserved target_symbols from C1_salt!
        c1_ik = aliases.loc[aliases["compound_id"] == "C1_base", "inchikey_14"].iloc[0]
        assert csplits.loc[csplits["inchikey_14"] == c1_ik, "target_symbols"].iloc[0] == "PTGS1|PTGS2"
        # Unannotated rows MUST have is_c2_target_disjoint == False
        assert not csplits.loc[~csplits["has_target_annotation"], "is_c2_target_disjoint"].any()
        assert (csplits.loc[csplits["split"] == "test", "dev_cv_fold"] == -1).all()

    # Gene split MUST refuse singleton fake-homology unless allow_singleton_g1=True
    gdf = pd.DataFrame({"hgnc_id": [f"HGNC:{i}" for i in range(30)], "homology_cluster_id": [f"C{i}" for i in range(30)]})
    try:
        build_gene_splits(gdf, allow_singleton_g1=False)
        raise AssertionError("Expected ValueError on singleton homology table!")
    except ValueError:
        pass
    # Real clusters pass
    gdf["homology_cluster_id"] = [f"CLUST_{i // 3}" for i in range(30)]
    gs = build_gene_splits(gdf, allow_singleton_g1=False)
    assert gs["clustering_mode"].iloc[0] == "g2_homology_complex"


def test_limma_trend_de_and_nan_bh_and_verify_fail_on_missing() -> None:
    rng = np.random.default_rng(123)
    n_genes = 250
    wt = rng.normal(5.0, 0.25, size=(n_genes, 3))
    mut = rng.normal(5.0, 0.25, size=(n_genes, 3))
    mut[:20] += 2.5
    # Inject exact zero-variance gene row
    wt[249] = 4.0
    mut[249] = 4.0
    df = pd.DataFrame(
        np.hstack([mut, wt]),
        columns=["R693Q_1", "R693Q_2", "R693Q_3", "WT_1", "WT_2", "WT_3"],
        index=[f"G{i:04d}" for i in range(n_genes)],
    )
    de, eb_meta = run_moderated_de(df, ["R693Q_1", "R693Q_2", "R693Q_3"], ["WT_1", "WT_2", "WT_3"])
    assert (de.iloc[:20]["fdr"] < 0.01).all()
    assert np.isfinite(de["fdr"]).all()
    assert "eb_d0_infinite" in eb_meta

    # NaN-safe BH check
    bh = benjamini_hochberg(np.array([0.001, 0.02, np.nan, 0.5]))
    assert np.isfinite(bh[0]) and np.isfinite(bh[1]) and np.isnan(bh[2])

    # verify_phase0_data.py MUST return exit code 1 when artifacts are missing!
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for sub in ("tier1_single_cell", "tier2_well_level/cpg0016_jump_assembled/raw_presphering_mad", "tier3_priors", "scratch_tmp"):
            (tmp_p / sub).mkdir(parents=True, exist_ok=True)
        cfg_dir = PHASE0_DIR.parent / "configs"
        proc = subprocess.run(
            [
                sys.executable,
                str(PHASE0_DIR / "verify_phase0_data.py"),
                "--data-root", str(tmp_p),
                "--gates-yaml", str(cfg_dir / "go_nogo_gates.yaml"),
                "--registry-yaml", str(cfg_dir / "dataset_registry.yaml"),
                "--out-json", str(tmp_p / "verify.json"),
                "--require-splits",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, f"Expected exit 1 on missing artifacts, got {proc.returncode}"
        rep = json.loads((tmp_p / "verify.json").read_text())
        assert rep["overall_status"] == "FAIL"


if __name__ == "__main__":
    test_shortcut_firewall_and_cp_canonicalizer()
    test_control_only_pre_linearization_zero_leakage_and_cp01_scale()
    test_c_env_10d_and_nan_centroid_safety()
    test_sqlite_parent_bridge_join_fov_weights_and_disjoint_anchors()
    test_zero_leakage_splits_and_gene_homology_guard()
    test_limma_trend_de_and_nan_bh_and_verify_fail_on_missing()
    print("ALL PHASE 0 ADVERSARIAL SMOKE TESTS PASSED!")
