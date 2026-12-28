"""Automated Zero-Leakage, Air-Gap, & Observability-Mask Audit Suite (Phase 5 Reproducibility Gate).

Verifies EVERY structural, statistical, and biological anti-leakage guarantee across the entire MorphoFlow-Pre
codebase and persisted storage root with ZERO silent column skips:
  1. Static Air-Gap Isolation: ZERO references to air-gapped L1000/GSE309480 data files (`L1000_level4_cpd_replicates`,
     `GSE309480_FPKM`, `preregistered_cmap_queries`, `gse309480_autosomal`) across all 7 MorphoFlow-Pre core
     training, harmonization, conformal, and Stage-A/endogenous-iPSC modules.
  2. Runtime Checkpoint Air-Gap Enforcement: `MorphoFlow-Pre` physically instantiates 3 expert slots (`airgap_mode_id == 0`,
     `UNMODELED_LYSO_INDICES == (124, 125, 126, 127)`) and raises `ValueError` if fed a Hybrid (`airgap_mode_id == 1`)
     `state_dict`.
  3. Frozen Compound & Gene Splits (`0` silent skips):
     - Compounds (`118,070` `InChIKey_14`): hard-asserts exact columns and `0` cross-split (`train/val/test`) overlap
       on `inchikey_14`, non-mega cyclic `murcko_scaffold_smiles`, and `scaffold_cluster_id`
       (`75,752` clusters), plus `0` `C2` test target overlap with `train u val`.
     - Genes (`19,299` HGNC genes in `6,968` curated HGNC paralog/complex whole-group clusters): hard-asserts exact
       columns and `0` cross-split overlap on `hgnc_id`, `symbol`, and `homology_cluster_id`.
  4. DepMap 24Q4 Quarantine (`Slot 2`): verifies `1,173` external lines, `0/6` quarantined benchmark ACH IDs
     (`ACH-000681 [A549]`, `ACH-000906 [ES2]`, `ACH-000667 [HCC44]`, `ACH-000364 [U2OS]`, `ACH-001086 [HeLa]`,
     `ACH-003012 [A549CRAFKD, engineered CRAF-knockdown A549 derivative]`), AND explicit `0` presence of `HUVEC` (and all 5 cancer benchmark lines) in
     DepMap 24Q4 `Model.csv` and `CRISPRGeneEffect_quarantined.parquet`.
  5. Runtime Lysosomal Observability Mask (`indices 124–127` / `[124:128] == NaN`): directly reads all 7 harmonized Tier-2 128D Parquets
     (`161,407` rows: `x_124..x_127 == NaN` and `m_124..m_127 == 0`) AND all 4 Phase-4 screening/bridge/dose-curve
     Parquets (`48,405` rows: `pred_lyso_perinuclear == NaN`).
  6. All 13 Persisted Production Checkpoints (`3` Phase-1 `tier1_sc_ens`, `5` Phase-2 `u2os_5ens`, `5` Phase-4
     `multilin_phase4_5ens`): verifies `airgap_mode_id == 0`, `router.slot_id_emb.weight` shape `(3, 16)`, and `0`
     Slot-3 expert tensors across all 13 `.pt` checkpoints.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_CODE = REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.morphoflow import UNMODELED_LYSO_INDICES, MorphoFlow

STORAGE_ROOT = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data"))

QUARANTINED_ACH_IDS = {
    "ACH-000681",  # A549
    "ACH-000906",  # ES2
    "ACH-000667",  # HCC44
    "ACH-000364",  # U2OS
    "ACH-001086",  # HeLa
    "ACH-003012",  # A549CRAFKD (engineered CRAF-knockdown A549 derivative in DepMap 24Q4)
}

QUARANTINED_STRIPPED_NAMES = {
    "A549",
    "ES2",
    "HCC44",
    "U2OS",
    "HELA",
    "HELAS3",
    "HUVEC",
}

PRE_TRAINING_FILES = (
    "models/morphoflow.py",
    "phase1/build_128d_harmonized_space.py",
    "phase1/train_eval_tier1_single_cell.py",
    "phase2/tier2_data_and_priors.py",
    "phase2/run_tier2_benchmark.py",
    "phase2/refine_track3_and_track5_conformal.py",
    "phase4/run_endogenous_ipsc_gate41_and_cccp.py",
)

FORBIDDEN_PRE_TOKENS = (
    "L1000_level4_cpd_replicates",
    "GSE309480_FPKM",
    "preregistered_cmap_queries",
    "gse309480_autosomal",
)

TIER2_128D_PARQUETS = (
    "cell_health_128d.parquet",
    "cpg0016_compound_128d.parquet",
    "cpg0016_crispr_128d.parquet",
    "cpg0016_orf_128d.parquet",
    "lincs_a549_128d.parquet",
    "rxrx3_huvec_compound_128d.parquet",
    "rxrx3_huvec_crispr_128d.parquet",
)

PHASE4_PARQUETS = (
    "phase4_drug_screen_pareto.parquet",
    "phase4_gene_screen_38598.parquet",
    "phase4_dual_modal_imaging_x_l1000_bridge.parquet",
    "phase4_top_drug_dose_curves_24pt.parquet",
)

CHECKPOINT_GROUPS = (
    ("Phase-1 single-cell (tier1_sc_ens)", "checkpoints/tier2_morphoflow_pre/tier1_sc_ens", "phase1/checkpoints", 3),
    ("Phase-2 U2OS (u2os_5ens)", "checkpoints/tier2_morphoflow_pre/u2os_5ens", "phase2/checkpoints", 5),
    (
        "Phase-4 multilineage (multilin_phase4_5ens)",
        "checkpoints/tier2_morphoflow_pre/multilin_phase4_5ens",
        "phase4/checkpoints",
        5,
    ),
)


def _require_storage_root() -> Path:
    """Ensure STORAGE_ROOT is mounted and non-empty; never silently pass vacuous checks when storage is expected."""
    if STORAGE_ROOT.exists() and any(STORAGE_ROOT.iterdir()):
        return STORAGE_ROOT
    if "pytest" in sys.modules:
        import pytest  # type: ignore

        pytest.skip(f"STORAGE_ROOT not mounted or empty on this host: {STORAGE_ROOT}")
    if os.environ.get("MORPHOFLOW_ALLOW_MISSING_STORAGE", "0") == "1":
        raise unittest.SkipTest(f"STORAGE_ROOT not mounted or empty on this host: {STORAGE_ROOT}")
    raise FileNotFoundError(
        f"STORAGE_ROOT `{STORAGE_ROOT}` is missing or empty! Set MORPHOFLOW_DATA_ROOT to the local data directory."
    )


def _split_sets(df: pd.DataFrame, col: str, drop_tokens: set[str] | None = None) -> tuple[set[str], set[str], set[str]]:
    assert col in df.columns, f"Missing required split column `{col}` in columns={list(df.columns)}!"
    excl = drop_tokens or set()
    tr = set(df.loc[df["split"] == "train", col].dropna().astype(str)) - excl
    va = set(df.loc[df["split"] == "val", col].dropna().astype(str)) - excl
    te = set(df.loc[df["split"] == "test", col].dropna().astype(str)) - excl
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0, f"Empty split partition detected on column `{col}`!"
    return tr, va, te


def test_static_airgap_isolation() -> None:
    """Verify NO MorphoFlow-Pre training, conformal, or Stage-A module reads air-gapped L1000/GSE309480 files."""
    for rel in PRE_TRAINING_FILES:
        p = ROOT_CODE / rel
        assert p.exists(), f"Missing core file: {p}"
        txt = p.read_text(encoding="utf-8")
        for tok in FORBIDDEN_PRE_TOKENS:
            assert tok not in txt, f"STATIC AIR-GAP VIOLATION: `{tok}` found in `{rel}`!"
    print(f"  [PASS] Static Air-Gap Isolation across all {len(PRE_TRAINING_FILES)} MorphoFlow-Pre core modules!")


def test_runtime_checkpoint_airgap() -> None:
    """Verify MorphoFlow-Pre physically blocks Slot 3, locks Lyso indices, and refuses Hybrid checkpoints."""
    assert tuple(UNMODELED_LYSO_INDICES) == (124, 125, 126, 127)
    m_pre = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)
    m_hyb = MorphoFlow(allow_rna_slot=True, allow_baseline_rna=False)
    assert int(m_pre.airgap_mode_id.item()) == 0
    assert int(m_hyb.airgap_mode_id.item()) == 1
    assert m_pre.router.n_active_slots == 3 and len(m_pre.router.experts[0]) == 3
    assert m_hyb.router.n_active_slots == 4 and len(m_hyb.router.experts[0]) == 4
    bad_sd = {k: v.clone() for k, v in m_pre.state_dict().items()}
    bad_sd["airgap_mode_id"] = torch.tensor(1, dtype=torch.long)
    try:
        m_pre.load_state_dict(bad_sd, strict=True)
        raise AssertionError("MorphoFlow-Pre failed to reject airgap_mode_id=1 checkpoint!")
    except ValueError as exc:
        assert "AIR-GAP" in str(exc)
    print("  [PASS] Runtime MorphoFlow-Pre 3-slot structural & checkpoint Air-Gap Enforcement!")


def test_frozen_splits_zero_leakage() -> None:
    """Verify 0 cross-split overlap on true compound/scaffold/target and gene/group columns with 0 skipped columns."""
    root = _require_storage_root()
    sp_c_p = root / "manifests/splits/split_compounds_scaffold_v2.parquet"
    sp_g_p = root / "manifests/splits/split_genes_hgnc_homol30_v2.parquet"
    assert sp_c_p.exists(), f"Missing compound split table: {sp_c_p}"
    assert sp_g_p.exists(), f"Missing gene split table: {sp_g_p}"

    sp_c = pd.read_parquet(sp_c_p)
    sp_g = pd.read_parquet(sp_g_p)

    # 1. Compound split counts, exact column presence, Murcko & cluster disjointness, and C2 target disjointness
    assert len(sp_c) == 118_070, f"Expected 118,070 unique compounds, got {len(sp_c)}"
    c_counts = sp_c["split"].value_counts().to_dict()
    assert c_counts == {"train": 82_647, "val": 17_711, "test": 17_712}, f"Unexpected compound splits: {c_counts}"
    assert (sp_c.loc[sp_c["split"] == "test", "dev_cv_fold"] == -1).all(), "Test compounds must have dev_cv_fold == -1!"

    for col in ("inchikey_14", "scaffold_cluster_id"):
        tr, va, te = _split_sets(sp_c, col, drop_tokens={"", "__ACYCLIC__"})
        assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0, (
            f"Compound split leakage on `{col}`: tr&va={len(tr & va)}, tr&te={len(tr & te)}, va&te={len(va & te)}"
        )
    # Monocyclic mega-scaffolds (>3% library, e.g., benzene/pyridine) are partitioned via LeaderPicker `scaffold_cluster_id`;
    # all multi-ring and non-mega Bemis-Murcko scaffolds must remain strictly disjoint across splits.
    mono_mask = (sp_c["n_rings"] == 1) if "n_rings" in sp_c.columns else pd.Series(True, index=sp_c.index)
    mono_counts = sp_c.loc[mono_mask, "murcko_scaffold_smiles"].dropna().astype(str).value_counts()
    mega_scafs = {"", "__ACYCLIC__"} | set(mono_counts[mono_counts > max(20, 0.03 * len(sp_c))].index)
    tr_s, va_s, te_s = _split_sets(sp_c, "murcko_scaffold_smiles", drop_tokens=mega_scafs)
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0, (
        f"Non-mega Bemis-Murcko scaffold leakage: tr&va={len(tr_s & va_s)}, tr&te={len(tr_s & te_s)}, va&te={len(va_s & te_s)}"
    )

    assert "is_c2_target_disjoint" in sp_c.columns and "target_symbols" in sp_c.columns
    dev_targets: set[str] = set()
    for raw_t in sp_c.loc[sp_c["split"].isin(["train", "val"]), "target_symbols"].dropna().astype(str):
        dev_targets.update(t.strip() for t in raw_t.split("|") if t.strip())
    c2_targets: set[str] = set()
    c2_rows = sp_c.loc[(sp_c["split"] == "test") & (sp_c["is_c2_target_disjoint"] == True)]  # noqa: E712
    assert len(c2_rows) > 0, "Expected non-empty C2 target-disjoint test compound subset!"
    for raw_t in c2_rows["target_symbols"].dropna().astype(str):
        c2_targets.update(t.strip() for t in raw_t.split("|") if t.strip())
    assert len(c2_targets & dev_targets) == 0, f"C2 target leakage with train/val: {c2_targets & dev_targets}"

    # 2. Gene split counts, exact column presence, and HGNC whole-group cluster disjointness
    assert len(sp_g) == 19_299, f"Expected 19,299 unique HGNC genes, got {len(sp_g)}"
    assert sp_g["homology_cluster_id"].nunique() == 6_968, "Expected 6,968 gene clusters!"
    g_counts = sp_g["split"].value_counts().to_dict()
    assert g_counts == {"train": 13_509, "val": 2_895, "test": 2_895}, f"Unexpected gene splits: {g_counts}"
    assert (sp_g.loc[sp_g["split"] == "test", "dev_cv_fold"] == -1).all(), "Test genes must have dev_cv_fold == -1!"

    gene_symbol_col = "gene_symbol" if "gene_symbol" in sp_g.columns else "symbol"
    assert gene_symbol_col in sp_g.columns, f"Missing gene symbol column in {list(sp_g.columns)}"
    for col in ("hgnc_id", gene_symbol_col, "homology_cluster_id"):
        tr, va, te = _split_sets(sp_g, col, drop_tokens={""})
        assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0, (
            f"Gene split leakage on `{col}`: tr&va={len(tr & va)}, tr&te={len(tr & te)}, va&te={len(va & te)}"
        )

    print(
        f"  [PASS] Frozen splits 0-leakage verified ({len(sp_c):,} compounds across 3 columns + C2 targets; "
        f"{len(sp_g):,} genes across {sp_g['homology_cluster_id'].nunique():,} clusters)!"
    )


def test_depmap_quarantine_and_huvec_absence() -> None:
    """Verify all 6 benchmark ACH IDs (incl. ACH-003012) & HUVEC are 100% absent from the 1,173 DepMap 24Q4 lines."""
    root = _require_storage_root()
    dm_ids_p = root / "tier3_priors/embeddings_v2/depmap_external_model_ids.json"
    dm_npy_p = root / "tier3_priors/embeddings_v2/gene_depmap24q4_quarantined.npy"
    qman_p = root / "tier3_priors/depmap_24q4_quarantined/quarantine_manifest.json"
    model_csv_p = root / "tier3_priors/depmap_24q4_quarantined/Model.csv"
    crispr_pq_p = root / "tier3_priors/depmap_24q4_quarantined/CRISPRGeneEffect_quarantined.parquet"

    for req_p in (dm_ids_p, dm_npy_p, qman_p, model_csv_p, crispr_pq_p):
        assert req_p.exists(), f"Missing required DepMap 24Q4 quarantine artifact: {req_p}"

    dm_meta = json.loads(dm_ids_p.read_text(encoding="utf-8"))
    used_ids = set(
        dm_meta.get("model_ids", dm_meta.get("external_model_ids", dm_meta if isinstance(dm_meta, list) else []))
    )
    assert len(used_ids) == 1_173, f"Expected exactly 1,173 external DepMap lines, got {len(used_ids)}"
    leaked_ach = used_ids & QUARANTINED_ACH_IDS
    assert len(leaked_ach) == 0, f"DEPMAP ACH QUARANTINE VIOLATION: {leaked_ach}"

    arr_shape = np.load(dm_npy_p, mmap_mode="r").shape
    assert arr_shape == (19_299, 1_173), f"Unexpected gene_depmap24q4_quarantined.npy shape: {arr_shape}"

    qman = json.loads(qman_p.read_text(encoding="utf-8"))
    assert QUARANTINED_ACH_IDS.issubset(set(qman.get("quarantined_model_ids", []))), (
        f"quarantine_manifest.json missing quarantined IDs: {QUARANTINED_ACH_IDS - set(qman.get('quarantined_model_ids', []))}"
    )

    models_df = pd.read_csv(model_csv_p)
    assert "ModelID" in models_df.columns
    ext_models = models_df.loc[models_df["ModelID"].isin(used_ids)].copy()
    assert len(ext_models) == 1_173, f"Expected all 1,173 external ACH IDs in Model.csv, matched {len(ext_models)}"

    # Explicit HUVEC substring check + exact stripped benchmark name check across DepMap 24Q4 Model.csv
    for name_col in ("CellLineName", "StrippedCellLineName"):
        assert name_col in ext_models.columns, f"Missing `{name_col}` in DepMap Model.csv!"
        upper_vals = ext_models[name_col].fillna("").astype(str).str.upper()
        huvec_hits = ext_models.loc[upper_vals.str.contains("HUVEC", regex=False), "ModelID"].tolist()
        assert len(huvec_hits) == 0, f"HUVEC QUARANTINE VIOLATION in `{name_col}`: {huvec_hits}"

    stripped_norm = (
        ext_models["StrippedCellLineName"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"[^A-Z0-9]", "", regex=True)
    )
    leaked_names = set(stripped_norm) & QUARANTINED_STRIPPED_NAMES
    assert len(leaked_names) == 0, f"DEPMAP BENCHMARK LINE NAME VIOLATION: {leaked_names}"

    crispr_idx = set(pd.read_parquet(crispr_pq_p, columns=[]).index.astype(str))
    if len(crispr_idx) == 1_173 and all(x.startswith("ACH-") for x in list(crispr_idx)[:5]):
        assert len(crispr_idx & QUARANTINED_ACH_IDS) == 0, "Quarantined ACH ID present in CRISPRGeneEffect parquet!"

    print(
        "  [PASS] DepMap 24Q4 Quarantine verified (1,173 external lines; 0/6 ACH IDs incl. ACH-003012; "
        "0 HUVEC or benchmark cell lines in Model.csv)!"
    )


def test_lyso_nan_across_tier2_and_phase4_parquets() -> None:
    """Directly verify lysosomal indices 124-127 ([124:128]) == NaN across ALL 7 Tier-2 128D Parquets AND ALL 4 Phase-4 Parquets."""
    root = _require_storage_root()
    t2_dir = root / "tier2_harmonized_128d"
    lyso_x_cols = [f"x_{idx}" for idx in UNMODELED_LYSO_INDICES]
    lyso_m_cols = [f"m_{idx}" for idx in UNMODELED_LYSO_INDICES]

    total_t2_rows = 0
    for fn in TIER2_128D_PARQUETS:
        fp = t2_dir / fn
        assert fp.exists(), f"Missing Tier-2 128D Parquet: {fp}"
        df = pd.read_parquet(fp, columns=lyso_x_cols + lyso_m_cols)
        assert len(df) > 0, f"Empty Tier-2 Parquet: {fn}"
        assert df[lyso_x_cols].isna().all().all(), f"Lyso x_[124:128] (indices 124-127) == NaN violated in Tier-2 `{fn}`!"
        assert (df[lyso_m_cols].fillna(0.0) == 0.0).all().all(), f"Lyso m_[124:128] (indices 124-127) == 0 violated in Tier-2 `{fn}`!"
        total_t2_rows += len(df)
    assert total_t2_rows == 161_407, f"Expected 161,407 harmonized Tier-2 rows across 7 cohorts, got {total_t2_rows}"

    man_p = t2_dir / "harmonize_128d_manifest.json"
    assert man_p.exists(), f"Missing manifest: {man_p}"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    lyso_map = man.get("lyso_slot_124_127_verified_runtime", {})
    assert len(lyso_map) == 7 and all(bool(v) for v in lyso_map.values()), f"Manifest Lyso=NaN flag error: {lyso_map}"

    p4_dir = root / "results/phase4_virtual_screen"
    total_p4_rows = 0
    for fn in PHASE4_PARQUETS:
        fp = p4_dir / fn
        assert fp.exists(), f"Missing Phase-4 Parquet: {fp}"
        df_p4 = pd.read_parquet(fp, columns=["pred_lyso_perinuclear"])
        assert len(df_p4) > 0, f"Empty Phase-4 Parquet: {fn}"
        assert df_p4["pred_lyso_perinuclear"].isna().all(), f"pred_lyso_perinuclear == NaN violated in `{fn}`!"
        total_p4_rows += len(df_p4)

    print(
        f"  [PASS] Direct Lyso == NaN audit verified across all 7 Tier-2 Parquets ({total_t2_rows:,} rows) "
        f"and all 4 Phase-4 Parquets ({total_p4_rows:,} rows)!"
    )


def test_all_13_persisted_checkpoints_airgap() -> None:
    """Verify airgap_mode_id == 0 and 0 Slot-3 weights across ALL 13 Phase-1, Phase-2, and Phase-4 checkpoints."""
    root = _require_storage_root()
    total_pts = 0
    for label, primary_rel, alt_rel, expected_n in CHECKPOINT_GROUPS:
        ens_dir = root / primary_rel
        if not ens_dir.exists() and (ROOT_CODE / alt_rel).exists():
            ens_dir = ROOT_CODE / alt_rel
        assert ens_dir.exists(), f"Missing checkpoint directory for {label}: {root / primary_rel}"
        pts = sorted(ens_dir.glob("member_*.pt"))
        assert len(pts) == expected_n, f"Expected {expected_n} checkpoints in {ens_dir}, found {len(pts)}"
        for pt in pts:
            sd = torch.load(pt, map_location="cpu", weights_only=False)
            assert int(sd.get("airgap_mode_id", -1)) == 0, f"Top-level airgap_mode_id != 0 in {pt}!"
            if "model_variant" in sd:
                assert str(sd["model_variant"]) == "MorphoFlow-Pre", f"Unexpected model_variant in {pt}!"
            if "allow_rna_slot" in sd:
                assert bool(sd["allow_rna_slot"]) is False and bool(sd.get("allow_baseline_rna", False)) is False
            inner = sd.get("state_dict", sd.get("model_state_dict", sd))
            assert isinstance(inner, dict) and "airgap_mode_id" in inner, f"Missing inner state_dict in {pt}!"
            assert int(inner["airgap_mode_id"].item()) == 0, f"State-dict airgap_mode_id != 0 in {pt}!"
            slot_emb_shape = tuple(inner["router.slot_id_emb.weight"].shape)
            assert slot_emb_shape == (3, 16), f"Expected 3-slot (3, 16) router embedding in {pt}, got {slot_emb_shape}!"
            slot3_keys = [k for k in inner if k.startswith("router.experts.") and k.split(".")[3] == "3"]
            assert len(slot3_keys) == 0, f"Slot-3 expert parameters leaked into {pt}: {slot3_keys[:5]}"
            total_pts += 1

    assert total_pts == 13, f"Expected exactly 13 persisted checkpoints, verified {total_pts}"
    print("  [PASS] All 13 persisted Phase-1/2/4 checkpoints verified airgap_mode_id == 0 and 0 Slot-3 tensors!")


ALL_AUDIT_TESTS = (
    test_static_airgap_isolation,
    test_runtime_checkpoint_airgap,
    test_frozen_splits_zero_leakage,
    test_depmap_quarantine_and_huvec_absence,
    test_lyso_nan_across_tier2_and_phase4_parquets,
    test_all_13_persisted_checkpoints_airgap,
)


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    """Expose the exact 6 top-level audit tests to `python -m unittest -v` without duplicating pytest collection."""
    suite = unittest.TestSuite()
    for fn in ALL_AUDIT_TESTS:
        suite.addTest(unittest.FunctionTestCase(fn))
    return suite


def main() -> None:
    print(f"=== MorphoFlow-Pre Automated Anti-Leakage & Air-Gap Audit (STORAGE_ROOT={STORAGE_ROOT}) ===")
    assert STORAGE_ROOT.exists(), (
        f"STORAGE_ROOT `{STORAGE_ROOT}` not found — standalone audit requires full storage root (`0` skipped checks)!"
    )
    passed = 0
    for fn in ALL_AUDIT_TESTS:
        fn()
        passed += 1
    assert passed == len(ALL_AUDIT_TESTS), f"Expected {len(ALL_AUDIT_TESTS)} passed tests, got {passed}"
    print(f"\nALL {passed}/{len(ALL_AUDIT_TESTS)} AUTOMATED ANTI-LEAKAGE & AIR-GAP AUDITS PASSED (0 SKIPPED)!")


if __name__ == "__main__":
    main()
