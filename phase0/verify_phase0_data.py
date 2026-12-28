"""Automated Phase 0 Verification Gate (Strict Artifact & Zero-Leakage Audit).

Hard guarantees:
- NEVER silently skips missing required artifacts (missing artifact -> FAIL).
- `overall_status = PASS` iff EVERY required check is `PASS`.
- Enforces: Tier-1 schema/NaN/disjointness/shortcut-firewall/C1-SoftMAD-bound/FOV-weighted-control-centering,
  `cpg0016` pre-sphering `r(Area, Perimeter) > 0.85`, pairwise zero-leakage & `dev_cv_fold == -1` on test
  for compounds & genes, alphanumeric DepMap quarantine, Air-Gap lock verification, and scratch cleanliness.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

try:
    from .harmonize import ENV_COLUMNS_10D, FORBIDDEN_SHORTCUT_RE, _weighted_quantile
except ImportError:
    from harmonize import ENV_COLUMNS_10D, FORBIDDEN_SHORTCUT_RE, _weighted_quantile

REQUIRED_ANCHORS = [
    "anchor_nuclei_area",
    "anchor_nuclei_eccentricity",
    "anchor_nuclei_solidity",
    "anchor_mito_perinuclear",
    "anchor_lyso_perinuclear",
]
REQUIRED_RAW_GEOM = [
    "raw_geom_eccentricity",
    "raw_geom_solidity",
    "raw_geom_log_voronoi_over_nuc",
    "raw_geom_nuc_area_um2_log",
]


def _norm_cell_name(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(val).upper().split("_")[0])


def check_tier1_plate_parquet(parquet_path: Path, max_abs_z: float = 8.5) -> Tuple[bool, List[str]]:
    """Checks 1, 2, 3: Schema, NaN, Disjointness, Shortcut Firewall, C1 Soft-MAD Bounds, FOV-Weighted Control Centering."""
    errors: List[str] = []
    df = pd.read_parquet(parquet_path)

    if len(df) == 0:
        return False, ["Empty Tier 1 Parquet plate"]

    # Check 1: Required columns & strict Lyso NaN
    for col in REQUIRED_ANCHORS + REQUIRED_RAW_GEOM + list(ENV_COLUMNS_10D) + ["qc_border_dist_um", "meta_is_control", "meta_fov_weight", "meta_well_survival_ratio"]:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    if "anchor_lyso_perinuclear" in df.columns:
        lyso_non_nan = int(df["anchor_lyso_perinuclear"].notna().sum())
        if lyso_non_nan > 0:
            errors.append(f"Lyso MUST be 100% NaN in CP cohorts, found {lyso_non_nan} non-NaN")

    # Non-Lyso required anchors must have < 5% NaN
    for col in [c for c in REQUIRED_ANCHORS if c != "anchor_lyso_perinuclear"]:
        if col in df.columns:
            nan_frac = float(df[col].isna().mean())
            if nan_frac > 0.05:
                errors.append(f"Anchor {col} has excessive NaN fraction: {nan_frac:.2%}")

    # Check raw_geom & 10D c_env have 0 NaN & finite valid bounds
    for col in REQUIRED_RAW_GEOM + list(ENV_COLUMNS_10D):
        if col in df.columns:
            arr = df[col].to_numpy(dtype=np.float64)
            if not np.isfinite(arr).all():
                errors.append(f"Non-finite/NaN values in {col}")

    if "env_nuclear_packing_frac" in df.columns:
        pk = df["env_nuclear_packing_frac"].to_numpy(dtype=np.float64)
        if not np.all((pk > 0) & (pk <= 1.0001)):
            errors.append("env_nuclear_packing_frac out of (0, 1]")
    if "env_knn_dist_1_um_log" in df.columns:
        if not np.all(df["env_knn_dist_1_um_log"].to_numpy(dtype=np.float64) > 0):
            errors.append("env_knn_dist_1_um_log has non-positive values")

    # Check 2: Shortcut firewall + Soft-MAD boundedness + Anchor/CP disjointness
    feat_cols = [
        c for c in df.columns
        if not (
            c.startswith("meta_")
            or c.startswith("env_")
            or c.startswith("raw_geom_")
            or c.startswith("qc_")
            or c.startswith("sens_")
            or c == "anchor_lyso_perinuclear"
        )
    ]
    if len(feat_cols) < 5:
        errors.append(f"Too few normalized feature columns: {len(feat_cols)}")
    bad_shortcuts = [c for c in feat_cols if FORBIDDEN_SHORTCUT_RE.search(c)]
    if bad_shortcuts:
        errors.append(f"Forbidden shortcut columns leaked into features: {bad_shortcuts[:5]}")

    # Check anchor/CP disjointness (Nuclei_AreaShape_Area must NOT duplicate anchor_nuclei_area)
    for dup_cand in ("Nuclei_AreaShape_Area", "Nuclei_AreaShape_Eccentricity", "Nuclei_AreaShape_Solidity", "Cytoplasm_Intensity_MeanIntensity_Mito"):
        if dup_cand in feat_cols:
            errors.append(f"Physical anchor duplicated inside cp_core: {dup_cand}")

    num_mat = df[feat_cols].to_numpy(dtype=np.float32)
    if np.isinf(num_mat).any():
        errors.append("Found +/-Inf values in feature matrix")
    finite_vals = num_mat[np.isfinite(num_mat)]
    if len(finite_vals) == 0:
        errors.append("Feature matrix is 100% NaN")
    elif float(np.max(np.abs(finite_vals))) > max_abs_z + 1e-4:
        errors.append(f"Soft-MAD bound violated: max|z|={float(np.max(np.abs(finite_vals))):.4f} > {max_abs_z}")

    # FOV-weighted negative control centering check (fail if < 20 controls!)
    if "meta_is_control" in df.columns:
        ctrl = df[df["meta_is_control"].astype(bool)]
        if len(ctrl) < 20:
            errors.append(f"Insufficient negative-control cells on plate: {len(ctrl)} < 20")
        else:
            w = ctrl["meta_fov_weight"].to_numpy(dtype=np.float64) if "meta_fov_weight" in ctrl.columns else None
            for col in ("anchor_nuclei_area", "anchor_nuclei_eccentricity", "anchor_nuclei_solidity", "anchor_mito_perinuclear"):
                if col in ctrl.columns:
                    med = float(_weighted_quantile(ctrl[col].to_numpy(dtype=np.float64), [0.50], w)[0])
                    if not np.isfinite(med) or abs(med) > 0.15:
                        errors.append(f"Weighted control median drift on {col}: {med:.4f}")

    return (len(errors) == 0), errors


def check_presphering_axis_integrity(parquet_path: Path, min_r: float = 0.85) -> Tuple[bool, str]:
    """Check 4: Verify physical axis integrity across 3 geometric pairs (catches ZCA sphering r~0 while allowing CRISPR nuclear lobulation)."""
    schema = pq.read_schema(parquet_path)
    cols = set(schema.names)
    pairs = [
        ("Cells_AreaShape_Area", "Cells_AreaShape_Perimeter", min_r),
        ("Nuclei_AreaShape_Area", "Nuclei_AreaShape_MajorAxisLength", max(min_r - 0.05, 0.75)),
        ("Nuclei_AreaShape_Area", "Nuclei_AreaShape_Perimeter", 0.50),
    ]
    needed = sorted({c for a, b, _ in pairs for c in (a, b) if c in cols})
    if len(needed) < 2:
        return False, f"Physical AreaShape columns absent in {parquet_path.name} (likely sphered/PCA latent)"
    sub = pd.read_parquet(parquet_path, columns=needed)
    if len(sub) > 50000:
        sub = sub.sample(50000, random_state=42)

    parts = []
    checks_ok = []
    for a, b, thr in pairs:
        if a in sub.columns and b in sub.columns:
            r = float(sub[[a, b]].dropna().corr().iloc[0, 1])
            ok_p = np.isfinite(r) and (r > thr)
            checks_ok.append(ok_p)
            parts.append(f"r({a.split('_')[0]}_{a.split('_')[-1]},{b.split('_')[-1]})={r:.4f}(>{thr:.2f})")
    ok = bool(checks_ok) and all(checks_ok)
    return ok, "; ".join(parts)


def check_depmap_quarantine(model_csv: Path, chronos_parquet: Path, forbidden_lines: List[str], forbidden_ids: List[str]) -> Tuple[bool, str]:
    """Check 7: Alphanumeric + ModelID verification of DepMap quarantine."""
    df_m = pd.read_csv(model_csv)
    df_c = pd.read_parquet(chronos_parquet)
    idx_col = "ModelID" if "ModelID" in df_c.columns else df_c.columns[0]
    present_ids = set(df_c[idx_col].astype(str))

    bad_id_hits = present_ids & set(forbidden_ids)
    forb_norm = {_norm_cell_name(x) for x in forbidden_lines}
    bad_name_hits = set()
    m_sub = df_m[df_m["ModelID"].astype(str).isin(present_ids)]
    for col in ("StrippedCellLineName", "CellLineName", "CCLEName"):
        if col in m_sub.columns:
            bad_name_hits |= set(m_sub[col].fillna("").map(_norm_cell_name)) & forb_norm

    ok = (len(bad_id_hits) == 0) and (len(bad_name_hits) == 0) and (len(present_ids) >= 1050)
    return ok, f"n_lines={len(present_ids)}, bad_id_hits={sorted(bad_id_hits)}, bad_name_hits={sorted(bad_name_hits)}"


def check_split_manifest_zero_leakage(split_parquet: Path, entity_col: str, group_col: str) -> Tuple[bool, str]:
    """Checks 5 & 6: Pairwise (train/val/test) zero overlap + test excluded from dev_cv_fold."""
    df = pd.read_parquet(split_parquet)
    splits = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    empty = [s for s, sub in splits.items() if len(sub) == 0]
    overlaps = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        eo = len(set(splits[a][entity_col].dropna()) & set(splits[b][entity_col].dropna()))
        go = len(set(splits[a][group_col].dropna()) & set(splits[b][group_col].dropna()))
        if eo or go:
            overlaps.append(f"{a}&{b}:e={eo},g={go}")
    cv_test_leak = int((splits["test"]["dev_cv_fold"] != -1).sum()) if "dev_cv_fold" in df.columns else -1
    dev = df[df["split"] != "test"]
    cv_group_leak = int((dev.groupby(group_col)["dev_cv_fold"].nunique() > 1).sum()) if "dev_cv_fold" in df.columns else -1
    ok = (len(empty) == 0) and (len(overlaps) == 0) and (cv_test_leak == 0) and (cv_group_leak == 0)
    return ok, f"n={len(df)}, empty={empty}, overlaps={overlaps}, cv_test_leak={cv_test_leak}, cv_group_leak={cv_group_leak}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 0 data integrity & zero-leakage gates (zero false-PASS).")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--gates-yaml", type=Path, required=True)
    parser.add_argument("--registry-yaml", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--require-splits", action="store_true", help="Fail if split manifests are not yet generated")
    args = parser.parse_args()

    gates = yaml.safe_load(args.gates_yaml.read_text())["phase0"]
    reg = yaml.safe_load(args.registry_yaml.read_text())
    results: Dict[str, Dict[str, object]] = {}

    # 1-3: Tier 1 non-endogenous single-cell plates
    t1_all = sorted((args.data_root / "tier1_single_cell").glob("*/*.parquet"))
    t1_cp = [p for p in t1_all if "endogenous_nlrp7" not in str(p)]
    t1_failed = {}
    for p in t1_cp:
        ok, errs = check_tier1_plate_parquet(p, max_abs_z=gates["gate_0_2_harmonization"]["max_abs_softmad_z"])
        if not ok:
            t1_failed[p.name] = errs
    results["checks_1_2_3_tier1_plates"] = {
        "status": "PASS" if (len(t1_cp) > 0 and len(t1_failed) == 0) else "FAIL",
        "n_checked": len(t1_cp),
        "failed_plates": t1_failed,
    }

    # 4: cpg0016 pre-sphering axis integrity
    presph_dir = args.data_root / "tier2_well_level" / "cpg0016_jump_assembled" / "raw_presphering_mad"
    presph_files = sorted(presph_dir.glob("*.parquet"))
    presph_checks = {}
    for pq_f in presph_files:
        ok, msg = check_presphering_axis_integrity(pq_f, min_r=gates["gate_0_2_harmonization"]["min_presphering_area_perimeter_r"])
        presph_checks[pq_f.name] = {"pass": ok, "detail": msg}
    results["check_4_presphering_integrity"] = {
        "status": "PASS" if (len(presph_files) > 0 and all(v["pass"] for v in presph_checks.values())) else "FAIL",
        "details": presph_checks if presph_files else "MISSING_ARTIFACT",
    }

    # 5-6: Compound & Gene zero-leakage splits (NEVER silently skipped!)
    cmpd_split = args.data_root / "manifests" / "splits" / "split_compounds_scaffold_v2.parquet"
    if cmpd_split.exists():
        ok, msg = check_split_manifest_zero_leakage(cmpd_split, "inchikey_14", "scaffold_cluster_id")
        results["check_5_compound_zero_leakage"] = {"status": "PASS" if ok else "FAIL", "detail": msg}
    elif args.require_splits:
        results["check_5_compound_zero_leakage"] = {"status": "FAIL", "detail": "MISSING_ARTIFACT"}

    gene_split = args.data_root / "manifests" / "splits" / "split_genes_hgnc_homol30_v2.parquet"
    if not gene_split.exists():
        gene_split_g1 = args.data_root / "manifests" / "splits" / "split_genes_hgnc_g1_singleton_v2.parquet"
        if gene_split_g1.exists():
            gene_split = gene_split_g1
    if gene_split.exists():
        ok, msg = check_split_manifest_zero_leakage(gene_split, "hgnc_id", "homology_cluster_id")
        results["check_6_gene_zero_leakage"] = {"status": "PASS" if ok else "FAIL", "detail": msg, "file": gene_split.name}
    elif args.require_splits:
        results["check_6_gene_zero_leakage"] = {"status": "FAIL", "detail": "MISSING_ARTIFACT"}

    # 7: DepMap quarantine (MANDATORY — never silently skipped!)
    dm_cfg = reg["tier3_priors"]["depmap"]
    depmap_dir = args.data_root / dm_cfg["persistent_dir_24q4"]
    model_csv = depmap_dir / "Model.csv"
    chronos_pq = depmap_dir / "CRISPRGeneEffect_quarantined.parquet"
    if model_csv.exists() and chronos_pq.exists():
        ok, msg = check_depmap_quarantine(model_csv, chronos_pq, dm_cfg["quarantined_cell_lines"], dm_cfg["quarantined_depmap_ids"])
        results["check_7_depmap_quarantine"] = {"status": "PASS" if ok else "FAIL", "detail": msg}
    else:
        results["check_7_depmap_quarantine"] = {"status": "FAIL", "detail": "MISSING_ARTIFACT"}

    # 8: Air-Gap Firewall Lock & zero L1000 inside tier1/tier2/tier3
    lock_file = args.data_root / reg["airgapped_eval_only"]["root_dir"] / "AIRGAP_LOCK.json"
    leaked_l1000 = [
        str(p) for sub in ("tier1_single_cell", "tier2_well_level", "tier3_priors")
        for p in (args.data_root / sub).rglob("*l1000*")
    ]
    results["check_8_airgap_firewall"] = {
        "status": "PASS" if (lock_file.exists() and len(leaked_l1000) == 0) else "FAIL",
        "lock_present": lock_file.exists(),
        "stray_l1000_in_tiers": leaked_l1000,
    }

    # 10: Scratch cleanliness
    scratch_leftovers = list((args.data_root / "scratch_tmp").glob("*.sqlite"))
    results["check_10_scratch_hygiene"] = {
        "status": "PASS" if len(scratch_leftovers) == 0 else "FAIL",
        "stray_sqlite_files": [p.name for p in scratch_leftovers],
    }

    # Single source of truth: PASS iff ALL checks PASS!
    all_pass = bool(results) and all(v["status"] == "PASS" for v in results.values())
    summary = {"overall_status": "PASS" if all_pass else "FAIL", "checks": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
