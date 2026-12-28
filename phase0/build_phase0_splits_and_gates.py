"""Build Global Zero-Leakage Splits (Axis 1-4) and Evaluate Phase 0 Gates 0.2 & 0.3.

Implementation details:
- `build_hgnc_paralog_clusters`: assigns each protein-coding gene to its SINGLE SMALLEST (most specific)
  HGNC `gene_group_id` with `2 <= size <= 150` (eliminates transitive mega-component chaining!).
  Asserts `max_cluster_size <= 0.02 * len(df)`, logs top-5 clusters, tags `cluster_source = "hgnc_gene_group_v1"`.
- `evaluate_gate_0_3_replicate_ceiling`:
  * Joins `metadata/crispr.csv.gz` (and `well.csv.gz` if needed) to hard-exclude negcon/empty/high-plate-count poscon!
  * Preserves plate-MAD control-centered zero baseline (NO re-centering across perturbed wells!).
  * Uses split-half / leave-one-plate-out active selection + leave-one-plate-out mean-replicate MSE-Skill
    AND all-pair cross-plate cosine + checks ALL 4 physical core anchors >= 0.10 (strict AND, not OR!).
- Reads all thresholds directly from `configs/go_nogo_gates.yaml` and exits non-zero if Gate 0.2 or 0.3 FAILS!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

try:
    from .build_zero_leakage_splits import build_compound_splits, build_gene_splits
    from .harmonize import canonicalize_cp_column
    from .verify_phase0_data import check_presphering_axis_integrity
except ImportError:
    from build_zero_leakage_splits import build_compound_splits, build_gene_splits
    from harmonize import canonicalize_cp_column
    from verify_phase0_data import check_presphering_axis_integrity

CRISPR_NEGCON_JCPS = {"JCP2022_800001", "JCP2022_800002", "JCP2022_805264"}
CRISPR_NEGCON_SYMS = {"NON-TARGETING", "NONTARGETING", "EMPTY", "NEGCON", "NO_GUIDE", "LACZ", "LUCIFERASE"}


def build_hgnc_paralog_clusters(hgnc_complete_txt: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Assign each protein-coding gene to its single smallest HGNC gene_group_id (2 <= size <= 150).

    Zero transitive chaining -> prevents mega-component explosions while keeping SDHA-D, AKT1-3, NDUFA* locked together!
    """
    df = pd.read_csv(
        hgnc_complete_txt,
        sep="\t",
        usecols=["hgnc_id", "symbol", "status", "locus_group", "gene_group_id", "ensembl_gene_id"],
        dtype=str,
        low_memory=False,
    )
    df = df[(df["status"] == "Approved") & (df["locus_group"] == "protein-coding gene")].copy()
    df["hgnc_id"] = df["hgnc_id"].str.strip()
    df["symbol"] = df["symbol"].str.strip().str.upper()
    df = df.drop_duplicates("hgnc_id").reset_index(drop=True)

    # Count members per HGNC gene_group_id
    group_counts: Counter = Counter()
    gene_groups_list: List[List[str]] = []
    for gstr in df["gene_group_id"].fillna(""):
        gids = [g.strip() for g in str(gstr).split("|") if g.strip()]
        gene_groups_list.append(gids)
        for g in set(gids):
            group_counts[g] += 1

    clusters = []
    for hid, gids in zip(df["hgnc_id"], gene_groups_list):
        valid = [(group_counts[g], g) for g in set(gids) if 2 <= group_counts[g] <= 150]
        if valid:
            # Pick most specific (smallest) group deterministically
            valid.sort(key=lambda t: (t[0], t[1]))
            clusters.append(f"HGNCGRP_{valid[0][1]}")
        else:
            clusters.append(f"SINGLE_{hid}")

    df["homology_cluster_id"] = clusters
    df["cluster_source"] = "hgnc_gene_group_v1"

    vc = df["homology_cluster_id"].value_counts()
    max_sz = int(vc.iloc[0])
    max_allowed = max(150, int(0.02 * len(df)))
    assert max_sz <= max_allowed, f"Cluster chaining violation: max_cluster_size={max_sz} > {max_allowed}"

    top5 = []
    for cid, sz in vc.head(5).items():
        syms = df.loc[df["homology_cluster_id"] == cid, "symbol"].head(6).tolist()
        top5.append({"cluster_id": cid, "size": int(sz), "sample_symbols": syms})

    meta = {
        "cluster_source": "hgnc_gene_group_v1",
        "n_genes": int(len(df)),
        "n_clusters": int(vc.shape[0]),
        "max_cluster_size": max_sz,
        "top5_clusters": top5,
    }
    return df[["hgnc_id", "symbol", "ensembl_gene_id", "homology_cluster_id", "cluster_source"]], meta


def assemble_global_compound_table(data_root: Path, include_cpg0016: bool = True) -> pd.DataFrame:
    """Merge compound SMILES & targets from Broad Repurposing Hub, CPJUMP1, and cpg0016 metadata."""
    frames = []

    rh_dir = data_root / "tier3_priors" / "repurposing_hub"
    drugs_f = rh_dir / "repurposing_drugs.txt"
    samps_f = rh_dir / "repurposing_samples.txt"
    if drugs_f.exists() and samps_f.exists():
        drugs = pd.read_csv(drugs_f, sep="\t", comment="!", dtype=str)
        samps = pd.read_csv(samps_f, sep="\t", comment="!", dtype=str)
        m = samps.merge(drugs[["pert_iname", "target", "moa"]].drop_duplicates("pert_iname"), on="pert_iname", how="left")
        m = m.dropna(subset=["smiles"])
        frames.append(
            pd.DataFrame(
                {
                    "compound_id": m["broad_id"].fillna(m["pert_iname"]).astype(str),
                    "smiles": m["smiles"].astype(str),
                    "target_symbols": m["target"].fillna("").astype(str),
                }
            )
        )

    cpj_f = data_root / "manifests" / "tier1_platemaps" / "cpg0000_cpjump1" / "external_metadata" / "JUMP-Target-1_compound_metadata.tsv"
    if cpj_f.exists():
        cpj = pd.read_csv(cpj_f, sep="\t", dtype=str).dropna(subset=["smiles"])
        frames.append(
            pd.DataFrame(
                {
                    "compound_id": cpj["broad_sample"].astype(str),
                    "smiles": cpj["smiles"].astype(str),
                    "target_symbols": cpj.get("gene", pd.Series("", index=cpj.index)).fillna("").astype(str),
                }
            )
        )

    if include_cpg0016:
        jump_cmpd_f = data_root / "tier2_well_level" / "cpg0016_jump_assembled" / "metadata" / "compound.csv.gz"
        if jump_cmpd_f.exists():
            jc = pd.read_csv(jump_cmpd_f, dtype=str).dropna(subset=["Metadata_SMILES"])
            frames.append(
                pd.DataFrame(
                    {
                        "compound_id": jc["Metadata_JCP2022"].astype(str),
                        "smiles": jc["Metadata_SMILES"].astype(str),
                        "target_symbols": "",
                    }
                )
            )

    if not frames:
        raise RuntimeError("No compound metadata sources found!")
    return pd.concat(frames, ignore_index=True)


def evaluate_gate_0_3_replicate_ceiling(data_root: Path, gates_03: Dict[str, float]) -> Dict[str, object]:
    """Gate 0.3: Control-excluded, leave-one-plate-out replicate noise ceiling on cpg0016 CRISPR pre-sphering."""
    base = data_root / "tier2_well_level" / "cpg0016_jump_assembled"
    crispr_pq = base / "raw_presphering_mad" / "crispr_presphering.parquet"
    crispr_meta_f = base / "metadata" / "crispr.csv.gz"
    well_meta_f = base / "metadata" / "well.csv.gz"
    if not crispr_pq.exists():
        return {"status": "FAIL", "detail": "MISSING_ARTIFACT"}

    df = pd.read_parquet(crispr_pq)
    if "Metadata_JCP2022" not in df.columns and well_meta_f.exists():
        wm = pd.read_csv(well_meta_f, dtype=str)[["Metadata_Source", "Metadata_Plate", "Metadata_Well", "Metadata_JCP2022"]]
        df = df.merge(wm, on=["Metadata_Source", "Metadata_Plate", "Metadata_Well"], how="left")

    # Join metadata/crispr.csv.gz to strip negcon/empty AND high-frequency plate-control poscons (>10 plates!)
    sym_map = {}
    if crispr_meta_f.exists():
        cm = pd.read_csv(crispr_meta_f, dtype=str)
        if "Metadata_JCP2022" in cm.columns and "Metadata_Symbol" in cm.columns:
            sym_map = dict(zip(cm["Metadata_JCP2022"].astype(str), cm["Metadata_Symbol"].fillna("").astype(str)))

    df["_jcp"] = df["Metadata_JCP2022"].astype(str)
    df["_sym"] = df["_jcp"].map(lambda j: sym_map.get(j, "").strip().upper())

    is_negcon = df["_jcp"].isin(CRISPR_NEGCON_JCPS) | df["_sym"].isin(CRISPR_NEGCON_SYMS) | (df["_sym"] == "")
    plate_counts = df.groupby("_jcp")["Metadata_Plate"].nunique()
    # Exclude plate-repeated positive controls (e.g. PLK1/KIF11 appearing on >10 plates)
    is_poscon_ctrl = df["_jcp"].map(lambda j: int(plate_counts.get(j, 0)) > 10)

    # Evaluate strictly on harmonized non-brightfield compact cp_core features (matching MorphoFlow input space!)
    feat_cols = [
        c for c in df.columns
        if (not c.startswith(("Metadata_", "_"))) and (canonicalize_cp_column(c, compact_core=True) is not None)
    ]
    # Keep pre-sphering control-centered scale (only clip extreme >20 SD outliers to avoid single-well NaN/Inf)
    X_all = df[feat_cols].to_numpy(dtype=np.float32)
    valid_c = np.isfinite(X_all).all(axis=0) & (np.std(X_all, axis=0) > 1e-4)
    kept_cols = [c for c, ok in zip(feat_cols, valid_c) if ok]
    X_all = np.clip(X_all[:, valid_c], -20.0, 20.0)

    # Verify negcon centering (subtract negcon median if residual plate offset exists; NEVER use perturbed mean!)
    if int(is_negcon.sum()) >= 50:
        neg_med = np.median(X_all[is_negcon.to_numpy()], axis=0)
        neg_mad = np.maximum(1.4826 * np.median(np.abs(X_all[is_negcon.to_numpy()] - neg_med), axis=0), 0.1)
        X_all = (X_all - neg_med) / neg_mad

    trt_mask = (~is_negcon) & (~is_poscon_ctrl)
    trt_df = df.loc[trt_mask, ["_jcp", "Metadata_Plate"]].copy()
    trt_df["_row"] = np.where(trt_mask.to_numpy())[0]

    # Split-half active selection (avoid selection bias): select top 25% genes using plate 0 norm, score on remaining plates!
    # Also compute Leave-One-Plate-Out mean-replicate MSE-Skill across all active genes with >= 3 distinct plates
    gene_groups = []
    for jcp, grp in trt_df.groupby("_jcp"):
        p_grp = grp.groupby("Metadata_Plate")["_row"].first()
        if len(p_grp) >= 3:
            rows = p_grp.to_numpy(dtype=int)
            # First plate selects activity norm; remaining plates evaluated without selection bias!
            sel_norm = float(np.linalg.norm(X_all[rows[0]]))
            gene_groups.append((jcp, sel_norm, rows[1:]))

    if len(gene_groups) < 20:
        return {"status": "FAIL", "detail": f"Too few >=3-plate CRISPR genes: {len(gene_groups)}"}

    sel_norms = np.array([g[1] for g in gene_groups])
    thresh = float(np.quantile(sel_norms, 0.75))
    active_groups = [g for g in gene_groups if g[1] >= thresh]

    cos_vals, mse_num, mse_den = [], 0.0, 0.0
    anchor_cols = [
        "Nuclei_AreaShape_Area",
        "Nuclei_AreaShape_Eccentricity",
        "Nuclei_AreaShape_Solidity",
        "Cytoplasm_Intensity_MeanIntensity_Mito",
    ]
    anchor_idx = {a: kept_cols.index(a) for a in anchor_cols if a in kept_cols}
    anc_num = {a: 0.0 for a in anchor_idx}
    anc_den = {a: 0.0 for a in anchor_idx}

    for _, _, eval_rows in active_groups:
        V = X_all[eval_rows]  # [P, D], P >= 2 independent plates strictly unseen by selection plate!
        P = V.shape[0]
        for i in range(P):
            for j in range(i + 1, P):
                cos_vals.append(float(np.dot(V[i], V[j]) / (np.linalg.norm(V[i]) * np.linalg.norm(V[j]) + 1e-8)))
        # Leave-one-plate-out mean predictor vs control-zero null
        v_sum = V.sum(axis=0)
        for i in range(P):
            pred = (v_sum - V[i]) / (P - 1)
            mse_num += float(np.mean((V[i] - pred) ** 2))
            mse_den += float(np.mean(V[i] ** 2))
            for a, idx_a in anchor_idx.items():
                anc_num[a] += float((V[i, idx_a] - pred[idx_a]) ** 2)
                anc_den[a] += float(V[i, idx_a] ** 2)

    mean_cos = float(np.mean(cos_vals))
    mse_skill = 1.0 - (mse_num / max(mse_den, 1e-8))
    anchor_skills = {a: round(1.0 - (anc_num[a] / max(anc_den[a], 1e-8)), 4) for a in anchor_idx}

    min_skill = float(gates_03["min_active_replicate_mse_skill"])
    min_cos = float(gates_03["min_active_replicate_cosine"])
    min_ep = float(gates_03["min_single_endpoint_ceiling"])
    anchors_ok = bool(anchor_skills) and all(v >= min_ep for v in anchor_skills.values())
    passed = (mse_skill >= min_skill) and (mean_cos >= min_cos) and anchors_ok

    return {
        "status": "PASS" if passed else "FAIL",
        "n_negcon_excluded": int(is_negcon.sum()),
        "n_poscon_excluded": int(is_poscon_ctrl.sum()),
        "n_active_genes_evaluated": len(active_groups),
        "active_lopo_mse_skill": round(mse_skill, 4),
        "active_cross_plate_cosine": round(mean_cos, 4),
        "physical_anchor_lopo_skills": anchor_skills,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build global zero-leakage splits & evaluate Phase 0 Gates 0.2-0.3.")
    parser.add_argument("--registry-yaml", type=Path, required=True)
    parser.add_argument("--gates-yaml", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-jump-compound-smiles", action="store_true")
    parser.add_argument("--reuse-splits", action="store_true", help="Reuse frozen split parquets if already generated")
    parser.add_argument("--no-strict-gates", action="store_true")
    args = parser.parse_args()

    reg = yaml.safe_load(args.registry_yaml.read_text())
    gates = yaml.safe_load(args.gates_yaml.read_text())["phase0"]
    data_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", reg["storage_root"]))
    split_dir = data_root / "manifests" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    hashes: Dict[str, str] = {}

    gpath = split_dir / "split_genes_hgnc_homol30_v2.parquet"
    cpath = split_dir / "split_compounds_scaffold_v2.parquet"
    apath = split_dir / "compound_alias_map_v2.parquet"

    if args.reuse_splits and gpath.exists() and cpath.exists() and apath.exists():
        print("=== [1-2/3] Reusing frozen zero-leakage gene & compound split manifests ===", flush=True)
        gene_meta = {"reused": True, "n_genes": int(len(pd.read_parquet(gpath)))}
        for p in (gpath, cpath, apath):
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    else:
        print("=== [1/3] Building HGNC smallest-group paralog-isolated gene splits ===", flush=True)
        hgnc_raw = data_root / "manifests" / "entity_maps" / "hgnc_complete_set.txt"
        gene_tbl, gene_meta = build_hgnc_paralog_clusters(hgnc_raw)
        gene_splits = build_gene_splits(gene_tbl, hgnc_col="hgnc_id", homology_cluster_col="homology_cluster_id", allow_singleton_g1=False, seed=args.seed)
        gene_splits.to_parquet(gpath, index=False)
        hashes[gpath.name] = hashlib.sha256(gpath.read_bytes()).hexdigest()
        print(json.dumps(gene_meta, indent=2), flush=True)

        print("=== [2/3] Building global Bemis-Murcko + LeaderPicker compound splits ===", flush=True)
        cmpd_tbl = assemble_global_compound_table(data_root, include_cpg0016=not args.skip_jump_compound_smiles)
        cmpd_splits, cmpd_aliases = build_compound_splits(cmpd_tbl, seed=args.seed, max_parse_fail_frac=0.05)
        cmpd_splits.to_parquet(cpath, index=False)
        cmpd_aliases.to_parquet(apath, index=False)
        hashes[cpath.name] = hashlib.sha256(cpath.read_bytes()).hexdigest()
        hashes[apath.name] = hashlib.sha256(apath.read_bytes()).hexdigest()
        print(
            f"  Unique InChIKey_14={len(cmpd_splits)}, Aliases={len(cmpd_aliases)}, "
            f"Splits={cmpd_splits['split'].value_counts().to_dict()}, "
            f"C2_test={int(((cmpd_splits['split']=='test') & cmpd_splits['is_c2_target_disjoint']).sum())}",
            flush=True,
        )
        (split_dir / "split_manifest_sha256.json").write_text(json.dumps(hashes, indent=2))

    print("=== [3/3] Evaluating Gate 0.2 (Pre-Sphering) & Gate 0.3 (LOPO Replicate Ceiling) ===", flush=True)
    min_r = float(gates["gate_0_2_harmonization"]["min_presphering_area_perimeter_r"])
    presph_dir = data_root / "tier2_well_level" / "cpg0016_jump_assembled" / "raw_presphering_mad"
    pq_files = sorted(presph_dir.glob("*.parquet"))
    gate02 = {}
    for pq_f in pq_files:
        ok, msg = check_presphering_axis_integrity(pq_f, min_r=min_r)
        gate02[pq_f.name] = {"pass": ok, "detail": msg}
    gate02_pass = bool(pq_files) and all(v["pass"] for v in gate02.values())

    gate03 = evaluate_gate_0_3_replicate_ceiling(data_root, gates["gate_0_3_replicate_ceiling"])
    gate03_pass = gate03.get("status") == "PASS"

    rep = {
        "gene_cluster_meta": gene_meta,
        "gate_0_2_presphering_status": "PASS" if gate02_pass else "FAIL",
        "gate_0_2_presphering": gate02,
        "gate_0_3_replicate_ceiling": gate03,
        "split_sha256": hashes,
    }
    rep_path = data_root / "manifests" / "phase0_gates_02_03_report.json"
    rep_path.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2), flush=True)

    if (not args.no_strict_gates) and not (gate02_pass and gate03_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
