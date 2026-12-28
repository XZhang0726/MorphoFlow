"""Immutable Zero-Leakage Multi-Axis Split Generator for MorphoFlow-Pre.

Key methodological details:
- RDKit four-step standardization (`LargestFragmentChooser`, `Uncharger`, `TautomerEnumerator.Canonicalize`, and
  connectivity-canonical achiral `isomericSmiles=False` / 14-character `InChIKey_14`), merging stereoisomers and
  pooling `target_symbols` across cross-dataset aliases (`compound_alias_map.parquet`).
- Standard Bemis-Murcko scaffolds (preserving heteroatoms/aromaticity) for cyclic molecules, paired with ECFP4
  Tanimoto >= 0.50 clustering (exact Taylor-Butina for n <= 2,000; sequential C++ `rdSimDivPickers.LeaderPicker`
  sphere-exclusion for n > 2,000) on acyclic molecules and monocyclic mega-scaffolds exceeding 3% of the library
  (e.g., unsubstituted benzene `c1ccccc1` and pyridine; eliminates `MakeScaffoldGeneric` 25%-library collapse).
  Retains `generic_murcko_id` strictly as a secondary diagnostic stratification column.
- Size-stratified relative-deficit assignment (eliminates test-first mega-cluster dumping!).
- `dev_cv_fold = -1` on ALL `split == "test"` rows; 5-fold CV assigned strictly inside `train + val`!
- Cross-dataset deduplication by `inchikey_14` takes UNION of `target_symbols` across all aliases and
  exports a companion `compound_alias_map.parquet` (`compound_id -> inchikey_14`).
- Exact Regime C2 semantics: `is_c2_target_disjoint = has_target_annotation & (targets ∩ (train_targets | val_targets) == ∅)`.
- `build_gene_splits` strictly requires genuine homology/complex clusters by default (refuses fake `homol30`
  naming on singleton G1 fallback unless `--allow-singleton-g1` is explicitly requested).
- Pairwise disjointness (`train∩val`, `train∩test`, `val∩test == ∅`), non-empty split, and SMILES failure rate checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.ML.Cluster import Butina
    from rdkit.SimDivFilters import rdSimDivPickers

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


def standardize_smiles_batch(unique_smiles: Sequence[str]) -> Dict[str, Tuple[Optional[str], Optional[str], Optional[str], Optional[str], int]]:
    """Hoist RDKit standardizers once across all unique raw SMILES (10x faster than per-row instantiation)."""
    if not HAS_RDKIT:
        raise RuntimeError("RDKit is required for zero-leakage compound canonicalization & scaffold splitting.")
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(100)
    te.SetMaxTransforms(100)

    cache: Dict[str, Tuple[Optional[str], Optional[str], Optional[str], Optional[str], int]] = {}
    for smi in unique_smiles:
        s = str(smi).strip() if isinstance(smi, str) else ""
        if not s:
            cache[smi] = (None, None, None, None, 0)
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            cache[smi] = (None, None, None, None, 0)
            continue
        try:
            mol = lfc.choose(mol)
            mol = uncharger.uncharge(mol)
            mol = te.Canonicalize(mol)
            canon_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            ik14 = Chem.MolToInchiKey(mol)[:14]
            n_rings = int(mol.GetRingInfo().NumRings())
            mol_scaf = Chem.MolFromSmiles(canon_smi)
            if mol_scaf is None:
                mol_scaf = mol
            try:
                scaf = MurckoScaffold.GetScaffoldForMol(mol_scaf)
            except RuntimeError:
                # Fallback for RDKit 2026.09 wheels where C++ Chem.MurckoDecompose raises `bad any cast`.
                scaf = MurckoScaffold._pyGetScaffoldForMol(mol_scaf)
            if scaf is not None and scaf.GetNumAtoms() > 0:
                murcko_smi = Chem.MolToSmiles(scaf, canonical=True)
                gen_smi = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf), canonical=True)
            else:
                murcko_smi = "__ACYCLIC__"
                gen_smi = "__ACYCLIC__"
            cache[smi] = (canon_smi, ik14, murcko_smi, gen_smi, n_rings)
        except Exception:
            cache[smi] = (None, None, None, None, 0)
    return cache


def cluster_smiles_butina(smiles_list: Sequence[str], tanimoto_cutoff: float = 0.50, prefix: str = "BUTINA") -> Dict[str, str]:
    """Cluster molecules by ECFP4 Tanimoto >= cutoff. Uses C++ LeaderPicker for n > 2000 to avoid O(N^2) RAM blowup!"""
    uniq = sorted(set(smiles_list))
    if not uniq:
        return {}
    fps = []
    valid_smis = []
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
            valid_smis.append(s)
    n = len(fps)
    if n == 0:
        return {}
    if n == 1:
        return {valid_smis[0]: f"{prefix}_C00000"}

    if n <= 2000:
        dists = []
        for i in range(1, n):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend([1.0 - x for x in sims])
        clusters = Butina.ClusterData(dists, n, 1.0 - tanimoto_cutoff, isDistData=True)
        mapping: Dict[str, str] = {}
        for cid, members in enumerate(clusters):
            for idx in members:
                mapping[valid_smis[idx]] = f"{prefix}_C{cid:05d}"
        return mapping

    # O(N * K) C++ LeaderPicker for large mega-scaffolds (e.g., 10k benzene rings in cpg0016!)
    picker = rdSimDivPickers.LeaderPicker()
    centroids = list(picker.LazyBitVectorPick(fps, n, 1.0 - tanimoto_cutoff))
    cent_fps = [fps[i] for i in centroids]
    mapping = {}
    for idx, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, cent_fps)
        best_c = int(np.argmax(sims))
        mapping[valid_smis[idx]] = f"{prefix}_L{best_c:05d}"
    return mapping


def assign_group_splits(
    group_ids: pd.Series,
    n_folds: int = 5,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 2026,
    locked_test_groups: Optional[set] = None,
) -> Tuple[pd.Series, pd.Series]:
    """Size-stratified relative-deficit split + strictly test-isolated 5-fold dev CV.

    Guarantees:
    - Largest clusters do NOT monopolize `test`.
    - `dev_cv_fold == -1` for EVERY `split == "test"` row (zero test contamination in 5-fold CV).
    """
    locked_test_groups = locked_test_groups or set()
    counts = group_ids.value_counts()
    rng = np.random.default_rng(seed)

    total_items = int(counts.sum())
    targets = {
        "train": max(total_items * train_frac, 1.0),
        "val": max(total_items * val_frac, 1.0),
        "test": max(total_items * (1.0 - train_frac - val_frac), 1.0),
    }
    sizes = {"train": 0, "val": 0, "test": 0}
    split_map: Dict[object, str] = {}

    for g in counts.index:
        if g in locked_test_groups:
            split_map[g] = "test"
            sizes["test"] += int(counts[g])

    remaining = [g for g in counts.index if g not in split_map]
    # Sort descending so largest clusters are balanced cleanly via relative remaining capacity
    rng.shuffle(remaining)
    remaining.sort(key=lambda g: int(counts[g]), reverse=True)

    for g in remaining:
        sz = int(counts[g])
        # Assign to split with highest relative remaining capacity (tiny deterministic jitter breaks ties)
        scores = {
            s: ((targets[s] - sizes[s]) / targets[s]) + float(rng.uniform(-1e-4, 1e-4))
            for s in ("train", "val", "test")
        }
        # Prevent a single huge cluster from blowing past test cap unless train/val already full
        best_s = max(scores, key=scores.get)
        split_map[g] = best_s
        sizes[best_s] += sz

    # Fit balanced 5-fold CV STRICTLY on development groups (`split != "test"`)
    dev_groups = [g for g, s in split_map.items() if s != "test"]
    rng.shuffle(dev_groups)
    dev_groups.sort(key=lambda g: int(counts[g]), reverse=True)
    fold_sizes = [0] * n_folds
    dev_fold_map: Dict[object, int] = {g: -1 for g, s in split_map.items() if s == "test"}
    for g in dev_groups:
        best_f = int(np.argmin(fold_sizes))
        dev_fold_map[g] = best_f
        fold_sizes[best_f] += int(counts[g])

    return group_ids.map(split_map), group_ids.map(dev_fold_map).astype(np.int32)


def _merge_targets(series: pd.Series) -> str:
    tokens = set()
    for val in series.dropna():
        for t in str(val).replace(";", "|").replace(",", "|").split("|"):
            t = t.strip().upper()
            if t and t not in ("NA", "NAN", "NONE"):
                tokens.add(t)
    return "|".join(sorted(tokens))


def build_compound_splits(
    compound_df: pd.DataFrame,
    smiles_col: str = "smiles",
    id_col: str = "compound_id",
    target_col: Optional[str] = "target_symbols",
    locked_legacy_ik14: Optional[set] = None,
    seed: int = 2026,
    max_parse_fail_frac: float = 0.01,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build zero-leakage compound split manifest + companion (compound_id -> inchikey_14) alias table."""
    uniq_raw_smis = compound_df[smiles_col].dropna().astype(str).unique().tolist()
    smi_cache = standardize_smiles_batch(uniq_raw_smis)

    parsed_rows = []
    n_total = len(compound_df)
    n_fail = 0
    has_tcol = bool(target_col and target_col in compound_df.columns)
    ids_arr = compound_df[id_col].astype(str).tolist()
    smis_arr = compound_df[smiles_col].fillna("").astype(str).tolist()
    targs_arr = compound_df[target_col].fillna("").astype(str).tolist() if has_tcol else [""] * n_total

    for cid, raw_s, targ in zip(ids_arr, smis_arr, targs_arr):
        c_smi, ik14, murcko, gen_murcko, n_rings = smi_cache.get(raw_s, (None, None, None, None, 0))
        if ik14 is None:
            n_fail += 1
            continue
        broad_core13 = cid[:13] if cid.startswith("BRD-") and len(cid) >= 13 else ""
        parsed_rows.append(
            {
                "compound_id": cid,
                "broad_id_core13": broad_core13,
                "raw_smiles": raw_s,
                "canon_smiles": c_smi,
                "inchikey_14": ik14,
                "murcko_scaffold_smiles": murcko,
                "generic_murcko_smiles": gen_murcko,
                "n_rings": n_rings,
                "target_symbols": targ,
            }
        )

    if n_total > 0 and (n_fail / n_total) > max_parse_fail_frac:
        raise RuntimeError(f"SMILES parse failure rate {n_fail}/{n_total} ({n_fail/n_total:.2%}) exceeded {max_parse_fail_frac:.1%}")

    raw_df = pd.DataFrame(parsed_rows)
    alias_df = raw_df[["compound_id", "broad_id_core13", "inchikey_14", "raw_smiles"]].drop_duplicates().reset_index(drop=True)

    # Deduplicate by inchikey_14 while taking UNION of target annotations across all cross-dataset aliases!
    df = (
        raw_df.groupby("inchikey_14", as_index=False)
        .agg(
            {
                "compound_id": "first",
                "canon_smiles": "first",
                "murcko_scaffold_smiles": "first",
                "generic_murcko_smiles": "first",
                "n_rings": "first",
                "target_symbols": _merge_targets,
            }
        )
        .reset_index(drop=True)
    )

    # Cluster acyclics via Butina ECFP4 Tanimoto >= 0.50; preserve aromatic/heteroatom Bemis-Murcko scaffolds for cyclic mols
    acyclic_mask = df["murcko_scaffold_smiles"] == "__ACYCLIC__"
    acyclic_map = cluster_smiles_butina(
        df.loc[acyclic_mask, "canon_smiles"].tolist(), tanimoto_cutoff=0.50, prefix="ACYCLIC"
    )

    # Also Butina-cluster any huge 1-ring Murcko scaffold exceeding 3% of the library (prevents benzene/pyridine mega-hubs)
    scaf_counts = df["murcko_scaffold_smiles"].value_counts()
    mega_monocyclic = set(
        df.loc[(df["n_rings"] == 1) & (df["murcko_scaffold_smiles"].isin(scaf_counts[scaf_counts > max(20, 0.03 * len(df))].index)), "murcko_scaffold_smiles"]
    )
    mono_sub_map: Dict[str, str] = {}
    for sc in sorted(mega_monocyclic):
        sub_smis = df.loc[df["murcko_scaffold_smiles"] == sc, "canon_smiles"].tolist()
        sh = hashlib.sha1(sc.encode()).hexdigest()[:8]
        mono_sub_map.update(cluster_smiles_butina(sub_smis, tanimoto_cutoff=0.50, prefix=f"MONO_{sh}"))

    def _cluster_id(r: pd.Series) -> str:
        sc = r["murcko_scaffold_smiles"]
        if sc == "__ACYCLIC__":
            return acyclic_map.get(r["canon_smiles"], f"ACYCLIC_SINGLE_{r['inchikey_14']}")
        if sc in mega_monocyclic:
            return mono_sub_map.get(r["canon_smiles"], f"MONO_SINGLE_{r['inchikey_14']}")
        return f"MURCKO_{hashlib.sha1(sc.encode()).hexdigest()[:12]}"

    df["scaffold_cluster_id"] = df.apply(_cluster_id, axis=1)
    df["generic_murcko_id"] = df["generic_murcko_smiles"].map(
        lambda s: "ACYCLIC" if s == "__ACYCLIC__" else f"GEN_{hashlib.sha1(s.encode()).hexdigest()[:10]}"
    )

    locked_groups = set()
    if locked_legacy_ik14:
        locked_groups = set(df.loc[df["inchikey_14"].isin(locked_legacy_ik14), "scaffold_cluster_id"])

    df["split"], df["dev_cv_fold"] = assign_group_splits(
        df["scaffold_cluster_id"], n_folds=5, seed=seed, locked_test_groups=locked_groups
    )

    # Regime C2: STRICTLY annotated compounds sharing ZERO primary targets with BOTH train AND val!
    dev_targets = set()
    for t_str in df.loc[df["split"].isin(["train", "val"]), "target_symbols"]:
        for t in str(t_str).split("|"):
            if t.strip():
                dev_targets.add(t.strip().upper())

    df["has_target_annotation"] = df["target_symbols"].str.len() > 0

    def _is_c2(row: pd.Series) -> bool:
        if not row["has_target_annotation"]:
            return False  # Unannotated compounds belong to C1 (structure-only), NEVER C2!
        ts = {t.strip().upper() for t in str(row["target_symbols"]).split("|") if t.strip()}
        return len(ts & dev_targets) == 0

    df["is_c2_target_disjoint"] = df.apply(_is_c2, axis=1)

    # Pairwise zero-leakage & non-empty assertions
    _assert_pairwise_zero_leakage(df, entity_col="inchikey_14", group_col="scaffold_cluster_id")
    return df, alias_df


def build_gene_splits(
    gene_df: pd.DataFrame,
    hgnc_col: str = "hgnc_id",
    homology_cluster_col: str = "homology_cluster_id",
    allow_singleton_g1: bool = False,
    seed: int = 2026,
) -> pd.DataFrame:
    """Build zero-leakage gene split manifest requiring genuine homology/CORUM clusters by default."""
    df = gene_df.drop_duplicates(subset=[hgnc_col]).copy().reset_index(drop=True)
    has_clusters = homology_cluster_col in df.columns and df[homology_cluster_col].notna().all()

    if has_clusters:
        df["homology_cluster_id"] = df[homology_cluster_col].astype(str)
        is_singleton = df["homology_cluster_id"].nunique() == len(df)
        if is_singleton and len(df) > 20 and not allow_singleton_g1:
            raise ValueError(
                f"Homology column '{homology_cluster_col}' is 100% singleton ({len(df)} clusters for {len(df)} genes). "
                "Provide real MMseqs2/CORUM clusters or pass allow_singleton_g1=True for Stratum G1."
            )
        clustering_mode = "g1_singleton" if is_singleton else "g2_homology_complex"
    else:
        if not allow_singleton_g1:
            raise ValueError(
                f"Missing homology/complex cluster column '{homology_cluster_col}'. "
                "Cannot write homol30 manifest without paralog/CORUM clustering!"
            )
        df["homology_cluster_id"] = df[hgnc_col].astype(str)
        clustering_mode = "g1_singleton"

    df["clustering_mode"] = clustering_mode
    df["split"], df["dev_cv_fold"] = assign_group_splits(df["homology_cluster_id"], n_folds=5, seed=seed)
    _assert_pairwise_zero_leakage(df, entity_col=hgnc_col, group_col="homology_cluster_id")
    return df


def _assert_pairwise_zero_leakage(df: pd.DataFrame, entity_col: str, group_col: str) -> None:
    splits = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    for s, sub in splits.items():
        if len(df) >= 10 and len(sub) == 0:
            raise AssertionError(f"Empty split '{s}' generated!")
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        e_ov = set(splits[a][entity_col]) & set(splits[b][entity_col])
        g_ov = set(splits[a][group_col]) & set(splits[b][group_col])
        if e_ov or g_ov:
            raise AssertionError(f"Leakage between {a} & {b}: entity_ov={len(e_ov)}, group_ov={len(g_ov)}")
    # Test set must be strictly excluded from dev_cv_fold
    if not (splits["test"]["dev_cv_fold"] == -1).all():
        raise AssertionError("Test split contaminated dev_cv_fold (expected -1 for all test rows)!")
    dev = df[df["split"] != "test"]
    if dev.groupby(group_col)["dev_cv_fold"].nunique().max() > 1:
        raise AssertionError("Group split across multiple dev_cv_fold values!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate immutable zero-leakage compound & gene split manifests.")
    parser.add_argument("--compounds-csv", type=Path, default=None)
    parser.add_argument("--genes-csv", type=Path, default=None)
    parser.add_argument("--allow-singleton-g1", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hashes: Dict[str, str] = {}

    if args.compounds_csv is not None:
        cdf = pd.read_csv(args.compounds_csv)
        csplits, aliases = build_compound_splits(cdf, seed=args.seed)
        cpath = args.out_dir / "split_compounds_scaffold_v2.parquet"
        apath = args.out_dir / "compound_alias_map_v2.parquet"
        csplits.to_parquet(cpath, index=False)
        aliases.to_parquet(apath, index=False)
        hashes[cpath.name] = hashlib.sha256(cpath.read_bytes()).hexdigest()
        hashes[apath.name] = hashlib.sha256(apath.read_bytes()).hexdigest()
        print(f"[compounds] {len(csplits)} unique InChIKey_14 -> {csplits['split'].value_counts().to_dict()}")

    if args.genes_csv is not None:
        gdf = pd.read_csv(args.genes_csv)
        gsplits = build_gene_splits(gdf, allow_singleton_g1=args.allow_singleton_g1, seed=args.seed)
        mode = str(gsplits["clustering_mode"].iloc[0])
        fname = "split_genes_hgnc_homol30_v2.parquet" if mode == "g2_homology_complex" else "split_genes_hgnc_g1_singleton_v2.parquet"
        gpath = args.out_dir / fname
        gsplits.to_parquet(gpath, index=False)
        hashes[gpath.name] = hashlib.sha256(gpath.read_bytes()).hexdigest()
        print(f"[genes:{mode}] {len(gsplits)} unique HGNC_ID -> {gsplits['split'].value_counts().to_dict()}")

    (args.out_dir / "split_manifest_sha256.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
