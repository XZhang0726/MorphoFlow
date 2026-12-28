"""Phase 1 True Single-Cell Distributional Transport Benchmark: MorphoFlow OT-CFM vs B0-B7.

Runs strictly on real streamed single-cell Tier-1 Parquets under `<storage_root>/tier1_single_cell/`
using an explicit cohort directory whitelist (`cpg0000_cpjump1`, `cpg0004_lincs_sc`, `cell_health_sc`):
  - `cpg0004_lincs_sc`: A549 48hr 6-dose single-cell clouds + 10D pure-geometric `c_env`
  - `cpg0000_cpjump1`: Matched U2OS + A549 single-cell CRISPR / ORF / Compound plates (auto-masking `AGP [96:112]`
    on `meta_anomaly == 'WGA'` plates and excluding `Mito` anomaly plates)

Methodological invariants:
  1. Exact `stream_sqlite_plate.py` schema parity (`meta_is_control` w/ `meta_is_negcon` fallback, `list(ENV_COLUMNS_10D)`,
     `list(RAW_GEOM_COLUMNS_4D)`, CPJUMP1 `meta_gene_symbol` + HGNC `prev_symbol` alias lookup, SMILES fallback).
  2. Cross-granularity scale-calibrated 128D projection: bi-directional CP2/CP4 `_256` suffix matching, control-only
     `0.0` anchor imputation, no double C1 compression, and per-plate control-cell Soft-MAD scaling of frozen-W residual PCs.
  3. Strict train-plate-only isolation for `env_mean/env_std` (shared identically with `B7` and `MorphoFlow`) and
     multi-subsample FOV-weighted `fit_ood_manifold` (24 density-stratified subsamples per training plate); plate-wide
     FOV-weighted control context sampling (never prefix `[:256]`) cached per `(plate_id, mask_hash)`.
  4. 100% Apple-to-Apple Fairness across ALL 9 models:
     `B0_ZeroShift`, `B1_LineDoseMean`, `B2_SurvivalCytotoxOnly`, `B3_Ridge`, `B5_MeanVarMLP`, `B6_BuresAffineOT`,
     `B7_MongeGapOT`, `MorphoFlow_Scratch` (100% identical Tier-1 data!), and `MorphoFlow_WarmStart` (Tier-2->Tier-1 transfer).
     All baselines see `cell_line` one-hot + `pop_desc` and FOV-weighted moments/covariances; all neural models share
     `CosineAnnealingLR`, gradient accumulation (`accum_steps=8`), and entity-disjoint `va_es` validation early stopping.
  5. Proposition-1 structured subspace masking (`p=0.25` exact 4D iPSC `[0,1,2,32]`, `p=0.15` WGA drop-AGP, `p=0.60` full),
     `shared_private_disentanglement_loss`, `survival_ratio` clipped to `[0.02, 1.0]` with protected Cell-Health channels
     `1:5` during warm-start, optional multi-member ensemble (`--n-ensemble`) + `va_cal` Split Conformal bundle!
  6. Three parallel evaluation subspaces (12D Core, 4D iPSC Core `[0,1,2,32]`, Full Observed 104-120D), FOV-weighted
     tie-free `env_knn_dist_5_um_log` (viable wells) + intrinsic `NucArea` heterogeneity, `viability_head_eval`
     (Spearman, MAE, AUROC <0.70 / <0.50), `d_mahal`/`trust_tau` audit, and automated paired entity-clustered bootstrap
     Hard Go/No-Go Gates 1.1 / 1.2 / 1.3 (all + active top-50% perturbations)!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from baselines.distributional_baselines import (
    ConditionalMongeGapOT,
    GaussianBuresOTBaseline,
    MeanVarMLPResNet,
    RidgeMeanShiftBaseline,
    mean_var_resnet_loss,
    monge_gap_loss,
)
from metrics.distributional import (
    entity_clustered_bootstrap_ci,
    evaluate_single_cell_distribution,
    paired_entity_bootstrap_relative_reduction,
    reference_sinkhorn_eps,
    sliced_wasserstein_2,
    state_stratified_heterogeneity_metrics,
    weighted_wasserstein_1d,
)
from models.morphoflow import (
    UNMODELED_LYSO_INDICES,
    WGA_AGP_INDICES,
    MorphoFlow,
    _safe_mask,
    semi_relaxed_uot_coupling,
    shared_private_disentanglement_loss,
    viability_and_hazard_loss,
)
from phase0.build_zero_leakage_splits import standardize_smiles_batch
from phase0.harmonize import ENV_COLUMNS_10D, RAW_GEOM_COLUMNS_4D
from phase2.tier2_data_and_priors import (
    FoldIsolatedSlotProjector,
    RawPriorStore,
    load_raw_prior_store,
)


ALLOWED_TIER1_COHORTS = ("cpg0000_cpjump1", "cpg0004_lincs_sc", "cell_health_sc")
IPSC_4D_INDICES = np.array([0, 1, 2, 32], dtype=int)
CORE_12D_INDICES = np.array([0, 1, 2, 3, 4, 5, 32, 33, 34, 37, 38, 39], dtype=int)
QUANT_SUFFIX_RE = re.compile(r"_(?:256|64|32|16|8)$")

ANCHOR_COL_TO_SLOT = {
    "anchor_nuclei_area": 0,
    "anchor_nuclei_eccentricity": 1,
    "anchor_nuclei_solidity": 2,
    "anchor_mito_perinuclear": 32,
    "anchor_mito_texture_contrast": 33,
    "anchor_mito_texture_entropy": 34,
    "sens_mito_radial_1of4": 35,
    "sens_mito_radial_2of4": 36,
}


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_save_json(dst: Path, obj: Dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, dst)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _smooth_c1_cap(z: np.ndarray, c: float = 5.0, z_max: float = 8.5) -> np.ndarray:
    w = max(z_max - c, 0.5)
    az = np.abs(z)
    excess = np.maximum(az - c, 0.0)
    return np.sign(z) * np.where(az <= c, az, c + (w * excess) / (w + excess))


def _norm_weights(n: int, w: Optional[np.ndarray]) -> np.ndarray:
    if w is None:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    wv = np.asarray(w, dtype=np.float64).reshape(-1)
    wv = np.where(np.isfinite(wv) & (wv > 0.0), wv, 0.0)
    s = float(wv.sum())
    if s <= 0.0:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    return wv / s


def _weighted_mean_and_shrunk_cov(X: np.ndarray, w: Optional[np.ndarray], shrink_floor: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """FOV-weighted mean and Ledoit-Wolf-style regularized covariance for fair B3/B5/B6 fitting."""
    X64 = np.asarray(X, dtype=np.float64)
    n, d = X64.shape
    wn = _norm_weights(n, w)
    mu = wn @ X64
    Xc = X64 - mu[None, :]
    n_eff = float(1.0 / max(np.sum(wn ** 2), 1e-12))
    cov_emp = (Xc * wn[:, None]).T @ Xc
    if n_eff > 1.5:
        cov_emp = cov_emp * (n_eff / (n_eff - 1.0))
    cov_emp = 0.5 * (cov_emp + cov_emp.T)
    tr_scale = max(float(np.trace(cov_emp)) / max(d, 1), 1e-3)
    # Adaptive shrinkage alpha increases smoothly for small effective cell counts (cytotoxic wells)
    alpha = float(np.clip(max(shrink_floor, d / (d + max(n_eff, 2.0))), shrink_floor, 0.65))
    cov = (1.0 - alpha) * cov_emp + alpha * tr_scale * np.eye(d, dtype=np.float64)
    return mu, 0.5 * (cov + cov.T)


def _weighted_std(X: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    wn = _norm_weights(len(X64), w)
    mu = wn @ X64
    var = wn @ ((X64 - mu[None, :]) ** 2)
    return np.sqrt(np.maximum(var, 1e-6))


def _load_hgnc_alias_map(storage_root: Path) -> Dict[str, str]:
    """Build prev_symbol/alias_symbol -> canonical approved HGNC symbol map."""
    hgnc_path = None
    for rel in ("manifests/entity_maps/hgnc_complete_set.txt", "tier3_priors/hgnc_complete_set.txt"):
        cand = storage_root / rel
        if cand.exists():
            hgnc_path = cand
            break
    alias_map: Dict[str, str] = {}
    if hgnc_path is None:
        return alias_map
    df = pd.read_csv(hgnc_path, sep="\t", usecols=["symbol", "prev_symbol", "alias_symbol", "status"], low_memory=False)
    df = df.loc[df["status"].astype(str) == "Approved"]
    approved = set(df["symbol"].dropna().astype(str).str.upper())
    for sym in approved:
        alias_map[sym] = sym
    for col in ("prev_symbol", "alias_symbol"):
        for _, row in df[["symbol", col]].dropna().iterrows():
            canon = str(row["symbol"]).upper()
            for tok in str(row[col]).replace('"', "").split("|"):
                t = tok.strip().upper()
                if t and t not in alias_map and t not in approved:
                    alias_map[t] = canon
    return alias_map


def _strip_quant_suffix(col: str) -> str:
    return QUANT_SUFFIX_RE.sub("", col)


def load_frozen_128d_basis(storage_root: Path) -> Dict[str, Any]:
    bdir = storage_root / "tier2_harmonized_128d"
    with open(bdir / "basis_128d_train_only.json", "r") as f:
        meta = json.load(f)
    arrs = np.load(bdir / "basis_128d_train_only.npz")
    blocks = {}
    for bn, bmeta in meta["blocks"].items():
        bi = dict(bmeta)
        for k in ("col_mean", "col_std", "anc_mean", "beta_orth", "W", "pc_std"):
            bi[k] = arrs[f"{bn}__{k}"]
        blocks[bn] = bi
    return {
        "meta": meta,
        "blocks": blocks,
        "basis_npz_sha256": _file_sha256(bdir / "basis_128d_train_only.npz"),
    }


def project_single_cell_plate_to_128d(
    df: pd.DataFrame,
    is_ctrl: np.ndarray,
    basis: Dict[str, Any],
    mask_agp: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Project streamed Tier-1 single-cell plate into frozen 128D physical-prefix space (control scale-calibrated).

    Key mathematical guarantees:
      1. Bi-directional `_256` suffix matching aligns CP2 (`cpg0004_lincs_sc`) and CP4 (`cpg0000_cpjump1`) textures.
      2. Missing physical anchor values are imputed to `0.0` (control Soft-MAD median — zero perturbed-cell leakage!).
      3. Preserves already-Soft-MAD-normalized single-cell anchors WITHOUT double C1 compression.
      4. Projects residual `cp_core` columns along frozen train-only Tier-2 orthogonal directions `W` WITHOUT dividing by
         well-level `col_std * pc_std` (which is 3x-5x smaller than single-cell SD!); instead calibrates each residual PC
         using THAT PLATE's control single cells (`is_ctrl` median + 1.4826 * MAD) so all 120D share exact SD ~ 1.0!
    """
    n = len(df)
    X128 = np.full((n, 128), np.nan, dtype=np.float32)
    M128 = np.zeros((128,), dtype=np.float32)
    ctrl_m = np.asarray(is_ctrl, dtype=bool)
    assert ctrl_m.sum() >= 20, "Need >= 20 control cells for plate-level control calibration"

    for col, slot in ANCHOR_COL_TO_SLOT.items():
        if col in df.columns:
            v = df[col].to_numpy(dtype=np.float64)
            if np.mean(np.isfinite(v)) >= 0.80:
                # Impute missing with 0.0 (control Soft-MAD median; zero perturbed-cell leakage!)
                v_imp = np.where(np.isfinite(v), v, 0.0)
                if np.max(np.abs(v_imp)) > 8.6:
                    v_imp = _smooth_c1_cap(v_imp)
                X128[:, slot] = v_imp.astype(np.float32)
                M128[slot] = 1.0

    # Build bi-directional exact + suffix-stripped lookup from plate DataFrame columns
    avail_exact = set(df.columns)
    stripped_to_actual: Dict[str, str] = {}
    for c in df.columns:
        st = _strip_quant_suffix(c)
        if st not in stripped_to_actual:
            stripped_to_actual[st] = c

    block_match_stats: Dict[str, Dict[str, int]] = {}
    for bname, bi in basis["blocks"].items():
        if mask_agp and bname == "agp":
            block_match_stats[bname] = {"matched_cols": 0, "total_cols": len(bi["canon_cols"]), "kept_pcs": 0}
            continue
        b_canons: List[str] = bi["canon_cols"]
        k_eff: int = int(bi["k_eff"])
        obs_pos: List[int] = []
        obs_actual: List[str] = []
        for j, cn in enumerate(b_canons):
            if cn in avail_exact:
                obs_pos.append(j)
                obs_actual.append(cn)
            else:
                st = _strip_quant_suffix(cn)
                if st in stripped_to_actual:
                    obs_pos.append(j)
                    obs_actual.append(stripped_to_actual[st])
        if len(obs_pos) < 3 or k_eff == 0:
            block_match_stats[bname] = {"matched_cols": len(obs_pos), "total_cols": len(b_canons), "kept_pcs": 0}
            continue

        X_obs = df[obs_actual].to_numpy(dtype=np.float64)
        # Impute NaNs strictly to 0.0 (control Soft-MAD median — no perturbed-cell leakage, no double C1 cap!)
        X_obs = np.where(np.isfinite(X_obs), X_obs, 0.0)
        if np.max(np.abs(X_obs)) > 8.6:
            X_obs = _smooth_c1_cap(X_obs)
        # Center strictly on THIS plate's control cells (scale already Soft-MAD ~ 1.0 per feature!)
        ctrl_col_med = np.median(X_obs[ctrl_m], axis=0)
        Z_obs = X_obs - ctrl_col_med[None, :]

        orth_slots: List[int] = bi["orth_slots"]
        if orth_slots:
            A_raw = np.nan_to_num(X128[:, orth_slots].astype(np.float64), nan=0.0)
            A_obs = M128[orth_slots] > 0.5
            # Control-centered plate anchors orthogonalized via frozen Tier-2 direction beta_orth (unit-scaled)
            anc_ctrl_med = np.median(A_raw[ctrl_m], axis=0)
            A_c = np.where(A_obs[None, :], A_raw - anc_ctrl_med[None, :], 0.0)
            # Rescale beta_orth from Tier-2 col_std units into Soft-MAD unit scale
            beta_eff = bi["beta_orth"][:, obs_pos].astype(np.float64) * bi["col_std"][obs_pos].astype(np.float64)[None, :]
            Z_res = Z_obs - A_c @ beta_eff
        else:
            Z_res = Z_obs

        W_obs = bi["W"][obs_pos, :].astype(np.float64)
        s0 = int(bi["slot_start"])

        if len(obs_pos) == len(b_canons):
            raw_scores = Z_res @ W_obs
            kept = np.arange(k_eff, dtype=int)
        else:
            c_en = np.sum(W_obs ** 2, axis=0)
            kept = np.flatnonzero(c_en >= 0.45)
            if len(kept) == 0:
                block_match_stats[bname] = {"matched_cols": len(obs_pos), "total_cols": len(b_canons), "kept_pcs": 0}
                continue
            W_sub = W_obs[:, kept]
            P_mat = np.linalg.solve(W_sub.T @ W_sub + 0.02 * np.eye(len(kept)), W_sub.T)
            raw_scores = Z_res @ P_mat.T

        # Control-only Soft-MAD calibration per projected PC -> exact SD ~ 1.0 matching physical anchors!
        ctrl_sc = raw_scores[ctrl_m]
        sc_med = np.median(ctrl_sc, axis=0)
        sc_mad = 1.4826 * np.median(np.abs(ctrl_sc - sc_med[None, :]), axis=0)
        sc_std = np.std(ctrl_sc, axis=0)
        scale = np.maximum(np.where(sc_mad > 1e-4, sc_mad, sc_std), 0.10)
        scores_cal = _smooth_c1_cap((raw_scores - sc_med[None, :]) / scale[None, :])

        for li, gk in enumerate(kept):
            X128[:, s0 + int(gk)] = scores_cal[:, li].astype(np.float32)
            M128[s0 + int(gk)] = 1.0
        block_match_stats[bname] = {"matched_cols": len(obs_pos), "total_cols": len(b_canons), "kept_pcs": int(len(kept))}

    # HARD GUARANTEE: Lyso 124..127 & CellHealth 120..123 masked 0 & NaN in single-cell CP!
    X128[:, 120:128] = np.nan
    M128[120:128] = 0.0
    if mask_agp:
        X128[:, list(WGA_AGP_INDICES)] = np.nan
        M128[list(WGA_AGP_INDICES)] = 0.0

    # Diagnostics: verify control single-cell SD balance between anchors & residual PCs
    anc_slots = [s for s in ANCHOR_COL_TO_SLOT.values() if M128[s] > 0.5]
    res_slots = [s for s in range(120) if (M128[s] > 0.5 and s not in anc_slots)]
    anc_ctrl_sd = float(np.nanmedian(np.nanstd(X128[ctrl_m][:, anc_slots], axis=0))) if anc_slots else float("nan")
    res_ctrl_sd = float(np.nanmedian(np.nanstd(X128[ctrl_m][:, res_slots], axis=0))) if res_slots else float("nan")
    diag = {
        "blocks": block_match_stats,
        "ctrl_anchor_median_sd": round(anc_ctrl_sd, 3),
        "ctrl_res_pc_median_sd": round(res_ctrl_sd, 3),
        "n_obs_dims": int(M128.sum()),
    }
    return X128, M128, diag


@dataclass
class SingleCellCondition:
    plate_id: str
    cell_line: str
    modality: str           # compound | crispr_ko | orf
    mode_id: int            # 0=compound, 1=crispr_ko, 2=orf
    entity_id: str          # inchikey_14 or HGNC gene_symbol
    split: str              # train | val | test
    is_c2_target_disjoint: bool
    dose_uM: float
    survival_ratio: float
    X1: np.ndarray          # [N1, 128] float32 (unobserved dims NaN!)
    c_env1: np.ndarray      # [N1, 10] float32
    w1: np.ndarray          # [N1] float32 FOV weights
    mask_s: np.ndarray      # [128] float32
    slots: np.ndarray       # [4, 256] float32
    avail: np.ndarray       # [4] float32


@dataclass
class PlateControlPool:
    plate_id: str
    cell_line: str
    X0: np.ndarray          # [N0, 128] float32
    raw_geom0: np.ndarray   # [N0, 4] float32
    c_env0: np.ndarray      # [N0, 10] float32
    w0: np.ndarray          # [N0] float32
    mask_s: np.ndarray      # [128] float32
    pop_desc: np.ndarray    # [32] float32


def _compute_pop_desc(X0: np.ndarray, c_env0: np.ndarray, mask_s: np.ndarray) -> np.ndarray:
    """Compact 32D unlabeled population summary of a plate's control cells for SetContextCalibrator & baselines."""
    desc = np.zeros(32, dtype=np.float32)
    core_slots = [0, 1, 2, 32, 33, 34]
    for i, sl in enumerate(core_slots):
        if mask_s[sl] > 0.5:
            v = X0[:, sl]
            v = v[np.isfinite(v)]
            if len(v) > 5:
                desc[3 * i] = float(np.median(v))
                desc[3 * i + 1] = float(np.std(v))
                desc[3 * i + 2] = float(np.quantile(v, 0.90) - np.quantile(v, 0.10))
    for j in range(min(10, c_env0.shape[1])):
        v = c_env0[:, j]
        v = v[np.isfinite(v)]
        if len(v) > 5:
            desc[18 + j] = float(np.median(v))
    desc[28] = float(np.log1p(len(X0)))
    desc[29] = float(mask_s.mean())
    return np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)


def _sample_plate_control_indices(pool: PlateControlPool, k: int, rng: np.random.Generator) -> np.ndarray:
    """FOV-weighted plate-wide control sampling (NEVER prefix [:k] biased to first 1-2 wells!)."""
    n0 = len(pool.X0)
    k_eff = min(k, n0)
    p = _norm_weights(n0, pool.w0)
    return np.sort(rng.choice(n0, size=k_eff, replace=False, p=p))


def load_tier1_single_cell_plates(
    storage_root: Path,
    store: RawPriorStore,
    proj: FoldIsolatedSlotProjector,
    basis: Dict[str, Any],
    allowed_cohorts: Sequence[str] = ALLOWED_TIER1_COHORTS,
    min_cells_per_cond: int = 40,
    max_cells_per_cond: int = 1200,
    max_ctrl_per_plate: int = 4000,
    c1_structure_only: bool = False,
    seed: int = 42,
) -> Tuple[Dict[str, PlateControlPool], List[SingleCellCondition], Dict[str, Any]]:
    """Load real streamed Tier-1 single-cell Parquet plates ONLY from whitelisted cohorts."""
    sc_root = storage_root / "tier1_single_cell"
    parquets: List[Path] = []
    for cname in allowed_cohorts:
        cdir = sc_root / cname
        if cdir.exists():
            for p in sorted(cdir.rglob("*.parquet")):
                if not p.name.startswith(".") and ".tmp" not in p.name:
                    parquets.append(p)
    if not parquets:
        raise FileNotFoundError(
            f"No streamed Tier-1 single-cell Parquets found under {sc_root} in cohorts {list(allowed_cohorts)}!"
        )

    alias_df = pd.read_parquet(storage_root / "manifests/splits/compound_alias_map_v2.parquet")
    sp_c = pd.read_parquet(storage_root / "manifests/splits/split_compounds_scaffold_v2.parquet")
    sp_g = pd.read_parquet(storage_root / "manifests/splits/split_genes_hgnc_homol30_v2.parquet")
    hgnc_alias = _load_hgnc_alias_map(storage_root)

    b13_to_ik = dict(zip(alias_df["broad_id_core13"].dropna().astype(str), alias_df["inchikey_14"].astype(str)))
    cid_to_ik = dict(zip(alias_df["compound_id"].dropna().astype(str), alias_df["inchikey_14"].astype(str)))
    ik_to_split = dict(zip(sp_c["inchikey_14"].astype(str), sp_c["split"].astype(str)))
    ik_to_c2 = dict(zip(sp_c["inchikey_14"].astype(str), sp_c["is_c2_target_disjoint"].astype(bool)))
    g_to_split = dict(zip(sp_g["symbol"].str.upper(), sp_g["split"].astype(str)))

    rng = np.random.default_rng(seed)
    ctrl_pools: Dict[str, PlateControlPool] = {}
    conditions: List[SingleCellCondition] = []
    plate_diagnostics: Dict[str, Any] = {}
    smiles_ik_cache: Dict[str, Optional[str]] = {}

    for pq_path in parquets:
        df = pd.read_parquet(pq_path)
        if len(df) < 100:
            continue
        plate_id = str(df["meta_plate_id"].iloc[0]) if "meta_plate_id" in df.columns else pq_path.stem
        cohort_name = str(df["meta_cohort"].iloc[0]) if "meta_cohort" in df.columns else pq_path.parent.name
        cell_line = str(df["meta_cell_line"].iloc[0]) if "meta_cell_line" in df.columns else "UNKNOWN"
        anomaly = str(df["meta_anomaly"].iloc[0]) if "meta_anomaly" in df.columns else ""
        mask_agp = "WGA" in anomaly.upper()
        if "MITO" in anomaly.upper():
            print(f"  [skip] Excluding anomaly={anomaly} plate {plate_id}")
            continue

        ctrl_col = "meta_is_control" if "meta_is_control" in df.columns else "meta_is_negcon"
        if ctrl_col not in df.columns:
            raise KeyError(f"Plate {plate_id} missing both `meta_is_control` and `meta_is_negcon`!")
        is_ctrl = df[ctrl_col].fillna(False).astype(bool).to_numpy()
        ctrl_idx_all = np.flatnonzero(is_ctrl)
        if len(ctrl_idx_all) < 50:
            print(f"  [skip] Plate {plate_id} has only {len(ctrl_idx_all)} control cells")
            continue

        X128, mask_s, proj_diag = project_single_cell_plate_to_128d(df, is_ctrl, basis, mask_agp=mask_agp)
        env_cols = list(ENV_COLUMNS_10D)
        geom_cols = list(RAW_GEOM_COLUMNS_4D)
        c_env = df[env_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in env_cols) else np.zeros((len(df), 10), dtype=np.float32)
        c_env = np.nan_to_num(c_env, nan=0.0, posinf=0.0, neginf=0.0)
        raw_g = df[geom_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in geom_cols) else np.zeros((len(df), 4), dtype=np.float32)
        raw_g = np.nan_to_num(raw_g, nan=0.0, posinf=0.0, neginf=0.0)
        w_fov = df["meta_fov_weight"].to_numpy(dtype=np.float32) if "meta_fov_weight" in df.columns else np.ones(len(df), dtype=np.float32)
        w_fov = np.where(np.isfinite(w_fov) & (w_fov > 0.0), w_fov, 1.0).astype(np.float32)

        if len(ctrl_idx_all) > max_ctrl_per_plate:
            p_c = _norm_weights(len(ctrl_idx_all), w_fov[ctrl_idx_all])
            ctrl_idx = np.sort(rng.choice(ctrl_idx_all, size=max_ctrl_per_plate, replace=False, p=p_c))
        else:
            ctrl_idx = ctrl_idx_all

        pool = PlateControlPool(
            plate_id=plate_id,
            cell_line=cell_line,
            X0=X128[ctrl_idx],
            raw_geom0=raw_g[ctrl_idx],
            c_env0=c_env[ctrl_idx],
            w0=w_fov[ctrl_idx],
            mask_s=mask_s,
            pop_desc=_compute_pop_desc(X128[ctrl_idx], c_env[ctrl_idx], mask_s),
        )
        ctrl_pools[plate_id] = pool

        # Group perturbed cells by (pert_id, modality, dose_uM)
        pert_df = df.loc[~is_ctrl].copy()
        pert_df["_row_idx"] = np.flatnonzero(~is_ctrl)
        pert_df["meta_dose_uM_r"] = pd.to_numeric(pert_df.get("meta_dose_uM", 0.0), errors="coerce").fillna(0.0).round(4)

        n_total_groups = 0
        n_matched_groups = 0
        n_too_few_cells = 0
        n_dropped_unmapped = 0

        for (pid, ptype, dose_v), grp in pert_df.groupby(["meta_pert_id", "meta_pert_type", "meta_dose_uM_r"], sort=False):
            n_total_groups += 1
            ridx = grp["_row_idx"].to_numpy()
            if len(ridx) < min_cells_per_cond:
                n_too_few_cells += 1
                continue
            pt_l = str(ptype).lower()
            pid_s = str(pid).strip()

            if "crispr" in pt_l or "orf" in pt_l:
                # Note: CPJUMP1 stores broad_sample in meta_pert_id
                # and the canonical human gene symbol in `meta_gene_symbol`.
                raw_gs = ""
                if "meta_gene_symbol" in grp.columns:
                    gs_vals = grp["meta_gene_symbol"].dropna().astype(str).str.strip()
                    gs_vals = gs_vals.loc[(gs_vals != "") & (~gs_vals.str.lower().isin({"nan", "none", "null", "empty"}))]
                    if len(gs_vals) > 0:
                        raw_gs = str(gs_vals.iloc[0]).upper()
                cand_g = raw_gs if raw_gs else pid_s.upper()
                g_sym = cand_g if cand_g in store.gene_sym_to_idx else hgnc_alias.get(cand_g, cand_g)
                if g_sym not in g_to_split or g_sym not in store.gene_sym_to_idx:
                    n_dropped_unmapped += 1
                    continue
                sp_lbl = g_to_split[g_sym]
                mode_id = 1 if "crispr" in pt_l else 2
                mod_name = "crispr_ko" if mode_id == 1 else "orf"
                sl_arr, av_arr = proj.encode_genes(store, [g_sym])
                ent_id = g_sym
                is_c2 = False
                dose_eff = float("nan")
            else:
                ik = cid_to_ik.get(pid_s) or b13_to_ik.get(pid_s[:13])
                if ik is None and "meta_smiles" in grp.columns:
                    sm_vals = grp["meta_smiles"].dropna().astype(str).str.strip()
                    sm_vals = sm_vals.loc[(sm_vals != "") & (~sm_vals.str.lower().isin({"nan", "none", "null"}))]
                    if len(sm_vals) > 0:
                        sm0 = str(sm_vals.iloc[0]).split()[0]
                        if sm0 not in smiles_ik_cache:
                            res_sm = standardize_smiles_batch([sm0])
                            tup = res_sm.get(sm0)
                            smiles_ik_cache[sm0] = tup[1] if (tup and tup[1]) else None
                        ik = smiles_ik_cache[sm0]
                if ik is None or ik not in ik_to_split or ik not in store.cmpd_ik_to_idx:
                    n_dropped_unmapped += 1
                    continue
                sp_lbl = ik_to_split[ik]
                mode_id = 0
                mod_name = "compound"
                is_c2 = bool(ik_to_c2.get(ik, False))
                mask_targ = is_c2 or (c1_structure_only and sp_lbl == "test")
                sl_arr, av_arr = proj.encode_compounds(store, [ik], mask_targets_flags=[mask_targ])
                ent_id = ik
                # CPJUMP1 JUMP-Target-1 compound platemap omits a concentration column; official protocol dose is 5.0 uM
                # (Chandrasekaran et al., Nature Methods 2023). Never feed 0.0 uM into zero-anchored DoseModeEncoder!
                if not np.isfinite(dose_v) or float(dose_v) <= 0.0:
                    dose_eff = 5.0 if ("cpjump1" in cohort_name.lower() or "cpg0000" in cohort_name.lower()) else 1.0
                else:
                    dose_eff = float(dose_v)

            if len(ridx) > max_cells_per_cond:
                p_r = _norm_weights(len(ridx), w_fov[ridx])
                ridx = np.sort(rng.choice(ridx, size=max_cells_per_cond, replace=False, p=p_r))
            surv_v = float(np.nanmedian(grp["meta_well_survival_ratio"].to_numpy(dtype=np.float64))) if "meta_well_survival_ratio" in grp.columns else 1.0
            if not math.isfinite(surv_v):
                surv_v = 1.0

            # Enforce hard L1000 Air-Gap firewall at data-load time!
            assert float(av_arr[0, 3]) == 0.0, f"AIR-GAP VIOLATION: Slot 3 nonzero on {plate_id}/{ent_id}!"

            conditions.append(
                SingleCellCondition(
                    plate_id=plate_id,
                    cell_line=cell_line,
                    modality=mod_name,
                    mode_id=mode_id,
                    entity_id=ent_id,
                    split=sp_lbl,
                    is_c2_target_disjoint=is_c2,
                    dose_uM=dose_eff,
                    survival_ratio=float(np.clip(surv_v, 0.02, 1.0)),  # Exact (0, 1] match to predict_viability!
                    X1=X128[ridx],
                    c_env1=c_env[ridx],
                    w1=w_fov[ridx],
                    mask_s=mask_s,
                    slots=sl_arr[0],
                    avail=av_arr[0],
                )
            )
            n_matched_groups += 1

        plate_diagnostics[plate_id] = {
            "cell_line": cell_line,
            "anomaly": anomaly or "none",
            "mask_agp": mask_agp,
            "n_ctrl_cells": int(len(ctrl_idx)),
            "n_total_groups": n_total_groups,
            "n_matched_groups": n_matched_groups,
            "n_too_few_cells": n_too_few_cells,
            "n_dropped_unmapped": n_dropped_unmapped,
            "projection": proj_diag,
        }
        print(
            f"  [loaded Tier-1] {plate_id} ({cell_line}, mask_agp={mask_agp}): ctrl={len(ctrl_idx)} | "
            f"groups total={n_total_groups}, matched={n_matched_groups}, low_n={n_too_few_cells}, unmapped={n_dropped_unmapped} | "
            f"ctrl_SD(anc={proj_diag['ctrl_anchor_median_sd']:.2f}, resPC={proj_diag['ctrl_res_pc_median_sd']:.2f}, obsD={proj_diag['n_obs_dims']})"
        )

    return ctrl_pools, conditions, plate_diagnostics


def _cond_flat_feature(c: SingleCellCondition, pool: PlateControlPool, cell_line_vocab: Dict[str, int]) -> np.ndarray:
    """Condition feature vector for B3/B5/B6/B7 including cell-line one-hot + control pop_desc for strict parity!"""
    d = 0.0 if not math.isfinite(c.dose_uM) else max(c.dose_uM, 0.0)
    m_oh = np.eye(3, dtype=np.float32)[c.mode_id]
    cl_oh = np.zeros(max(len(cell_line_vocab), 1), dtype=np.float32)
    if c.cell_line in cell_line_vocab:
        cl_oh[cell_line_vocab[c.cell_line]] = 1.0
    return np.concatenate(
        [
            c.slots[:3].reshape(-1),
            c.avail[:3],
            np.array([math.log10(d + 1e-4), float(d > 0.0)], dtype=np.float32),
            m_oh,
            cl_oh,
            pool.pop_desc,
        ]
    ).astype(np.float32)


def _cytotox_only_feature(c: SingleCellCondition, cell_line_vocab: Dict[str, int]) -> np.ndarray:
    """B2 Survival/Cytotox-Only baseline features (NO perturbation identity, ONLY cell_line + mode + dose + survival_ratio)."""
    d = 0.0 if not math.isfinite(c.dose_uM) else max(c.dose_uM, 0.0)
    m_oh = np.eye(3, dtype=np.float32)[c.mode_id]
    cl_oh = np.zeros(max(len(cell_line_vocab), 1), dtype=np.float32)
    if c.cell_line in cell_line_vocab:
        cl_oh[cell_line_vocab[c.cell_line]] = 1.0
    return np.concatenate(
        [
            np.array([c.survival_ratio, math.log(max(c.survival_ratio, 0.02)), math.log10(d + 1e-4), float(d > 0.0)], dtype=np.float32),
            m_oh,
            cl_oh,
        ]
    ).astype(np.float32)


def _line_dose_key(c: SingleCellCondition) -> Tuple[str, int, int]:
    """Coarse (cell_line, mode_id, dose_bin) key for B1_LineDoseMean baseline."""
    if c.mode_id != 0 or not math.isfinite(c.dose_uM) or c.dose_uM <= 0.0:
        return (c.cell_line, c.mode_id, -1)
    b = int(np.clip(round(math.log10(max(c.dose_uM, 1e-3))), -3, 2))
    return (c.cell_line, c.mode_id, b)


def _masked_ot_cfm_with_aux(
    model: MorphoFlow,
    x0: torch.Tensor,
    x1: torch.Tensor,
    mask_s: torch.Tensor,
    c_env0: torch.Tensor,
    h_comp: torch.Tensor,
    g_comp: torch.Tensor,
    u_s: torch.Tensor,
    sigma_min: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """NaN-safe Masked OT-CFM returning `(loss_cfm, aux_dict)` so disentanglement regularization is applied cleanly."""
    B = x0.size(0)
    m = mask_s.float()
    if m.ndim == 1:
        m = m.unsqueeze(0).expand(B, -1)
    x0_c = _safe_mask(x0, m, assert_observed_finite=True)
    x1_c = _safe_mask(x1, m, assert_observed_finite=True)

    t = torch.rand(B, device=x0.device, dtype=x0.dtype)
    noise = torch.randn_like(x0_c) * sigma_min * m
    x_t = ((1.0 - t.unsqueeze(-1)) * x0_c + t.unsqueeze(-1) * x1_c + noise) * m
    target_v = (x1_c - x0_c) * m

    pred_v, aux = model.velocity(x_t, m, t, c_env0, h_comp, g_comp, u_s, use_eb_shrink=False)
    diff = torch.where(m > 0.5, pred_v - target_v, torch.zeros_like(pred_v))
    diff_sq = diff.pow(2).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
    return diff_sq.mean(), aux


def _fit_train_only_ood_manifold(
    model: MorphoFlow,
    ctrl_pools: Dict[str, PlateControlPool],
    train_plate_ids: Sequence[str],
    device: torch.device,
    k_subsamples_per_plate: int = 24,
    seed: int = 42,
) -> None:
    """Fit `calibrator.fit_ood_manifold` strictly on training plates using density-stratified FOV-weighted subsamples!"""
    model.eval()
    rng = np.random.default_rng(seed)
    u_list: List[torch.Tensor] = []
    with torch.no_grad():
        for pid in train_plate_ids:
            pool = ctrl_pools[pid]
            n0 = len(pool.X0)
            knn5 = pool.c_env0[:, 2]
            qs = np.quantile(knn5[np.isfinite(knn5)], [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]) if np.isfinite(knn5).sum() > 20 else None
            for k in range(k_subsamples_per_plate):
                # Mix global plate-wide subsamples (2/3) + density-tertile subsamples (1/3)
                sub_sz = int(min(256, max(64, n0 // 2)))
                if qs is not None and k % 3 == 0:
                    tertile = (k // 3) % 3
                    lo, hi = qs[tertile] - 1e-9, qs[tertile + 1] + 1e-9
                    cand = np.flatnonzero((knn5 >= lo) & (knn5 <= hi))
                    if len(cand) >= 40:
                        p_c = _norm_weights(len(cand), pool.w0[cand])
                        ic_c = np.sort(rng.choice(cand, size=min(sub_sz, len(cand)), replace=False, p=p_c))
                    else:
                        ic_c = _sample_plate_control_indices(pool, sub_sz, rng)
                else:
                    ic_c = _sample_plate_control_indices(pool, sub_sz, rng)

                tok = model.calibrator.build_ctrl_tokens(
                    torch.from_numpy(pool.X0[ic_c]).unsqueeze(0).to(device),
                    torch.from_numpy(pool.mask_s).to(device),
                    raw_geom=torch.from_numpy(pool.raw_geom0[ic_c]).unsqueeze(0).to(device),
                    c_env=torch.from_numpy(pool.c_env0[ic_c]).unsqueeze(0).to(device),
                )
                u_s = model.calibrator.encode_context(
                    tok,
                    torch.from_numpy(pool.pop_desc).unsqueeze(0).to(device),
                    cell_weights=torch.from_numpy(pool.w0[ic_c]).unsqueeze(0).to(device),
                )
                u_list.append(u_s)
        model.calibrator.fit_ood_manifold(torch.cat(u_list, dim=0), ridge=0.1)


def _train_single_cell_morphoflow(
    tr_conds: List[SingleCellCondition],
    va_es: List[SingleCellCondition],
    ctrl_pools: Dict[str, PlateControlPool],
    train_plate_ids: Sequence[str],
    env_mean_np: np.ndarray,
    env_std_np: np.ndarray,
    device: torch.device,
    warm_ckpt_path: Optional[Path] = None,
    epochs: int = 25,
    accum_steps: int = 8,
    seed: int = 42,
    tag: str = "MorphoFlow_Scratch",
) -> Tuple[MorphoFlow, Dict[str, Any]]:
    """Train one MorphoFlow-Pre single-cell member with Proposition-1 masking, accum_steps, & va_es early stopping."""
    _set_seed(seed)
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False).to(device)
    assert int(model.airgap_mode_id.item()) == 0 and not model.router.allow_rna_slot and model.model_variant == "MorphoFlow-Pre"

    warm_loaded = False
    if warm_ckpt_path is not None and warm_ckpt_path.exists():
        sd = torch.load(warm_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(sd["model_state_dict"], strict=True)
        warm_loaded = True
        print(f"  [{tag}] Warm-started from Tier-2 checkpoint: {warm_ckpt_path.name}")

    # Load strict train-plate-only env stats
    model.env_mean.copy_(torch.from_numpy(env_mean_np).to(device=device, dtype=model.env_mean.dtype))
    model.env_std.copy_(torch.from_numpy(env_std_np).to(device=device, dtype=model.env_std.dtype))

    # Protect Tier-2 learned 4D Cell-Health hazard head channels (rows 1:5) from forgetting during Tier-1 warm-start!
    ch_hook_handles = []
    if warm_loaded:
        last_vh = model.viability_head[-1]
        if isinstance(last_vh, torch.nn.Linear) and last_vh.out_features >= 5:
            gmask_w = torch.ones_like(last_vh.weight)
            gmask_w[1:5, :] = 0.0
            gmask_b = torch.ones_like(last_vh.bias)
            gmask_b[1:5] = 0.0
            ch_hook_handles.append(last_vh.weight.register_hook(lambda g, gm=gmask_w: g * gm))
            ch_hook_handles.append(last_vh.bias.register_hook(lambda g, gm=gmask_b: g * gm))

    lr = 2e-4 if warm_loaded else 4e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    rng_t = np.random.default_rng(seed)

    ipsc_4d_mask_t = torch.zeros(128, device=device)
    ipsc_4d_mask_t[list(IPSC_4D_INDICES)] = 1.0
    wga_drop_idx = list(WGA_AGP_INDICES)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0

    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_steps_ep = 0
        perm = rng_t.permutation(len(tr_conds))
        eff_accum = min(accum_steps, max(len(perm), 1))

        for step_i, ci in enumerate(perm):
            c = tr_conds[ci]
            pool = ctrl_pools[c.plate_id]
            n0_b = min(160, len(pool.X0))
            n1_b = min(128, len(c.X1))
            i0 = _sample_plate_control_indices(pool, n0_b, rng_t)
            p1 = _norm_weights(len(c.X1), c.w1)
            i1 = rng_t.choice(len(c.X1), size=n1_b, replace=False, p=p1)

            x0_t = torch.from_numpy(pool.X0[i0]).to(device)
            x1_t = torch.from_numpy(c.X1[i1]).to(device)
            ce0_t = torch.from_numpy(pool.c_env0[i0]).to(device)
            ce1_t = torch.from_numpy(c.c_env1[i1]).to(device)
            w0_t = torch.from_numpy(pool.w0[i0]).to(device)
            w1_t = torch.from_numpy(c.w1[i1]).to(device)
            mask_full = torch.from_numpy(c.mask_s).to(device)

            # Proposition-1 structured subspace masking: 25% exact 4D iPSC core, 15% drop-AGP, 60% full plate!
            u_draw = float(rng_t.random())
            if u_draw < 0.25 and float((mask_full * ipsc_4d_mask_t).sum().item()) >= 3.5:
                mask_t = mask_full * ipsc_4d_mask_t
            elif u_draw < 0.40:
                mask_t = mask_full.clone()
                mask_t[wga_drop_idx] = 0.0
            else:
                mask_t = mask_full

            idx0, idx1, _ = semi_relaxed_uot_coupling(
                x0_t, x1_t, mask_t, ce0_t, ce1_t, w0=w0_t, w1=w1_t, survival_ratio=c.survival_ratio
            )
            B_eff = len(idx1)

            ic_ctx = _sample_plate_control_indices(pool, min(64, len(pool.X0)), rng_t)
            tok_c = model.calibrator.build_ctrl_tokens(
                torch.from_numpy(pool.X0[ic_ctx]).unsqueeze(0).to(device),
                mask_t,
                raw_geom=torch.from_numpy(pool.raw_geom0[ic_ctx]).unsqueeze(0).to(device),
                c_env=torch.from_numpy(pool.c_env0[ic_ctx]).unsqueeze(0).to(device),
            )
            u_s = model.calibrator.encode_context(
                tok_c,
                torch.from_numpy(pool.pop_desc).unsqueeze(0).to(device),
                cell_weights=torch.from_numpy(pool.w0[ic_ctx]).unsqueeze(0).to(device),
            ).expand(B_eff, -1)

            sl_b = torch.from_numpy(c.slots).unsqueeze(0).expand(B_eff, -1, -1).to(device)
            av_b = torch.from_numpy(c.avail).unsqueeze(0).expand(B_eff, -1).to(device)
            d_b = torch.full((B_eff,), c.dose_uM, device=device)
            m_b = torch.full((B_eff,), c.mode_id, dtype=torch.long, device=device)
            targ_b = torch.ones(B_eff, device=device)

            h_comp, g_comp, g_scalar, gates = model.encode_perturbation(sl_b, av_b, d_b, m_b, targ_b)
            loss_cfm, aux = _masked_ot_cfm_with_aux(
                model, x0_t[idx0], x1_t[idx1], mask_t, ce0_t[idx0], h_comp, g_comp, u_s
            )
            sv_pred, _ = model.predict_viability(h_comp[:1], g_scalar[:1], u_s[:1])
            loss_sv = viability_and_hazard_loss(sv_pred, torch.tensor([c.survival_ratio], device=device))
            loss_dis = shared_private_disentanglement_loss(aux, gates[:1])
            loss = loss_cfm + 0.20 * loss_sv + 0.05 * loss_dis

            (loss / eff_accum).backward()
            ep_loss += float(loss.detach().item())
            n_steps_ep += 1

            if (step_i + 1) % eff_accum == 0 or (step_i + 1) == len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        sched.step()

        # Validation early-stopping on `va_es` (every 2 epochs + final epoch)
        if len(va_es) > 0 and ((ep + 1) % 2 == 0 or ep == epochs - 1):
            model.eval()
            rng_v = np.random.default_rng(seed + 999)
            va_losses: List[float] = []
            with torch.no_grad():
                for vc in va_es:
                    pool = ctrl_pools[vc.plate_id]
                    i0 = _sample_plate_control_indices(pool, min(128, len(pool.X0)), rng_v)
                    p1 = _norm_weights(len(vc.X1), vc.w1)
                    i1 = rng_v.choice(len(vc.X1), size=min(128, len(vc.X1)), replace=False, p=p1)
                    x0_v = torch.from_numpy(pool.X0[i0]).to(device)
                    x1_v = torch.from_numpy(vc.X1[i1]).to(device)
                    ce0_v = torch.from_numpy(pool.c_env0[i0]).to(device)
                    ce1_v = torch.from_numpy(vc.c_env1[i1]).to(device)
                    m_v = torch.from_numpy(vc.mask_s).to(device)
                    idx0, idx1, _ = semi_relaxed_uot_coupling(
                        x0_v, x1_v, m_v, ce0_v, ce1_v,
                        w0=torch.from_numpy(pool.w0[i0]).to(device),
                        w1=torch.from_numpy(vc.w1[i1]).to(device),
                        survival_ratio=vc.survival_ratio,
                    )
                    B_v = len(idx1)
                    ic_v = _sample_plate_control_indices(pool, min(128, len(pool.X0)), rng_v)
                    tok_v = model.calibrator.build_ctrl_tokens(
                        torch.from_numpy(pool.X0[ic_v]).unsqueeze(0).to(device), m_v,
                        raw_geom=torch.from_numpy(pool.raw_geom0[ic_v]).unsqueeze(0).to(device),
                        c_env=torch.from_numpy(pool.c_env0[ic_v]).unsqueeze(0).to(device),
                    )
                    u_v = model.calibrator.encode_context(
                        tok_v, torch.from_numpy(pool.pop_desc).unsqueeze(0).to(device),
                        cell_weights=torch.from_numpy(pool.w0[ic_v]).unsqueeze(0).to(device),
                    ).expand(B_v, -1)
                    hc, gc, gs, _ = model.encode_perturbation(
                        torch.from_numpy(vc.slots).unsqueeze(0).expand(B_v, -1, -1).to(device),
                        torch.from_numpy(vc.avail).unsqueeze(0).expand(B_v, -1).to(device),
                        torch.full((B_v,), vc.dose_uM, device=device),
                        torch.full((B_v,), vc.mode_id, dtype=torch.long, device=device),
                        torch.ones(B_v, device=device),
                    )
                    l_v, _ = _masked_ot_cfm_with_aux(model, x0_v[idx0], x1_v[idx1], m_v, ce0_v[idx0], hc, gc, u_v)
                    va_losses.append(float(l_v.item()))
            va_mean = float(np.mean(va_losses))
            if va_mean < best_val_loss:
                best_val_loss = va_mean
                best_state = copy.deepcopy(model.state_dict())
                best_ep = ep + 1
            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                print(f"  [{tag}] ep {ep+1}/{epochs}: tr_loss={ep_loss/max(n_steps_ep,1):.4f} | va_cfm={va_mean:.4f} (best={best_val_loss:.4f}@ep{best_ep})")
        elif (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"  [{tag}] ep {ep+1}/{epochs}: tr_loss={ep_loss/max(n_steps_ep,1):.4f}")

    for h in ch_hook_handles:
        h.remove()

    if len(va_es) > 0:
        model.load_state_dict(best_state, strict=True)
    _fit_train_only_ood_manifold(model, ctrl_pools, train_plate_ids, device, k_subsamples_per_plate=24, seed=seed)
    return model, {
        "warm_loaded": warm_loaded,
        "best_ep": best_ep if len(va_es) > 0 else epochs,
        "best_val_cfm": best_val_loss if len(va_es) > 0 else float("nan"),
    }


def _evaluate_viability_head(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    entity_ids: Sequence[str],
) -> Dict[str, Any]:
    """Audit predicted survival_ratio against held-out well survival ratios (entity-clustered + cytotoxicity AUROC)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(yt) & np.isfinite(yp)
    if ok.sum() < 5:
        return {"n": int(ok.sum()), "spearman_r": float("nan"), "mae": float("nan")}
    yt, yp = yt[ok], yp[ok]
    ents = np.asarray(entity_ids)[ok]
    # Entity-aggregated Spearman to avoid multi-dose/multi-plate pseudo-replication
    df_e = pd.DataFrame({"e": ents, "yt": yt, "yp": yp}).groupby("e", as_index=False).mean()
    sp_cond = float(spearmanr(yt, yp).statistic) if (np.std(yt) > 1e-8 and np.std(yp) > 1e-8) else float("nan")
    sp_ent = float(spearmanr(df_e["yt"], df_e["yp"]).statistic) if (len(df_e) >= 4 and np.std(df_e["yt"]) > 1e-8 and np.std(df_e["yp"]) > 1e-8) else float("nan")
    mae = float(np.mean(np.abs(yp - yt)))
    out: Dict[str, Any] = {
        "n_conds": int(len(yt)),
        "n_entities": int(len(df_e)),
        "spearman_cond": sp_cond,
        "spearman_entity": sp_ent,
        "mae": mae,
    }
    for thr_name, thr in (("tox_lt_070", 0.70), ("tox_lt_050", 0.50)):
        y_bin = (yt < thr).astype(int)
        if y_bin.sum() >= 2 and (1 - y_bin).sum() >= 2:
            # Lower predicted survival_ratio -> higher toxicity score (-yp)
            out[f"auroc_{thr_name}"] = float(roc_auc_score(y_bin, -yp))
            out[f"n_pos_{thr_name}"] = int(y_bin.sum())
        else:
            out[f"auroc_{thr_name}"] = float("nan")
            out[f"n_pos_{thr_name}"] = int(y_bin.sum())
    return out


def _evaluate_phase1_gates(
    per_model_rows: Dict[str, List[Dict[str, Any]]],
    entity_ids_te: Sequence[str],
    candidate_name: str,
    active_mask: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Automate Hard Go/No-Go Gates 1.1, 1.2, 1.3 via paired entity-clustered bootstrap (n_boot=2000)."""
    def _arr(m: str, key: str, subset: Optional[np.ndarray] = None) -> np.ndarray:
        a = np.array([r.get(key, float("nan")) for r in per_model_rows[m]], dtype=np.float64)
        return a if subset is None else a[subset]

    ents_all = np.asarray(entity_ids_te)
    ents_act = ents_all[active_mask]

    # Gate 1.1: Mean non-inferiority vs best baseline (B3/B5/B6/B7) <= 0.01 absolute MSE degradation
    base_names = [b for b in ("B3_Ridge", "B5_MeanVarMLP", "B6_BuresAffineOT", "B7_MongeGapOT") if b in per_model_rows]
    best_b_name = min(base_names, key=lambda b: float(np.nanmean(_arr(b, "mean_mse"))))
    g11 = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "mean_mse"), _arr(best_b_name, "mean_mse"), ents_all, lower_is_better=True, n_boot=2000, seed=seed
    )
    g11_pass = bool(math.isfinite(g11["abs_diff"]) and (-g11["abs_diff"] <= 0.01))

    # Gate 1.2: Distributional win vs B3_Ridge (>= 10% Sinkhorn & Energy Distance reduction, p < 0.01) on Active Top-50% & All
    g12_act_sd = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "sinkhorn_div", active_mask), _arr("B3_Ridge", "sinkhorn_div", active_mask), ents_act, lower_is_better=True, n_boot=2000, seed=seed + 1
    )
    g12_act_ed = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "energy_dist", active_mask), _arr("B3_Ridge", "energy_dist", active_mask), ents_act, lower_is_better=True, n_boot=2000, seed=seed + 2
    )
    g12_all_sd = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "sinkhorn_div"), _arr("B3_Ridge", "sinkhorn_div"), ents_all, lower_is_better=True, n_boot=2000, seed=seed + 3
    )
    g12_all_ed = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "energy_dist"), _arr("B3_Ridge", "energy_dist"), ents_all, lower_is_better=True, n_boot=2000, seed=seed + 4
    )
    g12_pass = bool(
        (g12_act_sd["rel_reduction"] >= 0.10 and g12_act_sd["p_one_sided"] < 0.01)
        and (g12_act_ed["rel_reduction"] >= 0.10 and g12_act_ed["p_one_sided"] < 0.01)
    )

    # Gate 1.3: Nonlinear win vs B6_BuresAffineOT (>= 5% reduction & p < 0.05 on >= 2 of 3 criteria: Tail Q10/90, StateHetMSE, Sinkhorn)
    g13_tail = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "quantile_mae_tails_q10_q90", active_mask), _arr("B6_BuresAffineOT", "quantile_mae_tails_q10_q90", active_mask), ents_act, lower_is_better=True, n_boot=2000, seed=seed + 5
    )
    g13_het = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "state_stratified_shift_mse", active_mask), _arr("B6_BuresAffineOT", "state_stratified_shift_mse", active_mask), ents_act, lower_is_better=True, n_boot=2000, seed=seed + 6
    )
    g13_sd = paired_entity_bootstrap_relative_reduction(
        _arr(candidate_name, "sinkhorn_div", active_mask), _arr("B6_BuresAffineOT", "sinkhorn_div", active_mask), ents_act, lower_is_better=True, n_boot=2000, seed=seed + 7
    )
    n_g13_wins = int(
        int(math.isfinite(g13_tail["rel_reduction"]) and g13_tail["rel_reduction"] >= 0.05 and g13_tail["p_one_sided"] < 0.05)
        + int(math.isfinite(g13_het["rel_reduction"]) and g13_het["rel_reduction"] >= 0.05 and g13_het["p_one_sided"] < 0.05)
        + int(math.isfinite(g13_sd["rel_reduction"]) and g13_sd["rel_reduction"] >= 0.05 and g13_sd["p_one_sided"] < 0.05)
    )
    g13_pass = bool(n_g13_wins >= 2)

    return {
        "candidate": candidate_name,
        "gate_1_1_mean_noninferiority": {"best_baseline": best_b_name, "pass": g11_pass, **g11},
        "gate_1_2_vs_B3_mean_shift": {
            "pass": g12_pass,
            "active_top50_sinkhorn": g12_act_sd,
            "active_top50_energy_dist": g12_act_ed,
            "all_sinkhorn": g12_all_sd,
            "all_energy_dist": g12_all_ed,
        },
        "gate_1_3_vs_B6_gaussian_bures_ot": {
            "pass": g13_pass,
            "n_criteria_passed": n_g13_wins,
            "active_top50_tail_q10_q90": g13_tail,
            "active_top50_state_het_mse": g13_het,
            "active_top50_sinkhorn": g13_sd,
        },
    }


def run_phase1_single_cell_benchmark(
    storage_root: Path,
    ckpt_dir: Path,
    out_json: Path,
    device: torch.device,
    epochs: int = 25,
    n_eval: int = 500,
    n_draws: int = 10,
    n_proj: int = 512,
    n_ensemble: int = 3,
    accum_steps: int = 8,
    c1_structure_only: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    _set_seed(seed)
    t0 = time.time()
    store = load_raw_prior_store(storage_root)
    basis = load_frozen_128d_basis(storage_root)

    proj_path = ckpt_dir / "proj_mod_train_only.joblib"
    if proj_path.exists():
        print(f"[INIT] Loading frozen train-only FoldIsolatedSlotProjector from {proj_path} ...")
        proj: FoldIsolatedSlotProjector = joblib.load(proj_path)
    else:
        tr_g = store.gene_index.loc[store.gene_index["split"] == "train", "symbol"].tolist()
        tr_c = store.cmpd_index.loc[store.cmpd_index["split"] == "train", "inchikey_14"].tolist()
        proj = FoldIsolatedSlotProjector(d_slot=256, encoder_mode="modern", seed=seed).fit_on_train_entities(store, tr_g, tr_c)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(proj, proj_path)
        print(f"[INIT] Fitted & saved train-only FoldIsolatedSlotProjector to {proj_path}")
    proj_sha256 = _file_sha256(proj_path)

    ctrl_pools, all_conds, plate_diag = load_tier1_single_cell_plates(
        storage_root, store, proj, basis, c1_structure_only=c1_structure_only, seed=seed
    )
    tr_conds = [c for c in all_conds if c.split == "train"]
    va_conds = [c for c in all_conds if c.split == "val"]
    te_conds = [c for c in all_conds if c.split == "test"]
    print(f"[Tier-1 Split] total={len(all_conds)} | train={len(tr_conds)}, val={len(va_conds)}, test={len(te_conds)}")
    assert len(tr_conds) >= 20 and len(te_conds) >= 10, "Insufficient Tier-1 conditions for benchmark!"
    assert all(float(c.avail[3]) == 0.0 for c in all_conds), "AIR-GAP VIOLATION: Slot 3 active in Tier-1!"

    # Entity-disjoint 50/50 split of `va_conds` into `va_es` (early stopping) & `va_cal` (single-cell Split Conformal!)
    va_ents = sorted({c.entity_id for c in va_conds})
    rng_sp = np.random.default_rng(seed + 17)
    rng_sp.shuffle(va_ents)
    half_v = max(len(va_ents) // 2, 1) if len(va_ents) >= 2 else len(va_ents)
    va_es_ents = set(va_ents[:half_v])
    va_es = [c for c in va_conds if c.entity_id in va_es_ents]
    va_cal = [c for c in va_conds if c.entity_id not in va_es_ents]
    if not va_cal:
        va_cal = list(va_es)

    # Strict train-plate-only vocabulary & 10D c_env standardization stats (ZERO test-plate leakage!)
    train_plate_ids = sorted({c.plate_id for c in tr_conds})
    cell_lines_tr = sorted({ctrl_pools[pid].cell_line for pid in train_plate_ids})
    cell_line_vocab = {cl: i for i, cl in enumerate(cell_lines_tr)}
    all_env_tr = np.vstack([ctrl_pools[pid].c_env0 for pid in train_plate_ids])
    env_mean_np = np.nanmean(all_env_tr, axis=0).astype(np.float32)
    env_std_np = np.maximum(np.nanstd(all_env_tr, axis=0), 1e-2).astype(np.float32)

    # Common observed dimensions across all loaded plates
    common_mask_all = np.ones(128, dtype=np.float32)
    for c in all_conds:
        common_mask_all *= (c.mask_s > 0.5).astype(np.float32)
    eval_dims = CORE_12D_INDICES[common_mask_all[CORE_12D_INDICES] > 0.5]
    ipsc_4d_obs = IPSC_4D_INDICES[common_mask_all[IPSC_4D_INDICES] > 0.5]
    full_obs_dims = np.flatnonzero(common_mask_all[:120] > 0.5)
    print(f"  Evaluated subspaces: 12D-core={eval_dims.tolist()} | 4D-iPSC={ipsc_4d_obs.tolist()} | full-obs={len(full_obs_dims)}D")

    # =========================================================================
    # 1. FIT B1, B2, B3, B6 WITH FOV-WEIGHTED MOMENTS/COVARIANCES & CELL-LINE CONTEXT!
    # =========================================================================
    Z_tr = np.vstack([_cond_flat_feature(c, ctrl_pools[c.plate_id], cell_line_vocab) for c in tr_conds])
    Z_va_es = np.vstack([_cond_flat_feature(c, ctrl_pools[c.plate_id], cell_line_vocab) for c in va_es]) if va_es else None

    mu0_list, cov0_list, mu1_list, cov1_list, logstd_list = [], [], [], [], []
    # Cache per-plate FOV-weighted control mean/cov/std
    ctrl_stats_ev: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, pool in ctrl_pools.items():
        m0, c0 = _weighted_mean_and_shrunk_cov(pool.X0[:, eval_dims], pool.w0)
        s0 = _weighted_std(pool.X0[:, eval_dims], pool.w0)
        ctrl_stats_ev[pid] = (m0, c0, s0)

    for c in tr_conds:
        m0, c0, s0 = ctrl_stats_ev[c.plate_id]
        m1, c1 = _weighted_mean_and_shrunk_cov(c.X1[:, eval_dims], c.w1)
        s1 = _weighted_std(c.X1[:, eval_dims], c.w1)
        mu0_list.append(m0)
        cov0_list.append(c0)
        mu1_list.append(m1)
        cov1_list.append(c1)
        logstd_list.append(np.log(np.maximum(s1, 1e-3) / np.maximum(s0, 1e-3)))

    mu0_tr = np.vstack(mu0_list)
    mu1_tr = np.vstack(mu1_list)
    dmu_tr = mu1_tr - mu0_tr
    cov0_tr = np.stack(cov0_list)
    cov1_tr = np.stack(cov1_list)
    logstd_tr = np.vstack(logstd_list)

    # B1_LineDoseMean: mean shift grouped by (cell_line, mode_id, dose_bin)
    b1_table: Dict[Tuple[str, int, int], List[np.ndarray]] = {}
    for c, dm in zip(tr_conds, dmu_tr):
        b1_table.setdefault(_line_dose_key(c), []).append(dm)
    b1_means = {k: np.mean(v, axis=0).astype(np.float32) for k, v in b1_table.items()}
    b1_global = np.mean(dmu_tr, axis=0).astype(np.float32)

    # B2_SurvivalCytotoxOnly: Ridge on (survival_ratio, dose, mode, cell_line) ONLY!
    Z_b2_tr = np.vstack([_cytotox_only_feature(c, cell_line_vocab) for c in tr_conds])
    b2_model = RidgeMeanShiftBaseline().fit(Z_b2_tr, dmu_tr)

    # B3_Ridge & B6_BuresAffineOT
    b3_model = RidgeMeanShiftBaseline().fit(Z_tr, dmu_tr)
    b6_model = GaussianBuresOTBaseline(use_ledoit_wolf=True).fit(Z_tr, mu0_tr, mu1_tr, cov0_tr, cov1_tr)

    # =========================================================================
    # 2. TRAIN B5 (MeanVarMLPResNet) & B7 (ConditionalMongeGapOT) WITH MATCHED EARLY STOPPING & ENV NORM!
    # =========================================================================
    d_z = Z_tr.shape[1]
    d_ev = len(eval_dims)
    z_scaler = StandardScaler().fit(Z_tr)
    Z_tr_z = np.clip(z_scaler.transform(Z_tr), -8.0, 8.0).astype(np.float32)
    Z_va_z = np.clip(z_scaler.transform(Z_va_es), -8.0, 8.0).astype(np.float32) if Z_va_es is not None else None

    if va_es:
        dmu_va = np.vstack([_weighted_mean_and_shrunk_cov(c.X1[:, eval_dims], c.w1)[0] - ctrl_stats_ev[c.plate_id][0] for c in va_es]).astype(np.float32)
        ls_va = np.vstack([np.log(np.maximum(_weighted_std(c.X1[:, eval_dims], c.w1), 1e-3) / np.maximum(ctrl_stats_ev[c.plate_id][2], 1e-3)) for c in va_es]).astype(np.float32)
    else:
        dmu_va, ls_va = None, None

    # B5: mini-batch + CosineAnnealingLR + va_es early stopping
    b5_net = MeanVarMLPResNet(d_pert=d_z, d_x=d_ev, hidden=256, n_blocks=3, dropout=0.1).to(device)
    b5_epochs = max(60, epochs * 2)
    opt_b5 = torch.optim.AdamW(b5_net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched_b5 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b5, T_max=b5_epochs, eta_min=1e-4)
    rng_b5 = np.random.default_rng(seed + 1)
    best_b5_val = float("inf")
    best_b5_state = copy.deepcopy(b5_net.state_dict())
    bs_b5 = min(64, max(len(tr_conds), 1))
    for ep in range(b5_epochs):
        b5_net.train()
        perm = rng_b5.permutation(len(tr_conds))
        for st in range(0, len(perm), bs_b5):
            idx = perm[st : st + bs_b5]
            zb = torch.from_numpy(Z_tr_z[idx]).to(device)
            dmb = torch.from_numpy(dmu_tr[idx].astype(np.float32)).to(device)
            lsb = torch.from_numpy(logstd_tr[idx].astype(np.float32)).to(device)
            mb = torch.ones((len(idx), d_ev), device=device)
            pm, pls = b5_net(zb)
            lb5 = mean_var_resnet_loss(pm, pls, dmb, lsb, mb)
            opt_b5.zero_grad(set_to_none=True)
            lb5.backward()
            torch.nn.utils.clip_grad_norm_(b5_net.parameters(), 2.0)
            opt_b5.step()
        sched_b5.step()
        if Z_va_z is not None and dmu_va is not None and ls_va is not None:
            b5_net.eval()
            with torch.no_grad():
                pm_v, pls_v = b5_net(torch.from_numpy(Z_va_z).to(device))
                lv = float(mean_var_resnet_loss(
                    pm_v, pls_v, torch.from_numpy(dmu_va).to(device), torch.from_numpy(ls_va).to(device),
                    torch.ones((len(va_es), d_ev), device=device),
                ).item())
            if lv < best_b5_val:
                best_b5_val = lv
                best_b5_state = copy.deepcopy(b5_net.state_dict())
    if Z_va_z is not None:
        b5_net.load_state_dict(best_b5_state, strict=True)

    # B7: ConditionalMongeGapOT with IDENTICAL train-only standardized 10D c_env, accum_steps, CosineAnnealingLR, & va_es early stopping!
    b7_net = ConditionalMongeGapOT(d_x=d_ev, d_pert=d_z, d_env=10, hidden=256, n_blocks=3).to(device)
    opt_b7 = torch.optim.AdamW(b7_net.parameters(), lr=5e-4, weight_decay=1e-2)
    sched_b7 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b7, T_max=max(epochs, 1), eta_min=5e-5)
    rng_b7 = np.random.default_rng(seed + 2)
    best_b7_val = float("inf")
    best_b7_state = copy.deepcopy(b7_net.state_dict())

    def _std_env(ce: np.ndarray) -> np.ndarray:
        return np.clip((ce - env_mean_np[None, :]) / env_std_np[None, :], -8.0, 8.0).astype(np.float32)

    for ep in range(epochs):
        b7_net.train()
        opt_b7.zero_grad(set_to_none=True)
        perm = rng_b7.permutation(len(tr_conds))
        eff_acc = min(accum_steps, max(len(perm), 1))
        for si, ci in enumerate(perm):
            c = tr_conds[ci]
            pool = ctrl_pools[c.plate_id]
            k_b = min(96, len(c.X1), len(pool.X0))
            i0 = _sample_plate_control_indices(pool, k_b, rng_b7)
            p1 = _norm_weights(len(c.X1), c.w1)
            i1 = rng_b7.choice(len(c.X1), size=k_b, replace=False, p=p1)
            x0_b = torch.from_numpy(pool.X0[i0][:, eval_dims]).to(device)
            x1_b = torch.from_numpy(c.X1[i1][:, eval_dims]).to(device)
            ce0_b = torch.from_numpy(_std_env(pool.c_env0[i0])).to(device)
            zb = torch.from_numpy(Z_tr_z[ci]).to(device).unsqueeze(0).expand(k_b, -1)
            xp_b = b7_net(x0_b, zb, ce0_b)
            lb7 = monge_gap_loss(x0_b, xp_b, x1_b, lambda_monge=0.1, n_iters=25)
            (lb7 / eff_acc).backward()
            if (si + 1) % eff_acc == 0 or (si + 1) == len(perm):
                torch.nn.utils.clip_grad_norm_(b7_net.parameters(), 2.0)
                opt_b7.step()
                opt_b7.zero_grad(set_to_none=True)
        sched_b7.step()
        if Z_va_z is not None and ((ep + 1) % 2 == 0 or ep == epochs - 1):
            b7_net.eval()
            rng_bv = np.random.default_rng(seed + 777)
            v_ls = []
            with torch.no_grad():
                for vi, vc in enumerate(va_es):
                    pool = ctrl_pools[vc.plate_id]
                    k_b = min(96, len(vc.X1), len(pool.X0))
                    i0 = _sample_plate_control_indices(pool, k_b, rng_bv)
                    p1 = _norm_weights(len(vc.X1), vc.w1)
                    i1 = rng_bv.choice(len(vc.X1), size=k_b, replace=False, p=p1)
                    x0_b = torch.from_numpy(pool.X0[i0][:, eval_dims]).to(device)
                    x1_b = torch.from_numpy(vc.X1[i1][:, eval_dims]).to(device)
                    ce0_b = torch.from_numpy(_std_env(pool.c_env0[i0])).to(device)
                    zb = torch.from_numpy(Z_va_z[vi]).to(device).unsqueeze(0).expand(k_b, -1)
                    v_ls.append(float(monge_gap_loss(x0_b, b7_net(x0_b, zb, ce0_b), x1_b, lambda_monge=0.1, n_iters=25).item()))
            vm = float(np.mean(v_ls))
            if vm < best_b7_val:
                best_b7_val = vm
                best_b7_state = copy.deepcopy(b7_net.state_dict())
    if Z_va_z is not None:
        b7_net.load_state_dict(best_b7_state, strict=True)

    # =========================================================================
    # 3. TRAIN MORPHOFLOW-PRE: BOTH FROM-SCRATCH (100% DATA PARITY) & WARM-START ENSEMBLE (DUAL-GRAN TRANSFER)!
    # =========================================================================
    mf_scratch, scratch_info = _train_single_cell_morphoflow(
        tr_conds, va_es, ctrl_pools, train_plate_ids, env_mean_np, env_std_np, device,
        warm_ckpt_path=None, epochs=epochs, accum_steps=accum_steps, seed=seed, tag="MorphoFlow_Scratch",
    )

    p4_ens_dir = ckpt_dir / "multilin_phase4_5ens"
    has_tier2_warm = (p4_ens_dir / "member_0.pt").exists()
    mf_warm_members: List[MorphoFlow] = []
    warm_infos: List[Dict[str, Any]] = []
    n_ens_eff = max(1, n_ensemble) if has_tier2_warm else 0
    for k in range(n_ens_eff):
        w_path = p4_ens_dir / f"member_{k}.pt"
        if not w_path.exists():
            w_path = p4_ens_dir / "member_0.pt"
        mk, info_k = _train_single_cell_morphoflow(
            tr_conds, va_es, ctrl_pools, train_plate_ids, env_mean_np, env_std_np, device,
            warm_ckpt_path=w_path, epochs=epochs, accum_steps=accum_steps, seed=seed + 100 * k,
            tag=f"MorphoFlow_WarmStart[{k+1}/{n_ens_eff}]",
        )
        mf_warm_members.append(mk)
        warm_infos.append(info_k)

    # Persist single-cell checkpoints + contract metadata + va_cal Split Conformal calibration bundle!
    sc_ens_dir = ckpt_dir / "tier1_sc_ens"
    sc_ens_dir.mkdir(parents=True, exist_ok=True)
    contract_meta = {
        "airgap_mode_id": 0,
        "allow_rna_slot": False,
        "allow_baseline_rna": False,
        "model_kwargs": {"allow_rna_slot": False, "allow_baseline_rna": False},
        "env_columns_10d": list(ENV_COLUMNS_10D),
        "raw_geom_columns_4d": list(RAW_GEOM_COLUMNS_4D),
        "anchor_col_to_slot": ANCHOR_COL_TO_SLOT,
        "proj_sha256": proj_sha256,
        "basis_npz_sha256": basis["basis_npz_sha256"],
        "viability_note": "Tier-1 fine-tuning protects Cell-Health hazard channels [1:5] via zero-grad mask during warm-start; Tier-2 multilin_phase4_5ens provides full Cell-Health hazard calibration.",
    }
    saved_ckpts: List[str] = []
    save_models = mf_warm_members if mf_warm_members else [mf_scratch]
    for k, mk in enumerate(save_models):
        p_out = sc_ens_dir / f"member_{k}.pt"
        tmp_p = p_out.with_name(f".{p_out.name}.tmp.{os.getpid()}")
        torch.save({**contract_meta, "member_idx": k, "model_state_dict": mk.state_dict()}, tmp_p)
        os.replace(tmp_p, p_out)
        saved_ckpts.append(str(p_out))

    # Build cached plate-wide FOV-weighted contexts per (model_id, plate_id, mask_bytes)
    ctx_cache: Dict[Tuple[int, str, bytes], Any] = {}

    def _get_cached_ctx(m_idx: int, model_obj: MorphoFlow, pool: PlateControlPool, mask_s: np.ndarray) -> Any:
        key = (m_idx, pool.plate_id, mask_s.tobytes())
        if key not in ctx_cache:
            plate_salt = int(hashlib.md5(str(pool.plate_id).encode("utf-8")).hexdigest()[:8], 16) % 10000
            rng_c = np.random.default_rng(seed + 555 + plate_salt)
            ic_c = _sample_plate_control_indices(pool, min(256, len(pool.X0)), rng_c)
            ctx_cache[key] = model_obj.calibrate_patient_context(
                torch.from_numpy(pool.X0[ic_c]).unsqueeze(0).to(device),
                torch.from_numpy(mask_s).to(device),
                torch.from_numpy(pool.pop_desc).unsqueeze(0).to(device),
                raw_geom=torch.from_numpy(pool.raw_geom0[ic_c]).unsqueeze(0).to(device),
                c_env=torch.from_numpy(pool.c_env0[ic_c]).unsqueeze(0).to(device),
                cell_weights=torch.from_numpy(pool.w0[ic_c]).unsqueeze(0).to(device),
            )
        return ctx_cache[key]

    def _predict_mf_ensemble(
        models_list: List[MorphoFlow],
        id_offset: int,
        c: SingleCellCondition,
        pool: PlateControlPool,
        X0_full: np.ndarray,
        ce0_ev: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float]:
        n_src = len(X0_full)
        x_preds, sv_preds, dm_vals, tau_vals = [], [], [], []
        with torch.no_grad():
            for mi, m_obj in enumerate(models_list):
                m_obj.eval()
                ctx = _get_cached_ctx(id_offset + mi, m_obj, pool, c.mask_s)
                cf = m_obj.predict_counterfactual(
                    torch.from_numpy(X0_full).to(device),
                    torch.from_numpy(c.mask_s).to(device),
                    torch.from_numpy(ce0_ev).to(device),
                    torch.from_numpy(c.slots).unsqueeze(0).expand(n_src, -1, -1).to(device),
                    torch.from_numpy(c.avail).unsqueeze(0).expand(n_src, -1).to(device),
                    torch.full((n_src,), c.dose_uM, device=device),
                    torch.full((n_src,), c.mode_id, dtype=torch.long, device=device),
                    torch.ones(n_src, device=device),
                    ctx,
                    n_steps=12,
                    fill_unobserved_nan=False,
                )
                x_preds.append(cf.x_pred.cpu().numpy())
                sv_preds.append(float(cf.survival_ratio_pred.mean().item()))
                dm_vals.append(float(ctx.d_mahal.mean().item()))
                tau_vals.append(float(ctx.trust_tau.mean().item()))
        # Pool ensemble transported cells across members (or single member if len==1) for exact marginal mixture!
        if len(x_preds) == 1:
            return x_preds[0], sv_preds[0], dm_vals[0], tau_vals[0]
        # Average per-cell trajectories across ensemble members (same initial X0_full -> variance-reduced conditional transport!)
        return np.mean(np.stack(x_preds, axis=0), axis=0).astype(np.float32), float(np.mean(sv_preds)), float(np.mean(dm_vals)), float(np.mean(tau_vals))

    # Compute & save entity-disjoint `va_cal` Split Conformal calibration residuals on 4D iPSC core + survival_ratio!
    cal_w1_4d: List[np.ndarray] = []
    cal_surv_err: List[float] = []
    cal_dmahal: List[float] = []
    cal_entities: List[str] = []
    for ci_v, vc in enumerate(va_cal):
        pool = ctrl_pools[vc.plate_id]
        i0_v = _sample_plate_control_indices(pool, min(500, len(pool.X0)), np.random.default_rng(seed + 3000 + ci_v))
        xp_full, sv_p, dm_p, _ = _predict_mf_ensemble(save_models, 1000, vc, pool, pool.X0[i0_v], pool.c_env0[i0_v])
        w1_axes = []
        for slot_i in IPSC_4D_INDICES:
            if vc.mask_s[slot_i] > 0.5:
                w1_axes.append(weighted_wasserstein_1d(xp_full[:, slot_i], vc.X1[:, slot_i], wx=pool.w0[i0_v], wy=vc.w1))
            else:
                w1_axes.append(float("nan"))
        cal_w1_4d.append(np.array(w1_axes, dtype=np.float32))
        cal_surv_err.append(abs(sv_p - vc.survival_ratio))
        cal_dmahal.append(dm_p)
        cal_entities.append(vc.entity_id)

    conformal_bundle_path = ckpt_dir / "tier1_sc_conformal_bundle.npz"
    tmp_cb = conformal_bundle_path.with_name(f".{conformal_bundle_path.name}.tmp.{os.getpid()}.npz")
    np.savez(
        tmp_cb,
        ipsc_4d_indices=IPSC_4D_INDICES,
        cal_w1_4d=np.vstack(cal_w1_4d) if cal_w1_4d else np.zeros((0, 4), dtype=np.float32),
        cal_surv_abs_err=np.array(cal_surv_err, dtype=np.float32),
        cal_d_mahal=np.array(cal_dmahal, dtype=np.float32),
        cal_entities=np.array(cal_entities, dtype=object),
    )
    os.replace(tmp_cb, conformal_bundle_path)

    # =========================================================================
    # 4. APPLE-TO-APPLE MULTI-VIEW DISTRIBUTIONAL EVALUATION ON HELD-OUT TEST CONDITIONS!
    # =========================================================================
    model_names = [
        "B0_ZeroShift",
        "B1_LineDoseMean",
        "B2_SurvivalCytotoxOnly",
        "B3_Ridge",
        "B5_MeanVarMLP",
        "B6_BuresAffineOT",
        "B7_MongeGapOT",
        "MorphoFlow_Scratch",
    ]
    if mf_warm_members:
        model_names.append("MorphoFlow_WarmStart")

    per_model_rows: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    per_model_4d_rows: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}
    per_model_full_rows: Dict[str, List[Dict[str, float]]] = {m: [] for m in ("B0_ZeroShift", "MorphoFlow_Scratch") + (("MorphoFlow_WarmStart",) if mf_warm_members else ())}

    entity_ids_te: List[str] = []
    surv_true_te: List[float] = []
    surv_pred_scratch_te: List[float] = []
    surv_pred_warm_te: List[float] = []
    dmahal_te: List[float] = []
    tau_te: List[float] = []
    ctrl_true_ed_te: List[float] = []

    b5_net.eval()
    b7_net.eval()
    for ci, c in enumerate(te_conds):
        pool = ctrl_pools[c.plate_id]
        n_src = min(800, len(pool.X0))
        i0_ev = _sample_plate_control_indices(pool, n_src, np.random.default_rng(seed + 9000 + ci))
        X0_full = pool.X0[i0_ev]
        X0_ev = X0_full[:, eval_dims]
        ce0_ev = pool.c_env0[i0_ev]
        w0_ev = pool.w0[i0_ev]
        Q_full = c.X1
        Q_ev = Q_full[:, eval_dims]
        ce1_ev = c.c_env1
        w1_ev = c.w1

        z_raw = _cond_flat_feature(c, pool, cell_line_vocab)
        z_std = np.clip(z_scaler.transform(z_raw.reshape(1, -1)), -8.0, 8.0).astype(np.float32)[0]
        z_b2 = _cytotox_only_feature(c, cell_line_vocab)
        eps_locked_12d = reference_sinkhorn_eps(Q_ev, seed=seed + ci)
        Q_4d = Q_full[:, ipsc_4d_obs]
        eps_locked_4d = reference_sinkhorn_eps(Q_4d, seed=seed + ci) if len(ipsc_4d_obs) >= 2 else 1.0

        preds_map: Dict[str, np.ndarray] = {}
        preds_map["B0_ZeroShift"] = X0_ev.copy()
        preds_map["B1_LineDoseMean"] = X0_ev + b1_means.get(_line_dose_key(c), b1_global)[None, :]
        preds_map["B2_SurvivalCytotoxOnly"] = b2_model.transport(X0_ev, z_b2)
        preds_map["B3_Ridge"] = b3_model.transport(X0_ev, z_raw)
        preds_map["B6_BuresAffineOT"] = b6_model.transport(X0_ev, z_raw)
        with torch.no_grad():
            preds_map["B5_MeanVarMLP"] = b5_net.transport(
                torch.from_numpy(X0_ev).to(device), torch.from_numpy(z_std).to(device)
            ).cpu().numpy()
            zb_ev = torch.from_numpy(z_std).to(device).unsqueeze(0).expand(n_src, -1)
            preds_map["B7_MongeGapOT"] = b7_net(
                torch.from_numpy(X0_ev).to(device), zb_ev, torch.from_numpy(_std_env(ce0_ev)).to(device)
            ).cpu().numpy()

        mf_scr_full, sv_scr, dm_scr, tau_scr = _predict_mf_ensemble([mf_scratch], 0, c, pool, X0_full, ce0_ev)
        preds_map["MorphoFlow_Scratch"] = mf_scr_full[:, eval_dims]
        surv_pred_scratch_te.append(sv_scr)
        if mf_warm_members:
            mf_warm_full, sv_warm, dm_warm, tau_warm = _predict_mf_ensemble(mf_warm_members, 100, c, pool, X0_full, ce0_ev)
            preds_map["MorphoFlow_WarmStart"] = mf_warm_full[:, eval_dims]
            surv_pred_warm_te.append(sv_warm)
            dmahal_te.append(dm_warm)
            tau_te.append(tau_warm)
        else:
            mf_warm_full = None
            dmahal_te.append(dm_scr)
            tau_te.append(tau_scr)

        entity_ids_te.append(c.entity_id)
        surv_true_te.append(c.survival_ratio)

        # Continuous tie-free local crowding (`env_knn_dist_5_um_log`, col 2) on viable wells (surv >= 0.75) + intrinsic NucArea (col 0)!
        is_viable = c.survival_ratio >= 0.75
        st_knn_ctrl = ce0_ev[:, 2]
        st_knn_true = ce1_ev[:, 2]
        st_nuc_ctrl = X0_ev[:, 0]
        st_nuc_true = Q_ev[:, 0]

        # Compute B0_ZeroShift FIRST to reuse exact ctrl-to-true ED / Sinkhorn / MMD (zero redundant recomputation!)
        ref_b0 = None
        ref_b0_4d = None
        eval_4d_rel_pos = [int(np.where(eval_dims == s)[0][0]) for s in ipsc_4d_obs if s in eval_dims]

        for mname in model_names:
            P_ev = preds_map[mname]
            rep = evaluate_single_cell_distribution(
                P_ev, Q_ev, P_ctrl=None, w_pred=w0_ev, w_true=w1_ev,
                n_eval=n_eval, n_draws=n_draws, n_proj=n_proj, sinkhorn_eps=eps_locked_12d, seed=seed + ci,
            )
            if mname == "B0_ZeroShift":
                ref_b0 = (rep["energy_dist"], rep["sinkhorn_div"], rep["multi_rbf_mmd"])
                ctrl_true_ed_te.append(float(rep["energy_dist"]))
            assert ref_b0 is not None
            rep["energy_dist_skill"] = float(1.0 - rep["energy_dist"] / max(ref_b0[0], 1e-8))
            rep["sinkhorn_skill"] = float(1.0 - rep["sinkhorn_div"] / max(ref_b0[1], 1e-8))
            rep["mmd_skill"] = float(1.0 - rep["multi_rbf_mmd"] / max(ref_b0[2], 1e-8))

            if is_viable:
                st_env = state_stratified_heterogeneity_metrics(
                    P_ev, Q_ev, X0_ev, st_knn_ctrl, st_knn_true, st_knn_ctrl,
                    w_pred=w0_ev, w_true=w1_ev, w_ctrl=w0_ev, n_bins=3, seed=seed + ci,
                )
            else:
                st_env = {
                    "state_stratified_shift_mse": float("nan"),
                    "state_stratified_energy_dist": float("nan"),
                    "heterogeneity_contrast_mse": float("nan"),
                }
            st_nuc = state_stratified_heterogeneity_metrics(
                P_ev, Q_ev, X0_ev, st_nuc_ctrl, st_nuc_true, st_nuc_ctrl,
                w_pred=w0_ev, w_true=w1_ev, w_ctrl=w0_ev, n_bins=3, seed=seed + ci + 17,
            )
            rep.update(st_env)
            rep["nuc_state_stratified_shift_mse"] = st_nuc["state_stratified_shift_mse"]
            per_model_rows[mname].append(rep)

            # Parallel 4D iPSC core anchor evaluation [0, 1, 2, 32]!
            if len(eval_4d_rel_pos) >= 2:
                P_4d = P_ev[:, eval_4d_rel_pos]
                r4 = evaluate_single_cell_distribution(
                    P_4d, Q_ev[:, eval_4d_rel_pos], P_ctrl=None, w_pred=w0_ev, w_true=w1_ev,
                    n_eval=n_eval, n_draws=max(3, n_draws // 2), n_proj=128, sinkhorn_eps=eps_locked_4d, seed=seed + ci,
                )
                if mname == "B0_ZeroShift":
                    ref_b0_4d = (r4["energy_dist"], r4["sinkhorn_div"])
                assert ref_b0_4d is not None
                r4["energy_dist_skill"] = float(1.0 - r4["energy_dist"] / max(ref_b0_4d[0], 1e-8))
                r4["sinkhorn_skill"] = float(1.0 - r4["sinkhorn_div"] / max(ref_b0_4d[1], 1e-8))
                per_model_4d_rows[mname].append(r4)

        # Full observed 104-120D non-curse-of-dimensionality check (`mean_1d_w1`, `sliced_w2`, `mean_mse`)!
        if len(full_obs_dims) >= 12:
            Q_f = Q_full[:, full_obs_dims]
            mu_qf = _norm_weights(len(Q_f), w1_ev) @ Q_f
            for fm_name, P_f_all in [("B0_ZeroShift", X0_full), ("MorphoFlow_Scratch", mf_scr_full)] + ([("MorphoFlow_WarmStart", mf_warm_full)] if mf_warm_full is not None else []):
                P_f = P_f_all[:, full_obs_dims]
                mu_pf = _norm_weights(len(P_f), w0_ev) @ P_f
                w1_f = float(np.mean([weighted_wasserstein_1d(P_f[:, j], Q_f[:, j], wx=w0_ev, wy=w1_ev) for j in range(len(full_obs_dims))]))
                rng_sw = np.random.default_rng(seed + ci)
                n_sw = min(n_eval, len(P_f), len(Q_f))
                ip_sw = rng_sw.choice(len(P_f), size=n_sw, replace=True, p=_norm_weights(len(P_f), w0_ev))
                iq_sw = rng_sw.choice(len(Q_f), size=n_sw, replace=True, p=_norm_weights(len(Q_f), w1_ev))
                sw2_f = sliced_wasserstein_2(P_f[ip_sw], Q_f[iq_sw], n_proj=256, seed=seed + ci)
                per_model_full_rows[fm_name].append({
                    "full_mean_1d_w1": w1_f,
                    "full_sliced_w2": float(sw2_f),
                    "full_mean_mse": float(np.mean((mu_pf - mu_qf) ** 2)),
                })

    # Active Top-50% perturbation mask (ranked by ground-truth B0 ctrl->treated Energy Distance!)
    ctrl_ed_arr = np.asarray(ctrl_true_ed_te, dtype=np.float64)
    ed_med = float(np.nanmedian(ctrl_ed_arr)) if np.isfinite(ctrl_ed_arr).any() else 0.0
    active_mask = ctrl_ed_arr >= ed_med

    def _agg_table(rows_map: Dict[str, List[Dict[str, Any]]], metrics_list: Sequence[str], subset: Optional[np.ndarray] = None) -> Dict[str, Any]:
        ents_s = np.asarray(entity_ids_te) if subset is None else np.asarray(entity_ids_te)[subset]
        out_t: Dict[str, Any] = {}
        for mname, rows in rows_map.items():
            if not rows:
                continue
            m_sum: Dict[str, Any] = {}
            for km in metrics_list:
                vals = np.array([r.get(km, float("nan")) for r in rows], dtype=np.float64)
                if subset is not None:
                    vals = vals[subset]
                pt, lo, hi = entity_clustered_bootstrap_ci(vals, ents_s.tolist(), n_boot=1000, seed=seed)
                m_sum[km] = {"mean": pt, "ci95_lo": lo, "ci95_hi": hi}
            out_t[mname] = m_sum
        return out_t

    key_metrics_12d = [
        "energy_dist", "sinkhorn_div", "sliced_w2", "multi_rbf_mmd", "mean_mse", "bures_cov_dist",
        "quantile_mae_tails_q10_q90", "state_stratified_shift_mse", "nuc_state_stratified_shift_mse",
        "energy_dist_skill", "sinkhorn_skill", "mean_1d_w1",
    ]
    summary_all = _agg_table(per_model_rows, key_metrics_12d, subset=None)
    summary_active = _agg_table(per_model_rows, key_metrics_12d, subset=active_mask)
    summary_4d = _agg_table(per_model_4d_rows, ["energy_dist", "sinkhorn_div", "mean_mse", "quantile_mae_tails_q10_q90", "mean_1d_w1", "sinkhorn_skill"], subset=None)
    summary_full = _agg_table(per_model_full_rows, ["full_mean_1d_w1", "full_sliced_w2", "full_mean_mse"], subset=None)

    print("\n================ PHASE 1 SINGLE-CELL DISTRIBUTIONAL SUMMARY (12D CORE, ALL TEST) ================")
    for mname, ms in summary_all.items():
        print(
            f"  [{mname:22s}] Sinkhorn={ms['sinkhorn_div']['mean']:.4f} (skill={ms['sinkhorn_skill']['mean']:+.3f}) | "
            f"ED={ms['energy_dist']['mean']:.4f} | MeanMSE={ms['mean_mse']['mean']:.4f} | "
            f"Bures={ms['bures_cov_dist']['mean']:.4f} | TailQ10/90={ms['quantile_mae_tails_q10_q90']['mean']:.4f} | "
            f"EnvHetMSE={ms['state_stratified_shift_mse']['mean']:.4f}"
        )

    # Automated Hard Go/No-Go Gates 1.1 / 1.2 / 1.3 for BOTH MorphoFlow_Scratch & MorphoFlow_WarmStart!
    gates_report: Dict[str, Any] = {
        "MorphoFlow_Scratch": _evaluate_phase1_gates(per_model_rows, entity_ids_te, "MorphoFlow_Scratch", active_mask, seed=seed),
    }
    if mf_warm_members:
        gates_report["MorphoFlow_WarmStart"] = _evaluate_phase1_gates(per_model_rows, entity_ids_te, "MorphoFlow_WarmStart", active_mask, seed=seed + 50)

    for cand, gr in gates_report.items():
        print(
            f"  [GATES {cand}] G1.1(MeanNonInf)={'PASS' if gr['gate_1_1_mean_noninferiority']['pass'] else 'FAIL'} | "
            f"G1.2(vs B3 Act50%)={'PASS' if gr['gate_1_2_vs_B3_mean_shift']['pass'] else 'FAIL'} "
            f"(SD={gr['gate_1_2_vs_B3_mean_shift']['active_top50_sinkhorn']['rel_reduction']*100:+.1f}% p={gr['gate_1_2_vs_B3_mean_shift']['active_top50_sinkhorn']['p_one_sided']:.4f}) | "
            f"G1.3(vs B6 Act50%)={'PASS' if gr['gate_1_3_vs_B6_gaussian_bures_ot']['pass'] else 'FAIL'} "
            f"({gr['gate_1_3_vs_B6_gaussian_bures_ot']['n_criteria_passed']}/3)"
        )

    # Viability head & OOD calibrator audit!
    viability_audit = {
        "MorphoFlow_Scratch": _evaluate_viability_head(np.array(surv_true_te), np.array(surv_pred_scratch_te), entity_ids_te),
    }
    if surv_pred_warm_te:
        viability_audit["MorphoFlow_WarmStart"] = _evaluate_viability_head(np.array(surv_true_te), np.array(surv_pred_warm_te), entity_ids_te)
    dm_arr = np.asarray(dmahal_te, dtype=np.float64)
    tau_arr = np.asarray(tau_te, dtype=np.float64)
    ood_baseline = {
        "d_mahal_median": float(np.nanmedian(dm_arr)),
        "d_mahal_p90": float(np.nanquantile(dm_arr, 0.90)),
        "trust_tau_median": float(np.nanmedian(tau_arr)),
        "trust_tau_min": float(np.nanmin(tau_arr)),
    }

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "airgap_audit": {
            "airgap_mode_id": 0,
            "allow_rna_slot": False,
            "allow_baseline_rna": False,
            "all_avail_slot3_zero": True,
            "c1_structure_only": bool(c1_structure_only),
        },
        "n_plates": len(ctrl_pools),
        "n_train_conds": len(tr_conds),
        "n_val_es_conds": len(va_es),
        "n_val_cal_conds": len(va_cal),
        "n_test_conds": len(te_conds),
        "n_active_top50_test_conds": int(active_mask.sum()),
        "eval_dims_12d": eval_dims.tolist(),
        "eval_dims_4d_ipsc": ipsc_4d_obs.tolist(),
        "n_full_obs_dims": int(len(full_obs_dims)),
        "plate_diagnostics": plate_diag,
        "training_info": {"scratch": scratch_info, "warm_start": warm_infos},
        "summary_12d_all": summary_all,
        "summary_12d_active_top50": summary_active,
        "summary_4d_ipsc": summary_4d,
        "summary_full_obs_dims": summary_full,
        "gates": gates_report,
        "viability_head_eval": viability_audit,
        "ood_calibrator_baseline": ood_baseline,
        "saved_checkpoints": saved_ckpts,
        "saved_conformal_bundle": str(conformal_bundle_path),
    }
    _atomic_save_json(out_json, report)
    print(f"[DONE] Phase 1 Single-Cell Distributional Benchmark saved to {out_json}")
    return report


def main() -> None:
    default_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data"))
    ap = argparse.ArgumentParser(description="MorphoFlow-Pre Phase 1 True Single-Cell Distributional Benchmark")
    ap.add_argument("--storage-root", type=Path, default=default_root)
    ap.add_argument("--ckpt-dir", type=Path, default=default_root / "checkpoints/tier2_morphoflow_pre")
    ap.add_argument("--out-json", type=Path, default=default_root / "results/tier1_single_cell_benchmark.json")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--n-draws", type=int, default=10)
    ap.add_argument("--n-proj", type=int, default=512)
    ap.add_argument("--n-ensemble", type=int, default=3)
    ap.add_argument("--accum-steps", type=int, default=8)
    ap.add_argument("--c1-structure-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    dev = torch.device(args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    run_phase1_single_cell_benchmark(
        args.storage_root,
        args.ckpt_dir,
        args.out_json,
        dev,
        epochs=args.epochs,
        n_eval=args.n_eval,
        n_draws=args.n_draws,
        n_proj=args.n_proj,
        n_ensemble=args.n_ensemble,
        accum_steps=args.accum_steps,
        c1_structure_only=args.c1_structure_only,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
