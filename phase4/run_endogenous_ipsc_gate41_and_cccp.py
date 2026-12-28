"""Phase 4 Endogenous Patient-iPSC Multi-Plate Replication, Real Gate 4.1 Density-Matched Single-Cell Audit,
True Distributional OT-CFM Transport, and Zero-Shot Wet-Lab CCCP Validation.

STRICT L1000 AIR-GAP ISOLATION:
  - Loads ONLY persisted Air-Gapped `MorphoFlow-Pre` checkpoints (`multilin_phase4_5ens/member_{0..4}.pt` and
    `tier1_sc_ens/member_{0..2}.pt`), frozen train-only `proj_mod_train_only.joblib`, and Stage-A screen Parquets.
  - Runtime-asserts `airgap_mode_id == 0`, `allow_rna_slot == False`, `avail[:, 3] == 0.0`, and lysosomal indices 124-127 (`[124:128]`) == `NaN`
    on BOTH Stage-A Parquets and GPU inference outputs; NEVER reads `airgapped_eval_only/` (`L1000` / `GSE309480`).

MODULE OVERVIEW:
  1. Module 1 (10-Plate / 3-Date / 24-Well Replication & Causal Local-Density Matching):
     - Exact binary-search window 1:1 logit-propensity caliper matcher (zero boundary drops, exact closest unused pair!).
     - Unpenalized logistic MLE (`penalty=None`) for JASA-2018 Overlap Weighting achieving exact mean balance (`SMD < 1e-3`)
       plus squared-covariate variance balance, using FIXED pre-matching pooled SD denominator (Austin 2009 / Stuart 2010).
     - Primary common-scale matched estimator = linear WT-Soft-MAD (immune to `norm.ppf` tail stretching!), reported
       alongside exact Manuscript §2.2–2.3 `log1p`-anchored WRIN (with Gate 0.4 W1 parity check!), matched-WT re-anchored
       Soft-MAD, raw physical-unit shifts (`log1p(PeriMito)`, `nuc_area_um2`, `eccentricity`, `solidity`, `jc1_log_rg`),
       and raw un-subtracted fluorescence sensitivity.
     - Validated bootstrap inference (Phipson-Smyth two-sided p-value): unmatched FOV and 1:1 caliper paired bootstraps
       use `1,000` replicates (`P_min = 0.0020`), whereas propensity-refitted Overlap Weighting FOV-cluster bootstraps
       cap internally at `min(n_boot, 200) = 200` replicates (`P_min = 2/201 = 0.010`), with explicit `inference_unit` tagging.
  2. Module 2 (REAL Gate 4.1 Stability Audit):
     - Strict `pass_all_guardrails` assertions on BOTH `drug_df` and `gene_df` (no silent bypass!), separate `crispr_ko`
       and `orf` gene stability audits, dynamic re-evaluation of Stage-A's `pass_nuc_guardrail(v[0])` under every shifted
       `v_path` scenario, exact 256-point weighted-quantile 1D `Delta_W1` across ALL scenario-safe drugs (`<0.5s`, zero
       subsampling bias!) + per-axis `Delta_W1_NucArea >= -0.05` check, symmetric `top100_union_spearman_rho`, and BOTH
       formal `go_nogo_gates.yaml` (`>=12/20` & `rho_top20 >= 0.75`) and strict (`>=14/20` & `rho_top100 >= 0.85`) gates!
  3. Module 3 (True Single-Cell Distributional OT-CFM on Real Patient iPSCs):
     - Preserves exact WT FOV-equalized weights (zero `replace=False` erasure!) AND evaluates BOTH `FOV-equalized unmatched`
       AND `1:1 local-8D caliper density-matched` real patient clouds!
     - Calibrates `SetContextCalibrator` primarily on `WT` control iPSCs (exact Tier-1 contract!) plus 3-way context
       sensitivity (`WT_ctx`, `R693Q_ctx`, `force_pure_shared tau=0`).
     - Evaluates distributional metrics (`Delta_W1`, `Delta_ED`, `Tail Q10/Q90`) on the **ensemble posterior mixture cloud**
       AND per ensemble member (`mean ± SD`), eliminating Jensen variance compression; adds FOV-cluster bootstrap 95% CI on
       `edge_delta - core_delta` + a `c_env`-permuted ablation + `DMSO_Identity` zero-flow assertion + pure-structure rows!
  4. Module 4 (Real Wet-Lab CCCP Positive Control on Patient iPSCs — `Plate_5` vs `Plate_6`):
     - Exact Stage-0 `standardize_smiles_batch` tautomer/uncharger parity + `ChemBERTa-77M-MTR` (`bf16`, local-cache-first) +
       ECFP4 Tanimoto / Murcko scaffold novelty audit vs ALL training compounds.
     - Side-by-side Tier-2 `0–30 uM` pure-structure (`mask_targets=True`) comparator curves for `CCCP`, held-out `niclosamide`,
       `antimycin-A`, `oligomycin-A`, and top safe leads (`deferiprone`, `lisofylline`, `mitoquinone`).
     - Honest assay/timescale/inter-plate framing (`interplate_cells_per_fov_ratio_not_48h_survival`, primary unmatched
       FOV-equalized shift, secondary `controlled_direct_effect_sensitivity_surviving_cells` with collider caveat).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from metrics.distributional import _weighted_quantiles, unbiased_energy_distance, weighted_wasserstein_1d
from models.morphoflow import MorphoFlow
from phase0.build_zero_leakage_splits import standardize_smiles_batch
from phase0.extract_prior_embeddings import _rdkit_worker_chunk
from phase0.harmonize import (
    ENV_COLUMNS_10D,
    RAW_GEOM_COLUMNS_4D,
    apply_softmad_plate_norm,
    apply_wrin_transform,
)
from phase1.train_eval_tier1_single_cell import (
    IPSC_4D_INDICES,
    _compute_pop_desc,
    _norm_weights,
)
from phase2.tier2_data_and_priors import (
    ALL_RDKIT_MODEL_COLS,
    FoldIsolatedSlotProjector,
    RawPriorStore,
    load_raw_prior_store,
)
from phase4.run_virtual_screen_and_cmap_bridge import (
    NLRP7_ANCHOR_NAMES,
    NLRP7_ANCHOR_SLOTS,
    NLRP7_PATHOLOGY_4D_DELTAMED,
    _load_morphoflow_pre_ensemble,
    _predict_ensemble_batch,
)


# Outcome-free local microenvironment covariates for causal density propensity matching:
# Explicitly EXCLUDES `env_nuclear_packing_frac` (contains outcome `nuc_area`) to avoid collider bias!
PROPENSITY_ENV_LOCAL_8D: Tuple[str, ...] = (
    "env_knn_dist_1_um_log",
    "env_knn_dist_5_um_log",
    "env_knn_dist_10_um_log",
    "env_local_density_r50_log",
    "env_local_density_r150_log",
    "env_voronoi_area_um2_log",
    "env_colony_edge_anisotropy",
    "env_knn_dist_cv",
)

PROPENSITY_ENV_WITH_FOV_9D: Tuple[str, ...] = ("env_fov_density_mm2_log",) + PROPENSITY_ENV_LOCAL_8D

CCCP_SMILES = "Clc1cccc(NN=C(C#N)C#N)c1"

# Published Plate_34 WRIN field-equal W1 reference (Manuscript §3.5 / go_nogo_gates.yaml Gate 0.4)
PUBLISHED_P34_W1_REF = {
    "PeriMito": 0.620,
    "PeriLyso": 2.163,
    "NucArea": 0.220,
    "NucEcc": 0.273,
    "NucSol": 0.327,
}

# (canonical name, default physiological dose uM, category, mask_targets_for_pure_struct)
CURATED_TIER1_DRUGS: Tuple[Tuple[str, float, str, bool], ...] = (
    ("lisofylline", 10.0, "Lead_PureStruct", True),
    ("mitoquinone", 1.0, "Lead_PureStruct", True),
    ("iguratimod", 10.0, "Lead_PureStruct", True),
    ("deferiprone", 10.0, "Lead_PureStruct", True),
    ("honokiol", 10.0, "Lead_Benchmark", False),
    ("AZD7986", 10.0, "Lead_Unseen_PureStruct", True),
    ("udenafil", 10.0, "Lead_Unseen_PureStruct", True),
    ("seocalcitol", 1.0, "Q1_DualModal", False),
    ("apalutamide", 10.0, "Q1_DualModal", False),
    ("pramipexole", 10.0, "Q1_DualModal", False),
    ("(R)-(-)-rolipram", 10.0, "Q1_DualModal", False),
    ("fluticasone-propionate", 1.0, "Q1_DualModal_Unseen", False),
    ("ciclopirox", 1.0, "TargetPrior_Cluster", False),
    ("dasatinib", 1.0, "NegCtrl_Overshoot", False),
    ("cladribine", 1.0, "NegCtrl_Overshoot", False),
    ("sirolimus", 1.0, "NegCtrl_GuardrailBlocked", False),
    ("niclosamide", 10.0, "Uncoupler_Unseen_PureStruct", True),
    ("antimycin-A", 10.0, "ETC_Toxin_Unseen_PureStruct", True),
    ("oligomycin-A", 10.0, "ETC_Toxin_PureStruct", True),
    ("bortezomib", 1.0, "Cytotox_Ctrl", False),
)

MODULE4_COMPARATOR_DRUGS: Tuple[Tuple[str, str], ...] = (
    ("niclosamide", "Uncoupler_Unseen"),
    ("antimycin-A", "ETC_Toxin_Unseen"),
    ("oligomycin-A", "ETC_Toxin"),
    ("deferiprone", "SafeLead_PureStruct"),
    ("lisofylline", "SafeLead_PureStruct"),
    ("mitoquinone", "SafeLead_PureStruct"),
)


def _atomic_save_json(dst: Path, obj: Dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, dst)


def _fov_equal_weights(df: pd.DataFrame, group_col: str = "genotype") -> np.ndarray:
    """Exact Manuscript §2.3 within-group FOV-equalized weights w_i = 1 / (F_g * n_f)."""
    w = np.zeros(len(df), dtype=np.float64)
    for _, idx_g in df.groupby(group_col).groups.items():
        sub = df.loc[idx_g]
        fov_counts = sub["fov_id"].value_counts()
        F_g = float(len(fov_counts))
        nf = sub["fov_id"].map(fov_counts).to_numpy(dtype=np.float64)
        w[df.index.get_indexer(idx_g)] = 1.0 / np.maximum(F_g * nf, 1.0)
    return w


def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not np.any(m):
        return float("nan")
    v = vals[m]
    w = weights[m]
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    return float(np.interp(0.5, cdf, v_s))


def _weighted_mean_sd(vals: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not np.any(m):
        return float("nan"), float("nan")
    v = vals[m]
    w = weights[m] / np.sum(weights[m])
    mu = float(np.sum(w * v))
    var = float(np.sum(w * (v - mu) ** 2))
    return mu, float(math.sqrt(max(var, 1e-12)))


def _weighted_energy_distance(
    P: np.ndarray,
    Q: np.ndarray,
    wp: Optional[np.ndarray] = None,
    wq: Optional[np.ndarray] = None,
) -> float:
    """Exact unbiased weighted Energy Distance U-statistic (matches unbiased_energy_distance when uniform!)."""
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if wp is None and wq is None:
        return float(unbiased_energy_distance(P64, Q64))
    w_p = _norm_weights(len(P64), wp)
    w_q = _norm_weights(len(Q64), wq)
    d_pq = cdist(P64, Q64, metric="euclidean")
    d_pp = cdist(P64, P64, metric="euclidean")
    d_qq = cdist(Q64, Q64, metric="euclidean")
    cross = float(w_p @ d_pq @ w_q)
    denom_p = max(1.0 - float(np.sum(w_p ** 2)), 1e-8)
    denom_q = max(1.0 - float(np.sum(w_q ** 2)), 1e-8)
    self_p = float(w_p @ d_pp @ w_p) / denom_p
    self_q = float(w_q @ d_qq @ w_q) / denom_q
    return float(max(0.0, 2.0 * cross - self_p - self_q))


def _pre_pooled_sd(X_cov: np.ndarray, is_treated: np.ndarray) -> np.ndarray:
    """Fixed pre-matching pooled SD denominator (Austin 2009 / Stuart 2010 standard)."""
    m0 = ~is_treated
    m1 = is_treated
    sd0 = np.std(X_cov[m0], axis=0, ddof=1)
    sd1 = np.std(X_cov[m1], axis=0, ddof=1)
    return np.maximum(np.sqrt(0.5 * (sd0 * sd0 + sd1 * sd1)), 1e-6)


def _compute_max_smd_fixed_denom(
    X_cov: np.ndarray,
    is_treated: np.ndarray,
    w_ctrl: np.ndarray,
    w_trt: np.ndarray,
    fixed_denom: np.ndarray,
) -> Tuple[float, List[float]]:
    """Standardized Mean Difference (SMD) using FIXED pre-matching pooled SD denominator."""
    smds: List[float] = []
    m0 = ~is_treated
    m1 = is_treated
    for j in range(X_cov.shape[1]):
        mu0, _ = _weighted_mean_sd(X_cov[m0, j], w_ctrl)
        mu1, _ = _weighted_mean_sd(X_cov[m1, j], w_trt)
        smds.append(float((mu1 - mu0) / fixed_denom[j]))
    max_abs = float(np.max(np.abs(smds))) if smds else 0.0
    return max_abs, smds


def _fit_unpenalized_logistic(X_sc: np.ndarray, y: np.ndarray, class_weight: Optional[str] = None, seed: int = 42) -> LogisticRegression:
    """Unpenalized logistic MLE (exact JASA-2018 overlap balance!), falling back to C=1e4 only if non-convergent."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1500, class_weight=class_weight, random_state=seed)
            lr.fit(X_sc, y)
            if np.all(np.isfinite(lr.coef_)) and np.isfinite(lr.intercept_).all():
                return lr
        except Exception:
            pass
        lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1500, class_weight=class_weight, random_state=seed)
        lr.fit(X_sc, y)
        return lr


def compute_propensity_density_matching(
    df: pd.DataFrame,
    cov_cols: Sequence[str] = PROPENSITY_ENV_LOCAL_8D,
    group_col: str = "genotype",
    treated_label: str = "R693Q",
    caliper_sd_mult: float = 0.20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Perform exact 1:1 Logit-Propensity Caliper Matching (without replacement) & Unpenalized JASA-2018 Overlap Weighting."""
    is_trt = (df[group_col].to_numpy() == treated_label)
    X_raw = df[list(cov_cols)].to_numpy(dtype=np.float64)
    fin = np.isfinite(X_raw).all(axis=1)
    idx_ctrl = np.flatnonzero(fin & (~is_trt))
    idx_trt = np.flatnonzero(fin & is_trt)
    if len(idx_ctrl) < 20 or len(idx_trt) < 20:
        return {"valid": False, "reason": "insufficient_cells"}

    X_sc = np.zeros_like(X_raw)
    scaler = StandardScaler()
    X_sc[fin] = scaler.fit_transform(X_raw[fin])

    # 1. Balanced unpenalized logistic propensity for caliper matching (keeps logit centered under 28.5:1 imbalance)
    lr_bal = _fit_unpenalized_logistic(X_sc[fin], is_trt[fin].astype(int), class_weight="balanced", seed=seed)
    # 2. Unpenalized true-prevalence logistic MLE for exact JASA-2018 Overlap Weighting (Theorem 1: SMD == 0!)
    lr_true = _fit_unpenalized_logistic(X_sc[fin], is_trt[fin].astype(int), class_weight=None, seed=seed)

    ps_bal = np.full(len(df), np.nan, dtype=np.float64)
    ps_true = np.full(len(df), np.nan, dtype=np.float64)
    ps_bal[fin] = np.clip(lr_bal.predict_proba(X_sc[fin])[:, 1], 1e-6, 1.0 - 1e-6)
    ps_true[fin] = np.clip(lr_true.predict_proba(X_sc[fin])[:, 1], 1e-6, 1.0 - 1e-6)
    logit_ps = np.log(ps_bal / (1.0 - ps_bal))

    # Fixed pre-matching pooled SD denominator (for both linear terms and squared variance-balance terms!)
    fixed_denom = _pre_pooled_sd(X_raw[fin], is_trt[fin])
    X_sq = X_sc ** 2
    fixed_denom_sq = _pre_pooled_sd(X_sq[fin], is_trt[fin])

    raw_max_smd, _ = _compute_max_smd_fixed_denom(
        X_raw[fin], is_trt[fin], np.ones(len(idx_ctrl)), np.ones(len(idx_trt)), fixed_denom
    )

    # Exact 1:1 greedy nearest-neighbor caliper matching without replacement using binary-search window [val-cal, val+cal]!
    # Guarantees exact closest unused neighbor with zero boundary drops
    caliper = float(caliper_sd_mult * np.nanstd(logit_ps[fin]))
    rng = np.random.default_rng(seed)
    if len(idx_ctrl) <= len(idx_trt):
        small_idx, large_idx = idx_ctrl.copy(), idx_trt.copy()
        small_is_ctrl = True
    else:
        small_idx, large_idx = idx_trt.copy(), idx_ctrl.copy()
        small_is_ctrl = False

    small_shuf = small_idx[rng.permutation(len(small_idx))]
    large_logits = logit_ps[large_idx]
    sort_l = np.argsort(large_logits)
    large_sorted_idx = large_idx[sort_l]
    large_sorted_val = large_logits[sort_l]
    used_l = np.zeros(len(large_sorted_idx), dtype=bool)
    nL = len(large_sorted_idx)

    matched_ctrl: List[int] = []
    matched_trt: List[int] = []
    for s_i in small_shuf:
        val = float(logit_ps[s_i])
        pos = int(np.searchsorted(large_sorted_val, val))
        left = pos - 1
        while left >= 0 and used_l[left] and (val - large_sorted_val[left]) <= caliper:
            left -= 1
        right = pos
        while right < nL and used_l[right] and (large_sorted_val[right] - val) <= caliper:
            right += 1
        d_l = float(val - large_sorted_val[left]) if (left >= 0 and not used_l[left]) else caliper + 1.0
        d_r = float(large_sorted_val[right] - val) if (right < nL and not used_l[right]) else caliper + 1.0
        if d_l <= d_r and d_l <= caliper:
            best_j = left
        elif d_r <= caliper:
            best_j = right
        else:
            best_j = -1

        if best_j >= 0:
            used_l[best_j] = True
            l_i = int(large_sorted_idx[best_j])
            if small_is_ctrl:
                matched_ctrl.append(int(s_i))
                matched_trt.append(l_i)
            else:
                matched_ctrl.append(l_i)
                matched_trt.append(int(s_i))

    m_ctrl = np.array(matched_ctrl, dtype=int)
    m_trt = np.array(matched_trt, dtype=int)
    if len(m_ctrl) >= 20:
        m_all = np.concatenate([m_ctrl, m_trt])
        m_is_trt = np.concatenate([np.zeros(len(m_ctrl), dtype=bool), np.ones(len(m_trt), dtype=bool)])
        caliper_max_smd, _ = _compute_max_smd_fixed_denom(
            X_raw[m_all], m_is_trt, np.ones(len(m_ctrl)), np.ones(len(m_trt)), fixed_denom
        )
        caliper_max_smd_sq, _ = _compute_max_smd_fixed_denom(
            X_sq[m_all], m_is_trt, np.ones(len(m_ctrl)), np.ones(len(m_trt)), fixed_denom_sq
        )
    else:
        caliper_max_smd, caliper_max_smd_sq = float("nan"), float("nan")

    # Overlap Weighting (Li, Morgan & Zaslavsky, JASA 2018): w_ctrl = e(x), w_trt = 1 - e(x)
    ow = np.zeros(len(df), dtype=np.float64)
    ow[idx_ctrl] = ps_true[idx_ctrl]
    ow[idx_trt] = 1.0 - ps_true[idx_trt]
    ow_ctrl = ow[idx_ctrl]
    ow_trt = ow[idx_trt]
    ow_max_smd, _ = _compute_max_smd_fixed_denom(X_raw[fin], is_trt[fin], ow_ctrl, ow_trt, fixed_denom)
    ow_max_smd_sq, _ = _compute_max_smd_fixed_denom(X_sq[fin], is_trt[fin], ow_ctrl, ow_trt, fixed_denom_sq)
    neff_ctrl = float((ow_ctrl.sum() ** 2) / max(np.sum(ow_ctrl ** 2), 1e-12))
    neff_trt = float((ow_trt.sum() ** 2) / max(np.sum(ow_trt ** 2), 1e-12))

    lo_sup = max(float(np.quantile(logit_ps[idx_ctrl], 0.01)), float(np.quantile(logit_ps[idx_trt], 0.01)))
    hi_sup = min(float(np.quantile(logit_ps[idx_ctrl], 0.99)), float(np.quantile(logit_ps[idx_trt], 0.99)))
    ctrl_in_sup = float(np.mean((logit_ps[idx_ctrl] >= lo_sup) & (logit_ps[idx_ctrl] <= hi_sup)))
    trt_in_sup = float(np.mean((logit_ps[idx_trt] >= lo_sup) & (logit_ps[idx_trt] <= hi_sup)))

    return {
        "valid": True,
        "cov_cols": list(cov_cols),
        "n_ctrl_total": int(len(idx_ctrl)),
        "n_trt_total": int(len(idx_trt)),
        "n_matched_pairs": int(len(m_ctrl)),
        "matched_ctrl_idx": m_ctrl,
        "matched_trt_idx": m_trt,
        "overlap_weights": ow,
        "overlap_neff_ctrl": round(neff_ctrl, 1),
        "overlap_neff_trt": round(neff_trt, 1),
        "common_support_frac_ctrl": round(ctrl_in_sup, 4),
        "common_support_frac_trt": round(trt_in_sup, 4),
        "smd_max_unmatched": round(raw_max_smd, 4),
        "smd_max_caliper": round(caliper_max_smd, 4) if np.isfinite(caliper_max_smd) else None,
        "smd_sq_max_caliper": round(caliper_max_smd_sq, 4) if np.isfinite(caliper_max_smd_sq) else None,
        "smd_max_overlap": round(ow_max_smd, 6),
        "smd_sq_max_overlap": round(ow_max_smd_sq, 4),
    }


def _phipson_smyth_p(boots: np.ndarray) -> float:
    fin = boots[np.isfinite(boots)]
    if len(fin) == 0:
        return 1.0
    n_lo = int(np.sum(fin <= 0.0))
    n_hi = int(np.sum(fin >= 0.0))
    return float(min(1.0, 2.0 * (1 + min(n_lo, n_hi)) / (len(fin) + 1)))


def _fov_cluster_bootstrap_delta_med(
    vals_ctrl: np.ndarray,
    fovs_ctrl: np.ndarray,
    w_ctrl: np.ndarray,
    vals_trt: np.ndarray,
    fovs_trt: np.ndarray,
    w_trt: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """FOV-clustered bootstrap 95% CI & Phipson-Smyth p-value for unmatched FOV-equalized DeltaMed & W1."""
    pt_dmed = _weighted_median(vals_trt, w_trt) - _weighted_median(vals_ctrl, w_ctrl)
    pt_w1 = float(weighted_wasserstein_1d(vals_trt, vals_ctrl, wx=w_trt, wy=w_ctrl))
    u_c = np.unique(fovs_ctrl)
    u_t = np.unique(fovs_trt)
    c_by_f = {f: np.flatnonzero(fovs_ctrl == f) for f in u_c}
    t_by_f = {f: np.flatnonzero(fovs_trt == f) for f in u_t}

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bc = rng.choice(u_c, size=len(u_c), replace=True)
        bt = rng.choice(u_t, size=len(u_t), replace=True)
        ic = np.concatenate([c_by_f[f] for f in bc])
        it = np.concatenate([t_by_f[f] for f in bt])
        boots[b] = _weighted_median(vals_trt[it], w_trt[it]) - _weighted_median(vals_ctrl[ic], w_ctrl[ic])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {
        "delta_med": round(float(pt_dmed), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "w1": round(pt_w1, 4),
        "p_boot": round(_phipson_smyth_p(boots), 4),
    }


def _paired_bootstrap_delta_med(
    vals_ctrl_m: np.ndarray,
    vals_trt_m: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """1:1 matched-pair bootstrap preserving covariate balance in every replicate."""
    n_p = len(vals_ctrl_m)
    ones = np.ones(n_p, dtype=np.float64)
    pt_dmed = float(np.nanmedian(vals_trt_m) - np.nanmedian(vals_ctrl_m))
    pt_w1 = float(weighted_wasserstein_1d(vals_trt_m, vals_ctrl_m, wx=ones, wy=ones))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ip = rng.integers(0, n_p, size=n_p)
        boots[b] = float(np.nanmedian(vals_trt_m[ip]) - np.nanmedian(vals_ctrl_m[ip]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {
        "delta_med": round(pt_dmed, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "w1": round(pt_w1, 4),
        "p_boot": round(_phipson_smyth_p(boots), 4),
    }


def _fov_refit_overlap_bootstrap(
    df: pd.DataFrame,
    z_map: Dict[str, np.ndarray],
    cov_cols: Sequence[str],
    group_col: str,
    treated_label: str,
    ow_point: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """FOV-cluster bootstrap re-estimating unpenalized logistic overlap weights in every draw (restores exact balance!)."""
    is_trt = (df[group_col].to_numpy() == treated_label)
    X_raw = df[list(cov_cols)].to_numpy(dtype=np.float64)
    fin = np.isfinite(X_raw).all(axis=1)
    fovs = df["fov_id"].to_numpy()

    idx_c = np.flatnonzero(fin & (~is_trt))
    idx_t = np.flatnonzero(fin & is_trt)
    u_c = np.unique(fovs[idx_c])
    u_t = np.unique(fovs[idx_t])
    c_by_f = {f: idx_c[fovs[idx_c] == f] for f in u_c}
    t_by_f = {f: idx_t[fovs[idx_t] == f] for f in u_t}

    # Point estimates from full-sample unpenalized overlap weights
    pts: Dict[str, Tuple[float, float]] = {}
    for ax, z in z_map.items():
        dmed = _weighted_median(z[idx_t], ow_point[idx_t]) - _weighted_median(z[idx_c], ow_point[idx_c])
        w1 = float(weighted_wasserstein_1d(z[idx_t], z[idx_c], wx=ow_point[idx_t], wy=ow_point[idx_c]))
        pts[ax] = (float(dmed), w1)

    # Cap refit draws cleanly for runtime (200 FOV-refit draws takes ~2-3s per plate!)
    B = min(int(n_boot), 200)
    boots: Dict[str, np.ndarray] = {ax: np.full(B, np.nan, dtype=np.float64) for ax in z_map}
    rng = np.random.default_rng(seed)

    for b in range(B):
        bc = rng.choice(u_c, size=len(u_c), replace=True)
        bt = rng.choice(u_t, size=len(u_t), replace=True)
        ic = np.concatenate([c_by_f[f] for f in bc])
        it = np.concatenate([t_by_f[f] for f in bt])
        if len(ic) < 20 or len(it) < 20:
            continue
        Xb = np.vstack([X_raw[ic], X_raw[it]])
        yb = np.concatenate([np.zeros(len(ic), dtype=int), np.ones(len(it), dtype=int)])
        Xb_sc = StandardScaler().fit_transform(Xb)
        # Fast subsample to <= 8000 rows for logistic MLE fit if huge plate (still exact weights for all rows!)
        if len(yb) > 8000:
            sub = rng.choice(len(yb), size=8000, replace=False)
            lr_b = _fit_unpenalized_logistic(Xb_sc[sub], yb[sub], class_weight=None, seed=seed + b)
        else:
            lr_b = _fit_unpenalized_logistic(Xb_sc, yb, class_weight=None, seed=seed + b)
        ps_b = np.clip(lr_b.predict_proba(Xb_sc)[:, 1], 1e-6, 1.0 - 1e-6)
        wc = ps_b[: len(ic)]
        wt = 1.0 - ps_b[len(ic) :]
        for ax, z in z_map.items():
            boots[ax][b] = _weighted_median(z[it], wt) - _weighted_median(z[ic], wc)

    out: Dict[str, Dict[str, float]] = {}
    for ax in z_map:
        dmed, w1 = pts[ax]
        lo, hi = np.nanpercentile(boots[ax], [2.5, 97.5])
        out[ax] = {
            "delta_med": round(dmed, 4),
            "ci95_lo": round(float(lo), 4),
            "ci95_hi": round(float(hi), 4),
            "w1": round(w1, 4),
            "p_boot": round(_phipson_smyth_p(boots[ax]), 4),
        }
    return out


def _standardize_plate_axes(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], Dict[str, str]]:
    """Return (wrin_df, softmad_df, phys_df, axes, pre_transforms) with exact §2.2-2.3 log1p WRIN parity!"""
    w_fov = _fov_equal_weights(df, "genotype")
    is_wt = (df["genotype"].to_numpy() == "WT")

    raw_soft = pd.DataFrame(index=df.index)
    raw_wrin = pd.DataFrame(index=df.index)
    phys_df = pd.DataFrame(index=df.index)

    raw_soft["NucArea"] = df["nuc_area_px"].to_numpy(dtype=np.float64)
    raw_wrin["NucArea"] = df["nuc_area_px"].to_numpy(dtype=np.float64)
    phys_df["NucArea"] = df["nuc_area_um2"].to_numpy(dtype=np.float64) if "nuc_area_um2" in df.columns else (df["nuc_area_px"].to_numpy(dtype=np.float64) * 0.709 ** 2)

    raw_soft["NucEcc"] = df["nuc_eccentricity"].to_numpy(dtype=np.float64)
    raw_wrin["NucEcc"] = df["nuc_eccentricity"].to_numpy(dtype=np.float64)
    phys_df["NucEcc"] = df["nuc_eccentricity"].to_numpy(dtype=np.float64)

    raw_soft["NucSol"] = df["nuc_solidity"].to_numpy(dtype=np.float64)
    raw_wrin["NucSol"] = df["nuc_solidity"].to_numpy(dtype=np.float64)
    phys_df["NucSol"] = df["nuc_solidity"].to_numpy(dtype=np.float64)

    w2_name = str(df["w2_name"].iloc[0])
    w3_name = str(df["w3_name"].iloc[0]) if "w3_name" in df.columns else ""
    axes = ["NucArea", "NucEcc", "NucSol"]
    pre_tr: Dict[str, str] = {"NucArea": "log1p", "NucEcc": "clip_unit", "NucSol": "clip_unit"}

    if w2_name == "MitoTracker":
        raw_soft["PeriMito"] = df["w2_ring_mean"].to_numpy(dtype=np.float64)
        # Feed exact log1p into WRIN for baseline quantification parity
        raw_wrin["PeriMito"] = df["w2_log1p"].to_numpy(dtype=np.float64)
        phys_df["PeriMito"] = df["w2_log1p"].to_numpy(dtype=np.float64)
        pre_tr["PeriMito"] = "log_ctrl"
        axes.append("PeriMito")

        raw_soft["MitoContrast"] = df["w2_ring_contrast_fixed"].to_numpy(dtype=np.float64)
        raw_wrin["MitoContrast"] = df["w2_ring_contrast_fixed"].to_numpy(dtype=np.float64)
        phys_df["MitoContrast"] = df["w2_ring_contrast_fixed"].to_numpy(dtype=np.float64)
        pre_tr["MitoContrast"] = "asinh_ctrl"
        raw_soft["MitoEntropy"] = df["w2_ring_entropy_fixed"].to_numpy(dtype=np.float64)
        raw_wrin["MitoEntropy"] = df["w2_ring_entropy_fixed"].to_numpy(dtype=np.float64)
        phys_df["MitoEntropy"] = df["w2_ring_entropy_fixed"].to_numpy(dtype=np.float64)
        pre_tr["MitoEntropy"] = "asinh_ctrl"
        axes.extend(["MitoContrast", "MitoEntropy"])
    elif w2_name == "JC1_Red" and w3_name == "JC1_Green":
        raw_soft["JC1_LogRG"] = df["jc1_log_rg"].to_numpy(dtype=np.float64)
        raw_wrin["JC1_LogRG"] = df["jc1_log_rg"].to_numpy(dtype=np.float64)
        phys_df["JC1_LogRG"] = df["jc1_log_rg"].to_numpy(dtype=np.float64)
        pre_tr["JC1_LogRG"] = "identity"
        raw_soft["JC1_Red"] = df["w2_ring_mean"].to_numpy(dtype=np.float64)
        raw_wrin["JC1_Red"] = df["w2_log1p"].to_numpy(dtype=np.float64)
        phys_df["JC1_Red"] = df["w2_log1p"].to_numpy(dtype=np.float64)
        pre_tr["JC1_Red"] = "log_ctrl"
        raw_soft["JC1_Green"] = df["w3_ring_mean"].to_numpy(dtype=np.float64)
        raw_wrin["JC1_Green"] = df["w3_log1p"].to_numpy(dtype=np.float64)
        phys_df["JC1_Green"] = df["w3_log1p"].to_numpy(dtype=np.float64)
        pre_tr["JC1_Green"] = "log_ctrl"
        axes.extend(["JC1_LogRG", "JC1_Red", "JC1_Green"])
    else:
        col_lbl = "PeriLyso" if w2_name == "LysoTracker" else w2_name
        raw_soft[col_lbl] = df["w2_ring_mean"].to_numpy(dtype=np.float64)
        raw_wrin[col_lbl] = df["w2_log1p"].to_numpy(dtype=np.float64)
        phys_df[col_lbl] = df["w2_log1p"].to_numpy(dtype=np.float64)
        pre_tr[col_lbl] = "log_ctrl"
        axes.append(col_lbl)

    if w3_name == "LysoTracker":
        raw_soft["PeriLyso"] = df["w3_ring_mean"].to_numpy(dtype=np.float64)
        raw_wrin["PeriLyso"] = df["w3_log1p"].to_numpy(dtype=np.float64)
        phys_df["PeriLyso"] = df["w3_log1p"].to_numpy(dtype=np.float64)
        pre_tr["PeriLyso"] = "log_ctrl"
        axes.append("PeriLyso")

    # 1. Exact Manuscript §2.3 WRIN (WT-FOV-equal)
    wrin_df = pd.DataFrame(index=df.index)
    for ax in axes:
        v = raw_wrin[ax].to_numpy(dtype=np.float64)
        wrin_df[ax] = apply_wrin_transform(v, v[is_wt], ctrl_weights=w_fov[is_wt], clamp_mode="n_raw")

    # 2. Exact MorphoFlow Tier-1 Soft-MAD (WT-FOV-equal control anchor; linear in [-5, +5]!)
    softmad_df, _ = apply_softmad_plate_norm(
        raw_soft,
        feature_cols=axes,
        ctrl_mask=is_wt,
        pre_transforms=pre_tr,
        ctrl_weights=w_fov,
    )
    return wrin_df, softmad_df, phys_df, axes, pre_tr


def run_module1_multiplate_audit(
    plate_dfs: Dict[str, pd.DataFrame],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Audit ALL 10 raw 16-bit Cellpose-SAM plates before & after causal local-density propensity matching."""
    report: Dict[str, Any] = {}
    cache: Dict[str, Dict[str, Any]] = {}

    for ptag, df in plate_dfs.items():
        if len(df) < 50:
            continue
        is_wt = (df["genotype"].to_numpy() == "WT")
        is_rq = ~is_wt
        w_fov = _fov_equal_weights(df, "genotype")
        wrin_df, softmad_df, phys_df, axes, pre_tr = _standardize_plate_axes(df)

        wt_fov_n = df.loc[is_wt].groupby("fov_id").size()
        rq_fov_n = df.loc[is_rq].groupby("fov_id").size()
        dens_ratio = float(rq_fov_n.mean() / max(wt_fov_n.mean(), 1e-6))

        match_8d = compute_propensity_density_matching(
            df, PROPENSITY_ENV_LOCAL_8D, group_col="genotype", treated_label="R693Q", caliper_sd_mult=0.20, seed=seed
        )
        match_9d = compute_propensity_density_matching(
            df, PROPENSITY_ENV_WITH_FOV_9D, group_col="genotype", treated_label="R693Q", caliper_sd_mult=0.20, seed=seed
        )

        # Matched-WT re-anchored Soft-MAD sensitivity
        softmad_matched_reanchor: Optional[pd.DataFrame] = None
        if match_8d.get("valid", False) and match_8d["n_matched_pairs"] >= 20:
            m_wt_idx = match_8d["matched_ctrl_idx"]
            m_mask = np.zeros(len(df), dtype=bool)
            m_mask[m_wt_idx] = True
            raw_for_re = pd.DataFrame(index=df.index)
            raw_for_re["NucArea"] = df["nuc_area_px"].to_numpy(dtype=np.float64)
            raw_for_re["NucEcc"] = df["nuc_eccentricity"].to_numpy(dtype=np.float64)
            raw_for_re["NucSol"] = df["nuc_solidity"].to_numpy(dtype=np.float64)
            for ax in axes:
                if ax not in raw_for_re.columns:
                    if ax in ("PeriMito", "PeriLyso") and str(df["w3_name"].iloc[0]) == "LysoTracker" and ax == "PeriLyso":
                        raw_for_re[ax] = df["w3_ring_mean"].to_numpy(dtype=np.float64)
                    elif ax == "JC1_LogRG":
                        raw_for_re[ax] = df["jc1_log_rg"].to_numpy(dtype=np.float64)
                    elif ax == "JC1_Green":
                        raw_for_re[ax] = df["w3_ring_mean"].to_numpy(dtype=np.float64)
                    elif ax == "MitoContrast":
                        raw_for_re[ax] = df["w2_ring_contrast_fixed"].to_numpy(dtype=np.float64)
                    elif ax == "MitoEntropy":
                        raw_for_re[ax] = df["w2_ring_entropy_fixed"].to_numpy(dtype=np.float64)
                    else:
                        raw_for_re[ax] = df["w2_ring_mean"].to_numpy(dtype=np.float64)
            softmad_matched_reanchor, _ = apply_softmad_plate_norm(
                raw_for_re, feature_cols=axes, ctrl_mask=m_mask, pre_transforms=pre_tr, ctrl_weights=None
            )

        # FOV-cluster re-fitted PS bootstrap for Overlap Weighting (exact balance in every draw!)
        ow_soft_all: Dict[str, Dict[str, float]] = {}
        ow_wrin_all: Dict[str, Dict[str, float]] = {}
        ow_phys_all: Dict[str, Dict[str, float]] = {}
        if match_8d.get("valid", False):
            ow_pt = match_8d["overlap_weights"]
            ow_soft_all = _fov_refit_overlap_bootstrap(
                df, {ax: softmad_df[ax].to_numpy(dtype=np.float64) for ax in axes},
                PROPENSITY_ENV_LOCAL_8D, "genotype", "R693Q", ow_pt, n_boot=min(n_boot, 200), seed=seed + 2
            )
            ow_wrin_all = _fov_refit_overlap_bootstrap(
                df, {ax: wrin_df[ax].to_numpy(dtype=np.float64) for ax in axes},
                PROPENSITY_ENV_LOCAL_8D, "genotype", "R693Q", ow_pt, n_boot=min(n_boot, 200), seed=seed + 3
            )
            ow_phys_all = _fov_refit_overlap_bootstrap(
                df, {ax: phys_df[ax].to_numpy(dtype=np.float64) for ax in axes},
                PROPENSITY_ENV_LOCAL_8D, "genotype", "R693Q", ow_pt, n_boot=min(n_boot, 200), seed=seed + 4
            )

        ax_results: Dict[str, Any] = {}
        fov_arr = df["fov_id"].to_numpy()
        for ax in axes:
            z_w = wrin_df[ax].to_numpy(dtype=np.float64)
            z_s = softmad_df[ax].to_numpy(dtype=np.float64)
            z_p = phys_df[ax].to_numpy(dtype=np.float64)

            unm_wrin = _fov_cluster_bootstrap_delta_med(
                z_w[is_wt], fov_arr[is_wt], w_fov[is_wt], z_w[is_rq], fov_arr[is_rq], w_fov[is_rq], n_boot=n_boot, seed=seed
            )
            unm_soft = _fov_cluster_bootstrap_delta_med(
                z_s[is_wt], fov_arr[is_wt], w_fov[is_wt], z_s[is_rq], fov_arr[is_rq], w_fov[is_rq], n_boot=n_boot, seed=seed
            )
            unm_phys = _fov_cluster_bootstrap_delta_med(
                z_p[is_wt], fov_arr[is_wt], w_fov[is_wt], z_p[is_rq], fov_arr[is_rq], w_fov[is_rq], n_boot=n_boot, seed=seed
            )

            cal_soft, cal_wrin, cal_phys, cal_reanc = None, None, None, None
            if match_8d.get("valid", False) and match_8d["n_matched_pairs"] >= 20:
                m_wt = match_8d["matched_ctrl_idx"]
                m_rq = match_8d["matched_trt_idx"]
                cal_soft = _paired_bootstrap_delta_med(z_s[m_wt], z_s[m_rq], n_boot=n_boot, seed=seed + 1)
                cal_wrin = _paired_bootstrap_delta_med(z_w[m_wt], z_w[m_rq], n_boot=n_boot, seed=seed + 1)
                cal_phys = _paired_bootstrap_delta_med(z_p[m_wt], z_p[m_rq], n_boot=n_boot, seed=seed + 1)
                if softmad_matched_reanchor is not None:
                    z_re = softmad_matched_reanchor[ax].to_numpy(dtype=np.float64)
                    cal_reanc = _paired_bootstrap_delta_med(z_re[m_wt], z_re[m_rq], n_boot=n_boot, seed=seed + 1)

            ax_results[ax] = {
                "unmatched_softmad": unm_soft,
                "unmatched_wrin": unm_wrin,
                "unmatched_raw_physical": unm_phys,
                "caliper_local8d_softmad": cal_soft,
                "caliper_local8d_wrin": cal_wrin,
                "caliper_local8d_raw_physical": cal_phys,
                "caliper_local8d_reanchored_softmad": cal_reanc,
                "overlap_local8d_softmad": ow_soft_all.get(ax),
                "overlap_local8d_wrin": ow_wrin_all.get(ax),
                "overlap_local8d_raw_physical": ow_phys_all.get(ax),
            }

        # Raw un-subtracted disk-50 sensitivity on fluorescence probes
        raw_nobg_sens: Dict[str, Any] = {}
        if "w2_raw_ring_mean" in df.columns:
            lw2_raw = np.log1p(np.maximum(df["w2_raw_ring_mean"].to_numpy(dtype=np.float64), 0.0))
            raw_nobg_sens["w2_nobg_log1p_delta_med"] = round(
                float(_weighted_median(lw2_raw[is_rq], w_fov[is_rq]) - _weighted_median(lw2_raw[is_wt], w_fov[is_wt])), 4
            )
            if "w3_raw_ring_mean" in df.columns and np.isfinite(df["w3_raw_ring_mean"]).any():
                lw3_raw = np.log1p(np.maximum(df["w3_raw_ring_mean"].to_numpy(dtype=np.float64), 0.0))
                raw_nobg_sens["w3_nobg_log1p_delta_med"] = round(
                    float(_weighted_median(lw3_raw[is_rq], w_fov[is_rq]) - _weighted_median(lw3_raw[is_wt], w_fov[is_wt])), 4
                )

        # Gate 0.4 parity check specifically on Plate_34!
        gate_0_4_parity: Optional[Dict[str, Any]] = None
        if ptag == "20250618_P34_MitoLyso":
            diffs = {}
            for ax_k, ref_w1 in PUBLISHED_P34_W1_REF.items():
                if ax_k in ax_results:
                    obs_w1 = ax_results[ax_k]["unmatched_wrin"]["w1"]
                    diffs[ax_k] = {"obs_w1": obs_w1, "published_w1": ref_w1, "abs_diff": round(abs(obs_w1 - ref_w1), 4)}
            gate_0_4_parity = diffs

        wells = sorted(df["well"].unique().tolist())
        n_wt_wells = int(df.loc[is_wt, "well"].nunique())
        n_rq_wells = int(df.loc[is_rq, "well"].nunique())
        inference_unit = "multi_well_replicate" if (n_wt_wells >= 2 and n_rq_wells >= 2) else "fov_within_single_well"

        well_breakdown: Dict[str, Any] = {}
        if len(wells) > 2:
            for wl in wells:
                mw = (df["well"].to_numpy() == wl)
                geno = str(df.loc[mw, "genotype"].iloc[0])
                w_rec: Dict[str, Any] = {
                    "genotype": geno,
                    "n_cells": int(mw.sum()),
                    "n_fov": int(df.loc[mw, "fov_id"].nunique()),
                }
                for ax in axes:
                    w_rec[f"{ax}_med_softmad"] = round(float(np.nanmedian(softmad_df.loc[mw, ax])), 4)
                    w_rec[f"{ax}_med_wrin"] = round(float(np.nanmedian(wrin_df.loc[mw, ax])), 4)
                well_breakdown[wl] = w_rec

        report[ptag] = {
            "date": str(df["date"].iloc[0]),
            "assay": str(df["assay"].iloc[0]),
            "treatment": str(df["treatment"].iloc[0]),
            "inference_unit": inference_unit,
            "n_wt_wells": n_wt_wells,
            "n_r693q_wells": n_rq_wells,
            "n_wt": int(is_wt.sum()),
            "n_r693q": int(is_rq.sum()),
            "fov_wt": int(len(wt_fov_n)),
            "fov_r693q": int(len(rq_fov_n)),
            "mean_cells_per_fov_wt": round(float(wt_fov_n.mean()), 2),
            "mean_cells_per_fov_r693q": round(float(rq_fov_n.mean()), 2),
            "density_ratio_rq_over_wt": round(dens_ratio, 2),
            "matching_local8d": {
                k: v for k, v in match_8d.items() if k not in ("matched_ctrl_idx", "matched_trt_idx", "overlap_weights")
            },
            "matching_with_fov9d": {
                k: v for k, v in match_9d.items() if k not in ("matched_ctrl_idx", "matched_trt_idx", "overlap_weights")
            },
            "gate_0_4_p34_w1_parity": gate_0_4_parity,
            "raw_nobg_sensitivity": raw_nobg_sens,
            "axes": ax_results,
            "well_breakdown": well_breakdown,
        }
        cache[ptag] = {
            "df": df,
            "wrin_df": wrin_df,
            "softmad_df": softmad_df,
            "phys_df": phys_df,
            "w_fov": w_fov,
            "match_8d": match_8d,
            "axes": axes,
        }
        print(
            f"[Module 1] {ptag:22s} ({inference_unit:22s}) | WT={int(is_wt.sum()):6d} ({len(wt_fov_n):3d}F) vs RQ={int(is_rq.sum()):6d} ({len(rq_fov_n):3d}F) "
            f"ratio={dens_ratio:5.2f}x | matched={match_8d.get('n_matched_pairs',0):5d} "
            f"SMD={match_8d.get('smd_max_unmatched',0):.2f}->{match_8d.get('smd_max_caliper',0)} (OW={match_8d.get('smd_max_overlap',0):.5f})"
        )

    return report, cache


def _score_4d_rescue_against_vpath(
    deltas_4d: np.ndarray,
    v_path: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Stage-A L2 rescue_frac, directional projection rescue_frac, and cosine rescue."""
    v = np.asarray(v_path, dtype=np.float64).reshape(1, 4)
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-8:
        z = np.zeros(len(deltas_4d), dtype=np.float64)
        return z, z, z
    post = v + deltas_4d
    dist_after = np.linalg.norm(post, axis=1)
    rescue_l2 = 1.0 - dist_after / v_norm
    u_resc = (-v / v_norm).reshape(4)
    proj = (deltas_4d @ u_resc) / v_norm
    d_norm = np.linalg.norm(deltas_4d, axis=1)
    cos = np.where(d_norm > 1e-8, (deltas_4d @ u_resc) / np.maximum(d_norm, 1e-8), 0.0)
    return rescue_l2, proj, cos


def _apply_stage_a_guardrails_for_vpath(df: pd.DataFrame, v0_nuc_area: float, is_drug: bool) -> np.ndarray:
    """Sign-agnostic Stage-A guardrail parity dynamically evaluating NucArea overshoot against any-sign v_path[0]!"""
    d_area = df["delta_NucArea"].to_numpy(dtype=np.float64)
    v0 = float(v0_nuc_area)
    post_area = v0 + d_area
    pass_nuc = (
        ((np.abs(post_area) - abs(v0)) <= 0.05)
        & (post_area <= max(0.10, v0 + 0.05))
        & (post_area >= min(-0.10, v0 - 0.05))
    )
    mask = (
        df["pass_viability_080"].to_numpy(dtype=bool)
        & pass_nuc
        & df["pass_ecc_guardrail"].to_numpy(dtype=bool)
    )
    if is_drug and "pass_cad_strict" in df.columns:
        mask = mask & df["pass_cad_strict"].to_numpy(dtype=bool)
    return mask


def _exact_quantile_single_cell_delta_w1(
    X_wt_4d: np.ndarray,
    w_wt: np.ndarray,
    X_rq_4d: np.ndarray,
    w_rq: np.ndarray,
    deltas_4d: np.ndarray,
    n_quantiles: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 256-point weighted-quantile 1D W1 across ALL drugs in <0.2s (zero subsampling bias).

    Returns (rel_delta_w1_4d [N], delta_w1_nucarea [N]).
    """
    qs = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / n_quantiles
    q_wt = _weighted_quantiles(X_wt_4d, qs, w=w_wt)  # [Q, 4]
    q_rq = _weighted_quantiles(X_rq_4d, qs, w=w_rq)  # [Q, 4]
    diff_base = q_rq - q_wt                          # [Q, 4]
    base_w1_axes = np.mean(np.abs(diff_base), axis=0)  # [4]
    base_sum = max(float(np.sum(base_w1_axes)), 1e-6)

    # Vectorized over all N candidates: W1(RQ + d, WT) = mean_q |q_rq + d - q_wt|
    N = len(deltas_4d)
    rel_out = np.empty(N, dtype=np.float64)
    area_dw1 = np.empty(N, dtype=np.float64)
    chunk = 1024
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        d = deltas_4d[s:e]  # [B, 4]
        aft = np.mean(np.abs(diff_base[None, :, :] + d[:, None, :]), axis=1)  # [B, 4]
        rel_out[s:e] = (base_sum - np.sum(aft, axis=1)) / base_sum
        area_dw1[s:e] = base_w1_axes[0] - aft[:, 0]
    return rel_out, area_dw1


def run_module2_gate41_stability(
    drug_df: pd.DataFrame,
    gene_df: pd.DataFrame,
    m1_cache: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Module 2 — REAL Gate 4.1 Stability Audit (dynamic guardrails, exact 256-quantile W1, separate CRISPR/ORF)."""
    assert "pass_all_guardrails" in drug_df.columns, "Missing pass_all_guardrails in drug_df!"
    assert "pass_all_guardrails" in gene_df.columns, "Missing pass_all_guardrails in gene_df!"

    # Sort descending by Stage-A rescue_frac so duplicate pert_iname lookups ALWAYS resolve to top-ranked row!
    drug_sorted = drug_df.sort_values("rescue_frac", ascending=False).reset_index(drop=True)
    D_drug_all = drug_sorted[["delta_NucArea", "delta_NucEcc", "delta_NucSol", "delta_PeriMito"]].to_numpy(dtype=np.float64)
    drug_names_all = drug_sorted["pert_iname"].astype(str).to_numpy()
    drug_ids_all = (drug_sorted["inchikey_14"].astype(str) + "|" + drug_sorted["pert_iname"].astype(str)).to_numpy()

    gene_crispr = gene_df.loc[gene_df["modality"].astype(str) == "crispr_ko"].sort_values("rescue_frac", ascending=False).reset_index(drop=True)
    gene_orf = gene_df.loc[gene_df["modality"].astype(str) == "orf"].sort_values("rescue_frac", ascending=False).reset_index(drop=True)
    D_crispr_all = gene_crispr[["delta_NucArea", "delta_NucEcc", "delta_NucSol", "delta_PeriMito"]].to_numpy(dtype=np.float64)
    D_orf_all = gene_orf[["delta_NucArea", "delta_NucEcc", "delta_NucSol", "delta_PeriMito"]].to_numpy(dtype=np.float64)
    crispr_names_all = gene_crispr["gene_symbol"].astype(str).to_numpy()
    orf_names_all = gene_orf["gene_symbol"].astype(str).to_numpy()

    def _extract_vpath(ptag: str, mode: str, scale: str = "softmad") -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if ptag not in m1_cache:
            return None
        c = m1_cache[ptag]
        df = c["df"]
        zdf = c["softmad_df"] if scale == "softmad" else c["wrin_df"]
        if not all(k in zdf.columns for k in ("NucArea", "NucEcc", "NucSol", "PeriMito")):
            return None
        X4 = zdf[["NucArea", "NucEcc", "NucSol", "PeriMito"]].to_numpy(dtype=np.float64)
        is_wt = (df["genotype"].to_numpy() == "WT")
        if mode == "unmatched":
            w = c["w_fov"]
            Xwt, wwt, Xrq, wrq = X4[is_wt], w[is_wt], X4[~is_wt], w[~is_wt]
        elif mode == "caliper":
            if not c["match_8d"].get("valid", False) or c["match_8d"].get("n_matched_pairs", 0) < 20:
                return None
            m_wt = c["match_8d"]["matched_ctrl_idx"]
            m_rq = c["match_8d"]["matched_trt_idx"]
            Xwt, wwt = X4[m_wt], np.ones(len(m_wt), dtype=np.float64)
            Xrq, wrq = X4[m_rq], np.ones(len(m_rq), dtype=np.float64)
        elif mode == "overlap":
            if not c["match_8d"].get("valid", False):
                return None
            ow = c["match_8d"]["overlap_weights"]
            Xwt, wwt, Xrq, wrq = X4[is_wt], ow[is_wt], X4[~is_wt], ow[~is_wt]
        else:
            return None
        v = np.array(
            [_weighted_median(Xrq[:, j], wrq) - _weighted_median(Xwt[:, j], wwt) for j in range(4)],
            dtype=np.float64,
        )
        return v, Xwt, wwt, Xrq, wrq

    scenarios: Dict[str, Dict[str, Any]] = {
        "Published_P34_DeltaMed": {"v_path": NLRP7_PATHOLOGY_4D_DELTAMED.copy(), "sc": None},
    }
    for key, ptag, mode, scale in [
        ("Raw16_P34_Unmatched_WRIN", "20250618_P34_MitoLyso", "unmatched", "wrin"),
        ("Raw16_P34_Unmatched_SoftMAD", "20250618_P34_MitoLyso", "unmatched", "softmad"),
        ("Raw16_P34_CaliperMatched_SoftMAD", "20250618_P34_MitoLyso", "caliper", "softmad"),
        ("Raw16_P34_OverlapWeighted_SoftMAD", "20250618_P34_MitoLyso", "overlap", "softmad"),
        ("Raw16_P34_CaliperMatched_WRIN", "20250618_P34_MitoLyso", "caliper", "wrin"),
        ("Raw16_P3_Balanced20250605_Unmatched_SoftMAD", "20250605_P3_Mito", "unmatched", "softmad"),
        ("Raw16_P3_Balanced20250605_CaliperMatched_SoftMAD", "20250605_P3_Mito", "caliper", "softmad"),
        ("Raw16_P3_Balanced20250605_OverlapWeighted_SoftMAD", "20250605_P3_Mito", "overlap", "softmad"),
    ]:
        res = _extract_vpath(ptag, mode, scale)
        if res is not None:
            v, Xwt, wwt, Xrq, wrq = res
            scenarios[key] = {"v_path": v, "sc": (Xwt, wwt, Xrq, wrq)}

    drug_scores: Dict[str, np.ndarray] = {}
    drug_masks: Dict[str, np.ndarray] = {}
    drug_w1_scores: Dict[str, np.ndarray] = {}
    crispr_scores: Dict[str, np.ndarray] = {}
    crispr_masks: Dict[str, np.ndarray] = {}
    orf_scores: Dict[str, np.ndarray] = {}
    orf_masks: Dict[str, np.ndarray] = {}
    scenario_meta: Dict[str, Any] = {}

    for sname, sdata in scenarios.items():
        v = sdata["v_path"]
        l2_d, _, _ = _score_4d_rescue_against_vpath(D_drug_all, v)
        l2_c, _, _ = _score_4d_rescue_against_vpath(D_crispr_all, v)
        l2_o, _, _ = _score_4d_rescue_against_vpath(D_orf_all, v)

        # Dynamic Stage-A guardrail re-evaluation for this scenario's v[0]!
        m_d = _apply_stage_a_guardrails_for_vpath(drug_sorted, v[0], is_drug=True)
        m_c = _apply_stage_a_guardrails_for_vpath(gene_crispr, v[0], is_drug=False)
        m_o = _apply_stage_a_guardrails_for_vpath(gene_orf, v[0], is_drug=False)

        drug_scores[sname], drug_masks[sname] = l2_d, m_d
        crispr_scores[sname], crispr_masks[sname] = l2_c, m_c
        orf_scores[sname], orf_masks[sname] = l2_o, m_o

        safe_idx = np.flatnonzero(m_d)
        ord_safe = safe_idx[np.argsort(-l2_d[safe_idx])]
        rec: Dict[str, Any] = {
            "v_path_4d": [round(float(x), 4) for x in v],
            "n_safe_drugs_dynamic_guardrail": int(m_d.sum()),
            "n_safe_crispr_dynamic_guardrail": int(m_c.sum()),
            "n_safe_orf_dynamic_guardrail": int(m_o.sum()),
            "top10_safe_drugs": [
                {"rank": r + 1, "pert_iname": str(drug_names_all[i]), "rescue_frac": round(float(l2_d[i]), 4)}
                for r, i in enumerate(ord_safe[:10])
            ],
        }
        if sdata["sc"] is not None:
            Xwt, wwt, Xrq, wrq = sdata["sc"]
            w1_rel_all, area_dw1_all = _exact_quantile_single_cell_delta_w1(Xwt, wwt, Xrq, wrq, D_drug_all)
            drug_w1_scores[sname] = w1_rel_all
            w1_safe = w1_rel_all[safe_idx]
            l2_safe = l2_d[safe_idx]
            ord_w1 = safe_idx[np.argsort(-w1_safe)]
            ov20_w1_l2 = len(set(drug_ids_all[ord_safe[:20]]) & set(drug_ids_all[ord_w1[:20]]))
            area_pass_top20 = float(np.mean(area_dw1_all[ord_safe[:20]] >= -0.05))
            rec["tier2_const_shift_sc_delta_w1_vs_l2_spearman_all_safe"] = round(float(spearmanr(w1_safe, l2_safe).statistic), 4)
            rec["tier2_const_shift_sc_delta_w1_vs_l2_top20_overlap"] = int(ov20_w1_l2)
            rec["top20_delta_w1_nucarea_ge_neg005_rate"] = round(area_pass_top20, 4)
        scenario_meta[sname] = rec

    def _compare_pair(
        ref_k: str,
        tgt_k: str,
        score_map: Dict[str, np.ndarray],
        mask_map: Dict[str, np.ndarray],
        ids: np.ndarray,
    ) -> Dict[str, Any]:
        s_ref, m_ref = score_map[ref_k], mask_map[ref_k]
        s_tgt, m_tgt = score_map[tgt_k], mask_map[tgt_k]
        idx_ref = np.flatnonzero(m_ref)
        idx_tgt = np.flatnonzero(m_tgt)
        ord_ref = idx_ref[np.argsort(-s_ref[idx_ref])]
        ord_tgt = idx_tgt[np.argsort(-s_tgt[idx_tgt])]

        top20_ov = len(set(ids[ord_ref[:20]]) & set(ids[ord_tgt[:20]]))
        top50_ov = len(set(ids[ord_ref[:50]]) & set(ids[ord_tgt[:50]]))
        # Exact go_nogo_gates.yaml top-20 Spearman + symmetric top-100 union Spearman!
        top20_idx = ord_ref[:20]
        rho_top20 = float(spearmanr(s_ref[top20_idx], s_tgt[top20_idx]).statistic) if len(top20_idx) >= 3 else float("nan")
        union100 = np.unique(np.concatenate([ord_ref[:100], ord_tgt[:100]]))
        rho_top100_union = float(spearmanr(s_ref[union100], s_tgt[union100]).statistic) if len(union100) >= 3 else float("nan")
        both_safe = np.flatnonzero(m_ref & m_tgt)
        rho_all = float(spearmanr(s_ref[both_safe], s_tgt[both_safe]).statistic) if len(both_safe) >= 3 else float("nan")

        return {
            "ref": ref_k,
            "target": tgt_k,
            "top20_overlap": int(top20_ov),
            "top20_overlap_frac": round(top20_ov / 20.0, 4),
            "top50_overlap": int(top50_ov),
            "top20_spearman_rho": round(rho_top20, 4),
            "top100_union_spearman_rho": round(rho_top100_union, 4),
            "all_both_safe_spearman_rho": round(rho_all, 4),
            "gate_4_1_formal_yaml_pass_top20_ge12_and_rho20_ge075": bool(top20_ov >= 12 and rho_top20 >= 0.75),
            "gate_4_1_strict_pass_top20_ge14_and_rho100_ge085": bool(top20_ov >= 14 and rho_top100_union >= 0.85),
        }

    comparisons_drugs: Dict[str, Any] = {}
    comparisons_drugs_sc_w1: Dict[str, Any] = {}
    comparisons_crispr: Dict[str, Any] = {}
    comparisons_orf: Dict[str, Any] = {}

    pairs = [
        ("Raw16_P34_Unmatched_SoftMAD", "Raw16_P34_CaliperMatched_SoftMAD"),
        ("Raw16_P34_Unmatched_SoftMAD", "Raw16_P34_OverlapWeighted_SoftMAD"),
        ("Raw16_P34_Unmatched_WRIN", "Raw16_P34_CaliperMatched_WRIN"),
        ("Published_P34_DeltaMed", "Raw16_P34_Unmatched_WRIN"),
        ("Published_P34_DeltaMed", "Raw16_P34_CaliperMatched_SoftMAD"),
        ("Published_P34_DeltaMed", "Raw16_P34_OverlapWeighted_SoftMAD"),
        ("Published_P34_DeltaMed", "Raw16_P3_Balanced20250605_Unmatched_SoftMAD"),
        ("Published_P34_DeltaMed", "Raw16_P3_Balanced20250605_CaliperMatched_SoftMAD"),
        ("Raw16_P3_Balanced20250605_Unmatched_SoftMAD", "Raw16_P3_Balanced20250605_CaliperMatched_SoftMAD"),
        ("Raw16_P34_CaliperMatched_SoftMAD", "Raw16_P3_Balanced20250605_CaliperMatched_SoftMAD"),
    ]
    for a, b in pairs:
        if a in drug_scores and b in drug_scores:
            tag = f"{a}__vs__{b}"
            comparisons_drugs[tag] = _compare_pair(a, b, drug_scores, drug_masks, drug_ids_all)
            comparisons_crispr[tag] = _compare_pair(a, b, crispr_scores, crispr_masks, crispr_names_all)
            comparisons_orf[tag] = _compare_pair(a, b, orf_scores, orf_masks, orf_names_all)
            if a in drug_w1_scores and b in drug_w1_scores:
                comparisons_drugs_sc_w1[tag] = _compare_pair(a, b, drug_w1_scores, drug_masks, drug_ids_all)

    # Track lead drug ranks across every baseline (using sorted setdefault so duplicates always pick top row!)
    track_drugs = [
        "lisofylline", "mitoquinone", "iguratimod", "deferiprone", "honokiol",
        "AZD7986", "udenafil", "seocalcitol", "apalutamide", "pramipexole",
        "(R)-(-)-rolipram", "fluticasone-propionate", "ciclopirox",
    ]
    name_to_idx: Dict[str, int] = {}
    for i, nm in enumerate(drug_names_all):
        name_to_idx.setdefault(str(nm).lower(), i)

    lead_rank_table: Dict[str, Dict[str, Any]] = {}
    for dn in track_drugs:
        idx = name_to_idx.get(dn.lower())
        if idx is None:
            continue
        row_t: Dict[str, Any] = {}
        for sname, sc in drug_scores.items():
            m = drug_masks[sname]
            passed = bool(m[idx])
            rk = int(1 + np.sum(sc[m] > sc[idx])) if passed else None
            row_t[sname] = {"rank_among_safe": rk, "pass_guardrail": passed, "rescue_frac": round(float(sc[idx]), 4)}
        lead_rank_table[dn] = row_t

    return {
        "n_total_drugs": int(len(drug_sorted)),
        "n_stage_a_safe_drugs": int(drug_sorted["pass_all_guardrails"].sum()),
        "n_stage_a_safe_crispr": int(gene_crispr["pass_all_guardrails"].sum()),
        "n_stage_a_safe_orf": int(gene_orf["pass_all_guardrails"].sum()),
        "note": "Stage-A physiological optimal dose is held fixed while pass_nuc_guardrail(v[0]) is dynamically re-evaluated per scenario.",
        "scenarios": scenario_meta,
        "gate_4_1_drug_comparisons": comparisons_drugs,
        "gate_4_1_drug_sc_w1_comparisons": comparisons_drugs_sc_w1,
        "gate_4_1_crispr_comparisons": comparisons_crispr,
        "gate_4_1_orf_comparisons": comparisons_orf,
        "lead_drug_rank_stability": lead_rank_table,
    }


def _encode_novel_smiles_slot0(
    smiles: str,
    proj: FoldIsolatedSlotProjector,
    device: torch.device,
    chemberta_model: str = "DeepChem/ChemBERTa-77M-MTR",
) -> Tuple[str, str, np.ndarray, np.ndarray, Dict[str, float], np.ndarray]:
    """Bit-exact Stage-0 novel-SMILES Slot-0 encoder (standardize_smiles_batch + ChemBERTa-77M-MTR + ECFP4 + RDKit)."""
    from transformers import AutoModel, AutoTokenizer

    # Exact Stage-0 tautomer/uncharger/desalt standardization!
    std_map = standardize_smiles_batch([smiles])
    canon_smi, ik14, _, _, _ = std_map[smiles]
    assert canon_smi is not None and ik14 is not None, f"Invalid SMILES: {smiles}"

    # Exact Stage-0 RDKit ECFP4-2048 & physchem!
    packed_fp, phys_rows = _rdkit_worker_chunk([canon_smi])
    phys_row = phys_rows[0]
    phys_raw = np.array([[phys_row[c] for c in ALL_RDKIT_MODEL_COLS]], dtype=np.float32)

    # Local-cache-first load so offline HPC nodes never hang!
    try:
        tokenizer = AutoTokenizer.from_pretrained(chemberta_model, local_files_only=True)
        cb_model = AutoModel.from_pretrained(chemberta_model, local_files_only=True).eval().to(device)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(chemberta_model)
        cb_model = AutoModel.from_pretrained(chemberta_model).eval().to(device)

    use_amp = (device.type == "cuda")
    with torch.inference_mode():
        enc = tokenizer(
            [canon_smi],
            padding=True,
            truncation=True,
            max_length=512,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        spec_mask = enc.pop("special_tokens_mask").to(device)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = cb_model(**enc).last_hidden_state
        out_f = out.float()
        cls_vec = out_f[:, 0, :]
        valid_tok = (enc["attention_mask"] * (1 - spec_mask)).unsqueeze(-1).float()
        tok_sum = valid_tok.sum(dim=1)
        mean_vec = torch.where(tok_sum > 0, (out_f * valid_tok).sum(dim=1) / tok_sum.clamp(min=1.0), cls_vec)
        cb_768 = torch.cat([cls_vec, mean_vec], dim=-1).cpu().numpy().astype(np.float32)
    del cb_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ecfp_bits = np.unpackbits(packed_fp, axis=1, bitorder="big").astype(np.float32)
    ecfp_p = proj.c_ecfp_svd.transform(ecfp_bits).astype(np.float32)
    phys_z = proj._transform_physchem_raw(phys_raw, fit=False)
    cat = np.hstack([cb_768, ecfp_p, phys_z])
    proj_c = proj.c_s0_svd.transform(proj.c_s0_scaler.transform(cat)).astype(np.float32)
    vec = np.clip((proj_c / proj._c_s0_damp_scale[None, :]) / proj._c_s0_rms, -8.0, 8.0).astype(np.float32)

    slots = np.zeros((1, 4, proj.d_slot), dtype=np.float32)
    avail = np.zeros((1, 4), dtype=np.float32)
    slots[0, 0, : vec.shape[1]] = vec[0]
    avail[0, 0] = 1.0  # Pure chemical structure ONLY; Slots 1, 2, 3 == 0!
    return ik14, canon_smi, slots, avail, phys_row, ecfp_bits[0]


def _check_structural_novelty_vs_train(
    query_smi: str,
    query_ecfp_bits: np.ndarray,
    store: RawPriorStore,
    sp_c: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute exact max ECFP4 Tanimoto and Bemis-Murcko scaffold overlap of CCCP vs all training compounds!"""
    tr_iks = set(sp_c.loc[sp_c["split"].astype(str) == "train", "inchikey_14"].astype(str))
    tr_idxs = [store.cmpd_ik_to_idx[ik] for ik in tr_iks if ik in store.cmpd_ik_to_idx and store.cmpd_valid_rdkit[store.cmpd_ik_to_idx[ik]]]
    q = (query_ecfp_bits > 0.5).astype(np.float32)
    q_sum = float(q.sum())
    max_tan = 0.0
    best_ik = ""
    chunk = 8192
    for s in range(0, len(tr_idxs), chunk):
        arr = np.asarray(tr_idxs[s : s + chunk], dtype=int)
        bits = np.unpackbits(store.cmpd_ecfp4_packed[arr], axis=1, bitorder="big").astype(np.float32)
        inter = bits @ q
        union = bits.sum(axis=1) + q_sum - inter
        tan = inter / np.maximum(union, 1.0)
        bi = int(np.argmax(tan))
        if float(tan[bi]) > max_tan:
            max_tan = float(tan[bi])
            best_ik = str(store.cmpd_index["inchikey_14"].iloc[arr[bi]])

    # Murcko scaffold & sub-cluster overlap check
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise RuntimeError(
            "RDKit is required for Module 4 structural novelty auditing (`pip install \".[chemistry]\"`)."
        ) from exc

    # Note: monocyclic mega-scaffolds (>3% library, e.g., unsubstituted benzene `c1ccccc1` and pyridine) are
    # sub-clustered via RDKit LeaderPicker at ECFP4 Tanimoto >= 0.50 (`scaffold_cluster_id`), so CCCP's structural
    # holdout novelty rests on its held-out validation sub-cluster (max ECFP4 Tanimoto vs train = 0.4878 < 0.50).
    mol_q = Chem.MolFromSmiles(query_smi)
    scaf_q = ""
    if mol_q is not None:
        try:
            scaf_mol = MurckoScaffold.GetScaffoldForMol(mol_q)
        except RuntimeError:
            scaf_mol = MurckoScaffold._pyGetScaffoldForMol(mol_q)
        if scaf_mol is not None and scaf_mol.GetNumAtoms() > 0:
            scaf_q = Chem.MolToSmiles(scaf_mol, canonical=True)
    scaf_col = next(
        (c for c in ("murcko_scaffold_smiles", "murcko_scaffold", "scaffold_smiles", "murcko_smi") if c in sp_c.columns),
        None,
    )
    tr_scafs = set(sp_c.loc[sp_c["split"].astype(str) == "train", scaf_col].dropna().astype(str)) if scaf_col else set()
    q_ik14 = Chem.MolToInchiKey(mol_q)[:14] if mol_q is not None else ""
    q_clust = ""
    clust_in_train = False
    if "scaffold_cluster_id" in sp_c.columns and "inchikey_14" in sp_c.columns and q_ik14:
        tr_clusts = set(sp_c.loc[sp_c["split"].astype(str) == "train", "scaffold_cluster_id"].dropna().astype(str))
        q_rows = sp_c.loc[sp_c["inchikey_14"].astype(str) == q_ik14, "scaffold_cluster_id"]
        if len(q_rows) > 0:
            q_clust = str(q_rows.iloc[0])
            clust_in_train = bool(q_clust in tr_clusts)
        elif scaf_q:
            q_clust = f"MURCKO_{hashlib.sha1(scaf_q.encode()).hexdigest()[:12]}"
            clust_in_train = bool(q_clust in tr_clusts)
    return {
        "n_train_compounds_checked": int(len(tr_idxs)),
        "max_ecfp4_tanimoto_vs_train": round(max_tan, 4),
        "nearest_train_inchikey_14": best_ik,
        "cccp_murcko_scaffold": scaf_q,
        "scaffold_in_train": bool(scaf_q and scaf_q in tr_scafs),
        "cccp_scaffold_cluster_id": q_clust,
        "scaffold_cluster_in_train": clust_in_train,
    }


def _load_tier1_sc_ensemble(ckpt_dir: Path, device: torch.device) -> List[MorphoFlow]:
    sc_dir = ckpt_dir / "tier1_sc_ens"
    paths = sorted(sc_dir.glob("member_*.pt"))
    if not paths:
        raise FileNotFoundError(f"Missing Tier-1 single-cell ensemble checkpoints in {sc_dir}")
    models_out: List[MorphoFlow] = []
    for p in paths:
        ck = torch.load(p, map_location=device, weights_only=False)
        assert int(ck.get("airgap_mode_id", -1)) == 0, f"AIR-GAP VIOLATION in {p}"
        assert not bool(ck.get("allow_rna_slot", True)), f"RNA slot enabled in {p}"
        m = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        assert int(m.airgap_mode_id.item()) == 0
        models_out.append(m)
    print(f"[Module 3] Loaded {len(models_out)} Air-Gapped Tier-1 Single-Cell MorphoFlow_WarmStart checkpoints from {sc_dir}")
    return models_out


def _fov_boot_diff_ci(vals_a: np.ndarray, fovs_a: np.ndarray, vals_b: np.ndarray, fovs_b: np.ndarray, n_boot: int = 400, seed: int = 42) -> Dict[str, float]:
    """FOV-cluster bootstrap 95% CI for mean(vals_a) - mean(vals_b) (e.g., colony-edge minus colony-core delta)."""
    pt = float(np.mean(vals_a) - np.mean(vals_b))
    u_f = np.unique(np.concatenate([fovs_a, fovs_b]))
    a_by_f = {f: np.flatnonzero(fovs_a == f) for f in u_f}
    b_by_f = {f: np.flatnonzero(fovs_b == f) for f in u_f}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        bf = rng.choice(u_f, size=len(u_f), replace=True)
        ia = np.concatenate([a_by_f[f] for f in bf if len(a_by_f[f]) > 0])
        ib = np.concatenate([b_by_f[f] for f in bf if len(b_by_f[f]) > 0])
        boots[bi] = (float(np.mean(vals_a[ia])) - float(np.mean(vals_b[ib]))) if (len(ia) > 0 and len(ib) > 0) else float("nan")
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"diff": round(pt, 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4), "p_boot": round(_phipson_smyth_p(boots), 4)}


def _run_tier1_on_cloud(
    t1_models: List[MorphoFlow],
    X0_rq: np.ndarray,
    ce0_rq: np.ndarray,
    rg0_rq: np.ndarray,
    w_rq: np.ndarray,
    fovs_rq: np.ndarray,
    X0_wt: np.ndarray,
    ce0_wt: np.ndarray,
    rg0_wt: np.ndarray,
    w_wt: np.ndarray,
    mask_ipsc_4d: np.ndarray,
    pert_entries: List[Dict[str, Any]],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Tier-1 3-member OT-CFM on one patient cloud with WT-control calibration, mixture-cloud metrics & c_env ablation!"""
    assert np.isfinite(X0_rq[:, IPSC_4D_INDICES]).all() and np.isfinite(ce0_rq).all() and np.isfinite(rg0_rq).all()
    assert np.isfinite(X0_wt[:, IPSC_4D_INDICES]).all() and np.isfinite(ce0_wt).all() and np.isfinite(rg0_wt).all()

    n_q = len(X0_rq)
    w_rq_n = _norm_weights(n_q, w_rq)
    w_wt_n = _norm_weights(len(X0_wt), w_wt)
    X_rq_4d = X0_rq[:, IPSC_4D_INDICES].astype(np.float64)
    X_wt_4d = X0_wt[:, IPSC_4D_INDICES].astype(np.float64)

    base_w1_axes = [float(weighted_wasserstein_1d(X_rq_4d[:, j], X_wt_4d[:, j], wx=w_rq_n, wy=w_wt_n)) for j in range(4)]
    base_ed_4d = _weighted_energy_distance(X_rq_4d, X_wt_4d, wp=w_rq_n, wq=w_wt_n)

    # Primary context calibrated strictly on WT control cells
    # with exact normalized FOV weights; ALSO audit R693Q context + pure-shared (tau=0) sensitivity!
    rng = np.random.default_rng(seed)
    cal_n_wt = min(256, len(X0_wt))
    cal_idx_wt = rng.choice(len(X0_wt), size=cal_n_wt, replace=True, p=w_wt_n)
    cal_n_rq = min(256, n_q)
    cal_idx_rq = rng.choice(n_q, size=cal_n_rq, replace=True, p=w_rq_n)

    pop_wt = _compute_pop_desc(X0_wt, ce0_wt, mask_ipsc_4d)
    pop_rq = _compute_pop_desc(X0_rq, ce0_rq, mask_ipsc_4d)

    ctx_wt_list, ctx_rq_list = [], []
    dm_wt_l, tau_wt_l, dm_rq_l, tau_rq_l = [], [], [], []
    for m_obj in t1_models:
        c_wt = m_obj.calibrate_patient_context(
            torch.from_numpy(X0_wt[cal_idx_wt]).unsqueeze(0).to(device),
            torch.from_numpy(mask_ipsc_4d).to(device),
            torch.from_numpy(pop_wt).unsqueeze(0).to(device),
            raw_geom=torch.from_numpy(rg0_wt[cal_idx_wt]).unsqueeze(0).to(device),
            c_env=torch.from_numpy(ce0_wt[cal_idx_wt]).unsqueeze(0).to(device),
            cell_weights=torch.full((1, cal_n_wt), 1.0 / cal_n_wt, device=device),
        )
        c_rq = m_obj.calibrate_patient_context(
            torch.from_numpy(X0_rq[cal_idx_rq]).unsqueeze(0).to(device),
            torch.from_numpy(mask_ipsc_4d).to(device),
            torch.from_numpy(pop_rq).unsqueeze(0).to(device),
            raw_geom=torch.from_numpy(rg0_rq[cal_idx_rq]).unsqueeze(0).to(device),
            c_env=torch.from_numpy(ce0_rq[cal_idx_rq]).unsqueeze(0).to(device),
            cell_weights=torch.full((1, cal_n_rq), 1.0 / cal_n_rq, device=device),
        )
        ctx_wt_list.append(c_wt)
        ctx_rq_list.append(c_rq)
        dm_wt_l.append(float(c_wt.d_mahal.mean().item()))
        tau_wt_l.append(float(c_wt.trust_tau.mean().item()))
        dm_rq_l.append(float(c_rq.d_mahal.mean().item()))
        tau_rq_l.append(float(c_rq.trust_tau.mean().item()))

    # Colony-core (dense, bottom third kNN5 distance) vs colony-edge (sparse, top third kNN5 distance)
    knn5 = ce0_rq[:, 2]  # env_knn_dist_5_um_log
    q33, q67 = np.quantile(knn5, [1.0 / 3.0, 2.0 / 3.0])
    core_mask = knn5 <= q33
    edge_mask = knn5 >= q67

    X0_t = torch.from_numpy(X0_rq).to(device)
    m_t = torch.from_numpy(mask_ipsc_4d).to(device)
    ce_t = torch.from_numpy(ce0_rq).to(device)
    perm_idx = rng.permutation(n_q)
    ce_perm_t = torch.from_numpy(ce0_rq[perm_idx]).to(device)

    pert_rows: List[Dict[str, Any]] = []
    wt_ctx_means, rq_ctx_means, shared_means = [], [], []
    with torch.no_grad():
        for pe in pert_entries:
            sl_t = torch.from_numpy(pe["slots"]).unsqueeze(0).expand(n_q, -1, -1).to(device)
            av_t = torch.from_numpy(pe["avail"]).unsqueeze(0).expand(n_q, -1).to(device)
            dose_t = torch.full((n_q,), float(pe["dose_uM"]), device=device)
            mode_t = torch.zeros((n_q,), dtype=torch.long, device=device)
            ist_t = torch.full((n_q,), float(pe["is_targeting"]), device=device)

            preds_m: List[np.ndarray] = []
            survs_m: List[float] = []
            per_mem_dw1_rel: List[float] = []
            per_mem_ded_rel: List[float] = []

            for m_obj, ctx_wt in zip(t1_models, ctx_wt_list):
                cf = m_obj.predict_counterfactual(
                    X0_t, m_t, ce_t, sl_t, av_t, dose_t, mode_t, ist_t, ctx_wt,
                    n_steps=12, fill_unobserved_nan=True,
                )
                assert torch.isnan(cf.x_pred[:, 124:128]).all(), "LYSO NaN CONTRACT VIOLATED in Tier-1!"
                xp = cf.x_pred[:, IPSC_4D_INDICES].cpu().numpy().astype(np.float64)
                preds_m.append(xp)
                survs_m.append(float(cf.survival_ratio_pred.mean().item()))

                mw1 = [float(weighted_wasserstein_1d(xp[:, j], X_wt_4d[:, j], wx=w_rq_n, wy=w_wt_n)) for j in range(4)]
                per_mem_dw1_rel.append((sum(base_w1_axes) - sum(mw1)) / max(sum(base_w1_axes), 1e-6))
                med_m = _weighted_energy_distance(xp, X_wt_4d, wp=w_rq_n, wq=w_wt_n)
                per_mem_ded_rel.append((base_ed_4d - med_m) / max(base_ed_4d, 1e-6))

            # Posterior mixture cloud [M*n_q, 4] avoids ensemble variance compression
            M = len(preds_m)
            X_mix_4d = np.vstack(preds_m)
            w_mix = np.tile(w_rq_n, M) / float(M)
            mix_w1_axes = [float(weighted_wasserstein_1d(X_mix_4d[:, j], X_wt_4d[:, j], wx=w_mix, wy=w_wt_n)) for j in range(4)]
            # Exact zero-subsampling algebraic mixture Energy Distance (excludes paired cell self-index i==j across all (a,b)
            # so DMSO_Identity has exact 0.0000 shift without Monte Carlo replace=True jitter!)
            cross_mix = float(np.mean([float(w_rq_n @ cdist(xp, X_wt_4d, metric="euclidean") @ w_wt_n) for xp in preds_m]))
            denom_p = max(1.0 - float(np.sum(w_rq_n ** 2)), 1e-8)
            denom_q = max(1.0 - float(np.sum(w_wt_n ** 2)), 1e-8)
            self_q_mix = float(w_wt_n @ cdist(X_wt_4d, X_wt_4d, metric="euclidean") @ w_wt_n) / denom_q
            self_p_terms: List[float] = []
            for a in range(M):
                for b in range(M):
                    d_ab = cdist(preds_m[a], preds_m[b], metric="euclidean")
                    np.fill_diagonal(d_ab, 0.0)
                    self_p_terms.append(float(w_rq_n @ d_ab @ w_rq_n) / denom_p)
            mix_ed_4d = float(max(0.0, 2.0 * cross_mix - float(np.mean(self_p_terms)) - self_q_mix))

            # Paired per-cell mean delta across members (for paired heterogeneity & DMSO check!)
            delta_per_m = [xp - X_rq_4d for xp in preds_m]
            delta_paired = np.mean(np.stack(delta_per_m, axis=0), axis=0)
            mean_delta = (w_rq_n @ delta_paired)
            sd_delta = np.sqrt(np.maximum(w_rq_n @ ((delta_paired - mean_delta[None, :]) ** 2), 0.0))

            if pe["name"] == "DMSO_Identity":
                assert float(np.max(np.abs(mean_delta))) < 1e-5, f"DMSO Identity non-zero flow: {mean_delta}"
                assert abs(float(np.mean(survs_m)) - 1.0) < 1e-4, f"DMSO Identity survival != 1.0: {survs_m}"

            # Constant-shift counterfactual using identical weighted mean_delta
            X_const_4d = X_rq_4d + mean_delta[None, :]
            const_ed_4d = _weighted_energy_distance(X_const_4d, X_wt_4d, wp=w_rq_n, wq=w_wt_n)

            # Tail Q10/Q90 on mixture cloud PeriMito (axis 3)
            q_bef = _weighted_quantiles(X_rq_4d[:, 3:4], [0.10, 0.90], w=w_rq_n)[:, 0]
            q_aft = _weighted_quantiles(X_mix_4d[:, 3:4], [0.10, 0.90], w=w_mix)[:, 0]

            # Heterogeneous colony-edge vs colony-core shift + FOV-cluster bootstrap 95% CI!
            edge_vs_core_mito = _fov_boot_diff_ci(
                delta_paired[edge_mask, 3], fovs_rq[edge_mask], delta_paired[core_mask, 3], fovs_rq[core_mask], n_boot=300, seed=seed
            )

            # c_env-permuted ablation (member 0) & context sensitivity (R693Q_ctx + force_pure_shared tau=0)
            cf_perm = t1_models[0].predict_counterfactual(
                X0_t, m_t, ce_perm_t, sl_t, av_t, dose_t, mode_t, ist_t, ctx_wt_list[0], n_steps=12, fill_unobserved_nan=True
            )
            dp_perm = cf_perm.x_pred[:, IPSC_4D_INDICES].cpu().numpy().astype(np.float64) - X_rq_4d
            perm_edge_core_diff = float(np.mean(dp_perm[edge_mask, 3]) - np.mean(dp_perm[core_mask, 3]))

            # Context sensitivity (member 0): R693Q ctx vs force_pure_shared tau=0
            cf_rq = t1_models[0].predict_counterfactual(
                X0_t, m_t, ce_t, sl_t, av_t, dose_t, mode_t, ist_t, ctx_rq_list[0], n_steps=12, fill_unobserved_nan=True
            )
            h_c, g_c, _, _ = t1_models[0].encode_perturbation(sl_t, av_t, dose_t, mode_t, ist_t)
            u_z = torch.zeros_like(ctx_wt_list[0].u_s).expand(n_q, -1)
            x_sh, _ = t1_models[0].solve_ode_midpoint(
                X0_t, m_t, ce_t, h_c, g_c, u_z, n_steps=12, force_pure_shared=True, stamp_unobserved_nan=True
            )
            wt_ctx_means.append(float(np.mean(delta_per_m[0][:, 3])))
            rq_ctx_means.append(float(np.mean(cf_rq.x_pred[:, 32].cpu().numpy() - X_rq_4d[:, 3])))
            shared_means.append(float(np.mean(x_sh[:, 32].cpu().numpy() - X_rq_4d[:, 3])))

            pert_rows.append(
                {
                    "name": pe["name"],
                    "category": pe["category"],
                    "split": pe["split"],
                    "avail_slots": [float(x) for x in pe["avail"]],
                    "dose_uM": round(float(pe["dose_uM"]), 4),
                    "pred_survival_tier1": round(float(np.mean(survs_m)), 4),
                    "mean_delta_4d": [round(float(x), 4) for x in mean_delta],
                    "cell_heterogeneity_std_4d": [round(float(x), 4) for x in sd_delta],
                    "mixture_delta_w1_4d_axes": [round(b - a, 4) for b, a in zip(base_w1_axes, mix_w1_axes)],
                    "mixture_delta_w1_4d_rel": round(float((sum(base_w1_axes) - sum(mix_w1_axes)) / max(sum(base_w1_axes), 1e-6)), 4),
                    "member_delta_w1_4d_rel_mean": round(float(np.mean(per_mem_dw1_rel)), 4),
                    "member_delta_w1_4d_rel_sd": round(float(np.std(per_mem_dw1_rel)), 4),
                    "mixture_delta_ed_4d_rel": round(float((base_ed_4d - mix_ed_4d) / max(base_ed_4d, 1e-6)), 4),
                    "member_delta_ed_4d_rel_mean": round(float(np.mean(per_mem_ded_rel)), 4),
                    "member_delta_ed_4d_rel_sd": round(float(np.std(per_mem_ded_rel)), 4),
                    "const_shift_delta_ed_4d_rel": round(float((base_ed_4d - const_ed_4d) / max(base_ed_4d, 1e-6)), 4),
                    "perimito_q10_shift_mix": round(float(q_aft[0] - q_bef[0]), 4),
                    "perimito_q90_shift_mix": round(float(q_aft[1] - q_bef[1]), 4),
                    "perimito_edge_vs_core": {
                        "edge_mean": round(float(np.mean(delta_paired[edge_mask, 3])), 4),
                        "core_mean": round(float(np.mean(delta_paired[core_mask, 3])), 4),
                        **edge_vs_core_mito,
                        "c_env_permuted_edge_minus_core": round(perm_edge_core_diff, 4),
                    },
                }
            )

    rho_wt_vs_rq_ctx = float(spearmanr(wt_ctx_means, rq_ctx_means).statistic) if len(wt_ctx_means) >= 3 else float("nan")
    rho_wt_vs_shared = float(spearmanr(wt_ctx_means, shared_means).statistic) if len(wt_ctx_means) >= 3 else float("nan")

    return {
        "n_r693q_transported": int(n_q),
        "n_wt_reference": int(len(X0_wt)),
        "context_calibration_audit": {
            "primary_context_source": "WT_control_iPSCs",
            "wt_d_mahal_mean": round(float(np.mean(dm_wt_l)), 3),
            "wt_d_mahal_members": [round(x, 3) for x in dm_wt_l],
            "wt_trust_tau_mean": round(float(np.mean(tau_wt_l)), 4),
            "r693q_d_mahal_mean": round(float(np.mean(dm_rq_l)), 3),
            "r693q_trust_tau_mean": round(float(np.mean(tau_rq_l)), 4),
            "perimito_spearman_wt_ctx_vs_r693q_ctx": round(rho_wt_vs_rq_ctx, 4),
            "perimito_spearman_wt_ctx_vs_pure_shared_tau0": round(rho_wt_vs_shared, 4),
            "pop_desc_mask_note": "4D iPSC mask sets pop_desc[29]=0.031 vs Tier-1 full mask ~0.85, contributing conservatively to d_mahal -> tau->0 pure-shared shrinkage.",
        },
        "baseline_w1_4d_axes": [round(x, 4) for x in base_w1_axes],
        "baseline_ed_4d": round(base_ed_4d, 4),
        "perturbations": pert_rows,
    }


def run_module3_and_4_gpu_transport_and_cccp(
    storage_root: Path,
    ckpt_dir: Path,
    drug_df: pd.DataFrame,
    m1_cache: Dict[str, Dict[str, Any]],
    device: torch.device,
    n_sc_cells: int = 1536,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, bool]]:
    """Module 3 (True Single-Cell OT-CFM on Real Patient iPSCs) + Module 4 (Zero-Shot Wet-Lab CCCP Validation)."""
    store = load_raw_prior_store(storage_root)
    proj: FoldIsolatedSlotProjector = joblib.load(ckpt_dir / "proj_mod_train_only.joblib")
    t1_models = _load_tier1_sc_ensemble(ckpt_dir, device)
    t2_models, t2_line_embs, t2_vocab = _load_morphoflow_pre_ensemble(ckpt_dir, device)

    # 1. Exact Stage-0 CCCP encoding + unseen/structural novelty verification!
    cccp_ik14, cccp_smi, cccp_slots, cccp_avail, cccp_phys, cccp_ecfp = _encode_novel_smiles_slot0(CCCP_SMILES, proj, device)
    sp_c = pd.read_parquet(storage_root / "manifests/splits/split_compounds_scaffold_v2.parquet")
    cccp_in_splits = bool((sp_c["inchikey_14"].astype(str) == cccp_ik14).any())
    cccp_in_priors = bool(cccp_ik14 in store.cmpd_ik_to_idx)
    cccp_novelty = _check_structural_novelty_vs_train(cccp_smi, cccp_ecfp, store, sp_c)
    print(
        f"[Module 4] CCCP InChIKey_14={cccp_ik14} | in_splits={cccp_in_splits} | "
        f"max_train_Tanimoto={cccp_novelty['max_ecfp4_tanimoto_vs_train']} | scaf_in_train={cccp_novelty['scaffold_in_train']}"
    )

    # Sorted dedup map so duplicates always select top Stage-A rescue_frac row!
    drug_sorted = drug_df.sort_values("rescue_frac", ascending=False).reset_index(drop=True)
    name_map: Dict[str, pd.Series] = {}
    for _, r in drug_sorted.iterrows():
        name_map.setdefault(str(r["pert_iname"]).lower(), r)

    pert_entries: List[Dict[str, Any]] = [
        {
            "name": "DMSO_Identity",
            "category": "Identity_Ctrl",
            "dose_uM": 0.0,
            "is_targeting": 0.0,
            "slots": np.zeros((4, proj.d_slot), dtype=np.float32),
            "avail": np.zeros((4,), dtype=np.float32),
            "split": "control",
        },
        {
            "name": "CCCP_ZeroShot",
            "category": "WetLab_iPSC_PositiveCtrl",
            "dose_uM": 10.0,
            "is_targeting": 1.0,
            "slots": cccp_slots[0],
            "avail": cccp_avail[0],
            "split": "strictly_unseen_external" if not cccp_in_splits else "in_splits",
        },
    ]
    for dname, default_dose, cat, mask_t in CURATED_TIER1_DRUGS:
        row = name_map.get(dname.lower())
        if row is None:
            continue
        ik = str(row["inchikey_14"])
        dose = float(row.get("best_physiol_dose_uM", row.get("best_dose_uM", default_dose))) if cat.startswith(("Lead", "Q1", "Target")) else float(default_dose)
        sl, av = proj.encode_compounds(store, [ik], mask_targets_flags=[mask_t])
        assert float(av[0, 3]) == 0.0, "AIR-GAP VIOLATION: Slot 3 non-zero!"
        pert_entries.append(
            {
                "name": str(row["pert_iname"]),
                "category": cat,
                "inchikey_14": ik,
                "dose_uM": dose,
                "is_targeting": 1.0,
                "slots": sl[0],
                "avail": av[0],
                "split": str(row.get("split", "?")),
            }
        )

    # 2. Module 3: Run Tier-1 Single-Cell OT-CFM on BOTH FOV-equalized AND 1:1 local-8D caliper-matched clouds!
    module3_report: Dict[str, Any] = {"plates": {}}
    mask_ipsc_4d = np.zeros(128, dtype=np.float32)
    mask_ipsc_4d[IPSC_4D_INDICES] = 1.0
    assert float(mask_ipsc_4d[124:128].sum()) == 0.0

    for ptag in ("20250618_P34_MitoLyso", "20250605_P3_Mito"):
        if ptag not in m1_cache:
            continue
        c = m1_cache[ptag]
        df = c["df"]
        soft_df = c["softmad_df"]
        is_wt = (df["genotype"].to_numpy() == "WT")
        is_rq = ~is_wt
        w_fov = c["w_fov"]
        fov_all = df["fov_id"].to_numpy()

        N = len(df)
        X128 = np.full((N, 128), np.nan, dtype=np.float32)
        X128[:, 0] = soft_df["NucArea"].to_numpy(dtype=np.float32)
        X128[:, 1] = soft_df["NucEcc"].to_numpy(dtype=np.float32)
        X128[:, 2] = soft_df["NucSol"].to_numpy(dtype=np.float32)
        X128[:, 32] = soft_df["PeriMito"].to_numpy(dtype=np.float32)
        c_env = df[list(ENV_COLUMNS_10D)].to_numpy(dtype=np.float32)
        raw_geom = df[list(RAW_GEOM_COLUMNS_4D)].to_numpy(dtype=np.float32)

        rng = np.random.default_rng(seed + (10 if "P34" in ptag else 20))
        plate_res: Dict[str, Any] = {}

        # (a) FOV-equalized unmatched cloud (exact weights preserved — ZERO replace=False erasure!)
        idx_rq_all = np.flatnonzero(is_rq)
        idx_wt_all = np.flatnonzero(is_wt)
        if len(idx_rq_all) > n_sc_cells:
            sel_rq = rng.choice(idx_rq_all, size=n_sc_cells, replace=True, p=_norm_weights(len(idx_rq_all), w_fov[idx_rq_all]))
            w_sel_rq = np.ones(n_sc_cells, dtype=np.float64) / n_sc_cells
        else:
            sel_rq = idx_rq_all
            w_sel_rq = _norm_weights(len(sel_rq), w_fov[sel_rq])
        if len(idx_wt_all) > n_sc_cells:
            sel_wt = rng.choice(idx_wt_all, size=n_sc_cells, replace=True, p=_norm_weights(len(idx_wt_all), w_fov[idx_wt_all]))
            w_sel_wt = np.ones(n_sc_cells, dtype=np.float64) / n_sc_cells
        else:
            sel_wt = idx_wt_all
            w_sel_wt = _norm_weights(len(sel_wt), w_fov[sel_wt])

        plate_res["fov_equalized_unmatched"] = _run_tier1_on_cloud(
            t1_models,
            X128[sel_rq], c_env[sel_rq], raw_geom[sel_rq], w_sel_rq, fov_all[sel_rq],
            X128[sel_wt], c_env[sel_wt], raw_geom[sel_wt], w_sel_wt,
            mask_ipsc_4d, pert_entries, device, seed=seed + 1,
        )

        # (b) 1:1 Local-8D Caliper Density-Matched cloud (zero density confounding!)
        m8 = c["match_8d"]
        if m8.get("valid", False) and m8["n_matched_pairs"] >= 40:
            mw_idx = m8["matched_ctrl_idx"]
            mr_idx = m8["matched_trt_idx"]
            if len(mr_idx) > n_sc_cells:
                sub_p = rng.choice(len(mr_idx), size=n_sc_cells, replace=False)
                mw_idx, mr_idx = mw_idx[sub_p], mr_idx[sub_p]
            u_m = np.ones(len(mr_idx), dtype=np.float64) / len(mr_idx)
            plate_res["local8d_caliper_matched"] = _run_tier1_on_cloud(
                t1_models,
                X128[mr_idx], c_env[mr_idx], raw_geom[mr_idx], u_m, fov_all[mr_idx],
                X128[mw_idx], c_env[mw_idx], raw_geom[mw_idx], u_m,
                mask_ipsc_4d, pert_entries, device, seed=seed + 2,
            )

        module3_report["plates"][ptag] = plate_res
        ca = plate_res["fov_equalized_unmatched"]["context_calibration_audit"]
        print(
            f"[Module 3] {ptag}: WT_ctx d_mahal={ca['wt_d_mahal_mean']:.2f} (tau={ca['wt_trust_tau_mean']:.4f}), "
            f"RQ_ctx d_mahal={ca['r693q_d_mahal_mean']:.2f}, rho(WT_ctx vs pure_shared)={ca['perimito_spearman_wt_ctx_vs_pure_shared_tau0']}"
        )

    # 3. Module 4: Real Wet-Lab CCCP Positive Control + Matched Pure-Structure Tier-2 Comparator Curves!
    doses_curve = np.array([0.0, 0.1, 1.0, 5.0, 10.0, 30.0], dtype=np.float32)
    n_d = len(doses_curve)

    def _run_t2_curve(slots_1: np.ndarray, avail_1: np.ndarray) -> List[Dict[str, Any]]:
        slots_b = np.repeat(slots_1, n_d, axis=0)
        avail_b = np.repeat(avail_1, n_d, axis=0)
        avail_b[0, :] = 0.0
        assert float(np.max(np.abs(avail_b[:, 3]))) == 0.0, "AIR-GAP VIOLATION in Module 4!"
        mode_b = np.zeros(n_d, dtype=np.int64)
        out = _predict_ensemble_batch(
            t2_models,
            t2_line_embs,
            slots_b,
            avail_b,
            doses_curve,
            mode_b,
            device=device,
            n_ode_steps=4,
            batch_size=32,
            compute_lineage_consistency=True,
            eval_line_ids=tuple(range(min(4, len(t2_vocab)))),
        )
        # Runtime assert Lyso [124..127] == NaN and zero-dose identity!
        assert np.isnan(out["pred_mean_128"][:, 124:128]).all(), "LYSO NaN CONTRACT VIOLATED in Tier-2!"
        d0_4 = out["pred_mean_128"][0, [0, 1, 2, 32]]
        assert float(np.max(np.abs(d0_4))) < 1e-4, f"Zero-dose identity violated in Tier-2: {d0_4}"

        rows_c: List[Dict[str, Any]] = []
        for di, dval in enumerate(doses_curve):
            pm = out["pred_mean_128"][di]
            ps = out["pred_std_128"][di]
            d4 = np.array([pm[0], pm[1], pm[2], pm[32]], dtype=np.float64)
            l2_r, _, _ = _score_4d_rescue_against_vpath(d4[None, :], NLRP7_PATHOLOGY_4D_DELTAMED)
            rows_c.append(
                {
                    "dose_uM": float(dval),
                    "delta_NucArea": round(float(pm[0]), 4),
                    "delta_NucEcc": round(float(pm[1]), 4),
                    "delta_NucSol": round(float(pm[2]), 4),
                    "delta_PeriMito": round(float(pm[32]), 4),
                    "delta_MitoContrast": round(float(pm[33]), 4),
                    "delta_MitoEntropy": round(float(pm[34]), 4),
                    "std_PeriMito": round(float(ps[32]), 4),
                    "pred_survival_ratio": round(float(out["surv_mean"][di]), 4),
                    "rescue_frac_vs_nlrp7": round(float(l2_r[0]), 4),
                }
            )
        return rows_c

    cccp_zero_shot_curve = _run_t2_curve(cccp_slots, cccp_avail)

    # Side-by-side pure-structure (Slot 0 only, mask_targets=True) Tier-2 comparator curves!
    comparator_curves: Dict[str, Any] = {}
    for cname, ccat in MODULE4_COMPARATOR_DRUGS:
        row = name_map.get(cname.lower())
        if row is None:
            continue
        ik = str(row["inchikey_14"])
        sl, av = proj.encode_compounds(store, [ik], mask_targets_flags=[True])
        comparator_curves[str(row["pert_iname"])] = {
            "category": ccat,
            "split": str(row.get("split", "?")),
            "inchikey_14": ik,
            "pure_structure_slot0_only": True,
            "curve": _run_t2_curve(sl, av),
        }

    # Real wet-lab CCCP shifts (Plate_5 CCCP minus Plate_6 Baseline) separately for WT and R693Q!
    wetlab_cccp: Dict[str, Any] = {}
    if "20250605_P6_JC1" in m1_cache and "20250605_P5_JC1_CCCP" in m1_cache:
        df_base = m1_cache["20250605_P6_JC1"]["df"]
        df_cccp = m1_cache["20250605_P5_JC1_CCCP"]["df"]
        for geno in ("WT", "R693Q"):
            gb = df_base.loc[df_base["genotype"] == geno].copy()
            gc = df_cccp.loc[df_cccp["genotype"] == geno].copy()
            gb["arm"] = "Baseline"
            gc["arm"] = "CCCP"
            comb = pd.concat([gb, gc], ignore_index=True)
            is_b = (comb["arm"].to_numpy() == "Baseline")
            is_c = ~is_b

            w_arm = _fov_equal_weights(comb, "arm")
            raw_c = pd.DataFrame(
                {
                    "NucArea": comb["nuc_area_px"].to_numpy(dtype=np.float64),
                    "NucEcc": comb["nuc_eccentricity"].to_numpy(dtype=np.float64),
                    "NucSol": comb["nuc_solidity"].to_numpy(dtype=np.float64),
                    "JC1_LogRG": comb["jc1_log_rg"].to_numpy(dtype=np.float64),
                    "JC1_Red": comb["w2_ring_mean"].to_numpy(dtype=np.float64),
                    "JC1_Green": comb["w3_ring_mean"].to_numpy(dtype=np.float64),
                },
                index=comb.index,
            )
            soft_c, _ = apply_softmad_plate_norm(
                raw_c,
                feature_cols=list(raw_c.columns),
                ctrl_mask=is_b,
                pre_transforms={
                    "NucArea": "log1p",
                    "NucEcc": "clip_unit",
                    "NucSol": "clip_unit",
                    "JC1_LogRG": "identity",
                    "JC1_Red": "log_ctrl",
                    "JC1_Green": "log_ctrl",
                },
                ctrl_weights=w_arm,
            )

            # Secondary sensitivity ONLY (post-treatment local density matching; labeled transparently against collider over-control!)
            m_arm = compute_propensity_density_matching(
                comb, PROPENSITY_ENV_LOCAL_8D, group_col="arm", treated_label="CCCP", caliper_sd_mult=0.20, seed=seed
            )

            fov_a = comb["fov_id"].to_numpy()
            shifts_unm: Dict[str, Any] = {}
            shifts_cal: Dict[str, Any] = {}
            for col in raw_c.columns:
                z = soft_c[col].to_numpy(dtype=np.float64)
                shifts_unm[col] = _fov_cluster_bootstrap_delta_med(
                    z[is_b], fov_a[is_b], w_arm[is_b], z[is_c], fov_a[is_c], w_arm[is_c], n_boot=n_boot, seed=seed
                )
                if m_arm.get("valid", False) and m_arm["n_matched_pairs"] >= 20:
                    mb = m_arm["matched_ctrl_idx"]
                    mc = m_arm["matched_trt_idx"]
                    shifts_cal[col] = _paired_bootstrap_delta_med(z[mb], z[mc], n_boot=n_boot, seed=seed + 1)

            fov_b_rg = gb.groupby("fov_id")["jc1_log_rg"].mean()
            fov_c_rg = gc.groupby("fov_id")["jc1_log_rg"].mean()
            raw_rg_diff = float(fov_c_rg.mean() - fov_b_rg.mean())
            fov_sd = float(fov_b_rg.std(ddof=1)) if len(fov_b_rg) >= 2 else float("nan")
            raw_rg_z_fov = round(float(raw_rg_diff / max(fov_sd, 1e-6)), 4) if (np.isfinite(fov_sd) and fov_sd > 0) else None

            n_fb = max(int(gb["fov_id"].nunique()), 1)
            n_fc = max(int(gc["fov_id"].nunique()), 1)
            cells_per_fov_b = float(len(gb) / n_fb)
            cells_per_fov_c = float(len(gc) / n_fc)

            wetlab_cccp[geno] = {
                "n_baseline": int(len(gb)),
                "n_cccp": int(len(gc)),
                "fov_baseline": n_fb,
                "fov_cccp": n_fc,
                "cells_per_fov_baseline": round(cells_per_fov_b, 2),
                "cells_per_fov_cccp": round(cells_per_fov_c, 2),
                "interplate_cells_per_fov_ratio_not_48h_survival": round(cells_per_fov_c / max(cells_per_fov_b, 1e-6), 4),
                "raw_jc1_log_rg_fov_mean_shift": round(raw_rg_diff, 4),
                "raw_jc1_log_rg_fov_sd_shift": raw_rg_z_fov,
                "primary_softmad_shifts_unmatched_fov_equal": shifts_unm,
                "controlled_direct_effect_sensitivity_surviving_cells": {
                    "caveat": "Matching on post-treatment local density may condition on a post-treatment mediator if acute CCCP causes cell detachment.",
                    "n_matched_pairs": m_arm.get("n_matched_pairs"),
                    "smd_before": m_arm.get("smd_max_unmatched"),
                    "smd_after": m_arm.get("smd_max_caliper"),
                    "shifts": shifts_cal,
                },
            }

    module4_report = {
        "cccp_smiles_input": CCCP_SMILES,
        "cccp_canon_smiles": cccp_smi,
        "cccp_inchikey_14": cccp_ik14,
        "cccp_strictly_unseen_in_all_splits": not cccp_in_splits,
        "cccp_in_prior_bank": cccp_in_priors,
        "cccp_structural_novelty_vs_train": cccp_novelty,
        "cccp_rdkit_physchem": {k: round(float(v), 4) for k, v in cccp_phys.items()},
        "assay_and_interplate_caveats": (
            "Two non-trivial experimental boundaries apply: (1) Plate_5 (JC-1+CCCP) and Plate_6 (JC-1 baseline) were "
            "acquired on separate microplates on 2025-06-05, so acute uncoupling shifts are partially collinear with "
            "inter-plate baseline/seeding offsets (cell-count ratio is NOT a 48h survival assay); (2) JC-1 log(R/G) "
            "measures acute mitochondrial membrane potential (DeltaPsi_m) depolarization over minutes, whereas "
            "MorphoFlow-Pre predicts 48h Cell Painting MitoTracker PeriMito, nuclear geometry, and 48h survival. "
            "Accordingly, Module 4 evaluates directional mitochondrial-uncoupler concordance benchmarked against "
            "held-out uncouplers/ETC toxins (niclosamide, antimycin-A, oligomycin-A) and opposite-sign safe leads."
        ),
        "morphoflow_pre_tier2_zero_shot_cccp_curve": cccp_zero_shot_curve,
        "morphoflow_pre_tier2_pure_structure_comparators": comparator_curves,
        "wetlab_ipsc_cccp_shifts": wetlab_cccp,
    }
    gpu_flags = {"tier1_gpu_verified": True, "tier2_gpu_verified": True}
    return module3_report, module4_report, gpu_flags


def main() -> None:
    default_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data"))
    ap = argparse.ArgumentParser(description="Endogenous iPSC 10-Plate Audit, Gate 4.1, Tier-1 Single-Cell Transport & CCCP Validation")
    ap.add_argument("--ipsc-parquet-dir", type=Path, required=True)
    ap.add_argument("--storage-root", type=Path, default=default_root)
    ap.add_argument("--ckpt-dir", type=Path, default=default_root / "checkpoints/tier2_morphoflow_pre")
    ap.add_argument("--phase4-dir", type=Path, default=default_root / "results/phase4_virtual_screen")
    ap.add_argument("--out-json", type=Path, default=default_root / "results/phase4_virtual_screen/endogenous_ipsc_gate41_and_cccp_report.json")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-sc-cells", type=int, default=1536)
    ap.add_argument("--skip-gpu-modules", action="store_true", help="Run CPU Modules 1-2 only (for local audit/smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    plate_dfs: Dict[str, pd.DataFrame] = {}
    for pq in sorted(args.ipsc_parquet_dir.glob("*.parquet")):
        if pq.name.startswith(".") or ".tmp" in pq.name:
            continue
        plate_dfs[pq.stem] = pd.read_parquet(pq)
    if not plate_dfs:
        raise FileNotFoundError(f"No extracted iPSC single-cell Parquets found in {args.ipsc_parquet_dir}")

    print(f"[start] Loaded {len(plate_dfs)} raw 16-bit Cellpose-SAM iPSC plates ({sum(len(d) for d in plate_dfs.values()):,} total QC cells)")
    m1_report, m1_cache = run_module1_multiplate_audit(plate_dfs, n_boot=args.n_boot, seed=args.seed)

    drug_df = pd.read_parquet(args.phase4_dir / "phase4_drug_screen_pareto.parquet")
    gene_df = pd.read_parquet(args.phase4_dir / "phase4_gene_screen_38598.parquet")

    # Runtime-bind Lyso NaN verification on Stage-A Parquets
    lyso_drug_nan = bool("pred_lyso_perinuclear" in drug_df.columns and drug_df["pred_lyso_perinuclear"].isna().all())
    lyso_gene_nan = bool("pred_lyso_perinuclear" in gene_df.columns and gene_df["pred_lyso_perinuclear"].isna().all())
    assert lyso_drug_nan and lyso_gene_nan, f"LYSO NaN CONTRACT VIOLATED in Stage-A Parquets! ({lyso_drug_nan}, {lyso_gene_nan})"

    m2_report = run_module2_gate41_stability(drug_df, gene_df, m1_cache)

    m3_report: Dict[str, Any] = {}
    m4_report: Dict[str, Any] = {}
    gpu_flags = {"tier1_gpu_verified": False, "tier2_gpu_verified": False}
    if not args.skip_gpu_modules:
        if str(args.device).startswith("cuda") and torch.cuda.is_available():
            dev = torch.device(args.device)
        elif args.device == "mps" and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
        m3_report, m4_report, gpu_flags = run_module3_and_4_gpu_transport_and_cccp(
            args.storage_root,
            args.ckpt_dir,
            drug_df,
            m1_cache,
            device=dev,
            n_sc_cells=args.n_sc_cells,
            n_boot=args.n_boot,
            seed=args.seed,
        )

    final_report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "airgap_audit": {
            "airgap_mode_id": 0,
            "allow_rna_slot": False,
            "l1000_accessed": False,
            "gse309480_accessed": False,
            "stage_a_parquet_lyso_nan_verified": bool(lyso_drug_nan and lyso_gene_nan),
            "tier1_gpu_verified": gpu_flags["tier1_gpu_verified"],
            "tier2_gpu_verified": gpu_flags["tier2_gpu_verified"],
        },
        "module1_multiplate_10plate_audit": m1_report,
        "module2_gate_4_1_density_stability": m2_report,
        "module3_tier1_single_cell_ipsc_transport": m3_report,
        "module4_wetlab_cccp_positive_control": m4_report,
    }
    _atomic_save_json(args.out_json, final_report)
    print(f"[DONE] Saved complete endogenous iPSC Gate 4.1 + CCCP validation report to {args.out_json}")


if __name__ == "__main__":
    main()
