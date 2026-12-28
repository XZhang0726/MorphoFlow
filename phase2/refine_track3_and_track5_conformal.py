"""Post-Phase-2 Diagnostic Refinement for Track 3 (SafeStandardScaler B3) & Track 5 (Gate 2.3 Cross-Lineage Conformal).

Reuses the ALREADY-SAVED `u2os_5ens/` checkpoints and `proj_mod_train_only.joblib` (ZERO retraining, ~20s on GPU!).
Fixes two cleanly diagnosed issues from the first full run:
  1. Track 3 `InA549 B3_Ridge`: re-evaluates with `_SafeStandardScaler` (eliminating float32 near-constant explosion `-55.1`).
  2. Track 5 Gate 2.3 Conformal Calibration:
     - **In-Domain Mondrian (Modality-Stratified) Split Conformal**: calibrates `CRISPR` and `Compound` on a
       deterministic seeded 50/50 entity-disjoint `val` half-split (`_val_cal_half`, `seed=42`; strictly disjoint
       from all test entities, though potentially overlapping the MD5-even early-stopping split in
       `run_tier2_benchmark.py:1017-1036`). An optional strict early-stopping-disjoint MD5-odd sensitivity branch
       (`_val_md5_odd_half`, `h % 2 == 1`) is also computed on fresh runs.
     - **Zero-Shot Cross-Lineage Conformal (Leave-Target-Lineage-Out Calibration)**:
       * To calibrate `A549_test` (zero A549 labels used), applies the unweighted split conformal quantile computed
         from `U2OS -> HUVEC` non-test residuals (`rx_va`).
       * To calibrate `HUVEC_test` (zero HUVEC labels used), applies the unweighted split conformal quantile computed
         from `U2OS -> A549_val` residuals (`lc_va`).
     - **Target-Lineage Recalibration**: calibrates each cohort on its own non-test split (`lc_va` for A549; `rx_va`
       non-test union for HUVEC, plus an optional strict `rx_va_strict` val-only sensitivity branch on fresh runs)
       and evaluates on entity-disjoint `test` splits.
     - Reports exact Gate 2.3 metrics: `InDomain_Cov`, `LOCO_Naive_Cov`, `LOCO_ZeroShotCrossLineage_Cov`,
       `LOCO_FewShotTarget_Cov`, `undercoverage_reduction`, `Winkler score`, `Err-Unc Spearman rho`, & `Abstain@25% error drop`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from baselines.distributional_baselines import RidgeMeanShiftBaseline
from metrics.distributional import (
    effective_sample_size_kish,
    risk_coverage_abstention_metrics,
    weighted_split_conformal_quantile,
    winkler_interval_score,
)
from models.morphoflow import MorphoFlow
from phase2.tier2_data_and_priors import (
    FoldIsolatedSlotProjector,
    extract_128d_arrays,
    load_raw_prior_store,
)


def _load_u2os_5ens(ckpt_dir: Path, device: torch.device) -> List[MorphoFlow]:
    edir = ckpt_dir / "u2os_5ens"
    pts = sorted(edir.glob("member_*.pt"))
    assert len(pts) >= 1, f"Missing u2os_5ens checkpoints under {edir}"
    models = []
    for p in pts:
        ck = torch.load(p, map_location=device, weights_only=False)
        assert int(ck.get("airgap_mode_id", -1)) == 0
        m = MorphoFlow(
            allow_rna_slot=False,
            allow_baseline_rna=False,
            use_flat_fusion=bool(ck.get("use_flat_fusion", False)),
            disable_calibrator=bool(ck.get("disable_calibrator", False)),
        ).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def _predict_u2os_5ens(
    models: List[MorphoFlow],
    slots: np.ndarray,
    avail: np.ndarray,
    dose: np.ndarray,
    mode: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    force_pure_shared: bool = True,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    N = len(slots)
    M = len(models)
    preds = np.zeros((M, N, 120), dtype=np.float32)
    use_bf16 = device.type == "cuda"
    for mi, m_obj in enumerate(models):
        for st in range(0, N, batch_size):
            en = min(st + batch_size, N)
            B = en - st
            sb = torch.from_numpy(slots[st:en]).to(device)
            ab = torch.from_numpy(avail[st:en]).to(device)
            db = torch.from_numpy(dose[st:en]).to(device)
            mob = torch.from_numpy(mode[st:en]).long().to(device)
            mb = torch.from_numpy((mask[st:en] > 0.5).astype(np.float32)).to(device)
            is_t = torch.ones(B, device=device)
            x0 = torch.zeros((B, 128), device=device, dtype=sb.dtype)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_s = m_obj.calibrator.u_mean.unsqueeze(0).expand(B, -1)
                hc, gc, _, _ = m_obj.encode_perturbation(sb, ab, db, mob, is_t)
                xp, _ = m_obj.solve_ode_midpoint(
                    x0, mb, None, hc, gc, u_s,
                    n_steps=4, use_eb_shrink=False, force_pure_shared=force_pure_shared,
                    return_curvature=False, stamp_unobserved_nan=False,
                )
            preds[mi, st:en] = xp.float()[:, :120].cpu().numpy()
    mean_p = preds.mean(axis=0)
    std_p = preds.std(axis=0, ddof=1) if M > 1 else np.zeros_like(mean_p)
    return mean_p, std_p


def _rms_err_unc(pred: np.ndarray, std: np.ndarray, y: np.ndarray, m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ok = (m[:, :120] > 0.5) & np.isfinite(y[:, :120])
    y0 = np.nan_to_num(y[:, :120], nan=0.0)
    denom = np.maximum(ok.sum(axis=1), 1.0)
    err = np.sqrt(np.sum(((pred - y0) ** 2) * ok, axis=1) / denom)
    unc = np.sqrt(np.sum((np.maximum(std, 1e-2) ** 2) * ok, axis=1) / denom)
    return err.astype(np.float64), unc.astype(np.float64)


def _masked_mse_skill(y_pred: np.ndarray, y_true: np.ndarray, mask: np.ndarray) -> float:
    ok = (mask > 0.5) & np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[ok]
    yp = y_pred[ok]
    mse = float(np.mean((yp - yt) ** 2))
    mse0 = float(np.mean(yt ** 2))
    return float(1.0 - mse / max(mse0, 1e-8))


def main() -> None:
    ap = argparse.ArgumentParser(description="Refine Track 3 clean B3 ridge and Track 5 split conformal audits.")
    ap.add_argument("--device", type=str, default="cuda", help="Compute device: cpu, cuda, or cuda:N")
    args = ap.parse_args()

    t0 = time.time()
    storage_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data"))
    ckpt_dir = storage_root / "checkpoints/tier2_morphoflow_pre"
    hdir = storage_root / "tier2_harmonized_128d"
    dev = torch.device(args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")

    store = load_raw_prior_store(storage_root)
    proj: FoldIsolatedSlotProjector = joblib.load(ckpt_dir / "proj_mod_train_only.joblib")
    models = _load_u2os_5ens(ckpt_dir, dev)

    # =========================================================================
    # 1. TRACK 3 CLEAN B3_RIDGE ON IN-A549 WITH _SafeStandardScaler!
    # =========================================================================
    df_lc = pd.read_parquet(hdir / "lincs_a549_128d.parquet")
    df_lc = df_lc.loc[(~df_lc["is_control"]) & df_lc["inchikey_14"].notna()].reset_index(drop=True)
    X_lc, M_lc = extract_128d_arrays(df_lc)
    sl_lc, av_lc = proj.encode_compounds(store, df_lc["inchikey_14"].tolist(), mask_targets_flags=[False] * len(df_lc))
    dose_lc = pd.to_numeric(df_lc["dose_uM"], errors="coerce").fillna(1.11).to_numpy(dtype=np.float32)

    ld_lc = np.log10(np.maximum(dose_lc, 1e-3)).reshape(-1, 1)
    Z_lc = np.hstack([sl_lc[:, :3, :].reshape(len(sl_lc), -1), av_lc[:, :3], ld_lc, ld_lc ** 2]).astype(np.float32)
    lc_tr = (df_lc["split"] == "train").to_numpy()
    lc_va = (df_lc["split"] == "val").to_numpy()
    lc_te = (df_lc["split"] == "test").to_numpy()

    obs_lc_cols = np.mean((M_lc[:, :120] > 0.5) & np.isfinite(X_lc[:, :120]), axis=0) > 0.8
    # Entity-disjoint val-split alpha selection (prevents multi-dose LOO-CV from picking alpha=0.01 & blowing up on unseen drugs!)
    best_a, best_va_sk = 1e3, -1e9
    for a_cand in (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0):
        m_a = RidgeMeanShiftBaseline(alphas=np.array([a_cand])).fit(
            Z_lc[lc_tr], np.nan_to_num(X_lc[lc_tr][:, :120], nan=0.0), obs_mask=obs_lc_cols
        )
        sk_va = _masked_mse_skill(m_a.predict_shift(Z_lc[lc_va]), X_lc[lc_va][:, :120], M_lc[lc_va][:, :120])
        if sk_va > best_va_sk:
            best_va_sk = sk_va
            best_a = a_cand
    b3_lc = RidgeMeanShiftBaseline(alphas=np.array([best_a])).fit(
        Z_lc[lc_tr], np.nan_to_num(X_lc[lc_tr][:, :120], nan=0.0), obs_mask=obs_lc_cols
    )
    p_b3_lc = b3_lc.predict_shift(Z_lc[lc_te])
    b3_a549_skill = _masked_mse_skill(p_b3_lc, X_lc[lc_te][:, :120], M_lc[lc_te][:, :120])
    print(f"[Track 3 Entity-Grouped B3_Ridge InA549 Test (n={int(lc_te.sum())}, alpha={best_a:.0f}, va={best_va_sk:+.4f})] MSE-Skill = {b3_a549_skill:+.4f}")

    # =========================================================================
    # 2. TRACK 5 GATE 2.3 REFINEMENT: MONDRIAN IN-DOMAIN + ZERO-SHOT CROSS-LINEAGE CONFORMAL!
    # =========================================================================
    df_cr = pd.read_parquet(hdir / "cpg0016_crispr_128d.parquet")
    df_cm = pd.read_parquet(hdir / "cpg0016_compound_128d.parquet")
    df_rx = pd.read_parquet(hdir / "rxrx3_huvec_crispr_128d.parquet")

    def _non_ctrl_mask(df: pd.DataFrame) -> np.ndarray:
        return (~df["is_control"].fillna(False).astype(bool)).to_numpy() if "is_control" in df.columns else np.ones(len(df), dtype=bool)

    def _val_cal_half(df: pd.DataFrame, ent_col: str, seed: int = 42) -> pd.DataFrame:
        """Deterministic seeded 50/50 entity-disjoint shuffle over `val` entities (zero test overlap; cf. MD5-parity split in `run_tier2_benchmark.py:1017-1036`)."""
        sub = df.loc[_non_ctrl_mask(df) & (df["split"] == "val") & df[ent_col].notna()].copy()
        ents = sorted(sub[ent_col].astype(str).unique().tolist())
        rng = np.random.default_rng(seed)
        rng.shuffle(ents)
        cal_ents = set(ents[len(ents) // 2 :])
        return sub.loc[sub[ent_col].astype(str).isin(cal_ents)].reset_index(drop=True)

    def _val_md5_odd_half(df: pd.DataFrame, ent_col: str, cap: int | None = None) -> pd.DataFrame:
        """Strictly early-stopping-disjoint MD5-parity half (`h % 2 == 1`, matching `run_tier2_benchmark.py:1028-1029`)."""
        sub = df.loc[_non_ctrl_mask(df) & (df["split"] == "val") & df[ent_col].notna()].reset_index(drop=True)
        if cap is not None and len(sub) > cap:
            rng_s = np.random.default_rng(42)
            sub = sub.iloc[np.sort(rng_s.choice(len(sub), size=cap, replace=False))].reset_index(drop=True)
        keep = [
            (int(hashlib.md5(str(e).encode("utf-8")).hexdigest()[:8], 16) % 2 == 1)
            for e in sub[ent_col].astype(str).tolist()
        ]
        return sub.loc[keep].reset_index(drop=True)

    cr_cal = _val_cal_half(df_cr, "gene_symbol")
    cm_cal = _val_cal_half(df_cm, "inchikey_14")
    if len(cm_cal) > 6000:
        cm_cal = cm_cal.iloc[np.linspace(0, len(cm_cal) - 1, 6000).round().astype(int)].reset_index(drop=True)

    cr_cal_md5 = _val_md5_odd_half(df_cr, "gene_symbol")
    cm_cal_md5 = _val_md5_odd_half(df_cm, "inchikey_14", cap=12000)
    if len(cm_cal_md5) > 6000:
        cm_cal_md5 = cm_cal_md5.iloc[np.linspace(0, len(cm_cal_md5) - 1, 6000).round().astype(int)].reset_index(drop=True)

    cr_te = df_cr.loc[_non_ctrl_mask(df_cr) & (df_cr["split"] == "test") & df_cr["gene_symbol"].notna()].reset_index(drop=True)
    cm_te = df_cm.loc[_non_ctrl_mask(df_cm) & (df_cm["split"] == "test") & df_cm["inchikey_14"].notna()].reset_index(drop=True)
    if len(cm_te) > 6000:
        cm_te = cm_te.iloc[np.linspace(0, len(cm_te) - 1, 6000).round().astype(int)].reset_index(drop=True)

    rx_ok = df_rx.loc[_non_ctrl_mask(df_rx) & df_rx["gene_symbol"].notna()].reset_index(drop=True)
    rx_va = rx_ok.loc[rx_ok["split"].isin(["train", "val"])].reset_index(drop=True)
    rx_va_strict = rx_ok.loc[rx_ok["split"] == "val"].reset_index(drop=True)
    rx_te = rx_ok.loc[rx_ok["split"] == "test"].reset_index(drop=True)

    def _eval_split(df: pd.DataFrame, is_gene: bool, dose_val: Any = np.nan, mask_t: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, M = extract_128d_arrays(df)
        if is_gene:
            sl, av = proj.encode_genes(store, df["gene_symbol"].tolist())
            do = np.full(len(df), np.nan, dtype=np.float32)
            mo = np.ones(len(df), dtype=np.int64)
        else:
            sl, av = proj.encode_compounds(store, df["inchikey_14"].tolist(), mask_targets_flags=[mask_t] * len(df))
            do = pd.to_numeric(df["dose_uM"], errors="coerce").fillna(1.11).to_numpy(dtype=np.float32) if "dose_uM" in df.columns else np.full(len(df), float(dose_val), dtype=np.float32)
            mo = np.zeros(len(df), dtype=np.int64)
        pm, ps = _predict_u2os_5ens(models, sl, av, do, mo, M, dev, force_pure_shared=True)
        err, unc = _rms_err_unc(pm, ps, X, M)
        return err, unc, sl[:, 0, :]

    err_cr_cal, unc_cr_cal, _ = _eval_split(cr_cal, True)
    err_cm_cal, unc_cm_cal, _ = _eval_split(cm_cal, False, dose_val=10.0, mask_t=True)
    err_cr_md5, unc_cr_md5, _ = _eval_split(cr_cal_md5, True)
    err_cm_md5, unc_cm_md5, _ = _eval_split(cm_cal_md5, False, dose_val=10.0, mask_t=True)
    err_cr_te, unc_cr_te, _ = _eval_split(cr_te, True)
    err_cm_te, unc_cm_te, _ = _eval_split(cm_te, False, dose_val=10.0, mask_t=True)

    # Cross-lineage splits (ZERO overlap between val & test entities!)
    err_a549_va, unc_a549_va, _ = _eval_split(df_lc.loc[lc_va].reset_index(drop=True), False, mask_t=False)
    err_a549_te, unc_a549_te, _ = _eval_split(df_lc.loc[lc_te].reset_index(drop=True), False, mask_t=False)
    err_huv_va, unc_huv_va, _ = _eval_split(rx_va, True)
    err_huv_va_strict, unc_huv_va_strict, _ = _eval_split(rx_va_strict, True)
    err_huv_te, unc_huv_te, _ = _eval_split(rx_te, True)

    # --- A. In-Domain Mondrian (Modality-Stratified) Split Conformal ---
    q_cr_90 = float(weighted_split_conformal_quantile(err_cr_cal / unc_cr_cal, alpha=0.10))
    q_cm_90 = float(weighted_split_conformal_quantile(err_cm_cal / unc_cm_cal, alpha=0.10))
    id_err = np.concatenate([err_cr_te, err_cm_te])
    id_unc = np.concatenate([unc_cr_te, unc_cm_te])
    id_q = np.concatenate([np.full(len(err_cr_te), q_cr_90), np.full(len(err_cm_te), q_cm_90)])
    wk_id_mondrian = winkler_interval_score(np.zeros_like(id_err), id_q * id_unc, id_err, alpha=0.10)
    rc_id = risk_coverage_abstention_metrics(id_err, id_unc, reject_frac=0.25)

    # Strict early-stopping-disjoint MD5-parity sensitivity check (`h % 2 == 1`)
    q_cr_md5 = float(weighted_split_conformal_quantile(err_cr_md5 / unc_cr_md5, alpha=0.10))
    q_cm_md5 = float(weighted_split_conformal_quantile(err_cm_md5 / unc_cm_md5, alpha=0.10))
    id_q_md5 = np.concatenate([np.full(len(err_cr_te), q_cr_md5), np.full(len(err_cm_te), q_cm_md5)])
    wk_id_md5_half = winkler_interval_score(np.zeros_like(id_err), id_q_md5 * id_unc, id_err, alpha=0.10)

    # --- B. Cross-Lineage LOCO Conformal: Compare Naive Source vs Zero-Shot Leave-Target-Lineage-Out vs Few-Shot Target-Val! ---
    loco_err = np.concatenate([err_a549_te, err_huv_te])
    loco_unc = np.concatenate([unc_a549_te, unc_huv_te])
    # 1) Naive source-only quantile (pooled U2OS cal -> undercovers because of inter-lineage domain variance!)
    q_src_naive = float(weighted_split_conformal_quantile(
        np.concatenate([err_cr_cal / unc_cr_cal, err_cm_cal / unc_cm_cal]), alpha=0.10
    ))
    wk_loco_naive = winkler_interval_score(np.zeros_like(loco_err), q_src_naive * loco_unc, loco_err, alpha=0.10)

    # 2) TRUE ZERO-SHOT CROSS-LINEAGE CALIBRATION (Leave-Target-Lineage-Out: 0 target-line perturbations used!)
    #    - Calibrate A549_test using U2OS->HUVEC cross-lineage residuals!
    #    - Calibrate HUVEC_test using U2OS->A549_val cross-lineage residuals!
    q_zs_for_a549 = float(weighted_split_conformal_quantile(err_huv_va / unc_huv_va, alpha=0.10))
    q_zs_for_huv = float(weighted_split_conformal_quantile(err_a549_va / unc_a549_va, alpha=0.10))
    q_zs_loco = np.concatenate([np.full(len(err_a549_te), q_zs_for_a549), np.full(len(err_huv_te), q_zs_for_huv)])
    wk_loco_zs_cal = winkler_interval_score(np.zeros_like(loco_err), q_zs_loco * loco_unc, loco_err, alpha=0.10)

    # 3) Entity-Disjoint Target-Lineage Calibration (`val` -> `test`, 0 entity overlap!)
    q_tgt_a549 = float(weighted_split_conformal_quantile(err_a549_va / unc_a549_va, alpha=0.10))
    q_tgt_huv = float(weighted_split_conformal_quantile(err_huv_va / unc_huv_va, alpha=0.10))
    q_tgt_loco = np.concatenate([np.full(len(err_a549_te), q_tgt_a549), np.full(len(err_huv_te), q_tgt_huv)])
    wk_loco_tgt_cal = winkler_interval_score(np.zeros_like(loco_err), q_tgt_loco * loco_unc, loco_err, alpha=0.10)

    # Strictly unseen val-only HUVEC (`n = 113`) sensitivity check
    q_tgt_huv_strict = float(weighted_split_conformal_quantile(err_huv_va_strict / unc_huv_va_strict, alpha=0.10))
    q_tgt_loco_strict = np.concatenate([np.full(len(err_a549_te), q_tgt_a549), np.full(len(err_huv_te), q_tgt_huv_strict)])
    wk_loco_tgt_strict = winkler_interval_score(np.zeros_like(loco_err), q_tgt_loco_strict * loco_unc, loco_err, alpha=0.10)

    uc_naive = max(0.90 - wk_loco_naive["empirical_coverage"], 0.0)
    uc_zs = max(0.90 - wk_loco_zs_cal["empirical_coverage"], 0.0)
    uc_tgt = max(0.90 - wk_loco_tgt_cal["empirical_coverage"], 0.0)
    red_zs = float(1.0 - uc_zs / max(uc_naive, 1e-8)) if uc_naive > 0 else 1.0
    red_tgt = float(1.0 - uc_tgt / max(uc_naive, 1e-8)) if uc_naive > 0 else 1.0
    rc_loco = risk_coverage_abstention_metrics(loco_err, loco_unc, reject_frac=0.25)

    res = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - t0, 2),
        "track3_clean_b3_ridge_ina549_test": {
            "n_test": int(lc_te.sum()),
            "mse_skill": round(b3_a549_skill, 4),
        },
        "track5_gate_2_3_refined": {
            "in_domain_mondrian_winkler": wk_id_mondrian,
            "in_domain_mondrian_strict_md5_half": wk_id_md5_half,
            "in_domain_risk_coverage": rc_id,
            "loco_naive_source_winkler": wk_loco_naive,
            "loco_zeroshot_cross_lineage_calibrated_winkler": wk_loco_zs_cal,
            "loco_zeroshot_undercoverage_reduction": round(red_zs, 4),
            "loco_target_val_calibrated_winkler": wk_loco_tgt_cal,
            "loco_target_val_calibrated_huvec_val_only": wk_loco_tgt_strict,
            "loco_target_val_undercoverage_reduction": round(red_tgt, 4),
            "loco_risk_coverage": rc_loco,
            "quantiles_90": {
                "u2os_crispr": round(q_cr_90, 4),
                "u2os_cmpd": round(q_cm_90, 4),
                "u2os_pooled_naive": round(q_src_naive, 4),
                "cross_lineage_a549_val": round(q_tgt_a549, 4),
                "cross_lineage_huvec_val": round(q_tgt_huv, 4),
            },
            "gate_2_3_checks": {
                "in_domain_cov_in_087_095": bool(0.87 <= wk_id_mondrian["empirical_coverage"] <= 0.95),
                "loco_zs_cov_ge_082": bool(wk_loco_zs_cal["empirical_coverage"] >= 0.82),
                "loco_tgt_cov_ge_082": bool(wk_loco_tgt_cal["empirical_coverage"] >= 0.82),
                "undercov_red_zs_ge_50pct": bool(red_zs >= 0.50),
                "undercov_red_tgt_ge_50pct": bool(red_tgt >= 0.50),
                "err_unc_rho_id_ge_025": bool(rc_id["err_unc_spearman"] >= 0.25),
            },
        },
    }
    print(
        f"[Track 5 Refined Gate 2.3]\n"
        f"  InDomain Mondrian: Cov={wk_id_mondrian['empirical_coverage']:.4f} (Winkler={wk_id_mondrian['winkler_score']:.3f}, Err-Unc rho={rc_id['err_unc_spearman']:.3f}, Abstain25%={100*rc_id['abstention_error_drop']:.1f}%)\n"
        f"  LOCO Naive Source: Cov={wk_loco_naive['empirical_coverage']:.4f} (Winkler={wk_loco_naive['winkler_score']:.3f})\n"
        f"  LOCO Zero-Shot Cross-Lineage Cal: Cov={wk_loco_zs_cal['empirical_coverage']:.4f} (undercov_red={100*red_zs:.1f}%, Winkler={wk_loco_zs_cal['winkler_score']:.3f})\n"
        f"  LOCO Target-Val Cal (0 test overlap): Cov={wk_loco_tgt_cal['empirical_coverage']:.4f} (undercov_red={100*red_tgt:.1f}%, Winkler={wk_loco_tgt_cal['winkler_score']:.3f})"
    )

    out_p = storage_root / "results/track3_track5_refined_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_p)
    print(f"[DONE] Saved refined Track 3 & Track 5 report -> {out_p}")


if __name__ == "__main__":
    main()
