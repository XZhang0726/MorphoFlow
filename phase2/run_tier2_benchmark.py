"""Phase 2 & 3 Comprehensive Tier-2 Cross-Lineage, Multimodal, & Conformal Benchmark Suite.

Key benchmark safeguards and tracks:
  - Strict Hard L1000 Air-Gap Firewall (runtime asserted `airgap_mode_id == 0`, zero `airgapped_eval_only/` reads).
  - Exact `force_pure_shared=True` (`tau=0`) for zero-shot unseen-lineage LOCO + private-adapter shrinkage regularization.
  - Exact entity-disjoint 50/50 split of `u2os_va` into `u2os_es` (early stopping) vs `u2os_cal` (Split Conformal ONLY!).
  - Zero `mfrac` domain shortcut in Conformal density-ratio classifier + 5-fold cross-fitted weights + Winkler Interval Score.
  - Full Apple-to-Apple parity: true `Legacy` & `Modern` 2x2 factorial (`B3, B4, B5, B3_Transfer, B5_Transfer, MorphoFlow-Pre`),
    matched 5-Ensemble `B5_MLP_5Ens` vs `MorphoFlow_Gated_5Ens`, and strict `C1 (Structure-Only) / C2 / C3` separation.
  - Track 1B splits `SeenGene_LOCO` vs `DoubleOOD_UnseenGene_x_UnseenLine_LOCO` (homology-cluster val split, zero `Lyso` mask leak!).
  - Track 3 passes calibrated `surv_tr` viability labels to `viab_head` (auditing Spearman rho + high-cytotox AUROC) and runs
    dose-stratified Gate 3.3 permutation tests on BOTH Zero-Shot `U2OS->A549` & `InA549` viable subsets vs `B1` & `B2_CytotoxOracle`.
  - Track 4 computes 100x faster exact Mantel Spearman + **non-circular Repurposing Hub MOA Retrieval mAP** on unseen `split=='test'`
    HUVEC compounds (pure structure-only!) vs `B3` / `B2` / `OpenPhenom` ceiling + 1,000-iter MOA label permutation test.
  - Persists `proj_mod_train_only.joblib`, `u2os_5ens/member_{0..4}.pt`, `multilin_phase4_5ens/member_{0..4}.pt` (joint U2OS+LINCS+CH
    with viability head!), and `conformal_cal_bundle.npz` for direct Phase 4 `NLRP7-R693Q` Pareto virtual screening!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from baselines.distributional_baselines import HistGBDTMeanShiftBaseline, MeanVarMLPResNet, RidgeMeanShiftBaseline
from metrics.distributional import (
    condition_level_metrics,
    effective_sample_size_kish,
    risk_coverage_abstention_metrics,
    stratified_entity_permutation_pvalue,
    weighted_split_conformal_quantile,
    winkler_interval_score,
)
from models.morphoflow import MorphoFlow, summarize_compartment_gates
from phase2.tier2_data_and_priors import (
    FoldIsolatedSlotProjector,
    RawPriorStore,
    extract_128d_arrays,
    load_raw_prior_store,
)


CELL_LINE_VOCAB = ["U2OS", "A549", "ES2", "HCC44", "HUVEC"]


def _atomic_save_json(dst: Path, obj: Dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, dst)


def _atomic_save_pt(dst: Path, state: Dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    torch.save(state, tmp)
    os.replace(tmp, dst)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cell_count_modz_to_surv(cc_modz: np.ndarray) -> np.ndarray:
    """Smooth monotone calibration from LINCS/CH cell-count z-score to survival ratio in [0.05, 1.0]."""
    z = np.asarray(cc_modz, dtype=np.float32)
    out = np.full_like(z, np.nan, dtype=np.float32)
    fin = np.isfinite(z)
    if np.any(fin):
        # z = 0 -> ~0.95; z = -1.0 -> ~0.77; z = -2.0 -> ~0.50; z = -4.0 -> ~0.12
        sig = 1.0 / (1.0 + np.exp(-np.clip((z[fin] + 2.0) * 1.1, -15.0, 15.0)))
        out[fin] = np.clip(sig, 0.05, 1.0)
    return out


def _slots_to_flat_matrix(
    slots: np.ndarray,
    avail: np.ndarray,
    dose_uM: Optional[np.ndarray] = None,
    mode_id: Optional[np.ndarray] = None,
    cell_line_onehot: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Flatten strictly active 3 slots [N, 3, 256] + avail[:3] + log-dose + mode + cell-line for fair B3/B4/B5."""
    N = len(slots)
    parts = [slots[:, :3, :].reshape(N, -1), avail[:, :3]]
    if dose_uM is not None:
        d = np.nan_to_num(dose_uM.astype(np.float32), nan=0.0)
        parts.append(np.log10(np.clip(d, 0.0, None) + 1e-4)[:, None])
        parts.append((d > 0).astype(np.float32)[:, None])
    if mode_id is not None:
        m_oh = np.eye(3, dtype=np.float32)[np.clip(mode_id.astype(int), 0, 2)]
        parts.append(m_oh)
    if cell_line_onehot is not None:
        parts.append(cell_line_onehot.astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def _masked_mse_skill(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    mask: Optional[np.ndarray] = None,
    y_ref: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Exact entry-weighted masked MSE, MSE-Skill vs y_ref (default 0), and per-row cosine."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    yr = np.zeros_like(yt) if y_ref is None else np.asarray(y_ref, dtype=np.float64)
    m = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(yr)
    if mask is not None:
        m = m & (np.asarray(mask) > 0.5)
    if not np.any(m):
        return {"mse": float("nan"), "mse_skill": float("nan"), "mean_cosine": float("nan"), "n_rows": int(len(yt))}
    mse_model = float(np.mean((yp[m] - yt[m]) ** 2))
    mse_ref = float(np.mean((yr[m] - yt[m]) ** 2))
    skill = float(1.0 - mse_model / max(mse_ref, 1e-12))

    cos_list = []
    for i in range(len(yt)):
        mi = m[i]
        if mi.sum() < 2:
            continue
        a, b = yp[i, mi] - yr[i, mi], yt[i, mi] - yr[i, mi]
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        if den > 1e-10:
            cos_list.append(float(np.dot(a, b) / den))
    return {
        "mse": mse_model,
        "mse_skill": skill,
        "mean_cosine": float(np.mean(cos_list)) if cos_list else float("nan"),
        "n_rows": int(len(yt)),
    }


def _row_sqerr_and_counts(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    mask: Optional[np.ndarray] = None,
    y_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact per-row (sum_sq_model, sum_sq_ref, n_obs) for bit-exact entry-weighted entity bootstrap!"""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    yr = np.zeros_like(yt) if y_ref is None else np.asarray(y_ref, dtype=np.float64)
    m = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(yr)
    if mask is not None:
        m = m & (np.asarray(mask) > 0.5)
    sse_m = np.sum(np.where(m, (yp - yt) ** 2, 0.0), axis=1)
    sse_r = np.sum(np.where(m, (yr - yt) ** 2, 0.0), axis=1)
    cnt = np.sum(m, axis=1).astype(np.float64)
    return sse_m, sse_r, cnt


def _entity_bootstrap_mse_skill(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    entity_ids: Sequence[object],
    mask: Optional[np.ndarray] = None,
    y_ref: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Entity-clustered block bootstrap 95% CI on exact entry-weighted composite MSE Skill!"""
    sse_m, sse_r, cnt = _row_sqerr_and_counts(y_pred, y_true, mask, y_ref)
    ents = np.asarray(entity_ids)
    uniq = np.unique(ents)
    grp_m = np.array([sse_m[ents == e].sum() for e in uniq], dtype=np.float64)
    grp_r = np.array([sse_r[ents == e].sum() for e in uniq], dtype=np.float64)
    point = float(1.0 - grp_m.sum() / max(grp_r.sum(), 1e-12))
    if len(uniq) < 3:
        return {"mse_skill": point, "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n_entities": int(len(uniq))}
    rng = np.random.default_rng(seed)
    ng = len(uniq)
    draws = rng.integers(0, ng, size=(n_boot, ng))
    bm = grp_m[draws].sum(axis=1)
    br = np.maximum(grp_r[draws].sum(axis=1), 1e-12)
    boots = 1.0 - bm / br
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mse_skill": point, "ci95_lo": float(lo), "ci95_hi": float(hi), "n_entities": int(ng)}


def _entity_bootstrap_paired_diff(
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    y_true: np.ndarray,
    entity_ids: Sequence[object],
    mask: Optional[np.ndarray] = None,
    y_ref: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired entity-clustered bootstrap test for Skill(A) - Skill(B) > 0 (exact entry-weighted!)."""
    sse_a, sse_r, _ = _row_sqerr_and_counts(y_pred_a, y_true, mask, y_ref)
    sse_b, _, _ = _row_sqerr_and_counts(y_pred_b, y_true, mask, y_ref)
    ents = np.asarray(entity_ids)
    uniq = np.unique(ents)
    ga = np.array([sse_a[ents == e].sum() for e in uniq], dtype=np.float64)
    gb = np.array([sse_b[ents == e].sum() for e in uniq], dtype=np.float64)
    gr = np.array([sse_r[ents == e].sum() for e in uniq], dtype=np.float64)
    diff_pt = float((gb.sum() - ga.sum()) / max(gr.sum(), 1e-12))
    if len(uniq) < 3:
        return {"skill_gain": diff_pt, "ci95_lo": float("nan"), "ci95_hi": float("nan"), "boot_p_one_sided": float("nan")}
    rng = np.random.default_rng(seed)
    ng = len(uniq)
    draws = rng.integers(0, ng, size=(n_boot, ng))
    boots = (gb[draws].sum(axis=1) - ga[draws].sum(axis=1)) / np.maximum(gr[draws].sum(axis=1), 1e-12)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p_one = float((np.sum(boots <= 0.0) + 1) / (n_boot + 1))
    return {"skill_gain": diff_pt, "ci95_lo": float(lo), "ci95_hi": float(hi), "boot_p_one_sided": p_one}


class Tier2MorphoFlowTrainer:
    """Trains MorphoFlow-Pre (Modules 1+2+3, K=4 Midpoint ODE, env_mask=0, Air-Gap ON, BF16 autocast) on Tier-2 cohorts.

    Note: Tier-2 training establishes the shared multi-lineage mean-shift velocity & viability representations;
    subsequent Tier-1 single-cell OT-CFM fine-tuning adds full distributional covariance/tail transport!
    """

    def __init__(
        self,
        device: torch.device,
        use_flat_fusion: bool = False,
        disable_calibrator: bool = False,
        n_ode_steps: int = 4,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 256,
        epochs: int = 30,
        patience: int = 5,
        target_slot_dropout: float = 0.30,
        seed: int = 42,
    ) -> None:
        self.device = device
        self.use_flat_fusion = use_flat_fusion
        self.disable_calibrator = disable_calibrator
        self.n_ode_steps = n_ode_steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.target_slot_dropout = target_slot_dropout
        self.seed = seed

        _set_seed(seed)
        self.model = MorphoFlow(
            allow_rna_slot=False,
            allow_baseline_rna=False,
            use_flat_fusion=use_flat_fusion,
            disable_calibrator=disable_calibrator,
        ).to(device)
        assert int(self.model.airgap_mode_id.item()) == 0, "AIR-GAP INVARIANT FAILED!"
        self.line_ctx_emb = nn.Sequential(
            nn.Embedding(len(CELL_LINE_VOCAB), 128),
            nn.LayerNorm(128),
        ).to(device)

    def _get_u_s(self, line_ids: torch.Tensor) -> torch.Tensor:
        return self.line_ctx_emb(line_ids)

    def export_checkpoint(self) -> Dict[str, Any]:
        return {
            "airgap_mode_id": int(self.model.airgap_mode_id.item()),
            "model_variant": self.model.model_variant,
            "use_flat_fusion": self.use_flat_fusion,
            "disable_calibrator": self.disable_calibrator,
            "n_ode_steps": self.n_ode_steps,
            "seed": self.seed,
            "cell_line_vocab": CELL_LINE_VOCAB,
            "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "line_ctx_state_dict": {k: v.detach().cpu() for k, v in self.line_ctx_emb.state_dict().items()},
        }

    def init_line_from_source(self, src_idx: int, dst_idx: int) -> None:
        """Warm-start target cell-line context embedding from source line (avoids random drift on transfer)."""
        with torch.no_grad():
            emb: nn.Embedding = self.line_ctx_emb[0]  # type: ignore[assignment]
            emb.weight[dst_idx].copy_(emb.weight[src_idx])

    def fit(
        self,
        slots_tr: np.ndarray,
        avail_tr: np.ndarray,
        dose_tr: np.ndarray,
        mode_tr: np.ndarray,
        line_tr: np.ndarray,
        y_tr: np.ndarray,
        mask_tr: np.ndarray,
        slots_va: np.ndarray,
        avail_va: np.ndarray,
        dose_va: np.ndarray,
        mode_va: np.ndarray,
        line_va: np.ndarray,
        y_va: np.ndarray,
        mask_va: np.ndarray,
        surv_tr: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        _set_seed(self.seed)
        params = list(self.model.parameters()) + list(self.line_ctx_emb.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.05)

        n_tr = len(slots_tr)
        best_val = float("inf")
        best_state = None
        stale = 0
        rng = np.random.default_rng(self.seed)
        use_bf16 = self.device.type == "cuda"

        s_tr_t = torch.from_numpy(slots_tr).to(self.device)
        a_tr_t = torch.from_numpy(avail_tr).to(self.device)
        d_tr_t = torch.from_numpy(dose_tr).to(self.device)
        mo_tr_t = torch.from_numpy(mode_tr).long().to(self.device)
        ln_tr_t = torch.from_numpy(line_tr).long().to(self.device)
        y_tr_t = torch.from_numpy(np.nan_to_num(y_tr, nan=0.0)).to(self.device)
        m_tr_t = torch.from_numpy((mask_tr > 0.5).astype(np.float32)).to(self.device)
        surv_tr_t = None if surv_tr is None else torch.from_numpy(surv_tr.astype(np.float32)).to(self.device)

        ep_run = 0
        for ep in range(self.epochs):
            ep_run = ep + 1
            self.model.train()
            self.line_ctx_emb.train()
            perm = rng.permutation(n_tr)
            for st in range(0, n_tr, self.batch_size):
                idx = perm[st : st + self.batch_size]
                sb = s_tr_t[idx]
                ab = a_tr_t[idx].clone()
                db = d_tr_t[idx]
                mob = mo_tr_t[idx]
                lnb = ln_tr_t[idx]
                yb = y_tr_t[idx]
                mb = m_tr_t[idx]
                B = len(idx)

                # Target-slot dropout (p=0.30) on annotated compounds (mode==0) prevents overfitting targets on C2!
                if self.target_slot_dropout > 0:
                    is_cmpd = mob == 0
                    if is_cmpd.any():
                        drop_t = (torch.rand(B, device=self.device) < self.target_slot_dropout) & is_cmpd
                        if drop_t.any():
                            ab[drop_t, 1:3] = 0.0

                is_targ = torch.ones(B, device=self.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u_s = self._get_u_s(lnb)
                    h_comp, g_comp, g_scalar, gates = self.model.encode_perturbation(sb, ab, db, mob, is_targ)
                    x0 = torch.zeros((B, 128), device=self.device, dtype=sb.dtype)
                    x_pred, curv = self.model.solve_ode_midpoint(
                        x0, mb, None, h_comp, g_comp, u_s,
                        n_steps=self.n_ode_steps, use_eb_shrink=False, return_curvature=True,
                    )
                    # Probe mid-trajectory private residual & SPD adapter to anchor shared velocity!
                    _, aux_mid = self.model.velocity(
                        0.5 * x_pred.detach(), mb, torch.full((B,), 0.5, device=self.device), None, h_comp, g_comp, u_s,
                        use_eb_shrink=False,
                    )

                # Compute losses cleanly in FP32
                xp_f = x_pred.float()
                denom = mb.sum(dim=-1).clamp(min=1.0)
                l_morph = (F.huber_loss(xp_f, yb, delta=1.5, reduction="none") * mb).sum(dim=-1) / denom
                l_mse = ((xp_f - yb).pow(2) * mb).sum(dim=-1) / denom
                loss = 0.5 * l_morph.mean() + 0.5 * l_mse.mean() + 0.01 * (curv.float() if curv is not None else 0.0)

                # Private-adapter shrinkage regularization: forces shared biological mechanics into v_shared!
                if not self.disable_calibrator:
                    reg_priv = 1e-2 * aux_mid["r_priv"].float().pow(2).mean()
                    if "alpha_cal" in aux_mid:
                        reg_priv = reg_priv + 1e-2 * (aux_mid["alpha_cal"].float() - 1.0).pow(2).mean()
                    if "U" in aux_mid:
                        reg_priv = reg_priv + 1e-2 * aux_mid["U"].float().pow(2).mean()
                    loss = loss + reg_priv

                if surv_tr_t is not None:
                    sv_b = surv_tr_t[idx]
                    sv_fin = torch.isfinite(sv_b)
                    if sv_fin.any():
                        sv_pred, _ = self.model.predict_viability(h_comp.float(), g_scalar.float(), u_s.float())
                        loss = loss + 0.35 * F.huber_loss(sv_pred[sv_fin], sv_b[sv_fin].clamp(0.05, 1.0), delta=0.1)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            sched.step()

            pred_va, _, _, _ = self.predict(slots_va, avail_va, dose_va, mode_va, line_va, mask_va)
            v_mse = _masked_mse_skill(pred_va, y_va, mask_va)["mse"]
            if v_mse < best_val - 1e-5:
                best_val = v_mse
                best_state = (
                    {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in self.line_ctx_emb.state_dict().items()},
                )
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state[0])
            self.line_ctx_emb.load_state_dict(best_state[1])

        with torch.no_grad():
            u_tr_all = self._get_u_s(ln_tr_t[: min(2048, n_tr)])
            self.model.calibrator.fit_ood_manifold(u_tr_all, ridge=0.1)
        return {"best_val_mse": float(best_val), "epochs_run": ep_run}

    @torch.no_grad()
    def predict(
        self,
        slots: np.ndarray,
        avail: np.ndarray,
        dose: np.ndarray,
        mode: np.ndarray,
        line: np.ndarray,
        mask: np.ndarray,
        use_shared_zero_shot: bool = False,
        batch_size: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (pred_128 [N, 128], gates [N, 3, 4], h_comp_flat [N, 384], surv_pred [N])."""
        self.model.eval()
        self.line_ctx_emb.eval()
        N = len(slots)
        preds = np.zeros((N, 128), dtype=np.float32)
        gates_all = np.zeros((N, 3, 4), dtype=np.float32)
        h_all = np.zeros((N, 384), dtype=np.float32)
        surv_all = np.ones((N,), dtype=np.float32)
        use_bf16 = self.device.type == "cuda"

        for st in range(0, N, batch_size):
            en = min(st + batch_size, N)
            B = en - st
            sb = torch.from_numpy(slots[st:en]).to(self.device)
            ab = torch.from_numpy(avail[st:en]).to(self.device)
            db = torch.from_numpy(dose[st:en]).to(self.device)
            mob = torch.from_numpy(mode[st:en]).long().to(self.device)
            lnb = torch.from_numpy(line[st:en]).long().to(self.device)
            mb = torch.from_numpy((mask[st:en] > 0.5).astype(np.float32)).to(self.device)
            is_targ = torch.ones(B, device=self.device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_s = self.model.calibrator.u_mean.unsqueeze(0).expand(B, -1) if use_shared_zero_shot else self._get_u_s(lnb)
                h_comp, g_comp, g_scalar, gates = self.model.encode_perturbation(sb, ab, db, mob, is_targ)
                x0 = torch.zeros((B, 128), device=self.device, dtype=sb.dtype)
                # force_pure_shared=True guarantees tau=0 (pure v_shared) on unseen lineages
                xp, _ = self.model.solve_ode_midpoint(
                    x0, mb, None, h_comp, g_comp, u_s,
                    n_steps=self.n_ode_steps,
                    use_eb_shrink=False,
                    force_pure_shared=use_shared_zero_shot,
                    return_curvature=False,
                )
                sv, _ = self.model.predict_viability(h_comp.float(), g_scalar.float(), u_s.float())

            preds[st:en] = xp.float().cpu().numpy()
            gates_all[st:en] = gates.float().cpu().numpy()
            h_all[st:en] = h_comp.float().flatten(1).cpu().numpy()
            surv_all[st:en] = sv.float().cpu().numpy()
        return preds, gates_all, h_all, surv_all


def _train_mlp_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    m_va: np.ndarray,
    device: torch.device,
    hidden: int = 384,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> MeanVarMLPResNet:
    _set_seed(seed)
    scaler = StandardScaler()
    X_tr_z = np.clip(scaler.fit_transform(X_tr), -8.0, 8.0).astype(np.float32)
    X_va_z = np.clip(scaler.transform(X_va), -8.0, 8.0).astype(np.float32)

    net = MeanVarMLPResNet(d_pert=X_tr.shape[1], d_x=y_tr.shape[1], hidden=hidden, n_blocks=3, dropout=0.15).to(device)
    net._scaler = scaler  # type: ignore[attr-defined]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    xt_t = torch.from_numpy(X_tr_z).to(device)
    yt_t = torch.from_numpy(np.nan_to_num(y_tr, nan=0.0)).to(device)
    mt_t = torch.from_numpy((m_tr > 0.5).astype(np.float32)).to(device)
    xv_t = torch.from_numpy(X_va_z).to(device)

    best_val = float("inf")
    best_sd = None
    stale = 0
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(X_tr_z))
        for st in range(0, len(X_tr_z), batch_size):
            idx = perm[st : st + batch_size]
            dm, _ = net(xt_t[idx])
            mb = mt_t[idx]
            denom = mb.sum(dim=-1).clamp(min=1.0)
            l1 = (F.huber_loss(dm, yt_t[idx], delta=1.5, reduction="none") * mb).sum(dim=-1) / denom
            l2 = ((dm - yt_t[idx]).pow(2) * mb).sum(dim=-1) / denom
            loss = 0.5 * l1.mean() + 0.5 * l2.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            pv, _ = net(xv_t)
            pv_np = pv.cpu().numpy()
        vm = _masked_mse_skill(pv_np, y_va, m_va)["mse"]
        if vm < best_val - 1e-5:
            best_val = vm
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break
    if best_sd is not None:
        net.load_state_dict(best_sd)
    return net


@torch.no_grad()
def _predict_mlp_baseline(net: MeanVarMLPResNet, X: np.ndarray, device: torch.device) -> np.ndarray:
    net.eval()
    Xz = np.clip(net._scaler.transform(X), -8.0, 8.0).astype(np.float32)  # type: ignore[attr-defined]
    out = []
    for st in range(0, len(Xz), 1024):
        dm, _ = net(torch.from_numpy(Xz[st : st + 1024]).to(device))
        out.append(dm.cpu().numpy())
    return np.vstack(out)


def _fast_mantel_spearman_test(
    A: np.ndarray,
    B: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """100x-accelerated exact Mantel Spearman rank test (pre-ranks distances once; exact dot-product permutations!)."""
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    ok = np.isfinite(na) & np.isfinite(nb) & (na > 1e-8) & (nb > 1e-8)
    A_ok, B_ok = A[ok], B[ok]
    n = len(A_ok)
    if n < 10:
        return {"mantel_spearman": float("nan"), "mantel_p": float("nan"), "n_entities": int(n)}

    da = pdist(A_ok, metric="cosine")
    db = pdist(B_ok, metric="cosine")
    ra = rankdata(da)
    rb = rankdata(db)
    ra = (ra - ra.mean()) / max(ra.std(), 1e-12)
    rb = (rb - rb.mean()) / max(rb.std(), 1e-12)
    obs_r = float(np.dot(ra, rb) / len(ra))

    M_ra = squareform(ra)
    M_rb = squareform(rb)
    denom = float(len(ra) * 2.0)  # full matrix sum counts each off-diag pair twice
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        # Exact sum_{i!=j} M_ra[perm[i], perm[j]] * M_rb[i, j] / (2 * n_pairs) == Spearman r!
        r_p = float(np.sum(M_ra[np.ix_(perm, perm)] * M_rb) / denom)
        if r_p >= obs_r:
            ge += 1
    return {
        "mantel_spearman": obs_r,
        "mantel_p": float((ge + 1) / (n_perm + 1)),
        "n_entities": int(n),
    }


def _retrieval_map_with_perm(
    emb: np.ndarray,
    labels: Sequence[str],
    min_group_size: int = 2,
    n_perm: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-circular MOA / complex retrieval mAP with exact label-permutation p-value!"""
    lbls = np.asarray([str(x) for x in labels])
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    ok = (norms[:, 0] > 1e-8) & np.isfinite(norms[:, 0])
    E = emb[ok] / np.maximum(norms[ok], 1e-8)
    L = lbls[ok]
    if len(L) < 10:
        return {"map": float("nan"), "perm_p": float("nan"), "n_queries": 0, "n_groups": 0}

    sim = E @ E.T
    np.fill_diagonal(sim, -np.inf)
    order_mat = np.argsort(-sim, axis=1)

    def _compute_map(cur_L: np.ndarray) -> Tuple[float, int, int]:
        counts: Dict[str, int] = {}
        for x in cur_L:
            counts[x] = counts.get(x, 0) + 1
        valid_groups = {k for k, v in counts.items() if v >= min_group_size}
        aps = []
        for i in range(len(cur_L)):
            li = cur_L[i]
            if li not in valid_groups:
                continue
            rel = (cur_L[order_mat[i]] == li).astype(np.float64)
            n_pos = counts[li] - 1
            if n_pos <= 0:
                continue
            pos_idx = np.flatnonzero(rel > 0.5)
            aps.append(float(np.mean(np.arange(1, len(pos_idx) + 1) / (pos_idx + 1.0))))
        return (float(np.mean(aps)) if aps else float("nan")), len(aps), len(valid_groups)

    obs_map, n_q, n_g = _compute_map(L)
    if not math.isfinite(obs_map) or n_q < 5:
        return {"map": float("nan"), "perm_p": float("nan"), "n_queries": int(n_q), "n_groups": int(n_g)}

    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        m_p, _, _ = _compute_map(rng.permutation(L))
        if m_p >= obs_map:
            ge += 1
    return {"map": obs_map, "perm_p": float((ge + 1) / (n_perm + 1)), "n_queries": int(n_q), "n_groups": int(n_g)}


def _split_cpg_by_cluster(clusters: Sequence[str], keep_mask: np.ndarray, val_frac: float = 0.10, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Split cpg0016 rows into disjoint train/val strictly by HGNC homology cluster (ZERO gene/paralog leak!)."""
    idx_all = np.flatnonzero(keep_mask)
    uniq_c = sorted({clusters[i] for i in idx_all})
    rng = np.random.default_rng(seed)
    perm_c = rng.permutation(uniq_c)
    n_va_c = max(1, int(round(val_frac * len(perm_c))))
    va_set = set(perm_c[:n_va_c].tolist())
    va_idx = np.array([i for i in idx_all if clusters[i] in va_set], dtype=int)
    tr_idx = np.array([i for i in idx_all if clusters[i] not in va_set], dtype=int)
    return tr_idx, va_idx


# =============================================================================
# TRACK 1: CELL HEALTH (54-GENE LOGO + 2x2 FACTORIAL + 3-LINE SEEN & DOUBLE-OOD LOCO)
# =============================================================================
def run_track1_cell_health(
    storage_root: Path,
    store: RawPriorStore,
    device: torch.device,
    n_seeds: int = 3,
) -> Dict[str, Any]:
    print("\n================ TRACK 1: CELL HEALTH (54-Gene LOGO + Fair Transfer + 3-Line Seen & Double-OOD LOCO) ================")
    t_dir = storage_root / "tier2_harmonized_128d"
    ch_df = pd.read_parquet(t_dir / "cell_health_128d.parquet")
    cpg_crispr = pd.read_parquet(t_dir / "cpg0016_crispr_128d.parquet")
    cpg_orf = pd.read_parquet(t_dir / "cpg0016_orf_128d.parquet")

    # Perturbed sgRNA-level rows (324 profiles = 54 genes x 2 sgRNAs x 3 cell lines; entity-clustered by homology cluster!)
    ch_pert = ch_df[(~ch_df["is_control"]) & (ch_df["gene_symbol"].notna())].copy().reset_index(drop=True)
    meta_ignore = {"Metadata_profile_id", "Metadata_pert_name", "cell_line", "raw_gene", "gene_symbol", "is_control", "split", "dev_cv_fold", "modality", "cohort"}
    ep_cols = [c for c in ch_pert.columns if c not in meta_ignore and not c.startswith("x_") and not c.startswith("m_")]
    Y_ep = ch_pert[ep_cols].to_numpy(dtype=np.float32)
    M_ep = np.isfinite(Y_ep).astype(np.float32)
    X_ch_128, M_ch_128 = extract_128d_arrays(ch_pert)

    sp_g = pd.read_parquet(storage_root / "manifests/splits/split_genes_hgnc_homol30_v2.parquet")
    g_to_cluster = dict(zip(sp_g["symbol"].str.upper(), sp_g["homology_cluster_id"].astype(str)))

    ch_pert["cluster_id"] = ch_pert["gene_symbol"].map(lambda s: g_to_cluster.get(str(s).upper(), str(s)))
    uniq_clusters = sorted(ch_pert["cluster_id"].unique().tolist())
    clust_to_fold = {c: i % 5 for i, c in enumerate(uniq_clusters)}
    ch_pert["logo_fold"] = ch_pert["cluster_id"].map(clust_to_fold)
    line_names = ["A549", "ES2", "HCC44"]
    line_to_oh = {ln: i for i, ln in enumerate(line_names)}
    line_idx_ch = ch_pert["cell_line"].map(line_to_oh).to_numpy()
    line_oh_all = np.eye(3, dtype=np.float32)[line_idx_ch]

    print(f"  Cell Health sgRNA rows={len(ch_pert)}, unique_genes={ch_pert['gene_symbol'].nunique()}, homology_clusters={len(uniq_clusters)}, endpoints={len(ep_cols)}")

    X_cr, M_cr = extract_128d_arrays(cpg_crispr)
    X_or, M_or = extract_128d_arrays(cpg_orf)
    cpg_all_genes = cpg_crispr["gene_symbol"].tolist() + cpg_orf["gene_symbol"].tolist()
    cpg_all_clusters = [g_to_cluster.get(str(g).upper(), str(g)) for g in cpg_all_genes]
    cpg_all_X = np.vstack([X_cr, X_or])
    cpg_all_M = np.vstack([M_cr, M_or])
    cpg_all_mode = np.concatenate([np.ones(len(cpg_crispr), dtype=np.int64), np.full(len(cpg_orf), 2, dtype=np.int64)])
    obs120 = np.arange(120)

    results: Dict[str, Any] = {
        "n_rows": len(ch_pert),
        "n_genes": int(ch_pert["gene_symbol"].nunique()),
        "n_homology_clusters": len(uniq_clusters),
        "n_endpoints": len(ep_cols),
        "factorial_2x2_logo": {},
        "double_ood_loco_3line": {},
        "seen_gene_loco_3line": {},
    }

    # Buffers for Double-OOD LOCO [Unseen Gene Homology Cluster x Unseen Cell Line] (collected during modern LOGO!)
    dbl_oof_b3 = np.zeros_like(Y_ep)
    dbl_oof_b3_tr = np.zeros_like(Y_ep)
    dbl_oof_mf = np.zeros_like(Y_ep)
    dbl_oof_u2os_128 = np.zeros((len(ch_pert), 120), dtype=np.float32)

    # ---- PART 1A: 5-Fold Homology-Clustered LOGO + TRUE 2x2 Factorial + Fair Transfer Baselines! ----
    for enc_mode in ("legacy", "modern"):
        oof_ridge = np.zeros_like(Y_ep)
        oof_gbdt = np.zeros_like(Y_ep)
        oof_mlp = np.zeros_like(Y_ep)
        oof_b3_transfer = np.zeros_like(Y_ep)
        oof_b5_transfer = np.zeros_like(Y_ep)
        oof_mf_transfer = np.zeros_like(Y_ep)
        oof_linemean_ref = np.zeros_like(Y_ep)

        for fold in range(5):
            te_mask = (ch_pert["logo_fold"] == fold).to_numpy()
            tr_mask = ~te_mask
            heldout_clusters = set(ch_pert.loc[te_mask, "cluster_id"].tolist())
            heldout_genes = set(ch_pert.loc[te_mask, "gene_symbol"].tolist())

            # Train-fold cell-line mean reference (exact baseline parity with old manuscript!)
            for li in range(3):
                tr_li = tr_mask & (line_idx_ch == li)
                te_li = te_mask & (line_idx_ch == li)
                lm = np.nanmean(Y_ep[tr_li], axis=0)
                lm = np.where(np.isfinite(lm), lm, 0.0)
                oof_linemean_ref[te_li] = lm[None, :]

            # STRICT ZERO-LEAKAGE: exclude ALL held-out gene homology clusters from projector & cpg0016!
            cpg_keep_tr = np.array([c not in heldout_clusters for c in cpg_all_clusters], dtype=bool)
            tr_gene_syms = sorted(
                set(ch_pert.loc[tr_mask, "gene_symbol"].tolist())
                | {g for g, ok in zip(cpg_all_genes, cpg_keep_tr) if ok}
            )
            assert len(set(tr_gene_syms) & heldout_genes) == 0, "LEAKAGE: held-out Cell Health gene in train symbols!"

            proj = FoldIsolatedSlotProjector(d_slot=256, encoder_mode=enc_mode, seed=42 + fold).fit_on_train_entities(
                store, train_gene_symbols=tr_gene_syms
            )
            slots_ch, avail_ch = proj.encode_genes(store, ch_pert["gene_symbol"].tolist())
            X_flat = _slots_to_flat_matrix(slots_ch, avail_ch, cell_line_onehot=line_oh_all)
            X_flat_noline = _slots_to_flat_matrix(slots_ch, avail_ch)
            y_tr_imp = np.where(M_ep[tr_mask] > 0.5, Y_ep[tr_mask], 0.0)

            # 1) Direct Cell Health baselines (B3 Ridge, B4 HistGBDT, B5 MLP-ResNet)
            oof_ridge[te_mask] = RidgeMeanShiftBaseline().fit(X_flat[tr_mask], y_tr_imp).predict_shift(X_flat[te_mask])
            oof_gbdt[te_mask] = HistGBDTMeanShiftBaseline(max_iter=60, max_depth=4, learning_rate=0.06, seed=42 + fold).fit(
                X_flat[tr_mask], y_tr_imp
            ).predict_shift(X_flat[te_mask])

            tr_idx = np.flatnonzero(tr_mask)
            tr_clusts = sorted(ch_pert.iloc[tr_idx]["cluster_id"].unique().tolist())
            va_c_set = set(tr_clusts[::5])
            sub_va = np.array([c in va_c_set for c in ch_pert.iloc[tr_idx]["cluster_id"]], dtype=bool)
            sub_tr = ~sub_va
            mlp_preds = []
            for sd in range(n_seeds):
                net = _train_mlp_baseline(
                    X_flat[tr_idx[sub_tr]], Y_ep[tr_idx[sub_tr]], M_ep[tr_idx[sub_tr]],
                    X_flat[tr_idx[sub_va]], Y_ep[tr_idx[sub_va]], M_ep[tr_idx[sub_va]],
                    device=device, hidden=256, epochs=35, batch_size=64, lr=1e-3, seed=100 * fold + sd,
                )
                mlp_preds.append(_predict_mlp_baseline(net, X_flat[te_mask], device))
            oof_mlp[te_mask] = np.mean(mlp_preds, axis=0)

            # 2) APPLE-TO-APPLE cpg0016 (U2OS 20k CRISPR+ORF) Transfer for B3_Transfer, B5_Transfer, AND TRUE MorphoFlow-Pre (BOTH legacy & modern!)
            cpg_tr_i, cpg_va_i = _split_cpg_by_cluster(cpg_all_clusters, cpg_keep_tr, val_frac=0.10, seed=42 + fold)
            s_cpg, a_cpg = proj.encode_genes(store, cpg_all_genes)
            d_cpg = np.full(len(cpg_all_genes), np.nan, dtype=np.float32)
            ln_cpg = np.zeros(len(cpg_all_genes), dtype=np.int64)  # U2OS = 0

            # Fair B3_cpg_Transfer & B5_cpg_Transfer (same 20k cpg0016 pretraining data!)
            X_cpg_flat = _slots_to_flat_matrix(s_cpg, a_cpg, mode_id=cpg_all_mode)
            X_ch_as_cpg = _slots_to_flat_matrix(slots_ch, avail_ch, mode_id=np.ones(len(ch_pert), dtype=np.int64))
            b3_cpg = RidgeMeanShiftBaseline().fit(X_cpg_flat[cpg_tr_i], np.nan_to_num(cpg_all_X[cpg_tr_i][:, obs120], nan=0.0))
            p_b3_morph_ch = b3_cpg.predict_shift(X_ch_as_cpg)
            X_b3tr = np.hstack([p_b3_morph_ch, X_flat]).astype(np.float32)
            oof_b3_transfer[te_mask] = RidgeMeanShiftBaseline().fit(X_b3tr[tr_mask], y_tr_imp).predict_shift(X_b3tr[te_mask])

            b5_cpg = _train_mlp_baseline(
                X_cpg_flat[cpg_tr_i], cpg_all_X[cpg_tr_i][:, obs120], cpg_all_M[cpg_tr_i][:, obs120],
                X_cpg_flat[cpg_va_i], cpg_all_X[cpg_va_i][:, obs120], cpg_all_M[cpg_va_i][:, obs120],
                device=device, hidden=384, epochs=22, batch_size=256, seed=300 * fold,
            )
            p_b5_morph_ch = _predict_mlp_baseline(b5_cpg, X_ch_as_cpg, device)
            X_b5tr = np.hstack([p_b5_morph_ch, X_flat]).astype(np.float32)
            oof_b5_transfer[te_mask] = RidgeMeanShiftBaseline().fit(X_b5tr[tr_mask], y_tr_imp).predict_shift(X_b5tr[te_mask])

            # TRUE MorphoFlow-Pre Transfer (runs genuinely for BOTH legacy AND modern!)
            m_obs120 = np.zeros((len(ch_pert), 128), dtype=np.float32)
            m_obs120[:, :120] = 1.0  # STRICTLY keep 120..127 (CellHealth & Lyso) masked 0!
            d_ch = np.full(len(ch_pert), np.nan, dtype=np.float32)
            mo_ch = np.ones(len(ch_pert), dtype=np.int64)
            ln_ch = np.zeros(len(ch_pert), dtype=np.int64)

            mf_preds, mf_morphs, mf_hcomps = [], [], []
            n_s_mf = n_seeds if enc_mode == "modern" else 1
            for sd in range(n_s_mf):
                trainer = Tier2MorphoFlowTrainer(
                    device=device, n_ode_steps=4, lr=1e-3, batch_size=256, epochs=22, patience=5, seed=200 * fold + sd
                )
                trainer.fit(
                    s_cpg[cpg_tr_i], a_cpg[cpg_tr_i], d_cpg[cpg_tr_i], cpg_all_mode[cpg_tr_i], ln_cpg[cpg_tr_i],
                    cpg_all_X[cpg_tr_i], cpg_all_M[cpg_tr_i],
                    s_cpg[cpg_va_i], a_cpg[cpg_va_i], d_cpg[cpg_va_i], cpg_all_mode[cpg_va_i], ln_cpg[cpg_va_i],
                    cpg_all_X[cpg_va_i], cpg_all_M[cpg_va_i],
                )
                pm, _, hc, _ = trainer.predict(slots_ch, avail_ch, d_ch, mo_ch, ln_ch, m_obs120, use_shared_zero_shot=True)
                mf_morphs.append(pm[:, :120])
                mf_hcomps.append(hc)
                X_mf_feat = np.hstack([pm[:, :120], hc, X_flat]).astype(np.float32)
                mf_preds.append(RidgeMeanShiftBaseline().fit(X_mf_feat[tr_mask], y_tr_imp).predict_shift(X_mf_feat[te_mask]))
            oof_mf_transfer[te_mask] = np.mean(mf_preds, axis=0)

            # Collect STRICT Double-OOD LOCO [Unseen Gene Cluster x Unseen Cell Line] inside modern fold (zero extra training!)
            if enc_mode == "modern":
                mean_mf_morph = np.mean(mf_morphs, axis=0)
                mean_mf_hc = np.mean(mf_hcomps, axis=0)
                dbl_oof_u2os_128[te_mask] = mean_mf_morph[te_mask]
                X_b3tr_nl = np.hstack([p_b3_morph_ch, X_flat_noline]).astype(np.float32)
                X_mf_nl = np.hstack([mean_mf_morph, mean_mf_hc, X_flat_noline]).astype(np.float32)
                for li in range(3):
                    tr_dbl = tr_mask & (line_idx_ch != li)
                    te_dbl = te_mask & (line_idx_ch == li)
                    y_tr_dbl = np.where(M_ep[tr_dbl] > 0.5, Y_ep[tr_dbl], 0.0)
                    dbl_oof_b3[te_dbl] = RidgeMeanShiftBaseline().fit(X_flat_noline[tr_dbl], y_tr_dbl).predict_shift(X_flat_noline[te_dbl])
                    dbl_oof_b3_tr[te_dbl] = RidgeMeanShiftBaseline().fit(X_b3tr_nl[tr_dbl], y_tr_dbl).predict_shift(X_b3tr_nl[te_dbl])
                    dbl_oof_mf[te_dbl] = RidgeMeanShiftBaseline().fit(X_mf_nl[tr_dbl], y_tr_dbl).predict_shift(X_mf_nl[te_dbl])

        ents = ch_pert["cluster_id"].tolist()
        block = {
            "B3_Ridge": _entity_bootstrap_mse_skill(oof_ridge, Y_ep, ents, M_ep),
            "B3_Ridge_vs_LineMean": _entity_bootstrap_mse_skill(oof_ridge, Y_ep, ents, M_ep, y_ref=oof_linemean_ref),
            "B4_HistGBDT": _entity_bootstrap_mse_skill(oof_gbdt, Y_ep, ents, M_ep),
            "B5_MLPResNet": _entity_bootstrap_mse_skill(oof_mlp, Y_ep, ents, M_ep),
            "B3_cpg_Transfer": _entity_bootstrap_mse_skill(oof_b3_transfer, Y_ep, ents, M_ep),
            "B5_cpg_Transfer": _entity_bootstrap_mse_skill(oof_b5_transfer, Y_ep, ents, M_ep),
            "MorphoFlow_Pre_Transfer": _entity_bootstrap_mse_skill(oof_mf_transfer, Y_ep, ents, M_ep),
            "MorphoFlow_Pre_Transfer_vs_LineMean": _entity_bootstrap_mse_skill(oof_mf_transfer, Y_ep, ents, M_ep, y_ref=oof_linemean_ref),
            "paired_MF_vs_Ridge": _entity_bootstrap_paired_diff(oof_mf_transfer, oof_ridge, Y_ep, ents, M_ep),
            "paired_MF_vs_B3Transfer": _entity_bootstrap_paired_diff(oof_mf_transfer, oof_b3_transfer, Y_ep, ents, M_ep),
            "paired_MF_vs_B5Transfer": _entity_bootstrap_paired_diff(oof_mf_transfer, oof_b5_transfer, Y_ep, ents, M_ep),
        }
        results["factorial_2x2_logo"][enc_mode] = block
        print(
            f"  [LOGO enc={enc_mode:6s}] B3={block['B3_Ridge']['mse_skill']:.4f} | B4={block['B4_HistGBDT']['mse_skill']:.4f} | "
            f"B5={block['B5_MLPResNet']['mse_skill']:.4f} | B3_Tr={block['B3_cpg_Transfer']['mse_skill']:.4f} | "
            f"B5_Tr={block['B5_cpg_Transfer']['mse_skill']:.4f} | MF-Pre={block['MorphoFlow_Pre_Transfer']['mse_skill']:.4f} "
            f"(95%CI [{block['MorphoFlow_Pre_Transfer']['ci95_lo']:.4f}, {block['MorphoFlow_Pre_Transfer']['ci95_hi']:.4f}], vsLineMean={block['MorphoFlow_Pre_Transfer_vs_LineMean']['mse_skill']:.4f})"
        )

    # Summarize Strict Double-OOD LOCO [Unseen Gene Cluster x Unseen Cell Line] per held-out cell line!
    for li, ln in enumerate(line_names):
        m_ln = line_idx_ch == li
        ents_l = ch_pert.loc[m_ln, "cluster_id"].tolist()
        d_res = {
            "B3_NoTransfer_70ep": _entity_bootstrap_mse_skill(dbl_oof_b3[m_ln], Y_ep[m_ln], ents_l, M_ep[m_ln]),
            "B3_cpgTransfer_70ep": _entity_bootstrap_mse_skill(dbl_oof_b3_tr[m_ln], Y_ep[m_ln], ents_l, M_ep[m_ln]),
            "MorphoFlow_Pre_70ep": _entity_bootstrap_mse_skill(dbl_oof_mf[m_ln], Y_ep[m_ln], ents_l, M_ep[m_ln]),
            "paired_MF_vs_B3": _entity_bootstrap_paired_diff(dbl_oof_mf[m_ln], dbl_oof_b3[m_ln], Y_ep[m_ln], ents_l, M_ep[m_ln]),
            "paired_MF_vs_B3Transfer": _entity_bootstrap_paired_diff(dbl_oof_mf[m_ln], dbl_oof_b3_tr[m_ln], Y_ep[m_ln], ents_l, M_ep[m_ln]),
            "DoubleOOD_U2OS_to_Line_128D_Morph": _entity_bootstrap_mse_skill(dbl_oof_u2os_128[m_ln], X_ch_128[m_ln, :120], ents_l, M_ch_128[m_ln, :120]),
        }
        results["double_ood_loco_3line"][ln] = d_res
        print(
            f"  [Double-OOD LOCO held-out={ln:5s}] B3={d_res['B3_NoTransfer_70ep']['mse_skill']:.4f} | B3_Tr={d_res['B3_cpgTransfer_70ep']['mse_skill']:.4f} | "
            f"MF-Pre={d_res['MorphoFlow_Pre_70ep']['mse_skill']:.4f} (vsB3 p={d_res['paired_MF_vs_B3']['boot_p_one_sided']:.4f}) | "
            f"DoubleOOD 128D={d_res['DoubleOOD_U2OS_to_Line_128D_Morph']['mse_skill']:.4f}"
        )

    return results


# =============================================================================
# TRACKS 2, 3, 4, & 5: CPG0016 + LINCS A549 + RXRX3 HUVEC + CONFORMAL + PHASE-4 CKPTS!
# =============================================================================
def run_tracks2345_unified(
    storage_root: Path,
    store: RawPriorStore,
    device: torch.device,
    ckpt_dir: Path,
    n_ensemble: int = 5,
    epochs: int = 28,
) -> Dict[str, Any]:
    print("\n================ TRACKS 2-5: CPG0016 + LINCS A549 + RXRX3 HUVEC + 5-ENSEMBLE CONFORMAL ================")
    t_dir = storage_root / "tier2_harmonized_128d"
    df_cr = pd.read_parquet(t_dir / "cpg0016_crispr_128d.parquet")
    df_or = pd.read_parquet(t_dir / "cpg0016_orf_128d.parquet")
    df_cm = pd.read_parquet(t_dir / "cpg0016_compound_128d.parquet")
    df_lc = pd.read_parquet(t_dir / "lincs_a549_128d.parquet")
    df_ch = pd.read_parquet(t_dir / "cell_health_128d.parquet")
    df_rx_cr = pd.read_parquet(t_dir / "rxrx3_huvec_crispr_128d.parquet")
    df_rx_cm = pd.read_parquet(t_dir / "rxrx3_huvec_compound_128d.parquet")
    df_rx_cr_op = pd.read_parquet(t_dir / "rxrx3_huvec_crispr_openphenom.parquet")
    df_rx_cm_op = pd.read_parquet(t_dir / "rxrx3_huvec_compound_openphenom.parquet")

    # Startup schema assertions (fail-fast before 10 min of GPU training!)
    assert "go_cc_mitochondrion" in store.gene_go_flag_names, f"Missing go_cc_mitochondrion in {store.gene_go_flag_names}"
    dna_flag_col = "go_chromatin_dna_repair" if "go_chromatin_dna_repair" in store.gene_go_flag_names else "go_cc_chromatin_dna_repair"
    assert dna_flag_col in store.gene_go_flag_names, f"Missing chromatin/DNA flag in {store.gene_go_flag_names}"
    go_flag_idx_mito = store.gene_go_flag_names.index("go_cc_mitochondrion")
    go_flag_idx_dna = store.gene_go_flag_names.index(dna_flag_col)

    # Fit FoldIsolatedSlotProjector STRICTLY on U2OS cpg0016 split=='train' entities ONLY (100% pure U2OS zero-shot!)
    tr_genes = sorted(set(df_cr.loc[df_cr["split"] == "train", "gene_symbol"].tolist()) | set(df_or.loc[df_or["split"] == "train", "gene_symbol"].tolist()))
    tr_cmpds = sorted(set(df_cm.loc[df_cm["split"] == "train", "inchikey_14"].tolist()))
    te_genes_check = set(df_cr.loc[df_cr["split"] == "test", "gene_symbol"].tolist())
    te_cmpds_check = set(df_cm.loc[df_cm["split"] == "test", "inchikey_14"].tolist())
    assert len(set(tr_genes) & te_genes_check) == 0 and len(set(tr_cmpds) & te_cmpds_check) == 0, "TRAIN/TEST LEAKAGE!"

    print(f"  Fitting fold-isolated 4-slot projector strictly on U2OS train ({len(tr_genes)} genes, {len(tr_cmpds)} compounds) ...")
    proj_mod = FoldIsolatedSlotProjector(d_slot=256, encoder_mode="modern", seed=42).fit_on_train_entities(
        store, train_gene_symbols=tr_genes, train_compound_iks=tr_cmpds
    )
    proj_leg = FoldIsolatedSlotProjector(d_slot=256, encoder_mode="legacy", seed=42).fit_on_train_entities(
        store, train_gene_symbols=tr_genes, train_compound_iks=tr_cmpds
    )

    # Save train-only projector atomically for Phase 4!
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_pj = ckpt_dir / f".proj_mod_train_only.joblib.tmp.{os.getpid()}"
    joblib.dump(proj_mod, tmp_pj)
    os.replace(tmp_pj, ckpt_dir / "proj_mod_train_only.joblib")

    def _pack_gene_cohort(df: pd.DataFrame, proj: FoldIsolatedSlotProjector, mode_val: int, line_idx: int) -> Dict[str, np.ndarray]:
        slots, avail = proj.encode_genes(store, df["gene_symbol"].tolist())
        X, M = extract_128d_arrays(df)
        return {
            "slots": slots, "avail": avail,
            "dose": np.full(len(df), np.nan, dtype=np.float32),
            "mode": np.full(len(df), mode_val, dtype=np.int64),
            "line": np.full(len(df), line_idx, dtype=np.int64),
            "X": X, "M": M,
            "split": df["split"].to_numpy(),
            "entity": df["gene_symbol"].to_numpy(),
        }

    def _pack_cmpd_cohort(
        df: pd.DataFrame,
        proj: FoldIsolatedSlotProjector,
        line_idx: int,
        force_mask_all_targets: bool = False,
        mask_c2: bool = True,
    ) -> Dict[str, np.ndarray]:
        if force_mask_all_targets:
            t_flags = np.ones(len(df), dtype=bool)
        elif mask_c2 and ("is_c2_target_disjoint" in df.columns):
            t_flags = df["is_c2_target_disjoint"].to_numpy(dtype=bool)
        else:
            t_flags = np.zeros(len(df), dtype=bool)
        slots, avail = proj.encode_compounds(store, df["inchikey_14"].tolist(), mask_targets_flags=t_flags)
        X, M = extract_128d_arrays(df)
        doses = df["dose_uM"].to_numpy(dtype=np.float32) if "dose_uM" in df.columns else np.full(len(df), 10.0, dtype=np.float32)
        return {
            "slots": slots, "avail": avail, "dose": doses,
            "mode": np.zeros(len(df), dtype=np.int64),
            "line": np.full(len(df), line_idx, dtype=np.int64),
            "X": X, "M": M,
            "split": df["split"].to_numpy(),
            "entity": df["inchikey_14"].to_numpy(),
            "is_c2": df["is_c2_target_disjoint"].to_numpy(dtype=bool) if "is_c2_target_disjoint" in df.columns else np.zeros(len(df), dtype=bool),
        }

    is_ctrl_lc = df_lc["is_control"] if "is_control" in df_lc.columns else (df_lc["dose_uM"] <= 0)
    df_lc_pert = df_lc[~is_ctrl_lc].copy().reset_index(drop=True)

    d_cr = _pack_gene_cohort(df_cr, proj_mod, mode_val=1, line_idx=0)
    d_or = _pack_gene_cohort(df_or, proj_mod, mode_val=2, line_idx=0)
    d_cm = _pack_cmpd_cohort(df_cm, proj_mod, line_idx=0, force_mask_all_targets=False, mask_c2=True)
    d_cm_struct_only = _pack_cmpd_cohort(df_cm, proj_mod, line_idx=0, force_mask_all_targets=True)
    d_lc = _pack_cmpd_cohort(df_lc_pert, proj_mod, line_idx=1, force_mask_all_targets=False, mask_c2=True)
    d_lc_struct_only = _pack_cmpd_cohort(df_lc_pert, proj_mod, line_idx=1, force_mask_all_targets=True)
    d_rx_cr = _pack_gene_cohort(df_rx_cr, proj_mod, mode_val=1, line_idx=4)

    rx_cm_in_store = df_rx_cm[df_rx_cm["inchikey_14"].isin(store.cmpd_ik_to_idx)].copy().reset_index(drop=True)
    d_rx_cm_struct = _pack_cmpd_cohort(rx_cm_in_store, proj_mod, line_idx=4, force_mask_all_targets=True)

    # =========================================================================
    # TRACK 2: CPG0016 LARGE-SCALE + STRICT 50/50 VAL SPLIT (EARLY-STOP vs CONFORMAL CAL!)
    # =========================================================================
    print("\n--- Track 2: cpg0016 U2OS Large-Scale Zero-Shot (C1/C2/C3 + Matched 5-Ensemble + Gate 3.2) ---")

    def _split_val_es_cal(packs: List[Dict[str, np.ndarray]], cap_last: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Deterministic entity-hash 50/50 split of val into disjoint early-stopping vs Split Conformal calibration!"""
        es_d: Dict[str, List[np.ndarray]] = {k: [] for k in ("slots", "avail", "dose", "mode", "line", "X", "M", "entity")}
        cal_d: Dict[str, List[np.ndarray]] = {k: [] for k in ("slots", "avail", "dose", "mode", "line", "X", "M", "entity")}
        rng_s = np.random.default_rng(42)
        for pi, pk in enumerate(packs):
            idx = np.flatnonzero(pk["split"] == "val")
            if cap_last is not None and pi == len(packs) - 1 and len(idx) > cap_last:
                idx = np.sort(rng_s.choice(idx, size=cap_last, replace=False))
            es_i, cal_i = [], []
            for i in idx:
                h = int(hashlib.md5(str(pk["entity"][i]).encode()).hexdigest()[:8], 16)
                (es_i if (h % 2 == 0) else cal_i).append(i)
            for k in es_d:
                es_d[k].append(pk[k][np.asarray(es_i, dtype=int)])
                cal_d[k].append(pk[k][np.asarray(cal_i, dtype=int)])
        es_out = {k: np.concatenate(v, axis=0) for k, v in es_d.items()}
        cal_out = {k: np.concatenate(v, axis=0) for k, v in cal_d.items()}
        assert len(set(es_out["entity"].tolist()) & set(cal_out["entity"].tolist())) == 0, "ES/CAL ENTITY LEAKAGE!"
        return es_out, cal_out

    def _concat_split(packs: List[Dict[str, np.ndarray]], split_name: str, cap_last: Optional[int] = None) -> Dict[str, np.ndarray]:
        out: Dict[str, List[np.ndarray]] = {k: [] for k in ("slots", "avail", "dose", "mode", "line", "X", "M", "entity")}
        rng_s = np.random.default_rng(42)
        for pi, pk in enumerate(packs):
            idx = np.flatnonzero(pk["split"] == split_name)
            if cap_last is not None and pi == len(packs) - 1 and len(idx) > cap_last:
                idx = np.sort(rng_s.choice(idx, size=cap_last, replace=False))
            for k in out:
                out[k].append(pk[k][idx])
        return {k: np.concatenate(v, axis=0) for k, v in out.items()}

    u2os_tr = _concat_split([d_cr, d_or, d_cm], "train", cap_last=45000)
    u2os_es, u2os_cal = _split_val_es_cal([d_cr, d_or, d_cm], cap_last=10000)
    print(f"  [Split Parity] u2os_tr={len(u2os_tr['X'])}, u2os_es={len(u2os_es['X'])}, u2os_cal={len(u2os_cal['X'])} (0 entity overlap!)")

    # 1. Train & persist 5-Member U2OS MorphoFlow-Pre Deep Ensemble (strictly U2OS-only for clean LOCO!)
    ens_trainers: List[Tier2MorphoFlowTrainer] = []
    for m_idx in range(n_ensemble):
        t0 = time.time()
        tr_m = Tier2MorphoFlowTrainer(
            device=device, use_flat_fusion=False, n_ode_steps=4, lr=1e-3, batch_size=512, epochs=epochs, patience=5, seed=100 + m_idx
        )
        hist = tr_m.fit(
            u2os_tr["slots"], u2os_tr["avail"], u2os_tr["dose"], u2os_tr["mode"], u2os_tr["line"], u2os_tr["X"], u2os_tr["M"],
            u2os_es["slots"], u2os_es["avail"], u2os_es["dose"], u2os_es["mode"], u2os_es["line"], u2os_es["X"], u2os_es["M"],
        )
        ens_trainers.append(tr_m)
        _atomic_save_pt(ckpt_dir / "u2os_5ens" / f"member_{m_idx}.pt", tr_m.export_checkpoint())
        print(f"  [U2OS MorphoFlow-Pre 5-Ens {m_idx+1}/{n_ensemble}] best_es_mse={hist['best_val_mse']:.4f} ({hist['epochs_run']} ep, {time.time()-t0:.1f}s)")

    # 2. Gate 3.2 Ablation: Flat Fusion MorphoFlow-Pre (matched seed=100)
    tr_flat = Tier2MorphoFlowTrainer(
        device=device, use_flat_fusion=True, n_ode_steps=4, lr=1e-3, batch_size=512, epochs=epochs, patience=5, seed=100
    )
    tr_flat.fit(
        u2os_tr["slots"], u2os_tr["avail"], u2os_tr["dose"], u2os_tr["mode"], u2os_tr["line"], u2os_tr["X"], u2os_tr["M"],
        u2os_es["slots"], u2os_es["avail"], u2os_es["dose"], u2os_es["mode"], u2os_es["line"], u2os_es["X"], u2os_es["M"],
    )

    # 3. Matched Apple-to-Apple B3 (RidgeCV) & 5-Member B5 (MLP-ResNet 5-Ens!) on IDENTICAL u2os_tr!
    obs120 = np.arange(120)
    X_flat_tr = _slots_to_flat_matrix(u2os_tr["slots"], u2os_tr["avail"], u2os_tr["dose"], u2os_tr["mode"])
    X_flat_es = _slots_to_flat_matrix(u2os_es["slots"], u2os_es["avail"], u2os_es["dose"], u2os_es["mode"])
    b3_u2os = RidgeMeanShiftBaseline().fit(X_flat_tr, np.nan_to_num(u2os_tr["X"][:, obs120], nan=0.0))
    b5_ens: List[MeanVarMLPResNet] = []
    for m_idx in range(n_ensemble):
        b5_ens.append(
            _train_mlp_baseline(
                X_flat_tr, u2os_tr["X"][:, obs120], u2os_tr["M"][:, obs120],
                X_flat_es, u2os_es["X"][:, obs120], u2os_es["M"][:, obs120],
                device=device, hidden=384, epochs=epochs, batch_size=512, seed=100 + m_idx,
            )
        )

    # 4. Legacy-Encoder B3 & MorphoFlow-Pre for clean 2x2 factorial scaling on U2OS!
    d_cr_leg = _pack_gene_cohort(df_cr, proj_leg, mode_val=1, line_idx=0)
    d_or_leg = _pack_gene_cohort(df_or, proj_leg, mode_val=2, line_idx=0)
    d_cm_leg = _pack_cmpd_cohort(df_cm, proj_leg, line_idx=0, force_mask_all_targets=True)
    u2os_tr_leg = _concat_split([d_cr_leg, d_or_leg, d_cm_leg], "train", cap_last=45000)
    u2os_es_leg, _ = _split_val_es_cal([d_cr_leg, d_or_leg, d_cm_leg], cap_last=10000)
    b3_u2os_leg = RidgeMeanShiftBaseline().fit(
        _slots_to_flat_matrix(u2os_tr_leg["slots"], u2os_tr_leg["avail"], u2os_tr_leg["dose"], u2os_tr_leg["mode"]),
        np.nan_to_num(u2os_tr_leg["X"][:, obs120], nan=0.0),
    )
    tr_leg = Tier2MorphoFlowTrainer(
        device=device, use_flat_fusion=False, n_ode_steps=4, lr=1e-3, batch_size=512, epochs=epochs, patience=5, seed=100
    )
    tr_leg.fit(
        u2os_tr_leg["slots"], u2os_tr_leg["avail"], u2os_tr_leg["dose"], u2os_tr_leg["mode"], u2os_tr_leg["line"], u2os_tr_leg["X"], u2os_tr_leg["M"],
        u2os_es_leg["slots"], u2os_es_leg["avail"], u2os_es_leg["dose"], u2os_es_leg["mode"], u2os_es_leg["line"], u2os_es_leg["X"], u2os_es_leg["M"],
    )

    def _eval_u2os_pack(pk: Dict[str, np.ndarray], pk_leg: Dict[str, np.ndarray], idx: np.ndarray, label: str) -> Dict[str, Any]:
        ens_preds, ens_gates = [], []
        for tr_m in ens_trainers:
            pm, gm, _, _ = tr_m.predict(pk["slots"][idx], pk["avail"][idx], pk["dose"][idx], pk["mode"][idx], pk["line"][idx], pk["M"][idx])
            ens_preds.append(pm[:, obs120])
            ens_gates.append(gm)
        p_mf_ens = np.mean(ens_preds, axis=0)
        p_mf_std = np.std(ens_preds, axis=0)
        p_mf_single = ens_preds[0]
        p_flat, _, _, _ = tr_flat.predict(pk["slots"][idx], pk["avail"][idx], pk["dose"][idx], pk["mode"][idx], pk["line"][idx], pk["M"][idx])
        p_flat = p_flat[:, obs120]
        p_leg, _, _, _ = tr_leg.predict(pk_leg["slots"][idx], pk_leg["avail"][idx], pk_leg["dose"][idx], pk_leg["mode"][idx], pk_leg["line"][idx], pk_leg["M"][idx])
        p_leg = p_leg[:, obs120]

        Xf_te = _slots_to_flat_matrix(pk["slots"][idx], pk["avail"][idx], pk["dose"][idx], pk["mode"][idx])
        Xf_te_leg = _slots_to_flat_matrix(pk_leg["slots"][idx], pk_leg["avail"][idx], pk_leg["dose"][idx], pk_leg["mode"][idx])
        p_b3 = b3_u2os.predict_shift(Xf_te)
        p_b3_leg = b3_u2os_leg.predict_shift(Xf_te_leg)
        b5_all_p = [_predict_mlp_baseline(b5m, Xf_te, device) for b5m in b5_ens]
        p_b5_single = b5_all_p[0]
        p_b5_ens = np.mean(b5_all_p, axis=0)
        p_late_ens = 0.5 * (p_b3 + p_b5_single)

        Y_t = pk["X"][idx][:, obs120]
        M_t = pk["M"][idx][:, obs120]
        ents = pk["entity"][idx]
        res = {
            "n_rows": int(len(idx)),
            "B3_Ridge_Legacy": _entity_bootstrap_mse_skill(p_b3_leg, Y_t, ents, M_t, n_boot=1000),
            "B3_Ridge_Modern": _entity_bootstrap_mse_skill(p_b3, Y_t, ents, M_t, n_boot=1000),
            "B5_MLP_Single": _entity_bootstrap_mse_skill(p_b5_single, Y_t, ents, M_t, n_boot=1000),
            "B5_MLP_5Ens": _entity_bootstrap_mse_skill(p_b5_ens, Y_t, ents, M_t, n_boot=1000),
            "LateEnsemble_B3B5": _entity_bootstrap_mse_skill(p_late_ens, Y_t, ents, M_t, n_boot=1000),
            "MorphoFlow_LegacyEnc": _entity_bootstrap_mse_skill(p_leg, Y_t, ents, M_t, n_boot=1000),
            "MorphoFlow_FlatFusion": _entity_bootstrap_mse_skill(p_flat, Y_t, ents, M_t, n_boot=1000),
            "MorphoFlow_Gated_Single": _entity_bootstrap_mse_skill(p_mf_single, Y_t, ents, M_t, n_boot=1000),
            "MorphoFlow_Gated_5Ens": _entity_bootstrap_mse_skill(p_mf_ens, Y_t, ents, M_t, n_boot=1000),
            "paired_Gated_vs_Flat": _entity_bootstrap_paired_diff(p_mf_single, p_flat, Y_t, ents, M_t, n_boot=1000),
            "paired_MF5Ens_vs_B55Ens": _entity_bootstrap_paired_diff(p_mf_ens, p_b5_ens, Y_t, ents, M_t, n_boot=1000),
            "paired_Modern_vs_Legacy": _entity_bootstrap_paired_diff(p_mf_single, p_leg, Y_t, ents, M_t, n_boot=1000),
            "nuc_0_32_MF_5Ens": _masked_mse_skill(p_mf_ens[:, :32], Y_t[:, :32], M_t[:, :32]),
            "mito_32_64_MF_5Ens": _masked_mse_skill(p_mf_ens[:, 32:64], Y_t[:, 32:64], M_t[:, 32:64]),
            "core_anchors_MF_5Ens": _masked_mse_skill(p_mf_ens[:, [0, 1, 2, 32, 33, 34]], Y_t[:, [0, 1, 2, 32, 33, 34]], M_t[:, [0, 1, 2, 32, 33, 34]]),
            "_raw_pred_ens": p_mf_ens,
            "_raw_std_ens": p_mf_std,
            "_raw_gates": np.mean(ens_gates, axis=0),
        }
        print(
            f"  [U2OS Test:{label:18s} n={len(idx):5d}] Ridge={res['B3_Ridge_Modern']['mse_skill']:.4f} | B5-5Ens={res['B5_MLP_5Ens']['mse_skill']:.4f} | "
            f"Legacy={res['MorphoFlow_LegacyEnc']['mse_skill']:.4f} | Flat={res['MorphoFlow_FlatFusion']['mse_skill']:.4f} | "
            f"MF-5Ens={res['MorphoFlow_Gated_5Ens']['mse_skill']:.4f} (Gated-Flat={res['paired_Gated_vs_Flat']['skill_gain']:+.4f}, Nuc={res['nuc_0_32_MF_5Ens']['mse_skill']:.4f}, Mito={res['mito_32_64_MF_5Ens']['mse_skill']:.4f})"
        )
        return res

    te_cr_idx = np.flatnonzero(d_cr["split"] == "test")
    te_or_idx = np.flatnonzero(d_or["split"] == "test")
    te_cm_all_idx = np.flatnonzero(d_cm["split"] == "test")
    te_cm_c2_idx = np.flatnonzero((d_cm["split"] == "test") & d_cm["is_c2"])
    te_cm_c3_idx = np.flatnonzero((d_cm["split"] == "test") & (~d_cm["is_c2"]) & (d_cm["avail"][:, 1] > 0.5))

    res_cr = _eval_u2os_pack(d_cr, d_cr_leg, te_cr_idx, "CRISPR_3Slot")
    res_or = _eval_u2os_pack(d_or, d_or_leg, te_or_idx, "ORF_3Slot")
    # Strict Regime C1: 100% pure chemical structure (mask_targets=True for ALL test compounds!)
    res_c1 = _eval_u2os_pack(d_cm_struct_only, d_cm_leg, te_cm_all_idx, "Cmpd_C1_StructOnly")
    res_c2 = _eval_u2os_pack(d_cm_struct_only, d_cm_leg, te_cm_c2_idx, "Cmpd_C2_UnseenTgt") if len(te_cm_c2_idx) >= 5 else {"n_rows": int(len(te_cm_c2_idx))}
    res_c3 = _eval_u2os_pack(d_cm, d_cm_leg, te_cm_c3_idx, "Cmpd_C3_3SlotTgt") if len(te_cm_c3_idx) >= 5 else {"n_rows": int(len(te_cm_c3_idx))}

    # Gate 3.2 Biological Gate Specialization 10,000-iter Permutation Test on 3-Slot CRISPR test!
    cr_gates = res_cr.pop("_raw_gates")
    cr_test_syms = d_cr["entity"][te_cr_idx]
    is_mito_g = np.array([store.gene_go_flags[store.gene_sym_to_idx[s], go_flag_idx_mito] > 0.5 for s in cr_test_syms], dtype=bool)
    is_dna_g = np.array([store.gene_go_flags[store.gene_sym_to_idx[s], go_flag_idx_dna] > 0.5 for s in cr_test_syms], dtype=bool)
    pure_mito = is_mito_g & (~is_dna_g)
    pure_dna = is_dna_g & (~is_mito_g)
    gate_diff_vec = cr_gates[:, 1, :3] - cr_gates[:, 0, :3]
    gate_l2_stat = float(np.linalg.norm(gate_diff_vec[pure_mito].mean(axis=0) - gate_diff_vec[pure_dna].mean(axis=0))) if (pure_mito.sum() >= 5 and pure_dna.sum() >= 5) else float("nan")
    perm_p_gate = float("nan")
    if math.isfinite(gate_l2_stat):
        pool_idx = np.flatnonzero(pure_mito | pure_dna)
        n_m = int(pure_mito.sum())
        pool_v = gate_diff_vec[pool_idx]
        rng_gp = np.random.default_rng(42)
        ge = 0
        for _ in range(10000):
            p = rng_gp.permutation(len(pool_idx))
            st_p = float(np.linalg.norm(pool_v[p[:n_m]].mean(axis=0) - pool_v[p[n_m:]].mean(axis=0)))
            if st_p >= gate_l2_stat:
                ge += 1
        perm_p_gate = float((ge + 1) / 10001)
    gate_summary_test = summarize_compartment_gates(torch.from_numpy(cr_gates))
    print(f"  [Gate 3.2 Router 10k Perm] mito(n={int(pure_mito.sum())}) vs chromatin/DNA(n={int(pure_dna.sum())}) L2_diff={gate_l2_stat:.4f}, perm_p={perm_p_gate:.4f}")

    # =========================================================================
    # TRACK 3: U2OS -> A549 (LINCS 6-DOSE) LOCO + VIABILITY HEAD + GATE 3.3 VIABLE ANTI-SHORTCUT!
    # =========================================================================
    print("\n--- Track 3: Cross-Lineage U2OS -> A549 (LINCS 6 Continuous Doses) + Viability Head + Gate 3.3 ---")
    lc_te_idx = np.flatnonzero(d_lc["split"] == "test")
    lc_tr_idx = np.flatnonzero(d_lc["split"] == "train")
    lc_va_idx = np.flatnonzero(d_lc["split"] == "val")

    # 3A: STRICT ZERO-SHOT PURE-SHARED LOCO (U2OS-only MorphoFlow-Pre, force_pure_shared=True!)
    zs_lc_preds = []
    for tr_m in ens_trainers:
        p_zs, _, _, _ = tr_m.predict(
            d_lc["slots"][lc_te_idx], d_lc["avail"][lc_te_idx], d_lc["dose"][lc_te_idx],
            d_lc["mode"][lc_te_idx], d_lc["line"][lc_te_idx], d_lc["M"][lc_te_idx],
            use_shared_zero_shot=True,
        )
        zs_lc_preds.append(p_zs[:, obs120])
    p_zs_lc_ens = np.mean(zs_lc_preds, axis=0)
    p_zs_lc_std = np.std(zs_lc_preds, axis=0)
    Xf_lc_te = _slots_to_flat_matrix(d_lc["slots"][lc_te_idx], d_lc["avail"][lc_te_idx], d_lc["dose"][lc_te_idx], d_lc["mode"][lc_te_idx])
    p_zs_b3 = b3_u2os.predict_shift(Xf_lc_te)

    Y_lc_te = d_lc["X"][lc_te_idx][:, obs120]
    M_lc_te = d_lc["M"][lc_te_idx][:, obs120]
    ents_lc_te = d_lc["entity"][lc_te_idx]
    doses_lc_te = d_lc["dose"][lc_te_idx]

    # 3B: B1 (Dose-Only), B2_CytotoxOracle, B3_A549, B5_A549, & MorphoFlow_A549_Transfer (WITH surv_tr VIABILITY SUPERVISION!)
    cc_modz_all = df_lc_pert["cell_count_modz"].to_numpy(dtype=np.float32)
    surv_lc_all = _cell_count_modz_to_surv(cc_modz_all)
    cc_tr = np.nan_to_num(cc_modz_all[lc_tr_idx], nan=0.0)[:, None]
    cc_te = np.nan_to_num(cc_modz_all[lc_te_idx], nan=0.0)[:, None]
    logd_tr = np.log10(np.clip(d_lc["dose"][lc_tr_idx], 0.0, None) + 1e-4)[:, None]
    logd_te = np.log10(np.clip(doses_lc_te, 0.0, None) + 1e-4)[:, None]

    b1_dose = RidgeMeanShiftBaseline().fit(np.hstack([logd_tr, logd_tr ** 2]), np.nan_to_num(d_lc["X"][lc_tr_idx][:, obs120], nan=0.0))
    p_b1_te = b1_dose.predict_shift(np.hstack([logd_te, logd_te ** 2]))
    b2_oracle = RidgeMeanShiftBaseline().fit(np.hstack([cc_tr, cc_tr ** 2]), np.nan_to_num(d_lc["X"][lc_tr_idx][:, obs120], nan=0.0))
    p_b2_te = b2_oracle.predict_shift(np.hstack([cc_te, cc_te ** 2]))

    Xf_lc_tr = _slots_to_flat_matrix(d_lc["slots"][lc_tr_idx], d_lc["avail"][lc_tr_idx], d_lc["dose"][lc_tr_idx], d_lc["mode"][lc_tr_idx])
    Xf_lc_va = _slots_to_flat_matrix(d_lc["slots"][lc_va_idx], d_lc["avail"][lc_va_idx], d_lc["dose"][lc_va_idx], d_lc["mode"][lc_va_idx])
    p_b3_lc = RidgeMeanShiftBaseline().fit(Xf_lc_tr, np.nan_to_num(d_lc["X"][lc_tr_idx][:, obs120], nan=0.0)).predict_shift(Xf_lc_te)
    b5_lc_net = _train_mlp_baseline(
        Xf_lc_tr, d_lc["X"][lc_tr_idx][:, obs120], d_lc["M"][lc_tr_idx][:, obs120],
        Xf_lc_va, d_lc["X"][lc_va_idx][:, obs120], d_lc["M"][lc_va_idx][:, obs120],
        device=device, hidden=384, epochs=25, batch_size=256, seed=300,
    )
    p_b5_lc = _predict_mlp_baseline(b5_lc_net, Xf_lc_te, device)

    tr_lc_mf = Tier2MorphoFlowTrainer(device=device, n_ode_steps=4, lr=5e-4, batch_size=256, epochs=25, patience=5, seed=300)
    tr_lc_mf.model.load_state_dict(ens_trainers[0].model.state_dict())
    tr_lc_mf.line_ctx_emb.load_state_dict(ens_trainers[0].line_ctx_emb.state_dict())
    tr_lc_mf.init_line_from_source(0, 1)  # Warm-start A549 context from U2OS!
    tr_lc_mf.fit(
        d_lc["slots"][lc_tr_idx], d_lc["avail"][lc_tr_idx], d_lc["dose"][lc_tr_idx], d_lc["mode"][lc_tr_idx], d_lc["line"][lc_tr_idx],
        d_lc["X"][lc_tr_idx], d_lc["M"][lc_tr_idx],
        d_lc["slots"][lc_va_idx], d_lc["avail"][lc_va_idx], d_lc["dose"][lc_va_idx], d_lc["mode"][lc_va_idx], d_lc["line"][lc_va_idx],
        d_lc["X"][lc_va_idx], d_lc["M"][lc_va_idx],
        surv_tr=surv_lc_all[lc_tr_idx],
    )
    p_mf_lc_full, _, _, surv_pred_lc_te = tr_lc_mf.predict(
        d_lc["slots"][lc_te_idx], d_lc["avail"][lc_te_idx], doses_lc_te,
        d_lc["mode"][lc_te_idx], d_lc["line"][lc_te_idx], d_lc["M"][lc_te_idx],
    )
    p_mf_lc = p_mf_lc_full[:, obs120]

    # Audit trained viability head performance on held-out LINCS test scaffolds!
    sv_fin_te = np.isfinite(cc_modz_all[lc_te_idx])
    viab_rho = float(spearmanr(surv_pred_lc_te[sv_fin_te], cc_modz_all[lc_te_idx][sv_fin_te])[0])
    is_toxic_te = (cc_modz_all[lc_te_idx][sv_fin_te] < -2.0).astype(int)
    viab_auroc = float(roc_auc_score(is_toxic_te, 1.0 - surv_pred_lc_te[sv_fin_te])) if (0 < is_toxic_te.sum() < len(is_toxic_te)) else float("nan")

    # Gate 3.3: Strictly VIABLE subset (cell_count_modz >= -1.0) on BOTH Zero-Shot & InA549 Transfer, dose-stratified!
    viable_mask = np.isfinite(cc_modz_all[lc_te_idx]) & (cc_modz_all[lc_te_idx] >= -1.0)
    assert int(viable_mask.sum()) >= 200, f"Too few viable LINCS test rows: {int(viable_mask.sum())}"
    v_obs_cols = np.mean(M_lc_te[viable_mask] > 0.5, axis=0) >= 0.90
    Y_v = np.nan_to_num(Y_lc_te[viable_mask][:, v_obs_cols], nan=0.0)
    B2_v = p_b2_te[viable_mask][:, v_obs_cols]
    ents_v = ents_lc_te[viable_mask]
    doses_v = np.round(doses_lc_te[viable_mask], 3)

    g33_ina549 = condition_level_metrics(p_mf_lc[viable_mask][:, v_obs_cols], Y_v, y_baseline=B2_v)
    g33_ina549_perm = stratified_entity_permutation_pvalue(p_mf_lc[viable_mask][:, v_obs_cols] - B2_v, Y_v - B2_v, ents_v, strata_ids=doses_v, n_perm=1000)
    g33_zs = condition_level_metrics(p_zs_lc_ens[viable_mask][:, v_obs_cols], Y_v, y_baseline=B2_v)
    g33_zs_perm = stratified_entity_permutation_pvalue(p_zs_lc_ens[viable_mask][:, v_obs_cols] - B2_v, Y_v - B2_v, ents_v, strata_ids=doses_v, n_perm=1000)

    track3_res = {
        "n_test_rows": int(len(lc_te_idx)),
        "n_viable_rows": int(viable_mask.sum()),
        "ZeroShot_U2OS_to_A549_B3_Ridge": _entity_bootstrap_mse_skill(p_zs_b3, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "ZeroShot_U2OS_to_A549_MF_5Ens_PureShared": _entity_bootstrap_mse_skill(p_zs_lc_ens, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "ZeroShot_paired_MF_vs_Ridge": _entity_bootstrap_paired_diff(p_zs_lc_ens, p_zs_b3, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "InA549_B1_DoseOnly": _entity_bootstrap_mse_skill(p_b1_te, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "InA549_B2_CytotoxOracle": _entity_bootstrap_mse_skill(p_b2_te, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "InA549_B3_Ridge": _entity_bootstrap_mse_skill(p_b3_lc, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "InA549_B5_MLP": _entity_bootstrap_mse_skill(p_b5_lc, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "InA549_MF_Transfer": _entity_bootstrap_mse_skill(p_mf_lc, Y_lc_te, ents_lc_te, M_lc_te, n_boot=1000),
        "Viability_Head_Test_Audit": {"spearman_rho_vs_cell_count": viab_rho, "cytotoxic_z_lt_neg2_auroc": viab_auroc},
        "Gate33_Viable_InA549_vs_B2Oracle": {**g33_ina549, **g33_ina549_perm},
        "Gate33_Viable_ZeroShot_vs_B2Oracle": {**g33_zs, **g33_zs_perm},
    }
    print(
        f"  [Zero-Shot U2OS->A549 PureShared] Ridge={track3_res['ZeroShot_U2OS_to_A549_B3_Ridge']['mse_skill']:.4f} -> "
        f"MF-5Ens={track3_res['ZeroShot_U2OS_to_A549_MF_5Ens_PureShared']['mse_skill']:.4f} (gain={track3_res['ZeroShot_paired_MF_vs_Ridge']['skill_gain']:+.4f}, p={track3_res['ZeroShot_paired_MF_vs_Ridge']['boot_p_one_sided']:.4f})"
    )
    print(
        f"  [InA549] B1_Dose={track3_res['InA549_B1_DoseOnly']['mse_skill']:.4f} | B2_Oracle={track3_res['InA549_B2_CytotoxOracle']['mse_skill']:.4f} | "
        f"B3={track3_res['InA549_B3_Ridge']['mse_skill']:.4f} | B5={track3_res['InA549_B5_MLP']['mse_skill']:.4f} | MF={track3_res['InA549_MF_Transfer']['mse_skill']:.4f} | "
        f"ViabHead rho={viab_rho:.3f}, AUROC={viab_auroc:.3f}"
    )
    print(
        f"  [Gate 3.3 Viable n={int(viable_mask.sum())}] InA549 ResCos={g33_ina549['residual_cosine']:.4f} (p={g33_ina549_perm['perm_p_value']:.4f}) | "
        f"ZeroShot ResCos={g33_zs['residual_cosine']:.4f} (p={g33_zs_perm['perm_p_value']:.4f})"
    )

    # =========================================================================
    # TRACK 4: CANCER (U2OS) -> PRIMARY NON-CANCER HUVEC (RXRX3-CORE) NON-CIRCULAR GATE 2.2!
    # =========================================================================
    print("\n--- Track 4: Cancer (U2OS) -> Primary Non-Cancer HUVEC (RxRx3-core) Non-Circular Gate 2.2 ---")
    rx_cr_te_idx = np.flatnonzero(d_rx_cr["split"] == "test")
    rx_cr_all_idx = np.arange(len(df_rx_cr))
    rx_cm_te_idx = np.flatnonzero(d_rx_cm_struct["split"] == "test")

    def _predict_huvec_ens(pk: Dict[str, np.ndarray], idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ps = []
        for tr_m in ens_trainers:
            pm, _, _, _ = tr_m.predict(
                pk["slots"][idx], pk["avail"][idx], pk["dose"][idx], pk["mode"][idx], pk["line"][idx], pk["M"][idx],
                use_shared_zero_shot=True,
            )
            ps.append(pm[:, obs120])
        return np.mean(ps, axis=0), np.std(ps, axis=0)

    p_huvec_cr_all, std_huvec_cr_all = _predict_huvec_ens(d_rx_cr, rx_cr_all_idx)
    p_huvec_cr_te = p_huvec_cr_all[rx_cr_te_idx]
    p_huvec_b3_cr_te = b3_u2os.predict_shift(_slots_to_flat_matrix(d_rx_cr["slots"][rx_cr_te_idx], d_rx_cr["avail"][rx_cr_te_idx], d_rx_cr["dose"][rx_cr_te_idx], d_rx_cr["mode"][rx_cr_te_idx]))

    p_huvec_cm_te, _ = _predict_huvec_ens(d_rx_cm_struct, rx_cm_te_idx)
    p_huvec_b3_cm_te = b3_u2os.predict_shift(_slots_to_flat_matrix(d_rx_cm_struct["slots"][rx_cm_te_idx], d_rx_cm_struct["avail"][rx_cm_te_idx], d_rx_cm_struct["dose"][rx_cm_te_idx], d_rx_cm_struct["mode"][rx_cm_te_idx]))

    # Track 4B: Safe intersection with OpenPhenom 384D + 100x-fast exact Mantel Spearman!
    op_cols = [c for c in df_rx_cr_op.columns if c.startswith("feature_")]
    op_cr_map = dict(zip(df_rx_cr_op["gene_symbol"].tolist(), df_rx_cr_op[op_cols].to_numpy(dtype=np.float32)))
    huvec_obs_cols = np.mean(d_rx_cr["M"][:, obs120] > 0.5, axis=0) > 0.9

    cr_te_pairs = [(i, op_cr_map[g]) for i, g in enumerate(df_rx_cr.iloc[rx_cr_te_idx]["gene_symbol"].tolist()) if g in op_cr_map]
    cr_all_pairs = [(i, op_cr_map[g]) for i, g in enumerate(df_rx_cr["gene_symbol"].tolist()) if g in op_cr_map]
    assert len(cr_all_pairs) >= 0.95 * len(df_rx_cr), "Low CRISPR CP <-> OpenPhenom overlap!"
    mantel_cr_te = _fast_mantel_spearman_test(
        p_huvec_cr_te[[x[0] for x in cr_te_pairs]][:, huvec_obs_cols], np.vstack([x[1] for x in cr_te_pairs]), n_perm=1000
    )
    mantel_cr_all = _fast_mantel_spearman_test(
        p_huvec_cr_all[[x[0] for x in cr_all_pairs]][:, huvec_obs_cols], np.vstack([x[1] for x in cr_all_pairs]), n_perm=1000
    )

    # Compound OpenPhenom Mantel & TRUE NON-CIRCULAR MOA Retrieval mAP (strictly split=='test' pure structure-only!)
    op_cm_key = list(zip(df_rx_cm_op["inchikey_14"].astype(str), df_rx_cm_op["dose_uM"].round(4)))
    op_cm_map = dict(zip(op_cm_key, df_rx_cm_op[op_cols].to_numpy(dtype=np.float32)))
    te_cm_df = rx_cm_in_store.iloc[rx_cm_te_idx].copy().reset_index(drop=True)
    te_cm_df["_row"] = np.arange(len(te_cm_df))
    # Collapse to unique inchikey_14 at highest concentration (zero dose pseudo-replication!)
    best_cm_df = te_cm_df.sort_values("dose_uM", ascending=False).drop_duplicates("inchikey_14").reset_index(drop=True)
    best_rows = best_cm_df["_row"].to_numpy()

    op_cm_ok = [(i, op_cm_map[(str(r.inchikey_14), round(float(r.dose_uM), 4))]) for i, r in enumerate(best_cm_df.itertuples(index=False)) if (str(r.inchikey_14), round(float(r.dose_uM), 4)) in op_cm_map]
    mantel_cm_te = {"mantel_spearman": float("nan"), "mantel_p": float("nan"), "n_entities": 0}
    if len(op_cm_ok) >= 20:
        oi = [x[0] for x in op_cm_ok]
        mantel_cm_te = _fast_mantel_spearman_test(
            p_huvec_cm_te[best_rows[oi]][:, huvec_obs_cols], np.vstack([x[1] for x in op_cm_ok]), n_perm=1000
        )

    # Non-circular MOA Retrieval mAP on unseen-scaffold HUVEC compounds (pure chemical structure -> Repurposing Hub MOA!)
    # Also check ALL HUVEC test + LINCS test MOA retrieval (since LINCS has 100% Repurposing MOA coverage!)
    moa_map_full = dict(store.cmpd_ik_to_moa)
    if "Metadata_moa" in df_lc_pert.columns:
        for ik, mv in zip(df_lc_pert["inchikey_14"].astype(str), df_lc_pert["Metadata_moa"].fillna("").astype(str)):
            if mv.strip() and ik not in moa_map_full:
                moa_map_full[ik] = mv.strip().lower()

    def _eval_noncircular_moa_map(
        iks: Sequence[str],
        pred_mf: np.ndarray,
        pred_b3: np.ndarray,
        true_ref: Optional[np.ndarray] = None,
        cytotox_scalar: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        moas = [moa_map_full.get(str(ik), "") for ik in iks]
        has_moa = np.array([bool(m) for m in moas], dtype=bool)
        if int(has_moa.sum()) < 15:
            return {"n_moa_drugs": int(has_moa.sum())}
        lbls = [m for m, ok in zip(moas, has_moa) if ok]
        out_m: Dict[str, Any] = {
            "n_moa_drugs": int(has_moa.sum()),
            "MorphoFlow_Pre_StructOnly": _retrieval_map_with_perm(pred_mf[has_moa], lbls, n_perm=1000),
            "B3_Ridge_StructOnly": _retrieval_map_with_perm(pred_b3[has_moa], lbls, n_perm=1000),
        }
        if cytotox_scalar is not None:
            cs = np.nan_to_num(cytotox_scalar[has_moa], nan=0.0)[:, None]
            out_m["B2_CytotoxScalar"] = _retrieval_map_with_perm(np.hstack([cs, np.ones_like(cs)]), lbls, n_perm=1000)
        if true_ref is not None:
            out_m["True_Measured_Ceiling"] = _retrieval_map_with_perm(true_ref[has_moa], lbls, n_perm=1000)
        return out_m

    # HUVEC Test Compound Non-Circular MOA Retrieval mAP (strictly unseen scaffolds, pure structure!)
    huvec_cm_true_op_arr = np.vstack([op_cm_map.get((str(r.inchikey_14), round(float(r.dose_uM), 4)), np.zeros(384, dtype=np.float32)) for r in best_cm_df.itertuples(index=False)])
    huvec_cm_mag = np.linalg.norm(p_huvec_cm_te[best_rows][:, huvec_obs_cols], axis=1)
    moa_map_huvec_test = _eval_noncircular_moa_map(
        best_cm_df["inchikey_14"].tolist(),
        p_huvec_cm_te[best_rows][:, huvec_obs_cols],
        p_huvec_b3_cm_te[best_rows][:, huvec_obs_cols],
        true_ref=huvec_cm_true_op_arr,
        cytotox_scalar=huvec_cm_mag,
    )

    # LINCS A549 Test Compound Non-Circular MOA Retrieval mAP (strictly unseen scaffolds, pure structure-only vs B2 CytotoxOracle!)
    lc_te_df_u = df_lc_pert.iloc[lc_te_idx].copy().reset_index(drop=True)
    lc_te_df_u["_row"] = np.arange(len(lc_te_df_u))
    lc_te_best = lc_te_df_u.sort_values("dose_uM", ascending=False).drop_duplicates("inchikey_14").reset_index(drop=True)
    lc_br = lc_te_best["_row"].to_numpy()
    # Predict pure structure-only on LINCS test compounds!
    p_zs_lc_struct = np.mean(
        [
            tm.predict(
                d_lc_struct_only["slots"][lc_te_idx[lc_br]], d_lc_struct_only["avail"][lc_te_idx[lc_br]],
                d_lc_struct_only["dose"][lc_te_idx[lc_br]], d_lc_struct_only["mode"][lc_te_idx[lc_br]],
                d_lc_struct_only["line"][lc_te_idx[lc_br]], d_lc_struct_only["M"][lc_te_idx[lc_br]],
                use_shared_zero_shot=True,
            )[0][:, obs120]
            for tm in ens_trainers
        ],
        axis=0,
    )
    p_b3_lc_struct = b3_u2os.predict_shift(
        _slots_to_flat_matrix(
            d_lc_struct_only["slots"][lc_te_idx[lc_br]], d_lc_struct_only["avail"][lc_te_idx[lc_br]],
            d_lc_struct_only["dose"][lc_te_idx[lc_br]], d_lc_struct_only["mode"][lc_te_idx[lc_br]],
        )
    )
    moa_map_lincs_test = _eval_noncircular_moa_map(
        lc_te_best["inchikey_14"].tolist(),
        p_zs_lc_struct,
        p_b3_lc_struct,
        true_ref=np.nan_to_num(Y_lc_te[lc_br], nan=0.0),
        cytotox_scalar=cc_modz_all[lc_te_idx[lc_br]],
    )

    track4_res = {
        "rx_cm_total_rows": int(len(df_rx_cm)),
        "rx_cm_in_store_rows": int(len(rx_cm_in_store)),
        "HUVEC_CRISPR_Test_128D_B3_Ridge": _entity_bootstrap_mse_skill(p_huvec_b3_cr_te, d_rx_cr["X"][rx_cr_te_idx][:, obs120], d_rx_cr["entity"][rx_cr_te_idx], d_rx_cr["M"][rx_cr_te_idx][:, obs120], n_boot=1000),
        "HUVEC_CRISPR_Test_128D_MF_5Ens": _entity_bootstrap_mse_skill(p_huvec_cr_te, d_rx_cr["X"][rx_cr_te_idx][:, obs120], d_rx_cr["entity"][rx_cr_te_idx], d_rx_cr["M"][rx_cr_te_idx][:, obs120], n_boot=1000),
        "HUVEC_CRISPR_All_128D_MF_5Ens": _entity_bootstrap_mse_skill(p_huvec_cr_all, d_rx_cr["X"][:, obs120], d_rx_cr["entity"], d_rx_cr["M"][:, obs120], n_boot=1000),
        "HUVEC_Compound_Test_128D_B3_Ridge": _entity_bootstrap_mse_skill(p_huvec_b3_cm_te, d_rx_cm_struct["X"][rx_cm_te_idx][:, obs120], d_rx_cm_struct["entity"][rx_cm_te_idx], d_rx_cm_struct["M"][rx_cm_te_idx][:, obs120], n_boot=1000),
        "HUVEC_Compound_Test_128D_MF_5Ens": _entity_bootstrap_mse_skill(p_huvec_cm_te, d_rx_cm_struct["X"][rx_cm_te_idx][:, obs120], d_rx_cm_struct["entity"][rx_cm_te_idx], d_rx_cm_struct["M"][rx_cm_te_idx][:, obs120], n_boot=1000),
        "OpenPhenom_Mantel_CRISPR_Test": mantel_cr_te,
        "OpenPhenom_Mantel_CRISPR_All": mantel_cr_all,
        "OpenPhenom_Mantel_Compound_Test": mantel_cm_te,
        "NonCircular_MOA_Retrieval_HUVEC_Test": moa_map_huvec_test,
        "NonCircular_MOA_Retrieval_LINCS_Test_ZeroShot": moa_map_lincs_test,
    }
    print(
        f"  [HUVEC Physical 128D] CRISPR Test: Ridge={track4_res['HUVEC_CRISPR_Test_128D_B3_Ridge']['mse_skill']:.4f} -> MF-5Ens={track4_res['HUVEC_CRISPR_Test_128D_MF_5Ens']['mse_skill']:.4f} | "
        f"Cmpd Test: Ridge={track4_res['HUVEC_Compound_Test_128D_B3_Ridge']['mse_skill']:.4f} -> MF-5Ens={track4_res['HUVEC_Compound_Test_128D_MF_5Ens']['mse_skill']:.4f}"
    )
    print(
        f"  [HUVEC OpenPhenom Mantel] CRISPR_All rho={mantel_cr_all['mantel_spearman']:.4f} (p={mantel_cr_all['mantel_p']:.4f}) | "
        f"CRISPR_Test rho={mantel_cr_te['mantel_spearman']:.4f} (p={mantel_cr_te['mantel_p']:.4f}) | "
        f"Cmpd_Test rho={mantel_cm_te['mantel_spearman']:.4f} (p={mantel_cm_te['mantel_p']:.4f})"
    )
    if "MorphoFlow_Pre_StructOnly" in moa_map_lincs_test:
        print(
            f"  [Non-Circular MOA mAP LINCS Test (n={moa_map_lincs_test['n_moa_drugs']})] "
            f"MF={moa_map_lincs_test['MorphoFlow_Pre_StructOnly']['map']:.4f} (p={moa_map_lincs_test['MorphoFlow_Pre_StructOnly']['perm_p']:.4f}) vs "
            f"B2_Cytotox={moa_map_lincs_test['B2_CytotoxScalar']['map']:.4f} | Ceiling={moa_map_lincs_test['True_Measured_Ceiling']['map']:.4f}"
        )

    # =========================================================================
    # TRACK 5: STRICT SPLIT CONFORMAL (UNTOUCHED u2os_cal, ZERO mfrac SHORTCUT, 5-FOLD CROSS-FITTED DR, WINKLER!)
    # =========================================================================
    print("\n--- Track 5: 5-Ensemble Covariate-Shift Weighted Split Conformal (Strict Untouched u2os_cal, Zero mfrac!) ---")
    cal_preds = [tm.predict(u2os_cal["slots"], u2os_cal["avail"], u2os_cal["dose"], u2os_cal["mode"], u2os_cal["line"], u2os_cal["M"])[0][:, obs120] for tm in ens_trainers]
    cal_mean = np.mean(cal_preds, axis=0)
    cal_std = np.maximum(np.std(cal_preds, axis=0), 1e-2)
    cal_m = (u2os_cal["M"][:, obs120] > 0.5) & np.isfinite(u2os_cal["X"][:, obs120])
    cal_y = np.nan_to_num(u2os_cal["X"][:, obs120], nan=0.0)
    cal_err = np.sqrt(np.sum(((cal_mean - cal_y) ** 2) * cal_m, axis=1) / np.maximum(cal_m.sum(axis=1), 1.0))
    cal_unc = np.sqrt(np.sum((cal_std ** 2) * cal_m, axis=1) / np.maximum(cal_m.sum(axis=1), 1.0))
    cal_scores = cal_err / np.maximum(cal_unc, 1e-2)

    # Per-anchor [0, 1, 2, 32] calibration residuals for Phase 4 NLRP7-R693Q Conformal Lower Confidence Bound!
    anchor_idx = [0, 1, 2, 32]
    cal_scores_4d = np.abs(cal_mean[:, anchor_idx] - cal_y[:, anchor_idx]) / np.maximum(cal_std[:, anchor_idx], 1e-2)

    id_pred = np.vstack([res_cr.pop("_raw_pred_ens"), res_c1.pop("_raw_pred_ens")])
    id_std = np.vstack([res_cr.pop("_raw_std_ens"), res_c1.pop("_raw_std_ens")])
    for r_tmp in (res_or, res_c1, res_c2, res_c3):
        r_tmp.pop("_raw_pred_ens", None); r_tmp.pop("_raw_std_ens", None); r_tmp.pop("_raw_gates", None)
    id_y = np.vstack([d_cr["X"][te_cr_idx][:, obs120], d_cm_struct_only["X"][te_cm_all_idx][:, obs120]])
    id_m = (np.vstack([d_cr["M"][te_cr_idx][:, obs120], d_cm_struct_only["M"][te_cm_all_idx][:, obs120]]) > 0.5) & np.isfinite(id_y)
    id_err = np.sqrt(np.sum(((id_pred - np.nan_to_num(id_y, nan=0.0)) ** 2) * id_m, axis=1) / np.maximum(id_m.sum(axis=1), 1.0))
    id_unc = np.sqrt(np.sum((id_std ** 2) * id_m, axis=1) / np.maximum(id_m.sum(axis=1), 1.0))

    loco_pred = np.vstack([p_zs_lc_ens, p_huvec_cr_te])
    loco_std = np.vstack([p_zs_lc_std, std_huvec_cr_all[rx_cr_te_idx]])
    loco_y = np.vstack([Y_lc_te, d_rx_cr["X"][rx_cr_te_idx][:, obs120]])
    loco_m = (np.vstack([M_lc_te, d_rx_cr["M"][rx_cr_te_idx][:, obs120]]) > 0.5) & np.isfinite(loco_y)
    loco_err = np.sqrt(np.sum(((loco_pred - np.nan_to_num(loco_y, nan=0.0)) ** 2) * loco_m, axis=1) / np.maximum(loco_m.sum(axis=1), 1.0))
    loco_unc = np.sqrt(np.sum((loco_std ** 2) * loco_m, axis=1) / np.maximum(loco_m.sum(axis=1), 1.0))

    # DOMAIN-COMPARABLE COVARIATE SHIFT FEATURES (ZERO mfrac shortcut! Computed on shared observed core dims!)
    shared_cols = np.all(cal_m, axis=0) & (np.mean(loco_m, axis=0) > 0.5)
    tr_slot0_cent = u2os_tr["slots"][:, 0, :].mean(axis=0)
    tr_slot0_cent /= max(float(np.linalg.norm(tr_slot0_cent)), 1e-8)

    def _cov_shift_feats_clean(pred_a: np.ndarray, std_a: np.ndarray, slots_a: np.ndarray) -> np.ndarray:
        pnorm = np.sqrt(np.mean(pred_a[:, shared_cols] ** 2, axis=1))
        unorm = np.sqrt(np.mean(std_a[:, shared_cols] ** 2, axis=1))
        s0 = slots_a[:, 0, :]
        s0_n = np.linalg.norm(s0, axis=1)
        cos_cent = np.where(s0_n > 1e-8, (s0 @ tr_slot0_cent) / np.maximum(s0_n, 1e-8), 0.0)
        return np.column_stack([pnorm, np.log(np.maximum(unorm, 1e-4)), cos_cent, np.log1p(s0_n)])

    F_cal = _cov_shift_feats_clean(cal_mean, cal_std, u2os_cal["slots"])
    F_loco = _cov_shift_feats_clean(loco_pred, loco_std, np.vstack([d_lc["slots"][lc_te_idx], d_rx_cr["slots"][rx_cr_te_idx]]))

    # 5-fold out-of-fold cross-fitting for w_cal (eliminates in-sample overfitting of density ratio!)
    prior_ratio = len(F_cal) / max(len(F_loco), 1.0)
    w_cal = np.ones(len(F_cal), dtype=np.float64)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr_f, va_f in kf.split(F_cal):
        clf_f = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        clf_f.fit(np.vstack([F_cal[tr_f], F_loco]), np.concatenate([np.zeros(len(tr_f)), np.ones(len(F_loco))]))
        pr_f = np.clip(clf_f.predict_proba(F_cal[va_f])[:, 1], 0.05, 0.95)
        w_cal[va_f] = np.clip((pr_f / (1.0 - pr_f)) * (len(tr_f) / max(len(F_loco), 1.0)), 0.15, 10.0)

    clf_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
    clf_full.fit(np.vstack([F_cal, F_loco]), np.concatenate([np.zeros(len(F_cal)), np.ones(len(F_loco))]))
    pr_loco = np.clip(clf_full.predict_proba(F_loco)[:, 1], 0.05, 0.95)
    w_loco = np.clip((pr_loco / (1.0 - pr_loco)) * prior_ratio, 0.15, 10.0)

    q_naive = weighted_split_conformal_quantile(cal_scores, cal_weights=None, alpha=0.10)
    q_w_loco = np.array([weighted_split_conformal_quantile(cal_scores, cal_weights=w_cal, test_weight=float(wt), alpha=0.10) for wt in w_loco], dtype=np.float64)

    wk_id = winkler_interval_score(np.zeros_like(id_err), q_naive * id_unc, id_err, alpha=0.10)
    wk_loco_naive = winkler_interval_score(np.zeros_like(loco_err), q_naive * loco_unc, loco_err, alpha=0.10)
    wk_loco_weighted = winkler_interval_score(np.zeros_like(loco_err), q_w_loco * loco_unc, loco_err, alpha=0.10)

    undercov_naive = max(0.90 - wk_loco_naive["empirical_coverage"], 0.0)
    undercov_weighted = max(0.90 - wk_loco_weighted["empirical_coverage"], 0.0)
    undercov_reduction = float(1.0 - undercov_weighted / max(undercov_naive, 1e-8)) if undercov_naive > 0 else 1.0

    rc_id = risk_coverage_abstention_metrics(id_err, id_unc, reject_frac=0.25)
    rc_loco = risk_coverage_abstention_metrics(loco_err, loco_unc, reject_frac=0.25)

    # Persist Conformal Calibration Bundle for Phase 4!
    tmp_cb = ckpt_dir / f".conformal_cal_bundle.npz.tmp.{os.getpid()}"
    with open(tmp_cb, "wb") as f:
        np.savez_compressed(
            f,
            cal_scores_global=cal_scores.astype(np.float32),
            cal_scores_4d_anchors=cal_scores_4d.astype(np.float32),
            cal_feats=F_cal.astype(np.float32),
            anchor_indices=np.array(anchor_idx, dtype=np.int64),
            q_naive_90=np.array([q_naive], dtype=np.float32),
        )
    os.replace(tmp_cb, ckpt_dir / "conformal_cal_bundle.npz")

    track5_res = {
        "n_cal_untouched": int(len(cal_scores)),
        "kish_n_eff_cal": effective_sample_size_kish(w_cal),
        "q_naive_90": float(q_naive),
        "in_domain_winkler": wk_id,
        "loco_naive_winkler": wk_loco_naive,
        "loco_weighted_winkler": wk_loco_weighted,
        "loco_undercoverage_reduction": undercov_reduction,
        "in_domain_risk_coverage": rc_id,
        "loco_risk_coverage": rc_loco,
    }
    print(
        f"  [Gate 2.3 Conformal] InDomain_Cov={wk_id['empirical_coverage']:.4f} (Winkler={wk_id['winkler_score']:.3f}) | "
        f"LOCO_Naive={wk_loco_naive['empirical_coverage']:.4f} -> LOCO_Weighted={wk_loco_weighted['empirical_coverage']:.4f} "
        f"(undercov_red={100*undercov_reduction:.1f}%, n_eff={track5_res['kish_n_eff_cal']:.0f}, inf_rate={100*wk_loco_weighted['abstention_inf_rate']:.1f}%) | "
        f"Err-Unc rho(ID/LOCO)={rc_id['err_unc_spearman']:.3f}/{rc_loco['err_unc_spearman']:.3f} | "
        f"Abstain@25% drop(ID/LOCO)={100*rc_id['abstention_error_drop']:.1f}%/{100*rc_loco['abstention_error_drop']:.1f}%"
    )

    # =========================================================================
    # PHASE 4 MULTI-LINEAGE 5-MEMBER PRODUCTION ENSEMBLE (U2OS + LINCS A549 6-DOSE + CELL HEALTH + VIABILITY!)
    # =========================================================================
    print("\n--- Training & Saving Phase-4 Multi-Lineage 5-Member MorphoFlow-Pre Ensemble (U2OS + LINCS 6-Dose + Cell Health) ---")
    ch_tr_df = df_ch[(~df_ch["is_control"]) & (df_ch["gene_symbol"].notna()) & (df_ch["split"] == "train")].copy().reset_index(drop=True)
    line_map_ch = {"A549": 1, "ES2": 2, "HCC44": 3}
    s_ch_tr, a_ch_tr = proj_mod.encode_genes(store, ch_tr_df["gene_symbol"].tolist())
    X_ch_tr, M_ch_tr = extract_128d_arrays(ch_tr_df)
    surv_ch_tr = _cell_count_modz_to_surv(ch_tr_df["vb_num_live_cells"].to_numpy(dtype=np.float32)) if "vb_num_live_cells" in ch_tr_df.columns else np.full(len(ch_tr_df), np.nan, dtype=np.float32)

    ml_slots = np.concatenate([u2os_tr["slots"], d_lc["slots"][lc_tr_idx], s_ch_tr], axis=0)
    ml_avail = np.concatenate([u2os_tr["avail"], d_lc["avail"][lc_tr_idx], a_ch_tr], axis=0)
    ml_dose = np.concatenate([u2os_tr["dose"], d_lc["dose"][lc_tr_idx], np.full(len(ch_tr_df), np.nan, dtype=np.float32)], axis=0)
    ml_mode = np.concatenate([u2os_tr["mode"], d_lc["mode"][lc_tr_idx], np.ones(len(ch_tr_df), dtype=np.int64)], axis=0)
    ml_line = np.concatenate([u2os_tr["line"], d_lc["line"][lc_tr_idx], ch_tr_df["cell_line"].map(line_map_ch).to_numpy(dtype=np.int64)], axis=0)
    ml_X = np.concatenate([u2os_tr["X"], d_lc["X"][lc_tr_idx], X_ch_tr], axis=0)
    ml_M = np.concatenate([u2os_tr["M"], d_lc["M"][lc_tr_idx], M_ch_tr], axis=0)
    ml_surv = np.concatenate([np.full(len(u2os_tr["X"]), np.nan, dtype=np.float32), surv_lc_all[lc_tr_idx], surv_ch_tr], axis=0)

    ml_es_slots = np.concatenate([u2os_es["slots"], d_lc["slots"][lc_va_idx]], axis=0)
    ml_es_avail = np.concatenate([u2os_es["avail"], d_lc["avail"][lc_va_idx]], axis=0)
    ml_es_dose = np.concatenate([u2os_es["dose"], d_lc["dose"][lc_va_idx]], axis=0)
    ml_es_mode = np.concatenate([u2os_es["mode"], d_lc["mode"][lc_va_idx]], axis=0)
    ml_es_line = np.concatenate([u2os_es["line"], d_lc["line"][lc_va_idx]], axis=0)
    ml_es_X = np.concatenate([u2os_es["X"], d_lc["X"][lc_va_idx]], axis=0)
    ml_es_M = np.concatenate([u2os_es["M"], d_lc["M"][lc_va_idx]], axis=0)

    phase4_ckpts = []
    for m_idx in range(n_ensemble):
        t0 = time.time()
        tr_p4 = Tier2MorphoFlowTrainer(
            device=device, use_flat_fusion=False, n_ode_steps=4, lr=1e-3, batch_size=512, epochs=epochs, patience=5, seed=500 + m_idx
        )
        hist_p4 = tr_p4.fit(
            ml_slots, ml_avail, ml_dose, ml_mode, ml_line, ml_X, ml_M,
            ml_es_slots, ml_es_avail, ml_es_dose, ml_es_mode, ml_es_line, ml_es_X, ml_es_M,
            surv_tr=ml_surv,
        )
        dst_p4 = ckpt_dir / "multilin_phase4_5ens" / f"member_{m_idx}.pt"
        _atomic_save_pt(dst_p4, tr_p4.export_checkpoint())
        phase4_ckpts.append({"member": m_idx, "path": str(dst_p4), "best_es_mse": hist_p4["best_val_mse"]})
        print(f"  [Phase-4 Multi-Lineage 5-Ens {m_idx+1}/{n_ensemble}] best_es_mse={hist_p4['best_val_mse']:.4f} ({hist_p4['epochs_run']} ep, {time.time()-t0:.1f}s)")

    return {
        "track2_cpg0016": {
            "CRISPR_3Slot_test": res_cr,
            "ORF_3Slot_test": res_or,
            "Compound_C1_StructOnly_test": res_c1,
            "Compound_C2_UnseenTarget_StructOnly_test": res_c2,
            "Compound_C3_3SlotTarget_test": res_c3,
            "Gate32_router_interpretability": {
                "n_mito_genes": int(pure_mito.sum()),
                "n_chromatin_dna_genes": int(pure_dna.sum()),
                "gate_diff_l2": gate_l2_stat,
                "perm_p_value_10k": perm_p_gate,
                "mean_gates_by_compartment": gate_summary_test,
            },
        },
        "track3_lincs_a549_loco": track3_res,
        "track4_rxrx3_huvec_loco": track4_res,
        "track5_conformal_uncertainty": track5_res,
        "saved_artifacts": {
            "ckpt_dir": str(ckpt_dir),
            "projector": str(ckpt_dir / "proj_mod_train_only.joblib"),
            "conformal_bundle": str(ckpt_dir / "conformal_cal_bundle.npz"),
            "multilin_phase4_5ens": phase4_ckpts,
        },
    }


def main() -> None:
    default_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data"))
    ap = argparse.ArgumentParser(description="MorphoFlow-Pre Phase 2 & 3 Comprehensive Tier-2 Benchmark Suite")
    ap.add_argument("--storage-root", type=Path, default=default_root)
    ap.add_argument("--out-json", type=Path, default=default_root / "results/tier2_benchmark_report.json")
    ap.add_argument("--save-ckpt-dir", type=Path, default=default_root / "checkpoints/tier2_morphoflow_pre")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--n-ensemble", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--only", choices=["all", "track1", "tracks2345"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[INIT] Loading RawPriorStore from {args.storage_root} on device={dev} ...")
    store = load_raw_prior_store(args.storage_root)

    report: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "firewall_verified": "MORPHOFLOW_PRE_AIRGAP_ZERO_L1000_ASSERTED",
        "device": str(dev),
    }
    if args.only in ("all", "track1"):
        report["track1_cell_health"] = run_track1_cell_health(args.storage_root, store, dev, n_seeds=args.n_seeds)
    if args.only in ("all", "tracks2345"):
        report.update(
            run_tracks2345_unified(
                args.storage_root, store, dev, ckpt_dir=args.save_ckpt_dir, n_ensemble=args.n_ensemble, epochs=args.epochs
            )
        )

    report["total_elapsed_sec"] = round(time.time() - t0, 2)
    _atomic_save_json(args.out_json, report)
    print(f"\n[DONE] Tier-2 Comprehensive Benchmark complete in {report['total_elapsed_sec']}s -> {args.out_json}")


if __name__ == "__main__":
    main()
