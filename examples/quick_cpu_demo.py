#!/usr/bin/env python3
"""Minimal Runnable Real-Model CPU Demo for MorphoFlow-Pre (< 10 s, Zero Data Downloads).

Instantiates the exact production `MorphoFlow(allow_rna_slot=False)` architecture on CPU and
programmatically verifies six core architectural & mathematical invariants reported in the paper:
  1. Exact parameter accounting (3,938,284 active diagonal-SPD + 132,096 inactive u_head = 4,070,380 total)
  2. Strict L1000 transcriptomic air gap (3 active slots, airgap_mode_id == 0, active/payload/checkpoint/RNA blocks)
  3. Exact zero-dose anchor (d = 0 uM -> ||v|| = 0.0, survival = 1.0000; d > 0 -> ||v|| > 0)
  4. Runtime lysosomal observability mask invariance (indices 124-127 / [124:128] masked -> 0.0 output & 0.0 gradient bleed)
  5. Ridge-regularized Mahalanobis OOD contraction (in-domain tau ~ 1.0, far-OOD tau -> 0.0 => A_s^cal -> I)
  6. Real K = 12 Midpoint RK2 single-cell ODE transport (N = 32 colony cells) + unbiased Energy Distance
     (`metrics/distributional.py`) + `shared_private_disentanglement_loss`
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metrics.distributional import unbiased_energy_distance
from models.morphoflow import (
    UNMODELED_LYSO_INDICES,
    MorphoFlow,
    shared_private_disentanglement_loss,
)


def run_quick_cpu_demo(verbose: bool = True) -> Dict[str, Any]:
    """Run all 6 MorphoFlow-Pre architectural & ODE transport checks on CPU."""
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    # ------------------------------------------------------------------
    # 1. Instantiate exact default MorphoFlow-Pre & verify parameter accounting
    # ------------------------------------------------------------------
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    u_head_params = sum(p.numel() for p in model.calibrator.u_head.parameters())
    active_params = total_params - u_head_params

    dose_params = sum(p.numel() for p in model.dose_enc.parameters())
    router_params = sum(p.numel() for p in model.router.parameters())
    cal_active_params = sum(p.numel() for p in model.calibrator.parameters()) - u_head_params
    backbone_params = active_params - (dose_params + router_params + cal_active_params)

    assert total_params == 4_070_380, f"Expected 4,070,380 total params, got {total_params}"
    assert u_head_params == 132_096, f"Expected 132,096 inactive u_head params, got {u_head_params}"
    assert active_params == 3_938_284, f"Expected 3,938,284 active params, got {active_params}"
    assert dose_params == 7_140 and router_params == 723_507 and cal_active_params == 380_128 and backbone_params == 2_827_509
    assert float(model.calibrator.u_head.weight.abs().max().item()) == 0.0
    assert float(model.calibrator.u_head.bias.abs().max().item()) == 0.0

    # ------------------------------------------------------------------
    # 2. Strict L1000 Transcriptomic Air Gap
    # ------------------------------------------------------------------
    assert int(model.airgap_mode_id.item()) == 0
    assert model.allow_rna_slot is False
    assert model.router.n_active_slots == 3
    assert len(model.router.experts[0]) == 3

    B_fw = 4
    slots_nan_s4 = torch.randn(B_fw, 4, 256, device=device)
    slots_nan_s4[:, 3] = float("nan")
    avail_3 = torch.tensor([[1.0, 1.0, 1.0, 0.0]], device=device).expand(B_fw, -1)
    dose_fw = torch.full((B_fw,), 1.0, device=device)
    mode_cmpd = torch.zeros(B_fw, dtype=torch.long, device=device)
    is_targ = torch.ones(B_fw, device=device)

    airgap_blocks = 0
    # 2a. Active Slot-4 mask rejected
    try:
        model.encode_perturbation(slots_nan_s4, torch.ones(B_fw, 4, device=device), dose_fw, mode_cmpd, is_targ)
        raise AssertionError("Active Slot 4 must raise ValueError")
    except ValueError as exc:
        assert "AIR-GAP" in str(exc)
        airgap_blocks += 1

    # 2b. Non-zero finite Slot-4 payload rejected
    try:
        model.encode_perturbation(torch.randn(B_fw, 4, 256, device=device), avail_3, dose_fw, mode_cmpd, is_targ)
        raise AssertionError("Non-zero Slot 4 payload must raise ValueError")
    except ValueError as exc:
        assert "AIR-GAP" in str(exc)
        airgap_blocks += 1

    # 2c. Hybrid checkpoint loading rejected
    hyb_sd = {k: v.clone() for k, v in model.state_dict().items()}
    hyb_sd["airgap_mode_id"] = torch.tensor(1, dtype=torch.int64)
    try:
        model.load_state_dict(hyb_sd, strict=True)
        raise AssertionError("Hybrid checkpoint airgap_mode_id=1 must raise ValueError")
    except ValueError as exc:
        assert "AIR-GAP" in str(exc)
        airgap_blocks += 1

    # 2d. Baseline patient RNA rejected by imaging-only SetContextCalibrator
    try:
        model.calibrator.encode_context(
            torch.randn(1, 8, 2 * 128 + 4 + 10 + 1, device=device),
            torch.randn(1, 32, device=device),
            base_rna=torch.randn(1, 64, device=device),
        )
        raise AssertionError("base_rna must raise ValueError when allow_baseline_rna=False")
    except ValueError as exc:
        assert "AIR-GAP" in str(exc)
        airgap_blocks += 1

    # Activate non-trivial trained-like velocity & viability head weights (leaving u_head strictly 0!)
    # so zero-dose anchor, Lyso gradient isolation, OOD contraction, and RK2 transport are non-trivial.
    with torch.no_grad():
        for head in (model.head_nuc, model.head_mito, model.head_aux):
            head.linear.weight.normal_(0.0, 0.08)
            head.linear.bias.normal_(0.0, 0.02)
        model.viability_head[-1].weight.normal_(0.0, 0.15)
        model.viability_head[-1].bias.fill_(0.5)
        model.calibrator.alpha_head.weight.normal_(0.0, 0.15)
        model.priv_head[-1].weight.normal_(0.0, 0.03)

    # ------------------------------------------------------------------
    # 3. Exact Zero-Dose Anchor (d = 0 uM -> ||v|| = 0.0, survival = 1.0000)
    # ------------------------------------------------------------------
    N = 32
    mask_obs = torch.ones(128, device=device)
    mask_obs[list(UNMODELED_LYSO_INDICES)] = 0.0  # Lyso indices 124-127 ([124:128]) unobserved

    x_ctrl = torch.randn(N, 128, device=device)
    x_ctrl[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    c_env = torch.randn(N, 10, device=device)
    slots_batch = torch.randn(N, 4, 256, device=device)
    slots_batch[:, 3] = float("nan")
    avail_batch = torch.tensor([[1.0, 1.0, 1.0, 0.0]], device=device).expand(N, -1)
    mode_batch = torch.zeros(N, dtype=torch.long, device=device)
    targ_batch = torch.ones(N, device=device)
    u_zero_test = torch.randn(N, 128, device=device) * 0.2

    h_d0, g_d0, gs_d0, _ = model.encode_perturbation(
        slots_batch, avail_batch, torch.zeros(N, device=device), mode_batch, targ_batch
    )
    v_d0, _ = model.velocity(
        x_ctrl, mask_obs, torch.full((N,), 0.5, device=device), c_env, h_d0, g_d0, u_zero_test
    )
    surv_d0, _ = model.predict_viability(h_d0, gs_d0, u_zero_test)
    v_d0_norm = float(v_d0.norm().item())
    surv_d0_mean = float(surv_d0.mean().item())
    assert v_d0_norm == 0.0, f"Zero-dose velocity must be identically 0.0, got {v_d0_norm}"
    assert torch.allclose(surv_d0, torch.ones(N, device=device), atol=1e-7), f"Zero-dose survival != 1.0: {surv_d0}"

    # Verify non-zero dose produces non-trivial flow
    h_d1, g_d1, gs_d1, gates_d1 = model.encode_perturbation(
        slots_batch, avail_batch, torch.full((N,), 1.0, device=device), mode_batch, targ_batch
    )
    v_d1, aux_d1 = model.velocity(
        x_ctrl, mask_obs, torch.full((N,), 0.5, device=device), c_env, h_d1, g_d1, u_zero_test
    )
    v_d1_norm = float(v_d1.norm().item())
    assert v_d1_norm > 0.1, f"Active 1.0 uM dose should produce non-zero flow, got ||v||={v_d1_norm}"

    # ------------------------------------------------------------------
    # 4. Runtime Lysosomal Observability Mask Invariance (0 output & 0 gradient bleed)
    # ------------------------------------------------------------------
    x_grad_in = x_ctrl.clone()
    x_grad_in[:, list(UNMODELED_LYSO_INDICES)] = 42.0  # Finite sentinel to measure gradient bleed
    x_grad_in.requires_grad_(True)

    v_clean, _ = model.velocity(
        x_grad_in, mask_obs, torch.full((N,), 0.5, device=device), c_env, h_d1, g_d1, u_zero_test
    )
    lyso_out_max = float(v_clean[:, list(UNMODELED_LYSO_INDICES)].abs().max().item())
    assert lyso_out_max == 0.0, f"Lyso output must be 0.0, got {lyso_out_max}"

    # Mutate Lyso channels drastically and confirm zero change on observed channels [0:124]
    x_mut = x_grad_in.detach().clone()
    x_mut[:, list(UNMODELED_LYSO_INDICES)] = -9999.0
    v_mut, _ = model.velocity(
        x_mut, mask_obs, torch.full((N,), 0.5, device=device), c_env, h_d1, g_d1, u_zero_test
    )
    obs_diff_max = float((v_clean.detach()[:, :124] - v_mut[:, :124]).abs().max().item())
    assert obs_diff_max == 0.0, f"Lyso mutation altered observed channels by {obs_diff_max}"

    # Backward gradient bleed audit
    model.zero_grad(set_to_none=True)
    v_clean[:, :124].pow(2).mean().backward()
    assert x_grad_in.grad is not None
    lyso_grad_bleed = float(x_grad_in.grad[:, list(UNMODELED_LYSO_INDICES)].abs().max().item())
    obs_grad_norm = float(x_grad_in.grad[:, :124].norm().item())
    assert lyso_grad_bleed == 0.0, f"Non-zero gradient bleed into masked Lyso channels: {lyso_grad_bleed}"
    assert obs_grad_norm > 0.0, "Expected non-zero gradient on observed channels"

    # ------------------------------------------------------------------
    # 5. Ridge-Regularized Mahalanobis OOD Contraction
    # ------------------------------------------------------------------
    model.eval()
    u_train = torch.randn(48, 128, device=device) * 0.4
    ood_stats = model.calibrator.fit_ood_manifold(u_train, ridge=0.1, q=0.90)

    u_id = u_train.mean(dim=0, keepdim=True)  # Center of training context manifold
    u_far_ood = u_id + 12.0  # Far-OOD synthetic patient context

    tau_id_t, dm_id_t = model.calibrator.mahalanobis_trust_gate(u_id)
    tau_ood_t, dm_ood_t = model.calibrator.mahalanobis_trust_gate(u_far_ood)
    tau_id, dm_id = float(tau_id_t.item()), float(dm_id_t.item())
    tau_ood, dm_ood = float(tau_ood_t.item()), float(dm_ood_t.item())

    v_probe = torch.randn(1, 128, device=device) * mask_obs
    r_priv_probe = torch.randn(1, 128, device=device) * 0.25 * mask_obs
    _, cal_id = model.calibrator.calibrate_velocity(v_probe, u_id, r_priv_probe, use_eb_shrink=True)
    v_cal_ood, cal_ood = model.calibrator.calibrate_velocity(v_probe, u_far_ood, r_priv_probe, use_eb_shrink=True)
    alpha_dev_id = float((cal_id["alpha_cal"] - 1.0).abs().max().item())
    alpha_dev_ood = float((cal_ood["alpha_cal"] - 1.0).abs().max().item())
    ood_identity_err = float((v_cal_ood - v_probe).abs().max().item())

    assert tau_id > 0.95, f"Expected in-domain tau ~ 1.0, got {tau_id}"
    assert tau_ood < 1e-4, f"Expected far-OOD tau -> 0.0, got {tau_ood}"
    assert alpha_dev_id > 0.05 and alpha_dev_ood < 1e-4, f"Expected OOD A_s^cal -> I, got dev={alpha_dev_ood}"
    assert ood_identity_err < 1e-4, f"Far-OOD calibrated velocity did not contract to v_shared: err={ood_identity_err}"

    # ------------------------------------------------------------------
    # 6. Real K = 12 Midpoint RK2 Single-Cell ODE Transport (N = 32) + ED + Disentanglement Loss
    # ------------------------------------------------------------------
    raw_geom = torch.rand(1, N, 4, device=device) + 0.5
    pop_desc = torch.randn(1, 32, device=device) * 0.3
    ctx = model.calibrate_patient_context(
        x_ctrl.unsqueeze(0),
        mask_obs,
        pop_desc,
        raw_geom=raw_geom,
        c_env=c_env.unsqueeze(0),
    )
    cf = model.predict_counterfactual(
        x_0=x_ctrl,
        mask_s=mask_obs,
        c_env=c_env,
        slots=slots_batch,
        avail_mask=avail_batch,
        dose_uM=torch.full((N,), 1.0, device=device),
        mode_id=mode_batch,
        is_targeting=targ_batch,
        ctx=ctx,
        n_steps=12,
        fill_unobserved_nan=True,
    )

    assert cf.x_pred.shape == (N, 128)
    assert torch.isfinite(cf.x_pred[:, :124]).all()
    assert torch.isnan(cf.x_pred[:, list(UNMODELED_LYSO_INDICES)]).all(), "Lyso indices 124-127 ([124:128]) must be stamped NaN"
    assert cf.ode_curvature is not None and math.isfinite(float(cf.ode_curvature.item()))

    x0_obs_np = x_ctrl[:, :124].detach().cpu().numpy()
    x1_obs_np = cf.x_pred[:, :124].detach().cpu().numpy()
    mean_disp = float(np.linalg.norm(x1_obs_np - x0_obs_np, axis=1).mean())
    ed_self = unbiased_energy_distance(x1_obs_np, x1_obs_np)
    ed_shift = unbiased_energy_distance(x0_obs_np, x1_obs_np)
    assert mean_disp > 1e-3 and math.isfinite(ed_self) and ed_self >= 0.0 and ed_shift > 0.0

    # Shared-private disentanglement loss check
    dis_loss = shared_private_disentanglement_loss(aux_d1, gates_d1)
    assert torch.isfinite(dis_loss) and float(dis_loss.item()) >= 0.0

    elapsed = time.perf_counter() - t0
    results = {
        "total_params": total_params,
        "active_params": active_params,
        "inactive_u_head_params": u_head_params,
        "dose_params": dose_params,
        "router_params": router_params,
        "cal_active_params": cal_active_params,
        "backbone_params": backbone_params,
        "airgap_mode_id": int(model.airgap_mode_id.item()),
        "n_active_slots": model.router.n_active_slots,
        "airgap_blocks_verified": airgap_blocks,
        "zero_dose_v_norm": v_d0_norm,
        "zero_dose_survival": surv_d0_mean,
        "active_dose_v_norm": v_d1_norm,
        "lyso_out_max": lyso_out_max,
        "lyso_obs_diff_max": obs_diff_max,
        "lyso_grad_bleed": lyso_grad_bleed,
        "ood_r90": ood_stats["r90"],
        "tau_in_domain": tau_id,
        "d_mahal_in_domain": dm_id,
        "tau_far_ood": tau_ood,
        "d_mahal_far_ood": dm_ood,
        "ood_alpha_dev": alpha_dev_ood,
        "ood_identity_err": ood_identity_err,
        "n_cells": N,
        "ode_steps": 12,
        "ode_mean_displacement": mean_disp,
        "ode_curvature": float(cf.ode_curvature.item()),
        "survival_mean_1uM": float(cf.survival_ratio_pred.mean().item()),
        "ed_ctrl_vs_pred": ed_shift,
        "ed_pred_self": ed_self,
        "disentanglement_loss": float(dis_loss.item()),
        "elapsed_sec": elapsed,
    }

    if verbose:
        bar = "=" * 78
        print(bar)
        print("MorphoFlow-Pre Real-Model CPU Demo (Zero Data Downloads, K=12 RK2 ODE)")
        print(bar)
        print(
            f"[1/6] Parameter accounting : {active_params:,} active diagonal-SPD + "
            f"{u_head_params:,} inactive zero-init u_head = {total_params:,} total"
        )
        print(
            f"      Module breakdown     : dose={dose_params:,} | router={router_params:,} | "
            f"cal_active={cal_active_params:,} | DiT+heads={backbone_params:,}"
        )
        print(
            f"[2/6] Strict L1000 air-gap : airgap_mode_id={results['airgap_mode_id']} | "
            f"allow_rna_slot={model.allow_rna_slot} | n_active_slots={model.router.n_active_slots} | "
            f"{airgap_blocks}/4 adversarial probes blocked"
        )
        print(
            f"[3/6] Zero-dose anchor     : d=0 uM -> ||v||={v_d0_norm:.6f}, survival={surv_d0_mean:.4f} | "
            f"d=1 uM -> ||v||={v_d1_norm:.4f}"
        )
        print(
            f"[4/6] Lyso [124:128] mask  : out_max={lyso_out_max:.1e} | obs_mut_diff={obs_diff_max:.1e} | "
            f"grad_bleed={lyso_grad_bleed:.1e}"
        )
        print(
            f"[5/6] Mahalanobis OOD      : ID (d_M={dm_id:.2f} -> tau={tau_id:.4f}, |alpha-1|={alpha_dev_id:.3f}) | "
            f"Far-OOD (d_M={dm_ood:.2f} -> tau={tau_ood:.2e}, |A_cal-I|={ood_identity_err:.2e})"
        )
        print(
            f"[6/6] K=12 RK2 ODE (N={N})  : disp={mean_disp:.4f} | curv={results['ode_curvature']:.4f} | "
            f"surv={results['survival_mean_1uM']:.4f} | Lyso=100% NaN"
        )
        print(
            f"      Metrics & loss       : Unbiased ED(ctrl, pred)={ed_shift:.4f} (self={ed_self:.4f}) | "
            f"L_disentangle={results['disentanglement_loss']:.5f}"
        )
        print(f"ALL 6 ARCHITECTURAL & ODE INVARIANTS VERIFIED ON CPU in {elapsed:.2f} s!")
        print(bar)

    return results


def main() -> int:
    run_quick_cpu_demo(verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
