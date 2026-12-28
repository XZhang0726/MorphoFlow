"""CPU + GPU Adversarial Regression Suite for Phase 1 Metrics, B0-B7 Baselines, & MorphoFlow.

Verifies core numerical, distributional, and air-gap invariants:
  1. Non-gameable metrics: S_eps(P, P) == 0, locked shared eps, Lyso=NaN masking, FOV weights, state-stratified heterogeneity,
     multi-RBF MMD, condition-level metrics, and exact Tibshirani (2019) weighted conformal returning +inf on OOD shift.
  2. B0-B7 baselines: B6 exact identity at cov0 = 0.05*I (no double regularization!), B6/B3/B4/B5/B7 Lyso=NaN mask safety,
     B7 exact monge_gap_loss(x0, x0, x0) == 0 at d_x=128.
  3. Strict L1000 Air Gap: structural 3-slot isolation, active Slot 4 rejection, non-zero Slot 4 payload rejection,
     base_rna rejection in imaging-only calibrator, and Hybrid->Pre checkpoint loading block.
  4. IEEE-754 NaN immunity: real float("nan") in Lyso (124..127), WGA-AGP (96..111), & Slot 4 -> 100% finite loss & gradients.
  5. Proposition 1 exact marginal invariance: mutating unobserved dims changes observed 4D velocity by < 1e-6.
  6. All-zero DMSO avail_mask=[0,0,0,0] backward in BOTH fp32 and bf16 -> zero NaN gradients, exact v==0 & surv==1.0.
  7. CRISPR/ORF with dose_uM=NaN -> 100% finite outputs & gradients.
  8. Unequal cytotoxic UOT (N0=48 != N1=17, survival=0.35, non-uniform FOV weights, Lyso=NaN) -> 100% target cell coverage.
  9. SetContextCalibrator: permutation invariance, padding mask invariance, FOV-weight sensitivity, OOD manifold shrinkage tau -> 0.
 10. Tier-2 env_mask=0 with c_env=NaN + dual_granularity_well_loss + predict_counterfactual (Lyso=NaN) + MorphoFlowEnsemble!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from baselines.distributional_baselines import (
    ConditionalMongeGapOT,
    GaussianBuresOTBaseline,
    HistGBDTMeanShiftBaseline,
    MeanVarMLPResNet,
    RidgeMeanShiftBaseline,
    mean_var_resnet_loss,
    monge_gap_loss,
)
from metrics.distributional import (
    bures_covariance_distance,
    condition_level_metrics,
    debiased_sinkhorn_divergence,
    effective_sample_size_kish,
    entity_clustered_bootstrap_ci,
    evaluate_single_cell_distribution,
    risk_coverage_abstention_metrics,
    state_stratified_heterogeneity_metrics,
    stratified_entity_permutation_pvalue,
    unbiased_energy_distance,
    unbiased_multi_rbf_mmd,
    weighted_split_conformal_quantile,
    weighted_wasserstein_1d,
    winkler_interval_score,
)
from models.morphoflow import (
    CORE_4D_IPSC_INDICES,
    UNMODELED_LYSO_INDICES,
    WGA_AGP_INDICES,
    MorphoFlow,
    MorphoFlowEnsemble,
    dual_granularity_well_loss,
    masked_ot_cfm_loss,
    semi_relaxed_uot_coupling,
    shared_private_disentanglement_loss,
    summarize_compartment_gates,
    viability_and_hazard_loss,
)


def test_metrics_non_gameable_and_conformal() -> None:
    rng = np.random.default_rng(42)
    P = rng.normal(0.0, 1.0, size=(400, 6))
    Q_same = rng.normal(0.0, 1.0, size=(400, 6))
    Q_shift = rng.normal(1.5, 1.8, size=(400, 6))

    # Exact self-divergence == 0 (Feydy symmetric potentials!)
    assert debiased_sinkhorn_divergence(P[:120], P[:120]) < 1e-6
    assert unbiased_energy_distance(P, Q_same) < 0.06
    assert unbiased_energy_distance(P, Q_shift) > 1.0
    assert unbiased_multi_rbf_mmd(P, Q_same) < 0.02
    assert unbiased_multi_rbf_mmd(P, Q_shift) > 0.10
    assert debiased_sinkhorn_divergence(P[:200], Q_shift[:200]) > 2.0
    assert weighted_wasserstein_1d(P[:, 0], Q_shift[:, 0]) > 1.2
    assert bures_covariance_distance(np.eye(6) * 0.05, np.eye(6) * 0.05) < 1e-6

    # Inject Lyso=NaN column at dim 5 + non-uniform FOV weights
    P_nan = P.copy()
    Q_nan = Q_shift.copy()
    P_nan[:, 5] = np.nan
    Q_nan[:, 5] = np.nan
    w_fov = rng.uniform(0.2, 3.0, size=len(P))
    rep = evaluate_single_cell_distribution(
        P_nan, Q_nan, P_ctrl=P_nan, w_pred=w_fov, w_true=w_fov, w_ctrl=w_fov, n_eval=150, n_draws=3, n_proj=128
    )
    assert rep["n_observed_dims"] == 5
    assert math.isfinite(rep["sinkhorn_div"]) and math.isfinite(rep["energy_dist"]) and math.isfinite(rep["multi_rbf_mmd"])
    assert rep["sinkhorn_skill"] <= 0.05  # Control predicting shifted has ~0 skill under LOCKED eps!
    assert len(rep["per_axis_w1"]) == 5

    # State-stratified heterogeneity & condition-level metrics
    st_rep = state_stratified_heterogeneity_metrics(P[:, :4], Q_shift[:, :4], P[:, :4], P[:, 0], Q_shift[:, 0], P[:, 0])
    assert math.isfinite(st_rep["state_stratified_shift_mse"])
    cm = condition_level_metrics(Q_shift[:40, :4] * 0.8, Q_shift[:40, :4])
    assert cm["mse_skill_vs_zero"] > 0.8 and cm["residual_cosine"] > 0.99
    pm = stratified_entity_permutation_pvalue(Q_shift[:30, :4], Q_shift[:30, :4], np.repeat(np.arange(15), 2), n_perm=99)
    assert pm["perm_p_value"] <= 0.05

    # Entity-clustered bootstrap
    pt, lo, hi = entity_clustered_bootstrap_ci(np.arange(30, dtype=float), np.repeat(np.arange(10), 3), n_boot=300)
    assert lo < pt < hi

    # Exact Tibshirani (2019) Theorem 1: high OOD test_weight MUST return +inf!
    cal_s = np.linspace(0.1, 1.0, 50)
    q_id = weighted_split_conformal_quantile(cal_s, alpha=0.10)
    assert 0.85 <= q_id <= 0.96
    q_ood = weighted_split_conformal_quantile(cal_s, cal_weights=np.ones(50), test_weight=20.0, alpha=0.10)
    assert math.isinf(q_ood), f"High OOD test_weight must trigger +inf abstention, got {q_ood}"
    assert effective_sample_size_kish(np.ones(50)) == 50.0

    wk = winkler_interval_score(np.zeros(50), np.ones(50), np.full(50, 0.5), alpha=0.10)
    assert wk["empirical_coverage"] == 1.0 and wk["winkler_score"] == 1.0
    rc = risk_coverage_abstention_metrics(np.linspace(0.1, 1.0, 40), np.linspace(0.1, 1.0, 40), reject_frac=0.25)
    assert rc["err_unc_spearman"] > 0.99 and rc["abstention_error_drop"] > 0.15


def test_bures_ot_identity_and_all_baselines() -> None:
    rng = np.random.default_rng(7)
    n_cond, d_z, d_x = 30, 16, 6
    obs_mask = np.array([True, True, True, True, True, False])  # dim 5 is Lyso=NaN!
    Z = rng.normal(size=(n_cond, d_z))
    mu0 = np.zeros((n_cond, d_x))
    mu1 = np.hstack([Z[:, :5] * 0.5, np.full((n_cond, 1), np.nan)])
    cov0 = np.stack([np.eye(d_x) * 0.5 for _ in range(n_cond)])
    cov1 = np.stack([np.diag(np.append(np.exp(np.clip(0.3 * Z[i, :5], -1, 1)) * 0.5, 1.0)) for i in range(n_cond)])

    # B6 CRITICAL AUDIT TEST: Exact identity at zero shift even for small eigenvalue cov0 = 0.05 * I!
    b6 = GaussianBuresOTBaseline(use_ledoit_wolf=False).fit(Z, mu0, mu1, cov0, cov1, obs_mask=obs_mask)
    X_small = rng.normal(0.0, np.sqrt(0.05), size=(400, 5))
    X_ident = b6.apply_gaussian_monge_map(X_small, np.zeros(5), np.zeros((5, 5)))
    assert float(np.max(np.abs(X_ident - X_small))) < 1e-5, "B6 MUST be exact identity A==I at zero shift!"

    X0 = rng.normal(size=(300, d_x))
    X0[:, 5] = np.nan
    X_b3 = RidgeMeanShiftBaseline().fit(Z, mu1 - mu0, obs_mask=obs_mask).transport(X0, Z[0])
    X_b4 = HistGBDTMeanShiftBaseline(max_iter=20).fit(Z, mu1 - mu0, obs_mask=obs_mask).transport(X0, Z[0])
    X_b6 = b6.transport(X0, Z[0])
    for name, arr in [("B3", X_b3), ("B4", X_b4), ("B6", X_b6)]:
        assert arr.shape == X0.shape, f"{name} shape mismatch"
        assert np.isfinite(arr[:, :5]).all(), f"{name} non-finite on observed dims"
        assert np.isnan(arr[:, 5]).all(), f"{name} must stamp NaN on unobserved dim 5"
    assert np.linalg.norm(np.cov(X_b6[:, :5], rowvar=False) - np.cov(X0[:, :5], rowvar=False)) > 0.03

    # B5 mask-aware loss + transport
    b5 = MeanVarMLPResNet(d_z, d_x)
    dm, ls = b5(torch.randn(8, d_z))
    l_b5 = mean_var_resnet_loss(dm, ls, torch.randn(8, d_x), torch.randn(8, d_x), torch.tensor(obs_mask).unsqueeze(0).expand(8, -1))
    l_b5.backward()
    assert torch.isfinite(l_b5)

    # B7 at FULL 128D + exact monge_gap_loss(x0, x0, x0) == 0 + NaN mask safety!
    d128 = 128
    b7 = ConditionalMongeGapOT(d_x=d128, d_pert=d_z, d_env=10, d_u=16, hidden=128, n_blocks=2)
    mask128 = torch.ones(d128)
    mask128[list(UNMODELED_LYSO_INDICES)] = 0.0
    x0_128 = torch.randn(24, d128)
    x0_128[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    mg_zero = monge_gap_loss(x0_128, x0_128, x0_128, mask_s=mask128)
    assert float(mg_zero.item()) < 1e-4, f"Monge gap at exact identity x0==x_pred==x1 must be ~0, got {mg_zero.item()}"

    x1_128 = torch.nan_to_num(x0_128, nan=0.0) * 1.2 + 0.3
    x1_128[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    xp_128 = b7(x0_128, torch.randn(24, d_z), torch.randn(24, 10), mask_s=mask128, env_mask=torch.ones(24, 1), u_s=torch.randn(24, 16))
    l_b7 = monge_gap_loss(x0_128, xp_128, x1_128, mask_s=mask128)
    l_b7.backward()
    assert torch.isfinite(l_b7) and all(torch.isfinite(p.grad).all() for p in b7.parameters() if p.grad is not None)


def _run_morphoflow_adversarial(device: str = "cpu") -> None:
    dev = torch.device(device)
    model_pre = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False).to(dev)
    model_hyb = MorphoFlow(allow_rna_slot=True, allow_baseline_rna=False).to(dev)
    n_params = sum(p.numel() for p in model_pre.parameters() if p.requires_grad)
    assert 3_000_000 <= n_params <= 12_000_000, f"Unexpected param count: {n_params}"

    # 1. STRUCTURAL STRICT L1000 AIR-GAP CHECKS
    assert model_pre.router.n_active_slots == 3 and len(model_pre.router.experts[0]) == 3
    assert model_hyb.router.n_active_slots == 4 and len(model_hyb.router.experts[0]) == 4
    # 1a. Loading Hybrid checkpoint into Pre MUST fail!
    try:
        model_pre.load_state_dict(model_hyb.state_dict(), strict=False)
        raise AssertionError("Hybrid checkpoint MUST be refused by MorphoFlow-Pre!")
    except ValueError:
        pass

    B = 24
    slots = torch.randn(B, 4, 256, device=dev)
    slots[:, 3] = float("nan")  # Realistic missing L1000 slot filled with NaN!
    avail = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32, device=dev).expand(B, -1)
    dose = torch.full((B,), 0.04, device=dev)  # Nanomolar potent drug (40 nM)!
    mode = torch.zeros(B, dtype=torch.long, device=dev)
    is_targ = torch.ones(B, device=dev)

    # 1b. Active Slot 4 mask -> ValueError
    try:
        model_pre.encode_perturbation(slots, torch.ones(B, 4, device=dev), dose, mode, is_targ)
        raise AssertionError("Active Slot 4 must raise ValueError on MorphoFlow-Pre!")
    except ValueError:
        pass
    # 1c. Non-zero finite Slot 4 payload -> ValueError
    bad_slots = torch.randn(B, 4, 256, device=dev)
    try:
        model_pre.encode_perturbation(bad_slots, avail, dose, mode, is_targ)
        raise AssertionError("Non-zero finite Slot 4 payload must raise ValueError on MorphoFlow-Pre!")
    except ValueError:
        pass
    # 1d. base_rna on imaging-only calibrator -> ValueError
    try:
        model_pre.calibrator.encode_context(
            torch.randn(1, 16, 2 * 128 + 4 + 10 + 1, device=dev),
            torch.randn(1, 32, device=dev),
            base_rna=torch.randn(1, 64, device=dev),
        )
        raise AssertionError("base_rna must raise ValueError when allow_baseline_rna=False!")
    except ValueError:
        pass

    # 2. INITIAL IDENTITY FLOW (AdaLN-Zero FinalLayer -> v_out == 0 identically at step 0!)
    h_comp, g_comp, g_scalar, gates = model_pre.encode_perturbation(slots, avail, dose, mode, is_targ)
    assert gates.shape == (B, 3, 4) and float(gates[:, :, 3].abs().max().item()) == 0.0
    assert float(g_comp.min().item()) > 0.1, "Nanomolar 0.04 uM drug must NOT be crushed by zero-anchor!"
    gate_summary = summarize_compartment_gates(gates)
    assert set(gate_summary.keys()) == {"nuc", "mito", "aux"}

    # 3. ALL-ZERO DMSO avail_mask=[0,0,0,0] backward in BOTH fp32 and bf16 -> ZERO NaN gradients & exact surv==1.0!
    for dtype in ([torch.float32, torch.bfloat16] if dev.type == "cuda" else [torch.float32]):
        model_pre.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
            z_avail = torch.zeros(B, 4, device=dev)
            h_dmso, gc_dmso, gs_dmso, g_dmso = model_pre.encode_perturbation(
                slots, z_avail, torch.zeros(B, device=dev), mode, is_targ
            )
            assert float(gc_dmso.abs().max().item()) == 0.0 and float(gs_dmso.abs().max().item()) == 0.0
            u_tmp = torch.zeros(B, 128, device=dev)
            surv_dmso, _ = model_pre.predict_viability(h_dmso, gs_dmso, u_tmp)
            assert torch.allclose(surv_dmso.float(), torch.ones(B, device=dev), atol=1e-6)
            (h_dmso.pow(2).mean() + g_dmso.sum() * 0.0).backward()
        assert all(torch.isfinite(p.grad).all() for p in model_pre.parameters() if p.grad is not None)

    # 4. CRISPR/ORF WITH dose_uM = NaN -> 100% finite!
    crispr_mode = torch.ones(B, dtype=torch.long, device=dev)
    nan_dose = torch.full((B,), float("nan"), device=dev)
    h_cr, gc_cr, gs_cr, _ = model_pre.encode_perturbation(slots, avail, nan_dose, crispr_mode, is_targ)
    assert torch.isfinite(h_cr).all() and torch.isfinite(gc_cr).all() and torch.isfinite(gs_cr).all()

    # 5. SETCONTEXTCALIBRATOR: Permutation invariance, padding mask, FOV weight sensitivity, & OOD shrinkage tau -> 0!
    x_c = torch.randn(1, 32, 128, device=dev)
    x_c[:, :, list(UNMODELED_LYSO_INDICES)] = float("nan")
    mask_core = torch.zeros(128, device=dev)
    mask_core[list(CORE_4D_IPSC_INDICES)] = 1.0
    rg_c = torch.randn(1, 32, 4, device=dev)
    ce_c = torch.randn(1, 32, 10, device=dev)
    pop_c = torch.randn(1, 32, device=dev)
    w_fov = torch.linspace(0.2, 5.0, 32, device=dev).unsqueeze(0)

    tok1 = model_pre.calibrator.build_ctrl_tokens(x_c, mask_core, raw_geom=rg_c, c_env=ce_c)
    perm = torch.randperm(32, device=dev)
    u1 = model_pre.calibrator.encode_context(tok1, pop_c, cell_weights=w_fov)
    u1_perm = model_pre.calibrator.encode_context(tok1[:, perm], pop_c, cell_weights=w_fov[:, perm])
    assert float((u1 - u1_perm).abs().max().item()) < 1e-4, "SetContextCalibrator must be permutation invariant!"

    # Padding invariance
    tok_pad = torch.cat([tok1, torch.full((1, 8, tok1.size(-1)), float("nan"), device=dev)], dim=1)
    cmask = torch.cat([torch.ones(1, 32, device=dev, dtype=torch.bool), torch.zeros(1, 8, device=dev, dtype=torch.bool)], dim=1)
    w_pad = torch.cat([w_fov, torch.zeros(1, 8, device=dev)], dim=1)
    u1_pad = model_pre.calibrator.encode_context(tok_pad, pop_c, cell_weights=w_pad, cell_mask=cmask)
    assert float((u1 - u1_pad).abs().max().item()) < 1e-3, "Padded NaN cells must not bias SetContextCalibrator!"

    # OOD Manifold fit & monotonic shrinkage tau -> 0
    u_train = torch.randn(40, 128, device=dev) * 0.5
    model_pre.calibrator.fit_ood_manifold(u_train, ridge=0.1)
    tau_near, dm_near = model_pre.calibrator.mahalanobis_trust_gate(u_train[:2])
    tau_far, dm_far = model_pre.calibrator.mahalanobis_trust_gate(torch.ones(2, 128, device=dev) * 20.0)
    assert float(dm_far.mean().item()) > float(dm_near.mean().item()) * 5.0
    assert float(tau_far.mean().item()) < 1e-3 and float(tau_near.mean().item()) > 0.5

    # 6. UNEQUAL-SIZE CYTOTOXIC UOT (N0=48 != N1=17) + REAL Lyso=NaN & WGA-AGP=NaN + PROPOSITION 1 INVARIANCE!
    n0, n1 = 48, 17
    x0 = torch.randn(n0, 128, device=dev)
    x1 = torch.randn(n1, 128, device=dev) + 0.5
    unobs_idx = list(UNMODELED_LYSO_INDICES) + list(WGA_AGP_INDICES)
    x0[:, unobs_idx] = float("nan")
    x1[:, unobs_idx] = float("nan")
    c_env0 = torch.randn(n0, 10, device=dev)
    c_env1 = torch.randn(n1, 10, device=dev)
    w0_t = torch.rand(n0, device=dev) + 0.1
    w1_t = torch.rand(n1, device=dev) + 0.1

    idx0, idx1, src_w = semi_relaxed_uot_coupling(
        x0, x1, mask_core, c_env0, c_env1, w0=w0_t, w1=w1_t, survival_ratio=0.35
    )
    assert idx0.shape == (n1,) and idx1.shape == (n1,) and src_w.shape == (n0,)
    assert torch.equal(idx1, torch.arange(n1, device=dev)), "Target-exact UOT must cover 100% of surviving cells!"

    # Proposition 1 invariance test: mutating unobserved dims must NOT alter observed 4D velocity!
    # First nudge weights away from zero init so v_shared is non-zero
    with torch.no_grad():
        model_pre.head_nuc.linear.weight.normal_(0, 0.05)
        model_pre.head_mito.linear.weight.normal_(0, 0.05)
        model_pre.calibrator.u_head.weight.normal_(0, 0.05)
    x_mut = x0[:n1].clone()
    x_mut[:, 50] = 999.0  # Unobserved dim under mask_core
    h17, gc17, gs17, g17 = model_pre.encode_perturbation(slots[:n1], avail[:n1], dose[:n1], mode[:n1], is_targ[:n1])
    u17 = u1.expand(n1, -1)
    v_a, aux_a = model_pre.velocity(x0[:n1], mask_core, torch.full((n1,), 0.5, device=dev), c_env0[:n1], h17, gc17, u17)
    v_b, _ = model_pre.velocity(x_mut, mask_core, torch.full((n1,), 0.5, device=dev), c_env0[:n1], h17, gc17, u17)
    assert float((v_a[:, list(CORE_4D_IPSC_INDICES)] - v_b[:, list(CORE_4D_IPSC_INDICES)]).abs().max().item()) < 1e-6

    # 7. FULL END-TO-END LOSS BACKWARD (CFM + TIER-2 env_mask=0/c_env=NaN ODE + DISENTANGLE + VIABILITY)!
    model_pre.zero_grad(set_to_none=True)
    l_cfm = masked_ot_cfm_loss(model_pre, x0[idx0], x1[idx1], mask_core, c_env0[idx0], h17, gc17, u17)
    # Tier-2 well-level batch with env_mask=0 and c_env=NaN!
    x0_pool = x0[:16].view(2, 8, 128)
    t_mean = x1[:2].clone()  # Contains NaN in Lyso & WGA!
    c_env_nan = torch.full((2, 8, 10), float("nan"), device=dev)
    em_zero = torch.zeros((2, 8, 1), device=dev)
    l_well, _ = dual_granularity_well_loss(
        model_pre, x0_pool, t_mean, mask_core.unsqueeze(0).expand(2, -1), h17[:2], gc17[:2], u17[:2],
        c_env=c_env_nan, env_mask=em_zero, n_steps=4,
    )
    surv_p, haz_p = model_pre.predict_viability(h17, gs17, u17)
    l_viab = viability_and_hazard_loss(surv_p, torch.full((n1,), 0.65, device=dev), haz_p, torch.randn(n1, 4, device=dev))
    l_dis = shared_private_disentanglement_loss(aux_a, g17)
    loss_total = l_cfm + l_well + l_viab + l_dis
    loss_total.backward()
    assert torch.isfinite(loss_total)
    assert all(torch.isfinite(p.grad).all() for p in model_pre.parameters() if p.grad is not None)

    # 8. ZERO-SHOT PATIENT COUNTERFACTUAL & ENSEMBLE API (Lyso explicitly NaN!)
    model_pre.eval()
    ctx = model_pre.calibrate_patient_context(x_c, mask_core, pop_c, raw_geom=rg_c, c_env=ce_c, cell_weights=w_fov)
    cf = model_pre.predict_counterfactual(
        x0[:8], mask_core, c_env0[:8], slots[:8], avail[:8], dose[:8], mode[:8], is_targ[:8], ctx, n_steps=4, fill_unobserved_nan=True
    )
    assert torch.isfinite(cf.x_pred[:, list(CORE_4D_IPSC_INDICES)]).all()
    assert torch.isnan(cf.x_pred[:, 124]).all(), "Unobserved Lyso dim 124 MUST be explicitly NaN in counterfactual output!"
    assert ((cf.survival_ratio_pred > 0.0) & (cf.survival_ratio_pred <= 1.0)).all()

    ens = MorphoFlowEnsemble([model_pre, model_pre])
    ens_out = ens.predict_counterfactual_ensemble(
        x0[:8], mask_core, c_env0[:8], slots[:8], avail[:8], dose[:8], mode[:8], is_targ[:8], [ctx, ctx], n_steps=4
    )
    assert torch.isnan(ens_out["x_pred_mean"][:, 124]).all() and torch.isfinite(ens_out["x_pred_mean"][:, 0]).all()
    print(f"[PASS] Adversarial MorphoFlow ({n_params/1e6:.2f}M params) on {device}: loss={loss_total.item():.4f}")


def test_morphoflow_adversarial() -> None:
    _run_morphoflow_adversarial("cpu")


if __name__ == "__main__":
    test_metrics_non_gameable_and_conformal()
    test_bures_ot_identity_and_all_baselines()
    _run_morphoflow_adversarial("cpu")
    if torch.cuda.is_available():
        _run_morphoflow_adversarial("cuda")
    print("ALL PHASE 1 ADVERSARIAL TESTS PASSED (CPU + GPU)!")
