"""Comprehensive Offline CPU Reproducibility Pytest Suite for MorphoFlow-Pre.

Runs 100% offline on laptop CPU with zero external data downloads and verifies:
  1. Exact parameter accounting (3,938,284 active diagonal-SPD + 132,096 inactive u_head = 4,070,380 total)
     and exact zero-gradient quadratic stationary point of `SetContextCalibrator.u_head`.
  2. Strict L1000 transcriptomic air gap (`airgap_mode_id == 0`, 3 active slots, active/payload/checkpoint/base_rna blocks).
  3. Exact zero-dose anchor (`d = 0 uM -> ||v|| = 0.0, survival = 1.0000`) and CRISPR/ORF `dose_uM = NaN` safety.
  4. Runtime lysosomal observability mask invariance (lysosomal indices `124–127` / `[124:128]` masked -> 0.0 output, 0.0 mutation bleed,
     0.0 input-gradient bleed, IEEE-754 NaN immunity).
  5. Ridge-regularized Mahalanobis OOD contraction (`fit_ood_manifold` -> in-domain tau ~ 1.0, far-OOD tau -> 0.0 => A_s^cal -> I).
  6. Real `K = 12` Midpoint RK2 single-cell ODE transport (`N = 32` colony cells) + unbiased Energy Distance +
     `shared_private_disentanglement_loss` finite backward gradients.
  7. Synced benchmark JSONs (7 + extraction manifest), publication CSVs (8 tables + SHA-256 checksums),
     `100% Lyso = NaN` invariants, Failure Modes 1-3, and YAML/TOML packaging integrity.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.quick_cpu_demo import run_quick_cpu_demo
from examples.verify_synced_results import verify_all
from metrics.distributional import unbiased_energy_distance
from models.morphoflow import (
    UNMODELED_LYSO_INDICES,
    MorphoFlow,
    masked_ot_cfm_loss,
    shared_private_disentanglement_loss,
)

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None


def test_exact_parameter_accounting_and_u_head_stationary_point() -> None:
    """Verify exact 3,938,284 active + 132,096 inactive u_head = 4,070,380 total params & zero-grad stationary point."""
    torch.manual_seed(0)
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)

    total_params = sum(p.numel() for p in model.parameters())
    u_head_params = sum(p.numel() for p in model.calibrator.u_head.parameters())
    active_params = total_params - u_head_params

    dose_params = sum(p.numel() for p in model.dose_enc.parameters())
    router_params = sum(p.numel() for p in model.router.parameters())
    cal_active = sum(p.numel() for p in model.calibrator.parameters()) - u_head_params
    backbone_params = active_params - (dose_params + router_params + cal_active)

    assert total_params == 4_070_380
    assert u_head_params == 132_096
    assert active_params == 3_938_284
    assert dose_params == 7_140
    assert router_params == 723_507
    assert cal_active == 380_128
    assert backbone_params == 2_827_509

    # u_head starts identically zero and sits at an exact zero-gradient stationary point of quadratic U U^T!
    assert float(model.calibrator.u_head.weight.abs().max().item()) == 0.0
    assert float(model.calibrator.u_head.bias.abs().max().item()) == 0.0

    v_shared = torch.randn(8, 128)
    u_s = torch.randn(8, 128)
    r_priv = torch.randn(8, 128)
    v_cal, _ = model.calibrator.calibrate_velocity(v_shared, u_s, r_priv, use_eb_shrink=False)
    v_cal.pow(2).mean().backward()
    assert model.calibrator.u_head.weight.grad is not None
    assert float(model.calibrator.u_head.weight.grad.abs().max().item()) == 0.0
    assert float(model.calibrator.u_head.bias.grad.abs().max().item()) == 0.0


def test_strict_l1000_airgap() -> None:
    """Verify 3-slot structural isolation and all four strict L1000 air-gap ValueError traps."""
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)
    assert int(model.airgap_mode_id.item()) == 0
    assert model.allow_rna_slot is False
    assert model.router.n_active_slots == 3
    assert len(model.router.experts[0]) == 3

    B = 4
    slots = torch.randn(B, 4, 256)
    slots[:, 3] = float("nan")
    avail_ok = torch.tensor([[1.0, 1.0, 1.0, 0.0]]).expand(B, -1)
    dose = torch.ones(B)
    mode = torch.zeros(B, dtype=torch.long)
    targ = torch.ones(B)

    # Active Slot-4 mask blocked
    with pytest.raises(ValueError, match="AIR-GAP"):
        model.encode_perturbation(slots, torch.ones(B, 4), dose, mode, targ)

    # Non-zero finite Slot-4 payload blocked even with avail_mask[:, 3] == 0
    with pytest.raises(ValueError, match="AIR-GAP"):
        model.encode_perturbation(torch.randn(B, 4, 256), avail_ok, dose, mode, targ)

    # Hybrid checkpoint blocked
    hyb_sd = {k: v.clone() for k, v in model.state_dict().items()}
    hyb_sd["airgap_mode_id"] = torch.tensor(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="AIR-GAP"):
        model.load_state_dict(hyb_sd, strict=True)

    # Patient baseline RNA blocked in imaging-only calibrator
    with pytest.raises(ValueError, match="AIR-GAP"):
        model.calibrator.encode_context(
            torch.randn(1, 8, 2 * 128 + 4 + 10 + 1),
            torch.randn(1, 32),
            base_rna=torch.randn(1, 64),
        )


def test_exact_zero_dose_anchor_and_genetic_nan_dose_safety() -> None:
    """Verify exact ||v|| = 0 and survival = 1.0 at d = 0 uM even with non-zero head weights."""
    torch.manual_seed(7)
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)
    with torch.no_grad():
        for head in (model.head_nuc, model.head_mito, model.head_aux):
            head.linear.weight.normal_(0.0, 0.1)
            head.linear.bias.normal_(0.0, 0.05)
        model.viability_head[-1].weight.normal_(0.0, 0.2)
        model.viability_head[-1].bias.fill_(1.0)

    B = 16
    mask_obs = torch.ones(128)
    mask_obs[list(UNMODELED_LYSO_INDICES)] = 0.0
    x = torch.randn(B, 128)
    x[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    c_env = torch.randn(B, 10)
    slots = torch.randn(B, 4, 256)
    slots[:, 3] = float("nan")
    avail = torch.tensor([[1.0, 1.0, 1.0, 0.0]]).expand(B, -1)
    mode_cmpd = torch.zeros(B, dtype=torch.long)
    targ = torch.ones(B)
    u_s = torch.randn(B, 128) * 0.3

    # Exact zero-dose anchor
    h0, g0, gs0, _ = model.encode_perturbation(slots, avail, torch.zeros(B), mode_cmpd, targ)
    v0, _ = model.velocity(x, mask_obs, torch.full((B,), 0.5), c_env, h0, g0, u_s)
    surv0, haz0 = model.predict_viability(h0, gs0, u_s)
    assert float(v0.abs().max().item()) == 0.0
    assert torch.allclose(surv0, torch.ones(B), atol=1e-7)
    assert float(haz0.abs().max().item()) == 0.0

    # Active dose produces non-zero flow & strictly bounded survival in (0, 1]
    h1, g1, gs1, _ = model.encode_perturbation(slots, avail, torch.full((B,), 1.0), mode_cmpd, targ)
    v1, _ = model.velocity(x, mask_obs, torch.full((B,), 0.5), c_env, h1, g1, u_s)
    surv1, _ = model.predict_viability(h1, gs1, u_s)
    assert float(v1.norm().item()) > 0.1
    assert bool(((surv1 > 0.0) & (surv1 <= 1.0)).all().item())

    # CRISPR (mode_id=1) with dose_uM=NaN is 100% finite
    h_cr, g_cr, gs_cr, _ = model.encode_perturbation(
        slots, avail, torch.full((B,), float("nan")), torch.ones(B, dtype=torch.long), targ
    )
    assert torch.isfinite(h_cr).all() and torch.isfinite(g_cr).all() and torch.isfinite(gs_cr).all()


def test_lysosomal_observability_mask_invariance_and_zero_grad_bleed() -> None:
    """Verify lysosomal indices 124-127 ([124:128]) masked to 0 have 0 output, 0 observed mutation bleed, & 0 gradient bleed."""
    torch.manual_seed(11)
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)
    with torch.no_grad():
        for head in (model.head_nuc, model.head_mito, model.head_aux):
            head.linear.weight.normal_(0.0, 0.08)
        model.calibrator.alpha_head.weight.normal_(0.0, 0.1)
        model.priv_head[-1].weight.normal_(0.0, 0.05)

    B = 12
    mask_obs = torch.ones(128)
    mask_obs[list(UNMODELED_LYSO_INDICES)] = 0.0
    c_env = torch.randn(B, 10)
    slots = torch.randn(B, 4, 256)
    slots[:, 3] = float("nan")
    avail = torch.tensor([[1.0, 1.0, 1.0, 0.0]]).expand(B, -1)
    h, g, _, _ = model.encode_perturbation(slots, avail, torch.full((B,), 1.0), torch.zeros(B, dtype=torch.long), torch.ones(B))
    u_s = torch.randn(B, 128) * 0.3

    x_a = torch.randn(B, 128)
    x_a[:, list(UNMODELED_LYSO_INDICES)] = 123.0
    x_a.requires_grad_(True)

    x_b = x_a.detach().clone()
    x_b[:, list(UNMODELED_LYSO_INDICES)] = -9876.0

    v_a, _ = model.velocity(x_a, mask_obs, torch.full((B,), 0.4), c_env, h, g, u_s)
    v_b, _ = model.velocity(x_b, mask_obs, torch.full((B,), 0.4), c_env, h, g, u_s)

    assert float(v_a[:, list(UNMODELED_LYSO_INDICES)].abs().max().item()) == 0.0
    assert float((v_a.detach()[:, :124] - v_b[:, :124]).abs().max().item()) == 0.0

    model.zero_grad(set_to_none=True)
    v_a[:, :124].pow(2).mean().backward()
    assert x_a.grad is not None
    assert float(x_a.grad[:, list(UNMODELED_LYSO_INDICES)].abs().max().item()) == 0.0
    assert float(x_a.grad[:, :124].norm().item()) > 0.0

    # Real IEEE-754 NaN in Lyso channels during masked OT-CFM backward -> 100% finite parameter gradients
    x0_nan = torch.randn(B, 128)
    x1_nan = torch.randn(B, 128)
    x0_nan[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    x1_nan[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    model.zero_grad(set_to_none=True)
    h2, g2, _, _ = model.encode_perturbation(
        slots, avail, torch.full((B,), 1.0), torch.zeros(B, dtype=torch.long), torch.ones(B)
    )
    loss = masked_ot_cfm_loss(model, x0_nan, x1_nan, mask_obs, c_env, h2, g2, u_s)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_mahalanobis_ood_contraction_to_identity() -> None:
    """Verify ridge-regularized Mahalanobis OOD gate shrinks A_s^cal -> I on far-OOD contexts."""
    torch.manual_seed(19)
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False).eval()
    with torch.no_grad():
        model.calibrator.alpha_head.weight.normal_(0.0, 0.2)

    u_train = torch.randn(48, 128) * 0.4
    stats = model.calibrator.fit_ood_manifold(u_train, ridge=0.1, q=0.90)
    assert int(model.calibrator.manifold_fitted.item()) == 1
    assert stats["r90"] > 0.0 and stats["sigma_r"] >= 1.0

    u_id = u_train.mean(dim=0, keepdim=True)
    u_ood = u_id + 12.0

    tau_id, dm_id = model.calibrator.mahalanobis_trust_gate(u_id)
    tau_ood, dm_ood = model.calibrator.mahalanobis_trust_gate(u_ood)
    assert float(tau_id.item()) > 0.95
    assert float(tau_ood.item()) < 1e-4
    assert float(dm_ood.item()) > float(dm_id.item()) * 10.0

    v_shared = torch.randn(1, 128)
    r_priv = torch.randn(1, 128) * 0.3
    _, aux_id = model.calibrator.calibrate_velocity(v_shared, u_id, r_priv, use_eb_shrink=True)
    v_ood, aux_ood = model.calibrator.calibrate_velocity(v_shared, u_ood, r_priv, use_eb_shrink=True)
    assert float((aux_id["alpha_cal"] - 1.0).abs().max().item()) > 0.05
    assert float((aux_ood["alpha_cal"] - 1.0).abs().max().item()) < 1e-4
    assert float((v_ood - v_shared).abs().max().item()) < 1e-4


def test_rk2_ode_transport_energy_distance_and_disentanglement_loss() -> None:
    """Verify K=12 Midpoint RK2 transport on N=32 colony cells, unbiased ED, and disentanglement loss."""
    torch.manual_seed(23)
    model = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)
    with torch.no_grad():
        for head in (model.head_nuc, model.head_mito, model.head_aux):
            head.linear.weight.normal_(0.0, 0.08)

    N = 32
    mask_obs = torch.ones(128)
    mask_obs[list(UNMODELED_LYSO_INDICES)] = 0.0
    x0 = torch.randn(N, 128)
    x0[:, list(UNMODELED_LYSO_INDICES)] = float("nan")
    c_env = torch.randn(N, 10)
    raw_geom = torch.rand(1, N, 4) + 0.5
    pop_desc = torch.randn(1, 32) * 0.2
    slots = torch.randn(N, 4, 256)
    slots[:, 3] = float("nan")
    avail = torch.tensor([[1.0, 1.0, 1.0, 0.0]]).expand(N, -1)
    dose = torch.full((N,), 1.0)
    mode = torch.zeros(N, dtype=torch.long)
    targ = torch.ones(N)

    model.eval()
    ctx = model.calibrate_patient_context(x0.unsqueeze(0), mask_obs, pop_desc, raw_geom=raw_geom, c_env=c_env.unsqueeze(0))
    cf = model.predict_counterfactual(
        x0, mask_obs, c_env, slots, avail, dose, mode, targ, ctx, n_steps=12, fill_unobserved_nan=True
    )
    assert cf.x_pred.shape == (N, 128)
    assert torch.isfinite(cf.x_pred[:, :124]).all()
    assert torch.isnan(cf.x_pred[:, list(UNMODELED_LYSO_INDICES)]).all()
    assert cf.ode_curvature is not None and math.isfinite(float(cf.ode_curvature.item()))

    ed = unbiased_energy_distance(x0[:, :124].numpy(), cf.x_pred[:, :124].numpy())
    assert math.isfinite(ed) and ed > 0.0

    # Verify disentanglement loss backward pass
    model.train()
    model.zero_grad(set_to_none=True)
    h, g, _, gates = model.encode_perturbation(slots, avail, dose, mode, targ)
    _, aux = model.velocity(x0, mask_obs, torch.full((N,), 0.5), c_env, h, g, ctx.u_s.expand(N, -1))
    l_dis = shared_private_disentanglement_loss(aux, gates)
    l_dis.backward()
    assert torch.isfinite(l_dis) and float(l_dis.item()) >= 0.0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_synced_results_and_tables_verification() -> None:
    """Verify all 7 synced JSONs, extraction manifest, 8 CSVs (+SHA-256), YAML configs, and headline paper metrics."""
    res = verify_all(verbose=False)
    assert res["n_errors"] == 0, f"Synced verification errors: {res['errors']}"
    assert res["total_public_profiles"] == 161_407
    assert res["n_lineages"] == 5 and res["n_cohorts"] == 7
    assert res["lyso_100pct_nan"] is True
    assert res["total_tier1_cells"] == 1_506_605
    assert math.isclose(res["active_10d_ed"], 1.1056, abs_tol=1e-4)
    assert math.isclose(res["tox_auroc_warmstart"], 0.964, abs_tol=1e-3)
    assert math.isclose(res["tox_auroc_scratch"], 0.875, abs_tol=1e-3)
    assert math.isclose(res["cpg0016_crispr_mse_skill"], 0.0495, abs_tol=1e-4)
    assert math.isclose(res["huvec_crispr_mantel_rho"], 0.2462, abs_tol=1e-4)
    assert math.isclose(res["huvec_compound_mantel_rho"], 0.0141, abs_tol=1e-4)
    assert res["n_endogenous_ipsc_cells"] == 645_319
    assert res["n_endogenous_ipsc_plates"] == 10
    assert res["p3ow_n_safe_drugs"] == 5_558


def test_quick_cpu_demo_runs_fast_and_clean() -> None:
    """Verify examples/quick_cpu_demo.py executes end-to-end on CPU in < 10 s."""
    res = run_quick_cpu_demo(verbose=False)
    assert res["active_params"] == 3_938_284
    assert res["inactive_u_head_params"] == 132_096
    assert res["total_params"] == 4_070_380
    assert res["airgap_blocks_verified"] == 4
    assert res["zero_dose_v_norm"] == 0.0
    assert res["lyso_grad_bleed"] == 0.0
    assert res["tau_far_ood"] < 1e-4
    assert res["elapsed_sec"] < 10.0, f"CPU demo took {res['elapsed_sec']:.2f} s (> 10 s budget)"


def test_packaging_and_ci_configs_valid() -> None:
    """Verify pyproject.toml, environment.yml, .github/workflows/ci.yml, and configs/*.yaml parse cleanly."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    env_path = REPO_ROOT / "environment.yml"
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert pyproject_path.exists() and env_path.exists() and ci_path.exists()

    if tomllib is not None:
        pyproj = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        assert pyproj["project"]["name"] == "morphoflow-pre"
        assert pyproj["project"]["version"] == "1.0.0"
        assert len(pyproj["project"]["authors"]) >= 1

    env_cfg = yaml.safe_load(env_path.read_text(encoding="utf-8"))
    assert env_cfg["name"] == "morphoflow-pre"
    assert "dependencies" in env_cfg

    ci_cfg = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "jobs" in ci_cfg and "cpu-reproducibility" in ci_cfg["jobs"]
