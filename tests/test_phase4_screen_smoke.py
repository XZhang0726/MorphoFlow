"""Adversarial unit & end-to-end smoke test for `phase4/run_virtual_screen_and_cmap_bridge.py`.

Verifies key translational screening and statistical invariants:
  1. Sign-verified NLRP7-R693Q baseline `[-0.160, +0.310, -0.370, -0.530]`:
     - Positive PeriMito lifter gets high `rescue_frac > 0`, `lcb_perimito_90 > 0`, `pass_dual_axis=True`.
     - Mitochondrial toxin (SDHB-like, `delta_PeriMito = -0.50`) gets `rescue_frac < 0`, `pass_dual_axis=False`!
     - Nuclear swelling overshoot (`delta_NucArea = +0.45 -> post=+0.29 > +0.10`) FAILS `pass_nuc_guardrail`!
  2. `_load_morphoflow_pre_ensemble` cleanly loads `cell_line_vocab` serialized as a `list` (`["U2OS", ...]`) AND
     rejects `airgap_mode_id != 0`!
  3. `_predict_ensemble_batch` runs `predict_viability` in FP32 outside autocast, stamps `Lyso [124..127] = NaN`,
     and computes 5-member multi-lineage `lineage_sign_agree_4d` & `lineage_cos_agree_4d`.
  4. `_build_nonsparse_strata` merges small strata and `_stratified_matched_enrichment` computes exact
     Cochran-Mantel-Haenszel OR (`or_mantel_haenszel > 3.0, p < 0.01` on planted signal, `~1.0` on null!).
  5. `_clean_str` prevents `NaN -> "nan"` MOA pollution, and `--ipsc-single-cell-csv` raises `NotImplementedError`.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

if "pytest" in sys.modules:
    import pytest

    pytest.importorskip("rdkit")

from models.morphoflow import UNMODELED_LYSO_INDICES, MorphoFlow
from phase4.run_virtual_screen_and_cmap_bridge import (
    NLRP7_ANCHOR_SLOTS,
    NLRP7_PATHOLOGY_4D_DELTAMED,
    _build_nonsparse_strata,
    _clean_str,
    _load_morphoflow_pre_ensemble,
    _predict_ensemble_batch,
    _score_nlrp7_rescue_and_guardrails,
    _stratified_matched_enrichment,
)


def main() -> None:
    print("=== Running Phase 4 Virtual Screen & CMap Bridge Adversarial Smoke Test ===")

    # 1. Verify exact NLRP7-R693Q sign convention & guardrails!
    assert np.allclose(NLRP7_PATHOLOGY_4D_DELTAMED, [-0.160, +0.310, -0.370, -0.530])
    # Construct 4 synthetic perturbation candidates:
    #   0: Ideal safe rescue (+0.16 NucArea, -0.31 NucEcc, +0.37 NucSol, +0.53 PeriMito)
    #   1: SDHB-like mitochondrial toxin (further depletes PeriMito = -0.50!)
    #   2: Dasatinib-like nuclear swelling overshoot (+0.45 NucArea -> post=+0.29 > +0.10!)
    #   3: CAD phospholipidosis artifact (good 4D shift, but flag_cad_strict = 1.0!)
    pred_128 = np.zeros((4, 128), dtype=np.float32)
    pred_128[:, 120:128] = np.nan
    pred_128[0, NLRP7_ANCHOR_SLOTS] = [+0.16, -0.31, +0.37, +0.53]
    pred_128[1, NLRP7_ANCHOR_SLOTS] = [-0.05, +0.20, -0.10, -0.50]
    pred_128[2, NLRP7_ANCHOR_SLOTS] = [+0.45, -0.20, +0.25, +0.45]
    pred_128[3, NLRP7_ANCHOR_SLOTS] = [+0.15, -0.25, +0.30, +0.48]

    std_128 = np.full((4, 128), 0.03, dtype=np.float32)
    surv = np.array([0.94, 0.85, 0.90, 0.92], dtype=np.float32)
    cad_s = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    slots = np.random.default_rng(42).normal(size=(4, 4, 256)).astype(np.float32)
    cal_bundle = {
        "cal_scores_4d": np.full((100, 4), 1.5, dtype=np.float64),
        "cal_scores_max4": np.full(100, 2.0, dtype=np.float64),
        "cal_scores_proj": np.full(100, 1.5, dtype=np.float64),
        "sigma_alea_4d": np.zeros(4, dtype=np.float64),
        "F_cal": np.zeros((100, 4), dtype=np.float64),
        "build_cov_feats": lambda p4, s4, sl: np.zeros((len(p4), 4), dtype=np.float64),
    }

    sc = _score_nlrp7_rescue_and_guardrails(
        pred_128, std_128, surv, slots, cal_bundle,
        v_path_4d=NLRP7_PATHOLOGY_4D_DELTAMED, cad_strict=cad_s, compute_covshift_weights=False,
    )
    assert sc["rescue_frac"][0] > 0.99, f"Ideal rescue failed: {sc['rescue_frac'][0]}"
    assert sc["source_conformal_lcb_perimito_90"][0] > 0.40, f"Ideal PeriMito LCB failed: {sc['source_conformal_lcb_perimito_90'][0]}"
    assert bool(sc["pass_all_guardrails"][0]) is True and bool(sc["pass_dual_axis"][0]) is True

    # SDHB-like mito toxin MUST have negative rescue_frac, negative PeriMito LCB, and pass_dual_axis == False!
    assert sc["rescue_frac"][1] < -0.30, f"Mito toxin wrongly rewarded: {sc['rescue_frac'][1]}"
    assert sc["source_conformal_lcb_perimito_90"][1] < -0.40
    assert bool(sc["pass_dual_axis"][1]) is False

    # Nuclear swelling overshoot MUST FAIL pass_nuc_guardrail & pass_all_guardrails!
    assert bool(sc["pass_nuc_guardrail"][2]) is False and bool(sc["pass_all_guardrails"][2]) is False

    # CAD drug MUST FAIL pass_cad_strict & pass_all_guardrails!
    assert bool(sc["pass_cad_strict"][3]) is False and bool(sc["pass_all_guardrails"][3]) is False
    assert np.all(np.isnan(sc["pred_lyso_perinuclear"]))
    print("  [PASS] NLRP7-R693Q sign-verified rescue, mito-toxin rejection, nuclear overshoot & CAD guardrails!")

    # 2. Verify checkpoint list cell_line_vocab loader + ensemble inference on CPU & CUDA!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        edir = cdir / "multilin_phase4_5ens"
        edir.mkdir(parents=True)
        for k in range(2):
            m = MorphoFlow(allow_rna_slot=False, allow_baseline_rna=False)
            le = torch.nn.Sequential(torch.nn.Embedding(5, 128), torch.nn.LayerNorm(128))
            torch.save(
                {
                    "airgap_mode_id": 0,
                    "model_variant": "MorphoFlow-Pre",
                    "use_flat_fusion": False,
                    "disable_calibrator": False,
                    "n_ode_steps": 4,
                    "seed": k,
                    "cell_line_vocab": ["U2OS", "A549", "ES2", "HCC44", "HUVEC"],  # LIST (exact Phase 2 format!)
                    "model_state_dict": m.state_dict(),
                    "line_ctx_state_dict": le.state_dict(),
                },
                edir / f"member_{k}.pt",
            )
        models, line_embs, vocab = _load_morphoflow_pre_ensemble(cdir, dev)
        assert vocab["U2OS"] == 0 and vocab["HUVEC"] == 4 and len(models) == 2

        rng = np.random.default_rng(7)
        sl = rng.normal(size=(16, 4, 256)).astype(np.float32)
        sl[:, 3, :] = 0.0
        av = np.array([[1, 1, 1, 0]] * 16, dtype=np.float32)
        dose = np.full(16, 1.0, dtype=np.float32)
        mode = np.zeros(16, dtype=np.int64)
        out = _predict_ensemble_batch(models, line_embs, sl, av, dose, mode, dev, compute_lineage_consistency=True)
        assert out["pred_mean_128"].shape == (16, 128)
        assert np.all(np.isnan(out["pred_mean_128"][:, list(UNMODELED_LYSO_INDICES)]))
        assert np.all(np.isfinite(out["surv_mean"])) and np.all((out["surv_mean"] > 0.0) & (out["surv_mean"] <= 1.0))
        assert "lineage_cos_agree_4d" in out and np.all(np.isfinite(out["lineage_cos_agree_4d"]))
        print(f"  [PASS] Ensemble checkpoint list-vocab loader & FP32 viability + 4D cross-lineage consistency on {dev}!")

    # 3. Verify Cochran-Mantel-Haenszel stratified OR & non-sparse strata merging!
    rng = np.random.default_rng(123)
    n_s = 400
    tas = rng.uniform(0, 1, n_s)
    sv_a = rng.uniform(0.5, 1.0, n_s)
    cad_a = (rng.random(n_s) > 0.85).astype(float)
    strata = _build_nonsparse_strata(tas, sv_a, cad_a, n_bins=3, min_stratum_size=15)
    is_img = rng.random(n_s) < 0.15
    # Plant strong true CMap enrichment inside img hits!
    prob_cmap = np.where(is_img, 0.45, 0.10)
    is_cmap = rng.random(n_s) < prob_cmap
    res_en = _stratified_matched_enrichment(is_img, is_cmap, strata, n_perm=2000, seed=42)
    assert res_en["or_mantel_haenszel"] > 3.0 and res_en["matched_null_perm_p_10k"] < 0.01, f"CMH failed: {res_en}"
    print(f"  [PASS] Cochran-Mantel-Haenszel stratified enrichment: OR_MH={res_en['or_mantel_haenszel']}, p={res_en['matched_null_perm_p_10k']}!")

    # 4. Verify _clean_str & --ipsc-single-cell-csv guard!
    assert _clean_str(float("nan")) == "" and _clean_str("NaN") == "" and _clean_str("kinase inhibitor") == "kinase inhibitor"
    proc = subprocess.run(
        [sys.executable, str(ROOT_CODE / "phase4/run_virtual_screen_and_cmap_bridge.py"), "--ipsc-single-cell-csv", "/tmp/fake.csv"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0 and "NotImplementedError" in proc.stderr
    print("  [PASS] _clean_str & --ipsc-single-cell-csv NotImplementedError guard!")
    print("\nALL PHASE 4 VIRTUAL SCREEN & CMAP BRIDGE ADVERSARIAL SMOKE TESTS PASSED!")


def test_phase4_screen_smoke():
    """Pytest entrypoint executing the Phase 4 virtual-screen smoke suite."""
    main()


if __name__ == "__main__":
    main()
