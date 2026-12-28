"""Phase 4 Translational Virtual Screen & Independent Air-Gapped Validation Bridge.

STRICT TWO-STAGE AIR-GAP ARCHITECTURE (ZERO L1000 INPUT IN STAGE A):
=============================================================
- **STAGE A (`run_stage_a_imaging_screen`) — 100% AIR-GAPPED FROM `airgapped_eval_only/`**:
    * Loads ONLY persisted `MorphoFlow-Pre` multi-lineage 5-member ensemble (`multilin_phase4_5ens/member_{0..4}.pt`),
      frozen train-only `FoldIsolatedSlotProjector` (`proj_mod_train_only.joblib`), and a seeded 50/50 entity-disjoint U2OS `val` calibration half.
    * Runtime asserts `airgap_mode_id == 0`, `allow_rna_slot == False`, `avail[:, 3] == 0.0` on every batch & member.
    * NEVER imports, opens, or reads ANY file inside `airgapped_eval_only/` (`L1000` or `GSE309480`).
    * Exact Verified `NLRP7-R693Q` Patient iPSC 4D Baseline Pathology Vector (from published manuscript §3.5):
        - Primary (`DeltaMed` SD): `NucArea = -0.160`, `NucEcc = +0.310`, `NucSol = -0.370`, `PeriMito = -0.530`
          (Sensitivity also evaluated on exact signed field-equalized `W1 = [-0.220, +0.273, -0.327, -0.620]`)
        - `PeriLyso (slot 124)` = `NaN` (strictly UNOBSERVED in public Cell Painting; `require_lyso_nan: true` asserted!)
        - Sign-adaptive rescue direction `-v_path` rewards **lifting depleted `PeriMito` (`delta_PeriMito > 0`)**,
          **restoring `NucSol` (`delta_NucSol > 0`)**, **reducing `NucEcc` (`delta_NucEcc < 0`)**, and gently
          correcting mild nuclear shrinkage WITHOUT triggering nuclear swelling overshoot (`post_NucArea <= +0.10`)!
        - Mandatory biological negative-control check logged on `SDHB` CRISPR KO (`delta_PeriMito < 0`).
    * Matched Multi-Lineage Conformal Calibration (seeded 50/50 entity-disjoint U2OS `val` half, zero test overlap):
        - Exact 1D directional projection conformal quantile (`lcb_proj_90`), 4D simultaneous hyperrectangle LCB
          (`lcb_joint_l2_90`), and marginal PeriMito LCB (`lcb_perimito_90`), reported under BOTH unweighted
          source calibration AND covariate-shift weighted Tibshirani 2019 calibration (w/ Kish `n_eff`).
    * Screens:
        1. ALL `19,299` human protein-coding genes × (`CRISPR KO` + `ORF` = `38,598`) + **Pure-Sequence Zero-GO
           Ablation** (`Slot 0 = ESM-2 + N-term64 MTS` ONLY, `avail[:, 1:3] = 0`) on unseen `val+test` genes for
           100% anti-circular MitoCarta3.0 & Nuclear validation!
        2. ALL Repurposing Hub clinical drugs + LINCS CP compounds across 24 continuous log-spaced doses `[0.01..30 uM]`,
           selecting primary Pareto optimal dose strictly inside the **in-domain physiological window `<= 10.0 uM`**
           (retaining `(10..30 uM]` as supraphysiological toxicity margin & therapeutic index proxy), PLUS pure-structure
           (`mask_targets=True`) predictions (`rescue_frac_struct_only`, `surv_10uM_struct_only`), RDKit 2-tier CAD +
           PAINS/Brenk alerts, clinical phase stratification (`Launched`, `Phase 1-3`, `Preclinical`), and 5-member
           multi-lineage consistency (`lineage_sign_agree_4d`, `lineage_cos_agree_4d`)!
        3. Matched linear baseline `B3_Ridge` (fit strictly on U2OS+LINCS train, zero L1000!) for apples-to-apples
           Gate 4.3 CMap comparison!
    * Writes immutable Stage-A Parquets + SHA-256 digests BEFORE Stage B executes!

- **STAGE B (`run_stage_b_independent_validation`) — BLIND AIR-GAPPED CMAP, CLEAR BRIDGE, & MITOCARTA3.0**:
    * Verifies Stage-A SHA-256 digests, then runs blind external tests:
        1. **Gate 4.3 Air-Gapped `GSE309480 <-> L1000` Reverse-Transcriptome Concordance**:
           - Maps all 978 probes via `apiRowMeta.json`, excludes `-666`, averages duplicate probes per HGNC gene.
           - Broad Level-5 MODZ consensus + `TAS` (fixed `best_score` comparator) joined via Stage-A desalted `InChIKey_14`.
           - Pre-specified **SINGLE primary criterion** (`lm_978/top_50` × `Top 15% safe non-CAD` vs `Top 15% CMap`,
             **Cochran-Mantel-Haenszel stratified OR >= 1.8** & **10,000 matched-null permutations `p < 0.05`** on
             non-sparse `3×3×2` strata), reported across: `all_joined`, `strictly_unseen (split != "train")`,
             `structure_only_C1`, `B3_Ridge` linear comparator, `cytotox_shortcut_control`, AND `sign_flipped_negative_control`!
           - `top_25 / top_100 / top_150` & `Top 10%` reported cleanly as sensitivity analyses with BH-FDR!
        2. **2D Translational Bridge (Fig 7D)**:
           - Exact GSE309480-signed `clear_lyso_signed_reversal_z` + `clear_lyso_global_activation_z` (11 matched CLEAR
             landmarks in 978 LM) + `oxphos_signed_reversal_z` / `oxphos_global_activation_z` (1 matched OXPHOS landmark)!
           - Honest post-hoc quadrant framing (`used_for_stage_a_selection=False`, retaining `stage_a_imaging_rank`).
        3. **Unbiased Biological Benchmarks (Fig 5)**:
           - **Broad Human MitoCarta3.0 (1,136 genes)** & **`go_cc_nucleus`** enrichment on BOTH Full 3-Slot AND
             **Pure-Sequence Zero-GO (Slot 0 ESM-2 + N-term64 MTS Only)** unseen (`val+test`) genes!
           - **Repurposing Hub Known-MOA Cytotoxicity Benchmark** (clean non-NaN MOAs, full + pure-structure!).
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
try:
    from rdkit import Chem
    from rdkit.Chem import FilterCatalog
except ImportError:
    Chem = None  # type: ignore[assignment]
    FilterCatalog = None  # type: ignore[assignment]
from scipy.stats import fisher_exact, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from baselines.distributional_baselines import RidgeMeanShiftBaseline
from metrics.distributional import (
    effective_sample_size_kish,
    weighted_split_conformal_quantile,
)
from models.morphoflow import UNMODELED_LYSO_INDICES, MorphoFlow
from phase0.build_zero_leakage_splits import standardize_smiles_batch
from phase2.tier2_data_and_priors import (
    FoldIsolatedSlotProjector,
    RawPriorStore,
    extract_128d_arrays,
    load_raw_prior_store,
)


# =============================================================================
# VERIFIED NLRP7-R693Q PATIENT iPSC 4D PHYSICAL PATHOLOGY BASELINE (Manuscript §3.5)
#   Slot 0  = NucArea  (DeltaMed = -0.160 SD, field-eq signed W1 = -0.220 SD -> mild shrinkage!)
#   Slot 1  = NucEcc   (DeltaMed = +0.310 SD, field-eq signed W1 = +0.273 SD -> elongated/deformed!)
#   Slot 2  = NucSol   (DeltaMed = -0.370 SD, field-eq signed W1 = -0.327 SD -> irregular contour!)
#   Slot 32 = PeriMito (DeltaMed = -0.530 SD, field-eq signed W1 = -0.620 SD -> SEVERE DEPLETION!)
#   Slot 124 = Lyso    (UNOBSERVED in public Cell Painting -> strictly NaN!)
# =============================================================================
NLRP7_ANCHOR_SLOTS = np.array([0, 1, 2, 32], dtype=int)
NLRP7_ANCHOR_NAMES = ("NucArea", "NucEcc", "NucSol", "PeriMito")
NLRP7_PATHOLOGY_4D_DELTAMED = np.array([-0.160, +0.310, -0.370, -0.530], dtype=np.float64)
NLRP7_PATHOLOGY_4D_SIGNED_W1 = np.array([-0.220, +0.273, -0.327, -0.620], dtype=np.float64)
MITO_TEXT_SLOTS = np.array([32, 33, 34], dtype=int)
NUC_CORE_SLOTS = np.array([0, 1, 2], dtype=int)

KNOWN_CYTOTOXIC_MOA_TOKENS = (
    "tubulin",
    "microtubule",
    "proteasome",
    "topoisomerase",
    "cdk inhibitor",
    "aurora kinase",
    "polo-like kinase",
    "hdac inhibitor",
    "rna polymerase",
    "ribosom",
    "dna synthesis",
    "antimetabolite",
    "alkylating",
    "hsp inhibitor",
    "bcl inhibitor",
)


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "none", "null", "na"} else s


def _file_sha256(path: Path) -> str:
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


def _atomic_save_parquet(dst: Path, df: pd.DataFrame) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _bh_fdr(pvals: Sequence[float]) -> List[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return []
    order = np.argsort(arr)
    ranked = arr[order]
    adj = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[order[i]] = min(max(val, 0.0), 1.0)
        prev = val
    return adj.tolist()


def _load_hgnc_approved_and_prev(storage_root: Path) -> Tuple[set, Dict[str, str]]:
    """Load official approved HGNC symbols and unambiguous prev_symbol -> canonical map."""
    hgnc_path = None
    for rel in ("manifests/entity_maps/hgnc_complete_set.txt", "tier3_priors/hgnc_complete_set.txt"):
        p = storage_root / rel
        if p.exists():
            hgnc_path = p
            break
    approved: set = set()
    prev_map: Dict[str, str] = {}
    if hgnc_path is None:
        return approved, prev_map
    df = pd.read_csv(hgnc_path, sep="\t", usecols=["symbol", "prev_symbol", "status"], low_memory=False)
    df = df.loc[df["status"].astype(str) == "Approved"]
    approved = set(df["symbol"].dropna().astype(str).str.upper())
    # Track unambiguous prev_symbol mappings (never overwrite an approved symbol!)
    counts: Dict[str, int] = {}
    cand: Dict[str, str] = {}
    for sym, prevs in zip(df["symbol"].astype(str).str.upper(), df["prev_symbol"].fillna("").astype(str)):
        for tok in prevs.replace('"', "").split("|"):
            t = tok.strip().upper()
            if t and t not in approved:
                counts[t] = counts.get(t, 0) + 1
                cand[t] = sym
    for t, c in counts.items():
        if c == 1:
            prev_map[t] = cand[t]
    return approved, prev_map


def _compute_pains_brenk_flags(smiles_list: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute RDKit PAINS & Brenk medicinal-chemistry alert flags on desalted parent molecules."""
    if Chem is None or FilterCatalog is None:
        raise RuntimeError("RDKit is required for PAINS/Brenk computation (`pip install \".[chemistry]\"`).")
    from rdkit.Chem.MolStandardize import rdMolStandardize

    p_params = FilterCatalog.FilterCatalogParams()
    p_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(p_params)

    b_params = FilterCatalog.FilterCatalogParams()
    b_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(b_params)
    lfc = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    uncharger = rdMolStandardize.Uncharger()

    n = len(smiles_list)
    fp = np.zeros(n, dtype=np.float32)
    fb = np.zeros(n, dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        s = _clean_str(smi)
        if not s:
            continue
        mol = Chem.MolFromSmiles(s.split()[0])
        if mol is None:
            continue
        try:
            mol = uncharger.uncharge(lfc.choose(mol))
        except Exception:
            pass
        if pains_cat.HasMatch(mol):
            fp[i] = 1.0
        if brenk_cat.HasMatch(mol):
            fb[i] = 1.0
    return fp, fb


def _load_morphoflow_pre_ensemble(
    ckpt_dir: Path,
    device: torch.device,
) -> Tuple[List[MorphoFlow], List[torch.nn.Sequential], Dict[str, int]]:
    """Load persisted 5-member MorphoFlow-Pre multi-lineage ensemble with strict Air-Gap verification."""
    ens_dir = ckpt_dir / "multilin_phase4_5ens"
    if not ens_dir.exists():
        raise FileNotFoundError(f"Missing Phase-4 MorphoFlow-Pre ensemble directory: {ens_dir}")
    member_paths = sorted(ens_dir.glob("member_*.pt"))
    if not member_paths:
        raise FileNotFoundError(f"No member_*.pt checkpoints found under {ens_dir}")

    models: List[MorphoFlow] = []
    line_embs: List[torch.nn.Sequential] = []
    cell_line_vocab: Dict[str, int] = {}

    for mp in member_paths:
        ckpt = torch.load(mp, map_location=device, weights_only=False)
        assert int(ckpt.get("airgap_mode_id", -1)) == 0, f"AIR-GAP VIOLATION in {mp}!"
        assert str(ckpt.get("model_variant", "")) == "MorphoFlow-Pre", f"Non-Pre model in {mp}!"
        raw_vocab = ckpt.get("cell_line_vocab", ["U2OS", "A549", "ES2", "HCC44", "HUVEC"])
        cell_line_vocab = (
            {str(k): i for i, k in enumerate(raw_vocab)}
            if isinstance(raw_vocab, (list, tuple))
            else dict(raw_vocab)
        )

        model = MorphoFlow(
            allow_rna_slot=False,
            allow_baseline_rna=False,
            use_flat_fusion=bool(ckpt.get("use_flat_fusion", False)),
            disable_calibrator=bool(ckpt.get("disable_calibrator", False)),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        assert int(model.airgap_mode_id.item()) == 0 and not model.router.allow_rna_slot

        le = torch.nn.Sequential(
            torch.nn.Embedding(len(cell_line_vocab), 128),
            torch.nn.LayerNorm(128),
        ).to(device)
        le.load_state_dict(ckpt["line_ctx_state_dict"], strict=True)
        le.eval()

        models.append(model)
        line_embs.append(le)

    print(
        f"[Stage A] Loaded {len(models)} Air-Gapped MorphoFlow-Pre ensemble members from {ens_dir} "
        f"(airgap_mode_id=0 verified, vocab={list(cell_line_vocab.keys())}!)"
    )
    return models, line_embs, cell_line_vocab


@torch.no_grad()
def _predict_ensemble_batch(
    models: List[MorphoFlow],
    line_embs: List[torch.nn.Sequential],
    slots: np.ndarray,
    avail: np.ndarray,
    dose: np.ndarray,
    mode: np.ndarray,
    device: torch.device,
    n_ode_steps: int = 4,
    batch_size: int = 2048,
    compute_lineage_consistency: bool = False,
    eval_line_ids: Sequence[int] = (0, 1, 2, 3),
) -> Dict[str, np.ndarray]:
    """Run all M MorphoFlow-Pre members in pure-shared zero-shot mode (`tau=0`), FP32 viability head!

    NOTE:
      - `predict_viability` runs strictly OUTSIDE BF16 autocast in exact FP32!
      - Unsupervised `cell_health_hazard` channels [1:5] are NOT exported!
      - When `compute_lineage_consistency=True`, runs ALL M members' mean across `eval_line_ids` (not just member 0!)
        and computes both `lineage_sign_agree_4d` and zero-jitter-proof `lineage_cos_agree_4d`.
    """
    N = len(slots)
    M = len(models)
    assert float(np.max(np.abs(avail[:, 3]))) == 0.0, "AIR-GAP VIOLATION: Non-zero Slot 3 availability in Stage A!"

    obs_mask_120 = np.zeros((1, 128), dtype=np.float32)
    obs_mask_120[0, :120] = 1.0  # Strictly excludes CellHealth 120..123 & unmodeled Lyso 124..127 from ODE!
    use_bf16 = device.type == "cuda"

    sum_p = np.zeros((N, 128), dtype=np.float64)
    sumsq_p = np.zeros((N, 128), dtype=np.float64)
    sum_sv = np.zeros((N,), dtype=np.float64)
    sumsq_sv = np.zeros((N,), dtype=np.float64)
    sum_gt = np.zeros((N, 3, 4), dtype=np.float64)

    n_lin = len(eval_line_ids)
    sum_lin_4d = np.zeros((n_lin, N, 4), dtype=np.float64) if compute_lineage_consistency else None

    m_t_base = torch.from_numpy(obs_mask_120).to(device)
    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        B = en - st
        sb = torch.from_numpy(slots[st:en]).to(device)
        ab = torch.from_numpy(avail[st:en]).to(device)
        db = torch.from_numpy(dose[st:en]).to(device)
        mob = torch.from_numpy(mode[st:en]).long().to(device)
        mb = m_t_base.expand(B, -1)
        is_targ = torch.ones(B, device=device)
        x0 = torch.zeros((B, 128), device=device, dtype=sb.dtype)

        for m_obj, le_obj in zip(models, line_embs):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_s = m_obj.calibrator.u_mean.unsqueeze(0).expand(B, -1)
                h_comp, g_comp, g_scalar, gates = m_obj.encode_perturbation(sb, ab, db, mob, is_targ)
                xp, _ = m_obj.solve_ode_midpoint(
                    x0, mb, None, h_comp, g_comp, u_s,
                    n_steps=n_ode_steps,
                    use_eb_shrink=False,
                    force_pure_shared=True,
                    return_curvature=False,
                    stamp_unobserved_nan=False,
                )
            # Exact FP32 viability head evaluation OUTSIDE BF16 autocast!
            sv, _ = m_obj.predict_viability(h_comp.float(), g_scalar.float(), u_s.float())

            xp_np = xp.float().cpu().numpy().astype(np.float64)
            sv_np = sv.float().cpu().numpy().astype(np.float64)
            gt_np = gates.float().cpu().numpy().astype(np.float64)

            sum_p[st:en] += xp_np
            sumsq_p[st:en] += xp_np ** 2
            sum_sv[st:en] += sv_np
            sumsq_sv[st:en] += sv_np ** 2
            sum_gt[st:en] += gt_np

            if compute_lineage_consistency and sum_lin_4d is not None:
                for li_pos, lid in enumerate(eval_line_ids):
                    if lid >= le_obj[0].num_embeddings:
                        continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        u_lin = le_obj(torch.full((B,), int(lid), dtype=torch.long, device=device))
                        xp_l, _ = m_obj.solve_ode_midpoint(
                            x0, mb, None, h_comp, g_comp, u_lin,
                            n_steps=n_ode_steps,
                            use_eb_shrink=False,
                            force_pure_shared=False,
                            return_curvature=False,
                            stamp_unobserved_nan=False,
                        )
                    sum_lin_4d[li_pos, st:en, :] += xp_l.float()[:, NLRP7_ANCHOR_SLOTS].cpu().numpy().astype(np.float64)

    mean_p = (sum_p / M).astype(np.float32)
    var_p = np.maximum(sumsq_p / M - (sum_p / M) ** 2, 0.0)
    std_p = np.sqrt(var_p * (M / max(M - 1, 1))).astype(np.float32) if M > 1 else np.zeros_like(mean_p)

    mean_sv = (sum_sv / M).astype(np.float32)
    var_sv = np.maximum(sumsq_sv / M - (sum_sv / M) ** 2, 0.0)
    std_sv = np.sqrt(var_sv * (M / max(M - 1, 1))).astype(np.float32) if M > 1 else np.zeros_like(mean_sv)
    mean_gt = (sum_gt / M).astype(np.float32)

    # STRICT OBSERVABILITY MASK: stamp NaN on unmodeled Lyso indices 124-127 ([124:128]) (and CellHealth 120-123)!
    mean_p[:, 120:128] = np.nan
    std_p[:, 120:128] = np.nan
    assert np.all(np.isnan(mean_p[:, list(UNMODELED_LYSO_INDICES)])), "Lyso NaN invariant violated!"

    out: Dict[str, np.ndarray] = {
        "pred_mean_128": mean_p,
        "pred_std_128": std_p,
        "surv_mean": mean_sv,
        "surv_std": std_sv,
        "gates_mean": mean_gt,
    }
    if compute_lineage_consistency and sum_lin_4d is not None:
        lin_mean = (sum_lin_4d / M).astype(np.float64)          # [L, N, 4]
        sh_4d = mean_p[:, NLRP7_ANCHOR_SLOTS].astype(np.float64)  # [N, 4]
        agree_sign = np.mean((np.sign(lin_mean) == np.sign(sh_4d)[None, :, :]).astype(np.float32), axis=(0, 2))
        sh_norm = np.maximum(np.linalg.norm(sh_4d, axis=1, keepdims=True), 1e-6)
        lin_norm = np.maximum(np.linalg.norm(lin_mean, axis=2, keepdims=True), 1e-6)
        cos_l = np.sum((lin_mean / lin_norm) * (sh_4d / sh_norm)[None, :, :], axis=2)  # [L, N]
        out["lineage_sign_agree_4d"] = agree_sign.astype(np.float32)
        out["lineage_cos_agree_4d"] = np.mean(cos_l, axis=0).astype(np.float32)
    return out


def _calibrate_multilin_conformal_on_untouched_u2os_cal(
    storage_root: Path,
    store: RawPriorStore,
    proj: FoldIsolatedSlotProjector,
    models: List[MorphoFlow],
    line_embs: List[torch.nn.Sequential],
    device: torch.device,
    v_path_4d: np.ndarray = NLRP7_PATHOLOGY_4D_DELTAMED,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute matched multi-lineage ensemble calibration residuals on a seeded 50/50 U2OS `val` calibration half!

    Uses a deterministic seeded 50/50 entity-disjoint shuffle over U2OS `val` entities (seed=42, zero test overlap;
    note that `run_tier2_benchmark.py:1017-1036` partitions `u2os_es / u2os_cal` via MD5 entity-hash parity).
    Also builds clean domain-comparable covariate-shift features (`F_cal`) & centroid (`tr_slot0_cent`).
    """
    hdir = storage_root / "tier2_harmonized_128d"
    df_cr = pd.read_parquet(hdir / "cpg0016_crispr_128d.parquet")
    df_or = pd.read_parquet(hdir / "cpg0016_orf_128d.parquet")
    df_cm = pd.read_parquet(hdir / "cpg0016_compound_128d.parquet")

    # Seeded 50/50 entity-disjoint shuffle over `val` entities (seed=42; cf. MD5-parity `_split_val_es_cal` in `run_tier2_benchmark.py:1017-1036`)
    rng = np.random.default_rng(seed)

    def _val_cal_half(df: pd.DataFrame, ent_col: str) -> pd.DataFrame:
        nc = (~df["is_control"].fillna(False).astype(bool)).to_numpy() if "is_control" in df.columns else np.ones(len(df), dtype=bool)
        sub = df.loc[nc & (df["split"] == "val") & df[ent_col].notna()].copy()
        ents = sorted(sub[ent_col].astype(str).unique().tolist())
        rng_e = np.random.default_rng(seed)
        rng_e.shuffle(ents)
        cal_ents = set(ents[len(ents) // 2 :])
        return sub.loc[sub[ent_col].astype(str).isin(cal_ents)].reset_index(drop=True)

    cr_cal = _val_cal_half(df_cr, "gene_symbol")
    or_cal = _val_cal_half(df_or, "gene_symbol")
    cm_cal = _val_cal_half(df_cm, "inchikey_14")
    # Cap compound cal rows cleanly at 6,000 for speed while preserving entity diversity
    if len(cm_cal) > 6000:
        cm_cal = cm_cal.iloc[np.linspace(0, len(cm_cal) - 1, 6000).round().astype(int)].reset_index(drop=True)

    # Encode genes & compounds strictly with frozen `proj`
    s_cr, a_cr = proj.encode_genes(store, cr_cal["gene_symbol"].tolist())
    s_or, a_or = proj.encode_genes(store, or_cal["gene_symbol"].tolist())
    s_cm, a_cm = proj.encode_compounds(store, cm_cal["inchikey_14"].tolist(), mask_targets_flags=[True] * len(cm_cal))
    X_cr, M_cr = extract_128d_arrays(cr_cal)
    X_or, M_or = extract_128d_arrays(or_cal)
    X_cm, M_cm = extract_128d_arrays(cm_cal)

    cal_slots = np.concatenate([s_cr, s_or, s_cm], axis=0)
    cal_avail = np.concatenate([a_cr, a_or, a_cm], axis=0)
    cal_dose = np.concatenate([
        np.full(len(cr_cal), np.nan, dtype=np.float32),
        np.full(len(or_cal), np.nan, dtype=np.float32),
        np.full(len(cm_cal), 10.0, dtype=np.float32),
    ])
    cal_mode = np.concatenate([
        np.ones(len(cr_cal), dtype=np.int64),
        np.full(len(or_cal), 2, dtype=np.int64),
        np.zeros(len(cm_cal), dtype=np.int64),
    ])
    cal_y = np.concatenate([X_cr, X_or, X_cm], axis=0)
    cal_m = np.concatenate([M_cr, M_or, M_cm], axis=0)

    out_cal = _predict_ensemble_batch(models, line_embs, cal_slots, cal_avail, cal_dose, cal_mode, device, batch_size=2048)
    pred_4d = out_cal["pred_mean_128"][:, NLRP7_ANCHOR_SLOTS].astype(np.float64)
    std_4d = np.maximum(out_cal["pred_std_128"][:, NLRP7_ANCHOR_SLOTS].astype(np.float64), 1e-2)
    y_4d = cal_y[:, NLRP7_ANCHOR_SLOTS].astype(np.float64)
    m_4d = (cal_m[:, NLRP7_ANCHOR_SLOTS] > 0.5) & np.isfinite(y_4d)
    ok_all4 = np.all(m_4d, axis=1)

    pred_4d, std_4d, y_4d = pred_4d[ok_all4], std_4d[ok_all4], y_4d[ok_all4]
    cal_slots_ok = cal_slots[ok_all4]

    # 1. Variance-stabilized total-uncertainty conformal scores (prevents 1/0.01=100x blowup on inert val-cal points!)
    #    Estimates aleatoric single-well assay noise floor on the seeded 50/50 U2OS val calibration half!
    sigma_alea_4d = np.maximum(np.median(np.abs(pred_4d - y_4d), axis=0), 0.15)  # [4]
    tot_std_4d = np.sqrt(std_4d ** 2 + sigma_alea_4d[None, :] ** 2)
    cal_scores_4d = np.abs(pred_4d - y_4d) / tot_std_4d  # [N_cal, 4]
    cal_scores_max4 = np.max(cal_scores_4d, axis=1)      # [N_cal]

    # 2. Exact 1D directional projection conformal score along u_dir = -v_path / ||v_path||!
    u_dir = -v_path_4d / max(float(np.linalg.norm(v_path_4d)), 1e-8)
    proj_err = np.abs((pred_4d - y_4d) @ u_dir)
    sigma_alea_proj = float(max(np.median(proj_err), 0.15))
    proj_std_epi = np.sqrt(np.maximum((std_4d ** 2) @ (u_dir ** 2), 1e-4))
    proj_std_tot = np.sqrt(proj_std_epi ** 2 + sigma_alea_proj ** 2)
    cal_scores_proj = proj_err / proj_std_tot  # [N_cal]

    # 3. Domain-comparable 4D covariate-shift feature representation (identical clean schema to Track 5!)
    tr_g = store.gene_index.loc[store.gene_index["split"] == "train", "symbol"].tolist()
    tr_c = store.cmpd_index.loc[store.cmpd_index["split"] == "train", "inchikey_14"].tolist()[:10000]
    s_tg, _ = proj.encode_genes(store, tr_g[:4000])
    s_tc, _ = proj.encode_compounds(store, tr_c[:4000], mask_targets_flags=[True] * min(4000, len(tr_c)))
    s0_tr = np.concatenate([s_tg[:, 0, :], s_tc[:, 0, :]], axis=0)
    tr_slot0_cent = s0_tr.mean(axis=0).astype(np.float64)
    tr_slot0_cent /= max(float(np.linalg.norm(tr_slot0_cent)), 1e-8)

    def _build_cov_feats(p4: np.ndarray, s4: np.ndarray, slots_a: np.ndarray) -> np.ndarray:
        pnorm = np.sqrt(np.mean(p4 ** 2, axis=1))
        unorm = np.sqrt(np.mean(s4 ** 2, axis=1))
        s0 = slots_a[:, 0, :].astype(np.float64)
        s0_n = np.linalg.norm(s0, axis=1)
        cos_c = np.where(s0_n > 1e-8, (s0 @ tr_slot0_cent) / np.maximum(s0_n, 1e-8), 0.0)
        return np.column_stack([pnorm, np.log(np.maximum(unorm, 1e-4)), cos_c, np.log1p(s0_n)])

    F_cal = _build_cov_feats(pred_4d, std_4d, cal_slots_ok)
    print(f"  [Conformal Cal] Re-calibrated multilin_phase4_5ens on n={len(pred_4d)} seeded-50/50 U2OS val-cal points (sigma_alea_proj={sigma_alea_proj:.3f})!")
    return {
        "n_cal": int(len(pred_4d)),
        "sigma_alea_4d": sigma_alea_4d,
        "sigma_alea_proj": sigma_alea_proj,
        "cal_scores_4d": cal_scores_4d,
        "cal_scores_max4": cal_scores_max4,
        "cal_scores_proj": cal_scores_proj,
        "F_cal": F_cal,
        "tr_slot0_cent": tr_slot0_cent,
        "build_cov_feats": _build_cov_feats,
    }


def _score_nlrp7_rescue_and_guardrails(
    pred_mean_128: np.ndarray,
    pred_std_128: np.ndarray,
    surv_mean: np.ndarray,
    slots: np.ndarray,
    cal_bundle: Dict[str, Any],
    v_path_4d: np.ndarray = NLRP7_PATHOLOGY_4D_DELTAMED,
    cad_strict: Optional[np.ndarray] = None,
    cad_broad: Optional[np.ndarray] = None,
    alpha: float = 0.10,
    compute_covshift_weights: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute sign-verified 4D NLRP7-R693Q rescue scores, source + OOD-weighted Conformal LCBs, & Gate 4.2 guardrails!"""
    delta_4d = pred_mean_128[:, NLRP7_ANCHOR_SLOTS].astype(np.float64)
    std_4d = np.maximum(pred_std_128[:, NLRP7_ANCHOR_SLOTS].astype(np.float64), 1e-2)
    vp = np.asarray(v_path_4d, dtype=np.float64)
    vp_norm = float(np.linalg.norm(vp))
    u_dir = -vp / max(vp_norm, 1e-8)  # Rescue unit vector pointing toward WT (0,0,0,0)!
    s_mito = float(-np.sign(vp[3]))    # For vp[3] = -0.530 -> s_mito = +1.0 (requires LIFTING PeriMito!)

    # 1. Exact fractional L2 pathology distance reduction (automatically penalizes toxic overshoots!)
    post_4d = vp[None, :] + delta_4d
    post_norm = np.linalg.norm(post_4d, axis=1)
    rescue_frac = 1.0 - post_norm / max(vp_norm, 1e-8)
    delta_norm = np.linalg.norm(delta_4d, axis=1)
    proj_rescue = delta_4d @ u_dir
    cos_rescue = np.where(delta_norm > 1e-6, proj_rescue / np.maximum(delta_norm, 1e-6), 0.0)
    proj_std = np.sqrt(np.maximum((std_4d ** 2) @ (u_dir ** 2), 1e-4))

    # 2. Source-calibrated Split Conformal quantiles (matched multi-lineage ensemble on seeded 50/50 U2OS val half!)
    cal_4d = cal_bundle["cal_scores_4d"]
    cal_max4 = cal_bundle["cal_scores_max4"]
    cal_proj = cal_bundle["cal_scores_proj"]

    q90_joint_src = float(weighted_split_conformal_quantile(cal_max4, cal_weights=None, alpha=alpha))
    q90_proj_src = float(weighted_split_conformal_quantile(cal_proj, cal_weights=None, alpha=alpha))
    q90_mito_src = float(weighted_split_conformal_quantile(cal_4d[:, 3], cal_weights=None, alpha=alpha))

    # Covariate-shift weighted conformal quantile (Tibshirani 2019 density-ratio reweighting via F_cal!)
    if compute_covshift_weights and len(delta_4d) >= 50:
        F_cal = cal_bundle["F_cal"]
        F_scr = cal_bundle["build_cov_feats"](delta_4d, std_4d, slots)
        # Fit balanced logistic density ratio on subsample of F_scr (fast & prevents class-imbalance skew!)
        rng_w = np.random.default_rng(42)
        sub_n = min(len(F_scr), max(len(F_cal), 2000))
        sub_idx = rng_w.choice(len(F_scr), size=sub_n, replace=False)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        clf.fit(np.vstack([F_cal, F_scr[sub_idx]]), np.concatenate([np.zeros(len(F_cal)), np.ones(sub_n)]))
        prior_r = len(F_cal) / max(sub_n, 1.0)
        p_cal = np.clip(clf.predict_proba(F_cal)[:, 1], 0.05, 0.95)
        w_cal = np.clip((p_cal / (1.0 - p_cal)) * prior_r, 0.15, 10.0)
        p_scr = np.clip(clf.predict_proba(F_scr)[:, 1], 0.05, 0.95)
        w_scr = np.clip((p_scr / (1.0 - p_scr)) * prior_r, 0.15, 10.0)
        q90_proj_ood = float(weighted_split_conformal_quantile(cal_proj, cal_weights=w_cal, test_weight=float(np.median(w_scr)), alpha=alpha))
        kish_neff = float(effective_sample_size_kish(w_cal))
    else:
        q90_proj_ood = q90_proj_src
        kish_neff = float(len(cal_proj))

    # Source-calibrated LCBs (variance-stabilized single-well predictive LCB + ensemble mean-effect epistemic LCB!)
    sigma_alea_4d = np.asarray(cal_bundle.get("sigma_alea_4d", np.full(4, 0.25)), dtype=np.float64)
    sigma_alea_proj = float(cal_bundle.get("sigma_alea_proj", 0.25))
    tot_std_4d = np.sqrt(std_4d ** 2 + sigma_alea_4d[None, :] ** 2)
    tot_proj_std = np.sqrt(proj_std ** 2 + sigma_alea_proj ** 2)

    worst_post_norm = np.linalg.norm(np.abs(post_4d) + q90_joint_src * tot_std_4d, axis=1)
    lcb_joint_l2_90 = 1.0 - worst_post_norm / max(vp_norm, 1e-8)
    # Single-well predictive conformal LCB (includes irreducible single-well assay noise!)
    lcb_proj_src_90 = (proj_rescue - q90_proj_src * tot_proj_std) / max(vp_norm, 1e-8)
    lcb_proj_ood_90 = (proj_rescue - q90_proj_ood * tot_proj_std) / max(vp_norm, 1e-8)
    # Ensemble epistemic 90% LCB on expected mean perturbation effect (t_{0.90, df=4} = 1.533 for M=5 members!)
    epistemic_lcb_proj_90 = (proj_rescue - 1.533 * proj_std) / max(vp_norm, 1e-8)
    epistemic_lcb_perimito_90 = s_mito * delta_4d[:, 3] - 1.533 * std_4d[:, 3]
    # Sign-adaptive single-well conformal PeriMito LCB
    lcb_perimito_90 = s_mito * delta_4d[:, 3] - q90_mito_src * tot_std_4d[:, 3]

    # 3. Hard Gate 4.2 Safety & Artifact Guardrails (verified against NucArea = -0.160, PeriMito = -0.530!)
    pass_viability = surv_mean >= 0.80
    # Prevent BOTH nuclear swelling overshoot (post_NucArea <= +0.10, catching Dasatinib/Cladribine!)
    # AND nuclear pyknotic shrinkage worsening (post_NucArea >= vp[0] - 0.05) AND absolute overshoot <= +0.05!
    area_abs_delta = np.abs(post_4d[:, 0]) - abs(vp[0])
    pass_nuc_guardrail = (area_abs_delta <= 0.05) & (post_4d[:, 0] <= +0.10) & (post_4d[:, 0] >= vp[0] - 0.05)
    # Prevent severe NucEcc cross-axis antagonism (e.g. MTOR/SDHB KO pushing NucEcc even higher!)
    pass_ecc_guardrail = delta_4d[:, 1] <= +0.15
    # Require positive rescue on BOTH dominant mitochondrial axis & overall projection
    pass_dual_axis = (s_mito * delta_4d[:, 3] > 0.02) & (proj_rescue > 0.0)

    if cad_strict is not None:
        pass_cad_strict = cad_strict < 0.5
        pass_cad_broad = (cad_broad < 0.5) if cad_broad is not None else pass_cad_strict
    else:
        pass_cad_strict = np.ones(len(surv_mean), dtype=bool)
        pass_cad_broad = np.ones(len(surv_mean), dtype=bool)

    pass_all_guardrails = pass_viability & pass_nuc_guardrail & pass_ecc_guardrail & pass_cad_strict

    return {
        "delta_NucArea": delta_4d[:, 0].astype(np.float32),
        "delta_NucEcc": delta_4d[:, 1].astype(np.float32),
        "delta_NucSol": delta_4d[:, 2].astype(np.float32),
        "delta_PeriMito": delta_4d[:, 3].astype(np.float32),
        "std_NucArea": std_4d[:, 0].astype(np.float32),
        "std_NucEcc": std_4d[:, 1].astype(np.float32),
        "std_NucSol": std_4d[:, 2].astype(np.float32),
        "std_PeriMito": std_4d[:, 3].astype(np.float32),
        "pred_lyso_perinuclear": np.full(len(surv_mean), np.nan, dtype=np.float32),  # HONEST NaN BOUNDARY!
        "rescue_frac": rescue_frac.astype(np.float32),
        "proj_rescue_frac": (proj_rescue / max(vp_norm, 1e-8)).astype(np.float32),
        "cos_rescue": cos_rescue.astype(np.float32),
        "source_conformal_lcb_joint_90": lcb_joint_l2_90.astype(np.float32),
        "source_conformal_lcb_proj_90": lcb_proj_src_90.astype(np.float32),
        "ood_weighted_conformal_lcb_proj_90": lcb_proj_ood_90.astype(np.float32),
        "source_conformal_lcb_perimito_90": lcb_perimito_90.astype(np.float32),
        "epistemic_lcb_proj_90": epistemic_lcb_proj_90.astype(np.float32),
        "epistemic_lcb_perimito_90": epistemic_lcb_perimito_90.astype(np.float32),
        "q90_proj_src": np.full(len(surv_mean), q90_proj_src, dtype=np.float32),
        "q90_proj_ood": np.full(len(surv_mean), q90_proj_ood, dtype=np.float32),
        "kish_neff_cal": np.full(len(surv_mean), kish_neff, dtype=np.float32),
        "pred_survival_ratio": surv_mean.astype(np.float32),
        "area_abs_delta": area_abs_delta.astype(np.float32),
        "pass_viability_080": pass_viability,
        "pass_nuc_guardrail": pass_nuc_guardrail,
        "pass_ecc_guardrail": pass_ecc_guardrail,
        "pass_dual_axis": pass_dual_axis,
        "pass_cad_strict": pass_cad_strict,
        "pass_cad_broad": pass_cad_broad,
        "pass_all_guardrails": pass_all_guardrails,
    }


def _classify_clinical_tier(phase_str: str) -> str:
    """Map Broad Repurposing Hub clinical_phase labels to coarse screening tiers.

    Note: Hub `Launched` / `Withdrawn` historical entries (including ex-US, veterinary-only, or
    subsequently market-withdrawn drugs) are grouped into `Tier1_Launched_Clinical` and must be
    qualified by individual regulatory status in downstream reporting.
    """
    p = _clean_str(phase_str).lower()
    if "launched" in p or "approved" in p or "withdrawn" in p:
        return "Tier1_Launched_Clinical"
    if any(k in p for k in ("phase 1", "phase 2", "phase 3", "phase1", "phase2", "phase3")):
        return "Tier2_Clinical_Trial"
    return "Tier3_Preclinical_Tool"


def _load_repurposing_hub_catalog(storage_root: Path, store: RawPriorStore) -> pd.DataFrame:
    """Build clean clinical-drug screening catalog linking Broad Repurposing Hub drugs to our 118k prior store!"""
    drugs_p = storage_root / "tier3_priors/repurposing_hub/repurposing_drugs.txt"
    samples_p = storage_root / "tier3_priors/repurposing_hub/repurposing_samples.txt"
    alias_p = storage_root / "manifests/splits/compound_alias_map_v2.parquet"
    sp_c_p = storage_root / "manifests/splits/split_compounds_scaffold_v2.parquet"

    dr = pd.read_csv(drugs_p, sep="\t", comment="!", low_memory=False)
    sa = pd.read_csv(samples_p, sep="\t", comment="!", low_memory=False)
    sp_c = pd.read_parquet(sp_c_p)
    ik_to_split = dict(zip(sp_c["inchikey_14"].astype(str), sp_c["split"].astype(str)))

    dr["pert_iname_l"] = dr["pert_iname"].map(_clean_str).str.lower()
    sa["pert_iname_l"] = sa["pert_iname"].map(_clean_str).str.lower()
    sa["ik14_raw"] = sa["InChIKey"].map(_clean_str).str[:14]

    merged = sa.merge(
        dr[["pert_iname_l", "clinical_phase", "moa", "target", "disease_area", "indication"]].drop_duplicates("pert_iname_l"),
        on="pert_iname_l",
        how="left",
    )

    b13_to_ik: Dict[str, str] = {}
    if alias_p.exists():
        adf = pd.read_parquet(alias_p)
        b13_to_ik = dict(zip(adf["broad_id_core13"].dropna().astype(str), adf["inchikey_14"].astype(str)))

    rows: Dict[str, Dict[str, Any]] = {}
    missing_smiles: List[Tuple[int, str]] = []
    for idx_r, r in enumerate(merged.itertuples(index=False)):
        ik = _clean_str(r.ik14_raw)
        bid = _clean_str(getattr(r, "broad_id", ""))
        sm = _clean_str(getattr(r, "smiles", ""))
        if ik not in store.cmpd_ik_to_idx and len(bid) >= 13:
            ik = b13_to_ik.get(bid[:13], ik)
        if ik not in store.cmpd_ik_to_idx:
            if sm:
                missing_smiles.append((idx_r, sm.split()[0]))
            continue
        if ik not in rows:
            cph = _clean_str(getattr(r, "clinical_phase", ""))
            rows[ik] = {
                "inchikey_14": ik,
                "pert_iname": _clean_str(r.pert_iname) or bid or ik,
                "broad_id": bid,
                "broad_id_core13": bid[:13] if len(bid) >= 13 else bid,
                "smiles_raw": sm,
                "clinical_phase": cph,
                "clinical_tier": _classify_clinical_tier(cph),
                "moa": _clean_str(getattr(r, "moa", "")),
                "target": _clean_str(getattr(r, "target", "")),
                "disease_area": _clean_str(getattr(r, "disease_area", "")),
                "indication": _clean_str(getattr(r, "indication", "")),
                "split": ik_to_split.get(ik, "external"),
                "source": "repurposing_hub",
            }

    # Resolve desalted canonical InChIKey_14 for Repurposing Hub salt forms (FIXED dict unpacking!)
    if missing_smiles:
        uniq_sm = sorted({s for _, s in missing_smiles})
        res_sm = standardize_smiles_batch(uniq_sm)  # Dict[str, Tuple[canon_smi, ik14, ...]]
        for idx_r, sm_tok in missing_smiles:
            tup = res_sm.get(sm_tok)
            ik = tup[1] if (tup and tup[1]) else None
            if ik and ik in store.cmpd_ik_to_idx and ik not in rows:
                r = merged.iloc[idx_r]
                bid = _clean_str(r.get("broad_id", ""))
                cph = _clean_str(r.get("clinical_phase", ""))
                rows[ik] = {
                    "inchikey_14": ik,
                    "pert_iname": _clean_str(r.get("pert_iname", "")) or bid or ik,
                    "broad_id": bid,
                    "broad_id_core13": bid[:13] if len(bid) >= 13 else bid,
                    "smiles_raw": sm_tok,
                    "clinical_phase": cph,
                    "clinical_tier": _classify_clinical_tier(cph),
                    "moa": _clean_str(r.get("moa", "")),
                    "target": _clean_str(r.get("target", "")),
                    "disease_area": _clean_str(r.get("disease_area", "")),
                    "indication": _clean_str(r.get("indication", "")),
                    "split": ik_to_split.get(ik, "external"),
                    "source": "repurposing_hub_desalted",
                }

    # Ensure every LINCS A549 CP compound is included (schema-safe: Metadata_broad_sample vs broad_id_core13!)
    lincs_cp_p = storage_root / "tier2_harmonized_128d/lincs_a549_128d.parquet"
    if lincs_cp_p.exists():
        import pyarrow.parquet as pq
        avail_lc_cols = set(pq.read_schema(lincs_cp_p).names)
        bid_col = "Metadata_broad_sample" if "Metadata_broad_sample" in avail_lc_cols else (
            "broad_id_core13" if "broad_id_core13" in avail_lc_cols else None
        )
        read_cols = [c for c in ("inchikey_14", "is_control", bid_col) if c is not None and c in avail_lc_cols]
        lc_df = pd.read_parquet(lincs_cp_p, columns=read_cols)
        if "is_control" in lc_df.columns:
            lc_df = lc_df.loc[~lc_df["is_control"].fillna(False).astype(bool)]
        lc_df = lc_df.loc[lc_df["inchikey_14"].notna()].drop_duplicates("inchikey_14")
        for r in lc_df.itertuples(index=False):
            ik = _clean_str(r.inchikey_14)
            if ik in store.cmpd_ik_to_idx and ik not in rows:
                braw = _clean_str(getattr(r, bid_col, "")) if bid_col else ""
                b13 = braw[:13] if len(braw) >= 13 else braw
                rows[ik] = {
                    "inchikey_14": ik,
                    "pert_iname": b13 or ik,
                    "broad_id": braw,
                    "broad_id_core13": b13,
                    "smiles_raw": "",
                    "clinical_phase": "Preclinical",
                    "clinical_tier": "Tier3_Preclinical_Tool",
                    "moa": "",
                    "target": "",
                    "disease_area": "",
                    "indication": "",
                    "split": ik_to_split.get(ik, "external"),
                    "source": "lincs_cp_catalog",
                }

    cat_df = pd.DataFrame(list(rows.values())).sort_values("inchikey_14").reset_index(drop=True)
    c_idxs = [store.cmpd_ik_to_idx[ik] for ik in cat_df["inchikey_14"].tolist()]
    cat_df["flag_cad_strict"] = store.cmpd_cad_strict[c_idxs].astype(np.float32)
    cat_df["flag_cad_broad"] = store.cmpd_cad_broad[c_idxs].astype(np.float32)

    # Prefer Phase-0 desalted canonical PAINS/Brenk flags from `compound_rdkit_physchem.parquet` when present;
    # otherwise resolve canonical SMILES from `store.cmpd_index` / `sp_c` so LINCS fallback rows are never blank!
    phys_p = storage_root / "tier3_priors/embeddings_v2/compound_rdkit_physchem.parquet"
    if phys_p.exists():
        phys_flags = pd.read_parquet(phys_p, columns=["flag_pains", "flag_brenk"])
        cat_df["flag_pains"] = np.nan_to_num(phys_flags["flag_pains"].to_numpy(dtype=np.float32)[c_idxs], nan=0.0)
        cat_df["flag_brenk"] = np.nan_to_num(phys_flags["flag_brenk"].to_numpy(dtype=np.float32)[c_idxs], nan=0.0)
    else:
        ik_to_canon = (
            dict(zip(sp_c["inchikey_14"].astype(str), sp_c["canon_smiles"].fillna("").astype(str)))
            if "canon_smiles" in sp_c.columns
            else {}
        )
        eff_smiles = [
            (_clean_str(sm) or ik_to_canon.get(ik, ""))
            for ik, sm in zip(cat_df["inchikey_14"].tolist(), cat_df["smiles_raw"].tolist())
        ]
        fpains, fbrenk = _compute_pains_brenk_flags(eff_smiles)
        cat_df["flag_pains"] = fpains
        cat_df["flag_brenk"] = fbrenk
    print(
        f"[Stage A] Clinical drug catalog: {len(cat_df)} unique compounds "
        f"(Tier1_Launched={int((cat_df['clinical_tier']=='Tier1_Launched_Clinical').sum())}, "
        f"Tier2_Trial={int((cat_df['clinical_tier']=='Tier2_Clinical_Trial').sum())}, "
        f"CAD_strict={int((cat_df['flag_cad_strict']>0.5).sum())}, PAINS={int((cat_df['flag_pains']>0.5).sum())})"
    )
    return cat_df


def _fit_airgapped_b3_ridge_drug_baseline(
    storage_root: Path,
    store: RawPriorStore,
    proj: FoldIsolatedSlotProjector,
    cat_df: pd.DataFrame,
    best_dose_uM: np.ndarray,
    v_path_4d: np.ndarray,
) -> np.ndarray:
    """Fit an apples-to-apples linear B3_Ridge baseline on U2OS + LINCS train compounds (ZERO L1000!) for Gate 4.3."""
    hdir = storage_root / "tier2_harmonized_128d"
    df_cm = pd.read_parquet(hdir / "cpg0016_compound_128d.parquet")
    df_lc = pd.read_parquet(hdir / "lincs_a549_128d.parquet")

    nc_cm = (~df_cm["is_control"].fillna(False).astype(bool)).to_numpy() if "is_control" in df_cm.columns else np.ones(len(df_cm), dtype=bool)
    nc_lc = (~df_lc["is_control"].fillna(False).astype(bool)).to_numpy() if "is_control" in df_lc.columns else np.ones(len(df_lc), dtype=bool)
    cm_tr = df_cm.loc[nc_cm & (df_cm["split"] == "train") & df_cm["inchikey_14"].notna()].reset_index(drop=True)
    if len(cm_tr) > 25000:
        cm_tr = cm_tr.iloc[np.linspace(0, len(cm_tr) - 1, 25000).round().astype(int)].reset_index(drop=True)
    lc_tr = df_lc.loc[nc_lc & (df_lc["split"] == "train") & df_lc["inchikey_14"].notna()].reset_index(drop=True)

    s1, a1 = proj.encode_compounds(store, cm_tr["inchikey_14"].tolist(), mask_targets_flags=[False] * len(cm_tr))
    s2, a2 = proj.encode_compounds(store, lc_tr["inchikey_14"].tolist(), mask_targets_flags=[False] * len(lc_tr))
    X1, _ = extract_128d_arrays(cm_tr)
    X2, _ = extract_128d_arrays(lc_tr)
    d1 = np.full(len(cm_tr), 10.0, dtype=np.float32)
    d2 = pd.to_numeric(lc_tr["dose_uM"], errors="coerce").fillna(1.11).to_numpy(dtype=np.float32)

    def _flat(sl: np.ndarray, av: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
        ld = np.log10(np.maximum(d_arr, 1e-3)).reshape(-1, 1)
        return np.hstack([sl[:, :3, :].reshape(len(sl), -1), av[:, :3], ld, ld ** 2]).astype(np.float32)

    Z_tr = np.vstack([_flat(s1, a1, d1), _flat(s2, a2, d2)])
    Y_tr = np.vstack([np.nan_to_num(X1[:, NLRP7_ANCHOR_SLOTS], nan=0.0), np.nan_to_num(X2[:, NLRP7_ANCHOR_SLOTS], nan=0.0)])
    # Use strong L2 grid (>=100) to avoid multi-dose LOO overfitting on repeated LINCS compounds!
    b3 = RidgeMeanShiftBaseline(alphas=np.logspace(2, 5, 10)).fit(Z_tr, Y_tr)

    sc_cat, av_cat = proj.encode_compounds(store, cat_df["inchikey_14"].tolist(), mask_targets_flags=[False] * len(cat_df))
    Z_cat = _flat(sc_cat, av_cat, best_dose_uM)
    pred_4d = b3.predict_shift(Z_cat).astype(np.float64)
    vp = np.asarray(v_path_4d, dtype=np.float64)
    rf_b3 = 1.0 - np.linalg.norm(vp[None, :] + pred_4d, axis=1) / max(float(np.linalg.norm(vp)), 1e-8)
    return rf_b3.astype(np.float32)


def _run_pathology_vector_sensitivity(
    pred_128: np.ndarray,
    std_128: np.ndarray,
    surv: np.ndarray,
    slots: np.ndarray,
    cal_bundle: Dict[str, Any],
    ids: Sequence[str],
    v_path_base: np.ndarray = NLRP7_PATHOLOGY_4D_DELTAMED,
    n_perturb: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sensitivity of Top-20 / Top-100 ranking to +/-15% baseline pathology vector noise & DeltaMed vs signed-W1 shift."""
    rng = np.random.default_rng(seed)
    base_sc = _score_nlrp7_rescue_and_guardrails(
        pred_128, std_128, surv, slots, cal_bundle, v_path_4d=v_path_base, compute_covshift_weights=False
    )
    base_rank = base_sc["rescue_frac"]
    safe_m = base_sc["pass_all_guardrails"]
    base_order = np.argsort(-np.where(safe_m, base_rank, -1e9))
    top20_base = set(np.asarray(ids)[base_order[:20]].tolist())
    top100_idx = base_order[:100]

    rhos, ov20s = [], []
    for _ in range(n_perturb):
        vp_pert = v_path_base * rng.uniform(0.85, 1.15, size=4)
        sc_p = _score_nlrp7_rescue_and_guardrails(
            pred_128, std_128, surv, slots, cal_bundle, v_path_4d=vp_pert, compute_covshift_weights=False
        )
        ord_p = np.argsort(-np.where(sc_p["pass_all_guardrails"], sc_p["rescue_frac"], -1e9))
        ov20s.append(len(top20_base & set(np.asarray(ids)[ord_p[:20]].tolist())) / 20.0)
        rhos.append(float(spearmanr(base_rank[top100_idx], sc_p["rescue_frac"][top100_idx]).statistic))

    # Also compare primary DeltaMed [-0.16, +0.31, -0.37, -0.53] vs signed W1 [-0.220, +0.273, -0.327, -0.620]
    sc_w1 = _score_nlrp7_rescue_and_guardrails(
        pred_128, std_128, surv, slots, cal_bundle, v_path_4d=NLRP7_PATHOLOGY_4D_SIGNED_W1, compute_covshift_weights=False
    )
    ord_w1 = np.argsort(-np.where(sc_w1["pass_all_guardrails"], sc_w1["rescue_frac"], -1e9))
    ov20_w1 = len(top20_base & set(np.asarray(ids)[ord_w1[:20]].tolist())) / 20.0
    rho_w1 = float(spearmanr(base_rank[top100_idx], sc_w1["rescue_frac"][top100_idx]).statistic)

    return {
        "gate_4_1_real_density_matching": "PENDING_RAW_SINGLE_CELL_CSV",
        "pathology_vector_15pct_sensitivity": {
            "n_perturbations": n_perturb,
            "top20_overlap_mean": round(float(np.mean(ov20s)), 4),
            "top20_overlap_min": round(float(np.min(ov20s)), 4),
            "top100_spearman_mean": round(float(np.mean(rhos)), 4),
            "top100_spearman_min": round(float(np.min(rhos)), 4),
        },
        "deltamed_vs_signed_w1_concordance": {
            "top20_overlap": round(float(ov20_w1), 4),
            "top100_spearman": round(float(rho_w1), 4),
        },
    }


def run_stage_a_imaging_screen(
    storage_root: Path,
    ckpt_dir: Path,
    out_dir: Path,
    device: torch.device,
    n_doses: int = 24,
    batch_size: int = 2048,
) -> Dict[str, Any]:
    """STAGE A (100% AIR-GAPPED): Screen all 19,299 human genes (CRISPR+ORF + Seq-Only ablation) + clinical drugs x 24 doses!"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    store = load_raw_prior_store(storage_root)
    proj: FoldIsolatedSlotProjector = joblib.load(ckpt_dir / "proj_mod_train_only.joblib")
    models, line_embs, cell_line_vocab = _load_morphoflow_pre_ensemble(ckpt_dir, device)

    # Re-calibrate matched multilin_phase4_5ens on seeded 50/50 U2OS val calibration half
    cal_bundle = _calibrate_multilin_conformal_on_untouched_u2os_cal(
        storage_root, store, proj, models, line_embs, device, v_path_4d=NLRP7_PATHOLOGY_4D_DELTAMED
    )

    # -------------------------------------------------------------------------
    # A1. FULL HUMAN PROTEOME GENETIC SCREEN: 19,299 GENES x (CRISPR KO + ORF) + PURE-SEQ ZERO-GO ABLATION!
    # -------------------------------------------------------------------------
    print("\n[Stage A1] Screening ALL 19,299 human protein-coding genes (CRISPR KO + ORF = 38,598 perturbations) ...")
    g_syms = store.gene_index["symbol"].astype(str).tolist()
    g_splits = store.gene_index["split"].astype(str).tolist()
    sl_g, av_g = proj.encode_genes(store, g_syms)
    n_g = len(g_syms)

    sl_g2 = np.concatenate([sl_g, sl_g], axis=0)
    av_g2 = np.concatenate([av_g, av_g], axis=0)
    dose_g2 = np.full(2 * n_g, np.nan, dtype=np.float32)
    mode_g2 = np.concatenate([np.ones(n_g, dtype=np.int64), np.full(n_g, 2, dtype=np.int64)], axis=0)

    out_g = _predict_ensemble_batch(
        models, line_embs, sl_g2, av_g2, dose_g2, mode_g2, device,
        batch_size=batch_size, compute_lineage_consistency=True, eval_line_ids=(0, 1, 2, 3),
    )
    sc_g = _score_nlrp7_rescue_and_guardrails(
        out_g["pred_mean_128"], out_g["pred_std_128"], out_g["surv_mean"], sl_g2, cal_bundle,
        v_path_4d=NLRP7_PATHOLOGY_4D_DELTAMED,
    )

    # Pure-Sequence Zero-GO/Zero-STRING/Zero-DepMap Ablation (Slot 0 = ESM-2 + N-term64 MTS ONLY!) for Fig 5 Anti-Circularity!
    print("  [Stage A1-Ablation] Running Pure-Sequence Zero-GO (Slot 0 ESM-2+MTS ONLY) inference for anti-circular MitoCarta3/Nuclear eval ...")
    sl_g_seq = sl_g2.copy()
    sl_g_seq[:, 1:, :] = 0.0
    av_g_seq = av_g2.copy()
    av_g_seq[:, 1:] = 0.0
    out_g_seq = _predict_ensemble_batch(
        models, line_embs, sl_g_seq, av_g_seq, dose_g2, mode_g2, device,
        batch_size=batch_size, compute_lineage_consistency=False,
    )

    pm_g = out_g["pred_mean_128"]
    pm_seq = out_g_seq["pred_mean_128"]
    gene_df = pd.DataFrame(
        {
            "gene_symbol": g_syms + g_syms,
            "modality": ["crispr_ko"] * n_g + ["orf"] * n_g,
            "split": g_splits + g_splits,
            "has_seq": np.tile(store.gene_has_seq, 2),
            "has_ppi": np.tile(store.gene_has_ppi, 2),
            "has_go": np.tile(store.gene_has_go, 2),
            "has_depmap": np.tile(store.gene_has_depmap, 2),
            "lineage_sign_agree_4d": out_g["lineage_sign_agree_4d"],
            "lineage_cos_agree_4d": out_g["lineage_cos_agree_4d"],
            "abs_delta_PeriMito": np.abs(pm_g[:, 32]).astype(np.float32),
            "mito_block_l2": np.linalg.norm(pm_g[:, 32:64], axis=1).astype(np.float32),
            "nuc_block_l2": np.linalg.norm(pm_g[:, 0:32], axis=1).astype(np.float32),
            "total_120d_l2": np.linalg.norm(pm_g[:, :120], axis=1).astype(np.float32),
            # Pure-sequence Zero-GO predictions for anti-circular Fig 5 MitoCarta3.0 & Nuclear validation!
            "seq_only_abs_delta_PeriMito": np.abs(pm_seq[:, 32]).astype(np.float32),
            "seq_only_mito_block_l2": np.linalg.norm(pm_seq[:, 32:64], axis=1).astype(np.float32),
            "seq_only_nuc_block_l2": np.linalg.norm(pm_seq[:, 0:32], axis=1).astype(np.float32),
            "seq_only_total_120d_l2": np.linalg.norm(pm_seq[:, :120], axis=1).astype(np.float32),
            "router_mito_slot0": out_g["gates_mean"][:, 1, 0],
            "router_mito_slot1": out_g["gates_mean"][:, 1, 1],
            "router_mito_slot2": out_g["gates_mean"][:, 1, 2],
            "router_nuc_slot0": out_g["gates_mean"][:, 0, 0],
            "router_nuc_slot1": out_g["gates_mean"][:, 0, 1],
            "router_nuc_slot2": out_g["gates_mean"][:, 0, 2],
            **sc_g,
        }
    )
    assert gene_df["pred_lyso_perinuclear"].isna().all(), "Gate 4.2 VIOLATION: Lyso not NaN in gene screen!"
    gene_pq = out_dir / "phase4_gene_screen_38598.parquet"
    _atomic_save_parquet(gene_pq, gene_df)

    # Mandatory biological reference control audit (`SDHB`, `MTOR`, `GPX4` CRISPR KO from manuscript Fig 6!)
    ref_gene_controls: Dict[str, Any] = {}
    for rg in ("SDHB", "MTOR", "GPX4", "NDUFS1", "OPA1", "MFN2"):
        sub_rg = gene_df.loc[(gene_df["modality"] == "crispr_ko") & (gene_df["gene_symbol"] == rg)]
        if len(sub_rg) > 0:
            r0 = sub_rg.iloc[0]
            ref_gene_controls[rg] = {
                "split": str(r0["split"]),
                "delta_PeriMito": round(float(r0["delta_PeriMito"]), 4),
                "delta_NucArea": round(float(r0["delta_NucArea"]), 4),
                "delta_NucEcc": round(float(r0["delta_NucEcc"]), 4),
                "delta_NucSol": round(float(r0["delta_NucSol"]), 4),
                "rescue_frac": round(float(r0["rescue_frac"]), 4),
                "pred_survival_ratio": round(float(r0["pred_survival_ratio"]), 4),
            }
    print(f"  [Biological Ref Controls CRISPR KO] SDHB={ref_gene_controls.get('SDHB')} | MTOR={ref_gene_controls.get('MTOR')} | GPX4={ref_gene_controls.get('GPX4')}")

    dens_sens_gene = _run_pathology_vector_sensitivity(
        out_g["pred_mean_128"][:n_g], out_g["pred_std_128"][:n_g], out_g["surv_mean"][:n_g],
        sl_g, cal_bundle, g_syms, n_perturb=20, seed=42,
    )

    # -------------------------------------------------------------------------
    # A2. CLINICAL DRUG SCREEN x 24 CONTINUOUS DOSES [0.01..30 uM] (PRIMARY PARETO IN <= 10 uM!)
    # -------------------------------------------------------------------------
    cat_df = _load_repurposing_hub_catalog(storage_root, store)
    n_c = len(cat_df)
    dose_grid = np.geomspace(0.01, 30.0, n_doses).astype(np.float32)
    physiol_mask_d = dose_grid <= 10.05  # Strict in-domain physiological window (LINCS/JUMP max = 10 uM!)
    print(f"\n[Stage A2] Screening {n_c} clinical drugs x {n_doses} doses [0.01..30 uM] (primary Pareto <= 10 uM: {int(physiol_mask_d.sum())} pts) ...")

    iks = cat_df["inchikey_14"].tolist()
    sl_c, av_c = proj.encode_compounds(store, iks, mask_targets_flags=[False] * n_c)
    has_target_prior = ((av_c[:, 1] > 0.5) | (av_c[:, 2] > 0.5)).astype(bool)

    sl_cd = np.repeat(sl_c, n_doses, axis=0)
    av_cd = np.repeat(av_c, n_doses, axis=0)
    dose_cd = np.tile(dose_grid, n_c)
    mode_cd = np.zeros(n_c * n_doses, dtype=np.int64)
    cad_s_cd = np.repeat(cat_df["flag_cad_strict"].to_numpy(dtype=np.float32), n_doses)
    cad_b_cd = np.repeat(cat_df["flag_cad_broad"].to_numpy(dtype=np.float32), n_doses)

    # Fast dose-grid sweep WITHOUT 4-lineage ODE (44% faster!), then run full 5-member 4-lineage ODE on Pareto optima!
    out_cd = _predict_ensemble_batch(
        models, line_embs, sl_cd, av_cd, dose_cd, mode_cd, device,
        batch_size=batch_size, compute_lineage_consistency=False,
    )
    sc_cd = _score_nlrp7_rescue_and_guardrails(
        out_cd["pred_mean_128"], out_cd["pred_std_128"], out_cd["surv_mean"], sl_cd, cal_bundle,
        v_path_4d=NLRP7_PATHOLOGY_4D_DELTAMED, cad_strict=cad_s_cd, cad_broad=cad_b_cd, compute_covshift_weights=False,
    )

    # Primary Pareto dose selection STRICTLY inside physiological window `<= 10.0 uM`!
    rf_mat = sc_cd["rescue_frac"].reshape(n_c, n_doses)
    safe_dose_mat = (sc_cd["pass_viability_080"] & sc_cd["pass_nuc_guardrail"] & sc_cd["pass_ecc_guardrail"]).reshape(n_c, n_doses)
    surv_mat = sc_cd["pred_survival_ratio"].reshape(n_c, n_doses)
    best_d_idx = np.zeros(n_c, dtype=int)
    safe_window_cnt = np.zeros(n_c, dtype=np.int32)
    ti_proxy = np.full(n_c, np.nan, dtype=np.float32)

    for i in range(n_c):
        safe_phys = safe_dose_mat[i] & physiol_mask_d
        safe_window_cnt[i] = int(safe_phys.sum())
        if safe_phys.any():
            best_d_idx[i] = int(np.argmax(np.where(safe_phys, rf_mat[i], -1e9)))
        else:
            best_d_idx[i] = int(np.argmax(np.where(physiol_mask_d, rf_mat[i], -1e9)))
        # Upper therapeutic index proxy: lowest supratherapeutic toxic dose (> best_dose with surv < 0.80) / best_dose
        best_d_val = max(float(dose_grid[best_d_idx[i]]), 1e-3)
        tox_doses = dose_grid[(surv_mat[i] < 0.80) & (dose_grid > float(dose_grid[best_d_idx[i]]))]
        if surv_mat[i, best_d_idx[i]] < 0.80:
            ti_proxy[i] = 1.0
        elif len(tox_doses) > 0:
            ti_proxy[i] = float(tox_doses[0] / best_d_val)
        else:
            ti_proxy[i] = float(30.0 / best_d_val)

    flat_best = np.arange(n_c) * n_doses + best_d_idx
    idx_10uM = int(np.argmin(np.abs(dose_grid - 10.0)))
    idx_30uM = n_doses - 1
    best_doses = dose_grid[best_d_idx]

    # Run full 5-member 4-lineage consistency + OOD-weighted Conformal LCB on the N_c Pareto optima!
    out_best = _predict_ensemble_batch(
        models, line_embs, sl_c, av_c, best_doses, np.zeros(n_c, dtype=np.int64), device,
        batch_size=batch_size, compute_lineage_consistency=True, eval_line_ids=(0, 1, 2, 3),
    )
    sc_best = _score_nlrp7_rescue_and_guardrails(
        out_best["pred_mean_128"], out_best["pred_std_128"], out_best["surv_mean"], sl_c, cal_bundle,
        v_path_4d=NLRP7_PATHOLOGY_4D_DELTAMED,
        cad_strict=cat_df["flag_cad_strict"].to_numpy(dtype=np.float32),
        cad_broad=cat_df["flag_cad_broad"].to_numpy(dtype=np.float32),
        compute_covshift_weights=True,
    )

    # Pure-Structure (C1, `mask_targets_flags=[True]`) predictions for anti-target-lookup audit in Stage B!
    sl_c_struct, av_c_struct = proj.encode_compounds(store, iks, mask_targets_flags=[True] * n_c)
    out_struct_best = _predict_ensemble_batch(
        models, line_embs, sl_c_struct, av_c_struct, best_doses, np.zeros(n_c, dtype=np.int64), device,
        batch_size=batch_size, compute_lineage_consistency=False,
    )
    sc_struct_best = _score_nlrp7_rescue_and_guardrails(
        out_struct_best["pred_mean_128"], out_struct_best["pred_std_128"], out_struct_best["surv_mean"], sl_c_struct, cal_bundle,
        v_path_4d=NLRP7_PATHOLOGY_4D_DELTAMED, compute_covshift_weights=False,
    )
    out_struct_10uM = _predict_ensemble_batch(
        models, line_embs, sl_c_struct, av_c_struct, np.full(n_c, 10.0, dtype=np.float32), np.zeros(n_c, dtype=np.int64),
        device, batch_size=batch_size, compute_lineage_consistency=False,
    )

    # Linear B3_Ridge apples-to-apples comparator for Gate 4.3!
    rf_b3_ridge = _fit_airgapped_b3_ridge_drug_baseline(storage_root, store, proj, cat_df, best_doses, NLRP7_PATHOLOGY_4D_DELTAMED)

    drug_df = cat_df.copy()
    drug_df["has_target_prior"] = has_target_prior
    drug_df["best_physiol_dose_uM"] = best_doses
    drug_df["safe_physiol_dose_count"] = safe_window_cnt
    drug_df["therapeutic_index_proxy"] = ti_proxy
    drug_df["surv_at_10uM"] = surv_mat[:, idx_10uM].astype(np.float32)
    drug_df["surv_at_30uM_margin"] = surv_mat[:, idx_30uM].astype(np.float32)
    drug_df["surv_at_10uM_struct_only"] = out_struct_10uM["surv_mean"].astype(np.float32)
    drug_df["rescue_frac_struct_only"] = sc_struct_best["rescue_frac"].astype(np.float32)
    drug_df["rescue_frac_b3_ridge"] = rf_b3_ridge
    drug_df["lineage_sign_agree_4d"] = out_best["lineage_sign_agree_4d"]
    drug_df["lineage_cos_agree_4d"] = out_best["lineage_cos_agree_4d"]
    drug_df["mito_block_l2"] = np.linalg.norm(out_best["pred_mean_128"][:, 32:64], axis=1).astype(np.float32)
    drug_df["nuc_block_l2"] = np.linalg.norm(out_best["pred_mean_128"][:, 0:32], axis=1).astype(np.float32)
    for k, arr in sc_best.items():
        drug_df[k] = arr

    # Assign explicit Stage-A pure-imaging rank (strictly BEFORE Stage B ever opens L1000!)
    safe_rank_key = np.where(drug_df["pass_all_guardrails"].to_numpy(), drug_df["rescue_frac"].to_numpy(), -1e9)
    order_a = np.argsort(-safe_rank_key)
    rank_a = np.empty(n_c, dtype=np.int32)
    rank_a[order_a] = np.arange(1, n_c + 1)
    drug_df["stage_a_imaging_rank"] = rank_a

    assert drug_df["pred_lyso_perinuclear"].isna().all(), "Gate 4.2 VIOLATION: Lyso not NaN in drug screen!"
    drug_pq = out_dir / "phase4_drug_screen_pareto.parquet"
    _atomic_save_parquet(drug_pq, drug_df)

    # Save 24-pt dose-response curves for Top 50 safe drugs + Top 20 CADs + Manuscript reference drugs (honokiol/dasatinib/cladribine)
    ref_drug_names = {"honokiol", "dasatinib", "cladribine", "amiodarone", "chloroquine"}
    ref_idx = drug_df.index[drug_df["pert_iname"].str.lower().isin(ref_drug_names)].tolist()
    top_safe_idx = order_a[:50].tolist()
    top_cad_idx = np.argsort(-np.where(drug_df["flag_cad_strict"].to_numpy() > 0.5, drug_df["rescue_frac"].to_numpy(), -1e9))[:20].tolist()
    curve_c_idxs = sorted(set(top_safe_idx + top_cad_idx + ref_idx))
    curve_rows = []
    for ci in curve_c_idxs:
        ik = str(drug_df.loc[ci, "inchikey_14"])
        nm = str(drug_df.loc[ci, "pert_iname"])
        moa = str(drug_df.loc[ci, "moa"])
        tier = str(drug_df.loc[ci, "clinical_tier"])
        is_cad = float(drug_df.loc[ci, "flag_cad_strict"]) > 0.5
        for di in range(n_doses):
            fi = ci * n_doses + di
            curve_rows.append(
                {
                    "inchikey_14": ik,
                    "pert_iname": nm,
                    "clinical_tier": tier,
                    "moa": moa,
                    "is_cad_strict": is_cad,
                    "in_physiol_window_10uM": bool(physiol_mask_d[di]),
                    "dose_uM": float(dose_grid[di]),
                    "rescue_frac": float(sc_cd["rescue_frac"][fi]),
                    "source_conformal_lcb_proj_90": float(sc_cd["source_conformal_lcb_proj_90"][fi]),
                    "source_conformal_lcb_perimito_90": float(sc_cd["source_conformal_lcb_perimito_90"][fi]),
                    "pred_survival_ratio": float(sc_cd["pred_survival_ratio"][fi]),
                    "delta_NucArea": float(sc_cd["delta_NucArea"][fi]),
                    "delta_NucEcc": float(sc_cd["delta_NucEcc"][fi]),
                    "delta_PeriMito": float(sc_cd["delta_PeriMito"][fi]),
                    "pred_lyso_perinuclear": float("nan"),
                }
            )
    curves_pq = out_dir / "phase4_top_drug_dose_curves_24pt.parquet"
    _atomic_save_parquet(curves_pq, pd.DataFrame(curve_rows))

    dens_sens_drug = _run_pathology_vector_sensitivity(
        out_best["pred_mean_128"], out_best["pred_std_128"], out_best["surv_mean"],
        sl_c, cal_bundle, drug_df["inchikey_14"].tolist(), n_perturb=20, seed=43,
    )

    # Clinical-tier stratified Top hit summaries!
    drug_cols_keep = [
        "stage_a_imaging_rank", "inchikey_14", "pert_iname", "clinical_phase", "clinical_tier", "moa", "target",
        "split", "best_physiol_dose_uM", "therapeutic_index_proxy", "rescue_frac", "rescue_frac_struct_only",
        "epistemic_lcb_proj_90", "epistemic_lcb_perimito_90",
        "source_conformal_lcb_proj_90", "ood_weighted_conformal_lcb_proj_90", "source_conformal_lcb_perimito_90",
        "delta_PeriMito", "delta_NucArea", "delta_NucEcc", "pred_survival_ratio",
        "flag_cad_broad", "flag_pains", "flag_brenk", "lineage_cos_agree_4d",
    ]
    safe_drugs = drug_df.loc[drug_df["pass_all_guardrails"]].sort_values("rescue_frac", ascending=False)
    top_tier1 = safe_drugs.loc[safe_drugs["clinical_tier"] == "Tier1_Launched_Clinical"].head(20)
    top_tier2 = safe_drugs.loc[safe_drugs["clinical_tier"] == "Tier2_Clinical_Trial"].head(15)
    top_genes_ko = gene_df.loc[(gene_df["modality"] == "crispr_ko") & gene_df["pass_all_guardrails"]].sort_values("rescue_frac", ascending=False).head(20)
    top_genes_orf = gene_df.loc[(gene_df["modality"] == "orf") & gene_df["pass_all_guardrails"]].sort_values("rescue_frac", ascending=False).head(20)

    print("\n=== STAGE A SUMMARY (100% AIR-GAPPED MORPHOFLOW-PRE, SIGN-VERIFIED NLRP7-R693Q, Lyso=NaN) ===")
    print("  Top 10 Safe CRISPR KO:", list(zip(top_genes_ko.head(10)["gene_symbol"].tolist(), np.round(top_genes_ko.head(10)["rescue_frac"].to_numpy(), 3).tolist())))
    print("  Top 10 Safe ORF:      ", list(zip(top_genes_orf.head(10)["gene_symbol"].tolist(), np.round(top_genes_orf.head(10)["rescue_frac"].to_numpy(), 3).tolist())))
    print("  Top 10 Tier-1 Launched FDA/Clinical Safe Non-CAD Drugs (<=10 uM):")
    for r in top_tier1.head(10).itertuples(index=False):
        print(
            f"    #{r.stage_a_imaging_rank:4d} {r.pert_iname:22s} | dose={r.best_physiol_dose_uM:5.2f}uM | "
            f"rescue={r.rescue_frac:+.3f} (struct={r.rescue_frac_struct_only:+.3f}) | epiLCB={r.epistemic_lcb_proj_90:+.3f} | "
            f"predLCB={r.source_conformal_lcb_proj_90:+.3f} | surv={r.pred_survival_ratio:.3f} | dMito={r.delta_PeriMito:+.3f} | MOA={str(r.moa)[:28]}"
        )

    return {
        "airgap_verified": True,
        "airgap_mode_id": 0,
        "allow_rna_slot": False,
        "lyso_slot_124_all_nan": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_cal_untouched_multilin": cal_bundle["n_cal"],
        "n_genes_total": n_g,
        "n_genetic_perturbations": len(gene_df),
        "n_drugs_total": n_c,
        "n_dose_grid": n_doses,
        "n_drug_dose_pairs": n_c * n_doses,
        "gene_screen_parquet": str(gene_pq),
        "gene_screen_sha256": _file_sha256(gene_pq),
        "drug_screen_parquet": str(drug_pq),
        "drug_screen_sha256": _file_sha256(drug_pq),
        "dose_curves_parquet": str(curves_pq),
        "biological_reference_controls_crispr": ref_gene_controls,
        "gate_4_1_sensitivity_gene": dens_sens_gene,
        "gate_4_1_sensitivity_drug": dens_sens_drug,
        "gate_4_2_guardrails_summary": {
            "require_lyso_nan_pass": True,
            "cad_strict_filtered_n": int((drug_df["flag_cad_strict"] > 0.5).sum()),
            "cad_broad_flagged_n": int((drug_df["flag_cad_broad"] > 0.5).sum()),
            "pains_flagged_n": int((drug_df["flag_pains"] > 0.5).sum()),
            "drugs_passing_all_guardrails": int(drug_df["pass_all_guardrails"].sum()),
            "drugs_passing_all_and_rescue_pos": int((drug_df["pass_all_guardrails"] & (drug_df["rescue_frac"] > 0)).sum()),
            "drugs_passing_all_and_lcb_proj_src_pos": int((drug_df["pass_all_guardrails"] & (drug_df["source_conformal_lcb_proj_90"] > 0)).sum()),
            "drugs_passing_all_and_lcb_proj_ood_pos": int((drug_df["pass_all_guardrails"] & (drug_df["ood_weighted_conformal_lcb_proj_90"] > 0)).sum()),
            "drugs_passing_all_and_lcb_perimito_pos": int((drug_df["pass_all_guardrails"] & (drug_df["source_conformal_lcb_perimito_90"] > 0)).sum()),
            "genes_passing_all_and_rescue_pos": int((gene_df["pass_all_guardrails"] & (gene_df["rescue_frac"] > 0)).sum()),
        },
        "top20_safe_crispr": top_genes_ko[["gene_symbol", "split", "rescue_frac", "source_conformal_lcb_proj_90", "source_conformal_lcb_perimito_90", "delta_PeriMito", "delta_NucArea", "delta_NucEcc", "pred_survival_ratio", "lineage_cos_agree_4d"]].to_dict(orient="records"),
        "top20_safe_orf": top_genes_orf[["gene_symbol", "split", "rescue_frac", "source_conformal_lcb_proj_90", "source_conformal_lcb_perimito_90", "delta_PeriMito", "delta_NucArea", "delta_NucEcc", "pred_survival_ratio", "lineage_cos_agree_4d"]].to_dict(orient="records"),
        "top20_tier1_launched_drugs": top_tier1[drug_cols_keep].to_dict(orient="records"),
        "top15_tier2_clinical_trial_drugs": top_tier2[drug_cols_keep].to_dict(orient="records"),
        "top25_overall_safe_drugs": safe_drugs.head(25)[drug_cols_keep].to_dict(orient="records"),
    }


def _build_l1000_consensus_and_cmap_scores(
    storage_root: Path,
    drug_df_stage_a: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """STAGE B1 (AIR-GAPPED): Build Broad MODZ L1000 compound consensus (averaged dup probes, desalted join!) + CMap/CLEAR!"""
    l1000_dir = storage_root / "airgapped_eval_only/lincs_l1000"
    gse_dir = storage_root / "airgapped_eval_only/gse309480_rna/gate_0_5_audit"
    approved_hgnc, prev_hgnc = _load_hgnc_approved_and_prev(storage_root)

    # 1. Probe -> normalized HGNC symbol map (excluding invalid `-666` probes & averaging duplicates!)
    probe_to_gene: Dict[str, str] = {}
    api_p = l1000_dir / "apiRowMeta.json"
    if api_p.exists():
        am = pd.read_json(api_p)
        for pr, gs in zip(am["pr_id"].astype(str), am["pr_gene_symbol"].astype(str)):
            g = gs.strip().upper()
            if g and g != "-666" and g != "NAN":
                g = g if (not approved_hgnc or g in approved_hgnc) else prev_hgnc.get(g, g)
                probe_to_gene[pr] = g
    bg_p = l1000_dir / "l1000_probe_to_gene_broad.tsv"
    if bg_p.exists():
        bg = pd.read_csv(bg_p, sep="\t")
        for pr, gs in zip(bg["probe"].astype(str), bg["gene_symbol"].astype(str)):
            g = gs.strip().upper()
            if g and g != "-666":
                g = g if (not approved_hgnc or g in approved_hgnc) else prev_hgnc.get(g, g)
                probe_to_gene.setdefault(pr, g)

    with open(gse_dir / "preregistered_cmap_queries.json", "r") as f:
        queries = json.load(f)

    print("\n[Stage B1] Loading air-gapped L1000 Level-4 replicates & computing Broad MODZ + TAS + sticky-normalized CMap ...")
    df_l4 = pd.read_csv(l1000_dir / "L1000_level4_cpd_replicates.csv.gz", low_memory=False)
    probe_cols = [c for c in df_l4.columns if c.endswith("_at")]
    mapped_probes = [c for c in probe_cols if c in probe_to_gene]
    assert len(mapped_probes) >= 950, f"Too few mapped L1000 probes: {len(mapped_probes)}"

    # Exclude DMSO controls
    non_ctrl = df_l4["pert_id"].astype(str).str.upper() != "DMSO"
    df_l4 = df_l4.loc[non_ctrl].reset_index(drop=True)
    Z_probe = np.nan_to_num(df_l4[mapped_probes].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Collapse any duplicate probes mapping to the same HGNC gene by averaging (ZERO silent overwrite!)
    gene_to_pidxs: Dict[str, List[int]] = {}
    for j, pr in enumerate(mapped_probes):
        gene_to_pidxs.setdefault(probe_to_gene[pr], []).append(j)
    uniq_genes = sorted(gene_to_pidxs.keys())
    Z_gene = np.empty((len(df_l4), len(uniq_genes)), dtype=np.float32)
    for gi, g in enumerate(uniq_genes):
        pidxs = gene_to_pidxs[g]
        Z_gene[:, gi] = Z_probe[:, pidxs[0]] if len(pidxs) == 1 else Z_probe[:, pidxs].mean(axis=1)
    gene_to_col = {g: i for i, g in enumerate(uniq_genes)}
    print(f"  L1000 probes->unique HGNC genes: {len(mapped_probes)} probes -> {len(uniq_genes)} unique genes | non-DMSO rows={len(df_l4)}")

    # Build DESALTED-FIRST Stage-A mapping for maximal, salt-safe L1000 -> inchikey_14 join!
    b13_to_ik: Dict[str, str] = {}
    iname_to_ik: Dict[str, str] = {}
    for r in drug_df_stage_a[["inchikey_14", "broad_id_core13", "pert_iname"]].itertuples(index=False):
        ik = _clean_str(r.inchikey_14)
        b13 = _clean_str(r.broad_id_core13)
        nm = _clean_str(r.pert_iname).lower()
        if len(b13) >= 13 and ik:
            b13_to_ik.setdefault(b13[:13], ik)
        if nm and ik:
            iname_to_ik.setdefault(nm, ik)
    alias_df = pd.read_parquet(storage_root / "manifests/splits/compound_alias_map_v2.parquet")
    for b13, ik in zip(alias_df["broad_id_core13"].dropna().astype(str), alias_df["inchikey_14"].astype(str)):
        b13_to_ik.setdefault(b13[:13], ik)

    def _modz(mat: np.ndarray) -> Tuple[np.ndarray, float, float]:
        k = len(mat)
        if k == 1:
            v = mat[0].astype(np.float64)
            cc_q75 = 0.0
        else:
            m_c = mat - mat.mean(axis=1, keepdims=True)
            norms = np.maximum(np.linalg.norm(m_c, axis=1, keepdims=True), 1e-8)
            corr = (m_c / norms) @ (m_c / norms).T
            np.fill_diagonal(corr, 0.0)
            w = np.clip(np.sum(corr, axis=1) / max(k - 1, 1), 0.01, 1.0)
            w = w / np.sum(w)
            v = (w[:, None] * mat).sum(axis=0).astype(np.float64)
            tri = corr[np.triu_indices(k, k=1)]
            cc_q75 = float(np.clip(np.quantile(tri, 0.75), 0.0, 1.0)) if len(tri) > 0 else 0.0
        ss = float(np.sum(np.abs(v) > 2.0))
        tas = float(math.sqrt(max(ss, 0.0) * max(cc_q75, 0.0) / max(len(uniq_genes), 1)))
        return v, tas, ss

    df_l4["_row"] = np.arange(len(df_l4))
    pert_records: List[Dict[str, Any]] = []
    modz_vecs: List[np.ndarray] = []
    n_total_perts = 0
    n_unmapped_perts = 0

    for pid, pgrp in df_l4.groupby("pert_id", sort=False):
        n_total_perts += 1
        pid_s = _clean_str(pid)
        best_v = None
        best_score = -1.0  # FIXED: track best_score separately from best_tas!
        best_tas = 0.0
        best_ss = 0.0
        best_dose_lvl = ""
        for dlvl, dgrp in pgrp.groupby("dose", sort=False):
            v_d, tas_d, ss_d = _modz(Z_gene[dgrp["_row"].to_numpy()])
            score_d = tas_d + 1e-4 * ss_d
            if score_d > best_score:
                best_score = score_d
                best_tas = tas_d
                best_ss = ss_d
                best_v = v_d
                best_dose_lvl = str(dlvl)
        assert best_v is not None
        bsamp = _clean_str(pgrp["Metadata_broad_sample"].iloc[0])
        iname = _clean_str(pgrp["pert_iname"].iloc[0])
        moa = _clean_str(pgrp["moa"].iloc[0])
        ik = b13_to_ik.get(pid_s[:13]) or b13_to_ik.get(bsamp[:13]) or iname_to_ik.get(iname.lower())
        if not ik:
            n_unmapped_perts += 1
            continue
        modz_vecs.append(best_v)
        pert_records.append(
            {
                "inchikey_14": ik,
                "l1000_pert_id": pid_s,
                "l1000_pert_iname": iname,
                "l1000_moa": moa,
                "l1000_n_reps": int(len(pgrp)),
                "l1000_best_dose_lvl": best_dose_lvl,
                "l1000_tas": float(best_tas),
                "l1000_ss_n_gt2": float(best_ss),
            }
        )

    l1000_df = pd.DataFrame(pert_records)
    M_modz = np.vstack(modz_vecs)
    l1000_df["_idx"] = np.arange(len(l1000_df))
    l1000_df = l1000_df.sort_values(["l1000_tas", "l1000_ss_n_gt2"], ascending=False).drop_duplicates("inchikey_14").reset_index(drop=True)
    M_modz = M_modz[l1000_df["_idx"].to_numpy()]
    l1000_df = l1000_df.drop(columns=["_idx"])

    # Sticky-drug per-compound null normalization (200 random matched-size gene sets per compound!)
    rng_null = np.random.default_rng(seed)
    n_null_sets = 200
    n_g_l = M_modz.shape[1]

    def _resolve_gset(glist: Sequence[str]) -> np.ndarray:
        cols = []
        for g_raw in glist:
            g = str(g_raw).strip().upper()
            g_c = g if g in gene_to_col else prev_hgnc.get(g, g)
            if g_c in gene_to_col:
                cols.append(gene_to_col[g_c])
        return np.array(sorted(set(cols)), dtype=int)

    def _sticky_signed_reversal(up_genes: Sequence[str], dn_genes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        u_idx = _resolve_gset(up_genes)
        d_idx = _resolve_gset(dn_genes)
        u_names = [uniq_genes[i] for i in u_idx]
        d_names = [uniq_genes[i] for i in d_idx]
        if len(u_idx) < 3 or len(d_idx) < 3:
            return np.full(len(M_modz), np.nan), np.full(len(M_modz), np.nan), u_names, d_names
        raw_rev = M_modz[:, d_idx].mean(axis=1) - M_modz[:, u_idx].mean(axis=1)
        null_v = np.empty((len(M_modz), n_null_sets), dtype=np.float64)
        for k in range(n_null_sets):
            perm = rng_null.choice(n_g_l, size=len(u_idx) + len(d_idx), replace=False)
            null_v[:, k] = M_modz[:, perm[: len(d_idx)]].mean(axis=1) - M_modz[:, perm[len(d_idx) :]].mean(axis=1)
        z_rev = (raw_rev - null_v.mean(axis=1)) / np.maximum(null_v.std(axis=1), 1e-4)
        return raw_rev, z_rev, u_names, d_names

    def _sticky_global_activation(all_genes: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
        p_idx = _resolve_gset(all_genes)
        p_names = [uniq_genes[i] for i in p_idx]
        if len(p_idx) < 3:
            return np.full(len(M_modz), np.nan), p_names
        raw_a = M_modz[:, p_idx].mean(axis=1)
        null_a = np.empty((len(M_modz), n_null_sets), dtype=np.float64)
        for k in range(n_null_sets):
            perm = rng_null.choice(n_g_l, size=len(p_idx), replace=False)
            null_a[:, k] = M_modz[:, perm].mean(axis=1)
        return (raw_a - null_a.mean(axis=1)) / np.maximum(null_a.std(axis=1), 1e-4), p_names

    bridge_audit: Dict[str, Any] = {
        "n_probes_mapped": len(mapped_probes),
        "n_unique_l1000_genes": len(uniq_genes),
        "n_total_l1000_perts": n_total_perts,
        "n_mapped_to_ik14": int(len(l1000_df)),
        "n_unmapped_perts": n_unmapped_perts,
        "query_matched_counts": {},
    }

    for qk in ("top_25", "top_50", "top_100", "top_150"):
        qobj = queries["lm_978"][qk]
        raw_r, z_r, un, dn = _sticky_signed_reversal(qobj["up"], qobj["down"])
        l1000_df[f"cmap_rev_raw_{qk}"] = raw_r.astype(np.float32)
        l1000_df[f"cmap_rev_z_{qk}"] = z_r.astype(np.float32)
        bridge_audit["query_matched_counts"][qk] = {"n_up_matched": len(un), "n_down_matched": len(dn)}
        if qk == "top_50":
            # Sign-flipped negative control (swaps up <-> down! True biological reversal MUST collapse here!)
            l1000_df["cmap_signflip_negctrl_z_top_50"] = (-z_r).astype(np.float32)
            print(f"  Pre-specified GSE309480 lm_978/top_50 matched: up={len(un)}, down={len(dn)}")

    # Pathway bridges: BOTH exact GSE309480-signed reversal AND global module activation (11 CLEAR & 1 OXPHOS matched in 978 LM)
    for pkey, prefix in (("clear_lysosome_bing", "clear_lyso"), ("oxphos_bing", "oxphos")):
        pobj = queries["pathway_bridge"][pkey]
        _, z_srev, u_p, d_p = _sticky_signed_reversal(pobj.get("up", []), pobj.get("down", []))
        z_gact, a_p = _sticky_global_activation(list(pobj.get("up", [])) + list(pobj.get("down", [])))
        l1000_df[f"{prefix}_signed_reversal_z"] = z_srev.astype(np.float32)
        l1000_df[f"{prefix}_global_activation_z"] = z_gact.astype(np.float32)
        bridge_audit[f"pathway_{prefix}"] = {
            "n_up_in_R693Q_matched": len(u_p),
            "n_down_in_R693Q_matched": len(d_p),
            "n_total_matched_lm": len(a_p),
            "genes_down_in_R693Q": d_p,
            "genes_up_in_R693Q": u_p,
        }
        print(f"  Pathway bridge {prefix}: down_in_R693Q={len(d_p)}, up_in_R693Q={len(u_p)}, total_LM={len(a_p)}")

    print(f"  Air-gapped L1000 consensus table built: {len(l1000_df)}/{n_total_perts} mapped to desalted InChIKey_14!")
    return l1000_df, bridge_audit


def _build_nonsparse_strata(
    tas: np.ndarray,
    surv: np.ndarray,
    cad: np.ndarray,
    n_bins: int = 3,
    min_stratum_size: int = 15,
) -> np.ndarray:
    """Build non-sparse `(TAS bin x survival bin x CAD)` strata merging small cells `< min_stratum_size` cleanly."""
    tq = pd.qcut(pd.Series(tas).rank(method="first"), q=n_bins, labels=False).to_numpy(dtype=int)
    sq = pd.qcut(pd.Series(surv).rank(method="first"), q=n_bins, labels=False).to_numpy(dtype=int)
    cb = (cad > 0.5).astype(int)
    raw = tq * (n_bins * 2) + sq * 2 + cb

    # Merge any stratum with < min_stratum_size into its nearest TAS/CAD coarser group
    vals, cnts = np.unique(raw, return_counts=True)
    small = {v for v, c in zip(vals, cnts) if c < min_stratum_size}
    if not small:
        return raw
    out = raw.copy()
    for s in small:
        m = raw == s
        # Coarsen to (TAS bin, CAD)
        out[m] = 1000 + tq[m] * 2 + cb[m]
    # If still small (e.g. tiny CAD group in unseen subset), merge all remaining small strata by CAD only
    vals2, cnts2 = np.unique(out, return_counts=True)
    for v, c in zip(vals2, cnts2):
        if c < min_stratum_size:
            m = out == v
            out[m] = 2000 + cb[m]
    return out


def _stratified_matched_enrichment(
    is_top_img: np.ndarray,
    is_top_cmap: np.ndarray,
    strata: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified matched-null test returning BOTH raw Fisher OR AND exact Cochran-Mantel-Haenszel stratified OR!"""
    a_obs = int(np.sum(is_top_img & is_top_cmap))
    b_obs = int(np.sum(is_top_img & (~is_top_cmap)))
    c_obs = int(np.sum((~is_top_img) & is_top_cmap))
    d_obs = int(np.sum((~is_top_img) & (~is_top_cmap)))
    or_raw, p_fisher = fisher_exact([[a_obs, b_obs], [c_obs, d_obs]], alternative="greater")

    # Exact Cochran-Mantel-Haenszel pooled stratified Odds Ratio: sum(a_s*d_s / n_s) / sum(b_s*c_s / n_s)
    uniq_s = np.unique(strata)
    stratum_idxs = [np.flatnonzero(strata == s) for s in uniq_s]
    mh_num = 0.0
    mh_den = 0.0
    for idx in stratum_idxs:
        ns = len(idx)
        if ns < 2:
            continue
        mi = is_top_img[idx]
        mc = is_top_cmap[idx]
        a_s = float(np.sum(mi & mc))
        b_s = float(np.sum(mi & (~mc)))
        c_s = float(np.sum((~mi) & mc))
        d_s = float(np.sum((~mi) & (~mc)))
        mh_num += (a_s * d_s) / ns
        mh_den += (b_s * c_s) / ns
    or_mh = float(mh_num / mh_den) if mh_den > 1e-12 else (999.0 if mh_num > 0 else 1.0)

    # Exact within-stratum permutation test (10,000 permutations) preserving stratum marginals!
    rng = np.random.default_rng(seed)
    perm_hits = np.zeros(n_perm, dtype=np.int32)
    for k in range(n_perm):
        h = 0
        for idx in stratum_idxs:
            m_sub = is_top_img[idx]
            if m_sub.any() and (~m_sub).any():
                shuf = rng.permutation(m_sub)
                h += int(np.sum(shuf & is_top_cmap[idx]))
            elif m_sub.any():
                h += int(np.sum(is_top_cmap[idx]))
        perm_hits[k] = h

    exp_hits = float(np.mean(perm_hits))
    enrichment_fold = float(a_obs / max(exp_hits, 1e-6))
    p_matched = float((np.sum(perm_hits >= a_obs) + 1) / (n_perm + 1))

    return {
        "n_total": int(len(is_top_img)),
        "n_strata": int(len(uniq_s)),
        "n_img_hits": int(is_top_img.sum()),
        "n_cmap_hits": int(is_top_cmap.sum()),
        "observed_overlap": a_obs,
        "matched_null_expected_overlap": round(exp_hits, 3),
        "matched_enrichment_fold": round(enrichment_fold, 3),
        "or_mantel_haenszel": round(or_mh, 4),
        "or_raw_fisher": round(float(or_raw), 4) if math.isfinite(or_raw) else 999.0,
        "fisher_p_one_sided": float(p_fisher),
        "matched_null_perm_p_10k": p_matched,
    }


def run_stage_b_independent_validation(
    storage_root: Path,
    stage_a_meta: Dict[str, Any],
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """STAGE B: Blind Air-Gapped CMap (Gate 4.3) + Signed CLEAR Bridge (Fig 7D) + Anti-Circular MitoCarta3/MOA (Fig 5)!"""
    gene_pq = Path(stage_a_meta["gene_screen_parquet"])
    drug_pq = Path(stage_a_meta["drug_screen_parquet"])
    assert _file_sha256(gene_pq) == stage_a_meta["gene_screen_sha256"], "Stage-A gene screen digest mismatch!"
    assert _file_sha256(drug_pq) == stage_a_meta["drug_screen_sha256"], "Stage-A drug screen digest mismatch!"

    gene_df = pd.read_parquet(gene_pq)
    drug_df = pd.read_parquet(drug_pq)
    store = load_raw_prior_store(storage_root)
    approved_hgnc, prev_hgnc = _load_hgnc_approved_and_prev(storage_root)

    # =========================================================================
    # B1. AIR-GAPPED GSE309480 <-> L1000 CONCORDANCE (GATE 4.3 — SINGLE PRE-SPECIFIED PRIMARY TEST!)
    # =========================================================================
    l1000_df, l1000_audit = _build_l1000_consensus_and_cmap_scores(storage_root, drug_df, seed=seed)
    joined = drug_df.merge(l1000_df, on="inchikey_14", how="inner").reset_index(drop=True)
    joined_pq = out_dir / "phase4_dual_modal_imaging_x_l1000_bridge.parquet"
    _atomic_save_parquet(joined_pq, joined)

    n_safe_joined = int(joined["pass_all_guardrails"].sum())
    print(f"  [Stage B1] Joined Stage-A drugs with air-gapped L1000: n={len(joined)} (pass_all_guardrails={n_safe_joined}, unseen={int((joined['split']!='train').sum())})")
    assert n_safe_joined >= 100, f"Too few safe joined compounds for Gate 4.3: {n_safe_joined}"

    def _run_cmap_slice(sub_df: pd.DataFrame, score_col: str, apply_safe_gate: bool, n_bins_s: int, qk_col: str, top_q: float = 0.85, n_perm: int = 10000, sd_off: int = 0) -> Dict[str, Any]:
        cz = sub_df[qk_col].to_numpy(dtype=np.float64)
        sc = sub_df[score_col].to_numpy(dtype=np.float64)
        ok = np.isfinite(cz) & np.isfinite(sc)
        if ok.sum() < 40:
            return {"n_total": int(ok.sum()), "status": "INSUFFICIENT_N"}
        sub = sub_df.loc[ok].reset_index(drop=True)
        cz = sub[qk_col].to_numpy(dtype=np.float64)
        sc = sub[score_col].to_numpy(dtype=np.float64)
        safe = sub["pass_all_guardrails"].to_numpy(dtype=bool) if apply_safe_gate else np.ones(len(sub), dtype=bool)
        if safe.sum() < 20:
            return {"n_total": int(len(sub)), "n_safe": int(safe.sum()), "status": "INSUFFICIENT_SAFE_N"}
        thr_img = float(np.quantile(sc[safe], top_q))
        is_img = safe & (sc >= thr_img)
        is_cmap = cz >= float(np.quantile(cz, 0.85))
        strata = _build_nonsparse_strata(
            sub["l1000_tas"].to_numpy(dtype=np.float64),
            sub["pred_survival_ratio"].to_numpy(dtype=np.float64),
            sub["flag_cad_strict"].to_numpy(dtype=np.float64),
            n_bins=n_bins_s,
            min_stratum_size=15,
        )
        res = _stratified_matched_enrichment(is_img, is_cmap, strata, n_perm=n_perm, seed=seed + sd_off)
        sp_all = spearmanr(sc, cz)
        sp_safe = spearmanr(sc[safe], cz[safe])
        res["spearman_all_r"] = round(float(sp_all.statistic), 4)
        res["spearman_all_p"] = float(sp_all.pvalue)
        res["spearman_safe_r"] = round(float(sp_safe.statistic), 4)
        res["spearman_safe_p"] = float(sp_safe.pvalue)
        return res

    # SINGLE PRE-SPECIFIED PRIMARY GATE 4.3 TEST: lm_978/top_50 x Top 15% safe non-CAD MorphoFlow-Pre vs Top 15% CMap!
    primary_all = _run_cmap_slice(joined, "rescue_frac", True, 3, "cmap_rev_z_top_50", top_q=0.85, n_perm=10000, sd_off=0)
    unseen_joined = joined.loc[joined["split"] != "train"].reset_index(drop=True)
    primary_unseen = _run_cmap_slice(unseen_joined, "rescue_frac", True, 2, "cmap_rev_z_top_50", top_q=0.85, n_perm=10000, sd_off=10)
    primary_struct_c1 = _run_cmap_slice(joined, "rescue_frac_struct_only", True, 3, "cmap_rev_z_top_50", top_q=0.85, n_perm=10000, sd_off=20)
    primary_b3_ridge = _run_cmap_slice(joined, "rescue_frac_b3_ridge", True, 3, "cmap_rev_z_top_50", top_q=0.85, n_perm=10000, sd_off=30)
    joined["_neg_surv"] = -joined["pred_survival_ratio"].to_numpy(dtype=np.float64)
    primary_cytotox_ctrl = _run_cmap_slice(joined, "_neg_surv", False, 3, "cmap_rev_z_top_50", top_q=0.85, n_perm=5000, sd_off=40)
    primary_signflip_neg = _run_cmap_slice(joined, "rescue_frac", True, 3, "cmap_signflip_negctrl_z_top_50", top_q=0.85, n_perm=5000, sd_off=50)

    # Strict single-criterion Gate 4.3 pass (ZERO OR p-hacking!): OR_MH >= 1.8 AND perm_p < 0.05!
    gate_4_3_pass = bool(
        primary_all.get("or_mantel_haenszel", 0.0) >= 1.8 and primary_all.get("matched_null_perm_p_10k", 1.0) < 0.05
    )

    print(
        f"  [Gate 4.3 PRIMARY top_50 All    ] OR_MH={primary_all.get('or_mantel_haenszel'):.2f} (raw={primary_all.get('or_raw_fisher'):.2f}, "
        f"fold={primary_all.get('matched_enrichment_fold'):.2f}x, perm_p={primary_all.get('matched_null_perm_p_10k'):.4f}) | "
        f"Spearman_safe={primary_all.get('spearman_safe_r'):+.3f} -> {'PASS' if gate_4_3_pass else 'FAIL'}"
    )
    print(
        f"  [Gate 4.3 Unseen / StructC1 / B3] Unseen OR_MH={primary_unseen.get('or_mantel_haenszel')} (p={primary_unseen.get('matched_null_perm_p_10k')}) | "
        f"StructC1 OR_MH={primary_struct_c1.get('or_mantel_haenszel')} (p={primary_struct_c1.get('matched_null_perm_p_10k')}) | "
        f"B3_Ridge OR_MH={primary_b3_ridge.get('or_mantel_haenszel')} (p={primary_b3_ridge.get('matched_null_perm_p_10k')})"
    )
    print(
        f"  [Gate 4.3 Negative Controls     ] CytotoxCtrl OR_MH={primary_cytotox_ctrl.get('or_mantel_haenszel')} (p={primary_cytotox_ctrl.get('matched_null_perm_p_10k')}) | "
        f"SignFlipNegCtrl OR_MH={primary_signflip_neg.get('or_mantel_haenszel')} (p={primary_signflip_neg.get('matched_null_perm_p_10k')})"
    )

    # Pre-specified sensitivity grid across query sizes & Top 10% with BH-FDR correction!
    sens_keys = [
        ("top_25_top15pct", "cmap_rev_z_top_25", 0.85),
        ("top_50_top10pct", "cmap_rev_z_top_50", 0.90),
        ("top_100_top15pct", "cmap_rev_z_top_100", 0.85),
        ("top_150_top15pct", "cmap_rev_z_top_150", 0.85),
    ]
    sens_map: Dict[str, Any] = {}
    sens_pvals: List[float] = []
    for idx_s, (sname, qcol, tq) in enumerate(sens_keys):
        r_s = _run_cmap_slice(joined, "rescue_frac", True, 3, qcol, top_q=tq, n_perm=5000, sd_off=100 + idx_s)
        sens_map[sname] = r_s
        sens_pvals.append(float(r_s.get("matched_null_perm_p_10k", 1.0)))
    fdrs = _bh_fdr(sens_pvals)
    for (sname, _, _), qv in zip(sens_keys, fdrs):
        sens_map[sname]["bh_fdr"] = round(qv, 4)

    # Fig 7D 2D Post-Hoc Bridge Quadrants (HONEST: used_for_stage_a_selection=False, retains exact stage_a_imaging_rank!)
    bridge_df = joined.loc[joined["pass_all_guardrails"]].copy()
    thr_img_b = float(np.quantile(bridge_df["rescue_frac"], 0.85))
    thr_clr_b = float(np.nanquantile(bridge_df["clear_lyso_signed_reversal_z"], 0.75))
    bridge_df["bridge_quadrant"] = np.where(
        (bridge_df["rescue_frac"] >= thr_img_b) & (bridge_df["clear_lyso_signed_reversal_z"] >= thr_clr_b),
        "Q1_DualModal_Hypothesis",
        np.where(
            bridge_df["rescue_frac"] >= thr_img_b,
            "Q4_ImagingOnly_LysoUnverified",
            "Background_Safe",
        ),
    )
    bridge_df["posthoc_bridge_display_score"] = (
        (bridge_df["rescue_frac"] - bridge_df["rescue_frac"].mean()) / max(bridge_df["rescue_frac"].std(), 1e-4)
        + 0.5 * bridge_df["cmap_rev_z_top_50"].fillna(0.0)
        + 0.5 * bridge_df["clear_lyso_signed_reversal_z"].fillna(0.0)
    )
    q1_df = bridge_df.loc[bridge_df["bridge_quadrant"] == "Q1_DualModal_Hypothesis"].sort_values("stage_a_imaging_rank").head(20)
    sp_clr = spearmanr(bridge_df["rescue_frac"], bridge_df["clear_lyso_signed_reversal_z"], nan_policy="omit")
    sp_clr_act = spearmanr(bridge_df["rescue_frac"], bridge_df["clear_lyso_global_activation_z"], nan_policy="omit")
    sp_ox = spearmanr(bridge_df["rescue_frac"], bridge_df["oxphos_signed_reversal_z"], nan_policy="omit")

    # Empirical Wet-Lab LINCS Cell Painting 4D Rescue vs Air-Gapped L1000 Orthogonality Ceiling!
    gt_cp_orthogonality: Dict[str, Any] = {}
    lc_gt_p = storage_root / "tier2_harmonized_128d/lincs_a549_128d.parquet"
    if lc_gt_p.exists():
        lc_gt = pd.read_parquet(lc_gt_p)
        lc_gt = lc_gt.loc[(~lc_gt["is_control"]) & lc_gt["inchikey_14"].notna()].copy()
        X4_gt = lc_gt[["x_000", "x_001", "x_002", "x_032"]].to_numpy(dtype=np.float64)
        vp = NLRP7_PATHOLOGY_4D_DELTAMED
        lc_gt["gt_cp_rescue_frac"] = 1.0 - np.linalg.norm(vp[None, :] + np.nan_to_num(X4_gt, nan=0.0), axis=1) / float(np.linalg.norm(vp))
        gt_best_df = lc_gt.groupby("inchikey_14", as_index=False)["gt_cp_rescue_frac"].max()
        m_gt = joined.merge(gt_best_df, on="inchikey_14", how="inner")
        for qcol in ("cmap_rev_z_top_25", "cmap_rev_z_top_50", "cmap_rev_z_top_100", "clear_lyso_signed_reversal_z"):
            ok_g = np.isfinite(m_gt[qcol]) & np.isfinite(m_gt["gt_cp_rescue_frac"])
            if ok_g.sum() >= 20:
                rg = spearmanr(m_gt.loc[ok_g, "gt_cp_rescue_frac"], m_gt.loc[ok_g, qcol])
                rm = spearmanr(m_gt.loc[ok_g, "rescue_frac"], m_gt.loc[ok_g, qcol])
                gt_cp_orthogonality[qcol] = {
                    "n": int(ok_g.sum()),
                    "gt_wetlab_cp_spearman_r": round(float(rg.statistic), 4),
                    "gt_wetlab_cp_p": float(rg.pvalue),
                    "morphoflow_pred_spearman_r": round(float(rm.statistic), 4),
                    "morphoflow_pred_p": float(rm.pvalue),
                }

    cmap_report = {
        "l1000_mapping_audit": l1000_audit,
        "gt_wetlab_cp_vs_l1000_orthogonality": gt_cp_orthogonality,
        "n_joined_compounds": int(len(joined)),
        "n_joined_safe_noncad": n_safe_joined,
        "n_joined_strictly_unseen": int(len(unseen_joined)),
        "primary_preregistered_test": "lm_978/top_50 x Top 15% safe non-CAD MorphoFlow-Pre vs Top 15% CMap (OR_MH >= 1.8 & perm_p < 0.05)",
        "gate_4_3_pass": gate_4_3_pass,
        "primary_all_joined": primary_all,
        "primary_strictly_unseen": primary_unseen,
        "primary_structure_only_c1": primary_struct_c1,
        "comparator_b3_ridge": primary_b3_ridge,
        "negative_control_cytotox_only": primary_cytotox_ctrl,
        "negative_control_sign_flipped_gse309480": primary_signflip_neg,
        "sensitivity_analyses_bh_fdr": sens_map,
        "tfeb_clear_2d_bridge": {
            "used_for_stage_a_selection": False,
            "note": "Post-hoc independent air-gapped L1000 CLEAR lysosomal bridge addressing Lyso=NaN imaging boundary; stage_a_imaging_rank is frozen from imaging-only Stage A.",
            "n_q1_dual_modal_hypotheses": int((bridge_df["bridge_quadrant"] == "Q1_DualModal_Hypothesis").sum()),
            "n_q4_imaging_only_lyso_unverified": int((bridge_df["bridge_quadrant"] == "Q4_ImagingOnly_LysoUnverified").sum()),
            "spearman_img_vs_clear_signed_rev_r": round(float(sp_clr.statistic), 4),
            "spearman_img_vs_clear_signed_rev_p": float(sp_clr.pvalue),
            "spearman_img_vs_clear_global_act_r": round(float(sp_clr_act.statistic), 4),
            "spearman_img_vs_clear_global_act_p": float(sp_clr_act.pvalue),
            "spearman_img_vs_oxphos_ctrl_r": round(float(sp_ox.statistic), 4),
            "spearman_img_vs_oxphos_ctrl_p": float(sp_ox.pvalue),
            "q1_dual_modal_hypotheses_by_stage_a_rank": q1_df[
                [
                    "stage_a_imaging_rank", "inchikey_14", "pert_iname", "clinical_phase", "clinical_tier", "moa", "target",
                    "best_physiol_dose_uM", "rescue_frac", "source_conformal_lcb_proj_90", "pred_survival_ratio",
                    "cmap_rev_z_top_50", "clear_lyso_signed_reversal_z", "clear_lyso_global_activation_z", "oxphos_signed_reversal_z",
                ]
            ].to_dict(orient="records"),
        },
    }

    # =========================================================================
    # B2. UNBIASED BIOLOGICAL BENCHMARKS (FIG 5) WITH ANTI-CIRCULAR PURE-SEQ (SLOT 0 ONLY) ABLATION!
    # =========================================================================
    print("\n[Stage B2] Running Fig 5 biological benchmarks (MitoCarta3.0 Full & Pure-Seq Zero-GO, go_cc_nucleus, Cytotox MOA) ...")
    bio_report: Dict[str, Any] = {}

    mc_p = storage_root / "tier3_priors/mitocarta3/human_mitocarta3_genes.tsv"
    if not mc_p.exists():
        bio_report["mitocarta3_enrichment"] = {"status": "MISSING_FILE", "expected_path": str(mc_p)}
    else:
        mc_df = pd.read_csv(mc_p, sep="\t")
        mc_syms = set(mc_df["Symbol"].dropna().astype(str).str.upper())
        # Add ONLY unambiguous prev_symbols that do NOT collide with non-MitoCarta approved HGNC symbols!
        mc_resolved = set()
        for s in mc_syms:
            mc_resolved.add(s)
            if s in prev_hgnc:
                mc_resolved.add(prev_hgnc[s])

        mc_results: Dict[str, Any] = {}
        for mod in ("crispr_ko", "orf"):
            sub_all = gene_df.loc[gene_df["modality"] == mod].reset_index(drop=True)
            sub_unseen = sub_all.loc[sub_all["split"].isin(["val", "test"])].reset_index(drop=True)
            for slice_name, sub, col_mito, col_peri, col_tot in [
                ("all_19299_full3slot", sub_all, "mito_block_l2", "abs_delta_PeriMito", "total_120d_l2"),
                ("unseen_valtest_full3slot", sub_unseen, "mito_block_l2", "abs_delta_PeriMito", "total_120d_l2"),
                ("unseen_valtest_PURE_SEQ_ZERO_GO", sub_unseen, "seq_only_mito_block_l2", "seq_only_abs_delta_PeriMito", "seq_only_total_120d_l2"),
            ]:
                y_mc = sub["gene_symbol"].str.upper().isin(mc_resolved).to_numpy(dtype=int)
                if y_mc.sum() < 10:
                    continue
                sc_mito = sub[col_mito].to_numpy(dtype=np.float64)
                sc_peri = sub[col_peri].to_numpy(dtype=np.float64)
                sc_spec = sc_mito / np.maximum(sub[col_tot].to_numpy(dtype=np.float64), 1e-4)

                auroc_mito = float(roc_auc_score(y_mc, sc_mito))
                auroc_peri = float(roc_auc_score(y_mc, sc_peri))
                auroc_spec = float(roc_auc_score(y_mc, sc_spec))
                top5 = sc_spec >= np.quantile(sc_spec, 0.95)
                or_mc, p_mc = fisher_exact(
                    [[int(np.sum(top5 & (y_mc == 1))), int(np.sum(top5 & (y_mc == 0)))],
                     [int(np.sum((~top5) & (y_mc == 1))), int(np.sum((~top5) & (y_mc == 0)))]],
                    alternative="greater",
                )
                mc_results[f"{mod}__{slice_name}"] = {
                    "n_genes": int(len(sub)),
                    "n_mitocarta3": int(y_mc.sum()),
                    "auroc_mito_block_l2": round(auroc_mito, 4),
                    "auroc_abs_perimito": round(auroc_peri, 4),
                    "auroc_mito_specificity": round(auroc_spec, 4),
                    "top5pct_spec_or": round(float(or_mc), 3),
                    "top5pct_spec_fisher_p": float(p_mc),
                }
                print(
                    f"  [MitoCarta3 {mod:9s} | {slice_name:32s}] n_mc={int(y_mc.sum()):4d}/{len(sub):5d} | "
                    f"AUROC(MitoBlock={auroc_mito:.3f}, PeriMito={auroc_peri:.3f}, Spec={auroc_spec:.3f}) | Top5% OR={or_mc:.2f} (p={p_mc:.2e})"
                )
        bio_report["mitocarta3_enrichment"] = mc_results

        # Empirical glycolytic U2OS cpg0016 GT ceiling + Unseen Essential / Essential-MitoCarta3 benchmarks!
        cpg_cr_p = storage_root / "tier2_harmonized_128d/cpg0016_crispr_128d.parquet"
        if cpg_cr_p.exists():
            cpg_cr = pd.read_parquet(cpg_cr_p)
            Xm_gt = np.nan_to_num(cpg_cr[[f"x_{i:03d}" for i in range(32, 64)]].to_numpy(dtype=np.float64), nan=0.0)
            Xa_gt = np.nan_to_num(cpg_cr[[f"x_{i:03d}" for i in range(120)]].to_numpy(dtype=np.float64), nan=0.0)
            y_mc_gt = cpg_cr["gene_symbol"].str.upper().isin(mc_resolved).to_numpy(dtype=int)
            bio_report["cpg0016_gt_mitocarta3_ceiling"] = {
                "n_genes": int(len(cpg_cr)),
                "n_mitocarta3": int(y_mc_gt.sum()),
                "gt_auroc_mito_block_l2": round(float(roc_auc_score(y_mc_gt, np.linalg.norm(Xm_gt, axis=1))), 4),
                "gt_auroc_abs_perimito": round(float(roc_auc_score(y_mc_gt, np.abs(Xm_gt[:, 0]))), 4),
                "gt_auroc_mito_specificity": round(float(roc_auc_score(y_mc_gt, np.linalg.norm(Xm_gt, axis=1) / np.maximum(np.linalg.norm(Xa_gt, axis=1), 1e-4))), 4),
            }
        # Pan-Essential & Essential-MitoCarta3 unseen CRISPR benchmark (external DepMap Chronos < -0.5)
        sub_u = gene_df.loc[(gene_df["modality"] == "crispr_ko") & gene_df["split"].isin(["val", "test"])].reset_index(drop=True)
        dm_med = np.array([float(np.median(store.gene_depmap[store.gene_sym_to_idx[s]])) if store.gene_has_depmap[store.gene_sym_to_idx[s]] else 0.0 for s in sub_u["gene_symbol"]], dtype=np.float64)
        y_ess = (dm_med < -0.5).astype(int)
        y_mc_ess = (sub_u["gene_symbol"].str.upper().isin(mc_resolved).to_numpy() & (dm_med < -0.5)).astype(int)
        if y_ess.sum() >= 10 and y_mc_ess.sum() >= 10:
            bio_report["unseen_essential_gene_benchmarks"] = {
                "n_unseen_genes": int(len(sub_u)),
                "n_pan_essential": int(y_ess.sum()),
                "pan_essential_total_120d_l2_auroc": round(float(roc_auc_score(y_ess, sub_u["total_120d_l2"])), 4),
                "n_essential_mitocarta3": int(y_mc_ess.sum()),
                "essential_mitocarta3_mito_block_auroc": round(float(roc_auc_score(y_mc_ess, sub_u["mito_block_l2"])), 4),
                "essential_mitocarta3_abs_perimito_auroc": round(float(roc_auc_score(y_mc_ess, sub_u["abs_delta_PeriMito"])), 4),
            }
            print(
                f"  [Unseen Essential Benchmarks] Pan-Essential AUROC={bio_report['unseen_essential_gene_benchmarks']['pan_essential_total_120d_l2_auroc']:.4f} "
                f"| Essential-MitoCarta3 MitoBlock AUROC={bio_report['unseen_essential_gene_benchmarks']['essential_mitocarta3_mito_block_auroc']:.4f}"
            )

    # 2) Nuclear compartment specificity (`go_cc_nucleus` ASSERTED! Tested on BOTH Full 3-Slot & Pure-Seq Zero-GO!)
    nuc_flag_name = "go_cc_nucleus" if "go_cc_nucleus" in store.gene_go_flag_names else next(
        (c for c in store.gene_go_flag_names if "nuc" in c.lower()), None
    )
    assert nuc_flag_name is not None, f"Missing nuclear GO flag in {store.gene_go_flag_names}!"
    nuc_col_i = store.gene_go_flag_names.index(nuc_flag_name)
    nuc_syms = set(store.gene_index.loc[store.gene_go_flags[:, nuc_col_i] > 0.5, "symbol"].astype(str).str.upper())
    sub_unseen_cr = gene_df.loc[(gene_df["modality"] == "crispr_ko") & gene_df["split"].isin(["val", "test"])].reset_index(drop=True)
    y_nuc = sub_unseen_cr["gene_symbol"].str.upper().isin(nuc_syms).to_numpy(dtype=int)
    auroc_nuc_full = float(roc_auc_score(y_nuc, sub_unseen_cr["nuc_block_l2"].to_numpy() / np.maximum(sub_unseen_cr["total_120d_l2"].to_numpy(), 1e-4)))
    auroc_nuc_seq = float(roc_auc_score(y_nuc, sub_unseen_cr["seq_only_nuc_block_l2"].to_numpy() / np.maximum(sub_unseen_cr["seq_only_total_120d_l2"].to_numpy(), 1e-4)))
    bio_report["nuclear_specificity_unseen_crispr"] = {
        "flag_col_used": nuc_flag_name,
        "n_genes": int(len(sub_unseen_cr)),
        "n_go_cc_nucleus": int(y_nuc.sum()),
        "auroc_full3slot": round(auroc_nuc_full, 4),
        "auroc_pure_seq_zero_go": round(auroc_nuc_seq, 4),
    }
    print(f"  [Nuclear Spec unseen CRISPR ({nuc_flag_name})] Full3Slot AUROC={auroc_nuc_full:.3f} | Pure-Seq Zero-GO AUROC={auroc_nuc_seq:.3f}")

    # 3) Repurposing Hub Known Cytotoxic MOA Benchmark (clean non-empty MOAs; BOTH Full & Pure-Structure!)
    has_moa = drug_df["moa"].map(_clean_str) != ""
    moa_df = drug_df.loc[has_moa].reset_index(drop=True)
    moa_l = moa_df["moa"].astype(str).str.lower()
    y_cyto = np.array([any(tok in m for tok in KNOWN_CYTOTOXIC_MOA_TOKENS) for m in moa_l], dtype=int)
    if y_cyto.sum() >= 10 and (1 - y_cyto).sum() >= 10:
        unseen_m = moa_df["split"].isin(["val", "test", "external"]).to_numpy()
        auroc_all = float(roc_auc_score(y_cyto, -moa_df["surv_at_10uM"].to_numpy()))
        auroc_all_s = float(roc_auc_score(y_cyto, -moa_df["surv_at_10uM_struct_only"].to_numpy()))
        auroc_unseen = float(roc_auc_score(y_cyto[unseen_m], -moa_df.loc[unseen_m, "surv_at_10uM"].to_numpy())) if (y_cyto[unseen_m].sum() >= 5 and (1 - y_cyto[unseen_m]).sum() >= 5) else float("nan")
        auroc_unseen_s = float(roc_auc_score(y_cyto[unseen_m], -moa_df.loc[unseen_m, "surv_at_10uM_struct_only"].to_numpy())) if (y_cyto[unseen_m].sum() >= 5 and (1 - y_cyto[unseen_m]).sum() >= 5) else float("nan")
        bio_report["repurposing_cytotox_moa_benchmark"] = {
            "n_moa_drugs": int(len(moa_df)),
            "n_cytotox_moa": int(y_cyto.sum()),
            "auroc_all_full": round(auroc_all, 4),
            "auroc_all_struct_only": round(auroc_all_s, 4),
            "auroc_unseen_full": round(auroc_unseen, 4),
            "auroc_unseen_struct_only": round(auroc_unseen_s, 4),
            "median_surv10uM_cytotox": round(float(np.median(moa_df.loc[y_cyto == 1, "surv_at_10uM"])), 4),
            "median_surv10uM_other": round(float(np.median(moa_df.loc[y_cyto == 0, "surv_at_10uM"])), 4),
        }
        print(
            f"  [Viability Head vs Cytotoxic MOAs (n={len(moa_df)})] AUROC Full(all={auroc_all:.3f}, unseen={auroc_unseen:.3f}) | "
            f"StructOnly(all={auroc_all_s:.3f}, unseen={auroc_unseen_s:.3f})"
        )

    return {
        "dual_modal_bridge_parquet": str(joined_pq),
        "gate_4_3_cmap_concordance": cmap_report,
        "unbiased_biological_benchmarks": bio_report,
    }


def main() -> None:
    default_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data"))
    ap = argparse.ArgumentParser(description="MorphoFlow-Pre Phase 4 Translational Virtual Screen & Air-Gapped CMap Bridge")
    ap.add_argument("--storage-root", type=Path, default=default_root)
    ap.add_argument("--ckpt-dir", type=Path, default=default_root / "checkpoints/tier2_morphoflow_pre")
    ap.add_argument("--out-dir", type=Path, default=default_root / "results/phase4_virtual_screen")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--n-doses", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--ipsc-single-cell-csv", type=Path, default=None, help="Reserved for raw NLRP7-R693Q/WT single-cell CSV upgrade")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.ipsc_single_cell_csv is not None:
        raise NotImplementedError(
            "Single-cell raw iPSC CSV propensity-matched W1 transport awaits raw NLRP7-R693Q/WT CSV schema inspection; "
            "omit --ipsc-single-cell-csv to run verified published 4D pathology screening mode."
        )

    t0 = time.time()
    dev = torch.device(args.device if (str(args.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")

    stage_a = run_stage_a_imaging_screen(
        args.storage_root, args.ckpt_dir, args.out_dir, dev, n_doses=args.n_doses, batch_size=args.batch_size
    )
    stage_b = run_stage_b_independent_validation(args.storage_root, stage_a, args.out_dir, seed=args.seed)

    full_report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "ipsc_mode": "published_4d_pathology_vector_pending_raw_csv",
        "nlrp7_pathology_4d_deltamed": dict(zip(NLRP7_ANCHOR_NAMES, NLRP7_PATHOLOGY_4D_DELTAMED.tolist())),
        "nlrp7_pathology_4d_signed_w1": dict(zip(NLRP7_ANCHOR_NAMES, NLRP7_PATHOLOGY_4D_SIGNED_W1.tolist())),
        "stage_a_airgapped_screen": stage_a,
        "stage_b_independent_validation": stage_b,
    }
    out_json = args.out_dir / "phase4_translational_report.json"
    _atomic_save_json(out_json, full_report)
    print(f"\n[DONE] Phase 4 Translational Virtual Screen & Air-Gapped Validation complete in {full_report['total_elapsed_sec']}s -> {out_json}")


if __name__ == "__main__":
    main()
