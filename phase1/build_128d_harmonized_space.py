"""Phase 1 Tier-2 Harmonizer: Zero-Leakage Channel-Orthogonalized 128D Physical-Prefix Space.

Key harmonization invariants:
  1. Rotation-Invariant Texture Angle Averaging (`_3_00..03 -> _3_mean_256`) applied identically across Tier-2 & Tier-1
     so Dual-Granularity single-cell and well-level feature vocabularies match 1-to-1!
  2. Balanced 3-Modality Train-Only 128D Basis (`1/3 CRISPR + 1/3 ORF + 1/3 Compound`, STRICTLY `split == 'train'` in
     `cpg0016` U2OS ONLY — ZERO val/test, ZERO Cell Health, ZERO LINCS, ZERO RxRx3 HUVEC, ZERO forbidden shortcut cols!).
  3. Exact Per-Anchor Gram-Schmidt Centering (`anc_mean` persisted in `basis_128d_train_only.npz`; per-anchor masking so
     missing 1 anchor never skips orthogonalizing observed anchors!).
  4. Train-Calibrated Subspace Identifiability Masking for partial-column cohorts (Cell Health / RxRx3): keeps ONLY PCs
     with subspace observability `c_k >= 0.45` AND train-split correlation `r_k >= 0.70`, rescaled by train-split
     `pc_std_sub[k]` (`ridge_partial = 0.02`, ZERO 20% amplitude cliff, ZERO low-rank hallucinated PCs!).
  5. Canonical Desalted `InChIKey_14` across ALL compound cohorts (`compound_alias_map_v2` for cpg0016 & LINCS;
     `standardize_smiles_to_scaffold` for RxRx3 HUVEC) + retains HUVEC-unique compounds as `split='external_huvec_unseen'`!
  6. Exact `nanmedian` consensus across ALL cohorts (including 803k-well `cpg0016_compound` + multi-center source table for
     Axis-4 cross-microscope LOCO), verified Cell Health gene typos (`ATP50->ATP5PO`, `BRAF1->BRAF`, `XBP->XBP1`, `KRAS-2A/2B`)
     & exact 4 summary slots (`vb_num_live_cells`, `vb_percent_dead`, `cc_cc_g2`, `cc_all_high_h2ax`), single-pass C1 cap on
     RxRx3, empirical cross-cohort channel correlation verification, and live runtime `Lyso=NaN` assertions on EVERY table!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from phase0.build_zero_leakage_splits import standardize_smiles_batch
from phase0.harmonize import canonicalize_cp_column


ANCHOR_SPECS: List[Tuple[int, str, List[str]]] = [
    (0, "anchor_nuclei_area", [r"^Nuclei_AreaShape_Area$"]),
    (1, "anchor_nuclei_eccentricity", [r"^Nuclei_AreaShape_Eccentricity$"]),
    (2, "anchor_nuclei_solidity", [r"^Nuclei_AreaShape_Solidity$"]),
    (32, "anchor_mito_perinuclear", [r"^Cytoplasm_Intensity_MeanIntensity_Mito$", r"^Cells_Intensity_MeanIntensity_Mito$"]),
    (33, "anchor_mito_texture_contrast", [r"^Cytoplasm_Texture_Contrast_Mito_3_mean(?:_256)?$", r"^Cells_Texture_Contrast_Mito_3_mean(?:_256)?$", r"^Cytoplasm_Texture_Contrast_Mito_3_00(?:_256)?$"]),
    (34, "anchor_mito_texture_entropy", [r"^Cytoplasm_Texture_Entropy_Mito_3_mean(?:_256)?$", r"^Cells_Texture_Entropy_Mito_3_mean(?:_256)?$", r"^Cytoplasm_Texture_Entropy_Mito_3_00(?:_256)?$"]),
    (35, "sens_mito_radial_1of4", [r"^Cytoplasm_RadialDistribution_MeanFrac_Mito_1of4$", r"^Cells_RadialDistribution_MeanFrac_Mito_1of4$"]),
    (36, "sens_mito_radial_2of4", [r"^Cytoplasm_RadialDistribution_MeanFrac_Mito_2of4$", r"^Cells_RadialDistribution_MeanFrac_Mito_2of4$"]),
]

BLOCK_SPECS: Dict[str, Tuple[int, int, List[int]]] = {
    "nuc": (3, 32, [0, 1, 2]),
    "mito": (37, 64, [32, 33, 34, 35, 36]),
    "er": (64, 80, []),
    "rna": (80, 96, []),
    "agp": (96, 112, []),
    "cell_shape": (112, 120, []),
}

# Verified Cell Health Broad sgRNA typos & exact negative-control labels
CELL_HEALTH_TYPO_MAP: Dict[str, str] = {
    "ATP50": "ATP5PO",
    "BRAF1": "BRAF",
    "XBP": "XBP1",
}
CELL_HEALTH_CTRL_EXACT: Set[str] = {"EMPTY", "CHR2", "LUC", "LACZ", "CTRL", "UNTREATED", "NO_GUIDE"}

# Verified forbidden shortcut tokens (must have 0 overlap with 128D basis!)
FORBIDDEN_BASIS_TOKENS = (
    "Number_Object_Number",
    "Location_",
    "AreaShape_Center_",
    "BoundingBox",
    "AreaShape_Orientation",
    "CenterMassIntensity_",
    "Brightfield",
    "Phase",
    "Illum",
    "Parent_",
    "Children_",
    "ExecutionTime",
    "Metadata_",
)

TEXTURE_ANGLE_RE = re.compile(r"^(.+_Texture_[A-Za-z0-9]+_[A-Za-z0-9]+_\d+)_(?:0[0-3]|[0-3])(?:_256)?$")


def _atomic_save_parquet(dst: Path, df: pd.DataFrame) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_save_json(dst: Path, obj: Dict[str, object]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, dst)


def _atomic_save_npz(dst: Path, arrays: Dict[str, np.ndarray]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, dst)


def _smooth_c1_rational_cap(z: np.ndarray, c: float = 5.0, z_max: float = 8.5) -> np.ndarray:
    w = max(z_max - c, 0.5)
    az = np.abs(z)
    excess = np.maximum(az - c, 0.0)
    capped = np.where(az <= c, az, c + (w * excess) / (w + excess))
    return np.sign(z) * capped


def _safe_nanmedian_cols(X: np.ndarray) -> np.ndarray:
    """Compute column-wise nanmedian without emitting All-NaN slice warnings on masked slots."""
    out = np.full(X.shape[1], np.nan, dtype=np.float32)
    has_fin = np.any(np.isfinite(X), axis=0)
    if np.any(has_fin):
        out[has_fin] = np.nanmedian(X[:, has_fin], axis=0).astype(np.float32)
    return out


def assign_orthogonal_block(canon_col: str) -> Optional[str]:
    has_agp = bool(re.search(r"(^|_)AGP($|_)", canon_col))
    has_er = bool(re.search(r"(^|_)ER($|_)", canon_col))
    has_rna = bool(re.search(r"(^|_)RNA($|_)", canon_col))
    has_mito = bool(re.search(r"(^|_)Mito($|_)", canon_col))
    has_dna = bool(re.search(r"(^|_)DNA($|_)", canon_col))

    if has_agp:
        return "agp"
    if has_mito and not (has_er or has_rna):
        return "mito"
    if has_er and not (has_rna or has_mito):
        return "er"
    if has_rna and not (has_er or has_mito):
        return "rna"
    if canon_col.startswith("Nuclei_") and not (has_er or has_rna or has_mito):
        return "nuc"
    if (canon_col.startswith("Cells_AreaShape_") or canon_col.startswith("Cytoplasm_AreaShape_")) and not (
        has_er or has_rna or has_mito or has_dna
    ):
        return "cell_shape"
    return None


def map_rxrx3_cp_column(raw_col: str) -> Optional[str]:
    """Map RxRx3-core 6-channel CP column `<Family>_<Rest>_<cell|cytoplasm|nucleus>` -> JUMP canonical name.

    Empirically verified channel identity on RxRx3-core:
      OrigBlue=DNA(Hoechst, nuc/cyt=4.61), OrigGreen=ER(ConA), OrigRed=RNA(SYTO14, r=0.427 with JUMP RNA),
      OrigTexRed=AGP(Phalloidin/Actin, nuc/cyt=0.96), OrigFRed=Mito(MitoTracker Far-Red), Ch6=WGA(excluded from AGP collision).
    """
    comp_map = {"cell": "Cells", "cytoplasm": "Cytoplasm", "nucleus": "Nuclei"}
    chan_map = {
        "OrigBlue": "DNA",
        "OrigGreen": "ER",
        "OrigRed": "RNA",
        "OrigTexRed": "AGP",
        "OrigFRed": "Mito",
    }
    m = re.match(r"^(AreaShape|Intensity|RadialDistribution|Texture)_(.+)_(cell|cytoplasm|nucleus)$", raw_col)
    if not m:
        return None
    fam, rest, comp = m.group(1), m.group(2), comp_map[m.group(3)]
    if "Ch6" in rest:
        return None
    for k, v in chan_map.items():
        rest = rest.replace(k, v)
    # Normalize RxRx3 texture angle suffix `_3_0..3` -> `_3_00_256.._3_03_256` before angle collapsing
    rest = re.sub(r"_(\d+)_([0-3])$", lambda mm: f"_{mm.group(1)}_0{mm.group(2)}_256", rest)
    return canonicalize_cp_column(f"{comp}_{fam}_{rest}")


def build_angle_collapsed_canon_table(
    df: pd.DataFrame,
    raw_cols: Sequence[str],
    is_rxrx3: bool = False,
) -> pd.DataFrame:
    """Canonicalize raw CP columns AND collapse 4 directional Texture angles (`_00..03`) into `_mean_256`!

    Guarantees 100% feature-name parity between Tier-1 single-cell Parquets and Tier-2 well-level cohorts!
    """
    single_map: Dict[str, str] = {}
    tex_groups: Dict[str, List[str]] = {}

    for rc in raw_cols:
        if rc.startswith("Metadata_") or rc in ("well_id", "__index_level_0__"):
            continue
        c = map_rxrx3_cp_column(rc) if is_rxrx3 else canonicalize_cp_column(rc)
        if c is None:
            continue
        mt = TEXTURE_ANGLE_RE.match(c)
        if mt:
            mean_name = f"{mt.group(1)}_mean_256"
            tex_groups.setdefault(mean_name, []).append(rc)
        else:
            if c not in single_map:
                single_map[c] = rc

    out_cols: Dict[str, np.ndarray] = {}
    for cn, rc in single_map.items():
        out_cols[cn] = pd.to_numeric(df[rc], errors="coerce").to_numpy(dtype=np.float32)

    for mean_name, rcs in tex_groups.items():
        if len(rcs) == 1:
            out_cols[mean_name] = pd.to_numeric(df[rcs[0]], errors="coerce").to_numpy(dtype=np.float32)
        else:
            mat = np.column_stack([pd.to_numeric(df[r], errors="coerce").to_numpy(dtype=np.float32) for r in rcs])
            has_any = np.any(np.isfinite(mat), axis=1)
            avg = np.full(len(df), np.nan, dtype=np.float32)
            if np.any(has_any):
                avg[has_any] = np.nanmean(mat[has_any], axis=1).astype(np.float32)
            out_cols[mean_name] = avg

    return pd.DataFrame(out_cols)


def get_canonical_names_after_collapse(raw_cols: Sequence[str], is_rxrx3: bool = False) -> Set[str]:
    """Fast schema-only preview of canonical column names after angle collapsing (for column pruning before parquet read)."""
    names: Set[str] = set()
    for rc in raw_cols:
        if rc.startswith("Metadata_") or rc in ("well_id", "__index_level_0__"):
            continue
        c = map_rxrx3_cp_column(rc) if is_rxrx3 else canonicalize_cp_column(rc)
        if c is None:
            continue
        mt = TEXTURE_ANGLE_RE.match(c)
        names.add(f"{mt.group(1)}_mean_256" if mt else c)
    return names


def select_raw_cols_for_canon_set(raw_cols: Sequence[str], target_canons: Set[str], is_rxrx3: bool = False) -> List[str]:
    """Return exact raw columns needed to compute `target_canons` (including all 4 angles for `_mean_256` textures)."""
    keep: List[str] = []
    for rc in raw_cols:
        if rc.startswith("Metadata_") or rc in ("well_id", "__index_level_0__"):
            continue
        c = map_rxrx3_cp_column(rc) if is_rxrx3 else canonicalize_cp_column(rc)
        if c is None:
            continue
        mt = TEXTURE_ANGLE_RE.match(c)
        cname = f"{mt.group(1)}_mean_256" if mt else c
        if cname in target_canons:
            keep.append(rc)
    return keep


def extract_anchors_from_canon_df(canon_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Set[str]]:
    """Extract the 8 physical anchors into slots [0..2, 32..36] from an angle-collapsed canonical DataFrame."""
    n = len(canon_df)
    X128 = np.full((n, 128), np.nan, dtype=np.float32)
    M128 = np.zeros((n, 128), dtype=np.float32)
    used_canon: Set[str] = set()
    cols = sorted(canon_df.columns)

    for slot_idx, _, regex_list in ANCHOR_SPECS:
        matched: Optional[str] = None
        for pat in regex_list:
            rx = re.compile(pat)
            for cn in cols:
                if rx.match(cn):
                    matched = cn
                    break
            if matched is not None:
                break
        if matched is not None:
            vals = canon_df[matched].to_numpy(dtype=np.float64)
            fin = np.isfinite(vals)
            X128[:, slot_idx] = np.where(fin, _smooth_c1_rational_cap(vals), np.nan).astype(np.float32)
            M128[:, slot_idx] = fin.astype(np.float32)
            used_canon.add(matched)
    return X128, M128, used_canon


def fit_balanced_train_only_128d_basis(
    train_canon_df: pd.DataFrame,
    row_weights: np.ndarray,
    used_anchor_canon: Set[str],
    train_entity_hashes: Dict[str, str],
) -> Dict[str, object]:
    """Fit 6 channel-orthogonalized Gram-Schmidt + weighted PCA blocks STRICTLY on train-split rows!

    Uses modality-balanced sample weights (`1/3 CRISPR + 1/3 ORF + 1/3 Compound`, strictly `split == 'train'`)
    and persists `anc_mean` + normalized `Z_res_train` reference matrices (used ONLY for zero-leakage partial-column
    identifiability calibration on Cell Health / RxRx3!).
    """
    w = np.asarray(row_weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    sqrt_w = np.sqrt(w)

    X_anc, M_anc, _ = extract_anchors_from_canon_df(train_canon_df)

    blocks_out: Dict[str, Dict[str, object]] = {}
    for bname, (slot_s, slot_e, orth_slots) in BLOCK_SPECS.items():
        k_target = slot_e - slot_s
        b_canons = sorted(
            cn for cn in train_canon_df.columns
            if (cn not in used_anchor_canon) and (assign_orthogonal_block(cn) == bname)
        )
        # Hard anti-shortcut firewall check
        for cn in b_canons:
            for tok in FORBIDDEN_BASIS_TOKENS:
                if tok in cn:
                    raise RuntimeError(f"SHORTCUT FEATURE VIOLATION: Forbidden token '{tok}' in basis column '{cn}'!")

        X_raw = train_canon_df[b_canons].to_numpy(dtype=np.float64)
        X_raw = np.where(np.isfinite(X_raw), _smooth_c1_rational_cap(X_raw), np.nan)

        fin_frac = np.mean(np.isfinite(X_raw), axis=0)
        col_med = _safe_nanmedian_cols(X_raw).astype(np.float64)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        X_imp = np.where(np.isfinite(X_raw), X_raw, col_med[None, :])

        # Modality-balanced weighted mean & std!
        col_mean = w @ X_imp
        col_var = w @ ((X_imp - col_mean[None, :]) ** 2)
        col_std = np.sqrt(np.maximum(col_var, 0.0))
        keep = (fin_frac >= 0.80) & (col_std > 1e-4)

        b_canons = [c for c, ok in zip(b_canons, keep) if ok]
        X_imp = X_imp[:, keep]
        col_mean = col_mean[keep]
        col_std = col_std[keep]
        Z = (X_imp - col_mean[None, :]) / col_std[None, :]  # [N_train, P_b]

        # Weighted Gram-Schmidt orthogonalization against physical anchors (saving anc_mean!)
        anc_mean = np.zeros((len(orth_slots),), dtype=np.float64)
        beta_orth = np.zeros((len(orth_slots), Z.shape[1]), dtype=np.float64)
        if orth_slots and Z.shape[1] > 0:
            A_raw = X_anc[:, orth_slots].astype(np.float64)
            A_obs = M_anc[:, orth_slots] > 0.5
            for ai in range(len(orth_slots)):
                ok_a = A_obs[:, ai]
                if np.any(ok_a):
                    wa = w[ok_a]
                    anc_mean[ai] = float(np.sum(wa * A_raw[ok_a, ai]) / max(float(wa.sum()), 1e-12))
            A_c = np.where(A_obs, A_raw - anc_mean[None, :], 0.0)
            A_w = A_c * sqrt_w[:, None]
            Z_w = Z * sqrt_w[:, None]
            gram = A_w.T @ A_w + 1e-4 * np.eye(len(orth_slots))
            beta_orth = np.linalg.solve(gram, A_w.T @ Z_w)
            Z_res = Z - A_c @ beta_orth
        else:
            Z_res = Z

        k_eff = min(k_target, Z_res.shape[0] - 1, Z_res.shape[1])
        if k_eff > 0:
            # Weighted SVD on sqrt(w) * Z_res
            _, svals, vt = np.linalg.svd(Z_res * sqrt_w[:, None], full_matrices=False)
            W = vt[:k_eff].T  # [P_b, k_eff], orthonormal columns!
            max_r = np.argmax(np.abs(W), axis=0)
            signs = np.sign(W[max_r, np.arange(k_eff)])
            signs[signs == 0] = 1.0
            W = W * signs[None, :]
            proj_tr = Z_res @ W
            pc_std = np.sqrt(np.maximum(w @ (proj_tr ** 2), 1e-6))
            evr = float(np.sum(svals[:k_eff] ** 2) / max(float(np.sum(svals ** 2)), 1e-12))
        else:
            W = np.zeros((Z_res.shape[1], 0), dtype=np.float64)
            pc_std = np.zeros((0,), dtype=np.float64)
            proj_tr = np.zeros((Z_res.shape[0], 0), dtype=np.float64)
            evr = 0.0

        # Subsample up to 4,000 train rows (deterministic) purely for fast partial-column identifiability calibration!
        rng_sub = np.random.default_rng(42)
        n_cal = min(4000, len(Z_res))
        cal_idx = rng_sub.choice(len(Z_res), size=n_cal, replace=False) if len(Z_res) > n_cal else np.arange(len(Z_res))

        blocks_out[bname] = {
            "slot_start": slot_s,
            "slot_end": slot_e,
            "k_eff": int(k_eff),
            "orth_slots": list(orth_slots),
            "canon_cols": b_canons,
            "col_mean": col_mean.astype(np.float32),
            "col_std": col_std.astype(np.float32),
            "anc_mean": anc_mean.astype(np.float32),
            "beta_orth": beta_orth.astype(np.float32),
            "W": W.astype(np.float32),
            "pc_std": pc_std.astype(np.float32),
            "explained_var_ratio": evr,
            # In-memory train-only calibration references (strictly train split!)
            "_train_Z_res_cal": Z_res[cal_idx].astype(np.float32),
            "_train_proj_cal": proj_tr[cal_idx].astype(np.float32),
            "_train_w_cal": (w[cal_idx] / max(float(w[cal_idx].sum()), 1e-12)).astype(np.float64),
        }
        print(
            f"  [basis:{bname:10s}] slots [{slot_s:3d}:{slot_e:3d}] P={len(b_canons):3d} -> k={k_eff:2d} PCs "
            f"(balanced-train EVR={100.0 * evr:.1f}%)"
        )

    return {
        "train_entity_hashes": train_entity_hashes,
        "blocks": blocks_out,
    }


def project_canon_df_to_128d(
    canon_df: pd.DataFrame,
    basis: Dict[str, object],
    min_obs_cols: int = 3,
    ridge_partial: float = 0.02,
    min_subspace_energy: float = 0.45,
    min_train_corr: float = 0.70,
    mask_agp: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, int]]]:
    """Project an angle-collapsed canonical DataFrame into frozen 128D space with train-calibrated identifiability!"""
    X128, M128, _ = extract_anchors_from_canon_df(canon_df)
    avail_cols = set(canon_df.columns)
    block_cov: Dict[str, Dict[str, int]] = {}

    for bname, binfo in basis["blocks"].items():
        if mask_agp and bname == "agp":
            block_cov[bname] = {"obs_raw_cols": 0, "identifiable_pcs": 0, "total_pcs": int(binfo["k_eff"])}
            continue
        b_canons: List[str] = binfo["canon_cols"]
        k_eff: int = binfo["k_eff"]
        if k_eff == 0 or len(b_canons) == 0:
            block_cov[bname] = {"obs_raw_cols": 0, "identifiable_pcs": 0, "total_pcs": 0}
            continue

        obs_pos = [j for j, cn in enumerate(b_canons) if cn in avail_cols]
        if len(obs_pos) < min_obs_cols:
            block_cov[bname] = {"obs_raw_cols": len(obs_pos), "identifiable_pcs": 0, "total_pcs": k_eff}
            continue

        obs_names = [b_canons[j] for j in obs_pos]
        X_obs = canon_df[obs_names].to_numpy(dtype=np.float64)
        X_obs = np.where(np.isfinite(X_obs), _smooth_c1_rational_cap(X_obs), np.nan)
        row_ok = np.mean(np.isfinite(X_obs), axis=1) >= 0.80

        c_mean = binfo["col_mean"][obs_pos].astype(np.float64)
        c_std = binfo["col_std"][obs_pos].astype(np.float64)
        X_obs_imp = np.where(np.isfinite(X_obs), X_obs, c_mean[None, :])
        Z_obs = (X_obs_imp - c_mean[None, :]) / c_std[None, :]

        # Per-anchor centered Gram-Schmidt residualization (NEVER skips observed anchors when another anchor is missing!)
        orth_slots: List[int] = binfo["orth_slots"]
        if orth_slots:
            A_raw = np.nan_to_num(X128[:, orth_slots].astype(np.float64), nan=0.0)
            A_obs = M128[:, orth_slots] > 0.5
            anc_mean = binfo["anc_mean"].astype(np.float64)
            A_c = np.where(A_obs, A_raw - anc_mean[None, :], 0.0)
            beta_sub = binfo["beta_orth"][:, obs_pos].astype(np.float64)
            Z_res = Z_obs - A_c @ beta_sub
        else:
            Z_res = Z_obs

        W_obs = binfo["W"][obs_pos, :].astype(np.float64)  # [P_obs, k_eff]
        pc_std_full = binfo["pc_std"].astype(np.float64)
        s0 = int(binfo["slot_start"])

        if len(obs_pos) == len(b_canons):
            scores_norm = _smooth_c1_rational_cap((Z_res @ W_obs) / pc_std_full[None, :])
            X128[:, s0 : s0 + k_eff] = np.where(row_ok[:, None], scores_norm, np.nan).astype(np.float32)
            M128[:, s0 : s0 + k_eff] = row_ok[:, None].astype(np.float32)
            block_cov[bname] = {"obs_raw_cols": len(obs_pos), "identifiable_pcs": k_eff, "total_pcs": k_eff}
        else:
            # ZERO-LEAKAGE TRAIN-ONLY SUBSPACE IDENTIFIABILITY CALIBRATION!
            # 1) Subspace energy c_k = ||W_obs[:, k]||_2^2 in [0, 1]
            c_energy = np.sum(W_obs ** 2, axis=0)
            cand_k = np.flatnonzero(c_energy >= min_subspace_energy)
            if len(cand_k) == 0:
                block_cov[bname] = {"obs_raw_cols": len(obs_pos), "identifiable_pcs": 0, "total_pcs": k_eff}
                continue

            W_sub = W_obs[:, cand_k]  # [P_obs, k_cand]
            gram = W_sub.T @ W_sub + ridge_partial * np.eye(len(cand_k))
            P_mat = np.linalg.solve(gram, W_sub.T)  # [k_cand, P_obs]

            # 2) Verify correlation & subspace std strictly on TRAIN-ONLY reference rows!
            Z_tr_obs = binfo["_train_Z_res_cal"][:, obs_pos].astype(np.float64)
            tr_pred = Z_tr_obs @ P_mat.T  # [N_cal, k_cand]
            tr_true = binfo["_train_proj_cal"][:, cand_k].astype(np.float64)
            w_cal = binfo["_train_w_cal"]

            kept_local: List[int] = []
            kept_global: List[int] = []
            kept_stds: List[float] = []
            for li, gk in enumerate(cand_k):
                a = tr_pred[:, li]
                b = tr_true[:, li]
                sa = float(np.sqrt(max(float(w_cal @ (a ** 2)), 1e-12)))
                sb = float(np.sqrt(max(float(w_cal @ (b ** 2)), 1e-12)))
                r_val = float((w_cal @ (a * b)) / max(sa * sb, 1e-12))
                if r_val >= min_train_corr and sa > 1e-3:
                    kept_local.append(li)
                    kept_global.append(int(gk))
                    kept_stds.append(sa)

            if kept_global:
                scores_sub = Z_res @ P_mat[kept_local, :].T
                scores_norm = _smooth_c1_rational_cap(scores_sub / np.asarray(kept_stds, dtype=np.float64)[None, :])
                for li_out, gk in enumerate(kept_global):
                    X128[:, s0 + gk] = np.where(row_ok, scores_norm[:, li_out], np.nan).astype(np.float32)
                    M128[:, s0 + gk] = row_ok.astype(np.float32)

            block_cov[bname] = {
                "obs_raw_cols": len(obs_pos),
                "identifiable_pcs": len(kept_global),
                "total_pcs": k_eff,
            }

    # HARD GUARANTEE: Lyso reserved slots 124..127 are 100% NaN & mask=0 in ALL Cell Painting cohorts!
    X128[:, 124:128] = np.nan
    M128[:, 124:128] = 0.0
    return X128, M128, block_cov


def _pack_128d_table(meta_df: pd.DataFrame, X128: np.ndarray, M128: np.ndarray, verify_lyso_nan: bool = True) -> pd.DataFrame:
    if verify_lyso_nan:
        assert np.isnan(X128[:, 124:128]).all(), "LYSO FIREWALL VIOLATION: Non-NaN value found in reserved slots 124..127!"
        assert float(np.max(np.abs(M128[:, 124:128]))) == 0.0, "LYSO FIREWALL VIOLATION: Active mask found in slots 124..127!"
    x_cols = {f"x_{i:03d}": X128[:, i].astype(np.float32) for i in range(128)}
    m_cols = {f"m_{i:03d}": (M128[:, i] > 0.5).astype(np.uint8) for i in range(128)}
    return pd.concat([meta_df.reset_index(drop=True), pd.DataFrame(x_cols), pd.DataFrame(m_cols)], axis=1)


def _load_hgnc_prev_map(hgnc_path: Path, valid_symbols: Set[str]) -> Dict[str, str]:
    prev_cand: Dict[str, Set[str]] = {}
    if hgnc_path.exists():
        hgnc = pd.read_csv(hgnc_path, sep="\t", usecols=["symbol", "prev_symbol"], dtype=str, low_memory=False)
        for row in hgnc.itertuples(index=False):
            sym = str(row.symbol).strip().upper() if pd.notna(row.symbol) else ""
            if sym not in valid_symbols or pd.isna(row.prev_symbol):
                continue
            for ps in str(row.prev_symbol).split("|"):
                ps_c = ps.strip().upper()
                if ps_c and ps_c not in valid_symbols:
                    prev_cand.setdefault(ps_c, set()).add(sym)
    return {k: next(iter(v)) for k, v in prev_cand.items() if len(v) == 1}


def _resolve_gene_symbol(raw_sym: object, valid_set: Set[str], prev_map: Dict[str, str]) -> Optional[str]:
    if raw_sym is None or (isinstance(raw_sym, float) and np.isnan(raw_sym)):
        return None
    s = str(raw_sym).strip().upper()
    s = CELL_HEALTH_TYPO_MAP.get(s, s)
    if s in valid_set:
        return s
    return prev_map.get(s)


def _check_and_convert_dose_uM(doses: np.ndarray, label: str) -> Tuple[np.ndarray, float]:
    """Guard against silent 1000x mM-vs-uM unit mismatch."""
    d = np.asarray(doses, dtype=np.float64).copy()
    nz = d[np.isfinite(d) & (d > 0)]
    if len(nz) == 0:
        return d.astype(np.float32), 0.0
    med = float(np.median(nz))
    if 0.0 < med < 0.05:
        print(f"  [dose-unit-fix] {label}: median non-zero dose={med:.5f} (< 0.05) -> converting mM to uM (x1000)!")
        d = np.where(np.isfinite(d), d * 1000.0, d)
        med *= 1000.0
    assert 0.05 <= med <= 50.0, f"Unexpected median non-zero dose_uM={med:.4f} for {label}!"
    return d.astype(np.float32), med


def _control_normalize_rxrx3_matrix(
    df_feat: pd.DataFrame,
    meta_df: pd.DataFrame,
    feat_cols: Sequence[str],
    apply_cap: bool = True,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Strictly control-only hierarchical plate/experiment normalization against `Intron controls`!

    - Compound plates (~45 Intron controls/plate): plate-local median + plate-local soft-MAD.
    - CRISPR plates (3 Intron controls/plate, 27 Intron controls/experiment):
      plate-local median (removes plate offset!) + experiment-level Intron-control soft-MAD (removes batch scale without 3-well noise!).
    """
    X = df_feat[list(feat_cols)].to_numpy(dtype=np.float64, copy=True)
    exp_keys = meta_df["experiment_name"].astype(str).to_numpy()
    plate_keys = (meta_df["experiment_name"].astype(str) + "__" + meta_df["plate"].astype(str)).to_numpy()
    pert_types = meta_df["perturbation_type"].astype(str).to_numpy()
    is_ctrl = (meta_df["well_type_label"].astype(str) == "Intron controls").to_numpy()

    out = np.full_like(X, np.nan, dtype=np.float32)

    def _compute_med_scale(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        med = _safe_nanmedian_cols(C).astype(np.float64)
        mad = 1.4826 * _safe_nanmedian_cols(np.abs(C - med[None, :])).astype(np.float64)
        iqr = np.nanpercentile(C, 75, axis=0) - np.nanpercentile(C, 25, axis=0)
        scale = np.maximum.reduce([
            np.nan_to_num(mad, nan=0.0),
            0.05 * np.nan_to_num(iqr, nan=0.0),
            1e-6 * np.maximum(np.abs(np.nan_to_num(med, nan=0.0)), 1.0),
            np.full(C.shape[1], 1e-8),
        ])
        return med, scale

    # Global fallback stats strictly from Intron controls ONLY per perturbation_type
    global_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for pt in ("CRISPR", "COMPOUND"):
        mask_g = is_ctrl & (pert_types == pt)
        if int(mask_g.sum()) < 10:
            mask_g = is_ctrl
        global_stats[pt] = _compute_med_scale(X[mask_g])

    # Experiment-level Intron-control stats (15-27 controls per CRISPR experiment!)
    exp_stats: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    df_exp = pd.DataFrame({"ek": exp_keys, "pt": pert_types, "idx": np.arange(len(exp_keys))})
    for (ek, pt), grp in df_exp.groupby(["ek", "pt"], sort=False):
        c_rows = grp["idx"].to_numpy()
        c_rows = c_rows[is_ctrl[c_rows]]
        if len(c_rows) >= 5:
            exp_stats[(str(ek), str(pt))] = _compute_med_scale(X[c_rows])

    stats_cnt = {
        "crispr_plates_local_full": 0,
        "crispr_plates_local_med_exp_mad": 0,
        "crispr_plates_exp_only": 0,
        "crispr_plates_global_fallback": 0,
        "compound_plates_local_full": 0,
        "compound_plates_local_med_exp_mad": 0,
        "compound_plates_exp_only": 0,
        "compound_plates_global_fallback": 0,
    }

    df_idx = pd.DataFrame({"pk": plate_keys, "ek": exp_keys, "pt": pert_types, "idx": np.arange(len(plate_keys))})
    for (_, ek, pt), grp in df_idx.groupby(["pk", "ek", "pt"], sort=False):
        rows = grp["idx"].to_numpy()
        ctrl_rows = rows[is_ctrl[rows]]
        g_med, g_scale = global_stats.get(str(pt), global_stats["CRISPR"])
        e_stat = exp_stats.get((str(ek), str(pt)))
        key_prefix = "crispr" if str(pt) == "CRISPR" else "compound"

        if len(ctrl_rows) >= 5:
            stats_cnt[f"{key_prefix}_plates_local_full"] += 1
            med, scale = _compute_med_scale(X[ctrl_rows])
            bad = ~np.isfinite(med)
            med = np.where(bad, g_med, med)
            scale = np.where(bad, g_scale, scale)
        elif len(ctrl_rows) >= 2 and e_stat is not None:
            stats_cnt[f"{key_prefix}_plates_local_med_exp_mad"] += 1
            med = _safe_nanmedian_cols(X[ctrl_rows]).astype(np.float64)
            e_med, e_scale = e_stat
            bad = ~np.isfinite(med)
            med = np.where(bad, e_med, med)
            scale = e_scale
        elif e_stat is not None:
            stats_cnt[f"{key_prefix}_plates_exp_only"] += 1
            med, scale = e_stat
        else:
            stats_cnt[f"{key_prefix}_plates_global_fallback"] += 1
            med, scale = g_med, g_scale

        z = (X[rows] - med[None, :]) / scale[None, :]
        if apply_cap:
            z = np.where(np.isfinite(z), _smooth_c1_rational_cap(z), np.nan)
        out[rows] = z.astype(np.float32)

    return out, stats_cnt


def harmonize_all_tier2_cohorts(storage_root: Path, max_cpg_cmpd_rows: Optional[int] = None) -> Dict[str, object]:
    out_dir = storage_root / "tier2_harmonized_128d"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # Load frozen zero-leakage split manifests
    sp_genes = pd.read_parquet(storage_root / "manifests/splits/split_genes_hgnc_homol30_v2.parquet")
    sp_cmpds = pd.read_parquet(storage_root / "manifests/splits/split_compounds_scaffold_v2.parquet")
    alias_df = pd.read_parquet(storage_root / "manifests/splits/compound_alias_map_v2.parquet")

    gene_split_map = dict(zip(sp_genes["symbol"].str.upper(), zip(sp_genes["split"], sp_genes["dev_cv_fold"])))
    valid_gene_set = set(gene_split_map.keys())
    prev_gene_map = _load_hgnc_prev_map(storage_root / "manifests/entity_maps/hgnc_complete_set.txt", valid_gene_set)

    cmpd_split_map = dict(zip(sp_cmpds["inchikey_14"], zip(sp_cmpds["split"], sp_cmpds["dev_cv_fold"], sp_cmpds["is_c2_target_disjoint"])))
    broad13_to_ik14 = dict(zip(alias_df["broad_id_core13"].dropna().astype(str), alias_df["inchikey_14"].astype(str)))
    cid_to_ik14 = dict(zip(alias_df["compound_id"].dropna().astype(str), alias_df["inchikey_14"].astype(str)))

    cpg_dir = storage_root / "tier2_well_level/cpg0016_jump_assembled"
    cpg_meta_dir = cpg_dir / "metadata"
    cpg_raw_dir = cpg_dir / "raw_presphering_mad"

    # =========================================================================
    # 1. CPG0016 CRISPR + ORF + COMPOUND (U2OS) — BALANCED 3-MODALITY TRAIN-ONLY BASIS!
    # =========================================================================
    print("[1/5] Loading cpg0016 CRISPR, ORF, & train-sample COMPOUND (angle-collapsed) to fit balanced TRAIN-ONLY 128D basis ...")
    crispr_meta = pd.read_csv(cpg_meta_dir / "crispr.csv.gz")
    orf_meta = pd.read_csv(cpg_meta_dir / "orf.csv.gz")
    cmpd_meta = pd.read_csv(cpg_meta_dir / "compound.csv.gz")
    plate_meta = pd.read_csv(cpg_meta_dir / "plate.csv.gz")
    plate_type_map = dict(zip(plate_meta["Metadata_Plate"].astype(str), plate_meta["Metadata_PlateType"].astype(str)))

    jcp_to_crispr_sym = {
        str(r.Metadata_JCP2022): _resolve_gene_symbol(r.Metadata_Symbol, valid_gene_set, prev_gene_map)
        for r in crispr_meta.itertuples(index=False)
    }
    jcp_to_orf_sym = {
        str(r.Metadata_JCP2022): _resolve_gene_symbol(r.Metadata_Symbol, valid_gene_set, prev_gene_map)
        for r in orf_meta.itertuples(index=False)
    }
    # Priority: canonical desalted alias_map (Metadata_JCP2022 -> inchikey_14), fallback to Metadata_InChIKey[:14]
    jcp_to_ik14: Dict[str, str] = {}
    for r in cmpd_meta.itertuples(index=False):
        jcp = str(r.Metadata_JCP2022)
        ik = cid_to_ik14.get(jcp)
        if ik is None and pd.notna(r.Metadata_InChIKey) and len(str(r.Metadata_InChIKey)) >= 14:
            ik = str(r.Metadata_InChIKey)[:14]
        if ik is not None and ik in cmpd_split_map:
            jcp_to_ik14[jcp] = ik

    crispr_all_cols = pq.ParquetFile(cpg_raw_dir / "crispr_presphering.parquet").schema.names
    orf_all_cols = pq.ParquetFile(cpg_raw_dir / "orf_presphering.parquet").schema.names
    cmpd_all_cols = pq.ParquetFile(cpg_raw_dir / "compound_presphering.parquet").schema.names

    common_canons = (
        get_canonical_names_after_collapse(crispr_all_cols)
        & get_canonical_names_after_collapse(orf_all_cols)
        & get_canonical_names_after_collapse(cmpd_all_cols)
    )
    # Always preserve all 8 physical anchors whenever present in any individual track (e.g. Nuclei_AreaShape_Solidity in CRISPR/ORF!)
    anchor_union = {
        "Nuclei_AreaShape_Area",
        "Nuclei_AreaShape_Eccentricity",
        "Nuclei_AreaShape_Solidity",
        "Cytoplasm_Intensity_MeanIntensity_Mito",
        "Cells_Intensity_MeanIntensity_Mito",
        "Cytoplasm_Texture_Contrast_Mito_3_mean_256",
        "Cells_Texture_Contrast_Mito_3_mean_256",
        "Cytoplasm_Texture_Entropy_Mito_3_mean_256",
        "Cells_Texture_Entropy_Mito_3_mean_256",
        "Cytoplasm_RadialDistribution_MeanFrac_Mito_1of4",
        "Cytoplasm_RadialDistribution_MeanFrac_Mito_2of4",
    }
    read_canons = common_canons | anchor_union
    print(f"  Angle-collapsed shared canonical CP columns across cpg0016 (CRISPR & ORF & COMPOUND): {len(common_canons)} (+ anchor union -> {len(read_canons)})")

    # 1a. CRISPR consensus (median)
    crispr_raw_need = select_raw_cols_for_canon_set(crispr_all_cols, read_canons)
    crispr_df = pd.read_parquet(cpg_raw_dir / "crispr_presphering.parquet", columns=["Metadata_JCP2022"] + crispr_raw_need)
    crispr_df["gene_symbol"] = crispr_df["Metadata_JCP2022"].map(jcp_to_crispr_sym)
    crispr_df = crispr_df[crispr_df["gene_symbol"].notna()].reset_index(drop=True)
    crispr_canon = build_angle_collapsed_canon_table(crispr_df, crispr_raw_need)
    crispr_canon["gene_symbol"] = crispr_df["gene_symbol"].values
    crispr_nwells = crispr_df.groupby("gene_symbol").size().to_dict()
    del crispr_df
    crispr_cons = crispr_canon.groupby("gene_symbol", as_index=False).median()
    crispr_cons["split"] = crispr_cons["gene_symbol"].map(lambda s: gene_split_map[s][0])
    crispr_cons["dev_cv_fold"] = crispr_cons["gene_symbol"].map(lambda s: int(gene_split_map[s][1]))
    crispr_cons["n_wells"] = crispr_cons["gene_symbol"].map(crispr_nwells).astype(int)
    del crispr_canon

    # 1b. ORF consensus (median)
    orf_raw_need = select_raw_cols_for_canon_set(orf_all_cols, read_canons)
    orf_df = pd.read_parquet(cpg_raw_dir / "orf_presphering.parquet", columns=["Metadata_JCP2022"] + orf_raw_need)
    orf_df["gene_symbol"] = orf_df["Metadata_JCP2022"].map(jcp_to_orf_sym)
    orf_df = orf_df[orf_df["gene_symbol"].notna()].reset_index(drop=True)
    orf_canon = build_angle_collapsed_canon_table(orf_df, orf_raw_need)
    orf_canon["gene_symbol"] = orf_df["gene_symbol"].values
    orf_nwells = orf_df.groupby("gene_symbol").size().to_dict()
    del orf_df
    orf_cons = orf_canon.groupby("gene_symbol", as_index=False).median()
    orf_cons["split"] = orf_cons["gene_symbol"].map(lambda s: gene_split_map[s][0])
    orf_cons["dev_cv_fold"] = orf_cons["gene_symbol"].map(lambda s: int(gene_split_map[s][1]))
    orf_cons["n_wells"] = orf_cons["gene_symbol"].map(orf_nwells).astype(int)
    del orf_canon

    # 1c. Deterministic sample of 10,000 STRICTLY TRAIN-SPLIT cpg0016 compound wells for balanced basis fitting!
    cmpd_pf = pq.ParquetFile(cpg_raw_dir / "compound_presphering.parquet")
    cmpd_raw_need = select_raw_cols_for_canon_set(cmpd_all_cols, read_canons)
    rng_b = np.random.default_rng(42)
    train_cmpd_parts: List[pd.DataFrame] = []
    train_cmpd_iks: List[str] = []
    per_rg_cap = max(200, 10000 // max(cmpd_pf.num_row_groups, 1) + 1)
    for rg in range(cmpd_pf.num_row_groups):
        sub = cmpd_pf.read_row_group(rg, columns=["Metadata_JCP2022"] + cmpd_raw_need).to_pandas()
        sub["inchikey_14"] = sub["Metadata_JCP2022"].map(jcp_to_ik14)
        is_tr = sub["inchikey_14"].map(lambda ik: (ik in cmpd_split_map) and (cmpd_split_map[ik][0] == "train")).fillna(False)
        sub_tr = sub.loc[is_tr].reset_index(drop=True)
        if len(sub_tr) == 0:
            continue
        if len(sub_tr) > per_rg_cap:
            pick = rng_b.choice(len(sub_tr), size=per_rg_cap, replace=False)
            sub_tr = sub_tr.iloc[pick].reset_index(drop=True)
        c_tab = build_angle_collapsed_canon_table(sub_tr, cmpd_raw_need)
        train_cmpd_parts.append(c_tab)
        train_cmpd_iks.extend(sub_tr["inchikey_14"].tolist())
        if sum(len(x) for x in train_cmpd_parts) >= 10000:
            break
    train_cmpd_canon = pd.concat(train_cmpd_parts, ignore_index=True).iloc[:10000]
    train_cmpd_iks = train_cmpd_iks[: len(train_cmpd_canon)]
    del train_cmpd_parts

    # Fit 128D basis strictly on balanced (1/3 CRISPR + 1/3 ORF + 1/3 Compound) TRAIN-ONLY U2OS profiles!
    tr_cr = crispr_cons[crispr_cons["split"] == "train"].reset_index(drop=True)
    tr_or = orf_cons[orf_cons["split"] == "train"].reset_index(drop=True)
    canon_feat_cols = sorted(common_canons)

    train_basis_df = pd.concat(
        [tr_cr[canon_feat_cols], tr_or[canon_feat_cols], train_cmpd_canon[canon_feat_cols]],
        ignore_index=True,
    )
    w_cr = np.full(len(tr_cr), (1.0 / 3.0) / max(len(tr_cr), 1), dtype=np.float64)
    w_or = np.full(len(tr_or), (1.0 / 3.0) / max(len(tr_or), 1), dtype=np.float64)
    w_cm = np.full(len(train_cmpd_canon), (1.0 / 3.0) / max(len(train_cmpd_canon), 1), dtype=np.float64)
    row_weights = np.concatenate([w_cr, w_or, w_cm])

    train_hashes = {
        "crispr_train_n": int(len(tr_cr)),
        "crispr_train_sha256": hashlib.sha256("\n".join(sorted(tr_cr["gene_symbol"].tolist())).encode()).hexdigest(),
        "orf_train_n": int(len(tr_or)),
        "orf_train_sha256": hashlib.sha256("\n".join(sorted(tr_or["gene_symbol"].tolist())).encode()).hexdigest(),
        "compound_train_sample_n": int(len(train_cmpd_iks)),
        "compound_train_sha256": hashlib.sha256("\n".join(sorted(set(train_cmpd_iks))).encode()).hexdigest(),
    }
    _, _, used_anc_canon = extract_anchors_from_canon_df(train_basis_df.head(2))
    print(f"[basis] Fitting balanced 3-modality TRAIN-ONLY 128D basis ({len(tr_cr)} CRISPR + {len(tr_or)} ORF + {len(train_cmpd_canon)} Cmpd) ...")
    basis = fit_balanced_train_only_128d_basis(train_basis_df, row_weights, used_anc_canon, train_hashes)
    del train_basis_df, train_cmpd_canon

    # Persist frozen basis atomically (with anc_mean!)
    basis_meta = {"train_entity_hashes": train_hashes, "blocks": {}}
    npz_arrays: Dict[str, np.ndarray] = {}
    for bn, bi in basis["blocks"].items():
        basis_meta["blocks"][bn] = {
            "slot_start": bi["slot_start"],
            "slot_end": bi["slot_end"],
            "k_eff": bi["k_eff"],
            "orth_slots": bi["orth_slots"],
            "canon_cols": bi["canon_cols"],
            "explained_var_ratio": bi["explained_var_ratio"],
        }
        for arr_k in ("col_mean", "col_std", "anc_mean", "beta_orth", "W", "pc_std"):
            npz_arrays[f"{bn}__{arr_k}"] = bi[arr_k]
    _atomic_save_npz(out_dir / "basis_128d_train_only.npz", npz_arrays)
    _atomic_save_json(out_dir / "basis_128d_train_only.json", basis_meta)

    # Project cpg0016 CRISPR & ORF (passing ALL read_canons present in each table so Nuclei_AreaShape_Solidity is preserved!)
    cr_proj_cols = [c for c in crispr_cons.columns if c not in ("gene_symbol", "split", "dev_cv_fold", "n_wells")]
    Xc, Mc, cov_c = project_canon_df_to_128d(crispr_cons[cr_proj_cols], basis)
    crispr_meta_out = crispr_cons[["gene_symbol", "split", "dev_cv_fold", "n_wells"]].copy()
    crispr_meta_out["cell_line"] = "U2OS"
    crispr_meta_out["modality"] = "crispr_ko"
    crispr_meta_out["cohort"] = "cpg0016_crispr"
    df_cpg_crispr_out = _pack_128d_table(crispr_meta_out, Xc, Mc)
    _atomic_save_parquet(out_dir / "cpg0016_crispr_128d.parquet", df_cpg_crispr_out)

    or_proj_cols = [c for c in orf_cons.columns if c not in ("gene_symbol", "split", "dev_cv_fold", "n_wells")]
    Xo, Mo, cov_o = project_canon_df_to_128d(orf_cons[or_proj_cols], basis)
    orf_meta_out = orf_cons[["gene_symbol", "split", "dev_cv_fold", "n_wells"]].copy()
    orf_meta_out["cell_line"] = "U2OS"
    orf_meta_out["modality"] = "orf"
    orf_meta_out["cohort"] = "cpg0016_orf"
    df_cpg_orf_out = _pack_128d_table(orf_meta_out, Xo, Mo)
    _atomic_save_parquet(out_dir / "cpg0016_orf_128d.parquet", df_cpg_orf_out)
    del crispr_cons, orf_cons

    # =========================================================================
    # 2. CPG0016 COMPOUND (803k wells -> EXACT nanmedian consensus + Multi-Source Axis-4 table!)
    # =========================================================================
    print("[2/5] Projecting cpg0016 COMPOUND (803k wells -> exact nanmedian consensus + multi-source Axis-4 table) ...")
    all_cmpd_X: List[np.ndarray] = []
    all_cmpd_ik: List[np.ndarray] = []
    all_cmpd_src: List[np.ndarray] = []
    all_cmpd_dose: List[np.ndarray] = []
    rows_seen = 0

    for rg in range(cmpd_pf.num_row_groups):
        if max_cpg_cmpd_rows is not None and rows_seen >= max_cpg_cmpd_rows:
            break
        sub = cmpd_pf.read_row_group(
            rg, columns=["Metadata_Source", "Metadata_Plate", "Metadata_JCP2022"] + cmpd_raw_need
        ).to_pandas()
        if max_cpg_cmpd_rows is not None and rows_seen + len(sub) > max_cpg_cmpd_rows:
            sub = sub.iloc[: max_cpg_cmpd_rows - rows_seen].copy()
        rows_seen += len(sub)

        sub["inchikey_14"] = sub["Metadata_JCP2022"].map(jcp_to_ik14)
        sub = sub[sub["inchikey_14"].notna()].reset_index(drop=True)
        if len(sub) == 0:
            continue
        # Protocol-aware nominal dose mapping (TARGET2 = 5 uM, source_7 = 0.625 uM if low-dose, standard COMPOUND = 10 uM)
        ptypes = sub["Metadata_Plate"].astype(str).map(plate_type_map).fillna("COMPOUND")
        srcs = sub["Metadata_Source"].astype(str)
        dose_arr = np.where(ptypes.str.contains("TARGET", case=False, na=False), 5.0, 10.0)
        dose_arr = np.where((srcs == "source_7") & (~ptypes.str.contains("TARGET", case=False, na=False)), 0.625, dose_arr)

        sub_canon = build_angle_collapsed_canon_table(sub, cmpd_raw_need)
        Xp, _, _ = project_canon_df_to_128d(sub_canon, basis)
        all_cmpd_X.append(Xp.astype(np.float32))
        all_cmpd_ik.append(sub["inchikey_14"].to_numpy(dtype=object))
        all_cmpd_src.append(srcs.to_numpy(dtype=object))
        all_cmpd_dose.append(dose_arr.astype(np.float32))
        if (rg + 1) % 5 == 0 or rg == cmpd_pf.num_row_groups - 1:
            print(f"  [cpg0016_compound] projected row_group {rg + 1}/{cmpd_pf.num_row_groups} (total matched wells={sum(len(a) for a in all_cmpd_X)})")

    X_well_all = np.vstack(all_cmpd_X)
    ik_well_all = np.concatenate(all_cmpd_ik)
    src_well_all = np.concatenate(all_cmpd_src)
    dose_well_all = np.concatenate(all_cmpd_dose)
    del all_cmpd_X, all_cmpd_ik, all_cmpd_src, all_cmpd_dose

    # Fast exact nanmedian grouped by (inchikey_14, dose_uM) via integer-sorted group boundaries (~5 sec for 800k rows!)
    well_meta = pd.DataFrame(
        {"ik": ik_well_all, "dose": dose_well_all, "src": src_well_all, "row_id": np.arange(len(ik_well_all))}
    )
    well_meta = well_meta.sort_values(["ik", "dose"], kind="mergesort").reset_index(drop=True)
    # Build group slices
    ik_s = well_meta["ik"].to_numpy()
    dose_s = well_meta["dose"].to_numpy()
    src_s = well_meta["src"].to_numpy()
    rid_s = well_meta["row_id"].to_numpy()
    change = np.empty(len(well_meta), dtype=bool)
    change[0] = True
    change[1:] = (ik_s[1:] != ik_s[:-1]) | (dose_s[1:] != dose_s[:-1])
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(well_meta))

    n_grp = len(starts)
    X_cmpd_med = np.full((n_grp, 128), np.nan, dtype=np.float32)
    M_cmpd_med = np.zeros((n_grp, 128), dtype=np.float32)
    cmpd_rows = []
    valid_dims = np.arange(120)  # dims 0..119 active in cpg0016; 120..127 always NaN!

    for gi, (st, en) in enumerate(zip(starts, ends)):
        rids = rid_s[st:en]
        X_g = X_well_all[rids][:, valid_dims]
        if len(rids) == 1:
            med = X_g[0]
            wstd = 0.0
        else:
            med = _safe_nanmedian_cols(X_g)
            # Replicate dispersion diagnostic for Dual-Granularity variance calibration
            wstd = float(np.nanmean(np.nanstd(X_g, axis=0))) if np.any(np.isfinite(X_g)) else 0.0
        X_cmpd_med[gi, valid_dims] = med
        M_cmpd_med[gi, valid_dims] = np.isfinite(med).astype(np.float32)

        ik = str(ik_s[st])
        sp_lbl, cv_f, is_c2 = cmpd_split_map[ik]
        srcs_g = set(src_s[st:en].tolist())
        cmpd_rows.append(
            {
                "inchikey_14": ik,
                "dose_uM": float(dose_s[st]),
                "dose_is_nominal": True,
                "split": sp_lbl,
                "dev_cv_fold": int(cv_f),
                "is_c2_target_disjoint": bool(is_c2),
                "n_wells": int(en - st),
                "n_sources": int(len(srcs_g)),
                "primary_source": str(src_s[st]),
                "well_std_mean": wstd,
                "cell_line": "U2OS",
                "modality": "compound",
                "cohort": "cpg0016_compound",
            }
        )
    df_cpg_cmpd_out = _pack_128d_table(pd.DataFrame(cmpd_rows), X_cmpd_med, M_cmpd_med)
    _atomic_save_parquet(out_dir / "cpg0016_compound_128d.parquet", df_cpg_cmpd_out)

    # Also build compact multi-source compound table (for compounds measured at >= 2 imaging centers -> Axis-4 LOCO!)
    ms_iks = set(df_cpg_cmpd_out.loc[df_cpg_cmpd_out["n_sources"] >= 2, "inchikey_14"].tolist())
    n_ms_rows = 0
    if ms_iks:
        ms_sub = well_meta[well_meta["ik"].isin(ms_iks)].sort_values(["ik", "src", "dose"], kind="mergesort").reset_index(drop=True)
        ms_rows, ms_X, ms_M = [], [], []
        for (ik, src_v, d_v), grp in ms_sub.groupby(["ik", "src", "dose"], sort=False):
            rids = grp["row_id"].to_numpy()
            med = _safe_nanmedian_cols(X_well_all[rids][:, valid_dims])
            x128 = np.full(128, np.nan, dtype=np.float32)
            m128 = np.zeros(128, dtype=np.float32)
            x128[valid_dims] = med
            m128[valid_dims] = np.isfinite(med).astype(np.float32)
            sp_lbl, cv_f, is_c2 = cmpd_split_map[str(ik)]
            ms_X.append(x128)
            ms_M.append(m128)
            ms_rows.append(
                {
                    "inchikey_14": str(ik),
                    "source": str(src_v),
                    "dose_uM": float(d_v),
                    "split": sp_lbl,
                    "dev_cv_fold": int(cv_f),
                    "n_wells": int(len(rids)),
                }
            )
        if ms_rows:
            df_ms = _pack_128d_table(pd.DataFrame(ms_rows), np.vstack(ms_X), np.vstack(ms_M))
            _atomic_save_parquet(out_dir / "cpg0016_compound_multisource_128d.parquet", df_ms)
            n_ms_rows = len(df_ms)
    del X_well_all, well_meta

    # =========================================================================
    # 3. CELL HEALTH (A549, ES2, HCC44; 54 genes + 70 Cell Health functional endpoints!)
    # =========================================================================
    print("[3/5] Projecting Cell Health (A549/ES2/HCC44) with verified gene typo fixes & exact 4 summary slots ...")
    ch_cp = pd.read_csv(storage_root / "tier2_well_level/cell_health_well/cell_painting_modz.tsv.gz", sep="\t")
    ch_lb = pd.read_csv(storage_root / "tier2_well_level/cell_health_well/cell_health_modz.tsv.gz", sep="\t")
    ch_merged = ch_cp.merge(ch_lb, on=["Metadata_profile_id", "Metadata_pert_name", "Metadata_cell_line"], how="inner")

    # Exact sgRNA suffix stripping (`-\d+[A-Z]?$`) preserving hyphenated genes like HLA-A and handling KRAS-2A/2B!
    ch_merged["raw_gene"] = (
        ch_merged["Metadata_pert_name"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(lambda s: re.sub(r"-\d+[A-Z]?$", "", s))
    )
    ch_merged["is_control"] = ch_merged["raw_gene"].isin(CELL_HEALTH_CTRL_EXACT)
    ch_merged["gene_symbol"] = [
        None if is_c else _resolve_gene_symbol(rg, valid_gene_set, prev_gene_map)
        for rg, is_c in zip(ch_merged["raw_gene"], ch_merged["is_control"])
    ]
    unmapped_ch = sorted(ch_merged.loc[(~ch_merged["is_control"]) & (ch_merged["gene_symbol"].isna()), "Metadata_pert_name"].unique().tolist())
    if unmapped_ch:
        raise RuntimeError(f"CELL HEALTH UNMAPPED NON-CONTROL GENES: {unmapped_ch}")

    ch_merged["split"] = [
        "control" if is_c else gene_split_map[gs][0]
        for gs, is_c in zip(ch_merged["gene_symbol"], ch_merged["is_control"])
    ]
    ch_merged["dev_cv_fold"] = [
        -1 if is_c else int(gene_split_map[gs][1])
        for gs, is_c in zip(ch_merged["gene_symbol"], ch_merged["is_control"])
    ]

    ch_cp_raw_cols = [c for c in ch_cp.columns if not c.startswith("Metadata_")]
    ch_canon = build_angle_collapsed_canon_table(ch_merged, ch_cp_raw_cols)
    X_ch, M_ch, cov_ch = project_canon_df_to_128d(ch_canon, basis)

    # Verified exact 4 Cell Health summary columns (strict KeyError + >=80% finite assertion!)
    ch_summary_spec = [
        (120, ["vb_num_live_cells"]),
        (121, ["vb_percent_dead"]),
        (122, ["cc_cc_g2", "cc_g2_plus_all_m_count", "cc_g2_n_objects"]),
        (123, ["cc_all_high_h2ax"]),
    ]
    resolved_ch_slots: Dict[str, str] = {}
    for slot, cands in ch_summary_spec:
        hit = next((c for c in cands if c in ch_merged.columns), None)
        if hit is None:
            raise KeyError(f"Cell Health slot {slot} matched none of {cands}!")
        v = pd.to_numeric(ch_merged[hit], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(v)
        if float(fin.mean()) < 0.80:
            raise RuntimeError(f"Cell Health slot {slot} ({hit}) has only {100.0 * fin.mean():.1f}% finite rows!")
        X_ch[:, slot] = np.where(fin, _smooth_c1_rational_cap(v), np.nan).astype(np.float32)
        M_ch[:, slot] = fin.astype(np.float32)
        resolved_ch_slots[str(slot)] = hit

    ch_endpoint_cols = [c for c in ch_lb.columns if not c.startswith("Metadata_")]
    ch_meta_keep = ch_merged[
        ["Metadata_profile_id", "Metadata_pert_name", "Metadata_cell_line", "raw_gene", "gene_symbol", "is_control", "split", "dev_cv_fold"]
        + ch_endpoint_cols
    ].copy()
    ch_meta_keep = ch_meta_keep.rename(columns={"Metadata_cell_line": "cell_line"})
    ch_meta_keep["modality"] = "crispr_ko"
    ch_meta_keep["cohort"] = "cell_health"
    df_ch_out = _pack_128d_table(ch_meta_keep, X_ch, M_ch)
    _atomic_save_parquet(out_dir / "cell_health_128d.parquet", df_ch_out)

    # =========================================================================
    # 4. LINCS A549 48hr WELL CONSENSUS (1,571 drugs x 6 doses!)
    # =========================================================================
    print("[4/5] Projecting LINCS A549 48hr (6 doses) with dose-unit guard & match-rate audit ...")
    lc_df = pd.read_csv(storage_root / "tier2_well_level/cpg0004_lincs_well/lincs_a549_48hr_batch1_consensus_modz.csv.gz", low_memory=False)
    lincs_raw_rows = len(lc_df)
    lc_df["broad_core13"] = lc_df["Metadata_broad_sample"].astype(str).str.slice(0, 13)
    lc_df["is_control"] = lc_df["Metadata_broad_sample"].astype(str).str.upper().isin({"DMSO", "EMPTY", "NAN"})
    lc_df["inchikey_14"] = lc_df["broad_core13"].map(broad13_to_ik14)
    non_ctrl_mask = ~lc_df["is_control"]
    lincs_match_rate = float(lc_df.loc[non_ctrl_mask, "inchikey_14"].isin(cmpd_split_map).mean())
    n_lincs_uniq_tot = int(lc_df.loc[non_ctrl_mask, "Metadata_broad_sample"].nunique())
    n_lincs_uniq_hit = int(lc_df.loc[non_ctrl_mask & lc_df["inchikey_14"].isin(cmpd_split_map), "inchikey_14"].nunique())
    print(f"  [LINCS] non-control match rate: {100.0 * lincs_match_rate:.2f}% ({n_lincs_uniq_hit}/{n_lincs_uniq_tot} unique drugs, {lincs_raw_rows} raw rows)")
    assert lincs_match_rate >= 0.75, f"Unexpectedly low LINCS compound match rate: {lincs_match_rate:.4f}"

    lc_keep = lc_df["is_control"] | lc_df["inchikey_14"].isin(cmpd_split_map)
    lc_df = lc_df.loc[lc_keep].reset_index(drop=True)
    lc_df["split"] = [
        "control" if ic else cmpd_split_map[ik][0]
        for ik, ic in zip(lc_df["inchikey_14"], lc_df["is_control"])
    ]
    lc_df["dev_cv_fold"] = [
        -1 if ic else int(cmpd_split_map[ik][1])
        for ik, ic in zip(lc_df["inchikey_14"], lc_df["is_control"])
    ]
    lc_df["is_c2_target_disjoint"] = [
        False if ic else bool(cmpd_split_map[ik][2])
        for ik, ic in zip(lc_df["inchikey_14"], lc_df["is_control"])
    ]
    raw_doses = pd.to_numeric(lc_df["Metadata_mmoles_per_liter"], errors="coerce").fillna(0.0).to_numpy()
    raw_doses = np.where(lc_df["is_control"].to_numpy(), 0.0, raw_doses)
    lc_df["dose_uM"], lincs_med_dose = _check_and_convert_dose_uM(raw_doses, "LINCS_A549")

    cc_col = next((c for c in ("Nuclei_Number_Object_Number", "Cells_Number_Object_Number") if c in lc_df.columns), None)
    if cc_col is None:
        raise KeyError("LINCS consensus missing cell count column (Nuclei/Cells_Number_Object_Number)!")
    lc_df["cell_count_modz"] = pd.to_numeric(lc_df[cc_col], errors="coerce").astype(np.float32)

    lc_raw_feat_cols = [c for c in lc_df.columns if not c.startswith("Metadata_") and c not in ("broad_core13", "is_control", "inchikey_14", "split", "dev_cv_fold", "is_c2_target_disjoint", "dose_uM", "cell_count_modz")]
    lc_canon = build_angle_collapsed_canon_table(lc_df, lc_raw_feat_cols)
    X_lc, M_lc, cov_lc = project_canon_df_to_128d(lc_canon, basis)

    opt_lc_cols = [
        c for c in (
            "inchikey_14", "is_control", "Metadata_broad_sample", "Metadata_Plate_Map_Name",
            "dose_uM", "Metadata_dose_recode", "Metadata_moa", "Metadata_target",
            "cell_count_modz", "split", "dev_cv_fold", "is_c2_target_disjoint",
        )
        if c in lc_df.columns
    ]
    lc_meta = lc_df[opt_lc_cols].copy()
    lc_meta["cell_line"] = "A549"
    lc_meta["modality"] = "compound"
    lc_meta["cohort"] = "lincs_a549"
    df_lc_out = _pack_128d_table(lc_meta, X_lc, M_lc)
    _atomic_save_parquet(out_dir / "lincs_a549_128d.parquet", df_lc_out)

    # =========================================================================
    # 5. RXRX3-CORE HUVEC (PRIMARY NON-CANCER EXTERNAL LOCO — PHYSICAL 128D + OPENPHENOM 384D!)
    # =========================================================================
    print("[5/5] Normalizing & projecting RxRx3-core HUVEC (single-pass C1 cap, desalted InChIKey_14, HUVEC-unseen retained) ...")
    rx_dir = storage_root / "tier2_well_level/rxrx3_core_huvec"
    rx_meta = pd.read_csv(rx_dir / "metadata_rxrx3_core.csv", low_memory=False)
    rx_cp_pf = pq.ParquetFile(rx_dir / "CellProfiler_features_rxrx3_core.parquet")
    rx_canons_avail = get_canonical_names_after_collapse(rx_cp_pf.schema.names, is_rxrx3=True)
    rx_raw_need = select_raw_cols_for_canon_set(rx_cp_pf.schema.names, rx_canons_avail, is_rxrx3=True)
    rx_cp_df = pd.read_parquet(rx_dir / "CellProfiler_features_rxrx3_core.parquet", columns=["well_id"] + rx_raw_need)

    rx_joined = rx_meta.merge(rx_cp_df, on="well_id", how="inner")
    del rx_cp_df
    # apply_cap=False here so C1 rational cap is applied STRICTLY ONCE inside project_canon_df_to_128d!
    X_rx_norm, rx_cp_plate_stats = _control_normalize_rxrx3_matrix(rx_joined, rx_joined, rx_raw_need, apply_cap=False)
    rx_norm_df = pd.DataFrame(X_rx_norm, columns=rx_raw_need)
    rx_canon = build_angle_collapsed_canon_table(rx_norm_df, rx_raw_need, is_rxrx3=True)
    del rx_norm_df, X_rx_norm
    X_rx_128, M_rx_128, cov_rx = project_canon_df_to_128d(rx_canon, basis)
    del rx_canon
    print(f"  [RxRx3 CP plate norm stats] {rx_cp_plate_stats}")

    # OpenPhenom 384D embeddings (apply_cap=True once!)
    op_df = pd.read_parquet(rx_dir / "OpenPhenom_rxrx3_core_embeddings.parquet")
    op_cols = [c for c in op_df.columns if c.startswith("feature_")]
    assert len(op_cols) == 384, f"Expected 384 OpenPhenom features, got {len(op_cols)}"
    op_joined = rx_meta.merge(op_df, on="well_id", how="inner")
    del op_df
    X_op_norm, rx_op_plate_stats = _control_normalize_rxrx3_matrix(op_joined, op_joined, op_cols, apply_cap=True)

    # 5a. RxRx3 HUVEC CRISPR consensus
    rx_is_crispr = (rx_joined["perturbation_type"] == "CRISPR") & (rx_joined["gene"].notna())
    rx_c_meta = rx_joined.loc[rx_is_crispr, ["gene"]].copy()
    rx_c_meta["gene_symbol"] = rx_c_meta["gene"].map(lambda s: _resolve_gene_symbol(s, valid_gene_set, prev_gene_map))
    keep_c = rx_c_meta["gene_symbol"].notna().to_numpy()
    rx_c_pos = np.flatnonzero(rx_is_crispr.to_numpy())[keep_c]
    rx_c_meta = rx_c_meta.loc[keep_c].reset_index(drop=True)
    rx_c_meta["pos"] = rx_c_pos

    huvec_g_rows, huvec_g_X, huvec_g_M = [], [], []
    for gsym, grp in rx_c_meta.groupby("gene_symbol", sort=True):
        idxs = grp["pos"].to_numpy()
        med_x = _safe_nanmedian_cols(X_rx_128[idxs])
        obs_m = np.isfinite(med_x).astype(np.float32)
        huvec_g_X.append(med_x)
        huvec_g_M.append(obs_m)
        sp_lbl, cv_f = gene_split_map[gsym]
        huvec_g_rows.append(
            {
                "gene_symbol": gsym,
                "split": sp_lbl,
                "dev_cv_fold": int(cv_f),
                "n_wells": int(len(idxs)),
                "cell_line": "HUVEC",
                "modality": "crispr_ko",
                "cohort": "rxrx3_huvec_crispr",
            }
        )
    assert len(huvec_g_rows) > 500, f"Unexpectedly few RxRx3 HUVEC CRISPR genes: {len(huvec_g_rows)}"
    df_rx_crispr_128 = _pack_128d_table(pd.DataFrame(huvec_g_rows), np.vstack(huvec_g_X), np.vstack(huvec_g_M))
    _atomic_save_parquet(out_dir / "rxrx3_huvec_crispr_128d.parquet", df_rx_crispr_128)

    # Empirical cross-cohort anchor correlation check (U2OS cpg0016_crispr vs HUVEC rxrx3_huvec_crispr)
    shared_g_df = df_cpg_crispr_out[["gene_symbol", "x_000", "x_001", "x_002", "x_032"]].merge(
        df_rx_crispr_128[["gene_symbol", "x_000", "x_001", "x_002", "x_032"]],
        on="gene_symbol",
        suffixes=("_u2os", "_huvec"),
    )
    anchor_cross_r = {}
    for col_id, name in [("x_000", "NucArea"), ("x_001", "NucEcc"), ("x_002", "NucSol"), ("x_032", "PeriMito")]:
        r_val, p_val = spearmanr(shared_g_df[f"{col_id}_u2os"], shared_g_df[f"{col_id}_huvec"], nan_policy="omit")
        anchor_cross_r[name] = {"spearman_r": round(float(r_val), 4), "p": float(p_val)}
    print(f"  [U2OS <-> HUVEC empirical anchor correlation (n={len(shared_g_df)} shared CRISPR genes)] {anchor_cross_r}")

    # OpenPhenom HUVEC CRISPR consensus
    op_is_crispr = (op_joined["perturbation_type"] == "CRISPR") & (op_joined["gene"].notna())
    op_c_meta = op_joined.loc[op_is_crispr, ["gene"]].copy()
    op_c_meta["gene_symbol"] = op_c_meta["gene"].map(lambda s: _resolve_gene_symbol(s, valid_gene_set, prev_gene_map))
    op_keep = op_c_meta["gene_symbol"].notna().to_numpy()
    op_c_pos = np.flatnonzero(op_is_crispr.to_numpy())[op_keep]
    op_c_meta = op_c_meta.loc[op_keep].reset_index(drop=True)
    op_c_meta["pos"] = op_c_pos
    op_g_rows, op_g_vecs = [], []
    for gsym, grp in op_c_meta.groupby("gene_symbol", sort=True):
        idxs = grp["pos"].to_numpy()
        op_g_vecs.append(_safe_nanmedian_cols(X_op_norm[idxs]))
        sp_lbl, cv_f = gene_split_map[gsym]
        op_g_rows.append({"gene_symbol": gsym, "split": sp_lbl, "dev_cv_fold": int(cv_f), "n_wells": int(len(idxs))})
    op_g_df = pd.concat([pd.DataFrame(op_g_rows), pd.DataFrame(np.vstack(op_g_vecs), columns=op_cols)], axis=1)
    _atomic_save_parquet(out_dir / "rxrx3_huvec_crispr_openphenom.parquet", op_g_df)

    # 5b. RxRx3 HUVEC COMPOUND consensus — canonical desalted standardize_smiles_batch() + retain HUVEC-unseen!
    rx_is_cmpd = (rx_joined["perturbation_type"] == "COMPOUND") & (rx_joined["SMILES"].notna())
    uniq_smi = rx_joined.loc[rx_is_cmpd, "SMILES"].dropna().astype(str).unique().tolist()
    raw_to_clean_tok = {smi: (smi.strip().split()[0] if smi.strip() else "") for smi in uniq_smi}
    clean_toks = sorted(set(v for v in raw_to_clean_tok.values() if v))
    std_cache = standardize_smiles_batch(clean_toks)
    smi_to_info: Dict[str, Tuple[str, str]] = {}  # raw_smi -> (inchikey_14, canon_smiles)
    for smi, tok in raw_to_clean_tok.items():
        if tok in std_cache:
            canon_smi, ik14, _, _, _ = std_cache[tok]
            if canon_smi is not None and ik14 is not None:
                smi_to_info[smi] = (ik14, canon_smi)

    rx_d_meta = rx_joined.loc[rx_is_cmpd, ["SMILES", "treatment", "concentration"]].copy()
    rx_d_meta["inchikey_14"] = rx_d_meta["SMILES"].astype(str).map(lambda s: smi_to_info[s][0] if s in smi_to_info else None)
    rx_d_meta["canon_smiles"] = rx_d_meta["SMILES"].astype(str).map(lambda s: smi_to_info[s][1] if s in smi_to_info else None)
    keep_d = rx_d_meta["inchikey_14"].notna().to_numpy()
    rx_d_pos = np.flatnonzero(rx_is_cmpd.to_numpy())[keep_d]
    rx_d_meta = rx_d_meta.loc[keep_d].reset_index(drop=True)
    rx_d_meta["pos"] = rx_d_pos
    rx_raw_doses = pd.to_numeric(rx_d_meta["concentration"], errors="coerce").fillna(0.0).to_numpy()
    rx_d_meta["dose_uM"], rx_med_dose = _check_and_convert_dose_uM(rx_raw_doses, "RxRx3_HUVEC")
    rx_d_meta["dose_uM"] = rx_d_meta["dose_uM"].round(4)

    huvec_d_rows, huvec_d_X, huvec_d_M = [], [], []
    n_in_split, n_huvec_unseen = 0, 0
    for (ik, dose_v), grp in rx_d_meta.groupby(["inchikey_14", "dose_uM"], sort=True):
        idxs = grp["pos"].to_numpy()
        med_x = _safe_nanmedian_cols(X_rx_128[idxs])
        obs_m = np.isfinite(med_x).astype(np.float32)
        huvec_d_X.append(med_x)
        huvec_d_M.append(obs_m)
        if ik in cmpd_split_map:
            sp_lbl, cv_f, is_c2 = cmpd_split_map[ik]
            n_in_split += 1
        else:
            sp_lbl, cv_f, is_c2 = "external_huvec_unseen", -1, True
            n_huvec_unseen += 1
        huvec_d_rows.append(
            {
                "inchikey_14": ik,
                "canon_smiles": str(grp["canon_smiles"].iloc[0]),
                "treatment": str(grp["treatment"].iloc[0]),
                "dose_uM": float(dose_v),
                "split": sp_lbl,
                "dev_cv_fold": int(cv_f),
                "is_c2_target_disjoint": bool(is_c2),
                "n_wells": int(len(idxs)),
                "cell_line": "HUVEC",
                "modality": "compound",
                "cohort": "rxrx3_huvec_compound",
            }
        )
    assert len(huvec_d_rows) > 500, f"Unexpectedly few RxRx3 HUVEC compound-dose profiles: {len(huvec_d_rows)}"
    df_rx_cmpd_128 = _pack_128d_table(pd.DataFrame(huvec_d_rows), np.vstack(huvec_d_X), np.vstack(huvec_d_M))
    _atomic_save_parquet(out_dir / "rxrx3_huvec_compound_128d.parquet", df_rx_cmpd_128)

    # OpenPhenom HUVEC COMPOUND consensus
    op_is_cmpd = (op_joined["perturbation_type"] == "COMPOUND") & (op_joined["SMILES"].notna())
    op_d_meta = op_joined.loc[op_is_cmpd, ["SMILES", "treatment", "concentration"]].copy()
    op_d_meta["inchikey_14"] = op_d_meta["SMILES"].astype(str).map(lambda s: smi_to_info[s][0] if s in smi_to_info else None)
    op_keep_d = op_d_meta["inchikey_14"].notna().to_numpy()
    op_d_pos = np.flatnonzero(op_is_cmpd.to_numpy())[op_keep_d]
    op_d_meta = op_d_meta.loc[op_keep_d].reset_index(drop=True)
    op_d_meta["pos"] = op_d_pos
    op_raw_doses = pd.to_numeric(op_d_meta["concentration"], errors="coerce").fillna(0.0).to_numpy()
    op_d_meta["dose_uM"], _ = _check_and_convert_dose_uM(op_raw_doses, "RxRx3_HUVEC_OpenPhenom")
    op_d_meta["dose_uM"] = op_d_meta["dose_uM"].round(4)
    op_d_rows, op_d_vecs = [], []
    for (ik, dose_v), grp in op_d_meta.groupby(["inchikey_14", "dose_uM"], sort=True):
        idxs = grp["pos"].to_numpy()
        op_d_vecs.append(_safe_nanmedian_cols(X_op_norm[idxs]))
        sp_lbl, cv_f, _ = cmpd_split_map[ik] if ik in cmpd_split_map else ("external_huvec_unseen", -1, True)
        op_d_rows.append({"inchikey_14": ik, "treatment": str(grp["treatment"].iloc[0]), "dose_uM": float(dose_v), "split": sp_lbl, "dev_cv_fold": int(cv_f), "n_wells": int(len(idxs))})
    op_d_df = pd.concat([pd.DataFrame(op_d_rows), pd.DataFrame(np.vstack(op_d_vecs), columns=op_cols)], axis=1)
    _atomic_save_parquet(out_dir / "rxrx3_huvec_compound_openphenom.parquet", op_d_df)

    # Runtime Lyso=NaN verification across ALL 6 saved 128D parquet tables
    lyso_verified_tables = {}
    for tname, tdf in [
        ("cpg0016_crispr", df_cpg_crispr_out),
        ("cpg0016_orf", df_cpg_orf_out),
        ("cpg0016_compound", df_cpg_cmpd_out),
        ("cell_health", df_ch_out),
        ("lincs_a549", df_lc_out),
        ("rxrx3_huvec_crispr", df_rx_crispr_128),
        ("rxrx3_huvec_compound", df_rx_cmpd_128),
    ]:
        ok_nan = all(bool(tdf[f"x_{i:03d}"].isna().all()) and int(tdf[f"m_{i:03d}"].sum()) == 0 for i in range(124, 128))
        assert ok_nan, f"Runtime Lyso=NaN check failed on {tname}!"
        lyso_verified_tables[tname] = ok_nan

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(time.time() - t_start, 2),
        "basis_train_only": {
            "source": "cpg0016_U2OS_balanced_3modality_split_train_ONLY",
            "weights": "1/3 CRISPR + 1/3 ORF + 1/3 Compound",
            "texture_angle_collapsed": True,
            "tier1_vs_tier2_transform_note": "Tier-2 broad/JUMP/RxRx3 tables are linear plate-MAD z-scores; Tier-1 single-cell applies log1p/log_ctrl prior to Soft-MAD.",
            **train_hashes,
        },
        "cohorts": {
            "cpg0016_crispr": {"n_rows": int(len(df_cpg_crispr_out)), "block_cov": cov_c},
            "cpg0016_orf": {"n_rows": int(len(df_cpg_orf_out)), "block_cov": cov_o},
            "cpg0016_compound": {"n_rows": int(len(df_cpg_cmpd_out)), "multisource_rows": int(n_ms_rows)},
            "cell_health": {"n_rows": int(len(df_ch_out)), "resolved_summary_slots": resolved_ch_slots, "block_cov": cov_ch},
            "lincs_a549": {
                "n_rows": int(len(df_lc_out)),
                "raw_rows": int(lincs_raw_rows),
                "non_ctrl_match_rate": round(lincs_match_rate, 4),
                "median_nz_dose_uM": round(lincs_med_dose, 4),
                "block_cov": cov_lc,
            },
            "rxrx3_huvec_crispr": {
                "n_rows": int(len(df_rx_crispr_128)),
                "openphenom_rows": int(len(op_g_df)),
                "block_cov": cov_rx,
                "u2os_vs_huvec_anchor_spearman": anchor_cross_r,
            },
            "rxrx3_huvec_compound": {
                "n_rows": int(len(df_rx_cmpd_128)),
                "openphenom_rows": int(len(op_d_df)),
                "total_unique_smiles": int(len(uniq_smi)),
                "standardized_smiles": int(len(smi_to_info)),
                "in_split_rows": int(n_in_split),
                "external_huvec_unseen_rows": int(n_huvec_unseen),
                "median_nz_dose_uM": round(rx_med_dose, 4),
            },
            "rxrx3_plate_norm_stats": {"cp": rx_cp_plate_stats, "openphenom": rx_op_plate_stats},
        },
        "lyso_slot_124_127_verified_runtime": lyso_verified_tables,
    }
    _atomic_save_json(out_dir / "harmonize_128d_manifest.json", manifest)
    print(f"[DONE] Tier-2 128D Harmonization complete in {manifest['elapsed_sec']}s!")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Zero-Leakage 128D Channel-Orthogonalized Tier-2 Harmonized Space")
    ap.add_argument("--storage-root", type=Path, default=Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data")))
    ap.add_argument("--max-cpg-cmpd-rows", type=int, default=None, help="Optional cap for smoke testing")
    args = ap.parse_args()
    harmonize_all_tier2_cohorts(args.storage_root, max_cpg_cmpd_rows=args.max_cpg_cmpd_rows)


if __name__ == "__main__":
    main()
