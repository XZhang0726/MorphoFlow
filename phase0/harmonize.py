"""Core feature harmonization, 10D pure-geometric c_env, and control-only C1 Soft-MAD normalization.

Key methodological safeguards:
- Strict shortcut firewall blocking BoundingBoxMinimum/Maximum_X/Y, AreaShape_Orientation,
  CenterMassIntensity, non-anchored Parent_/Children_/Metadata_/Image_, and non-canonical Correlation pairs.
- Compact ~180-260D cp_core whitelist selector (prevents 2,500-column Zernike RAM/disk bloat).
- CP2 single-digit (_3_0..3) & CP4 two-digit (_3_00..03_256) angle-averaged texture collapsing preserving bit-depth.
- extract_physical_anchors returns (anchor_df, anchor_src_map) so physical anchors NEVER duplicate into cp_core.
- Control-only pre_linearize_column (log_ctrl & asinh_ctrl fit strictly on ctrl_mask with ctrl_weights -> zero leakage!).
- Relative variance floor safe for [0,1]-scaled CellProfiler intensities (no 1e-3 Mito signal crush!).
- Globally bounded C1 rational tail f(z) = c + w*(|z|-c)/(w+|z|-c) with c=5.0, w=3.5 (|f(z)| < 8.5, zero hard-clip kink!).
- 10D pure-geometric physical c_env (+r150, +colony_edge_anisotropy, +knn_dist_cv; camera border moved to qc_border_dist_um),
  with NaN centroid masking & deterministic Voronoi duplicate-centroid jitter.
- Legacy clamp_mode="n_raw" default in apply_wrin_transform for exact WT W1 parity.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree
from scipy.stats import norm

FORBIDDEN_SHORTCUT_RE = re.compile(
    r"(Brightfield|HighZBF|LowZBF|Phase|DPC|Overlay|Illum|"
    r"Location_|AreaShape_Center_|BoundingBox(?:Minimum|Maximum)_[XYZ]|"
    r"AreaShape_Orientation|CenterMassIntensity_|MaxIntensity_[XYZ]|"
    r"Number_Object_Number|ObjectNumber|ExecutionTime|"
    r"(?:^|_)(?:Parent|Children|Metadata|Image)_)",
    re.IGNORECASE,
)

ALLOWED_COMPARTMENTS = ("Nuclei", "Cells", "Cytoplasm")
ALLOWED_FAMILIES = (
    "AreaShape",
    "Intensity",
    "RadialDistribution",
    "Granularity",
    "Texture",
    "Correlation",
)
ALLOWED_CHANNELS = ("DNA", "ER", "RNA", "AGP", "Mito")
ALLOWED_CHANNELS_SET = set(ALLOWED_CHANNELS)

# Compact cp_core family allowlists (cuts ~2,500 raw CP columns down to ~220 high-signal orthogonal features)
AREASHAPE_ALLOW = {
    "Area", "Perimeter", "Eccentricity", "Solidity", "Extent",
    "FormFactor", "Compactness", "MajorAxisLength", "MinorAxisLength",
    "MaxFeretDiameter", "MinFeretDiameter", "MeanRadius", "MedianRadius", "MaximumRadius",
}
INTENSITY_ALLOW = {
    "MeanIntensity", "MedianIntensity", "StdIntensity",
    "UpperQuartileIntensity", "LowerQuartileIntensity", "IntegratedIntensity", "MeanIntensityEdge",
}
RADIAL_ALLOW = {"MeanFrac", "FracAtD", "RadialCV"}
TEXTURE_ALLOW = {"Contrast", "Entropy", "Correlation", "AngularSecondMoment", "InverseDifferenceMoment"}
CORR_ALLOW = {"Correlation", "Manders", "Overlap"}

ORIG_CHANNEL_RE = re.compile(r"(?<=_)Orig(DNA|ER|RNA|AGP|Mito)(?=_|$)")
# Supports CP2 (_3_0..3) and CP4 (_3_00..03 or _3_00_256), preserving gray-level quantization suffix!
TEXTURE_ANGLE_RE = re.compile(r"^(.*_Texture_[^_]+_[^_]+_\d+)_(?:0?[0-3])(_\d+)?$")

ENV_COLUMNS_10D = (
    "env_fov_density_mm2_log",
    "env_knn_dist_1_um_log",
    "env_knn_dist_5_um_log",
    "env_knn_dist_10_um_log",
    "env_local_density_r50_log",
    "env_local_density_r150_log",
    "env_voronoi_area_um2_log",
    "env_nuclear_packing_frac",
    "env_colony_edge_anisotropy",
    "env_knn_dist_cv",
)

RAW_GEOM_COLUMNS_4D = (
    "raw_geom_eccentricity",
    "raw_geom_solidity",
    "raw_geom_log_voronoi_over_nuc",
    "raw_geom_nuc_area_um2_log",
)


def is_forbidden_feature(col: str) -> bool:
    """Return True if column is a coordinate, brightfield, ID, parent/child, or metadata shortcut."""
    return bool(FORBIDDEN_SHORTCUT_RE.search(col))


def canonicalize_cp_column(col: str, compact_core: bool = True) -> Optional[str]:
    """Map raw CellProfiler column to canonical feature name, or None if excluded."""
    if is_forbidden_feature(col):
        return None
    parts = col.split("_")
    if len(parts) < 3:
        return None
    comp, family, metric = parts[0], parts[1], parts[2]
    if comp not in ALLOWED_COMPARTMENTS or family not in ALLOWED_FAMILIES:
        return None

    norm_col = ORIG_CHANNEL_RE.sub(r"\1", col)
    norm_parts = norm_col.split("_")

    if family == "AreaShape":
        if compact_core and metric not in AREASHAPE_ALLOW:
            return None
        return norm_col

    if family == "Intensity":
        if len(norm_parts) != 4 or norm_parts[3] not in ALLOWED_CHANNELS_SET:
            return None
        if compact_core and metric not in INTENSITY_ALLOW:
            return None
        return norm_col

    if family == "RadialDistribution":
        # e.g. Cytoplasm_RadialDistribution_MeanFrac_Mito_1of4
        if len(norm_parts) < 5 or norm_parts[3] not in ALLOWED_CHANNELS_SET:
            return None
        if compact_core and metric not in RADIAL_ALLOW:
            return None
        return norm_col

    if family == "Granularity":
        # e.g. Cells_Granularity_1_Mito
        if len(norm_parts) != 4 or norm_parts[3] not in ALLOWED_CHANNELS_SET:
            return None
        if compact_core:
            try:
                scale = int(norm_parts[2])
                if scale < 1 or scale > 8:
                    return None
            except ValueError:
                return None
        return norm_col

    if family == "Texture":
        # e.g. Cytoplasm_Texture_Contrast_Mito_3_00(_256) or _3_mean(_256)
        if len(norm_parts) < 5 or norm_parts[3] not in ALLOWED_CHANNELS_SET:
            return None
        if compact_core:
            if metric not in TEXTURE_ALLOW:
                return None
            if norm_parts[4] != "3":
                return None
            # Keep standard 256 gray levels (or unsuffixed CP2) to avoid mixing bit-depths
            if len(norm_parts) >= 7 and norm_parts[6] != "256":
                return None
        return norm_col

    if family == "Correlation":
        # Must pair TWO canonical allowed channels (blocks DNA_Phase / DNA_Overlay hybrids!)
        if len(norm_parts) < 5:
            return None
        ch1, ch2 = norm_parts[3], norm_parts[4]
        if (ch1 not in ALLOWED_CHANNELS_SET) or (ch2 not in ALLOWED_CHANNELS_SET) or (ch1 == ch2):
            return None
        if compact_core and metric not in CORR_ALLOW:
            return None
        return norm_col

    return None


def infer_cp_pre_transform(col: str) -> str:
    """Assign family-consistent control-only pre-transform for any harmonized CP/anchor column."""
    if col in ("anchor_nuclei_area",) or col.endswith(("_AreaShape_Area", "_AreaShape_Perimeter")):
        return "log1p"
    if col in ("anchor_nuclei_eccentricity", "anchor_nuclei_solidity") or any(
        col.endswith(s) for s in ("_Eccentricity", "_Solidity", "_Extent", "_FormFactor")
    ):
        return "clip_unit"
    if col == "anchor_mito_perinuclear" or "_Intensity_" in col:
        return "log_ctrl"
    if col in ("anchor_mito_texture_contrast", "anchor_mito_texture_entropy") or "_Texture_" in col:
        return "asinh_ctrl"
    return "identity"


def collapse_angle_averaged_textures(df: pd.DataFrame) -> pd.DataFrame:
    """Average multi-angle Texture_*_3_0..3 / _00..03 columns while preserving quantization suffix."""
    angle_groups: Dict[str, List[str]] = {}
    keep_cols: List[str] = []
    for col in df.columns:
        m = TEXTURE_ANGLE_RE.match(col)
        if m:
            suffix = m.group(2) or ""
            base = f"{m.group(1)}_mean{suffix}"
            angle_groups.setdefault(base, []).append(col)
        else:
            keep_cols.append(col)
    if not angle_groups:
        return df
    out = df[keep_cols].copy()
    new_cols = {
        base: df[cols].mean(axis=1, skipna=True).astype(np.float32)
        for base, cols in angle_groups.items()
    }
    return pd.concat([out, pd.DataFrame(new_cols, index=df.index)], axis=1)


def extract_physical_anchors(
    df: pd.DataFrame,
    schema_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Extract physical anchors + sensitivity Mito radial cols, returning (anchor_df, matched_source_cols).

    Callers MUST exclude set(matched_source_cols.values()) from cp_core to prevent double-counting.
    """
    if schema_path is None:
        schema_path = Path(__file__).resolve().parents[1] / "configs" / "feature_schema_v2.json"
    schema = json.loads(Path(schema_path).read_text())
    anchors_cfg = schema["physical_anchors"]

    result: Dict[str, np.ndarray] = {}
    matched_source_cols: Dict[str, str] = {}
    n = len(df)
    cols = list(df.columns)

    for anchor_name, spec in anchors_cfg.items():
        if not spec.get("observed_in_cp", False):
            # STRICT POLICY: Perinuclear Lyso is 100% NaN in all non-Lyso cohorts
            result[anchor_name] = np.full(n, np.nan, dtype=np.float32)
            continue

        matched_col = None
        for pattern in spec.get("cp_regex_priority", []):
            rx = re.compile(pattern)
            hits = [c for c in cols if rx.match(c)]
            if hits:
                matched_col = hits[0]
                break

        if matched_col is None:
            result[anchor_name] = np.full(n, np.nan, dtype=np.float32)
        else:
            matched_source_cols[anchor_name] = matched_col
            result[anchor_name] = pd.to_numeric(df[matched_col], errors="coerce").to_numpy(dtype=np.float32)

    # Perinuclear radial sensitivity slots (excluded from cp_core residual PCA)
    mito_spec = anchors_cfg["anchor_mito_perinuclear"]
    for idx, pattern in enumerate(mito_spec.get("perinuclear_radial_sensitivity", []), start=1):
        rx = re.compile(pattern)
        hits = [c for c in cols if rx.match(c)]
        if hits:
            sname = f"sens_mito_radial_{idx}of4"
            matched_source_cols[sname] = hits[0]
            result[sname] = pd.to_numeric(df[hits[0]], errors="coerce").to_numpy(dtype=np.float32)

    return pd.DataFrame(result, index=df.index), matched_source_cols


def _clipped_voronoi_areas_um2(
    coords_um: np.ndarray,
    fov_w_um: float,
    fov_h_um: float,
    max_area_um2: float = float(np.pi * 50.0**2),
) -> np.ndarray:
    """Compute bounded Voronoi territory area per cell using mirrored boundary ghosts."""
    n = len(coords_um)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n < 4:
        return np.full(n, max_area_um2, dtype=np.float32)

    pts = coords_um.astype(np.float64).copy()
    # Deterministic sub-nanometer jitter if exact duplicate centroids exist (prevents QhullError whole-FOV collapse)
    if len(np.unique(pts, axis=0)) < n:
        rng = np.random.default_rng(17)
        pts += rng.uniform(-1e-3, 1e-3, size=pts.shape)

    left = np.column_stack([-pts[:, 0], pts[:, 1]])
    right = np.column_stack([2.0 * fov_w_um - pts[:, 0], pts[:, 1]])
    bottom = np.column_stack([pts[:, 0], -pts[:, 1]])
    top = np.column_stack([pts[:, 0], 2.0 * fov_h_um - pts[:, 1]])
    all_pts = np.vstack([pts, left, right, bottom, top])

    try:
        vor = Voronoi(all_pts)
    except Exception:
        return np.full(n, max_area_um2, dtype=np.float32)

    areas = np.full(n, max_area_um2, dtype=np.float64)
    for i in range(n):
        reg_idx = vor.point_region[i]
        region = vor.regions[reg_idx]
        if not region or -1 in region:
            continue
        verts = vor.vertices[region]
        x = verts[:, 0]
        y = verts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if np.isfinite(area):
            areas[i] = min(max(area, 1.0), max_area_um2)
    return areas.astype(np.float32)


def compute_physical_c_env_fov(
    x_px: np.ndarray,
    y_px: np.ndarray,
    nuc_area_px: np.ndarray,
    fov_w_px: float,
    fov_h_px: float,
    um_per_px: float,
) -> Dict[str, np.ndarray]:
    """Compute 10D pure-geometric physical c_env + separate qc_border_dist_um for one FOV.

    Safely handles NaN/Inf centroids without crashing cKDTree.
    """
    n = len(x_px)
    out_keys = (*ENV_COLUMNS_10D, "qc_border_dist_um")
    if n == 0:
        return {k: np.empty(0, dtype=np.float32) for k in out_keys}

    x_arr = np.asarray(x_px, dtype=np.float64)
    y_arr = np.asarray(y_px, dtype=np.float64)
    area_arr = np.asarray(nuc_area_px, dtype=np.float64)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(area_arr) & (area_arr > 0)

    out = {k: np.full(n, np.nan, dtype=np.float32) for k in out_keys}
    n_valid = int(valid.sum())
    if n_valid == 0:
        return out

    x_um = x_arr[valid] * um_per_px
    y_um = y_arr[valid] * um_per_px
    fov_w_um = max(float(fov_w_px) * um_per_px, float(np.max(x_um) + 1.0))
    fov_h_um = max(float(fov_h_px) * um_per_px, float(np.max(y_um) + 1.0))
    fov_area_mm2 = max((fov_w_um * fov_h_um) / 1e6, 1e-6)

    coords = np.column_stack([x_um, y_um])
    tree = cKDTree(coords)
    k_max = min(11, n_valid)
    dists, idxs = tree.query(coords, k=k_max)
    if k_max == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    fallback_d = np.sqrt(fov_w_um * fov_h_um)

    def _kth_dist(k: int) -> np.ndarray:
        d = dists[:, k] if k < k_max else np.full(n_valid, fallback_d, dtype=np.float64)
        return np.clip(d, 1e-3, None)

    d1 = _kth_dist(1)
    d5 = _kth_dist(5)
    d10 = _kth_dist(10)

    # Local neighbor counts within 50 um & 150 um radii (excluding self)
    counts_r50 = np.array([max(len(nbrs) - 1, 0) for nbrs in tree.query_ball_point(coords, r=50.0)], dtype=np.float64)
    counts_r150 = np.array([max(len(nbrs) - 1, 0) for nbrs in tree.query_ball_point(coords, r=150.0)], dtype=np.float64)

    # Biological colony-edge anisotropy & neighbor spacing CV using k=1..min(10, n_valid-1)
    if k_max >= 2:
        nn_coords = coords[idxs[:, 1:]]  # [n_valid, k_nbr, 2]
        nn_dists = dists[:, 1:]          # [n_valid, k_nbr]
        mean_disp = np.mean(nn_coords - coords[:, None, :], axis=1)
        mean_d = np.mean(nn_dists, axis=1)
        anisotropy = np.clip(np.linalg.norm(mean_disp, axis=1) / (mean_d + 1e-3), 0.0, 1.0)
        knn_cv = np.clip(np.std(nn_dists, axis=1) / (mean_d + 1e-3), 0.0, 5.0)
    else:
        anisotropy = np.zeros(n_valid, dtype=np.float64)
        knn_cv = np.zeros(n_valid, dtype=np.float64)

    # Clipped Voronoi area & dimensionless nuclear packing fraction
    vor_area_um2 = _clipped_voronoi_areas_um2(coords, fov_w_um, fov_h_um)
    nuc_area_um2 = np.clip(area_arr[valid] * (um_per_px**2), 1.0, None)
    packing = np.clip(nuc_area_um2 / np.maximum(vor_area_um2, nuc_area_um2), 1e-4, 1.0)

    # Camera border distance stored strictly in QC column (never in Sinkhorn c_env!)
    border_um = np.minimum.reduce(
        [
            np.clip(x_um, 0.0, None),
            np.clip(fov_w_um - x_um, 0.0, None),
            np.clip(y_um, 0.0, None),
            np.clip(fov_h_um - y_um, 0.0, None),
        ]
    )

    out["env_fov_density_mm2_log"][valid] = np.float32(np.log1p(n_valid / fov_area_mm2))
    out["env_knn_dist_1_um_log"][valid] = np.log1p(d1).astype(np.float32)
    out["env_knn_dist_5_um_log"][valid] = np.log1p(d5).astype(np.float32)
    out["env_knn_dist_10_um_log"][valid] = np.log1p(d10).astype(np.float32)
    out["env_local_density_r50_log"][valid] = np.log1p(counts_r50).astype(np.float32)
    out["env_local_density_r150_log"][valid] = np.log1p(counts_r150).astype(np.float32)
    out["env_voronoi_area_um2_log"][valid] = np.log1p(vor_area_um2).astype(np.float32)
    out["env_nuclear_packing_frac"][valid] = packing.astype(np.float32)
    out["env_colony_edge_anisotropy"][valid] = anisotropy.astype(np.float32)
    out["env_knn_dist_cv"][valid] = knn_cv.astype(np.float32)
    out["qc_border_dist_um"][valid] = border_um.astype(np.float32)
    return out


def _weighted_quantile(values: np.ndarray, quantiles: Sequence[float], weights: Optional[np.ndarray]) -> np.ndarray:
    mask = np.isfinite(values)
    v = values[mask]
    if len(v) == 0:
        return np.full(len(quantiles), np.nan, dtype=np.float64)
    if weights is None:
        return np.quantile(v, quantiles)
    w = weights[mask]
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        return np.quantile(v, quantiles)
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    return np.interp(quantiles, cdf, v_s)


def fit_pre_linearize_param(
    ctrl_values: np.ndarray,
    mode: str,
    ctrl_weights: Optional[np.ndarray] = None,
) -> float:
    """Fit any scale/offset parameter for pre-linearization STRICTLY on negative controls."""
    arr = np.asarray(ctrl_values, dtype=np.float64)
    if mode == "log_ctrl":
        pos = arr[np.isfinite(arr) & (arr > 0)]
        if len(pos) == 0:
            return 1e-4
        w_pos = None if ctrl_weights is None else np.asarray(ctrl_weights, dtype=np.float64)[np.isfinite(arr) & (arr > 0)]
        med_pos = float(_weighted_quantile(pos, [0.50], w_pos)[0])
        return float(max(0.05 * med_pos, 1e-6))
    if mode == "asinh_ctrl":
        med_abs = float(_weighted_quantile(np.abs(arr), [0.50], ctrl_weights)[0])
        if not np.isfinite(med_abs) or med_abs <= 1e-8:
            return 1e-3
        return float(med_abs)
    return 1.0


def apply_pre_linearize(values: np.ndarray, mode: str, param: float = 1.0) -> np.ndarray:
    """Apply monotone pre-linearization using pre-fit control-only parameter."""
    arr = np.asarray(values, dtype=np.float64)
    if mode == "log1p":
        return np.log1p(np.maximum(arr, 0.0))
    if mode == "log_ctrl":
        return np.log(np.maximum(arr, 0.0) + max(param, 1e-8))
    if mode == "clip_unit":
        return np.clip(arr, 1e-4, 1.0 - 1e-4)
    if mode == "asinh_ctrl":
        return np.arcsinh(arr / max(param, 1e-8))
    return arr


def fit_softmad_control_stats(
    ctrl_df: pd.DataFrame,
    feature_cols: Sequence[str],
    pre_transforms: Optional[Dict[str, str]] = None,
    ctrl_weights: Optional[np.ndarray] = None,
    cohort_iqr_ref: Optional[Dict[str, float]] = None,
    iqr_floor_frac: float = 0.05,
    rel_med_floor: float = 1e-6,
    abs_floor: float = 1e-8,
) -> Dict[str, Dict[str, float]]:
    """Fit intra-plate Soft-MAD control statistics strictly on negative-control rows."""
    if len(ctrl_df) < 5:
        raise ValueError(f"Insufficient negative-control rows for plate normalization: {len(ctrl_df)}")
    pre_transforms = pre_transforms or {}
    cohort_iqr_ref = cohort_iqr_ref or {}
    w_ctrl = None if ctrl_weights is None else np.asarray(ctrl_weights, dtype=np.float64)

    stats: Dict[str, Dict[str, float]] = {}
    for col in feature_cols:
        raw_ctrl = pd.to_numeric(ctrl_df[col], errors="coerce").to_numpy(dtype=np.float64)
        mode = pre_transforms.get(col, infer_cp_pre_transform(col))
        param = fit_pre_linearize_param(raw_ctrl, mode, w_ctrl)
        x_ctrl = apply_pre_linearize(raw_ctrl, mode, param)

        if not np.isfinite(x_ctrl).any():
            stats[col] = {
                "mode": mode,
                "pre_param": float(param),
                "median": float("nan"),
                "mad_sigma": float("nan"),
                "scale_used": float("nan"),
                "n_ctrl": 0,
            }
            continue

        q25, med, q75 = _weighted_quantile(x_ctrl, [0.25, 0.50, 0.75], w_ctrl)
        mad = float(_weighted_quantile(np.abs(x_ctrl - med), [0.50], w_ctrl)[0])
        sigma_mad = 1.4826 * mad
        iqr_ctrl = max(float(q75 - q25), 0.0)
        iqr_ref = cohort_iqr_ref.get(col, iqr_ctrl)
        scale = max(sigma_mad, iqr_floor_frac * iqr_ref, rel_med_floor * max(abs(float(med)), 1.0), abs_floor)
        stats[col] = {
            "mode": mode,
            "pre_param": float(param),
            "median": float(med),
            "mad_sigma": float(sigma_mad),
            "scale_used": float(scale),
            "n_ctrl": int(np.isfinite(x_ctrl).sum()),
        }
    return stats


def transform_with_softmad_stats(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    stats: Dict[str, Dict[str, float]],
    c_cutoff: float = 5.0,
    max_abs_z: float = 8.5,
) -> pd.DataFrame:
    """Apply pre-fit control Soft-MAD stats with globally bounded C1 rational tail (zero hard-clip kink)."""
    w_tail = max(float(max_abs_z - c_cutoff), 0.5)
    out_cols: Dict[str, np.ndarray] = {}
    for col in feature_cols:
        st = stats[col]
        if st["n_ctrl"] == 0 or not np.isfinite(st["scale_used"]):
            out_cols[col] = np.full(len(df), np.nan, dtype=np.float32)
            continue
        raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        x = apply_pre_linearize(raw, str(st["mode"]), float(st["pre_param"]))
        z_raw = (x - float(st["median"])) / float(st["scale_used"])
        abs_z = np.abs(z_raw)
        excess = np.maximum(abs_z - c_cutoff, 0.0)
        # Overflow-safe smooth C1 rational saturation: f(c)=c, f'(c)=1, lim_{|z|->inf} |f(z)| = c + w_tail = 8.5
        tail = np.where(np.isinf(excess), w_tail, (w_tail * excess) / (w_tail + excess))
        z_safe = np.where(abs_z <= c_cutoff, z_raw, np.sign(z_raw) * (c_cutoff + tail))
        out_cols[col] = z_safe.astype(np.float32)
    return pd.DataFrame(out_cols, index=df.index)


def apply_softmad_plate_norm(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    ctrl_mask: np.ndarray,
    pre_transforms: Optional[Dict[str, str]] = None,
    ctrl_weights: Optional[np.ndarray] = None,
    cohort_iqr_ref: Optional[Dict[str, float]] = None,
    c_cutoff: float = 5.0,
    max_abs_z: float = 8.5,
    iqr_floor_frac: float = 0.05,
    rel_med_floor: float = 1e-6,
    abs_floor: float = 1e-8,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Fit control-only Soft-MAD statistics and transform plate with smooth C1 rational tail."""
    ctrl_mask = np.asarray(ctrl_mask, dtype=bool)
    w_ctrl = None if ctrl_weights is None else np.asarray(ctrl_weights, dtype=np.float64)[ctrl_mask]
    stats = fit_softmad_control_stats(
        ctrl_df=df.loc[ctrl_mask],
        feature_cols=feature_cols,
        pre_transforms=pre_transforms,
        ctrl_weights=w_ctrl,
        cohort_iqr_ref=cohort_iqr_ref,
        iqr_floor_frac=iqr_floor_frac,
        rel_med_floor=rel_med_floor,
        abs_floor=abs_floor,
    )
    norm_df = transform_with_softmad_stats(df, feature_cols, stats, c_cutoff=c_cutoff, max_abs_z=max_abs_z)
    return norm_df, stats


def apply_wrin_transform(
    values: np.ndarray,
    ctrl_values: np.ndarray,
    ctrl_weights: Optional[np.ndarray] = None,
    clamp_mode: str = "n_raw",
) -> np.ndarray:
    """Control-anchored weighted Rank-Inverse-Normal transform.

    clamp_mode='n_raw' uses [0.5/N_ctrl, 1 - 0.5/N_ctrl] for exact parity with Manuscript Section 2.3 (+/-3.31 for N_WT=1071).
    """
    v_ctrl = np.asarray(ctrl_values, dtype=np.float64)
    mask = np.isfinite(v_ctrl)
    v_ctrl = v_ctrl[mask]
    if len(v_ctrl) == 0:
        return np.full(len(values), np.nan, dtype=np.float32)
    if ctrl_weights is None:
        w = np.ones(len(v_ctrl), dtype=np.float64)
    else:
        w = np.asarray(ctrl_weights, dtype=np.float64)[mask]
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        w = np.ones(len(v_ctrl), dtype=np.float64)
    w = w / np.sum(w)

    n_denom = float(len(v_ctrl)) if clamp_mode == "n_raw" else float(1.0 / np.sum(w**2))
    order = np.argsort(v_ctrl)
    v_s = v_ctrl[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) - 0.5 * w_s

    eps = 0.5 / max(n_denom, 2.0)
    u = np.interp(np.asarray(values, dtype=np.float64), v_s, cdf, left=eps, right=1.0 - eps)
    u = np.clip(u, eps, 1.0 - eps)
    return norm.ppf(u).astype(np.float32)
