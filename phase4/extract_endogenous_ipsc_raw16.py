"""Exact Raw 16-bit Cellpose-SAM Single-Cell Extraction for All 10 Endogenous NLRP7-R693Q / WT iPSC HCA Plates.

Streams raw 16-bit `.TIF` images directly from the raw HCA microscopy archive (`MORPHOFLOW_RAW_HCA_ZIP`) and implements
the EXACT physical single-cell quantification protocol of the endogenous iPSC HCA cohort:
  1. Single-channel raw 16-bit Hoechst 33342 (DAPI, `w1`) nuclear segmentation via frozen pretrained
     `Cellpose-SAM` (`cpsam_v2`, default model of Cellpose v4) on Apple Silicon MPS / CUDA / CPU.
  2. Exact extranuclear Euclidean Voronoi tessellation (`distance_transform_edt`) assigning each extranuclear
     pixel within `0 < dist <= 12 px` uniquely to its nearest nucleus (non-overlapping perinuclear ring).
  3. Pre-QC physical spatial microenvironment (`ENV_COLUMNS_10D`) computed across ALL segmented non-debris
     nuclei (`area >= 20 px`) BEFORE QC filtering, eliminating selection-induced density bias in tightly packed
     colonies and border anisotropy artifacts, then sliced to QC-passing cells.
  4. Exact 4 physical QC criteria:
       - Nuclear area in `[50, 4000]` pixels
       - Bounding box >= `8` pixels from all 4 image edges (`r0 >= 8, c0 >= 8, r1 <= H-8, c1 <= W-8`)
       - Local raw 16-bit DAPI SNR: `(median(w1[nuc]) - median(w1[ring])) / max(1.4826 * MAD(w1[ring]), 1.0) >= 3.0`
       - Non-overlapping perinuclear ring area >= `20` pixels
  5. ZERO CLAHE distortion + Runtime TIFF XML Channel Verification:
       - Parses & verifies MetaSeries XML `_IllumSetting_`, `wavelength`, and `spatial-calibration-x` per plate.
       - Runs exact `50-px` radius morphological disk opening background estimation (`cv2.MORPH_OPEN`, 101x101
         ellipse on raw uint16) and pixelwise subtraction (`clip(img - bg, 0, None)`), PLUS logs raw un-subtracted
         ring means (`w2_raw_ring_mean`, `w3_raw_ring_mean`) for disk-50 background-subtraction sensitivity checks.
       - Single-channel probes: `w2_ring_mean`, `w2_log1p = log1p(w2_ring_mean)`; dual-emission `JC-1`:
         `jc1_log_rg = log((w2_ring_mean + 1) / (w3_ring_mean + 1))` (`w2=Cy3 Red`, `w3=FITC Green`).
  6. Strict double-verified `WT` vs `R693Q` genotype assignment checking BOTH folder prefix (`WT` / `R693Q`)
     AND explicit well-ID map (immune to Chinese parenthetical typos in `20250618` WT folders), globally unique
     `cell_id` including `plate_tag`, and fail-loud empty-plate / image-shape assertions.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt, find_objects

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    import tifffile
except ImportError:
    tifffile = None  # type: ignore[assignment]

try:
    from skimage.measure import regionprops
except ImportError:
    regionprops = None  # type: ignore[assignment]

ROOT_CODE = Path(__file__).resolve().parents[1]
if str(ROOT_CODE) not in sys.path:
    sys.path.insert(0, str(ROOT_CODE))

from phase0.harmonize import ENV_COLUMNS_10D, RAW_GEOM_COLUMNS_4D, compute_physical_c_env_fov


@dataclass(frozen=True)
class PlateSpec:
    plate_tag: str
    date_str: str
    assay: str
    zip_prefix: str
    w2_name: str
    w3_name: Optional[str]
    wt_wells: Tuple[str, ...]
    r693q_wells: Tuple[str, ...]
    w2_expected_filter_tokens: Tuple[str, ...]
    w3_expected_filter_tokens: Tuple[str, ...] = ()
    treatment: str = "baseline"


# Ordered: 6 core plates first (Plate_34 Co-stain + all 5 balanced 20250605 plates including CCCP),
# followed by the 4 multi-well / cross-date replication plates (20250613 + 20250618)!
PLATE_SPECS: Tuple[PlateSpec, ...] = (
    PlateSpec(
        plate_tag="20250618_P34_MitoLyso",
        date_str="20250618",
        assay="MitoTracker+LysoTracker",
        zip_prefix="20250618/20250618-mito tracker-lyso tracker_Plate_34/",
        w2_name="MitoTracker",
        w3_name="LysoTracker",
        wt_wells=("B03",),
        r693q_wells=("C03",),
        w2_expected_filter_tokens=("FITC", "GFP", "536", "525"),
        w3_expected_filter_tokens=("TEXAS", "TRITC", "CY3", "624", "593"),
    ),
    PlateSpec(
        plate_tag="20250605_P3_Mito",
        date_str="20250605",
        assay="MitoTracker",
        zip_prefix="20250606/20250605-mito tracker_Plate_3/",
        w2_name="MitoTracker",
        w3_name=None,
        wt_wells=("B03",),
        r693q_wells=("D03",),
        w2_expected_filter_tokens=("FITC", "GFP", "536", "525"),
    ),
    PlateSpec(
        plate_tag="20250605_P4_Lyso",
        date_str="20250605",
        assay="LysoTracker",
        zip_prefix="20250606/20250605- lyso tracker_Plate_4/",
        w2_name="LysoTracker",
        w3_name=None,
        wt_wells=("B04",),
        r693q_wells=("D04",),
        w2_expected_filter_tokens=("TEXAS", "TRITC", "624"),
    ),
    PlateSpec(
        plate_tag="20250605_P6_JC1",
        date_str="20250605",
        assay="JC1_Baseline",
        zip_prefix="20250606/20250605- JC 1_Plate_6/",
        w2_name="JC1_Red",
        w3_name="JC1_Green",
        wt_wells=("B05",),
        r693q_wells=("D05",),
        w2_expected_filter_tokens=("CY3", "TRITC", "TEXAS", "593", "624"),
        w3_expected_filter_tokens=("FITC", "GFP", "536", "525"),
        treatment="baseline",
    ),
    PlateSpec(
        plate_tag="20250605_P5_JC1_CCCP",
        date_str="20250605",
        assay="JC1_CCCP",
        zip_prefix="20250606/20250605- JC1-cccp_Plate_5/",
        w2_name="JC1_Red",
        w3_name="JC1_Green",
        wt_wells=("C02",),
        r693q_wells=("C04",),
        w2_expected_filter_tokens=("CY3", "TRITC", "TEXAS", "593", "624"),
        w3_expected_filter_tokens=("FITC", "GFP", "536", "525"),
        treatment="CCCP",
    ),
    PlateSpec(
        plate_tag="20250605_P2_TMRM",
        date_str="20250605",
        assay="TMRM",
        zip_prefix="20250606/20250605-TMRM_Plate_2/",
        w2_name="TMRM",
        w3_name=None,
        wt_wells=("B02",),
        r693q_wells=("D02",),
        w2_expected_filter_tokens=("CY3", "TRITC", "TEXAS", "593", "624"),
    ),
    PlateSpec(
        plate_tag="20250613_P21_Calcein",
        date_str="20250613",
        assay="CalceinAM",
        zip_prefix="20250613/20250613-calcein-am_Plate_21/",
        w2_name="CalceinAM",
        w3_name=None,
        wt_wells=("B02", "B03"),
        r693q_wells=("C02", "C03"),
        w2_expected_filter_tokens=("FITC", "GFP", "536", "525"),
    ),
    PlateSpec(
        plate_tag="20250613_P22_MitoSOX",
        date_str="20250613",
        assay="MitoSOX",
        zip_prefix="20250613/20250613-mitosox red_Plate_22/",
        w2_name="MitoSOX",
        w3_name=None,
        wt_wells=("B04", "B05"),
        r693q_wells=("C04", "C05"),
        w2_expected_filter_tokens=("CY3", "TRITC", "TEXAS", "593", "624"),
    ),
    PlateSpec(
        plate_tag="20250618_P35_Caspase3",
        date_str="20250618",
        assay="Caspase3",
        zip_prefix="20250618/20250618-caspase3_Plate_35/",
        w2_name="Caspase3",
        w3_name=None,
        wt_wells=("B02",),
        r693q_wells=("C02",),
        w2_expected_filter_tokens=("FITC", "GFP", "536", "525"),
    ),
    PlateSpec(
        plate_tag="20250618_P33_EdU",
        date_str="20250618",
        assay="EdU",
        zip_prefix="20250618/20250618-edu_Plate_33/",
        w2_name="EdU",
        w3_name=None,
        wt_wells=("B02",),
        r693q_wells=("C02",),
        w2_expected_filter_tokens=("TEXAS", "TRITC", "CY3", "624", "593"),
    ),
)

WELL_SITE_WAVE_RE = re.compile(r"_([A-H]\d\d)_s(\d+)_(w\d)\.tif$", re.IGNORECASE)
PROP_VAL_RE = re.compile(r'<prop\s+[^>]*id="([^"]+)"[^>]*value="([^"]*)"')
DISK_50_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101)) if cv2 is not None else None


def _require_imaging_deps() -> None:
    if cv2 is None or tifffile is None or regionprops is None:
        raise RuntimeError(
            "Optional imaging dependencies (`opencv-python-headless`, `tifffile`, `scikit-image`) are required "
            "for raw 16-bit microscopy extraction. Install via `pip install \".[imaging]\"`."
        )


def _atomic_save_parquet(dst: Path, df: pd.DataFrame) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_save_json(dst: Path, obj: Dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, dst)


def _read_tif_with_xml_meta(zf: zipfile.ZipFile, member: str, parse_xml: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
    _require_imaging_deps()
    raw = zf.read(member)
    meta: Dict[str, Any] = {"um_per_px": 0.709, "calib_parsed_from_xml": False, "illum": "", "wavelength_nm": None}
    with tifffile.TiffFile(io.BytesIO(raw)) as tf:
        arr = tf.pages[0].asarray()
        if parse_xml and "ImageDescription" in tf.pages[0].tags:
            desc = str(tf.pages[0].tags["ImageDescription"].value)
            props = dict(PROP_VAL_RE.findall(desc))
            if "spatial-calibration-x" in props:
                try:
                    val = float(props["spatial-calibration-x"])
                    if 0.05 < val < 10.0:
                        meta["um_per_px"] = val
                        meta["calib_parsed_from_xml"] = True
                except ValueError:
                    pass
            meta["illum"] = str(props.get("_IllumSetting_", props.get("image-name", "")))
            if "wavelength" in props:
                try:
                    meta["wavelength_nm"] = float(props["wavelength"])
                except ValueError:
                    pass
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale TIFF for {member}, got shape={arr.shape}")
    return arr, meta


def _verify_plate_channel_xml(
    spec: PlateSpec,
    m1: Dict[str, Any],
    m2: Dict[str, Any],
    m3: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Runtime verify TIFF XML wavelength/filter assignments against PlateSpec to prevent w2/w3 swaps!"""
    def _matches(meta: Dict[str, Any], tokens: Sequence[str]) -> bool:
        hay = f"{meta.get('illum', '')} {meta.get('wavelength_nm', '')}".upper()
        return any(tok.upper() in hay for tok in tokens)

    # Verify w1 is DAPI / nuclear channel
    w1_ok = _matches(m1, ("DAPI", "HOECHST", "447", "450", "460", "405"))
    if not w1_ok:
        raise AssertionError(f"Channel w1 XML verification FAILED on {spec.plate_tag}: got {m1}")

    w2_ok = _matches(m2, spec.w2_expected_filter_tokens)
    if not w2_ok:
        raise AssertionError(
            f"Channel w2 ({spec.w2_name}) XML verification FAILED on {spec.plate_tag}: "
            f"got {m2}, expected one of {spec.w2_expected_filter_tokens}"
        )

    out = {"w1": m1, "w2": m2, "verified": True}
    if spec.w3_name is not None:
        assert m3 is not None
        w3_ok = _matches(m3, spec.w3_expected_filter_tokens)
        if not w3_ok:
            raise AssertionError(
                f"Channel w3 ({spec.w3_name}) XML verification FAILED on {spec.plate_tag}: "
                f"got {m3}, expected one of {spec.w3_expected_filter_tokens}"
            )
        # Additional wavelength-order sanity check on dual-emission JC-1 & Mito/Lyso co-stain!
        wl2 = m2.get("wavelength_nm")
        wl3 = m3.get("wavelength_nm")
        if wl2 is not None and wl3 is not None:
            if spec.w2_name == "JC1_Red" and spec.w3_name == "JC1_Green":
                assert wl2 > wl3, f"JC-1 channel inversion! w2={wl2}nm must be > w3={wl3}nm on {spec.plate_tag}"
            elif spec.w2_name == "MitoTracker" and spec.w3_name == "LysoTracker":
                assert wl3 > wl2, f"Mito/Lyso channel inversion! w3(Lyso)={wl3}nm must be > w2(Mito)={wl2}nm on {spec.plate_tag}"
        out["w3"] = m3
    return out


def _subtract_background_disk50(img_u16: np.ndarray) -> np.ndarray:
    """Exact 50-px radius morphological disk opening background subtraction (NO CLAHE, NO per-image stretch!)."""
    _require_imaging_deps()
    if img_u16.dtype != np.uint16:
        img_u16 = np.clip(img_u16, 0, 65535).astype(np.uint16)
    bg = cv2.morphologyEx(img_u16, cv2.MORPH_OPEN, DISK_50_KERNEL)
    fg = img_u16.astype(np.float32) - bg.astype(np.float32)
    np.maximum(fg, 0.0, out=fg)
    return fg


def _compute_ring_fixed_texture(vals: np.ndarray) -> Tuple[float, float, float, float]:
    """Fixed-scale physical foreground statistics on perinuclear ring pixels (zero per-image stretching!)."""
    if vals.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    r_std = float(np.std(vals))
    q10, q90 = np.percentile(vals, (10.0, 90.0))
    lv = np.log1p(vals)
    hist, _ = np.histogram(lv, bins=32, range=(0.0, 11.1))
    tot = float(hist.sum())
    if tot > 0.0:
        p = hist[hist > 0].astype(np.float64) / tot
        ent = float(-np.sum(p * np.log2(p)))
    else:
        ent = 0.0
    contrast_proxy = float(np.log1p(max(float(q90 - q10), 0.0)))
    return r_std, float(q90), ent, contrast_proxy


def _collect_plate_fovs(zf: zipfile.ZipFile, spec: PlateSpec) -> Tuple[List[Dict[str, Any]], int]:
    """Group TIF paths by (well, site) and double-verify WT vs R693Q genotype against BOTH folder name & well ID."""
    grouped: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for name in zf.namelist():
        if "__MACOSX" in name or not name.startswith(spec.zip_prefix) or not name.lower().endswith(".tif"):
            continue
        bn = os.path.basename(name)
        m = WELL_SITE_WAVE_RE.search(bn)
        if not m:
            continue
        well, site_s, wave = m.group(1).upper(), int(m.group(2)), m.group(3).lower()
        folder = os.path.basename(os.path.dirname(name))

        if well in spec.wt_wells:
            geno_well = "WT"
        elif well in spec.r693q_wells:
            geno_well = "R693Q"
        else:
            raise ValueError(f"Unexpected well {well} in {spec.plate_tag} ({name})")

        f_up = folder.strip().upper()
        if f_up.startswith("WT"):
            geno_folder = "WT"
        elif f_up.startswith("R693Q"):
            geno_folder = "R693Q"
        else:
            raise ValueError(f"Unexpected genotype folder '{folder}' in {spec.plate_tag} ({name})")

        if geno_well != geno_folder:
            raise AssertionError(
                f"GENOTYPE MISMATCH in {spec.plate_tag}: well={well}->{geno_well} vs folder='{folder}'->{geno_folder}!"
            )

        key = (well, site_s)
        rec = grouped.setdefault(
            key,
            {
                "well": well,
                "site": site_s,
                "genotype": geno_well,
                "folder": folder,
                "waves": {},
            },
        )
        rec["waves"][wave] = name

    fovs: List[Dict[str, Any]] = []
    n_incomplete = 0
    req_waves = ("w1", "w2", "w3") if spec.w3_name is not None else ("w1", "w2")
    for key in sorted(grouped.keys()):
        rec = grouped[key]
        if all(w in rec["waves"] for w in req_waves):
            fovs.append(rec)
        else:
            n_incomplete += 1
    if not fovs:
        raise FileNotFoundError(
            f"Zero complete FOVs found for {spec.plate_tag} under zip_prefix='{spec.zip_prefix}'!"
        )
    return fovs, n_incomplete


def _extract_single_fov(
    w1_u16: np.ndarray,
    w2_u16: np.ndarray,
    w3_u16: Optional[np.ndarray],
    masks: np.ndarray,
    spec: PlateSpec,
    fov_meta: Dict[str, Any],
    um_per_px: float,
    ring_radius_px: float = 12.0,
    min_nuc_area: int = 50,
    max_nuc_area: int = 4000,
    border_margin_px: int = 8,
    min_snr: float = 3.0,
    min_ring_area: int = 20,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Run exact §2.2 Voronoi perinuclear ring, PRE-QC physical c_env, 4-criteria QC & disk-50 bg subtraction."""
    _require_imaging_deps()
    H, W = w1_u16.shape
    assert w2_u16.shape == (H, W), f"Shape mismatch w1={w1_u16.shape} vs w2={w2_u16.shape}"
    if w3_u16 is not None:
        assert w3_u16.shape == (H, W), f"Shape mismatch w1={w1_u16.shape} vs w3={w3_u16.shape}"

    masks_i32 = masks.astype(np.int32, copy=False)
    props_list = regionprops(masks_i32)
    raw_n_nuclei = len(props_list)
    qc_counts = {"raw_nuclei": raw_n_nuclei, "qc_pass": 0}
    if raw_n_nuclei == 0:
        return pd.DataFrame(), qc_counts

    # Compute physical 10D c_env across ALL non-debris segmented nuclei (area >= 20)
    # BEFORE applying border/ring/SNR QC filters, preventing selection-induced density bias in ultra-packed colonies!
    non_debris_props = [p for p in props_list if int(p.area) >= 20]
    if not non_debris_props:
        return pd.DataFrame(), qc_counts
    nd_labels = np.array([int(p.label) for p in non_debris_props], dtype=np.int32)
    nd_x = np.array([float(p.centroid[1]) for p in non_debris_props], dtype=np.float64)
    nd_y = np.array([float(p.centroid[0]) for p in non_debris_props], dtype=np.float64)
    nd_area = np.array([float(p.area) for p in non_debris_props], dtype=np.float64)
    env_all = compute_physical_c_env_fov(
        x_px=nd_x,
        y_px=nd_y,
        nuc_area_px=nd_area,
        fov_w_px=float(W),
        fov_h_px=float(H),
        um_per_px=float(um_per_px),
    )
    lbl_to_env_idx = {int(l): i for i, l in enumerate(nd_labels)}

    max_lbl = int(masks_i32.max())
    # Exact extranuclear Euclidean Voronoi tessellation (0 < dist <= 12 px)
    dist, nearest_idx = distance_transform_edt(masks_i32 == 0, return_indices=True)
    nearest_lbl = masks_i32[nearest_idx[0], nearest_idx[1]]
    ring_labels = np.where((masks_i32 == 0) & (dist <= ring_radius_px), nearest_lbl, 0).astype(np.int32)

    # Exact 50-px disk opening background subtraction on raw 16-bit functional channels
    w1_f32 = w1_u16.astype(np.float32)
    w2_raw_f32 = w2_u16.astype(np.float32)
    w2_fg = _subtract_background_disk50(w2_u16)
    w3_raw_f32 = w3_u16.astype(np.float32) if w3_u16 is not None else None
    w3_fg = _subtract_background_disk50(w3_u16) if w3_u16 is not None else None

    # Fast O(N) vectorized ring counts & means (both bg-subtracted and raw un-subtracted sensitivity!)
    flat_ring = ring_labels.ravel()
    ring_areas = np.bincount(flat_ring, minlength=max_lbl + 1)
    w2_ring_sums = np.bincount(flat_ring, weights=w2_fg.ravel(), minlength=max_lbl + 1)
    w2_raw_sums = np.bincount(flat_ring, weights=w2_raw_f32.ravel(), minlength=max_lbl + 1)
    w3_ring_sums = np.bincount(flat_ring, weights=w3_fg.ravel(), minlength=max_lbl + 1) if w3_fg is not None else None
    w3_raw_sums = np.bincount(flat_ring, weights=w3_raw_f32.ravel(), minlength=max_lbl + 1) if w3_raw_f32 is not None else None

    ring_slices = find_objects(ring_labels, max_label=max_lbl)

    rows: List[Dict[str, Any]] = []
    pass_env_indices: List[int] = []
    well = fov_meta["well"]
    site = int(fov_meta["site"])
    genotype = fov_meta["genotype"]
    fov_id = f"{spec.date_str}_{spec.plate_tag}_{well}_s{site:03d}"

    for prop in props_list:
        lbl = int(prop.label)
        area = int(prop.area)
        # QC Criterion 1: nuclear area in [50, 4000] px
        if area < min_nuc_area or area > max_nuc_area:
            continue

        # QC Criterion 2: bounding box >= 8 px from all 4 image edges (bbox r1/c1 are exclusive)
        r0, c0, r1, c1 = prop.bbox
        if r0 < border_margin_px or c0 < border_margin_px or r1 > (H - border_margin_px) or c1 > (W - border_margin_px):
            continue

        # QC Criterion 4: non-overlapping perinuclear ring area >= 20 px
        r_area = int(ring_areas[lbl])
        if r_area < min_ring_area:
            continue

        r_slc = ring_slices[lbl - 1]
        if r_slc is None:
            continue

        # QC Criterion 3: exact local raw 16-bit DAPI SNR >= 3.0
        nuc_mask_local = masks_i32[r0:r1, c0:c1] == lbl
        nuc_dapi = w1_f32[r0:r1, c0:c1][nuc_mask_local]
        ring_mask_local = ring_labels[r_slc] == lbl
        ring_dapi = w1_f32[r_slc][ring_mask_local]
        if nuc_dapi.size == 0 or ring_dapi.size < min_ring_area:
            continue

        med_nuc = float(np.median(nuc_dapi))
        med_ring = float(np.median(ring_dapi))
        mad_ring = float(np.median(np.abs(ring_dapi - med_ring)))
        dapi_snr = (med_nuc - med_ring) / max(1.4826 * mad_ring, 1.0)
        if not np.isfinite(dapi_snr) or dapi_snr < min_snr:
            continue

        w2_mean = float(w2_ring_sums[lbl] / max(r_area, 1))
        w2_raw_mean = float(w2_raw_sums[lbl] / max(r_area, 1))
        w2_vals = w2_fg[r_slc][ring_mask_local]
        w2_std, w2_q90, w2_ent, w2_con = _compute_ring_fixed_texture(w2_vals)

        cy, cx = float(prop.centroid[0]), float(prop.centroid[1])
        ecc = float(np.clip(prop.eccentricity, 0.0, 1.0))
        sol = float(np.clip(prop.solidity, 0.0, 1.0))

        row: Dict[str, Any] = {
            "plate_tag": spec.plate_tag,
            "date": spec.date_str,
            "assay": spec.assay,
            "treatment": spec.treatment,
            "genotype": genotype,
            "well": well,
            "site": site,
            "fov_id": fov_id,
            "cell_id": f"{spec.plate_tag}_{well}_s{site:03d}_n{lbl:05d}",
            "mask_label": lbl,
            "um_per_px": float(um_per_px),
            "raw_n_nuclei_fov": int(raw_n_nuclei),
            "centroid_x_px": cx,
            "centroid_y_px": cy,
            "nuc_area_px": float(area),
            "nuc_area_um2": float(area * (um_per_px ** 2)),
            "nuc_eccentricity": ecc,
            "nuc_solidity": sol,
            "nuc_perimeter_px": float(prop.perimeter),
            "ring_area_px": float(r_area),
            "dapi_nuc_median": med_nuc,
            "dapi_ring_median": med_ring,
            "dapi_snr": float(dapi_snr),
            "w2_name": spec.w2_name,
            "w2_ring_mean": w2_mean,
            "w2_raw_ring_mean": w2_raw_mean,
            "w2_log1p": float(np.log1p(max(w2_mean, 0.0))),
            "w2_ring_std": w2_std,
            "w2_ring_q90": w2_q90,
            "w2_ring_entropy_fixed": w2_ent,
            "w2_ring_contrast_fixed": w2_con,
        }

        if w3_fg is not None and w3_ring_sums is not None and w3_raw_sums is not None:
            w3_mean = float(w3_ring_sums[lbl] / max(r_area, 1))
            w3_raw_mean = float(w3_raw_sums[lbl] / max(r_area, 1))
            w3_vals = w3_fg[r_slc][ring_mask_local]
            w3_std, w3_q90, w3_ent, w3_con = _compute_ring_fixed_texture(w3_vals)
            row["w3_name"] = spec.w3_name
            row["w3_ring_mean"] = w3_mean
            row["w3_raw_ring_mean"] = w3_raw_mean
            row["w3_log1p"] = float(np.log1p(max(w3_mean, 0.0)))
            row["w3_ring_std"] = w3_std
            row["w3_ring_q90"] = w3_q90
            row["w3_ring_entropy_fixed"] = w3_ent
            row["w3_ring_contrast_fixed"] = w3_con
            if spec.w2_name == "JC1_Red" and spec.w3_name == "JC1_Green":
                row["jc1_log_rg"] = float(np.log((max(w2_mean, 0.0) + 1.0) / (max(w3_mean, 0.0) + 1.0)))
                row["jc1_raw_log_rg"] = float(np.log((max(w2_raw_mean, 0.0) + 1.0) / (max(w3_raw_mean, 0.0) + 1.0)))
            else:
                row["jc1_log_rg"] = float("nan")
                row["jc1_raw_log_rg"] = float("nan")
        else:
            row["w3_name"] = ""
            row["w3_ring_mean"] = float("nan")
            row["w3_raw_ring_mean"] = float("nan")
            row["w3_log1p"] = float("nan")
            row["w3_ring_std"] = float("nan")
            row["w3_ring_q90"] = float("nan")
            row["w3_ring_entropy_fixed"] = float("nan")
            row["w3_ring_contrast_fixed"] = float("nan")
            row["jc1_log_rg"] = float("nan")
            row["jc1_raw_log_rg"] = float("nan")

        rows.append(row)
        pass_env_indices.append(lbl_to_env_idx[lbl])

    qc_counts["qc_pass"] = len(rows)
    if not rows:
        return pd.DataFrame(), qc_counts

    df_fov = pd.DataFrame(rows)
    df_fov["qc_n_nuclei_fov"] = int(len(df_fov))

    # Attach exact pre-QC physical 10D c_env + qc_border_dist_um sliced to QC-passing cells!
    idx_arr = np.asarray(pass_env_indices, dtype=int)
    for k, v in env_all.items():
        df_fov[k] = v[idx_arr]

    # Exact RAW_GEOM_COLUMNS_4D matching phase0/stream_sqlite_plate.py:491-506!
    pack = np.clip(df_fov["env_nuclear_packing_frac"].to_numpy(dtype=np.float64), 1e-4, 1.0)
    nuc_um2 = np.clip(df_fov["nuc_area_um2"].to_numpy(dtype=np.float64), 1.0, None)
    df_fov["raw_geom_eccentricity"] = np.clip(df_fov["nuc_eccentricity"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4).astype(np.float32)
    df_fov["raw_geom_solidity"] = np.clip(df_fov["nuc_solidity"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4).astype(np.float32)
    df_fov["raw_geom_log_voronoi_over_nuc"] = (-np.log(pack)).astype(np.float32)
    df_fov["raw_geom_nuc_area_um2_log"] = np.log1p(nuc_um2).astype(np.float32)

    for col in (*ENV_COLUMNS_10D, *RAW_GEOM_COLUMNS_4D):
        assert col in df_fov.columns and np.isfinite(df_fov[col]).all(), f"Invalid/NaN physical column {col}"
    return df_fov, qc_counts


def extract_all_plates(
    zip_path: Path,
    out_dir: Path,
    plate_filter: Optional[Sequence[str]] = None,
    max_fovs_per_well: Optional[int] = None,
    skip_existing: bool = True,
    device_pref: str = "auto",
) -> Dict[str, Any]:
    from cellpose import models

    if device_pref == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device_pref)

    out_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = dev.type in ("cuda", "mps")
    t_start = time.time()
    print(f"[extract] Loading Cellpose-SAM (cpsam_v2) on {dev} (gpu={use_gpu}) ...")
    cp_model = models.CellposeModel(gpu=use_gpu, device=dev)
    print(f"[extract] Loaded Cellpose-SAM ({getattr(cp_model, 'pretrained_model', '?')}) in {time.time() - t_start:.2f}s")

    specs = [s for s in PLATE_SPECS if (plate_filter is None or s.plate_tag in plate_filter)]
    summary: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "zip_path": str(zip_path),
        "device": str(dev),
        "cellpose_model": str(getattr(cp_model, "pretrained_model", "cpsam")),
        "max_fovs_per_well": max_fovs_per_well,
        "c_env_computed_pre_qc_non_debris": True,
        "plates": {},
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        for spec in specs:
            out_pq = out_dir / f"{spec.plate_tag}.parquet"
            if skip_existing and max_fovs_per_well is None and out_pq.exists() and out_pq.stat().st_size > 1024:
                df_ex = pd.read_parquet(out_pq)
                wt_n = int((df_ex["genotype"] == "WT").sum())
                rq_n = int((df_ex["genotype"] == "R693Q").sum())
                wt_f = int(df_ex.loc[df_ex["genotype"] == "WT", "fov_id"].nunique())
                rq_f = int(df_ex.loc[df_ex["genotype"] == "R693Q", "fov_id"].nunique())
                print(f"[skip-existing] {spec.plate_tag}: WT={wt_n} ({wt_f} FOVs), R693Q={rq_n} ({rq_f} FOVs)")
                summary["plates"][spec.plate_tag] = {
                    "status": "cached",
                    "parquet": str(out_pq),
                    "n_wt": wt_n,
                    "n_r693q": rq_n,
                    "fov_wt": wt_f,
                    "fov_r693q": rq_f,
                }
                continue

            fovs, n_incomplete = _collect_plate_fovs(zf, spec)
            if max_fovs_per_well is not None:
                by_w: Dict[str, List[Dict[str, Any]]] = {}
                for f in fovs:
                    by_w.setdefault(f["well"], []).append(f)
                picked: List[Dict[str, Any]] = []
                for w_key in sorted(by_w.keys()):
                    lst = by_w[w_key]
                    idx = np.linspace(0, len(lst) - 1, min(max_fovs_per_well, len(lst)), dtype=int)
                    picked.extend([lst[i] for i in idx])
                fovs = picked

            t_p = time.time()
            parts: List[pd.DataFrame] = []
            raw_tot = {"WT": 0, "R693Q": 0}
            pass_tot = {"WT": 0, "R693Q": 0}
            um_seen: Optional[float] = None
            xml_verified_meta: Optional[Dict[str, Any]] = None

            print(f"\n[plate] {spec.plate_tag} ({spec.assay}, {len(fovs)} FOVs, dropped_incomplete={n_incomplete}) ...")
            for fi, fm in enumerate(fovs, start=1):
                first = (xml_verified_meta is None)
                w1, m1 = _read_tif_with_xml_meta(zf, fm["waves"]["w1"], parse_xml=first)
                w2, m2 = _read_tif_with_xml_meta(zf, fm["waves"]["w2"], parse_xml=first)
                if spec.w3_name is not None:
                    w3, m3 = _read_tif_with_xml_meta(zf, fm["waves"]["w3"], parse_xml=first)
                else:
                    w3, m3 = None, None

                if first:
                    xml_verified_meta = _verify_plate_channel_xml(spec, m1, m2, m3)
                    um_seen = float(m1["um_per_px"])
                    print(
                        f"  [XML verified] um/px={um_seen} (parsed={m1['calib_parsed_from_xml']}) | "
                        f"w1={m1['illum']}/{m1['wavelength_nm']}nm w2={m2['illum']}/{m2['wavelength_nm']}nm"
                        + (f" w3={m3['illum']}/{m3['wavelength_nm']}nm" if m3 else ""),
                        flush=True,
                    )

                assert um_seen is not None
                masks = cp_model.eval(w1)[0]
                df_f, qcc = _extract_single_fov(w1, w2, w3, masks, spec, fm, um_per_px=um_seen)
                g = fm["genotype"]
                raw_tot[g] += qcc["raw_nuclei"]
                pass_tot[g] += qcc["qc_pass"]
                if len(df_f) > 0:
                    parts.append(df_f)

                if fi % 25 == 0 or fi == len(fovs):
                    elapsed = time.time() - t_p
                    rate = elapsed / fi
                    print(
                        f"  [{spec.plate_tag}] {fi:3d}/{len(fovs)} FOVs ({elapsed:5.1f}s, {rate:.2f}s/FOV) | "
                        f"WT={pass_tot['WT']}/{raw_tot['WT']} R693Q={pass_tot['R693Q']}/{raw_tot['R693Q']}",
                        flush=True,
                    )

            if not parts:
                raise RuntimeError(f"Zero QC-passing cells extracted for plate {spec.plate_tag}!")
            df_plate = pd.concat(parts, ignore_index=True)
            _atomic_save_parquet(out_pq, df_plate)
            wt_f = int(df_plate.loc[df_plate["genotype"] == "WT", "fov_id"].nunique())
            rq_f = int(df_plate.loc[df_plate["genotype"] == "R693Q", "fov_id"].nunique())
            wt_ret = pass_tot["WT"] / max(raw_tot["WT"], 1)
            rq_ret = pass_tot["R693Q"] / max(raw_tot["R693Q"], 1)
            summary["plates"][spec.plate_tag] = {
                "status": "extracted",
                "parquet": str(out_pq),
                "um_per_px": um_seen,
                "channel_metadata_xml": xml_verified_meta,
                "n_fov_total": len(fovs),
                "n_incomplete_fovs_dropped": n_incomplete,
                "fov_wt": wt_f,
                "fov_r693q": rq_f,
                "raw_wt": raw_tot["WT"],
                "raw_r693q": raw_tot["R693Q"],
                "n_wt": pass_tot["WT"],
                "n_r693q": pass_tot["R693Q"],
                "retention_wt": round(wt_ret, 4),
                "retention_r693q": round(rq_ret, 4),
                "elapsed_sec": round(time.time() - t_p, 2),
            }
            _atomic_save_json(out_dir / "extraction_summary.json", summary)

    summary["total_elapsed_sec"] = round(time.time() - t_start, 2)
    _atomic_save_json(out_dir / "extraction_summary.json", summary)
    print(f"\n[DONE] Extraction finished in {summary['total_elapsed_sec']}s -> {out_dir}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract raw 16-bit Cellpose-SAM single-cell features from raw HCA microscopy archive")
    ap.add_argument(
        "--zip-path",
        type=Path,
        default=Path(os.environ.get("MORPHOFLOW_RAW_HCA_ZIP", "./data/raw_hca_microscopy.zip")),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data_endogenous_ipsc" / "raw16_single_cell",
    )
    ap.add_argument("--plates", nargs="*", default=None, help="Optional subset of plate_tags to extract")
    ap.add_argument("--max-fovs-per-well", type=int, default=None, help="Optional FOV cap per well for smoke testing")
    ap.add_argument("--no-skip-existing", action="store_true")
    ap.add_argument("--device", type=str, default="auto", help="Compute device: auto, cpu, mps, cuda, or cuda:N")
    args = ap.parse_args()

    extract_all_plates(
        zip_path=args.zip_path,
        out_dir=args.out_dir,
        plate_filter=args.plates,
        max_fovs_per_well=args.max_fovs_per_well,
        skip_existing=not args.no_skip_existing,
        device_pref=args.device,
    )


if __name__ == "__main__":
    main()
