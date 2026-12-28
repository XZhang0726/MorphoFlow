#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy", "pandas", "pyarrow", "scipy", "tifffile"]
# ///
"""Figure 8: Endogenous 10-Plate Causal Density Deconfounding, Gate 4.1 Audit, Tier-1 iPSC OT-CFM, & Wet-Lab CCCP.

Nature Double-Column exact physical print width (`7.20 x 6.20 in`), saved without `bbox_inches="tight"`.
Statistical plots harmonized to `PalC_Cobalt_Titanium` (`#162B4C` Abyssal Cobalt, `#2F557F` Glacier Steel,
`#475569` Brushed Titanium, `#9C6631` Warm Amber-Bronze, `#922B35` Restrained Garnet), while preserving
100% raw 16-bit physical fluorescence microscopy pseudo-color RGB channels in `8a` and `8d1`.
100% real disk data (ZERO synthetic data, ZERO `np.random`, ZERO rectangular bar charts, ZERO titles):
  - Panel a: Real density-matched 16-bit patient iPSC fluorescence crops (`MORPHOFLOW_RAW_HCA_ZIP`: Plate_34 WT B03_s065
             [21 QC cells] vs R693Q C03_s007 [14 QC cells], identical linear LUT, disk-48 bg-sub, 50 um scale bar)
             paired with the 10-plate causal local-density deconfounding dumbbell forest across 645,319 single cells
             (Unmatched Soft-MAD vs Unpenalized JASA-2018 Overlap-Weighted, P34 OW SMD <= 0.0065).
  - Panel b: Gate 4.1 real density-matched drug prioritization contour scatter (5,550 Stage-A safe clinical drugs):
             Unmatched P34 vs Density-Matched P34 OW 4D Rescue colored by Delta-PeriMito
             (`#162B4C` Abyssal Cobalt -> `#2F557F` Glacier Steel -> `#9C6631` Warm Amber-Bronze),
             with y = x identity diagonal and 2D KDE iso-density contours (rho_all = 0.613, Top-20 = 4/20).
  - Panel c: 2D Tier-1 Single-Cell Safety-Efficacy Phase Portrait on density-matched real patient NLRP7-R693Q iPSCs
             (Predicted Survival vs 3-member Delta-Energy Distance % +/- 1 SD; d_Mahal = 21.4 -> tau = 0, rho = 1.00),
             separating the Glacier-Steel Safe-Rescue Quadrant (s >= 0.80, Delta-ED > 0%) from toxic/overshoot controls
             (Cladribine -130.9% +/- 103.5%, Bortezomib, Dasatinib, Ciclopirox).
  - Panel d: Left (d1): Real 16-bit JC-1 fluorescence crops (`MORPHOFLOW_RAW_HCA_ZIP`: P6 WT Baseline B05_s011 vs P5 WT +CCCP
             C02_s017, identical linear LUT) + Real 68,256-cell Split-Violin KDE (`20250605_P6_JC1` & `P5_JC1_CCCP`:
             WT -0.99 SD, R693Q -0.86 SD, p = 0.002) + Secondary-Axes Dot-CI Strip (JC-1 Red/Grn, NucEcc, NucSol).
             Right (d2): 7-Compound x 5-Dose (0.1-30 uM) Pure-Structure (`Slot-0`, maxTan = 0.488) Diverging Heatmap
             Matrix (`#922B35` Garnet <-> `#F8FAFC` Alabaster <-> `#162B4C` Cobalt) via `pcolormesh`.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import grey_opening, zoom
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = Path(os.environ.get("MORPHOFLOW_RAW_HCA_ZIP", str(ROOT / "data" / "raw_hca_microscopy.zip")))
DATA_DIR = Path(os.environ.get("MORPHOFLOW_PHASE4_DIR", str(ROOT / "results_synced" / "phase4_virtual_screen")))
RAW16_DIR = Path(os.environ.get("MORPHOFLOW_RAW16_DIR", str(ROOT / "data_endogenous_ipsc" / "raw16_single_cell")))
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig8_Endogenous_iPSC_Replication_Gate41_and_CCCP.pdf"
OUT_PNG = OUT_DIR / "Fig8_Endogenous_iPSC_Replication_Gate41_and_CCCP.png"

FIG_W, FIG_H = 7.20, 6.20
UM_PER_PX = 0.709

# Luxury Palette C (`PalC_Cobalt_Titanium`) for statistical plots
NAVY = "#162B4C"       # Deep Abyssal Cobalt
STEEL = "#2F557F"      # Glacier Steel-Blue
TITANIUM = "#475569"   # Brushed Cool Titanium
BRONZE = "#9C6631"     # Muted Warm Amber-Bronze
GARNET = "#922B35"     # Restrained Garnet
INK = "#182230"        # Deep Charcoal-Cobalt Ink
SLATE = "#64748B"      # Muted Titanium-Slate
GRID = "#CBD5E1"       # Brushed Silver-Titanium Hairline
STEEL_FROST = "#E6EEF6"
GARNET_FROST = "#F7ECEE"
ICE = "#F8FAFC"

STYLE_RCPARAMS = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def add_panel_tag(fig: plt.Figure, x_in: float, y_in: float, tag: str) -> None:
    fig.text(
        x_in / FIG_W, y_in / FIG_H, tag,
        ha="left", va="top",
        fontsize=11.0, fontweight="bold",
        fontfamily="sans-serif", color="#111827",
    )


def _cell_text_color(cmap: mcolors.Colormap, vmin: float, vmax: float, val: float) -> str:
    """Select white vs charcoal ink strictly by WCAG relative luminance."""
    norm_v = float(np.clip((val - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0))
    r, g, b, _ = cmap(norm_v)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.46 else INK


def _bg_sub_disk48(img_u16: np.ndarray) -> np.ndarray:
    """Fast 4x-downsampled 12-px circular morphological opening (~48-px full-res bg subtraction, zero CLAHE)."""
    yy, xx = np.ogrid[-12:13, -12:13]
    disk = (xx * xx + yy * yy) <= 144
    small = img_u16[::4, ::4].astype(np.float32)
    bg_small = grey_opening(small, footprint=disk)
    bg = zoom(bg_small, 4.0, order=1)
    return np.maximum(img_u16.astype(np.float32) - bg, 0.0)


def _load_fov_triplet(zf: zipfile.ZipFile, names: list[str], plate_substr: str, well: str, site: int) -> Dict[str, np.ndarray]:
    import tifffile

    pat = f"_{well}_s{site}_"
    out: Dict[str, np.ndarray] = {}
    for nm in names:
        if plate_substr in nm and pat in nm and nm.lower().endswith(".tif"):
            wave = nm[-6:-4].lower()
            with tifffile.TiffFile(io.BytesIO(zf.read(nm))) as tf:
                out[wave] = _bg_sub_disk48(tf.pages[0].asarray())
    if not {"w1", "w2", "w3"}.issubset(out.keys()):
        raise FileNotFoundError(f"Incomplete 3-channel TIFF triplet for {plate_substr} {well}_s{site}")
    return out


def _crop_2d(arr: np.ndarray, cx: int, cy: int, cw: int, ch: int) -> np.ndarray:
    x0 = max(0, min(arr.shape[1] - cw, cx - cw // 2))
    y0 = max(0, min(arr.shape[0] - ch, cy - ch // 2))
    return arr[y0 : y0 + ch, x0 : x0 + cw]


def _shared_linear_bounds(a: np.ndarray, b: np.ndarray, q_lo: float, q_hi: float) -> Tuple[float, float]:
    pooled = np.concatenate([a.ravel(), b.ravel()])
    return float(np.percentile(pooled, q_lo)), float(np.percentile(pooled, q_hi))


def _norm_linear(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((arr - lo) / max(hi - lo, 1.0), 0.0, 1.0)


def _load_real_microscopy_crops() -> Dict[str, np.ndarray]:
    """Stream real 16-bit TIFFs directly from the raw HCA archive (`MORPHOFLOW_RAW_HCA_ZIP`) with strictly identical linear LUTs per pair."""
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        p34_wt = _load_fov_triplet(zf, names, "Plate_34", "B03", 65)
        p34_rq = _load_fov_triplet(zf, names, "Plate_34", "C03", 7)
        p6_wt = _load_fov_triplet(zf, names, "Plate_6", "B05", 11)
        p5_wt = _load_fov_triplet(zf, names, "Plate_5", "C02", 17)

    # P34 density-matched colony crops (168x126 px = 119.1 x 89.3 um; 100% untouched fluorophore RGB!)
    cw_p34, ch_p34 = 168, 126
    wt_w1 = _crop_2d(p34_wt["w1"], 940, 355, cw_p34, ch_p34)
    wt_w2 = _crop_2d(p34_wt["w2"], 940, 355, cw_p34, ch_p34)
    wt_w3 = _crop_2d(p34_wt["w3"], 940, 355, cw_p34, ch_p34)

    rq_w1 = _crop_2d(p34_rq["w1"], 164, 195, cw_p34, ch_p34)
    rq_w2 = _crop_2d(p34_rq["w2"], 164, 195, cw_p34, ch_p34)
    rq_w3 = _crop_2d(p34_rq["w3"], 164, 195, cw_p34, ch_p34)

    b1 = _shared_linear_bounds(wt_w1, rq_w1, 25.0, 99.7)
    b2 = _shared_linear_bounds(wt_w2, rq_w2, 25.0, 99.8)
    b3 = _shared_linear_bounds(wt_w3, rq_w3, 25.0, 99.5)

    def _compose_p34(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> np.ndarray:
        # Standard physical fluorophore RGB (100% untouched): Hoechst / PeriMito / PeriLyso
        d = _norm_linear(c1, *b1)
        m = _norm_linear(c2, *b2)
        l = _norm_linear(c3, *b3)
        rgb = np.full((ch_p34, cw_p34, 3), 0.04, dtype=np.float32)
        rgb[..., 0] += 0.20 * d + 0.06 * m + 0.86 * l
        rgb[..., 1] += 0.42 * d + 0.74 * m + 0.24 * l
        rgb[..., 2] += 0.78 * d + 0.54 * m + 0.22 * l
        return np.clip(rgb, 0.0, 0.94)

    # P6 vs P5 JC-1 crops (180x180 px = 127.6 x 127.6 um; 100% untouched fluorophore RGB!)
    cw_jc, ch_jc = 180, 180
    j0_w1 = _crop_2d(p6_wt["w1"], 858, 538, cw_jc, ch_jc)
    j0_w2 = _crop_2d(p6_wt["w2"], 858, 538, cw_jc, ch_jc)
    j0_w3 = _crop_2d(p6_wt["w3"], 858, 538, cw_jc, ch_jc)

    j1_w1 = _crop_2d(p5_wt["w1"], 522, 610, cw_jc, ch_jc)
    j1_w2 = _crop_2d(p5_wt["w2"], 522, 610, cw_jc, ch_jc)
    j1_w3 = _crop_2d(p5_wt["w3"], 522, 610, cw_jc, ch_jc)

    jb1 = _shared_linear_bounds(j0_w1, j1_w1, 20.0, 99.6)
    jb2 = _shared_linear_bounds(j0_w2, j1_w2, 20.0, 99.5)
    jb3 = _shared_linear_bounds(j0_w3, j1_w3, 20.0, 99.5)

    def _compose_jc1(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> np.ndarray:
        # Standard physical fluorophore RGB (100% untouched): Hoechst / JC-1 Red / JC-1 Green
        d = _norm_linear(c1, *jb1)
        jr = _norm_linear(c2, *jb2)
        jg = _norm_linear(c3, *jb3)
        rgb = np.full((ch_jc, cw_jc, 3), 0.04, dtype=np.float32)
        rgb[..., 0] += 0.16 * d + 0.86 * jr + 0.08 * jg
        rgb[..., 1] += 0.30 * d + 0.25 * jr + 0.76 * jg
        rgb[..., 2] += 0.68 * d + 0.16 * jr + 0.50 * jg
        return np.clip(rgb, 0.0, 0.94)

    return {
        "p34_wt": _compose_p34(wt_w1, wt_w2, wt_w3),
        "p34_rq": _compose_p34(rq_w1, rq_w2, rq_w3),
        "jc1_base": _compose_jc1(j0_w1, j0_w2, j0_w3),
        "jc1_cccp": _compose_jc1(j1_w1, j1_w2, j1_w3),
    }


def _add_scale_bar(ax: plt.Axes, img_w_px: int, img_h_px: int, bar_um: float = 50.0, show_label: bool = True) -> None:
    bar_px = bar_um / UM_PER_PX
    x1 = img_w_px - 10.0
    x0 = x1 - bar_px
    y0 = img_h_px - 11.0
    ax.plot([x0, x1], [y0, y0], color="white", lw=1.8, solid_capstyle="butt", zorder=10)
    if show_label:
        ax.text(
            0.5 * (x0 + x1), y0 - 5.0, f"{int(bar_um)} $\\mu$m",
            fontsize=7.5, color="white", fontweight="bold",
            ha="center", va="bottom",
            bbox=dict(facecolor="#0B0F17", edgecolor="none", alpha=0.55, pad=0.6),
            zorder=11,
        )


def _style_microscopy_ax(ax: plt.Axes, img: np.ndarray, tag: str) -> None:
    ax.imshow(img, interpolation="bilinear", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.55)
    ax.text(
        6.0, 7.0, tag,
        fontsize=7.5, color="white", fontweight="bold",
        ha="left", va="top",
        bbox=dict(facecolor="#0B0F17", edgecolor="none", alpha=0.62, pad=1.0),
        zorder=11,
    )


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)

    rep = json.loads((DATA_DIR / "endogenous_ipsc_gate41_and_cccp_report.json").read_text())
    dr = pd.read_parquet(DATA_DIR / "phase4_drug_screen_pareto.parquet")
    df_p6 = pd.read_parquet(RAW16_DIR / "20250605_P6_JC1.parquet", columns=["genotype", "jc1_log_rg"])
    df_p5 = pd.read_parquet(RAW16_DIR / "20250605_P5_JC1_CCCP.parquet", columns=["genotype", "jc1_log_rg"])
    crops = _load_real_microscopy_crops()

    m1 = rep["module1_multiplate_10plate_audit"]
    m2 = rep["module2_gate_4_1_density_stability"]
    m3 = rep["module3_tier1_single_cell_ipsc_transport"]
    m4 = rep["module4_wetlab_cccp_positive_control"]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)

    # =========================================================================
    # PANEL a: Real Density-Matched P34 Microscopy + 10-Plate Causal Dumbbell Forest
    # =========================================================================
    add_panel_tag(fig, 0.08, 6.13, "a")

    ax_m1 = fig.add_axes([1.26 / FIG_W, 5.26 / FIG_H, 1.08 / FIG_W, 0.81 / FIG_H])
    ax_m2 = fig.add_axes([2.44 / FIG_W, 5.26 / FIG_H, 1.08 / FIG_W, 0.81 / FIG_H])
    _style_microscopy_ax(ax_m1, crops["p34_wt"], "WT (P34)")
    _style_microscopy_ax(ax_m2, crops["p34_rq"], "R693Q (P34)")
    _add_scale_bar(ax_m2, crops["p34_rq"].shape[1], crops["p34_rq"].shape[0], bar_um=50.0, show_label=True)

    # Physical fluorophore channel key matching untouched microscopy pseudo-color RGB
    ax_key = fig.add_axes([0.16 / FIG_W, 5.20 / FIG_H, 1.04 / FIG_W, 0.72 / FIG_H])
    ax_key.set_xlim(0.0, 1.0)
    ax_key.set_ylim(0.0, 1.0)
    ax_key.axis("off")
    ax_key.text(0.02, 0.96, "P34 matched", fontsize=7.5, fontweight="bold", color=INK, ha="left", va="top")
    ax_key.text(0.02, 0.74, "16-bit linear", fontsize=7.5, color=TITANIUM, ha="left", va="top")
    ch_items = [
        (0.47, "#3B78C8", "Hoechst"),
        (0.27, "#14B88A", "PeriMito"),
        (0.07, "#DC443E", "PeriLyso"),
    ]
    for cy_k, ccol, clbl in ch_items:
        ax_key.scatter([0.09], [cy_k], s=22, color=ccol, edgecolor=INK, linewidths=0.45, zorder=4)
        ax_key.text(0.20, cy_k, clbl, fontsize=7.5, color=INK, ha="left", va="center")

    # 10-Plate Causal Local-Density Deconfounding Dumbbell Forest (PalC statistical colors)
    ax_a = fig.add_axes([1.26 / FIG_W, 3.60 / FIG_H, 2.26 / FIG_W, 1.54 / FIG_H])
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(INK)
    ax_a.spines["bottom"].set_color(INK)

    specs_a = [
        ("20250618_P34_MitoLyso", "PeriMito", "P34 PeriMito", False),
        ("20250605_P3_Mito", "PeriMito", "P3 PeriMito (06/05)", False),
        ("20250618_P34_MitoLyso", "PeriLyso", "P34 PeriLyso*", False),
        ("20250605_P4_Lyso", "PeriLyso", "P4 PeriLyso (06/05)", False),
        ("20250613_P21_Calcein", "CalceinAM", "P21 Calcein (2+2w)", False),
        ("20250618_P35_Caspase3", "Caspase3", "P35 Caspase-3", False),
        ("20250618_P33_EdU", "EdU", "P33 EdU", False),
        ("20250618_P34_MitoLyso", "NucArea", "P34 NucArea", True),
        ("20250618_P34_MitoLyso", "NucSol", "P34 NucSol", True),
    ]
    y_pos = np.arange(len(specs_a))[::-1]
    ax_a.axhspan(-0.55, 1.50, color=GARNET_FROST, alpha=0.88, zorder=0)
    ax_a.axhline(1.50, color=GARNET, lw=0.60, ls="--", alpha=0.72, zorder=1)
    ax_a.axvline(0.0, color=TITANIUM, lw=0.65, ls=":", zorder=1)

    for yi, (ptag, axk, lbl, is_conf) in zip(y_pos, specs_a):
        d = m1[ptag]["axes"][axk]
        u_val = float(d["unmatched_softmad"]["delta_med"])
        o_val = float(d["overlap_local8d_softmad"]["delta_med"])
        o_lo = float(d["overlap_local8d_softmad"]["ci95_lo"])
        o_hi = float(d["overlap_local8d_softmad"]["ci95_hi"])

        capped = u_val > 2.16
        u_plot = 2.16 if capped else u_val
        col = GARNET if is_conf else (STEEL if o_val > 0 else NAVY)

        ax_a.plot([u_plot, o_val], [yi, yi], color="#94A3B8", lw=0.95, ls="--" if capped else "-", zorder=2)
        ax_a.scatter([u_plot], [yi], s=21, facecolors="white", edgecolors=TITANIUM, linewidths=0.90, zorder=3)
        ax_a.plot([o_lo, o_hi], [yi, yi], color=col, lw=1.35, zorder=4)
        ax_a.scatter([o_val], [yi], s=27, marker="D", color=col, edgecolors="white", linewidths=0.4, zorder=5)

    p34_lyso_unm = float(m1["20250618_P34_MitoLyso"]["axes"]["PeriLyso"]["unmatched_softmad"]["delta_med"])
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([s[2] for s in specs_a], fontsize=7.5)
    ax_a.set_xlim(-1.05, 2.34)
    ax_a.set_ylim(-0.65, len(specs_a) - 0.35)
    ax_a.set_xlabel(r"$\Delta$Median (R693Q $-$ WT, Soft-MAD SD)")
    ax_a.text(2.28, y_pos[2] + 0.20, rf"$\rightarrow {p34_lyso_unm:+.3f}$", fontsize=7.5, color=TITANIUM, ha="right", va="bottom")
    ax_a.text(2.24, 0.48, "Crowding\nartifact", fontsize=7.5, color=GARNET, ha="right", va="center", fontweight="bold")
    ax_a.scatter([0.74], [8.00], s=20, facecolors="white", edgecolors=TITANIUM, linewidths=0.90, zorder=5)
    ax_a.text(0.89, 8.00, "Unmatched", fontsize=7.5, color=INK, va="center")
    ax_a.scatter([0.74], [7.15], s=22, marker="D", color=STEEL, zorder=5)
    ax_a.text(0.89, 7.15, "OW matched", fontsize=7.5, color=INK, va="center")

    # =========================================================================
    # PANEL b: Gate 4.1 Identity-Diagonal Rank-Shift Contour Scatter (PalC)
    # =========================================================================
    add_panel_tag(fig, 3.68, 6.13, "b")
    ax_b = fig.add_axes([4.26 / FIG_W, 3.60 / FIG_H, 2.24 / FIG_W, 2.46 / FIG_H])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(INK)
    ax_b.spines["bottom"].set_color(INK)

    dr_s = dr.sort_values("rescue_frac", ascending=False).reset_index(drop=True)
    D4 = dr_s[["delta_NucArea", "delta_NucEcc", "delta_NucSol", "delta_PeriMito"]].to_numpy(dtype=np.float64)
    v_pub = np.array(m2["scenarios"]["Published_P34_DeltaMed"]["v_path_4d"], dtype=np.float64)
    v_ow = np.array(m2["scenarios"]["Raw16_P34_OverlapWeighted_SoftMAD"]["v_path_4d"], dtype=np.float64)

    def _l2_resc(v: np.ndarray) -> np.ndarray:
        vn = float(np.linalg.norm(v))
        return 1.0 - np.linalg.norm(v[None, :] + D4, axis=1) / vn

    r_pub = _l2_resc(v_pub)
    r_ow = _l2_resc(v_ow)
    safe_pub = dr_s["pass_all_guardrails"].to_numpy(dtype=bool)
    da = D4[:, 0]
    pa_ow = v_ow[0] + da
    safe_ow = (
        dr_s["pass_viability_080"].to_numpy(dtype=bool)
        & ((np.abs(pa_ow) - abs(v_ow[0])) <= 0.05)
        & (pa_ow <= max(0.10, v_ow[0] + 0.05))
        & (pa_ow >= min(-0.10, v_ow[0] - 0.05))
        & dr_s["pass_ecc_guardrail"].to_numpy(dtype=bool)
        & dr_s["pass_cad_strict"].to_numpy(dtype=bool)
    )
    both_safe = safe_pub & safe_ow
    only_pub = safe_pub & (~safe_ow)

    # PalC smooth colormap: Abyssal Cobalt (#162B4C) -> Glacier Steel (#2F557F) -> Warm Amber-Bronze (#9C6631)
    cmap_b = mcolors.LinearSegmentedColormap.from_list(
        "palc_cobalt_steel_bronze", [NAVY, STEEL, "#7389A1", "#B88248", BRONZE], N=256
    )

    ax_b.axhline(0.0, color=TITANIUM, lw=0.55, ls=":", zorder=1)
    ax_b.axvline(0.0, color=TITANIUM, lw=0.55, ls=":", zorder=1)
    ax_b.plot([-0.52, 0.56], [-0.52, 0.56], color=TITANIUM, lw=0.80, ls="--", alpha=0.85, zorder=2)
    ax_b.text(
        0.39, 0.465, r"$y=x$", fontsize=7.5, color=TITANIUM, rotation=45,
        ha="left", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.45),
        zorder=5,
    )

    ax_b.scatter(r_pub[only_pub], r_ow[only_pub], s=4.5, color=GRID, alpha=0.45, rasterized=True, zorder=2)
    sc = ax_b.scatter(
        r_pub[both_safe], r_ow[both_safe],
        c=np.clip(D4[both_safe, 3], -0.35, 0.65),
        cmap=cmap_b, vmin=-0.35, vmax=0.65,
        s=6.5, alpha=0.74, rasterized=True, zorder=3,
    )

    # Real 2D Gaussian KDE iso-density contours on the bulk both_safe distribution
    xb_k = r_pub[both_safe]
    yb_k = r_ow[both_safe]
    kde_b = gaussian_kde(np.vstack([xb_k, yb_k]))
    gx, gy = np.meshgrid(np.linspace(-0.45, 0.50, 90), np.linspace(-0.42, 0.48, 90))
    gz = kde_b(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    lvls = np.quantile(gz[gz > 1e-4], [0.55, 0.75, 0.90, 0.96])
    ax_b.contour(gx, gy, gz, levels=lvls, colors=[NAVY], linewidths=0.55, alpha=0.46, zorder=4)

    cax = fig.add_axes([6.58 / FIG_W, 3.86 / FIG_H, 0.09 / FIG_W, 1.88 / FIG_H])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    cb.ax.tick_params(labelsize=7.5, length=2, pad=1.5)
    cb.set_label(r"$\Delta$PeriMito", fontsize=7.5, labelpad=2.0)

    lead_stab = m2["lead_drug_rank_stability"]
    def _ow_rk(drug_key: str) -> int:
        return int(lead_stab[drug_key]["Raw16_P34_OverlapWeighted_SoftMAD"]["rank_among_safe"])

    names_l = dr_s["pert_iname"].astype(str).str.lower().tolist()
    annots_b = [
        ("lisofylline", f"Lisofylline (#{_ow_rk('lisofylline')})", (0.14, 0.505), "right", STEEL),
        ("deferiprone", f"Deferiprone (#{_ow_rk('deferiprone')})", (0.08, 0.405), "right", STEEL),
        ("pramipexole", f"Pramipexole (#{_ow_rk('pramipexole')})", (0.02, 0.305), "right", STEEL),
        ("seocalcitol", f"Seocalcitol (#{_ow_rk('seocalcitol')})", (-0.08, 0.205), "right", NAVY),
        ("ciclopirox", "Ciclopirox", (0.37, 0.035), "left", BRONZE),
        ("iguratimod", "Iguratimod", (0.35, -0.105), "left", BRONZE),
    ]
    for key_n, lbl, (tx, ty), ha, col in annots_b:
        if key_n in names_l:
            idx = names_l.index(key_n)
            xv, yv = float(r_pub[idx]), float(r_ow[idx])
            ax_b.scatter([xv], [yv], s=26, color=col, edgecolors="white", linewidths=0.55, zorder=6)
            ax_b.annotate(
                lbl, xy=(xv, yv), xytext=(tx, ty),
                fontsize=7.5, fontweight="bold" if col == STEEL else "normal",
                color=col, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.60, shrinkA=1, shrinkB=2),
                zorder=7,
            )

    g41_cmp = m2["gate_4_1_drug_comparisons"]["Published_P34_DeltaMed__vs__Raw16_P34_OverlapWeighted_SoftMAD"]
    rho_g41 = float(g41_cmp["all_both_safe_spearman_rho"])
    top20_g41 = int(g41_cmp["top20_overlap"])
    ax_b.set_xlim(-0.56, 0.65)
    ax_b.set_ylim(-0.50, 0.57)
    ax_b.set_xlabel("Unmatched P34 4D Rescue Fraction")
    ax_b.set_ylabel("Density-Matched P34 OW Rescue")
    ax_b.text(
        0.62, -0.46,
        rf"Gate 4.1: $\rho_{{\mathrm{{both}}}}={rho_g41:.3f}$" + f"\nTop-20 = {top20_g41}/20",
        fontsize=7.5, color=INK, ha="right", va="bottom",
    )

    # =========================================================================
    # PANEL c: 2D Tier-1 Single-Cell Safety-Efficacy Phase Portrait (PalC)
    # =========================================================================
    add_panel_tag(fig, 0.08, 3.12, "c")
    ax_c = fig.add_axes([0.62 / FIG_W, 0.54 / FIG_H, 2.74 / FIG_W, 2.46 / FIG_H])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.spines["left"].set_color(INK)
    ax_c.spines["bottom"].set_color(INK)

    p34_m = {r["name"]: r for r in m3["plates"]["20250618_P34_MitoLyso"]["local8d_caliper_matched"]["perturbations"]}
    p3_m = {r["name"]: r for r in m3["plates"]["20250605_P3_Mito"]["local8d_caliper_matched"]["perturbations"]}

    # Shaded Safety-Efficacy quadrants: Glacier-Steel Safe-Rescue vs Garnet Toxic/Overshoot
    ax_c.fill_between([0.80, 1.08], 0.0, 74.0, color=STEEL_FROST, alpha=0.76, zorder=0)
    ax_c.fill_between([-0.02, 0.80], -182.0, 0.0, color=GARNET_FROST, alpha=0.72, zorder=0)
    ax_c.axvline(0.80, color=STEEL, lw=0.80, ls="--", zorder=1)
    ax_c.axhline(0.0, color=TITANIUM, lw=0.70, ls=":", zorder=1)

    ax_c.text(0.82, 70.0, "Viable rescue", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="top", zorder=4)
    ax_c.text(0.02, -174.0, "Toxic / overshoot", fontsize=7.5, fontweight="bold", color=GARNET, ha="left", va="bottom", zorder=4)

    clad_m = 100.0 * float(p34_m["cladribine"]["member_delta_ed_4d_rel_mean"])
    clad_sd = 100.0 * float(p34_m["cladribine"]["member_delta_ed_4d_rel_sd"]) + 1e-6
    specs_c = [
        ("seocalcitol", p34_m, "Seocalcitol (Q1)", STEEL, "D", (0.71, 63.0), "right"),
        ("apalutamide", p34_m, "Apalutamide (Q1)", STEEL, "D", (0.69, 49.5), "right"),
        ("iguratimod", p34_m, "Iguratimod", NAVY, "o", (0.58, 33.0), "right"),
        ("(R)-(-)-rolipram", p34_m, "(R)-Rolipram", STEEL, "D", (1.08, -22.0), "right"),
        ("AZD7986", p34_m, "AZD7986 (test)", STEEL, "o", (0.71, -18.0), "right"),
        ("udenafil", p3_m, "Udenafil (P3)", STEEL, "o", (0.818, -56.0), "left"),
        ("DMSO_Identity", p34_m, "DMSO", TITANIUM, "s", (1.00, 14.0), "center"),
        ("ciclopirox", p34_m, "Ciclopirox\n(ATP1A1)", BRONZE, "v", (0.37, -58.0), "left"),
        ("dasatinib", p34_m, "Dasatinib", GARNET, "v", (0.17, -9.0), "left"),
        ("bortezomib", p34_m, "Bortezomib", GARNET, "v", (0.14, -104.0), "left"),
        ("cladribine", p34_m, f"Cladribine\n({clad_m:.1f}±{clad_sd:.1f}%)", BRONZE, "v", (0.54, -133.0), "right"),
    ]
    for nm, src, lbl, col, mk, (tx, ty), ha in specs_c:
        r = src[nm]
        ed_mean = 100.0 * float(r["member_delta_ed_4d_rel_mean"])
        ed_sd = 100.0 * float(r["member_delta_ed_4d_rel_sd"])
        surv = float(r["pred_survival_tier1"])

        if ed_sd > 0.5:
            lo_e = max(ed_mean - ed_sd, -172.0)
            hi_e = min(ed_mean + ed_sd, 72.0)
            ax_c.plot([surv, surv], [lo_e, hi_e], color=col, lw=0.95, alpha=0.80, zorder=3)
            ax_c.plot([surv - 0.015, surv + 0.015], [hi_e, hi_e], color=col, lw=0.85, alpha=0.80, zorder=3)
            if ed_mean - ed_sd < -172.0:
                ax_c.annotate(
                    "", xy=(surv, -179.0), xytext=(surv, -168.0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=0.95, mutation_scale=7.0),
                    zorder=4,
                )
            else:
                ax_c.plot([surv - 0.015, surv + 0.015], [lo_e, lo_e], color=col, lw=0.85, alpha=0.80, zorder=3)

        ax_c.scatter(
            [surv], [ed_mean], s=32 if mk == "D" else 28, marker=mk,
            color="white" if nm == "DMSO_Identity" else col,
            edgecolors=INK if nm == "DMSO_Identity" else "white",
            linewidths=0.95 if nm == "DMSO_Identity" else 0.50,
            zorder=6,
        )
        ap_kw = dict(arrowstyle="-", color=col, lw=0.55, alpha=0.85, shrinkA=1.0, shrinkB=2.5)
        if nm == "udenafil":
            ap_kw["relpos"] = (0.14, 1.0)
        ax_c.annotate(
            lbl, xy=(surv, ed_mean), xytext=(tx, ty),
            fontsize=7.5,
            fontweight="bold" if nm in ("seocalcitol", "apalutamide") else "normal",
            color=col if col != TITANIUM else INK,
            ha=ha, va="center", linespacing=1.04,
            arrowprops=ap_kw,
            zorder=7,
        )

    cal_c = m3["plates"]["20250618_P34_MitoLyso"]["local8d_caliper_matched"]["context_calibration_audit"]
    dm_wt = float(cal_c["wt_d_mahal_mean"])
    tau_wt = int(round(float(cal_c["wt_trust_tau_mean"])))
    rho_wt_tau0 = float(cal_c["perimito_spearman_wt_ctx_vs_pure_shared_tau0"])
    ax_c.text(
        0.02, 71.0,
        rf"$d_{{\mathrm{{Mahal}}}}={dm_wt:.2f}\rightarrow\tau={tau_wt}$"
        + "\n"
        + rf"$\rho(\mathrm{{WT}},\,\tau\!=\!0)={rho_wt_tau0:.2f}$",
        fontsize=7.5, color=NAVY, ha="left", va="top", linespacing=1.18,
    )
    ax_c.set_xlim(-0.02, 1.09)
    ax_c.set_ylim(-182.0, 75.0)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_yticks([-150, -100, -50, 0, 50])
    ax_c.set_xlabel("Tier-1 Predicted Survival Ratio")
    ax_c.set_ylabel(r"Tier-1 $\Delta$Energy Dist. (% $\pm$ SD)")

    # =========================================================================
    # PANEL d1: Real JC-1 Microscopy + 68,256-Cell Split-Violin KDE + Dot-CI Strip
    # =========================================================================
    add_panel_tag(fig, 3.48, 3.12, "d")

    # Top real 16-bit JC-1 microscopy pair (100% untouched physical fluorophore RGB!)
    ax_j1 = fig.add_axes([3.84 / FIG_W, 2.40 / FIG_H, 0.62 / FIG_W, 0.62 / FIG_H])
    ax_j2 = fig.add_axes([4.50 / FIG_W, 2.40 / FIG_H, 0.62 / FIG_W, 0.62 / FIG_H])
    _style_microscopy_ax(ax_j1, crops["jc1_base"], "Base")
    _style_microscopy_ax(ax_j2, crops["jc1_cccp"], "+CCCP")
    _add_scale_bar(ax_j2, crops["jc1_cccp"].shape[1], crops["jc1_cccp"].shape[0], bar_um=50.0, show_label=True)

    # Statistical split-violin micro-key in PalC Glacier Steel (Base) & Garnet (+CCCP)
    ax_jkey = fig.add_axes([3.80 / FIG_W, 2.23 / FIG_H, 1.36 / FIG_W, 0.14 / FIG_H])
    ax_jkey.set_xlim(0.0, 1.0)
    ax_jkey.set_ylim(0.0, 1.0)
    ax_jkey.axis("off")
    ax_jkey.scatter([0.14], [0.50], s=18, marker="s", color=STEEL, alpha=0.82, edgecolor=STEEL, lw=0.4)
    ax_jkey.text(0.20, 0.50, "Base", fontsize=7.5, color=STEEL, fontweight="bold", ha="left", va="center")
    ax_jkey.scatter([0.54], [0.50], s=18, marker="s", color=GARNET, alpha=0.82, edgecolor=GARNET, lw=0.4)
    ax_jkey.text(0.60, 0.50, "+CCCP", fontsize=7.5, color=GARNET, fontweight="bold", ha="left", va="center")

    # Middle Real 68,256-Cell Split-Violin KDE (Glacier Steel = P6 Baseline left, Garnet = P5 +CCCP right)
    ax_kde = fig.add_axes([3.84 / FIG_W, 1.28 / FIG_H, 1.28 / FIG_W, 0.92 / FIG_H])
    ax_kde.spines["top"].set_visible(False)
    ax_kde.spines["right"].set_visible(False)
    ax_kde.spines["left"].set_color(INK)
    ax_kde.spines["bottom"].set_color(INK)

    y_grid = np.linspace(-0.85, 3.25, 220)
    wl_wt = m4["wetlab_ipsc_cccp_shifts"]["WT"]["primary_softmad_shifts_unmatched_fov_equal"]
    wl_rq = m4["wetlab_ipsc_cccp_shifts"]["R693Q"]["primary_softmad_shifts_unmatched_fov_equal"]

    for xi, (geno, shift_sd) in enumerate([("WT", wl_wt["JC1_LogRG"]["delta_med"]), ("R693Q", wl_rq["JC1_LogRG"]["delta_med"])]):
        v_base = df_p6.loc[df_p6["genotype"] == geno, "jc1_log_rg"].dropna().to_numpy(dtype=np.float64)
        v_cccp = df_p5.loc[df_p5["genotype"] == geno, "jc1_log_rg"].dropna().to_numpy(dtype=np.float64)
        k_base = gaussian_kde(v_base[:: max(1, len(v_base) // 4000)])(y_grid)
        k_cccp = gaussian_kde(v_cccp[:: max(1, len(v_cccp) // 4000)])(y_grid)
        k_max = max(float(k_base.max()), float(k_cccp.max()), 1e-6)
        w_base = 0.35 * (k_base / k_max)
        w_cccp = 0.35 * (k_cccp / k_max)

        ax_kde.fill_betweenx(y_grid, xi - w_base, xi, facecolor=STEEL, alpha=0.68, edgecolor=STEEL, lw=0.65, zorder=3)
        ax_kde.fill_betweenx(y_grid, xi, xi + w_cccp, facecolor=GARNET, alpha=0.70, edgecolor=GARNET, lw=0.65, zorder=3)
        ax_kde.plot([xi, xi], [-0.82, 3.22], color="white", lw=0.75, zorder=4)

        q25_b, q50_b, q75_b = np.percentile(v_base, [25.0, 50.0, 75.0])
        q25_c, q50_c, q75_c = np.percentile(v_cccp, [25.0, 50.0, 75.0])
        ax_kde.plot([xi - 0.08, xi - 0.08], [q25_b, q75_b], color=INK, lw=1.1, zorder=5)
        ax_kde.scatter([xi - 0.08], [q50_b], s=14, color="white", edgecolor=INK, lw=0.7, zorder=6)
        ax_kde.plot([xi + 0.08, xi + 0.08], [q25_c, q75_c], color=INK, lw=1.1, zorder=5)
        ax_kde.scatter([xi + 0.08], [q50_c], s=14, color="white", edgecolor=INK, lw=0.7, zorder=6)

        ax_kde.text(
            xi, 3.28, f"{shift_sd:+.2f} SD",
            fontsize=7.5, fontweight="bold", color=GARNET, ha="center", va="bottom", zorder=7,
        )

    n_jc1_tot = int(len(df_p6) + len(df_p5))
    p_cccp = max(float(wl_wt["JC1_LogRG"]["p_boot"]), float(wl_rq["JC1_LogRG"]["p_boot"]))
    ax_kde.set_xticks([0, 1])
    ax_kde.set_xticklabels(["WT", "R693Q"], fontsize=7.5)
    ax_kde.set_xlim(-0.48, 1.48)
    ax_kde.set_ylim(-1.02, 4.78)
    ax_kde.set_yticks([0.0, 1.5, 3.0])
    ax_kde.set_ylabel(r"JC-1 $\log$(R/G)", fontsize=7.8, labelpad=1.5)
    ax_kde.text(0.50, 4.72, f"{n_jc1_tot:,} cells; $P = {p_cccp:.3f}$", fontsize=7.5, color=TITANIUM, ha="center", va="top")

    # Bottom compact secondary-axes Dot-CI Strip (Abyssal Cobalt = WT, Amber-Bronze = R693Q)
    ax_sub = fig.add_axes([4.16 / FIG_W, 0.54 / FIG_H, 0.96 / FIG_W, 0.54 / FIG_H])
    ax_sub.spines["top"].set_visible(False)
    ax_sub.spines["right"].set_visible(False)
    ax_sub.spines["left"].set_color(INK)
    ax_sub.spines["bottom"].set_color(INK)
    sec_axes = [("JC1_Red", "Red"), ("JC1_Green", "Grn"), ("NucEcc", "Ecc"), ("NucSol", "Sol")]
    ys_sec = np.arange(len(sec_axes))[::-1]
    ax_sub.axvline(0.0, color=TITANIUM, lw=0.60, ls=":", zorder=1)
    for yi, (axk, slbl) in zip(ys_sec, sec_axes):
        w_v, w_lo, w_hi = wl_wt[axk]["delta_med"], wl_wt[axk]["ci95_lo"], wl_wt[axk]["ci95_hi"]
        r_v, r_lo, r_hi = wl_rq[axk]["delta_med"], wl_rq[axk]["ci95_lo"], wl_rq[axk]["ci95_hi"]
        ax_sub.plot([w_lo, w_hi], [yi + 0.16, yi + 0.16], color=NAVY, lw=0.95, zorder=3)
        ax_sub.scatter([w_v], [yi + 0.16], s=14, color=NAVY, zorder=4)
        ax_sub.plot([r_lo, r_hi], [yi - 0.16, yi - 0.16], color=BRONZE, lw=0.95, zorder=3)
        ax_sub.scatter([r_v], [yi - 0.16], s=14, marker="D", color=BRONZE, zorder=4)
    ax_sub.scatter([-0.98], [1.10], s=12, color=NAVY, zorder=5)
    ax_sub.text(-0.85, 1.10, "WT", fontsize=7.5, color=NAVY, ha="left", va="center")
    ax_sub.scatter([-0.98], [0.15], s=12, marker="D", color=BRONZE, zorder=5)
    ax_sub.text(-0.85, 0.15, "RQ", fontsize=7.5, color=BRONZE, ha="left", va="center")
    ax_sub.set_yticks(ys_sec)
    ax_sub.set_yticklabels([x[1] for x in sec_axes], fontsize=7.5)
    ax_sub.set_xlim(-1.08, 0.72)
    ax_sub.set_xticks([-0.8, 0.0, 0.6])
    ax_sub.set_ylim(-0.55, 3.55)
    ax_sub.set_xlabel("CCCP Shift (SD)", fontsize=7.8, labelpad=1.5)

    # =========================================================================
    # PANEL d2: 7-Compound x 5-Dose Pure-Structure (Slot-0) Diverging Heatmap Matrix
    # =========================================================================
    ax_d2 = fig.add_axes([5.82 / FIG_W, 0.80 / FIG_H, 1.28 / FIG_W, 1.92 / FIG_H])

    doses = [0.1, 1.0, 5.0, 10.0, 30.0]
    dose_lbls = ["0.1", "1", "5", "10", "30"]
    cccp_curve = m4["morphoflow_pre_tier2_zero_shot_cccp_curve"]
    comps = m4["morphoflow_pre_tier2_pure_structure_comparators"]

    def _curve_vals(curve_list: list[dict]) -> list[float]:
        out = []
        for dv in doses:
            pt = [r for r in curve_list if abs(float(r["dose_uM"]) - dv) < 1e-2][0]
            out.append(float(pt["rescue_frac_vs_nlrp7"]))
        return out

    rows_d2 = [
        ("Lisofylline", _curve_vals(comps["lisofylline"]["curve"]), 1),
        ("MitoQ", _curve_vals(comps["mitoquinone"]["curve"]), 1),
        ("Deferiprone", _curve_vals(comps["deferiprone"]["curve"]), 1),
        ("CCCP* (val)", _curve_vals(cccp_curve), 1),
        ("Antimycin*", _curve_vals(comps["antimycin-A"]["curve"]), 1),
        ("Niclosam.*", _curve_vals(comps["niclosamide"]["curve"]), 1),
        ("Oligomycin", _curve_vals(comps["oligomycin-A"]["curve"]), 1),
    ]
    mat = np.array([r[1] for r in rows_d2], dtype=np.float64)

    # PalC Diverging heatmap: Restrained Garnet (#922B35) <-> Alabaster (#F8FAFC) <-> Abyssal Cobalt (#162B4C)
    cmap_div = mcolors.LinearSegmentedColormap.from_list(
        "palc_garnet_ice_cobalt", [GARNET, "#CFA0A4", ICE, "#6E90B5", NAVY], N=256
    )
    hm = ax_d2.pcolormesh(
        np.arange(len(doses) + 1),
        np.arange(len(rows_d2) + 1),
        mat[::-1, :],
        cmap=cmap_div, vmin=-0.42, vmax=0.42,
        edgecolors="white", linewidth=0.85, zorder=2,
    )

    n_rows = len(rows_d2)
    for ri, (rlbl, vals, hl_col) in enumerate(rows_d2):
        y_cell = (n_rows - 1 - ri) + 0.5
        for ci, val in enumerate(vals):
            val_disp = 0.0 if abs(val) < 0.005 else val
            if val_disp == 0.0:
                txt = "0.00"
            else:
                txt = f"{val_disp:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
            tcol = _cell_text_color(cmap_div, -0.42, 0.42, val)
            ax_d2.text(
                ci + 0.5, y_cell, txt,
                fontsize=7.5, color=tcol,
                fontweight="bold" if ci == hl_col else "normal",
                ha="center", va="center", zorder=4,
            )
        yc0 = n_rows - 1 - ri
        ax_d2.plot(
            [hl_col + 0.04, hl_col + 0.96, hl_col + 0.96, hl_col + 0.04, hl_col + 0.04],
            [yc0 + 0.05, yc0 + 0.05, yc0 + 0.95, yc0 + 0.95, yc0 + 0.05],
            color=INK, lw=1.05, zorder=5,
        )

    # Bold horizontal divider separating 3 Safe Leads (top) from 4 Mito Toxins (bottom)
    ax_d2.plot([0.0, len(doses)], [4.0, 4.0], color=INK, lw=1.15, ls="--", zorder=6)

    ax_d2.set_xticks(np.arange(len(doses)) + 0.5)
    ax_d2.set_xticklabels(dose_lbls, fontsize=7.5)
    ax_d2.set_yticks(np.arange(n_rows) + 0.5)
    ax_d2.set_yticklabels([r[0] for r in rows_d2[::-1]], fontsize=7.5)
    ax_d2.tick_params(length=0, pad=2.0)
    for sp in ax_d2.spines.values():
        sp.set_visible(False)
    ax_d2.set_xlabel(r"Slot-0 Dose ($\mu$M)", fontsize=7.8, labelpad=2.5)

    # Slim horizontal colorbar cleanly above heatmap
    cax_d2 = fig.add_axes([5.82 / FIG_W, 2.80 / FIG_H, 1.28 / FIG_W, 0.08 / FIG_H])
    cb2 = fig.colorbar(hm, cax=cax_d2, orientation="horizontal")
    cb2.set_ticks([-0.4, 0.0, 0.4])
    cb2.ax.xaxis.set_ticks_position("top")
    cb2.ax.xaxis.set_label_position("top")
    cb2.ax.tick_params(labelsize=7.5, length=2, pad=1.0)
    cb2.set_label("Slot-0 Rescue", fontsize=7.5, labelpad=2.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=450)
    plt.close(fig)
    print(f"[DONE] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
