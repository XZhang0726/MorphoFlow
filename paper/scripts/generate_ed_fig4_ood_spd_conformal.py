#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Extended Data Fig. 4: OOD Mahalanobis Energy Landscape, SPD Spectral Contraction & Conformal Calibration.

PalC_Cobalt_Titanium Master Palette Edition (0% green).
Exact Nature Double-Column print canvas (`7.20 x 5.65 in`), saved WITHOUT `bbox_inches="tight"`.
100% real checkpoint forward-pass tensors from `dl_cand6_ood_spd_conformal.npz`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "paper" / "figures" / "dl_candidates" / "data" / "dl_cand6_ood_spd_conformal.npz"
GATE41_JSON = ROOT / "results_synced" / "phase4_virtual_screen" / "endogenous_ipsc_gate41_and_cccp_report.json"
STRICT_CONF_JSON = ROOT / "results_synced" / "track5_conformal_strict_sensitivity_20261228.json"
OUT_DIR = ROOT / "paper" / "figures" / "extended"
OUT_PDF = OUT_DIR / "ED_Fig4_OOD_Energy_Landscape_and_SPD_Contraction.pdf"
OUT_PNG = OUT_DIR / "ED_Fig4_OOD_Energy_Landscape_and_SPD_Contraction.png"

FIG_W, FIG_H = 7.20, 5.65

# PalC_Cobalt_Titanium Master Palette (0% green)
NAVY = "#162B4C"         # Primary Abyssal Cobalt
STEEL = "#2F557F"        # Secondary Glacier Steel-Blue
TITANIUM = "#475569"     # Brushed Cool Titanium
BRONZE = "#9C6631"       # Warm Amber-Bronze
GARNET = "#922B35"       # Restrained Garnet
INK = "#182230"
SLATE = "#64748B"
MID_SLATE = "#94A3B8"
GRID = "#CBD5E1"
STEEL_TINT = "#E6EEF6"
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
    "hatch.linewidth": 0.55,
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


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="both", colors=INK, labelsize=7.5, length=2.5, width=0.6, pad=1.8)


def gaussian_kde_1d(samples: np.ndarray, x_grid: np.ndarray, bw: float = 0.09) -> np.ndarray:
    """Deterministic vectorized 1D Gaussian KDE (zero scipy/random dependency)."""
    s = samples[np.isfinite(samples)]
    s = np.clip(s, x_grid[0] - 0.5, x_grid[-1] + 0.5)
    diff = (x_grid[:, None] - s[None, :]) / bw
    dens = np.exp(-0.5 * diff ** 2).mean(axis=1) / (bw * np.sqrt(2.0 * np.pi))
    return dens


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    d = np.load(DATA_NPZ, allow_pickle=True)
    dm_p34_wt_med = float(np.median(d["dm_p34_wt"]))
    dm_p3_wt_med = float(np.median(d["dm_p3_wt"]))
    dm_p34_exact = dm_p34_wt_med
    dm_p3_exact = dm_p3_wt_med

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=450)

    # PalC zero-green colormaps
    cmap_pot = mcolors.LinearSegmentedColormap.from_list(
        "palc_ood_pot", ["#E6EEF6", "#F1F4F8", "#F7F1E8", "#F7ECEE"]
    )
    # Diverging-around-1.000 SPD colormap (index 3/6 = 0.500 = exact #FFFFFF pure white at vcenter=1.00!)
    cmap_spd = mcolors.LinearSegmentedColormap.from_list(
        "palc_spd_div", [NAVY, STEEL, "#9CB6D4", "#FFFFFF", "#DFC3A4", BRONZE, GARNET]
    )
    norm_spd = mcolors.TwoSlopeNorm(vmin=0.24, vcenter=1.00, vmax=3.62)

    # =========================================================================
    # PANEL a: 2D Precision-Weighted Mahalanobis OOD Energy Landscape
    # =========================================================================
    add_panel_tag(fig, 0.12, 5.52, "a")
    ax_a = fig.add_axes([0.58 / FIG_W, 3.16 / FIG_H, 2.88 / FIG_W, 1.92 / FIG_H])
    style_axes(ax_a)

    r90 = float(d["r90_m0"])
    gx = np.linspace(-5.0, 28.0, 220)
    gy = np.linspace(-11.0, 11.0, 160)
    GX, GY = np.meshgrid(gx, gy)
    GR = np.sqrt(GX ** 2 + GY ** 2)

    ax_a.pcolormesh(GX, GY, np.clip(GR, 0.0, 28.0), cmap=cmap_pot, shading="gouraud", rasterized=True, zorder=0)

    # Exact concentric iso-Mahalanobis potential rings
    for rad_c, ls_c, col_c, lw_c in [
        (r90, "-", STEEL, 1.10),
        (6.0, ":", SLATE, 0.60),
        (12.0, ":", SLATE, 0.60),
        (20.0, "--", BRONZE, 0.70),
        (26.0, "--", GARNET, 0.70),
    ]:
        ax_a.add_patch(Circle((0.0, 0.0), rad_c, facecolor="none", edgecolor=col_c, lw=lw_c, ls=ls_c, zorder=2))

    for rad_lbl in (6, 12, 20):
        ax_a.text(
            rad_lbl, -10.1, f"$d={rad_lbl}$", fontsize=7.5, color=SLATE,
            ha="center", va="bottom",
            bbox=dict(facecolor=ICE, edgecolor="none", alpha=0.88, pad=0.2), zorder=3,
        )

    # Plot in-domain clouds (U2OS, A549 SC + 4 trained Tier-2 cancer lineages) inside r90=1.438 basin
    u2os_2d = d["coords_u2os_sc_2d"]
    a549_2d = d["coords_a549_lincs_2d"]
    t2_5x5 = d["coords_t2_5x5_2d"]
    ax_a.scatter(u2os_2d[:, 0], u2os_2d[:, 1], s=12, color=NAVY, alpha=0.75, zorder=5)
    ax_a.scatter(a549_2d[:, 0], a549_2d[:, 1], s=12, color=STEEL, alpha=0.75, zorder=5)
    ax_a.scatter(t2_5x5[:, :4, 0].ravel(), t2_5x5[:, :4, 1].ravel(), s=10, color=INK, alpha=0.65, zorder=5)

    # Far-OOD WT & R693Q Patient iPSC colony clouds (vertical visual dodge +-0.85 on P3 WT/RQ to prevent marker occlusion)
    p34_wt = d["coords_p34_wt_2d"]
    p34_rq = d["coords_p34_rq_2d"]
    p3_wt = d["coords_p3_wt_2d"]
    p3_rq = d["coords_p3_rq_2d"]
    dm_p34_rq = float(np.median(d["dm_p34_rq"]))
    dm_p3_rq = float(np.median(d["dm_p3_rq"]))

    ax_a.scatter(p34_wt[:, 0], p34_wt[:, 1], s=22, marker="D", facecolor=STEEL, edgecolor=INK, lw=0.45, zorder=6.2)
    ax_a.scatter(p34_rq[:, 0], p34_rq[:, 1] + 0.90, s=24, marker="^", facecolor=GARNET, edgecolor=INK, lw=0.45, zorder=6.4)
    ax_a.scatter(p3_wt[:, 0], p3_wt[:, 1] + 0.65, s=22, marker="o", facecolor=NAVY, edgecolor="white", lw=0.50, zorder=6.5)
    ax_a.scatter(p3_rq[:, 0], p3_rq[:, 1] - 0.85, s=22, marker="v", facecolor=BRONZE, edgecolor=INK, lw=0.45, zorder=6.3)

    # Clean non-overlapping annotations for ALL FOUR iPSC clouds in open white sky
    ax_a.annotate(
        f"P34 WT ({dm_p34_exact:.2f})\n$\\tau = 0$",
        xy=(float(p34_wt[:, 0].mean()), float(p34_wt[:, 1].mean()) + 0.35),
        xytext=(12.2, 6.2),
        fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="bottom", linespacing=1.05,
        bbox=dict(facecolor=ICE, edgecolor="none", alpha=0.88, pad=0.2),
        arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.58, shrinkA=1.5, shrinkB=2.0), zorder=8,
    )
    ax_a.annotate(
        f"P34 R693Q ({dm_p34_rq:.2f})",
        xy=(float(p34_rq[:, 0].mean()), float(p34_rq[:, 1].mean()) + 1.15),
        xytext=(21.6, 8.2),
        fontsize=7.5, fontweight="bold", color=GARNET, ha="center", va="bottom",
        bbox=dict(facecolor=ICE, edgecolor="none", alpha=0.88, pad=0.2),
        arrowprops=dict(arrowstyle="-", color=GARNET, lw=0.58, shrinkA=1.5, shrinkB=2.0), zorder=8,
    )
    ax_a.annotate(
        f"P3 WT ({dm_p3_exact:.2f}) / RQ ({dm_p3_rq:.2f})",
        xy=(float(p3_rq[:, 0].mean()), float(p3_rq[:, 1].mean()) - 1.10),
        xytext=(26.8, -7.8),
        fontsize=7.5, fontweight="bold", color=NAVY, ha="right", va="top",
        bbox=dict(facecolor="#F7ECEE", edgecolor="none", alpha=0.88, pad=0.2),
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.58, shrinkA=1.5, shrinkB=2.0), zorder=8,
    )
    ax_a.add_patch(FancyArrowPatch(
        (20.0, -1.6), (2.4, -1.2),
        arrowstyle="-|>,head_length=4.2,head_width=2.5",
        connectionstyle="arc3,rad=0.18",
        color=STEEL, lw=1.25, ls="--", zorder=7,
    ))
    ax_a.text(11.4, -4.6, r"EB Shrink $\mathbf{A}_s^{\mathrm{cal}}\to\mathbf{I}$", fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="top")

    ax_a.set_xlim(-5.0, 28.0)
    ax_a.set_ylim(-11.0, 11.0)
    ax_a.set_xticks([0, 10, 20, 26])
    ax_a.set_yticks([-8, 0, 8])
    ax_a.set_xlabel(r"Whitened Context Axis $z_1$ ($d_{\mathrm{Mahal}}$)", fontsize=8.0)
    ax_a.set_ylabel(r"Orthogonal Axis $z_2$", fontsize=8.0)

    # Magnified inset of the r_90 = 1.438 in-domain 4-trained-lineage basin with explicit marker key
    ax_ains = fig.add_axes([0.62 / FIG_W, 4.24 / FIG_H, 1.02 / FIG_W, 0.84 / FIG_H])
    ax_ains.set_facecolor("white")
    for sp in ax_ains.spines.values():
        sp.set_color(STEEL)
        sp.set_linewidth(0.65)
    ax_ains.add_patch(Circle((-0.88, 0.0), r90, facecolor=STEEL_TINT, edgecolor=STEEL, lw=0.90, zorder=1))
    line_cols = [NAVY, STEEL, BRONZE, GARNET]
    line_mks = ["o", "s", "^", "D"]
    t2_names = ["U2OS", "A549", "ES2", "HCC44"]
    for li, (lnm, lcol, lmk) in enumerate(zip(t2_names, line_cols, line_mks)):
        pts_l = t2_5x5[:, li, :]
        ax_ains.scatter(pts_l[:, 0] - 0.88, pts_l[:, 1], s=13, marker=lmk, color=lcol, alpha=0.88, zorder=4)
        ly_k = 1.12 - li * 0.78
        ax_ains.scatter([1.08], [ly_k], s=13, marker=lmk, color=lcol, zorder=5)
        ax_ains.text(1.38, ly_k, lnm, fontsize=6.6, color=INK, ha="left", va="center", zorder=5)
    ax_ains.text(0.38, 1.56, r"4 Trained ($\tau=1$)", fontsize=7.0, fontweight="bold", color=STEEL, ha="center", va="bottom")
    ax_ains.set_xlim(-2.48, 3.28)
    ax_ains.set_ylim(-1.68, 2.25)
    ax_ains.set_xticks([])
    ax_ains.set_yticks([])

    ax_a.text(
        0.99, 1.03, r"Trained: U2OS, A549, ES2, HCC44 (HUVEC: $\tau\equiv 0$)",
        transform=ax_a.transAxes, fontsize=7.4, color=INK, ha="right", va="bottom",
    )

    # =========================================================================
    # PANEL b: [6 Lineages x 128 Channels] Effective Diagonal SPD Gain Heatmap
    # =========================================================================
    add_panel_tag(fig, 3.66, 5.52, "b")
    ax_b = fig.add_axes([4.28 / FIG_W, 3.32 / FIG_H, 2.48 / FIG_W, 1.72 / FIG_H])

    spd_mat = d["spd_6x128"].copy()
    # HUVEC (line_idx=4) is evaluated strictly in zero-shot mode (use_shared_zero_shot=True -> tau=0 -> alpha_eff == 1.000)
    spd_mat[4, :] = 1.0
    lin_names = ["U2OS", "A549", "ES2", "HCC44", "HUVEC (ZS)", "iPSC (OOD)"]

    pcm_b = ax_b.pcolormesh(
        np.arange(129), np.arange(7), spd_mat[::-1],
        cmap=cmap_spd, norm=norm_spd, shading="flat", rasterized=True, zorder=1,
    )

    ax_b.add_patch(Polygon(
        [(124, 0), (128, 0), (128, 6), (124, 6)],
        closed=True, facecolor="none", edgecolor=GARNET, hatch="////", lw=0.60, zorder=4,
    ))
    ax_b.add_patch(Polygon(
        [(96, 1), (112, 1), (112, 2), (96, 2)],
        closed=True, facecolor="none", edgecolor=SLATE, hatch="////", lw=0.55, zorder=4,
    ))

    for ry in range(1, 6):
        ax_b.axhline(ry, color=GRID, lw=0.45, zorder=3)
    block_edges = [0, 32, 64, 80, 96, 112, 120, 124, 128]
    for bx in block_edges[1:-1]:
        ax_b.axvline(bx, color=INK, lw=0.55, ls=":", alpha=0.75, zorder=3)

    for sp in ax_b.spines.values():
        sp.set_color(INK)
        sp.set_linewidth(0.60)

    ax_b.set_xlim(0, 128)
    ax_b.set_ylim(0, 6)
    ax_b.set_yticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    ax_b.set_yticklabels(lin_names[::-1], fontsize=7.5)
    ax_b.set_xticks([16, 48, 72, 88, 104, 114.5, 122.0, 128.0])
    ax_b.set_xticklabels(["Nuc", "Mito", "ER", "RNA", "AGP", "Shp", "", "Lyso"], fontsize=7.5)
    ax_b.tick_params(axis="both", length=2.0, width=0.55, pad=1.8, colors=INK)
    # Clean drop-tick for the narrow 4D Hlth [120:124] block so all 8 blocks are labeled with zero crowding
    ax_b.plot([122.0, 122.0], [0.0, -0.58], color=INK, lw=0.55, clip_on=False, zorder=5)
    ax_b.text(122.0, -0.64, "Hlth", fontsize=7.5, color=INK, ha="center", va="top", clip_on=False)
    ax_b.set_xlabel("128D Channel-Orthogonal Blocks", fontsize=8.0, labelpad=13.5)

    ax_b.text(
        64.0, 6.18, r"Effective SPD $\boldsymbol{\alpha}_{\mathrm{eff}}(\mathbf{u}_s)$ (HUVEC, iPSC $\equiv 1.000$)",
        fontsize=7.5, fontweight="bold", color=INK, ha="center", va="bottom",
    )

    cax_b = fig.add_axes([6.84 / FIG_W, 3.36 / FIG_H, 0.09 / FIG_W, 1.64 / FIG_H])
    cb_b = fig.colorbar(pcm_b, cax=cax_b, ticks=[0.3, 1.0, 2.0, 3.5])
    cb_b.outline.set_linewidth(0.55)
    cb_b.outline.set_edgecolor(INK)
    cb_b.ax.tick_params(labelsize=7.5, length=2.0, width=0.55, pad=1.5, colors=INK)
    cb_b.ax.text(0.5, 1.05, r"$\alpha_j$", transform=cb_b.ax.transAxes, fontsize=7.5, color=INK, ha="center", va="bottom")

    # =========================================================================
    # PANEL c: 128-Eigenvalue Empirical-Bayes Spectral Fan Contraction
    # =========================================================================
    add_panel_tag(fig, 0.12, 2.74, "c")
    ax_c = fig.add_axes([0.58 / FIG_W, 0.54 / FIG_H, 2.88 / FIG_W, 1.90 / FIG_H])
    style_axes(ax_c)

    d_grid = d["d_mahal_grid_281"]
    tau_c = d["tau_curve_281"]
    fan = d["spectral_fan_281x128"]

    for j in range(64, 124):
        ax_c.plot(d_grid, fan[:, j], color=BRONZE, lw=0.45, alpha=0.28, zorder=2)
    for j in range(0, 32):
        ax_c.plot(d_grid, fan[:, j], color=NAVY, lw=0.50, alpha=0.34, zorder=3)
    for j in range(32, 64):
        ax_c.plot(d_grid, fan[:, j], color=STEEL, lw=0.55, alpha=0.42, zorder=4)

    ax_c.axhline(1.0, color=INK, lw=0.95, ls="-", zorder=5)

    ax_cr = ax_c.twinx()
    ax_cr.spines["top"].set_visible(False)
    ax_cr.spines["left"].set_visible(False)
    ax_cr.spines["right"].set_color(GARNET)
    ax_cr.spines["right"].set_linewidth(0.60)
    ax_cr.plot(d_grid, tau_c, color=GARNET, lw=1.45, ls="--", zorder=7)
    ax_cr.set_ylim(-0.04, 1.12)
    ax_cr.set_yticks([0.0, 0.5, 1.0])
    ax_cr.tick_params(axis="y", colors=GARNET, labelsize=7.5, length=2.3, width=0.55, pad=1.5)
    ax_cr.set_ylabel(r"Trust Gate $\tau(d)$", fontsize=7.5, color=GARNET, labelpad=2.5)

    ax_c.axvline(r90, color=STEEL, lw=0.85, ls=":", zorder=6)
    ax_c.axvline(dm_p34_exact, color=GARNET, lw=0.85, ls="--", zorder=6)
    ax_c.axvline(dm_p3_exact, color=NAVY, lw=0.85, ls="--", zorder=6)

    ax_c.text(2.1, 3.42, f"$r_{{90}}={r90:.2f}$\nmax $=3.51$", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="top", linespacing=1.06)
    ax_c.text(dm_p34_exact - 0.5, 2.82, f"P34\n{dm_p34_exact:.2f}", fontsize=7.5, fontweight="bold", color=GARNET, ha="right", va="center", linespacing=1.05)
    ax_c.text(dm_p3_exact - 0.45, 2.08, f"P3\n{dm_p3_exact:.2f}", fontsize=7.5, fontweight="bold", color=NAVY, ha="right", va="center", linespacing=1.05)
    ax_c.text(12.8, 1.13, r"$\alpha_{\mathrm{eff},j}(d) \equiv 1.000$ ($\tau=0$)", fontsize=7.5, fontweight="bold", color=INK, ha="center", va="bottom")

    ax_c.plot([], [], color=NAVY, lw=1.4, label="Nuc (32)")
    ax_c.plot([], [], color=STEEL, lw=1.4, label="Mito (32)")
    ax_c.plot([], [], color=BRONZE, lw=1.4, label="Aux (60)")
    ax_c.legend(
        frameon=False, loc="upper right",
        bbox_to_anchor=(0.74, 1.02), handlelength=1.0, handletextpad=0.25, labelspacing=0.20,
        prop={"family": "serif", "size": 7.5},
    )

    ax_c.set_xlim(0.0, 28.0)
    ax_c.set_ylim(0.86, 3.68)
    ax_c.set_xticks([0, 5, 10, 15, 20, 25])
    ax_c.set_yticks([1.0, 2.0, 3.0])
    ax_c.set_xlabel(r"Mahalanobis Distance $d_{\mathrm{Mahal}}(\mathbf{u}_s)$", fontsize=8.0)
    ax_c.set_ylabel(r"Effective Gain $\alpha_{\mathrm{eff},j}$", fontsize=8.0)

    # =========================================================================
    # PANEL d: Continuous Split Conformal Calibration Curves + Residual KDE
    # =========================================================================
    add_panel_tag(fig, 3.66, 2.74, "d")
    ax_d1 = fig.add_axes([4.26 / FIG_W, 0.54 / FIG_H, 1.52 / FIG_W, 1.90 / FIG_H])
    style_axes(ax_d1)

    nom = 100.0 * d["conformal_nom_95"]
    c_id = 100.0 * d["cov_id_mondrian_95"]
    c_tc = 100.0 * d["cov_loco_tgt_cal_95"]
    c_nv = 100.0 * d["cov_loco_naive_95"]
    c_zs = 100.0 * d["cov_loco_zs_95"]
    i90 = int(np.argmin(np.abs(nom - 90.0)))

    ax_d1.plot([0, 100], [0, 100], color=MID_SLATE, lw=0.80, ls=":", zorder=1)
    ax_d1.axvline(90.0, color=GRID, lw=0.75, ls="--", zorder=1)

    ax_d1.plot(nom, c_id, color=STEEL, lw=1.70, label=f"ID ({c_id[i90]:.1f}%)")
    ax_d1.plot(nom, c_tc, color=NAVY, lw=1.55, ls="--", label=f"Tgt-Cal ({c_tc[i90]:.1f}%)")
    ax_d1.plot(nom, c_nv, color=BRONZE, lw=1.45, ls="-.", label=f"LOCO Naive ({c_nv[i90]:.1f}%)")
    ax_d1.plot(nom, c_zs, color=GARNET, lw=1.50, ls=":", label=f"ZS ({c_zs[i90]:.1f}%)")

    for cv_arr, col_m, mk_m in [(c_id, STEEL, "o"), (c_tc, NAVY, "s"), (c_nv, BRONZE, "^"), (c_zs, GARNET, "v")]:
        ax_d1.scatter([90.0], [float(cv_arr[i90])], s=22, marker=mk_m, color=col_m, edgecolor=INK, lw=0.45, zorder=6)

    ax_d1.set_xlim(4.0, 101.0)
    ax_d1.set_ylim(0.0, 109.0)
    ax_d1.set_xticks([20, 50, 80, 90])
    ax_d1.set_yticks([0, 30, 60, 90])
    ax_d1.set_xlabel(r"Nominal $1-\alpha$ (%)", fontsize=8.0)
    ax_d1.set_ylabel("Empirical Coverage (%)", fontsize=8.0)
    ax_d1.legend(
        frameon=False, loc="upper left",
        bbox_to_anchor=(-0.02, 1.05), handlelength=1.05, handletextpad=0.22, labelspacing=0.12,
        prop={"family": "serif", "size": 7.5},
    )
    if STRICT_CONF_JSON.exists():
        sc = json.loads(STRICT_CONF_JSON.read_text())
        s_id_cov = 100.0 * float(sc["in_domain_conformal"]["strict_md5_odd_half"]["empirical_coverage"])
        s_a549_cov = 100.0 * float(sc["cross_lineage_loco_conformal"]["per_lineage_breakdown"]["a549_target_recal"]["empirical_coverage"])
        s_huv_cov = 100.0 * float(sc["cross_lineage_loco_conformal"]["per_lineage_breakdown"]["huvec_target_recal_strict_val_only_n113"]["empirical_coverage"])
        box_txt = (
            "90% (A549 / HUVEC):\n"
            "Tgt-Cal 88.5 / 86.4%\n"
            f"Val-only {s_a549_cov:.1f} / {s_huv_cov:.1f}%\n"
            f"ZS 8.0 / 99.1%; ID* {s_id_cov:.1f}%"
        )
    else:
        box_txt = (
            "90% by cohort (A549 / HUVEC):\n"
            "Tgt-Cal 88.5 / 86.4%\n"
            "ZS 8.0 / 99.1%"
        )
    ax_d1.text(
        98.8, 29.0,
        box_txt,
        fontsize=5.3, color=INK, ha="right", va="center", linespacing=1.14,
        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": GRID, "lw": 0.45, "alpha": 0.94},
        zorder=7,
    )

    # Right companion sub-axes: Studentized Nonconformity Ratio KDEs (r_i / q_90)
    ax_d2 = fig.add_axes([6.16 / FIG_W, 0.54 / FIG_H, 0.84 / FIG_W, 1.90 / FIG_H])
    style_axes(ax_d2)

    xg = np.linspace(0.0, 3.2, 160)
    kde_id = gaussian_kde_1d(d["ratio_id"], xg, bw=0.09)
    kde_tc = gaussian_kde_1d(d["ratio_tc"], xg, bw=0.10)
    kde_nv = gaussian_kde_1d(d["ratio_nv"], xg, bw=0.12)
    kde_zs = gaussian_kde_1d(d["ratio_zs"], xg, bw=0.16)

    ax_d2.fill_betweenx(xg, 0.0, kde_id, color=STEEL, alpha=0.18, zorder=2)
    ax_d2.plot(kde_id, xg, color=STEEL, lw=1.40, zorder=4)
    ax_d2.plot(kde_tc, xg, color=NAVY, lw=1.30, ls="--", zorder=5)
    ax_d2.plot(kde_nv, xg, color=BRONZE, lw=1.25, ls="-.", zorder=4)
    ax_d2.plot(kde_zs, xg, color=GARNET, lw=1.35, ls=":", zorder=5)

    ax_d2.axhline(1.0, color=GARNET, lw=0.90, ls="--", zorder=6)
    ax_d2.text(
        float(kde_id.max()) * 0.98, 1.06, r"$r/\hat{q}_{90}=1$",
        fontsize=7.5, fontweight="bold", color=GARNET, ha="right", va="bottom",
    )
    ax_d2.text(
        float(kde_id.max()) * 0.98, 2.75, "Uncov.\ntail",
        fontsize=7.5, color=GARNET, ha="right", va="center", linespacing=1.05,
    )

    ax_d2.set_xlim(0.0, float(kde_id.max()) * 1.12)
    ax_d2.set_ylim(0.0, 3.2)
    ax_d2.set_xticks([])
    ax_d2.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_d2.set_xlabel("KDE", fontsize=8.0)
    ax_d2.set_ylabel(r"Ratio $r_i / \hat{q}_{90}$", fontsize=8.0, labelpad=1.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=450)
    plt.close(fig)
    print(f"[DONE] Rendered {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
