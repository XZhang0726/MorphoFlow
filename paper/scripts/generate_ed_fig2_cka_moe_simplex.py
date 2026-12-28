#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Extended Data Fig. 2: Cross-Foundation Layerwise CKA, Barycentric MoE Simplices, & Organelle Jacobians.

PalC_Cobalt_Titanium Master Palette Edition (0% green).
Nature Double-Column physical print width (`7.20 x 5.65 in`), saved without `bbox_inches="tight"`.
100% real checkpoint activations & counterfactual Jacobians from `dl_cand4_cka_moe_simplex.npz`.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "paper" / "figures" / "dl_candidates" / "data" / "dl_cand4_cka_moe_simplex.npz"
OUT_DIR = ROOT / "paper" / "figures" / "extended"
OUT_PDF = OUT_DIR / "ED_Fig2_Cross_Foundation_CKA_and_MoE_Simplices.pdf"
OUT_PNG = OUT_DIR / "ED_Fig2_Cross_Foundation_CKA_and_MoE_Simplices.png"

FIG_W, FIG_H = 7.20, 5.65

# PalC_Cobalt_Titanium Master Palette (0% green)
NAVY = "#162B4C"         # Primary Abyssal Cobalt
STEEL = "#2F557F"        # Secondary Glacier Steel-Blue
LIGHT_STEEL = "#5B84B1"  # Light Glacier Steel
TITANIUM = "#475569"     # Brushed Cool Titanium
BRONZE = "#9C6631"       # Warm Amber-Bronze
GARNET = "#922B35"       # Restrained Garnet
INK = "#182230"
SLATE = "#64748B"
GRID = "#CBD5E1"
GARNET_TINT = "#F7ECEE"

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

CMAP_CKA = mcolors.LinearSegmentedColormap.from_list(
    "palc_cka",
    ["#F8FAFC", "#DCE6F2", "#4A749E", NAVY],
)
CMAP_SIMPLEX = mcolors.LinearSegmentedColormap.from_list(
    "palc_simplex",
    ["#FFFFFF", "#DCE6F2", "#4A749E", NAVY],
)
CMAP_JACOBIAN = mcolors.LinearSegmentedColormap.from_list(
    "palc_jac",
    ["#F8FAFC", "#DCE6F2", "#4A749E", NAVY],
)


def add_panel_tag(fig: plt.Figure, x_in: float, y_in: float, tag: str) -> None:
    """Bold Arial panel tag (strictly the ONLY sans-serif text in the figure)."""
    fig.text(
        x_in / FIG_W,
        y_in / FIG_H,
        tag,
        ha="left",
        va="top",
        fontsize=11.0,
        fontweight="bold",
        fontfamily="sans-serif",
        color="#111827",
    )


def bary_to_xy(w: np.ndarray, cx: float, cy: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Map [..., 3] weights (S0 bottom-left, S1 bottom-right, S2 top) to equilateral 2D coordinates."""
    h = scale * (math.sqrt(3.0) / 2.0)
    w0, w1, w2 = w[..., 0], w[..., 1], w[..., 2]
    x = cx + scale * (-0.5 * w0 + 0.5 * w1)
    y = cy + h * w2
    return x, y


def draw_poly_rect(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    fc: str = "none",
    ec: str = INK,
    lw: float = 0.65,
    ls: str = "-",
    hatch: str | None = None,
    alpha: float = 1.0,
    zorder: float = 4.0,
) -> None:
    verts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    p = Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, alpha=alpha, zorder=zorder)
    if hatch is not None:
        p.set_hatch(hatch)
    ax.add_patch(p)


def ternary_hist_grid(
    pts_w: np.ndarray, cx: float, cy: float, scale: float, n_grid: int = 56
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic smooth 2D Gaussian-kernel density over equilateral simplex interior."""
    h = scale * (math.sqrt(3.0) / 2.0)
    px, py = bary_to_xy(pts_w, cx, cy, scale)
    gx = np.linspace(cx - 0.5 * scale, cx + 0.5 * scale, n_grid)
    gy = np.linspace(cy, cy + h, n_grid)
    XX, YY = np.meshgrid(gx, gy)

    w2 = (YY - cy) / max(h, 1e-8)
    dx = (XX - cx) / max(scale, 1e-8)
    w1 = dx + 0.5 * (1.0 - w2)
    w0 = 1.0 - w1 - w2
    inside = (w0 >= -0.01) & (w1 >= -0.01) & (w2 >= -0.01)

    bw2 = (0.075 * scale) ** 2
    diff_x = XX.ravel()[:, None] - px[None, :]
    diff_y = YY.ravel()[:, None] - py[None, :]
    dens = np.exp(-0.5 * (diff_x * diff_x + diff_y * diff_y) / bw2).mean(axis=1).reshape(n_grid, n_grid)
    dens = dens / max(float(dens[inside].max()), 1e-8)
    Z = np.where(inside, dens, np.nan)
    return XX, YY, Z


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_NPZ)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=450)

    # =========================================================================
    # PANEL a: 11x11 Layerwise CKA Matrix + Depthwise OpenPhenom Convergence
    # =========================================================================
    add_panel_tag(fig, 0.12, 5.53, "a")

    ax_a1 = fig.add_axes([0.66 / FIG_W, 3.16 / FIG_H, 1.82 / FIG_W, 1.82 / FIG_H])
    cka_te = d["cka11_test"]
    short_lbls = [
        "S0 Seq",
        "S1 Net",
        "S2 Dep",
        "Router",
        "DiT L1",
        "DiT L2",
        "DiT L3",
        "DiT L4",
        "Viab.",
        "Pred.",
        "OpenPh.",
    ]
    im_a1 = ax_a1.imshow(cka_te, cmap=CMAP_CKA, vmin=0.18, vmax=1.00, origin="upper", aspect="equal")

    for sep in (2.5, 9.5):
        ax_a1.axhline(sep, color="white", lw=1.15, zorder=5)
        ax_a1.axvline(sep, color="white", lw=1.15, zorder=5)
    draw_poly_rect(ax_a1, 9.5, -0.5, 1.0, 10.0, ec=BRONZE, lw=0.95, ls="--", zorder=6)

    ax_a1.set_xticks(np.arange(11))
    ax_a1.set_yticks(np.arange(11))
    ax_a1.set_xticklabels(short_lbls, rotation=48, ha="right", fontsize=7.5)
    ax_a1.set_yticklabels(short_lbls, fontsize=7.5)
    ax_a1.get_xticklabels()[-1].set_color(BRONZE)
    ax_a1.get_xticklabels()[-1].set_fontweight("bold")
    ax_a1.get_yticklabels()[-1].set_color(BRONZE)
    ax_a1.get_yticklabels()[-1].set_fontweight("bold")
    ax_a1.tick_params(length=2.0, pad=1.8)

    # Colorbar with ticks BELOW bar and label ABOVE bar -> 0 overlap!
    cax_a1 = fig.add_axes([0.75 / FIG_W, 5.23 / FIG_H, 1.64 / FIG_W, 0.075 / FIG_H])
    cb_a1 = fig.colorbar(im_a1, cax=cax_a1, orientation="horizontal", ticks=[0.2, 0.6, 1.0])
    cb_a1.outline.set_linewidth(0.55)
    cb_a1.outline.set_edgecolor(SLATE)
    cax_a1.xaxis.set_ticks_position("bottom")
    cax_a1.tick_params(labelsize=7.5, length=2.0, pad=1.2)
    fig.text(1.57 / FIG_W, 5.34 / FIG_H, "Linear CKA ($n=110$ unseen)", fontsize=7.5, ha="center", va="bottom", color=INK)

    # Sub-axes a2: Depthwise OpenPhenom Alignment Curve
    ax_a2 = fig.add_axes([3.12 / FIG_W, 3.16 / FIG_H, 1.28 / FIG_W, 1.82 / FIG_H])
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_visible(False)
    ax_a2.spines["left"].set_color(SLATE)
    ax_a2.spines["bottom"].set_color(SLATE)

    xs_d = np.arange(7, dtype=float)
    ens_te = d["ens_depth_te"]
    ens_all = d["ens_depth_all"]
    sd_te = d["mem_cka_te"].std(axis=0, ddof=1)
    sd_all = d["mem_cka_all"].std(axis=0, ddof=1)

    ax_a2.axvline(0.5, color=GRID, lw=0.75, ls="--", zorder=1)
    ax_a2.fill_between(xs_d, ens_te - sd_te, ens_te + sd_te, color=STEEL, alpha=0.18, edgecolor="none", zorder=2)
    ax_a2.plot(xs_d, ens_te, color=STEEL, lw=1.45, zorder=5)
    ax_a2.scatter(xs_d, ens_te, s=22, marker="D", facecolor=STEEL, edgecolor="white", linewidths=0.45, zorder=6)

    ax_a2.fill_between(xs_d, ens_all - sd_all, ens_all + sd_all, color=NAVY, alpha=0.13, edgecolor="none", zorder=2)
    ax_a2.plot(xs_d, ens_all, color=NAVY, lw=1.20, ls="--", zorder=4)
    ax_a2.scatter(xs_d, ens_all, s=18, marker="o", facecolor="white", edgecolor=NAVY, linewidths=0.85, zorder=5)

    ax_a2.text(6.05, ens_te[-1] + 0.022, f"{ens_te[-1]:.2f}\n(+88%)", fontsize=7.5, fontweight="bold", color=STEEL, ha="right", va="bottom", linespacing=0.95)
    ax_a2.text(6.05, ens_all[-1] - 0.032, f"{ens_all[-1]:.2f} (3.4$\\times$)", fontsize=7.5, color=NAVY, ha="right", va="top")
    ax_a2.text(0.12, 0.625, "Test ($n=110$)", fontsize=7.5, color=STEEL, fontweight="bold", ha="left", va="top")
    ax_a2.text(0.12, 0.570, "All ($n=733$)", fontsize=7.5, color=NAVY, ha="left", va="top")

    ax_a2.set_xticks(xs_d)
    ax_a2.set_xticklabels(["Prior", "Rtr", "L1", "L2", "L3", "L4", "Pred"], rotation=42, ha="right", fontsize=7.5)
    ax_a2.set_ylim(0.10, 0.645)
    ax_a2.set_xlim(-0.35, 6.35)
    ax_a2.set_yticks([0.15, 0.30, 0.45, 0.60])
    ax_a2.set_ylabel("CKA to OpenPhenom", fontsize=8.0, labelpad=2.5)

    # =========================================================================
    # PANEL b: Three Barycentric 2-Simplices (Nuc, Mito, Aux) + Air-Gap S3 = 0
    # =========================================================================
    add_panel_tag(fig, 4.54, 5.53, "b")
    ax_b = fig.add_axes([4.54 / FIG_W, 2.86 / FIG_H, 2.54 / FIG_W, 2.66 / FIG_H])
    ax_b.set_xlim(0.0, 2.54)
    ax_b.set_ylim(-0.08, 2.58)
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    pts_g = d["simplex_pts_genes"]
    pts_d = d["simplex_pts_drugs"]
    c_gates = d["centroid_gates"]

    tri_scale = 0.88
    simplex_layout = [
        (0, "Nuc $[0{:}31]$", 0.61, 1.54),
        (1, "Mito $[32{:}63]$", 1.93, 1.54),
        (2, "Aux $[64{:}119]$", 1.27, 0.40),
    ]

    centroid_styles = [
        (0, "Proteasome", "D", GARNET, 28),
        (4, "Ribosome", "s", BRONZE, 25),
        (1, "Topo.", "^", NAVY, 28),
        (5, "Mitophagy", "v", STEEL, 26),
        (2, "GPCR", "o", LIGHT_STEEL, 24),
        (6, "C1=S0", "P", INK, 28),
    ]

    for c_idx, c_title, cx, cy in simplex_layout:
        all_w = np.vstack([pts_g[:, c_idx, :], pts_d[:, c_idx, :]])
        XX, YY, ZZ = ternary_hist_grid(all_w, cx, cy, tri_scale, n_grid=54)
        ax_b.pcolormesh(XX, YY, ZZ, cmap=CMAP_SIMPLEX, vmin=0.0, vmax=1.0, shading="auto", rasterized=True, zorder=1)

        gx_p, gy_p = bary_to_xy(all_w[::4], cx, cy, tri_scale)
        ax_b.scatter(gx_p, gy_p, s=2.0, color=NAVY, alpha=0.14, linewidths=0, rasterized=True, zorder=2)

        v0x, v0y = bary_to_xy(np.array([1.0, 0.0, 0.0]), cx, cy, tri_scale)
        v1x, v1y = bary_to_xy(np.array([0.0, 1.0, 0.0]), cx, cy, tri_scale)
        v2x, v2y = bary_to_xy(np.array([0.0, 0.0, 1.0]), cx, cy, tri_scale)
        ax_b.add_patch(Polygon([(v0x, v0y), (v1x, v1y), (v2x, v2y)], closed=True, facecolor="none", edgecolor=INK, lw=0.80, zorder=4))

        ux, uy = bary_to_xy(np.array([1 / 3, 1 / 3, 1 / 3]), cx, cy, tri_scale)
        for vx_i, vy_i in ((v0x, v0y), (v1x, v1y), (v2x, v2y)):
            ax_b.plot([ux, vx_i], [uy, vy_i], color=SLATE, lw=0.45, ls=":", alpha=0.65, zorder=3)

        for ci_s, _, mk, col_c, sz_c in centroid_styles:
            wx_c, wy_c = bary_to_xy(c_gates[ci_s, c_idx, :], cx, cy, tri_scale)
            ax_b.scatter([wx_c], [wy_c], s=sz_c, marker=mk, facecolor=col_c, edgecolor="white", linewidths=0.55, zorder=6)

        ax_b.text(v2x, v2y + 0.03, "S2 Dep", fontsize=7.5, ha="center", va="bottom", color=TITANIUM)
        ax_b.text(v0x - 0.048, v0y - 0.025, "S0", fontsize=7.5, ha="right", va="top", color=NAVY, fontweight="bold")
        ax_b.text(v1x + 0.048, v1y - 0.025, "S1", fontsize=7.5, ha="left", va="top", color=STEEL, fontweight="bold")
        ax_b.text(cx, cy - 0.11, c_title, fontsize=7.5, fontweight="bold", ha="center", va="top", color=INK)

    leg_left = centroid_styles[:3]
    leg_right = centroid_styles[3:]
    for li, (_, slbl, mk, col_c, _) in enumerate(leg_left):
        ly = 0.92 - li * 0.21
        ax_b.scatter([0.07], [ly], s=22, marker=mk, facecolor=col_c, edgecolor="white", linewidths=0.45, zorder=7)
        ax_b.text(0.16, ly, slbl, fontsize=7.5, color=INK, ha="left", va="center")
    for ri, (_, slbl, mk, col_c, _) in enumerate(leg_right):
        ry = 0.92 - ri * 0.21
        ax_b.scatter([1.90], [ry], s=22, marker=mk, facecolor=col_c, edgecolor="white", linewidths=0.45, zorder=7)
        ax_b.text(1.99, ry, slbl, fontsize=7.5, color=INK, ha="left", va="center")

    ax_b.text(1.27, -0.05, "Air-Gap: $S_3$ (L1000) $\\equiv 0.000$", fontsize=7.5, color=GARNET, fontweight="bold", ha="center", va="bottom")

    # =========================================================================
    # PANEL c: [6 Physical Organelles + Lyso x 3 Slots + S3] Counterfactual Jacobian
    # =========================================================================
    add_panel_tag(fig, 0.12, 2.72, "c")
    ax_c = fig.add_axes([1.02 / FIG_W, 0.44 / FIG_H, 2.16 / FIG_W, 1.88 / FIG_H])

    jac_rms = d["jac_rms"]
    jac_share = d["jac_share"]
    org_lbls = [str(x) for x in d["org_names"]] + ["Lyso [124:127]"]

    grid_7x4 = np.full((7, 4), np.nan, dtype=np.float32)
    grid_7x4[:6, :3] = jac_rms
    im_c = ax_c.imshow(grid_7x4, cmap=CMAP_JACOBIAN, vmin=0.012, vmax=0.072, aspect="auto")

    for r in range(6):
        for c in range(3):
            val_sh = jac_share[r, c] * 100.0
            val_rm = jac_rms[r, c]
            txt_col = "white" if val_rm > 0.045 else INK
            ax_c.text(
                c,
                r,
                f"{val_sh:.0f}%\n({val_rm:.3f})",
                ha="center",
                va="center",
                fontsize=7.5,
                color=txt_col,
                linespacing=0.95,
                zorder=5,
            )

    draw_poly_rect(ax_c, 2.5, -0.5, 1.0, 7.0, fc=GARNET_TINT, ec=GARNET, lw=0.75, hatch="////", zorder=4)
    draw_poly_rect(ax_c, -0.5, 5.5, 3.0, 1.0, fc=GARNET_TINT, ec=GARNET, lw=0.75, hatch="\\\\\\\\", zorder=4)
    ax_c.text(
        3.0, 2.5, "$w_{c,3}\\equiv 0$\nAir-Gap",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=GARNET, rotation=90, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0),
    )
    ax_c.text(
        1.0, 6.0, "Unobserved ($\\mathrm{NaN}$)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=GARNET, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.9),
    )

    ax_c.set_xticks(np.arange(4))
    ax_c.set_yticks(np.arange(7))
    ax_c.set_xticklabels(["S0\nSeq/Chem", "S1\nPPI+GO", "S2\nDepMap", "S3\nL1000"], fontsize=7.5)
    ax_c.set_yticklabels(org_lbls, fontsize=7.5)
    ax_c.get_xticklabels()[-1].set_color(GARNET)
    ax_c.get_yticklabels()[-1].set_color(GARNET)
    ax_c.tick_params(length=2.0, pad=2.0)

    # Colorbar with ticks BELOW bar and label ABOVE bar -> 0 overlap!
    cax_c = fig.add_axes([1.10 / FIG_W, 2.52 / FIG_H, 2.00 / FIG_W, 0.075 / FIG_H])
    cb_c = fig.colorbar(im_c, cax=cax_c, orientation="horizontal", ticks=[0.02, 0.04, 0.06])
    cb_c.outline.set_linewidth(0.55)
    cb_c.outline.set_edgecolor(SLATE)
    cax_c.xaxis.set_ticks_position("bottom")
    cax_c.tick_params(labelsize=7.5, length=2.0, pad=1.2)
    fig.text(2.10 / FIG_W, 2.63 / FIG_H, "Slot-Ablation $\\Delta\\|\\hat{\\mathbf{x}}_b\\|_{\\mathrm{RMS}}$ ($n=3{,}235$)", fontsize=7.5, ha="center", va="bottom", color=INK)

    # =========================================================================
    # PANEL d: Routing Entropy Joyplot H(w_c) + 9x9 Expert Orthogonality Matrix
    # =========================================================================
    add_panel_tag(fig, 3.38, 2.72, "d")

    ax_d1 = fig.add_axes([4.02 / FIG_W, 0.48 / FIG_H, 1.12 / FIG_W, 1.84 / FIG_H])
    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["right"].set_visible(False)
    ax_d1.spines["left"].set_color(SLATE)
    ax_d1.spines["bottom"].set_color(SLATE)

    ent_x = d["ent_grid"]
    ent_kdes = d["ent_kdes"]
    ent_meds = d["ent_medians"]
    ridge_lbls = ["GPCR Drug", "Kin./Topo.", "Mito KO", "Nuc KO", "Aux KO"]
    ridge_cols = [BRONZE, GARNET, STEEL, NAVY, TITANIUM]

    ln3 = math.log(3.0)
    ax_d1.axvline(ln3, color=SLATE, lw=0.75, ls="--", zorder=1)
    ax_d1.text(ln3 - 0.02, 4.66, "$\\ln 3$", fontsize=7.5, color=SLATE, ha="right", va="bottom")

    for si in range(5):
        y_base = float(4 - si) * 0.92
        curve_y = y_base + 0.72 * ent_kdes[si]
        ax_d1.fill_between(ent_x, y_base, curve_y, color=ridge_cols[si], alpha=0.26, edgecolor="none", zorder=2 + si)
        ax_d1.plot(ent_x, curve_y, color=ridge_cols[si], lw=1.10, zorder=3 + si)
        ax_d1.plot([ent_x[0], ln3], [y_base, y_base], color=GRID, lw=0.50, zorder=1 + si)
        ax_d1.scatter([ent_meds[si]], [y_base + 0.12], s=18, marker="D", facecolor=ridge_cols[si], edgecolor="white", linewidths=0.45, zorder=8 + si)

    ax_d1.set_yticks([float(4 - si) * 0.92 + 0.18 for si in range(5)])
    ax_d1.set_yticklabels(ridge_lbls, fontsize=7.5)
    ax_d1.set_xlim(0.46, 1.125)
    ax_d1.set_ylim(-0.08, 4.62)
    ax_d1.set_xticks([0.5, 0.8, 1.1])
    ax_d1.set_xlabel("Entropy $H(\\mathbf{w}_c)$ (nats)", fontsize=8.0)

    ax_d2 = fig.add_axes([5.56 / FIG_W, 0.48 / FIG_H, 1.48 / FIG_W, 1.84 / FIG_H])
    exp_cos = d["exp_9x9_cos"]
    exp_lbls = [str(x) for x in d["exp_9x9_labels"]]
    im_d2 = ax_d2.imshow(exp_cos, cmap=CMAP_CKA, vmin=0.0, vmax=0.35, origin="upper", aspect="equal")

    for b_idx, b_col in enumerate([NAVY, STEEL, BRONZE]):
        lo_b = b_idx * 3 - 0.5
        draw_poly_rect(ax_d2, lo_b, lo_b, 3.0, 3.0, ec=b_col, lw=1.10, ls="-", zorder=6)

    ax_d2.set_xticks(np.arange(9))
    ax_d2.set_yticks(np.arange(9))
    ax_d2.set_xticklabels(exp_lbls, rotation=52, ha="right", fontsize=7.5)
    ax_d2.set_yticklabels(exp_lbls, fontsize=7.5)
    ax_d2.tick_params(length=1.8, pad=1.5)

    # Colorbar with ticks BELOW bar and label ABOVE bar -> 0 overlap!
    cax_d2 = fig.add_axes([5.62 / FIG_W, 2.52 / FIG_H, 1.36 / FIG_W, 0.075 / FIG_H])
    cb_d2 = fig.colorbar(im_d2, cax=cax_d2, orientation="horizontal", ticks=[0.0, 0.17, 0.34])
    cb_d2.outline.set_linewidth(0.55)
    cb_d2.outline.set_edgecolor(SLATE)
    cax_d2.xaxis.set_ticks_position("bottom")
    cax_d2.tick_params(labelsize=7.5, length=2.0, pad=1.2)
    fig.text(6.30 / FIG_W, 2.63 / FIG_H, "Expert $|\\cos|$ (off-diag $0.09$)", fontsize=7.5, ha="center", va="bottom", color=INK)

    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=450)
    plt.close(fig)
    print(f"[Rendered] {OUT_PDF.name} & {OUT_PNG.name} (450 DPI)")


if __name__ == "__main__":
    main()
