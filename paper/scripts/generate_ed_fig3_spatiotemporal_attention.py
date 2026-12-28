#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Extended Data Fig. 3: Spatiotemporal DiT Attention Entropy, AdaLN-Zero Norms & Colony Set Attention.

PalC_Cobalt_Titanium Master Palette Edition (0% green).
Upgraded Panel a replaces redundant mini-architecture diagram with real 4-Layer x 6-Head
CompartmentDiT Attention Entropy & Learned AdaLN-Zero Frobenius Weight Norm Progression across
Blocks B1-B4 from `dl_cand5_dit_attn_spatial.npz`, alongside Panel b L4 t=0->1 cross-organelle
attention re-routing, Panel c Plate_34 spatial colony ISAB core/edge attention, and Panel d
nanomolar 8-Hill gates + 2D (d, t) velocity-survival surfaces.
Exact Nature Double-Column width (`7.20 x 6.15 in`), saved without `bbox_inches="tight"`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "paper" / "figures" / "dl_candidates" / "data" / "dl_cand5_dit_attn_spatial.npz"
OUT_DIR = ROOT / "paper" / "figures" / "extended"
OUT_PDF = OUT_DIR / "ED_Fig3_Spatiotemporal_DiT_and_Colony_Set_Attention.pdf"
OUT_PNG = OUT_DIR / "ED_Fig3_Spatiotemporal_DiT_and_Colony_Set_Attention.png"

FIG_W, FIG_H = 7.20, 6.15

# PalC_Cobalt_Titanium Master Palette (0% green)
NAVY = "#162B4C"         # Primary Abyssal Cobalt
STEEL = "#2F557F"        # Secondary Glacier Steel-Blue
LIGHT_STEEL = "#5B84B1"  # Light Glacier Steel
TITANIUM = "#475569"     # Brushed Cool Titanium
BRONZE = "#9C6631"       # Warm Amber-Bronze
GARNET = "#922B35"       # Restrained Garnet
INK = "#182230"
SLATE = "#64748B"
MID_SLATE = "#94A3B8"
GRID = "#CBD5E1"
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


def add_panel_tag(ax: plt.Axes, x_in: float, y_in: float, tag: str) -> None:
    """Place bold Arial panel tag (strictly the ONLY sans-serif text on the canvas)."""
    ax.text(
        x_in, y_in, tag,
        ha="left", va="top",
        fontsize=11.0, fontweight="bold",
        fontfamily="sans-serif", color="#111827", zorder=50,
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="both", colors=INK, labelsize=7.5, length=2.5, width=0.6, pad=1.8)


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    d = np.load(DATA_NPZ, allow_pickle=True)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=450)
    ax0 = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax0.set_xlim(0.0, FIG_W)
    ax0.set_ylim(0.0, FIG_H)
    ax0.set_aspect("equal")
    ax0.axis("off")

    # PalC zero-green custom colormaps
    cmap_navy = mcolors.LinearSegmentedColormap.from_list(
        "palc_navy", ["#FFFFFF", "#DCE6F2", "#4A749E", NAVY]
    )
    cmap_steel = mcolors.LinearSegmentedColormap.from_list(
        "palc_steel", ["#FFFFFF", "#DCE6F2", LIGHT_STEEL, STEEL]
    )
    cmap_div = mcolors.LinearSegmentedColormap.from_list(
        "palc_div", [NAVY, LIGHT_STEEL, "#F8FAFC", "#C98D88", GARNET]
    )
    cmap_vel = mcolors.LinearSegmentedColormap.from_list(
        "palc_vel", ["#F8FAFC", "#DCE6F2", LIGHT_STEEL, STEEL, NAVY, BRONZE, GARNET]
    )

    # =========================================================================
    # PANEL a: 4-Layer x 6-Head DiT Attention Entropy & AdaLN-Zero Weight Norms
    # Canvas band: x in [0.14, 7.06], y in [4.04, 6.03]
    # =========================================================================
    add_panel_tag(ax0, 0.14, 6.02, "a")

    attn_ens = d["dit_attn_ens_t_l_h_4x4"]  # [25, 4, 6, 4, 4]
    p_ens = np.clip(attn_ens, 1e-12, 1.0)
    ent_4x6 = -(p_ens * np.log(p_ens)).sum(axis=-1).mean(axis=(0, 3))  # [4, 6] in nats

    # Sub-panel a1 (Left): [4 Blocks B1-B4 x 6 Heads H0-H5] Attention Entropy Matrix
    ax_a1 = fig.add_axes([0.58 / FIG_W, 4.34 / FIG_H, 2.72 / FIG_W, 1.18 / FIG_H])
    pcm_a1 = ax_a1.pcolormesh(
        np.arange(7), np.arange(5), ent_4x6[::-1],
        cmap=cmap_navy, vmin=0.64, vmax=1.24, shading="flat", rasterized=True, zorder=1,
    )
    for r_sep in range(1, 4):
        ax_a1.axhline(r_sep, color="white", lw=0.75, zorder=2)
    for c_sep in range(1, 6):
        ax_a1.axvline(c_sep, color="white", lw=0.75, zorder=2)
    for sp in ax_a1.spines.values():
        sp.set_color(INK)
        sp.set_linewidth(0.60)

    # Highlight minimum-entropy focused head (B2, H0 = 0.68 nats -> row index 2 from bottom)
    ax_a1.add_patch(
        Polygon(
            [(0.03, 2.03), (0.97, 2.03), (0.97, 2.97), (0.03, 2.97)],
            closed=True, facecolor="none", edgecolor=BRONZE, lw=1.15, ls="--", zorder=4,
        )
    )

    for b_idx in range(4):
        disp_r = 3 - b_idx
        for h_idx in range(6):
            val_e = float(ent_4x6[b_idx, h_idx])
            ax_a1.text(
                h_idx + 0.5, disp_r + 0.5, f"{val_e:.2f}",
                ha="center", va="center", fontsize=7.5,
                fontweight="bold" if (b_idx == 1 and h_idx == 0) else "normal",
                color="white" if val_e > 0.99 else INK, zorder=5,
            )

    ax_a1.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    ax_a1.set_xticklabels(["H0", "H1", "H2", "H3", "H4", "H5"], fontsize=7.5)
    ax_a1.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_a1.set_yticklabels(["B4", "B3", "B2", "B1"], fontsize=7.5)
    ax_a1.tick_params(length=0, pad=2.5)
    ax_a1.set_xlabel("CompartmentDiT Attention Head (6h)", fontsize=8.0, labelpad=2.0)
    ax_a1.set_ylabel("DiT Block", fontsize=8.0, labelpad=2.0)

    # Colorbar cleanly spaced above ax_a1 (ticks below bar, label above bar -> 0 overlap)
    cax_a1 = fig.add_axes([0.78 / FIG_W, 5.73 / FIG_H, 2.32 / FIG_W, 0.072 / FIG_H])
    cb_a1 = fig.colorbar(pcm_a1, cax=cax_a1, orientation="horizontal", ticks=[0.70, 0.95, 1.20])
    cb_a1.outline.set_linewidth(0.55)
    cb_a1.outline.set_edgecolor(SLATE)
    cax_a1.xaxis.set_ticks_position("bottom")
    cax_a1.tick_params(labelsize=7.5, length=2.0, pad=1.2)
    fig.text(
        1.94 / FIG_W, 5.84 / FIG_H,
        r"Head Attention Entropy $H(\mathbf{A}_{l,h})$ (nats, $\ln 4 = 1.39$)",
        fontsize=7.5, color=INK, ha="center", va="bottom",
    )

    # Sub-panel a2 (Right): Learned AdaLN-Zero Frobenius Weight Norm Progression across B1-B4
    ax_a2 = fig.add_axes([4.06 / FIG_W, 4.34 / FIG_H, 2.88 / FIG_W, 1.22 / FIG_H])
    style_axes(ax_a2)

    fro_ens = d["adaln_fro_norms_ens_l_6"]  # [4, 6]: [s1, sc1, g1, s2, sc2, g2]
    bx_4 = np.arange(4, dtype=float)

    ax_a2.fill_between(
        bx_4, fro_ens.min(axis=1), fro_ens.max(axis=1),
        color=STEEL, alpha=0.10, edgecolor="none", zorder=1,
    )

    adaln_specs = [
        (1, r"$\mathrm{sc}_1$ (MHA)", NAVY, "-", "o", 1.65),
        (4, r"$\mathrm{sc}_2$ (FFN)", BRONZE, "-", "^", 1.55),
        (2, r"$g_1$ (MHA)", STEEL, "-", "D", 1.50),
        (0, r"$s_1$ (MHA)", LIGHT_STEEL, "--", "s", 1.35),
        (5, r"$g_2$ (FFN)", TITANIUM, "-.", "v", 1.30),
        (3, r"$s_2$ (FFN)", GARNET, ":", "P", 1.35),
    ]
    for col_i, lbl_m, col_m, ls_m, mk_m, lw_m in adaln_specs:
        ys_m = fro_ens[:, col_i]
        ax_a2.plot(bx_4, ys_m, color=col_m, ls=ls_m, lw=lw_m, zorder=4)
        ax_a2.scatter(
            bx_4, ys_m, s=22, marker=mk_m, facecolor=col_m,
            edgecolor="white", linewidths=0.45, label=lbl_m, zorder=5,
        )

    ax_a2.text(
        3.08, float(fro_ens[3, 1]), f"{fro_ens[3, 1]:.2f}",
        fontsize=7.5, fontweight="bold", color=NAVY, ha="left", va="center",
    )
    ax_a2.text(
        3.08, float(fro_ens[3, 4]), f"{fro_ens[3, 4]:.2f}",
        fontsize=7.5, color=BRONZE, ha="left", va="center",
    )
    ax_a2.text(
        1.55, 4.35, r"AdaLN-Zero step-0 init: $\|W\|_F \equiv 0.00$",
        fontsize=7.5, color=SLATE, ha="center", va="bottom",
    )
    fro_l_6 = d["adaln_fro_norms_m0_l_6"]  # [4, 6]
    fmin, fmax = float(fro_l_6.min()), float(fro_l_6.max())
    ax_a2.text(
        -0.14, 7.12, f"Single-seed $\\|W\\|_F$: {fmin:.2f}\u2013{fmax:.2f}",
        fontsize=7.5, color=INK, ha="left", va="top",
    )

    ax_a2.set_xlim(-0.22, 3.52)
    ax_a2.set_ylim(4.24, 7.22)
    ax_a2.set_xticks(bx_4)
    ax_a2.set_xticklabels(["B1", "B2", "B3", "B4"], fontsize=7.5)
    ax_a2.set_yticks([4.5, 5.5, 6.5])
    ax_a2.set_xlabel("CompartmentDiT Block Depth", fontsize=8.0, labelpad=2.0)
    ax_a2.set_ylabel(r"AdaLN-Zero $\|W_{\mathrm{mod}}\|_F$", fontsize=8.0, labelpad=2.0)
    ax_a2.legend(
        frameon=False, ncol=3, loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        handlelength=1.15, handletextpad=0.25, columnspacing=0.65, labelspacing=0.18,
        prop={"family": "serif", "size": 7.5},
    )

    # Subtle horizontal divider separating Panel a from Middle Row
    ax0.plot([0.16, 7.04], [3.96, 3.96], color=GRID, lw=0.55, zorder=2)

    # =========================================================================
    # PANEL b: 4-Layer x 6-Head Cross-Organelle DiT Self-Attention Evolution
    # Region: x in [0.14, 3.60], y in [2.14, 3.90]
    # =========================================================================
    add_panel_tag(ax0, 0.14, 3.88, "b")

    t_25 = d["t_grid_25"]
    attn_m0 = d["dit_attn_m0_t_l_h_4x4"]  # [25, 4, 6, 4, 4]
    attn_l3_t = attn_m0[:, 3].mean(axis=1)  # [25, 4, 4] Layer-4 head-mean
    mat_t0 = attn_l3_t[0]
    mat_t1 = attn_l3_t[-1]

    tok_short = ["Nuc", "Mito", "Aux", "Env"]

    # Top-left 4x4 heatmap: t = 0.0
    ax_b0 = fig.add_axes([0.50 / FIG_W, 3.12 / FIG_H, 0.78 / FIG_W, 0.63 / FIG_H])
    ax_b0.pcolormesh(np.arange(5), np.arange(5), mat_t0[::-1], cmap=cmap_navy, vmin=0.0, vmax=0.65, shading="flat", rasterized=True)
    ax_b0.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax_b0.set_xticklabels([])
    ax_b0.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_b0.set_yticklabels(tok_short[::-1], fontsize=7.5)
    ax_b0.tick_params(length=0, pad=2.0)
    for sp in ax_b0.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color(INK)
    ax_b0.text(2.0, 4.18, r"$t=0.0$ (L4)", fontsize=7.5, fontweight="bold", color=NAVY, ha="center", va="bottom")
    for r_i in range(4):
        for c_i in range(4):
            val = float(mat_t0[r_i, c_i])
            if val >= 0.30:
                ax_b0.text(
                    c_i + 0.5, 3.5 - r_i, f"{val:.2f}"[1:],
                    fontsize=7.5, color="white" if val > 0.44 else INK, ha="center", va="center",
                )

    # Bottom-left 4x4 heatmap: t = 1.0
    ax_b1 = fig.add_axes([0.50 / FIG_W, 2.22 / FIG_H, 0.78 / FIG_W, 0.63 / FIG_H])
    ax_b1.pcolormesh(np.arange(5), np.arange(5), mat_t1[::-1], cmap=cmap_steel, vmin=0.0, vmax=0.65, shading="flat", rasterized=True)
    ax_b1.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax_b1.set_xticklabels(["N", "M", "A", "E"], fontsize=7.5)
    ax_b1.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_b1.set_yticklabels(tok_short[::-1], fontsize=7.5)
    ax_b1.tick_params(length=0, pad=2.0)
    for sp in ax_b1.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color(INK)
    ax_b1.text(2.0, 4.18, r"$t=1.0$ (L4)", fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="bottom")
    for r_i in range(4):
        for c_i in range(4):
            val = float(mat_t1[r_i, c_i])
            if val >= 0.30:
                ax_b1.text(
                    c_i + 0.5, 3.5 - r_i, f"{val:.2f}"[1:],
                    fontsize=7.5, color="white" if val > 0.42 else INK, ha="center", va="center",
                )

    # Right sub-axes: Continuous t in [0, 1] cross-organelle attention curves
    ax_bt = fig.add_axes([1.68 / FIG_W, 2.34 / FIG_H, 1.84 / FIG_W, 1.40 / FIG_H])
    style_axes(ax_bt)

    c_env_mito = attn_l3_t[:, 3, 1]
    c_nuc_mito = attn_l3_t[:, 0, 1]
    c_aux_mito = attn_l3_t[:, 2, 1]
    c_nuc_aux = attn_l3_t[:, 0, 2]

    ax_bt.plot(t_25, c_env_mito, color=STEEL, lw=1.75, label=r"Env$\to$Mito")
    ax_bt.plot(t_25, c_nuc_mito, color=NAVY, lw=1.65, label=r"Nuc$\to$Mito")
    ax_bt.plot(t_25, c_aux_mito, color=BRONZE, lw=1.35, ls="-.", label=r"Aux$\to$Mito")
    ax_bt.plot(t_25, c_nuc_aux, color=TITANIUM, lw=1.25, ls="--", label=r"Nuc$\to$Aux")

    ax_bt.scatter([0.0, 1.0], [c_env_mito[0], c_env_mito[-1]], s=20, color=STEEL, zorder=5)
    ax_bt.scatter([0.0, 1.0], [c_nuc_mito[0], c_nuc_mito[-1]], s=20, color=NAVY, zorder=5)

    ax_bt.text(1.02, float(c_env_mito[-1]), f"{c_env_mito[-1]:.2f}", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="center")
    ax_bt.text(1.02, float(c_nuc_mito[-1]), f"{c_nuc_mito[-1]:.2f}", fontsize=7.5, fontweight="bold", color=NAVY, ha="left", va="center")

    ax_bt.set_xlim(-0.03, 1.22)
    ax_bt.set_ylim(0.06, 0.745)
    ax_bt.set_xticks([0.0, 0.5, 1.0])
    ax_bt.set_yticks([0.2, 0.4, 0.6])
    ax_bt.set_xlabel(r"ODE Time $t$", fontsize=8.0)
    ax_bt.set_ylabel("Cross-Token Attn.", fontsize=8.0)
    ax_bt.legend(
        frameon=False, ncol=2, loc="lower left",
        bbox_to_anchor=(-0.01, -0.03), handlelength=1.05, handletextpad=0.22, columnspacing=0.45, labelspacing=0.15,
        prop={"family": "serif", "size": 7.5},
    )

    # =========================================================================
    # PANEL c: Set-Transformer Spatial Colony Attention on Plate_34 WT Colony
    # Region: x in [3.70, 7.06], y in [2.14, 3.90]
    # =========================================================================
    add_panel_tag(ax0, 3.70, 3.88, "c")

    px = d["p34_x_um"] - 0.5 * float(d["p34_x_um"].min() + d["p34_x_um"].max())
    py = d["p34_y_um"] - 0.5 * float(d["p34_y_um"].min() + d["p34_y_um"].max())
    n_area = d["p34_nuc_area_um2"]
    w_core = d["p34_attn_core"]
    w_edge = d["p34_attn_edge"]
    z_core = (w_core - float(np.mean(w_core))) / max(float(np.std(w_core)), 1e-12)
    z_edge = (w_edge - float(np.mean(w_edge))) / max(float(np.std(w_edge)), 1e-12)
    ch, cq = int(d["p34_core_hq"][0]), int(d["p34_core_hq"][1])
    eh, eq = int(d["p34_edge_hq"][0]), int(d["p34_edge_hq"][1])
    r_core = float(d["p34_isab_corr_4x16"][ch, cq])
    r_edge = float(d["p34_isab_corr_4x16"][eh, eq])

    span_xy = max(float(np.max(np.abs(px))), float(np.max(np.abs(py)))) * 1.15
    pt_sizes = 22.0 + 30.0 * (n_area - float(n_area.min())) / max(float(n_area.max() - n_area.min()), 1.0)

    # Left spatial map: Core-specialized Set-Transformer query
    ax_c1 = fig.add_axes([3.92 / FIG_W, 2.34 / FIG_H, 1.34 / FIG_W, 1.34 / FIG_H])
    ax_c1.set_facecolor(ICE)
    for sp in ax_c1.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.60)
    ord_c = np.argsort(np.abs(z_core))
    ax_c1.scatter(
        px[ord_c], py[ord_c], s=pt_sizes[ord_c], c=z_core[ord_c],
        cmap=cmap_div, vmin=-2.0, vmax=2.0, edgecolor=INK, linewidths=0.45, zorder=4,
    )
    sb_x0 = -span_xy * 0.86
    sb_y0 = span_xy * 0.68
    ax_c1.plot([sb_x0, sb_x0 + 100.0], [sb_y0, sb_y0], color=INK, lw=1.7, zorder=6)
    ax_c1.text(sb_x0 + 50.0, sb_y0 + span_xy * 0.07, r"$100\;\mu\mathrm{m}$", fontsize=7.5, color=INK, ha="center", va="bottom")
    ax_c1.set_xlim(-span_xy, span_xy)
    ax_c1.set_ylim(-span_xy, span_xy)
    ax_c1.set_xticks([])
    ax_c1.set_yticks([])
    ax_c1.text(0.0, span_xy * 1.05, f"Core H{ch}Q{cq} ($r={r_core:.2f}$)", fontsize=7.5, fontweight="bold", color=NAVY, ha="center", va="bottom")
    ax_c1.set_xlabel("WT Colony P34 ($N=73$)", fontsize=7.5, labelpad=3.0)

    # Right spatial map: Edge-specialized Set-Transformer query
    ax_c2 = fig.add_axes([5.40 / FIG_W, 2.34 / FIG_H, 1.34 / FIG_W, 1.34 / FIG_H])
    ax_c2.set_facecolor(ICE)
    for sp in ax_c2.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.60)
    ord_e = np.argsort(np.abs(z_edge))
    sc_e = ax_c2.scatter(
        px[ord_e], py[ord_e], s=pt_sizes[ord_e], c=z_edge[ord_e],
        cmap=cmap_div, vmin=-2.0, vmax=2.0, edgecolor=INK, linewidths=0.45, zorder=4,
    )
    ax_c2.set_xlim(-span_xy, span_xy)
    ax_c2.set_ylim(-span_xy, span_xy)
    ax_c2.set_xticks([])
    ax_c2.set_yticks([])
    ax_c2.text(0.0, span_xy * 1.05, f"Edge H{eh}Q{eq} ($r=+{r_edge:.2f}$)", fontsize=7.5, fontweight="bold", color=GARNET, ha="center", va="bottom")
    ax_c2.set_xlabel(r"vs $\log\mathrm{kNN}_5$ Crowd.", fontsize=7.5, labelpad=3.0)

    cax_c = fig.add_axes([6.82 / FIG_W, 2.40 / FIG_H, 0.09 / FIG_W, 1.22 / FIG_H])
    cb_c = fig.colorbar(sc_e, cax=cax_c, ticks=[-2, 0, 2])
    cb_c.outline.set_linewidth(0.55)
    cb_c.outline.set_edgecolor(INK)
    cb_c.ax.tick_params(labelsize=7.5, length=2.0, width=0.55, pad=1.5, colors=INK)
    cb_c.ax.text(0.5, 1.06, "Z", transform=cb_c.ax.transAxes, fontsize=7.5, color=INK, ha="center", va="bottom")

    # Subtle horizontal divider separating Middle Row from Panel d
    ax0.plot([0.16, 7.04], [2.02, 2.02], color=GRID, lw=0.55, zorder=2)

    # =========================================================================
    # PANEL d: Nanomolar 8-Hill Gates & Paired 2D (t, log10 d) Surfaces
    # Region: x in [0.14, 7.06], y in [0.42, 1.96]
    # =========================================================================
    add_panel_tag(ax0, 0.14, 1.95, "d")

    d_uM = d["dose_uM_curve"]
    hill_8 = d["hill_basis_81x8"]
    g_comp = d["g_comp_81x3"]
    g_viab = d["g_viab_81"]

    # Sub-panel d1: Nanomolar Zero-Anchored 8-Hill Potency Gate Curves
    ax_d1 = fig.add_axes([0.58 / FIG_W, 0.48 / FIG_H, 1.88 / FIG_W, 1.28 / FIG_H])
    style_axes(ax_d1)

    x_pos = np.log10(d_uM[1:])
    for hj in range(8):
        ax_d1.plot(x_pos, hill_8[1:, hj], color=MID_SLATE, lw=0.55, alpha=0.38, zorder=1)

    ax_d1.plot(x_pos, g_viab[1:], color=GARNET, lw=1.45, ls="--", label=r"$g_{\mathrm{viab}}$", zorder=4)
    ax_d1.plot(x_pos, g_comp[1:, 2], color=BRONZE, lw=1.50, label=r"$g_{\mathrm{aux}}$", zorder=5)
    ax_d1.plot(x_pos, g_comp[1:, 1], color=STEEL, lw=1.55, label=r"$g_{\mathrm{mito}}$", zorder=6)
    ax_d1.plot(x_pos, g_comp[1:, 0], color=NAVY, lw=1.45, ls="-.", label=r"$g_{\mathrm{nuc}}$", zorder=5)

    # Exact d = 0 zero-anchor diamond + annotation in pure open left sky
    ax_d1.scatter([-4.50], [0.0], s=34, marker="D", facecolor=STEEL, edgecolor=INK, lw=0.60, zorder=8)
    ax_d1.plot([-4.50, -4.0], [0.0, float(g_comp[1, 1])], color=STEEL, lw=0.80, ls=":", zorder=3)
    ax_d1.annotate(
        "d = 0:\n" + r"$\mathbf{g}\equiv 0$",
        xy=(-4.50, 0.03), xytext=(-4.70, 0.46),
        fontsize=7.5, fontweight="bold", color=INK, ha="left", va="bottom", linespacing=1.05,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.55, shrinkA=1.0, shrinkB=2.0),
    )

    ax_d1.set_xlim(-4.78, 1.58)
    ax_d1.set_ylim(-0.04, 0.98)
    ax_d1.set_xticks([-4.50, -3.0, -1.0, 1.0])
    ax_d1.set_xticklabels(["0", r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$"], fontsize=7.5)
    ax_d1.set_yticks([0.0, 0.4, 0.8])
    ax_d1.set_xlabel(r"Dose $d$ ($\mu\mathrm{M}$)", fontsize=8.0)
    ax_d1.set_ylabel("Potency Gate", fontsize=8.0)
    ax_d1.legend(
        frameon=False, ncol=2, loc="upper left",
        bbox_to_anchor=(0.00, 1.07), handlelength=1.05, handletextpad=0.22, columnspacing=0.45,
        prop={"family": "serif", "size": 7.5},
    )

    # Sub-panels d2 & d3: Paired 2D (t, log10 d) Velocity-Norm & Survival Surfaces
    st_25 = d["surf_t_25"]
    sld_36 = d["surf_log10d_36"]
    vn_seo = d["surf_vnorm_seocalcitol_25x36"]
    sv_seo = d["surf_surv_seocalcitol_36"]
    vn_das = d["surf_vnorm_dasatinib_25x36"]
    sv_das = d["surf_surv_dasatinib_36"]
    seo_d = float(d["seo_best_dose_uM"])

    vmax_v = float(max(vn_seo.max(), vn_das.max()))

    # d2: Seocalcitol (Safe Rescue)
    ax_d2 = fig.add_axes([2.96 / FIG_W, 0.48 / FIG_H, 1.72 / FIG_W, 1.28 / FIG_H])
    style_axes(ax_d2)
    ax_d2.pcolormesh(
        sld_36, st_25, vn_seo, cmap=cmap_vel, vmin=0.0, vmax=vmax_v,
        shading="gouraud", rasterized=True, zorder=1,
    )
    cs_s = ax_d2.contour(sld_36, st_25, vn_seo, levels=[0.25, 0.42], colors="#2b3a4a", linewidths=0.65, alpha=0.55, zorder=3)
    ax_d2.clabel(cs_s, fmt="%.2f", fontsize=7.5, colors="#2b3a4a", manual=[(0.25, 0.49), (0.55, 0.76)])
    ax_d2.plot(sld_36, sv_seo, color=STEEL, lw=1.75, ls="-", zorder=6)
    ax_d2.axvline(np.log10(seo_d), color=NAVY, lw=0.85, ls="--", zorder=5)
    ax_d2.text(
        float(np.log10(seo_d)) + 0.08, 0.08, r"$0.014\;\mu\mathrm{M}^*$",
        fontsize=7.5, fontweight="bold", color=NAVY, ha="left", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25), zorder=7,
    )
    ax_d2.text(
        0.03, 0.96, r"Seocalcitol ($\hat{s}_p \geq 0.82$)",
        transform=ax_d2.transAxes, fontsize=7.5, fontweight="bold", color=STEEL,
        ha="left", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25), zorder=7,
    )
    ax_d2.set_xticks([-3.0, -1.0, 1.0])
    ax_d2.set_xticklabels([r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$"], fontsize=7.5)
    ax_d2.set_yticks([0.0, 0.5, 1.0])
    ax_d2.set_xlabel(r"Dose $d$ ($\mu\mathrm{M}$)", fontsize=8.0)
    ax_d2.set_ylabel(r"ODE $t$ / Surv. $\hat{s}_p$", fontsize=8.0)

    # d3: Dasatinib (Cytotoxic Collapse)
    ax_d3 = fig.add_axes([5.02 / FIG_W, 0.48 / FIG_H, 1.72 / FIG_W, 1.28 / FIG_H])
    style_axes(ax_d3)
    pcm_d3 = ax_d3.pcolormesh(
        sld_36, st_25, vn_das, cmap=cmap_vel, vmin=0.0, vmax=vmax_v,
        shading="gouraud", rasterized=True, zorder=1,
    )
    cs_d = ax_d3.contour(sld_36, st_25, vn_das, levels=[0.80, 1.40, 2.00], colors="white", linewidths=0.65, alpha=0.88, zorder=3)
    ax_d3.clabel(cs_d, fmt="%.1f", fontsize=7.5, manual=[(-2.65, 0.64), (-0.65, 0.65), (0.65, 0.65)])
    ax_d3.plot(sld_36, sv_das, color="white", lw=2.4, zorder=5)
    ax_d3.plot(sld_36, sv_das, color=INK, lw=1.45, ls="--", zorder=6)
    ax_d3.text(
        0.03, 0.96, r"Dasatinib ($\hat{s}_p \to 0.06$)",
        transform=ax_d3.transAxes, fontsize=7.5, fontweight="bold", color=GARNET,
        ha="left", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25), zorder=7,
    )
    ax_d3.text(
        0.95, 0.14, r"$\hat{s}_p(d)$",
        transform=ax_d3.transAxes, fontsize=7.5, fontweight="bold", color="white", ha="right", va="bottom", zorder=7,
    )
    ax_d3.set_xticks([-3.0, -1.0, 1.0])
    ax_d3.set_xticklabels([r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$"], fontsize=7.5)
    ax_d3.set_yticks([0.0, 0.5, 1.0])
    ax_d3.set_yticklabels([])
    ax_d3.set_xlabel(r"Dose $d$ ($\mu\mathrm{M}$)", fontsize=8.0)

    cax_d = fig.add_axes([6.82 / FIG_W, 0.52 / FIG_H, 0.09 / FIG_W, 1.20 / FIG_H])
    cb_d = fig.colorbar(pcm_d3, cax=cax_d, ticks=[0.0, 1.0, 2.0])
    cb_d.outline.set_linewidth(0.55)
    cb_d.outline.set_edgecolor(INK)
    cb_d.ax.tick_params(labelsize=7.5, length=2.0, width=0.55, pad=1.5, colors=INK)
    cb_d.ax.text(0.5, 1.06, r"$\|\mathbf{v}_\theta\|$", transform=cb_d.ax.transAxes, fontsize=7.5, color=INK, ha="center", va="bottom")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=450)
    plt.close(fig)
    print(f"[DONE] Rendered {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
