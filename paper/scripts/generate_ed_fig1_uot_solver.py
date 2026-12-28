#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Extended Data Fig. 1: Survival-Relaxed Sinkhorn UOT Coupling & Multi-Order ODE Solver Scaling.

PalC_Cobalt_Titanium Master Palette Edition (0% green).
100% real Sinkhorn coupling plans (`[160 x 128]`), 843-condition empirical UOT pruning +
`viability_head` predictions, exact FP32 ODE discretization power-laws (`Euler`, `Midpoint RK2`,
`RK4` vs `RK4 K=64` reference), and RTX PRO 6000 BF16 inference latency Pareto frontier.
Nature Double-Column exact width (`7.20 x 5.50 in`), saved without `bbox_inches="tight"`.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "paper" / "figures" / "dl_candidates" / "data" / "dl_cand2_uot_solver.npz"
OUT_DIR = ROOT / "paper" / "figures" / "extended"
OUT_PDF = OUT_DIR / "ED_Fig1_Sinkhorn_UOT_and_Solver_Scaling.pdf"
OUT_PNG = OUT_DIR / "ED_Fig1_Sinkhorn_UOT_and_Solver_Scaling.png"

FIG_W, FIG_H = 7.20, 5.50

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
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def add_panel_tag(fig: plt.Figure, x_in: float, y_in: float, tag: str) -> None:
    """Place bold Arial panel tag (strictly the only sans-serif element)."""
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


def spectral_barycentric_order(pi_uot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic bipartite SVD + iterated barycentric co-ordering revealing diagonal OT ridge."""
    dr = np.maximum(pi_uot.sum(axis=1), 1e-12)
    dc = np.maximum(pi_uot.sum(axis=0), 1e-12)
    s_norm = (pi_uot / np.sqrt(dr)[:, None]) / np.sqrt(dc)[None, :]
    u, _, vt = np.linalg.svd(s_norm, full_matrices=False)
    ord_i = np.argsort(u[:, 1] / np.sqrt(dr))
    ord_j = np.argsort(vt[1, :] / np.sqrt(dc))
    n_i, n_j = pi_uot.shape
    idx_i = np.arange(n_i, dtype=float)[:, None]
    idx_j = np.arange(n_j, dtype=float)[None, :]
    for _ in range(10):
        p_sub = pi_uot[np.ix_(ord_i, ord_j)]
        bary_j = (idx_i * p_sub).sum(axis=0) / np.maximum(p_sub.sum(axis=0), 1e-12)
        ord_j = ord_j[np.argsort(bary_j)]
        p_sub = pi_uot[np.ix_(ord_i, ord_j)]
        bary_i = (p_sub * idx_j).sum(axis=1) / np.maximum(p_sub.sum(axis=1), 1e-12)
        ord_i = ord_i[np.argsort(bary_i)]
    return ord_i, ord_j


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_NPZ, allow_pickle=False)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=450)

    # =========================================================================
    # PANEL a: Paired [160 x 128] Sinkhorn Coupling Heatmaps & Marginal Waveforms
    # =========================================================================
    add_panel_tag(fig, 0.16, 5.36, "a")

    pi_bal_raw = d["pi_bal_gan"]
    pi_uot_raw = d["pi_uot_gan"]
    ord_i, ord_j = spectral_barycentric_order(pi_uot_raw)
    pi_bal = pi_bal_raw[np.ix_(ord_i, ord_j)]
    pi_uot = pi_uot_raw[np.ix_(ord_i, ord_j)]
    rel_bal = d["rel_bal_gan"][ord_i]
    rel_uot = d["rel_uot_gan"][ord_i]

    _, rho_g, c_bal, c_uot, _ = [float(x) for x in d["gan_stats"]]
    cost_drop_pct = (c_bal - c_uot) / max(c_bal, 1e-8) * 100.0
    dyn_span = float(rel_uot.max() / max(rel_uot.min(), 1e-6))

    p_ref = max(float(np.percentile(pi_uot, 99.7)), 1e-6)
    z_bal = np.log10(np.clip(pi_bal / p_ref, 1e-4, 1.0))
    z_uot = np.log10(np.clip(pi_uot / p_ref, 1e-4, 1.0))

    pi_cmap = mcolors.LinearSegmentedColormap.from_list(
        "palc_sinkhorn", ["#FFFFFF", "#DCE6F2", "#4A749E", NAVY]
    )
    pi_norm = plt.Normalize(vmin=-3.5, vmax=0.0)

    # Left: Balanced OT (rho = 1.0)
    ax_a1 = fig.add_axes([0.58 / FIG_W, 3.02 / FIG_H, 1.18 / FIG_W, 1.36 / FIG_H])
    ax_a1.pcolormesh(z_bal.T, cmap=pi_cmap, norm=pi_norm, shading="flat", rasterized=True)
    ax_a1.set_xlim(0, 160)
    ax_a1.set_ylim(0, 128)
    ax_a1.set_xlabel("DMSO source $i$ (160)", labelpad=2.0)
    ax_a1.set_ylabel("Ganetespib survivor $j$ (128)", labelpad=2.0)
    ax_a1.set_xticks([0, 80, 160])
    ax_a1.set_yticks([32, 64, 96, 128])
    ax_a1.tick_params(labelsize=7.5, length=2.0, pad=1.8)

    # Top waveform for Balanced OT
    ax_w1 = fig.add_axes([0.58 / FIG_W, 4.46 / FIG_H, 1.18 / FIG_W, 0.46 / FIG_H])
    xs_src = np.arange(len(rel_bal))
    ax_w1.spines["top"].set_visible(False)
    ax_w1.spines["right"].set_visible(False)
    ax_w1.spines["bottom"].set_color(SLATE)
    ax_w1.spines["left"].set_color(SLATE)
    ax_w1.axhline(1.0, color=SLATE, lw=0.65, ls="--")
    ax_w1.plot(xs_src, rel_bal, color=GARNET, lw=1.15)
    ax_w1.set_xlim(0, 160)
    ax_w1.set_ylim(0.0, 4.6)
    ax_w1.set_xticks([])
    ax_w1.set_yticks([1, 4])
    ax_w1.set_ylabel(r"$\pi_{i\cdot}/a_i$", labelpad=1.5, fontsize=7.5)
    ax_w1.tick_params(labelsize=7.5, length=2.0, pad=1.5)
    fig.text(1.17 / FIG_W, 5.13 / FIG_H, r"Balanced OT ($\rho=1.0$)", ha="center", va="bottom", fontsize=7.8, color=GARNET)
    fig.text(1.17 / FIG_W, 4.96 / FIG_H, f"Cost = {c_bal:.2f}", ha="center", va="bottom", fontsize=7.5, color=SLATE)

    # Right: MorphoFlow Semi-Relaxed UOT (rho = 0.787)
    ax_a2 = fig.add_axes([1.96 / FIG_W, 3.02 / FIG_H, 1.18 / FIG_W, 1.36 / FIG_H])
    ax_a2.pcolormesh(z_uot.T, cmap=pi_cmap, norm=pi_norm, shading="flat", rasterized=True)
    ax_a2.set_xlim(0, 160)
    ax_a2.set_ylim(0, 128)
    ax_a2.set_xlabel("DMSO source $i$ (160)", labelpad=2.0)
    ax_a2.set_xticks([0, 80, 160])
    ax_a2.set_yticks([32, 64, 96, 128])
    ax_a2.set_yticklabels([])
    ax_a2.tick_params(labelsize=7.5, length=2.0, pad=1.8)

    # Top waveform for Semi-Relaxed UOT
    ax_w2 = fig.add_axes([1.96 / FIG_W, 4.46 / FIG_H, 1.18 / FIG_W, 0.46 / FIG_H])
    ax_w2.spines["top"].set_visible(False)
    ax_w2.spines["right"].set_visible(False)
    ax_w2.spines["bottom"].set_color(SLATE)
    ax_w2.spines["left"].set_color(SLATE)
    rel_clip = np.minimum(rel_uot, 4.4)
    ax_w2.axhline(1.0, color=SLATE, lw=0.65, ls="--")
    ax_w2.fill_between(xs_src, rel_clip, 1.0, where=(rel_clip < 1.0), color=GARNET, alpha=0.26, interpolate=True)
    ax_w2.fill_between(xs_src, 1.0, rel_clip, where=(rel_clip >= 1.0), color=STEEL, alpha=0.28, interpolate=True)
    ax_w2.plot(xs_src, rel_clip, color=STEEL, lw=1.05)
    ax_w2.set_xlim(0, 160)
    ax_w2.set_ylim(0.0, 4.6)
    ax_w2.set_xticks([])
    ax_w2.set_yticks([1, 4])
    ax_w2.set_yticklabels([])
    ax_w2.tick_params(labelsize=7.5, length=2.0, pad=1.5)
    fig.text(
        2.55 / FIG_W, 5.13 / FIG_H,
        rf"UOT ($\rho={rho_g:.2f}$, {dyn_span:.0f}$\times$ span)",
        ha="center", va="bottom", fontsize=7.8, color=STEEL,
    )
    fig.text(
        2.55 / FIG_W, 4.96 / FIG_H,
        f"Cost = {c_uot:.2f} (-{cost_drop_pct:.1f}%)",
        ha="center", va="bottom", fontsize=7.5, color=STEEL,
    )

    # Slim vertical colorbar for log10 coupling density
    ax_cb_a = fig.add_axes([3.24 / FIG_W, 3.04 / FIG_H, 0.072 / FIG_W, 1.32 / FIG_H])
    cb_a = fig.colorbar(mpl.cm.ScalarMappable(norm=pi_norm, cmap=pi_cmap), cax=ax_cb_a)
    cb_a.outline.set_linewidth(0.5)
    cb_a.outline.set_edgecolor(SLATE)
    cb_a.set_ticks([-3, -2, -1, 0])
    cb_a.ax.tick_params(labelsize=7.5, length=1.8, pad=1.5)
    cb_a.set_label(r"$\log_{10}(\pi_{ij}/\pi_{\max})$", fontsize=7.5, labelpad=2.0)

    # =========================================================================
    # PANEL b: Analytical rho(s) & 843-Condition Pruned-Mass Cloud Colored by s_hat
    # =========================================================================
    add_panel_tag(fig, 3.92, 5.36, "b")
    ax_b = fig.add_axes([4.34 / FIG_W, 3.02 / FIG_H, 2.58 / FIG_W, 2.04 / FIG_H])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(SLATE)
    ax_b.spines["bottom"].set_color(SLATE)

    s_true = d["s_true_843"]
    s_pred = d["s_pred_843"]
    q10_rel = d["q10_rel_843"]
    names_843 = [str(x) for x in d["names_843"]]
    b2_k = d["b2_kde"]
    b2_lv = np.quantile(b2_k[b2_k > b2_k.max() * 0.08], [0.35, 0.70, 0.90])
    ax_b.contour(d["b2_xg"], d["b2_yg"], b2_k, levels=b2_lv, colors=[MID_SLATE], linewidths=0.55, alpha=0.65, zorder=2)

    viab_cmap = mcolors.LinearSegmentedColormap.from_list(
        "palc_viab", [GARNET, BRONZE, "#68768A", STEEL, NAVY]
    )
    viab_norm = plt.Normalize(vmin=0.15, vmax=1.00)
    ax_b.scatter(
        s_true, q10_rel, c=s_pred, cmap=viab_cmap, norm=viab_norm,
        s=11.0, alpha=0.80, edgecolor="none", rasterized=True, zorder=3,
    )

    # Analytical continuous survival-relaxation curve rho(s)
    ax_b.plot(
        d["s_curve"], d["rho_curve"], color=NAVY, lw=1.95, zorder=5,
        label=r"Analytical $\rho(s)$",
    )
    ax_b.axhline(1.0, color=SLATE, lw=0.60, ls=":", zorder=1)

    # Key real perturbation callouts in open whitespace
    halo = [pe.withStroke(linewidth=2.3, foreground="#FFFFFF")]
    callout_specs = [
        (168, "Ganetespib ($s=0.20$)", (0.33, 0.25), GARNET),
        (242, "Fedratinib ($s=0.05$)", (0.04, 0.66), GARNET),
        (591, "SB-505124 ($s=0.87$)", (0.38, 0.79), STEEL),
    ]
    for mi, txt_lbl, xy_txt, col_t in callout_specs:
        if mi < len(names_843):
            ax_b.scatter([float(s_true[mi])], [float(q10_rel[mi])], s=30, facecolor="none", edgecolor=col_t, lw=1.1, zorder=6)
            ax_b.annotate(
                txt_lbl,
                xy=(float(s_true[mi]), float(q10_rel[mi])),
                xytext=xy_txt,
                fontsize=7.5, color=col_t, path_effects=halo,
                arrowprops=dict(arrowstyle="-", color=col_t, lw=0.55), zorder=7,
            )

    ax_b.text(
        0.50, 0.94,
        r"$\rho(s) = \frac{\tau_{\mathrm{eff}}(s)}{\tau_{\mathrm{eff}}(s)+\varepsilon}$",
        fontsize=8.0, color=NAVY, path_effects=halo, zorder=7,
    )
    ax_b.set_xlim(0.0, 1.04)
    ax_b.set_ylim(0.20, 1.08)
    ax_b.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Measured single-cell survival ratio $s$ ($n = 843$)", labelpad=2.2)
    ax_b.set_ylabel(r"Relaxation $\rho(s)$ & Q10 source weight", labelpad=2.0)
    ax_b.tick_params(labelsize=7.5, length=2.2, pad=1.6)

    # Slim horizontal colorbar in empty upper-left quadrant of Panel b
    ax_cb_b = fig.add_axes([4.46 / FIG_W, 4.82 / FIG_H, 0.94 / FIG_W, 0.068 / FIG_H])
    cb_b = fig.colorbar(mpl.cm.ScalarMappable(norm=viab_norm, cmap=viab_cmap), cax=ax_cb_b, orientation="horizontal")
    cb_b.outline.set_linewidth(0.5)
    cb_b.outline.set_edgecolor(SLATE)
    cb_b.set_ticks([0.2, 0.6, 1.0])
    cb_b.ax.tick_params(labelsize=7.5, length=1.8, pad=1.2)
    cb_b.set_label(r"Predicted $\hat{s}_p$", fontsize=7.5, labelpad=1.0)

    # =========================================================================
    # PANEL c: Log-Log Multi-Order ODE Solver Discretization Power-Laws (FP32)
    # =========================================================================
    add_panel_tag(fig, 0.16, 2.62, "c")
    ax_c = fig.add_axes([0.66 / FIG_W, 0.54 / FIG_H, 2.78 / FIG_W, 1.92 / FIG_H])
    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.spines["left"].set_color(SLATE)
    ax_c.spines["bottom"].set_color(SLATE)

    # Reference power-law guides O(NFE^-1), O(NFE^-2), O(NFE^-4)
    nfe_ref1 = np.array([1.0, 64.0])
    e0 = float(d["disc_euler_mean"][0])
    ax_c.plot(nfe_ref1, e0 * (nfe_ref1 / 1.0) ** (-1.0), color=BRONZE, lw=0.65, ls=":", alpha=0.65)
    nfe_ref2 = np.array([2.0, 64.0])
    m0 = float(d["disc_midpoint_mean"][0])
    ax_c.plot(nfe_ref2, m0 * (nfe_ref2 / 2.0) ** (-2.0), color=STEEL, lw=0.65, ls=":", alpha=0.65)
    nfe_ref4 = np.array([4.0, 16.0])
    r0 = float(d["disc_rk4_mean"][0])
    ax_c.plot(nfe_ref4, r0 * (nfe_ref4 / 4.0) ** (-4.0), color=NAVY, lw=0.65, ls=":", alpha=0.65)

    for skey, lbl, col, mk in [
        ("euler", r"Euler $\mathcal{O}(\mathrm{NFE}^{-1})$", BRONZE, "o"),
        ("midpoint", r"Midpoint RK2 $\mathcal{O}(\mathrm{NFE}^{-2})$", STEEL, "D"),
        ("rk4", r"Classic RK4 $\mathcal{O}(\mathrm{NFE}^{-4})$", NAVY, "^"),
    ]:
        nfes = d[f"disc_{skey}_nfe"]
        em = np.maximum(d[f"disc_{skey}_mean"], 1e-7)
        q25 = np.maximum(d[f"disc_{skey}_q25"], 1e-7)
        q75 = np.maximum(d[f"disc_{skey}_q75"], 1e-7)
        ax_c.fill_between(nfes, q25, q75, color=col, alpha=0.14, edgecolor="none")
        ax_c.plot(nfes, em, color=col, lw=1.55, marker=mk, markersize=4.2, label=lbl)

    ax_c.axvline(24.0, color=STEEL, lw=0.75, ls="--", alpha=0.75)
    ax_c.text(21.5, float(d["disc_euler_mean"][0]) * 0.78, "Default\nNFE = 24", fontsize=7.5, color=STEEL, ha="right", va="top")

    ax_c.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax_c.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_c.set_ylim(2e-3, 2.0)
    ax_c.set_xlabel("Neural function evaluations (NFE)", labelpad=2.2)
    ax_c.set_ylabel(r"Trajectory $L_2$ error vs. RK4-64", labelpad=2.0)
    ax_c.tick_params(labelsize=7.5, length=2.2, pad=1.6)
    ax_c.legend(
        loc="lower left", frameon=False, handlelength=1.5, handletextpad=0.4,
        labelspacing=0.22, prop={"family": "serif", "size": 7.5},
    )

    # =========================================================================
    # PANEL d: RTX PRO 6000 BF16 Latency vs Active 10D ED Pareto Frontier
    # =========================================================================
    add_panel_tag(fig, 3.92, 2.62, "d")
    ax_d = fig.add_axes([4.34 / FIG_W, 0.54 / FIG_H, 2.58 / FIG_W, 1.92 / FIG_H])
    ax_d.set_xscale("log")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.spines["left"].set_color(SLATE)
    ax_d.spines["bottom"].set_color(SLATE)

    b3_ed, b6_ed, _ = [float(x) for x in d["ref_eds_act57"]]
    all_ms = np.concatenate([d["par_euler_ms"], d["par_midpoint_ms"], d["par_rk4_ms"]])
    all_ed = np.concatenate([d["par_euler_ed"], d["par_midpoint_ed"], d["par_rk4_ed"]])

    x_min_d = float(all_ms.min()) * 0.72
    x_max_d = float(all_ms.max()) * 1.35
    y_min_d = min(float(all_ed.min()), b6_ed) - 0.025
    y_max_d = b3_ed + 0.092

    # Soft Pareto sweet-spot tint (Polygon, zero Rectangle)
    utopia_poly = Polygon(
        [(x_min_d, y_min_d), (16.0, y_min_d), (16.0, float(d["par_midpoint_ed"][0]) + 0.014), (x_min_d, float(d["par_midpoint_ed"][0]) + 0.014)],
        closed=True, facecolor=STEEL_TINT, edgecolor="none", alpha=0.52, zorder=0,
    )
    ax_d.add_patch(utopia_poly)

    ax_d.axhline(b3_ed, color=TITANIUM, lw=0.80, ls=":", zorder=2)
    ax_d.text(x_min_d * 1.12, b3_ed + 0.005, f"B3 Ridge ({b3_ed:.2f})", fontsize=7.5, color=TITANIUM, ha="left", va="bottom")
    ax_d.axhline(b6_ed, color=NAVY, lw=0.80, ls="--", alpha=0.72, zorder=2)
    ax_d.text(x_min_d * 1.12, b6_ed - 0.022, f"B6 Bures-OT ({b6_ed:.2f})", fontsize=7.5, color=NAVY, ha="left", va="bottom")

    for skey, lbl, col, mk in [
        ("euler", "Euler", BRONZE, "o"),
        ("midpoint", "Midpoint RK2", STEEL, "D"),
        ("rk4", "RK4", NAVY, "^"),
    ]:
        ms_v = d[f"par_{skey}_ms"]
        ed_v = d[f"par_{skey}_ed"]
        ax_d.plot(ms_v, ed_v, color=col, lw=1.45, marker=mk, markersize=4.2, label=lbl, zorder=5 if skey == "midpoint" else 4)

    # Speedup curved arrow arching cleanly ABOVE the curves right below its label
    ms_eu64 = float(d["par_euler_ms"][-1])
    ed_eu64 = float(d["par_euler_ed"][-1])
    ms_mp1 = float(d["par_midpoint_ms"][0])
    ed_mp1 = float(d["par_midpoint_ed"][0])
    speedup = ms_eu64 / max(ms_mp1, 1e-3)

    ax_d.add_patch(
        FancyArrowPatch(
            (ms_eu64 * 0.94, ed_eu64 + 0.015), (ms_mp1 * 1.15, ed_mp1 + 0.018),
            connectionstyle="arc3,rad=0.30",
            arrowstyle="-|>,head_length=4.2,head_width=2.5",
            color=STEEL, lw=1.25, zorder=7,
        )
    )
    ax_d.text(
        math.sqrt(ms_eu64 * ms_mp1) * 1.06, 1.216,
        rf"{speedup:.0f}$\times$ faster ($K=1$ RK2, 32$\times$ fewer NFEs)",
        fontsize=7.5, color=STEEL, ha="center", va="bottom", path_effects=halo, zorder=8,
    )
    ax_d.annotate(
        "Euler $K=1$",
        xy=(float(d["par_euler_ms"][0]), float(d["par_euler_ed"][0])),
        xytext=(float(d["par_euler_ms"][0]) * 2.1, float(d["par_euler_ed"][0]) - 0.008),
        fontsize=7.5, color=BRONZE,
        arrowprops=dict(arrowstyle="-", color=BRONZE, lw=0.55), zorder=8,
    )

    ax_d.set_xlim(x_min_d, x_max_d)
    ax_d.set_ylim(y_min_d, y_max_d)
    ax_d.set_xlabel("RTX PRO 6000 BF16 latency (ms / cond.)", labelpad=2.2)
    ax_d.set_ylabel("Active unseen test 10D ED", labelpad=2.0)
    ax_d.tick_params(labelsize=7.5, length=2.2, pad=1.6)
    ax_d.legend(
        loc="upper right", frameon=False, handlelength=1.4, handletextpad=0.4,
        ncol=2, columnspacing=0.7, labelspacing=0.18, prop={"family": "serif", "size": 7.5},
    )

    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
