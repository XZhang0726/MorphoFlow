#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Figure 2: Phase 1 True Single-Cell Distributional Transport Benchmark (1.51M Real Cells, 3 Plates).

Nature Double-Column exact physical print width (`7.20 x 5.10 in`), saved without `bbox_inches="tight"`.
Harmonized to `PalC_Cobalt_Titanium` (`#162B4C` Abyssal Cobalt, `#2F557F` Glacier Steel,
`#475569` Brushed Titanium, `#9C6631` Warm Amber-Bronze, `#922B35` Restrained Garnet; 0% green):
  - Panel a: 2D Distributional Pareto Phase Portrait (All-Test ED vs Active Top-50% ED, n=113/57)
             with 95% CI crosshairs, B2 Survival Oracle crosshair, and curved Scratch -> WarmStart arrow.
  - Panel b: Multi-Subspace Connected Slopegraph across 10D Core (Gate 1.1 PASS -11.8% vs B6, p=0.019),
             4D iPSC Core [0,1,2,32], and Full Observed 110D (-21.2% vs B0) with 95% CIs & zero baseline.
  - Panel c: 7 x 6 Normalized Diverging Performance Matrix (% improvement vs B6 Bures-OT on Active 50%)
             via `pcolormesh`, spanning Tail Q10/90 (-7.0%, p=0.013), NucArea-Bin (-13.3%), Env-Density
             (-9.3% vs B6), Multi-RBF MMD (-18.5%), Mean 1D-W1 (-7.3%), and Sliced-W2 (-5.6%).
  - Panel d: Horizontal Directional Dumbbell Uplift (MF-Scratch -> MF-WarmStart) across all 5 real
             unseen viability metrics (n=113 wells, 49 entities), cleanly split into AUROC vs Corr/1-MAE.

100% real disk data from `results_synced/tier1_single_cell_benchmark.json` (zero `np.random`, zero titles).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results_synced/tier1_single_cell_benchmark.json"
FACTORIAL_PATH = ROOT / "results_synced/tier1_single_cell_factorial_ablation_20261228.json"
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig2_SingleCell_OTCFM_Distributional.pdf"
OUT_PNG = OUT_DIR / "Fig2_SingleCell_OTCFM_Distributional.png"

FIG_W, FIG_H = 7.20, 5.10

# Luxury Palette C (`PalC_Cobalt_Titanium`, 0% green/mint/cyan)
NAVY = "#162B4C"       # Deep Abyssal Cobalt
STEEL = "#2F557F"      # Glacier Steel-Blue
TITANIUM = "#475569"   # Brushed Cool Titanium
BRONZE = "#9C6631"     # Muted Warm Amber-Bronze
GARNET = "#922B35"     # Restrained Garnet
INK = "#182230"        # Deep Charcoal-Cobalt Ink
SLATE = "#64748B"      # Muted Titanium-Slate
MID_SLATE = "#94A3B8"  # Silver-Titanium
GRID = "#CBD5E1"       # Brushed Silver-Titanium Hairline
WHISPER = "#EAF0F8"    # Cobalt Frost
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
    """Bold Arial panel tag (only sans-serif element on canvas)."""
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


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    d = json.loads(DATA_PATH.read_text())
    fa = json.loads(FACTORIAL_PATH.read_text()) if FACTORIAL_PATH.exists() else None
    s_all = d["summary_12d_all"]
    s_act = d["summary_12d_active_top50"]
    s_4d = d["summary_4d_ipsc"]
    s_110 = d["summary_full_obs_dims"]
    g_w = d["gates"]["MorphoFlow_WarmStart"]
    viab = d["viability_head_eval"]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)

    # =========================================================================
    # PANEL a: 2D Distributional Pareto Phase Portrait (All vs Active Top-50%)
    # =========================================================================
    add_panel_tag(fig, 0.10, 5.02, "a")
    ax_a = fig.add_axes([0.62 / FIG_W, 2.94 / FIG_H, 2.90 / FIG_W, 1.94 / FIG_H])
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(INK)
    ax_a.spines["bottom"].set_color(INK)

    # Soft Pareto utopia corner tint in Glacier-Steel frost (Polygon, zero Rectangle)
    utopia = Polygon(
        [(0.40, 0.68), (0.74, 0.68), (0.74, 1.18), (0.40, 1.18)],
        closed=True, facecolor=STEEL_FROST, edgecolor="none", alpha=0.62, zorder=0,
    )
    ax_a.add_patch(utopia)

    # B2 Survival Cytotox Oracle reference crosshair
    b2_x = s_all["B2_SurvivalCytotoxOnly"]["energy_dist"]["mean"]
    b2_y = s_act["B2_SurvivalCytotoxOnly"]["energy_dist"]["mean"]
    ax_a.axhline(b2_y, color=GARNET, lw=0.80, ls="--", alpha=0.78, zorder=2)
    ax_a.axvline(b2_x, color=GARNET, lw=0.80, ls="--", alpha=0.78, zorder=2)
    ax_a.scatter([b2_x], [b2_y], s=58, marker="*", facecolor="white", edgecolor=GARNET, lw=0.95, zorder=7)
    ax_a.annotate(
        f"B2 Oracle\n({b2_x:.2f}, {b2_y:.2f})",
        xy=(b2_x, b2_y), xytext=(0.415, 0.85),
        fontsize=7.5, color=GARNET, ha="left", va="center", linespacing=1.06,
        arrowprops=dict(arrowstyle="-", color=GARNET, lw=0.60, shrinkA=1.5, shrinkB=4.0),
        zorder=8,
    )

    # All 8 non-oracle models: prominent CIs on anchor models, muted on others
    specs_a = [
        # (key, label, color, marker, size, ci_lw, ci_alpha, filled)
        ("B0_ZeroShift", "B0 Zero", TITANIUM, "o", 26, 0.55, 0.20, False),
        ("B1_LineDoseMean", "B1 Dose", TITANIUM, "v", 26, 0.55, 0.20, False),
        ("B3_Ridge", "B3 Ridge", NAVY, "o", 30, 0.70, 0.32, False),
        ("B5_MeanVarMLP", "B5 MLP", TITANIUM, "^", 26, 0.55, 0.20, False),
        ("B6_BuresAffineOT", "B6 Bures", NAVY, "^", 38, 0.85, 0.48, True),
        ("B7_MongeGapOT", "B7 Monge", MID_SLATE, "s", 26, 0.55, 0.25, True),
        ("MorphoFlow_Scratch", "MF-Scratch", BRONZE, "s", 40, 0.90, 0.55, True),
        ("MorphoFlow_WarmStart", "MF-WarmStart", STEEL, "D", 54, 1.15, 0.88, True),
    ]

    coords_a: dict[str, tuple[float, float]] = {}
    for key, _, col, mk, sz, ci_lw, ci_a, filled in specs_a:
        xa_m = s_all[key]["energy_dist"]["mean"]
        xa_lo = s_all[key]["energy_dist"]["ci95_lo"]
        xa_hi = s_all[key]["energy_dist"]["ci95_hi"]
        ya_m = s_act[key]["energy_dist"]["mean"]
        ya_lo = s_act[key]["energy_dist"]["ci95_lo"]
        ya_hi = s_act[key]["energy_dist"]["ci95_hi"]
        coords_a[key] = (xa_m, ya_m)

        ax_a.plot([xa_lo, xa_hi], [ya_m, ya_m], color=col, lw=ci_lw, alpha=ci_a, zorder=3)
        ax_a.plot([xa_m, xa_m], [ya_lo, ya_hi], color=col, lw=ci_lw, alpha=ci_a, zorder=3)
        ax_a.scatter(
            [xa_m], [ya_m], s=sz, marker=mk,
            facecolor=col if filled else "white",
            edgecolor="white" if filled else col,
            linewidths=0.65 if filled else 1.0,
            zorder=6 if key.startswith("MorphoFlow") else 5,
        )

    # Curved Warm-Start transport arrow: MF-Scratch -> MF-WarmStart
    sx, sy = coords_a["MorphoFlow_Scratch"]
    wx, wy = coords_a["MorphoFlow_WarmStart"]
    arr_ws = FancyArrowPatch(
        (sx - 0.008, sy - 0.015), (wx + 0.015, wy + 0.012),
        connectionstyle="arc3,rad=-0.26",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=STEEL, lw=1.65, zorder=8,
    )
    ax_a.add_patch(arr_ws)

    # 1-seed WarmStart decoupling diamond along Scratch -> WarmStart trajectory
    if fa is not None:
        ws1_x = float(fa["factorial_ablation_summary"]["WarmStart_UOT"]["one_seed_all_10d"]["energy_dist"]["mean"])
        ws1_y = float(fa["factorial_ablation_summary"]["WarmStart_UOT"]["one_seed_active_10d"]["energy_dist"]["mean"])
        ax_a.scatter(
            [ws1_x], [ws1_y], s=30, marker="D",
            facecolor="white", edgecolor=STEEL, linewidths=1.05, zorder=7,
        )

    # Non-overlapping annotations (carefully placed in clean open quadrants)
    annots_a = [
        ("MorphoFlow_WarmStart", f"MF-WarmStart\n({wx:.2f}, {wy:.2f})", STEEL, (0.415, 1.27), "left", True),
        ("MorphoFlow_Scratch", "MF-Scratch", BRONZE, (0.98, 1.15), "left", True),
        ("B6_BuresAffineOT", "B6 Bures", NAVY, (1.00, 1.32), "left", False),
        ("B3_Ridge", "B3 Ridge", NAVY, (1.00, 1.47), "left", False),
        ("B1_LineDoseMean", "B1", TITANIUM, (0.65, 1.54), "right", False),
        ("B0_ZeroShift", "B0", TITANIUM, (0.68, 1.72), "right", False),
        ("B5_MeanVarMLP", "B5", TITANIUM, (0.89, 1.74), "center", False),
        ("B7_MongeGapOT", "B7 Monge", SLATE, (1.06, 1.82), "center", False),
    ]
    for key, txt, col, (tx, ty), ha_a, is_bold in annots_a:
        px, py = coords_a[key]
        bbox_kw = dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.4) if key == "MorphoFlow_WarmStart" else None
        ax_a.annotate(
            txt, xy=(px, py), xytext=(tx, ty),
            fontsize=7.5, color=col, ha=ha_a, va="center",
            fontweight="bold" if is_bold else "normal",
            linespacing=1.06,
            bbox=bbox_kw,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.80, shrinkA=1.5, shrinkB=4.0),
            zorder=9,
        )

    # Headline Gate 1.2 statistical badge + factorial decoupling summary in clean lower-right sky
    p_act = g_w["gate_1_2_vs_B3_mean_shift"]["active_top50_energy_dist"]["p_one_sided"]
    red_act = g_w["gate_1_2_vs_B3_mean_shift"]["active_top50_energy_dist"]["rel_reduction"] * 100.0
    if fa is not None:
        fs = fa["factorial_ablation_summary"]
        ws1_x = float(fs["WarmStart_UOT"]["one_seed_all_10d"]["energy_dist"]["mean"])
        ws1_y = float(fs["WarmStart_UOT"]["one_seed_active_10d"]["energy_dist"]["mean"])
        sc3_x = float(fs["Scratch_UOT"]["three_ens_all_10d"]["energy_dist"]["mean"])
        sc3_y = float(fs["Scratch_UOT"]["three_ens_active_10d"]["energy_dist"]["mean"])
        bo3_x = float(fs["WarmStart_BalOT"]["three_ens_all_10d"]["energy_dist"]["mean"])
        bo3_y = float(fs["WarmStart_BalOT"]["three_ens_active_10d"]["energy_dist"]["mean"])
        ax_a.text(
            1.205, 1.024,
            f"$-{red_act:.1f}\\%$ Act. vs B3 ($P={p_act:.4f}$)",
            fontsize=6.4, fontweight="bold", color=STEEL, ha="right", va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.18), zorder=8,
        )
        ax_a.text(
            1.205, 0.736,
            f"$\\diamond$ 1-seed WS: ({ws1_x:.2f}, {ws1_y:.2f})\n"
            f"3-Ens Scratch: ({sc3_x:.2f}, {sc3_y:.2f})\n"
            f"3-Ens Bal-OT: ({bo3_x:.2f}, {bo3_y:.2f})",
            fontsize=6.1, color=TITANIUM, ha="right", va="bottom", linespacing=1.13,
            bbox=dict(facecolor="white", edgecolor=GRID, lw=0.45, boxstyle="round,pad=0.17", alpha=0.94),
            zorder=8,
        )
    else:
        ax_a.text(
            1.20, 0.75,
            f"WarmStart vs B3:\n$-{red_act:.1f}\\%$ Act. ED\n($P = {p_act:.4f}$)",
            fontsize=7.5, fontweight="bold", color=STEEL, ha="right", va="bottom", linespacing=1.10,
        )
    ax_a.text(0.605, 1.89, "Lower-left = better", fontsize=7.5, color=TITANIUM, ha="left", va="top", style="italic")

    ax_a.set_xlim(0.40, 1.22)
    ax_a.set_ylim(0.68, 1.95)
    ax_a.set_xticks([0.5, 0.7, 0.9, 1.1])
    ax_a.set_yticks([0.8, 1.1, 1.4, 1.7])
    ax_a.set_xlabel("All-Test Energy Distance ($n=113$)", fontsize=8.0)
    ax_a.set_ylabel("Active 50% Energy Distance ($n=57$)", fontsize=8.0)

    # =========================================================================
    # PANEL b: Multi-Subspace Connected Slopegraph (10D -> 4D -> 110D)
    # =========================================================================
    add_panel_tag(fig, 3.66, 5.02, "b")
    ax_b = fig.add_axes([4.22 / FIG_W, 2.94 / FIG_H, 2.86 / FIG_W, 1.94 / FIG_H])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(INK)
    ax_b.spines["bottom"].set_color(INK)

    sub_xs = np.array([0.0, 1.0, 2.0])
    for xv in sub_xs:
        ax_b.axvline(xv, color=GRID, lw=0.55, ls=":", zorder=1)

    def _get_mse(model_key: str) -> tuple[list[float], list[float], list[float], list[float]]:
        xs_m, ys_m, lo_m, hi_m = [], [], [], []
        src_list = [
            (0.0, s_all.get(model_key, {}).get("mean_mse")),
            (1.0, s_4d.get(model_key, {}).get("mean_mse")),
            (2.0, s_110.get(model_key, {}).get("full_mean_mse")),
        ]
        for xp, rec in src_list:
            if rec is not None:
                xs_m.append(xp)
                ys_m.append(rec["mean"])
                lo_m.append(rec["ci95_lo"])
                hi_m.append(rec["ci95_hi"])
        return xs_m, ys_m, lo_m, hi_m

    # Translucent Glacier-Steel Warm-Start lift ribbon between MF-Scratch and MF-WarmStart
    xs_s, ys_s, _, _ = _get_mse("MorphoFlow_Scratch")
    xs_w, ys_w, _, _ = _get_mse("MorphoFlow_WarmStart")
    ax_b.fill_between(xs_w, ys_w, ys_s, color=STEEL, alpha=0.14, zorder=2)

    slope_specs = [
        # (key, label, color, ls, lw, mk, sz, dx, filled, ci_alpha)
        ("B0_ZeroShift", "B0 Zero", TITANIUM, "--", 1.10, "o", 24, -0.09, False, 0.25),
        ("B3_Ridge", "B3 Ridge", MID_SLATE, ":", 1.15, "o", 22, -0.045, False, 0.28),
        ("B6_BuresAffineOT", "B6 Bures", NAVY, "-", 1.35, "^", 30, 0.0, True, 0.48),
        ("MorphoFlow_Scratch", "MF-Scratch", BRONZE, "-", 1.45, "s", 30, +0.045, True, 0.52),
        ("MorphoFlow_WarmStart", "MF-WarmStart", STEEL, "-", 2.10, "D", 42, +0.09, True, 0.88),
    ]

    for mkey, mlbl, col, ls, lw, mk, sz, dx, filled, ci_a in slope_specs:
        xm, ym, lom, him = _get_mse(mkey)
        x_d = np.array(xm) + dx
        ax_b.plot(x_d, ym, color=col, ls=ls, lw=lw, zorder=4 if mkey == "MorphoFlow_WarmStart" else 3)
        for xi, yi, loi, hii in zip(x_d, ym, lom, him):
            ax_b.plot([xi, xi], [loi, hii], color=col, lw=0.85 if mkey == "MorphoFlow_WarmStart" else 0.65, alpha=ci_a, zorder=3)
        ax_b.scatter(
            x_d, ym, s=sz, marker=mk,
            facecolor=col if filled else "white",
            edgecolor="white" if filled else col,
            linewidths=0.60 if filled else 0.95,
            label=mlbl, zorder=6 if mkey == "MorphoFlow_WarmStart" else 5,
        )

    # Exact values on MF-WarmStart across all 3 subspaces (zero overlap!)
    ax_b.text(0.18, ys_w[0] - 0.045, f"{ys_w[0]:.3f}", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="top")
    ax_b.text(1.04, 0.295, f"{ys_w[1]:.3f}", fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="top")
    ax_b.text(2.16, ys_w[2] - 0.005, f"{ys_w[2]:.3f}", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="center")

    # End-of-line lift callout on 110D & Gate 1.1 PASS badge in clean lower zone
    p_g11 = g_w["gate_1_1_mean_noninferiority"]["p_one_sided"]
    r_g11 = g_w["gate_1_1_mean_noninferiority"]["rel_reduction"] * 100.0
    red_110 = (1.0 - ys_w[2] / s_110["B0_ZeroShift"]["full_mean_mse"]["mean"]) * 100.0
    ax_b.text(
        -0.24, 0.045,
        f"G1.1 PASS: $-{r_g11:.1f}\\%$ vs B6 ($P = {p_g11:.4f}$)",
        fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="bottom",
    )
    ax_b.text(
        2.06, 0.565,
        f"$-{red_110:.1f}\\%$\nvs B0",
        fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="bottom", linespacing=1.06,
    )
    # Subtle downward arrow from B0/Scratch 110D cluster toward MF-WarmStart
    arr_110 = FancyArrowPatch(
        (2.06, 0.555), (2.09, ys_w[2] + 0.145),
        arrowstyle="-|>,head_length=3.5,head_width=2.0",
        color=STEEL, lw=0.85, ls="--", zorder=5,
    )
    ax_b.add_patch(arr_110)

    ax_b.set_xticks(sub_xs)
    ax_b.set_xticklabels(["10D Core\n(Gate 1.1)", "4D iPSC\n[0,1,2,32]", "110D Full\nObserved"], fontsize=7.5)
    ax_b.set_xlim(-0.30, 2.52)
    ax_b.set_ylim(0.0, 0.94)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_ylabel("Single-Cell Mean MSE", fontsize=8.0)
    ax_b.legend(
        frameon=False, fontsize=7.5, ncol=3, loc="upper center",
        bbox_to_anchor=(0.50, 1.06), handlelength=0.90, columnspacing=0.45, labelspacing=0.18,
    )

    # =========================================================================
    # PANEL c: 7 x 6 Normalized Diverging Performance Matrix (% vs B6 Bures)
    # =========================================================================
    add_panel_tag(fig, 0.10, 2.40, "c")
    ax_c = fig.add_axes([0.86 / FIG_W, 0.44 / FIG_H, 2.66 / FIG_W, 1.62 / FIG_H])

    models_c = [
        ("B0_ZeroShift", "B0 Zero"),
        ("B3_Ridge", "B3 Ridge"),
        ("B5_MeanVarMLP", "B5 MLP"),
        ("B6_BuresAffineOT", "B6 Bures"),
        ("B7_MongeGapOT", "B7 Monge"),
        ("MorphoFlow_Scratch", "MF-Scratch"),
        ("MorphoFlow_WarmStart", "MF-WarmStart"),
    ]
    metrics_c = [
        ("quantile_mae_tails_q10_q90", "Tail\nQ10/90"),
        ("nuc_state_stratified_shift_mse", "NucArea\nBin"),
        ("state_stratified_shift_mse", "Env\nDens."),
        ("multi_rbf_mmd", "RBF\nMMD"),
        ("mean_1d_w1", "Mean\n1D-W1"),
        ("sliced_w2", "Sliced\nW2"),
    ]

    n_rows = len(models_c)
    n_cols = len(metrics_c)
    raw_mat = np.zeros((n_rows, n_cols), dtype=float)
    pct_mat = np.zeros((n_rows, n_cols), dtype=float)

    b6_ref = [s_act["B6_BuresAffineOT"][mk]["mean"] for mk, _ in metrics_c]
    for ri, (mkey, _) in enumerate(models_c):
        for ci, (metk, _) in enumerate(metrics_c):
            val = float(s_act[mkey][metk]["mean"])
            raw_mat[ri, ci] = val
            # Positive = better (lower error than B6), Negative = worse than B6
            pct_mat[ri, ci] = (b6_ref[ci] - val) / b6_ref[ci] * 100.0

    # PalC Diverging colormap: Restrained Garnet <-> Alabaster <-> Glacier Steel / Abyssal Cobalt
    cmap_div = mcolors.LinearSegmentedColormap.from_list(
        "palc_div_fig2",
        [(0.0, GARNET), (0.28, "#CFA0A4"), (0.50, ICE), (0.74, "#7B9EC2"), (1.0, NAVY)],
    )
    x_edges = np.arange(n_cols + 1)
    y_edges = np.arange(n_rows + 1)
    # Reverse rows so B0 is top (y=6..7) and MF-Warm is bottom (y=0..1)
    mesh = ax_c.pcolormesh(
        x_edges, y_edges, pct_mat[::-1, :],
        cmap=cmap_div, vmin=-20.0, vmax=+20.0,
        edgecolors="white", linewidth=1.1, zorder=2,
    )

    # Crisp separator line above MF-WarmStart row (y = 1.0)
    ax_c.axhline(1.0, color=INK, lw=0.95, zorder=5)

    # Exact values inside every cell; bold best non-oracle per column
    best_row_per_col = np.argmin(raw_mat, axis=0)
    for ri in range(n_rows):
        y_plot = (n_rows - 1 - ri) + 0.5
        for ci in range(n_cols):
            val = raw_mat[ri, ci]
            pct = pct_mat[ri, ci]
            is_best = (ri == best_row_per_col[ci])
            is_mfw = (ri == n_rows - 1)
            txt = f".{int(round(val * 1000)):03d}" if val < 1.0 else f"{val:.2f}"
            if is_best:
                txt = txt + "*"
            txt_col = _cell_text_color(cmap_div, -20.0, +20.0, pct)
            ax_c.text(
                ci + 0.5, y_plot, txt,
                fontsize=7.5,
                fontweight="bold" if (is_best or is_mfw) else "normal",
                color=txt_col, ha="center", va="center", zorder=6,
            )

    ax_c.set_xticks(np.arange(n_cols) + 0.5)
    ax_c.set_xticklabels([lbl for _, lbl in metrics_c], fontsize=7.5)
    ax_c.set_yticks(np.arange(n_rows) + 0.5)
    ax_c.set_yticklabels([lbl for _, lbl in models_c][::-1], fontsize=7.5)
    ax_c.tick_params(length=0, pad=2.5)
    for sp in ax_c.spines.values():
        sp.set_visible(False)

    # Highlight MF-Warm y-tick label in bold Glacier Steel
    ax_c.get_yticklabels()[0].set_color(STEEL)
    ax_c.get_yticklabels()[0].set_fontweight("bold")

    # Compact horizontal colorbar cleanly above matrix
    cax = fig.add_axes([0.86 / FIG_W, 2.13 / FIG_H, 0.94 / FIG_W, 0.085 / FIG_H])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_ticks([-15, 0, 15])
    cb.set_ticklabels(["+15% err", "B6", "$-15\\%$"])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.tick_params(labelsize=7.5, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.45)

    p_tail = g_w["gate_1_3_vs_B6_gaussian_bures_ot"]["active_top50_tail_q10_q90"]["p_one_sided"]
    r_tail = g_w["gate_1_3_vs_B6_gaussian_bures_ot"]["active_top50_tail_q10_q90"]["rel_reduction"] * 100.0
    mmd_gain = pct_mat[-1, 3]
    fig.text(
        3.53 / FIG_W, 2.23 / FIG_H,
        f"Tail $-{r_tail:.1f}\\%$ ($P = {p_tail:.3f}$), MMD $-{mmd_gain:.1f}\\%$",
        fontsize=7.5, fontweight="bold", color=STEEL, ha="right", va="center",
    )

    # =========================================================================
    # PANEL d: Horizontal Directional Dumbbell Uplift (5 Viability Metrics)
    # =========================================================================
    add_panel_tag(fig, 3.66, 2.40, "d")
    ax_d = fig.add_axes([4.86 / FIG_W, 0.48 / FIG_H, 2.22 / FIG_W, 1.72 / FIG_H])
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.spines["left"].set_color(INK)
    ax_d.spines["bottom"].set_color(INK)

    vs = viab["MorphoFlow_Scratch"]
    vw = viab["MorphoFlow_WarmStart"]

    # Cleanly split AUROC rows (top) from Survival / Correlation rows (bottom)
    items_d = [
        # (y_pos, label, v_scratch, v_warm, is_auroc)
        (4.15, "Severe Tox\n(<0.50)", vs["auroc_tox_lt_050"], vw["auroc_tox_lt_050"], True),
        (3.15, "Mod. Tox\n(<0.70)", vs["auroc_tox_lt_070"], vw["auroc_tox_lt_070"], True),
        (1.85, "Survival\n(1 - MAE)", 1.0 - vs["mae"], 1.0 - vw["mae"], False),
        (0.95, "Entity\nSpearman $\\rho$", vs["spearman_entity"], vw["spearman_entity"], False),
        (0.05, "Cond.\nSpearman $\\rho$", vs["spearman_cond"], vw["spearman_cond"], False),
    ]

    # Shaded AUROC chance zone [0.22, 0.50] ONLY across top AUROC block (y=2.50..4.68)
    chance_poly = Polygon(
        [(0.22, 2.50), (0.50, 2.50), (0.50, 4.68), (0.22, 4.68)],
        closed=True, facecolor=GARNET_FROST, edgecolor="none", alpha=0.82, zorder=0,
    )
    ax_d.add_patch(chance_poly)
    ax_d.plot([0.50, 0.50], [2.50, 4.68], color=GARNET, lw=0.80, ls="--", zorder=2)
    ax_d.text(0.36, 3.65, "Chance\n(0.50)", fontsize=7.5, color=GARNET, ha="center", va="center", linespacing=1.05)

    # Horizontal divider separating AUROC from Survival / Spearman
    ax_d.axhline(2.50, color=GRID, lw=0.80, ls="--", zorder=2)
    ax_d.text(0.53, 4.58, "AUROC", fontsize=7.5, color=TITANIUM, ha="left", va="top", style="italic")
    ax_d.text(0.25, 2.38, "Corr. / Accuracy", fontsize=7.5, color=TITANIUM, ha="left", va="top", style="italic")

    for yi, _, v1, v2, _ in items_d:
        ax_d.plot([0.22, 1.13], [yi, yi], color=ICE, lw=6.5, zorder=1)
        arr_d = FancyArrowPatch(
            (v1 + 0.014, yi), (v2 - 0.014, yi),
            arrowstyle="-|>,head_length=3.4,head_width=2.0",
            color=STEEL, lw=1.45, zorder=4,
        )
        ax_d.add_patch(arr_d)
        ax_d.scatter([v1], [yi], s=32, facecolor="white", edgecolor=BRONZE, linewidths=1.1, zorder=5)
        ax_d.scatter([v2], [yi], s=44, marker="D", facecolor=STEEL, edgecolor="white", linewidths=0.55, zorder=6)

        # Left value (Scratch) & Right value (WarmStart + delta) with zero collision
        ax_d.text(v1 - 0.028, yi, f"{v1:.3f}", fontsize=7.5, color=TITANIUM, ha="right", va="center")
        ax_d.text(v2 + 0.026, yi, f"{v2:.3f}", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="center")
        delta = v2 - v1
        ax_d.text((v1 + v2) * 0.5, yi + 0.25, f"$+{delta:.3f}$", fontsize=7.5, color=NAVY, ha="center", va="bottom")

    # Compact legend in open lower-right pocket (x=0.72..1.12, y=0.0..1.25)
    ax_d.scatter([0.74], [0.85], s=26, facecolor="white", edgecolor=BRONZE, linewidths=1.0, zorder=6)
    ax_d.text(0.79, 0.85, "MF-Scratch", fontsize=7.5, color=INK, ha="left", va="center")
    ax_d.scatter([0.74], [0.35], s=34, marker="D", facecolor=STEEL, edgecolor="white", linewidths=0.5, zorder=6)
    ax_d.text(0.79, 0.35, "MF-WarmStart", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="center")

    ax_d.set_yticks([r[0] for r in items_d])
    ax_d.set_yticklabels([r[1] for r in items_d], fontsize=7.5)
    ax_d.set_xlim(0.22, 1.13)
    ax_d.set_ylim(-0.45, 4.78)
    ax_d.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("Unseen Viability Score ($n=113$ test conditions)", fontsize=8.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=450)
    plt.close(fig)
    print(f"[DONE] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
