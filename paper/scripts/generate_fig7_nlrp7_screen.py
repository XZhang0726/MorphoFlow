#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy", "pandas", "pyarrow", "scipy"]
# ///
"""Figure 7: Air-Gapped NLRP7-R693Q Virtual Screen, Horizon Dose Strips, & Orthogonal L1000 Bridge.

Nature Double-Column exact physical print width (`7.20 x 5.30 in`), zero-bar-chart redesign,
saved without `bbox_inches="tight"`.
Harmonized to `PalC_Cobalt_Titanium` (`#162B4C` Abyssal Cobalt, `#2F557F` Glacier Steel,
`#475569` Brushed Titanium, `#9C6631` Warm Amber-Bronze, `#922B35` Restrained Garnet; 0% green).
100% real disk data from `results_synced/phase4_virtual_screen/`:
  - Panel a: 2D KDE-Contoured Pareto Frontier + Slim Marginal Densities across 6,652 clinical drugs
             (5,550 safe non-CAD, 928 CAD strict exclusions, 174 blocked tox/overshoot),
             highlighting upper-right safe Pareto frontier and 5 clinical/control callouts.
  - Panel b: 5-Track Stacked Shared-X Diverging-Area Horizon Dose Strips (0.01-30 uM, 24 doses)
             for MitoQ (1.31 uM*), (R)-Rolipram, Pramipexole, Cladribine, and Dasatinib (unclipping -0.864).
  - Panel c: Signed Parallel Organelle Profile (NucArea, NucEcc, NucSol, PeriMito) showing WT ideal
             envelope, MitoQ +/- 5-ensemble SD error bars, opposing SDHB & MTOR KO trajectories,
             physically terminating at the Garnet-hatched Lyso = NaN Air-Gap boundary.
  - Panel d: Iso-Contoured Orthogonal 2D Dual-Modal Bridge (n=1,061 safe drugs, n=34 Q1 hits) +
             Slim Marginal KDEs proving empirical imaging-transcriptomic orthogonality.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MORPHOFLOW_PHASE4_DIR", str(ROOT / "results_synced" / "phase4_virtual_screen")))
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig7_Translational_NLRP7_Screen_and_Bridge.pdf"
OUT_PNG = OUT_DIR / "Fig7_Translational_NLRP7_Screen_and_Bridge.png"

FIG_W, FIG_H = 7.20, 5.30

# Luxury Palette C (`PalC_Cobalt_Titanium`, 0% green/mint/cyan)
NAVY = "#162B4C"       # Deep Abyssal Cobalt
STEEL = "#2F557F"      # Glacier Steel-Blue
TITANIUM = "#475569"   # Brushed Cool Titanium
BRONZE = "#9C6631"     # Muted Warm Amber-Bronze
GARNET = "#922B35"     # Restrained Garnet
INK = "#182230"        # Deep Charcoal-Cobalt Ink
SLATE = "#64748B"      # Muted Titanium-Slate
WHISPER = "#EAF0F8"    # Cobalt Frost
STEEL_FROST = "#E6EEF6"
GARNET_FROST = "#F7ECEE"
ICE = "#F8FAFC"
GRID = "#CBD5E1"

STYLE_RCPARAMS = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "font.sans-serif": ["Arial", "Helvetica"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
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
    """Place a Nature-style bold Arial 11 pt panel tag (ONLY sans-serif element)."""
    fig.text(
        x_in / FIG_W, y_in / FIG_H, tag,
        ha="left", va="top",
        fontsize=11.0, fontweight="bold",
        fontfamily="sans-serif", color="#111827",
    )


def style_clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, width=0.60, length=2.8)


def compute_2d_kde_grid(
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    nx: int = 90,
    ny: int = 90,
    bw_factor: float = 1.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kde = gaussian_kde(np.vstack([x, y]))
    kde.set_bandwidth(kde.scotts_factor() * bw_factor)
    xg = np.linspace(xlim[0], xlim[1], nx)
    yg = np.linspace(ylim[0], ylim[1], ny)
    Xg, Yg = np.meshgrid(xg, yg)
    Zg = kde(np.vstack([Xg.ravel(), Yg.ravel()])).reshape(Xg.shape)
    pt_dens = kde(np.vstack([x, y]))
    return Xg, Yg, Zg, pt_dens


def compute_upper_right_pareto(surv: np.ndarray, rescue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact non-dominated upper-right Pareto step envelope over safe drugs."""
    order = np.argsort(-surv)
    sx = surv[order]
    sy = rescue[order]
    px: list[float] = []
    py: list[float] = []
    best_y = -1e9
    for xv, yv in zip(sx, sy):
        if yv > best_y + 1e-9:
            if px:
                px.append(float(xv))
                py.append(float(best_y))
            px.append(float(xv))
            py.append(float(yv))
            best_y = float(yv)
    px.append(0.80)
    py.append(float(best_y))
    return np.array(px), np.array(py)


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    rep = json.loads((DATA_DIR / "phase4_translational_report.json").read_text())
    dr = pd.read_parquet(DATA_DIR / "phase4_drug_screen_pareto.parquet")
    curves = pd.read_parquet(DATA_DIR / "phase4_top_drug_dose_curves_24pt.parquet")
    bridge = pd.read_parquet(DATA_DIR / "phase4_dual_modal_imaging_x_l1000_bridge.parquet")

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)

    # =========================================================================
    # PANEL a: 2D KDE-Contoured Pareto Frontier + Slim Marginal Densities
    # =========================================================================
    add_panel_tag(fig, 0.10, 5.20, "a")
    ax_a = fig.add_axes([0.62 / FIG_W, 3.04 / FIG_H, 2.52 / FIG_W, 1.74 / FIG_H])
    ax_a_top = fig.add_axes([0.62 / FIG_W, 4.82 / FIG_H, 2.52 / FIG_W, 0.28 / FIG_H])
    ax_a_rgt = fig.add_axes([3.18 / FIG_W, 3.04 / FIG_H, 0.28 / FIG_W, 1.74 / FIG_H])
    style_clean_axes(ax_a)

    is_safe = dr["pass_all_guardrails"].to_numpy(dtype=bool)
    is_cad = dr["flag_cad_strict"].to_numpy(dtype=float) > 0.5
    is_blk = (~is_safe) & (~is_cad)

    x_safe = dr.loc[is_safe, "pred_survival_ratio"].to_numpy(dtype=float)
    y_safe = dr.loc[is_safe, "rescue_frac"].to_numpy(dtype=float)
    x_cad = dr.loc[is_cad, "pred_survival_ratio"].to_numpy(dtype=float)
    y_cad = dr.loc[is_cad, "rescue_frac"].to_numpy(dtype=float)
    x_blk = dr.loc[is_blk, "pred_survival_ratio"].to_numpy(dtype=float)
    y_blk = dr.loc[is_blk, "rescue_frac"].to_numpy(dtype=float)

    xlim_a = (0.54, 1.005)
    ylim_a = (-0.34, 0.49)
    Xa, Ya, Za, dens_safe = compute_2d_kde_grid(x_safe, y_safe, xlim_a, ylim_a, bw_factor=1.05)
    z_max_a = float(Za.max())
    levels_a = z_max_a * np.array([0.05, 0.14, 0.30, 0.52, 0.78, 1.001])

    _, _, Zcad, _ = compute_2d_kde_grid(x_cad, y_cad, xlim_a, ylim_a, bw_factor=1.10)
    kde_safe_eval = gaussian_kde(np.vstack([x_safe, y_safe]))
    kde_safe_eval.set_bandwidth(kde_safe_eval.scotts_factor() * 1.05)
    dens_cad_in_safe = kde_safe_eval(np.vstack([x_cad, y_cad]))

    # De-blobbed safe drug iso-contour density in PalC Ice-Silver -> Glacier Steel -> Abyssal Cobalt
    cmap_a = mcolors.LinearSegmentedColormap.from_list(
        "palc_safe_cobalt_iso", ["#F1F5FA", "#DCE6F2", "#8EAAC8", "#4A749E", NAVY]
    )
    ax_a.contourf(Xa, Ya, Za, levels=levels_a, cmap=cmap_a, alpha=0.84, zorder=2.0)
    ax_a.contour(Xa, Ya, Za, levels=levels_a[:-1], colors=NAVY, linewidths=0.60, alpha=0.78, zorder=2.8)
    ax_a.contour(
        Xa, Ya, Zcad, levels=[0.42 * float(Zcad.max())],
        colors=[BRONZE], linestyles="--", linewidths=0.80, alpha=0.85, zorder=3.4,
    )

    is_outer_safe = dens_safe < (0.14 * z_max_a)
    is_outer_cad = dens_cad_in_safe < (0.30 * z_max_a)
    ax_a.scatter(
        x_blk, y_blk, s=5.0, color=GRID, alpha=0.60, rasterized=True,
        label=f"Blocked ({int(is_blk.sum())})", zorder=1.8,
    )
    ax_a.scatter(
        x_cad[is_outer_cad], y_cad[is_outer_cad], s=6.0, facecolor="none", edgecolor=BRONZE,
        lw=0.55, alpha=0.72, rasterized=True, label=f"CAD excl. ({int(is_cad.sum())})", zorder=3.1,
    )
    ax_a.scatter(
        x_safe[is_outer_safe], y_safe[is_outer_safe], s=5.5, color=NAVY, alpha=0.52,
        rasterized=True, label=f"Pass filters ({int(is_safe.sum()):,})", zorder=3.2,
    )

    # Exact Safe Pareto Frontier Envelope + Gate lines
    px_par, py_par = compute_upper_right_pareto(x_safe, y_safe)
    ax_a.plot(px_par, py_par, color=STEEL, lw=1.35, ls="-", label="Pareto front.", zorder=5.0)
    ax_a.axvline(0.80, color=GARNET, lw=0.80, ls="--", zorder=3.5)
    ax_a.axhline(0.00, color=TITANIUM, lw=0.55, ls=":", zorder=2.0)

    annots_a = [
        ("thiostrepton", "Thiostrepton", STEEL, (0.780, 0.438), "right"),
        ("mitoquinone", "MitoQ (#10)", STEEL, (0.555, 0.345), "left"),
        ("iguratimod", "Iguratimod", NAVY, (0.918, 0.438), "center"),
        ("amiodarone", "Amiodarone\n(CAD)", BRONZE, (0.555, 0.205), "left"),
        ("sirolimus", "Sirolimus\n(Ecc block)", GARNET, (0.555, 0.058), "left"),
    ]
    for nm, lbl, col, (tx, ty), ha_a in annots_a:
        sub = dr.loc[dr["pert_iname"].str.lower() == nm]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        x0, y0 = float(r["pred_survival_ratio"]), float(r["rescue_frac"])
        ax_a.scatter([x0], [y0], s=26, color=col, edgecolor=INK, lw=0.60, zorder=8)
        ax_a.annotate(
            lbl, xy=(x0, y0), xytext=(tx, ty),
            fontsize=7.5, color=col, ha=ha_a, va="center",
            fontweight="bold" if col == STEEL else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1.5, shrinkB=2.5),
            zorder=9,
        )

    ax_a.set_xlim(*xlim_a)
    ax_a.set_ylim(*ylim_a)
    ax_a.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_yticks([-0.3, -0.1, 0.0, 0.2, 0.4])
    ax_a.set_xlabel("Predicted Survival Ratio", fontsize=8.0)
    ax_a.set_ylabel(r"$\mathit{NLRP7}$-R693Q 4D Rescue", fontsize=8.0)
    ax_a.legend(
        frameon=False, fontsize=7.5, loc="lower left",
        markerscale=1.3, handlelength=0.95, handletextpad=0.30, labelspacing=0.18, borderaxespad=0.15,
    )

    # Slim Top & Right Marginal KDEs for Panel a
    xg_m = np.linspace(xlim_a[0], xlim_a[1], 160)
    for arr_x, col_m, fill_a, ls_m in (
        (x_safe, NAVY, 0.24, "-"),
        (x_cad, BRONZE, 0.0, "--"),
        (x_blk, TITANIUM, 0.0, ":"),
    ):
        kd_x = gaussian_kde(arr_x)(xg_m)
        kd_x /= max(float(kd_x.max()), 1e-8)
        if fill_a > 0:
            ax_a_top.fill_between(xg_m, 0.0, kd_x, color=col_m, alpha=fill_a)
        ax_a_top.plot(xg_m, kd_x, color=col_m, lw=0.90, ls=ls_m)
    ax_a_top.axvline(0.80, color=GARNET, lw=0.70, ls="--")
    ax_a_top.set_xlim(*xlim_a)
    ax_a_top.set_ylim(0.0, 1.12)
    ax_a_top.axis("off")

    yg_m = np.linspace(ylim_a[0], ylim_a[1], 160)
    for arr_y, col_m, fill_a, ls_m in (
        (y_safe, NAVY, 0.24, "-"),
        (y_cad, BRONZE, 0.0, "--"),
    ):
        kd_y = gaussian_kde(arr_y)(yg_m)
        kd_y /= max(float(kd_y.max()), 1e-8)
        if fill_a > 0:
            ax_a_rgt.fill_betweenx(yg_m, 0.0, kd_y, color=col_m, alpha=fill_a)
        ax_a_rgt.plot(kd_y, yg_m, color=col_m, lw=0.90, ls=ls_m)
    ax_a_rgt.axhline(0.0, color=TITANIUM, lw=0.55, ls=":")
    ax_a_rgt.set_xlim(0.0, 1.12)
    ax_a_rgt.set_ylim(*ylim_a)
    ax_a_rgt.axis("off")

    # =========================================================================
    # PANEL b: 5-Track Stacked Shared-X Diverging-Area Horizon Dose Strips
    # =========================================================================
    add_panel_tag(fig, 3.66, 5.20, "b")

    track_specs = [
        ("mitoquinone", "MitoQ", STEEL, (-0.25, 0.39), [0.0, 0.3], (0.013, 0.28), "left"),
        ("(r)-(-)-rolipram", "(R)-Rolipram", NAVY, (-0.25, 0.39), [0.0, 0.3], (8.20, 0.27), "right"),
        ("pramipexole", "Pramipexole", STEEL, (-0.25, 0.39), [0.0, 0.3], (8.20, 0.27), "right"),
        ("cladribine", "Cladribine (ref)", TITANIUM, (-0.25, 0.39), [0.0, 0.3], (0.013, 0.27), "left"),
        ("dasatinib", "Dasatinib (ref)", GARNET, (-1.00, 0.14), [-0.8, -0.4, 0.0], (0.013, -0.72), "left"),
    ]

    x_b_left = 4.30
    w_b = 2.76
    h_strip = 0.345
    gap_strip = 0.072
    y_top_first = 4.74

    for idx, (nm, lbl_b, col_b, ylim_tr, yticks_tr, (lx_b, ly_b), ha_tr) in enumerate(track_specs):
        y0_tr = y_top_first - idx * (h_strip + gap_strip)
        ax_tr = fig.add_axes([x_b_left / FIG_W, y0_tr / FIG_H, w_b / FIG_W, h_strip / FIG_H])
        style_clean_axes(ax_tr)

        sub = curves.loc[curves["pert_iname"].str.lower() == nm].sort_values("dose_uM")
        d_arr = sub["dose_uM"].to_numpy(dtype=float)
        r_arr = sub["rescue_frac"].to_numpy(dtype=float)

        # Shared >10 uM supraphysiological margin band (via Polygon, 0 Rectangle calls)
        ax_tr.add_patch(Polygon(
            [(10.0, ylim_tr[0]), (34.0, ylim_tr[0]), (34.0, ylim_tr[1]), (10.0, ylim_tr[1])],
            closed=True, facecolor=GARNET_FROST, edgecolor="none", alpha=0.72, zorder=1,
        ))
        ax_tr.axvline(10.0, color=GARNET, lw=0.70, ls="--", zorder=2)
        ax_tr.axhline(0.0, color=TITANIUM, lw=0.55, ls=":", zorder=2)

        # Clean single-tier diverging area fill: Glacier Steel / Cobalt (>=0) vs Bronze / Garnet (<=0)
        pos_col = STEEL if col_b == STEEL else NAVY
        neg_col = GARNET if nm == "dasatinib" else BRONZE
        ax_tr.fill_between(
            d_arr, 0.0, r_arr,
            where=(r_arr >= 0.0), interpolate=True, color=pos_col, alpha=0.28, zorder=2.5,
        )
        ax_tr.fill_between(
            d_arr, 0.0, r_arr,
            where=(r_arr <= 0.0), interpolate=True, color=neg_col, alpha=0.30, zorder=2.5,
        )
        ax_tr.plot(d_arr, r_arr, color=col_b, lw=1.30, zorder=4)

        if nm == "mitoquinone":
            ok_p = (sub["dose_uM"] <= 10.05) & (sub["pred_survival_ratio"] >= 0.80)
            b_row = sub.loc[ok_p].sort_values("rescue_frac", ascending=False).iloc[0]
            opt_d, opt_r = float(b_row["dose_uM"]), float(b_row["rescue_frac"])
            ax_tr.scatter([opt_d], [opt_r], s=26, marker="D", facecolor=STEEL, edgecolor=INK, lw=0.55, zorder=6)
            ax_tr.text(
                opt_d * 0.60, opt_r - 0.01, f"{opt_d:.2f} $\\mu$M*",
                fontsize=7.5, color=STEEL, fontweight="bold", ha="right", va="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.3), zorder=7,
            )
            ax_tr.text(
                18.5, ylim_tr[1] + 0.03, r"$>10\,\mu$M",
                fontsize=7.5, color=GARNET, ha="center", va="bottom", clip_on=False, zorder=7,
            )
        elif nm == "dasatinib":
            mn_row = sub.sort_values("rescue_frac", ascending=True).iloc[0]
            md_x, md_y = float(mn_row["dose_uM"]), float(mn_row["rescue_frac"])
            ax_tr.scatter([md_x], [md_y], s=24, marker="v", facecolor=GARNET, edgecolor=INK, lw=0.55, zorder=6)
            ax_tr.annotate(
                f"{md_y:.3f}", xy=(md_x, md_y), xytext=(3.6, -0.82),
                fontsize=7.5, color=GARNET, fontweight="bold", ha="right", va="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25),
                arrowprops=dict(arrowstyle="-", color=GARNET, lw=0.60, shrinkA=1.0, shrinkB=2.0),
                zorder=7,
            )

        ax_tr.text(
            lx_b, ly_b, lbl_b,
            fontsize=7.5, color=col_b if col_b in (STEEL, NAVY, GARNET) else INK,
            fontweight="bold" if nm in ("mitoquinone", "dasatinib") else "normal",
            ha=ha_tr, va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=0.25), zorder=7,
        )

        ax_tr.set_xscale("log")
        ax_tr.set_xlim(0.01, 34.0)
        ax_tr.set_ylim(*ylim_tr)
        ax_tr.set_yticks(yticks_tr)
        ax_tr.minorticks_off()
        if idx < len(track_specs) - 1:
            ax_tr.set_xticks([0.01, 0.1, 1.0, 10.0])
            ax_tr.set_xticklabels([])
        else:
            ax_tr.set_xticks([0.01, 0.1, 1.0, 10.0])
            ax_tr.set_xticklabels([r"$10^{-2}$", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$"], fontsize=7.5)
            ax_tr.set_xlabel(r"Continuous Concentration ($\mu$M)", fontsize=8.0)

    fig.text(
        3.84 / FIG_W, 4.04 / FIG_H, "Predicted 4D Rescue",
        rotation=90, ha="center", va="center", fontsize=8.0, color=INK,
    )

    # =========================================================================
    # PANEL c: Signed Parallel Organelle Profile + Terminated Lyso = NaN Wall
    # =========================================================================
    add_panel_tag(fig, 0.10, 2.58, "c")
    ax_c = fig.add_axes([0.62 / FIG_W, 0.50 / FIG_H, 2.84 / FIG_W, 1.92 / FIG_H])
    style_clean_axes(ax_c)

    path_4d = rep["nlrp7_pathology_4d_deltamed"]
    ref_cr = rep["stage_a_airgapped_screen"]["biological_reference_controls_crispr"]
    mq_row = dr.loc[dr["pert_iname"].str.lower() == "mitoquinone"].iloc[0]
    assert np.isnan(float(mq_row["pred_lyso_perinuclear"])), "Lyso must remain NaN."

    feat_keys = ["NucArea", "NucEcc", "NucSol", "PeriMito"]
    wt_ideal = np.array([-float(path_4d[k]) for k in feat_keys], dtype=float)
    v_mq = np.array([float(mq_row[f"delta_{k}"]) for k in feat_keys], dtype=float)
    sd_mq = np.array([float(mq_row[f"std_{k}"]) for k in feat_keys], dtype=float)
    v_sdhb = np.array([float(ref_cr["SDHB"][f"delta_{k}"]) for k in feat_keys], dtype=float)
    v_mtor = np.array([float(ref_cr["MTOR"][f"delta_{k}"]) for k in feat_keys], dtype=float)

    xc = np.arange(4, dtype=float)
    for x_ax in xc:
        ax_c.plot([x_ax, x_ax], [-0.52, 0.56], color=GRID, lw=0.60, ls=":", zorder=1.5)
    ax_c.plot([-0.38, 3.50], [0.0, 0.0], color=TITANIUM, lw=0.65, ls=":", zorder=2)

    # Shaded WT ideal sign-reversal target band in Ice-Silver + trajectories stopping at x = 3
    ax_c.fill_between(xc, 0.0, wt_ideal, color="#DCE6F2", alpha=0.60, zorder=2.2)
    ax_c.plot(
        xc - 0.045, wt_ideal, color=NAVY, lw=1.30, ls="--", marker="s", markersize=4.5,
        markerfacecolor=ICE, markeredgecolor=NAVY, markeredgewidth=0.90,
        label="WT target", zorder=5.8,
    )
    ax_c.plot(
        xc, v_sdhb, color=GARNET, lw=1.20, ls="-.", marker="o", markersize=3.9,
        markerfacecolor=GARNET, markeredgecolor=INK, markeredgewidth=0.45,
        label="SDHB KO (neg)", zorder=4.0,
    )
    ax_c.plot(
        xc, v_mtor, color=BRONZE, lw=1.25, ls=":", marker="^", markersize=4.4,
        markerfacecolor=BRONZE, markeredgecolor=INK, markeredgewidth=0.45,
        label="MTOR KO (ref)", zorder=4.2,
    )
    ax_c.errorbar(
        xc + 0.045, v_mq, yerr=sd_mq,
        fmt="none", ecolor=STEEL, elinewidth=1.00, capsize=2.5, capthick=0.80, zorder=5.0,
    )
    ax_c.plot(
        xc + 0.045, v_mq, color=STEEL, lw=2.00, ls="-", marker="D", markersize=5.0,
        markerfacecolor=STEEL, markeredgecolor=INK, markeredgewidth=0.55,
        label=r"MitoQ $\pm$ SD", zorder=5.5,
    )

    # Garnet-hatched Terminated Lyso = NaN Air-Gap Wall (via Polygon, 0 Rectangle calls)
    ax_c.plot([3.50, 3.50], [-0.52, 0.80], color=GARNET, lw=1.05, ls="--", zorder=6)
    ax_c.add_patch(Polygon(
        [(3.50, -0.52), (4.44, -0.52), (4.44, 0.80), (3.50, 0.80)],
        closed=True, facecolor=GARNET_FROST, edgecolor=GARNET, lw=0.65,
        hatch="///", alpha=0.72, zorder=3.0,
    ))
    ax_c.text(
        3.97, 0.04, "Unobserved\nLyso = NaN\n(Air-Gap\nL1000)",
        fontsize=7.5, color=GARNET, fontweight="bold", ha="center", va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.6), zorder=7,
    )

    ax_c.set_xticks([0, 1, 2, 3, 3.97])
    ax_c.set_xticklabels(["NucArea", "NucEcc", "NucSol", "PeriMito", "Lyso\n(NaN)"], fontsize=7.5)
    ax_c.set_xlim(-0.36, 4.48)
    ax_c.set_ylim(-0.52, 0.81)
    ax_c.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax_c.set_ylabel("Predicted Shift (SD)", fontsize=8.0)
    ax_c.legend(
        frameon=False, fontsize=7.5, ncol=2, loc="upper left",
        bbox_to_anchor=(0.00, 1.02), handlelength=1.15, handletextpad=0.30,
        columnspacing=0.65, labelspacing=0.20,
    )

    # =========================================================================
    # PANEL d: Iso-Contoured Orthogonal Bridge + Slim Marginal KDEs
    # =========================================================================
    add_panel_tag(fig, 3.66, 2.58, "d")
    ax_d = fig.add_axes([4.22 / FIG_W, 0.50 / FIG_H, 2.52 / FIG_W, 1.66 / FIG_H])
    ax_d_top = fig.add_axes([4.22 / FIG_W, 2.20 / FIG_H, 2.52 / FIG_W, 0.26 / FIG_H])
    ax_d_rgt = fig.add_axes([6.78 / FIG_W, 0.50 / FIG_H, 0.28 / FIG_W, 1.66 / FIG_H])
    style_clean_axes(ax_d)

    br_safe = bridge.loc[bridge["pass_all_guardrails"].astype(bool)].copy()
    valid_d = br_safe["clear_lyso_signed_reversal_z"].notna()
    br_safe = br_safe.loc[valid_d].copy()

    xd_all = br_safe["rescue_frac"].to_numpy(dtype=float)
    yd_all = br_safe["clear_lyso_signed_reversal_z"].to_numpy(dtype=float)
    thr_x = float(np.quantile(xd_all, 0.85))
    thr_y = float(np.quantile(yd_all, 0.75))
    is_q1 = (xd_all >= thr_x) & (yd_all >= thr_y)
    is_q4 = (xd_all >= thr_x) & (~is_q1)
    is_bg = xd_all < thr_x

    xlim_d = (-0.30, 0.425)
    ylim_d = (-2.9, 7.0)

    # Spotlight Q1 Dual-Modal Orthogonal Quadrant in Glacier-Steel frost
    ax_d.add_patch(Polygon(
        [(thr_x, thr_y), (xlim_d[1], thr_y), (xlim_d[1], ylim_d[1]), (thr_x, ylim_d[1])],
        closed=True, facecolor=STEEL_FROST, edgecolor="none", alpha=0.72, zorder=1,
    ))
    ax_d.axvline(thr_x, color=NAVY, lw=0.75, ls="--", zorder=2.5)
    ax_d.axhline(thr_y, color=STEEL, lw=0.75, ls="--", zorder=2.5)

    # Spherical Brushed-Titanium 2D KDE iso-contours visually proving orthogonality (rho ~ 0)
    Xd, Yd, Zd, _ = compute_2d_kde_grid(xd_all, yd_all, xlim_d, ylim_d, bw_factor=1.12)
    z_max_d = float(Zd.max())
    levels_d = z_max_d * np.array([0.08, 0.22, 0.42, 0.65, 0.88])
    ax_d.contourf(Xd, Yd, Zd, levels=[levels_d[0], z_max_d * 1.01], colors=[WHISPER], alpha=0.55, zorder=1.5)
    ax_d.contour(Xd, Yd, Zd, levels=levels_d, colors=TITANIUM, linewidths=0.65, alpha=0.72, zorder=2.8)

    ax_d.scatter(xd_all[is_bg], yd_all[is_bg], s=5.0, color=GRID, alpha=0.52, rasterized=True, zorder=2.0)
    ax_d.scatter(xd_all[is_q4], yd_all[is_q4], s=7.0, color=NAVY, alpha=0.52, rasterized=True, zorder=3.2)
    ax_d.scatter(
        xd_all[is_q1], yd_all[is_q1], s=19.0, facecolor=STEEL, edgecolor=INK, lw=0.45,
        label=f"Q1 Dual-Modal ($n={int(is_q1.sum())}$)", zorder=5.0,
    )

    q1_annots = [
        ("e-2012", "E-2012", (0.245, 6.30), "left"),
        ("pramipexole", "Pramipexole\n(FDA)", (0.210, 4.80), "center"),
        ("merimepodib", "Merimepodib", (0.245, 3.45), "left"),
        ("(r)-(-)-rolipram", "(R)-Rolipram", (0.245, 1.88), "left"),
        ("seocalcitol", "Seocalcitol", (0.222, -2.05), "left"),
    ]
    for nm, lbl, (tx, ty), ha_d in q1_annots:
        sub = br_safe.loc[br_safe["pert_iname"].str.lower() == nm]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        x0, y0 = float(r["rescue_frac"]), float(r["clear_lyso_signed_reversal_z"])
        ax_d.annotate(
            lbl, xy=(x0, y0), xytext=(tx, ty),
            fontsize=7.5, color=STEEL if nm == "pramipexole" else INK,
            ha=ha_d, va="center",
            fontweight="bold" if nm == "pramipexole" else "normal",
            arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.65, shrinkA=1.5, shrinkB=2.5),
            zorder=8,
        )

    orth = rep["stage_b_independent_validation"]["gate_4_3_cmap_concordance"]["gt_wetlab_cp_vs_l1000_orthogonality"]["cmap_rev_z_top_50"]
    ax_d.text(-0.285, 6.62, f"LINCS paired ($n$ = {int(orth['n']):,}):", fontsize=7.5, color=INK, ha="left", va="top", zorder=7)
    ax_d.text(-0.285, 5.75, f"Wet-lab CP $\\rho={orth['gt_wetlab_cp_spearman_r']:+.3f}$", fontsize=7.5, color=TITANIUM, ha="left", va="top", zorder=7)
    ax_d.text(-0.285, 4.92, f"MF-Pre $\\rho={orth['morphoflow_pred_spearman_r']:+.3f}$", fontsize=7.5, color=TITANIUM, ha="left", va="top", zorder=7)

    ax_d.set_xlim(*xlim_d)
    ax_d.set_ylim(*ylim_d)
    ax_d.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    ax_d.set_yticks([-2, 0, 2, 4, 6])
    ax_d.set_xlabel("Stage-A Imaging 4D Rescue (Air-Gapped)", fontsize=8.0)
    ax_d.set_ylabel("L1000 TFEB/CLEAR Reversal Z", fontsize=8.0)
    ax_d.legend(frameon=False, fontsize=7.5, loc="lower left", handletextpad=0.30, borderaxespad=0.20)

    # Slim Top & Right Marginal KDEs for Panel d highlighting Q1 tails
    xd_grid = np.linspace(xlim_d[0], xlim_d[1], 160)
    kd_dx = gaussian_kde(xd_all)(xd_grid)
    kd_dx /= max(float(kd_dx.max()), 1e-8)
    ax_d_top.fill_between(xd_grid, 0.0, kd_dx, where=(xd_grid < thr_x), interpolate=True, color=TITANIUM, alpha=0.20)
    ax_d_top.fill_between(xd_grid, 0.0, kd_dx, where=(xd_grid >= thr_x), interpolate=True, color=STEEL, alpha=0.38)
    ax_d_top.plot(xd_grid, kd_dx, color=NAVY, lw=0.85)
    ax_d_top.axvline(thr_x, color=NAVY, lw=0.70, ls="--")
    ax_d_top.set_xlim(*xlim_d)
    ax_d_top.set_ylim(0.0, 1.12)
    ax_d_top.axis("off")

    yd_grid = np.linspace(ylim_d[0], ylim_d[1], 160)
    kd_dy = gaussian_kde(yd_grid * 0.0 + yd_all[:, None]).mean() if False else gaussian_kde(yd_all)(yd_grid)
    kd_dy /= max(float(kd_dy.max()), 1e-8)
    ax_d_rgt.fill_betweenx(yd_grid, 0.0, kd_dy, where=(yd_grid < thr_y), interpolate=True, color=TITANIUM, alpha=0.20)
    ax_d_rgt.fill_betweenx(yd_grid, 0.0, kd_dy, where=(yd_grid >= thr_y), interpolate=True, color=STEEL, alpha=0.38)
    ax_d_rgt.plot(kd_dy, yd_grid, color=STEEL, lw=0.85)
    ax_d_rgt.axhline(thr_y, color=STEEL, lw=0.70, ls="--")
    ax_d_rgt.set_xlim(0.0, 1.12)
    ax_d_rgt.set_ylim(*ylim_d)
    ax_d_rgt.axis("off")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=450)
    plt.close(fig)
    print(f"[DONE] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
