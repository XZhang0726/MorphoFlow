#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Figure 6: Cross-Lineage Generalization, Primary HUVEC Transfer, Dose Decoupling, & Split Conformal UQ.

Nature Double-Column exact physical print width (`7.20 x 5.00 in`), zero-bar-chart redesign,
saved without `bbox_inches="tight"`.
Harmonized to `PalC_Cobalt_Titanium` (`#162B4C` Abyssal Cobalt, `#2F557F` Glacier Steel,
`#475569` Brushed Titanium, `#9C6631` Warm Amber-Bronze, `#922B35` Restrained Garnet; 0% green).
100% real disk data from `results_synced/tier2_benchmark_report.json` & `track3_track5_refined_report.json`:
  - Panel a: Track 1 Double-OOD LOCO 3-Lineage Connected Progression Forest-Slopegraph
             across unseen A549, ES2, and HCC44 (44 unseen homology clusters each) with asymmetric 95% CIs.
  - Panel b: Track 4 U2OS -> Primary Non-Cancer HUVEC (Gate 2.2):
             b1 Gate-Clearance Vertical Dot-Gauge (Compound Test 0.014 negative control vs CRISPR All 0.222 &
             Unseen 0.246 clearing 0.20) + b2 Cross-Cohort Connected Slopegraph (HUVEC 204 <-> LINCS 170 MOA mAP).
  - Panel c: Track 3 LINCS A549 6-Dose & Cytotoxicity Decoupling:
             c1 Horizontal Cytotox-Ceiling Dot-Track with 95% CIs vs B2 Oracle (0.224) +
             c2 1D Horizontal Viability AUROC (0.842) Ruler above Viable Residual Cosine Dot-Stems (n=763).
  - Panel d: Track 5 Gate 2.3 2D Split-Conformal Coverage-Winkler-Width Phase Trajectory Diagram
             (bubble area proportional to mean_width; nominal 87-95% corridor; -94.1% undercoverage rescue arc).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results_synced"
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig6_CrossLineage_and_Conformal.pdf"
OUT_PNG = OUT_DIR / "Fig6_CrossLineage_and_Conformal.png"

FIG_W, FIG_H = 7.20, 5.00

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


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    t2 = json.loads((DATA_DIR / "tier2_benchmark_report.json").read_text())
    ref = json.loads((DATA_DIR / "track3_track5_refined_report.json").read_text())
    strict_path = DATA_DIR / "track5_conformal_strict_sensitivity_20261228.json"
    strict_c = json.loads(strict_path.read_text()) if strict_path.exists() else None

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)

    # =========================================================================
    # PANEL a: Track 1 Double-OOD LOCO 3-Lineage Progression Forest-Slopegraph
    # =========================================================================
    add_panel_tag(fig, 0.10, 4.90, "a")
    ax_a = fig.add_axes([0.64 / FIG_W, 2.90 / FIG_H, 2.82 / FIG_W, 1.72 / FIG_H])
    style_clean_axes(ax_a)

    loco = t2["track1_cell_health"]["double_ood_loco_3line"]
    n_clus = int(t2["track1_cell_health"]["n_homology_clusters"])
    lines = ["A549", "ES2", "HCC44"]
    models_a = [
        ("B3_NoTransfer_70ep", "B3 Direct", TITANIUM, "o", ICE),
        ("B3_cpgTransfer_70ep", "B3 Transf.", NAVY, "s", NAVY),
        ("MorphoFlow_Pre_70ep", "MF-Pre (Ours)", STEEL, "D", STEEL),
    ]

    ax_a.axhline(0.0, color=TITANIUM, lw=0.65, ls=":", zorder=2)
    for sep_x in (0.5, 1.5):
        ax_a.axvline(sep_x, color=GRID, lw=0.55, ls="--", alpha=0.80, zorder=1)

    dx = 0.25
    for li, ln in enumerate(lines):
        xs_ln = [li - dx, li, li + dx]
        ys_ln = [float(loco[ln][mk]["mse_skill"]) for mk, _, _, _, _ in models_a]

        # Monotonic progression trajectory across the 3 transfer stages
        ax_a.plot(xs_ln[:2], ys_ln[:2], color=NAVY, lw=1.15, ls="-", alpha=0.84, zorder=4)
        ax_a.plot(xs_ln[1:], ys_ln[1:], color=STEEL, lw=1.45, ls="-", zorder=4.2)

        for mi, (mk, mlbl, mcol, mmk, mfc) in enumerate(models_a):
            val = float(loco[ln][mk]["mse_skill"])
            lo = max(val - float(loco[ln][mk]["ci95_lo"]), 0.0)
            hi = max(float(loco[ln][mk]["ci95_hi"]) - val, 0.0)
            xp = xs_ln[mi]
            ax_a.errorbar(
                [xp], [val], yerr=[[lo], [hi]],
                fmt="none", ecolor=mcol, elinewidth=0.90 if mi < 2 else 1.10,
                capsize=2.3, capthick=0.75, zorder=5,
            )
            ax_a.scatter(
                [xp], [val], s=26 if mi < 2 else 34, marker=mmk,
                facecolor=mfc, edgecolor=mcol if mi == 0 else INK,
                lw=0.85 if mi == 0 else 0.55,
                label=mlbl if li == 0 else None, zorder=6 + mi * 0.2,
            )

        # Exact MF-Pre mean label cleanly offset to the right of the Glacier-Steel diamond
        mf_v = ys_ln[2]
        ax_a.text(
            xs_ln[2] + 0.08, mf_v - 0.003, f"{mf_v:.3f}",
            fontsize=7.5, color=STEEL, fontweight="bold", ha="left", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.3), zorder=8,
        )

        # Paired bootstrap bracket (MF-Pre vs B3 Direct) above max CI whisker
        pval = float(loco[ln]["paired_MF_vs_B3"]["boot_p_one_sided"])
        top_ci = max(float(loco[ln][mk]["ci95_hi"]) for mk, _, _, _, _ in models_a)
        yb = top_ci + 0.011
        tk = 0.006
        bcol = STEEL if pval < 0.05 else TITANIUM
        ax_a.plot(
            [xs_ln[0], xs_ln[0], xs_ln[2], xs_ln[2]],
            [yb - tk, yb, yb, yb - tk],
            color=bcol, lw=0.70, zorder=5,
        )
        ptxt = f"$P={pval:.4f}$" if pval < 0.01 else f"$P={pval:.3f}$"
        ax_a.text(
            li, yb + 0.004, ptxt,
            fontsize=7.5, color=bcol, fontweight="bold" if pval < 0.05 else "normal",
            ha="center", va="bottom", zorder=7,
        )

    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels([f"{ln}\n({n_clus} clus.)" for ln in lines], fontsize=7.5)
    ax_a.set_xlim(-0.46, 2.62)
    ax_a.set_ylim(-0.045, 0.262)
    ax_a.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_a.set_ylabel("Double-OOD LOCO MSE-Skill", fontsize=8.0)
    ax_a.legend(
        frameon=False, fontsize=7.5, ncol=3, loc="upper center",
        bbox_to_anchor=(0.48, 1.07), handletextpad=0.25, columnspacing=0.65,
    )

    # =========================================================================
    # PANEL b: Track 4 U2OS -> Primary Non-Cancer HUVEC (Gate 2.2)
    # b1: Gate-Clearance Vertical Dot-Gauge | b2: Cross-Cohort MOA Slopegraph
    # =========================================================================
    add_panel_tag(fig, 3.66, 4.90, "b")
    ax_b1 = fig.add_axes([4.18 / FIG_W, 2.90 / FIG_H, 1.24 / FIG_W, 1.72 / FIG_H])
    style_clean_axes(ax_b1)

    t4 = t2["track4_rxrx3_huvec_loco"]
    m_cmp = t4["OpenPhenom_Mantel_Compound_Test"]
    m_all = t4["OpenPhenom_Mantel_CRISPR_All"]
    m_tst = t4["OpenPhenom_Mantel_CRISPR_Test"]

    # Fail (<0.20) vs Pass (>=0.20) shaded gate regions using Polygon (0 Rectangle calls)
    ax_b1.add_patch(Polygon(
        [(-0.55, 0.0), (2.55, 0.0), (2.55, 0.20), (-0.55, 0.20)],
        closed=True, facecolor=GARNET_FROST, edgecolor="none", alpha=0.68, zorder=1,
    ))
    ax_b1.add_patch(Polygon(
        [(-0.55, 0.20), (2.55, 0.20), (2.55, 0.318), (-0.55, 0.318)],
        closed=True, facecolor=STEEL_FROST, edgecolor="none", alpha=0.68, zorder=1,
    ))
    ax_b1.axhline(0.20, color=GARNET, lw=0.85, ls="--", zorder=2.5)
    ax_b1.text(
        -0.46, 0.193, "Target 0.20", fontsize=7.5, color=GARNET,
        fontweight="bold", ha="left", va="top", zorder=6,
    )

    b1_items = [
        (0.0, float(m_cmp["mantel_spearman"]), int(m_cmp["n_entities"]), GARNET, "o", ICE),
        (1.0, float(m_all["mantel_spearman"]), int(m_all["n_entities"]), NAVY, "s", NAVY),
        (2.0, float(m_tst["mantel_spearman"]), int(m_tst["n_entities"]), STEEL, "D", STEEL),
    ]
    for xb, mv, _, col_b, mk_b, fc_b in b1_items:
        ax_b1.plot([xb, xb], [0.0, 0.275], color="#E2E8F0", lw=2.4, solid_capstyle="round", zorder=2)
        ax_b1.plot([xb, xb], [0.0, mv], color=col_b, lw=2.2, solid_capstyle="round", zorder=3.5)
        ax_b1.scatter(
            [xb], [mv], s=36, marker=mk_b, facecolor=fc_b,
            edgecolor=col_b if xb == 0 else INK, lw=0.95 if xb == 0 else 0.55, zorder=5,
        )

    # Non-overlapping exact annotations
    ax_b1.text(
        0.0, float(m_cmp["mantel_spearman"]) + 0.018,
        f"{m_cmp['mantel_spearman']:.3f}",
        fontsize=7.5, color=GARNET, fontweight="bold", ha="center", va="bottom",
        bbox=dict(facecolor=GARNET_FROST, edgecolor="none", alpha=0.92, pad=0.4), zorder=7,
    )
    ax_b1.text(
        0.04, float(m_cmp["mantel_spearman"]) + 0.062,
        f"$P={m_cmp['mantel_p']:.3f}$",
        fontsize=7.5, color=TITANIUM, ha="center", va="bottom",
        bbox=dict(facecolor=GARNET_FROST, edgecolor="none", alpha=0.92, pad=0.4), zorder=7,
    )
    ax_b1.text(
        1.0, float(m_all["mantel_spearman"]) + 0.010,
        f"{m_all['mantel_spearman']:.3f}",
        fontsize=7.5, color=NAVY, fontweight="bold", ha="center", va="bottom", zorder=7,
    )
    ax_b1.text(
        2.0, float(m_tst["mantel_spearman"]) + 0.010,
        f"{m_tst['mantel_spearman']:.3f}",
        fontsize=7.5, color=STEEL, fontweight="bold", ha="center", va="bottom", zorder=7,
    )
    ax_b1.text(
        1.5, 0.284, "CRISPR $P=0.001$",
        fontsize=7.5, color=STEEL, fontweight="bold", ha="center", va="bottom", zorder=7,
    )

    ax_b1.set_xticks([0, 1, 2])
    ax_b1.set_xticklabels(
        [
            f"Cmpd\n({int(m_cmp['n_entities'])})",
            f"CRISPR\n({int(m_all['n_entities'])})",
            f"Unseen\n({int(m_tst['n_entities'])})",
        ],
        fontsize=7.5,
    )
    ax_b1.set_xlim(-0.55, 2.55)
    ax_b1.set_ylim(-0.008, 0.318)
    ax_b1.set_yticks([0.00, 0.10, 0.20, 0.30])
    ax_b1.set_ylabel(r"HUVEC Mantel $\rho$", fontsize=8.0)

    # Sub-panel b2: Cross-Cohort Connected Slopegraph (HUVEC 204 <-> LINCS 170)
    ax_b2 = fig.add_axes([5.86 / FIG_W, 2.90 / FIG_H, 1.24 / FIG_W, 1.72 / FIG_H])
    style_clean_axes(ax_b2)

    moa_h = t4["NonCircular_MOA_Retrieval_HUVEC_Test"]
    moa_l = t4["NonCircular_MOA_Retrieval_LINCS_Test_ZeroShot"]
    ax_b2.axvline(0.0, color=GRID, lw=0.65, ls=":", zorder=1)
    ax_b2.axvline(1.0, color=GRID, lw=0.65, ls=":", zorder=1)

    slope_specs = [
        ("B3_Ridge_StructOnly", "B3 Ridge", NAVY, "s", "-", NAVY, 0.000, +0.002),
        ("MorphoFlow_Pre_StructOnly", "MF-Pre", STEEL, "D", "-", STEEL, 0.000, +0.007),
        ("B2_CytotoxScalar", "B2 Cyto", BRONZE, "^", "-.", BRONZE, +0.005, -0.003),
        ("True_Measured_Ceiling", "Meas. CP", TITANIUM, "o", "--", ICE, -0.006, -0.005),
    ]
    for mk, mlbl, mcol, mmk, mls, mfc, dy_l, dy_r in slope_specs:
        vh = float(moa_h[mk]["map"])
        vl = float(moa_l[mk]["map"])
        ax_b2.plot([0.0, 1.0], [vh, vl], color=mcol, lw=1.35 if mk.startswith("Morpho") else 1.10, ls=mls, zorder=3)
        ax_b2.scatter(
            [0.0, 1.0], [vh, vl], s=28 if mk.startswith("Morpho") else 22, marker=mmk,
            facecolor=mfc, edgecolor=mcol if mfc == ICE else INK, lw=0.80 if mfc == ICE else 0.50,
            label=mlbl, zorder=5,
        )
        ax_b2.text(
            -0.08, vh + dy_l, f"{vh:.3f}"[1:],
            fontsize=7.5, color=mcol, fontweight="bold" if mcol in (STEEL, NAVY) else "normal",
            ha="right", va="center", zorder=6,
        )
        ax_b2.text(
            1.08, vl + dy_r, f"{vl:.3f}"[1:],
            fontsize=7.5, color=mcol, fontweight="bold" if mcol in (STEEL, NAVY) else "normal",
            ha="left", va="center", zorder=6,
        )

    ax_b2.set_xticks([0.0, 1.0])
    ax_b2.set_xticklabels(
        [f"HUVEC\n({int(moa_h['n_moa_drugs'])})", f"LINCS\n({int(moa_l['n_moa_drugs'])})"],
        fontsize=7.5,
    )
    ax_b2.set_xlim(-0.44, 1.44)
    ax_b2.set_ylim(0.025, 0.252)
    ax_b2.set_yticks([0.05, 0.10, 0.15, 0.20])
    ax_b2.set_ylabel("MOA Retrieval mAP", fontsize=8.0)
    ax_b2.legend(
        frameon=False, fontsize=7.5, ncol=2, loc="upper center",
        bbox_to_anchor=(0.50, 1.07), handlelength=0.95, handletextpad=0.25, columnspacing=0.45,
    )

    # =========================================================================
    # PANEL c: Track 3 LINCS A549 6-Dose & Cytotoxicity Decoupling
    # c1: Horizontal Cytotox-Ceiling Dot-Track | c2: 1D Viab. Ruler + Res. Cos. Stems
    # =========================================================================
    add_panel_tag(fig, 0.10, 2.42, "c")
    ax_c1 = fig.add_axes([0.68 / FIG_W, 0.50 / FIG_H, 1.32 / FIG_W, 1.68 / FIG_H])
    style_clean_axes(ax_c1)

    t3 = t2["track3_lincs_a549_loco"]
    b3_clean = float(ref["track3_clean_b3_ridge_ina549_test"]["mse_skill"])
    oracle = t3["InA549_B2_CytotoxOracle"]
    orc_m = float(oracle["mse_skill"])
    orc_lo = float(oracle["ci95_lo"])
    orc_hi = float(oracle["ci95_hi"])

    # Shaded Garnet B2 Cytotox Oracle ceiling band + dashed line
    ax_c1.add_patch(Polygon(
        [(orc_lo, -0.52), (orc_hi, -0.52), (orc_hi, 3.68), (orc_lo, 3.68)],
        closed=True, facecolor=GARNET_FROST, edgecolor="none", alpha=0.72, zorder=1,
    ))
    ax_c1.axvline(orc_m, color=GARNET, lw=0.90, ls="--", zorder=2.5)
    ax_c1.axvline(0.0, color=TITANIUM, lw=0.60, ls=":", zorder=2)
    ax_c1.text(
        orc_m, 3.56, f"B2 Oracle\n{orc_m:.3f}",
        fontsize=7.5, color=GARNET, fontweight="bold", ha="center", va="top",
        bbox=dict(facecolor=GARNET_FROST, edgecolor="none", alpha=0.90, pad=0.3), zorder=7,
    )

    c1_rows = [
        ("B5 MLP", float(t3["InA549_B5_MLP"]["mse_skill"]),
         float(t3["InA549_B5_MLP"]["ci95_lo"]), float(t3["InA549_B5_MLP"]["ci95_hi"]), TITANIUM, "o", ICE),
        ("MF Transf.", float(t3["InA549_MF_Transfer"]["mse_skill"]),
         float(t3["InA549_MF_Transfer"]["ci95_lo"]), float(t3["InA549_MF_Transfer"]["ci95_hi"]), STEEL, "D", STEEL),
        ("B1 Dose", float(t3["InA549_B1_DoseOnly"]["mse_skill"]),
         float(t3["InA549_B1_DoseOnly"]["ci95_lo"]), float(t3["InA549_B1_DoseOnly"]["ci95_hi"]), BRONZE, "^", BRONZE),
        ("B3 Ridge*", b3_clean, None, None, NAVY, "s", NAVY),
    ]
    for yi, (_, vm, vlo, vhi, col_c, mk_c, fc_c) in enumerate(c1_rows):
        ax_c1.axhline(yi, color="#E2E8F0", lw=0.65, ls="-", zorder=1.5)
        if vlo is not None and vhi is not None:
            ax_c1.errorbar(
                [vm], [yi], xerr=[[max(vm - vlo, 0.0)], [max(vhi - vm, 0.0)]],
                fmt="none", ecolor=col_c, elinewidth=0.95, capsize=2.2, zorder=4,
            )
        ax_c1.scatter(
            [vm], [yi], s=30 if mk_c == "D" else 24, marker=mk_c,
            facecolor=fc_c, edgecolor=col_c if fc_c == ICE else INK,
            lw=0.80 if fc_c == ICE else 0.50, zorder=5,
        )
        if yi == 3:
            ax_c1.text(
                vm - 0.018, yi, f"{vm:.3f}",
                fontsize=7.5, color=NAVY, fontweight="bold", ha="right", va="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.3), zorder=6,
            )
        else:
            ax_c1.text(
                vm, yi + 0.24, f"{vm:.3f}",
                fontsize=7.5, color=col_c if col_c in (STEEL, NAVY) else INK,
                fontweight="bold" if col_c in (STEEL, NAVY) else "normal",
                ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.3), zorder=6,
            )

    ax_c1.set_yticks([0, 1, 2, 3])
    ax_c1.set_yticklabels([r[0] for r in c1_rows], fontsize=7.5)
    ax_c1.set_xlim(-0.085, 0.292)
    ax_c1.set_ylim(-0.48, 3.68)
    ax_c1.set_xticks([0.0, 0.1, 0.2])
    ax_c1.set_xlabel("A549 6-Dose MSE-Skill", fontsize=8.0)

    # Sub-panel c2 TOP: Crisp 1D Horizontal Viability AUROC (0.842) Ruler (0.5 -> 1.0)
    viab = t3["Viability_Head_Test_Audit"]
    v_auroc = float(viab["cytotoxic_z_lt_neg2_auroc"])
    ax_c2_top = fig.add_axes([2.48 / FIG_W, 1.88 / FIG_H, 1.02 / FIG_W, 0.30 / FIG_H])
    ax_c2_top.spines["top"].set_visible(False)
    ax_c2_top.spines["left"].set_visible(False)
    ax_c2_top.spines["right"].set_visible(False)
    ax_c2_top.spines["bottom"].set_color(INK)
    ax_c2_top.spines["bottom"].set_linewidth(0.60)
    ax_c2_top.set_yticks([])
    ax_c2_top.set_xlim(0.47, 1.03)
    ax_c2_top.set_ylim(-0.15, 0.85)
    ax_c2_top.set_xticks([0.5, 0.75, 1.0])
    ax_c2_top.set_xticklabels(["0.5", "0.75", "1.0"], fontsize=7.5)
    ax_c2_top.tick_params(axis="x", colors=INK, width=0.55, length=2.4, pad=1.5)

    # Ruler track + active Glacier-Steel AUROC bar + diamond marker
    ax_c2_top.plot([0.50, 1.00], [0.18, 0.18], color="#E2E8F0", lw=3.2, solid_capstyle="round", zorder=2)
    ax_c2_top.plot([0.50, v_auroc], [0.18, 0.18], color=STEEL, lw=3.2, solid_capstyle="round", zorder=3)
    ax_c2_top.plot([0.50, 0.50], [0.02, 0.34], color=TITANIUM, lw=0.80, ls="--", zorder=4)
    ax_c2_top.scatter([v_auroc], [0.18], s=32, marker="D", facecolor=STEEL, edgecolor=INK, lw=0.55, zorder=5)
    ax_c2_top.text(
        0.75, 0.48, f"Viab. AUROC = {v_auroc:.3f}",
        fontsize=7.5, color=STEEL, fontweight="bold", ha="center", va="bottom", zorder=6,
    )

    # Sub-panel c2 BOTTOM: Viable Residual Cosine Dot-Stem Strip (n=763)
    ax_c2 = fig.add_axes([2.48 / FIG_W, 0.50 / FIG_H, 1.02 / FIG_W, 1.12 / FIG_H])
    style_clean_axes(ax_c2)

    g33_zs = t3["Gate33_Viable_ZeroShot_vs_B2Oracle"]
    g33_in = t3["Gate33_Viable_InA549_vs_B2Oracle"]
    n_viab = int(g33_in["n_entities"])
    c2_pts = [
        (0.0, float(g33_zs["residual_cosine"]), float(g33_zs["perm_p_value"]), NAVY, "s"),
        (1.0, float(g33_in["residual_cosine"]), float(g33_in["perm_p_value"]), STEEL, "D"),
    ]
    for xc, rv, rp, col_s, mk_s in c2_pts:
        ax_c2.plot([xc, xc], [0.0, rv], color=col_s, lw=2.0, solid_capstyle="round", zorder=3)
        ax_c2.scatter([xc], [rv], s=34, marker=mk_s, facecolor=col_s, edgecolor=INK, lw=0.55, zorder=5)
        ax_c2.text(
            xc, rv + 0.017, f"{rv:.3f}",
            fontsize=7.5, color=col_s, fontweight="bold", ha="center", va="bottom", zorder=6,
        )
        ax_c2.text(
            xc, rv + 0.004, f"$P={rp:.3f}$",
            fontsize=7.5, color=INK, ha="center", va="bottom", zorder=6,
        )

    ax_c2.text(0.45, 0.118, f"$n={n_viab}$ viable", fontsize=7.5, color=TITANIUM, ha="center", va="top", zorder=6)
    ax_c2.set_xticks([0.0, 1.0])
    ax_c2.set_xticklabels(["Zero-\nShot", "In-\nA549"], fontsize=7.5)
    ax_c2.set_xlim(-0.56, 1.56)
    ax_c2.set_ylim(0.0, 0.124)
    ax_c2.set_yticks([0.00, 0.05, 0.10])
    ax_c2.set_ylabel("Viable Res. Cos.", fontsize=8.0)

    # =========================================================================
    # PANEL d: Track 5 Gate 2.3 2D Conformal Coverage-Winkler-Width Trajectory
    # =========================================================================
    add_panel_tag(fig, 3.66, 2.42, "d")
    ax_d = fig.add_axes([4.18 / FIG_W, 0.50 / FIG_H, 2.88 / FIG_W, 1.68 / FIG_H])
    style_clean_axes(ax_d)

    t5 = ref["track5_gate_2_3_refined"]
    reg_id = t5["in_domain_mondrian_winkler"]
    reg_zs = t5["loco_zeroshot_cross_lineage_calibrated_winkler"]
    reg_nv = t5["loco_naive_source_winkler"]
    reg_tc = t5["loco_target_val_calibrated_winkler"]

    # Nominal 87-95% coverage corridor + 90% target dashed line in Glacier-Steel frost
    ax_d.add_patch(Polygon(
        [(87.0, -1.7), (95.0, -1.7), (95.0, 23.6), (87.0, 23.6)],
        closed=True, facecolor=STEEL_FROST, edgecolor="none", alpha=0.76, zorder=1,
    ))
    ax_d.axvline(90.0, color=STEEL, lw=0.85, ls="--", zorder=2)
    ax_d.text(
        91.0, 22.8, "Nominal\n90%", fontsize=7.5, color=STEEL,
        ha="center", va="top",
        bbox=dict(facecolor=STEEL_FROST, edgecolor="none", alpha=0.95, pad=0.4), zorder=3,
    )

    # Bubble area strictly proportional to real mean_width
    area_k = 42.0
    pts_d = [
        ("ID Mondrian", reg_id, STEEL),
        ("LOCO Pure ZS", reg_zs, GARNET),
        ("LOCO Naive", reg_nv, BRONZE),
        ("LOCO Tgt-Cal", reg_tc, NAVY),
    ]
    coords_d: dict[str, tuple[float, float, float]] = {}
    for name_d, rd, col_d in pts_d:
        cx_d = 100.0 * float(rd["empirical_coverage"])
        cy_d = float(rd["winkler_score"])
        cw_d = float(rd["mean_width"])
        coords_d[name_d] = (cx_d, cy_d, cw_d)
        ax_d.scatter(
            [cx_d], [cy_d], s=area_k * cw_d,
            facecolor=mcolors.to_rgba(col_d, 0.88), edgecolor=INK, lw=0.75, zorder=6,
        )

    p_id = coords_d["ID Mondrian"][:2]
    p_zs = coords_d["LOCO Pure ZS"][:2]
    p_nv = coords_d["LOCO Naive"][:2]
    p_tc = coords_d["LOCO Tgt-Cal"][:2]

    path_id_zs = MplPath(
        [(p_id[0] - 2.4, p_id[1] + 0.25), (27.5, 1.15), (p_zs[0] + 1.0, p_zs[1] - 1.15)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
    )
    ax_d.add_patch(FancyArrowPatch(
        path=path_id_zs,
        arrowstyle="-|>,head_length=3.8,head_width=2.3",
        color=GARNET, lw=1.00, ls="--", zorder=4,
    ))

    path_zs_nv = MplPath(
        [(p_zs[0] + 2.1, p_zs[1] - 0.55), (43.5, 16.8), (p_nv[0] - 2.1, p_nv[1] + 0.85)],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
    )
    ax_d.add_patch(FancyArrowPatch(
        path=path_zs_nv,
        arrowstyle="-|>,head_length=3.6,head_width=2.2",
        color=BRONZE, lw=1.00, ls="--", zorder=4,
    ))

    ax_d.add_patch(FancyArrowPatch(
        p_nv, p_tc,
        arrowstyle="-|>,head_length=4.4,head_width=2.7",
        connectionstyle="arc3,rad=-0.26",
        color=STEEL, lw=1.60, ls="-", shrinkA=6.5, shrinkB=8.0, zorder=5,
    ))

    red_pct = 100.0 * float(t5["loco_target_val_undercoverage_reduction"])
    ax_d.text(
        78.5, 9.8, f"$-{red_pct:.1f}\\%$ undercov.",
        fontsize=7.5, color=STEEL, fontweight="bold", ha="center", va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.4), zorder=8,
    )

    ax_d.text(
        p_zs[0] + 3.2, p_zs[1] + 0.25,
        f"LOCO Pure ZS\n{p_zs[0]:.1f}% ($W={p_zs[1]:.1f}$)",
        fontsize=7.5, color=GARNET, fontweight="bold", ha="left", va="center", zorder=8,
    )
    ax_d.annotate(
        f"LOCO Naive\n{p_nv[0]:.1f}% ($W={p_nv[1]:.2f}$)",
        xy=(p_nv[0] - 2.3, p_nv[1] + 0.05), xytext=(44.0, 9.9),
        fontsize=7.5, color=BRONZE, fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color=BRONZE, lw=0.65, shrinkA=1.2, shrinkB=1.4),
        zorder=8,
    )
    ax_d.text(
        p_tc[0] - 5.6, p_tc[1] + 0.45,
        f"LOCO Tgt-Cal\n{p_tc[0]:.1f}% ($W={p_tc[1]:.2f}$)",
        fontsize=7.5, color=NAVY, fontweight="bold", ha="right", va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.35), zorder=8,
    )
    ax_d.text(
        p_id[0] - 4.0, 0.35,
        f"ID Mondrian: {p_id[0]:.1f}% ($W={p_id[1]:.2f}$)",
        fontsize=7.5, color=STEEL, fontweight="bold", ha="right", va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.3), zorder=8,
    )

    # Bubble Area proportional to Width key + Risk-Coverage stats in open upper-middle sky
    for rx_w, rw_val in ((57.0, 1.1), (66.5, 2.2), (77.0, 3.7)):
        ax_d.scatter([rx_w], [19.9], s=area_k * rw_val, facecolor="none", edgecolor=TITANIUM, lw=0.75, zorder=5)
        ax_d.text(rx_w, 17.6, f"{rw_val:.1f}", fontsize=7.5, color=TITANIUM, ha="center", va="top", zorder=6)
    ax_d.text(67.0, 21.4, r"Area $\propto$ width $w$", fontsize=7.5, color=TITANIUM, ha="center", va="bottom", zorder=6)

    id_rho = float(t5["in_domain_risk_coverage"]["err_unc_spearman"])
    id_aurc = float(t5["in_domain_risk_coverage"]["aurc"])
    ax_d.text(
        69.5, 15.1, f"ID $\\rho_{{e,u}}={id_rho:.2f}$, AURC$={id_aurc:.2f}$",
        fontsize=7.5, color=INK, ha="center", va="center", zorder=6,
    )

    if strict_c is not None:
        s_id = strict_c["in_domain_conformal"]["strict_md5_odd_half"]
        s_tc = strict_c["cross_lineage_loco_conformal"]["loco_target_recal_strict_huvec_val_only_pooled"]
        ax_d.text(
            11.4, -0.55,
            "Strict split:\n"
            f"ID {100.0 * float(s_id['empirical_coverage']):.1f}%, $W={float(s_id['winkler_score']):.2f}$\n"
            f"Tgt {100.0 * float(s_tc['empirical_coverage']):.1f}%, $W={float(s_tc['winkler_score']):.2f}$",
            fontsize=6.3, color=TITANIUM, ha="left", va="bottom", linespacing=1.15,
            bbox=dict(facecolor="white", edgecolor=GRID, lw=0.45, boxstyle="round,pad=0.18", alpha=0.94),
            zorder=8,
        )

    ax_d.set_xlim(9.0, 102.5)
    ax_d.set_ylim(-1.7, 23.6)
    ax_d.set_xticks([20, 40, 60, 80, 90, 100])
    ax_d.set_yticks([0, 5, 10, 15, 20])
    ax_d.set_xlabel("Empirical 90% Coverage (%)", fontsize=8.0)
    ax_d.set_ylabel("Winkler Score", fontsize=8.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=450)
    plt.close(fig)
    print(f"[DONE] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
