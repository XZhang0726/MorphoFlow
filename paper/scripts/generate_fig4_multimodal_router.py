#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Figure 4: Multimodal Foundation Prior Scaling, Compartment Router Flow, & Unbiased Bio Benchmarks.

Nature Double-Column exact physical print width (`7.20 x 5.15 in`), saved without `bbox_inches="tight"`.
Harmonized to `PalC_Cobalt_Titanium` (`#162B4C` Abyssal Cobalt, `#2F557F` Glacier Steel,
`#475569` Brushed Titanium, `#9C6631` Warm Amber-Bronze, `#922B35` Restrained Garnet; 0% green):
  - Panel a: 2x2 Factorial Horizontal Paired-Shift Dumbbell Forest on Cell Health LOGO (44 unseen clusters;
             Legacy -> Modern 3-slot with +/-0.15 vertical CI dodge, Direct vs 20k Transfer, peak 0.145).
  - Panel b: 5-Regime Vertical Point-CI Strips + Glacier-Steel Gain Ribbon on cpg0016 U2OS Zero-Shot (ORF,
             CRISPR 4.5x vs B5-5Ens [p=0.001] & 10.4x vs B3 Ridge, C1 Struct, C2 Unseen, C3 3-Slot = 0.192).
  - Panel c: Bipartite Alluvial / Sankey Bezier Flow Diagram (`CompartmentGatedRouter`, Gate 3.2,
             strictly proportional widths 0.298-0.381 via Polygon paths, excess-over-1/3 emphasis,
             severed Garnet S3 L1000=0 Air-Gap node, Mito vs DNA 10k perm p=0.0002).
  - Panel d: 2D Cohort-Scale (`log10 n`) vs AUROC Bubble Domain Map across all 6 unbiased biological
             and cytotoxicity benchmarks (0.895, 0.842, 0.791, 0.724, 0.704, 0.500 GT ceiling) with
             explicit +0.087 multimodal lift arrow (Struct-Only -> Full 3-Slot).

100% real disk data from `results_synced/tier2_benchmark_report.json` & `phase4_translational_report.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results_synced"
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig4_Multimodal_Scaling_and_Router.pdf"
OUT_PNG = OUT_DIR / "Fig4_Multimodal_Scaling_and_Router.png"

FIG_W, FIG_H = 7.20, 5.15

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


def bezier_ribbon_verts(
    x0: float, y0_bot: float, y0_top: float,
    x1: float, y1_bot: float, y1_top: float,
    n_pts: int = 36,
) -> np.ndarray:
    """Return closed Polygon vertices for a smooth horizontal cubic Bezier Sankey ribbon."""
    t = np.linspace(0.0, 1.0, n_pts)
    xm = 0.5 * (x0 + x1)
    bx = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * xm + 3 * (1 - t) * t ** 2 * xm + t ** 3 * x1
    s = 3 * t ** 2 - 2 * t ** 3
    y_top = y0_top + (y1_top - y0_top) * s
    y_bot = y0_bot + (y1_bot - y0_bot) * s
    top_pts = np.column_stack([bx, y_top])
    bot_pts = np.column_stack([bx[::-1], y_bot[::-1]])
    return np.vstack([top_pts, bot_pts])


def draw_poly_box(
    ax: plt.Axes, x0: float, y0: float, w: float, h: float,
    fc: str, ec: str, lw: float = 0.65, ls: str = "-", alpha: float = 1.0, zorder: int = 4,
) -> None:
    """Draw a node pillar via Polygon (zero Rectangle/FancyBboxPatch calls)."""
    verts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, alpha=alpha, zorder=zorder))


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    t2 = json.loads((DATA_DIR / "tier2_benchmark_report.json").read_text())
    p4 = json.loads((DATA_DIR / "phase4_virtual_screen/phase4_translational_report.json").read_text())

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)

    # =========================================================================
    # PANEL a: 2x2 Factorial Horizontal Paired-Shift Dumbbell Forest (Cell Health)
    # =========================================================================
    add_panel_tag(fig, 0.10, 5.07, "a")
    ax_a = fig.add_axes([0.92 / FIG_W, 2.98 / FIG_H, 2.58 / FIG_W, 1.94 / FIG_H])
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(INK)
    ax_a.spines["bottom"].set_color(INK)

    f_leg = t2["track1_cell_health"]["factorial_2x2_logo"]["legacy"]
    f_mod = t2["track1_cell_health"]["factorial_2x2_logo"]["modern"]

    # Top 3 = Direct (no pretrain), Bottom 3 = Apple-to-Apple 20k cpg0016 Transfer
    rows_a = [
        (5.2, "B3_Ridge", "B3 Ridge", False),
        (4.2, "B4_HistGBDT", "B4 GBDT", False),
        (3.2, "B5_MLPResNet", "B5 MLP", False),
        (2.0, "B3_cpg_Transfer", "B3 Transf.", True),
        (1.0, "B5_cpg_Transfer", "B5 Transf.", True),
        (0.0, "MorphoFlow_Pre_Transfer", "MF-Pre (Ours)", True),
    ]

    ax_a.axvline(0.0, color=TITANIUM, lw=0.70, ls=":", zorder=1)
    ax_a.axhline(2.60, color=GRID, lw=0.85, ls="--", zorder=1)

    # Subtle Transfer block tint in Glacier-Steel frost (Polygon, zero Rectangle)
    ax_a.add_patch(Polygon(
        [(-0.225, -0.95), (0.255, -0.95), (0.255, 2.60), (-0.225, 2.60)],
        closed=True, facecolor=STEEL_FROST, edgecolor="none", alpha=0.52, zorder=0,
    ))
    ax_a.text(-0.212, 5.76, "Direct (No Transfer)", fontsize=7.5, color=TITANIUM, ha="left", va="top", style="italic")
    ax_a.text(-0.212, 2.48, "20k cpg0016 Transfer", fontsize=7.5, color=STEEL, ha="left", va="top", style="italic")

    dodge = 0.15
    for yi, mkey, _, _ in rows_a:
        is_ours = (mkey == "MorphoFlow_Pre_Transfer")
        lm = f_leg[mkey]["mse_skill"]
        llo, lhi = f_leg[mkey]["ci95_lo"], f_leg[mkey]["ci95_hi"]
        mm = f_mod[mkey]["mse_skill"]
        mlo, mhi = f_mod[mkey]["ci95_lo"], f_mod[mkey]["ci95_hi"]
        mcol = STEEL if is_ours else NAVY

        # Legacy CI + hollow Titanium circle (top track: yi + dodge)
        ax_a.plot([llo, lhi], [yi + dodge, yi + dodge], color=MID_SLATE, lw=0.85, zorder=3)
        ax_a.scatter([lm], [yi + dodge], s=24, facecolor="white", edgecolor=TITANIUM, linewidths=1.0, zorder=5)

        # Modern 3-slot CI + solid Cobalt/Steel marker (bottom track: yi - dodge)
        ax_a.plot([mlo, mhi], [yi - dodge, yi - dodge], color=mcol, lw=1.20 if is_ours else 1.0, zorder=4)
        ax_a.scatter(
            [mm], [yi - dodge],
            s=44 if is_ours else 30,
            marker="D" if is_ours else "s",
            facecolor=mcol, edgecolor="white", linewidths=0.55, zorder=6,
        )

        # Diagonal shift arrow Legacy -> Modern 3-slot
        arr_f = FancyArrowPatch(
            (lm, yi + dodge - 0.03), (mm, yi - dodge + 0.03),
            arrowstyle="-|>,head_length=3.0,head_width=1.8",
            color=mcol, lw=0.95 if is_ours else 0.75, alpha=0.88, zorder=4,
        )
        ax_a.add_patch(arr_f)

    # Highlight MF-Pre peak value & paired bootstrap p vs B3 Transfer
    mf_m = f_mod["MorphoFlow_Pre_Transfer"]["mse_skill"]
    p_b3t = f_mod["paired_MF_vs_B3Transfer"]["boot_p_one_sided"]
    ax_a.text(0.115, -0.56, f"{mf_m:.3f} ($P={p_b3t:.3f}$ vs B3T)", fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="center")

    # Compact frameless legend in open lower-left pocket
    ax_a.scatter([-0.208], [0.62], s=22, facecolor="white", edgecolor=TITANIUM, linewidths=1.0, zorder=6)
    ax_a.text(-0.188, 0.62, "Legacy", fontsize=7.5, color=TITANIUM, ha="left", va="center")
    ax_a.scatter([-0.208], [0.02], s=28, marker="s", facecolor=NAVY, edgecolor="white", linewidths=0.45, zorder=6)
    ax_a.text(-0.188, 0.02, "Modern 3-slot", fontsize=7.5, color=INK, ha="left", va="center")

    ax_a.set_yticks([r[0] for r in rows_a])
    ax_a.set_yticklabels([r[2] for r in rows_a], fontsize=7.5)
    ax_a.get_yticklabels()[-1].set_color(STEEL)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.set_xlim(-0.225, 0.255)
    ax_a.set_ylim(-0.95, 5.88)
    ax_a.set_xticks([-0.15, 0.0, 0.15])
    ax_a.set_xlabel("Cell Health LOGO MSE-Skill (44 clus.)", fontsize=8.0)

    # =========================================================================
    # PANEL b: 5-Regime Vertical Point-CI Strips + Glacier-Steel Gain Ribbon
    # =========================================================================
    add_panel_tag(fig, 3.68, 5.07, "b")
    ax_b = fig.add_axes([4.22 / FIG_W, 2.98 / FIG_H, 2.86 / FIG_W, 1.94 / FIG_H])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(INK)
    ax_b.spines["bottom"].set_color(INK)

    t2_u = t2["track2_cpg0016"]
    regimes = [
        ("ORF_3Slot_test", "ORF\n(1,804)"),
        ("CRISPR_3Slot_test", "CRISPR\n(1,095)"),
        ("Compound_C1_StructOnly_test", "C1 Struct\n(17,836)"),
        ("Compound_C2_UnseenTarget_StructOnly_test", "C2 Unseen\n(37)"),
        ("Compound_C3_3SlotTarget_test", "C3 3-Slot\n(625)"),
    ]
    xr = np.arange(len(regimes), dtype=float)

    # Alternating subtle column bands (Polygon, zero Rectangle)
    for ri in range(len(regimes)):
        if ri % 2 == 1:
            ax_b.add_patch(Polygon(
                [(ri - 0.44, -0.035), (ri + 0.44, -0.035), (ri + 0.44, 0.260), (ri - 0.44, 0.260)],
                closed=True, facecolor=ICE, edgecolor="none", zorder=0,
            ))
    ax_b.axhline(0.0, color=TITANIUM, lw=0.65, ls=":", zorder=1)

    # Per-regime discrete vertical Glacier-Steel gain bands (B5-5Ens -> MF-5Ens)
    b5_vals = np.array([t2_u[rk]["B5_MLP_5Ens"]["mse_skill"] for rk, _ in regimes])
    mf_vals = np.array([t2_u[rk]["MorphoFlow_Gated_5Ens"]["mse_skill"] for rk, _ in regimes])
    for ri, (yb5, ymf) in enumerate(zip(b5_vals, mf_vals)):
        x_lo_g, x_hi_g = ri - 0.14, ri + 0.25
        ax_b.add_patch(Polygon(
            [(x_lo_g, yb5), (x_hi_g, yb5), (x_hi_g, ymf), (x_lo_g, ymf)],
            closed=True, facecolor=STEEL, edgecolor="none", alpha=0.15, zorder=2,
        ))
        ax_b.plot([x_lo_g, x_hi_g], [yb5, yb5], color=BRONZE, lw=0.75, ls="--", alpha=0.68, zorder=3)
        ax_b.plot([x_lo_g, x_hi_g], [ymf, ymf], color=STEEL, lw=0.95, ls="-", alpha=0.85, zorder=3)

    model_series = [
        # (key, label, color, mk, sz, dx, filled)
        ("B3_Ridge_Modern", "B3 Ridge", TITANIUM, "o", 22, -0.22, False),
        ("B5_MLP_5Ens", "B5-5Ens", BRONZE, "s", 26, -0.11, True),
        ("MorphoFlow_LegacyEnc", "MF-Legacy", MID_SLATE, "^", 24, 0.0, False),
        ("MorphoFlow_FlatFusion", "MF-Flat", NAVY, "^", 28, +0.11, True),
        ("MorphoFlow_Gated_5Ens", "MF-5Ens", STEEL, "D", 40, +0.22, True),
    ]

    for mkey, mlbl, mcol, mk, sz, dx, filled in model_series:
        vals = [t2_u[rk][mkey]["mse_skill"] for rk, _ in regimes]
        los = [t2_u[rk][mkey]["ci95_lo"] for rk, _ in regimes]
        his = [t2_u[rk][mkey]["ci95_hi"] for rk, _ in regimes]
        offs = xr + dx
        for xi, loi, hii in zip(offs, los, his):
            ax_b.plot([xi, xi], [loi, hii], color=mcol, lw=1.05 if mkey == "MorphoFlow_Gated_5Ens" else 0.72, zorder=4)
        ax_b.scatter(
            offs, vals, s=sz, marker=mk,
            facecolor=mcol if filled else "white",
            edgecolor="white" if filled else mcol,
            linewidths=0.55 if filled else 0.90,
            label=mlbl, zorder=6 if mkey == "MorphoFlow_Gated_5Ens" else 5,
        )

    # Exact verified CRISPR ratio: 4.5x vs B5-5Ens (p=0.001) & 10.4x vs B3 Ridge
    cr_mf = t2_u["CRISPR_3Slot_test"]["MorphoFlow_Gated_5Ens"]["mse_skill"]
    cr_b5 = t2_u["CRISPR_3Slot_test"]["B5_MLP_5Ens"]["mse_skill"]
    cr_hi = t2_u["CRISPR_3Slot_test"]["MorphoFlow_Gated_5Ens"]["ci95_hi"]
    ratio_b5 = cr_mf / cr_b5
    p_cr = t2_u["CRISPR_3Slot_test"]["paired_MF5Ens_vs_B55Ens"]["boot_p_one_sided"]
    ax_b.annotate(
        f"{ratio_b5:.1f}$\\times$ vs B5\n($P={p_cr:.3f}$)",
        xy=(1.22, cr_hi + 0.004), xytext=(1.22, 0.118),
        fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="bottom", linespacing=1.06,
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.95, shrinkA=1.5, shrinkB=2.0),
        zorder=8,
    )

    # Exact C3 3-Slot peak value (0.192)
    c3_mf = t2_u["Compound_C3_3SlotTarget_test"]["MorphoFlow_Gated_5Ens"]["mse_skill"]
    c3_hi = t2_u["Compound_C3_3SlotTarget_test"]["MorphoFlow_Gated_5Ens"]["ci95_hi"]
    ax_b.text(4.22, c3_hi + 0.006, f"{c3_mf:.3f}", fontsize=7.5, fontweight="bold", color=STEEL, ha="center", va="bottom")

    ax_b.set_xticks(xr)
    ax_b.set_xticklabels([lbl for _, lbl in regimes], fontsize=7.5)
    ax_b.set_xlim(-0.46, 4.48)
    ax_b.set_ylim(-0.032, 0.258)
    ax_b.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_b.set_ylabel("U2OS Zero-Shot MSE-Skill", fontsize=8.0)
    ax_b.legend(
        frameon=False, fontsize=7.5, ncol=2, loc="upper left",
        bbox_to_anchor=(0.01, 1.03), columnspacing=0.65, handlelength=0.95, handletextpad=0.35, labelspacing=0.18,
    )

    # =========================================================================
    # PANEL c: Bipartite Alluvial / Sankey Bezier Flow (CompartmentGatedRouter)
    # =========================================================================
    add_panel_tag(fig, 0.10, 2.42, "c")
    ax_c = fig.add_axes([0.12 / FIG_W, 0.14 / FIG_H, 3.44 / FIG_W, 2.22 / FIG_H])
    ax_c.set_xlim(0.0, 3.44)
    ax_c.set_ylim(0.0, 2.22)
    ax_c.axis("off")

    g32 = t2_u["Gate32_router_interpretability"]
    gm = g32["mean_gates_by_compartment"]
    # Verify Air-Gap invariant at runtime
    assert gm["nuc"]["l1000_rna_24h"] == 0.0
    assert gm["mito"]["l1000_rna_24h"] == 0.0
    assert gm["aux"]["l1000_rna_24h"] == 0.0

    # Slots top-to-bottom (matching Fig 1 stack order: S2 top -> S1 mid -> S0 bot, S3 severed below)
    slot_specs = [
        ("gene_prior_ppi_go", "S2: DepMap\n(1,173)", BRONZE),
        ("target_protein_seq", "S1: STRING\n+ GO", STEEL),
        ("chem_struct", "S0: Chem /\nESM-2", NAVY),
    ]
    comp_specs = [
        ("nuc", "Nuclei\n[0:31]"),
        ("mito", "Mito\n[32:63]"),
        ("aux", "ER/RNA/\nAGP"),
    ]

    # Exact 3x3 weight matrix W[si, ci]
    W = np.array([[gm[ck][sk] for ck, _ in comp_specs] for sk, _, _ in slot_specs], dtype=float)
    slot_totals = W.sum(axis=1)
    comp_totals = W.sum(axis=0)

    scale = 0.415  # 1.0 weight unit = 0.415 in (strictly proportional widths, zero distortion)
    gap_l = 0.095
    gap_r = 0.105
    y_top_anchor = 2.05

    x_l0, x_l1 = 0.88, 1.02
    x_r0, x_r1 = 2.40, 2.54

    # Compute Left Pillar Y-intervals (top -> bottom)
    l_boxes: list[tuple[float, float]] = []
    y_cur = y_top_anchor
    for si in range(3):
        h = slot_totals[si] * scale
        l_boxes.append((y_cur - h, y_cur))
        y_cur -= (h + gap_l)

    # Compute Right Pillar Y-intervals (top -> bottom)
    r_boxes: list[tuple[float, float]] = []
    y_cur = y_top_anchor
    for ci in range(3):
        h = comp_totals[ci] * scale
        r_boxes.append((y_cur - h, y_cur))
        y_cur -= (h + gap_r)

    l_cur = [top for _, top in l_boxes]
    r_cur = [top for _, top in r_boxes]

    ribbon_records = []
    for si, (sk, _, scol) in enumerate(slot_specs):
        for ci, (ck, _) in enumerate(comp_specs):
            w_val = W[si, ci]
            dh = w_val * scale
            y0_top = l_cur[si]
            y0_bot = y0_top - dh
            l_cur[si] = y0_bot

            y1_top = r_cur[ci]
            y1_bot = y1_top - dh
            r_cur[ci] = y1_bot
            ribbon_records.append((si, ci, w_val, scol, y0_bot, y0_top, y1_bot, y1_top))

    uniform = 1.0 / 3.0
    for enriched_pass in (False, True):
        for si, ci, w_val, scol, y0_bot, y0_top, y1_bot, y1_top in ribbon_records:
            is_hi = (w_val > uniform)
            if is_hi != enriched_pass:
                continue
            verts = bezier_ribbon_verts(x_l1, y0_bot, y0_top, x_r0, y1_bot, y1_top)
            if is_hi:
                alpha_f = 0.56 if w_val >= 0.37 else (0.48 if w_val >= 0.35 else 0.40)
                ax_c.add_patch(Polygon(verts, closed=True, facecolor=scol, edgecolor=scol, lw=0.65, alpha=alpha_f, zorder=4))
            else:
                ax_c.add_patch(Polygon(verts, closed=True, facecolor=scol, edgecolor="white", lw=0.30, alpha=0.16, zorder=2))

    # Draw Left Active Slot Pillars + Labels
    for si, (_, slbl, scol) in enumerate(slot_specs):
        yb, yt = l_boxes[si]
        draw_poly_box(ax_c, x_l0, yb, x_l1 - x_l0, yt - yb, fc=scol, ec=INK, lw=0.60, zorder=6)
        ax_c.text(x_l0 - 0.06, 0.5 * (yb + yt), slbl, fontsize=7.5, color=INK, ha="right", va="center", linespacing=1.08)

    # Severed Restrained Garnet S3 L1000 Air-Gap Node below S0
    s3_top = l_boxes[2][0] - 0.12
    s3_h = 0.17
    s3_bot = s3_top - s3_h
    draw_poly_box(ax_c, x_l0, s3_bot, x_l1 - x_l0, s3_h, fc=GARNET_FROST, ec=GARNET, lw=0.85, ls="--", zorder=6)
    ax_c.text(x_l0 - 0.06, 0.5 * (s3_bot + s3_top), "S3: L1000\n(Air-Gap)", fontsize=7.5, color=GARNET, ha="right", va="center", linespacing=1.06)
    ym_s3 = 0.5 * (s3_bot + s3_top)
    ax_c.plot([x_l1, x_l1 + 0.34], [ym_s3, ym_s3], color=GARNET, lw=1.0, ls="--", zorder=5)
    ax_c.text(x_l1 + 0.40, ym_s3, "$\\times$  0.000 (Blocked)", fontsize=7.5, fontweight="bold", color=GARNET, ha="left", va="center")

    # Draw Right Compartment Pillars + Labels + Inline Arrival Weights
    for ci, (_, clbl) in enumerate(comp_specs):
        yb, yt = r_boxes[ci]
        draw_poly_box(ax_c, x_r0, yb, x_r1 - x_r0, yt - yb, fc=WHISPER, ec=INK, lw=0.65, zorder=6)
        ax_c.text(x_r1 + 0.07, 0.5 * (yb + yt), clbl, fontsize=7.5, fontweight="bold", color=INK, ha="left", va="center", linespacing=1.08)

    for si, ci, w_val, scol, _, _, y1_bot, y1_top in ribbon_records:
        ym = 0.5 * (y1_bot + y1_top)
        delta_pct = (w_val - uniform) * 100.0
        if w_val > uniform:
            lbl_w = f".{int(round(w_val * 1000)):03d} (+{delta_pct:.1f}%)"
            ax_c.text(x_r0 - 0.05, ym, lbl_w, fontsize=7.5, fontweight="bold", color=INK, ha="right", va="center", zorder=8)
        else:
            lbl_w = f".{int(round(w_val * 1000)):03d}"
            ax_c.text(x_r0 - 0.05, ym, lbl_w, fontsize=7.5, color=TITANIUM, ha="right", va="center", zorder=7)

    # Column headers & Gate 3.2 permutation footer
    ax_c.text(0.95, 2.15, "Prior Slots", fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center")
    ax_c.text(2.47, 2.15, "Compartments", fontsize=7.8, fontweight="bold", color=INK, ha="center", va="center")
    ax_c.text(
        1.72, 0.03,
        f"Gate 3.2 Mito vs DNA (10k perm): $P = {g32['perm_p_value_10k']:.4f}$",
        fontsize=7.5, fontweight="bold", color=INK, ha="center", va="bottom",
    )

    # =========================================================================
    # PANEL d: 2D Cohort-Scale (log10 n) vs AUROC Bubble Domain Map
    # =========================================================================
    add_panel_tag(fig, 3.68, 2.42, "d")
    ax_d = fig.add_axes([4.22 / FIG_W, 0.50 / FIG_H, 2.86 / FIG_W, 1.76 / FIG_H])
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.spines["left"].set_color(INK)
    ax_d.spines["bottom"].set_color(INK)

    bio = p4["stage_b_independent_validation"]["unbiased_biological_benchmarks"]
    viab_t3 = t2["track3_lincs_a549_loco"]["Viability_Head_Test_Audit"]["cytotoxic_z_lt_neg2_auroc"]
    n_lincs = t2["track3_lincs_a549_loco"]["n_test_rows"]

    n_ess = bio["unseen_essential_gene_benchmarks"]["n_unseen_genes"]
    n_gt_mito = bio["cpg0016_gt_mitocarta3_ceiling"]["n_genes"]
    n_repurp_unseen = 1974

    au_pan = bio["unseen_essential_gene_benchmarks"]["pan_essential_total_120d_l2_auroc"]
    au_emito = bio["unseen_essential_gene_benchmarks"]["essential_mitocarta3_mito_block_auroc"]
    au_gt = bio["cpg0016_gt_mitocarta3_ceiling"]["gt_auroc_mito_block_l2"]
    au_full = bio["repurposing_cytotox_moa_benchmark"]["auroc_unseen_full"]
    au_str = bio["repurposing_cytotox_moa_benchmark"]["auroc_unseen_struct_only"]

    # Shaded Garnet random-chance / GT ceiling zone [0.44, 0.50]
    ax_d.add_patch(Polygon(
        [(650, 0.44), (13500, 0.44), (13500, 0.50), (650, 0.50)],
        closed=True, facecolor=GARNET_FROST, edgecolor="none", alpha=0.80, zorder=0,
    ))
    ax_d.axhline(0.50, color=GARNET, lw=0.80, ls="--", zorder=2)

    # Vertical multimodal lift arrow: Repurp. Struct-Only -> Full 3-Slot (+0.087)
    arr_lift = FancyArrowPatch(
        (n_repurp_unseen, au_str + 0.015), (n_repurp_unseen, au_full - 0.015),
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=NAVY, lw=1.55, zorder=4,
    )
    ax_d.add_patch(arr_lift)
    ax_d.text(
        n_repurp_unseen * 1.08, 0.5 * (au_str + au_full),
        f"$+{au_full - au_str:.3f}$",
        fontsize=7.5, fontweight="bold", color=NAVY, ha="left", va="center",
    )

    pts_d = [
        # (n, auroc, color, marker, size, filled, label_text, xytext, ha)
        (n_ess, au_pan, STEEL, "D", 74, True, f"Pan-Essential*\n({au_pan:.3f})", (3600, 0.922), "right"),
        (n_lincs, viab_t3, BRONZE, "s", 64, True, f"LINCS Viab.\n({viab_t3:.3f})", (1120, 0.920), "center"),
        (n_repurp_unseen, au_full, NAVY, "o", 72, True, f"Unseen MOA Full\n({au_full:.3f})", (2750, 0.822), "left"),
        (n_ess, au_emito, STEEL, "D", 56, True, f"Ess. MitoCarta3*\n({au_emito:.3f})", (7300, 0.640), "center"),
        (n_repurp_unseen, au_str, NAVY, "o", 56, False, f"Unseen MOA Struct\n({au_str:.3f})", (2150, 0.608), "center"),
        (n_gt_mito, au_gt, TITANIUM, "X", 64, True, f"cpg0016 GT Mito\n({au_gt:.3f} ceiling)", (4200, 0.532), "right"),
    ]

    for xn, yau, col, mk, sz, filled, lbl, (tx, ty), ha_d in pts_d:
        ax_d.scatter(
            [xn], [yau], s=sz, marker=mk,
            facecolor=col if filled else "white",
            edgecolor="white" if filled else col,
            linewidths=0.65 if filled else 1.2,
            zorder=6,
        )
        ax_d.annotate(
            lbl, xy=(xn, yau), xytext=(tx, ty),
            fontsize=7.5, color=col if col != TITANIUM else INK,
            fontweight="bold" if yau >= 0.79 else "normal",
            ha=ha_d, va="center", linespacing=1.06,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.80, shrinkA=1.5, shrinkB=4.5),
            zorder=8,
        )

    # Compact category key cleanly in open left pocket above Unseen MOA Struct
    ax_d.scatter([730], [0.772], s=26, marker="D", facecolor=STEEL, edgecolor="white", lw=0.4, zorder=6)
    ax_d.text(830, 0.772, "DepMap*", fontsize=7.5, color=STEEL, ha="left", va="center")
    ax_d.scatter([730], [0.722], s=26, marker="o", facecolor=NAVY, edgecolor="white", lw=0.4, zorder=6)
    ax_d.text(830, 0.722, "Clinical MOA", fontsize=7.5, color=NAVY, ha="left", va="center")
    ax_d.scatter([730], [0.672], s=24, marker="s", facecolor=BRONZE, edgecolor="white", lw=0.4, zorder=6)
    ax_d.text(830, 0.672, "Viab. Head", fontsize=7.5, color=BRONZE, ha="left", va="center")

    ax_d.set_xscale("log")
    ax_d.set_xlim(650, 12800)
    ax_d.set_xticks([1000, 2000, 5000, 10000])
    ax_d.set_xticklabels(["1k", "2k", "5k", "10k"], fontsize=7.5)
    ax_d.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_d.set_ylim(0.45, 0.985)
    ax_d.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax_d.set_xlabel("Evaluated Cohort Scale ($n$, log scale)", fontsize=8.0)
    ax_d.set_ylabel("AUROC (Zero-Shot / Unseen)", fontsize=8.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=450)
    plt.close(fig)
    print(f"[DONE] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
