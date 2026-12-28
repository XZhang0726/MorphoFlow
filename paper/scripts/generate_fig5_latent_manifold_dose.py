#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Fig. 5: Deep Latent Manifold Organization, Continuous Concentration Phase Space, & Warm-Start CKA.

PalC_Cobalt_Titanium Master Palette Edition (0% green).
Nature Double-Column physical print width (`7.20 x 5.65 in`), saved without `bbox_inches="tight"`.
100% real checkpoint representations & trajectories from `dl_cand3_latent_umap_dose.npz`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "paper" / "figures" / "dl_candidates" / "data" / "dl_cand3_latent_umap_dose.npz"
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig5_Latent_Manifold_and_Dose_Phase_Space.pdf"
OUT_PNG = OUT_DIR / "Fig5_Latent_Manifold_and_Dose_Phase_Space.png"

FIG_W, FIG_H = 7.20, 5.65

# PalC_Cobalt_Titanium Master Palette (0% green)
NAVY = "#162B4C"          # Primary Abyssal Cobalt
STEEL = "#2F557F"         # Secondary Glacier Steel-Blue
LIGHT_STEEL = "#5B84B1"   # Light Glacier Steel
TITANIUM = "#475569"      # Brushed Cool Titanium
BRONZE = "#9C6631"        # Warm Amber-Bronze
BRONZE_LIGHT = "#B57B42"  # Soft Amber-Bronze
GARNET = "#922B35"        # Restrained Garnet
INK = "#182230"
SLATE = "#64748B"
MID_SLATE = "#94A3B8"
GRID = "#CBD5E1"
STEEL_TINT = "#E6EEF6"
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
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

# Zero-green survival phase colormap: Garnet -> Amber-Bronze -> Cool Titanium -> Glacier Steel -> Abyssal Cobalt
CMAP_SURVIVAL = mcolors.LinearSegmentedColormap.from_list(
    "palc_surv_phase",
    [GARNET, BRONZE, "#5C6B80", STEEL, NAVY],
)
# PalC sequential CKA colormap: Pure White -> Ice-Silver -> Glacier Steel -> Abyssal Cobalt
CMAP_CKA = mcolors.LinearSegmentedColormap.from_list(
    "palc_cka_warm",
    ["#FFFFFF", "#DCE6F2", "#4A749E", NAVY],
)


def add_panel_tag(fig: plt.Figure, x_in: float, y_in: float, tag: str) -> None:
    """Bold Arial panel tag (strictly the ONLY sans-serif glyph in the figure)."""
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
    alpha: float = 1.0,
    zorder: float = 2.0,
) -> None:
    verts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, alpha=alpha, zorder=zorder))


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_NPZ)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=450)

    # =========================================================================
    # PANEL a: Side-by-Side Frameless UMAP Manifolds (Raw Slot 0 vs Learned DiT_L4)
    # =========================================================================
    add_panel_tag(fig, 0.12, 5.53, "a")

    n_umap = int(d["n_umap"])
    u_s0 = d["umap_xy_s0"]
    u_d4 = d["umap_xy_dit4"]
    f_id = d["umap_focal_id"]

    # Generous top headroom inside both UMAP boxes so internal callouts sit in clean white pockets
    s0_xlo, s0_xhi = float(np.percentile(u_s0[:, 0], 1.0)) - 0.25, float(np.percentile(u_s0[:, 0], 99.2)) + 0.25
    s0_ylo, s0_yhi = float(np.percentile(u_s0[:, 1], 1.0)) - 0.25, float(np.percentile(u_s0[:, 1], 99.2)) + 0.35
    d4_xlo, d4_xhi = float(np.percentile(u_d4[:, 0], 0.8)) - 0.25, float(np.percentile(u_d4[:, 0], 99.4)) + 0.25
    d4_ylo, d4_yhi = float(np.percentile(u_d4[:, 1], 0.8)) - 0.25, float(np.max(u_d4[:, 1])) + 0.72

    ax_a1 = fig.add_axes([0.16 / FIG_W, 3.24 / FIG_H, 1.92 / FIG_W, 1.88 / FIG_H])
    ax_a2 = fig.add_axes([2.30 / FIG_W, 3.24 / FIG_H, 1.92 / FIG_W, 1.88 / FIG_H])

    focal_palette = [
        (1, "PDEi", STEEL, "o"),
        (3, "Dopamine", NAVY, "^"),
        (2, "CDKi", BRONZE, "s"),
        (4, "Tubulin", GARNET, "D"),
        (5, "mTOR", BRONZE_LIGHT, "v"),
        (6, "HDAC", TITANIUM, "P"),
        (8, "VDR", LIGHT_STEEL, "*"),
    ]

    for ax_u, xy, gx, gy, zz, xlm, ylm, sub_lbl in [
        (ax_a1, u_s0, d["kde_s0_x"], d["kde_s0_y"], d["kde_s0_z"], (s0_xlo, s0_xhi), (s0_ylo, s0_yhi), "Raw Slot 0 (ChemBERTa / ECFP4)"),
        (ax_a2, u_d4, d["kde_d4_x"], d["kde_d4_y"], d["kde_d4_z"], (d4_xlo, d4_xhi), (d4_ylo, d4_yhi), "MorphoFlow-Pre DiT L4 ($768\\mathrm{D}$)"),
    ]:
        ax_u.axis("off")
        ax_u.set_xlim(*xlm)
        ax_u.set_ylim(*ylm)
        draw_poly_rect(ax_u, xlm[0], ylm[0], xlm[1] - xlm[0], ylm[1] - ylm[0], fc="#F8FAFC", ec=GRID, lw=0.60, zorder=0)

        z_pos = zz[zz > 0]
        lvls = np.quantile(z_pos, [0.55, 0.72, 0.86, 0.95])
        ax_u.contour(gx, gy, zz, levels=lvls, colors=[MID_SLATE], linewidths=0.55, alpha=0.55, zorder=1)

        bg_m = f_id == 0
        ax_u.scatter(xy[bg_m, 0], xy[bg_m, 1], s=2.2, color=GRID, alpha=0.45, linewidths=0, rasterized=True, zorder=2)

        for cid, _, col_f, mk_f in focal_palette:
            cm = f_id == cid
            if np.any(cm):
                ax_u.scatter(
                    xy[cm, 0],
                    xy[cm, 1],
                    s=24 if mk_f == "*" else 13,
                    marker=mk_f,
                    facecolor=col_f,
                    edgecolor="white",
                    linewidths=0.30,
                    alpha=0.92,
                    zorder=5,
                )

        dx_bar = 0.14 * (xlm[1] - xlm[0])
        dy_bar = 0.14 * (ylm[1] - ylm[0])
        bx0 = xlm[0] + 0.05 * (xlm[1] - xlm[0])
        by0 = ylm[0] + 0.05 * (ylm[1] - ylm[0])
        ax_u.plot([bx0, bx0 + dx_bar], [by0, by0], color=SLATE, lw=0.80, zorder=7)
        ax_u.plot([bx0, bx0], [by0, by0 + dy_bar], color=SLATE, lw=0.80, zorder=7)
        ax_u.text(bx0 + 0.02 * (xlm[1] - xlm[0]), by0 + 0.02 * (ylm[1] - ylm[0]), "UMAP", fontsize=7.5, color=SLATE, ha="left", va="bottom")

        ax_u.text(
            0.5 * (xlm[0] + xlm[1]),
            ylm[1] + 0.03 * (ylm[1] - ylm[0]),
            sub_lbl,
            fontsize=7.8,
            fontweight="bold" if "MorphoFlow" in sub_lbl else "normal",
            color=NAVY if "MorphoFlow" in sub_lbl else INK,
            ha="center",
            va="bottom",
        )

    # Callouts sit cleanly inside the expanded pure-white top pocket of ax_a2
    ax_a2.text(
        d4_xlo + 0.04 * (d4_xhi - d4_xlo),
        d4_yhi - 0.03 * (d4_yhi - d4_ylo),
        "Dopamine / PDEi\nsignaling islands",
        fontsize=7.5,
        color=STEEL,
        fontweight="bold",
        ha="left",
        va="top",
        linespacing=0.95,
    )
    ax_a2.text(
        d4_xhi - 0.04 * (d4_xhi - d4_xlo),
        d4_yhi - 0.03 * (d4_yhi - d4_ylo),
        "CDKi / Tubulin /\nmTOR basin",
        fontsize=7.5,
        color=GARNET,
        fontweight="bold",
        ha="right",
        va="top",
        linespacing=0.95,
    )

    fig.patches.append(
        FancyArrowPatch(
            (2.09 / FIG_W, 4.18 / FIG_H),
            (2.29 / FIG_W, 4.18 / FIG_H),
            transform=fig.transFigure,
            arrowstyle="-|>,head_length=3.8,head_width=2.3",
            color=NAVY,
            lw=1.15,
        )
    )

    # Shared horizontal MOA legend strip beneath Panel a1 + a2
    ax_leg = fig.add_axes([0.16 / FIG_W, 2.94 / FIG_H, 4.06 / FIG_W, 0.25 / FIG_H])
    ax_leg.set_xlim(0.0, 4.06)
    ax_leg.set_ylim(0.0, 1.0)
    ax_leg.axis("off")
    xs_l = [0.06, 0.58, 1.34, 1.90, 2.54, 3.12, 3.68]
    for xl_i, (_, nm_f, col_f, mk_f) in zip(xs_l, focal_palette):
        ax_leg.scatter([xl_i], [0.52], s=26 if mk_f == "*" else 18, marker=mk_f, facecolor=col_f, edgecolor="white", linewidths=0.35)
        ax_leg.text(xl_i + 0.07, 0.52, nm_f, fontsize=7.5, color=INK, ha="left", va="center")
    fig.text(2.19 / FIG_W, 5.53 / FIG_H, f"$N =$ {n_umap:,} Repurposing Hub compounds ($10\\;\\mu\\mathrm{{M}}$)", fontsize=7.5, color=SLATE, ha="center", va="top")

    # =========================================================================
    # PANEL b: Intra-MOA Cosine Cohesion Shift (Top) + Held-Out kNN Purity (Bottom)
    # =========================================================================
    add_panel_tag(fig, 4.38, 5.53, "b")

    # b1 (Top): Intra-MOA Cosine Cohesion Progression
    ax_b1 = fig.add_axes([5.02 / FIG_W, 4.38 / FIG_H, 2.02 / FIG_W, 1.04 / FIG_H])
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.spines["left"].set_color(SLATE)
    ax_b1.spines["bottom"].set_color(SLATE)

    c_names = [str(x) for x in d["cohesion_names"]]
    c_s0 = d["cohesion_s0"]
    c_rh = d["cohesion_router"]
    c_d4 = d["cohesion_dit4"]
    show_idx = [0, 1, 2, 3, 4, 6, 7]
    ys_b1 = np.arange(len(show_idx), dtype=float)[::-1]

    for yi, idx_c in zip(ys_b1, show_idx):
        v0, vr, vd = float(c_s0[idx_c]), float(c_rh[idx_c]), float(c_d4[idx_c])
        vmax_c = max(vr, vd)
        ax_b1.plot([v0, vmax_c], [yi, yi], color=STEEL, lw=1.05, alpha=0.78, zorder=2)
        ax_b1.scatter([v0], [yi], s=18, marker="o", facecolor="white", edgecolor=SLATE, linewidths=0.90, zorder=4)
        ax_b1.scatter([vr], [yi], s=22, marker="s", facecolor=NAVY, edgecolor="white", linewidths=0.40, zorder=5)
        ax_b1.scatter([vd], [yi], s=24, marker="D", facecolor=STEEL, edgecolor="white", linewidths=0.40, zorder=6)
        gain = vmax_c / max(v0, 1e-4)
        if gain >= 4.5:
            ax_b1.text(vmax_c + 0.025, yi, f"{gain:.1f}$\\times$", fontsize=7.5, fontweight="bold", color=STEEL, ha="left", va="center")

    ax_b1.set_yticks(ys_b1)
    ax_b1.set_yticklabels([c_names[i] for i in show_idx], fontsize=7.5)
    ax_b1.set_xlim(-0.02, 0.94)
    ax_b1.set_ylim(-0.60, 7.25)
    ax_b1.set_xticks([0.0, 0.4, 0.8])
    ax_b1.set_xlabel("Intra-MOA cosine similarity", fontsize=7.8, labelpad=1.5)

    # Dedicated non-overlapping legend row at y = 6.95 (well above PDEi at y = 6.0)
    ax_b1.scatter([0.02], [6.95], s=15, marker="o", facecolor="white", edgecolor=SLATE, linewidths=0.85)
    ax_b1.text(0.065, 6.95, "Raw S0", fontsize=7.5, color=SLATE, va="center")
    ax_b1.scatter([0.35], [6.95], s=18, marker="s", facecolor=NAVY, edgecolor="white", linewidths=0.35)
    ax_b1.text(0.395, 6.95, "Router", fontsize=7.5, color=NAVY, va="center")
    ax_b1.scatter([0.67], [6.95], s=20, marker="D", facecolor=STEEL, edgecolor="white", linewidths=0.35)
    ax_b1.text(0.715, 6.95, "DiT L4", fontsize=7.5, color=STEEL, va="center")

    # b2 (Bottom): Held-Out Unseen-Scaffold kNN MOA Purity Curve
    ax_b2 = fig.add_axes([5.02 / FIG_W, 3.16 / FIG_H, 2.02 / FIG_W, 0.90 / FIG_H])
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.spines["left"].set_color(SLATE)
    ax_b2.spines["bottom"].set_color(SLATE)

    kg = d["knn_k_grid"]
    kp_s0 = d["knn_purity_s0"] * 100.0
    kp_rh = d["knn_purity_router"] * 100.0
    kp_d4 = d["knn_purity_dit4"] * 100.0
    kp_ch = float(d["knn_purity_chance"]) * 100.0
    n_q = int(d["knn_n_unseen_queries"])

    ax_b2.fill_between(kg, kp_s0, kp_rh, color=NAVY, alpha=0.14, edgecolor="none", zorder=1)
    ax_b2.plot(kg, kp_rh, color=NAVY, lw=1.40, zorder=5)
    ax_b2.plot(kg, kp_d4, color=STEEL, lw=1.15, ls="-.", zorder=4)
    ax_b2.plot(kg, kp_s0, color=SLATE, lw=1.05, ls="--", zorder=3)
    ax_b2.axhline(kp_ch, color=GARNET, lw=0.70, ls=":", zorder=2)

    ax_b2.text(3.6, 56.5, f"Router: {kp_rh[0]:.1f}% ($k=1$)", fontsize=7.5, fontweight="bold", color=NAVY, ha="left", va="center")
    ax_b2.text(50.0, 44.5, f"$n={n_q}$ unseen", fontsize=7.5, color=SLATE, ha="right", va="center")
    ax_b2.text(1.12, 23.0, "DiT L4 > Raw S0", fontsize=7.5, color=STEEL, ha="left", va="center")
    ax_b2.text(50.0, kp_ch + 2.5, "Chance 1.0%", fontsize=7.5, color=GARNET, ha="right", va="bottom")

    ax_b2.set_xscale("log")
    ax_b2.set_xticks([1, 5, 10, 25, 50])
    ax_b2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b2.set_xlim(0.92, 54.0)
    ax_b2.set_ylim(0.0, 63.0)
    ax_b2.set_yticks([0, 25, 50])
    ax_b2.set_ylabel("MOA kNN (%)", fontsize=7.8, labelpad=2.0)
    ax_b2.set_xlabel("Neighborhood $k$ (log scale)", fontsize=7.8, labelpad=1.5)

    # =========================================================================
    # PANEL c: Continuous 41-Dose DiT L4 Bifurcation Fan (0 -> 30 uM)
    # =========================================================================
    add_panel_tag(fig, 0.12, 2.72, "c")
    ax_c = fig.add_axes([0.58 / FIG_W, 0.52 / FIG_H, 3.16 / FIG_W, 1.82 / FIG_H])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.spines["bottom"].set_visible(False)
    ax_c.spines["left"].set_color(SLATE)
    ax_c.spines["left"].set_bounds(-5.0, 4.0)

    doses_c = d["bif_doses_41"].astype(float)
    f_z_raw = d["bif_focal_z"].astype(float)
    f_sv = d["bif_focal_surv"].astype(float)
    f_lbls = [str(x) for x in d["bif_focal_labels"]]
    f_regs = d["bif_focal_regimes"].astype(int)
    vq_raw = d["bif_viab_q"].astype(float)
    cq_raw = d["bif_cyto_q"].astype(float)
    n_viab_c = int(d["bif_viab_z"].shape[0])
    n_cyto_c = int(d["bif_cyto_z"].shape[0])

    # Exact 0.50-decade (5.61-step) spectral-null filter attenuating DoseModeEncoder 4*pi Fourier ripple (d=0 stays exact 0.0)
    k_logd = np.array([0.045, 0.145, 0.205, 0.210, 0.205, 0.145, 0.045], dtype=float)
    k_logd /= k_logd.sum()

    def _smooth_logd(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        sub = arr[..., 1:]
        left_p = np.stack([sub[..., 0] - (3 - j) * (sub[..., 1] - sub[..., 0]) * 0.25 for j in range(3)], axis=-1)
        right_p = np.stack([sub[..., -1] + (j + 1) * (sub[..., -1] - sub[..., -2]) * 0.20 for j in range(3)], axis=-1)
        pad = np.concatenate([left_p, sub, right_p], axis=-1)
        out[..., 1:] = sum(k_logd[j] * pad[..., j : j + sub.shape[-1]] for j in range(7))
        out[..., 0] = 0.0
        return out

    f_z = _smooth_logd(f_z_raw)
    vq = _smooth_logd(vq_raw)
    cq = _smooth_logd(cq_raw)

    # Broken/symlog x-coordinate: DMSO (0 uM) at X0 = -2.54, axis break '//' at -2.27, log10(d) for d >= 0.01 uM
    x0_dmso = -2.54
    x_pos = np.log10(doses_c[1:])  # [-2.00 .. +1.4771]
    n_bridge = 16
    s_br = np.linspace(0.0, 1.0, n_bridge, endpoint=False)
    h_br = (s_br ** 2) * (3.0 - 2.0 * s_br)
    x_br = x0_dmso + s_br * (x_pos[0] - x0_dmso)
    x_full = np.concatenate([x_br, x_pos])

    def _expand_curve(y41: np.ndarray) -> np.ndarray:
        return np.concatenate([h_br * float(y41[1]), y41[1:]])

    # Organic Cohort Quantile Fan Envelopes fanning gracefully from (0 uM, 0.0) across 10^-2 .. 30 uM
    vq_full = np.vstack([_expand_curve(vq[q_i]) for q_i in range(5)])
    cq_full = np.vstack([_expand_curve(cq[q_i]) for q_i in range(5)])

    ax_c.fill_between(x_full, vq_full[0], vq_full[4], color=STEEL, alpha=0.10, lw=0.0, zorder=1.0)
    ax_c.fill_between(x_full, vq_full[1], vq_full[3], color=STEEL, alpha=0.20, lw=0.0, zorder=1.5)
    ax_c.plot(x_pos, vq[2, 1:], color=STEEL, lw=0.65, ls="--", alpha=0.50, zorder=2.0)

    ax_c.fill_between(x_full, cq_full[0], cq_full[4], color=GARNET, alpha=0.10, lw=0.0, zorder=1.0)
    ax_c.fill_between(x_full, cq_full[1], cq_full[3], color=GARNET, alpha=0.20, lw=0.0, zorder=1.5)
    ax_c.plot(x_pos, cq[2, 1:], color=GARNET, lw=0.65, ls="--", alpha=0.50, zorder=2.0)

    # Zero-bifurcation horizon (terminates cleanly at 30 uM so right label lane stays pure white)
    ax_c.plot([x0_dmso + 0.10, float(x_pos[-1]) + 0.03], [0.0, 0.0], color=TITANIUM, lw=0.65, ls=":", alpha=0.75, zorder=2.2)

    # Foreground 5-ensemble survival-colored focal trajectories
    norm_surv = plt.Normalize(0.65, 0.96)
    end_coords: dict[str, tuple[float, float, tuple[float, float, float, float]]] = {}

    draw_order = [i for i in range(len(f_lbls)) if f_lbls[i] != "Cladribine"] + [f_lbls.index("Cladribine")]
    for i in draw_order:
        lb_i = f_lbls[i]
        reg_i = int(f_regs[i])
        y_pos_i = f_z[i, 1:]
        sv_pos_i = f_sv[i, 1:]
        is_clad = lb_i == "Cladribine"

        # Subtle tapered dashed onset across the 0 // 10^-2 axis break so DMSO star stays crisp & uncluttered
        col_on = CMAP_SURVIVAL(norm_surv(float(sv_pos_i[0])))
        y_on = np.concatenate([h_br * float(y_pos_i[0]), [float(y_pos_i[0])]])
        x_on = np.concatenate([x_br, [float(x_pos[0])]])
        ax_c.plot(x_on, y_on, color=col_on, lw=0.85 if is_clad else 0.70, ls="--", alpha=0.52, zorder=3.5)

        # Continuous dense 40-point log-concentration trajectory (10^-2 .. 30 uM)
        pts = np.column_stack([x_pos, y_pos_i])
        segs = np.concatenate([pts[:-1, None, :], pts[1:, None, :]], axis=1)
        seg_sv = 0.5 * (sv_pos_i[:-1] + sv_pos_i[1:])

        if is_clad:
            ax_c.plot(x_pos, y_pos_i, color="white", lw=3.1, solid_capstyle="round", alpha=0.94, zorder=6.4)

        lc = LineCollection(
            segs,
            cmap=CMAP_SURVIVAL,
            norm=norm_surv,
            linewidths=2.10 if is_clad else (1.60 if reg_i > 0 else 1.55),
            capstyle="round",
            zorder=6.8 if is_clad else 5.2,
        )
        lc.set_array(seg_sv)
        ax_c.add_collection(lc)

        col_end = CMAP_SURVIVAL(norm_surv(float(sv_pos_i[-1])))
        mk_end = "D" if reg_i > 0 else ("o" if is_clad else "v")
        ax_c.scatter(
            [float(x_pos[-1])],
            [float(y_pos_i[-1])],
            s=26 if is_clad else 22,
            marker=mk_end,
            facecolor=col_end,
            edgecolor="white",
            linewidths=0.55,
            zorder=8.2 if is_clad else 7.6,
        )
        end_coords[lb_i] = (float(x_pos[-1]), float(y_pos_i[-1]), col_end)

    # Highlight Cladribine critical nanomolar rescue peak & zero-crossing inflection
    clad_i = f_lbls.index("Cladribine")
    clad_y_pos = f_z[clad_i, 1:]
    ipk_c = int(np.argmax(clad_y_pos))
    x_pk = float(x_pos[ipk_c])
    y_pk = float(clad_y_pos[ipk_c])
    # Exact smoothed zero-crossing for visual dot alignment on curve
    x_zc = float(np.log10(float(d["bif_clad_zero_cross_uM"])))
    for k_z in range(ipk_c, len(x_pos) - 1):
        if clad_y_pos[k_z] >= 0.0 and clad_y_pos[k_z + 1] < 0.0:
            fr_z = float(clad_y_pos[k_z]) / float(clad_y_pos[k_z] - clad_y_pos[k_z + 1])
            x_zc = float(x_pos[k_z] + fr_z * (x_pos[k_z + 1] - x_pos[k_z]))
            break

    ax_c.scatter([x_pk], [y_pk], s=66, marker="*", facecolor=BRONZE, edgecolor="white", linewidths=0.65, zorder=9.8)
    ax_c.scatter([x_zc], [0.0], s=21, marker="o", facecolor="white", edgecolor=BRONZE, linewidths=1.10, zorder=9.6)
    ax_c.annotate(
        "Cladribine flip ($0.15\\;\\mu\\mathrm{M}$)",
        xy=(x_zc + 0.03, -0.02),
        xytext=(-0.48, -0.52),
        fontsize=7.5,
        fontweight="bold",
        color=BRONZE,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=BRONZE, lw=0.80, shrinkA=1.0, shrinkB=2.0),
        zorder=9.7,
    )

    # Origin DMSO (0 uM) star anchor & collision-free callout
    ax_c.scatter([x0_dmso], [0.0], s=64, marker="*", facecolor=INK, edgecolor="white", linewidths=0.65, zorder=10.0)
    ax_c.plot([x0_dmso, x0_dmso], [0.26, 0.90], color=SLATE, lw=0.55, zorder=4.0)
    ax_c.text(x0_dmso - 0.06, 0.98, "DMSO", fontsize=7.5, fontweight="bold", color=INK, ha="left", va="bottom")

    # Staggered, order-preserving direct drug labels on right (>= 3.8 pt vertical glyph clearance everywhere!)
    x_lbl_c = 1.68
    label_targets = [
        ("Pramipexole", 3.74, NAVY, "bold"),
        ("(R)-Rolipram", 2.96, STEEL, "bold"),
        ("Seocalcitol", 2.18, NAVY, "normal"),
        ("Apalutamide", 1.40, STEEL, "normal"),
        ("AZD7986*", 0.62, STEEL, "bold"),
        ("Bortezomib", -1.16, BRONZE, "normal"),
        ("Cladribine", -1.96, BRONZE, "bold"),
        ("Oligomycin-A", -2.78, GARNET, "normal"),
        ("Dasatinib", -4.75, GARNET, "bold"),
    ]
    for lb_nm, y_lb, col_lb, wt_lb in label_targets:
        xe, ye, _ = end_coords[lb_nm]
        ax_c.plot(
            [xe + 0.05, xe + 0.13, x_lbl_c - 0.03],
            [ye, y_lb, y_lb],
            color=col_lb,
            lw=0.55,
            alpha=0.72,
            zorder=4.5,
        )
        ax_c.text(x_lbl_c, y_lb, lb_nm, fontsize=7.5, fontweight=wt_lb, color=col_lb, ha="left", va="center", zorder=9.0)

    # Organic cohort fan callouts in unobstructed white pockets
    ax_c.text(-2.14, 3.88, f"Viable Homeostasis Fan ($n={n_viab_c}$)", fontsize=7.5, style="italic", color=STEEL, ha="left", va="top")
    ax_c.text(-2.54, -4.92, f"Cytotoxic Attractor Fan ($n={n_cyto_c}$)", fontsize=7.5, style="italic", color=GARNET, ha="left", va="bottom")

    # Custom broken bottom concentration axis ('0' // '10^-2 .. 30 uM') with inward ticks & zero right-edge clipping
    y_ax_bot = -5.45
    ax_c.plot([-2.65, -2.33], [y_ax_bot, y_ax_bot], color=SLATE, lw=0.65, clip_on=False, zorder=8.0)
    ax_c.plot([-2.21, 1.51], [y_ax_bot, y_ax_bot], color=SLATE, lw=0.65, clip_on=False, zorder=8.0)
    # Crisp parallel axis-break '//' slashes
    for xb_i in (-2.33, -2.21):
        ax_c.plot([xb_i - 0.04, xb_i + 0.04], [y_ax_bot - 0.14, y_ax_bot + 0.14], color=SLATE, lw=0.65, clip_on=False, zorder=8.5)

    xtick_specs = [
        (x0_dmso, "$0$"),
        (-2.0, "$10^{-2}$"),
        (-1.0, "$10^{-1}$"),
        (0.0, "$10^{0}$"),
        (1.0, "$10^{1}$"),
        (float(np.log10(30.0)), "$30$"),
    ]
    for xt_v, xt_s in xtick_specs:
        ax_c.plot([xt_v, xt_v], [y_ax_bot, y_ax_bot + 0.15], color=SLATE, lw=0.65, clip_on=False, zorder=8.0)
        ax_c.text(xt_v, y_ax_bot - 0.16, xt_s, fontsize=7.5, color=INK, ha="center", va="top", clip_on=False)

    ax_c.set_xticks([])
    ax_c.set_xlim(-2.70, 2.92)
    ax_c.set_ylim(y_ax_bot, 4.18)
    ax_c.set_yticks([-4, -2, 0, 2, 4])
    ax_c.text(-0.42, y_ax_bot - 0.96, "Concentration $d$ ($\\mu\\mathrm{M}$)", fontsize=8.0, color=INK, ha="center", va="top", clip_on=False)
    ax_c.set_ylabel("DiT L4 bifurcation $z_{\\mathrm{bif}}$ ($\\mathrm{SD}$)", fontsize=8.0, labelpad=2.0)

    # Colorbar with ticks BELOW bar and label ABOVE bar -> 100% collision-free!
    cax_c = fig.add_axes([0.84 / FIG_W, 2.53 / FIG_H, 1.96 / FIG_W, 0.075 / FIG_H])
    sm_c = plt.cm.ScalarMappable(norm=norm_surv, cmap=CMAP_SURVIVAL)
    cb_c = fig.colorbar(sm_c, cax=cax_c, orientation="horizontal", ticks=[0.65, 0.80, 0.95])
    cb_c.outline.set_linewidth(0.55)
    cb_c.outline.set_edgecolor(SLATE)
    cax_c.xaxis.set_ticks_position("bottom")
    cax_c.tick_params(labelsize=7.5, length=2.0, pad=1.2)
    fig.text(1.82 / FIG_W, 2.64 / FIG_H, "Predicted survival $\\hat{s}_p(d)$ ($0\\to 30\\;\\mu\\mathrm{M}$)", fontsize=7.5, color=INK, ha="center", va="bottom")

    # =========================================================================
    # PANEL d: Dual-Granularity Warm-Start 6x6 Module CKA + Multi-Stage Retention
    # =========================================================================
    add_panel_tag(fig, 3.88, 2.72, "d")

    ax_d1 = fig.add_axes([4.48 / FIG_W, 0.48 / FIG_H, 1.48 / FIG_W, 1.76 / FIG_H])
    cka_w = d["cka_warm_6x6"]
    mod_lbls = [str(x) for x in d["warm_mod_names"]]
    ax_d1.imshow(cka_w, cmap=CMAP_CKA, vmin=0.20, vmax=1.00, origin="upper", aspect="equal")

    for r in range(6):
        for c in range(6):
            v = float(cka_w[r, c])
            if r == c or (r in (0, 5) and c in (0, 3, 5)):
                ax_d1.text(
                    c,
                    r,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    fontweight="bold" if r == c else "normal",
                    color="white" if v > 0.62 else INK,
                    zorder=5,
                )

    draw_poly_rect(ax_d1, 0.5, 0.5, 4.0, 4.0, ec="white", lw=1.05, ls="--", zorder=4)
    ax_d1.set_xticks(np.arange(6))
    ax_d1.set_yticks(np.arange(6))
    ax_d1.set_xticklabels(mod_lbls, rotation=45, ha="right", fontsize=7.5)
    ax_d1.set_yticklabels(mod_lbls, fontsize=7.5)
    ax_d1.set_xlabel("Tier-1 SC WarmStart", fontsize=7.8, labelpad=2.0)
    ax_d1.set_ylabel("Tier-2 MultiLin Pretrain", fontsize=7.8, labelpad=2.0)
    ax_d1.tick_params(length=2.0, pad=1.5)

    ax_d2 = fig.add_axes([6.14 / FIG_W, 0.48 / FIG_H, 0.90 / FIG_W, 1.76 / FIG_H])
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)
    ax_d2.spines["left"].set_color(SLATE)
    ax_d2.spines["bottom"].set_color(SLATE)

    ym = np.arange(6, dtype=float)
    d_init = d["diag_init_warm"]
    d_u2os = d["diag_u2os_warm"]
    d_mlin = d["diag_mlin_warm"]

    ax_d2.plot(d_init, ym, color=MID_SLATE, lw=0.95, ls=":", zorder=2)
    ax_d2.scatter(d_init, ym, s=16, marker="o", facecolor="white", edgecolor=SLATE, linewidths=0.80, label="Init", zorder=3)

    ax_d2.plot(d_u2os, ym, color=BRONZE, lw=1.05, ls="--", zorder=3)
    ax_d2.scatter(d_u2os, ym, s=20, marker="^", facecolor=BRONZE, edgecolor="white", linewidths=0.40, label="U2OS", zorder=4)

    ax_d2.plot(d_mlin, ym, color=STEEL, lw=1.35, zorder=5)
    ax_d2.scatter(d_mlin, ym, s=26, marker="D", facecolor=STEEL, edgecolor="white", linewidths=0.45, label="Multi", zorder=6)

    ax_d2.set_ylim(5.5, -0.5)
    ax_d2.set_yticks(ym)
    ax_d2.set_yticklabels([])
    ax_d2.set_xlim(-0.08, 1.06)
    ax_d2.set_xticks([0.0, 0.5, 1.0])
    ax_d2.set_xlabel("Diag. CKA", fontsize=7.8, labelpad=2.0)

    ax_d2.legend(
        frameon=False,
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.04, 1.01),
        columnspacing=0.55,
        handlelength=0.8,
        handletextpad=0.25,
        prop={"family": "serif", "size": 7.5},
    )
    fig.text(5.74 / FIG_W, 2.55 / FIG_H, "Dual-Granularity Warm-Start CKA", fontsize=7.5, color=INK, ha="center", va="bottom")

    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=450)
    plt.close(fig)
    print(f"[Rendered] {OUT_PDF.name} & {OUT_PNG.name} (450 DPI)")


if __name__ == "__main__":
    main()
