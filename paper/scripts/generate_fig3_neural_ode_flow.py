#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Fig. 3: Continuous Neural ODE Manifold Transport, Phase-Plane Rescue & 3D Flow Tube.

PalC_Cobalt_Titanium Master Palette Edition (0% green).
100% real checkpoint trajectories, KDEs, B6 Bures-OT ellipses, and velocity vector fields
extracted from `tier1_sc_ens/member_{0..2}.pt` on `BR00117011`, `BR00117008`, `SQ00015116`,
and endogenous `NLRP7-R693Q` patient iPSC `20250618_P34_MitoLyso.parquet` (zero synthetic data).
Nature Double-Column exact width (`7.20 x 5.60 in`), saved without `bbox_inches="tight"`.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA_NPZ = ROOT / "paper" / "figures" / "dl_candidates" / "data" / "dl_cand1_ode_flow.npz"
OUT_DIR = ROOT / "paper" / "figures" / "main"
OUT_PDF = OUT_DIR / "Fig3_Neural_ODE_Manifold_Transport.pdf"
OUT_PNG = OUT_DIR / "Fig3_Neural_ODE_Manifold_Transport.png"

FIG_W, FIG_H = 7.20, 5.60

# PalC_Cobalt_Titanium Master Palette (0% green)
NAVY = "#162B4C"         # Primary Abyssal Cobalt
STEEL = "#2F557F"        # Secondary Glacier Steel-Blue (viable rescue, WT basin, ED, iPSC)
LIGHT_STEEL = "#5B84B1"  # Light Glacier Steel
TITANIUM = "#475569"     # Brushed Cool Titanium
BRONZE = "#9C6631"       # Warm Amber-Bronze (Cladribine / auxiliary accent)
GARNET = "#922B35"       # Restrained Garnet (cytotoxic Ganetespib, Dasatinib, R693Q)
INK = "#182230"
SLATE = "#64748B"
MID_SLATE = "#94A3B8"
GRID = "#CBD5E1"
STEEL_FILL = "#DCE6F2"
GARNET_FILL = "#F7ECEE"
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


def cov_ellipse_params(cov: np.ndarray, n_std: float = 1.5) -> tuple[float, float, float]:
    """Return (width, height, angle_deg) of an n_std 2D covariance ellipse."""
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = np.maximum(vals[order], 1e-6)
    vecs = vecs[:, order]
    angle = math.degrees(math.atan2(float(vecs[1, 0]), float(vecs[0, 0])))
    width = 2.0 * n_std * math.sqrt(float(vals[0]))
    height = 2.0 * n_std * math.sqrt(float(vals[1]))
    return width, height, angle


def make_iso_projector(
    origin: tuple[float, float],
    sx: float,
    sy: float,
    sz: float,
    azim_deg: float = 28.0,
    elev_deg: float = 21.0,
):
    """Analytic 3D-to-2D orthographic projector returning (x_in, y_in, depth)."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    ux, uy = math.cos(az) * sx, 0.22 * sx
    vx, vy = -math.sin(az) * sy, -math.cos(az) * math.sin(el) * sy
    wx, wy = 0.0, math.cos(el) * sz
    du, dv, dw = -0.25, math.cos(az) * math.cos(el), math.sin(el)
    ox, oy = origin

    def proj(u: float, v: float, w: float) -> tuple[float, float, float]:
        x = ox + u * ux + v * vx + w * wx
        y = oy + u * uy + v * vy + w * wy
        depth = u * du + v * dv + w * dw
        return x, y, depth

    return proj


def main() -> None:
    mpl.rcParams.update(STYLE_RCPARAMS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA_NPZ, allow_pickle=False)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=450)

    # =========================================================================
    # PANEL a: 5-Frame Continuous ODE Single-Cell Cloud Transport (t = 0..1)
    # =========================================================================
    add_panel_tag(fig, 0.16, 5.46, "a")

    xg_1a = d["xg_1a"]
    yg_1a = d["yg_1a"]
    dmso_kde = d["dmso_kde_1a"]
    sb_kde = d["sb_gt_kde_1a"]
    gan_kde = d["gan_gt_kde_1a"]
    sb_traj = d["sb_traj_2d"]
    gan_traj = d["gan_traj_2d"]
    ed_act_5 = d["ed_mean_9"][[0, 2, 4, 6, 8]]
    evr = d["pca_evr"]

    step_indices = [0, 6, 12, 18, 24]
    t_vals = [0.00, 0.25, 0.50, 0.75, 1.00]
    w_fr = 1.155
    h_fr = 1.24
    y_fr = 3.84
    gap_fr = 0.145
    x0_start = 0.56

    dmso_lvls = np.quantile(dmso_kde[dmso_kde > dmso_kde.max() * 0.08], [0.50, 0.84])
    sb_lvls = np.quantile(sb_kde[sb_kde > sb_kde.max() * 0.08], [0.42, 0.74, 0.92])
    gan_lvls = np.quantile(gan_kde[gan_kde > gan_kde.max() * 0.08], [0.42, 0.74, 0.92])

    xlim_a = (float(xg_1a[0]), float(xg_1a[-1]))
    ylim_a = (float(yg_1a[0]) - 1.4, float(yg_1a[-1]) + 1.2)

    for idx_f, (st_i, tv) in enumerate(zip(step_indices, t_vals)):
        xf = x0_start + idx_f * (w_fr + gap_fr)
        ax = fig.add_axes([xf / FIG_W, y_fr / FIG_H, w_fr / FIG_W, h_fr / FIG_H])
        ax.set_xlim(*xlim_a)
        ax.set_ylim(*ylim_a)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SLATE)
        ax.spines["bottom"].set_color(SLATE)

        # Target ground-truth x_1 iso-density basins + faint DMSO origin contour
        ax.contour(xg_1a, yg_1a, dmso_kde, levels=dmso_lvls, colors=[MID_SLATE], linewidths=0.55, linestyles=":", zorder=1)
        ax.contourf(xg_1a, yg_1a, sb_kde, levels=[sb_lvls[0], sb_kde.max() * 1.05], colors=[STEEL_FILL], alpha=0.58, zorder=1)
        ax.contour(xg_1a, yg_1a, sb_kde, levels=sb_lvls, colors=[STEEL], linewidths=0.65, alpha=0.78, zorder=2)
        ax.contourf(xg_1a, yg_1a, gan_kde, levels=[gan_lvls[0], gan_kde.max() * 1.05], colors=[GARNET_FILL], alpha=0.58, zorder=1)
        ax.contour(xg_1a, yg_1a, gan_kde, levels=gan_lvls, colors=[GARNET], linewidths=0.65, alpha=0.78, zorder=2)

        # Intermediate velocity streamlines on middle frames
        if idx_f in (1, 2, 3):
            u_mix = 0.5 * (d["vf_sb_u"] + d["vf_gan_u"]) if idx_f == 2 else (d["vf_sb_u"] if idx_f == 1 else d["vf_gan_u"])
            v_mix = 0.5 * (d["vf_sb_v"] + d["vf_gan_v"]) if idx_f == 2 else (d["vf_sb_v"] if idx_f == 1 else d["vf_gan_v"])
            ax.streamplot(
                d["vf_1a_x"], d["vf_1a_y"], u_mix, v_mix,
                color=MID_SLATE, density=0.52, linewidth=0.46, arrowsize=0.52, zorder=2,
            )

        # Motion trails from previous slice
        if st_i > 0:
            prev_i = max(0, st_i - 4)
            segs_sb = np.stack([sb_traj[prev_i, ::2], sb_traj[st_i, ::2]], axis=1)
            segs_gn = np.stack([gan_traj[prev_i, ::2], gan_traj[st_i, ::2]], axis=1)
            ax.add_collection(LineCollection(segs_sb, colors=STEEL, linewidths=0.45, alpha=0.36, zorder=3))
            ax.add_collection(LineCollection(segs_gn, colors=GARNET, linewidths=0.45, alpha=0.36, zorder=3))

        # Transported single cells x(t)
        c_sb_dot = SLATE if idx_f == 0 else STEEL
        c_gn_dot = SLATE if idx_f == 0 else GARNET
        ax.scatter(
            sb_traj[st_i, ::2, 0], sb_traj[st_i, ::2, 1],
            s=5.5, facecolor=c_sb_dot, edgecolor="none", alpha=0.78, rasterized=True, zorder=4,
        )
        if idx_f > 0:
            ax.scatter(
                gan_traj[st_i, ::2, 0], gan_traj[st_i, ::2, 1],
                s=5.5, facecolor=c_gn_dot, edgecolor="none", alpha=0.78, rasterized=True, zorder=4,
            )

        # Rigid Gaussian B6_BuresAffineOT comparison ellipses at t = 1.00
        if idx_f == 4:
            for b_mu, b_cov in [(d["b6_sb_mu"], d["b6_sb_cov"]), (d["b6_gan_mu"], d["b6_gan_cov"])]:
                ew, eh, eang = cov_ellipse_params(b_cov, n_std=1.55)
                ax.add_patch(
                    Ellipse(
                        (float(b_mu[0]), float(b_mu[1])), ew, eh, angle=eang,
                        facecolor="none", edgecolor=NAVY, lw=1.05, ls="--", zorder=6,
                    )
                )

        if idx_f == 0:
            ax.set_ylabel(f"Morphology PC2 ({evr[1]*100:.0f}%)", labelpad=2.0)
            ax.tick_params(axis="both", labelsize=7.5, length=2.2, pad=1.8)
            ax.text(
                xlim_a[0] + 0.05 * (xlim_a[1] - xlim_a[0]),
                ylim_a[1] - 0.11 * (ylim_a[1] - ylim_a[0]),
                "DMSO ($t=0$)",
                fontsize=7.5, color=INK, zorder=7,
            )
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="x", labelsize=7.5, length=2.2, pad=1.8)
            ax.tick_params(axis="y", length=1.8)

        if idx_f == 2:
            ax.set_xlabel(f"10D core morphology PC1 ({evr[0]*100:.0f}%)", labelpad=2.5)

        if idx_f == 4:
            ax.text(
                xlim_a[0] + 0.06 * (xlim_a[1] - xlim_a[0]),
                ylim_a[1] - 0.11 * (ylim_a[1] - ylim_a[0]),
                "SB-505124", fontsize=7.5, color=STEEL, fontweight="bold", ha="left", zorder=7,
            )
            ax.text(
                xlim_a[0] + 0.06 * (xlim_a[1] - xlim_a[0]),
                ylim_a[0] + 0.05 * (ylim_a[1] - ylim_a[0]),
                "Ganetespib", fontsize=7.5, color=GARNET, fontweight="bold", ha="left", zorder=7,
            )

        # Frameless header math + live Active-57 Energy Distance readout
        fig.text(
            (xf + 0.5 * w_fr) / FIG_W, (y_fr + h_fr + 0.22) / FIG_H,
            rf"$t = {tv:.2f}$", ha="center", va="bottom", fontsize=8.2, color=INK,
        )
        fig.text(
            (xf + 0.5 * w_fr) / FIG_W, (y_fr + h_fr + 0.06) / FIG_H,
            rf"$\mathrm{{ED}} = {float(ed_act_5[idx_f]):.2f}$",
            ha="center", va="bottom", fontsize=7.5, color=STEEL if idx_f == 4 else SLATE,
        )

    # Compact legend strip under Panel a (pure lines/markers, zero boxes)
    ax_leg_a = fig.add_axes([0.56 / FIG_W, 3.44 / FIG_H, 6.36 / FIG_W, 0.18 / FIG_H])
    ax_leg_a.set_xlim(0.0, 6.36)
    ax_leg_a.set_ylim(0.0, 1.0)
    ax_leg_a.axis("off")
    ax_leg_a.scatter([0.08], [0.5], s=16, color=STEEL)
    ax_leg_a.text(0.18, 0.5, r"Viable flow (SB-505124, $s=0.87$) & true $\mathbf{x}_1$ KDE", va="center", fontsize=7.5, color=INK)
    ax_leg_a.scatter([2.58], [0.5], s=16, color=GARNET)
    ax_leg_a.text(2.68, 0.5, r"Cytotoxic tail flow (Ganetespib, $s=0.19$)", va="center", fontsize=7.5, color=INK)
    ax_leg_a.plot([4.66, 4.88], [0.5, 0.5], color=NAVY, lw=1.1, ls="--")
    ax_leg_a.text(4.94, 0.5, "B6 Gaussian OT ellipse", va="center", fontsize=7.5, color=NAVY)

    # =========================================================================
    # PANEL b: Patient NLRP7-R693Q -> WT Phase-Plane Vector Field & Curvature
    # =========================================================================
    add_panel_tag(fig, 0.16, 3.34, "b")
    ax_b = fig.add_axes([0.58 / FIG_W, 0.54 / FIG_H, 2.04 / FIG_W, 2.58 / FIG_H])
    ax_b.set_xlim(-0.98, 1.62)
    ax_b.set_ylim(-1.26, 0.98)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(SLATE)
    ax_b.spines["bottom"].set_color(SLATE)

    # Background shared velocity streamlines v_theta(x, t) at tau(u_s) = 0
    ax_b.streamplot(
        d["p34_vfx"], d["p34_vfy"], d["p34_vfu"], d["p34_vfv"],
        color=GRID, density=0.82, linewidth=0.52, arrowsize=0.58, zorder=1,
    )

    # Compact R693Q & WT core iso-density basins
    rq_k = d["p34_rq_kde"]
    wt_k = d["p34_wt_kde"]
    rq_lv = np.quantile(rq_k[rq_k > rq_k.max() * 0.15], [0.72, 0.91])
    wt_lv = np.quantile(wt_k[wt_k > wt_k.max() * 0.15], [0.72, 0.91])
    ax_b.contourf(d["p34_xg"], d["p34_yg"], wt_k, levels=[wt_lv[0], wt_k.max() * 1.05], colors=[STEEL_FILL], alpha=0.68, zorder=2)
    ax_b.contour(d["p34_xg"], d["p34_yg"], wt_k, levels=wt_lv, colors=[STEEL], linewidths=0.75, zorder=3)
    ax_b.contourf(d["p34_xg"], d["p34_yg"], rq_k, levels=[rq_lv[0], rq_k.max() * 1.05], colors=[GARNET_FILL], alpha=0.60, zorder=2)
    ax_b.contour(d["p34_xg"], d["p34_yg"], rq_k, levels=rq_lv, colors=[GARNET], linewidths=0.70, ls="--", zorder=3)

    # Individual single-cell trajectories for seocalcitol (translucent bundle)
    seo_sc = d["seo_single_trajs"]
    for j in range(seo_sc.shape[1]):
        ax_b.plot(seo_sc[:, j, 0], seo_sc[:, j, 1], color=STEEL, lw=0.35, alpha=0.14, zorder=3)

    # Dynamic nuclear swelling guardrail line (max(0.10, v0 + 0.05) = +0.29 SD on matched P34)
    halo = [pe.withStroke(linewidth=2.4, foreground="#FFFFFF")]
    v0_nuc = float(d["p34_mean_seocalcitol"][0, 0])
    nuc_cap = max(0.10, v0_nuc + 0.05)
    ax_b.axvline(nuc_cap, color=GARNET, lw=0.65, ls=":", alpha=0.75, zorder=4)
    ax_b.text(
        nuc_cap + 0.04, -1.18, rf"NucArea $\leq {nuc_cap:.2f}$",
        fontsize=7.5, color=GARNET, ha="left", va="bottom", path_effects=halo, zorder=8,
    )

    # Population ODE trajectories x(t), t in [0, 1]
    traj_specs = [
        ("seocalcitol", STEEL, "-", 1.85),
        ("apalutamide", NAVY, "-", 1.50),
        ("rolipram", LIGHT_STEEL, "--", 1.25),
        ("AZD7986", TITANIUM, "-.", 1.35),
        ("dasatinib", GARNET, "-", 1.60),
        ("cladribine", BRONZE, "-", 1.60),
    ]
    end_pts: dict[str, tuple[float, float, float]] = {}
    for kname, col, ls, lw in traj_specs:
        tr = d[f"p34_mean_{kname}"]
        meta = d[f"p34_meta_{kname}"]
        xs, ys = tr[:, 0], tr[:, 3]
        ax_b.plot(xs, ys, color=col, ls=ls, lw=lw, zorder=6)
        ax_b.add_patch(
            FancyArrowPatch(
                (float(xs[-3]), float(ys[-3])), (float(xs[-1]), float(ys[-1])),
                arrowstyle="-|>,head_length=4.0,head_width=2.4",
                color=col, lw=lw, zorder=7,
            )
        )
        end_pts[kname] = (float(xs[-1]), float(ys[-1]), float(meta[2]))

    # R693Q origin marker & WT basin callout in open corners
    tr0 = d["p34_mean_seocalcitol"][0]
    ax_b.scatter([float(tr0[0])], [float(tr0[3])], s=28, facecolor=GARNET, edgecolor="white", lw=0.6, zorder=8)
    ax_b.annotate(
        "R693Q ($t=0$)",
        xy=(float(tr0[0]), float(tr0[3])), xytext=(-0.94, -0.88),
        fontsize=7.5, color=GARNET, path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=GARNET, lw=0.55), zorder=9,
    )
    ax_b.text(
        -0.62, 0.92, "WT basin\n($\\tau = 0$)",
        fontsize=7.5, color=STEEL, fontweight="bold", ha="left", va="top", path_effects=halo, zorder=9,
    )

    # Clean non-overlapping trajectory callouts with real curvature kappa
    sx_e, sy_e, sk_v = end_pts["seocalcitol"]
    ax_b.annotate(
        rf"Seocalcitol ($\kappa={sk_v:.2f}$)",
        xy=(sx_e, sy_e), xytext=(-0.94, 0.42),
        fontsize=7.5, color=STEEL, path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.55), zorder=9,
    )
    ax_e, ay_e, _ = end_pts["apalutamide"]
    ax_b.annotate(
        "Apalutamide / Rolipram",
        xy=(ax_e, ay_e), xytext=(-0.94, -0.22),
        fontsize=7.5, color=NAVY, path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.55), zorder=9,
    )
    zx_e, zy_e, zk_v = end_pts["AZD7986"]
    ax_b.annotate(
        rf"AZD7986 ($\kappa={zk_v:.2f}$)",
        xy=(zx_e, zy_e), xytext=(-0.86, -0.46),
        fontsize=7.5, color=TITANIUM, path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=TITANIUM, lw=0.55), zorder=9,
    )
    dx_e, dy_e, dk_v = end_pts["dasatinib"]
    ax_b.annotate(
        rf"Dasatinib ($\kappa={dk_v:.2f}$)",
        xy=(min(dx_e, 1.54), dy_e), xytext=(0.36, -0.86),
        fontsize=7.5, color=GARNET, path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=GARNET, lw=0.55), zorder=9,
    )
    cx_e, cy_e, ck_v = end_pts["cladribine"]
    ax_b.annotate(
        rf"Cladribine ($\kappa={ck_v:.2f}$)",
        xy=(min(cx_e, 1.54), cy_e), xytext=(0.24, 0.80),
        fontsize=7.5, color=BRONZE, path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=BRONZE, lw=0.55), zorder=9,
    )

    ax_b.set_xlabel("Patient iPSC NucArea (WT SD)", labelpad=2.5)
    ax_b.set_ylabel("Perinuclear Mito (WT SD)", labelpad=2.0)
    ax_b.tick_params(axis="both", labelsize=7.5, length=2.4, pad=1.8)

    # =========================================================================
    # PANEL c: Orthographic 3D Space-Time Flow Tube (t x PC1 x PC2, NO Axes3D!)
    # =========================================================================
    add_panel_tag(fig, 2.74, 3.34, "c")
    ax_c = fig.add_axes([2.72 / FIG_W, 0.44 / FIG_H, 2.26 / FIG_W, 2.86 / FIG_H])
    ax_c.set_xlim(0.0, 2.26)
    ax_c.set_ylim(0.0, 2.86)
    ax_c.set_aspect("equal")
    ax_c.axis("off")

    tube_sb = d["tube_sb_2d"]
    tube_gn = d["tube_gan_2d"]
    spd_sb = d["tube_sb_spd"]
    spd_gn = d["tube_gan_spd"]

    all_tube = np.concatenate([tube_sb, tube_gn], axis=1)
    all_spd = np.concatenate([spd_sb, spd_gn], axis=1)
    v_mid = float(np.median(all_tube[:, :, 0]))
    v_span = max(float(np.percentile(all_tube[:, :, 0], 96) - np.percentile(all_tube[:, :, 0], 4)), 1.0)
    w_mid = float(np.median(all_tube[:, :, 1]))
    w_span = max(float(np.percentile(all_tube[:, :, 1], 96) - np.percentile(all_tube[:, :, 1], 4)), 1.0)

    proj3d = make_iso_projector(origin=(0.60, 1.34), sx=1.14, sy=0.46, sz=0.60, azim_deg=28.0, elev_deg=22.0)

    # Draw 3 isometric time cross-section planes at t = 0.0, 0.5, 1.0 with labels centered cleanly on TOP
    for u_t, lbl_t in [(0.0, "$t=0$"), (0.5, "$t=0.5$"), (1.0, "$t=1$")]:
        corners_3d = [(u_t, -0.95, -0.95), (u_t, 0.95, -0.95), (u_t, 0.95, 0.95), (u_t, -0.95, 0.95)]
        pts2 = [(proj3d(u, v, w)[0], proj3d(u, v, w)[1]) for u, v, w in corners_3d]
        ax_c.add_patch(
            Polygon(
                pts2, closed=True, facecolor=ICE, edgecolor=GRID,
                lw=0.65, alpha=0.62, zorder=2.0 + u_t * 4.0,
            )
        )
        tx_top, ty_top, _ = proj3d(u_t, 0.22, 1.05)
        ax_c.text(tx_top, ty_top, lbl_t, fontsize=7.5, color=INK, ha="center", va="bottom", zorder=20)

    # Axis guide arrows along t, PC1, and PC2 in open margin space
    p_t0 = proj3d(0.0, 1.04, -1.04)[:2]
    p_t1 = proj3d(1.06, 1.04, -1.04)[:2]
    ax_c.add_patch(FancyArrowPatch(p_t0, p_t1, arrowstyle="-|>,head_length=4.0,head_width=2.2", color=SLATE, lw=0.75, zorder=18))
    ax_c.text(0.5 * (p_t0[0] + p_t1[0]) + 0.06, 0.5 * (p_t0[1] + p_t1[1]) - 0.16, "ODE time $t$", fontsize=7.5, color=INK, ha="center")

    p_v0 = proj3d(0.0, -0.95, -0.95)[:2]
    p_v1 = proj3d(0.0, 0.95, -0.95)[:2]
    ax_c.add_patch(FancyArrowPatch(p_v0, p_v1, arrowstyle="-|>,head_length=3.6,head_width=2.0", color=SLATE, lw=0.65, zorder=18))
    ax_c.text(0.5 * (p_v0[0] + p_v1[0]) - 0.24, 0.5 * (p_v0[1] + p_v1[1]) - 0.06, "PC1", fontsize=7.5, color=SLATE, ha="right")

    p_w0 = proj3d(0.0, -0.95, -0.95)[:2]
    p_w1 = proj3d(0.0, -0.95, 1.04)[:2]
    ax_c.add_patch(FancyArrowPatch(p_w0, p_w1, arrowstyle="-|>,head_length=3.6,head_width=2.0", color=SLATE, lw=0.65, zorder=18))
    ax_c.text(p_w1[0] - 0.08, p_w1[1] + 0.06, "PC2", fontsize=7.5, color=SLATE, ha="right")

    # PalC zero-green speed colormap (Cool Slate -> Glacier Steel -> Abyssal Cobalt -> Bronze -> Garnet)
    speed_cmap = mcolors.LinearSegmentedColormap.from_list(
        "palc_speed", [MID_SLATE, LIGHT_STEEL, STEEL, NAVY, BRONZE, GARNET]
    )
    vmin_s = float(np.percentile(all_spd, 5))
    vmax_s = float(np.percentile(all_spd, 95))
    norm_s = plt.Normalize(vmin=vmin_s, vmax=vmax_s)

    # Depth-sorted 3D space-time trajectory segments
    K_tube = all_tube.shape[0] - 1
    n_cells_tube = all_tube.shape[1]
    seg_records: list[tuple[float, list[tuple[float, float]], float]] = []
    for ci in range(n_cells_tube):
        v_st = float(np.clip((all_tube[0, ci, 0] - v_mid) / (0.55 * v_span), -0.92, 0.92))
        w_st = float(np.clip((all_tube[0, ci, 1] - w_mid) / (0.55 * w_span), -0.92, 0.92))
        xs0, ys0, _ = proj3d(0.0, v_st, w_st)
        ax_c.scatter([xs0], [ys0], s=4.5, facecolor=SLATE, edgecolor="none", alpha=0.65, zorder=3)

        for s in range(K_tube):
            u0, u1 = s / float(K_tube), (s + 1) / float(K_tube)
            v0 = float(np.clip((all_tube[s, ci, 0] - v_mid) / (0.55 * v_span), -0.92, 0.92))
            w0 = float(np.clip((all_tube[s, ci, 1] - w_mid) / (0.55 * w_span), -0.92, 0.92))
            v1 = float(np.clip((all_tube[s + 1, ci, 0] - v_mid) / (0.55 * v_span), -0.92, 0.92))
            w1 = float(np.clip((all_tube[s + 1, ci, 1] - w_mid) / (0.55 * w_span), -0.92, 0.92))
            x0p, y0p, dp0 = proj3d(u0, v0, w0)
            x1p, y1p, dp1 = proj3d(u1, v1, w1)
            spd_m = 0.5 * float(all_spd[s, ci] + all_spd[s + 1, ci])
            seg_records.append((0.5 * (dp0 + dp1) + 2.5 * u0, [(x0p, y0p), (x1p, y1p)], spd_m))

    seg_records.sort(key=lambda r: r[0])
    segs_xy = [r[1] for r in seg_records]
    segs_c = np.array([r[2] for r in seg_records], dtype=float)
    lc_tube = LineCollection(segs_xy, cmap=speed_cmap, norm=norm_s, linewidths=0.82, alpha=0.84, capstyle="round", zorder=8)
    lc_tube.set_array(segs_c)
    ax_c.add_collection(lc_tube)

    # Terminal t=1 dots on front plane
    for ci in range(n_cells_tube):
        v_end = float(np.clip((all_tube[-1, ci, 0] - v_mid) / (0.55 * v_span), -0.92, 0.92))
        w_end = float(np.clip((all_tube[-1, ci, 1] - w_mid) / (0.55 * w_span), -0.92, 0.92))
        xe, ye, _ = proj3d(1.0, v_end, w_end)
        col_e = STEEL if ci < tube_sb.shape[1] else GARNET
        ax_c.scatter([xe], [ye], s=7.0, facecolor=col_e, edgecolor="white", lw=0.3, zorder=14)

    # Slim horizontal speed colorbar inside Panel c
    ax_cb_c = fig.add_axes([3.12 / FIG_W, 0.52 / FIG_H, 1.48 / FIG_W, 0.075 / FIG_H])
    cb_c = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm_s, cmap=speed_cmap),
        cax=ax_cb_c, orientation="horizontal",
    )
    cb_c.outline.set_linewidth(0.5)
    cb_c.outline.set_edgecolor(SLATE)
    cb_c.ax.tick_params(labelsize=7.5, length=2.0, pad=1.5)
    cb_c.set_label(r"Speed $\|\mathbf{v}_\theta(\mathbf{x}_t, t)\|_2$", fontsize=7.5, labelpad=1.5)

    # =========================================================================
    # PANEL d: Continuous t in [0,1] ED/Sinkhorn Contraction + Straightness KDE
    # =========================================================================
    add_panel_tag(fig, 5.02, 3.34, "d")

    # Top subpanel: ED(t) & Sinkhorn(t) across all 57 active unseen test conditions
    ax_d1 = fig.add_axes([5.38 / FIG_W, 2.02 / FIG_H, 1.16 / FIG_W, 1.10 / FIG_H])
    t9 = d["t_grid_9"]
    ed9 = d["ed_mean_9"]
    ed_se = d["ed_se_9"]
    sd9 = d["sd_mean_9"]

    ax_d1.spines["top"].set_visible(False)
    ax_d1.spines["left"].set_color(STEEL)
    ax_d1.spines["bottom"].set_color(SLATE)
    ax_d1.fill_between(t9, ed9 - 0.5 * ed_se, ed9 + 0.5 * ed_se, color=STEEL, alpha=0.18, edgecolor="none")
    ax_d1.plot(t9, ed9, color=STEEL, lw=1.65, marker="o", markersize=2.6)
    ax_d1.set_xlim(0.0, 1.0)
    ax_d1.set_xticks([0.0, 0.5, 1.0])
    ax_d1.set_xlabel("ODE time $t$", labelpad=1.8)
    ax_d1.set_ylabel("Active 10D ED", color=STEEL, labelpad=2.0)
    ax_d1.tick_params(axis="y", colors=STEEL, labelsize=7.5, length=2.2, pad=1.5)
    ax_d1.tick_params(axis="x", labelsize=7.5, length=2.2, pad=1.5)

    ax_d1_r = ax_d1.twinx()
    ax_d1_r.spines["top"].set_visible(False)
    ax_d1_r.spines["left"].set_visible(False)
    ax_d1_r.spines["right"].set_color(NAVY)
    ax_d1_r.spines["right"].set_linewidth(0.65)
    ax_d1_r.plot(t9, sd9, color=NAVY, lw=1.35, ls="--", marker="s", markersize=2.3)
    ax_d1_r.set_ylabel(r"Sinkhorn $S_\varepsilon$", color=NAVY, labelpad=4.0)
    ax_d1_r.tick_params(axis="y", colors=NAVY, labelsize=7.5, length=2.2, pad=1.8)

    # Bottom subpanel: 2-track ridge KDE of path straightness S
    ax_d2 = fig.add_axes([5.40 / FIG_W, 0.54 / FIG_H, 1.48 / FIG_W, 1.04 / FIG_H])
    s_grid = d["s_grid"]
    k_t1 = d["kde_s_tier1"] / max(float(d["kde_s_tier1"].max()), 1e-6) * 0.78
    k_ip = d["kde_s_ipsc"] / max(float(d["kde_s_ipsc"].max()), 1e-6) * 0.78
    med_t1 = float(d["str_tier1_stats"][2])
    med_ip = float(d["str_ipsc_stats"][2])

    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)
    ax_d2.spines["left"].set_visible(False)
    ax_d2.spines["bottom"].set_color(SLATE)
    ax_d2.set_yticks([])

    ax_d2.fill_between(s_grid, 0.0, k_t1, color=NAVY, alpha=0.24, zorder=2)
    ax_d2.plot(s_grid, k_t1, color=NAVY, lw=1.25, zorder=3)
    ax_d2.plot([med_t1, med_t1], [0.0, 0.78], color=NAVY, lw=0.95, ls="--", zorder=4)
    ax_d2.text(0.46, 0.36, f"Tier-1\n{med_t1:.2f}", fontsize=7.5, color=NAVY, va="center")

    y_off = 0.88
    ax_d2.fill_between(s_grid, y_off, y_off + k_ip, color=STEEL, alpha=0.26, zorder=5)
    ax_d2.plot(s_grid, y_off + k_ip, color=STEEL, lw=1.25, zorder=6)
    ax_d2.plot([med_ip, med_ip], [y_off, y_off + 0.78], color=STEEL, lw=0.95, ls="--", zorder=7)
    ax_d2.text(0.46, y_off + 0.36, f"iPSC\n{med_ip:.2f}", fontsize=7.5, color=STEEL, va="center")

    ax_d2.set_xlim(0.45, 1.01)
    ax_d2.set_ylim(0.0, 1.80)
    ax_d2.set_xlabel(r"Straightness $\mathcal{S}$", labelpad=2.0)
    ax_d2.tick_params(axis="x", labelsize=7.5, length=2.2, pad=1.6)

    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=450)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
