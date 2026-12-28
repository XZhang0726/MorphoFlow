"""Gate 0.5 Pre-Specified Transcriptome Power Audit on GEO: GSE309480.

Key methodological safeguards:
1. --gene-map-tsv (canonical HGNC map) and --l1000-gene-info-gz (or --l1000-lm-txt & --l1000-bing-txt)
   are STRICTLY MANDATORY (eliminates silent Gate 0.5 bypass!).
2. Maps Ensembl -> HGNC symbol & verified chromosome IMMEDIATELY after load, runs explicit donor-sex audit
   (XIST, RPS4Y1, DDX3Y, KDM5D, UTY, EIF1AY), and strictly whitelists verified autosomes 1..22
   BEFORE expression filtering, PCA, limma-trend EB DE, and BH-FDR!
3. Condition-blind symbol deduplication (sums FPKM per canonical autosomal symbol BEFORE log2 & DE,
   eliminating _PAR_Y expansion & winner's-curse p-value selection bias!).
4. True Smyth/Law limma-trend (smooth mean-variance spline trend on log(s^2) vs mean expression A_g,
   zero-variance offset matching limma::fitFDist, globally convergent brentq log-trigamma solver,
   and exact d0 = inf -> Normal sf limit). Returns (de_df, eb_meta) tuple so .merge() never wipes eb_d0!
5. NaN-safe BH-FDR + cleaned numeric expr_mat read (prevents NaN genome-wide FDR wipeout).
6. Autosomal-cleaned CLEAR lysosomal (56 genes) & OXPHOS MitoCarta (57 genes) panels + two-sided
   Mann-Whitney U competitive enrichment statistics.
7. Universe-restricted pre-specified CMap queries (bing_10174, lm_978, pathway_bridge) with strict
   sign verification (up: t>0, down: t<0), frozen under SHA-256 BEFORE Phase 1!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.optimize import brentq
from scipy.special import digamma, polygamma
from scipy.stats import mannwhitneyu, norm, t as student_t

AUTOSOMES = {str(i) for i in range(1, 23)}
DONOR_SEX_MARKERS = ["XIST", "RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY", "ZFY"]

# Strictly autosomal core TFEB/CLEAR lysosomal biogenesis & acidification genes (56 genes; chrX LAMP2/GLA/IDS & alias GBA excluded)
AUTOSOMAL_CLEAR_CORE = {
    "TFEB", "LAMP1", "CTSA", "CTSB", "CTSD", "CTSF", "CTSL", "CTSS", "CTSZ",
    "ATP6V0A1", "ATP6V0B", "ATP6V0C", "ATP6V0D1", "ATP6V0E1", "ATP6V1A", "ATP6V1B2",
    "ATP6V1C1", "ATP6V1D", "ATP6V1E1", "ATP6V1F", "ATP6V1G1", "ATP6V1H",
    "MCOLN1", "SQSTM1", "MAP1LC3B", "BECN1", "UVRAG", "WIPI1", "GABARAP", "GABARAPL1",
    "HEXA", "HEXB", "GBA1", "GLB1", "GNS", "GUSB", "IDUA",
    "LGMN", "LIPA", "MAN2B1", "MANBA", "NAGLU", "NEU1", "NPC1", "NPC2", "PPT1",
    "PSAP", "SCARB2", "SGSH", "SMPD1", "TPP1", "CLN3", "CLN5", "CLCN7", "RAB7A", "RRAGC",
}

# Strictly autosomal nuclear-encoded OXPHOS Complex I-V subunits (57 genes; chrX NDUFA1/COX7B excluded)
AUTOSOMAL_OXPHOS_CORE = {
    "NDUFA2", "NDUFA4", "NDUFA5", "NDUFA6", "NDUFA8", "NDUFA9", "NDUFA10",
    "NDUFB3", "NDUFB4", "NDUFB5", "NDUFB6", "NDUFB8", "NDUFB9", "NDUFB10",
    "NDUFS1", "NDUFS2", "NDUFS3", "NDUFS4", "NDUFS6", "NDUFS7", "NDUFS8", "NDUFV1", "NDUFV2",
    "SDHA", "SDHB", "SDHC", "SDHD",
    "UQCRB", "UQCRC1", "UQCRC2", "UQCRFS1", "UQCRH", "UQCRQ", "CYC1",
    "COX4I1", "COX5A", "COX5B", "COX6A1", "COX6B1", "COX6C", "COX7A2", "COX7C", "COX8A",
    "ATP5F1A", "ATP5F1B", "ATP5F1C", "ATP5F1D", "ATP5F1E", "ATP5MC1", "ATP5MC2", "ATP5MC3",
    "ATP5ME", "ATP5MF", "ATP5MG", "ATP5PB", "ATP5PD", "ATP5PF", "ATP5PO",
}


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """NaN-safe Benjamini-Hochberg FDR adjustment."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full(len(p), np.nan, dtype=np.float64)
    finite = np.isfinite(p)
    pf = p[finite]
    n = len(pf)
    if n == 0:
        return out
    order = np.argsort(pf)
    ranked = pf[order]
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty(n, dtype=np.float64)
    res[order] = adj
    out[finite] = res
    return out


def _solve_trigamma_inverse(target: float) -> float:
    """Globally convergent solver for trigamma(x) = target via brentq in log-space."""
    if target <= 1e-10:
        return float("inf")
    if target > 1e7:
        return float(1.0 / np.sqrt(target))

    def _f(u: float) -> float:
        return float(np.log(polygamma(1, np.exp(u))) - np.log(target))

    return float(np.exp(brentq(_f, -20.0, 22.0, xtol=1e-10)))


def _fit_limma_trend_prior(s2: np.ndarray, mean_expr: np.ndarray, df_resid: float) -> Tuple[float, np.ndarray, bool]:
    """Smyth/Law limma-trend Empirical-Bayes prior on log(s^2) vs mean expression A_g."""
    s2 = np.asarray(s2, dtype=np.float64)
    a_g = np.asarray(mean_expr, dtype=np.float64)
    pos = s2[np.isfinite(s2) & (s2 > 0)]
    if len(pos) < 10:
        raise RuntimeError(f"Too few positive-variance genes for limma-trend prior: {len(pos)}")
    # limma::fitFDist zero-variance offset (avoids left-truncation bias!)
    offset = max(1e-5 * float(np.median(pos)), 1e-12)
    s2_adj = np.where(np.isfinite(s2) & (s2 > offset), s2, offset)
    z = np.log(s2_adj)

    # Fit smooth mean-variance trend z_trend(A_g) via binned quantile knots + cubic spline (robust & fast)
    n_bins = min(20, max(5, len(z) // 250))
    edges = np.quantile(a_g, np.linspace(0.0, 1.0, n_bins + 1))
    bx, by = [], []
    for i in range(n_bins):
        mask = (a_g >= edges[i]) & (a_g <= edges[i + 1] if i == n_bins - 1 else a_g < edges[i + 1])
        if mask.sum() >= 5:
            bx.append(float(np.median(a_g[mask])))
            by.append(float(np.mean(z[mask])))
    if len(bx) >= 4:
        # Deduplicate strictly increasing knot x
        kx, idx_u = np.unique(bx, return_index=True)
        ky = np.array(by)[idx_u]
        if len(kx) >= 4:
            k_deg = min(3, len(kx) - 1)
            spl = UnivariateSpline(kx, ky, k=k_deg, s=len(kx) * 0.25)
            z_trend = spl(np.clip(a_g, kx[0], kx[-1]))
        else:
            z_trend = np.full_like(z, float(np.mean(z)))
    else:
        z_trend = np.full_like(z, float(np.mean(z)))

    # Smyth method-of-moments on detrended log-variance residuals
    e = z - z_trend - digamma(df_resid / 2.0) + np.log(df_resid / 2.0)
    evar = float(np.var(e, ddof=1))
    target = evar - float(polygamma(1, df_resid / 2.0))

    if target <= 1e-9:
        d0 = float("inf")
        d0_inf = True
        s0_sq_vec = np.exp(z_trend)
    else:
        x_root = _solve_trigamma_inverse(target)
        d0 = 2.0 * x_root
        d0_inf = not np.isfinite(d0)
        if d0_inf:
            s0_sq_vec = np.exp(z_trend)
        else:
            s0_sq_vec = np.exp(z_trend + digamma(d0 / 2.0) - np.log(d0 / 2.0))

    return float(d0), s0_sq_vec, d0_inf


def run_moderated_de(
    expr_log2: pd.DataFrame,
    mut_cols: List[str],
    wt_cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """limma-trend Empirical-Bayes moderated two-group t-test returning (de_df, eb_meta)."""
    X_mut = expr_log2[mut_cols].to_numpy(dtype=np.float64)
    X_wt = expr_log2[wt_cols].to_numpy(dtype=np.float64)
    if not (np.isfinite(X_mut).all() and np.isfinite(X_wt).all()):
        raise ValueError("Non-finite values passed into run_moderated_de!")

    n1, n2 = X_mut.shape[1], X_wt.shape[1]
    df_resid = float(n1 + n2 - 2)
    m1 = np.mean(X_mut, axis=1)
    m2 = np.mean(X_wt, axis=1)
    mean_expr = 0.5 * (m1 + m2)
    lfc = m1 - m2

    ss1 = np.sum((X_mut - m1[:, None]) ** 2, axis=1)
    ss2 = np.sum((X_wt - m2[:, None]) ** 2, axis=1)
    s2 = (ss1 + ss2) / df_resid

    d0, s0_sq_vec, d0_inf = _fit_limma_trend_prior(s2, mean_expr, df_resid)
    if d0_inf:
        s2_post = s0_sq_vec
    else:
        s2_post = (d0 * s0_sq_vec + df_resid * s2) / (d0 + df_resid)

    se_post = np.sqrt(np.maximum(s2_post, 1e-12) * (1.0 / n1 + 1.0 / n2))
    t_mod = lfc / np.maximum(se_post, 1e-12)
    if d0_inf:
        pvals = 2.0 * norm.sf(np.abs(t_mod))
    else:
        pvals = 2.0 * student_t.sf(np.abs(t_mod), df=d0 + df_resid)

    if not np.isfinite(pvals).all():
        raise RuntimeError("Non-finite p-values encountered in run_moderated_de")
    fdr = benjamini_hochberg(pvals)

    de_df = pd.DataFrame(
        {
            "mean_log2_mut": m1,
            "mean_log2_wt": m2,
            "mean_log2_all": mean_expr,
            "log2fc": lfc,
            "s2_raw": s2,
            "s0_sq_trend": s0_sq_vec,
            "s2_post": s2_post,
            "t_moderated": t_mod,
            "pval": pvals,
            "fdr": fdr,
        },
        index=expr_log2.index,
    )
    eb_meta = {
        "eb_d0": None if d0_inf else round(float(d0), 4),
        "eb_d0_infinite": bool(d0_inf),
        "eb_s0_sq_median": round(float(np.median(s0_sq_vec)), 6),
        "df_resid": df_resid,
    }
    return de_df, eb_meta


def _load_l1000_universes(
    gene_info_gz: Optional[Path],
    lm_txt: Optional[Path],
    bing_txt: Optional[Path],
) -> Tuple[Set[str], Set[str]]:
    if lm_txt is not None and bing_txt is not None:
        if not (lm_txt.exists() and bing_txt.exists()):
            raise FileNotFoundError(f"Missing L1000 universe txt files: {lm_txt}, {bing_txt}")
        lm = {l.strip() for l in lm_txt.read_text().splitlines() if l.strip()}
        bing = {l.strip() for l in bing_txt.read_text().splitlines() if l.strip()}
        return lm, bing
    if gene_info_gz is not None:
        if not gene_info_gz.exists():
            raise FileNotFoundError(f"Missing L1000 gene_info file: {gene_info_gz}")
        with gzip.open(gene_info_gz, "rt", encoding="utf-8") as f:
            df = pd.read_csv(f, sep="\t", dtype=str)
        sym_col = "pr_gene_symbol" if "pr_gene_symbol" in df.columns else "gene_symbol"
        lm = set(df.loc[df["pr_is_lm"] == "1", sym_col].dropna().str.strip())
        bing = set(df.loc[df["pr_is_bing"] == "1", sym_col].dropna().str.strip())
        return lm, bing
    raise ValueError("MUST supply either --l1000-gene-info-gz OR both --l1000-lm-txt and --l1000-bing-txt!")


def _camera_competitive_test(
    expr_log2: pd.DataFrame,
    de_sym: pd.DataFrame,
    mut_cols: List[str],
    wt_cols: List[str],
    gene_set: Set[str],
    eb_d0: Optional[float],
) -> Dict[str, object]:
    """Wu & Smyth (2012) limma::camera competitive gene-set test with QR-orthogonalized residuals.

    Follows Bioconductor limma::camera (R/geneset-camera.R): computes inter-gene correlation
    from the orthonormal residual space Q2 (df_resid = n - p = 4 for 3 WT vs 3 R693Q),
    transforms moderated t-statistics to normal z-equivalents, inflates within-set variance
    by VIF = 1 + (m1 - 1) * rho_bar, and evaluates the two-sided Student t-test on
    df.camera = min(df_resid, G - 2) = 4 degrees of freedom.
    """
    in_mask = de_sym["symbol"].isin(gene_set).to_numpy()
    m1 = int(in_mask.sum())
    m2 = int((~in_mask).sum())
    g_total = m1 + m2
    if m1 < 3 or m2 < 10:
        return {"n_detected": m1, "camera_p": None}
    sample_cols = list(mut_cols) + list(wt_cols)
    y_mat = expr_log2[sample_cols].to_numpy(dtype=np.float64)
    n_mut, n_wt = len(mut_cols), len(wt_cols)
    design = np.column_stack([np.ones(n_mut + n_wt), np.concatenate([np.ones(n_mut), np.zeros(n_wt)])])
    q_mat, _ = np.linalg.qr(design, mode="complete")
    q2 = q_mat[:, design.shape[1]:]  # (n, df_resid) orthonormal residual basis
    df_resid = float(n_mut + n_wt - design.shape[1])
    u_set = y_mat[in_mask] @ q2
    norms = np.linalg.norm(u_set, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    u_unit = u_set[valid] / norms[valid]
    m_eff = len(u_unit)
    s_vec = u_unit.sum(axis=0)
    rho_bar = float((np.dot(s_vec, s_vec) - m_eff) / max(m_eff * (m_eff - 1), 1))
    rho_bar_clipped = max(rho_bar, -1.0 / max(m1 - 1, 1))
    vif = 1.0 + (m1 - 1) * rho_bar_clipped

    t_mod = de_sym["t_moderated"].to_numpy(dtype=np.float64)
    df_total = (df_resid + float(eb_d0)) if (eb_d0 is not None and np.isfinite(eb_d0)) else 1e6
    z_stat = norm.ppf(np.clip(student_t.cdf(t_mod, df=df_total), 1e-15, 1.0 - 1e-15))
    delta = float(z_stat[in_mask].mean() - z_stat[~in_mask].mean())
    s_pool2 = float(((m1 - 1) * np.var(z_stat[in_mask], ddof=1) + (m2 - 1) * np.var(z_stat[~in_mask], ddof=1)) / (g_total - 2))
    t_camera = delta / np.sqrt(max(s_pool2 * (vif / m1 + 1.0 / m2), 1e-15))
    df_camera = min(df_resid, float(g_total - 2))
    p_camera = float(2.0 * student_t.sf(abs(t_camera), df=df_camera))
    return {
        "camera_rho_bar": round(rho_bar, 4),
        "camera_vif": round(vif, 4),
        "camera_t": round(float(t_camera), 4),
        "camera_df": df_camera,
        "camera_p_twosided": round(p_camera, 4),
    }


def _competitive_module_stats(de_sym: pd.DataFrame, gene_set: Set[str]) -> Dict[str, object]:
    in_mask = de_sym["symbol"].isin(gene_set)
    sub = de_sym.loc[in_mask]
    bg = de_sym.loc[~in_mask]
    if len(sub) < 3 or len(bg) < 10:
        return {"n_in_set": len(gene_set), "n_detected": int(len(sub)), "mwu_p": None}
    stat = mannwhitneyu(sub["t_moderated"].to_numpy(), bg["t_moderated"].to_numpy(), alternative="two-sided")
    return {
        "n_in_set_autosomal": len(gene_set),
        "n_detected": int(len(sub)),
        "mean_log2fc": round(float(sub["log2fc"].mean()), 4),
        "median_t": round(float(sub["t_moderated"].median()), 4),
        "n_sig_up": int(((sub["fdr"] < 0.10) & (sub["log2fc"] > 0.5)).sum()),
        "n_sig_down": int(((sub["fdr"] < 0.10) & (sub["log2fc"] < -0.5)).sum()),
        "mwu_p_twosided": float(stat.pvalue),
    }


def _signed_top_k(df_univ: pd.DataFrame, k_grid: Sequence[int]) -> Dict[str, Dict[str, List[str]]]:
    up_df = df_univ[df_univ["t_moderated"] > 0].sort_values("t_moderated", ascending=False)
    dn_df = df_univ[df_univ["t_moderated"] < 0].sort_values("t_moderated", ascending=True)
    out = {}
    for k in k_grid:
        out[f"top_{k}"] = {
            "up": up_df.head(k)["symbol"].tolist(),
            "down": dn_df.head(k)["symbol"].tolist(),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 0.5 pre-specified GSE309480 transcriptome power audit.")
    parser.add_argument("--fpkm-gz", type=Path, required=True)
    parser.add_argument("--gene-map-tsv", type=Path, required=True, help="Mandatory HGNC map (ensembl_id, symbol, chrom)")
    parser.add_argument("--l1000-gene-info-gz", type=Path, default=None)
    parser.add_argument("--l1000-lm-txt", type=Path, default=None)
    parser.add_argument("--l1000-bing-txt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if not args.fpkm_gz.exists():
        raise FileNotFoundError(f"Missing FPKM file: {args.fpkm_gz}")
    if not args.gene_map_tsv.exists():
        raise FileNotFoundError(f"Missing mandatory HGNC map: {args.gene_map_tsv}")
    lm_set, bing_set = _load_l1000_universes(args.l1000_gene_info_gz, args.l1000_lm_txt, args.l1000_bing_txt)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & clean numeric FPKM table
    raw = pd.read_csv(args.fpkm_gz, sep="\t")
    raw["ensembl_id"] = raw["gene_id"].astype(str).str.strip().str.split(".").str[0]
    mut_cols = [c for c in raw.columns if "R693Q" in c]
    wt_cols = [c for c in raw.columns if "WT" in c]
    if len(mut_cols) != 3 or len(wt_cols) != 3:
        raise RuntimeError(f"Expected 3 R693Q and 3 WT columns, got mut={mut_cols}, wt={wt_cols}")
    sample_cols = mut_cols + wt_cols

    expr_clean = raw[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    raw_clean = pd.concat([raw[["ensembl_id"]], expr_clean], axis=1)
    # Collapse duplicate Ensembl IDs (e.g., _PAR_Y) by summing FPKM condition-blindly
    raw_clean = raw_clean.groupby("ensembl_id", as_index=False)[sample_cols].sum()

    # 2. Join HGNC canonical map IMMEDIATELY BEFORE expression filter, PCA, limma-trend, and BH-FDR!
    gmap = pd.read_csv(args.gene_map_tsv, sep="\t", dtype=str)
    gmap["ensembl_id"] = gmap["ensembl_id"].astype(str).str.strip().str.split(".").str[0]
    gmap["chrom"] = gmap["chrom"].fillna("UNMAPPED").astype(str).str.strip().str.upper().str.replace("CHR", "", regex=False)
    gmap = gmap.dropna(subset=["symbol"]).drop_duplicates("ensembl_id")

    merged = raw_clean.merge(gmap[["ensembl_id", "symbol", "chrom"]], on="ensembl_id", how="left")
    merged["chrom"] = merged["chrom"].fillna("UNMAPPED")

    # Explicit Donor-Sex Audit (logged transparently before stripping sex chromosomes!)
    sex_audit = {}
    for mk in DONOR_SEX_MARKERS:
        sub_mk = merged[merged["symbol"] == mk]
        if len(sub_mk) > 0:
            sex_audit[mk] = {
                "mut_mean_fpkm": round(float(sub_mk[mut_cols].to_numpy().mean()), 2),
                "wt_mean_fpkm": round(float(sub_mk[wt_cols].to_numpy().mean()), 2),
            }

    # Condition-aware expression count before autosomal whitelisting (to report unmapped expressed fraction)
    expr_any_cond = ((merged[mut_cols] >= 1.0).sum(axis=1) >= 2) | ((merged[wt_cols] >= 1.0).sum(axis=1) >= 2)
    n_expressed_all = int(expr_any_cond.sum())
    n_unmapped_expressed = int((expr_any_cond & (merged["chrom"] == "UNMAPPED")).sum())
    n_sex_mt_expressed = int((expr_any_cond & merged["chrom"].isin(["X", "Y", "MT", "M"])).sum())

    # STRICT AUTOSOME WHITELIST (1..22 ONLY) BEFORE PCA, LIMMA-TREND, AND BH-FDR!
    auto = merged[merged["chrom"].isin(AUTOSOMES) & merged["symbol"].notna()].copy()
    # Condition-blind symbol deduplication: sum FPKM per canonical autosomal symbol BEFORE log2 & DE!
    auto_sym = auto.groupby("symbol", as_index=False)[sample_cols].sum()

    # Condition-aware expression filter: FPKM >= 1.0 in >= 2/3 samples of AT LEAST ONE genotype
    keep = ((auto_sym[mut_cols] >= 1.0).sum(axis=1) >= 2) | ((auto_sym[wt_cols] >= 1.0).sum(axis=1) >= 2)
    auto_filt = auto_sym.loc[keep].reset_index(drop=True)
    if len(auto_filt) < 1000:
        raise RuntimeError(f"Abnormally few expressed autosomal symbols: {len(auto_filt)}")

    expr_log2 = pd.DataFrame(
        np.log2(auto_filt[sample_cols].to_numpy(dtype=np.float64) + 1.0),
        columns=sample_cols,
        index=auto_filt["symbol"],
    )

    # 3. Autosomal-Only PCA Separation Check (zero donor-sex contamination!)
    vars_g = expr_log2.var(axis=1)
    top_v = expr_log2.loc[vars_g.nlargest(min(2000, len(expr_log2))).index].to_numpy().T
    top_v = top_v - top_v.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(top_v, full_matrices=False)
    pc1 = u[:, 0] * s[0]
    var_exp_pc1 = float((s[0] ** 2) / max(np.sum(s**2), 1e-12))
    pca_linearly_separable = bool((pc1[:3].max() < pc1[3:].min()) or (pc1[3:].max() < pc1[:3].min()))

    # 4. Run limma-trend Empirical-Bayes DE strictly on autosomal symbols
    de_df, eb_meta = run_moderated_de(expr_log2, mut_cols, wt_cols)
    de_sym = de_df.reset_index().rename(columns={"index": "symbol"})
    de_sym["in_l1000_lm"] = de_sym["symbol"].isin(lm_set)
    de_sym["in_l1000_bing"] = de_sym["symbol"].isin(bing_set)
    de_sym.to_parquet(args.out_dir / "gse309480_autosomal_moderated_de.parquet", index=False)

    sig_mask = (de_sym["fdr"] < 0.10) & (de_sym["log2fc"].abs() > 0.5)
    sig_syms = set(de_sym.loc[sig_mask, "symbol"])
    n_degs_fdr010 = int(sig_mask.sum())
    n_up = int((sig_mask & (de_sym["log2fc"] > 0)).sum())
    n_down = int((sig_mask & (de_sym["log2fc"] < 0)).sum())
    l1000_lm_overlap = int(len(sig_syms & lm_set))
    l1000_bing_overlap = int(len(sig_syms & bing_set))

    # 5. Competitive enrichment on strictly autosomal CLEAR & OXPHOS panels (MWU + Python CAMERA following Wu & Smyth, df=df_resid)
    clear_stats = _competitive_module_stats(de_sym, AUTOSOMAL_CLEAR_CORE)
    clear_stats.update(_camera_competitive_test(expr_log2, de_sym, mut_cols, wt_cols, AUTOSOMAL_CLEAR_CORE, eb_meta["eb_d0"]))
    oxphos_stats = _competitive_module_stats(de_sym, AUTOSOMAL_OXPHOS_CORE)
    oxphos_stats.update(_camera_competitive_test(expr_log2, de_sym, mut_cols, wt_cols, AUTOSOMAL_OXPHOS_CORE, eb_meta["eb_d0"]))

    # 6. Freeze universe-restricted pre-specified CMap queries + pathway bridges with SHA-256!
    de_bing = de_sym[de_sym["in_l1000_bing"]]
    de_lm = de_sym[de_sym["in_l1000_lm"]]

    def _pathway_sig(gene_set: Set[str], universe_df: pd.DataFrame) -> Dict[str, List[str]]:
        sub = universe_df[universe_df["symbol"].isin(gene_set)]
        return {
            "up": sub[sub["t_moderated"] > 0].sort_values("t_moderated", ascending=False)["symbol"].tolist(),
            "down": sub[sub["t_moderated"] < 0].sort_values("t_moderated", ascending=True)["symbol"].tolist(),
        }

    queries = {
        "bing_10174": _signed_top_k(de_bing, (50, 100, 150, 250)),
        "lm_978": _signed_top_k(de_lm, (25, 50, 100, 150)),
        "pathway_bridge": {
            "clear_lysosome_all_autosomal": _pathway_sig(AUTOSOMAL_CLEAR_CORE, de_sym),
            "clear_lysosome_bing": _pathway_sig(AUTOSOMAL_CLEAR_CORE, de_bing),
            "oxphos_all_autosomal": _pathway_sig(AUTOSOMAL_OXPHOS_CORE, de_sym),
            "oxphos_bing": _pathway_sig(AUTOSOMAL_OXPHOS_CORE, de_bing),
        },
    }
    query_txt = json.dumps(queries, indent=2)
    (args.out_dir / "preregistered_cmap_queries.json").write_text(query_txt)
    query_sha = hashlib.sha256(query_txt.encode()).hexdigest()

    unmapped_frac = n_unmapped_expressed / max(n_expressed_all, 1)
    gate_pass = (
        len(auto_filt) >= 5000
        and pca_linearly_separable
        and n_degs_fdr010 >= 50
        and l1000_lm_overlap >= 20
        and bool(query_sha)
    )
    report = {
        "n_raw_ensembl_genes": int(len(raw_clean)),
        "n_expressed_all_genes": n_expressed_all,
        "n_unmapped_expressed": n_unmapped_expressed,
        "unmapped_expressed_frac": round(unmapped_frac, 4),
        "sex_mt_expressed_removed": n_sex_mt_expressed,
        "n_expressed_autosomal_symbols": int(len(auto_filt)),
        "donor_sex_marker_audit_fpkm": sex_audit,
        "autosomal_pca_pc1_var_explained": round(var_exp_pc1, 4),
        "autosomal_pca_linearly_separable": pca_linearly_separable,
        "eb_limma_trend": eb_meta,
        "n_autosomal_degs_fdr010_lfc05": n_degs_fdr010,
        "n_up": n_up,
        "n_down": n_down,
        "l1000_lm_978_sig_overlap": l1000_lm_overlap,
        "l1000_bing_10174_sig_overlap": l1000_bing_overlap,
        "autosomal_clear_lysosomal_module": clear_stats,
        "autosomal_oxphos_mitocarta_module": oxphos_stats,
        "preregistered_cmap_queries_sha256": query_sha,
        "gate_0_5_verdict": "PASS" if gate_pass else "PIVOT_DECOUPLING",
    }
    (args.out_dir / "gate_0_5_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
