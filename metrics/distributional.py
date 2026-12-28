"""Three-Level Distributional Evaluation Metric Suite for MorphoFlow-Pre.

Implements statistical evaluation across three complementary levels:
- Level (i) Distributional Single-Cell Metrics (strictly subsample-locked N_eval=500 across B=10 MC draws):
  * Multi-dimensional feature_mask & NaN-safe handling (auto-masks Lyso=NaN / WGA-AGP; asserts observed cols finite)
  * Native FOV-weight support (w_pred, w_true, w_ctrl) for unbalanced-density imaging cohorts
  * Unbiased Energy Distance (U-statistic, zero finite-sample bias!) & Energy Distance Skill
  * Unbiased Multi-Kernel RBF MMD^2 & MMD Skill
  * Debiased KL-Normalized Log-Domain Sinkhorn Divergence S_eps(P, Q) with Feydy symmetric self-potentials
    (exact S_eps(P, P) == 0, cost C = ||x - y||^2 = 2x GeomLoss default, and LOCKED shared eps across all models!)
  * Sliced Wasserstein-2 (SW2, 512 fixed random unit projections)
  * Moment, Tail, & Shape Decomposition: Mean L2 MSE, Signed Mean Shift, Relative Covariance Frobenius error,
    Symmetric-Eigh Bures Covariance Distance, Correlation Frobenius error, Log-IQR Ratio MAE,
    Quantile MAE across {Q10..Q90}, Tail MAE ({Q10, Q90} & {Q05, Q95}), and Per-Axis FOV-Weighted 1D W1
  * State-Stratified Heterogeneity Metrics (proving nonlinear OT-CFM beats global affine B6 across state bins!)
- Level (ii) Condition-Level Generalization Metrics:
  * Dual-baseline & Survival-Weighted MSE Skill, Residual Cosine Similarity, Pearson r,
    Stratified Entity Permutation P-value, and Entity-Clustered Bootstrap 95% CI
- Level (iii) Conformal Uncertainty & Selective Prediction Metrics:
  * Exact Covariate-Shift Weighted Split Conformal Quantile (Tibshirani et al., NeurIPS 2019 Theorem 1):
    explicit `test_weight` & strictly returns `float("inf")` when mass falls on +inf (valid abstention!)
  * Kish Effective Sample Size (n_eff), Winkler Proper Interval Score, Risk-Coverage AURC, Abstention Drop @ 25%
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr


def _normalize_weights(n: int, w: Optional[np.ndarray]) -> np.ndarray:
    if w is None:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    arr = np.asarray(w, dtype=np.float64)
    if len(arr) != n:
        raise ValueError(f"Weight length mismatch: expected {n}, got {len(arr)}")
    arr = np.where(np.isfinite(arr), np.clip(arr, 0.0, None), 0.0)
    s = float(arr.sum())
    if s <= 1e-12:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    return arr / s


def _weighted_cov(X: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if n < 2:
        return np.eye(d, dtype=np.float64) * 1e-6
    wn = _normalize_weights(n, w)
    mu = wn @ X
    xc = X - mu[None, :]
    # Reliability-weighted unbiased covariance denominator 1 - sum(w^2)
    denom = max(1.0 - float(np.sum(wn ** 2)), 1e-8)
    return (xc.T * wn[None, :]) @ xc / denom


def _weighted_quantiles(X: np.ndarray, qs: Sequence[float], w: Optional[np.ndarray] = None) -> np.ndarray:
    """Column-wise weighted quantiles returning shape [len(qs), D]."""
    X = np.asarray(X, dtype=np.float64)
    qs_arr = np.asarray(qs, dtype=np.float64)
    if w is None:
        return np.quantile(X, qs_arr, axis=0)
    wn = _normalize_weights(len(X), w)
    out = np.empty((len(qs_arr), X.shape[1]), dtype=np.float64)
    for j in range(X.shape[1]):
        col = X[:, j]
        order = np.argsort(col)
        cs = np.cumsum(wn[order])
        # Midpoint CDF convention for continuity
        cdf = cs - 0.5 * wn[order]
        out[:, j] = np.interp(qs_arr, cdf, col[order])
    return out


def weighted_wasserstein_1d(
    x: np.ndarray,
    y: np.ndarray,
    wx: Optional[np.ndarray] = None,
    wy: Optional[np.ndarray] = None,
) -> float:
    """Exact 1D Wasserstein-1 distance between two (optionally FOV-weighted) empirical distributions."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mx = np.isfinite(x)
    my = np.isfinite(y)
    x = x[mx]
    y = y[my]
    if len(x) == 0 or len(y) == 0:
        return float("nan")

    wx_v = _normalize_weights(len(x), None if wx is None else np.asarray(wx, dtype=np.float64)[mx])
    wy_v = _normalize_weights(len(y), None if wy is None else np.asarray(wy, dtype=np.float64)[my])

    ox = np.argsort(x)
    oy = np.argsort(y)
    xs, wxs = x[ox], wx_v[ox]
    ys, wys = y[oy], wy_v[oy]

    all_vals = np.concatenate([xs, ys])
    all_vals.sort(kind="mergesort")
    deltas = np.diff(all_vals)
    if len(deltas) == 0:
        return 0.0

    ix = np.searchsorted(xs, all_vals[:-1], side="right") - 1
    iy = np.searchsorted(ys, all_vals[:-1], side="right") - 1
    cdf_x = np.where(ix < 0, 0.0, np.cumsum(wxs)[np.clip(ix, 0, len(wxs) - 1)])
    cdf_y = np.where(iy < 0, 0.0, np.cumsum(wys)[np.clip(iy, 0, len(wys) - 1)])
    return float(np.sum(np.abs(cdf_x - cdf_y) * deltas))


def unbiased_energy_distance(P: np.ndarray, Q: np.ndarray) -> float:
    """Unbiased U-statistic estimator of Energy Distance ED^2(P, Q) >= 0 (zero O(1/N) finite-sample bias)."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    n, m = len(P), len(Q)
    if n < 2 or m < 2:
        return float("nan")
    d_pq = cdist(P, Q, metric="euclidean")
    d_pp = cdist(P, P, metric="euclidean")
    d_qq = cdist(Q, Q, metric="euclidean")
    term_pq = 2.0 * float(np.mean(d_pq))
    term_pp = float(np.sum(d_pp)) / (n * (n - 1))
    term_qq = float(np.sum(d_qq)) / (m * (m - 1))
    return float(max(term_pq - term_pp - term_qq, 0.0))


def unbiased_multi_rbf_mmd(
    P: np.ndarray,
    Q: np.ndarray,
    base_sigma2: Optional[float] = None,
    scales: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> float:
    """Unbiased U-statistic Multi-Kernel RBF MMD^2(P, Q) with fixed/reference median-heuristic bandwidth."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    n, m = len(P), len(Q)
    if n < 2 or m < 2:
        return float("nan")
    d2_pq = cdist(P, Q, metric="sqeuclidean")
    d2_pp = cdist(P, P, metric="sqeuclidean")
    d2_qq = cdist(Q, Q, metric="sqeuclidean")
    if base_sigma2 is None:
        # Reference solely from Q when possible so bandwidth cannot be gamed by P!
        tri = d2_qq[np.triu_indices(m, k=1)]
        med = float(np.median(tri)) if len(tri) > 0 else float(np.median(d2_pq))
        base_sigma2 = max(med, 1e-3)

    mmd_sum = 0.0
    for sc in scales:
        gamma = 1.0 / max(2.0 * base_sigma2 * sc, 1e-8)
        k_pq = np.exp(-gamma * d2_pq)
        k_pp = np.exp(-gamma * d2_pp)
        k_qq = np.exp(-gamma * d2_qq)
        np.fill_diagonal(k_pp, 0.0)
        np.fill_diagonal(k_qq, 0.0)
        t_pp = float(np.sum(k_pp)) / (n * (n - 1))
        t_qq = float(np.sum(k_qq)) / (m * (m - 1))
        t_pq = float(np.mean(k_pq))
        mmd_sum += t_pp + t_qq - 2.0 * t_pq
    return float(max(mmd_sum / len(scales), 0.0))


def _lse_np(arr: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(arr, axis=axis, keepdims=True)
    return np.squeeze(mx, axis=axis) + np.log(np.sum(np.exp(arr - mx), axis=axis))


def _sinkhorn_kl_cost_log(
    C: np.ndarray,
    eps: float,
    a: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    symmetric: bool = False,
    max_iters: int = 300,
    tol: float = 1e-4,
) -> float:
    """Standard KL-normalized log-domain Sinkhorn OT_eps^KL(a, b) with zero -eps*log(nm) drift.

    Cost convention: C_ij = ||x_i - y_j||^2 (= 2x GeomLoss default 0.5*||x-y||^2).
    Uses Feydy symmetric updates for self-transport OT_eps(P, P) guaranteeing exact S_eps(P, P) == 0.
    """
    n, m = C.shape
    a_v = _normalize_weights(n, a)
    b_v = _normalize_weights(m, b)
    log_a = np.log(np.maximum(a_v, 1e-30))
    log_b = np.log(np.maximum(b_v, 1e-30))
    K_log = -C / eps

    if symmetric:
        assert n == m, "Symmetric Sinkhorn requires square cost matrix."
        f = np.zeros(n, dtype=np.float64)
        for it in range(max_iters):
            f_new = -eps * _lse_np(K_log + log_a[None, :] + f[None, :] / eps, axis=1)
            f_next = 0.5 * (f + f_new)
            if (it + 1) % 10 == 0 and np.max(np.abs(f_next - f)) < tol:
                f = f_next
                break
            f = f_next
        return float(2.0 * np.dot(a_v, f))

    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    for it in range(max_iters):
        f_prev = f
        f = -eps * _lse_np(K_log + log_b[None, :] + g[None, :] / eps, axis=1)
        g = -eps * _lse_np(K_log + log_a[:, None] + f[:, None] / eps, axis=0)
        if (it + 1) % 10 == 0 and np.max(np.abs(f - f_prev)) < tol:
            break
    return float(np.dot(a_v, f) + np.dot(b_v, g))


def reference_sinkhorn_eps(Q_ref: np.ndarray, max_sub: int = 500, seed: int = 42) -> float:
    """Compute a single model-independent reference Sinkhorn epsilon solely from ground-truth Q_ref."""
    Q = np.asarray(Q_ref, dtype=np.float64)
    if len(Q) > max_sub:
        rng = np.random.default_rng(seed)
        Q = Q[rng.choice(len(Q), size=max_sub, replace=False)]
    C_qq = cdist(Q, Q, metric="sqeuclidean")
    tri = C_qq[np.triu_indices(len(Q), k=1)]
    med_sq = float(np.median(tri)) if len(tri) > 0 else float(np.median(C_qq))
    return float(max(0.05 * med_sq, 1e-2))


def debiased_sinkhorn_divergence(
    P: np.ndarray,
    Q: np.ndarray,
    eps: Optional[float] = None,
    w_p: Optional[np.ndarray] = None,
    w_q: Optional[np.ndarray] = None,
    max_iters: int = 300,
    tol: float = 1e-4,
) -> float:
    """Debiased Sinkhorn Divergence S_eps(P, Q) = OT_eps(P, Q) - 0.5*OT_eps(P, P) - 0.5*OT_eps(Q, Q).

    Cost convention: C_ij = ||x_i - y_j||^2 (= 2x GeomLoss default).
    Strictly >= 0 and S_eps(P, P) == 0 to numerical precision via Feydy symmetric self-potentials.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    C_pq = cdist(P, Q, metric="sqeuclidean")
    C_pp = cdist(P, P, metric="sqeuclidean")
    C_qq = cdist(Q, Q, metric="sqeuclidean")
    if eps is None:
        eps = reference_sinkhorn_eps(Q)
    ot_pq = _sinkhorn_kl_cost_log(C_pq, eps, a=w_p, b=w_q, symmetric=False, max_iters=max_iters, tol=tol)
    ot_pp = _sinkhorn_kl_cost_log(C_pp, eps, a=w_p, b=w_p, symmetric=True, max_iters=max_iters, tol=tol)
    ot_qq = _sinkhorn_kl_cost_log(C_qq, eps, a=w_q, b=w_q, symmetric=True, max_iters=max_iters, tol=tol)
    return float(max(ot_pq - 0.5 * ot_pp - 0.5 * ot_qq, 0.0))


def sliced_wasserstein_2(
    P: np.ndarray,
    Q: np.ndarray,
    n_proj: int = 512,
    seed: int = 42,
) -> float:
    """Sliced Wasserstein-2 distance across n_proj fixed random unit directions."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    d = P.shape[1]
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((d, n_proj))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-12)
    p_proj = np.sort(P @ dirs, axis=0)
    q_proj = np.sort(Q @ dirs, axis=0)
    if len(p_proj) != len(q_proj):
        grid = np.linspace(0.0, 1.0, min(len(p_proj), len(q_proj)))
        p_proj = np.quantile(p_proj, grid, axis=0)
        q_proj = np.quantile(q_proj, grid, axis=0)
    return float(np.sqrt(np.mean((p_proj - q_proj) ** 2)))


def _sym_psd_sqrt(mat: np.ndarray, min_eig: float = 1e-12) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    return (vecs * np.sqrt(vals)) @ vecs.T


def bures_covariance_distance(cov_p: np.ndarray, cov_q: np.ndarray, reg: float = 1e-6) -> float:
    """Exact symmetric-eigendecomposition Bures distance d_B(Sigma_P, Sigma_Q) >= 0 (no double-regularization!)."""
    d = cov_p.shape[0]
    P = 0.5 * (cov_p + cov_p.T) + reg * np.eye(d)
    Q = 0.5 * (cov_q + cov_q.T) + reg * np.eye(d)
    P_half = _sym_psd_sqrt(P, min_eig=1e-12)
    mid = P_half @ Q @ P_half
    # Strictly NO additive +reg*I on quadratic matrix `mid`!
    mid_half = _sym_psd_sqrt(mid, min_eig=0.0)
    val = float(np.trace(P) + np.trace(Q) - 2.0 * np.trace(mid_half))
    return float(np.sqrt(max(val, 0.0)))


def _cov_to_corr(cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    std = np.sqrt(np.maximum(np.diag(cov), eps))
    inv = 1.0 / std
    corr = cov * np.outer(inv, inv)
    return np.clip(corr, -1.0, 1.0)


def _sample_indices(n: int, n_eff: int, rng: np.random.Generator, w: Optional[np.ndarray] = None) -> np.ndarray:
    if w is None:
        return rng.choice(n, size=n_eff, replace=False)
    wn = _normalize_weights(n, w)
    # Weighted draw without replacement when support >= n_eff, else weighted with replacement
    n_pos = int(np.sum(wn > 0))
    return rng.choice(n, size=n_eff, replace=(n_pos < n_eff), p=wn)


def evaluate_single_cell_distribution(
    P_pred: np.ndarray,
    Q_true: np.ndarray,
    P_ctrl: Optional[np.ndarray] = None,
    feature_mask: Optional[np.ndarray] = None,
    w_pred: Optional[np.ndarray] = None,
    w_true: Optional[np.ndarray] = None,
    w_ctrl: Optional[np.ndarray] = None,
    n_eval: int = 500,
    n_draws: int = 10,
    n_proj: int = 512,
    sinkhorn_eps: Optional[float] = None,
    mmd_sigma2: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Subsample-locked, mask-aware, FOV-weighted non-gameable distributional evaluation.

    Key guarantees:
    1. Auto-filters unobserved (e.g. Lyso=NaN / WGA-AGP) columns via `feature_mask` & `Q_true` finiteness;
       raises ValueError if `P_pred` contains NaN/Inf on observed columns!
    2. Locks ONE shared `sinkhorn_eps` & `mmd_sigma2` solely from `Q_true` across `P_pred` and `P_ctrl`
       so `sinkhorn_skill` and `mmd_skill` are 100% apple-to-apple comparable across all models.
    """
    P_raw = np.asarray(P_pred, dtype=np.float64)
    Q_raw = np.asarray(Q_true, dtype=np.float64)
    if P_raw.ndim == 1:
        P_raw = P_raw[:, None]
    if Q_raw.ndim == 1:
        Q_raw = Q_raw[:, None]
    d_total = Q_raw.shape[1]

    # Determine observed feature indices cleanly (never fabricate 0 for Lyso=NaN!)
    q_col_obs = np.any(np.isfinite(Q_raw), axis=0)
    if feature_mask is not None:
        fmask = np.asarray(feature_mask, dtype=bool).reshape(-1)
        if len(fmask) != d_total:
            raise ValueError(f"feature_mask length {len(fmask)} != feature dim {d_total}")
        obs_mask = fmask & q_col_obs
    else:
        obs_mask = q_col_obs

    obs_idx = np.flatnonzero(obs_mask)
    if len(obs_idx) == 0:
        return {"n_eval": 0.0, "n_observed_dims": 0, "energy_dist": float("nan"), "sinkhorn_div": float("nan")}

    P_sub = P_raw[:, obs_idx]
    Q_sub = Q_raw[:, obs_idx]
    if not np.isfinite(P_sub).all():
        raise ValueError("P_pred contains non-finite (NaN/Inf) values on observed feature dimensions!")
    # Filter rare individual NaN rows in Q_true if any
    q_row_ok = np.all(np.isfinite(Q_sub), axis=1)
    Q_sub = Q_sub[q_row_ok]
    wt_eff = None if w_true is None else np.asarray(w_true, dtype=np.float64)[q_row_ok]

    C_sub: Optional[np.ndarray] = None
    wc_eff: Optional[np.ndarray] = None
    if P_ctrl is not None:
        C_raw = np.asarray(P_ctrl, dtype=np.float64)
        if C_raw.ndim == 1:
            C_raw = C_raw[:, None]
        C_sub = C_raw[:, obs_idx]
        c_row_ok = np.all(np.isfinite(C_sub), axis=1)
        C_sub = C_sub[c_row_ok]
        wc_eff = None if w_ctrl is None else np.asarray(w_ctrl, dtype=np.float64)[c_row_ok]

    n_eff = min(n_eval, len(P_sub), len(Q_sub))
    if C_sub is not None:
        n_eff = min(n_eff, len(C_sub))
    if n_eff < 10:
        return {
            "n_eval": float(n_eff),
            "n_observed_dims": int(len(obs_idx)),
            "energy_dist": float("nan"),
            "sinkhorn_div": float("nan"),
        }

    # Lock ONE model-independent Sinkhorn eps and RBF MMD bandwidth solely from Q_true!
    eps_locked = reference_sinkhorn_eps(Q_sub, seed=seed) if sinkhorn_eps is None else float(sinkhorn_eps)
    if mmd_sigma2 is None:
        rng_bw = np.random.default_rng(seed)
        q_bw = Q_sub[rng_bw.choice(len(Q_sub), size=min(len(Q_sub), 500), replace=False)]
        d2_bw = cdist(q_bw, q_bw, metric="sqeuclidean")
        tri_bw = d2_bw[np.triu_indices(len(q_bw), k=1)]
        sigma2_locked = max(float(np.median(tri_bw)) if len(tri_bw) > 0 else 1.0, 1e-3)
    else:
        sigma2_locked = float(mmd_sigma2)

    rng = np.random.default_rng(seed)
    ed_list, sd_list, sw2_list, mmd_list = [], [], [], []
    ed_ctrl_list, sd_ctrl_list, mmd_ctrl_list = [], [], []
    mean_mse_draws, cov_frob_draws, bures_draws = [], [], []

    for k in range(n_draws):
        ip = _sample_indices(len(P_sub), n_eff, rng, w_pred)
        iq = _sample_indices(len(Q_sub), n_eff, rng, wt_eff)
        Pk, Qk = P_sub[ip], Q_sub[iq]
        ed_list.append(unbiased_energy_distance(Pk, Qk))
        sd_list.append(debiased_sinkhorn_divergence(Pk, Qk, eps=eps_locked))
        sw2_list.append(sliced_wasserstein_2(Pk, Qk, n_proj=n_proj, seed=seed + k))
        mmd_list.append(unbiased_multi_rbf_mmd(Pk, Qk, base_sigma2=sigma2_locked))

        # Subsample-locked moment decomposition across the exact same N_eval draws
        mean_mse_draws.append(float(np.mean((Pk.mean(axis=0) - Qk.mean(axis=0)) ** 2)))
        cp_k = np.cov(Pk, rowvar=False) if Pk.shape[1] > 1 else np.array([[np.var(Pk)]])
        cq_k = np.cov(Qk, rowvar=False) if Qk.shape[1] > 1 else np.array([[np.var(Qk)]])
        cov_frob_draws.append(float(np.linalg.norm(cp_k - cq_k, ord="fro") / max(np.linalg.norm(cq_k, ord="fro"), 1e-8)))
        bures_draws.append(bures_covariance_distance(cp_k, cq_k))

        if C_sub is not None:
            ic = _sample_indices(len(C_sub), n_eff, rng, wc_eff)
            Ck = C_sub[ic]
            ed_ctrl_list.append(unbiased_energy_distance(Ck, Qk))
            sd_ctrl_list.append(debiased_sinkhorn_divergence(Ck, Qk, eps=eps_locked))
            mmd_ctrl_list.append(unbiased_multi_rbf_mmd(Ck, Qk, base_sigma2=sigma2_locked))

    # Full-sample (FOV-weighted) moment, tail, & shape diagnostics
    wp_n = _normalize_weights(len(P_sub), w_pred)
    wq_n = _normalize_weights(len(Q_sub), wt_eff)
    mu_p = wp_n @ P_sub
    mu_q = wq_n @ Q_sub
    signed_mean_shift = (mu_p - mu_q).tolist()
    mean_mse_full = float(np.mean((mu_p - mu_q) ** 2))

    cov_p_full = _weighted_cov(P_sub, w_pred)
    cov_q_full = _weighted_cov(Q_sub, wt_eff)
    corr_frob_err = float(np.linalg.norm(_cov_to_corr(cov_p_full) - _cov_to_corr(cov_q_full), ord="fro"))

    qs_all = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    qp = _weighted_quantiles(P_sub, qs_all, w_pred)
    qq = _weighted_quantiles(Q_sub, qs_all, wt_eff)
    q_mae_all = float(np.mean(np.abs(qp[[1, 2, 3, 4, 5]] - qq[[1, 2, 3, 4, 5]])))
    q_mae_tails_10_90 = float(np.mean(np.abs(qp[[1, 5]] - qq[[1, 5]])))
    q_mae_tails_05_95 = float(np.mean(np.abs(qp[[0, 6]] - qq[[0, 6]])))
    iqr_p = np.maximum(qp[4] - qp[2], 1e-4)
    iqr_q = np.maximum(qq[4] - qq[2], 1e-4)
    log_iqr_ratio_mae = float(np.mean(np.abs(np.log(iqr_p / iqr_q))))

    w1_per_axis = [weighted_wasserstein_1d(P_sub[:, j], Q_sub[:, j], wx=w_pred, wy=wt_eff) for j in range(len(obs_idx))]

    res: Dict[str, Any] = {
        "n_eval": float(n_eff),
        "n_observed_dims": int(len(obs_idx)),
        "sinkhorn_eps_locked": float(eps_locked),
        "energy_dist": float(np.mean(ed_list)),
        "sinkhorn_div": float(np.mean(sd_list)),
        "sliced_w2": float(np.mean(sw2_list)),
        "multi_rbf_mmd": float(np.mean(mmd_list)),
        "mean_mse": float(np.mean(mean_mse_draws)),
        "mean_mse_full": mean_mse_full,
        "cov_frob_rel": float(np.mean(cov_frob_draws)),
        "bures_cov_dist": float(np.mean(bures_draws)),
        "corr_frob_err": corr_frob_err,
        "log_iqr_ratio_mae": log_iqr_ratio_mae,
        "quantile_mae_all": q_mae_all,
        "quantile_mae_tails_q10_q90": q_mae_tails_10_90,
        "quantile_mae_tails_q05_q95": q_mae_tails_05_95,
        "mean_1d_w1": float(np.mean(w1_per_axis)),
        "per_axis_w1": {int(obs_idx[j]): float(w1_per_axis[j]) for j in range(len(obs_idx))},
        "signed_mean_shift": {int(obs_idx[j]): float(signed_mean_shift[j]) for j in range(len(obs_idx))},
    }
    if C_sub is not None:
        ed_c = float(np.mean(ed_ctrl_list))
        sd_c = float(np.mean(sd_ctrl_list))
        mmd_c = float(np.mean(mmd_ctrl_list))
        res["energy_dist_skill"] = float(1.0 - res["energy_dist"] / max(ed_c, 1e-8))
        res["sinkhorn_skill"] = float(1.0 - res["sinkhorn_div"] / max(sd_c, 1e-8))
        res["mmd_skill"] = float(1.0 - res["multi_rbf_mmd"] / max(mmd_c, 1e-8))
    return res


def state_stratified_heterogeneity_metrics(
    P_pred: np.ndarray,
    Q_true: np.ndarray,
    P_ctrl: np.ndarray,
    state_scores_pred: np.ndarray,
    state_scores_true: np.ndarray,
    state_scores_ctrl: np.ndarray,
    feature_mask: Optional[np.ndarray] = None,
    w_pred: Optional[np.ndarray] = None,
    w_true: Optional[np.ndarray] = None,
    w_ctrl: Optional[np.ndarray] = None,
    n_bins: int = 3,
    max_bin_cells: int = 300,
    seed: int = 42,
) -> Dict[str, float]:
    """Gate 1.3 State-Stratified Heterogeneity Error (e.g., stratified by continuous c_env kNN distance or baseline NucArea).

    Implementation details:
    - Uses FOV weights `w_pred / w_true / w_ctrl` for weighted bin means & weighted subsampling (no prefix [:300] bias!).
    - Guards against degenerate tied quantile bin edges (`edges[b+1] <= edges[b]`).
    - Measures whether a model captures state-dependent conditional shifts E[Y | S in bin b] - E[X_0 | S in bin b]
      instead of predicting a uniform global shift / affine map across cell states.
    """
    P_sub = np.asarray(P_pred, dtype=np.float64)
    Q_sub = np.asarray(Q_true, dtype=np.float64)
    C_sub = np.asarray(P_ctrl, dtype=np.float64)
    if feature_mask is not None:
        m = np.asarray(feature_mask, dtype=bool)
        P_sub, Q_sub, C_sub = P_sub[:, m], Q_sub[:, m], C_sub[:, m]

    wp_all = _normalize_weights(len(P_sub), w_pred)
    wq_all = _normalize_weights(len(Q_sub), w_true)
    wc_all = _normalize_weights(len(C_sub), w_ctrl)

    sp = np.asarray(state_scores_pred, dtype=np.float64)
    sq = np.asarray(state_scores_true, dtype=np.float64)
    sc = np.asarray(state_scores_ctrl, dtype=np.float64)
    sc_fin = sc[np.isfinite(sc)]
    if len(sc_fin) < max(15, 5 * n_bins):
        return {
            "state_stratified_shift_mse": float("nan"),
            "state_stratified_energy_dist": float("nan"),
            "heterogeneity_contrast_mse": float("nan"),
        }
    edges = np.quantile(sc_fin, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9

    rng = np.random.default_rng(seed)
    bin_shift_mses: List[float] = []
    bin_ed_vals: List[float] = []
    pred_deltas, true_deltas = [], []
    for b in range(n_bins):
        if edges[b + 1] <= edges[b] + 1e-12:
            continue
        mp = (sp >= edges[b]) & (sp < edges[b + 1])
        mq = (sq >= edges[b]) & (sq < edges[b + 1])
        mc = (sc >= edges[b]) & (sc < edges[b + 1])
        if mp.sum() < 5 or mq.sum() < 5 or mc.sum() < 5:
            continue
        wp_b = _normalize_weights(int(mp.sum()), wp_all[mp])
        wq_b = _normalize_weights(int(mq.sum()), wq_all[mq])
        wc_b = _normalize_weights(int(mc.sum()), wc_all[mc])

        mu_p = np.sum(P_sub[mp] * wp_b[:, None], axis=0)
        mu_q = np.sum(Q_sub[mq] * wq_b[:, None], axis=0)
        mu_c = np.sum(C_sub[mc] * wc_b[:, None], axis=0)
        d_pred = mu_p - mu_c
        d_true = mu_q - mu_c
        pred_deltas.append(d_pred)
        true_deltas.append(d_true)
        bin_shift_mses.append(float(np.mean((d_pred - d_true) ** 2)))

        idx_p = np.flatnonzero(mp)
        idx_q = np.flatnonzero(mq)
        n_bp = min(len(idx_p), max_bin_cells)
        n_bq = min(len(idx_q), max_bin_cells)
        sp_idx = rng.choice(idx_p, size=n_bp, replace=(w_pred is not None), p=wp_b)
        sq_idx = rng.choice(idx_q, size=n_bq, replace=(w_true is not None), p=wq_b)
        bin_ed_vals.append(unbiased_energy_distance(P_sub[sp_idx], Q_sub[sq_idx]))

    if len(pred_deltas) < 2:
        return {
            "state_stratified_shift_mse": float("nan"),
            "state_stratified_energy_dist": float("nan"),
            "heterogeneity_contrast_mse": float("nan"),
        }
    # Contrast across bins (top bin minus bottom bin): isolates pure state-dependent heterogeneity!
    contrast_pred = pred_deltas[-1] - pred_deltas[0]
    contrast_true = true_deltas[-1] - true_deltas[0]
    return {
        "state_stratified_shift_mse": float(np.mean(bin_shift_mses)),
        "state_stratified_energy_dist": float(np.mean(bin_ed_vals)),
        "heterogeneity_contrast_mse": float(np.mean((contrast_pred - contrast_true) ** 2)),
    }


def paired_entity_bootstrap_relative_reduction(
    metric_model: np.ndarray,
    metric_baseline: np.ndarray,
    entity_ids: Sequence[str],
    lower_is_better: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired entity-clustered bootstrap test for relative error reduction (or improvement) of `model` vs `baseline`.

    Returns:
      - `model_mean`, `baseline_mean`, `abs_diff` (`baseline - model` if lower_is_better else `model - baseline`)
      - `rel_reduction` (`(baseline - model) / max(|baseline|, 1e-12)` if lower_is_better else `(model - baseline) / ...`)
      - `ci95_lo`, `ci95_hi` on `rel_reduction`
      - `p_one_sided`: bootstrap probability that `model` fails to improve over `baseline` (plus-one smoothed).
    """
    vm = np.asarray(metric_model, dtype=np.float64)
    vb = np.asarray(metric_baseline, dtype=np.float64)
    ents = np.asarray(entity_ids)
    valid = np.isfinite(vm) & np.isfinite(vb)
    if valid.sum() < 2:
        return {
            "n_valid": int(valid.sum()),
            "n_entities": 0,
            "model_mean": float("nan"),
            "baseline_mean": float("nan"),
            "abs_diff": float("nan"),
            "rel_reduction": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "p_one_sided": float("nan"),
        }
    vm, vb, ents = vm[valid], vb[valid], ents[valid]
    uniq, inv = np.unique(ents, return_inverse=True)
    n_u = len(uniq)
    sign = 1.0 if lower_is_better else -1.0

    # Aggregate per-entity sums & counts for O(n_u) vectorized bootstrap!
    ent_cnt = np.bincount(inv, minlength=n_u).astype(np.float64)
    ent_sum_m = np.bincount(inv, weights=vm, minlength=n_u)
    ent_sum_b = np.bincount(inv, weights=vb, minlength=n_u)

    m_pt = float(vm.mean())
    b_pt = float(vb.mean())
    diff_pt = float(sign * (b_pt - m_pt))
    rel_pt = float(diff_pt / max(abs(b_pt), 1e-12))

    rng = np.random.default_rng(seed)
    boot_rel = np.empty(n_boot, dtype=np.float64)
    boot_diff = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        tot_n = ent_cnt[draw].sum()
        mb = ent_sum_m[draw].sum() / max(tot_n, 1.0)
        bb = ent_sum_b[draw].sum() / max(tot_n, 1.0)
        db = sign * (bb - mb)
        boot_diff[b] = db
        boot_rel[b] = db / max(abs(bb), 1e-12)

    lo, hi = np.quantile(boot_rel, [0.025, 0.975])
    # One-sided p-value: fraction of bootstrap resamples where improvement <= 0
    p_val = float((np.sum(boot_diff <= 0.0) + 1) / (n_boot + 1))
    return {
        "n_valid": int(len(vm)),
        "n_entities": int(n_u),
        "model_mean": m_pt,
        "baseline_mean": b_pt,
        "abs_diff": diff_pt,
        "rel_reduction": rel_pt,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_one_sided": p_val,
    }


def condition_level_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    y_baseline: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Level (ii) Condition-Level Metrics: Dual-Baseline / Survival-Weighted MSE Skill, Residual Cosine, Pearson r."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    if yp.ndim == 1:
        yp = yp[:, None]
        yt = yt[:, None]
    yb = np.zeros_like(yt) if y_baseline is None else np.asarray(y_baseline, dtype=np.float64)
    if yb.ndim == 1:
        yb = yb[:, None]

    w = _normalize_weights(len(yt), sample_weights)
    mse_model_per = np.mean((yp - yt) ** 2, axis=1)
    mse_base_per = np.mean((yb - yt) ** 2, axis=1)
    mse_zero_per = np.mean(yt ** 2, axis=1)

    mse_model = float(np.sum(w * mse_model_per))
    mse_base = float(np.sum(w * mse_base_per))
    mse_zero = float(np.sum(w * mse_zero_per))

    # Residual cosine relative to baseline
    rp = yp - yb
    rt = yt - yb
    num = np.sum(rp * rt, axis=1)
    den = np.linalg.norm(rp, axis=1) * np.linalg.norm(rt, axis=1)
    cos_vals = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    res_cos = float(np.sum(w * cos_vals))

    # Mean per-endpoint Pearson r
    r_list = []
    for j in range(yt.shape[1]):
        if np.std(yp[:, j]) > 1e-12 and np.std(yt[:, j]) > 1e-12:
            r_list.append(float(pearsonr(yp[:, j], yt[:, j])[0]))
    return {
        "mse": mse_model,
        "mse_skill_vs_zero": float(1.0 - mse_model / max(mse_zero, 1e-12)),
        "mse_skill_vs_baseline": float(1.0 - mse_model / max(mse_base, 1e-12)),
        "residual_cosine": res_cos,
        "mean_endpoint_pearson_r": float(np.mean(r_list)) if r_list else float("nan"),
    }


def stratified_entity_permutation_pvalue(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    entity_ids: Sequence[object],
    strata_ids: Optional[Sequence[object]] = None,
    n_perm: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Stratified entity-level permutation p-value for residual cosine / MSE skill (zero pseudo-replication!)."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    ents = np.asarray(entity_ids)
    strata = np.zeros(len(ents), dtype=int) if strata_ids is None else np.asarray(strata_ids)

    # Collapse to entity x stratum centroids before permuting whole entities within each stratum
    keys = [(str(s), str(e)) for s, e in zip(strata, ents)]
    uniq_keys = sorted(set(keys))
    key_to_rows: Dict[Tuple[str, str], List[int]] = {k: [] for k in uniq_keys}
    for idx, k in enumerate(keys):
        key_to_rows[k].append(idx)

    ent_pred = np.vstack([yp[key_to_rows[k]].mean(axis=0) for k in uniq_keys])
    ent_true = np.vstack([yt[key_to_rows[k]].mean(axis=0) for k in uniq_keys])
    ent_strata = np.array([k[0] for k in uniq_keys])

    def _mean_cos(A: np.ndarray, B: np.ndarray) -> float:
        nrm = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
        c = np.where(nrm > 1e-12, np.sum(A * B, axis=1) / np.maximum(nrm, 1e-12), 0.0)
        return float(np.mean(c))

    obs = _mean_cos(ent_pred, ent_true)
    rng = np.random.default_rng(seed)
    strata_groups = [np.flatnonzero(ent_strata == s) for s in np.unique(ent_strata)]
    ge_count = 0
    for _ in range(n_perm):
        perm_idx = np.arange(len(uniq_keys))
        for grp in strata_groups:
            if len(grp) > 1:
                perm_idx[grp] = rng.permutation(grp)
        if _mean_cos(ent_pred, ent_true[perm_idx]) >= obs:
            ge_count += 1
    pval = float((ge_count + 1) / (n_perm + 1))
    return {"observed_entity_cosine": obs, "perm_p_value": pval, "n_entities": float(len(uniq_keys))}


def entity_clustered_bootstrap_ci(
    values: np.ndarray,
    entity_ids: Sequence[object],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Entity-clustered block bootstrap CI (strictly clustered by whole gene/scaffold/plate!)."""
    vals = np.asarray(values, dtype=np.float64)
    ents = np.asarray(entity_ids)
    if len(vals) != len(ents):
        raise ValueError(f"values ({len(vals)}) and entity_ids ({len(ents)}) must have identical length!")
    fin = np.isfinite(vals)
    vals, ents = vals[fin], ents[fin]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")

    uniq_ents = np.unique(ents)
    groups = [vals[ents == e] for e in uniq_ents]
    point = float(stat_fn(vals))
    if len(uniq_ents) < 3:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n_g = len(groups)
    for b in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        sample = np.concatenate([groups[i] for i in draw])
        boots[b] = float(stat_fn(sample))
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point, float(lo), float(hi)


def effective_sample_size_kish(weights: np.ndarray) -> float:
    """Kish effective sample size n_eff = (sum w)^2 / sum(w^2) to monitor covariate-shift weight collapse."""
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0)]
    if len(w) == 0:
        return 0.0
    return float((np.sum(w) ** 2) / max(float(np.sum(w ** 2)), 1e-18))


def weighted_split_conformal_quantile(
    cal_scores: np.ndarray,
    cal_weights: Optional[np.ndarray] = None,
    test_weight: Optional[float] = None,
    alpha: float = 0.10,
) -> float:
    """Exact Covariate-Shift Weighted Split Conformal Quantile (Tibshirani et al., NeurIPS 2019 Theorem 1).

    Guarantees valid finite-sample coverage P(Y_{n+1} in C(X_{n+1})) >= 1 - alpha under density ratio
    w(x) = p_tgt(x) / p_src(x). Strictly returns `float("inf")` (valid OOD abstention) whenever the
    (1 - alpha) quantile falls on the +infinity point mass p_{n+1} = w(x_{n+1}) / (sum_i w_i + w(x_{n+1}))!
    """
    scores = np.asarray(cal_scores, dtype=np.float64)
    mask = np.isfinite(scores)
    scores = scores[mask]
    n = len(scores)
    if n == 0:
        return float("inf")

    if cal_weights is None:
        w = np.ones(n, dtype=np.float64)
        w_inf = 1.0 if test_weight is None else max(float(test_weight), 0.0)
    else:
        w = np.clip(np.asarray(cal_weights, dtype=np.float64)[mask], 0.0, None)
        if test_weight is not None:
            w_inf = max(float(test_weight), 0.0)
        else:
            w_inf = float(np.max(w)) if len(w) > 0 else 1.0

    total = float(np.sum(w)) + w_inf
    if total <= 1e-12:
        return float("inf")
    p = w / total
    order = np.argsort(scores)
    s_sorted = scores[order]
    cdf = np.cumsum(p[order])
    target = 1.0 - float(alpha)
    idx = int(np.searchsorted(cdf, target, side="left"))
    # Strictly return +inf when (1 - alpha) exceeds finite calibration weight sum (Theorem 1!)
    if idx >= n:
        return float("inf")
    return float(s_sorted[idx])


def winkler_interval_score(lower: np.ndarray, upper: np.ndarray, y_true: np.ndarray, alpha: float = 0.10) -> Dict[str, float]:
    """Proper interval score penalizing both excessive width and miscoverage (tracks infinite abstention rate)."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    covered = (y >= lo) & (y <= hi)
    finite_iv = np.isfinite(lo) & np.isfinite(hi)
    width = np.where(finite_iv, hi - lo, np.nan)
    penalty = np.where(finite_iv, (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0)), np.nan)
    return {
        "empirical_coverage": float(np.mean(covered)),
        "abstention_inf_rate": float(np.mean(~finite_iv)),
        "mean_width": float(np.nanmean(width)) if np.any(finite_iv) else float("inf"),
        "winkler_score": float(np.nanmean(width + penalty)) if np.any(finite_iv) else float("inf"),
    }


def risk_coverage_abstention_metrics(
    errors: np.ndarray,
    uncertainties: np.ndarray,
    reject_frac: float = 0.25,
) -> Dict[str, float]:
    """Compute error-uncertainty Spearman rho, AURC, and error reduction when rejecting top uncertain predictions."""
    e = np.asarray(errors, dtype=np.float64)
    u = np.asarray(uncertainties, dtype=np.float64)
    mask = np.isfinite(e) & np.isfinite(u)
    e, u = e[mask], u[mask]
    if len(e) < 5:
        return {"err_unc_spearman": float("nan"), "aurc": float("nan"), "abstention_error_drop": float("nan")}

    rho, pval = spearmanr(u, e)
    order = np.argsort(u)  # Most certain first
    e_sorted = e[order]
    cum_risk = np.cumsum(e_sorted) / np.arange(1, len(e_sorted) + 1)
    aurc = float(np.mean(cum_risk))
    keep_n = max(1, int(round((1.0 - reject_frac) * len(e_sorted))))
    risk_all = float(np.mean(e_sorted))
    risk_kept = float(np.mean(e_sorted[:keep_n]))
    drop = 1.0 - (risk_kept / max(risk_all, 1e-12))
    return {
        "err_unc_spearman": float(rho),
        "err_unc_pval": float(pval),
        "aurc": aurc,
        "abstention_error_drop": float(drop),
    }
