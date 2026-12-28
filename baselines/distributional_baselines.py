"""Apple-to-Apple Distributional Baselines B0-B7.

All baselines operate on IDENTICAL zero-leakage splits, IDENTICAL modern perturbation embeddings Z_pert,
IDENTICAL single-cell control pools X_0, and IDENTICAL feature/channel observation masks (`obs_mask` / `mask_s`,
never leaking or crashing on `Lyso=NaN` or `WGA`-masked `AGP`!):
- B0: Zero-Shift control baseline (x' = x_0)
- B1: Cell-Line + Dose Polynomial Mean-Shift
- B2: Cytotoxicity / Cell-Count-Only Shift (mandatory anti-shortcut baseline!)
- B3: Standardized RidgeCV Mean-Shift on identical modern multimodal embeddings
- B4: Nonlinear Tree-Ensemble Mean-Shift (HistGradientBoostingRegressor)
- B5: Tuned MLP-ResNet Mean + Diagonal-Variance Shift (with obs_mask & Zero-Anchored Dose Gate)
- B6: Closed-Form Gaussian Bures-Wasserstein Affine OT (THE hardest distributional adversary!):
      Uses Ledoit-Wolf shrinkage covariance + sqrt(2)-weighted Frobenius-isometric log-Euclidean RidgeCV
      and exact Monge map WITHOUT double-regularization on `S0^{1/2} S1 S0^{1/2}` (exact A == I at zero shift!).
- B7: Residual Conditional Monge-Gap One-Step Neural OT pushforward T_theta(x_0, mask_s | z_pert, c_env, env_mask, u_s)
      trained via KL-normalized per-dim Debiased Sinkhorn + exact primal-cost Monge-Gap penalty!
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline, make_pipeline


class _SafeStandardScaler(BaseEstimator, TransformerMixin):
    """Numerical-explosion-proof StandardScaler: zeros near-constant columns (std < 1e-4) and clips to [-10, 10].

    Prevents float32 rounding jitter (`std ~ 1e-7` on constant `avail`/`pop_desc` dims) from blowing up
    RidgeCV / BuresOT test predictions by 1e7x!
    """

    def __init__(self, min_std: float = 1e-4, clip_val: float = 10.0) -> None:
        self.min_std = min_std
        self.clip_val = clip_val

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "_SafeStandardScaler":
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.mean_ = Xa.mean(axis=0)
        sd = Xa.std(axis=0)
        self.active_ = sd >= self.min_std
        self.scale_ = np.where(self.active_, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xa = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Z = (Xa - self.mean_[None, :]) / self.scale_[None, :]
        Z[:, ~self.active_] = 0.0
        return np.clip(Z, -self.clip_val, self.clip_val)


def _resolve_obs_idx(d_total: int, obs_mask: Optional[np.ndarray]) -> np.ndarray:
    if obs_mask is None:
        return np.arange(d_total, dtype=int)
    m = np.asarray(obs_mask, dtype=bool).reshape(-1)
    if len(m) != d_total:
        raise ValueError(f"obs_mask len {len(m)} != feature dim {d_total}")
    return np.flatnonzero(m)


def _shrunk_cov(X: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
    """Ledoit-Wolf shrinkage covariance estimator (rank-safe even when toxic well N_cells < d_x!)."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if d == 1:
        return np.array([[max(float(np.var(X)), min_eig)]], dtype=np.float64)
    if n < 4:
        return np.eye(d, dtype=np.float64) * min_eig
    try:
        cov = LedoitWolf(assume_centered=False).fit(X).covariance_
    except Exception:
        cov = np.cov(X, rowvar=False)
    sym = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    return (vecs * vals) @ vecs.T


def _psd_sqrt_and_inv_sqrt(cov: np.ndarray, add_reg: float = 0.0, min_eig: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric eigendecomposition for PSD matrix square root & inverse square root.

    IMPORTANT: Pass `add_reg=0.0` for quadratic inner matrices `S0^{1/2} S1 S0^{1/2}` so zero-shift maps
    yield exact identity `A == I` to machine precision!
    """
    d = cov.shape[0]
    sym = 0.5 * (cov + cov.T)
    if add_reg > 0.0:
        sym = sym + add_reg * np.eye(d)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, min_eig)
    s_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
    s_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return s_half, s_inv_half


class RidgeMeanShiftBaseline:
    """B1 / B2 / B3: Standardized multi-output RidgeCV producing rigid constant shift x' = x_0 + delta_hat."""

    def __init__(self, alphas: Optional[np.ndarray] = None) -> None:
        alpha_grid = np.logspace(-2, 5, 15) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.model: Pipeline = make_pipeline(_SafeStandardScaler(), RidgeCV(alphas=alpha_grid))
        self.obs_idx_: Optional[np.ndarray] = None
        self.d_total_: int = 0

    def fit(
        self,
        Z_train: np.ndarray,
        delta_mu_train: np.ndarray,
        obs_mask: Optional[np.ndarray] = None,
    ) -> "RidgeMeanShiftBaseline":
        self.d_total_ = delta_mu_train.shape[1]
        self.obs_idx_ = _resolve_obs_idx(self.d_total_, obs_mask)
        y_sub = np.asarray(delta_mu_train, dtype=np.float64)[:, self.obs_idx_]
        self.model.fit(np.asarray(Z_train, dtype=np.float64), y_sub)
        return self

    def predict_shift(self, Z: np.ndarray) -> np.ndarray:
        assert self.obs_idx_ is not None
        pred_sub = self.model.predict(np.asarray(Z, dtype=np.float64))
        out = np.full((len(Z), self.d_total_), np.nan, dtype=np.float32)
        out[:, self.obs_idx_] = pred_sub.astype(np.float32)
        return out

    def transport(self, X_ctrl: np.ndarray, z_cond: np.ndarray) -> np.ndarray:
        assert self.obs_idx_ is not None
        X0 = np.asarray(X_ctrl, dtype=np.float32)
        delta = self.predict_shift(np.asarray(z_cond).reshape(1, -1))[0]
        out = np.full_like(X0, np.nan, dtype=np.float32)
        out[:, self.obs_idx_] = X0[:, self.obs_idx_] + delta[None, self.obs_idx_]
        return out


class HistGBDTMeanShiftBaseline:
    """B4: Nonlinear Gradient-Boosted Tree Ensemble Mean-Shift Baseline on identical Z_pert."""

    def __init__(
        self,
        max_iter: int = 150,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        l2_regularization: float = 1.0,
        seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        base = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
            random_state=seed,
        )
        # NOTE: HistGradientBoostingRegressor already parallelizes internally via OpenMP.
        # Avoid loky process spawning (n_jobs=-1) after `import torch` to prevent
        # `libtorch_cpu.so: failed to map segment` BrokenProcessPool crashes on high-core hosts.
        self.model = MultiOutputRegressor(base, n_jobs=n_jobs)
        self.obs_idx_: Optional[np.ndarray] = None
        self.d_total_: int = 0

    def fit(
        self,
        Z_train: np.ndarray,
        delta_mu_train: np.ndarray,
        obs_mask: Optional[np.ndarray] = None,
    ) -> "HistGBDTMeanShiftBaseline":
        self.d_total_ = delta_mu_train.shape[1]
        self.obs_idx_ = _resolve_obs_idx(self.d_total_, obs_mask)
        y_sub = np.asarray(delta_mu_train, dtype=np.float64)[:, self.obs_idx_]
        self.model.fit(np.asarray(Z_train, dtype=np.float64), y_sub)
        return self

    def predict_shift(self, Z: np.ndarray) -> np.ndarray:
        assert self.obs_idx_ is not None
        pred_sub = self.model.predict(np.asarray(Z, dtype=np.float64))
        out = np.full((len(Z), self.d_total_), np.nan, dtype=np.float32)
        out[:, self.obs_idx_] = pred_sub.astype(np.float32)
        return out

    def transport(self, X_ctrl: np.ndarray, z_cond: np.ndarray) -> np.ndarray:
        assert self.obs_idx_ is not None
        X0 = np.asarray(X_ctrl, dtype=np.float32)
        delta = self.predict_shift(np.asarray(z_cond).reshape(1, -1))[0]
        out = np.full_like(X0, np.nan, dtype=np.float32)
        out[:, self.obs_idx_] = X0[:, self.obs_idx_] + delta[None, self.obs_idx_]
        return out


class GaussianBuresOTBaseline:
    """B6: Exact Closed-Form Gaussian Bures-Wasserstein Affine OT Baseline.

    Key implementation properties:
    - Ledoit-Wolf shrinkage covariance for small-N cytotoxic wells.
    - Frobenius-isometric sqrt(2) off-diagonal weighting on upper-triangle log-covariance vectors.
    - Standardized RidgeCV (`alphas=logspace(-2, 5, 15)`).
    - ZERO additive regularization on quadratic inner matrix `S0^{1/2} S1 S0^{1/2}`, guaranteeing exact `A == I`
      at zero shift even when eigenvalues of `cov0` are small (`0.05 * I`).
    - Full `obs_mask` support (never crashes on `Lyso=NaN` or `WGA`-masked `AGP`).
    """

    def __init__(
        self,
        alphas: Optional[np.ndarray] = None,
        cov_floor: float = 1e-4,
        use_ledoit_wolf: bool = True,
    ) -> None:
        alpha_grid = np.logspace(-2, 5, 15) if alphas is None else np.asarray(alphas, dtype=np.float64)
        self.mu_model: Pipeline = make_pipeline(_SafeStandardScaler(), RidgeCV(alphas=alpha_grid))
        self.cov_model: Pipeline = make_pipeline(_SafeStandardScaler(), RidgeCV(alphas=alpha_grid))
        self.cov_floor = cov_floor
        self.use_ledoit_wolf = use_ledoit_wolf
        self.d_total_: int = 0
        self.obs_idx_: Optional[np.ndarray] = None
        self.dim_: int = 0
        self.triu_idx_: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.offdiag_mask_: Optional[np.ndarray] = None

    def _logm_psd(self, cov: np.ndarray) -> np.ndarray:
        sym = 0.5 * (cov + cov.T)
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, self.cov_floor)
        return (vecs * np.log(vals)) @ vecs.T

    def _expm_sym(self, mat: np.ndarray) -> np.ndarray:
        sym = 0.5 * (mat + mat.T)
        vals, vecs = np.linalg.eigh(sym)
        vals = np.clip(vals, -8.0, 8.0)
        return (vecs * np.exp(vals)) @ vecs.T

    def _pack_sym(self, M: np.ndarray) -> np.ndarray:
        assert self.triu_idx_ is not None and self.offdiag_mask_ is not None
        vec = M[self.triu_idx_].copy()
        vec[self.offdiag_mask_] *= np.sqrt(2.0)
        return vec

    def _unpack_sym(self, vec: np.ndarray) -> np.ndarray:
        assert self.triu_idx_ is not None and self.offdiag_mask_ is not None
        v = vec.copy()
        v[self.offdiag_mask_] /= np.sqrt(2.0)
        M = np.zeros((self.dim_, self.dim_), dtype=np.float64)
        M[self.triu_idx_] = v
        M = M + M.T - np.diag(np.diag(M))
        return M

    def fit(
        self,
        Z_train: np.ndarray,
        mu0_train: np.ndarray,
        mu1_train: np.ndarray,
        cov0_train: np.ndarray,
        cov1_train: np.ndarray,
        obs_mask: Optional[np.ndarray] = None,
    ) -> "GaussianBuresOTBaseline":
        """Fit mean shift and Frobenius-isometric log-Euclidean covariance shift on observed dimensions."""
        self.d_total_ = mu0_train.shape[1]
        self.obs_idx_ = _resolve_obs_idx(self.d_total_, obs_mask)
        self.dim_ = len(self.obs_idx_)
        self.triu_idx_ = np.triu_indices(self.dim_)
        self.offdiag_mask_ = self.triu_idx_[0] != self.triu_idx_[1]

        Z = np.asarray(Z_train, dtype=np.float64)
        delta_mu = np.asarray(mu1_train, dtype=np.float64)[:, self.obs_idx_] - np.asarray(mu0_train, dtype=np.float64)[:, self.obs_idx_]
        self.mu_model.fit(Z, delta_mu)

        delta_log_cov = np.empty((len(Z), len(self.triu_idx_[0])), dtype=np.float64)
        ix = np.ix_(self.obs_idx_, self.obs_idx_)
        for i in range(len(Z)):
            c0 = cov0_train[i][ix]
            c1 = cov1_train[i][ix]
            dL = self._logm_psd(c1) - self._logm_psd(c0)
            delta_log_cov[i] = self._pack_sym(dL)
        self.cov_model.fit(Z, delta_log_cov)
        return self

    def apply_gaussian_monge_map(
        self,
        X0_sub: np.ndarray,
        delta_mu_sub: np.ndarray,
        dL_mat: np.ndarray,
    ) -> np.ndarray:
        """Apply exact Bures-Wasserstein Monge map for given (delta_mu, log-cov shift dL)."""
        mu0 = X0_sub.mean(axis=0)
        cov0 = _shrunk_cov(X0_sub, min_eig=self.cov_floor) if self.use_ledoit_wolf else (
            np.cov(X0_sub, rowvar=False) if self.dim_ > 1 else np.array([[max(float(np.var(X0_sub)), self.cov_floor)]])
        )
        # Ensure cov0 is cleanly PSD above cov_floor (matching _logm_psd!)
        sym0 = 0.5 * (cov0 + cov0.T)
        e0, v0 = np.linalg.eigh(sym0)
        e0 = np.maximum(e0, self.cov_floor)
        cov0_psd = (v0 * e0) @ v0.T

        cov1 = self._expm_sym(self._logm_psd(cov0_psd) + dL_mat)
        s0_half, s0_inv = _psd_sqrt_and_inv_sqrt(cov0_psd, add_reg=0.0, min_eig=self.cov_floor)
        inner = s0_half @ cov1 @ s0_half
        # CRITICAL: ZERO additive regularization on quadratic inner matrix!
        inner_half, _ = _psd_sqrt_and_inv_sqrt(inner, add_reg=0.0, min_eig=1e-12)
        A = s0_inv @ inner_half @ s0_inv
        mu1 = mu0 + delta_mu_sub
        return mu1[None, :] + (X0_sub - mu0[None, :]) @ A.T

    def transport(self, X_ctrl: np.ndarray, z_cond: np.ndarray) -> np.ndarray:
        assert self.obs_idx_ is not None
        X_raw = np.asarray(X_ctrl, dtype=np.float64)
        X0_sub = X_raw[:, self.obs_idx_]
        z2d = np.asarray(z_cond, dtype=np.float64).reshape(1, -1)
        delta_mu = self.mu_model.predict(z2d)[0]
        dL = self._unpack_sym(self.cov_model.predict(z2d)[0])
        X1_sub = self.apply_gaussian_monge_map(X0_sub, delta_mu, dL)
        out = np.full(X_raw.shape, np.nan, dtype=np.float32)
        out[:, self.obs_idx_] = X1_sub.astype(np.float32)
        return out


class MeanVarMLPResNet(nn.Module):
    """B5: Tuned MLP-ResNet predicting per-condition mean shift & diagonal log-scale modulation (mask-aware)."""

    def __init__(self, d_pert: int, d_x: int, hidden: int = 256, n_blocks: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_pert, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(n_blocks)
            ]
        )
        self.mu_head = nn.Linear(hidden, d_x)
        self.logscale_head = nn.Linear(hidden, d_x)
        nn.init.zeros_(self.logscale_head.weight)
        nn.init.zeros_(self.logscale_head.bias)

    def forward(
        self,
        z_pert: torch.Tensor,
        g_dose: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(z_pert)
        for blk in self.blocks:
            h = h + blk(h)
        delta_mu = self.mu_head(h)
        log_scale = torch.clamp(self.logscale_head(h), -2.0, 2.0)
        if g_dose is not None:
            delta_mu = delta_mu * g_dose
            log_scale = log_scale * g_dose
        return delta_mu, log_scale

    @torch.no_grad()
    def transport(
        self,
        x_ctrl: torch.Tensor,
        z_cond: torch.Tensor,
        mask_s: Optional[torch.Tensor] = None,
        g_dose: Optional[torch.Tensor] = None,
        fill_unobserved_nan: bool = False,
    ) -> torch.Tensor:
        delta_mu, log_scale = self.forward(z_cond.unsqueeze(0), g_dose=g_dose)
        if mask_s is None:
            m = torch.isfinite(x_ctrl).all(dim=0, keepdim=True)
        else:
            m = (mask_s > 0.5).view(1, -1)
        xc = torch.where(m, torch.nan_to_num(x_ctrl, nan=0.0), torch.zeros_like(x_ctrl))
        mu0 = xc.mean(dim=0, keepdim=True)
        pred = mu0 + delta_mu + (xc - mu0) * torch.exp(log_scale)
        if fill_unobserved_nan:
            return torch.where(m, pred, torch.full_like(pred, float("nan")))
        return torch.where(m, pred, torch.zeros_like(pred))


def mean_var_resnet_loss(
    pred_delta_mu: torch.Tensor,
    pred_log_scale: torch.Tensor,
    true_delta_mu: torch.Tensor,
    true_log_scale: torch.Tensor,
    mask_s: torch.Tensor,
    lambda_var: float = 0.5,
) -> torch.Tensor:
    """Masked Huber mean + diagonal log-std matching loss for B5 training."""
    m = (mask_s > 0.5) & torch.isfinite(true_delta_mu) & torch.isfinite(true_log_scale)
    t_mu = torch.where(m, torch.nan_to_num(true_delta_mu, nan=0.0), torch.zeros_like(true_delta_mu))
    t_ls = torch.where(m, torch.nan_to_num(true_log_scale, nan=0.0), torch.zeros_like(true_log_scale))
    denom = m.float().sum(dim=-1).clamp(min=1.0)
    l_mu = (F.huber_loss(pred_delta_mu, t_mu, reduction="none") * m.float()).sum(dim=-1) / denom
    l_ls = (F.huber_loss(pred_log_scale, t_ls, reduction="none") * m.float()).sum(dim=-1) / denom
    return (l_mu + lambda_var * l_ls).mean()


class ConditionalMongeGapOT(nn.Module):
    """B7: Fair Residual One-Step Conditional Neural OT Pushforward (mask-, env_mask-, context-, and dose-aware!)."""

    def __init__(
        self,
        d_x: int,
        d_pert: int,
        d_env: int = 10,
        d_u: int = 0,
        hidden: int = 384,
        n_blocks: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_x = d_x
        self.d_env = d_env
        self.d_u = d_u
        in_dim = 2 * d_x + d_pert + d_env + 1 + d_u
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(n_blocks)
            ]
        )
        self.out_proj = nn.Linear(hidden, d_x)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_0: torch.Tensor,
        z_pert: torch.Tensor,
        c_env: torch.Tensor,
        mask_s: Optional[torch.Tensor] = None,
        env_mask: Optional[torch.Tensor] = None,
        u_s: Optional[torch.Tensor] = None,
        g_dose: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = x_0.size(0)
        if mask_s is None:
            m = torch.ones_like(x_0)
        else:
            m = mask_s.float()
            if m.ndim == 1:
                m = m.unsqueeze(0).expand(B, -1)
        x_clean = torch.where((m > 0.5) & torch.isfinite(x_0), torch.nan_to_num(x_0, nan=0.0), torch.zeros_like(x_0))

        if env_mask is None:
            em = torch.ones((B, 1), device=x_0.device, dtype=x_0.dtype)
        else:
            em = env_mask.float().view(B, 1)
        c_clean = torch.where(
            (em > 0.5) & torch.isfinite(c_env),
            torch.nan_to_num(c_env, nan=0.0),
            torch.zeros_like(c_env),
        )

        parts = [x_clean, m, z_pert, c_clean, em]
        if self.d_u > 0:
            if u_s is None:
                parts.append(torch.zeros((B, self.d_u), device=x_0.device, dtype=x_0.dtype))
            else:
                parts.append(u_s)
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        delta = self.out_proj(h)
        if g_dose is not None:
            delta = delta * g_dose
        return (x_clean + delta) * m


def _torch_sinkhorn_kl_cost_and_primal(
    x: torch.Tensor,
    y: torch.Tensor,
    mask_s: Optional[torch.Tensor] = None,
    eps: Optional[float] = None,
    symmetric: bool = False,
    n_iters: int = 40,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Differentiable KL-normalized per-dimension Sinkhorn OT_eps^KL & primal cost <C, pi_eps> in FP32.

    Fixes B3/B7:
    - Normalizes squared Euclidean cost by observed dim `d_obs` so 128D never underflows.
    - Includes `log_a`/`log_b` inside LSE (zero `-2*eps*log(B)` bias!).
    - Feydy symmetric update for self-terms guaranteeing `S_eps(P, P) == 0`.
    """
    xf = x.float()
    yf = y.float()
    if mask_s is not None:
        m = (mask_s > 0.5).float()
        if m.ndim == 2:
            m = m[0]
        d_obs = m.sum().clamp(min=1.0)
        xf = torch.where(m.unsqueeze(0) > 0.5, torch.nan_to_num(xf, nan=0.0), torch.zeros_like(xf))
        yf = torch.where(m.unsqueeze(0) > 0.5, torch.nan_to_num(yf, nan=0.0), torch.zeros_like(yf))
    else:
        d_obs = torch.tensor(float(xf.size(-1)), device=xf.device, dtype=torch.float32)

    C = torch.cdist(xf, yf, p=2.0).pow(2) / d_obs
    n, m_len = C.shape
    if eps is None:
        med_c = float(torch.median(C.detach()).item())
        eps_val = max(0.05 * med_c, 0.05)
    else:
        eps_val = float(eps)

    log_a = torch.full((n,), -float(np.log(n)), device=xf.device, dtype=torch.float32)
    log_b = torch.full((m_len,), -float(np.log(m_len)), device=xf.device, dtype=torch.float32)
    K_log = -C / eps_val

    if symmetric:
        f = torch.zeros(n, device=xf.device, dtype=torch.float32)
        for _ in range(n_iters):
            f_new = -eps_val * torch.logsumexp(K_log + log_a.unsqueeze(0) + f.unsqueeze(0) / eps_val, dim=1)
            f = 0.5 * (f + f_new)
        ot_kl = 2.0 * f.mean()
        log_pi = K_log + log_a.unsqueeze(1) + log_a.unsqueeze(0) + (f.unsqueeze(1) + f.unsqueeze(0)) / eps_val
        primal = (torch.exp(log_pi) * C).sum()
        return ot_kl, primal, eps_val

    f = torch.zeros(n, device=xf.device, dtype=torch.float32)
    g = torch.zeros(m_len, device=xf.device, dtype=torch.float32)
    for _ in range(n_iters):
        f = -eps_val * torch.logsumexp(K_log + log_b.unsqueeze(0) + g.unsqueeze(0) / eps_val, dim=1)
        g = -eps_val * torch.logsumexp(K_log + log_a.unsqueeze(1) + f.unsqueeze(1) / eps_val, dim=0)
    ot_kl = f.mean() + g.mean()
    log_pi = K_log + log_a.unsqueeze(1) + log_b.unsqueeze(0) + (f.unsqueeze(1) + g.unsqueeze(0)) / eps_val
    primal = (torch.exp(log_pi) * C).sum()
    return ot_kl, primal, eps_val


def monge_gap_loss(
    x_0: torch.Tensor,
    x_pred: torch.Tensor,
    x_1_true: torch.Tensor,
    mask_s: Optional[torch.Tensor] = None,
    eps: Optional[float] = None,
    lambda_monge: float = 0.1,
    n_iters: int = 40,
) -> torch.Tensor:
    """Debiased Sinkhorn fitting loss + exact Primal-Cost Monge-Gap regularizer (Uscidda & Cuturi, ICML 2023).

    Guarantees `monge_gap_loss(x0, x0, x0) == 0` identically across all batch sizes and dimensions (incl. 128D!).
    """
    if mask_s is not None:
        m = (mask_s > 0.5).float()
        if m.ndim == 2:
            m = m[0]
        d_obs = m.sum().clamp(min=1.0)
        x0_c = torch.where(m.unsqueeze(0) > 0.5, torch.nan_to_num(x_0.float(), nan=0.0), torch.zeros_like(x_0.float()))
        xp_c = torch.where(m.unsqueeze(0) > 0.5, torch.nan_to_num(x_pred.float(), nan=0.0), torch.zeros_like(x_pred.float()))
        x1_c = torch.where(m.unsqueeze(0) > 0.5, torch.nan_to_num(x_1_true.float(), nan=0.0), torch.zeros_like(x_1_true.float()))
    else:
        d_obs = torch.tensor(float(x_0.size(-1)), device=x_0.device, dtype=torch.float32)
        x0_c, xp_c, x1_c = x_0.float(), x_pred.float(), x_1_true.float()

    # Lock ONE eps solely from true distribution x_1_true so gradient cannot game eps
    if eps is None:
        C_ref = torch.cdist(x1_c.detach(), x1_c.detach(), p=2.0).pow(2) / d_obs
        eps_val = max(0.05 * float(torch.median(C_ref).item()), 0.05)
    else:
        eps_val = float(eps)

    ot_pq, _, _ = _torch_sinkhorn_kl_cost_and_primal(xp_c, x1_c, eps=eps_val, symmetric=False, n_iters=n_iters)
    ot_pp, _, _ = _torch_sinkhorn_kl_cost_and_primal(xp_c, xp_c, eps=eps_val, symmetric=True, n_iters=n_iters)
    ot_qq, _, _ = _torch_sinkhorn_kl_cost_and_primal(x1_c, x1_c, eps=eps_val, symmetric=True, n_iters=n_iters)
    s_fit = ot_pq - 0.5 * ot_pp - 0.5 * ot_qq

    # Exact Monge Gap using primal OT transport cost <C, pi_eps(x0, x_pred)>: zero when x_pred == x0!
    disp = (xp_c - x0_c).pow(2).sum(dim=-1).mean() / d_obs
    _, primal_0p, _ = _torch_sinkhorn_kl_cost_and_primal(x0_c, xp_c, eps=eps_val, symmetric=False, n_iters=n_iters)
    mgap = F.relu(disp - primal_0p)
    return torch.clamp(s_fit, min=0.0) + lambda_monge * mgap
