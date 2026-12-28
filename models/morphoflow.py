"""MorphoFlow-Pre: Cell-State-Conditioned Distributional Transport + Cross-Lineage Disentangled Virtual Cell.

Architecture Summary:
- Channel-Orthogonalized 128D Physical-Prefix Morphological Space:
  * dims 0..31  (nuc, 32D): 0..2=[NucArea, NucEcc, NucSol], 3..31=pure Nuclei/DNA ortho PCs
  * dims 32..63 (mito, 32D): 32..34=[PeriMito, Contrast, Entropy], 35..36=radial 1of4/2of4, 37..63=pure Mito ortho PCs
  * dims 64..127 (aux, 64D): 64..79=ER, 80..95=RNA, 96..111=AGP (WGA-maskable!), 112..119=CellsShape,
                             120..123=CellHealth, 124..127=reserved iPSC (`124=Lyso=NaN` in all non-Lyso cohorts)
- Module 3 (`DoseModeEncoder` + `CompartmentGatedRouter`):
  * Structurally enforces HARD L1000 AIR-GAP FIREWALL: `MorphoFlow-Pre` (`allow_rna_slot=False`) physically instantiates
    ONLY 3 active slots, locks `airgap_mode_id` in checkpoint `state_dict` (blocking Hybrid->Pre weight loading),
    and raises `ValueError` on any active Slot 4 input!
  * CRISPR/ORF `dose_uM=NaN`-safe; nanomolar-preserving zero-anchored compound/compartment Hill potency gates.
  * FP16/BF16- & all-zero-DMSO-gradient-safe masked softmax with learnable `slot_id_emb` & interpretable gate export.
- Module 2 (`SetContextCalibrator`):
  * Zero-shot FOV-weighted (`log w_i` attention bias) & padding-masked Set Transformer (ISAB+PMA) over
    4D raw geometry + 10D `c_env` (with `geom_env_mask` for Tier-2 cohorts) + `PopDesc` -> private `u_s` (128D).
  * Enforces `allow_baseline_rna=False` imaging-only firewall by default (blocks accidental GSE309480 RNA leakage!).
  * Strictly Symmetric Positive-Definite (SPD) metric adapter `A_s^cal(u_s) = diag(alpha_cal) + tau * U U^T`,
    with `fit_ood_manifold()` Ledoit-Wolf/Tikhonov precision fitting for Empirical-Bayes Mahalanobis OOD shrinkage.
- Module 1 (`MorphoFlow`):
  * 4-Token Compartment AdaLN-Zero DiT (`nuc, mito, aux, env`) with learnable compartment type embeddings,
    AdaLN-Zero `FinalAdaLNLayer` heads (exact initial identity flow `v_theta == 0`), column-wise `(env_mean, env_std)` +
    `null_env_token` for Tier-2 well-level batches, strict Proposition 1 subspace isolation (`v_shared * mask_s` before SPD adapter),
    optional Mean-Anchored Residual mode, and decoupled `predict_viability` (survival_ratio + 4D Cell-Health hazard) head!
  * Target-exact `N0 != N1` FOV-weighted Semi-Relaxed Unbalanced Sinkhorn OT coupling with continuous survival relaxation.
  * IEEE-754 `NaN`-safe `_safe_mask` everywhere (never `NaN * 0.0 == NaN`!).
  * End-to-end zero-shot inference API: `calibrate_patient_context`, `predict_counterfactual(fill_unobserved_nan=True)`, & `MorphoFlowEnsemble`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


COMPARTMENT_NAMES: Tuple[str, str, str] = ("nuc", "mito", "aux")
# Legacy dictionary keys preserved for backward compatibility with archived `tier2_benchmark_report.json`.
# Exact runtime slot-index-to-content mapping (see `phase2/tier2_data_and_priors.py`):
#   - Slot 0 ("chem_struct"):        Primary chemical structure (ChemBERTa + ECFP4 + RDKit) / gene ESM-2 sequence
#   - Slot 1 ("target_protein_seq"): Static pathway knowledge (STRING v12.0 physical PPI + GO TF-IDF + organelle flags)
#   - Slot 2 ("gene_prior_ppi_go"):  Quarantined DepMap 24Q4 Chronos dependency (1,173 non-benchmark lines)
#   - Slot 3 ("l1000_rna_24h"):      Air-gapped L1000 RNA = 0 (physically disabled in MorphoFlow-Pre)
SLOT_NAMES_ALL: Tuple[str, str, str, str] = ("chem_struct", "target_protein_seq", "gene_prior_ppi_go", "l1000_rna_24h")
CORE_4D_IPSC_INDICES: Tuple[int, ...] = (0, 1, 2, 32)
WGA_AGP_INDICES: Tuple[int, ...] = tuple(range(96, 112))
UNMODELED_LYSO_INDICES: Tuple[int, ...] = (124, 125, 126, 127)


def _safe_mask(
    x: torch.Tensor,
    mask: torch.Tensor,
    assert_observed_finite: bool = False,
) -> torch.Tensor:
    """IEEE-754 NaN-safe masking: strictly avoids `NaN * 0.0 == NaN` while preserving finite checks on observed dims."""
    m_bool = mask > 0.5
    if assert_observed_finite and (not torch.compiler.is_compiling()):
        if m_bool.any():
            obs_vals = x.masked_select(m_bool)
            if not torch.isfinite(obs_vals).all():
                raise ValueError("Non-finite (NaN/Inf) value encountered inside an OBSERVED (mask==1) feature channel!")
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.where(m_bool & torch.isfinite(x), x_clean, torch.zeros_like(x))


class SinusoidalEmbedding(nn.Module):
    """Wide-band sinusoidal positional encoding for ODE time t in [0, 1] or log10 dose."""

    def __init__(self, dim: int = 64, min_freq: float = 1.0, max_freq: float = 100.0) -> None:
        super().__init__()
        self.dim = dim
        half = dim // 2
        freqs = torch.exp(torch.linspace(math.log(min_freq), math.log(max_freq), half, dtype=torch.float32))
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        ang = x.float() * self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class DoseModeEncoder(nn.Module):
    """Module 3 Slot 5: Continuous Fourier(log10 d) + 8 Hill basis functions + modality token.

    Key properties:
    - CRISPR/ORF (`mode_id != 0`) with `dose_uM = NaN` is 100% isolated and finite.
    - Nanomolar-preserving zero-anchor onset (`d0_anchor = 1e-3 uM`) so potent drugs (0.01-0.04 uM) are never crushed,
      combined with per-compartment (`nuc, mito, aux`) Hill potency gating so efficacy vs nuclear-swelling toxicity separate cleanly!
    """

    def __init__(self, d_out: int = 64, n_comp: int = 3) -> None:
        super().__init__()
        self.n_comp = n_comp
        # Wide frequency span for log10(dose) in [-4, 2]
        self.fourier = SinusoidalEmbedding(dim=32, min_freq=math.pi * 0.1, max_freq=math.pi * 4.0)
        hill_k = torch.logspace(-2.0, math.log10(50.0), 8)
        self.register_buffer("hill_k", hill_k)
        # 3 perturbation modes: 0=compound, 1=crispr_ko, 2=orf
        self.mode_emb = nn.Embedding(3, 16)
        self.proj = nn.Sequential(nn.Linear(32 + 8 + 16, d_out), nn.LayerNorm(d_out), nn.SiLU())
        # Per-compartment potency gate MLP (3 compartments + 1 global viability scalar)
        self.comp_gate_mlp = nn.Sequential(nn.Linear(d_out, 48), nn.SiLU(), nn.Linear(48, n_comp + 1))

    def forward(
        self,
        dose_uM: torch.Tensor,
        mode_id: torch.Tensor,
        is_targeting: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mode_dose_emb [B, 64], g_comp [B, 3], g_scalar [B, 1])."""
        mode_l = mode_id.long()
        is_cmpd_bool = mode_l == 0
        is_cmpd = is_cmpd_bool.float()

        dose_f = dose_uM.float()
        if (not torch.compiler.is_compiling()) and is_cmpd_bool.any():
            d_cmpd = dose_f[is_cmpd_bool]
            if not (torch.isfinite(d_cmpd).all() and (d_cmpd >= 0).all()):
                raise ValueError("Compound perturbations (mode_id==0) must have finite non-negative dose_uM!")

        # Strictly zero out dose features for CRISPR/ORF so dose_uM=NaN NEVER contaminates!
        d_safe = torch.where(is_cmpd_bool, torch.nan_to_num(dose_f, nan=0.0).clamp(min=0.0), torch.zeros_like(dose_f))
        log_d = torch.log10(d_safe + 1e-4)
        f_emb = self.fourier(log_d) * is_cmpd.unsqueeze(-1)
        hill = (d_safe.unsqueeze(-1) / (d_safe.unsqueeze(-1) + self.hill_k.unsqueeze(0))) * is_cmpd.unsqueeze(-1)
        m_emb = self.mode_emb(mode_l)
        out = self.proj(torch.cat([f_emb, hill, m_emb], dim=-1))

        # Smooth nanomolar-preserving zero-anchor: strictly 0.0 when d==0, >0.9999 at d >= 0.01 uM
        cmpd_onset = (-torch.expm1(-d_safe / 1e-3)) * (d_safe > 0).float()
        zero_anchor = is_targeting.float() * (is_cmpd * cmpd_onset + (1.0 - is_cmpd))
        raw_gates = torch.sigmoid(self.comp_gate_mlp(out))  # [B, 4]
        g_comp = zero_anchor.unsqueeze(-1) * raw_gates[:, : self.n_comp]
        g_scalar = zero_anchor.unsqueeze(-1) * raw_gates[:, self.n_comp : self.n_comp + 1]
        return out, g_comp, g_scalar


class CompartmentGatedRouter(nn.Module):
    """Module 3: Availability-masked Cross-Compartment Gated MoE + FiLM Router with Structural Air-Gap Firewall."""

    def __init__(
        self,
        d_slot: int = 256,
        d_mode: int = 64,
        d_cond: int = 128,
        n_comp: int = 3,
        tau: float = 1.0,
        allow_rna_slot: bool = False,
        use_flat_fusion: bool = False,
    ) -> None:
        super().__init__()
        self.n_total_slots = 4
        self.allow_rna_slot = bool(allow_rna_slot)
        # PHYSICAL ARCHITECTURAL ISOLATION: MorphoFlow-Pre instantiates ONLY 3 expert slots!
        self.n_active_slots = 4 if self.allow_rna_slot else 3
        self.n_comp = n_comp
        self.tau = tau
        self.use_flat_fusion = use_flat_fusion

        self.slot_id_emb = nn.Embedding(self.n_active_slots, 16)
        self.experts = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(d_slot, d_cond),
                            nn.GELU(),
                            nn.Dropout(0.1),
                            nn.Linear(d_cond, d_cond),
                        )
                        for _ in range(self.n_active_slots)
                    ]
                )
                for _ in range(n_comp)
            ]
        )
        self.routers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(2 * d_slot + d_mode + 16, 128), nn.SiLU(), nn.Linear(128, 1))
                for _ in range(n_comp)
            ]
        )
        self.film = nn.ModuleList([nn.Linear(d_mode, 2 * d_cond) for _ in range(n_comp)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_cond) for _ in range(n_comp)])

    def forward(
        self,
        slots: torch.Tensor,
        avail_mask: torch.Tensor,
        mode_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """slots: [B, 3 or 4, 256], avail_mask: [B, 3 or 4], mode_emb: [B, 64] -> (h_comp [B, 3, 128], gates [B, 3, 4])."""
        B = slots.size(0)
        if not self.allow_rna_slot:
            if avail_mask.size(1) >= 4 and (not torch.compiler.is_compiling()):
                if bool((avail_mask[:, 3].abs() > 0).any().item()):
                    raise ValueError(
                        "L1000 AIR-GAP VIOLATION: MorphoFlow-Pre (allow_rna_slot=False) received active Slot 4 (24h L1000 RNA)!"
                    )
                if slots.size(1) >= 4:
                    s4 = slots[:, 3]
                    s4_fin = torch.isfinite(s4)
                    if bool((s4_fin & (s4.abs() > 0)).any().item()):
                        raise ValueError(
                            "L1000 AIR-GAP VIOLATION: MorphoFlow-Pre received non-zero finite payload in Slot 4!"
                        )
            slots_act = slots[:, :3]
            mask_act = avail_mask[:, :3].float()
        else:
            slots_act = slots[:, :4]
            mask_act = avail_mask[:, :4].float()

        # IEEE-754 NaN-safe sanitization on masked slots (prevents 0 * NaN = NaN!)
        slots_clean = _safe_mask(slots_act, mask_act.unsqueeze(-1), assert_observed_finite=True)

        has_any = mask_act.sum(dim=1, keepdim=True) > 0.5
        denom = mask_act.sum(dim=1, keepdim=True).clamp(min=1.0)
        m_bar = (slots_clean * mask_act.unsqueeze(-1)).sum(dim=1) / denom

        slot_ids = torch.arange(self.n_active_slots, device=slots.device)
        s_emb = self.slot_id_emb(slot_ids).unsqueeze(0).expand(B, -1, -1)  # [B, K, 16]

        # FP16/BF16-safe & zero-mask-gradient-safe mask for softmax
        safe_mask = torch.where(has_any, mask_act, torch.ones_like(mask_act))

        h_list, g_list = [], []
        for c in range(self.n_comp):
            z_ck = torch.stack([self.experts[c][k](slots_clean[:, k]) for k in range(self.n_active_slots)], dim=1)
            if self.use_flat_fusion:
                gates_act = (mask_act / denom) * has_any.float()
            else:
                r_in = torch.cat(
                    [
                        slots_clean,
                        m_bar.unsqueeze(1).expand_as(slots_clean),
                        mode_emb.unsqueeze(1).expand(-1, self.n_active_slots, -1),
                        s_emb,
                    ],
                    dim=-1,
                )
                # Compute masked softmax strictly in FP32 so BF16/FP16 never overflows!
                logits = self.routers[c](r_in).squeeze(-1).float() / self.tau
                logits = logits.masked_fill(safe_mask < 0.5, -1e4)
                gates_act = F.softmax(logits, dim=-1).to(dtype=slots_clean.dtype) * has_any.float()

            h_moe = (gates_act.unsqueeze(-1) * z_ck).sum(dim=1)
            gamma, beta = self.film[c](mode_emb).chunk(2, dim=-1)
            h_c = self.norms[c]((1.0 + gamma) * h_moe + beta)
            h_list.append(h_c)
            if self.n_active_slots < 4:
                pad_zero = torch.zeros((B, 1), device=slots.device, dtype=gates_act.dtype)
                g_list.append(torch.cat([gates_act, pad_zero], dim=-1))
            else:
                g_list.append(gates_act)

        return torch.stack(h_list, dim=1), torch.stack(g_list, dim=1)


def summarize_compartment_gates(gates: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Export interpretable compartment-by-slot mean weights & Shannon routing entropy for Gate 3.2 / Fig 4."""
    g = gates.detach().float().cpu().numpy()  # [B, 3, 4]
    out: Dict[str, Dict[str, float]] = {}
    for c_idx, cname in enumerate(COMPARTMENT_NAMES):
        gc = g[:, c_idx, :]
        mean_w = gc.mean(axis=0)
        ent = -np.sum(np.where(gc > 1e-8, gc * np.log(np.maximum(gc, 1e-8)), 0.0), axis=-1).mean()
        entry = {SLOT_NAMES_ALL[k]: float(mean_w[k]) for k in range(4)}
        entry["shannon_entropy"] = float(ent)
        out[cname] = entry
    return out


class SetContextCalibrator(nn.Module):
    """Module 2: Zero-shot FOV-weighted & padding-masked Set Transformer -> private u_s & SPD metric A_s^cal(u_s)."""

    def __init__(
        self,
        d_x: int = 128,
        d_raw_geom: int = 4,
        d_env: int = 10,
        d_pop: int = 32,
        d_rna: int = 64,
        d_u: int = 128,
        rank: int = 8,
        n_heads: int = 4,
        allow_baseline_rna: bool = False,
    ) -> None:
        super().__init__()
        self.d_x = d_x
        self.d_raw_geom = d_raw_geom
        self.d_env = d_env
        self.d_u = d_u
        self.rank = rank
        self.n_heads = n_heads
        self.allow_baseline_rna = bool(allow_baseline_rna)

        # +1 dim for explicit geom_env_mask bit so Tier-2 well-level contexts never mimic OOD 0.0 density!
        self.cell_enc = nn.Sequential(
            nn.Linear(2 * d_x + d_raw_geom + d_env + 1, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
        )
        self.inducing = nn.Parameter(torch.randn(1, 16, 128) * 0.02)
        self.seeds = nn.Parameter(torch.randn(1, 4, 128) * 0.02)
        self.attn1 = nn.MultiheadAttention(128, n_heads, batch_first=True)
        self.attn2 = nn.MultiheadAttention(128, n_heads, batch_first=True)
        self.pma = nn.MultiheadAttention(128, n_heads, batch_first=True)
        self.morph_proj = nn.Linear(4 * 128, 96)
        self.null_rna = nn.Parameter(torch.zeros(1, d_rna))
        self.fuse = nn.Sequential(
            nn.Linear(96 + d_pop + d_rna, 192),
            nn.SiLU(),
            nn.Linear(192, d_u),
            nn.LayerNorm(d_u),
        )
        # Strictly Symmetric Positive-Definite (SPD) response adapter A_s(u_s) = diag(alpha) + tau * U U^T
        # Initialized at exact Identity A_s = I (alpha=1, U=0)!
        self.alpha_head = nn.Linear(d_u, d_x)
        self.u_head = nn.Linear(d_u, d_x * rank)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.constant_(self.alpha_head.bias, 0.54132485)  # softplus^-1(1.0)
        nn.init.zeros_(self.u_head.weight)
        nn.init.zeros_(self.u_head.bias)

        # Training-lineage context manifold stats for Empirical-Bayes Mahalanobis OOD shrinkage
        self.register_buffer("u_mean", torch.zeros(d_u))
        self.register_buffer("u_prec", torch.eye(d_u))
        self.register_buffer("r90", torch.tensor(12.0))
        self.register_buffer("sigma_r", torch.tensor(4.0))
        self.register_buffer("manifold_fitted", torch.tensor(0, dtype=torch.int64))

    def build_ctrl_tokens(
        self,
        x_ctrl: torch.Tensor,
        mask_s: torch.Tensor,
        raw_geom: Optional[torch.Tensor] = None,
        c_env: Optional[torch.Tensor] = None,
        geom_env_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Assemble NaN-safe control cell tokens [B, N_c, 2*d_x + d_raw_geom + d_env + 1]."""
        B, N_c, _ = x_ctrl.shape
        m = mask_s.float()
        if m.ndim == 1:
            m = m.view(1, 1, -1).expand(B, N_c, -1)
        elif m.ndim == 2:
            m = m.unsqueeze(1).expand(B, N_c, -1)
        x_clean = _safe_mask(x_ctrl, m, assert_observed_finite=True)

        if geom_env_mask is None:
            has_ge = (raw_geom is not None) and (c_env is not None)
            ge_m = torch.full((B, N_c, 1), 1.0 if has_ge else 0.0, device=x_ctrl.device, dtype=x_ctrl.dtype)
        else:
            ge_m = geom_env_mask.float().view(B, N_c, 1)

        rg = torch.zeros((B, N_c, self.d_raw_geom), device=x_ctrl.device, dtype=x_ctrl.dtype) if raw_geom is None else raw_geom
        ce = torch.zeros((B, N_c, self.d_env), device=x_ctrl.device, dtype=x_ctrl.dtype) if c_env is None else c_env
        rg_clean = _safe_mask(rg, ge_m.expand_as(rg))
        ce_clean = _safe_mask(ce, ge_m.expand_as(ce))
        return torch.cat([x_clean, m, rg_clean, ce_clean, ge_m], dim=-1)

    def _build_attn_bias(
        self,
        n_queries: int,
        n_keys: int,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
        cell_weights: Optional[torch.Tensor],
        cell_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Build additive [B*n_heads, n_queries, n_keys] attention bias combining log(FOV weight) + padding mask."""
        if cell_weights is None and cell_mask is None:
            return None
        bias = torch.zeros((B, n_keys), device=device, dtype=torch.float32)
        if cell_weights is not None:
            w = torch.nan_to_num(cell_weights.float(), nan=0.0).clamp(min=1e-8)
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
            bias = bias + torch.log(w.clamp(min=1e-8))
        if cell_mask is not None:
            valid = cell_mask.bool()
            # Guard empty row edge case
            any_valid = valid.any(dim=1, keepdim=True)
            safe_valid = torch.where(any_valid, valid, torch.ones_like(valid))
            bias = bias.masked_fill(~safe_valid, -1e4)
        bias = bias.unsqueeze(1).expand(B, n_queries, n_keys)
        bias = bias.repeat_interleave(self.n_heads, dim=0).to(dtype=dtype)
        return bias

    def encode_context(
        self,
        ctrl_tokens: torch.Tensor,
        pop_desc: torch.Tensor,
        base_rna: Optional[torch.Tensor] = None,
        cell_weights: Optional[torch.Tensor] = None,
        cell_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Permutation-invariant, FOV-weighted, padding-masked Set Transformer context encoder -> u_s [B, 128]."""
        if (base_rna is not None) and (not self.allow_baseline_rna):
            raise ValueError(
                "RNA AIR-GAP VIOLATION: SetContextCalibrator(allow_baseline_rna=False) received base_rna! "
                "Keep imaging-only zero-shot calibration strictly independent of patient RNA (GSE309480)!"
            )
        B, N_c, _ = ctrl_tokens.shape
        # Sanitize any residual NaN in padded rows
        tok_clean = torch.nan_to_num(ctrl_tokens, nan=0.0, posinf=0.0, neginf=0.0)
        h = self.cell_enc(tok_clean)

        ind = self.inducing.expand(B, -1, -1)
        bias1 = self._build_attn_bias(ind.size(1), N_c, B, h.device, h.dtype, cell_weights, cell_mask)
        h_ind, _ = self.attn1(ind, h, h, attn_mask=bias1, need_weights=False)
        h, _ = self.attn2(h, h_ind, h_ind, need_weights=False)

        seeds = self.seeds.expand(B, -1, -1)
        bias_pma = self._build_attn_bias(seeds.size(1), N_c, B, h.device, h.dtype, cell_weights, cell_mask)
        pooled, _ = self.pma(seeds, h, h, attn_mask=bias_pma, need_weights=False)

        u_morph = self.morph_proj(pooled.flatten(1))
        u_rna = self.null_rna.expand(B, -1) if base_rna is None else base_rna
        pop_clean = torch.nan_to_num(pop_desc, nan=0.0, posinf=0.0, neginf=0.0)
        return self.fuse(torch.cat([u_morph, pop_clean, u_rna], dim=-1))

    @torch.no_grad()
    def fit_ood_manifold(self, u_train: torch.Tensor, ridge: float = 0.1, q: float = 0.90) -> Dict[str, float]:
        """Fit Empirical-Bayes Mahalanobis OOD manifold strictly on training-fold cell-line contexts."""
        u = u_train.detach().float().cpu().numpy()
        mu = u.mean(axis=0)
        xc = u - mu[None, :]
        if len(u) >= 3:
            cov = (xc.T @ xc) / max(len(u) - 1, 1)
        else:
            cov = np.eye(self.d_u, dtype=np.float64)
        # Tikhonov / ridge shrinkage guards LayerNorm spherical nullspace!
        cov_reg = 0.5 * (cov + cov.T) + ridge * np.eye(self.d_u, dtype=np.float64)
        prec = np.linalg.inv(cov_reg)
        dists = np.sqrt(np.maximum(np.einsum("bi,ij,bj->b", xc, prec, xc), 1e-8))
        r90_val = float(np.quantile(dists, q))
        iqr_d = float(np.quantile(dists, 0.75) - np.quantile(dists, 0.25))
        sigma_val = max(iqr_d / 1.349, float(np.std(dists)), 1.0)

        self.u_mean.copy_(torch.as_tensor(mu, device=self.u_mean.device, dtype=self.u_mean.dtype))
        self.u_prec.copy_(torch.as_tensor(prec, device=self.u_prec.device, dtype=self.u_prec.dtype))
        self.r90.fill_(r90_val)
        self.sigma_r.fill_(sigma_val)
        self.manifold_fitted.fill_(1)
        return {"r90": r90_val, "sigma_r": sigma_val, "n_train_contexts": float(len(u))}

    def mahalanobis_trust_gate(self, u_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = (u_s - self.u_mean).float()
        d_m = torch.sqrt(torch.einsum("bi,ij,bj->b", diff, self.u_prec.float(), diff).clamp(min=1e-6))
        tau = torch.exp(-0.5 * (F.relu(d_m - self.r90.float()) / self.sigma_r.float().clamp(min=1e-3)) ** 2)
        return tau.to(dtype=u_s.dtype).unsqueeze(-1), d_m.to(dtype=u_s.dtype)

    def calibrate_velocity(
        self,
        v_shared_masked: torch.Tensor,
        u_s: torch.Tensor,
        r_priv: torch.Tensor,
        use_eb_shrink: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Apply strictly SPD metric adapter A_s^cal(u_s) = diag(alpha_cal) + tau * U U^T on masked v_shared."""
        alpha_raw = F.softplus(self.alpha_head(u_s))
        U = self.u_head(u_s).view(-1, self.d_x, self.rank)
        if use_eb_shrink:
            tau, d_m = self.mahalanobis_trust_gate(u_s)
        else:
            tau = torch.ones(u_s.size(0), 1, device=u_s.device, dtype=u_s.dtype)
            _, d_m = self.mahalanobis_trust_gate(u_s)
        alpha_cal = 1.0 + tau * (alpha_raw - 1.0)
        # Strictly symmetric positive semi-definite low-rank operator U U^T (guarantees SPD metric!)
        low_rank = torch.einsum("bir,bjr,bj->bi", U, U, v_shared_masked)
        v_cal = alpha_cal * v_shared_masked + tau * (low_rank + r_priv)
        return v_cal, {"alpha_cal": alpha_cal, "U": U, "tau": tau, "d_mahal": d_m}


class CompartmentDiTBlock(nn.Module):
    """Module 1 Building Block: 4-Token Compartment AdaLN-Zero DiT Block (nuc, mito, aux, env)."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, d_cond: int = 192) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, 512), nn.SiLU(), nn.Linear(512, d_model))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, tokens: torch.Tensor, tok_cond: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(tok_cond).chunk(6, dim=-1)
        h = self.norm1(tokens) * (1.0 + sc1) + s1
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        tokens = tokens + g1 * attn_out
        h2 = self.norm2(tokens) * (1.0 + sc2) + s2
        tokens = tokens + g2 * self.ffn(h2)
        return tokens


class FinalAdaLNLayer(nn.Module):
    """DiT Final AdaLN-Zero output head guaranteeing exact initial identity flow (v_theta == 0 at step 0!)."""

    def __init__(self, d_model: int, d_out: int, d_cond: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 2 * d_model))
        self.linear = nn.Linear(d_model, d_out)
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, tok: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.ada(cond).chunk(2, dim=-1)
        return self.linear(self.norm(tok) * (1.0 + scale) + shift)


@dataclass
class PatientContext:
    """Zero-shot calibrated cellular lineage context ready for Phase 4 full-library screening."""

    u_s: torch.Tensor
    d_mahal: torch.Tensor
    trust_tau: torch.Tensor
    pop_desc: torch.Tensor


@dataclass
class CounterfactualOutput:
    """Structured counterfactual perturbation prediction (explicitly preserving Lyso=NaN & viability guardrails)."""

    x_pred: torch.Tensor
    survival_ratio_pred: torch.Tensor
    cell_health_hazard: torch.Tensor
    compartment_gates: torch.Tensor
    d_mahal: torch.Tensor
    trust_tau: torch.Tensor
    ode_curvature: Optional[torch.Tensor]


class MorphoFlow(nn.Module):
    """End-to-End MorphoFlow Virtual Cell (Modules 1 + 2 + 3, ~4.1M params, Air-Gap & NaN-Safe)."""

    def __init__(
        self,
        d_nuc: int = 32,
        d_mito: int = 32,
        d_aux: int = 64,
        d_env: int = 10,
        d_slot: int = 256,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        allow_rna_slot: bool = False,
        allow_baseline_rna: bool = False,
        use_flat_fusion: bool = False,
        disable_calibrator: bool = False,
    ) -> None:
        super().__init__()
        self.d_nuc, self.d_mito, self.d_aux = d_nuc, d_mito, d_aux
        self.d_x = d_nuc + d_mito + d_aux
        self.d_env = d_env
        self.allow_rna_slot = bool(allow_rna_slot)
        self.model_variant = "MorphoFlow-Hybrid" if self.allow_rna_slot else "MorphoFlow-Pre"
        self.disable_calibrator = disable_calibrator

        # Immutable checkpoint firewall tag (prevents accidentally loading Hybrid weights into Pre!)
        self.register_buffer("airgap_mode_id", torch.tensor(1 if self.allow_rna_slot else 0, dtype=torch.int64))

        # Column-wise standardization stats for 10D pure-geometric c_env (replaces cross-unit LayerNorm!)
        self.register_buffer("env_mean", torch.zeros(d_env))
        self.register_buffer("env_std", torch.ones(d_env))
        self.null_env_token = nn.Parameter(torch.zeros(1, d_model))

        # Module 3: Dose/Mode + Cross-Compartment Gated MoE/FiLM Router
        self.dose_enc = DoseModeEncoder(d_out=64, n_comp=3)
        self.router = CompartmentGatedRouter(
            d_slot=d_slot,
            d_mode=64,
            d_cond=128,
            n_comp=3,
            allow_rna_slot=self.allow_rna_slot,
            use_flat_fusion=use_flat_fusion,
        )
        # Module 2: Zero-Shot FOV-Weighted SetContextCalibrator
        self.calibrator = SetContextCalibrator(
            d_x=self.d_x,
            d_raw_geom=4,
            d_env=d_env,
            allow_baseline_rna=allow_baseline_rna,
        )

        # Module 1: Compartment-Token AdaLN-Zero DiT Velocity Field
        # Wide-band time frequencies spanning 0.3..30 cycles over t in [0, 1]
        self.time_enc = SinusoidalEmbedding(dim=64, min_freq=2.0 * math.pi * 0.3, max_freq=2.0 * math.pi * 30.0)
        self.env_enc = nn.Sequential(nn.Linear(d_env, 32), nn.SiLU(), nn.Linear(32, 16))
        self.tok_nuc = nn.Linear(2 * d_nuc, d_model)
        self.tok_mito = nn.Linear(2 * d_mito, d_model)
        self.tok_aux = nn.Linear(2 * d_aux, d_model)
        self.tok_env = nn.Linear(16, d_model)
        self.comp_type_emb = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.env_cond_proj = nn.Linear(3 * 128, 128)

        d_tcond = 64 + 128
        self.blocks = nn.ModuleList([CompartmentDiTBlock(d_model=d_model, n_heads=n_heads, d_cond=d_tcond) for _ in range(n_layers)])
        self.head_nuc = FinalAdaLNLayer(d_model, d_nuc, d_tcond)
        self.head_mito = FinalAdaLNLayer(d_model, d_mito, d_tcond)
        self.head_aux = FinalAdaLNLayer(d_model, d_aux, d_tcond)

        # Private residual velocity head r_priv (sees x_m, mask_s, t_emb, env_emb, h_env, u_s; shrunk on far-OOD!)
        self.priv_head = nn.Sequential(
            nn.Linear(2 * self.d_x + 64 + 16 + 128 + 128, 192),
            nn.SiLU(),
            nn.Linear(192, self.d_x),
        )
        nn.init.zeros_(self.priv_head[-1].weight)
        nn.init.zeros_(self.priv_head[-1].bias)

        # Decoupled Condition-Level Viability & 4D Cell-Health Hazard Head (independent of mask_s for Phase 4 guardrails!)
        # Outputs: [0]=cytotoxicity hazard rate >= 0 -> survival_ratio = exp(-g_scalar * softplus(raw)),
        #          [1..4]=4D cell health hazards (viability_drop, apoptosis, G2M_arrest, DNA_damage)
        self.viability_head = nn.Sequential(
            nn.Linear(3 * 128 + 128, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )
        nn.init.zeros_(self.viability_head[-1].weight)
        nn.init.zeros_(self.viability_head[-1].bias)

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        prefix: str,
        local_metadata: Dict[str, object],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        key = prefix + "airgap_mode_id"
        if key in state_dict:
            loaded_mode = int(state_dict[key].item())
            expected_mode = int(self.airgap_mode_id.item())
            if loaded_mode != expected_mode:
                raise ValueError(
                    f"L1000 AIR-GAP CHECKPOINT VIOLATION: Refusing to load checkpoint airgap_mode_id={loaded_mode} "
                    f"into {self.model_variant} (expected {expected_mode})!"
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def fit_env_stats(self, c_env_train: torch.Tensor) -> None:
        """Fit per-column standardization stats for 10D c_env strictly on training-fold single cells."""
        ce = c_env_train.detach().float()
        fin = torch.isfinite(ce).all(dim=-1)
        ce = ce[fin]
        if len(ce) < 2:
            return
        self.env_mean.copy_(ce.mean(dim=0).to(device=self.env_mean.device, dtype=self.env_mean.dtype))
        self.env_std.copy_(ce.std(dim=0).clamp(min=1e-2).to(device=self.env_std.device, dtype=self.env_std.dtype))

    def encode_perturbation(
        self,
        slots: torch.Tensor,
        avail_mask: torch.Tensor,
        dose_uM: torch.Tensor,
        mode_id: torch.Tensor,
        is_targeting: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (h_comp [B, 3, 128], g_comp [B, 3], g_scalar [B, 1], gates [B, 3, 4])."""
        mode_emb, g_comp, g_scalar = self.dose_enc(dose_uM, mode_id, is_targeting)
        h_comp, gates = self.router(slots, avail_mask, mode_emb)
        return h_comp, g_comp, g_scalar, gates

    def predict_viability(
        self,
        h_comp: torch.Tensor,
        g_scalar: torch.Tensor,
        u_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict continuous survival_ratio in (0, 1] (exact 1.0 at dose=0!) & 4D cell_health_hazard."""
        raw = self.viability_head(torch.cat([h_comp.flatten(1), u_s], dim=-1))
        cytotox_rate = F.softplus(raw[:, :1] - 2.0)  # Near-zero default hazard at init -> survival ~ 1.0
        survival_ratio_pred = torch.exp(-g_scalar * cytotox_rate)
        cell_health_hazard = g_scalar * raw[:, 1:5]
        return survival_ratio_pred.squeeze(-1), cell_health_hazard

    def _expand_comp_gate(self, g_dose: torch.Tensor) -> torch.Tensor:
        """Accept either [B, 3] compartment gates or [B, 1] scalar gate -> [B, d_x]."""
        if g_dose.size(-1) == 1:
            return g_dose.expand(-1, self.d_x)
        if g_dose.size(-1) == 3:
            return torch.cat(
                [
                    g_dose[:, 0:1].expand(-1, self.d_nuc),
                    g_dose[:, 1:2].expand(-1, self.d_mito),
                    g_dose[:, 2:3].expand(-1, self.d_aux),
                ],
                dim=-1,
            )
        raise ValueError(f"Unsupported g_dose shape: {tuple(g_dose.shape)}")

    def velocity(
        self,
        x_t: torch.Tensor,
        mask_s: torch.Tensor,
        t: torch.Tensor,
        c_env: Optional[torch.Tensor],
        h_comp: torch.Tensor,
        g_dose: torch.Tensor,
        u_s: torch.Tensor,
        env_mask: Optional[torch.Tensor] = None,
        use_eb_shrink: Optional[bool] = None,
        force_pure_shared: bool = False,
        mean_anchor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Evaluate velocity field v_theta(x_t, mask_s, t | h_comp, c_env, env_mask, u_s)."""
        B = x_t.size(0)
        m = mask_s.float()
        if m.ndim == 1:
            m = m.unsqueeze(0).expand(B, -1)
        x_m = _safe_mask(x_t, m, assert_observed_finite=True)

        xn, xm, xa = torch.split(x_m, [self.d_nuc, self.d_mito, self.d_aux], dim=-1)
        mn, mm, ma = torch.split(m, [self.d_nuc, self.d_mito, self.d_aux], dim=-1)

        e_nuc = self.tok_nuc(torch.cat([xn, mn], dim=-1))
        e_mito = self.tok_mito(torch.cat([xm, mm], dim=-1))
        e_aux = self.tok_aux(torch.cat([xa, ma], dim=-1))

        # Tier-2 well-level safe microenvironment handling (null_env_token when env_mask == 0!)
        if c_env is None:
            em_bool = torch.zeros((B, 1), device=x_t.device, dtype=torch.bool)
            env_emb = torch.zeros((B, 16), device=x_t.device, dtype=x_t.dtype)
            e_env = self.null_env_token.expand(B, -1)
        else:
            if env_mask is None:
                em_bool = torch.isfinite(c_env).all(dim=-1, keepdim=True)
            else:
                em_bool = env_mask.view(B, 1) > 0.5
            c_clean = _safe_mask(c_env, em_bool.float().expand_as(c_env), assert_observed_finite=True)
            c_norm = (c_clean - self.env_mean.unsqueeze(0)) / self.env_std.unsqueeze(0)
            env_emb = self.env_enc(c_norm) * em_bool.float()
            e_env_obs = self.tok_env(env_emb)
            e_env = torch.where(em_bool, e_env_obs, self.null_env_token.expand(B, -1))

        tokens = torch.stack([e_nuc, e_mito, e_aux, e_env], dim=1) + self.comp_type_emb  # [B, 4, d_model]

        t_emb = self.time_enc(t)                                    # [B, 64]
        h_env = self.env_cond_proj(h_comp.flatten(1))               # [B, 128]
        h_all = torch.cat([h_comp, h_env.unsqueeze(1)], dim=1)      # [B, 4, 128]
        tok_cond = torch.cat([t_emb.unsqueeze(1).expand(-1, 4, -1), h_all], dim=-1)  # [B, 4, 192]

        for blk in self.blocks:
            tokens = blk(tokens, tok_cond)

        v_shared = torch.cat(
            [
                self.head_nuc(tokens[:, 0], tok_cond[:, 0]),
                self.head_mito(tokens[:, 1], tok_cond[:, 1]),
                self.head_aux(tokens[:, 2], tok_cond[:, 2]),
            ],
            dim=-1,
        )
        # PROPOSITION 1 STRICT ISOLATION: mask v_shared BEFORE SPD low-rank calibration!
        v_shared_m = v_shared * m

        eb_flag = (not self.training) if use_eb_shrink is None else bool(use_eb_shrink)
        if self.disable_calibrator or force_pure_shared:
            v_cal = v_shared_m
            aux = {
                "v_shared": v_shared_m,
                "r_priv": torch.zeros_like(v_shared_m),
                "tau": torch.zeros((B, 1), device=x_t.device, dtype=x_t.dtype) if force_pure_shared else torch.ones((B, 1), device=x_t.device, dtype=x_t.dtype),
                "d_mahal": torch.zeros((B,), device=x_t.device, dtype=x_t.dtype),
            }
        else:
            r_priv = self.priv_head(torch.cat([x_m, m, t_emb, env_emb, h_env, u_s], dim=-1)) * m
            v_cal, aux = self.calibrator.calibrate_velocity(v_shared_m, u_s, r_priv, use_eb_shrink=eb_flag)
            aux["v_shared"] = v_shared_m
            aux["r_priv"] = r_priv

        g_full = self._expand_comp_gate(g_dose)
        if mean_anchor is not None:
            anchor_clean = _safe_mask(mean_anchor, m)
            v_out = g_full * (anchor_clean + v_cal) * m
        else:
            v_out = g_full * v_cal * m
        return v_out, aux

    def solve_ode_midpoint(
        self,
        x_0: torch.Tensor,
        mask_s: torch.Tensor,
        c_env: Optional[torch.Tensor],
        h_comp: torch.Tensor,
        g_dose: torch.Tensor,
        u_s: torch.Tensor,
        env_mask: Optional[torch.Tensor] = None,
        n_steps: int = 8,
        use_eb_shrink: Optional[bool] = None,
        force_pure_shared: bool = False,
        mean_anchor: Optional[torch.Tensor] = None,
        return_curvature: bool = False,
        stamp_unobserved_nan: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Differentiable Midpoint ODE integrator (K=4 for Tier-2 training; K=12 for inference -> NFE=24)."""
        B = x_0.size(0)
        m = mask_s.float()
        if m.ndim == 1:
            m = m.unsqueeze(0).expand(B, -1)
        m_sum = m.sum(dim=-1).clamp(min=1.0)
        dt = 1.0 / float(n_steps)
        x = _safe_mask(x_0, m, assert_observed_finite=True)

        prev_v: Optional[torch.Tensor] = None
        curv_acc = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        for step in range(n_steps):
            t0 = torch.full((B,), step * dt, device=x.device, dtype=x.dtype)
            t_mid = torch.full((B,), (step + 0.5) * dt, device=x.device, dtype=x.dtype)
            v0, _ = self.velocity(
                x, m, t0, c_env, h_comp, g_dose, u_s,
                env_mask=env_mask, use_eb_shrink=use_eb_shrink, force_pure_shared=force_pure_shared, mean_anchor=mean_anchor,
            )
            if return_curvature and prev_v is not None:
                # Dimension- and step-size-normalized trajectory curvature integral ||dv/dt||^2 * dt
                curv_acc = curv_acc + (((v0 - prev_v).pow(2).sum(dim=-1) / m_sum).mean() / dt)
            prev_v = v0
            x_mid = (x + 0.5 * dt * v0) * m
            v_mid, _ = self.velocity(
                x_mid, m, t_mid, c_env, h_comp, g_dose, u_s,
                env_mask=env_mask, use_eb_shrink=use_eb_shrink, force_pure_shared=force_pure_shared, mean_anchor=mean_anchor,
            )
            x = (x + dt * v_mid) * m

        curv = curv_acc / max(n_steps - 1, 1) if return_curvature else None
        if stamp_unobserved_nan:
            x = torch.where(m > 0.5, x, torch.full_like(x, float("nan")))
        return x, curv

    @torch.no_grad()
    def calibrate_patient_context(
        self,
        x_ctrl: torch.Tensor,
        mask_s: torch.Tensor,
        pop_desc: torch.Tensor,
        raw_geom: Optional[torch.Tensor] = None,
        c_env: Optional[torch.Tensor] = None,
        cell_weights: Optional[torch.Tensor] = None,
        cell_mask: Optional[torch.Tensor] = None,
        base_rna: Optional[torch.Tensor] = None,
    ) -> PatientContext:
        """One-step zero-shot patient/lineage calibration from unlabeled control cells."""
        tokens = self.calibrator.build_ctrl_tokens(x_ctrl, mask_s, raw_geom=raw_geom, c_env=c_env)
        u_s = self.calibrator.encode_context(
            tokens, pop_desc, base_rna=base_rna, cell_weights=cell_weights, cell_mask=cell_mask
        )
        tau, d_m = self.calibrator.mahalanobis_trust_gate(u_s)
        return PatientContext(u_s=u_s, d_mahal=d_m, trust_tau=tau, pop_desc=pop_desc)

    @torch.no_grad()
    def predict_counterfactual(
        self,
        x_0: torch.Tensor,
        mask_s: torch.Tensor,
        c_env: Optional[torch.Tensor],
        slots: torch.Tensor,
        avail_mask: torch.Tensor,
        dose_uM: torch.Tensor,
        mode_id: torch.Tensor,
        is_targeting: torch.Tensor,
        ctx: PatientContext,
        env_mask: Optional[torch.Tensor] = None,
        n_steps: int = 12,
        fill_unobserved_nan: bool = True,
    ) -> CounterfactualOutput:
        """End-to-end counterfactual single-cell inference (explicitly stamps NaN on unobserved channels like Lyso!)."""
        B = x_0.size(0)
        u_exp = ctx.u_s.expand(B, -1) if ctx.u_s.size(0) == 1 else ctx.u_s
        h_comp, g_comp, g_scalar, gates = self.encode_perturbation(slots, avail_mask, dose_uM, mode_id, is_targeting)
        surv_pred, ch_hazard = self.predict_viability(h_comp, g_scalar, u_exp)
        x_pred, curv = self.solve_ode_midpoint(
            x_0=x_0,
            mask_s=mask_s,
            c_env=c_env,
            h_comp=h_comp,
            g_dose=g_comp,
            u_s=u_exp,
            env_mask=env_mask,
            n_steps=n_steps,
            use_eb_shrink=True,
            return_curvature=True,
            stamp_unobserved_nan=fill_unobserved_nan,
        )
        return CounterfactualOutput(
            x_pred=x_pred,
            survival_ratio_pred=surv_pred,
            cell_health_hazard=ch_hazard,
            compartment_gates=gates,
            d_mahal=ctx.d_mahal,
            trust_tau=ctx.trust_tau,
            ode_curvature=curv,
        )


class MorphoFlowEnsemble(nn.Module):
    """5-Member Deep Ensemble wrapper returning predictive mean, epistemic std, and viability uncertainty."""

    def __init__(self, members: Sequence[MorphoFlow]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    @torch.no_grad()
    def predict_counterfactual_ensemble(
        self,
        x_0: torch.Tensor,
        mask_s: torch.Tensor,
        c_env: Optional[torch.Tensor],
        slots: torch.Tensor,
        avail_mask: torch.Tensor,
        dose_uM: torch.Tensor,
        mode_id: torch.Tensor,
        is_targeting: torch.Tensor,
        contexts: Sequence[PatientContext],
        env_mask: Optional[torch.Tensor] = None,
        n_steps: int = 12,
        fill_unobserved_nan: bool = True,
    ) -> Dict[str, torch.Tensor]:
        assert len(contexts) == len(self.members)
        preds, survs, hazards, gates_l, dm_l = [], [], [], [], []
        for m, ctx in zip(self.members, contexts):
            out = m.predict_counterfactual(
                x_0=x_0,
                mask_s=mask_s,
                c_env=c_env,
                slots=slots,
                avail_mask=avail_mask,
                dose_uM=dose_uM,
                mode_id=mode_id,
                is_targeting=is_targeting,
                ctx=ctx,
                env_mask=env_mask,
                n_steps=n_steps,
                fill_unobserved_nan=False,
            )
            preds.append(out.x_pred)
            survs.append(out.survival_ratio_pred)
            hazards.append(out.cell_health_hazard)
            gates_l.append(out.compartment_gates)
            dm_l.append(out.d_mahal)

        P_stack = torch.stack(preds, dim=0)  # [M, B, D]
        mean_x = P_stack.mean(dim=0)
        epistemic_std_x = P_stack.std(dim=0, unbiased=len(preds) > 1)
        if fill_unobserved_nan:
            m_b = (mask_s > 0.5).view(1, -1) if mask_s.ndim == 1 else (mask_s > 0.5)
            mean_x = torch.where(m_b, mean_x, torch.full_like(mean_x, float("nan")))
            epistemic_std_x = torch.where(m_b, epistemic_std_x, torch.full_like(epistemic_std_x, float("nan")))

        S_stack = torch.stack(survs, dim=0)
        return {
            "x_pred_mean": mean_x,
            "x_pred_epistemic_std": epistemic_std_x,
            "x_pred_members": P_stack,
            "survival_ratio_mean": S_stack.mean(dim=0),
            "survival_ratio_std": S_stack.std(dim=0, unbiased=len(preds) > 1),
            "cell_health_hazard_mean": torch.stack(hazards, dim=0).mean(dim=0),
            "compartment_gates_mean": torch.stack(gates_l, dim=0).mean(dim=0),
            "d_mahal_mean": torch.stack(dm_l, dim=0).mean(dim=0),
        }


@torch.no_grad()
def semi_relaxed_uot_coupling(
    x0: torch.Tensor,
    x1: torch.Tensor,
    mask_s: torch.Tensor,
    c_env0: Optional[torch.Tensor] = None,
    c_env1: Optional[torch.Tensor] = None,
    w0: Optional[torch.Tensor] = None,
    w1: Optional[torch.Tensor] = None,
    survival_ratio: float = 1.0,
    lambda_env: float = 0.25,
    tau_base: float = 0.15,
    n_iters: int = 40,
    env_available: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Density-matched, FOV-weighted, N0 != N1 Semi-Relaxed Unbalanced Sinkhorn OT coupling (single condition!).

    Key properties:
    - Full `N0 != N1` support (essential for cytotoxic wells where surviving cells N1 << control cells N0!).
    - Target-exact conditional sampling (`idx1 = arange(N1)`, `idx0[j] ~ pi[:, j] / pi[:, j].sum()`):
      guarantees 100% coverage of surviving perturbed cells with zero ~37% multinomial dropout!
    - Continuous, cost-scale-invariant survival relaxation (`s_hat -> 1 => rho -> 1`, no hard 0.70 cliff!).
    - IEEE-754 NaN-safe on unobserved channels (`Lyso=NaN`, `WGA-AGP`).
    - Returns `(idx0 [N1], idx1 [N1], src_survival_weights [N0])`.
    """
    n0, n1 = x0.size(0), x1.size(0)
    m = mask_s.float()
    if m.ndim == 2:
        m = m[0]
    m_sum = m.sum().clamp(min=1.0)

    xm0 = _safe_mask(x0.float(), m.unsqueeze(0).expand(n0, -1), assert_observed_finite=True)
    xm1 = _safe_mask(x1.float(), m.unsqueeze(0).expand(n1, -1), assert_observed_finite=True)
    C_morph = torch.cdist(xm0, xm1, p=2.0).pow(2) / m_sum

    if env_available and (c_env0 is not None) and (c_env1 is not None) and (lambda_env > 0):
        ce0 = torch.nan_to_num(c_env0.float(), nan=0.0)
        ce1 = torch.nan_to_num(c_env1.float(), nan=0.0)
        env_all = torch.cat([ce0, ce1], dim=0)
        # Clamp std >= 0.1 so constant single-FOV features never explode C_env!
        env_std = env_all.std(dim=0, keepdim=True).clamp(min=0.1)
        C_env = torch.cdist(ce0 / env_std, ce1 / env_std, p=2.0).pow(2) / max(ce0.size(1), 1)
        C = C_morph + lambda_env * C_env
    else:
        C = C_morph

    med_c = torch.median(C).clamp(min=1e-2)
    eps = torch.clamp(0.05 * med_c, min=1e-2)

    if w0 is None:
        log_a = torch.full((n0,), -math.log(n0), device=x0.device, dtype=torch.float32)
    else:
        a = torch.nan_to_num(w0.float(), nan=0.0).clamp(min=1e-12)
        log_a = torch.log(a / a.sum().clamp(min=1e-12))
    if w1 is None:
        log_b = torch.full((n1,), -math.log(n1), device=x0.device, dtype=torch.float32)
    else:
        b = torch.nan_to_num(w1.float(), nan=0.0).clamp(min=1e-12)
        log_b = torch.log(b / b.sum().clamp(min=1e-12))

    f = torch.zeros(n0, device=x0.device, dtype=torch.float32)
    g = torch.zeros(n1, device=x0.device, dtype=torch.float32)
    K_log = -C / eps

    # Continuous, scale-invariant survival relaxation (no hard 0.70 jump!)
    s_clean = 1.0 if (survival_ratio is None or not math.isfinite(float(survival_ratio))) else float(survival_ratio)
    s_hat = min(max(s_clean, 0.05), 1.0)
    if s_hat >= 0.98:
        rho = 1.0
    else:
        tau_eff = (tau_base * float(med_c.item())) / max(1.0 - s_hat, 1e-3)
        rho = tau_eff / (tau_eff + float(eps.item()))

    for _ in range(n_iters):
        f = rho * eps * (log_a - torch.logsumexp(K_log + g.unsqueeze(0) / eps, dim=1))
        g = eps * (log_b - torch.logsumexp(K_log + f.unsqueeze(1) / eps, dim=0))

    log_pi = K_log + f.unsqueeze(1) / eps + g.unsqueeze(0) / eps
    log_pi = log_pi - torch.logsumexp(log_pi.reshape(-1), dim=0)
    pi = torch.exp(log_pi)  # [n0, n1], sums to 1.0
    src_survival_weights = pi.sum(dim=1)  # [n0]

    # Target-exact conditional sampling: every surviving perturbed cell j in 0..n1-1 is paired once!
    col_probs = pi / pi.sum(dim=0, keepdim=True).clamp(min=1e-12)  # [n0, n1]
    idx0 = torch.multinomial(col_probs.transpose(0, 1).clamp(min=1e-12), num_samples=1, replacement=True).squeeze(1)
    idx1 = torch.arange(n1, device=x0.device, dtype=torch.long)
    return idx0, idx1, src_survival_weights


def masked_ot_cfm_loss(
    model: MorphoFlow,
    x0: torch.Tensor,
    x1: torch.Tensor,
    mask_s: torch.Tensor,
    c_env0: Optional[torch.Tensor],
    h_comp: torch.Tensor,
    g_dose: torch.Tensor,
    u_s: torch.Tensor,
    env_mask: Optional[torch.Tensor] = None,
    sigma_min: float = 0.02,
    mean_anchor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """IEEE-754 NaN-safe Masked OT-CFM objective satisfying Proposition 1 (Marginal Subspace Consistency)."""
    B = x0.size(0)
    m = mask_s.float()
    if m.ndim == 1:
        m = m.unsqueeze(0).expand(B, -1)
    x0_c = _safe_mask(x0, m, assert_observed_finite=True)
    x1_c = _safe_mask(x1, m, assert_observed_finite=True)

    t = torch.rand(B, device=x0.device, dtype=x0.dtype)
    noise = torch.randn_like(x0_c) * sigma_min * m
    x_t = ((1.0 - t.unsqueeze(-1)) * x0_c + t.unsqueeze(-1) * x1_c + noise) * m
    target_v = (x1_c - x0_c) * m

    pred_v, _ = model.velocity(
        x_t, m, t, c_env0, h_comp, g_dose, u_s,
        env_mask=env_mask, use_eb_shrink=False, mean_anchor=mean_anchor,
    )
    diff = torch.where(m > 0.5, pred_v - target_v, torch.zeros_like(pred_v))
    diff_sq = diff.pow(2).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
    return diff_sq.mean()


def dual_granularity_well_loss(
    model: MorphoFlow,
    x0_pool: torch.Tensor,
    target_well_mean: torch.Tensor,
    mask_s: torch.Tensor,
    h_comp: torch.Tensor,
    g_dose: torch.Tensor,
    u_s: torch.Tensor,
    c_env: Optional[torch.Tensor] = None,
    env_mask: Optional[torch.Tensor] = None,
    target_well_logstd: Optional[torch.Tensor] = None,
    n_steps: int = 4,
    lambda_var: float = 0.25,
    lambda_curv: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Tier-2 Dual-Granularity Moment-Matching via differentiable K=4 Midpoint ODE over M control cells per well.

    Inputs:
      x0_pool: [W, M, D] sampled control cells for W wells
      target_well_mean: [W, D] observed perturbed well mean profile (may contain NaN on unobserved dims!)
      mask_s: [W, D] binary observation mask
      h_comp: [W, 3, 128], g_dose: [W, 3] or [W, 1], u_s: [W, 128]
    """
    W, M, D = x0_pool.shape
    x0_flat = x0_pool.reshape(W * M, D)
    m_flat = mask_s.float().unsqueeze(1).expand(W, M, D).reshape(W * M, D)
    h_flat = h_comp.unsqueeze(1).expand(W, M, -1, -1).reshape(W * M, h_comp.size(1), h_comp.size(2))
    g_flat = g_dose.unsqueeze(1).expand(W, M, -1).reshape(W * M, g_dose.size(-1))
    u_flat = u_s.unsqueeze(1).expand(W, M, -1).reshape(W * M, u_s.size(-1))
    c_flat = None if c_env is None else c_env.reshape(W * M, c_env.size(-1))
    em_flat = None if env_mask is None else env_mask.reshape(W * M, 1)

    x1_flat, curv = model.solve_ode_midpoint(
        x_0=x0_flat,
        mask_s=m_flat,
        c_env=c_flat,
        h_comp=h_flat,
        g_dose=g_flat,
        u_s=u_flat,
        env_mask=em_flat,
        n_steps=n_steps,
        use_eb_shrink=False,
        return_curvature=True,
        stamp_unobserved_nan=False,
    )
    x1_wm = x1_flat.view(W, M, D)
    pred_mean = x1_wm.mean(dim=1)  # [W, D]

    m_w = (mask_s > 0.5) & torch.isfinite(target_well_mean)
    t_mean = _safe_mask(target_well_mean, m_w.float())
    denom = m_w.float().sum(dim=-1).clamp(min=1.0)
    l_mean = (F.huber_loss(pred_mean, t_mean, reduction="none") * m_w.float()).sum(dim=-1) / denom
    loss = l_mean.mean()

    l_var_val = 0.0
    if target_well_logstd is not None and M >= 4:
        pred_logstd = torch.log(x1_wm.std(dim=1).clamp(min=1e-3))
        m_v = m_w & torch.isfinite(target_well_logstd)
        t_ls = _safe_mask(target_well_logstd, m_v.float())
        l_var = ((F.huber_loss(pred_logstd, t_ls, reduction="none") * m_v.float()).sum(dim=-1) / m_v.float().sum(dim=-1).clamp(min=1.0)).mean()
        loss = loss + lambda_var * l_var
        l_var_val = float(l_var.detach().item())

    curv_t = curv if curv is not None else torch.tensor(0.0, device=x0_pool.device)
    loss = loss + lambda_curv * curv_t
    return loss, {
        "well_mean_loss": float(l_mean.mean().detach().item()),
        "well_var_loss": l_var_val,
        "ode_curv": float(curv_t.detach().item()),
    }


def shared_private_disentanglement_loss(
    aux: Dict[str, torch.Tensor],
    gates: torch.Tensor,
    lambda_adapter: float = 1e-3,
    lambda_priv: float = 1e-2,
    lambda_gate_ent: float = 1e-3,
    min_ent_target: float = 0.35,
) -> torch.Tensor:
    """Regularizes private adapter near identity (A_s -> I, r_priv -> 0) and prevents premature router collapse."""
    loss = torch.tensor(0.0, device=gates.device, dtype=gates.dtype)
    if "alpha_cal" in aux:
        loss = loss + lambda_adapter * (aux["alpha_cal"] - 1.0).pow(2).mean()
    if "U" in aux:
        loss = loss + lambda_adapter * aux["U"].pow(2).mean()
    if "r_priv" in aux:
        loss = loss + lambda_priv * aux["r_priv"].pow(2).mean()
    # Gentle entropy floor on active routing gates
    g = gates.clamp(min=1e-7)
    ent = -(g * torch.log(g)).sum(dim=-1).mean()
    loss = loss + lambda_gate_ent * F.relu(min_ent_target - ent)
    return loss


def viability_and_hazard_loss(
    pred_surv: torch.Tensor,
    true_surv: torch.Tensor,
    pred_hazard: Optional[torch.Tensor] = None,
    true_hazard: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Supervise decoupled survival_ratio_pred and optional 4D Cell-Health hazard vector."""
    s_fin = torch.isfinite(true_surv)
    loss = torch.tensor(0.0, device=pred_surv.device, dtype=pred_surv.dtype)
    if s_fin.any():
        t_s = torch.nan_to_num(true_surv.float(), nan=1.0).clamp(0.02, 1.2)
        loss = loss + F.huber_loss(pred_surv[s_fin].float(), t_s[s_fin], delta=0.1)
    if pred_hazard is not None and true_hazard is not None:
        h_fin = torch.isfinite(true_hazard)
        if h_fin.any():
            t_h = torch.nan_to_num(true_hazard.float(), nan=0.0)
            loss = loss + F.huber_loss(pred_hazard.float()[h_fin], t_h[h_fin], delta=0.5)
    return loss
