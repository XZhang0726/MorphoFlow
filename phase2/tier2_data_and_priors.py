"""Fold-Isolated 4-Slot Multimodal Prior Bank & Tier-2 Dataset Loaders.

Enforces anti-leakage & numerical-stability contracts:
  1. HARD L1000 AIR-GAP FIREWALL: Never reads `airgapped_eval_only/`. Slot 3 is strictly zeros with `avail_mask[:, 3] = 0`.
  2. STRICT FOLD-ISOLATED FITTING: All StandardScalers, heavy-tail `log1p` imputers (preserving NaN before median imputation!),
     and damped spectrum-preserving SVD projectors are fit **STRICTLY on `train` entity indices ONLY** — raises `RuntimeError`
     if `< 10` training rows exist (NEVER silently falls back to val/test!).
  3. DAMPED SPECTRUM-PRESERVING NORMALIZATION:
     Replaces naive per-dimension whitening (`proj / p_std`, which amplified tail SVD noise 20x!) with damped scaling
     `proj / sqrt(p_std^2 + median(p_std^2))` + global RMS calibration to O(1), and skips redundant 2nd SVD when input
     dimension <= d_slot (e.g., legacy STRING 256D).
  4. NORM-INVARIANT MULTI-TARGET POOLING (`sum / sqrt(K)`): prevents polypharmacological drugs from shrinking Slot 1/2 norm!
  5. REGIME C1 / C2 / C3 CLEAN TARGET MASKING: explicit per-row `mask_targets_flags` controls Slots 1 & 2 cleanly.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


HEAVY_TAIL_RDKIT_COLS = ["mw", "tpsa", "bertz_ct", "mol_mr", "n_heavy", "rot_bonds"]
OTHER_RDKIT_COLS = [
    "clogp", "hbd", "hba", "frac_csp3", "n_rings", "n_arom_rings",
    "formal_charge", "qed", "n_aliph_basic_n", "n_hetero_basic_n",
]
ALL_RDKIT_MODEL_COLS = HEAVY_TAIL_RDKIT_COLS + OTHER_RDKIT_COLS


@dataclass
class RawPriorStore:
    """Memory-mapped raw offline prior tensors produced by Stage 0 `extract_prior_embeddings.py`."""

    storage_root: Path
    gene_index: pd.DataFrame
    gene_sym_to_idx: Dict[str, int]
    gene_esm2_full: np.ndarray        # (G, 1280) float16
    gene_esm2_nterm: np.ndarray       # (G, 1280) float16
    gene_string_ppi: np.ndarray       # (G, 256) float16
    gene_go_svd: np.ndarray           # (G, 256) float16
    gene_go_flags: np.ndarray         # (G, 11) float32
    gene_go_flag_names: List[str]
    gene_depmap: np.ndarray           # (G, 1173) float16
    gene_has_seq: np.ndarray          # (G,) bool
    gene_has_ppi: np.ndarray          # (G,) bool
    gene_has_go: np.ndarray           # (G,) bool
    gene_has_depmap: np.ndarray       # (G,) bool

    cmpd_index: pd.DataFrame
    cmpd_ik_to_idx: Dict[str, int]
    cmpd_ecfp4_packed: np.ndarray     # (N, 256) uint8 bit-packed (bitorder='big')
    cmpd_chemberta: np.ndarray        # (N, 768) float16
    cmpd_physchem_raw: np.ndarray     # (N, 16) float32
    cmpd_valid_rdkit: np.ndarray      # (N,) bool
    cmpd_cad_strict: np.ndarray       # (N,) float32
    cmpd_cad_broad: np.ndarray        # (N,) float32
    cmpd_to_target_gidxs: Dict[int, List[int]]
    cmpd_ik_to_moa: Dict[str, str]    # Independent Repurposing Hub MOA map for non-circular Gate 2.2!


def load_raw_prior_store(storage_root: Path) -> RawPriorStore:
    emb_dir = storage_root / "tier3_priors" / "embeddings_v2"
    g_df = pd.read_parquet(emb_dir / "gene_index.parquet")
    g_sym_to_idx = {str(s).upper(): i for i, s in enumerate(g_df["symbol"].tolist())}

    go_flags_df = pd.read_parquet(emb_dir / "gene_go_compartment_flags.parquet")
    flag_cols = [c for c in go_flags_df.columns if c.startswith("go_")]
    go_flags_mat = go_flags_df[flag_cols].to_numpy(dtype=np.float32)

    c_df = pd.read_parquet(emb_dir / "compound_index.parquet")
    c_ik_to_idx = {str(ik): i for i, ik in enumerate(c_df["inchikey_14"].tolist())}
    phys_df = pd.read_parquet(emb_dir / "compound_rdkit_physchem.parquet")
    phys_raw = phys_df[ALL_RDKIT_MODEL_COLS].to_numpy(dtype=np.float32)
    valid_rdkit = phys_df["rdkit_valid"].to_numpy(dtype=np.float32) > 0.5
    cad_strict = phys_df["flag_cad_strict"].to_numpy(dtype=np.float32)
    cad_broad = phys_df["flag_cad_broad"].to_numpy(dtype=np.float32)

    links_path = emb_dir / "compound_target_links.parquet"
    c2g: Dict[int, List[int]] = {}
    if links_path.exists():
        ldf = pd.read_parquet(links_path)
        for ci, gi in zip(ldf["compound_idx"].to_numpy(), ldf["gene_idx"].to_numpy()):
            c2g.setdefault(int(ci), []).append(int(gi))

    # Load independent Repurposing Hub MOA table (inchikey_14 -> primary MOA) for non-circular Gate 2.2 evaluation!
    ik_to_moa: Dict[str, str] = {}
    drugs_p = storage_root / "tier3_priors/repurposing_hub/repurposing_drugs.txt"
    samples_p = storage_root / "tier3_priors/repurposing_hub/repurposing_samples.txt"
    if drugs_p.exists() and samples_p.exists():
        dr = pd.read_csv(drugs_p, sep="\t", comment="!", low_memory=False)
        sa = pd.read_csv(samples_p, sep="\t", comment="!", low_memory=False)
        if "pert_iname" in dr.columns and "moa" in dr.columns and "pert_iname" in sa.columns and "InChIKey" in sa.columns:
            iname_to_moa = {
                str(r.pert_iname).strip().lower(): str(r.moa).strip().lower()
                for r in dr.itertuples(index=False)
                if pd.notna(r.pert_iname) and pd.notna(r.moa) and str(r.moa).strip()
            }
            for r in sa.itertuples(index=False):
                if pd.notna(r.pert_iname) and pd.notna(r.InChIKey) and len(str(r.InChIKey)) >= 14:
                    moa_v = iname_to_moa.get(str(r.pert_iname).strip().lower())
                    if moa_v:
                        ik14 = str(r.InChIKey).strip()[:14]
                        if ik14 not in ik_to_moa:
                            ik_to_moa[ik14] = moa_v

    return RawPriorStore(
        storage_root=storage_root,
        gene_index=g_df,
        gene_sym_to_idx=g_sym_to_idx,
        gene_esm2_full=np.load(emb_dir / "gene_esm2_650m_1280.npy", mmap_mode="r"),
        gene_esm2_nterm=np.load(emb_dir / "gene_esm2_650m_nterm64_1280.npy", mmap_mode="r"),
        gene_string_ppi=np.load(emb_dir / "gene_string_physical_svd256.npy", mmap_mode="r"),
        gene_go_svd=np.load(emb_dir / "gene_go_cc_bp_mf_svd256.npy", mmap_mode="r"),
        gene_go_flags=go_flags_mat,
        gene_go_flag_names=flag_cols,
        gene_depmap=np.load(emb_dir / "gene_depmap24q4_quarantined.npy", mmap_mode="r"),
        gene_has_seq=g_df["has_seq"].to_numpy(dtype=bool),
        gene_has_ppi=g_df["has_ppi"].to_numpy(dtype=bool),
        gene_has_go=g_df["has_go"].to_numpy(dtype=bool),
        gene_has_depmap=g_df["has_depmap"].to_numpy(dtype=bool),
        cmpd_index=c_df,
        cmpd_ik_to_idx=c_ik_to_idx,
        cmpd_ecfp4_packed=np.load(emb_dir / "compound_ecfp4_2048.npy", mmap_mode="r"),
        cmpd_chemberta=np.load(emb_dir / "compound_chemberta2_768.npy", mmap_mode="r"),
        cmpd_physchem_raw=phys_raw,
        cmpd_valid_rdkit=valid_rdkit,
        cmpd_cad_strict=cad_strict,
        cmpd_cad_broad=cad_broad,
        cmpd_to_target_gidxs=c2g,
        cmpd_ik_to_moa=ik_to_moa,
    )


class FoldIsolatedSlotProjector:
    """Projects raw multimodal priors into uniform `[B, 4, 256]` MorphoFlow slots fit STRICTLY on training entities!"""

    def __init__(self, d_slot: int = 256, encoder_mode: str = "modern", seed: int = 42) -> None:
        if encoder_mode not in ("modern", "legacy"):
            raise ValueError(f"Unsupported encoder_mode={encoder_mode}")
        self.d_slot = d_slot
        self.encoder_mode = encoder_mode
        self.seed = seed
        self.train_genes_sha256: str = ""
        self.train_cmpds_sha256: str = ""

        # Compound slot 0 projectors
        self.c_phys_med: Optional[np.ndarray] = None
        self.c_phys_scaler: Optional[StandardScaler] = None
        self.c_ecfp_svd: Optional[TruncatedSVD] = None
        self.c_s0_scaler: Optional[StandardScaler] = None
        self.c_s0_svd: Optional[TruncatedSVD] = None
        self._c_s0_damp_scale: Optional[np.ndarray] = None
        self._c_s0_rms: float = 1.0

        # Precomputed float32 projected gene tables (fit strictly on train entities!)
        self.gene_slots_: Optional[np.ndarray] = None  # (G, 3, d_slot)
        self.gene_avail_: Optional[np.ndarray] = None  # (G, 4)

    def _fit_transform_block(
        self,
        X_all: np.ndarray,
        train_mask: np.ndarray,
        valid_mask: np.ndarray,
        name: str,
    ) -> np.ndarray:
        """Fit strictly on (train_mask & valid_mask) using damped spectrum-preserving scaling (NO tail-noise whitening!)."""
        fit_idx = np.flatnonzero(train_mask & valid_mask)
        if len(fit_idx) < 10:
            raise RuntimeError(
                f"FoldIsolatedSlotProjector[{name}]: only {len(fit_idx)} valid training rows! "
                "Refusing to fall back to val/test entities (zero-leakage rule)!"
            )

        out = np.zeros((len(X_all), self.d_slot), dtype=np.float32)
        v_idx = np.flatnonzero(valid_mask)
        if len(v_idx) == 0:
            return out

        d_in = X_all.shape[1]
        if d_in <= self.d_slot:
            # Input already compact (e.g., legacy STRING 256D) -> skip redundant 2nd SVD, apply global train RMS scaling!
            X_fit = X_all[fit_idx].astype(np.float32)
            mu = X_fit.mean(axis=0, keepdims=True)
            xc_fit = X_fit - mu
            rms = float(np.sqrt(max(float(np.mean(xc_fit ** 2)), 1e-6)))
            proj = (X_all[v_idx].astype(np.float32) - mu) / rms
            out[v_idx, :d_in] = np.clip(proj, -8.0, 8.0)
            return out

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_all[fit_idx].astype(np.float32))
        k = min(self.d_slot, d_in - 1, max(1, len(fit_idx) - 1))
        svd = TruncatedSVD(n_components=k, random_state=self.seed)
        tr_proj = svd.fit_transform(X_fit).astype(np.float32)

        # DAMPED SPECTRUM-PRESERVING SCALING (fixes tail-noise amplification!):
        # damp = sqrt(var_k + median(var)), then calibrate overall RMS to 1.0 strictly on train!
        p_var = np.var(tr_proj, axis=0)
        med_var = float(np.median(p_var)) if len(p_var) > 0 else 1.0
        damp_scale = np.sqrt(p_var + max(med_var, 1e-4)).astype(np.float32)
        tr_scaled = tr_proj / damp_scale[None, :]
        global_rms = float(np.sqrt(max(float(np.mean(tr_scaled ** 2)), 1e-6)))

        all_proj = svd.transform(scaler.transform(X_all[v_idx].astype(np.float32))).astype(np.float32)
        out[v_idx, :k] = np.clip((all_proj / damp_scale[None, :]) / global_rms, -8.0, 8.0)
        return out

    def fit_on_train_entities(
        self,
        store: RawPriorStore,
        train_gene_symbols: Sequence[str],
        train_compound_iks: Optional[Sequence[str]] = None,
        max_cmpd_fit: int = 25000,
    ) -> "FoldIsolatedSlotProjector":
        G = len(store.gene_index)
        tr_g_mask = np.zeros(G, dtype=bool)
        clean_tr_g = sorted({str(s).upper() for s in train_gene_symbols if str(s).upper() in store.gene_sym_to_idx})
        for s in clean_tr_g:
            tr_g_mask[store.gene_sym_to_idx[s]] = True
        self.train_genes_sha256 = hashlib.sha256("\n".join(clean_tr_g).encode()).hexdigest()

        # --- GENES ---
        gene_slots = np.zeros((G, 3, self.d_slot), dtype=np.float32)
        gene_avail = np.zeros((G, 4), dtype=np.float32)

        if self.encoder_mode == "modern":
            esm_cat = np.hstack([
                np.asarray(store.gene_esm2_full, dtype=np.float32),
                np.asarray(store.gene_esm2_nterm, dtype=np.float32),
            ])
            gene_slots[:, 0, :] = self._fit_transform_block(esm_cat, tr_g_mask, store.gene_has_seq, "gene_s0_esm2")
            gene_avail[:, 0] = store.gene_has_seq.astype(np.float32)

            s1_cat = np.hstack([
                np.asarray(store.gene_string_ppi, dtype=np.float32),
                np.asarray(store.gene_go_svd, dtype=np.float32),
                store.gene_go_flags,
            ])
            has_s1 = store.gene_has_ppi | store.gene_has_go
            gene_slots[:, 1, :] = self._fit_transform_block(s1_cat, tr_g_mask, has_s1, "gene_s1_ppi_go")
            gene_avail[:, 1] = has_s1.astype(np.float32)

            dm_arr = np.asarray(store.gene_depmap, dtype=np.float32)
            gene_slots[:, 2, :] = self._fit_transform_block(dm_arr, tr_g_mask, store.gene_has_depmap, "gene_s2_depmap")
            gene_avail[:, 2] = store.gene_has_depmap.astype(np.float32)
        else:
            # LEGACY ENCODER ABLATION: Genes have STRING-physical ONLY (compact 256D, no 2nd SVD!)
            ppi_arr = np.asarray(store.gene_string_ppi, dtype=np.float32)
            gene_slots[:, 1, :] = self._fit_transform_block(ppi_arr, tr_g_mask, store.gene_has_ppi, "gene_legacy_ppi")
            gene_avail[:, 1] = store.gene_has_ppi.astype(np.float32)

        self.gene_slots_ = gene_slots
        self.gene_avail_ = gene_avail

        # --- COMPOUNDS (fit strictly on train_compound_iks!) ---
        if train_compound_iks is not None and len(train_compound_iks) > 0:
            clean_tr_c = sorted({str(ik) for ik in train_compound_iks if str(ik) in store.cmpd_ik_to_idx})
            self.train_cmpds_sha256 = hashlib.sha256("\n".join(clean_tr_c).encode()).hexdigest()
            tr_c_idxs = [store.cmpd_ik_to_idx[ik] for ik in clean_tr_c if store.cmpd_valid_rdkit[store.cmpd_ik_to_idx[ik]]]
            if len(tr_c_idxs) < 10:
                raise RuntimeError(f"Only {len(tr_c_idxs)} valid training compounds for FoldIsolatedSlotProjector!")
            rng = np.random.default_rng(self.seed)
            if len(tr_c_idxs) > max_cmpd_fit:
                tr_c_idxs = sorted(rng.choice(tr_c_idxs, size=max_cmpd_fit, replace=False).tolist())
            tr_c_arr = np.asarray(tr_c_idxs, dtype=int)

            ecfp_fit = np.unpackbits(store.cmpd_ecfp4_packed[tr_c_arr], axis=1, bitorder="big").astype(np.float32)
            self.c_ecfp_svd = TruncatedSVD(
                n_components=128 if self.encoder_mode == "modern" else self.d_slot,
                random_state=self.seed,
            )
            ecfp_fit_proj = self.c_ecfp_svd.fit_transform(ecfp_fit).astype(np.float32)

            if self.encoder_mode == "modern":
                phys_fit = self._transform_physchem_raw(store.cmpd_physchem_raw[tr_c_arr], fit=True)
                cb_fit = np.asarray(store.cmpd_chemberta[tr_c_arr], dtype=np.float32)
                cat_fit = np.hstack([cb_fit, ecfp_fit_proj, phys_fit])
                self.c_s0_scaler = StandardScaler()
                cat_fit_z = self.c_s0_scaler.fit_transform(cat_fit)
                k_c = min(self.d_slot, cat_fit_z.shape[1] - 1)
                self.c_s0_svd = TruncatedSVD(n_components=k_c, random_state=self.seed)
                proj_c = self.c_s0_svd.fit_transform(cat_fit_z).astype(np.float32)
            else:
                # LEGACY: ECFP4-2048 SVD directly into 256D without redundant 2nd SVD!
                self.c_s0_scaler = None
                self.c_s0_svd = None
                proj_c = ecfp_fit_proj

            p_var = np.var(proj_c, axis=0)
            med_var = float(np.median(p_var)) if len(p_var) > 0 else 1.0
            self._c_s0_damp_scale = np.sqrt(p_var + max(med_var, 1e-4)).astype(np.float32)
            scaled_c = proj_c / self._c_s0_damp_scale[None, :]
            self._c_s0_rms = float(np.sqrt(max(float(np.mean(scaled_c ** 2)), 1e-6)))

        return self

    def _transform_physchem_raw(self, raw: np.ndarray, fit: bool = False) -> np.ndarray:
        """Preserve NaN across heavy-tail log1p so train-only median imputation works cleanly!"""
        x = np.asarray(raw, dtype=np.float32).copy()
        n_ht = len(HEAVY_TAIL_RDKIT_COLS)
        ht = x[:, :n_ht]
        # Keep NaN intact before computing train-only nanmedian
        x[:, :n_ht] = np.where(np.isfinite(ht), np.log1p(np.clip(np.where(np.isfinite(ht), ht, 0.0), 0.0, None)), np.nan)
        if fit:
            med = np.nanmedian(x, axis=0)
            self.c_phys_med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
            x_imp = np.where(np.isfinite(x), x, self.c_phys_med[None, :])
            self.c_phys_scaler = StandardScaler()
            return self.c_phys_scaler.fit_transform(x_imp).astype(np.float32)
        assert self.c_phys_med is not None and self.c_phys_scaler is not None
        x_imp = np.where(np.isfinite(x), x, self.c_phys_med[None, :])
        return np.clip(self.c_phys_scaler.transform(x_imp), -8.0, 8.0).astype(np.float32)

    def encode_genes(self, store: RawPriorStore, gene_symbols: Sequence[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (slots [N, 4, d_slot], avail_mask [N, 4]) for HGNC symbols (Slot 3 ALWAYS 0!)."""
        assert self.gene_slots_ is not None and self.gene_avail_ is not None
        n = len(gene_symbols)
        slots = np.zeros((n, 4, self.d_slot), dtype=np.float32)
        avail = np.zeros((n, 4), dtype=np.float32)
        for i, sym in enumerate(gene_symbols):
            if sym is None:
                continue
            gidx = store.gene_sym_to_idx.get(str(sym).upper())
            if gidx is not None:
                slots[i, :3, :] = self.gene_slots_[gidx]
                avail[i, :3] = self.gene_avail_[gidx, :3]
        return slots, avail

    def encode_compounds(
        self,
        store: RawPriorStore,
        inchikeys: Sequence[Optional[str]],
        mask_targets_flags: Optional[Sequence[bool]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (slots [N, 4, d_slot], avail_mask [N, 4]) for InChIKey_14s (Slot 3 ALWAYS 0!)."""
        assert self.c_ecfp_svd is not None and self._c_s0_damp_scale is not None
        assert self.gene_slots_ is not None and self.gene_avail_ is not None
        n = len(inchikeys)
        slots = np.zeros((n, 4, self.d_slot), dtype=np.float32)
        avail = np.zeros((n, 4), dtype=np.float32)

        valid_rows: List[int] = []
        valid_cidxs: List[int] = []
        for i, ik in enumerate(inchikeys):
            if ik is None:
                continue
            ci = store.cmpd_ik_to_idx.get(str(ik))
            if ci is not None and store.cmpd_valid_rdkit[ci]:
                valid_rows.append(i)
                valid_cidxs.append(ci)

        if valid_rows:
            c_arr = np.asarray(valid_cidxs, dtype=int)
            ecfp = np.unpackbits(store.cmpd_ecfp4_packed[c_arr], axis=1, bitorder="big").astype(np.float32)
            ecfp_p = self.c_ecfp_svd.transform(ecfp).astype(np.float32)
            if self.encoder_mode == "modern":
                assert self.c_s0_scaler is not None and self.c_s0_svd is not None
                phys = self._transform_physchem_raw(store.cmpd_physchem_raw[c_arr], fit=False)
                cb = np.asarray(store.cmpd_chemberta[c_arr], dtype=np.float32)
                cat = np.hstack([cb, ecfp_p, phys])
                proj = self.c_s0_svd.transform(self.c_s0_scaler.transform(cat)).astype(np.float32)
            else:
                proj = ecfp_p
            k_c = proj.shape[1]
            proj_n = np.clip((proj / self._c_s0_damp_scale[None, :]) / self._c_s0_rms, -8.0, 8.0).astype(np.float32)
            for out_r, ci, vec in zip(valid_rows, valid_cidxs, proj_n):
                slots[out_r, 0, :k_c] = vec
                avail[out_r, 0] = 1.0
                if self.encoder_mode == "modern":
                    mask_t = bool(mask_targets_flags[out_r]) if mask_targets_flags is not None else False
                    if not mask_t:
                        t_gidxs = store.cmpd_to_target_gidxs.get(ci)
                        if t_gidxs:
                            # Norm-invariant sum / sqrt(K) pooling for polypharmacological drugs!
                            g_s1 = [g for g in t_gidxs if self.gene_avail_[g, 1] > 0.5]
                            if g_s1:
                                slots[out_r, 1, :] = self.gene_slots_[g_s1, 1, :].sum(axis=0) / np.sqrt(float(len(g_s1)))
                                avail[out_r, 1] = 1.0
                            g_s2 = [g for g in t_gidxs if self.gene_avail_[g, 2] > 0.5]
                            if g_s2:
                                slots[out_r, 2, :] = self.gene_slots_[g_s2, 2, :].sum(axis=0) / np.sqrt(float(len(g_s2)))
                                avail[out_r, 2] = 1.0
        return slots, avail


def extract_128d_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (X [N, 128] float32, M [N, 128] float32) and assert Lyso slots 124..127 are masked 0!"""
    x_cols = [f"x_{i:03d}" for i in range(128)]
    m_cols = [f"m_{i:03d}" for i in range(128)]
    X = df[x_cols].to_numpy(dtype=np.float32)
    M = df[m_cols].to_numpy(dtype=np.float32)
    assert float(np.max(np.abs(M[:, 124:128]))) == 0.0, "LYSO FIREWALL VIOLATION: Active mask found in slots 124..127!"
    return X, M
