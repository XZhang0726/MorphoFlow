"""Cohort- and modality-specific platemap parser for cpg0000-jump-pilot and cpg0004-lincs (v2.2).

Resolves:
- Canonical zero-padded well coordinates (A1 -> A01)
- barcode_platemap.csv -> tab-delimited platemap .txt lookup
- CPJUMP1 external_metadata joins:
  * experiment-metadata.tsv -> exact Cell_type (U2OS/A549), Time (24/48/96/144h), Density, Anomaly
  * JUMP-Target-1_{compound,crispr,orf}_metadata.tsv -> exact gene, smiles, pert_type, control_type (negcon!)
- Modality-specific negative-control identification (DMSO, CRISPR negcon, ORF negcon)
- Many-to-one validation guaranteeing zero duplicate well rows
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

WELL_PAD_RE = re.compile(r"^([A-Za-z]+)(\d+)$")

CRISPR_NEGCON_TOKENS = {"NON-TARGETING", "NONTARGETING", "EMPTY", "LACZ", "LUCIFERASE", "NO_GUIDE", "NEGCON"}
ORF_NEGCON_TOKENS = {"BFP", "EGFP", "GFP", "HCRED", "LACZ", "LUCIFERASE", "EMPTY", "NEGCON"}


def canonicalize_well(well: str) -> str:
    """Normalize well names like 'a1', 'A1', 'A01' -> 'A01'."""
    s = str(well).strip().upper()
    m = WELL_PAD_RE.match(s)
    if not m:
        return s
    return f"{m.group(1)}{int(m.group(2)):02d}"


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> Optional[str]:
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def load_plate_metadata(
    cohort: str,
    plate_id: str,
    manifest_dir: Path,
) -> pd.DataFrame:
    """Build canonicalized per-well metadata DataFrame for one plate from S3 & external platemaps."""
    bc_path = manifest_dir / "barcode_platemap.csv"
    if not bc_path.exists():
        raise FileNotFoundError(f"Missing barcode_platemap.csv in {manifest_dir}")
    bc = pd.read_csv(bc_path)
    pcol = _find_col(bc, ("Assay_Plate_Barcode", "Metadata_Plate", "plate_barcode"))
    pmcol = _find_col(bc, ("Plate_Map_Name", "Metadata_Plate_Map_Name", "platemap"))
    if not (pcol and pmcol):
        raise RuntimeError(f"Unexpected columns in {bc_path}: {list(bc.columns)}")

    sub = bc[bc[pcol].astype(str).str.strip() == str(plate_id).strip()]
    if len(sub) == 0:
        raise KeyError(f"Plate {plate_id} not found in {bc_path}")
    row = sub.iloc[0]
    pm_name = str(row[pmcol]).strip()
    pm_path = manifest_dir / "platemap" / f"{pm_name}.txt"
    if not pm_path.exists():
        pm_path = manifest_dir / "platemap" / pm_name
    if not pm_path.exists():
        raise FileNotFoundError(f"Platemap file not found for {plate_id}: {pm_path}")

    pm = pd.read_csv(pm_path, sep="\t")
    wcol = _find_col(pm, ("well_position", "Metadata_Well", "well"))
    if wcol is None:
        raise RuntimeError(f"No well column in {pm_path}: {list(pm.columns)}")

    # Plate-level attributes: prefer CPJUMP1 experiment-metadata.tsv when present
    ext_dir = manifest_dir / "external_metadata"
    exp_meta_path = ext_dir / "experiment-metadata.tsv"
    cell_line = "A549" if "lincs" in cohort else "UNKNOWN"
    time_h = 48.0
    seeding_density = 100.0
    anomaly = "none"

    if exp_meta_path.exists():
        exp_df = pd.read_csv(exp_meta_path, sep="\t")
        exp_sub = exp_df[exp_df["Assay_Plate_Barcode"].astype(str).str.strip() == str(plate_id).strip()]
        if len(exp_sub) > 0:
            er = exp_sub.iloc[0]
            if pd.notna(er.get("Cell_type")):
                cell_line = str(er["Cell_type"]).strip().upper()
            if pd.notna(er.get("Time")):
                time_h = float(er["Time"])
            if pd.notna(er.get("Density")):
                seeding_density = float(er["Density"])
            if pd.notna(er.get("Anomaly")):
                anomaly = str(er["Anomaly"]).strip()

    pm_lower = pm_name.lower()
    if "crispr" in pm_lower:
        pert_type = "crispr"
    elif "orf" in pm_lower:
        pert_type = "orf"
    else:
        pert_type = "compound"

    # Join CPJUMP1 external perturbation metadata (gives exact control_type == 'negcon', gene, smiles!)
    bs_col = _find_col(pm, ("broad_sample", "Metadata_broad_sample", "pert_iname", "gene"))
    ext_pert_file = ext_dir / f"JUMP-Target-1_{pert_type}_metadata.tsv"
    if bs_col and ext_pert_file.exists():
        ext_p = pd.read_csv(ext_pert_file, sep="\t")
        ext_p_key = _find_col(ext_p, ("broad_sample",))
        if ext_p_key:
            ext_p = ext_p.drop_duplicates(subset=[ext_p_key])
            # Avoid colliding columns already in pm
            add_cols = [c for c in ext_p.columns if c == ext_p_key or c not in pm.columns]
            pm = pm.merge(ext_p[add_cols], left_on=bs_col, right_on=ext_p_key, how="left")

    out = pd.DataFrame()
    out["meta_well"] = pm[wcol].map(canonicalize_well)

    gene_col = _find_col(pm, ("gene", "Metadata_gene", "symbol", "target"))
    dose_col = _find_col(pm, ("mmoles_per_liter", "Metadata_mmoles_per_liter", "dose_uM", "mg_per_ml"))
    ctrl_type_col = _find_col(pm, ("control_type", "Metadata_control_type"))
    pt_col = _find_col(pm, ("pert_type",))
    smi_col = _find_col(pm, ("smiles", "Metadata_smiles"))

    raw_id = pm[bs_col].fillna("").astype(str).str.strip() if bs_col else pd.Series("", index=pm.index)
    raw_gene = pm[gene_col].fillna("").astype(str).str.strip() if gene_col else pd.Series("", index=pm.index)
    pert_id = np.where(raw_id != "", raw_id, raw_gene)

    if dose_col:
        dose_vals = pd.to_numeric(pm[dose_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        # mmoles_per_liter is mM; use MEDIAN non-zero < 0.5 (never nanmax!) to avoid single high-conc salt disabling conversion
        pos_doses = dose_vals[dose_vals > 0]
        if "mmoles_per_liter" in dose_col.lower() and len(pos_doses) > 0 and float(np.median(pos_doses)) < 0.5:
            dose_vals = dose_vals * 1000.0
    else:
        dose_vals = np.zeros(len(pm), dtype=np.float32)

    id_upper = pd.Series(pert_id).astype(str).str.upper()
    gene_upper = raw_gene.str.upper()

    is_ctrl = pd.Series(False, index=pm.index)
    if ctrl_type_col:
        ct_upper = pm[ctrl_type_col].fillna("").astype(str).str.strip().str.upper()
        is_ctrl = is_ctrl | ct_upper.isin({"NEGCON", "DMSO", "CTL_VEHICLE", "CONTROL"})
    if pt_col:
        pt_upper = pm[pt_col].fillna("").astype(str).str.strip().str.upper()
        # Only treat control rows as negcon if control_type is negcon/empty (exclude poscon!)
        if ctrl_type_col:
            ct_u = pm[ctrl_type_col].fillna("").astype(str).str.strip().str.upper()
            is_ctrl = is_ctrl | ((pt_upper == "CONTROL") & (~ct_u.str.startswith("POSCON")))

    if pert_type == "compound":
        is_ctrl = is_ctrl | (id_upper == "") | (id_upper == "DMSO") | (id_upper == "NA") | (id_upper == "NAN")
    elif pert_type == "crispr":
        is_ctrl = is_ctrl | (id_upper == "") | id_upper.isin(CRISPR_NEGCON_TOKENS) | gene_upper.isin(CRISPR_NEGCON_TOKENS)
    elif pert_type == "orf":
        is_ctrl = is_ctrl | (id_upper == "") | id_upper.isin(ORF_NEGCON_TOKENS) | gene_upper.isin(ORF_NEGCON_TOKENS)

    out["meta_is_control"] = is_ctrl.to_numpy(dtype=bool)
    out["meta_pert_id"] = np.where(out["meta_is_control"], "NEGCON", pert_id)
    out["meta_gene_symbol"] = np.where(out["meta_is_control"], "", raw_gene)
    out["meta_pert_type"] = pert_type
    out["meta_dose_uM"] = np.where(out["meta_is_control"], 0.0, dose_vals).astype(np.float32)
    out["meta_cell_line"] = cell_line
    out["meta_timepoint_h"] = np.float32(time_h)
    out["meta_seeding_density"] = np.float32(seeding_density)
    out["meta_anomaly"] = anomaly
    if smi_col:
        out["meta_smiles"] = pm[smi_col].fillna("").astype(str).str.strip()

    if out["meta_well"].duplicated().any():
        dups = out.loc[out["meta_well"].duplicated(), "meta_well"].tolist()[:5]
        raise RuntimeError(f"Duplicate well coordinates in platemap {pm_path}: {dups}")

    return out
