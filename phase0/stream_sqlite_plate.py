"""Streaming 2-pass plate-by-plate SQLite -> ZSTD-6 float32 Parquet ingestion (<2 GB RAM peak).

Key streaming invariants:
- Case-insensitive SQLite table lookup (handles cytominer-database lowercase tables).
- Canonical Cytoplasm bridge join: Cytoplasm_Parent_Nuclei -> Nuclei.ObjectNumber &
  Cytoplasm_Parent_Cells -> Cells.ObjectNumber (>0), eliminating silent cell mis-pairing!
- Two-Pass FOV-chunked streaming (Pass 1 fits control-only FOV/well-equalized Soft-MAD stats strictly on
  negative-control wells; Pass 2 streams 64-FOV chunks directly into ParquetWriter -> <2 GB RAM peak!).
- Strict disjointness between anchor_* (with matched_source_cols excluded) and compact ~220D cp_core.
- Full-FOV 10D pure-geometric c_env + 4D raw_geom_* + UOT survival ratio computed BEFORE optional subsampling.
- Multi-TableNumber safe FOV grouping on (meta_table_num, meta_image_num).
- Git-LFS 130-byte stub detector + HEAD 403/405 & Range 416 hardening in download_file_resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .harmonize import (
        ENV_COLUMNS_10D,
        canonicalize_cp_column,
        collapse_angle_averaged_textures,
        compute_physical_c_env_fov,
        extract_physical_anchors,
        fit_softmad_control_stats,
        infer_cp_pre_transform,
        transform_with_softmad_stats,
    )
    from .platemap_parser import canonicalize_well, load_plate_metadata
except ImportError:
    from harmonize import (
        ENV_COLUMNS_10D,
        canonicalize_cp_column,
        collapse_angle_averaged_textures,
        compute_physical_c_env_fov,
        extract_physical_anchors,
        fit_softmad_control_stats,
        infer_cp_pre_transform,
        transform_with_softmad_stats,
    )
    from platemap_parser import canonicalize_well, load_plate_metadata


def is_git_lfs_pointer(path: Path) -> bool:
    """Return True if file is a 130-byte Git-LFS ASCII pointer stub."""
    if path.exists() and path.stat().st_size < 1024:
        return path.read_bytes()[:64].startswith(b"version https://git-lfs.github.com")
    return False


def assert_not_git_lfs_pointer(path: Path) -> None:
    """Fail immediately if a downloaded file is a 130-byte Git-LFS ASCII pointer stub."""
    if is_git_lfs_pointer(path):
        path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded Git-LFS pointer stub instead of real data for {path.name}! Use media.githubusercontent.com.")


def download_file_resumable(url: str, dest: Path, max_retries: int = 5, chunk_mb: int = 8) -> int:
    """Download file with Range resume, HEAD 403/405 fallback, 416 handling, and auto Git-LFS media redirect."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # If caller gave raw.githubusercontent.com and it turns out to be Git-LFS, auto-switch to media.githubusercontent.com!
    def _do_download(target_url: str) -> int:
        expected_size = 0
        try:
            req_head = urllib.request.Request(target_url, method="HEAD", headers={"User-Agent": "Mozilla/5.0 MorphoFlow-Pre/1.0"})
            with urllib.request.urlopen(req_head, timeout=30) as resp:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit():
                    expected_size = int(cl)
        except urllib.error.HTTPError as e:
            if e.code not in (403, 405):
                raise
        except Exception:
            expected_size = 0

        if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size and not is_git_lfs_pointer(dest):
            return expected_size

        chunk_bytes = chunk_mb * 1024 * 1024
        for attempt in range(1, max_retries + 1):
            existing = dest.stat().st_size if dest.exists() else 0
            if (expected_size > 0 and existing > expected_size) or is_git_lfs_pointer(dest):
                dest.unlink(missing_ok=True)
                existing = 0
            headers = {"User-Agent": "Mozilla/5.0 MorphoFlow-Pre/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(target_url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                    with open(dest, mode) as f:
                        while True:
                            buf = resp.read(chunk_bytes)
                            if not buf:
                                break
                            f.write(buf)
                actual = dest.stat().st_size
                if expected_size == 0 or actual == expected_size:
                    return actual
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and dest.exists() and dest.stat().st_size > 0:
                    return dest.stat().st_size
                print(f"[warn] HTTP {exc.code} attempt {attempt}/{max_retries} for {dest.name}", flush=True)
                time.sleep(min(5 * attempt, 30))
            except Exception as exc:
                print(f"[warn] attempt {attempt}/{max_retries} failed for {dest.name}: {exc}", flush=True)
                time.sleep(min(5 * attempt, 30))

        raise RuntimeError(f"Failed to download {target_url} -> {dest} (expected {expected_size} bytes)")

    nbytes = _do_download(url)
    if is_git_lfs_pointer(dest) and "raw.githubusercontent.com/" in url:
        media_url = url.replace("https://raw.githubusercontent.com/", "https://media.githubusercontent.com/media/", 1)
        print(f"[lfs-redirect] {dest.name} is Git-LFS -> retrying via media.githubusercontent.com", flush=True)
        dest.unlink(missing_ok=True)
        nbytes = _do_download(media_url)
    assert_not_git_lfs_pointer(dest)
    return nbytes


def _list_table_columns(conn: sqlite3.Connection, table: str) -> List[str]:
    cur = conn.execute(f'PRAGMA table_info("{table}")')
    return [row[1] for row in cur.fetchall()]


def _pick_first(cols: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    col_set = set(cols)
    for c in candidates:
        if c in col_set:
            return c
    # Case-insensitive fallback
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def _select_compact_cp_cols(raw_cols: Sequence[str], prefix: str) -> List[Tuple[str, str]]:
    """Select only compact core CellProfiler feature columns before SQL projection (cuts RAM/disk ~8x)."""
    selected: List[Tuple[str, str]] = []
    for raw in raw_cols:
        full = raw if raw.startswith(f"{prefix}_") else f"{prefix}_{raw}"
        canon = canonicalize_cp_column(full, compact_core=True)
        if canon is not None:
            selected.append((raw, canon))
    return selected


def _resolve_sqlite_schema(conn: sqlite3.Connection, sqlite_name: str) -> Dict[str, object]:
    """Resolve case-insensitive table names, Cytoplasm parent-bridge join keys, and compact SELECT list."""
    raw_tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    tmap = {t.lower(): t for t in raw_tables}
    for req in ("image", "nuclei", "cells", "cytoplasm"):
        if req not in tmap:
            raise RuntimeError(f"SQLite {sqlite_name} missing table '{req}' (found {raw_tables})")

    t_img, t_nuc, t_cell, t_cyto = tmap["image"], tmap["nuclei"], tmap["cells"], tmap["cytoplasm"]
    img_cols = _list_table_columns(conn, t_img)
    nuc_cols = _list_table_columns(conn, t_nuc)
    cell_cols = _list_table_columns(conn, t_cell)
    cyto_cols = _list_table_columns(conn, t_cyto)

    has_table_num = all(_pick_first(c, ["TableNumber"]) is not None for c in (img_cols, nuc_cols, cell_cols, cyto_cols))
    well_col = _pick_first(img_cols, ["Metadata_Well", "Image_Metadata_Well", "Metadata_well_position"])
    site_col = _pick_first(img_cols, ["Metadata_Site", "Image_Metadata_Site", "Metadata_Field", "ImageNumber"])
    width_col = _pick_first(img_cols, ["Width_OrigDNA", "Image_Width_OrigDNA", "Width_DNA", "Image_Width_DNA"])
    height_col = _pick_first(img_cols, ["Height_OrigDNA", "Image_Height_OrigDNA", "Height_DNA", "Image_Height_DNA"])
    if well_col is None:
        raise RuntimeError(f"No Well column in Image table of {sqlite_name}")

    nuc_x_col = _pick_first(nuc_cols, ["Nuclei_Location_Center_X", "Location_Center_X", "Nuclei_AreaShape_Center_X"])
    nuc_y_col = _pick_first(nuc_cols, ["Nuclei_Location_Center_Y", "Location_Center_Y", "Nuclei_AreaShape_Center_Y"])
    nuc_area_col = _pick_first(nuc_cols, ["Nuclei_AreaShape_Area", "AreaShape_Area"])
    nuc_obj_col = _pick_first(nuc_cols, ["ObjectNumber", "Nuclei_Number_Object_Number"])
    cell_obj_col = _pick_first(cell_cols, ["ObjectNumber", "Cells_Number_Object_Number"])
    if not all([nuc_x_col, nuc_y_col, nuc_area_col, nuc_obj_col, cell_obj_col]):
        raise RuntimeError(f"Missing core nuclear/cell key columns in {sqlite_name}")

    # Canonical pycytominer / CytoTable Cytoplasm relational bridge!
    cyto_parent_nuc = _pick_first(cyto_cols, ["Cytoplasm_Parent_Nuclei", "Parent_Nuclei"])
    cyto_parent_cell = _pick_first(cyto_cols, ["Cytoplasm_Parent_Cells", "Parent_Cells"])
    cell_parent_nuc = _pick_first(cell_cols, ["Cells_Parent_Nuclei", "Parent_Nuclei"])
    cyto_obj_col = _pick_first(cyto_cols, ["ObjectNumber", "Cytoplasm_Number_Object_Number"])

    if cyto_parent_nuc and cyto_parent_cell:
        join_mode = "cytoplasm_bridge"
    elif cell_parent_nuc and cyto_obj_col:
        join_mode = "cells_parent_nuclei"
    elif cyto_obj_col:
        join_mode = "object_number_fallback"
        print(f"[warn] {sqlite_name}: Parent_Nuclei/Cells absent; falling back to ObjectNumber join", flush=True)
    else:
        raise RuntimeError(f"Cannot establish compartment join keys in {sqlite_name}")

    tn_prefix_i = 'i."TableNumber" = ' if has_table_num else ""

    if join_mode == "cytoplasm_bridge":
        if has_table_num:
            join_clause = (
                f'FROM "{t_img}" i '
                f'JOIN "{t_cyto}" y ON i."TableNumber" = y."TableNumber" AND i."ImageNumber" = y."ImageNumber" '
                f'JOIN "{t_nuc}" n ON y."TableNumber" = n."TableNumber" AND y."ImageNumber" = n."ImageNumber" AND y."{cyto_parent_nuc}" = n."{nuc_obj_col}" '
                f'JOIN "{t_cell}" c ON y."TableNumber" = c."TableNumber" AND y."ImageNumber" = c."ImageNumber" AND y."{cyto_parent_cell}" = c."{cell_obj_col}" '
                f'WHERE y."{cyto_parent_nuc}" > 0 AND y."{cyto_parent_cell}" > 0'
            )
        else:
            join_clause = (
                f'FROM "{t_img}" i '
                f'JOIN "{t_cyto}" y ON i."ImageNumber" = y."ImageNumber" '
                f'JOIN "{t_nuc}" n ON y."ImageNumber" = n."ImageNumber" AND y."{cyto_parent_nuc}" = n."{nuc_obj_col}" '
                f'JOIN "{t_cell}" c ON y."ImageNumber" = c."ImageNumber" AND y."{cyto_parent_cell}" = c."{cell_obj_col}" '
                f'WHERE y."{cyto_parent_nuc}" > 0 AND y."{cyto_parent_cell}" > 0'
            )
    elif join_mode == "cells_parent_nuclei":
        tn_nc = 'n."TableNumber" = c."TableNumber" AND ' if has_table_num else ""
        tn_ny = 'n."TableNumber" = y."TableNumber" AND ' if has_table_num else ""
        tn_in = 'i."TableNumber" = n."TableNumber" AND ' if has_table_num else ""
        join_clause = (
            f'FROM "{t_img}" i '
            f'JOIN "{t_nuc}" n ON {tn_in}i."ImageNumber" = n."ImageNumber" '
            f'JOIN "{t_cell}" c ON {tn_nc}n."ImageNumber" = c."ImageNumber" AND c."{cell_parent_nuc}" = n."{nuc_obj_col}" '
            f'JOIN "{t_cyto}" y ON {tn_ny}n."ImageNumber" = y."ImageNumber" AND y."{cyto_obj_col}" = c."{cell_obj_col}" '
            f'WHERE c."{cell_parent_nuc}" > 0'
        )
    else:
        tn_in = 'i."TableNumber" = n."TableNumber" AND ' if has_table_num else ""
        tn_nc = 'n."TableNumber" = c."TableNumber" AND ' if has_table_num else ""
        tn_ny = 'n."TableNumber" = y."TableNumber" AND ' if has_table_num else ""
        join_clause = (
            f'FROM "{t_img}" i '
            f'JOIN "{t_nuc}" n ON {tn_in}i."ImageNumber" = n."ImageNumber" '
            f'JOIN "{t_cell}" c ON {tn_nc}n."ImageNumber" = c."ImageNumber" AND n."{nuc_obj_col}" = c."{cell_obj_col}" '
            f'JOIN "{t_cyto}" y ON {tn_ny}n."ImageNumber" = y."ImageNumber" AND n."{nuc_obj_col}" = y."{cyto_obj_col}" '
            f'WHERE 1=1'
        )

    nuc_feats = _select_compact_cp_cols(nuc_cols, "Nuclei")
    cell_feats = _select_compact_cp_cols(cell_cols, "Cells")
    cyto_feats = _select_compact_cp_cols(cyto_cols, "Cytoplasm")

    select_parts = [
        f'i."{well_col}" AS meta_well',
        f'i."{site_col}" AS meta_site' if site_col else 'i."ImageNumber" AS meta_site',
        'i."TableNumber" AS meta_table_num' if has_table_num else "'0' AS meta_table_num",
        'i."ImageNumber" AS meta_image_num',
        f'n."{nuc_obj_col}" AS meta_obj_num',
        f'n."{nuc_x_col}" AS _raw_nuc_x_px',
        f'n."{nuc_y_col}" AS _raw_nuc_y_px',
        f'n."{nuc_area_col}" AS _raw_nuc_area_px',
    ]
    if width_col and height_col:
        select_parts.extend([f'i."{width_col}" AS _fov_w_px', f'i."{height_col}" AS _fov_h_px'])

    seen_aliases = set()
    for tbl_alias, feat_list in [("n", nuc_feats), ("c", cell_feats), ("y", cyto_feats)]:
        for raw_c, canon_c in feat_list:
            if canon_c not in seen_aliases:
                select_parts.append(f'{tbl_alias}."{raw_c}" AS "{canon_c}"')
                seen_aliases.add(canon_c)

    return {
        "t_img": t_img,
        "well_col": well_col,
        "has_table_num": has_table_num,
        "join_mode": join_mode,
        "select_sql": ", ".join(select_parts),
        "join_clause": join_clause,
    }


def _compute_fov_equal_weights(df_meta: pd.DataFrame) -> np.ndarray:
    """Hierarchical well/FOV-equalized control weights: w_i = 1 / (W_ctrl * F_w * n_{w,f})."""
    well_s = df_meta["meta_well"].astype(str)
    fov_key = df_meta["meta_table_num"].astype(str) + "_" + df_meta["meta_image_num"].astype(str)
    n_wells = max(int(well_s.nunique()), 1)
    fovs_per_well = fov_key.groupby(well_s).transform("nunique").to_numpy(dtype=np.float64)
    cells_per_fov = fov_key.groupby(fov_key).transform("size").to_numpy(dtype=np.float64)
    w = 1.0 / np.maximum(n_wells * fovs_per_well * cells_per_fov, 1.0)
    return w


def _prepare_raw_chunk(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], List[str]]:
    """Collapse multi-angle textures and split strictly disjoint (anchor_df, cp_core_df)."""
    df = collapse_angle_averaged_textures(df)
    anchor_df, anchor_src_map = extract_physical_anchors(df)
    excluded_cp = set(anchor_src_map.values())
    cp_cols = sorted(
        c for c in df.columns
        if not (c.startswith("_raw_") or c.startswith("_fov_") or c.startswith("meta_"))
        and (c not in excluded_cp)
        and (canonicalize_cp_column(c, compact_core=True) is not None)
    )
    feat_raw = pd.concat([anchor_df, df[cp_cols]], axis=1)
    feat_raw = feat_raw.loc[:, ~feat_raw.columns.duplicated()]
    norm_cols = [c for c in feat_raw.columns if c != "anchor_lyso_perinuclear"]
    return df, feat_raw, anchor_src_map, norm_cols


def stream_sqlite_to_parquet(
    sqlite_path: Path,
    plate_id: str,
    cohort: str,
    platemap_df: pd.DataFrame,
    out_parquet: Path,
    um_per_px: float,
    fov_w_px_default: float = 1080.0,
    fov_h_px_default: float = 1080.0,
    fov_chunk_size: int = 64,
    max_cells_per_well: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Two-pass FOV-chunked SQLite -> ZSTD-6 Parquet streaming (<2 GB RAM peak)."""
    pm = platemap_df.copy()
    pm["meta_well"] = pm["meta_well"].map(canonicalize_well)
    if "meta_is_control" not in pm.columns:
        raise RuntimeError("platemap_df MUST supply boolean column 'meta_is_control'")
    if pm["meta_well"].duplicated().any():
        raise RuntimeError(f"Duplicate wells in platemap for {plate_id}")
    pm["meta_is_control"] = pm["meta_is_control"].fillna(False).astype(bool)
    ctrl_wells = set(pm.loc[pm["meta_is_control"], "meta_well"].tolist())
    if not ctrl_wells:
        raise RuntimeError(f"Zero negative-control wells identified in platemap for {plate_id}")

    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        sch = _resolve_sqlite_schema(conn, sqlite_path.name)
        t_img = str(sch["t_img"])
        well_col = str(sch["well_col"])
        has_tn = bool(sch["has_table_num"])

        # Enumerate all (TableNumber, ImageNumber, well) rows from Image table
        if has_tn:
            img_idx = pd.read_sql_query(
                f'SELECT DISTINCT "TableNumber" AS tn, "ImageNumber" AS img, "{well_col}" AS raw_well FROM "{t_img}"',
                conn,
            )
        else:
            img_idx = pd.read_sql_query(
                f'SELECT DISTINCT 0 AS tn, "ImageNumber" AS img, "{well_col}" AS raw_well FROM "{t_img}"',
                conn,
            )
        img_idx["meta_well"] = img_idx["raw_well"].map(canonicalize_well)
        img_idx["is_ctrl"] = img_idx["meta_well"].isin(ctrl_wells)

        # ---- PASS 1: Query ONLY negative-control FOVs to fit zero-leakage control Soft-MAD stats ----
        ctrl_img_rows = img_idx[img_idx["is_ctrl"]]
        if len(ctrl_img_rows) == 0:
            raise RuntimeError(f"No control FOVs matched in SQLite {sqlite_path.name} (expected {sorted(ctrl_wells)[:5]})")

        ctrl_raw_wells = sorted(ctrl_img_rows["raw_well"].dropna().unique().tolist())
        placeholders = ",".join("?" for _ in ctrl_raw_wells)
        ctrl_query = f'SELECT {sch["select_sql"]} {sch["join_clause"]} AND i."{well_col}" IN ({placeholders})'
        df_ctrl = pd.read_sql_query(ctrl_query, conn, params=ctrl_raw_wells)
        # Drop degenerate cells with non-finite nuclear centroids/area
        valid_ctrl = (
            np.isfinite(pd.to_numeric(df_ctrl["_raw_nuc_x_px"], errors="coerce"))
            & np.isfinite(pd.to_numeric(df_ctrl["_raw_nuc_y_px"], errors="coerce"))
            & (pd.to_numeric(df_ctrl["_raw_nuc_area_px"], errors="coerce") > 0)
        )
        df_ctrl = df_ctrl.loc[valid_ctrl].reset_index(drop=True)
        df_ctrl["meta_well"] = df_ctrl["meta_well"].map(canonicalize_well)

        # Verify zero duplicate (TableNumber, ImageNumber, ObjectNumber) post-join
        if df_ctrl.duplicated(subset=["meta_table_num", "meta_image_num", "meta_obj_num"]).any():
            raise RuntimeError(f"Duplicate cell keys after SQLite join ({sch['join_mode']}) in {plate_id}")

        df_ctrl, ctrl_feat_raw, anchor_src_map, norm_cols = _prepare_raw_chunk(df_ctrl)
        pre_transforms = {c: infer_cp_pre_transform(c) for c in norm_cols}
        ctrl_weights = _compute_fov_equal_weights(df_ctrl)
        ctrl_stats = fit_softmad_control_stats(
            ctrl_df=ctrl_feat_raw,
            feature_cols=norm_cols,
            pre_transforms=pre_transforms,
            ctrl_weights=ctrl_weights,
        )
        # Median control well cell count for Module 1 UOT cytotoxicity survival ratio
        ctrl_well_counts = df_ctrl.groupby("meta_well").size()
        median_ctrl_well_n = float(max(ctrl_well_counts.median(), 1.0))

        # ---- Pre-scan well total valid counts across plate (lightweight SQL COUNT) for UOT survival ratio ----
        if has_tn:
            well_cnt_df = pd.read_sql_query(
                f'SELECT i."{well_col}" AS raw_well, COUNT(*) AS n_cells {sch["join_clause"]} GROUP BY i."{well_col}"',
                conn,
            )
        else:
            well_cnt_df = pd.read_sql_query(
                f'SELECT i."{well_col}" AS raw_well, COUNT(*) AS n_cells {sch["join_clause"]} GROUP BY i."{well_col}"',
                conn,
            )
        well_cnt_df["meta_well"] = well_cnt_df["raw_well"].map(canonicalize_well)
        well_count_map = well_cnt_df.groupby("meta_well")["n_cells"].sum().to_dict()
        # Multi-TableNumber safe FOV count per well
        fovs_per_well_map = img_idx.drop_duplicates(["tn", "img"]).groupby("meta_well").size().to_dict()

        # ---- PASS 2: Stream FOV chunks (grouped by well so whole wells stay contiguous) -> ParquetWriter ----
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        tmp_pq = out_parquet.with_suffix(".parquet.tmp")
        writer: Optional[pq.ParquetWriter] = None
        fixed_arrow_schema: Optional[pa.Schema] = None
        schema_cols_order: Optional[List[str]] = None

        rng = np.random.default_rng(seed)
        all_raw_wells = sorted(img_idx["raw_well"].dropna().unique().tolist())
        # Chunk wells (~8-16 wells per batch, ~64-128 FOVs) -> <1.5 GB RAM peak!
        wells_per_batch = max(1, fov_chunk_size // 8)

        total_cells = 0
        total_ctrl_cells = 0
        total_unmatched_cells = 0
        fov_w_observed = fov_w_px_default
        fov_h_observed = fov_h_px_default
        wells_seen = set()
        fovs_seen = set()

        try:
            for start in range(0, len(all_raw_wells), wells_per_batch):
                batch_wells = all_raw_wells[start : start + wells_per_batch]
                ph = ",".join("?" for _ in batch_wells)
                q = f'SELECT {sch["select_sql"]} {sch["join_clause"]} AND i."{well_col}" IN ({ph})'
                chunk = pd.read_sql_query(q, conn, params=batch_wells)
                if len(chunk) == 0:
                    continue

                valid = (
                    np.isfinite(pd.to_numeric(chunk["_raw_nuc_x_px"], errors="coerce"))
                    & np.isfinite(pd.to_numeric(chunk["_raw_nuc_y_px"], errors="coerce"))
                    & (pd.to_numeric(chunk["_raw_nuc_area_px"], errors="coerce") > 0)
                )
                chunk = chunk.loc[valid].reset_index(drop=True)
                if len(chunk) == 0:
                    continue
                if chunk.duplicated(subset=["meta_table_num", "meta_image_num", "meta_obj_num"]).any():
                    raise RuntimeError(f"Duplicate cell keys in chunk of {plate_id}")

                chunk, chunk_feat_raw, _, _ = _prepare_raw_chunk(chunk)
                # Ensure identical column alignment to Pass 1 norm_cols
                for missing_c in norm_cols:
                    if missing_c not in chunk_feat_raw.columns:
                        chunk_feat_raw[missing_c] = np.nan

                # Compute 10D pure-geometric c_env + qc_border_dist_um on 100% of FOV nuclei BEFORE any subsampling!
                env_keys = (*ENV_COLUMNS_10D, "qc_border_dist_um")
                env_buffers = {k: np.empty(len(chunk), dtype=np.float32) for k in env_keys}
                fov_n_cells = np.empty(len(chunk), dtype=np.int32)
                w_arr = chunk["_fov_w_px"].to_numpy() if "_fov_w_px" in chunk.columns else None
                h_arr = chunk["_fov_h_px"].to_numpy() if "_fov_h_px" in chunk.columns else None

                for (tn_val, img_val), grp in chunk.groupby(["meta_table_num", "meta_image_num"], sort=False):
                    idx = grp.index.to_numpy()
                    fov_n_cells[idx] = len(idx)
                    fovs_seen.add((str(tn_val), int(img_val)))
                    fw = float(w_arr[idx[0]]) if (w_arr is not None and np.isfinite(w_arr[idx[0]])) else fov_w_px_default
                    fh = float(h_arr[idx[0]]) if (h_arr is not None and np.isfinite(h_arr[idx[0]])) else fov_h_px_default
                    fov_w_observed, fov_h_observed = fw, fh
                    env_fov = compute_physical_c_env_fov(
                        grp["_raw_nuc_x_px"].to_numpy(),
                        grp["_raw_nuc_y_px"].to_numpy(),
                        grp["_raw_nuc_area_px"].to_numpy(),
                        fw,
                        fh,
                        um_per_px,
                    )
                    for k, vals in env_fov.items():
                        env_buffers[k][idx] = vals

                env_df = pd.DataFrame(env_buffers, index=chunk.index)

                # Apply Pass-1 control-only C1 Soft-MAD transform
                norm_df = transform_with_softmad_stats(chunk_feat_raw, norm_cols, ctrl_stats)
                norm_df["anchor_lyso_perinuclear"] = np.full(len(chunk), np.nan, dtype=np.float32)

                # 4D photometrically invariant raw geometry for Module 2 SetContextCalibrator
                raw_ecc = np.clip(
                    pd.to_numeric(chunk_feat_raw["anchor_nuclei_eccentricity"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float32),
                    1e-4, 1.0 - 1e-4,
                )
                raw_sol = np.clip(
                    pd.to_numeric(chunk_feat_raw["anchor_nuclei_solidity"], errors="coerce").fillna(0.95).to_numpy(dtype=np.float32),
                    1e-4, 1.0 - 1e-4,
                )
                pack = np.clip(env_df["env_nuclear_packing_frac"].fillna(0.5).to_numpy(dtype=np.float32), 1e-4, 1.0)
                raw_nuc_um2 = np.clip(chunk["_raw_nuc_area_px"].to_numpy(dtype=np.float32) * (um_per_px**2), 1.0, None)
                raw_geom_df = pd.DataFrame(
                    {
                        "raw_geom_eccentricity": raw_ecc,
                        "raw_geom_solidity": raw_sol,
                        "raw_geom_log_voronoi_over_nuc": (-np.log(pack)).astype(np.float32),
                        "raw_geom_nuc_area_um2_log": np.log1p(raw_nuc_um2).astype(np.float32),
                    },
                    index=chunk.index,
                )

                # Metadata + UOT survival ratio + FOV-equal weight
                canon_wells = chunk["meta_well"].map(canonicalize_well)
                wells_seen.update(canon_wells.unique().tolist())
                well_n_arr = canon_wells.map(lambda w: int(well_count_map.get(w, 1))).to_numpy(dtype=np.int32)
                fovs_w_arr = canon_wells.map(lambda w: int(fovs_per_well_map.get(w, 1))).to_numpy(dtype=np.float32)
                fov_wt_arr = (1.0 / np.maximum(fovs_w_arr * fov_n_cells.astype(np.float32), 1.0)).astype(np.float32)
                surv_ratio_arr = (well_n_arr.astype(np.float32) / np.float32(median_ctrl_well_n)).astype(np.float32)

                meta = pd.DataFrame(
                    {
                        "meta_cohort": cohort,
                        "meta_plate_id": plate_id,
                        "meta_well": canon_wells,
                        "meta_site": chunk["meta_site"].astype(str),
                        "meta_table_num": chunk["meta_table_num"].astype(str),
                        "meta_image_num": chunk["meta_image_num"].astype(np.int32),
                        "meta_obj_num": chunk["meta_obj_num"].astype(np.int32),
                        "meta_fov_n_cells": fov_n_cells,
                        "meta_well_n_cells": well_n_arr,
                        "meta_fov_weight": fov_wt_arr,
                        "meta_well_survival_ratio": surv_ratio_arr,
                    },
                    index=chunk.index,
                )
                meta = meta.merge(pm, on="meta_well", how="left", validate="many_to_one")
                meta.index = chunk.index
                unmatched = int(meta["meta_is_control"].isna().sum())
                total_unmatched_cells += unmatched
                meta["meta_is_control"] = meta["meta_is_control"].fillna(False).astype(bool)

                out_chunk = pd.concat([meta, raw_geom_df, env_df, norm_df], axis=1)

                # Optional post-c_env subsampling ONLY AFTER full-FOV c_env & control stats are finalized
                if max_cells_per_well is not None:
                    keep_idx = []
                    for _, wgrp in out_chunk.groupby("meta_well", sort=True):
                        if len(wgrp) > max_cells_per_well:
                            keep_idx.append(rng.choice(wgrp.index.to_numpy(), size=max_cells_per_well, replace=False))
                        else:
                            keep_idx.append(wgrp.index.to_numpy())
                    out_chunk = out_chunk.loc[np.sort(np.concatenate(keep_idx))].reset_index(drop=True)

                if schema_cols_order is None:
                    schema_cols_order = list(out_chunk.columns)
                    # Build explicit fixed Arrow schema so all-null batches (e.g., DMSO meta_smiles) NEVER crash ParquetWriter!
                    fields = []
                    int_cols = {"meta_image_num", "meta_obj_num", "meta_fov_n_cells", "meta_well_n_cells"}
                    bool_cols = {"meta_is_control"}
                    float_meta = {"meta_fov_weight", "meta_well_survival_ratio", "meta_dose_uM", "meta_timepoint_h", "meta_seeding_density"}
                    for col_name in schema_cols_order:
                        if col_name in bool_cols:
                            fields.append(pa.field(col_name, pa.bool_()))
                        elif col_name in int_cols:
                            fields.append(pa.field(col_name, pa.int32()))
                        elif col_name in float_meta or not col_name.startswith("meta_"):
                            fields.append(pa.field(col_name, pa.float32()))
                        else:
                            fields.append(pa.field(col_name, pa.string()))
                    fixed_arrow_schema = pa.schema(fields)
                else:
                    out_chunk = out_chunk[schema_cols_order]

                # Enforce string dtype on string meta cols to prevent null-type coercion
                for f in fixed_arrow_schema:
                    if pa.types.is_string(f.type):
                        out_chunk[f.name] = out_chunk[f.name].fillna("").astype(str)
                    elif pa.types.is_float32(f.type):
                        out_chunk[f.name] = pd.to_numeric(out_chunk[f.name], errors="coerce").astype(np.float32)

                table = pa.Table.from_pandas(out_chunk, schema=fixed_arrow_schema, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(tmp_pq, fixed_arrow_schema, compression="zstd", compression_level=6)
                writer.write_table(table)

                total_cells += len(out_chunk)
                total_ctrl_cells += int(out_chunk["meta_is_control"].sum())
        except Exception:
            if writer is not None:
                writer.close()
                writer = None
            tmp_pq.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.close()

        if total_cells == 0 or not tmp_pq.exists():
            raise RuntimeError(f"Zero cells written for plate {plate_id}")
        matched_frac = 1.0 - (total_unmatched_cells / max(total_cells, 1))
        if matched_frac < 0.95:
            raise RuntimeError(f"Platemap well match rate too low ({matched_frac:.3f}) for {plate_id}")

        # Verify Parquet readback before atomic rename
        meta_check = pq.read_metadata(tmp_pq)
        if meta_check.num_rows != total_cells:
            raise RuntimeError(f"Parquet row mismatch: wrote {total_cells}, read {meta_check.num_rows}")
        os.replace(tmp_pq, out_parquet)

        h = hashlib.sha256()
        with open(out_parquet, "rb") as f:
            for buf in iter(lambda: f.read(1 << 20), b""):
                h.update(buf)

        return {
            "plate_id": plate_id,
            "cohort": cohort,
            "join_mode": sch["join_mode"],
            "n_cells": int(total_cells),
            "n_ctrl_cells": int(total_ctrl_cells),
            "n_wells": int(len(wells_seen)),
            "n_fovs": int(len(fovs_seen)),
            "platemap_matched_frac": round(matched_frac, 4),
            "n_cp_features_disjoint": int(len([c for c in norm_cols if not c.startswith(("anchor_", "sens_"))])),
            "anchor_source_map": anchor_src_map,
            "um_per_px": float(um_per_px),
            "fov_w_px": float(fov_w_observed),
            "fov_h_px": float(fov_h_observed),
            "median_ctrl_well_n": float(median_ctrl_well_n),
            "parquet_mb": round(out_parquet.stat().st_size / 1e6, 2),
            "sha256": h.hexdigest(),
            "anchor_ctrl_stats": {k: ctrl_stats[k] for k in ctrl_stats if k.startswith("anchor_")},
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-pass streaming CellProfiler SQLite -> ZSTD Parquet.")
    parser.add_argument("--sqlite-url", type=str, default=None)
    parser.add_argument("--sqlite-local", type=Path, default=None)
    parser.add_argument("--platemap-csv", type=Path, default=None, help="Pre-built canonical platemap CSV")
    parser.add_argument("--manifest-dir", type=Path, default=None, help="S3 platemap dir with barcode_platemap.csv")
    parser.add_argument("--plate-id", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--um-per-px", type=float, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--out-parquet", type=Path, required=True)
    parser.add_argument("--keep-sqlite", action="store_true")
    parser.add_argument("--max-cells-per-well", type=int, default=None)
    args = parser.parse_args()

    if args.platemap_csv is not None:
        platemap_df = pd.read_csv(args.platemap_csv)
    elif args.manifest_dir is not None:
        platemap_df = load_plate_metadata(args.cohort, args.plate_id, args.manifest_dir)
    else:
        raise ValueError("Must supply either --platemap-csv or --manifest-dir")

    downloaded = False
    if args.sqlite_local is not None:
        sqlite_path = args.sqlite_local
    elif args.sqlite_url is not None:
        sqlite_path = args.scratch_dir / f"{args.plate_id}.sqlite"
        t0 = time.time()
        nbytes = download_file_resumable(args.sqlite_url, sqlite_path)
        print(f"[download] {args.plate_id}.sqlite ({nbytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s", flush=True)
        downloaded = True
    else:
        raise ValueError("Must supply either --sqlite-url or --sqlite-local")

    try:
        t1 = time.time()
        summary = stream_sqlite_to_parquet(
            sqlite_path=sqlite_path,
            plate_id=args.plate_id,
            cohort=args.cohort,
            platemap_df=platemap_df,
            out_parquet=args.out_parquet,
            um_per_px=args.um_per_px,
            max_cells_per_well=args.max_cells_per_well,
        )
        summary["extract_sec"] = round(time.time() - t1, 1)
        args.out_parquet.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if downloaded and (not args.keep_sqlite) and sqlite_path.exists():
            sqlite_path.unlink()
            print(f"[cleanup] unlinked transient {sqlite_path}", flush=True)


if __name__ == "__main__":
    main()
