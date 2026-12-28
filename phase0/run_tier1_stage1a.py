"""Resumable Stratified Tier-1 Single-Cell Streaming Batch Driver.

Key operational safeguards:
- `select_cpg0004_stage1a`: picks `n_platemaps x reps_per_platemap` (default 12 x 2 = 24 plates) so EVERY
  selected LINCS compound-dose has >=2 cross-plate single-cell replicates for Gate 0.3 & Leave-Plate-Out!
- `select_cpg0000_stage1a`: includes 2 replicate plates at same density (100) + density 80/120 for A549 compound,
  enforces strict quota assertion (`len(sub) >= k`), hard-excludes Mitotracker anomalies, and records explicit
  AGP-masking flag on U2OS CRISPR 144h WGA-anomaly plates!
- Only unlinks transient SQLite on VERIFIED success (preserves partial download for resume on transient network failure!).
- Reads max_abs_softmad_z from `go_nogo_gates.yaml`, checks disk headroom >= 60 GB * workers, caps PyArrow CPU threads.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import pyarrow as pa
import yaml

try:
    from .platemap_parser import load_plate_metadata
    from .stream_sqlite_plate import download_file_resumable, stream_sqlite_to_parquet
    from .verify_phase0_data import check_tier1_plate_parquet
except ImportError:
    from platemap_parser import load_plate_metadata
    from stream_sqlite_plate import download_file_resumable, stream_sqlite_to_parquet
    from verify_phase0_data import check_tier1_plate_parquet


def select_cpg0000_stage1a(manifest_dir: Path, smoke_only: bool = False) -> List[Dict[str, object]]:
    """Select stratified clean U2OS + A549 plates across compound/crispr/orf (zero Mitotracker anomalies)."""
    idx = pd.read_csv(manifest_dir / "sqlite_plate_index.csv")
    rows = []
    for _, r in idx.iterrows():
        pid = str(r["plate_id"])
        pm = load_plate_metadata("cpg0000_cpjump1", pid, manifest_dir)
        rows.append(
            {
                "cohort": "cpg0000_cpjump1",
                "plate_id": pid,
                "url": str(r["url"]),
                "size_bytes": int(r["size_bytes"]),
                "cell_line": str(pm["meta_cell_line"].iloc[0]),
                "pert_type": str(pm["meta_pert_type"].iloc[0]),
                "time_h": int(pm["meta_timepoint_h"].iloc[0]),
                "density": int(pm["meta_seeding_density"].iloc[0]),
                "anomaly": str(pm["meta_anomaly"].iloc[0]),
                "mask_agp_in_loco": str(pm["meta_anomaly"].iloc[0]).lower() in ("wga", "phalloidin"),
            }
        )
    df = pd.DataFrame(rows)
    df = df[df["anomaly"].str.lower() != "mitotracker"].copy()

    quotas = [
        ("A549", "compound", 48, "none", 1 if smoke_only else 4),
        ("U2OS", "compound", 48, "none", 1 if smoke_only else 2),
        ("A549", "crispr", 144, "none", 0 if smoke_only else 2),
        ("U2OS", "crispr", 144, "WGA", 0 if smoke_only else 2),
        ("A549", "orf", 48, "none", 0 if smoke_only else 2),
        ("U2OS", "orf", 48, "none", 0 if smoke_only else 2),
    ]
    selected: List[Dict[str, object]] = []
    for cl, pt, th, anom, k in quotas:
        if k <= 0:
            continue
        sub = df[
            (df["cell_line"] == cl)
            & (df["pert_type"] == pt)
            & (df["time_h"] == th)
            & (df["anomaly"].str.lower() == anom.lower())
        ].sort_values(["density", "plate_id"])
        if len(sub) < k:
            raise RuntimeError(f"CPJUMP1 quota shortfall for ({cl},{pt},{th}h,{anom}): needed {k}, found {len(sub)}")
        if (cl, pt, k) == ("A549", "compound", 4):
            # Pick 2 replicates at density 100 + 1 at min density (80) + 1 at max density (120)
            d100 = sub[sub["density"] == 100].head(2)
            dlo = sub[sub["density"] == sub["density"].min()].head(1)
            dhi = sub[sub["density"] == sub["density"].max()].head(1)
            picked = pd.concat([d100, dlo, dhi]).drop_duplicates("plate_id")
            if len(picked) < 4:
                rem = sub[~sub["plate_id"].isin(set(picked["plate_id"]))].head(4 - len(picked))
                picked = pd.concat([picked, rem])
            sub = picked.head(4)
        else:
            sub = sub.head(k)
        selected.extend(sub.to_dict(orient="records"))
    return selected


def select_cpg0004_stage1a(
    manifest_dir: Path,
    n_platemaps: int = 12,
    reps_per_platemap: int = 2,
    smoke_only: bool = False,
) -> List[Dict[str, object]]:
    """Select n_platemaps x reps_per_platemap LINCS plates so every compound-dose has >=2 cross-plate replicates."""
    idx = pd.read_csv(manifest_dir / "sqlite_plate_index.csv")
    bc = pd.read_csv(manifest_dir / "barcode_platemap.csv")
    merged = idx.merge(bc, left_on="plate_id", right_on="Assay_Plate_Barcode", how="inner")
    merged = merged.sort_values(["Plate_Map_Name", "plate_id"]).reset_index(drop=True)

    pm_counts = merged.groupby("Plate_Map_Name").size()
    eligible_pms = sorted(pm_counts[pm_counts >= (1 if smoke_only else reps_per_platemap)].index.tolist())
    k_pm = 1 if smoke_only else min(n_platemaps, len(eligible_pms))
    k_rep = 1 if smoke_only else reps_per_platemap

    chosen_frames = []
    for pm_name in eligible_pms[:k_pm]:
        chosen_frames.append(merged[merged["Plate_Map_Name"] == pm_name].head(k_rep))
    chosen = pd.concat(chosen_frames, ignore_index=True)

    return [
        {
            "cohort": "cpg0004_lincs_sc",
            "plate_id": str(r["plate_id"]),
            "url": str(r["url"]),
            "size_bytes": int(r["size_bytes"]),
            "cell_line": "A549",
            "pert_type": "compound",
            "platemap": str(r["Plate_Map_Name"]),
        }
        for _, r in chosen.iterrows()
    ]


def process_one_plate(
    spec: Dict[str, object],
    data_root: Path,
    reg: Dict[str, object],
    max_abs_z: float,
) -> Tuple[str, str, Dict[str, object]]:
    cohort = str(spec["cohort"])
    plate_id = str(spec["plate_id"])
    cfg = reg["tier1_single_cell"][cohort]
    um_per_px = float(cfg["um_per_px"])

    manifest_dir = data_root / "manifests" / "tier1_platemaps" / cohort
    out_dir = data_root / cfg["persistent_dir"]
    out_pq = out_dir / f"{plate_id}.parquet"
    sum_json = out_dir / f"{plate_id}.summary.json"
    scratch_dir = data_root / "scratch_tmp"
    sqlite_path = scratch_dir / f"{cohort}_{plate_id}.sqlite"

    if out_pq.exists() and sum_json.exists():
        ok, errs = check_tier1_plate_parquet(out_pq, max_abs_z=max_abs_z)
        if ok:
            print(f"[skip-verified] {cohort}/{plate_id} already verified", flush=True)
            return plate_id, "CACHED_PASS", json.loads(sum_json.read_text())
        print(f"[re-ingest] {cohort}/{plate_id} failed verify ({errs[:2]}); re-streaming", flush=True)
        out_pq.unlink(missing_ok=True)

    t0 = time.time()
    platemap_df = load_plate_metadata(cohort, plate_id, manifest_dir)
    # Sanity check converted dose scale on compound plates
    if str(platemap_df["meta_pert_type"].iloc[0]) == "compound":
        pos_d = platemap_df.loc[~platemap_df["meta_is_control"], "meta_dose_uM"]
        pos_d = pos_d[pos_d > 0]
        if len(pos_d) > 0:
            med_d = float(pos_d.median())
            if not (0.01 <= med_d <= 100.0):
                raise RuntimeError(f"Abnormal median dose {med_d} uM on {cohort}/{plate_id} (unit conversion check!)")

    nbytes = download_file_resumable(str(spec["url"]), sqlite_path)
    t_dl = time.time() - t0
    print(f"[dl-ok] {cohort}/{plate_id} ({nbytes / 1e9:.2f} GB) in {t_dl:.1f}s", flush=True)

    t1 = time.time()
    summary = stream_sqlite_to_parquet(
        sqlite_path=sqlite_path,
        plate_id=plate_id,
        cohort=cohort,
        platemap_df=platemap_df,
        out_parquet=out_pq,
        um_per_px=um_per_px,
    )
    summary["download_sec"] = round(t_dl, 1)
    summary["extract_sec"] = round(time.time() - t1, 1)
    summary["mask_agp_in_loco"] = bool(spec.get("mask_agp_in_loco", False))

    ok, errs = check_tier1_plate_parquet(out_pq, max_abs_z=max_abs_z)
    summary["verify_pass"] = ok
    summary["verify_errors"] = errs
    if not ok:
        out_pq.unlink(missing_ok=True)
        raise RuntimeError(f"Plate {plate_id} failed Tier-1 verification: {errs}")

    # Only unlink SQLite AFTER verified Parquet write succeeds (preserves resume on transient failure!)
    sqlite_path.unlink(missing_ok=True)
    sum_json.write_text(json.dumps(summary, indent=2))
    print(
        f"[PASS] {cohort}/{plate_id}: {summary['n_cells']} cells, {summary['parquet_mb']} MB, "
        f"join={summary['join_mode']}, dl={summary['download_sec']}s, ext={summary['extract_sec']}s",
        flush=True,
    )
    return plate_id, "PASS", summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified resumable Tier-1 single-cell streaming batch driver.")
    parser.add_argument("--registry-yaml", type=Path, required=True)
    parser.add_argument("--gates-yaml", type=Path, required=True)
    parser.add_argument("--cohort", type=str, default="both", choices=["both", "cpg0000_cpjump1", "cpg0004_lincs_sc"])
    parser.add_argument("--n-lincs-platemaps", type=int, default=12)
    parser.add_argument("--lincs-reps", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--clean-scratch", action="store_true")
    args = parser.parse_args()

    pa.set_cpu_count(4)
    workers = min(max(1, args.workers), 2)
    reg = yaml.safe_load(args.registry_yaml.read_text())
    gates = yaml.safe_load(args.gates_yaml.read_text())["phase0"]
    max_abs_z = float(gates["gate_0_2_harmonization"]["max_abs_softmad_z"])
    data_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", reg["storage_root"]))
    scratch_dir = data_root / "scratch_tmp"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    if args.clean_scratch:
        for f in scratch_dir.glob("*.sqlite"):
            f.unlink(missing_ok=True)

    free_gb = shutil.disk_usage(scratch_dir).free / 1e9
    if free_gb < 60.0 * workers:
        raise RuntimeError(f"Insufficient scratch headroom: {free_gb:.1f} GB < {60.0 * workers:.1f} GB")

    manifest_root = data_root / "manifests" / "tier1_platemaps"
    plan: List[Dict[str, object]] = []
    if args.cohort in ("both", "cpg0000_cpjump1"):
        plan.extend(select_cpg0000_stage1a(manifest_root / "cpg0000_cpjump1", smoke_only=args.smoke_only))
    if args.cohort in ("both", "cpg0004_lincs_sc"):
        plan.extend(
            select_cpg0004_stage1a(
                manifest_root / "cpg0004_lincs_sc",
                n_platemaps=args.n_lincs_platemaps,
                reps_per_platemap=args.lincs_reps,
                smoke_only=args.smoke_only,
            )
        )

    # Process smallest plates first so early real-SQLite smoke feedback arrives fastest
    plan.sort(key=lambda x: int(x.get("size_bytes", 0)))
    tag = "smoke" if args.smoke_only else args.cohort
    plan_path = data_root / "manifests" / f"tier1_stage1a_plan_{tag}.json"
    plan_path.write_text(json.dumps(plan, indent=2))
    print(f"[plan] {len(plan)} plates scheduled (workers={workers}, scratch_free={free_gb:.0f} GB)", flush=True)

    results, failures = {}, {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_one_plate, spec, data_root, reg, max_abs_z): spec["plate_id"] for spec in plan}
        for fut in concurrent.futures.as_completed(futs):
            pid = str(futs[fut])
            try:
                _, st, summary = fut.result()
                results[pid] = {"status": st, "n_cells": summary["n_cells"], "parquet_mb": summary["parquet_mb"]}
            except Exception as exc:
                print(f"[FAIL] {pid}: {exc}", flush=True)
                failures[pid] = str(exc)

    rep_path = data_root / "manifests" / f"tier1_stage1a_report_{tag}.json"
    rep_path.write_text(json.dumps({"passed": results, "failed": failures}, indent=2))
    print(f"[SUMMARY] Passed={len(results)}/{len(plan)}, Failed={len(failures)}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
