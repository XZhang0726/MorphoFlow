"""Tier 2 (Well-Level), Tier 3 (Quarantined Priors), and Air-Gapped Validation Ingestion (MorphoFlow-Pre 1.0).

Key ingestion safeguards:
- Strict physical Air-Gap directory `airgapped_eval_only/{lincs_l1000, gse309480_rna}` + `AIRGAP_LOCK.json`
  completely outside tier1/tier2/tier3!
- Downloads official `GSE92742_Broad_LINCS_gene_info.txt.gz` -> extracts `l1000_lm_978.txt` + `l1000_bing_10174.txt`.
- Downloads `hgnc_complete_set.txt` -> deterministically parses cytogenetic bands (`Xq28`, `Yp11.31`, `mitochondria`)
  into canonical `hgnc_ensembl_chrom_map.tsv` (`ensembl_id, symbol, chrom, locus_group`).
- DepMap 24Q4 & 24Q2 quarantine: fixed IDs (`ES2=ACH-000906`, `HCC44=ACH-000667`), alphanumeric name matching
  (catches `U-2 OS`, `HELA_S3`), mandatory removal assertions on fresh AND cached loads, vectorized float32
  conversion, `gene_symbol_entrez_map.json`, and separate `OmicsExpression_benchmark_basal_only.parquet`.
- Git-LFS safe `media.githubusercontent.com` URLs + zero silent `try/except` swallowing on mandatory assets.
- `RxRx3-core` clean whitelist (metadata + OpenPhenom embeddings + CellProfiler parquet if present; zero 18GB image shards).
- `cpg0004` LINCS Cell Painting well-level consensus profiles ingested alongside S3 platemaps.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import yaml

try:
    from .stream_sqlite_plate import download_file_resumable
except ImportError:
    from stream_sqlite_plate import download_file_resumable


CHROM_BAND_RE = re.compile(r"^([0-9]{1,2}|X|Y)", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_json(url: str, timeout: int = 30) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 MorphoFlow-Pre/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_s3_keys(s3_base: str, prefix: str) -> List[Dict[str, object]]:
    keys: List[Dict[str, object]] = []
    token: Optional[str] = None
    while True:
        qs = f"list-type=2&prefix={urllib.parse.quote(prefix, safe='/')}"
        if token:
            qs += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        url = f"{s3_base}/?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "MorphoFlow-Pre/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for elem in root.findall("s3:Contents", ns):
            k = elem.findtext("s3:Key", default="", namespaces=ns)
            sz = int(elem.findtext("s3:Size", default="0", namespaces=ns))
            keys.append({"key": k, "size": sz})
        if root.findtext("s3:IsTruncated", default="false", namespaces=ns).lower() != "true":
            break
        token = root.findtext("s3:NextContinuationToken", default="", namespaces=ns)
        if not token:
            break
    return keys


def _norm_cell_name(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(val).upper().split("_")[0])


def parse_hgnc_chrom_map(hgnc_txt: Path, out_tsv: Path) -> Dict[str, int]:
    """Parse hgnc_complete_set.txt cytogenetic bands -> canonical (ensembl_id, symbol, chrom, locus_group)."""
    df = pd.read_csv(hgnc_txt, sep="\t", dtype=str, low_memory=False)
    df = df[df["status"] == "Approved"].copy()
    df["ensembl_id"] = df["ensembl_gene_id"].fillna("").str.strip().str.split(".").str[0]
    df = df[df["ensembl_id"].str.startswith("ENSG")].copy()

    def _parse_chrom(loc: str) -> str:
        s = str(loc or "").strip()
        if not s:
            return "UNMAPPED"
        if "mitochondria" in s.lower():
            return "MT"
        m = CHROM_BAND_RE.match(s)
        if m:
            return m.group(1).upper()
        return "UNMAPPED"

    out = pd.DataFrame(
        {
            "hgnc_id": df["hgnc_id"].fillna("").str.strip(),
            "ensembl_id": df["ensembl_id"],
            "symbol": df["symbol"].fillna("").str.strip(),
            "chrom": df["location"].map(_parse_chrom),
            "locus_group": df["locus_group"].fillna("").str.strip(),
            "entrez_id": df["entrez_id"].fillna("").str.strip(),
        }
    ).drop_duplicates(subset=["ensembl_id"])

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_tsv, sep="\t", index=False)
    autosomes = {str(i) for i in range(1, 23)}
    return {
        "n_total_mapped": int(len(out)),
        "n_autosomal": int(out["chrom"].isin(autosomes).sum()),
        "n_chrX": int((out["chrom"] == "X").sum()),
        "n_chrY": int((out["chrom"] == "Y").sum()),
        "n_chrMT": int((out["chrom"] == "MT").sum()),
    }


def extract_l1000_gene_universes(gene_info_gz: Path, out_dir: Path) -> Dict[str, int]:
    """Extract official 978 LM and 10,174 BING gene symbol lists from GSE92742_Broad_LINCS_gene_info.txt.gz."""
    with gzip.open(gene_info_gz, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f, sep="\t", dtype=str)
    lm_col = "pr_is_lm" if "pr_is_lm" in df.columns else None
    bing_col = "pr_is_bing" if "pr_is_bing" in df.columns else None
    sym_col = "pr_gene_symbol" if "pr_gene_symbol" in df.columns else "gene_symbol"
    if not (lm_col and bing_col and sym_col in df.columns):
        raise RuntimeError(f"Unexpected columns in L1000 gene_info: {list(df.columns)}")

    lm_syms = sorted(df.loc[df[lm_col] == "1", sym_col].dropna().str.strip().unique().tolist())
    bing_syms = sorted(df.loc[df[bing_col] == "1", sym_col].dropna().str.strip().unique().tolist())
    if len(lm_syms) < 900 or len(bing_syms) < 9000:
        raise RuntimeError(f"L1000 gene universe counts abnormally small: LM={len(lm_syms)}, BING={len(bing_syms)}")

    (out_dir / "l1000_lm_978.txt").write_text("\n".join(lm_syms) + "\n")
    (out_dir / "l1000_bing_10174.txt").write_text("\n".join(bing_syms) + "\n")
    return {"n_lm": len(lm_syms), "n_bing": len(bing_syms)}


def ingest_depmap_quarantined(
    figshare_article_id: int,
    out_dir: Path,
    scratch_dir: Path,
    forbidden_lines: Sequence[str],
    forbidden_ids: Sequence[str],
) -> Dict[str, object]:
    """Download DepMap from Figshare, quarantine all benchmark cell lines, and split basal TPM cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = fetch_json(f"https://api.figshare.com/v2/articles/{figshare_article_id}")
    files_by_name = {f["name"]: f for f in meta.get("files", [])}

    needed = ["Model.csv", "CRISPRGeneEffect.csv", "OmicsExpressionProteinCodingGenesTPMLogp1.csv"]
    missing = [n for n in needed if n not in files_by_name]
    if missing:
        raise RuntimeError(f"DepMap article {figshare_article_id} missing files: {missing}")

    model_path = out_dir / "Model.csv"
    download_file_resumable(files_by_name["Model.csv"]["download_url"], model_path)
    df_model = pd.read_csv(model_path)

    forb_norm = {_norm_cell_name(x) for x in forbidden_lines}
    quarantine_ids = set(str(x).strip() for x in forbidden_ids)
    for col in ("StrippedCellLineName", "CellLineName", "CCLEName"):
        if col in df_model.columns:
            norm_s = df_model[col].fillna("").map(_norm_cell_name)
            matched = df_model.loc[norm_s.isin(forb_norm), "ModelID"].astype(str)
            quarantine_ids.update(matched.tolist())

    summary: Dict[str, object] = {
        "figshare_article_id": figshare_article_id,
        "quarantined_model_ids": sorted(quarantine_ids),
    }

    # 1. Chronos CRISPRGeneEffect (strictly quarantined external lines ONLY)
    chronos_pq = out_dir / "CRISPRGeneEffect_quarantined.parquet"
    gene_map_json = out_dir / "gene_symbol_entrez_map.json"
    if chronos_pq.exists():
        df_c = pd.read_parquet(chronos_pq)
        leaked = set(df_c["ModelID"].astype(str)) & quarantine_ids
        assert len(leaked) == 0, f"Cached DepMap Chronos contains quarantined IDs: {leaked}"
        summary["CRISPRGeneEffect_quarantined.parquet"] = {"rows": len(df_c), "cols": df_c.shape[1], "cached": True}
    else:
        tmp_csv = scratch_dir / f"depmap_{figshare_article_id}_CRISPRGeneEffect.csv"
        try:
            download_file_resumable(files_by_name["CRISPRGeneEffect.csv"]["download_url"], tmp_csv)
            df = pd.read_csv(tmp_csv)
            df = df.rename(columns={df.columns[0]: "ModelID"})
            present_before = set(df["ModelID"].astype(str))
            removed_ids = sorted(present_before & quarantine_ids)
            missing_expected = [aid for aid in forbidden_ids if aid not in present_before]
            if missing_expected:
                print(f"[warn] DepMap {figshare_article_id} Chronos did not contain IDs: {missing_expected}", flush=True)
            df = df[~df["ModelID"].astype(str).isin(quarantine_ids)].reset_index(drop=True)
            assert set(df["ModelID"].astype(str)).isdisjoint(quarantine_ids), "Quarantine failed on Chronos!"

            # Parse "SYMBOL (ENTREZ)" mapping & vectorize float32 cast (no fragmentation)
            gmap = {}
            for col in df.columns[1:]:
                m = re.match(r"^(.+?)\s*\((\d+)\)$", str(col).strip())
                gmap[col] = {"symbol": m.group(1).strip(), "entrez": m.group(2)} if m else {"symbol": str(col).strip(), "entrez": ""}
            gene_map_json.write_text(json.dumps(gmap, indent=2))

            num_block = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").astype("float32")
            df_out = pd.concat([df[["ModelID"]].astype(str), num_block], axis=1)
            df_out.to_parquet(chronos_pq, compression="zstd", index=False)
            summary["CRISPRGeneEffect_quarantined.parquet"] = {
                "rows_before": len(present_before),
                "rows_after": len(df_out),
                "removed_ids": removed_ids,
                "cols": df_out.shape[1],
            }
        finally:
            tmp_csv.unlink(missing_ok=True)

    # 2. OmicsExpression TPM: split into external_quarantined + UNPERTURBED_BASAL_ONLY for benchmark cell lines
    tpm_ext_pq = out_dir / "OmicsExpression_external_quarantined.parquet"
    tpm_bench_pq = out_dir / "OmicsExpression_benchmark_basal_only.parquet"
    if tpm_ext_pq.exists() and tpm_bench_pq.exists():
        df_ext = pd.read_parquet(tpm_ext_pq)
        assert set(df_ext["ModelID"].astype(str)).isdisjoint(quarantine_ids), "Cached external TPM leak!"
        summary["OmicsExpression"] = {"ext_rows": len(df_ext), "cached": True}
    else:
        tmp_csv = scratch_dir / f"depmap_{figshare_article_id}_OmicsExpression.csv"
        try:
            download_file_resumable(
                files_by_name["OmicsExpressionProteinCodingGenesTPMLogp1.csv"]["download_url"], tmp_csv
            )
            df = pd.read_csv(tmp_csv)
            df = df.rename(columns={df.columns[0]: "ModelID"})
            is_q = df["ModelID"].astype(str).isin(quarantine_ids)
            num_block = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").astype("float32")
            df_clean = pd.concat([df[["ModelID"]].astype(str), num_block], axis=1)

            df_ext = df_clean.loc[~is_q].reset_index(drop=True)
            df_bench = df_clean.loc[is_q].reset_index(drop=True)
            assert set(df_ext["ModelID"]).isdisjoint(quarantine_ids)

            df_ext.to_parquet(tpm_ext_pq, compression="zstd", index=False)
            df_bench.to_parquet(tpm_bench_pq, compression="zstd", index=False)
            summary["OmicsExpression"] = {
                "ext_rows": len(df_ext),
                "benchmark_basal_rows": len(df_bench),
                "benchmark_basal_ids": sorted(df_bench["ModelID"].tolist()),
            }
        finally:
            tmp_csv.unlink(missing_ok=True)

    (out_dir / "quarantine_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


def ingest_cpg0016_assembled(reg_entry: Dict[str, object], data_root: Path, include_compound_full: bool = True) -> Dict[str, object]:
    """Download cpg0016-jump-assembled metadata + dual-track pre-sphering & Harmony parquets."""
    base_dir = data_root / reg_entry["persistent_dir"]
    meta_dir = base_dir / "metadata"
    presph_dir = base_dir / "raw_presphering_mad"
    harm_dir = base_dir / "sphered_harmony_latent"
    for d in (meta_dir, presph_dir, harm_dir):
        d.mkdir(parents=True, exist_ok=True)

    downloaded: Dict[str, int] = {}
    meta_repo = reg_entry["metadata_repo"]
    for fname in reg_entry["metadata_files"]:
        downloaded[f"meta/{fname}"] = download_file_resumable(f"{meta_repo}/{fname}", meta_dir / fname)

    for subset, url in reg_entry["profiles_presphering"].items():
        if subset == "compound" and not include_compound_full:
            continue
        downloaded[f"presphering/{subset}"] = download_file_resumable(url, presph_dir / f"{subset}_presphering.parquet")

    for subset, url in reg_entry["profiles_harmony_latent"].items():
        if subset == "compound" and not include_compound_full:
            continue
        downloaded[f"harmony/{subset}"] = download_file_resumable(url, harm_dir / f"{subset}_harmony.parquet")

    return {"downloaded_bytes": downloaded}


def ingest_rxrx3_core_embeddings(hf_dataset: str, out_dir: Path) -> Dict[str, object]:
    """Download ONLY whitelisted RxRx3-core metadata + OpenPhenom + CellProfiler parquets (skip 18GB image shards)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tree = fetch_json(f"https://huggingface.co/api/datasets/{hf_dataset}/tree/main")
    downloaded: Dict[str, int] = {}

    def _is_whitelisted(path: str, size: int) -> bool:
        low = Path(path).name.lower()
        if low.startswith("train-") or "image" in low or "mae-" in low or size > 3_500_000_000:
            return False
        return any(k in low for k in ("metadata", "openphenom", "cellprofiler", "rxrx3_core")) and (
            low.endswith(".parquet") or low.endswith(".csv") or low.endswith(".csv.gz")
        )

    candidates = list(tree)
    for item in tree:
        if item.get("type") == "directory" and item.get("path") == "data":
            candidates.extend(fetch_json(f"https://huggingface.co/api/datasets/{hf_dataset}/tree/main/data"))

    for item in candidates:
        if item.get("type") != "file":
            continue
        p = str(item.get("path", ""))
        sz = int(item.get("size", 0))
        if _is_whitelisted(p, sz):
            url = f"https://huggingface.co/datasets/{hf_dataset}/resolve/main/{urllib.parse.quote(p)}"
            downloaded[p] = download_file_resumable(url, out_dir / Path(p).name)

    if not downloaded:
        raise RuntimeError(f"Zero whitelisted metadata/embedding files matched in {hf_dataset}!")
    return {"rxrx3_files": downloaded}


def ingest_aux_and_airgap(reg: Dict[str, object], data_root: Path) -> Dict[str, object]:
    """Download Cell Health, LINCS CP well consensus, Repurposing Hub, HGNC map, and air-gapped L1000 + GSE309480."""
    out: Dict[str, object] = {}

    # 1. Cell Health well-level assay labels + consensus (auto Git-LFS redirect in download_file_resumable!)
    ch_dir = data_root / "tier2_well_level" / "cell_health_well"
    ch_dir.mkdir(parents=True, exist_ok=True)
    ch_raw = reg["tier1_single_cell"]["cell_health_sc"]["github_raw_repo"]
    ch_downloads = {
        "normalized_cell_health_labels.tsv": f"{ch_raw}/1.generate-profiles/data/labels/normalized_cell_health_labels.tsv",
        "cell_health_modz.tsv.gz": f"{ch_raw}/1.generate-profiles/data/consensus/cell_health_modz.tsv.gz",
        "cell_painting_modz.tsv.gz": f"{ch_raw}/1.generate-profiles/data/consensus/cell_painting_modz.tsv.gz",
    }
    for fname, url in ch_downloads.items():
        out[f"cell_health/{fname}"] = download_file_resumable(url, ch_dir / fname)

    # 2. LINCS Cell Painting well-level consensus (morphology ONLY!)
    lcp_dir = data_root / reg["tier2_well_level"]["cpg0004_lincs_well"]["persistent_dir"]
    lcp_dir.mkdir(parents=True, exist_ok=True)
    out["lincs_cp_consensus"] = download_file_resumable(
        reg["tier2_well_level"]["cpg0004_lincs_well"]["consensus_modz_url"],
        lcp_dir / "lincs_a549_48hr_batch1_consensus_modz.csv.gz",
    )

    # 3. Broad Drug Repurposing Hub
    rh_dir = data_root / reg["tier3_priors"]["repurposing_hub"]["persistent_dir"]
    rh_dir.mkdir(parents=True, exist_ok=True)
    out["repurposing_drugs"] = download_file_resumable(
        reg["tier3_priors"]["repurposing_hub"]["url"], rh_dir / "repurposing_drugs.txt"
    )
    out["repurposing_samples"] = download_file_resumable(
        reg["tier3_priors"]["repurposing_hub"]["samples_url"], rh_dir / "repurposing_samples.txt"
    )

    # 4. HGNC complete set -> parse canonical hgnc_ensembl_chrom_map.tsv
    em_dir = data_root / reg["tier3_priors"]["hgnc"]["persistent_dir"]
    em_dir.mkdir(parents=True, exist_ok=True)
    hgnc_raw = em_dir / "hgnc_complete_set.txt"
    out["hgnc_complete_set"] = download_file_resumable(reg["tier3_priors"]["hgnc"]["complete_set_url"], hgnc_raw)
    out["hgnc_chrom_map_stats"] = parse_hgnc_chrom_map(hgnc_raw, em_dir / "hgnc_ensembl_chrom_map.tsv")

    # 5. STRICT AIR-GAP DIRECTORY (completely outside tier1/tier2/tier3!)
    ag = reg["airgapped_eval_only"]
    ag_root = data_root / ag["root_dir"]
    l1000_dir = data_root / ag["lincs_l1000"]["persistent_dir"]
    gse_dir = data_root / ag["gse309480_rna"]["persistent_dir"]
    l1000_dir.mkdir(parents=True, exist_ok=True)
    gse_dir.mkdir(parents=True, exist_ok=True)

    ginfo_gz = l1000_dir / "GSE92742_Broad_LINCS_gene_info.txt.gz"
    l4_gz = l1000_dir / "L1000_level4_cpd_replicates.csv.gz"
    fpkm_gz = gse_dir / "GSE309480_FPKM_all_samples.txt.gz"
    smat_gz = gse_dir / "GSE309480_series_matrix.txt.gz"

    out["airgap/l1000_gene_info"] = download_file_resumable(ag["lincs_l1000"]["gene_info_url"], ginfo_gz)
    out["airgap/l1000_universes"] = extract_l1000_gene_universes(ginfo_gz, l1000_dir)
    out["airgap/l1000_level4_a549"] = download_file_resumable(ag["lincs_l1000"]["level4_a549_url"], l4_gz)
    out["airgap/gse309480_fpkm"] = download_file_resumable(ag["gse309480_rna"]["fpkm_url"], fpkm_gz)
    out["airgap/gse309480_series_matrix"] = download_file_resumable(ag["gse309480_rna"]["series_matrix_url"], smat_gz)

    # Write AIRGAP_LOCK.json sentinel
    lock_payload = {
        "policy": "STRICT_AIRGAP_NO_MORPHOFLOW_PRE_TRAINING_ACCESS",
        "allowed_consumers": [
            "phase0/audit_gse309480_power.py",
            "phase4/run_virtual_screen_and_cmap_bridge.py",
        ],
        "files_sha256": {
            str(p.relative_to(ag_root)): sha256_file(p)
            for p in [ginfo_gz, l4_gz, fpkm_gz, smat_gz, l1000_dir / "l1000_lm_978.txt", l1000_dir / "l1000_bing_10174.txt"]
        },
    }
    (ag_root / "AIRGAP_LOCK.json").write_text(json.dumps(lock_payload, indent=2))
    return out


def fetch_tier1_plate_manifests(reg: Dict[str, object], data_root: Path) -> Dict[str, object]:
    """Download cpg0000 and cpg0004 S3 plate lists + platemap metadata."""
    manifest_dir = data_root / "manifests" / "tier1_platemaps"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {}

    for cohort_key in ("cpg0000_cpjump1", "cpg0004_lincs_sc"):
        cfg = reg["tier1_single_cell"][cohort_key]
        s3_base = cfg["s3_base"]
        cdir = manifest_dir / cohort_key
        cdir.mkdir(parents=True, exist_ok=True)

        pm_prefix = cfg["platemaps_prefix"]
        meta_keys = list_s3_keys(s3_base, pm_prefix)
        for mk in meta_keys:
            rel = str(mk["key"])[len(pm_prefix):]
            if not rel or rel.endswith("/"):
                continue
            download_file_resumable(f"{s3_base}/{mk['key']}", cdir / rel)

        # For CPJUMP1 also pull external_metadata (JUMP-Target-1_*_metadata.tsv) + experiment-metadata.tsv
        if cohort_key == "cpg0000_cpjump1":
            ext_prefix = "cpg0000-jump-pilot/source_4/workspace/metadata/external_metadata/"
            for ek in list_s3_keys(s3_base, ext_prefix):
                rel = str(ek["key"])[len(ext_prefix):]
                if rel and not rel.endswith("/"):
                    download_file_resumable(f"{s3_base}/{ek['key']}", cdir / "external_metadata" / rel)
            exp_url = (
                "https://raw.githubusercontent.com/jump-cellpainting/"
                "2024_Chandrasekaran_NatureMethods_CPJUMP1/main/benchmark/output/experiment-metadata.tsv"
            )
            download_file_resumable(exp_url, cdir / "external_metadata" / "experiment-metadata.tsv")

        be_keys = list_s3_keys(s3_base, cfg["backend_prefix"])
        rows = [
            {
                "cohort": cohort_key,
                "plate_id": Path(str(bk["key"])).stem,
                "s3_key": str(bk["key"]),
                "url": f"{s3_base}/{bk['key']}",
                "size_bytes": int(bk["size"]),
            }
            for bk in be_keys
            if str(bk["key"]).endswith(".sqlite")
        ]
        df_plates = pd.DataFrame(rows).sort_values("plate_id").reset_index(drop=True)
        df_plates.to_csv(cdir / "sqlite_plate_index.csv", index=False)
        summary[cohort_key] = {"n_sqlite_plates": len(df_plates), "total_raw_gb": round(df_plates["size_bytes"].sum() / 1e9, 1)}

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Tier 2, Tier 3 quarantined priors, air-gapped eval, and Tier 1 manifests.")
    parser.add_argument("--registry-yaml", type=Path, required=True)
    parser.add_argument("--skip-cpg0016-compound", action="store_true")
    parser.add_argument("--include-depmap-24q2", action="store_true")
    parser.add_argument("--only", type=str, default="all", choices=["all", "depmap", "cpg0016", "rxrx3", "aux", "manifests"])
    args = parser.parse_args()

    reg = yaml.safe_load(args.registry_yaml.read_text())
    data_root = Path(os.environ.get("MORPHOFLOW_DATA_ROOT", reg["storage_root"]))
    scratch_dir = data_root / "scratch_tmp" if "MORPHOFLOW_DATA_ROOT" in os.environ else Path(reg["scratch_tmp"])
    scratch_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {}

    if args.only in ("all", "aux"):
        print("=== [1/5] Cell Health, LINCS CP well, Repurposing Hub, HGNC map & Air-Gapped L1000/GSE309480 ===", flush=True)
        report["aux_and_airgap"] = ingest_aux_and_airgap(reg, data_root)

    if args.only in ("all", "depmap"):
        print("=== [2/5] DepMap 24Q4 Programmatic Quarantine ===", flush=True)
        dm = reg["tier3_priors"]["depmap"]
        report["depmap_24q4"] = ingest_depmap_quarantined(
            figshare_article_id=dm["figshare_24q4"],
            out_dir=data_root / dm["persistent_dir_24q4"],
            scratch_dir=scratch_dir,
            forbidden_lines=dm["quarantined_cell_lines"],
            forbidden_ids=dm["quarantined_depmap_ids"],
        )
        if args.include_depmap_24q2:
            print("=== [2b/5] DepMap 24Q2 Legacy Parity Quarantine ===", flush=True)
            report["depmap_24q2"] = ingest_depmap_quarantined(
                figshare_article_id=dm["figshare_24q2"],
                out_dir=data_root / dm["persistent_dir_24q2"],
                scratch_dir=scratch_dir,
                forbidden_lines=dm["quarantined_cell_lines"],
                forbidden_ids=dm["quarantined_depmap_ids"],
            )

    if args.only in ("all", "rxrx3"):
        print("=== [3/5] RxRx3-core HUVEC Embeddings ===", flush=True)
        rx = reg["tier2_well_level"]["rxrx3_core_huvec"]
        report["rxrx3"] = ingest_rxrx3_core_embeddings(rx["hf_dataset"], data_root / rx["persistent_dir"])

    if args.only in ("all", "cpg0016"):
        print("=== [4/5] cpg0016-jump-assembled Dual-Track Parquet ===", flush=True)
        report["cpg0016"] = ingest_cpg0016_assembled(
            reg["tier2_well_level"]["cpg0016_jump_assembled"],
            data_root,
            include_compound_full=not args.skip_cpg0016_compound,
        )

    if args.only in ("all", "manifests"):
        print("=== [5/5] Tier 1 S3 Plate & Platemap Manifests ===", flush=True)
        report["tier1_manifests"] = fetch_tier1_plate_manifests(reg, data_root)

    out_log = data_root / "manifests" / f"tier23_ingest_{args.only}.json"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text(json.dumps(report, indent=2))
    print(f"[DONE] Saved ingestion report to {out_log}", flush=True)


if __name__ == "__main__":
    main()
