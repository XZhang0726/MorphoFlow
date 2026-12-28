"""Stage 0 Offline Pretrained Prior Embedding Extractor for MorphoFlow-Pre.

Computes and caches leak-free FP16 multimodal prior tensors under:
    <storage_root>/tier3_priors/embeddings_v2/   (or embeddings_v2_smoke/ when --max-* cap is set!)

Unified 4-Slot Semantic Contract (aligned with MorphoFlow `CompartmentGatedRouter`):
  - Slot 0 (`struct_seq`):        Compound: ChemBERTa-2 [CLS||mean_no_special] (768D) + ECFP4-2048 + RDKit physchem
                                  Gene:     ESM-2 650M full-length (1280D) + N-term 64aa MTS/SP (1280D)
  - Slot 1 (`pathway_knowledge`): Compound: Target-pooled STRING-physical + GO (via compound_target_links.parquet)
                                  Gene:     STRING v12.0 physical PPMI-eigsh (256D) + GO DAG-propagated TF-IDF SVD (256D) + GO:CC flags
  - Slot 2 (`empirical_depmap`):  Compound: Target-pooled DepMap 24Q4 external Chronos
                                  Gene:     DepMap 24Q4 quarantined external-only Chronos (1,173 lines, ZERO benchmark lines!)
  - Slot 3 (`dynamic_l1000_rna`): AIR-GAPPED — NEVER generated or read here!

Hard Firewall & Anti-Leakage Guarantees:
  - ZERO files under airgapped_eval_only/ are ever read.
  - STRING uses ONLY `9606.protein.physical.links.v12.0` (deduplicated max-weight edges, ZERO co-expression!).
  - GOA excludes `NOT` qualifiers AND `{"ND", "IEP"}` (zero expression-pattern leakage!) and propagates annotations
    along `go-basic.obo` `is_a` + `part_of` DAG ancestors (True-Path Rule) separating `lysosome` from `endosome`!
  - DepMap reads `ModelID` column (NEVER empty RangeIndex!), asserts all rows start with `ACH-`, checks against
    `quarantine_manifest.json` + registry + hardcoded IDs, and exports `depmap_external_model_ids.json`.
  - Raw unscaled / un-PCA'd representations are persisted atomically with split SHA-256 cache verification;
    downstream heavy-tailed RDKit columns (`mw, tpsa, bertz_ct, mol_mr, n_heavy, rot_bonds`) MUST be `log1p + StandardScaler`
    fit strictly inside each training fold!

Outputs:
  Compounds (aligned to manifests/splits/split_compounds_scaffold_v2.parquet, N=118,070):
    - compound_index.parquet              (inchikey_14, canon_smiles, split, dev_cv_fold, ...)
    - compound_ecfp4_2048.npy             (N, 256) uint8 bit-packed ECFP4 (radius=2, 2048 bits, bitorder='big')
    - compound_rdkit_physchem.parquet     (N, 22) desalted physchem + 2-tier CAD/phospholipidosis + PAINS + Brenk guardrails
    - compound_chemberta2_768.npy         (N, 768) float16 DeepChem/ChemBERTa-77M-MTR [CLS || mean_no_special] (max_len=512)
    - compound_target_links.parquet       (inchikey_14, compound_idx, target_symbol, gene_idx) bridge for Slots 1 & 2

  Genes (aligned to manifests/splits/split_genes_hgnc_homol30_v2.parquet, G=19,299):
    - gene_index.parquet                  (hgnc_id, symbol, ensembl_gene_id, split, dev_cv_fold, has_seq/depmap/ppi/go)
    - gene_esm2_650m_1280.npy             (G, 1280) float16 residue-deduplicated mean-pooled ESM-2 650M
    - gene_esm2_650m_nterm64_1280.npy     (G, 1280) float16 N-terminal 64aa ESM-2 650M (undiluted MTS/ER signal peptide!)
    - gene_depmap24q4_quarantined.npy     (G, 1173) float16 external-only DepMap Chronos (0 benchmark lines!)
    - depmap_external_model_ids.json      exact ordered list of 1,173 external ACH-* ModelIDs
    - gene_string_physical_svd256.npy     (G, 256) float16 sign-locked positive-eigenvalue PPMI-eigsh of physical PPI
    - gene_go_cc_bp_mf_svd256.npy         (G, 256) float16 sign-locked TF-IDF SVD of DAG-propagated GO (excl. NOT/ND/IEP)
    - gene_go_compartment_flags.parquet   (G, 13) DAG-propagated organelle flags (lysosome strictly separate from endosome!)
    - prior_extraction_manifest.json      merged provenance, tensor stats, firewall checksums, and downstream contracts
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, svds


URLS = {
    "uniprot_human_fasta": (
        "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
        "knowledgebase/reference_proteomes/Eukaryota/UP000005640/UP000005640_9606.fasta.gz"
    ),
    "string_info": "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
    "string_seqs": "https://stringdb-downloads.org/download/protein.sequences.v12.0/9606.protein.sequences.v12.0.fa.gz",
    "string_physical": "https://stringdb-downloads.org/download/protein.physical.links.v12.0/9606.protein.physical.links.v12.0.txt.gz",
    "goa_human": "https://current.geneontology.org/annotations/goa_human.gaf.gz",
    "go_basic_obo": "https://current.geneontology.org/ontology/go-basic.obo",
}

# Canonical root terms for DAG-propagated organelle flags (lysosome strictly separated from endosome!)
GO_ORGANELLE_ROOTS: Dict[str, Set[str]] = {
    "go_cc_nucleus": {"GO:0005634"},                    # nucleus (captures nucleoplasm, lamina, nuclear pore, chromatin via DAG)
    "go_cc_mitochondrion": {"GO:0005739"},              # mitochondrion (captures complexes I-V, matrix, IMS, mitoribosome via DAG!)
    "go_cc_lysosome": {"GO:0005764"},                   # lysosome ONLY (captures lysosomal lumen/membrane/V-ATPase; NO early endosome!)
    "go_cc_endosome": {"GO:0005768"},                   # endosome (explicitly separate from lysosome!)
    "go_cc_er": {"GO:0005783"},                         # endoplasmic reticulum
    "go_cc_golgi": {"GO:0005794"},                      # Golgi apparatus
    "go_cc_cytoskeleton": {"GO:0005856"},               # cytoskeleton (actin, microtubule, intermediate filament, spindle, centrosome)
    "go_cc_plasma_membrane": {"GO:0005886"},            # plasma membrane
    "go_cc_ribosome_rna": {"GO:0005840", "GO:0005681"}, # ribosome + spliceosomal complex
    "go_chromatin_dna_repair": {"GO:0000785", "GO:0006281"},       # chromatin + DNA repair (BP)
    "go_autophagy_mitophagy": {"GO:0005776", "GO:0006914", "GO:0000422"},  # autophagosome + autophagy + mitophagy
}

QUARANTINED_DEPMAP_IDS_STATIC = {
    "ACH-000681",  # A549
    "ACH-000906",  # ES2
    "ACH-000667",  # HCC44
    "ACH-000364",  # U2OS
    "ACH-001086",  # HeLa
    "ACH-003012",  # A549CRAFKD (engineered CRAF-knockdown A549 derivative in DepMap 24Q4)
}

QUARANTINED_LINE_NAMES = {"A549", "ES2", "HCC44", "U2OS", "HELA", "HELAS3", "HUVEC"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_save_npy(dst: Path, arr: np.ndarray) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, dst)


def _atomic_save_parquet(dst: Path, df: pd.DataFrame) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, dst)


def _atomic_save_json(dst: Path, obj: Dict[str, object]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, dst)


def _safe_fp16(arr: np.ndarray, name: str) -> Tuple[np.ndarray, Dict[str, float]]:
    """Validate finiteness and float16 dynamic range before converting to float16."""
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr_f32).all():
        n_bad = int((~np.isfinite(arr_f32)).sum())
        raise ValueError(f"Tensor '{name}' contains {n_bad} non-finite (NaN/Inf) entries prior to FP16 conversion!")
    max_abs = float(np.max(np.abs(arr_f32))) if arr_f32.size > 0 else 0.0
    if max_abs > 65000.0:
        raise ValueError(f"Tensor '{name}' max_abs={max_abs:.1f} exceeds safe FP16 dynamic range (65000)!")
    arr_16 = arr_f32.astype(np.float16)
    if not np.isfinite(arr_16).all():
        raise ValueError(f"Tensor '{name}' overflowed during FP16 cast!")
    row_norms = np.linalg.norm(arr_f32, axis=1) if arr_f32.ndim == 2 else np.abs(arr_f32)
    stats = {
        "min": float(np.min(arr_f32)) if arr_f32.size else 0.0,
        "max": float(np.max(arr_f32)) if arr_f32.size else 0.0,
        "std": float(np.std(arr_f32)) if arr_f32.size else 0.0,
        "n_zero_rows": int(np.sum(row_norms <= 1e-8)),
    }
    return arr_16, stats


def _svd_flip_cols(u: np.ndarray) -> np.ndarray:
    """Deterministic sign convention: largest-magnitude entry in each column is strictly positive."""
    if u.size == 0:
        return u
    max_abs_rows = np.argmax(np.abs(u), axis=0)
    signs = np.sign(u[max_abs_rows, np.arange(u.shape[1])])
    signs[signs == 0] = 1.0
    return u * signs[None, :]


def _cache_valid_npy(path: Path, expected_shape: Tuple[int, ...], split_sha: str) -> bool:
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    if not (path.exists() and meta_path.exists()):
        return False
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if meta.get("split_sha256") != split_sha:
            return False
        arr = np.load(path, mmap_mode="r")
        if tuple(arr.shape) != tuple(expected_shape):
            return False
        # Quick finite sanity spot check on head & tail rows
        if arr.shape[0] > 0:
            if not (np.isfinite(arr[: min(8, arr.shape[0])]).all() and np.isfinite(arr[-min(8, arr.shape[0]) :]).all()):
                return False
        return True
    except Exception:
        return False


def _write_cache_meta(path: Path, split_sha: str, shape: Tuple[int, ...], extra: Optional[Dict[str, object]] = None) -> None:
    meta: Dict[str, object] = {"split_sha256": split_sha, "shape": list(shape)}
    if extra:
        meta.update(extra)
    _atomic_save_json(path.with_suffix(path.suffix + ".meta.json"), meta)


def download_if_missing(url: str, dst: Path, min_bytes: int = 1024, max_retries: int = 3) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _validate(p: Path) -> bool:
        if (not p.exists()) or p.stat().st_size < min_bytes:
            return False
        if p.name.endswith(".gz"):
            with open(p, "rb") as f:
                magic = f.read(2)
            if magic != b"\x1f\x8b":
                return False
        return True

    if _validate(dst):
        print(f"[cache hit] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
        return dst

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        tmp = dst.with_name(f".{dst.name}.part.{os.getpid()}")
        try:
            print(f"[download attempt {attempt}/{max_retries}] {url} -> {dst.name}")
            req = urllib.request.Request(url, headers={"User-Agent": "MorphoFlow-Pre/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
            if not _validate(tmp):
                raise RuntimeError(f"Downloaded file failed size/gzip validation: {url}")
            os.replace(tmp, dst)
            print(f"[downloaded] {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")
            return dst
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_s = 2 ** attempt
                print(f"  [retry in {sleep_s}s] {type(exc).__name__}: {exc}")
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {last_err}")


def _build_cad_smarts() -> Tuple[List[object], List[object]]:
    """Build scientifically audited RDKit SMARTS for strong aliphatic basic amines vs broader basic motifs.

    Excludes non-basic amides, thioamides, sulfonamides, phosphoramides, cyanamides, enaminones, nitrosamines,
    and neutral amine N-oxides (`[N+][O-]`), while capturing primary/secondary/tertiary aliphatic amines,
    permanent quaternary ammonium salts, amidines/guanidines, and basic imidazoles.
    """
    from rdkit import Chem

    aliphatic_strong_pats = [
        # Primary / secondary aliphatic amine (excludes amides, thioamides, sulfonamides, phosphoramides, anilines, cyanamides, nitrosamines, enaminones)
        "[NX3;H2,H1;+0;!$(N[C,S,P]=[O,S]);!$(N[a]);!$(NC#N);!$(N[N]=O);!$(NC=CC=[O,S])]",
        # Tertiary aliphatic amine (same exclusions + excludes imines/azomethines)
        "[NX3;H0;+0;!$(N[C,S,P]=[O,S]);!$(N[a]);!$(N=*);!$(NC#N);!$(N[N]=O);!$(NC=CC=[O,S])]",
        # Permanent quaternary ammonium (strictly excludes N-oxides [N+][O-] and iminium/pyridinium [N+]=*)
        "[NX4+;!$([N+][O-,S-]);!$([N+]=[*])]",
        # Strongly basic amidine / guanidine
        "[NX3;H2,H1;+0][CX3](=[NX2])[#6,#7]",
    ]
    hetero_basic_pats = [
        # True basic imidazole (2 ring nitrogens, NOT deprotonated pyrrole!)
        "[nX2]1c[nH]cc1",
        "[nX2]1cncc1",
        # Pyridine / quinoline / isoquinoline sp2 basic nitrogen (excludes N-oxides)
        "[nX2;+0]1ccccc1",
    ]
    strong = [Chem.MolFromSmarts(p) for p in aliphatic_strong_pats]
    hetero = [Chem.MolFromSmarts(p) for p in hetero_basic_pats]
    assert all(m is not None for m in strong + hetero), "Invalid SMARTS pattern in CAD filter!"
    return strong, hetero


def _desalt_largest_organic_fragment(mol):
    """Strip counterions/salts to retain the largest organic fragment before physchem/Brenk/CAD scoring."""
    from rdkit import Chem

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return mol
    # Prefer fragments containing carbon; break ties by heavy atom count
    def _key(m):
        has_c = any(a.GetAtomicNum() == 6 for a in m.GetAtoms())
        return (int(has_c), m.GetNumHeavyAtoms())

    return max(frags, key=_key)


def compute_single_mol_physchem_and_alerts(smiles: str) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Audited single-molecule helper (exposed for direct unit testing of 12-drug CAD/non-CAD regression suite!)."""
    fp, rows = _rdkit_worker_chunk([smiles])
    if rows[0]["rdkit_valid"] < 0.5:
        return None, rows[0]
    return fp[0], rows[0]


def _rdkit_worker_chunk(smiles_chunk: Sequence[str]) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Compute bit-packed ECFP4 (2048b -> 256 uint8, bitorder='big') + desalted physchem + 2-tier CAD/PAINS/Brenk."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    strong_basic_smarts, hetero_basic_smarts = _build_cad_smarts()

    n = len(smiles_chunk)
    packed_fp = np.zeros((n, 256), dtype=np.uint8)
    rows: List[Dict[str, float]] = []

    for i, smi in enumerate(smiles_chunk):
        toks = str(smi).strip().split() if smi is not None else []
        smi_clean = toks[0] if toks else ""
        mol_raw = Chem.MolFromSmiles(smi_clean) if smi_clean else None
        if mol_raw is None:
            rows.append(
                {
                    "rdkit_valid": 0.0,
                    "mw": float("nan"),
                    "clogp": float("nan"),
                    "tpsa": float("nan"),
                    "hbd": float("nan"),
                    "hba": float("nan"),
                    "rot_bonds": float("nan"),
                    "frac_csp3": float("nan"),
                    "n_rings": float("nan"),
                    "n_arom_rings": float("nan"),
                    "n_heavy": float("nan"),
                    "formal_charge": float("nan"),
                    "qed": float("nan"),
                    "mol_mr": float("nan"),
                    "bertz_ct": float("nan"),
                    "n_aliph_basic_n": float("nan"),
                    "n_hetero_basic_n": float("nan"),
                    # NaN (NOT 0.0!) for unparseable molecules so safety filters never mistake invalid SMILES as safe!
                    "flag_cad_strict": float("nan"),
                    "flag_cad_broad": float("nan"),
                    "flag_pains": float("nan"),
                    "flag_brenk": float("nan"),
                }
            )
            continue

        mol = _desalt_largest_organic_fragment(mol_raw)
        arr = mfg.GetFingerprintAsNumPy(mol)  # (2048,) uint8 in {0, 1}
        packed_fp[i] = np.packbits(arr, bitorder="big")

        mw = float(Descriptors.MolWt(mol))
        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = float(Lipinski.NumHDonors(mol))
        hba = float(Lipinski.NumHAcceptors(mol))
        rot = float(Lipinski.NumRotatableBonds(mol))
        fcsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        n_rings = float(rdMolDescriptors.CalcNumRings(mol))
        n_arom = float(rdMolDescriptors.CalcNumAromaticRings(mol))
        n_heavy = float(mol.GetNumHeavyAtoms())
        charge = float(Chem.GetFormalCharge(mol))
        try:
            qed_val = float(QED.qed(mol))
        except Exception:
            qed_val = float("nan")
        mol_mr = float(Crippen.MolMR(mol))
        try:
            bertz = float(Descriptors.BertzCT(mol))
        except Exception:
            bertz = float("nan")

        aliph_atoms: Set[int] = set()
        for pat in strong_basic_smarts:
            for match in mol.GetSubstructMatches(pat):
                aliph_atoms.add(match[0])
        hetero_atoms: Set[int] = set()
        for pat in hetero_basic_smarts:
            for match in mol.GetSubstructMatches(pat):
                if match[0] not in aliph_atoms:
                    hetero_atoms.add(match[0])

        n_aliph = float(len(aliph_atoms))
        n_hetero = float(len(hetero_atoms))
        # Tier 1 Strict CAD (classic Ploemen / Tummino amphiphilic core): strong basic N + cLogP >= 3.0 + MW >= 250 + TPSA <= 90
        is_cad_strict = 1.0 if (n_aliph >= 1.0 and clogp >= 3.0 and mw >= 250.0 and tpsa <= 90.0) else 0.0
        # Tier 2 Broad CAD (Ploemen/Tummino: monobasic cLogP>=2.0, dibasic macrolides like azithromycin cLogP>=1.5, or lipophilic basic heterocycles like ketoconazole)
        is_cad_broad = 1.0 if (
            is_cad_strict >= 1.0
            or (n_aliph >= 1.0 and clogp >= 2.0 and mw >= 250.0 and tpsa <= 185.0)
            or (n_aliph >= 2.0 and clogp >= 1.5 and mw >= 300.0 and tpsa <= 200.0)
            or ((n_aliph + n_hetero) >= 1.0 and clogp >= 3.5 and mw >= 350.0 and tpsa <= 120.0)
        ) else 0.0
        is_pains = 1.0 if pains_cat.HasMatch(mol) else 0.0
        is_brenk = 1.0 if brenk_cat.HasMatch(mol) else 0.0

        rows.append(
            {
                "rdkit_valid": 1.0,
                "mw": mw,
                "clogp": clogp,
                "tpsa": tpsa,
                "hbd": hbd,
                "hba": hba,
                "rot_bonds": rot,
                "frac_csp3": fcsp3,
                "n_rings": n_rings,
                "n_arom_rings": n_arom,
                "n_heavy": n_heavy,
                "formal_charge": charge,
                "qed": qed_val,
                "mol_mr": mol_mr,
                "bertz_ct": bertz,
                "n_aliph_basic_n": n_aliph,
                "n_hetero_basic_n": n_hetero,
                "flag_cad_strict": is_cad_strict,
                "flag_cad_broad": is_cad_broad,
                "flag_pains": is_pains,
                "flag_brenk": is_brenk,
            }
        )
    return packed_fp, rows


def extract_compound_priors(
    split_compounds_path: Path,
    out_dir: Path,
    device: str = "cuda",
    chemberta_model: str = "DeepChem/ChemBERTa-77M-MTR",
    batch_size: int = 512,
    n_workers: int = 16,
    max_compounds: Optional[int] = None,
    skip_chemberta: bool = False,
) -> Dict[str, object]:
    split_sha = _sha256_file(split_compounds_path)
    df = pd.read_parquet(split_compounds_path)
    if max_compounds is not None:
        df = df.iloc[:max_compounds].copy()
        split_sha = f"{split_sha}:cap{max_compounds}"
    df = df.reset_index(drop=True)
    n = len(df)
    print(f"[compounds] Loaded {n} unique InChIKey_14 records from {split_compounds_path.name}")
    if n == 0:
        raise ValueError("Empty compound split table!")

    _atomic_save_parquet(out_dir / "compound_index.parquet", df)

    # 1. Parallel RDKit ECFP4 + desalted physchem + 2-tier CAD/PAINS/Brenk guardrails
    ecfp_path = out_dir / "compound_ecfp4_2048.npy"
    phys_path = out_dir / "compound_rdkit_physchem.parquet"
    if phys_path.exists() and _cache_valid_npy(ecfp_path, (n, 256), split_sha):
        print(f"[cache hit] RDKit ECFP4 & physchem ({n} compounds, sha verified)")
        phys_df = pd.read_parquet(phys_path)
    else:
        t0 = time.time()
        smiles_list = df["canon_smiles"].fillna("").astype(str).tolist()
        chunk_size = max(500, math.ceil(n / max(n_workers * 4, 1)))
        chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
        fp_parts: List[np.ndarray] = []
        row_parts: List[Dict[str, float]] = []
        if n_workers <= 1 or len(chunks) == 1:
            for ch in chunks:
                fp_c, r_c = _rdkit_worker_chunk(ch)
                fp_parts.append(fp_c)
                row_parts.extend(r_c)
        else:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
                for fp_c, r_c in ex.map(_rdkit_worker_chunk, chunks):
                    fp_parts.append(fp_c)
                    row_parts.extend(r_c)
        packed_all = np.vstack(fp_parts)
        assert packed_all.shape == (n, 256)
        _atomic_save_npy(ecfp_path, packed_all)
        _write_cache_meta(ecfp_path, split_sha, packed_all.shape, {"bitorder": "big"})
        phys_df = pd.DataFrame(row_parts)
        phys_df.insert(0, "inchikey_14", df["inchikey_14"].values)
        _atomic_save_parquet(phys_path, phys_df)
        print(
            f"[compounds] RDKit ECFP4 + physchem complete in {time.time() - t0:.1f}s "
            f"(valid={int(phys_df['rdkit_valid'].sum())}/{n}, "
            f"CAD_strict={int(np.nansum(phys_df['flag_cad_strict']))}, "
            f"CAD_broad={int(np.nansum(phys_df['flag_cad_broad']))})"
        )

    # 2. ChemBERTa-2-77M-MTR GPU embeddings: [CLS || mean_no_special] (768D, max_length=512!)
    cb_path = out_dir / "compound_chemberta2_768.npy"
    cb_dim = 768
    cb_stats: Dict[str, float] = {}
    if skip_chemberta:
        print("[compounds] Skipping ChemBERTa-2 (--skip-chemberta)")
    elif _cache_valid_npy(cb_path, (n, 768), split_sha):
        print(f"[cache hit] ChemBERTa-2 ({n} x 768, sha verified)")
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer

        t0 = time.time()
        dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
        print(f"[compounds] Loading {chemberta_model} on {dev} (max_length=512, [CLS || mean_no_special]) ...")
        tokenizer = AutoTokenizer.from_pretrained(chemberta_model)
        model = AutoModel.from_pretrained(chemberta_model)
        model.eval().to(dev)

        smiles_list = [
            (str(s).strip().split()[0] if (s is not None and str(s).strip()) else "")
            for s in df["canon_smiles"].fillna("").tolist()
        ]
        order = np.argsort([len(s) for s in smiles_list])
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(n)
        sorted_smiles = [smiles_list[i] for i in order]

        hidden = int(model.config.hidden_size)
        cb_dim = 2 * hidden
        embs_sorted = np.zeros((n, cb_dim), dtype=np.float32)

        use_amp = dev.type == "cuda"
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch_smi = sorted_smiles[start:end]
                enc = tokenizer(
                    batch_smi,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_special_tokens_mask=True,
                    return_tensors="pt",
                )
                spec_mask = enc.pop("special_tokens_mask").to(dev)
                enc = {k: v.to(dev) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(**enc).last_hidden_state
                out_f = out.float()
                cls_vec = out_f[:, 0, :]  # Native ChemBERTa-77M-MTR multi-task regression readout!
                # Strictly exclude <s>, </s>, and <pad> from mean pooling!
                valid_tok = (enc["attention_mask"] * (1 - spec_mask)).unsqueeze(-1).float()
                tok_sum = valid_tok.sum(dim=1)
                mean_vec = torch.where(
                    tok_sum > 0,
                    (out_f * valid_tok).sum(dim=1) / tok_sum.clamp(min=1.0),
                    cls_vec,
                )
                embs_sorted[start:end] = torch.cat([cls_vec, mean_vec], dim=-1).cpu().numpy()
                if (start // batch_size) % 40 == 0 or end == n:
                    print(f"  [ChemBERTa-2] {end}/{n} ({100.0 * end / n:.1f}%, {time.time() - t0:.1f}s)")

        embs = embs_sorted[inv_order]
        valid_mask = phys_df["rdkit_valid"].values > 0.5
        embs[~valid_mask] = 0.0
        embs_fp16, cb_stats = _safe_fp16(embs, "compound_chemberta2_768")
        _atomic_save_npy(cb_path, embs_fp16)
        _write_cache_meta(cb_path, split_sha, embs_fp16.shape, {"layout": "CLS_384||mean_no_special_384"})
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[compounds] Saved {cb_path.name} shape={embs_fp16.shape} in {time.time() - t0:.1f}s")

    return {
        "n_compounds": n,
        "rdkit_valid": int(phys_df["rdkit_valid"].sum()),
        "cad_strict_flagged": int(np.nansum(phys_df["flag_cad_strict"])),
        "cad_broad_flagged": int(np.nansum(phys_df["flag_cad_broad"])),
        "pains_flagged": int(np.nansum(phys_df["flag_pains"])),
        "brenk_flagged": int(np.nansum(phys_df["flag_brenk"])),
        "ecfp4_bitorder": "big",
        "heavy_tail_physchem_cols_for_fold_log1p": ["mw", "tpsa", "bertz_ct", "mol_mr", "n_heavy", "rot_bonds"],
        "chemberta_dim": cb_dim,
        "chemberta_saved": bool(cb_path.exists()),
        "chemberta_stats": cb_stats,
    }


def _load_hgnc_crossref(
    gene_symbols: Sequence[str],
    hgnc_complete_path: Optional[Path],
) -> Dict[str, Dict[str, int]]:
    """Build exact HGNC lookup maps: approved_sym, unambiguous prev_symbol, entrez_id, & uniprot_id -> gene_idx."""
    sym_to_idx: Dict[str, int] = {}
    for i, s in enumerate(gene_symbols):
        u = s.upper()
        if u in sym_to_idx:
            raise ValueError(f"Duplicate gene symbol in split_genes table: {u}")
        sym_to_idx[u] = i

    entrez_to_idx: Dict[str, int] = {}
    uniprot_to_idx: Dict[str, int] = {}
    prev_candidates: Dict[str, Set[int]] = {}

    if hgnc_complete_path is not None and hgnc_complete_path.exists():
        hgnc = pd.read_csv(
            hgnc_complete_path,
            sep="\t",
            usecols=["symbol", "prev_symbol", "alias_symbol", "entrez_id", "uniprot_ids"],
            dtype=str,
            low_memory=False,
        )
        for row in hgnc.itertuples(index=False):
            sym = str(row.symbol).strip().upper() if pd.notna(row.symbol) else ""
            gidx = sym_to_idx.get(sym)
            if gidx is None:
                continue
            if pd.notna(row.entrez_id):
                eid = str(row.entrez_id).strip().split(".")[0]
                if eid:
                    entrez_to_idx[eid] = gidx
            if pd.notna(row.uniprot_ids):
                for acc in str(row.uniprot_ids).split("|"):
                    acc_c = acc.strip().upper()
                    if acc_c and acc_c not in uniprot_to_idx:
                        uniprot_to_idx[acc_c] = gidx
            if pd.notna(row.prev_symbol):
                for ps in str(row.prev_symbol).split("|"):
                    ps_c = ps.strip().upper()
                    if ps_c and ps_c not in sym_to_idx:
                        prev_candidates.setdefault(ps_c, set()).add(gidx)

    # Retain ONLY unambiguous previous symbols (1-to-1 mapping!)
    prev_to_idx = {k: next(iter(v)) for k, v in prev_candidates.items() if len(v) == 1}
    return {
        "sym_to_idx": sym_to_idx,
        "prev_to_idx": prev_to_idx,
        "entrez_to_idx": entrez_to_idx,
        "uniprot_to_idx": uniprot_to_idx,
    }


def _resolve_symbol_to_idx(sym: str, xrefs: Dict[str, Dict[str, int]]) -> Optional[int]:
    u = sym.strip().upper()
    if not u:
        return None
    idx = xrefs["sym_to_idx"].get(u)
    if idx is not None:
        return idx
    return xrefs["prev_to_idx"].get(u)


def _parse_uniprot_and_string_sequences(
    gene_symbols: Sequence[str],
    xrefs: Dict[str, Dict[str, int]],
    uniprot_fa_gz: Path,
    string_info_gz: Path,
    string_fa_gz: Path,
) -> Tuple[Dict[int, str], Dict[int, str], Dict[str, int]]:
    """Map HGNC gene indices to canonical human protein sequences using UniProt accession -> GN -> STRING -> TrEMBL."""
    sp_acc_seqs: Dict[int, str] = {}
    sp_gn_seqs: Dict[int, str] = {}
    tr_seqs: Dict[int, str] = {}

    acc_re = re.compile(r"^>(sp|tr)\|([^|\s]+)\|")
    gn_re = re.compile(r"\bGN=([^\s]+)")
    cur_gidx: Optional[int] = None
    cur_bucket: str = ""
    cur_buf: List[str] = []

    def _flush() -> None:
        if cur_gidx is None or not cur_buf:
            return
        seq = "".join(cur_buf).strip().upper()
        if not seq:
            return
        store = sp_acc_seqs if cur_bucket == "sp_acc" else (sp_gn_seqs if cur_bucket == "sp_gn" else tr_seqs)
        if (cur_gidx not in store) or (len(seq) > len(store[cur_gidx])):
            store[cur_gidx] = seq

    with gzip.open(uniprot_fa_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                _flush()
                cur_buf = []
                cur_gidx = None
                cur_bucket = ""
                ma = acc_re.match(line)
                is_sp = bool(ma and ma.group(1) == "sp")
                acc = ma.group(2).split("-")[0].upper() if ma else ""
                mg = gn_re.search(line)
                gn_sym = mg.group(1) if mg else ""
                if is_sp and acc in xrefs["uniprot_to_idx"]:
                    cur_gidx = xrefs["uniprot_to_idx"][acc]
                    cur_bucket = "sp_acc"
                else:
                    gidx = _resolve_symbol_to_idx(gn_sym, xrefs)
                    if gidx is not None:
                        cur_gidx = gidx
                        cur_bucket = "sp_gn" if is_sp else "tr"
            elif cur_gidx is not None:
                cur_buf.append(line.strip())
    _flush()

    # Parse STRING v12.0 protein info (ensp_id -> gene_idx using symbol + unambiguous prev_symbol)
    ensp_to_gidx: Dict[str, int] = {}
    with gzip.open(string_info_gz, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                ensp = parts[0].strip()
                gidx = _resolve_symbol_to_idx(parts[1], xrefs)
                if gidx is not None:
                    ensp_to_gidx[ensp] = gidx

    string_seqs: Dict[int, str] = {}
    cur_ensp: Optional[str] = None
    cur_buf = []

    def _flush_str() -> None:
        if cur_ensp is None or not cur_buf:
            return
        gidx = ensp_to_gidx.get(cur_ensp)
        if gidx is None:
            return
        seq = "".join(cur_buf).strip().upper()
        if (gidx not in string_seqs) or (len(seq) > len(string_seqs[gidx])):
            string_seqs[gidx] = seq

    with gzip.open(string_fa_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                _flush_str()
                cur_buf = []
                tok = line[1:].strip().split()[0]
                cur_ensp = tok if tok in ensp_to_gidx else None
            elif cur_ensp is not None:
                cur_buf.append(line.strip())
    _flush_str()

    final_seqs: Dict[int, str] = {}
    sources: Dict[int, str] = {}
    for i in range(len(gene_symbols)):
        if i in sp_acc_seqs:
            final_seqs[i] = sp_acc_seqs[i]
            sources[i] = "uniprot_sp_acc"
        elif i in sp_gn_seqs:
            final_seqs[i] = sp_gn_seqs[i]
            sources[i] = "uniprot_sp_gn"
        elif i in string_seqs:
            final_seqs[i] = string_seqs[i]
            sources[i] = "string_v12"
        elif i in tr_seqs:
            final_seqs[i] = tr_seqs[i]
            sources[i] = "uniprot_trembl"
    return final_seqs, sources, ensp_to_gidx


def _parse_go_basic_obo_ancestors(obo_path: Path) -> Dict[str, Set[str]]:
    """Parse go-basic.obo (`is_a` and `relationship: part_of`) into transitive ancestor closure (True-Path Rule!)."""
    parents: Dict[str, Set[str]] = {}
    alt_map: Dict[str, str] = {}
    cur_id: Optional[str] = None
    in_term = False
    is_obsolete = False
    cur_parents: Set[str] = set()
    cur_alts: List[str] = []

    def _commit() -> None:
        if cur_id is not None and (not is_obsolete):
            parents[cur_id] = set(cur_parents)
            for alt in cur_alts:
                alt_map[alt] = cur_id

    with open(obo_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if line == "[Term]":
                _commit()
                in_term = True
                cur_id = None
                is_obsolete = False
                cur_parents = set()
                cur_alts = []
            elif line.startswith("[") and line.endswith("]"):
                _commit()
                in_term = False
                cur_id = None
            elif in_term:
                if line.startswith("id: GO:"):
                    cur_id = line[4:].split()[0]
                elif line.startswith("alt_id: GO:"):
                    cur_alts.append(line[8:].split()[0])
                elif line == "is_obsolete: true":
                    is_obsolete = True
                elif line.startswith("is_a: GO:"):
                    cur_parents.add(line[6:].split()[0])
                elif line.startswith("relationship: part_of GO:"):
                    cur_parents.add(line.split()[2])
    _commit()

    # Memoized DFS transitive closure
    anc_cache: Dict[str, Set[str]] = {}

    def _get_anc(gid: str) -> Set[str]:
        canon = alt_map.get(gid, gid)
        if canon in anc_cache:
            return anc_cache[canon]
        visited: Set[str] = {canon}
        stack = list(parents.get(canon, ()))
        while stack:
            p_raw = stack.pop()
            p = alt_map.get(p_raw, p_raw)
            if p and p not in visited:
                visited.add(p)
                stack.extend(parents.get(p, ()))
        anc_cache[canon] = visited
        return visited

    for gid in list(parents.keys()):
        _get_anc(gid)
    for alt, canon in alt_map.items():
        anc_cache[alt] = anc_cache.get(canon, {canon})
    return anc_cache


def _build_string_physical_eigsh(
    n_genes: int,
    ensp_to_gidx: Dict[str, int],
    string_physical_gz: Path,
    min_score: int = 400,
    n_components: int = 256,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Build strictly PHYSICAL PPI spectral embedding: max-deduplicated edges + shifted PPMI + eigsh(which='LA') + svd_flip."""
    edge_max: Dict[Tuple[int, int], float] = {}
    with gzip.open(string_physical_gz, "rt", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            sc = int(parts[2])
            if sc < min_score:
                continue
            i1 = ensp_to_gidx.get(parts[0])
            i2 = ensp_to_gidx.get(parts[1])
            if i1 is None or i2 is None or i1 == i2:
                continue
            a, b = (i1, i2) if i1 < i2 else (i2, i1)
            w = sc / 1000.0
            prev = edge_max.get((a, b), 0.0)
            if w > prev:
                edge_max[(a, b)] = w

    rows, cols, vals = [], [], []
    for (a, b), w in edge_max.items():
        rows.extend([a, b])
        cols.extend([b, a])
        vals.extend([w, w])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n_genes, n_genes), dtype=np.float64).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    has_ppi = deg > 0
    total_w = float(deg.sum())
    if total_w <= 0 or int(has_ppi.sum()) <= n_components + 4:
        arr16, st = _safe_fp16(np.zeros((n_genes, n_components), dtype=np.float32), "gene_string_physical_svd256")
        return arr16, has_ppi, st

    A_coo = A.tocoo()
    pmi = np.log((A_coo.data * total_w) / np.maximum(deg[A_coo.row] * deg[A_coo.col], 1e-12))
    ppmi_vals = np.maximum(pmi - math.log(2.0), 0.0)
    M = sp.coo_matrix((ppmi_vals, (A_coo.row, A_coo.col)), shape=(n_genes, n_genes), dtype=np.float64).tocsr()
    M.eliminate_zeros()

    # Use eigsh(which="LA") for strictly largest POSITIVE eigenvalues of symmetric PPMI matrix!
    k = min(n_components, M.shape[0] - 2, max(1, int(has_ppi.sum()) - 2))
    rng = np.random.default_rng(42)
    v0 = rng.standard_normal(n_genes)
    evals, evecs = eigsh(M, k=k, which="LA", v0=v0)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], _svd_flip_cols(evecs[:, order])
    pos_evals = np.maximum(evals, 0.0)
    emb = evecs * np.sqrt(pos_evals)[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = np.where(norms > 1e-8, emb / np.maximum(norms, 1e-8), 0.0)
    if k < n_components:
        emb = np.hstack([emb, np.zeros((n_genes, n_components - k), dtype=np.float64)])
    arr16, st = _safe_fp16(emb, "gene_string_physical_svd256")
    st["n_unique_physical_edges"] = int(len(edge_max))
    return arr16, has_ppi, st


def _build_go_embeddings_and_flags(
    gene_symbols: Sequence[str],
    xrefs: Dict[str, Dict[str, int]],
    goa_gaf_gz: Path,
    obo_path: Path,
    n_components: int = 256,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, float]]:
    """Build DAG-propagated GO TF-IDF SVD (excl. NOT/ND/IEP) + exact True-Path organelle flags."""
    g = len(gene_symbols)
    ancestors = _parse_go_basic_obo_ancestors(obo_path)
    gene_terms: Dict[int, Set[str]] = {}

    with gzip.open(goa_gaf_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            qual_toks = [q.strip().upper() for q in parts[3].split("|") if q.strip()]
            ev = parts[6].strip().upper()
            aspect = parts[8].strip().upper()
            # Strictly exclude NOT qualifiers, ND (no data), AND IEP (Inferred from Expression Pattern)!
            if ("NOT" in qual_toks) or (ev in {"ND", "IEP"}) or (aspect not in {"C", "P", "F"}):
                continue
            gidx = _resolve_symbol_to_idx(parts[2], xrefs)
            if gidx is None:
                continue
            go_id = parts[4].strip()
            anc = ancestors.get(go_id, {go_id})
            gene_terms.setdefault(gidx, set()).update(anc)

    # Count propagated term frequencies
    term_counts: Dict[str, int] = {}
    for tset in gene_terms.values():
        for t in tset:
            term_counts[t] = term_counts.get(t, 0) + 1

    # Exact True-Path organelle flags (lysosome strictly separated from endosome!)
    flag_rows = []
    for i, sym in enumerate(gene_symbols):
        tset = gene_terms.get(i, set())
        row: Dict[str, object] = {"symbol": sym, "n_go_terms_propagated": len(tset)}
        for fname, roots in GO_ORGANELLE_ROOTS.items():
            row[fname] = int(bool(tset & roots))
        flag_rows.append(row)
    flag_df = pd.DataFrame(flag_rows)

    has_go = np.array([i in gene_terms and len(gene_terms[i]) > 0 for i in range(g)], dtype=bool)
    # Keep informative GO terms appearing in [3, 5000] genes (excluding ultra-generic roots like cellular_component)
    valid_terms = sorted(t for t, c in term_counts.items() if 3 <= c <= 5000)
    term_to_col = {t: j for j, t in enumerate(valid_terms)}
    if len(valid_terms) < 4:
        arr16, st = _safe_fp16(np.zeros((g, n_components), dtype=np.float32), "gene_go_cc_bp_mf_svd256")
        return arr16, has_go, flag_df, st

    rows, cols, vals = [], [], []
    for i, tset in gene_terms.items():
        for t in tset:
            j = term_to_col.get(t)
            if j is not None:
                idf = math.log((1.0 + g) / (1.0 + term_counts[t])) + 1.0
                rows.append(i)
                cols.append(j)
                vals.append(idf)
    X = sp.coo_matrix((vals, (rows, cols)), shape=(g, len(valid_terms)), dtype=np.float64).tocsr()
    row_norms = np.sqrt(np.asarray(X.power(2).sum(axis=1)).ravel())
    inv_rn = np.where(row_norms > 1e-8, 1.0 / np.maximum(row_norms, 1e-8), 0.0)
    X = sp.diags(inv_rn) @ X

    k = min(n_components, min(X.shape) - 2)
    rng = np.random.default_rng(42)
    u, s, _ = svds(X, k=k, v0=rng.standard_normal(min(X.shape)))
    order = np.argsort(s)[::-1]
    u, s = _svd_flip_cols(u[:, order]), s[order]
    emb = u * s[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = np.where(norms > 1e-8, emb / np.maximum(norms, 1e-8), 0.0)
    if k < n_components:
        emb = np.hstack([emb, np.zeros((g, n_components - k), dtype=np.float64)])
    arr16, st = _safe_fp16(emb, "gene_go_cc_bp_mf_svd256")
    st["n_valid_go_terms"] = int(len(valid_terms))
    st["n_mito_genes"] = int(flag_df["go_cc_mitochondrion"].sum())
    st["n_lyso_genes"] = int(flag_df["go_cc_lysosome"].sum())
    st["n_nuc_genes"] = int(flag_df["go_cc_nucleus"].sum())
    return arr16, has_go, flag_df, st


def _embed_esm2_sequences(
    n_genes: int,
    seq_map: Dict[int, str],
    out_full_path: Path,
    out_nterm_path: Path,
    split_sha: str,
    model_name: str = "facebook/esm2_t33_650M_UR50D",
    device: str = "cuda",
    max_window: int = 1022,
    max_tokens_per_batch: int = 12288,
) -> Tuple[int, Dict[str, float]]:
    """GPU-vectorized ESM-2 650M extraction producing BOTH full-length (residue-uniform!) AND N-term 64aa MTS embeddings!"""
    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[genes] Loading {model_name} on {dev} (non-overlapping tiles + N-term 64aa MTS readout) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval().to(dev)

    hidden = int(model.config.hidden_size)
    # Non-overlapping tiles eliminate 2x middle-residue double-weighting (preserves N/C-terminal localization signals!)
    window_records: List[Tuple[int, str, float, bool]] = []  # (gene_idx, window_seq, weight=len, is_nterm_window)
    for gidx, raw_seq in seq_map.items():
        seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYBXZOU]", "X", raw_seq)
        L = len(seq)
        if L <= max_window:
            window_records.append((gidx, seq, float(L), True))
        else:
            starts = list(range(0, L, max_window))
            if len(starts) > 16:
                picks = np.linspace(0, len(starts) - 1, 16).round().astype(int)
                starts = [starts[p] for p in picks]
            for wi, st in enumerate(starts):
                sub = seq[st : min(st + max_window, L)]
                window_records.append((gidx, sub, float(len(sub)), wi == 0))

    window_records.sort(key=lambda r: len(r[1]))
    accum_full = np.zeros((n_genes, hidden), dtype=np.float64)
    w_sum_full = np.zeros(n_genes, dtype=np.float64)
    nterm_arr = np.zeros((n_genes, hidden), dtype=np.float32)

    n_win = len(window_records)
    print(f"[genes] Embedding {n_win} non-overlapping windows for {len(seq_map)}/{n_genes} proteins ...")
    i = 0
    done_batches = 0
    use_amp = dev.type == "cuda"
    with torch.inference_mode():
        while i < n_win:
            batch: List[Tuple[int, str, float, bool]] = []
            max_len = 0
            while i < n_win:
                rec = window_records[i]
                cand_len = max(max_len, len(rec[1]) + 2)
                if batch and cand_len * (len(batch) + 1) > max_tokens_per_batch:
                    break
                batch.append(rec)
                max_len = cand_len
                i += 1

            seqs = [b[1] for b in batch]
            enc = tokenizer(
                seqs,
                padding=True,
                truncation=True,
                max_length=max_window + 2,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            spec_mask = enc.pop("special_tokens_mask").to(dev)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(**enc).last_hidden_state
            out_f = out.float()  # [B, L, H]

            # Fully GPU-vectorized special-token-excluded mean pooling (ONE .cpu() transfer per batch!)
            valid_tok = (enc["attention_mask"] * (1 - spec_mask)).float()  # [B, L]
            full_means = (out_f * valid_tok.unsqueeze(-1)).sum(dim=1) / valid_tok.sum(dim=1, keepdim=True).clamp(min=1.0)
            full_means_np = full_means.cpu().numpy()

            # N-terminal 64aa pooling (residue positions 1..64 where valid_tok == 1 -> undiluted MTS / ER signal!)
            L_pad = out_f.size(1)
            pos = torch.arange(L_pad, device=dev).unsqueeze(0)
            nterm_mask = valid_tok * ((pos >= 1) & (pos <= 64)).float()
            nterm_means = (out_f * nterm_mask.unsqueeze(-1)).sum(dim=1) / nterm_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            nterm_means_np = nterm_means.cpu().numpy()

            for bi, (gidx, _, wt, is_nt) in enumerate(batch):
                accum_full[gidx] += full_means_np[bi] * wt
                w_sum_full[gidx] += wt
                if is_nt:
                    nterm_arr[gidx] = nterm_means_np[bi]

            done_batches += 1
            if done_batches % 50 == 0 or i == n_win:
                print(f"  [ESM-2] {i}/{n_win} windows ({100.0 * i / max(n_win, 1):.1f}%, {time.time() - t0:.1f}s)")

    embs_full = np.zeros((n_genes, hidden), dtype=np.float32)
    valid = w_sum_full > 0
    embs_full[valid] = (accum_full[valid] / w_sum_full[valid, None]).astype(np.float32)

    full_16, stats_full = _safe_fp16(embs_full, "gene_esm2_650m_1280")
    nterm_16, _ = _safe_fp16(nterm_arr, "gene_esm2_650m_nterm64_1280")
    _atomic_save_npy(out_full_path, full_16)
    _write_cache_meta(out_full_path, split_sha, full_16.shape, {"model": model_name})
    _atomic_save_npy(out_nterm_path, nterm_16)
    _write_cache_meta(out_nterm_path, split_sha, nterm_16.shape, {"model": model_name, "nterm_aa": 64})
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[genes] Saved {out_full_path.name} + {out_nterm_path.name} (covered={int(valid.sum())}/{n_genes}) in {time.time() - t0:.1f}s")
    return hidden, stats_full


def extract_depmap_quarantined_matrix(
    gene_symbols: Sequence[str],
    xrefs: Dict[str, Dict[str, int]],
    depmap_parquet_path: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, float]]:
    """Audited DepMap loader checking ModelID COLUMN (never RangeIndex!) + Entrez-first gene resolution."""
    dm_df = pd.read_parquet(depmap_parquet_path)

    # Extract ModelID from column if stored with index=False
    if "ModelID" in dm_df.columns:
        model_ids = dm_df["ModelID"].astype(str).tolist()
        dm_gene_df = dm_df.drop(columns=["ModelID"])
    else:
        model_ids = [str(x) for x in dm_df.index]
        dm_gene_df = dm_df

    n_ach = sum(1 for x in model_ids if x.startswith("ACH-"))
    if n_ach != len(model_ids) or len(model_ids) < 500:
        raise RuntimeError(
            f"DEPMAP INTEGRITY FAILURE: Expected >=500 ACH-* ModelIDs, got {n_ach}/{len(model_ids)}! "
            f"Sample IDs={model_ids[:5]}"
        )

    # Merge static quarantined IDs + dynamic quarantine_manifest.json + Model.csv cell line name verification
    q_ids = set(QUARANTINED_DEPMAP_IDS_STATIC)
    man_path = depmap_parquet_path.parent / "quarantine_manifest.json"
    if man_path.exists():
        with open(man_path, "r") as f:
            qm = json.load(f)
        for k in ("quarantined_ids_matched", "quarantined_model_ids", "removed_model_ids"):
            if isinstance(qm.get(k), list):
                q_ids.update(str(x) for x in qm[k])

    model_csv = depmap_parquet_path.parent / "Model.csv"
    if model_csv.exists():
        mdf = pd.read_csv(model_csv, low_memory=False)
        for col_name in ("CellLineName", "StrippedCellLineName", "CCLEName"):
            if col_name in mdf.columns and "ModelID" in mdf.columns:
                cleaned = mdf[col_name].fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
                hits = mdf.loc[cleaned.isin(QUARANTINED_LINE_NAMES), "ModelID"].astype(str)
                q_ids.update(hits.tolist())

    leaked = set(model_ids) & q_ids
    if leaked:
        raise RuntimeError(f"DEPMAP QUARANTINE VIOLATION: Found benchmark cell lines in DepMap matrix: {sorted(leaked)}")

    # Map DepMap columns `"SYMBOL (ENTREZ)"` via entrez_id FIRST -> approved symbol -> unambiguous prev_symbol!
    entrez_re = re.compile(r"\((\d+)\)\s*$")
    gidx_to_col: Dict[int, str] = {}
    for c in dm_gene_df.columns:
        cs = str(c).strip()
        gidx: Optional[int] = None
        me = entrez_re.search(cs)
        if me and me.group(1) in xrefs["entrez_to_idx"]:
            gidx = xrefs["entrez_to_idx"][me.group(1)]
        if gidx is None:
            sym = cs.split(" ")[0]
            gidx = _resolve_symbol_to_idx(sym, xrefs)
        if gidx is not None and gidx not in gidx_to_col:
            gidx_to_col[gidx] = c

    g = len(gene_symbols)
    n_lines = len(model_ids)
    dm_mat = np.zeros((g, n_lines), dtype=np.float32)
    has_depmap = np.zeros(g, dtype=bool)
    for gidx, col in gidx_to_col.items():
        v = dm_gene_df[col].to_numpy(dtype=np.float32)
        fin = np.isfinite(v)
        if int(fin.sum()) >= 10:
            med = float(np.median(v[fin]))
            dm_mat[gidx] = np.where(fin, v, med)
            has_depmap[gidx] = True

    dm_16, stats = _safe_fp16(dm_mat, "gene_depmap24q4_quarantined")
    return dm_16, has_depmap, model_ids, stats


def build_compound_target_links(
    compound_index_df: pd.DataFrame,
    gene_symbols: Sequence[str],
    xrefs: Dict[str, Dict[str, int]],
    out_dir: Path,
) -> Dict[str, int]:
    """Build compound_target_links.parquet bridging inchikey_14 -> HGNC gene_idx for Slots 1 & 2."""
    rows = []
    if "target_symbols" in compound_index_df.columns:
        for cidx, (ik, tstr) in enumerate(
            zip(compound_index_df["inchikey_14"].astype(str), compound_index_df["target_symbols"].fillna("").astype(str))
        ):
            if not tstr:
                continue
            seen_g: Set[int] = set()
            for tok in re.split(r"[|,;\s]+", tstr):
                gidx = _resolve_symbol_to_idx(tok, xrefs)
                if gidx is not None and gidx not in seen_g:
                    seen_g.add(gidx)
                    rows.append(
                        {
                            "inchikey_14": ik,
                            "compound_idx": cidx,
                            "target_symbol": gene_symbols[gidx],
                            "gene_idx": gidx,
                        }
                    )
    links_df = pd.DataFrame(rows, columns=["inchikey_14", "compound_idx", "target_symbol", "gene_idx"])
    _atomic_save_parquet(out_dir / "compound_target_links.parquet", links_df)
    return {
        "n_links": int(len(links_df)),
        "n_compounds_with_targets": int(links_df["compound_idx"].nunique()) if len(links_df) else 0,
        "n_unique_target_genes": int(links_df["gene_idx"].nunique()) if len(links_df) else 0,
    }


def extract_gene_priors(
    split_genes_path: Path,
    hgnc_complete_path: Path,
    depmap_parquet_path: Path,
    raw_cache_dir: Path,
    out_dir: Path,
    device: str = "cuda",
    esm_model: str = "facebook/esm2_t33_650M_UR50D",
    max_genes: Optional[int] = None,
    skip_esm2: bool = False,
) -> Tuple[Dict[str, object], List[str], Dict[str, Dict[str, int]]]:
    split_sha = _sha256_file(split_genes_path)
    df = pd.read_parquet(split_genes_path)
    if max_genes is not None:
        df = df.iloc[:max_genes].copy()
        split_sha = f"{split_sha}:cap{max_genes}"
    df = df.reset_index(drop=True)
    gene_symbols = df["symbol"].astype(str).tolist()
    g = len(gene_symbols)
    print(f"[genes] Loaded {g} HGNC protein-coding genes from {split_genes_path.name}")

    xrefs = _load_hgnc_crossref(gene_symbols, hgnc_complete_path)

    # 1. Download raw public knowledge files (STRICTLY physical STRING + UniProt + GOA + go-basic.obo; ZERO L1000!)
    uniprot_fa = download_if_missing(URLS["uniprot_human_fasta"], raw_cache_dir / "UP000005640_9606.fasta.gz")
    string_info = download_if_missing(URLS["string_info"], raw_cache_dir / "9606.protein.info.v12.0.txt.gz")
    string_seqs = download_if_missing(URLS["string_seqs"], raw_cache_dir / "9606.protein.sequences.v12.0.fa.gz")
    string_phys = download_if_missing(URLS["string_physical"], raw_cache_dir / "9606.protein.physical.links.v12.0.txt.gz")
    goa_gaf = download_if_missing(URLS["goa_human"], raw_cache_dir / "goa_human.gaf.gz")
    go_obo = download_if_missing(URLS["go_basic_obo"], raw_cache_dir / "go-basic.obo", min_bytes=100_000)

    # 2. Sequence mapping & ESM-2 650M full + N-term 64aa embeddings
    seq_map, seq_sources, ensp_to_gidx = _parse_uniprot_and_string_sequences(
        gene_symbols, xrefs, uniprot_fa, string_info, string_seqs
    )
    print(f"[genes] Canonical protein sequence coverage: {len(seq_map)}/{g} ({100.0 * len(seq_map) / max(g, 1):.2f}%)")

    esm_full_path = out_dir / "gene_esm2_650m_1280.npy"
    esm_nterm_path = out_dir / "gene_esm2_650m_nterm64_1280.npy"
    esm_dim = 1280
    esm_stats: Dict[str, float] = {}
    if skip_esm2:
        print("[genes] Skipping ESM-2 (--skip-esm2)")
    elif _cache_valid_npy(esm_full_path, (g, 1280), split_sha) and _cache_valid_npy(esm_nterm_path, (g, 1280), split_sha):
        print(f"[cache hit] ESM-2 full + nterm64 ({g} x 1280, sha verified)")
    else:
        esm_dim, esm_stats = _embed_esm2_sequences(
            g, seq_map, esm_full_path, esm_nterm_path, split_sha, model_name=esm_model, device=device
        )

    # 3. STRING v12.0 strictly physical PPI eigsh (deduplicated max edges, positive spectrum, sign-locked!)
    ppi_path = out_dir / "gene_string_physical_svd256.npy"
    ppi_emb, has_ppi, ppi_stats = _build_string_physical_eigsh(g, ensp_to_gidx, string_phys, min_score=400, n_components=256)
    _atomic_save_npy(ppi_path, ppi_emb)
    _write_cache_meta(ppi_path, split_sha, ppi_emb.shape, {"min_score": 400, "mode": "physical_only_eigsh_LA"})
    print(f"[genes] STRING physical PPI eigsh saved: covered={int(has_ppi.sum())}/{g}, unique_edges={ppi_stats.get('n_unique_physical_edges', 0)}")

    # 4. Curated DAG-propagated GO (CC+BP+MF, excl. NOT/ND/IEP) + True-Path organelle flags
    go_path = out_dir / "gene_go_cc_bp_mf_svd256.npy"
    go_flags_path = out_dir / "gene_go_compartment_flags.parquet"
    go_emb, has_go, flag_df, go_stats = _build_go_embeddings_and_flags(gene_symbols, xrefs, goa_gaf, go_obo, n_components=256)
    _atomic_save_npy(go_path, go_emb)
    _write_cache_meta(go_path, split_sha, go_emb.shape, {"excluded_evidence": ["ND", "IEP"], "dag_propagated": True})
    _atomic_save_parquet(go_flags_path, flag_df)
    print(
        f"[genes] DAG-propagated GO SVD + organelle flags saved: covered={int(has_go.sum())}/{g} "
        f"(mito={go_stats.get('n_mito_genes', 0)}, lyso={go_stats.get('n_lyso_genes', 0)}, nuc={go_stats.get('n_nuc_genes', 0)})"
    )

    # 5. Quarantined DepMap 24Q4 Chronos (reads ModelID column + Entrez-first gene mapping!)
    dm_mat, has_depmap, model_ids, dm_stats = extract_depmap_quarantined_matrix(gene_symbols, xrefs, depmap_parquet_path)
    dm_path = out_dir / "gene_depmap24q4_quarantined.npy"
    _atomic_save_npy(dm_path, dm_mat)
    _write_cache_meta(dm_path, split_sha, dm_mat.shape, {"n_external_lines": len(model_ids)})
    _atomic_save_json(out_dir / "depmap_external_model_ids.json", {"model_ids": model_ids})
    print(f"[genes] Quarantined DepMap 24Q4 saved: shape={dm_mat.shape}, covered={int(has_depmap.sum())}/{g}, leaked=0")

    df["has_seq"] = [i in seq_map for i in range(g)]
    df["seq_source"] = [seq_sources.get(i, "") for i in range(g)]
    df["seq_len"] = [len(seq_map[i]) if i in seq_map else 0 for i in range(g)]
    df["has_ppi"] = has_ppi
    df["has_go"] = has_go
    df["has_depmap"] = has_depmap
    _atomic_save_parquet(out_dir / "gene_index.parquet", df)

    summary = {
        "n_genes": g,
        "seq_covered": len(seq_map),
        "esm2_dim": esm_dim,
        "esm2_saved": bool(esm_full_path.exists()),
        "esm2_nterm64_saved": bool(esm_nterm_path.exists()),
        "esm2_stats": esm_stats,
        "ppi_covered": int(has_ppi.sum()),
        "ppi_stats": ppi_stats,
        "go_covered": int(has_go.sum()),
        "go_excluded_evidence": ["ND", "IEP"],
        "go_includes_iea": True,
        "go_dag_propagated": True,
        "go_stats": go_stats,
        "depmap_covered": int(has_depmap.sum()),
        "depmap_n_external_lines": int(len(model_ids)),
        "depmap_leaked_lines": 0,
        "depmap_stats": dm_stats,
    }
    return summary, gene_symbols, xrefs


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 Offline Pretrained Multimodal Prior Extractor")
    ap.add_argument("--storage-root", type=Path, default=Path(os.environ.get("MORPHOFLOW_DATA_ROOT", "./data")))
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--chemberta-batch-size", type=int, default=512)
    ap.add_argument("--rdkit-workers", type=int, default=16)
    ap.add_argument("--max-compounds", type=int, default=None, help="Smoke-test cap (isolates output to embeddings_v2_smoke/)")
    ap.add_argument("--max-genes", type=int, default=None, help="Smoke-test cap (isolates output to embeddings_v2_smoke/)")
    ap.add_argument("--skip-chemberta", action="store_true")
    ap.add_argument("--skip-esm2", action="store_true")
    ap.add_argument("--only", choices=["all", "compounds", "genes"], default="all")
    args = ap.parse_args()

    is_smoke = (args.max_compounds is not None) or (args.max_genes is not None)
    out_dir = args.storage_root / "tier3_priors" / ("embeddings_v2_smoke" if is_smoke else "embeddings_v2")
    raw_cache_dir = args.storage_root / "tier3_priors" / "raw_knowledge_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_dir.mkdir(parents=True, exist_ok=True)

    man_path = out_dir / "prior_extraction_manifest.json"
    if man_path.exists() and args.only != "all":
        with open(man_path, "r") as f:
            manifest: Dict[str, object] = json.load(f)
    else:
        manifest = {}

    manifest.update(
        {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "firewall_status": "AIRGAP_CLEAN_ZERO_L1000_ZERO_COEXPRESSION_ZERO_IEP",
            "is_smoke_subset": is_smoke,
            "storage_root": str(args.storage_root),
            "slot_contract": {
                "slot0_struct_seq": "Compound: ChemBERTa-2 [CLS||mean_no_special] 768D + ECFP4-2048 + RDKit | Gene: ESM-2 650M full 1280D + nterm64 1280D",
                "slot1_pathway_knowledge": "STRING v12.0 physical PPMI-eigsh 256D + GO DAG-propagated TF-IDF SVD 256D + GO:CC flags",
                "slot2_empirical_depmap": "Quarantined DepMap 24Q4 external-only Chronos (1,173 lines, 0/6 benchmark lines)",
                "slot3_dynamic_l1000_rna": "AIR-GAPPED (MorphoFlow-Hybrid ONLY; NEVER read or populated here)",
            },
        }
    )

    if args.only in ("all", "compounds"):
        manifest["compounds"] = extract_compound_priors(
            split_compounds_path=args.storage_root / "manifests/splits/split_compounds_scaffold_v2.parquet",
            out_dir=out_dir,
            device=args.device,
            batch_size=args.chemberta_batch_size,
            n_workers=args.rdkit_workers,
            max_compounds=args.max_compounds,
            skip_chemberta=args.skip_chemberta,
        )

    gene_symbols: Optional[List[str]] = None
    xrefs: Optional[Dict[str, Dict[str, int]]] = None
    if args.only in ("all", "genes"):
        gene_summary, gene_symbols, xrefs = extract_gene_priors(
            split_genes_path=args.storage_root / "manifests/splits/split_genes_hgnc_homol30_v2.parquet",
            hgnc_complete_path=args.storage_root / "manifests/entity_maps/hgnc_complete_set.txt",
            depmap_parquet_path=args.storage_root / "tier3_priors/depmap_24q4_quarantined/CRISPRGeneEffect_quarantined.parquet",
            raw_cache_dir=raw_cache_dir,
            out_dir=out_dir,
            device=args.device,
            max_genes=args.max_genes,
            skip_esm2=args.skip_esm2,
        )
        manifest["genes"] = gene_summary

    # Build compound -> target gene_idx bridge when both compound & gene indices are present!
    c_idx_path = out_dir / "compound_index.parquet"
    g_idx_path = out_dir / "gene_index.parquet"
    if c_idx_path.exists() and g_idx_path.exists():
        c_df = pd.read_parquet(c_idx_path)
        if gene_symbols is None or xrefs is None:
            g_df = pd.read_parquet(g_idx_path)
            gene_symbols = g_df["symbol"].astype(str).tolist()
            xrefs = _load_hgnc_crossref(gene_symbols, args.storage_root / "manifests/entity_maps/hgnc_complete_set.txt")
        manifest["compound_target_links"] = build_compound_target_links(c_df, gene_symbols, xrefs, out_dir)
        print(f"[bridge] compound_target_links.parquet: {manifest['compound_target_links']}")

    checksums = {}
    for fn in sorted(out_dir.iterdir()):
        if fn.is_file() and fn.name != "prior_extraction_manifest.json" and not fn.name.endswith(".meta.json"):
            checksums[fn.name] = {
                "size_mb": round(fn.stat().st_size / 1e6, 3),
                "sha256": _sha256_file(fn),
            }
    manifest["artifacts"] = checksums
    _atomic_save_json(man_path, manifest)
    print(f"[DONE] Prior extraction manifest written to {man_path}")


if __name__ == "__main__":
    main()
