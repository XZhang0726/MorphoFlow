"""Adversarial Unit Tests for Stage 0 Pretrained Prior Extractor (CAD/GO-DAG/DepMap/STRING)."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from phase0.extract_prior_embeddings import (
    _parse_go_basic_obo_ancestors,
    _svd_flip_cols,
    compute_single_mol_physchem_and_alerts,
    extract_depmap_quarantined_matrix,
)


def test_cad_phospholipidosis_12_drug_panel() -> None:
    """Verify 2-tier CAD filter on 6 canonical CAD positive controls + 6 non-CAD negative controls + invalid SMILES."""
    if "pytest" in sys.modules:
        import pytest

        pytest.importorskip("rdkit")
    cad_positives = {
        "amiodarone": ("CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1", True, True),
        "chloroquine": ("CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12", True, True),
        "fluoxetine": ("CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", True, True),
        "sertraline": ("CN[C@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21", True, True),
        # Azithromycin: Tummino Science 2021 #1 CAD macrolide (TPSA=180 -> broad=True!)
        "azithromycin": ("CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@@H](N(C)C)[C@H]2O)[C@](C)(O)C[C@@H](C)CN(C)[C@H](C)[C@@H](O)[C@]1(C)O", False, True),
        # Ketoconazole: lipophilic basic imidazole antifungal
        "ketoconazole": ("CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1", False, True),
    }
    cad_negatives = {
        "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
        "sulfamethoxazole": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",
        "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "metformin": "CN(C)C(=N)NC(=N)N",
        "tmao_noxide": "C[N+](C)(C)[O-]",
        "chlorpromazine_noxide_like": "CCCC(=O)NCc1ccc(Cl)cc1",  # lipophilic amide (non-basic!)
    }

    for name, (smi, exp_strict, exp_broad) in cad_positives.items():
        fp, row = compute_single_mol_physchem_and_alerts(smi)
        assert fp is not None and row["rdkit_valid"] == 1.0, f"{name} failed RDKit parse!"
        assert bool(row["flag_cad_strict"] > 0.5) == exp_strict, f"{name}: strict={row['flag_cad_strict']}, expected={exp_strict}, row={row}"
        assert bool(row["flag_cad_broad"] > 0.5) == exp_broad, f"{name}: broad={row['flag_cad_broad']}, expected={exp_broad}, row={row}"

    for name, smi in cad_negatives.items():
        fp, row = compute_single_mol_physchem_and_alerts(smi)
        assert fp is not None and row["rdkit_valid"] == 1.0, f"{name} failed RDKit parse!"
        assert row["flag_cad_strict"] == 0.0, f"False-positive strict CAD on {name}: {row}"
        assert row["flag_cad_broad"] == 0.0, f"False-positive broad CAD on {name}: {row}"

    # Invalid / whitespace SMILES MUST produce NaN alerts (NEVER 0.0 = safe!) and must NOT crash!
    for bad in ["   ", "", "INVALID_SMILES!!!"]:
        fp, row = compute_single_mol_physchem_and_alerts(bad)
        assert fp is None and row["rdkit_valid"] == 0.0
        assert math.isnan(row["flag_cad_strict"]) and math.isnan(row["flag_cad_broad"])


def test_go_obo_true_path_propagation() -> None:
    """Verify GO DAG ancestor propagation rescues Complex I -> mitochondrion and isolates lysosome from endosome."""
    obo_text = """
[Term]
id: GO:0005739
name: mitochondrion

[Term]
id: GO:0005743
name: mitochondrial inner membrane
relationship: part_of GO:0005739 ! mitochondrion

[Term]
id: GO:0005747
name: mitochondrial respiratory chain complex I
is_a: GO:0005743 ! mitochondrial inner membrane

[Term]
id: GO:0005764
name: lysosome

[Term]
id: GO:0043202
name: lysosomal lumen
relationship: part_of GO:0005764 ! lysosome

[Term]
id: GO:0005768
name: endosome
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mini.obo"
        p.write_text(obo_text)
        anc = _parse_go_basic_obo_ancestors(p)
        assert "GO:0005739" in anc["GO:0005747"], "Complex I must propagate to mitochondrion!"
        assert "GO:0005764" in anc["GO:0043202"], "Lysosomal lumen must propagate to lysosome!"
        assert "GO:0005764" not in anc["GO:0005768"], "Endosome must NOT propagate to lysosome!"


def test_depmap_column_quarantine_trap() -> None:
    """Verify DepMap loader catches benchmark ModelID inside ModelID column (even with RangeIndex!) AND resolves Entrez IDs."""
    if "pytest" in sys.modules:
        import pytest

        pytest.importorskip("pyarrow")
    with tempfile.TemporaryDirectory() as td:
        # 1. Poisoned parquet with index=False containing A549 (ACH-000681) MUST raise RuntimeError!
        bad_df = pd.DataFrame(
            {
                "ModelID": ["ACH-000681"] + [f"ACH-99{i:04d}" for i in range(550)],
                "OLDNAME (8347)": np.linspace(-1.0, 0.5, 551),
            }
        )
        bad_p = Path(td) / "bad.parquet"
        bad_df.to_parquet(bad_p, index=False)
        xrefs = {"sym_to_idx": {"H2BC1": 0}, "prev_to_idx": {}, "entrez_to_idx": {"8347": 0}, "uniprot_to_idx": {}}
        try:
            extract_depmap_quarantined_matrix(["H2BC1"], xrefs, bad_p)
            raise AssertionError("Quarantine trap failed to catch ACH-000681 in ModelID column!")
        except RuntimeError:
            pass

        # 2. Clean parquet resolves old symbol via Entrez ID (8347 -> H2BC1)!
        good_df = pd.DataFrame(
            {
                "ModelID": [f"ACH-99{i:04d}" for i in range(550)],
                "HIST1H2BC (8347)": np.linspace(-1.0, 0.5, 550),
            }
        )
        good_p = Path(td) / "good.parquet"
        good_df.to_parquet(good_p, index=False)
        mat, has_dm, mids, _ = extract_depmap_quarantined_matrix(["H2BC1"], xrefs, good_p)
        assert mat.shape == (1, 550) and bool(has_dm[0]) is True and len(mids) == 550

    # Sign determinism check
    u = np.array([[0.1, -0.9], [-0.8, 0.2]])
    assert np.allclose(_svd_flip_cols(u), _svd_flip_cols(-u))


if __name__ == "__main__":
    test_cad_phospholipidosis_12_drug_panel()
    test_go_obo_true_path_propagation()
    test_depmap_column_quarantine_trap()
    print("ALL STAGE 0 PRIOR EXTRACTOR UNIT TESTS PASSED!")
