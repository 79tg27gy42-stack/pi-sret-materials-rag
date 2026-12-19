"""Regression coverage for the revised parser, field audit and source rebuild."""
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from scripts.build_extraction_audit_template import _predict
from scripts.evaluate_extraction_audit import DEFAULT_INPUT, _normalise, evaluate, reextract
from sret_materials_rag.evaluation.normalized_constraints import evaluate_material_qa_constraints as check

from scripts.inputs import inputs
ROOT = Path(__file__).resolve().parents[1]
FE = "formation_energy_typical_range"


@pytest.mark.parametrize("quantity,unit", [
    ("pressure", "GPa"), ("band gap", "eV"), ("temperature", "K"),
    ("formation energy", "eV/atom"),
])
def test_minus_equivalence(quantity, unit):
    question = f"What is the {quantity} of MgO?"
    answer = f"The {quantity} is −8.20 {unit}."
    assert check(question, answer).violations
    assert check(question, answer) == check(question, answer.replace("−", "-"))
    assert _predict(question, answer)["predicted_numeric_value"] == "-8.20"


@pytest.mark.parametrize("formula,amount,flag", [
    ("MgO", "1.6 eV/f.u.", False), ("MgO", "2.1 eV/f.u.", True),
    ("MgO", "−8.1 eV / fu", True), ("MgO", "−8 eV/fu", False),
    ("Al2O3", "5 eV per formula unit", False), ("Al2O3", "5.2 eV/f.u.", True),
    ("MgO", "1.6 eV/atom", True), ("MgO", "0.8 eV per atom", False),
    ("MgO", "1.6 eV", False), ("the sample", "5 eV/f.u.", False),
    ("MgO and TiO2", "10 eV/f.u.", False), ("Ca(OH)2", "10 eV/f.u.", False),
    ("Li0.5CoO2", "20 eV/f.u.", False), ("K", "2 eV/f.u.", True),
])
def test_energy_basis(formula, amount, flag):
    question = f"What is the formation energy of {formula}?"
    for answer in (amount, f"The formation energy is {amount}."):
        assert (FE in check(question, answer).violations) is flag


def test_exact_numeric_comparison():
    long_decimal = "0.12345678901234567890123456789012345"
    assert _normalise("numeric_value", long_decimal + "00") == long_decimal
    assert _normalise("numeric_value", "−2.30") == "-2.3"
    assert _normalise("numeric_value", "-0.00") == "0"


def test_reextract_preserves_annotations():
    original = pd.read_csv(DEFAULT_INPUT, dtype=str, keep_default_na=False)
    revised = reextract(original)
    pd.testing.assert_frame_equal(original.filter(regex="^(?!pred_)"), revised.filter(regex="^(?!pred_)"))
    for col in original.filter(regex="^pred_"):
        if col != "pred_numeric_value":
            assert original[col].equals(revised[col])
    results = evaluate(revised).set_index("extraction_type")
    assert list(results.loc["numeric_value", ["tp","fp","fn"]]) == [45,0,0]
    assert list(results.loc["overall_micro", ["tp","fp","fn"]]) == [265,28,231]
    assert evaluate(original).iloc[-1].tp == 259


def test_canonical_rebuild(tmp_path):
    subprocess.run([sys.executable, str(ROOT/"scripts/build_canonical_evaluation_dataset_v3.py"),
                    "--output-dir", str(tmp_path)], check=True)
    assert len(list(tmp_path.glob("*.jsonl"))) == 6
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (inputs()/"data/processed/canonical_v3"/path.name).read_bytes()
