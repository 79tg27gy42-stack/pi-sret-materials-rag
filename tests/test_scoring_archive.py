"""Compare the scientific rules and three local support measures with every scored response."""
import csv
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.inputs import inputs
from sret_materials_rag.evaluation.faithfulness_evaluators import (
    EmbeddingSimilarityFaithfulnessEvaluator,
    LexicalOverlapFaithfulnessEvaluator,
    NLIHeuristicFaithfulnessEvaluator,
)
from sret_materials_rag.experiments.exp_a_h1_divergence import score_sample
from sret_materials_rag.models import QASample


def test_archived_scores(monkeypatch):
    monkeypatch.delenv("SRET_ENABLE_SENTENCE_TRANSFORMER", raising=False)
    path = inputs() / "results/canonical_v3_q1_evidence/ragas_with_local_semantic_baselines.csv"
    evaluators = {
        "lexical_overlap_score": LexicalOverlapFaithfulnessEvaluator(),
        "embedding_similarity_hashing_score": EmbeddingSimilarityFaithfulnessEvaluator(),
        "nli_heuristic_score": NLIHeuristicFaithfulnessEvaluator(),
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["response_id"] for row in rows}) == 372
    for row in rows:
        text = {k: row[k] for k in ("question", "retrieved_context", "answer")}
        sample = QASample(sample_id=row["sample_id"], document_status=row["document_status"],
                          faithfulness_score=float(row["ragas_faithfulness"]), **text)
        actual = score_sample(sample, evaluators["lexical_overlap_score"])
        assert actual.constraint_score == float(row["pi_sret_constraint_score"]), row["response_id"]
        assert ";".join(actual.constraint_violations) == row["pi_sret_violations"], row["response_id"]
        for column, evaluator in evaluators.items():
            assert evaluator.score(**text).score == pytest.approx(float(row[column]), abs=1e-12, rel=0)


def test_reference_analysis():
    import json
    entry = Path(__file__).resolve().parents[1] / "recheck.py"
    result = json.loads(subprocess.check_output([sys.executable, "-B", str(entry)]))
    assert result["full"]["n"] == 200
    assert result["high"]["n"] == 121
    assert result["minus_normalization"]["full"]["fp"] == result["full"]["fp"] + 1
    assert result["minus_normalization"]["high"]["f1"] == result["high"]["f1"]
