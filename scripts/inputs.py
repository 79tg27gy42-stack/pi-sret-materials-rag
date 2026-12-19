"""Read the cited analysis inputs without tracking copies in the source tree.

A full Git clone works offline. For a shallow clone or a source ZIP, set
PI_SRET_INPUTS to a local checkout of the revision specified below.
"""
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

REVISION = "b01d2abcbdcc7cac704ea00e9406481de643b422"
ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "data/annotations/expert_review_adjudicated_v3.csv",
    "data/audits/extraction_gold_audit.csv",
    "data/sources/materials_project_candidates_v3.csv",
    *("data/processed/canonical_v3/" + name for name in (
        "expert_review_stratified_200_v3_chinese_blind.csv",
        "dataset_quality_report_v3.json", "schema_v3.md", "dataset_card_v3.md",
        "evaluation_manifest_v3.jsonl", "full_response_manifest_v3.jsonl",
        "primary_response_manifest_v3.jsonl", "llm_judge_full_pool_v3.jsonl",
        "ragas_stratified_372_v3.jsonl", "dual_judge_stratified_200_v3.jsonl",
        "frozen_heldout_rag_756_v3.jsonl",
    )),
    *("results/canonical_v3_q1_evidence/" + name for name in (
        "domain_guard_sensitivity.csv", "metrics.json", "expert_review_metrics_v3.json",
        "ragas_with_local_semantic_baselines.csv", "extraction_audit_results.csv",
        "semantic_estimator_overlap_summary_v3.csv", "semantic_estimator_jaccard_matrix_v3.csv",
    )),
    *("results/frozen_heldout_rag_v3/" + name for name in (
        "scores.csv", "metrics.json", "system_summary.csv", "pairwise_comparisons.csv",
    )),
)


@lru_cache(maxsize=1)
def _snapshot():
    temp = TemporaryDirectory(prefix="pi-sret-")
    try:
        for relative in FILES:
            dest = Path(temp.name) / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as stream:
                subprocess.run(
                    ["git", "-C", str(ROOT), "cat-file", "blob", f"{REVISION}:{relative}"],
                    stdout=stream, stderr=subprocess.PIPE, check=True,
                    env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
                )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        temp.cleanup()
        raise RuntimeError(
            f"Clone the full repository or set PI_SRET_INPUTS to a checkout of {REVISION}."
        ) from error
    return temp


def inputs(directory=None):
    """Use an explicit archive, the configured archive or a temporary local export."""
    if directory is not None and Path(directory).resolve() != ROOT:
        return Path(directory).resolve()
    if os.environ.get("PI_SRET_INPUTS"):
        return Path(os.environ["PI_SRET_INPUTS"]).expanduser().resolve()
    return Path(_snapshot().name)
