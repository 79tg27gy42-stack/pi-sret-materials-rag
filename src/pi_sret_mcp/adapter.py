"""Convert validated protocol fields to upstream objects and preserve their result."""
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
from threading import Lock

from sret_materials_rag.experiments.exp_a_h1_divergence import score_sample
from sret_materials_rag.evaluation.faithfulness_evaluators import build_faithfulness_evaluator
from sret_materials_rag.models import QASample

from .schemas import EvaluationRequest, EvaluationResponse

CORE_ENTRYPOINT = "sret_materials_rag.experiments.exp_a_h1_divergence.score_sample"
CORE_DIR = Path(__file__).resolve().parents[1] / "sret_materials_rag"
_FACTORY_LOCK = Lock()


def core_file_hashes() -> dict[str, str]:
    return {
        p.relative_to(CORE_DIR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(CORE_DIR.rglob("*.py"))
    }


def core_digest() -> str:
    # Portable digest of the complete original Python core, independent of absolute path.
    data = "".join(f"{path}\0{sha}\n" for path, sha in core_file_hashes().items())
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


_LOADED_CORE_SHA256 = core_digest()


def local_evaluator(method: str):
    if method not in {"lexical_overlap", "nli_heuristic", "embedding_similarity_hashing"}:
        raise ValueError("unsupported local evaluator")
    # The upstream factory consults this switch during construction. Disable it
    # under a lock and restore the embedding host's environment afterwards.
    with _FACTORY_LOCK:
        previous = os.environ.get("SRET_ENABLE_SENTENCE_TRANSFORMER")
        try:
            os.environ["SRET_ENABLE_SENTENCE_TRANSFORMER"] = "0"
            evaluator = build_faithfulness_evaluator(method)
        finally:
            if previous is None:
                os.environ.pop("SRET_ENABLE_SENTENCE_TRANSFORMER", None)
            else:
                os.environ["SRET_ENABLE_SENTENCE_TRANSFORMER"] = previous
    if method == "embedding_similarity_hashing" and getattr(evaluator, "_model", None) is not None:
        raise RuntimeError("local hashing evaluator unexpectedly loaded a model")
    return evaluator


def evaluate_request(request: EvaluationRequest) -> dict:
    if core_digest() != _LOADED_CORE_SHA256:
        raise RuntimeError("upstream source changed; restart and reverify the server")
    sample = QASample(
        sample_id=request.sample_id,
        question=request.question,
        answer=request.answer,
        retrieved_context=request.retrieved_context,
        document_status=request.document_status,
        faithfulness_score=request.faithfulness_score,
    )
    # Even for provided scores, upstream is responsible for provided_column precedence.
    result = score_sample(sample, local_evaluator(request.faithfulness_method))
    expected_method = "provided_column" if request.faithfulness_score is not None else request.faithfulness_method
    if result.faithfulness_method != expected_method:
        raise RuntimeError("unexpected upstream evaluator method")
    output = {
        "original_result": asdict(result),
        "provenance": {
            "core_entrypoint": CORE_ENTRYPOINT,
            "core_sha256": _LOADED_CORE_SHA256,
            "execution_mode": "provided_score" if request.faithfulness_score is not None else "local_proxy",
            "score_source": request.score_source,
            "response_id": request.response_id,
            # The reviewed project has no verifiable Git identity.
            "source_commit": None,
        },
    }
    # Validate without coercing or modifying the original serialized result.
    EvaluationResponse.model_validate(output)
    return output
