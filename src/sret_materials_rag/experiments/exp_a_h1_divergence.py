"""Direct scoring entry point shared by the local and MCP paths."""
from sret_materials_rag.evaluation.constraints import evaluate_material_qa_constraints
from sret_materials_rag.evaluation.faithfulness_evaluators import (
    FaithfulnessEvaluator, build_faithfulness_evaluator,
)
from sret_materials_rag.models import QASample, ScoredSample


def score_sample(sample: QASample, faithfulness_evaluator: FaithfulnessEvaluator) -> ScoredSample:
    constraint_result = evaluate_material_qa_constraints(sample.question, sample.answer)
    if sample.faithfulness_score is not None:
        faithfulness_score = float(sample.faithfulness_score)
        faithfulness_method = "provided_column"
    else:
        faithfulness_result = faithfulness_evaluator.score(
            question=sample.question,
            answer=sample.answer,
            retrieved_context=sample.retrieved_context,
        )
        faithfulness_score = faithfulness_result.score
        faithfulness_method = faithfulness_result.method

    return ScoredSample(
        sample_id=sample.sample_id,
        domain=sample.domain,
        document_status=sample.document_status,
        faithfulness_score=faithfulness_score,
        faithfulness_method=faithfulness_method,
        constraint_score=constraint_result.score,
        constraint_violations=constraint_result.violations,
    )
