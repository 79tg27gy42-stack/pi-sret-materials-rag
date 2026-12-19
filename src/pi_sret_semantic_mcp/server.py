from dataclasses import asdict
from pydantic import model_validator
from pi_sret_mcp.schemas import Text, Method
from pi_sret_mcp.adapter import local_evaluator, core_digest
from pi_sret_evaluation_agent.contracts import StrictModel
from pi_sret_evaluation_agent.mcp_host import make_server, run_stdio


_LOADED_CORE_HASH = core_digest()


class SemanticInput(StrictModel):
    question: Text
    answer: Text
    retrieved_context: Text
    evaluator_method: Method = "lexical_overlap"

    @model_validator(mode="after")
    def limit_total(self):
        if sum(map(len, [self.question, self.answer, self.retrieved_context])) > 40000:
            raise ValueError("combined text exceeds 40000 characters")
        return self


def evaluate_semantic_support(request: SemanticInput) -> dict:
    if core_digest() != _LOADED_CORE_HASH:
        raise RuntimeError("scientific core changed; restart and verify")
    # Reuse the existing safe factory adapter and the ORIGINAL evaluator.score.
    result = local_evaluator(request.evaluator_method).score(
        question=request.question, answer=request.answer, retrieved_context=request.retrieved_context)
    if result.method != request.evaluator_method:
        raise RuntimeError("unexpected original evaluator method")
    return {"original_result": asdict(result), "execution_status": "computed",
            "source": {"kind": "local_proxy", "entrypoint": "sret_materials_rag.evaluation.faithfulness_evaluators.build_faithfulness_evaluator"},
            "core_sha256": _LOADED_CORE_HASH,
            "limitations": ["Not trained NLI or learned embedding inference", "Not RAGAS or scientific truth", "No external model calls"]}


OUTPUT_SCHEMA = {"type": "object", "required": ["original_result", "execution_status", "source", "core_sha256", "limitations"],
                 "properties": {"original_result": {"type": "object"}, "execution_status": {"const": "computed"}, "source": {"type": "object"}, "core_sha256": {"type": "string"}, "limitations": {"type": "array", "items": {"type": "string"}}}}
app = make_server("pi-sret-semantic-mcp", {"evaluate_semantic_support": (
    "Compute original local support proxies. Lexical overlap, rule NLI proxy, or hashing cosine only; no trained model, RAGAS or scientific truth judgment.", SemanticInput, OUTPUT_SCHEMA, evaluate_semantic_support)})

def main():
    run_stdio(app)

if __name__ == "__main__":
    main()
