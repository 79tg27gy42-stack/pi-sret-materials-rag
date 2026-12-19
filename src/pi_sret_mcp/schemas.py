"""Protocol validation only; no scientific scoring logic."""
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, model_validator

MAX_TEXT_CHARS = 20_000
MAX_TOTAL_TEXT_CHARS = 40_000


def nonblank(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        raise ValueError("must contain non-whitespace characters")
    return value


def number_only(value: object) -> object:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a JSON number, not a boolean or string")
    return value


Text = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=MAX_TEXT_CHARS), BeforeValidator(nonblank)]
Identifier = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=256), BeforeValidator(nonblank)]
Source = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=2048), BeforeValidator(nonblank)]
Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False), BeforeValidator(number_only)]
Method = Literal["lexical_overlap", "nli_heuristic", "embedding_similarity_hashing"]
Status = Literal["current", "outdated_or_incorrect", "incomplete", "unknown"]


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sample_id: Identifier
    question: Text
    answer: Text
    retrieved_context: Text
    document_status: Status = "unknown"
    faithfulness_method: Method = "lexical_overlap"
    faithfulness_score: Score | None = None
    score_source: Source | None = None
    response_id: Identifier | None = None

    @model_validator(mode="after")
    def check_resources_and_source(self) -> "EvaluationRequest":
        if sum(len(s) for s in (self.question, self.answer, self.retrieved_context)) > MAX_TOTAL_TEXT_CHARS:
            raise ValueError("question + answer + retrieved_context exceed 40000 characters")
        if self.faithfulness_score is not None and self.score_source is None:
            raise ValueError("a non-empty score_source is required for a provided score")
        return self


class OriginalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sample_id: str
    domain: str
    document_status: str
    faithfulness_score: float = Field(allow_inf_nan=False)
    faithfulness_method: str
    constraint_score: float = Field(allow_inf_nan=False)
    constraint_violations: list[str]


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    core_entrypoint: str
    core_sha256: str
    execution_mode: Literal["local_proxy", "provided_score"]
    score_source: str | None
    response_id: str | None
    source_commit: None


class EvaluationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    original_result: OriginalResult
    provenance: Provenance


def input_schema() -> dict:
    schema = EvaluationRequest.model_json_schema()
    # Cross-field/resource constraints are enforced by Pydantic as well.
    schema["allOf"] = [{
        "if": {"required": ["faithfulness_score"], "properties": {"faithfulness_score": {"type": "number"}}},
        "then": {"required": ["score_source"], "properties": {"score_source": {"type": "string", "minLength": 1}}},
    }]
    schema["description"] = "Single existing response. Each scientific text <=20000 characters; combined <=40000. Whitespace-only fields rejected. No truncation."
    return schema
