"""Strict task and invocation contracts; raw tool outputs remain separate."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from pi_sret_mcp.schemas import Text, Identifier, Method, Status


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Document(StrictModel):
    document_id: Identifier | None = None
    text: Text
    doi: str | None = Field(default=None, max_length=512)
    source_url: str | None = Field(default=None, max_length=2048)
    source_reference: str | None = Field(default=None, max_length=2048)


class EvaluationTask(StrictModel):
    task_id: Identifier
    sample_id: Identifier
    question: Text | None = None
    answer: Text | None = None
    retrieved_context: Text | None = None
    document_status: Status = "unknown"
    evaluator_method: Method = "lexical_overlap"
    dimensions: list[Literal["scientific", "semantic", "evidence"]] = Field(default_factory=lambda: ["scientific", "semantic"])
    request_evidence: bool = False
    evidence_quote: Text | None = None
    documents: list[Document] = Field(default_factory=list, max_length=20)
    # A caller-defined display operating point, never a new scientific score.
    semantic_threshold: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class ArtifactReference(StrictModel):
    path: str
    sha256: str


class Invocation(StrictModel):
    evaluation_id: str
    task_id: str
    invocation_id: str
    tool_name: str
    server_name: str
    tool_version: str | None
    input_reference: ArtifactReference | None
    output_reference: ArtifactReference | None
    invocation_status: Literal["success", "tool_error", "transport_error", "timeout", "not_called", "not_applicable", "conditions_insufficient"]
    execution_time: float | None = Field(default=None, ge=0)
    error_information: dict | None
    source_reference: dict
    core_version_or_hash: dict
    selection_reason: str
    attempt: int = Field(ge=0)


class FinalReport(StrictModel):
    # Mode-specific timing/transition/narrative metadata extends the common envelope.
    model_config = ConfigDict(extra="allow", strict=True)
    evaluation_id: str
    task_id: str
    mode: Literal["deterministic_workflow", "codex_agent"]
    status: Literal["completed", "partial", "verified", "NOT_VERIFIED"]
    input_sha256: str
    normalized_view: dict
    tool_raw_outputs: dict
    invocations: list[Invocation]
    discovery_references: dict[str, ArtifactReference]
    trace_tail_hash: str
    actual_call_attempts: int = Field(ge=0)
