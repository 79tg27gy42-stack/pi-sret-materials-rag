from pathlib import Path
import hashlib
from pydantic import Field, model_validator
from pi_sret_mcp.schemas import Text, Identifier
from pi_sret_evaluation_agent.contracts import StrictModel, Document
from pi_sret_evaluation_agent.mcp_host import make_server, run_stdio


class LocateInput(StrictModel):
    documents: list[Document] = Field(default_factory=list, max_length=20)
    quote: Text | None = None

    @model_validator(mode="after")
    def bounds_and_ids(self):
        if sum(len(d.text) for d in self.documents) > 60000:
            raise ValueError("total context exceeds 60000 characters")
        ids = [d.document_id or f"context-{i+1}" for i, d in enumerate(self.documents)]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate document identifiers")
        return self


class VerifyInput(LocateInput):
    document_id: Identifier
    start: int = Field(ge=0, strict=True)
    end: int = Field(ge=0, strict=True)
    quote: Text


def context_records(documents):
    return [{"document_id": d.document_id or f"context-{i+1}",
             "original_document_id": d.document_id, "ordinal": i+1, "text": d.text,
             "context_sha256": hashlib.sha256(d.text.encode()).hexdigest(),
             "source": {"doi": d.doi, "source_url": d.source_url, "source_reference": d.source_reference},
             "source_status": "provided_unverified" if d.doi or d.source_url else "incomplete"}
            for i, d in enumerate(documents)]


def envelope(status, contexts, matches):
    return {"location_status": status, "contexts": [{k: v for k, v in d.items() if k != "text"} for d in contexts],
            "matches": matches, "offset_convention": "Python Unicode code points; zero-based [start,end); original text unchanged",
            "scientific_support_status": "not_assessed", "pi_sret_rule_trigger_span": "not_available_from_original_core",
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def locate_evidence(request: LocateInput) -> dict:
    docs = context_records(request.documents)
    if not docs or request.quote is None:
        return envelope("insufficient_input", docs, [])
    matches = []
    truncated = False
    for doc in docs:
        cursor = 0
        while True:
            start = doc["text"].find(request.quote, cursor)
            if start < 0:
                break
            if len(matches) >= 100:
                truncated = True
                break
            matches.append({"document_id": doc["document_id"], "start": start, "end": start+len(request.quote),
                            "quote": request.quote, "context_sha256": doc["context_sha256"], "source": doc["source"]})
            cursor = start + 1
    result = envelope("found" if matches else "not_found", docs, matches)
    result["matches_truncated_at_100"] = truncated
    return result


def verify_evidence_reference(request: VerifyInput) -> dict:
    docs = context_records(request.documents)
    doc = next((d for d in docs if d["document_id"] == request.document_id), None)
    valid = doc is not None and request.start < request.end <= len(doc["text"]) and doc["text"][request.start:request.end] == request.quote
    status = "reference_verified" if valid else ("document_not_found" if doc is None else "reference_mismatch")
    result = envelope(status, docs, [])
    result["reference"] = {"document_id": request.document_id, "start": request.start, "end": request.end, "quote": request.quote}
    result["reference_valid"] = valid
    return result


OUTPUT_SCHEMA = {"type": "object", "required": ["location_status", "contexts", "matches", "scientific_support_status", "implementation_sha256"],
                 "properties": {"location_status": {"type": "string"}, "contexts": {"type": "array"}, "matches": {"type": "array"}, "scientific_support_status": {"const": "not_assessed"}, "implementation_sha256": {"type": "string"}}}
app = make_server("pi-sret-evidence-mcp", {
    "locate_evidence": ("Find exact caller-supplied quotations in numbered, unchanged contexts; return document IDs and character offsets. No scientific entailment or PI-SRET trigger-span claim; never invent DOI.", LocateInput, OUTPUT_SCHEMA, locate_evidence),
    "verify_evidence_reference": ("Verify an exact quote and Unicode [start,end) reference against the supplied original context. Verifies string presence only, not scientific support.", VerifyInput, OUTPUT_SCHEMA, verify_evidence_reference)})

def main():
    run_stdio(app)

if __name__ == "__main__":
    main()
