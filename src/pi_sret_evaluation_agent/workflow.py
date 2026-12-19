"""Deterministic baseline. Scientific computation always crosses actual MCP."""
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, asdict
from pathlib import Path
import os
import hashlib
import importlib.metadata
import sys
import time
import uuid

from mcp import Client, StdioServerParameters
from .contracts import EvaluationTask, Invocation
from .trace import TraceStore, digest

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ServerSpec:
    name: str
    module: str
    command: str = sys.executable
    args_override: list[str] | None = None
    env: dict[str, str] = field(default_factory=dict)

    def parameters(self):
        env = {"PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]),
               "PYTHONDONTWRITEBYTECODE": "1", **self.env}
        return StdioServerParameters(command=self.command, args=self.args_override or ["-B", "-m", self.module], env=env)


def default_servers():
    return [ServerSpec("pi-sret", "pi_sret_mcp.server"), ServerSpec("pi-semantic", "pi_sret_semantic_mcp.server"), ServerSpec("pi-evidence", "pi_sret_evidence_mcp.server")]


def environment_identity():
    from pi_sret_mcp.adapter import core_digest
    return {"scientific_core_sha256": core_digest(), "python": sys.version,
            "packages": {name: importlib.metadata.version(name) for name in ["mcp", "pydantic", "numpy", "pandas", "scikit-learn"]},
            "new_server_hashes": {name: hashlib.sha256((ROOT/"src"/name/"server.py").read_bytes()).hexdigest() for name in ["pi_sret_semantic_mcp", "pi_sret_evidence_mcp"]}}


def payload(raw):
    return raw.get("structuredContent", raw.get("structured_content")) if raw and not raw.get("isError", raw.get("is_error", False)) else None


def normalized_view(latest, task):
    scientific = payload(latest.get("evaluate_pi_sret"))
    semantic = payload(latest.get("evaluate_semantic_support"))
    evidence = payload(latest.get("locate_evidence"))
    verification = payload(latest.get("verify_evidence_reference"))
    if scientific and (not isinstance(scientific.get("original_result"), dict) or not {"sample_id", "domain", "document_status", "faithfulness_score", "faithfulness_method", "constraint_score", "constraint_violations"} <= scientific["original_result"].keys()):
        scientific = None
    if semantic and (not isinstance(semantic.get("original_result"), dict) or not {"score", "method", "rationale"} <= semantic["original_result"].keys()):
        semantic = None
    if evidence and not {"location_status", "matches", "contexts"} <= evidence.keys():
        evidence = None
    original = scientific["original_result"] if scientific else None
    semantics = semantic["original_result"] if semantic else None
    return {
        "scientific": {"state": ("constraint_hit" if original["constraint_violations"] else "no_covered_violation_detected") if original else "not_evaluated",
                       "original_result": original, "rule_trigger_spans": "not_available_from_original_core"},
        "semantic": {"state": "computed" if semantic else "not_evaluated", "original_result": semantics,
                     "requested_operating_threshold": task.semantic_threshold,
                     "below_requested_threshold": semantics["score"] < task.semantic_threshold if semantics and task.semantic_threshold is not None else None},
        "evidence": {"state": evidence["location_status"] if evidence else "not_evaluated", "location_result": evidence,
                     "reference_verification": verification, "scientific_support_status": "not_assessed"},
        "limitations": ["G=1 means no implemented-rule breach detected, not full scientific correctness",
                        "Support proxies are not scientific truth; no aggregated or new scientific score",
                        "Missing evidence is not a scientific rule violation; exact matches are not entailment",
                        "PI-SRET does not return scientific claim/trigger spans; quote spans are evidence-only"]}


async def run_workflow(raw_input, output_directory, servers=None, *, max_retries=1):
    if not isinstance(max_retries, int) or isinstance(max_retries, bool) or not 0 <= max_retries <= 2:
        raise ValueError("max_retries must be 0..2")
    task = EvaluationTask.model_validate(raw_input)
    store = TraceStore(output_directory)
    store.save("input.json", raw_input)
    store.save("normalized_task.json", task.model_dump())
    evaluation_id = str(uuid.uuid4())
    started = time.perf_counter()
    transitions = [{"state": "input_validated"}, {"state": "discovering_tools"}]
    invocations, latest, clients, inventories, discovery_refs, connections = [], {}, {}, {}, {}, {}
    server_specs = servers or default_servers()
    store.save("servers.json", [asdict(s) for s in server_specs])
    store.save("environment.json", environment_identity())
    assert len({s.name for s in server_specs}) == len(server_specs)

    async with AsyncExitStack() as stack:
        for spec in server_specs:
            errlog = stack.enter_context((store.directory / (spec.name + "_stderr.log")).open("w", encoding="utf-8"))
            try:
                client = await stack.enter_async_context(Client(spec.parameters(), read_timeout_seconds=15, cache=None))
                listing = await client.list_tools()
                raw_listing = listing.model_dump(by_alias=True)
                inventories[spec.name] = {t.name: t for t in listing.tools}
                clients[spec.name] = client
                discovery_refs[spec.name] = store.save(f"discovery/{spec.name}.json", raw_listing)
                connections[spec.name] = {"status": "connected", "server_info": client.server_info.model_dump(by_alias=True) if client.server_info else None,
                                          "protocol": client.protocol_version, "command": spec.command, "args": spec.parameters().args}
            except Exception as exc:
                connections[spec.name] = {"status": "failed", "error_type": type(exc).__name__}
                discovery_refs[spec.name] = store.save(f"discovery/{spec.name}.json", connections[spec.name])
        store.save("connections.json", connections)
        transitions.append({"state": "selecting_tools"})

        def version(server):
            return (connections.get(server, {}).get("server_info") or {}).get("version")

        def record(server, tool, status, reason, *, elapsed=0.0, error=None, input_ref=None, output_ref=None, attempt=0, core=None):
            invocation = Invocation(evaluation_id=evaluation_id, task_id=task.task_id, invocation_id=f"call-{len(invocations)+1:03d}",
                tool_name=tool, server_name=server, tool_version=version(server), input_reference=input_ref, output_reference=output_ref,
                invocation_status=status, execution_time=elapsed, error_information=error,
                source_reference={"document_ids": [d.document_id or f"context-{i+1}" for i,d in enumerate(task.documents)], "sample_id": task.sample_id, "context_text_available_in": input_ref},
                core_version_or_hash=core or {}, selection_reason=reason, attempt=attempt).model_dump()
            invocations.append(invocation);store.append(invocation)
            return invocation

        async def invoke(server, tool, arguments, reason):
            if server not in clients:
                record(server, tool, "transport_error", reason, error={"type": "connection_unavailable"})
                return None
            if tool not in inventories.get(server, {}):
                record(server, tool, "not_applicable", reason, error={"type": "tool_not_discovered"})
                return None
            import jsonschema
            try:
                jsonschema.validate(arguments, inventories[server][tool].input_schema)
            except jsonschema.ValidationError:
                record(server, tool, "conditions_insufficient", reason, error={"type": "schema_validation_failed"})
                return None
            for attempt in range(1, max_retries+2):
                prefix = f"calls/{len(invocations)+1:03d}"
                input_ref = store.save(prefix + "_input.json", arguments)
                clock = time.perf_counter()
                try:
                    result = await clients[server].call_tool(tool, arguments)
                    raw = result.model_dump(by_alias=True)
                    output_ref = store.save(prefix + "_output.json", raw)
                    output = raw.get("structuredContent") or {}
                    core = {k: output[k] for k in ["core_sha256", "implementation_sha256"] if k in output}
                    core.update(output.get("provenance", {}))
                    status = "tool_error" if result.is_error else "success"
                    error = {"type": "tool_reported_error"} if result.is_error else None
                    if not result.is_error and inventories[server][tool].output_schema:
                        try:
                            jsonschema.validate(output, inventories[server][tool].output_schema)
                        except jsonschema.ValidationError:
                            status, error = "tool_error", {"type": "invalid_output_schema"}
                    record(server, tool, status, reason, elapsed=time.perf_counter()-clock, error=error, input_ref=input_ref, output_ref=output_ref, attempt=attempt, core=core)
                    latest[tool] = raw
                    if status == "success":
                        return output
                    if error and error["type"] == "invalid_output_schema":
                        return None
                    retryable = bool(output.get("error", {}).get("retryable"))
                    if not retryable:
                        return None
                except Exception as exc:
                    status = "timeout" if "timeout" in type(exc).__name__.lower() else "transport_error"
                    record(server, tool, status, reason, elapsed=time.perf_counter()-clock, error={"type": type(exc).__name__}, input_ref=input_ref, attempt=attempt)
                if attempt > max_retries:
                    return None

        ready = all((task.question, task.answer, task.retrieved_context))
        science_args = {"sample_id": task.sample_id, "question": task.question, "answer": task.answer, "retrieved_context": task.retrieved_context,
                        "document_status": task.document_status, "faithfulness_method": task.evaluator_method}
        for dimension, server, tool, arguments in [
            ("scientific", "pi-sret", "evaluate_pi_sret", science_args),
            ("semantic", "pi-semantic", "evaluate_semantic_support", {"question": task.question, "answer": task.answer, "retrieved_context": task.retrieved_context, "evaluator_method": task.evaluator_method})]:
            if dimension not in task.dimensions:
                record(server, tool, "not_called", "dimension not requested")
            elif not ready:
                record(server, tool, "conditions_insufficient", "question, answer or context missing")
            else:
                transitions.append({"state": "calling", "server": server, "tool": tool})
                await invoke(server, tool, arguments, "requested base evaluation dimension; original scientific function/proxy only")
        need_evidence = task.request_evidence or "evidence" in task.dimensions or task.evidence_quote is not None
        documents = [d.model_dump() for d in task.documents]
        if not documents and task.retrieved_context:
            documents = [{"document_id": "context-1", "text": task.retrieved_context, "source_reference": f"caller-supplied context of {task.sample_id}"}]
        if need_evidence:
            located = await invoke("pi-evidence", "locate_evidence", {"documents": documents, "quote": task.evidence_quote}, "explicit quote/reference need; do not infer scientific trigger spans")
            if located and located["matches"]:
                match = located["matches"][0]
                await invoke("pi-evidence", "verify_evidence_reference", {"documents": documents, **{k: match[k] for k in ["document_id", "start", "end", "quote"]}}, "verify first located reference against original context")
            else:
                record("pi-evidence", "verify_evidence_reference", "not_applicable", "no located reference to verify")
        else:
            record("pi-evidence", "locate_evidence", "not_called", "no requested quote/evidence location need")
            record("pi-evidence", "verify_evidence_reference", "not_called", "no requested reference")
        transitions.append({"state": "integrating_results"})
        view = normalized_view(latest, task)
        bad = any(i["invocation_status"] in {"tool_error", "transport_error", "timeout", "conditions_insufficient"} for i in invocations)
        conditions = view["evidence"]["state"] == "insufficient_input"
        end_state = "partial" if bad or conditions else "completed"
        transitions.append({"state": end_state})
        report = {"evaluation_id": evaluation_id, "task_id": task.task_id, "mode": "deterministic_workflow", "status": end_state,
                  "input_sha256": digest(raw_input), "normalized_view": view, "tool_raw_outputs": latest,
                  "invocations": invocations, "discovery_references": discovery_refs, "trace_tail_hash": store.previous,
                  "transitions": transitions, "elapsed_seconds_including_startup": time.perf_counter()-started,
                  "actual_call_attempts": sum(i["attempt"] > 0 for i in invocations), "agent_narrative": None,
                  "evidence_reference_warning": "Reference presence is not scientific support. Claim-trigger spans are unavailable."}
    # Server subprocesses have closed before publishing final report.
    report["connections_closed"] = True
    from .contracts import FinalReport
    FinalReport.model_validate(report)
    store.save("report.json", report)
    return report
