"""Content-hashed artifact references and an append-only invocation hash chain."""
from pathlib import Path
import hashlib
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class TraceStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.previous = "0" * 64

    def save(self, relative, value):
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = canonical(value)
        path.write_bytes(data)
        return {"path": relative, "sha256": hashlib.sha256(data).hexdigest()}

    def append(self, record):
        payload = {"previous_hash": self.previous, "record": record}
        entry_hash = digest(payload)
        with (self.directory / "invocations.jsonl").open("ab") as handle:
            handle.write(canonical({**payload, "entry_hash": entry_hash}) + b"\n")
        self.previous = entry_hash


def verify_trace(directory):
    directory = Path(directory)
    previous = "0" * 64
    records = []
    for line in (directory / "invocations.jsonl").read_text().splitlines():
        entry = json.loads(line)
        assert entry["previous_hash"] == previous
        assert digest({"previous_hash": previous, "record": entry["record"]}) == entry["entry_hash"]
        previous = entry["entry_hash"]
        record = entry["record"]
        for name in ["input_reference", "output_reference"]:
            ref = record.get(name)
            if ref:
                path = (directory / ref["path"]).resolve()
                assert directory.resolve() in path.parents
                assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
        records.append(record)
    report = json.loads((directory / "report.json").read_text())
    assert report["trace_tail_hash"] == previous
    assert report["invocations"] == records
    raw = json.loads((directory / "input.json").read_text())
    assert digest(raw) == report["input_sha256"]
    for server, ref in report["discovery_references"].items():
        assert hashlib.sha256((directory / ref["path"]).read_bytes()).hexdigest() == ref["sha256"]
    from .contracts import EvaluationTask
    from .workflow import normalized_view
    task = EvaluationTask.model_validate(json.loads((directory / "normalized_task.json").read_text()))
    assert report["normalized_view"] == normalized_view(report["tool_raw_outputs"], task)
    raw_by_tool = {}
    for record in records:
        if record.get("output_reference"):
            raw_by_tool[record["tool_name"]] = json.loads((directory / record["output_reference"]["path"]).read_text())
    assert raw_by_tool == report["tool_raw_outputs"]
    return {"verified": True, "invocations": len(records), "trace_tail_hash": previous}
