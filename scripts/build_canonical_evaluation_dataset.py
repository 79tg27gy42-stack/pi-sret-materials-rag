from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]


def _load_source_records(spec: dict) -> list[dict]:
    path = ROOT / spec["path"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for row in rows:
        question = str(row.get("question", "")).strip()
        context = str(row.get("retrieved_context", "")).strip()
        answer = str(row.get("answer", row.get("qwen_answer", ""))).strip()
        raw_sample_id = str(row.get("sample_id", "")).strip()
        response_id = _stable_id(
            "resp",
            [
                spec["source_dataset"],
                spec["model"],
                spec["mode"],
                raw_sample_id,
                answer,
            ],
        )
        context_id = _stable_id("ctx", [context])
        question_id = _stable_id("q", [question])
        constraint_family = _infer_constraint_family(raw_sample_id, question, answer, str(row.get("expected_constraints", "")))
        source_kind = _infer_source_kind(row, spec)
        natural_noise_type = str(row.get("natural_noise_type", "") or "")
        out.append(
            {
                "response_id": response_id,
                "raw_sample_id": raw_sample_id,
                "base_task_id": "",
                "question_id": question_id,
                "context_id": context_id,
                "domain": str(row.get("domain", "materials") or "materials"),
                "source_dataset": spec["source_dataset"],
                "dataset_role": spec["dataset_role"],
                "source_kind": source_kind,
                "model": spec["model"],
                "mode": spec["mode"],
                "question": question,
                "retrieved_context": context,
                "answer": answer,
                "document_status": str(row.get("document_status", "unknown") or "unknown"),
                "constraint_family": constraint_family,
                "expected_constraints": _normalize_expected_constraints(row.get("expected_constraints", "")),
                "provided_faithfulness_score": _to_float_or_none(row.get("faithfulness_score")),
                "provided_faithfulness_method": str(row.get("faithfulness_method", "") or ""),
                "natural_noise_type": natural_noise_type,
                "source_id": str(row.get("source_id", "") or ""),
                "source_url": str(row.get("source_url", row.get("source", "")) or ""),
                "retrieved_source_id": str(row.get("retrieved_source_id", "") or ""),
                "target_source_id": str(row.get("target_source_id", "") or ""),
                "include_primary_manifest": bool(spec["include_primary"]),
                "include_llm_judge_pool": bool(spec["include_llm_pool"]),
                "recommended_for_ragas": bool(spec["include_llm_pool"]),
                "recommended_for_dual_judge": bool(spec["include_llm_pool"]),
            }
        )
    return out


def _assign_base_task_ids(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], str] = {}
    for record in records:
        material_key = _infer_material_key(record["raw_sample_id"], record["question"], record["source_id"])
        task_key = _infer_task_key(record["raw_sample_id"], record["question"], record["constraint_family"])
        key = (record["domain"], material_key, task_key)
        if key not in groups:
            groups[key] = _stable_id("task", list(key))
        record["base_task_id"] = groups[key]
        record["material_or_source_key"] = material_key
        record["task_type"] = task_key
    return records


def _infer_material_key(sample_id: str, question: str, source_id: str) -> str:
    if source_id:
        return source_id
    match = re.search(r"(?:large_)?(?:rag_)?(?:h2_\w+_)?mpc_(\d{4})", sample_id)
    if match:
        return f"mpc_{match.group(1)}"
    match = re.search(r"natural_arxiv_(?:current|mismatch)_(\d{4})", sample_id)
    if match:
        return f"natural_arxiv_{match.group(1)}"
    formula = _extract_formula_from_question(question)
    return formula or _stable_id("entity", [question])[:16]


def _infer_task_key(sample_id: str, question: str, constraint_family: str) -> str:
    lower = f"{sample_id} {question}".lower()
    if "band gap" in lower or "gap" in lower:
        return "band_gap"
    if "stable" in lower or "stability" in lower:
        return "stability"
    if "temperature" in lower or " kelvin" in lower:
        return "temperature"
    if "pressure" in lower:
        return "pressure"
    if "superconduct" in lower:
        return "superconductivity"
    if "chemical" in lower or "formula" in lower:
        return "chemical_formula"
    if constraint_family != "none":
        return constraint_family
    return "general_claim"


def _infer_constraint_family(sample_id: str, question: str, answer: str, expected: str) -> str:
    text = " ".join([sample_id, question, answer, expected]).lower()
    if "band_gap" in text or "band gap" in text:
        return "band_gap"
    if "formation" in text:
        return "formation_energy"
    if "stable" in text or "stability" in text or "hull" in text:
        return "stability"
    if "chemical" in text or "formula" in text or "symbols" in text:
        return "chemical_formula"
    if "temperature" in text or re.search(r"\b-?\d+(?:\.\d+)?\s*k\b", text):
        return "temperature"
    if "pressure" in text or re.search(r"\b-?\d+(?:\.\d+)?\s*gpa\b", text):
        return "pressure"
    if "superconduct" in text:
        return "superconductivity"
    if "arxiv" in text:
        return "natural_claim"
    return "none"


def _infer_source_kind(row: dict, spec: dict) -> str:
    if spec["dataset_role"] == "natural_source_linked":
        return "real_arxiv_abstract"
    source = str(row.get("source", ""))
    context = str(row.get("retrieved_context", "")).lower()
    if "materialsproject.org" in source or "materials project reports" in context:
        return "materials_project_derived"
    if "arxiv.org" in source or "arxiv source:" in context:
        return "real_arxiv_abstract"
    if "constraint_coverage" in source:
        return "synthetic_constraint_probe"
    if spec["dataset_role"].startswith("controlled") or spec["dataset_role"] == "local_rag":
        return "controlled_materials_stress"
    return "derived_response"


def _extract_formula_from_question(question: str) -> str:
    match = re.search(r"\b(?:of|is|for)\s+([A-Z][A-Za-z0-9]*)\b", question)
    return match.group(1) if match else ""


def _normalize_expected_constraints(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    text = str(value or "").strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"[;,]", text) if part.strip()]


def _stratified_sample(records: list[dict], *, n: int, key_fields: list[str]) -> list[dict]:
    if n >= len(records):
        return sorted(records, key=lambda r: r["response_id"])
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        key = tuple(record.get(field, "") for field in key_fields)
        strata[key].append(record)

    if n < len(strata):
        raise ValueError("Sample size must cover every stratum")
    for values in strata.values():
        values.sort(key=lambda r: r["response_id"])

    selected: list[dict] = []
    quotas = {}
    remaining = n
    strata_items = sorted(strata.items(), key=lambda item: (len(item[1]), item[0]), reverse=True)
    for key, values in strata_items:
        quota = max(1, round(n * len(values) / len(records)))
        quota = min(quota, len(values))
        quotas[key] = quota
        remaining -= quota
    while remaining < 0:
        for key in sorted(quotas, key=lambda k: quotas[k], reverse=True):
            if remaining == 0:
                break
            if quotas[key] > 1:
                quotas[key] -= 1
                remaining += 1
    while remaining > 0:
        for key, values in strata_items:
            if remaining == 0:
                break
            if quotas[key] < len(values):
                quotas[key] += 1
                remaining -= 1

    for key, quota in quotas.items():
        selected.extend(strata[key][:quota])
    selected = sorted(selected, key=lambda r: (r["dataset_role"], r["model"], r["mode"], r["response_id"]))
    return selected[:n]


def _build_report(
    records: list[dict],
    primary: list[dict],
    llm_pool: list[dict],
    ragas_372: list[dict],
    dual_200: list[dict],
) -> dict:
    return {
        "version": "canonical_v3",
        "sizes": {
            "evaluation_manifest_all_records": len(records),
            "primary_response_manifest": len(primary),
            "llm_judge_full_pool": len(llm_pool),
            "ragas_stratified_372": len(ragas_372),
            "dual_judge_stratified_200": len(dual_200),
            "unique_base_tasks_primary": len({r["base_task_id"] for r in primary}),
            "unique_contexts_primary": len({r["context_id"] for r in primary}),
            "unique_questions_primary": len({r["question_id"] for r in primary}),
        },
        "primary_breakdown": _breakdown(primary),
        "llm_pool_breakdown": _breakdown(llm_pool),
        "ragas_372_breakdown": _breakdown(ragas_372),
        "dual_200_breakdown": _breakdown(dual_200),
        "quality_notes": [
            "Counts distinguish base tasks from evaluated response records; model/mode variants are not treated as independent base tasks.",
            "The RAGAS and dual-judge subsets are deterministic stratified samples over dataset role, model, mode, document status, and constraint family.",
            "The natural arXiv split is source-linked to real arXiv metadata, while controlled stress splits remain diagnostic rather than natural benchmark data.",
        ],
    }


def _breakdown(records: list[dict]) -> dict:
    return {
        "by_dataset_role": dict(Counter(r["dataset_role"] for r in records)),
        "by_source_dataset": dict(Counter(r["source_dataset"] for r in records)),
        "by_model": dict(Counter(r["model"] for r in records)),
        "by_mode": dict(Counter(r["mode"] for r in records)),
        "by_document_status": dict(Counter(r["document_status"] for r in records)),
        "by_constraint_family": dict(Counter(r["constraint_family"] for r in records)),
        "by_source_kind": dict(Counter(r["source_kind"] for r in records)),
    }


def _write_markdown_report(path: Path, report: dict) -> None:
    lines = [
        "# Canonical PI-SRET Evaluation Dataset v3",
        "",
        "This dataset separates base scientific tasks from evaluated response records.",
        "A single base task can have multiple response records from different generators or modes.",
        "",
        "## Sizes",
        "",
        "| split | n |",
        "| --- | ---: |",
    ]
    for key, value in report["sizes"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(["", "## Recommended Usage", ""])
    lines.extend(
        [
            "- Use `primary_response_manifest_v3.jsonl` for paper-level response-record statistics.",
            "- Use `llm_judge_full_pool_v3.jsonl` for full-coverage LLM-as-Judge scoring.",
            "- Use `ragas_stratified_372_v3.jsonl` for real RAGAS calibration.",
            "- Use `dual_judge_stratified_200_v3.jsonl` for two-model agreement and Cohen's kappa.",
            "- Report both response-record counts and unique base-task counts.",
        ]
    )
    for section in ["primary_breakdown", "llm_pool_breakdown", "ragas_372_breakdown", "dual_200_breakdown"]:
        lines.extend(["", f"## {section}", ""])
        for name, values in report[section].items():
            lines.extend(["", f"### {name}", "", "| value | n |", "| --- | ---: |"])
            for key, value in values.items():
                lines.append(f"| {key or 'blank'} | {value} |")
    lines.extend(["", "## Quality Notes", ""])
    for note in report["quality_notes"]:
        lines.append(f"- {note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_schema(path: Path) -> None:
    fields = [
        ("response_id", "Stable ID for one evaluated answer."),
        ("base_task_id", "Stable ID for the underlying scientific QA task."),
        ("raw_sample_id", "Original source-file sample ID."),
        ("source_dataset", "Original dataset/source split name."),
        ("dataset_role", "Controlled, local RAG, LLM generation, or natural source-linked role."),
        ("source_kind", "Real source or controlled/synthetic derivation class."),
        ("model", "Generator or response source."),
        ("mode", "Generation/retrieval mode."),
        ("question", "Question text."),
        ("retrieved_context", "Retrieved evidence text."),
        ("answer", "Evaluated answer."),
        ("document_status", "current/outdated_or_incorrect/incomplete/unknown."),
        ("constraint_family", "Primary targeted constraint family inferred for stratification."),
        ("provided_faithfulness_score", "Existing score, if supplied by original file."),
        ("include_llm_judge_pool", "Whether this response belongs to the full LLM judge pool."),
        ("recommended_for_ragas", "Whether this response is eligible for RAGAS stratified sampling."),
    ]
    lines = ["# Canonical Dataset Schema v3", "", "| field | meaning |", "| --- | --- |"]
    lines.extend(f"| `{field}` | {desc} |" for field, desc in fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            clean = dict(row)
            clean.pop("include_primary_manifest", None)
            handle.write(json.dumps(clean, ensure_ascii=False) + "\n")


def _stable_id(prefix: str, parts: list[str]) -> str:
    digest = hashlib.sha1("\n".join(str(part) for part in parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _to_float_or_none(value) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None
