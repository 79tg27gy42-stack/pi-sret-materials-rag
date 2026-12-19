#!/usr/bin/env python3
"""Check archived PI-SRET tables using Python 3.10+ and its standard library.

Usage: python3 check_public.py ROOT
ROOT is a repository checkout at b01d2abcbdcc7cac704ea00e9406481de643b422,
or a checkout with the frozen rule module.
No network calls, model execution, label adjudication or bootstrap resampling.
"""
import argparse
import subprocess
import csv
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from itertools import combinations
from math import isclose
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inputs import inputs
from statistics import mean


def check(condition, what):
    if not condition:
        raise ValueError("Check failed: " + what)


def read(name):
    if name in {"scores", "system_summary", "pairwise_comparisons"}:
        subdir = "results/frozen_heldout_rag_v3"
    elif name == "extraction_gold_audit":
        subdir = "data/audits"
    elif name == "expert_review_adjudicated_v3":
        subdir = "data/annotations"
    else:
        subdir = "results/canonical_v3_q1_evidence"
    filename = name if name.endswith(".json") else name + ".csv"
    for folder in (root, root / subdir):
        path = folder / filename
        if path.is_file():
            break
    else:
        matches = list(root.rglob(filename))
        check(len(matches) == 1, f"{filename} missing or ambiguous")
        path = matches[0]
    with path.open(encoding="utf-8-sig", newline="") as f:
        return json.load(f) if path.suffix == ".json" else list(csv.DictReader(f))


def index(rows, key="response_id"):
    table = {v[key]: v for v in rows}
    check(len(table) == len(rows) and "" not in table, "unique nonempty " + key)
    return table


def counts(rows, key):
    return ", ".join(f"{k}={v}" for k, v in sorted(Counter(x[key] for x in rows).items()))


def text_pair(v):
    return v["question"], v["retrieved_context"]


def flag(s):
    return {"True": True, "False": False}[s]


def ratio(x, n):
    return f"{x/n:.4f}" if n else "   NA "


def prf(tp, fp, fn):
    return "  ".join([ratio(tp, tp+fp), ratio(tp, tp+fn), ratio(2*tp, 2*tp+fp+fn)])


def items(cell, kind):
    # Same normalization conventions as scripts/evaluate_extraction_audit.py.
    vals = {" ".join(x.lower().split()) for x in cell.split(";") if x.strip()}
    if kind == "unit":
        aliases = {"kelvin": "k", "ev per atom": "ev/atom", "ev / atom": "ev/atom"}
        return {aliases.get(x, x) for x in vals}
    if kind == "numeric_value":
        out = set()
        for x in vals:
            try:
                out.add(Decimal(x))
            except InvalidOperation:
                out.add(x)
        return out
    return vals


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
root = inputs(parser.parse_args().root)
rag = index(read("ragas_with_local_semantic_baselines"))
ref = index(read("expert_review_adjudicated_v3"))
fields = index(read("extraction_gold_audit"), "record_id")
metrics = read("metrics.json")
G = "pi_sret_constraint_score"
F = "ragas_faithfulness"
cutoff = float(metrics["faithfulness_threshold"])
check(cutoff == 0.8, "RAGAS threshold")
high = {i for i, v in rag.items() if float(v[F]) >= cutoff}
alerts = {i for i, v in rag.items() if float(v[G]) == 0}
D = high & alerts
truth = {i: flag(v["human_final_violation"]) for i, v in ref.items()}
check(fields.keys() < ref.keys() < rag.keys(), "strict nesting of response IDs")
check(all(rag[i]["base_task_id"] == v["base_task_id"] for i, v in ref.items()), "base tasks")
check(all((i in alerts) == flag(v["auto_violation"]) for i, v in ref.items()), "automatic labels")
check(all(fields[i][k] == rag[i][k] for i in fields for k in ("question", "answer")), "field texts")
check(all(bool(v["pi_sret_violations"]) == (i in alerts) for i, v in rag.items()), "alert labels")
check(len(D) == metrics["ragas"]["divergence_cases"], "diagnostic count")
print("1. ID linkage: field audit < archived reference < diagnostic pool (strict subsets)")
print("Pool                     responses  base tasks  distinct (question, context, answer)")
generated = {i for i, v in rag.items() if v["dataset_role"] == "llm_generation"}
for name, keys in [("Diagnostic", rag), ("Reference", ref), ("Field", fields), ("High", high),
                   ("D", D), ("Generated", generated), ("Generated, high", generated & high)]:
    triples = {(*text_pair(rag[i]), rag[i]["answer"]) for i in keys}
    print(f"{name:24} {len(keys):9}  {len({rag[i]['base_task_id'] for i in keys}):10}  {len(triples):8}")

ranks = Counter(tuple(re.findall(r"\[rank=(\d+)\s", rag[i]["retrieved_context"])) for i in generated)
check(ranks == {("1", "2", "3"): 79}, "ranked passages")
print("Ranked passages in model contexts:", sorted(ranks.items()))
scores_by_text = defaultdict(set)
for i in generated:
    scores_by_text[(*text_pair(rag[i]), rag[i]["answer"])].add(float(rag[i][F]))
print("Generated triples with multiple F values:", sum(len(s) > 1 for s in scores_by_text.values()),
      "of which crossing the cutoff:", sum(min(s) < cutoff <= max(s) for s in scores_by_text.values()))
print("\n2. High = RAGAS F >= 0.8. Alert = G = 0. D = High AND Alert.")
print("Reference +, - and missing count responses within D only.")
print("Source                            n  High Alert    D  D/High   Ref+ Ref-  Missing")
for role in sorted({v["dataset_role"] for v in rag.values()}) + ["All"]:
    ids = {i for i, v in rag.items() if role == "All" or v["dataset_role"] == role}
    h, d = len(ids & high), ids & D
    t = Counter(truth.get(i) for i in d)
    print(f"{role:30} {len(ids):4} {h:5} {len(ids & alerts):5} {len(d):4} {ratio(len(d),h)}"
          f"  {t[True]:5} {t[False]:4} {t[None]:8}")
print(f"D/all = {len(D)/len(rag):.4f}. F = 1 in {sum(float(v[F])==1 for v in rag.values())} total,"
      f" including {sum(float(rag[i][F])==1 for i in D)}/{len(D)} in D.")
print("Assigned families in D:", counts([rag[i] for i in D], "constraint_family"))
print("Document status in D:", counts([rag[i] for i in D], "document_status"))
labels = {i: rag[i]["pi_sret_violations"].split(";") for i in D}
hits = Counter(label for row in labels.values() for label in row)
check(hits == {x["pi_sret_violation"]: x["count"] for x in metrics["ragas"]["divergence_by_violation"]},
      "per-rule triggers")
print(f"{sum(hits.values())} rule hits, {sum(len(x)>1 for x in labels.values())} multi-hit responses")
for k in sorted(hits, key=lambda k: (-hits[k], k)):
    print(f"  {hits[k]:2}  {k}")
print("Symbol alerts by source:", counts([rag[i] for i in D if "valid_chemical_symbols" in labels[i]], "dataset_role"))
print("Archived counts only (no rule re-execution):",
      ", ".join(f"{x['variant']}={x['divergence_cases']}" for x in metrics["constraint_ablation"]["ragas"]))

print("\n3. Estimator-specific cutoffs, retaining ties")
sets = {}
for v in read("semantic_estimator_overlap_summary_v3"):
    m, col, threshold = v["estimator"], v["score_column"], float(v["high_support_threshold"])
    selected = {i for i, x in rag.items() if float(x[col]) >= threshold}
    sets[m] = selected & alerts
    check(len(sets[m]) == int(v["high_support_low_constraint_cases"]), "estimator counts")
    print(f"{m:11} cutoff={threshold:.9f}   high={len(selected)}   D={len(sets[m]):3}")
check(sets["RAGAS"] == D, "RAGAS D")
matrix = index(read("semantic_estimator_jaccard_matrix_v3"), "estimator")
print("Jaccard for D sets (intersection / union)")
for m, n in combinations(sets, 2):
    a, b = len(sets[m] & sets[n]), len(sets[m] | sets[n])
    check(isclose(a/b, float(matrix[m][n])), "Jaccard " + m + "/" + n)
    print(f"  {m:10} {n:10}  {a:3}/{b:3} = {a/b:.6f}")

print("\n4. Response decisions against archived final labels (positive = violation)")
errors = {i for i in ref if (i in alerts) != truth[i]}
print(f"Initial columns agree on {sum(v['是否存在科学违规_A']==v['是否存在科学违规_B'] for v in ref.values())}/{len(ref)}."
      f" Field audit includes {len(errors & fields.keys())}/{len(errors)} disagreements with PI-SRET.")
print("Protocol and archived final binary labels agree on",
      sum(flag(v["protocol_adjudicated_violation"]) == truth[i] for i, v in ref.items()), "of", len(ref))
reference_metrics = read("expert_review_metrics_v3.json")
print("Decision        TP   FP   FN   TN    Precision Recall  F1      Agreement Kappa")
for name, col in [("PI-SRET", "auto"), ("Qwen-max", "qwen_max"), ("Qwen-plus", "qwen_plus")]:
    c = Counter((truth[i], flag(v[col+"_violation"])) for i, v in ref.items())
    tp, fp, fn, tn = (c[x] for x in [(1, 1), (0, 1), (1, 0), (0, 0)])
    n = len(ref)
    summary = reference_metrics[col+"_vs_third_human_adjudicated"]
    check([tp, fp, fn, tn] == [summary[k] for k in ("tp", "fp", "fn", "tn")], "confusion " + name)
    observed = (tp+tn)/n
    expected = ((tp+fn)*(tp+fp) + (tn+fp)*(tn+fn))/(n*n)
    print(f"{name:13}{tp:5}{fp:5}{fn:5}{tn:5}    {prf(tp,fp,fn)}   {observed:.4f}  {(observed-expected)/(1-expected):.4f}")

print("Support-stratified counts, restricted to the reference set")
for name, ids in [("High", high & ref.keys()), ("Below", ref.keys() - high)]:
    c = Counter((truth[i], i in alerts) for i in ids)
    tp, fp, fn, tn = (c[x] for x in [(1, 1), (0, 1), (1, 0), (0, 0)])
    print(f"{name:6} n={len(ids)} TP={tp} FP={fp} FN={fn} TN={tn} precision={ratio(tp,tp+fp)}")
    if name == "High":
        check((tp,fp,fn,tn)==(21,15,1,84),"high-support comparison")
        print("High-support false negatives:", sorted(rag[i]["sample_id"] for i in ids if truth[i] and i not in alerts))
        print("High-support false positives by triggered label(s):", counts([rag[i] for i in ids if not truth[i] and i in alerts],"pi_sret_violations"))
diff = [i for i,v in ref.items() if v["是否存在科学违规_A"] != v["是否存在科学违规_B"]]
print("Initial disagreements by A, B, final:", sorted(Counter((ref[i]["是否存在科学违规_A"],ref[i]["是否存在科学违规_B"],truth[i]) for i in diff).items()))
print("\n5. Original archived fields before re-extraction")
print("Field             Gold Pred   TP   FP   FN    Precision Recall  F1")
totals = [0, 0, 0]
for row in read("extraction_audit_results"):
    k = row["extraction_type"]
    if k == "overall_micro":
        tp, fp, fn = totals
    else:
        tp = fp = fn = 0
        for x in fields.values():
            pred, gold = items(x["pred_"+k], k), items(x["gold_"+k], k)
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
        totals = [a+b for a, b in zip(totals, (tp, fp, fn))]
    check((tp, fp, fn) == tuple(int(row[v]) for v in ("tp", "fp", "fn")), "field " + k)
    print(f"{k:17}{tp+fn:5}{tp+fp:5}{tp:5}{fp:5}{fn:5}    {prf(tp,fp,fn)}")

recheck = Path(__file__).resolve().parents[2] / "recheck.py"
updated = json.loads(subprocess.check_output([sys.executable, "-B", str(recheck), str(root)]))
print("Re-extraction from the original decimal strings, after minus normalization")
for name in ("numeric_value", "overall_micro"):
    c = updated["field_counts"][name]
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    print(f"{name:17}{tp+fn:5}{tp+fp:5}{tp:5}{fp:5}{fn:5}    {prf(tp,fp,fn)}")

print("\n6. Frozen generation comparison")
scores = read("scores")
index(scores)
print("Distinct question strings shared with diagnostic pool:", len({x["question"] for x in scores} & {x["question"] for x in rag.values()}))
print(f"{len(scores)} responses. Shared base tasks with diagnostic pool:",
      len({x["base_task_id"] for x in scores} & {x["base_task_id"] for x in rag.values()}))
for k in ("document_status", "task_type", "constraint_family"):
    print(k, counts(scores, k))
cols = ["lexical_support", "embedding_support", "nli_support", G]
models = {}
print("System           Weighting     Lexical   Hashing   NLI      G")
for v in read("system_summary"):
    name = v["system"]
    rows = [x for x in scores if x["model"] == name]
    models[name] = index(rows, "raw_sample_id")
    groups = defaultdict(list)
    for x in rows:
        groups[text_pair(x)].append(x)
    ntasks = len({x["base_task_id"] for x in rows})
    check(len(rows) == int(v["n_responses"]) and ntasks == int(v["n_base_tasks"]), "sample sizes")
    means = [mean(float(x[k]) for x in rows) for k in cols]
    equal = [mean(mean(float(x[k]) for x in g) for g in groups.values()) for k in cols]
    check(all(isclose(a, float(v["mean_"+k])) for k, a in zip(cols, means)), "system means")
    for unit, values in [("row", means), ("text pair", equal)]:
        print(f"{name:16} {unit:11}" + "".join(f"  {a:.6f}" for a in values))
    same = sum(len({x["answer"] for x in g}) == 1 for g in groups.values())
    fixed = sum(len({tuple(x[k] for k in cols) for x in g}) == 1 for g in groups.values())
    check(all(len({x["task_type"] for x in g}) == 1 for g in groups.values()), "one task type per pair")
    sizes = list(map(len, groups.values()))
    print(f"  {len(rows)} IDs / {ntasks} tasks / {len(groups)} text pairs ({min(sizes)}-{max(sizes)} rows per pair)."
          f" One unique answer in {same}/{len(groups)} groups, identical scores in {fixed}/{len(groups)}.")
    print("  Task types by distinct text pair:", counts([g[0] for g in groups.values()], "task_type"))

print("Paired differences by raw_sample_id (left minus right). Intervals copied from the archive.")
for v in read("pairwise_comparisons"):
    a, b, k = v["system_left"], v["system_right"], v["metric"]
    left, right = models[a], models[b]
    check(left.keys() == right.keys() and len(left) == int(v["paired_prompts"]), "paired IDs")
    check(all(text_pair(left[i]) == text_pair(right[i]) and
              left[i]["base_task_id"] == right[i]["base_task_id"] for i in left), "paired inputs")
    delta = mean(float(left[i][k]) - float(right[i][k]) for i in left)
    check(isclose(delta, float(v["mean_difference_left_minus_right"])), "paired difference")
    print(f"{a:15} {b:12} {k:25} {delta:+.6f}   [{float(v['ci_low']):+.6f}, {float(v['ci_high']):+.6f}]")
print("\nChecks completed. The calculations use archived tables. No models or bootstraps were rerun in this script.")
