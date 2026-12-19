#!/usr/bin/env python3
"""Recompute PI-SRET alert and internal-reference intervals with Python and NumPy."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inputs import inputs
import argparse
import csv
import json
import numpy as np

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("root", type=Path, help="PI-SRET checkout or folder of input CSVs")
root = inputs(cli.parse_args().root)
filename = "ragas_with_local_semantic_baselines.csv"
source = root / filename
if not source.is_file():
    source = root / "results/canonical_v3_q1_evidence" / filename
with source.open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))

def supported(row):
    return float(row["ragas_faithfulness"]) >= 0.8

def interval(label, sample, expected):
    # Preserve first occurrence order. Within each stratum, resample tasks
    # with replacement and keep all rows from each selected task.
    tasks = {}
    for row in sample:
        task = row["base_task_id"]
        hit = supported(row) and float(row["pi_sret_constraint_score"]) == 0.0
        tasks.setdefault(task, []).append(int(hit))
    total = np.array([len(vals) for vals in tasks.values()])
    hits = np.array([sum(vals) for vals in tasks.values()])
    n = len(tasks)
    draws = np.random.default_rng(42).integers(0, n, size=(5000, n))
    rates = hits[draws].sum(axis=1) / total[draws].sum(axis=1)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    print(f"{label}: n_tasks={n}, n_selected/n={hits.sum()}/{total.sum()}, "
          f"fraction={hits.sum()/total.sum():.8f}, 95% interval=[{lo:.8f}, {hi:.8f}]")
    if (n, hits.sum(), total.sum(), round(100*lo,1), round(100*hi,1)) != expected:
        raise ValueError("Mismatch in "+label)

print("NumPy", np.__version__, "| base_task_id cluster bootstrap | 5000 resamples | seed 42")
interval("Joint", rows, (289, 54, 372, 10.3, 19.6))
interval("Conditional", [r for r in rows if supported(r)], (176, 54, 222, 17.3, 32.7))

# Independent recomputation of the five published reference statistics.
def locate(directory, name):
    direct = root / name
    return direct if direct.is_file() else root / directory / name

labels_path = locate("data/annotations", "expert_review_adjudicated_v3.csv")
ci_path = locate("results/canonical_v3_q1_evidence", "expert_review_metrics_v3.json")
reference = json.loads(ci_path.read_text(encoding="utf-8-sig"))["auto_vs_third_human_adjudicated_ci"]
groups = {}
binary = {"True": 1, "False": 0}
with labels_path.open(encoding="utf-8-sig", newline="") as stream:
    for row in csv.DictReader(stream):
        gold = binary[row["human_final_violation"]]
        pred = binary[row["auto_violation"]]
        groups.setdefault(row["base_task_id"], np.zeros(4, dtype=int))[2*gold+pred] += 1
n = len(groups)
samples = np.random.default_rng(42).integers(0, n, size=(5000, n))
tn, fp, fn, tp = np.array(list(groups.values()))[samples].sum(axis=1).T
total = tp+fp+tn+fn
p = (tp+tn)/total
pe = ((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/total**2
metrics = {"agreement": p, "kappa": (p-pe)/(1-pe), "precision": tp/(tp+fp),
           "recall": tp/(tp+fn), "f1": 2*tp/(2*tp+fp+fn)}
print(f"Archived reference: n_tasks={n}, n_rows={sum(x.sum() for x in groups.values())}")
for key, values in metrics.items():
    low, high = np.quantile(values, [0.025, 0.975])
    expected = [reference[key]["low"], reference[key]["high"]]
    np.testing.assert_allclose([low, high], expected, rtol=1e-10)
    print(f"{key:10} [{low:.8f}, {high:.8f}]  matches archived interval")
