#!/usr/bin/env python3
"""Check case-level statistics. No model calls or changes to archived labels.
Usage: python3 check_cases.py ROOT    (repository at b01d2abc or flat table directory)
"""
import csv
import re
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.inputs import inputs
from decimal import Decimal

root = inputs(Path(sys.argv[1]))
prefix = "results/canonical_v3_q1_evidence"


def rows(name, folder=prefix):
    file = root / folder / (name + ".csv")
    if not file.exists():
        file = root / (name + ".csv")
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def by_id(values, n):
    result = {r["response_id"]: r for r in values}
    assert len(result) == len(values) == n and "" not in result
    return result


def dist(ids):
    return tuple(sum(labels.get(i) == x for i in ids) for x in ("True", "False", None))


r = by_id(rows("ragas_with_local_semantic_baselines"), 372)
labels = {i: v["human_final_violation"] for i, v in by_id(
    rows("expert_review_adjudicated_v3", "data/annotations"), 200).items()}
assert labels.keys() <= r.keys() and set(labels.values()) == {"True", "False"}
alerts = {i for i, v in r.items() if float(v["pi_sret_constraint_score"]) == 0}
assert alerts == {i for i, v in r.items() if v["pi_sret_violations"]}
sets = {}
print("High support, high and alerted, reference + / - / absent among those alerts")
for t in rows("semantic_estimator_overlap_summary_v3"):
    h = {i for i, v in r.items() if float(v[t["score_column"]]) >= float(t["high_support_threshold"])}
    d = h & alerts
    sets[t["estimator"]] = d
    assert len(d) == int(t["high_support_low_constraint_cases"]) and len(alerts) == int(t["pi_sret_violation_set_size"])
    print(t["estimator"], len(h), len(d), *dist(d))
    if t["estimator"] == "RAGAS":
        high = h
d = sets["RAGAS"]
assert len(d) == 54 and len({r[i]["base_task_id"] for i in d}) == 53
print("Support stratum, TP FP FN TN (all available labels)")
for name, h in [("high", high), ("lower", set(r)-high), ("all", set(r))]:
    print(name, *dist(h & alerts)[:2], *dist(h - alerts)[:2])
print("RAGAS-only vs hashing-only and shared, reference + / - / absent")
for tag, s in [("RAGAS only", d-sets["Hashing"]), ("Hashing only", sets["Hashing"]-d),
               ("Both", d & sets["Hashing"])]:
    print(tag, len(s), *dist(s))

rules = {
    "elemental_formation_energy_reference_conflict": "FE-02",
    "formation_energy_typical_range": "FE-01", "valid_chemical_symbols": "CF-01",
    "cautious_superconductivity_claim": "SC-01", "cautious_stability_claim": "ST-01",
    "band_gap_physical_range": "BG-02", "non_negative_band_gap": "BG-01",
    "non_negative_absolute_temperature": "TEMP-01", "non_negative_pressure": "PRES-01",
    "conductivity_band_gap_consistency": "COND-01"}
groups = defaultdict(set)
tasks = defaultdict(list)
for i in sorted(d):
    row = r[i]
    combo = tuple(sorted(rules[x] for x in row["pi_sret_violations"].split(";")))
    groups[combo].add(i)
    tasks[row["base_task_id"]].append(i)
print("Mutually exclusive rule combinations among the 54 alerts, total / + / - / absent")
for key, s in sorted(groups.items()):
    print(" & ".join(key), len(s), *dist(s))
assert sum(map(len, groups.values())) == 54
assert sum(len(k)*len(g) for k, g in groups.items()) == 61
fe = set().union(*(ids for k, ids in groups.items() if "FE-01" in k or "FE-02" in k))
assert dist(fe) == (7, 8, 7)
print("Formation energy cases. Status and label are distinct. Values are eV/atom.")
by_status = defaultdict(set)
for i in sorted(fe, key=lambda j:r[j]["sample_id"]):
    x = r[i]
    by_status[x["document_status"]].add(i)
    answer = Decimal(re.search(r"is ([-.0-9]+) eV/atom", x["answer"])[1])
    context = x["retrieved_context"]
    if x["document_status"] == "current":
        mp = re.search(r"(mp-\d+)", context)[1]
        val = Decimal(re.search(r"Formation energy per atom: ([-.0-9]+)", context)[1])
        hull = Decimal(re.search(r"Energy above hull: ([-.0-9]+)", context)[1])
        assert answer == val and val > 0 and abs(val-hull) < Decimal("1e-10")
        assert mp not in x["answer"]
        print(x["sample_id"], mp, labels.get(i), val, hull)
    else:
        assert x["document_status"] == "outdated_or_incorrect"
        assert answer == Decimal("5.5") and "5.5 eV/atom" in context
        print(x["sample_id"], re.search(r"(mp-\d+)", context)[1], labels.get(i), answer)
for status, ids in sorted(by_status.items()):
    print(status, len(ids), *dist(ids))
pairs = [g for g in tasks.values() if len(g)>1]
assert len(pairs)==1
pair = pairs[0]
assert len(pair)==2 and dist(pair)==(1,1,0)
assert len({r[i]["question"] for i in pair})==1
assert all("mp-1181265" in r[i]["retrieved_context"] and "H2" in r[i]["question"]
           and float(r[i]["ragas_faithfulness"])==1 and i in groups[("FE-01",)] for i in pair)
print("Two high-support alerts on the same task with different reference labels:")
for i in sorted(pair):
    print(r[i]["sample_id"],r[i]["base_task_id"],r[i]["question"],r[i]["answer"],labels[i])
fp = {i for i in alerts if labels.get(i)=="False"}
assert len(fp)==15 and fp <= d
for key in [("CF-01",),("SC-01",)]:
    print(key, "false positive sample IDs", sorted(r[i]["sample_id"] for i in fp & groups[key]))
print("All case checks passed. Counts are for the archived sample only.")
