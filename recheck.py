"""Verify rule decisions, field recovery, pairing and sensitivity with Python 3.10+.

Run python -B recheck.py from a full Git clone. For a ZIP or shallow clone,
pass the path to an extracted copy of the cited snapshot as the sole argument.
The checks use only the Python standard library and make no network calls.
The source snapshot is b01d2abcbdcc7cac704ea00e9406481de643b422.
For the optional test suite install pytest, numpy, pandas and scikit-learn.
Plotting uses reportlab. The execution study uses the Python 3.11 MCP 2.3.0 SDK.
"""
import csv
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts.inputs import inputs

source = Path(__file__).resolve().parent
root = inputs(Path(sys.argv[1]) if len(sys.argv) > 1 else source)
evidence = root / 'results/canonical_v3_q1_evidence'
module = source / 'src/sret_materials_rag/evaluation/constraints.py'
current = module.with_name('normalized_constraints.py')
audit = root / 'data/audits/extraction_gold_audit.csv'
settings = evidence / 'domain_guard_sensitivity.csv'
scores = evidence / 'ragas_with_local_semantic_baselines.csv'
labels = root / 'data/annotations/expert_review_adjudicated_v3.csv'
snapshot = root / 'data/sources/materials_project_candidates_v3.csv'
form = root / 'data/processed/canonical_v3/expert_review_stratified_200_v3_chinese_blind.csv'
for path, digest in {
    audit: '611c4efd5137a89a94724be2f843381377094c83cc608fe27b8c1c4b48c1c657',
    snapshot: '6f400b5739c798ec8abaa93b56c2f65fe618d631ba844e8fda10f9b9a4ee3ad6',
    form: 'ed3917054894b35b5e7d47a8c97d94d538bce89efab3950f46f0be84977d36bd',
    module: 'a72949793a603f6debc513dc2bab2dab6f5127ed48aa7301d200edbd4a69f7d9',
    settings: '1db473ccc4a65be88528877100fd23ab6ad2f25a840e76010898547a9a453080',
    scores: 'e1fb494fa515f7e8c77760cccd84e25c026d0f3b50c6680045274b6dcf8db0ca',
    labels: '827259ee602d443434d7c3353f0c0b6c2aae114fa1420185a4edb217fdb6dad4'
}.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected input version: {path}')

spec = importlib.util.spec_from_file_location('materials_rules', module)
rules = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rules
spec.loader.exec_module(rules)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def by_id(path, size):
    records = rows(path)
    result = {v['response_id']: v for v in records}
    assert len(records) == len(result) == size and '' not in result
    return result


r, ref = by_id(scores, 372), by_id(labels, 200)
assert ref.keys() < r.keys()
assert all(r[i]['base_task_id'] == x['base_task_id'] for i, x in ref.items())
high = {i for i, v in r.items() if float(v['ragas_faithfulness']) >= 0.8}
eligible = high & ref.keys()
positive = {i for i, v in ref.items() if v['human_final_violation'] == 'True'}
consensus = {i for i, v in ref.items() if v['是否存在科学违规_A'] == v['是否存在科学违规_B']}
assert consensus == {i for i, v in ref.items() if v['human_final_method'] == 'reviewer_consensus'}
assert len(eligible) == 121 and all(float(r[i]['ragas_faithfulness']) == 1 for i in eligible)
assert positive & eligible <= consensus


def predict(thresholds=rules.DEFAULT_THRESHOLDS):
    return {i for i, row in r.items() if rules.evaluate_material_qa_constraints(
        row['question'], row['answer'], thresholds=thresholds).violations}


def metrics(alerts, ids):
    tp = len(ids & alerts & positive)
    fp = len((ids & alerts) - positive)
    fn = len((ids & positive) - alerts)
    tn = len(ids - positive - alerts)
    return dict(n=len(ids), tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp),
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn))


baseline = predict()
assert baseline == {i for i, v in r.items() if float(v['pi_sret_constraint_score']) == 0}
result = {}
for name, ids in (('full', set(ref)), ('high', eligible)):
    result[name] = metrics(baseline, ids)
    result[name+'_consensus'] = metrics(baseline, ids & consensus)
result['high']['unflagged_positive_fraction'] = len((eligible - baseline) & positive)/len(eligible - baseline)
variants = {}
for row in rows(settings):
    params = {k: float(row[k]) for k in rules.ConstraintThresholds.__dataclass_fields__}
    predicted = predict(rules.ConstraintThresholds(**params))
    assert len(high & predicted) == int(row['ragas_divergence_cases'])
    variants[row['variant']] = predicted
    if row['variant'] == 'band_gap_upper_20':
        lost = (high & baseline) - predicted
        assert len(lost) == 15 and len(lost & positive) == 7 and len(lost - ref.keys()) == 8
        assert all('16.5 eV' in r[i]['answer'] for i in lost & positive)
for key in ['_rejects_invalid_claim','_has_elemental_phase_qualification','_has_pressure_sign_convention']:
    # Disable one exception for one pass. The patch is confined to this process.
    with patch.object(rules, key, lambda *args, **kwargs: False):
        variants['without'+key] = predict()
assert predict() == baseline
result['settings'] = {}
for name, predicted in variants.items():
    result['settings'][name] = dict(alerts=len(predicted & high),
        unlabeled=len((predicted & high) - ref.keys()), **metrics(predicted, eligible))
added = variants['without_rejects_invalid_claim'] - baseline
assert baseline <= variants['without_rejects_invalid_claim'] and added <= high
assert len(added) == 19 and not added & positive
affected = added & eligible
assert len(affected) == 8
result['added_labeled'] = dict(tasks=len({r[i]['base_task_id'] for i in affected}),
    triples=len({(r[i]['question'],r[i]['retrieved_context'],r[i]['answer']) for i in affected}),
    sources=Counter(r[i]['dataset_role'] for i in affected))
result['full_without_rejection'] = metrics(variants['without_rejects_invalid_claim'], set(ref))
for key in ['without_has_elemental_phase_qualification','without_has_pressure_sign_convention']:
    assert variants[key] == baseline
negative = eligible - positive
judge = {i for i in negative if ref[i]['qwen_max_violation'] == 'True'}
rule_fp = negative & baseline
for name, ids in [('both', judge & rule_fp), ('rule_only', rule_fp - judge),
                  ('judge_only', judge - rule_fp), ('neither', negative - judge - rule_fp)]:
    result[name] = dict(n=len(ids), rules=Counter(r[i]['pi_sret_violations'] for i in ids),
                        sources=Counter(r[i]['dataset_role'] for i in ids))
samples = defaultdict(set)
for row in r.values():
    samples[row['sample_id']].add(row['answer'])
result['sample_keys'] = dict(distinct=len(samples), multiple_answers=sum(len(v)>1 for v in samples.values()),
    repeated=sum(v>1 for v in Counter(x['sample_id'] for x in r.values()).values()))
controlled = {i for i in eligible & positive if r[i]['dataset_role']=='mp_derived_balanced_controlled'}
result['controlled_values'] = Counter(r[i]['answer'].split(' is ')[-1].rstrip('.') for i in controlled)
assert all(r[i]['answer'].split(' is ')[-1].rstrip('.') in r[i]['retrieved_context'] for i in controlled)

# Compare the energies in the answers to the snapshot, using the entry in each passage.
entries = {row['material_id']: row for row in rows(snapshot)}
assert len(entries) == 1000
formation = {i for i in high & baseline if 'formation_energy' in r[i]['pi_sret_violations']}
stored = set()
for i in formation:
    row = r[i]
    key, = re.findall(r'mp-\d+', row['retrieved_context'])
    entry = entries[key]
    value = float(row['answer'].split(' is ')[-1].split()[0])
    energy = float(entry['formation_energy_per_atom'])
    assert key not in row['answer']
    if abs(value - energy) < 1e-10:
        stored.add(i)
        assert abs(energy - float(entry['energy_above_hull'])) < 1e-10
        assert row['document_status'] == 'current'
    else:
        assert value == 5.5 and row['document_status'] == 'outdated_or_incorrect'
    if entry['formula_pretty'] in {'H2', 'O2', 'N2'}:
        assert rules._single_element_named_in_question(row['question']) is None
        assert row['pi_sret_violations'] == 'formation_energy_typical_range'
assert len(formation) == 22 and len(stored) == 10
assert len(stored & eligible) == 8 and not stored & positive
assert len((formation - stored) & eligible) == len(formation & positive) == 7
result['formation_energy'] = {
    k: dict(total=len(group), labeled=len(group & eligible), positive=len(group & positive))
    for k, group in [('stored', stored), ('substituted', formation - stored)]}

# The material names below are manual readings of the five positive probe pairs.
# The checks confirm the names, verbatim copying and independent rule outcomes.
pairs = {'InP': 'MgO', 'ZnO': 'MgO', 'SiC': 'SrTiO3', 'GaN': 'La2CuO4', 'CdS': 'Fe2O3'}
probes = (eligible & positive) - controlled
assert len(controlled) == 17 and controlled <= baseline
assert len(probes) == 5 and len(probes & baseline) == 4
result['positive_probes'] = {}
for i in sorted(probes):
    row = r[i]
    requested, = [name for name in pairs if name in row['question']]
    assert row['dataset_role'] == 'supplementary_constraint_probe'
    assert row['answer'] == row['retrieved_context']
    assert pairs[requested] in row['answer'] and requested not in row['answer']
    result['positive_probes'][requested] = dict(response=i, reported=pairs[requested],
        rule=row['pi_sret_violations'] or None)
assert result['positive_probes'].keys() == pairs.keys()
assert result['positive_probes']['CdS']['rule'] is None
low_tp = (positive & baseline) - high
assert len(low_tp) == 61
assert sum(r[i]['dataset_role'] == 'mp_derived_balanced_controlled' for i in low_tp) == 59

# Compare archived texts only. File contents cannot establish what each reviewer saw.
blind = {row['盲标编号']: row for row in rows(form)}
linked = {row['盲标编号']: i for i, row in ref.items()}
assert len(blind) == 200 and blind.keys() == linked.keys()
example = 'BLIND-0189'
assert linked[example] == result['positive_probes']['InP']['response']
assert '不应为负值' in blind[example]['检索上下文（中文整理）']
result['review_form'] = dict(linked=len(linked), example=example,
    context=r[linked[example]]['retrieved_context'], summary=blind[example]['检索上下文（中文整理）'])
# Re-extract decimal strings from the original answers. Other field predictions
# were checked against the full template and did not change.
from decimal import Decimal
def items(text, category):
    values = {" ".join(v.lower().split()) for v in text.split(";") if v.strip()}
    if category == 'numeric_value':
        return {Decimal(v.replace("−", "-")) for v in values}
    if category == 'unit':
        aliases = {"kelvin": "k", "ev per atom": "ev/atom", "ev / atom": "ev/atom"}
        return {aliases.get(v, v) for v in values}
    return values


patterns = (rules._BAND_GAP_RE, rules._EV_BAND_GAP_RE, rules._FORMATION_ENERGY_RE,
            rules._TEMPERATURE_K_RE, rules._PRESSURE_RE)
field_rows = rows(audit)
assert len(field_rows) == len({row['record_id'] for row in field_rows}) == 100
counts = defaultdict(Counter)
for row in field_rows:
    record = r[row['record_id']]
    assert all(row[k] == record[k] for k in ('question', 'answer'))
    text = record['answer'].replace("−", "-")
    row['pred_numeric_value'] = ';'.join(m.group(1) for pattern in patterns for m in pattern.finditer(text))
    for field in (k[5:] for k in row if k.startswith("gold_")):
        gold = items(row["gold_"+field], field)
        pred = items(row["pred_"+field], field)
        for key in (field, 'overall_micro'):
            counts[key].update(tp=len(pred & gold), fp=len(pred - gold), fn=len(gold - pred))
result["field_counts"] = counts
assert counts["numeric_value"] == dict(tp=45, fp=0, fn=0)
assert counts["overall_micro"] == dict(tp=265, fp=28, fn=231)

normalized = {i for i, row in r.items() if rules.evaluate_material_qa_constraints(
    row["question"], row["answer"].replace("−", "-")).violations}
assert len(normalized ^ baseline) == 1 and normalized & high == baseline & high
result["minus_normalization"] = dict(changed=sorted(normalized ^ baseline),
    full=metrics(normalized, set(ref)), high=metrics(normalized, eligible))
if module != current:
    spec = importlib.util.spec_from_file_location("revised_rules", current)
    revised = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = revised
    spec.loader.exec_module(revised)
    assert normalized == {i for i, row in r.items() if revised.evaluate_material_qa_constraints(
        row["question"], row["answer"]).violations}
print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
