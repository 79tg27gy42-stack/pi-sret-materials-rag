"""Verify archived direct and MCP results and summarize paired elapsed times."""
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import asdict
from zipfile import ZipFile
import csv
import io
import json
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'src'))
from sret_materials_rag.experiments.exp_a_h1_divergence import score_sample, QASample, build_faithfulness_evaluator


def verify(archive):
    def read(name):
        return json.loads(archive.read(name))

    runs = [json.loads(line) for line in archive.read('actual_runs/observations.jsonl').splitlines()]
    assert len(runs) == 216 and len({r["task_id"] for r in runs}) == 12
    evaluator = build_faithfulness_evaluator('lexical_overlap')
    groups = defaultdict(dict)
    states = Counter()
    for row in runs:
        path = 'actual_runs/' + row['run_directory'] + '/'
        inputs = read(path + 'scientific_input.json')
        scheme = row['scheme']
        if scheme == 'A':
            output = read(path + 'direct_output.json')['original_result']
        else:
            file = 'raw_mcp_output.json' if scheme == 'B' else 'workflow/calls/001_output.json'
            output = read(path + file)['structuredContent']['original_result']
        if scheme == 'C':
            assert read(path + 'workflow/report.json')['status'] == row['state']
            states[row['state']] += 1
        assert len(output) == 7 and output == row['original_scientific_result']
        assert output == read(path + 'measurement.json')['original_scientific_result']
        assert output == asdict(score_sample(QASample(**inputs), evaluator))
        key = (row['mode'], row['task_id'], row['repeat'])
        assert scheme not in groups[key]
        groups[key][scheme] = (inputs, output, row['wall_seconds'])
    assert len(groups) == 72
    for group in groups.values():
        assert group['A'][:2] == group['B'][:2] == group['C'][:2]
    print('216 observations, 144 MCP matches across seven fields. Agent outcomes', dict(states))
    summary = list(csv.DictReader(io.StringIO(archive.read('SYSTEM_PERFORMANCE.csv').decode())))
    assert len(summary) == 6
    for row in summary:
        times = [v[row['scheme']][2] for k,v in groups.items() if k[0] == row['mode']]
        assert len(times) == 36
        expected = [float(row[k+'_wall_seconds']) for k in ('median','q1','q3')]
        np.testing.assert_allclose(np.percentile(times,[50,25,75]), expected, rtol=0, atol=0.0000005)
    for mode in ('process_cold', 'session_reused'):
        paired = [v['C'][2]-v['B'][2] for k,v in groups.items() if k[0] == mode]
        print(mode, 'median C minus B in seconds', float(np.median(paired)))
    trace = read('TRACEABILITY_VALIDATION.json')
    assert trace['native_detected_count'] == 5 and trace['experiment_audit_detected_count'] == 6


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to a local execution archive")
    with ZipFile(parser.parse_args().archive) as evidence:
        verify(evidence)
