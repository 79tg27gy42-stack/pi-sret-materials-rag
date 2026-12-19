"""Check frozen tasks against original development rows, never reads held-out Test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.inputs import inputs
import argparse,hashlib,json
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--package',type=Path,required=True);a=p.parse_args()
    receipt=json.loads((a.package/'FREEZE_RECEIPT.json').read_text());tasks=[json.loads(s) for s in (a.package/'FROZEN_SYSTEM_TASKS.jsonl').read_text().splitlines()]
    for name,key in [('FROZEN_SYSTEM_TASKS.jsonl','frozen_tasks_sha256'),('SYSTEM_EXPERIMENT_PROTOCOL.md','protocol_sha256')]:assert hashlib.sha256((a.package/name).read_bytes()).hexdigest()==receipt[key]
    source=inputs(a.project_root)/receipt['source_file'];assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['source_file_sha256']
    rows=[json.loads(s) for s in source.read_text().splitlines() if s.strip()];used=set()
    for t in tasks:
        row=rows[t['source_line']-1];assert digest(row)==t['source_row_sha256'] and row['response_id']==t['response_id']
        allowed=['natural_source_linked'] if t['constraint_family']=='natural_claim' else ['mp_derived_balanced_controlled','controlled_candidate','supplementary_constraint_probe']
        chosen=next((i,r) for i,r in enumerate(rows,1) if r['constraint_family']==t['constraint_family'] and r['document_status']==t['scientific_input']['document_status'] and r['dataset_role'] in allowed and r['base_task_id'] not in used)
        assert chosen[0]==t['source_line'];used.add(row['base_task_id'])
        for k,v in t['scientific_input'].items():assert row['raw_sample_id' if k=='sample_id' else k]==v
        assert digest(t['scientific_input'])==t['scientific_input_sha256'] and digest(t['evaluation_input'])==t['evaluation_input_sha256']
    print(json.dumps({'status':'PASS','tasks':len(tasks),'unique_base_tasks':len(used),'primary_development_rows':len(rows),'test_content_read':False}))
if __name__=='__main__':main()
