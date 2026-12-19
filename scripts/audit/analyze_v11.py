"""Compute nested reference estimates from the same verified archive as check_public.py."""
from pathlib import Path
from collections import Counter
import contextlib, io, runpy, json
import numpy as np

here=Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    source=runpy.run_path(str(here/'check_public.py'))
    cases=runpy.run_path(str(here/'check_cases.py'))
r,ref,truth,high,alerts,flag=[source[k] for k in ('rag','ref','truth','high','alerts','flag')]
rules=cases['rules']
H=[i for i in r if i in high]
L=[i for i in ref if i in high]
D=[i for i in H if i in alerts]
assert len(L)==121 and all(float(r[i]['ragas_faithfulness'])==1 for i in L)
def triple(i):
    return tuple(r[i][k] for k in ('question','retrieved_context','answer'))
def stats(c):
    tn,fp,fn,tp=c
    n=tn+fp+fn+tp
    acc=(tp+tn)/n
    pe=((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/n**2
    return dict(positive=(tp+fn)/n,precision=tp/(tp+fp),recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),agreement=acc,kappa=(acc-pe)/(1-pe))
def profile(ids):
    groups=list(dict.fromkeys(r[i]['base_task_id'] for i in ids))
    draws=np.random.default_rng(42).integers(0,len(groups),size=(5000,len(groups)))
    freq=Counter(map(triple,ids))
    out=dict(n=len(ids),tasks=len(groups),triples=len(freq))
    for method in ['auto','qwen_max','qwen_plus']:
        tab={g:np.zeros(4,dtype=int) for g in groups}
        adj=np.zeros(4)
        for i in ids:
            k=2*int(truth[i])+int(flag(ref[i][method+'_violation']))
            tab[r[i]['base_task_id']][k]+=1
            adj[k]+=1/freq[triple(i)]
        matrix=np.array(list(tab.values()))
        counts=matrix.sum(axis=0)
        boot=stats(matrix[draws].sum(axis=1).T)
        assert all(np.isfinite(x).all() for x in boot.values())
        out[method]=dict(tn_fp_fn_tp=counts.tolist(),values=stats(counts),
                         intervals={k:np.quantile(v,[.025,.975]).tolist() for k,v in boot.items()},
                         equal_triples=stats(adj))
    return out
result={'all':profile(list(ref)),'high':profile(L)}
for name,key in [('origin','dataset_role'),('family','constraint_family')]:
    result[name]={}
    for g in sorted({r[i][key] for i in H}):
        ids=[i for i in H if r[i][key]==g]
        result[name][g]=[len(ids),sum(i in ref for i in ids),sum(truth.get(i,False) for i in ids),
                         sum(truth.get(i,False) and i in alerts for i in ids),
                         sum(i in alerts and truth.get(i) is False for i in ids)]
hits={i:{rules[x] for x in r[i]['pi_sret_violations'].split(';')} for i in D}
level0={'BG-01','BG-02','TEMP-01','PRES-01','CF-01'}
def dist(ids):
    return [len(ids)]+[sum(truth.get(i) is t for i in ids) for t in (True,False,None)]
result['rules']={a:dist([i for i in D if a in hits[i]]) for a in sorted(rules.values())}
assert all(v<=level0 or v.isdisjoint(level0) for v in hits.values())
result['levels']=[dist([i for i in D if (hits[i]<=level0)==k]) for k in [True,False]]
freq=Counter(map(triple,H))
result['high_pool']=[len(H),len(freq),len(D),sum(1/freq[triple(i)] for i in D)/len(freq)]
assert result['high']['auto']['tn_fp_fn_tp']==[84,15,1,21]
# Check the assertion/rejection pair by response ID. Sample IDs can repeat across models.
a,b="resp_0484bfdaadffe156","resp_0cf5a20236608e6a"
for key in ("base_task_id","question","retrieved_context"):
    assert r[a][key]==r[b][key]
assert all("Xx2O3" in r[i]["answer"] for i in (a,b))
assert truth[a] and not truth[b] and a in alerts and b not in alerts
assert [float(r[i]["ragas_faithfulness"]) for i in (a,b)]==[0.,1.]
assert r[a]["pi_sret_violations"]=="valid_chemical_symbols"
assert r[a]["base_task_id"]=="task_529b912df8bf3701"
assert len({triple(i) for i in H if i not in alerts})==129
assert all(len({j for j in H if triple(j)==triple(i)})==1 for i in D)
assert result['levels']==[[29,14,6,9],[25,7,9,9]]
assert [result['high'][k]['tn_fp_fn_tp'] for k in ('qwen_max','qwen_plus')]==[[84,15,0,22],[75,24,0,22]]
result["example_ids"]=[a,b]
if __name__=='__main__':
    print(json.dumps(result,indent=2))
