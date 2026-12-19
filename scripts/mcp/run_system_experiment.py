"""Frozen system-only experiment harness. Never invokes model-driven Agent."""
from pathlib import Path
import argparse
import asyncio
from contextlib import AsyncExitStack
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time


def save(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    return {"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def direct_worker(root, input_path, output_path):
    sys.path[:0]=[str(root/"src"),str(root)]
    from sret_materials_rag.models import QASample
    from sret_materials_rag.experiments.exp_a_h1_divergence import score_sample
    from pi_sret_mcp.adapter import local_evaluator, core_digest
    original = json.loads(input_path.read_text())
    evaluator = local_evaluator("lexical_overlap")
    started=time.perf_counter();result=asdict(score_sample(QASample(**original),evaluator));elapsed=time.perf_counter()-started
    save(output_path,{"original_result":result,"function_seconds":elapsed,"core_sha256":core_digest()})


async def run(root, tasks_path, output):
    sys.path[:0]=[str(root/"src"),str(root)]
    import anyio
    from mcp import Client
    import pi_sret_evaluation_agent.workflow as workflow
    from pi_sret_evaluation_agent.trace import digest, verify_trace
    from pi_sret_mcp.adapter import local_evaluator, core_digest
    from sret_materials_rag.models import QASample
    from sret_materials_rag.experiments.exp_a_h1_divergence import score_sample
    tasks=[json.loads(s) for s in tasks_path.read_text().splitlines() if s.strip()]
    output.mkdir(parents=True,exist_ok=False)
    save(output/"execution_environment.json",{"python":sys.version,"executable":sys.executable,"packages":{n:importlib.metadata.version(n) for n in ['mcp','mcp-types','pydantic','numpy','pandas','scikit-learn']},"scientific_core_sha256":core_digest(),"frozen_tasks_sha256":hashlib.sha256(tasks_path.read_bytes()).hexdigest(),"model_agent_invoked":False})
    observations=[]
    original_factory=workflow.Client
    params_by_module={s.module:s.name for s in workflow.default_servers()}

    class AuditedClient:
        def __init__(self,params,*,events,borrowed=None,**kwargs):
            self.name=params_by_module[params.args[-1]];self.events=events;self.borrowed=borrowed
            self.client=borrowed if borrowed is not None else Client(params,**kwargs)
        async def __aenter__(self):
            if self.borrowed is None:await self.client.__aenter__()
            self.events.append({'event':'enter','server':self.name,'borrowed':self.borrowed is not None,'session_identity':id(self.client)})
            return self
        async def __aexit__(self,*args):
            if self.borrowed is None:await self.client.__aexit__(*args)
            self.events.append({'event':'scope_exit','server':self.name,'underlying_closed':self.borrowed is None,'session_identity':id(self.client)})
        def __getattr__(self,key):return getattr(self.client,key)
        async def list_tools(self,*args,**kwargs):
            result=await self.client.list_tools(*args,**kwargs)
            self.events.append({'event':'tools/list','server':self.name,'session_identity':id(self.client),'tools':[t.name for t in result.tools]})
            return result
        async def call_tool(self,name,arguments=None,*args,**kwargs):
            started=time.perf_counter()
            try:
                result=await self.client.call_tool(name,arguments,*args,**kwargs)
                self.events.append({'event':'tools/call','server':self.name,'tool':name,'session_identity':id(self.client),'seconds':time.perf_counter()-started,'is_error':result.is_error})
                return result
            except Exception as exc:
                self.events.append({'event':'tools/call','server':self.name,'tool':name,'session_identity':id(self.client),'seconds':time.perf_counter()-started,'error_type':type(exc).__name__})
                raise

    async def observe(scheme,mode,repeat,task,pool=None):
        run_id=f'{scheme}-{mode}-r{repeat}-{task["task_id"]}'
        d=output/"runs"/run_id;d.mkdir(parents=True)
        save(d/"frozen_task.json",task);save(d/"scientific_input.json",task['scientific_input'])
        events=[];query_seconds=None;result=None;state='failed';error=None
        started=time.perf_counter()
        try:
            if scheme=='A':
                if mode=='process_cold':
                    cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--project-root',str(root),'--direct-worker',str(d/'scientific_input.json'),str(d/'direct_output.json')]
                    proc=subprocess.run(cmd,text=True,capture_output=True,timeout=30)
                    (d/'worker_stderr.log').write_text(proc.stderr)
                    if proc.returncode:raise RuntimeError('direct_worker_exit_'+str(proc.returncode))
                    direct=json.loads((d/'direct_output.json').read_text());result=direct['original_result'];query_seconds=direct['function_seconds']
                else:
                    tick=time.perf_counter();result=asdict(score_sample(QASample(**task['scientific_input']),pool['evaluator']));query_seconds=time.perf_counter()-tick
                    save(d/'direct_output.json',{'original_result':result,'function_seconds':query_seconds,'core_sha256':core_digest()})
                state='success'
            elif scheme=='B':
                spec=workflow.default_servers()[0]
                async with AuditedClient(spec.parameters(),events=events,borrowed=pool.get('pi-sret') if pool else None,read_timeout_seconds=15,cache=None) as c:
                    listing=await c.list_tools();save(d/'discovery.json',listing.model_dump(by_alias=True));save(d/'server_identity.json',{'info':c.server_info.model_dump(by_alias=True) if c.server_info else None,'protocol':c.protocol_version})
                    args={**task['scientific_input'],'faithfulness_method':'lexical_overlap'};save(d/'tool_input.json',args)
                    raw=await c.call_tool('evaluate_pi_sret',args);save(d/'raw_mcp_output.json',raw.model_dump(by_alias=True))
                    query_seconds=events[-1]['seconds']
                    if raw.is_error:raise RuntimeError('scientific_mcp_tool_error')
                    result=raw.structured_content['original_result'];state='success'
            else:
                def factory(params,**kwargs):
                    name=params_by_module[params.args[-1]]
                    return AuditedClient(params,events=events,borrowed=pool.get(name) if pool else None,**kwargs)
                workflow.Client=factory
                try:report=await workflow.run_workflow(task['evaluation_input'],d/'workflow')
                finally:workflow.Client=original_factory
                result=report['normalized_view']['scientific']['original_result'];state=report['status']
                query_seconds=sum(e['seconds'] for e in events if e['event']=='tools/call')
                verify_trace(d/'workflow')
            elapsed=time.perf_counter()-started
        except Exception as exc:
            elapsed=time.perf_counter()-started;error={'type':type(exc).__name__,'message':str(exc)}
        save(d/'actual_protocol_events.json',events)
        observation={'run_id':run_id,'scheme':scheme,'mode':mode,'repeat':repeat,'task_id':task['task_id'],'source_group':task['source_group'],'base_task_id':task['base_task_id'],'scientific_input_sha256':task['scientific_input_sha256'],'input_ref':str((d/'scientific_input.json').relative_to(output)),'original_scientific_result':result,'state':state,'error':error,'wall_seconds':elapsed,'query_seconds':query_seconds,'tool_calls':sum(e['event']=='tools/call' for e in events),'discovery_requests':sum(e['event']=='tools/list' for e in events),'run_directory':str(d.relative_to(output)),'session_batch':f'{scheme}-{mode}-r{repeat}' if pool else None,'warm_lifecycle_note':'borrowed context scopes end per task; underlying sessions close only at batch end' if mode=='session_reused' and scheme=='C' else None}
        save(d/'measurement.json',observation);observations.append(observation)
        with (output/'observations.jsonl').open('a',encoding='utf-8') as h:h.write(json.dumps(observation,ensure_ascii=False,allow_nan=False)+'\n')
        print(run_id,state,f'{elapsed:.4f}s',flush=True)

    # Counterbalance scheme order within each round; each cold observation creates new processes.
    for rep in range(1,4):
        order=['A','B','C'];order=order[rep-1:]+order[:rep-1]
        for index,task in enumerate(tasks):
            for scheme in order[index%3:]+order[:index%3]:await observe(scheme,'process_cold',rep,task)
    # A pool is owned by this experiment, never by a modified production workflow.
    for rep in range(1,4):
        order=['A','B','C'];order=order[rep-1:]+order[:rep-1]
        for scheme in order:
            lifetime={'batch_id':f'{scheme}-session_reused-r{rep}','scheme':scheme,'repeat':rep,'session_identities':{},'closed':False}
            begin=time.perf_counter()
            async with AsyncExitStack() as stack:
                pool={}
                if scheme=='A':pool['evaluator']=local_evaluator('lexical_overlap')
                else:
                    for spec in workflow.default_servers()[:1 if scheme=='B' else 3]:
                        c=await stack.enter_async_context(Client(spec.parameters(),read_timeout_seconds=15,cache=None));pool[spec.name]=c;lifetime['session_identities'][spec.name]=id(c)
                lifetime['startup_seconds']=time.perf_counter()-begin
                for task in tasks[rep-1:]+tasks[:rep-1]:await observe(scheme,'session_reused',rep,task,pool)
                before_close=time.perf_counter()
            lifetime['shutdown_seconds']=time.perf_counter()-before_close;lifetime['batch_wall_seconds']=time.perf_counter()-begin;lifetime['closed']=True
            save(output/'session_batches'/(lifetime['batch_id']+'.json'),lifetime)
    save(output/'run_summary.json',{'planned':216,'observed':len(observations),'task_count':len(tasks),'repeat_count':3,'source_groups':len({t['source_group'] for t in tasks}),'frozen_tasks_sha256':hashlib.sha256(tasks_path.read_bytes()).hexdigest(),'no_model_calls':True})
    assert len(observations)==216


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,default=Path.cwd());parser.add_argument('--tasks',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--direct-worker',nargs=2,type=Path)
    args=parser.parse_args();root=args.project_root.resolve()
    if args.direct_worker:direct_worker(root,*args.direct_worker);return
    if not args.tasks or not args.output:parser.error('--tasks and --output are required')
    import anyio
    anyio.run(run,root,args.tasks,args.output)

if __name__=='__main__':main()
