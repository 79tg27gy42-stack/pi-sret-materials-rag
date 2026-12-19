"""Existing genuine MCP error fixture, kept separate from main timing statistics."""
from pathlib import Path
import argparse,json,sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.project_root.resolve();sys.path[:0]=[str(root/'src'),str(root)]
    import anyio
    from pi_sret_evaluation_agent.workflow import default_servers,run_workflow
    from pi_sret_evaluation_agent.trace import verify_trace
    task=next(json.loads(s) for s in a.tasks.read_text().splitlines() if json.loads(s)['task_id']=='SYS-02')
    servers=default_servers();servers[1].args_override=['-B',str(root/'tests/multi_mcp/failing_semantic.py')]
    async def run():
        await run_workflow(task['evaluation_input'],a.output,servers)
        print(json.dumps(verify_trace(a.output)))
    anyio.run(run)
if __name__=='__main__':main()
