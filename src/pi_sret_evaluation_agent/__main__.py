import argparse
import json
from pathlib import Path
import anyio
from .workflow import run_workflow, environment_identity, ServerSpec
from .codex_agent import run_codex_agent
from .trace import verify_trace


def main():
    parser = argparse.ArgumentParser(description="PI-SRET multi-MCP evaluation: explicit deterministic workflow or actual Codex model mode")
    parser.add_argument("mode", choices=["workflow", "agent", "replay", "verify"])
    parser.add_argument("input", type=Path, help="task JSON, or saved run directory for replay/verify")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        print(json.dumps(verify_trace(args.input), indent=2));return
    if not args.output:
        parser.error("--output is required and must be a new directory")
    raw = json.loads((args.input / "input.json" if args.mode == "replay" else args.input).read_text())
    servers = None
    if args.mode == "replay":
        verify_trace(args.input)
        if json.loads((args.input / "environment.json").read_text()) != environment_identity():
            raise ValueError("Saved code/environment differs; deterministic replay refused")
        servers = [ServerSpec(**s) for s in json.loads((args.input / "servers.json").read_text())]
    if args.mode == "agent":
        report = run_codex_agent(raw, args.output)
    else:
        report = anyio.run(run_workflow, raw, args.output, servers)
        if args.mode == "replay":
            previous = json.loads((args.input / "report.json").read_text())
            if previous["mode"] != "deterministic_workflow":
                raise ValueError("Only deterministic workflow replay is supported")
            assert previous["normalized_view"] == report["normalized_view"], "Deterministic result differs; inspect code/environment/input identity"
    print(json.dumps({k: report[k] for k in ["status", "mode", "actual_call_attempts"] if k in report}, indent=2))

if __name__ == "__main__":
    main()
