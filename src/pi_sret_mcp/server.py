"""Official MCP SDK 2.3 stdio server, exposing one existing scientific operation."""
import logging
from pathlib import Path
import sys

import anyio
import mcp_types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from . import __version__
from .adapter import evaluate_request
from .schemas import EvaluationRequest, EvaluationResponse, input_schema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = {"pi-sret://method": PROJECT_ROOT / "README.md", "pi-sret://rules": PROJECT_ROOT / "docs/rule_specification.md"}
PROMPT = """Prepare sample_id, question, answer and retrieved_context without rewriting the scientific text.
Choose lexical_overlap (token overlap), nli_heuristic (rule proxy, not pretrained NLI), or
embedding_similarity_hashing (hashing-vector cosine, not a learned embedding model).
Call evaluate_pi_sret once. If supplying a finite score in [0,1], also supply its non-empty
score_source: it will be used as provided_column, not independently computed or verified.
Display original_result.faithfulness_score/method (F) and constraint_score (G), then list
constraint_violations unchanged. G=1 means the implemented rules detected no violation;
it does not establish complete scientific correctness. Preserve provenance and explain
local proxy/provided-score limitations. Do not generate gold labels or repair the answer.
"""
logger = logging.getLogger(__name__)
TOOL = types.Tool(
    name="evaluate_pi_sret",
    description="Diagnose an existing materials RAG response with original PI-SRET F/G functions. Local support proxies or caller-provided scores only. G=1 means no implemented-rule violation detected, not complete scientific correctness.",
    input_schema=input_schema(),
    output_schema=EvaluationResponse.model_json_schema(),
    annotations=types.ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False),
)


async def list_tools(context, params):
    return types.ListToolsResult(tools=[TOOL])


async def call_tool(context, params):
    if params.name != TOOL.name:
        return types.CallToolResult(is_error=True, content=[types.TextContent(text="Unknown tool")])
    try:
        request = EvaluationRequest.model_validate(params.arguments or {})
    except ValidationError as exc:
        # Never echo submitted scientific text or raw values into error logs/results.
        details = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'request'}: {e['msg']}" for e in exc.errors(include_input=False, include_url=False))
        return types.CallToolResult(is_error=True, content=[types.TextContent(text="Invalid input: " + details)])
    try:
        output = evaluate_request(request)
    except Exception as exc:
        logger.error("PI-SRET execution failed (%s)", type(exc).__name__)
        return types.CallToolResult(is_error=True, content=[types.TextContent(text="PI-SRET execution failed; no scientific result was produced.")])
    return types.CallToolResult(content=[], structured_content=output)


async def list_resources(context, params):
    return types.ListResourcesResult(resources=[types.Resource(name=name, uri=uri, mime_type="text/markdown") for name, uri in [("method", "pi-sret://method"), ("rules", "pi-sret://rules")]])


async def read_resource(context, params):
    uri = str(params.uri)
    path = DOCUMENTS.get(uri)
    if path is None:
        raise ValueError("Unknown resource URI")
    return types.ReadResourceResult(contents=[types.TextResourceContents(uri=uri, mime_type="text/markdown", text=path.read_text(encoding="utf-8"))])


async def list_prompts(context, params):
    return types.ListPromptsResult(prompts=[types.Prompt(name="evaluate_materials_rag", description="Guide a single existing PI-SRET evaluation and explain its limits.")])


async def get_prompt(context, params):
    if params.name != "evaluate_materials_rag" or params.arguments:
        raise ValueError("Unknown prompt or unsupported prompt arguments")
    return types.GetPromptResult(messages=[types.PromptMessage(role="user", content=types.TextContent(text=PROMPT))])


app = Server(
    "pi-sret-mcp", version=__version__,
    on_list_tools=list_tools, on_call_tool=call_tool,
    get_tool_input_schema=lambda name: TOOL.input_schema if name == TOOL.name else None,
    on_list_resources=list_resources, on_read_resource=read_resource,
    on_list_prompts=list_prompts, on_get_prompt=get_prompt,
)


async def serve() -> None:
    # Fail explicitly if source-checkout documentation is missing.
    for path in DOCUMENTS.values():
        if not path.is_file():
            raise RuntimeError("Required original documentation is missing; run from an intact source checkout")
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


def main() -> None:
    sys.dont_write_bytecode = True
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    anyio.run(serve)


if __name__ == "__main__":
    main()
