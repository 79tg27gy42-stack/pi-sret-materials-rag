"""Common protocol plumbing for the two new independent stdio processes."""
import json
import logging
import sys
import anyio
import mcp_types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError


def make_server(name, tools):
    """tools maps name to (description, input model, output schema, handler)."""
    async def listing(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(
            name=tool, description=spec[0], input_schema=spec[1].model_json_schema(), output_schema=spec[2],
            annotations=types.ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)) for tool, spec in tools.items()])

    async def calling(ctx, params):
        spec = tools.get(params.name)
        if spec is None:
            return types.CallToolResult(is_error=True, content=[types.TextContent(text="Unknown tool")])
        try:
            request = spec[1].model_validate(params.arguments or {})
            output = spec[3](request)
            return types.CallToolResult(content=[types.TextContent(text=json.dumps(output, ensure_ascii=False, allow_nan=False))], structured_content=output)
        except ValidationError:
            return types.CallToolResult(is_error=True, content=[types.TextContent(text="Invalid input; no evaluation result produced")])
        except Exception as exc:
            logging.getLogger(name).error("Tool execution failed (%s)", type(exc).__name__)
            return types.CallToolResult(is_error=True, content=[types.TextContent(text="Tool execution failed; no scientific conclusion produced")])

    return Server(name, version="0.1.0", on_list_tools=listing, on_call_tool=calling,
                  get_tool_input_schema=lambda tool: tools[tool][1].model_json_schema() if tool in tools else None)


def run_stdio(server):
    sys.dont_write_bytecode = True
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    async def serve():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    anyio.run(serve)
