"""Explicit system-test fault fixture: genuine MCP responses, not a normal evaluator."""
import mcp_types as types
from mcp.server import Server
from pi_sret_evaluation_agent.mcp_host import run_stdio

async def fail(ctx, params):
    return types.CallToolResult(is_error=True, content=[types.TextContent(text="Explicit simulated transient semantic failure")],
        structured_content={"error": {"type": "SYSTEM_TEST_INJECTED_FAILURE", "retryable": True}})

# Reuse the actual tool declaration callback via a fresh protocol-only server.
from pi_sret_semantic_mcp.server import SemanticInput, OUTPUT_SCHEMA
async def listing(ctx, params):
    return types.ListToolsResult(tools=[types.Tool(name="evaluate_semantic_support", description="Explicit system-test failure fixture", input_schema=SemanticInput.model_json_schema(), output_schema=OUTPUT_SCHEMA)])
app = Server("fault-fixture-semantic", version="test-only-0.1", on_list_tools=listing, on_call_tool=fail,
             get_tool_input_schema=lambda name: SemanticInput.model_json_schema())
if __name__ == "__main__":
    run_stdio(app)
