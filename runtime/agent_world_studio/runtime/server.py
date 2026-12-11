"""Serve the approved tools for a single world session over MCP stdio."""

import argparse
import asyncio
import json
from pathlib import Path

from mcp import MCPError, types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from ..app_providers.contracts import ToolFailure
from .session import WorldSession
from .world import WorldDefinition, load_world


def create_server(session: WorldSession, *, instruction: str | None = None) -> Server:
    async def list_tools(
        _, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=tool.id,
                    description=tool.description,
                    input_schema=tool.parameters,
                    output_schema=tool.returns,
                )
                for tool in session.tools()
            ]
        )

    async def call_tool(_, params: types.CallToolRequestParams) -> types.CallToolResult:
        result = session.execute(params.name, params.arguments or {})
        if isinstance(result, ToolFailure):
            if result.error.code == "unknown_tool":
                raise MCPError(types.INVALID_PARAMS, result.error.message)
            return types.CallToolResult(
                is_error=True,
                content=[
                    types.TextContent(type="text", text=result.error.model_dump_json())
                ],
            )
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text", text=json.dumps(result.payload, ensure_ascii=False)
                )
            ],
            structured_content=result.payload
            if isinstance(result.payload, dict)
            else None,
        )

    return Server(
        "agent-world-studio",
        instructions=instruction,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def serve_stdio(world: WorldDefinition) -> None:
    with world.open_session() as session:
        await _serve(session)


async def _serve(session: WorldSession, instruction: str | None = None) -> None:
    server = create_server(session, instruction=instruction)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


async def serve_scenario(path: Path, scenario_id: str) -> None:
    from .bundle import load_bundle

    bundle = load_bundle(path, scenario_id=scenario_id)
    with bundle.open_session(scenario_id) as session:
        await _serve(session, bundle.scenario(scenario_id).task.instruction)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--world", type=Path, help="Path to a standalone world")
    source.add_argument("--bundle", type=Path, help="Path to an evaluation bundle")
    parser.add_argument("--scenario", help="Scenario to serve from the bundle")
    args = parser.parse_args()
    if (args.bundle is None) != (args.scenario is None):
        parser.error("--bundle and --scenario must be supplied together")
    if args.bundle:
        asyncio.run(serve_scenario(args.bundle, args.scenario))
    else:
        asyncio.run(serve_stdio(load_world(args.world)))


if __name__ == "__main__":
    main()
