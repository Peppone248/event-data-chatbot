import base64
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, cast

from anthropic.types import Message, ToolResultBlockParam
from mcp.types import CallToolResult, ImageContent, TextContent

from mcp_client import MCPClient

# PNGs are written here so the user can find them after the session ends.
_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def _save_and_open_image(item: ImageContent) -> Path:
    """Decode a base64 MCP ImageContent, write it to output/, open with OS viewer."""
    _OUTPUT_DIR.mkdir(exist_ok=True)
    ext = (item.mimeType or "image/png").split("/")[-1]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = _OUTPUT_DIR / f"viz_{timestamp}.{ext}"
    path.write_bytes(base64.b64decode(item.data))

    # Best-effort: open in the default image viewer without blocking.
    try:
        if sys.platform == "win32":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass

    return path


class ToolManager:
    @classmethod
    async def get_all_tools(cls, clients: dict[str, MCPClient]) -> list[dict[str, Any]]:
        """Return tool definitions in the dict shape the Anthropic SDK expects."""
        tools: list[dict[str, Any]] = []
        for client in clients.values():
            tool_models = await client.list_tools()
            tools += [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in tool_models
            ]
        return tools

    @classmethod
    async def build_client_map(cls, clients: dict[str, MCPClient]) -> dict[str, MCPClient]:
        """Build a {tool_name: client} lookup — call once at startup, not per turn."""
        tool_client_map: dict[str, MCPClient] = {}
        for client in clients.values():
            for tool in await client.list_tools():
                tool_client_map[tool.name] = client
        return tool_client_map

    @classmethod
    async def _find_client_with_tool(
        cls, clients: list[MCPClient], tool_name: str
    ) -> MCPClient | None:
        """Finds the first client that has the specified tool."""
        for client in clients:
            tools = await client.list_tools()
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                return client
        return None

    @classmethod
    def _build_tool_result_part(
        cls,
        tool_use_id: str,
        text: str,
        status: Literal["success"] | Literal["error"],
    ) -> ToolResultBlockParam:
        """Builds a tool result part dictionary."""
        return {
            "tool_use_id": tool_use_id,
            "type": "tool_result",
            "content": text,
            "is_error": status == "error",
        }

    @classmethod
    async def execute_tool_requests(
        cls,
        clients: dict[str, MCPClient],
        message: Message,
        show_query: bool = False,
        tool_client_map: dict[str, MCPClient] | None = None,
    ) -> list[ToolResultBlockParam]:
        """Executes a list of tool requests against the provided clients."""
        tool_requests = [block for block in message.content if block.type == "tool_use"]
        tool_result_blocks: list[ToolResultBlockParam] = []
        for tool_request in tool_requests:
            tool_use_id = tool_request.id
            tool_name = tool_request.name
            tool_input = tool_request.input

            if show_query:
                print(f"[tool] {tool_name}({json.dumps(tool_input)})")

            if tool_client_map is not None:
                client = tool_client_map.get(tool_name)
            else:
                client = await cls._find_client_with_tool(list(clients.values()), tool_name)

            if not client:
                tool_result_part = cls._build_tool_result_part(
                    tool_use_id, "Could not find that tool", "error"
                )
                tool_result_blocks.append(tool_result_part)
                continue

            try:
                # The list-comprehension filter above doesn't narrow
                # tool_request to a ToolUseBlock for mypy; the SDK does
                # guarantee `input` is a dict on tool_use blocks.
                tool_output: CallToolResult | None = await client.call_tool(
                    tool_name, cast(dict[str, Any], tool_input)
                )
                items = tool_output.content if tool_output else []

                content_parts: list[str] = []
                for item in items:
                    if isinstance(item, TextContent):
                        content_parts.append(item.text)
                    elif isinstance(item, ImageContent):
                        saved = _save_and_open_image(item)
                        content_parts.append(
                            f"[Visualization saved to {saved} and opened in your default image viewer.]"
                        )

                tool_result_part = cls._build_tool_result_part(
                    tool_use_id,
                    json.dumps(content_parts),
                    "error" if tool_output and tool_output.isError else "success",
                )
            except Exception as e:
                error_message = f"Error executing tool '{tool_name}': {e}"
                print(error_message)
                tool_result_part = cls._build_tool_result_part(
                    tool_use_id,
                    json.dumps({"error": error_message}),
                    "error",
                )

            tool_result_blocks.append(tool_result_part)
        return tool_result_blocks
