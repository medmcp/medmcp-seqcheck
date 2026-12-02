"""MCP server entrypoint for medmcp-seqcheck."""

import multiprocessing
import os
import sys
from importlib.resources import files as _pkg_files
from typing import TextIO

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.stdio import stdio_server

from medmcp_seqcheck import __version__
from medmcp_seqcheck.effects import tool_effect
from medmcp_seqcheck.tools.check_series_images import check_series_images

mcp = FastMCP("medmcp-seqcheck")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

# Reads the series; its conversions go to a temporary folder that is deleted afterwards.
mcp.add_tool(check_series_images, **tool_effect("read_only"))


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-seqcheck",
        "command": "medmcp-seqcheck",
        "skills_path": str(_pkg_files("medmcp_seqcheck") / "skills"),
        # max_series=60 at about 1-2 s each on a GPU, more on CPU.
        "tool_timeout_sec": 1800.0,
        # Importing torch and transformers takes a few seconds before tools/list answers.
        "startup_timeout_sec": 120.0,
    }


async def _serve(protocol: TextIO) -> None:
    async with stdio_server(stdout=anyio.wrap_file(protocol)) as (read, write):
        server = mcp._mcp_server  # pyright: ignore[reportPrivateUsage]
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    # Worker processes (nnU-Net's preprocessing, PyTorch DataLoader workers) are
    # started fresh, never forked: a forked child inherits stdin's lock while the
    # stdio transport's reader thread holds it, and hangs closing stdin at start.
    multiprocessing.set_start_method("spawn", force=True)
    # JSON-RPC gets its own copy of the agent's pipe; fd 1 itself goes to the log,
    # so what libraries and worker processes print cannot reach the protocol.
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    anyio.run(_serve, protocol)
