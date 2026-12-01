"""Unit tests verifying MCP server compatibility and zero stdout pollution."""

import subprocess
import sys


def test_mcp_server_imports_with_zero_stdout() -> None:
    """Importing flip2pdf.mcp_server must emit 0 bytes to stdout so stdio MCP stays clean."""
    proc = subprocess.run(
        [sys.executable, "-c", "import flip2pdf.mcp_server"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""
