"""Real stdio JSON-RPC handshake test for flip2pdf MCP Server v2."""

from __future__ import annotations

import json
import subprocess
import sys


def test_mcp_v2_stdio_handshake_lists_tools_with_zero_stdout_noise() -> None:
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "flip2pdf.api.mcp_server"],
        input=payload,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) >= 2
    # Every single stdout line MUST be valid JSON-RPC (zero log/banner leakage)
    parsed = [json.loads(ln) for ln in lines]
    tools_resp = next(msg for msg in parsed if msg.get("id") == 2)
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {
        "flip2pdf_inspect_pdf",
        "flip2pdf_repair_pdf",
        "flip2pdf_fetch_flipbook",
        "flip2pdf_export_document",
        "flip2pdf_plan_batch",
        "flip2pdf_colab_status",
        "flip2pdf_colab_run_batch",
    }.issubset(tool_names)
