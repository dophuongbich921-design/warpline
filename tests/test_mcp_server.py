"""End-to-end stdio JSON-RPC 2.0 tests for WarplineMCPServer."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from warpline import WarplineEngine
from warpline.mcp import WarplineMCPServer


def test_mcp_stdio_roundtrip(tmp_path: Path):
    repo = tmp_path / "mcp_repo"
    repo.mkdir()
    (repo / "kernel.py").write_text("SPEED = 100\n")
    (repo / "verify.py").write_text("import json; print(json.dumps({'passed': True}))\n")
    (repo / "bench.py").write_text("import json; print(json.dumps({'geo_bw_gbps': 350.0}))\n")

    engine = WarplineEngine(repo)
    engine.init(project_name="MCP Test", goal="Speed up kernel", protected_files=["verify.py"])

    server = WarplineMCPServer(repo)
    py = sys.executable
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "warpline_start_iteration",
                "arguments": {
                    "title": "Baseline via MCP",
                    "motivation": "Establish base",
                    "hypothesis": "Base = 350 GB/s",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "warpline_run_verify",
                "arguments": {"iter_id": "iter-000", "command": f"{py} verify.py"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "warpline_run_bench",
                "arguments": {"iter_id": "iter-000", "command": f"{py} bench.py"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "warpline_decide",
                "arguments": {
                    "iter_id": "iter-000",
                    "verdict": "BASELINE",
                    "takeaway": "Baseline measured at 350 GB/s",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "warpline_get_memory", "arguments": {}},
        },
    ]

    in_buf = io.BytesIO("\n".join(json.dumps(r) for r in requests).encode("utf-8") + b"\n")
    out_buf = io.BytesIO()
    server.serve_stdio(stdin=in_buf, stdout=out_buf)

    responses = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(responses) == 7
    assert responses[0]["result"]["serverInfo"]["name"] == "warpline"
    tool_names = [t["name"] for t in responses[1]["result"]["tools"]]
    assert "warpline_get_memory" in tool_names
    assert "warpline_compare" in tool_names

    mem_payload = json.loads(responses[6]["result"]["content"][0]["text"])
    assert mem_payload["best_id"] == "iter-000"
    assert "350.0" in mem_payload["markdown"]
