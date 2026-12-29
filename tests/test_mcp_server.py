"""Integration tests for OpenCAM Service API and Model Context Protocol (MCP) server (stdio + Streamable HTTP)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from opencam.mcp import OpenCAMMCPServer, create_mcp_router
from opencam.service import OpenCAMService


def test_mcp_streamable_http_full_cam_workflow(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    mcp = OpenCAMMCPServer(svc)

    app = FastAPI()
    app.include_router(create_mcp_router(mcp))
    client = TestClient(app)

    # 1. Health check
    h = client.get("/mcp/health")
    assert h.status_code == 200
    assert h.json()["server"] == "opencam-mcp"

    def rpc(req_id: int, method: str, params: dict | None = None) -> dict:
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        r = client.post("/mcp", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert "error" not in body, body
        return body["result"]

    # 2. Initialize & list tools / resources
    init = rpc(1, "initialize", {"clientInfo": {"name": "pytest", "version": "1.0"}})
    assert init["serverInfo"]["name"] == "opencam-mcp"

    tools = rpc(2, "tools/list")["tools"]
    tool_names = {t["name"] for t in tools}
    for required in {
        "cam_import_step",
        "cam_plan_operations",
        "cam_generate_toolpath",
        "cam_simulate",
        "cam_postprocess",
        "cam_batch_variants",
    }:
        assert required in tool_names

    resources = rpc(3, "resources/list")["resources"]
    assert len(resources) >= 2
    res_m = rpc(4, "resources/read", {"uri": "opencam://machines"})
    assert "haas_sl30" in res_m["contents"][0]["text"]

    # 3. End-to-end MCP tool pipeline: STEP -> AFR -> Plan -> Toolpath -> Simulate -> Postprocess
    part_res = rpc(
        5,
        "tools/call",
        {"name": "cam_generate_reference_part", "arguments": {"family": "fitting"}},
    )["structuredContent"]
    part_id = part_res["part_id"]
    assert part_res["analysis"]["total_length"] == 60.0

    plan_res = rpc(
        6,
        "tools/call",
        {
            "name": "cam_plan_operations",
            "arguments": {"part_id": part_id, "machine_key": "haas_sl30", "postprocessor": "haas"},
        },
    )["structuredContent"]
    project_id = plan_res["project_id"]

    tp_res = rpc(
        7,
        "tools/call",
        {"name": "cam_generate_toolpath", "arguments": {"project_id": project_id}},
    )["structuredContent"]
    assert len(tp_res["setups"]) == 2

    sim_dir = tmp_path / "mcp_snaps"
    sim_res = rpc(
        8,
        "tools/call",
        {
            "name": "cam_simulate",
            "arguments": {"project_id": project_id, "render_png_dir": str(sim_dir)},
        },
    )["structuredContent"]
    assert len(sim_res["setups"]) == 2
    assert Path(sim_res["setups"][0]["snapshot_path"]).exists()

    nc_dir = tmp_path / "mcp_nc"
    post_res = rpc(
        9,
        "tools/call",
        {
            "name": "cam_postprocess",
            "arguments": {"project_id": project_id, "postprocessor": "fanuc", "out_dir": str(nc_dir)},
        },
    )["structuredContent"]
    assert post_res["all_valid"]
    assert "G12.1" in post_res["setups"][1]["gcode"]
    assert Path(post_res["setups"][0]["output_file"]).exists()

    # 4. Batch variants via MCP
    batch_res = rpc(
        10,
        "tools/call",
        {
            "name": "cam_batch_variants",
            "arguments": {"out_dir": str(tmp_path / "mcp_batch"), "count": 2, "render_snapshots": False},
        },
    )["structuredContent"]
    assert batch_res["succeeded"] == 2
    assert batch_res["gcode_valid_count"] == 2


def test_mcp_stdio_transport_roundtrip(tmp_path: Path) -> None:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "cam_list_postprocessors", "arguments": {}}},
    ]
    stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "opencam.mcp.server", "--transport", "stdio", "--workspace", str(tmp_path / "stdio_ws")],
        input=stdin_data,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        timeout=60,
        check=True,
    )
    lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3  # notification has no response
    assert lines[0]["result"]["serverInfo"]["name"] == "opencam-mcp"
    assert len(lines[1]["result"]["tools"]) >= 8
    posts = lines[2]["result"]["structuredContent"]["postprocessors"]
    assert {p["key"] for p in posts} >= {"haas", "fanuc", "sinumerik"}
