"""Tests for Milestone 50 PR 3: 10 End-to-End Tutorial Projects & v0.9.0 RC Readiness."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam import __version__
from opencam.api.server import create_app
from opencam.mcp.server import REST_TO_MCP_MAP, OpenCAMMCPServer
from opencam.service import OpenCAMService
from opencam.tutorials import TUTORIAL_PROJECTS, list_tutorials, run_tutorial


def test_version_is_v090_rc() -> None:
    assert __version__ == "0.9.1"


def test_all_10_tutorials_catalog_metadata() -> None:
    items = list_tutorials()
    assert len(items) == 10
    assert len(TUTORIAL_PROJECTS) == 10
    numbers = [it["number"] for it in items]
    assert numbers == list(range(1, 11))
    categories = {it["category"] for it in items}
    assert categories == {
        "turning",
        "millturn",
        "milling_3plus2",
        "five_axis",
        "swiss_type",
        "wire_edm",
        "robotics",
        "cad_to_cam",
        "hsm_adaptive",
        "nesting",
    }


@pytest.mark.parametrize("tutorial_meta", TUTORIAL_PROJECTS, ids=[t.id for t in TUTORIAL_PROJECTS])
def test_run_every_builtin_tutorial_e2e(tmp_path: Path, tutorial_meta) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / tutorial_meta.id)
    res = run_tutorial(svc, tutorial_meta.id)
    assert res.status == "passed"
    assert res.tutorial.id == tutorial_meta.id
    assert res.collision_count == 0
    assert res.operation_count >= 1
    assert res.gcode_lines >= 5
    assert len(res.gcode_preview.strip()) > 0
    assert res.summary_ru != ""


def test_tutorials_rest_and_mcp_parity(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    app = create_app(workspace_dir=tmp_path / "ws_api")
    client = TestClient(app)

    r_list = client.get("/api/tutorials")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 10

    r_run = client.post("/api/tutorials/t10_true_shape_nesting/run")
    assert r_run.status_code == 200
    assert r_run.json()["status"] == "passed"
    assert r_run.json()["gcode_lines"] >= 5

    r_404 = client.post("/api/tutorials/nonexistent_xyz/run")
    assert r_404.status_code == 404

    assert ("GET", "/api/tutorials") in REST_TO_MCP_MAP
    assert ("POST", "/api/tutorials/{tutorial_id}/run") in REST_TO_MCP_MAP

    mcp = OpenCAMMCPServer(svc)
    mcp_list = mcp.handle_request(
        {"jsonrpc": "2.0", "id": 91, "method": "tools/call", "params": {"name": "cam_list_tutorials", "arguments": {}}}
    )
    assert mcp_list is not None and mcp_list["result"]["structuredContent"]["count"] == 10

    mcp_run = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 92,
            "method": "tools/call",
            "params": {"name": "cam_run_tutorial", "arguments": {"tutorial_id": "t06_wire_edm_4axis"}},
        }
    )
    assert mcp_run is not None and mcp_run["result"]["structuredContent"]["status"] == "passed"
