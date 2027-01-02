"""Tests for Milestone 51 PR 1: Manual 3D Entry Point Drag, Keep-Out Clamp Auto-Avoidance & G54->G55 3D IPW Transfer."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.shopfloor_edit import (
    HAS_RUST_TRIDEXEL,
    KeepOutZoneSpec,
    apply_keep_out_zones_to_toolpath,
)
from opencam.mcp.server import REST_TO_MCP_MAP, OpenCAMMCPServer
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.service import OpenCAMService


def test_keep_out_zone_lift_over_and_detour_xy_zero_violations() -> None:
    # Build synthetic toolpath that cuts directly through clamp at X=[10..30], Y=[-10..10], Z=[0..15]
    stp = SetupToolpath(
        setup_id="setup_1",
        setup_name="G54",
        program_number=1001,
        operations=[
            OperationToolpath(
                operation_id="op_pocket",
                operation_name="Pocket",
                operation_kind="mill_pocket",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-20.0, y=0.0, z=25.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=-20.0, y=0.0, z=2.0, feed=300.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=50.0, y=0.0, z=2.0, feed=500.0),
                    ToolpathBlock(motion=MotionType.RAPID, x=50.0, y=0.0, z=25.0),
                ],
            )
        ],
    )
    clamp_lift = KeepOutZoneSpec(
        id="clamp_1",
        name="Прижим 1",
        bmin=(10.0, -10.0, 0.0),
        bmax=(30.0, 10.0, 15.0),
        clearance_mm=3.0,
        avoid_mode="lift_over",
    )
    rep_lift = apply_keep_out_zones_to_toolpath(stp, [clamp_lift], tool_radii_by_number={1: 5.0}, safe_z=30.0)
    assert rep_lift.detected_intersections >= 1
    assert rep_lift.rerouted_segments >= 1
    assert rep_lift.remaining_violations == 0
    assert rep_lift.max_detour_z_mm >= 25.0

    # Now test detour_xy mode on a fresh toolpath
    stp2 = SetupToolpath(
        setup_id="setup_1",
        setup_name="G54",
        program_number=1002,
        operations=[
            OperationToolpath(
                operation_id="op_contour",
                operation_name="Contour",
                operation_kind="mill_contour",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-25.0, y=0.0, z=30.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=-25.0, y=0.0, z=2.0, feed=300.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=55.0, y=0.0, z=2.0, feed=500.0),
                ],
            )
        ],
    )
    clamp_xy = KeepOutZoneSpec(
        id="clamp_xy",
        name="Прижим XY",
        bmin=(10.0, -8.0, 0.0),
        bmax=(25.0, 8.0, 18.0),
        clearance_mm=2.0,
        avoid_mode="detour_xy",
    )
    rep_xy = apply_keep_out_zones_to_toolpath(stp2, [clamp_xy], tool_radii_by_number={1: 4.0}, safe_z=30.0)
    assert rep_xy.detected_intersections >= 1
    assert rep_xy.remaining_violations == 0


def test_shopfloor_entry_point_keep_out_and_g54_g55_ipw_rest_and_mcp(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_api")
    client = TestClient(app)

    # Generate milling pocket plate + plan
    r_part = client.post("/api/parts/generate", json={"family": "pocket_plate"})
    assert r_part.status_code == 200
    part_id = r_part.json()["part_id"]

    r_plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    )
    assert r_plan.status_code == 200
    proj = r_plan.json()["project"]
    pid = r_plan.json()["project_id"]
    sid = proj["setups"][0]["id"]
    op_id = proj["setups"][0]["operations"][0]["id"]

    # 1) Set manual 3D entry point (helical, safely above Z=22 top face)
    r_ep = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations/{op_id}/entry-point",
        json={"entry_x": 54.0, "entry_y": -46.0, "entry_z": 22.5, "lead_mode": "helical"},
    )
    assert r_ep.status_code == 200
    ep_data = r_ep.json()
    assert ep_data["entry_point"] == [54.0, -46.0, 22.5]
    assert ep_data["release_gate"] == "PASS"
    assert "Manual 3D entry" in ep_data["gcode"] or len(ep_data["gcode"].splitlines()) >= 10

    # 2) Upsert keep-out clamp zone -> verify 0 remaining violations -> list -> delete
    r_ko = client.post(
        f"/api/projects/{pid}/setups/{sid}/keep-out-zones",
        json={
            "id": "clamp_left",
            "name": "Прижим левый",
            "bmin": [-15.0, -15.0, -5.0],
            "bmax": [15.0, 15.0, 20.0],
            "clearance_mm": 3.0,
            "avoid_mode": "lift_over",
        },
    )
    assert r_ko.status_code == 200
    ko_data = r_ko.json()
    assert ko_data["avoidance_report"]["remaining_violations"] == 0
    assert len(ko_data["zones"]) == 1

    r_list = client.get(f"/api/projects/{pid}/setups/{sid}/keep-out-zones")
    assert r_list.status_code == 200 and r_list.json()["count"] == 1

    r_del = client.delete(f"/api/projects/{pid}/setups/{sid}/keep-out-zones/clamp_left")
    assert r_del.status_code == 200 and r_del.json()["deleted"] is True

    # 3) Transfer real 3D IPW G54 -> G55 across 180-deg flip
    r_ipw = client.post(
        f"/api/projects/{pid}/ipw-transfer",
        json={"source_setup_id": sid, "target_setup_id": "setup_2", "flip_axis": "X", "source_wcs": "G54", "target_wcs": "G55"},
    )
    assert r_ipw.status_code == 200
    ipw_data = r_ipw.json()
    assert ipw_data["setup_count"] >= 2
    assert ipw_data["source_wcs"] == "G54"
    assert ipw_data["target_wcs"] == "G55"
    assert ipw_data["initial_volume_mm3"] > 0
    assert ipw_data["remaining_carried_mm3"] > 0
    if HAS_RUST_TRIDEXEL:
        assert ipw_data["engine"] == "rust_tridexel_5x_ipw_transfer"

    # 4) Verify 100% REST <-> MCP parity for all 5 new routes + live MCP call
    for route in (
        ("POST", "/api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/entry-point"),
        ("GET", "/api/projects/{project_id}/setups/{setup_id}/keep-out-zones"),
        ("POST", "/api/projects/{project_id}/setups/{setup_id}/keep-out-zones"),
        ("DELETE", "/api/projects/{project_id}/setups/{setup_id}/keep-out-zones/{zone_id}"),
        ("POST", "/api/projects/{project_id}/ipw-transfer"),
    ):
        assert route in REST_TO_MCP_MAP

    svc = OpenCAMService(workspace_dir=tmp_path / "ws_mcp")
    imp = svc.generate_reference_part("pocket_plate")
    plan = svc.plan_operations(imp.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    mcp = OpenCAMMCPServer(svc)
    resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 511,
            "method": "tools/call",
            "params": {
                "name": "cam_transfer_ipw_g54_g55",
                "arguments": {"project_id": plan.project_id, "flip_axis": "Y"},
            },
        }
    )
    assert resp is not None and "result" in resp
    assert resp["result"]["structuredContent"]["flip_axis"] == "Y"
