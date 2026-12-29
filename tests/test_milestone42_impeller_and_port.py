"""Tests for Milestone 42 PR #2: 5-Axis Impeller/Blisk & Curved Port Machining."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.impeller_5axis import (
    HAS_RUST_BVH,
    ImpellerSpec,
    PortMachiningSpec,
    generate_impeller_blade_5axis,
    generate_port_machining_5axis,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.service import OpenCAMService


@pytest.mark.parametrize(
    ("dialect", "expected_rtcp"),
    [
        ("sinumerik", "TRAORI(1)"),
        ("fanuc", "G43.4"),
        ("heidenhain", "FUNCTION TCPM"),
        ("haas", "G234"),
    ],
)
def test_impeller_5axis_collision_free_and_dialects(dialect: str, expected_rtcp: str) -> None:
    spec = ImpellerSpec(
        hub_radius_inlet_mm=18.0,
        hub_radius_outlet_mm=44.0,
        shroud_radius_inlet_mm=38.0,
        shroud_radius_outlet_mm=60.0,
        axial_length_mm=42.0,
        blade_count=7,
        splitter_blades=False,
        tool_diameter_mm=6.0,
        scallop_height_mm=0.008,
        dialect=dialect,  # type: ignore[arg-type]
    )
    res = generate_impeller_blade_5axis(spec)
    assert res.bvh_triangle_count > 1000
    if HAS_RUST_BVH:
        assert res.bvh_engine == "rust_triangle_bvh"
    assert res.bvh_collisions == 0
    assert res.gouge_count == 0
    assert res.channel_rough_points > 20
    assert res.blade_finish_points > 60
    assert res.hub_fillet_points > 20
    assert res.estimated_cycle_time_sec > 1.0
    assert expected_rtcp in res.gcode
    assert len(res.preview_points) > 20


def test_impeller_5axis_with_splitter_blades() -> None:
    spec = ImpellerSpec(
        blade_count=6,
        splitter_blades=True,
        blade_thickness_mm=1.8,
        twist_angle_deg=42.0,
        tool_diameter_mm=5.0,
        channels_to_generate=2,
        dialect="sinumerik",
    )
    res = generate_impeller_blade_5axis(spec)
    assert res.total_blades_with_splitters == 12
    assert res.channels_generated == 2
    assert res.bvh_collisions == 0
    assert res.gouge_count == 0
    assert res.total_points > 400


@pytest.mark.parametrize("bend_deg", [25.0, 48.0, 65.0])
def test_port_5axis_curved_dual_end_bvh_zero_collisions(bend_deg: float) -> None:
    spec = PortMachiningSpec(
        port_length_mm=96.0,
        bend_angle_deg=bend_deg,
        inlet_radius_mm=19.0,
        throat_radius_mm=15.0,
        outlet_radius_mm=17.5,
        tool_diameter_mm=10.0,
        shank_diameter_mm=5.5,
        reach_mm=64.0,
        overlap_mm=6.0,
        dialect="sinumerik",
    )
    res = generate_port_machining_5axis(spec)
    assert res.bvh_triangle_count > 1000
    if HAS_RUST_BVH:
        assert res.bvh_engine == "rust_triangle_bvh"
    assert res.bvh_collisions == 0
    assert res.shank_collisions == 0
    assert res.gouge_count == 0
    assert res.overlap_verified is True
    assert res.overlap_mm >= 4.5
    assert res.inlet_points > 50
    assert res.outlet_points > 50
    assert "TRAORI(1)" in res.gcode
    assert "TRAFOOF" in res.gcode


def test_impeller_and_port_rest_and_mcp_roundtrip(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_imp = client.post(
        "/api/cam/impeller-5axis",
        json={"blade_count": 7, "splitter_blades": True, "tool_diameter_mm": 6.0, "dialect": "fanuc"},
    )
    assert r_imp.status_code == 200
    imp_data = r_imp.json()
    assert imp_data["bvh_collisions"] == 0
    assert "G43.4" in imp_data["gcode"]

    r_port = client.post(
        "/api/cam/port-5axis",
        json={"port_length_mm": 90.0, "bend_angle_deg": 45.0, "dialect": "heidenhain"},
    )
    assert r_port.status_code == 200
    port_data = r_port.json()
    assert port_data["shank_collisions"] == 0
    assert port_data["overlap_verified"] is True
    assert "FUNCTION TCPM" in port_data["gcode"]

    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)

    resp_imp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "cam_generate_impeller_5axis", "arguments": {"spec": {"blade_count": 5, "dialect": "sinumerik"}}},
        }
    )
    assert resp_imp is not None and "result" in resp_imp
    assert json.loads(resp_imp["result"]["content"][0]["text"])["bvh_collisions"] == 0

    resp_port = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "cam_generate_port_5axis", "arguments": {"spec": {"bend_angle_deg": 40.0, "dialect": "haas"}}},
        }
    )
    assert resp_port is not None and "result" in resp_port
    assert json.loads(resp_port["result"]["content"][0]["text"])["shank_collisions"] == 0
