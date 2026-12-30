"""Milestone 46 (PR 2) tests: CNC Probing (5 systems) & 2D True-Shape Nesting (NFP/Clipper2)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.probing import (
    ProbingOperationSpec,
    ProbingProgramSpec,
    generate_probing_program,
    list_probing_systems,
    verify_probing_program,
)
from opencam.cam.true_shape_nesting import (
    TrueShapeNestingSpec,
    TrueShapePartInput,
    run_true_shape_nesting,
)
from opencam.mcp.server import REST_TO_MCP_MAP, OpenCAMMCPServer
from opencam.service import OpenCAMService


@pytest.mark.parametrize(
    ("system", "wcs", "expected_tokens"),
    [
        ("renishaw", "G54", ["G65 P9832", "G65 P9810", "G65 P9811", "G65 P9814", "G65 P9812", "G65 P9823", "G65 P9833", "S1"]),
        ("sinumerik", "G55", ["CYCLE978", "CYCLE977", "CYCLE998", "G55"]),
        ("heidenhain", "G56", ["TCH PROBE 417", "TCH PROBE 412", "TCH PROBE 410", "TCH PROBE 400", "Q305=+3"]),
        ("blum", "G57", ["G65 P9700", "G65 P9710", "G65 P9721", "G65 P9724", "G65 P9722", "G65 P9701", "S4"]),
        ("baltsystem", "G59", ["G31", "(UIO, G59", "G59"]),
    ],
)
def test_probing_all_5_systems_and_wcs_alignment(system: str, wcs: str, expected_tokens: list[str]) -> None:
    ops = [
        ProbingOperationSpec(cycle="z_surface", label="Top Z0", nominal_z_mm=0.0),
        ProbingOperationSpec(cycle="bore", label="Center Bore", feature_diameter_mm=32.0, measure_depth_z_mm=-6.0),
        ProbingOperationSpec(cycle="pocket", label="Rect Pocket", feature_width_x_mm=50.0, feature_width_y_mm=35.0),
        ProbingOperationSpec(cycle="angle_align", label="Angle", angle_span_mm=70.0),
    ]
    res = generate_probing_program(ProbingProgramSpec(system=system, target_wcs=wcs, operations=ops))  # type: ignore[arg-type]
    assert res.verification.valid is True
    assert res.verification.spindle_safe is True
    assert res.verification.probe_activation_balanced is True
    assert res.verification.wcs_update_present is True
    assert res.verification.cycles_detected >= 4
    assert res.estimated_time_sec > 10.0
    for tok in expected_tokens:
        assert tok in res.gcode, f"Missing token {tok!r} in {system} probing program"


def test_probing_verifier_rejects_spindle_rotation_hazard() -> None:
    bad_code = "%\nO9010\nM03 S1200\nG65 P9832\nG65 P9811 Z0.000 S1\nG65 P9833\nM30\n%\n"
    rep = verify_probing_program(bad_code, "renishaw", target_wcs="G54")
    assert rep.valid is False
    assert rep.spindle_safe is False
    assert any(it.code == "PROBE_SPINDLE_ROTATION" for it in rep.issues)


def test_probing_catalog_lists_all_5_systems() -> None:
    systems = list_probing_systems()
    assert {s.key for s in systems} == {"renishaw", "sinumerik", "heidenhain", "blum", "baltsystem"}


def test_true_shape_nesting_interlocking_l_brackets_laser_and_iso_verified() -> None:
    # L-brackets should interlock at 0 / 180 deg with zero overlaps and high KIM > 45%
    res = run_true_shape_nesting(
        TrueShapeNestingSpec(
            sheet_width_mm=360.0,
            sheet_height_mm=220.0,
            margin_mm=8.0,
            part_gap_mm=4.0,
            kerf_mm=0.3,
            rotation_step_deg=90,
            process_kind="laser",
            tabs_per_part=2,
            tab_width_mm=3.0,
            preset_key="l_brackets",
        )
    )
    assert res.requested_parts == 8
    assert res.placed_parts >= 6
    assert res.overlap_count == 0
    assert res.min_clearance_actual_mm is not None and res.min_clearance_actual_mm >= 3.8
    assert res.bounding_utilization_pct > 50.0
    assert res.utilization_pct > 30.0
    assert res.total_tabs == res.placed_parts * 2
    assert "MICRO-TAB BEAM OFF" in res.gcode
    assert "G04 P0.35" in res.gcode
    assert res.iso_verification.valid is True
    assert [it for it in res.iso_verification.issues if it.severity == "error"] == []

    # Check that non-zero rotations were actually used to pack L-brackets tightly
    rotations_used = {int(p.rotation_deg) for p in res.placements}
    assert len(rotations_used) >= 2


def test_true_shape_nesting_milling_with_z_tabs_and_custom_polygons() -> None:
    tri_poly = [(0.0, 0.0), (70.0, 0.0), (0.0, 60.0)]
    res = run_true_shape_nesting(
        TrueShapeNestingSpec(
            sheet_width_mm=260.0,
            sheet_height_mm=180.0,
            margin_mm=6.0,
            part_gap_mm=3.0,
            tool_diameter_mm=6.0,
            process_kind="milling",
            sheet_thickness_mm=6.0,
            z_step_mm=3.0,
            tabs_per_part=2,
            tab_width_mm=4.0,
            tab_height_mm=1.5,
            parts=[TrueShapePartInput(part_id="TRI", name="Косынка", polygon=tri_poly, quantity=6)],
        )
    )
    assert res.placed_parts >= 4
    assert res.overlap_count == 0
    # Milling clearance includes tool diameter + part_gap = 9 mm
    assert res.min_clearance_actual_mm is not None and res.min_clearance_actual_mm >= 8.5
    assert "T01 M06" in res.gcode
    assert "Z-4.500" in res.gcode  # tab hop height (-6.0 + 1.5 = -4.5)
    assert res.iso_verification.valid is True


def test_probing_and_true_shape_rest_and_mcp_100_percent_parity(tmp_path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_sys = client.get("/api/probing/systems")
    assert r_sys.status_code == 200
    assert len(r_sys.json()) == 5

    r_probe = client.post("/api/probing/generate", json={"system": "baltsystem", "target_wcs": "G58"})
    assert r_probe.status_code == 200
    assert r_probe.json()["verification"]["valid"] is True

    r_nest = client.post("/api/nesting/true-shape", json={"preset_key": "gussets_mix", "process_kind": "laser"})
    assert r_nest.status_code == 200
    d_nest = r_nest.json()
    assert d_nest["placed_parts"] >= 6
    assert d_nest["overlap_count"] == 0
    assert d_nest["iso_verification"]["valid"] is True

    # MCP 100% parity
    assert ("GET", "/api/probing/systems") in REST_TO_MCP_MAP
    assert ("POST", "/api/probing/generate") in REST_TO_MCP_MAP
    assert ("POST", "/api/nesting/true-shape") in REST_TO_MCP_MAP

    mcp = OpenCAMMCPServer(svc)
    m_probe = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "cam_probing_generate", "arguments": {"system": "sinumerik", "target_wcs": "G55"}},
        }
    )
    assert m_probe is not None and not m_probe["result"]["isError"]
    assert m_probe["result"]["structuredContent"]["verification"]["valid"] is True

    m_nest = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "cam_true_shape_nesting", "arguments": {"preset_key": "flanges_plate"}},
        }
    )
    assert m_nest is not None and not m_nest["result"]["isError"]
    assert m_nest["result"]["structuredContent"]["overlap_count"] == 0
