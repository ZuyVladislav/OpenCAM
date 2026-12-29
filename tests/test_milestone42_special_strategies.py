"""Tests for Milestone 42 PR #3: 4X Wire EDM XYUV, 5X Laser/Plasma, GOST 13755 Gear Skiving."""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.gear_skiving import (
    GearSkivingSpec,
    compute_gost13755_gear_geometry,
    generate_gear_skiving,
)
from opencam.cam.laser_plasma_5axis import (
    LaserPlasma5AxisSpec,
    generate_laser_plasma_5axis,
)
from opencam.cam.wire_edm import (
    WireEdm4AxisSpec,
    generate_wire_edm_4axis,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.service import OpenCAMService

# ---------------------------------------------------------------------------
# 1. 4-Axis Wire EDM XYUV (4 industrial postprocessors + sync + tabs + taper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dialect", "expected_tokens"),
    [
        ("fanuc", ["M60", "G41 D01", "G40", "M50", "U", "V"]),
        ("agiecharmilles", ["TEC,", "C001", "G41", "M50", "U", "V"]),
        ("mitsubishi", ["M20", "E1011", "G41 H001", "M21", "U", "V"]),
        ("sodick", ["T94", "C000", "G41 H001", "T95", "U", "V"]),
    ],
)
def test_wire_edm_4axis_all_four_postprocessors(dialect: str, expected_tokens: list[str]) -> None:
    # Independent square lower contour -> octagonal/circular upper contour (true 4X XYUV)
    lower = [(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)]
    upper = [
        (12.0 * math.cos(2.0 * math.pi * k / 8.0), 12.0 * math.sin(2.0 * math.pi * k / 8.0))
        for k in range(8)
    ]
    spec = WireEdm4AxisSpec(
        lower_contour=lower,
        upper_contour=upper,
        z_lower_mm=0.0,
        z_upper_mm=35.0,
        skim_passes=2,
        tab_width_mm=1.5,
        dialect=dialect,  # type: ignore[arg-type]
    )
    res = generate_wire_edm_4axis(spec)
    assert res.is_4axis_uv is True
    assert res.total_passes == 3
    assert res.offsets_mm[0] > res.offsets_mm[1] > res.offsets_mm[2]
    assert res.taper_within_limit is True
    assert res.tab_inserted is True
    assert res.verification_valid is True
    assert "M00" in res.gcode
    for tok in expected_tokens:
        assert tok in res.gcode


def test_wire_edm_4axis_vertex_pairs_and_taper_limit() -> None:
    lower = [(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)]
    upper = [(-14.0, -14.0), (14.0, -14.0), (14.0, 14.0), (-14.0, 14.0)]
    spec = WireEdm4AxisSpec(
        lower_contour=lower,
        upper_contour=upper,
        sync_mode="vertex_pairs",
        sync_pairs=[(0, 0), (1, 1), (2, 2), (3, 3)],
        z_upper_mm=20.0,
        max_taper_deg=30.0,
        tab_width_mm=0.0,
        dialect="fanuc",
    )
    res = generate_wire_edm_4axis(spec)
    assert res.sync_mode == "vertex_pairs"
    assert res.tab_inserted is False
    assert res.verification_valid is True
    assert res.max_achieved_taper_deg > 10.0

    # Exceeding max taper must be flagged
    steep = WireEdm4AxisSpec(lower_contour=lower, taper_deg=25.0, max_taper_deg=15.0, z_upper_mm=30.0)
    res_steep = generate_wire_edm_4axis(steep)
    assert res_steep.taper_within_limit is False
    assert res_steep.verification_valid is False


# ---------------------------------------------------------------------------
# 2. 5-Axis Laser / Plasma Normal-Aligned Cutting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("process", "surface_kind", "dialect", "expected_tok"),
    [
        ("fiber_laser", "tube_cutout", "sinumerik", "TRAORI(1)"),
        ("plasma", "dome_shell", "fanuc", "G43.4"),
        ("fiber_laser", "conical_hood", "haas", "G234"),
    ],
)
def test_laser_plasma_5axis_surfaces_and_pierce(
    process: str,
    surface_kind: str,
    dialect: str,
    expected_tok: str,
) -> None:
    spec = LaserPlasma5AxisSpec(
        process=process,  # type: ignore[arg-type]
        surface_kind=surface_kind,  # type: ignore[arg-type]
        surface_radius_mm=45.0,
        cutout_radius_mm=16.0,
        standoff_mm=1.2,
        pierce_height_mm=4.5,
        pierce_delay_sec=0.45,
        cut_power_w=3200,
        assist_gas="N2",
        dialect=dialect,  # type: ignore[arg-type]
    )
    res = generate_laser_plasma_5axis(spec)
    assert res.pierce_verified is True
    assert res.standoff_verified is True
    assert res.max_normal_error_deg == 0.0
    assert res.point_count >= 64
    assert expected_tok in res.gcode
    assert "G04" in res.gcode
    assert res.estimated_cycle_time_sec > 1.0


def test_laser_5axis_corner_power_modulation() -> None:
    # Sharp 90-degree square in XY plane with +Z normal triggers corner power drop
    pts = [
        (0.0, 0.0, 10.0, 0.0, 0.0, 1.0),
        (20.0, 0.0, 10.0, 0.0, 0.0, 1.0),
        (20.0, 20.0, 10.0, 0.0, 0.0, 1.0),
        (0.0, 20.0, 10.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 10.0, 0.0, 0.0, 1.0),
    ]
    spec = LaserPlasma5AxisSpec(
        surface_kind="freeform_points",
        freeform_points=pts,
        cut_power_w=4000,
        corner_power_scale=0.65,
    )
    res = generate_laser_plasma_5axis(spec)
    assert res.min_corner_power_w < res.nominal_power_w
    assert res.min_corner_power_w == 2600


# ---------------------------------------------------------------------------
# 3. Gear Skiving (GOST 13755-81)
# ---------------------------------------------------------------------------


def test_gear_skiving_gost13755_external_and_internal() -> None:
    # External spur gear: m=2.5, z=32 -> d=80, da=85, df=73.75 (h=5.625)
    ext_spec = GearSkivingSpec(
        module_mm=2.5,
        teeth_work=32,
        teeth_tool=20,
        helix_angle_work_deg=0.0,
        helix_angle_tool_deg=20.0,
        internal=False,
        radial_passes=6,
        dialect="sinumerik",
    )
    g = compute_gost13755_gear_geometry(ext_spec)
    assert g.standard == "ГОСТ 13755-81"
    assert g.pitch_diameter_mm == pytest.approx(80.0, abs=1e-3)
    assert g.tip_diameter_mm == pytest.approx(85.0, abs=1e-3)
    assert g.root_diameter_mm == pytest.approx(73.75, abs=1e-3)
    assert g.crossed_axis_angle_sigma_deg == pytest.approx(20.0, abs=1e-3)
    assert g.undercut_warning is False
    assert len(g.involute_flank_xy) >= 10

    res = generate_gear_skiving(ext_spec)
    assert res.sync_verified is True
    assert res.sigma_angle_ok is True
    assert len(res.passes) == 6
    assert "EGDEF(" in res.gcode and "EGON(" in res.gcode and "EGOFS(" in res.gcode
    assert "B20.000" in res.gcode

    # Internal helical gear on Fanuc (G81.4 + helical C-phase delta)
    int_spec = GearSkivingSpec(
        module_mm=2.0,
        teeth_work=48,
        teeth_tool=24,
        helix_angle_work_deg=12.0,
        helix_angle_tool_deg=32.0,
        internal=True,
        face_width_mm=28.0,
        radial_passes=5,
        dialect="fanuc",
    )
    res_int = generate_gear_skiving(int_spec)
    assert res_int.geometry.internal is True
    assert res_int.geometry.tip_diameter_mm < res_int.geometry.pitch_diameter_mm < res_int.geometry.root_diameter_mm
    assert res_int.sync_verified is True
    assert "G81.4" in res_int.gcode and "G80.4" in res_int.gcode
    assert abs(res_int.passes[0].helical_c_delta_deg) > 1.0


def test_special_strategies_rest_and_mcp_roundtrip(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_edm = client.post("/api/cam/wire-edm-4axis", json={"taper_deg": 4.0, "dialect": "sodick"})
    assert r_edm.status_code == 200 and r_edm.json()["verification_valid"] is True

    r_las = client.post("/api/cam/laser-plasma-5axis", json={"process": "plasma", "surface_kind": "dome_shell"})
    assert r_las.status_code == 200 and r_las.json()["pierce_verified"] is True

    r_gear = client.post("/api/cam/gear-skiving", json={"module_mm": 3.0, "teeth_work": 28, "dialect": "mazak"})
    assert r_gear.status_code == 200 and r_gear.json()["sync_verified"] is True

    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)
    for tool_name, payload in (
        ("cam_generate_wire_edm_4axis", {"spec": {"taper_deg": 3.0, "dialect": "mitsubishi"}}),
        ("cam_generate_laser_plasma_5axis", {"spec": {"surface_kind": "tube_cutout", "dialect": "fanuc"}}),
        ("cam_generate_gear_skiving", {"spec": {"module_mm": 2.0, "teeth_work": 36, "dialect": "okuma"}}),
    ):
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": tool_name,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": payload},
            }
        )
        assert resp is not None and "result" in resp
        data = json.loads(resp["result"]["content"][0]["text"])
        assert len(data["gcode"]) > 80
