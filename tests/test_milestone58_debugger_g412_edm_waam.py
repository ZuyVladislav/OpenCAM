"""Milestone 58 (PR #1): Interactive G-Code<->3D Debugger, G41.2/G42.2 3D Surface Comp,
4X Wire EDM 3D Cut/Slug Simulation, and WAAM/DED Thermal & 5X Overhang Control."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.five_axis_pro import FiveAxisProConfig, generate_flowline_5axis_toolpath
from opencam.cam.mold_3d import (
    Mold3DConfig,
    generate_spiral_morph_finish_toolpath,
    generate_steep_and_shallow_toolpath,
)
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis, simulate_wire_edm_3d
from opencam.mcp.server import REST_TO_MCP_MAP, OpenCAMMCPServer
from opencam.models.cldata import SetupToolpath
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.robotics import (
    ExternalAxesConfig,
    RoboticsProcessSpec,
    WaamThermalOverhangSpec,
    plan_and_post_robotics,
    plan_waam_thermal_and_overhang,
)
from opencam.service import OpenCAMService
from opencam.simulation.cimco_light import (
    CimcoInspectSpec,
    CimcoLiveEditSpec,
    inspect_external_nc,
    live_edit_nc,
)
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic


# ---------------------------------------------------------------------------
# 1. Interactive G-Code <-> 3D Debugger + Live Edit + XSS Safety
# ---------------------------------------------------------------------------
def test_cimco_bidirectional_line_no_and_live_edit_deltas() -> None:
    nc_base = """%
O5801 (DEBUGGER TEST)
G90 G17 G54 G40 G49 G80
T02 M06
S4200 M03
G00 X0.0 Y0.0 Z15.0
G01 Z-2.0 F200.0
G01 X60.0 Y0.0 F400.0
G01 X60.0 Y40.0 F400.0
G01 X0.0 Y40.0 F400.0
G00 Z15.0
M30
%
"""
    nc_fast = nc_base.replace("F400.0", "F800.0")

    ins = inspect_external_nc(CimcoInspectSpec(gcode=nc_base, dialect="fanuc", run_tri_dexel=True))
    assert ins.valid is True
    assert ins.iso_valid is True
    assert ins.segment_count >= 5
    for seg in ins.segments:
        assert seg.line_no == seg.source_line
        assert seg.line_no >= 1
        assert len(seg.g_modes) >= 4
        assert str(seg.line_no) in ins.line_to_segments
        assert seg.index in ins.line_to_segments[str(seg.line_no)]

    # Live edit doubling feedrate must reduce cycle time and track cursor line -> exact 3D segment
    edited = live_edit_nc(
        CimcoLiveEditSpec(
            gcode=nc_fast,
            previous_gcode=nc_base,
            cursor_line=8,
            dialect="fanuc",
            run_tri_dexel=True,
        )
    )
    assert edited.inspect.valid is True
    assert edited.inspect.iso_valid is True
    assert edited.cycle_time_delta_sec < -2.0
    assert edited.active_line_no == 8
    assert edited.active_telemetry is not None
    assert edited.active_telemetry["line_no"] == 8
    assert edited.active_telemetry["tool_number"] == 2
    assert edited.active_telemetry["feed_mm_min"] == pytest.approx(800.0, abs=1.0)
    assert "G01" in edited.active_telemetry["g_modes"]
    assert "G90" in edited.active_telemetry["g_modes"]
    assert 8 in edited.changed_lines


def test_cimco_live_edit_detects_iso_error_and_tridexel_collision() -> None:
    # Uncancelled G41 + rapid plunge deep into stock -> ISO error + TriDexel rapid collision
    bad_nc = """%
O5802 (<script>alert(1)</script>)
G90 G17 G54 G40 G49
T01 M06
S3000 M03
G00 X0.0 Y0.0 Z20.0
G01 G41 D01 X10.0 Y10.0 Z-2.0 F400.0
G00 X50.0 Y50.0 Z-10.0
M30
%
"""
    res = live_edit_nc(
        CimcoLiveEditSpec(
            gcode=bad_nc,
            dialect="fanuc",
            stock_box=(-10.0, 60.0, -10.0, 60.0, -20.0, 0.0),
            run_tri_dexel=True,
        )
    )
    assert res.inspect.iso_valid is False
    assert any("G40" in e for e in res.inspect.iso_errors)
    assert res.inspect.cutter_comp_balanced is False
    assert res.collision_count >= 1
    assert res.inspect.valid is False


def test_frontend_debugger_uses_textcontent_for_xss_safety() -> None:
    panels_js = (Path(__file__).resolve().parents[1] / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")
    assert "_buildCimcoResultBoxDom" in panels_js
    assert "/api/cimco/live-edit" in panels_js
    assert "txtSpan.textContent" in panels_js
    assert "renderWireEdm3DSimulation" in panels_js


# ---------------------------------------------------------------------------
# 2. 3D Surface Cutter Radius Compensation (G41.2 / G42.2 / CUT3DF / LN / G40)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dialect,expected_token", [
    ("fanuc", "G41.2"),
    ("haas", "G41.2"),
    ("sinumerik", "CUT3DF"),
    ("heidenhain", "LN "),
])
def test_3d_surface_comp_post_iso_and_sim_offset(dialect: str, expected_token: str) -> None:
    def _dome(x: float, y: float) -> float:
        return -4.0 - 6.0 * (1.0 - math.cos(x / 20.0) * math.cos(y / 20.0)) * 0.5

    cfg = Mold3DConfig(
        x_min=-18.0,
        x_max=18.0,
        y_min=-15.0,
        y_max=15.0,
        tool_radius_mm=4.0,
        enable_3d_comp=True,
        comp_3d_side="left",
    )
    op_tp = generate_spiral_morph_finish_toolpath(_dome, cfg, turns=2, points_per_turn=14)
    setup_tp = SetupToolpath(setup_id="s3d", setup_name="3D Comp", program_number=5810, operations=[op_tp])
    machine = get_machine_profile("haas_vf2_mill")
    gcode = get_postprocessor(dialect).post_process(setup_tp, machine, wcs_code="G54")

    assert expected_token in gcode
    if dialect in ("fanuc", "haas"):
        assert "G40" in gcode
        assert "D01" in gcode
    elif dialect == "sinumerik":
        assert "A4=" in gcode and "B4=" in gcode and "C4=" in gcode
        assert "G40" in gcode and "CUT2DF" in gcode
    elif dialect == "heidenhain":
        assert "NX" in gcode and "NY" in gcode and "NZ" in gcode

    iso = verify_iso6983(gcode, dialect=dialect)
    assert iso.valid is True, f"ISO errors for {dialect}: {iso.issues}"
    assert iso.cutter_comp_balanced is True

    r_comp = 4.0
    sim_on = simulate_gcode_kinematic(
        GCodeSimSpec(gcode=gcode, dialect=dialect, tool_diameter_mm=8.0, comp_3d_radius_mm=r_comp, run_tri_dexel=False)
    )
    sim_off = simulate_gcode_kinematic(
        GCodeSimSpec(gcode=gcode, dialect=dialect, tool_diameter_mm=8.0, comp_3d_radius_mm=0.0, run_tri_dexel=False)
    )
    assert sim_on.valid is True
    assert sim_on.comp_3d_used is True
    assert sim_on.cutter_comp_balanced is True

    shifts = [
        math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
        for a, b in zip(sim_on.frames, sim_off.frames)
        if a.comp_3d_active and a.motion != "rapid"
    ]
    assert len(shifts) >= 10
    for d in shifts:
        assert d == pytest.approx(r_comp, abs=0.02)


def test_g412_vs_g422_normal_sign_and_5axis_flowline_normals() -> None:
    # Explicit normal N = (0.6, 0.0, 0.8) -> |N|=1, R_comp=5.0 => shift (+/-3.0, 0.0, +/-4.0)
    nc_g412 = """%
O5811
G17 G21 G90 G40 G49 G54
T01 M06
S8000 M03
G00 X0.0 Y0.0 Z20.0
G01 G41.2 X10.0 Y0.0 Z-5.0 I0.6000 J0.0000 K0.8000 D01 F1000.0
G01 X20.0 Y0.0 Z-5.0 I0.6000 J0.0000 K0.8000
G01 G40 Z5.0
G00 Z20.0
M30
%
"""
    nc_g422 = nc_g412.replace("G41.2", "G42.2")
    s_pos = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_g412, dialect="fanuc", comp_3d_radius_mm=5.0, run_tri_dexel=False))
    s_neg = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_g422, dialect="fanuc", comp_3d_radius_mm=5.0, run_tri_dexel=False))
    f_pos = [f for f in s_pos.frames if f.comp_3d_active][0]
    f_neg = [f for f in s_neg.frames if f.comp_3d_active][0]
    assert (f_pos.x, f_pos.y, f_pos.z) == pytest.approx((13.0, 0.0, -1.0), abs=0.01)
    assert (f_neg.x, f_neg.y, f_neg.z) == pytest.approx((7.0, 0.0, -9.0), abs=0.01)

    # 5-axis Flowline with 3D surface normals
    def _param_surf(u: float, v: float) -> tuple[float, float, float]:
        x = -20.0 + 40.0 * u
        y = -15.0 + 30.0 * v
        return (x, y, -3.0 + 4.0 * math.sin(u * math.pi) * math.sin(v * math.pi))

    op5, _ = generate_flowline_5axis_toolpath(
        _param_surf, FiveAxisProConfig(u_steps=10, v_passes=3, enable_3d_comp=True, comp_3d_side="right")
    )
    setup5 = SetupToolpath(setup_id="s5", setup_name="5X G42.2", program_number=5812, operations=[op5])
    nc5 = get_postprocessor("fanuc").post_process(setup5, get_machine_profile("haas_umc750_5axis"), wcs_code="G54")
    assert "G42.2" in nc5 and "G40" in nc5
    iso5 = verify_iso6983(nc5, dialect="fanuc")
    assert iso5.valid is True, f"5X G42.2 ISO errors: {iso5.issues}"

    # Zero normal must be caught by ISO verifier
    bad_zero_n = nc_g412.replace("I0.6000 J0.0000 K0.8000", "I0.0000 J0.0000 K0.0000")
    iso_bad = verify_iso6983(bad_zero_n, dialect="fanuc")
    assert iso_bad.valid is False
    assert any(i.code == "ZERO_SURFACE_NORMAL" for i in iso_bad.issues)

    # Steep & shallow 3D comp check
    op_ss, _ = generate_steep_and_shallow_toolpath(
        lambda x, y: -2.0 - 0.01 * (x * x + y * y),
        Mold3DConfig(x_min=-12, x_max=12, y_min=-12, y_max=12, grid_step_mm=6.0, stepover_mm=6.0, enable_3d_comp=True),
    )
    assert any(b.surface_normal is not None and b.comp_3d_mode == "left" for b in op_ss.blocks)


# ---------------------------------------------------------------------------
# 3. 4-Axis Wire EDM 3D Ruled-Surface Cut & Slug Drop Simulation
# ---------------------------------------------------------------------------
def test_wire_edm_3d_ruled_surface_slug_volume_tabs_and_drop() -> None:
    # Vertical 30x30 square extruded to H=30 mm => exact analytical slug volume = 27,000 mm^3
    spec_vert = WireEdm4AxisSpec(
        lower_contour=[(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)],
        z_lower_mm=0.0,
        z_upper_mm=30.0,
        taper_deg=0.0,
        tab_width_mm=1.2,
        glue_tabs_count=2,
    )
    sim_held = simulate_wire_edm_3d(spec_vert, cut_tabs=False)
    assert sim_held.valid is True
    assert sim_held.uv_within_limits is True
    assert sim_held.slug.volume_mm3 == pytest.approx(27000.0, rel=0.01)
    assert sim_held.slug.center_of_mass_mm == pytest.approx((0.0, 0.0, 15.0), abs=0.1)
    assert sim_held.slug.status == "held_by_tabs"
    assert sim_held.slug.slug_detached is False
    assert sim_held.slug.drop_vector_mm == (0.0, 0.0, 0.0)
    assert len(sim_held.slug.glue_tabs) == 2 and all(t.intact for t in sim_held.slug.glue_tabs)
    assert len(sim_held.workpiece_mesh.indices) > 30
    assert len(sim_held.slug_mesh.indices) > 30
    assert len(sim_held.ruled_cut_mesh.indices) > 30

    # Cut retention tabs -> free slug detachment & downward drop vector
    sim_drop = simulate_wire_edm_3d(spec_vert, cut_tabs=True)
    assert sim_drop.slug.status == "slug_detached"
    assert sim_drop.slug.slug_detached is True
    assert sim_drop.slug.drop_vector_mm[2] < -5.0
    assert all(not t.intact for t in sim_drop.slug.glue_tabs)

    # Tapered 4-axis XYUV frustum (square -> enlarged upper square):
    # Analytical frustum volume V = H/3 * (A_low + A_up + sqrt(A_low * A_up)), COM z > H/2
    spec_taper = WireEdm4AxisSpec(
        lower_contour=[(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)],
        z_lower_mm=0.0,
        z_upper_mm=40.0,
        taper_deg=10.0,
        tab_width_mm=0.0,
    )
    sim_t = simulate_wire_edm_3d(spec_taper)
    assert sim_t.valid is True
    assert sim_t.slug.slug_detached is True
    shift = 40.0 * math.tan(math.radians(10.0))
    a_low = 30.0 * 30.0
    a_up = (30.0 + 2.0 * shift) ** 2
    v_exact = (40.0 / 3.0) * (a_low + a_up + math.sqrt(a_low * a_up))
    assert sim_t.slug.volume_mm3 == pytest.approx(v_exact, rel=0.015)
    assert sim_t.slug.center_of_mass_mm[2] > 20.5  # heavier upper end shifts COM upward
    assert sim_t.ruled_surface_area_mm2 > 4.0 * 30.0 * 40.0

    # U/V axis limit violation must be caught
    spec_uv_lim = WireEdm4AxisSpec(
        z_upper_mm=80.0,
        taper_deg=15.0,
        u_limit_mm=10.0,
        v_limit_mm=10.0,
    )
    sim_lim = simulate_wire_edm_3d(spec_uv_lim)
    assert sim_lim.uv_within_limits is False
    assert sim_lim.valid is False
    assert len(sim_lim.uv_violations) >= 1
    res_lim = generate_wire_edm_4axis(spec_uv_lim)
    assert res_lim.uv_within_limits is False
    assert res_lim.verification_valid is False


# ---------------------------------------------------------------------------
# 4. WAAM / DED Analytical Thermal Interpass Control & 5X Overhang Tilt
# ---------------------------------------------------------------------------
def test_waam_thermal_heat_input_auto_dwell_and_5x_overhang_tilt() -> None:
    spec = WaamThermalOverhangSpec(
        alloy="steel_er70s6",
        layers=8,
        layer_height_mm=2.2,
        bead_width_mm=5.5,
        base_radius_mm=32.0,
        arc_voltage_v=24.0,
        arc_current_a=210.0,
        thermal_efficiency_eta=0.82,
        travel_speed_mm_s=7.0,
        max_interpass_temp_c=190.0,
        base_interlayer_dwell_sec=1.0,
        wall_flare_angle_deg=42.0,
        max_overhang_deg=25.0,
        auto_5x_overhang_tilt=True,
        cnc_dialect="fanuc",
    )
    res = plan_waam_thermal_and_overhang(spec)
    # Exact linear heat input Q = eta * U * I / v
    expected_q = 0.82 * 24.0 * 210.0 / 7.0
    assert res.heat_input_j_mm == pytest.approx(expected_q, rel=1e-3)
    assert res.auto_dwell_layers_count >= 1
    assert res.total_cooling_dwell_sec > spec.base_interlayer_dwell_sec * (spec.layers - 1)
    assert res.interpass_controlled_ok is True
    assert res.max_interpass_after_dwell_c <= spec.max_interpass_temp_c + 1.0
    assert "G04 P" in res.gcode
    assert res.iso_valid is True, f"WAAM 5X G-code ISO errors: {res.iso_errors}"

    # Overhang detection & automatic 5X tilt compensation
    assert res.overhang_layers_detected == spec.layers - 1
    assert res.overhang_layers_compensated == spec.layers - 1
    assert res.max_5x_tilt_applied_deg > 15.0
    assert res.support_free_ok is True

    # Disabling 5X tilt leaves 42 deg overhang uncompensated
    res_no_tilt = plan_waam_thermal_and_overhang(spec.model_copy(update={"auto_5x_overhang_tilt": False}))
    assert res_no_tilt.overhang_layers_detected == spec.layers - 1
    assert res_no_tilt.overhang_layers_compensated == 0
    assert res_no_tilt.support_free_ok is False

    # Robotics WAAM integration emits WAIT SEC in KUKA KRL & tilts wrist poses
    rob = plan_and_post_robotics(
        RoboticsProcessSpec(
            robot_key="kuka_kr60_3",
            process="waam_ded",
            dialect="krl",
            workpiece_size_mm=(120.0, 90.0, 50.0),
            feed_mm_min=420.0,
            interlayer_dwell_sec=1.0,
            waam_layers=6,
            waam_arc_voltage_v=24.0,
            waam_arc_current_a=210.0,
            waam_max_interpass_temp_c=190.0,
            waam_wall_flare_angle_deg=38.0,
            waam_max_overhang_deg=25.0,
            external_axes=ExternalAxesConfig(track_enabled=True, turntable_enabled=True),
        )
    )
    assert rob.post.verification.valid is True
    assert "WAIT SEC" in rob.post.primary_code
    assert rob.process_metrics["auto_dwell_layers_count"] >= 1
    assert rob.process_metrics["overhang_layers_compensated"] >= 1
    assert rob.process_metrics["support_free_ok"] is True


# ---------------------------------------------------------------------------
# 5. End-to-End REST + MCP Roundtrip & 100% REST<->MCP Parity
# ---------------------------------------------------------------------------
def test_milestone58_rest_mcp_roundtrip_and_100pct_parity(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    mcp = OpenCAMMCPServer(svc)

    def _mcp_call(tool_name: str, arguments: dict) -> dict:
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
        )
        assert resp is not None and "error" not in resp, f"MCP tool {tool_name} failed: {resp}"
        return resp["result"]["structuredContent"]

    # Verify 100% REST<->MCP parity after adding 4 new endpoints
    api_routes: set[tuple[str, str]] = set()
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/"):
            continue
        for method in getattr(route, "methods", set()):
            if method in {"GET", "POST", "PUT", "DELETE", "PATCH"}:
                api_routes.add((method, path))
    assert api_routes == set(REST_TO_MCP_MAP.keys())

    # 1) Live Edit REST + MCP
    sample_nc = "%\nO5899\nG90 G17 G54 G40 G49\nT01 M06\nS3500 M03\nG00 X0. Y0. Z10.\nG01 Z-2. F200.\nG01 X40. F600.\nG00 Z10.\nM30\n%\n"
    r1 = client.post("/api/cimco/live-edit", json={"gcode": sample_nc, "cursor_line": 8, "dialect": "fanuc", "run_tri_dexel": False})
    assert r1.status_code == 200
    assert r1.json()["active_line_no"] == 8
    m1 = _mcp_call("cam_cimco_live_edit", {"gcode": sample_nc, "cursor_line": 8, "dialect": "fanuc", "run_tri_dexel": False})
    assert m1["active_line_no"] == 8

    # 2) 3D Surface Comp REST + MCP
    r2 = client.post("/api/cam/surface-comp-3d", json={"dialect": "fanuc", "mode": "3d_spiral", "comp_3d_side": "left"})
    assert r2.status_code == 200
    assert r2.json()["iso_valid"] is True and r2.json()["comp_3d_used"] is True
    m2 = _mcp_call("cam_generate_surface_comp_3d", {"dialect": "sinumerik", "mode": "5axis_flowline"})
    assert m2["iso_valid"] is True and "CUT3DF" in m2["gcode"]

    # 3) Wire EDM 3D Simulation REST + MCP
    r3 = client.post("/api/cam/wire-edm-4axis/simulate-3d", json={"taper_deg": 5.0, "tab_width_mm": 1.2, "cut_tabs": False})
    assert r3.status_code == 200
    assert r3.json()["slug"]["status"] == "held_by_tabs"
    m3 = _mcp_call("cam_simulate_wire_edm_3d", {"spec": {"taper_deg": 5.0, "tab_width_mm": 1.2}, "cut_tabs": True})
    assert m3["slug"]["status"] == "slug_detached"

    # 4) WAAM Thermal + Overhang REST + MCP
    r4 = client.post("/api/robotics/waam-thermal", json={"layers": 6, "wall_flare_angle_deg": 38.0, "max_interpass_temp_c": 200.0})
    assert r4.status_code == 200
    assert r4.json()["iso_valid"] is True and r4.json()["support_free_ok"] is True
    m4 = _mcp_call("cam_robotics_waam_thermal", {"spec": {"layers": 6, "cnc_dialect": "sinumerik", "wall_flare_angle_deg": 35.0}})
    assert m4["iso_valid"] is True and "TRAORI" in m4["gcode"]


def test_5axis_flowline_boundary_normals_and_g93_post_feed_mode() -> None:
    """Regression guard: u=1/v=1 boundary normal must stay smooth (no 85 deg cliff) and G93/G94 must be emitted."""
    def _gentle_dome(u: float, v: float) -> tuple[float, float, float]:
        x = -25.0 + 50.0 * u
        y = -20.0 + 40.0 * v
        z = -2.0 - 4.0 * (1.0 - math.cos(x / 22.0) * math.cos(y / 22.0))
        return (x, y, z)

    op5, _ = generate_flowline_5axis_toolpath(
        _gentle_dome,
        FiveAxisProConfig(u_steps=12, v_passes=4, enable_3d_comp=True, comp_3d_side="right"),
    )
    # Boundary normals at u=1 / v=1 must remain smooth (K > 0.85, tilt B < 25 deg on a gentle dome)
    linear_blocks = [b for b in op5.blocks if b.surface_normal is not None]
    assert len(linear_blocks) >= 40
    for b in linear_blocks:
        assert b.surface_normal is not None and b.surface_normal[2] > 0.85
        assert b.b is not None and abs(b.b) < 25.0

    # Postprocessors must emit G93 on inverse-time feed blocks and restore G94 on rapid / end
    setup5 = SetupToolpath(setup_id="g93_chk", setup_name="5X G93", program_number=5820, operations=[op5])
    for dialect in ("fanuc", "haas", "sinumerik"):
        nc = get_postprocessor(dialect).post_process(setup5, get_machine_profile("haas_umc750_5axis"), wcs_code="G54")
        assert "G93" in nc and "G94" in nc
        iso = verify_iso6983(nc, dialect=dialect)
        assert iso.valid is True, f"G93/G94 ISO errors ({dialect}): {iso.issues}"
        sim = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc, dialect=dialect, run_tri_dexel=False))
        assert sim.valid is True
        assert sim.estimated_time_sec < 120.0  # G93 inverse-time must NOT be misread as slow mm/min

