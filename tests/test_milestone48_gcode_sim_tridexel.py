"""Milestone 48 (PR 1) tests: G-code-driven 9-controller kinematic simulator,
Fanuc Macro B interpreter, and Rust 5X Tri-Dexel IPW with ±0.005 mm deviation mapping.
"""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.mcp.server import OpenCAMMCPServer
from opencam.simulation import (
    SUPPORTED_SIM_DIALECTS,
    GCodeSimSpec,
    expand_macro_b,
    simulate_gcode_kinematic,
)


class TestFanucMacroBInterpreter:
    """Verify safe Fanuc Macro B expression evaluator, control flow, and G65 macro calls."""

    def test_while_loop_and_math_functions(self) -> None:
        nc = """
O1001
#100 = 0
#101 = 20.0
#102 = 4
G90 G17 G54
WHILE [#100 LT #102] DO1
  #110 = [#101 * COS[#100 * 90.0]]
  #111 = [#101 * SIN[#100 * 90.0]]
  G00 X#110 Y#111 Z5.0
  G01 Z-4.0 F250.0
  G00 Z5.0
  #100 = [#100 + 1]
END1
#500 = SQRT[9.0 + 16.0]
M30
"""
        exp = expand_macro_b(nc)
        assert exp.valid, exp.errors
        assert exp.loop_iterations == 4
        assert exp.variables["#100"] == pytest.approx(4.0)
        assert exp.variables["#500"] == pytest.approx(5.0)
        assert sum(1 for ln in exp.expanded_lines if "G01 Z-4.0" in ln) == 4

        sim = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc, dialect="fanuc", run_tri_dexel=False)
        )
        assert sim.valid, sim.issues
        assert sim.macro_b_used
        assert sim.loop_iterations == 4
        assert sim.final_variables["#500"] == pytest.approx(5.0)
        assert sim.bounds["x_max"] == pytest.approx(20.0, abs=0.05)
        assert sim.bounds["x_min"] == pytest.approx(-20.0, abs=0.05)
        assert sim.bounds["y_max"] == pytest.approx(20.0, abs=0.05)
        assert sim.bounds["y_min"] == pytest.approx(-20.0, abs=0.05)

    def test_if_goto_then_and_g65_parametric_macro(self) -> None:
        nc = """
O2000
#100 = 1
IF [#100 EQ 1] THEN #105 = 12.5
IF [#100 GT 0] GOTO 30
G01 X999.0 F100.0
N30
G65 P9010 X10.0 Y15.0 Z-6.0 R2.0 F300.0
G65 P9010 X30.0 Y15.0 Z-8.0 R2.0 F300.0
M30

O9010 (DRILL MACRO)
G00 X#24 Y#25
G00 Z#18
G01 Z#26 F#9
G00 Z10.0
M99
"""
        exp = expand_macro_b(nc)
        assert exp.valid, exp.errors
        assert exp.variables["#105"] == pytest.approx(12.5)
        assert exp.macro_calls == 2
        assert not any("999.0" in ln for ln in exp.expanded_lines)
        assert any("Z-6" in ln for ln in exp.expanded_lines)
        assert any("Z-8" in ln for ln in exp.expanded_lines)

    def test_infinite_loop_guard(self) -> None:
        nc = """
#100 = 1
WHILE [#100 EQ 1] DO1
  G01 X1.0 F100
END1
"""
        exp = expand_macro_b(nc, max_expanded_blocks=120)
        assert not exp.valid
        assert len(exp.errors) >= 1


class TestNineControllerKinematicSim:
    """Verify kinematic G-code simulation across all 9 supported CNC controllers."""

    @pytest.mark.parametrize("dialect", sorted(SUPPORTED_SIM_DIALECTS))
    def test_all_9_controllers_smoke_and_kinematics(self, dialect: str) -> None:
        if dialect == "heidenhain":
            nc = """
BEGIN PGM M48_TEST MM
TOOL CALL 1 Z S4000
L Z+25 R0 FMAX
L X+10 Y+10 R0 FMAX
CYCL DEF 200 DRILLING ~
  Q200=+2 ;SET-UP CLEARANCE ~
  Q201=-10 ;DEPTH ~
  Q206=250 ;FEED RATE
CYCL CALL
PLANE SPATIAL SPA+30 SPB+0 SPC+0 TURN FMAX
L X+20 Y+10 Z+5 R0 F600
PLANE RESET STAY
M30
END PGM M48_TEST MM
"""
        elif dialect == "sinumerik":
            nc = """
G54 G90 G17
T1 D1 M06
S3500 M03
TRAORI
G00 X0 Y0 Z30 A15 B0
CYCLE800(1,"TABLE",0,57,0,0,0,20,0,0,0,0,0,-1)
G01 X20 Y15 Z-2 F450
CYCLE81(10,0,2,-12,0)
CYCLE800()
TRAFOOF
M30
"""
        elif dialect == "baltsystem":
            nc = """
%
O0480
G90 G17 G54 G40 G49 G80
T1.1 M06
S2800 M03
G00 X10.0 Y10.0 Z20.0
G81 X10.0 Y10.0 Z-10.0 R2.0 F200.0
G80
G41 D1 G01 X20.0 Y10.0 F400.0
G01 X40.0 Y10.0
G01 X40.0 Y30.0
G40 G01 X20.0 Y30.0
M30
%
"""
        else:
            nc = """
%
O0481
G90 G17 G54 G40 G49 G80
T01 M06
S4200 M03
G43.4 H01
G00 X10.0 Y10.0 Z25.0 A0.0 C0.0
G01 X10.0 Y10.0 Z-2.0 A20.0 C45.0 F500.0
G01 X35.0 Y10.0 Z-2.0 A20.0 C45.0 F500.0
G01 X35.0 Y10.0 Z2.0 A20.0 C45.0 F500.0
G00 Z25.0
G49
G00 A0.0 C0.0
G81 X20.0 Y20.0 Z-12.0 R2.0 F220.0
G80
M30
%
"""
        res = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=nc,
                dialect=dialect,
                tool_diameter_mm=8.0,
                run_tri_dexel=True,
                tri_dexel_resolution=(24, 24, 18),
            )
        )
        assert res.valid, f"dialect={dialect} failed: {res.issues}"
        assert res.dialect == dialect
        assert res.frame_count >= 3
        assert res.cutting_moves >= 1
        assert res.estimated_time_sec > 0.0

    def test_cutter_comp_g41_g42_offsets_contour_and_catches_unclosed(self) -> None:
        nc_valid = """
O3001
G90 G17 G54
G00 X0.0 Y0.0 Z10.0
G01 Z-2.0 F200.0
G41 D1 G01 X10.0 Y0.0 F400.0
G01 X50.0 Y0.0
G01 X50.0 Y40.0
G40 G01 X10.0 Y40.0
M30
"""
        res = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc_valid, dialect="fanuc", tool_diameter_mm=10.0, run_tri_dexel=False)
        )
        assert res.valid, res.issues
        assert res.cutter_comp_used
        assert res.cutter_comp_balanced
        # Left offset along +X move (X10->X50 at Y=0) -> +Y move (X50, Y0->Y40) forms an inner 90° corner
        # where exact G41 miter intersection places tool center (R=5mm) at (X=45.0, Y=+5.0) without wall gouging
        comp_frames = [
            f for f in res.frames if f.comp_mode == "G41" and abs(f.x - 45.0) < 0.1 and abs(f.y - 5.0) < 0.1
        ]
        assert len(comp_frames) >= 1

        # Unclosed G41 at M30 must set cutter_comp_balanced=False
        nc_unclosed = """
O3002
G90 G17 G54
G41 D1 G01 X20.0 Y0.0 F300.0
G01 X40.0 Y0.0
M30
"""
        res_u = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc_unclosed, dialect="fanuc", tool_diameter_mm=10.0, run_tri_dexel=False)
        )
        assert res_u.cutter_comp_used is True
        assert res_u.cutter_comp_balanced is False

    def test_m98_m99_subprogram_and_rtcp_tilted_plane(self) -> None:
        nc = """
O4000
G90 G17 G54
M98 P4100 L3
G43.4 H1
G00 X0.0 Y0.0 Z30.0 A30.0 C0.0
G01 X25.0 Y0.0 Z5.0 A30.0 C90.0 F500.0
G49
M30

O4100
G91 G01 X10.0 F400.0
G90
M99
"""
        res = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc, dialect="fanuc", run_tri_dexel=False)
        )
        assert res.valid, res.issues
        assert res.subprogram_calls == 3
        assert len(res.rtcp_modes_detected) >= 1
        rtcp_frames = [f for f in res.frames if f.rtcp_active]
        assert len(rtcp_frames) >= 2
        tilted = [f for f in res.frames if abs(f.tool_axis[2] - 1.0) > 0.05]
        assert len(tilted) >= 1
        assert abs(tilted[0].tool_axis[2] - math.cos(math.radians(30.0))) < 0.02

    def test_m128_tcpm_and_cycle84_tapping_in_heidenhain_and_sinumerik(self) -> None:
        nc_hh = """
BEGIN PGM TCPM_TEST MM
M128
L X+0 Y+0 Z+20 A+25 C+0 R0 FMAX
L X+25 Y+0 Z+0 A+25 C+45 R0 F500
M129
M30
END PGM TCPM_TEST MM
"""
        res_hh = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc_hh, dialect="heidenhain", run_tri_dexel=False)
        )
        assert res_hh.valid, res_hh.issues
        assert any("M128" in m for m in res_hh.rtcp_modes_detected)

        nc_siem = """
G54 G90 G17
G00 X15 Y15 Z20
CYCLE84(10,0,2,-15,0,0,3,0,1.5)
M30
"""
        res_siem = simulate_gcode_kinematic(
            GCodeSimSpec(gcode=nc_siem, dialect="sinumerik", run_tri_dexel=False)
        )
        assert res_siem.valid, res_siem.issues
        assert any("CYCLE84" in c for c in res_siem.canned_cycles_detected)


class TestRustTriDexelStock5Axis:
    """Direct Rust PyO3 TriDexelStock & integrated G-code 5X undercut/±0.005mm deviation tests."""

    def test_rust_tridexel_side_undercut_and_deviation_0005mm(self) -> None:
        import opencam_sim as rs

        stock = rs.TriDexelStock(0.0, 40.0, 0.0, 40.0, 0.0, 40.0, 32, 32, 32)
        stock.apply_5axis_sweep(
            [-1.0, 20.0, 20.0],
            [14.0, 20.0, 20.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            4.0,
            25.0,
            False,
            False,
            "op_5x_undercut",
            1,
        )
        summary = json.loads(stock.summary_json())
        assert summary["removal_percent"] > 1.0
        assert summary["undercut_rays_count"] > 10
        assert summary["collision_count"] == 0

        verts = [35.0, 35.0, 40.0, 40.0, 35.0, 35.0]
        norms = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        dev = json.loads(stock.evaluate_deviation_json(verts, norms, 0.005))
        assert dev["tolerance_mm"] == pytest.approx(0.005)
        assert dev["vertex_count"] == 2
        assert dev["in_tolerance_count"] == 2
        assert dev["gouge_count"] == 0
        assert len(dev["vertex_colors"]) == 6

        stock.apply_5axis_sweep(
            [30.0, 30.0, 45.0],
            [30.0, 30.0, 10.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            4.0,
            25.0,
            False,
            True,
            "op_crash",
            2,
        )
        cols = json.loads(stock.collisions_json())
        assert len(cols) >= 1
        assert cols[0]["code"] == "RAPID_IN_STOCK"

    def test_gcode_sim_with_tridexel_ipw_and_deviation(self) -> None:
        nc = """
%
O5050
G90 G17 G54
G00 X0.0 Y20.0 Z45.0
G01 X0.0 Y20.0 Z36.0 F400.0
G01 X40.0 Y20.0 Z36.0 F600.0
G00 Z50.0
M30
%
"""
        res = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=nc,
                dialect="fanuc",
                tool_diameter_mm=12.0,
                run_tri_dexel=True,
                stock_box=(0.0, 40.0, 0.0, 40.0, 0.0, 40.0),
                tri_dexel_resolution=(28, 28, 24),
                target_vertices=[20.0, 20.0, 36.0, 20.0, 5.0, 40.0],
                target_normals=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                deviation_tolerance_mm=0.005,
            )
        )
        assert res.valid, res.issues
        assert res.tri_dexel_used
        assert res.tri_dexel_summary is not None
        assert res.tri_dexel_summary["removal_percent"] > 2.0
        assert res.deviation_map is not None
        assert res.deviation_map["tolerance_mm"] == pytest.approx(0.005)
        assert res.deviation_map["gouge_count"] == 0


class TestRestAndMcpParityPR1:
    """Verify REST API and MCP tools for Macro B expansion and G-code kinematic simulation."""

    def test_rest_and_mcp_endpoints(self, tmp_path) -> None:
        app = create_app(workspace_dir=tmp_path)
        client = TestClient(app)

        nc = "#100 = 15.0\nG90 G17 G54\nG00 X0 Y0 Z10\nG01 X#100 Y5.0 Z-2.0 F400\nM30"
        r1 = client.post("/api/gcode/macro-expand", json={"gcode": nc})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["valid"] is True
        assert d1["variables"]["#100"] == pytest.approx(15.0)

        r2 = client.post(
            "/api/gcode/simulate",
            json={
                "gcode": nc,
                "dialect": "fanuc",
                "run_tri_dexel": True,
                "tri_dexel_resolution": [20, 20, 16],
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["valid"] is True
        assert d2["tri_dexel_used"] is True
        assert d2["frame_count"] >= 2

        mcp = OpenCAMMCPServer()
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 48,
                "method": "tools/call",
                "params": {
                    "name": "cam_simulate_gcode",
                    "arguments": {
                        "gcode": nc,
                        "dialect": "fanuc",
                        "run_tri_dexel": True,
                        "tri_dexel_resolution": [20, 20, 16],
                    },
                },
            }
        )
        assert resp is not None and "result" in resp
        assert resp["result"]["isError"] is False
