"""Milestone 59 (OC-M59): Pre-release cross-audit regression & security tests for OpenCAM Studio v0.9.5.

Covers all real defects identified and fixed during the independent v0.9.4..v0.9.5 audit:
1. Interactive G-Code <-> 3D Debugger (`cimco_light.py`, `gcode_simulator.py`, `service.py`, `panels.js`):
   - Enforces DoS size/line/resolution bounds and `allow_inf_nan=False` on live-edit, inspect, diff,
     simulator, and `/api/cam/surface-comp-3d` without HTTP 500 errors.
   - Masks multiline `(...)` and `/* ... */` comments while preserving exact 1-based `line_no` mapping
     so commented-out G-code never executes or corrupts backplot line telemetry.
   - Unifies `G93` inverse-time cycle timing and effective feedrate power calculation between
     `simulate_gcode_kinematic`, `inspect_external_nc`, `live_edit_nc` (including multi-chord `G02`/`G03`
     arcs), and `OperationToolpath.recompute_metrics()`.
2. 3D Surface Compensation (`G41.2`/`G42.2`/`CUT3DF`/`LN` + `G40`), Finite-Difference Normals & `G93`/`G94`:
   - Emits modal `G93` with mandatory non-modal `F` on every cutting block and restores `G94` before
     normal cutting feeds (`feed_mode=None`/`G98`) as well as rapids/tool changes/op end across ALL 8 ISO
     postprocessors (`fanuc`, `haas`, `sinumerik`, `mazak`, `okuma`, `brother`, `syntec`, `baltsystem`),
     while converting `G93` to exact `dist * F_inv` mm/min on Heidenhain Klartext.
   - Catches missing `F` in `G93` (`G93_MISSING_FEED`), zero/missing 3D surface normals across ISO &
     simulator, `eps=0` finite-difference division-by-zero, and supports symmetric `RL`/`RR` `±R_comp`
     3D normal offset on Heidenhain `LN`.
3. 4X Wire EDM 3D (`wire_edm.py`) & WAAM/DED Thermal/Overhang Control (`robotics/waam.py`, `strategies.py`):
   - Rejects `NaN`/`Inf`, zero/negative workpiece thickness (`z_upper_mm <= z_lower_mm`), zero-area contours,
     and negative taper angles that collapse/invert the upper contour; keeps `glue_tabs_count=0` consistent
     with `slug_detached=True` and aligns opposite-winding contours in `vertex_pairs` fallback.
   - Prevents infinite/stagnant `RK2` cooling loops when `ambient_temp_c >= max_interpass_temp_c` (even with
     unbounded `max_dwell_sec=inf`) and validates `overhang_profile_deg` & robotics workpiece dimensions.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from opencam.api.server import create_app
from opencam.cam.mold_3d import (
    Mold3DConfig,
    compute_surface_normal_3d,
    generate_spiral_morph_finish_toolpath,
)
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis, simulate_wire_edm_3d
from opencam.models.cldata import (
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.robotics import (
    RoboticsProcessSpec,
    WaamThermalOverhangSpec,
    plan_waam_thermal_and_overhang,
)
from opencam.robotics.waam import _solve_cooling_dwell_to_target
from opencam.simulation.cimco_light import (
    MAX_LIVE_EDIT_GCODE_LINES,
    CimcoInspectSpec,
    CimcoLiveEditSpec,
    inspect_external_nc,
    live_edit_nc,
)
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic

# =============================================================================
# 1. Interactive G-Code <-> 3D Debugger: DoS, NaN/Inf, Multiline Comments & G93
# =============================================================================


def test_live_edit_dos_limits_and_nan_inf_rejection(tmp_path: Path) -> None:
    # Oversized line count rejected cleanly
    huge_lines_nc = "\n".join(["G01 X1.0 F500.0"] * (MAX_LIVE_EDIT_GCODE_LINES + 50))
    with pytest.raises(ValidationError, match="maximum line count"):
        CimcoLiveEditSpec(gcode=huge_lines_nc)

    # Invalid Tri-Dexel grid resolutions & inverted/NaN stock boxes rejected
    with pytest.raises(ValidationError, match="tri_dexel_resolution"):
        CimcoLiveEditSpec(gcode="G00 X0\nM30\n", tri_dexel_resolution=(0, -4, 16))
    with pytest.raises(ValidationError, match="tri_dexel_resolution"):
        CimcoLiveEditSpec(gcode="G00 X0\nM30\n", tri_dexel_resolution=(512, 512, 512))
    with pytest.raises(ValidationError, match="stock_box"):
        CimcoLiveEditSpec(gcode="G00 X0\nM30\n", stock_box=(20.0, -10.0, 0.0, 10.0, -5.0, 0.0))
    with pytest.raises(ValidationError):
        CimcoLiveEditSpec(gcode="G00 X0\nM30\n", stock_box=(float("nan"), 10.0, 0.0, 10.0, -5.0, 0.0))
    with pytest.raises(ValidationError):
        CimcoLiveEditSpec(gcode="G00 X0\nM30\n", initial_variables={100: float("inf")})

    # REST endpoints return 422 (never 500) on invalid / out-of-range parameters
    client = TestClient(create_app(workspace_dir=tmp_path))
    r_live = client.post("/api/cimco/live-edit", json={"gcode": huge_lines_nc})
    assert r_live.status_code == 422
    r_comp_bad = client.post("/api/cam/surface-comp-3d", json={"tool_diameter_mm": -5.0, "dialect": "fanuc"})
    assert r_comp_bad.status_code == 422
    r_comp_mode = client.post("/api/cam/surface-comp-3d", json={"mode": "unknown_mode", "dialect": "fanuc"})
    assert r_comp_mode.status_code == 422


def test_multiline_comments_preserve_exact_line_no_and_ignore_commented_gcode() -> None:
    nc = """%
O5901
(MULTILINE HEADER COMMENT:
G01 G41 D01 X999.0 Y999.0 F500.0
G00 Z-999.0
END OF HEADER)
G90 G17 G54 G40 G49
T01 M06
S4000 M03
/* C-STYLE MULTILINE BLOCK
G01 X-888.0 Y-888.0 F100.0
*/
G00 X0.0 Y0.0 Z10.0
G01 Z-2.0 F300.0
G01 X30.0 Y0.0 F600.0
G00 Z10.0
M30
%
"""
    # Line 13: G00 X0.0 Y0.0 Z10.0
    # Line 14: G01 Z-2.0 F300.0
    # Line 15: G01 X30.0 Y0.0 F600.0
    ins = inspect_external_nc(CimcoInspectSpec(gcode=nc, dialect="fanuc", run_tri_dexel=False))
    assert ins.valid is True
    assert ins.iso_valid is True, f"Unexpected ISO errors: {ins.iso_errors}"
    assert ins.cutter_comp_used is False
    assert ins.bounds["x_max"] == pytest.approx(30.0, abs=1e-3)
    assert ins.bounds["x_min"] == pytest.approx(0.0, abs=1e-3)
    assert ins.bounds["z_min"] == pytest.approx(-2.0, abs=1e-3)

    live = live_edit_nc(CimcoLiveEditSpec(gcode=nc, cursor_line=15, dialect="fanuc", run_tri_dexel=False))
    assert live.active_line_no == 15
    assert live.active_telemetry is not None
    assert live.active_telemetry["line_no"] == 15
    assert live.active_telemetry["x"] == pytest.approx(30.0, abs=1e-3)


def test_g93_inverse_time_parity_between_simulator_and_cimco_including_arcs() -> None:
    # Linear G93 F30.0 => 60/30 = 2.0s; 180-deg G02 arc R10 in G93 F15.0 => 60/15 = 4.0s total (NOT N_chords * 4.0s!)
    nc_g93 = """%
O5902
G17 G21 G90 G40 G49 G54
T01 M06
S6000 M03
G00 X0.0 Y0.0 Z0.0
G93 G01 X20.0 Y0.0 F30.0
G02 X40.0 Y0.0 R10.0 F15.0
G94 G01 X50.0 Y0.0 F600.0
G00 Z10.0
M30
%
"""
    sim = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_g93, dialect="fanuc", run_tri_dexel=False))
    ins = inspect_external_nc(CimcoInspectSpec(gcode=nc_g93, dialect="fanuc", run_tri_dexel=False))
    assert sim.valid is True and ins.iso_valid is True
    # Expected time: 2.0s (G93 linear) + 4.0s (G93 arc) + 1.0s (10mm @ 600mm/min G94) + 0.04s (10mm rapid) = 7.04s
    assert sim.estimated_time_sec == pytest.approx(7.04, abs=0.1)
    assert ins.estimated_time_sec == pytest.approx(sim.estimated_time_sec, abs=0.05)

    # OperationToolpath.recompute_metrics() must also honor G93 inverse-time feed
    op = OperationToolpath(
        operation_id="op_g93_m",
        operation_name="G93 Metrics",
        operation_kind="mill_5axis_surface",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=0.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=50.0, y=0.0, z=0.0, feed=20.0, feed_mode="G93", live_tool=True),
        ],
    )
    op.recompute_metrics()
    # 3.0s tool-change overhead + ~0.12s initial rapid + 60/20 = 3.0s G93 move => ~6.12s (NOT 50/20*60 = 150s!)
    assert op.estimated_time_sec == pytest.approx(6.12, abs=0.25)


# =============================================================================
# 2. G93/G94 Across All Controllers & 3D Surface Compensation Edge Cases
# =============================================================================


@pytest.mark.parametrize(
    "dialect",
    ["fanuc", "haas", "sinumerik", "mazak", "okuma", "brother", "syntec", "baltsystem"],
)
def test_g93_non_modal_f_and_g94_restore_before_normal_feeds_across_all_controllers(dialect: str) -> None:
    op = OperationToolpath(
        operation_id="op_g93_all",
        operation_name="G93->G94 Transition",
        operation_kind="mill_5axis_surface",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=8000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0, live_tool=True),
            # Two consecutive G93 blocks with identical F=120.0 -> F MUST be emitted on BOTH blocks!
            ToolpathBlock(motion=MotionType.LINEAR, x=5.0, y=0.0, z=-1.0, feed=120.0, feed_mode="G93", live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=-1.0, feed=120.0, feed_mode="G93", live_tool=True),
            # Direct transition to normal cutting block (feed_mode=None) WITHOUT intermediate RAPID -> MUST emit G94!
            ToolpathBlock(motion=MotionType.LINEAR, x=25.0, y=0.0, z=-1.0, feed=900.0, feed_mode=None, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=10.0, live_tool=True),
        ],
    )
    setup = SetupToolpath(setup_id="s_g93", setup_name="G93 Audit", program_number=5910, operations=[op])
    nc = get_postprocessor(dialect).post_process(setup, get_machine_profile("haas_vf2_mill"), wcs_code="G54")

    assert "G93" in nc and "G94" in nc
    g93_lines = [ln for ln in nc.splitlines() if "X5" in ln or "X10" in ln]
    assert len(g93_lines) == 2
    assert all("F120" in ln for ln in g93_lines), f"Missing non-modal F in G93 on {dialect}: {g93_lines}"
    g94_transition = [ln for ln in nc.splitlines() if "X25" in ln]
    assert len(g94_transition) == 1 and "G94" in g94_transition[0] and "F900" in g94_transition[0]

    iso = verify_iso6983(nc, dialect=dialect)
    assert iso.valid is True, f"ISO errors on {dialect}: {iso.issues}"


def test_heidenhain_converts_g93_to_linear_feed_and_iso_catches_missing_g93_f() -> None:
    # Heidenhain Klartext: step 10 mm at G93 F=120 (1/min) => 10 * 120 = F1200 mm/min
    op_hh = OperationToolpath(
        operation_id="op_hh_g93",
        operation_name="HH G93 Conv",
        operation_kind="mill_5axis_surface",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=8000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=0.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=0.0, feed=120.0, feed_mode="G93", live_tool=True),
        ],
    )
    nc_hh = get_postprocessor("heidenhain").post_process(
        SetupToolpath(setup_id="hh", setup_name="HH", program_number=5911, operations=[op_hh]),
        get_machine_profile("haas_vf2_mill"),
    )
    assert "F1200" in nc_hh
    assert verify_iso6983(nc_hh, dialect="heidenhain").valid is True

    # Missing F on second G93 cutting block MUST be flagged by both ISO verifier and simulator
    bad_g93 = "%\nO5912\nG17 G21 G90 G40 G49 G54\nT01 M06\nS5000 M03\nG00 X0 Y0 Z5\nG93 G01 X10 F100.0\nG01 X20\nG94 G00 Z10\nM30\n%\n"
    iso_bad = verify_iso6983(bad_g93, dialect="fanuc")
    assert iso_bad.valid is False
    assert any(i.code == "G93_MISSING_FEED" for i in iso_bad.issues)
    sim_bad = simulate_gcode_kinematic(GCodeSimSpec(gcode=bad_g93, dialect="fanuc", run_tri_dexel=False))
    assert sim_bad.valid is False


def test_zero_and_degenerate_3d_normals_and_heidenhain_ln_rl_rr_sign() -> None:
    # eps=0.0 must never divide by zero
    assert compute_surface_normal_3d(lambda x, y: -0.1 * x, 2.0, 3.0, eps=0.0)[2] > 0.99

    # Postprocessors reject explicit zero-length surface_normal (0, 0, 0) on 3D comp blocks
    bad_op = OperationToolpath(
        operation_id="bad_n",
        operation_name="Zero Normal",
        operation_kind="mill_3d_finish",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=6000, live_tool=True),
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=10.0,
                y=0.0,
                z=-2.0,
                surface_normal=(0.0, 0.0, 0.0),
                comp_3d_mode="left",
                feed=800.0,
                live_tool=True,
            ),
        ],
    )
    bad_setup = SetupToolpath(setup_id="bn", setup_name="BN", program_number=5913, operations=[bad_op])
    mach = get_machine_profile("haas_vf2_mill")
    for dialect in ("fanuc", "haas", "sinumerik", "heidenhain"):
        with pytest.raises(ValueError, match="surface_normal"):
            get_postprocessor(dialect).post_process(bad_setup, mach)

    # Hand-edited G41.2 without I/J/K and zero normals on Fanuc/Sinumerik/Heidenhain caught by ISO & Sim
    no_ijk = "%\nO5914\nG17 G21 G90 G40 G49 G54\nT01 M06\nS6000 M03\nG00 X0 Y0 Z10\nG01 G41.2 X10 Y0 Z-2 D01 F600\nG01 G40 Z5\nM30\n%\n"
    assert verify_iso6983(no_ijk, dialect="fanuc").valid is False
    assert simulate_gcode_kinematic(GCodeSimSpec(gcode=no_ijk, dialect="fanuc", run_tri_dexel=False)).valid is False

    hh_zero = "BEGIN PGM ZN MM\nTOOL CALL 1 Z S6000\nL X+0 Y+0 Z+10 R0 FMAX M3\nLN X+10 Y+0 Z-2 NX+0 NY+0 NZ+0 RL F600\nL Z+10 R0 FMAX\nM30\nEND PGM ZN MM\n"
    assert verify_iso6983(hh_zero, dialect="heidenhain").valid is False
    assert simulate_gcode_kinematic(GCodeSimSpec(gcode=hh_zero, dialect="heidenhain", run_tri_dexel=False)).valid is False

    # Heidenhain LN left (RL) vs right (RR) produces opposite +/-R_comp shifts along surface normal
    cfg_l = Mold3DConfig(x_min=-10, x_max=10, y_min=-10, y_max=10, enable_3d_comp=True, comp_3d_side="left")
    cfg_r = cfg_l.model_copy(update={"comp_3d_side": "right"})
    op_l = generate_spiral_morph_finish_toolpath(lambda x, y: -3.0, cfg_l, turns=1, points_per_turn=8)
    op_r = generate_spiral_morph_finish_toolpath(lambda x, y: -3.0, cfg_r, turns=1, points_per_turn=8)
    nc_l = get_postprocessor("heidenhain").post_process(
        SetupToolpath(setup_id="hl", setup_name="HL", program_number=5915, operations=[op_l]), mach
    )
    nc_r = get_postprocessor("heidenhain").post_process(
        SetupToolpath(setup_id="hr", setup_name="HR", program_number=5916, operations=[op_r]), mach
    )
    sim_l = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_l, dialect="heidenhain", comp_3d_radius_mm=3.0, run_tri_dexel=False))
    sim_r = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_r, dialect="heidenhain", comp_3d_radius_mm=3.0, run_tri_dexel=False))
    fl = [f for f in sim_l.frames if f.comp_3d_active][0]
    fr = [f for f in sim_r.frames if f.comp_3d_active][0]
    assert fl.z == pytest.approx(0.0, abs=0.02)   # -3.0 + 3.0
    assert fr.z == pytest.approx(-6.0, abs=0.02)  # -3.0 - 3.0


# =============================================================================
# 3. Wire EDM 3D & WAAM/DED Thermal RK2 / Overhang Validation Guards
# =============================================================================


def test_wire_edm_validation_inverted_thickness_collapsed_taper_and_tabs() -> None:
    # NaN / Inf rejected
    with pytest.raises(ValidationError):
        WireEdm4AxisSpec(z_lower_mm=float("nan"))
    # Inverted or zero thickness rejected
    with pytest.raises(ValidationError, match="thickness"):
        WireEdm4AxisSpec(z_lower_mm=40.0, z_upper_mm=20.0)
    with pytest.raises(ValidationError, match="thickness"):
        WireEdm4AxisSpec(z_lower_mm=25.0, z_upper_mm=25.0)
    # Collinear zero-area contour rejected
    with pytest.raises(ValidationError, match="degenerate"):
        WireEdm4AxisSpec(lower_contour=[(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])

    # Steep inward negative taper collapsing small 8x8 mm contour over 30 mm height rejected
    spec_collapse = WireEdm4AxisSpec(
        lower_contour=[(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)],
        z_lower_mm=0.0,
        z_upper_mm=30.0,
        taper_deg=-20.0,
    )
    with pytest.raises(ValueError, match="collapses"):
        simulate_wire_edm_3d(spec_collapse)

    # glue_tabs_count=0 with non-zero tab_width_mm must detach slug consistently
    spec_zero_tabs = WireEdm4AxisSpec(tab_width_mm=1.5, glue_tabs_count=0)
    res4 = generate_wire_edm_4axis(spec_zero_tabs)
    sim3 = simulate_wire_edm_3d(spec_zero_tabs, cut_tabs=False)
    assert res4.tab_inserted is False
    assert res4.tab_width_mm == 0.0
    assert res4.slug_detached is True and sim3.slug.slug_detached is True

    # Opposite CW upper contour in vertex_pairs fallback aligns cleanly without twisting volume
    spec_cw_up = WireEdm4AxisSpec(
        lower_contour=[(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)],
        upper_contour=[(-10.0, -10.0), (-10.0, 10.0), (10.0, 10.0), (10.0, -10.0)],
        sync_mode="vertex_pairs",
        z_lower_mm=0.0,
        z_upper_mm=20.0,
    )
    sim_cw = simulate_wire_edm_3d(spec_cw_up)
    assert sim_cw.slug.volume_mm3 == pytest.approx(20.0 * 20.0 * 20.0, rel=0.02)


def test_waam_rk2_cooling_terminates_instantly_when_ambient_ge_max_interpass_and_validates_inputs() -> None:
    # NaN / out-of-range overhang_profile_deg and negative robotics workpiece dimensions rejected
    with pytest.raises(ValidationError):
        WaamThermalOverhangSpec(arc_current_a=float("nan"))
    with pytest.raises(ValidationError, match="overhang_profile_deg"):
        WaamThermalOverhangSpec(overhang_profile_deg=[10.0, -5.0, 20.0])
    with pytest.raises(ValidationError, match="overhang_profile_deg"):
        WaamThermalOverhangSpec(overhang_profile_deg=[10.0, float("inf")])
    with pytest.raises(ValidationError, match="workpiece_size_mm"):
        RoboticsProcessSpec(process="waam_ded", workpiece_size_mm=(-100.0, 80.0, 40.0))

    # Direct RK2 solver call with T_ambient (75C) >= target_c (60C) and max_dwell_sec = +inf MUST NOT hang!
    t0 = time.perf_counter()
    dwell_inf, t_fin = _solve_cooling_dwell_to_target(
        320.0,
        60.0,
        float("inf"),
        t_amb_c=75.0,
        t_sub_c=75.0,
        c_eff_j_k=40.0,
        area_surf_m2=0.02,
        area_base_m2=0.002,
        wall_height_m=0.02,
        emissivity=0.45,
        h_conv=25.0,
        k_cond=42.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0
    assert t_fin >= 75.0 - 1e-3
    assert dwell_inf < 3600.0

    # Full WAAM plan when ambient_temp_c (75C) >= max_interpass_temp_c (60C) finishes fast & flags uncontrolled
    t1 = time.perf_counter()
    res_hot_amb = plan_waam_thermal_and_overhang(
        WaamThermalOverhangSpec(
            layers=5,
            ambient_temp_c=75.0,
            preheat_temp_c=75.0,
            max_interpass_temp_c=60.0,
            max_cooling_dwell_sec=900.0,
        )
    )
    assert (time.perf_counter() - t1) * 1000.0 < 250.0
    assert res_hot_amb.interpass_controlled_ok is False
    assert res_hot_amb.iso_valid is True
