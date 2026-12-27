"""Milestone 2 verification tests: trapezoidal axis dynamics and <=1% CNC cycle-time accuracy."""

from __future__ import annotations

import math

import pytest

from opencam.models.cldata import (
    CycleDrillData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile
from opencam.simulation import (
    AxisKinematicsConfig,
    backplot_gcode,
    default_dynamics_for_machine,
    estimate_cldata_cycle_time,
    estimate_gcode_cycle_time,
    trapezoidal_move_time_s,
)


def _rel_err_pct(actual: float, expected: float) -> float:
    return 100.0 * abs(actual - expected) / max(abs(expected), 1e-9)


def test_trapezoidal_and_triangular_profiles_exact() -> None:
    # Full trapezoid: v=100 mm/s, a=1000 mm/s^2 => d_acc = 5, d_dec = 5, cruise = 90 => t = 0.1 + 0.9 + 0.1 = 1.1 s
    t_trap = trapezoidal_move_time_s(100.0, v_max=100.0, accel=1000.0)
    assert math.isclose(t_trap, 1.1, rel_tol=1e-9)

    # Triangle (short move): d=4 mm, v_max=100, a=1000 => v_peak = sqrt(4000) => t = 2 * sqrt(4000)/1000
    t_tri = trapezoidal_move_time_s(4.0, v_max=100.0, accel=1000.0)
    assert math.isclose(t_tri, 2.0 * math.sqrt(4000.0) / 1000.0, rel_tol=1e-9)

    # Non-zero start/end cruise: v_start=v_end=v_max => pure constant velocity
    t_cruise = trapezoidal_move_time_s(50.0, v_max=50.0, accel=500.0, v_start=50.0, v_end=50.0)
    assert math.isclose(t_cruise, 1.0, rel_tol=1e-9)

    # Zero distance
    assert trapezoidal_move_time_s(0.0, 100.0, 1000.0) == 0.0


def test_reference_milling_gcode_within_1pct() -> None:
    """Verify G00 dogleg, G01 trapezoidal cut, G02 arc, M06, spindle ramp, and G04 dwell."""
    dyn = AxisKinematicsConfig(
        rapid_rate_x_mm_min=30000.0,  # 500 mm/s
        rapid_rate_y_mm_min=30000.0,  # 500 mm/s
        rapid_rate_z_mm_min=24000.0,  # 400 mm/s
        accel_x_mm_s2=2500.0,
        accel_y_mm_s2=2500.0,
        accel_z_mm_s2=2000.0,
        rapid_mode="dogleg",
        corner_blend_mode="exact_stop",
        tool_change_time_sec=4.0,
        spindle_accel_rpm_per_s=2000.0,
    )
    gcode = "\n".join(
        [
            "%",
            "O1001",
            "G17 G90 G94",
            "T1 M06",
            "S4000 M03",
            "G00 X0.0 Y0.0 Z20.0",
            "G00 X200.0 Y100.0",
            "G00 Z0.0",
            "G01 X300.0 F6000",  # 100 mm at 100 mm/s, a=2500 => 1.04 s
            "G02 X350.0 Y150.0 R50.0 F6000",  # quarter circle arc: pi*50/2 = 78.5398 mm
            "G04 P1500",  # 1.5 s dwell (Fanuc ms)
            "M05",
            "M30",
            "%",
        ]
    )
    bd = estimate_gcode_cycle_time(gcode, dynamics=dyn, dialect="fanuc")

    # Analytical expected values
    exp_tc = 4.0
    exp_spindle_up = 4000.0 / 2000.0  # 2.0 s
    exp_spindle_down = 4000.0 / 2000.0  # 2.0 s
    exp_spindle = exp_spindle_up + exp_spindle_down
    exp_rap_xy = max(
        trapezoidal_move_time_s(200.0, 500.0, 2500.0),
        trapezoidal_move_time_s(100.0, 500.0, 2500.0),
    )
    exp_rap_z = trapezoidal_move_time_s(20.0, 400.0, 2000.0)
    exp_rapid = exp_rap_xy + exp_rap_z
    exp_cut_lin = trapezoidal_move_time_s(100.0, 100.0, 2500.0)
    arc_len = 0.5 * math.pi * 50.0
    exp_cut_arc = trapezoidal_move_time_s(arc_len, 100.0, 2500.0)
    exp_cut = exp_cut_lin + exp_cut_arc
    exp_dwell = 1.5
    exp_total = exp_tc + exp_spindle + exp_rapid + exp_cut + exp_dwell

    assert bd.tool_change_count == 1
    assert bd.dwell_count == 1
    assert _rel_err_pct(bd.tool_change_time_sec, exp_tc) < 0.05
    assert _rel_err_pct(bd.spindle_time_sec, exp_spindle) < 0.05
    assert _rel_err_pct(bd.rapid_time_sec, exp_rapid) < 0.1
    assert _rel_err_pct(bd.cutting_time_sec, exp_cut) < 0.1
    assert _rel_err_pct(bd.dwell_time_sec, exp_dwell) < 0.05
    assert _rel_err_pct(bd.total_time_sec, exp_total) < 0.1


def test_look_ahead_vs_exact_stop_collinear_segments() -> None:
    """Collinear G01 chain with look-ahead must match a single continuous move (<<1% error)."""
    base = dict(
        accel_x_mm_s2=2000.0,
        accel_y_mm_s2=2000.0,
        accel_z_mm_s2=2000.0,
        tool_change_time_sec=0.0,
        spindle_accel_rpm_per_s=10000.0,
    )
    lines = ["G17 G90 G94", "G00 X0 Y0 Z0"]
    for i in range(1, 21):
        lines.append(f"G01 X{i * 5.0:.1f} F6000")  # 20 x 5 mm = 100 mm at 100 mm/s
    gcode = "\n".join(lines)

    bd_la = estimate_gcode_cycle_time(
        gcode, dynamics=AxisKinematicsConfig(**base, corner_blend_mode="look_ahead")
    )
    bd_es = estimate_gcode_cycle_time(
        gcode, dynamics=AxisKinematicsConfig(**base, corner_blend_mode="exact_stop")
    )
    exp_continuous = trapezoidal_move_time_s(100.0, 100.0, 2000.0)  # 1.05 s
    assert _rel_err_pct(bd_la.cutting_time_sec, exp_continuous) < 0.1
    assert bd_es.cutting_time_sec > bd_la.cutting_time_sec * 1.3


def test_dwell_formats_across_dialects() -> None:
    dyn = AxisKinematicsConfig(tool_change_time_sec=0.0, spindle_accel_rpm_per_s=100000.0)
    # Fanuc P1250 = 1.25s, X0.75 = 0.75s
    bd_fanuc = estimate_gcode_cycle_time("G04 P1250\nG04 X0.75\n", dynamics=dyn, dialect="fanuc")
    assert math.isclose(bd_fanuc.dwell_time_sec, 2.0, abs_tol=1e-3)
    assert bd_fanuc.dwell_count == 2

    # Sinumerik / NC-210 F1.5 = 1.5s, S30 at 600 RPM = 3.0s
    bd_sin = estimate_gcode_cycle_time(
        "S600 M03\nG04 F1.5\nG04 S30\n", dynamics=dyn, dialect="sinumerik"
    )
    assert math.isclose(bd_sin.dwell_time_sec, 4.5, abs_tol=1e-2)
    assert bd_sin.dwell_count == 2


def test_css_g96_and_turret_index_and_reversal() -> None:
    dyn = AxisKinematicsConfig(
        rapid_rate_x_mm_min=20000.0,
        rapid_rate_z_mm_min=24000.0,
        accel_x_mm_s2=2500.0,
        accel_z_mm_s2=3000.0,
        tool_change_time_sec=2.0,
        turret_index_per_station_sec=0.5,
        turret_positions=12,
        spindle_accel_rpm_per_s=1000.0,
    )
    gcode = "\n".join(
        [
            "G18 G90 G99",
            "G50 S3000",
            "T0101",
            "G96 S180 M03",
            "G00 X100.0 Z2.0",
            "G01 Z-48.0 F0.25",
            "T0505",  # +4 stations -> 2.0 + 4*0.5 = 4.0 s
            "G97 S1000 M04",  # spindle reversal
            "G01 X50.0 F0.2",
            "M05",
            "M30",
        ]
    )
    bd = estimate_gcode_cycle_time(gcode, dynamics=dyn, dialect="fanuc")
    assert bd.tool_change_count == 2
    # First TC: 2.0s; second TC (T01 -> T05, 4 steps): 4.0s => 6.0s
    assert math.isclose(bd.tool_change_time_sec, 6.0, abs_tol=1e-2)
    # Turning length: 50 mm at Z + 25 mm radial (X100 -> X50 diameter = 25 mm radius)
    assert math.isclose(bd.cutting_length_mm, 75.0, abs_tol=0.05)
    assert bd.spindle_time_sec > 1.5
    assert bd.total_time_sec > bd.cutting_time_sec + bd.tool_change_time_sec


def test_canned_cycles_drill_and_tap() -> None:
    dyn = AxisKinematicsConfig(
        rapid_rate_z_mm_min=24000.0,
        accel_z_mm_s2=3000.0,
        tool_change_time_sec=0.0,
        spindle_accel_rpm_per_s=2000.0,
    )
    gcode_peck = "G17 G90 G94\nS1000 M03\nG00 X0 Y0 Z10\nG83 X10 Y20 Z-20 R2 Q5 F300\n"
    gcode_simple = "G17 G90 G94\nS1000 M03\nG00 X0 Y0 Z10\nG81 X10 Y20 Z-20 R2 F300\n"
    bd_peck = estimate_gcode_cycle_time(gcode_peck, dynamics=dyn)
    bd_simple = estimate_gcode_cycle_time(gcode_simple, dynamics=dyn)
    assert bd_peck.total_time_sec > bd_simple.total_time_sec
    assert bd_peck.cutting_length_mm > bd_simple.cutting_length_mm

    gcode_tap = "G17 G90 G95\nS500 M03\nG00 X0 Y0 Z10\nG84 X0 Y0 Z-15 R2 F1.5\n"
    bd_tap = estimate_gcode_cycle_time(gcode_tap, dynamics=dyn)
    assert bd_tap.cutting_length_mm == pytest.approx(34.0, abs=0.1)
    assert bd_tap.spindle_time_sec >= 0.5  # reversal M03->M04 included


def test_cldata_matches_gcode_within_1pct_and_backplot_integration() -> None:
    mach = get_machine_profile("haas_vf2_mill")
    dyn = default_dynamics_for_machine(mach)
    op = OperationToolpath(
        operation_id="op1",
        operation_name="01 Contour",
        operation_kind="mill_contour",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4000, spindle_dir="M03"),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=0.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=120.0, y=0.0, z=0.0, feed=1200.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.LINEAR, x=120.0, y=80.0, z=0.0, feed=1200.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=80.0, z=0.0, feed=1200.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=0.0, feed=1200.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.DRILL_CYCLE, x=60.0, y=40.0, drill_cycle=CycleDrillData(z_bottom=-10.0, r_plane=2.0, peck_q=5.0, feed=400.0)),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.STOP, spindle_speed=0, spindle_dir="M05"),
        ],
    )
    stp = SetupToolpath(setup_id="s1", setup_name="Setup 1", operations=[op])
    ct_cl = estimate_cldata_cycle_time(stp, machine=mach, dynamics=dyn)

    gcode = "\n".join(
        [
            "G17 G90 G94",
            "T1 M06",
            "S4000 M03",
            "G00 X0.0 Y0.0 Z20.0",
            "G00 Z0.0",
            "G01 X120.0 F1200",
            "G01 Y80.0 F1200",
            "G01 X0.0 F1200",
            "G01 Y0.0 F1200",
            "G83 X60.0 Y40.0 Z-10.0 R2.0 Q5.0 F400",
            "M05",
            "M30",
        ]
    )
    ct_gc = estimate_gcode_cycle_time(gcode, machine=mach, dynamics=dyn, dialect="fanuc")
    assert _rel_err_pct(ct_cl.cutting_time_sec, ct_gc.cutting_time_sec) < 0.5
    assert _rel_err_pct(ct_cl.tool_change_time_sec, ct_gc.tool_change_time_sec) < 0.1

    bp = backplot_gcode(gcode, dialect="fanuc", machine=mach)
    assert bp.cycle_time is not None
    assert bp.estimated_time_sec > 0.0
    assert _rel_err_pct(bp.estimated_time_sec, ct_gc.total_time_sec) < 0.1

    # MachineProfile.get_motion_dynamics() supports overrides
    custom = mach.model_copy(deep=True)
    custom.motion_dynamics = {"tool_change_time_sec": 7.5}
    assert math.isclose(custom.get_motion_dynamics().tool_change_time_sec, 7.5)
