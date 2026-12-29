"""Milestone 40 tests for S-curve jerk / Look-Ahead cycle time, GOST 24705 threads, and G41/G42 audit."""
from __future__ import annotations

import math

import pytest

from opencam.cam.milling import generate_2d_contour_toolpath
from opencam.cam.turning import generate_od_thread_toolpath, gost_24705_metric_thread_geometry
from opencam.models.cldata import SetupToolpath
from opencam.models.machines import get_machine_profile
from opencam.models.project import OperationKind, OperationSpec, SetupSpec, StockKind, StockSpec
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors import get_postprocessor
from opencam.postprocessors.iso_verifier import audit_thread_gost24705_gcode, verify_iso6983
from opencam.simulation.cycle_time import (
    AxisKinematicsConfig,
    estimate_gcode_cycle_time,
    scurve_move_time_s,
    trapezoidal_move_time_s,
)


def test_scurve_jerk_and_centripetal_lookahead_cycle_time() -> None:
    """S-curve finite-jerk and arc centripetal deceleration behave physically and preserve trapezoidal baseline."""
    # 1. Exact degeneracy when jerk == 0
    t_trap = trapezoidal_move_time_s(40.0, 100.0, 3000.0, v_start=10.0, v_end=10.0)
    t_j0 = scurve_move_time_s(40.0, 100.0, 3000.0, 0.0, v_start=10.0, v_end=10.0)
    assert abs(t_trap - t_j0) < 1e-12

    # 2. Finite jerk adds smooth acceleration-ramp overhead (longer than infinite-jerk trapezoid)
    t_sc_long = scurve_move_time_s(40.0, 100.0, 3000.0, 30000.0, v_start=0.0, v_end=0.0)
    t_trap_0 = trapezoidal_move_time_s(40.0, 100.0, 3000.0, v_start=0.0, v_end=0.0)
    assert t_sc_long > t_trap_0 + 0.05
    assert t_sc_long < t_trap_0 + 0.35

    # Short segment peak-velocity clamp
    t_sc_short = scurve_move_time_s(1.0, 100.0, 3000.0, 25000.0, v_start=0.0, v_end=0.0)
    t_trap_short = trapezoidal_move_time_s(1.0, 100.0, 3000.0, v_start=0.0, v_end=0.0)
    assert t_sc_short > t_trap_short

    # 3. Look-Ahead angular corner braking + centripetal speed clamping on small-radius arcs
    gcode_arcs = "\n".join(
        [
            "G17 G21 G90 G94",
            "G00 X0. Y0. Z10.",
            "G01 Z-2. F1200.",
            "G01 X20. F6000.",
            "G02 X22. Y-2. R2. F6000.",
            "G01 Y-22. F6000.",
            "G01 X0. F6000.",
            "G01 Y0. F6000.",
            "G00 Z20.",
            "M30",
        ]
    )
    dyn_base = AxisKinematicsConfig(corner_blend_mode="look_ahead", jerk_mm_s3=0.0, centripetal_accel_mm_s2=0.0)
    dyn_scurve = AxisKinematicsConfig(corner_blend_mode="look_ahead", jerk_mm_s3=35000.0, centripetal_accel_mm_s2=2500.0)
    dyn_exact = AxisKinematicsConfig(corner_blend_mode="exact_stop", jerk_mm_s3=35000.0, centripetal_accel_mm_s2=2500.0)

    bd_base = estimate_gcode_cycle_time(gcode_arcs, dynamics=dyn_base, dialect="fanuc")
    bd_sc = estimate_gcode_cycle_time(gcode_arcs, dynamics=dyn_scurve, dialect="fanuc")
    bd_ex = estimate_gcode_cycle_time(gcode_arcs, dynamics=dyn_exact, dialect="fanuc")

    assert bd_sc.centripetal_clamped_arcs >= 1
    assert bd_sc.scurve_jerk_overhead_sec > 0.0
    assert bd_base.cutting_time_sec < bd_sc.cutting_time_sec < bd_ex.cutting_time_sec


@pytest.mark.parametrize(
    ("major_d", "pitch"),
    [(24.0, 1.5), (16.0, 2.0), (10.0, 1.25), (30.0, 3.5)],
)
def test_gost_24705_metric_thread_exact_constants(major_d: float, pitch: float) -> None:
    """Verify exact GOST 24705 / ISO 68-1 thread triangle H, d2, d1, d3, h3, H1 formulas."""
    g = gost_24705_metric_thread_geometry(major_d, pitch, is_internal=False)
    h_exp = 0.5 * math.sqrt(3.0) * pitch
    assert abs(g["H_mm"] - h_exp) < 1e-4
    assert abs(g["d2_pitch_diameter_mm"] - (major_d - 0.64951905 * pitch)) < 1e-3
    assert abs(g["d1_minor_diameter_mm"] - (major_d - 1.08253175 * pitch)) < 1e-3
    assert abs(g["d3_external_root_diameter_mm"] - (major_d - 1.22686932 * pitch)) < 1e-3
    assert abs(g["h3_external_depth_mm"] - (0.61343466 * pitch)) < 1e-3
    assert abs(g["H1_internal_depth_mm"] - (0.54126588 * pitch)) < 1e-3


@pytest.mark.parametrize(
    ("dialect", "machine_key", "use_g76"),
    [
        ("fanuc", "fanuc_0itf_turnmill", True),
        ("fanuc", "fanuc_0itf_turnmill", False),
        ("haas", "haas_sl30", True),
        ("haas", "haas_sl30", False),
        ("sinumerik", "sinumerik_840d_turnmill", True),
        ("sinumerik", "sinumerik_840d_turnmill", False),
        ("baltsystem", "baltsystem_nc210_lathe", False),
        ("mazak", "mazak_integrex_i200", True),
        ("okuma", "okuma_multus_u3000", True),
        ("syntec", "syntec_22ta_turnmill", True),
        ("brother", "brother_speedio_s700", True),
    ],
)
def test_gost_24705_thread_audit_across_cnc_controllers(dialect: str, machine_key: str, use_g76: bool) -> None:
    """Every turning-capable controller emits mathematically valid GOST 24705 thread code (G76/G32/G33/CYCLE97)."""
    mach = get_machine_profile(machine_key)
    post = get_postprocessor(dialect)
    setup = SetupSpec(
        id="setup_1",
        name="Thread Audit",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=28.0, length=45.0, material="steel_45"),
    )
    tool = ToolSpec(
        id="T05_THREAD",
        number=5,
        offset=5,
        turret_station=5,
        name="External Threading 60deg",
        category=ToolCategory.THREADING,
        diameter=16.0,
        nose_radius=0.15,
        thread_angle_deg=60.0,
    )
    op = OperationSpec(
        id="op_thread_m24",
        name="OD Thread M24x1.5 GOST 24705",
        kind=OperationKind.LATHE_OD_THREAD,
        tool_id="T05_THREAD",
        params={
            "major_diameter": 24.0,
            "pitch": 1.5,
            "z_start": 2.0,
            "z_end": -18.0,
            "use_g76": use_g76,
            "rpm": 900,
        },
    )
    tp = generate_od_thread_toolpath(op, setup, tool)
    stp = SetupToolpath(setup_id="setup_1", setup_name="Thread Audit", program_number=4001, operations=[tp])
    gcode = post.post_process(stp, mach)

    iso_rep = verify_iso6983(gcode, dialect=dialect, machine=mach)
    assert iso_rep.valid, f"ISO-6983 failure on {dialect} (use_g76={use_g76}): {iso_rep.issues}"

    audit = audit_thread_gost24705_gcode(gcode, dialect=dialect, major_diameter_mm=24.0, pitch_mm=1.5)
    assert audit["valid"], f"GOST 24705 audit failure on {dialect} (use_g76={use_g76}): {audit}"


@pytest.mark.parametrize(
    ("dialect", "machine_key"),
    [
        ("fanuc", "haas_vf2_mill"),
        ("haas", "haas_vf2_mill"),
        ("sinumerik", "dmu50_5axis"),
        ("heidenhain", "heidenhain_tnc640_5axis"),
        ("baltsystem", "baltsystem_nc310_mill"),
        ("mazak", "dmu50_5axis"),
        ("okuma", "okuma_mu5000v_5axis"),
        ("syntec", "haas_vf2_mill"),
        ("brother", "brother_speedio_s700"),
    ],
)
def test_g41_g42_cutter_comp_audit_across_all_9_controllers(dialect: str, machine_key: str) -> None:
    """2D contour with G41 cutter radius compensation passes ISO-6983 audit across all 9 CNC controllers."""
    mach = get_machine_profile(machine_key)
    post = get_postprocessor(dialect)
    setup = SetupSpec(
        id="setup_1",
        name="G41 Audit",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=20.0, material="al_6061"),
    )
    tool = ToolSpec(
        id="T02_EM10",
        number=2,
        offset=2,
        name="Endmill D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,
        flute_length=25.0,
        overall_length=65.0,
    )
    op = OperationSpec(
        id="op_contour_g41",
        name="2D Contour G41",
        kind=OperationKind.MILL_2D_CONTOUR,
        tool_id="T02_EM10",
        params={
            "contour": [[-20.0, -20.0], [20.0, -20.0], [20.0, 20.0], [-20.0, 20.0]],
            "z_top": 0.0,
            "z_bottom": -4.0,
            "z_step": 4.0,
            "cutter_comp": "G41",
            "lead_in_length": 6.0,
        },
    )
    tp = generate_2d_contour_toolpath(op, setup, tool)
    stp = SetupToolpath(setup_id="setup_1", setup_name="G41 Audit", program_number=4002, operations=[tp])
    gcode = post.post_process(stp, mach)

    iso_rep = verify_iso6983(gcode, dialect=dialect, machine=mach)
    assert iso_rep.valid, f"G41 ISO-6983 audit failed on {dialect}: {iso_rep.issues}"
    assert iso_rep.cutter_comp_balanced


def test_iso_verifier_catches_illegal_g41_on_arc_and_unclosed_comp() -> None:
    """ISO verifier flags G41 activation on G02/G03 (COMP_ON_ARC) and uncancelled G41 before M30."""
    bad_arc_comp = "\n".join(
        [
            "G17 G21 G90 G94",
            "G00 X0. Y0. Z10.",
            "G01 Z-2. F300.",
            "G02 G41 D01 X10. Y10. R10. F500.",
            "G01 G40 X0. Y0.",
            "G00 Z10.",
            "M30",
        ]
    )
    rep = verify_iso6983(bad_arc_comp, dialect="fanuc")
    assert not rep.valid
    assert any(i.code == "COMP_ON_ARC" for i in rep.issues)

    bad_unclosed = "\n".join(
        [
            "G17 G21 G90 G94",
            "G00 X0. Y0. Z10.",
            "G01 G41 D01 X10. Y0. F500.",
            "G01 X20. Y10.",
            "M30",
        ]
    )
    rep2 = verify_iso6983(bad_unclosed, dialect="fanuc")
    assert not rep2.valid
    assert not rep2.cutter_comp_balanced
    assert any(i.code == "COMP_UNBALANCED" for i in rep2.issues)
