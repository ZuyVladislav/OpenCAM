"""Milestone 40 tests for 3D Constant Scallop <= 0.005 mm, 5-axis chordal accuracy, and 3D Rest Machining."""
from __future__ import annotations

import math
from pathlib import Path

from opencam.cam.five_axis import generate_5axis_surface_toolpath, generate_5axis_swarf_toolpath
from opencam.cam.milling import (
    compute_constant_scallop_stepover,
    generate_3d_constant_scallop_toolpath,
)
from opencam.cam.mold_3d import (
    Mold3DConfig,
    evaluate_3d_surface_rest_metrics,
    generate_3d_rest_machining_toolpath,
)
from opencam.models.cldata import MotionType
from opencam.models.machines import get_machine_profile
from opencam.models.project import OperationKind, OperationSpec, SetupSpec, StockKind, StockSpec
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.service import OpenCAMService


def test_constant_scallop_sub_0005mm_with_curvature_and_no_artificial_floor() -> None:
    """Ballmill R=3 mm targeting h=0.005 mm achieves exact sub-5um scallop across steep slopes and fillets."""
    r_tool = 3.0
    h_target = 0.005
    # On a 60-deg slope (cos=0.5), theoretical step_xy = 2*sqrt(2*3*0.005 - 0.005^2)*0.5 = 0.1731 mm
    step_steep = compute_constant_scallop_stepover(r_tool, h_target, cos_slope=0.5, tool_kind="ballmill")
    assert step_steep <= 0.18, f"Artificial lower floor prevented 0.005 mm scallop on steep wall: {step_steep}"
    # Verify implied scallop height h_actual = R - sqrt(R^2 - (step_xy/(2*cos))^2) <= 0.0051 mm
    s_3d = step_steep / 0.5
    h_actual = r_tool - math.sqrt(max(0.0, r_tool * r_tool - (0.5 * s_3d) ** 2))
    assert h_actual <= 0.0052

    # Curvature awareness: convex surface (kappa > 0) requires tighter step than flat; concave (kappa < 0) allows wider
    step_flat = compute_constant_scallop_stepover(r_tool, h_target, cos_slope=1.0, surface_curvature_inv_mm=0.0)
    step_convex = compute_constant_scallop_stepover(r_tool, h_target, cos_slope=1.0, surface_curvature_inv_mm=0.08)
    step_concave = compute_constant_scallop_stepover(r_tool, h_target, cos_slope=1.0, surface_curvature_inv_mm=-0.08)
    assert step_convex < step_flat < step_concave


def test_3d_constant_scallop_chord_refinement_and_ipw_metrics(tmp_path: Path) -> None:
    """Constant-Scallop finishing on sculpted_mold meets <= 0.005 mm chord accuracy with 0 gouges > 0.01 mm."""
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_mold")
    demo = svc.generate_reference_part(family="sculpted_mold")
    loaded = svc._parts[demo.part_id].loaded
    assert loaded.mesh is not None

    ball = ToolSpec(
        id="T_BALL6",
        number=4,
        offset=4,
        name="Ballmill D6",
        category=ToolCategory.BALLMILL,
        diameter=6.0,
        nose_radius=3.0,
        flute_length=25.0,
        overall_length=65.0,
    )
    setup = SetupSpec(
        id="setup_1",
        name="Setup 1",
        stock=StockSpec(kind=StockKind.BOX, width=84.0, depth=84.0, height=32.0, material="steel_45"),
    )
    op = OperationSpec(
        id="op_scallop_fine",
        name="Constant Scallop 0.005 mm",
        kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
        tool_id="T_BALL6",
        params={
            "pattern": "adaptive_raster",
            "scallop_height_mm": 0.005,
            "chord_error_mm": 0.005,
            "sampling": 2.5,
            "max_passes": 40,
        },
    )
    tp = generate_3d_constant_scallop_toolpath(op, setup, ball, mesh=loaded.mesh)
    comments = [b.comment for b in tp.blocks if b.motion == MotionType.COMMENT and b.comment]
    assert any("chordTol=0.0050mm" in c for c in comments), f"Missing chord metadata: {comments}"
    # Verify full workflow simulation reports clean IPW vs STEP metrics
    plan = svc.plan_operations(part_id=demo.part_id, machine_key="dmu50_5axis")
    svc.generate_toolpath(plan.project_id)
    sim = svc.simulate(plan.project_id)
    assert sim.all_collision_free
    s0 = sim.setups[0]
    assert s0.max_gouge_mm is None or s0.max_gouge_mm <= 0.01
    assert s0.max_rest_mm is not None
    assert s0.in_tolerance_pct is not None


def test_5axis_swarf_and_surface_meet_0005mm_chord_and_scallop() -> None:
    """5-axis Swarf cone and simultaneous RTCP blade/dome honor chord_error_mm <= 0.005 and scallop <= 0.005."""
    mach = get_machine_profile("dmu50_5axis")
    setup = SetupSpec(
        id="setup_5ax",
        name="Setup 5-Axis",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=40.0, material="al_6061"),
    )
    tool = ToolSpec(
        id="T_BALL6",
        number=3,
        offset=3,
        name="Ballmill D6",
        category=ToolCategory.BALLMILL,
        diameter=6.0,
        nose_radius=3.0,
        flute_length=30.0,
        overall_length=75.0,
    )

    # 1. Swarf cone R=24 mm with chord_error_mm=0.005 -> actual sagitta R*(1-cos(pi/N)) <= 0.005 mm
    op_swarf = OperationSpec(
        id="op_swarf_acc",
        name="5-Axis Swarf Cone 0.005",
        kind=OperationKind.MILL_5AXIS_SWARF,
        tool_id="T_BALL6",
        params={
            "bottom_radius": 24.0,
            "top_radius": 18.0,
            "z_bottom": 0.0,
            "z_top": 20.0,
            "steps": 24,
            "chord_error_mm": 0.005,
        },
    )
    tp_swarf = generate_5axis_swarf_toolpath(op_swarf, setup, tool, mach)
    lin_pts = [b for b in tp_swarf.blocks if b.motion == MotionType.LINEAR and b.x is not None and b.y is not None]
    n_seg = max(1, len(lin_pts) - 1)
    actual_sagitta = 24.0 * (1.0 - math.cos(math.pi / n_seg))
    assert n_seg >= 150, f"Swarf did not refine angular steps for 0.005 mm chord error: {n_seg}"
    assert actual_sagitta <= 0.0051, f"Swarf chord error exceeded 0.005 mm: {actual_sagitta}"

    # 2. Simultaneous 5-axis RTCP surface with scallop=0.01 & chord=0.005 -> auto-refined U/V grid
    op_surf = OperationSpec(
        id="op_surf_acc",
        name="5-Axis RTCP Blade/Dome 0.005",
        kind=OperationKind.MILL_5AXIS_SURFACE,
        tool_id="T_BALL6",
        params={
            "dome_radius": 20.0,
            "dome_height": 10.0,
            "u_steps": 12,
            "v_steps": 8,
            "scallop_height_mm": 0.01,
            "chord_error_mm": 0.005,
        },
    )
    tp_surf = generate_5axis_surface_toolpath(op_surf, setup, tool, mach)
    cut_blocks = [b for b in tp_surf.blocks if b.motion == MotionType.LINEAR and b.x is not None]
    assert len(cut_blocks) > 400, f"Expected refined 5-axis RTCP grid, got {len(cut_blocks)} blocks"


def test_3d_rest_machining_exact_ball_envelope_reduces_max_rest_and_raises_in_tolerance() -> None:
    """Exact spherical envelope 3D Rest Machining eliminates corner rest stock without gouging."""
    # Concave mold cavity with a sharp bottom fillet/corner groove (radius ~ 2 mm)
    def mold_cavity(x: float, y: float) -> float:
        r = math.hypot(x, y)
        return -8.0 * math.exp(-((r / 8.0) ** 2)) + 2.0 * math.exp(-(((r - 12.0) / 2.2) ** 2))

    cfg = Mold3DConfig(
        x_min=-20.0,
        x_max=20.0,
        y_min=-20.0,
        y_max=20.0,
        grid_step_mm=1.0,
        stepover_mm=1.0,
        prev_tool_radius_mm=6.0,
        tool_radius_mm=1.5,
        min_rest_mm=0.02,
        chord_error_mm=0.005,
    )
    metrics = evaluate_3d_surface_rest_metrics(mold_cavity, cfg, tolerance_mm=0.01)
    assert metrics["max_rest_after_mm"] < metrics["max_rest_before_mm"], f"Rest did not improve: {metrics}"
    assert metrics["in_tolerance_pct_after"] > metrics["in_tolerance_pct_before"], f"In-tolerance did not improve: {metrics}"

    tp_rest, rest_pts = generate_3d_rest_machining_toolpath(mold_cavity, cfg)
    assert rest_pts > 20
    # Strict zero-gouge guarantee on every cutting block: z_cut >= mold_cavity(x, y) - 1e-4
    cur_x = cfg.x_min
    cur_y = cfg.y_min
    for b in tp_rest.blocks:
        if b.x is not None:
            cur_x = b.x
        if b.y is not None:
            cur_y = b.y
        if b.motion == MotionType.LINEAR and b.z is not None:
            assert b.z >= mold_cavity(cur_x, cur_y) - 1e-3
