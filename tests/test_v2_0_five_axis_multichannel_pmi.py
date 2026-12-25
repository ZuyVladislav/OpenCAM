"""Tests for Milestone v2.0 Part 1:
1. Automatic 5-Axis Collision-Free Tool-Axis Tilt Optimization (BVH + Rotary Limits + Smoothing)
2. Time-Synchronized Dual-Turret Gantt & Dynamic 3D Turret-to-Turret Interference Simulation
3. STEP AP242 PMI / GD&T Reader -> PartAnalysis.pmi -> Auto-CAM Planner & Setup Sheet
4. Setup Sheet Localization (en|ru) & Print Variants (a4_portrait|a4_landscape) + Offline Studio UI
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import (
    ToolAxisOptimizationConfig,
    build_auto_project,
    calculate_setup,
    optimize_5axis_tool_axes,
    solve_5axis_ik_within_limits,
)
from opencam.geometry import (
    FittingParams,
    analyze_part,
    extract_step_pmi,
    generate_fitting_step,
    load_part,
)
from opencam.models.cldata import (
    CycleRoughTurnData,
    CycleTapData,
    CycleThreadData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import default_mill_tool_library, default_turnmill_tool_library
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.reports import SetupSheetData, generate_setup_sheet_html
from opencam.service import OpenCAMService
from opencam.simulation import (
    DualTurretGanttResult,
    forward_tool_axis,
    simulate_dual_turret_gantt,
    simulate_setup,
)
from opencam.simulation.kinematics import (
    BoxFixture,
    _rust_sim,
    boxes_to_mesh,
    evaluate_tool_assembly_clearance,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXTERNAL_URL_RE = re.compile(r"https?://|//cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Automatic 5-Axis Collision-Free Tool-Axis Tilt Optimization
# ---------------------------------------------------------------------------


def test_5axis_tilt_optimizer_eliminates_fixture_bvh_collision() -> None:
    """Regression: obstacle block collides with holder before optimization -> 0 collisions after."""
    mach = get_machine_profile("dmu50_5axis")
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")

    # Overhead clamp / sidewall fixture placed right in the holder envelope above the +X edge of the dome
    obstacle = {
        "name": "side_clamp_tower",
        "bmin": [18.0, -30.0, 52.0],
        "bmax": [55.0, 30.0, 96.0],
    }

    def _make_setup(auto_opt: bool) -> tuple[SetupSpec, ProjectSpec]:
        setup = SetupSpec(
            id="setup_5x_opt",
            name="5-Axis Obstacle Avoidance",
            program_number=5101,
            wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=35.0),
            stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
            fixture_boxes=[obstacle],
            operations=[
                OperationSpec(
                    id="op_5x_surf",
                    name="01 5-Axis Dome with Clamp Obstacle",
                    kind=OperationKind.MILL_5AXIS_SURFACE,
                    tool_id=bm.id,
                    params={
                        "lead_deg": 8.0,
                        "tilt_deg": 2.0,
                        "u_steps": 8,
                        "v_steps": 5,
                        "dome_radius": 22.0,
                        "dome_height": 8.0,
                        "z_base": 20.0,
                        "z_safe": 50.0,
                        "auto_tilt_optimize": auto_opt,
                        "max_tilt_change_deg": 75.0,
                        "max_step_deg": 14.0,
                        "tilt_safety_margin_mm": 1.2,
                    },
                )
            ],
        )
        proj = ProjectSpec(
            name="5AxisTiltOpt",
            machine_key="dmu50_5axis",
            postprocessor="sinumerik",
            tools=tools,
            setups=[setup],
        )
        return setup, proj

    # BEFORE optimization: holder/head collides with the clamp tower
    setup_raw, proj_raw = _make_setup(auto_opt=False)
    stp_raw = calculate_setup(setup_raw, proj_raw, machine_profile=mach)
    sim_raw = simulate_setup(setup_raw, stp_raw, proj_raw, mach, include_mesh=False, use_volumetric_ipw=True)
    assert not sim_raw.collision_free, "Expected fixture collision before tilt optimization"
    assert any(
        c.code in {"HOLDER_FIXTURE_COLLISION", "SPINDLE_HEAD_FIXTURE_COLLISION"}
        for c in sim_raw.collisions
    )

    # AFTER direct optimization: check report metrics + downstream simulation 0 collisions
    opt_tp, report = optimize_5axis_tool_axes(
        stp_raw.operations[0],
        setup_raw,
        bm,
        mach,
        config=ToolAxisOptimizationConfig(
            max_tilt_change_deg=75.0,
            max_step_deg=14.0,
            safety_margin_mm=1.2,
            smoothing_passes=3,
        ),
    )
    assert report.blocks_checked > 20
    assert report.collision_fixes > 0
    assert report.remaining_collisions == 0
    assert report.remaining_limit_violations == 0
    assert report.max_tilt_change_deg > 1.0

    # AFTER integrated auto_tilt_optimize=True pipeline: 0 collisions & valid Sinumerik TRAORI G-code
    setup_opt, proj_opt = _make_setup(auto_opt=True)
    stp_opt = calculate_setup(setup_opt, proj_opt, machine_profile=mach)
    sim_opt = simulate_setup(setup_opt, stp_opt, proj_opt, mach, include_mesh=False, use_volumetric_ipw=True)
    assert sim_opt.collision_free, f"Collisions remained after tilt optimization: {sim_opt.collisions}"

    nc = get_postprocessor("sinumerik").post_process(stp_opt, mach, wcs_code="G54")
    rep = verify_gcode(nc, dialect="sinumerik", machine=mach)
    assert rep.valid, f"Postprocessed optimized 5-axis G-code invalid: {rep.issues}"
    assert rep.rtcp_balanced


def test_5axis_tilt_optimizer_fixes_steep_inverted_cone_rotary_limits() -> None:
    """Regression (v1.2 Known Issue): steep inverted cone exceeds A/B limits before -> in-limit after."""
    tools = default_mill_tool_library()
    eng = next(t for t in tools if t.id == "M03_BALL_6")
    # Use a tight custom machine A-limit [-100, +100] and an inverted cone flaring sharply outward (+Z)
    # slope dR/dz = (28 - 14) / 20 = +0.7 => nz = -0.7 / sqrt(1.49) = -0.573 => acos(nz) = 125 deg > 110 deg!
    mach = get_machine_profile("dmu50_5axis")

    def _run(auto_opt: bool):
        setup = SetupSpec(
            id="setup_inv_cone",
            name="Steep Inverted Cone 5-Axis",
            program_number=5102,
            wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=35.0),
            stock=StockSpec(kind=StockKind.CYLINDER, diameter=28.0, length=32.0),
            operations=[
                OperationSpec(
                    id="op_inv_cone",
                    name="01 Inverted Cone 5-Axis Engrave",
                    kind=OperationKind.MILL_CURVED_ENGRAVE,
                    tool_id=eng.id,
                    params={
                        "surface_type": "cone",
                        "mode": "5axis_normal",
                        "radius_start": 14.0,
                        "radius_end": 28.0,
                        "z_start": 6.0,
                        "z_end": 26.0,
                        "text": "OC",
                        "char_height": 3.0,
                        "depth": 0.25,
                        "clearance": 5.0,
                        "auto_tilt_optimize": auto_opt,
                        "max_tilt_change_deg": 45.0,
                        "tilt_check_fixtures": False,
                    },
                )
            ],
        )
        proj = ProjectSpec(
            name="InvertedCone5X",
            machine_key="dmu50_5axis",
            postprocessor="okuma",
            tools=tools,
            setups=[setup],
        )
        stp = calculate_setup(setup, proj, machine_profile=mach)
        sim = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=True)
        return setup, proj, stp, sim

    _, _, stp_before, sim_before = _run(auto_opt=False)
    assert any(c.code == "ROTARY_LIMIT_EXCEEDED" for c in sim_before.collisions), (
        "Expected ROTARY_LIMIT_EXCEEDED on steep inverted cone before optimization"
    )

    setup_after, _, stp_after, sim_after = _run(auto_opt=True)
    lim_issues_after = [c for c in sim_after.collisions if c.code == "ROTARY_LIMIT_EXCEEDED"]
    assert not lim_issues_after, f"Rotary limits still exceeded after optimization: {lim_issues_after}"

    # Verify all cutting block rotary angles strictly obey dmu50_5axis A in [-110, 110]
    a_vals = [b.a for b in stp_after.operations[0].blocks if b.a is not None]
    assert a_vals
    assert all(mach.axis_limits.a_min - 1e-3 <= a <= mach.axis_limits.a_max + 1e-3 for a in a_vals)

    # Verify direct optimizer report & smooth transitions
    _, opt_rep = optimize_5axis_tool_axes(
        stp_before.operations[0],
        setup_after,
        eng,
        mach,
        config=ToolAxisOptimizationConfig(max_tilt_change_deg=45.0, check_fixture_collisions=False),
    )
    assert opt_rep.limit_fixes > 0
    assert opt_rep.remaining_limit_violations == 0
    assert opt_rep.max_angular_step_deg <= 18.0


def test_5axis_ik_branch_selection_and_part_wall_avoidance() -> None:
    """Asymmetric BC table selects in-limit branch, and optimizer avoids part wall mesh + empty input guard."""
    mach_haas = get_machine_profile("haas_umc750_5axis")  # b_min=-35, b_max=120
    # Vector tilted 50 deg toward -X: primary (+50, C=180) is in [-35, 120], whereas (-50, C=0) is out of limit!
    a_v, b_v, c_v, ok = solve_5axis_ik_within_limits((-0.766044, 0.0, 0.642788), mach_haas, prev_b=0.0, prev_c=0.0)
    assert ok
    assert a_v is None
    assert b_v is not None and mach_haas.axis_limits.b_min <= b_v <= mach_haas.axis_limits.b_max

    # Part mesh obstacle: tall vertical rib near X=+22 that hits vertical holder, forcing tilt away toward -X
    rib_mesh = trimesh.creation.box(extents=(24.0, 50.0, 48.0))
    rib_mesh.apply_translation((30.0, 0.0, 72.0))
    mach = get_machine_profile("dmu50_5axis")
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="setup_rib",
        name="Rib Avoidance",
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
    )
    # Straight pass next to the rib with vertical axis (0,0,1)
    blocks = [ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=bm.offset)]
    for i in range(6):
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=14.0,
                y=-12.0 + i * 5.0,
                z=20.0,
                a=0.0,
                c=0.0,
                tool_axis=(0.0, 0.0, 1.0),
                feed=500.0,
                live_tool=True,
            )
        )
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF))
    raw_tp = OperationToolpath(
        operation_id="op_rib",
        operation_name="Rib Pass",
        operation_kind="mill_5axis_surface",
        tool_id=bm.id,
        tool_number=bm.number,
        tool_offset=bm.offset,
        live_tool=True,
        is_5axis=True,
        blocks=blocks,
    )
    opt_tp, rep = optimize_5axis_tool_axes(
        raw_tp,
        setup,
        bm,
        mach,
        part_mesh=rib_mesh,
        config=ToolAxisOptimizationConfig(max_tilt_change_deg=60.0, safety_margin_mm=1.0),
    )
    assert rep.collision_fixes == 6
    assert rep.remaining_collisions == 0
    # Optimized vectors should lean away from the +X rib (negative ax)
    lin_axes = [b.tool_axis for b in opt_tp.blocks if b.motion == MotionType.LINEAR and b.tool_axis is not None]
    assert all(ax[0] < -0.1 for ax in lin_axes)

    # Empty toolpath edge case
    empty_tp = OperationToolpath(
        operation_id="op_empty",
        operation_name="Empty",
        operation_kind="mill_5axis_surface",
        tool_id=bm.id,
        tool_number=bm.number,
        tool_offset=bm.offset,
        is_5axis=True,
        blocks=[],
    )
    _, rep_empty = optimize_5axis_tool_axes(empty_tp, setup, bm, mach)
    assert rep_empty.blocks_checked == 0
    assert rep_empty.remaining_collisions == 0


# ---------------------------------------------------------------------------
# 2. Time-Synchronized Dual-Turret Gantt & Dynamic Turret Interference
# ---------------------------------------------------------------------------


def test_dual_turret_gantt_balanced_pinch_speedup_and_zero_interference() -> None:
    mach = get_machine_profile("dual_turret_subspindle")
    tools = default_turnmill_tool_library()
    od_rough = tools[0]
    setup = SetupSpec(
        id="setup_mc_ok",
        name="Balanced Pinch & Handoff",
        program_number=7101,
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=44.0, length=75.0),
        wcs=WorkpieceCoordinateSystem(code="G54", part_z_length=60.0, chuck_z_limit=-58.0),
        operations=[
            OperationSpec(
                id="op_pinch",
                name="01 Balanced Pinch Rough",
                kind=OperationKind.MULTICHANNEL_PINCH_TURN,
                tool_id=od_rough.id,
                params={
                    "stock_radius": 22.0,
                    "target_radius": 13.0,
                    "z_start": 1.0,
                    "z_end": -34.0,
                    "depth_of_cut": 1.5,
                    "sync_code": 20,
                },
            ),
            OperationSpec(
                id="op_handoff",
                name="02 Sub-Spindle Handoff",
                kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
                tool_id=od_rough.id,
                channel=2,
                params={"sync_rpm": 800, "w_approach": 120.0, "w_grip": 20.0, "w_home": 220.0, "sync_code": 50},
            ),
        ],
    )
    proj = ProjectSpec(
        name="DualTurretOK",
        machine_key="dual_turret_subspindle",
        postprocessor="sinumerik",
        tools=tools,
        setups=[setup],
    )
    stp = calculate_setup(setup, proj, machine_profile=mach)
    gantt = simulate_dual_turret_gantt(stp, machine=mach, setup=setup)

    assert gantt.is_multichannel
    assert gantt.channels == [1, 2]
    assert gantt.parallel_cycle_time_sec > 0.0
    assert gantt.serial_cycle_time_sec > gantt.parallel_cycle_time_sec
    assert gantt.speedup_ratio > 1.15
    assert gantt.time_saved_sec > 0.5
    assert len([b for b in gantt.sync_barriers if b.matched]) >= 4
    assert gantt.interference_free, f"Unexpected turret interferences: {gantt.interferences}"

    # Integrated simulate_setup also exposes multichannel_gantt with 0 TURRET_TO_TURRET_COLLISION
    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False)
    assert sim.multichannel_gantt is not None
    assert sim.multichannel_gantt["is_multichannel"] is True
    assert not any(c.code == "TURRET_TO_TURRET_COLLISION" for c in sim.collisions)


def test_dual_turret_dynamic_interference_detection_and_edge_cases() -> None:
    mach = get_machine_profile("dual_turret_subspindle")
    tools = default_turnmill_tool_library()
    t0 = tools[0]
    setup = SetupSpec(
        id="setup_mc_crash",
        name="Unsafe Dual Turret",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=70.0),
        wcs=WorkpieceCoordinateSystem(code="G54", part_z_length=60.0, chuck_z_limit=-58.0),
    )

    # Case A: CH1 and CH2 simultaneously bore/cut near centerline (X=1.5) at identical Z without barrier separation
    crash_blocks = [
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=10, channel=1),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200.0, channel=1),
        ToolpathBlock(motion=MotionType.RAPID, x=2.0, z=2.0, channel=1),
        ToolpathBlock(motion=MotionType.LINEAR, x=1.5, z=-25.0, feed=0.2, feed_mode="G99", channel=1),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=10, channel=2),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200.0, channel=2),
        ToolpathBlock(motion=MotionType.RAPID, x=2.0, z=2.0, channel=2),
        ToolpathBlock(motion=MotionType.LINEAR, x=1.5, z=-25.0, feed=0.2, feed_mode="G99", channel=2),
    ]
    stp_crash = SetupToolpath(
        setup_id=setup.id,
        setup_name=setup.name,
        program_number=7102,
        operations=[
            OperationToolpath(
                operation_id="op_crash",
                operation_name="Simultaneous Center Crash",
                operation_kind="multichannel_pinch_turn",
                tool_id=t0.id,
                tool_number=t0.number,
                tool_offset=t0.offset,
                blocks=crash_blocks,
            )
        ],
    )
    gantt_crash = simulate_dual_turret_gantt(stp_crash, machine=mach, setup=setup)
    assert not gantt_crash.interference_free
    assert len(gantt_crash.interferences) >= 1
    hit = gantt_crash.interferences[0]
    assert hit.code == "TURRET_TO_TURRET_COLLISION"
    assert hit.penetration_mm > 0.0
    assert hit.t_end_sec >= hit.t_sec

    # simulate_setup surfaces TURRET_TO_TURRET_COLLISION in SimulationResult.collisions
    proj = ProjectSpec(name="CrashMC", machine_key="dual_turret_subspindle", tools=tools, setups=[setup])
    sim_crash = simulate_setup(setup, stp_crash, proj, mach, include_mesh=False)
    assert not sim_crash.collision_free
    assert any(c.code == "TURRET_TO_TURRET_COLLISION" for c in sim_crash.collisions)

    # Case B: Unmatched / crossed sync barrier must not deadlock and must emit warning
    deadlock_blocks = [
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=31, channel=1),
        ToolpathBlock(motion=MotionType.LINEAR, x=18.0, z=-10.0, feed=150.0, feed_mode="G98", channel=1),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=32, channel=1),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=32, channel=2),
        ToolpathBlock(motion=MotionType.LINEAR, x=18.0, z=-10.0, feed=150.0, feed_mode="G98", channel=2),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=31, channel=2),
    ]
    stp_cross = SetupToolpath(
        setup_id="setup_cross",
        setup_name="Crossed Barriers",
        program_number=7103,
        operations=[
            OperationToolpath(
                operation_id="op_cross",
                operation_name="Crossed",
                operation_kind="multichannel_pinch_turn",
                tool_id=t0.id,
                tool_number=t0.number,
                tool_offset=t0.offset,
                blocks=deadlock_blocks,
            )
        ],
    )
    gantt_cross = simulate_dual_turret_gantt(stp_cross, machine=mach, setup=setup)
    assert any("Crossed sync barrier" in w or "Unmatched sync barrier" in w for w in gantt_cross.warnings)

    # Case C: Single-channel setup degrades cleanly with speedup=1.0
    stp_single = SetupToolpath(
        setup_id="setup_1ch",
        setup_name="Single CH",
        program_number=7104,
        operations=[
            OperationToolpath(
                operation_id="op_1ch",
                operation_name="Turn",
                operation_kind="lathe_od_rough",
                tool_id=t0.id,
                tool_number=t0.number,
                tool_offset=t0.offset,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=20.0, z=2.0, channel=1),
                    ToolpathBlock(motion=MotionType.LINEAR, x=20.0, z=-20.0, feed=200.0, feed_mode="G98", channel=1),
                ],
            )
        ],
    )
    gantt_1 = simulate_dual_turret_gantt(stp_single, machine=mach, setup=setup)
    assert not gantt_1.is_multichannel
    assert gantt_1.speedup_ratio == 1.0
    assert gantt_1.interference_free


def test_multichannel_gantt_rest_endpoint(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_mc_api")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "shaft"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "dual_turret_subspindle", "postprocessor": "sinumerik"},
    )
    assert plan.status_code == 200
    pid = plan.json()["project_id"]

    r_gantt = client.get(f"/api/projects/{pid}/multichannel/setup_1/gantt")
    assert r_gantt.status_code == 200, r_gantt.text
    parsed = DualTurretGanttResult.model_validate(r_gantt.json())
    assert parsed.is_multichannel
    assert parsed.speedup_ratio > 1.05
    assert parsed.interference_free
    assert len(parsed.segments) >= 6

    # Same-side azimuth override (0 deg) triggers dynamic interference via API
    r_same_side = client.get(f"/api/projects/{pid}/multichannel/setup_1/gantt?ch2_azimuth_deg=0")
    assert r_same_side.status_code == 200
    parsed_bad = DualTurretGanttResult.model_validate(r_same_side.json())
    assert not parsed_bad.interference_free
    assert any(h.code == "TURRET_TO_TURRET_COLLISION" for h in parsed_bad.interferences)

    # Error handling
    assert client.get("/api/projects/no_such/multichannel/setup_1/gantt").status_code == 404
    assert client.get(f"/api/projects/{pid}/multichannel/setup_99/gantt").status_code == 404
    assert client.get(f"/api/projects/{pid}/multichannel/setup_1/gantt?min_clearance_mm=-1").status_code == 422


# ---------------------------------------------------------------------------
# 3. STEP AP242 PMI / GD&T Reader -> Planner & Setup Sheet
# ---------------------------------------------------------------------------


def _inject_ap242_pmi_into_step(src_step: Path, dst_step: Path) -> Path:
    """Upgrade a generated OpenCASCADE STEP file with valid ISO 10303-242 PMI/GD&T entities."""
    text = src_step.read_text(encoding="utf-8")
    text = re.sub(
        r"FILE_SCHEMA\s*\(\s*\([^)]+\)\s*\)\s*;",
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));",
        text,
        count=1,
    )
    pmi_block = """
#90001=DATUM('Datum A','Primary spindle axis',#1,.F.,'A');
#90002=DATUM('Datum B','Front shoulder face',#1,.F.,'B');
#90003=DATUM_REFERENCE(1,#90001);
#90004=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(-0.015),#2);
#90005=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.015),#2);
#90006=TOLERANCE_VALUE(#90004,#90005);
#90007=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(20.0),#2);
#90008=DIMENSIONAL_SIZE(#90007,'Outer journal diameter');
#90009=PLUS_MINUS_TOLERANCE(#90006,#90008);
#90010=LIMITS_AND_FITS('hole','H','7',#90008);
#90011=PLUS_MINUS_TOLERANCE(#90010,#90008);
#90012=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.02),#2);
#90013=CONCENTRICITY_TOLERANCE('Concentricity',#90012,#90008,(#90003));
#90014=SURFACE_TEXTURE('Primary journal finish','Ra 0.8 um');
#90015=TEXT_LITERAL('Secondary face','Rz 6.3');
#90016=DESCRIPTIVE_REPRESENTATION_ITEM('Thread callout','M27x1.5-6g');
"""
    # Insert PMI entities right before the final ENDSEC; of DATA;
    idx = text.rfind("ENDSEC;")
    assert idx > 0
    patched = text[:idx] + pmi_block + text[idx:]
    dst_step.write_text(patched, encoding="utf-8")
    return dst_step


def test_step_ap242_pmi_reader_drives_planner_and_setup_sheet(tmp_path: Path) -> None:
    raw_step = generate_fitting_step(tmp_path / "fitting_raw.step", FittingParams())
    pmi_step = _inject_ap242_pmi_into_step(raw_step, tmp_path / "fitting_ap242_pmi.step")

    # Plain AP214 file without PMI gracefully returns has_pmi=False
    an_plain = analyze_part(load_part(raw_step))
    assert an_plain.pmi.has_pmi is False
    assert an_plain.pmi.tightest_tolerance_mm is None
    assert an_plain.pmi.finest_ra_um is None

    # AP242 file with PMI populates PartAnalysis.pmi accurately
    loaded_pmi = load_part(pmi_step)
    an_pmi = analyze_part(loaded_pmi)
    pmi = an_pmi.pmi
    assert pmi.has_pmi is True
    assert pmi.schema_protocol == "AP242"
    assert {d.label for d in pmi.datums} >= {"A", "B"}
    assert pmi.finest_ra_um == pytest.approx(0.8, abs=1e-3)
    assert any(f.parameter == "Rz" and f.value_um == pytest.approx(6.3, abs=1e-2) for f in pmi.surface_finishes)
    assert pmi.tightest_tolerance_mm is not None and pmi.tightest_tolerance_mm <= 0.025
    assert any(g.characteristic == "concentricity" and "A" in g.datum_refs for g in pmi.geometric_tolerances)
    assert any(d.fit_class == "H7" for d in pmi.dimensional_tolerances)
    assert any(
        t.designation == "M27x1.5" and t.tolerance_class == "6g" and not t.is_internal
        for t in pmi.thread_callouts
    )

    # Auto-process planner adapts allowances, finish feed (Bauer-Schmaltz Ra=0.8), and thread tolerance class
    proj_plain = build_auto_project(an_plain, part_file=str(raw_step), machine_key="haas_sl30")
    proj_pmi = build_auto_project(an_pmi, part_file=str(pmi_step), machine_key="haas_sl30")

    rough_plain = next(o for o in proj_plain.setups[0].operations if o.kind == OperationKind.LATHE_OD_ROUGH)
    rough_pmi = next(o for o in proj_pmi.setups[0].operations if o.kind == OperationKind.LATHE_OD_ROUGH)
    assert rough_pmi.params["allowance_x"] < rough_plain.params["allowance_x"]

    fin_pmi = next(o for o in proj_pmi.setups[0].operations if o.kind == OperationKind.LATHE_OD_FINISH)
    assert fin_pmi.params.get("pmi_target_ra_um") == pytest.approx(0.8, abs=1e-3)
    assert fin_pmi.params.get("feed_override") is not None
    assert fin_pmi.params["feed_override"] < 0.11  # Tightened for Ra 0.8 um

    th_pmi = next(o for o in proj_pmi.setups[0].operations if o.kind == OperationKind.LATHE_OD_THREAD)
    assert "6g" in th_pmi.name
    assert th_pmi.params.get("spring_passes") == 3

    # Setup sheet HTML & JSON include PMI requirements section
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_pmi_sheet")
    reg = svc.register_project(proj_pmi)
    html_en = svc.generate_setup_sheet(reg.project_id, fmt="html", lang="en")
    assert isinstance(html_en, str)
    assert "PMI / GD&amp;T Requirements (STEP AP242)" in html_en
    assert "Ra 0.8 um" in html_en
    assert "M27x1.5-6g" in html_en
    assert "H7" in html_en
    sheet_json = svc.generate_setup_sheet(reg.project_id, fmt="json")
    assert isinstance(sheet_json, SetupSheetData)
    assert sheet_json.pmi is not None and sheet_json.pmi["has_pmi"] is True

    # Graceful fallbacks: non-existent file, non-STEP STL file
    assert extract_step_pmi(tmp_path / "does_not_exist.step").has_pmi is False
    stl_path = tmp_path / "box.stl"
    trimesh.creation.box(extents=(20.0, 20.0, 20.0)).export(stl_path)
    an_stl = analyze_part(load_part(stl_path))
    assert an_stl.pmi.has_pmi is False


# ---------------------------------------------------------------------------
# 4. Setup Sheet Localization (en|ru) & Print Variants (a4_portrait|a4_landscape)
# ---------------------------------------------------------------------------


def test_setup_sheet_localization_ru_en_and_paper_variants(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_sheet_i18n")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "fitting"})
    assert gen.status_code == 200
    plan = client.post(
        "/api/projects/plan",
        json={"part_id": gen.json()["part_id"], "machine_key": "haas_sl30", "postprocessor": "haas"},
    )
    pid = plan.json()["project_id"]
    assert client.post(f"/api/projects/{pid}/simulate").status_code == 200

    # Inject XSS payload into project name to verify full escaping across locales
    proj = client.get(f"/api/projects/{pid}").json()
    proj["name"] = 'Штуцер <script>alert("xss")</script>'
    assert client.put(f"/api/projects/{pid}", json=proj).status_code == 200

    # RU + A4 Portrait
    r_ru_port = client.get(f"/api/projects/{pid}/setup-sheet?format=html&lang=ru&paper=a4_portrait")
    assert r_ru_port.status_code == 200
    h_ru = r_ru_port.text
    assert '<html lang="ru">' in h_ru
    assert "size: A4 portrait;" in h_ru
    assert "Ведомость наладки ЧПУ" in h_ru
    assert "Ведомость инструмента и оснастки" in h_ru
    assert "Операционная карта" in h_ru
    assert "Контроль безопасности программы" in h_ru
    assert "Печать / Сохранить в PDF" in h_ru
    assert "<script>alert" not in h_ru
    assert "&lt;script&gt;alert" in h_ru
    assert _EXTERNAL_URL_RE.search(h_ru) is None
    assert "#ffffff" in h_ru.lower() and "#000000" in h_ru.lower()

    # EN + A4 Landscape
    r_en_land = client.get(f"/api/projects/{pid}/setup-sheet?format=html&lang=en&paper=a4_landscape")
    assert r_en_land.status_code == 200
    h_en = r_en_land.text
    assert '<html lang="en">' in h_en
    assert "size: A4 landscape;" in h_en
    assert "Tooling Setup List" in h_en
    assert "Operation Sheet" in h_en

    # JSON backwards compatibility with lang & paper query params
    r_json = client.get(f"/api/projects/{pid}/setup-sheet?format=json&lang=ru&paper=a4_portrait")
    assert r_json.status_code == 200
    parsed = SetupSheetData.model_validate(r_json.json())
    assert parsed.lang == "ru"
    assert parsed.paper == "a4_portrait"
    assert len(parsed.setups) == 2

    # Invalid lang / paper -> 422
    assert client.get(f"/api/projects/{pid}/setup-sheet?format=html&lang=de").status_code == 422
    assert client.get(f"/api/projects/{pid}/setup-sheet?format=html&paper=letter").status_code == 422


def test_studio_ui_v2_0_offline_controls_and_gantt_wiring() -> None:
    index_html = (_REPO_ROOT / "frontend/index.html").read_text(encoding="utf-8")
    panels_js = (_REPO_ROOT / "frontend/js/panels.js").read_text(encoding="utf-8")
    main_js = (_REPO_ROOT / "frontend/js/main.js").read_text(encoding="utf-8")
    styles_css = (_REPO_ROOT / "frontend/styles.css").read_text(encoding="utf-8")

    for content in (index_html, panels_js, main_js, styles_css):
        assert _EXTERNAL_URL_RE.search(content) is None

    assert 'id="sheetLangSelect"' in index_html
    assert 'id="sheetPaperSelect"' in index_html
    assert "/multichannel/" in main_js
    assert "multichannelGanttCard" in panels_js
    assert "Dual-Turret Gantt" in panels_js
    assert ".gantt-track" in styles_css


# ---------------------------------------------------------------------------
# 5. Hardening Regression Tests (Oriented Spindle Head, B_HEAD_TURNMILL,
#    In-Segment 5-Axis Subdivision, Canned-Cycle Gantt, Sub-Spindle Crash,
#    STEP AP242 Lexer/INCH/FP Guards, Setup Sheet Malformed PMI XSS)
# ---------------------------------------------------------------------------


def test_5axis_oriented_spindle_head_and_b_head_turnmill_and_in_segment_subdivision() -> None:
    """Verify oriented spindle head capsule (no AABB false positives/negatives), B_HEAD_TURNMILL IK/FK, and thin-clamp subdivision."""
    # 1. Oriented spindle head capsule at 60 deg tilt toward +X
    ax60 = (0.8660254, 0.0, 0.5)
    tip = (0.0, 0.0, 20.0)
    wall_in_tilted_path = [BoxFixture(name="side_wall", bmin=(125.0, -25.0, 80.0), bmax=(160.0, 25.0, 115.0))]
    fv1, fi1 = boxes_to_mesh(wall_in_tilted_path)
    hit1, pen1, code1 = evaluate_tool_assembly_clearance(
        tip, ax60, fix_bvh=_rust_sim.TriangleBvh(fv1, fi1), check_spindle_head=True
    )
    assert hit1 and pen1 > 0.5 and code1 == "SPINDLE_HEAD_FIXTURE_COLLISION"

    overhead_clear_box = [BoxFixture(name="overhead_box", bmin=(55.0, -20.0, 120.0), bmax=(80.0, 20.0, 140.0))]
    fv2, fi2 = boxes_to_mesh(overhead_clear_box)
    hit2, _, _ = evaluate_tool_assembly_clearance(
        tip, ax60, fix_bvh=_rust_sim.TriangleBvh(fv2, fi2), check_spindle_head=True
    )
    assert not hit2, "Tilted spindle head should not trigger false positive against overhead box"

    # 2. B_HEAD_TURNMILL asymmetric limits (Mazak Integrex i-200: b in [-30, 210]) + round-trip FK
    mazak = get_machine_profile("mazak_integrex_i200")
    target_vec = (-0.70710678, 0.0, 0.70710678)
    a_v, b_v, c_v, ok = solve_5axis_ik_within_limits(target_vec, mazak, 0.0, 0.0, 0.0)
    assert ok and a_v is None and b_v is not None
    assert mazak.axis_limits.b_min <= b_v <= mazak.axis_limits.b_max
    fk_vec = forward_tool_axis(0.0, b_v, c_v, "B_HEAD_TURNMILL")
    assert fk_vec[0] == pytest.approx(target_vec[0], abs=1e-3)
    assert fk_vec[1] == pytest.approx(target_vec[1], abs=1e-3)
    assert fk_vec[2] == pytest.approx(target_vec[2], abs=1e-3)

    # 3. Long 5-axis linear move past a narrow middle clamp: must subdivide & eliminate in-segment BVH collision
    mach = get_machine_profile("dmu50_5axis")
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="setup_subdiv",
        name="Thin Clamp Subdivision",
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=30.0),
        fixture_boxes=[{"name": "mid_clamp", "bmin": [-5.0, -25.0, 50.0], "bmax": [5.0, 25.0, 90.0]}],
    )
    raw_tp = OperationToolpath(
        operation_id="op_long",
        operation_name="Long Pass Past Mid Clamp",
        operation_kind="mill_5axis_surface",
        tool_id=bm.id,
        tool_number=bm.number,
        tool_offset=bm.offset,
        live_tool=True,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=bm.offset),
            ToolpathBlock(
                motion=MotionType.LINEAR, x=-35.0, y=0.0, z=20.0, a=0.0, c=0.0, tool_axis=(0.0, 0.0, 1.0), feed=500.0, live_tool=True
            ),
            ToolpathBlock(
                motion=MotionType.LINEAR, x=35.0, y=0.0, z=20.0, a=0.0, c=0.0, tool_axis=(0.0, 0.0, 1.0), feed=500.0, live_tool=True
            ),
            ToolpathBlock(motion=MotionType.RTCP_OFF),
        ],
    )
    proj = ProjectSpec(name="Subdiv5X", machine_key="dmu50_5axis", tools=tools, setups=[setup])
    sim_before = simulate_setup(
        setup,
        SetupToolpath(setup_id=setup.id, setup_name=setup.name, operations=[raw_tp]),
        proj,
        mach,
        include_mesh=False,
        use_volumetric_ipw=True,
    )
    assert any(c.code == "HOLDER_FIXTURE_COLLISION" for c in sim_before.collisions)

    opt_tp, rep = optimize_5axis_tool_axes(
        raw_tp,
        setup,
        bm,
        mach,
        config=ToolAxisOptimizationConfig(max_tilt_change_deg=65.0, safety_margin_mm=1.0, smoothing_passes=3),
    )
    assert rep.blocks_checked > 2
    assert rep.collision_fixes > 0
    assert rep.remaining_collisions == 0

    sim_after = simulate_setup(
        setup,
        SetupToolpath(setup_id=setup.id, setup_name=setup.name, operations=[opt_tp]),
        proj,
        mach,
        include_mesh=False,
        use_volumetric_ipw=True,
    )
    assert sim_after.collision_free, f"Subdivided 5-axis path still collided: {sim_after.collisions}"


def test_multichannel_gantt_canned_cycles_and_subspindle_waitm_guard() -> None:
    """Verify G71/G76/G84 timing in dual-turret Gantt and sub-spindle W-axis crash detection before vs after WAITM."""
    mach = get_machine_profile("dual_turret_subspindle")
    tools = default_turnmill_tool_library()
    t0 = tools[0]
    setup = SetupSpec(
        id="setup_cycles",
        name="Canned Cycles Dual Channel",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=70.0),
        wcs=WorkpieceCoordinateSystem(code="G54", part_z_length=60.0, chuck_z_limit=-58.0),
    )

    # 1. Canned cycles (G71 ROUGH_CYCLE, G76 THREAD_PASS, G84 TAP_CYCLE) must produce timed segments & speedup
    stp_cycles = SetupToolpath(
        setup_id=setup.id,
        setup_name=setup.name,
        program_number=7201,
        operations=[
            OperationToolpath(
                operation_id="op_ch1_cycles",
                operation_name="CH1 G71 + G76",
                operation_kind="lathe_od_rough",
                tool_id=t0.id,
                tool_number=t0.number,
                tool_offset=t0.offset,
                channel=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200.0, channel=1),
                    ToolpathBlock(
                        motion=MotionType.ROUGH_CYCLE,
                        channel=1,
                        rough_cycle=CycleRoughTurnData(
                            depth_of_cut=1.5,
                            retract=1.0,
                            allowance_x=0.3,
                            allowance_z=0.1,
                            feed=0.25,
                            profile_points=[(20.0, 0.0), (15.0, -30.0)],
                        ),
                    ),
                    ToolpathBlock(
                        motion=MotionType.THREAD_PASS,
                        channel=1,
                        thread_cycle=CycleThreadData(
                            major_diameter=20.0,
                            minor_diameter=18.0,
                            pitch=1.5,
                            z_start=2.0,
                            z_end=-25.0,
                            depth=1.0,
                            spring_passes=2,
                            use_g76=True,
                        ),
                    ),
                ],
            ),
            OperationToolpath(
                operation_id="op_ch2_tap",
                operation_name="CH2 Rigid Tap",
                operation_kind="lathe_tap",
                tool_id=t0.id,
                tool_number=t0.number,
                tool_offset=t0.offset,
                channel=2,
                blocks=[
                    ToolpathBlock(
                        motion=MotionType.TAP_CYCLE,
                        channel=2,
                        tap_cycle=CycleTapData(z_bottom=-20.0, r_plane=5.0, pitch=1.5, rpm=400),
                    ),
                ],
            ),
        ],
    )
    g_cyc = simulate_dual_turret_gantt(stp_cycles, machine=mach, setup=setup)
    assert g_cyc.is_multichannel
    assert g_cyc.ch1_active_sec > 5.0
    assert g_cyc.ch2_active_sec > 2.0
    assert g_cyc.speedup_ratio > 1.05
    assert len(g_cyc.segments) >= 12

    # 2. Unsynchronized sub-spindle W-axis advance crashes into active CH1 tool -> WAITM barrier eliminates it
    def _make_subspindle_setup(with_waitm: bool) -> SetupToolpath:
        ch1_blocks = [
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200.0, channel=1),
            ToolpathBlock(motion=MotionType.RAPID, x=18.0, z=2.0, channel=1),
            ToolpathBlock(motion=MotionType.LINEAR, x=18.0, z=-15.0, feed=0.2, feed_mode="G99", channel=1),
            ToolpathBlock(motion=MotionType.RAPID, x=120.0, z=120.0, channel=1),
        ]
        ch2_blocks: list[ToolpathBlock] = []
        if with_waitm:
            ch1_blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=88, channel=1))
            ch2_blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=88, channel=2))
        ch2_blocks.extend(
            [
                ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="sync_on", spindle_speed=800.0, channel=2),
                ToolpathBlock(motion=MotionType.RAPID, w=60.0, channel=2),
                ToolpathBlock(motion=MotionType.LINEAR, w=5.0, feed=600.0, feed_mode="G98", channel=2),
                ToolpathBlock(motion=MotionType.RAPID, w=220.0, channel=2),
            ]
        )
        return SetupToolpath(
            setup_id="setup_sub_guard",
            setup_name="Subspindle Guard",
            program_number=7202,
            operations=[
                OperationToolpath(
                    operation_id="op_ch1_turn",
                    operation_name="CH1 Turn",
                    operation_kind="lathe_od_rough",
                    tool_id=t0.id,
                    tool_number=t0.number,
                    tool_offset=t0.offset,
                    channel=1,
                    blocks=ch1_blocks,
                ),
                OperationToolpath(
                    operation_id="op_ch2_sub",
                    operation_name="CH2 Subspindle Transfer",
                    operation_kind="lathe_subspindle_transfer",
                    tool_id=t0.id,
                    tool_number=t0.number,
                    tool_offset=t0.offset,
                    channel=2,
                    blocks=ch2_blocks,
                ),
            ],
        )

    g_unsafe = simulate_dual_turret_gantt(_make_subspindle_setup(with_waitm=False), machine=mach, setup=setup)
    assert not g_unsafe.interference_free
    assert any(h.code == "TURRET_TO_TURRET_COLLISION" for h in g_unsafe.interferences)

    g_safe = simulate_dual_turret_gantt(_make_subspindle_setup(with_waitm=True), machine=mach, setup=setup)
    assert g_safe.interference_free, f"Expected 0 interferences after WAITM sync: {g_safe.interferences}"


def test_step_pmi_hardening_and_setup_sheet_malformed_pmi_xss(tmp_path: Path) -> None:
    """Verify STEP lexer handles semicolons in quotes, rejects ISO fit false positives, converts INCH->mm, and Setup Sheet escapes malformed PMI."""
    step_edge = tmp_path / "edge_pmi.step"
    step_edge.write_text(
        """ISO-10303-21;
HEADER;
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1=PROPERTY_DEFINITION('Material','Steel 45 M8',#10);
#2=DESCRIPTIVE_REPRESENTATION_ITEM('Doc','Sheet 2026 A4');
#3=TEXT_LITERAL('Bore','Ø20H7');
#4=TEXT_LITERAL('Note','Finish (A); Ra 0.8');
#5=DATUM('Datum A','Primary ''quoted'' axis',#1,.F.,'A');
ENDSEC;
END-ISO-10303-21;""",
        encoding="utf-8",
    )
    pmi = extract_step_pmi(step_edge)
    assert [(d.nominal_mm, d.fit_class) for d in pmi.dimensional_tolerances] == [(20.0, "H7")]
    assert [(f.parameter, f.value_um) for f in pmi.surface_finishes] == [("Ra", 0.8)]
    assert [d.label for d in pmi.datums] == ["A"]

    step_inch = tmp_path / "inch_pmi.step"
    step_inch.write_text(
        """ISO-10303-21;
HEADER;
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#10=(CONVERSION_BASED_UNIT('INCH',#11) LENGTH_UNIT() NAMED_UNIT(#12));
#20=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.001),#10);
#21=FLATNESS_TOLERANCE('Flat',#20,#30);
ENDSEC;
END-ISO-10303-21;""",
        encoding="utf-8",
    )
    pmi_in = extract_step_pmi(step_inch)
    assert len(pmi_in.geometric_tolerances) == 1
    assert pmi_in.geometric_tolerances[0].value_mm == pytest.approx(0.0254, abs=1e-5)

    # Setup 2 in auto-planner also inherits PMI allowances & finish feed override
    raw_step = generate_fitting_step(tmp_path / "fit_s2.step", FittingParams())
    pmi_step = _inject_ap242_pmi_into_step(raw_step, tmp_path / "fit_s2_pmi.step")
    proj_pmi = build_auto_project(analyze_part(load_part(pmi_step)), part_file=str(pmi_step), machine_key="haas_sl30")
    u2_rough = next(o for o in proj_pmi.setups[1].operations if o.kind == OperationKind.LATHE_OD_ROUGH)
    u2_finish = next(o for o in proj_pmi.setups[1].operations if o.kind == OperationKind.LATHE_OD_FINISH)
    assert u2_rough.params["allowance_x"] == pytest.approx(0.2, abs=1e-3)
    assert u2_finish.params.get("pmi_target_ra_um") == pytest.approx(0.8, abs=1e-3)
    assert u2_finish.params.get("feed_override") is not None

    # Setup Sheet safely handles malformed/XSS string values inside metadata.pmi_summary without 500 crash
    proj_bad = ProjectSpec(
        name="BadPMI",
        machine_key="haas_sl30",
        tools=default_turnmill_tool_library(),
        setups=[SetupSpec(id="s1", name="S1", stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=50.0))],
        metadata={
            "pmi_summary": {
                "has_pmi": True,
                "schema_protocol": '<img src=x onerror="alert(1)">',
                "tightest_tolerance_mm": "<script>alert(1)</script>",
                "finest_ra_um": "<b>0.8</b>",
                "datums": [{"label": "A<script>"}],
            }
        },
    )
    html_ru = generate_setup_sheet_html(proj_bad, {}, lang="ru", paper="a4_portrait")
    assert "<script>alert(1)</script>" not in html_ru
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_ru
    assert 'onerror="alert(1)"' not in html_ru
    assert "Цилиндр" in html_ru
    assert "мм" in html_ru

