"""Milestone 6 verification tests: TSP drilling, rapid compression, pocket linking & HSM corner fillets."""

from __future__ import annotations

import math

from opencam.cam import (
    PathOptimizerConfig,
    compress_redundant_rapids,
    link_pocket_layers,
    optimize_drill_order_tsp,
    optimize_setup_path,
    smooth_hsm_corners_fillet,
)
from opencam.models.cldata import (
    CycleDrillData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode


def _path_len(pts: list[tuple[float, float]], order: list[int]) -> float:
    tot = math.hypot(pts[order[0]][0], pts[order[0]][1])
    for i in range(len(order) - 1):
        tot += math.hypot(pts[order[i + 1]][0] - pts[order[i]][0], pts[order[i + 1]][1] - pts[order[i]][1])
    return tot


def test_tsp_drilling_reduces_travel_significantly() -> None:
    # Deliberately zigzagging worst-case hole list
    holes = [
        (0.0, 0.0), (100.0, 80.0), (10.0, 0.0), (95.0, 80.0),
        (20.0, 0.0), (90.0, 80.0), (30.0, 0.0), (85.0, 80.0),
    ]
    raw_len = _path_len(holes, list(range(len(holes))))
    perm = optimize_drill_order_tsp(holes, start_xy=(0.0, 0.0), two_opt=True)
    opt_len = _path_len(holes, perm)
    assert set(perm) == set(range(len(holes)))
    assert opt_len < raw_len * 0.55


def test_compress_rapids_and_link_pocket_layers() -> None:
    blocks = [
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, live_tool=True),  # duplicate
        ToolpathBlock(motion=MotionType.RAPID, x=10.0, y=0.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=20.0, y=5.0, live_tool=True),  # merges with previous
        ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=5.0, z=-5.0, feed=600.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),  # full retract -> should lower
        ToolpathBlock(motion=MotionType.RAPID, x=32.0, y=10.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=-5.0, live_tool=True),
    ]
    c_blocks, merged = compress_redundant_rapids(blocks)
    assert merged == 2
    assert len(c_blocks) == len(blocks) - 2

    l_blocks, shortened = link_pocket_layers(c_blocks, max_xy_mm=40.0, clearance_mm=2.0)
    assert shortened == 1
    assert any(b.motion == MotionType.RAPID and b.z == -3.0 for b in l_blocks)


def test_hsm_corner_fillet_valid_gcode_and_backplot() -> None:
    mach = get_machine_profile("haas_vf2_mill")
    raw_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=6000, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=-4.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=60.0, y=0.0, z=-4.0, feed=2400.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=60.0, y=40.0, z=-4.0, feed=2400.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=40.0, z=-4.0, feed=2400.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-4.0, feed=2400.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=20.0, live_tool=True),
    ]
    sm_blocks, n_sm = smooth_hsm_corners_fillet(raw_blocks, radius_mm=2.0)
    assert n_sm == 3

    op = OperationToolpath(
        operation_id="op_hsm",
        operation_name="01 Square Pocket",
        operation_kind="mill_pocket",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=sm_blocks,
    )
    stp = SetupToolpath(setup_id="s1", setup_name="S1", operations=[op])
    nc = get_postprocessor("fanuc").post_process(stp, mach)
    rep = verify_gcode(nc, dialect="fanuc", machine=mach)
    assert rep.valid, f"Fillet G-code invalid: {rep.issues}"
    bp = backplot_gcode(nc, dialect="fanuc", machine=mach)
    assert bp.valid, f"Fillet backplot invalid: {bp.issues}"
    assert bp.arcs_count == 3


def test_optimize_setup_path_faster_cycle_time() -> None:
    mach = get_machine_profile("haas_vf2_mill")
    holes = [
        (0.0, 0.0), (120.0, 90.0), (10.0, 0.0), (110.0, 90.0),
        (20.0, 0.0), (100.0, 90.0), (30.0, 0.0), (90.0, 90.0),
    ]
    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=3000, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0, live_tool=True),
    ]
    for hx, hy in holes:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                x=hx,
                y=hy,
                live_tool=True,
                drill_cycle=CycleDrillData(z_bottom=-12.0, r_plane=2.0, peck_q=6.0, feed=240.0),
            )
        )
    stp = SetupToolpath(
        setup_id="s_tsp",
        setup_name="TSP Drill",
        operations=[
            OperationToolpath(
                operation_id="op_d",
                operation_name="01 Drill",
                operation_kind="mill_drill",
                tool_id="t2",
                tool_number=2,
                tool_offset=2,
                live_tool=True,
                blocks=blocks,
            )
        ],
    )
    opt_stp, stats = optimize_setup_path(stp, config=PathOptimizerConfig(), machine=mach)
    assert stats.drill_holes_reordered == len(holes)
    assert stats.cycle_time_after_sec <= stats.cycle_time_before_sec
    assert stats.time_delta_pct <= 0.0
    assert len(opt_stp.operations[0].blocks) == len(blocks)


def test_path_optimizer_guards_modal_and_rotary_blocks() -> None:
    blocks = [
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, comment="KEEP_MARKER", live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=10.0, y=0.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=20.0, y=0.0, a=15.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=10.0, z=-5.0, feed=500.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=25.0, y=10.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=-5.0, live_tool=True),
    ]
    c_blocks, merged = compress_redundant_rapids(blocks)
    assert merged == 0
    assert any(b.comment == "KEEP_MARKER" for b in c_blocks)

    l_blocks, shortened = link_pocket_layers(c_blocks, max_xy_mm=40.0, clearance_mm=2.0, min_safe_z_mm=2.0)
    assert shortened == 1
    assert any(b.motion == MotionType.RAPID and b.z == 2.0 for b in l_blocks)


def test_hsm_corner_fillet_multi_dialect_and_real_flange() -> None:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from opencam.cam import build_auto_project, calculate_project
    from opencam.geometry import FlangeParams, analyze_part, generate_flange_step, load_part
    from opencam.simulation import simulate_setup

    raw_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=5000, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=-3.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=50.0, y=0.0, z=-3.0, feed=1800.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=50.0, y=30.0, z=-3.0, feed=1800.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=30.0, z=-3.0, feed=1800.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=20.0, live_tool=True),
    ]
    sm_blocks, n_sm = smooth_hsm_corners_fillet(raw_blocks, radius_mm=1.5)
    assert n_sm == 2
    op = OperationToolpath(
        operation_id="op_md",
        operation_name="01 Pocket",
        operation_kind="mill_pocket",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=sm_blocks,
    )
    stp = SetupToolpath(setup_id="s1", setup_name="S1", operations=[op])
    for dialect, mkey in [("baltsystem", "baltsystem_nc310_mill"), ("sinumerik", "dmu50_5axis")]:
        mach = get_machine_profile(mkey)
        nc = get_postprocessor(dialect).post_process(stp, mach)
        rep = verify_gcode(nc, dialect=dialect, machine=mach)
        assert rep.valid, f"{dialect} invalid: {rep.issues}"

    with TemporaryDirectory() as td:
        step_path = generate_flange_step(Path(td) / "flange.step", FlangeParams())
        loaded = load_part(step_path)
        afr = analyze_part(loaded)
        proj = build_auto_project(afr, part_file=str(step_path), machine_key="haas_vf2_mill", postprocessor="fanuc")
        tps = calculate_project(proj, mesh=loaded.mesh)
        mach = get_machine_profile("haas_vf2_mill")
        for s in proj.setups:
            opt_stp, st = optimize_setup_path(tps[s.id], config=PathOptimizerConfig(), machine=mach)
            assert st.cycle_time_after_sec <= st.cycle_time_before_sec + 1e-3
            sim = simulate_setup(s, opt_stp, proj, mach, include_mesh=False, n_z=80, n_theta=24)
            assert sim.collision_free, f"Collision after optimization: {sim.collisions}"
