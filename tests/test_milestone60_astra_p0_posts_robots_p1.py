"""Milestone 60 PR #2 regression & negative-audit tests (P0-09..P0-16 and P1-01..P1-19).

Verifies:
- P0-09: Haas/Fanuc/Mazak/Okuma/Syntec/BaltSystem G84 tapping feed (G94 pitch*RPM vs G95 pitch), X/Y hole coords, H-offset
- P0-10: Mandatory G93 -> G94 feed mode restoration before canned cycles on all 8 ISO postprocessors
- P0-11: 5-axis singularity avoidance preserves tool orientation outside polar cone & FK-syncs tool_axis inside cone
- P0-12: Swiss-Type parting completion barrier before sub-spindle sync-off/retract, cut-only verification & rechuck emission
- P0-13: 6-DOF robot wrist J5 singularity damping uses SO(3) log error & rejects 180-deg orientation flips
- P0-14: All 5 robot postprocessors emit 2-axis positioner E1/E2 axes
- P0-15: All 5 robot postprocessors reject unreachable trajectories (ValueError)
- P0-16: Boring bar clearance strictly blocks shank/bore interference & insufficient clearance by default (D12 in D10)
- P1-01..P1-19: Impossible arc rejection, expanded Macro B ISO check, 5X BC kinematics, G91 rotary, G20 inches,
  G53/G28 modeling, G91 G81 L-repeats, G71 multi-pass roughing + allowance, Fanuc G76 threading, persisted trim +
  cache invalidation, large pocket adaptive ring limit, DropCutter negative-Z z_floor, topological blind hole &
  measured offset, horizontal/bottom hole cap placement, DXF INSUNITS + bulge arcs, Wire EDM arc-length glue tabs,
  WAAM bead-overlap geometric check, 180-deg matrix_to_rotvec accuracy, and lathe dexel 0.4 mm rapid-in-stock detection.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import ezdxf
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from opencam.cam.five_axis_pro import apply_singularity_avoidance
from opencam.cam.milling import generate_2d_pocket_toolpath, generate_3d_dropcutter_toolpath
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss, simulate_swiss_multichannel
from opencam.cam.turning import check_boring_bar_clearance, generate_id_bore_toolpath
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis, simulate_wire_edm_3d
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_dxf_contours, load_step
from opencam.models.cldata import (
    CycleDrillData,
    CycleRoughTurnData,
    CycleTapData,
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
)
from opencam.models.tools import default_turnmill_tool_library
from opencam.postprocessors import get_postprocessor, verify_iso6983
from opencam.robotics.kinematics import (
    ExternalAxesConfig,
    RobotPose,
    _rotation_error_deg,
    forward_kinematics,
    get_robot_spec,
    matrix_to_euler_zyx,
    matrix_to_rotvec,
    plan_robot_joint_trajectory,
)
from opencam.robotics.postprocessors import postprocess_robot_trajectory
from opencam.robotics.waam import WaamThermalOverhangSpec, plan_waam_thermal_and_overhang
from opencam.service import OpenCAMService
from opencam.simulation.cimco_light import CimcoInspectSpec, inspect_external_nc
from opencam.simulation.engine import simulate_setup
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic


# ---------------------------------------------------------------------------
# P0-09: Haas & ISO G84 feed (G94 vs G95), X/Y coordinates, explicit H-offset
# ---------------------------------------------------------------------------
def test_p0_09_haas_and_iso_g84_feed_xy_and_h_offset() -> None:
    machine = get_machine_profile("haas_vf2_mill")
    op_g94 = OperationToolpath(
        operation_id="op_tap_g94",
        operation_name="Rigid Tap M8x1.25",
        operation_kind="drill",
        tool_id="T02",
        tool_number=2,
        tool_offset=7,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=7),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=400, spindle_dir="CW"),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=5.0, feed=100.0, feed_mode="G94"),
            ToolpathBlock(
                motion=MotionType.TAP_CYCLE,
                x=20.0,
                y=15.0,
                tap_cycle=CycleTapData(z_bottom=-12.0, r_plane=5.0, pitch=1.25, rpm=400),
            ),
        ],
    )
    stp = SetupToolpath(setup_id="s1", setup_name="S1", program_number=6009, operations=[op_g94])
    nc_haas = get_postprocessor("haas").post_process(stp, machine)
    assert "G43 H07" in nc_haas
    assert "G84 X20. Y15. Z-12. R5. F500." in nc_haas
    assert "G49" in nc_haas
    assert verify_iso6983(nc_haas, "haas").valid

    # Verify G95 (mm/rev) emits raw pitch F1.25
    op_g95 = op_g94.model_copy(deep=True)
    op_g95.blocks[3].feed_mode = "G95"
    op_g95.blocks[4].feed_mode = "G95"
    stp95 = SetupToolpath(setup_id="s1", setup_name="S1", program_number=6010, operations=[op_g95])
    nc_haas_95 = get_postprocessor("haas").post_process(stp95, machine)
    assert "G84 X20. Y15. Z-12. R5. F1.25" in nc_haas_95

    for key in ("fanuc", "mazak", "okuma", "syntec", "baltsystem"):
        nc = get_postprocessor(key).post_process(stp, machine)
        assert "X20." in nc and "Y15." in nc and "F500." in nc, f"{key} missing X/Y/F500 in G84"


# ---------------------------------------------------------------------------
# P0-10: G93 -> G94 cancellation before canned cycles on all 8 ISO posts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "post_key",
    ["fanuc", "haas", "sinumerik", "mazak", "okuma", "brother", "syntec", "baltsystem"],
)
def test_p0_10_g93_restored_to_g94_before_canned_cycles_all_8_iso_posts(post_key: str) -> None:
    machine = get_machine_profile("haas_vf2_mill")
    op = OperationToolpath(
        operation_id="op_g93_cyc",
        operation_name="G93 then Drill and Tap",
        operation_kind="drill",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1500, spindle_dir="CW"),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=5.0, feed=100.0, feed_mode="G93"),
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                x=20.0,
                y=15.0,
                drill_cycle=CycleDrillData(z_bottom=-12.0, r_plane=3.0, peck_q=5.0, feed=100.0),
            ),
            ToolpathBlock(motion=MotionType.LINEAR, x=25.0, feed=80.0, feed_mode="G93"),
            ToolpathBlock(
                motion=MotionType.TAP_CYCLE,
                x=30.0,
                y=15.0,
                tap_cycle=CycleTapData(z_bottom=-10.0, r_plane=3.0, pitch=1.25, rpm=400),
            ),
            ToolpathBlock(motion=MotionType.RAPID, z=15.0),
        ],
    )
    stp = SetupToolpath(setup_id="s1", setup_name="S1", program_number=6011, operations=[op])
    nc = get_postprocessor(post_key).post_process(stp, machine)
    lines = [ln.strip() for ln in nc.splitlines()]

    # Track modal G93 state line-by-line: G93 must NEVER be active on a drill/tap cycle line
    g93_active = False
    cycle_hits = 0
    for ln in lines:
        if re.search(r"\bG93\b", ln):
            g93_active = True
        if re.search(r"\bG94\b", ln):
            g93_active = False
        if any(tok in ln for tok in ("G81", "G83", "G84", "G74", "G77", "CYCLE83", "CYCLE84")):
            cycle_hits += 1
            assert not g93_active, f"{post_key}: G93 still active on canned cycle line: {ln}"
    assert cycle_hits >= 2, f"{post_key}: expected >= 2 canned cycle lines"


# ---------------------------------------------------------------------------
# P0-11: 5-axis singularity avoidance outside pole cone & FK consistency
# ---------------------------------------------------------------------------
def test_p0_11_five_axis_singularity_preserves_orientation_outside_pole_cone() -> None:
    s60 = math.sin(math.radians(60.0))
    c60 = math.cos(math.radians(60.0))
    blocks = [
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=0.0,
            y=0.0,
            z=0.0,
            b=60.0,
            c=0.0,
            tool_axis=(round(s60, 6), 0.0, round(c60, 6)),
        ),
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=10.0,
            y=0.0,
            z=0.0,
            b=60.0,
            c=180.0,
            tool_axis=(round(-s60, 6), 0.0, round(c60, 6)),
        ),
    ]
    out, stats = apply_singularity_avoidance(blocks, singularity_cone_deg=3.0, max_c_step_deg=12.0)
    # Outside pole cone (|B|=60 deg >> 3 deg), C must stay +/-180 deg (exact geometric orientation!)
    assert stats.singular_points_smoothed == 0
    assert abs(abs(out[1].c) - 180.0) < 1e-3
    assert abs(out[1].tool_axis[0] - (-s60)) < 1e-5

    # Inside pole cone (|B|=1 deg < 3 deg), damped C MUST update tool_axis via FK so angles & vector agree
    pole_blocks = [
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=0.0, b=1.0, c=0.0, tool_axis=(math.sin(math.radians(1.0)), 0.0, math.cos(math.radians(1.0)))),
        ToolpathBlock(motion=MotionType.LINEAR, x=5.0, y=0.0, z=0.0, b=1.0, c=170.0, tool_axis=(-math.sin(math.radians(1.0)), 0.0, math.cos(math.radians(1.0)))),
    ]
    out_p, stats_p = apply_singularity_avoidance(pole_blocks, singularity_cone_deg=3.0, max_c_step_deg=10.0)
    assert stats_p.singular_points_smoothed == 1
    assert out_p[1].c is not None and out_p[1].tool_axis is not None
    sb = math.sin(math.radians(1.0))
    cb = math.cos(math.radians(1.0))
    cr = math.radians(out_p[1].c)
    expected_ax = (sb * math.cos(cr), sb * math.sin(cr), cb)
    dot = sum(a * b for a, b in zip(out_p[1].tool_axis, expected_ax))
    assert dot > 0.999999


# ---------------------------------------------------------------------------
# P0-12: Swiss-Type parting completion barrier, cut check & rechuck fidelity
# ---------------------------------------------------------------------------
def test_p0_12_swiss_parting_sync_order_and_rechuck_emission() -> None:
    res = plan_and_post_swiss(SwissPartSpec(), machine_key="citizen_l20_xii")
    assert res.verification.valid is True
    assert res.multichannel_sim.sub_spindle_pickoff_verified is True
    assert 35 in res.multichannel_sim.sync_marks_resolved

    # Removing the actual parting cutting move G01 X-0.8 must fail pickoff verification (T0500 alone is insufficient!)
    ch_no_cut = dict(res.channel_programs)
    ch_no_cut["$1"] = ch_no_cut["$1"].replace("G01 X-0.8 F0.045", "(REMOVED PARTING CUT)")
    sim_no_cut = simulate_swiss_multichannel(
        ch_no_cut,
        dialect="citizen",
        bar_diameter_mm=res.bar_diameter_mm,
        part_length_mm=res.part_length_mm,
    )
    assert sim_no_cut.sub_spindle_pickoff_verified is False

    # Removing barrier 35 causes premature CH2 sync-off before CH1 parting cut ends -> must fail!
    ch_premature = {k: "\n".join(ln for ln in v.splitlines() if "L35" not in ln) for k, v in res.channel_programs.items()}
    sim_pre = simulate_swiss_multichannel(
        ch_premature,
        dialect="citizen",
        bar_diameter_mm=res.bar_diameter_mm,
        part_length_mm=res.part_length_mm,
    )
    assert sim_pre.sub_spindle_pickoff_verified is False

    # Long part L=140 mm with max_stickout=40 mm -> 3 planned rechucks and all 3 W-40 commands actually emitted
    long_res = plan_and_post_swiss(
        SwissPartSpec(
            bar_diameter_mm=16.0,
            part_length_mm=140.0,
            guide_bushing_enabled=True,
            guide_bushing_max_stickout_mm=40.0,
        ),
        machine_key="citizen_l20_xii",
    )
    w_shifts = re.findall(r"\bG00\s+W-[0-9.]+", long_res.channel_programs["$1"])
    assert long_res.rechuck_count == 3
    assert len(w_shifts) == 3
    assert long_res.verification.valid is True


# ---------------------------------------------------------------------------
# P0-13, P0-14, P0-15, P1-18: Robotics J5 180-deg, E1/E2 positioner, unreachable block, rotvec
# ---------------------------------------------------------------------------
def test_p0_13_and_p1_18_robot_j5_singularity_no_180_flip_and_rotvec_accuracy() -> None:
    # P1-18: 180-deg rotation vectors must match SciPy across all octants/planes
    for axis in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, -1), (1, 0, -1), (0, -3, 2), (1, 2, -3)]:
        u = np.array(axis, dtype=float)
        u /= np.linalg.norm(u)
        R = Rotation.from_rotvec(u * math.pi).as_matrix()
        rv = np.array(matrix_to_rotvec(R))
        R_rec = Rotation.from_rotvec(rv).as_matrix()
        assert _rotation_error_deg(R, R_rec) < 1e-4

    # P0-13: KUKA KR60-3 J5=8 deg with J6 0 -> 180 deg must not leave 180-deg orientation error
    rob = get_robot_spec("kuka_kr60_3")
    poses = []
    targets = []
    for q in ([0.0, -30.0, 20.0, 20.0, 8.0, 0.0], [0.0, -30.0, 20.0, 20.0, 8.0, 180.0]):
        T, _ = forward_kinematics(rob, q, tool_length_mm=140.0)
        targets.append(T)
        rx, ry, rz = matrix_to_euler_zyx(T[:3, :3])
        poses.append(RobotPose(x=float(T[0, 3]), y=float(T[1, 3]), z=float(T[2, 3]), rx_deg=rx, ry_deg=ry, rz_deg=rz))

    traj = plan_robot_joint_trajectory(
        "kuka_kr60_3",
        poses,
        tool_length_mm=140.0,
        optimize_redundancy=False,
        avoid_singularities=True,
    )
    assert traj.all_reachable is True
    T_out, _ = forward_kinematics(rob, traj.waypoints[1].joints_deg, tool_length_mm=140.0)
    pos_err = float(np.linalg.norm(T_out[:3, 3] - targets[1][:3, 3]))
    ori_err = _rotation_error_deg(T_out[:3, :3], targets[1][:3, :3])
    assert pos_err < 0.5, f"TCP position error too large: {pos_err} mm"
    assert ori_err < 1.0, f"TCP orientation flipped in J5 zone: {ori_err} deg"


@pytest.mark.parametrize("dialect", ["krl", "rapid", "fanuc_ls", "inform", "urscript"])
def test_p0_14_and_p0_15_all_5_robot_posts_emit_positioner_and_reject_unreachable(dialect: str) -> None:
    # P0-14: 2-axis positioner E1 tilt 20->25, E2 30->35 must appear in every robot post output
    ext = ExternalAxesConfig(positioner_enabled=True)
    poses_pos = [
        RobotPose(x=0.0, y=0.0, z=50.0, rx_deg=180.0, ry_deg=0.0, rz_deg=0.0, e1_tilt_deg=20.0, e2_deg=30.0),
        RobotPose(x=20.0, y=0.0, z=50.0, rx_deg=180.0, ry_deg=0.0, rz_deg=0.0, e1_tilt_deg=25.0, e2_deg=35.0),
    ]
    traj_pos = plan_robot_joint_trajectory("kuka_kr60_3", poses_pos, external_axes=ext, tool_length_mm=140.0)
    assert traj_pos.all_reachable is True
    out = postprocess_robot_trajectory("kuka_kr60_3", traj_pos, poses_pos, dialect=dialect)
    assert out.verification.valid is True
    combined_code = "\n".join(out.files.values())
    for val_tok in ("20.0", "25.0", "30.0", "35.0"):
        assert val_tok in combined_code, f"{dialect} dropped 2-axis positioner value {val_tok}"

    # P0-15: unreachable waypoint X=9999 must be strictly rejected by all 5 robot posts
    rob = get_robot_spec("kuka_kr60_3")
    T0, _ = forward_kinematics(rob, [0.0, -30.0, 20.0, 0.0, 45.0, 0.0], tool_length_mm=140.0)
    rx0, ry0, rz0 = matrix_to_euler_zyx(T0[:3, :3])
    poses_bad = [
        RobotPose(x=float(T0[0, 3]), y=float(T0[1, 3]), z=float(T0[2, 3]), rx_deg=rx0, ry_deg=ry0, rz_deg=rz0),
        RobotPose(x=9999.0, y=0.0, z=500.0, rx_deg=180.0, ry_deg=0.0, rz_deg=0.0),
    ]
    traj_bad = plan_robot_joint_trajectory("kuka_kr60_3", poses_bad, tool_length_mm=140.0)
    assert traj_bad.all_reachable is False
    with pytest.raises(ValueError, match="unreachable"):
        postprocess_robot_trajectory("kuka_kr60_3", traj_bad, poses_bad, dialect=dialect)


# ---------------------------------------------------------------------------
# P0-16: Boring bar D12 strictly blocked from entering D10 bore (and tight D13)
# ---------------------------------------------------------------------------
def test_p0_16_boring_bar_d12_strictly_blocked_in_d10_and_tight_bore() -> None:
    tools = default_turnmill_tool_library()
    bar_d12 = next(t for t in tools if t.id == "T09_BORING_12")
    setup = SetupSpec(
        id="s_bore_p016",
        name="Bore P0-16",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=40.0, material="steel_45"),
    )

    # Without explicit shank override, T09_BORING_12 MUST use its real 12 mm diameter and block D10 pilot bore
    rep = check_boring_bar_clearance(bar_d12, min_bore_diameter_mm=10.0, bore_depth_mm=20.0)
    assert rep["collision"] is True
    assert rep["shank_diameter_mm"] == 12.0

    op_d10 = OperationSpec(
        id="op_bore_d10",
        name="Bore D10->D18 with D12 bar",
        kind=OperationKind.LATHE_ID_BORE,
        tool_id=bar_d12.id,
        params={"pilot_diameter": 10.0, "target_diameter": 18.0, "z_end": -20.0},
    )
    with pytest.raises(ValueError, match="BORING_BAR_COLLISION"):
        generate_id_bore_toolpath(op_d10, setup, bar_d12)

    # Also block insufficient radial clearance: D12 bar in D13.0 pilot (0.5 mm < 0.75 mm required radial clearance)
    op_tight = OperationSpec(
        id="op_bore_d13",
        name="Bore D13->D18 with D12 bar",
        kind=OperationKind.LATHE_ID_BORE,
        tool_id=bar_d12.id,
        params={"pilot_diameter": 13.0, "target_diameter": 18.0, "z_end": -20.0},
    )
    with pytest.raises(ValueError, match="BORING_BAR"):
        generate_id_bore_toolpath(op_tight, setup, bar_d12)

    # Safe bore D16 -> D22 (2.0 mm radial clearance) succeeds cleanly
    op_ok = OperationSpec(
        id="op_bore_d16",
        name="Bore D16->D22 with D12 bar",
        kind=OperationKind.LATHE_ID_BORE,
        tool_id=bar_d12.id,
        params={"pilot_diameter": 16.0, "target_diameter": 22.0, "z_end": -20.0},
    )
    tp_ok = generate_id_bore_toolpath(op_ok, setup, bar_d12)
    assert len(tp_ok.blocks) > 6


# ---------------------------------------------------------------------------
# P1-01..P1-07, P1-09: G-code simulator & CIMCO Light fidelity
# ---------------------------------------------------------------------------
def test_p1_01_and_p1_02_impossible_arc_rejected_even_with_macro_b() -> None:
    bad_arc = "%\nO6101\nG17 G21 G90 G54\nG00 X0. Y0. Z10.\nG01 Z-2. F200.\nG02 X20. Y0. R3. F200.\nG00 Z10.\nM30\n%\n"
    res1 = inspect_external_nc(CimcoInspectSpec(gcode=bad_arc, filename="bad_arc.nc", run_tri_dexel=False))
    assert res1.valid is False
    assert res1.iso_valid is False

    # Adding an innocuous Macro B variable #100=1 MUST NOT mask the impossible arc error (P1-02)
    bad_macro = "%\nO6102\n#100=1\nG17 G21 G90 G54\nG00 X0. Y0. Z10.\nG01 Z-2. F200.\nG02 X20. Y0. R3. F200.\nG00 Z10.\nM30\n%\n"
    res2 = inspect_external_nc(CimcoInspectSpec(gcode=bad_macro, filename="bad_macro.nc", run_tri_dexel=False))
    assert res2.valid is False
    assert res2.iso_valid is False


def test_p1_03_to_p1_07_and_p1_09_gcode_simulator_kinematics_units_cycles() -> None:
    # P1-03: B90 C0 on BC_TABLE returns (1, 0, 0) instead of (0, 0, 1)
    sim_bc = simulate_gcode_kinematic(
        GCodeSimSpec(gcode="G90 G00 X0 Y0 Z10 B90 C0\nM30\n", kinematics="BC_TABLE", run_tri_dexel=False)
    )
    assert sim_bc.valid and len(sim_bc.frames) == 1
    assert abs(sim_bc.frames[0].tool_axis[0] - 1.0) < 1e-4
    assert abs(sim_bc.frames[0].tool_axis[2]) < 1e-4

    # P1-04: G91 incremental rotary A30 then G91 A5 -> A35
    sim_rot = simulate_gcode_kinematic(
        GCodeSimSpec(gcode="G90 G00 A30.\nG91 G01 A5. F500.\nM30\n", run_tri_dexel=False)
    )
    assert sim_rot.valid and abs(sim_rot.frames[-1].a_deg - 35.0) < 1e-3

    # P1-05: G20 inches X2 -> 50.8 mm
    sim_in = simulate_gcode_kinematic(
        GCodeSimSpec(gcode="G20 G90 G00 X0. Y0. Z1.\nG01 X2. F10.\nM30\n", run_tri_dexel=False)
    )
    assert sim_in.valid and abs(sim_in.frames[-1].x - 50.8) < 1e-3

    # P1-06: G53 & G28 are explicitly modeled (not silently skipped)
    sim_g53 = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode="G90 G00 X0 Y0 Z20\nG53 G00 X0 Y0 Z-5\nM30\n",
            stock_box=(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0),
            run_tri_dexel=True,
        )
    )
    assert len(sim_g53.frames) >= 2
    assert any(c.get("code") == "RAPID_IN_STOCK" for c in sim_g53.collisions)

    sim_g28 = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode="G90 G00 X0 Y0 Z20\nG90 G28 Z-5.\nM30\n",
            stock_box=(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0),
            run_tri_dexel=True,
        )
    )
    assert any(c.get("code") == "RAPID_IN_STOCK" for c in sim_g28.collisions)

    # P1-07: G91 G81 X1 R2 Z-4 L3 from Z10 executes 3 holes at X=1,2,3 with R=12 and bottom Z=8
    sim_l3 = simulate_gcode_kinematic(
        GCodeSimSpec(gcode="G90 G00 X0 Y0 Z10.\nG91 G81 X1. R2. Z-4. L3 F100.\nG80\nM30\n", run_tri_dexel=False)
    )
    drill_frames = [f for f in sim_l3.frames if f.motion == "cycle_drill"]
    assert len(drill_frames) == 3
    assert [round(f.x, 3) for f in drill_frames] == [1.0, 2.0, 3.0]
    assert all(abs(f.z - 8.0) < 1e-3 for f in drill_frames)

    # P1-09: Fanuc 2-line G76 is recognized and generates linear cutting passes (not rapid!)
    nc_g76 = "G18 G21 G90\nG00 X22. Z2.\nG76 P020060 Q100 R0.02\nG76 X18.5 Z-25. P1200 Q350 F1.5\nM30\n"
    sim_g76 = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_g76, dialect="fanuc", run_tri_dexel=False))
    assert "G76" in sim_g76.canned_cycles_detected
    lin_th = [f for f in sim_g76.frames if f.motion == "linear" and abs(f.z - (-25.0)) < 1e-2]
    assert len(lin_th) >= 3


# ---------------------------------------------------------------------------
# P1-08: G71 roughing simulation responds to allowance_x and depth_of_cut
# ---------------------------------------------------------------------------
def test_p1_08_g71_rough_cycle_simulates_passes_and_allowance() -> None:
    machine = get_machine_profile("fanuc_0itf_turnmill")
    setup = SetupSpec(
        id="s_g71",
        name="Lathe G71",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=50.0, material="steel_45"),
    )
    project = ProjectSpec(
        name="G71 Test",
        machine_key=machine.key,
        tools=default_turnmill_tool_library(),
        setups=[setup],
    )
    prof = [(12.0, 0.0), (12.0, -20.0), (18.0, -20.0), (18.0, -40.0)]

    def _run_g71(ap: float, ux: float) -> tuple[int, float]:
        op_tp = OperationToolpath(
            operation_id="op_g71",
            operation_name="G71 Rough",
            operation_kind="lathe_od_rough",
            tool_id="T03_OD_ROUGH",
            tool_number=3,
            tool_offset=3,
            blocks=[
                ToolpathBlock(
                    motion=MotionType.ROUGH_CYCLE,
                    rough_cycle=CycleRoughTurnData(
                        depth_of_cut=ap,
                        retract=0.6,
                        allowance_x=ux,
                        allowance_z=0.1,
                        feed=0.25,
                        profile_points=prof,
                    ),
                )
            ],
        )
        stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=6108, operations=[op_tp])
        sim = simulate_setup(setup, stp, project, machine, include_mesh=False)
        return len(sim.frames), sim.removal_percent

    f_ap1_u0, pct_u0 = _run_g71(ap=1.0, ux=0.0)
    f_ap2_u0, _ = _run_g71(ap=2.0, ux=0.0)
    _, pct_u2 = _run_g71(ap=1.0, ux=2.0)

    assert f_ap1_u0 > f_ap2_u0, "Smaller depth_of_cut must produce more roughing passes/frames"
    assert pct_u0 > pct_u2 + 0.5, "Larger radial allowance U must leave more material unremoved"


# ---------------------------------------------------------------------------
# P1-10: Trim edits persist across project save/regenerate & invalidate caches
# ---------------------------------------------------------------------------
def test_p1_10_trim_persists_and_invalidates_derived_caches(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    proj = ProjectSpec(
        name="Trim Persist",
        machine_key="haas_vf2_mill",
        tools=default_turnmill_tool_library(),
        setups=[
            SetupSpec(
                id="s1",
                name="S1",
                stock=StockSpec(kind=StockKind.BOX, length=80.0, width=80.0, height=20.0, material="aluminum_6061"),
                operations=[
                    OperationSpec(
                        id="op_p1",
                        name="Pocket",
                        kind=OperationKind.MILL_2D_POCKET,
                        tool_id="T05_ENDMILL_10",
                        params={"boundary": [(-25, -25), (25, -25), (25, 25), (-25, 25)], "z_top": 0.0, "z_bottom": -4.0, "z_step": 4.0},
                    )
                ],
            )
        ],
    )
    reg = svc.register_project(proj)
    pid = reg.project_id
    tp0 = svc.generate_toolpath(pid)
    n_before = tp0.setups[0].operations[0]["block_count"]
    svc.simulate(pid, include_mesh=False)
    assert "s1" in svc._projects[pid].simulations

    # Trim cutting indices 10..12
    trim_res = svc.trim_operation_toolpath_segments(pid, "s1", "op_p1", {"mode": "indices", "block_indices": [10, 11, 12]})
    assert trim_res["removed_blocks"] > 0
    n_trimmed = len(svc._projects[pid].toolpaths["s1"].operations[0].blocks)
    assert n_trimmed != n_before
    # Derived simulation cache MUST be invalidated immediately
    assert "s1" not in svc._projects[pid].simulations
    # Trim spec MUST be persisted in ProjectSpec operation params
    saved_proj = svc.get_project(pid)
    assert len(saved_proj.setups[0].operations[0].params.get("trim_specs", [])) == 1

    # Regenerating toolpath MUST keep the persisted trim result (same trimmed block count!)
    tp_regen = svc.generate_toolpath(pid)
    assert tp_regen.setups[0].operations[0]["block_count"] == n_trimmed


# ---------------------------------------------------------------------------
# P1-11 & P1-12: Large 200x200 pocket clears core & DropCutter reaches Z=-5
# ---------------------------------------------------------------------------
def test_p1_11_and_p1_12_large_pocket_and_negative_z_dropcutter() -> None:
    tools = default_turnmill_tool_library()
    em10 = next(t for t in tools if t.id == "T05_ENDMILL_10")
    setup = SetupSpec(
        id="s_mill",
        name="Mill",
        stock=StockSpec(kind=StockKind.BOX, length=240.0, width=240.0, height=30.0, material="aluminum_6061"),
    )
    op_pk = OperationSpec(
        id="op_big_pk",
        name="Big Pocket 200x200",
        kind=OperationKind.MILL_2D_POCKET,
        tool_id=em10.id,
        params={
            "boundary": [(-100, -100), (100, -100), (100, 100), (-100, 100)],
            "stepover": 1.0,
            "z_top": 0.0,
            "z_bottom": -5.0,
            "z_step": 5.0,
        },
    )
    tp_pk = generate_2d_pocket_toolpath(op_pk, setup, em10)
    cut_xy = [(b.x, b.y) for b in tp_pk.blocks if b.motion == MotionType.LINEAR and b.x is not None and b.y is not None]
    min_center_dist = min(math.hypot(x, y) for x, y in cut_xy)
    assert min_center_dist < 5.0, f"Pocket left unmachined core (min center dist={min_center_dist:.2f} mm)"
    assert not any("INCOMPLETE_POCKET_RING_LIMIT" in w for w in tp_pk.warnings)

    # Forced small max_rings MUST emit INCOMPLETE_POCKET_RING_LIMIT warning
    op_lim = op_pk.model_copy(update={"params": {**op_pk.params, "max_rings": 10}})
    tp_lim = generate_2d_pocket_toolpath(op_lim, setup, em10)
    assert any("INCOMPLETE_POCKET_RING_LIMIT" in w for w in tp_lim.warnings)

    # P1-12: Surface at Z=-5 (below origin_z=0) must be machined to Z ~ -4.95 by default (not clamped at Z=+0.05!)
    box = trimesh.creation.box(extents=(40.0, 40.0, 2.0))
    box.apply_translation([0.0, 0.0, -6.0])  # top face at Z = -5.0, bottom at Z = -7.0
    op_dc = OperationSpec(
        id="op_dc",
        name="3D DropCutter Z-5",
        kind=OperationKind.MILL_3D_DROPCUTTER,
        tool_id=em10.id,
        params={"stepover": 5.0, "sampling": 2.0},
    )
    tp_dc = generate_3d_dropcutter_toolpath(op_dc, setup, em10, box)
    cut_zs = [b.z for b in tp_dc.blocks if b.motion == MotionType.LINEAR and b.z is not None]
    assert min(cut_zs) < -4.5, f"DropCutter clamped above negative-Z surface: min_z={min(cut_zs)}"


# ---------------------------------------------------------------------------
# P1-13 & P1-14: Blind hole 9mm in 10mm plate + 0.2mm offset; horizontal & bottom caps
# ---------------------------------------------------------------------------
def test_p1_13_and_p1_14_blind_hole_offset_and_entry_hole_caps(tmp_path: Path) -> None:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    from opencam.cad.step_doctor import detect_and_cap_holes_step

    # P1-13: 10mm plate with 9mm deep blind hole offset by (0.2, 0.0)
    plate = BRepPrimAPI_MakeBox(gp_Pnt(-25.0, -25.0, 0.0), 50.0, 50.0, 10.0).Shape()
    blind_cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.2, 0.0, 1.0), gp_Dir(0.0, 0.0, 1.0)), 4.0, 12.0).Shape()
    part_blind = BRepAlgoAPI_Cut(plate, blind_cyl).Shape()
    stp_blind = tmp_path / "blind_9mm_offset02.step"
    w = STEPControl_Writer()
    w.Transfer(part_blind, STEPControl_AsIs)
    w.Write(str(stp_blind))

    loaded = load_step(stp_blind)
    an = analyze_part(loaded)
    assert len(an.holes) == 1
    h = an.holes[0]
    assert h.is_through is False, f"9mm blind hole in 10mm plate misclassified as through: {h}"
    assert abs(h.x - 0.2) < 0.02, f"0.2mm hole X offset was zeroed out: x={h.x}"

    # P1-14a: Horizontal through hole X[-20..+20] -> cap at entry face (|x| ~ 20), NOT at center (x=0)!
    block = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 30.0).Shape()
    horiz_hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-22.0, 0.0, 15.0), gp_Dir(1.0, 0.0, 0.0)), 5.0, 44.0).Shape()
    part_horiz = BRepAlgoAPI_Cut(block, horiz_hole).Shape()
    stp_h = tmp_path / "horiz_through_40mm.step"
    wh = STEPControl_Writer()
    wh.Transfer(part_horiz, STEPControl_AsIs)
    wh.Write(str(stp_h))
    rep_h = detect_and_cap_holes_step(stp_h, axis_filter="all")
    assert len(rep_h.caps) == 1
    assert rep_h.caps[0].kind == "through"
    assert abs(abs(rep_h.caps[0].center[0]) - 20.0) < 0.5, f"Horizontal cap placed at center instead of entry: {rep_h.caps[0]}"

    # P1-14b: Bottom-opening blind hole Z[0..8] in Z[0..15] plate -> cap at bottom entry Z~0, NOT blind bottom Z~8!
    plate15 = BRepPrimAPI_MakeBox(gp_Pnt(-25.0, -25.0, 0.0), 50.0, 50.0, 15.0).Shape()
    bot_hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 9.0).Shape()
    part_bot = BRepAlgoAPI_Cut(plate15, bot_hole).Shape()
    stp_b = tmp_path / "bottom_blind_hole.step"
    wb = STEPControl_Writer()
    wb.Transfer(part_bot, STEPControl_AsIs)
    wb.Write(str(stp_b))
    rep_b = detect_and_cap_holes_step(stp_b, axis_filter="z_only")
    assert len(rep_b.caps) == 1
    assert rep_b.caps[0].kind == "blind"
    assert abs(rep_b.caps[0].center[2] - 0.0) < 0.5, f"Bottom-blind cap placed near blind bottom instead of Z=0 entry: {rep_b.caps[0]}"


# ---------------------------------------------------------------------------
# P1-15: DXF INSUNITS (inches -> mm) and LWPOLYLINE bulge arc tessellation
# ---------------------------------------------------------------------------
def test_p1_15_dxf_insunits_inches_and_bulge_semicircle(tmp_path: Path) -> None:
    dxf_path = tmp_path / "inch_semicircle.dxf"
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 1  # Inches
    msp = doc.modelspace()
    msp.add_lwpolyline([(0.0, 0.0, 0.0, 0.0, 1.0), (2.0, 0.0, 0.0, 0.0, 0.0)], format="xyseb")
    doc.saveas(str(dxf_path))

    chains = load_dxf_contours(dxf_path, arc_step_deg=5.0)
    assert len(chains) == 1
    pts = chains[0]
    assert len(pts) >= 20, f"Bulge semicircle was flattened to straight line: {len(pts)} pts"
    assert abs(pts[0][0] - 0.0) < 1e-3 and abs(pts[-1][0] - 50.8) < 1e-2
    # All points must lie on semicircle centered at (25.4, 0) with radius 25.4 mm
    radii = [math.hypot(px - 25.4, py - 0.0) for px, py in pts]
    assert max(abs(r - 25.4) for r in radii) < 0.05
    assert min(py for _, py in pts) < -25.0


# ---------------------------------------------------------------------------
# P1-16: Wire EDM glue tabs generate distinct executable NC intervals
# ---------------------------------------------------------------------------
def test_p1_16_wire_edm_glue_tabs_produce_distinct_nc_intervals() -> None:
    sq = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]
    r1 = generate_wire_edm_4axis(WireEdm4AxisSpec(lower_contour=sq, glue_tabs_count=1, tab_width_mm=0.3))
    r4 = generate_wire_edm_4axis(WireEdm4AxisSpec(lower_contour=sq, glue_tabs_count=4, tab_width_mm=7.0))
    exec1 = [ln for ln in r1.gcode.splitlines() if ln.strip() and not ln.strip().startswith("(")]
    exec4 = [ln for ln in r4.gcode.splitlines() if ln.strip() and not ln.strip().startswith("(")]
    assert exec1 != exec4, "1x0.3mm tab and 4x7mm tabs produced identical executable NC!"
    assert len(exec4) > len(exec1)

    sim4 = simulate_wire_edm_3d(WireEdm4AxisSpec(lower_contour=sq, glue_tabs_count=4, tab_width_mm=7.0))
    assert len(sim4.slug.glue_tabs) == 4


# ---------------------------------------------------------------------------
# P1-17: WAAM geometric bead overlap rejects detached layers + positioner vs head tilt NC
# ---------------------------------------------------------------------------
def test_p1_17_waam_geometric_bead_overlap_and_positioner_tilt_nc() -> None:
    res_bad = plan_waam_thermal_and_overhang(
        WaamThermalOverhangSpec(
            layers=5,
            layer_height_mm=2.2,
            bead_width_mm=1.0,
            wall_flare_angle_deg=45.0,
            max_overhang_deg=45.0,
            auto_5x_overhang_tilt=False,
        )
    )
    assert res_bad.support_free_ok is False, "Detached WAAM layers (step_r=2.2mm > bw=1.0mm) marked support_free_ok=True!"

    res_pos = plan_waam_thermal_and_overhang(
        WaamThermalOverhangSpec(layers=4, wall_flare_angle_deg=35.0, max_overhang_deg=20.0, use_positioner_tilt=True)
    )
    res_head = plan_waam_thermal_and_overhang(
        WaamThermalOverhangSpec(layers=4, wall_flare_angle_deg=35.0, max_overhang_deg=20.0, use_positioner_tilt=False)
    )
    assert res_pos.gcode != res_head.gcode
    assert "A" in res_pos.gcode and "B" in res_head.gcode


# ---------------------------------------------------------------------------
# P1-19: Rust LatheDexelStock catches 0.4 mm rapid-in-stock penetration
# ---------------------------------------------------------------------------
def test_p1_19_lathe_dexel_rapid_in_stock_04mm_detected() -> None:
    import json

    import opencam_sim as rs

    st = rs.LatheDexelStock(-50.0, 0.0, 10.0, 0.0, False, 100, 36, 0.0)
    st.apply_turning_segment(9.6, 5.0, 9.6, -20.0, 0.4, True, False, -45.0, "op_rapid", 1)
    cols = json.loads(st.collisions_json())
    assert len(cols) >= 1 and any(c.get("code") == "RAPID_IN_STOCK" for c in cols)
