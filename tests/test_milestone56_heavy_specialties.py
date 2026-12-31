"""Tests for Milestone OC-M56 (PR #1): Heavy Aerospace/Industrial Specialties.

Covers:
1. 5-Axis Turbine Impeller / Blisk with Splitter Blades, narrowed subchannel roughing,
   blade_flank/swarf finishing, hub finish, root fillet & Rust TriangleBvh + TriDexelStock audit.
2. 2-3CH Swiss-Type synchronous simulation: sub-spindle pickoff (M203/COUPON + W/B + clamp + part-off)
   with 3D LatheDexelStock IPW transfer CH1->CH2, physical guide-bushing deflection & clearance audit,
   and multi-channel sync-mark (WAITM/!L/M210) deadlock & channel-collision detection.
3. Complex Robotics on non-standard 6-8X DH kinematics (non-orthogonal axes, offset wrist, modified DH,
   custom base/tool frames), 2-axis E1+E2 Tilt-Rotary Positioner with continuous TCP gravity coordination,
   damped wrist singularity avoidance (|J5| < threshold -> E1/E2 & J4/J6), and Rust TriangleBvh collisions.
"""

from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.impeller_5axis import (
    HAS_RUST_BVH,
    HAS_RUST_TRIDEXEL,
    ImpellerSpec,
    generate_impeller_blade_5axis,
)
from opencam.cam.swiss_turn import (
    HAS_RUST_LATHE_IPW,
    SwissPartSpec,
    plan_and_post_swiss,
    simulate_swiss_multichannel,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.robotics import (
    HAS_RUST_ROBOT_COLLISION,
    CustomRobotDHConfig,
    ExternalAxesConfig,
    ObstacleBoxSpec,
    RobotDHParams,
    RoboticsProcessSpec,
    RobotPose,
    check_robot_trajectory_collisions,
    forward_kinematics,
    get_robot_spec,
    inverse_kinematics_all,
    matrix_to_euler_zyx,
    plan_and_post_robotics,
    plan_robot_joint_trajectory,
    solve_tilt_rotary_positioner_angles,
)
from opencam.service import OpenCAMService

# =============================================================================
# 1. Turbine Impellers / Blisks with Splitter Blades
# =============================================================================


@pytest.mark.parametrize("flank_mode", ["blade_flank", "swarf"])
def test_impeller_splitters_subchannels_flank_hub_root_fillet_and_tridexel(flank_mode: str) -> None:
    spec = ImpellerSpec(
        name="Авиационный импеллер со сплиттерами",
        blade_count=6,
        splitter_blades=True,
        splitter_start_ratio=0.38,
        splitter_offset_angle_deg=2.5,
        splitter_height_ratio=0.90,
        blade_thickness_mm=1.8,
        twist_angle_deg=38.0,
        tool_diameter_mm=5.0,
        tool_taper_half_angle_deg=4.0,
        flank_mode=flank_mode,  # type: ignore[arg-type]
        lead_deg=9.0,
        tilt_deg=7.0,
        root_fillet_radius_mm=3.0,
        root_fillet_passes=4,
        enable_tridexel_verify=True,
        channels_to_generate=1,
        dialect="sinumerik",
    )
    res = generate_impeller_blade_5axis(spec)

    # Separated pass groups: main blades vs splitter blades, hub finish vs root fillet
    assert res.total_blades_with_splitters == 12
    assert res.flank_mode == flank_mode
    assert res.subchannels_split is True
    assert res.channel_narrowing_ratio < 0.60
    assert res.wide_zone_rough_points > 20
    assert res.narrow_zone_rough_points > 20
    assert res.main_blade_finish_points > 40
    assert res.splitter_blade_finish_points > 40
    assert res.hub_finish_points >= 20
    assert res.root_fillet_points >= 40
    assert res.pass_groups["roughing_channels"] == res.wide_zone_rough_points + res.narrow_zone_rough_points
    assert res.pass_groups["main_blades"] == res.main_blade_finish_points
    assert res.pass_groups["splitter_blades"] == res.splitter_blade_finish_points
    assert res.pass_groups["hub_finish"] == res.hub_finish_points
    assert res.pass_groups["root_fillet"] == res.root_fillet_points

    # Conical cutter + holder verified via Rust TriangleBvh & TriDexelStock
    if HAS_RUST_BVH:
        assert res.bvh_engine == "rust_triangle_bvh"
    assert res.bvh_collisions == 0
    assert res.gouge_count == 0
    if HAS_RUST_TRIDEXEL:
        assert res.tridexel_verified is True
        assert res.tridexel_removed_volume_mm3 > 1000.0
        assert res.tridexel_holder_collisions == 0
    assert "TRAORI(1)" in res.gcode


def test_impeller_without_splitters_has_no_subchannel_split() -> None:
    res = generate_impeller_blade_5axis(
        ImpellerSpec(
            blade_count=7,
            splitter_blades=False,
            root_fillet_passes=3,
            dialect="fanuc",
        )
    )
    assert res.subchannels_split is False
    assert res.channel_narrowing_ratio == 1.0
    assert res.splitter_blade_finish_points == 0
    assert res.narrow_zone_rough_points == 0
    assert res.main_blade_finish_points > 50
    assert res.hub_finish_points > 20
    assert res.root_fillet_points > 20
    assert res.bvh_collisions == 0
    assert "G43.4" in res.gcode


# =============================================================================
# 2. 2-3CH Swiss-Type Pickoff IPW Transfer, Guide Bushing & Sync Simulator
# =============================================================================


@pytest.mark.parametrize(
    ("machine_key", "expected_sync_rpm"),
    [
        ("citizen_l20_xii", "M203"),
        ("star_sr20r_iv", "M203"),
        ("sinumerik_swiss_3ch", "COUPON"),
    ],
)
def test_swiss_sub_spindle_pickoff_ipw_transfer_and_axial_flip(
    machine_key: str,
    expected_sync_rpm: str,
) -> None:
    part = SwissPartSpec(
        name="Авиационный штуцер Ø16x62",
        bar_diameter_mm=16.0,
        part_length_mm=62.0,
        guide_bushing_enabled=True,
        turned_steps=[(9.0, 20.0), (13.0, 28.0)],
        front_drill_diameter_mm=4.5,
        front_drill_depth_mm=15.0,
        back_bore_diameter_mm=6.0,
        back_bore_depth_mm=14.0,
        back_chamfer_mm=0.8,
    )
    res = plan_and_post_swiss(part, machine_key=machine_key)
    assert res.verification.valid is True
    assert res.verification.deadlock_free is True
    assert res.verification.channel_collision_free is True
    assert expected_sync_rpm in res.channel_programs["$1"]
    assert expected_sync_rpm in res.channel_programs["$2"]

    # Pickoff & 3D IPW handoff CH1 -> CH2
    pick = res.pickoff_state
    assert pick is not None
    assert pick.ipw_transferred is True
    if HAS_RUST_LATHE_IPW:
        assert pick.ipw_engine == "rust_lathe_dexel"
    assert pick.ch1_ipw_volume_mm3 > 1000.0
    assert 98.5 <= pick.ipw_volume_conservation_pct <= 101.5
    assert pick.ch2_final_volume_mm3 < pick.ch2_ipw_volume_mm3
    assert pick.approach_axis in {"W", "B"}

    # Verify axial coordinate flip z_ch2 = part_length - z_ch1 on outer radius step (D9 at CH1 front -> CH2 rear)
    ch1_front = [s.outer_radius_mm for s in pick.ch1_profile if s.z_mm <= 16.0]
    ch2_rear = [s.outer_radius_mm for s in pick.ch2_profile if s.z_mm >= 46.0]
    ch2_front = [s.outer_radius_mm for s in pick.ch2_profile if s.z_mm <= 10.0]
    assert ch1_front and ch2_rear and ch2_front
    assert sum(ch1_front) / len(ch1_front) < 5.2
    assert sum(ch2_rear) / len(ch2_rear) < 5.2
    assert sum(ch2_front) / len(ch2_front) > 7.2  # Unturned bar OD=16 (R=8) now faces CH2 spindle

    # Multi-channel simulator & guide bushing checks
    assert res.multichannel_sim is not None
    assert res.multichannel_sim.deadlock_free is True
    assert res.multichannel_sim.collision_free is True
    assert res.multichannel_sim.spindle_sync_verified is True
    assert res.multichannel_sim.sub_spindle_pickoff_verified is True
    assert res.guide_bushing_audit is not None
    assert res.guide_bushing_audit.bushing_collision_risk is False


def test_swiss_guide_bushing_deflection_rechuck_and_bushing_crash_detection() -> None:
    # 1) Long slender shaft WITH guide bushing -> auto rechuck split keeps deflection tiny
    long_ok = plan_and_post_swiss(
        SwissPartSpec(
            bar_diameter_mm=10.0,
            part_length_mm=125.0,
            guide_bushing_enabled=True,
            turned_steps=[(8.0, 120.0)],
            material="stainless_12x18",
        ),
        machine_key="citizen_l20_xii",
    )
    assert long_ok.guide_bushing_audit is not None
    assert long_ok.guide_bushing_audit.auto_rechuck_split_applied is True
    assert len(long_ok.guide_bushing_audit.zones) >= 4
    assert long_ok.guide_bushing_audit.max_observed_stickout_mm <= long_ok.guide_bushing_max_stickout_mm + 1.0
    assert long_ok.guide_bushing_audit.deflection_warning is False

    # 2) Same long slender shaft WITHOUT guide bushing -> deflection warning triggered
    long_bad = plan_and_post_swiss(
        SwissPartSpec(
            bar_diameter_mm=10.0,
            part_length_mm=125.0,
            guide_bushing_enabled=False,
            turned_steps=[(8.0, 120.0)],
            material="stainless_12x18",
        ),
        machine_key="star_sr20r_iv",
    )
    assert long_bad.guide_bushing_audit is not None
    assert long_bad.guide_bushing_audit.deflection_warning is True
    assert long_bad.guide_bushing_audit.max_estimated_deflection_um > 25.0

    # 3) Explicit cut behind guide bushing face (Z=-6.0 when bushing face is at Z=-2.0) -> bushing collision risk
    crash_sim = simulate_swiss_multichannel(
        {
            "$1": "$1\n!2L10\nT0100\nG00 X16.0 Z-6.0\nG01 X8.0 Z-6.0 F0.08\n!2L20\nM30\n",
            "$2": "$2\n!1L10\nG00 Z220.0\n!1L20\nM30\n",
        },
        dialect="citizen",
        bar_diameter_mm=16.0,
        part_length_mm=40.0,
        guide_bushing_enabled=True,
        guide_bushing_z_mm=2.0,
    )
    assert crash_sim.guide_bushing_audit.bushing_collision_risk is True
    assert crash_sim.guide_bushing_audit.min_bushing_clearance_mm < 0.0


def test_swiss_deadlock_detector_cyclic_unmatched_and_partner_mismatch() -> None:
    # 1) Cyclic deadlock: CH1 waits on L10 then L20; CH2 waits on L20 then L10
    cyclic = simulate_swiss_multichannel(
        {
            "$1": "$1\n!2L10\nG01 X10. Z10. F0.1\n!2L20\nM30\n",
            "$2": "$2\n!1L20\nG01 X10. Z10. F0.1\n!1L10\nM30\n",
        },
        dialect="citizen",
    )
    assert cyclic.deadlock_free is False
    assert any(d.kind == "CYCLIC_DEADLOCK" for d in cyclic.deadlocks)

    # 2) Unmatched sync mark (Star M210 missing in CH2)
    unmatched = simulate_swiss_multichannel(
        {
            "$1": "$1\nM210\nG01 X12. Z15. F0.1\nM220\nM30\n",
            "$2": "$2\nM210\nG01 X12. Z10. F0.1\nM30\n",
        },
        dialect="star",
    )
    assert unmatched.deadlock_free is False
    assert any(d.kind == "UNMATCHED_SYNC_MARK" for d in unmatched.deadlocks)

    # 3) Sinumerik 3CH partner set mismatch: CH1 waits for (1,2,3) while CH2 waits for (1,2) only
    mismatch = simulate_swiss_multichannel(
        {
            "$1": "WAITM(10,1,2,3)\nG01 X10. Z5. F0.1\nM30\n",
            "$2": "WAITM(10,1,2)\nG01 X10. Z5. F0.1\nM30\n",
            "$3": "WAITM(10,1,2,3)\nG01 X0. Z10. F0.08\nM30\n",
        },
        dialect="sinumerik",
    )
    assert mismatch.deadlock_free is False
    assert any(d.kind == "PARTNER_SET_MISMATCH" for d in mismatch.deadlocks)


def test_swiss_channel_collision_detector_ch1_ch3_and_ch1_ch2() -> None:
    # Unsynchronized CH1 facing at X=-0.5 Z=0 while CH3 drills X=0 Z=12 at the same time
    col_13 = simulate_swiss_multichannel(
        {
            "$1": "$1\n!23L10\nT0100\nG00 X18.0 Z0.0\nG01 X-0.6 Z0.0 F0.05\n!23L20\nM30\n",
            "$2": "$2\n!13L10\nG00 Z220.0\n!13L20\nM30\n",
            "$3": "$3\n!12L10\nT3100 (FRONT DRILL)\nG00 X0.0 Z-1.0\nG01 X0.0 Z14.0 F0.05\n!12L20\nM30\n",
        },
        dialect="citizen",
        bar_diameter_mm=16.0,
        part_length_mm=50.0,
    )
    assert col_13.deadlock_free is True
    assert col_13.collision_free is False
    assert any({c.ch_a, c.ch_b} == {1, 3} for c in col_13.channel_collisions)

    # Unsynchronized CH2 sub-spindle advancing W into active CH1 cutting zone WITHOUT M203/COUPON pickoff lock
    col_12 = simulate_swiss_multichannel(
        {
            "$1": "$1\n!2L10\nT0200\nG00 X16.0 Z10.0\nG01 X10.0 Z35.0 F0.08\n!2L20\nM30\n",
            "$2": "$2\n!1L10\nG00 X10.0 W30.0\nG01 X10.0 W20.0 F0.1\n!1L20\nM30\n",
        },
        dialect="citizen",
        bar_diameter_mm=16.0,
        part_length_mm=50.0,
    )
    assert col_12.deadlock_free is True
    assert col_12.collision_free is False
    assert any({c.ch_a, c.ch_b} == {1, 2} for c in col_12.channel_collisions)


# =============================================================================
# 3. Non-Standard Robotics DH, 2-Axis E1+E2 Positioner & Damped Singularity
# =============================================================================


@pytest.mark.parametrize("convention", ["standard", "modified"])
def test_custom_non_orthogonal_offset_wrist_dh_fk_ik_roundtrip(convention: str) -> None:
    if convention == "standard":
        dh_params = RobotDHParams(
            a=[260.0, 840.0, 140.0, 40.0, 32.0, 0.0],
            d=[640.0, 0.0, 0.0, 800.0, 85.0, 155.0],
            alpha_deg=[86.5, -3.5, 88.0, -90.0, 89.0, 0.0],
            theta_offset_deg=[0.0, 90.0, 0.0, 0.0, 0.0, 0.0],
            convention="standard",
        )
    else:
        # Craig Modified DH (alpha_{i-1}, a_{i-1} precede theta_i, d_i) with non-orthogonal & offset wrist
        dh_params = RobotDHParams(
            a=[0.0, 260.0, 840.0, 140.0, 35.0, 20.0],
            d=[640.0, 0.0, 0.0, 800.0, 85.0, 155.0],
            alpha_deg=[0.0, -87.0, 2.5, -88.5, 90.0, -89.0],
            theta_offset_deg=[0.0, -90.0, 0.0, 0.0, 0.0, 0.0],
            convention="modified",
        )
    cfg = CustomRobotDHConfig(
        key=f"custom_{convention}_6x",
        name=f"Non-Orthogonal Offset-Wrist ({convention} DH)",
        dh=dh_params,
        base_frame_pose=(140.0, -60.0, 95.0, 3.0, -4.0, 12.0),
        tool_frame_pose=(28.0, -18.0, 55.0, 0.0, 14.0, -6.0),
    )
    spec = cfg.to_robot_spec()
    q_seed = [18.0, -28.0, 40.0, 16.0, -46.0, 24.0]
    T_fk, pts = forward_kinematics(spec, q_seed, tool_length_mm=110.0)
    assert len(pts) == 8
    rx, ry, rz = matrix_to_euler_zyx(T_fk[:3, :3])
    pose = RobotPose(
        x=float(T_fk[0, 3]),
        y=float(T_fk[1, 3]),
        z=float(T_fk[2, 3]),
        rx_deg=rx,
        ry_deg=ry,
        rz_deg=rz,
    )
    sols = inverse_kinematics_all(spec, pose, tool_length_mm=110.0)
    assert len(sols) >= 1
    assert sols[0].within_limits is True
    assert sols[0].pos_error_mm < 0.05
    assert sols[0].ori_error_deg < 0.05

    # Solve multi-waypoint trajectory on custom DH robot
    poses = [
        pose.model_copy(update={"x": pose.x + k * 22.0, "y": pose.y + k * 14.0})
        for k in range(5)
    ]
    traj = plan_robot_joint_trajectory(
        spec.key,
        poses,
        tool_length_mm=110.0,
        custom_robot=spec,
        seed_joints_deg=q_seed,
    )
    assert traj.kinematic_family == "custom_dh"
    assert traj.all_reachable is True
    assert traj.singularity_warnings_final == 0


def test_tilt_rotary_positioner_e1_e2_continuous_tcp_gravity_coordination() -> None:
    ext_pos = ExternalAxesConfig(
        positioner_enabled=True,
        positioner_center_mm=(1150.0, 0.0, 560.0),
        positioner_tilt_axis="y",
        positioner_e1_tilt_limits_deg=(-100.0, 100.0),
        positioner_e2_rotary_limits_deg=(-360.0, 360.0),
        optimal_tool_axis_world=(0.0, 0.0, -1.0),
    )

    # Curved 3D weld/mill seam on tilted faces with varying normals (30..50 deg off vertical)
    seam_poses = [
        RobotPose(x=1150.0 + 70.0 * math.cos(a), y=70.0 * math.sin(a), z=630.0, rx_deg=32.0 * math.sin(a), ry_deg=180.0 - 38.0 * math.cos(a), rz_deg=0.0)
        for a in (0.0, 0.6, 1.2, 1.8, 2.4, 3.0)
    ]

    # Single pose check: E1+E2 should reduce gravity deviation to ~0 deg
    e1_t, e2_r, grav = solve_tilt_rotary_positioner_angles(seam_poses[1], ext_pos)
    assert abs(e1_t) > 15.0
    assert grav < 0.5

    traj_fixed = plan_robot_joint_trajectory("kuka_kr60_3", seam_poses, external_axes=ExternalAxesConfig(), tool_length_mm=140.0)
    traj_pos = plan_robot_joint_trajectory("kuka_kr60_3", seam_poses, external_axes=ext_pos, tool_length_mm=140.0)

    assert traj_pos.positioner_enabled is True
    assert traj_pos.all_reachable is True
    assert traj_pos.max_gravity_angle_deg < 2.0
    assert traj_fixed.max_gravity_angle_deg > 25.0
    assert (traj_pos.e1_tilt_range_deg[1] - traj_pos.e1_tilt_range_deg[0]) > 5.0 or abs(traj_pos.e1_tilt_range_deg[0]) > 15.0
    assert (traj_pos.e2_range_deg[1] - traj_pos.e2_range_deg[0]) > 45.0


def test_wrist_singularity_damped_redistribution_to_e1_e2_and_bvh_positioner_collision() -> None:
    robot = get_robot_spec("kuka_kr60_3")
    # Build a wrist-singular pose (J5 = 0.4 deg) on a 2-axis E1+E2 positioner
    q_sing = [10.0, -34.0, 44.0, 0.0, 0.4, 0.0]
    T_s, _ = forward_kinematics(robot, q_sing, tool_length_mm=140.0)
    rx, ry, rz = matrix_to_euler_zyx(T_s[:3, :3])
    ext_pos = ExternalAxesConfig(
        positioner_enabled=True,
        positioner_center_mm=(float(T_s[0, 3]), float(T_s[1, 3]), float(T_s[2, 3]) - 90.0),
        optimal_tool_axis_world=(float(T_s[0, 2]), float(T_s[1, 2]), float(T_s[2, 2])),
    )
    poses = [
        RobotPose(
            x=float(T_s[0, 3]),
            y=float(T_s[1, 3]) + k * 18.0,
            z=float(T_s[2, 3]),
            rx_deg=rx,
            ry_deg=ry,
            rz_deg=rz,
        )
        for k in (-1, 0, 1)
    ]

    sol_no = plan_robot_joint_trajectory(
        "kuka_kr60_3",
        poses,
        external_axes=ext_pos,
        tool_length_mm=140.0,
        avoid_singularities=False,
        optimize_redundancy=False,
        seed_joints_deg=q_sing,
    )
    sol_yes = plan_robot_joint_trajectory(
        "kuka_kr60_3",
        poses,
        external_axes=ext_pos,
        tool_length_mm=140.0,
        avoid_singularities=True,
        optimize_redundancy=True,
        seed_joints_deg=q_sing,
        wrist_singularity_threshold_deg=8.0,
    )
    assert sol_no.singularity_warnings_final >= 1
    assert sol_yes.all_reachable is True
    assert sol_yes.singularity_warnings_final == 0
    assert sol_yes.positioner_singularity_shifts >= 1 or sol_yes.avoided_singularities >= 1
    assert sol_yes.min_abs_j5_deg >= 7.5

    # Rust TriangleBvh collision audit: clean above positioner vs deliberate crash into positioner platen
    clean_col = check_robot_trajectory_collisions(
        "kuka_kr60_3",
        [w.joints_deg for w in sol_yes.waypoints],
        external_axes=ext_pos,
        tool_length_mm=140.0,
    )
    if HAS_RUST_ROBOT_COLLISION:
        assert "rust" in clean_col.engine
    assert clean_col.collision_free is True
    assert clean_col.positioner_collisions == 0

    # Place positioner platen right through the robot wrist/forearm to confirm BVH detects it
    _, pts_0 = forward_kinematics(robot, sol_yes.waypoints[0].joints_deg, tool_length_mm=140.0)
    ext_crash = ExternalAxesConfig(
        positioner_enabled=True,
        positioner_center_mm=(pts_0[4][0], pts_0[4][1], pts_0[4][2] + 35.0),
        positioner_table_radius_mm=300.0,
        positioner_table_thickness_mm=60.0,
    )
    crash_col = check_robot_trajectory_collisions(
        "kuka_kr60_3",
        [sol_yes.waypoints[0].joints_deg],
        external_axes=ext_crash,
        tool_length_mm=140.0,
    )
    assert crash_col.collision_free is False
    assert crash_col.positioner_collisions >= 1
    assert any(ev.kind == "ROBOT_POSITIONER_COLLISION" for ev in crash_col.events)


def test_custom_dh_robotics_end_to_end_strategy_and_post() -> None:
    res = plan_and_post_robotics(
        RoboticsProcessSpec(
            name="Custom DH 6X Milling with E1+E2 Positioner",
            process="milling_6_8x",
            custom_robot=CustomRobotDHConfig(),
            external_axes=ExternalAxesConfig(
                positioner_enabled=True,
                positioner_center_mm=(1050.0, 0.0, 540.0),
            ),
            workpiece_center_mm=(1050.0, 0.0, 630.0),
            workpiece_size_mm=(160.0, 120.0, 40.0),
            stepover_mm=50.0,
            obstacle_boxes=[ObstacleBoxSpec(name="cell_wall", bmin=(2500.0, -500.0, 0.0), bmax=(2600.0, 500.0, 1500.0))],
        )
    )
    assert res.trajectory.kinematic_family == "custom_dh"
    assert res.trajectory.all_reachable is True
    assert res.trajectory.positioner_enabled is True
    assert res.collisions.collision_free is True
    assert res.post.verification.valid is True


# =============================================================================
# 4. REST + MCP Roundtrip & 100% Parity for All New OC-M56 PR #1 Endpoints
# =============================================================================


def test_milestone56_pr1_rest_and_mcp_roundtrip(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    # 1) REST: Impeller with splitters & swarf
    r_imp = client.post(
        "/api/cam/impeller-5axis",
        json={
            "blade_count": 6,
            "splitter_blades": True,
            "flank_mode": "swarf",
            "tool_taper_half_angle_deg": 3.5,
            "root_fillet_passes": 3,
            "dialect": "sinumerik",
        },
    )
    assert r_imp.status_code == 200
    imp = r_imp.json()
    assert imp["bvh_collisions"] == 0
    assert imp["subchannels_split"] is True
    assert imp["splitter_blade_finish_points"] > 0
    assert imp["root_fillet_points"] > 0

    # 2) REST: Swiss multi-channel simulator (deadlock test)
    r_sw_sim = client.post(
        "/api/swiss/simulate",
        json={
            "dialect": "citizen",
            "channel_programs": {
                "$1": "$1\n!2L10\n!2L20\nM30\n",
                "$2": "$2\n!1L20\n!1L10\nM30\n",
            },
        },
    )
    assert r_sw_sim.status_code == 200
    sw_sim = r_sw_sim.json()
    assert sw_sim["deadlock_free"] is False
    assert sw_sim["deadlocks"][0]["kind"] == "CYCLIC_DEADLOCK"

    # 3) REST: Custom DH robotics solve with E1+E2 positioner
    custom_cfg = CustomRobotDHConfig().model_dump()
    spec = CustomRobotDHConfig().to_robot_spec()
    T_fk, _ = forward_kinematics(spec, [10.0, -30.0, 40.0, 10.0, -45.0, 15.0], tool_length_mm=120.0)
    rx, ry, rz = matrix_to_euler_zyx(T_fk[:3, :3])
    r_rob = client.post(
        "/api/robotics/custom-kinematics/solve",
        json={
            "custom_robot": custom_cfg,
            "poses": [{"x": float(T_fk[0, 3]), "y": float(T_fk[1, 3]), "z": float(T_fk[2, 3]), "rx_deg": rx, "ry_deg": ry, "rz_deg": rz}],
            "tool_length_mm": 120.0,
        },
    )
    assert r_rob.status_code == 200
    rob = r_rob.json()
    assert rob["trajectory"]["all_reachable"] is True
    assert rob["trajectory"]["kinematic_family"] == "custom_dh"
    assert rob["collisions"]["collision_free"] is True

    # 4) MCP roundtrip for both new tools
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)

    resp_sw = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 561,
            "method": "tools/call",
            "params": {
                "name": "cam_swiss_simulate",
                "arguments": {
                    "dialect": "sinumerik",
                    "channel_programs": {
                        "$1": "WAITM(10,1,2)\nG01 X10. Z15. F0.1\nWAITM(20,1,2)\nM30\n",
                        "$2": "WAITM(10,1,2)\nG00 Z220.\nWAITM(20,1,2)\nM30\n",
                    },
                },
            },
        }
    )
    assert resp_sw is not None and "result" in resp_sw
    sw_mcp = json.loads(resp_sw["result"]["content"][0]["text"])
    assert sw_mcp["deadlock_free"] is True
    assert sw_mcp["collision_free"] is True

    resp_rob = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 562,
            "method": "tools/call",
            "params": {
                "name": "cam_robotics_custom_kinematics_solve",
                "arguments": {
                    "custom_robot": custom_cfg,
                    "poses": [{"x": float(T_fk[0, 3]), "y": float(T_fk[1, 3]), "z": float(T_fk[2, 3]), "rx_deg": rx, "ry_deg": ry, "rz_deg": rz}],
                    "tool_length_mm": 120.0,
                },
            },
        }
    )
    assert resp_rob is not None and "result" in resp_rob
    rob_mcp = json.loads(resp_rob["result"]["content"][0]["text"])
    assert rob_mcp["trajectory"]["all_reachable"] is True
    assert rob_mcp["collisions"]["collision_free"] is True
