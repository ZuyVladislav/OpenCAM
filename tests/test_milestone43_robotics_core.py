"""Tests for Milestone 43 PR #1: 6-8X Robotics DH Kinematics, Singularity Avoidance,
Reachability Map, Rust BVH Collision Checking & YAML Robot Catalog."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.mcp.server import OpenCAMMCPServer
from opencam.robotics import (
    HAS_RUST_ROBOT_COLLISION,
    ExternalAxesConfig,
    ObstacleBoxSpec,
    RobotPose,
    analyze_singularities,
    check_robot_trajectory_collisions,
    compute_reachability_map,
    forward_kinematics,
    get_robot_spec,
    inverse_kinematics_all,
    list_robots,
    matrix_to_euler_zyx,
    plan_robot_joint_trajectory,
)
from opencam.service import OpenCAMService


def test_robot_yaml_catalog_contains_all_industrial_brands() -> None:
    robots = list_robots()
    keys = {r["key"] for r in robots}
    assert len(robots) >= 8
    assert {
        "kuka_kr60_3",
        "kuka_kr210_r2700",
        "abb_irb6700_200",
        "abb_irb2600_20",
        "fanuc_m20id_25",
        "fanuc_r2000ic_210f",
        "yaskawa_gp50",
        "ur10e",
    }.issubset(keys)
    assert len(list_robots(brand="KUKA")) == 2
    assert len(list_robots(controller="rapid")) == 2


@pytest.mark.parametrize(
    "robot_key",
    [
        "kuka_kr60_3",
        "kuka_kr210_r2700",
        "abb_irb6700_200",
        "abb_irb2600_20",
        "fanuc_m20id_25",
        "fanuc_r2000ic_210f",
        "yaskawa_gp50",
        "ur10e",
    ],
)
def test_fk_ik_8_configurations_exact_roundtrip(robot_key: str) -> None:
    robot = get_robot_spec(robot_key)
    q_seed = (
        [20.0, -55.0, 75.0, -110.0, -75.0, 35.0]
        if robot.kinematic_family == "ur_offset_wrist"
        else [18.0, -25.0, 35.0, 22.0, -48.0, 30.0]
    )
    T_fk, pts = forward_kinematics(robot, q_seed, tool_length_mm=140.0)
    assert len(pts) == 8  # base + J1..J6 + TCP
    rx, ry, rz = matrix_to_euler_zyx(T_fk[:3, :3])
    pose = RobotPose(
        x=float(T_fk[0, 3]),
        y=float(T_fk[1, 3]),
        z=float(T_fk[2, 3]),
        rx_deg=rx,
        ry_deg=ry,
        rz_deg=rz,
    )
    sols = inverse_kinematics_all(robot, pose, tool_length_mm=140.0)
    # Multiple distinct analytical branches (shoulder x elbow x wrist) up to 8
    assert len(sols) >= 4
    labels = {s.config.label for s in sols}
    assert len(labels) >= 4
    # Every returned branch must reproduce the target pose to < 0.01 mm & < 0.01 deg
    for s in sols:
        assert s.pos_error_mm < 0.01
        assert s.ori_error_deg < 0.01
    assert any(s.within_limits for s in sols)


def test_singularity_detection_and_automatic_avoidance() -> None:
    robot = get_robot_spec("kuka_kr60_3")
    # Explicit wrist singularity J5 = 1.0 deg
    manip, flags, risk = analyze_singularities(robot, [10.0, -30.0, 40.0, 0.0, 1.0, 0.0], tool_length_mm=140.0)
    assert "WRIST_J5_SINGULARITY" in flags
    assert risk > 0.7

    # Construct a path passing directly through J5 = 0.5 deg wrist singularity
    T_sing, _ = forward_kinematics(robot, [15.0, -35.0, 45.0, 0.0, 0.5, 0.0], tool_length_mm=140.0)
    rx, ry, rz = matrix_to_euler_zyx(T_sing[:3, :3])
    poses = [
        RobotPose(
            x=float(T_sing[0, 3]) + k * 25.0,
            y=float(T_sing[1, 3]),
            z=float(T_sing[2, 3]),
            rx_deg=rx,
            ry_deg=ry,
            rz_deg=rz,
        )
        for k in range(-2, 3)
    ]
    seed = [15.0, -35.0, 45.0, 0.0, 0.5, 0.0]
    plan_no_avoid = plan_robot_joint_trajectory(
        "kuka_kr60_3",
        poses,
        tool_length_mm=140.0,
        optimize_redundancy=False,
        avoid_singularities=False,
        seed_joints_deg=seed,
    )
    plan_avoid = plan_robot_joint_trajectory(
        "kuka_kr60_3",
        poses,
        tool_length_mm=140.0,
        optimize_redundancy=True,
        avoid_singularities=True,
        seed_joints_deg=seed,
    )
    assert plan_no_avoid.singularity_warnings_final >= 1
    assert plan_avoid.all_reachable is True
    assert plan_avoid.singularity_warnings_final == 0


def test_external_axes_e1_track_and_e2_turntable_extend_reach() -> None:
    # A long 3.2-meter part along X cannot be reached by ABB IRB 2600 (reach 1.65 m) without E1 linear rail
    long_poses = [
        RobotPose(x=float(x), y=0.0, z=700.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0)
        for x in (-600.0, 0.0, 800.0, 1600.0, 2400.0)
    ]
    sol_fixed = plan_robot_joint_trajectory("abb_irb2600_20", long_poses, external_axes=ExternalAxesConfig(track_enabled=False))
    sol_rail = plan_robot_joint_trajectory(
        "abb_irb2600_20",
        long_poses,
        external_axes=ExternalAxesConfig(track_enabled=True, track_axis="x", track_limits_mm=(-2000.0, 2500.0)),
    )
    assert sol_fixed.all_reachable is False
    assert sol_rail.all_reachable is True
    assert sol_rail.e1_range_mm[1] - sol_rail.e1_range_mm[0] > 1500.0

    # Rotary turntable E2 brings backside points on a cylinder toward robot base
    ext_tt = ExternalAxesConfig(turntable_enabled=True, turntable_center_mm=(1150.0, 0.0, 550.0))
    tt_poses = [
        RobotPose(x=1150.0 + 200.0, y=0.0, z=650.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
        RobotPose(x=1150.0, y=200.0, z=650.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
        RobotPose(x=1150.0 - 200.0, y=0.0, z=650.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
    ]
    sol_tt = plan_robot_joint_trajectory("abb_irb2600_20", tt_poses, external_axes=ext_tt)
    assert sol_tt.all_reachable is True
    assert abs(sol_tt.e2_range_deg[1] - sol_tt.e2_range_deg[0]) >= 90.0


def test_reachability_map_and_rust_bvh_collision_audit() -> None:
    rmap = compute_reachability_map(
        "kuka_kr60_3",
        center_mm=(1100.0, 0.0, 750.0),
        span_mm=(700.0, 700.0, 500.0),
        grid_counts=(4, 4, 3),
    )
    assert rmap.total_cells == 48
    assert rmap.reachable_percent > 60.0
    assert rmap.sweet_spot_cells >= 10

    # Collision-free pose vs explicit obstacle wall intersecting forearm
    q_traj = [[0.0, -35.0, 40.0, 0.0, -45.0, 0.0], [10.0, -35.0, 40.0, 0.0, -45.0, 0.0]]
    clean = check_robot_trajectory_collisions(
        "kuka_kr60_3",
        q_traj,
        obstacle_boxes=[ObstacleBoxSpec(name="far_fence", bmin=(2600.0, -500.0, 0.0), bmax=(2800.0, 500.0, 1800.0))],
    )
    if HAS_RUST_ROBOT_COLLISION:
        assert "rust" in clean.engine
    assert clean.collision_free is True

    # Place obstacle box right across upper arm / forearm
    _, pts = forward_kinematics(get_robot_spec("kuka_kr60_3"), q_traj[0], tool_length_mm=140.0)
    mid_x = 0.5 * (pts[2][0] + pts[3][0])
    mid_y = 0.5 * (pts[2][1] + pts[3][1])
    mid_z = 0.5 * (pts[2][2] + pts[3][2])
    hit_rep = check_robot_trajectory_collisions(
        "kuka_kr60_3",
        q_traj,
        obstacle_boxes=[
            ObstacleBoxSpec(
                name="fixture_column",
                bmin=(mid_x - 120.0, mid_y - 120.0, mid_z - 120.0),
                bmax=(mid_x + 120.0, mid_y + 120.0, mid_z + 120.0),
            )
        ],
    )
    assert hit_rep.collision_free is False
    assert hit_rep.fixture_collisions >= 1


def test_robotics_core_rest_and_mcp_roundtrip(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_cat = client.get("/api/robotics/catalog")
    assert r_cat.status_code == 200 and len(r_cat.json()) >= 8

    r_solve = client.post(
        "/api/robotics/kinematics/solve",
        json={
            "robot_key": "kuka_kr60_3",
            "poses": [
                {"x": 1050.0, "y": -150.0, "z": 780.0, "rx_deg": 0.0, "ry_deg": 180.0, "rz_deg": 0.0},
                {"x": 1050.0, "y": 150.0, "z": 780.0, "rx_deg": 0.0, "ry_deg": 180.0, "rz_deg": 0.0},
            ],
        },
    )
    assert r_solve.status_code == 200
    solved = r_solve.json()
    assert solved["all_reachable"] is True

    r_reach = client.post(
        "/api/robotics/reachability",
        json={"robot_key": "abb_irb6700_200", "center_mm": [1400.0, 0.0, 850.0], "grid_counts": [3, 3, 2]},
    )
    assert r_reach.status_code == 200 and r_reach.json()["reachable_cells"] > 0

    r_col = client.post(
        "/api/robotics/check-collisions",
        json={"robot_key": "kuka_kr60_3", "joint_trajectory": [w["joints_deg"] for w in solved["waypoints"]]},
    )
    assert r_col.status_code == 200 and r_col.json()["collision_free"] is True

    # MCP round-trip
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)
    resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 43,
            "method": "tools/call",
            "params": {"name": "cam_robotics_catalog", "arguments": {"brand": "Fanuc"}},
        }
    )
    assert resp is not None and "result" in resp
    assert len(json.loads(resp["result"]["content"][0]["text"])) == 2
