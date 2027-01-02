"""6-Axis Industrial Robot DH Kinematics (FK/IK, 8 Configurations), External Axes E1/E2,
Singularity & Windup Avoidance, and 3D Reachability Map.

Supports:
- Analytical 8-configuration IK (shoulder x elbow x wrist) for 6R spherical-wrist robots
  (KUKA, ABB, Fanuc, Yaskawa) and 6R offset-wrist cobots (Universal Robots UR10e)
- 7th axis (linear rail E1 translating robot base) & 8th axis (rotary table E2 rotating part)
- Jacobian manipulability index, singularity detection (J5 wrist, elbow, shoulder),
  joint windup/unwrap control, and automatic redundancy/external-axis avoidance
- 3D Reachability Map evaluation across workspace grids
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .catalog import ExternalAxesConfig, RobotSpec, get_robot_spec

# =============================================================================
# Data Models
# =============================================================================


class RobotPose(BaseModel):
    """6-DOF Cartesian pose in world/workpiece coordinates (mm, ZYX Euler deg) + optional E1/E2."""

    model_config = ConfigDict(allow_inf_nan=False)

    x: float
    y: float
    z: float
    rx_deg: float = 0.0
    ry_deg: float = 180.0
    rz_deg: float = 0.0
    e1_mm: Optional[float] = None
    e1_tilt_deg: Optional[float] = None
    e2_deg: Optional[float] = None
    feed_mm_min: float = Field(default=1500.0, gt=0.0)
    motion: str = "LIN"  # PTP | LIN
    process_flag: str = ""  # e.g. ARC_ON | ARC_OFF | SPRAY_ON | SPRAY_OFF


class RobotConfigFlags(BaseModel):
    """Discrete arm posture branch (8 total configurations)."""

    shoulder: int = Field(..., description="+1 front, -1 back")
    elbow: int = Field(..., description="+1 up, -1 down")
    wrist: int = Field(..., description="+1 non-flip, -1 flip")

    @property
    def label(self) -> str:
        s = "F" if self.shoulder > 0 else "B"
        e = "U" if self.elbow > 0 else "D"
        w = "N" if self.wrist > 0 else "W"
        return f"{s}{e}{w}"

    @property
    def kuka_status_int(self) -> int:
        b0 = 0 if self.shoulder > 0 else 1
        b1 = 0 if self.elbow > 0 else 1
        b2 = 0 if self.wrist > 0 else 1
        return b0 | (b1 << 1) | (b2 << 2)


class RobotIKSolution(BaseModel):
    """Single analytical or DLS numerical IK solution with joint angles, accuracy & singularity metrics."""

    joints_deg: list[float]
    e1_mm: float = 0.0
    e1_tilt_deg: Optional[float] = None
    e2_deg: float = 0.0
    config: RobotConfigFlags
    within_limits: bool
    pos_error_mm: float
    ori_error_deg: float
    manipulability: float
    singularities: list[str] = Field(default_factory=list)
    singularity_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    joint_positions_mm: list[tuple[float, float, float]] = Field(default_factory=list)


class TrajectoryWaypointState(BaseModel):
    """Solved 6-8X joint state along a robot toolpath with singularity, positioner & windup telemetry."""

    index: int
    pose_world: list[float]  # [x, y, z, rx_deg, ry_deg, rz_deg]
    joints_deg: list[float]
    e1_mm: float = 0.0
    e1_tilt_deg: Optional[float] = None
    e2_deg: float = 0.0
    config_label: str = "FUN"
    manipulability: float = 0.0
    singularity_risk: float = 0.0
    singularities: list[str] = Field(default_factory=list)
    avoidance_applied: bool = False
    damped_singularity_step: bool = False
    positioner_shift_deg: tuple[float, float] = (0.0, 0.0)
    tool_gravity_angle_deg: float = 0.0
    rz_adjustment_deg: float = 0.0
    max_joint_step_deg: float = 0.0
    joint_positions_mm: list[tuple[float, float, float]] = Field(default_factory=list)


class RobotTrajectorySolution(BaseModel):
    """Complete solved 6-8X joint trajectory with singularity avoidance, E1+E2 positioner & cycle metrics."""

    robot_key: str
    robot_name: str
    kinematic_family: str = "spherical_wrist"
    external_axes: ExternalAxesConfig
    waypoint_count: int
    reachable_count: int
    all_reachable: bool
    singularity_warnings_initial: int
    singularity_warnings_final: int
    avoided_singularities: int
    singularity_damped_steps: int = 0
    positioner_singularity_shifts: int = 0
    windup_clamped_steps: int
    min_manipulability: float
    min_abs_j5_deg: float = 0.0
    singularity_blocked: bool = False
    max_joint_jump_deg: float
    max_j4_j6_step_deg: float = 0.0
    joint_min_deg: list[float]
    joint_max_deg: list[float]
    e1_range_mm: tuple[float, float]
    e1_tilt_range_deg: tuple[float, float] = (0.0, 0.0)
    e2_range_deg: tuple[float, float]
    positioner_enabled: bool = False
    max_gravity_angle_deg: float = 0.0
    mean_gravity_angle_deg: float = 0.0
    estimated_cycle_time_sec: float
    tool_length_mm: Optional[float] = None
    target_poses_digest: Optional[str] = None
    waypoints: list[TrajectoryWaypointState] = Field(default_factory=list)


def compute_robot_poses_digest(poses: list[RobotPose]) -> str:
    """Canonical SHA-256 fingerprint of target robot poses binding IK solutions to exact post input."""
    payload = [
        [
            round(float(p.x), 3),
            round(float(p.y), 3),
            round(float(p.z), 3),
            round(float(p.rx_deg), 3),
            round(float(p.ry_deg), 3),
            round(float(p.rz_deg), 3),
            None if p.e1_mm is None else round(float(p.e1_mm), 3),
            None if p.e1_tilt_deg is None else round(float(p.e1_tilt_deg), 3),
            None if p.e2_deg is None else round(float(p.e2_deg), 3),
            str(p.motion),
        ]
        for p in poses
    ]
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ReachabilityCell(BaseModel):
    """Single 3D voxel evaluation in the robot reachability map."""

    x: float
    y: float
    z: float
    reachable: bool
    valid_configs: int
    manipulability: float
    singularity_risk: float
    score: float  # 0.0 (unreachable) .. 1.0 (ideal sweet spot)


class ReachabilityMapResult(BaseModel):
    """3D Workspace Reachability & Manipulability Map."""

    robot_key: str
    robot_name: str
    e1_mm: float
    e2_deg: float
    total_cells: int
    reachable_cells: int
    reachable_percent: float
    sweet_spot_cells: int
    mean_manipulability: float
    bounds_mm: dict[str, list[float]]
    cells: list[ReachabilityCell] = Field(default_factory=list)


# =============================================================================
# SE(3) & Standard DH Mathematics
# =============================================================================


def _dh_transform(theta_rad: float, d: float, a: float, alpha_rad: float) -> np.ndarray:
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _dh_transform_modified(theta_rad: float, d: float, a: float, alpha_rad: float) -> np.ndarray:
    """Craig Modified DH: Rx(alpha_{i-1}) * Tx(a_{i-1}) * Rz(theta_i) * Tz(d_i)."""
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -sa * d],
            [st * sa, ct * sa, ca, ca * d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _frame_pose_to_matrix(pose6: tuple[float, float, float, float, float, float]) -> np.ndarray:
    """Convert 6-DOF [x, y, z, rx_deg, ry_deg, rz_deg] transform into 4x4 SE(3) matrix."""
    if all(abs(float(v)) < 1e-12 for v in pose6):
        return np.eye(4, dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = euler_zyx_to_matrix(float(pose6[3]), float(pose6[4]), float(pose6[5]))
    T[:3, 3] = [float(pose6[0]), float(pose6[1]), float(pose6[2])]
    return T


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def euler_zyx_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Intrinsic ZYX (KUKA A/B/C = Rz(rz) * Ry(ry) * Rx(rx)) rotation matrix."""
    return _rot_z(rz_deg) @ _rot_y(ry_deg) @ _rot_x(rx_deg)


def matrix_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """Extract (rx_deg, ry_deg, rz_deg) from rotation matrix R = Rz(rz) * Ry(ry) * Rx(rx)."""
    sy = -float(np.clip(R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-7:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def matrix_to_quaternion(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z) as used by ABB RAPID."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = max(math.sqrt(w * w + x * x + y * y + z * z), 1e-12)
    return (float(w / n), float(x / n), float(y / n), float(z / n))


def matrix_to_rotvec(R: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to axis-angle rotation vector (rx, ry, rz) in radians (URScript)."""
    c = float(np.clip(0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0), -1.0, 1.0))
    angle = math.acos(c)
    if angle < 1e-7:
        return (0.0, 0.0, 0.0)
    if abs(math.pi - angle) < 1e-5:
        # Numerically stable 180-deg extraction using largest diagonal pivot of R_sym = 2*u*u^T - I
        R_sym = 0.5 * (R + R.T)
        diag = np.array([R_sym[0, 0], R_sym[1, 1], R_sym[2, 2]], dtype=np.float64)
        i_max = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        u_max = math.sqrt(max(0.0, 0.5 * (float(diag[i_max]) + 1.0)))
        if u_max < 1e-12:
            axis[0] = 1.0
        else:
            axis[i_max] = u_max
            for j in range(3):
                if j != i_max:
                    axis[j] = float(R_sym[i_max, j]) / (2.0 * u_max)
        n = max(float(np.linalg.norm(axis)), 1e-12)
        v = (axis / n) * angle
        return (float(v[0]), float(v[1]), float(v[2]))
    s = 2.0 * math.sin(angle)
    ax = (R[2, 1] - R[1, 2]) / s
    ay = (R[0, 2] - R[2, 0]) / s
    az = (R[1, 0] - R[0, 1]) / s
    return (float(ax * angle), float(ay * angle), float(az * angle))


def pose_to_matrix(pose: RobotPose) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = euler_zyx_to_matrix(pose.rx_deg, pose.ry_deg, pose.rz_deg)
    T[:3, 3] = [pose.x, pose.y, pose.z]
    return T


def _wrap_deg(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def _rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_d = R_a.T @ R_b
    c = float(np.clip(0.5 * (R_d[0, 0] + R_d[1, 1] + R_d[2, 2] - 1.0), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _base_transform(
    ext: ExternalAxesConfig,
    e1_mm: float,
    base_frame_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """World transform of robot base with optional 7th linear rail E1 and custom 6-DOF base_frame."""
    T = np.eye(4, dtype=np.float64)
    if ext.track_enabled:
        if ext.track_axis == "y":
            T[1, 3] = e1_mm
        else:
            T[0, 3] = e1_mm
    return T @ _frame_pose_to_matrix(base_frame_pose)


def _workpiece_to_world_transform(
    ext: ExternalAxesConfig,
    e2_deg: float,
    e1_tilt_deg: Optional[float] = None,
) -> np.ndarray:
    """Transform a workpiece pose via 2-axis Tilt-Rotary Positioner (E1+E2) or 1-axis turntable (E2)."""
    if ext.positioner_enabled:
        tilt_val = float(ext.positioner_e1_tilt_deg if e1_tilt_deg is None else e1_tilt_deg)
        rot_val = float(e2_deg)
        cx, cy, cz = ext.positioner_center_mm
        T_to_c = np.eye(4, dtype=np.float64)
        T_to_c[:3, 3] = [-cx, -cy, -cz]
        T_rot_e2 = np.eye(4, dtype=np.float64)
        T_rot_e2[:3, :3] = _rot_z(rot_val)
        T_tilt_e1 = np.eye(4, dtype=np.float64)
        T_tilt_e1[:3, :3] = _rot_x(tilt_val) if ext.positioner_tilt_axis == "x" else _rot_y(tilt_val)
        T_back = np.eye(4, dtype=np.float64)
        T_back[:3, 3] = [cx, cy, cz]
        return T_back @ T_tilt_e1 @ T_rot_e2 @ T_to_c
    if not ext.turntable_enabled or abs(e2_deg) < 1e-9:
        return np.eye(4, dtype=np.float64)
    cx, cy, cz = ext.turntable_center_mm
    T_to_c = np.eye(4, dtype=np.float64)
    T_to_c[:3, 3] = [-cx, -cy, -cz]
    T_rot = np.eye(4, dtype=np.float64)
    T_rot[:3, :3] = _rot_z(e2_deg)
    T_back = np.eye(4, dtype=np.float64)
    T_back[:3, 3] = [cx, cy, cz]
    return T_back @ T_rot @ T_to_c


def _tool_offset_matrix(
    tool_z_mm: float,
    tool_frame_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    T_f = _frame_pose_to_matrix(tool_frame_pose)
    T_z = np.eye(4, dtype=np.float64)
    T_z[2, 3] = tool_z_mm
    return T_f @ T_z


def solve_tilt_rotary_positioner_angles(
    pose: RobotPose,
    ext: ExternalAxesConfig,
    prev_e1_tilt: float = 0.0,
    prev_e2_rotary: float = 0.0,
) -> tuple[float, float, float]:
    """Compute synchronized 2-axis Tilt-Rotary Positioner (E1 tilt, E2 rotary) angles.

    Continuously orients the workpiece so the tool axis vector aligns with
    `ext.optimal_tool_axis_world` (e.g. gravity-optimal [0, 0, -1]) while respecting
    E1/E2 limits and minimizing rotary jumps from (prev_e1_tilt, prev_e2_rotary).
    Returns (e1_tilt_deg, e2_rotary_deg, achieved_gravity_angle_deg).
    """
    R_part = euler_zyx_to_matrix(pose.rx_deg, pose.ry_deg, pose.rz_deg)
    u = R_part[:, 2]  # Tool Z-axis vector in workpiece coordinates
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    w = np.array(ext.optimal_tool_axis_world, dtype=np.float64)
    w = w / max(float(np.linalg.norm(w)), 1e-12)

    e1_lo, e1_hi = ext.positioner_e1_tilt_limits_deg
    e2_lo, e2_hi = ext.positioner_e2_rotary_limits_deg

    # Two candidate E2 solutions aligning horizontal component of u into the E1 tilt plane
    r_xy = math.hypot(float(u[0]), float(u[1]))
    if r_xy < 1e-6:
        e2_bases = [prev_e2_rotary]
    elif ext.positioner_tilt_axis == "x":
        # Rotate u into YZ plane (zero X component): cos(e2)*ux - sin(e2)*uy = 0
        e2_0 = math.degrees(math.atan2(float(u[0]), float(u[1])))
        e2_bases = [e2_0, e2_0 + 180.0]
    else:
        # Rotate u into XZ plane (zero Y component): sin(e2)*ux + cos(e2)*uy = 0
        e2_0 = math.degrees(math.atan2(-float(u[1]), float(u[0])))
        e2_bases = [e2_0, e2_0 + 180.0]

    best_score = float("inf")
    best_e1, best_e2, best_ang = prev_e1_tilt, prev_e2_rotary, 180.0

    # Evaluate staying at (prev_e1_tilt, prev_e2_rotary) first so aligned poses never spin unnecessarily
    if (e1_lo - 1e-4 <= prev_e1_tilt <= e1_hi + 1e-4) and (e2_lo - 1e-4 <= prev_e2_rotary <= e2_hi + 1e-4):
        R_keep = (_rot_x(prev_e1_tilt) if ext.positioner_tilt_axis == "x" else _rot_y(prev_e1_tilt)) @ _rot_z(prev_e2_rotary)
        ang_keep = math.degrees(math.acos(float(np.clip(np.dot(R_keep @ u, w), -1.0, 1.0))))
        best_score = ang_keep * 20.0
        best_e1, best_e2, best_ang = prev_e1_tilt, prev_e2_rotary, ang_keep

    for e2_raw in e2_bases:
        for k in (-2, -1, 0, 1, 2):
            e2_c = e2_raw + 360.0 * k
            if e2_c < e2_lo - 1e-4 or e2_c > e2_hi + 1e-4:
                continue
            u1 = _rot_z(e2_c) @ u
            if ext.positioner_tilt_axis == "x":
                # R_x(e1) rotates in YZ plane: y' = c*y - s*z, z' = s*y + c*z
                e1_raw = math.degrees(math.atan2(float(w[2]), float(w[1])) - math.atan2(float(u1[2]), float(u1[1])))
            else:
                # R_y(e1) rotates in XZ plane: x' = c*x + s*z, z' = -s*x + c*z
                e1_raw = math.degrees(math.atan2(float(w[0]), float(w[2])) - math.atan2(float(u1[0]), float(u1[2])))
            e1_c = max(e1_lo, min(e1_hi, _wrap_deg(e1_raw)))
            R_tilt = _rot_x(e1_c) if ext.positioner_tilt_axis == "x" else _rot_y(e1_c)
            u_world = R_tilt @ u1
            dot = float(np.clip(np.dot(u_world, w), -1.0, 1.0))
            ang_err = math.degrees(math.acos(dot))
            # Prefer exact gravity alignment first, then minimum joint jump from previous pose
            score = ang_err * 20.0 + abs(e1_c - prev_e1_tilt) * 0.6 + abs(e2_c - prev_e2_rotary) * 0.35
            if score < best_score:
                best_score = score
                best_e1, best_e2, best_ang = e1_c, e2_c, ang_err

    return round(best_e1, 3), round(best_e2, 3), round(best_ang, 3)


def _compute_tool_gravity_angle_deg(T_world_tcp: np.ndarray, ext: ExternalAxesConfig) -> float:
    u_w = T_world_tcp[:3, 2]
    u_w = u_w / max(float(np.linalg.norm(u_w)), 1e-12)
    w = np.array(ext.optimal_tool_axis_world, dtype=np.float64)
    w = w / max(float(np.linalg.norm(w)), 1e-12)
    return round(math.degrees(math.acos(float(np.clip(np.dot(u_w, w), -1.0, 1.0)))), 3)


# =============================================================================
# Forward Kinematics & Jacobian Manipulability
# =============================================================================


def forward_kinematics(
    robot: RobotSpec,
    joints_deg: list[float],
    *,
    external_axes: Optional[ExternalAxesConfig] = None,
    e1_mm: Optional[float] = None,
    tool_length_mm: float = 0.0,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Compute 4x4 TCP world matrix and 3D positions of base, J1..J6, flange, and TCP."""
    ext = external_axes or ExternalAxesConfig()
    e1_val = ext.track_pos_mm if e1_mm is None else float(e1_mm)
    T = _base_transform(ext, e1_val, robot.base_frame_pose)
    pts: list[tuple[float, float, float]] = [(float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))]
    dh_fn = _dh_transform_modified if robot.dh.convention == "modified" else _dh_transform

    for i in range(6):
        th = math.radians(float(joints_deg[i]) + float(robot.dh.theta_offset_deg[i]))
        d = float(robot.dh.d[i])
        a = float(robot.dh.a[i])
        al = math.radians(float(robot.dh.alpha_deg[i]))
        T = T @ dh_fn(th, d, a, al)
        pts.append((float(T[0, 3]), float(T[1, 3]), float(T[2, 3])))

    has_tool = abs(tool_length_mm) > 1e-6 or any(abs(float(v)) > 1e-9 for v in robot.tool_frame_pose)
    if has_tool:
        T = T @ _tool_offset_matrix(tool_length_mm, robot.tool_frame_pose)
        pts.append((float(T[0, 3]), float(T[1, 3]), float(T[2, 3])))
    return T, pts


def compute_geometric_jacobian(
    robot: RobotSpec,
    joints_deg: list[float],
    *,
    tool_length_mm: float = 0.0,
    include_tool_frame: bool = True,
) -> np.ndarray:
    """Compute 6x6 geometric Jacobian J (linear rows in meters/rad, angular rows in rad/rad) in base frame."""
    T = np.eye(4, dtype=np.float64)
    origins: list[np.ndarray] = []
    z_axes: list[np.ndarray] = []
    is_mod = robot.dh.convention == "modified"

    for i in range(6):
        th = math.radians(float(joints_deg[i]) + float(robot.dh.theta_offset_deg[i]))
        d = float(robot.dh.d[i])
        a = float(robot.dh.a[i])
        al = math.radians(float(robot.dh.alpha_deg[i]))
        if is_mod:
            # In Craig Modified DH, joint i rotates around frame i's Z-axis (after Rx(alpha) * Tx(a))
            T_pre = T @ _dh_transform_modified(0.0, 0.0, a, al)
            origins.append(T_pre[:3, 3].copy())
            z_axes.append(T_pre[:3, 2].copy())
            T = T @ _dh_transform_modified(th, d, a, al)
        else:
            origins.append(T[:3, 3].copy())
            z_axes.append(T[:3, 2].copy())
            T = T @ _dh_transform(th, d, a, al)

    if include_tool_frame and (abs(tool_length_mm) > 1e-6 or any(abs(float(v)) > 1e-9 for v in robot.tool_frame_pose)):
        T = T @ _tool_offset_matrix(tool_length_mm, robot.tool_frame_pose)
    p_end = T[:3, 3]

    J = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        J[:3, i] = np.cross(z_axes[i], (p_end - origins[i]) * 0.001)
        J[3:, i] = z_axes[i]
    return J


def wrist_singularity_distance_deg(
    robot: RobotSpec,
    joints_deg: list[float],
    *,
    tool_length_mm: float = 0.0,
) -> float:
    """Return exact minimum angular distance (deg) to wrist J5=0 / J4-J6 collinear singularity."""
    J = compute_geometric_jacobian(robot, joints_deg, tool_length_mm=tool_length_mm)
    j5_mod = abs(_wrap_deg(joints_deg[4] + robot.dh.theta_offset_deg[4]))
    j5_dh_dist = min(j5_mod, abs(180.0 - j5_mod))
    sin_46 = min(1.0, float(np.linalg.norm(np.cross(J[3:, 3], J[3:, 5]))))
    j46_axis_deg = math.degrees(math.asin(sin_46))
    return min(j5_dh_dist, j46_axis_deg)


def analyze_singularities(
    robot: RobotSpec,
    joints_deg: list[float],
    *,
    tool_length_mm: float = 0.0,
    wrist_thresh_deg: float = 8.0,
    elbow_thresh_deg: float = 8.0,
) -> tuple[float, list[str], float]:
    """Return (yoshikawa_manipulability, singularity_flags, risk_0_to_1)."""
    J = compute_geometric_jacobian(robot, joints_deg, tool_length_mm=tool_length_mm)
    det_val = max(0.0, float(np.linalg.det(J @ J.T)))
    manip = math.sqrt(det_val)

    flags: list[str] = []
    risk = 0.0

    # 1. Wrist singularity: J5 effective DH angle near 0/+-180 deg OR physical J4/J6 axis collinearity
    j5_mod = abs(_wrap_deg(joints_deg[4] + robot.dh.theta_offset_deg[4]))
    j5_dh_dist = min(j5_mod, abs(180.0 - j5_mod))
    sin_46 = min(1.0, float(np.linalg.norm(np.cross(J[3:, 3], J[3:, 5]))))
    j46_axis_deg = math.degrees(math.asin(sin_46))
    j5_dist = min(j5_dh_dist, j46_axis_deg)
    if j5_dist < wrist_thresh_deg:
        flags.append("WRIST_J5_SINGULARITY")
        risk = max(risk, 1.0 - j5_dist / max(wrist_thresh_deg, 1e-3))

    # 2. Elbow singularity: arm fully stretched or folded
    if robot.kinematic_family == "spherical_wrist":
        phi_deg = math.degrees(math.atan2(robot.dh.d[3], robot.dh.a[2]))
        psi_deg = abs(_wrap_deg(joints_deg[2] + robot.dh.theta_offset_deg[2] - phi_deg))
        e_dist = min(psi_deg, abs(180.0 - psi_deg))
    else:
        j3_abs = abs(_wrap_deg(joints_deg[2]))
        e_dist = min(j3_abs, abs(180.0 - j3_abs))
    if e_dist < elbow_thresh_deg:
        flags.append("ELBOW_SINGULARITY")
        risk = max(risk, 1.0 - e_dist / max(elbow_thresh_deg, 1e-3))

    # 3. Shoulder (overhead) singularity: wrist center directly above J1 axis (in robot base frame)
    T_flange_local = _fk_base_flange(robot, joints_deg)
    wc = T_flange_local[:3, 3] - robot.dh.d[5] * T_flange_local[:3, 2]
    r_wc = math.hypot(float(wc[0]), float(wc[1]))
    r_min = max(65.0, abs(robot.dh.a[0]) * 0.25)
    if r_wc < r_min:
        flags.append("SHOULDER_SINGULARITY")
        risk = max(risk, 1.0 - r_wc / r_min)

    if manip < 0.03:
        risk = max(risk, min(1.0, (0.03 - manip) / 0.03))
    return round(manip, 5), flags, round(float(np.clip(risk, 0.0, 1.0)), 4)


def _fk_base_flange(robot: RobotSpec, joints_deg: list[float]) -> np.ndarray:
    """Fast 4x4 forward kinematics from robot base frame to J6 flange (ignoring base/tool offsets)."""
    T = np.eye(4, dtype=np.float64)
    dh_fn = _dh_transform_modified if robot.dh.convention == "modified" else _dh_transform
    for i in range(6):
        th = math.radians(float(joints_deg[i]) + float(robot.dh.theta_offset_deg[i]))
        T = T @ dh_fn(th, float(robot.dh.d[i]), float(robot.dh.a[i]), math.radians(float(robot.dh.alpha_deg[i])))
    return T


# =============================================================================
# Analytical 8-Configuration Inverse Kinematics
# =============================================================================


def _check_joint_limits(robot: RobotSpec, joints_deg: list[float]) -> bool:
    for q, (lo, hi) in zip(joints_deg, robot.joint_limits_deg):
        if q < lo - 1e-4 or q > hi + 1e-4:
            return False
    return True


def _solve_spherical_wrist_ik(
    robot: RobotSpec,
    T_flange: np.ndarray,
    prev_joints_deg: Optional[list[float]] = None,
) -> list[tuple[list[float], RobotConfigFlags]]:
    """Exact Pieper analytical 8-branch IK for 6R robots with alpha=[90,0,90,-90,90,0]."""
    a1, a2, a3 = robot.dh.a[0], robot.dh.a[1], robot.dh.a[2]
    d1, d4, d6 = robot.dh.d[0], robot.dh.d[3], robot.dh.d[5]
    offs = robot.dh.theta_offset_deg

    # Wrist center P_wc = P_flange - d6 * z_flange
    R_target = T_flange[:3, :3]
    p_wc = T_flange[:3, 3] - d6 * R_target[:, 2]
    wx, wy, wz = float(p_wc[0]), float(p_wc[1]), float(p_wc[2])
    r_xy = math.hypot(wx, wy)
    l_eff = math.hypot(a3, d4)
    phi = math.atan2(d4, a3)

    results: list[tuple[list[float], RobotConfigFlags]] = []
    for shoulder in (1, -1):
        if r_xy < 1e-7:
            th1 = math.radians(prev_joints_deg[0] + offs[0]) if prev_joints_deg else 0.0
            if shoulder < 0:
                th1 += math.pi
        else:
            th1 = math.atan2(wy, wx) + (0.0 if shoulder > 0 else math.pi)
        r_eff = (r_xy if shoulder > 0 else -r_xy) - a1
        s_eff = wz - d1

        cos_psi = (r_eff * r_eff + s_eff * s_eff - a2 * a2 - l_eff * l_eff) / max(2.0 * a2 * l_eff, 1e-12)
        if cos_psi < -1.0001 or cos_psi > 1.0001:
            continue
        cos_psi = max(-1.0, min(1.0, cos_psi))

        for elbow in (1, -1):
            psi = elbow * math.acos(cos_psi)
            sin_psi = math.sin(psi)
            th3 = psi + phi
            th2 = math.atan2(s_eff, r_eff) - math.atan2(l_eff * sin_psi, a2 + l_eff * cos_psi)

            # Orientation matrix R_03
            T01 = _dh_transform(th1, d1, a1, math.radians(robot.dh.alpha_deg[0]))
            T12 = _dh_transform(th2, 0.0, a2, math.radians(robot.dh.alpha_deg[1]))
            T23 = _dh_transform(th3, 0.0, a3, math.radians(robot.dh.alpha_deg[2]))
            R03 = (T01 @ T12 @ T23)[:3, :3]
            R36 = R03.T @ R_target

            c5 = max(-1.0, min(1.0, float(R36[2, 2])))
            for wrist in (1, -1):
                th5 = wrist * math.acos(c5)
                s5 = math.sin(th5)
                if abs(s5) > 1e-6:
                    th4 = math.atan2(float(R36[1, 2]) / s5, float(R36[0, 2]) / s5)
                    th6 = math.atan2(float(R36[2, 1]) / s5, -float(R36[2, 0]) / s5)
                else:
                    th4 = math.radians(prev_joints_deg[3] + offs[3]) if prev_joints_deg else 0.0
                    # When c5=+1 (th5=0): R36 = Rz(th4 + th6); when c5=-1 (th5=pi): R36 = Rz(th4 - th6)*Rx(pi)
                    if c5 >= 0.0:
                        th6 = math.atan2(float(R36[1, 0]), float(R36[0, 0])) - th4
                    else:
                        th6 = th4 - math.atan2(float(R36[1, 0]), float(R36[0, 0]))

                thetas_deg = [math.degrees(t) for t in (th1, th2, th3, th4, th5, th6)]
                joints = [_wrap_deg(thetas_deg[i] - offs[i]) for i in range(6)]
                results.append((joints, RobotConfigFlags(shoulder=shoulder, elbow=elbow, wrist=wrist)))
    return results


def _solve_ur_offset_wrist_ik(
    robot: RobotSpec,
    T_flange: np.ndarray,
    prev_joints_deg: Optional[list[float]] = None,
) -> list[tuple[list[float], RobotConfigFlags]]:
    """Closed-form 8-branch IK (Hawkins 2013) for Universal Robots UR10e DH convention."""
    a2, a3 = robot.dh.a[1], robot.dh.a[2]
    d1, d4, d5, d6 = robot.dh.d[0], robot.dh.d[3], robot.dh.d[4], robot.dh.d[5]
    offs = robot.dh.theta_offset_deg

    p05 = T_flange[:3, 3] - d6 * T_flange[:3, 2]
    r_05 = math.hypot(float(p05[0]), float(p05[1]))
    if r_05 < abs(d4) - 1e-6:
        return []
    phi1 = math.atan2(float(p05[1]), float(p05[0]))
    phi2 = math.acos(max(-1.0, min(1.0, d4 / max(r_05, 1e-12))))

    results: list[tuple[list[float], RobotConfigFlags]] = []
    for shoulder in (1, -1):
        th1 = phi1 + shoulder * phi2 + math.pi * 0.5
        s1, c1 = math.sin(th1), math.cos(th1)

        # Solve th5 from projection onto z1
        num5 = float(T_flange[0, 3]) * s1 - float(T_flange[1, 3]) * c1 - d4
        c5_raw = num5 / max(d6, 1e-12)
        if abs(c5_raw) > 1.0001:
            continue
        c5 = max(-1.0, min(1.0, c5_raw))

        for wrist in (1, -1):
            th5 = wrist * math.acos(c5)
            s5 = math.sin(th5)
            if abs(s5) > 1e-6:
                th6 = math.atan2(
                    (-float(T_flange[0, 1]) * s1 + float(T_flange[1, 1]) * c1) / s5,
                    (float(T_flange[0, 0]) * s1 - float(T_flange[1, 0]) * c1) / s5,
                )
            else:
                th6 = math.radians(prev_joints_deg[5] + offs[5]) if prev_joints_deg else 0.0

            T01 = _dh_transform(th1, d1, 0.0, math.pi * 0.5)
            T45 = _dh_transform(th5, d5, 0.0, -math.pi * 0.5)
            T56 = _dh_transform(th6, d6, 0.0, 0.0)
            T14 = np.linalg.inv(T01) @ T_flange @ np.linalg.inv(T45 @ T56)
            p13 = T14[:3, 3] - d4 * np.array([0.0, 0.0, 1.0])  # in frame 1, z3 is parallel to z1
            # Actually P13 lies in XY plane of frame 1 (since alpha2=alpha3=0, z offset = d4 along z3=z1)
            p13_x, p13_y = float(p13[0]), float(p13[1])
            dist2 = p13_x * p13_x + p13_y * p13_y
            cos_th3 = (dist2 - a2 * a2 - a3 * a3) / max(2.0 * a2 * a3, 1e-12)
            if abs(cos_th3) > 1.0001:
                continue
            cos_th3 = max(-1.0, min(1.0, cos_th3))

            for elbow in (1, -1):
                th3 = elbow * math.acos(cos_th3)
                # Note a2, a3 are negative in standard UR DH; atan2 handles sign cleanly via (a2 + a3*c3, a3*s3)
                k1 = a2 + a3 * math.cos(th3)
                k2 = a3 * math.sin(th3)
                th2 = math.atan2(p13_y, p13_x) - math.atan2(k2, k1)

                T12 = _dh_transform(th2, 0.0, a2, 0.0)
                T23 = _dh_transform(th3, 0.0, a3, 0.0)
                T34 = np.linalg.inv(T12 @ T23) @ T14
                th4 = math.atan2(float(T34[1, 0]), float(T34[0, 0]))

                thetas_deg = [math.degrees(t) for t in (th1, th2, th3, th4, th5, th6)]
                joints = [_wrap_deg(thetas_deg[i] - offs[i]) for i in range(6)]
                results.append((joints, RobotConfigFlags(shoulder=shoulder, elbow=elbow, wrist=wrist)))
    return results


def _pose_error_vec6(T_cur: np.ndarray, T_tgt: np.ndarray) -> np.ndarray:
    """6D task-space error vector: [dp_meters (3), SO(3) log orientation_rotvec_rad (3)] in base frame."""
    dp_m = (T_tgt[:3, 3] - T_cur[:3, 3]) * 0.001
    R_err = T_tgt[:3, :3] @ T_cur[:3, :3].T
    e_ori = np.array(matrix_to_rotvec(R_err), dtype=np.float64)
    return np.concatenate([dp_m, e_ori])


def _solve_dls_single_seed(
    robot: RobotSpec,
    T_flange_tgt: np.ndarray,
    seed_deg: list[float],
    *,
    max_iters: int = 55,
    lambda_init: float = 0.015,
    pos_tol_mm: float = 0.02,
    ori_tol_deg: float = 0.02,
    enforce_limits: bool = True,
) -> Optional[list[float]]:
    """Levenberg-Marquardt / Damped Least Squares 6-DOF IK for arbitrary non-orthogonal/offset-wrist DH."""
    q = np.array([float(v) for v in seed_deg], dtype=np.float64)
    lam = float(lambda_init)
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(max_iters):
        T_cur = _fk_base_flange(robot, q.tolist())
        pos_err = float(np.linalg.norm(T_flange_tgt[:3, 3] - T_cur[:3, 3]))
        ori_err = _rotation_error_deg(T_cur[:3, :3], T_flange_tgt[:3, :3])
        if pos_err <= pos_tol_mm and ori_err <= ori_tol_deg:
            return [_wrap_deg(float(v)) for v in q]

        err = _pose_error_vec6(T_cur, T_flange_tgt)
        err_norm = float(np.linalg.norm(err))
        J = compute_geometric_jacobian(robot, q.tolist(), tool_length_mm=0.0, include_tool_frame=False)
        A = J @ J.T + (lam * lam) * eye6
        try:
            dq_rad = J.T @ np.linalg.solve(A, err)
        except np.linalg.LinAlgError:
            lam = min(1.0, lam * 3.0)
            continue

        # Clamp per-step joint excursion for numerical stability
        dq_deg = np.degrees(dq_rad)
        max_step = float(np.max(np.abs(dq_deg)))
        if max_step > 28.0:
            dq_deg *= 28.0 / max_step

        q_cand = q + dq_deg
        if enforce_limits:
            for i in range(6):
                lo, hi = robot.joint_limits_deg[i]
                q_cand[i] = float(np.clip(q_cand[i], lo, hi))

        T_cand = _fk_base_flange(robot, q_cand.tolist())
        cand_norm = float(np.linalg.norm(_pose_error_vec6(T_cand, T_flange_tgt)))
        if cand_norm < err_norm:
            q = q_cand
            lam = max(1e-4, lam * 0.6)
        else:
            lam = min(1.5, lam * 2.5)
            if lam >= 1.49 and cand_norm > 0.25:
                break

    T_fin = _fk_base_flange(robot, q.tolist())
    pos_err = float(np.linalg.norm(T_flange_tgt[:3, 3] - T_fin[:3, 3]))
    ori_err = _rotation_error_deg(T_fin[:3, :3], T_flange_tgt[:3, :3])
    if pos_err <= 0.5 and ori_err <= 0.5:
        return [_wrap_deg(float(v)) for v in q]
    return None


def _solve_custom_dh_ik(
    robot: RobotSpec,
    T_flange: np.ndarray,
    prev_joints_deg: Optional[list[float]] = None,
) -> list[tuple[list[float], RobotConfigFlags]]:
    """Multi-start Damped Least Squares IK for non-orthogonal, offset-wrist & modified-DH 6X robots."""
    p_x, p_y = float(T_flange[0, 3]), float(T_flange[1, 3])
    base_yaw = math.degrees(math.atan2(p_y, p_x)) if math.hypot(p_x, p_y) > 10.0 else 0.0

    seeds: list[list[float]] = []
    if prev_joints_deg is not None:
        seeds.append(list(prev_joints_deg))
        # Also test flipped-wrist branch near previous posture
        q_flip = list(prev_joints_deg)
        q_flip[3] = _wrap_deg(q_flip[3] + 180.0)
        q_flip[4] = -q_flip[4]
        q_flip[5] = _wrap_deg(q_flip[5] + 180.0)
        seeds.append(q_flip)

    seeds.extend(
        [
            [base_yaw, -32.0, 42.0, 0.0, -45.0, 0.0],
            [base_yaw, -32.0, 42.0, 175.0, 45.0, -175.0],
            [base_yaw, -12.0, -52.0, 15.0, 50.0, -15.0],
            [_wrap_deg(base_yaw + 180.0), 35.0, -45.0, 0.0, -55.0, 0.0],
        ]
    )

    found: list[tuple[list[float], RobotConfigFlags]] = []
    for s_idx, seed in enumerate(seeds):
        sol = _solve_dls_single_seed(robot, T_flange, seed)
        if sol is None:
            continue
        # Deduplicate branches within 3 deg
        if any(max(abs(_wrap_deg(a - b)) for a, b in zip(sol, prev_s[0])) < 3.0 for prev_s in found):
            continue
        sh = 1 if abs(_wrap_deg(sol[0] - base_yaw)) < 90.0 else -1
        el = 1 if sol[2] >= 0.0 else -1
        wr = 1 if sol[4] >= 0.0 else -1
        found.append((sol, RobotConfigFlags(shoulder=sh, elbow=el, wrist=wr)))
        # Fast path during continuous trajectory tracking when prev_joints_deg converges cleanly
        if prev_joints_deg is not None and s_idx == 0 and abs(_wrap_deg(sol[4])) > 10.0:
            break
    return found


def inverse_kinematics_all(
    robot: RobotSpec,
    pose: RobotPose,
    *,
    external_axes: Optional[ExternalAxesConfig] = None,
    tool_length_mm: float = 0.0,
    prev_joints_deg: Optional[list[float]] = None,
    wrist_thresh_deg: float = 8.0,
) -> list[RobotIKSolution]:
    """Compute analytical (up to 8) or numerical DLS IK configurations with E1/E2 & custom frames."""
    ext = external_axes or ExternalAxesConfig()
    e1_val = float(pose.e1_mm) if pose.e1_mm is not None else float(ext.track_pos_mm)
    e1_tilt_val = (
        float(pose.e1_tilt_deg)
        if pose.e1_tilt_deg is not None
        else (float(ext.positioner_e1_tilt_deg) if ext.positioner_enabled else None)
    )
    e2_default = ext.positioner_e2_rotary_deg if ext.positioner_enabled else ext.turntable_angle_deg
    e2_val = float(pose.e2_deg) if pose.e2_deg is not None else float(e2_default)

    # Transform workpiece target pose -> world (via E1+E2 positioner or E2 turntable) -> robot base -> flange
    T_part = pose_to_matrix(pose)
    T_world_tcp = _workpiece_to_world_transform(ext, e2_val, e1_tilt_val) @ T_part
    T_base = _base_transform(ext, e1_val, robot.base_frame_pose)
    T_base_tcp = np.linalg.inv(T_base) @ T_world_tcp
    T_base_flange = T_base_tcp @ np.linalg.inv(_tool_offset_matrix(tool_length_mm, robot.tool_frame_pose))

    if robot.kinematic_family == "custom_dh" or robot.dh.convention == "modified":
        raw_branches = _solve_custom_dh_ik(robot, T_base_flange, prev_joints_deg=prev_joints_deg)
    elif robot.kinematic_family == "ur_offset_wrist":
        raw_branches = _solve_ur_offset_wrist_ik(robot, T_base_flange, prev_joints_deg=prev_joints_deg)
    else:
        raw_branches = _solve_spherical_wrist_ik(robot, T_base_flange, prev_joints_deg=prev_joints_deg)

    sols: list[RobotIKSolution] = []
    for joints, cfg in raw_branches:
        if prev_joints_deg is not None:
            joints = _unwrap_joints_within_limits(robot, joints, prev_joints_deg)

        T_fk, pts = forward_kinematics(
            robot,
            joints,
            external_axes=ext,
            e1_mm=e1_val,
            tool_length_mm=tool_length_mm,
        )
        pos_err = float(np.linalg.norm(T_fk[:3, 3] - T_world_tcp[:3, 3]))
        ori_err = _rotation_error_deg(T_fk[:3, :3], T_world_tcp[:3, :3])
        if pos_err > 1.0 or ori_err > 1.0:
            continue
        within = _check_joint_limits(robot, joints)
        manip, sings, risk = analyze_singularities(
            robot,
            joints,
            tool_length_mm=tool_length_mm,
            wrist_thresh_deg=wrist_thresh_deg,
        )
        sols.append(
            RobotIKSolution(
                joints_deg=[round(j, 4) for j in joints],
                e1_mm=round(e1_val, 3),
                e1_tilt_deg=round(e1_tilt_val, 3) if e1_tilt_val is not None else None,
                e2_deg=round(e2_val, 3),
                config=cfg,
                within_limits=within,
                pos_error_mm=round(pos_err, 5),
                ori_error_deg=round(ori_err, 5),
                manipulability=manip,
                singularities=sings,
                singularity_risk=risk,
                joint_positions_mm=[(round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in pts],
            )
        )

    sols.sort(key=lambda s: (not s.within_limits, len(s.singularities), s.singularity_risk, -s.manipulability))
    return sols


def _unwrap_joints_within_limits(
    robot: RobotSpec,
    joints_deg: list[float],
    prev_deg: list[float],
) -> list[float]:
    """Choose equivalent k*360 branch closest to prev_deg without violating joint limits (anti-windup)."""
    out: list[float] = []
    for i, (q, qp) in enumerate(zip(joints_deg, prev_deg)):
        lo, hi = robot.joint_limits_deg[i]
        best = q
        best_dist = abs(q - qp)
        for k in (-2, -1, 0, 1, 2):
            cand = q + 360.0 * k
            if lo - 1e-4 <= cand <= hi + 1e-4:
                d = abs(cand - qp)
                if d < best_dist:
                    best = cand
                    best_dist = d
        out.append(best)
    return out


# =============================================================================
# Trajectory Planning with Automatic Singularity, Redundancy & E1/E2 Avoidance
# =============================================================================


def _auto_optimize_external_axes(
    robot: RobotSpec,
    pose: RobotPose,
    ext: ExternalAxesConfig,
    prev_e1: float,
    prev_e2: float,
    prev_e1_tilt: float = 0.0,
) -> tuple[float, Optional[float], float]:
    """Optimize 2-axis Tilt-Rotary Positioner (E1 tilt + E2 rotary), or 1-axis turntable E2 + linear rail E1."""
    e1 = float(pose.e1_mm) if pose.e1_mm is not None else prev_e1
    e1_tilt: Optional[float] = (
        float(pose.e1_tilt_deg)
        if pose.e1_tilt_deg is not None
        else (prev_e1_tilt if ext.positioner_enabled else None)
    )
    e2 = float(pose.e2_deg) if pose.e2_deg is not None else prev_e2

    if ext.positioner_enabled:
        if pose.e1_tilt_deg is None or pose.e2_deg is None:
            opt_e1_t, opt_e2_r, _ = solve_tilt_rotary_positioner_angles(
                pose,
                ext,
                prev_e1_tilt=prev_e1_tilt,
                prev_e2_rotary=prev_e2,
            )
            if pose.e1_tilt_deg is None:
                e1_tilt = opt_e1_t
            if pose.e2_deg is None:
                e2 = opt_e2_r
    elif ext.turntable_enabled and pose.e2_deg is None:
        lo, hi = ext.turntable_limits_deg
        cx, cy, _ = ext.turntable_center_mm
        dx, dy = pose.x - cx, pose.y - cy
        if math.hypot(dx, dy) > 15.0:
            ang_now = math.degrees(math.atan2(dy, dx))
            desired_e2 = _wrap_deg(180.0 - ang_now)
            cand = desired_e2
            for k in (-1, 0, 1):
                c_k = desired_e2 + 360.0 * k
                if lo <= c_k <= hi and abs(c_k - prev_e2) < abs(cand - prev_e2):
                    cand = c_k
            e2 = max(lo, min(hi, cand))

    # Compute actual world target after E1+E2 positioner / E2 turntable before placing linear rail E1
    T_w = _workpiece_to_world_transform(ext, e2, e1_tilt) @ pose_to_matrix(pose)
    wx, wy = float(T_w[0, 3]), float(T_w[1, 3])

    sweet_r = robot.reach_mm * 0.62
    if ext.track_enabled and pose.e1_mm is None:
        lo, hi = ext.track_limits_mm
        target_e1 = wy if ext.track_axis == "y" else (wx - sweet_r)
        e1 = max(lo, min(hi, target_e1))

    return round(e1, 3), (round(e1_tilt, 3) if e1_tilt is not None else None), round(e2, 3)


def _damped_wrist_singularity_step(
    robot: RobotSpec,
    T_world_tcp: np.ndarray,
    prev_q: list[float],
    ext: ExternalAxesConfig,
    e1_mm: float,
    tool_length_mm: float,
    wrist_thresh_deg: float,
    damping_lambda_max: float,
) -> Optional[list[float]]:
    """Apply Damped Least Squares smooth J4/J6 redistribution when traversing |J5| < threshold."""
    T_base = _base_transform(ext, e1_mm, robot.base_frame_pose)
    T_flange_tgt = np.linalg.inv(T_base) @ T_world_tcp @ np.linalg.inv(
        _tool_offset_matrix(tool_length_mm, robot.tool_frame_pose)
    )
    q = np.array([float(v) for v in prev_q], dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(18):
        T_cur = _fk_base_flange(robot, q.tolist())
        err = _pose_error_vec6(T_cur, T_flange_tgt)
        if float(np.linalg.norm(err[:3])) < 0.0002 and float(np.linalg.norm(err[3:])) < 0.004:
            break
        j5_abs = min(abs(_wrap_deg(float(q[4]))), abs(180.0 - abs(_wrap_deg(float(q[4])))))
        prox = max(0.0, 1.0 - j5_abs / max(wrist_thresh_deg, 1.0))
        lam = max(0.01, damping_lambda_max * (prox * prox + 0.15))
        J = compute_geometric_jacobian(robot, q.tolist(), tool_length_mm=0.0, include_tool_frame=False)
        try:
            dq_rad = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * eye6, err)
        except np.linalg.LinAlgError:
            break
        dq_deg = np.degrees(dq_rad)
        # Bound per-iteration J4/J6 swing to prevent +/-180 deg wrist snap
        for j_i in (3, 5):
            dq_deg[j_i] = float(np.clip(dq_deg[j_i], -12.0, 12.0))
        q = q + dq_deg
        for i in range(6):
            lo, hi = robot.joint_limits_deg[i]
            q[i] = float(np.clip(q[i], lo, hi))

    T_fin, _ = forward_kinematics(robot, q.tolist(), external_axes=ext, e1_mm=e1_mm, tool_length_mm=tool_length_mm)
    pos_err = float(np.linalg.norm(T_fin[:3, 3] - T_world_tcp[:3, 3]))
    ori_err = _rotation_error_deg(T_fin[:3, :3], T_world_tcp[:3, :3])
    if pos_err > 1.5 or ori_err > 2.0:
        return None
    return [round(float(v), 4) for v in q]


MAX_ROBOT_WAYPOINTS = 5_000


def plan_robot_joint_trajectory(
    robot_key: str,
    poses: list[RobotPose],
    *,
    external_axes: Optional[ExternalAxesConfig] = None,
    tool_length_mm: float = 140.0,
    optimize_redundancy: bool = True,
    avoid_singularities: bool = True,
    seed_joints_deg: Optional[list[float]] = None,
    custom_robot: Optional[RobotSpec] = None,
    wrist_singularity_threshold_deg: float = 8.0,
    damping_lambda_max: float = 0.08,
) -> RobotTrajectorySolution:
    """Solve continuous 6-8X joint trajectory with E1+E2 positioner coordination & damped singularity avoidance."""
    if len(poses) > MAX_ROBOT_WAYPOINTS:
        raise ValueError(f"Pose count ({len(poses)}) exceeds MAX_ROBOT_WAYPOINTS ({MAX_ROBOT_WAYPOINTS}).")
    if not math.isfinite(tool_length_mm) or tool_length_mm < 0.0:
        raise ValueError("tool_length_mm must be finite and >= 0.")
    if not math.isfinite(wrist_singularity_threshold_deg) or not (0.0 < wrist_singularity_threshold_deg <= 60.0):
        raise ValueError("wrist_singularity_threshold_deg must be finite and in (0, 60].")
    if not math.isfinite(damping_lambda_max) or damping_lambda_max <= 0.0:
        raise ValueError("damping_lambda_max must be finite and > 0.")
    robot = custom_robot if custom_robot is not None else get_robot_spec(robot_key)
    ext = external_axes or ExternalAxesConfig(
        track_limits_mm=robot.default_track_limits_mm,
        turntable_limits_deg=robot.default_turntable_limits_deg,
    )

    waypoints: list[TrajectoryWaypointState] = []
    prev_q: Optional[list[float]] = list(seed_joints_deg) if seed_joints_deg is not None else None
    prev_e1 = ext.track_pos_mm
    prev_e1_tilt = ext.positioner_e1_tilt_deg
    prev_e2 = ext.positioner_e2_rotary_deg if ext.positioner_enabled else ext.turntable_angle_deg

    init_sing_count = 0
    final_sing_count = 0
    avoided_count = 0
    damped_steps = 0
    pos_sing_shifts = 0
    windup_clamped = 0
    reachable_count = 0
    max_jump = 0.0
    max_j4_j6_step = 0.0
    cycle_sec = 0.0
    prev_pos_xyz: Optional[np.ndarray] = None

    for idx, pose in enumerate(poses):
        e1_opt, e1_tilt_opt, e2_opt = _auto_optimize_external_axes(robot, pose, ext, prev_e1, prev_e2, prev_e1_tilt)
        p_eval = pose.model_copy(update={"e1_mm": e1_opt, "e1_tilt_deg": e1_tilt_opt, "e2_deg": e2_opt})
        base_sols = inverse_kinematics_all(
            robot,
            p_eval,
            external_axes=ext,
            tool_length_mm=tool_length_mm,
            prev_joints_deg=prev_q,
            wrist_thresh_deg=wrist_singularity_threshold_deg,
        )
        valid_base = [s for s in base_sols if s.within_limits]

        def pick_best(cands: list[RobotIKSolution]) -> Optional[RobotIKSolution]:
            if not cands:
                return None
            sing_w = 40.0 if avoid_singularities else 0.0
            risk_w = 25.0 if avoid_singularities else 0.0
            if prev_q is None:
                return min(cands, key=lambda s: (len(s.singularities) * sing_w, s.singularity_risk * risk_w, -s.manipulability))
            return min(
                cands,
                key=lambda s: (
                    len(s.singularities) * sing_w
                    + s.singularity_risk * risk_w
                    + sum(abs(a - b) * w for a, b, w in zip(s.joints_deg, prev_q, [1.5, 1.5, 1.2, 0.7, 0.9, 0.5]))
                ),
            )

        chosen = pick_best(valid_base)
        had_initial_sing = bool(
            chosen is None
            or chosen.singularities
            or chosen.singularity_risk > 0.35
            or abs(_wrap_deg(chosen.joints_deg[4])) < wrist_singularity_threshold_deg
        )
        if had_initial_sing:
            init_sing_count += 1

        rz_adj = 0.0
        avoidance_used = False
        damped_used = False
        pos_shift = (0.0, 0.0)

        # Stage A: If 2-axis Tilt-Rotary Positioner (E1+E2) is enabled and wrist singularity |J5|<thresh appears,
        # redistribute smoothly onto E1/E2 while keeping exact 0.00 mm workpiece TCP geometry!
        if (
            avoid_singularities
            and ext.positioner_enabled
            and e1_tilt_opt is not None
            and (
                chosen is None
                or "WRIST_J5_SINGULARITY" in chosen.singularities
                or abs(_wrap_deg(chosen.joints_deg[4])) < wrist_singularity_threshold_deg
            )
        ):
            best_pos_alt = chosen
            best_pos_shift = (0.0, 0.0)
            best_pos_sc = (
                (len(chosen.singularities) * 100.0 + chosen.singularity_risk * 50.0)
                if chosen is not None
                else 1e9
            )
            e1_lo, e1_hi = ext.positioner_e1_tilt_limits_deg
            e2_lo, e2_hi = ext.positioner_e2_rotary_limits_deg
            shift_grid = (
                (6.0, 0.0), (-6.0, 0.0), (10.0, 0.0), (-10.0, 0.0),
                (0.0, 12.0), (0.0, -12.0), (8.0, 14.0), (-8.0, -14.0),
                (14.0, 0.0), (-14.0, 0.0),
            )
            for de1, de2 in shift_grid:
                cand_e1_t = max(e1_lo, min(e1_hi, e1_tilt_opt + de1))
                cand_e2 = max(e2_lo, min(e2_hi, e2_opt + de2))
                p_shift = p_eval.model_copy(update={"e1_tilt_deg": cand_e1_t, "e2_deg": cand_e2})
                alt_sols = [
                    s
                    for s in inverse_kinematics_all(
                        robot,
                        p_shift,
                        external_axes=ext,
                        tool_length_mm=tool_length_mm,
                        prev_joints_deg=prev_q,
                        wrist_thresh_deg=wrist_singularity_threshold_deg,
                    )
                    if s.within_limits
                ]
                alt = pick_best(alt_sols)
                if alt is None:
                    continue
                j46_pen = (
                    (abs(alt.joints_deg[3] - prev_q[3]) + abs(alt.joints_deg[5] - prev_q[5])) * 0.1
                    if prev_q is not None
                    else 0.0
                )
                sc = len(alt.singularities) * 100.0 + alt.singularity_risk * 50.0 + (abs(de1) + 0.5 * abs(de2)) * 0.8 + j46_pen
                if sc < best_pos_sc - 1e-4:
                    best_pos_sc = sc
                    best_pos_alt = alt
                    best_pos_shift = (round(cand_e1_t - e1_tilt_opt, 2), round(cand_e2 - e2_opt, 2))
                    if not alt.singularities and abs(_wrap_deg(alt.joints_deg[4])) >= wrist_singularity_threshold_deg:
                        break
            if best_pos_alt is not None and best_pos_alt is not chosen:
                chosen = best_pos_alt
                e1_tilt_opt = chosen.e1_tilt_deg
                e2_opt = chosen.e2_deg
                p_eval = p_eval.model_copy(update={"e1_tilt_deg": e1_tilt_opt, "e2_deg": e2_opt})
                pos_shift = best_pos_shift
                avoidance_used = True
                pos_sing_shifts += 1
                if had_initial_sing and not chosen.singularities:
                    avoided_count += 1

        # Stage B: Automatic redundancy avoidance via 6th-axis tool-spin (rz) and slight tilt
        # Strictly gated on optimize_redundancy=True so 6-DOF locked TCP orientations are never altered.
        if optimize_redundancy and (
            chosen is None or chosen.singularities or chosen.singularity_risk > 0.25
        ):
            best_alt = chosen
            best_alt_rz = 0.0
            best_score = (
                (len(chosen.singularities) * 100.0 + chosen.singularity_risk * 50.0 - chosen.manipulability * 10.0)
                if chosen is not None
                else 1e9
            )
            rz_candidates = [15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0]
            tilt_candidates = [0.0, 6.0, -6.0, 12.0]
            for tilt_d in tilt_candidates:
                if best_alt is not None and not best_alt.singularities and best_alt.singularity_risk < 0.12:
                    break
                for d_rz in rz_candidates:
                    p_try = p_eval.model_copy(
                        update={
                            "rz_deg": _wrap_deg(p_eval.rz_deg + d_rz),
                            "ry_deg": p_eval.ry_deg + tilt_d,
                        }
                    )
                    alt_sols = [
                        s
                        for s in inverse_kinematics_all(
                            robot,
                            p_try,
                            external_axes=ext,
                            tool_length_mm=tool_length_mm,
                            prev_joints_deg=prev_q,
                            wrist_thresh_deg=wrist_singularity_threshold_deg,
                        )
                        if s.within_limits
                    ]
                    alt = pick_best(alt_sols)
                    if alt is None:
                        continue
                    jump_pen = (
                        max(abs(a - b) for a, b in zip(alt.joints_deg, prev_q)) * 0.15 if prev_q is not None else 0.0
                    )
                    sc = len(alt.singularities) * 100.0 + alt.singularity_risk * 50.0 + abs(tilt_d) * 1.5 + jump_pen - alt.manipulability * 10.0
                    if sc < best_score - 1e-4:
                        best_score = sc
                        best_alt = alt
                        best_alt_rz = d_rz

            if best_alt is not None and (
                chosen is None
                or len(best_alt.singularities) < len(chosen.singularities)
                or best_alt.singularity_risk < chosen.singularity_risk - 0.05
            ):
                chosen = best_alt
                rz_adj = best_alt_rz
                avoidance_used = True
                if had_initial_sing and not chosen.singularities:
                    avoided_count += 1

        # Stage C: Damped J4/J6 smooth redistribution if traversing near wrist singularity with large J4/J6 jump
        if (
            avoid_singularities
            and chosen is not None
            and prev_q is not None
            and (
                abs(_wrap_deg(chosen.joints_deg[4])) < wrist_singularity_threshold_deg * 1.25
                or abs(chosen.joints_deg[3] - prev_q[3]) > 45.0
                or abs(chosen.joints_deg[5] - prev_q[5]) > 45.0
            )
            and (had_initial_sing or abs(_wrap_deg(prev_q[4])) < wrist_singularity_threshold_deg * 1.5)
        ):
            T_tgt_w = _workpiece_to_world_transform(ext, chosen.e2_deg, chosen.e1_tilt_deg) @ pose_to_matrix(
                p_eval.model_copy(update={"rz_deg": _wrap_deg(p_eval.rz_deg + rz_adj)})
            )
            q_damped = _damped_wrist_singularity_step(
                robot,
                T_tgt_w,
                prev_q,
                ext,
                chosen.e1_mm,
                tool_length_mm,
                wrist_singularity_threshold_deg,
                damping_lambda_max,
            )
            if q_damped is not None:
                raw_j46 = abs(chosen.joints_deg[3] - prev_q[3]) + abs(chosen.joints_deg[5] - prev_q[5])
                dmp_j46 = abs(q_damped[3] - prev_q[3]) + abs(q_damped[5] - prev_q[5])
                if dmp_j46 < raw_j46 - 2.0:
                    _, pts_d = forward_kinematics(
                        robot, q_damped, external_axes=ext, e1_mm=chosen.e1_mm, tool_length_mm=tool_length_mm
                    )
                    manip_d, sings_d, risk_d = analyze_singularities(
                        robot, q_damped, tool_length_mm=tool_length_mm, wrist_thresh_deg=wrist_singularity_threshold_deg
                    )
                    chosen = chosen.model_copy(
                        update={
                            "joints_deg": q_damped,
                            "manipulability": manip_d,
                            "singularities": sings_d,
                            "singularity_risk": risk_d,
                            "joint_positions_mm": [(round(p[0], 2), round(p[1], 2), round(p[2], 2)) for p in pts_d],
                        }
                    )
                    damped_used = True
                    avoidance_used = True
                    damped_steps += 1

        if chosen is None:
            fallback = base_sols[0] if base_sols else None
            q_now = fallback.joints_deg if fallback else (prev_q or [0.0, -30.0, 45.0, 0.0, 45.0, 0.0])
            pts_now = fallback.joint_positions_mm if fallback else []
            sings_now = (fallback.singularities if fallback else []) + ["UNREACHABLE"]
            final_sing_count += 1
            waypoints.append(
                TrajectoryWaypointState(
                    index=idx,
                    pose_world=[pose.x, pose.y, pose.z, pose.rx_deg, pose.ry_deg, pose.rz_deg],
                    joints_deg=q_now,
                    e1_mm=e1_opt,
                    e1_tilt_deg=e1_tilt_opt,
                    e2_deg=e2_opt,
                    config_label="ERR",
                    manipulability=0.0,
                    singularity_risk=1.0,
                    singularities=sings_now,
                    avoidance_applied=False,
                    rz_adjustment_deg=0.0,
                    max_joint_step_deg=0.0,
                    joint_positions_mm=pts_now,
                )
            )
            continue

        reachable_count += 1
        if chosen.singularities:
            final_sing_count += 1

        # Anti-windup check for J4/J6 near +/- limit margin
        q_final = list(chosen.joints_deg)
        for j_i in (3, 5):
            lo, hi = robot.joint_limits_deg[j_i]
            if q_final[j_i] > hi - 15.0 and (q_final[j_i] - 360.0) >= lo + 15.0:
                q_final[j_i] = round(q_final[j_i] - 360.0, 4)
                windup_clamped += 1
            elif q_final[j_i] < lo + 15.0 and (q_final[j_i] + 360.0) <= hi - 15.0:
                q_final[j_i] = round(q_final[j_i] + 360.0, 4)
                windup_clamped += 1

        step_max = 0.0
        if prev_q is not None:
            step_max = max(abs(a - b) for a, b in zip(q_final, prev_q))
            max_jump = max(max_jump, step_max)
            j46_step = max(abs(q_final[3] - prev_q[3]), abs(q_final[5] - prev_q[5]))
            max_j4_j6_step = max(max_j4_j6_step, j46_step)
            t_j = max(abs(a - b) / max(v, 1.0) for a, b, v in zip(q_final, prev_q, robot.max_joint_vel_deg_s))
            p_cur = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
            t_lin = (
                float(np.linalg.norm(p_cur - prev_pos_xyz)) / max(pose.feed_mm_min / 60.0, 1.0)
                if prev_pos_xyz is not None
                else 0.0
            )
            cycle_sec += max(t_j, t_lin, 0.02)

        T_fk_final, _ = forward_kinematics(
            robot, q_final, external_axes=ext, e1_mm=chosen.e1_mm, tool_length_mm=tool_length_mm
        )
        grav_ang = _compute_tool_gravity_angle_deg(T_fk_final, ext)
        rx_w, ry_w, rz_w = matrix_to_euler_zyx(T_fk_final[:3, :3])

        prev_q = q_final
        prev_e1 = chosen.e1_mm
        if chosen.e1_tilt_deg is not None:
            prev_e1_tilt = chosen.e1_tilt_deg
        prev_e2 = chosen.e2_deg
        prev_pos_xyz = np.array([pose.x, pose.y, pose.z], dtype=np.float64)

        pose_world_list = (
            [
                round(float(T_fk_final[0, 3]), 3),
                round(float(T_fk_final[1, 3]), 3),
                round(float(T_fk_final[2, 3]), 3),
                round(rx_w, 3),
                round(ry_w, 3),
                round(rz_w, 3),
            ]
            if (ext.positioner_enabled or avoidance_used)
            else [pose.x, pose.y, pose.z, pose.rx_deg, pose.ry_deg, round(_wrap_deg(pose.rz_deg + rz_adj), 3)]
        )

        waypoints.append(
            TrajectoryWaypointState(
                index=idx,
                pose_world=pose_world_list,
                joints_deg=q_final,
                e1_mm=chosen.e1_mm,
                e1_tilt_deg=chosen.e1_tilt_deg,
                e2_deg=chosen.e2_deg,
                config_label=chosen.config.label,
                manipulability=chosen.manipulability,
                singularity_risk=chosen.singularity_risk,
                singularities=chosen.singularities,
                avoidance_applied=avoidance_used,
                damped_singularity_step=damped_used,
                positioner_shift_deg=pos_shift,
                tool_gravity_angle_deg=grav_ang,
                rz_adjustment_deg=round(rz_adj, 2),
                max_joint_step_deg=round(step_max, 3),
                joint_positions_mm=chosen.joint_positions_mm,
            )
        )

    if waypoints:
        j_arr = np.array([w.joints_deg for w in waypoints], dtype=np.float64)
        j_min = [round(float(x), 2) for x in j_arr.min(axis=0)]
        j_max = [round(float(x), 2) for x in j_arr.max(axis=0)]
        e1_vals = [w.e1_mm for w in waypoints]
        e1_t_vals = [w.e1_tilt_deg for w in waypoints if w.e1_tilt_deg is not None] or [0.0]
        e2_vals = [w.e2_deg for w in waypoints]
        grav_vals = [w.tool_gravity_angle_deg for w in waypoints]
        min_manip = min(w.manipulability for w in waypoints)
        min_j5 = min(
            wrist_singularity_distance_deg(robot, w.joints_deg, tool_length_mm=tool_length_mm)
            for w in waypoints
            if len(w.joints_deg) >= 6
        ) if any(len(w.joints_deg) >= 6 for w in waypoints) else 0.0
        sing_blocked = any(
            wrist_singularity_distance_deg(robot, w.joints_deg, tool_length_mm=tool_length_mm) < 1.0
            for w in waypoints
            if len(w.joints_deg) >= 6
        )
    else:
        j_min, j_max = [0.0] * 6, [0.0] * 6
        e1_vals, e1_t_vals, e2_vals, grav_vals = [0.0], [0.0], [0.0], [0.0]
        min_manip, min_j5 = 0.0, 0.0
        sing_blocked = False

    return RobotTrajectorySolution(
        robot_key=robot.key,
        robot_name=robot.name,
        kinematic_family=robot.kinematic_family,
        external_axes=ext,
        waypoint_count=len(poses),
        reachable_count=reachable_count,
        all_reachable=(reachable_count == len(poses) and len(poses) > 0),
        singularity_warnings_initial=init_sing_count,
        singularity_warnings_final=final_sing_count,
        avoided_singularities=avoided_count,
        singularity_damped_steps=damped_steps,
        positioner_singularity_shifts=pos_sing_shifts,
        windup_clamped_steps=windup_clamped,
        min_manipulability=round(min_manip, 5),
        min_abs_j5_deg=round(min_j5, 3),
        singularity_blocked=sing_blocked,
        max_joint_jump_deg=round(max_jump, 3),
        max_j4_j6_step_deg=round(max_j4_j6_step, 3),
        joint_min_deg=j_min,
        joint_max_deg=j_max,
        e1_range_mm=(round(min(e1_vals), 2), round(max(e1_vals), 2)),
        e1_tilt_range_deg=(round(min(e1_t_vals), 2), round(max(e1_t_vals), 2)),
        e2_range_deg=(round(min(e2_vals), 2), round(max(e2_vals), 2)),
        positioner_enabled=ext.positioner_enabled,
        max_gravity_angle_deg=round(max(grav_vals), 3),
        mean_gravity_angle_deg=round(sum(grav_vals) / max(len(grav_vals), 1), 3),
        estimated_cycle_time_sec=round(cycle_sec, 2),
        tool_length_mm=float(tool_length_mm),
        target_poses_digest=compute_robot_poses_digest(poses),
        waypoints=waypoints,
    )


# =============================================================================
# 3D Reachability & Manipulability Map
# =============================================================================


def compute_reachability_map(
    robot_key: str,
    *,
    center_mm: tuple[float, float, float] = (1100.0, 0.0, 650.0),
    span_mm: tuple[float, float, float] = (900.0, 900.0, 600.0),
    grid_counts: tuple[int, int, int] = (5, 5, 4),
    tool_orientation_deg: tuple[float, float, float] = (0.0, 180.0, 0.0),
    tool_length_mm: float = 140.0,
    external_axes: Optional[ExternalAxesConfig] = None,
) -> ReachabilityMapResult:
    """Evaluate 3D workspace reachability, valid IK config count (0..8), and manipulability."""
    robot = get_robot_spec(robot_key)
    ext = external_axes or ExternalAxesConfig()
    nx, ny, nz = (max(2, min(12, int(g))) for g in grid_counts)
    cx, cy, cz = center_mm
    sx, sy, sz = span_mm

    xs = np.linspace(cx - sx * 0.5, cx + sx * 0.5, nx)
    ys = np.linspace(cy - sy * 0.5, cy + sy * 0.5, ny)
    zs = np.linspace(cz - sz * 0.5, cz + sz * 0.5, nz)

    cells: list[ReachabilityCell] = []
    reach_cnt = 0
    sweet_cnt = 0
    manip_sum = 0.0

    for x in xs:
        for y in ys:
            for z in zs:
                p = RobotPose(
                    x=float(x),
                    y=float(y),
                    z=float(z),
                    rx_deg=tool_orientation_deg[0],
                    ry_deg=tool_orientation_deg[1],
                    rz_deg=tool_orientation_deg[2],
                )
                sols = [
                    s
                    for s in inverse_kinematics_all(
                        robot,
                        p,
                        external_axes=ext,
                        tool_length_mm=tool_length_mm,
                    )
                    if s.within_limits
                ]
                if sols:
                    best = sols[0]
                    reach_cnt += 1
                    manip_sum += best.manipulability
                    score = float(np.clip((1.0 - 0.65 * best.singularity_risk) * min(1.0, best.manipulability / 0.12 + 0.35), 0.1, 1.0))
                    if score >= 0.65 and not best.singularities:
                        sweet_cnt += 1
                    cells.append(
                        ReachabilityCell(
                            x=round(float(x), 1),
                            y=round(float(y), 1),
                            z=round(float(z), 1),
                            reachable=True,
                            valid_configs=len(sols),
                            manipulability=best.manipulability,
                            singularity_risk=best.singularity_risk,
                            score=round(score, 3),
                        )
                    )
                else:
                    cells.append(
                        ReachabilityCell(
                            x=round(float(x), 1),
                            y=round(float(y), 1),
                            z=round(float(z), 1),
                            reachable=False,
                            valid_configs=0,
                            manipulability=0.0,
                            singularity_risk=1.0,
                            score=0.0,
                        )
                    )

    total = len(cells)
    return ReachabilityMapResult(
        robot_key=robot.key,
        robot_name=robot.name,
        e1_mm=ext.track_pos_mm,
        e2_deg=ext.turntable_angle_deg,
        total_cells=total,
        reachable_cells=reach_cnt,
        reachable_percent=round(100.0 * reach_cnt / max(total, 1), 2),
        sweet_spot_cells=sweet_cnt,
        mean_manipulability=round(manip_sum / max(reach_cnt, 1), 5),
        bounds_mm={
            "x": [round(float(xs[0]), 1), round(float(xs[-1]), 1)],
            "y": [round(float(ys[0]), 1), round(float(ys[-1]), 1)],
            "z": [round(float(zs[0]), 1), round(float(zs[-1]), 1)],
        },
        cells=cells,
    )


__all__ = [
    "ReachabilityCell",
    "ReachabilityMapResult",
    "RobotConfigFlags",
    "RobotIKSolution",
    "RobotPose",
    "RobotTrajectorySolution",
    "TrajectoryWaypointState",
    "analyze_singularities",
    "compute_geometric_jacobian",
    "compute_reachability_map",
    "euler_zyx_to_matrix",
    "forward_kinematics",
    "inverse_kinematics_all",
    "matrix_to_euler_zyx",
    "matrix_to_quaternion",
    "matrix_to_rotvec",
    "plan_robot_joint_trajectory",
    "pose_to_matrix",
    "solve_tilt_rotary_positioner_angles",
]
