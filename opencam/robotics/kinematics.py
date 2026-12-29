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

import math
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from .catalog import ExternalAxesConfig, RobotSpec, get_robot_spec

# =============================================================================
# Data Models
# =============================================================================


class RobotPose(BaseModel):
    """6-DOF Cartesian pose in world/workpiece coordinates (mm, ZYX Euler deg) + optional E1/E2."""

    x: float
    y: float
    z: float
    rx_deg: float = 0.0
    ry_deg: float = 180.0
    rz_deg: float = 0.0
    e1_mm: Optional[float] = None
    e2_deg: Optional[float] = None
    feed_mm_min: float = 1500.0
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
    """Single analytical IK solution with joint angles, accuracy & singularity metrics."""

    joints_deg: list[float]
    e1_mm: float = 0.0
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
    """Solved 6-8X joint state along a robot toolpath with singularity & windup telemetry."""

    index: int
    pose_world: list[float]  # [x, y, z, rx_deg, ry_deg, rz_deg]
    joints_deg: list[float]
    e1_mm: float = 0.0
    e2_deg: float = 0.0
    config_label: str = "FUN"
    manipulability: float = 0.0
    singularity_risk: float = 0.0
    singularities: list[str] = Field(default_factory=list)
    avoidance_applied: bool = False
    rz_adjustment_deg: float = 0.0
    max_joint_step_deg: float = 0.0
    joint_positions_mm: list[tuple[float, float, float]] = Field(default_factory=list)


class RobotTrajectorySolution(BaseModel):
    """Complete solved 6-8X joint trajectory with singularity avoidance & cycle metrics."""

    robot_key: str
    robot_name: str
    external_axes: ExternalAxesConfig
    waypoint_count: int
    reachable_count: int
    all_reachable: bool
    singularity_warnings_initial: int
    singularity_warnings_final: int
    avoided_singularities: int
    windup_clamped_steps: int
    min_manipulability: float
    max_joint_jump_deg: float
    joint_min_deg: list[float]
    joint_max_deg: list[float]
    e1_range_mm: tuple[float, float]
    e2_range_deg: tuple[float, float]
    estimated_cycle_time_sec: float
    waypoints: list[TrajectoryWaypointState] = Field(default_factory=list)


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
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        if R[0, 1] < 0:
            axis[1] = -axis[1]
        if R[0, 2] < 0:
            axis[2] = -axis[2]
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


def _base_transform(ext: ExternalAxesConfig, e1_mm: float) -> np.ndarray:
    """World transform of robot base when mounted on optional 7th linear rail E1."""
    T = np.eye(4, dtype=np.float64)
    if ext.track_enabled:
        if ext.track_axis == "y":
            T[1, 3] = e1_mm
        else:
            T[0, 3] = e1_mm
    return T


def _workpiece_to_world_transform(ext: ExternalAxesConfig, e2_deg: float) -> np.ndarray:
    """Transform a workpiece pose rotated by 8th rotary table positioner E2 into world frame."""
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


def _tool_offset_matrix(tool_z_mm: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = tool_z_mm
    return T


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
    T = _base_transform(ext, e1_val)
    pts: list[tuple[float, float, float]] = [(float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))]

    for i in range(6):
        th = math.radians(float(joints_deg[i]) + float(robot.dh.theta_offset_deg[i]))
        d = float(robot.dh.d[i])
        a = float(robot.dh.a[i])
        al = math.radians(float(robot.dh.alpha_deg[i]))
        T = T @ _dh_transform(th, d, a, al)
        pts.append((float(T[0, 3]), float(T[1, 3]), float(T[2, 3])))

    if abs(tool_length_mm) > 1e-6:
        T = T @ _tool_offset_matrix(tool_length_mm)
        pts.append((float(T[0, 3]), float(T[1, 3]), float(T[2, 3])))
    return T, pts


def compute_geometric_jacobian(
    robot: RobotSpec,
    joints_deg: list[float],
    *,
    tool_length_mm: float = 0.0,
) -> np.ndarray:
    """Compute 6x6 geometric Jacobian J (linear rows in meters/rad, angular rows in rad/rad)."""
    T = np.eye(4, dtype=np.float64)
    origins: list[np.ndarray] = []
    z_axes: list[np.ndarray] = []

    for i in range(6):
        origins.append(T[:3, 3].copy())
        z_axes.append(T[:3, 2].copy())
        th = math.radians(float(joints_deg[i]) + float(robot.dh.theta_offset_deg[i]))
        T = T @ _dh_transform(th, float(robot.dh.d[i]), float(robot.dh.a[i]), math.radians(float(robot.dh.alpha_deg[i])))

    if abs(tool_length_mm) > 1e-6:
        T = T @ _tool_offset_matrix(tool_length_mm)
    p_end = T[:3, 3]

    J = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        # Convert mm -> meters so linear & angular scales are balanced for Yoshikawa manipulability
        J[:3, i] = np.cross(z_axes[i], (p_end - origins[i]) * 0.001)
        J[3:, i] = z_axes[i]
    return J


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

    # 1. Wrist singularity: J5 near 0 or +-180 deg (axes J4 and J6 become collinear)
    j5_mod = abs(_wrap_deg(joints_deg[4]))
    j5_dist = min(j5_mod, abs(180.0 - j5_mod))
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

    # 3. Shoulder (overhead) singularity: wrist center directly above J1 axis
    T_flange, pts = forward_kinematics(robot, joints_deg, tool_length_mm=0.0)
    wc = T_flange[:3, 3] - robot.dh.d[5] * T_flange[:3, 2]
    r_wc = math.hypot(float(wc[0]), float(wc[1]))
    r_min = max(65.0, abs(robot.dh.a[0]) * 0.25)
    if r_wc < r_min:
        flags.append("SHOULDER_SINGULARITY")
        risk = max(risk, 1.0 - r_wc / r_min)

    if manip < 0.03:
        risk = max(risk, min(1.0, (0.03 - manip) / 0.03))
    return round(manip, 5), flags, round(float(np.clip(risk, 0.0, 1.0)), 4)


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


def inverse_kinematics_all(
    robot: RobotSpec,
    pose: RobotPose,
    *,
    external_axes: Optional[ExternalAxesConfig] = None,
    tool_length_mm: float = 0.0,
    prev_joints_deg: Optional[list[float]] = None,
) -> list[RobotIKSolution]:
    """Compute up to 8 analytical IK configurations for a target pose with external axes E1/E2."""
    ext = external_axes or ExternalAxesConfig()
    e1_val = float(pose.e1_mm) if pose.e1_mm is not None else float(ext.track_pos_mm)
    e2_val = float(pose.e2_deg) if pose.e2_deg is not None else float(ext.turntable_angle_deg)

    # Transform workpiece target pose -> world (via E2 turntable) -> robot base (via E1 track) -> flange (via -tool_z)
    T_part = pose_to_matrix(pose)
    T_world_tcp = _workpiece_to_world_transform(ext, e2_val) @ T_part
    T_base = _base_transform(ext, e1_val)
    T_base_tcp = np.linalg.inv(T_base) @ T_world_tcp
    T_base_flange = T_base_tcp @ np.linalg.inv(_tool_offset_matrix(tool_length_mm))

    if robot.kinematic_family == "ur_offset_wrist":
        raw_branches = _solve_ur_offset_wrist_ik(robot, T_base_flange, prev_joints_deg=prev_joints_deg)
    else:
        raw_branches = _solve_spherical_wrist_ik(robot, T_base_flange, prev_joints_deg=prev_joints_deg)

    sols: list[RobotIKSolution] = []
    for joints, cfg in raw_branches:
        # Adjust multi-turn J4/J6 to stay closest to prev_joints while inside limits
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
        manip, sings, risk = analyze_singularities(robot, joints, tool_length_mm=tool_length_mm)
        sols.append(
            RobotIKSolution(
                joints_deg=[round(j, 4) for j in joints],
                e1_mm=round(e1_val, 3),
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

    # Sort best valid, singularity-free, highest manipulability first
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
) -> tuple[float, float]:
    """Optimize 7th linear rail (E1) and 8th rotary positioner (E2) to keep target in sweet spot."""
    e1 = float(pose.e1_mm) if pose.e1_mm is not None else prev_e1
    e2 = float(pose.e2_deg) if pose.e2_deg is not None else prev_e2

    sweet_r = robot.reach_mm * 0.58
    if ext.track_enabled and pose.e1_mm is None:
        lo, hi = ext.track_limits_mm
        target_e1 = (pose.y if ext.track_axis == "y" else pose.x) - (sweet_r if ext.track_axis == "x" else 0.0)
        # Keep robot base smoothly following long workpieces along rail
        if ext.track_axis == "y":
            target_e1 = pose.y
        else:
            target_e1 = pose.x - sweet_r * 0.85
        e1 = max(lo, min(hi, target_e1))

    if ext.turntable_enabled and pose.e2_deg is None:
        lo, hi = ext.turntable_limits_deg
        cx, cy, _ = ext.turntable_center_mm
        dx, dy = pose.x - cx, pose.y - cy
        if math.hypot(dx, dy) > 15.0:
            # Rotate workpiece on turntable so feature faces toward robot base (-X direction from turntable)
            ang_now = math.degrees(math.atan2(dy, dx))
            desired_e2 = _wrap_deg(180.0 - ang_now)
            # Smooth unwrap relative to prev_e2
            cand = desired_e2
            for k in (-1, 0, 1):
                c_k = desired_e2 + 360.0 * k
                if lo <= c_k <= hi and abs(c_k - prev_e2) < abs(cand - prev_e2):
                    cand = c_k
            e2 = max(lo, min(hi, cand))

    return round(e1, 3), round(e2, 3)


def plan_robot_joint_trajectory(
    robot_key: str,
    poses: list[RobotPose],
    *,
    external_axes: Optional[ExternalAxesConfig] = None,
    tool_length_mm: float = 140.0,
    optimize_redundancy: bool = True,
    avoid_singularities: bool = True,
    seed_joints_deg: Optional[list[float]] = None,
) -> RobotTrajectorySolution:
    """Solve continuous 6-8X joint trajectory with singularity & windup avoidance."""
    robot = get_robot_spec(robot_key)
    ext = external_axes or ExternalAxesConfig(
        track_limits_mm=robot.default_track_limits_mm,
        turntable_limits_deg=robot.default_turntable_limits_deg,
    )

    waypoints: list[TrajectoryWaypointState] = []
    prev_q: Optional[list[float]] = list(seed_joints_deg) if seed_joints_deg is not None else None
    prev_e1 = ext.track_pos_mm
    prev_e2 = ext.turntable_angle_deg

    init_sing_count = 0
    final_sing_count = 0
    avoided_count = 0
    windup_clamped = 0
    reachable_count = 0
    max_jump = 0.0
    cycle_sec = 0.0
    prev_pos_xyz: Optional[np.ndarray] = None

    for idx, pose in enumerate(poses):
        e1_opt, e2_opt = _auto_optimize_external_axes(robot, pose, ext, prev_e1, prev_e2)
        p_eval = pose.model_copy(update={"e1_mm": e1_opt, "e2_deg": e2_opt})
        base_sols = inverse_kinematics_all(
            robot,
            p_eval,
            external_axes=ext,
            tool_length_mm=tool_length_mm,
            prev_joints_deg=prev_q,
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
        had_initial_sing = bool(chosen is None or chosen.singularities or chosen.singularity_risk > 0.35)
        if had_initial_sing:
            init_sing_count += 1

        rz_adj = 0.0
        avoidance_used = False

        # Automatic singularity & redundancy avoidance via 6th-axis tool-spin (rz) and slight tilt/E1 shift
        if (avoid_singularities or optimize_redundancy) and (chosen is None or chosen.singularities or chosen.singularity_risk > 0.25):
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

        if chosen is None:
            # Fallback to nearest solution even if out-of-limits so trajectory telemetry stays complete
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
            # Joint velocity limited segment time
            t_j = max(abs(a - b) / max(v, 1.0) for a, b, v in zip(q_final, prev_q, robot.max_joint_vel_deg_s))
            p_cur = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
            t_lin = (
                float(np.linalg.norm(p_cur - prev_pos_xyz)) / max(pose.feed_mm_min / 60.0, 1.0)
                if prev_pos_xyz is not None
                else 0.0
            )
            cycle_sec += max(t_j, t_lin, 0.02)
        prev_q = q_final
        prev_e1 = chosen.e1_mm
        prev_e2 = chosen.e2_deg
        prev_pos_xyz = np.array([pose.x, pose.y, pose.z], dtype=np.float64)

        waypoints.append(
            TrajectoryWaypointState(
                index=idx,
                pose_world=[pose.x, pose.y, pose.z, pose.rx_deg, pose.ry_deg, round(_wrap_deg(pose.rz_deg + rz_adj), 3)],
                joints_deg=q_final,
                e1_mm=chosen.e1_mm,
                e2_deg=chosen.e2_deg,
                config_label=chosen.config.label,
                manipulability=chosen.manipulability,
                singularity_risk=chosen.singularity_risk,
                singularities=chosen.singularities,
                avoidance_applied=avoidance_used,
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
        e2_vals = [w.e2_deg for w in waypoints]
        min_manip = min(w.manipulability for w in waypoints)
    else:
        j_min, j_max = [0.0] * 6, [0.0] * 6
        e1_vals, e2_vals = [0.0], [0.0]
        min_manip = 0.0

    return RobotTrajectorySolution(
        robot_key=robot.key,
        robot_name=robot.name,
        external_axes=ext,
        waypoint_count=len(poses),
        reachable_count=reachable_count,
        all_reachable=(reachable_count == len(poses) and len(poses) > 0),
        singularity_warnings_initial=init_sing_count,
        singularity_warnings_final=final_sing_count,
        avoided_singularities=avoided_count,
        windup_clamped_steps=windup_clamped,
        min_manipulability=round(min_manip, 5),
        max_joint_jump_deg=round(max_jump, 3),
        joint_min_deg=j_min,
        joint_max_deg=j_max,
        e1_range_mm=(round(min(e1_vals), 2), round(max(e1_vals), 2)),
        e2_range_deg=(round(min(e2_vals), 2), round(max(e2_vals), 2)),
        estimated_cycle_time_sec=round(cycle_sec, 2),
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
]
