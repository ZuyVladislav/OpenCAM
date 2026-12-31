"""Industrial Robotics CAM Process Strategies (6-8X Milling, Welding, WAAM/DED, Grinding, Painting).

Generates 6-DOF Cartesian poses for 5 core robotic manufacturing technologies, runs full
6-8X DH inverse kinematics with singularity/redundancy avoidance, audits robot link
collisions via native Rust TriangleBvh, and posts controller-verified code (KRL/RAPID/LS/INFORM/URScript).
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import CustomRobotDHConfig, ExternalAxesConfig, RobotControllerDialect, get_robot_spec
from .collision import ObstacleBoxSpec, RobotCollisionReport, check_robot_trajectory_collisions
from .kinematics import (
    ReachabilityMapResult,
    RobotPose,
    RobotTrajectorySolution,
    compute_reachability_map,
    plan_robot_joint_trajectory,
)
from .postprocessors import RobotPostOutput, postprocess_robot_trajectory
from .waam import (
    WaamAlloyKey,
    WaamThermalOverhangSpec,
    plan_waam_thermal_and_overhang,
)

RoboticsProcessKind = Literal[
    "milling_6_8x",
    "welding",
    "waam_ded",
    "grinding_polishing",
    "painting",
]


class RoboticsProcessSpec(BaseModel):
    """Unified specification for 6-8X industrial robotics CAM planning & postprocessing."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = "Роботизированная 6-8X обработка"
    robot_key: str = "kuka_kr60_3"
    process: RoboticsProcessKind = "milling_6_8x"
    dialect: Optional[RobotControllerDialect] = None
    workpiece_center_mm: tuple[float, float, float] = (1050.0, 0.0, 620.0)
    workpiece_size_mm: tuple[float, float, float] = (320.0, 220.0, 80.0)
    tool_length_mm: float = Field(default=150.0, gt=20.0, le=600.0)
    tool_radius_mm: float = Field(default=22.0, gt=2.0, le=120.0)
    feed_mm_min: float = Field(default=1800.0, gt=30.0, le=30000.0)
    stepover_mm: float = Field(default=32.0, gt=2.0, le=200.0)
    # Welding parameters
    work_angle_deg: float = Field(default=45.0, ge=0.0, le=90.0)
    travel_angle_deg: float = Field(default=12.0, ge=-30.0, le=30.0)
    weave_amplitude_mm: float = Field(default=3.5, ge=0.0, le=20.0)
    weave_wavelength_mm: float = Field(default=12.0, gt=1.0, le=80.0)
    # WAAM / DED additive parameters (thermal interpass control & 5X overhang compensation)
    waam_layers: int = Field(default=6, ge=1, le=50)
    layer_height_mm: float = Field(default=2.2, gt=0.2, le=12.0)
    bead_width_mm: float = Field(default=5.5, gt=0.5, le=25.0)
    interlayer_dwell_sec: float = Field(default=4.0, ge=0.0, le=120.0)
    waam_alloy: WaamAlloyKey = "steel_er70s6"
    waam_arc_voltage_v: float = Field(default=22.5, gt=5.0, le=60.0)
    waam_arc_current_a: float = Field(default=185.0, gt=20.0, le=600.0)
    waam_thermal_efficiency_eta: float = Field(default=0.80, gt=0.1, le=1.0)
    waam_max_interpass_temp_c: float = Field(default=250.0, ge=50.0, le=900.0)
    waam_wall_flare_angle_deg: float = Field(default=0.0, ge=0.0, le=75.0)
    waam_max_overhang_deg: float = Field(default=25.0, ge=5.0, le=60.0)
    waam_auto_5x_overhang_tilt: bool = True
    # Grinding / Polishing parameters
    contact_force_n: float = Field(default=25.0, gt=1.0, le=300.0)
    # Painting parameters
    standoff_mm: float = Field(default=180.0, gt=20.0, le=500.0)
    spray_width_mm: float = Field(default=110.0, gt=15.0, le=400.0)
    overlap_pct: float = Field(default=40.0, ge=10.0, le=75.0)
    overshoot_mm: float = Field(default=35.0, ge=0.0, le=150.0)
    # External axes, custom DH kinematics & options
    custom_robot: Optional[CustomRobotDHConfig] = None
    external_axes: ExternalAxesConfig = Field(default_factory=ExternalAxesConfig)
    obstacle_boxes: list[ObstacleBoxSpec] = Field(default_factory=list)
    include_reachability_map: bool = False
    optimize_redundancy: bool = True
    avoid_singularities: bool = True
    wrist_singularity_threshold_deg: float = Field(default=8.0, gt=0.5, le=25.0)

    @model_validator(mode="after")
    def _validate_workpiece_geometry(self) -> RoboticsProcessSpec:
        if not all(math.isfinite(v) for v in self.workpiece_center_mm):
            raise ValueError("workpiece_center_mm values must be finite numbers")
        if not all(math.isfinite(v) and 1.0 <= v <= 10000.0 for v in self.workpiece_size_mm):
            raise ValueError("workpiece_size_mm dimensions must be finite numbers in [1.0, 10000.0] mm")
        return self


class RoboticsProgramResult(BaseModel):
    """Complete Robotics CAM result: kinematics, collision audit, post code, and process telemetry."""

    name: str
    robot_key: str
    robot_name: str
    brand: str
    brand_color_hex: str
    process: RoboticsProcessKind
    dialect: RobotControllerDialect
    process_metrics: dict[str, Any] = Field(default_factory=dict)
    trajectory: RobotTrajectorySolution
    collisions: RobotCollisionReport
    post: RobotPostOutput
    reachability: Optional[ReachabilityMapResult] = None


def _build_milling_poses(spec: RoboticsProcessSpec) -> tuple[list[RobotPose], dict[str, Any]]:
    """6-8X sculpted surface milling raster with curved Z relief & spindle redundancy."""
    cx, cy, cz = spec.workpiece_center_mm
    lx, ly, lz = spec.workpiece_size_mm
    n_passes = max(3, min(10, int(math.ceil(ly / max(spec.stepover_mm, 8.0)))))
    n_pts = 9
    poses: list[RobotPose] = []
    safe_z = cz + lz * 0.5 + 85.0

    # Approach pose
    poses.append(RobotPose(x=cx - lx * 0.5, y=cy - ly * 0.5, z=safe_z, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=6000.0, motion="PTP"))

    for pi in range(n_passes):
        fy = -0.5 + (pi / max(n_passes - 1, 1))
        y = cy + fy * ly
        xs = [-0.5 + (k / (n_pts - 1)) for k in range(n_pts)]
        if pi % 2 == 1:
            xs.reverse()
        for k, fx in enumerate(xs):
            x = cx + fx * lx
            # Smooth dome relief z(x,y) with normal tilt
            z = cz + 0.35 * lz * math.cos(fx * math.pi * 0.7) * math.cos(fy * math.pi * 0.7)
            tilt_y = round(180.0 + 14.0 * math.sin(fx * math.pi), 2)
            tilt_x = round(-10.0 * math.sin(fy * math.pi), 2)
            flag = "SPINDLE_ON" if (pi == 0 and k == 0) else ("SPINDLE_OFF" if (pi == n_passes - 1 and k == len(xs) - 1) else "")
            poses.append(
                RobotPose(
                    x=round(x, 3),
                    y=round(y, 3),
                    z=round(z, 3),
                    rx_deg=tilt_x,
                    ry_deg=tilt_y,
                    rz_deg=0.0,
                    feed_mm_min=spec.feed_mm_min,
                    motion="LIN",
                    process_flag=flag,
                )
            )
    poses.append(RobotPose(x=poses[-1].x, y=poses[-1].y, z=safe_z, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=6000.0, motion="PTP"))
    return poses, {"passes": n_passes, "redundancy_6th_axis": spec.optimize_redundancy, "surface_relief_mm": round(0.35 * lz, 2)}


def _build_welding_poses(spec: RoboticsProcessSpec) -> tuple[list[RobotPose], dict[str, Any]]:
    """Robotic MIG/TIG/Laser welding seam with work/travel angles and sinusoidal weave oscillation."""
    cx, cy, cz = spec.workpiece_center_mm
    seam_len = max(60.0, spec.workpiece_size_mm[0])
    amp = spec.weave_amplitude_mm
    wl = max(4.0, spec.weave_wavelength_mm)
    cycles = max(4, min(28, int(round(seam_len / wl))))
    pts_per_cycle = 4
    total_pts = cycles * pts_per_cycle

    rx_w = round(spec.work_angle_deg - 45.0, 2)
    ry_w = round(180.0 - spec.travel_angle_deg, 2)
    x0 = cx - seam_len * 0.5
    safe_z = cz + 95.0

    poses: list[RobotPose] = [
        RobotPose(x=round(x0, 3), y=round(cy, 3), z=round(safe_z, 3), rx_deg=rx_w, ry_deg=ry_w, rz_deg=0.0, feed_mm_min=5000.0, motion="PTP")
    ]
    for i in range(total_pts + 1):
        frac = i / total_pts
        x = x0 + frac * seam_len
        phase = 2.0 * math.pi * cycles * frac
        y = cy + amp * math.sin(phase)
        flag = "ARC_ON" if i == 0 else ("ARC_OFF" if i == total_pts else "")
        poses.append(
            RobotPose(
                x=round(x, 3),
                y=round(y, 3),
                z=round(cz, 3),
                rx_deg=rx_w,
                ry_deg=ry_w,
                rz_deg=0.0,
                feed_mm_min=min(spec.feed_mm_min, 900.0),
                motion="LIN",
                process_flag=flag,
            )
        )
    poses.append(RobotPose(x=round(x0 + seam_len, 3), y=round(cy, 3), z=round(safe_z, 3), rx_deg=rx_w, ry_deg=ry_w, rz_deg=0.0, feed_mm_min=5000.0, motion="PTP"))
    return poses, {
        "seam_length_mm": round(seam_len, 2),
        "work_angle_deg": spec.work_angle_deg,
        "travel_angle_deg": spec.travel_angle_deg,
        "weave_amplitude_mm": amp,
        "weave_cycles": cycles,
    }


def _build_waam_ded_poses(spec: RoboticsProcessSpec) -> tuple[list[RobotPose], dict[str, Any]]:
    """WAAM / DED multi-layer additive deposition with thermal interpass control & 5X overhang tilt."""
    cx, cy, cz = spec.workpiece_center_mm
    lx = max(60.0, spec.workpiece_size_mm[0] * 0.75)
    ly = max(40.0, spec.workpiece_size_mm[1] * 0.65)
    layers = spec.waam_layers
    lh = spec.layer_height_mm
    safe_z = cz + layers * lh + 85.0
    dep_feed = min(spec.feed_mm_min, 720.0)

    # Analytical thermal + overhang control model
    eq_radius = max(12.0, (lx + ly) / math.pi)
    waam_plan = plan_waam_thermal_and_overhang(
        WaamThermalOverhangSpec(
            name=spec.name,
            alloy=spec.waam_alloy,
            layers=layers,
            layer_height_mm=lh,
            bead_width_mm=spec.bead_width_mm,
            base_radius_mm=eq_radius,
            arc_voltage_v=spec.waam_arc_voltage_v,
            arc_current_a=spec.waam_arc_current_a,
            thermal_efficiency_eta=spec.waam_thermal_efficiency_eta,
            travel_speed_mm_s=max(1.0, dep_feed / 60.0),
            max_interpass_temp_c=spec.waam_max_interpass_temp_c,
            base_interlayer_dwell_sec=spec.interlayer_dwell_sec,
            wall_flare_angle_deg=spec.waam_wall_flare_angle_deg,
            max_overhang_deg=spec.waam_max_overhang_deg,
            auto_5x_overhang_tilt=spec.waam_auto_5x_overhang_tilt,
            use_positioner_tilt=spec.external_axes.turntable_enabled,
        )
    )

    poses: list[RobotPose] = [
        RobotPose(
            x=round(cx - lx * 0.5, 3),
            y=round(cy - ly * 0.5, 3),
            z=round(safe_z, 3),
            rx_deg=0.0,
            ry_deg=180.0,
            rz_deg=0.0,
            feed_mm_min=5000.0,
            motion="PTP",
        )
    ]
    total_bead_len = 0.0
    for li in range(layers):
        z_cur = cz + (li + 1) * lh
        layer_st = waam_plan.layers[li]
        # Expand thin-wall contour outward on overhang layers
        flare_off = li * lh * math.tan(math.radians(spec.waam_wall_flare_angle_deg)) if spec.waam_wall_flare_angle_deg > 1e-4 else 0.0
        hlx = lx * 0.5 + flare_off
        hly = ly * 0.5 + flare_off
        corners_layer = [
            (cx - hlx, cy - hly),
            (cx + hlx, cy - hly),
            (cx + hlx, cy + hly),
            (cx - hlx, cy + hly),
        ]
        ring = list(corners_layer) if li % 2 == 0 else list(reversed(corners_layer))
        ring.append(ring[0])
        # Subdivide each edge into 2 points for smooth IK
        dense: list[tuple[float, float]] = [ring[0]]
        for k in range(len(ring) - 1):
            p0, p1 = ring[k], ring[k + 1]
            dense.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
            dense.append(p1)
            total_bead_len += math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        # Clamp robot wrist tilt gently so 6-DOF industrial IK stays reachable & collision-free
        wrist_tilt = min(22.0, layer_st.tilt_applied_deg)
        for idx_p, (px, py) in enumerate(dense):
            flag = "ARC_ON" if idx_p == 0 else ("ARC_OFF" if idx_p == len(dense) - 1 else "")
            if wrist_tilt > 0.1:
                dx_c = px - cx
                dy_c = py - cy
                rad_c = max(math.hypot(dx_c, dy_c), 1e-4)
                tilt_y = round(180.0 - wrist_tilt * (dx_c / rad_c), 2)
                tilt_x = round(wrist_tilt * (dy_c / rad_c), 2)
            else:
                tilt_x = 0.0
                tilt_y = 180.0
            poses.append(
                RobotPose(
                    x=round(px, 3),
                    y=round(py, 3),
                    z=round(z_cur, 3),
                    rx_deg=tilt_x,
                    ry_deg=tilt_y,
                    rz_deg=0.0,
                    feed_mm_min=dep_feed,
                    motion="LIN",
                    process_flag=flag,
                )
            )
        eff_dwell = layer_st.dwell_inserted_sec
        if li < layers - 1 and eff_dwell > 0.0:
            poses.append(
                RobotPose(
                    x=round(dense[-1][0], 3),
                    y=round(dense[-1][1], 3),
                    z=round(z_cur + 25.0, 3),
                    rx_deg=0.0,
                    ry_deg=180.0,
                    rz_deg=0.0,
                    feed_mm_min=4000.0,
                    motion="LIN",
                    process_flag=f"DWELL:{eff_dwell:.2f}",
                )
            )
    poses.append(RobotPose(x=poses[-1].x, y=poses[-1].y, z=round(safe_z, 3), rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=5000.0, motion="PTP"))
    vol_cm3 = (total_bead_len * spec.bead_width_mm * lh) / 1000.0
    return poses, {
        "waam_layers": layers,
        "layer_height_mm": lh,
        "total_height_mm": round(layers * lh, 2),
        "total_bead_length_mm": round(total_bead_len, 1),
        "deposited_volume_cm3": round(vol_cm3, 2),
        "deposited_mass_steel_kg": round(vol_cm3 * 0.00785, 3),
        "interlayer_dwell_sec": spec.interlayer_dwell_sec,
        "heat_input_j_mm": waam_plan.heat_input_j_mm,
        "max_interpass_temp_c": waam_plan.max_interpass_temp_c,
        "peak_temp_c": waam_plan.peak_temp_c,
        "max_interpass_before_dwell_c": waam_plan.max_interpass_before_dwell_c,
        "max_interpass_after_dwell_c": waam_plan.max_interpass_after_dwell_c,
        "interpass_controlled_ok": waam_plan.interpass_controlled_ok,
        "auto_dwell_layers_count": waam_plan.auto_dwell_layers_count,
        "total_cooling_dwell_sec": waam_plan.total_cooling_dwell_sec,
        "max_detected_overhang_deg": waam_plan.max_detected_overhang_deg,
        "overhang_layers_detected": waam_plan.overhang_layers_detected,
        "overhang_layers_compensated": waam_plan.overhang_layers_compensated,
        "max_5x_tilt_applied_deg": waam_plan.max_5x_tilt_applied_deg,
        "support_free_ok": waam_plan.support_free_ok,
        "thermal_layers": [ls.model_dump() for ls in waam_plan.layers],
    }


def _build_grinding_poses(spec: RoboticsProcessSpec) -> tuple[list[RobotPose], dict[str, Any]]:
    """Force-controlled surface grinding/polishing spiral aligned to curved surface normal."""
    cx, cy, cz = spec.workpiece_center_mm
    r_max = min(spec.workpiece_size_mm[0], spec.workpiece_size_mm[1]) * 0.45
    turns = max(3, min(7, int(round(r_max / max(spec.stepover_mm * 0.7, 12.0)))))
    n_pts = turns * 10
    safe_z = cz + 90.0

    poses: list[RobotPose] = [
        RobotPose(x=round(cx, 3), y=round(cy, 3), z=round(safe_z, 3), rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=5000.0, motion="PTP")
    ]
    for i in range(n_pts + 1):
        frac = i / n_pts
        r = 10.0 + (r_max - 10.0) * frac
        phi = 2.0 * math.pi * turns * frac
        x = cx + r * math.cos(phi)
        y = cy + r * math.sin(phi)
        # Mild spherical cap surface
        z = cz + 18.0 * (1.0 - (r / max(r_max, 1.0)) ** 2)
        tilt_y = round(180.0 + 12.0 * (r / max(r_max, 1.0)) * math.cos(phi), 2)
        tilt_x = round(-12.0 * (r / max(r_max, 1.0)) * math.sin(phi), 2)
        flag = "SPINDLE_ON" if i == 0 else ("SPINDLE_OFF" if i == n_pts else "")
        poses.append(
            RobotPose(
                x=round(x, 3),
                y=round(y, 3),
                z=round(z, 3),
                rx_deg=tilt_x,
                ry_deg=tilt_y,
                rz_deg=0.0,
                feed_mm_min=spec.feed_mm_min,
                motion="LIN",
                process_flag=flag,
            )
        )
    poses.append(RobotPose(x=poses[-1].x, y=poses[-1].y, z=round(safe_z, 3), rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=5000.0, motion="PTP"))
    return poses, {"spiral_turns": turns, "contact_force_n": spec.contact_force_n, "polishing_radius_mm": round(r_max, 1)}


def _build_painting_poses(spec: RoboticsProcessSpec) -> tuple[list[RobotPose], dict[str, Any]]:
    """Spray painting/coating raster with standoff distance, fan overlap & turnaround overshoot."""
    cx, cy, cz = spec.workpiece_center_mm
    lx, ly, _ = spec.workpiece_size_mm
    pitch = max(20.0, spec.spray_width_mm * (1.0 - spec.overlap_pct / 100.0))
    n_passes = max(3, min(10, int(math.ceil(ly / pitch))))
    z_spray = cz + spec.standoff_mm
    x_min = cx - lx * 0.5
    x_max = cx + lx * 0.5
    over = spec.overshoot_mm

    poses: list[RobotPose] = [
        RobotPose(x=round(x_min - over, 3), y=round(cy - ly * 0.5, 3), z=round(z_spray + 60.0, 3), rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=8000.0, motion="PTP")
    ]
    for pi in range(n_passes):
        y = cy - ly * 0.5 + (ly * pi / max(n_passes - 1, 1))
        if pi % 2 == 0:
            pts_row = [
                (x_min - over, ""),
                (x_min, "SPRAY_ON"),
                (cx, ""),
                (x_max, "SPRAY_OFF"),
                (x_max + over, ""),
            ]
        else:
            pts_row = [
                (x_max + over, ""),
                (x_max, "SPRAY_ON"),
                (cx, ""),
                (x_min, "SPRAY_OFF"),
                (x_min - over, ""),
            ]
        for x, flag in pts_row:
            poses.append(
                RobotPose(
                    x=round(x, 3),
                    y=round(y, 3),
                    z=round(z_spray, 3),
                    rx_deg=0.0,
                    ry_deg=180.0,
                    rz_deg=0.0,
                    feed_mm_min=max(spec.feed_mm_min, 3600.0),
                    motion="LIN",
                    process_flag=flag,
                )
            )
    poses.append(RobotPose(x=poses[-1].x, y=poses[-1].y, z=round(z_spray + 60.0, 3), rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, feed_mm_min=8000.0, motion="PTP"))
    return poses, {
        "passes": n_passes,
        "standoff_mm": spec.standoff_mm,
        "effective_pitch_mm": round(pitch, 2),
        "overlap_pct": spec.overlap_pct,
        "overshoot_mm": over,
    }


def plan_and_post_robotics(spec: RoboticsProcessSpec) -> RoboticsProgramResult:
    """End-to-end 6-8X Robotics CAM: Strategy -> IK/Singularity -> Rust BVH -> Post & Verify."""
    custom_spec = spec.custom_robot.to_robot_spec() if spec.custom_robot is not None else None
    robot = custom_spec if custom_spec is not None else get_robot_spec(spec.robot_key)
    # Adapt default workpiece center for compact cobots like UR10e when user leaves KR60 default
    eff_spec = spec
    if robot.reach_mm < 1500.0 and spec.workpiece_center_mm == (1050.0, 0.0, 620.0):
        eff_spec = spec.model_copy(
            update={
                "workpiece_center_mm": (620.0, 0.0, 360.0),
                "workpiece_size_mm": (220.0, 160.0, 50.0),
                "standoff_mm": min(spec.standoff_mm, 110.0),
            }
        )

    if eff_spec.process == "milling_6_8x":
        poses, metrics = _build_milling_poses(eff_spec)
    elif eff_spec.process == "welding":
        poses, metrics = _build_welding_poses(eff_spec)
    elif eff_spec.process == "waam_ded":
        poses, metrics = _build_waam_ded_poses(eff_spec)
    elif eff_spec.process == "grinding_polishing":
        poses, metrics = _build_grinding_poses(eff_spec)
    else:
        poses, metrics = _build_painting_poses(eff_spec)

    traj = plan_robot_joint_trajectory(
        robot.key,
        poses,
        external_axes=eff_spec.external_axes,
        tool_length_mm=eff_spec.tool_length_mm,
        optimize_redundancy=eff_spec.optimize_redundancy,
        avoid_singularities=eff_spec.avoid_singularities,
        custom_robot=custom_spec,
        wrist_singularity_threshold_deg=eff_spec.wrist_singularity_threshold_deg,
    )

    col_rep = check_robot_trajectory_collisions(
        robot.key,
        [w.joints_deg for w in traj.waypoints],
        e1_trajectory_mm=[w.e1_mm for w in traj.waypoints],
        external_axes=eff_spec.external_axes,
        tool_length_mm=eff_spec.tool_length_mm,
        tool_radius_mm=eff_spec.tool_radius_mm,
        obstacle_boxes=eff_spec.obstacle_boxes,
        custom_robot=custom_spec,
    )

    post_out = postprocess_robot_trajectory(
        robot.key,
        traj,
        poses,
        dialect=eff_spec.dialect,
        program_name=f"OCAM_{eff_spec.process.upper()[:10]}",
        tool_length_mm=eff_spec.tool_length_mm,
        process_kind=eff_spec.process,
        custom_robot=custom_spec,
    )

    reach_map: Optional[ReachabilityMapResult] = None
    if eff_spec.include_reachability_map:
        span = (
            max(400.0, eff_spec.workpiece_size_mm[0] * 1.8),
            max(400.0, eff_spec.workpiece_size_mm[1] * 1.8),
            max(300.0, eff_spec.workpiece_size_mm[2] * 3.0),
        )
        reach_map = compute_reachability_map(
            robot.key,
            center_mm=eff_spec.workpiece_center_mm,
            span_mm=span,
            grid_counts=(4, 4, 3),
            tool_length_mm=eff_spec.tool_length_mm,
            external_axes=eff_spec.external_axes,
        )

    return RoboticsProgramResult(
        name=eff_spec.name,
        robot_key=robot.key,
        robot_name=robot.name,
        brand=robot.brand,
        brand_color_hex=robot.brand_color_hex,
        process=eff_spec.process,
        dialect=post_out.dialect,
        process_metrics=metrics,
        trajectory=traj,
        collisions=col_rep,
        post=post_out,
        reachability=reach_map,
    )


__all__ = [
    "RoboticsProcessKind",
    "RoboticsProcessSpec",
    "RoboticsProgramResult",
    "plan_and_post_robotics",
]
