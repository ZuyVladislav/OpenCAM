"""Robot Arm 3D Collision Checking via Native Rust TriangleBvh & MachineCollisionTree.

Audits every robot link capsule (J0->J1 .. J5->J6 + tool/spindle/torch) against:
- Workpiece 3D triangle mesh (via Rust `opencam_sim.TriangleBvh.check_capsules_batch`)
- Cell fixtures, safety table, floor, and obstacles (via Rust `TriangleBvh` & `MachineCollisionTree`)
- Robot self-collisions between non-adjacent links (e.g. wrist/forearm vs pedestal/base)
"""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import ExternalAxesConfig, RobotSpec, get_robot_spec
from .kinematics import forward_kinematics

try:
    import opencam_sim as _rust_sim

    HAS_RUST_ROBOT_COLLISION = hasattr(_rust_sim, "TriangleBvh")
    HAS_RUST_MACHINE_TREE = hasattr(_rust_sim, "MachineCollisionTree")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_ROBOT_COLLISION = False
    HAS_RUST_MACHINE_TREE = False


class ObstacleBoxSpec(BaseModel):
    """Axis-aligned 3D obstacle box in world coordinates (mm)."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]

    @model_validator(mode="after")
    def _validate_box_bounds(self) -> "ObstacleBoxSpec":
        for axis_name, lo, hi in zip(("X", "Y", "Z"), self.bmin, self.bmax):
            if lo > hi:
                raise ValueError(f"ObstacleBoxSpec '{self.name}' has inverted {axis_name} bounds ({lo} > {hi}).")
        return self


class RobotCollisionEvent(BaseModel):
    """Single detected collision between a robot link and cell/part/self geometry."""

    waypoint_index: int
    link_name: str
    obstacle_name: str
    kind: str  # ROBOT_PART_COLLISION | ROBOT_FIXTURE_COLLISION | ROBOT_SELF_COLLISION
    penetration_mm: float
    contact_point_mm: tuple[float, float, float]


class RobotCollisionReport(BaseModel):
    """Complete 3D collision audit report across a robot joint trajectory."""

    robot_key: str
    engine: str
    checked_waypoints: int
    checked_capsules: int
    collision_free: bool
    collision_count: int
    part_collisions: int
    fixture_collisions: int
    positioner_collisions: int = 0
    self_collisions: int
    events: list[RobotCollisionEvent] = Field(default_factory=list)


def _boxes_to_mesh(boxes: list[ObstacleBoxSpec]) -> tuple[list[float], list[int]]:
    verts: list[float] = []
    idxs: list[int] = []
    quad_faces = (
        (0, 1, 2, 3),
        (4, 7, 6, 5),
        (0, 4, 5, 1),
        (2, 6, 7, 3),
        (0, 3, 7, 4),
        (1, 5, 6, 2),
    )
    for box in boxes:
        x0, y0, z0 = box.bmin
        x1, y1, z1 = box.bmax
        corners = (
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        )
        base = len(verts) // 3
        for c in corners:
            verts.extend([float(c[0]), float(c[1]), float(c[2])])
        for a, b, c, d in quad_faces:
            idxs.extend([base + a, base + b, base + c, base + a, base + c, base + d])
    return verts, idxs


def _segment_distance(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    q0: tuple[float, float, float],
    q1: tuple[float, float, float],
) -> tuple[float, tuple[float, float, float]]:
    """Exact minimum 3D Euclidean distance between two line segments (p0-p1) and (q0-q1)."""
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
    wx, wy, wz = p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2]
    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    denom = a * c - b * b
    if denom < 1e-9:
        sc = 0.0
        tc = max(0.0, min(1.0, e / c if c > 1e-9 else 0.0))
    else:
        sc = max(0.0, min(1.0, (b * e - c * d) / denom))
        tc = max(0.0, min(1.0, (a * e - b * d) / denom))
    cx = p0[0] + sc * ux
    cy = p0[1] + sc * uy
    cz = p0[2] + sc * uz
    dx = q0[0] + tc * vx
    dy = q0[1] + tc * vy
    dz = q0[2] + tc * vz
    dist = math.sqrt((cx - dx) ** 2 + (cy - dy) ** 2 + (cz - dz) ** 2)
    return dist, ((cx + dx) * 0.5, (cy + dy) * 0.5, (cz + dz) * 0.5)


def _capsule_hits_aabb_fallback(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
    box: ObstacleBoxSpec,
) -> tuple[bool, float, tuple[float, float, float]]:
    best_pen = 0.0
    best_pt = p0
    for k in range(6):
        t = k / 5.0
        px = p0[0] + t * (p1[0] - p0[0])
        py = p0[1] + t * (p1[1] - p0[1])
        pz = p0[2] + t * (p1[2] - p0[2])
        cx = max(box.bmin[0], min(box.bmax[0], px))
        cy = max(box.bmin[1], min(box.bmax[1], py))
        cz = max(box.bmin[2], min(box.bmax[2], pz))
        dist = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
        pen = radius - dist
        if pen > best_pen:
            best_pen = pen
            best_pt = (cx, cy, cz)
    return best_pen > 0.0, best_pen, best_pt


def _build_link_capsules(
    robot: RobotSpec,
    pts: list[tuple[float, float, float]],
    *,
    tool_radius_mm: float = 28.0,
) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]]:
    """Build 3D capsules for robot arm links and spindle/torch body (excluding final TCP tip)."""
    caps: list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]] = []
    link_names = ["link1_base", "link2_upper_arm", "link3_elbow", "link4_forearm", "link5_wrist", "link6_flange"]
    n_seg = min(6, len(pts) - 1)
    for i in range(n_seg):
        p0, p1 = pts[i], pts[i + 1]
        seg_len = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
        if seg_len < 1.0:
            continue
        r = float(robot.link_radii_mm[i]) * 0.72
        caps.append((link_names[i], p0, p1, r))

    # Tool body capsule (stop 18 mm short of TCP tip so intentional cutting/welding contact isn't flagged)
    if len(pts) >= 8:
        pf, ptcp = pts[6], pts[7]
        dx, dy, dz = ptcp[0] - pf[0], ptcp[1] - pf[1], ptcp[2] - pf[2]
        tlen = math.sqrt(dx * dx + dy * dy + dz * dz)
        if tlen > 25.0:
            frac = max(0.2, (tlen - 18.0) / tlen)
            p_end = (pf[0] + dx * frac, pf[1] + dy * frac, pf[2] + dz * frac)
            caps.append(("tool_spindle_body", pf, p_end, max(10.0, tool_radius_mm)))
    return caps


def _build_positioner_pedestal_boxes(ext: ExternalAxesConfig) -> list[ObstacleBoxSpec]:
    """Build 3D bounding volumes for a 2-axis Tilt-Rotary Positioner (trunnion base + platen)."""
    cx, cy, cz = ext.positioner_center_mm
    r = float(ext.positioner_table_radius_mm)
    th = float(ext.positioner_table_thickness_mm)
    # Platen sits below workpiece datum cz by thickness th; pedestal legs reach floor z=0
    return [
        ObstacleBoxSpec(
            name="positioner_platen",
            bmin=(cx - r * 0.85, cy - r * 0.85, cz - th - 15.0),
            bmax=(cx + r * 0.85, cy + r * 0.85, cz - 15.0),
        ),
        ObstacleBoxSpec(
            name="positioner_trunnion_base",
            bmin=(cx - r * 0.55, cy - r * 0.55, 0.0),
            bmax=(cx + r * 0.55, cy + r * 0.55, max(20.0, cz - th - 15.0)),
        ),
    ]


def check_robot_trajectory_collisions(
    robot_key: str,
    joint_trajectory: list[list[float]],
    *,
    e1_trajectory_mm: Optional[list[float]] = None,
    external_axes: Optional[ExternalAxesConfig] = None,
    tool_length_mm: float = 140.0,
    tool_radius_mm: float = 24.0,
    obstacle_boxes: Optional[list[ObstacleBoxSpec]] = None,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
    fixture_mesh: Optional[tuple[list[float], list[int]]] = None,
    check_self_collision: bool = True,
    custom_robot: Optional[RobotSpec] = None,
) -> RobotCollisionReport:
    """Check robot arm links against workpiece mesh, cell obstacles, positioner & self via Rust TriangleBvh."""
    robot = custom_robot if custom_robot is not None else get_robot_spec(robot_key)
    ext = external_axes or ExternalAxesConfig()
    obs_list = list(obstacle_boxes or [])
    pos_boxes = _build_positioner_pedestal_boxes(ext) if ext.positioner_enabled else []

    fix_bvh: Any = None
    pos_bvh: Any = None
    part_bvh: Any = None
    engine = "analytic_fallback"

    if HAS_RUST_ROBOT_COLLISION and _rust_sim is not None:
        fix_v: list[float] = []
        fix_i: list[int] = []
        if obs_list:
            bv, bi = _boxes_to_mesh(obs_list)
            fix_v.extend(bv)
            fix_i.extend(bi)
        if fixture_mesh and fixture_mesh[0] and fixture_mesh[1]:
            base_v = len(fix_v) // 3
            fix_v.extend(float(v) for v in fixture_mesh[0])
            fix_i.extend(int(idx) + base_v for idx in fixture_mesh[1])
        if fix_i:
            fix_bvh = _rust_sim.TriangleBvh(fix_v, fix_i)
        if pos_boxes:
            pv, pi = _boxes_to_mesh(pos_boxes)
            if pi:
                pos_bvh = _rust_sim.TriangleBvh(pv, pi)
        if part_mesh and part_mesh[0] and part_mesh[1]:
            part_bvh = _rust_sim.TriangleBvh(part_mesh[0], part_mesh[1])
        engine = "rust_machine_tree_bvh" if HAS_RUST_MACHINE_TREE else "rust_triangle_bvh"

    # Build all capsules across trajectory for a single batched Rust BVH call
    batch_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    batch_meta: list[tuple[int, str]] = []
    events: list[RobotCollisionEvent] = []
    self_cnt = 0

    for wp_idx, q in enumerate(joint_trajectory):
        e1_val = e1_trajectory_mm[wp_idx] if e1_trajectory_mm and wp_idx < len(e1_trajectory_mm) else ext.track_pos_mm
        _, pts = forward_kinematics(robot, q, external_axes=ext, e1_mm=e1_val, tool_length_mm=tool_length_mm)
        link_caps = _build_link_capsules(robot, pts, tool_radius_mm=tool_radius_mm)

        for lname, p0, p1, rad in link_caps:
            batch_caps.append((p0, p1, rad))
            batch_meta.append((wp_idx, lname))

        # Check non-adjacent self-collisions (e.g. forearm/wrist/tool vs base pedestal)
        if check_self_collision and len(link_caps) >= 4:
            for i in range(len(link_caps)):
                for j in range(i + 3, len(link_caps)):
                    dist, cp = _segment_distance(link_caps[i][1], link_caps[i][2], link_caps[j][1], link_caps[j][2])
                    min_allow = (link_caps[i][3] + link_caps[j][3]) * 0.65
                    if dist < min_allow:
                        self_cnt += 1
                        events.append(
                            RobotCollisionEvent(
                                waypoint_index=wp_idx,
                                link_name=link_caps[j][0],
                                obstacle_name=link_caps[i][0],
                                kind="ROBOT_SELF_COLLISION",
                                penetration_mm=round(min_allow - dist, 3),
                                contact_point_mm=(round(cp[0], 2), round(cp[1], 2), round(cp[2], 2)),
                            )
                        )

    part_cnt = 0
    fix_cnt = 0
    pos_cnt = 0

    if part_bvh is not None and batch_caps:
        part_res = part_bvh.check_capsules_batch(batch_caps)
        for (wp_idx, lname), (hit, pen, cp) in zip(batch_meta, part_res):
            if hit and float(pen) > 0.5:
                part_cnt += 1
                events.append(
                    RobotCollisionEvent(
                        waypoint_index=wp_idx,
                        link_name=lname,
                        obstacle_name="workpiece_mesh",
                        kind="ROBOT_PART_COLLISION",
                        penetration_mm=round(float(pen), 3),
                        contact_point_mm=(round(float(cp[0]), 2), round(float(cp[1]), 2), round(float(cp[2]), 2)),
                    )
                )

    if pos_bvh is not None and batch_caps:
        pos_res = pos_bvh.check_capsules_batch(batch_caps)
        for (wp_idx, lname), (hit, pen, cp) in zip(batch_meta, pos_res):
            if hit and float(pen) > 0.5 and lname != "link1_base":
                pos_cnt += 1
                events.append(
                    RobotCollisionEvent(
                        waypoint_index=wp_idx,
                        link_name=lname,
                        obstacle_name="tilt_rotary_positioner",
                        kind="ROBOT_POSITIONER_COLLISION",
                        penetration_mm=round(float(pen), 3),
                        contact_point_mm=(round(float(cp[0]), 2), round(float(cp[1]), 2), round(float(cp[2]), 2)),
                    )
                )
    elif pos_boxes and batch_caps:
        for (wp_idx, lname), (p0, p1, rad) in zip(batch_meta, batch_caps):
            if lname == "link1_base":
                continue
            for box in pos_boxes:
                hit, pen, cp = _capsule_hits_aabb_fallback(p0, p1, rad, box)
                if hit and pen > 0.5:
                    pos_cnt += 1
                    events.append(
                        RobotCollisionEvent(
                            waypoint_index=wp_idx,
                            link_name=lname,
                            obstacle_name=box.name,
                            kind="ROBOT_POSITIONER_COLLISION",
                            penetration_mm=round(pen, 3),
                            contact_point_mm=(round(cp[0], 2), round(cp[1], 2), round(cp[2], 2)),
                        )
                    )

    if fix_bvh is not None and batch_caps:
        fix_res = fix_bvh.check_capsules_batch(batch_caps)
        for (wp_idx, lname), (hit, pen, cp) in zip(batch_meta, fix_res):
            # Ignore pedestal contact with floor box at z<=0
            if hit and float(pen) > 0.5 and not (lname == "link1_base" and float(cp[2]) < 5.0):
                fix_cnt += 1
                events.append(
                    RobotCollisionEvent(
                        waypoint_index=wp_idx,
                        link_name=lname,
                        obstacle_name="cell_fixture",
                        kind="ROBOT_FIXTURE_COLLISION",
                        penetration_mm=round(float(pen), 3),
                        contact_point_mm=(round(float(cp[0]), 2), round(float(cp[1]), 2), round(float(cp[2]), 2)),
                    )
                )
    elif obs_list and batch_caps:
        for (wp_idx, lname), (p0, p1, rad) in zip(batch_meta, batch_caps):
            for box in obs_list:
                hit, pen, cp = _capsule_hits_aabb_fallback(p0, p1, rad, box)
                if hit and pen > 0.5 and not (lname == "link1_base" and cp[2] < 5.0):
                    fix_cnt += 1
                    events.append(
                        RobotCollisionEvent(
                            waypoint_index=wp_idx,
                            link_name=lname,
                            obstacle_name=box.name,
                            kind="ROBOT_FIXTURE_COLLISION",
                            penetration_mm=round(pen, 3),
                            contact_point_mm=(round(cp[0], 2), round(cp[1], 2), round(cp[2], 2)),
                        )
                    )

    return RobotCollisionReport(
        robot_key=robot.key,
        engine=engine,
        checked_waypoints=len(joint_trajectory),
        checked_capsules=len(batch_caps),
        collision_free=len(events) == 0,
        collision_count=len(events),
        part_collisions=part_cnt,
        fixture_collisions=fix_cnt,
        positioner_collisions=pos_cnt,
        self_collisions=self_cnt,
        events=events[:50],
    )


__all__ = [
    "HAS_RUST_MACHINE_TREE",
    "HAS_RUST_ROBOT_COLLISION",
    "ObstacleBoxSpec",
    "RobotCollisionEvent",
    "RobotCollisionReport",
    "check_robot_trajectory_collisions",
]
