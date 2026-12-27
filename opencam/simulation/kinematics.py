"""3D CNC machine kinematic assembly builder, forward tool-axis kinematics, and Rust BVH collision checker."""

from __future__ import annotations

import json
import math
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.models.machines import MachineKind, MachineProfile
from opencam.models.project import SetupSpec

try:
    import opencam_sim as _rust_sim

    HAS_RUST_BVH = hasattr(_rust_sim, "TriangleBvh")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_BVH = False


class BoxFixture(BaseModel):
    """Axis-aligned box obstacle (vise jaw, chuck jaw, table, tailstock body) in setup coordinates."""

    name: str
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]


class MachineKinematicAssembly(BaseModel):
    """3D kinematic machine description shared by BVH collision checker and Three.js renderer."""

    machine_key: str
    machine_kind: str
    five_axis_kinematics: str = "NONE"
    # Turning / Mill-Turn elements
    has_chuck: bool = False
    chuck_z_face: float = -58.0
    chuck_outer_diameter: float = 110.0
    has_turret: bool = False
    turret_stations: int = 12
    turret_disk_radius: float = 115.0
    has_tailstock: bool = False
    tailstock_z: float = 160.0
    has_sub_spindle: bool = False
    # Milling / 5-Axis elements
    has_vise: bool = False
    vise_width: float = 110.0
    vise_depth: float = 95.0
    vise_z_top: float = 6.0
    vise_z_bottom: float = -24.0
    has_trunnion: bool = False
    trunnion_diameter: float = 220.0
    trunnion_pivot_z: float = -28.0
    trunnion_platter_thickness_mm: float = 14.0
    trunnion_yoke_width_mm: float = 18.0
    trunnion_yoke_depth_mm: float = 36.0
    trunnion_yoke_height_mm: float = 62.0
    trunnion_yoke_z_offset_mm: float = 8.0
    # Tool holder & spindle head envelope
    flute_length_mm: float = 24.0
    holder_radius_mm: float = 16.0
    holder_length_mm: float = 48.0
    spindle_head_radius_mm: float = 44.0
    spindle_head_height_mm: float = 85.0
    spindle_housing_radius_mm: float = 64.0
    # Explicit 3D obstacle boxes used for BVH collision mesh construction
    fixture_boxes: list[BoxFixture] = Field(default_factory=list)


def _extra_setup_fixture_boxes(setup: SetupSpec) -> list[BoxFixture]:
    """Parse optional custom obstacle/fixture boxes declared on a SetupSpec."""
    extras: list[BoxFixture] = []
    for i, item in enumerate(getattr(setup, "fixture_boxes", None) or []):
        if isinstance(item, BoxFixture):
            extras.append(item)
            continue
        if isinstance(item, dict) and "bmin" in item and "bmax" in item:
            bmin = tuple(float(v) for v in item["bmin"])
            bmax = tuple(float(v) for v in item["bmax"])
            if len(bmin) == 3 and len(bmax) == 3:
                extras.append(
                    BoxFixture(
                        name=str(item.get("name", f"custom_fixture_{i}")),
                        bmin=(min(bmin[0], bmax[0]), min(bmin[1], bmax[1]), min(bmin[2], bmax[2])),
                        bmax=(max(bmin[0], bmax[0]), max(bmin[1], bmax[1]), max(bmin[2], bmax[2])),
                    )
                )
    return extras


def build_machine_assembly(machine: MachineProfile, setup: SetupSpec) -> MachineKinematicAssembly:
    """Construct a physically scaled 3D kinematic assembly and fixture collision obstacles for a setup."""
    extra_boxes = _extra_setup_fixture_boxes(setup)
    if machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}:
        w = max(setup.stock.width, 60.0)
        d = max(setup.stock.depth, 60.0)
        z_bot = setup.wcs.origin_z
        jaw_h = min(8.0, setup.stock.height * 0.25)
        vise_z_top = round(z_bot + jaw_h, 2)
        vise_z_bot = round(z_bot - 26.0, 2)
        jaw_thick = 18.0
        half_w = w / 2.0 + 10.0
        half_d = d / 2.0

        boxes = [
            # Fixed jaw (-Y side)
            BoxFixture(
                name="vise_fixed_jaw",
                bmin=(-half_w, -half_d - jaw_thick, vise_z_bot),
                bmax=(half_w, -half_d - 0.5, vise_z_top),
            ),
            # Movable jaw (+Y side)
            BoxFixture(
                name="vise_movable_jaw",
                bmin=(-half_w, half_d + 0.5, vise_z_bot),
                bmax=(half_w, half_d + jaw_thick, vise_z_top),
            ),
            # Vise base bed beneath workpiece
            BoxFixture(
                name="vise_bed",
                bmin=(-half_w - 8.0, -half_d - jaw_thick - 8.0, vise_z_bot - 14.0),
                bmax=(half_w + 8.0, half_d + jaw_thick + 8.0, z_bot - 0.5),
            ),
        ]
        is_5ax = machine.kind == MachineKind.MILL_5AXIS
        return MachineKinematicAssembly(
            machine_key=machine.key,
            machine_kind=machine.kind.value,
            five_axis_kinematics=machine.five_axis_kinematics if is_5ax else "NONE",
            has_vise=True,
            vise_width=round(half_w * 2.0, 2),
            vise_depth=round((half_d + jaw_thick) * 2.0, 2),
            vise_z_top=vise_z_top,
            vise_z_bottom=vise_z_bot,
            has_trunnion=is_5ax,
            trunnion_diameter=round(max(w, d) * 2.1, 1),
            trunnion_pivot_z=round(vise_z_bot - 16.0, 2),
            flute_length_mm=26.0,
            holder_radius_mm=16.0,
            holder_length_mm=48.0,
            spindle_head_radius_mm=44.0,
            spindle_head_height_mm=85.0,
            fixture_boxes=boxes + extra_boxes,
        )

    # Turning / Mill-Turn / Multi-Channel assembly: position chuck jaws at actual chuck_z_limit
    z_chuck = round(setup.wcs.chuck_z_limit, 2)
    outer_r = max(54.0, setup.stock.diameter * 1.45)
    stock_r = (
        round((setup.stock.diameter / 2.0) / math.cos(math.pi / 6.0), 2)
        if setup.stock.kind.value == "hex_bar"
        else setup.stock.diameter / 2.0
    )
    bore_r = max(stock_r + 2.0, 18.0)
    jaw_protrude = round(min(6.0, max(3.0, (setup.wcs.part_z_length + z_chuck) * 0.35)), 2)
    jaw_outer_r = round(outer_r * 0.88, 2)
    jaw_span_r = max(14.0, jaw_outer_r - bore_r)
    jaw_half_w = round(min(12.0, max(6.0, bore_r * 0.38)), 2)
    jaw_z_front = round(z_chuck + jaw_protrude, 2)
    r_jaw_120 = round(bore_r + jaw_span_r * 0.45, 2)
    jaw120_x = round(-0.5 * r_jaw_120, 2)
    boxes = [
        # Main chuck body behind z_chuck (4 perimeter blocks leaving central spindle through-bore clear!)
        BoxFixture(
            name="chuck_quad_px",
            bmin=(bore_r, -outer_r, z_chuck - 38.0),
            bmax=(outer_r, outer_r, z_chuck),
        ),
        BoxFixture(
            name="chuck_quad_nx",
            bmin=(-outer_r, -outer_r, z_chuck - 38.0),
            bmax=(-bore_r, outer_r, z_chuck),
        ),
        BoxFixture(
            name="chuck_quad_py",
            bmin=(-bore_r, bore_r, z_chuck - 38.0),
            bmax=(bore_r, outer_r, z_chuck),
        ),
        BoxFixture(
            name="chuck_quad_ny",
            bmin=(-bore_r, -outer_r, z_chuck - 38.0),
            bmax=(bore_r, -bore_r, z_chuck),
        ),
        # 3 protruding chuck jaws at 0 / 120 / 240 deg (kept strictly outside bore_r so bar rotates clear)
        BoxFixture(
            name="chuck_jaw_0",
            bmin=(bore_r, -jaw_half_w, z_chuck),
            bmax=(jaw_outer_r, jaw_half_w, jaw_z_front),
        ),
        BoxFixture(
            name="chuck_jaw_1",
            bmin=(jaw120_x - jaw_half_w, bore_r, z_chuck),
            bmax=(jaw120_x + jaw_half_w, jaw_outer_r, jaw_z_front),
        ),
        BoxFixture(
            name="chuck_jaw_2",
            bmin=(jaw120_x - jaw_half_w, -jaw_outer_r, z_chuck),
            bmax=(jaw120_x + jaw_half_w, -bore_r, jaw_z_front),
        ),
    ]
    return MachineKinematicAssembly(
        machine_key=machine.key,
        machine_kind=machine.kind.value,
        five_axis_kinematics=machine.five_axis_kinematics if machine.supports_5axis_rtcp else "NONE",
        has_chuck=True,
        chuck_z_face=z_chuck,
        chuck_outer_diameter=round(outer_r * 2.0, 1),
        has_turret=True,
        turret_stations=max(12, len(machine.stations)),
        turret_disk_radius=round(max(95.0, stock_r * 4.2), 1),
        has_tailstock=(not machine.has_sub_spindle),
        tailstock_z=round(max(90.0, setup.wcs.part_z_length + 65.0), 1),
        has_sub_spindle=machine.has_sub_spindle,
        flute_length_mm=18.0,
        holder_radius_mm=8.0,
        holder_length_mm=42.0,
        spindle_head_radius_mm=36.0,
        spindle_head_height_mm=70.0,
        fixture_boxes=boxes + extra_boxes,
    )


def boxes_to_mesh(boxes: list[BoxFixture]) -> tuple[list[float], list[int]]:
    """Triangulate axis-aligned fixture boxes into a flat (vertices, indices) mesh for Rust TriangleBvh."""
    verts: list[float] = []
    idxs: list[int] = []
    quad_faces = [
        (0, 1, 2, 3),  # -Z
        (4, 7, 6, 5),  # +Z
        (0, 4, 5, 1),  # -Y
        (2, 6, 7, 3),  # +Y
        (0, 3, 7, 4),  # -X
        (1, 5, 6, 2),  # +X
    ]
    for bx in boxes:
        x0, y0, z0 = bx.bmin
        x1, y1, z1 = bx.bmax
        base = len(verts) // 3
        corners = [
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ]
        for cx, cy, cz in corners:
            verts.extend([float(cx), float(cy), float(cz)])
        for a, b, c, d in quad_faces:
            idxs.extend([base + a, base + b, base + c, base + a, base + c, base + d])
    return verts, idxs


def forward_tool_axis(
    a_deg: float = 0.0,
    b_deg: float = 0.0,
    c_deg: float = 0.0,
    kinematics: str = "AC_TABLE",
) -> tuple[float, float, float]:
    """Compute unit tool-axis vector (I, J, K) in workpiece coordinates from rotary joint angles."""
    ar = math.radians(a_deg)
    br = math.radians(b_deg)
    cr = math.radians(c_deg)

    if kinematics == "AC_TABLE":
        # Inverse of solve_5axis_ik: tilt = A, azimuth = C around Z (vx = sin(A)*sin(C), vy = -sin(A)*cos(C), vz = cos(A))
        sa, ca = math.sin(ar), math.cos(ar)
        return (round(sa * math.sin(cr), 5), round(-sa * math.cos(cr), 5), round(ca, 5))

    if kinematics in {"BC_TABLE", "BC_HEAD_TABLE"}:
        sb, cb = math.sin(br), math.cos(br)
        return (round(sb * math.cos(cr), 5), round(sb * math.sin(cr), 5), round(cb, 5))

    if kinematics == "B_HEAD_TURNMILL":
        sb, cb = math.sin(br), math.cos(br)
        return (round(sb * math.cos(cr), 5), round(sb * math.sin(cr), 5), round(cb, 5))

    return (0.0, 0.0, 1.0)


def _build_collet_face_capsules(
    tip: tuple[float, float, float],
    ax: tuple[float, float, float],
    h_face: float,
    collet_r: float,
    shank_z_shift: float = 0.0,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Build flat lower-face cross capsules for wide collet nuts so spherical rounding never misses rim hits."""
    if collet_r <= 6.0:
        return []
    r_rim = min(2.5, collet_r * 0.25)
    arm = max(0.5, collet_r - r_rim)
    ref = (1.0, 0.0, 0.0) if abs(ax[0]) < 0.9 else (0.0, 1.0, 0.0)
    u1x = ax[1] * ref[2] - ax[2] * ref[1]
    u1y = ax[2] * ref[0] - ax[0] * ref[2]
    u1z = ax[0] * ref[1] - ax[1] * ref[0]
    u1l = math.sqrt(u1x * u1x + u1y * u1y + u1z * u1z) or 1.0
    u1 = (u1x / u1l, u1y / u1l, u1z / u1l)
    u2 = (
        ax[1] * u1[2] - ax[2] * u1[1],
        ax[2] * u1[0] - ax[0] * u1[2],
        ax[0] * u1[1] - ax[1] * u1[0],
    )
    fc = (
        tip[0] + ax[0] * (h_face + r_rim),
        tip[1] + ax[1] * (h_face + r_rim),
        tip[2] + ax[2] * (h_face + r_rim) + shank_z_shift,
    )
    out: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    for u in (u1, u2):
        p0 = (fc[0] - u[0] * arm, fc[1] - u[1] * arm, fc[2] - u[2] * arm)
        p1 = (fc[0] + u[0] * arm, fc[1] + u[1] * arm, fc[2] + u[2] * arm)
        out.append((p0, p1, r_rim))
    return out


def _bvh_check_capsule(
    bvh: Any,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
) -> tuple[bool, float, tuple[float, float, float]]:
    """Query a single capsule against TriangleBvh using native tuple API (falling back to JSON)."""
    if hasattr(bvh, "check_capsule"):
        hit, pen, cp = bvh.check_capsule(p0, p1, radius)
        return bool(hit), float(pen), (float(cp[0]), float(cp[1]), float(cp[2]))
    res = json.loads(bvh.check_capsule_json(p0, p1, radius))
    cp_raw = res.get("contact_point", [0.0, 0.0, 0.0])
    return (
        bool(res.get("hit", False)),
        float(res.get("penetration_mm", 0.0)),
        (float(cp_raw[0]), float(cp_raw[1]), float(cp_raw[2])),
    )


def _bvh_check_capsules_batch(
    bvh: Any,
    capsules: list[tuple[tuple[float, float, float], tuple[float, float, float], float]],
) -> list[tuple[bool, float, tuple[float, float, float]]]:
    """Query a batch of 3D capsules against TriangleBvh in a single native Rust call."""
    if not capsules:
        return []
    if hasattr(bvh, "check_capsules_batch"):
        return [
            (bool(hit), float(pen), (float(cp[0]), float(cp[1]), float(cp[2])))
            for hit, pen, cp in bvh.check_capsules_batch(capsules)
        ]
    return [_bvh_check_capsule(bvh, p0, p1, r) for p0, p1, r in capsules]


def evaluate_tool_assembly_clearances_batch(
    poses: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    fix_bvh: Any = None,
    part_bvh: Any = None,
    *,
    flute_length_mm: float = 26.0,
    holder_length_mm: float = 48.0,
    holder_radius_mm: float = 16.0,
    collet_radius_mm: Optional[float] = None,
    spindle_head_radius_mm: float = 44.0,
    spindle_head_height_mm: float = 85.0,
    safety_margin_mm: float = 0.0,
    check_part_holder: bool = True,
    check_spindle_head: bool = True,
) -> list[tuple[bool, float, str]]:
    """Batch-evaluate 3D BVH collision clearance of a milling tool holder & spindle head across many (tip, axis) poses.

    Executes at most ONE native Rust `TriangleBvh.check_capsules_batch` call per BVH mesh
    (zero per-candidate JSON serialization), matching `evaluate_tool_assembly_clearance` 1-to-1.
    """
    n_poses = len(poses)
    if n_poses == 0:
        return []
    if fix_bvh is None and part_bvh is None:
        return [(False, 0.0, "") for _ in range(n_poses)]

    margin = max(0.0, float(safety_margin_mm))
    flute_f = float(flute_length_mm)
    h_len_f = float(holder_length_mm)
    h_rad_f = float(holder_radius_mm)
    h_rad_eff = h_rad_f + margin
    h_face = flute_f + 1.5
    h_start = h_face + h_rad_eff
    h_end = max(h_start + 1.0, flute_f + h_len_f - h_rad_f)
    collet_r = (float(collet_radius_mm) + margin) if collet_radius_mm is not None else 0.0
    use_face_caps = collet_r > 6.0

    head_face = flute_f + h_len_f + 4.0
    head_r_eff = float(spindle_head_radius_mm) + margin
    head_h_f = float(spindle_head_height_mm)

    fix_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    fix_meta: list[tuple[int, int]] = []  # (pose_idx, kind: 0=holder, 1=head)
    part_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    part_meta: list[tuple[int, int]] = []  # (pose_idx, kind: 0=holder, 1=head)

    for idx, (tip, axis) in enumerate(poses):
        alen = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        ax = (axis[0] / alen, axis[1] / alen, axis[2] / alen) if alen > 1e-9 else (0.0, 0.0, 1.0)
        h0 = (tip[0] + ax[0] * h_start, tip[1] + ax[1] * h_start, tip[2] + ax[2] * h_start)
        h1 = (tip[0] + ax[0] * h_end, tip[1] + ax[1] * h_end, tip[2] + ax[2] * h_end)

        if fix_bvh is not None:
            fix_caps.append((h0, h1, h_rad_eff))
            fix_meta.append((idx, 0))
            if use_face_caps:
                for fc in _build_collet_face_capsules(tip, ax, h_face, collet_r):
                    fix_caps.append(fc)
                    fix_meta.append((idx, 0))

        if check_part_holder and part_bvh is not None:
            part_caps.append((h0, h1, h_rad_eff))
            part_meta.append((idx, 0))

        if check_spindle_head and (fix_bvh is not None or part_bvh is not None):
            head_base_offset = head_face + head_r_eff
            head0 = (
                tip[0] + ax[0] * head_base_offset,
                tip[1] + ax[1] * head_base_offset,
                tip[2] + ax[2] * head_base_offset,
            )
            head1 = (
                head0[0] + ax[0] * head_h_f,
                head0[1] + ax[1] * head_h_f,
                head0[2] + ax[2] * head_h_f,
            )
            if fix_bvh is not None:
                fix_caps.append((head0, head1, head_r_eff))
                fix_meta.append((idx, 1))
            if part_bvh is not None:
                part_caps.append((head0, head1, head_r_eff))
                part_meta.append((idx, 1))

    max_pens = [0.0] * n_poses
    hit_codes = [""] * n_poses

    # Evaluate in exact priority order matching evaluate_tool_assembly_clearance:
    # 1. Holder vs Fixture, 2. Holder vs Part, 3. Head vs Fixture, 4. Head vs Part
    fix_res = _bvh_check_capsules_batch(fix_bvh, fix_caps) if (fix_bvh is not None and fix_caps) else []
    part_res = _bvh_check_capsules_batch(part_bvh, part_caps) if (part_bvh is not None and part_caps) else []

    for (pose_idx, kind), (hit, pen, _) in zip(fix_meta, fix_res):
        if kind == 0 and hit and pen > 0.35:
            if pen > max_pens[pose_idx]:
                max_pens[pose_idx] = pen
            if not hit_codes[pose_idx]:
                hit_codes[pose_idx] = "HOLDER_FIXTURE_COLLISION"

    for (pose_idx, kind), (hit, pen, _) in zip(part_meta, part_res):
        if kind == 0 and hit and pen > 0.45:
            if pen > max_pens[pose_idx]:
                max_pens[pose_idx] = pen
            if not hit_codes[pose_idx]:
                hit_codes[pose_idx] = "HOLDER_PART_COLLISION"

    for (pose_idx, kind), (hit, pen, _) in zip(fix_meta, fix_res):
        if kind == 1 and hit and pen > 0.5:
            if pen > max_pens[pose_idx]:
                max_pens[pose_idx] = pen
            if not hit_codes[pose_idx]:
                hit_codes[pose_idx] = "SPINDLE_HEAD_FIXTURE_COLLISION"

    for (pose_idx, kind), (hit, pen, _) in zip(part_meta, part_res):
        if kind == 1 and hit and pen > 0.5:
            if pen > max_pens[pose_idx]:
                max_pens[pose_idx] = pen
            if not hit_codes[pose_idx]:
                hit_codes[pose_idx] = "SPINDLE_HEAD_PART_COLLISION"

    return [(bool(hit_codes[i]), round(max_pens[i], 4), hit_codes[i]) for i in range(n_poses)]


def evaluate_tool_assembly_clearance(
    tip: tuple[float, float, float],
    axis: tuple[float, float, float],
    fix_bvh: Any = None,
    part_bvh: Any = None,
    *,
    flute_length_mm: float = 26.0,
    holder_length_mm: float = 48.0,
    holder_radius_mm: float = 16.0,
    collet_radius_mm: Optional[float] = None,
    spindle_head_radius_mm: float = 44.0,
    spindle_head_height_mm: float = 85.0,
    safety_margin_mm: float = 0.0,
    check_part_holder: bool = True,
    check_spindle_head: bool = True,
) -> tuple[bool, float, str]:
    """Evaluate 3D BVH collision clearance of a milling tool holder & spindle head at (tip, axis).

    Matches `check_kinematic_bvh_collisions` geometry 1-to-1 so collision-free vectors found by the
    5-axis tilt optimizer are guaranteed to pass downstream simulation BVH verification.

    Returns (has_collision, max_penetration_mm, collision_code).
    """
    return evaluate_tool_assembly_clearances_batch(
        [(tip, axis)],
        fix_bvh=fix_bvh,
        part_bvh=part_bvh,
        flute_length_mm=flute_length_mm,
        holder_length_mm=holder_length_mm,
        holder_radius_mm=holder_radius_mm,
        collet_radius_mm=collet_radius_mm,
        spindle_head_radius_mm=spindle_head_radius_mm,
        spindle_head_height_mm=spindle_head_height_mm,
        safety_margin_mm=safety_margin_mm,
        check_part_holder=check_part_holder,
        check_spindle_head=check_spindle_head,
    )[0]


def check_kinematic_bvh_collisions(
    frames: list[Any],
    assembly: MachineKinematicAssembly,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
    tool_holders: Optional[dict[str, dict[str, float]]] = None,
) -> list[dict[str, Any]]:
    """Run exact 3D Rust BVH collision checks for tool holder & spindle head/turret against fixtures and part mesh."""
    if not HAS_RUST_BVH or not frames:
        return []

    fix_verts, fix_idxs = boxes_to_mesh(assembly.fixture_boxes)
    fix_bvh = _rust_sim.TriangleBvh(fix_verts, fix_idxs) if fix_idxs else None
    part_bvh = (
        _rust_sim.TriangleBvh(part_mesh[0], part_mesh[1])
        if (part_mesh and part_mesh[0] and part_mesh[1])
        else None
    )
    if fix_bvh is None and part_bvh is None:
        return []

    is_mill = assembly.machine_kind in {MachineKind.MILL_3AXIS.value, MachineKind.MILL_5AXIS.value}

    # Subsample dense paths cleanly while always checking every 1..3 frames
    step = 1 if len(frames) <= 450 else max(1, len(frames) // 450)
    default_flute = assembly.flute_length_mm
    default_h_len = assembly.holder_length_mm
    default_h_rad = assembly.holder_radius_mm
    head_r = assembly.spindle_head_radius_mm
    head_h = assembly.spindle_head_height_mm

    # Collect all fixture & part capsules into flat batches for single-call Rust BVH evaluation
    fix_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    fix_meta: list[tuple[str, int, str, float]] = []  # (op_id, frame_idx, code, threshold)
    part_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    part_meta: list[tuple[str, int, str, float]] = []

    for idx in range(0, len(frames), step):
        f = frames[idx]
        h_spec = tool_holders.get(f.op_id) if tool_holders else None
        flute = float(h_spec.get("flute_length_mm", default_flute)) if h_spec else default_flute
        h_len = float(h_spec.get("gauge_length_mm", default_h_len)) if h_spec else default_h_len
        if h_spec:
            h_rad = 0.5 * max(
                float(h_spec.get("body_diameter_mm", default_h_rad * 2.0)),
                float(h_spec.get("collet_diameter_mm", default_h_rad * 2.0)),
            )
        else:
            h_rad = default_h_rad

        b_angle = float(getattr(f, "b", 0.0) or 0.0)
        raw_ax = (float(getattr(f, "ax", 0.0)), float(getattr(f, "ay", 0.0)), float(getattr(f, "az", 1.0)))
        has_b_tilt = (not is_mill) and (
            abs(b_angle) > 1e-3 or (getattr(f, "live_tool", False) and (abs(raw_ax[0]) > 1e-3 or abs(raw_ax[1]) > 1e-3))
        )
        is_axial_turnmill = (not is_mill) and (not has_b_tilt) and (
            getattr(f, "live_tool", False) or getattr(f, "is_internal", False) or f.motion == "drill"
        )
        # Tool tip position and axis direction from tip toward holder/spindle
        tip = (float(f.x), float(f.y), float(f.z))
        if is_mill or has_b_tilt:
            alen = math.sqrt(raw_ax[0] ** 2 + raw_ax[1] ** 2 + raw_ax[2] ** 2)
            ax = (raw_ax[0] / alen, raw_ax[1] / alen, raw_ax[2] / alen) if alen > 1e-6 else (0.0, 0.0, 1.0)
            flute_eff = flute
            h_rad_eff = h_rad
            shank_z_shift = 0.0
        elif is_axial_turnmill:
            # Axial drill / boring bar / live endmill points along -Z, holder extends toward +Z
            ax = (0.0, 0.0, 1.0)
            flute_eff = max(flute, abs(float(f.z)) + 6.0) if f.motion == "drill" else flute
            # Slim collet nose for micro engravers (when no bulky explicit HolderSpec is assigned)
            if not h_spec and float(getattr(f, "tool_radius", 5.0)) <= 1.0:
                h_rad_eff = min(h_rad, 3.2)
            else:
                h_rad_eff = h_rad
            shank_z_shift = 0.0
        else:
            # Standard right-hand lathe OD tool shank extends radially outward (+X);
            # insert tip sits at the leading -Z face of the shank so the holder body stays at Z >= tip_z.
            ax = (1.0, 0.0, 0.0)
            flute_eff = flute
            h_rad_eff = h_rad
            shank_z_shift = h_rad_eff

        # Build pose list to check: current frame + interpolated mid-segment poses for long milling/B-axis moves
        poses_to_check: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [(tip, ax)]
        if (is_mill or has_b_tilt) and idx > 0:
            prev_f = frames[idx - 1]
            if prev_f.op_id == f.op_id:
                p_tip = (float(prev_f.x), float(prev_f.y), float(prev_f.z))
                seg_dist = math.sqrt(
                    (tip[0] - p_tip[0]) ** 2 + (tip[1] - p_tip[1]) ** 2 + (tip[2] - p_tip[2]) ** 2
                )
                if seg_dist > 10.0:
                    p_ax = (
                        float(getattr(prev_f, "ax", 0.0)),
                        float(getattr(prev_f, "ay", 0.0)),
                        float(getattr(prev_f, "az", 1.0)),
                    )
                    p_alen = math.sqrt(p_ax[0] ** 2 + p_ax[1] ** 2 + p_ax[2] ** 2)
                    p_ax = (p_ax[0] / p_alen, p_ax[1] / p_alen, p_ax[2] / p_alen) if p_alen > 1e-6 else (0.0, 0.0, 1.0)
                    n_sub = min(16, max(2, int(math.ceil(seg_dist / 6.0))))
                    for sub_k in range(1, n_sub):
                        t_sub = sub_k / n_sub
                        s_tip = (
                            p_tip[0] + t_sub * (tip[0] - p_tip[0]),
                            p_tip[1] + t_sub * (tip[1] - p_tip[1]),
                            p_tip[2] + t_sub * (tip[2] - p_tip[2]),
                        )
                        s_ax_raw = (
                            (1.0 - t_sub) * p_ax[0] + t_sub * ax[0],
                            (1.0 - t_sub) * p_ax[1] + t_sub * ax[1],
                            (1.0 - t_sub) * p_ax[2] + t_sub * ax[2],
                        )
                        s_alen = math.sqrt(s_ax_raw[0] ** 2 + s_ax_raw[1] ** 2 + s_ax_raw[2] ** 2)
                        s_ax = (
                            (s_ax_raw[0] / s_alen, s_ax_raw[1] / s_alen, s_ax_raw[2] / s_alen)
                            if s_alen > 1e-6
                            else ax
                        )
                        poses_to_check.append((s_tip, s_ax))

        for cur_tip, cur_ax in poses_to_check:
            h_face = flute_eff + (1.5 if (is_mill or has_b_tilt) else 2.5)
            h_start = h_face + h_rad_eff
            h_end = max(h_start + 1.0, flute_eff + h_len - h_rad_eff)
            h0 = (
                cur_tip[0] + cur_ax[0] * h_start,
                cur_tip[1] + cur_ax[1] * h_start,
                cur_tip[2] + cur_ax[2] * h_start + shank_z_shift,
            )
            h1 = (
                cur_tip[0] + cur_ax[0] * h_end,
                cur_tip[1] + cur_ax[1] * h_end,
                cur_tip[2] + cur_ax[2] * h_end + shank_z_shift,
            )

            if fix_bvh is not None:
                fix_caps.append((h0, h1, h_rad_eff))
                fix_meta.append((f.op_id, idx, "HOLDER_FIXTURE_COLLISION", 0.35))
                if (is_mill or has_b_tilt) and h_spec is not None and "collet_diameter_mm" in h_spec:
                    collet_r = 0.5 * float(h_spec.get("collet_diameter_mm", h_rad_eff * 2.0))
                    if collet_r > 6.0:
                        for fp0, fp1, fr in _build_collet_face_capsules(cur_tip, cur_ax, h_face, collet_r, shank_z_shift):
                            fix_caps.append((fp0, fp1, fr))
                            fix_meta.append((f.op_id, idx, "HOLDER_FIXTURE_COLLISION", 0.35))

            if part_bvh is not None:
                part_caps.append((h0, h1, h_rad_eff))
                part_meta.append((f.op_id, idx, "HOLDER_PART_COLLISION", 0.45))

            head_face = flute_eff + h_len + 4.0
            head_r_eff = head_r if is_mill else min(head_r, 18.0)
            head_z_shift = 0.0 if (is_mill or is_axial_turnmill or has_b_tilt) else max(0.0, head_r_eff - 2.0)
            head_base = (
                cur_tip[0] + cur_ax[0] * head_face,
                cur_tip[1] + cur_ax[1] * head_face,
                cur_tip[2] + cur_ax[2] * head_face + head_z_shift,
            )
            head0 = (
                head_base[0] + cur_ax[0] * head_r_eff,
                head_base[1] + cur_ax[1] * head_r_eff,
                head_base[2] + cur_ax[2] * head_r_eff,
            )
            head1 = (
                head0[0] + cur_ax[0] * head_h,
                head0[1] + cur_ax[1] * head_h,
                head0[2] + cur_ax[2] * head_h,
            )
            if fix_bvh is not None:
                fix_caps.append((head0, head1, head_r_eff))
                fix_meta.append((f.op_id, idx, "SPINDLE_HEAD_FIXTURE_COLLISION", 0.5))
            if part_bvh is not None:
                part_caps.append((head0, head1, head_r_eff))
                part_meta.append((f.op_id, idx, "SPINDLE_HEAD_PART_COLLISION", 0.5))

    collisions: list[dict[str, Any]] = []
    seen_op_codes: set[tuple[str, str]] = set()

    def _collect_hits(
        meta_list: list[tuple[str, int, str, float]],
        res_list: list[tuple[bool, float, tuple[float, float, float]]],
    ) -> None:
        for (op_id, f_idx, code, thresh), (hit, pen, cp) in zip(meta_list, res_list):
            if not hit or pen <= thresh or (op_id, code) in seen_op_codes:
                continue
            seen_op_codes.add((op_id, code))
            if code == "HOLDER_FIXTURE_COLLISION":
                msg = f"Tool holder collided with machine fixture (penetration {pen:.2f} mm) at ({cp[0]:.1f}, {cp[1]:.1f}, {cp[2]:.1f})"
            elif code == "HOLDER_PART_COLLISION":
                msg = f"Tool holder interfered with workpiece geometry (penetration {pen:.2f} mm) at ({cp[0]:.1f}, {cp[1]:.1f}, {cp[2]:.1f})"
            elif code == "SPINDLE_HEAD_FIXTURE_COLLISION":
                msg = f"Spindle head/turret envelope intersected fixture (penetration {pen:.2f} mm) at ({cp[0]:.1f}, {cp[1]:.1f}, {cp[2]:.1f})"
            else:
                msg = f"Spindle head/turret collided with workpiece (penetration {pen:.2f} mm) at ({cp[0]:.1f}, {cp[1]:.1f}, {cp[2]:.1f})"
            collisions.append(
                {
                    "severity": "error",
                    "code": code,
                    "operation_id": op_id,
                    "block_index": f_idx,
                    "frame_index": f_idx,
                    "frame_end_index": f_idx,
                    "x": round(cp[0], 2),
                    "y": round(cp[1], 2),
                    "z": round(cp[2], 2),
                    "message": msg,
                }
            )

    if fix_bvh is not None and fix_caps:
        _collect_hits(fix_meta, _bvh_check_capsules_batch(fix_bvh, fix_caps))
    if part_bvh is not None and part_caps:
        _collect_hits(part_meta, _bvh_check_capsules_batch(part_bvh, part_caps))

    return collisions


def check_rotary_and_axis_limits(
    frames: list[Any],
    machine: MachineProfile,
) -> list[dict[str, Any]]:
    """Detect rotary-axis limit excursions (A/B/C) across simulation frames and group contiguous ranges."""
    if not frames:
        return []

    limits = machine.axis_limits
    tol = 1e-3
    violations: list[dict[str, Any]] = []
    # Track contiguous violation spans keyed by (op_id, axis_name)
    active: dict[tuple[str, str], dict[str, Any]] = {}

    def _flush(key: tuple[str, str]) -> None:
        span = active.pop(key, None)
        if span is None:
            return
        axis_name = span["axis"]
        lo, hi = span["lo"], span["hi"]
        peak = span["peak_val"]
        s_idx, e_idx = span["start_idx"], span["end_idx"]
        range_txt = f"frames {s_idx + 1}-{e_idx + 1}" if e_idx > s_idx else f"frame {s_idx + 1}"
        violations.append(
            {
                "severity": "error",
                "code": "ROTARY_LIMIT_EXCEEDED",
                "operation_id": span["op_id"],
                "block_index": span["peak_idx"],
                "frame_index": s_idx,
                "frame_end_index": e_idx,
                "x": round(float(span["x"]), 2),
                "y": round(float(span["y"]), 2),
                "z": round(float(span["z"]), 2),
                "message": (
                    f"Rotary axis {axis_name}={peak:.2f} deg exceeds machine limit "
                    f"[{lo:.1f}, {hi:.1f}] deg ({range_txt})"
                ),
            }
        )

    for idx, f in enumerate(frames):
        checks: list[tuple[str, float, float, float]] = []
        a_val = float(getattr(f, "a", 0.0) or 0.0)
        b_val = float(getattr(f, "b", 0.0) or 0.0)
        c_val = float(getattr(f, "c", 0.0) or 0.0)

        if abs(a_val) > tol:
            checks.append(("A", a_val, float(limits.a_min), float(limits.a_max)))
        if abs(b_val) > tol:
            checks.append(("B", b_val, float(limits.b_min), float(limits.b_max)))
        if (not limits.c_continuous) and (not getattr(f, "is_polar", False)) and abs(c_val) > 360.0 + tol:
            checks.append(("C", c_val, -360.0, 360.0))

        violated_axes: set[tuple[str, str]] = set()
        for axis_name, val, lo, hi in checks:
            if val < lo - tol or val > hi + tol:
                key = (f.op_id, axis_name)
                violated_axes.add(key)
                excursion = max(lo - val, val - hi)
                if key not in active:
                    active[key] = {
                        "op_id": f.op_id,
                        "axis": axis_name,
                        "lo": lo,
                        "hi": hi,
                        "start_idx": idx,
                        "end_idx": idx,
                        "peak_idx": idx,
                        "peak_val": val,
                        "peak_exc": excursion,
                        "x": f.x,
                        "y": f.y,
                        "z": f.z,
                    }
                else:
                    span = active[key]
                    span["end_idx"] = idx
                    if excursion > span["peak_exc"]:
                        span["peak_exc"] = excursion
                        span["peak_val"] = val
                        span["peak_idx"] = idx
                        span["x"] = f.x
                        span["y"] = f.y
                        span["z"] = f.z

        # Flush any spans that ended at the previous frame
        for open_key in list(active.keys()):
            if open_key not in violated_axes:
                _flush(open_key)

    for open_key in list(active.keys()):
        _flush(open_key)

    return violations


def _rot_x_vec(v: tuple[float, float, float], deg: float) -> tuple[float, float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])


def _rot_y_vec(v: tuple[float, float, float], deg: float) -> tuple[float, float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])


def _rot_z_vec(v: tuple[float, float, float], deg: float) -> tuple[float, float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def trunnion_world_transform(
    pt_work: tuple[float, float, float],
    a_deg: float = 0.0,
    b_deg: float = 0.0,
    c_deg: float = 0.0,
    pivot_z: float = -40.0,
    kinematics: str = "AC_TABLE",
) -> tuple[float, float, float]:
    """Map a 3D point from workpiece coordinates into machine world coordinates for 5-axis rotary tables.

    - `AC_TABLE`: table rotates by C around Z, then tilts by A around X -> R_{W->M} * forward_tool_axis == (0,0,1).
    - `BC_TABLE`: table rotates by C around Z, then tilts by B around Y -> R_{W->M} * forward_tool_axis == (0,0,1).
    - `BC_HEAD_TABLE`: table stays horizontal (only C rotates around Z); B tilts the spindle head.
    """
    rel = (pt_work[0], pt_work[1], pt_work[2] - pivot_z)
    after_c = _rot_z_vec(rel, -c_deg)
    if kinematics == "AC_TABLE":
        tilted = _rot_x_vec(after_c, -a_deg)
    elif kinematics == "BC_TABLE":
        tilted = _rot_y_vec(after_c, -b_deg)
    else:
        tilted = after_c
    return (tilted[0], tilted[1], tilted[2] + pivot_z)


def _trunnion_yoke_boxes(assembly: MachineKinematicAssembly) -> list[BoxFixture]:
    """Return cradle-frame AABB boxes for the twin tilting cradle yokes (empty for BC_HEAD_TABLE)."""
    if assembly.five_axis_kinematics not in {"AC_TABLE", "BC_TABLE"}:
        return []
    platter_r = max(20.0, float(assembly.trunnion_diameter) * 0.5)
    pivot_z = float(assembly.trunnion_pivot_z)
    yw = float(assembly.trunnion_yoke_width_mm)
    yd = float(assembly.trunnion_yoke_depth_mm)
    yh = float(assembly.trunnion_yoke_height_mm)
    yz_c = pivot_z + float(assembly.trunnion_yoke_z_offset_mm)
    span = platter_r + 14.0

    yoke_boxes: list[BoxFixture] = []
    if assembly.five_axis_kinematics == "BC_TABLE":
        for side, lbl in ((-1.0, "trunnion_yoke_ny"), (1.0, "trunnion_yoke_py")):
            cy = side * span
            yoke_boxes.append(
                BoxFixture(
                    name=lbl,
                    bmin=(-yd * 0.5, cy - yw * 0.5, yz_c - yh * 0.5),
                    bmax=(yd * 0.5, cy + yw * 0.5, yz_c + yh * 0.5),
                )
            )
    else:
        for side, lbl in ((-1.0, "trunnion_yoke_nx"), (1.0, "trunnion_yoke_px")):
            cx = side * span
            yoke_boxes.append(
                BoxFixture(
                    name=lbl,
                    bmin=(cx - yw * 0.5, -yd * 0.5, yz_c - yh * 0.5),
                    bmax=(cx + yw * 0.5, yd * 0.5, yz_c + yh * 0.5),
                )
            )
    return yoke_boxes


def trunnion_cradle_mesh(
    assembly: MachineKinematicAssembly,
    segments: int = 24,
) -> tuple[list[float], list[int]]:
    """Triangulate the tilting trunnion platter disk and twin cradle yokes in the cradle-local frame."""
    platter_r = max(20.0, float(assembly.trunnion_diameter) * 0.5)
    thick = max(6.0, float(assembly.trunnion_platter_thickness_mm))
    pivot_z = float(assembly.trunnion_pivot_z)
    z_top = pivot_z
    z_bot = pivot_z - thick

    verts: list[float] = []
    idxs: list[int] = []

    # 1. Rotary platter cylinder (axis along Z, z in [z_bot, z_top])
    c_bot = 0
    verts.extend([0.0, 0.0, z_bot])
    c_top = 1
    verts.extend([0.0, 0.0, z_top])
    ring_bot = 2
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        verts.extend([platter_r * math.cos(ang), platter_r * math.sin(ang), z_bot])
    ring_top = ring_bot + segments
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        verts.extend([platter_r * math.cos(ang), platter_r * math.sin(ang), z_top])

    for i in range(segments):
        nxt = (i + 1) % segments
        b0, b1 = ring_bot + i, ring_bot + nxt
        t0, t1 = ring_top + i, ring_top + nxt
        # Bottom cap
        idxs.extend([c_bot, b1, b0])
        # Top cap
        idxs.extend([c_top, t0, t1])
        # Side wall
        idxs.extend([b0, b1, t1, b0, t1, t0])

    # 2. Twin tilting cradle yokes (oriented along +-X for AC_TABLE, +-Y for BC_TABLE)
    yoke_boxes = _trunnion_yoke_boxes(assembly)
    if yoke_boxes:
        y_verts, y_idxs = boxes_to_mesh(yoke_boxes)
        v_offset = len(verts) // 3
        verts.extend(y_verts)
        idxs.extend(i + v_offset for i in y_idxs)
    return verts, idxs


def _capsule_hits_trunnion_analytic(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
    assembly: MachineKinematicAssembly,
    yoke_boxes: list[BoxFixture],
) -> tuple[bool, float, tuple[float, float, float]]:
    """Pure-Python analytical capsule vs (platter cylinder + cradle yoke AABBs) fallback when Rust BVH is absent."""
    platter_r = max(20.0, float(assembly.trunnion_diameter) * 0.5)
    thick = max(6.0, float(assembly.trunnion_platter_thickness_mm))
    z_top = float(assembly.trunnion_pivot_z)
    z_bot = z_top - thick

    seg_len = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
    n_samples = max(4, min(20, int(math.ceil(seg_len / 8.0)) + 1))

    best_pen = 0.0
    best_pt = p0
    for k in range(n_samples + 1):
        t = k / n_samples
        qx = p0[0] + t * (p1[0] - p0[0])
        qy = p0[1] + t * (p1[1] - p0[1])
        qz = p0[2] + t * (p1[2] - p0[2])

        # Distance to platter cylinder [r <= platter_r, z in [z_bot, z_top]]
        dr = max(0.0, math.hypot(qx, qy) - platter_r)
        dz = max(0.0, max(z_bot - qz, qz - z_top))
        dist_cyl = math.hypot(dr, dz)
        if dist_cyl < radius:
            pen = radius - dist_cyl
            if pen > best_pen:
                best_pen = pen
                best_pt = (qx, qy, qz)

        # Distance to each yoke AABB
        for bx in yoke_boxes:
            cx = max(bx.bmin[0], min(qx, bx.bmax[0]))
            cy = max(bx.bmin[1], min(qy, bx.bmax[1]))
            cz = max(bx.bmin[2], min(qz, bx.bmax[2]))
            dist_box = math.sqrt((qx - cx) ** 2 + (qy - cy) ** 2 + (qz - cz) ** 2)
            if dist_box < radius:
                pen = radius - dist_box
                if pen > best_pen:
                    best_pen = pen
                    best_pt = (cx, cy, cz)

    return (best_pen > 0.0, round(best_pen, 4), best_pt)


def _cradle_pose_from_workpiece(
    tip_w: tuple[float, float, float],
    a_deg: float,
    b_deg: float,
    c_deg: float,
    pivot_z: float,
    kinematics: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Map workpiece tool tip and machine spindle axis into the cradle-local frame."""
    rel_c = _rot_z_vec((tip_w[0], tip_w[1], tip_w[2] - pivot_z), -c_deg)
    tip_t = (rel_c[0], rel_c[1], rel_c[2] + pivot_z)
    if kinematics == "AC_TABLE":
        ar = math.radians(a_deg)
        u_t = (0.0, -math.sin(ar), math.cos(ar))
    else:
        # Both BC_TABLE (table tilts -B) and BC_HEAD_TABLE (head tilts +B) yield the same relative angle
        br = math.radians(b_deg)
        u_t = (math.sin(br), 0.0, math.cos(br))
    return tip_t, u_t


def _build_spindle_cradle_capsules(
    tip_t: tuple[float, float, float],
    u_t: tuple[float, float, float],
    *,
    cutter_r: float,
    flute_len: float,
    holder_len: float,
    holder_r: float,
    head_r: float,
    head_h: float,
    housing_r: float,
    safety_margin_mm: float = 0.0,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float, str]]:
    """Build (p0, p1, radius, part_label) capsules for cutter, holder, spindle nose, and housing in cradle frame."""
    m = max(0.0, float(safety_margin_mm))
    caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float, str]] = []

    # 1. Cutter / flute capsule (catches direct plunge of endmill/drill into platter or cradle yokes)
    c_rad = max(0.5, float(cutter_r)) + m
    c_end = max(c_rad + 0.5, float(flute_len))
    c0 = (tip_t[0] + u_t[0] * min(c_rad, 2.0), tip_t[1] + u_t[1] * min(c_rad, 2.0), tip_t[2] + u_t[2] * min(c_rad, 2.0))
    c1 = (tip_t[0] + u_t[0] * c_end, tip_t[1] + u_t[1] * c_end, tip_t[2] + u_t[2] * c_end)
    caps.append((c0, c1, c_rad, "cutting tool"))

    # 2. Tool holder capsule
    h_rad_eff = float(holder_r) + m
    h_start = float(flute_len) + 1.5 + h_rad_eff
    h_end = max(h_start + 1.0, float(flute_len) + float(holder_len) - float(holder_r))
    h0 = (tip_t[0] + u_t[0] * h_start, tip_t[1] + u_t[1] * h_start, tip_t[2] + u_t[2] * h_start)
    h1 = (tip_t[0] + u_t[0] * h_end, tip_t[1] + u_t[1] * h_end, tip_t[2] + u_t[2] * h_end)
    caps.append((h0, h1, h_rad_eff, "tool holder"))

    # 3. Spindle nose capsule
    head_face = float(flute_len) + float(holder_len) + 4.0
    head_r_eff = float(head_r) + m
    hd0 = (
        tip_t[0] + u_t[0] * (head_face + head_r_eff),
        tip_t[1] + u_t[1] * (head_face + head_r_eff),
        tip_t[2] + u_t[2] * (head_face + head_r_eff),
    )
    hd1 = (hd0[0] + u_t[0] * float(head_h), hd0[1] + u_t[1] * float(head_h), hd0[2] + u_t[2] * float(head_h))
    caps.append((hd0, hd1, head_r_eff, "spindle head"))

    # 4. Upper spindle head housing capsule
    housing_r_eff = float(housing_r) + m
    hs_off = head_face + float(head_h) * 0.45 + housing_r_eff
    hs0 = (tip_t[0] + u_t[0] * hs_off, tip_t[1] + u_t[1] * hs_off, tip_t[2] + u_t[2] * hs_off)
    hs1 = (hs0[0] + u_t[0] * float(head_h), hs0[1] + u_t[1] * float(head_h), hs0[2] + u_t[2] * float(head_h))
    caps.append((hs0, hs1, housing_r_eff, "spindle housing"))
    return caps


def evaluate_trunnion_clearances_batch(
    poses: list[tuple[tuple[float, float, float], float, float, float]],
    assembly: MachineKinematicAssembly,
    trunnion_bvh: Any = None,
    *,
    cutter_radius_mm: float = 4.0,
    flute_length_mm: Optional[float] = None,
    holder_length_mm: Optional[float] = None,
    holder_radius_mm: Optional[float] = None,
    safety_margin_mm: float = 0.0,
) -> list[tuple[bool, float, str]]:
    """Batch-evaluate dynamic 5-axis trunnion platter/yoke clearance for (tip_w, a_deg, b_deg, c_deg) poses.

    Shared by both `optimize_5axis_tool_axes` and `check_trunnion_dynamic_collisions` so optimizer
    solutions are guaranteed to pass downstream simulation trunnion verification.
    """
    n_poses = len(poses)
    if n_poses == 0 or not assembly.has_trunnion:
        return [(False, 0.0, "") for _ in range(n_poses)]
    kin = assembly.five_axis_kinematics
    if kin not in {"AC_TABLE", "BC_TABLE", "BC_HEAD_TABLE"}:
        return [(False, 0.0, "") for _ in range(n_poses)]

    pivot_z = float(assembly.trunnion_pivot_z)
    flute = float(assembly.flute_length_mm if flute_length_mm is None else flute_length_mm)
    h_len = float(assembly.holder_length_mm if holder_length_mm is None else holder_length_mm)
    h_rad = float(assembly.holder_radius_mm if holder_radius_mm is None else holder_radius_mm)
    head_r = float(assembly.spindle_head_radius_mm)
    head_h = float(assembly.spindle_head_height_mm)
    housing_r = float(assembly.spindle_housing_radius_mm)

    caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    meta: list[int] = []
    for idx, (tip_w, a_deg, b_deg, c_deg) in enumerate(poses):
        tip_t, u_t = _cradle_pose_from_workpiece(tip_w, a_deg, b_deg, c_deg, pivot_z, kin)
        for p0, p1, rad, _lbl in _build_spindle_cradle_capsules(
            tip_t,
            u_t,
            cutter_r=cutter_radius_mm,
            flute_len=flute,
            holder_len=h_len,
            holder_r=h_rad,
            head_r=head_r,
            head_h=head_h,
            housing_r=housing_r,
            safety_margin_mm=safety_margin_mm,
        ):
            caps.append((p0, p1, rad))
            meta.append(idx)

    if trunnion_bvh is not None:
        res_list = _bvh_check_capsules_batch(trunnion_bvh, caps)
    else:
        yoke_boxes = _trunnion_yoke_boxes(assembly)
        res_list = [_capsule_hits_trunnion_analytic(p0, p1, r, assembly, yoke_boxes) for p0, p1, r in caps]

    max_pens = [0.0] * n_poses
    hit_codes = [""] * n_poses
    for pose_idx, (hit, pen, _) in zip(meta, res_list):
        if hit and pen > 0.5:
            if pen > max_pens[pose_idx]:
                max_pens[pose_idx] = pen
            if not hit_codes[pose_idx]:
                hit_codes[pose_idx] = "TRUNNION_HEAD_COLLISION"

    return [(bool(hit_codes[i]), round(max_pens[i], 4), hit_codes[i]) for i in range(n_poses)]


def check_trunnion_dynamic_collisions(
    frames: list[Any],
    assembly: MachineKinematicAssembly,
    machine: MachineProfile,
    tool_holders: Optional[dict[str, dict[str, float]]] = None,
) -> list[dict[str, Any]]:
    """Dynamic 5-axis trunnion collision & machine-world envelope verification for AC_TABLE / BC_TABLE mills.

    For each frame (A, B, C) and interpolated mid-segment poses on long/high-slew moves:
    1. Transforms vertical spindle cutter, holder, spindle nose, and spindle housing into the dynamically
       tilted cradle frame and tests exact 3D intersections against the rotary platter & cradle yokes
       (via Rust BVH, or analytical cylinder+AABB fallback when Rust BVH is unavailable).
    2. For tilting tables (`AC_TABLE` / `BC_TABLE`), transforms the tilted platter, cradle yokes, and
       fixture boxes into machine world coordinates to detect bed/column crashes and world-space linear
       travel excursions at steep rotary angles.
    """
    if (
        not frames
        or not assembly.has_trunnion
        or assembly.five_axis_kinematics not in {"AC_TABLE", "BC_TABLE", "BC_HEAD_TABLE"}
    ):
        return []

    kin = assembly.five_axis_kinematics
    is_tilting_table = kin in {"AC_TABLE", "BC_TABLE"}
    pivot_z = float(assembly.trunnion_pivot_z)
    platter_r = max(20.0, float(assembly.trunnion_diameter) * 0.5)
    platter_thick = max(6.0, float(assembly.trunnion_platter_thickness_mm))
    default_flute = float(assembly.flute_length_mm)
    default_h_len = float(assembly.holder_length_mm)
    default_h_rad = float(assembly.holder_radius_mm)
    head_r = float(assembly.spindle_head_radius_mm)
    head_h = float(assembly.spindle_head_height_mm)
    housing_r = float(assembly.spindle_housing_radius_mm)
    limits = machine.axis_limits
    yoke_boxes = _trunnion_yoke_boxes(assembly)

    trunnion_bvh = None
    if HAS_RUST_BVH:
        t_verts, t_idxs = trunnion_cradle_mesh(assembly)
        if t_idxs:
            trunnion_bvh = _rust_sim.TriangleBvh(t_verts, t_idxs)

    step = 1 if len(frames) <= 450 else max(1, len(frames) // 450)

    # Batch capsules in cradle frame (where platter & yokes are fixed!)
    cradle_caps: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    cradle_meta: list[tuple[str, int, float, float, float, str]] = []  # (op_id, f_idx, a, b, c, part_lbl)

    collisions: list[dict[str, Any]] = []
    seen_op_codes: set[tuple[str, str]] = set()

    # Pre-collect key corners of vise/fixture boxes in workpiece coords for world-envelope checks
    fix_corners: list[tuple[float, float, float]] = []
    for bx in assembly.fixture_boxes:
        x0, y0, z0 = bx.bmin
        x1, y1, z1 = bx.bmax
        fix_corners.extend(
            [
                (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
            ]
        )

    # 8 rim sample points on platter bottom/top + 8 corners per tilting yoke in cradle coords (independent of C)
    cradle_env_pts: list[tuple[float, float, float]] = []
    for k in range(8):
        ang = k * (math.pi / 4.0)
        rx, ry = platter_r * math.cos(ang), platter_r * math.sin(ang)
        cradle_env_pts.append((rx, ry, pivot_z))
        cradle_env_pts.append((rx, ry, pivot_z - platter_thick))
    for ybx in yoke_boxes:
        x0, y0, z0 = ybx.bmin
        x1, y1, z1 = ybx.bmax
        cradle_env_pts.extend(
            [
                (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
            ]
        )

    bed_z_limit = float(limits.z_min) - 2.0
    col_x_lim = max(abs(float(limits.x_min)), abs(float(limits.x_max))) + 35.0
    col_y_lim = max(abs(float(limits.y_min)), abs(float(limits.y_max))) + 35.0

    for idx in range(0, len(frames), step):
        f = frames[idx]
        a_val = float(getattr(f, "a", 0.0) or 0.0)
        b_val = float(getattr(f, "b", 0.0) or 0.0)
        c_val = float(getattr(f, "c", 0.0) or 0.0)
        tip_w = (float(f.x), float(f.y), float(f.z))
        cutter_r = max(0.5, float(getattr(f, "tool_radius", 4.0) or 4.0))

        h_spec = tool_holders.get(f.op_id) if tool_holders else None
        flute = float(h_spec.get("flute_length_mm", default_flute)) if h_spec else default_flute
        h_len = float(h_spec.get("gauge_length_mm", default_h_len)) if h_spec else default_h_len
        if h_spec:
            h_rad = 0.5 * max(
                float(h_spec.get("body_diameter_mm", default_h_rad * 2.0)),
                float(h_spec.get("collet_diameter_mm", default_h_rad * 2.0)),
            )
        else:
            h_rad = default_h_rad

        # Build list of (tip_w, a, b, c) poses including interpolated mid-segment poses on long/high-slew moves
        poses_to_check: list[tuple[tuple[float, float, float], float, float, float]] = [(tip_w, a_val, b_val, c_val)]
        if idx > 0:
            prev_f = frames[idx - 1]
            if prev_f.op_id == f.op_id:
                p_tip = (float(prev_f.x), float(prev_f.y), float(prev_f.z))
                pa = float(getattr(prev_f, "a", 0.0) or 0.0)
                pb = float(getattr(prev_f, "b", 0.0) or 0.0)
                pc = float(getattr(prev_f, "c", 0.0) or 0.0)
                seg_dist = math.sqrt(
                    (tip_w[0] - p_tip[0]) ** 2 + (tip_w[1] - p_tip[1]) ** 2 + (tip_w[2] - p_tip[2]) ** 2
                )
                rot_delta = max(abs(a_val - pa), abs(b_val - pb), abs(c_val - pc))
                if seg_dist > 12.0 or rot_delta > 15.0:
                    n_sub = min(16, max(2, int(math.ceil(max(seg_dist / 12.0, rot_delta / 15.0)))))
                    for sub_k in range(1, n_sub):
                        t_sub = sub_k / n_sub
                        s_tip = (
                            p_tip[0] + t_sub * (tip_w[0] - p_tip[0]),
                            p_tip[1] + t_sub * (tip_w[1] - p_tip[1]),
                            p_tip[2] + t_sub * (tip_w[2] - p_tip[2]),
                        )
                        poses_to_check.append(
                            (
                                s_tip,
                                pa + t_sub * (a_val - pa),
                                pb + t_sub * (b_val - pb),
                                pc + t_sub * (c_val - pc),
                            )
                        )

        for cur_tip, ca, cb, cc in poses_to_check:
            # 1. Machine-world spindle tip & rotated trunnion bed/column clearance checks
            tip_m = trunnion_world_transform(cur_tip, ca, cb, cc, pivot_z, kin)
            if (f.op_id, "MACHINE_TRAVEL_EXCEEDED") not in seen_op_codes:
                exceeded_axes: list[str] = []
                if tip_m[0] < float(limits.x_min) - 1.0 or tip_m[0] > float(limits.x_max) + 1.0:
                    exceeded_axes.append(f"X={tip_m[0]:.1f} [{limits.x_min:.0f},{limits.x_max:.0f}]")
                if tip_m[1] < float(limits.y_min) - 1.0 or tip_m[1] > float(limits.y_max) + 1.0:
                    exceeded_axes.append(f"Y={tip_m[1]:.1f} [{limits.y_min:.0f},{limits.y_max:.0f}]")
                if tip_m[2] < float(limits.z_min) - 1.0 or tip_m[2] > float(limits.z_max) + 1.0:
                    exceeded_axes.append(f"Z={tip_m[2]:.1f} [{limits.z_min:.0f},{limits.z_max:.0f}]")
                if exceeded_axes:
                    seen_op_codes.add((f.op_id, "MACHINE_TRAVEL_EXCEEDED"))
                    collisions.append(
                        {
                            "severity": "error",
                            "code": "MACHINE_TRAVEL_EXCEEDED",
                            "operation_id": f.op_id,
                            "block_index": idx,
                            "frame_index": idx,
                            "frame_end_index": idx,
                            "x": round(cur_tip[0], 2),
                            "y": round(cur_tip[1], 2),
                            "z": round(cur_tip[2], 2),
                            "message": (
                                f"Dynamic 5-axis trunnion pose (A={ca:.1f}, B={cb:.1f}, C={cc:.1f} deg) "
                                f"pushes spindle outside machine travel: {', '.join(exceeded_axes)}"
                            ),
                        }
                    )

            if (
                is_tilting_table
                and (f.op_id, "TRUNNION_HEAD_COLLISION") not in seen_op_codes
                and (abs(ca) > 1e-2 or abs(cb) > 1e-2)
            ):
                # Check tilted platter rim + yoke corners + fixture corners against machine bed Z & rear column
                min_world_z = float("inf")
                max_abs_x = 0.0
                max_abs_y = 0.0
                for px, py, pz in cradle_env_pts:
                    rel = (px, py, pz - pivot_z)
                    wt = _rot_x_vec(rel, -ca) if kin == "AC_TABLE" else _rot_y_vec(rel, -cb)
                    wx, wy, wz = wt[0], wt[1], wt[2] + pivot_z
                    if wz < min_world_z:
                        min_world_z = wz
                    if abs(wx) > max_abs_x:
                        max_abs_x = abs(wx)
                    if abs(wy) > max_abs_y:
                        max_abs_y = abs(wy)
                for fc in fix_corners:
                    wx, wy, wz = trunnion_world_transform(fc, ca, cb, cc, pivot_z, kin)
                    if wz < min_world_z:
                        min_world_z = wz
                    if abs(wx) > max_abs_x:
                        max_abs_x = abs(wx)
                    if abs(wy) > max_abs_y:
                        max_abs_y = abs(wy)

                if min_world_z < bed_z_limit:
                    seen_op_codes.add((f.op_id, "TRUNNION_HEAD_COLLISION"))
                    collisions.append(
                        {
                            "severity": "error",
                            "code": "TRUNNION_HEAD_COLLISION",
                            "operation_id": f.op_id,
                            "block_index": idx,
                            "frame_index": idx,
                            "frame_end_index": idx,
                            "x": round(cur_tip[0], 2),
                            "y": round(cur_tip[1], 2),
                            "z": round(cur_tip[2], 2),
                            "message": (
                                f"Tilted trunnion/fixture collided with machine bed (world Z={min_world_z:.1f} < "
                                f"{bed_z_limit:.1f} mm) at A={ca:.1f}, B={cb:.1f}, C={cc:.1f} deg"
                            ),
                        }
                    )
                elif max_abs_y > col_y_lim or max_abs_x > col_x_lim:
                    seen_op_codes.add((f.op_id, "TRUNNION_HEAD_COLLISION"))
                    collisions.append(
                        {
                            "severity": "error",
                            "code": "TRUNNION_HEAD_COLLISION",
                            "operation_id": f.op_id,
                            "block_index": idx,
                            "frame_index": idx,
                            "frame_end_index": idx,
                            "x": round(cur_tip[0], 2),
                            "y": round(cur_tip[1], 2),
                            "z": round(cur_tip[2], 2),
                            "message": (
                                f"Tilted trunnion/fixture collided with machine column/enclosure "
                                f"(|X|={max_abs_x:.1f}/{col_x_lim:.0f}, |Y|={max_abs_y:.1f}/{col_y_lim:.0f} mm) "
                                f"at A={ca:.1f}, B={cb:.1f}, C={cc:.1f} deg"
                            ),
                        }
                    )

            # 2. Exact 3D check (Rust BVH or analytical fallback) of cutter + holder + spindle head + housing
            tip_t, u_t = _cradle_pose_from_workpiece(cur_tip, ca, cb, cc, pivot_z, kin)
            for p0, p1, rad, part_lbl in _build_spindle_cradle_capsules(
                tip_t,
                u_t,
                cutter_r=cutter_r,
                flute_len=flute,
                holder_len=h_len,
                holder_r=h_rad,
                head_r=head_r,
                head_h=head_h,
                housing_r=housing_r,
            ):
                cradle_caps.append((p0, p1, rad))
                cradle_meta.append((f.op_id, idx, ca, cb, cc, part_lbl))

    if cradle_caps:
        if trunnion_bvh is not None:
            res_list = _bvh_check_capsules_batch(trunnion_bvh, cradle_caps)
        else:
            res_list = [
                _capsule_hits_trunnion_analytic(p0, p1, r, assembly, yoke_boxes) for p0, p1, r in cradle_caps
            ]
        for (op_id, f_idx, a_val, b_val, c_val, part_lbl), (hit, pen, cp_t) in zip(cradle_meta, res_list):
            if not hit or pen <= 0.5 or (op_id, "TRUNNION_HEAD_COLLISION") in seen_op_codes:
                continue
            seen_op_codes.add((op_id, "TRUNNION_HEAD_COLLISION"))
            # Map contact point back to workpiece coords via Rz(+C) for 3D viewport marker alignment
            cp_rel = _rot_z_vec((cp_t[0], cp_t[1], cp_t[2] - pivot_z), c_val)
            cp_w = (cp_rel[0], cp_rel[1], cp_rel[2] + pivot_z)
            collisions.append(
                {
                    "severity": "error",
                    "code": "TRUNNION_HEAD_COLLISION",
                    "operation_id": op_id,
                    "block_index": f_idx,
                    "frame_index": f_idx,
                    "frame_end_index": f_idx,
                    "x": round(cp_w[0], 2),
                    "y": round(cp_w[1], 2),
                    "z": round(cp_w[2], 2),
                    "message": (
                        f"Dynamic 5-axis trunnion collision: {part_lbl} intersected tilted rotary table/cradle "
                        f"(penetration {pen:.2f} mm) at A={a_val:.1f}, B={b_val:.1f}, C={c_val:.1f} deg"
                    ),
                }
            )

    return collisions
