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
    # Tool holder & spindle head envelope
    flute_length_mm: float = 24.0
    holder_radius_mm: float = 16.0
    holder_length_mm: float = 48.0
    spindle_head_radius_mm: float = 44.0
    spindle_head_height_mm: float = 85.0
    # Explicit 3D obstacle boxes used for BVH collision mesh construction
    fixture_boxes: list[BoxFixture] = Field(default_factory=list)


def build_machine_assembly(machine: MachineProfile, setup: SetupSpec) -> MachineKinematicAssembly:
    """Construct a physically scaled 3D kinematic assembly and fixture collision obstacles for a setup."""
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
            fixture_boxes=boxes,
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
    ]
    return MachineKinematicAssembly(
        machine_key=machine.key,
        machine_kind=machine.kind.value,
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
        fixture_boxes=boxes,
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
        return (round(sb, 5), 0.0, round(cb, 5))

    return (0.0, 0.0, 1.0)


def check_kinematic_bvh_collisions(
    frames: list[Any],
    assembly: MachineKinematicAssembly,
    part_mesh: Optional[tuple[list[float], list[int]]] = None,
) -> list[dict[str, Any]]:
    """Run exact 3D Rust BVH collision checks for tool holder & spindle head against fixtures and part mesh."""
    if not HAS_RUST_BVH or not frames:
        return []

    fix_verts, fix_idxs = boxes_to_mesh(assembly.fixture_boxes)
    fix_bvh = _rust_sim.TriangleBvh(fix_verts, fix_idxs) if fix_idxs else None
    part_bvh = (
        _rust_sim.TriangleBvh(part_mesh[0], part_mesh[1])
        if (part_mesh and part_mesh[0] and part_mesh[1])
        else None
    )

    collisions: list[dict[str, Any]] = []
    seen_op_codes: set[tuple[str, str]] = set()
    is_mill = assembly.machine_kind in {MachineKind.MILL_3AXIS.value, MachineKind.MILL_5AXIS.value}

    # Subsample dense paths cleanly while always checking every 1..3 frames
    step = 1 if len(frames) <= 450 else max(1, len(frames) // 450)
    flute = assembly.flute_length_mm
    h_len = assembly.holder_length_mm
    h_rad = assembly.holder_radius_mm
    head_r = assembly.spindle_head_radius_mm
    head_h = assembly.spindle_head_height_mm

    for idx in range(0, len(frames), step):
        f = frames[idx]
        # Tool tip position and axis direction from tip toward holder/spindle
        tip = (float(f.x), float(f.y), float(f.z))
        if is_mill:
            ax = (float(getattr(f, "ax", 0.0)), float(getattr(f, "ay", 0.0)), float(getattr(f, "az", 1.0)))
            alen = math.sqrt(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2)
            ax = (ax[0] / alen, ax[1] / alen, ax[2] / alen) if alen > 1e-6 else (0.0, 0.0, 1.0)
            flute_eff = flute
        elif getattr(f, "live_tool", False) or getattr(f, "is_internal", False) or f.motion == "drill":
            # Axial drill / boring bar / live endmill points along -Z, holder extends toward +Z
            ax = (0.0, 0.0, 1.0)
            flute_eff = max(flute, abs(float(f.z)) + 6.0) if f.motion == "drill" else flute
        else:
            # Standard lathe OD tool shank extends radially outward (+X)
            ax = (1.0, 0.0, 0.0)
            flute_eff = flute

        h0 = (
            tip[0] + ax[0] * (flute_eff + 1.5),
            tip[1] + ax[1] * (flute_eff + 1.5),
            tip[2] + ax[2] * (flute_eff + 1.5),
        )
        h1 = (
            tip[0] + ax[0] * (flute_eff + h_len),
            tip[1] + ax[1] * (flute_eff + h_len),
            tip[2] + ax[2] * (flute_eff + h_len),
        )

        # 1. Holder vs Fixture BVH collision (vise jaws / chuck body)
        if fix_bvh is not None and (f.op_id, "HOLDER_FIXTURE_COLLISION") not in seen_op_codes:
            res = json.loads(fix_bvh.check_capsule_json(h0, h1, h_rad))
            if res.get("hit") and res.get("penetration_mm", 0.0) > 0.35:
                cp = res["contact_point"]
                seen_op_codes.add((f.op_id, "HOLDER_FIXTURE_COLLISION"))
                collisions.append(
                    {
                        "severity": "error",
                        "code": "HOLDER_FIXTURE_COLLISION",
                        "operation_id": f.op_id,
                        "block_index": idx,
                        "x": round(cp[0], 2),
                        "y": round(cp[1], 2),
                        "z": round(cp[2], 2),
                        "message": (
                            f"Tool holder collided with machine fixture (penetration {res['penetration_mm']:.2f} mm) "
                            f"at ({cp[0]:.1f}, {cp[1]:.1f}, {cp[2]:.1f})"
                        ),
                    }
                )

        # 2. Holder vs Target CAD Part BVH collision (deep wall/overhang interference)
        if part_bvh is not None and is_mill and (f.op_id, "HOLDER_PART_COLLISION") not in seen_op_codes:
            res_p = json.loads(part_bvh.check_capsule_json(h0, h1, h_rad))
            if res_p.get("hit") and res_p.get("penetration_mm", 0.0) > 0.45:
                cp = res_p["contact_point"]
                seen_op_codes.add((f.op_id, "HOLDER_PART_COLLISION"))
                collisions.append(
                    {
                        "severity": "error",
                        "code": "HOLDER_PART_COLLISION",
                        "operation_id": f.op_id,
                        "block_index": idx,
                        "x": round(cp[0], 2),
                        "y": round(cp[1], 2),
                        "z": round(cp[2], 2),
                        "message": (
                            f"Tool holder interfered with workpiece geometry (penetration {res_p['penetration_mm']:.2f} mm) "
                            f"at ({cp[0]:.1f}, {cp[1]:.1f}, {cp[2]:.1f})"
                        ),
                    }
                )

        # 3. Spindle Head AABB vs Fixture BVH (milling / 5-axis)
        if fix_bvh is not None and is_mill and (f.op_id, "HEAD_FIXTURE_COLLISION") not in seen_op_codes:
            head_base = (
                tip[0] + ax[0] * (flute + h_len + 4.0),
                tip[1] + ax[1] * (flute + h_len + 4.0),
                tip[2] + ax[2] * (flute + h_len + 4.0),
            )
            bmin = (head_base[0] - head_r, head_base[1] - head_r, head_base[2])
            bmax = (head_base[0] + head_r, head_base[1] + head_r, head_base[2] + head_h)
            if fix_bvh.check_aabb(bmin, bmax):
                seen_op_codes.add((f.op_id, "HEAD_FIXTURE_COLLISION"))
                collisions.append(
                    {
                        "severity": "error",
                        "code": "HEAD_FIXTURE_COLLISION",
                        "operation_id": f.op_id,
                        "block_index": idx,
                        "x": round(head_base[0], 2),
                        "y": round(head_base[1], 2),
                        "z": round(head_base[2], 2),
                        "message": f"Spindle head envelope intersected fixture at Z={head_base[2]:.1f}",
                    }
                )

    return collisions
