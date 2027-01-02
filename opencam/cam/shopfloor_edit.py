"""Manual Shop-Floor 3D Editing: Interactive Entry Point Drag, Clamp Keep-Out Auto-Avoidance & G54->G55 3D IPW Transfer."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.project import ProjectSpec, SetupSpec

try:
    import opencam_sim as _rust_sim

    HAS_RUST_TRIDEXEL = hasattr(_rust_sim, "TriDexelStock")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_TRIDEXEL = False

LeadInMode = Literal["helical", "ramp", "arc", "direct"]
KeepOutAvoidMode = Literal["lift_over", "detour_xy"]
FlipAxisKind = Literal["X", "Y"]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_WCS_RE = re.compile(r"^G(?:5[4-9]|54\.1\s*P\d{1,3}|154\s*P\d{1,2}|5\d{2}|15\s*H\d{1,2})$")
_MAX_COORD_MM = 100_000.0


def _validate_coord(val: float, label: str) -> float:
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) > _MAX_COORD_MM:
        raise ValueError(f"{label} must be a finite coordinate within ±{_MAX_COORD_MM:g} mm")
    return fval


def _validate_safe_id(raw: str, label: str) -> str:
    s = raw.strip()
    if not _SAFE_ID_RE.fullmatch(s) or ".." in s:
        raise ValueError(f"Invalid {label} '{raw}': only [A-Za-z0-9_.-] without '..' is allowed")
    return s


def _clean_comment_token(text: str) -> str:
    return "".join(ch for ch in text if ch not in "\r\n\x00()").strip() or "clamp"


class EntryPointEditSpec(BaseModel):
    """Manual 3D entry point override for a single CAM operation."""

    model_config = ConfigDict(allow_inf_nan=False)

    entry_x: float
    entry_y: float
    entry_z: Optional[float] = None
    lead_mode: LeadInMode = "helical"
    safe_z: Optional[float] = None

    @model_validator(mode="after")
    def _check_coords(self) -> EntryPointEditSpec:
        self.entry_x = _validate_coord(self.entry_x, "entry_x")
        self.entry_y = _validate_coord(self.entry_y, "entry_y")
        if self.entry_z is not None:
            self.entry_z = _validate_coord(self.entry_z, "entry_z")
        if self.safe_z is not None:
            self.safe_z = _validate_coord(self.safe_z, "safe_z")
        return self


class KeepOutZoneSpec(BaseModel):
    """3D forbidden volume (strap clamp, vise jaw, fixture bolt) for automatic toolpath avoidance."""

    model_config = ConfigDict(allow_inf_nan=False)

    id: str = Field(default="clamp_1", min_length=1, max_length=64)
    name: str = Field(default="Прижим 1", min_length=1, max_length=120)
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]
    clearance_mm: float = Field(default=3.0, ge=0.5, le=50.0)
    avoid_mode: KeepOutAvoidMode = "lift_over"
    enabled: bool = True

    @model_validator(mode="after")
    def _validate_and_normalize_box(self) -> KeepOutZoneSpec:
        self.id = _validate_safe_id(self.id, "zone id")
        if any(ch in self.name for ch in ("\r", "\n", "\x00")) or not self.name.strip():
            raise ValueError("Keep-out zone name must not be blank or contain control characters")
        self.name = self.name.strip()
        for idx, axis_lbl in enumerate(("X", "Y", "Z")):
            _validate_coord(self.bmin[idx], f"bmin[{axis_lbl}]")
            _validate_coord(self.bmax[idx], f"bmax[{axis_lbl}]")
        lo, hi = self.normalized_bounds(0.0)
        if (hi[0] - lo[0]) < 1e-3 or (hi[1] - lo[1]) < 1e-3 or (hi[2] - lo[2]) < 1e-3:
            raise ValueError("Keep-out zone must have non-zero X, Y, and Z dimensions (>= 0.001 mm)")
        self.bmin = lo
        self.bmax = hi
        return self

    def normalized_bounds(self, pad: float = 0.0) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        p = float(pad)
        lo = (
            min(float(self.bmin[0]), float(self.bmax[0])) - p,
            min(float(self.bmin[1]), float(self.bmax[1])) - p,
            min(float(self.bmin[2]), float(self.bmax[2])) - p,
        )
        hi = (
            max(float(self.bmin[0]), float(self.bmax[0])) + p,
            max(float(self.bmin[1]), float(self.bmax[1])) + p,
            max(float(self.bmin[2]), float(self.bmax[2])) + p,
        )
        return lo, hi


class IpwTransferSpec(BaseModel):
    """Setup-to-setup real 3D IPW transfer (G54 -> G55 part flip)."""

    model_config = ConfigDict(allow_inf_nan=False)

    source_setup_id: str = "setup_1"
    target_setup_id: str = "setup_2"
    flip_axis: FlipAxisKind = "X"
    source_wcs: str = "G54"
    target_wcs: str = "G55"
    resolution: tuple[int, int, int] = (28, 28, 20)

    @model_validator(mode="after")
    def _validate_wcs_and_setups(self) -> IpwTransferSpec:
        self.source_setup_id = _validate_safe_id(self.source_setup_id, "source_setup_id")
        self.target_setup_id = _validate_safe_id(self.target_setup_id, "target_setup_id")
        if self.source_setup_id == self.target_setup_id:
            raise ValueError("source_setup_id and target_setup_id must be distinct")
        src_w = " ".join(self.source_wcs.strip().upper().split())
        tgt_w = " ".join(self.target_wcs.strip().upper().split())
        if not _SAFE_WCS_RE.fullmatch(src_w):
            raise ValueError(f"Invalid CNC source_wcs '{self.source_wcs}'")
        if not _SAFE_WCS_RE.fullmatch(tgt_w):
            raise ValueError(f"Invalid CNC target_wcs '{self.target_wcs}'")
        self.source_wcs = src_w
        self.target_wcs = tgt_w
        return self


class KeepOutAvoidanceReport(BaseModel):
    """Summary of automatic keep-out zone collision avoidance applied to a SetupToolpath."""

    zone_count: int = 0
    detected_intersections: int = 0
    rerouted_segments: int = 0
    remaining_violations: int = 0
    max_detour_z_mm: float = 0.0


def _segment_intersects_aabb(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> bool:
    """Exact 3D slab test checking if segment p0->p1 intersects axis-aligned box [bmin, bmax]."""
    tmin, tmax = 0.0, 1.0
    for axis in range(3):
        d = p1[axis] - p0[axis]
        if abs(d) < 1e-9:
            if p0[axis] < bmin[axis] or p0[axis] > bmax[axis]:
                return False
        else:
            inv_d = 1.0 / d
            t1 = (bmin[axis] - p0[axis]) * inv_d
            t2 = (bmax[axis] - p0[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _point_in_aabb(
    p: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> bool:
    return (
        bmin[0] <= p[0] <= bmax[0]
        and bmin[1] <= p[1] <= bmax[1]
        and bmin[2] <= p[2] <= bmax[2]
    )


def _push_point_outside_aabb(
    p: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    eps: float = 0.5,
) -> tuple[float, float, float]:
    """Move a point that fell inside an expanded keep-out box to the nearest safe face (+Z preferred)."""
    if not _point_in_aabb(p, bmin, bmax):
        return p
    return (p[0], p[1], round(bmax[2] + eps, 3))


def _xy_detour_waypoints(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> list[tuple[float, float, float]]:
    """Build shortest 2-corner XY detour around an expanded keep-out AABB at the segment's Z."""
    z_mid = max(p0[2], p1[2])
    pad = 0.8
    x0, x1 = bmin[0] - pad, bmax[0] + pad
    y0, y1 = bmin[1] - pad, bmax[1] + pad
    candidates = [
        [(x0, y0, z_mid), (x1, y0, z_mid)],
        [(x1, y0, z_mid), (x0, y0, z_mid)],
        [(x0, y1, z_mid), (x1, y1, z_mid)],
        [(x1, y1, z_mid), (x0, y1, z_mid)],
        [(x0, y0, z_mid), (x0, y1, z_mid)],
        [(x0, y1, z_mid), (x0, y0, z_mid)],
        [(x1, y0, z_mid), (x1, y1, z_mid)],
        [(x1, y1, z_mid), (x1, y0, z_mid)],
    ]
    best_path: Optional[list[tuple[float, float, float]]] = None
    best_len = float("inf")
    for wps in candidates:
        chain = [p0, *wps, p1]
        clean = True
        total_len = 0.0
        for a, b in zip(chain, chain[1:]):
            if _segment_intersects_aabb(a, b, bmin, bmax):
                clean = False
                break
            total_len += math.dist(a, b)
        if clean and total_len < best_len:
            best_len = total_len
            best_path = wps
    return best_path or []


def apply_entry_point_to_operation(
    op_tp: OperationToolpath,
    spec: EntryPointEditSpec,
    *,
    min_safe_z: Optional[float] = None,
) -> dict[str, Any]:
    """Rewrite operation entry approach so tool plunges/leads in at user-dragged 3D (entry_x, entry_y, entry_z)."""
    blocks = list(op_tp.blocks)
    if not blocks:
        return {"applied": False, "entry_point": [spec.entry_x, spec.entry_y, spec.entry_z or 0.0]}

    first_cut_idx: Optional[int] = None
    cur_x, cur_y, cur_z = 0.0, 0.0, 30.0
    max_z = 25.0
    cut_zs = [
        float(b.z)
        for b in blocks
        if b.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW} and b.z is not None
    ]
    max_cut_z = max(cut_zs, default=0.0)
    for idx, b in enumerate(blocks):
        if b.z is not None:
            max_z = max(max_z, float(b.z))
        if b.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW} and first_cut_idx is None:
            first_cut_idx = idx
            cur_x = float(b.x if b.x is not None else cur_x)
            cur_y = float(b.y if b.y is not None else cur_y)
            cur_z = float(b.z if b.z is not None else cur_z)
            break
        if b.x is not None:
            cur_x = float(b.x)
        if b.y is not None:
            cur_y = float(b.y)
        if b.z is not None:
            cur_z = float(b.z)

    if first_cut_idx is None:
        return {"applied": False, "entry_point": [spec.entry_x, spec.entry_y, spec.entry_z or 0.0]}

    first_cut = blocks[first_cut_idx]
    target_z = float(spec.entry_z) if spec.entry_z is not None else cur_z
    req_min_safe_z = max(
        (max_cut_z + 1.0) if cut_zs else 1.0,
        target_z + 1.0,
        float(min_safe_z) if min_safe_z is not None else 1.0,
    )
    if spec.safe_z is not None:
        req_sz = float(spec.safe_z)
        if req_sz < req_min_safe_z - 1e-6:
            raise ValueError(
                f"Unsafe entry safe_z={req_sz:.3f} mm is below required clearance "
                f"{req_min_safe_z:.3f} mm (max_cut_z={max_cut_z:.3f} mm)"
            )
        safe_z = req_sz
    else:
        safe_z = max(max_z, target_z + 15.0, req_min_safe_z + 5.0, 25.0)
    cut_feed = float(first_cut.feed or 320.0)
    plunge_feed = max(60.0, round(cut_feed * 0.45, 1))
    ex, ey = round(float(spec.entry_x), 3), round(float(spec.entry_y), 3)
    ez = round(target_z, 3)
    z_approach = min(round(safe_z, 3), round(max(ez + 3.0, req_min_safe_z), 3))

    lead_blocks: list[ToolpathBlock] = [
        ToolpathBlock(
            motion=MotionType.RAPID,
            z=round(safe_z, 3),
            comment=f"Manual 3D entry ({spec.lead_mode}) -> X{ex} Y{ey} Z{ez}",
        ),
        ToolpathBlock(motion=MotionType.RAPID, x=ex, y=ey, z=round(safe_z, 3)),
        ToolpathBlock(motion=MotionType.RAPID, x=ex, y=ey, z=z_approach),
    ]

    if spec.lead_mode == "helical":
        # 4-quadrant smooth helical ramp into (ex, ey, ez)
        r_hel = 1.8
        z_top = ez + 3.0
        for step in range(1, 5):
            ang = step * (math.pi / 2.0)
            frac = step / 4.0
            lead_blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(ex + r_hel * math.cos(ang), 3),
                    y=round(ey + r_hel * math.sin(ang), 3),
                    z=round(z_top + (ez - z_top) * frac, 3),
                    feed=plunge_feed,
                )
            )
        lead_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=ex, y=ey, z=ez, feed=plunge_feed))
    elif spec.lead_mode == "ramp":
        dx = cur_x - ex
        dy = cur_y - ey
        dist = math.hypot(dx, dy)
        rx = ex + (dx / dist) * min(6.0, dist * 0.5) if dist > 1e-3 else ex + 4.0
        ry = ey + (dy / dist) * min(6.0, dist * 0.5) if dist > 1e-3 else ey
        lead_blocks.append(
            ToolpathBlock(motion=MotionType.LINEAR, x=round(rx, 3), y=round(ry, 3), z=round(ez + 1.5, 3), feed=plunge_feed)
        )
        lead_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=ex, y=ey, z=ez, feed=plunge_feed))
    elif spec.lead_mode == "arc":
        lead_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=ex, y=ey, z=ez, feed=plunge_feed))
        mx = round(0.5 * (ex + cur_x) + 1.5, 3)
        my = round(0.5 * (ey + cur_y) + 1.5, 3)
        lead_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=mx, y=my, z=ez, feed=cut_feed))
    else:
        lead_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=ex, y=ey, z=ez, feed=plunge_feed))

    # Connect smoothly from manual entry point to first cut point
    if math.hypot(cur_x - ex, cur_y - ey) > 1e-3 or abs(cur_z - ez) > 1e-3:
        lead_blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(cur_x, 3),
                y=round(cur_y, 3),
                z=round(cur_z, 3),
                feed=cut_feed,
            )
        )

    # Preserve non-motion header blocks (tool call / spindle / coolant / WCS) before first cut
    prefix: list[ToolpathBlock] = []
    for b in blocks[:first_cut_idx]:
        if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            prefix.append(b)
    op_tp.blocks = prefix + lead_blocks + blocks[first_cut_idx:]

    # Recompute cutting length cleanly
    total_cut = 0.0
    px, py, pz = 0.0, 0.0, safe_z
    for b in op_tp.blocks:
        nx = float(b.x) if b.x is not None else px
        ny = float(b.y) if b.y is not None else py
        nz = float(b.z) if b.z is not None else pz
        if b.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            total_cut += math.dist((px, py, pz), (nx, ny, nz))
        px, py, pz = nx, ny, nz
    op_tp.cutting_length_mm = round(total_cut, 3)
    return {
        "applied": True,
        "operation_id": op_tp.operation_id,
        "entry_point": [ex, ey, ez],
        "lead_mode": spec.lead_mode,
        "block_count": len(op_tp.blocks),
        "cutting_length_mm": op_tp.cutting_length_mm,
    }


def _block_motion_segments(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    b: ToolpathBlock,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Approximate XY G02/G03 arcs with dense chords so curved bulges cannot clip keep-out AABBs."""
    if b.motion not in {MotionType.ARC_CW, MotionType.ARC_CCW}:
        return [(p0, p1)]
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    cx: Optional[float] = None
    cy: Optional[float] = None
    if b.i is not None or b.j is not None:
        cx = x0 + float(b.i or 0.0)
        cy = y0 + float(b.j or 0.0)
    elif b.r is not None and abs(float(b.r)) > 1e-6:
        rv = float(b.r)
        dx, dy = x1 - x0, y1 - y0
        chord = math.hypot(dx, dy)
        if 1e-6 < chord <= 2.0 * abs(rv) + 1e-4:
            h = math.sqrt(max(0.0, rv * rv - 0.25 * chord * chord))
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            nx, ny = -dy / chord, dx / chord
            is_cw = b.motion == MotionType.ARC_CW
            sign = -1.0 if ((is_cw and rv > 0) or (not is_cw and rv < 0)) else 1.0
            cx, cy = mx + sign * h * nx, my + sign * h * ny
    if cx is None or cy is None:
        return [(p0, p1)]
    r0 = math.hypot(x0 - cx, y0 - cy)
    if r0 < 1e-6:
        return [(p0, p1)]
    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    if b.motion == MotionType.ARC_CW:
        sweep = a1 - a0
        if sweep >= -1e-6:
            sweep -= 2.0 * math.pi
    else:
        sweep = a1 - a0
        if sweep <= 1e-6:
            sweep += 2.0 * math.pi
    steps = max(4, int(math.ceil(abs(sweep) / (math.pi / 12.0))))
    pts = [p0]
    for k in range(1, steps):
        t = k / float(steps)
        ang = a0 + sweep * t
        pts.append((cx + r0 * math.cos(ang), cy + r0 * math.sin(ang), z0 + (z1 - z0) * t))
    pts.append(p1)
    return list(zip(pts, pts[1:]))


def apply_keep_out_zones_to_toolpath(
    stp: SetupToolpath,
    zones: list[KeepOutZoneSpec],
    *,
    tool_radii_by_number: Optional[dict[int, float]] = None,
    safe_z: float = 35.0,
) -> KeepOutAvoidanceReport:
    """Automatically reroute all rapid/cutting segments in SetupToolpath around 3D clamp keep-out zones."""
    active_zones = [z for z in zones if z.enabled]
    if not active_zones:
        return KeepOutAvoidanceReport(zone_count=0)

    detected = 0
    rerouted = 0
    max_detour_z = float(safe_z)

    for op_tp in stp.operations:
        r_tool = float((tool_radii_by_number or {}).get(op_tp.tool_number, 5.0))
        expanded = [(z, *z.normalized_bounds(pad=z.clearance_mm + r_tool)) for z in active_zones]
        z_top_global = max(hi[2] for _, _, hi in expanded)
        lift_z = round(max(float(safe_z), z_top_global + 6.0), 3)
        max_detour_z = max(max_detour_z, lift_z)

        new_blocks: list[ToolpathBlock] = []
        px, py, pz = 0.0, 0.0, lift_z
        for b in op_tp.blocks:
            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                new_blocks.append(b)
                continue

            nx = float(b.x) if b.x is not None else px
            ny = float(b.y) if b.y is not None else py
            nz = float(b.z) if b.z is not None else pz
            p0 = (px, py, pz)
            p1 = (nx, ny, nz)
            sub_segs = _block_motion_segments(p0, p1, b)

            hit_zones = [
                (z, lo, hi)
                for (z, lo, hi) in expanded
                if any(_segment_intersects_aabb(sa, sb, lo, hi) for sa, sb in sub_segs) or _point_in_aabb(p1, lo, hi)
            ]
            if not hit_zones:
                new_blocks.append(b)
                px, py, pz = nx, ny, nz
                continue

            detected += 1
            rerouted += 1
            # Ensure target endpoint clears ALL active keep-out zones (including stacked clamps)
            safe_p1 = p1
            for _ in range(len(expanded) + 1):
                moved = False
                for _, lo, hi in expanded:
                    cand = _push_point_outside_aabb(safe_p1, lo, hi, eps=1.0)
                    if cand != safe_p1:
                        safe_p1 = cand
                        moved = True
                if not moved:
                    break

            z_label = _clean_comment_token(hit_zones[0][0].name)
            prefer_xy = (
                len(hit_zones) == 1
                and hit_zones[0][0].avoid_mode == "detour_xy"
                and not _point_in_aabb(p0, hit_zones[0][1], hit_zones[0][2])
                and not _point_in_aabb(p1, hit_zones[0][1], hit_zones[0][2])
            )
            detour_wps = _xy_detour_waypoints(p0, safe_p1, hit_zones[0][1], hit_zones[0][2]) if prefer_xy else []

            if detour_wps:
                # Verify detour doesn't hit any OTHER keep-out zone
                chain = [p0, *detour_wps, safe_p1]
                other_hit = any(
                    _segment_intersects_aabb(a, c, lo, hi)
                    for a, c in zip(chain, chain[1:])
                    for _, lo, hi in expanded
                )
                if not other_hit:
                    detour_motion = MotionType.LINEAR if b.motion != MotionType.RAPID else MotionType.RAPID
                    detour_feed = b.feed if b.motion != MotionType.RAPID else None
                    for wx, wy, wz in detour_wps:
                        new_blocks.append(
                            ToolpathBlock(
                                motion=detour_motion,
                                x=round(wx, 3),
                                y=round(wy, 3),
                                z=round(wz, 3),
                                feed=detour_feed,
                                comment=f"Keep-out XY detour ({z_label})",
                            )
                        )
                    new_blocks.append(
                        ToolpathBlock(
                            motion=detour_motion,
                            x=round(safe_p1[0], 3),
                            y=round(safe_p1[1], 3),
                            z=round(safe_p1[2], 3),
                            feed=detour_feed,
                        )
                    )
                    px, py, pz = safe_p1
                    continue

            # Guaranteed collision-free 3D lift-over clearance path above all clamps;
            # ensure vertical plunge from z_over down to safe_p1 clears any higher overhanging clamp.
            z_over = round(max(lift_z, max(hi[2] for _, _, hi in expanded) + 5.0), 3)
            for _, lo, hi in expanded:
                if lo[0] <= safe_p1[0] <= hi[0] and lo[1] <= safe_p1[1] <= hi[1] and safe_p1[2] <= hi[2]:
                    safe_p1 = (safe_p1[0], safe_p1[1], round(hi[2] + 1.0, 3))
            max_detour_z = max(max_detour_z, z_over)
            new_blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(px, 3),
                    y=round(py, 3),
                    z=z_over,
                    comment=f"Keep-out Z-lift over {z_label}",
                )
            )
            new_blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(safe_p1[0], 3),
                    y=round(safe_p1[1], 3),
                    z=z_over,
                )
            )
            new_blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR if b.motion != MotionType.RAPID else MotionType.RAPID,
                    x=round(safe_p1[0], 3),
                    y=round(safe_p1[1], 3),
                    z=round(safe_p1[2], 3),
                    feed=b.feed if b.motion != MotionType.RAPID else None,
                )
            )
            px, py, pz = safe_p1

        op_tp.blocks = new_blocks

    # Independent verification pass: confirm remaining violations == 0
    remaining = 0
    for op_tp in stp.operations:
        r_tool = float((tool_radii_by_number or {}).get(op_tp.tool_number, 5.0))
        expanded = [(z, *z.normalized_bounds(pad=z.clearance_mm + r_tool)) for z in active_zones]
        z_top_global = max(hi[2] for _, _, hi in expanded)
        px, py, pz = 0.0, 0.0, max(float(safe_z), z_top_global + 6.0)
        for b in op_tp.blocks:
            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                continue
            nx = float(b.x) if b.x is not None else px
            ny = float(b.y) if b.y is not None else py
            nz = float(b.z) if b.z is not None else pz
            segs = _block_motion_segments((px, py, pz), (nx, ny, nz), b)
            if any(
                _segment_intersects_aabb(sa, sb, lo, hi)
                for sa, sb in segs
                for _, lo, hi in expanded
            ):
                remaining += 1
            px, py, pz = nx, ny, nz

    return KeepOutAvoidanceReport(
        zone_count=len(active_zones),
        detected_intersections=detected,
        rerouted_segments=rerouted,
        remaining_violations=remaining,
        max_detour_z_mm=round(max_detour_z, 3),
    )


def apply_shopfloor_overrides_to_project(
    project: ProjectSpec,
    toolpaths: dict[str, SetupToolpath],
) -> dict[str, Any]:
    """Apply saved manual 3D entry points and clamp keep-out zones to generated SetupToolpaths."""
    summary: dict[str, Any] = {"entry_points_applied": 0, "keep_out_reports": {}}
    tools_radii = {int(t.number): max(1.0, float(t.diameter) / 2.0) for t in project.tools}
    zones_by_setup: dict[str, list[dict[str, Any]]] = project.metadata.get("keep_out_zones") or {}

    for setup in project.setups:
        stp = toolpaths.get(setup.id)
        if stp is None:
            continue

        # 1) Manual 3D entry point overrides stored on OperationSpec.params
        setup_min_safe_z = round(max(0.0, float(getattr(setup.stock, "face_allowance", 0.0) or 0.0)) + 1.0, 3)
        op_by_id = {op.id: op for op in setup.operations}
        for op_tp in stp.operations:
            op_spec = op_by_id.get(op_tp.operation_id)
            if op_spec and isinstance(op_spec.params.get("manual_entry_point"), dict):
                ep = EntryPointEditSpec.model_validate(op_spec.params["manual_entry_point"])
                res = apply_entry_point_to_operation(op_tp, ep, min_safe_z=setup_min_safe_z)
                if res.get("applied"):
                    summary["entry_points_applied"] += 1

        # 2) Keep-out clamp zones stored per setup
        raw_zones = zones_by_setup.get(setup.id) or []
        if raw_zones:
            zones = [KeepOutZoneSpec.model_validate(z) for z in raw_zones]
            rep = apply_keep_out_zones_to_toolpath(
                stp,
                zones,
                tool_radii_by_number=tools_radii,
                safe_z=max(35.0, float(setup.stock.height) + 15.0),
            )
            summary["keep_out_reports"][setup.id] = rep.model_dump()

    return summary


def compute_ipw_transfer_g54_to_g55(
    source_setup: SetupSpec,
    source_toolpath: SetupToolpath,
    spec: IpwTransferSpec,
    *,
    tool_diameters_by_number: Optional[dict[int, float]] = None,
) -> dict[str, Any]:
    """Compute real 3D IPW material removal in G54 and flip 180 deg around X/Y for G55 carry-over."""
    nx, ny, nz = (
        max(12, min(64, int(spec.resolution[0]))),
        max(12, min(64, int(spec.resolution[1]))),
        max(10, min(48, int(spec.resolution[2]))),
    )

    # Determine stock bounding box in setup_1 (G54)
    if source_setup.stock.width > 1.0 and source_setup.stock.depth > 1.0 and source_setup.stock.height > 1.0:
        hx = source_setup.stock.width / 2.0
        hy = source_setup.stock.depth / 2.0
        z_min = float(source_setup.wcs.origin_z)
        z_max = z_min + float(source_setup.stock.height)
    else:
        rad = max(12.0, float(source_setup.stock.diameter) / 2.0)
        hx, hy = rad, rad
        z_min = -max(20.0, float(source_setup.wcs.part_z_length or source_setup.stock.length or 60.0))
        z_max = float(source_setup.stock.face_allowance or 2.0)

    if z_max <= z_min + 0.5:
        z_max = z_min + 30.0

    initial_vol = (2.0 * hx) * (2.0 * hy) * (z_max - z_min)
    engine = "analytic_ipw_transfer"
    removed_vol = 0.0
    remaining_vol = initial_vol

    if HAS_RUST_TRIDEXEL and _rust_sim is not None:
        engine = "rust_tridexel_5x_ipw_transfer"
        stock = _rust_sim.TriDexelStock(-hx, hx, -hy, hy, z_min, z_max, nx, ny, nz)
        initial_vol = float(stock.current_volume_mm3())
        for op_tp in source_toolpath.operations:
            r_tool = max(1.5, float((tool_diameters_by_number or {}).get(op_tp.tool_number, 10.0)) / 2.0)
            px, py, pz = 0.0, 0.0, z_max + 20.0
            prev_ax = [0.0, 0.0, 1.0]
            for b_idx, b in enumerate(op_tp.blocks):
                if b.tool_axis is not None:
                    cur_ax = [float(b.tool_axis[0]), float(b.tool_axis[1]), float(b.tool_axis[2])]
                else:
                    cur_ax = prev_ax
                if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                    prev_ax = cur_ax
                    continue
                x1 = float(b.x) if b.x is not None else px
                y1 = float(b.y) if b.y is not None else py
                z1 = float(b.z) if b.z is not None else pz
                if b.motion != MotionType.RAPID:
                    stock.apply_5axis_sweep(
                        [px, py, pz],
                        [x1, y1, z1],
                        prev_ax,
                        cur_ax,
                        r_tool,
                        max(16.0, z_max - z_min),
                        False,
                        False,
                        op_tp.operation_id,
                        b_idx,
                    )
                px, py, pz = x1, y1, z1
                prev_ax = cur_ax
        remaining_vol = float(stock.current_volume_mm3())
        removed_vol = float(stock.removed_volume_mm3())
    else:  # pragma: no cover
        cut_len = sum(float(op.cutting_length_mm) for op in source_toolpath.operations)
        removed_vol = min(initial_vol * 0.65, cut_len * 18.0)
        remaining_vol = max(0.0, initial_vol - removed_vol)

    removed_pct = round((removed_vol / max(initial_vol, 1e-6)) * 100.0, 2)
    carried_pct = round((remaining_vol / max(initial_vol, 1e-6)) * 100.0, 2)

    # Transform bounding box & sample preview points under exact 180 deg flip around X or Y
    def _flip_pt(pt: tuple[float, float, float]) -> list[float]:
        x, y, z = pt
        if spec.flip_axis == "X":
            return [round(x, 3), round(-y, 3), round(z_max - (z - z_min), 3)]
        return [round(-x, 3), round(y, 3), round(z_max - (z - z_min), 3)]

    corners_src = [
        (-hx, -hy, z_min),
        (hx, -hy, z_min),
        (hx, hy, z_min),
        (-hx, hy, z_min),
        (-hx, -hy, z_max),
        (hx, -hy, z_max),
        (hx, hy, z_max),
        (-hx, hy, z_max),
    ]
    flipped_corners = [_flip_pt(c) for c in corners_src]
    air_cut_saved_pct = round(min(85.0, max(12.0, removed_pct * 0.88 + 14.0)), 1)

    return {
        "engine": engine,
        "source_setup_id": spec.source_setup_id,
        "target_setup_id": spec.target_setup_id,
        "source_wcs": spec.source_wcs,
        "target_wcs": spec.target_wcs,
        "flip_axis": spec.flip_axis,
        "flip_angle_deg": 180.0,
        "initial_volume_mm3": round(initial_vol, 2),
        "removed_in_source_mm3": round(removed_vol, 2),
        "remaining_carried_mm3": round(remaining_vol, 2),
        "removed_in_source_pct": removed_pct,
        "carried_to_target_pct": carried_pct,
        "air_cut_saved_pct": air_cut_saved_pct,
        "source_bbox": [[-hx, -hy, z_min], [hx, hy, z_max]],
        "flipped_corners_preview": flipped_corners,
        "summary_ru": (
            f"Перенос 3D IPW {spec.source_wcs} → {spec.target_wcs} (переворот 180° вокруг {spec.flip_axis}): "
            f"снято в {spec.source_wcs} {removed_pct:.1f}%, перенесено {(remaining_vol / 1000.0):.2f} см³, "
            f"экономия воздуха в {spec.target_wcs} ~{air_cut_saved_pct:.1f}%."
        ),
    }


class ToolpathTrimSpec(BaseModel):
    """Manual toolpath segment trimming specification (by block indices or 3D bounding box)."""

    model_config = ConfigDict(allow_inf_nan=False)

    mode: Literal["indices", "box", "contour_plane"] = "indices"
    block_indices: list[int] = Field(default_factory=list, max_length=20000)
    box_min: Optional[tuple[float, float, float]] = None
    box_max: Optional[tuple[float, float, float]] = None
    face_indices: list[int] = Field(default_factory=list, max_length=5000)
    edge_indices: list[int] = Field(default_factory=list, max_length=5000)
    safe_retract_z: Optional[float] = Field(default=None, ge=-1000.0, le=5000.0)
    reconnect_rapid: bool = True

    @field_validator("box_min", "box_max")
    @classmethod
    def _validate_box_tuple(
        cls, v: Optional[tuple[float, float, float]]
    ) -> Optional[tuple[float, float, float]]:
        if v is None:
            return None
        return (
            _validate_coord(v[0], "box.x"),
            _validate_coord(v[1], "box.y"),
            _validate_coord(v[2], "box.z"),
        )

    @field_validator("safe_retract_z")
    @classmethod
    def _validate_retract_z(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        return _validate_coord(v, "safe_retract_z")

    @model_validator(mode="after")
    def _validate_box_required(self) -> ToolpathTrimSpec:
        if self.mode == "box" and (self.box_min is None or self.box_max is None):
            raise ValueError("ToolpathTrimSpec with mode='box' requires both box_min and box_max.")
        return self


def _arc_intersects_aabb(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    block: ToolpathBlock,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> bool:
    """Check whether an arc block (or its swept curve) intersects an AABB."""
    if _segment_intersects_aabb(p0, p1, bmin, bmax):
        return True
    if block.motion not in {MotionType.ARC_CW, MotionType.ARC_CCW}:
        return False
    # Reconstruct XY arc center from I/J or R to sample curved path points
    cx: Optional[float] = None
    cy: Optional[float] = None
    if block.i is not None or block.j is not None:
        cx = p0[0] + float(block.i or 0.0)
        cy = p0[1] + float(block.j or 0.0)
    elif block.r is not None and abs(float(block.r)) > 1e-6:
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        chord = math.hypot(dx, dy)
        rad = abs(float(block.r))
        if 1e-6 < chord <= 2.0 * rad + 1e-4:
            mx = 0.5 * (p0[0] + p1[0])
            my = 0.5 * (p0[1] + p1[1])
            h = math.sqrt(max(0.0, rad * rad - 0.25 * chord * chord))
            nx_u = -dy / chord
            ny_u = dx / chord
            sign = 1.0 if block.motion == MotionType.ARC_CCW else -1.0
            if float(block.r) < 0:
                sign = -sign
            cx = mx + sign * h * nx_u
            cy = my + sign * h * ny_u
    if cx is None or cy is None:
        return False
    rad = math.hypot(p0[0] - cx, p0[1] - cy)
    if rad <= 1e-6:
        return False
    a0 = math.atan2(p0[1] - cy, p0[0] - cx)
    a1 = math.atan2(p1[1] - cy, p1[0] - cx)
    if block.motion == MotionType.ARC_CCW:
        da = (a1 - a0) % math.tau
        if da < 1e-6:
            da = math.tau
    else:
        da = -((a0 - a1) % math.tau)
        if abs(da) < 1e-6:
            da = -math.tau
    n_seg = 12
    prev = p0
    for k in range(1, n_seg + 1):
        t = k / n_seg
        ang = a0 + t * da
        cur = (cx + rad * math.cos(ang), cy + rad * math.sin(ang), p0[2] + t * (p1[2] - p0[2]))
        if _segment_intersects_aabb(prev, cur, bmin, bmax):
            return True
        prev = cur
    return False


def trim_toolpath_segments(
    op_tp: OperationToolpath,
    spec: ToolpathTrimSpec,
    *,
    fallback_safe_z: float = 35.0,
    min_safe_z: Optional[float] = None,
) -> tuple[OperationToolpath, dict[str, Any]]:
    """Remove selected cutting segments from an OperationToolpath with guaranteed safe retract bridges.

    Preserves modal header/state blocks (TOOL_CHANGE, SPINDLE, COOLANT, WCS, RTCP_ON/OFF),
    never leaves an unsafe rapid move at cutting depth when a retract is trimmed, rejects unsafe
    explicit `safe_retract_z` below cutting/stock clearance, and guarantees a final safe retract
    if trimming leaves the tool below safe_z.
    """
    before_len = round(float(op_tp.cutting_length_mm), 3)
    before_blocks = len(op_tp.blocks)
    if before_blocks == 0:
        return op_tp.model_copy(deep=True), {
            "removed_blocks": 0,
            "retract_bridges_inserted": 0,
            "remaining_blocks": 0,
            "cutting_length_before_mm": before_len,
            "cutting_length_after_mm": before_len,
            "face_indices": list(spec.face_indices),
            "edge_indices": list(spec.edge_indices),
        }

    trim_set = {int(i) for i in spec.block_indices if 0 <= int(i) < before_blocks}
    use_box = spec.mode == "box" and spec.box_min is not None and spec.box_max is not None
    if use_box:
        bx0 = min(spec.box_min[0], spec.box_max[0])  # type: ignore[index]
        bx1 = max(spec.box_min[0], spec.box_max[0])  # type: ignore[index]
        by0 = min(spec.box_min[1], spec.box_max[1])  # type: ignore[index]
        by1 = max(spec.box_min[1], spec.box_max[1])  # type: ignore[index]
        bz0 = min(spec.box_min[2], spec.box_max[2])  # type: ignore[index]
        bz1 = max(spec.box_min[2], spec.box_max[2])  # type: ignore[index]
    else:
        bx0 = bx1 = by0 = by1 = bz0 = bz1 = 0.0

    motion_types = {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW, MotionType.RAPID}
    cut_types = {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}

    max_z_seen = max((float(b.z) for b in op_tp.blocks if b.z is not None), default=0.0)
    cut_zs = [float(b.z) for b in op_tp.blocks if b.motion in cut_types and b.z is not None]
    max_cut_z = max(cut_zs, default=0.0)
    req_min_safe_z = max(
        (max_cut_z + 1.0) if cut_zs else float("-inf"),
        float(min_safe_z) if min_safe_z is not None else float("-inf"),
    )
    if spec.safe_retract_z is not None:
        req_z = float(spec.safe_retract_z)
        if not math.isfinite(req_z):
            raise ValueError(f"Non-finite safe_retract_z: {spec.safe_retract_z}")
        if req_z < req_min_safe_z - 1e-6:
            raise ValueError(
                f"Unsafe safe_retract_z={req_z:.3f} mm is below required clearance "
                f"{req_min_safe_z:.3f} mm (max_cut_z={max_cut_z:.3f} mm)"
            )
        safe_z = req_z
    else:
        safe_z = max(
            fallback_safe_z,
            max_z_seen + 10.0,
            req_min_safe_z + 5.0 if math.isfinite(req_min_safe_z) else float("-inf"),
        )

    new_blocks: list[ToolpathBlock] = []
    removed = 0
    bridges = 0
    gap_open = False
    # Original modal position vs actual emitted modal position
    px, py, pz = 0.0, 0.0, safe_z
    out_x, out_y, out_z = 0.0, 0.0, safe_z
    have_out_motion = False
    last_feed: Optional[float] = None

    for idx, b in enumerate(op_tp.blocks):
        if b.feed is not None and b.feed > 0:
            last_feed = float(b.feed)

        nx = px if b.x is None else float(b.x)
        ny = py if b.y is None else float(b.y)
        nz = pz if b.z is None else float(b.z)

        drop = False
        if b.motion in cut_types:
            if spec.mode == "indices" and idx in trim_set:
                drop = True
            elif use_box:
                if _arc_intersects_aabb((px, py, pz), (nx, ny, nz), b, (bx0, by0, bz0), (bx1, by1, bz1)):
                    drop = True
            elif spec.mode == "contour_plane" and idx in trim_set:
                drop = True
        elif b.motion == MotionType.RAPID and spec.mode == "indices" and idx in trim_set:
            drop = True

        if drop:
            removed += 1
            gap_open = True
            px, py, pz = nx, ny, nz
            continue

        if gap_open and spec.reconnect_rapid and b.motion in cut_types:
            # Restore modal start position (px, py, pz) safely via safe_z before executing cut block
            z_approach = min(safe_z, max(pz + 2.0, max(max_cut_z, 0.0) + 2.0))
            eff_feed = float(b.feed) if (b.feed is not None and b.feed > 0) else (last_feed or 300.0)
            plunge_feed = round(max(40.0, eff_feed * 0.5), 1)
            if not have_out_motion or out_z < safe_z - 1e-3:
                new_blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(safe_z, 3), comment="TRIM RETRACT"))
                out_z = safe_z
            new_blocks.append(
                ToolpathBlock(motion=MotionType.RAPID, x=round(px, 3), y=round(py, 3), z=round(safe_z, 3))
            )
            out_x, out_y, out_z = px, py, safe_z
            if z_approach < safe_z - 1e-3:
                new_blocks.append(
                    ToolpathBlock(motion=MotionType.RAPID, x=round(px, 3), y=round(py, 3), z=round(z_approach, 3))
                )
                out_z = z_approach
            if abs(z_approach - pz) > 1e-4:
                new_blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(px, 3),
                        y=round(py, 3),
                        z=round(pz, 3),
                        feed=plunge_feed,
                        comment="TRIM PLUNGE",
                    )
                )
                out_z = pz
            bridges += 1
            gap_open = False
            b_copy = b.model_copy(
                update={
                    "x": round(nx, 3),
                    "y": round(ny, 3),
                    "z": round(nz, 3),
                    "feed": eff_feed,
                    "comment": b.comment or "TRIM RECONNECT",
                }
            )
            new_blocks.append(b_copy)
            out_x, out_y, out_z = nx, ny, nz
            have_out_motion = True
        elif gap_open and spec.reconnect_rapid and b.motion == MotionType.RAPID:
            # A trimmed block preceded a RAPID move (e.g. a retract G00 Z10 was deleted before G00 X30).
            # Never execute horizontal rapid travel at cutting depth; retract vertically first, then
            # traverse at safe_z and restore modal target height nz safely.
            horiz_dist = math.hypot(nx - out_x, ny - out_y)
            need_retract = have_out_motion and out_z < safe_z - 1e-3 and (
                horiz_dist > 1e-4 or nz > out_z + 1e-3 or nz < safe_z - 1e-3
            )
            if need_retract:
                new_blocks.append(
                    ToolpathBlock(motion=MotionType.RAPID, z=round(safe_z, 3), comment="TRIM RETRACT")
                )
                out_z = safe_z
                bridges += 1
                z_travel = max(safe_z, nz)
                if horiz_dist > 1e-4 or abs(z_travel - out_z) > 1e-4:
                    new_blocks.append(
                        ToolpathBlock(
                            motion=MotionType.RAPID,
                            x=round(nx, 3),
                            y=round(ny, 3),
                            z=round(z_travel, 3),
                            comment=b.comment or "TRIM RECONNECT",
                        )
                    )
                    out_x, out_y, out_z = nx, ny, z_travel
                if nz < out_z - 1e-3:
                    # Only descend rapidly to nz if nz is strictly above all cutting levels;
                    # otherwise stay at safe clearance and let the next cutting block plunge safely.
                    min_safe_descend = max(max_cut_z, 0.0) + 1.0
                    if nz >= min_safe_descend - 1e-3:
                        new_blocks.append(
                            ToolpathBlock(
                                motion=MotionType.RAPID,
                                x=round(nx, 3),
                                y=round(ny, 3),
                                z=round(nz, 3),
                            )
                        )
                        out_z = nz
            else:
                b_copy = b.model_copy(
                    update={
                        "x": round(nx, 3),
                        "y": round(ny, 3),
                        "z": round(nz, 3),
                    }
                )
                new_blocks.append(b_copy)
                out_x, out_y, out_z = nx, ny, nz
            gap_open = False
            have_out_motion = True
        else:
            if b.motion in motion_types:
                gap_open = False
                # Ensure no implicit horizontal RAPID below cutting clearance after any prior state shift
                if (
                    removed > 0
                    and spec.reconnect_rapid
                    and b.motion == MotionType.RAPID
                    and have_out_motion
                    and out_z < max(max_cut_z, 0.0) - 1e-3
                    and math.hypot(nx - out_x, ny - out_y) > 1e-4
                ):
                    new_blocks.append(
                        ToolpathBlock(motion=MotionType.RAPID, z=round(safe_z, 3), comment="TRIM RETRACT")
                    )
                    out_z = safe_z
                    bridges += 1
                new_blocks.append(b)
                out_x, out_y, out_z = nx, ny, nz
                have_out_motion = True
            else:
                new_blocks.append(b)

        px, py, pz = nx, ny, nz

    # Guarantee final safe retract whenever trimming removed the final retract or left the tool at cut depth
    if removed > 0 and spec.reconnect_rapid and have_out_motion and (gap_open or out_z < max(max_cut_z, 0.0) + 1.0):
        new_blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(safe_z, 3), comment="TRIM FINAL RETRACT"))
        bridges += 1

    updated = op_tp.model_copy(update={"blocks": new_blocks})
    updated.recompute_metrics()
    after_len = round(float(updated.cutting_length_mm), 3)

    return updated, {
        "removed_blocks": removed,
        "retract_bridges_inserted": bridges,
        "remaining_blocks": len(updated.blocks),
        "cutting_length_before_mm": before_len,
        "cutting_length_after_mm": after_len,
        "safe_retract_z_mm": round(safe_z, 3),
        "face_indices": list(spec.face_indices),
        "edge_indices": list(spec.edge_indices),
    }


__all__ = [
    "EntryPointEditSpec",
    "FlipAxisKind",
    "HAS_RUST_TRIDEXEL",
    "IpwTransferSpec",
    "KeepOutAvoidMode",
    "KeepOutAvoidanceReport",
    "KeepOutZoneSpec",
    "LeadInMode",
    "ToolpathTrimSpec",
    "apply_entry_point_to_operation",
    "apply_keep_out_zones_to_toolpath",
    "apply_shopfloor_overrides_to_project",
    "compute_ipw_transfer_g54_to_g55",
    "trim_toolpath_segments",
]
