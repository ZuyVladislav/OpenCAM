"""High-Speed Milling (HSM) strategies: helical ramp entry, constant-engagement adaptive/trochoidal clearing,
geometric rest machining (IPW corner/narrow-zone cleanup), and G02/G03 arc fitting."""

from __future__ import annotations

import math
from typing import Optional

from shapely.geometry import MultiPolygon, Polygon

from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    OperationToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import ToolSpec, compute_cutting_conditions


def _circumcircle(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
) -> Optional[tuple[float, float, float]]:
    """Compute circle (cx, cy, r) through 3 XY points; returns None if collinear."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-8:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    return (ux, uy, r)


def fit_arcs_to_blocks(
    blocks: list[ToolpathBlock],
    arc_tolerance_mm: float = 0.015,
    min_segments: int = 3,
    max_radius: float = 500.0,
) -> list[ToolpathBlock]:
    """Compress chains of coplanar XY LINEAR segments into native G02/G03 ARC blocks within tolerance."""
    if len(blocks) < min_segments + 1:
        return blocks

    out: list[ToolpathBlock] = []
    cur_x, cur_y, cur_z = 0.0, 0.0, 0.0
    n = len(blocks)
    i = 0

    while i < n:
        b = blocks[i]
        # Non-linear or non-planar blocks pass through verbatim and update current position
        if (
            b.motion != MotionType.LINEAR
            or b.x is None
            or b.y is None
            or (b.z is not None and abs(b.z - cur_z) > 1e-4)
            or b.a is not None
            or b.b is not None
            or b.c is not None
            or b.comp_mode is not None
        ):
            out.append(b)
            if b.x is not None:
                cur_x = b.x
            if b.y is not None:
                cur_y = b.y
            if b.z is not None:
                cur_z = b.z
            i += 1
            continue

        # Collect maximal contiguous coplanar XY linear chain starting at (cur_x, cur_y)
        chain_pts: list[tuple[float, float]] = [(cur_x, cur_y)]
        chain_blocks: list[ToolpathBlock] = []
        j = i
        while j < n:
            bj = blocks[j]
            if (
                bj.motion != MotionType.LINEAR
                or bj.x is None
                or bj.y is None
                or (bj.z is not None and abs(bj.z - cur_z) > 1e-4)
                or bj.a is not None
                or bj.b is not None
                or bj.c is not None
                or bj.comp_mode is not None
                or (j > i and (bj.coolant is not None or bj.feed is not None))
            ):
                break
            chain_pts.append((bj.x, bj.y))
            chain_blocks.append(bj)
            j += 1

        if len(chain_blocks) < min_segments:
            out.extend(chain_blocks)
            cur_x, cur_y = chain_pts[-1]
            i = j
            continue

        # Greedy arc fitting along chain_pts[0..m]
        k = 0
        m = len(chain_pts) - 1
        while k < m:
            best_end = -1
            best_arc: Optional[tuple[MotionType, float, float, float]] = None

            if k + min_segments <= m:
                for end in range(k + min_segments, m + 1):
                    p_start = chain_pts[k]
                    p_mid = chain_pts[(k + end) // 2]
                    p_end = chain_pts[end]
                    circ = _circumcircle(p_start, p_mid, p_end)
                    if circ is None:
                        break
                    ux, uy, r = circ
                    if r < 0.8 or r > max_radius:
                        continue

                    # Verify chordal/radial fit for every intermediate point & consistent winding
                    ok = True
                    total_sweep = 0.0
                    sign = 0.0
                    for idx in range(k, end):
                        px, py = chain_pts[idx]
                        qx, qy = chain_pts[idx + 1]
                        if abs(math.hypot(px - ux, py - uy) - r) > arc_tolerance_mm:
                            ok = False
                            break
                        if abs(math.hypot(qx - ux, qy - uy) - r) > arc_tolerance_mm:
                            ok = False
                            break
                        # Check segment midpoint distance to circle
                        mx, my = 0.5 * (px + qx), 0.5 * (py + qy)
                        dm = abs(math.hypot(mx - ux, my - uy) - r)
                        if dm > arc_tolerance_mm * 2.5:
                            ok = False
                            break
                        a0 = math.atan2(py - uy, px - ux)
                        a1 = math.atan2(qy - uy, qx - ux)
                        da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
                        if abs(da) < 1e-6:
                            continue
                        if sign == 0.0:
                            sign = 1.0 if da > 0 else -1.0
                        elif da * sign < 0:
                            ok = False
                            break
                        total_sweep += abs(da)

                    if ok and sign != 0.0 and 0.12 <= total_sweep <= math.radians(155.0):
                        motion = MotionType.ARC_CCW if sign > 0 else MotionType.ARC_CW
                        best_end = end
                        best_arc = (motion, ux, uy, r)
                    elif best_end != -1:
                        break

            if best_end != -1 and best_arc is not None:
                motion, ux, uy, r = best_arc
                p_start = chain_pts[k]
                p_end = chain_pts[best_end]
                first_blk = chain_blocks[k]
                out.append(
                    ToolpathBlock(
                        motion=motion,
                        x=round(p_end[0], 3),
                        y=round(p_end[1], 3),
                        r=round(r, 3),
                        i=round(ux - p_start[0], 3),
                        j=round(uy - p_start[1], 3),
                        feed=first_blk.feed,
                        coolant=first_blk.coolant,
                        live_tool=first_blk.live_tool,
                    )
                )
                k = best_end
            else:
                out.append(chain_blocks[k])
                k += 1

        cur_x, cur_y = chain_pts[-1]
        i = j

    return out


def _emit_helical_ramp_entry(
    blocks: list[ToolpathBlock],
    cx: float,
    cy: float,
    helix_r: float,
    z_start: float,
    z_target: float,
    z_safe: float,
    ramp_angle_deg: float,
    ramp_feed: float,
    coolant_first: bool,
) -> tuple[float, float]:
    """Emit a safe helical ramp entry into a pocket without vertical plunging."""
    r = max(0.0, helix_r)
    sx, sy = round(cx + r, 3), round(cy, 3)

    # Always move vertically to z_safe before XY rapid
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=sx, y=sy, live_tool=True))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.RAPID,
            z=round(z_start + 1.0, 3),
            coolant=CoolantMode.FLOOD if coolant_first else None,
            live_tool=True,
        )
    )

    depth = max(0.0, z_start - z_target)
    if r < 0.35 or depth < 0.05:
        blocks.append(
            ToolpathBlock(motion=MotionType.LINEAR, z=round(z_target, 3), feed=ramp_feed, live_tool=True)
        )
        return (sx, sy)

    tan_a = max(math.tan(math.radians(max(0.5, min(15.0, ramp_angle_deg)))), 0.01)
    dz_per_turn = max(0.25, 2.0 * math.pi * r * tan_a)
    n_half_turns = max(2, int(math.ceil((depth / dz_per_turn) * 2.0)))
    dz_half = depth / n_half_turns

    cur_z = z_start
    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=round(cur_z, 3), feed=ramp_feed, live_tool=True))

    # Alternate 180-degree CCW helical arcs from (cx+r, cy) -> (cx-r, cy) -> (cx+r, cy)
    at_plus = True
    for step in range(n_half_turns):
        cur_z = z_target if step == n_half_turns - 1 else round(cur_z - dz_half, 3)
        if at_plus:
            nx, ny = round(cx - r, 3), round(cy, 3)
            iv, jv = round(-r, 3), 0.0
        else:
            nx, ny = round(cx + r, 3), round(cy, 3)
            iv, jv = round(r, 3), 0.0
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ARC_CCW,
                x=nx,
                y=ny,
                z=round(cur_z, 3),
                r=round(r, 3),
                i=iv,
                j=jv,
                feed=ramp_feed if step == 0 else None,
                live_tool=True,
            )
        )
        at_plus = not at_plus

    # Flat clean-up semicircle at bottom Z
    if not at_plus:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ARC_CCW,
                x=sx,
                y=sy,
                r=round(r, 3),
                i=round(r, 3),
                j=0.0,
                live_tool=True,
            )
        )
    return (sx, sy)


def _extract_polygons(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0.1 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 0.1]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and g.area > 0.1]


def _smooth_corner_ring(
    coords: list[tuple[float, float]],
    corner_fillet_r: float = 1.5,
) -> list[tuple[float, float]]:
    """Insert smooth corner-rounding arcs at sharp polygon vertices to limit HSM cutter engagement spikes."""
    pts = list(coords)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-4:
        pts = pts[:-1]
    n = len(pts)
    if n < 3 or corner_fillet_r < 0.2:
        return pts + ([pts[0]] if pts else [])

    out: list[tuple[float, float]] = []
    for idx in range(n):
        p_prev = pts[(idx - 1) % n]
        p_cur = pts[idx]
        p_next = pts[(idx + 1) % n]

        v1 = (p_prev[0] - p_cur[0], p_prev[1] - p_cur[1])
        v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        u1 = (v1[0] / l1, v1[1] / l1)
        u2 = (v2[0] / l2, v2[1] / l2)
        cos_ang = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))
        ang = math.acos(cos_ang)

        # Round sharp corners (< 150 deg) with a 5-point quadratic Bezier/fillet arc
        if ang < math.radians(150.0) and ang > math.radians(15.0):
            trim = min(corner_fillet_r, l1 * 0.32, l2 * 0.32)
            a = (p_cur[0] + u1[0] * trim, p_cur[1] + u1[1] * trim)
            b = (p_cur[0] + u2[0] * trim, p_cur[1] + u2[1] * trim)
            for s in range(5):
                t = s / 4.0
                omt = 1.0 - t
                qx = omt * omt * a[0] + 2.0 * omt * t * p_cur[0] + t * t * b[0]
                qy = omt * omt * a[1] + 2.0 * omt * t * p_cur[1] + t * t * b[1]
                out.append((round(qx, 3), round(qy, 3)))
        else:
            out.append((round(p_cur[0], 3), round(p_cur[1], 3)))

    if out:
        out.append(out[0])
    return out


def generate_hsm_adaptive_pocket_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Constant-engagement HSM adaptive/trochoidal pocket clearing with helical ramp entry & arc fitting."""
    params = op.params
    boundary = [(float(p[0]), float(p[1])) for p in params.get("boundary", [(-25, -18), (25, -18), (25, 18), (-25, 18)])]
    islands = [[(float(p[0]), float(p[1])) for p in isl] for isl in params.get("islands", [])]
    z_top = float(params.get("z_top", setup.stock.height))
    z_bottom = float(params.get("z_bottom", z_top - 8.0))
    z_safe = float(params.get("z_safe", z_top + 12.0))
    z_step = float(params.get("z_step", min(tool.diameter * 1.25, max(2.0, abs(z_top - z_bottom)))))
    stock_to_leave = float(params.get("stock_to_leave", 0.2))
    max_engagement_deg = float(params.get("max_engagement_deg", 45.0))
    ramp_angle_deg = float(params.get("ramp_angle_deg", 3.0))
    fit_arcs = bool(params.get("fit_arcs", True))
    smoothing_tol = float(params.get("smoothing_tolerance", 0.02))

    tool_r = tool.diameter / 2.0
    # Radial stepover ae derived from constant engagement angle: ae = R * (1 - cos(theta))
    ae_from_angle = tool_r * (1.0 - math.cos(math.radians(max(12.0, min(90.0, max_engagement_deg)))))
    ae = float(params.get("stepover", max(0.5, round(ae_from_angle, 3))))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    ramp_feed = round(cond.feed_per_min * 0.55, 1)
    cut_feed = round(cond.feed_per_min * 1.25, 1)  # HSM lighter radial load allows higher feed

    pocket_poly = Polygon(boundary, islands)
    if not pocket_poly.is_valid:
        pocket_poly = pocket_poly.buffer(0.0)
    machinable = pocket_poly.buffer(-(tool_r + stock_to_leave), join_style=2)
    outer_polys = _extract_polygons(machinable)

    # Build concentric inward-to-outward offset loops for climb HSM clearing
    rings_by_island: list[tuple[Polygon, list[list[tuple[float, float]]]]] = []
    for base_poly in outer_polys:
        levels: list[list[tuple[float, float]]] = []
        cur_geom = base_poly
        depth_iter = 0
        while not cur_geom.is_empty and depth_iter < 60:
            polys = _extract_polygons(cur_geom)
            if not polys:
                break
            for p in polys:
                # Ensure CCW exterior for climb milling inside pocket
                ring = list(p.exterior.coords)
                if Polygon(ring).exterior.is_ccw is False:
                    ring.reverse()
                levels.append(_smooth_corner_ring(ring, corner_fillet_r=max(1.0, tool_r * 0.45)))
            cur_geom = cur_geom.buffer(-ae, join_style=1)
            depth_iter += 1
        # Reverse so machining expands from inner helical entry outward with constant ae!
        levels.reverse()
        if levels:
            rings_by_island.append((base_poly, levels))

    # Compute Z levels
    z_levels: list[float] = []
    cz = z_top
    while cz - z_step > z_bottom + 1e-4:
        cz = round(cz - z_step, 3)
        z_levels.append(cz)
    z_levels.append(round(z_bottom, 3))

    blocks: list[ToolpathBlock] = [ToolpathBlock(motion=MotionType.COMMENT, comment=op.name)]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.RPM,
            spindle_speed=float(cond.rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SMOOTHING_ON,
            smoothing_tolerance=smoothing_tol,
            smoothing_mode="rough",
        )
    )

    first_cut = True
    prev_z = z_top
    for zl in z_levels:
        for base_poly, levels in rings_by_island:
            inner = levels[0]
            # Helical entry centered at the innermost ring centroid with full clearance inside base_poly
            in_poly = Polygon(inner)
            c = in_poly.representative_point()
            clearance = float(base_poly.boundary.distance(c))
            helix_r = min(tool_r * 0.65, max(0.0, clearance - 0.4))

            _emit_helical_ramp_entry(
                blocks,
                cx=float(c.x),
                cy=float(c.y),
                helix_r=helix_r,
                z_start=prev_z,
                z_target=zl,
                z_safe=z_safe,
                ramp_angle_deg=ramp_angle_deg,
                ramp_feed=ramp_feed,
                coolant_first=first_cut,
            )
            first_cut = False

            for ring_idx, ring in enumerate(levels):
                if len(ring) < 2:
                    continue
                p0 = ring[0]
                if ring_idx == 0:
                    blocks.append(
                        ToolpathBlock(motion=MotionType.LINEAR, x=p0[0], y=p0[1], feed=cut_feed, live_tool=True)
                    )
                else:
                    # Smooth micro-lift transition to next outward HSM contour
                    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=round(zl + 0.3, 3), live_tool=True))
                    blocks.append(
                        ToolpathBlock(motion=MotionType.LINEAR, x=p0[0], y=p0[1], feed=round(cut_feed * 1.4, 1), live_tool=True)
                    )
                    blocks.append(
                        ToolpathBlock(motion=MotionType.LINEAR, z=round(zl, 3), feed=cut_feed, live_tool=True)
                    )

                for px, py in ring[1:]:
                    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=px, y=py, live_tool=True))

            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
        prev_z = zl

    blocks.append(ToolpathBlock(motion=MotionType.SMOOTHING_OFF))
    if fit_arcs:
        blocks = fit_arcs_to_blocks(blocks, arc_tolerance_mm=max(0.008, smoothing_tol))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def compute_rest_machining_regions(
    boundary: list[tuple[float, float]],
    prev_tool_diameter: float,
    cur_tool_diameter: float,
    islands: Optional[list[list[tuple[float, float]]]] = None,
    overlap_mm: float = 0.5,
) -> list[Polygon]:
    """Compute exact geometric Rest Machining regions left uncut by a larger previous cutter (Minkowski opening)."""
    pocket = Polygon(boundary, islands or [])
    if not pocket.is_valid:
        pocket = pocket.buffer(0.0)
    prev_r = prev_tool_diameter / 2.0
    cur_r = cur_tool_diameter / 2.0
    if prev_r <= cur_r + 0.1:
        return []

    # Morphological opening by prev_r = exact area reachable by the previous larger cutter
    prev_centers = pocket.buffer(-prev_r, join_style=1)
    prev_cleared = prev_centers.buffer(prev_r, join_style=1) if not prev_centers.is_empty else Polygon()
    uncut_stock = pocket.difference(prev_cleared)
    if uncut_stock.is_empty:
        return []

    # Tool-center zones that actually engage the uncut corners/narrow passages (with small overlap)
    cur_allowed = pocket.buffer(-cur_r, join_style=2)
    rest_center_zones = uncut_stock.buffer(cur_r + overlap_mm, join_style=1).intersection(cur_allowed)
    return _extract_polygons(rest_center_zones)


def generate_rest_machining_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Rest machining of uncut corners and narrow channels left behind by a larger roughing cutter."""
    params = op.params
    boundary = [(float(p[0]), float(p[1])) for p in params.get("boundary", [(-25, -18), (25, -18), (25, 18), (-25, 18)])]
    islands = [[(float(p[0]), float(p[1])) for p in isl] for isl in params.get("islands", [])]
    prev_d = float(params.get("prev_tool_diameter", max(tool.diameter * 2.0, 14.0)))
    z_top = float(params.get("z_top", setup.stock.height))
    z_bottom = float(params.get("z_bottom", z_top - 8.0))
    z_step = float(params.get("z_step", min(tool.diameter * 0.8, 3.0)))
    z_safe = float(params.get("z_safe", z_top + 12.0))
    overlap = float(params.get("overlap_mm", 0.6))
    fit_arcs = bool(params.get("fit_arcs", True))
    smoothing_tol = float(params.get("smoothing_tolerance", 0.01))

    rest_zones = compute_rest_machining_regions(
        boundary=boundary,
        prev_tool_diameter=prev_d,
        cur_tool_diameter=tool.diameter,
        islands=islands,
        overlap_mm=overlap,
    )

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    z_levels: list[float] = []
    cz = z_top
    while cz - z_step > z_bottom + 1e-4:
        cz = round(cz - z_step, 3)
        z_levels.append(cz)
    z_levels.append(round(z_bottom, 3))

    blocks: list[ToolpathBlock] = [ToolpathBlock(motion=MotionType.COMMENT, comment=op.name)]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.RPM,
            spindle_speed=float(cond.rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SMOOTHING_ON,
            smoothing_tolerance=smoothing_tol,
            smoothing_mode="finish",
        )
    )

    ae = max(0.4, tool.diameter * 0.35)
    first_cut = True
    for zone in rest_zones:
        # Build 1..N inward passes strictly inside this rest corner zone
        zone_rings: list[list[tuple[float, float]]] = []
        g = zone
        for _ in range(12):
            ps = _extract_polygons(g)
            if not ps:
                break
            for p in ps:
                ring = [(round(x, 3), round(y, 3)) for x, y in p.exterior.coords]
                if len(ring) >= 3:
                    zone_rings.append(ring)
            g = g.buffer(-ae, join_style=1)
        zone_rings.reverse()
        if not zone_rings:
            continue

        for zl in z_levels:
            p0 = zone_rings[0][0]
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=round(zl, 3),
                    feed=cond.plunge_feed_per_min,
                    coolant=CoolantMode.FLOOD if first_cut else None,
                    live_tool=True,
                )
            )
            first_cut = False
            for ring in zone_rings:
                for idx, (px, py) in enumerate(ring):
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=px,
                            y=py,
                            feed=cond.feed_per_min if idx == 0 else None,
                            live_tool=True,
                        )
                    )
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))

    blocks.append(ToolpathBlock(motion=MotionType.SMOOTHING_OFF))
    if fit_arcs:
        blocks = fit_arcs_to_blocks(blocks, arc_tolerance_mm=max(0.008, smoothing_tol))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp
