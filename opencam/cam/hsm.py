"""High-Speed Milling (HSM) strategies: helical ramp entry, constant-engagement adaptive/trochoidal clearing,
geometric rest machining (IPW corner/narrow-zone cleanup), and G02/G03 arc fitting."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import trimesh
from shapely.geometry import MultiPolygon, Point, Polygon

try:
    from opencamlib import ocl

    HAS_OCL = True
except Exception:  # pragma: no cover
    HAS_OCL = False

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
    # Use 90-degree quarter arcs (chord = r*sqrt(2) ~= 1.414*r << 2*r) so R-format
    # never triggers chord > 2*R rounding errors on fractional helix centers.
    n_quarters = max(4, int(math.ceil((depth / dz_per_turn) * 4.0)))
    dz_quarter = depth / n_quarters

    cur_z = z_start
    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=round(cur_z, 3), feed=ramp_feed, live_tool=True))

    quarter_pts = (
        (round(cx, 3), round(cy + r, 3)),      # Q1: 90 deg
        (round(cx - r, 3), round(cy, 3)),      # Q2: 180 deg
        (round(cx, 3), round(cy - r, 3)),      # Q3: 270 deg
        (sx, sy),                              # Q4: 360 deg (return to start)
    )
    r_word = round(r, 3)
    px, py = sx, sy
    q_idx = 0
    for step in range(n_quarters):
        cur_z = z_target if step == n_quarters - 1 else round(cur_z - dz_quarter, 3)
        nx, ny = quarter_pts[q_idx]
        iv = round(cx - px, 3)
        jv = round(cy - py, 3)
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ARC_CCW,
                x=nx,
                y=ny,
                z=round(cur_z, 3),
                r=r_word,
                i=iv,
                j=jv,
                feed=ramp_feed if step == 0 else None,
                live_tool=True,
            )
        )
        px, py = nx, ny
        q_idx = (q_idx + 1) % 4

    # Flat clean-up quarter arcs at bottom Z until returning to (sx, sy)
    while q_idx != 0:
        nx, ny = quarter_pts[q_idx]
        iv = round(cx - px, 3)
        jv = round(cy - py, 3)
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ARC_CCW,
                x=nx,
                y=ny,
                r=r_word,
                i=iv,
                j=jv,
                live_tool=True,
            )
        )
        px, py = nx, ny
        q_idx = (q_idx + 1) % 4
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


def _carve_mesh_islands_from_pocket(
    pocket_poly: Polygon,
    mesh: Optional[trimesh.Trimesh],
    z_top: float,
    z_bottom: float,
) -> Polygon | MultiPolygon:
    """Subtract 3D CAD islands/bosses protruding above pocket floor from a 2.5D pocket polygon."""
    if mesh is None or not hasattr(mesh, "faces") or len(mesh.faces) == 0 or pocket_poly.is_empty:
        return pocket_poly
    from shapely.geometry import MultiPoint

    minx, miny, maxx, maxy = pocket_poly.bounds
    span = max(maxx - minx, maxy - miny, 1.0)
    step = max(0.7, min(1.5, span / 64.0))
    xs = np.arange(minx + 0.5 * step, maxx, step)
    ys = np.arange(miny + 0.5 * step, maxy, step)
    grid_pts: list[tuple[float, float]] = [
        (float(gx), float(gy))
        for gy in ys
        for gx in xs
        if pocket_poly.covers(Point(float(gx), float(gy)))
    ]
    if not grid_pts:
        return pocket_poly
    dummy_probe = ToolSpec(
        id="_prb",
        number=1,
        offset=1,
        name="Probe",
        category="endmill",
        diameter=0.4,
    )
    zs = _drop_cutter_guard_z(mesh, grid_pts, dummy_probe, z_bottom)
    z_island_thresh = z_bottom + max(0.6, 0.35 * max(0.0, z_top - z_bottom))
    high_pts = [pt for pt, zv in zip(grid_pts, zs) if zv > z_island_thresh]
    if not high_pts or len(high_pts) >= len(grid_pts):
        return pocket_poly
    island_mask = MultiPoint(high_pts).buffer(step * 0.85 + 0.35, join_style=1)
    carved = pocket_poly.difference(island_mask)
    return carved if not carved.is_empty else pocket_poly


def _guard_25d_linear_blocks_against_mesh(
    blocks: list[ToolpathBlock],
    mesh: Optional[trimesh.Trimesh],
    tool: ToolSpec,
    z_floor: float,
    margin_mm: float = 0.06,
) -> list[ToolpathBlock]:
    """Subdivide and clamp 2.5D cutting moves above 3D target mesh via BatchDropCutter."""
    if mesh is None or not hasattr(mesh, "faces") or len(mesh.faces) == 0 or not blocks:
        return blocks
    guard_tool = tool.model_copy(update={"diameter": float(tool.diameter) + 2.0 * max(0.05, margin_mm)})
    dense: list[ToolpathBlock] = []
    cx, cy, cz = 0.0, 0.0, 50.0
    have_xy = False
    for b in blocks:
        nx = cx if b.x is None else float(b.x)
        ny = cy if b.y is None else float(b.y)
        nz = cz if b.z is None else float(b.z)
        if b.motion == MotionType.LINEAR and have_xy:
            d_xy = math.hypot(nx - cx, ny - cy)
            lin_step = max(0.25, min(0.6, guard_tool.diameter * 0.06))
            if d_xy > lin_step:
                n_s = min(512, int(math.ceil(d_xy / lin_step)))
                for k_s in range(1, n_s):
                    t_s = k_s / n_s
                    dense.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(cx + t_s * (nx - cx), 3),
                            y=round(cy + t_s * (ny - cy), 3),
                            z=round(cz + t_s * (nz - cz), 3),
                            feed=b.feed if k_s == 1 else None,
                            coolant=b.coolant if k_s == 1 else None,
                            live_tool=b.live_tool,
                        )
                    )
                dense.append(
                    b.model_copy(
                        update={
                            "x": round(nx, 3),
                            "y": round(ny, 3),
                            "z": round(nz, 3),
                            "feed": None,
                            "coolant": None,
                        }
                    )
                )
            else:
                dense.append(b.model_copy(update={"x": round(nx, 3), "y": round(ny, 3), "z": round(nz, 3)}))
        elif b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW} and have_xy and (
            b.i is not None or b.j is not None or b.r is not None
        ):
            # Adaptive chordal arc sampling (<= 0.8 mm & <= 2 deg) so narrow bosses on G02/G03 arcs are never skipped
            acx: Optional[float] = None
            acy: Optional[float] = None
            arad = 0.0
            if b.i is not None or b.j is not None:
                acx = cx + float(b.i or 0.0)
                acy = cy + float(b.j or 0.0)
                arad = math.hypot(cx - acx, cy - acy)
            elif b.r is not None and abs(float(b.r)) > 1e-6:
                r_s = float(b.r)
                arad = abs(r_s)
                dx_a, dy_a = nx - cx, ny - cy
                ch_a = math.hypot(dx_a, dy_a)
                if ch_a > 1e-6 and ch_a <= 2.0 * arad + 1e-4:
                    h_a = math.sqrt(max(0.0, arad * arad - (0.5 * ch_a) ** 2))
                    mx_a, my_a = 0.5 * (cx + nx), 0.5 * (cy + ny)
                    ux_a, uy_a = -dy_a / ch_a, dx_a / ch_a
                    choose_left = (b.motion == MotionType.ARC_CCW) if r_s > 0.0 else (b.motion == MotionType.ARC_CW)
                    sgn = 1.0 if choose_left else -1.0
                    acx = mx_a + sgn * h_a * ux_a
                    acy = my_a + sgn * h_a * uy_a
            if acx is not None and acy is not None and arad > 1e-4:
                a0 = math.atan2(cy - acy, cx - acx)
                a1 = math.atan2(ny - acy, nx - acx)
                if b.motion == MotionType.ARC_CCW:
                    da = (a1 - a0) % math.tau
                    if da < 1e-5:
                        da = math.tau
                else:
                    da = -((a0 - a1) % math.tau)
                    if abs(da) < 1e-5:
                        da = -math.tau
                arc_step = max(0.20, min(0.5, guard_tool.diameter * 0.05))
                n_arc = max(
                    36,
                    int(math.ceil(abs(da) * arad / arc_step)),
                    int(math.ceil(math.degrees(abs(da)) / 1.5)),
                )
                n_arc = min(n_arc, 1080)
                arc_ring = [
                    (
                        acx + arad * math.cos(a0 + da * (k_a / n_arc)),
                        acy + arad * math.sin(a0 + da * (k_a / n_arc)),
                    )
                    for k_a in range(n_arc + 1)
                ]
                arc_cl = max(_drop_cutter_guard_z(mesh, arc_ring, guard_tool, z_floor)) + 0.04
                if min(cz, nz) < arc_cl:
                    safe_az = round(max(cz, nz, arc_cl), 3)
                    if cz < safe_az - 1e-4:
                        dense.append(
                            ToolpathBlock(
                                motion=MotionType.LINEAR,
                                x=round(cx, 3),
                                y=round(cy, 3),
                                z=safe_az,
                                feed=b.feed,
                                coolant=b.coolant,
                                live_tool=b.live_tool,
                            )
                        )
                    for k_a in range(1, n_arc + 1):
                        ax_k, ay_k = arc_ring[k_a]
                        dense.append(
                            ToolpathBlock(
                                motion=MotionType.LINEAR,
                                x=round(nx if k_a == n_arc else ax_k, 3),
                                y=round(ny if k_a == n_arc else ay_k, 3),
                                z=safe_az,
                                feed=b.feed if (k_a == 1 and cz >= safe_az - 1e-4) else None,
                                coolant=b.coolant if (k_a == 1 and cz >= safe_az - 1e-4) else None,
                                live_tool=b.live_tool,
                            )
                        )
                    nz = safe_az
                else:
                    dense.append(b.model_copy(update={"z": round(nz, 3)}))
            else:
                dense.append(b.model_copy(update={"z": round(nz, 3)}))
        else:
            dense.append(b)
        if b.x is not None or b.y is not None:
            have_xy = True
        cx, cy, cz = nx, ny, nz

    query_xy: list[tuple[float, float]] = []
    query_idx: list[int] = []
    cx, cy, cz = 0.0, 0.0, 50.0
    for i, b in enumerate(dense):
        cx = cx if b.x is None else float(b.x)
        cy = cy if b.y is None else float(b.y)
        cz = cz if b.z is None else float(b.z)
        if b.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            query_xy.append((cx, cy))
            query_idx.append(i)
    if not query_xy:
        return dense
    cl_zs = _drop_cutter_guard_z(mesh, query_xy, guard_tool, z_floor)
    raised_flags = [False] * len(dense)
    for b_i, cl_z in zip(query_idx, cl_zs):
        blk = dense[b_i]
        cur_bz = blk.z
        min_safe = round(float(cl_z) + 0.04, 3)
        if cur_bz is not None and cur_bz < min_safe:
            dense[b_i] = blk.model_copy(update={"z": min_safe})
            raised_flags[b_i] = True

    # Convert diagonal obstacle climb/descent ramps into step-safe L-moves so cutter flank cannot clip island rims
    safe_out: list[ToolpathBlock] = []
    px, py, pz = 0.0, 0.0, 50.0
    prev_have_xy = False
    prev_raised = False
    for idx, blk in enumerate(dense):
        nx = px if blk.x is None else float(blk.x)
        ny = py if blk.y is None else float(blk.y)
        nz = pz if blk.z is None else float(blk.z)
        cur_raised = raised_flags[idx]
        if blk.motion == MotionType.LINEAR and prev_have_xy and math.hypot(nx - px, ny - py) > 1e-4:
            if cur_raised and nz > pz + 0.25:
                safe_out.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(px, 3),
                        y=round(py, 3),
                        z=round(nz, 3),
                        feed=blk.feed,
                        coolant=blk.coolant,
                        live_tool=blk.live_tool,
                    )
                )
                safe_out.append(blk.model_copy(update={"feed": None, "coolant": None}))
            elif prev_raised and pz > nz + 0.25:
                safe_out.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(nx, 3),
                        y=round(ny, 3),
                        z=round(pz, 3),
                        feed=blk.feed,
                        coolant=blk.coolant,
                        live_tool=blk.live_tool,
                    )
                )
                safe_out.append(blk.model_copy(update={"feed": None, "coolant": None}))
            else:
                safe_out.append(blk)
        else:
            safe_out.append(blk)
        if blk.x is not None or blk.y is not None:
            prev_have_xy = True
        px, py, pz = nx, ny, nz
        prev_raised = cur_raised if blk.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW} else False
    return safe_out


def generate_hsm_adaptive_pocket_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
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
    carved_pocket = _carve_mesh_islands_from_pocket(pocket_poly, mesh, z_top, z_bottom)
    machinable = carved_pocket.buffer(-(tool_r + stock_to_leave), join_style=2)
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

    if mesh is not None:
        blocks = _guard_25d_linear_blocks_against_mesh(
            blocks, mesh, tool, z_bottom, margin_mm=max(0.04, stock_to_leave * 0.5)
        )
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
    mesh: Optional[trimesh.Trimesh] = None,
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

    if mesh is not None:
        blocks = _guard_25d_linear_blocks_against_mesh(blocks, mesh, tool, z_bottom, margin_mm=0.05)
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


def generate_plunge_roughing_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Adaptive vertical Plunge Roughing for deep pockets (axial cutting load for high L/D > 4 overhangs)."""
    params = op.params
    boundary = [(float(p[0]), float(p[1])) for p in params.get("boundary", [(-25, -18), (25, -18), (25, 18), (-25, 18)])]
    islands = [[(float(p[0]), float(p[1])) for p in isl] for isl in params.get("islands", [])]
    z_top = float(params.get("z_top", setup.stock.height))
    z_bottom = float(params.get("z_bottom", z_top - 24.0))
    z_safe = float(params.get("z_safe", z_top + 12.0))
    stock_to_leave = float(params.get("stock_to_leave", 0.3))
    tool_r = max(tool.diameter / 2.0, 0.5)
    stepover = float(params.get("stepover", round(tool.diameter * 0.55, 3)))
    stepover = max(0.5, min(tool.diameter * 0.85, stepover))
    step_in_row = float(params.get("step_in_row", stepover))
    step_in_row = max(0.5, min(tool.diameter * 0.85, step_in_row))
    retract_shift = max(0.0, min(tool_r * 0.4, float(params.get("retract_shift_mm", 0.5))))
    stock_top_z = float(setup.wcs.origin_z) + float(setup.stock.height or 0.0)
    raw_z_retract = float(params.get("z_retract_clearance", z_top + 2.0))
    if mesh is not None and raw_z_retract < stock_top_z + 1.5:
        raw_z_retract = stock_top_z + 2.0
    z_retract = round(raw_z_retract, 3)

    pocket_depth = max(0.5, abs(z_top - z_bottom))
    effective_len = max(float(tool.overall_length), pocket_depth + 8.0)
    ld_ratio = effective_len / max(tool.diameter, 0.5)
    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    # Reduce axial plunge feed when overhang L/D > 4 to prevent chatter/buckling
    plunge_factor = 0.78 if ld_ratio > 4.0 else 0.95
    plunge_feed = round(max(40.0, cond.plunge_feed_per_min * plunge_factor), 1)

    pocket_poly = Polygon(boundary, islands)
    if not pocket_poly.is_valid:
        pocket_poly = pocket_poly.buffer(0.0)
    carved_pocket = _carve_mesh_islands_from_pocket(pocket_poly, mesh, z_top, z_bottom)
    machinable = carved_pocket.buffer(-(tool_r + stock_to_leave), join_style=2)
    polys = _extract_polygons(machinable)

    warnings: list[str] = []
    if ld_ratio > 4.0:
        warnings.append(
            f"High overhang L/D={ld_ratio:.1f} (>4.0): axial plunge roughing selected with derated plunge feed {plunge_feed} mm/min."
        )
    if not polys:
        warnings.append("Plunge roughing pocket is narrower than tool diameter + stock_to_leave; no plunge points generated.")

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

    first_cut = True
    for poly in polys:
        minx, miny, maxx, maxy = poly.bounds
        # Build serpentine interior plunge grid + perimeter cleanup points
        pts: list[tuple[float, float]] = []
        y_cur = miny
        row_idx = 0
        while y_cur <= maxy + 1e-4:
            row_pts: list[tuple[float, float]] = []
            x_cur = minx
            while x_cur <= maxx + 1e-4:
                if poly.covers(Point(x_cur, y_cur)):
                    row_pts.append((round(x_cur, 3), round(y_cur, 3)))
                x_cur += step_in_row
            if row_idx % 2 == 1:
                row_pts.reverse()
            pts.extend(row_pts)
            y_cur += stepover
            row_idx += 1

        # Add evenly spaced boundary plunges along exterior so pocket walls have minimal cusps
        ext_line = poly.exterior
        ext_len = float(ext_line.length)
        if ext_len > 1e-3:
            n_ext = max(4, int(math.ceil(ext_len / stepover)))
            for k in range(n_ext):
                p = ext_line.interpolate((k / n_ext) * ext_len)
                cand = (round(float(p.x), 3), round(float(p.y), 3))
                if not pts or min(math.hypot(cand[0] - q[0], cand[1] - q[1]) for q in pts) > stepover * 0.45:
                    pts.append(cand)

        if not pts:
            rp = poly.representative_point()
            pts.append((round(float(rp.x), 3), round(float(rp.y), 3)))

        plunge_z_targets: Optional[list[float]] = None
        if mesh is not None and hasattr(mesh, "faces") and len(mesh.faces) > 0:
            p_guard_tool = tool.model_copy(
                update={"diameter": float(tool.diameter) + 2.0 * max(0.06, stock_to_leave * 0.5 + retract_shift)}
            )
            cl_p = _drop_cutter_guard_z(mesh, pts, p_guard_tool, z_bottom)
            plunge_z_targets = [round(max(z_bottom, float(zv) + 0.05), 3) for zv in cl_p]

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
        prev_pt: Optional[tuple[float, float]] = None
        emitted_in_poly = 0
        for idx, (px, py) in enumerate(pts):
            z_tgt_i = plunge_z_targets[idx] if plunge_z_targets is not None else round(z_bottom, 3)
            if plunge_z_targets is not None and z_tgt_i >= z_top - 0.05:
                continue
            if emitted_in_poly == 0:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=px, y=py, live_tool=True))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        z=z_retract,
                        coolant=CoolantMode.FLOOD if first_cut else None,
                        live_tool=True,
                    )
                )
            else:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=px, y=py, live_tool=True))
            emitted_in_poly += 1
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=px,
                    y=py,
                    z=z_tgt_i,
                    feed=plunge_feed if first_cut else None,
                    live_tool=True,
                )
            )
            first_cut = False
            # Small radial relief toward already-cleared space before rapid retract (protects cutter teeth)
            if prev_pt is not None and retract_shift > 0.05:
                dx = prev_pt[0] - px
                dy = prev_pt[1] - py
                dist = math.hypot(dx, dy)
                if dist > 1e-3:
                    rx = round(px + (dx / dist) * retract_shift, 3)
                    ry = round(py + (dy / dist) * retract_shift, 3)
                    if poly.covers(Point(rx, ry)):
                        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=rx, y=ry, z=z_tgt_i, live_tool=True))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_retract, live_tool=True))
            prev_pt = (px, py)

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))

    if mesh is not None:
        blocks = _guard_25d_linear_blocks_against_mesh(
            blocks, mesh, tool, z_bottom, margin_mm=max(0.05, stock_to_leave * 0.5)
        )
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
        warnings=warnings,
    )
    tp.recompute_metrics()
    return tp


def generate_trochoidal_slot_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Trochoidal Slot Milling with native G02/G03 arcs and constant radial engagement (ae) for narrow slots."""
    params = op.params
    raw_path = params.get("path") or params.get("slot_polyline") or [(-30.0, 0.0), (30.0, 0.0)]
    path = [(float(p[0]), float(p[1])) for p in raw_path]
    if len(path) < 2:
        path = [(-25.0, 0.0), (25.0, 0.0)]

    tool_r = max(tool.diameter / 2.0, 0.5)
    slot_width = float(params.get("slot_width", round(tool.diameter * 1.75, 3)))
    z_top = float(params.get("z_top", setup.stock.height))
    z_bottom = float(params.get("z_bottom", z_top - 10.0))
    z_safe = float(params.get("z_safe", z_top + 12.0))
    # Trochoidal milling allows deep axial cut ap (up to 1.5*D) at small radial stepover ae
    z_step = float(params.get("z_step", min(tool.diameter * 1.5, max(2.0, abs(z_top - z_bottom)))))
    ramp_angle_deg = float(params.get("ramp_angle_deg", 3.0))
    trochoid_lift = max(0.0, float(params.get("trochoid_lift_mm", 0.25)))
    smoothing_tol = float(params.get("smoothing_tolerance", 0.015))

    warnings: list[str] = []
    raw_loop_r = (slot_width - tool.diameter) / 2.0
    straight_fallback = False
    if raw_loop_r < 0.25:
        straight_fallback = True
        loop_r = 0.0
        warnings.append(
            f"Slot width ({slot_width:g} mm) is too close to tool diameter ({tool.diameter:g} mm) for trochoidal arcs; "
            "falling back to gouge-free multi-pass centerline slotting without exceeding slot width."
        )
    else:
        loop_r = raw_loop_r
    default_ae = max(0.35, min(tool.diameter * 0.16, max(loop_r * 0.65, 0.35)))
    ae = max(0.25, min(max(loop_r * 1.2, 0.5), float(params.get("radial_engagement_mm", round(default_ae, 3)))))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    ramp_feed = round(cond.feed_per_min * 0.55, 1)
    cut_feed = round(cond.feed_per_min * 1.3, 1)
    reposition_feed = round(cut_feed * 1.8, 1)

    # Sample centerline points at uniform trochoidal step ae along multi-segment polyline
    samples: list[tuple[float, float, float, float, int]] = []  # (cx, cy, tx, ty, seg_i)
    for seg_i in range(len(path) - 1):
        p0, p1 = path[seg_i], path[seg_i + 1]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            continue
        tx, ty = dx / seg_len, dy / seg_len
        n_steps = max(1, int(math.ceil(seg_len / ae)))
        start_k = 0 if not samples else 1
        for k in range(start_k, n_steps + 1):
            frac = k / n_steps
            samples.append((p0[0] + frac * dx, p0[1] + frac * dy, tx, ty, seg_i))

    if not samples:
        warnings.append("Trochoidal slot path is degenerate (zero length); no cutting motion generated.")

    eff_z_step = min(z_step, max(0.5, tool.diameter * 0.4)) if straight_fallback else z_step
    z_levels: list[float] = []
    cz = z_top
    while cz - eff_z_step > z_bottom + 1e-4:
        cz = round(cz - eff_z_step, 3)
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

    if not samples:
        blocks.append(ToolpathBlock(motion=MotionType.SMOOTHING_OFF))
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
            warnings=warnings,
        )
        tp.recompute_metrics()
        return tp

    first_cut = True
    prev_z = z_top
    if straight_fallback:
        # Gouge-free centerline multi-pass slotting when slot_width ~= tool.diameter
        for zl in z_levels:
            cx0, cy0 = round(samples[0][0], 3), round(samples[0][1], 3)
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=cx0, y=cy0, live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    z=round(min(z_safe, prev_z + 2.0), 3),
                    coolant=CoolantMode.FLOOD if first_cut else None,
                    live_tool=True,
                )
            )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=cx0,
                    y=cy0,
                    z=round(zl, 3),
                    feed=round(cond.plunge_feed_per_min, 1),
                    live_tool=True,
                )
            )
            first_cut = False
            for k_idx, (cx, cy, _, _, _) in enumerate(samples[1:]):
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(cx, 3),
                        y=round(cy, 3),
                        z=round(zl, 3),
                        feed=round(cond.feed_per_min, 1) if k_idx == 0 else None,
                        live_tool=True,
                    )
                )
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            prev_z = zl
    else:
        for zl in z_levels:
            cx0, cy0, tx0, ty0, _ = samples[0]
            # Safe helical entry at slot start
            _emit_helical_ramp_entry(
                blocks,
                cx=cx0,
                cy=cy0,
                helix_r=min(loop_r, tool_r * 0.6),
                z_start=prev_z,
                z_target=zl,
                z_safe=z_safe,
                ramp_angle_deg=ramp_angle_deg,
                ramp_feed=ramp_feed,
                coolant_first=first_cut,
            )
            first_cut = False

            # Position onto start of first CCW trochoidal cutting semicircle (-normal * loop_r)
            nx0, ny0 = -ty0, tx0
            sx0 = round(cx0 - nx0 * loop_r, 3)
            sy0 = round(cy0 - ny0 * loop_r, 3)
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=sx0, y=sy0, z=round(zl, 3), feed=cut_feed, live_tool=True))

            prev_t = (tx0, ty0)
            for s_idx, (cx, cy, tx, ty, _) in enumerate(samples):
                # Left-hand normal (-ty, tx): CCW quarter arcs (-n -> +t -> +n) give climb milling with chord=sqrt(2)*R << 2*R
                nx, ny = -ty, tx
                c_x, c_y = round(cx, 3), round(cy, 3)
                p_start_x = round(cx - nx * loop_r, 3)
                p_start_y = round(cy - ny * loop_r, 3)
                p_front_x = round(cx + tx * loop_r, 3)
                p_front_y = round(cy + ty * loop_r, 3)
                p_end_x = round(cx + nx * loop_r, 3)
                p_end_y = round(cy + ny * loop_r, 3)
                p_back_x = round(cx - tx * loop_r, 3)
                p_back_y = round(cy - ty * loop_r, 3)

                if s_idx > 0:
                    dot_dir = prev_t[0] * tx + prev_t[1] * ty
                    if dot_dir < 0.965:
                        # Direction change at multi-segment corner: transition safely through cleared slot center
                        blocks.append(
                            ToolpathBlock(
                                motion=MotionType.LINEAR,
                                x=c_x,
                                y=c_y,
                                z=round(zl + trochoid_lift, 3),
                                feed=reposition_feed,
                                live_tool=True,
                            )
                        )
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=p_start_x,
                            y=p_start_y,
                            z=round(zl, 3),
                            feed=cut_feed,
                            live_tool=True,
                        )
                    )
                prev_t = (tx, ty)

                # Active climb-cutting semicircle split into two 90-deg CCW arcs (G03) -> guaranteed chord < 2*R in R & IJ modes
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.ARC_CCW,
                        x=p_front_x,
                        y=p_front_y,
                        r=round(loop_r, 3),
                        i=round(c_x - p_start_x, 3),
                        j=round(c_y - p_start_y, 3),
                        feed=cut_feed,
                        live_tool=True,
                    )
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.ARC_CCW,
                        x=p_end_x,
                        y=p_end_y,
                        r=round(loop_r, 3),
                        i=round(c_x - p_front_x, 3),
                        j=round(c_y - p_front_y, 3),
                        feed=cut_feed,
                        live_tool=True,
                    )
                )

                # Micro-lift and high-speed return semicircle (two 90-deg G03 arcs) through cleared slot center
                ret_feed = reposition_feed if s_idx < len(samples) - 1 else cut_feed
                if s_idx < len(samples) - 1 and trochoid_lift > 0.02:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            z=round(zl + trochoid_lift, 3),
                            feed=reposition_feed,
                            live_tool=True,
                        )
                    )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.ARC_CCW,
                        x=p_back_x,
                        y=p_back_y,
                        r=round(loop_r, 3),
                        i=round(c_x - p_end_x, 3),
                        j=round(c_y - p_end_y, 3),
                        feed=ret_feed,
                        live_tool=True,
                    )
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.ARC_CCW,
                        x=p_start_x,
                        y=p_start_y,
                        r=round(loop_r, 3),
                        i=round(c_x - p_back_x, 3),
                        j=round(c_y - p_back_y, 3),
                        feed=ret_feed,
                        live_tool=True,
                    )
                )

            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            prev_z = zl

    blocks.append(ToolpathBlock(motion=MotionType.SMOOTHING_OFF))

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
        warnings=warnings,
    )
    tp.recompute_metrics()
    return tp


def _drop_cutter_guard_z(
    mesh: trimesh.Trimesh,
    xy_points: list[tuple[float, float]],
    tool: ToolSpec,
    z_floor: float,
) -> list[float]:
    """Compute guaranteed gouge-free cutter tip Z at each (x, y) over a 3D mesh (Rust BVH, OCL, or NumPy fallback)."""
    if not xy_points:
        return []
    from opencam.cam.rust_accel import HAS_RUST_DROP_CUTTER, drop_cutter_mesh_z

    if HAS_RUST_DROP_CUTTER:
        return drop_cutter_mesh_z(mesh, xy_points, tool, z_floor, use_nose_radius=True, prefer_rust=True)

    tool_r = max(tool.diameter / 2.0, 0.2)
    is_ball = tool.category.value == "ballmill"

    if HAS_OCL:
        stl_surf = ocl.STLSurf()
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        for f in mesh.faces:
            p0, p1, p2 = verts[f[0]], verts[f[1]], verts[f[2]]
            stl_surf.addTriangle(
                ocl.Triangle(
                    ocl.Point(float(p0[0]), float(p0[1]), float(p0[2])),
                    ocl.Point(float(p1[0]), float(p1[1]), float(p1[2])),
                    ocl.Point(float(p2[0]), float(p2[1]), float(p2[2])),
                )
            )
        cutter = ocl.BallCutter(float(tool.diameter), 40.0) if is_ball else ocl.CylCutter(float(tool.diameter), 40.0)
        bdc = ocl.BatchDropCutter()
        bdc.setSTL(stl_surf)
        bdc.setCutter(cutter)
        for px, py in xy_points:
            bdc.appendPoint(ocl.CLPoint(float(px), float(py), float(z_floor)))
        bdc.run()
        return [float(pt.z) for pt in bdc.getCLPoints()]

    # Pure NumPy fallback: sample triangle vertices + centroids strictly inside tool_r footprint
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = verts[np.asarray(mesh.faces, dtype=np.int64)]
    sample_pts = np.vstack([verts, tris.mean(axis=1)])
    sx, sy, sz = sample_pts[:, 0], sample_pts[:, 1], sample_pts[:, 2]
    r_inner = max(tool_r - 1e-3, 1e-4)
    r2_inner = r_inner * r_inner
    r2 = tool_r * tool_r
    out_z: list[float] = []
    for px, py in xy_points:
        d2 = (sx - px) ** 2 + (sy - py) ** 2
        mask = d2 < r2_inner
        if not np.any(mask):
            out_z.append(float(z_floor))
            continue
        if is_ball:
            z_tip = sz[mask] + np.sqrt(np.maximum(0.0, r2 - d2[mask])) - tool_r
        else:
            z_tip = sz[mask]
        out_z.append(float(max(z_floor, float(np.max(z_tip)))))
    return out_z


def _detect_concave_pencil_chains_detailed(
    mesh: trimesh.Trimesh,
    prev_tool_radius: float,
    concave_angle_min_deg: float = 5.0,
    z_min_limit: Optional[float] = None,
) -> tuple[
    list[list[tuple[int, np.ndarray, np.ndarray, float]]],
    dict[int, list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]],
]:
    """Detect concave 3D mesh edges (fillet R < prev_tool_radius) with dihedral geometry for exact contact offsetting.

    Returns:
      - chains of `(vertex_id, vertex_xyz, bisector_unit, cos_half_angle)`
      - per-vertex list of incident `(bisector_unit, cos_half_angle, na, nb)` constraints for exact corner mitering.
    """
    if mesh is None or len(mesh.faces) == 0:
        return [], {}

    adj_pairs = np.asarray(mesh.face_adjacency)
    if len(adj_pairs) == 0:
        return [], {}
    adj_edges = np.asarray(mesh.face_adjacency_edges)
    adj_angles = np.asarray(mesh.face_adjacency_angles)
    adj_convex = np.asarray(mesh.face_adjacency_convex)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    min_ang_rad = math.radians(max(2.0, concave_angle_min_deg))
    z_cut_min = float(mesh.bounds[0][2]) - 1e-3 if z_min_limit is None else float(z_min_limit) - 1e-3

    # (v0, v1, bisector_unit, cos_half_angle)
    concave_segments: list[tuple[int, int, np.ndarray, float]] = []
    vertex_constraints: dict[int, list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]] = {}
    for k in range(len(adj_pairs)):
        if adj_convex[k]:
            continue
        ang = float(adj_angles[k])
        if ang < min_ang_rad:
            continue
        f_a, f_b = int(adj_pairs[k][0]), int(adj_pairs[k][1])
        na, nb = normals[f_a], normals[f_b]
        # Skip underside-only edges (inaccessible from +Z 3-axis spindle)
        if na[2] < -0.15 and nb[2] < -0.15:
            continue
        v0, v1 = int(adj_edges[k][0]), int(adj_edges[k][1])
        p0, p1 = verts[v0], verts[v1]
        if max(p0[2], p1[2]) < z_cut_min:
            continue

        # Exact perpendicular fillet strip width from opposite triangle vertices (invariant to triangle elongation L!)
        e_vec = p1 - p0
        e_len = float(np.linalg.norm(e_vec))
        if e_len < 1e-6:
            continue
        e_unit = e_vec / e_len

        def _opp_perp_height(face_idx: int) -> float:
            tri = faces[face_idx]
            for vid in tri:
                iv = int(vid)
                if iv != v0 and iv != v1:
                    rel = verts[iv] - p0
                    perp = rel - float(np.dot(rel, e_unit)) * e_unit
                    return float(np.linalg.norm(perp))
            return 0.0

        h_a = _opp_perp_height(f_a)
        h_b = _opp_perp_height(f_b)
        w_strip = 0.5 * (h_a + h_b) if (h_a > 1e-6 and h_b > 1e-6) else max(h_a, h_b)
        half_sin = math.sin(max(0.015, min(math.pi * 0.49, 0.5 * ang)))
        # For a sharp crease (ang >= 45 deg), R_est = 0; for faceted cylindrical fillets, R = (w_strip / 2) / sin(ang / 2)
        local_r_est = 0.0 if ang >= math.radians(45.0) else (0.5 * w_strip) / half_sin
        if local_r_est >= prev_tool_radius - 1e-3:
            continue

        bis = na + nb
        b_len = float(np.linalg.norm(bis))
        if b_len < 1e-6:
            bis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            bis = bis / b_len
        if bis[2] < 0.0:
            bis = np.array([bis[0], bis[1], max(0.05, abs(bis[2]))], dtype=np.float64)
            bis /= float(np.linalg.norm(bis))
        cos_half = max(0.35, min(1.0, math.cos(0.5 * ang)))
        concave_segments.append((v0, v1, bis, cos_half))
        vertex_constraints.setdefault(v0, []).append((bis, cos_half, na, nb))
        vertex_constraints.setdefault(v1, []).append((bis, cos_half, na, nb))

    if not concave_segments:
        return [], {}

    # Build adjacency graph of concave edges and trace maximal smooth chains
    adj_map: dict[int, list[int]] = {}
    for s_idx, (v0, v1, _, _) in enumerate(concave_segments):
        adj_map.setdefault(v0, []).append(s_idx)
        adj_map.setdefault(v1, []).append(s_idx)

    used = [False] * len(concave_segments)
    chains: list[list[tuple[int, np.ndarray, np.ndarray, float]]] = []

    def _extend_from(
        curr_v: int,
        prev_dir: Optional[np.ndarray],
        out_pts: list[tuple[int, np.ndarray, np.ndarray, float]],
    ) -> None:
        while True:
            best_si = -1
            best_next_v = -1
            best_score = -2.0
            best_bis: Optional[np.ndarray] = None
            best_ch = 1.0
            for si in adj_map.get(curr_v, []):
                if used[si]:
                    continue
                u0, u1, bis, ch = concave_segments[si]
                nv = u1 if u0 == curr_v else u0
                dvec = verts[nv] - verts[curr_v]
                dlen = float(np.linalg.norm(dvec))
                if dlen < 1e-6:
                    used[si] = True
                    continue
                dunit = dvec / dlen
                score = float(np.dot(prev_dir, dunit)) if prev_dir is not None else 1.0
                if score > best_score:
                    best_score = score
                    best_si = si
                    best_next_v = nv
                    best_bis = bis
                    best_ch = ch
            if best_si < 0 or best_bis is None:
                break
            used[best_si] = True
            dvec = verts[best_next_v] - verts[curr_v]
            prev_dir = dvec / (float(np.linalg.norm(dvec)) or 1.0)
            out_pts.append((best_next_v, verts[best_next_v].copy(), best_bis.copy(), best_ch))
            curr_v = best_next_v

    # Prefer starting from degree-1 chain endpoints first
    seed_order = sorted(
        range(len(concave_segments)),
        key=lambda si: min(len(adj_map.get(concave_segments[si][0], [])), len(adj_map.get(concave_segments[si][1], []))),
    )
    for si in seed_order:
        if used[si]:
            continue
        v0, v1, bis, ch = concave_segments[si]
        used[si] = True
        d01 = verts[v1] - verts[v0]
        dlen = float(np.linalg.norm(d01))
        if dlen < 1e-6:
            continue
        dunit = d01 / dlen
        fwd: list[tuple[int, np.ndarray, np.ndarray, float]] = [
            (v0, verts[v0].copy(), bis.copy(), ch),
            (v1, verts[v1].copy(), bis.copy(), ch),
        ]
        _extend_from(v1, dunit, fwd)
        bwd: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        _extend_from(v0, -dunit, bwd)
        bwd.reverse()
        chain = bwd + fwd
        if len(chain) >= 2:
            chains.append(chain)

    return chains, vertex_constraints


def detect_concave_pencil_chains(
    mesh: trimesh.Trimesh,
    prev_tool_radius: float,
    concave_angle_min_deg: float = 5.0,
    z_min_limit: Optional[float] = None,
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Identify concave 3D mesh edges/valleys where curvature radius < prev_tool_radius and chain them into polylines.

    Returns a list of chains; each chain is a list of `(vertex_xyz, bisector_normal)` tuples.
    """
    detailed, _ = _detect_concave_pencil_chains_detailed(
        mesh,
        prev_tool_radius=prev_tool_radius,
        concave_angle_min_deg=concave_angle_min_deg,
        z_min_limit=z_min_limit,
    )
    return [[(pt, bis) for _, pt, bis, _ in chain] for chain in detailed]


def _solve_min_norm_halfspaces_2d(
    reqs: list[tuple[np.ndarray, float]],
    max_mag: float,
) -> tuple[float, float]:
    """Find minimum-norm 2D offset delta satisfying dot(delta, d_k) >= m_k for all k (handles 3+ walls)."""
    if not reqs:
        return (0.0, 0.0)
    if len(reqs) == 1:
        d0, m0 = reqs[0]
        p = d0 * m0
        mag = float(np.linalg.norm(p))
        if mag > max_mag > 1e-9:
            p = p * (max_mag / mag)
        return (float(p[0]), float(p[1]))

    tol = 1e-6
    best_pt: Optional[np.ndarray] = None
    best_norm = float("inf")

    def _consider(cand: np.ndarray) -> None:
        nonlocal best_pt, best_norm
        if all(float(np.dot(cand, dk)) >= mk - tol for dk, mk in reqs):
            nrm = float(np.linalg.norm(cand))
            if nrm < best_norm:
                best_norm = nrm
                best_pt = cand

    # 1. Single active constraints
    for di, mi in reqs:
        _consider(di * mi)

    # 2. All pairwise active-set intersections (exact miter for 2, 3, or N walls)
    n = len(reqs)
    for i in range(n):
        d0, m0 = reqs[i]
        for j in range(i + 1, n):
            d1, m1 = reqs[j]
            det = float(d0[0] * d1[1] - d0[1] * d1[0])
            if abs(det) > 1e-4:
                cand = np.array(
                    [
                        (m0 * d1[1] - m1 * d0[1]) / det,
                        (d0[0] * m1 - d1[0] * m0) / det,
                    ],
                    dtype=np.float64,
                )
                _consider(cand)

    if best_pt is None:
        # Fallback: cyclic projection (POCS) onto all half-spaces
        p = np.zeros(2, dtype=np.float64)
        for _ in range(48):
            max_viol = 0.0
            for dk, mk in reqs:
                viol = mk - float(np.dot(p, dk))
                if viol > 0.0:
                    p = p + viol * dk
                    if viol > max_viol:
                        max_viol = viol
            if max_viol < 1e-6:
                break
        best_pt = p

    mag = float(np.linalg.norm(best_pt))
    if mag > max_mag > 1e-9:
        best_pt = best_pt * (max_mag / mag)
    return (float(best_pt[0]), float(best_pt[1]))


def _solve_min_norm_halfspaces_3d(
    normals: list[np.ndarray],
    r_pad: float,
    max_mag: float,
) -> np.ndarray:
    """Find minimum-norm 3D ball-center offset c satisfying dot(c, n_k) >= r_pad for 1..N converging planes."""
    if not normals:
        return np.zeros(3, dtype=np.float64)
    if len(normals) == 1:
        return normals[0] * r_pad

    tol = 1e-6
    best_pt: Optional[np.ndarray] = None
    best_norm = float("inf")

    def _consider(cand: np.ndarray) -> None:
        nonlocal best_pt, best_norm
        if all(float(np.dot(cand, nk)) >= r_pad - tol for nk in normals):
            nrm = float(np.linalg.norm(cand))
            if nrm < best_norm:
                best_norm = nrm
                best_pt = cand

    n = len(normals)
    # 1. Single active plane
    for ni in normals:
        _consider(ni * r_pad)

    # 2. Pairwise active planes (minimum-norm point on intersection line of 2 planes)
    rhs2 = np.array([r_pad, r_pad], dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a2 = np.vstack([normals[i], normals[j]])  # (2, 3)
            gram = a2 @ a2.T  # (2, 2)
            det = float(gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0])
            if abs(det) > 1e-6:
                lam = np.linalg.solve(gram, rhs2)
                _consider(a2.T @ lam)

    # 3. All 3-plane vertex intersections (exact 3D trihedral corner miter for 3+ sloped walls)
    rhs3 = np.array([r_pad, r_pad, r_pad], dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a3 = np.vstack([normals[i], normals[j], normals[k]])
                if abs(float(np.linalg.det(a3))) > 1e-5:
                    try:
                        cand = np.linalg.solve(a3, rhs3)
                        _consider(cand)
                    except np.linalg.LinAlgError:
                        pass

    if best_pt is None:
        # Fallback: cyclic half-space projection (POCS) for degenerate / over-constrained vertices
        p = np.zeros(3, dtype=np.float64)
        for _ in range(64):
            max_viol = 0.0
            for nk in normals:
                viol = r_pad - float(np.dot(p, nk))
                if viol > 0.0:
                    p = p + viol * nk
                    if viol > max_viol:
                        max_viol = viol
            if max_viol < 1e-6:
                break
        best_pt = p

    mag = float(np.linalg.norm(best_pt))
    if mag > max_mag > 1e-9:
        best_pt = best_pt * (max_mag / mag)
    return best_pt


def _compute_pencil_vertex_offset(
    constraints: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]],
    eff_r: float,
    is_ball: bool,
) -> tuple[float, float, float]:
    """Compute exact gouge-free (dx, dy, dz_tip_offset) for a vertex touching 1, 2, or 3+ converging walls/floors."""
    r_pad = eff_r + 0.005  # 5 um clearance prevents false wall hits at exact tangent boundary
    if not constraints:
        return (0.0, 0.0, 0.0)

    if is_ball:
        # Collect all distinct incident unit face normals from every converging valley edge
        face_normals: list[np.ndarray] = []
        dz_floor_bounds: list[float] = []
        for bis, cos_half, na, nb in constraints:
            shift = bis * (r_pad / cos_half)
            dz_floor_bounds.append(float(shift[2] - eff_r))
            for nf in (na, nb):
                nl = float(np.linalg.norm(nf))
                if nl > 1e-6:
                    nu = nf / nl
                    if not any(float(np.dot(nu, u)) > 0.995 for u in face_normals):
                        face_normals.append(nu)
        c_off = _solve_min_norm_halfspaces_3d(face_normals, r_pad=r_pad, max_mag=r_pad * 2.8)
        dz_off = max(float(c_off[2] - eff_r), max(dz_floor_bounds) if dz_floor_bounds else float(c_off[2] - eff_r))
        return (float(c_off[0]), float(c_off[1]), dz_off)

    # Flat cylindrical endmill: every non-horizontal incident face imposes dot(delta_xy, n_xy_unit) >= r_pad
    xy_reqs: list[tuple[np.ndarray, float]] = []
    for _bis, _cos_half, na, nb in constraints:
        for nf in (na, nb):
            nxy = np.array([float(nf[0]), float(nf[1])], dtype=np.float64)
            nl = float(np.linalg.norm(nxy))
            if nl > 0.15:
                h_dir = nxy / nl
                if not any(float(np.dot(h_dir, d)) > 0.985 for d, _ in xy_reqs):
                    xy_reqs.append((h_dir, r_pad))

    dx, dy = _solve_min_norm_halfspaces_2d(xy_reqs, max_mag=r_pad * 2.5)
    return (dx, dy, 0.0)


def _build_default_concave_pocket_mesh(setup: SetupSpec) -> trimesh.Trimesh:
    """Create a deterministic concave 3D pocket/stepped block mesh when no CAD mesh is supplied."""
    w = max(40.0, float(setup.stock.width))
    d = max(40.0, float(setup.stock.depth))
    h = max(16.0, float(setup.stock.height))
    # Build an open-top U-channel/pocket surface with crisp 90-deg concave floor-wall valleys
    x0, x1 = -w * 0.42, w * 0.42
    y0, y1 = -d * 0.36, d * 0.36
    ix0, ix1 = -w * 0.25, w * 0.25
    iy0, iy1 = -d * 0.22, d * 0.22
    z_top = h
    z_bot = max(2.0, h - 8.0)

    verts = np.array(
        [
            [x0, y0, z_top], [x1, y0, z_top], [x1, y1, z_top], [x0, y1, z_top],        # 0..3 outer top
            [ix0, iy0, z_top], [ix1, iy0, z_top], [ix1, iy1, z_top], [ix0, iy1, z_top],  # 4..7 pocket lip
            [ix0, iy0, z_bot], [ix1, iy0, z_bot], [ix1, iy1, z_bot], [ix0, iy1, z_bot],  # 8..11 pocket floor
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Top deck surrounding pocket
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            # Inner vertical walls pointing INWARD into pocket cavity
            [4, 5, 9], [4, 9, 8],
            [5, 6, 10], [5, 10, 9],
            [6, 7, 11], [6, 11, 10],
            [7, 4, 8], [7, 8, 11],
            # Pocket floor pointing UP (+Z)
            [8, 9, 10], [8, 10, 11],
        ],
        dtype=np.int64,
    )
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    m.fix_normals()
    return m


def generate_3d_pencil_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3D Pencil / Corner Rest Finishing along concave 3D mesh valleys (radius < prev_tool_radius), gouge-guarded."""
    params = op.params
    work_mesh = mesh if (mesh is not None and len(mesh.faces) > 0) else _build_default_concave_pocket_mesh(setup)
    tool_r = max(tool.diameter / 2.0, 0.25)
    prev_tool_d = float(params.get("prev_tool_diameter", max(tool.diameter * 2.0, 12.0)))
    prev_tool_r = prev_tool_d / 2.0
    concave_angle_min_deg = float(params.get("concave_angle_min_deg", 5.0))
    sampling = max(0.3, float(params.get("sampling", 1.0)))
    stock_to_leave = float(params.get("stock_to_leave", 0.0))
    z_top_mesh = float(work_mesh.bounds[1][2])
    z_bot_mesh = float(work_mesh.bounds[0][2])
    z_min_limit = float(params.get("z_min_limit", z_bot_mesh))
    z_safe = float(params.get("z_safe", max(setup.stock.height, z_top_mesh) + 12.0))
    smoothing_tol = float(params.get("smoothing_tolerance", 0.01))
    fit_arcs = bool(params.get("fit_arcs", True))
    is_ball = tool.category.value == "ballmill"

    chains, vertex_constraints = _detect_concave_pencil_chains_detailed(
        work_mesh,
        prev_tool_radius=prev_tool_r,
        concave_angle_min_deg=concave_angle_min_deg,
        z_min_limit=z_min_limit,
    )

    warnings: list[str] = []
    if not chains:
        warnings.append(
            f"No concave valleys with radius < {prev_tool_r:g} mm detected on 3D mesh (min angle {concave_angle_min_deg:g} deg)."
        )

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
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

    # Discretize each concave valley chain, apply exact dihedral/corner miter offset, and apply gouge-free DropCutter guard
    eff_r = tool_r + stock_to_leave
    sampled_chains: list[list[tuple[float, float, float]]] = []
    for chain in chains:
        # Compute exact gouge-free offset tip position for each vertex in the chain
        offset_pts: list[np.ndarray] = []
        for vid, pt, bis, cos_half in chain:
            cons = vertex_constraints.get(vid) or [(bis, cos_half, bis, bis)]
            dx, dy, dz_off = _compute_pencil_vertex_offset(cons, eff_r=eff_r, is_ball=is_ball)
            z_tip = max(z_min_limit, float(pt[2] + stock_to_leave + dz_off))
            offset_pts.append(np.array([float(pt[0] + dx), float(pt[1] + dy), z_tip], dtype=np.float64))

        dense_xy: list[tuple[float, float]] = []
        bisector_z: list[float] = []
        for idx in range(len(offset_pts) - 1):
            p0 = offset_pts[idx]
            p1 = offset_pts[idx + 1]
            seg_len = float(np.linalg.norm(p1 - p0))
            if seg_len < 1e-4:
                if idx == 0 and not dense_xy:
                    dense_xy.append((float(p0[0]), float(p0[1])))
                    bisector_z.append(float(p0[2]))
                continue
            n_sub = max(1, int(math.ceil(seg_len / sampling)))
            start_s = 0 if not dense_xy else 1
            for s in range(start_s, n_sub + 1):
                t = s / n_sub
                c_pos = p0 + t * (p1 - p0)
                dense_xy.append((float(c_pos[0]), float(c_pos[1])))
                bisector_z.append(max(z_min_limit, float(c_pos[2])))

        if len(dense_xy) < 2:
            continue
        guarded_z = _drop_cutter_guard_z(work_mesh, dense_xy, tool, z_floor=z_min_limit)
        pts_3d = [
            (
                round(dense_xy[i][0], 3),
                round(dense_xy[i][1], 3),
                round(max(z_min_limit, bisector_z[i], guarded_z[i] + stock_to_leave), 3),
            )
            for i in range(len(dense_xy))
        ]
        sampled_chains.append(pts_3d)

    first_cut = True
    z_stock_clear = max(float(setup.stock.height), z_top_mesh) + 2.0
    for pts_3d in sampled_chains:
        p0 = pts_3d[0]
        z_rapid_approach = round(min(z_safe, max(z_stock_clear, p0[2] + 3.0)), 3)
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], live_tool=True))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                z=z_rapid_approach,
                coolant=CoolantMode.FLOOD if first_cut else None,
                live_tool=True,
            )
        )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=p0[0],
                y=p0[1],
                z=p0[2],
                feed=round(cond.plunge_feed_per_min, 1),
                live_tool=True,
            )
        )
        first_cut = False
        for k, (px, py, pz) in enumerate(pts_3d[1:]):
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=px,
                    y=py,
                    z=pz,
                    feed=round(cond.feed_per_min, 1) if k == 0 else None,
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
        warnings=warnings,
    )
    tp.recompute_metrics()
    return tp
