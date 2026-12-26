"""Intelligent Feedrate Optimization (Corner Deceleration, Internal Arc Compensation & Air-Cut Control).

Preserves exact spatial kinematics and modal safety (zero corner-cutting, zero TNRC/cycle disruption,
strict modal feed restoration) while smoothly reducing feed before sharp internal corners and on tight
concave arcs (`R_arc < 2.5 * R_tool`) and modulating air-cut / lead-in / lead-out feedrates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from opencam.models.cldata import (
    FeedOptimizationStats,
    FeedOptimizerConfig,
    MotionType,
    OperationFeedOptSummary,
    OperationToolpath,
    SetupToolpath,
    ToolpathBlock,
)
from opencam.models.project import ProjectSpec, SetupSpec, StockKind
from opencam.models.tools import ToolSpec

_SKIP_KINDS = frozenset(
    {
        "lathe_od_thread",
        "lathe_tap",
        "lathe_subspindle_transfer",
    }
)

_CUTTING_MOTIONS = frozenset({MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW})
_NON_MOTION_PASS_THROUGH = frozenset(
    {
        MotionType.COMMENT,
        MotionType.DWELL,
        MotionType.SMOOTHING_ON,
        MotionType.SMOOTHING_OFF,
    }
)


@dataclass
class _BlockGeom:
    index: int
    block: ToolpathBlock
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    length: float
    in_polar: bool
    in_tilted: bool
    feed_mode: str
    nominal_feed: float
    plane: str
    comp_mode: Optional[str] = None
    t_in: Optional[tuple[float, float, float]] = None
    t_out: Optional[tuple[float, float, float]] = None
    arc_radius: Optional[float] = None


def _norm3(vx: float, vy: float, vz: float) -> Optional[tuple[float, float, float]]:
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if mag < 1e-7:
        return None
    return (vx / mag, vy / mag, vz / mag)


def _round_feed(val: float, feed_mode: str) -> float:
    if feed_mode == "G98":
        return round(max(10.0, val), 1)
    return round(max(0.015, val), 4)


def _arc_geometry_tangents(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    plane: str,
    cw: bool,
    r_val: Optional[float],
    ijk: tuple[Optional[float], Optional[float], Optional[float]],
) -> tuple[Optional[float], Optional[tuple[float, float, float]], Optional[tuple[float, float, float]]]:
    """Compute arc radius and unit start/end 3D tangent vectors in G17 (XY) or G18 (ZX)."""
    if plane == "G18":
        ui, vi, wi = 2, 0, 1
    else:
        ui, vi, wi = 0, 1, 2

    u0, v0, w0 = p0[ui], p0[vi], p0[wi]
    u1, v1, w1 = p1[ui], p1[vi], p1[wi]
    du = u1 - u0
    dv = v1 - v0
    dw = w1 - w0
    chord = math.hypot(du, dv)

    cu: Optional[float] = None
    cv: Optional[float] = None
    radius: Optional[float] = None

    if ijk[0] is not None or ijk[1] is not None or ijk[2] is not None:
        rel = (ijk[0] or 0.0, ijk[1] or 0.0, ijk[2] or 0.0)
        cu = u0 + rel[ui]
        cv = v0 + rel[vi]
        radius = math.hypot(u0 - cu, v0 - cv)
    elif r_val is not None and abs(r_val) > 1e-5 and chord > 1e-6:
        abs_r = abs(r_val)
        if chord <= 2.0 * abs_r + 1e-3:
            half_c = 0.5 * chord
            h = math.sqrt(max(0.0, abs_r * abs_r - half_c * half_c))
            nx = -dv / chord
            ny = du / chord
            side = (-1.0 if cw else 1.0) * (1.0 if r_val > 0.0 else -1.0)
            cu = 0.5 * (u0 + u1) + side * h * nx
            cv = 0.5 * (v0 + v1) + side * h * ny
            radius = abs_r

    if cu is None or cv is None or radius is None or radius < 1e-5:
        t_lin = _norm3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        return (abs(r_val) if r_val is not None else None), t_lin, t_lin

    ang0 = math.atan2(v0 - cv, u0 - cu)
    ang1 = math.atan2(v1 - cv, u1 - cu)
    if chord < 1e-4:
        sweep = 2.0 * math.pi
    else:
        if cw:
            sw = ang1 - ang0
            if sw >= 0.0:
                sw -= 2.0 * math.pi
            sweep = abs(sw)
        else:
            sw = ang1 - ang0
            if sw <= 0.0:
                sw += 2.0 * math.pi
            sweep = abs(sw)
    arc_len = max(radius * sweep, 1e-5)
    dw_ds = dw / arc_len

    def _tangent_at(pu: float, pv: float) -> Optional[tuple[float, float, float]]:
        ru = pu - cu
        rv = pv - cv
        rmag = math.hypot(ru, rv)
        if rmag < 1e-6:
            return None
        if cw:
            tu, tv = rv / rmag, -ru / rmag
        else:
            tu, tv = -rv / rmag, ru / rmag
        arr = [0.0, 0.0, 0.0]
        arr[ui] = tu
        arr[vi] = tv
        arr[wi] = dw_ds
        return _norm3(arr[0], arr[1], arr[2])

    return radius, _tangent_at(u0, v0), _tangent_at(u1, v1)


def _compute_stock_air_thresholds(
    setup: Optional[SetupSpec],
    is_mill_like: bool,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (mill_air_z_min, lathe_air_z_min, lathe_air_r_min) thresholds."""
    if setup is None:
        return None, None, None
    st = setup.stock
    if is_mill_like:
        if st.kind == StockKind.BOX:
            return (setup.wcs.origin_z + st.height + 0.5, None, None)
        return (st.face_allowance + 0.5, None, None)
    return (None, st.face_allowance + 0.5, st.diameter * 0.5 + 0.5)


def _is_air_cut_linear(
    g: _BlockGeom,
    is_mill_like: bool,
    mill_air_z: Optional[float],
    lathe_air_z: Optional[float],
    lathe_air_r: Optional[float],
) -> bool:
    if g.block.motion != MotionType.LINEAR or g.length < 0.2:
        return False
    if g.in_tilted:
        return False
    x0, y0, z0 = g.p0
    x1, y1, z1 = g.p1
    if is_mill_like:
        # Pure upward retract move
        if (z1 - z0) > 0.5 and math.hypot(x1 - x0, y1 - y0) < 0.05:
            return True
        if mill_air_z is not None and z0 >= mill_air_z and z1 >= mill_air_z:
            return True
        return False
    # Lathe air-cut retract: above face allowance AND outside stock OD, or pure outward OD retract above stock
    if lathe_air_r is not None and x0 >= lathe_air_r and x1 >= lathe_air_r and x1 >= x0 - 1e-4:
        return True
    if lathe_air_z is not None and z0 >= lathe_air_z and z1 >= lathe_air_z and (z1 - z0) >= -1e-4:
        return True
    return False


def _clone_subsegment_tail(
    orig: ToolpathBlock,
    target_feed: float,
    p_end: tuple[float, float, float],
    in_polar: bool,
) -> ToolpathBlock:
    """Create the collinear tail sub-segment M -> B preserving spatial/kinematic axes without duplicating modal codes."""
    if in_polar or orig.is_polar_coords:
        return ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(p_end[0], 4) if orig.x is not None else None,
            y=None,
            z=round(p_end[2], 4) if orig.z is not None else None,
            c=round(p_end[1], 4) if orig.c is not None else None,
            a=orig.a,
            b=orig.b,
            w=orig.w,
            tool_axis=orig.tool_axis,
            channel=orig.channel,
            feed=target_feed,
            live_tool=orig.live_tool,
            is_polar_coords=orig.is_polar_coords,
        )
    return ToolpathBlock(
        motion=MotionType.LINEAR,
        x=round(p_end[0], 4) if orig.x is not None else None,
        y=round(p_end[1], 4) if orig.y is not None else None,
        z=round(p_end[2], 4) if orig.z is not None else None,
        a=orig.a,
        b=orig.b,
        c=orig.c,
        w=orig.w,
        tool_axis=orig.tool_axis,
        channel=orig.channel,
        feed=target_feed,
        live_tool=orig.live_tool,
        is_polar_coords=False,
    )


def _clone_subsegment_head(
    orig: ToolpathBlock,
    p_mid: tuple[float, float, float],
    p_start: tuple[float, float, float],
    p_end: tuple[float, float, float],
    alpha: float,
    in_polar: bool,
    prev_a: Optional[float],
    prev_b: Optional[float],
    prev_c: Optional[float],
) -> ToolpathBlock:
    """Create the collinear head sub-segment A -> M keeping original modal tags (coolant/spindle/etc.)."""
    upd: dict[str, object] = {}
    if in_polar or orig.is_polar_coords:
        if orig.x is not None or abs(p_mid[0] - p_start[0]) > 1e-6:
            upd["x"] = round(p_mid[0], 4)
        if orig.c is not None or abs(p_mid[1] - p_start[1]) > 1e-6:
            upd["c"] = round(p_mid[1], 4)
        if orig.z is not None or abs(p_mid[2] - p_start[2]) > 1e-6:
            upd["z"] = round(p_mid[2], 4)
    else:
        if orig.x is not None or abs(p_mid[0] - p_start[0]) > 1e-6:
            upd["x"] = round(p_mid[0], 4)
        if orig.y is not None or abs(p_mid[1] - p_start[1]) > 1e-6:
            upd["y"] = round(p_mid[1], 4)
        if orig.z is not None or abs(p_mid[2] - p_start[2]) > 1e-6:
            upd["z"] = round(p_mid[2], 4)
        if orig.c is not None and prev_c is not None:
            upd["c"] = round(prev_c + alpha * (orig.c - prev_c), 4)
    if orig.a is not None and prev_a is not None:
        upd["a"] = round(prev_a + alpha * (orig.a - prev_a), 4)
    if orig.b is not None and prev_b is not None:
        upd["b"] = round(prev_b + alpha * (orig.b - prev_b), 4)
    return orig.model_copy(update=upd)


def optimize_operation_feedrates(
    op_tp: OperationToolpath,
    tool: ToolSpec,
    config: FeedOptimizerConfig,
    setup: Optional[SetupSpec] = None,
) -> OperationFeedOptSummary:
    """Apply corner deceleration, small-arc feed compensation, and air-cut/lead modulation to an operation."""
    op_tp.recompute_metrics()
    orig_time = op_tp.estimated_time_sec

    if not config.enabled or op_tp.operation_kind in _SKIP_KINDS or not op_tp.blocks:
        return OperationFeedOptSummary(
            operation_id=op_tp.operation_id,
            operation_name=op_tp.operation_name,
            original_time_sec=orig_time,
            optimized_time_sec=orig_time,
            estimated_time_delta_sec=0.0,
            peak_engagement_reduction_pct=0.0,
        )

    is_mill_like = bool(op_tp.live_tool or op_tp.is_polar or op_tp.is_5axis or op_tp.operation_kind.startswith("mill_"))
    tool_r = max(tool.diameter * 0.5, 0.25) if is_mill_like else max(tool.nose_radius, 0.2)
    decel_dist = config.decel_distance_mm if config.decel_distance_mm > 0.0 else max(1.5, 0.5 * max(tool.diameter, 3.0))
    mill_air_z, lathe_air_z, lathe_air_r = _compute_stock_air_thresholds(setup, is_mill_like)

    # Pass 1: Extract block geometry, tangents, modal feed, and arc radii
    geoms: list[_BlockGeom] = []
    cur_x, cur_y, cur_z = 0.0, 0.0, 50.0
    cur_a: Optional[float] = None
    cur_b: Optional[float] = None
    cur_c: Optional[float] = None
    prev_rot_by_idx: dict[int, tuple[Optional[float], Optional[float], Optional[float]]] = {}
    in_polar = False
    in_tilted = False
    cur_comp: Optional[str] = None
    feed_mode = "G98" if is_mill_like else "G99"
    cur_feed = 300.0 if feed_mode == "G98" else 0.18

    for idx, b in enumerate(op_tp.blocks):
        prev_rot_by_idx[idx] = (cur_a, cur_b, cur_c)
        if b.comp_mode in {"left", "right"}:
            cur_comp = b.comp_mode
        elif b.comp_mode == "off":
            cur_comp = None
        if b.feed_mode:
            feed_mode = b.feed_mode
        elif b.live_tool or b.is_polar_coords:
            feed_mode = "G98"
        if b.feed is not None and b.feed > 0.0:
            cur_feed = float(b.feed)

        if b.motion == MotionType.POLAR_ON:
            in_polar = True
        elif b.motion == MotionType.POLAR_OFF:
            in_polar = False
        elif b.motion == MotionType.TILTED_PLANE_ON:
            in_tilted = True
            cur_x, cur_y, cur_z = 0.0, 0.0, 15.0
        elif b.motion == MotionType.TILTED_PLANE_OFF:
            in_tilted = False

        nx = cur_x if b.x is None else float(b.x)
        ny = cur_y if b.y is None else float(b.y)
        if (in_polar or b.is_polar_coords) and b.c is not None:
            ny = float(b.c)
        nz = cur_z if b.z is None else float(b.z)

        p0 = (cur_x, cur_y, cur_z)
        p1 = (nx, ny, nz)
        seg_len = math.sqrt((nx - cur_x) ** 2 + (ny - cur_y) ** 2 + (nz - cur_z) ** 2)
        plane = "G17" if (is_mill_like or in_polar or in_tilted or b.live_tool or b.is_polar_coords) else "G18"

        t_in: Optional[tuple[float, float, float]] = None
        t_out: Optional[tuple[float, float, float]] = None
        arc_r: Optional[float] = None
        if b.motion == MotionType.LINEAR:
            t_lin = _norm3(nx - cur_x, ny - cur_y, nz - cur_z)
            t_in, t_out = t_lin, t_lin
        elif b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            arc_r, t_in, t_out = _arc_geometry_tangents(
                p0,
                p1,
                plane=plane,
                cw=(b.motion == MotionType.ARC_CW),
                r_val=b.r,
                ijk=(b.i, b.j, b.k),
            )

        geoms.append(
            _BlockGeom(
                index=idx,
                block=b,
                p0=p0,
                p1=p1,
                length=seg_len,
                in_polar=in_polar or b.is_polar_coords,
                in_tilted=in_tilted,
                feed_mode=feed_mode,
                nominal_feed=cur_feed,
                plane=plane,
                comp_mode=cur_comp,
                t_in=t_in,
                t_out=t_out,
                arc_radius=arc_r,
            )
        )

        if b.motion in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW, MotionType.THREAD_PASS}:
            cur_x, cur_y, cur_z = nx, ny, nz
            if b.a is not None:
                cur_a = float(b.a)
            if b.b is not None:
                cur_b = float(b.b)
            if b.c is not None:
                cur_c = float(b.c)

    # Pass 2: Plan per-block target feeds and collinear pre-corner splits
    n_blocks = len(geoms)
    target_feeds: dict[int, float] = {}
    split_corner_ratio: dict[int, float] = {}
    is_air_flag: list[bool] = [
        _is_air_cut_linear(g, is_mill_like, mill_air_z, lathe_air_z, lathe_air_r) for g in geoms
    ]

    corners_decelerated = 0
    arcs_compensated = 0
    air_cuts_accelerated = 0
    lead_moves_modulated = 0
    peak_reductions_pct: list[float] = []

    # 2a. Internal (concave) arc compensation: F_prog = F_nominal * (R_arc - R_tool) / R_arc when R_arc < 2.5 * R_tool.
    # When cutter radius compensation (G41/G42) is active, distinguish concave (internal) from convex (external) arcs
    # and never throttle feedrate on convex outside corners/bosses:
    #   G41 (comp_mode="left", material on right):  CCW (G03) = concave, CW (G02) = convex
    #   G42 (comp_mode="right", material on left):  CW (G02) = concave, CCW (G03) = convex
    if config.arc_compensation_enabled:
        r_limit = config.arc_radius_ratio_threshold * tool_r
        for g in geoms:
            if g.block.motion not in {MotionType.ARC_CW, MotionType.ARC_CCW}:
                continue
            if g.arc_radius is None or g.arc_radius <= 0.05:
                continue
            is_cw = g.block.motion == MotionType.ARC_CW
            if g.comp_mode == "left" and is_cw:
                continue
            if g.comp_mode == "right" and not is_cw:
                continue
            if g.arc_radius < r_limit:
                if g.arc_radius > tool_r:
                    raw_ratio = (g.arc_radius - tool_r) / g.arc_radius
                else:
                    raw_ratio = config.min_arc_feed_ratio
                ratio = max(config.min_arc_feed_ratio, min(0.95, raw_ratio))
                new_f = _round_feed(g.nominal_feed * ratio, g.feed_mode)
                target_feeds[g.index] = min(target_feeds.get(g.index, g.nominal_feed), new_f)
                arcs_compensated += 1
                peak_reductions_pct.append((1.0 - ratio) * 100.0)

    # 2b. Corner deceleration across consecutive cutting segments (within continuous non-rapid chains)
    thresh_deg = config.corner_angle_threshold_deg
    for i in range(n_blocks - 1):
        g_prev = geoms[i]
        if g_prev.block.motion not in _CUTTING_MOTIONS or g_prev.length < 0.05 or is_air_flag[i]:
            continue
        # Find next cutting block without crossing RAPID / cycles / plane changes
        j = i + 1
        while j < n_blocks and geoms[j].block.motion in _NON_MOTION_PASS_THROUGH:
            j += 1
        if j >= n_blocks:
            continue
        g_next = geoms[j]
        if g_next.block.motion not in _CUTTING_MOTIONS or g_next.length < 0.05 or is_air_flag[j]:
            continue
        if g_prev.t_out is None or g_next.t_in is None:
            continue
        dot = max(
            -1.0,
            min(
                1.0,
                g_prev.t_out[0] * g_next.t_in[0]
                + g_prev.t_out[1] * g_next.t_in[1]
                + g_prev.t_out[2] * g_next.t_in[2],
            ),
        )
        angle_deg = math.degrees(math.acos(dot))
        if angle_deg > thresh_deg:
            t_fac = min(1.0, (angle_deg - thresh_deg) / max(120.0 - thresh_deg, 15.0))
            ratio = 1.0 - t_fac * (1.0 - config.min_corner_feed_ratio)
            corners_decelerated += 1
            peak_reductions_pct.append((1.0 - ratio) * 100.0)

            pa, pb, pc = prev_rot_by_idx[i]
            has_uninterpolatable_rotary = (
                (g_prev.block.a is not None and pa is None)
                or (g_prev.block.b is not None and pb is None)
                or ((not g_prev.in_polar) and g_prev.block.c is not None and pc is None)
            )
            can_split = (
                g_prev.block.motion == MotionType.LINEAR
                and g_prev.block.comp_mode is None
                and g_prev.length > 1.5 * decel_dist
                and g_prev.block.tool_axis is None
                and not has_uninterpolatable_rotary
            )
            if can_split:
                split_corner_ratio[i] = min(split_corner_ratio.get(i, 1.0), ratio)
            else:
                new_f = _round_feed(g_prev.nominal_feed * ratio, g_prev.feed_mode)
                target_feeds[i] = min(target_feeds.get(i, g_prev.nominal_feed), new_f)

    # 2c. Air-cut acceleration & lead-in / lead-out feed modulation
    for i, g in enumerate(geoms):
        if g.block.motion != MotionType.LINEAR or g.length < 0.2:
            continue
        if is_air_flag[i] and i not in split_corner_ratio and i not in target_feeds:
            if g.feed_mode == "G98":
                cap = config.max_feed_mm_min if config.max_feed_mm_min is not None else min(6000.0, g.nominal_feed * 2.5)
            else:
                cap = min(1.2, g.nominal_feed * 2.5)
            new_f = _round_feed(min(cap, g.nominal_feed * config.air_cut_feed_multiplier), g.feed_mode)
            if new_f > g.nominal_feed + 1e-4:
                target_feeds[i] = new_f
                air_cuts_accelerated += 1
            continue

        # Identify contiguous cutting chain neighbors (skipping comments/dwells/smoothing markers)
        p_idx = i - 1
        while p_idx >= 0 and geoms[p_idx].block.motion in _NON_MOTION_PASS_THROUGH:
            p_idx -= 1
        n_idx = i + 1
        while n_idx < n_blocks and geoms[n_idx].block.motion in _NON_MOTION_PASS_THROUGH:
            n_idx += 1

        prev_is_rapid = p_idx >= 0 and geoms[p_idx].block.motion == MotionType.RAPID
        next_is_cut = n_idx < n_blocks and geoms[n_idx].block.motion in _CUTTING_MOTIONS and not is_air_flag[n_idx]
        next_is_rapid = n_idx < n_blocks and geoms[n_idx].block.motion == MotionType.RAPID
        prev_is_cut = p_idx >= 0 and geoms[p_idx].block.motion in _CUTTING_MOTIONS and not is_air_flag[p_idx]

        # Lead-in: first cutting move right after RAPID (when feed isn't already reduced below following cut).
        # Even if the plunge/entry meets the first contour cut at 90 deg, keep the whole entry smoothly modulated
        # rather than splitting a vertical plunge into fast + slow halves.
        if prev_is_rapid and next_is_cut:
            next_nom = geoms[n_idx].nominal_feed
            if g.nominal_feed >= next_nom * 0.92:
                lead_ratio = config.lead_in_feed_ratio
                if i in split_corner_ratio:
                    lead_ratio = min(lead_ratio, split_corner_ratio.pop(i))
                new_f = _round_feed(g.nominal_feed * lead_ratio, g.feed_mode)
                if new_f < g.nominal_feed - 1e-4:
                    target_feeds[i] = min(target_feeds.get(i, g.nominal_feed), new_f)
                    lead_moves_modulated += 1
                    continue

        # Lead-out: short exit cutting move directly before RAPID retract
        if (
            prev_is_cut
            and next_is_rapid
            and g.length <= max(15.0, 2.5 * max(tool.diameter, 4.0))
            and i not in target_feeds
            and i not in split_corner_ratio
        ):
            new_f = _round_feed(g.nominal_feed * config.lead_out_feed_ratio, g.feed_mode)
            if new_f < g.nominal_feed - 1e-4:
                target_feeds[i] = new_f
                lead_moves_modulated += 1

    # Pass 3: Rebuild block list with strict modal feed restoration
    new_blocks: list[ToolpathBlock] = []
    emitted_feed: Optional[float] = None
    emitted_mode: Optional[str] = None

    for i, g in enumerate(geoms):
        b = g.block
        if b.motion not in _CUTTING_MOTIONS:
            if b.feed_mode:
                emitted_mode = b.feed_mode
            if b.feed is not None and b.feed > 0.0:
                emitted_feed = float(b.feed)
            new_blocks.append(b)
            continue

        mode_changed = emitted_mode is not None and emitted_mode != g.feed_mode

        if i in split_corner_ratio:
            ratio = split_corner_ratio[i]
            eff_decel = min(0.45 * g.length, decel_dist)
            alpha = max(0.05, min(0.95, (g.length - eff_decel) / g.length))
            p_mid = (
                g.p0[0] + alpha * (g.p1[0] - g.p0[0]),
                g.p0[1] + alpha * (g.p1[1] - g.p0[1]),
                g.p0[2] + alpha * (g.p1[2] - g.p0[2]),
            )
            head_feed_r = _round_feed(target_feeds.get(i, g.nominal_feed), g.feed_mode)
            tail_feed = _round_feed(g.nominal_feed * ratio, g.feed_mode)
            pa, pb, pc = prev_rot_by_idx[i]
            head_blk = _clone_subsegment_head(b, p_mid, g.p0, g.p1, alpha, g.in_polar, pa, pb, pc)
            if (
                emitted_feed is None
                or abs(head_feed_r - emitted_feed) > 1e-4
                or mode_changed
                or (b.feed is not None and abs(float(b.feed) - head_feed_r) > 1e-4)
            ):
                head_blk = head_blk.model_copy(update={"feed": head_feed_r})
                emitted_feed = head_feed_r
            emitted_mode = g.feed_mode
            new_blocks.append(head_blk)

            tail_blk = _clone_subsegment_tail(b, tail_feed, g.p1, g.in_polar)
            emitted_feed = tail_feed
            emitted_mode = g.feed_mode
            new_blocks.append(tail_blk)
            continue

        desired_f = target_feeds.get(i, g.nominal_feed)
        desired_f_r = _round_feed(desired_f, g.feed_mode)
        if emitted_feed is None or abs(desired_f_r - emitted_feed) > 1e-4 or mode_changed:
            new_blocks.append(b.model_copy(update={"feed": desired_f_r}))
            emitted_feed = desired_f_r
            emitted_mode = g.feed_mode
        else:
            # Keep original block (avoid unnecessary redundant F words if unchanged)
            if b.feed is not None and abs(float(b.feed) - emitted_feed) > 1e-4:
                new_blocks.append(b.model_copy(update={"feed": desired_f_r}))
                emitted_feed = desired_f_r
            else:
                new_blocks.append(b)
            emitted_mode = g.feed_mode

    op_tp.blocks = new_blocks
    op_tp.recompute_metrics()
    opt_time = op_tp.estimated_time_sec
    peak_red = round(max(peak_reductions_pct), 1) if peak_reductions_pct else 0.0

    return OperationFeedOptSummary(
        operation_id=op_tp.operation_id,
        operation_name=op_tp.operation_name,
        corners_decelerated=corners_decelerated,
        arcs_compensated=arcs_compensated,
        air_cuts_accelerated=air_cuts_accelerated,
        lead_moves_modulated=lead_moves_modulated,
        original_time_sec=round(orig_time, 2),
        optimized_time_sec=round(opt_time, 2),
        estimated_time_delta_sec=round(opt_time - orig_time, 2),
        peak_engagement_reduction_pct=peak_red,
    )


def aggregate_feed_optimization_stats(
    op_summaries: list[OperationFeedOptSummary],
    *,
    enabled: bool = True,
) -> FeedOptimizationStats:
    """Aggregate per-operation feed optimization summaries into setup-level stats."""
    orig_total = round(sum(s.original_time_sec for s in op_summaries), 2)
    opt_total = round(sum(s.optimized_time_sec for s in op_summaries), 2)
    if not enabled:
        return FeedOptimizationStats(
            enabled=False,
            original_time_sec=orig_total,
            optimized_time_sec=orig_total,
            estimated_time_delta_sec=0.0,
        )
    peak_red = round(max((s.peak_engagement_reduction_pct for s in op_summaries), default=0.0), 1)
    ops_changed = sum(
        1
        for s in op_summaries
        if (s.corners_decelerated + s.arcs_compensated + s.air_cuts_accelerated + s.lead_moves_modulated) > 0
    )
    return FeedOptimizationStats(
        enabled=True,
        operations_optimized=ops_changed,
        corners_decelerated=sum(s.corners_decelerated for s in op_summaries),
        arcs_compensated=sum(s.arcs_compensated for s in op_summaries),
        air_cuts_accelerated=sum(s.air_cuts_accelerated for s in op_summaries),
        lead_moves_modulated=sum(s.lead_moves_modulated for s in op_summaries),
        original_time_sec=orig_total,
        optimized_time_sec=opt_total,
        estimated_time_delta_sec=round(opt_total - orig_total, 2),
        peak_engagement_reduction_pct=peak_red,
        per_operation=list(op_summaries),
    )


def optimize_setup_feedrates(
    setup_tp: SetupToolpath,
    setup: SetupSpec,
    project: ProjectSpec,
    config: Optional[FeedOptimizerConfig] = None,
) -> FeedOptimizationStats:
    """Optimize feedrates across all operations in a SetupToolpath and attach summary stats."""
    cfg = config if config is not None else project.feed_optimization
    if not cfg.enabled:
        orig_t = round(setup_tp.total_time_sec, 2)
        stats = FeedOptimizationStats(
            enabled=False,
            original_time_sec=orig_t,
            optimized_time_sec=orig_t,
            estimated_time_delta_sec=0.0,
        )
        setup_tp.feed_optimization = stats
        return stats

    tool_by_id = {t.id: t for t in project.tools}
    op_summaries: list[OperationFeedOptSummary] = []
    for op_tp in setup_tp.operations:
        tool = tool_by_id.get(op_tp.tool_id)
        if tool is None:
            continue
        op_summaries.append(optimize_operation_feedrates(op_tp, tool, cfg, setup=setup))

    stats = aggregate_feed_optimization_stats(op_summaries, enabled=True)
    setup_tp.feed_optimization = stats
    return stats


__all__ = [
    "FeedOptimizationStats",
    "FeedOptimizerConfig",
    "OperationFeedOptSummary",
    "aggregate_feed_optimization_stats",
    "optimize_operation_feedrates",
    "optimize_setup_feedrates",
]
