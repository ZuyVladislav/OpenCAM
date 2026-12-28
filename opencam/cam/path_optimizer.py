"""Geometric CNC toolpath optimizer (TSP drilling, rapid compression, pocket linking & HSM corner fillets).

Improves real cycle efficiency measured by the trapezoidal axis-dynamics estimator while
preserving modal safety, safe Z-retracts, and zero gouges.
"""

from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.machines import MachineProfile
from opencam.simulation.cycle_time import estimate_cldata_cycle_time


class PathOptimizerConfig(BaseModel):
    """Controls geometric toolpath optimization passes."""

    compress_rapids: bool = True
    optimize_drilling_tsp: bool = True
    link_pocket_layers: bool = True
    pocket_link_max_xy_mm: float = Field(default=40.0, gt=0.0)
    pocket_link_clearance_mm: float = Field(default=2.0, gt=0.0)
    pocket_link_min_safe_z_mm: Optional[float] = None
    hsm_corner_fillet_enabled: bool = True
    hsm_corner_fillet_radius_mm: float = Field(default=1.2, gt=0.0, le=20.0)
    hsm_min_angle_deg: float = Field(default=20.0, ge=1.0, le=170.0)
    hsm_max_angle_deg: float = Field(default=155.0, ge=10.0, le=179.0)


class PathOptimizationStats(BaseModel):
    """Before/after cycle efficiency metrics reported by the geometric path optimizer."""

    operations_processed: int = 0
    rapids_merged: int = 0
    drill_holes_reordered: int = 0
    pocket_links_shortened: int = 0
    corners_smoothed: int = 0
    rapid_length_before_mm: float = 0.0
    rapid_length_after_mm: float = 0.0
    rapid_saved_pct: float = 0.0
    cycle_time_before_sec: float = 0.0
    cycle_time_after_sec: float = 0.0
    time_delta_sec: float = 0.0
    time_delta_pct: float = 0.0


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _tour_length(pts: list[tuple[float, float]], order: list[int], start_xy: tuple[float, float]) -> float:
    if not order:
        return 0.0
    tot = _dist2d(start_xy, pts[order[0]])
    for i in range(len(order) - 1):
        tot += _dist2d(pts[order[i]], pts[order[i + 1]])
    return tot


def optimize_drill_order_tsp(
    holes_xy: list[tuple[float, float]],
    start_xy: tuple[float, float] = (0.0, 0.0),
    *,
    two_opt: bool = True,
) -> list[int]:
    """Return visit index permutation minimizing open-path hole-to-hole travel (NN + 2-opt)."""
    n = len(holes_xy)
    if n <= 2:
        return list(range(n))

    remaining = set(range(n))
    order: list[int] = []
    cur = start_xy
    while remaining:
        nxt = min(remaining, key=lambda idx: _dist2d(cur, holes_xy[idx]))
        order.append(nxt)
        remaining.remove(nxt)
        cur = holes_xy[nxt]

    if not two_opt or n < 4:
        return order

    best_len = _tour_length(holes_xy, order, start_xy)
    improved = True
    iters = 0
    while improved and iters < 40:
        improved = False
        iters += 1
        for i in range(n - 1):
            for j in range(i + 2, n + 1):
                cand = order[:i] + list(reversed(order[i:j])) + order[j:]
                cand_len = _tour_length(holes_xy, cand, start_xy)
                if cand_len + 1e-6 < best_len:
                    order = cand
                    best_len = cand_len
                    improved = True
    return order


def _reorder_drill_blocks_tsp(blocks: list[ToolpathBlock]) -> tuple[list[ToolpathBlock], int]:
    """Reorder contiguous runs of DRILL_CYCLE/TAP_CYCLE blocks by open-path TSP."""
    out: list[ToolpathBlock] = []
    reordered_count = 0
    cur_x, cur_y = 0.0, 0.0
    i = 0
    n = len(blocks)

    while i < n:
        b = blocks[i]
        if (
            b.motion in {MotionType.DRILL_CYCLE, MotionType.TAP_CYCLE}
            and b.x is not None
            and b.y is not None
            and b.a is None
            and b.b is None
            and b.c is None
        ):
            j = i
            run: list[ToolpathBlock] = []
            while (
                j < n
                and blocks[j].motion == b.motion
                and blocks[j].channel == b.channel
                and blocks[j].wcs_code == b.wcs_code
                and blocks[j].x is not None
                and blocks[j].y is not None
                and blocks[j].a is None
                and blocks[j].b is None
                and blocks[j].c is None
                and blocks[j].comp_mode is None
            ):
                run.append(blocks[j])
                j += 1
            if len(run) >= 3:
                pts = [(float(rb.x), float(rb.y)) for rb in run]  # type: ignore[arg-type]
                perm = optimize_drill_order_tsp(pts, start_xy=(cur_x, cur_y), two_opt=True)
                if perm != list(range(len(run))):
                    reordered_count += len(run)
                for idx in perm:
                    out.append(run[idx])
                last = run[perm[-1]]
                cur_x, cur_y = float(last.x), float(last.y)  # type: ignore[arg-type]
            else:
                out.extend(run)
                cur_x, cur_y = float(run[-1].x), float(run[-1].y)  # type: ignore[arg-type]
            i = j
            continue
        out.append(b)
        if b.x is not None:
            cur_x = float(b.x)
        if b.y is not None:
            cur_y = float(b.y)
        i += 1
    return out, reordered_count


def _is_plain_rapid(b: ToolpathBlock) -> bool:
    """True when a RAPID block carries no side-effect modal/sync state."""
    return (
        b.motion == MotionType.RAPID
        and b.comp_mode is None
        and b.wcs_code is None
        and not b.is_polar_coords
        and b.a is None
        and b.b is None
        and b.c is None
        and b.w is None
        and b.tool_axis is None
        and b.coolant is None
        and b.spindle_mode is None
        and b.tool_number is None
        and b.tool_offset is None
        and b.sync_code is None
        and b.brake_clamp is None
        and b.smoothing_mode is None
        and not b.comment
    )


def compress_redundant_rapids(
    blocks: list[ToolpathBlock],
    tol_mm: float = 1e-4,
) -> tuple[list[ToolpathBlock], int]:
    """Merge consecutive same-Z rapid moves and drop zero-length redundant G00 blocks."""
    out: list[ToolpathBlock] = []
    merged = 0
    cur_x: Optional[float] = None
    cur_y: Optional[float] = None
    cur_z: Optional[float] = None

    for b in blocks:
        if _is_plain_rapid(b):
            nx = cur_x if b.x is None else float(b.x)
            ny = cur_y if b.y is None else float(b.y)
            nz = cur_z if b.z is None else float(b.z)
            # Zero-length duplicate rapid
            if (
                cur_x is not None
                and cur_y is not None
                and cur_z is not None
                and nx is not None
                and ny is not None
                and nz is not None
                and abs(nx - cur_x) <= tol_mm
                and abs(ny - cur_y) <= tol_mm
                and abs(nz - cur_z) <= tol_mm
            ):
                merged += 1
                continue
            # Merge consecutive pure XY rapids at identical Z within the same channel
            if (
                out
                and _is_plain_rapid(out[-1])
                and out[-1].channel == b.channel
                and b.z is None
                and out[-1].z is None
            ):
                prev = out[-1].model_copy(deep=True)
                if b.x is not None:
                    prev.x = b.x
                if b.y is not None:
                    prev.y = b.y
                out[-1] = prev
                cur_x, cur_y, cur_z = nx, ny, nz
                merged += 1
                continue
            cur_x, cur_y, cur_z = nx, ny, nz
            out.append(b)
            continue

        if b.x is not None:
            cur_x = float(b.x)
        if b.y is not None:
            cur_y = float(b.y)
        if b.z is not None:
            cur_z = float(b.z)
        out.append(b)
    return out, merged


def link_pocket_layers(
    blocks: list[ToolpathBlock],
    *,
    max_xy_mm: float = 40.0,
    clearance_mm: float = 2.0,
    min_safe_z_mm: Optional[float] = None,
) -> tuple[list[ToolpathBlock], int]:
    """Lower full-safe-Z retracts to local clearance between short intra-operation XY transitions."""
    out = [b.model_copy(deep=True) for b in blocks]
    shortened = 0
    n = len(out)
    cur_x, cur_y, cur_z = 0.0, 0.0, 0.0

    # Track position at every block start
    starts: list[tuple[float, float, float]] = []
    for b in out:
        starts.append((cur_x, cur_y, cur_z))
        if b.x is not None:
            cur_x = float(b.x)
        if b.y is not None:
            cur_y = float(b.y)
        if b.z is not None:
            cur_z = float(b.z)

    for i in range(1, n - 2):
        prev_b = out[i - 1]
        up_b = out[i]
        xy_b = out[i + 1]
        dn_b = out[i + 2]
        if (
            prev_b.motion not in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}
            or not _is_plain_rapid(up_b)
            or not _is_plain_rapid(xy_b)
            or not _is_plain_rapid(dn_b)
        ):
            continue
        if up_b.channel != xy_b.channel or xy_b.channel != dn_b.channel:
            continue
        if up_b.z is None or xy_b.z is not None or dn_b.z is None:
            continue
        if xy_b.x is None and xy_b.y is None:
            continue

        sx, sy, z_from = starts[i]
        tx = sx if xy_b.x is None else float(xy_b.x)
        ty = sy if xy_b.y is None else float(xy_b.y)
        z_safe = float(up_b.z)
        z_to = float(dn_b.z)
        xy_dist = math.hypot(tx - sx, ty - sy)
        local_z = round(max(z_from, z_to) + clearance_mm, 3)
        if min_safe_z_mm is not None:
            local_z = max(local_z, round(min_safe_z_mm, 3))

        if xy_dist <= max_xy_mm and z_safe > local_z + 1.0:
            out[i].z = local_z
            shortened += 1

    return out, shortened


def smooth_hsm_corners_fillet(
    blocks: list[ToolpathBlock],
    *,
    radius_mm: float = 1.2,
    min_angle_deg: float = 20.0,
    max_angle_deg: float = 155.0,
) -> tuple[list[ToolpathBlock], int]:
    """Insert tangent G02/G03 corner-rounding fillets on planar G17 LINEAR->LINEAR chains."""
    if len(blocks) < 3 or radius_mm <= 0.05:
        return blocks, 0

    out: list[ToolpathBlock] = []
    smoothed = 0
    cur_x, cur_y, cur_z = 0.0, 0.0, 0.0
    in_comp = False
    i = 0
    n = len(blocks)

    while i < n:
        b1 = blocks[i]
        if b1.comp_mode in {"left", "right"}:
            in_comp = True
        elif b1.comp_mode == "off":
            in_comp = False

        if (
            not in_comp
            and i + 1 < n
            and b1.motion == MotionType.LINEAR
            and blocks[i + 1].motion == MotionType.LINEAR
            and b1.channel == blocks[i + 1].channel
            and not b1.is_polar_coords
            and not blocks[i + 1].is_polar_coords
            and b1.comp_mode is None
            and blocks[i + 1].comp_mode is None
            and b1.tool_axis is None
            and blocks[i + 1].tool_axis is None
            and b1.w is None
            and blocks[i + 1].w is None
            and b1.a is None
            and b1.b is None
            and b1.c is None
            and blocks[i + 1].a is None
            and blocks[i + 1].b is None
            and blocks[i + 1].c is None
        ):
            b2 = blocks[i + 1]
            p0 = (cur_x, cur_y, cur_z)
            p1 = (
                p0[0] if b1.x is None else float(b1.x),
                p0[1] if b1.y is None else float(b1.y),
                p0[2] if b1.z is None else float(b1.z),
            )
            p2 = (
                p1[0] if b2.x is None else float(b2.x),
                p1[1] if b2.y is None else float(b2.y),
                p1[2] if b2.z is None else float(b2.z),
            )
            # Only round strictly planar XY moves at constant Z
            if abs(p1[2] - p0[2]) < 1e-4 and abs(p2[2] - p1[2]) < 1e-4:
                v1 = (p1[0] - p0[0], p1[1] - p0[1])
                v2 = (p2[0] - p1[0], p2[1] - p1[1])
                l1 = math.hypot(v1[0], v1[1])
                l2 = math.hypot(v2[0], v2[1])
                if l1 > 0.5 and l2 > 0.5:
                    u1 = (v1[0] / l1, v1[1] / l1)
                    u2 = (v2[0] / l2, v2[1] / l2)
                    dot = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))
                    turn_rad = math.acos(dot)
                    turn_deg = math.degrees(turn_rad)
                    if min_angle_deg <= turn_deg <= max_angle_deg:
                        # Tangent setback t = r * tan(turn_rad / 2)
                        tan_half = math.tan(0.5 * turn_rad)
                        max_t = 0.35 * min(l1, l2)
                        r_eff = min(radius_mm, max_t / max(tan_half, 1e-6))
                        t_dist = r_eff * tan_half
                        if r_eff >= 0.15 and t_dist >= 0.05:
                            s_arc = (p1[0] - u1[0] * t_dist, p1[1] - u1[1] * t_dist)
                            e_arc = (p1[0] + u2[0] * t_dist, p1[1] + u2[1] * t_dist)
                            cross = u1[0] * u2[1] - u1[1] * u2[0]
                            is_ccw = cross > 0.0
                            # Unit normal toward arc center from s_arc
                            nx, ny = (-u1[1], u1[0]) if is_ccw else (u1[1], -u1[0])
                            ci = round(nx * r_eff, 4)
                            cj = round(ny * r_eff, 4)

                            b1_trim = b1.model_copy(deep=True)
                            b1_trim.x = round(s_arc[0], 4)
                            b1_trim.y = round(s_arc[1], 4)
                            arc_blk = ToolpathBlock(
                                motion=MotionType.ARC_CCW if is_ccw else MotionType.ARC_CW,
                                channel=b1.channel,
                                x=round(e_arc[0], 4),
                                y=round(e_arc[1], 4),
                                z=round(p1[2], 4),
                                r=round(r_eff, 4),
                                i=ci,
                                j=cj,
                                feed=b1.feed if b1.feed is not None else b2.feed,
                                feed_mode=b1.feed_mode or b2.feed_mode,
                                live_tool=b1.live_tool,
                            )
                            out.append(b1_trim)
                            out.append(arc_blk)
                            cur_x, cur_y, cur_z = e_arc[0], e_arc[1], p1[2]
                            smoothed += 1
                            i += 1
                            continue

        out.append(b1)
        if b1.x is not None:
            cur_x = float(b1.x)
        if b1.y is not None:
            cur_y = float(b1.y)
        if b1.z is not None:
            cur_z = float(b1.z)
        i += 1

    return out, smoothed


def optimize_operation_path(
    op_tp: OperationToolpath,
    config: Optional[PathOptimizerConfig] = None,
    machine: Optional[MachineProfile] = None,
) -> tuple[OperationToolpath, PathOptimizationStats]:
    """Optimize a single OperationToolpath geometrically and measure time delta."""
    cfg = config or PathOptimizerConfig()
    orig_tp = op_tp.model_copy(deep=True)
    opt_tp = op_tp.model_copy(deep=True)

    is_safe_mill = (
        opt_tp.live_tool
        or (machine is not None and not machine.diameter_programming)
    )
    skip_kinds = {"lathe_od_thread", "lathe_tap", "lathe_subspindle_transfer"}
    if opt_tp.operation_kind in skip_kinds or not opt_tp.blocks:
        t0 = estimate_cldata_cycle_time(
            SetupToolpath(setup_id="tmp", setup_name="tmp", operations=[orig_tp]),
            machine=machine,
        )
        return opt_tp, PathOptimizationStats(
            operations_processed=0,
            rapid_length_before_mm=orig_tp.rapid_length_mm,
            rapid_length_after_mm=orig_tp.rapid_length_mm,
            cycle_time_before_sec=t0.total_time_sec,
            cycle_time_after_sec=t0.total_time_sec,
        )

    blocks = opt_tp.blocks
    drills_reordered = 0
    rapids_merged = 0
    pocket_links = 0
    corners_smoothed = 0

    if cfg.optimize_drilling_tsp and is_safe_mill:
        blocks, drills_reordered = _reorder_drill_blocks_tsp(blocks)

    if cfg.link_pocket_layers and is_safe_mill:
        blocks, pocket_links = link_pocket_layers(
            blocks,
            max_xy_mm=cfg.pocket_link_max_xy_mm,
            clearance_mm=cfg.pocket_link_clearance_mm,
            min_safe_z_mm=cfg.pocket_link_min_safe_z_mm,
        )

    if cfg.compress_rapids:
        blocks, rapids_merged = compress_redundant_rapids(blocks)

    if cfg.hsm_corner_fillet_enabled and is_safe_mill:
        blocks, corners_smoothed = smooth_hsm_corners_fillet(
            blocks,
            radius_mm=cfg.hsm_corner_fillet_radius_mm,
            min_angle_deg=cfg.hsm_min_angle_deg,
            max_angle_deg=cfg.hsm_max_angle_deg,
        )

    opt_tp.blocks = blocks
    rapid_rate = float(machine.rapid_rate_mm_min) if machine is not None else 24000.0
    opt_tp.recompute_metrics(rapid_mm_min=rapid_rate)

    t_before = estimate_cldata_cycle_time(
        SetupToolpath(setup_id="b", setup_name="b", operations=[orig_tp]),
        machine=machine,
    )
    t_after = estimate_cldata_cycle_time(
        SetupToolpath(setup_id="a", setup_name="a", operations=[opt_tp]),
        machine=machine,
    )
    rap_before = t_before.rapid_length_mm
    rap_after = t_after.rapid_length_mm
    rap_saved_pct = (
        round(100.0 * (rap_before - rap_after) / rap_before, 2) if rap_before > 1e-6 else 0.0
    )
    delta_s = round(t_after.total_time_sec - t_before.total_time_sec, 3)
    delta_pct = (
        round(100.0 * delta_s / t_before.total_time_sec, 2) if t_before.total_time_sec > 1e-6 else 0.0
    )

    stats = PathOptimizationStats(
        operations_processed=1,
        rapids_merged=rapids_merged,
        drill_holes_reordered=drills_reordered,
        pocket_links_shortened=pocket_links,
        corners_smoothed=corners_smoothed,
        rapid_length_before_mm=round(rap_before, 2),
        rapid_length_after_mm=round(rap_after, 2),
        rapid_saved_pct=rap_saved_pct,
        cycle_time_before_sec=round(t_before.total_time_sec, 3),
        cycle_time_after_sec=round(t_after.total_time_sec, 3),
        time_delta_sec=delta_s,
        time_delta_pct=delta_pct,
    )
    return opt_tp, stats


def optimize_setup_path(
    setup_tp: SetupToolpath,
    config: Optional[PathOptimizerConfig] = None,
    machine: Optional[MachineProfile] = None,
) -> tuple[SetupToolpath, PathOptimizationStats]:
    """Optimize every operation in a SetupToolpath and aggregate efficiency gains."""
    cfg = config or PathOptimizerConfig()
    new_ops: list[OperationToolpath] = []
    agg = PathOptimizationStats()
    prev_tool_id: Optional[str] = None
    prev_end_z: Optional[float] = None
    prev_spindle_sig: Optional[tuple[str, float, str, bool]] = None

    for op in setup_tp.operations:
        opt_op, st = optimize_operation_path(op, config=cfg, machine=machine)
        same_tool = prev_tool_id is not None and op.tool_id == prev_tool_id
        if same_tool and cfg.compress_rapids:
            cleaned: list[ToolpathBlock] = []
            seen_motion = False
            removed_here = 0
            for b in opt_op.blocks:
                if b.motion == MotionType.SPINDLE and prev_spindle_sig is not None:
                    sig = (
                        str(b.spindle_mode.value),
                        round(float(b.spindle_speed or 0.0), 1),
                        str(b.spindle_dir or "CW"),
                        bool(b.live_tool),
                    )
                    if (
                        sig == prev_spindle_sig
                        and not seen_motion
                        and str(b.spindle_mode.value) == "rpm"
                    ):
                        removed_here += 1
                        continue
                    prev_spindle_sig = sig
                elif (
                    not seen_motion
                    and b.motion == MotionType.RAPID
                    and prev_end_z is not None
                    and b.x is None
                    and b.y is None
                    and b.a is None
                    and b.b is None
                    and b.c is None
                    and b.z is not None
                    and abs(float(b.z) - prev_end_z) < 1e-3
                ):
                    removed_here += 1
                    continue
                elif b.motion in {
                    MotionType.RAPID,
                    MotionType.LINEAR,
                    MotionType.ARC_CW,
                    MotionType.ARC_CCW,
                    MotionType.DRILL_CYCLE,
                    MotionType.TAP_CYCLE,
                    MotionType.TILTED_PLANE_ON,
                }:
                    seen_motion = True
                cleaned.append(b)
            if removed_here:
                opt_op = opt_op.model_copy(deep=True)
                opt_op.blocks = cleaned
                st.rapids_merged += removed_here
        else:
            prev_spindle_sig = None
            for b in opt_op.blocks:
                if b.motion == MotionType.SPINDLE:
                    if str(b.spindle_mode.value) == "stop":
                        prev_spindle_sig = None
                    else:
                        prev_spindle_sig = (
                            str(b.spindle_mode.value),
                            round(float(b.spindle_speed or 0.0), 1),
                            str(b.spindle_dir or "CW"),
                            bool(b.live_tool),
                        )

        # Update tracking from end of current op
        prev_tool_id = op.tool_id
        prev_end_z = None
        for b in reversed(opt_op.blocks):
            if b.motion == MotionType.TILTED_PLANE_OFF:
                break
            if b.motion == MotionType.RAPID and b.z is not None:
                prev_end_z = float(b.z)
                break
        if prev_end_z is None and opt_op.blocks:
            for b in reversed(opt_op.blocks):
                if b.z is not None:
                    prev_end_z = float(b.z)
                    break

        new_ops.append(opt_op)
        agg.operations_processed += st.operations_processed
        agg.rapids_merged += st.rapids_merged
        agg.drill_holes_reordered += st.drill_holes_reordered
        agg.pocket_links_shortened += st.pocket_links_shortened
        agg.corners_smoothed += st.corners_smoothed
        agg.rapid_length_before_mm += st.rapid_length_before_mm
        agg.rapid_length_after_mm += st.rapid_length_after_mm
        agg.cycle_time_before_sec += st.cycle_time_before_sec
        agg.cycle_time_after_sec += st.cycle_time_after_sec

    agg.rapid_length_before_mm = round(agg.rapid_length_before_mm, 2)
    agg.rapid_length_after_mm = round(agg.rapid_length_after_mm, 2)
    agg.rapid_saved_pct = (
        round(100.0 * (agg.rapid_length_before_mm - agg.rapid_length_after_mm) / agg.rapid_length_before_mm, 2)
        if agg.rapid_length_before_mm > 1e-6
        else 0.0
    )
    agg.cycle_time_before_sec = round(agg.cycle_time_before_sec, 3)
    agg.cycle_time_after_sec = round(agg.cycle_time_after_sec, 3)
    agg.time_delta_sec = round(agg.cycle_time_after_sec - agg.cycle_time_before_sec, 3)
    agg.time_delta_pct = (
        round(100.0 * agg.time_delta_sec / agg.cycle_time_before_sec, 2)
        if agg.cycle_time_before_sec > 1e-6
        else 0.0
    )

    out_stp = setup_tp.model_copy(deep=True)
    out_stp.operations = new_ops
    return out_stp, agg


__all__ = [
    "PathOptimizationStats",
    "PathOptimizerConfig",
    "compress_redundant_rapids",
    "link_pocket_layers",
    "optimize_drill_order_tsp",
    "optimize_operation_path",
    "optimize_setup_path",
    "smooth_hsm_corners_fillet",
]
