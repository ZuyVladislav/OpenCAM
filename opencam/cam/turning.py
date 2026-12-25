"""Clean-room CNC Turning CAM toolpath generator (facing, roughing, finishing, boring, grooving, threading, drilling)."""

from __future__ import annotations

import math
from typing import Any

from opencam.models.cldata import (
    CoolantMode,
    CycleDrillData,
    CycleRoughTurnData,
    CycleTapData,
    CycleThreadData,
    MotionType,
    OperationToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import CuttingConditions, ToolSpec, compute_cutting_conditions


def _filter_no_plunge_profile(
    profile: list[tuple[float, float]],
    lead_angle_deg: float = 95.0,
    clearance_angle_deg: float = 5.0,
) -> list[tuple[float, float]]:
    """Prevent turning insert back-edge gouging by bridging recessed grooves steeper than insert clearance."""
    if len(profile) <= 2:
        return list(profile)
    pts = sorted(profile, key=lambda p: p[1], reverse=True)
    max_back_slope = math.tan(math.radians(max(clearance_angle_deg, 2.0)))
    filtered: list[tuple[float, float]] = [pts[0]]
    running_max_r = pts[0][0]
    for r, z in pts[1:]:
        dz = abs(filtered[-1][1] - z)
        if r >= running_max_r - 1e-4:
            filtered.append((r, z))
            running_max_r = r
        else:
            clamped_r = max(r, running_max_r - dz * max_back_slope)
            filtered.append((round(clamped_r, 3), z))
    return filtered


def _interp_profile_radius(profile: list[tuple[float, float]], z_query: float) -> float:
    """Evaluate outer radius R(z) on a piecewise-linear profile sorted from high Z (0) to low Z (<0)."""
    if not profile:
        return 0.0
    pts = sorted(profile, key=lambda p: p[1], reverse=True)  # descending Z: 0.0 -> -60.0
    if z_query >= pts[0][1]:
        return pts[0][0]
    if z_query <= pts[-1][1]:
        return pts[-1][0]
    for i in range(len(pts) - 1):
        r0, z0 = pts[i]
        r1, z1 = pts[i + 1]
        if z0 >= z_query >= z1:
            if abs(z0 - z1) < 1e-9:
                return max(r0, r1)
            t = (z0 - z_query) / (z0 - z1)
            return r0 + t * (r1 - r0)
    return pts[-1][0]


def _profile_z_for_radius(
    profile: list[tuple[float, float]],
    target_r: float,
    z_start: float,
    z_min_limit: float,
) -> float:
    """Find the deepest Z >= z_min_limit that a longitudinal cut at radius target_r can travel before hitting profile."""
    pts = sorted(profile, key=lambda p: p[1], reverse=True)
    # Walk from z_start downward along profile segments
    z_stop = z_min_limit
    for i in range(len(pts) - 1):
        r0, z0 = pts[i]
        r1, z1 = pts[i + 1]
        if z0 < z_min_limit and z1 < z_min_limit:
            continue
        if r0 >= target_r - 1e-6:
            return max(z_min_limit, min(z_start, z0))
        if r1 >= target_r - 1e-6:
            if abs(r1 - r0) < 1e-9:
                z_hit = z1
            else:
                frac = (target_r - r0) / (r1 - r0)
                z_hit = z0 + frac * (z1 - z0)
            return max(z_min_limit, min(z_start, z_hit))
    return z_stop


def _turning_header_blocks(
    op: OperationSpec,
    tool: ToolSpec,
    cond: CuttingConditions,
    same_tool_as_prev: bool = False,
) -> list[ToolpathBlock]:
    blocks: list[ToolpathBlock] = [
        ToolpathBlock(motion=MotionType.COMMENT, comment=op.name),
    ]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=False,
                feed_mode=cond.feed_mode,
                comment=tool.comment or tool.name,
            )
        )
    if cond.use_css:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.SPINDLE,
                spindle_mode=SpindleMode.CSS,
                spindle_speed=cond.surface_speed_m_min,
                max_rpm=cond.max_rpm,
                spindle_dir=cond.spindle_dir,
            )
        )
    else:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.SPINDLE,
                spindle_mode=SpindleMode.RPM,
                spindle_speed=float(cond.rpm),
                max_rpm=cond.max_rpm,
                spindle_dir=cond.spindle_dir,
            )
        )
    return blocks


def generate_face_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Multi-pass CNC facing operation down to Z=0.0 with center nose-radius overtravel."""
    params = op.params
    stock_r = float(params.get("stock_radius", setup.stock.diameter / 2.0))
    z_stock = float(params.get("z_start", setup.stock.face_allowance))
    z_target = float(params.get("z_target", 0.0))
    step_z = float(params.get("step_z", 1.2))
    x_clearance = float(params.get("x_clearance", 2.8))
    z_clearance = float(params.get("z_clearance", 3.1))
    overtravel_r = -max(0.24, tool.nose_radius * 0.6)

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, stock_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    x_safe = round(stock_r + x_clearance, 3)
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=x_safe, z=round(z_clearance, 3)))

    # Determine facing Z passes
    z_levels: list[float] = []
    if z_stock <= z_target + 1e-4:
        z_levels = [z_target]
    else:
        cur = z_stock
        while cur - step_z > z_target + 0.05:
            cur = round(cur - step_z, 3)
            z_levels.append(cur)
        z_levels.append(round(z_target, 3))

    first = True
    for zl in z_levels:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=zl))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(overtravel_r, 3),
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=round(zl + 2.8, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_clearance, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=x_safe))
        first = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_od_rough_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """OD longitudinal rough turning: either explicit step-down passes or canned G71 cycle."""
    params = op.params
    stock_r = float(params.get("stock_radius", setup.stock.diameter / 2.0))
    raw_profile: list[list[float]] = params.get("profile", [])
    profile = [(float(p[0]), float(p[1])) for p in raw_profile]
    if not profile:
        # Fallback simple step profile
        profile = [(13.5, 0.0), (13.5, -19.0), (18.5, -19.0), (18.5, -27.0)]

    ap = float(params.get("depth_of_cut", 1.0))
    allow_r = float(params.get("allowance_x", 0.3))
    allow_z = float(params.get("allowance_z", 0.15))
    z_start = float(params.get("z_start", 1.0))
    z_min_limit = float(params.get("z_min_limit", min(p[1] for p in profile)))
    retract = float(params.get("retract", 0.6))
    use_g71 = bool(params.get("use_g71", False))

    # Build offset roughing profile (radial + allow_r, axial + allow_z)
    no_plunge = bool(params.get("no_plunge", True))
    base_profile = (
        _filter_no_plunge_profile(profile, tool.lead_angle_deg, tool.clearance_angle_deg)
        if no_plunge
        else profile
    )
    offset_profile = [(round(r + allow_r, 3), round(min(0.3, z + allow_z), 3)) for r, z in base_profile]
    min_r = min(p[0] for p in offset_profile)

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, stock_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    if use_g71:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=round(stock_r + 1.0, 3),
                z=round(z_start, 3),
                coolant=CoolantMode.FLOOD,
            )
        )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ROUGH_CYCLE,
                rough_cycle=CycleRoughTurnData(
                    depth_of_cut=ap,
                    retract=retract,
                    allowance_x=allow_r * 2.0,
                    allowance_z=allow_z,
                    feed=cond.feed_per_rev,
                    profile_points=profile,
                ),
            )
        )
    else:
        cur_r = stock_r
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=round(stock_r + 0.5, 3),
                z=round(z_start, 3),
            )
        )
        first = True
        while cur_r > min_r + 0.05:
            next_r = max(min_r, round(cur_r - ap, 3))
            z_hit = _profile_z_for_radius(offset_profile, next_r, z_start, z_min_limit)
            if z_hit < z_start - 0.1:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=next_r))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=round(z_hit, 3),
                        feed=cond.feed_per_rev if first else None,
                        coolant=CoolantMode.FLOOD if first else None,
                    )
                )
                # Step out to previous pass radius + 45deg relief retract
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(cur_r, 3)))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(cur_r + retract * 0.5, 3),
                        z=round(z_hit + retract * 0.5, 3),
                    )
                )
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_start, 3)))
                first = False
            cur_r = next_r

        # Semi-finish contouring pass along offset profile
        p0 = offset_profile[0]
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(max(0.0, p0[0] - 0.5), 3), z=round(z_start, 3)))
        for idx, (pr, pz) in enumerate(offset_profile):
            if pz < z_min_limit - 0.01:
                pz = z_min_limit
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(pr, 3),
                    z=round(pz, 3),
                    feed=cond.feed_per_rev if (first and idx == 0) else None,
                    coolant=CoolantMode.FLOOD if (first and idx == 0) else None,
                )
            )
        # Clear out radially
        last_r, last_z = offset_profile[-1]
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(max(last_r, stock_r) + 0.5, 3),
                z=round(max(last_z, z_min_limit), 3),
            )
        )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_od_finish_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """OD finish contour turning supporting linear chamfers and G02/G03 fillet arcs."""
    params = op.params
    raw_profile: list[Any] = params.get("profile", [])
    if not raw_profile:
        raw_profile = [[9.0, 0.0], [11.8, 0.0], [13.5, -1.7], [13.5, -19.0], [18.5, -19.0]]
    z_min_limit = float(params.get("z_min_limit", -1000.0))
    use_tnrc = bool(params.get("use_tnrc", False))
    no_plunge = bool(params.get("no_plunge", True))

    if no_plunge and raw_profile and not isinstance(raw_profile[0], dict):
        tuples = [(float(p[0]), float(p[1])) for p in raw_profile]
        raw_profile = [[r, z] for r, z in _filter_no_plunge_profile(tuples, tool.lead_angle_deg, tool.clearance_angle_deg)]

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, setup.stock.diameter)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    first_pt = raw_profile[0]
    r0 = float(first_pt["r"]) if isinstance(first_pt, dict) else float(first_pt[0])
    z0 = float(first_pt["z"]) if isinstance(first_pt, dict) else float(first_pt[1])
    blocks.append(
        ToolpathBlock(
            motion=MotionType.RAPID,
            x=round(max(0.0, r0 - 1.5), 3),
            z=round(z0 + 2.0, 3),
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(r0, 3),
            z=round(z0, 3),
            feed=cond.feed_per_rev,
            coolant=CoolantMode.FLOOD,
            comp_mode="right" if use_tnrc else None,
        )
    )

    last_r, last_z = r0, z0
    for item in raw_profile[1:]:
        if isinstance(item, dict):
            pr = float(item["r"])
            pz = max(float(item["z"]), z_min_limit)
            arc = item.get("arc")
            arc_r = item.get("arc_r")
            if arc in {"cw", "ccw"} and arc_r:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.ARC_CW if arc == "cw" else MotionType.ARC_CCW,
                        x=round(pr, 3),
                        z=round(pz, 3),
                        r=round(float(arc_r), 3),
                    )
                )
            else:
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(pr, 3), z=round(pz, 3)))
        else:
            pr = float(item[0])
            pz = max(float(item[1]), z_min_limit)
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(pr, 3), z=round(pz, 3)))
        last_r, last_z = pr, pz

    # Safe angular lead-out (cancel G42/G41 with G40 when TNRC was active)
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(last_r + 2.0, 3),
            z=round(last_z - 1.0, 3),
            comp_mode="off" if use_tnrc else None,
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_id_bore_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Internal boring rough + finish operation (cylindrical and tapered ID bores)."""
    params = op.params
    pilot_r = float(params.get("pilot_diameter", 10.0)) / 2.0
    target_r = float(params.get("target_diameter", 18.0)) / 2.0
    z_start = float(params.get("z_start", 0.0))
    z_end = float(params.get("z_end", -15.5))
    cone_bottom_r = float(params.get("cone_bottom_diameter", target_r * 2.0)) / 2.0
    cone_z_end = float(params.get("cone_z_end", z_end))
    ap = float(params.get("depth_of_cut", 1.0))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, target_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(pilot_r, 3), z=round(z_start + 3.0, 3)))

    cur_r = pilot_r
    first = True
    while cur_r < target_r - 0.15:
        next_r = min(target_r - 0.15, round(cur_r + ap, 3))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=next_r))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=round(z_end, 3),
                feed=cond.feed_per_rev if first else None,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(max(pilot_r, next_r - 0.6), 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_start + 2.0, 3)))
        first = False
        cur_r = next_r

    # Final ID finish pass including optional internal cone
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(target_r, 3), z=round(z_start + 2.0, 3)))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(target_r, 3),
            z=round(z_end, 3),
            feed=round(cond.feed_per_rev * 0.75, 3),
            coolant=CoolantMode.FLOOD if first else None,
        )
    )
    if abs(cone_z_end - z_end) > 0.1:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(cone_bottom_r, 3),
                z=round(cone_z_end, 3),
            )
        )
    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(max(0.5, cone_bottom_r - 0.5), 3)))
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_start + 3.0, 3)))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_od_groove_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Multi-plunge OD grooving with stepover and wall cleanup."""
    params = op.params
    z_start = float(params.get("z_start", -15.8))
    z_end = float(params.get("z_end", -19.0))
    outer_r = float(params.get("outer_diameter", 27.0)) / 2.0
    bottom_r = float(params.get("bottom_diameter", 24.8)) / 2.0
    stock_r = float(params.get("stock_radius", setup.stock.diameter / 2.0))
    ins_w = max(tool.width, 0.5)
    step_z = float(params.get("step_z", round(ins_w * 0.82, 3)))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, outer_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    z_hi = max(z_start, z_end)
    z_lo = min(z_start, z_end)
    groove_w = z_hi - z_lo
    safe_r = round(max(stock_r, outer_r) + 1.0, 3)

    # Plunge Z coordinates (tool reference at left/front edge of insert)
    z_first = round(z_hi - ins_w, 3) if groove_w >= ins_w else round(z_lo, 3)
    plunges: list[float] = [max(z_lo, z_first)]
    cur_z = plunges[0]
    while cur_z - step_z > z_lo + 0.05:
        cur_z = round(cur_z - step_z, 3)
        plunges.append(cur_z)
    if abs(plunges[-1] - z_lo) > 0.05:
        plunges.append(round(z_lo, 3))

    first = True
    for zp in plunges:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r, z=zp))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(outer_r + 0.5, 3)))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(bottom_r, 3),
                feed=cond.feed_per_rev if first else None,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(bottom_r + 0.3, 3), z=round(zp + 0.2, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r))
        first = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_od_thread_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """External metric/imperial thread turning with constant chip-area degressive passes (G32 or G76)."""
    params = op.params
    major_d = float(params.get("major_diameter", 27.0))
    pitch = float(params.get("pitch", 1.5))
    z_start = float(params.get("z_start", 1.5))
    z_end = float(params.get("z_end", -15.8))
    # ISO 68-1 external thread radial depth h3 = 0.6134 * P
    thread_depth = float(params.get("thread_depth", round(0.6134 * pitch, 3)))
    first_cut = float(params.get("first_cut", round(min(0.32, thread_depth * 0.34), 3)))
    min_cut = float(params.get("min_cut", 0.05))
    spring_passes = int(params.get("spring_passes", 2))
    use_g76 = bool(params.get("use_g76", False))
    retract_r = round(major_d / 2.0 + 1.8, 3)

    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        major_d,
        feed_override=pitch,
        rpm_override=int(params.get("rpm", 1000)),
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    minor_d = round(major_d - 2.0 * thread_depth, 3)
    if use_g76:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r, z=round(z_start, 3), coolant=CoolantMode.FLOOD))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.THREAD_PASS,
                thread_cycle=CycleThreadData(
                    pitch=pitch,
                    major_diameter=major_d,
                    minor_diameter=minor_d,
                    z_start=z_start,
                    z_end=z_end,
                    depth=thread_depth,
                    first_cut=first_cut,
                    min_cut=min_cut,
                    spring_passes=spring_passes,
                    thread_angle_deg=tool.thread_angle_deg,
                    use_g76=True,
                ),
            )
        )
    else:
        # Degressive constant-area pass schedule: cumulative depth a_k = a_1 * sqrt(k)
        depths: list[float] = []
        cum = 0.0
        k = 1
        while cum < thread_depth - 1e-4:
            target = first_cut * math.sqrt(k)
            inc = max(min_cut, target - cum)
            cum = min(thread_depth, round(cum + inc, 3))
            depths.append(cum)
            k += 1
            if k > 24:
                break
        for _ in range(spring_passes):
            depths.append(round(thread_depth, 3))

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r, z=round(z_start, 3)))
        first = True
        for d_val in depths:
            pass_r = round(major_d / 2.0 - d_val, 3)
            # Flank infeed Z offset (modified flank 29.5 deg)
            z_flank = round(z_start - (thread_depth - d_val) * 0.05, 3)
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=pass_r))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.THREAD_PASS,
                    z=round(z_end, 3),
                    feed=pitch,
                    coolant=CoolantMode.FLOOD if first else None,
                )
            )
            # 45-deg synchronized pull-out chamfer above major diameter before rapid retract
            pullout_r = round(major_d / 2.0 + 0.8, 3)
            pullout_dz = round(max(0.5, pullout_r - pass_r), 3)
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.THREAD_PASS,
                    x=pullout_r,
                    z=round(z_end - pullout_dz * 0.5, 3),
                    feed=pitch,
                )
            )
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_flank))
            first = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_drill_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Axial CNC drilling cycle (G83 peck drilling / CYCLE83) with optional tip breakthrough."""
    params = op.params
    z_bottom = float(params.get("z_bottom", -25.0))
    if params.get("add_tip_compensation", False):
        z_bottom = round(z_bottom - tool.tip_height - 1.0, 3)
    r_plane = float(params.get("r_plane", 10.0))
    peck_q = float(params.get("peck_q", round(max(2.0, tool.diameter * 0.8), 2)))
    hole_x = float(params.get("x", 0.0))
    hole_y = float(params.get("y", 0.0))
    use_peck = bool(params.get("peck", True))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    blocks.append(
        ToolpathBlock(
            motion=MotionType.RAPID,
            x=round(hole_x, 3),
            y=round(hole_y, 3) if hole_y != 0.0 else None,
            z=round(r_plane, 3),
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.DRILL_CYCLE,
            x=round(hole_x, 3),
            y=round(hole_y, 3) if hole_y != 0.0 else None,
            z=round(z_bottom, 3),
            coolant=CoolantMode.FLOOD,
            drill_cycle=CycleDrillData(
                z_bottom=round(z_bottom, 3),
                r_plane=round(r_plane, 3),
                peck_q=round(peck_q, 3),
                feed=cond.feed_per_rev if cond.feed_mode == "G99" else cond.feed_per_min,
                retract_mode="chip_breaking" if use_peck else "simple",
            ),
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_parting_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Cutoff / parting operation with reduced core feed near centerline and nose overtravel."""
    params = op.params
    z_cut = float(params.get("z_cut", -(setup.wcs.part_z_length + tool.width)))
    outer_r = float(params.get("outer_diameter", setup.stock.diameter)) / 2.0
    core_r = float(params.get("core_diameter", 6.0)) / 2.0
    retract_r = round(outer_r + 2.0, 3)
    overtravel_r = -max(0.3, tool.nose_radius * 1.5)

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, outer_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r, z=round(z_cut, 3)))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(core_r, 3),
            feed=cond.feed_per_rev,
            coolant=CoolantMode.FLOOD,
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(overtravel_r, 3),
            feed=round(max(0.03, cond.feed_per_rev * 0.5), 3),
        )
    )
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_tap_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Rigid axial tapping cycle (G84 / CYCLE84) with synchronized pitch feed."""
    params = op.params
    pitch = float(params.get("pitch", tool.default_feed))
    z_bottom = float(params.get("z_bottom", -18.0))
    r_plane = float(params.get("r_plane", 5.0))
    rpm = int(params.get("rpm", 450))
    right_hand = bool(params.get("right_hand", True))

    cond = op.cutting or compute_cutting_conditions(
        tool, setup.stock.material, tool.diameter, feed_override=pitch, rpm_override=rpm
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=0.0, z=round(r_plane, 3)))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.TAP_CYCLE,
            x=0.0,
            z=round(z_bottom, 3),
            coolant=CoolantMode.FLOOD,
            tap_cycle=CycleTapData(
                z_bottom=round(z_bottom, 3),
                r_plane=round(r_plane, 3),
                pitch=round(pitch, 3),
                rpm=rpm,
                right_hand=right_hand,
            ),
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_radial_drill_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Radial live-tool drilling on OD at indexed C-axis angles with spindle brake clamp."""
    params = op.params
    z_pos = float(params.get("z_pos", -20.0))
    outer_r = float(params.get("outer_diameter", setup.stock.diameter)) / 2.0
    depth = float(params.get("depth", 8.0))
    angles = [float(a) for a in params.get("angles_deg", [0.0, 90.0, 180.0, 270.0])]
    rpm = int(params.get("rpm", 2500))
    feed_mm_min = float(params.get("feed", 180.0))

    r_safe = round(outer_r + 4.0, 3)
    r_bottom = round(max(1.0, outer_r - depth), 3)

    blocks: list[ToolpathBlock] = [
        ToolpathBlock(motion=MotionType.COMMENT, comment=op.name),
    ]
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
            spindle_mode=SpindleMode.LIVE,
            spindle_speed=float(rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    first = True
    for ang in angles:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.C_INDEX,
                c=round(ang, 3),
                brake_clamp=True,
                live_tool=True,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_safe, z=round(z_pos, 3), live_tool=True))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=r_bottom,
                feed=feed_mm_min if first else None,
                coolant=CoolantMode.FLOOD if first else None,
                live_tool=True,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_safe, live_tool=True))
        blocks.append(ToolpathBlock(motion=MotionType.C_INDEX, brake_clamp=False, live_tool=True))
        first = False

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
