"""5-Axis (3+2 indexed, continuous RTCP surface & swarf) and Multi-Channel (2-turret + sub-spindle) CAM engine."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import trimesh

from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineProfile
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import ToolSpec, compute_cutting_conditions


def _unwrap_angle(target_deg: float, prev_deg: float) -> float:
    """Choose the shortest continuous rotary angle equivalent to target_deg relative to prev_deg."""
    diff = (target_deg - prev_deg + 180.0) % 360.0 - 180.0
    return round(prev_deg + diff, 3)


def solve_5axis_ik(
    tool_axis: tuple[float, float, float],
    kinematics: str = "AC_TABLE",
    prev_a: float = 0.0,
    prev_b: float = 0.0,
    prev_c: float = 0.0,
) -> tuple[Optional[float], Optional[float], float]:
    """Inverse kinematics for 5-axis tool orientation vector (I, J, K) with singularity & unwrap handling.

    Returns (A_deg | None, B_deg | None, C_deg).
    """
    vx, vy, vz = tool_axis
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if norm < 1e-9:
        vx, vy, vz = 0.0, 0.0, 1.0
    else:
        vx, vy, vz = vx / norm, vy / norm, vz / norm

    vz_clamped = max(-1.0, min(1.0, vz))
    tilt_rad = math.acos(vz_clamped)
    tilt_deg = round(math.degrees(tilt_rad), 3)
    horiz = math.hypot(vx, vy)

    if kinematics == "AC_TABLE":
        # A tilts around X, C rotates around Z
        if horiz < 1e-4:
            return 0.0, None, round(prev_c, 3)
        raw_c = math.degrees(math.atan2(vx, -vy))
        c_deg = _unwrap_angle(raw_c, prev_c)
        return tilt_deg, None, c_deg

    if kinematics in {"BC_TABLE", "BC_HEAD_TABLE"}:
        # B tilts around Y, C rotates around Z
        if horiz < 1e-4:
            return None, 0.0, round(prev_c, 3)
        raw_c = math.degrees(math.atan2(vy, vx))
        c_deg = _unwrap_angle(raw_c, prev_c)
        return None, tilt_deg, c_deg

    # B_HEAD_TURNMILL: B tilts milling head in XZ plane, C indexes workpiece spindle
    b_deg = round(math.degrees(math.atan2(vx, vz)), 3)
    c_deg = _unwrap_angle(math.degrees(math.atan2(vy, max(abs(vx), 1e-4))), prev_c) if abs(vy) > 1e-4 else round(prev_c, 3)
    return None, b_deg, c_deg


def _apply_lead_tilt(
    normal: np.ndarray,
    tangent: np.ndarray,
    lead_deg: float,
    tilt_deg: float,
) -> tuple[float, float, float]:
    """Tilt tool axis away from surface normal by lead (along feed) and tilt (cross feed) angles."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-9)
    t = tangent - np.dot(tangent, n) * n
    tn = float(np.linalg.norm(t))
    if tn < 1e-6:
        t = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t = t - np.dot(t, n) * n
        tn = float(np.linalg.norm(t))
    t = t / max(tn, 1e-9)
    side = np.cross(n, t)

    lead_r = math.radians(lead_deg)
    tilt_r = math.radians(tilt_deg)
    vec = n * (math.cos(lead_r) * math.cos(tilt_r)) + t * math.sin(lead_r) + side * math.sin(tilt_r)
    vn = float(np.linalg.norm(vec))
    vec = vec / max(vn, 1e-9)
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def generate_3plus2_indexed_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3+2 indexed 5-axis machining on a tilted working plane (G68.2+G53.1 / CYCLE800)."""
    params = op.params
    normal = params.get("plane_normal", [0.0, 0.5, 0.866025])
    origin = params.get("plane_origin", [0.0, 0.0, 20.0])
    contour = [(float(p[0]), float(p[1])) for p in params.get("contour", [(-12, -12), (12, -12), (12, 12), (-12, 12)])]
    z_top = float(params.get("z_top", 0.0))
    z_bottom = float(params.get("z_bottom", -4.0))
    z_step = float(params.get("z_step", 2.0))
    z_safe = float(params.get("z_safe", 15.0))

    a_deg, b_deg, c_deg = solve_5axis_ik((float(normal[0]), float(normal[1]), float(normal[2])), machine.five_axis_kinematics)
    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter, max_rpm=machine.spindle_max_rpm)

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
            motion=MotionType.TILTED_PLANE_ON,
            x=float(origin[0]),
            y=float(origin[1]),
            z=float(origin[2]),
            a=a_deg,
            b=b_deg,
            c=c_deg,
            tool_axis=(float(normal[0]), float(normal[1]), float(normal[2])),
        )
    )

    closed = contour + [contour[0]]
    cur_z = z_top
    z_levels: list[float] = []
    while cur_z - z_step > z_bottom + 1e-4:
        cur_z = round(cur_z - z_step, 3)
        z_levels.append(cur_z)
    z_levels.append(round(z_bottom, 3))

    p0 = closed[0]
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_safe, live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], live_tool=True))

    first = True
    for zl in z_levels:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=zl,
                feed=cond.plunge_feed_per_min,
                live_tool=True,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        for idx, (px, py) in enumerate(closed[1:]):
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=px,
                    y=py,
                    feed=cond.feed_per_min if idx == 0 else None,
                    live_tool=True,
                )
            )
        first = False

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_safe, live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_5axis_surface_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Simultaneous 5-axis RTCP surface finishing with lead/tilt tool-axis control (G43.4 / TRAORI)."""
    params = op.params
    lead_deg = float(params.get("lead_deg", 10.0))
    tilt_deg = float(params.get("tilt_deg", 3.0))
    u_steps = int(params.get("u_steps", 18))
    v_steps = int(params.get("v_steps", 10))
    radius = float(params.get("dome_radius", 30.0))
    height = float(params.get("dome_height", 12.0))
    z_base = float(params.get("z_base", 10.0))
    z_safe = float(params.get("z_safe", z_base + height + 25.0))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter, max_rpm=machine.spindle_max_rpm)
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
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=tool.offset))

    prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
    first_pt = True

    # Generate zig-zag simultaneous 5-axis passes over sculpted dome / freeform mesh surface
    for iv in range(v_steps):
        v_frac = -0.8 + 1.6 * (iv / max(v_steps - 1, 1))
        y = v_frac * radius
        u_indices = range(u_steps) if (iv % 2 == 0) else range(u_steps - 1, -1, -1)
        direction = 1.0 if (iv % 2 == 0) else -1.0

        for iu in u_indices:
            u_frac = -0.8 + 1.6 * (iu / max(u_steps - 1, 1))
            x = u_frac * radius
            r2 = (x * x + y * y) / max(radius * radius, 1.0)
            # Smooth sculptural surface Z(x, y) = z_base + height * cos(0.5*pi*r)
            z = z_base + height * math.cos(min(1.0, math.sqrt(r2)) * (math.pi / 2.2))
            # Analytical gradient for exact surface normal
            dz_dx = -(height * (math.pi / 2.2) / max(radius * radius, 1.0)) * x * math.sin(min(1.0, math.sqrt(r2)) * (math.pi / 2.2)) / max(math.sqrt(r2), 0.1)
            dz_dy = -(height * (math.pi / 2.2) / max(radius * radius, 1.0)) * y * math.sin(min(1.0, math.sqrt(r2)) * (math.pi / 2.2)) / max(math.sqrt(r2), 0.1)
            normal = np.array([-dz_dx, -dz_dy, 1.0], dtype=np.float64)
            tangent = np.array([direction, 0.0, direction * dz_dx], dtype=np.float64)

            axis_vec = _apply_lead_tilt(normal, tangent, lead_deg=lead_deg, tilt_deg=tilt_deg)
            a_deg, b_deg, c_deg = solve_5axis_ik(axis_vec, machine.five_axis_kinematics, prev_a, prev_b, prev_c)
            if a_deg is not None:
                prev_a = a_deg
            if b_deg is not None:
                prev_b = b_deg
            prev_c = c_deg

            if first_pt:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(x, 3),
                        y=round(y, 3),
                        z=round(z_safe, 3),
                        a=a_deg,
                        b=b_deg,
                        c=c_deg,
                        tool_axis=axis_vec,
                        live_tool=True,
                    )
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(x, 3),
                        y=round(y, 3),
                        z=round(z, 3),
                        a=a_deg,
                        b=b_deg,
                        c=c_deg,
                        tool_axis=axis_vec,
                        feed=cond.feed_per_min,
                        coolant=CoolantMode.FLOOD,
                        live_tool=True,
                    )
                )
                first_pt = False
            else:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(x, 3),
                        y=round(y, 3),
                        z=round(z, 3),
                        a=a_deg,
                        b=b_deg,
                        c=c_deg,
                        tool_axis=axis_vec,
                        live_tool=True,
                    )
                )

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_5axis_swarf_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: MachineProfile,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Simultaneous 5-axis Swarf flank milling between lower and upper ruled-surface guide rails."""
    params = op.params
    n_pts = int(params.get("steps", 24))
    r_bottom = float(params.get("bottom_radius", 24.0))
    r_top = float(params.get("top_radius", 18.0))
    z_bottom = float(params.get("z_bottom", 0.0))
    z_top = float(params.get("z_top", 20.0))
    z_safe = float(params.get("z_safe", z_top + 25.0))
    tool_r = tool.diameter / 2.0

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter, max_rpm=machine.spindle_max_rpm)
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
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=tool.offset))

    prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
    for i in range(n_pts + 1):
        ang = 2.0 * math.pi * i / n_pts
        ca, sa = math.cos(ang), math.sin(ang)
        # Ruled flank from bottom circle to top circle; offset radially outward by tool radius
        p_bot = np.array([(r_bottom + tool_r) * ca, (r_bottom + tool_r) * sa, z_bottom])
        p_top = np.array([(r_top + tool_r) * ca, (r_top + tool_r) * sa, z_top])
        rule = p_top - p_bot
        rule = rule / max(float(np.linalg.norm(rule)), 1e-9)
        axis_vec = (float(rule[0]), float(rule[1]), float(rule[2]))
        a_deg, b_deg, c_deg = solve_5axis_ik(axis_vec, machine.five_axis_kinematics, prev_a, prev_b, prev_c)
        if a_deg is not None:
            prev_a = a_deg
        if b_deg is not None:
            prev_b = b_deg
        prev_c = c_deg

        if i == 0:
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(float(p_bot[0]), 3),
                    y=round(float(p_bot[1]), 3),
                    z=round(z_safe, 3),
                    a=a_deg,
                    b=b_deg,
                    c=c_deg,
                    tool_axis=axis_vec,
                    live_tool=True,
                )
            )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(float(p_bot[0]), 3),
                    y=round(float(p_bot[1]), 3),
                    z=round(float(p_bot[2]), 3),
                    a=a_deg,
                    b=b_deg,
                    c=c_deg,
                    tool_axis=axis_vec,
                    feed=cond.feed_per_min,
                    coolant=CoolantMode.FLOOD,
                    live_tool=True,
                )
            )
        else:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(float(p_bot[0]), 3),
                    y=round(float(p_bot[1]), 3),
                    z=round(float(p_bot[2]), 3),
                    a=a_deg,
                    b=b_deg,
                    c=c_deg,
                    tool_axis=axis_vec,
                    live_tool=True,
                )
            )

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_5axis=True,
        channel=op.channel,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_subspindle_transfer_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
) -> OperationToolpath:
    """Synchronous main-to-sub-spindle workpiece handoff with spindle speed matching and W-axis feed."""
    params = op.params
    sync_rpm = int(params.get("sync_rpm", 800))
    w_approach = float(params.get("w_approach", 120.0))
    w_grip = float(params.get("w_grip", 18.0))
    w_home = float(params.get("w_home", 220.0))
    sync_id = int(params.get("sync_code", 10))

    blocks = [
        ToolpathBlock(motion=MotionType.COMMENT, comment=op.name, channel=2),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_id, channel=2),
        ToolpathBlock(
            motion=MotionType.SUBSPINDLE_SYNC,
            subspindle_action="sync_on",
            spindle_speed=float(sync_rpm),
            channel=2,
        ),
        ToolpathBlock(motion=MotionType.RAPID, w=round(w_approach, 3), channel=2),
        ToolpathBlock(motion=MotionType.LINEAR, w=round(w_grip, 3), feed=800.0, feed_mode="G98", channel=2),
        ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="clamp", channel=2),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_id + 1, channel=2),
        ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="unclamp_main", channel=2),
        ToolpathBlock(motion=MotionType.RAPID, w=round(w_home, 3), channel=2),
        ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="sync_off", channel=2),
    ]

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment="Sub-Spindle Transfer",
        channel=2,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_multichannel_pinch_turn_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Balanced 2-turret pinch turning (Channel 1 Upper + Channel 2 Lower synchronized via WAITM / M200)."""
    params = op.params
    stock_r = float(params.get("stock_radius", setup.stock.diameter / 2.0))
    target_r = float(params.get("target_radius", max(6.0, stock_r - 6.0)))
    z_start = float(params.get("z_start", 1.0))
    z_end = float(params.get("z_end", -35.0))
    ap = float(params.get("depth_of_cut", 1.5))
    sync_base = int(params.get("sync_code", 20))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, stock_r * 2.0)
    blocks: list[ToolpathBlock] = []

    # Generate paired synchronized passes alternating CH1 (upper) & CH2 (lower, 180deg opposed)
    cur_r = stock_r
    pass_idx = 0
    while cur_r > target_r + 0.1:
        r_ch1 = max(target_r, round(cur_r - ap, 3))
        r_ch2 = max(target_r, round(r_ch1 - ap, 3))
        sync_code = sync_base + pass_idx

        # Channel 1 barrier + pass
        blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_code, channel=1))
        if pass_idx == 0:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.TOOL_CHANGE,
                    tool_number=tool.number,
                    tool_offset=tool.offset,
                    feed_mode="G99",
                    channel=1,
                    comment=f"CH1 Upper Pinch {tool.name}",
                )
            )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.SPINDLE,
                    spindle_mode=SpindleMode.CSS,
                    spindle_speed=cond.surface_speed_m_min,
                    max_rpm=cond.max_rpm,
                    spindle_dir="CW",
                    channel=1,
                )
            )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_ch1, z=z_start, channel=1))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=z_end,
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD if pass_idx == 0 else None,
                channel=1,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(cur_r + 1.0, 3), z=z_start, channel=1))

        # Channel 2 opposed turret barrier + concurrent pass (lagging slightly behind CH1 radially)
        blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_code, channel=2))
        if pass_idx == 0:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.TOOL_CHANGE,
                    tool_number=tool.number,
                    tool_offset=tool.offset,
                    feed_mode="G99",
                    channel=2,
                    comment=f"CH2 Lower Pinch {tool.name}",
                )
            )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_ch2, z=round(z_start + 0.8, 3), channel=2))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=z_end,
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD if pass_idx == 0 else None,
                channel=2,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(r_ch1 + 1.0, 3), z=round(z_start + 0.8, 3), channel=2))

        cur_r = r_ch2
        pass_idx += 1

    # Final convergence barrier on both channels
    blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_base + 99, channel=1))
    blocks.append(ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_base + 99, channel=2))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment="Balanced 2-Turret Pinch Turn",
        channel=1,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def split_setup_by_channel(setup_tp: SetupToolpath) -> dict[int, SetupToolpath]:
    """Split a multi-channel SetupToolpath into independent synchronized per-channel programs (CH1, CH2)."""
    by_ch: dict[int, list[OperationToolpath]] = {}
    for op in setup_tp.operations:
        ch_blocks: dict[int, list[ToolpathBlock]] = {}
        for b in op.blocks:
            ch_blocks.setdefault(b.channel, []).append(b)
        for ch, blks in ch_blocks.items():
            sub_op = op.model_copy(deep=True)
            sub_op.channel = ch
            sub_op.blocks = blks
            sub_op.recompute_metrics()
            by_ch.setdefault(ch, []).append(sub_op)

    return {
        ch: SetupToolpath(
            setup_id=f"{setup_tp.setup_id}_ch{ch}",
            setup_name=f"{setup_tp.setup_name} [CH{ch}]",
            program_number=setup_tp.program_number + (ch - 1) * 100,
            operations=ops,
        )
        for ch, ops in sorted(by_ch.items())
    }
