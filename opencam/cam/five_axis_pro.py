"""Continuous 5-Axis Pro Kernel (v3.9.5): Flowline, Swarf Pro, G93 Inverse Time & Singularity Avoidance."""

from __future__ import annotations

import math
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from opencam.models.cldata import MotionType, OperationToolpath, SpindleMode, ToolpathBlock

Point3 = tuple[float, float, float]
ParamSurfaceFn = Callable[[float, float], Point3]


class FiveAxisProConfig(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    u_steps: int = Field(default=24, ge=4, le=400)
    v_passes: int = Field(default=6, ge=1, le=80)
    lead_angle_deg: float = Field(default=5.0, ge=-30.0, le=30.0)
    tilt_angle_deg: float = Field(default=0.0, ge=-30.0, le=30.0)
    linear_feed_mm_min: float = Field(default=1200.0, gt=10.0)
    max_rotary_deg_min: float = Field(default=3600.0, gt=60.0)
    singularity_cone_deg: float = Field(default=3.0, ge=0.2, le=15.0)
    max_c_step_deg: float = Field(default=12.0, gt=0.5, le=90.0)
    z_safe: float = 60.0
    spindle_rpm: int = Field(default=10000, ge=100)
    tool_number: int = 1
    enable_3d_comp: bool = False
    comp_3d_side: Literal["left", "right"] = "left"


class SingularityAvoidanceStats(BaseModel):
    blocks_checked: int = 0
    c_unwraps: int = 0
    singular_points_smoothed: int = 0
    max_c_step_before_deg: float = 0.0
    max_c_step_after_deg: float = 0.0


def _v_sub(a: Point3, b: Point3) -> Point3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_cross(a: Point3, b: Point3) -> Point3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Point3) -> Point3:
    mag = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if not math.isfinite(mag) or mag < 1e-9:
        return (0.0, 0.0, 1.0)
    return (a[0] / mag, a[1] / mag, a[2] / mag)


def _axis_to_bc_deg(axis: Point3) -> tuple[float, float]:
    ax, ay, az = _v_norm(axis)
    b_deg = math.degrees(math.acos(max(-1.0, min(1.0, az))))
    c_deg = math.degrees(math.atan2(ay, ax)) if math.hypot(ax, ay) > 1e-6 else 0.0
    return b_deg, c_deg


def _bc_deg_to_axis(b_deg: float, c_deg: float) -> Point3:
    """Exact forward kinematics for BC rotary pair matching _axis_to_bc_deg."""
    br = math.radians(b_deg)
    cr = math.radians(c_deg)
    sb, cb = math.sin(br), math.cos(br)
    return _v_norm((sb * math.cos(cr), sb * math.sin(cr), cb))


def _ac_deg_to_axis(a_deg: float, c_deg: float) -> Point3:
    """Exact forward kinematics for AC trunnion rotary pair."""
    ar = math.radians(a_deg)
    cr = math.radians(c_deg)
    sa, ca = math.sin(ar), math.cos(ar)
    return _v_norm((sa * math.sin(cr), -sa * math.cos(cr), ca))


def _rotate_axis(normal: Point3, tangent: Point3, lead_deg: float, tilt_deg: float) -> Point3:
    n = _v_norm(normal)
    t = _v_norm(tangent)
    b = _v_norm(_v_cross(n, t))
    sl = math.sin(math.radians(lead_deg))
    st = math.sin(math.radians(tilt_deg))
    out = (
        n[0] + t[0] * sl + b[0] * st,
        n[1] + t[1] * sl + b[1] * st,
        n[2] + t[2] * sl + b[2] * st,
    )
    return _v_norm(out)


def apply_singularity_avoidance(
    blocks: list[ToolpathBlock],
    *,
    singularity_cone_deg: float = 3.0,
    max_c_step_deg: float = 12.0,
) -> tuple[list[ToolpathBlock], SingularityAvoidanceStats]:
    """Unwrap rotary C angles and damp pole-zone spikes where |B| < singularity_cone_deg."""
    out = [bl.model_copy(deep=True) for bl in blocks]
    stats = SingularityAvoidanceStats()
    prev_c: float | None = None
    prev_raw_c: float | None = None

    # Infer primary tilt axis across the trajectory so explicit B=0 on an AC machine never falsely triggers BC pole!
    has_nonzero_a = any(b.a is not None and abs(float(b.a)) > 1e-4 for b in out)
    has_nonzero_b = any(b.b is not None and abs(float(b.b)) > 1e-4 for b in out)

    modal_a: float | None = None
    modal_b: float | None = None

    for bl in out:
        if bl.a is not None:
            modal_a = float(bl.a)
        if bl.b is not None:
            modal_b = float(bl.b)
        if bl.c is None:
            continue
        stats.blocks_checked += 1
        raw_c = float(bl.c)
        if prev_c is None or prev_raw_c is None:
            prev_c = raw_c
            prev_raw_c = raw_c
            continue

        raw_delta = abs(raw_c - prev_raw_c)
        stats.max_c_step_before_deg = max(stats.max_c_step_before_deg, raw_delta)

        # Unwrap ±360 jumps
        delta = raw_c - prev_c
        while delta > 180.0:
            delta -= 360.0
            stats.c_unwraps += 1
        while delta < -180.0:
            delta += 360.0
            stats.c_unwraps += 1

        # True polar singularity exists ONLY when active modal tilt away from +Z (combining modal A and B) is inside the cone!
        has_tilt_word = (modal_a is not None) or (modal_b is not None)
        a_val = modal_a if modal_a is not None else 0.0
        b_val = modal_b if modal_b is not None else 0.0
        tilt_from_pole_deg = math.hypot(a_val, b_val)
        near_pole = has_tilt_word and (tilt_from_pole_deg < singularity_cone_deg)
        c_damped = False
        if near_pole and abs(delta) > max_c_step_deg:
            # Smoothly clamp C rotation ONLY inside true polar singularity cone (hypot(A, B) < singularity_cone_deg)
            delta = math.copysign(max_c_step_deg, delta)
            stats.singular_points_smoothed += 1
            c_damped = True

        new_c = prev_c + delta
        bl.c = round(new_c, 4)
        # Keep stored tool_axis strictly consistent with active machine kinematics whenever C is damped
        if c_damped:
            use_bc = (has_nonzero_b and not has_nonzero_a) or (
                not has_nonzero_a and modal_b is not None and modal_a is None
            )
            if use_bc and modal_b is not None:
                fk_axis = _bc_deg_to_axis(b_val, bl.c)
            elif modal_a is not None:
                fk_axis = _ac_deg_to_axis(a_val, bl.c)
            elif modal_b is not None:
                fk_axis = _bc_deg_to_axis(b_val, bl.c)
            else:
                fk_axis = None
            if fk_axis is not None:
                bl.tool_axis = (round(fk_axis[0], 6), round(fk_axis[1], 6), round(fk_axis[2], 6))
        stats.max_c_step_after_deg = max(stats.max_c_step_after_deg, abs(new_c - prev_c))
        prev_c = new_c
        prev_raw_c = raw_c

    stats.max_c_step_before_deg = round(stats.max_c_step_before_deg, 3)
    stats.max_c_step_after_deg = round(stats.max_c_step_after_deg, 3)
    return out, stats


def apply_g93_inverse_time_feed(
    op_tp: OperationToolpath,
    *,
    linear_feed_mm_min: float = 1200.0,
    max_rotary_deg_min: float = 3600.0,
) -> OperationToolpath:
    """Convert cutting blocks to ISO G93 inverse-time feed (F = 1 / T_min)."""
    out = op_tp.model_copy(deep=True)
    cx = cy = cz = ca = cb = cc = 0.0
    for bl in out.blocks:
        nx = cx if bl.x is None else float(bl.x)
        ny = cy if bl.y is None else float(bl.y)
        nz = cz if bl.z is None else float(bl.z)
        na = ca if bl.a is None else float(bl.a)
        nb = cb if bl.b is None else float(bl.b)
        nc = cc if bl.c is None else float(bl.c)

        if bl.motion == MotionType.LINEAR:
            lin_d = math.sqrt((nx - cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2)
            rot_d = max(abs(na - ca), abs(nb - cb), abs(nc - cc))
            t_lin_min = lin_d / max(linear_feed_mm_min, 1.0)
            t_rot_min = rot_d / max(max_rotary_deg_min, 1.0)
            t_min = max(t_lin_min, t_rot_min, 1e-4)
            f_inv = min(9999.9, max(0.1, 1.0 / t_min))
            bl.feed_mode = "G93"
            bl.feed = round(f_inv, 2)

        cx, cy, cz, ca, cb, cc = nx, ny, nz, na, nb, nc
    return out


def generate_flowline_5axis_toolpath(
    surface_fn: ParamSurfaceFn,
    cfg: FiveAxisProConfig,
    *,
    operation_id: str = "op_5ax_flowline",
) -> tuple[OperationToolpath, SingularityAvoidanceStats]:
    """Generate continuous 5-axis flowline surface finishing with G93 feed & singularity damping."""
    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=cfg.tool_number, tool_offset=cfg.tool_number, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=cfg.spindle_rpm, live_tool=True),
        ToolpathBlock(motion=MotionType.RTCP_ON, live_tool=True),
    ]
    eps = 1e-3

    for iv in range(cfg.v_passes):
        v = iv / max(1, cfg.v_passes - 1) if cfg.v_passes > 1 else 0.5
        us = range(cfg.u_steps + 1) if (iv % 2 == 0) else range(cfg.u_steps, -1, -1)
        first = True
        for iu in us:
            u = iu / cfg.u_steps
            p = surface_fn(u, v)
            u0, u1 = max(0.0, u - eps), min(1.0, u + eps)
            v0, v1 = max(0.0, v - eps), min(1.0, v + eps)
            tu = _v_norm(_v_sub(surface_fn(u1, v), surface_fn(u0, v)))
            tv = _v_norm(_v_sub(surface_fn(u, v1), surface_fn(u, v0)))
            n = _v_norm(_v_cross(tu, tv))
            if n[2] < 0.0:
                n = (-n[0], -n[1], -n[2])
            axis = _rotate_axis(n, tu, cfg.lead_angle_deg, cfg.tilt_angle_deg)
            b_deg, c_deg = _axis_to_bc_deg(axis)
            is_entry = first
            if first:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(p[0], 4), y=round(p[1], 4), z=cfg.z_safe,
                        b=round(b_deg, 3), c=round(c_deg, 3),
                        tool_axis=(round(axis[0], 5), round(axis[1], 5), round(axis[2], 5)),
                        live_tool=True,
                    )
                )
                first = False
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(p[0], 4), y=round(p[1], 4), z=round(p[2], 4),
                    b=round(b_deg, 3), c=round(c_deg, 3),
                    tool_axis=(round(axis[0], 5), round(axis[1], 5), round(axis[2], 5)),
                    surface_normal=(round(n[0], 5), round(n[1], 5), round(n[2], 5)) if cfg.enable_3d_comp else None,
                    comp_3d_mode=cfg.comp_3d_side if cfg.enable_3d_comp else None,
                    comp_3d_offset_register=cfg.tool_number if (cfg.enable_3d_comp and is_entry) else None,
                    feed=cfg.linear_feed_mm_min,
                    feed_mode="G93",
                    live_tool=True,
                )
            )
        if cfg.enable_3d_comp:
            last_z = blocks[-1].z if blocks and blocks[-1].z is not None else 0.0
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=round(last_z + 2.0, 4),
                    comp_3d_mode="off",
                    feed=cfg.linear_feed_mm_min,
                    feed_mode="G93",
                    live_tool=True,
                )
            )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=cfg.z_safe, live_tool=True))

    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF, live_tool=True))
    blocks, s_stats = apply_singularity_avoidance(
        blocks,
        singularity_cone_deg=cfg.singularity_cone_deg,
        max_c_step_deg=cfg.max_c_step_deg,
    )
    tp = OperationToolpath(
        operation_id=operation_id,
        operation_name="5-Axis Flowline Pro (G93)",
        operation_kind="mill_5axis_surface",
        tool_id=f"T{cfg.tool_number:02d}",
        tool_number=cfg.tool_number,
        tool_offset=cfg.tool_number,
        live_tool=True,
        is_5axis=True,
        blocks=blocks,
    )
    tp = apply_g93_inverse_time_feed(
        tp,
        linear_feed_mm_min=cfg.linear_feed_mm_min,
        max_rotary_deg_min=cfg.max_rotary_deg_min,
    )
    tp.recompute_metrics()
    return tp, s_stats


def generate_swarf_pro_toolpath(
    rail_bottom: list[Point3],
    rail_top: list[Point3],
    cfg: FiveAxisProConfig,
    *,
    operation_id: str = "op_5ax_swarf_pro",
) -> tuple[OperationToolpath, SingularityAvoidanceStats]:
    """Generate continuous 5-axis Swarf flank milling between lower and upper guide rails."""
    if len(rail_bottom) != len(rail_top) or len(rail_bottom) < 2:
        raise ValueError("Swarf Pro rails must match in length and have >= 2 points")

    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=cfg.tool_number, tool_offset=cfg.tool_number, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=cfg.spindle_rpm, live_tool=True),
        ToolpathBlock(motion=MotionType.RTCP_ON, live_tool=True),
    ]
    p0 = rail_bottom[0]
    a0 = _v_norm(_v_sub(rail_top[0], p0))
    b0, c0 = _axis_to_bc_deg(a0)
    blocks.append(
        ToolpathBlock(
            motion=MotionType.RAPID,
            x=round(p0[0], 4), y=round(p0[1], 4), z=cfg.z_safe,
            b=round(b0, 3), c=round(c0, 3),
            tool_axis=(round(a0[0], 5), round(a0[1], 5), round(a0[2], 5)),
            live_tool=True,
        )
    )
    for pb, pt in zip(rail_bottom, rail_top):
        axis = _v_norm(_v_sub(pt, pb))
        b_deg, c_deg = _axis_to_bc_deg(axis)
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(pb[0], 4), y=round(pb[1], 4), z=round(pb[2], 4),
                b=round(b_deg, 3), c=round(c_deg, 3),
                tool_axis=(round(axis[0], 5), round(axis[1], 5), round(axis[2], 5)),
                feed=cfg.linear_feed_mm_min,
                feed_mode="G93",
                live_tool=True,
            )
        )
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=cfg.z_safe, live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.RTCP_OFF, live_tool=True))

    blocks, s_stats = apply_singularity_avoidance(
        blocks,
        singularity_cone_deg=cfg.singularity_cone_deg,
        max_c_step_deg=cfg.max_c_step_deg,
    )
    tp = OperationToolpath(
        operation_id=operation_id,
        operation_name="5-Axis Swarf Pro (G93)",
        operation_kind="mill_5axis_swarf",
        tool_id=f"T{cfg.tool_number:02d}",
        tool_number=cfg.tool_number,
        tool_offset=cfg.tool_number,
        live_tool=True,
        is_5axis=True,
        blocks=blocks,
    )
    tp = apply_g93_inverse_time_feed(
        tp,
        linear_feed_mm_min=cfg.linear_feed_mm_min,
        max_rotary_deg_min=cfg.max_rotary_deg_min,
    )
    tp.recompute_metrics()
    return tp, s_stats


__all__ = [
    "FiveAxisProConfig",
    "SingularityAvoidanceStats",
    "apply_g93_inverse_time_feed",
    "apply_singularity_avoidance",
    "generate_flowline_5axis_toolpath",
    "generate_swarf_pro_toolpath",
]
