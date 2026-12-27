"""Specialty CAM Processes (v3.9): 2/4-Axis Wire EDM, Helical Thread Milling & 3D Deburr/Chamfer."""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import MotionType, OperationToolpath, SpindleMode, ToolpathBlock


class WireEdmConfig(BaseModel):
    mode: Literal["2axis", "4axis_taper"] = "2axis"
    thickness_mm: float = Field(default=20.0, gt=0.5)
    wire_radius_mm: float = Field(default=0.125, gt=0.02, le=0.5)
    spark_gap_mm: float = Field(default=0.02, ge=0.002, le=0.2)
    skim_passes: int = Field(default=1, ge=0, le=5)
    taper_angle_deg: float = Field(default=0.0, ge=-30.0, le=30.0)
    feed_mm_min: float = Field(default=4.5, gt=0.1)
    start_xy: tuple[float, float] = (0.0, 0.0)
    program_number: int = 8100


class WireEdmVerificationReport(BaseModel):
    valid: bool
    mode: str
    line_count: int
    pass_count: int
    comp_balanced: bool
    has_program_end: bool
    max_uv_mm: float
    issues: list[str] = Field(default_factory=list)


class ThreadMillConfig(BaseModel):
    center_xy: tuple[float, float] = (0.0, 0.0)
    nominal_diameter_mm: float = Field(default=24.0, gt=2.0)
    pitch_mm: float = Field(default=2.0, gt=0.2)
    depth_mm: float = Field(default=16.0, gt=0.5)
    z_top: float = 0.0
    z_safe: float = 15.0
    tool_diameter_mm: float = Field(default=12.0, gt=0.5)
    internal: bool = True
    right_hand: bool = True
    radial_passes: int = Field(default=2, ge=1, le=5)
    feed_mm_min: float = Field(default=480.0, gt=10.0)
    spindle_rpm: int = Field(default=2800, ge=100)
    tool_number: int = 1


class Deburr3DConfig(BaseModel):
    chamfer_size_mm: float = Field(default=0.6, gt=0.05, le=10.0)
    tool_diameter_mm: float = Field(default=10.0, gt=0.5)
    tool_tip_angle_deg: float = Field(default=90.0, ge=30.0, le=140.0)
    z_safe: float = 20.0
    feed_mm_min: float = Field(default=1100.0, gt=10.0)
    spindle_rpm: int = Field(default=6000, ge=100)
    tool_number: int = 1
    side_offset_sign: Literal[-1, 1] = 1


def generate_wire_edm_program(
    contour_xy: list[tuple[float, float]],
    cfg: WireEdmConfig,
) -> tuple[str, WireEdmVerificationReport]:
    """Generate ISO 2-axis or 4-axis (XY + UV taper) Wire EDM program and verify modal balance."""
    if len(contour_xy) < 3:
        raise ValueError("Wire EDM contour requires at least 3 points")

    lines = [
        f"O{cfg.program_number}",
        f"(OPENCAM WIRE EDM {cfg.mode.upper()} H={cfg.thickness_mm:.2f}MM)",
        "G21 G90 G40",
        "G92 X0.000 Y0.000",
        "M20 (THREAD WIRE)",
    ]
    sx, sy = cfg.start_xy
    taper_rad = math.radians(cfg.taper_angle_deg) if cfg.mode == "4axis_taper" else 0.0
    uv_mag = cfg.thickness_mm * math.tan(taper_rad)
    max_uv = 0.0
    total_passes = 1 + cfg.skim_passes

    for p in range(total_passes):
        offset = cfg.wire_radius_mm + cfg.spark_gap_mm * (1.0 if p == 0 else max(0.35, 1.0 - p * 0.25))
        lines.append(f"(PASS {p + 1}/{total_passes} OFFSET={offset:.4f})")
        lines.append(f"G00 X{sx:.3f} Y{sy:.3f}")
        lines.append(f"G01 G41 D01 X{contour_xy[0][0]:.3f} Y{contour_xy[0][1]:.3f} F{cfg.feed_mm_min:.2f}")
        n = len(contour_xy)
        for i in range(n):
            p0 = contour_xy[i]
            p1 = contour_xy[(i + 1) % n]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            seg_l = math.hypot(dx, dy)
            if seg_l < 1e-6:
                continue
            if cfg.mode == "4axis_taper" and abs(uv_mag) > 1e-5:
                nx, ny = -dy / seg_l, dx / seg_l
                u = round(nx * uv_mag, 4)
                v = round(ny * uv_mag, 4)
                max_uv = max(max_uv, math.hypot(u, v))
                lines.append(f"G01 X{p1[0]:.3f} Y{p1[1]:.3f} U{u:.4f} V{v:.4f}")
            else:
                lines.append(f"G01 X{p1[0]:.3f} Y{p1[1]:.3f}")
        lines.append(f"G01 G40 X{sx:.3f} Y{sy:.3f}")
        if cfg.mode == "4axis_taper":
            lines.append("G01 U0.0000 V0.0000")

    lines.append("M21 (CUT WIRE)")
    lines.append("M02")
    nc = "\n".join(lines) + "\n"
    rep = verify_wire_edm_gcode(nc, mode=cfg.mode, expected_passes=total_passes)
    return nc, rep


def verify_wire_edm_gcode(
    nc: str,
    *,
    mode: str = "2axis",
    expected_passes: Optional[int] = None,
    max_uv_limit_mm: float = 40.0,
) -> WireEdmVerificationReport:
    """Verify Wire EDM program modal balance (G41/G42 vs G40), UV limits, and program end."""
    comp_on = False
    has_end = False
    passes = 0
    max_uv = 0.0
    issues: list[str] = []
    lines = [ln.strip() for ln in nc.splitlines() if ln.strip()]

    for ln in lines:
        up = ln.upper()
        if "G41" in up or "G42" in up:
            comp_on = True
            passes += 1
        if "G40" in up:
            comp_on = False
        if "M02" in up or "M30" in up:
            has_end = True
        for tok in up.split():
            if tok.startswith(("U", "V")):
                try:
                    val = abs(float(tok[1:]))
                    max_uv = max(max_uv, val)
                except ValueError:
                    pass

    comp_bal = not comp_on
    if not comp_bal:
        issues.append("UNBALANCED_WIRE_COMP")
    if not has_end:
        issues.append("MISSING_PROGRAM_END")
    if max_uv > max_uv_limit_mm:
        issues.append(f"UV_LIMIT_EXCEEDED ({max_uv:.2f} > {max_uv_limit_mm:.2f})")
    if expected_passes is not None and passes != expected_passes:
        issues.append(f"PASS_COUNT_MISMATCH ({passes} != {expected_passes})")

    return WireEdmVerificationReport(
        valid=len(issues) == 0,
        mode=mode,
        line_count=len(lines),
        pass_count=passes,
        comp_balanced=comp_bal,
        has_program_end=has_end,
        max_uv_mm=round(max_uv, 4),
        issues=issues,
    )


def generate_thread_milling_toolpath(
    cfg: ThreadMillConfig,
    *,
    operation_id: str = "op_thread_mill",
) -> OperationToolpath:
    """Generate helical G02/G03 internal or external thread milling toolpath with arc lead-in/out."""
    cx, cy = cfg.center_xy
    thread_h = 0.6134 * cfg.pitch_mm
    if cfg.internal:
        r_final = max(0.5, (cfg.nominal_diameter_mm - cfg.tool_diameter_mm) * 0.5)
    else:
        r_final = max(0.5, (cfg.nominal_diameter_mm + cfg.tool_diameter_mm) * 0.5)

    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=cfg.tool_number, tool_offset=cfg.tool_number, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=cfg.spindle_rpm, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=round(cx, 4), y=round(cy, 4), z=cfg.z_safe, live_tool=True),
    ]

    z_bottom = cfg.z_top - cfg.depth_mm
    n_turns = max(1, int(math.ceil(cfg.depth_mm / cfg.pitch_mm)))
    arc_motion = MotionType.ARC_CCW if (cfg.internal == cfg.right_hand) else MotionType.ARC_CW

    for rp in range(1, cfg.radial_passes + 1):
        frac = rp / cfg.radial_passes
        r_pass = r_final - (1.0 - frac) * thread_h * (1.0 if cfg.internal else -1.0)
        r_pass = max(0.4, r_pass)
        r_lead = max(0.2, r_pass * 0.5)
        z_cur = z_bottom

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(cx, 4), y=round(cy, 4), z=z_cur, live_tool=True))
        # Quarter-circle tangent approach from center to (+r_pass, 0)
        blocks.append(
            ToolpathBlock(
                motion=arc_motion,
                x=round(cx + r_pass, 4),
                y=round(cy, 4),
                z=round(z_cur, 4),
                i=round(r_lead, 4),
                j=0.0,
                r=round(r_lead, 4),
                feed=round(cfg.feed_mm_min * 0.75, 1),
                feed_mode="G98",
                live_tool=True,
            )
        )
        # Half-circle helical turns climbing upward (climb milling)
        for _ in range(n_turns * 2):
            z_cur = min(cfg.z_top + cfg.pitch_mm * 0.25, z_cur + cfg.pitch_mm * 0.5)
            # First half ends at (-r_pass, 0), second half ends at (+r_pass, 0)
            end_x = cx - r_pass
            blocks.append(
                ToolpathBlock(
                    motion=arc_motion,
                    x=round(end_x, 4),
                    y=round(cy, 4),
                    z=round(z_cur, 4),
                    i=round(-r_pass, 4),
                    j=0.0,
                    r=round(r_pass, 4),
                    feed=cfg.feed_mm_min,
                    feed_mode="G98",
                    live_tool=True,
                )
            )
            z_cur = min(cfg.z_top + cfg.pitch_mm * 0.25, z_cur + cfg.pitch_mm * 0.5)
            blocks.append(
                ToolpathBlock(
                    motion=arc_motion,
                    x=round(cx + r_pass, 4),
                    y=round(cy, 4),
                    z=round(z_cur, 4),
                    i=round(r_pass, 4),
                    j=0.0,
                    r=round(r_pass, 4),
                    feed=cfg.feed_mm_min,
                    feed_mode="G98",
                    live_tool=True,
                )
            )
        # Return to center and retract safely
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(cx, 4),
                y=round(cy, 4),
                z=round(z_cur, 4),
                feed=cfg.feed_mm_min,
                feed_mode="G98",
                live_tool=True,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=cfg.z_safe, live_tool=True))

    tp = OperationToolpath(
        operation_id=operation_id,
        operation_name=f"Thread Mill M{cfg.nominal_diameter_mm:g}x{cfg.pitch_mm:g}",
        operation_kind="mill_2d_contour",
        tool_id=f"T{cfg.tool_number:02d}",
        tool_number=cfg.tool_number,
        tool_offset=cfg.tool_number,
        live_tool=True,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_3d_deburr_chamfer_toolpath(
    edge_points_xyz: list[tuple[float, float, float]],
    cfg: Deburr3DConfig,
    *,
    operation_id: str = "op_deburr_3d",
) -> OperationToolpath:
    """Generate 3D edge deburring / chamfering toolpath along an arbitrary XYZ polyline."""
    if len(edge_points_xyz) < 2:
        raise ValueError("3D deburr/chamfer requires at least 2 edge points")

    half_ang = math.radians(cfg.tool_tip_angle_deg * 0.5)
    # Tool contact offset from edge: chamfer face touches at mid-flute above tip
    xy_off = cfg.side_offset_sign * (0.25 * cfg.tool_diameter_mm)
    z_drop = cfg.chamfer_size_mm + (abs(xy_off) / max(math.tan(half_ang), 0.1))

    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=cfg.tool_number, tool_offset=cfg.tool_number, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=cfg.spindle_rpm, live_tool=True),
    ]

    shifted: list[tuple[float, float, float]] = []
    n = len(edge_points_xyz)
    for i, (px, py, pz) in enumerate(edge_points_xyz):
        p_prev = edge_points_xyz[max(0, i - 1)]
        p_next = edge_points_xyz[min(n - 1, i + 1)]
        dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        ll = math.hypot(dx, dy)
        nx, ny = (-dy / ll, dx / ll) if ll > 1e-6 else (0.0, 1.0)
        shifted.append((px + nx * xy_off, py + ny * xy_off, pz - z_drop))

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(shifted[0][0], 4), y=round(shifted[0][1], 4), z=cfg.z_safe, live_tool=True))
    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=round(shifted[0][2], 4), feed=round(cfg.feed_mm_min * 0.65, 1), feed_mode="G98", live_tool=True))
    for sx, sy, sz in shifted[1:]:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(sx, 4),
                y=round(sy, 4),
                z=round(sz, 4),
                feed=cfg.feed_mm_min,
                feed_mode="G98",
                live_tool=True,
            )
        )
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=cfg.z_safe, live_tool=True))

    tp = OperationToolpath(
        operation_id=operation_id,
        operation_name=f"3D Deburr/Chamfer C{cfg.chamfer_size_mm:g}",
        operation_kind="mill_2d_contour",
        tool_id=f"T{cfg.tool_number:02d}",
        tool_number=cfg.tool_number,
        tool_offset=cfg.tool_number,
        live_tool=True,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


__all__ = [
    "Deburr3DConfig",
    "ThreadMillConfig",
    "WireEdmConfig",
    "WireEdmVerificationReport",
    "generate_3d_deburr_chamfer_toolpath",
    "generate_thread_milling_toolpath",
    "generate_wire_edm_program",
    "verify_wire_edm_gcode",
]
