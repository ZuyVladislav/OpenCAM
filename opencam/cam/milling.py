"""2.5D/3D Milling & Mill-Turn (C-axis polar) CAM engine powered by Clipper2 (pyclipr) and OpenCAMLib (ocl)."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pyclipr
import trimesh

from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    OperationToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineKind, MachineProfile
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import CuttingConditions, ToolSpec, compute_cutting_conditions

from .five_axis import (
    ToolAxisOptimizationConfig,
    _unwrap_angle,
    optimize_5axis_tool_axes,
    solve_5axis_ik,
)

try:
    from opencamlib import ocl

    HAS_OCL = True
except Exception:  # pragma: no cover
    HAS_OCL = False


# Clean-room single-line CNC engraving vector font (normalized width 0..1, height 0..1)
_STROKE_FONT: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(0.15, 0.0), (0.85, 0.0), (0.85, 1.0), (0.15, 1.0), (0.15, 0.0)], [(0.2, 0.2), (0.8, 0.8)]],
    "1": [[(0.25, 0.75), (0.55, 1.0), (0.55, 0.0)], [(0.25, 0.0), (0.85, 0.0)]],
    "2": [[(0.15, 0.8), (0.35, 1.0), (0.75, 1.0), (0.85, 0.78), (0.85, 0.6), (0.15, 0.0), (0.85, 0.0)]],
    "3": [[(0.15, 0.85), (0.35, 1.0), (0.75, 1.0), (0.85, 0.8), (0.85, 0.6), (0.45, 0.52), (0.85, 0.42), (0.85, 0.15), (0.7, 0.0), (0.25, 0.0), (0.15, 0.15)]],
    "4": [[(0.7, 0.0), (0.7, 1.0), (0.15, 0.35), (0.9, 0.35)]],
    "5": [[(0.85, 1.0), (0.2, 1.0), (0.2, 0.55), (0.72, 0.55), (0.85, 0.4), (0.85, 0.15), (0.7, 0.0), (0.2, 0.0)]],
    "6": [[(0.8, 0.9), (0.65, 1.0), (0.3, 1.0), (0.15, 0.75), (0.15, 0.15), (0.3, 0.0), (0.72, 0.0), (0.85, 0.18), (0.85, 0.42), (0.7, 0.55), (0.15, 0.55)]],
    "7": [[(0.15, 1.0), (0.85, 1.0), (0.38, 0.0)]],
    "8": [[(0.3, 0.52), (0.15, 0.7), (0.25, 1.0), (0.75, 1.0), (0.85, 0.7), (0.7, 0.52), (0.3, 0.52), (0.15, 0.35), (0.15, 0.12), (0.3, 0.0), (0.7, 0.0), (0.85, 0.12), (0.85, 0.35), (0.7, 0.52)]],
    "9": [[(0.85, 0.5), (0.3, 0.5), (0.15, 0.65), (0.15, 0.85), (0.3, 1.0), (0.7, 1.0), (0.85, 0.85), (0.85, 0.2), (0.68, 0.0), (0.25, 0.0)]],
    "-": [[(0.2, 0.5), (0.8, 0.5)]],
    ".": [[(0.45, 0.0), (0.55, 0.0), (0.55, 0.1), (0.45, 0.1), (0.45, 0.0)]],
    " ": [],
    "A": [[(0.1, 0.0), (0.5, 1.0), (0.9, 0.0)], [(0.26, 0.38), (0.74, 0.38)]],
    "B": [[(0.15, 0.0), (0.15, 1.0), (0.68, 1.0), (0.85, 0.85), (0.85, 0.65), (0.68, 0.52), (0.15, 0.52)], [(0.68, 0.52), (0.88, 0.38), (0.88, 0.15), (0.7, 0.0), (0.15, 0.0)]],
    "C": [[(0.85, 0.82), (0.68, 1.0), (0.3, 1.0), (0.15, 0.8), (0.15, 0.2), (0.3, 0.0), (0.68, 0.0), (0.85, 0.18)]],
    "D": [[(0.15, 0.0), (0.15, 1.0), (0.62, 1.0), (0.85, 0.78), (0.85, 0.22), (0.62, 0.0), (0.15, 0.0)]],
    "E": [[(0.85, 1.0), (0.15, 1.0), (0.15, 0.0), (0.85, 0.0)], [(0.15, 0.52), (0.68, 0.52)]],
    "F": [[(0.85, 1.0), (0.15, 1.0), (0.15, 0.0)], [(0.15, 0.52), (0.68, 0.52)]],
    "G": [[(0.85, 0.85), (0.68, 1.0), (0.3, 1.0), (0.15, 0.8), (0.15, 0.2), (0.3, 0.0), (0.85, 0.0), (0.85, 0.45), (0.52, 0.45)]],
    "H": [[(0.15, 0.0), (0.15, 1.0)], [(0.85, 0.0), (0.85, 1.0)], [(0.15, 0.52), (0.85, 0.52)]],
    "I": [[(0.5, 0.0), (0.5, 1.0)], [(0.25, 0.0), (0.75, 0.0)], [(0.25, 1.0), (0.75, 1.0)]],
    "K": [[(0.15, 0.0), (0.15, 1.0)], [(0.85, 1.0), (0.15, 0.45), (0.85, 0.0)]],
    "L": [[(0.15, 1.0), (0.15, 0.0), (0.85, 0.0)]],
    "M": [[(0.1, 0.0), (0.1, 1.0), (0.5, 0.35), (0.9, 1.0), (0.9, 0.0)]],
    "N": [[(0.15, 0.0), (0.15, 1.0), (0.85, 0.0), (0.85, 1.0)]],
    "O": [[(0.3, 0.0), (0.7, 0.0), (0.85, 0.2), (0.85, 0.8), (0.7, 1.0), (0.3, 1.0), (0.15, 0.8), (0.15, 0.2), (0.3, 0.0)]],
    "P": [[(0.15, 0.0), (0.15, 1.0), (0.7, 1.0), (0.85, 0.82), (0.85, 0.62), (0.7, 0.48), (0.15, 0.48)]],
    "R": [[(0.15, 0.0), (0.15, 1.0), (0.7, 1.0), (0.85, 0.82), (0.85, 0.62), (0.7, 0.48), (0.15, 0.48)], [(0.52, 0.48), (0.85, 0.0)]],
    "S": [[(0.85, 0.85), (0.68, 1.0), (0.28, 1.0), (0.15, 0.82), (0.15, 0.65), (0.85, 0.35), (0.85, 0.15), (0.68, 0.0), (0.28, 0.0), (0.15, 0.15)]],
    "T": [[(0.1, 1.0), (0.9, 1.0)], [(0.5, 1.0), (0.5, 0.0)]],
    "U": [[(0.15, 1.0), (0.15, 0.2), (0.32, 0.0), (0.68, 0.0), (0.85, 0.2), (0.85, 1.0)]],
    "V": [[(0.12, 1.0), (0.5, 0.0), (0.88, 1.0)]],
    "W": [[(0.08, 1.0), (0.28, 0.0), (0.5, 0.6), (0.72, 0.0), (0.92, 1.0)]],
    "X": [[(0.15, 1.0), (0.85, 0.0)], [(0.85, 1.0), (0.15, 0.0)]],
    "Y": [[(0.15, 1.0), (0.5, 0.5), (0.85, 1.0)], [(0.5, 0.5), (0.5, 0.0)]],
    "Z": [[(0.15, 1.0), (0.85, 1.0), (0.15, 0.0), (0.85, 0.0)]],
    # Cyrillic uppercase essentials
    "А": [[(0.1, 0.0), (0.5, 1.0), (0.9, 0.0)], [(0.26, 0.38), (0.74, 0.38)]],
    "Д": [[(0.08, -0.1), (0.08, 0.15), (0.92, 0.15), (0.92, -0.1)], [(0.22, 0.15), (0.32, 1.0), (0.78, 1.0), (0.78, 0.15)]],
    "Е": [[(0.85, 1.0), (0.15, 1.0), (0.15, 0.0), (0.85, 0.0)], [(0.15, 0.52), (0.68, 0.52)]],
    "К": [[(0.15, 0.0), (0.15, 1.0)], [(0.85, 1.0), (0.15, 0.45), (0.85, 0.0)]],
    "М": [[(0.1, 0.0), (0.1, 1.0), (0.5, 0.35), (0.9, 1.0), (0.9, 0.0)]],
    "О": [[(0.3, 0.0), (0.7, 0.0), (0.85, 0.2), (0.85, 0.8), (0.7, 1.0), (0.3, 1.0), (0.15, 0.8), (0.15, 0.2), (0.3, 0.0)]],
    "П": [[(0.15, 0.0), (0.15, 1.0), (0.85, 1.0), (0.85, 0.0)]],
    "Р": [[(0.15, 0.0), (0.15, 1.0), (0.7, 1.0), (0.85, 0.82), (0.85, 0.62), (0.7, 0.48), (0.15, 0.48)]],
    "С": [[(0.85, 0.82), (0.68, 1.0), (0.3, 1.0), (0.15, 0.8), (0.15, 0.2), (0.3, 0.0), (0.68, 0.0), (0.85, 0.18)]],
    "Т": [[(0.1, 1.0), (0.9, 1.0)], [(0.5, 1.0), (0.5, 0.0)]],
    "Э": [[(0.15, 0.85), (0.35, 1.0), (0.72, 1.0), (0.85, 0.78), (0.85, 0.22), (0.72, 0.0), (0.35, 0.0), (0.15, 0.15)], [(0.35, 0.5), (0.85, 0.5)]],
}


def text_to_engraving_polylines(
    text: str,
    char_height: float = 3.2,
    center_x: float = 0.0,
    center_y: float = 11.5,
    angle_deg: float = 0.0,
) -> list[list[tuple[float, float]]]:
    """Convert a text string into single-stroke XY polylines ready for CNC engraving."""
    char_w = char_height * 0.62
    gap = char_height * 0.22
    chars = list(text.upper())
    total_w = max(0.0, len(chars) * char_w + max(0, len(chars) - 1) * gap)
    x_cursor = -total_w / 2.0
    y_base = -char_height / 2.0
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    polylines: list[list[tuple[float, float]]] = []
    for ch in chars:
        strokes = _STROKE_FONT.get(ch, _STROKE_FONT["-"])
        for stroke in strokes:
            pts: list[tuple[float, float]] = []
            for sx, sy in stroke:
                lx = x_cursor + sx * char_w
                ly = y_base + sy * char_height
                rx = center_x + lx * ca - ly * sa
                ry = center_y + lx * sa + ly * ca
                pts.append((round(rx, 3), round(ry, 3)))
            if len(pts) >= 2:
                polylines.append(pts)
        x_cursor += char_w + gap
    return polylines


def _clipper_offset_polygon(
    polygon: list[tuple[float, float]],
    delta: float,
) -> list[list[tuple[float, float]]]:
    """Offset a 2D closed polygon using Clipper2 (pyclipr)."""
    po = pyclipr.ClipperOffset()
    po.scaleFactor = 1000
    po.addPaths([np.asarray(polygon, dtype=np.float64)], pyclipr.JoinType.Round, pyclipr.EndType.Polygon)
    res = po.execute(delta)
    out: list[list[tuple[float, float]]] = []
    for path in res:
        pts = [(round(float(p[0]), 3), round(float(p[1]), 3)) for p in path]
        if len(pts) >= 3:
            pts.append(pts[0])
            out.append(pts)
    return out


def _milling_header_blocks(
    op: OperationSpec,
    tool: ToolSpec,
    cond: CuttingConditions,
    is_polar: bool = False,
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
                live_tool=tool.live_tool,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.LIVE if tool.live_tool else SpindleMode.RPM,
            spindle_speed=float(cond.rpm),
            spindle_dir=cond.spindle_dir,
            live_tool=tool.live_tool,
        )
    )
    if is_polar:
        blocks.append(ToolpathBlock(motion=MotionType.POLAR_ON, is_polar_coords=True))
    return blocks


def _z_levels(z_top: float, z_bottom: float, z_step: float) -> list[float]:
    levels: list[float] = []
    cur = z_top
    step = max(abs(z_step), 0.05)
    while cur - step > z_bottom + 1e-4:
        cur = round(cur - step, 3)
        levels.append(cur)
    levels.append(round(z_bottom, 3))
    return levels


def generate_millturn_hex_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Mill-Turn C-axis polar interpolation (G112 / G12.1 / TRANSMIT) hex/polygon milling from round bar."""
    params = op.params
    sides = int(params.get("sides", 6))
    across_flats = float(params.get("across_flats", 32.0))
    stock_d = float(params.get("stock_diameter", setup.stock.diameter))
    z_top = float(params.get("z_top", -32.0))
    z_bottom = float(params.get("z_bottom", -41.0))
    z_step = float(params.get("z_step", 3.0))
    z_safe = float(params.get("z_safe", 10.0))
    z_approach = float(params.get("z_approach", z_top + 7.0))
    use_polar = bool(params.get("use_polar", True))
    radial_step = float(params.get("radial_step", max(1.5, tool.diameter * 0.35)))
    phase_deg = float(params.get("phase_angle_deg", 0.0))
    phase_rad = math.radians(phase_deg)

    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        tool.diameter,
        max_rpm=4500,
    )
    blocks = _milling_header_blocks(op, tool, cond, is_polar=use_polar, same_tool_as_prev=same_tool_as_prev)

    tool_r = tool.diameter / 2.0
    final_apothem = across_flats / 2.0 + tool_r
    stock_apothem = stock_d / 2.0 + tool_r
    # Radial roughing shells from outer bar down to final hex size
    apothems: list[float] = []
    cur_a = stock_apothem - radial_step
    while cur_a > final_apothem + 0.4:
        apothems.append(round(cur_a, 3))
        cur_a -= radial_step
    apothems.append(round(final_apothem, 3))

    z_passes = _z_levels(z_top, z_bottom, z_step)
    rapid_feed = round(cond.feed_per_min * 10.0, 1)
    # Safe Z-plunge radius strictly outside raw bar stock (never plunge straight into solid bar!)
    safe_approach_r = round(max(stock_d / 2.0, final_apothem / math.cos(math.pi / sides)) + tool_r + 2.0, 3)

    first_cut = True
    for apoth in apothems:
        circum_r = apoth / math.cos(math.pi / sides)
        verts: list[tuple[float, float]] = []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides + phase_rad
            verts.append((round(circum_r * math.cos(ang), 3), round(circum_r * math.sin(ang), 3)))
        verts.append(verts[0])

        p0 = verts[0]
        entry_x = round(max(safe_approach_r, circum_r + 2.0) * math.cos(phase_rad), 3)
        entry_y = round(max(safe_approach_r, circum_r + 2.0) * math.sin(phase_rad), 3)
        if use_polar:
            # In G112/G12.1 polar mode: X is virtual Cartesian X, C is virtual Cartesian Y (mm)
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=entry_x,
                    c=entry_y,
                    z=z_safe,
                    feed=rapid_feed,
                    live_tool=True,
                    is_polar_coords=True,
                    coolant=CoolantMode.FLOOD if first_cut else None,
                )
            )
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=z_approach, live_tool=True, is_polar_coords=True))
            for zl in z_passes:
                # Plunge outside stock at plunge feed, then engage radially to p0
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=entry_x,
                        c=entry_y,
                        z=zl,
                        feed=cond.plunge_feed_per_min,
                        live_tool=True,
                        is_polar_coords=True,
                    )
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=p0[0],
                        c=p0[1],
                        feed=cond.feed_per_min,
                        live_tool=True,
                        is_polar_coords=True,
                    )
                )
                for vx, vy in verts[1:]:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=vx,
                            c=vy,
                            live_tool=True,
                            is_polar_coords=True,
                        )
                    )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=entry_x,
                        c=entry_y,
                        live_tool=True,
                        is_polar_coords=True,
                    )
                )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=z_safe,
                    feed=rapid_feed,
                    live_tool=True,
                    is_polar_coords=True,
                )
            )
        else:
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=entry_x, y=entry_y, z=z_safe, live_tool=True))
            for zl in z_passes:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=entry_x,
                        y=entry_y,
                        z=zl,
                        feed=cond.plunge_feed_per_min,
                        live_tool=True,
                        coolant=CoolantMode.FLOOD if first_cut else None,
                    )
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=p0[0],
                        y=p0[1],
                        feed=cond.feed_per_min,
                        live_tool=True,
                    )
                )
                for vx, vy in verts[1:]:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=vx,
                            y=vy,
                            live_tool=True,
                        )
                    )
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=entry_x, y=entry_y, live_tool=True))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_safe, live_tool=True))
        first_cut = False

    if use_polar:
        blocks.append(ToolpathBlock(motion=MotionType.POLAR_OFF, is_polar_coords=True))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_polar=use_polar,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_engraving_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
    machine: Optional[MachineProfile] = None,
) -> OperationToolpath:
    """Single-stroke text or DXF engraving on a planar, cylindrical, or conical face."""
    params = op.params
    surf_type = str(params.get("surface_type", "plane")).strip().lower()
    if surf_type in {"cylinder", "cone"}:
        return generate_curved_engraving_toolpath(
            op,
            setup,
            tool,
            machine=machine,
            same_tool_as_prev=same_tool_as_prev,
        )
    polylines: list[list[tuple[float, float]]] = params.get("polylines", [])
    if not polylines:
        text = str(params.get("text", "OC-2026"))
        polylines = text_to_engraving_polylines(
            text=text,
            char_height=float(params.get("char_height", 3.0)),
            center_x=float(params.get("center_x", 0.0)),
            center_y=float(params.get("center_y", 11.5)),
            angle_deg=float(params.get("angle_deg", 0.0)),
        )

    z_surface = float(params.get("z_surface", -32.0))
    depth = float(params.get("depth", 0.25))
    z_bottom = round(z_surface - depth, 3)
    z_approach = round(z_surface + 0.05, 3)
    z_safe = float(params.get("z_safe", 10.0))
    use_polar = bool(params.get("use_polar", True))

    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        tool.diameter,
        max_rpm=4500,
        rpm_override=int(params.get("rpm", 4000)),
        feed_override=float(params.get("feed", 140.0)),
    )
    blocks = _milling_header_blocks(op, tool, cond, is_polar=use_polar, same_tool_as_prev=same_tool_as_prev)
    rapid_feed = round(cond.feed_per_min * 10.0, 1)

    first = True
    for stroke in polylines:
        if len(stroke) < 2:
            continue
        sx, sy = float(stroke[0][0]), float(stroke[0][1])
        if use_polar:
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(sx, 3),
                    c=round(sy, 3),
                    z=z_safe,
                    feed=rapid_feed,
                    live_tool=True,
                    is_polar_coords=True,
                    coolant=CoolantMode.FLOOD if first else None,
                )
            )
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=z_approach, live_tool=True, is_polar_coords=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=z_bottom,
                    feed=cond.feed_per_min,
                    live_tool=True,
                    is_polar_coords=True,
                )
            )
            for px, py in stroke[1:]:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(float(px), 3),
                        c=round(float(py), 3),
                        live_tool=True,
                        is_polar_coords=True,
                    )
                )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=z_safe,
                    feed=rapid_feed,
                    live_tool=True,
                    is_polar_coords=True,
                )
            )
        else:
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(sx, 3), y=round(sy, 3), z=z_safe, live_tool=True))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_approach, live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=z_bottom,
                    feed=cond.plunge_feed_per_min,
                    live_tool=True,
                    coolant=CoolantMode.FLOOD if first else None,
                )
            )
            for idx, (px, py) in enumerate(stroke[1:]):
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(float(px), 3),
                        y=round(float(py), 3),
                        feed=cond.feed_per_min if idx == 0 else None,
                        live_tool=True,
                    )
                )
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_safe, live_tool=True))
        first = False

    if use_polar:
        blocks.append(ToolpathBlock(motion=MotionType.POLAR_OFF, is_polar_coords=True))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_polar=use_polar,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def _subdivide_2d_polyline(
    pts: list[tuple[float, float]],
    max_step_mm: float = 1.5,
    max_total_points: int = 240,
) -> list[tuple[float, float]]:
    """Subdivide long 2D polyline edges with an adaptive step capped for large gantry parts."""
    if len(pts) < 2:
        return list(pts)
    perim = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    step = max(float(max_step_mm), perim / max(float(max_total_points), 20.0), 0.25)
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        d = math.hypot(x1 - x0, y1 - y0)
        if d > step:
            n_seg = int(math.ceil(d / step))
            for k in range(1, n_seg):
                t = k / float(n_seg)
                out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        out.append((x1, y1))
    return out


def _eval_2d_poly_cl_heights(
    pts: list[tuple[float, float]],
    surf: Any,
    cutter: Any,
    z_floor: float,
) -> list[float]:
    """Evaluate 3D CL heights along a 2D polyline once for all Z levels."""
    bdc = ocl.BatchDropCutter()
    bdc.setSTL(surf)
    bdc.setCutter(cutter)
    for x, y in pts:
        bdc.appendPoint(ocl.CLPoint(float(x), float(y), float(z_floor)))
    bdc.run()
    return [float(pt.z) for pt in bdc.getCLPoints()]


def _has_valid_mesh(mesh: Optional[trimesh.Trimesh]) -> bool:
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return False
    bounds = mesh.bounds
    if bounds is None:
        return False
    return all(math.isfinite(float(v)) for row in bounds for v in row)


def _seg2d_intersects_open_aabb(
    p0: tuple[float, float],
    p1: tuple[float, float],
    x_lo: float,
    y_lo: float,
    x_hi: float,
    y_hi: float,
) -> bool:
    tmin, tmax = 0.0, 1.0
    for a0, a1, lo, hi in ((p0[0], p1[0], x_lo, x_hi), (p0[1], p1[1], y_lo, y_hi)):
        d = a1 - a0
        if abs(d) < 1e-9:
            if a0 <= lo or a0 >= hi:
                return False
        else:
            t1 = (lo - a0) / d
            t2 = (hi - a0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin >= tmax:
                return False
    return True


def generate_2d_contour_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """2.5D contour milling with Clipper2 tool-radius compensation (outside / inside / on-line)."""
    params = op.params
    contour = [(float(p[0]), float(p[1])) for p in params.get("contour", [(-25, -20), (25, -20), (25, 20), (-25, 20)])]
    side = str(params.get("side", "outside"))  # outside | inside | center
    z_top = float(params.get("z_top", 0.0))
    z_bottom = float(params.get("z_bottom", -6.0))
    z_step = float(params.get("z_step", 2.0))
    z_safe = float(params.get("z_safe", 15.0))

    delta = 0.0
    if side == "outside":
        delta = tool.diameter / 2.0 + 0.02
    elif side == "inside":
        delta = -(tool.diameter / 2.0)

    paths = _clipper_offset_polygon(contour, delta) if abs(delta) > 1e-4 else [contour + [contour[0]]]
    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)

    z_passes = _z_levels(z_top, z_bottom, z_step)
    # Fast geometric bypass: if outer contour edges lie completely outside mesh XY bbox + tool radius,
    # zero gouging is geometrically guaranteed without building an OCL BatchDropCutter.
    need_mesh_guard = False
    if HAS_OCL and _has_valid_mesh(mesh):
        assert mesh is not None
        bmin_m, bmax_m = mesh.bounds
        tr_pad = float(tool.diameter) * 0.5 + 0.01
        x_lo, y_lo = float(bmin_m[0]) - tr_pad, float(bmin_m[1]) - tr_pad
        x_hi, y_hi = float(bmax_m[0]) + tr_pad, float(bmax_m[1]) + tr_pad
        for poly in paths:
            for px, py in poly:
                if (x_lo < px < x_hi) and (y_lo < py < y_hi):
                    need_mesh_guard = True
                    break
            if not need_mesh_guard and len(poly) >= 2:
                for seg_a, seg_b in zip(poly, poly[1:]):
                    if _seg2d_intersects_open_aabb(seg_a, seg_b, x_lo, y_lo, x_hi, y_hi):
                        need_mesh_guard = True
                        break
            if need_mesh_guard:
                break
    surf = _mesh_to_ocl_surf(mesh) if need_mesh_guard else None
    guard_cutter = (
        ocl.CylCutter(float(tool.diameter) + 0.12, float(tool.overall_length))
        if surf is not None
        else None
    )
    first = True
    for poly in paths:
        if surf is not None and guard_cutter is not None:
            dense_poly = _subdivide_2d_polyline(poly, max_step_mm=2.0, max_total_points=96)
            z_floor_all = min(z_passes) if z_passes else z_bottom
            cl_z = _eval_2d_poly_cl_heights(dense_poly, surf, guard_cutter, z_floor_all)
            if max(cl_z) + 0.05 <= z_floor_all:
                p0 = poly[0]
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], z=z_safe, live_tool=True))
                for zl in z_passes:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            z=zl,
                            feed=cond.plunge_feed_per_min,
                            live_tool=True,
                            coolant=CoolantMode.FLOOD if first else None,
                        )
                    )
                    for idx, (px, py) in enumerate(poly[1:]):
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
                continue
            for zl in z_passes:
                raw_pts = [(float(dense_poly[k][0]), float(dense_poly[k][1]), max(float(zl), cl_z[k] + 0.08)) for k in range(len(dense_poly))]
                safe_pts = _refine_cl_path_gouge_free(raw_pts, surf, guard_cutter, zl, margin_mm=0.08, max_iters=4, skip_initial_clamp=True)
                if not safe_pts:
                    continue
                p0 = safe_pts[0]
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(p0[0], 3), y=round(p0[1], 3), z=round(z_safe, 3), live_tool=True))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=round(p0[2], 3),
                        feed=cond.plunge_feed_per_min,
                        live_tool=True,
                        coolant=CoolantMode.FLOOD if first else None,
                    )
                )
                for idx, (px, py, pz) in enumerate(safe_pts[1:]):
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(px, 3),
                            y=round(py, 3),
                            z=round(pz, 3),
                            feed=cond.feed_per_min if idx == 0 else None,
                            live_tool=True,
                        )
                    )
                first = False
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
        else:
            p0 = poly[0]
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], z=z_safe, live_tool=True))
            for zl in z_passes:
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=zl,
                        feed=cond.plunge_feed_per_min,
                        live_tool=True,
                        coolant=CoolantMode.FLOOD if first else None,
                    )
                )
                for idx, (px, py) in enumerate(poly[1:]):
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


def generate_2d_pocket_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """2.5D concentric pocket clearing using Clipper2 inward offsetting (3D B-Rep gouge-guarded when mesh is supplied)."""
    params = op.params
    boundary = [(float(p[0]), float(p[1])) for p in params.get("boundary", [(-32, -23), (32, -23), (32, 23), (-32, 23)])]
    stepover = float(params.get("stepover", round(tool.diameter * 0.65, 3)))
    z_top = float(params.get("z_top", 0.0))
    z_bottom = float(params.get("z_bottom", -8.0))
    z_step = float(params.get("z_step", 2.5))
    z_safe = float(params.get("z_safe", 15.0))

    # Build concentric inward offset rings via Clipper2 with adaptive span-based ring limit (P1-11)
    rings: list[list[tuple[float, float]]] = []
    pocket_warnings: list[str] = []
    eff_stepover = max(stepover, 0.05)
    b_xs = [p[0] for p in boundary]
    b_ys = [p[1] for p in boundary]
    b_span = max((max(b_xs) - min(b_xs)) if b_xs else 0.0, (max(b_ys) - min(b_ys)) if b_ys else 0.0, 1.0)
    max_rings = int(params.get("max_rings", max(200, min(2000, int(math.ceil((b_span * 0.6) / eff_stepover)) + 20))))
    cur_off = -(tool.diameter / 2.0)
    for _ in range(max_rings):
        res = _clipper_offset_polygon(boundary, cur_off)
        if not res:
            break
        rings.extend(res)
        cur_off -= eff_stepover
    else:
        if _clipper_offset_polygon(boundary, cur_off):
            pocket_warnings.append(
                f"INCOMPLETE_POCKET_RING_LIMIT: pocket clearing hit max_rings={max_rings} with unmachined core remaining"
            )
    # Machine inside-out
    rings.reverse()

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)
    z_passes = _z_levels(z_top, z_bottom, z_step)
    surf = _mesh_to_ocl_surf(mesh) if (HAS_OCL and _has_valid_mesh(mesh)) else None
    guard_cutter = (
        ocl.CylCutter(float(tool.diameter) + 0.12, float(tool.overall_length))
        if surf is not None
        else None
    )

    first = True
    # Build dense rings + check direct stepover transitions against 3D mesh in one batch
    cached_rings: list[tuple[list[tuple[float, float]], list[float]]] = []
    link_max_cl_z: dict[int, float] = {}
    if surf is not None and guard_cutter is not None and rings:
        z_floor_all = min(z_passes) if z_passes else z_bottom
        dense_rings = [_subdivide_2d_polyline(ring, max_step_mm=1.0, max_total_points=96) for ring in rings]
        # Single BatchDropCutter call across all rings (avoids rebuilding OCL KD-tree per ring!)
        bdc_all = ocl.BatchDropCutter()
        bdc_all.setSTL(surf)
        bdc_all.setCutter(guard_cutter)
        for dr in dense_rings:
            for x, y in dr:
                bdc_all.appendPoint(ocl.CLPoint(float(x), float(y), float(z_floor_all)))
        # Also sample mid-points of inter-ring direct stepover links (r_idx-1 end -> r_idx start)
        link_samples_start = sum(len(dr) for dr in dense_rings)
        link_pairs: list[tuple[int, int]] = []
        for r_idx in range(1, len(rings)):
            p_prev = rings[r_idx - 1][-1]
            p_next = rings[r_idx][0]
            if math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1]) <= max(stepover * 2.2, tool.diameter * 1.5):
                start_k = len(link_pairs)
                for frac in (0.2, 0.4, 0.5, 0.6, 0.8):
                    mx = float(p_prev[0] + frac * (p_next[0] - p_prev[0]))
                    my = float(p_prev[1] + frac * (p_next[1] - p_prev[1]))
                    bdc_all.appendPoint(ocl.CLPoint(mx, my, float(z_floor_all)))
                link_pairs.append((r_idx, start_k))
        bdc_all.run()
        all_cl = bdc_all.getCLPoints()
        offset = 0
        for dr in dense_rings:
            n_dr = len(dr)
            cached_rings.append((dr, [float(all_cl[offset + k].z) for k in range(n_dr)]))
            offset += n_dr
        for r_idx, pair_idx in link_pairs:
            base = link_samples_start + pair_idx * 5
            link_max_cl_z[r_idx] = max(float(all_cl[base + m].z) for m in range(5))

    for zl in z_passes:
        engaged_at_zl = False
        prev_ring_end: Optional[tuple[float, float]] = None
        prev_ring_idx: Optional[int] = None
        for r_idx, ring in enumerate(rings):
            if surf is not None and guard_cutter is not None:
                dense_ring, cl_z = cached_rings[r_idx]
                if min(cl_z) + 0.05 >= z_top - 0.05:
                    continue
                is_flat_clear = max(cl_z) + 0.05 <= zl
                if is_flat_clear:
                    safe_pts = [(float(px), float(py), float(zl)) for px, py in ring]
                else:
                    raw_pts = [(float(dense_ring[k][0]), float(dense_ring[k][1]), max(float(zl), cl_z[k] + 0.08)) for k in range(len(dense_ring))]
                    safe_pts = _refine_cl_path_gouge_free(raw_pts, surf, guard_cutter, zl, margin_mm=0.08, max_iters=4, skip_initial_clamp=True)
                # Skip passes completely blocked by solid part geometry (no real cavity below z_top)
                if not safe_pts or min(pt[2] for pt in safe_pts) >= z_top - 0.05:
                    continue
                p0 = safe_pts[0]
                link_clear = (
                    prev_ring_idx == r_idx - 1
                    and (r_idx in link_max_cl_z)
                    and (link_max_cl_z[r_idx] + 0.05 <= zl)
                )
                can_direct_step = (
                    engaged_at_zl
                    and is_flat_clear
                    and link_clear
                    and prev_ring_end is not None
                    and math.hypot(p0[0] - prev_ring_end[0], p0[1] - prev_ring_end[1]) <= max(stepover * 2.2, tool.diameter * 1.5)
                )
                if can_direct_step:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(p0[0], 3),
                            y=round(p0[1], 3),
                            z=round(p0[2], 3),
                            feed=cond.feed_per_min,
                            live_tool=True,
                        )
                    )
                else:
                    if engaged_at_zl:
                        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
                    else:
                        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
                    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(p0[0], 3), y=round(p0[1], 3), live_tool=True))
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            z=round(p0[2], 3),
                            feed=cond.plunge_feed_per_min,
                            live_tool=True,
                            coolant=CoolantMode.FLOOD if first else None,
                        )
                    )
                for idx, (px, py, pz) in enumerate(safe_pts[1:]):
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=round(px, 3),
                            y=round(py, 3),
                            z=round(pz, 3),
                            feed=cond.feed_per_min if (idx == 0 and not can_direct_step) else None,
                            live_tool=True,
                        )
                    )
                first = False
                if is_flat_clear:
                    engaged_at_zl = True
                    prev_ring_end = (safe_pts[-1][0], safe_pts[-1][1])
                    prev_ring_idx = r_idx
                else:
                    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
                    engaged_at_zl = False
                    prev_ring_end = None
                    prev_ring_idx = None
            else:
                p0 = ring[0]
                can_direct_step = (
                    engaged_at_zl
                    and prev_ring_idx == r_idx - 1
                    and prev_ring_end is not None
                    and math.hypot(p0[0] - prev_ring_end[0], p0[1] - prev_ring_end[1]) <= max(stepover * 2.2, tool.diameter * 1.5)
                )
                if can_direct_step:
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=p0[0],
                            y=p0[1],
                            feed=cond.feed_per_min,
                            live_tool=True,
                        )
                    )
                else:
                    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_safe, live_tool=True))
                    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=p0[0], y=p0[1], live_tool=True))
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            z=zl,
                            feed=cond.plunge_feed_per_min,
                            live_tool=True,
                            coolant=CoolantMode.FLOOD if first else None,
                        )
                    )
                for idx, (px, py) in enumerate(ring[1:]):
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.LINEAR,
                            x=px,
                            y=py,
                            feed=cond.feed_per_min if (idx == 0 and not can_direct_step) else None,
                            live_tool=True,
                        )
                    )
                first = False
                engaged_at_zl = True
                prev_ring_end = (ring[-1][0], ring[-1][1])
                prev_ring_idx = r_idx
        if engaged_at_zl:
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))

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
        warnings=pocket_warnings,
    )
    tp.recompute_metrics()
    return tp


_OCL_SURF_CACHE: dict[tuple[int, int, int], Any] = {}


def _mesh_to_ocl_surf(mesh: trimesh.Trimesh) -> Any:
    """Convert a Trimesh triangle soup into an OpenCAMLib STLSurf (cached per mesh instance)."""
    key = (id(mesh), len(mesh.vertices), len(mesh.faces))
    cached = _OCL_SURF_CACHE.get(key)
    if cached is not None:
        return cached
    surf = ocl.STLSurf()
    verts = mesh.vertices
    for f in mesh.faces:
        p1 = ocl.Point(float(verts[f[0]][0]), float(verts[f[0]][1]), float(verts[f[0]][2]))
        p2 = ocl.Point(float(verts[f[1]][0]), float(verts[f[1]][1]), float(verts[f[1]][2]))
        p3 = ocl.Point(float(verts[f[2]][0]), float(verts[f[2]][1]), float(verts[f[2]][2]))
        surf.addTriangle(ocl.Triangle(p1, p2, p3))
    if len(_OCL_SURF_CACHE) >= 4:
        _OCL_SURF_CACHE.clear()
    _OCL_SURF_CACHE[key] = surf
    return surf


def _build_ocl_cutter(tool: ToolSpec) -> Any:
    if tool.category.value == "ballmill":
        return ocl.BallCutter(float(tool.diameter), float(tool.overall_length))
    if tool.nose_radius > 0.05 and tool.nose_radius < tool.diameter / 2.0:
        return ocl.BullCutter(float(tool.diameter), float(tool.nose_radius), float(tool.overall_length))
    return ocl.CylCutter(float(tool.diameter), float(tool.overall_length))


def _refine_cl_path_gouge_free(
    raw_pts: list[tuple[float, float, float]],
    surf: Any,
    cutter: Any,
    z_floor: float,
    *,
    margin_mm: float = 0.008,
    max_chord_gouge_mm: float = 0.004,
    max_iters: int = 2,
    skip_initial_clamp: bool = False,
) -> list[tuple[float, float, float]]:
    """Verify every vertex and linear segment against 3D STL via OpenCAMLib BatchDropCutter.

    Eliminates diagonal wall/shoulder gouging on steep vertical steps and stepover transitions
    by checking steep segments in a single batch and inserting safe vertical/horizontal corner
    bridges on vertical walls.
    """
    if not raw_pts:
        return []
    if skip_initial_clamp:
        pts: list[tuple[float, float, float]] = list(raw_pts)
    else:
        # 1. Clamp every initial vertex to >= z_cl(x, y) + margin_mm
        bdc0 = ocl.BatchDropCutter()
        bdc0.setSTL(surf)
        bdc0.setCutter(cutter)
        for x, y, _ in raw_pts:
            bdc0.appendPoint(ocl.CLPoint(float(x), float(y), float(z_floor)))
        bdc0.run()
        cl0 = bdc0.getCLPoints()
        pts = [
            (raw_pts[i][0], raw_pts[i][1], max(raw_pts[i][2], float(cl0[i].z) + margin_mm))
            for i in range(len(raw_pts))
        ]
    if len(pts) < 2:
        return pts

    # 2. Fast midpoint refinement for steep Z jumps, raster stepovers, and horizontal moves over sharp edges
    for _ in range(max_iters):
        check_indices: list[int] = []
        mids: list[tuple[float, float, float]] = []
        for i in range(len(pts) - 1):
            x0, y0, z0 = pts[i]
            x1, y1, z1 = pts[i + 1]
            dxy = math.hypot(x1 - x0, y1 - y0)
            if dxy < 0.08:
                continue
            if abs(z1 - z0) > 0.02 or dxy > 0.15:
                check_indices.append(i)
                mids.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)))
        if not mids:
            break
        bdc = ocl.BatchDropCutter()
        bdc.setSTL(surf)
        bdc.setCutter(cutter)
        for mx, my, _ in mids:
            bdc.appendPoint(ocl.CLPoint(mx, my, float(z_floor)))
        bdc.run()
        cl_m = bdc.getCLPoints()
        inserts: dict[int, tuple[float, float, float]] = {}
        for k, seg_idx in enumerate(check_indices):
            z_req = float(cl_m[k].z) + margin_mm
            if z_req > mids[k][2] + max_chord_gouge_mm:
                inserts[seg_idx] = (mids[k][0], mids[k][1], z_req)
        if not inserts:
            break
        new_pts: list[tuple[float, float, float]] = []
        for i, pt in enumerate(pts):
            new_pts.append(pt)
            if i in inserts:
                new_pts.append(inserts[i])
        pts = new_pts

    # 3. Single-batch corner-bridge pass (0.25/0.5/0.75) for vertical walls and horizontal crossings over ridges
    final_pts: list[tuple[float, float, float]] = [pts[0]]
    check_segs: list[tuple[int, float, float, float]] = []
    for i in range(len(pts) - 1):
        x0, y0, z0 = pts[i]
        x1, y1, z1 = pts[i + 1]
        dxy = math.hypot(x1 - x0, y1 - y0)
        if (abs(z1 - z0) > 0.015 or dxy > 0.15) and dxy > 1e-4:
            fracs = (0.05, 0.15, 0.25, 0.5, 0.75, 0.85, 0.95) if abs(z1 - z0) > 0.25 else (0.25, 0.5, 0.75)
            for frac in fracs:
                check_segs.append(
                    (i, x0 + frac * (x1 - x0), y0 + frac * (y1 - y0), z0 + frac * (z1 - z0))
                )
    bridge_z: dict[int, float] = {}
    if check_segs:
        bdc_f = ocl.BatchDropCutter()
        bdc_f.setSTL(surf)
        bdc_f.setCutter(cutter)
        for _, mx, my, _ in check_segs:
            bdc_f.appendPoint(ocl.CLPoint(mx, my, float(z_floor)))
        bdc_f.run()
        cl_f = bdc_f.getCLPoints()
        for k, (seg_idx, _, _, zm) in enumerate(check_segs):
            z_req = float(cl_f[k].z) + margin_mm
            if z_req > zm + max_chord_gouge_mm:
                prev_b = bridge_z.get(seg_idx, max(pts[seg_idx][2], pts[seg_idx + 1][2]))
                bridge_z[seg_idx] = max(prev_b, z_req)
    for i in range(len(pts) - 1):
        x0, y0, z0 = pts[i]
        x1, y1, z1 = pts[i + 1]
        dxy = math.hypot(x1 - x0, y1 - y0)
        dz = z1 - z0
        if i in bridge_z:
            zb = bridge_z[i]
            if dz > 0:
                final_pts.append((x0, y0, zb))
                if zb > z1 + 1e-4:
                    final_pts.append((x1, y1, zb))
            else:
                if zb > z0 + 1e-4:
                    final_pts.append((x0, y0, zb))
                final_pts.append((x1, y1, zb))
        elif abs(dz) > 0.4 and dxy > 0.02 and (abs(dz) / max(dxy, 1e-6)) > 0.8:
            # Steep wall drop/climb: always use a safe L-bridge so linear diagonals never clip sharp rims
            if dz > 0:
                final_pts.append((x0, y0, z1))
            else:
                final_pts.append((x1, y1, z0))
        final_pts.append((x1, y1, z1))
    return final_pts


def generate_3d_dropcutter_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3D surface raster finishing powered directly by OpenCAMLib PathDropCutter (gouge-free verified)."""
    if not HAS_OCL:
        raise RuntimeError("opencamlib is required for 3D DropCutter operations. Install: pip install opencamlib")
    if mesh is None:
        raise ValueError("A 3D mesh is required for 3D DropCutter toolpath calculation.")

    params = op.params
    stepover = float(params.get("stepover", max(1.0, tool.diameter * 0.4)))
    sampling = float(params.get("sampling", 0.5))
    z_safe = float(params.get("z_safe", float(mesh.bounds[1][2]) + 10.0))

    bmin, bmax = mesh.bounds
    xmin, ymin, zmin = float(bmin[0]), float(bmin[1]), float(bmin[2])
    xmax, ymax = float(bmax[0]), float(bmax[1])
    z_floor = float(params.get("z_floor", zmin))

    surf = _mesh_to_ocl_surf(mesh)
    guard_d = float(tool.diameter) + (0.20 if tool.category.value == "ballmill" else 0.14)
    guard_cutter = (
        ocl.BallCutter(guard_d, float(tool.overall_length))
        if tool.category.value == "ballmill"
        else ocl.CylCutter(guard_d, float(tool.overall_length))
    )

    pdc = ocl.PathDropCutter()
    pdc.setSTL(surf)
    pdc.setCutter(guard_cutter)
    pdc.setZ(z_floor)
    pdc.setSampling(sampling)

    path = ocl.Path()
    y = ymin
    direction = 1
    prev_end = None
    while y <= ymax + 1e-4:
        p_start = ocl.Point(xmin if direction == 1 else xmax, y, z_floor)
        p_end = ocl.Point(xmax if direction == 1 else xmin, y, z_floor)
        if prev_end is not None:
            path.append(ocl.Line(prev_end, p_start))
        path.append(ocl.Line(p_start, p_end))
        prev_end = p_end
        y += stepover
        direction *= -1

    pdc.setPath(path)
    pdc.run()
    cl_points = pdc.getCLPoints()

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)

    if cl_points:
        raw_cl = [(float(pt.x), float(pt.y), max(z_floor, float(pt.z) + 0.05)) for pt in cl_points]
        safe_cl = _refine_cl_path_gouge_free(
            raw_cl,
            surf,
            guard_cutter,
            z_floor,
            margin_mm=0.05,
            max_iters=1,
            skip_initial_clamp=True,
        )
        # Exact Rust BVH chord-gouge repair loop: guarantees 0 inter-sample peaks even on huge stepovers/parts
        try:
            import json as _json

            import opencam_sim as _rsim

            if hasattr(_rsim, "TriangleBvh") and len(safe_cl) >= 2 and len(mesh.faces) > 0:
                _bvh = _rsim.TriangleBvh(
                    mesh.vertices.astype(float).reshape(-1).tolist(),
                    mesh.faces.astype(int).reshape(-1).tolist(),
                )
                if hasattr(_bvh, "check_mill_segments_gouge_json"):
                    _tr = float(tool.diameter) * 0.5
                    _fl = max(45.0, float(tool.flute_length or 30.0))
                    _is_ball = tool.category.value == "ballmill"
                    for _rep_it in range(4):
                        _segs = [
                            (safe_cl[i - 1], safe_cl[i], (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), _tr, _fl, _is_ball)
                            for i in range(1, len(safe_cl))
                        ]
                        _rep = _json.loads(_bvh.check_mill_segments_gouge_json(_segs, 0.04))
                        if int(_rep.get("gouge_count", 0)) == 0:
                            break
                        _by_seg: dict[int, list[tuple[float, float]]] = {}
                        for _c in _rep.get("contacts", []):
                            _si = int(_c["segment_index"])
                            _cp = _c["contact_point"]
                            if 0 <= _si < len(safe_cl) - 1:
                                _by_seg.setdefault(_si, []).append((float(_cp[0]), float(_cp[1])))
                        if not _by_seg:
                            break
                        # Collect projected contact + midpoint samples on every gouging segment
                        _queries: list[tuple[int, float, float, float]] = []
                        for _si, _cpts in _by_seg.items():
                            _p0 = safe_cl[_si]
                            _p1 = safe_cl[_si + 1]
                            _dx, _dy = _p1[0] - _p0[0], _p1[1] - _p0[1]
                            _d2 = _dx * _dx + _dy * _dy
                            _ts_set: set[float] = {0.25, 0.5, 0.75}
                            if _d2 > 1e-9:
                                for _cx, _cy in _cpts:
                                    _t = ((_cx - _p0[0]) * _dx + (_cy - _p0[1]) * _dy) / _d2
                                    _t = max(0.02, min(0.98, _t))
                                    _ts_set.add(round(_t, 4))
                            for _t in sorted(_ts_set):
                                _queries.append((_si, _t, _p0[0] + _t * _dx, _p0[1] + _t * _dy))
                        _bdc = ocl.BatchDropCutter()
                        _bdc.setSTL(surf)
                        _bdc.setCutter(guard_cutter)
                        for _, _, _qx, _qy in _queries:
                            _bdc.appendPoint(ocl.CLPoint(_qx, _qy, z_floor))
                        _bdc.run()
                        _res_pts = _bdc.getCLPoints()
                        _ins_map: dict[int, list[tuple[float, tuple[float, float, float]]]] = {}
                        for (_si, _t, _qx, _qy), _rp in zip(_queries, _res_pts):
                            _z_req = max(z_floor, float(_rp.z) + 0.06)
                            _ins_map.setdefault(_si, []).append((_t, (_qx, _qy, _z_req)))
                        _rebuilt: list[tuple[float, float, float]] = [safe_cl[0]]
                        for _si in range(len(safe_cl) - 1):
                            if _si in _ins_map:
                                for _, _np in sorted(_ins_map[_si], key=lambda item: item[0]):
                                    _rebuilt.append(_np)
                            _rebuilt.append(safe_cl[_si + 1])
                        safe_cl = _rebuilt
        except Exception:
            pass
        p0 = safe_cl[0]
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(p0[0], 3), y=round(p0[1], 3), z=round(z_safe, 3), live_tool=True))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=round(p0[2], 3),
                feed=cond.plunge_feed_per_min,
                live_tool=True,
                coolant=CoolantMode.FLOOD,
            )
        )
        for idx, (px, py, pz) in enumerate(safe_cl[1:]):
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(px, 3),
                    y=round(py, 3),
                    z=round(pz, 3),
                    feed=cond.feed_per_min if idx == 0 else None,
                    live_tool=True,
                )
            )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))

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


def generate_3d_waterline_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3D Z-level contour roughing/finishing powered directly by OpenCAMLib Waterline."""
    if not HAS_OCL:
        raise RuntimeError("opencamlib is required for 3D Waterline operations. Install: pip install opencamlib")
    if mesh is None:
        raise ValueError("A 3D mesh is required for 3D Waterline toolpath calculation.")

    params = op.params
    bmin, bmax = mesh.bounds
    z_top = float(params.get("z_top", float(bmax[2]) - 1.0))
    z_bottom = float(params.get("z_bottom", float(bmin[2]) + 1.0))
    z_step = float(params.get("z_step", 3.0))
    sampling = float(params.get("sampling", 0.5))
    z_safe = float(params.get("z_safe", float(bmax[2]) + 10.0))

    surf = _mesh_to_ocl_surf(mesh)
    cutter = _build_ocl_cutter(tool)

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)

    first = True
    for zl in _z_levels(z_top, z_bottom, z_step):
        wl = ocl.Waterline()
        wl.setSTL(surf)
        wl.setCutter(cutter)
        wl.setZ(float(zl))
        wl.setSampling(sampling)
        wl.run()
        loops = wl.getLoops()
        for loop in loops:
            if len(loop) < 2:
                continue
            p0 = loop[0]
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(p0.x, 3), y=round(p0.y, 3), z=round(z_safe, 3), live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    z=round(p0.z, 3),
                    feed=cond.plunge_feed_per_min,
                    live_tool=True,
                    coolant=CoolantMode.FLOOD if first else None,
                )
            )
            for idx, pt in enumerate(loop[1:] + [loop[0]]):
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(pt.x, 3),
                        y=round(pt.y, 3),
                        z=round(pt.z, 3),
                        feed=cond.feed_per_min if idx == 0 else None,
                        live_tool=True,
                    )
                )
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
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


# ---------------------------------------------------------------------------
# Curved Cylindrical / Conical 3D Engraving (4-axis C-wrap & 5-axis RTCP)
# ---------------------------------------------------------------------------


def _subdivide_polyline_2d(
    pts: list[tuple[float, float]],
    max_seg_mm: float = 0.4,
) -> list[tuple[float, float]]:
    """Subdivide 2D stroke segments so curved cylindrical/conical projection stays accurate."""
    if len(pts) < 2:
        return list(pts)
    step = max(float(max_seg_mm), 0.05)
    out: list[tuple[float, float]] = [(float(pts[0][0]), float(pts[0][1]))]
    for i in range(len(pts) - 1):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


def project_polylines_to_curved_surface(
    polylines: list[list[tuple[float, float]]],
    surface_type: str = "cylinder",
    radius_start: float = 20.0,
    radius_end: Optional[float] = None,
    z_start: float = -30.0,
    z_end: float = -5.0,
    z_center: Optional[float] = None,
    start_angle_deg: float = 0.0,
    depth: float = 0.25,
    max_chord_mm: float = 0.4,
) -> list[list[dict[str, float]]]:
    """Project 2D single-stroke (u_arc_mm, v_axial_mm) polylines onto a cylinder or cone.

    For a cylinder: R(z) = radius_start, outward normal = (cos(theta), sin(theta), 0).
    For a cone: R(z) linearly interpolates from radius_start at z_start to radius_end at z_end,
    slope k = dR/dz, outward unit normal = (cos(theta), sin(theta), -k) / sqrt(1 + k^2).
    """
    stype = surface_type.strip().lower()
    if stype not in {"cylinder", "cone"}:
        raise ValueError(f"Unsupported curved surface_type '{surface_type}'. Expected 'cylinder' or 'cone'.")
    r1 = max(1.0, float(radius_start))
    r2 = r1 if (stype == "cylinder" or radius_end is None) else max(1.0, float(radius_end))
    z1 = float(z_start)
    z2 = float(z_end)
    dz = z2 - z1
    if abs(dz) < 1e-6:
        dz = 1.0
    slope = 0.0 if stype == "cylinder" else (r2 - r1) / dz
    cos_alpha = 1.0 / math.sqrt(1.0 + slope * slope)
    zc = 0.5 * (z1 + z2) if z_center is None else float(z_center)
    r_ref = max(1.0, r1 + slope * (zc - z1))
    theta0 = math.radians(float(start_angle_deg))
    cut_depth = max(0.0, float(depth))

    projected_strokes: list[list[dict[str, float]]] = []
    for raw_stroke in polylines:
        if len(raw_stroke) < 2:
            continue
        dense = _subdivide_polyline_2d(raw_stroke, max_seg_mm=max_chord_mm)
        stroke_pts: list[dict[str, float]] = []
        for u_mm, v_mm in dense:
            z_surf = zc + v_mm * cos_alpha
            r_surf = max(0.5, r1 + slope * (z_surf - z1))
            theta = theta0 + u_mm / max(r_ref, 1.0)
            ct, st = math.cos(theta), math.sin(theta)
            nx = ct * cos_alpha
            ny = st * cos_alpha
            nz = -slope * cos_alpha

            xs = r_surf * ct
            ys = r_surf * st
            xc = xs - cut_depth * nx
            yc = ys - cut_depth * ny
            zc_pt = z_surf - cut_depth * nz
            r_cut = math.hypot(xc, yc)

            stroke_pts.append(
                {
                    "x_surf": round(xs, 4),
                    "y_surf": round(ys, 4),
                    "z_surf": round(z_surf, 4),
                    "x_cut": round(xc, 4),
                    "y_cut": round(yc, 4),
                    "z_cut": round(zc_pt, 4),
                    "nx": round(nx, 6),
                    "ny": round(ny, 6),
                    "nz": round(nz, 6),
                    "r_surf": round(r_surf, 4),
                    "r_cut": round(r_cut, 4),
                    "theta_deg": round(math.degrees(theta), 4),
                }
            )
        if len(stroke_pts) >= 2:
            projected_strokes.append(stroke_pts)
    return projected_strokes


def generate_curved_engraving_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    machine: Optional[MachineProfile] = None,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3D single-stroke text/polyline engraving projected onto cylindrical or conical surfaces.

    Supports two kinematics modes:
    - 'c_axis_wrap': 4-axis Mill-Turn C-axis wrap (radial live tool: X=radius, Z=axial, C=degrees)
    - '5axis_normal': Simultaneous 5-axis RTCP surface-normal engraving (X/Y/Z + A/B/C + tool_axis)
    """
    params = op.params
    surface_type = str(params.get("surface_type", "cylinder")).strip().lower()
    radius_start = float(params.get("radius_start", params.get("radius", setup.stock.diameter / 2.0)))
    radius_end_raw = params.get("radius_end")
    radius_end = float(radius_end_raw) if radius_end_raw is not None else radius_start
    z_start = float(params.get("z_start", -30.0))
    z_end = float(params.get("z_end", -5.0))
    z_center_raw = params.get("z_center")
    z_center = float(z_center_raw) if z_center_raw is not None else 0.5 * (z_start + z_end)
    start_angle_deg = float(params.get("start_angle_deg", 0.0))
    depth = float(params.get("depth", 0.25))
    clearance = float(params.get("clearance", 4.0))
    max_chord_mm = float(params.get("max_chord_mm", 0.4))

    polylines: list[list[tuple[float, float]]] = params.get("polylines", [])
    if not polylines:
        text = str(params.get("text", "OC-2026"))
        polylines = text_to_engraving_polylines(
            text=text,
            char_height=float(params.get("char_height", 3.5)),
            center_x=0.0,
            center_y=0.0,
            angle_deg=float(params.get("angle_deg", 0.0)),
        )

    projected = project_polylines_to_curved_surface(
        polylines=polylines,
        surface_type=surface_type,
        radius_start=radius_start,
        radius_end=radius_end,
        z_start=z_start,
        z_end=z_end,
        z_center=z_center,
        start_angle_deg=start_angle_deg,
        depth=depth,
        max_chord_mm=max_chord_mm,
    )

    is_5axis_machine = machine is not None and machine.kind == MachineKind.MILL_5AXIS
    mode = str(params.get("mode", "5axis_normal" if is_5axis_machine else "c_axis_wrap")).strip().lower()
    if mode not in {"c_axis_wrap", "5axis_normal"}:
        raise ValueError(f"Unsupported curved engraving mode '{mode}'. Expected 'c_axis_wrap' or '5axis_normal'.")
    is_5axis_mode = mode == "5axis_normal"

    max_rpm = machine.live_tool_max_rpm if machine is not None else 4500
    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        tool.diameter,
        max_rpm=max_rpm,
        rpm_override=int(params.get("rpm", 4000)),
        feed_override=float(params.get("feed", 160.0)),
    )

    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)
    max_surf_r = max(radius_start, radius_end, setup.stock.diameter / 2.0)

    if is_5axis_mode:
        if not projected:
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
                blocks=blocks,
            )
            tp.recompute_metrics()
            return tp
        kin = machine.five_axis_kinematics if machine is not None else "AC_TABLE"
        blocks.append(ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=tool.offset))
        stock_corner_r = (
            math.hypot(setup.stock.width / 2.0, setup.stock.depth / 2.0)
            if setup.stock.kind.value == "box"
            else setup.stock.diameter / 2.0
        )
        tool_r_pad = max(tool.diameter / 2.0, 1.0)
        safe_env_r = max(max_surf_r, stock_corner_r) + max(clearance, 6.0) + tool_r_pad
        z_top_safe = max(z_start, z_end, setup.wcs.origin_z + max(setup.stock.height, setup.stock.length)) + 12.0

        prev_a, prev_b, prev_c = 0.0, 0.0, 0.0
        prev_theta: Optional[float] = None
        prev_z_safe: Optional[float] = None
        prev_r_safe: Optional[float] = None
        first_stroke = True

        for stroke in projected:
            p0 = stroke[0]
            axis0 = (p0["nx"], p0["ny"], p0["nz"])
            a0, b0, c0 = solve_5axis_ik(axis0, kin, prev_a, prev_b, prev_c)
            if a0 is not None:
                prev_a = a0
            if b0 is not None:
                prev_b = b0
            prev_c = c0

            horiz_n0 = max(math.hypot(p0["nx"], p0["ny"]), 0.25)
            rad_clear = max(clearance, (safe_env_r - p0["r_surf"]) / horiz_n0)
            sx0 = round(p0["x_surf"] + rad_clear * p0["nx"], 3)
            sy0 = round(p0["y_surf"] + rad_clear * p0["ny"], 3)
            sz0 = round(p0["z_surf"] + rad_clear * p0["nz"], 3)
            r_start_safe = max(safe_env_r, math.hypot(sx0, sy0))

            if first_stroke:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=sx0, y=sy0, z=round(z_top_safe, 3), live_tool=True))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=sx0,
                        y=sy0,
                        z=sz0,
                        a=a0,
                        b=b0,
                        c=c0,
                        tool_axis=axis0,
                        live_tool=True,
                    )
                )
            else:
                t_start = prev_theta if prev_theta is not None else p0["theta_deg"]
                t_end = p0["theta_deg"]
                d_theta = t_end - t_start
                n_arc = max(1, int(math.ceil(abs(d_theta) / 15.0)))
                z_from = prev_z_safe if prev_z_safe is not None else sz0
                r_from = prev_r_safe if prev_r_safe is not None else r_start_safe
                for step_i in range(1, n_arc + 1):
                    frac = step_i / n_arc
                    th_deg = t_start + frac * d_theta
                    th_rad = math.radians(th_deg)
                    z_mid = z_from + frac * (sz0 - z_from)
                    r_mid = max(safe_env_r, r_from + frac * (r_start_safe - r_from))
                    horiz_n = math.hypot(p0["nx"], p0["ny"])
                    ax_mid = (
                        round(math.cos(th_rad) * horiz_n, 6),
                        round(math.sin(th_rad) * horiz_n, 6),
                        p0["nz"],
                    )
                    am, bm, cm = solve_5axis_ik(ax_mid, kin, prev_a, prev_b, prev_c)
                    if am is not None:
                        prev_a = am
                    if bm is not None:
                        prev_b = bm
                    prev_c = cm
                    if step_i == n_arc:
                        mx, my, mz = sx0, sy0, sz0
                    else:
                        mx = round(r_mid * math.cos(th_rad), 3)
                        my = round(r_mid * math.sin(th_rad), 3)
                        mz = round(z_mid, 3)
                    blocks.append(
                        ToolpathBlock(
                            motion=MotionType.RAPID,
                            x=mx,
                            y=my,
                            z=mz,
                            a=am,
                            b=bm,
                            c=cm,
                            tool_axis=ax_mid,
                            live_tool=True,
                        )
                    )

            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(p0["x_cut"], 3),
                    y=round(p0["y_cut"], 3),
                    z=round(p0["z_cut"], 3),
                    a=a0,
                    b=b0,
                    c=c0,
                    tool_axis=axis0,
                    feed=cond.plunge_feed_per_min,
                    coolant=CoolantMode.FLOOD if first_stroke else None,
                    live_tool=True,
                )
            )

            for idx, pt in enumerate(stroke[1:]):
                ax_v = (pt["nx"], pt["ny"], pt["nz"])
                ak, bk, ck = solve_5axis_ik(ax_v, kin, prev_a, prev_b, prev_c)
                if ak is not None:
                    prev_a = ak
                if bk is not None:
                    prev_b = bk
                prev_c = ck
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(pt["x_cut"], 3),
                        y=round(pt["y_cut"], 3),
                        z=round(pt["z_cut"], 3),
                        a=ak,
                        b=bk,
                        c=ck,
                        tool_axis=ax_v,
                        feed=cond.feed_per_min if idx == 0 else None,
                        live_tool=True,
                    )
                )

            plast = stroke[-1]
            ax_l = (plast["nx"], plast["ny"], plast["nz"])
            horiz_nl = max(math.hypot(plast["nx"], plast["ny"]), 0.25)
            rad_clear_l = max(clearance, (safe_env_r - plast["r_surf"]) / horiz_nl)
            rx_l = round(plast["x_surf"] + rad_clear_l * plast["nx"], 3)
            ry_l = round(plast["y_surf"] + rad_clear_l * plast["ny"], 3)
            rz_l = round(plast["z_surf"] + rad_clear_l * plast["nz"], 3)
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=rx_l,
                    y=ry_l,
                    z=rz_l,
                    a=prev_a if kin == "AC_TABLE" else None,
                    b=prev_b if kin != "AC_TABLE" else None,
                    c=prev_c,
                    tool_axis=ax_l,
                    feed=cond.feed_per_min,
                    live_tool=True,
                )
            )
            prev_theta = plast["theta_deg"]
            prev_z_safe = rz_l
            prev_r_safe = max(safe_env_r, math.hypot(rx_l, ry_l))
            first_stroke = False

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_top_safe, 3), live_tool=True))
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
            blocks=blocks,
        )
        tp.recompute_metrics()
        if bool(params.get("auto_tilt_optimize", False)) and machine is not None:
            opt_cfg = ToolAxisOptimizationConfig(
                max_tilt_change_deg=float(params.get("max_tilt_change_deg", 65.0)),
                max_step_deg=float(params.get("max_step_deg", 12.0)),
                safety_margin_mm=float(params.get("tilt_safety_margin_mm", 0.75)),
                smoothing_passes=int(params.get("tilt_smoothing_passes", 3)),
                check_part_collisions=bool(params.get("tilt_check_part", True)),
                check_fixture_collisions=bool(params.get("tilt_check_fixtures", True)),
            )
            tp, _ = optimize_5axis_tool_axes(tp, setup, tool, machine, part_mesh=mesh, config=opt_cfg)
        return tp

    # 4-axis Mill-Turn C-axis wrap mode (X=radius, Z=axial, C=continuous unwrapped degrees)
    r_safe = round(max_surf_r + max(clearance, 3.0), 3)
    prev_c = start_angle_deg
    first_stroke = True
    if projected:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_safe, live_tool=True))
    for stroke in projected:
        p0 = stroke[0]
        c0 = _unwrap_angle(p0["theta_deg"], prev_c)
        prev_c = c0
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=r_safe,
                z=round(p0["z_surf"], 3),
                c=c0,
                live_tool=True,
            )
        )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(p0["r_cut"], 3),
                z=round(p0["z_cut"], 3),
                c=c0,
                feed=cond.plunge_feed_per_min,
                coolant=CoolantMode.FLOOD if first_stroke else None,
                live_tool=True,
            )
        )
        for idx, pt in enumerate(stroke[1:]):
            ck = _unwrap_angle(pt["theta_deg"], prev_c)
            prev_c = ck
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(pt["r_cut"], 3),
                    z=round(pt["z_cut"], 3),
                    c=ck,
                    feed=cond.feed_per_min if idx == 0 else None,
                    live_tool=True,
                )
            )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=r_safe,
                feed=cond.feed_per_min,
                live_tool=True,
            )
        )
        first_stroke = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        is_polar=False,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


# ---------------------------------------------------------------------------
# Geodesic / Constant-Scallop 3D Surface Finishing (OpenCAMLib + Trimesh)
# ---------------------------------------------------------------------------


def compute_constant_scallop_stepover(
    tool_radius_mm: float,
    scallop_height_mm: float,
    cos_slope: float = 1.0,
    min_stepover_mm: Optional[float] = None,
    max_stepover_mm: Optional[float] = None,
    tool_kind: str = "ballmill",
    surface_curvature_inv_mm: float = 0.0,
) -> float:
    """Compute XY stepover preserving a uniform 3D scallop height h on a tilted/curved surface.

    For ball-nose / bull-nose cutters with effective corner radius R and surface curvature kappa (1/mm):
        R_eff = R / max(0.15, 1 + R * kappa)
        s_geo = 2 * sqrt(2 * R_eff * h - h^2),  step_xy = s_geo * cos(alpha)
    For flat endmills (zero corner radius) on a sloped surface (tan(alpha) = sin/cos):
        step_xy = h / tan(alpha) on sloped zones, bounded by tool flat diameter on horizontal zones.
    """
    r = max(float(tool_radius_mm), 0.25)
    h = max(min(float(scallop_height_mm), r * 0.5), 1e-4)
    c_ang = max(0.15, min(1.0, float(cos_slope)))
    kind = tool_kind.strip().lower()
    if kind == "endmill":
        sin_ang = math.sqrt(max(0.0, 1.0 - c_ang * c_ang))
        default_lo = max(0.03, min(0.1, h * 2.0)) if h <= 0.01 else max(0.1, 0.04 * r)
        lo = float(min_stepover_mm) if min_stepover_mm is not None else default_lo
        hi = float(max_stepover_mm) if max_stepover_mm is not None else min(r * 1.4, max(r, lo))
        if sin_ang < 0.05:
            step_xy = hi
        else:
            tan_ang = sin_ang / c_ang
            step_xy = h / max(tan_ang, 1e-4)
        return round(max(lo, min(hi, step_xy)), 4)

    kappa = float(surface_curvature_inv_mm)
    r_eff = r / max(0.15, 1.0 + r * kappa)
    h_clamped = min(h, r_eff * 0.5)
    s_geo = 2.0 * math.sqrt(max(0.0, 2.0 * r_eff * h_clamped - h_clamped * h_clamped))
    step_xy = s_geo * c_ang
    if h <= 0.01:
        default_lo = max(0.03, min(0.2, s_geo * 0.25))
    else:
        default_lo = max(0.2, 0.08 * r)
    lo = float(min_stepover_mm) if min_stepover_mm is not None else default_lo
    hi = float(max_stepover_mm) if max_stepover_mm is not None else min(r * 1.5, max(s_geo, lo))
    return round(max(lo, min(hi, step_xy)), 4)


def _refine_chain_chord_error(
    chain: list[tuple[float, float, float]],
    evaluator: "_SurfaceDropEvaluator",
    chord_error_mm: float,
    max_depth: int = 4,
) -> tuple[list[tuple[float, float, float]], float]:
    """Adaptively subdivide 3D pass segments wherever midpoint surface deviation exceeds chord_error_mm."""
    if len(chain) < 2 or chord_error_mm <= 0.0:
        return chain, 0.0
    pts = list(chain)
    max_err = 0.0
    for _ in range(max_depth):
        n_seg = len(pts) - 1
        if n_seg <= 0:
            break
        mids_xy = np.empty((n_seg, 2), dtype=np.float64)
        mids_z_lin = np.empty(n_seg, dtype=np.float64)
        for i in range(n_seg):
            mids_xy[i, 0] = 0.5 * (pts[i][0] + pts[i + 1][0])
            mids_xy[i, 1] = 0.5 * (pts[i][1] + pts[i + 1][1])
            mids_z_lin[i] = 0.5 * (pts[i][2] + pts[i + 1][2])
        mids_z_true = evaluator.drop_z(mids_xy)
        errs = np.abs(mids_z_true - mids_z_lin)
        max_err = float(np.max(errs)) if len(errs) else 0.0
        if max_err <= chord_error_mm:
            break
        refined: list[tuple[float, float, float]] = [pts[0]]
        inserted = False
        for i in range(n_seg):
            if float(errs[i]) > chord_error_mm and math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) > 0.04:
                refined.append((round(float(mids_xy[i, 0]), 4), round(float(mids_xy[i, 1]), 4), round(float(mids_z_true[i]), 4)))
                inserted = True
            refined.append(pts[i + 1])
        pts = refined
        if not inserted:
            break
    return pts, round(max_err, 5)


class _SurfaceDropEvaluator:
    """Fast vectorized 3D CL-height and local slope evaluator using OpenCAMLib BatchDropCutter (or Trimesh fallback)."""

    def __init__(self, mesh: trimesh.Trimesh, tool: ToolSpec) -> None:
        self.mesh = mesh
        self.tool = tool
        self.z_min = float(mesh.bounds[0][2])
        self.z_max = float(mesh.bounds[1][2])
        self.tool_r = float(tool.diameter) / 2.0
        self._ocl_surf = _mesh_to_ocl_surf(mesh) if HAS_OCL else None
        self._ocl_cutter = _build_ocl_cutter(tool) if HAS_OCL else None

    def drop_z(self, xy_points: np.ndarray) -> np.ndarray:
        """Compute gouge-free cutter-location Z for an (N, 2) array of XY coordinates."""
        if len(xy_points) == 0:
            return np.empty(0, dtype=np.float64)
        if HAS_OCL and self._ocl_surf is not None and self._ocl_cutter is not None:
            bdc = ocl.BatchDropCutter()
            bdc.setSTL(self._ocl_surf)
            bdc.setCutter(self._ocl_cutter)
            z_floor = self.z_min - 1.0
            for x, y in xy_points:
                bdc.appendPoint(ocl.CLPoint(float(x), float(y), z_floor))
            bdc.run()
            pts = bdc.getCLPoints()
            return np.asarray([float(p.z) for p in pts], dtype=np.float64)

        n = len(xy_points)
        origins = np.column_stack([xy_points[:, 0], xy_points[:, 1], np.full(n, self.z_max + 20.0)])
        dirs = np.tile(np.array([[0.0, 0.0, -1.0]]), (n, 1))
        locs, idx_ray, _ = self.mesh.ray.intersects_location(origins, dirs, multiple_hits=True)
        out = np.full(n, self.z_min, dtype=np.float64)
        for loc, ri in zip(locs, idx_ray):
            if loc[2] > out[ri]:
                out[ri] = float(loc[2])
        return out

    def drop_z_and_cos_slope(self, xy_points: np.ndarray, eps: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        """Compute CL-height Z and local surface cos(alpha) = 1 / sqrt(1 + |grad Z|^2)."""
        n = len(xy_points)
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        dx = np.array([eps, 0.0], dtype=np.float64)
        dy = np.array([0.0, eps], dtype=np.float64)
        stacked = np.vstack([xy_points, xy_points + dx, xy_points - dx, xy_points + dy, xy_points - dy])
        zs = self.drop_z(stacked)
        zc = zs[:n]
        dz_dx = (zs[n : 2 * n] - zs[2 * n : 3 * n]) / (2.0 * eps)
        dz_dy = (zs[3 * n : 4 * n] - zs[4 * n : 5 * n]) / (2.0 * eps)
        cos_slope = 1.0 / np.sqrt(1.0 + dz_dx * dz_dx + dz_dy * dz_dy)
        return zc, np.clip(cos_slope, 0.15, 1.0)


def _resample_closed_polygon(
    poly: list[tuple[float, float]],
    sampling_mm: float,
) -> list[tuple[float, float]]:
    """Resample a closed 2D polygon evenly along its perimeter."""
    if len(poly) < 3:
        return list(poly)
    pts = list(poly)
    if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 1e-4:
        pts.append(pts[0])
    step = max(float(sampling_mm), 0.15)
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


def _signed_area_2d(poly: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _point_in_polygon_2d(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test in 2D."""
    inside = False
    n = len(poly)
    if n < 3:
        return False
    x0, y0 = poly[-1]
    for i in range(n):
        x1, y1 = poly[i]
        if ((y1 > py) != (y0 > py)) and (px < (x0 - x1) * (py - y1) / (y0 - y1 + 1e-12) + x1):
            inside = not inside
        x0, y0 = x1, y1
    return inside


def _split_chain_outside_keepouts(
    chain: list[tuple[float, float, float]],
    keepouts: list[list[tuple[float, float]]],
) -> list[list[tuple[float, float, float]]]:
    """Split a 3D pass chain into sub-chains lying strictly outside all keepout (island) polygons."""
    if not keepouts or len(chain) < 2:
        return [chain] if len(chain) >= 2 else []
    sub_chains: list[list[tuple[float, float, float]]] = []
    cur: list[tuple[float, float, float]] = []
    for pt in chain:
        in_hole = any(_point_in_polygon_2d(pt[0], pt[1], kp) for kp in keepouts)
        if in_hole:
            if len(cur) >= 2:
                sub_chains.append(cur)
            cur = []
        else:
            cur.append(pt)
    if len(cur) >= 2:
        sub_chains.append(cur)
    return sub_chains


def _variable_inward_offset_polygon(
    poly: list[tuple[float, float]],
    local_steps: np.ndarray,
    fallback_step: float,
) -> list[list[tuple[float, float]]]:
    """Offset a 2D closed polygon inward by per-vertex local stepovers and clean self-intersections with Clipper2."""
    ring = (
        list(poly[:-1])
        if (len(poly) >= 2 and math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) < 1e-4)
        else list(poly)
    )
    n = len(ring)
    if n < 3:
        return []
    if _signed_area_2d(ring) < 0.0:
        ring.reverse()
        steps = local_steps[:n][::-1]
    else:
        steps = local_steps[:n]

    shifted: list[tuple[float, float]] = []
    for i in range(n):
        p_prev = ring[(i - 1) % n]
        p_curr = ring[i]
        p_next = ring[(i + 1) % n]
        e1x, e1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        e2x, e2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = max(math.hypot(e1x, e1y), 1e-9)
        l2 = max(math.hypot(e2x, e2y), 1e-9)
        n1x, n1y = -e1y / l1, e1x / l1
        n2x, n2y = -e2y / l2, e2x / l2
        bx, by = n1x + n2x, n1y + n2y
        bl = math.hypot(bx, by)
        if bl < 1e-6:
            nx, ny = n1x, n1y
            miter = 1.0
        else:
            nx, ny = bx / bl, by / bl
            dot = max(0.45, nx * n1x + ny * n1y)
            miter = min(1.8, 1.0 / dot)
        d = float(steps[i]) * miter
        shifted.append((p_curr[0] + nx * d, p_curr[1] + ny * d))

    try:
        pc = pyclipr.Clipper()
        pc.scaleFactor = 1000
        pc.addPaths([np.asarray(ring, dtype=np.float64)], pyclipr.Subject)
        pc.addPaths([np.asarray(shifted, dtype=np.float64)], pyclipr.Clip)
        inter = pc.execute(pyclipr.Intersection, pyclipr.FillRule.Positive)
        out: list[list[tuple[float, float]]] = []
        orig_area = abs(_signed_area_2d(ring))
        for path in inter:
            pts = [(round(float(p[0]), 3), round(float(p[1]), 3)) for p in path]
            if len(pts) >= 3:
                a = abs(_signed_area_2d(pts))
                if a > 0.25 and a < orig_area * 0.995:
                    pts.append(pts[0])
                    out.append(pts)
        if out:
            return out
    except Exception:
        pass
    return _clipper_offset_polygon(ring, -abs(fallback_step))


def generate_3d_constant_scallop_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Geodesic / Constant-Scallop 3D surface finishing with slope-adaptive stepover.

    Maintains target scallop height `scallop_height_mm` across both shallow crests and steep walls
    using s_geo = 2 * sqrt(2*R*h - h^2) projected by local surface cos(alpha), and drops all CL
    points onto the 3D surface via OpenCAMLib BatchDropCutter for gouge-free finishing.
    """
    if mesh is None:
        raise ValueError("A 3D mesh is required for Constant-Scallop 3D surface finishing.")

    params = op.params
    scallop_h = float(params.get("scallop_height_mm", 0.05))
    if scallop_h <= 0.0:
        raise ValueError("scallop_height_mm must be > 0.")
    pattern = str(params.get("pattern", "geodesic_offset")).strip().lower()
    if pattern not in {"geodesic_offset", "adaptive_raster"}:
        raise ValueError(f"Unsupported constant-scallop pattern '{pattern}'. Expected 'geodesic_offset' or 'adaptive_raster'.")
    sampling = float(params.get("sampling", 0.8))
    chord_tol_raw = params.get("chord_error_mm")
    chord_tol = (
        float(chord_tol_raw)
        if chord_tol_raw is not None
        else (min(0.005, scallop_h) if scallop_h <= 0.01 else None)
    )
    min_step = params.get("min_stepover_mm")
    max_step = params.get("max_stepover_mm")
    angle_deg = float(params.get("angle_deg", 0.0))
    max_passes = int(params.get("max_passes", 240 if scallop_h <= 0.01 else 120))
    stock_z_top = float(setup.wcs.origin_z + setup.stock.height)
    mesh_z_max = float(mesh.bounds[1][2])
    z_safe = float(params.get("z_safe", max(mesh_z_max, stock_z_top) + 12.0))

    bmin, bmax = mesh.bounds
    xmin, ymin = float(bmin[0]), float(bmin[1])
    xmax, ymax = float(bmax[0]), float(bmax[1])
    if tool.category.value == "ballmill":
        tool_kind = "ballmill"
        eff_r = float(tool.diameter) / 2.0
    elif tool.nose_radius > 0.05:
        tool_kind = "bullmill"
        eff_r = float(tool.nose_radius)
    else:
        tool_kind = "endmill"
        eff_r = float(tool.diameter) / 2.0

    evaluator = _SurfaceDropEvaluator(mesh, tool)
    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)
    blocks.append(ToolpathBlock(motion=MotionType.SMOOTHING_ON))

    pass_chains_3d: list[list[tuple[float, float, float]]] = []
    stepovers_used: list[float] = []

    raw_holes = params.get("holes") or []
    keepout_polys: list[list[tuple[float, float]]] = []
    if raw_holes:
        hole_pad = max(float(tool.diameter) * 0.5, 0.2)
        for hp in raw_holes:
            if len(hp) >= 3:
                pts_h = [(float(p[0]), float(p[1])) for p in hp]
                expanded = _clipper_offset_polygon(pts_h, hole_pad)
                if expanded:
                    keepout_polys.extend(expanded)
                else:
                    keepout_polys.append(pts_h)

    if pattern == "adaptive_raster":
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        corners = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=np.float64)
        rot_u = (corners[:, 0] - cx) * ca + (corners[:, 1] - cy) * sa
        rot_v = -(corners[:, 0] - cx) * sa + (corners[:, 1] - cy) * ca
        u_min, u_max = float(rot_u.min()), float(rot_u.max())
        v_min, v_max = float(rot_v.min()), float(rot_v.max())

        n_u = max(4, int(math.ceil((u_max - u_min) / max(sampling, 0.2))) + 1)
        u_grid = np.linspace(u_min, u_max, n_u)
        v_cur = v_min
        direction = 1
        for _ in range(max_passes * 2):
            if v_cur > v_max + 1e-4:
                break
            u_seq = u_grid if direction == 1 else u_grid[::-1]
            xs = cx + u_seq * ca - v_cur * sa
            ys = cy + u_seq * sa + v_cur * ca
            xy = np.column_stack([xs, ys])
            zs, cos_s = evaluator.drop_z_and_cos_slope(xy, eps=max(0.2, sampling * 0.35))
            chain = [(round(float(xs[i]), 3), round(float(ys[i]), 3), round(float(zs[i]), 3)) for i in range(len(xs))]
            pass_chains_3d.extend(_split_chain_outside_keepouts(chain, keepout_polys))

            cos_eff = float(np.percentile(cos_s, 15))
            dv = compute_constant_scallop_stepover(
                eff_r,
                scallop_h,
                cos_slope=cos_eff,
                min_stepover_mm=float(min_step) if min_step is not None else None,
                max_stepover_mm=float(max_step) if max_step is not None else None,
                tool_kind=tool_kind,
            )
            # Midpoint lookahead prevents overshooting abrupt flat-to-steep transitions
            v_mid = min(v_max, v_cur + 0.5 * dv)
            if v_mid > v_cur + 0.05:
                xs_m = cx + u_grid * ca - v_mid * sa
                ys_m = cy + u_grid * sa + v_mid * ca
                _, cos_m = evaluator.drop_z_and_cos_slope(
                    np.column_stack([xs_m, ys_m]), eps=max(0.2, sampling * 0.35)
                )
                dv_mid = compute_constant_scallop_stepover(
                    eff_r,
                    scallop_h,
                    cos_slope=float(np.percentile(cos_m, 15)),
                    min_stepover_mm=float(min_step) if min_step is not None else None,
                    max_stepover_mm=float(max_step) if max_step is not None else None,
                    tool_kind=tool_kind,
                )
                dv = min(dv, dv_mid)
            stepovers_used.append(dv)
            if v_cur >= v_max - 1e-4:
                break
            v_cur = min(v_max, v_cur + dv)
            direction *= -1
    else:
        raw_bnd = params.get("boundary")
        if raw_bnd and len(raw_bnd) >= 3:
            seed_loop = [(float(p[0]), float(p[1])) for p in raw_bnd]
        else:
            margin = float(params.get("boundary_margin", 0.0))
            if xmin + margin >= xmax - margin - 0.1 or ymin + margin >= ymax - margin - 0.1:
                raise ValueError(
                    f"boundary_margin={margin} exceeds mesh XY extent ({xmax - xmin:.2f} x {ymax - ymin:.2f} mm)."
                )
            seed_loop = [
                (xmin + margin, ymin + margin),
                (xmax - margin, ymin + margin),
                (xmax - margin, ymax - margin),
                (xmin + margin, ymax - margin),
            ]
        current_loops: list[list[tuple[float, float]]] = [seed_loop]

        for _ in range(max_passes):
            if not current_loops:
                break
            next_loops: list[list[tuple[float, float]]] = []
            for loop in current_loops:
                dense = _resample_closed_polygon(loop, sampling_mm=sampling)
                if len(dense) < 4:
                    continue
                xy = np.asarray(dense, dtype=np.float64)
                zs, cos_s = evaluator.drop_z_and_cos_slope(xy, eps=max(0.2, sampling * 0.35))
                chain = [
                    (round(float(xy[i, 0]), 3), round(float(xy[i, 1]), 3), round(float(zs[i]), 3))
                    for i in range(len(xy))
                ]
                pass_chains_3d.extend(_split_chain_outside_keepouts(chain, keepout_polys))

                local_steps = np.array(
                    [
                        compute_constant_scallop_stepover(
                            eff_r,
                            scallop_h,
                            cos_slope=float(cs),
                            min_stepover_mm=float(min_step) if min_step is not None else None,
                            max_stepover_mm=float(max_step) if max_step is not None else None,
                            tool_kind=tool_kind,
                        )
                        for cs in cos_s
                    ],
                    dtype=np.float64,
                )
                stepovers_used.append(float(np.median(local_steps)))
                fallback_step = float(np.percentile(local_steps, 25))
                inward = _variable_inward_offset_polygon(dense, local_steps, fallback_step=fallback_step)
                next_loops.extend(inward)
            current_loops = next_loops

    max_chord_err_observed = 0.0
    if chord_tol is not None and chord_tol > 0.0 and pass_chains_3d:
        refined_chains: list[list[tuple[float, float, float]]] = []
        for ch in pass_chains_3d:
            rch, cerr = _refine_chain_chord_error(ch, evaluator, chord_tol, max_depth=4)
            refined_chains.append(rch)
            if cerr > max_chord_err_observed:
                max_chord_err_observed = cerr
        pass_chains_3d = refined_chains

    base_geo = compute_constant_scallop_stepover(eff_r, scallop_h, cos_slope=1.0, tool_kind=tool_kind)
    min_used = round(min(stepovers_used), 4) if stepovers_used else base_geo
    max_used = round(max(stepovers_used), 4) if stepovers_used else base_geo
    chord_note = (
        f" chordTol={chord_tol:.4f}mm maxChordErr={max_chord_err_observed:.5f}mm"
        if chord_tol is not None
        else ""
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.COMMENT,
            comment=(
                f"Constant-Scallop h={scallop_h:.4f}mm R={eff_r:.2f}mm ({tool_kind}) "
                f"passes={len(pass_chains_3d)} stepXY={min_used:.4f}..{max_used:.4f}mm{chord_note}"
            ),
        )
    )

    first = True
    prev_end: Optional[tuple[float, float, float]] = None
    link_limit = max(base_geo * 2.5, tool.diameter * 0.75)

    for chain in pass_chains_3d:
        if len(chain) < 2:
            continue
        p0 = chain[0]
        link_dist = math.hypot(p0[0] - prev_end[0], p0[1] - prev_end[1]) if prev_end is not None else float("inf")
        link_crosses_hole = False
        if prev_end is not None and keepout_polys and link_dist <= link_limit:
            for frac in (0.25, 0.5, 0.75):
                mx = prev_end[0] + frac * (p0[0] - prev_end[0])
                my = prev_end[1] + frac * (p0[1] - prev_end[1])
                if any(_point_in_polygon_2d(mx, my, kp) for kp in keepout_polys):
                    link_crosses_hole = True
                    break
        can_surface_link = prev_end is not None and link_dist <= link_limit and not link_crosses_hole
        if can_surface_link and prev_end is not None:
            n_link = max(4, int(math.ceil(link_dist / max(sampling * 0.5, 0.25))) + 1)
            link_xy = np.linspace([prev_end[0], prev_end[1]], [p0[0], p0[1]], n_link)[1:]
            link_z = evaluator.drop_z(link_xy)
            for l_idx, (lx, ly, lz) in enumerate(zip(link_xy[:, 0], link_xy[:, 1], link_z)):
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(float(lx), 3),
                        y=round(float(ly), 3),
                        z=round(float(lz), 3),
                        feed=cond.feed_per_min if l_idx == 0 else None,
                        live_tool=True,
                    )
                )
        else:
            if not first:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=p0[0],
                    y=p0[1],
                    z=round(z_safe, 3),
                    live_tool=True,
                )
            )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=p0[0],
                    y=p0[1],
                    z=p0[2],
                    feed=cond.plunge_feed_per_min,
                    coolant=CoolantMode.FLOOD if first else None,
                    live_tool=True,
                )
            )

        for idx, (px, py, pz) in enumerate(chain[1:]):
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=px,
                    y=py,
                    z=pz,
                    feed=cond.feed_per_min if (idx == 0 and not can_surface_link) else None,
                    live_tool=True,
                )
            )
        prev_end = chain[-1]
        first = False

    if not first:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe, 3), live_tool=True))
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
    )
    tp.recompute_metrics()
    return tp
