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
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import CuttingConditions, ToolSpec, compute_cutting_conditions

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
) -> OperationToolpath:
    """Single-stroke text or DXF engraving on a face (supports Mill-Turn G112 C-axis or 3-axis XYZ)."""
    params = op.params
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


def generate_2d_contour_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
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
        delta = tool.diameter / 2.0
    elif side == "inside":
        delta = -tool.diameter / 2.0

    paths = _clipper_offset_polygon(contour, delta) if abs(delta) > 1e-4 else [contour + [contour[0]]]
    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)

    z_passes = _z_levels(z_top, z_bottom, z_step)
    first = True
    for poly in paths:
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
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """2.5D concentric pocket clearing using Clipper2 inward offsetting."""
    params = op.params
    boundary = [(float(p[0]), float(p[1])) for p in params.get("boundary", [(-32, -23), (32, -23), (32, 23), (-32, 23)])]
    stepover = float(params.get("stepover", round(tool.diameter * 0.65, 3)))
    z_top = float(params.get("z_top", 0.0))
    z_bottom = float(params.get("z_bottom", -8.0))
    z_step = float(params.get("z_step", 2.5))
    z_safe = float(params.get("z_safe", 15.0))

    # Build concentric inward offset rings via Clipper2
    rings: list[list[tuple[float, float]]] = []
    cur_off = -(tool.diameter / 2.0)
    for _ in range(40):
        res = _clipper_offset_polygon(boundary, cur_off)
        if not res:
            break
        rings.extend(res)
        cur_off -= stepover
    # Machine inside-out
    rings.reverse()

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)
    z_passes = _z_levels(z_top, z_bottom, z_step)

    first = True
    for zl in z_passes:
        for ring in rings:
            p0 = ring[0]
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


def _mesh_to_ocl_surf(mesh: trimesh.Trimesh) -> Any:
    """Convert a Trimesh triangle soup into an OpenCAMLib STLSurf."""
    surf = ocl.STLSurf()
    verts = mesh.vertices
    for f in mesh.faces:
        p1 = ocl.Point(float(verts[f[0]][0]), float(verts[f[0]][1]), float(verts[f[0]][2]))
        p2 = ocl.Point(float(verts[f[1]][0]), float(verts[f[1]][1]), float(verts[f[1]][2]))
        p3 = ocl.Point(float(verts[f[2]][0]), float(verts[f[2]][1]), float(verts[f[2]][2]))
        surf.addTriangle(ocl.Triangle(p1, p2, p3))
    return surf


def _build_ocl_cutter(tool: ToolSpec) -> Any:
    if tool.category.value == "ballmill":
        return ocl.BallCutter(float(tool.diameter), float(tool.overall_length))
    if tool.nose_radius > 0.05 and tool.nose_radius < tool.diameter / 2.0:
        return ocl.BullCutter(float(tool.diameter), float(tool.nose_radius), float(tool.overall_length))
    return ocl.CylCutter(float(tool.diameter), float(tool.overall_length))


def generate_3d_dropcutter_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """3D surface raster finishing powered directly by OpenCAMLib PathDropCutter."""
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

    surf = _mesh_to_ocl_surf(mesh)
    cutter = _build_ocl_cutter(tool)

    pdc = ocl.PathDropCutter()
    pdc.setSTL(surf)
    pdc.setCutter(cutter)
    pdc.setZ(zmin - 1.0)
    pdc.setSampling(sampling)

    path = ocl.Path()
    y = ymin
    direction = 1
    while y <= ymax + 1e-4:
        p_start = ocl.Point(xmin if direction == 1 else xmax, y, zmin)
        p_end = ocl.Point(xmax if direction == 1 else xmin, y, zmin)
        path.append(ocl.Line(p_start, p_end))
        y += stepover
        direction *= -1

    pdc.setPath(path)
    pdc.run()
    cl_points = pdc.getCLPoints()

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _milling_header_blocks(op, tool, cond, is_polar=False, same_tool_as_prev=same_tool_as_prev)

    if cl_points:
        p0 = cl_points[0]
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(p0.x, 3), y=round(p0.y, 3), z=round(z_safe, 3), live_tool=True))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=round(p0.z, 3),
                feed=cond.plunge_feed_per_min,
                live_tool=True,
                coolant=CoolantMode.FLOOD,
            )
        )
        for idx, pt in enumerate(cl_points[1:]):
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
