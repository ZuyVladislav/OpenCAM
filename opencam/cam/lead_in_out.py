"""Interactive Entry / Lead-In / Lead-Out modifier for milling CLData toolpaths.

Supports plunge, zig-zag ramp, helical entry, linear lead-in/out, and tangent arc
lead-in/out with optional custom XY entry coordinates while keeping modal safety intact.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import MotionType, OperationToolpath, ToolpathBlock

EntryMode = Literal["plunge", "ramp", "helix", "tangent_arc"]
LeadType = Literal["none", "tangent_arc", "linear", "helical"]


class LeadInOutConfig(BaseModel):
    """Per-operation entry and lead-in/lead-out geometry settings."""

    entry_mode: EntryMode = "plunge"
    lead_in_type: LeadType = "none"
    lead_out_type: Literal["none", "tangent_arc", "linear"] = "none"
    lead_in_radius_mm: float = Field(default=3.0, ge=0.2, le=50.0)
    lead_out_radius_mm: float = Field(default=3.0, ge=0.2, le=50.0)
    ramp_angle_deg: float = Field(default=3.0, ge=0.5, le=30.0)
    helix_radius_mm: float = Field(default=2.0, ge=0.2, le=40.0)
    helix_pitch_mm: float = Field(default=1.5, ge=0.1, le=20.0)
    entry_x: Optional[float] = None
    entry_y: Optional[float] = None

    def is_default_noop(self) -> bool:
        return (
            self.entry_mode == "plunge"
            and self.lead_in_type == "none"
            and self.lead_out_type == "none"
            and self.entry_x is None
            and self.entry_y is None
        )


def lead_config_from_params(params: Optional[dict[str, Any]]) -> Optional[LeadInOutConfig]:
    """Parse LeadInOutConfig from an OperationSpec.params dict if any lead/entry key is active."""
    if not params:
        return None
    keys = (
        "entry_mode",
        "lead_in_type",
        "lead_out_type",
        "lead_in_radius_mm",
        "lead_out_radius_mm",
        "ramp_angle_deg",
        "helix_radius_mm",
        "helix_pitch_mm",
        "entry_x",
        "entry_y",
    )
    if not any(k in params and params[k] not in (None, "") for k in keys):
        return None

    data: dict[str, Any] = {}
    for k in keys:
        v = params.get(k)
        if v in (None, ""):
            continue
        data[k] = v
    try:
        cfg = LeadInOutConfig(**data)
    except Exception:
        return None
    return None if cfg.is_default_noop() else cfg


def _build_ramp_blocks(
    sx: float,
    sy: float,
    z_start: float,
    z_target: float,
    ux: float,
    uy: float,
    ramp_angle_deg: float,
    feed: float,
    feed_mode: Optional[str],
    live_tool: bool,
) -> list[ToolpathBlock]:
    """Generate a zig-zag linear ramp descending from z_start to z_target and returning to (sx, sy)."""
    dz_total = abs(z_start - z_target)
    if dz_total < 0.05:
        return []
    tan_a = math.tan(math.radians(max(0.5, min(30.0, ramp_angle_deg))))
    run_mm = max(2.0, min(16.0, dz_total / max(tan_a, 1e-4)))
    pass_dz = run_mm * tan_a
    n_legs = max(2, int(math.ceil(dz_total / max(pass_dz, 0.1))))
    if n_legs % 2 == 1:
        n_legs += 1
    dz_leg = dz_total / n_legs

    ramp_blocks: list[ToolpathBlock] = []
    cur_z = z_start
    for leg in range(n_legs):
        cur_z = max(z_target, cur_z - dz_leg)
        at_far = (leg % 2 == 0)
        tx = sx + ux * run_mm if at_far else sx
        ty = sy + uy * run_mm if at_far else sy
        ramp_blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(tx, 4),
                y=round(ty, 4),
                z=round(cur_z, 4),
                feed=round(feed * 0.65, 1),
                feed_mode=feed_mode,
                live_tool=live_tool,
            )
        )
    return ramp_blocks


def _build_helix_blocks(
    cx: float,
    cy: float,
    z_start: float,
    z_target: float,
    radius_mm: float,
    pitch_mm: float,
    feed: float,
    feed_mode: Optional[str],
    live_tool: bool,
) -> list[ToolpathBlock]:
    """Generate helical CCW entry turns descending from z_start to z_target, ending at (cx, cy)."""
    dz_total = abs(z_start - z_target)
    if dz_total < 0.05 or radius_mm < 0.2:
        return []
    r = float(radius_mm)
    n_turns = max(1, int(math.ceil(dz_total / max(pitch_mm, 0.2))))
    n_arcs = n_turns * 2  # half-circles guarantee safe I/J arcs on every CNC dialect
    dz_step = dz_total / n_arcs
    f_hel = round(feed * 0.6, 1)

    blocks: list[ToolpathBlock] = [
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(cx + r, 4),
            y=round(cy, 4),
            z=round(z_start, 4),
            feed=f_hel,
            feed_mode=feed_mode,
            live_tool=live_tool,
        )
    ]
    cur_z = z_start
    for k in range(n_arcs):
        cur_z = max(z_target, cur_z - dz_step)
        end_right = (k % 2 == 1)
        ex = cx + r if end_right else cx - r
        # Start point is opposite to end point: center offset from start is +r when ending right, -r when ending left
        ci = r if end_right else -r
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ARC_CCW,
                x=round(ex, 4),
                y=round(cy, 4),
                z=round(cur_z, 4),
                i=round(ci, 4),
                j=0.0,
                r=round(r, 4),
                feed=f_hel,
                feed_mode=feed_mode,
                live_tool=live_tool,
            )
        )
    # Return to center at target depth
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(cx, 4),
            y=round(cy, 4),
            z=round(z_target, 4),
            feed=f_hel,
            feed_mode=feed_mode,
            live_tool=live_tool,
        )
    )
    return blocks


def _build_tangent_arc_lead_in(
    sx: float,
    sy: float,
    sz: float,
    ux: float,
    uy: float,
    radius_mm: float,
    feed: float,
    feed_mode: Optional[str],
    live_tool: bool,
) -> list[ToolpathBlock]:
    """Quarter-circle CCW tangent arc arriving at (sx, sy) along unit direction (ux, uy)."""
    r = max(0.2, float(radius_mm))
    # Left normal to path direction gives center of CCW tangent arc
    nx, ny = -uy, ux
    cx = sx + nx * r
    cy = sy + ny * r
    start_x = cx - ux * r
    start_y = cy - uy * r
    return [
        ToolpathBlock(
            motion=MotionType.RAPID,
            x=round(start_x, 4),
            y=round(start_y, 4),
            live_tool=live_tool,
        ),
        ToolpathBlock(
            motion=MotionType.LINEAR,
            z=round(sz, 4),
            feed=round(feed * 0.75, 1),
            feed_mode=feed_mode,
            live_tool=live_tool,
        ),
        ToolpathBlock(
            motion=MotionType.ARC_CCW,
            x=round(sx, 4),
            y=round(sy, 4),
            z=round(sz, 4),
            i=round(cx - start_x, 4),
            j=round(cy - start_y, 4),
            r=round(r, 4),
            feed=round(feed, 1),
            feed_mode=feed_mode,
            live_tool=live_tool,
        ),
    ]


def _build_tangent_arc_lead_out(
    ex: float,
    ey: float,
    ez: float,
    ux: float,
    uy: float,
    radius_mm: float,
    feed: float,
    feed_mode: Optional[str],
    live_tool: bool,
) -> list[ToolpathBlock]:
    """Quarter-circle CCW tangent arc departing from (ex, ey) along unit direction (ux, uy)."""
    r = max(0.2, float(radius_mm))
    nx, ny = -uy, ux
    cx = ex + nx * r
    cy = ey + ny * r
    out_x = cx + ux * r
    out_y = cy + uy * r
    return [
        ToolpathBlock(
            motion=MotionType.ARC_CCW,
            x=round(out_x, 4),
            y=round(out_y, 4),
            z=round(ez, 4),
            i=round(cx - ex, 4),
            j=round(cy - ey, 4),
            r=round(r, 4),
            feed=round(feed, 1),
            feed_mode=feed_mode,
            live_tool=live_tool,
        )
    ]


def apply_lead_in_out(op_tp: OperationToolpath, config: LeadInOutConfig) -> OperationToolpath:
    """Apply entry mode, custom entry point, and lead-in/lead-out moves to a milling OperationToolpath."""
    if config.is_default_noop() or not op_tp.blocks or not op_tp.live_tool:
        return op_tp
    skip_kinds = {"lathe_od_thread", "lathe_tap", "lathe_subspindle_transfer", "mill_drill", "mill_tap"}
    if op_tp.operation_kind in skip_kinds or op_tp.is_5axis:
        return op_tp
    if any(b.a is not None or b.b is not None or b.c is not None or b.w is not None for b in op_tp.blocks):
        return op_tp

    out_tp = op_tp.model_copy(deep=True)
    blocks = out_tp.blocks

    # Track block start positions
    starts: list[tuple[float, float, float]] = []
    cx, cy, cz = 0.0, 0.0, 20.0
    for b in blocks:
        starts.append((cx, cy, cz))
        if b.x is not None:
            cx = float(b.x)
        if b.y is not None:
            cy = float(b.y)
        if b.z is not None:
            cz = float(b.z)

    # Find first downward plunge (RAPID or LINEAR lowering Z) followed by a planar cutting move
    first_plunge_idx: Optional[int] = None
    first_cut_idx: Optional[int] = None
    for i, b in enumerate(blocks):
        if b.motion in {MotionType.RAPID, MotionType.LINEAR} and b.z is not None:
            sx, sy, sz = starts[i]
            nz = float(b.z)
            if nz < sz - 0.1 and i + 1 < len(blocks) and blocks[i + 1].motion in {
                MotionType.LINEAR,
                MotionType.ARC_CW,
                MotionType.ARC_CCW,
            }:
                first_plunge_idx = i
                first_cut_idx = i + 1
                break

    if first_plunge_idx is not None and first_cut_idx is not None:
        pb = blocks[first_plunge_idx]
        cb = blocks[first_cut_idx]
        sx, sy, z_start = starts[first_plunge_idx]
        z_target = float(pb.z) if pb.z is not None else z_start
        if config.entry_x is not None:
            sx = float(config.entry_x)
        if config.entry_y is not None:
            sy = float(config.entry_y)
        tx = sx if cb.x is None else float(cb.x)
        ty = sy if cb.y is None else float(cb.y)
        dx, dy = tx - sx, ty - sy
        seg_len = math.hypot(dx, dy)
        ux, uy = (dx / seg_len, dy / seg_len) if seg_len > 1e-4 else (1.0, 0.0)
        feed = float(cb.feed or pb.feed or 600.0)
        fmode = cb.feed_mode or pb.feed_mode or "G98"

        entry_mode = config.entry_mode
        lead_in = config.lead_in_type
        replacement: list[ToolpathBlock] = []

        if config.entry_x is not None or config.entry_y is not None:
            replacement.append(
                ToolpathBlock(
                    motion=MotionType.RAPID,
                    x=round(sx, 4),
                    y=round(sy, 4),
                    live_tool=True,
                )
            )

        if entry_mode == "helix" or lead_in == "helical":
            replacement.extend(
                _build_helix_blocks(
                    sx, sy, z_start, z_target,
                    radius_mm=config.helix_radius_mm,
                    pitch_mm=config.helix_pitch_mm,
                    feed=feed,
                    feed_mode=fmode,
                    live_tool=True,
                )
            )
        elif entry_mode == "ramp":
            replacement.extend(
                _build_ramp_blocks(
                    sx, sy, z_start, z_target, ux, uy,
                    ramp_angle_deg=config.ramp_angle_deg,
                    feed=feed,
                    feed_mode=fmode,
                    live_tool=True,
                )
            )
        elif entry_mode == "tangent_arc" or lead_in == "tangent_arc":
            replacement.extend(
                _build_tangent_arc_lead_in(
                    sx, sy, z_target, ux, uy,
                    radius_mm=config.lead_in_radius_mm,
                    feed=feed,
                    feed_mode=fmode,
                    live_tool=True,
                )
            )
        elif lead_in == "linear":
            r = max(0.5, float(config.lead_in_radius_mm))
            replacement.extend(
                [
                    ToolpathBlock(
                        motion=MotionType.RAPID,
                        x=round(sx - ux * r, 4),
                        y=round(sy - uy * r, 4),
                        live_tool=True,
                    ),
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=round(z_target, 4),
                        feed=round(feed * 0.75, 1),
                        feed_mode=fmode,
                        live_tool=True,
                    ),
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(sx, 4),
                        y=round(sy, 4),
                        z=round(z_target, 4),
                        feed=round(feed, 1),
                        feed_mode=fmode,
                        live_tool=True,
                    ),
                ]
            )
        else:
            replacement.append(pb)

        blocks = blocks[:first_plunge_idx] + replacement + blocks[first_plunge_idx + 1 :]

    # Apply lead-out before final retract if requested
    if config.lead_out_type != "none":
        last_cut_idx: Optional[int] = None
        for i in range(len(blocks) - 1, -1, -1):
            if blocks[i].motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                last_cut_idx = i
                break
        if last_cut_idx is not None:
            # Compute start/end position of last cutting move
            cx, cy, cz = 0.0, 0.0, 0.0
            px, py = 0.0, 0.0
            for j in range(last_cut_idx + 1):
                px, py = cx, cy
                bj = blocks[j]
                if bj.x is not None:
                    cx = float(bj.x)
                if bj.y is not None:
                    cy = float(bj.y)
                if bj.z is not None:
                    cz = float(bj.z)
            lb = blocks[last_cut_idx]
            dx, dy = cx - px, cy - py
            l_len = math.hypot(dx, dy)
            ux, uy = (dx / l_len, dy / l_len) if l_len > 1e-4 else (1.0, 0.0)
            feed = float(lb.feed or 600.0)
            fmode = lb.feed_mode or "G98"
            if config.lead_out_type == "tangent_arc":
                lo_blocks = _build_tangent_arc_lead_out(
                    cx, cy, cz, ux, uy,
                    radius_mm=config.lead_out_radius_mm,
                    feed=feed,
                    feed_mode=fmode,
                    live_tool=True,
                )
            else:
                r = max(0.5, float(config.lead_out_radius_mm))
                lo_blocks = [
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(cx + ux * r, 4),
                        y=round(cy + uy * r, 4),
                        z=round(cz, 4),
                        feed=round(feed, 1),
                        feed_mode=fmode,
                        live_tool=True,
                    )
                ]
            blocks = blocks[: last_cut_idx + 1] + lo_blocks + blocks[last_cut_idx + 1 :]

    out_tp.blocks = blocks
    out_tp.recompute_metrics()
    return out_tp


def apply_lead_in_out_from_params(
    op_tp: OperationToolpath,
    params: Optional[dict[str, Any]],
) -> OperationToolpath:
    """Convenience wrapper invoked by the CAM engine when operation params include lead/entry keys."""
    cfg = lead_config_from_params(params)
    if cfg is None:
        return op_tp
    return apply_lead_in_out(op_tp, cfg)


__all__ = [
    "EntryMode",
    "LeadInOutConfig",
    "LeadType",
    "apply_lead_in_out",
    "apply_lead_in_out_from_params",
    "lead_config_from_params",
]
