"""Multi-Part Nesting & Multi-WCS Fixture Plate Generator with Tool-Change Consolidation.

Supports:
- 2D rectangular sheet / fixture-plate nesting in `grid` and `compact_2d` (MaxRects mixed-rotation)
  modes honoring `clearance_mm`, sheet margins, and allowed orientations (`0°/90°/180°/270°`).
- Material utilization calculation (`utilization_pct`, `bounding_utilization_pct`).
- Two industrial NC output modes:
  1. `single_wcs`: single fixture WCS (e.g. `G54`) with affine-transformed XY & arc I/J coordinates.
  2. `multi_wcs`: per-part WCS (`G54..G59`, `G54.1 P1..P24`, up to `P48`) with optional rotation.
- Tool-Change Consolidation: groups toolpath stages by tool across all fixture stations so each tool
  machines all parts before indexing to the next tool, inserting safe `z_safe_mm` rapid retracts
  between stations to minimize ATC cycles and total batch time.
- Full verification via `verify_gcode` and independent `backplot_gcode`.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineKind, MachineProfile
from opencam.models.project import SetupSpec, StockKind
from opencam.postprocessors.base import PostProcessor, PostProcessorConfig
from opencam.postprocessors.verifier import GCodeVerificationReport, verify_gcode
from opencam.simulation.backplotter import backplot_gcode

_VALID_ROTATIONS = frozenset({0, 90, 180, 270})

_WCS_SEQUENCE: tuple[str, ...] = (
    "G54",
    "G55",
    "G56",
    "G57",
    "G58",
    "G59",
    *(f"G54.1 P{i}" for i in range(1, 59)),
)


class NestingConfig(BaseModel):
    """Configuration for multi-part fixture plate nesting & multi-WCS NC generation."""

    setup_id: Optional[str] = None
    part_count: int = Field(default=4, ge=1, le=64)
    fill_sheet: bool = Field(default=False, description="If True, ignore part_count cap and fill sheet to capacity (up to 64)")
    sheet_width_mm: float = Field(default=400.0, gt=0.0, le=5000.0)
    sheet_depth_mm: float = Field(default=300.0, gt=0.0, le=5000.0)
    margin_x_mm: float = Field(default=10.0, ge=0.0, le=500.0)
    margin_y_mm: float = Field(default=10.0, ge=0.0, le=500.0)
    clearance_mm: float = Field(default=12.0, ge=0.0, le=200.0)
    layout_mode: Literal["grid", "compact_2d"] = "grid"
    allowed_rotations_deg: list[int] = Field(default_factory=lambda: [0, 90])
    output_mode: Literal["single_wcs", "multi_wcs"] = "multi_wcs"
    base_wcs: str = Field(default="G54")
    consolidate_tools: bool = True
    z_safe_mm: float = Field(default=50.0, gt=0.0, le=1000.0)
    part_width_mm: Optional[float] = Field(default=None, gt=0.0, le=5000.0)
    part_depth_mm: Optional[float] = Field(default=None, gt=0.0, le=5000.0)
    tool_change_time_sec: float = Field(default=5.0, ge=0.0, le=120.0)
    postprocessor: Optional[str] = None
    run_backplot: bool = True

    @field_validator("allowed_rotations_deg")
    @classmethod
    def _validate_rotations(cls, v: list[int]) -> list[int]:
        if not v:
            return [0]
        cleaned: list[int] = []
        for rot in v:
            r_norm = int(rot) % 360
            if r_norm not in _VALID_ROTATIONS:
                raise ValueError(f"Unsupported rotation angle {rot} deg. Allowed: 0, 90, 180, 270.")
            if r_norm not in cleaned:
                cleaned.append(r_norm)
        return cleaned

    @field_validator("base_wcs")
    @classmethod
    def _validate_base_wcs(cls, v: str) -> str:
        norm = " ".join(v.strip().upper().split())
        if norm not in _WCS_SEQUENCE:
            raise ValueError(
                f"Unsupported base_wcs '{v}'. Expected G54..G59 or G54.1 P1..P48."
            )
        return norm


class NestedPlacement(BaseModel):
    """Single placed part instance on the fixture plate."""

    index: int
    row: int
    col: int
    origin_x_mm: float
    origin_y_mm: float
    center_x_mm: float
    center_y_mm: float
    width_mm: float
    depth_mm: float
    rotation_deg: int
    wcs_code: str


class NestingResult(BaseModel):
    """Full output of multi-part nesting, consolidated NC generation, and verification."""

    project_id: Optional[str] = None
    setup_id: str
    layout_mode: str
    output_mode: str
    consolidate_tools: bool
    sheet_width_mm: float
    sheet_depth_mm: float
    part_width_mm: float
    part_depth_mm: float
    requested_parts: int
    placed_parts: int
    unplaced_parts: int
    utilization_pct: float
    bounding_utilization_pct: float
    tool_changes_without_consolidation: int
    tool_changes_actual: int
    tool_changes_saved: int
    estimated_cycle_time_sec: float
    estimated_time_saved_sec: float
    z_safe_mm: float
    placements: list[NestedPlacement] = Field(default_factory=list)
    dialect: str
    gcode: str
    verification: GCodeVerificationReport
    backplot_valid: Optional[bool] = None
    backplot_motion_blocks: int = 0
    backplot_arcs_count: int = 0
    backplot_issues: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _rot2d(x: float, y: float, rot_deg: int) -> tuple[float, float]:
    r = rot_deg % 360
    if r == 90:
        return (-y, x)
    if r == 180:
        return (-x, -y)
    if r == 270:
        return (y, -x)
    return (x, y)


def _rotated_dims(pw: float, pd: float, rot_deg: int) -> tuple[float, float]:
    if (rot_deg % 180) == 90:
        return (pd, pw)
    return (pw, pd)


def _assign_wcs_codes(count: int, output_mode: str, base_wcs: str) -> list[str]:
    if output_mode == "single_wcs":
        return [base_wcs] * count
    start_idx = _WCS_SEQUENCE.index(base_wcs)
    codes: list[str] = []
    for i in range(count):
        idx = start_idx + i
        if idx < len(_WCS_SEQUENCE):
            codes.append(_WCS_SEQUENCE[idx])
        else:
            p_extra = idx - 5  # G54..G59 occupy 0..5
            codes.append(f"G54.1 P{p_extra}")
    return codes


def _resolve_part_footprint(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    cfg: NestingConfig,
) -> tuple[float, float]:
    """Determine part X/Y footprint from overrides, StockSpec, and toolpath bounds."""
    if cfg.part_width_mm is not None and cfg.part_depth_mm is not None:
        return (round(cfg.part_width_mm, 3), round(cfg.part_depth_mm, 3))

    st = setup.stock
    if st.kind == StockKind.BOX:
        pw, pd = float(st.width), float(st.depth)
    else:
        pw, pd = float(st.diameter), float(st.diameter)

    if cfg.part_width_mm is not None:
        pw = float(cfg.part_width_mm)
    if cfg.part_depth_mm is not None:
        pd = float(cfg.part_depth_mm)

    # Ensure positive sensible footprint
    return (round(max(pw, 1.0), 3), round(max(pd, 1.0), 3))


def _layout_grid(
    pw: float,
    pd: float,
    cfg: NestingConfig,
    target_count: int,
) -> list[tuple[float, float, float, float, int, int, int]]:
    """Compute optimal uniform-orientation grid placement.

    Returns list of (origin_x, origin_y, eff_w, eff_d, rot_deg, row, col).
    """
    usable_w = cfg.sheet_width_mm - 2.0 * cfg.margin_x_mm
    usable_d = cfg.sheet_depth_mm - 2.0 * cfg.margin_y_mm
    if usable_w <= 0.0 or usable_d <= 0.0:
        return []

    gap = cfg.clearance_mm
    best_choice: Optional[tuple[int, float, int, int, int, float, float]] = None

    for rot in cfg.allowed_rotations_deg:
        ew, ed = _rotated_dims(pw, pd, rot)
        if ew > usable_w + 1e-6 or ed > usable_d + 1e-6:
            continue
        cols = int(math.floor((usable_w + gap + 1e-6) / (ew + gap)))
        rows = int(math.floor((usable_d + gap + 1e-6) / (ed + gap)))
        cap = cols * rows
        if cap <= 0:
            continue
        placed = min(target_count, cap)
        used_rows = int(math.ceil(placed / cols))
        used_cols = min(cols, placed)
        bbox_area = (used_cols * ew + max(0, used_cols - 1) * gap) * (
            used_rows * ed + max(0, used_rows - 1) * gap
        )
        # Prefer: 1) more placed parts, 2) smaller bounding area, 3) smaller rotation angle (0 deg preferred)
        cand = (-placed, round(bbox_area, 3), rot, cols, rows, ew, ed)
        if best_choice is None or cand[:3] < best_choice[:3]:
            best_choice = cand

    if best_choice is None:
        return []

    neg_placed, _, rot, cols, _rows, ew, ed = best_choice
    count = -neg_placed
    out: list[tuple[float, float, float, float, int, int, int]] = []
    for idx in range(count):
        r = idx // cols
        c = idx % cols
        ox = cfg.margin_x_mm + c * (ew + gap)
        oy = cfg.margin_y_mm + r * (ed + gap)
        out.append((ox, oy, ew, ed, rot, r, c))
    return out


def _rects_overlap(
    ax: float, ay: float, aw: float, ah: float,
    bx: float, by: float, bw: float, bh: float,
    eps: float = 1e-6,
) -> bool:
    return not (
        ax + aw <= bx + eps
        or bx + bw <= ax + eps
        or ay + ah <= by + eps
        or by + bh <= ay + eps
    )


def _prune_free_rects(rects: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """Remove any free rectangle strictly contained within another free rectangle."""
    eps = 1e-6
    pruned: list[tuple[float, float, float, float]] = []
    n = len(rects)
    for i in range(n):
        xi, yi, wi, hi = rects[i]
        if wi <= eps or hi <= eps:
            continue
        contained = False
        for j in range(n):
            if i == j:
                continue
            xj, yj, wj, hj = rects[j]
            if (
                xi >= xj - eps
                and yi >= yj - eps
                and xi + wi <= xj + wj + eps
                and yi + hi <= yj + hj + eps
            ):
                if (
                    abs(xi - xj) <= eps
                    and abs(yi - yj) <= eps
                    and abs(wi - wj) <= eps
                    and abs(hi - hj) <= eps
                    and j > i
                ):
                    continue
                contained = True
                break
        if not contained:
            pruned.append((xi, yi, wi, hi))
    return pruned


def _layout_maxrects_mixed(
    pw: float,
    pd: float,
    cfg: NestingConfig,
    target_count: int,
    primary_rot: Optional[int] = None,
) -> list[tuple[float, float, float, float, int, int, int]]:
    """MaxRects Best-Short-Side-Fit / Bottom-Left 2D bin packer supporting mixed 0°/90°/180°/270° rotations."""
    usable_w = cfg.sheet_width_mm - 2.0 * cfg.margin_x_mm
    usable_d = cfg.sheet_depth_mm - 2.0 * cfg.margin_y_mm
    if usable_w <= 0.0 or usable_d <= 0.0:
        return []

    gap = cfg.clearance_mm
    # Work in clearance-inflated coordinates: each placed box occupies (ew + gap, ed + gap)
    # inside an expanded usable sheet (usable_w + gap, usable_d + gap).
    sheet_x0 = cfg.margin_x_mm
    sheet_y0 = cfg.margin_y_mm
    free_rects: list[tuple[float, float, float, float]] = [
        (sheet_x0, sheet_y0, usable_w + gap, usable_d + gap)
    ]

    rot_order = list(cfg.allowed_rotations_deg)
    if primary_rot is not None and primary_rot in rot_order:
        rot_order.remove(primary_rot)
        rot_order.insert(0, primary_rot)

    placed: list[tuple[float, float, float, float, int, int, int]] = []
    eps = 1e-6

    for idx in range(target_count):
        best_score: Optional[tuple[float, float, float, float, int]] = None
        best_item: Optional[tuple[float, float, float, float, int]] = None

        for fx, fy, fw, fh in free_rects:
            for r_priority, rot in enumerate(rot_order):
                ew, ed = _rotated_dims(pw, pd, rot)
                req_w = ew + gap
                req_h = ed + gap
                if req_w <= fw + eps and req_h <= fh + eps:
                    # Verify real part stays inside un-inflated sheet margins
                    if (
                        fx + ew <= cfg.sheet_width_mm - cfg.margin_x_mm + 1e-5
                        and fy + ed <= cfg.sheet_depth_mm - cfg.margin_y_mm + 1e-5
                    ):
                        leftover_h = abs(fw - req_w)
                        leftover_v = abs(fh - req_h)
                        short_side = min(leftover_h, leftover_v)
                        long_side = max(leftover_h, leftover_v)
                        # Bottom-left + Best Short Side Fit hybrid
                        score = (round(fy, 4), round(fx, 4), round(short_side, 4), round(long_side, 4), r_priority)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_item = (fx, fy, ew, ed, rot)

        if best_item is None:
            break

        px, py, ew, ed, rot = best_item
        placed.append((px, py, ew, ed, rot, 0, idx))
        occ_w = ew + gap
        occ_h = ed + gap

        new_free: list[tuple[float, float, float, float]] = []
        for fx, fy, fw, fh in free_rects:
            if not _rects_overlap(fx, fy, fw, fh, px, py, occ_w, occ_h, eps=eps):
                new_free.append((fx, fy, fw, fh))
                continue
            # Split overlapping free rect along all 4 sides of the occupied box
            if px > fx + eps:
                new_free.append((fx, fy, px - fx, fh))
            if px + occ_w < fx + fw - eps:
                new_free.append((px + occ_w, fy, (fx + fw) - (px + occ_w), fh))
            if py > fy + eps:
                new_free.append((fx, fy, fw, py - fy))
            if py + occ_h < fy + fh - eps:
                new_free.append((fx, py + occ_h, fw, (fy + fh) - (py + occ_h)))
        free_rects = _prune_free_rects(new_free)

    # Sort deterministically bottom-to-top, left-to-right and assign row/col indices
    placed.sort(key=lambda it: (round(it[1], 2), round(it[0], 2)))
    result: list[tuple[float, float, float, float, int, int, int]] = []
    row_y_vals: list[float] = []
    col_counts: dict[int, int] = {}
    for px, py, ew, ed, rot, _, _ in placed:
        r_idx = next((ri for ri, ry in enumerate(row_y_vals) if abs(ry - py) < 1.0), None)
        if r_idx is None:
            r_idx = len(row_y_vals)
            row_y_vals.append(py)
        c_idx = col_counts.get(r_idx, 0)
        col_counts[r_idx] = c_idx + 1
        result.append((px, py, ew, ed, rot, r_idx, c_idx))
    return result


def _bbox_area_of_layout(items: list[tuple[float, float, float, float, int, int, int]]) -> float:
    if not items:
        return 0.0
    min_x = min(it[0] for it in items)
    min_y = min(it[1] for it in items)
    max_x = max(it[0] + it[2] for it in items)
    max_y = max(it[1] + it[3] for it in items)
    return max(0.0, (max_x - min_x) * (max_y - min_y))


def _layout_compact_2d(
    pw: float,
    pd: float,
    cfg: NestingConfig,
    target_count: int,
) -> list[tuple[float, float, float, float, int, int, int]]:
    """Compute best 2D compact layout combining uniform grid + mixed-rotation MaxRects + strip residual packing."""
    candidates: list[list[tuple[float, float, float, float, int, int, int]]] = []

    grid_cand = _layout_grid(pw, pd, cfg, target_count)
    if grid_cand:
        candidates.append(grid_cand)

    # Run MaxRects with each allowed rotation prioritized
    for rot in cfg.allowed_rotations_deg:
        mr = _layout_maxrects_mixed(pw, pd, cfg, target_count, primary_rot=rot)
        if mr:
            candidates.append(mr)

    # Also test guillotine strip hybrid: main grid in rotA + residual right/top strips in rotB
    usable_w = cfg.sheet_width_mm - 2.0 * cfg.margin_x_mm
    usable_d = cfg.sheet_depth_mm - 2.0 * cfg.margin_y_mm
    gap = cfg.clearance_mm
    if len(cfg.allowed_rotations_deg) >= 2 and usable_w > 0 and usable_d > 0:
        for rot_a in cfg.allowed_rotations_deg:
            ewa, eda = _rotated_dims(pw, pd, rot_a)
            if ewa > usable_w + 1e-6 or eda > usable_d + 1e-6:
                continue
            max_cols_a = int(math.floor((usable_w + gap + 1e-6) / (ewa + gap)))
            max_rows_a = int(math.floor((usable_d + gap + 1e-6) / (eda + gap)))
            for rot_b in cfg.allowed_rotations_deg:
                if rot_b == rot_a:
                    continue
                ewb, edb = _rotated_dims(pw, pd, rot_b)
                # Strategy A: full cols of rot_a, fill remaining right strip with rot_b
                for c_a in range(1, max_cols_a + 1):
                    used_w_a = c_a * ewa + max(0, c_a - 1) * gap
                    rem_w = usable_w - used_w_a - gap
                    items_a: list[tuple[float, float, float, float, int, int, int]] = []
                    for r in range(max_rows_a):
                        for c in range(c_a):
                            if len(items_a) >= target_count:
                                break
                            items_a.append(
                                (cfg.margin_x_mm + c * (ewa + gap), cfg.margin_y_mm + r * (eda + gap), ewa, eda, rot_a, r, c)
                            )
                        if len(items_a) >= target_count:
                            break
                    if rem_w >= ewb - 1e-6 and edb <= usable_d + 1e-6 and len(items_a) < target_count:
                        cols_b = int(math.floor((rem_w + gap + 1e-6) / (ewb + gap)))
                        rows_b = int(math.floor((usable_d + gap + 1e-6) / (edb + gap)))
                        x_off = cfg.margin_x_mm + used_w_a + gap
                        for rb in range(rows_b):
                            for cb in range(cols_b):
                                if len(items_a) >= target_count:
                                    break
                                items_a.append(
                                    (x_off + cb * (ewb + gap), cfg.margin_y_mm + rb * (edb + gap), ewb, edb, rot_b, rb, c_a + cb)
                                )
                            if len(items_a) >= target_count:
                                break
                    if items_a:
                        candidates.append(items_a)

                # Strategy B: full rows of rot_a, fill remaining top strip with rot_b
                for r_a in range(1, max_rows_a + 1):
                    used_d_a = r_a * eda + max(0, r_a - 1) * gap
                    rem_d = usable_d - used_d_a - gap
                    items_b: list[tuple[float, float, float, float, int, int, int]] = []
                    for r in range(r_a):
                        for c in range(max_cols_a):
                            if len(items_b) >= target_count:
                                break
                            items_b.append(
                                (cfg.margin_x_mm + c * (ewa + gap), cfg.margin_y_mm + r * (eda + gap), ewa, eda, rot_a, r, c)
                            )
                        if len(items_b) >= target_count:
                            break
                    if rem_d >= edb - 1e-6 and ewb <= usable_w + 1e-6 and len(items_b) < target_count:
                        cols_b = int(math.floor((usable_w + gap + 1e-6) / (ewb + gap)))
                        rows_b = int(math.floor((rem_d + gap + 1e-6) / (edb + gap)))
                        y_off = cfg.margin_y_mm + used_d_a + gap
                        for rb in range(rows_b):
                            for cb in range(cols_b):
                                if len(items_b) >= target_count:
                                    break
                                items_b.append(
                                    (cfg.margin_x_mm + cb * (ewb + gap), y_off + rb * (edb + gap), ewb, edb, rot_b, r_a + rb, cb)
                                )
                            if len(items_b) >= target_count:
                                break
                    if items_b:
                        candidates.append(items_b)

    if not candidates:
        return []

    best = max(candidates, key=lambda c: (len(c), -round(_bbox_area_of_layout(c), 3)))
    return best


def compute_nesting_placements(
    part_width_mm: float,
    part_depth_mm: float,
    cfg: NestingConfig,
) -> list[NestedPlacement]:
    """Compute non-overlapping fixture plate placements with WCS assignments."""
    target_count = 64 if cfg.fill_sheet else cfg.part_count
    if cfg.layout_mode == "compact_2d":
        raw_items = _layout_compact_2d(part_width_mm, part_depth_mm, cfg, target_count)
    else:
        raw_items = _layout_grid(part_width_mm, part_depth_mm, cfg, target_count)

    if not raw_items:
        raise ValueError(
            f"Part ({part_width_mm:.1f} x {part_depth_mm:.1f} mm) does not fit on "
            f"{cfg.sheet_width_mm:.1f} x {cfg.sheet_depth_mm:.1f} mm sheet "
            f"with margins ({cfg.margin_x_mm:.1f}, {cfg.margin_y_mm:.1f} mm)."
        )

    wcs_codes = _assign_wcs_codes(len(raw_items), cfg.output_mode, cfg.base_wcs)
    placements: list[NestedPlacement] = []
    for idx, (ox, oy, ew, ed, rot, row, col) in enumerate(raw_items, start=1):
        placements.append(
            NestedPlacement(
                index=idx,
                row=row,
                col=col,
                origin_x_mm=round(ox, 3),
                origin_y_mm=round(oy, 3),
                center_x_mm=round(ox + 0.5 * ew, 3),
                center_y_mm=round(oy + 0.5 * ed, 3),
                width_mm=round(ew, 3),
                depth_mm=round(ed, 3),
                rotation_deg=rot,
                wcs_code=wcs_codes[idx - 1],
            )
        )
    return placements


def _resolve_effective_z_safe(
    setup_tp: SetupToolpath,
    requested_z_safe: float,
    setup: Optional[SetupSpec] = None,
) -> tuple[float, Optional[str]]:
    """Ensure inter-station retract Z never dips below any toolpath Z or box stock height."""
    max_z_seen = float("-inf")
    for op in setup_tp.operations:
        for b in op.blocks:
            if b.z is not None and float(b.z) > max_z_seen:
                max_z_seen = float(b.z)
            if b.drill_cycle is not None and float(b.drill_cycle.r_plane) > max_z_seen:
                max_z_seen = float(b.drill_cycle.r_plane)
            if b.tap_cycle is not None and float(b.tap_cycle.r_plane) > max_z_seen:
                max_z_seen = float(b.tap_cycle.r_plane)

    min_required = max_z_seen if max_z_seen > float("-inf") else 0.0
    if setup is not None and setup.stock.kind == StockKind.BOX:
        min_required = max(min_required, float(setup.stock.height) + 5.0)

    if requested_z_safe < min_required - 1e-6:
        lifted = round(min_required, 3)
        warn = (
            f"Requested z_safe_mm ({requested_z_safe:.1f} mm) is below part/toolpath top "
            f"({min_required:.1f} mm); automatically raised inter-station safe retract Z to {lifted:.1f} mm."
        )
        return lifted, warn
    return round(requested_z_safe, 3), None


def _arc_xy_extrema(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    i_off: float,
    j_off: float,
    is_cw: bool,
) -> list[tuple[float, float]]:
    """Return cardinal extrema points along an XY circular arc (if lying inside the swept angle)."""
    cx = x0 + i_off
    cy = y0 + j_off
    r = math.hypot(i_off, j_off)
    if r < 1e-6:
        return []
    a0 = math.atan2(y0 - cy, x0 - cx) % (2.0 * math.pi)
    a1 = math.atan2(y1 - cy, x1 - cx) % (2.0 * math.pi)
    full_circle = math.hypot(x1 - x0, y1 - y0) < 1e-4

    pts: list[tuple[float, float]] = []
    for k, card in enumerate((0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)):
        if full_circle:
            inside = True
        elif is_cw:
            sweep = (a0 - a1) % (2.0 * math.pi)
            dist = (a0 - card) % (2.0 * math.pi)
            inside = dist <= sweep + 1e-6
        else:
            sweep = (a1 - a0) % (2.0 * math.pi)
            dist = (card - a0) % (2.0 * math.pi)
            inside = dist <= sweep + 1e-6
        if inside:
            if k == 0:
                pts.append((cx + r, cy))
            elif k == 1:
                pts.append((cx, cy + r))
            elif k == 2:
                pts.append((cx - r, cy))
            else:
                pts.append((cx, cy - r))
    return pts


def _arc_r_to_ij(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r_val: float,
    is_cw: bool,
) -> Optional[tuple[float, float]]:
    """Recover incremental arc center (I, J) from endpoints (x0, y0)->(x1, y1) and ISO signed radius R."""
    dx = x1 - x0
    dy = y1 - y0
    chord = math.hypot(dx, dy)
    r_abs = abs(float(r_val))
    if chord < 1e-6 or r_abs < 1e-6:
        return None
    if chord > 2.0 * r_abs + 1e-4:
        return None
    half = 0.5 * chord
    h = math.sqrt(max(0.0, r_abs * r_abs - half * half))
    mx = 0.5 * (x0 + x1)
    my = 0.5 * (y0 + y1)
    # Unit left-hand normal to chord (-dy/chord, dx/chord)
    ux = -dy / chord
    uy = dx / chord
    # ISO G02/G03 signed R convention:
    # CCW + R>0 (<=180 deg) -> center on left (+u); CCW + R<0 (>180 deg) -> center on right (-u)
    # CW  + R>0 (<=180 deg) -> center on right (-u); CW  + R<0 (>180 deg) -> center on left (+u)
    if is_cw:
        sign = -1.0 if r_val >= 0.0 else 1.0
    else:
        sign = 1.0 if r_val >= 0.0 else -1.0
    cx = mx + sign * h * ux
    cy = my + sign * h * uy
    return (cx - x0, cy - y0)


def _compute_toolpath_xy_center(
    setup_tp: SetupToolpath,
    part_width_mm: Optional[float] = None,
    part_depth_mm: Optional[float] = None,
) -> tuple[float, float]:
    """Compute geometric XY centering pivot (cx, cy) for non-centered single_wcs toolpaths.

    When a toolpath already sits within the centered part box [-pw/2..+pw/2, -pd/2..+pd/2]
    (e.g. a symmetric part or a localized feature/hole offset inside a centered part), the
    origin (0, 0) is preserved. When coordinates extend outside the centered half-extents
    (e.g. a [0..W, 0..D] DXF/contour origin at the lower-left corner), the actual bounding-box
    center (cx, cy) is returned so 0/90/180/270 deg rotations stay strictly inside the sheet.
    """
    cut_xs: list[float] = []
    cut_ys: list[float] = []
    all_xs: list[float] = []
    all_ys: list[float] = []

    cut_motions = {
        MotionType.LINEAR,
        MotionType.ARC_CW,
        MotionType.ARC_CCW,
        MotionType.DRILL_CYCLE,
        MotionType.TAP_CYCLE,
        MotionType.TILTED_PLANE_ON,
    }
    xy_motions = cut_motions | {MotionType.RAPID}

    for op in setup_tp.operations:
        cur_x: Optional[float] = None
        cur_y: Optional[float] = None
        for b in op.blocks:
            m = b.motion
            if m not in xy_motions:
                continue
            prev_x, prev_y = cur_x, cur_y
            if b.x is not None:
                cur_x = float(b.x)
            if b.y is not None:
                cur_y = float(b.y)
            if cur_x is None and cur_y is None:
                continue
            if cur_x is not None:
                all_xs.append(cur_x)
                if m in cut_motions:
                    cut_xs.append(cur_x)
            if cur_y is not None:
                all_ys.append(cur_y)
                if m in cut_motions:
                    cut_ys.append(cur_y)
            if (
                m in {MotionType.ARC_CW, MotionType.ARC_CCW}
                and prev_x is not None
                and prev_y is not None
                and cur_x is not None
                and cur_y is not None
            ):
                is_cw_arc = m == MotionType.ARC_CW
                arc_ij: Optional[tuple[float, float]] = None
                if b.i is not None or b.j is not None:
                    arc_ij = (float(b.i or 0.0), float(b.j or 0.0))
                elif b.r is not None:
                    arc_ij = _arc_r_to_ij(prev_x, prev_y, cur_x, cur_y, float(b.r), is_cw=is_cw_arc)
                if arc_ij is not None:
                    for ex, ey in _arc_xy_extrema(
                        prev_x,
                        prev_y,
                        cur_x,
                        cur_y,
                        arc_ij[0],
                        arc_ij[1],
                        is_cw=is_cw_arc,
                    ):
                        cut_xs.append(ex)
                        cut_ys.append(ey)
                        all_xs.append(ex)
                        all_ys.append(ey)

    xs = cut_xs if cut_xs else all_xs
    ys = cut_ys if cut_ys else all_ys
    if not xs or not ys:
        return (0.0, 0.0)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    # Check per axis whether coordinates exceed the centered part half-extent
    if part_width_mm is not None and part_width_mm > 0.0:
        half_w = 0.5 * part_width_mm
        non_centered_x = (min_x < -half_w - 1e-3) or (max_x > half_w + 1e-3)
    else:
        non_centered_x = (max_x - min_x) > 1e-3 and abs(cx) > 1e-4

    if part_depth_mm is not None and part_depth_mm > 0.0:
        half_d = 0.5 * part_depth_mm
        non_centered_y = (min_y < -half_d - 1e-3) or (max_y > half_d + 1e-3)
    else:
        non_centered_y = (max_y - min_y) > 1e-3 and abs(cy) > 1e-4

    # Consistent corner-origin detection: if one axis clearly uses a non-centered corner origin
    # and the orthogonal axis lies strictly on one side of zero (e.g. 1st-quadrant [0..W, 0..D]),
    # center both axes together instead of half-centering one axis.
    if non_centered_x and not non_centered_y and (min_y >= -1e-3 or max_y <= 1e-3):
        non_centered_y = True
    elif non_centered_y and not non_centered_x and (min_x >= -1e-3 or max_x <= 1e-3):
        non_centered_x = True

    px = round(cx, 4) if (non_centered_x and abs(cx) >= 1e-4) else 0.0
    py = round(cy, 4) if (non_centered_y and abs(cy) >= 1e-4) else 0.0
    return (px, py)


def _transform_blocks_for_placement(
    blocks: list[ToolpathBlock],
    placement: NestedPlacement,
    *,
    output_mode: str,
    z_safe_mm: float,
    skip_tool_setup: bool,
    emit_wcs_block: bool,
    is_mill: bool,
    strip_end_stops: bool = False,
    source_center_xy: tuple[float, float] = (0.0, 0.0),
) -> list[ToolpathBlock]:
    """Transform an operation's CLData blocks for one nested station with safe Z retract & WCS shift."""
    dx = placement.center_x_mm if output_mode == "single_wcs" else 0.0
    dy = placement.center_y_mm if output_mode == "single_wcs" else 0.0
    pivot_x, pivot_y = source_center_xy if output_mode == "single_wcs" else (0.0, 0.0)
    rot = placement.rotation_deg % 360

    out: list[ToolpathBlock] = []
    part_tag = (
        f"PART {placement.index} ({placement.wcs_code} "
        f"X{placement.center_x_mm:.1f} Y{placement.center_y_mm:.1f} ROT{rot})"
    )

    if skip_tool_setup:
        # Tool is already loaded & spindle/coolant are active: retract safely to Z_safe before moving
        if is_mill:
            out.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe_mm, 3)))
        if emit_wcs_block:
            out.append(
                ToolpathBlock(
                    motion=MotionType.WORK_OFFSET,
                    wcs_code=placement.wcs_code,
                    comment=part_tag,
                )
            )
        else:
            out.append(ToolpathBlock(motion=MotionType.COMMENT, comment=part_tag))
    else:
        # First station for this tool: emit WCS switch right after TOOL_CHANGE (or before if none)
        out.append(ToolpathBlock(motion=MotionType.COMMENT, comment=part_tag))

    # Initialize modal XY to the first explicit X/Y in this operation (falling back to modal 0.0
    # when an axis is completely absent from the operation so X-only / Y-only slots preserve their
    # true local axis coordinate instead of jumping to the part center).
    cur_x = next((float(b.x) for b in blocks if b.x is not None), 0.0)
    cur_y = next((float(b.y) for b in blocks if b.y is not None), 0.0)
    tool_change_seen = False
    wcs_emitted = skip_tool_setup and emit_wcs_block
    last_feed: Optional[float] = None
    last_feed_mode: Optional[str] = None
    first_cut_after_skip = skip_tool_setup

    for b in blocks:
        m = b.motion
        if b.feed is not None and b.feed > 0.0:
            last_feed = b.feed
        if b.feed_mode:
            last_feed_mode = b.feed_mode

        if skip_tool_setup and m in {MotionType.TOOL_CHANGE, MotionType.SPINDLE, MotionType.COOLANT}:
            # Skip redundant tool-change / spindle-on / coolant-on when reusing the same tool
            continue

        if strip_end_stops:
            if m == MotionType.SPINDLE and b.spindle_mode == SpindleMode.STOP:
                continue
            if m == MotionType.COOLANT and b.coolant == CoolantMode.OFF:
                continue

        if m == MotionType.TOOL_CHANGE:
            tool_change_seen = True
            tc_upd = {"wcs_code": placement.wcs_code} if emit_wcs_block else {}
            out.append(b.model_copy(update=tc_upd) if tc_upd else b.model_copy())
            if emit_wcs_block and not wcs_emitted:
                out.append(
                    ToolpathBlock(
                        motion=MotionType.WORK_OFFSET,
                        wcs_code=placement.wcs_code,
                    )
                )
                wcs_emitted = True
            continue

        if not tool_change_seen and not skip_tool_setup and emit_wcs_block and not wcs_emitted and m in {
            MotionType.RAPID,
            MotionType.LINEAR,
            MotionType.DRILL_CYCLE,
            MotionType.TAP_CYCLE,
            MotionType.TILTED_PLANE_ON,
        }:
            out.append(ToolpathBlock(motion=MotionType.WORK_OFFSET, wcs_code=placement.wcs_code))
            wcs_emitted = True

        # Update modal local XY tracking before transforming
        has_x = b.x is not None
        has_y = b.y is not None
        if has_x:
            cur_x = float(b.x)  # type: ignore[arg-type]
        if has_y:
            cur_y = float(b.y)  # type: ignore[arg-type]

        upd: dict[str, Any] = {}
        if is_mill and (has_x or has_y) and m in {
            MotionType.RAPID,
            MotionType.LINEAR,
            MotionType.ARC_CW,
            MotionType.ARC_CCW,
            MotionType.DRILL_CYCLE,
            MotionType.TAP_CYCLE,
            MotionType.TILTED_PLANE_ON,
        }:
            rx, ry = _rot2d(cur_x - pivot_x, cur_y - pivot_y, rot)
            upd["x"] = round(rx + dx, 4)
            upd["y"] = round(ry + dy, 4)

        if is_mill and m in {MotionType.ARC_CW, MotionType.ARC_CCW} and (b.i is not None or b.j is not None):
            ri, rj = _rot2d(float(b.i or 0.0), float(b.j or 0.0), rot)
            upd["i"] = round(ri, 4)
            upd["j"] = round(rj, 4)

        if is_mill and rot != 0 and b.tool_axis is not None:
            rtx, rty = _rot2d(float(b.tool_axis[0]), float(b.tool_axis[1]), rot)
            upd["tool_axis"] = (round(rtx, 6), round(rty, 6), round(float(b.tool_axis[2]), 6))

        if is_mill and rot != 0 and b.c is not None and m in {
            MotionType.RAPID,
            MotionType.LINEAR,
            MotionType.TILTED_PLANE_ON,
        }:
            c_rot = (float(b.c) + rot) % 360.0
            if c_rot > 180.0:
                c_rot -= 360.0
            upd["c"] = round(c_rot, 4)

        if first_cut_after_skip and m in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            if b.feed is None and last_feed is not None:
                upd["feed"] = last_feed
            if b.feed_mode is None and last_feed_mode is not None:
                upd["feed_mode"] = last_feed_mode
            first_cut_after_skip = False

        out.append(b.model_copy(update=upd) if upd else b.model_copy())

    # Always finish each station at safe Z so the next station rapid never clips clamps/parts
    if is_mill:
        out.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_safe_mm, 3)))

    return out


def _group_operations_by_tool_stages(
    ops: list[OperationToolpath],
) -> list[tuple[str, list[OperationToolpath]]]:
    """Group adjacent operations sharing the same tool into ordered technological stages."""
    stages: list[tuple[str, list[OperationToolpath]]] = []
    for op in ops:
        key = f"{op.tool_id}:{op.tool_number}:{op.tool_offset}"
        if stages and stages[-1][0] == key:
            stages[-1][1].append(op)
        else:
            stages.append((key, [op]))
    return stages


def _count_tool_transitions(ops: list[OperationToolpath]) -> int:
    if not ops:
        return 0
    cnt = 0
    prev: Optional[tuple[int, int]] = None
    for op in ops:
        key = (op.tool_number, op.tool_offset)
        if key != prev:
            cnt += 1
            prev = key
    return cnt


def build_nested_setup_toolpath(
    setup_tp: SetupToolpath,
    placements: list[NestedPlacement],
    cfg: NestingConfig,
    *,
    is_mill: bool = True,
    effective_z_safe_mm: Optional[float] = None,
) -> tuple[SetupToolpath, int, int]:
    """Build consolidated or per-part SetupToolpath across all nested fixture stations.

    Returns (nested_setup_tp, tool_changes_without_consolidation, tool_changes_actual).
    """
    n_parts = len(placements)
    ops = [op for op in setup_tp.operations if op.blocks]
    single_part_tc = _count_tool_transitions(ops)
    tc_without_consolidation = single_part_tc * n_parts

    if effective_z_safe_mm is None:
        eff_z_safe, _ = _resolve_effective_z_safe(setup_tp, cfg.z_safe_mm)
    else:
        eff_z_safe = effective_z_safe_mm

    nested_ops: list[OperationToolpath] = []
    emit_wcs = cfg.output_mode == "multi_wcs"
    unrot_pw: Optional[float] = None
    unrot_pd: Optional[float] = None
    if placements:
        p0 = placements[0]
        unrot_pw, unrot_pd = _rotated_dims(p0.width_mm, p0.depth_mm, p0.rotation_deg)
    source_center_xy = (
        _compute_toolpath_xy_center(setup_tp, part_width_mm=unrot_pw, part_depth_mm=unrot_pd)
        if (is_mill and cfg.output_mode == "single_wcs")
        else (0.0, 0.0)
    )
    tc_actual = 0

    if cfg.consolidate_tools:
        # Group into tool stages; execute each stage across all placements before switching tools
        stages = _group_operations_by_tool_stages(ops)
        for _stage_key, stage_ops in stages:
            tc_actual += 1
            for p_idx, placement in enumerate(placements):
                for op_in_stage_idx, op in enumerate(stage_ops):
                    is_first_block_of_stage = (p_idx == 0 and op_in_stage_idx == 0)
                    is_last_block_of_stage = (
                        p_idx == n_parts - 1 and op_in_stage_idx == len(stage_ops) - 1
                    )
                    t_blocks = _transform_blocks_for_placement(
                        op.blocks,
                        placement,
                        output_mode=cfg.output_mode,
                        z_safe_mm=eff_z_safe,
                        skip_tool_setup=(not is_first_block_of_stage),
                        emit_wcs_block=(emit_wcs and op_in_stage_idx == 0),
                        is_mill=is_mill,
                        strip_end_stops=(not is_last_block_of_stage),
                        source_center_xy=source_center_xy,
                    )
                    n_op = OperationToolpath(
                        operation_id=f"{op.operation_id}_p{placement.index}",
                        operation_name=f"{op.operation_name} [P{placement.index} {placement.wcs_code}]",
                        operation_kind=op.operation_kind,
                        tool_id=op.tool_id,
                        tool_number=op.tool_number,
                        tool_offset=op.tool_offset,
                        tool_comment=op.tool_comment,
                        live_tool=op.live_tool,
                        is_polar=op.is_polar,
                        is_5axis=op.is_5axis,
                        channel=op.channel,
                        blocks=t_blocks,
                    )
                    n_op.recompute_metrics()
                    nested_ops.append(n_op)
    else:
        # Part-by-part mode: finish all operations on Part 1, then Part 2, ...
        for p_idx, placement in enumerate(placements):
            prev_tool_key: Optional[tuple[int, int]] = None
            for op_idx, op in enumerate(ops):
                cur_tool_key = (op.tool_number, op.tool_offset)
                same_as_prev = (
                    (cur_tool_key == prev_tool_key)
                    if op_idx > 0
                    else (p_idx > 0 and len(ops) == 1 and cur_tool_key == (ops[-1].tool_number, ops[-1].tool_offset))
                )
                if not same_as_prev:
                    tc_actual += 1
                next_reuses_tool = (
                    (op_idx + 1 < len(ops) and (ops[op_idx + 1].tool_number, ops[op_idx + 1].tool_offset) == cur_tool_key)
                    or (len(ops) == 1 and p_idx + 1 < n_parts)
                )
                t_blocks = _transform_blocks_for_placement(
                    op.blocks,
                    placement,
                    output_mode=cfg.output_mode,
                    z_safe_mm=eff_z_safe,
                    skip_tool_setup=same_as_prev,
                    emit_wcs_block=(emit_wcs and op_idx == 0),
                    is_mill=is_mill,
                    strip_end_stops=next_reuses_tool,
                    source_center_xy=source_center_xy,
                )
                n_op = OperationToolpath(
                    operation_id=f"{op.operation_id}_p{placement.index}",
                    operation_name=f"{op.operation_name} [P{placement.index} {placement.wcs_code}]",
                    operation_kind=op.operation_kind,
                    tool_id=op.tool_id,
                    tool_number=op.tool_number,
                    tool_offset=op.tool_offset,
                    tool_comment=op.tool_comment,
                    live_tool=op.live_tool,
                    is_polar=op.is_polar,
                    is_5axis=op.is_5axis,
                    channel=op.channel,
                    blocks=t_blocks,
                )
                n_op.recompute_metrics()
                nested_ops.append(n_op)
                prev_tool_key = cur_tool_key

    nested_stp = SetupToolpath(
        setup_id=f"{setup_tp.setup_id}_nested_{n_parts}x",
        setup_name=f"{setup_tp.setup_name} ({n_parts}x {cfg.output_mode.upper()})",
        program_number=setup_tp.program_number,
        operations=nested_ops,
    )
    return nested_stp, tc_without_consolidation, tc_actual


def nest_setup_toolpath(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    machine: MachineProfile,
    post: PostProcessor,
    verify_dialect: str,
    cfg: NestingConfig,
    *,
    project_id: Optional[str] = None,
    post_config: Optional[PostProcessorConfig] = None,
) -> NestingResult:
    """Nest a setup across a fixture plate, generate consolidated NC, verify & backplot it."""
    warnings: list[str] = []
    is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
    if not is_mill:
        warnings.append(
            f"Machine '{machine.key}' ({machine.kind.value}) is not a milling center; "
            "fixture-plate XY nesting is primarily intended for 3-axis / 5-axis milling setups."
        )

    pw, pd = _resolve_part_footprint(setup, setup_tp, cfg)
    placements = compute_nesting_placements(pw, pd, cfg)
    placed_n = len(placements)
    req_n = placed_n if cfg.fill_sheet else cfg.part_count
    unplaced_n = max(0, req_n - placed_n)
    if unplaced_n > 0:
        warnings.append(
            f"Sheet ({cfg.sheet_width_mm:.0f}x{cfg.sheet_depth_mm:.0f} mm) accommodated "
            f"{placed_n} of {req_n} requested parts ({unplaced_n} unplaced)."
        )

    sheet_area = max(cfg.sheet_width_mm * cfg.sheet_depth_mm, 1e-6)
    parts_area = sum(p.width_mm * p.depth_mm for p in placements)
    utilization_pct = round(min(100.0, 100.0 * parts_area / sheet_area), 2)

    min_x = min(p.origin_x_mm for p in placements)
    min_y = min(p.origin_y_mm for p in placements)
    max_x = max(p.origin_x_mm + p.width_mm for p in placements)
    max_y = max(p.origin_y_mm + p.depth_mm for p in placements)
    bbox_area = max((max_x - min_x) * (max_y - min_y), 1e-6)
    bounding_util_pct = round(min(100.0, 100.0 * parts_area / bbox_area), 2)

    eff_z_safe, z_warn = _resolve_effective_z_safe(setup_tp, cfg.z_safe_mm, setup=setup if is_mill else None)
    if z_warn:
        warnings.append(z_warn)

    nested_stp, tc_no_cons, tc_actual = build_nested_setup_toolpath(
        setup_tp,
        placements,
        cfg,
        is_mill=is_mill,
        effective_z_safe_mm=eff_z_safe,
    )
    tc_saved = max(0, tc_no_cons - tc_actual)
    time_saved_sec = round(tc_saved * cfg.tool_change_time_sec, 2)

    first_wcs = placements[0].wcs_code if placements else cfg.base_wcs
    gcode = post.post_process(nested_stp, machine, wcs_code=first_wcs, config=post_config)
    verification = verify_gcode(gcode, dialect=verify_dialect, machine=machine)

    bp_valid: Optional[bool] = None
    bp_motions = 0
    bp_arcs = 0
    bp_issues: list[dict[str, Any]] = []
    if cfg.run_backplot:
        bp = backplot_gcode(gcode, dialect=verify_dialect, machine=machine, include_mesh=False)
        bp_valid = bp.valid
        bp_motions = bp.motion_blocks
        bp_arcs = bp.arcs_count
        bp_issues = [iss.model_dump() for iss in bp.issues]

    # Estimate total cycle time accurately subtracting redundant tool-change overhead on consolidated ops
    base_time = nested_stp.total_time_sec
    # Each OperationToolpath.recompute_metrics adds 3.0s tc overhead; adjust to actual tc_actual * tc_time
    raw_ops_count = len(nested_stp.operations)
    est_cycle_sec = round(max(1.0, base_time - raw_ops_count * 3.0 + tc_actual * cfg.tool_change_time_sec), 2)

    return NestingResult(
        project_id=project_id,
        setup_id=setup.id,
        layout_mode=cfg.layout_mode,
        output_mode=cfg.output_mode,
        consolidate_tools=cfg.consolidate_tools,
        sheet_width_mm=cfg.sheet_width_mm,
        sheet_depth_mm=cfg.sheet_depth_mm,
        part_width_mm=pw,
        part_depth_mm=pd,
        requested_parts=req_n,
        placed_parts=placed_n,
        unplaced_parts=unplaced_n,
        utilization_pct=utilization_pct,
        bounding_utilization_pct=bounding_util_pct,
        tool_changes_without_consolidation=tc_no_cons,
        tool_changes_actual=tc_actual,
        tool_changes_saved=tc_saved,
        estimated_cycle_time_sec=est_cycle_sec,
        estimated_time_saved_sec=time_saved_sec,
        z_safe_mm=eff_z_safe,
        placements=placements,
        dialect=verify_dialect,
        gcode=gcode,
        verification=verification,
        backplot_valid=bp_valid,
        backplot_motion_blocks=bp_motions,
        backplot_arcs_count=bp_arcs,
        backplot_issues=bp_issues,
        warnings=warnings,
    )


__all__ = [
    "NestedPlacement",
    "NestingConfig",
    "NestingResult",
    "build_nested_setup_toolpath",
    "compute_nesting_placements",
    "nest_setup_toolpath",
]
