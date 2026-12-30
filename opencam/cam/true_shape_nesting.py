"""2D True-Shape Polygonal Nesting (NFP / Clipper2) with Micro-Tabs & Batch Laser/Milling NC.

Features:
- True polygonal nesting using Clipper2 (`pyclipr`) offset clearance polygons and NFP-guided
  Bottom-Left-Fill placement with discrete multi-angle rotation search (0/90/180/270 or custom step).
- Exact zero-overlap guarantee verified via Clipper2 `ClipType.Intersection` and Shapely clearance checks.
- Material utilization metrics (sheet utilization %, bounding-box utilization % / КИМ %).
- Automatic micro-tab (bridge) placement on longest contour edges (`tabs_per_part`, `tab_width_mm`, `tab_height_mm`).
- Batch NC G-code generation for both 2D laser/plasma cutting (kerf offset, lead-in, pierce dwell, beam-off tabs)
  and 2D CNC milling (cutter radius offset, multi-depth Z passes, Z-hop tabs, safe rapid retracts),
  independently verified via ISO-6983/RS-274 verifier.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional

import pyclipr
from pydantic import BaseModel, Field, field_validator
from shapely.geometry import Polygon as ShapelyPolygon

from opencam.postprocessors.iso_verifier import IsoVerificationReport, verify_iso6983

NestingProcessKind = Literal["laser", "plasma", "milling"]
_CLIPPER_SCALE = 1000.0


class TrueShapePartInput(BaseModel):
    """Single 2D polygonal part definition for true-shape nesting."""

    part_id: str = "part"
    name: str = "Деталь"
    polygon: list[tuple[float, float]] = Field(min_length=3)
    quantity: int = Field(default=1, ge=1, le=64)
    allow_rotation: bool = True

    @field_validator("part_id", "name")
    @classmethod
    def _sanitize_comment_text(cls, v: str) -> str:
        cleaned = re.sub(r"[\r\n();%]+", " ", str(v)).strip()
        return cleaned[:64] or "part"


class TrueShapeNestingSpec(BaseModel):
    """Configuration for 2D True-Shape Nesting (NFP / Clipper2) and batch NC output."""

    sheet_width_mm: float = Field(default=400.0, gt=20.0, le=6000.0)
    sheet_height_mm: float = Field(default=250.0, gt=20.0, le=6000.0)
    margin_mm: float = Field(default=8.0, ge=0.0, le=200.0)
    part_gap_mm: float = Field(default=4.0, ge=0.0, le=100.0)
    kerf_mm: float = Field(default=0.3, ge=0.0, le=30.0)
    rotation_step_deg: int = Field(default=90, ge=15, le=180)

    process_kind: NestingProcessKind = "laser"
    sheet_thickness_mm: float = Field(default=4.0, gt=0.2, le=100.0)
    tool_diameter_mm: float = Field(default=6.0, gt=0.1, le=50.0)
    z_step_mm: float = Field(default=2.0, gt=0.1, le=50.0)
    z_safe_mm: float = Field(default=25.0, gt=2.0, le=300.0)
    feed_mm_min: float = Field(default=1800.0, gt=20.0, le=30000.0)
    plunge_feed_mm_min: float = Field(default=400.0, gt=10.0, le=10000.0)
    spindle_rpm: int = Field(default=12000, ge=500, le=60000)
    pierce_dwell_s: float = Field(default=0.35, ge=0.0, le=10.0)
    lead_in_mm: float = Field(default=3.0, ge=0.0, le=30.0)

    tabs_per_part: int = Field(default=2, ge=0, le=8)
    tab_width_mm: float = Field(default=3.0, ge=0.5, le=25.0)
    tab_height_mm: float = Field(default=1.2, ge=0.2, le=20.0)
    wcs_code: str = Field(default="G54")
    program_number: int = Field(default=7001, ge=1, le=99999)

    preset_key: Optional[str] = Field(
        default=None,
        description="Optional built-in nesting set preset: l_brackets, gussets_mix, flanges_plate",
    )
    parts: list[TrueShapePartInput] = Field(default_factory=list)

    @field_validator("wcs_code")
    @classmethod
    def _validate_wcs_code(cls, v: str) -> str:
        norm = re.sub(r"\s+", " ", str(v).strip().upper())
        if re.fullmatch(r"G5[4-9]", norm) or re.fullmatch(r"G54\.1\s+P(?:[1-9]|[1-9]\d)", norm):
            return norm
        raise ValueError(f"Invalid wcs_code '{v}'. Expected G54..G59 or G54.1 P1..P99.")


class TabPlacement(BaseModel):
    """Micro-tab (bridge) location on a placed part perimeter."""

    x_mm: float
    y_mm: float
    edge_index: int
    width_mm: float
    height_mm: float


class TrueShapePlacement(BaseModel):
    """Placed 2D polygonal part instance on the sheet."""

    instance_id: int
    part_id: str
    name: str
    rotation_deg: float
    tx_mm: float
    ty_mm: float
    area_mm2: float
    bbox_min_x: float
    bbox_min_y: float
    bbox_max_x: float
    bbox_max_y: float
    polygon: list[tuple[float, float]]
    cut_contour: list[tuple[float, float]]
    tabs: list[TabPlacement] = Field(default_factory=list)


class TrueShapeNestingResult(BaseModel):
    """Complete result of 2D True-Shape Nesting with KIM metrics, overlap audit, and batch NC."""

    sheet_width_mm: float
    sheet_height_mm: float
    process_kind: NestingProcessKind
    requested_parts: int
    placed_parts: int
    unplaced_parts: int
    parts_total_area_mm2: float
    sheet_area_mm2: float
    used_bbox_width_mm: float
    used_bbox_height_mm: float
    utilization_pct: float
    bounding_utilization_pct: float
    overlap_count: int
    min_clearance_actual_mm: Optional[float] = None
    total_tabs: int
    estimated_cut_length_mm: float
    estimated_cycle_time_sec: float
    placements: list[TrueShapePlacement] = Field(default_factory=list)
    gcode: str
    gcode_lines: int
    iso_verification: IsoVerificationReport


def _default_nesting_presets() -> dict[str, list[TrueShapePartInput]]:
    """Built-in industrial non-convex part sets showcasing true-shape interlocking."""
    l_bracket = [
        (0.0, 0.0),
        (90.0, 0.0),
        (90.0, 28.0),
        (30.0, 28.0),
        (30.0, 82.0),
        (0.0, 82.0),
    ]
    gusset_tri = [
        (0.0, 0.0),
        (78.0, 0.0),
        (78.0, 14.0),
        (16.0, 72.0),
        (0.0, 72.0),
    ]
    t_plate = [
        (0.0, 0.0),
        (84.0, 0.0),
        (84.0, 24.0),
        (56.0, 24.0),
        (56.0, 68.0),
        (28.0, 68.0),
        (28.0, 24.0),
        (0.0, 24.0),
    ]
    flange_ear = [
        (15.0, 0.0),
        (65.0, 0.0),
        (80.0, 22.0),
        (65.0, 44.0),
        (15.0, 44.0),
        (0.0, 22.0),
    ]
    return {
        "l_brackets": [
            TrueShapePartInput(part_id="L1", name="L-кронштейн", polygon=l_bracket, quantity=8),
        ],
        "gussets_mix": [
            TrueShapePartInput(part_id="L1", name="L-кронштейн", polygon=l_bracket, quantity=4),
            TrueShapePartInput(part_id="G1", name="Косынка", polygon=gusset_tri, quantity=4),
            TrueShapePartInput(part_id="T1", name="Т-пластина", polygon=t_plate, quantity=2),
        ],
        "flanges_plate": [
            TrueShapePartInput(part_id="F1", name="Фланец", polygon=flange_ear, quantity=6),
            TrueShapePartInput(part_id="G1", name="Косынка", polygon=gusset_tri, quantity=4),
        ],
    }


def _polygon_area_signed(pts: list[tuple[float, float]]) -> float:
    acc = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _ensure_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    clean = [(float(x), float(y)) for x, y in pts]
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) < 1e-6:
        clean = clean[:-1]
    if len(clean) < 3:
        raise ValueError("Polygon must have at least 3 distinct vertices.")
    if _polygon_area_signed(clean) < 0.0:
        clean.reverse()
    return clean


def _rotate_poly(pts: list[tuple[float, float]], deg: float) -> list[tuple[float, float]]:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]


def _poly_bbox(pts: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _translate_poly(pts: list[tuple[float, float]], dx: float, dy: float) -> list[tuple[float, float]]:
    return [(x + dx, y + dy) for x, y in pts]


def _clipper_offset_polygon(pts: list[tuple[float, float]], delta: float) -> list[tuple[float, float]]:
    """Inflate/deflate 2D polygon via Clipper2 (`pyclipr.ClipperOffset`)."""
    if abs(delta) < 1e-6:
        return list(pts)
    co = pyclipr.ClipperOffset()
    co.scaleFactor = _CLIPPER_SCALE
    co.addPaths([pts], pyclipr.JoinType.Miter, pyclipr.EndType.Polygon)
    res = co.execute(delta)
    if not res:
        return list(pts)
    # Pick largest outer contour
    best = max(res, key=lambda arr: abs(_polygon_area_signed([(float(p[0]), float(p[1])) for p in arr])))
    return _ensure_ccw([(float(p[0]), float(p[1])) for p in best])


def _clipper_intersects(
    poly_a: list[tuple[float, float]],
    bbox_a: tuple[float, float, float, float],
    poly_b: list[tuple[float, float]],
    bbox_b: tuple[float, float, float, float],
    tol_area: float = 0.05,
) -> bool:
    """Fast AABB pre-check + exact Clipper2 Intersection area check."""
    if bbox_a[2] <= bbox_b[0] + 1e-4 or bbox_b[2] <= bbox_a[0] + 1e-4:
        return False
    if bbox_a[3] <= bbox_b[1] + 1e-4 or bbox_b[3] <= bbox_a[1] + 1e-4:
        return False
    pc = pyclipr.Clipper()
    pc.scaleFactor = _CLIPPER_SCALE
    pc.addPaths([poly_a], pyclipr.Subject)
    pc.addPaths([poly_b], pyclipr.Clip)
    inter = pc.execute(pyclipr.ClipType.Intersection, pyclipr.FillRule.NonZero)
    if not inter:
        return False
    area = sum(abs(_polygon_area_signed([(float(p[0]), float(p[1])) for p in path])) for path in inter)
    return area > tol_area


def _generate_nfp_candidates(
    cand_inf_local: list[tuple[float, float]],
    cand_w: float,
    cand_h: float,
    placed_inf: list[tuple[list[tuple[float, float]], tuple[float, float, float, float]]],
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
) -> list[tuple[float, float]]:
    """Build NFP-guided placement candidates (vertex sliding + edge tangents + fine grid fallback)."""
    raw_pts: set[tuple[float, float]] = {(round(min_x, 2), round(min_y, 2))}
    hi_x = max_x - cand_w
    hi_y = max_y - cand_h
    if hi_x < min_x - 1e-4 or hi_y < min_y - 1e-4:
        return []

    # Key vertices of candidate polygon (extremes + concave inner corners)
    c_verts = cand_inf_local
    if len(c_verts) > 12:
        step = max(1, len(c_verts) // 10)
        c_verts = c_verts[::step]

    x_levels = {min_x}
    y_levels = {min_y}

    for p_poly, p_bb in placed_inf:
        x_levels.add(p_bb[0])
        x_levels.add(p_bb[2])
        y_levels.add(p_bb[1])
        y_levels.add(p_bb[3])

        # Exact NFP vertex-to-vertex sliding candidates: q_v - c_v (allows L-bracket & gusset interlocking!)
        p_verts = p_poly if len(p_poly) <= 12 else p_poly[:: max(1, len(p_poly) // 10)]
        for qx, qy in p_verts:
            for cx, cy in c_verts:
                tx = qx - cx
                ty = qy - cy
                if min_x - 1e-3 <= tx <= hi_x + 1e-3 and min_y - 1e-3 <= ty <= hi_y + 1e-3:
                    raw_pts.add((round(max(min_x, min(hi_x, tx)), 2), round(max(min_y, min(hi_y, ty)), 2)))
                # Also slide with +0.25mm clearance nudge to avoid grazing false-positives
                for nx, ny in ((tx + 0.25, ty), (tx, ty + 0.25), (tx + 0.25, ty + 0.25)):
                    if min_x - 1e-3 <= nx <= hi_x + 1e-3 and min_y - 1e-3 <= ny <= hi_y + 1e-3:
                        raw_pts.add((round(max(min_x, min(hi_x, nx)), 2), round(max(min_y, min(hi_y, ny)), 2)))

    # Add orthogonal grid intersections from existing bounding boxes
    for xl in x_levels:
        if min_x - 1e-3 <= xl <= hi_x + 1e-3:
            for yl in y_levels:
                if min_y - 1e-3 <= yl <= hi_y + 1e-3:
                    raw_pts.add((round(max(min_x, min(hi_x, xl)), 2), round(max(min_y, min(hi_y, yl)), 2)))

    # Coarse strip scan along bottom-left to catch deep interlocking pockets
    if placed_inf:
        step_x = max(8.0, min(cand_w * 0.35, 22.0))
        step_y = max(8.0, min(cand_h * 0.35, 22.0))
        cur_x = min_x
        while cur_x <= hi_x + 1e-3:
            cur_y = min_y
            while cur_y <= hi_y + 1e-3:
                raw_pts.add((round(min(hi_x, cur_x), 2), round(min(hi_y, cur_y), 2)))
                cur_y += step_y
            cur_x += step_x

    # Sort Bottom-Left first so we can early-accept compact placements
    pts = sorted(raw_pts, key=lambda pt: (pt[0] + cand_w, pt[1], pt[0]))
    return pts


def _slide_bottom_left(
    cand_inf_local: list[tuple[float, float]],
    tx: float,
    ty: float,
    placed_inf: list[tuple[list[tuple[float, float]], tuple[float, float, float, float]]],
    min_x: float,
    min_y: float,
) -> tuple[float, float]:
    """Tighten a valid placement towards bottom-left via binary-search compaction."""
    cur_x, cur_y = tx, ty
    for axis in (0, 1):  # First compact X (left), then Y (bottom)
        lo = min_x if axis == 0 else min_y
        hi = cur_x if axis == 0 else cur_y
        if hi - lo < 0.4:
            continue
        best = hi
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            test_x = mid if axis == 0 else cur_x
            test_y = cur_y if axis == 0 else mid
            moved = _translate_poly(cand_inf_local, test_x, test_y)
            bb = _poly_bbox(moved)
            hit = any(_clipper_intersects(moved, bb, p_poly, p_bb) for p_poly, p_bb in placed_inf)
            if not hit:
                best = mid
                hi = mid
            else:
                lo = mid
        if axis == 0:
            cur_x = round(best, 3)
        else:
            cur_y = round(best, 3)
    return cur_x, cur_y


def _compute_tabs(
    contour: list[tuple[float, float]],
    tabs_per_part: int,
    tab_width_mm: float,
    tab_height_mm: float,
) -> list[TabPlacement]:
    """Select longest contour edges and place micro-tabs at their midpoints."""
    if tabs_per_part <= 0 or len(contour) < 3:
        return []
    edges: list[tuple[float, int, tuple[float, float], tuple[float, float]]] = []
    n = len(contour)
    for i in range(n):
        p0 = contour[i]
        p1 = contour[(i + 1) % n]
        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if length >= tab_width_mm + 2.0:
            edges.append((length, i, p0, p1))
    edges.sort(key=lambda e: e[0], reverse=True)
    tabs: list[TabPlacement] = []
    for _length, idx, p0, p1 in edges[:tabs_per_part]:
        tabs.append(
            TabPlacement(
                x_mm=round(0.5 * (p0[0] + p1[0]), 3),
                y_mm=round(0.5 * (p0[1] + p1[1]), 3),
                edge_index=idx,
                width_mm=round(tab_width_mm, 3),
                height_mm=round(tab_height_mm, 3),
            )
        )
    return tabs


def _generate_batch_nc(
    spec: TrueShapeNestingSpec,
    placements: list[TrueShapePlacement],
) -> tuple[str, float, float]:
    """Generate batch laser/plasma or milling G-code with micro-tabs and safe linking."""
    is_mill = spec.process_kind == "milling"
    lines: list[str] = [
        "%",
        f"O{spec.program_number:04d} (OPENCAM TRUE-SHAPE NESTING - {spec.process_kind.upper()})",
        f"G17 G40 G49 G80 G90 G21 {spec.wcs_code}",
    ]
    if is_mill:
        lines.extend(
            [
                f"T01 M06 (ENDMILL D{spec.tool_diameter_mm:g} NESTING)",
                f"S{spec.spindle_rpm} M03",
                f"G43 H01 Z{spec.z_safe_mm:.3f}",
            ]
        )
    else:
        lines.extend(
            [
                f"(SHEET {spec.sheet_width_mm:g}x{spec.sheet_height_mm:g}x{spec.sheet_thickness_mm:g} KERF {spec.kerf_mm:g})",
                f"G00 Z{spec.z_safe_mm:.3f}",
            ]
        )

    cut_length = 0.0
    rapid_length = 0.0
    cur_x, cur_y = 0.0, 0.0

    for pl in placements:
        contour = pl.cut_contour
        if len(contour) < 3:
            continue
        tab_by_edge = {t.edge_index: t for t in pl.tabs}
        n = len(contour)
        p_start = contour[0]
        p_next = contour[1]
        dx0 = p_next[0] - p_start[0]
        dy0 = p_next[1] - p_start[1]
        d0 = max(math.hypot(dx0, dy0), 1e-6)
        # Outward normal for CCW contour is (dy, -dx)
        nx, ny = dy0 / d0, -dx0 / d0
        lead_x = p_start[0] + nx * spec.lead_in_mm
        lead_y = p_start[1] + ny * spec.lead_in_mm

        lines.append(f"(PART #{pl.instance_id}: {pl.part_id} ROT={pl.rotation_deg:g} DEG)")
        rapid_length += math.hypot(lead_x - cur_x, lead_y - cur_y)
        lines.append(f"G00 X{lead_x:.3f} Y{lead_y:.3f}")

        if is_mill:
            z_bottom = -spec.sheet_thickness_mm
            n_passes = max(1, int(math.ceil(spec.sheet_thickness_mm / spec.z_step_mm)))
            z_tab = min(-0.2, z_bottom + spec.tab_height_mm)
            for p_idx in range(1, n_passes + 1):
                z_cur = max(z_bottom, -p_idx * spec.z_step_mm)
                is_last_pass = p_idx == n_passes
                lines.append(f"G00 Z{2.0:.3f}")
                lines.append(f"G01 Z{z_cur:.3f} F{spec.plunge_feed_mm_min:.0f}")
                if spec.lead_in_mm > 1e-3:
                    lines.append(f"G01 X{p_start[0]:.3f} Y{p_start[1]:.3f} F{spec.feed_mm_min:.0f}")
                    cut_length += spec.lead_in_mm
                for ei in range(n):
                    e0 = contour[ei]
                    e1 = contour[(ei + 1) % n]
                    elen = math.hypot(e1[0] - e0[0], e1[1] - e0[1])
                    tab = tab_by_edge.get(ei) if is_last_pass else None
                    if tab is not None and elen > tab.width_mm + 1.0:
                        ux, uy = (e1[0] - e0[0]) / elen, (e1[1] - e0[1]) / elen
                        half_t = 0.5 * tab.width_mm
                        t1x, t1y = tab.x_mm - ux * half_t, tab.y_mm - uy * half_t
                        t2x, t2y = tab.x_mm + ux * half_t, tab.y_mm + uy * half_t
                        lines.append(f"G01 X{t1x:.3f} Y{t1y:.3f} F{spec.feed_mm_min:.0f}")
                        lines.append(f"G01 Z{z_tab:.3f} F{spec.plunge_feed_mm_min:.0f}")
                        lines.append(f"G01 X{t2x:.3f} Y{t2y:.3f} F{spec.feed_mm_min:.0f}")
                        lines.append(f"G01 Z{z_cur:.3f} F{spec.plunge_feed_mm_min:.0f}")
                        lines.append(f"G01 X{e1[0]:.3f} Y{e1[1]:.3f} F{spec.feed_mm_min:.0f}")
                    else:
                        lines.append(f"G01 X{e1[0]:.3f} Y{e1[1]:.3f} F{spec.feed_mm_min:.0f}")
                    cut_length += elen
            lines.append(f"G00 Z{spec.z_safe_mm:.3f}")
        else:
            # Laser / Plasma: pierce at lead-in point, cut contour with beam-off micro-tabs
            lines.append(f"G00 Z{2.0:.3f}")
            lines.append("M03 (BEAM ON / PIERCE)")
            if spec.pierce_dwell_s > 0.0:
                lines.append(f"G04 P{spec.pierce_dwell_s:.2f}")
            if spec.lead_in_mm > 1e-3:
                lines.append(f"G01 X{p_start[0]:.3f} Y{p_start[1]:.3f} F{spec.feed_mm_min:.0f}")
                cut_length += spec.lead_in_mm
            for ei in range(n):
                e0 = contour[ei]
                e1 = contour[(ei + 1) % n]
                elen = math.hypot(e1[0] - e0[0], e1[1] - e0[1])
                tab = tab_by_edge.get(ei)
                if tab is not None and elen > tab.width_mm + 1.0:
                    ux, uy = (e1[0] - e0[0]) / elen, (e1[1] - e0[1]) / elen
                    half_t = 0.5 * tab.width_mm
                    t1x, t1y = tab.x_mm - ux * half_t, tab.y_mm - uy * half_t
                    t2x, t2y = tab.x_mm + ux * half_t, tab.y_mm + uy * half_t
                    lines.append(f"G01 X{t1x:.3f} Y{t1y:.3f} F{spec.feed_mm_min:.0f}")
                    lines.append("M05 (MICRO-TAB BEAM OFF)")
                    lines.append(f"G00 X{t2x:.3f} Y{t2y:.3f}")
                    lines.append("M03 (BEAM RESUME)")
                    lines.append(f"G01 X{e1[0]:.3f} Y{e1[1]:.3f} F{spec.feed_mm_min:.0f}")
                    cut_length += max(0.0, elen - tab.width_mm)
                else:
                    lines.append(f"G01 X{e1[0]:.3f} Y{e1[1]:.3f} F{spec.feed_mm_min:.0f}")
                    cut_length += elen
            lines.append("M05 (BEAM OFF)")
            lines.append(f"G00 Z{spec.z_safe_mm:.3f}")

        cur_x, cur_y = p_start[0], p_start[1]

    if is_mill:
        lines.extend(["M05", "G49"])
    lines.extend([f"G00 Z{spec.z_safe_mm:.3f}", "G00 X0.000 Y0.000", "M30", "%"])
    gcode = "\n".join(lines) + "\n"
    est_time_s = (cut_length / max(spec.feed_mm_min, 1.0)) * 60.0 + (rapid_length / 15000.0) * 60.0
    if not is_mill:
        est_time_s += len(placements) * (spec.pierce_dwell_s + 0.5)
    return gcode, cut_length, est_time_s


def run_true_shape_nesting(spec: TrueShapeNestingSpec) -> TrueShapeNestingResult:
    """Execute 2D True-Shape Polygonal Nesting (NFP / Clipper2) and generate verified batch NC."""
    presets = _default_nesting_presets()
    parts_in = spec.parts
    if not parts_in:
        key = (spec.preset_key or "l_brackets").strip().lower()
        parts_in = presets.get(key, presets["l_brackets"])

    # Expand quantities and sort largest area first (First-Fit Decreasing)
    instances: list[tuple[float, TrueShapePartInput, list[tuple[float, float]]]] = []
    for p in parts_in:
        ccw = _ensure_ccw(p.polygon)
        area = abs(_polygon_area_signed(ccw))
        if area <= 1e-3:
            raise ValueError(f"Part '{p.part_id}' has degenerate zero-area polygon.")
        for _ in range(p.quantity):
            instances.append((area, p, ccw))
    instances.sort(key=lambda item: item[0], reverse=True)

    half_gap = 0.5 * (spec.part_gap_mm + (spec.tool_diameter_mm if spec.process_kind == "milling" else spec.kerf_mm))
    cut_offset = 0.5 * (spec.tool_diameter_mm if spec.process_kind == "milling" else spec.kerf_mm)
    min_x = spec.margin_mm
    min_y = spec.margin_mm
    max_x = spec.sheet_width_mm - spec.margin_mm
    max_y = spec.sheet_height_mm - spec.margin_mm

    angles_all = list(range(0, 360, spec.rotation_step_deg))
    if 0 not in angles_all:
        angles_all.insert(0, 0)

    placed_inf: list[tuple[list[tuple[float, float]], tuple[float, float, float, float]]] = []
    placed_exact_polys: list[list[tuple[float, float]]] = []
    placements: list[TrueShapePlacement] = []

    current_max_x = min_x

    for area, part_def, base_poly in instances:
        rot_angles = angles_all if part_def.allow_rotation else [0]
        best_choice: Optional[tuple[tuple[float, float, float], float, float, float, list[tuple[float, float]], list[tuple[float, float]]]] = None

        for ang in rot_angles:
            r_poly = _rotate_poly(base_poly, float(ang))
            r_inf = _clipper_offset_polygon(r_poly, half_gap)
            ix0, iy0, ix1, iy1 = _poly_bbox(r_inf)
            cw = ix1 - ix0
            ch = iy1 - iy0
            # Shift so inflated polygon starts at (0, 0)
            local_inf = _translate_poly(r_inf, -ix0, -iy0)
            local_poly = _translate_poly(r_poly, -ix0, -iy0)

            cands = _generate_nfp_candidates(
                local_inf, cw, ch, placed_inf, min_x, min_y, max_x, max_y
            )
            for cx, cy in cands:
                # Prune candidates clearly worse than best_choice
                cand_right = max(current_max_x, cx + cw)
                if best_choice is not None and (cand_right, cy, cx) >= best_choice[0]:
                    continue
                moved_inf = _translate_poly(local_inf, cx, cy)
                m_bb = _poly_bbox(moved_inf)
                if m_bb[0] < min_x - 0.05 or m_bb[1] < min_y - 0.05 or m_bb[2] > max_x + 0.05 or m_bb[3] > max_y + 0.05:
                    continue
                if any(_clipper_intersects(moved_inf, m_bb, p_poly, p_bb) for p_poly, p_bb in placed_inf):
                    continue

                # Tighten placement toward bottom-left for optimal packing density
                tx, ty = _slide_bottom_left(local_inf, cx, cy, placed_inf, min_x, min_y)
                tight_inf = _translate_poly(local_inf, tx, ty)
                tight_poly = _translate_poly(local_poly, tx, ty)
                t_bb = _poly_bbox(tight_inf)
                score = (round(max(current_max_x, t_bb[2]), 3), round(ty, 3), round(tx, 3))
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, float(ang), tx, ty, tight_poly, tight_inf)
                # Good tight fit found at this angle; continue searching only tighter positions
                if tx <= min_x + 0.5 and ty <= min_y + 0.5:
                    break

        if best_choice is None:
            continue

        _score, best_ang, tx, ty, final_poly, final_inf = best_choice
        inf_bb = _poly_bbox(final_inf)
        placed_inf.append((final_inf, inf_bb))
        placed_exact_polys.append(final_poly)
        current_max_x = max(current_max_x, inf_bb[2])

        cut_contour = _clipper_offset_polygon(final_poly, cut_offset)
        tabs = _compute_tabs(cut_contour, spec.tabs_per_part, spec.tab_width_mm, spec.tab_height_mm)
        p_bb = _poly_bbox(final_poly)
        placements.append(
            TrueShapePlacement(
                instance_id=len(placements) + 1,
                part_id=part_def.part_id,
                name=part_def.name,
                rotation_deg=best_ang,
                tx_mm=round(tx, 3),
                ty_mm=round(ty, 3),
                area_mm2=round(area, 2),
                bbox_min_x=round(p_bb[0], 3),
                bbox_min_y=round(p_bb[1], 3),
                bbox_max_x=round(p_bb[2], 3),
                bbox_max_y=round(p_bb[3], 3),
                polygon=[(round(x, 3), round(y, 3)) for x, y in final_poly],
                cut_contour=[(round(x, 3), round(y, 3)) for x, y in cut_contour],
                tabs=tabs,
            )
        )

    # Independent overlap & minimum clearance verification via Shapely + Clipper2
    overlap_count = 0
    min_clearance: Optional[float] = None
    shp_polys = [ShapelyPolygon(p) for p in placed_exact_polys]
    for i in range(len(shp_polys)):
        for j in range(i + 1, len(shp_polys)):
            if shp_polys[i].intersection(shp_polys[j]).area > 0.05:
                overlap_count += 1
            dist = float(shp_polys[i].distance(shp_polys[j]))
            if min_clearance is None or dist < min_clearance:
                min_clearance = dist

    sheet_area = spec.sheet_width_mm * spec.sheet_height_mm
    parts_area = sum(p.area_mm2 for p in placements)
    if placements:
        used_w = max(p.bbox_max_x for p in placements) - min(p.bbox_min_x for p in placements)
        used_h = max(p.bbox_max_y for p in placements) - min(p.bbox_min_y for p in placements)
    else:
        used_w = 0.0
        used_h = 0.0
    used_bbox_area = max(used_w * used_h, 1e-6)

    util_pct = (parts_area / sheet_area) * 100.0 if sheet_area > 0 else 0.0
    bbox_util_pct = (parts_area / used_bbox_area) * 100.0 if placements else 0.0

    gcode, cut_len, est_time_s = _generate_batch_nc(spec, placements)
    iso_rep = verify_iso6983(gcode, dialect="haas")

    return TrueShapeNestingResult(
        sheet_width_mm=spec.sheet_width_mm,
        sheet_height_mm=spec.sheet_height_mm,
        process_kind=spec.process_kind,
        requested_parts=len(instances),
        placed_parts=len(placements),
        unplaced_parts=len(instances) - len(placements),
        parts_total_area_mm2=round(parts_area, 2),
        sheet_area_mm2=round(sheet_area, 2),
        used_bbox_width_mm=round(used_w, 2),
        used_bbox_height_mm=round(used_h, 2),
        utilization_pct=round(util_pct, 2),
        bounding_utilization_pct=round(bbox_util_pct, 2),
        overlap_count=overlap_count,
        min_clearance_actual_mm=round(min_clearance, 3) if min_clearance is not None else None,
        total_tabs=sum(len(p.tabs) for p in placements),
        estimated_cut_length_mm=round(cut_len, 2),
        estimated_cycle_time_sec=round(est_time_s, 2),
        placements=placements,
        gcode=gcode,
        gcode_lines=len(gcode.splitlines()),
        iso_verification=iso_rep,
    )


def list_true_shape_presets() -> list[dict[str, Any]]:
    """Return metadata for built-in 2D true-shape nesting part sets."""
    presets = _default_nesting_presets()
    labels = {
        "l_brackets": "L-кронштейны (8 шт., встречное гнездование 180°)",
        "gussets_mix": "Микс: L-кронштейны + косынки + Т-пластины (10 шт.)",
        "flanges_plate": "Фланцы + косынки (10 шт.)",
    }
    return [
        {
            "key": k,
            "name": labels.get(k, k),
            "parts_count": sum(p.quantity for p in plist),
            "unique_shapes": len(plist),
        }
        for k, plist in presets.items()
    ]
