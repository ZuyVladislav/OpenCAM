"""4-Axis Wire EDM (XYUV) CAM & Multi-Controller Postprocessor Engine.

Supports:
- Independent lower (XY) and upper (UV) 2D contours with arc-length or vertex-pair synchronization
- Automatic constant-taper upper contour synthesis from taper angle & workpiece height
- Multi-pass rough + skim offsets (wire diameter + spark gap + decreasing skim stock)
- Automatic slug-retention tabs (`tab_width_mm`) with `M00` stop and tab cut-off pass
- Four industrial Wire EDM postprocessor dialects:
  Fanuc Robocut, AgieCharmilles, Mitsubishi MV, and Sodick
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

WireEdmDialect = Literal["fanuc", "agiecharmilles", "mitsubishi", "sodick"]
WireSyncMode = Literal["arc_length", "vertex_pairs"]


def _poly_signed_area_2d(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))


class WireEdm4AxisSpec(BaseModel):
    """4-axis Wire EDM XYUV geometry, technology & postprocessor parameters."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = "Матрица 4X Wire EDM (квадрат→окружность)"
    lower_contour: list[tuple[float, float]] = Field(
        default_factory=lambda: [
            (-15.0, -15.0),
            (15.0, -15.0),
            (15.0, 15.0),
            (-15.0, 15.0),
        ],
        min_length=3,
        description="Closed lower XY contour vertices in mm",
    )
    upper_contour: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Optional independent upper XY contour; if omitted, derived via taper_deg",
    )
    sync_mode: WireSyncMode = "arc_length"
    sync_pairs: list[tuple[int, int]] = Field(
        default_factory=list,
        description="Optional explicit (lower_idx, upper_idx) synchronization pairs",
    )
    z_lower_mm: float = Field(default=0.0, ge=-500.0, le=499.0)
    z_upper_mm: float = Field(default=30.0, gt=-499.0, le=500.0)
    taper_deg: float = Field(default=3.0, ge=-30.0, le=30.0)
    max_taper_deg: float = Field(default=30.0, gt=1.0, le=45.0)
    u_limit_mm: float = Field(default=60.0, gt=1.0, le=300.0)
    v_limit_mm: float = Field(default=60.0, gt=1.0, le=300.0)
    wire_diameter_mm: float = Field(default=0.25, gt=0.03, le=0.5)
    spark_gap_mm: float = Field(default=0.015, ge=0.002, le=0.1)
    skim_passes: int = Field(default=2, ge=0, le=4)
    tab_width_mm: float = Field(default=1.2, ge=0.0, le=8.0)
    glue_tabs_count: int = Field(default=1, ge=0, le=8)
    stock_margin_mm: float = Field(default=12.0, gt=1.0, le=200.0)
    material_density_g_cm3: float = Field(default=7.85, gt=0.5, le=22.0)
    start_hole_xy: tuple[float, float] = (0.0, 0.0)
    cut_feed_mm_min: float = Field(default=3.2, gt=0.1, le=50.0)
    dialect: WireEdmDialect = "fanuc"

    @model_validator(mode="after")
    def _validate_edm_geometry(self) -> WireEdm4AxisSpec:
        if self.z_upper_mm - self.z_lower_mm < 0.5:
            raise ValueError(
                f"Workpiece thickness (z_upper_mm - z_lower_mm) must be >= 0.5 mm (got {self.z_upper_mm - self.z_lower_mm:.3f} mm)"
            )
        if not all(math.isfinite(v) for v in self.start_hole_xy):
            raise ValueError("start_hole_xy coordinates must be finite numbers")
        if len(self.lower_contour) > 2000:
            raise ValueError("lower_contour exceeds maximum vertex count (2000)")
        for x, y in self.lower_contour:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("lower_contour contains non-finite coordinates")
        if abs(_poly_signed_area_2d(self.lower_contour)) <= 1e-4:
            raise ValueError("lower_contour is degenerate (zero enclosed 2D area)")
        if self.upper_contour is not None:
            if len(self.upper_contour) < 3 or len(self.upper_contour) > 2000:
                raise ValueError("upper_contour must contain between 3 and 2000 vertices")
            for x, y in self.upper_contour:
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError("upper_contour contains non-finite coordinates")
            if abs(_poly_signed_area_2d(self.upper_contour)) <= 1e-4:
                raise ValueError("upper_contour is degenerate (zero enclosed 2D area)")
        return self


class WireEdmSyncedPoint(BaseModel):
    """Synchronized lower (X, Y) and upper (X_up, Y_up, U, V) wire guide position."""

    x: float
    y: float
    x_upper: float
    y_upper: float
    u: float
    v: float
    taper_deg: float


class WireEdmGlueTab(BaseModel):
    """Technological glue tab holding the cut slug until M00 stop."""

    index: int
    segment_start_idx: int
    segment_end_idx: int
    width_mm: float
    center_lower: tuple[float, float, float]
    center_upper: tuple[float, float, float]
    intact: bool = True


class WireEdmSlugInfo(BaseModel):
    """3D volumetric and retention analysis of the cut Wire EDM slug."""

    volume_mm3: float
    mass_g: float
    center_of_mass_mm: tuple[float, float, float]
    lower_area_mm2: float
    upper_area_mm2: float
    status: Literal["held_by_tabs", "slug_detached"]
    slug_detached: bool
    drop_vector_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    glue_tabs: list[WireEdmGlueTab] = Field(default_factory=list)


class WireEdm3DMesh(BaseModel):
    """Indexed triangle mesh payload (flat XYZ vertices + triangle indices) for 3D WebGL viewport."""

    vertices: list[float] = Field(default_factory=list)
    indices: list[int] = Field(default_factory=list)


class WireEdm3DSimulationResult(BaseModel):
    """Full 4-axis XYUV Wire EDM 3D ruled-surface cut & slug separation simulation."""

    valid: bool
    name: str
    dialect: WireEdmDialect
    z_lower_mm: float
    z_upper_mm: float
    workpiece_height_mm: float
    max_taper_deg: float
    taper_within_limit: bool
    max_abs_u_mm: float
    max_abs_v_mm: float
    u_limit_mm: float
    v_limit_mm: float
    uv_within_limits: bool
    uv_violations: list[str] = Field(default_factory=list)
    stock_box_mm: tuple[float, float, float, float, float, float]
    stock_volume_mm3: float
    remaining_workpiece_volume_mm3: float
    kerf_removed_volume_mm3: float
    ruled_surface_area_mm2: float
    slug: WireEdmSlugInfo
    ruled_cut_mesh: WireEdm3DMesh
    slug_mesh: WireEdm3DMesh
    workpiece_mesh: WireEdm3DMesh
    wire_guides: list[dict[str, float]] = Field(default_factory=list)


class WireEdm4AxisResult(BaseModel):
    """Complete 4-axis Wire EDM synchronized path, verification & NC program."""

    name: str
    dialect: WireEdmDialect
    is_4axis_uv: bool
    z_lower_mm: float
    z_upper_mm: float
    workpiece_height_mm: float
    sync_mode: WireSyncMode
    synced_point_count: int
    total_passes: int
    offsets_mm: list[float]
    max_achieved_taper_deg: float
    taper_within_limit: bool
    max_abs_u_mm: float = 0.0
    max_abs_v_mm: float = 0.0
    uv_within_limits: bool = True
    tab_inserted: bool
    tab_width_mm: float
    slug_status: Literal["held_by_tabs", "slug_detached"] = "held_by_tabs"
    slug_detached: bool = False
    slug_volume_mm3: float = 0.0
    slug_center_of_mass_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ruled_surface_area_mm2: float = 0.0
    estimated_cycle_time_sec: float
    verification_valid: bool
    verification_errors: list[str] = Field(default_factory=list)
    gcode: str
    synced_points: list[WireEdmSyncedPoint] = Field(default_factory=list)


def _close_poly(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not pts:
        return []
    out = [(float(p[0]), float(p[1])) for p in pts]
    if math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) > 1e-6:
        out.append(out[0])
    return out


def _poly_arc_lengths(closed: list[tuple[float, float]]) -> list[float]:
    s = [0.0]
    for i in range(1, len(closed)):
        d = math.hypot(closed[i][0] - closed[i - 1][0], closed[i][1] - closed[i - 1][1])
        s.append(s[-1] + d)
    return s


def _sample_poly_at_t(closed: list[tuple[float, float]], s_arr: list[float], t: float) -> tuple[float, float]:
    total = s_arr[-1] if s_arr else 0.0
    if total <= 1e-9:
        return closed[0]
    target = max(0.0, min(total, t * total))
    for i in range(1, len(s_arr)):
        if s_arr[i] >= target - 1e-12:
            seg = max(s_arr[i] - s_arr[i - 1], 1e-12)
            frac = max(0.0, min(1.0, (target - s_arr[i - 1]) / seg))
            x = closed[i - 1][0] + frac * (closed[i][0] - closed[i - 1][0])
            y = closed[i - 1][1] + frac * (closed[i][1] - closed[i - 1][1])
            return (x, y)
    return closed[-1]


def _offset_closed_poly(pts: list[tuple[float, float]], offset_mm: float) -> list[tuple[float, float]]:
    """Outward (positive) or inward (negative) miter offset for simple 2D polygon."""
    if abs(offset_mm) < 1e-9 or len(pts) < 3:
        return list(pts)
    n = len(pts)
    # Determine orientation (signed area > 0 => CCW)
    area2 = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    ccw = 1.0 if area2 >= 0.0 else -1.0
    out: list[tuple[float, float]] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_cur = pts[i]
        p_next = pts[(i + 1) % n]
        e1x, e1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
        e2x, e2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
        l1 = max(math.hypot(e1x, e1y), 1e-9)
        l2 = max(math.hypot(e2x, e2y), 1e-9)
        # Outward normals for CCW polygon are (ey, -ex)
        n1x, n1y = ccw * (e1y / l1), ccw * (-e1x / l1)
        n2x, n2y = ccw * (e2y / l2), ccw * (-e2x / l2)
        bx, by = n1x + n2x, n1y + n2y
        bl = math.hypot(bx, by)
        if bl < 1e-6:
            nx, ny = n1x, n1y
            scale = 1.0
        else:
            nx, ny = bx / bl, by / bl
            dot = max(0.35, nx * n1x + ny * n1y)
            scale = min(2.5, 1.0 / dot)
        out.append((p_cur[0] + offset_mm * scale * nx, p_cur[1] + offset_mm * scale * ny))
    return out


def _align_upper_to_lower(
    lower_open: list[tuple[float, float]],
    upper_open: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Align upper contour winding and start vertex to lower contour to prevent wire twisting."""
    if len(lower_open) < 3 or len(upper_open) < 3:
        return list(upper_open)

    def signed_area(pts: list[tuple[float, float]]) -> float:
        n = len(pts)
        return 0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))

    up = list(upper_open)
    if signed_area(lower_open) * signed_area(up) < 0.0:
        up.reverse()

    # Rotate upper start vertex to the vertex closest to lower_open[0]
    lx0, ly0 = lower_open[0]
    best_idx = min(range(len(up)), key=lambda i: math.hypot(up[i][0] - lx0, up[i][1] - ly0))
    return up[best_idx:] + up[:best_idx]


def _sync_upper_lower(
    lower_open: list[tuple[float, float]],
    upper_open: list[tuple[float, float]],
    height_mm: float,
    sync_mode: WireSyncMode,
    sync_pairs: list[tuple[int, int]],
) -> list[WireEdmSyncedPoint]:
    if sync_mode == "arc_length" or len(sync_pairs) < 2:
        upper_open = _align_upper_to_lower(lower_open, upper_open)
    low_c = _close_poly(lower_open)
    up_c = _close_poly(upper_open)
    s_low = _poly_arc_lengths(low_c)
    s_up = _poly_arc_lengths(up_c)

    pairs_xy: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if sync_mode == "vertex_pairs" and len(sync_pairs) >= 2:
        n_low = len(lower_open)
        n_up = len(upper_open)
        valid_pairs = [(i % n_low, j % n_up) for i, j in sync_pairs]
        # Interpolate smoothly between consecutive sync vertex anchors
        valid_pairs.append(valid_pairs[0])
        sub_per_span = 6
        for k in range(len(valid_pairs) - 1):
            i0, j0 = valid_pairs[k]
            i1, j1 = valid_pairs[k + 1]
            p_l0, p_l1 = lower_open[i0], lower_open[i1]
            p_u0, p_u1 = upper_open[j0], upper_open[j1]
            for m in range(sub_per_span):
                f = m / sub_per_span
                pl = (p_l0[0] + f * (p_l1[0] - p_l0[0]), p_l0[1] + f * (p_l1[1] - p_l0[1]))
                pu = (p_u0[0] + f * (p_u1[0] - p_u0[0]), p_u0[1] + f * (p_u1[1] - p_u0[1]))
                pairs_xy.append((pl, pu))
        pairs_xy.append((lower_open[valid_pairs[0][0]], upper_open[valid_pairs[0][1]]))
    else:
        # NEW-P0-08: Always include exact vertex arc-length parameters from BOTH lower and upper
        # original contours in the synchronized sampling grid so corners are NEVER chord-clipped
        # into the preserved part interior!
        n_samples = max(24, len(lower_open) * 4, len(upper_open) * 4)
        raw_ts: list[float] = [k / n_samples for k in range(n_samples + 1)]
        perim_low = s_low[-1] if s_low and s_low[-1] > 1e-9 else 1.0
        perim_up = s_up[-1] if s_up and s_up[-1] > 1e-9 else 1.0
        for sv in s_low:
            raw_ts.append(max(0.0, min(1.0, sv / perim_low)))
        for sv in s_up:
            raw_ts.append(max(0.0, min(1.0, sv / perim_up)))
        raw_ts.sort()
        t_grid: list[float] = []
        for tv in raw_ts:
            if not t_grid or tv - t_grid[-1] > 1e-7:
                t_grid.append(tv)
        if t_grid[-1] < 1.0 - 1e-7:
            t_grid.append(1.0)
        for t in t_grid:
            pl = _sample_poly_at_t(low_c, s_low, t)
            pu = _sample_poly_at_t(up_c, s_up, t)
            pairs_xy.append((pl, pu))

    synced: list[WireEdmSyncedPoint] = []
    for pl, pu in pairs_xy:
        u = pu[0] - pl[0]
        v = pu[1] - pl[1]
        taper = math.degrees(math.atan2(math.hypot(u, v), max(height_mm, 1e-6)))
        synced.append(
            WireEdmSyncedPoint(
                x=round(pl[0], 4),
                y=round(pl[1], 4),
                x_upper=round(pu[0], 4),
                y_upper=round(pu[1], 4),
                u=round(u, 4),
                v=round(v, 4),
                taper_deg=round(taper, 3),
            )
        )
    return synced


def _compute_glue_tab_intervals(
    synced: list[WireEdmSyncedPoint],
    glue_tabs_count: int,
    tab_width_mm: float,
) -> list[dict[str, Any]]:
    """Compute exact arc-length intervals along synced XYUV contour shared by both NC emission & 3D viz."""
    if tab_width_mm <= 0.05 or glue_tabs_count <= 0 or len(synced) < 3:
        return []
    cum_s: list[float] = [0.0]
    for i in range(1, len(synced)):
        ds = math.hypot(synced[i].x - synced[i - 1].x, synced[i].y - synced[i - 1].y)
        cum_s.append(cum_s[-1] + ds)
    perim = cum_s[-1]
    if perim < 0.2:
        return []

    def _sample_at(s_val: float) -> tuple[int, WireEdmSyncedPoint]:
        s_clamped = max(0.0, min(perim, s_val))
        for i in range(1, len(cum_s)):
            if cum_s[i] >= s_clamped - 1e-9 or i == len(cum_s) - 1:
                seg_l = cum_s[i] - cum_s[i - 1]
                t = ((s_clamped - cum_s[i - 1]) / seg_l) if seg_l > 1e-9 else 0.0
                t = max(0.0, min(1.0, t))
                a, b = synced[i - 1], synced[i]
                pt = WireEdmSyncedPoint(
                    x=round(a.x + t * (b.x - a.x), 4),
                    y=round(a.y + t * (b.y - a.y), 4),
                    x_upper=round(a.x_upper + t * (b.x_upper - a.x_upper), 4),
                    y_upper=round(a.y_upper + t * (b.y_upper - a.y_upper), 4),
                    u=round(a.u + t * (b.u - a.u), 4),
                    v=round(a.v + t * (b.v - a.v), 4),
                    taper_deg=round(a.taper_deg + t * (b.taper_deg - a.taper_deg), 3),
                )
                return i - 1, pt
        return len(synced) - 2, synced[-1]

    cnt = min(int(glue_tabs_count), max(1, int(perim / max(tab_width_mm * 1.5, 0.5))))
    eff_w = min(float(tab_width_mm), perim / (cnt * 2.0))
    intervals: list[dict[str, Any]] = []
    for ti in range(cnt):
        s_end = perim * ((ti + 1) / cnt)
        s_start = max(0.05 if ti == 0 else intervals[-1]["s_end"] + 0.05, s_end - eff_w)
        if s_end <= s_start + 1e-4:
            continue
        i_s, pt_s = _sample_at(s_start)
        i_e, pt_e = _sample_at(s_end)
        _, pt_m = _sample_at(0.5 * (s_start + s_end))
        intervals.append(
            {
                "index": len(intervals) + 1,
                "s_start": round(s_start, 4),
                "s_end": round(s_end, 4),
                "width_mm": round(s_end - s_start, 3),
                "seg_start_idx": i_s,
                "seg_end_idx": min(len(synced) - 1, max(i_s + 1, i_e)),
                "pt_start": pt_s,
                "pt_end": pt_e,
                "pt_mid": pt_m,
            }
        )
    return intervals


def _collect_arc_subpath(
    synced: list[WireEdmSyncedPoint],
    cum_s: list[float],
    s_from: float,
    s_to: float,
    pt_to: WireEdmSyncedPoint,
) -> list[WireEdmSyncedPoint]:
    pts: list[WireEdmSyncedPoint] = []
    for i, s_i in enumerate(cum_s):
        if s_from + 1e-5 < s_i < s_to - 1e-5:
            pts.append(synced[i])
    pts.append(pt_to)
    return pts


def _emit_wire_edm_gcode(
    spec: WireEdm4AxisSpec,
    synced: list[WireEdmSyncedPoint],
    offsets: list[float],
    has_tab: bool,
) -> str:
    """Emit dialect-specific 4-axis XYUV Wire EDM NC program."""
    dialect = spec.dialect
    sx, sy = spec.start_hole_xy
    lines: list[str] = []

    if dialect == "fanuc":
        lines.extend(
            [
                "%",
                f"O4042 (FANUC ROBOCUT 4X XYUV - {spec.name[:32]})",
                "G21 G90 G40 G50",
                f"G92 X{sx:.4f} Y{sy:.4f} U0.0000 V0.0000",
                f"(Z_LOWER={spec.z_lower_mm:.2f} Z_UPPER={spec.z_upper_mm:.2f} WIRE_D={spec.wire_diameter_mm:.3f})",
                "M60 (AUTO WIRE THREAD)",
            ]
        )
    elif dialect == "agiecharmilles":
        lines.extend(
            [
                "%",
                f"(AGIECHARMILLES 4X XYUV - {spec.name[:32]})",
                "G71 G90 G40",
                f"G92 X{sx:.4f} Y{sy:.4f} U0.0000 V0.0000",
                f"TEC,ZLOW={spec.z_lower_mm:.2f},ZUP={spec.z_upper_mm:.2f},WD={spec.wire_diameter_mm:.3f}",
                "M60 (AWT THREAD)",
            ]
        )
    elif dialect == "mitsubishi":
        lines.extend(
            [
                "%",
                f"L4042 (MITSUBISHI MV 4X XYUV - {spec.name[:32]})",
                "G21 G90 G40",
                f"G92 X{sx:.4f} Y{sy:.4f} U0.0000 V0.0000",
                "M20 (AWT THREAD)",
            ]
        )
    else:  # sodick
        lines.extend(
            [
                "%",
                f"(SODICK 4X XYUV - {spec.name[:32]})",
                "G54 G21 G90 G40",
                f"G92 X{sx:.4f} Y{sy:.4f} U0.0000 V0.0000",
                "T94 (SODICK AWT THREAD)",
            ]
        )

    if dialect in {"fanuc", "agiecharmilles"}:
        wire_cut_cmd = "M50 (WIRE CUT)"
        wire_thread_cmd = "M60 (AWT THREAD)"
    elif dialect == "mitsubishi":
        wire_cut_cmd = "M21 (WIRE CUT)"
        wire_thread_cmd = "M20 (AWT THREAD)"
    else:  # sodick
        wire_cut_cmd = "T95 (SODICK WIRE CUT)"
        wire_thread_cmd = "T94 (SODICK AWT THREAD)"

    # RE-P1-04 / NEW-P0-08: Precompute outward normal and strictly-outside checks against the
    # ORIGINAL preserved part contour (`spec.lower_contour`), NOT resampled `synced`, so G40 lead-out
    # ALWAYS moves strictly outside the preserved part (0.000 mm intrusion at corners & glue tabs).
    orig_pts = [(float(p[0]), float(p[1])) for p in spec.lower_contour]
    if len(orig_pts) >= 2 and math.hypot(orig_pts[0][0] - orig_pts[-1][0], orig_pts[0][1] - orig_pts[-1][1]) < 1e-6:
        poly_ring = orig_pts[:-1]
    else:
        poly_ring = orig_pts
    poly_area = _poly_signed_area_2d(poly_ring)
    ccw_sign = 1.0 if poly_area >= 0.0 else -1.0

    def _dist_to_poly_edges(px: float, py: float) -> float:
        best_d2 = float("inf")
        n_v = len(poly_ring)
        for i in range(n_v):
            ax, ay = poly_ring[i]
            bx, by = poly_ring[(i + 1) % n_v]
            ex, ey = bx - ax, by - ay
            elen2 = ex * ex + ey * ey
            if elen2 <= 1e-12:
                continue
            t = max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / elen2))
            qx, qy = ax + t * ex, ay + t * ey
            d2 = (px - qx) ** 2 + (py - qy) ** 2
            if d2 < best_d2:
                best_d2 = d2
        return math.sqrt(best_d2) if best_d2 < float("inf") else 0.0

    def _point_strictly_inside_poly(px: float, py: float, boundary_tol: float = 1e-6) -> bool:
        if _dist_to_poly_edges(px, py) <= boundary_tol:
            return False
        inside = False
        n_v = len(poly_ring)
        if n_v < 3:
            return False
        j = n_v - 1
        for i in range(n_v):
            xi, yi = poly_ring[i]
            xj, yj = poly_ring[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    def _local_lead_pt(pt: WireEdmSyncedPoint, lead_mm: float = 0.3) -> tuple[float, float]:
        """Short safe lead-in/lead-out point directed strictly outward from the ORIGINAL preserved contour."""
        n_v = len(poly_ring)
        if n_v < 3:
            return (pt.x, pt.y)
        # Collect all edges within 1e-3 mm (handles corners where two edges meet via exterior bisector!)
        edge_normals: list[tuple[float, float, float]] = []
        best_d2 = float("inf")
        for i in range(n_v):
            ax, ay = poly_ring[i]
            bx, by = poly_ring[(i + 1) % n_v]
            ex, ey = bx - ax, by - ay
            elen2 = ex * ex + ey * ey
            if elen2 <= 1e-12:
                continue
            t = max(0.0, min(1.0, ((pt.x - ax) * ex + (pt.y - ay) * ey) / elen2))
            qx, qy = ax + t * ex, ay + t * ey
            d2 = (pt.x - qx) ** 2 + (pt.y - qy) ** 2
            elen = math.sqrt(elen2)
            tx, ty = ex / elen, ey / elen
            # CCW polygon exterior is to the RIGHT (ty, -tx); CW exterior is to the LEFT (-ty, tx)
            edge_normals.append((d2, ccw_sign * ty, -ccw_sign * tx))
            if d2 < best_d2:
                best_d2 = d2
        near_ns = [(nx, ny) for d2, nx, ny in edge_normals if d2 <= best_d2 + 1e-4]
        sx_n = sum(n[0] for n in near_ns)
        sy_n = sum(n[1] for n in near_ns)
        sn_len = math.hypot(sx_n, sy_n)
        if sn_len > 1e-9:
            best_n = (sx_n / sn_len, sy_n / sn_len)
        else:
            best_n = (edge_normals[0][1], edge_normals[0][2]) if edge_normals else (1.0, 0.0)

        def _segment_strictly_outside(tx_e: float, ty_e: float) -> bool:
            # Verify start, quarter, mid, three-quarter, and end points against ORIGINAL preserved polygon
            if _point_strictly_inside_poly(pt.x, pt.y, boundary_tol=1e-4):
                return False
            for frac in (0.05, 0.25, 0.5, 0.75, 1.0):
                mx = pt.x + frac * (tx_e - pt.x)
                my = pt.y + frac * (ty_e - pt.y)
                if _point_strictly_inside_poly(mx, my, boundary_tol=1e-7):
                    return False
            # Also confirm end point actually moved strictly outside the boundary (not sliding along an edge inward)
            return (not _point_strictly_inside_poly(tx_e, ty_e, boundary_tol=1e-9)) and (
                _dist_to_poly_edges(tx_e, ty_e) >= min(0.05, lead_mm * 0.2)
            )

        nx_o, ny_o = best_n
        cx_out, cy_out = pt.x + nx_o * lead_mm, pt.y + ny_o * lead_mm
        if _segment_strictly_outside(cx_out, cy_out):
            return (cx_out, cy_out)
        # Fallback for concave corners / narrow slots: probe shorter steps and 32 exterior angles
        base_ang = math.atan2(ny_o, nx_o)
        for step_scale in (1.0, 0.5, 0.25):
            eff_lead = lead_mm * step_scale
            for k in range(0, 17):
                for sgn in ((1.0,) if k == 0 else (1.0, -1.0)):
                    ang = base_ang + sgn * k * (math.pi / 16.0)
                    tx_o, ty_o = pt.x + math.cos(ang) * eff_lead, pt.y + math.sin(ang) * eff_lead
                    if _segment_strictly_outside(tx_o, ty_o):
                        return (tx_o, ty_o)
        return (pt.x, pt.y)

    # Emit rough + skim passes with exact arc-length glue-tab intervals (P1-16 / RE-P1-04)
    cum_s: list[float] = [0.0]
    for i in range(1, len(synced)):
        cum_s.append(cum_s[-1] + math.hypot(synced[i].x - synced[i - 1].x, synced[i].y - synced[i - 1].y))
    tab_intervals = _compute_glue_tab_intervals(synced, spec.glue_tabs_count, spec.tab_width_mm) if has_tab else []
    wire_threaded = True

    for p_idx, off_mm in enumerate(offsets, start=1):
        is_rough = p_idx == 1
        pass_lbl = "ROUGH" if is_rough else f"SKIM {p_idx - 1}"
        if dialect == "fanuc":
            lines.append(f"(--- PASS {p_idx}: {pass_lbl} OFFSET={off_mm:.4f} ---)")
            lines.append(f"G10 L12 P{p_idx:02d} R{off_mm:.4f}")
            comp_on = f"G41 D{p_idx:02d}"
        elif dialect == "agiecharmilles":
            lines.append(f"(--- PASS {p_idx}: {pass_lbl} OFFSET={off_mm:.4f} ---)")
            lines.append(f"C00{p_idx} (GENERATOR REGIME)")
            comp_on = f"G41 D0{p_idx}"
        elif dialect == "mitsubishi":
            lines.append(f"(--- PASS {p_idx}: {pass_lbl} OFFSET={off_mm:.4f} ---)")
            lines.append(f"E101{p_idx} H00{p_idx} (MITSUBISHI E-PACK)")
            comp_on = f"G41 H00{p_idx}"
        else:  # sodick
            lines.append(f"(--- PASS {p_idx}: {pass_lbl} OFFSET={off_mm:.4f} ---)")
            lines.append(f"C00{p_idx - 1} H00{p_idx} (SODICK CONDITION)")
            comp_on = f"G41 H00{p_idx}"

        first = synced[0]
        if not wire_threaded:
            lines.append(f"G00 X{sx:.4f} Y{sy:.4f} U0.0000 V0.0000")
            lines.append(wire_thread_cmd)
            wire_threaded = True

        if is_rough and tab_intervals:
            s_cur = 0.0
            lines.append(f"G01 {comp_on} X{first.x:.4f} Y{first.y:.4f} U{first.u:.4f} V{first.v:.4f}")
            for t_iv in tab_intervals:
                seg_pts = _collect_arc_subpath(synced, cum_s, s_cur, t_iv["s_start"], t_iv["pt_start"])
                for pt in seg_pts:
                    lines.append(f"G01 X{pt.x:.4f} Y{pt.y:.4f} U{pt.u:.4f} V{pt.v:.4f}")
                pt_hold = t_iv["pt_start"]
                lo_x, lo_y = _local_lead_pt(pt_hold)
                lines.append(
                    f"(HOLD GLUE TAB {t_iv['index']} W={t_iv['width_mm']:.2f} MM S={t_iv['s_start']:.2f}..{t_iv['s_end']:.2f})"
                )
                lines.append(f"G01 G40 X{lo_x:.4f} Y{lo_y:.4f} U{pt_hold.u:.4f} V{pt_hold.v:.4f}")
                lines.append(wire_cut_cmd)
                wire_threaded = False
                if t_iv["s_end"] < cum_s[-1] - 1e-4:
                    nxt_pt = t_iv["pt_end"]
                    nlo_x, nlo_y = _local_lead_pt(nxt_pt)
                    lines.append(f"G00 X{nlo_x:.4f} Y{nlo_y:.4f} U0.0000 V0.0000")
                    lines.append(wire_thread_cmd)
                    wire_threaded = True
                    lines.append(f"G01 {comp_on} X{nxt_pt.x:.4f} Y{nxt_pt.y:.4f} U{nxt_pt.u:.4f} V{nxt_pt.v:.4f}")
                s_cur = t_iv["s_end"]
            if s_cur < cum_s[-1] - 1e-4:
                if not wire_threaded:
                    tail_start = tab_intervals[-1]["pt_end"]
                    tlo_x, tlo_y = _local_lead_pt(tail_start)
                    lines.append(f"G00 X{tlo_x:.4f} Y{tlo_y:.4f} U0.0000 V0.0000")
                    lines.append(wire_thread_cmd)
                    wire_threaded = True
                    lines.append(
                        f"G01 {comp_on} X{tail_start.x:.4f} Y{tail_start.y:.4f} U{tail_start.u:.4f} V{tail_start.v:.4f}"
                    )
                tail_pts = _collect_arc_subpath(synced, cum_s, s_cur, cum_s[-1], synced[-1])
                for pt in tail_pts:
                    lines.append(f"G01 X{pt.x:.4f} Y{pt.y:.4f} U{pt.u:.4f} V{pt.v:.4f}")
                end_lo_x, end_lo_y = _local_lead_pt(synced[-1])
                lines.append(f"G01 G40 X{end_lo_x:.4f} Y{end_lo_y:.4f} U{synced[-1].u:.4f} V{synced[-1].v:.4f}")
                lines.append(wire_cut_cmd)
                wire_threaded = False
            lines.append(f"(SLUG RETENTION TAB {spec.tab_width_mm:.2f} MM x {len(tab_intervals)})")
            lines.append("M00 (STOP: SECURE SLUG BEFORE TAB CUTOFF)")
            for t_iv in tab_intervals:
                ps = t_iv["pt_start"]
                pe = t_iv["pt_end"]
                ps_lo_x, ps_lo_y = _local_lead_pt(ps)
                pe_lo_x, pe_lo_y = _local_lead_pt(pe)
                lines.append(f"G00 X{ps_lo_x:.4f} Y{ps_lo_y:.4f} U0.0000 V0.0000")
                lines.append(wire_thread_cmd)
                wire_threaded = True
                lines.append(f"G01 {comp_on} X{ps.x:.4f} Y{ps.y:.4f} U{ps.u:.4f} V{ps.v:.4f}")
                tab_pts = _collect_arc_subpath(synced, cum_s, t_iv["s_start"], t_iv["s_end"], pe)
                for pt in tab_pts:
                    lines.append(f"G01 X{pt.x:.4f} Y{pt.y:.4f} U{pt.u:.4f} V{pt.v:.4f}")
                lines.append(f"G01 G40 X{pe_lo_x:.4f} Y{pe_lo_y:.4f} U{pe.u:.4f} V{pe.v:.4f}")
                lines.append(wire_cut_cmd)
                wire_threaded = False
        else:
            lines.append(f"G01 {comp_on} X{first.x:.4f} Y{first.y:.4f} U{first.u:.4f} V{first.v:.4f}")
            for pt in synced[1:]:
                lines.append(f"G01 X{pt.x:.4f} Y{pt.y:.4f} U{pt.u:.4f} V{pt.v:.4f}")
            skim_lo_x, skim_lo_y = _local_lead_pt(synced[-1])
            lines.append(f"G01 G40 X{skim_lo_x:.4f} Y{skim_lo_y:.4f} U{synced[-1].u:.4f} V{synced[-1].v:.4f}")
            lines.append(wire_cut_cmd)
            wire_threaded = False

    # Wire cut & program end
    if wire_threaded:
        lines.append(wire_cut_cmd)
    lines.extend(["M02", "%"])
    return "\n".join(lines) + "\n"


def generate_wire_edm_4axis(spec: WireEdm4AxisSpec) -> WireEdm4AxisResult:
    """Generate synchronized 4-axis XYUV Wire EDM toolpath & verified controller G-code."""
    height_mm = float(spec.z_upper_mm - spec.z_lower_mm)
    lower_open = [(float(p[0]), float(p[1])) for p in spec.lower_contour]

    if spec.upper_contour and len(spec.upper_contour) >= 3:
        upper_open = [(float(p[0]), float(p[1])) for p in spec.upper_contour]
    else:
        # Derive upper contour via constant taper angle over workpiece height
        shift_mm = height_mm * math.tan(math.radians(spec.taper_deg))
        upper_open = _offset_closed_poly(lower_open, shift_mm)
        n_lo = len(lower_open)
        edge_reversed = any(
            (upper_open[(i + 1) % n_lo][0] - upper_open[i][0]) * (lower_open[(i + 1) % n_lo][0] - lower_open[i][0])
            + (upper_open[(i + 1) % n_lo][1] - upper_open[i][1]) * (lower_open[(i + 1) % n_lo][1] - lower_open[i][1])
            <= 1e-6
            for i in range(n_lo)
        )
        if edge_reversed or _poly_signed_area_2d(lower_open) * _poly_signed_area_2d(upper_open) <= 1e-4:
            raise ValueError(
                f"Negative taper_deg ({spec.taper_deg} deg) over height {height_mm:.2f} mm collapses/inverts upper contour"
            )

    synced = _sync_upper_lower(
        lower_open,
        upper_open,
        height_mm=height_mm,
        sync_mode=spec.sync_mode,
        sync_pairs=spec.sync_pairs,
    )

    max_taper = max((p.taper_deg for p in synced), default=0.0)
    taper_ok = max_taper <= spec.max_taper_deg + 1e-6
    max_abs_u = max((abs(p.u) for p in synced), default=0.0)
    max_abs_v = max((abs(p.v) for p in synced), default=0.0)
    uv_ok = (max_abs_u <= spec.u_limit_mm + 1e-6) and (max_abs_v <= spec.v_limit_mm + 1e-6)
    is_4axis_uv = any(abs(p.u) > 1e-4 or abs(p.v) > 1e-4 for p in synced)

    # Offsets per pass (rough + skim passes)
    base_off = spec.wire_diameter_mm * 0.5 + spec.spark_gap_mm
    skim_allowances = [0.06, 0.025, 0.010, 0.004]
    offsets: list[float] = []
    total_passes = 1 + spec.skim_passes
    for p_i in range(total_passes):
        rem_skims = total_passes - 1 - p_i
        extra = sum(skim_allowances[:rem_skims]) if rem_skims > 0 else 0.0
        offsets.append(round(base_off + extra, 4))

    has_tab = spec.tab_width_mm > 0.05 and spec.glue_tabs_count > 0
    gcode = _emit_wire_edm_gcode(spec, synced, offsets, has_tab=has_tab)

    # Lightweight 3D ruled-surface & slug mass-properties summary
    ruled_area, slug_vol, slug_com, _low_area, _up_area = _compute_ruled_and_slug_props(
        synced,
        z_lower=spec.z_lower_mm,
        z_upper=spec.z_upper_mm,
    )
    slug_detached = not has_tab
    slug_status: Literal["held_by_tabs", "slug_detached"] = "slug_detached" if slug_detached else "held_by_tabs"

    # Perimeter & cutting time estimate
    perim = 0.0
    for i in range(1, len(synced)):
        perim += math.hypot(synced[i].x - synced[i - 1].x, synced[i].y - synced[i - 1].y)
    # Skim passes cut faster than rough pass
    time_min = (perim / max(spec.cut_feed_mm_min, 0.1)) * (1.0 + 0.55 * spec.skim_passes)
    cycle_sec = round(time_min * 60.0 + 18.0, 2)

    errors: list[str] = []
    if not taper_ok:
        errors.append(
            f"Max taper {max_taper:.2f} deg exceeds machine wire-guide limit {spec.max_taper_deg:.2f} deg"
        )
    if max_abs_u > spec.u_limit_mm + 1e-6:
        errors.append(
            f"Max |U|={max_abs_u:.3f} mm exceeds machine U-axis limit ±{spec.u_limit_mm:.2f} mm"
        )
    if max_abs_v > spec.v_limit_mm + 1e-6:
        errors.append(
            f"Max |V|={max_abs_v:.3f} mm exceeds machine V-axis limit ±{spec.v_limit_mm:.2f} mm"
        )
    if "G41" not in gcode or "G40" not in gcode:
        errors.append("Unbalanced wire radius compensation G41/G40")
    if has_tab and "M00" not in gcode:
        errors.append("Missing M00 slug-retention stop for tab")

    return WireEdm4AxisResult(
        name=spec.name,
        dialect=spec.dialect,
        is_4axis_uv=is_4axis_uv,
        z_lower_mm=spec.z_lower_mm,
        z_upper_mm=spec.z_upper_mm,
        workpiece_height_mm=round(height_mm, 3),
        sync_mode=spec.sync_mode,
        synced_point_count=len(synced),
        total_passes=total_passes,
        offsets_mm=offsets,
        max_achieved_taper_deg=round(max_taper, 3),
        taper_within_limit=taper_ok,
        max_abs_u_mm=round(max_abs_u, 4),
        max_abs_v_mm=round(max_abs_v, 4),
        uv_within_limits=uv_ok,
        tab_inserted=has_tab,
        tab_width_mm=spec.tab_width_mm if has_tab else 0.0,
        slug_status=slug_status,
        slug_detached=slug_detached,
        slug_volume_mm3=round(slug_vol, 2),
        slug_center_of_mass_mm=slug_com,
        ruled_surface_area_mm2=round(ruled_area, 2),
        estimated_cycle_time_sec=cycle_sec,
        verification_valid=len(errors) == 0,
        verification_errors=errors,
        gcode=gcode,
        synced_points=synced,
    )


# ---------------------------------------------------------------------------
# 3D Ruled-Surface Wire EDM Cut & Slug Separation Geometry Engine
# ---------------------------------------------------------------------------
def _signed_area_2d(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))


def _point_in_tri_2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    def _cross(o: tuple[float, float], u: tuple[float, float], v: tuple[float, float]) -> float:
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    c1 = _cross(a, b, p)
    c2 = _cross(b, c, p)
    c3 = _cross(c, a, p)
    return (c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9) or (c1 <= 1e-9 and c2 <= 1e-9 and c3 <= 1e-9)


def _ear_clip_triangulate_2d(poly: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple 2D CCW polygon; returns CCW triangle index triples."""
    n = len(poly)
    if n < 3:
        return []
    # Ensure indices traverse CCW
    indices = list(range(n))
    if _signed_area_2d(poly) < 0.0:
        indices.reverse()

    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_iters = n * n + 16
    while len(indices) > 3 and guard < max_iters:
        guard += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]
            a, b, c = poly[i_prev], poly[i_curr], poly[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-9:
                continue
            inside = False
            for j in range(m):
                idx_j = indices[j]
                if idx_j in (i_prev, i_curr, i_next):
                    continue
                if _point_in_tri_2d(poly[idx_j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((i_prev, i_curr, i_next))
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Degenerate/collinear fallback: clip best convex/non-negative corner
            best_i = 0
            best_cross = -1e18
            for i in range(m):
                a = poly[indices[(i - 1) % m]]
                b = poly[indices[i]]
                c = poly[indices[(i + 1) % m]]
                cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                if cr > best_cross:
                    best_cross = cr
                    best_i = i
            tris.append((indices[(best_i - 1) % m], indices[best_i], indices[(best_i + 1) % m]))
            indices.pop(best_i)
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris


def _triangulate_box_with_hole(
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    hole_ccw: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Bridge-cut triangulation of axis-aligned rectangle [bx0,bx1]x[by0,by1] minus a simple interior hole."""
    # Hole must be CW opposite to outer CCW rectangle
    hole_cw = list(reversed(hole_ccw)) if _signed_area_2d(hole_ccw) > 0.0 else list(hole_ccw)
    # Find rightmost vertex of hole -> guaranteed visible horizontally to right edge x = bx1
    rm_idx = max(range(len(hole_cw)), key=lambda i: (hole_cw[i][0], -abs(hole_cw[i][1] - 0.5 * (by0 + by1))))
    rm_pt = hole_cw[rm_idx]
    bridge_y = max(by0 + 1e-3, min(by1 - 1e-3, rm_pt[1]))
    # Outer rectangle CCW with split point on right edge:
    # (bx0,by0) -> (bx1,by0) -> bridge_outer -> hole_cw starting at rm_idx -> rm_pt -> bridge_outer_dup -> (bx1,by1) -> (bx0,by1)
    hole_rot = hole_cw[rm_idx:] + hole_cw[:rm_idx]
    eps_y = 1e-4
    b_lo = (bx1, max(by0 + 1e-4, bridge_y - eps_y))
    b_hi = (bx1, min(by1 - 1e-4, bridge_y + eps_y))
    rm_hi = (rm_pt[0], rm_pt[1] + eps_y * 0.5)
    merged: list[tuple[float, float]] = [
        (bx0, by0),
        (bx1, by0),
        b_lo,
        *hole_rot,
        rm_hi,
        b_hi,
        (bx1, by1),
        (bx0, by1),
    ]
    tris = _ear_clip_triangulate_2d(merged)
    return merged, tris


def _extract_open_rings(synced: list[WireEdmSyncedPoint]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Extract deduplicated open lower and upper 2D rings oriented CCW."""
    low: list[tuple[float, float]] = []
    up: list[tuple[float, float]] = []
    for p in synced:
        pl = (p.x, p.y)
        pu = (p.x_upper, p.y_upper)
        if low and math.hypot(pl[0] - low[-1][0], pl[1] - low[-1][1]) < 1e-5 and math.hypot(pu[0] - up[-1][0], pu[1] - up[-1][1]) < 1e-5:
            continue
        low.append(pl)
        up.append(pu)
    if len(low) >= 2 and math.hypot(low[0][0] - low[-1][0], low[0][1] - low[-1][1]) < 1e-4:
        low.pop()
        up.pop()
    if len(low) >= 3 and _signed_area_2d(low) < 0.0:
        low.reverse()
        up.reverse()
    return low, up


def _tri_area_3d(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    return 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)


def _mesh_volume_and_com(verts: list[float], indices: list[int]) -> tuple[float, tuple[float, float, float]]:
    """Compute exact signed volume (mm^3) and 3D center of mass (mm) of a closed oriented triangle mesh."""
    n_v = len(verts) // 3
    if n_v < 4 or len(indices) < 12:
        return 0.0, (0.0, 0.0, 0.0)
    rx = sum(verts[3 * i] for i in range(n_v)) / n_v
    ry = sum(verts[3 * i + 1] for i in range(n_v)) / n_v
    rz = sum(verts[3 * i + 2] for i in range(n_v)) / n_v

    vol_sum = 0.0
    cx_sum = cy_sum = cz_sum = 0.0
    for k in range(0, len(indices) - 2, 3):
        i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
        ax, ay, az = verts[3 * i0] - rx, verts[3 * i0 + 1] - ry, verts[3 * i0 + 2] - rz
        bx, by, bz = verts[3 * i1] - rx, verts[3 * i1 + 1] - ry, verts[3 * i1 + 2] - rz
        cx, cy, cz = verts[3 * i2] - rx, verts[3 * i2 + 1] - ry, verts[3 * i2 + 2] - rz
        # Cross(b, c)
        px = by * cz - bz * cy
        py = bz * cx - bx * cz
        pz = bx * cy - by * cx
        v6 = ax * px + ay * py + az * pz
        vol_sum += v6
        cx_sum += v6 * (ax + bx + cx)
        cy_sum += v6 * (ay + by + cy)
        cz_sum += v6 * (az + bz + cz)

    vol = abs(vol_sum) / 6.0
    if abs(vol_sum) < 1e-9:
        return 0.0, (round(rx, 3), round(ry, 3), round(rz, 3))
    com_x = rx + (cx_sum / (4.0 * vol_sum))
    com_y = ry + (cy_sum / (4.0 * vol_sum))
    com_z = rz + (cz_sum / (4.0 * vol_sum))
    return vol, (round(com_x, 3), round(com_y, 3), round(com_z, 3))


def _build_ruled_and_slug_meshes(
    low_ring: list[tuple[float, float]],
    up_ring: list[tuple[float, float]],
    z_lower: float,
    z_upper: float,
) -> tuple[WireEdm3DMesh, WireEdm3DMesh, float]:
    """Build exact 4-axis ruled cut surface mesh and closed 3D slug solid mesh."""
    n = len(low_ring)
    if n < 3 or len(up_ring) != n:
        empty = WireEdm3DMesh()
        return empty, empty, 0.0

    verts: list[float] = []
    for x, y in low_ring:
        verts.extend([round(x, 4), round(y, 4), round(z_lower, 4)])
    for x, y in up_ring:
        verts.extend([round(x, 4), round(y, 4), round(z_upper, 4)])

    ruled_indices: list[int] = []
    ruled_area = 0.0
    for i in range(n):
        j = (i + 1) % n
        l0, l1 = i, j
        u0, u1 = n + i, n + j
        ruled_indices.extend([l0, l1, u1, l0, u1, u0])
        p_l0 = (low_ring[i][0], low_ring[i][1], z_lower)
        p_l1 = (low_ring[j][0], low_ring[j][1], z_lower)
        p_u0 = (up_ring[i][0], up_ring[i][1], z_upper)
        p_u1 = (up_ring[j][0], up_ring[j][1], z_upper)
        ruled_area += _tri_area_3d(p_l0, p_l1, p_u1) + _tri_area_3d(p_l0, p_u1, p_u0)

    slug_indices = list(ruled_indices)
    # Bottom cap (outward normal -Z -> reversed winding)
    for a, b, c in _ear_clip_triangulate_2d(low_ring):
        slug_indices.extend([a, c, b])
    # Top cap (outward normal +Z -> CCW winding)
    for a, b, c in _ear_clip_triangulate_2d(up_ring):
        slug_indices.extend([n + a, n + b, n + c])

    return (
        WireEdm3DMesh(vertices=verts, indices=ruled_indices),
        WireEdm3DMesh(vertices=verts, indices=slug_indices),
        ruled_area,
    )


def _compute_ruled_and_slug_props(
    synced: list[WireEdmSyncedPoint],
    *,
    z_lower: float,
    z_upper: float,
) -> tuple[float, float, tuple[float, float, float], float, float]:
    low_ring, up_ring = _extract_open_rings(synced)
    if len(low_ring) < 3:
        return 0.0, 0.0, (0.0, 0.0, 0.5 * (z_lower + z_upper)), 0.0, 0.0
    _ruled_mesh, slug_mesh, ruled_area = _build_ruled_and_slug_meshes(low_ring, up_ring, z_lower, z_upper)
    vol, com = _mesh_volume_and_com(slug_mesh.vertices, slug_mesh.indices)
    low_area = abs(_signed_area_2d(low_ring))
    up_area = abs(_signed_area_2d(up_ring))
    return ruled_area, vol, com, low_area, up_area


def _build_workpiece_cut_mesh(
    bx0: float,
    bx1: float,
    by0: float,
    by1: float,
    z_lower: float,
    z_upper: float,
    low_ring: list[tuple[float, float]],
    up_ring: list[tuple[float, float]],
) -> WireEdm3DMesh:
    """Build 3D solid mesh of the workpiece block with an actual 4-axis ruled through-cutout."""
    verts: list[float] = []
    indices: list[int] = []

    def _add_v(x: float, y: float, z: float) -> int:
        idx = len(verts) // 3
        verts.extend([round(x, 4), round(y, 4), round(z, 4)])
        return idx

    # 1. Outer 4 side walls of the rectangular stock block (outward normals)
    b00 = _add_v(bx0, by0, z_lower)
    b10 = _add_v(bx1, by0, z_lower)
    b11 = _add_v(bx1, by1, z_lower)
    b01 = _add_v(bx0, by1, z_lower)
    t00 = _add_v(bx0, by0, z_upper)
    t10 = _add_v(bx1, by0, z_upper)
    t11 = _add_v(bx1, by1, z_upper)
    t01 = _add_v(bx0, by1, z_upper)
    indices.extend(
        [
            b00, b10, t10, b00, t10, t00,  # -Y wall
            b10, b11, t11, b10, t11, t10,  # +X wall
            b11, b01, t01, b11, t01, t11,  # +Y wall
            b01, b00, t00, b01, t00, t01,  # -X wall
        ]
    )

    # 2. Inner ruled cavity wall (normals pointing inward into the cutout -> reversed from slug wall)
    n = len(low_ring)
    if n >= 3 and len(up_ring) == n:
        low_base = len(verts) // 3
        for x, y in low_ring:
            _add_v(x, y, z_lower)
        up_base = len(verts) // 3
        for x, y in up_ring:
            _add_v(x, y, z_upper)
        for i in range(n):
            j = (i + 1) % n
            l0, l1 = low_base + i, low_base + j
            u0, u1 = up_base + i, up_base + j
            indices.extend([l0, u1, l1, l0, u0, u1])

        # 3. Bottom face with lower cutout (outward normal -Z)
        bot_pts, bot_tris = _triangulate_box_with_hole(bx0, bx1, by0, by1, low_ring)
        bot_base = len(verts) // 3
        for px, py in bot_pts:
            _add_v(px, py, z_lower)
        for a, b, c in bot_tris:
            indices.extend([bot_base + a, bot_base + c, bot_base + b])

        # 4. Top face with upper cutout (outward normal +Z)
        top_pts, top_tris = _triangulate_box_with_hole(bx0, bx1, by0, by1, up_ring)
        top_base = len(verts) // 3
        for px, py in top_pts:
            _add_v(px, py, z_upper)
        for a, b, c in top_tris:
            indices.extend([top_base + a, top_base + b, top_base + c])

    return WireEdm3DMesh(vertices=verts, indices=indices)


def simulate_wire_edm_3d(
    spec: WireEdm4AxisSpec,
    *,
    cut_tabs: bool = False,
) -> WireEdm3DSimulationResult:
    """Run full 4-axis XYUV Wire EDM 3D simulation: ruled surface cut, workpiece split & slug drop."""
    res = generate_wire_edm_4axis(spec)
    synced = res.synced_points
    low_ring, up_ring = _extract_open_rings(synced)
    height_mm = res.workpiece_height_mm

    ruled_mesh, slug_mesh, ruled_area = _build_ruled_and_slug_meshes(
        low_ring, up_ring, spec.z_lower_mm, spec.z_upper_mm
    )
    slug_vol, slug_com = _mesh_volume_and_com(slug_mesh.vertices, slug_mesh.indices)
    low_area = abs(_signed_area_2d(low_ring))
    up_area = abs(_signed_area_2d(up_ring))

    all_x = [p[0] for p in low_ring] + [p[0] for p in up_ring]
    all_y = [p[1] for p in low_ring] + [p[1] for p in up_ring]
    margin = spec.stock_margin_mm
    bx0 = round(min(all_x) - margin, 3) if all_x else -30.0
    bx1 = round(max(all_x) + margin, 3) if all_x else 30.0
    by0 = round(min(all_y) - margin, 3) if all_y else -30.0
    by1 = round(max(all_y) + margin, 3) if all_y else 30.0

    workpiece_mesh = _build_workpiece_cut_mesh(
        bx0, bx1, by0, by1, spec.z_lower_mm, spec.z_upper_mm, low_ring, up_ring
    )

    stock_vol = (bx1 - bx0) * (by1 - by0) * height_mm
    kerf_width = spec.wire_diameter_mm + 2.0 * spec.spark_gap_mm
    kerf_vol = ruled_area * kerf_width
    rem_vol = max(0.0, stock_vol - slug_vol - kerf_vol)

    # Glue tabs placement using the exact same arc-length intervals as NC emission (P1-16)
    tabs: list[WireEdmGlueTab] = []
    tab_intervals = _compute_glue_tab_intervals(synced, spec.glue_tabs_count, spec.tab_width_mm)
    for t_iv in tab_intervals:
        pm = t_iv["pt_mid"]
        tabs.append(
            WireEdmGlueTab(
                index=t_iv["index"],
                segment_start_idx=t_iv["seg_start_idx"],
                segment_end_idx=t_iv["seg_end_idx"],
                width_mm=t_iv["width_mm"],
                center_lower=(round(pm.x, 3), round(pm.y, 3), round(spec.z_lower_mm, 3)),
                center_upper=(round(pm.x_upper, 3), round(pm.y_upper, 3), round(spec.z_upper_mm, 3)),
                intact=not cut_tabs,
            )
        )

    any_intact = any(t.intact for t in tabs)
    slug_detached = not any_intact
    slug_status: Literal["held_by_tabs", "slug_detached"] = "slug_detached" if slug_detached else "held_by_tabs"
    drop_vec = (0.0, 0.0, round(-max(8.0, height_mm * 0.45), 2)) if slug_detached else (0.0, 0.0, 0.0)
    slug_mass_g = (slug_vol / 1000.0) * spec.material_density_g_cm3

    uv_violations: list[str] = []
    if res.max_abs_u_mm > spec.u_limit_mm + 1e-6:
        uv_violations.append(
            f"U-axis excursion {res.max_abs_u_mm:.3f} mm exceeds limit ±{spec.u_limit_mm:.2f} mm"
        )
    if res.max_abs_v_mm > spec.v_limit_mm + 1e-6:
        uv_violations.append(
            f"V-axis excursion {res.max_abs_v_mm:.3f} mm exceeds limit ±{spec.v_limit_mm:.2f} mm"
        )

    wire_guides = [
        {
            "index": float(i),
            "x": pt.x,
            "y": pt.y,
            "z_lower": spec.z_lower_mm,
            "x_upper": pt.x_upper,
            "y_upper": pt.y_upper,
            "z_upper": spec.z_upper_mm,
            "u": pt.u,
            "v": pt.v,
            "taper_deg": pt.taper_deg,
        }
        for i, pt in enumerate(synced)
    ]

    return WireEdm3DSimulationResult(
        valid=res.taper_within_limit and len(uv_violations) == 0,
        name=spec.name,
        dialect=spec.dialect,
        z_lower_mm=spec.z_lower_mm,
        z_upper_mm=spec.z_upper_mm,
        workpiece_height_mm=round(height_mm, 3),
        max_taper_deg=res.max_achieved_taper_deg,
        taper_within_limit=res.taper_within_limit,
        max_abs_u_mm=res.max_abs_u_mm,
        max_abs_v_mm=res.max_abs_v_mm,
        u_limit_mm=spec.u_limit_mm,
        v_limit_mm=spec.v_limit_mm,
        uv_within_limits=len(uv_violations) == 0,
        uv_violations=uv_violations,
        stock_box_mm=(bx0, bx1, by0, by1, spec.z_lower_mm, spec.z_upper_mm),
        stock_volume_mm3=round(stock_vol, 2),
        remaining_workpiece_volume_mm3=round(rem_vol, 2),
        kerf_removed_volume_mm3=round(kerf_vol, 2),
        ruled_surface_area_mm2=round(ruled_area, 2),
        slug=WireEdmSlugInfo(
            volume_mm3=round(slug_vol, 2),
            mass_g=round(slug_mass_g, 2),
            center_of_mass_mm=slug_com,
            lower_area_mm2=round(low_area, 2),
            upper_area_mm2=round(up_area, 2),
            status=slug_status,
            slug_detached=slug_detached,
            drop_vector_mm=drop_vec,
            glue_tabs=tabs,
        ),
        ruled_cut_mesh=ruled_mesh,
        slug_mesh=slug_mesh,
        workpiece_mesh=workpiece_mesh,
        wire_guides=wire_guides,
    )


__all__ = [
    "WireEdm3DMesh",
    "WireEdm3DSimulationResult",
    "WireEdm4AxisResult",
    "WireEdm4AxisSpec",
    "WireEdmDialect",
    "WireEdmGlueTab",
    "WireEdmSlugInfo",
    "WireEdmSyncedPoint",
    "WireSyncMode",
    "generate_wire_edm_4axis",
    "simulate_wire_edm_3d",
]
