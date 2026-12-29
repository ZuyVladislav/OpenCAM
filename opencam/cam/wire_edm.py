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
from typing import Literal, Optional

from pydantic import BaseModel, Field

WireEdmDialect = Literal["fanuc", "agiecharmilles", "mitsubishi", "sodick"]
WireSyncMode = Literal["arc_length", "vertex_pairs"]


class WireEdm4AxisSpec(BaseModel):
    """4-axis Wire EDM XYUV geometry, technology & postprocessor parameters."""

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
    z_lower_mm: float = 0.0
    z_upper_mm: float = Field(default=30.0, gt=1.0, le=500.0)
    taper_deg: float = Field(default=3.0, ge=-30.0, le=30.0)
    max_taper_deg: float = Field(default=30.0, gt=1.0, le=45.0)
    wire_diameter_mm: float = Field(default=0.25, gt=0.03, le=0.5)
    spark_gap_mm: float = Field(default=0.015, ge=0.002, le=0.1)
    skim_passes: int = Field(default=2, ge=0, le=4)
    tab_width_mm: float = Field(default=1.2, ge=0.0, le=8.0)
    start_hole_xy: tuple[float, float] = (0.0, 0.0)
    cut_feed_mm_min: float = Field(default=3.2, gt=0.1, le=50.0)
    dialect: WireEdmDialect = "fanuc"


class WireEdmSyncedPoint(BaseModel):
    """Synchronized lower (X, Y) and upper (X_up, Y_up, U, V) wire guide position."""

    x: float
    y: float
    x_upper: float
    y_upper: float
    u: float
    v: float
    taper_deg: float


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
    tab_inserted: bool
    tab_width_mm: float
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
    if sync_mode == "arc_length":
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
        n_samples = max(24, len(lower_open) * 4, len(upper_open) * 4)
        for k in range(n_samples + 1):
            t = k / n_samples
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

    # Emit rough + skim passes
    n_pts = len(synced)
    # Reserve last point span for tab on rough pass when tab_width_mm > 0
    tab_stop_idx = max(2, n_pts - 2) if has_tab else n_pts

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
        # Lead-in from start hole with XYUV synchronization
        lines.append(
            f"G01 {comp_on} X{first.x:.4f} Y{first.y:.4f} U{first.u:.4f} V{first.v:.4f}"
        )
        end_idx = tab_stop_idx if is_rough else n_pts
        for pt in synced[1:end_idx]:
            lines.append(f"G01 X{pt.x:.4f} Y{pt.y:.4f} U{pt.u:.4f} V{pt.v:.4f}")

        if is_rough and has_tab:
            lines.append(f"(SLUG RETENTION TAB {spec.tab_width_mm:.2f} MM)")
            lines.append("M00 (STOP: SECURE SLUG BEFORE TAB CUTOFF)")
            for pt in synced[tab_stop_idx:]:
                lines.append(f"G01 X{pt.x:.4f} Y{pt.y:.4f} U{pt.u:.4f} V{pt.v:.4f}")

        # Cancel compensation and return to start hole
        lines.append(f"G01 G40 X{sx:.4f} Y{sy:.4f} U0.0000 V0.0000")

    # Wire cut & program end
    if dialect == "fanuc" or dialect == "agiecharmilles":
        lines.append("M50 (WIRE CUT)")
    elif dialect == "mitsubishi":
        lines.append("M21 (WIRE CUT)")
    else:
        lines.append("T95 (SODICK WIRE CUT)")
    lines.extend(["M02", "%"])
    return "\n".join(lines) + "\n"


def generate_wire_edm_4axis(spec: WireEdm4AxisSpec) -> WireEdm4AxisResult:
    """Generate synchronized 4-axis XYUV Wire EDM toolpath & verified controller G-code."""
    height_mm = max(1.0, float(spec.z_upper_mm - spec.z_lower_mm))
    lower_open = [(float(p[0]), float(p[1])) for p in spec.lower_contour]

    if spec.upper_contour and len(spec.upper_contour) >= 3:
        upper_open = [(float(p[0]), float(p[1])) for p in spec.upper_contour]
    else:
        # Derive upper contour via constant taper angle over workpiece height
        shift_mm = height_mm * math.tan(math.radians(spec.taper_deg))
        upper_open = _offset_closed_poly(lower_open, shift_mm)

    synced = _sync_upper_lower(
        lower_open,
        upper_open,
        height_mm=height_mm,
        sync_mode=spec.sync_mode,
        sync_pairs=spec.sync_pairs,
    )

    max_taper = max((p.taper_deg for p in synced), default=0.0)
    taper_ok = max_taper <= spec.max_taper_deg + 1e-6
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

    has_tab = spec.tab_width_mm > 0.05
    gcode = _emit_wire_edm_gcode(spec, synced, offsets, has_tab=has_tab)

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
        tab_inserted=has_tab,
        tab_width_mm=spec.tab_width_mm,
        estimated_cycle_time_sec=cycle_sec,
        verification_valid=len(errors) == 0,
        verification_errors=errors,
        gcode=gcode,
        synced_points=synced,
    )


__all__ = [
    "WireEdm4AxisResult",
    "WireEdm4AxisSpec",
    "WireEdmDialect",
    "WireEdmSyncedPoint",
    "WireSyncMode",
    "generate_wire_edm_4axis",
]
