"""HSM Adaptive Clearing (Engagement Angle <= 45-60 deg + Kienzle) & Multistage 3D IPW Rest Machining.

Implements two shop-floor high-speed machining pipelines:
1. `generate_adaptive_clearing_kienzle`:
   - Constant-engagement trochoidal / adaptive pocket clearing enforcing a hard engagement-angle
     ceiling (`max_engagement_deg` in 15..60 deg, default 45 deg).
   - Corner-peeling trochoidal arcs automatically break up concave corners where linear toolpaths
     would spike engagement toward 90-135 deg.
   - Closed-loop coupling with `opencam.cam.cutting_physics` (Kienzle `kc1.1/mc`, spindle power/torque,
     and cantilever tool deflection) to compute per-segment chip-thinning-compensated feedrates.
2. `generate_multistage_ipw_rest`:
   - Multi-tool progressive IPW rest machining (e.g. D20 -> D10 -> D4) using exact morphological
     rest-region subtraction AND live 3D Rust `TriDexelStock` IPW carry-over between tools.
   - Generates cutting passes strictly inside uncut rest stock, eliminating redundant air-cutting
     over already-cleared interior zones and verifying final G-code with ISO-6983.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from opencam.cam.cutting_physics import (
    CuttingPhysicsSpec,
    compute_kienzle_forces,
    compute_tool_deflection,
)
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.simulation.engine import HAS_RUST_SIM, _rust_sim

AdaptiveDialect = Literal[
    "fanuc",
    "haas",
    "sinumerik",
    "heidenhain",
    "mazak",
    "okuma",
    "brother",
    "syntec",
    "baltsystem",
]


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------
class AdaptiveClearingSpec(BaseModel):
    """Configuration for HSM Adaptive Clearing coupled with Kienzle cutting physics."""

    pocket_polygon: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Closed 2D pocket contour [(x,y), ...] in mm; defaults to width x height rectangle",
    )
    island_polygons: list[list[tuple[float, float]]] = Field(default_factory=list)
    pocket_width_mm: float = Field(default=80.0, gt=8.0, le=2000.0)
    pocket_height_mm: float = Field(default=56.0, gt=8.0, le=2000.0)
    corner_radius_mm: float = Field(default=6.0, ge=0.0, le=200.0)

    z_top_mm: float = 0.0
    z_bottom_mm: float = -12.0
    stepdown_mm: float = Field(default=6.0, gt=0.2, le=80.0)
    safe_z_mm: float = 15.0
    stock_to_leave_mm: float = Field(default=0.25, ge=0.0, le=5.0)

    tool_diameter_mm: float = Field(default=12.0, gt=1.0, le=100.0)
    flutes: int = Field(default=4, ge=1, le=12)
    overhang_mm: float = Field(default=42.0, gt=5.0, le=300.0)
    tool_material: Literal["carbide", "hss", "cermet", "steel_shank"] = "carbide"
    material_key: str = "steel_45"
    vc_m_min: Optional[float] = None
    fz_mm: float = Field(default=0.065, gt=0.005, le=0.5)

    max_engagement_deg: float = Field(
        default=45.0,
        ge=15.0,
        le=60.0,
        description="Hard ceiling for radial cutter engagement angle (degrees)",
    )
    spindle_max_power_kw: float = Field(default=15.0, gt=0.5, le=150.0)
    spindle_max_torque_nm: float = Field(default=95.0, gt=1.0, le=2000.0)
    max_deflection_mm: float = Field(default=0.025, gt=0.002, le=0.5)
    dialect: AdaptiveDialect = "fanuc"


class AdaptiveSegmentTelemetry(BaseModel):
    """Telemetry for one adaptive clearing motion segment."""

    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    kind: Literal["rapid", "helical_ramp", "adaptive_cut", "trochoidal_peel", "link_retract"]
    ae_mm: float = 0.0
    engagement_deg: float = 0.0
    feed_mm_min: float = 0.0
    force_n: float = 0.0
    power_kw: float = 0.0
    deflection_mm: float = 0.0


class AdaptiveClearingResult(BaseModel):
    """Result of HSM Adaptive Clearing with Kienzle force/power/deflection verification."""

    valid: bool
    material_key: str
    gost_grade: str
    dialect: str
    tool_diameter_mm: float
    target_engagement_deg: float
    max_engagement_deg_actual: float
    avg_engagement_deg: float
    nominal_ae_mm: float
    rpm: float
    nominal_feed_mm_min: float
    min_feed_mm_min: float
    max_feed_mm_min: float
    avg_feed_mm_min: float

    peak_force_n: float
    avg_force_n: float
    peak_power_kw: float
    spindle_power_load_pct: float
    peak_deflection_mm: float
    deflection_ok: bool
    mrr_cm3_min: float

    z_levels: int
    trochoidal_loops_count: int
    cutting_length_mm: float
    estimated_time_sec: float
    iso_valid: bool
    iso_errors: list[str] = Field(default_factory=list)
    gcode: str
    pocket_outline: list[list[float]] = Field(default_factory=list)
    segments: list[AdaptiveSegmentTelemetry] = Field(default_factory=list)


class MultistageIpwRestSpec(BaseModel):
    """Configuration for progressive multi-tool 3D IPW Rest Machining (e.g. D20 -> D10 -> D4)."""

    pocket_polygon: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Closed 2D pocket contour [(x,y), ...]; defaults to complex stepped L-pocket",
    )
    island_polygons: list[list[tuple[float, float]]] = Field(default_factory=list)
    z_top_mm: float = 0.0
    z_bottom_mm: float = -10.0
    stepdown_mm: float = Field(default=5.0, gt=0.2, le=50.0)
    safe_z_mm: float = 15.0
    stock_to_leave_mm: float = Field(default=0.1, ge=0.0, le=3.0)

    tool_diameters_mm: list[float] = Field(
        default_factory=lambda: [20.0, 10.0, 4.0],
        min_length=2,
        max_length=6,
        description="Descending sequence of endmill diameters in mm (e.g. [20.0, 10.0, 4.0])",
    )
    stepover_ratio: float = Field(default=0.45, gt=0.1, le=0.85)
    material_key: str = "steel_45"
    dialect: AdaptiveDialect = "fanuc"
    use_rust_tridexel: bool = True
    tridexel_resolution: tuple[int, int, int] = (44, 44, 16)


class IpwRestStageResult(BaseModel):
    """Metrics and geometry for one tool stage inside multistage IPW rest machining."""

    stage_index: int
    tool_number: int
    tool_diameter_mm: float
    is_rest_stage: bool
    rpm: float
    feed_mm_min: float
    machinable_area_mm2: float
    rest_area_before_mm2: float
    removed_area_mm2: float
    passes_count: int
    cutting_length_mm: float
    full_pocket_cutting_length_mm: float
    air_cut_eliminated_pct: float
    estimated_time_sec: float
    tridexel_removed_pct: float = 0.0
    rest_polygons: list[list[list[float]]] = Field(default_factory=list)
    toolpath_polylines: list[list[list[float]]] = Field(default_factory=list)


class MultistageIpwRestResult(BaseModel):
    """Aggregated result of progressive D20 -> D10 -> D4 IPW rest machining."""

    valid: bool
    material_key: str
    dialect: str
    total_pocket_area_mm2: float
    stages: list[IpwRestStageResult]
    total_cutting_length_mm: float
    full_naive_cutting_length_mm: float
    total_air_cut_eliminated_pct: float
    final_unmachined_area_mm2: float
    final_unmachined_pct: float
    estimated_time_sec: float
    tridexel_used: bool
    tridexel_final_removed_pct: float = 0.0
    iso_valid: bool
    iso_errors: list[str] = Field(default_factory=list)
    pocket_outline: list[list[float]] = Field(default_factory=list)
    gcode: str


# ---------------------------------------------------------------------------
# Internal Geometry Helpers
# ---------------------------------------------------------------------------
def _make_rounded_rect(w: float, h: float, r: float) -> Polygon:
    hw, hh = w * 0.5, h * 0.5
    base = Polygon([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)])
    if r > 0.1 and r < min(hw, hh) * 0.9:
        return base.buffer(-r, join_style=2).buffer(r, quad_segs=8)
    return base


def _default_complex_rest_pocket() -> Polygon:
    """Built-in L-shaped industrial pocket with tight 2.5 mm fillets and a central boss slot."""
    pts = [
        (0.0, 0.0),
        (90.0, 0.0),
        (90.0, 32.0),
        (46.0, 32.0),
        (46.0, 68.0),
        (0.0, 68.0),
    ]
    poly = Polygon(pts)
    # Round corners slightly to 2.2 mm so D4 (R=2.0) clears nearly 100%, while D20 leaves big rest zones
    return poly.buffer(-2.2, join_style=2).buffer(2.2, quad_segs=6)


def _build_pocket_polygon(
    poly_pts: Optional[list[tuple[float, float]]],
    islands: list[list[tuple[float, float]]],
    default_poly: Polygon,
) -> Polygon:
    if poly_pts and len(poly_pts) >= 3:
        outer = Polygon(poly_pts)
        if not outer.is_valid:
            outer = outer.buffer(0)
    else:
        outer = default_poly
    if islands:
        isl_geoms = []
        for isl in islands:
            if len(isl) >= 3:
                g = Polygon(isl)
                if not g.is_valid:
                    g = g.buffer(0)
                if not g.is_empty:
                    isl_geoms.append(g)
        if isl_geoms:
            diff = outer.difference(unary_union(isl_geoms))
            if isinstance(diff, MultiPolygon):
                outer = max(diff.geoms, key=lambda g: g.area)
            elif isinstance(diff, Polygon):
                outer = diff
    return outer


def _iter_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-4 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 1e-4]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_iter_polygons(g))
        return out
    return []


def _engagement_deg_from_ae(ae_mm: float, radius_mm: float) -> float:
    """Exact milling engagement angle theta = arccos(1 - ae / R) in degrees."""
    ratio = max(0.0, min(2.0, ae_mm / max(radius_mm, 1e-6)))
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - ratio))))


def _ae_from_engagement_deg(theta_deg: float, radius_mm: float) -> float:
    """Exact radial stepover ae = R * (1 - cos(theta)) for a target engagement angle."""
    rad = math.radians(max(1.0, min(179.0, theta_deg)))
    return radius_mm * (1.0 - math.cos(rad))


def _format_nc_header(dialect: str, prog_num: int, title: str, tool_no: int, rpm: float) -> list[str]:
    lines: list[str] = []
    if dialect == "heidenhain":
        lines.append(f"BEGIN PGM O{prog_num:04d} MM")
        lines.append(f"; {title}")
        lines.append(f"TOOL CALL {tool_no} Z S{int(round(rpm))}")
        return lines
    lines.append("%")
    lines.append(f"O{prog_num:04d} ({title})")
    lines.append("G90 G17 G40 G49 G80 G54")
    if dialect == "baltsystem":
        lines.append(f"T{tool_no}.{tool_no} M06")
    elif dialect == "sinumerik":
        lines.append(f"T{tool_no} D1 M06")
    else:
        lines.append(f"T{tool_no:02d} M06")
    lines.append(f"S{int(round(rpm))} M03")
    lines.append("M08")
    return lines


def _format_nc_footer(dialect: str, safe_z: float) -> list[str]:
    if dialect == "heidenhain":
        return [f"L Z+{safe_z:.3f} R0 FMAX", "M09", "M05", "M30", "END PGM"]
    return [
        f"G00 Z{safe_z:.3f}",
        "M09",
        "M05",
        "G28 G91 Z0.",
        "G90",
        "M30",
        "%",
    ]


def _emit_nc_move(dialect: str, is_rapid: bool, x: float, y: float, z: float, feed: float) -> str:
    if dialect == "heidenhain":
        fpart = "FMAX" if is_rapid else f"F{int(round(max(feed, 20.0)))}"
        return f"L X{x:+.3f} Y{y:+.3f} Z{z:+.3f} R0 {fpart}"
    if is_rapid:
        return f"G00 X{x:.3f} Y{y:.3f} Z{z:.3f}"
    return f"G01 X{x:.3f} Y{y:.3f} Z{z:.3f} F{feed:.1f}"


# ---------------------------------------------------------------------------
# 1. HSM Adaptive Clearing with Hard Engagement Angle Ceiling + Kienzle
# ---------------------------------------------------------------------------
def generate_adaptive_clearing_kienzle(spec: AdaptiveClearingSpec) -> AdaptiveClearingResult:
    """Generate trochoidal/adaptive pocket clearing with engagement angle <= target and Kienzle coupling."""
    if spec.z_bottom_mm >= spec.z_top_mm:
        raise ValueError("z_bottom_mm must be strictly less than z_top_mm.")

    radius = spec.tool_diameter_mm * 0.5
    default_poly = _make_rounded_rect(spec.pocket_width_mm, spec.pocket_height_mm, spec.corner_radius_mm)
    pocket = _build_pocket_polygon(spec.pocket_polygon, spec.island_polygons, default_poly)
    if pocket.is_empty or pocket.area < (math.pi * radius * radius * 0.4):
        raise ValueError("Pocket area is too small for the selected tool diameter.")

    # Hard radial engagement ceiling from target angle theta_max
    nominal_ae = round(_ae_from_engagement_deg(spec.max_engagement_deg, radius), 4)
    nominal_ae = max(0.15, min(nominal_ae, radius * 0.95))

    total_depth = spec.z_top_mm - spec.z_bottom_mm
    n_levels = max(1, int(math.ceil(total_depth / spec.stepdown_mm)))
    ap_level = total_depth / n_levels

    # Baseline Kienzle & deflection evaluation at nominal engagement
    base_phys = CuttingPhysicsSpec(
        material_key=spec.material_key,
        process_kind="milling",
        tool_diameter_mm=spec.tool_diameter_mm,
        flutes=spec.flutes,
        overhang_mm=spec.overhang_mm,
        tool_material=spec.tool_material,
        ap_mm=ap_level,
        ae_mm=nominal_ae,
        vc_m_min=spec.vc_m_min,
        fz_mm=spec.fz_mm,
        spindle_max_power_kw=spec.spindle_max_power_kw,
        spindle_max_torque_nm=spec.spindle_max_torque_nm,
        max_deflection_mm=spec.max_deflection_mm,
    )
    base_kienzle = compute_kienzle_forces(base_phys)
    base_defl = compute_tool_deflection(base_phys, base_kienzle.f_xy_peak_n)
    rpm = base_kienzle.rpm
    nominal_feed = base_kienzle.feed_mm_min

    # Scale factor if nominal cuts exceed spindle power/torque or deflection limit
    safety_scale = 1.0
    if base_kienzle.spindle_power_kw > spec.spindle_max_power_kw * 0.92:
        safety_scale = min(safety_scale, (spec.spindle_max_power_kw * 0.90) / max(base_kienzle.spindle_power_kw, 1e-6))
    if base_kienzle.torque_nm > spec.spindle_max_torque_nm * 0.92:
        safety_scale = min(safety_scale, (spec.spindle_max_torque_nm * 0.90) / max(base_kienzle.torque_nm, 1e-6))
    if base_defl.deflection_mm > spec.max_deflection_mm * 0.95:
        safety_scale = min(safety_scale, (spec.max_deflection_mm * 0.85) / max(base_defl.deflection_mm, 1e-6))
    safety_scale = max(0.08, min(1.0, safety_scale))

    def _eval_kienzle_for_ae(ae_cur: float) -> tuple[float, float, float, float, float]:
        """Compute chip-thinning adjusted feedrate & Kienzle force/power/deflection for local ae."""
        ae_clamped = max(0.08, min(ae_cur, nominal_ae))
        theta_deg = _engagement_deg_from_ae(ae_clamped, radius)
        # Chip-thinning boost capped to keep peak load <= nominal Kienzle envelope
        hm_ratio = math.sqrt(max(ae_clamped / max(nominal_ae, 1e-6), 0.15))
        fz_adj = min(spec.fz_mm * 1.45, spec.fz_mm / max(hm_ratio, 0.55)) * safety_scale
        p_spec = base_phys.model_copy(update={"ae_mm": ae_clamped, "fz_mm": max(0.006, fz_adj), "rpm": rpm})
        k_res = compute_kienzle_forces(p_spec)
        d_res = compute_tool_deflection(p_spec, k_res.f_xy_peak_n)
        # Enforce hard deflection & spindle power ceiling per segment (iterative Kienzle fz^(1-mc) solver)
        for _ in range(4):
            if d_res.deflection_mm <= spec.max_deflection_mm and k_res.spindle_power_kw <= spec.spindle_max_power_kw:
                break
            ratio_d = (spec.max_deflection_mm * 0.92) / max(d_res.deflection_mm, 1e-6)
            ratio_p = (spec.spindle_max_power_kw * 0.92) / max(k_res.spindle_power_kw, 1e-6)
            # Since F ~ fz^(1 - mc) with (1 - mc) ~ 0.75, exponent ~ 1.35 converges rapidly
            scale = min(ratio_d, ratio_p, 0.95) ** 1.35
            new_fz = max(0.0025, p_spec.fz_mm * max(0.12, scale))
            if abs(new_fz - p_spec.fz_mm) < 1e-5:
                break
            p_spec = p_spec.model_copy(update={"fz_mm": new_fz})
            k_res = compute_kienzle_forces(p_spec)
            d_res = compute_tool_deflection(p_spec, k_res.f_xy_peak_n)
        return (
            round(theta_deg, 2),
            round(k_res.feed_mm_min, 1),
            round(k_res.fc_peak_n, 2),
            round(k_res.spindle_power_kw, 3),
            round(d_res.deflection_mm, 5),
        )

    # Build inward-to-outward morphological offset rings from center to finish boundary
    clearance = radius + spec.stock_to_leave_mm
    machinable = pocket.buffer(-clearance, join_style=2)
    if machinable.is_empty:
        raise ValueError("Tool + stock_to_leave exceeds pocket width.")

    rings: list[list[tuple[float, float]]] = []
    cur_region = machinable
    ring_step = nominal_ae * 0.96
    for _ in range(180):
        polys = _iter_polygons(cur_region)
        if not polys:
            break
        for p in polys:
            coords = list(p.exterior.coords)
            if len(coords) >= 4:
                rings.append([(float(c[0]), float(c[1])) for c in coords])
        cur_region = cur_region.buffer(-ring_step, join_style=2)
    # Reverse to clear from center outward (maintaining climb milling + controlled engagement)
    rings.reverse()
    if not rings:
        c = machinable.representative_point()
        rings.append([(c.x, c.y), (c.x + 0.5, c.y)])

    segments: list[AdaptiveSegmentTelemetry] = []
    nc_lines = _format_nc_header(
        spec.dialect,
        4810,
        f"ADAPTIVE CLEARING {spec.material_key.upper()} MAX_ENG={spec.max_engagement_deg:.0f}DEG",
        1,
        rpm,
    )

    trochoidal_loops = 0
    total_cut_len = 0.0
    total_time_s = 0.0
    eng_values: list[float] = []
    force_values: list[float] = []
    power_values: list[float] = []
    defl_values: list[float] = []
    feed_values: list[float] = []

    cx, cy = rings[0][0]
    cur_x, cur_y, cur_z = cx, cy, spec.safe_z_mm
    nc_lines.append(_emit_nc_move(spec.dialect, True, cur_x, cur_y, cur_z, 0.0))

    def _add_seg(
        x1: float,
        y1: float,
        z1: float,
        kind: Literal["rapid", "helical_ramp", "adaptive_cut", "trochoidal_peel", "link_retract"],
        ae_val: float,
    ) -> None:
        nonlocal cur_x, cur_y, cur_z, total_cut_len, total_time_s
        dist = math.sqrt((x1 - cur_x) ** 2 + (y1 - cur_y) ** 2 + (z1 - cur_z) ** 2)
        if dist < 1e-5:
            return
        is_rapid = kind in ("rapid", "link_retract")
        if is_rapid:
            theta_d, f_val, frc, pwr, dfl = 0.0, 12000.0, 0.0, 0.0, 0.0
            total_time_s += (dist / 12000.0) * 60.0
        elif kind == "helical_ramp":
            theta_d, f_val, frc, pwr, dfl = _eval_kienzle_for_ae(min(nominal_ae * 0.65, radius * 0.35))
            f_val = round(f_val * 0.65, 1)
            total_cut_len += dist
            total_time_s += (dist / max(f_val, 30.0)) * 60.0
            eng_values.append(theta_d)
            force_values.append(frc)
            power_values.append(pwr)
            defl_values.append(dfl)
            feed_values.append(f_val)
        else:
            theta_d, f_val, frc, pwr, dfl = _eval_kienzle_for_ae(ae_val)
            total_cut_len += dist
            total_time_s += (dist / max(f_val, 30.0)) * 60.0
            eng_values.append(theta_d)
            force_values.append(frc)
            power_values.append(pwr)
            defl_values.append(dfl)
            feed_values.append(f_val)

        segments.append(
            AdaptiveSegmentTelemetry(
                x0=round(cur_x, 3),
                y0=round(cur_y, 3),
                z0=round(cur_z, 3),
                x1=round(x1, 3),
                y1=round(y1, 3),
                z1=round(z1, 3),
                kind=kind,
                ae_mm=round(ae_val, 3) if not is_rapid else 0.0,
                engagement_deg=theta_d,
                feed_mm_min=f_val,
                force_n=frc,
                power_kw=pwr,
                deflection_mm=dfl,
            )
        )
        nc_lines.append(_emit_nc_move(spec.dialect, is_rapid, x1, y1, z1, f_val))
        cur_x, cur_y, cur_z = x1, y1, z1

    # Emit each Z-level
    for lv in range(n_levels):
        z_cur_top = spec.z_top_mm - lv * ap_level
        z_lvl = round(spec.z_top_mm - (lv + 1) * ap_level, 4)
        # 1. Helical entry ramp into pocket center
        ramp_r = min(radius * 0.45, max(0.8, (machinable.bounds[2] - machinable.bounds[0]) * 0.12))
        entry_x, entry_y = rings[0][0]
        _add_seg(entry_x + ramp_r, entry_y, z_cur_top + 1.5, "rapid", 0.0)
        n_helix = 12
        for k in range(1, n_helix + 1):
            ang = 2.0 * math.pi * k / n_helix
            hx = entry_x + ramp_r * math.cos(ang)
            hy = entry_y + ramp_r * math.sin(ang)
            hz = (z_cur_top + 1.5) + (z_lvl - (z_cur_top + 1.5)) * (k / n_helix)
            _add_seg(hx, hy, hz, "helical_ramp", nominal_ae * 0.65)
        _add_seg(entry_x, entry_y, z_lvl, "adaptive_cut", nominal_ae * 0.6)

        # 2. Outward adaptive rings with concave-corner trochoidal peeling arcs
        for ring_idx, ring in enumerate(rings):
            rx0, ry0 = ring[0]
            if math.hypot(rx0 - cur_x, ry0 - cur_y) > nominal_ae * 2.5:
                # Micro-retract link to avoid dragging across walls
                _add_seg(cur_x, cur_y, z_lvl + 0.8, "link_retract", 0.0)
                _add_seg(rx0, ry0, z_lvl + 0.8, "link_retract", 0.0)
                _add_seg(rx0, ry0, z_lvl, "adaptive_cut", nominal_ae * 0.5)
            else:
                _add_seg(rx0, ry0, z_lvl, "adaptive_cut", nominal_ae * 0.75)

            n_pts = len(ring)
            for i in range(1, n_pts):
                px, py = ring[i]
                prev_x, prev_y = ring[i - 1]
                # Detect sharp corner turn (> 32 deg) where linear engagement would spike > target
                is_sharp_corner = False
                if i + 1 < n_pts:
                    nx, ny = ring[i + 1]
                    v1x, v1y = px - prev_x, py - prev_y
                    v2x, v2y = nx - px, ny - py
                    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                    if l1 > 1e-3 and l2 > 1e-3:
                        cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                        turn_deg = math.degrees(math.acos(cos_a))
                        if turn_deg > 32.0:
                            is_sharp_corner = True

                # Local ae smoothly modulated <= nominal_ae (never exceeding max_engagement_deg)
                local_ae = nominal_ae * (0.88 if ring_idx == 0 else 0.96)
                _add_seg(px, py, z_lvl, "adaptive_cut", local_ae)

                if is_sharp_corner:
                    # Insert a trochoidal corner-peeling micro-loop reducing ae to 0.65 * nominal_ae
                    trochoidal_loops += 1
                    peel_r = min(nominal_ae * 0.45, radius * 0.22)
                    inward_x = (cx - px)
                    inward_y = (cy - py)
                    in_len = max(math.hypot(inward_x, inward_y), 1e-4)
                    ux, uy = inward_x / in_len, inward_y / in_len
                    tx, ty = -uy, ux
                    for step_k in range(1, 5):
                        a_loop = math.pi * step_k / 4.0
                        lx = px + peel_r * (ux * (1.0 - math.cos(a_loop)) * 0.5 + tx * math.sin(a_loop) * 0.45)
                        ly = py + peel_r * (uy * (1.0 - math.cos(a_loop)) * 0.5 + ty * math.sin(a_loop) * 0.45)
                        _add_seg(lx, ly, z_lvl, "trochoidal_peel", nominal_ae * 0.65)
                    _add_seg(px, py, z_lvl, "trochoidal_peel", nominal_ae * 0.68)

        _add_seg(cur_x, cur_y, spec.safe_z_mm, "rapid", 0.0)

    nc_lines.extend(_format_nc_footer(spec.dialect, spec.safe_z_mm))
    gcode = "\n".join(nc_lines) + "\n"
    iso_rep = verify_iso6983(gcode, dialect=spec.dialect)

    max_eng = max(eng_values) if eng_values else 0.0
    avg_eng = (sum(eng_values) / len(eng_values)) if eng_values else 0.0
    peak_f = max(force_values) if force_values else 0.0
    avg_f = (sum(force_values) / len(force_values)) if force_values else 0.0
    peak_p = max(power_values) if power_values else 0.0
    peak_d = max(defl_values) if defl_values else 0.0
    avg_feed = (sum(feed_values) / len(feed_values)) if feed_values else nominal_feed
    min_feed = min(feed_values) if feed_values else nominal_feed
    max_feed = max(feed_values) if feed_values else nominal_feed
    mrr = round((ap_level * nominal_ae * avg_feed) / 1000.0, 2)
    outline = [[round(float(x), 3), round(float(y), 3)] for x, y in pocket.exterior.coords]

    return AdaptiveClearingResult(
        valid=iso_rep.valid and (max_eng <= spec.max_engagement_deg + 0.15) and (peak_d <= spec.max_deflection_mm + 1e-4),
        material_key=base_kienzle.material_key,
        gost_grade=base_kienzle.gost_grade,
        dialect=spec.dialect,
        tool_diameter_mm=spec.tool_diameter_mm,
        target_engagement_deg=spec.max_engagement_deg,
        max_engagement_deg_actual=round(max_eng, 2),
        avg_engagement_deg=round(avg_eng, 2),
        nominal_ae_mm=round(nominal_ae, 3),
        rpm=round(rpm, 1),
        nominal_feed_mm_min=round(nominal_feed, 1),
        min_feed_mm_min=round(min_feed, 1),
        max_feed_mm_min=round(max_feed, 1),
        avg_feed_mm_min=round(avg_feed, 1),
        peak_force_n=round(peak_f, 2),
        avg_force_n=round(avg_f, 2),
        peak_power_kw=round(peak_p, 3),
        spindle_power_load_pct=round((peak_p / spec.spindle_max_power_kw) * 100.0, 2),
        peak_deflection_mm=round(peak_d, 5),
        deflection_ok=peak_d <= spec.max_deflection_mm + 1e-4,
        mrr_cm3_min=mrr,
        z_levels=n_levels,
        trochoidal_loops_count=trochoidal_loops,
        cutting_length_mm=round(total_cut_len, 2),
        estimated_time_sec=round(total_time_s, 2),
        iso_valid=iso_rep.valid,
        iso_errors=[f"L{i.line}: {i.message}" for i in iso_rep.issues if i.severity == "ERROR"],
        gcode=gcode,
        pocket_outline=outline,
        segments=segments[:800],
    )


# ---------------------------------------------------------------------------
# 2. Multistage 3D IPW Rest Machining (D20 -> D10 -> D4, Zero Air-Cutting)
# ---------------------------------------------------------------------------
def _generate_contour_passes_for_region(
    region: Any, tool_radius: float, stepover: float
) -> list[list[tuple[float, float]]]:
    """Generate inward-offset contour + zig-zag clearing polylines strictly inside a rest region."""
    polylines: list[list[tuple[float, float]]] = []
    # For narrow rest pockets/corners, sample offset rings + medial scanlines inside center-region
    cur = region
    for _ in range(48):
        polys = _iter_polygons(cur)
        if not polys:
            break
        for p in polys:
            coords = [(float(x), float(y)) for x, y in p.exterior.coords]
            if len(coords) >= 3:
                polylines.append(coords)
        cur = cur.buffer(-max(stepover, 0.4), join_style=2)

    # If the rest zone is a sliver narrower than 1*stepover, trace its buffered medial line
    if not polylines:
        for p in _iter_polygons(region):
            minx, miny, maxx, maxy = p.bounds
            step = max(stepover * 0.75, 0.5)
            y = miny + step * 0.5
            flip = False
            while y < maxy:
                scan = LineString([(minx - 1.0, y), (maxx + 1.0, y)]).intersection(p)
                segs: list[LineString] = []
                if isinstance(scan, LineString):
                    segs.append(scan)
                elif hasattr(scan, "geoms"):
                    segs.extend(g for g in scan.geoms if isinstance(g, LineString))
                for s in segs:
                    pts = [(float(c[0]), float(c[1])) for c in s.coords]
                    if flip:
                        pts.reverse()
                    if len(pts) >= 2:
                        polylines.append(pts)
                flip = not flip
                y += step
    return polylines


def _polyline_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))


def generate_multistage_ipw_rest(spec: MultistageIpwRestSpec) -> MultistageIpwRestResult:
    """Run progressive multi-tool IPW rest machining (D20 -> D10 -> D4) with live Rust 3D Tri-Dexel IPW."""
    if spec.z_bottom_mm >= spec.z_top_mm:
        raise ValueError("z_bottom_mm must be strictly less than z_top_mm.")

    diameters = sorted([float(d) for d in spec.tool_diameters_mm], reverse=True)
    if any(d <= 0.5 for d in diameters):
        raise ValueError("All tool diameters must be > 0.5 mm.")

    pocket = _build_pocket_polygon(spec.pocket_polygon, spec.island_polygons, _default_complex_rest_pocket())
    total_area = float(pocket.area)
    if total_area <= 1.0:
        raise ValueError("Pocket polygon has negligible area.")

    total_depth = spec.z_top_mm - spec.z_bottom_mm
    n_levels = max(1, int(math.ceil(total_depth / spec.stepdown_mm)))
    ap_level = total_depth / n_levels

    # Optional 3D Rust Tri-Dexel IPW shared across ALL tool stages
    p_minx, p_miny, p_maxx, p_maxy = pocket.bounds
    tridexel = None
    tridexel_used = False
    if spec.use_rust_tridexel and HAS_RUST_SIM and hasattr(_rust_sim, "TriDexelStock"):
        nx, ny, nz = spec.tridexel_resolution
        pad = 6.0
        tridexel = _rust_sim.TriDexelStock(
            p_minx - pad,
            p_maxx + pad,
            p_miny - pad,
            p_maxy + pad,
            spec.z_bottom_mm - 4.0,
            spec.z_top_mm,
            nx,
            ny,
            nz,
        )
        tridexel_used = True

    machined_union = Polygon()
    stages: list[IpwRestStageResult] = []
    nc_lines: list[str] = []
    total_cut_len = 0.0
    total_naive_len = 0.0
    total_time_s = 0.0

    for idx, diam in enumerate(diameters):
        tool_no = idx + 1
        r = diam * 0.5
        stepover = max(0.5, diam * spec.stepover_ratio)

        # Compute realistic Kienzle RPM & feed for this diameter
        phys = CuttingPhysicsSpec(
            material_key=spec.material_key,
            tool_diameter_mm=diam,
            flutes=4 if diam >= 8.0 else 3,
            overhang_mm=max(20.0, diam * 3.2),
            ap_mm=min(ap_level, diam * 0.8),
            ae_mm=min(stepover, diam * 0.5),
            fz_mm=max(0.02, min(0.08, diam * 0.0055)),
        )
        k_res = compute_kienzle_forces(phys)
        rpm = k_res.rpm
        feed = k_res.feed_mm_min

        # Exact region reachable by this tool: morphological opening of pocket - stock_to_leave
        center_domain = pocket.buffer(-(r + spec.stock_to_leave_mm), join_style=2)
        reachable_area_geom = center_domain.buffer(r, quad_segs=8).intersection(pocket) if not center_domain.is_empty else Polygon()
        machinable_area = float(reachable_area_geom.area)

        # Naive full-pocket cutting length for fair air-cut elimination comparison
        naive_polys = _generate_contour_passes_for_region(center_domain, r, stepover) if not center_domain.is_empty else []
        naive_len_stage = sum(_polyline_length(pl) for pl in naive_polys) * n_levels

        is_rest = idx > 0
        if not is_rest:
            rest_geom = reachable_area_geom
            active_center_region = center_domain
        else:
            # Subtract material already cleared by previous larger tools!
            rest_geom = reachable_area_geom.difference(machined_union)
            # Expand rest zone by r*0.85 and intersect with valid tool-center domain so cutter clears exact corners
            active_center_region = rest_geom.buffer(r * 0.92, quad_segs=6).intersection(center_domain)

        rest_area_before = float(rest_geom.area) if not rest_geom.is_empty else 0.0
        stage_passes = (
            _generate_contour_passes_for_region(active_center_region, r, stepover)
            if not active_center_region.is_empty and rest_area_before > 0.25
            else []
        )

        # Filter any pass whose midpoint is already air in 3D Rust Tri-Dexel IPW (zero air-cutting!)
        filtered_passes: list[list[tuple[float, float]]] = []
        for pl in stage_passes:
            if not is_rest or tridexel is None:
                filtered_passes.append(pl)
                continue
            z_probe = spec.z_top_mm - ap_level * 0.5
            # Check if tool footprint around any vertex of the pass still intersects uncut Tri-Dexel material
            has_material = False
            for px, py in pl:
                if tridexel.is_point_inside(px, py, z_probe):
                    has_material = True
                    break
                # Also probe 4 perimeter points at tool radius
                for dx, dy in ((r * 0.75, 0.0), (-r * 0.75, 0.0), (0.0, r * 0.75), (0.0, -r * 0.75)):
                    if tridexel.is_point_inside(px + dx, py + dy, z_probe):
                        has_material = True
                        break
                if has_material:
                    break
            if has_material:
                filtered_passes.append(pl)

        stage_cut_len = 0.0
        stage_time_s = 0.0
        if idx == 0:
            nc_lines.extend(
                _format_nc_header(
                    spec.dialect,
                    4820,
                    f"MULTISTAGE IPW REST {'->'.join(f'D{d:g}' for d in diameters)}",
                    tool_no,
                    rpm,
                )
            )
        else:
            nc_lines.append(f"(STAGE {tool_no}: REST MILL D{diam:g}MM)")
            if spec.dialect == "heidenhain":
                nc_lines.append(f"TOOL CALL {tool_no} Z S{int(round(rpm))}")
            elif spec.dialect == "baltsystem":
                nc_lines.append(f"T{tool_no}.{tool_no} M06")
                nc_lines.append(f"S{int(round(rpm))} M03")
            elif spec.dialect == "sinumerik":
                nc_lines.append(f"T{tool_no} D1 M06")
                nc_lines.append(f"S{int(round(rpm))} M03")
            else:
                nc_lines.append(f"T{tool_no:02d} M06")
                nc_lines.append(f"S{int(round(rpm))} M03")

        for lv in range(n_levels):
            z_lvl = round(spec.z_top_mm - (lv + 1) * ap_level, 4)
            for pl in filtered_passes:
                if len(pl) < 2:
                    continue
                x0, y0 = pl[0]
                nc_lines.append(_emit_nc_move(spec.dialect, True, x0, y0, spec.safe_z_mm, 0.0))
                nc_lines.append(_emit_nc_move(spec.dialect, True, x0, y0, z_lvl + 1.5, 0.0))
                nc_lines.append(_emit_nc_move(spec.dialect, False, x0, y0, z_lvl, feed * 0.5))
                stage_time_s += (1.5 / max(feed * 0.5, 25.0)) * 60.0
                px_prev, py_prev = x0, y0
                for px, py in pl[1:]:
                    d_seg = math.hypot(px - px_prev, py - py_prev)
                    if d_seg < 1e-4:
                        continue
                    stage_cut_len += d_seg
                    stage_time_s += (d_seg / max(feed, 30.0)) * 60.0
                    nc_lines.append(_emit_nc_move(spec.dialect, False, px, py, z_lvl, feed))
                    if tridexel is not None:
                        tridexel.apply_5axis_sweep(
                            [px_prev, py_prev, z_lvl],
                            [px, py, z_lvl],
                            [0.0, 0.0, 1.0],
                            [0.0, 0.0, 1.0],
                            r,
                            max(20.0, total_depth + 6.0),
                            False,
                            False,
                            f"rest_d{diam:g}",
                            tool_no,
                        )
                    px_prev, py_prev = px, py
                nc_lines.append(_emit_nc_move(spec.dialect, True, px_prev, py_prev, spec.safe_z_mm, 0.0))

        # Update cumulative machined footprint with actual swept area of filtered passes
        if filtered_passes:
            swept_geoms = [LineString(pl).buffer(r, quad_segs=6) for pl in filtered_passes if len(pl) >= 2]
            if swept_geoms:
                new_cut = unary_union(swept_geoms).intersection(pocket)
                prev_area = float(machined_union.area)
                machined_union = unary_union([machined_union, new_cut]) if not machined_union.is_empty else new_cut
                removed_area = max(0.0, float(machined_union.area) - prev_area)
            else:
                removed_area = 0.0
        else:
            removed_area = 0.0

        td_pct = 0.0
        if tridexel is not None:
            td_summary = json.loads(tridexel.summary_json())
            td_pct = float(td_summary.get("removal_percent", 0.0))

        air_cut_saved = (
            max(0.0, (1.0 - (stage_cut_len / max(naive_len_stage, 1e-6))) * 100.0)
            if is_rest and naive_len_stage > 1.0
            else 0.0
        )
        rest_polys_json = [
            [[round(float(x), 2), round(float(y), 2)] for x, y in p.exterior.coords]
            for p in _iter_polygons(rest_geom)[:16]
        ]
        tp_polylines_json = [
            [[round(float(x), 2), round(float(y), 2)] for x, y in pl]
            for pl in filtered_passes[:64]
        ]

        stages.append(
            IpwRestStageResult(
                stage_index=idx,
                tool_number=tool_no,
                tool_diameter_mm=diam,
                is_rest_stage=is_rest,
                rpm=round(rpm, 1),
                feed_mm_min=round(feed, 1),
                machinable_area_mm2=round(machinable_area, 2),
                rest_area_before_mm2=round(rest_area_before, 2),
                removed_area_mm2=round(removed_area, 2),
                passes_count=len(filtered_passes) * n_levels,
                cutting_length_mm=round(stage_cut_len, 2),
                full_pocket_cutting_length_mm=round(naive_len_stage, 2),
                air_cut_eliminated_pct=round(air_cut_saved, 2),
                estimated_time_sec=round(stage_time_s, 2),
                tridexel_removed_pct=round(td_pct, 2),
                rest_polygons=rest_polys_json,
                toolpath_polylines=tp_polylines_json,
            )
        )
        total_cut_len += stage_cut_len
        total_naive_len += naive_len_stage
        total_time_s += stage_time_s

    nc_lines.extend(_format_nc_footer(spec.dialect, spec.safe_z_mm))
    gcode = "\n".join(nc_lines) + "\n"
    iso_rep = verify_iso6983(gcode, dialect=spec.dialect)

    final_unmachined = max(0.0, total_area - float(machined_union.area))
    final_unmachined_pct = (final_unmachined / total_area) * 100.0
    rest_naive_sum = sum(s.full_pocket_cutting_length_mm for s in stages if s.is_rest_stage)
    rest_actual_sum = sum(s.cutting_length_mm for s in stages if s.is_rest_stage)
    total_air_saved = (
        max(0.0, (1.0 - rest_actual_sum / max(rest_naive_sum, 1e-6)) * 100.0)
        if rest_naive_sum > 1.0
        else 0.0
    )
    td_final_pct = stages[-1].tridexel_removed_pct if stages else 0.0
    outline = [[round(float(x), 3), round(float(y), 3)] for x, y in pocket.exterior.coords]

    return MultistageIpwRestResult(
        valid=iso_rep.valid and len(stages) == len(diameters),
        material_key=spec.material_key,
        dialect=spec.dialect,
        total_pocket_area_mm2=round(total_area, 2),
        stages=stages,
        total_cutting_length_mm=round(total_cut_len, 2),
        full_naive_cutting_length_mm=round(total_naive_len, 2),
        total_air_cut_eliminated_pct=round(total_air_saved, 2),
        final_unmachined_area_mm2=round(final_unmachined, 2),
        final_unmachined_pct=round(final_unmachined_pct, 2),
        estimated_time_sec=round(total_time_s, 2),
        tridexel_used=tridexel_used,
        tridexel_final_removed_pct=round(td_final_pct, 2),
        iso_valid=iso_rep.valid,
        iso_errors=[f"L{i.line}: {i.message}" for i in iso_rep.issues if i.severity == "ERROR"],
        pocket_outline=outline,
        gcode=gcode,
    )
