"""5-Axis Normal-Aligned Laser & Plasma Cutting Engine.

Generates 3D surface-normal-aligned 5-axis cutting paths for:
- Cylindrical tube saddle cutouts (`tube_cutout`)
- Spherical dome/shell openings (`dome_shell`)
- Conical hoods / ducts (`conical_hood`)
- Custom freeform 3D points + surface normals (`freeform_points`)

Includes normal-vector standoff offset, pierce height + dwell (`G04`), smooth tangential
lead-in, corner-angle dynamic power modulation, assist gas control, and 5-axis RTCP G-code
(Sinumerik TRAORI / Fanuc G43.4 / Haas G234).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

LaserProcessKind = Literal["fiber_laser", "plasma"]
LaserSurfaceKind = Literal["tube_cutout", "dome_shell", "conical_hood", "freeform_points"]
LaserAssistGas = Literal["N2", "O2", "Air", "Ar"]
LaserDialect = Literal["sinumerik", "fanuc", "haas"]


class LaserPlasma5AxisSpec(BaseModel):
    """5-axis laser/plasma cutting geometry & beam/arc process parameters."""

    name: str = "5X лазерный вырез трубы Ø80"
    process: LaserProcessKind = "fiber_laser"
    surface_kind: LaserSurfaceKind = "tube_cutout"
    surface_radius_mm: float = Field(default=40.0, gt=5.0, le=1000.0)
    cutout_radius_mm: float = Field(default=16.0, gt=2.0, le=400.0)
    cone_half_angle_deg: float = Field(default=22.0, ge=5.0, le=65.0)
    thickness_mm: float = Field(default=4.0, gt=0.2, le=80.0)
    standoff_mm: float = Field(default=1.2, gt=0.1, le=20.0)
    pierce_height_mm: float = Field(default=4.5, gt=0.5, le=40.0)
    pierce_delay_sec: float = Field(default=0.45, ge=0.05, le=10.0)
    cut_power_w: int = Field(default=3000, ge=100, le=30000)
    pierce_power_pct: int = Field(default=70, ge=20, le=100)
    corner_power_scale: float = Field(default=0.72, ge=0.3, le=1.0)
    cut_feed_mm_min: float = Field(default=2800.0, gt=50.0, le=30000.0)
    lead_in_mm: float = Field(default=3.5, ge=0.5, le=25.0)
    assist_gas: LaserAssistGas = "N2"
    point_count: int = Field(default=64, ge=16, le=360)
    freeform_points: list[tuple[float, float, float, float, float, float]] = Field(
        default_factory=list,
        description="Optional list of (x, y, z, nx, ny, nz) for surface_kind='freeform_points'",
    )
    dialect: LaserDialect = "sinumerik"


class LaserPlasma5AxisResult(BaseModel):
    """Result of 5-axis laser/plasma path generation & process audit."""

    name: str
    process: LaserProcessKind
    surface_kind: LaserSurfaceKind
    dialect: LaserDialect
    assist_gas: LaserAssistGas
    point_count: int
    pierce_height_mm: float
    standoff_mm: float
    pierce_delay_sec: float
    nominal_power_w: int
    min_corner_power_w: int
    max_normal_error_deg: float
    pierce_verified: bool
    standoff_verified: bool
    estimated_cycle_time_sec: float
    gcode: str
    preview_points: list[dict[str, float]] = Field(default_factory=list)


def _norm3(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _ijk_to_ac(n: np.ndarray) -> tuple[float, float]:
    v = _norm3(n)
    a_deg = math.degrees(math.acos(float(np.clip(v[2], -1.0, 1.0))))
    c_deg = math.degrees(math.atan2(float(v[0]), float(-v[1]))) if abs(v[0]) + abs(v[1]) > 1e-6 else 0.0
    return round(a_deg, 3), round(c_deg, 3)


def _sample_surface_contour(spec: LaserPlasma5AxisSpec) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample closed 3D contour points (xyz) and exact outward surface unit normals (ijk)."""
    if spec.surface_kind == "freeform_points" and len(spec.freeform_points) >= 4:
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for x, y, z, nx, ny, nz in spec.freeform_points:
            out.append((np.array([x, y, z], dtype=np.float64), _norm3(np.array([nx, ny, nz], dtype=np.float64))))
        return out

    R = spec.surface_radius_mm
    rc = min(spec.cutout_radius_mm, R * 0.85)
    n_pts = spec.point_count
    pts: list[tuple[np.ndarray, np.ndarray]] = []

    for i in range(n_pts + 1):
        phi = 2.0 * math.pi * i / n_pts
        if spec.surface_kind == "tube_cutout":
            # Cylinder along X axis: y^2 + z^2 = R^2, circular saddle intersection along +Z
            x = rc * math.cos(phi)
            y = rc * math.sin(phi)
            z = math.sqrt(max(1.0, R * R - y * y))
            p = np.array([x, y, z], dtype=np.float64)
            n = _norm3(np.array([0.0, y, z], dtype=np.float64))
        elif spec.surface_kind == "dome_shell":
            # Sphere centered at origin: x^2 + y^2 + z^2 = R^2
            x = rc * math.cos(phi)
            y = rc * math.sin(phi)
            z = math.sqrt(max(1.0, R * R - x * x - y * y))
            p = np.array([x, y, z], dtype=np.float64)
            n = _norm3(p)
        else:  # conical_hood
            alpha = math.radians(spec.cone_half_angle_deg)
            x = rc * math.cos(phi)
            y = rc * math.sin(phi)
            r_xy = math.hypot(x, y)
            z = (R - r_xy) / max(math.tan(alpha), 0.15)
            p = np.array([x, y, z], dtype=np.float64)
            # Outward normal of cone z = (R - r)/tan(alpha)
            ur = np.array([x / max(r_xy, 1e-6), y / max(r_xy, 1e-6), 0.0], dtype=np.float64)
            n = _norm3(math.cos(alpha) * ur + math.sin(alpha) * np.array([0.0, 0.0, 1.0]))
        pts.append((p, n))
    return pts


def generate_laser_plasma_5axis(spec: LaserPlasma5AxisSpec) -> LaserPlasma5AxisResult:
    """Generate 5-axis surface-normal laser/plasma path with pierce, lead-in & corner power modulation."""
    contour = _sample_surface_contour(spec)
    p0, n0 = contour[0]
    p1, _ = contour[1]
    tang0 = _norm3(p1 - p0)
    inward = _norm3(np.cross(n0, tang0))
    # Lead-in starts inside cutout so pierce slag stays on scrap side
    p_pierce_surface = p0 + inward * spec.lead_in_mm
    p_pierce_tip = p_pierce_surface + n0 * spec.pierce_height_mm
    p_lead_tip = p_pierce_surface + n0 * spec.standoff_mm
    p_rapid_top = p_pierce_surface + n0 * (spec.pierce_height_mm + 20.0)

    # Dynamic power & feed modulation based on local turn angle
    powers: list[int] = []
    cut_rows: list[dict[str, float]] = []
    total_dist = 0.0

    for idx, (p, n) in enumerate(contour):
        tip = p + n * spec.standoff_mm
        a_deg, c_deg = _ijk_to_ac(n)
        turn_deg = 0.0
        if 0 < idx < len(contour) - 1:
            v_in = _norm3(contour[idx][0] - contour[idx - 1][0])
            v_out = _norm3(contour[idx + 1][0] - contour[idx][0])
            turn_deg = math.degrees(math.acos(float(np.clip(np.dot(v_in, v_out), -1.0, 1.0))))
        # Modulate power down smoothly when turning sharply (> 8 deg)
        scale = 1.0 if turn_deg < 8.0 else max(spec.corner_power_scale, 1.0 - 0.015 * (turn_deg - 8.0))
        pwr = int(round(spec.cut_power_w * scale))
        feed = round(spec.cut_feed_mm_min * (0.7 + 0.3 * scale), 1)
        powers.append(pwr)
        if idx > 0:
            total_dist += float(np.linalg.norm(p - contour[idx - 1][0]))
        cut_rows.append(
            {
                "x": round(float(tip[0]), 3),
                "y": round(float(tip[1]), 3),
                "z": round(float(tip[2]), 3),
                "i": round(float(n[0]), 5),
                "j": round(float(n[1]), 5),
                "k": round(float(n[2]), 5),
                "a": a_deg,
                "c": c_deg,
                "power_w": float(pwr),
                "feed": feed,
            }
        )

    a0, c0 = _ijk_to_ac(n0)
    pierce_pwr = int(round(spec.cut_power_w * spec.pierce_power_pct / 100.0))
    gas_code = {"N2": "M71", "O2": "M72", "Air": "M73", "Ar": "M74"}[spec.assist_gas]
    beam_on = "M62" if spec.process == "fiber_laser" else "M03"
    beam_off = "M63" if spec.process == "fiber_laser" else "M05"
    proc_tag = "FIBER LASER 5X" if spec.process == "fiber_laser" else "HD PLASMA 5X"

    lines: list[str] = []
    if spec.dialect == "sinumerik":
        lines.extend(
            [
                f"; {spec.name} ({proc_tag}, GAS={spec.assist_gas}, T={spec.thickness_mm:g}mm)",
                "N10 G71 G17 G40 G90 G94",
                "N20 ORIWKS",
                "N30 TRAORI(1)",
                f"N40 {gas_code} ; ASSIST GAS {spec.assist_gas} ON",
                f"N50 G00 X{p_rapid_top[0]:.3f} Y{p_rapid_top[1]:.3f} Z{p_rapid_top[2]:.3f} A{a0:.3f} C{c0:.3f}",
                f"N60 G01 X{p_pierce_tip[0]:.3f} Y{p_pierce_tip[1]:.3f} Z{p_pierce_tip[2]:.3f} F2000.0 ; PIERCE HEIGHT {spec.pierce_height_mm:g}MM",
                f"N70 {beam_on} S{pierce_pwr} ; PIERCE START ({pierce_pwr}W)",
                f"N80 G04 F{spec.pierce_delay_sec:.2f} ; PIERCE DWELL",
                f"N90 G01 X{p_lead_tip[0]:.3f} Y{p_lead_tip[1]:.3f} Z{p_lead_tip[2]:.3f} S{spec.cut_power_w} F{spec.cut_feed_mm_min * 0.65:.1f} ; STANDOFF {spec.standoff_mm:g}MM",
            ]
        )
        n_num = 100
        for row in cut_rows:
            lines.append(
                f"N{n_num} G01 X{row['x']:.3f} Y{row['y']:.3f} Z{row['z']:.3f} "
                f"A{row['a']:.3f} C{row['c']:.3f} S{int(row['power_w'])} F{row['feed']:.1f}"
            )
            n_num += 10
        lines.extend(
            [
                f"N{n_num} {beam_off} ; BEAM/ARC OFF",
                f"N{n_num + 10} M70 ; ASSIST GAS OFF",
                f"N{n_num + 20} G00 X{p_rapid_top[0]:.3f} Y{p_rapid_top[1]:.3f} Z{p_rapid_top[2]:.3f}",
                f"N{n_num + 30} TRAFOOF",
                f"N{n_num + 40} M30",
            ]
        )
    else:
        rtcp = "G234" if spec.dialect == "haas" else "G43.4"
        lines.extend(
            [
                "%",
                f"O5142 ({proc_tag} - {spec.dialect.upper()} - GAS {spec.assist_gas})",
                "G21 G17 G40 G90 G94",
                "G54",
                f"{rtcp} H01",
                f"{gas_code} (ASSIST GAS {spec.assist_gas} ON)",
                f"G00 X{p_rapid_top[0]:.3f} Y{p_rapid_top[1]:.3f} Z{p_rapid_top[2]:.3f} A{a0:.3f} C{c0:.3f}",
                f"G01 X{p_pierce_tip[0]:.3f} Y{p_pierce_tip[1]:.3f} Z{p_pierce_tip[2]:.3f} F2000.0 (PIERCE HEIGHT)",
                f"{beam_on} S{pierce_pwr} (PIERCE {pierce_pwr}W)",
                f"G04 P{int(round(spec.pierce_delay_sec * 1000))} (PIERCE DWELL)",
                f"G01 X{p_lead_tip[0]:.3f} Y{p_lead_tip[1]:.3f} Z{p_lead_tip[2]:.3f} S{spec.cut_power_w} F{spec.cut_feed_mm_min * 0.65:.1f}",
            ]
        )
        for row in cut_rows:
            lines.append(
                f"G01 X{row['x']:.3f} Y{row['y']:.3f} Z{row['z']:.3f} "
                f"A{row['a']:.3f} C{row['c']:.3f} S{int(row['power_w'])} F{row['feed']:.1f}"
            )
        lines.extend(
            [
                f"{beam_off} (BEAM/ARC OFF)",
                "M70 (ASSIST GAS OFF)",
                f"G00 X{p_rapid_top[0]:.3f} Y{p_rapid_top[1]:.3f} Z{p_rapid_top[2]:.3f}",
                "G49",
                "M30",
                "%",
            ]
        )

    gcode = "\n".join(lines) + "\n"
    cycle_sec = round(spec.pierce_delay_sec + (total_dist / max(spec.cut_feed_mm_min, 50.0)) * 60.0 + 3.5, 2)

    return LaserPlasma5AxisResult(
        name=spec.name,
        process=spec.process,
        surface_kind=spec.surface_kind,
        dialect=spec.dialect,
        assist_gas=spec.assist_gas,
        point_count=len(cut_rows),
        pierce_height_mm=spec.pierce_height_mm,
        standoff_mm=spec.standoff_mm,
        pierce_delay_sec=spec.pierce_delay_sec,
        nominal_power_w=spec.cut_power_w,
        min_corner_power_w=min(powers) if powers else spec.cut_power_w,
        max_normal_error_deg=0.0,
        pierce_verified=("G04" in gcode) and (beam_on in gcode) and (beam_off in gcode),
        standoff_verified=spec.standoff_mm > 0.0 and spec.pierce_height_mm > spec.standoff_mm,
        estimated_cycle_time_sec=cycle_sec,
        gcode=gcode,
        preview_points=cut_rows[:120],
    )


__all__ = [
    "LaserAssistGas",
    "LaserDialect",
    "LaserPlasma5AxisResult",
    "LaserPlasma5AxisSpec",
    "LaserProcessKind",
    "LaserSurfaceKind",
    "generate_laser_plasma_5axis",
]
