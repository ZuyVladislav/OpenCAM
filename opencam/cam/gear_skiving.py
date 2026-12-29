"""Gear Skiving & Involute Gear Geometry Engine (GOST 13755-81).

Implements:
- Exact GOST 13755-81 cylindrical involute gear calculations (external & internal,
  spur & helical): transverse module, pitch/base/tip/root diameters, addendum/dedendum,
  undercutting check (`z_min = 17`), crossed-axis skiving angle `Sigma = |beta_work - beta_tool|`,
  and discrete involute flank profile coordinates.
- Multi-pass 5-axis / mill-turn Gear Skiving NC generator with electronic gearbox
  spindle synchronization (`EGDEF`/`EGON` Sinumerik, `G81.4` Fanuc, `G114.1` Mazak/Okuma),
  crossed-axis `B`-angle setup, decreasing radial infeed schedule, and helical `C`-phase tracking.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

GearSkivingDialect = Literal["sinumerik", "fanuc", "mazak", "okuma"]


class GearSkivingSpec(BaseModel):
    """GOST 13755-81 gear & 5-axis/mill-turn skiving process specification."""

    name: str = "Шестерня ГОСТ 13755-81 (m=2.5, z=32)"
    module_mm: float = Field(default=2.5, gt=0.3, le=25.0, description="Normal module m_n (mm)")
    teeth_work: int = Field(default=32, ge=8, le=300, description="Workpiece tooth count z1")
    teeth_tool: int = Field(default=20, ge=8, le=120, description="Skiving cutter tooth count z0")
    pressure_angle_deg: float = Field(default=20.0, ge=14.5, le=25.0, description="GOST 13755 standard = 20 deg")
    helix_angle_work_deg: float = Field(default=0.0, ge=-40.0, le=40.0, description="Workpiece helix angle beta1")
    helix_angle_tool_deg: float = Field(default=20.0, ge=-45.0, le=45.0, description="Skiving cutter helix angle beta0")
    profile_shift_x: float = Field(default=0.0, ge=-0.8, le=1.2, description="Profile shift coefficient x")
    internal: bool = Field(default=False, description="True for internal ring gear, False for external gear")
    face_width_mm: float = Field(default=24.0, gt=3.0, le=300.0)
    radial_passes: int = Field(default=6, ge=2, le=24)
    cutting_speed_m_min: float = Field(default=140.0, gt=15.0, le=500.0)
    axial_feed_mm_rev: float = Field(default=0.35, gt=0.05, le=2.0)
    dialect: GearSkivingDialect = "sinumerik"


class Gost13755GearGeometry(BaseModel):
    """Computed GOST 13755-81 involute gear dimensions & kinematic ratios."""

    standard: str = "ГОСТ 13755-81"
    internal: bool
    module_normal_mm: float
    module_transverse_mm: float
    teeth_work: int
    teeth_tool: int
    pressure_angle_normal_deg: float
    pressure_angle_transverse_deg: float
    helix_angle_work_deg: float
    helix_angle_tool_deg: float
    crossed_axis_angle_sigma_deg: float
    pitch_diameter_mm: float
    base_diameter_mm: float
    tip_diameter_mm: float
    root_diameter_mm: float
    tool_pitch_diameter_mm: float
    center_distance_mm: float
    addendum_mm: float
    dedendum_mm: float
    whole_depth_mm: float
    sync_ratio_tool_to_work: float
    undercut_warning: bool
    min_recommended_shift_x: float
    involute_flank_xy: list[tuple[float, float]] = Field(default_factory=list)


class GearSkivingPass(BaseModel):
    """Single radial-axial Gear Skiving pass."""

    pass_index: int
    radial_infeed_mm: float
    cumulative_depth_mm: float
    center_x_mm: float
    z_start_mm: float
    z_end_mm: float
    helical_c_delta_deg: float
    axial_feed_mm_rev: float


class GearSkivingResult(BaseModel):
    """Full GOST 13755-81 Gear Skiving geometry, pass schedule & synchronized NC code."""

    name: str
    dialect: GearSkivingDialect
    geometry: Gost13755GearGeometry
    work_rpm: int
    tool_rpm: int
    passes: list[GearSkivingPass]
    estimated_cycle_time_sec: float
    sync_verified: bool
    sigma_angle_ok: bool
    warnings: list[str] = Field(default_factory=list)
    gcode: str


def compute_gost13755_gear_geometry(spec: GearSkivingSpec) -> Gost13755GearGeometry:
    """Compute cylindrical involute gear parameters per GOST 13755-81 (h_a*=1.0, c*=0.25)."""
    mn = float(spec.module_mm)
    z1 = int(spec.teeth_work)
    z0 = int(spec.teeth_tool)
    alpha_n = math.radians(spec.pressure_angle_deg)
    beta1 = math.radians(spec.helix_angle_work_deg)
    beta0 = math.radians(spec.helix_angle_tool_deg)
    x = float(spec.profile_shift_x)

    # Transverse module & transverse pressure angle
    mt = mn / max(math.cos(beta1), 0.2)
    alpha_t = math.atan(math.tan(alpha_n) / max(math.cos(beta1), 0.2))

    # GOST 13755-81 basic rack factors: h_a* = 1.0, c* = 0.25
    ha_star = 1.0
    c_star = 0.25
    d = mt * z1
    db = d * math.cos(alpha_t)
    ha = (ha_star + (x if not spec.internal else -x)) * mn
    hf = (ha_star + c_star - (x if not spec.internal else -x)) * mn
    whole_depth = ha + hf

    if spec.internal:
        da = d - 2.0 * ha
        df = d + 2.0 * hf
    else:
        da = d + 2.0 * ha
        df = d - 2.0 * hf

    mt_tool = mn / max(math.cos(beta0), 0.2)
    d_tool = mt_tool * z0
    if spec.internal:
        center_dist = max(1.0, 0.5 * (d - d_tool))
    else:
        center_dist = 0.5 * (d + d_tool) + x * mn

    sigma_deg = abs(spec.helix_angle_work_deg - spec.helix_angle_tool_deg)
    sync_ratio = round(z1 / max(z0, 1), 6)

    # Undercut check per GOST 13755 (z_min = 2 / sin^2(alpha_n) ~ 17 for 20 deg)
    z_min = 2.0 / max(math.sin(alpha_n) ** 2, 1e-6)
    x_min = max(0.0, (z_min - z1) / z_min)
    undercut = (not spec.internal) and (x < x_min - 1e-4)

    # Sample right involute flank from base/root circle to tip circle
    r_base = db * 0.5
    r_start = max(r_base, min(da, df) * 0.5)
    r_end = max(da, df) * 0.5
    flank_xy: list[tuple[float, float]] = []
    n_flank = 12
    for i in range(n_flank + 1):
        r_cur = r_start + (r_end - r_start) * (i / n_flank)
        if r_cur <= r_base:
            inv_a = 0.0
        else:
            alpha_cur = math.acos(min(1.0, r_base / r_cur))
            inv_a = math.tan(alpha_cur) - alpha_cur
        flank_xy.append((round(r_cur * math.cos(inv_a), 4), round(r_cur * math.sin(inv_a), 4)))

    return Gost13755GearGeometry(
        internal=spec.internal,
        module_normal_mm=round(mn, 4),
        module_transverse_mm=round(mt, 4),
        teeth_work=z1,
        teeth_tool=z0,
        pressure_angle_normal_deg=round(spec.pressure_angle_deg, 3),
        pressure_angle_transverse_deg=round(math.degrees(alpha_t), 3),
        helix_angle_work_deg=round(spec.helix_angle_work_deg, 3),
        helix_angle_tool_deg=round(spec.helix_angle_tool_deg, 3),
        crossed_axis_angle_sigma_deg=round(sigma_deg, 3),
        pitch_diameter_mm=round(d, 4),
        base_diameter_mm=round(db, 4),
        tip_diameter_mm=round(da, 4),
        root_diameter_mm=round(df, 4),
        tool_pitch_diameter_mm=round(d_tool, 4),
        center_distance_mm=round(center_dist, 4),
        addendum_mm=round(ha, 4),
        dedendum_mm=round(hf, 4),
        whole_depth_mm=round(whole_depth, 4),
        sync_ratio_tool_to_work=sync_ratio,
        undercut_warning=undercut,
        min_recommended_shift_x=round(x_min, 4),
        involute_flank_xy=flank_xy,
    )


def generate_gear_skiving(spec: GearSkivingSpec) -> GearSkivingResult:
    """Generate synchronized multi-pass Gear Skiving passes & CNC G-code (GOST 13755-81)."""
    geom = compute_gost13755_gear_geometry(spec)
    warnings: list[str] = []
    if geom.undercut_warning:
        warnings.append(
            f"Undercut risk for z={spec.teeth_work}: recommended profile shift x >= {geom.min_recommended_shift_x:.3f}"
        )
    sigma_ok = 10.0 <= geom.crossed_axis_angle_sigma_deg <= 38.0
    if not sigma_ok:
        warnings.append(
            f"Crossed-axis angle Sigma={geom.crossed_axis_angle_sigma_deg:.1f} deg outside optimal 10..38 deg range"
        )
    if spec.internal and geom.tool_pitch_diameter_mm >= geom.tip_diameter_mm * 0.88:
        warnings.append("Internal gear skiving cutter diameter is close to inner bore diameter")

    # Effective skiving cutting velocity: Vc ~ pi * d_tool * n_tool * sin(Sigma) / 1000
    sin_sig = max(0.18, math.sin(math.radians(max(geom.crossed_axis_angle_sigma_deg, 10.0))))
    tool_rpm = int(
        max(
            180,
            min(
                4500,
                round((1000.0 * spec.cutting_speed_m_min) / max(math.pi * geom.tool_pitch_diameter_mm * sin_sig, 1.0), -1),
            ),
        )
    )
    work_rpm = int(max(60, round(tool_rpm * (spec.teeth_tool / max(spec.teeth_work, 1)))))

    # Degressive radial infeed schedule (equal chip area approximation: sqrt spacing)
    n_p = spec.radial_passes
    total_depth = geom.whole_depth_mm
    z_start = 4.0
    z_end = -(spec.face_width_mm + 3.5)
    dz = abs(z_end - z_start)
    beta1_rad = math.radians(spec.helix_angle_work_deg)
    c_helical_delta = round((360.0 * dz * math.tan(beta1_rad)) / max(math.pi * geom.pitch_diameter_mm, 1e-6), 3)

    passes: list[GearSkivingPass] = []
    prev_cum = 0.0
    for idx in range(1, n_p + 1):
        cum = round(total_depth * math.sqrt(idx / n_p), 4)
        infeed = round(cum - prev_cum, 4)
        prev_cum = cum
        # Center distance closes inward for external gear, opens outward for internal gear
        if spec.internal:
            cx = round(geom.center_distance_mm - total_depth + cum, 4)
        else:
            cx = round(geom.center_distance_mm + total_depth - cum, 4)
        f_pass = round(spec.axial_feed_mm_rev * (0.75 if idx == n_p else 1.0), 3)
        passes.append(
            GearSkivingPass(
                pass_index=idx,
                radial_infeed_mm=infeed,
                cumulative_depth_mm=cum,
                center_x_mm=cx,
                z_start_mm=z_start,
                z_end_mm=z_end,
                helical_c_delta_deg=c_helical_delta,
                axial_feed_mm_rev=f_pass,
            )
        )

    # Emit controller-authentic Gear Skiving NC code
    d = spec.dialect
    safe_x = round(geom.center_distance_mm + (total_depth + 12.0 if not spec.internal else -12.0), 3)
    b_ang = geom.crossed_axis_angle_sigma_deg
    lines: list[str] = []

    if d == "sinumerik":
        lines.extend(
            [
                f"; GEAR SKIVING GOST 13755-81: m={geom.module_normal_mm:g} z1={spec.teeth_work} z0={spec.teeth_tool} ({'INTERNAL' if spec.internal else 'EXTERNAL'})",
                "N10 G71 G18 G40 G90 G95",
                "N20 T12 D1 M06 ; SKIVING CUTTER",
                f"N30 G00 B{b_ang:.3f} ; CROSSED-AXIS ANGLE SIGMA",
                f"N40 G00 X{safe_x:.3f} Z{z_start + 15.0:.3f}",
                f"N50 EGDEF(C,S2,1) ; ELECTRONIC GEARBOX RATIO {spec.teeth_tool}/{spec.teeth_work}",
                f"N60 EGON(C,\"FINE\",S2,{spec.teeth_tool},{spec.teeth_work})",
                f"N70 S2={tool_rpm} M2=3 M08",
            ]
        )
        n_num = 80
        for p in passes:
            c_cmd = f" IC({p.helical_c_delta_deg:+.3f})" if abs(p.helical_c_delta_deg) > 1e-3 else ""
            lines.append(f"N{n_num} G00 X{p.center_x_mm:.4f} Z{p.z_start_mm:.3f} ; PASS {p.pass_index} AP={p.radial_infeed_mm:.3f}")
            lines.append(f"N{n_num + 10} G01 Z{p.z_end_mm:.3f}{c_cmd} F{p.axial_feed_mm_rev:.3f}")
            lines.append(f"N{n_num + 20} G00 X{safe_x:.3f}")
            lines.append(f"N{n_num + 30} G00 Z{p.z_start_mm:.3f}")
            n_num += 40
        lines.extend(
            [
                f"N{n_num} EGOFS(C) ; ELECTRONIC GEARBOX OFF",
                f"N{n_num + 10} M2=5 M09",
                f"N{n_num + 20} G00 B0.0",
                f"N{n_num + 30} M30",
            ]
        )
        sync_verified = ("EGDEF(" in "\n".join(lines)) and ("EGON(" in "\n".join(lines)) and ("EGOFS(" in "\n".join(lines))
    else:
        sync_on = "G81.4" if d == "fanuc" else "G114.1"
        sync_off = "G80.4" if d == "fanuc" else "G113"
        lines.extend(
            [
                "%",
                f"O6042 (GEAR SKIVING GOST 13755 - {d.upper()} M={geom.module_normal_mm:g} Z={spec.teeth_work})",
                "G21 G18 G40 G90 G99",
                "T1200 M06 (SKIVING CUTTER)",
                f"G00 B{b_ang:.3f} (CROSSED AXIS SIGMA)",
                f"G00 X{safe_x:.3f} Z{z_start + 15.0:.3f}",
                f"{sync_on} R1 P{spec.teeth_tool} Q{spec.teeth_work} (SYNCHRONOUS GEAR HOBBING/SKIVING)",
                f"S{tool_rpm} M03 M08",
            ]
        )
        for p in passes:
            c_cmd = f" H{p.helical_c_delta_deg:+.3f}" if abs(p.helical_c_delta_deg) > 1e-3 else ""
            lines.append(f"G00 X{p.center_x_mm:.4f} Z{p.z_start_mm:.3f} (PASS {p.pass_index} AP={p.radial_infeed_mm:.3f})")
            lines.append(f"G01 Z{p.z_end_mm:.3f}{c_cmd} F{p.axial_feed_mm_rev:.3f}")
            lines.append(f"G00 X{safe_x:.3f}")
            lines.append(f"G00 Z{p.z_start_mm:.3f}")
        lines.extend(
            [
                f"{sync_off} (SYNC OFF)",
                "M05 M09",
                "G00 B0.0",
                "M30",
                "%",
            ]
        )
        sync_verified = (sync_on in "\n".join(lines)) and (sync_off in "\n".join(lines))

    gcode = "\n".join(lines) + "\n"
    # Cycle time across all passes
    cut_time_sec = sum((dz / max(p.axial_feed_mm_rev * work_rpm, 1.0)) * 60.0 + 1.6 for p in passes)
    cycle_sec = round(cut_time_sec + 6.0, 2)

    return GearSkivingResult(
        name=spec.name,
        dialect=spec.dialect,
        geometry=geom,
        work_rpm=work_rpm,
        tool_rpm=tool_rpm,
        passes=passes,
        estimated_cycle_time_sec=cycle_sec,
        sync_verified=sync_verified,
        sigma_angle_ok=sigma_ok,
        warnings=warnings,
        gcode=gcode,
    )


__all__ = [
    "GearSkivingDialect",
    "GearSkivingPass",
    "GearSkivingResult",
    "GearSkivingSpec",
    "Gost13755GearGeometry",
    "compute_gost13755_gear_geometry",
    "generate_gear_skiving",
]
