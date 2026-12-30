"""Cutting Physics Engine: Kienzle Force/Power, Tool Deflection, Altintas SLD & Load Optimization.

Implements closed-form engineering models for CNC milling and turning:
1. Kienzle specific cutting force: kc = kc1.1 * hm^(-mc) * K_gamma * K_wear,
   computing tangential/radial/axial/resultant forces (N), spindle torque (N*m),
   cutting & spindle power (kW), and MRR (cm^3/min).
2. Cantilever endmill/boring-bar static deflection: delta = F_xy * L^3 / (3 * E * I),
   with core-diameter factor, bending stress, safety factor, and tolerance check.
3. Altintas-Budak analytical Stability Lobe Diagram (SLD) for regenerative chatter:
   computes critical axial depth of cut a_lim(n) across spindle RPM, chatter margin,
   and optimal vibration-free "sweet spot" spindle speed.
4. Constant-load / constant-chip-load feed optimization (iMachining / VoluMill style):
   adapts per-segment feedrate to variable radial engagement ae / engagement angle,
   enforcing force, spindle power, torque, and tool-deflection ceilings.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field

from opencam.models.materials import MaterialSpec, get_material

ToolMaterialKind = Literal["carbide", "hss", "cermet", "steel_shank"]
CuttingProcessKind = Literal["milling", "turning"]
MillingModeKind = Literal["climb", "conventional"]
ChatterStatusKind = Literal["stable", "borderline", "chatter_risk"]

# Young's modulus E (MPa = N/mm^2) and allowable bending stress (MPa)
_TOOL_MATERIAL_PROPS: dict[str, tuple[float, float]] = {
    "carbide": (600_000.0, 1800.0),
    "hss": (210_000.0, 1200.0),
    "cermet": (450_000.0, 1400.0),
    "steel_shank": (205_000.0, 800.0),
}


class CuttingPhysicsSpec(BaseModel):
    """Input parameters for Kienzle force, tool deflection, and Altintas SLD analysis."""

    material_key: str = Field(default="steel_45", description="GOST/ISO material key or alias")
    process_kind: CuttingProcessKind = "milling"
    milling_mode: MillingModeKind = "climb"

    tool_diameter_mm: float = Field(default=12.0, gt=0.2, le=500.0)
    flutes: int = Field(default=4, ge=1, le=24)
    overhang_mm: float = Field(default=45.0, gt=2.0, le=600.0)
    core_diameter_ratio: float = Field(default=0.85, gt=0.45, le=1.0)
    tool_material: ToolMaterialKind = "carbide"
    lead_angle_deg: float = Field(default=90.0, gt=10.0, le=95.0)
    rake_angle_deg: float = Field(default=8.0, ge=-15.0, le=28.0)
    wear_factor: float = Field(default=1.05, ge=1.0, le=1.8)

    ap_mm: float = Field(default=4.0, gt=0.05, le=200.0, description="Axial depth of cut ap (mm)")
    ae_mm: float = Field(default=4.8, gt=0.05, le=500.0, description="Radial width of cut ae (mm)")
    vc_m_min: Optional[float] = Field(default=None, gt=1.0, le=3000.0, description="Cutting speed Vc (m/min)")
    rpm: Optional[float] = Field(default=None, gt=50.0, le=60000.0, description="Spindle speed n (rpm)")
    fz_mm: float = Field(default=0.06, gt=0.002, le=2.0, description="Feed per tooth fz (or feed/rev for turning)")

    # Machine & spindle dynamics
    spindle_max_power_kw: float = Field(default=15.0, gt=0.2, le=250.0)
    spindle_max_torque_nm: float = Field(default=95.0, gt=1.0, le=5000.0)
    spindle_max_rpm: float = Field(default=12000.0, gt=500.0, le=60000.0)
    spindle_efficiency: float = Field(default=0.85, gt=0.4, le=0.99)
    spindle_stiffness_n_mm: float = Field(default=45_000.0, gt=1000.0, le=500_000.0)
    natural_freq_hz: Optional[float] = Field(default=None, gt=100.0, le=15000.0)
    damping_ratio: float = Field(default=0.035, gt=0.005, le=0.25)

    # Deflection / SLD chart controls
    max_deflection_mm: float = Field(default=0.025, gt=0.001, le=1.0)
    sld_rpm_min: Optional[float] = Field(default=None, gt=100.0)
    sld_rpm_max: Optional[float] = Field(default=None, gt=500.0)
    sld_points: int = Field(default=96, ge=24, le=240)


class KienzleForceResult(BaseModel):
    """Kienzle cutting force, spindle torque, power, and material removal summary."""

    material_key: str
    gost_grade: str
    iso_group: str
    kc1_1_mpa: float
    mc_exponent: float
    kc_effective_mpa: float
    hm_mm: float
    hmax_mm: float
    engagement_angle_deg: float
    active_flutes_avg: float
    active_flutes_peak: int

    vc_m_min: float
    rpm: float
    feed_mm_min: float
    mrr_cm3_min: float

    fc_avg_n: float
    fc_peak_n: float
    fr_peak_n: float
    fa_peak_n: float
    f_xy_peak_n: float
    f_resultant_peak_n: float

    torque_nm: float
    cutting_power_kw: float
    spindle_power_kw: float
    spindle_power_load_pct: float
    spindle_torque_load_pct: float
    power_ok: bool
    torque_ok: bool


class ToolDeflectionResult(BaseModel):
    """Cantilever tool deflection and bending stress evaluation."""

    tool_material: ToolMaterialKind
    youngs_modulus_mpa: float
    effective_diameter_mm: float
    overhang_mm: float
    moment_of_inertia_mm4: float
    tool_stiffness_n_mm: float
    lateral_force_n: float
    deflection_mm: float
    max_deflection_mm: float
    within_tolerance: bool
    bending_stress_mpa: float
    safety_factor: float


class AltintasSldPoint(BaseModel):
    """Single point on the lower stability lobe envelope a_lim(rpm)."""

    rpm: float
    a_lim_mm: float
    dominant_lobe: int


class AltintasSldResult(BaseModel):
    """Analytical Altintas-Budak regenerative chatter Stability Lobe Diagram."""

    natural_freq_hz: float
    damping_ratio: float
    equivalent_stiffness_n_mm: float
    directional_factor: float
    current_rpm: float
    current_ap_mm: float
    a_lim_min_mm: float
    a_lim_at_rpm_mm: float
    chatter_margin: float
    status: ChatterStatusKind
    sweet_spot_rpm: float
    sweet_spot_ap_mm: float
    lobe_curve: list[AltintasSldPoint] = Field(default_factory=list)


class CuttingPhysicsReport(BaseModel):
    """Unified Kienzle + Deflection + Altintas SLD engineering report."""

    spec: CuttingPhysicsSpec
    kienzle: KienzleForceResult
    deflection: ToolDeflectionResult
    sld: AltintasSldResult
    overall_safe: bool
    warnings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class LoadOptimizationSegment(BaseModel):
    """Single toolpath segment with local radial/axial engagement for constant-load optimization."""

    segment_id: int = Field(ge=0)
    label: str = ""
    length_mm: float = Field(default=20.0, gt=0.1, le=5000.0)
    ae_mm: float = Field(gt=0.05, le=500.0)
    ap_mm: Optional[float] = Field(default=None, gt=0.05, le=200.0)
    engagement_angle_deg: Optional[float] = Field(default=None, gt=1.0, le=180.0)


class LoadOptimizationSpec(BaseModel):
    """Input for iMachining / VoluMill constant-load adaptive feedrate optimization."""

    physics: CuttingPhysicsSpec = Field(default_factory=CuttingPhysicsSpec)
    target_force_n: Optional[float] = Field(default=None, gt=10.0)
    max_power_load_pct: float = Field(default=80.0, gt=10.0, le=100.0)
    max_deflection_mm: Optional[float] = Field(default=None, gt=0.001, le=1.0)
    min_feed_scale: float = Field(default=0.35, gt=0.05, le=1.0)
    max_feed_scale: float = Field(default=2.20, ge=1.0, le=4.0)
    segments: list[LoadOptimizationSegment] = Field(default_factory=list)


class OptimizedSegmentResult(BaseModel):
    """Before/after load and feed comparison for one toolpath segment."""

    segment_id: int
    label: str
    length_mm: float
    ae_mm: float
    engagement_angle_deg: float
    base_feed_mm_min: float
    opt_feed_mm_min: float
    feed_scale: float
    base_force_n: float
    opt_force_n: float
    base_power_kw: float
    opt_power_kw: float
    base_deflection_mm: float
    opt_deflection_mm: float
    limiting_factor: str


class LoadOptimizationResult(BaseModel):
    """Summary of iMachining / VoluMill constant-load feedrate optimization."""

    material_key: str
    gost_grade: str
    target_force_n: float
    base_peak_force_n: float
    opt_peak_force_n: float
    peak_force_reduction_pct: float
    base_force_cv: float
    opt_force_cv: float
    base_cycle_time_s: float
    opt_cycle_time_s: float
    cycle_time_saved_pct: float
    max_deflection_before_mm: float
    max_deflection_after_mm: float
    segments: list[OptimizedSegmentResult] = Field(default_factory=list)


def _resolve_speed_rpm(spec: CuttingPhysicsSpec, mat: MaterialSpec) -> tuple[float, float]:
    """Resolve consistent (Vc m/min, RPM) respecting spindle_max_rpm."""
    d = spec.tool_diameter_mm
    if spec.rpm is not None:
        rpm = min(float(spec.rpm), float(spec.spindle_max_rpm))
        vc = math.pi * d * rpm / 1000.0
        return vc, rpm
    if spec.vc_m_min is not None:
        vc = float(spec.vc_m_min)
    else:
        # Baseline carbide milling Vc = 150 m/min for Steel 45, scaled by material vc_factor
        base_vc = 150.0 if spec.tool_material == "carbide" else (55.0 if spec.tool_material == "hss" else 130.0)
        vc = base_vc * mat.vc_factor
    rpm = (1000.0 * vc) / (math.pi * d)
    if rpm > spec.spindle_max_rpm:
        rpm = float(spec.spindle_max_rpm)
        vc = math.pi * d * rpm / 1000.0
    return vc, rpm


def compute_kienzle_forces(spec: CuttingPhysicsSpec, material: Optional[MaterialSpec] = None) -> KienzleForceResult:
    """Compute Kienzle cutting forces, spindle torque, cutting/spindle power, and MRR."""
    mat = material or get_material(spec.material_key)
    vc, rpm = _resolve_speed_rpm(spec, mat)
    d = spec.tool_diameter_mm
    ae = min(spec.ae_mm, d) if spec.process_kind == "milling" else spec.ae_mm
    ap = spec.ap_mm
    sin_kr = max(0.2, math.sin(math.radians(spec.lead_angle_deg)))

    if spec.process_kind == "turning":
        theta_rad = math.pi / 2.0
        hm = max(0.005, spec.fz_mm * sin_kr)
        hmax = hm
        active_avg = 1.0
        active_peak = 1
        feed_mm_min = spec.fz_mm * rpm
        mrr = (ap * spec.fz_mm * vc)  # mm * mm * m/min = cm^3/min
    else:
        cos_theta = max(-1.0, min(1.0, 1.0 - 2.0 * ae / d))
        theta_rad = max(0.02, math.acos(cos_theta))
        # Exact average chip thickness for radial engagement angle theta
        hm = max(0.005, spec.fz_mm * ((1.0 - cos_theta) / theta_rad) * sin_kr)
        hmax = max(hm, spec.fz_mm * math.sin(min(theta_rad, math.pi / 2.0)) * sin_kr)
        active_avg = spec.flutes * (theta_rad / (2.0 * math.pi))
        active_peak = max(1, int(math.ceil(active_avg)))
        feed_mm_min = spec.fz_mm * spec.flutes * rpm
        mrr = (ap * ae * feed_mm_min) / 1000.0

    # Kienzle correction factors (rake angle reference 6 deg, tool wear)
    k_gamma = max(0.75, min(1.30, 1.0 - 0.01 * (spec.rake_angle_deg - 6.0)))
    kc = mat.kc1_1_mpa * (hm ** (-mat.mc_exponent)) * k_gamma * spec.wear_factor
    kc_peak = mat.kc1_1_mpa * (hmax ** (-mat.mc_exponent)) * k_gamma * spec.wear_factor

    if spec.process_kind == "turning":
        fc_avg = kc * ap * hm
        fc_peak = fc_avg
    else:
        fc_avg = kc * ap * hm * active_avg
        # Peak instantaneous tangential force when maximum number of teeth are engaged near hmax
        fc_peak = max(fc_avg, kc_peak * ap * hmax * (1.0 + 0.35 * max(0, active_peak - 1)))

    fr_peak = fc_peak * mat.radial_force_ratio_kr
    fa_peak = fc_peak * mat.axial_force_ratio_ka
    f_xy_peak = math.hypot(fc_peak, fr_peak)
    f_res_peak = math.sqrt(fc_peak * fc_peak + fr_peak * fr_peak + fa_peak * fa_peak)

    torque_nm = (fc_avg * (d * 0.5)) / 1000.0
    cutting_power_kw = (fc_avg * vc) / 60_000.0
    spindle_power_kw = cutting_power_kw / spec.spindle_efficiency

    power_load_pct = (spindle_power_kw / spec.spindle_max_power_kw) * 100.0
    torque_load_pct = (torque_nm / spec.spindle_max_torque_nm) * 100.0

    return KienzleForceResult(
        material_key=mat.key,
        gost_grade=mat.gost_grade,
        iso_group=mat.iso_group,
        kc1_1_mpa=round(mat.kc1_1_mpa, 2),
        mc_exponent=round(mat.mc_exponent, 4),
        kc_effective_mpa=round(kc, 2),
        hm_mm=round(hm, 5),
        hmax_mm=round(hmax, 5),
        engagement_angle_deg=round(math.degrees(theta_rad), 2),
        active_flutes_avg=round(active_avg, 3),
        active_flutes_peak=active_peak,
        vc_m_min=round(vc, 2),
        rpm=round(rpm, 1),
        feed_mm_min=round(feed_mm_min, 1),
        mrr_cm3_min=round(mrr, 3),
        fc_avg_n=round(fc_avg, 2),
        fc_peak_n=round(fc_peak, 2),
        fr_peak_n=round(fr_peak, 2),
        fa_peak_n=round(fa_peak, 2),
        f_xy_peak_n=round(f_xy_peak, 2),
        f_resultant_peak_n=round(f_res_peak, 2),
        torque_nm=round(torque_nm, 3),
        cutting_power_kw=round(cutting_power_kw, 4),
        spindle_power_kw=round(spindle_power_kw, 4),
        spindle_power_load_pct=round(power_load_pct, 2),
        spindle_torque_load_pct=round(torque_load_pct, 2),
        power_ok=spindle_power_kw <= spec.spindle_max_power_kw,
        torque_ok=torque_nm <= spec.spindle_max_torque_nm,
    )


def compute_tool_deflection(
    spec: CuttingPhysicsSpec,
    lateral_force_n: float,
) -> ToolDeflectionResult:
    """Compute cantilever tool deflection delta = F * L^3 / (3 * E * I) and bending stress."""
    youngs_mpa, allowable_stress_mpa = _TOOL_MATERIAL_PROPS[spec.tool_material]
    d_eff = spec.tool_diameter_mm * spec.core_diameter_ratio
    length = spec.overhang_mm
    inertia_mm4 = (math.pi * (d_eff ** 4)) / 64.0
    stiffness_n_mm = (3.0 * youngs_mpa * inertia_mm4) / (length ** 3)
    deflection_mm = lateral_force_n / stiffness_n_mm
    bending_stress_mpa = (lateral_force_n * length * (d_eff * 0.5)) / inertia_mm4
    safety_factor = allowable_stress_mpa / max(bending_stress_mpa, 1e-6)

    return ToolDeflectionResult(
        tool_material=spec.tool_material,
        youngs_modulus_mpa=youngs_mpa,
        effective_diameter_mm=round(d_eff, 3),
        overhang_mm=round(length, 2),
        moment_of_inertia_mm4=round(inertia_mm4, 4),
        tool_stiffness_n_mm=round(stiffness_n_mm, 2),
        lateral_force_n=round(lateral_force_n, 2),
        deflection_mm=round(deflection_mm, 6),
        max_deflection_mm=round(spec.max_deflection_mm, 4),
        within_tolerance=deflection_mm <= spec.max_deflection_mm,
        bending_stress_mpa=round(bending_stress_mpa, 2),
        safety_factor=round(min(safety_factor, 999.0), 2),
    )


def compute_altintas_sld(
    spec: CuttingPhysicsSpec,
    kienzle: KienzleForceResult,
    deflection: ToolDeflectionResult,
    material: Optional[MaterialSpec] = None,
) -> AltintasSldResult:
    """Compute analytical Altintas-Budak Stability Lobe Diagram (SLD) and chatter sweet-spot."""
    mat = material or get_material(spec.material_key)
    k_tool = deflection.tool_stiffness_n_mm
    k_spindle = spec.spindle_stiffness_n_mm
    k_eq = (k_tool * k_spindle) / (k_tool + k_spindle)

    # Estimate natural frequency from tool/holder assembly if not explicitly supplied
    if spec.natural_freq_hz is not None:
        fn_hz = float(spec.natural_freq_hz)
    else:
        # Realistic empirical modal mass (~0.08..0.35 kg for collet + endmill)
        density_g_cm3 = 14.5 if spec.tool_material == "carbide" else 7.85
        tool_mass_kg = density_g_cm3 * (math.pi * ((spec.tool_diameter_mm * 0.5) ** 2) * spec.overhang_mm) * 1e-6
        modal_mass_kg = max(0.06, min(0.45, 0.12 + 0.35 * tool_mass_kg))
        # k_eq is in N/mm = 1000 N/m
        fn_hz = (1.0 / (2.0 * math.pi)) * math.sqrt((k_eq * 1000.0) / modal_mass_kg)
        fn_hz = max(450.0, min(4200.0, fn_hz))

    zeta = spec.damping_ratio
    d = spec.tool_diameter_mm
    ae = min(spec.ae_mm, d)
    cos_theta = max(-1.0, min(1.0, 1.0 - 2.0 * ae / d))
    theta_rad = max(0.05, math.acos(cos_theta))

    # Entry/exit immersion angles for climb vs conventional milling
    if spec.milling_mode == "climb":
        phi_st = math.pi - theta_rad
        phi_ex = math.pi
    else:
        phi_st = 0.0
        phi_ex = theta_rad

    kr = mat.radial_force_ratio_kr

    def _alpha_primitive(phi: float) -> float:
        return math.cos(2.0 * phi) - 2.0 * kr * phi + kr * math.sin(2.0 * phi)

    alpha_xx = 0.5 * (_alpha_primitive(phi_ex) - _alpha_primitive(phi_st))
    # Oriented cutting stiffness factor (N/mm^2)
    dir_factor = max(0.12, abs(alpha_xx))
    z_eff_factor = (spec.flutes / (2.0 * math.pi)) * dir_factor
    kt = kienzle.kc_effective_mpa

    # Analytical unconditional stability limit: min Re[G] = -1 / (4 * k_eq * zeta * (1 + zeta))
    min_neg_re_g = -1.0 / (4.0 * k_eq * zeta * (1.0 + zeta))
    a_lim_min = max(0.05, -1.0 / (2.0 * kt * z_eff_factor * min_neg_re_g))

    rpm_min = float(spec.sld_rpm_min) if spec.sld_rpm_min else max(500.0, kienzle.rpm * 0.25)
    rpm_max = float(spec.sld_rpm_max) if spec.sld_rpm_max else min(spec.spindle_max_rpm, max(kienzle.rpm * 2.2, rpm_min + 2000.0))
    if rpm_max <= rpm_min + 100.0:
        rpm_max = rpm_min + 2000.0

    # Generate individual lobes k = 0..18 and compute lower envelope over RPM grid
    n_grid = spec.sld_points
    rpm_grid = [rpm_min + (rpm_max - rpm_min) * i / (n_grid - 1) for i in range(n_grid)]
    envelope_ap = [1e9] * n_grid
    envelope_lobe = [0] * n_grid

    # Sweep chatter frequency ratio r = fc / fn from 1.003 to 2.2 (region where Re[G] < 0)
    n_freq = 260
    r_values = [1.003 + (1.20 * (j / (n_freq - 1)) ** 1.35) for j in range(n_freq)]
    lobe_samples: list[tuple[int, list[tuple[float, float]]]] = []

    for k_lobe in range(0, 19):
        pts: list[tuple[float, float]] = []
        for r in r_values:
            denom = (1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2
            re_g = (1.0 - r * r) / (k_eq * denom)
            im_g = (-2.0 * zeta * r) / (k_eq * denom)
            if re_g >= -1e-12:
                continue
            a_lim = -1.0 / (2.0 * kt * z_eff_factor * re_g)
            # Phase angle of G(jw) is in (-pi, -pi/2) for r > 1
            psi = math.atan2(im_g, re_g)
            eps = 3.0 * math.pi + 2.0 * psi  # in (pi, 2*pi)
            fc_hz = r * fn_hz
            rpm_val = (60.0 * fc_hz) / (spec.flutes * (k_lobe + eps / (2.0 * math.pi)))
            if rpm_min * 0.8 <= rpm_val <= rpm_max * 1.2:
                pts.append((rpm_val, min(a_lim, a_lim_min * 12.0)))
        if len(pts) >= 2:
            pts.sort(key=lambda t: t[0])
            lobe_samples.append((k_lobe, pts))

    # Interpolate each lobe onto the uniform RPM grid and take minimum (lower stability envelope)
    for k_lobe, pts in lobe_samples:
        p_idx = 0
        n_pts = len(pts)
        for g_idx, g_rpm in enumerate(rpm_grid):
            if g_rpm < pts[0][0] or g_rpm > pts[-1][0]:
                continue
            while p_idx + 1 < n_pts and pts[p_idx + 1][0] < g_rpm:
                p_idx += 1
            if p_idx + 1 < n_pts:
                x0, y0 = pts[p_idx]
                x1, y1 = pts[p_idx + 1]
                t = (g_rpm - x0) / max(x1 - x0, 1e-9)
                y_interp = y0 + t * (y1 - y0)
                if y_interp < envelope_ap[g_idx]:
                    envelope_ap[g_idx] = y_interp
                    envelope_lobe[g_idx] = k_lobe

    curve: list[AltintasSldPoint] = []
    cap_ap = max(a_lim_min * 8.0, spec.ap_mm * 3.5)
    for g_rpm, g_ap, g_lobe in zip(rpm_grid, envelope_ap, envelope_lobe):
        val = a_lim_min if g_ap > 1e8 else min(g_ap, cap_ap)
        curve.append(AltintasSldPoint(rpm=round(g_rpm, 1), a_lim_mm=round(val, 4), dominant_lobe=g_lobe))

    # Evaluate a_lim at current operating RPM by linear interpolation on envelope
    cur_rpm = kienzle.rpm
    a_lim_cur = a_lim_min
    if cur_rpm <= curve[0].rpm:
        a_lim_cur = curve[0].a_lim_mm
    elif cur_rpm >= curve[-1].rpm:
        a_lim_cur = curve[-1].a_lim_mm
    else:
        for i in range(len(curve) - 1):
            if curve[i].rpm <= cur_rpm <= curve[i + 1].rpm:
                t = (cur_rpm - curve[i].rpm) / max(curve[i + 1].rpm - curve[i].rpm, 1e-9)
                a_lim_cur = curve[i].a_lim_mm + t * (curve[i + 1].a_lim_mm - curve[i].a_lim_mm)
                break

    # Find vibration-free "sweet spot" RPM within +/-35% of operating RPM (preferring higher stability)
    win_lo = max(rpm_min, cur_rpm * 0.65)
    win_hi = min(rpm_max, cur_rpm * 1.35)
    candidates = [pt for pt in curve if win_lo <= pt.rpm <= win_hi] or curve
    best_pt = max(candidates, key=lambda pt: pt.a_lim_mm)

    margin = a_lim_cur / max(spec.ap_mm, 1e-6)
    if margin >= 1.15:
        status: ChatterStatusKind = "stable"
    elif margin >= 0.95:
        status = "borderline"
    else:
        status = "chatter_risk"

    return AltintasSldResult(
        natural_freq_hz=round(fn_hz, 1),
        damping_ratio=round(zeta, 4),
        equivalent_stiffness_n_mm=round(k_eq, 2),
        directional_factor=round(dir_factor, 4),
        current_rpm=round(cur_rpm, 1),
        current_ap_mm=round(spec.ap_mm, 3),
        a_lim_min_mm=round(a_lim_min, 4),
        a_lim_at_rpm_mm=round(a_lim_cur, 4),
        chatter_margin=round(margin, 3),
        status=status,
        sweet_spot_rpm=round(best_pt.rpm, 1),
        sweet_spot_ap_mm=round(best_pt.a_lim_mm, 4),
        lobe_curve=curve,
    )


def analyze_cutting_physics(spec: CuttingPhysicsSpec) -> CuttingPhysicsReport:
    """Run complete Kienzle force/power + tool deflection + Altintas SLD chatter analysis."""
    mat = get_material(spec.material_key)
    kienzle = compute_kienzle_forces(spec, material=mat)
    deflection = compute_tool_deflection(spec, lateral_force_n=kienzle.f_xy_peak_n)
    sld = compute_altintas_sld(spec, kienzle, deflection, material=mat)

    warnings: list[str] = []
    recommendations: list[str] = []

    if not kienzle.power_ok:
        warnings.append(
            f"Превышена мощность шпинделя: {kienzle.spindle_power_kw:.2f} кВт > {spec.spindle_max_power_kw:.2f} кВт."
        )
        recommendations.append("Снизьте глубину ap или подачу fz на 15-25% для возврата в безопасный диапазон мощности.")
    if not kienzle.torque_ok:
        warnings.append(
            f"Превышен крутящий момент шпинделя: {kienzle.torque_nm:.1f} Н*м > {spec.spindle_max_torque_nm:.1f} Н*м."
        )
        recommendations.append("Уменьшите ae/ap или выберите инструмент меньшего диаметра.")
    if not deflection.within_tolerance:
        warnings.append(
            f"Отжим инструмента {deflection.deflection_mm:.4f} мм превышает допуск {deflection.max_deflection_mm:.4f} мм."
        )
        recommendations.append(
            f"Сократите вылет L={spec.overhang_mm:.0f} мм (отжим пропорционален L^3) или уменьшите радиальный съем ae."
        )
    if sld.status == "chatter_risk":
        warnings.append(
            f"Риск автоколебаний (chatter): ap={spec.ap_mm:.2f} мм > критической a_lim={sld.a_lim_at_rpm_mm:.2f} мм при {sld.current_rpm:.0f} об/мин."
        )
        recommendations.append(
            f"Сместите обороты в устойчивый карман SLD: {sld.sweet_spot_rpm:.0f} об/мин (a_lim до {sld.sweet_spot_ap_mm:.2f} мм)."
        )
    elif sld.status == "borderline":
        warnings.append(
            f"Пограничная зона устойчивости SLD (запас {sld.chatter_margin:.2f}x)."
        )
        recommendations.append(
            f"Рекомендуемые оптимальные обороты SLD: {sld.sweet_spot_rpm:.0f} об/мин."
        )

    if not recommendations:
        recommendations.append(
            f"Режим устойчив (запас SLD {sld.chatter_margin:.2f}x, загрузка шпинделя {kienzle.spindle_power_load_pct:.1f}%)."
        )

    overall_safe = (
        kienzle.power_ok
        and kienzle.torque_ok
        and deflection.within_tolerance
        and sld.status != "chatter_risk"
    )

    return CuttingPhysicsReport(
        spec=spec,
        kienzle=kienzle,
        deflection=deflection,
        sld=sld,
        overall_safe=overall_safe,
        warnings=warnings,
        recommendations=recommendations,
    )


def _default_pocket_segments(tool_diameter_mm: float, base_ae_mm: float) -> list[LoadOptimizationSegment]:
    """Representative variable-engagement pocket/contour profile for interactive load optimization."""
    d = tool_diameter_mm
    ae = min(base_ae_mm, d)
    profile = [
        ("Врезание (дуга)", 12.0, min(d * 0.45, ae * 1.1)),
        ("Прямой проход 1", 45.0, max(d * 0.18, ae * 0.55)),
        ("Дорезка стенки", 35.0, max(d * 0.12, ae * 0.35)),
        ("Внутренний угол 90°", 8.0, min(d * 0.92, max(ae * 2.1, d * 0.80))),
        ("Прямой проход 2", 50.0, max(d * 0.20, ae * 0.60)),
        ("Узкий паз (полный обхват)", 18.0, d),
        ("Выход из паза", 28.0, max(d * 0.15, ae * 0.42)),
        ("Внутренний угол R", 10.0, min(d * 0.88, max(ae * 1.9, d * 0.75))),
        ("Чистовой подбор", 40.0, max(d * 0.10, ae * 0.28)),
        ("Выход (отвод)", 14.0, max(d * 0.08, ae * 0.20)),
    ]
    return [
        LoadOptimizationSegment(segment_id=idx + 1, label=lbl, length_mm=length, ae_mm=round(seg_ae, 3))
        for idx, (lbl, length, seg_ae) in enumerate(profile)
    ]


def optimize_feed_constant_load(req: LoadOptimizationSpec) -> LoadOptimizationResult:
    """Optimize per-segment feedrate to maintain constant cutting load (iMachining / VoluMill style)."""
    phys = req.physics
    mat = get_material(phys.material_key)
    base_kienzle = compute_kienzle_forces(phys, material=mat)
    segments_in = req.segments or _default_pocket_segments(phys.tool_diameter_mm, phys.ae_mm)

    target_force_n = float(req.target_force_n) if req.target_force_n is not None else max(50.0, base_kienzle.f_xy_peak_n * 0.95)
    max_power_kw = phys.spindle_max_power_kw * (req.max_power_load_pct / 100.0)
    max_defl_mm = float(req.max_deflection_mm) if req.max_deflection_mm is not None else phys.max_deflection_mm

    out_segments: list[OptimizedSegmentResult] = []
    base_forces: list[float] = []
    opt_forces: list[float] = []
    base_time_s = 0.0
    opt_time_s = 0.0
    max_defl_before = 0.0
    max_defl_after = 0.0

    for seg in segments_in:
        seg_ap = seg.ap_mm if seg.ap_mm is not None else phys.ap_mm
        if seg.engagement_angle_deg is not None:
            theta_rad = math.radians(max(1.0, min(180.0, seg.engagement_angle_deg)))
            seg_ae = max(0.05, min(phys.tool_diameter_mm, phys.tool_diameter_mm * 0.5 * (1.0 - math.cos(theta_rad))))
        else:
            seg_ae = min(seg.ae_mm, phys.tool_diameter_mm)

        seg_spec_base = phys.model_copy(update={"ae_mm": seg_ae, "ap_mm": seg_ap})
        k_base = compute_kienzle_forces(seg_spec_base, material=mat)
        d_base = compute_tool_deflection(seg_spec_base, lateral_force_n=k_base.f_xy_peak_n)

        # Solve optimal scale s = fz_opt / fz_base using Kienzle power law: F ~ fz^(1 - mc)
        exp = max(0.35, 1.0 - mat.mc_exponent)
        scale_force = (target_force_n / max(k_base.f_xy_peak_n, 1e-6)) ** (1.0 / exp)
        scale_power = (max_power_kw / max(k_base.spindle_power_kw, 1e-6)) ** (1.0 / exp)
        scale_torque = (phys.spindle_max_torque_nm * 0.90 / max(k_base.torque_nm, 1e-6)) ** (1.0 / exp)
        scale_defl = (max_defl_mm / max(d_base.deflection_mm, 1e-9)) ** (1.0 / exp)

        # Chip-thinning boost cap on light engagement
        hm_ratio = base_kienzle.hm_mm / max(k_base.hm_mm, 1e-5)
        scale_chip = max(req.min_feed_scale, min(req.max_feed_scale, hm_ratio))

        candidates = [
            ("force", scale_force),
            ("power", scale_power),
            ("torque", scale_torque),
            ("deflection", scale_defl),
            ("chip_thinning_cap", min(req.max_feed_scale, max(1.0, scale_chip * 1.15))),
        ]
        limiting_factor, raw_scale = min(candidates, key=lambda item: item[1])
        final_scale = max(req.min_feed_scale, min(req.max_feed_scale, raw_scale))
        if final_scale <= req.min_feed_scale + 1e-6:
            limiting_factor = f"{limiting_factor}_min_clamp"
        elif final_scale >= req.max_feed_scale - 1e-6:
            limiting_factor = "max_feed_clamp"

        seg_spec_opt = seg_spec_base.model_copy(update={"fz_mm": phys.fz_mm * final_scale})
        k_opt = compute_kienzle_forces(seg_spec_opt, material=mat)
        d_opt = compute_tool_deflection(seg_spec_opt, lateral_force_n=k_opt.f_xy_peak_n)

        base_forces.append(k_base.f_xy_peak_n)
        opt_forces.append(k_opt.f_xy_peak_n)
        base_time_s += (seg.length_mm / max(k_base.feed_mm_min, 1.0)) * 60.0
        opt_time_s += (seg.length_mm / max(k_opt.feed_mm_min, 1.0)) * 60.0
        max_defl_before = max(max_defl_before, d_base.deflection_mm)
        max_defl_after = max(max_defl_after, d_opt.deflection_mm)

        out_segments.append(
            OptimizedSegmentResult(
                segment_id=seg.segment_id,
                label=seg.label or f"Сегмент {seg.segment_id}",
                length_mm=round(seg.length_mm, 2),
                ae_mm=round(seg_ae, 3),
                engagement_angle_deg=k_base.engagement_angle_deg,
                base_feed_mm_min=k_base.feed_mm_min,
                opt_feed_mm_min=k_opt.feed_mm_min,
                feed_scale=round(final_scale, 3),
                base_force_n=k_base.f_xy_peak_n,
                opt_force_n=k_opt.f_xy_peak_n,
                base_power_kw=k_base.spindle_power_kw,
                opt_power_kw=k_opt.spindle_power_kw,
                base_deflection_mm=d_base.deflection_mm,
                opt_deflection_mm=d_opt.deflection_mm,
                limiting_factor=limiting_factor,
            )
        )

    def _cv(vals: list[float]) -> float:
        if not vals:
            return 0.0
        mean = sum(vals) / len(vals)
        if mean <= 1e-9:
            return 0.0
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        return math.sqrt(var) / mean

    base_peak = max(base_forces) if base_forces else 0.0
    opt_peak = max(opt_forces) if opt_forces else 0.0
    peak_red_pct = ((base_peak - opt_peak) / base_peak * 100.0) if base_peak > 1e-6 else 0.0
    time_saved_pct = ((base_time_s - opt_time_s) / base_time_s * 100.0) if base_time_s > 1e-6 else 0.0

    return LoadOptimizationResult(
        material_key=mat.key,
        gost_grade=mat.gost_grade,
        target_force_n=round(target_force_n, 2),
        base_peak_force_n=round(base_peak, 2),
        opt_peak_force_n=round(opt_peak, 2),
        peak_force_reduction_pct=round(peak_red_pct, 2),
        base_force_cv=round(_cv(base_forces), 4),
        opt_force_cv=round(_cv(opt_forces), 4),
        base_cycle_time_s=round(base_time_s, 3),
        opt_cycle_time_s=round(opt_time_s, 3),
        cycle_time_saved_pct=round(time_saved_pct, 2),
        max_deflection_before_mm=round(max_defl_before, 6),
        max_deflection_after_mm=round(max_defl_after, 6),
        segments=out_segments,
    )
