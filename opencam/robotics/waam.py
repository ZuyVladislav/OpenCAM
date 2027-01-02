"""WAAM / DED 5-Axis Additive Deposition: Analytical Thermal Interpass Control & Support-Free Overhang Tilt.

Implements:
1. Analytical layer-by-layer thermal model:
   - Linear heat input: Q = eta * U * I / v  (J/mm)
   - Effective thermal mass of active deposit + thermally coupled wall/substrate zone
   - Coupled radiation (Stefan-Boltzmann eps * sigma * A * (T^4 - T_amb^4)), natural/forced
     convection (h_conv * A * (T - T_amb)), and substrate conduction cooling
   - Automatic cooling dwell insertion (`G04 P..` for 5X CNC DED, `WAIT SEC` / `WaitTime` for robots)
     whenever predicted interlayer temperature `T_interpass_C > max_interpass_temp_C`.
2. Critical overhang detection & automatic 5-axis tilt / positioner reorientation:
   - Detects `overhang_deg > max_overhang_deg` from wall flare angle or per-layer radial profile
   - Automatically tilts deposition head and/or 2-axis rotary positioner so effective melt-pool
     gravity overhang stays within `<= max_overhang_deg` for support-free 5X additive printing.
3. Verified 5-axis CNC WAAM/DED G-code emission (`G43.4` Fanuc/Haas or `TRAORI` Sinumerik)
   with explicit `G04 P..` cooling pauses and ISO-6983 audit.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opencam.postprocessors.iso_verifier import verify_iso6983

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 * K^4)

WaamAlloyKey = Literal[
    "steel_er70s6",
    "stainless_316l",
    "ti6al4v",
    "inconel_718",
    "al_5356",
]

WaamCncDialect = Literal["fanuc", "haas", "sinumerik"]


class WaamAlloyThermalProps(BaseModel):
    """Thermophysical properties of wire/powder feedstock alloy."""

    key: WaamAlloyKey
    name: str
    density_kg_m3: float
    specific_heat_j_kg_k: float
    conductivity_w_m_k: float
    emissivity: float
    solidus_c: float
    default_max_interpass_c: float


WAAM_ALLOYS: dict[str, WaamAlloyThermalProps] = {
    "steel_er70s6": WaamAlloyThermalProps(
        key="steel_er70s6",
        name="Сталь Св-08Г2С / ER70S-6",
        density_kg_m3=7850.0,
        specific_heat_j_kg_k=520.0,
        conductivity_w_m_k=42.0,
        emissivity=0.45,
        solidus_c=1450.0,
        default_max_interpass_c=250.0,
    ),
    "stainless_316l": WaamAlloyThermalProps(
        key="stainless_316l",
        name="Нержавейка 03Х17Н14М3 / ER316L",
        density_kg_m3=7990.0,
        specific_heat_j_kg_k=500.0,
        conductivity_w_m_k=16.5,
        emissivity=0.38,
        solidus_c=1375.0,
        default_max_interpass_c=200.0,
    ),
    "ti6al4v": WaamAlloyThermalProps(
        key="ti6al4v",
        name="Титан ВТ6 / Ti-6Al-4V",
        density_kg_m3=4430.0,
        specific_heat_j_kg_k=560.0,
        conductivity_w_m_k=7.2,
        emissivity=0.42,
        solidus_c=1605.0,
        default_max_interpass_c=220.0,
    ),
    "inconel_718": WaamAlloyThermalProps(
        key="inconel_718",
        name="Жаропрочный ХН73МБТЮ / Inconel 718",
        density_kg_m3=8190.0,
        specific_heat_j_kg_k=460.0,
        conductivity_w_m_k=13.4,
        emissivity=0.44,
        solidus_c=1260.0,
        default_max_interpass_c=240.0,
    ),
    "al_5356": WaamAlloyThermalProps(
        key="al_5356",
        name="Алюминий АМг5 / ER5356",
        density_kg_m3=2660.0,
        specific_heat_j_kg_k=904.0,
        conductivity_w_m_k=117.0,
        emissivity=0.22,
        solidus_c=571.0,
        default_max_interpass_c=150.0,
    ),
}


class WaamThermalOverhangSpec(BaseModel):
    """Input configuration for WAAM/DED thermal interpass control and 5X overhang compensation."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = "WAAM 5X Наплавка (тепловой контроль + нависания)"
    alloy: WaamAlloyKey = "steel_er70s6"
    layers: int = Field(default=8, ge=1, le=80)
    layer_height_mm: float = Field(default=2.2, gt=0.2, le=12.0)
    bead_width_mm: float = Field(default=5.5, gt=0.5, le=25.0)
    base_radius_mm: float = Field(default=45.0, gt=5.0, le=500.0)
    # Process electrical / thermal parameters: Q = eta * U * I / v
    arc_voltage_v: float = Field(default=22.5, gt=5.0, le=60.0)
    arc_current_a: float = Field(default=185.0, gt=20.0, le=600.0)
    thermal_efficiency_eta: float = Field(default=0.80, gt=0.1, le=1.0)
    travel_speed_mm_s: float = Field(default=8.0, gt=0.5, le=80.0)
    ambient_temp_c: float = Field(default=25.0, ge=-10.0, le=80.0)
    preheat_temp_c: float = Field(default=40.0, ge=0.0, le=450.0)
    convection_h_w_m2_k: float = Field(default=22.0, gt=2.0, le=200.0)
    max_interpass_temp_c: float = Field(default=250.0, ge=50.0, le=900.0)
    base_interlayer_dwell_sec: float = Field(default=2.0, ge=0.0, le=120.0)
    max_cooling_dwell_sec: float = Field(default=240.0, ge=5.0, le=900.0)
    # Overhang geometry & 5X support-free reorientation
    wall_flare_angle_deg: float = Field(
        default=0.0,
        ge=0.0,
        le=75.0,
        description="Outward wall flare angle from vertical (0 = vertical cylinder, >max_overhang_deg triggers 5X tilt)",
    )
    overhang_profile_deg: Optional[list[float]] = Field(
        default=None,
        description="Optional explicit per-layer overhang angles in degrees",
    )
    max_overhang_deg: float = Field(default=25.0, ge=5.0, le=60.0)
    auto_5x_overhang_tilt: bool = True
    max_head_tilt_deg: float = Field(default=65.0, ge=10.0, le=85.0)
    use_positioner_tilt: bool = True
    # 5X CNC G-code emission dialect
    cnc_dialect: WaamCncDialect = "fanuc"
    segments_per_layer: int = Field(default=16, ge=6, le=72)

    @model_validator(mode="after")
    def _validate_waam_overhang_profile(self) -> WaamThermalOverhangSpec:
        if self.overhang_profile_deg is not None:
            if len(self.overhang_profile_deg) > 200:
                raise ValueError("overhang_profile_deg exceeds maximum length (200)")
            for idx_a, ang in enumerate(self.overhang_profile_deg):
                f_ang = float(ang)
                if not math.isfinite(f_ang) or not (0.0 <= f_ang <= 75.0):
                    raise ValueError(
                        f"overhang_profile_deg[{idx_a}]={ang} must be a finite angle in [0.0, 75.0] deg"
                    )
        return self


class WaamLayerThermalState(BaseModel):
    """Per-layer thermal, cooling dwell, and 5X overhang reorientation state."""

    layer_index: int
    z_mm: float
    radius_mm: float
    bead_length_mm: float
    layer_mass_g: float
    heat_input_j_mm: float
    t_start_c: float
    t_peak_c: float
    t_interpass_before_dwell_c: float
    t_interpass_c: float
    dwell_inserted_sec: float
    dwell_auto_triggered: bool
    overhang_deg: float
    overhang_exceeded: bool
    tilt_applied_deg: float
    positioner_tilt_deg: float
    effective_overhang_deg: float
    support_free_ok: bool


class WaamThermalOverhangResult(BaseModel):
    """Complete WAAM/DED 5-axis thermal & overhang planning report + verified 5X G-code."""

    name: str
    alloy: WaamAlloyKey
    alloy_name: str
    cnc_dialect: WaamCncDialect
    heat_input_j_mm: float
    heat_input_kj_mm: float
    max_interpass_temp_c: float
    peak_temp_c: float
    max_interpass_before_dwell_c: float
    max_interpass_after_dwell_c: float
    interpass_controlled_ok: bool
    auto_dwell_layers_count: int
    total_cooling_dwell_sec: float
    total_deposition_time_sec: float
    total_cycle_time_sec: float
    total_mass_g: float
    max_overhang_deg: float
    max_detected_overhang_deg: float
    overhang_layers_detected: int
    overhang_layers_compensated: int
    max_5x_tilt_applied_deg: float
    support_free_ok: bool
    iso_valid: bool
    iso_errors: list[str] = Field(default_factory=list)
    gcode: str
    layers: list[WaamLayerThermalState] = Field(default_factory=list)


def _cool_step(
    t_c: float,
    *,
    dt_sec: float,
    t_amb_c: float,
    t_sub_c: float,
    c_eff_j_k: float,
    area_surf_m2: float,
    area_base_m2: float,
    wall_height_m: float,
    emissivity: float,
    h_conv: float,
    k_cond: float,
) -> float:
    """Single explicit RK2 cooling step combining radiation, convection & substrate conduction."""

    def _dT_dt(temp_c: float) -> float:
        tk = max(273.15, temp_c + 273.15)
        tk_amb = t_amb_c + 273.15
        q_conv = h_conv * area_surf_m2 * (temp_c - t_amb_c)
        q_rad = emissivity * STEFAN_BOLTZMANN * area_surf_m2 * (tk**4 - tk_amb**4)
        # Thermal resistance grows with wall height (thin-wall 1D conduction into build plate)
        r_cond = max(0.008, wall_height_m) / max(k_cond * area_base_m2, 1e-8)
        q_cond = max(0.0, temp_c - t_sub_c) / r_cond
        return -(q_conv + q_rad + q_cond) / max(c_eff_j_k, 1.0)

    k1 = _dT_dt(t_c)
    floor_c = t_amb_c
    if t_c <= floor_c:
        return t_c
    t_mid = min(t_c, max(floor_c, t_c + 0.5 * dt_sec * k1))
    k2 = _dT_dt(t_mid)
    return min(t_c, max(floor_c, t_c + dt_sec * k2))


def _simulate_cooling_duration(
    t_start_c: float,
    duration_sec: float,
    **kwargs: float,
) -> float:
    if duration_sec <= 1e-6:
        return t_start_c
    dt = 0.25
    steps = max(1, int(math.ceil(duration_sec / dt)))
    h = duration_sec / steps
    t = t_start_c
    for _ in range(steps):
        t = _cool_step(t, dt_sec=h, **kwargs)
    return t


def _solve_cooling_dwell_to_target(
    t_start_c: float,
    target_c: float,
    max_dwell_sec: float,
    **kwargs: float,
) -> tuple[float, float]:
    """Integrate radiative+convective+conductive cooling until T <= target_c; return (dwell_sec, T_final)."""
    if t_start_c <= target_c:
        return 0.0, t_start_c
    t_amb_c = float(kwargs.get("t_amb_c", 25.0))
    # Physical lower bound guard: passive ambient cooling can never cool below T_ambient!
    if t_amb_c >= target_c and t_start_c <= t_amb_c + 1e-4:
        return 0.0, t_start_c
    eff_max_dwell = min(float(max_dwell_sec), 3600.0) if math.isfinite(max_dwell_sec) else 3600.0
    if eff_max_dwell <= 1e-6:
        return 0.0, t_start_c
    dt = 0.25
    max_steps = int(math.ceil(eff_max_dwell / dt)) + 2
    elapsed = 0.0
    t = t_start_c
    for _ in range(max_steps):
        if t <= target_c or elapsed >= eff_max_dwell - 1e-9:
            break
        step = min(dt, eff_max_dwell - elapsed)
        if step <= 1e-9:
            break
        t_next = _cool_step(t, dt_sec=step, **kwargs)
        elapsed += step
        stagnated = (t - t_next) <= 1e-6
        t = t_next
        if stagnated or (t_amb_c >= target_c and t <= t_amb_c + 1e-3):
            break
    return round(elapsed, 2), t


def _emit_waam_5axis_gcode(
    spec: WaamThermalOverhangSpec,
    layer_states: list[WaamLayerThermalState],
) -> str:
    """Emit verified 5-axis CNC WAAM/DED G-code with G43.4/TRAORI, 5X overhang tilt, and G04 P.. pauses."""
    d = spec.cnc_dialect
    feed_mm_min = round(spec.travel_speed_mm_s * 60.0, 1)
    safe_z = round(spec.layers * spec.layer_height_mm + 45.0, 3)
    n_seg = spec.segments_per_layer
    lines: list[str] = []

    tilt_axis_lbl = "A" if spec.use_positioner_tilt else "B"
    tilt_mode_tag = "POSITIONER_TILT" if spec.use_positioner_tilt else "HEAD_TILT"

    if d == "sinumerik":
        lines.extend(
            [
                f"; WAAM 5X DED THERMAL+OVERHANG ({spec.alloy.upper()} {tilt_mode_tag})",
                "G54 G71 G90 G40 G94",
                "T1 D1",
                "M6",
                f"G0 X{spec.base_radius_mm:.3f} Y0.000 Z{safe_z:.3f} {tilt_axis_lbl}0.000 C0.000",
                "TRAORI",
            ]
        )
    else:
        rtcp_on = "G234 H01" if d == "haas" else "G43.4 H01"
        lines.extend(
            [
                "%",
                f"O5850 (WAAM 5X DED THERMAL OVERHANG {spec.alloy.upper()} {tilt_mode_tag})",
                "G17 G21 G90 G40 G49 G80 G54",
                "T01 M06",
                f"G00 X{spec.base_radius_mm:.3f} Y0.000 Z{safe_z:.3f} {tilt_axis_lbl}0.000 C0.000",
                f"{rtcp_on} Z{safe_z:.3f}",
            ]
        )

    for st in layer_states:
        r = st.radius_mm
        z = st.z_mm
        tilt_deg = round(st.positioner_tilt_deg if spec.use_positioner_tilt else st.tilt_applied_deg, 3)
        lines.append(
            f"; LAYER {st.layer_index} Z={z:.2f} T_INTERPASS={st.t_interpass_c:.1f}C OVERHANG={st.overhang_deg:.1f}DEG {tilt_mode_tag}={tilt_deg:.1f}DEG"
            if d == "sinumerik"
            else f"(LAYER {st.layer_index} Z={z:.2f} T_INTERPASS={st.t_interpass_c:.1f}C OVERHANG={st.overhang_deg:.1f}DEG {tilt_mode_tag}={tilt_deg:.1f}DEG)"
        )
        # Rapid approach above layer start
        x0, y0 = r, 0.0
        g0 = "G0" if d == "sinumerik" else "G00"
        g1 = "G1" if d == "sinumerik" else "G01"
        lines.append(f"{g0} X{x0:.3f} Y{y0:.3f} Z{z + 8.0:.3f} {tilt_axis_lbl}{tilt_deg:.3f} C0.000")
        lines.append(f"{g1} Z{z:.3f} F{min(feed_mm_min, 360.0):.1f}")
        lines.append("M08" if d != "sinumerik" else "M8")  # Shielding gas / arc enable proxy
        # Alternate CW / CCW deposition direction each layer
        reverse_dir = (st.layer_index % 2) == 0
        for k in range(1, n_seg + 1):
            ang = (k / n_seg) * math.tau * (-1.0 if reverse_dir else 1.0)
            px = r * math.cos(ang)
            py = r * math.sin(ang)
            c_deg = round(math.degrees(ang) % 360.0, 3)
            lines.append(f"{g1} X{px:.3f} Y{py:.3f} Z{z:.3f} {tilt_axis_lbl}{tilt_deg:.3f} C{c_deg:.3f} F{feed_mm_min:.1f}")
        lines.append("M09" if d != "sinumerik" else "M9")  # Arc / shielding gas off
        lines.append(f"{g0} Z{z + 18.0:.3f}")

        if st.dwell_inserted_sec > 0.05 and st.layer_index < len(layer_states):
            if d == "sinumerik":
                lines.append(f"G4 F{st.dwell_inserted_sec:.2f} ; INTERPASS COOLING TO {st.t_interpass_c:.1f}C")
            else:
                lines.append(f"G04 P{st.dwell_inserted_sec:.2f} (INTERPASS COOLING TO {st.t_interpass_c:.1f}C)")

    if d == "sinumerik":
        lines.extend([f"G0 Z{safe_z:.3f} {tilt_axis_lbl}0.000 C0.000", "TRAFOOF", "M30"])
    else:
        lines.extend([f"G00 Z{safe_z:.3f} {tilt_axis_lbl}0.000 C0.000", "G49", "M30", "%"])
    return "\n".join(lines) + "\n"


def plan_waam_thermal_and_overhang(spec: WaamThermalOverhangSpec) -> WaamThermalOverhangResult:
    """Compute layer-by-layer WAAM thermal interpass temperatures, cooling pauses & 5X overhang tilts."""
    alloy = WAAM_ALLOYS[spec.alloy]
    # Linear heat input: Q = eta * U * I / v  (J/mm)
    q_j_mm = (spec.thermal_efficiency_eta * spec.arc_voltage_v * spec.arc_current_a) / max(spec.travel_speed_mm_s, 0.1)
    q_kj_mm = q_j_mm / 1000.0

    lh = spec.layer_height_mm
    bw = spec.bead_width_mm
    r_cur = spec.base_radius_mm
    t_cur = max(spec.ambient_temp_c, spec.preheat_temp_c)

    layer_states: list[WaamLayerThermalState] = []
    peak_temp_all = t_cur
    max_interpass_before = t_cur
    max_interpass_after = t_cur
    auto_dwell_cnt = 0
    total_dwell = 0.0
    total_dep_time = 0.0
    total_mass_g = 0.0
    max_det_overhang = 0.0
    overhang_det_cnt = 0
    overhang_comp_cnt = 0
    max_tilt_applied = 0.0

    for li in range(spec.layers):
        z_mm = (li + 1) * lh
        r_prev = r_cur
        if spec.overhang_profile_deg and li < len(spec.overhang_profile_deg):
            ov_deg = max(0.0, min(80.0, float(spec.overhang_profile_deg[li])))
        else:
            # First base layer prints vertically on substrate; subsequent layers follow wall_flare_angle_deg
            ov_deg = 0.0 if li == 0 else float(spec.wall_flare_angle_deg)

        if li > 0 and ov_deg > 1e-4:
            r_cur = r_cur + lh * math.tan(math.radians(ov_deg))
        actual_dr_mm = abs(r_cur - r_prev) if li > 0 else 0.0

        bead_len_mm = 2.0 * math.pi * r_cur
        # Layer cross-section area (m^2) and mass (kg)
        vol_m3 = (bead_len_mm * 1e-3) * (bw * 1e-3) * (lh * 1e-3)
        layer_mass_kg = vol_m3 * alloy.density_kg_m3
        layer_mass_g = layer_mass_kg * 1000.0
        total_mass_g += layer_mass_g

        dep_time_s = bead_len_mm / max(spec.travel_speed_mm_s, 0.1)
        total_dep_time += dep_time_s

        # Thermal energy input over the layer (J)
        e_in_j = q_j_mm * bead_len_mm
        # Thermally active zone: current bead + thermally diffused previous layers (capped by thermal diffusion depth)
        alpha_m2_s = alloy.conductivity_w_m_k / (alloy.density_kg_m3 * alloy.specific_heat_j_kg_k)
        diff_depth_mm = min(z_mm + 8.0, max(lh * 2.5, math.sqrt(max(alpha_m2_s * dep_time_s, 1e-8)) * 1000.0))
        eff_layers = max(1.6, diff_depth_mm / max(lh, 0.2))
        m_eff_kg = layer_mass_kg * eff_layers
        c_eff_j_k = max(5.0, m_eff_kg * alloy.specific_heat_j_kg_k)

        # Exposed radiating/convecting surface of active wall zone (two wall sides + top bead surface)
        wall_h_m = max(lh * 1e-3, z_mm * 1e-3)
        active_h_m = min(wall_h_m, diff_depth_mm * 1e-3)
        area_surf_m2 = (bead_len_mm * 1e-3) * (2.0 * active_h_m + bw * 1e-3)
        area_base_m2 = (bead_len_mm * 1e-3) * (bw * 1e-3)

        cool_kwargs = {
            "t_amb_c": spec.ambient_temp_c,
            "t_sub_c": spec.preheat_temp_c,
            "c_eff_j_k": c_eff_j_k,
            "area_surf_m2": area_surf_m2,
            "area_base_m2": area_base_m2,
            "wall_height_m": wall_h_m,
            "emissivity": alloy.emissivity,
            "h_conv": spec.convection_h_w_m2_k,
            "k_cond": alloy.conductivity_w_m_k,
        }

        t_start = t_cur
        # Simultaneous heating & cooling during deposition pass -> effective peak temperature at end of pass
        # Roughly 65% of heat input contributes to bulk rise after instant conduction/melt dissipation
        t_heated = min(alloy.solidus_c * 0.92, t_start + (0.65 * e_in_j) / c_eff_j_k)
        # Cool during half the pass travel time (distributed heat source along perimeter)
        t_end_pass = _simulate_cooling_duration(t_heated, dep_time_s * 0.45, **cool_kwargs)
        t_peak = max(t_heated, t_end_pass)
        peak_temp_all = max(peak_temp_all, t_peak)

        # Base interlayer dwell (retract / index)
        t_before_auto = _simulate_cooling_duration(t_end_pass, spec.base_interlayer_dwell_sec, **cool_kwargs)
        max_interpass_before = max(max_interpass_before, t_before_auto)

        dwell_sec = spec.base_interlayer_dwell_sec
        auto_triggered = False
        t_interpass = t_before_auto
        if li < spec.layers - 1 and t_before_auto > spec.max_interpass_temp_c:
            extra_dwell, t_after = _solve_cooling_dwell_to_target(
                t_before_auto,
                spec.max_interpass_temp_c,
                max(0.0, spec.max_cooling_dwell_sec - spec.base_interlayer_dwell_sec),
                **cool_kwargs,
            )
            dwell_sec = round(spec.base_interlayer_dwell_sec + extra_dwell, 2)
            t_interpass = t_after
            auto_triggered = extra_dwell > 0.05
            if auto_triggered:
                auto_dwell_cnt += 1

        if li < spec.layers - 1:
            total_dwell += dwell_sec
            max_interpass_after = max(max_interpass_after, t_interpass)
        t_cur = t_interpass

        # Overhang detection & automatic 5X tilt / positioner compensation
        max_det_overhang = max(max_det_overhang, ov_deg)
        ov_exceeded = ov_deg > spec.max_overhang_deg + 1e-6
        tilt_applied = 0.0
        pos_tilt = 0.0
        if ov_exceeded:
            overhang_det_cnt += 1
            if spec.auto_5x_overhang_tilt:
                needed_tilt = ov_deg - spec.max_overhang_deg * 0.5
                if spec.use_positioner_tilt:
                    # Prefer tilting rotary positioner to keep melt pool horizontal under gravity
                    pos_tilt = min(spec.max_head_tilt_deg, needed_tilt)
                    tilt_applied = pos_tilt
                else:
                    tilt_applied = min(spec.max_head_tilt_deg, needed_tilt)
                if tilt_applied > 1e-3:
                    overhang_comp_cnt += 1
                    max_tilt_applied = max(max_tilt_applied, tilt_applied)

        eff_ov = max(0.0, ov_deg - tilt_applied)
        # RE-P1-05: True geometric bead-overlap check against ACTUAL emitted layer radii (dr = |r_i - r_{i-1}|),
        # never masked by effective tilt angle when layer geometry itself remains physically detached!
        bead_overlap_ok = actual_dr_mm <= bw * 0.65 + 1e-6
        layer_support_free = (eff_ov <= spec.max_overhang_deg + 1e-4) and bead_overlap_ok

        layer_states.append(
            WaamLayerThermalState(
                layer_index=li + 1,
                z_mm=round(z_mm, 3),
                radius_mm=round(r_cur, 3),
                bead_length_mm=round(bead_len_mm, 2),
                layer_mass_g=round(layer_mass_g, 2),
                heat_input_j_mm=round(q_j_mm, 2),
                t_start_c=round(t_start, 2),
                t_peak_c=round(t_peak, 2),
                t_interpass_before_dwell_c=round(t_before_auto, 2),
                t_interpass_c=round(t_interpass, 2),
                dwell_inserted_sec=round(dwell_sec if li < spec.layers - 1 else 0.0, 2),
                dwell_auto_triggered=auto_triggered,
                overhang_deg=round(ov_deg, 2),
                overhang_exceeded=ov_exceeded,
                tilt_applied_deg=round(tilt_applied, 2),
                positioner_tilt_deg=round(pos_tilt, 2),
                effective_overhang_deg=round(eff_ov, 2),
                support_free_ok=layer_support_free,
            )
        )

    gcode = _emit_waam_5axis_gcode(spec, layer_states)
    iso_rep = verify_iso6983(gcode, dialect=spec.cnc_dialect)
    iso_errors = [f"L{i.line}: {i.message}" for i in iso_rep.issues if i.severity.lower() == "error"]

    interpass_ok = all(
        st.t_interpass_c <= spec.max_interpass_temp_c + 1.0
        for st in layer_states[:-1]
    )
    support_free_all = all(st.support_free_ok for st in layer_states)

    return WaamThermalOverhangResult(
        name=spec.name,
        alloy=spec.alloy,
        alloy_name=alloy.name,
        cnc_dialect=spec.cnc_dialect,
        heat_input_j_mm=round(q_j_mm, 2),
        heat_input_kj_mm=round(q_kj_mm, 4),
        max_interpass_temp_c=spec.max_interpass_temp_c,
        peak_temp_c=round(peak_temp_all, 2),
        max_interpass_before_dwell_c=round(max_interpass_before, 2),
        max_interpass_after_dwell_c=round(max_interpass_after, 2),
        interpass_controlled_ok=interpass_ok,
        auto_dwell_layers_count=auto_dwell_cnt,
        total_cooling_dwell_sec=round(total_dwell, 2),
        total_deposition_time_sec=round(total_dep_time, 2),
        total_cycle_time_sec=round(total_dep_time + total_dwell, 2),
        total_mass_g=round(total_mass_g, 2),
        max_overhang_deg=spec.max_overhang_deg,
        max_detected_overhang_deg=round(max_det_overhang, 2),
        overhang_layers_detected=overhang_det_cnt,
        overhang_layers_compensated=overhang_comp_cnt,
        max_5x_tilt_applied_deg=round(max_tilt_applied, 2),
        support_free_ok=support_free_all,
        iso_valid=iso_rep.valid,
        iso_errors=iso_errors[:20],
        gcode=gcode,
        layers=layer_states,
    )


__all__ = [
    "WAAM_ALLOYS",
    "WaamAlloyKey",
    "WaamAlloyThermalProps",
    "WaamCncDialect",
    "WaamLayerThermalState",
    "WaamThermalOverhangResult",
    "WaamThermalOverhangSpec",
    "plan_waam_thermal_and_overhang",
]
