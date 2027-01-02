//! WAAM / DED 5-Axis Additive Deposition: Thermal Interpass Control & Overhang Tilt (Pure Rust).
//!
//! Implements:
//! - Linear heat input `Q = eta * U * I / v` (J/mm).
//! - RK2 cooling integration combining Stefan-Boltzmann radiation, convection & substrate conduction.
//! - Automatic `G04 P..` cooling dwell insertion when `T_interpass > max_interpass_temp_c`
//!   (fail-closed if temperature cannot cool below `max_interpass_temp_c` within `max_cooling_dwell_sec`).
//! - Overhang angle control (`overhang_deg > max_overhang_deg`) with automatic 5-axis tilt
//!   compensation up to `max_head_tilt_deg` (fail-closed if uncompensated overhang exceeds limit!).

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WaamAlloy {
    #[default]
    SteelEr70s6,
    Stainless316l,
    Ti6al4v,
    Inconel718,
    Al5356,
}

impl WaamAlloy {
    /// Returns `(density_kg_m3, cp_j_kg_k, conductivity_w_m_k, emissivity, solidus_c)`.
    pub fn thermal_props(self) -> (f64, f64, f64, f64, f64) {
        match self {
            Self::SteelEr70s6 => (7850.0, 520.0, 42.0, 0.45, 1450.0),
            Self::Stainless316l => (7990.0, 500.0, 16.5, 0.38, 1375.0),
            Self::Ti6al4v => (4430.0, 560.0, 7.2, 0.42, 1605.0),
            Self::Inconel718 => (8190.0, 460.0, 13.4, 0.44, 1260.0),
            Self::Al5356 => (2660.0, 904.0, 117.0, 0.22, 571.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WaamDialect {
    #[default]
    Fanuc,
    Haas,
    Sinumerik,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaamSpec {
    #[serde(default = "default_waam_name")]
    pub name: String,
    #[serde(default)]
    pub alloy: WaamAlloy,
    #[serde(default = "default_layers")]
    pub layers: usize,
    #[serde(default = "default_layer_h")]
    pub layer_height_mm: f64,
    #[serde(default = "default_bead_w")]
    pub bead_width_mm: f64,
    #[serde(default = "default_base_r")]
    pub base_radius_mm: f64,
    #[serde(default = "default_voltage")]
    pub arc_voltage_v: f64,
    #[serde(default = "default_current")]
    pub arc_current_a: f64,
    #[serde(default = "default_eta")]
    pub thermal_efficiency_eta: f64,
    #[serde(default = "default_speed")]
    pub travel_speed_mm_s: f64,
    #[serde(default = "default_ambient")]
    pub ambient_temp_c: f64,
    #[serde(default = "default_preheat")]
    pub preheat_temp_c: f64,
    #[serde(default = "default_h_conv")]
    pub convection_h_w_m2_k: f64,
    #[serde(default = "default_max_interpass")]
    pub max_interpass_temp_c: f64,
    #[serde(default = "default_base_dwell")]
    pub base_interlayer_dwell_sec: f64,
    #[serde(default = "default_max_dwell")]
    pub max_cooling_dwell_sec: f64,
    #[serde(default)]
    pub wall_flare_angle_deg: f64,
    #[serde(default)]
    pub overhang_profile_deg: Option<Vec<f64>>,
    #[serde(default = "default_max_overhang")]
    pub max_overhang_deg: f64,
    #[serde(default = "default_true")]
    pub auto_5x_overhang_tilt: bool,
    #[serde(default = "default_max_tilt")]
    pub max_head_tilt_deg: f64,
    #[serde(default = "default_segs")]
    pub segments_per_layer: usize,
    #[serde(default)]
    pub dialect: WaamDialect,
}

fn default_waam_name() -> String {
    "WAAM 5X Thermal-Controlled Deposition".to_string()
}
fn default_layers() -> usize {
    8
}
fn default_layer_h() -> f64 {
    2.2
}
fn default_bead_w() -> f64 {
    5.5
}
fn default_base_r() -> f64 {
    45.0
}
fn default_voltage() -> f64 {
    22.5
}
fn default_current() -> f64 {
    185.0
}
fn default_eta() -> f64 {
    0.80
}
fn default_speed() -> f64 {
    8.0
}
fn default_ambient() -> f64 {
    25.0
}
fn default_preheat() -> f64 {
    40.0
}
fn default_h_conv() -> f64 {
    22.0
}
fn default_max_interpass() -> f64 {
    250.0
}
fn default_base_dwell() -> f64 {
    2.0
}
fn default_max_dwell() -> f64 {
    240.0
}
fn default_max_overhang() -> f64 {
    25.0
}
fn default_max_tilt() -> f64 {
    55.0
}
fn default_segs() -> usize {
    16
}
fn default_true() -> bool {
    true
}

impl Default for WaamSpec {
    fn default() -> Self {
        Self {
            name: default_waam_name(),
            alloy: WaamAlloy::SteelEr70s6,
            layers: default_layers(),
            layer_height_mm: default_layer_h(),
            bead_width_mm: default_bead_w(),
            base_radius_mm: default_base_r(),
            arc_voltage_v: default_voltage(),
            arc_current_a: default_current(),
            thermal_efficiency_eta: default_eta(),
            travel_speed_mm_s: default_speed(),
            ambient_temp_c: default_ambient(),
            preheat_temp_c: default_preheat(),
            convection_h_w_m2_k: default_h_conv(),
            max_interpass_temp_c: default_max_interpass(),
            base_interlayer_dwell_sec: default_base_dwell(),
            max_cooling_dwell_sec: default_max_dwell(),
            wall_flare_angle_deg: 0.0,
            overhang_profile_deg: None,
            max_overhang_deg: default_max_overhang(),
            auto_5x_overhang_tilt: true,
            max_head_tilt_deg: default_max_tilt(),
            segments_per_layer: default_segs(),
            dialect: WaamDialect::Fanuc,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaamLayerState {
    pub layer_index: usize,
    pub z_mm: f64,
    pub radius_mm: f64,
    pub t_peak_c: f64,
    pub t_interpass_before_dwell_c: f64,
    pub t_interpass_c: f64,
    pub dwell_inserted_sec: f64,
    pub overhang_deg: f64,
    pub tilt_applied_deg: f64,
    pub effective_overhang_deg: f64,
    pub support_free_ok: bool,
    pub thermal_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaamPlanResult {
    pub valid: bool,
    pub heat_input_j_mm: f64,
    pub peak_temp_c: f64,
    pub max_interpass_c: f64,
    pub interpass_controlled_ok: bool,
    pub total_cooling_dwell_sec: f64,
    pub max_detected_overhang_deg: f64,
    pub max_5x_tilt_applied_deg: f64,
    pub support_free_ok: bool,
    pub gcode: String,
    pub layers: Vec<WaamLayerState>,
    pub fail_reasons: Vec<String>,
    pub warnings: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn cool_rk2(
    mut t_c: f64,
    duration_sec: f64,
    t_amb_c: f64,
    t_sub_c: f64,
    c_eff_j_k: f64,
    area_surf_m2: f64,
    area_base_m2: f64,
    wall_height_m: f64,
    emissivity: f64,
    h_conv: f64,
    k_cond: f64,
) -> f64 {
    if duration_sec <= 1e-6 {
        return t_c;
    }
    let dt = 0.25_f64;
    let steps = (duration_sec / dt).ceil().max(1.0) as usize;
    let h = duration_sec / (steps as f64);
    let r_cond = wall_height_m.max(0.008) / (k_cond * area_base_m2).max(1e-8);
    let tk_amb = t_amb_c + 273.15;

    let dtdt = |temp: f64| -> f64 {
        let tk = (temp + 273.15).max(273.15);
        let q_conv = h_conv * area_surf_m2 * (temp - t_amb_c);
        let q_rad = emissivity * STEFAN_BOLTZMANN * area_surf_m2 * (tk.powi(4) - tk_amb.powi(4));
        let q_cond = (temp - t_sub_c).max(0.0) / r_cond;
        -(q_conv + q_rad + q_cond) / c_eff_j_k.max(1.0)
    };

    for _ in 0..steps {
        if t_c <= t_amb_c {
            break;
        }
        let k1 = dtdt(t_c);
        let t_mid = (t_c + 0.5 * h * k1).clamp(t_amb_c, t_c);
        let k2 = dtdt(t_mid);
        t_c = (t_c + h * k2).clamp(t_amb_c, t_c);
    }
    t_c
}

/// Plan a 5-axis WAAM/DED deposition pass with RK2 thermal interpass control and overhang tilt.
pub fn plan_waam_5axis(spec: &WaamSpec) -> WaamPlanResult {
    let mut fail_reasons = Vec::new();
    let mut warnings = Vec::new();

    if spec.layers == 0 || spec.layers > 200 {
        fail_reasons.push(format!("WAAM_INVALID_LAYERS: layers={} outside [1, 200]", spec.layers));
    }
    if !spec.travel_speed_mm_s.is_finite() || spec.travel_speed_mm_s <= 0.1 {
        fail_reasons.push("WAAM_INVALID_SPEED: travel_speed_mm_s must be > 0.1".to_string());
    }
    if !spec.max_interpass_temp_c.is_finite() || spec.max_interpass_temp_c <= spec.ambient_temp_c {
        fail_reasons.push("WAAM_INVALID_INTERPASS: max_interpass_temp_c must exceed ambient_temp_c".to_string());
    }

    let (density, cp, k_cond, emissivity, solidus_c) = spec.alloy.thermal_props();
    let heat_input_j_mm = if spec.travel_speed_mm_s > 0.1 {
        spec.thermal_efficiency_eta * spec.arc_voltage_v * spec.arc_current_a / spec.travel_speed_mm_s
    } else {
        0.0
    };

    if !fail_reasons.is_empty() {
        return WaamPlanResult {
            valid: false,
            heat_input_j_mm,
            peak_temp_c: 0.0,
            max_interpass_c: 0.0,
            interpass_controlled_ok: false,
            total_cooling_dwell_sec: 0.0,
            max_detected_overhang_deg: 0.0,
            max_5x_tilt_applied_deg: 0.0,
            support_free_ok: false,
            gcode: String::new(),
            layers: Vec::new(),
            fail_reasons,
            warnings,
        };
    }

    let mut cur_r = spec.base_radius_mm.max(5.0);
    let mut t_wall = spec.preheat_temp_c.max(spec.ambient_temp_c);
    let mut peak_temp_c = t_wall;
    let mut max_interpass_c = t_wall;
    let mut total_dwell = 0.0_f64;
    let mut max_oh = 0.0_f64;
    let mut max_tilt = 0.0_f64;
    let mut all_thermal_ok = true;
    let mut all_support_free = true;
    let mut layer_states = Vec::with_capacity(spec.layers);

    let (rtcp_on, rtcp_off, header) = match spec.dialect {
        WaamDialect::Fanuc => ("G43.4 H01", "G49", "G17 G21 G40 G49 G80 G90 G94"),
        WaamDialect::Haas => ("G234 H01", "G49", "G17 G21 G40 G49 G80 G90 G94"),
        WaamDialect::Sinumerik => ("TRAORI(1)", "TRAFOOF", "G17 G71 G40 G90 G94 G54"),
    };

    let mut lines = Vec::new();
    if spec.dialect != WaamDialect::Sinumerik {
        lines.push("%".to_string());
        lines.push(format!("O5001 ({})", spec.name.to_ascii_uppercase()));
    } else {
        lines.push(";_N_WAAM5X_MPF".to_string());
    }
    lines.push(header.to_string());
    lines.push(rtcp_on.to_string());

    let feed_mm_min = (spec.travel_speed_mm_s * 60.0).max(10.0);
    let n_segs = spec.segments_per_layer.clamp(6, 72);

    for idx in 0..spec.layers {
        let z_mm = (idx + 1) as f64 * spec.layer_height_mm;
        let overhang_deg = spec
            .overhang_profile_deg
            .as_ref()
            .and_then(|p| p.get(idx).copied())
            .unwrap_or(spec.wall_flare_angle_deg)
            .clamp(0.0, 85.0);
        if idx > 0 {
            cur_r += spec.layer_height_mm * overhang_deg.to_radians().tan();
        }
        max_oh = max_oh.max(overhang_deg);

        // Overhang control & 5X tilt calculation
        let excess_oh = (overhang_deg - spec.max_overhang_deg).max(0.0);
        let tilt_applied = if excess_oh > 0.0 && spec.auto_5x_overhang_tilt {
            excess_oh.min(spec.max_head_tilt_deg)
        } else {
            0.0
        };
        let eff_oh = (overhang_deg - tilt_applied).max(0.0);
        let support_free_ok = eff_oh <= spec.max_overhang_deg + 1e-4;
        if !support_free_ok {
            all_support_free = false;
            fail_reasons.push(format!(
                "WAAM_OVERHANG_EXCEEDED: layer {} overhang={overhang_deg:.1} deg, effective={eff_oh:.1} deg > limit {:.1} deg",
                idx + 1,
                spec.max_overhang_deg
            ));
        }
        max_tilt = max_tilt.max(tilt_applied);

        // Layer thermal balance
        let bead_len_mm = TAU * cur_r;
        let dep_time_s = bead_len_mm / spec.travel_speed_mm_s;
        let vol_layer_m3 = (bead_len_mm * spec.bead_width_mm * spec.layer_height_mm) * 1e-9;
        let mass_layer_kg = (vol_layer_m3 * density).max(1e-5);
        // Active thermally coupled mass (current layer + ~2.5 adjacent layers)
        let coupled_layers = ((idx + 1) as f64).min(3.5);
        let c_eff = (mass_layer_kg * coupled_layers * cp).max(5.0);
        let q_layer_j = heat_input_j_mm * bead_len_mm;
        let t_peak = (t_wall + (q_layer_j / c_eff) * 0.42).min(solidus_c * 0.96);
        peak_temp_c = peak_temp_c.max(t_peak);

        let wall_h_m = (z_mm * 1e-3).max(0.002);
        let area_surf_m2 = (2.0 * bead_len_mm * (z_mm.min(25.0)) + bead_len_mm * spec.bead_width_mm) * 1e-6;
        let area_base_m2 = (bead_len_mm * spec.bead_width_mm) * 1e-6;

        let t_after_base = cool_rk2(
            t_peak,
            dep_time_s * 0.35 + spec.base_interlayer_dwell_sec,
            spec.ambient_temp_c,
            spec.preheat_temp_c,
            c_eff,
            area_surf_m2,
            area_base_m2,
            wall_h_m,
            emissivity,
            spec.convection_h_w_m2_k,
            k_cond,
        );

        let mut dwell_s = spec.base_interlayer_dwell_sec;
        let mut t_interpass = t_after_base;
        if t_interpass > spec.max_interpass_temp_c {
            // Binary-like incremental cooling dwell search up to max_cooling_dwell_sec
            let extra_limit = (spec.max_cooling_dwell_sec - dwell_s).max(0.0);
            let mut extra = 0.0_f64;
            while t_interpass > spec.max_interpass_temp_c && extra < extra_limit {
                let step_s = 2.0_f64.min(extra_limit - extra);
                t_interpass = cool_rk2(
                    t_interpass,
                    step_s,
                    spec.ambient_temp_c,
                    spec.preheat_temp_c,
                    c_eff,
                    area_surf_m2,
                    area_base_m2,
                    wall_h_m,
                    emissivity,
                    spec.convection_h_w_m2_k,
                    k_cond,
                );
                extra += step_s;
            }
            dwell_s += extra;
        }

        let thermal_ok = t_interpass <= spec.max_interpass_temp_c + 0.5;
        if !thermal_ok {
            all_thermal_ok = false;
            fail_reasons.push(format!(
                "WAAM_OVERHEAT: layer {} T_interpass={t_interpass:.1} C > max {:.1} C even after {dwell_s:.1}s dwell",
                idx + 1,
                spec.max_interpass_temp_c
            ));
        }

        total_dwell += dwell_s;
        max_interpass_c = max_interpass_c.max(t_interpass);
        t_wall = t_interpass;

        // Emit 5-axis bead contour + arc ON/OFF + G04 cooling dwell
        lines.push(format!(
            "(LAYER {} Z={z_mm:.2} T_INT={t_interpass:.1}C TILT={tilt_applied:.1}DEG)",
            idx + 1
        ));
        let x0 = cur_r;
        lines.push(format!(
            "G00 X{x0:.3} Y0.000 Z{:.3} A{tilt_applied:.2} C0.00",
            z_mm + 8.0
        ));
        lines.push(format!("G01 Z{z_mm:.3} F{feed_mm_min:.1}"));
        lines.push("M64 (ARC ON)".to_string());
        for s in 1..=n_segs {
            let ang = TAU * (s as f64 / n_segs as f64);
            let x = cur_r * ang.cos();
            let y = cur_r * ang.sin();
            let c_deg = ang.to_degrees();
            lines.push(format!(
                "G01 X{x:.3} Y{y:.3} Z{z_mm:.3} A{tilt_applied:.2} C{c_deg:.2} F{feed_mm_min:.1}"
            ));
        }
        lines.push("M65 (ARC OFF)".to_string());
        if dwell_s > 0.1 {
            if spec.dialect == WaamDialect::Sinumerik {
                lines.push(format!("G04 F{dwell_s:.1}"));
            } else {
                lines.push(format!("G04 P{:.0}", dwell_s * 1000.0));
            }
        }

        layer_states.push(WaamLayerState {
            layer_index: idx + 1,
            z_mm,
            radius_mm: (cur_r * 1000.0).round() / 1000.0,
            t_peak_c: (t_peak * 10.0).round() / 10.0,
            t_interpass_before_dwell_c: (t_after_base * 10.0).round() / 10.0,
            t_interpass_c: (t_interpass * 10.0).round() / 10.0,
            dwell_inserted_sec: (dwell_s * 10.0).round() / 10.0,
            overhang_deg,
            tilt_applied_deg: tilt_applied,
            effective_overhang_deg: eff_oh,
            support_free_ok,
            thermal_ok,
        });
    }

    lines.push(rtcp_off.to_string());
    if spec.dialect == WaamDialect::Sinumerik {
        lines.push("SUPA G0 Z200.".to_string());
        lines.push("M30".to_string());
    } else {
        lines.push("G53 G00 Z0.".to_string());
        lines.push("M30".to_string());
        lines.push("%".to_string());
    }

    if total_dwell > 30.0 {
        warnings.push(format!(
            "Total interlayer cooling dwell = {total_dwell:.1} s to stay <= {:.1} C",
            spec.max_interpass_temp_c
        ));
    }

    let valid = fail_reasons.is_empty();
    WaamPlanResult {
        valid,
        heat_input_j_mm: (heat_input_j_mm * 10.0).round() / 10.0,
        peak_temp_c: (peak_temp_c * 10.0).round() / 10.0,
        max_interpass_c: (max_interpass_c * 10.0).round() / 10.0,
        interpass_controlled_ok: all_thermal_ok,
        total_cooling_dwell_sec: (total_dwell * 10.0).round() / 10.0,
        max_detected_overhang_deg: max_oh,
        max_5x_tilt_applied_deg: max_tilt,
        support_free_ok: all_support_free,
        gcode: if valid {
            lines.join("\n") + "\n"
        } else {
            String::new()
        },
        layers: layer_states,
        fail_reasons,
        warnings,
    }
}
