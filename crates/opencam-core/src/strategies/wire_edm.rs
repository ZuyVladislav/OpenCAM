//! 4-Axis Wire EDM (XYUV) CAM & Multi-Dialect Postprocessor in Pure Rust.
//!
//! Safety guarantees:
//! - **Strictly outward local lead-in / lead-out retracts** that NEVER intrude into the finished
//!   part contour (`point_in_polygon == false` AND zero edge intersections between retract vector
//!   and contour edges!).
//! - Taper angle limit enforcement (`max_achieved_taper_deg <= max_taper_deg`) and UV travel limits
//!   (`|U| <= u_limit_mm`, `|V| <= v_limit_mm`).
//! - Multi-pass rough + skim offsets and slug-retention glue tabs with `M00` stop.
//! - Supports 4 industrial Wire EDM dialects: Fanuc Robocut, AgieCharmilles, Mitsubishi MV, Sodick.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WireEdmDialect {
    #[default]
    Fanuc,
    Agiecharmilles,
    Mitsubishi,
    Sodick,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireEdmSpec {
    #[serde(default = "default_edm_name")]
    pub name: String,
    /// Closed lower XY contour vertices in mm (represents finished part boundary).
    pub lower_contour: Vec<[f64; 2]>,
    /// Optional independent upper XY contour; derived via `taper_deg` if omitted.
    #[serde(default)]
    pub upper_contour: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub z_lower_mm: f64,
    #[serde(default = "default_z_upper")]
    pub z_upper_mm: f64,
    #[serde(default = "default_taper")]
    pub taper_deg: f64,
    #[serde(default = "default_max_taper")]
    pub max_taper_deg: f64,
    #[serde(default = "default_uv_lim")]
    pub u_limit_mm: f64,
    #[serde(default = "default_uv_lim")]
    pub v_limit_mm: f64,
    #[serde(default = "default_wire_d")]
    pub wire_diameter_mm: f64,
    #[serde(default = "default_spark_gap")]
    pub spark_gap_mm: f64,
    #[serde(default = "default_skim")]
    pub skim_passes: usize,
    #[serde(default = "default_tab_w")]
    pub tab_width_mm: f64,
    #[serde(default = "default_lead_out")]
    pub local_retract_mm: f64,
    #[serde(default)]
    pub dialect: WireEdmDialect,
}

fn default_edm_name() -> String {
    "4X Wire EDM Contour".to_string()
}
fn default_z_upper() -> f64 {
    30.0
}
fn default_taper() -> f64 {
    2.5
}
fn default_max_taper() -> f64 {
    30.0
}
fn default_uv_lim() -> f64 {
    60.0
}
fn default_wire_d() -> f64 {
    0.25
}
fn default_spark_gap() -> f64 {
    0.015
}
fn default_skim() -> usize {
    2
}
fn default_tab_w() -> f64 {
    1.2
}
fn default_lead_out() -> f64 {
    0.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSyncedPoint {
    pub x: f64,
    pub y: f64,
    pub u: f64,
    pub v: f64,
    pub taper_deg: f64,
    /// Outward unit normal in the lower XY plane pointing strictly outside the part contour.
    pub outward_normal: [f64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireRetractCheck {
    pub contour_point: [f64; 2],
    pub retract_point: [f64; 2],
    pub outside_contour: bool,
    pub segment_clear: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireEdmResult {
    pub valid: bool,
    pub dialect: WireEdmDialect,
    pub total_passes: usize,
    pub offsets_mm: Vec<f64>,
    pub max_achieved_taper_deg: f64,
    pub max_abs_u_mm: f64,
    pub max_abs_v_mm: f64,
    pub outward_retracts_verified: bool,
    pub retract_checks: Vec<WireRetractCheck>,
    pub gcode: String,
    pub fail_reasons: Vec<String>,
    pub warnings: Vec<String>,
}

fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Ray-casting point-in-polygon test (`true` if strictly inside polygon).
pub fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let yi = poly[i][1];
        let xj = poly[j][0];
        let yj = poly[j][1];
        let intersect = ((yi > pt[1]) != (yj > pt[1]))
            && (pt[0] < (xj - xi) * (pt[1] - yi) / ((yj - yi) + 1e-18) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn segments_strictly_intersect(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> bool {
    let cross = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| -> f64 {
        (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    };
    let d1 = cross(a0, a1, b0);
    let d2 = cross(a0, a1, b1);
    let d3 = cross(b0, b1, a0);
    let d4 = cross(b0, b1, a1);
    (d1 * d2 < -1e-9) && (d3 * d4 < -1e-9)
}

/// Compute a strictly outward local retract point from `contour_pt` along `outward_n` that:
/// 1. Lies strictly outside `poly` (`point_in_polygon == false`), AND
/// 2. Does not cross any edge of `poly` (shrinking step if a nearby concave wall exists).
fn compute_safe_outward_retract(
    contour_pt: [f64; 2],
    outward_n: [f64; 2],
    poly: &[[f64; 2]],
    desired_mm: f64,
) -> WireRetractCheck {
    let mut step = desired_mm.clamp(0.1, 5.0);
    for _ in 0..8 {
        let cand = [
            contour_pt[0] + outward_n[0] * step,
            contour_pt[1] + outward_n[1] * step,
        ];
        // Tiny nudge away from the boundary vertex/edge before segment intersection check
        let eps_start = [
            contour_pt[0] + outward_n[0] * (step * 0.05),
            contour_pt[1] + outward_n[1] * (step * 0.05),
        ];
        let outside = !point_in_polygon(cand, poly);
        let mut clear = true;
        for i in 0..poly.len() {
            let e0 = poly[i];
            let e1 = poly[(i + 1) % poly.len()];
            if segments_strictly_intersect(eps_start, cand, e0, e1) {
                clear = false;
                break;
            }
        }
        if outside && clear {
            return WireRetractCheck {
                contour_point: contour_pt,
                retract_point: cand,
                outside_contour: true,
                segment_clear: true,
            };
        }
        step *= 0.5;
    }

    let cand = [
        contour_pt[0] + outward_n[0] * step,
        contour_pt[1] + outward_n[1] * step,
    ];
    WireRetractCheck {
        contour_point: contour_pt,
        retract_point: cand,
        outside_contour: !point_in_polygon(cand, poly),
        segment_clear: false,
    }
}

fn ensure_ccw_2d(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out = pts.to_vec();
    if signed_area_2d(&out) < 0.0 {
        out.reverse();
    }
    out
}

fn resample_closed_with_normals(poly_ccw: &[[f64; 2]], samples: usize) -> Vec<([f64; 2], [f64; 2])> {
    let n = poly_ccw.len();
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    for i in 0..n {
        let a = poly_ccw[i];
        let b = poly_ccw[(i + 1) % n];
        cum.push(cum[i] + (b[0] - a[0]).hypot(b[1] - a[1]));
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total <= 1e-9 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(samples + 1);
    for k in 0..=samples {
        let target = total * (k as f64 / samples as f64);
        let mut seg_i = 0usize;
        for i in 0..n {
            if cum[i + 1] >= target - 1e-9 {
                seg_i = i;
                break;
            }
        }
        let a = poly_ccw[seg_i];
        let b = poly_ccw[(seg_i + 1) % n];
        let len = (cum[seg_i + 1] - cum[seg_i]).max(1e-9);
        let t = ((target - cum[seg_i]) / len).clamp(0.0, 1.0);
        let pt = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        // For CCW polygon, outward unit normal of edge a->b is (+dy, -dx) / len
        let nx = (b[1] - a[1]) / len;
        let ny = -(b[0] - a[0]) / len;
        out.push((pt, [nx, ny]));
    }
    out
}

/// Plan a 4-axis Wire EDM XYUV program with verified strictly-outward local retracts.
pub fn plan_wire_edm_4axis(spec: &WireEdmSpec) -> WireEdmResult {
    let mut fail_reasons = Vec::new();
    let mut warnings = Vec::new();

    let height = spec.z_upper_mm - spec.z_lower_mm;
    if !height.is_finite() || height < 0.5 {
        fail_reasons.push(format!(
            "WIRE_EDM_INVALID_HEIGHT: z_upper - z_lower = {height:.3} mm < 0.5 mm"
        ));
    }
    if spec.lower_contour.len() < 3 || signed_area_2d(&spec.lower_contour).abs() <= 1e-4 {
        fail_reasons.push("WIRE_EDM_DEGENERATE_CONTOUR: lower_contour must enclose positive area".to_string());
    }
    if !spec.wire_diameter_mm.is_finite() || spec.wire_diameter_mm <= 0.02 || spec.wire_diameter_mm > 0.6 {
        fail_reasons.push(format!(
            "WIRE_EDM_INVALID_WIRE: wire_diameter_mm={} outside (0.02, 0.6]",
            spec.wire_diameter_mm
        ));
    }

    if !fail_reasons.is_empty() {
        return WireEdmResult {
            valid: false,
            dialect: spec.dialect,
            total_passes: 0,
            offsets_mm: Vec::new(),
            max_achieved_taper_deg: 0.0,
            max_abs_u_mm: 0.0,
            max_abs_v_mm: 0.0,
            outward_retracts_verified: false,
            retract_checks: Vec::new(),
            gcode: String::new(),
            fail_reasons,
            warnings,
        };
    }

    let lower_ccw = ensure_ccw_2d(&spec.lower_contour);
    let n_samples = (lower_ccw.len() * 8).clamp(32, 240);
    let low_samples = resample_closed_with_normals(&lower_ccw, n_samples);

    let upper_samples: Vec<[f64; 2]> = if let Some(ref up) = spec.upper_contour {
        if up.len() < 3 || signed_area_2d(up).abs() <= 1e-4 {
            fail_reasons.push("WIRE_EDM_DEGENERATE_UPPER: upper_contour degenerate".to_string());
            low_samples.iter().map(|(p, _)| *p).collect()
        } else {
            let up_ccw = ensure_ccw_2d(up);
            resample_closed_with_normals(&up_ccw, n_samples)
                .into_iter()
                .map(|(p, _)| p)
                .collect()
        }
    } else {
        let shift = height * spec.taper_deg.to_radians().tan();
        low_samples
            .iter()
            .map(|(p, n)| [p[0] + n[0] * shift, p[1] + n[1] * shift])
            .collect()
    };

    let mut synced = Vec::with_capacity(low_samples.len());
    let mut max_taper = 0.0_f64;
    let mut max_u = 0.0_f64;
    let mut max_v = 0.0_f64;
    for ((lp, ln), up) in low_samples.iter().zip(upper_samples.iter()) {
        let u = up[0] - lp[0];
        let v = up[1] - lp[1];
        let taper = u.hypot(v).atan2(height).to_degrees();
        max_taper = max_taper.max(taper);
        max_u = max_u.max(u.abs());
        max_v = max_v.max(v.abs());
        synced.push(WireSyncedPoint {
            x: lp[0],
            y: lp[1],
            u,
            v,
            taper_deg: taper,
            outward_normal: *ln,
        });
    }

    if max_taper > spec.max_taper_deg + 1e-4 {
        fail_reasons.push(format!(
            "WIRE_EDM_TAPER_EXCEEDED: max_taper={max_taper:.2} deg > limit {:.2} deg",
            spec.max_taper_deg
        ));
    }
    if max_u > spec.u_limit_mm + 1e-4 || max_v > spec.v_limit_mm + 1e-4 {
        fail_reasons.push(format!(
            "WIRE_EDM_UV_LIMIT_EXCEEDED: max |U|={max_u:.2}, |V|={max_v:.2} exceeds limits ({:.2}, {:.2})",
            spec.u_limit_mm, spec.v_limit_mm
        ));
    }

    // Compute multi-pass offsets: rough + decreasing skim passes
    let base_off = 0.5 * spec.wire_diameter_mm + spec.spark_gap_mm;
    let mut offsets = Vec::with_capacity(1 + spec.skim_passes);
    for p in 0..=spec.skim_passes {
        let stock_rem = if spec.skim_passes == 0 {
            0.0
        } else {
            0.025 * ((spec.skim_passes - p) as f64 / spec.skim_passes as f64)
        };
        offsets.push(((base_off + stock_rem) * 10000.0).round() / 10000.0);
    }

    // Compute strictly outward local lead-in / lead-out retracts at start and glue-tab hold point
    let start_pt = &synced[0];
    let tab_hold_idx = if spec.tab_width_mm > 0.05 && synced.len() > 6 {
        synced.len() - 3
    } else {
        synced.len() - 1
    };
    let hold_pt = &synced[tab_hold_idx];
    let end_pt = &synced[synced.len() - 1];

    let lead_dist = spec.local_retract_mm.clamp(0.2, 3.0);
    let retract_checks = vec![
        compute_safe_outward_retract([start_pt.x, start_pt.y], start_pt.outward_normal, &lower_ccw, lead_dist),
        compute_safe_outward_retract([hold_pt.x, hold_pt.y], hold_pt.outward_normal, &lower_ccw, lead_dist),
        compute_safe_outward_retract([end_pt.x, end_pt.y], end_pt.outward_normal, &lower_ccw, lead_dist),
    ];

    let outward_retracts_verified = retract_checks
        .iter()
        .all(|c| c.outside_contour && c.segment_clear);
    if !outward_retracts_verified {
        fail_reasons.push(
            "WIRE_EDM_RETRACT_INTRUSION: local lead-out retract could not clear concave part contour"
                .to_string(),
        );
    }

    let (wire_cut, wire_thread) = match spec.dialect {
        WireEdmDialect::Fanuc => ("M50 (WIRE CUT)", "M60 (AWT THREAD)"),
        WireEdmDialect::Agiecharmilles => ("M50 (WIRE CUT)", "M60 (AWT THREAD)"),
        WireEdmDialect::Mitsubishi => ("M21 (WIRE CUT)", "M20 (AWT THREAD)"),
        WireEdmDialect::Sodick => ("T95 (WIRE CUT)", "T94 (AWT THREAD)"),
    };

    let mut lines = vec![
        "%".to_string(),
        format!("O4001 (WIRE EDM 4X XYUV - {})", spec.name.to_ascii_uppercase()),
        "G21 G90 G40".to_string(),
    ];

    let start_out = retract_checks[0].retract_point;
    let hold_out = retract_checks[1].retract_point;
    let end_out = retract_checks[2].retract_point;

    for (idx, &off) in offsets.iter().enumerate() {
        let p_num = idx + 1;
        let is_rough = idx == 0;
        let comp_on = match spec.dialect {
            WireEdmDialect::Fanuc => {
                lines.push(format!("G10 L12 P{p_num:02} R{off:.4}"));
                format!("G41 D{p_num:02}")
            }
            WireEdmDialect::Agiecharmilles => {
                lines.push(format!("C00{p_num}"));
                format!("G41 D0{p_num}")
            }
            WireEdmDialect::Mitsubishi => {
                lines.push(format!("E101{p_num} H00{p_num}"));
                format!("G41 H00{p_num}")
            }
            WireEdmDialect::Sodick => {
                lines.push(format!("C00{idx} H00{p_num}"));
                format!("G41 H00{p_num}")
            }
        };

        // Always approach from strictly outward point outside contour
        lines.push(format!("G00 X{:.4} Y{:.4} U0.0000 V0.0000", start_out[0], start_out[1]));
        lines.push(wire_thread.to_string());
        lines.push(format!(
            "G01 {comp_on} X{:.4} Y{:.4} U{:.4} V{:.4}",
            start_pt.x, start_pt.y, start_pt.u, start_pt.v
        ));

        if is_rough && spec.tab_width_mm > 0.05 && tab_hold_idx < synced.len() - 1 {
            for pt in synced.iter().take(tab_hold_idx + 1).skip(1) {
                lines.push(format!(
                    "G01 X{:.4} Y{:.4} U{:.4} V{:.4}",
                    pt.x, pt.y, pt.u, pt.v
                ));
            }
            // Outward local retract before glue tab (zero contour intrusion)
            lines.push(format!(
                "G01 G40 X{:.4} Y{:.4} U{:.4} V{:.4}",
                hold_out[0], hold_out[1], hold_pt.u, hold_pt.v
            ));
            lines.push(wire_cut.to_string());
            lines.push(format!("M00 (SECURE SLUG TAB W={:.2}MM)", spec.tab_width_mm));
            // Cut off retention tab from outward start to outward end
            lines.push(format!("G00 X{:.4} Y{:.4} U0.0000 V0.0000", hold_out[0], hold_out[1]));
            lines.push(wire_thread.to_string());
            lines.push(format!(
                "G01 {comp_on} X{:.4} Y{:.4} U{:.4} V{:.4}",
                hold_pt.x, hold_pt.y, hold_pt.u, hold_pt.v
            ));
            for pt in synced.iter().skip(tab_hold_idx + 1) {
                lines.push(format!(
                    "G01 X{:.4} Y{:.4} U{:.4} V{:.4}",
                    pt.x, pt.y, pt.u, pt.v
                ));
            }
            lines.push(format!(
                "G01 G40 X{:.4} Y{:.4} U{:.4} V{:.4}",
                end_out[0], end_out[1], end_pt.u, end_pt.v
            ));
            lines.push(wire_cut.to_string());
        } else {
            for pt in synced.iter().skip(1) {
                lines.push(format!(
                    "G01 X{:.4} Y{:.4} U{:.4} V{:.4}",
                    pt.x, pt.y, pt.u, pt.v
                ));
            }
            lines.push(format!(
                "G01 G40 X{:.4} Y{:.4} U{:.4} V{:.4}",
                end_out[0], end_out[1], end_pt.u, end_pt.v
            ));
            lines.push(wire_cut.to_string());
        }
    }

    lines.push("M02".to_string());
    lines.push("%".to_string());

    if max_taper > spec.max_taper_deg * 0.85 && max_taper <= spec.max_taper_deg {
        warnings.push(format!(
            "High wire taper angle {max_taper:.2} deg (limit {:.2} deg)",
            spec.max_taper_deg
        ));
    }

    let valid = fail_reasons.is_empty();
    WireEdmResult {
        valid,
        dialect: spec.dialect,
        total_passes: offsets.len(),
        offsets_mm: offsets,
        max_achieved_taper_deg: (max_taper * 1000.0).round() / 1000.0,
        max_abs_u_mm: (max_u * 1000.0).round() / 1000.0,
        max_abs_v_mm: (max_v * 1000.0).round() / 1000.0,
        outward_retracts_verified,
        retract_checks,
        gcode: if valid {
            lines.join("\n") + "\n"
        } else {
            String::new()
        },
        fail_reasons,
        warnings,
    }
}
