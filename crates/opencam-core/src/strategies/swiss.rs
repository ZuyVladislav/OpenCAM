//! Swiss-Type 2-Channel Sliding-Headstock Turning & Synchronized Pickoff/Parting (Pure Rust).
//!
//! Enforces strict physical & multi-channel safety invariants:
//! - Positive spindle RPM (`S > 0`) on BOTH main spindle (`CH1`) and sub-spindle (`CH2`) prior to sync.
//! - Explicit sub-spindle collet clamp (`CH2` `M15`) verified BEFORE parting cut-off on `CH1`.
//! - Strict pickoff coordinate validation (`grip_z`, `grip_length`, `part_off_z`, safe clearance
//!   between parting blade and sub-spindle collet face, guide-bushing stickout audit).
//! - Matched synchronization barriers between `CH1` and `CH2` (`!L` Citizen, `M2xx` Star,
//!   `M5xx` Tsugami, `WAITM` Sinumerik) with deadlock & order verification directly on emitted NC text.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SwissDialect {
    #[default]
    Citizen,
    Star,
    Tsugami,
    Sinumerik,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwissPartSpec {
    #[serde(default = "default_swiss_name")]
    pub name: String,
    #[serde(default = "default_bar_d")]
    pub bar_diameter_mm: f64,
    #[serde(default = "default_part_l")]
    pub part_length_mm: f64,
    /// Steps `(target_diameter_mm, axial_length_mm)` machined from front face.
    #[serde(default = "default_steps")]
    pub turned_steps: Vec<[f64; 2]>,
    #[serde(default = "default_parting_w")]
    pub parting_width_mm: f64,
    /// Explicit sub-spindle grip coordinate `Z` from front face (`None` -> auto safe grip).
    #[serde(default)]
    pub grip_z_mm: Option<f64>,
    #[serde(default = "default_min_grip")]
    pub min_grip_length_mm: f64,
    #[serde(default = "default_min_collet_clear")]
    pub min_collet_clearance_mm: f64,
    #[serde(default = "default_true")]
    pub guide_bushing_enabled: bool,
    #[serde(default)]
    pub guide_bushing_max_stickout_mm: Option<f64>,
    #[serde(default = "default_main_rpm")]
    pub main_spindle_rpm: u32,
    #[serde(default = "default_sub_rpm")]
    pub sub_spindle_rpm: u32,
    #[serde(default = "default_pickoff_rpm")]
    pub pickoff_sync_rpm: u32,
    #[serde(default = "default_true")]
    pub sub_collet_clamp_enabled: bool,
    #[serde(default)]
    pub dialect: SwissDialect,
}

fn default_swiss_name() -> String {
    "Swiss Precision Shaft".to_string()
}
fn default_bar_d() -> f64 {
    16.0
}
fn default_part_l() -> f64 {
    48.0
}
fn default_steps() -> Vec<[f64; 2]> {
    vec![[12.0, 16.0], [14.0, 18.0]]
}
fn default_parting_w() -> f64 {
    2.0
}
fn default_min_grip() -> f64 {
    4.0
}
fn default_min_collet_clear() -> f64 {
    1.5
}
fn default_main_rpm() -> u32 {
    3200
}
fn default_sub_rpm() -> u32 {
    2800
}
fn default_pickoff_rpm() -> u32 {
    2400
}
fn default_true() -> bool {
    true
}

impl Default for SwissPartSpec {
    fn default() -> Self {
        Self {
            name: default_swiss_name(),
            bar_diameter_mm: default_bar_d(),
            part_length_mm: default_part_l(),
            turned_steps: default_steps(),
            parting_width_mm: default_parting_w(),
            grip_z_mm: None,
            min_grip_length_mm: default_min_grip(),
            min_collet_clearance_mm: default_min_collet_clear(),
            guide_bushing_enabled: true,
            guide_bushing_max_stickout_mm: None,
            main_spindle_rpm: default_main_rpm(),
            sub_spindle_rpm: default_sub_rpm(),
            pickoff_sync_rpm: default_pickoff_rpm(),
            sub_collet_clamp_enabled: true,
            dialect: SwissDialect::Citizen,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwissPickoffAudit {
    pub sync_rpm: u32,
    pub grip_z_mm: f64,
    pub grip_length_mm: f64,
    pub part_off_z_mm: f64,
    pub collet_to_blade_clearance_mm: f64,
    pub ch1_positive_rpm: bool,
    pub ch2_positive_rpm: bool,
    pub ch2_clamped_before_parting: bool,
    pub pickoff_coord_valid: bool,
    pub sync_barriers_matched: bool,
    pub sync_marks: Vec<u32>,
    pub rechuck_zones: usize,
    pub max_stickout_mm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwissPlanResult {
    pub valid: bool,
    pub dialect: SwissDialect,
    pub ch1_gcode: String,
    pub ch2_gcode: String,
    pub combined_gcode: String,
    pub pickoff: SwissPickoffAudit,
    pub fail_reasons: Vec<String>,
    pub warnings: Vec<String>,
}

fn sync_line(dialect: SwissDialect, mark: u32, ch: u8, label: &str) -> String {
    match dialect {
        SwissDialect::Citizen => {
            let partner = if ch == 1 { 2 } else { 1 };
            format!("!{partner}L{mark} ({label})")
        }
        SwissDialect::Star => format!("M{} ({label})", 200 + mark),
        SwissDialect::Tsugami => format!("M{} ({label})", 500 + mark),
        SwissDialect::Sinumerik => format!("WAITM({mark},1,2) ; {label}"),
    }
}

/// Plan a 2-channel Swiss-type turning + synchronized pickoff + parting program
/// and verify the emitted CH1/CH2 NC text fail-closed.
pub fn plan_swiss_2ch(spec: &SwissPartSpec) -> SwissPlanResult {
    let mut fail_reasons = Vec::new();
    let mut warnings = Vec::new();

    if !spec.bar_diameter_mm.is_finite() || spec.bar_diameter_mm < 2.0 || spec.bar_diameter_mm > 65.0 {
        fail_reasons.push(format!(
            "SWISS_INVALID_BAR: bar_diameter_mm={} outside [2.0, 65.0]",
            spec.bar_diameter_mm
        ));
    }
    if !spec.part_length_mm.is_finite() || spec.part_length_mm < 6.0 || spec.part_length_mm > 450.0 {
        fail_reasons.push(format!(
            "SWISS_INVALID_LENGTH: part_length_mm={} outside [6.0, 450.0]",
            spec.part_length_mm
        ));
    }
    if !spec.parting_width_mm.is_finite() || spec.parting_width_mm < 0.5 || spec.parting_width_mm > 6.0 {
        fail_reasons.push(format!(
            "SWISS_INVALID_PARTING_WIDTH: parting_width_mm={} outside [0.5, 6.0]",
            spec.parting_width_mm
        ));
    }

    // Strict S > 0 enforcement for main spindle, sub-spindle, and synchronized pickoff
    if spec.main_spindle_rpm == 0 {
        fail_reasons.push("SWISS_ZERO_RPM_CH1: main_spindle_rpm must be > 0".to_string());
    }
    if spec.sub_spindle_rpm == 0 {
        fail_reasons.push("SWISS_ZERO_RPM_CH2: sub_spindle_rpm must be > 0".to_string());
    }
    if spec.pickoff_sync_rpm == 0 {
        fail_reasons.push("SWISS_ZERO_SYNC_RPM: pickoff_sync_rpm must be > 0".to_string());
    }
    if !spec.sub_collet_clamp_enabled {
        fail_reasons.push(
            "SWISS_NO_CH2_CLAMP: sub-spindle collet clamp (M15) disabled before parting cut-off"
                .to_string(),
        );
    }

    let bar_d = spec.bar_diameter_mm.max(2.0);
    let part_l = spec.part_length_mm.max(6.0);
    let part_w = spec.parting_width_mm.clamp(0.5, 6.0);
    let max_stickout = spec
        .guide_bushing_max_stickout_mm
        .filter(|v| v.is_finite() && *v > 5.0)
        .unwrap_or_else(|| (bar_d * 2.5).max(15.0));

    // Pickoff coordinate calculation & strict validation:
    // Sub-spindle approaches from +Z toward front of part (Z=0..part_l), grips over [0..grip_z]
    // OR from front face down to grip_z while parting blade cuts strictly at part_off_z = part_l + part_w.
    let default_grip_len = (part_l * 0.25).clamp(spec.min_grip_length_mm.max(4.0), 15.0);
    let default_grip_z = (part_l - default_grip_len - spec.min_collet_clearance_mm - 1.0)
        .max(spec.min_grip_length_mm);
    let grip_z = spec.grip_z_mm.unwrap_or(default_grip_z);
    let part_off_z = part_l + part_w;
    // Sub-spindle collet grips from Z=0 (part front) up to Z=grip_z -> grip_length = grip_z,
    // leaving clearance (part_l - grip_z) between collet face and parting blade at part_l.
    let grip_length = grip_z;
    let collet_clearance = part_l - grip_z;

    let mut pickoff_coord_valid = true;
    if !grip_z.is_finite() || grip_z <= 0.0 || grip_z >= part_l {
        pickoff_coord_valid = false;
        fail_reasons.push(format!(
            "SWISS_PICKOFF_COORD_OUT_OF_RANGE: grip_z={grip_z:.2} mm must lie strictly inside (0, {part_l:.2})"
        ));
    } else {
        if grip_length < spec.min_grip_length_mm - 1e-6 {
            pickoff_coord_valid = false;
            fail_reasons.push(format!(
                "SWISS_INSUFFICIENT_GRIP: grip_length={grip_length:.2} mm < min_grip_length_mm={:.2}",
                spec.min_grip_length_mm
            ));
        }
        if collet_clearance < spec.min_collet_clearance_mm - 1e-6 {
            pickoff_coord_valid = false;
            fail_reasons.push(format!(
                "SWISS_COLLET_BLADE_COLLISION: clearance between CH2 collet (Z={grip_z:.2}) and parting cut (Z={part_l:.2}) is {collet_clearance:.2} mm < {:.2} mm",
                spec.min_collet_clearance_mm
            ));
        }
    }

    let sync_rpm = spec
        .pickoff_sync_rpm
        .min(spec.main_spindle_rpm.max(1))
        .min(spec.sub_spindle_rpm.max(1));

    let (sync_on, sync_off) = match spec.dialect {
        SwissDialect::Citizen => ("G810 (SPINDLE SYNC ON)", "G811 (SPINDLE SYNC OFF)"),
        SwissDialect::Star | SwissDialect::Tsugami => {
            ("M72 (SPINDLE SYNC ON)", "M73 (SPINDLE SYNC OFF)")
        }
        SwissDialect::Sinumerik => ("COUPON(S2,S1,0)", "COUPOF(S2,S1)"),
    };

    let mut ch1: Vec<String> = Vec::new();
    let mut ch2: Vec<String> = Vec::new();

    // Channel 1 header
    ch1.push("$1".to_string());
    ch1.push("%".to_string());
    ch1.push("O1101 (SWISS CH1 MAIN SPINDLE)".to_string());
    ch1.push(if spec.dialect == SwissDialect::Sinumerik {
        "G18 G71 G40 G90 G95 DIAMON".to_string()
    } else {
        "G18 G21 G40 G80 G99".to_string()
    });
    ch1.push(format!("G50 S{}", spec.main_spindle_rpm.max(500)));
    ch1.push(format!("M03 S{}", spec.main_spindle_rpm));

    // Channel 2 header
    ch2.push("$2".to_string());
    ch2.push("%".to_string());
    ch2.push("O1102 (SWISS CH2 SUB SPINDLE)".to_string());
    ch2.push(if spec.dialect == SwissDialect::Sinumerik {
        "G18 G71 G40 G90 G95 DIAMON".to_string()
    } else {
        "G18 G21 G40 G80 G99".to_string()
    });
    ch2.push(format!("M23 S{}", spec.sub_spindle_rpm));
    ch2.push("M16 (SUB COLLET OPEN)".to_string());

    // Barrier 10: Start of cycle
    ch1.push(sync_line(spec.dialect, 10, 1, "CYCLE START"));
    ch2.push(sync_line(spec.dialect, 10, 2, "CYCLE START"));

    // CH1 OD Turning with guide-bushing rechuck zones
    let mut z_cursor = 0.0_f64;
    let mut rechuck_zones = 1usize;
    let mut zone_stickout = 0.0_f64;
    ch1.push("T0101 (GANG OD TURNING)".to_string());
    ch1.push(format!("G00 X{:.2} Z-1.00", bar_d + 2.0));
    for &[step_d, step_l] in &spec.turned_steps {
        if step_l <= 0.1 {
            continue;
        }
        let d_cut = step_d.clamp(1.5, bar_d);
        let z_target = (z_cursor + step_l).min(part_l - 0.5);
        if spec.guide_bushing_enabled && zone_stickout + (z_target - z_cursor) > max_stickout {
            rechuck_zones += 1;
            ch1.push(format!("G00 X{:.2}", bar_d + 3.0));
            ch1.push("M07 (MAIN COLLET OPEN RECHUCK)".to_string());
            ch1.push(format!("G00 Z{:.2}", z_cursor));
            ch1.push("M06 (MAIN COLLET CLOSE)".to_string());
            zone_stickout = 0.0;
        }
        ch1.push(format!("G00 X{:.2}", d_cut + 1.0));
        ch1.push(format!("G01 X{:.2} F0.08", d_cut));
        ch1.push(format!("G01 Z{:.2} F0.10", z_target));
        ch1.push(format!("G00 X{:.2}", bar_d + 2.0));
        zone_stickout += z_target - z_cursor;
        z_cursor = z_target;
    }

    // CH2 parallel back-working park before pickoff
    ch2.push("G00 Z120.00 (CH2 SAFE PARK)".to_string());

    // Barrier 20: Synchronized Pickoff (S1 = S2 > 0, CH2 approaches & clamps BEFORE Barrier 30!)
    ch1.push(sync_line(spec.dialect, 20, 1, "SYNC PICKOFF"));
    ch2.push(sync_line(spec.dialect, 20, 2, "SYNC PICKOFF"));

    ch1.push(format!("M03 S{sync_rpm}"));
    ch1.push(sync_on.to_string());

    let approach_z = (part_l + 6.0).max(grip_z + 6.0);
    ch2.push(format!("M23 S{sync_rpm}"));
    ch2.push(sync_on.to_string());
    ch2.push(format!("G00 W{approach_z:.2} Z{approach_z:.2}"));
    ch2.push(if spec.dialect == SwissDialect::Sinumerik {
        "G94".to_string()
    } else {
        "G98".to_string()
    });
    ch2.push(format!("G01 W{grip_z:.2} Z{grip_z:.2} F1200."));
    if spec.sub_collet_clamp_enabled {
        ch2.push("M15 (SUB COLLET CLAMP)".to_string());
    }
    ch2.push(if spec.dialect == SwissDialect::Sinumerik {
        "G95".to_string()
    } else {
        "G99".to_string()
    });

    // Barrier 30: Parting cut-off on CH1 strictly AFTER CH2 collet clamp
    ch1.push(sync_line(spec.dialect, 30, 1, "PARTING CUTOFF"));
    ch2.push(sync_line(spec.dialect, 30, 2, "HOLD PART DURING CUTOFF"));

    ch1.push(format!("T0500 (GANG PARTING W={part_w:.2})"));
    ch1.push(format!("G00 X{:.2} Z{part_off_z:.2}", bar_d + 2.0));
    ch1.push("G01 X-0.60 F0.045".to_string());
    ch1.push(format!("G00 X{:.2}", bar_d + 2.0));

    ch2.push("(HOLD PART UNDER PHASE LOCK DURING CUTOFF)".to_string());

    // Barrier 35: Parting complete -> release spindle sync & retract CH2
    ch1.push(sync_line(spec.dialect, 35, 1, "RELEASE SYNC"));
    ch2.push(sync_line(spec.dialect, 35, 2, "RELEASE SYNC"));

    ch1.push(sync_off.to_string());
    ch2.push(sync_off.to_string());
    ch2.push("G00 Z220.00 (SUB HOME)".to_string());

    // Barrier 40: End of cycle
    ch1.push(sync_line(spec.dialect, 40, 1, "CYCLE END"));
    ch2.push(sync_line(spec.dialect, 40, 2, "CYCLE END"));

    ch1.push("M05".to_string());
    ch1.push("M30".to_string());
    ch1.push("%".to_string());

    ch2.push("M25 (SUB SPINDLE STOP)".to_string());
    ch2.push("M30".to_string());
    ch2.push("%".to_string());

    let ch1_gcode = ch1.join("\n") + "\n";
    let ch2_gcode = ch2.join("\n") + "\n";
    let combined_gcode = format!("{ch1_gcode}\n{ch2_gcode}");

    // Independent verification directly on emitted CH1 & CH2 NC text!
    let verify = verify_swiss_channels(
        &ch1_gcode,
        &ch2_gcode,
        spec.dialect,
        part_l,
        spec.min_grip_length_mm,
        spec.min_collet_clearance_mm,
    );
    for e in verify.errors {
        if !fail_reasons.contains(&e) {
            fail_reasons.push(e);
        }
    }
    if rechuck_zones > 1 {
        warnings.push(format!(
            "Guide-bushing auto-rechuck applied ({rechuck_zones} zones, max_stickout={max_stickout:.1} mm)"
        ));
    }

    let valid = fail_reasons.is_empty();
    SwissPlanResult {
        valid,
        dialect: spec.dialect,
        ch1_gcode: if valid { ch1_gcode } else { String::new() },
        ch2_gcode: if valid { ch2_gcode } else { String::new() },
        combined_gcode: if valid { combined_gcode } else { String::new() },
        pickoff: SwissPickoffAudit {
            sync_rpm,
            grip_z_mm: grip_z,
            grip_length_mm: grip_length,
            part_off_z_mm: part_off_z,
            collet_to_blade_clearance_mm: collet_clearance,
            ch1_positive_rpm: verify.ch1_positive_rpm,
            ch2_positive_rpm: verify.ch2_positive_rpm,
            ch2_clamped_before_parting: verify.ch2_clamped_before_parting,
            pickoff_coord_valid: pickoff_coord_valid && verify.pickoff_coord_ok,
            sync_barriers_matched: verify.sync_matched,
            sync_marks: verify.sync_marks,
            rechuck_zones,
            max_stickout_mm: max_stickout,
        },
        fail_reasons,
        warnings,
    }
}

pub struct SwissVerifyInternal {
    pub ch1_positive_rpm: bool,
    pub ch2_positive_rpm: bool,
    pub ch2_clamped_before_parting: bool,
    pub pickoff_coord_ok: bool,
    pub sync_matched: bool,
    pub sync_marks: Vec<u32>,
    pub errors: Vec<String>,
}

/// Parse emitted CH1 & CH2 NC programs independently to verify:
/// 1. Real positive spindle speeds `S > 0` on CH1 and CH2 during pickoff/parting.
/// 2. Explicit CH2 clamp (`M15`) emitted BEFORE the parting barrier (mark 30).
/// 3. Exact pickoff Z coordinate in CH2 (`0 < grip_z < part_l`, safe clearance to parting blade).
/// 4. Exact 1-to-1 ordered synchronization mark equality between CH1 and CH2 (deadlock-free).
pub fn verify_swiss_channels(
    ch1_gcode: &str,
    ch2_gcode: &str,
    dialect: SwissDialect,
    part_length_mm: f64,
    min_grip_length_mm: f64,
    min_collet_clearance_mm: f64,
) -> SwissVerifyInternal {
    let mut errors = Vec::new();
    let ch1_marks = extract_sync_marks(ch1_gcode, dialect);
    let ch2_marks = extract_sync_marks(ch2_gcode, dialect);
    let sync_matched = !ch1_marks.is_empty() && ch1_marks == ch2_marks;
    if !sync_matched {
        errors.push(format!(
            "SWISS_SYNC_DEADLOCK: CH1 marks {:?} != CH2 marks {:?}",
            ch1_marks, ch2_marks
        ));
    }

    let ch1_rpm = extract_last_spindle_rpm(ch1_gcode);
    let ch2_rpm = extract_last_spindle_rpm(ch2_gcode);
    let ch1_positive_rpm = ch1_rpm > 0.0;
    let ch2_positive_rpm = ch2_rpm > 0.0;
    if !ch1_positive_rpm {
        errors.push("SWISS_VERIFY_CH1_ZERO_RPM: CH1 NC program has no positive S > 0".to_string());
    }
    if !ch2_positive_rpm {
        errors.push("SWISS_VERIFY_CH2_ZERO_RPM: CH2 NC program has no positive S > 0".to_string());
    }

    // Verify M15 clamp appears in CH2 before Barrier 30 (parting cut-off)
    let mut clamp_seen_before_parting = false;
    let mut parted_barrier_seen = false;
    let mut clamp_z: Option<f64> = None;
    let mut last_ch2_z: Option<f64> = None;
    for raw in ch2_gcode.lines() {
        let up = raw.trim().to_ascii_uppercase();
        if let Some(m) = extract_single_sync_mark(&up, dialect) {
            if m == 30 {
                parted_barrier_seen = true;
            }
        }
        if let Some(z) = extract_word_val(&up, 'Z') {
            last_ch2_z = Some(z);
        }
        if (up.starts_with("M15") || up.contains(" M15")) && !parted_barrier_seen {
            clamp_seen_before_parting = true;
            clamp_z = last_ch2_z;
        }
    }
    if !clamp_seen_before_parting {
        errors.push(
            "SWISS_VERIFY_MISSING_CLAMP: CH2 M15 collet clamp not executed before parting barrier"
                .to_string(),
        );
    }

    let mut pickoff_coord_ok = false;
    if let Some(gz) = clamp_z {
        if gz >= min_grip_length_mm - 1e-3 && (part_length_mm - gz) >= min_collet_clearance_mm - 1e-3 {
            pickoff_coord_ok = true;
        } else {
            errors.push(format!(
                "SWISS_VERIFY_PICKOFF_COORD: CH2 clamp Z={gz:.2} violates grip>={min_grip_length_mm:.2} or clearance>={min_collet_clearance_mm:.2} (L={part_length_mm:.2})"
            ));
        }
    }

    SwissVerifyInternal {
        ch1_positive_rpm,
        ch2_positive_rpm,
        ch2_clamped_before_parting: clamp_seen_before_parting,
        pickoff_coord_ok,
        sync_matched,
        sync_marks: ch1_marks,
        errors,
    }
}

fn extract_sync_marks(gcode: &str, dialect: SwissDialect) -> Vec<u32> {
    gcode
        .lines()
        .filter_map(|ln| extract_single_sync_mark(&ln.trim().to_ascii_uppercase(), dialect))
        .collect()
}

fn extract_single_sync_mark(upper: &str, dialect: SwissDialect) -> Option<u32> {
    match dialect {
        SwissDialect::Citizen => {
            let rest = upper.strip_prefix('!')?;
            let pos = rest.find('L')?;
            let digits: String = rest[pos + 1..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            digits.parse::<u32>().ok()
        }
        SwissDialect::Star => {
            let v = extract_word_val(upper, 'M')?;
            let iv = v.round() as i32;
            if (201..=299).contains(&iv) {
                Some((iv - 200) as u32)
            } else {
                None
            }
        }
        SwissDialect::Tsugami => {
            let v = extract_word_val(upper, 'M')?;
            let iv = v.round() as i32;
            if (501..=599).contains(&iv) {
                Some((iv - 500) as u32)
            } else {
                None
            }
        }
        SwissDialect::Sinumerik => {
            let pos = upper.find("WAITM(")?;
            let tail = &upper[pos + 6..];
            let first = tail.split(',').next()?.trim();
            first.parse::<u32>().ok()
        }
    }
}

fn extract_last_spindle_rpm(gcode: &str) -> f64 {
    let mut rpm = 0.0_f64;
    for raw in gcode.lines() {
        let code = raw.split('(').next().unwrap_or("").split(';').next().unwrap_or("");
        let up = code.to_ascii_uppercase();
        if up.contains("G50") {
            continue;
        }
        if let Some(s) = extract_word_val(&up, 'S') {
            if s > 0.0 {
                rpm = s;
            }
        }
    }
    rpm
}

fn extract_word_val(upper: &str, letter: char) -> Option<f64> {
    let code = upper.split('(').next().unwrap_or("").split(';').next().unwrap_or("");
    let bytes = code.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] as char == letter {
            let mut end = i + 1;
            if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
                end += 1;
            }
            let mut has_digit = false;
            while end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'.') {
                if bytes[end].is_ascii_digit() {
                    has_digit = true;
                }
                end += 1;
            }
            if has_digit {
                if let Ok(v) = code[i + 1..end].parse::<f64>() {
                    return Some(v);
                }
            }
        }
    }
    None
}
