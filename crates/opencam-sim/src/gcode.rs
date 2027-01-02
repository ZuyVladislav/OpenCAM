//! Ultra-fast streaming CNC G-code parser and syntax validator in pure Rust.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastGCodeStats {
    pub valid: bool,
    pub line_count: usize,
    pub motion_blocks: usize,
    pub tool_changes: usize,
    pub cycles: Vec<String>,
    pub x_min: f64,
    pub x_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub polar_balanced: bool,
    pub coolant_balanced: bool,
    pub has_program_end: bool,
    pub errors: Vec<String>,
}

pub fn parse_and_verify_gcode(gcode: &str, dialect: &str) -> FastGCodeStats {
    let mut line_count = 0usize;
    let mut motion_blocks = 0usize;
    let mut tool_changes = 0usize;
    let mut cycles: BTreeSet<String> = BTreeSet::new();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut polar_depth = 0i32;
    let mut coolant_on = false;
    let mut has_m30 = false;
    let mut diamon_active = false;
    let mut in_transmit = false;
    let is_sinumerik = dialect.eq_ignore_ascii_case("sinumerik");
    let is_brother = dialect.eq_ignore_ascii_case("brother");
    let is_lathe_dialect = matches!(
        dialect.to_ascii_lowercase().as_str(),
        "fanuc_lathe" | "haas_lathe" | "mazak_lathe" | "okuma_lathe" | "sinumerik_lathe" | "lathe"
    );
    let mut errors: Vec<String> = Vec::new();
    let mut first_nonempty = String::new();
    let mut last_nonempty = String::new();
    let mut modal_motion: i32 = 0;
    let mut plane_g: i32 = 17;
    let mut incremental = false;
    let mut feed_mode: i32 = if is_lathe_dialect { 95 } else { 94 };
    let mut modal_s: f64 = 0.0;
    let mut modal_f: Option<f64> = None;
    let mut spindle_stopped = false;
    let mut active_tap_cycle: Option<i32> = None;
    let mut tap_initial_pitch: Option<f64> = None;
    let mut seen_n_labels: HashMap<i32, usize> = HashMap::new();
    let mut pq_cycle_refs: Vec<(usize, i32, Option<i32>, Option<i32>)> = Vec::new();
    let mut cur_x: f64 = 0.0;
    let mut cur_y: f64 = 0.0;
    let mut cur_z: f64 = 0.0;

    for (idx, raw) in gcode.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        line_count += 1;
        if first_nonempty.is_empty() {
            first_nonempty = trimmed.to_string();
        }
        last_nonempty = trimmed.to_string();

        if trimmed.starts_with(';') || trimmed.starts_with('%') {
            continue;
        }
        // Strip (...) comments
        let clean = strip_parens(trimmed);
        let code = clean.trim();
        if code.is_empty() {
            continue;
        }
        let upper = code.to_ascii_uppercase();
        if upper.contains("NAN") || upper.contains("INF") {
            errors.push(format!("Line {}: NaN/Inf coordinate value", idx + 1));
        }
        if upper.contains("DIAMON") {
            diamon_active = true;
        }
        if upper.contains("DIAMOF") {
            diamon_active = false;
        }
        if upper.contains("TRANSMIT") {
            polar_depth += 1;
            in_transmit = true;
            cycles.insert("TRANSMIT".into());
        }
        if upper.contains("TRAFOOF") {
            polar_depth -= 1;
            in_transmit = false;
        }
        if upper.contains("CYCLE83") {
            cycles.insert("CYCLE83".into());
            if upper.contains("F") && upper.find("F").unwrap_or(usize::MAX) < upper.find("CYCLE83").unwrap_or(0) {
                errors.push(format!("Line {}: Sinumerik CYCLE83 cannot have inline F feed", idx + 1));
            }
        }
        if upper.contains("CYCLE97") {
            cycles.insert("CYCLE97".into());
        }
        let has_cycle84 = upper.contains("CYCLE84");
        if has_cycle84 {
            cycles.insert("CYCLE84".into());
        }
        if upper.contains("T=\"") {
            tool_changes += 1;
            if feed_mode == 93 {
                errors.push(format!(
                    "Line {}: G93 inverse-time feed mode active across tool change without G94 cancel",
                    idx + 1
                ));
            }
        }

        let is_machine_home = upper.contains("SUPA") || upper.contains("G28") || upper.contains("G53");
        if in_transmit && diamon_active && upper.contains('X') && !is_machine_home {
            errors.push(format!(
                "Line {}: Sinumerik TRANSMIT move with DIAMON active halves radial X",
                idx + 1
            ));
        }
        // Record leading block label N<num> (first occurrence line) for G70/G71/G72 P..Q validation
        if let Some(rest_n) = upper.strip_prefix('N') {
            let digits: String = rest_n.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                if let Ok(n_val) = digits.parse::<i32>() {
                    seen_n_labels.entry(n_val).or_insert(idx + 1);
                }
            }
        }
        let mut line_x: Option<f64> = None;
        let mut line_y: Option<f64> = None;
        let mut line_z: Option<f64> = None;
        let mut line_r: Option<f64> = None;
        let mut line_p: Option<f64> = None;
        let mut line_q: Option<f64> = None;
        let mut line_i: Option<f64> = None;
        let mut line_f: Option<f64> = None;
        let mut line_s: Option<f64> = None;
        let mut line_has_rotary = false;
        let mut line_has_canned = false;
        let mut line_cancels_cycle = false;
        let mut line_starts_tap: Option<i32> = None;
        let mut line_starts_brother_tap = false;
        let mut line_has_g96_or_clamp = upper.contains("LIMS");
        let mut line_has_g97 = false;
        let mut line_has_tool_change = false;
        let mut line_has_m30 = false;
        let mut line_has_m05 = upper.contains("M1=5");
        let mut line_has_spindle_on = upper.contains("M1=3")
            || upper.contains("M1=4")
            || upper.contains("M2=3")
            || upper.contains("M2=4")
            || upper.contains("M3=3")
            || upper.contains("M3=4");
        let mut line_g_vals: Vec<i32> = Vec::new();
        for (letter, val) in extract_words(&upper) {
            match letter {
                'G' => {
                    let gi = val.round() as i32;
                    let is_int = (val - gi as f64).abs() < 1e-3;
                    if is_int {
                        line_g_vals.push(gi);
                    }
                    if (val - 112.0).abs() < 1e-3 || (val - 12.1).abs() < 1e-3 {
                        polar_depth += 1;
                        cycles.insert(format!("G{val}"));
                    } else if (val - 113.0).abs() < 1e-3 || (val - 13.1).abs() < 1e-3 {
                        polar_depth -= 1;
                    } else if [0.0, 1.0, 2.0, 3.0].iter().any(|v| (val - v).abs() < 1e-3) {
                        motion_blocks += 1;
                        modal_motion = gi;
                        line_cancels_cycle = true;
                    } else if [17.0, 18.0, 19.0].iter().any(|v| (val - v).abs() < 1e-3) {
                        plane_g = gi;
                    } else if (val - 90.0).abs() < 1e-3 {
                        incremental = false;
                    } else if (val - 91.0).abs() < 1e-3 {
                        incremental = true;
                    } else if (val - 93.0).abs() < 1e-3 {
                        feed_mode = 93;
                    } else if (val - 94.0).abs() < 1e-3 {
                        feed_mode = 94;
                    } else if (val - 95.0).abs() < 1e-3 || (is_lathe_dialect && (val - 99.0).abs() < 1e-3) {
                        feed_mode = 95;
                    } else if is_lathe_dialect && (val - 98.0).abs() < 1e-3 {
                        feed_mode = 94;
                    } else if [50.0, 92.0, 96.0].iter().any(|v| (val - v).abs() < 1e-3) {
                        line_has_g96_or_clamp = true;
                    } else if (val - 97.0).abs() < 1e-3 {
                        line_has_g97 = true;
                    } else if (val - 80.0).abs() < 1e-3 {
                        line_cancels_cycle = true;
                    } else if (val - 71.0).abs() < 1e-3 {
                        if !is_sinumerik {
                            cycles.insert("G71".into());
                        }
                    } else if is_brother && ((val - 77.0).abs() < 1e-3 || (val - 78.0).abs() < 1e-3) {
                        cycles.insert(format!("G{gi}"));
                        line_has_canned = true;
                        line_starts_brother_tap = true;
                    } else if [32.0, 33.0, 70.0, 74.0, 76.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0, 89.0]
                        .iter()
                        .any(|v| (val - v).abs() < 1e-3)
                    {
                        cycles.insert(format!("G{gi}"));
                        if (81.0..=89.0).contains(&val) {
                            line_has_canned = true;
                            if gi == 84 {
                                line_starts_tap = Some(84);
                            } else {
                                line_cancels_cycle = true;
                            }
                        } else if gi == 74 {
                            line_has_canned = true;
                            line_starts_tap = Some(74);
                        }
                    }
                }
                'M' => {
                    let mi = val.round() as i32;
                    if mi == 8 {
                        coolant_on = true;
                    } else if mi == 9 {
                        coolant_on = false;
                    } else if matches!(mi, 3 | 4 | 13 | 14 | 23 | 24 | 33 | 34 | 133 | 134 | 203 | 204) {
                        line_has_spindle_on = true;
                    } else if mi == 5 {
                        line_has_m05 = true;
                    } else if mi == 6 {
                        line_has_tool_change = true;
                        line_cancels_cycle = true;
                    } else if mi == 30 || mi == 2 {
                        has_m30 = true;
                        line_has_m30 = true;
                        line_cancels_cycle = true;
                    }
                }
                'T' => {
                    if !upper.contains("T=\"") {
                        tool_changes += 1;
                    }
                }
                'S' => {
                    line_s = Some(val);
                }
                'F' => {
                    line_f = Some(val);
                    if val <= 0.0 {
                        errors.push(format!("Line {}: non-positive feedrate F{val}", idx + 1));
                    } else {
                        modal_f = Some(val);
                    }
                }
                'I' => {
                    line_i = Some(val);
                }
                'P' => {
                    line_p = Some(val);
                }
                'Q' => {
                    line_q = Some(val);
                }
                'A'..='C' => {
                    line_has_rotary = true;
                }
                'X' if !is_machine_home => {
                    line_x = Some(val);
                    if val < x_min {
                        x_min = val;
                    }
                    if val > x_max {
                        x_max = val;
                    }
                }
                'Y' if !is_machine_home => {
                    line_y = Some(val);
                }
                'Z' if !is_machine_home => {
                    line_z = Some(val);
                    if val < z_min {
                        z_min = val;
                    }
                    if val > z_max {
                        z_max = val;
                    }
                }
                'R' => {
                    line_r = Some(val);
                }
                _ => {}
            }
        }

        if let Some(sv) = line_s {
            if !line_has_g96_or_clamp || line_has_g97 {
                modal_s = sv;
            }
        }
        if line_has_spindle_on {
            spindle_stopped = false;
        }
        if line_has_m05 && !line_has_spindle_on {
            spindle_stopped = true;
        }

        // Collect G70/G71/G72 P..Q contour label references (exclude Sinumerik G70/G71 unit codes)
        if !is_sinumerik {
            for &cyc_g in &[70, 71, 72] {
                if line_g_vals.contains(&cyc_g) && (line_p.is_some() || line_q.is_some()) {
                    pq_cycle_refs.push((
                        idx + 1,
                        cyc_g,
                        line_p.map(|v| v.round() as i32),
                        line_q.map(|v| v.round() as i32),
                    ));
                }
            }
        }

        // G74 on lathes without R+Z (or with Q) is a peck-grooving cycle, not tapping
        if line_starts_tap == Some(74)
            && is_lathe_dialect
            && !(line_r.is_some() && line_z.is_some() && line_q.is_none())
        {
            line_starts_tap = None;
        }

        if line_has_tool_change && feed_mode == 93 {
            errors.push(format!(
                "Line {}: G93 inverse-time feed mode active at tool change without G94 cancel",
                idx + 1
            ));
        }
        if line_has_m30 && feed_mode == 93 {
            errors.push(format!(
                "Line {}: G93 inverse-time feed mode left active at program end without G94 cancel",
                idx + 1
            ));
        }

        if has_cycle84 {
            if feed_mode == 93 {
                errors.push(format!(
                    "Line {}: Sinumerik CYCLE84 executed while G93 inverse-time feed mode is active",
                    idx + 1
                ));
            }
            if spindle_stopped {
                errors.push(format!(
                    "Line {}: Sinumerik CYCLE84 executed while spindle is stopped (M05)",
                    idx + 1
                ));
            }
        }

        // Cancel active modal tapping cycle on G80 / G00..G03 / other canned cycle / M06 / M30
        if line_cancels_cycle && line_starts_tap.is_none() && !line_starts_brother_tap {
            active_tap_cycle = None;
            tap_initial_pitch = None;
        }

        if line_starts_brother_tap {
            let bro_g = if line_g_vals.contains(&78) { 78 } else { 77 };
            active_tap_cycle = Some(bro_g);
            tap_initial_pitch = None;
            if feed_mode == 93 {
                errors.push(format!(
                    "Line {}: Brother G77/G78 tapping executed while G93 inverse-time feed mode is active",
                    idx + 1
                ));
            }
            if spindle_stopped {
                errors.push(format!(
                    "Line {}: Brother G{bro_g} tapping executed while spindle is stopped (M05)",
                    idx + 1
                ));
            }
            let eff_s = line_s.unwrap_or(modal_s);
            if eff_s <= 0.0 {
                errors.push(format!(
                    "Line {}: Brother G77/G78 tapping requires positive spindle speed S > 0 (got S={eff_s})",
                    idx + 1
                ));
            }
            match line_i {
                None => errors.push(format!(
                    "Line {}: Brother G{bro_g} tapping missing required positive pitch I > 0",
                    idx + 1
                )),
                Some(iv) if iv <= 0.0 => errors.push(format!(
                    "Line {}: Brother G{bro_g} tapping requires positive pitch I > 0 (got I={iv})",
                    idx + 1
                )),
                Some(iv) => {
                    tap_initial_pitch = Some(iv);
                }
            }
        } else if let Some(tap_g) = line_starts_tap {
            active_tap_cycle = Some(tap_g);
            tap_initial_pitch = None;
            let eff_s = line_s.unwrap_or(modal_s);
            let eff_f = line_f.or(modal_f);
            if feed_mode == 93 {
                errors.push(format!(
                    "Line {}: Rigid tapping G{tap_g} executed while G93 inverse-time feed mode is active",
                    idx + 1
                ));
            }
            if eff_s <= 0.0 {
                errors.push(format!(
                    "Line {}: Rigid tapping G{tap_g} has no active positive spindle speed (S={eff_s})",
                    idx + 1
                ));
            }
            if spindle_stopped {
                errors.push(format!(
                    "Line {}: Rigid tapping G{tap_g} executed while spindle is stopped (M05)",
                    idx + 1
                ));
            }
            match eff_f {
                None => errors.push(format!(
                    "Line {}: Rigid tapping G{tap_g} missing positive feedrate F",
                    idx + 1
                )),
                Some(fv) if fv <= 0.0 => {}
                Some(fv) if eff_s > 0.0 => {
                    let pitch = if feed_mode == 94 { fv / eff_s } else { fv };
                    if feed_mode == 94 && (!(0.15 - 1e-6..=15.0 + 1e-6).contains(&pitch)) {
                        errors.push(format!(
                            "Line {}: Rigid tapping G{tap_g} F={fv:.3} with S={eff_s:.1} yields implausible pitch {pitch:.4} mm/rev",
                            idx + 1
                        ));
                    } else {
                        tap_initial_pitch = Some(pitch);
                    }
                }
                _ => {}
            }
        } else if let Some(tap_g) = active_tap_cycle {
            // Modal execution of an active G84/G74/G77 tapping cycle at subsequent hole coordinates
            let has_pos = line_x.is_some() || line_y.is_some() || line_z.is_some();
            if has_pos && !is_machine_home {
                let eff_s = line_s.unwrap_or(modal_s);
                let eff_f = line_f.or(modal_f);
                if feed_mode == 93 {
                    errors.push(format!(
                        "Line {}: Modal tapping G{tap_g} position executed while G93 inverse-time feed mode is active",
                        idx + 1
                    ));
                }
                if eff_s <= 0.0 {
                    errors.push(format!(
                        "Line {}: Modal tapping G{tap_g} position has no active positive spindle speed (S={eff_s})",
                        idx + 1
                    ));
                }
                if spindle_stopped {
                    errors.push(format!(
                        "Line {}: Modal tapping G{tap_g} position executed while spindle is stopped (M05)",
                        idx + 1
                    ));
                }
                if matches!(tap_g, 77 | 78) {
                    if let Some(iv) = line_i {
                        if iv <= 0.0 {
                            errors.push(format!(
                                "Line {}: Modal Brother G{tap_g} pitch I={iv} must be > 0",
                                idx + 1
                            ));
                        } else if let Some(prev_p) = tap_initial_pitch {
                            if (iv - prev_p).abs() > (0.015_f64).max(0.01 * prev_p) {
                                errors.push(format!(
                                    "Line {}: Modal Brother G{tap_g} pitch change alters pitch from {prev_p:.4} to {iv:.4} mm/rev",
                                    idx + 1
                                ));
                            }
                        } else {
                            tap_initial_pitch = Some(iv);
                        }
                    } else if tap_initial_pitch.is_none() {
                        errors.push(format!(
                            "Line {}: Modal Brother G{tap_g} missing required pitch I > 0",
                            idx + 1
                        ));
                    }
                } else if let Some(fv) = eff_f {
                    if fv > 0.0 && eff_s > 0.0 {
                        let pitch = if feed_mode == 94 { fv / eff_s } else { fv };
                        if feed_mode == 94 && !(0.15 - 1e-6..=15.0 + 1e-6).contains(&pitch) {
                            errors.push(format!(
                                "Line {}: Modal tapping G{tap_g} F={fv:.3} with S={eff_s:.1} yields implausible pitch {pitch:.4} mm/rev",
                                idx + 1
                            ));
                        } else if let Some(prev_p) = tap_initial_pitch {
                            if (pitch - prev_p).abs() > (0.015_f64).max(0.01 * prev_p) {
                                errors.push(format!(
                                    "Line {}: Modal tapping G{tap_g} feed/RPM change alters pitch from {prev_p:.4} to {pitch:.4} mm/rev",
                                    idx + 1
                                ));
                            }
                        } else {
                            tap_initial_pitch = Some(pitch);
                        }
                    }
                }
            }
        }

        // In G93 inverse-time mode every G01/G02/G03 cutting move must specify explicit F
        let has_move_coord = line_x.is_some() || line_y.is_some() || line_z.is_some() || line_has_rotary;
        let has_cutting_g = line_g_vals.iter().any(|&g| g == 1 || g == 2 || g == 3)
            || (line_g_vals.is_empty() && matches!(modal_motion, 1..=3));
        // Cutting move / canned cycle while spindle is explicitly stopped (M05)
        if spindle_stopped
            && !is_machine_home
            && ((has_cutting_g && has_move_coord) || line_has_canned)
        {
            errors.push(format!(
                "Line {}: SPINDLE_STOPPED_DURING_CUT: cutting move executed while spindle is stopped (M05)",
                idx + 1
            ));
        }
        if feed_mode == 93
            && has_cutting_g
            && has_move_coord
            && !line_has_canned
            && !is_machine_home
            && line_f.is_none()
        {
            errors.push(format!(
                "Line {}: G93 inverse-time cutting move missing required inline F word",
                idx + 1
            ));
        }

        if !is_machine_home {
            let nx = match line_x {
                Some(v) => if incremental { cur_x + v } else { v },
                None => cur_x,
            };
            let ny = match line_y {
                Some(v) => if incremental { cur_y + v } else { v },
                None => cur_y,
            };
            let nz = match line_z {
                Some(v) => if incremental { cur_z + v } else { v },
                None => cur_z,
            };
            if (modal_motion == 2 || modal_motion == 3)
                && !line_has_canned
                && (line_x.is_some() || line_y.is_some() || line_z.is_some())
            {
                if let Some(r_val) = line_r {
                    let r_abs = r_val.abs();
                    let (du, dv) = match plane_g {
                        18 => (if diamon_active { (nx - cur_x) * 0.5 } else { nx - cur_x }, nz - cur_z),
                        19 => (ny - cur_y, nz - cur_z),
                        _ => (nx - cur_x, ny - cur_y),
                    };
                    let chord = (du * du + dv * dv).sqrt();
                    if r_abs <= 1e-6 || chord > 2.0 * r_abs + 1e-3 {
                        errors.push(format!(
                            "Line {}: geometrically impossible arc R{:.3} for chord {:.3} mm",
                            idx + 1,
                            r_val,
                            chord
                        ));
                    }
                }
            }
            cur_x = nx;
            cur_y = ny;
            cur_z = nz;
        }
    }

    for (ref_line, cyc_g, p_opt, q_opt) in &pq_cycle_refs {
        match (p_opt, q_opt) {
            (Some(p_lbl), Some(q_lbl)) => {
                let p_line = seen_n_labels.get(p_lbl).copied();
                let q_line = seen_n_labels.get(q_lbl).copied();
                match (p_line, q_line) {
                    (Some(pl), Some(ql)) if ql >= pl => {}
                    (Some(pl), Some(ql)) => {
                        errors.push(format!(
                            "Line {ref_line}: Turning cycle G{cyc_g} contour labels reversed (N{q_lbl} at line {ql} precedes N{p_lbl} at line {pl})"
                        ));
                    }
                    _ => {
                        errors.push(format!(
                            "Line {ref_line}: Turning cycle G{cyc_g} references undefined block labels N{p_lbl}..N{q_lbl}"
                        ));
                    }
                }
            }
            _ => {
                errors.push(format!(
                    "Line {ref_line}: Turning cycle G{cyc_g} missing paired P/Q contour block labels"
                ));
            }
        }
    }

    if !has_m30 {
        errors.push("Missing M30/M02 program end".into());
    }
    if polar_depth != 0 {
        errors.push(format!("Unbalanced polar interpolation mode (depth={polar_depth})"));
    }
    if (dialect == "haas" || dialect == "fanuc") && (first_nonempty != "%" || last_nonempty != "%") {
        errors.push("Missing % tape delimiters".into());
    }

    if !x_min.is_finite() {
        x_min = 0.0;
        x_max = 0.0;
    }
    if !z_min.is_finite() {
        z_min = 0.0;
        z_max = 0.0;
    }

    FastGCodeStats {
        valid: errors.is_empty(),
        line_count,
        motion_blocks,
        tool_changes,
        cycles: cycles.into_iter().collect(),
        x_min: (x_min * 1000.0).round() / 1000.0,
        x_max: (x_max * 1000.0).round() / 1000.0,
        z_min: (z_min * 1000.0).round() / 1000.0,
        z_max: (z_max * 1000.0).round() / 1000.0,
        polar_balanced: polar_depth == 0,
        coolant_balanced: !coolant_on,
        has_program_end: has_m30,
        errors,
    }
}

fn strip_parens(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    for ch in s.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn extract_words(s: &str) -> Vec<(char, f64)> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        if ch.is_ascii_uppercase() {
            let start = i + 1;
            let mut end = start;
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
                if let Ok(v) = s[start..end].parse::<f64>() {
                    out.push((ch, v));
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_gcode_rejects_impossible_arc_radius() {
        let nc = "%\nO1000\nG21 G17 G90\nG00 X0. Y0. Z10.\nG01 Z-2. F100.\nG02 X20. Y0. R3. F200.\nG00 Z10.\nM30\n%\n";
        let rep = parse_and_verify_gcode(nc, "fanuc");
        assert!(!rep.valid, "impossible arc R3 on 20mm chord must fail");
        assert!(rep.errors.iter().any(|e| e.contains("impossible arc")));
    }

    #[test]
    fn test_new_p1_02_fast_gcode_rejects_g93_g84_and_modal_tap_feed_change() {
        // 1. G84 executed while G93 inverse-time mode is active
        let bad_g93_tap = "%\nO1001\nG17 G21 G90\nS1500 M03\nG93 G01 X25. F80.\nG84 X30. Y15. Z-10. R3. F500.\nG80\nM30\n%\n";
        let rep1 = parse_and_verify_gcode(bad_g93_tap, "haas");
        assert!(!rep1.valid, "G84 during active G93 must fail fast Rust verifier: {rep1:?}");
        assert!(rep1.errors.iter().any(|e| e.contains("G93")), "Expected G93 error, got {rep1:?}");

        // 2. Modal G84 feed change on second hole (1.25 -> 0.625 mm/rev)
        let bad_modal = "%\nO1002\nG17 G21 G40 G80 G90 G94\nT03 M06\nS400 M03\nG84 X30. Y15. Z-10. R3. F500.\nX31. F250.\nG80\nM30\n%\n";
        let rep2 = parse_and_verify_gcode(bad_modal, "haas");
        assert!(!rep2.valid, "Modal G84 pitch drift must fail fast Rust verifier: {rep2:?}");
        assert!(rep2.errors.iter().any(|e| e.contains("pitch")), "Expected pitch drift error, got {rep2:?}");

        // 3. Brother G77 and Sinumerik CYCLE84 during active G93 must fail
        let bad_brother = "G17 G21 G90\nS400 M03\nG93 G01 X10. F50.\nG77 X30. Y15. Z-10. R3. I1.25\nG80\nM30\n";
        assert!(!parse_and_verify_gcode(bad_brother, "brother").valid);
        let bad_sin = "G17 G21 G90\nS400 M03\nG93 G01 X10. F50.\nCYCLE84(3,0,2,-10,0,0,3,,1.25,0,400,400)\nM30\n";
        assert!(!parse_and_verify_gcode(bad_sin, "sinumerik").valid);

        // 4. Clean G93 -> G94 -> G84 with consistent pitch must PASS
        let clean = "%\nO1003\nG17 G21 G40 G80 G90 G94\nS1500 M03\nG93 G01 X25. F80.\nG94\nS400 M03\nG84 X30. Y15. Z-10. R3. F500.\nX40. Y15.\nG80\nM30\n%\n";
        let rep_ok = parse_and_verify_gcode(clean, "haas");
        assert!(rep_ok.valid, "Valid G93->G94->G84 must pass: {rep_ok:?}");

        // 5. Brother G77 without I pitch or with modal I pitch drift must FAIL
        let bro_no_i = "G17 G21 G90\nS400 M03\nG77 X30. Y15. Z-10. R3.\nG80\nM30\n";
        assert!(!parse_and_verify_gcode(bro_no_i, "brother").valid);
        let bro_modal_drift = "G17 G21 G90\nS400 M03\nG77 X30. Y15. Z-10. R3. I1.25\nX40. I0.5\nG80\nM30\n";
        assert!(!parse_and_verify_gcode(bro_modal_drift, "brother").valid);
    }
}
