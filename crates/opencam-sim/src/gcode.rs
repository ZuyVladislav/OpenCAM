//! Ultra-fast streaming CNC G-code parser and syntax validator in pure Rust.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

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
    let mut errors: Vec<String> = Vec::new();
    let mut first_nonempty = String::new();
    let mut last_nonempty = String::new();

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
        if upper.contains("T=\"") {
            tool_changes += 1;
        }

        let is_machine_home = upper.contains("SUPA") || upper.contains("G28") || upper.contains("G53");
        if in_transmit && diamon_active && upper.contains('X') && !is_machine_home {
            errors.push(format!(
                "Line {}: Sinumerik TRANSMIT move with DIAMON active halves radial X",
                idx + 1
            ));
        }
        for (letter, val) in extract_words(&upper) {
            match letter {
                'G' => {
                    if (val - 112.0).abs() < 1e-3 || (val - 12.1).abs() < 1e-3 {
                        polar_depth += 1;
                        cycles.insert(format!("G{val}"));
                    } else if (val - 113.0).abs() < 1e-3 || (val - 13.1).abs() < 1e-3 {
                        polar_depth -= 1;
                    } else if [0.0, 1.0, 2.0, 3.0].iter().any(|v| (val - v).abs() < 1e-3) {
                        motion_blocks += 1;
                    } else if (val - 71.0).abs() < 1e-3 {
                        if !is_sinumerik {
                            cycles.insert("G71".into());
                        }
                    } else if [32.0, 33.0, 70.0, 76.0, 81.0, 83.0]
                        .iter()
                        .any(|v| (val - v).abs() < 1e-3)
                    {
                        cycles.insert(format!("G{}", val.round() as i32));
                    }
                }
                'M' => {
                    let mi = val.round() as i32;
                    if mi == 8 {
                        coolant_on = true;
                    } else if mi == 9 {
                        coolant_on = false;
                    } else if mi == 30 || mi == 2 {
                        has_m30 = true;
                    }
                }
                'T' => {
                    if !upper.contains("T=\"") {
                        tool_changes += 1;
                    }
                }
                'F' => {
                    if val <= 0.0 {
                        errors.push(format!("Line {}: non-positive feedrate F{val}", idx + 1));
                    }
                }
                'X' if !is_machine_home => {
                    if val < x_min {
                        x_min = val;
                    }
                    if val > x_max {
                        x_max = val;
                    }
                }
                'Z' if !is_machine_home => {
                    if val < z_min {
                        z_min = val;
                    }
                    if val > z_max {
                        z_max = val;
                    }
                }
                _ => {}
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
