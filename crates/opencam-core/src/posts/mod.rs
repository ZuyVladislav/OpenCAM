//! All 9 industrial CNC postprocessors in pure Rust (0% Python):
//! Fanuc, Haas, Siemens Sinumerik 840D, Heidenhain TNC, Mazak, Okuma, Syntec, Brother, Balt-System NC-210.

pub mod heidenhain;
pub mod iso;
pub mod sinumerik;

use crate::model::{
    ClProgram, ControllerInfo, ControllerKind, MachineConfig, PostOptions,
};

/// Return metadata for all 9 built-in CNC controllers.
pub fn list_controllers() -> Vec<ControllerInfo> {
    ControllerKind::ALL
        .iter()
        .map(|&c| {
            let (tap, rtcp) = match c {
                ControllerKind::Fanuc => ("M29 S<rpm> / G84 F=<S*pitch>", "G43.4 / G49"),
                ControllerKind::Haas => ("S<rpm> M03 / G84 F=<S*pitch>", "G234 / G49"),
                ControllerKind::Sinumerik => ("CYCLE84(..., pitch, 0, rpm, rpm)", "TRAORI / TRAFOOF"),
                ControllerKind::Heidenhain => ("TOOL CALL Z S<rpm> / CYCL DEF 207", "M128 / M129"),
                ControllerKind::Mazak => ("M29 S<rpm> / G84 F=<S*pitch>", "G43.4 / G49"),
                ControllerKind::Okuma => ("M29 S<rpm> / G84 F=<S*pitch>", "G169 / G49"),
                ControllerKind::Syntec => ("M29 S<rpm> / G84 F=<S*pitch>", "G43.4 / G49"),
                ControllerKind::Brother => ("G77 Z.. R.. I<pitch> S<rpm>", "G43.4 / G49"),
                ControllerKind::Baltsystem => ("G97 S<rpm> M03 / G84 F=<S*pitch>", "G43.4 / G49"),
            };
            ControllerInfo {
                key: c.key().to_string(),
                display_name: c.display_name().to_string(),
                file_extension: c.file_extension().to_string(),
                rigid_tap_syntax: tap.to_string(),
                rtcp_syntax: rtcp.to_string(),
            }
        })
        .collect()
}

/// Post-process a `ClProgram` into target CNC controller G-code with injection & modal guards.
pub fn post_process(
    controller: ControllerKind,
    program: &ClProgram,
    machine: &MachineConfig,
    options: &PostOptions,
) -> Result<String, String> {
    validate_post_options(options)?;
    match controller {
        ControllerKind::Sinumerik => sinumerik::emit_sinumerik(program, machine, options),
        ControllerKind::Heidenhain => heidenhain::emit_heidenhain(program, machine, options),
        iso_ctrl => iso::emit_iso(iso_ctrl, program, machine, options),
    }
}

/// Validate `wcs_code`, `custom_header_lines`, `custom_footer_lines` against coordinate and multiline injection.
pub fn validate_post_options(options: &PostOptions) -> Result<(), String> {
    validate_wcs_code(&options.wcs_code)?;
    if !options.arc_chord_tol_mm.is_finite()
        || options.arc_chord_tol_mm <= 0.0
        || options.arc_chord_tol_mm > 0.05
    {
        return Err(format!(
            "Invalid arc_chord_tol_mm: {} (must be in (0, 0.05])",
            options.arc_chord_tol_mm
        ));
    }
    for (idx, line) in options.custom_header_lines.iter().enumerate() {
        validate_custom_user_line(line, &format!("custom_header_lines[{idx}]"))?;
    }
    for (idx, line) in options.custom_footer_lines.iter().enumerate() {
        validate_custom_user_line(line, &format!("custom_footer_lines[{idx}]"))?;
    }
    Ok(())
}

/// Whitelist WCS work offsets (`G54..G59` or `G54.1 P1..P99`) to prevent multiline/axis injection.
pub fn validate_wcs_code(raw: &str) -> Result<String, String> {
    if raw.contains('\n') || raw.contains('\r') || raw.contains(';') {
        return Err("INJECTION_REJECTED: multiline or comment delimiter in wcs_code".to_string());
    }
    let norm = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_uppercase();
    if matches!(norm.as_str(), "G54" | "G55" | "G56" | "G57" | "G58" | "G59") {
        return Ok(norm);
    }
    if let Some(rest) = norm.strip_prefix("G54.1 P") {
        if let Ok(p) = rest.parse::<u32>() {
            if (1..=99).contains(&p) {
                return Ok(format!("G54.1 P{p}"));
            }
        }
    }
    Err(format!(
        "INJECTION_REJECTED: invalid wcs_code '{raw}' (expected G54..G59 or G54.1 P1..P99)"
    ))
}

/// Reject coordinate words, motion commands, spindle/tool changes, and multiline characters in custom lines.
pub fn validate_custom_user_line(line: &str, field: &str) -> Result<(), String> {
    if line.contains('\n') || line.contains('\r') || line.contains('\0') {
        return Err(format!(
            "INJECTION_REJECTED: newline/control character in {field}"
        ));
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    // Pure single-line comments are safe if they don't break out of parens
    if trimmed.starts_with(';') {
        return Ok(());
    }
    if trimmed.starts_with('(') && trimmed.ends_with(')') && !trimmed[1..trimmed.len() - 1].contains(['(', ')']) {
        return Ok(());
    }
    // Allow strictly non-motion safe modal codes (e.g. M01, M00, G90, G94)
    let upper = trimmed.to_ascii_uppercase();
    for tok in upper.split_whitespace() {
        if matches!(tok, "M00" | "M01" | "G90" | "G94" | "G95" | "G40" | "G80") {
            continue;
        }
        return Err(format!(
            "INJECTION_REJECTED: forbidden coordinate/motion token '{tok}' in {field}"
        ));
    }
    Ok(())
}

/// Transliterate Cyrillic and strip unsafe delimiters (`(`, `)`, `;`, `%`, control chars) for CNC comments.
pub fn sanitize_comment(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(ch, '(' | ')' | ';' | '%' | '\n' | '\r') {
            continue;
        }
        let mapped: Option<&str> = match ch {
            'А' => Some("A"), 'Б' => Some("B"), 'В' => Some("V"), 'Г' => Some("G"),
            'Д' => Some("D"), 'Е' | 'Ё' => Some("E"), 'Ж' => Some("ZH"), 'З' => Some("Z"),
            'И' => Some("I"), 'Й' => Some("J"), 'К' => Some("K"), 'Л' => Some("L"),
            'М' => Some("M"), 'Н' => Some("N"), 'О' => Some("O"), 'П' => Some("P"),
            'Р' => Some("R"), 'С' => Some("S"), 'Т' => Some("T"), 'У' => Some("U"),
            'Ф' => Some("F"), 'Х' => Some("X"), 'Ц' => Some("CZ"), 'Ч' => Some("CH"),
            'Ш' => Some("SH"), 'Щ' => Some("SHH"), 'Ъ' | 'Ь' => Some(""), 'Ы' => Some("Y"),
            'Э' => Some("E"), 'Ю' => Some("YU"), 'Я' => Some("YA"),
            'а' => Some("a"), 'б' => Some("b"), 'в' => Some("v"), 'г' => Some("g"),
            'д' => Some("d"), 'е' | 'ё' => Some("e"), 'ж' => Some("zh"), 'з' => Some("z"),
            'и' => Some("i"), 'й' => Some("j"), 'к' => Some("k"), 'л' => Some("l"),
            'м' => Some("m"), 'н' => Some("n"), 'о' => Some("o"), 'п' => Some("p"),
            'р' => Some("r"), 'с' => Some("s"), 'т' => Some("t"), 'у' => Some("u"),
            'ф' => Some("f"), 'х' => Some("x"), 'ц' => Some("cz"), 'ч' => Some("ch"),
            'ш' => Some("sh"), 'щ' => Some("shh"), 'ъ' | 'ь' => Some(""), 'ы' => Some("y"),
            'э' => Some("e"), 'ю' => Some("yu"), 'я' => Some("ya"),
            'Ø' => Some("D"), 'ø' => Some("d"), '°' => Some("deg"), '—' | '–' => Some("-"),
            _ => None,
        };
        if let Some(m) = mapped {
            out.push_str(m);
        } else if (' '..='~').contains(&ch) {
            out.push(ch);
        } else {
            out.push(' ');
        }
    }
    out.trim().to_string()
}

/// Format CNC coordinate with trailing decimal point (e.g. `27.0 -> "27."`, `1.500 -> "1.5"`).
pub fn fmt_num(val: f64, decimals: usize) -> String {
    let v = if !val.is_finite() || val.abs() < 5e-5 {
        0.0
    } else {
        val
    };
    let s = format!("{v:.decimals$}");
    s.trim_end_matches('0').to_string()
}

/// Apply optional `N10`, `N20`, ... line numbers without touching `%`, `Oxxxx`, comments, or existing `N`-labels.
pub fn apply_line_numbers(lines: Vec<String>, options: &PostOptions) -> Vec<String> {
    if !options.use_line_numbers {
        return lines;
    }
    let step = options.line_number_step.max(1);
    let mut n = options.line_number_start.max(1);
    // Reserve N-labels already emitted by G71/G85 cycles
    let used_n: std::collections::HashSet<u32> = lines
        .iter()
        .filter_map(|ln| {
            let t = ln.trim_start();
            t.strip_prefix('N')
                .and_then(|r| r.split_whitespace().next())
                .and_then(|tok| tok.parse::<u32>().ok())
        })
        .collect();

    lines
        .into_iter()
        .map(|ln| {
            let t = ln.trim();
            if t.is_empty()
                || t == "%"
                || t.starts_with('O')
                || t.starts_with('(')
                || t.starts_with(';')
                || t.starts_with('N')
            {
                ln
            } else {
                while used_n.contains(&n) {
                    n += step;
                }
                let out = format!("N{n} {ln}");
                n += step;
                out
            }
        })
        .collect()
}
