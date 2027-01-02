//! Heidenhain TNC 640 / iTNC 530 Klartext pure Rust postprocessor (`.h`).
//!
//! Emits `BEGIN PGM ... MM`, `BLK FORM`, `TOOL CALL`, `CYCL DEF 200`, `CYCL DEF 207`,
//! `M128`/`M129` (or `FUNCTION TCPM`), `M91` safe retracts, `M30`, and `END PGM ... MM`.

use crate::model::{ClMotion, ClProgram, MachineConfig, PostOptions};
use crate::offset2d::discretize_arc_2d;
use crate::posts::sanitize_comment;

fn fmt_hh(val: f64, decimals: usize) -> String {
    if !val.is_finite() || val.abs() < 5e-5 {
        return "+0".to_string();
    }
    let sign = if val >= 0.0 { '+' } else { '-' };
    let s = format!("{:.decimals$}", val.abs());
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "0" {
        "+0".to_string()
    } else {
        format!("{sign}{trimmed}")
    }
}

fn fmt_hh_unsigned(val: f64, decimals: usize) -> String {
    if !val.is_finite() || val.abs() < 5e-5 {
        return "0".to_string();
    }
    let s = format!("{:.decimals$}", val.abs());
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn compute_blk_form(program: &ClProgram) -> ([f64; 3], [f64; 3]) {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for op in &program.operations {
        for b in &op.blocks {
            if let Some(x) = b.x {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
            }
            if let Some(y) = b.y {
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
            if let Some(z) = b.z {
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
    }
    let p_min = [
        if x_min.is_finite() { (x_min - 5.0).floor() } else { -50.0 },
        if y_min.is_finite() { (y_min - 5.0).floor() } else { -50.0 },
        if z_min.is_finite() { (z_min - 5.0).floor() } else { -30.0 },
    ];
    let mut p_max = [
        if x_max.is_finite() { (x_max + 5.0).ceil() } else { 50.0 },
        if y_max.is_finite() { (y_max + 5.0).ceil() } else { 50.0 },
        if z_max.is_finite() { z_max.ceil().max(0.0) } else { 0.0 },
    ];
    if p_max[0] <= p_min[0] {
        p_max[0] = p_min[0] + 20.0;
    }
    if p_max[1] <= p_min[1] {
        p_max[1] = p_min[1] + 20.0;
    }
    if p_max[2] <= p_min[2] {
        p_max[2] = p_min[2] + 10.0;
    }
    (p_min, p_max)
}

pub fn emit_heidenhain(
    program: &ClProgram,
    _machine: &MachineConfig,
    options: &PostOptions,
) -> Result<String, String> {
    let pgm_name = format!("P{:04}", options.program_number);
    let (p_min, p_max) = compute_blk_form(program);
    let chord_tol = options.arc_chord_tol_mm.min(0.002);

    let mut lines: Vec<String> = Vec::with_capacity(256);
    lines.push(format!("BEGIN PGM {pgm_name} MM"));
    lines.push(format!("; {}", sanitize_comment(&options.setup_name)));
    for hdr in &options.custom_header_lines {
        if !hdr.trim().is_empty() {
            lines.push(format!("; {}", sanitize_comment(hdr)));
        }
    }
    lines.push(format!(
        "BLK FORM 0.1 Z X{} Y{} Z{}",
        fmt_hh(p_min[0], 3),
        fmt_hh(p_min[1], 3),
        fmt_hh(p_min[2], 3)
    ));
    lines.push(format!(
        "BLK FORM 0.2 X{} Y{} Z{}",
        fmt_hh(p_max[0], 3),
        fmt_hh(p_max[1], 3),
        fmt_hh(p_max[2], 3)
    ));

    let mut cur_rpm: u32 = 2000;
    let mut cur_feed: f64 = 300.0;
    let mut comp = "R0";
    let mut coolant_on = false;
    let mut spindle_on = false;
    let mut rtcp_active = false;
    let mut hsm_active = false;
    let mut cur_x = 0.0_f64;
    let mut cur_y = 0.0_f64;
    let mut cur_z = 0.0_f64;

    for op in &program.operations {
        // Peek initial spindle speed for TOOL CALL
        let op_rpm = op
            .blocks
            .iter()
            .find_map(|b| {
                if b.motion == ClMotion::SpindleOn {
                    b.spindle_rpm.map(|s| s.round().max(1.0) as u32)
                } else {
                    None
                }
            })
            .unwrap_or(cur_rpm);

        for b in &op.blocks {
            match b.motion {
                ClMotion::Comment => {
                    if let Some(ref c) = b.comment {
                        lines.push(format!("; {}", sanitize_comment(c)));
                    }
                }
                ClMotion::WorkOffset => {
                    if let Some(ref w) = b.wcs_code {
                        let preset = match w.trim().to_ascii_uppercase().as_str() {
                            "G55" => 2,
                            "G56" => 3,
                            "G57" => 4,
                            "G58" => 5,
                            "G59" => 6,
                            _ => 1,
                        };
                        lines.push("CYCL DEF 247 DATUM SETTING ~".to_string());
                        lines.push(format!("  Q339=+{preset} ; DATUM NUMBER"));
                    }
                }
                ClMotion::ToolChange => {
                    if comp != "R0" {
                        lines.push("L R0 FMAX".to_string());
                        comp = "R0";
                    }
                    if coolant_on {
                        lines.push("M9".to_string());
                        coolant_on = false;
                    }
                    if spindle_on {
                        lines.push("M5".to_string());
                        spindle_on = false;
                    }
                    let tnum = b.tool_number.unwrap_or(1).max(1);
                    cur_rpm = op_rpm.max(1);
                    lines.push("L Z+0 R0 FMAX M91".to_string());
                    lines.push(format!("TOOL CALL {tnum} Z S{cur_rpm}"));
                    if let Some(ref c) = b.comment {
                        lines.push(format!("; {}", sanitize_comment(c)));
                    }
                }
                ClMotion::SpindleOn => {
                    let rpm = b.spindle_rpm.unwrap_or(cur_rpm as f64).round().max(1.0) as u32;
                    if rpm != cur_rpm {
                        lines.push(format!("TOOL CALL Z S{rpm}"));
                        cur_rpm = rpm;
                    }
                    let m = if b.spindle_cw { "M3" } else { "M4" };
                    lines.push(m.to_string());
                    spindle_on = true;
                }
                ClMotion::SpindleStop => {
                    lines.push("M5".to_string());
                    spindle_on = false;
                }
                ClMotion::Coolant => {
                    if b.coolant_on.unwrap_or(false) {
                        if !coolant_on {
                            lines.push("M8".to_string());
                            coolant_on = true;
                        }
                    } else if coolant_on {
                        lines.push("M9".to_string());
                        coolant_on = false;
                    }
                }
                ClMotion::CompOnLeft => comp = "RL",
                ClMotion::CompOnRight => comp = "RR",
                ClMotion::CompOff => {
                    if comp != "R0" {
                        comp = "R0";
                        lines.push("L R0 FMAX".to_string());
                    }
                }
                ClMotion::RtcpOn => {
                    if !rtcp_active {
                        if options.heidenhain_use_m128 {
                            lines.push("M128".to_string());
                        } else {
                            lines.push("FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS".to_string());
                        }
                        rtcp_active = true;
                    }
                }
                ClMotion::RtcpOff => {
                    if rtcp_active {
                        if options.heidenhain_use_m128 {
                            lines.push("M129".to_string());
                        } else {
                            lines.push("FUNCTION RESET TCPM".to_string());
                        }
                        rtcp_active = false;
                    }
                }
                ClMotion::HsmOn => {
                    if !hsm_active {
                        lines.push("CYCL DEF 32.0 TOLERANCE".to_string());
                        lines.push("CYCL DEF 32.1 T0.01".to_string());
                        lines.push("M120".to_string());
                        hsm_active = true;
                    }
                }
                ClMotion::HsmOff => {
                    if hsm_active {
                        lines.push("CYCL DEF 32.0 TOLERANCE".to_string());
                        lines.push("CYCL DEF 32.1".to_string());
                        lines.push("M121".to_string());
                        hsm_active = false;
                    }
                }
                ClMotion::Rapid => {
                    let mut parts = vec!["L".to_string()];
                    append_hh_coords(&mut parts, b);
                    if parts.len() > 1 {
                        parts.push(comp.to_string());
                        parts.push("FMAX".to_string());
                        lines.push(parts.join(" "));
                        if let Some(x) = b.x {
                            cur_x = x;
                        }
                        if let Some(y) = b.y {
                            cur_y = y;
                        }
                        if let Some(z) = b.z {
                            cur_z = z;
                        }
                    }
                }
                ClMotion::Linear => {
                    if let Some(f) = b.feed {
                        // In Klartext F is always mm/min (convert G93 if needed via clamped positive feed)
                        cur_feed = if b.feed_mode.as_deref() == Some("G93") {
                            (cur_feed).max(50.0)
                        } else {
                            f.max(1.0)
                        };
                    }
                    let mut parts = vec!["L".to_string()];
                    append_hh_coords(&mut parts, b);
                    if parts.len() > 1 {
                        parts.push(comp.to_string());
                        parts.push(format!("F{}", fmt_hh_unsigned(cur_feed, 1)));
                        lines.push(parts.join(" "));
                        if let Some(x) = b.x {
                            cur_x = x;
                        }
                        if let Some(y) = b.y {
                            cur_y = y;
                        }
                        if let Some(z) = b.z {
                            cur_z = z;
                        }
                    }
                }
                ClMotion::ArcCw | ClMotion::ArcCcw => {
                    let ccw = b.motion == ClMotion::ArcCcw;
                    let nx = b.x.unwrap_or(cur_x);
                    let ny = b.y.unwrap_or(cur_y);
                    let nz = b.z.unwrap_or(cur_z);
                    if let Some(f) = b.feed {
                        cur_feed = f.max(1.0);
                    }
                    if let (Some(iv), Some(jv)) = (b.i, b.j) {
                        let cx = cur_x + iv;
                        let cy = cur_y + jv;
                        let r = iv.hypot(jv);
                        if r < 0.05 {
                            let pts = discretize_arc_2d(
                                cx,
                                cy,
                                r.max(0.05),
                                (cur_y - cy).atan2(cur_x - cx),
                                (ny - cy).atan2(nx - cx),
                                ccw,
                                chord_tol,
                            );
                            for p in pts.into_iter().skip(1) {
                                lines.push(format!(
                                    "L X{} Y{} {comp} F{}",
                                    fmt_hh(p[0], 3),
                                    fmt_hh(p[1], 3),
                                    fmt_hh_unsigned(cur_feed, 1)
                                ));
                            }
                        } else {
                            let dr = if ccw { "DR+" } else { "DR-" };
                            lines.push(format!("CC X{} Y{}", fmt_hh(cx, 3), fmt_hh(cy, 3)));
                            lines.push(format!(
                                "C X{} Y{} {dr} {comp} F{}",
                                fmt_hh(nx, 3),
                                fmt_hh(ny, 3),
                                fmt_hh_unsigned(cur_feed, 1)
                            ));
                        }
                    } else {
                        lines.push(format!(
                            "L X{} Y{} Z{} {comp} F{}",
                            fmt_hh(nx, 3),
                            fmt_hh(ny, 3),
                            fmt_hh(nz, 3),
                            fmt_hh_unsigned(cur_feed, 1)
                        ));
                    }
                    cur_x = nx;
                    cur_y = ny;
                    cur_z = nz;
                }
                ClMotion::DrillCycle => {
                    if let Some(ref dc) = b.drill_data {
                        let depth = -dc.z_bottom.abs();
                        let peck = dc.peck_q.unwrap_or(dc.z_bottom.abs()).max(0.5);
                        lines.push("CYCL DEF 200 DRILLING ~".to_string());
                        lines.push(format!(
                            "  Q200={} ;SET-UP CLEARANCE ~",
                            fmt_hh_unsigned(dc.r_plane.max(1.0), 3)
                        ));
                        lines.push(format!("  Q201={} ;DEPTH ~", fmt_hh(depth, 3)));
                        lines.push(format!(
                            "  Q206={} ;FEED RATE FOR PLNGNG ~",
                            fmt_hh_unsigned(dc.feed.max(10.0), 1)
                        ));
                        lines.push(format!(
                            "  Q202={} ;PLUNGING DEPTH ~",
                            fmt_hh_unsigned(peck, 3)
                        ));
                        lines.push("  Q210=0 ;DWELL TIME AT TOP ~".to_string());
                        lines.push("  Q203=+0 ;SURFACE COORDINATE ~".to_string());
                        lines.push(format!(
                            "  Q204={} ;2ND SET-UP CLEARANCE",
                            fmt_hh_unsigned((dc.r_plane + 10.0).max(5.0), 3)
                        ));
                        let mut pos = vec!["L".to_string()];
                        if let Some(x) = b.x {
                            pos.push(format!("X{}", fmt_hh(x, 3)));
                        }
                        if let Some(y) = b.y {
                            pos.push(format!("Y{}", fmt_hh(y, 3)));
                        }
                        pos.push("R0".to_string());
                        pos.push("FMAX".to_string());
                        lines.push(pos.join(" "));
                        lines.push("CYCL CALL".to_string());
                    }
                }
                ClMotion::TapCycle => {
                    if let Some(ref tc) = b.tap_data {
                        let rpm = tc.rpm.max(1);
                        if rpm != cur_rpm {
                            lines.push(format!("TOOL CALL Z S{rpm}"));
                            cur_rpm = rpm;
                        }
                        let depth = -tc.z_bottom.abs();
                        let pitch_signed = if tc.right_hand { tc.pitch } else { -tc.pitch };
                        lines.push("CYCL DEF 207 RIGID TAPPING NEW ~".to_string());
                        lines.push(format!(
                            "  Q200={} ;SET-UP CLEARANCE ~",
                            fmt_hh_unsigned(tc.r_plane.max(1.0), 3)
                        ));
                        lines.push(format!("  Q201={} ;DEPTH OF THREAD ~", fmt_hh(depth, 3)));
                        lines.push(format!("  Q239={} ;PITCH ~", fmt_hh(pitch_signed, 4)));
                        lines.push("  Q203=+0 ;SURFACE COORDINATE ~".to_string());
                        lines.push(format!(
                            "  Q204={} ;2ND SET-UP CLEARANCE",
                            fmt_hh_unsigned((tc.r_plane + 10.0).max(5.0), 3)
                        ));
                        let mut pos = vec!["L".to_string()];
                        if let Some(x) = b.x {
                            pos.push(format!("X{}", fmt_hh(x, 3)));
                        }
                        if let Some(y) = b.y {
                            pos.push(format!("Y{}", fmt_hh(y, 3)));
                        }
                        pos.push("R0".to_string());
                        pos.push("FMAX".to_string());
                        lines.push(pos.join(" "));
                        lines.push("CYCL CALL".to_string());
                    }
                }
                ClMotion::RoughTurnCycle => {
                    if let Some(ref rc) = b.rough_turn_data {
                        lines.push("; Expanded turning contour passes".to_string());
                        for p in &rc.profile_rz {
                            lines.push(format!(
                                "L X{} Z{} R0 F{}",
                                fmt_hh(p[0], 3),
                                fmt_hh(p[1], 3),
                                fmt_hh_unsigned((rc.feed * 200.0).max(50.0), 1)
                            ));
                        }
                    }
                }
                ClMotion::ThreadCycle => {
                    if let Some(ref th) = b.thread_data {
                        lines.push(format!(
                            "; Threading pass pitch={} depth={}",
                            fmt_hh_unsigned(th.pitch, 3),
                            fmt_hh_unsigned(th.thread_depth, 3)
                        ));
                    }
                }
                ClMotion::FeedMode | ClMotion::TiltedPlaneOn | ClMotion::TiltedPlaneOff => {}
            }
        }

        if comp != "R0" {
            lines.push("L R0 FMAX".to_string());
            comp = "R0";
        }
        if rtcp_active {
            if options.heidenhain_use_m128 {
                lines.push("M129".to_string());
            } else {
                lines.push("FUNCTION RESET TCPM".to_string());
            }
            rtcp_active = false;
        }
        if hsm_active {
            lines.push("CYCL DEF 32.0 TOLERANCE".to_string());
            lines.push("CYCL DEF 32.1".to_string());
            lines.push("M121".to_string());
            hsm_active = false;
        }
    }

    if coolant_on {
        lines.push("M9".to_string());
    }
    if spindle_on {
        lines.push("M5".to_string());
    }
    lines.push("L Z+0 R0 FMAX M91".to_string());
    lines.push("L X+0 Y+0 R0 FMAX M91".to_string());
    for ftr in &options.custom_footer_lines {
        if !ftr.trim().is_empty() {
            lines.push(format!("; {}", sanitize_comment(ftr)));
        }
    }
    lines.push("M30".to_string());
    lines.push(format!("END PGM {pgm_name} MM"));

    let numbered: Vec<String> = lines
        .into_iter()
        .enumerate()
        .map(|(i, ln)| format!("{i} {ln}"))
        .collect();
    Ok(numbered.join("\n") + "\n")
}

fn append_hh_coords(parts: &mut Vec<String>, b: &crate::model::ClBlock) {
    if let Some(x) = b.x {
        parts.push(format!("X{}", fmt_hh(x, 3)));
    }
    if let Some(y) = b.y {
        parts.push(format!("Y{}", fmt_hh(y, 3)));
    }
    if let Some(z) = b.z {
        parts.push(format!("Z{}", fmt_hh(z, 3)));
    }
    if let Some(a) = b.a {
        parts.push(format!("A{}", fmt_hh(a, 3)));
    }
    if let Some(bv) = b.b {
        parts.push(format!("B{}", fmt_hh(bv, 3)));
    }
    if let Some(c) = b.c {
        parts.push(format!("C{}", fmt_hh(c, 3)));
    }
}
