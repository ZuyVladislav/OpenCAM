//! Siemens Sinumerik 840D sl pure Rust postprocessor (`.mpf`).
//!
//! Emits native `CYCLE83`, `CYCLE84`, `CYCLE95`, `CYCLE97`, `TRAORI`/`TRAFOOF`,
//! `CYCLE832`, `DIAMON`/`DIAMOF`, and separate-axis `SUPA G0` safe retracts.

use crate::model::{ClBlock, ClMotion, ClProgram, MachineConfig, PostOptions};
use crate::offset2d::discretize_arc_2d;
use crate::posts::{apply_line_numbers, fmt_num, sanitize_comment, validate_wcs_code};

fn map_sinumerik_wcs(wcs: &str) -> String {
    if let Some(rest) = wcs.strip_prefix("G54.1 P") {
        if let Ok(p) = rest.parse::<u32>() {
            return format!("G{}", 506 + p);
        }
    }
    match wcs {
        "G58" => "G505".to_string(),
        "G59" => "G506".to_string(),
        other => other.to_string(),
    }
}

pub fn emit_sinumerik(
    program: &ClProgram,
    machine: &MachineConfig,
    options: &PostOptions,
) -> Result<String, String> {
    let raw_wcs = validate_wcs_code(&options.wcs_code)?;
    let mapped_wcs = map_sinumerik_wcs(&raw_wcs);
    let is_mill = machine.kind.is_mill();
    let diam_mult = if machine.diameter_programming && !is_mill {
        2.0
    } else {
        1.0
    };
    let chord_tol = options.arc_chord_tol_mm.min(0.002);

    let mut lines: Vec<String> = Vec::with_capacity(256);
    lines.push(format!(";_N_P{:04}_MPF", options.program_number));
    lines.push(format!("; {}", sanitize_comment(&options.setup_name)));

    for hdr in &options.custom_header_lines {
        if !hdr.trim().is_empty() {
            lines.push(hdr.trim().to_string());
        }
    }

    if is_mill {
        lines.push(format!("G17 G71 G40 G90 G94 {mapped_wcs}"));
    } else {
        lines.push(format!("G18 G71 G40 G90 G95 DIAMON {mapped_wcs}"));
    }

    let mut modal_feed_mode = if is_mill { "G94" } else { "G95" }.to_string();
    let mut spindle_on = false;
    let mut coolant_on = false;
    let mut tnrc_active = false;
    let mut rtcp_active = false;
    let mut hsm_active = false;
    let mut cur_x = 0.0_f64;
    let mut cur_y = 0.0_f64;
    let mut cur_z = 0.0_f64;
    let mut c95_idx = 0usize;
    let mut first_tool = true;

    let restore_g94 = |lines: &mut Vec<String>, mode: &mut String| {
        if mode == "G93" {
            lines.push("G94".to_string());
            *mode = "G94".to_string();
        }
    };

    for op in &program.operations {
        for b in &op.blocks {
            match b.motion {
                ClMotion::Comment => {
                    if let Some(ref c) = b.comment {
                        lines.push(format!("; {}", sanitize_comment(c)));
                    }
                }
                ClMotion::WorkOffset => {
                    if let Some(ref rw) = b.wcs_code {
                        let w = map_sinumerik_wcs(&validate_wcs_code(rw)?);
                        lines.push(format!("G90 {w}"));
                    }
                }
                ClMotion::ToolChange => {
                    if !first_tool {
                        if tnrc_active {
                            lines.push("G40".to_string());
                            tnrc_active = false;
                        }
                        restore_g94(&mut lines, &mut modal_feed_mode);
                        if coolant_on {
                            lines.push("M9".to_string());
                            coolant_on = false;
                        }
                        if spindle_on {
                            lines.push("M5".to_string());
                            spindle_on = false;
                        }
                    }
                    first_tool = false;
                    let tnum = b.tool_number.unwrap_or(1).max(1);
                    let toff = b.tool_offset.unwrap_or(1).max(1);
                    if !is_mill {
                        lines.push("SUPA G0 X240.".to_string());
                        lines.push("SUPA G0 Z180.".to_string());
                    }
                    lines.push(format!("T=\"T{tnum:02}\" D{toff}"));
                    lines.push("M6".to_string());
                    if let Some(ref c) = b.comment {
                        lines.push(format!("; {}", sanitize_comment(c)));
                    }
                }
                ClMotion::SpindleOn => {
                    let m = if b.spindle_cw { "M3" } else { "M4" };
                    let spd = b.spindle_rpm.unwrap_or(1000.0).max(1.0).round() as u32;
                    if b.spindle_css && !is_mill {
                        let lim = b.max_rpm.unwrap_or(2500).max(100);
                        lines.push(format!("LIMS={lim}"));
                        lines.push(format!("G96 S{spd} {m}"));
                    } else {
                        lines.push(format!("G97 S{spd} {m}"));
                    }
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
                ClMotion::CompOnLeft => {
                    lines.push("G41".to_string());
                    tnrc_active = true;
                }
                ClMotion::CompOnRight => {
                    lines.push("G42".to_string());
                    tnrc_active = true;
                }
                ClMotion::CompOff => {
                    if tnrc_active {
                        lines.push("G40".to_string());
                        tnrc_active = false;
                    }
                }
                ClMotion::RtcpOn => {
                    if !rtcp_active {
                        lines.push("TRAORI".to_string());
                        lines.push("ORIWKS".to_string());
                        lines.push("ORIVECT".to_string());
                        rtcp_active = true;
                    }
                }
                ClMotion::RtcpOff => {
                    restore_g94(&mut lines, &mut modal_feed_mode);
                    if rtcp_active {
                        lines.push("TRAFOOF".to_string());
                        rtcp_active = false;
                    }
                }
                ClMotion::HsmOn => {
                    if !hsm_active {
                        lines.push("CYCLE832(0.01,112001)".to_string());
                        hsm_active = true;
                    }
                }
                ClMotion::HsmOff => {
                    if hsm_active {
                        lines.push("CYCLE832()".to_string());
                        hsm_active = false;
                    }
                }
                ClMotion::FeedMode => {
                    if let Some(ref fm) = b.feed_mode {
                        let norm = fm.trim().to_ascii_uppercase();
                        if matches!(norm.as_str(), "G93" | "G94" | "G95") && modal_feed_mode != norm
                        {
                            lines.push(norm.clone());
                            modal_feed_mode = norm;
                        }
                    }
                }
                ClMotion::Rapid => {
                    restore_g94(&mut lines, &mut modal_feed_mode);
                    let mut words = vec!["G00".to_string()];
                    append_sinu_coords(&mut words, b, diam_mult, is_mill);
                    if words.len() > 1 {
                        lines.push(words.join(" "));
                        update_xyz(b, &mut cur_x, &mut cur_y, &mut cur_z);
                    }
                }
                ClMotion::Linear => {
                    let mut words = Vec::new();
                    if let Some(ref fm) = b.feed_mode {
                        let norm = fm.trim().to_ascii_uppercase();
                        if norm == "G93" && modal_feed_mode != "G93" {
                            words.push("G93".to_string());
                            modal_feed_mode = "G93".to_string();
                        } else if norm == "G94" && modal_feed_mode != "G94" {
                            words.push("G94".to_string());
                            modal_feed_mode = "G94".to_string();
                        }
                    } else if modal_feed_mode == "G93" {
                        words.push("G94".to_string());
                        modal_feed_mode = "G94".to_string();
                    }
                    words.push("G01".to_string());
                    append_sinu_coords(&mut words, b, diam_mult, is_mill);
                    if let Some(f) = b.feed {
                        words.push(format!("F{}", fmt_num(f.max(0.01), 3)));
                    }
                    if words.len() > 1 {
                        lines.push(words.join(" "));
                        update_xyz(b, &mut cur_x, &mut cur_y, &mut cur_z);
                    }
                }
                ClMotion::ArcCw | ClMotion::ArcCcw => {
                    restore_g94(&mut lines, &mut modal_feed_mode);
                    let ccw = b.motion == ClMotion::ArcCcw;
                    let nx = b.x.unwrap_or(cur_x);
                    let ny = b.y.unwrap_or(cur_y);
                    let nz = b.z.unwrap_or(cur_z);
                    let f = b.feed.unwrap_or(300.0).max(0.01);
                    if let (Some(iv), Some(jv)) = (b.i, b.j) {
                        let r = iv.hypot(jv);
                        let chord = (nx - cur_x).hypot(ny - cur_y);
                        if r < 0.05 || chord > 2.0 * r + 1e-2 {
                            let cx = cur_x + iv;
                            let cy = cur_y + jv;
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
                                    "G01 X{} Y{} F{}",
                                    fmt_num(p[0] * diam_mult, 3),
                                    fmt_num(p[1], 3),
                                    fmt_num(f, 3)
                                ));
                            }
                        } else {
                            let g = if ccw { "G03" } else { "G02" };
                            let mut words = vec![
                                g.to_string(),
                                format!("X{}", fmt_num(nx * diam_mult, 3)),
                            ];
                            if is_mill {
                                words.push(format!("Y{}", fmt_num(ny, 3)));
                            }
                            if (nz - cur_z).abs() > 1e-5 {
                                words.push(format!("Z{}", fmt_num(nz, 3)));
                            }
                            words.push(format!("I{}", fmt_num(iv, 3)));
                            words.push(format!("J{}", fmt_num(jv, 3)));
                            words.push(format!("F{}", fmt_num(f, 3)));
                            lines.push(words.join(" "));
                        }
                    } else {
                        lines.push(format!(
                            "G01 X{} Y{} F{}",
                            fmt_num(nx * diam_mult, 3),
                            fmt_num(ny, 3),
                            fmt_num(f, 3)
                        ));
                    }
                    cur_x = nx;
                    cur_y = ny;
                    cur_z = nz;
                }
                ClMotion::DrillCycle => {
                    restore_g94(&mut lines, &mut modal_feed_mode);
                    if let Some(ref dc) = b.drill_data {
                        if !is_mill {
                            lines.push("G17".to_string());
                        }
                        let mut pos = vec!["G00".to_string()];
                        if let Some(x) = b.x {
                            pos.push(format!("X{}", fmt_num(x * diam_mult, 3)));
                        }
                        if is_mill {
                            if let Some(y) = b.y {
                                pos.push(format!("Y{}", fmt_num(y, 3)));
                            }
                        }
                        if pos.len() > 1 {
                            lines.push(pos.join(" "));
                        }
                        // Sinumerik forbids inline F on CYCLE83 line -> set modal F on separate block!
                        lines.push(format!("F{}", fmt_num(dc.feed.max(0.01), 3)));
                        if let Some(q) = dc.peck_q {
                            let fdep = -q.abs().max(0.5);
                            lines.push(format!(
                                "CYCLE83({},0.,2.,{},,{},0.,0.,0.,0.,1,1)",
                                fmt_num(dc.r_plane, 3),
                                fmt_num(dc.z_bottom, 3),
                                fmt_num(fdep, 3)
                            ));
                        } else {
                            lines.push(format!(
                                "CYCLE81({},0.,2.,{},)",
                                fmt_num(dc.r_plane, 3),
                                fmt_num(dc.z_bottom, 3)
                            ));
                        }
                        if !is_mill {
                            lines.push("G18".to_string());
                        }
                    }
                }
                ClMotion::TapCycle => {
                    // Mandatory G93 -> G94 reset before CYCLE84!
                    restore_g94(&mut lines, &mut modal_feed_mode);
                    if let Some(ref tc) = b.tap_data {
                        let mut pos = vec!["G00".to_string()];
                        if let Some(x) = b.x {
                            pos.push(format!("X{}", fmt_num(x * diam_mult, 3)));
                        }
                        if is_mill {
                            if let Some(y) = b.y {
                                pos.push(format!("Y{}", fmt_num(y, 3)));
                            }
                        }
                        if pos.len() > 1 {
                            lines.push(pos.join(" "));
                        }
                        let dir_code = if tc.right_hand { 3 } else { 4 };
                        let rpm = tc.rpm.max(1);
                        lines.push(format!(
                            "CYCLE84({},0.,2.,{},,0,{dir_code},,{},0,{rpm},{rpm})",
                            fmt_num(tc.r_plane, 3),
                            fmt_num(tc.z_bottom, 3),
                            fmt_num(tc.pitch, 4)
                        ));
                    }
                }
                ClMotion::RoughTurnCycle => {
                    if let Some(ref rc) = b.rough_turn_data {
                        if rc.profile_rz.len() >= 2 {
                            c95_idx += 1;
                            let sub_name = format!("CONTOUR_OD_{c95_idx}");
                            let end_name = format!("END_{sub_name}");
                            let allow_r = rc.allowance_x * 0.5;
                            lines.push(format!(
                                "CYCLE95(\"{sub_name}\",{},{},{},{},{},{},{},1,0.5,0.5,0.0)",
                                fmt_num(rc.depth_of_cut, 3),
                                fmt_num(allow_r, 3),
                                fmt_num(rc.allowance_z, 3),
                                fmt_num(allow_r, 3),
                                fmt_num(rc.feed, 3),
                                fmt_num(rc.feed, 3),
                                fmt_num(rc.feed * 0.6, 3)
                            ));
                            lines.push(format!("GOTOF {end_name}"));
                            lines.push(format!("{sub_name}:"));
                            for (i, p) in rc.profile_rz.iter().enumerate() {
                                let g = if i == 0 { "G00" } else { "G01" };
                                lines.push(format!(
                                    "{g} X{} Z{}",
                                    fmt_num(p[0] * diam_mult, 3),
                                    fmt_num(p[1], 3)
                                ));
                            }
                            lines.push(format!("{end_name}:"));
                        }
                    }
                }
                ClMotion::ThreadCycle => {
                    if let Some(ref th) = b.thread_data {
                        let d_maj = if th.internal {
                            th.target_radius * diam_mult
                        } else {
                            (th.target_radius + th.thread_depth) * diam_mult
                        };
                        let var_type = if th.internal { 2 } else { 1 };
                        lines.push(format!(
                            "CYCLE97({},0.,{},{},{},{},2.,2.,{},0.02,30.,0.,{},1,{var_type},1)",
                            fmt_num(th.pitch, 3),
                            fmt_num(th.z_start, 3),
                            fmt_num(th.z_end, 3),
                            fmt_num(d_maj, 3),
                            fmt_num(d_maj, 3),
                            fmt_num(th.thread_depth, 3),
                            th.passes.max(2)
                        ));
                    }
                }
                ClMotion::TiltedPlaneOn | ClMotion::TiltedPlaneOff => {}
            }
        }

        if tnrc_active {
            lines.push("G40".to_string());
            tnrc_active = false;
        }
        restore_g94(&mut lines, &mut modal_feed_mode);
        if rtcp_active {
            lines.push("TRAFOOF".to_string());
            rtcp_active = false;
        }
        if hsm_active {
            lines.push("CYCLE832()".to_string());
            hsm_active = false;
        }
    }

    if coolant_on {
        lines.push("M9".to_string());
    }
    if spindle_on {
        lines.push("M5".to_string());
    }
    if is_mill {
        lines.push("SUPA G0 Z200.".to_string());
    } else {
        lines.push("SUPA G0 X240.".to_string());
        lines.push("SUPA G0 Z200.".to_string());
    }
    for ftr in &options.custom_footer_lines {
        if !ftr.trim().is_empty() {
            lines.push(ftr.trim().to_string());
        }
    }
    lines.push("M30".to_string());

    let numbered = apply_line_numbers(lines, options);
    Ok(numbered.join("\n") + "\n")
}

fn append_sinu_coords(words: &mut Vec<String>, b: &ClBlock, diam_mult: f64, is_mill: bool) {
    if let Some(x) = b.x {
        words.push(format!("X{}", fmt_num(x * diam_mult, 3)));
    }
    if is_mill {
        if let Some(y) = b.y {
            words.push(format!("Y{}", fmt_num(y, 3)));
        }
    }
    if let Some(z) = b.z {
        words.push(format!("Z{}", fmt_num(z, 3)));
    }
    if let Some(a) = b.a {
        words.push(format!("A{}", fmt_num(a, 3)));
    }
    if let Some(bv) = b.b {
        words.push(format!("B{}", fmt_num(bv, 3)));
    }
    if let Some(c) = b.c {
        words.push(format!("C{}", fmt_num(c, 3)));
    }
}

fn update_xyz(b: &ClBlock, cur_x: &mut f64, cur_y: &mut f64, cur_z: &mut f64) {
    if let Some(x) = b.x {
        *cur_x = x;
    }
    if let Some(y) = b.y {
        *cur_y = y;
    }
    if let Some(z) = b.z {
        *cur_z = z;
    }
}
