//! ISO 6983 / EIA postprocessor engine covering 7 industrial controllers:
//! Fanuc (0i/31i), Haas (NGC), Mazak (SmoothX), Okuma (OSP-P300), Syntec, Brother (Speedio),
//! and Balt-System NC-210 / NC-310.

use crate::model::{
    ClBlock, ClMotion, ClProgram, ControllerKind, MachineConfig, PostOptions,
};
use crate::offset2d::discretize_arc_2d;
use crate::posts::{apply_line_numbers, fmt_num, sanitize_comment, validate_wcs_code};

struct IsoState {
    lines: Vec<String>,
    wcs: String,
    is_mill: bool,
    diam_mult: f64,
    ctrl: ControllerKind,
    spindle_on: bool,
    coolant_on: bool,
    tnrc_active: bool,
    rtcp_active: bool,
    hsm_active: bool,
    g43_active: bool,
    modal_feed_mode: String,
    spindle_rpm: f64,
    cur_x: f64,
    cur_y: f64,
    cur_z: f64,
    n_label_cursor: u32,
    chord_tol_mm: f64,
}

impl IsoState {
    fn comment_line(&self, text: &str) -> String {
        let clean = sanitize_comment(text);
        if matches!(self.ctrl, ControllerKind::Baltsystem) {
            format!("; {clean}")
        } else {
            format!("({clean})")
        }
    }

    /// Mandatory G93 -> G94 reset before any canned cycle, tool change, rapid, or program end.
    fn restore_g94_if_g93(&mut self) {
        if self.modal_feed_mode == "G93" {
            self.lines.push("G94".to_string());
            self.modal_feed_mode = "G94".to_string();
        }
    }

    fn emit_safe_retract(&mut self) {
        if self.is_mill {
            self.lines.push("G53 G00 Z0.".to_string());
            self.lines.push("G53 G00 X0. Y0.".to_string());
        } else {
            // Strict separate-axis lathe retract (zero G53 dogleg hazard!)
            self.lines.push("G53 G00 X0.".to_string());
            self.lines.push("G53 G00 Z0.".to_string());
        }
    }

    fn emit_op_cleanup(&mut self) {
        if self.tnrc_active {
            self.lines.push("G40".to_string());
            self.tnrc_active = false;
        }
        self.restore_g94_if_g93();
        if self.rtcp_active {
            self.lines.push("G49".to_string());
            self.rtcp_active = false;
            self.g43_active = false;
        }
        if self.hsm_active {
            let off = match self.ctrl {
                ControllerKind::Haas => "G187",
                ControllerKind::Mazak => "G05 P0",
                ControllerKind::Okuma => "G130",
                ControllerKind::Baltsystem => "",
                _ => "G05.1 Q0",
            };
            if !off.is_empty() {
                self.lines.push(off.to_string());
            }
            self.hsm_active = false;
        }
    }
}

fn map_wcs(ctrl: ControllerKind, wcs: &str, is_mill: bool) -> String {
    if matches!(ctrl, ControllerKind::Okuma) && is_mill {
        match wcs {
            "G54" => "G15 H01".to_string(),
            "G55" => "G15 H02".to_string(),
            "G56" => "G15 H03".to_string(),
            "G57" => "G15 H04".to_string(),
            "G58" => "G15 H05".to_string(),
            "G59" => "G15 H06".to_string(),
            other => other.to_string(),
        }
    } else {
        wcs.to_string()
    }
}

fn uao_comment(wcs: &str) -> String {
    let idx = match wcs {
        "G54" => 1,
        "G55" => 2,
        "G56" => 3,
        "G57" => 4,
        "G58" => 5,
        "G59" => 6,
        _ => 1,
    };
    format!("; Balt-System (UAO,{idx}) -> {wcs}")
}

pub fn emit_iso(
    ctrl: ControllerKind,
    program: &ClProgram,
    machine: &MachineConfig,
    options: &PostOptions,
) -> Result<String, String> {
    let wcs = validate_wcs_code(&options.wcs_code)?;
    let is_mill = machine.kind.is_mill();
    let diam_mult = if machine.diameter_programming && !is_mill {
        2.0
    } else {
        1.0
    };
    let use_percent = matches!(
        ctrl,
        ControllerKind::Fanuc
            | ControllerKind::Haas
            | ControllerKind::Mazak
            | ControllerKind::Syntec
            | ControllerKind::Brother
    );

    let mut st = IsoState {
        lines: Vec::with_capacity(256),
        wcs: wcs.clone(),
        is_mill,
        diam_mult,
        ctrl,
        spindle_on: false,
        coolant_on: false,
        tnrc_active: false,
        rtcp_active: false,
        hsm_active: false,
        g43_active: false,
        modal_feed_mode: if is_mill { "G94".to_string() } else { "G95".to_string() },
        spindle_rpm: 0.0,
        cur_x: 0.0,
        cur_y: 0.0,
        cur_z: 0.0,
        n_label_cursor: 100,
        chord_tol_mm: options.arc_chord_tol_mm.min(0.002),
    };

    if use_percent {
        st.lines.push("%".to_string());
    }
    match ctrl {
        ControllerKind::Haas => {
            st.lines.push(format!("O{:04}", options.program_number));
            st.lines.push(st.comment_line(&options.setup_name));
        }
        ControllerKind::Baltsystem => {
            let tag = if is_mill { "NC-310" } else { "NC-210" };
            st.lines.push(format!(
                "; Balt-System {tag} - P{:04}",
                options.program_number
            ));
            st.lines.push(st.comment_line(&options.setup_name));
            st.lines.push(uao_comment(&wcs));
        }
        _ => {
            st.lines.push(format!(
                "O{:04} ({})",
                options.program_number,
                sanitize_comment(&options.setup_name)
            ));
        }
    }

    for hdr in &options.custom_header_lines {
        if !hdr.trim().is_empty() {
            st.lines.push(hdr.trim().to_string());
        }
    }

    // Safety header block matching each controller dialect
    let safety_hdr = match (ctrl, is_mill) {
        (ControllerKind::Haas, true) => "G17 G40 G49 G80 G90 G21 G94".to_string(),
        (ControllerKind::Okuma, true) => "G17 G21 G40 G49 G80 G90 G94".to_string(),
        (ControllerKind::Okuma, false) => "G18 G21 G40 G80 G95".to_string(),
        (ControllerKind::Baltsystem, true) => format!("G17 G71 G40 G80 G90 G94 {wcs}"),
        (ControllerKind::Baltsystem, false) => format!("G18 G71 G40 G80 G90 G95 {wcs}"),
        (_, true) => "G17 G21 G40 G49 G80 G90 G94".to_string(),
        (_, false) => "G18 G21 G40 G80 G99".to_string(),
    };
    st.lines.push(safety_hdr);

    let mut first_tool = true;
    for op in &program.operations {
        for blk in &op.blocks {
            emit_block(&mut st, blk, first_tool)?;
            if blk.motion == ClMotion::ToolChange {
                first_tool = false;
            }
        }
        st.emit_op_cleanup();
    }

    if st.coolant_on {
        st.lines.push("M09".to_string());
        st.coolant_on = false;
    }
    if st.spindle_on {
        st.lines.push("M05".to_string());
        st.spindle_on = false;
    }
    if is_mill && st.g43_active {
        st.lines.push("G49".to_string());
        st.g43_active = false;
    }

    st.emit_safe_retract();

    for ftr in &options.custom_footer_lines {
        if !ftr.trim().is_empty() {
            st.lines.push(ftr.trim().to_string());
        }
    }

    if matches!(ctrl, ControllerKind::Okuma) {
        st.lines.push("M02".to_string());
    } else {
        st.lines.push("M30".to_string());
    }
    if use_percent {
        st.lines.push("%".to_string());
    }

    let numbered = apply_line_numbers(st.lines, options);
    Ok(numbered.join("\n") + "\n")
}

fn emit_block(st: &mut IsoState, b: &ClBlock, is_first_tool: bool) -> Result<(), String> {
    match b.motion {
        ClMotion::Comment => {
            if let Some(ref c) = b.comment {
                st.lines.push(st.comment_line(c));
            }
        }
        ClMotion::WorkOffset => {
            if let Some(ref raw_w) = b.wcs_code {
                let w = validate_wcs_code(raw_w)?;
                st.wcs = w.clone();
                let mapped = map_wcs(st.ctrl, &w, st.is_mill);
                st.lines.push(format!("G90 {mapped}"));
            }
        }
        ClMotion::ToolChange => {
            st.emit_op_cleanup();
            if !is_first_tool {
                if st.coolant_on {
                    st.lines.push("M09".to_string());
                    st.coolant_on = false;
                }
                if st.spindle_on {
                    st.lines.push("M05".to_string());
                    st.spindle_on = false;
                    st.spindle_rpm = 0.0;
                }
                if st.is_mill && st.g43_active {
                    st.lines.push("G49".to_string());
                    st.g43_active = false;
                }
            }
            let tnum = b.tool_number.unwrap_or(1).max(1);
            let toff = b.tool_offset.unwrap_or(tnum).max(1);

            if st.is_mill {
                st.lines.push("G53 G00 Z0.".to_string());
                match st.ctrl {
                    ControllerKind::Brother => {
                        st.lines.push(format!("G100 T{tnum:02} M06"));
                    }
                    ControllerKind::Baltsystem => {
                        st.lines.push(format!("T{tnum:02}.{toff:02} M06"));
                    }
                    _ => {
                        st.lines.push(format!("T{tnum:02} M06"));
                    }
                }
                if let Some(ref c) = b.comment {
                    st.lines.push(st.comment_line(c));
                }
                let mapped = map_wcs(st.ctrl, &st.wcs, true);
                st.lines.push(format!("G90 {mapped}"));
                if !matches!(st.ctrl, ControllerKind::Baltsystem) {
                    st.lines.push(format!("G43 H{toff:02}"));
                    st.g43_active = true;
                }
            } else {
                st.emit_safe_retract();
                match st.ctrl {
                    ControllerKind::Okuma => {
                        st.lines.push(format!("T{tnum:02}{toff:02}{toff:02}"));
                    }
                    ControllerKind::Baltsystem => {
                        st.lines.push(format!("T{tnum:02}.{toff:02} M06"));
                    }
                    _ => {
                        st.lines.push(format!("T{tnum:02}{toff:02}"));
                    }
                }
                if let Some(ref c) = b.comment {
                    st.lines.push(st.comment_line(c));
                }
            }
        }
        ClMotion::SpindleOn => {
            let m_dir = if b.spindle_cw { "M03" } else { "M04" };
            let spd = b.spindle_rpm.unwrap_or(1000.0).max(1.0).round() as u32;
            if b.spindle_css && !st.is_mill {
                let clamp = b.max_rpm.unwrap_or(2500).max(100);
                if matches!(st.ctrl, ControllerKind::Baltsystem) {
                    st.lines.push(format!("G92 S{clamp}"));
                } else {
                    st.lines.push(format!("G50 S{clamp}"));
                }
                st.lines.push(format!("G96 S{spd} {m_dir}"));
            } else if st.is_mill && !matches!(st.ctrl, ControllerKind::Baltsystem) {
                st.lines.push(format!("S{spd} {m_dir}"));
                st.spindle_rpm = spd as f64;
            } else {
                st.lines.push(format!("G97 S{spd} {m_dir}"));
                st.spindle_rpm = spd as f64;
            }
            st.spindle_on = true;
        }
        ClMotion::SpindleStop => {
            st.lines.push("M05".to_string());
            st.spindle_on = false;
            st.spindle_rpm = 0.0;
        }
        ClMotion::Coolant => {
            if b.coolant_on.unwrap_or(false) {
                if !st.coolant_on {
                    st.lines.push("M08".to_string());
                    st.coolant_on = true;
                }
            } else if st.coolant_on {
                st.lines.push("M09".to_string());
                st.coolant_on = false;
            }
        }
        ClMotion::CompOnLeft => {
            st.lines.push("G41".to_string());
            st.tnrc_active = true;
        }
        ClMotion::CompOnRight => {
            st.lines.push("G42".to_string());
            st.tnrc_active = true;
        }
        ClMotion::CompOff => {
            if st.tnrc_active {
                st.lines.push("G40".to_string());
                st.tnrc_active = false;
            }
        }
        ClMotion::RtcpOn => {
            let toff = b.tool_offset.unwrap_or(1).max(1);
            if st.g43_active && !matches!(st.ctrl, ControllerKind::Okuma | ControllerKind::Baltsystem)
            {
                st.lines.push("G49".to_string());
                st.g43_active = false;
            }
            match st.ctrl {
                ControllerKind::Haas => st.lines.push(format!("G234 H{toff:02}")),
                ControllerKind::Okuma => st.lines.push(format!("G169 H{toff:02}")),
                ControllerKind::Baltsystem => st.lines.push("G43.4".to_string()),
                _ => st.lines.push(format!("G43.4 H{toff:02}")),
            }
            st.rtcp_active = true;
            st.g43_active = true;
        }
        ClMotion::RtcpOff => {
            st.restore_g94_if_g93();
            if st.rtcp_active {
                st.lines.push("G49".to_string());
                st.rtcp_active = false;
                st.g43_active = false;
            }
        }
        ClMotion::HsmOn => {
            if !st.hsm_active {
                match st.ctrl {
                    ControllerKind::Haas => {
                        st.lines.push("G187 P3 E0.01".to_string());
                        st.hsm_active = true;
                    }
                    ControllerKind::Mazak => {
                        st.lines.push("G05 P2".to_string());
                        st.hsm_active = true;
                    }
                    ControllerKind::Okuma => {
                        st.lines.push("G131".to_string());
                        st.hsm_active = true;
                    }
                    ControllerKind::Baltsystem => {}
                    _ => {
                        st.lines.push("G05.1 Q1".to_string());
                        st.hsm_active = true;
                    }
                }
            }
        }
        ClMotion::HsmOff => {
            if st.hsm_active {
                let off = match st.ctrl {
                    ControllerKind::Haas => "G187",
                    ControllerKind::Mazak => "G05 P0",
                    ControllerKind::Okuma => "G130",
                    ControllerKind::Baltsystem => "",
                    _ => "G05.1 Q0",
                };
                if !off.is_empty() {
                    st.lines.push(off.to_string());
                }
                st.hsm_active = false;
            }
        }
        ClMotion::FeedMode => {
            if let Some(ref fm) = b.feed_mode {
                let norm = fm.trim().to_ascii_uppercase();
                if matches!(norm.as_str(), "G93" | "G94" | "G95") && st.modal_feed_mode != norm {
                    st.lines.push(norm.clone());
                    st.modal_feed_mode = norm;
                }
            }
        }
        ClMotion::Rapid => {
            st.restore_g94_if_g93();
            let mut words = vec!["G00".to_string()];
            append_coords(&mut words, b, st.diam_mult, st.is_mill);
            if words.len() > 1 {
                st.lines.push(words.join(" "));
                update_pos(st, b);
            }
        }
        ClMotion::Linear => {
            let mut words = Vec::new();
            if let Some(ref fm) = b.feed_mode {
                let norm = fm.trim().to_ascii_uppercase();
                if norm == "G93" && st.modal_feed_mode != "G93" {
                    words.push("G93".to_string());
                    st.modal_feed_mode = "G93".to_string();
                } else if norm == "G94" && st.modal_feed_mode != "G94" {
                    words.push("G94".to_string());
                    st.modal_feed_mode = "G94".to_string();
                }
            } else if st.modal_feed_mode == "G93" {
                words.push("G94".to_string());
                st.modal_feed_mode = "G94".to_string();
            }
            words.push("G01".to_string());
            append_coords(&mut words, b, st.diam_mult, st.is_mill);
            if let Some(f) = b.feed {
                let f_safe = f.max(0.01);
                words.push(format!("F{}", fmt_num(f_safe, 3)));
            } else if st.modal_feed_mode == "G93" {
                return Err("G93 inverse-time block missing explicit F word".to_string());
            }
            if words.len() > 1 {
                st.lines.push(words.join(" "));
                update_pos(st, b);
            }
        }
        ClMotion::ArcCw | ClMotion::ArcCcw => {
            st.restore_g94_if_g93();
            emit_arc(st, b)?;
        }
        ClMotion::DrillCycle => {
            st.restore_g94_if_g93();
            if let Some(ref dc) = b.drill_data {
                let g_code = if dc.peck_q.is_some() { "G83" } else { "G81" };
                let mut words = vec![g_code.to_string()];
                if let Some(x) = b.x {
                    words.push(format!("X{}", fmt_num(x * st.diam_mult, 3)));
                }
                if st.is_mill {
                    if let Some(y) = b.y {
                        words.push(format!("Y{}", fmt_num(y, 3)));
                    }
                }
                words.push(format!("Z{}", fmt_num(dc.z_bottom, 3)));
                words.push(format!("R{}", fmt_num(dc.r_plane, 3)));
                if let Some(q) = dc.peck_q {
                    words.push(format!("Q{}", fmt_num(q.max(0.1), 3)));
                }
                words.push(format!("F{}", fmt_num(dc.feed.max(0.01), 3)));
                st.lines.push(words.join(" "));
                st.lines.push("G80".to_string());
                update_pos(st, b);
            }
        }
        ClMotion::TapCycle => {
            // Mandatory G93 -> G94 reset BEFORE rigid tapping!
            st.restore_g94_if_g93();
            if let Some(ref tc) = b.tap_data {
                let rpm = tc.rpm.max(1);
                let pitch = tc.pitch;
                let g_tap = if tc.right_hand { "G84" } else { "G74" };
                let m_spin = if tc.right_hand { "M03" } else { "M04" };
                let feed = if st.is_mill && st.modal_feed_mode == "G94" {
                    pitch * (rpm as f64)
                } else {
                    pitch
                };
                match st.ctrl {
                    ControllerKind::Brother => {
                        let g_br = if tc.right_hand { "G77" } else { "G78" };
                        let mut words = vec![g_br.to_string()];
                        if let Some(x) = b.x {
                            words.push(format!("X{}", fmt_num(x, 3)));
                        }
                        if st.is_mill {
                            if let Some(y) = b.y {
                                words.push(format!("Y{}", fmt_num(y, 3)));
                            }
                        }
                        words.push(format!("Z{}", fmt_num(tc.z_bottom, 3)));
                        words.push(format!("R{}", fmt_num(tc.r_plane, 3)));
                        words.push(format!("I{}", fmt_num(pitch, 4)));
                        words.push(format!("S{rpm}"));
                        st.lines.push(words.join(" "));
                        st.lines.push("G80".to_string());
                    }
                    ControllerKind::Haas => {
                        st.lines.push(format!("S{rpm} {m_spin}"));
                        st.spindle_rpm = rpm as f64;
                        let mut words = vec![g_tap.to_string()];
                        if let Some(x) = b.x {
                            words.push(format!("X{}", fmt_num(x * st.diam_mult, 3)));
                        }
                        if st.is_mill {
                            if let Some(y) = b.y {
                                words.push(format!("Y{}", fmt_num(y, 3)));
                            }
                        }
                        words.push(format!("Z{}", fmt_num(tc.z_bottom, 3)));
                        words.push(format!("R{}", fmt_num(tc.r_plane, 3)));
                        words.push(format!("F{}", fmt_num(feed, 3)));
                        st.lines.push(words.join(" "));
                        st.lines.push("G80".to_string());
                    }
                    ControllerKind::Baltsystem => {
                        st.lines.push(format!("G97 S{rpm} {m_spin}"));
                        st.spindle_rpm = rpm as f64;
                        let mut words = vec![g_tap.to_string()];
                        if let Some(x) = b.x {
                            words.push(format!("X{}", fmt_num(x * st.diam_mult, 3)));
                        }
                        if st.is_mill {
                            if let Some(y) = b.y {
                                words.push(format!("Y{}", fmt_num(y, 3)));
                            }
                        }
                        words.push(format!("Z{}", fmt_num(tc.z_bottom, 3)));
                        words.push(format!("R{}", fmt_num(tc.r_plane, 3)));
                        words.push(format!("F{}", fmt_num(feed, 3)));
                        st.lines.push(words.join(" "));
                        st.lines.push("G80".to_string());
                    }
                    // Fanuc, Mazak, Okuma, Syntec -> M29 S<rpm> + G84 F<S*pitch> + G80
                    _ => {
                        st.lines.push(format!("M29 S{rpm}"));
                        st.spindle_rpm = rpm as f64;
                        let mut words = vec![g_tap.to_string()];
                        if let Some(x) = b.x {
                            words.push(format!("X{}", fmt_num(x * st.diam_mult, 3)));
                        }
                        if st.is_mill {
                            if let Some(y) = b.y {
                                words.push(format!("Y{}", fmt_num(y, 3)));
                            }
                        }
                        words.push(format!("Z{}", fmt_num(tc.z_bottom, 3)));
                        words.push(format!("R{}", fmt_num(tc.r_plane, 3)));
                        words.push(format!("F{}", fmt_num(feed, 3)));
                        st.lines.push(words.join(" "));
                        st.lines.push("G80".to_string());
                    }
                }
                update_pos(st, b);
            }
        }
        ClMotion::RoughTurnCycle => {
            if let Some(ref rc) = b.rough_turn_data {
                if rc.profile_rz.len() >= 2 {
                    emit_rough_turn_cycle(st, rc);
                }
            }
        }
        ClMotion::ThreadCycle => {
            if let Some(ref th) = b.thread_data {
                emit_thread_cycle(st, th);
            }
        }
        ClMotion::TiltedPlaneOn | ClMotion::TiltedPlaneOff => {}
    }
    Ok(())
}

fn emit_arc(st: &mut IsoState, b: &ClBlock) -> Result<(), String> {
    let ccw = b.motion == ClMotion::ArcCcw;
    let nx = b.x.unwrap_or(st.cur_x);
    let ny = b.y.unwrap_or(st.cur_y);
    let nz = b.z.unwrap_or(st.cur_z);
    let f = b.feed.unwrap_or(300.0).max(0.01);

    let chord = (nx - st.cur_x).hypot(ny - st.cur_y);
    let (cx, cy, radius) = if let (Some(iv), Some(jv)) = (b.i, b.j) {
        let r_calc = iv.hypot(jv);
        (st.cur_x + iv, st.cur_y + jv, r_calc)
    } else if let Some(rv) = b.r {
        if rv.abs() <= 1e-6 || chord > 2.0 * rv.abs() + 1e-3 {
            // Geometrically impossible R -> reject rather than emit invalid arc
            return Err(format!(
                "Geometrically impossible arc R{rv:.3} for chord {chord:.3} mm"
            ));
        }
        let g_code = if ccw { "G03" } else { "G02" };
        let mut words = vec![
            g_code.to_string(),
            format!("X{}", fmt_num(nx * st.diam_mult, 3)),
        ];
        if st.is_mill {
            words.push(format!("Y{}", fmt_num(ny, 3)));
        }
        if (nz - st.cur_z).abs() > 1e-5 {
            words.push(format!("Z{}", fmt_num(nz, 3)));
        }
        words.push(format!("R{}", fmt_num(rv, 3)));
        words.push(format!("F{}", fmt_num(f, 3)));
        st.lines.push(words.join(" "));
        st.cur_x = nx;
        st.cur_y = ny;
        st.cur_z = nz;
        return Ok(());
    } else {
        st.lines.push(format!(
            "G01 X{} Y{} F{}",
            fmt_num(nx * st.diam_mult, 3),
            fmt_num(ny, 3),
            fmt_num(f, 3)
        ));
        st.cur_x = nx;
        st.cur_y = ny;
        st.cur_z = nz;
        return Ok(());
    };

    // If arc is geometrically degenerate or tiny, linearize with adaptive chord_tol <= 0.002 mm
    if radius < 0.05 || chord > 2.0 * radius + 1e-2 {
        let a0 = (st.cur_y - cy).atan2(st.cur_x - cx);
        let a1 = (ny - cy).atan2(nx - cx);
        let pts = discretize_arc_2d(cx, cy, radius.max(0.05), a0, a1, ccw, st.chord_tol_mm);
        for p in pts.into_iter().skip(1) {
            st.lines.push(format!(
                "G01 X{} Y{} F{}",
                fmt_num(p[0] * st.diam_mult, 3),
                fmt_num(p[1], 3),
                fmt_num(f, 3)
            ));
        }
    } else {
        let g_code = if ccw { "G03" } else { "G02" };
        let mut words = vec![
            g_code.to_string(),
            format!("X{}", fmt_num(nx * st.diam_mult, 3)),
        ];
        if st.is_mill {
            words.push(format!("Y{}", fmt_num(ny, 3)));
        }
        if (nz - st.cur_z).abs() > 1e-5 {
            words.push(format!("Z{}", fmt_num(nz, 3)));
        }
        words.push(format!("I{}", fmt_num(cx - st.cur_x, 3)));
        words.push(format!("J{}", fmt_num(cy - st.cur_y, 3)));
        words.push(format!("F{}", fmt_num(f, 3)));
        st.lines.push(words.join(" "));
    }
    st.cur_x = nx;
    st.cur_y = ny;
    st.cur_z = nz;
    Ok(())
}

fn emit_rough_turn_cycle(st: &mut IsoState, rc: &crate::model::RoughTurnCycleData) {
    let pts = &rc.profile_rz;
    let dm = st.diam_mult;

    match st.ctrl {
        ControllerKind::Okuma => {
            // Okuma LAP G85 calling N<lbl> G81 .. G80 contour
            let lbl = st.n_label_cursor;
            st.n_label_cursor += 100;
            st.lines.push(format!(
                "G85 N{lbl} D{} U{} W{} F{}",
                fmt_num(rc.depth_of_cut, 3),
                fmt_num(rc.allowance_x, 3),
                fmt_num(rc.allowance_z, 3),
                fmt_num(rc.feed, 3)
            ));
            st.lines.push(format!("N{lbl} G81"));
            for (idx, p) in pts.iter().enumerate() {
                if idx == 0 {
                    st.lines.push(format!("G00 X{}", fmt_num(p[0] * dm, 3)));
                    st.lines.push(format!("G01 Z{}", fmt_num(p[1], 3)));
                } else {
                    st.lines.push(format!(
                        "G01 X{} Z{}",
                        fmt_num(p[0] * dm, 3),
                        fmt_num(p[1], 3)
                    ));
                }
            }
            st.lines.push("G80".to_string());
        }
        ControllerKind::Baltsystem => {
            // Balt-System NC-210: G71 is metric units -> emit explicit profile-safe OD roughing passes
            st.lines.push("; Explicit OD rough turning passes (NC-210)".to_string());
            let max_r = pts.iter().map(|p| p[0]).fold(0.0_f64, f64::max);
            let min_r = pts.iter().map(|p| p[0]).fold(max_r, f64::min);
            let z_start = pts[0][1];
            let z_end = pts.last().map(|p| p[1]).unwrap_or(z_start);
            let z_safe = z_start + 1.5;
            let allow_r = rc.allowance_x * 0.5;
            st.lines.push(format!("G00 Z{}", fmt_num(z_safe, 3)));
            let mut r = max_r + rc.depth_of_cut.min(1.0);
            while r > min_r + allow_r + 0.05 {
                let next_r = (r - rc.depth_of_cut).max(min_r + allow_r);
                // Compute step-aware Z stop along profile (from front +Z to back -Z) so a
                // smaller-radius pass never gouges a larger-radius shoulder behind it!
                let mut z_stop = z_end + rc.allowance_z;
                let mut blocked_at_front = false;
                for w in pts.windows(2) {
                    let (r0, z0) = (w[0][0] + allow_r, w[0][1]);
                    let (r1, z1) = (w[1][0] + allow_r, w[1][1]);
                    if r0 >= next_r - 1e-4 {
                        blocked_at_front = (z0 - z_start).abs() < 1e-3;
                        z_stop = (z0 + rc.allowance_z).min(z_start);
                        break;
                    }
                    if r1 >= next_r - 1e-4 {
                        let dr = r1 - r0;
                        let t = if dr.abs() > 1e-6 {
                            ((next_r - r0) / dr).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let z_hit = z0 + t * (z1 - z0);
                        z_stop = (z_hit + rc.allowance_z).min(z_start);
                        break;
                    }
                }
                if !blocked_at_front && z_stop < z_start - 0.05 {
                    // 1. Rapid in X while clear in front of workpiece at Z_safe
                    st.lines.push(format!("G00 X{}", fmt_num(next_r * dm, 3)));
                    // 2. Axial cutting pass in Z stopping safely ahead of profile shoulder
                    st.lines.push(format!(
                        "G01 Z{} F{}",
                        fmt_num(z_stop, 3),
                        fmt_num(rc.feed, 3)
                    ));
                    // 3. Controlled radial retract off the cut wall
                    st.lines.push(format!(
                        "G01 X{} F{}",
                        fmt_num((next_r + rc.retract) * dm, 3),
                        fmt_num(rc.feed, 3)
                    ));
                    // 4. Rapid axial return in free air above the just-cleared diameter
                    st.lines.push(format!("G00 Z{}", fmt_num(z_safe, 3)));
                }
                if (next_r - (min_r + allow_r)).abs() < 1e-6 {
                    break;
                }
                r = next_r;
            }
        }
        _ => {
            // Fanuc / Haas / Mazak / Syntec / Brother: 2-block G71 Type I / II
            let p_lbl = st.n_label_cursor;
            let q_lbl = p_lbl + 10;
            st.n_label_cursor += 100;
            if rc.is_type2 {
                st.lines.push(st.comment_line(&format!(
                    "G71 TYPE II CONCAVE POCKETS {}",
                    rc.pocket_count
                )));
            }
            st.lines.push(format!(
                "G71 U{} R{}",
                fmt_num(rc.depth_of_cut, 3),
                fmt_num(rc.retract, 3)
            ));
            st.lines.push(format!(
                "G71 P{p_lbl} Q{q_lbl} U{} W{} F{}",
                fmt_num(rc.allowance_x, 3),
                fmt_num(rc.allowance_z, 3),
                fmt_num(rc.feed, 3)
            ));
            let last_i = pts.len() - 1;
            for (idx, p) in pts.iter().enumerate() {
                if idx == 0 {
                    if rc.is_type2 {
                        // Type II G71 requires BOTH X and Z on the P-block
                        st.lines.push(format!(
                            "N{p_lbl} G00 X{} Z{}",
                            fmt_num(p[0] * dm, 3),
                            fmt_num(p[1], 3)
                        ));
                    } else {
                        st.lines.push(format!("N{p_lbl} G00 X{}", fmt_num(p[0] * dm, 3)));
                        st.lines.push(format!("G01 Z{}", fmt_num(p[1], 3)));
                    }
                } else if idx == last_i {
                    st.lines.push(format!(
                        "N{q_lbl} G01 X{} Z{}",
                        fmt_num(p[0] * dm, 3),
                        fmt_num(p[1], 3)
                    ));
                } else {
                    st.lines.push(format!(
                        "G01 X{} Z{}",
                        fmt_num(p[0] * dm, 3),
                        fmt_num(p[1], 3)
                    ));
                }
            }
        }
    }
}

fn emit_thread_cycle(st: &mut IsoState, th: &crate::model::ThreadCycleData) {
    let dm = st.diam_mult;
    match st.ctrl {
        ControllerKind::Baltsystem => {
            // Explicit multi-pass G33 threading for Balt-System NC-210
            let passes = th.passes.max(2);
            let start_r = if th.internal {
                th.target_radius - th.thread_depth
            } else {
                th.target_radius + th.thread_depth
            };
            let clear_r = if th.internal {
                (start_r - 1.5).max(0.5)
            } else {
                start_r + 2.0
            };
            for p in 1..=(passes + th.spring_passes) {
                let frac = ((p.min(passes) as f64) / (passes as f64)).sqrt();
                let r = if th.internal {
                    start_r + frac * th.thread_depth
                } else {
                    start_r - frac * th.thread_depth
                };
                st.lines.push(format!(
                    "G00 X{} Z{}",
                    fmt_num(r * dm, 3),
                    fmt_num(th.z_start + 3.0, 3)
                ));
                st.lines.push(format!(
                    "G33 Z{} F{}",
                    fmt_num(th.z_end, 3),
                    fmt_num(th.pitch, 3)
                ));
                st.lines.push(format!("G00 X{}", fmt_num(clear_r * dm, 3)));
                st.lines.push(format!("G00 Z{}", fmt_num(th.z_start + 3.0, 3)));
            }
        }
        ControllerKind::Okuma => {
            st.lines.push(format!(
                "G71 X{} Z{} B60 D{} H{} F{}",
                fmt_num(th.target_radius * dm, 3),
                fmt_num(th.z_end, 3),
                fmt_num((th.thread_depth / (th.passes.max(2) as f64)).max(0.05), 3),
                fmt_num(th.thread_depth, 3),
                fmt_num(th.pitch, 3)
            ));
        }
        ControllerKind::Haas => {
            let d_first = (th.thread_depth / (th.passes.max(2) as f64).sqrt()).max(0.08);
            st.lines.push(format!(
                "G76 X{} Z{} K{} D{} A60 F{}",
                fmt_num(th.target_radius * dm, 3),
                fmt_num(th.z_end, 3),
                fmt_num(th.thread_depth, 3),
                fmt_num(d_first, 3),
                fmt_num(th.pitch, 3)
            ));
        }
        _ => {
            // Fanuc / Mazak / Syntec / Brother: 2-block G76
            let depth_um = (th.thread_depth * 1000.0).round() as u32;
            let first_um =
                ((th.thread_depth / (th.passes.max(2) as f64).sqrt()) * 1000.0).round() as u32;
            let sp = th.spring_passes.min(99);
            st.lines.push(format!("G76 P{sp:02}0060 Q50 R0.02"));
            st.lines.push(format!(
                "G76 X{} Z{} P{depth_um} Q{} F{}",
                fmt_num(th.target_radius * dm, 3),
                fmt_num(th.z_end, 3),
                first_um.max(50),
                fmt_num(th.pitch, 3)
            ));
        }
    }
}

fn append_coords(words: &mut Vec<String>, b: &ClBlock, diam_mult: f64, is_mill: bool) {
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

fn update_pos(st: &mut IsoState, b: &ClBlock) {
    if let Some(x) = b.x {
        st.cur_x = x;
    }
    if let Some(y) = b.y {
        st.cur_y = y;
    }
    if let Some(z) = b.z {
        st.cur_z = z;
    }
}
