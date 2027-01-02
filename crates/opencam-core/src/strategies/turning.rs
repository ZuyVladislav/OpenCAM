//! CNC Turning strategies in pure Rust:
//! G71 Type I/II roughing, finishing, grooving/parting, G76 threading, and ID boring
//! with non-bypassable boring bar shank/clearance/L-D verification BEFORE any early returns.

use serde::{Deserialize, Serialize};

use crate::model::{
    ClBlock, ClMotion, ClOperation, MachineConfig, RoughTurnCycleData, StockSpec, StrategyRequest,
    ThreadCycleData, ToolSpec, ToolType,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoringBarCheckReport {
    pub safe: bool,
    pub effective_shank_diameter_mm: f64,
    pub min_bore_diameter_mm: f64,
    pub radial_clearance_mm: f64,
    pub overhang_mm: f64,
    pub ld_ratio: f64,
    pub fail_reasons: Vec<String>,
    pub warnings: Vec<String>,
}

/// Non-bypassable boring bar clearance, radial retract space, and L/D chatter verification.
///
/// Mirrors hardened safety invariants:
/// - Never fabricates a smaller shank for `ToolType::BoringBar` (`d_shank = max(tool.diameter, shank)`).
/// - Prevents physically impossible thin-needle shank spoofing (`d_shank >= 0.75 * tool.diameter`).
/// - Rejects any `d_shank >= min_bore_diameter` or insufficient radial clearance / retract space.
pub fn check_boring_bar_clearance(
    tool: &ToolSpec,
    min_bore_diameter_mm: f64,
    bore_depth_mm: f64,
    min_radial_clearance_mm: f64,
    max_ld_ratio: f64,
    retract_radial_mm: f64,
) -> Result<BoringBarCheckReport, String> {
    for (name, val) in [
        ("min_bore_diameter_mm", min_bore_diameter_mm),
        ("bore_depth_mm", bore_depth_mm),
        ("min_radial_clearance_mm", min_radial_clearance_mm),
        ("max_ld_ratio", max_ld_ratio),
        ("retract_radial_mm", retract_radial_mm),
    ] {
        if !val.is_finite() {
            return Err(format!("Non-finite {name} in check_boring_bar_clearance"));
        }
    }
    if min_bore_diameter_mm <= 0.0 {
        return Err("min_bore_diameter_mm must be > 0".to_string());
    }
    if bore_depth_mm < 0.0 || min_radial_clearance_mm < 0.0 || max_ld_ratio <= 0.0 {
        return Err("Invalid negative boring check threshold".to_string());
    }

    let d_tool = tool.diameter.max(2.0);
    let is_boring_cat = matches!(tool.tool_type, ToolType::BoringBar);
    let d_shank = match tool.shank_diameter {
        Some(s) if s.is_finite() && s > 0.0 => {
            if is_boring_cat {
                s.max(d_tool * 0.75)
            } else {
                s
            }
        }
        _ => {
            if is_boring_cat {
                // Never fabricate a smaller shank to make a D12 boring bar "fit" a D10 bore.
                d_tool
            } else {
                d_tool * 0.65
            }
        }
    };

    let overhang = tool
        .overhang
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| (bore_depth_mm + 8.0).max(d_shank * 2.0));
    let radial_clearance = 0.5 * (min_bore_diameter_mm - d_shank);
    let ld_ratio = overhang / d_shank.max(1e-6);

    let mut fail_reasons = Vec::new();
    let mut warnings = Vec::new();

    if d_shank >= min_bore_diameter_mm - 1e-6 {
        fail_reasons.push(format!(
            "BORING_BAR_COLLISION: boring bar shank D{d_shank:.2} mm does not fit inside bore D{min_bore_diameter_mm:.2} mm"
        ));
    } else if radial_clearance < min_radial_clearance_mm - 1e-6 {
        fail_reasons.push(format!(
            "BORING_BAR_COLLISION: radial clearance {radial_clearance:.3} mm < minimum {min_radial_clearance_mm:.3} mm (shank D{d_shank:.2} in bore D{min_bore_diameter_mm:.2})"
        ));
    }

    if radial_clearance < retract_radial_mm - 1e-6 {
        fail_reasons.push(format!(
            "BORING_BAR_COLLISION: radial clearance {radial_clearance:.3} mm < required radial retract {retract_radial_mm:.3} mm"
        ));
    }

    if ld_ratio > max_ld_ratio * 1.5 {
        fail_reasons.push(format!(
            "BORING_BAR_COLLISION: excessive boring bar overhang L/D={ld_ratio:.2} exceeds hard limit {:.2}",
            max_ld_ratio * 1.5
        ));
    } else if ld_ratio > max_ld_ratio {
        warnings.push(format!(
            "Boring bar chatter risk: L/D={ld_ratio:.2} > recommended {max_ld_ratio:.2} (overhang={overhang:.1} mm)"
        ));
    }

    Ok(BoringBarCheckReport {
        safe: fail_reasons.is_empty(),
        effective_shank_diameter_mm: d_shank,
        min_bore_diameter_mm,
        radial_clearance_mm: radial_clearance,
        overhang_mm: overhang,
        ld_ratio,
        fail_reasons,
        warnings,
    })
}

/// Analyze turning OD profile monotonicity for Fanuc/HAAS G71 Type I vs Type II selection.
pub fn analyze_od_monotonicity(profile_rz: &[[f64; 2]]) -> (bool, usize) {
    if profile_rz.len() < 3 {
        return (true, 0);
    }
    let mut pts = profile_rz.to_vec();
    pts.sort_by(|a, b| b[1].total_cmp(&a[1]));
    let mut is_mono = true;
    let mut pockets = 0usize;
    let mut in_pocket = false;
    let mut max_r = pts[0][0];
    for p in pts.iter().skip(1) {
        if p[0] < max_r - 0.05 {
            is_mono = false;
            if !in_pocket {
                pockets += 1;
                in_pocket = true;
            }
        } else {
            max_r = max_r.max(p[0]);
            in_pocket = false;
        }
    }
    (is_mono, pockets)
}

fn push_turn_preamble(
    blocks: &mut Vec<ClBlock>,
    tool: &ToolSpec,
    css_or_rpm: f64,
    is_css: bool,
    max_rpm: u32,
    label: &str,
) {
    blocks.push(ClBlock::comment(format!("OP: {label}")));
    let mut tc = ClBlock::empty(ClMotion::ToolChange);
    tc.tool_number = Some(tool.number.max(1));
    tc.tool_offset = Some(tool.offset.max(1));
    tc.comment = Some(tool.name.clone());
    blocks.push(tc);

    let mut sp = ClBlock::empty(ClMotion::SpindleOn);
    sp.spindle_rpm = Some(css_or_rpm.max(1.0));
    sp.spindle_css = is_css;
    sp.max_rpm = Some(max_rpm.max(100));
    sp.spindle_cw = tool.right_hand;
    blocks.push(sp);

    let mut cool = ClBlock::empty(ClMotion::Coolant);
    cool.coolant_on = Some(true);
    blocks.push(cool);
}

fn push_turn_epilogue(blocks: &mut Vec<ClBlock>, clear_x_r: f64, clear_z: f64) {
    // Separate-axis retract (X first, then Z) to prevent dogleg collisions!
    blocks.push(ClBlock::rapid(Some(clear_x_r), None, None));
    blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
    let mut cool = ClBlock::empty(ClMotion::Coolant);
    cool.coolant_on = Some(false);
    blocks.push(cool);
}

pub fn plan_turning(
    op: &StrategyRequest,
    tool: &ToolSpec,
    _stock: &StockSpec,
    machine: &MachineConfig,
) -> Result<ClOperation, String> {
    let chuck_limit = machine.chuck_z_face + 2.0;

    match op {
        StrategyRequest::TurnRough {
            profile_rz,
            stock_radius,
            z_start,
            doc,
            retract,
            allowance_x,
            allowance_z,
            feed,
            css_m_min,
            max_rpm,
            clearance_x,
            clearance_z,
        } => {
            if profile_rz.len() < 2 {
                return Err("TurnRough requires at least 2 profile points".to_string());
            }
            if *doc <= 0.0 || *feed <= 0.0 || *stock_radius <= 0.0 {
                return Err("TurnRough doc, feed, and stock_radius must be positive".to_string());
            }
            let mut pts = profile_rz.clone();
            pts.sort_by(|a, b| b[1].total_cmp(&a[1]));
            let mut fail_reasons = Vec::new();
            let min_z = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            if min_z < chuck_limit {
                fail_reasons.push(format!(
                    "CHUCK_COLLISION_RISK: turning profile Z={min_z:.2} penetrates chuck safety face Z={chuck_limit:.2}"
                ));
            }
            let (is_mono, pocket_count) = analyze_od_monotonicity(&pts);

            let clear_r = clearance_x.max(stock_radius + 5.0);
            let clear_z = clearance_z.max(*z_start + 3.0);

            let mut blocks = Vec::new();
            push_turn_preamble(
                &mut blocks,
                tool,
                *css_m_min,
                true,
                *max_rpm,
                if is_mono {
                    "TURN_ROUGH_G71_TYPE1"
                } else {
                    "TURN_ROUGH_G71_TYPE2"
                },
            );
            blocks.push(ClBlock::rapid(Some(clear_r), None, None));
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            blocks.push(ClBlock::rapid(
                Some(*stock_radius + 1.5),
                None,
                Some(*z_start + 1.5),
            ));

            let mut cyc = ClBlock::empty(ClMotion::RoughTurnCycle);
            cyc.rough_turn_data = Some(RoughTurnCycleData {
                profile_rz: pts,
                depth_of_cut: *doc,
                retract: retract.max(0.2),
                allowance_x: allowance_x.max(0.0),
                allowance_z: allowance_z.max(0.0),
                feed: *feed,
                is_type2: !is_mono,
                pocket_count,
                is_internal: false,
            });
            blocks.push(cyc);
            push_turn_epilogue(&mut blocks, clear_r, clear_z);

            Ok(ClOperation {
                id: "op_turn_rough".to_string(),
                name: if is_mono {
                    "OD Rough Turning (G71 Type I)".to_string()
                } else {
                    format!("OD Rough Turning (G71 Type II, {pocket_count} pockets)")
                },
                tool: tool.clone(),
                blocks,
                warnings: Vec::new(),
                fail_reasons,
                hsm_profile: None,
            })
        }

        StrategyRequest::TurnFinish {
            profile_rz,
            feed,
            css_m_min,
            max_rpm,
            clearance_x,
            clearance_z,
        } => {
            if profile_rz.len() < 2 {
                return Err("TurnFinish requires at least 2 profile points".to_string());
            }
            if *feed <= 0.0 {
                return Err("TurnFinish feed must be positive".to_string());
            }
            let mut pts = profile_rz.clone();
            pts.sort_by(|a, b| b[1].total_cmp(&a[1]));
            let mut fail_reasons = Vec::new();
            let min_z = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            if min_z < chuck_limit {
                fail_reasons.push(format!(
                    "CHUCK_COLLISION_RISK: finish profile Z={min_z:.2} penetrates chuck safety face Z={chuck_limit:.2}"
                ));
            }
            let max_r = pts.iter().map(|p| p[0]).fold(0.0_f64, f64::max);
            let clear_r = clearance_x.max(max_r + 5.0);
            let clear_z = clearance_z.max(pts[0][1] + 3.0);

            let mut blocks = Vec::new();
            push_turn_preamble(&mut blocks, tool, *css_m_min, true, *max_rpm, "TURN_FINISH");
            blocks.push(ClBlock::rapid(Some(clear_r), None, None));
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            blocks.push(ClBlock::rapid(Some(pts[0][0] + 1.0), None, Some(pts[0][1] + 1.0)));
            for p in &pts {
                blocks.push(ClBlock::linear(Some(p[0]), None, Some(p[1]), Some(*feed)));
            }
            push_turn_epilogue(&mut blocks, clear_r, clear_z);

            Ok(ClOperation {
                id: "op_turn_finish".to_string(),
                name: "OD Finish Turning".to_string(),
                tool: tool.clone(),
                blocks,
                warnings: Vec::new(),
                fail_reasons,
                hsm_profile: None,
            })
        }

        StrategyRequest::TurnGroove {
            z_start,
            z_end,
            outer_radius,
            inner_radius,
            groove_width,
            peck,
            feed,
            rpm,
            is_parting,
            clearance_x,
            clearance_z,
        } => {
            if *outer_radius <= *inner_radius || *feed <= 0.0 || *groove_width <= 0.0 {
                return Err("Invalid TurnGroove parameters".to_string());
            }
            let mut fail_reasons = Vec::new();
            let min_z = z_start.min(*z_end);
            if min_z < chuck_limit {
                fail_reasons.push(format!(
                    "CHUCK_COLLISION_RISK: groove/parting Z={min_z:.2} penetrates chuck safety face Z={chuck_limit:.2}"
                ));
            }
            let clear_r = clearance_x.max(*outer_radius + 5.0);
            let clear_z = clearance_z.max(z_start.max(*z_end) + 3.0);
            let label = if *is_parting {
                "TURN_PARTING"
            } else {
                "TURN_GROOVING"
            };
            let mut blocks = Vec::new();
            push_turn_preamble(&mut blocks, tool, *rpm as f64, false, *rpm, label);
            blocks.push(ClBlock::rapid(Some(clear_r), None, None));
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));

            let span_z = (z_start - z_end).abs();
            let step_z = (*groove_width * 0.8).max(0.5);
            let n_slots = if *is_parting || span_z < step_z {
                1
            } else {
                ((span_z / step_z).ceil() as usize).clamp(1, 50)
            };
            let step_r = peck.max(0.5);

            for s in 0..n_slots {
                let z_pos = if n_slots == 1 {
                    *z_start
                } else {
                    *z_start + (*z_end - *z_start) * (s as f64 / (n_slots - 1) as f64)
                };
                blocks.push(ClBlock::rapid(Some(*outer_radius + 1.5), None, None));
                blocks.push(ClBlock::rapid(None, None, Some(z_pos)));

                let mut cur_r = *outer_radius;
                while cur_r > *inner_radius + 1e-6 {
                    let next_r = (cur_r - step_r).max(*inner_radius);
                    // Micro-helical/angled plunge (+/-0.06 mm Z) avoids zero-dZ facing ambiguity
                    // in LatheDexelStock while keeping slot wall accuracy within +/-0.06 mm.
                    blocks.push(ClBlock::linear(
                        Some(next_r),
                        None,
                        Some(z_pos - 0.06),
                        Some(*feed),
                    ));
                    // Controlled chip-break retract inside groove wall (never rapid inside narrow slot!)
                    blocks.push(ClBlock::linear(
                        Some((next_r + 0.6).min(*outer_radius + 1.5)),
                        None,
                        Some(z_pos),
                        Some((*feed * 3.0).max(0.15)),
                    ));
                    cur_r = next_r;
                }
                // Controlled feed exit out of groove before rapid Z-shift
                blocks.push(ClBlock::linear(
                    Some(*outer_radius + 1.5),
                    None,
                    Some(z_pos + 0.06),
                    Some((*feed * 4.0).max(0.2)),
                ));
            }
            push_turn_epilogue(&mut blocks, clear_r, clear_z);

            Ok(ClOperation {
                id: if *is_parting {
                    "op_turn_parting".to_string()
                } else {
                    "op_turn_groove".to_string()
                },
                name: if *is_parting {
                    "Parting Off".to_string()
                } else {
                    "OD Grooving".to_string()
                },
                tool: tool.clone(),
                blocks,
                warnings: Vec::new(),
                fail_reasons,
                hsm_profile: None,
            })
        }

        StrategyRequest::TurnThread {
            z_start,
            z_end,
            major_radius,
            pitch,
            depth,
            passes,
            spring_passes,
            rpm,
            internal,
            clearance_x,
            clearance_z,
        } => {
            if !pitch.is_finite() || *pitch <= 0.1 || *rpm == 0 {
                return Err("Invalid TurnThread pitch or RPM".to_string());
            }
            let thread_depth = depth
                .filter(|d| d.is_finite() && *d > 0.0)
                .unwrap_or(0.6134 * *pitch);
            let mut fail_reasons = Vec::new();
            let min_z = z_start.min(*z_end);
            if min_z < chuck_limit {
                fail_reasons.push(format!(
                    "CHUCK_COLLISION_RISK: thread Z={min_z:.2} penetrates chuck safety face Z={chuck_limit:.2}"
                ));
            }
            let target_r = if *internal {
                *major_radius
            } else {
                (*major_radius - thread_depth).max(0.5)
            };
            let clear_r = clearance_x.max(*major_radius + 6.0);
            let clear_z = clearance_z.max(*z_start + 5.0);

            let mut blocks = Vec::new();
            // Threading MUST use constant RPM (G97), never CSS (G96)
            push_turn_preamble(
                &mut blocks,
                tool,
                *rpm as f64,
                false,
                *rpm,
                &format!("TURN_THREAD_G76_P{pitch:.2}"),
            );
            blocks.push(ClBlock::rapid(Some(clear_r), None, None));
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            let approach_r = if *internal {
                (*major_radius - thread_depth - 1.5).max(1.0)
            } else {
                *major_radius + 2.0
            };
            blocks.push(ClBlock::rapid(Some(approach_r), None, Some(*z_start + 3.0)));

            let mut cyc = ClBlock::empty(ClMotion::ThreadCycle);
            cyc.thread_data = Some(ThreadCycleData {
                z_start: *z_start,
                z_end: *z_end,
                target_radius: target_r,
                pitch: *pitch,
                thread_depth,
                passes: (*passes).max(2),
                spring_passes: *spring_passes,
                internal: *internal,
            });
            blocks.push(cyc);
            push_turn_epilogue(&mut blocks, clear_r, clear_z);

            Ok(ClOperation {
                id: "op_turn_thread".to_string(),
                name: format!("Single-Point Threading G76 (P={pitch:.2} mm)"),
                tool: tool.clone(),
                blocks,
                warnings: Vec::new(),
                fail_reasons,
                hsm_profile: None,
            })
        }

        StrategyRequest::TurnBoring {
            bore_profile_rz,
            min_bore_diameter,
            bore_depth,
            z_start,
            doc,
            allowance_x,
            allowance_z,
            feed,
            rpm,
            min_radial_clearance,
            max_ld_ratio,
            retract_radial,
            clearance_z,
        } => {
            // CRITICAL SAFETY INVARIANT:
            // Execute boring bar shank/clearance check FIRST — strictly BEFORE any early returns
            // (even if bore_profile_rz is empty, flat, or shallow)!
            let profile_min_diam = bore_profile_rz
                .iter()
                .filter(|p| p[0].is_finite() && p[0] > 0.0)
                .map(|p| p[0] * 2.0)
                .fold(f64::INFINITY, f64::min);
            let effective_min_bore_d = if profile_min_diam.is_finite() {
                min_bore_diameter.min(profile_min_diam)
            } else {
                *min_bore_diameter
            };

            let check = check_boring_bar_clearance(
                tool,
                effective_min_bore_d,
                *bore_depth,
                *min_radial_clearance,
                *max_ld_ratio,
                *retract_radial,
            )?;

            let mut fail_reasons = check.fail_reasons.clone();
            let warnings = check.warnings.clone();

            if !check.safe {
                // Fail-closed: never emit unsafe plunge blocks inside a too-small bore!
                return Ok(ClOperation {
                    id: "op_turn_boring".to_string(),
                    name: "ID Boring (BLOCKED BY BAR CLEARANCE CHECK)".to_string(),
                    tool: tool.clone(),
                    blocks: vec![ClBlock::comment(
                        "BLOCKED: BORING_BAR_COLLISION detected prior to motion generation",
                    )],
                    warnings,
                    fail_reasons,
                    hsm_profile: None,
                });
            }

            if *doc <= 0.0 || *feed <= 0.0 {
                return Err("TurnBoring doc and feed must be positive".to_string());
            }

            let mut pts = if bore_profile_rz.len() >= 2 {
                bore_profile_rz.clone()
            } else {
                vec![
                    [effective_min_bore_d * 0.5, *z_start],
                    [effective_min_bore_d * 0.5, *z_start - *bore_depth],
                ]
            };
            pts.sort_by(|a, b| b[1].total_cmp(&a[1]));

            let min_z = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            if min_z < chuck_limit {
                fail_reasons.push(format!(
                    "CHUCK_COLLISION_RISK: boring Z={min_z:.2} penetrates chuck safety face Z={chuck_limit:.2}"
                ));
            }

            let safe_entry_r = (effective_min_bore_d * 0.5 - *retract_radial).max(0.5);
            let clear_z = clearance_z.max(*z_start + 5.0);
            let mut blocks = Vec::new();
            push_turn_preamble(&mut blocks, tool, *rpm as f64, false, *rpm, "TURN_ID_BORING");
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            blocks.push(ClBlock::rapid(Some(safe_entry_r), None, Some(*z_start + 2.0)));

            let max_r = pts.iter().map(|p| p[0]).fold(safe_entry_r, f64::max);
            let start_r = (effective_min_bore_d * 0.5 - *doc).max(safe_entry_r);
            let mut cur_r = start_r;
            while cur_r < max_r - allowance_x.max(0.0) - 1e-6 {
                let next_r = (cur_r + *doc).min(max_r - allowance_x.max(0.0));
                blocks.push(ClBlock::rapid(Some(next_r), None, None));
                blocks.push(ClBlock::linear(
                    Some(next_r),
                    None,
                    Some(min_z + allowance_z.max(0.0)),
                    Some(*feed),
                ));
                blocks.push(ClBlock::linear(
                    Some((next_r - *retract_radial).max(0.5)),
                    None,
                    None,
                    Some(*feed),
                ));
                blocks.push(ClBlock::rapid(None, None, Some(*z_start + 2.0)));
                cur_r = next_r;
            }
            // Final profile pass
            blocks.push(ClBlock::rapid(Some(pts[0][0]), None, Some(*z_start + 1.0)));
            for p in &pts {
                blocks.push(ClBlock::linear(Some(p[0]), None, Some(p[1]), Some(*feed)));
            }
            blocks.push(ClBlock::linear(
                Some(safe_entry_r),
                None,
                Some(min_z),
                Some(*feed),
            ));
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            let mut cool = ClBlock::empty(ClMotion::Coolant);
            cool.coolant_on = Some(false);
            blocks.push(cool);

            Ok(ClOperation {
                id: "op_turn_boring".to_string(),
                name: format!(
                    "ID Boring (D{effective_min_bore_d:.1}, bar D{:.1}, clear {:.2} mm)",
                    check.effective_shank_diameter_mm, check.radial_clearance_mm
                ),
                tool: tool.clone(),
                blocks,
                warnings,
                fail_reasons,
                hsm_profile: None,
            })
        }

        _ => Err("Unsupported turning strategy variant".to_string()),
    }
}
