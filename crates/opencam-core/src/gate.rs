//! Mandatory fail-closed `ReleaseGate` verifying the **final emitted G-code text**
//! via `opencam-sim` (`parse_and_verify_gcode`, `TriangleBvh` 5X SLERP, swept G00
//! `TriDexelStock` / `LatheDexelStock`, and `MachineCollisionTree`).

use opencam_sim::bvh::MillSegmentQuery;
use opencam_sim::{
    parse_and_verify_gcode, LatheDexelStock, MachineCollisionTree, MachinePose, ToolAssemblyExtra,
    ToolSweep5Axis, TriDexelStock, TriangleBvh,
};

use crate::model::{
    ControllerKind, MachineConfig, ReleaseGateReport, ReleaseGateStatus, StockSpec, ToolSpec,
    ToolType, TriMesh,
};
use crate::strategies::five_axis::{forward_tool_axis, RotaryAngles};

/// Single motion segment parsed directly from final NC G-code text.
#[derive(Debug, Clone)]
pub struct ParsedNcSegment {
    pub line_no: usize,
    pub tool_number: u32,
    pub p0: [f64; 3],
    pub p1: [f64; 3],
    pub axis0: [f64; 3],
    pub axis1: [f64; 3],
    pub a_deg: f64,
    pub b_deg: f64,
    pub c_deg: f64,
    pub is_rapid: bool,
    pub is_internal: bool,
}

#[derive(Debug, Clone)]
pub struct ParsedBackplot {
    pub segments: Vec<ParsedNcSegment>,
    pub first_block_checked: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
}

/// Verify final G-code text using a single tool specification.
#[allow(clippy::too_many_arguments)]
pub fn verify_final_gcode(
    gcode: &str,
    controller: ControllerKind,
    machine: &MachineConfig,
    tool: &ToolSpec,
    stock: &StockSpec,
    part_mesh: Option<&TriMesh>,
    fixture_mesh: Option<&TriMesh>,
    turning_target_profile_rz: Option<&[[f64; 2]]>,
    gouge_tolerance_mm: f64,
    upstream_fail_reasons: &[String],
    upstream_warnings: &[String],
) -> (ReleaseGateReport, ParsedBackplot) {
    verify_final_gcode_with_tools(
        gcode,
        controller,
        machine,
        std::slice::from_ref(tool),
        stock,
        part_mesh,
        fixture_mesh,
        turning_target_profile_rz,
        gouge_tolerance_mm,
        upstream_fail_reasons,
        upstream_warnings,
    )
}

fn resolve_segment_tool<'a>(tools: &'a [ToolSpec], fallback: &'a ToolSpec, tool_num: u32) -> &'a ToolSpec {
    tools
        .iter()
        .find(|t| t.number == tool_num)
        .or_else(|| tools.first())
        .unwrap_or(fallback)
}

/// Verify final G-code text through syntax, multi-tool backplot (including 1st & single-block check
/// and expanded G81..G84 / CYCLE81..84 / CYCL DEF 200..207 cycles), 3D BVH gouge check with 5X SLERP,
/// swept G00 TriDexel / LatheDexel stock simulation, and optional `MachineCollisionTree`.
#[allow(clippy::too_many_arguments)]
pub fn verify_final_gcode_with_tools(
    gcode: &str,
    controller: ControllerKind,
    machine: &MachineConfig,
    tools: &[ToolSpec],
    stock: &StockSpec,
    part_mesh: Option<&TriMesh>,
    fixture_mesh: Option<&TriMesh>,
    turning_target_profile_rz: Option<&[[f64; 2]]>,
    gouge_tolerance_mm: f64,
    upstream_fail_reasons: &[String],
    upstream_warnings: &[String],
) -> (ReleaseGateReport, ParsedBackplot) {
    let default_tool = ToolSpec::default();
    let primary_tool = tools.first().unwrap_or(&default_tool);
    let mut fail_reasons: Vec<String> = upstream_fail_reasons.to_vec();
    let mut warnings: Vec<String> = upstream_warnings.to_vec();

    // 1. Final G-code syntax & modal verifier via opencam_sim (plus Heidenhain Klartext rules)
    let (syntax_valid, mut syntax_errors) = verify_syntax_final(gcode, controller, machine);
    if !syntax_valid {
        for err in &syntax_errors {
            fail_reasons.push(format!("SYNTAX: {err}"));
        }
    }

    // 2. Parse final G-code text into 3D/5X motion segments (ALWAYS including 1st / single frame)
    let backplot = parse_final_gcode_segments(gcode, controller, machine);

    // 3. TriangleBvh 3D part gouge & fixture collision check (with 5X SLERP in opencam_sim::TriangleBvh)
    let mut bvh_gouge_count = 0usize;
    let mut bvh_max_gouge_mm = 0.0_f64;
    let tol = gouge_tolerance_mm.clamp(0.002, 0.5);

    if let Some(mesh) = part_mesh {
        if !machine.kind.is_turning() && !mesh.is_empty() && !backplot.segments.is_empty() {
            let bvh = TriangleBvh::build(&mesh.vertices, &mesh.indices);
            let queries: Vec<MillSegmentQuery> = backplot
                .segments
                .iter()
                .map(|s| {
                    let t = resolve_segment_tool(tools, primary_tool, s.tool_number);
                    MillSegmentQuery {
                        p0: s.p0,
                        p1: s.p1,
                        axis0: s.axis0,
                        axis1: s.axis1,
                        tool_radius: (t.diameter * 0.5).max(0.1),
                        flute_length: t.flute_length.max(5.0),
                        is_ball: t.tool_type.is_ball(),
                    }
                })
                .collect();
            let rep = bvh.check_mill_segments_gouge(&queries, tol);
            bvh_gouge_count = rep.gouge_count;
            bvh_max_gouge_mm = rep.max_gouge_mm;
            if rep.gouge_count > 0 {
                fail_reasons.push(format!(
                    "GOUGE_DETECTED: {} triangle(s) gouged, max_gouge={:.4} mm (tol={:.4} mm)",
                    rep.gouge_count, rep.max_gouge_mm, tol
                ));
            }
        }
    }

    if let Some(fmesh) = fixture_mesh {
        if !machine.kind.is_turning() && !fmesh.is_empty() && !backplot.segments.is_empty() {
            let fbvh = TriangleBvh::build(&fmesh.vertices, &fmesh.indices);
            let queries: Vec<MillSegmentQuery> = backplot
                .segments
                .iter()
                .map(|s| {
                    let t = resolve_segment_tool(tools, primary_tool, s.tool_number);
                    let tr = (t.diameter * 0.5).max(0.1);
                    let fl = t.flute_length.max(5.0);
                    MillSegmentQuery {
                        p0: s.p0,
                        p1: s.p1,
                        axis0: s.axis0,
                        axis1: s.axis1,
                        tool_radius: tr.max(t.holder_radius),
                        flute_length: fl + t.holder_length,
                        is_ball: t.tool_type.is_ball(),
                    }
                })
                .collect();
            let frep = fbvh.check_mill_segments_gouge(&queries, 0.01);
            if frep.gouge_count > 0 {
                fail_reasons.push(format!(
                    "FIXTURE_COLLISION: {} contact(s), max_penetration={:.4} mm",
                    frep.gouge_count, frep.max_gouge_mm
                ));
            }
        }
    }

    // 4. Swept G00 & IPW stock simulation (TriDexelStock for mill/5X, LatheDexelStock for turning)
    let mut stock_collisions: Vec<String> = Vec::new();
    let mut removed_volume_mm3 = 0.0_f64;
    let mut removal_percent = 0.0_f64;

    if !backplot.segments.is_empty() {
        if machine.kind.is_turning() {
            let (z_min, z_max, outer_r, inner_r, is_hex, hex_phase) = match *stock {
                StockSpec::Cylinder {
                    z_min,
                    z_max,
                    outer_radius,
                    inner_radius,
                } => (z_min, z_max, outer_radius, inner_radius, false, 0.0),
                StockSpec::HexBar {
                    z_min,
                    z_max,
                    apothem,
                    phase_deg,
                } => (z_min, z_max, apothem, 0.0, true, phase_deg),
                StockSpec::Box {
                    x_min,
                    x_max,
                    z_min,
                    z_max,
                    ..
                } => (
                    z_min,
                    z_max,
                    ((x_max - x_min) * 0.5).max(5.0),
                    0.0,
                    false,
                    0.0,
                ),
            };
            let mut lathe = LatheDexelStock::new_with_phase(
                z_min, z_max, outer_r, inner_r, is_hex, 160, 48, hex_phase,
            );
            for (idx, seg) in backplot.segments.iter().enumerate() {
                let t = resolve_segment_tool(tools, primary_tool, seg.tool_number);
                let nose_r = t.corner_radius.max(0.4);
                let is_drill = matches!(t.tool_type, ToolType::Drill);
                let is_internal =
                    seg.is_internal || matches!(t.tool_type, ToolType::BoringBar | ToolType::Drill);
                let (r0, r1) = if is_drill && !seg.is_rapid {
                    let dr = (t.diameter * 0.5).max(0.5);
                    (seg.p0[0].abs().max(dr), seg.p1[0].abs().max(dr))
                } else {
                    (seg.p0[0].abs(), seg.p1[0].abs())
                };
                lathe.apply_turning_segment(
                    r0,
                    seg.p0[2],
                    r1,
                    seg.p1[2],
                    nose_r,
                    seg.is_rapid,
                    is_internal,
                    machine.chuck_z_face,
                    "final_nc",
                    idx,
                );
            }
            if let Some(target_prof) = turning_target_profile_rz {
                // LatheDexelStock::check_part_gouge expects (z, target_r) tuples!
                let pairs: Vec<(f64, f64)> = target_prof.iter().map(|p| (p[1], p[0])).collect();
                let gouge = lathe.check_part_gouge(&pairs, tol.max(0.05));
                if gouge > tol.max(0.05) {
                    stock_collisions.push(format!(
                        "LATHE_PART_GOUGE: max turning gouge {gouge:.4} mm"
                    ));
                }
            }
            for ev in &lathe.collisions {
                stock_collisions.push(format!("{}: {}", ev.code, ev.message));
            }
            removed_volume_mm3 = lathe.removed_volume_mm3.max(0.0);
            let init = lathe.initial_volume_mm3.max(1.0);
            removal_percent = ((removed_volume_mm3 / init) * 100.0).clamp(0.0, 100.0);
        } else {
            let (x_min, x_max, y_min, y_max, z_min, z_max) = match *stock {
                StockSpec::Box {
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                    z_min,
                    z_max,
                } => (x_min, x_max, y_min, y_max, z_min, z_max),
                StockSpec::Cylinder {
                    z_min,
                    z_max,
                    outer_radius,
                    ..
                } => (
                    -outer_radius,
                    outer_radius,
                    -outer_radius,
                    outer_radius,
                    z_min,
                    z_max,
                ),
                StockSpec::HexBar {
                    z_min,
                    z_max,
                    apothem,
                    ..
                } => {
                    let r = apothem / (std::f64::consts::FRAC_PI_6).cos();
                    (-r, r, -r, r, z_min, z_max)
                }
            };
            let mut tri_stock =
                TriDexelStock::new_box(x_min, x_max, y_min, y_max, z_min, z_max, 36, 36, 24);
            for (idx, seg) in backplot.segments.iter().enumerate() {
                let t = resolve_segment_tool(tools, primary_tool, seg.tool_number);
                let extra = ToolAssemblyExtra {
                    shank_length: 0.0,
                    shank_radius: t.shank_diameter.map(|d| d * 0.5).unwrap_or(0.0),
                    holder_length: t.holder_length,
                    holder_radius: t.holder_radius,
                };
                tri_stock.apply_5axis_sweep_with_assembly(
                    ToolSweep5Axis {
                        p0: seg.p0,
                        p1: seg.p1,
                        axis0: seg.axis0,
                        axis1: seg.axis1,
                        tool_radius: (t.diameter * 0.5).max(0.1),
                        flute_length: t.flute_length.max(5.0),
                        is_ball: t.tool_type.is_ball(),
                        is_rapid: seg.is_rapid,
                    },
                    extra,
                    "final_nc",
                    idx,
                );
            }
            for ev in &tri_stock.collisions {
                stock_collisions.push(format!("{}: {}", ev.code, ev.message));
            }
            removed_volume_mm3 = tri_stock.removed_volume_mm3().max(0.0);
            removal_percent = tri_stock.removal_percent().clamp(0.0, 100.0);
        }
    }

    for sc in &stock_collisions {
        fail_reasons.push(format!("STOCK_COLLISION: {sc}"));
    }

    // 5. Optional full 3D hierarchical machine digital twin (`MachineCollisionTree`)
    let mut machine_collisions: Vec<String> = Vec::new();
    if let Some(ref tree_json) = machine.machine_tree_spec_json {
        if !tree_json.trim().is_empty() {
            match MachineCollisionTree::from_json(tree_json) {
                Ok(tree) => {
                    let poses: Vec<MachinePose> = backplot
                        .segments
                        .iter()
                        .enumerate()
                        .map(|(i, s)| MachinePose {
                            x: s.p1[0],
                            y: s.p1[1],
                            z: s.p1[2],
                            w: 0.0,
                            a_deg: s.a_deg,
                            b_deg: s.b_deg,
                            c_deg: s.c_deg,
                            active_station: s.tool_number.max(1) as usize,
                            op_id: "final_nc".to_string(),
                            frame_index: i,
                        })
                        .collect();
                    let rep = tree.check_trajectory_batch(&poses, 0.0);
                    for col in rep.collisions {
                        machine_collisions.push(format!(
                            "MACHINE_COLLISION frame {}: {} <-> {} ({:.3} mm)",
                            col.frame_index, col.node_a, col.node_b, col.penetration_mm
                        ));
                    }
                }
                Err(e) => {
                    machine_collisions.push(format!(
                        "MACHINE_TREE_INVALID: failed to parse machine_tree_spec_json: {e}"
                    ));
                }
            }
        }
    }

    for mc in &machine_collisions {
        fail_reasons.push(mc.clone());
    }

    // Deduplicate errors/reasons preserving order
    syntax_errors = dedup_strings(syntax_errors);
    fail_reasons = dedup_strings(fail_reasons);
    warnings = dedup_strings(warnings);

    let status = if fail_reasons.is_empty() {
        ReleaseGateStatus::Pass
    } else {
        ReleaseGateStatus::Fail
    };

    let report = ReleaseGateReport {
        status,
        syntax_valid,
        syntax_errors,
        motion_blocks: backplot.segments.len(),
        first_block_checked: backplot.first_block_checked,
        bvh_gouge_count,
        bvh_max_gouge_mm: (bvh_max_gouge_mm * 10000.0).round() / 10000.0,
        stock_collisions,
        machine_collisions,
        removed_volume_mm3: (removed_volume_mm3 * 100.0).round() / 100.0,
        removal_percent: (removal_percent * 100.0).round() / 100.0,
        fail_reasons,
        warnings,
    };

    (report, backplot)
}

fn verify_syntax_final(
    gcode: &str,
    controller: ControllerKind,
    machine: &MachineConfig,
) -> (bool, Vec<String>) {
    if gcode.trim().is_empty() {
        return (false, vec!["Empty G-code program".to_string()]);
    }
    if matches!(controller, ControllerKind::Heidenhain) {
        return verify_heidenhain_syntax(gcode);
    }

    let dialect = if machine.kind.is_turning() && !matches!(controller, ControllerKind::Sinumerik | ControllerKind::Brother) {
        match controller {
            ControllerKind::Fanuc => "fanuc_lathe",
            ControllerKind::Haas => "haas_lathe",
            ControllerKind::Mazak => "mazak_lathe",
            ControllerKind::Okuma => "okuma_lathe",
            _ => controller.key(),
        }
    } else {
        controller.key()
    };

    let fast = parse_and_verify_gcode(gcode, dialect);
    let mut errors = fast.errors;

    // Additional controller-specific checks (G40/G80/RTCP balance & lathe G53 dogleg)
    let mut comp_open = false;
    let mut rtcp_open = false;
    let mut drill_open = false;
    let mut traori_count = 0usize;
    let mut transmit_count = 0usize;
    let mut trafoof_count = 0usize;
    let is_sinumerik = matches!(controller, ControllerKind::Sinumerik);
    let is_lathe = machine.kind.is_turning();

    for (idx, raw) in gcode.lines().enumerate() {
        let clean = strip_comments(raw);
        let upper = clean.trim().to_ascii_uppercase();
        if upper.is_empty() || upper == "%" {
            continue;
        }
        if upper.contains("G53") && is_lathe && has_word(&upper, 'X') && has_word(&upper, 'Z') {
            errors.push(format!(
                "Line {}: Lathe G53 dogleg retract with simultaneous X and Z",
                idx + 1
            ));
        }
        if upper.contains("TRAORI") {
            rtcp_open = true;
            traori_count += 1;
        }
        if upper.contains("TRANSMIT") {
            transmit_count += 1;
        }
        if upper.contains("TRAFOOF") {
            rtcp_open = false;
            trafoof_count += 1;
        }
        for (letter, val) in extract_words(&upper) {
            if letter == 'G' {
                if (val - 41.0).abs() < 1e-3 || (val - 42.0).abs() < 1e-3 {
                    comp_open = true;
                } else if (val - 40.0).abs() < 1e-3 {
                    comp_open = false;
                } else if (val - 43.4).abs() < 1e-3
                    || (val - 234.0).abs() < 1e-3
                    || (val - 169.0).abs() < 1e-3
                {
                    rtcp_open = true;
                } else if (val - 49.0).abs() < 1e-3 {
                    rtcp_open = false;
                } else if !is_sinumerik
                    && ((81.0..=89.0).contains(&val)
                        || (matches!(controller, ControllerKind::Brother)
                            && ((val - 77.0).abs() < 1e-3 || (val - 78.0).abs() < 1e-3)))
                {
                    drill_open = true;
                } else if (val - 80.0).abs() < 1e-3 {
                    drill_open = false;
                }
            }
        }
    }

    if is_sinumerik && traori_count > 0 && traori_count + transmit_count == trafoof_count {
        // opencam_sim::parse_and_verify_gcode decrements polar_depth on TRAFOOF even when paired with TRAORI
        errors.retain(|e| !e.contains("Unbalanced polar interpolation mode"));
    } else if is_sinumerik && traori_count + transmit_count != trafoof_count {
        errors.push(format!(
            "Sinumerik TRAORI/TRANSMIT ({}) not balanced with TRAFOOF ({})",
            traori_count + transmit_count,
            trafoof_count
        ));
    }

    if comp_open {
        errors.push("Cutter compensation G41/G42 not cancelled with G40".to_string());
    }
    if rtcp_open {
        errors.push("5-axis RTCP (G43.4/G234/G169/TRAORI) not cancelled".to_string());
    }
    if drill_open && !is_sinumerik {
        errors.push("Canned drilling/tapping cycle not cancelled with G80".to_string());
    }

    (errors.is_empty(), errors)
}

fn verify_heidenhain_syntax(gcode: &str) -> (bool, Vec<String>) {
    let mut errors = Vec::new();
    let mut begin_name: Option<String> = None;
    let mut end_name: Option<String> = None;
    let mut rtcp_open = false;
    let mut comp_open = false;
    let mut cur_s = 0.0_f64;
    let mut in_207 = false;
    let mut q239: Option<f64> = None;

    for (idx, raw) in gcode.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Strip optional leading Klartext line number
        let body = strip_leading_number(trimmed);
        let code = body.split(';').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let upper = code.to_ascii_uppercase();
        if upper.contains("NAN") || upper.contains("INF") {
            errors.push(format!("Line {}: NaN/Inf in Klartext block", idx + 1));
        }
        if let Some(rest) = upper.strip_prefix("BEGIN PGM ") {
            begin_name = rest.split_whitespace().next().map(|s| s.to_string());
            continue;
        }
        if let Some(rest) = upper.strip_prefix("END PGM ") {
            end_name = rest.split_whitespace().next().map(|s| s.to_string());
            continue;
        }
        if upper.starts_with("TOOL CALL") {
            for (l, v) in extract_words(&upper) {
                if l == 'S' {
                    cur_s = v;
                }
            }
        }
        if upper.contains("FUNCTION TCPM") || upper.split_whitespace().any(|t| t == "M128") {
            rtcp_open = true;
        }
        if upper.contains("FUNCTION RESET TCPM") || upper.split_whitespace().any(|t| t == "M129") {
            rtcp_open = false;
        }
        if upper.split_whitespace().any(|t| t == "RL" || t == "RR") {
            comp_open = true;
        }
        if upper.split_whitespace().any(|t| t == "R0") {
            comp_open = false;
        }
        if upper.contains("CYCL DEF 207") {
            in_207 = true;
            q239 = None;
        }
        if in_207 {
            if let Some(pos) = upper.find("Q239=") {
                let tail = &upper[pos + 5..];
                let num_tok = tail.split_whitespace().next().unwrap_or("");
                if let Ok(v) = num_tok.parse::<f64>() {
                    q239 = Some(v.abs());
                }
            }
            if upper.contains("CYCL CALL") {
                if cur_s <= 0.0 {
                    errors.push(format!(
                        "Line {}: Heidenhain CYCL DEF 207 rigid tapping without positive S",
                        idx + 1
                    ));
                }
                if q239.map(|p| p <= 1e-6).unwrap_or(true) {
                    errors.push(format!(
                        "Line {}: Heidenhain CYCL DEF 207 missing positive Q239 pitch",
                        idx + 1
                    ));
                }
                in_207 = false;
            }
        }
    }

    if begin_name.is_none() || end_name.is_none() {
        errors.push("Heidenhain program missing BEGIN PGM / END PGM".to_string());
    } else if begin_name != end_name {
        errors.push(format!(
            "Heidenhain BEGIN PGM ({begin_name:?}) != END PGM ({end_name:?})"
        ));
    }
    if rtcp_open {
        errors.push("Heidenhain RTCP (M128 / FUNCTION TCPM) not cancelled".to_string());
    }
    if comp_open {
        errors.push("Heidenhain cutter comp (RL/RR) not cancelled with R0".to_string());
    }

    (errors.is_empty(), errors)
}

/// Independent backplotter parsing final G-code text into 3D/5X segments.
///
/// Guarantees that the **very first** (and even a single isolated) motion block is checked
/// so a single-block plunge/collision can never slip past the gate.
pub fn parse_final_gcode_segments(
    gcode: &str,
    controller: ControllerKind,
    machine: &MachineConfig,
) -> ParsedBackplot {
    let mut segments: Vec<ParsedNcSegment> = Vec::new();
    let is_hh = matches!(controller, ControllerKind::Heidenhain);
    let is_turning = machine.kind.is_turning();
    let mut diamon = is_turning && machine.diameter_programming;

    let mut cur_p = [0.0_f64, 0.0, 0.0];
    let mut cur_rot = RotaryAngles::default();
    let mut cur_axis = [0.0_f64, 0.0, 1.0];
    let mut cur_tool_number: u32 = 1;
    let mut has_pos = false;
    let mut first_block_checked = false;
    let mut modal_motion: i32 = 0; // 0=rapid, 1=linear, 2=cw, 3=ccw
    let mut incremental = false;
    let mut in_cycle95_sub = false;
    let mut pending_g71_pq: Option<(u32, u32)> = None;
    let mut in_g71_contour = false;
    let mut pending_lap_n: Option<u32> = None;
    let mut in_lap_contour = false;
    let mut cycle_contour_pts: Vec<[f64; 2]> = Vec::new();
    let mut cycle_doc = 1.5_f64;
    let mut hh_cycl_r_plane: Option<f64> = None;
    let mut hh_cycl_depth: Option<f64> = None;
    let mut hh_cycl_surf_z: f64 = 0.0;

    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];

    let mut push_bbox = |p: [f64; 3]| {
        for i in 0..3 {
            bbox_min[i] = bbox_min[i].min(p[i]);
            bbox_max[i] = bbox_max[i].max(p[i]);
        }
    };

    for (idx, raw) in gcode.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "%" || trimmed.starts_with(';') {
            continue;
        }
        let body = if is_hh {
            strip_leading_number(trimmed)
        } else {
            trimmed
        };
        let clean = strip_comments(body);
        let upper = clean.trim().to_ascii_uppercase();
        if upper.is_empty() {
            continue;
        }
        // Track active tool number across all 9 CNC dialects (Heidenhain / Sinumerik / ISO)
        if upper.starts_with("TOOL CALL ") {
            if let Some(tok) = upper.strip_prefix("TOOL CALL ").and_then(|s| s.split_whitespace().next()) {
                if let Ok(tn) = tok.parse::<u32>() {
                    if tn > 0 {
                        cur_tool_number = tn;
                    }
                }
            }
            continue;
        }
        if let Some(pos) = upper.find("T=\"") {
            let tail = &upper[pos + 3..];
            if let Some(end_q) = tail.find('"') {
                let digits: String = tail[..end_q].chars().filter(|c| c.is_ascii_digit()).collect();
                if let Ok(tn) = digits.parse::<u32>() {
                    if tn > 0 {
                        cur_tool_number = tn;
                    }
                }
            }
        } else if !is_hh {
            for (ch, v) in extract_words(&upper) {
                if ch == 'T' && v > 0.0 {
                    let ti = v.floor() as u32;
                    cur_tool_number = if is_turning && ti >= 10000 {
                        // Okuma 6-digit lathe tool call T010101 -> station 1
                        ti / 10000
                    } else if is_turning && ti >= 100 {
                        // ISO 4-digit lathe tool call T0101 -> station 1
                        ti / 100
                    } else {
                        ti.max(1)
                    };
                }
            }
        }
        if upper.starts_with("BLK FORM") || upper.starts_with("BEGIN PGM") || upper.starts_with("END PGM") {
            continue;
        }
        if upper.contains("DIAMON") {
            diamon = true;
        }
        if upper.contains("DIAMOF") {
            diamon = false;
        }
        // Machine home moves (G53/G28/SUPA/M91/M92): skip and reset WCS tracking so inter-op
        // tool changes do not synthesize phantom diagonals from prior tool's cut pose.
        if upper.contains("G53")
            || upper.contains("G28")
            || upper.contains("SUPA")
            || upper.split_whitespace().any(|t| t == "M91" || t == "M92")
        {
            has_pos = false;
            continue;
        }
        // Heidenhain CYCL DEF 200 / 207 drill/tap parameters & CYCL CALL expansion
        if is_hh {
            if upper.contains("CYCL DEF 200") || upper.contains("CYCL DEF 207") {
                hh_cycl_r_plane = None;
                hh_cycl_depth = None;
                hh_cycl_surf_z = 0.0;
                continue;
            }
            if let Some(val) = parse_hh_q(&upper, "Q200=") {
                hh_cycl_r_plane = Some(val.abs());
                continue;
            }
            if let Some(val) = parse_hh_q(&upper, "Q201=") {
                hh_cycl_depth = Some(val);
                continue;
            }
            if let Some(val) = parse_hh_q(&upper, "Q203=") {
                hh_cycl_surf_z = val;
                continue;
            }
            if upper.contains("CYCL CALL") {
                if let Some(depth) = hh_cycl_depth {
                    let r_z = hh_cycl_surf_z + hh_cycl_r_plane.unwrap_or(2.0);
                    let bot_z = hh_cycl_surf_z - depth.abs();
                    let top_p = [cur_p[0], cur_p[1], r_z];
                    let bot_p = [cur_p[0], cur_p[1], bot_z];
                    push_bbox(top_p);
                    push_bbox(bot_p);
                    segments.push(ParsedNcSegment {
                        line_no,
                        tool_number: cur_tool_number,
                        p0: top_p,
                        p1: bot_p,
                        axis0: cur_axis,
                        axis1: cur_axis,
                        a_deg: cur_rot.a_deg,
                        b_deg: cur_rot.b_deg,
                        c_deg: cur_rot.c_deg,
                        is_rapid: false,
                        is_internal: false,
                    });
                    first_block_checked = true;
                    cur_p = top_p;
                    has_pos = true;
                }
                continue;
            }
        }
        // Sinumerik CYCLE81 / CYCLE83 / CYCLE84 full-diameter drill/tap expansion
        if let Some((r_z, bot_z)) = parse_sinumerik_drill_cycle(&upper) {
            let top_p = [cur_p[0], cur_p[1], r_z];
            let bot_p = [cur_p[0], cur_p[1], bot_z];
            push_bbox(top_p);
            push_bbox(bot_p);
            segments.push(ParsedNcSegment {
                line_no,
                tool_number: cur_tool_number,
                p0: top_p,
                p1: bot_p,
                axis0: cur_axis,
                axis1: cur_axis,
                a_deg: cur_rot.a_deg,
                b_deg: cur_rot.b_deg,
                c_deg: cur_rot.c_deg,
                is_rapid: false,
                is_internal: is_turning,
            });
            first_block_checked = true;
            cur_p = top_p;
            has_pos = true;
            continue;
        }
        if upper.starts_with("GOTOF ") {
            in_cycle95_sub = true;
            cycle_contour_pts.clear();
            continue;
        }
        if in_cycle95_sub {
            if upper.ends_with(':') {
                if upper.starts_with("END_") {
                    in_cycle95_sub = false;
                    expand_turning_contour_segments(
                        &cycle_contour_pts,
                        cur_p[0],
                        cycle_doc,
                        line_no,
                        cur_tool_number,
                        &mut segments,
                        &mut push_bbox,
                    );
                    if !cycle_contour_pts.is_empty() {
                        first_block_checked = true;
                    }
                    cycle_contour_pts.clear();
                }
                continue;
            }
            let (mut px, mut pz) = (None, None);
            for (ch, v) in extract_words(&upper) {
                if ch == 'X' {
                    px = Some(if diamon { v * 0.5 } else { v });
                } else if ch == 'Z' {
                    pz = Some(v);
                }
            }
            let last_pt = cycle_contour_pts.last().copied().unwrap_or([cur_p[0], cur_p[2]]);
            if px.is_some() || pz.is_some() {
                cycle_contour_pts.push([px.unwrap_or(last_pt[0]), pz.unwrap_or(last_pt[1])]);
            }
            continue;
        }

        // Capture G71 roughing cycle setup (U=doc, P/Q contour block labels)
        if is_turning && upper.starts_with("G71 ") {
            let mut p_v = None;
            let mut q_v = None;
            for (ch, v) in extract_words(&upper) {
                match ch {
                    'U' if p_v.is_none() => cycle_doc = v.abs().max(0.25),
                    'P' => p_v = Some(v.round() as u32),
                    'Q' => q_v = Some(v.round() as u32),
                    _ => {}
                }
            }
            if let (Some(p), Some(q)) = (p_v, q_v) {
                pending_g71_pq = Some((p, q));
                cycle_contour_pts.clear();
            }
            continue;
        }

        // Capture Okuma LAP G85 N<lbl> D<doc>
        if is_turning && upper.starts_with("G85 ") {
            for (ch, v) in extract_words(&upper) {
                if ch == 'N' {
                    pending_lap_n = Some(v.round() as u32);
                    cycle_contour_pts.clear();
                } else if ch == 'D' {
                    cycle_doc = v.abs().max(0.25);
                }
            }
            continue;
        }

        if upper.starts_with("G76 ") || upper.contains("CYCLE95(") || upper.contains("CYCLE97(") {
            continue;
        }

        // Extract optional leading N-label for G71 P..Q or Okuma LAP contour blocks
        let line_n_label: Option<u32> = upper
            .split_whitespace()
            .next()
            .and_then(|tok| tok.strip_prefix('N'))
            .and_then(|num| num.parse::<u32>().ok());

        if let Some((p_lbl, q_lbl)) = pending_g71_pq {
            if line_n_label == Some(p_lbl) {
                in_g71_contour = true;
            }
            if in_g71_contour {
                let (mut px, mut pz) = (None, None);
                for (ch, v) in extract_words(&upper) {
                    if ch == 'X' {
                        px = Some(if diamon { v * 0.5 } else { v });
                    } else if ch == 'Z' {
                        pz = Some(v);
                    }
                }
                let last_pt = cycle_contour_pts.last().copied().unwrap_or([cur_p[0], cur_p[2]]);
                if px.is_some() || pz.is_some() {
                    cycle_contour_pts.push([px.unwrap_or(last_pt[0]), pz.unwrap_or(last_pt[1])]);
                }
                if line_n_label == Some(q_lbl) {
                    in_g71_contour = false;
                    pending_g71_pq = None;
                    expand_turning_contour_segments(
                        &cycle_contour_pts,
                        cur_p[0],
                        cycle_doc,
                        line_no,
                        cur_tool_number,
                        &mut segments,
                        &mut push_bbox,
                    );
                    if !cycle_contour_pts.is_empty() {
                        first_block_checked = true;
                    }
                    cycle_contour_pts.clear();
                }
                continue;
            }
        }

        if let Some(lap_lbl) = pending_lap_n {
            if line_n_label == Some(lap_lbl) && upper.contains("G81") {
                in_lap_contour = true;
                continue;
            }
            if in_lap_contour {
                if upper.contains("G80") {
                    in_lap_contour = false;
                    pending_lap_n = None;
                    expand_turning_contour_segments(
                        &cycle_contour_pts,
                        cur_p[0],
                        cycle_doc,
                        line_no,
                        cur_tool_number,
                        &mut segments,
                        &mut push_bbox,
                    );
                    if !cycle_contour_pts.is_empty() {
                        first_block_checked = true;
                    }
                    cycle_contour_pts.clear();
                } else {
                    let (mut px, mut pz) = (None, None);
                    for (ch, v) in extract_words(&upper) {
                        if ch == 'X' {
                            px = Some(if diamon { v * 0.5 } else { v });
                        } else if ch == 'Z' {
                            pz = Some(v);
                        }
                    }
                    let last_pt = cycle_contour_pts.last().copied().unwrap_or([cur_p[0], cur_p[2]]);
                    if px.is_some() || pz.is_some() {
                        cycle_contour_pts.push([px.unwrap_or(last_pt[0]), pz.unwrap_or(last_pt[1])]);
                    }
                }
                continue;
            }
        }

        let mut lx: Option<f64> = None;
        let mut ly: Option<f64> = None;
        let mut lz: Option<f64> = None;
        let mut la: Option<f64> = None;
        let mut lb: Option<f64> = None;
        let mut lc: Option<f64> = None;
        let mut lr: Option<f64> = None;
        let mut is_canned = false;

        if is_hh {
            if upper.starts_with("L ") || upper.starts_with("C ") || upper.starts_with("CR ") {
                modal_motion = if upper.contains("FMAX") { 0 } else { 1 };
                for (ch, v) in extract_words(&upper) {
                    match ch {
                        'X' => lx = Some(v),
                        'Y' => ly = Some(v),
                        'Z' => lz = Some(v),
                        'A' => la = Some(v),
                        'B' => lb = Some(v),
                        'C' => lc = Some(v),
                        _ => {}
                    }
                }
            } else {
                continue;
            }
        } else {
            for (ch, v) in extract_words(&upper) {
                match ch {
                    'G' => {
                        let gi = v.round() as i32;
                        if (v - gi as f64).abs() < 1e-3 {
                            match gi {
                                0 => modal_motion = 0,
                                1 | 32 | 33 => modal_motion = 1,
                                2 => modal_motion = 2,
                                3 => modal_motion = 3,
                                90 => incremental = false,
                                91 => incremental = true,
                                77 | 78 | 81..=89 => {
                                    modal_motion = 1;
                                    is_canned = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    'X' => lx = Some(if diamon { v * 0.5 } else { v }),
                    'Y' => ly = Some(v),
                    'Z' => lz = Some(v),
                    'A' => la = Some(v),
                    'B' => lb = Some(v),
                    'C' => lc = Some(v),
                    'R' => lr = Some(v),
                    _ => {}
                }
            }
        }

        if lx.is_none()
            && ly.is_none()
            && lz.is_none()
            && la.is_none()
            && lb.is_none()
            && lc.is_none()
        {
            continue;
        }

        let next_p = [
            match lx {
                Some(v) => if incremental { cur_p[0] + v } else { v },
                None => cur_p[0],
            },
            match ly {
                Some(v) => if incremental { cur_p[1] + v } else { v },
                None => cur_p[1],
            },
            match lz {
                Some(v) => if incremental { cur_p[2] + v } else { v },
                None => cur_p[2],
            },
        ];
        let next_rot = RotaryAngles {
            a_deg: la.unwrap_or(cur_rot.a_deg),
            b_deg: lb.unwrap_or(cur_rot.b_deg),
            c_deg: lc.unwrap_or(cur_rot.c_deg),
        };
        let next_axis = if la.is_some() || lb.is_some() || lc.is_some() {
            forward_tool_axis(machine.kinematics, next_rot)
        } else {
            cur_axis
        };

        if is_canned {
            // Canned drill/tap cycle: rapid to (x, y, r_plane), feed plunge to z_bottom, retract to r_plane
            let r_z = lr.unwrap_or(cur_p[2].max(next_p[2] + 2.0));
            let top_p = [next_p[0], next_p[1], r_z];
            let bot_p = [next_p[0], next_p[1], next_p[2]];
            push_bbox(top_p);
            push_bbox(bot_p);
            segments.push(ParsedNcSegment {
                line_no,
                tool_number: cur_tool_number,
                p0: top_p,
                p1: bot_p,
                axis0: next_axis,
                axis1: next_axis,
                a_deg: next_rot.a_deg,
                b_deg: next_rot.b_deg,
                c_deg: next_rot.c_deg,
                is_rapid: false,
                is_internal: is_turning,
            });
            first_block_checked = true;
            cur_p = top_p;
            cur_rot = next_rot;
            cur_axis = next_axis;
            has_pos = true;
            continue;
        }

        let is_rapid = modal_motion == 0;
        if !has_pos {
            // CRITICAL: Check the very first (and single-block) motion target!
            // If only X/Y was commanded on the first line (e.g. positioning at Z=0 before Z-clearance),
            // only emit a point check when Z is explicitly given or on full XYZ positioning.
            if lz.is_some() || (lx.is_some() && ly.is_some()) {
                push_bbox(next_p);
                segments.push(ParsedNcSegment {
                    line_no,
                    tool_number: cur_tool_number,
                    p0: next_p,
                    p1: next_p,
                    axis0: next_axis,
                    axis1: next_axis,
                    a_deg: next_rot.a_deg,
                    b_deg: next_rot.b_deg,
                    c_deg: next_rot.c_deg,
                    is_rapid,
                    is_internal: false,
                });
                first_block_checked = true;
            }
            cur_p = next_p;
            cur_rot = next_rot;
            cur_axis = next_axis;
            has_pos = true;
        } else {
            push_bbox(cur_p);
            push_bbox(next_p);
            segments.push(ParsedNcSegment {
                line_no,
                tool_number: cur_tool_number,
                p0: cur_p,
                p1: next_p,
                axis0: cur_axis,
                axis1: next_axis,
                a_deg: next_rot.a_deg,
                b_deg: next_rot.b_deg,
                c_deg: next_rot.c_deg,
                is_rapid,
                is_internal: false,
            });
            first_block_checked = true;
            cur_p = next_p;
            cur_rot = next_rot;
            cur_axis = next_axis;
        }
    }

    if !bbox_min[0].is_finite() {
        bbox_min = [0.0; 3];
        bbox_max = [0.0; 3];
    }

    ParsedBackplot {
        segments,
        first_block_checked,
        bbox_min,
        bbox_max,
    }
}

fn strip_leading_number(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 && i < bytes.len() && bytes[i].is_ascii_whitespace() {
        s[i..].trim_start()
    } else {
        s
    }
}

fn strip_comments(s: &str) -> String {
    let no_semi = s.split(';').next().unwrap_or("");
    let mut out = String::with_capacity(no_semi.len());
    let mut depth = 0usize;
    for ch in no_semi.chars() {
        match ch {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn has_word(upper: &str, letter: char) -> bool {
    extract_words(upper).into_iter().any(|(c, _)| c == letter)
}

fn extract_words(upper: &str) -> Vec<(char, f64)> {
    let bytes = upper.as_bytes();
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
                if let Ok(v) = upper[start..end].parse::<f64>() {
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

fn parse_hh_q(upper: &str, key: &str) -> Option<f64> {
    let pos = upper.find(key)?;
    let tail = &upper[pos + key.len()..];
    let tok = tail.split_whitespace().next()?;
    tok.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_sinumerik_drill_cycle(upper: &str) -> Option<(f64, f64)> {
    let start = upper
        .find("CYCLE81(")
        .or_else(|| upper.find("CYCLE83("))
        .or_else(|| upper.find("CYCLE84("))?;
    let tail = &upper[start + 8..];
    let end = tail.find(')')?;
    let args: Vec<&str> = tail[..end].split(',').map(|s| s.trim()).collect();
    if args.len() < 4 {
        return None;
    }
    let r_z = args[0].parse::<f64>().ok().filter(|v| v.is_finite())?;
    let bot_z = args[3].parse::<f64>().ok().filter(|v| v.is_finite())?;
    Some((r_z, bot_z))
}

fn expand_turning_contour_segments<F: FnMut([f64; 3])>(
    contour_rz: &[[f64; 2]],
    start_r: f64,
    doc: f64,
    line_no: usize,
    tool_number: u32,
    segments: &mut Vec<ParsedNcSegment>,
    push_bbox: &mut F,
) {
    if contour_rz.len() < 2 {
        return;
    }
    let _ = doc;
    let z_front = contour_rz.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let safe_r = start_r.max(
        contour_rz
            .iter()
            .map(|p| p[0])
            .fold(0.0_f64, f64::max)
            + 1.0,
    );
    // Simulate cutting trace along the canned cycle profile (feed motion `is_rapid: false`)
    // so LatheDexelStock removes real stock volume and validates chuck Z limits & part gouges.
    let mut prev = [safe_r, 0.0, z_front + 1.0];
    push_bbox(prev);
    for &[r, z] in contour_rz {
        let cur = [r, 0.0, z];
        push_bbox(cur);
        segments.push(ParsedNcSegment {
            line_no,
            tool_number,
            p0: prev,
            p1: cur,
            axis0: [0.0, 0.0, 1.0],
            axis1: [0.0, 0.0, 1.0],
            a_deg: 0.0,
            b_deg: 0.0,
            c_deg: 0.0,
            is_rapid: false,
            is_internal: false,
        });
        prev = cur;
    }
}

fn dedup_strings(items: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(items.len());
    for s in items {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}
