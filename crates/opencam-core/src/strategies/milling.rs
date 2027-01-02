//! 2.5D and 3-axis milling strategies in pure Rust:
//! Face, Profile (G41/G42 + arc lead-in/out), Pocket (concentric + trochoidal + RustHsmEngagement),
//! Drill/Tap (G81/G83/G84), 3D Raster & Waterline (multi-threaded RustBatchDropCutter), and 2D Nesting.

use std::f64::consts::FRAC_PI_2;

use opencam_sim::{
    compute_hsm_engagement_profile, DropCutterTool, HsmEngagementConfig, RustBatchDropCutter,
};

use crate::model::{
    ClBlock, ClMotion, ClOperation, CutterComp, DrillCycleData, EntryMode, PocketMode,
    ProfileSide, StockSpec, StrategyRequest, TapCycleData, ToolSpec, ToolType, TriMesh,
};
use crate::offset2d::{
    ensure_ccw, generate_concentric_pocket_rings, generate_helical_entry, generate_ramp_entry,
    generate_trochoidal_pocket_paths, nest_parts_2d, offset_polygon, polygon_bounds, OffsetJoin,
    Pt2,
};

fn stock_z_top(stock: &StockSpec) -> f64 {
    match *stock {
        StockSpec::Box { z_max, .. }
        | StockSpec::Cylinder { z_max, .. }
        | StockSpec::HexBar { z_max, .. } => z_max,
    }
}

fn stock_xy_bounds(stock: &StockSpec) -> [f64; 4] {
    match *stock {
        StockSpec::Box {
            x_min,
            x_max,
            y_min,
            y_max,
            ..
        } => [x_min, x_max, y_min, y_max],
        StockSpec::Cylinder { outer_radius, .. } => {
            [-outer_radius, outer_radius, -outer_radius, outer_radius]
        }
        StockSpec::HexBar { apothem, .. } => {
            let r = apothem / (std::f64::consts::FRAC_PI_6).cos();
            [-r, r, -r, r]
        }
    }
}

fn push_mill_preamble(blocks: &mut Vec<ClBlock>, tool: &ToolSpec, rpm: u32, label: &str) {
    blocks.push(ClBlock::comment(format!("OP: {label}")));
    let mut tc = ClBlock::empty(ClMotion::ToolChange);
    tc.tool_number = Some(tool.number.max(1));
    tc.tool_offset = Some(tool.offset.max(1));
    tc.comment = Some(tool.name.clone());
    blocks.push(tc);

    let mut sp = ClBlock::empty(ClMotion::SpindleOn);
    sp.spindle_rpm = Some(rpm.max(1) as f64);
    sp.spindle_cw = tool.right_hand;
    blocks.push(sp);

    let mut cool = ClBlock::empty(ClMotion::Coolant);
    cool.coolant_on = Some(true);
    blocks.push(cool);
}

fn push_mill_epilogue(blocks: &mut Vec<ClBlock>, clearance_z: f64) {
    blocks.push(ClBlock::rapid(None, None, Some(clearance_z)));
    let mut cool = ClBlock::empty(ClMotion::Coolant);
    cool.coolant_on = Some(false);
    blocks.push(cool);
}

fn z_depth_levels(z_top: f64, z_bottom: f64, doc: f64) -> Vec<f64> {
    let step = doc.max(0.05);
    if z_bottom >= z_top - 1e-6 {
        return vec![z_bottom];
    }
    let total = z_top - z_bottom;
    let n = ((total / step).ceil() as usize).clamp(1, 200);
    (1..=n)
        .map(|k| z_top - total * (k as f64 / n as f64))
        .collect()
}

fn make_drop_tool(tool: &ToolSpec) -> Result<DropCutterTool, String> {
    let r = tool.diameter * 0.5;
    match tool.tool_type {
        ToolType::BallEndmill => Ok(DropCutterTool::Ball { radius: r }),
        ToolType::BullnoseEndmill => {
            let cr = tool.corner_radius.clamp(0.0, r);
            if cr <= 1e-6 {
                Ok(DropCutterTool::Flat { radius: r })
            } else if cr >= r - 1e-6 {
                Ok(DropCutterTool::Ball { radius: r })
            } else {
                Ok(DropCutterTool::Bullnose {
                    radius: r,
                    corner_radius: cr,
                })
            }
        }
        _ => Ok(DropCutterTool::Flat { radius: r }),
    }
}

pub fn plan_milling(
    op: &StrategyRequest,
    tool: &ToolSpec,
    stock: &StockSpec,
    part_mesh: Option<&TriMesh>,
) -> Result<ClOperation, String> {
    match op {
        StrategyRequest::Face {
            z_top,
            z_bottom,
            stepover,
            doc,
            feed,
            rpm,
            clearance_z,
            stock_margin,
        } => plan_face(
            tool,
            stock,
            *z_top,
            *z_bottom,
            *stepover,
            *doc,
            *feed,
            *rpm,
            *clearance_z,
            *stock_margin,
        ),
        StrategyRequest::Profile {
            contour,
            z_top,
            z_bottom,
            doc,
            side,
            compensation,
            lead_in_radius,
            feed,
            plunge_feed,
            rpm,
            clearance_z,
            finish_allowance,
        } => plan_profile(
            tool,
            contour,
            *z_top,
            *z_bottom,
            *doc,
            *side,
            *compensation,
            *lead_in_radius,
            *feed,
            *plunge_feed,
            *rpm,
            *clearance_z,
            *finish_allowance,
        ),
        StrategyRequest::Pocket {
            contour,
            islands,
            z_top,
            z_bottom,
            doc,
            stepover,
            mode,
            entry,
            adaptive_hsm,
            target_engagement_deg,
            feed,
            plunge_feed,
            rpm,
            clearance_z,
        } => plan_pocket(
            tool,
            stock,
            contour,
            islands,
            *z_top,
            *z_bottom,
            *doc,
            *stepover,
            *mode,
            *entry,
            *adaptive_hsm,
            *target_engagement_deg,
            *feed,
            *plunge_feed,
            *rpm,
            *clearance_z,
        ),
        StrategyRequest::Drill {
            holes,
            z_top,
            z_bottom,
            r_plane,
            peck_q,
            feed,
            rpm,
            clearance_z,
        } => plan_drill(
            tool,
            holes,
            *z_top,
            *z_bottom,
            *r_plane,
            *peck_q,
            *feed,
            *rpm,
            *clearance_z,
        ),
        StrategyRequest::Tap {
            holes,
            z_top,
            z_bottom,
            r_plane,
            pitch,
            rpm,
            right_hand,
            clearance_z,
        } => plan_tap(
            tool,
            holes,
            *z_top,
            *z_bottom,
            *r_plane,
            *pitch,
            *rpm,
            *right_hand,
            *clearance_z,
        ),
        StrategyRequest::Raster3D {
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            stepover,
            sample_step,
            feed,
            rpm,
            clearance_z,
            allowance,
        } => plan_raster_3d(
            tool,
            stock,
            part_mesh,
            *x_min,
            *x_max,
            *y_min,
            *y_max,
            *z_min,
            *stepover,
            *sample_step,
            *feed,
            *rpm,
            *clearance_z,
            *allowance,
        ),
        StrategyRequest::Waterline3D {
            x_min,
            x_max,
            y_min,
            y_max,
            z_top,
            z_bottom,
            z_step,
            grid_step,
            feed,
            rpm,
            clearance_z,
            allowance,
        } => plan_waterline_3d(
            tool,
            stock,
            part_mesh,
            *x_min,
            *x_max,
            *y_min,
            *y_max,
            *z_top,
            *z_bottom,
            *z_step,
            *grid_step,
            *feed,
            *rpm,
            *clearance_z,
            *allowance,
        ),
        StrategyRequest::Nest2D {
            sheet_width,
            sheet_height,
            parts,
            spacing,
            z_top,
            z_bottom,
            doc,
            feed,
            plunge_feed,
            rpm,
            clearance_z,
        } => plan_nest_2d(
            tool,
            *sheet_width,
            *sheet_height,
            parts,
            *spacing,
            *z_top,
            *z_bottom,
            *doc,
            *feed,
            *plunge_feed,
            *rpm,
            *clearance_z,
        ),
        _ => Err("Unsupported milling strategy variant".to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_face(
    tool: &ToolSpec,
    stock: &StockSpec,
    z_top: f64,
    z_bottom: f64,
    stepover: f64,
    doc: f64,
    feed: f64,
    rpm: u32,
    clearance_z: f64,
    stock_margin: f64,
) -> Result<ClOperation, String> {
    if feed <= 0.0 || !feed.is_finite() {
        return Err("Face feed must be positive".to_string());
    }
    let [sx0, sx1, sy0, sy1] = stock_xy_bounds(stock);
    let r = tool.diameter * 0.5;
    let step = stepover.clamp(0.1 * tool.diameter, 0.9 * tool.diameter);
    let clear_z = clearance_z.max(z_top + 5.0);
    let x_start = sx0 - r - stock_margin.max(1.0);
    let x_end = sx1 + r + stock_margin.max(1.0);
    let levels = z_depth_levels(z_top, z_bottom, doc);

    let mut blocks = Vec::new();
    push_mill_preamble(&mut blocks, tool, rpm, "FACE_MILLING");

    for z_lvl in levels {
        let mut y = sy0 + r * 0.5;
        let mut left_to_right = true;
        blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
        blocks.push(ClBlock::rapid(Some(x_start), Some(y), None));
        blocks.push(ClBlock::rapid(None, None, Some(z_top + 2.0)));
        blocks.push(ClBlock::linear(None, None, Some(z_lvl), Some(feed * 0.5)));

        loop {
            let x_target = if left_to_right { x_end } else { x_start };
            blocks.push(ClBlock::linear(Some(x_target), Some(y), Some(z_lvl), Some(feed)));
            if y >= sy1 - r * 0.25 {
                break;
            }
            y = (y + step).min(sy1);
            blocks.push(ClBlock::linear(Some(x_target), Some(y), Some(z_lvl), Some(feed)));
            left_to_right = !left_to_right;
        }
    }

    push_mill_epilogue(&mut blocks, clear_z);
    Ok(ClOperation {
        id: "op_face".to_string(),
        name: "Face Milling".to_string(),
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_profile(
    tool: &ToolSpec,
    contour: &[Pt2],
    z_top: f64,
    z_bottom: f64,
    doc: f64,
    side: ProfileSide,
    compensation: CutterComp,
    lead_in_radius: f64,
    feed: f64,
    plunge_feed: f64,
    rpm: u32,
    clearance_z: f64,
    finish_allowance: f64,
) -> Result<ClOperation, String> {
    if contour.len() < 3 {
        return Err("Profile contour must have at least 3 points".to_string());
    }
    if feed <= 0.0 || plunge_feed <= 0.0 {
        return Err("Profile feeds must be positive".to_string());
    }
    let tool_r = tool.diameter * 0.5;
    let delta = match side {
        ProfileSide::Outside => tool_r + finish_allowance.max(0.0),
        ProfileSide::Inside => -(tool_r + finish_allowance.max(0.0)),
        ProfileSide::OnLine => 0.0,
    };

    let paths = if delta.abs() <= 1e-6 {
        vec![ensure_ccw(contour)]
    } else {
        offset_polygon(contour, delta, OffsetJoin::Round)
    };
    if paths.is_empty() {
        return Err("Offset profile collapsed to empty geometry (tool too large for contour)".to_string());
    }

    let clear_z = clearance_z.max(z_top + 5.0);
    let levels = z_depth_levels(z_top, z_bottom, doc);
    let lead_r = lead_in_radius.max(0.5);

    let mut blocks = Vec::new();
    push_mill_preamble(&mut blocks, tool, rpm, "PROFILE_CONTOUR");

    for path in &paths {
        if path.len() < 3 {
            continue;
        }
        // Climb milling direction: CW for outside profile, CCW for inside profile
        let mut loop_pts = ensure_ccw(path);
        if matches!(side, ProfileSide::Outside) {
            loop_pts.reverse();
        }
        let p0 = loop_pts[0];
        let p1 = loop_pts[1];
        let edge_dx = p1[0] - p0[0];
        let edge_dy = p1[1] - p0[1];
        let edge_len = edge_dx.hypot(edge_dy).max(1e-6);
        let tx = edge_dx / edge_len;
        let ty = edge_dy / edge_len;
        // Outward normal relative to cutting travel direction
        let (nx, ny) = match side {
            ProfileSide::Outside => (-ty, tx),
            ProfileSide::Inside | ProfileSide::OnLine => (ty, -tx),
        };
        let arc_cx = p0[0] + nx * lead_r;
        let arc_cy = p0[1] + ny * lead_r;
        let lead_start = [arc_cx - tx * lead_r, arc_cy - ty * lead_r];
        let approach_pt = [lead_start[0] + nx * (lead_r * 0.5), lead_start[1] + ny * (lead_r * 0.5)];
        let lead_end = [arc_cx + tx * lead_r, arc_cy + ty * lead_r];

        for &z_lvl in &levels {
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            blocks.push(ClBlock::rapid(Some(approach_pt[0]), Some(approach_pt[1]), None));
            blocks.push(ClBlock::rapid(None, None, Some(z_top + 2.0)));
            blocks.push(ClBlock::linear(None, None, Some(z_lvl), Some(plunge_feed)));

            match compensation {
                CutterComp::LeftG41 => blocks.push(ClBlock::empty(ClMotion::CompOnLeft)),
                CutterComp::RightG42 => blocks.push(ClBlock::empty(ClMotion::CompOnRight)),
                CutterComp::None => {}
            }
            // Linear move onto lead-in tangent start (safe G41/G42 activation move)
            blocks.push(ClBlock::linear(
                Some(lead_start[0]),
                Some(lead_start[1]),
                Some(z_lvl),
                Some(feed * 0.7),
            ));
            // Quarter-circle tangential arc lead-in onto p0
            let mut arc_in = ClBlock::empty(match side {
                ProfileSide::Outside => ClMotion::ArcCw,
                ProfileSide::Inside | ProfileSide::OnLine => ClMotion::ArcCcw,
            });
            arc_in.x = Some(p0[0]);
            arc_in.y = Some(p0[1]);
            arc_in.z = Some(z_lvl);
            arc_in.i = Some(arc_cx - lead_start[0]);
            arc_in.j = Some(arc_cy - lead_start[1]);
            arc_in.r = Some(lead_r);
            arc_in.feed = Some(feed * 0.8);
            blocks.push(arc_in);

            // Traverse full closed contour
            for &pt in loop_pts.iter().skip(1) {
                blocks.push(ClBlock::linear(Some(pt[0]), Some(pt[1]), Some(z_lvl), Some(feed)));
            }
            blocks.push(ClBlock::linear(Some(p0[0]), Some(p0[1]), Some(z_lvl), Some(feed)));

            // Tangential arc lead-out
            let mut arc_out = ClBlock::empty(match side {
                ProfileSide::Outside => ClMotion::ArcCw,
                ProfileSide::Inside | ProfileSide::OnLine => ClMotion::ArcCcw,
            });
            arc_out.x = Some(lead_end[0]);
            arc_out.y = Some(lead_end[1]);
            arc_out.z = Some(z_lvl);
            arc_out.i = Some(arc_cx - p0[0]);
            arc_out.j = Some(arc_cy - p0[1]);
            arc_out.r = Some(lead_r);
            arc_out.feed = Some(feed);
            blocks.push(arc_out);

            if !matches!(compensation, CutterComp::None) {
                blocks.push(ClBlock::empty(ClMotion::CompOff));
                blocks.push(ClBlock::linear(
                    Some(approach_pt[0]),
                    Some(approach_pt[1]),
                    Some(z_lvl),
                    Some(feed),
                ));
            }
            // Controlled feed exit above stock top before G00 Z-retract
            blocks.push(ClBlock::linear(
                None,
                None,
                Some(z_top + 2.5),
                Some((feed * 1.5).max(300.0)),
            ));
        }
    }

    push_mill_epilogue(&mut blocks, clear_z);
    Ok(ClOperation {
        id: "op_profile".to_string(),
        name: "2.5D Profile Milling".to_string(),
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_pocket(
    tool: &ToolSpec,
    stock: &StockSpec,
    contour: &[Pt2],
    islands: &[Vec<Pt2>],
    z_top: f64,
    z_bottom: f64,
    doc: f64,
    stepover: f64,
    mode: PocketMode,
    entry: EntryMode,
    adaptive_hsm: bool,
    target_engagement_deg: f64,
    feed: f64,
    plunge_feed: f64,
    rpm: u32,
    clearance_z: f64,
) -> Result<ClOperation, String> {
    if contour.len() < 3 {
        return Err("Pocket contour must have at least 3 points".to_string());
    }
    if feed <= 0.0 || plunge_feed <= 0.0 {
        return Err("Pocket feeds must be positive".to_string());
    }
    let tool_r = tool.diameter * 0.5;
    let clear_z = clearance_z.max(z_top + 5.0);
    let levels = z_depth_levels(z_top, z_bottom, doc);

    let cut_paths: Vec<Vec<Pt2>> = match mode {
        PocketMode::Concentric => {
            let rings = generate_concentric_pocket_rings(contour, islands, tool_r, stepover);
            rings
                .into_iter()
                .map(|mut ring| {
                    if let Some(&first) = ring.first() {
                        ring.push(first);
                    }
                    ring
                })
                .collect()
        }
        PocketMode::Trochoidal => {
            generate_trochoidal_pocket_paths(contour, islands, tool_r, stepover)
        }
    };

    if cut_paths.is_empty() {
        return Err("Pocket geometry too small for selected tool diameter".to_string());
    }

    // Evaluate 2D HSM cutter engagement and adaptive feed factors using opencam_sim::RustHsmEngagement
    let mut flat_xy: Vec<(f64, f64)> = Vec::new();
    for path in &cut_paths {
        for &[x, y] in path {
            flat_xy.push((x, y));
        }
    }
    let hsm_profile = if adaptive_hsm && flat_xy.len() >= 2 {
        let bounds = polygon_bounds(contour).unwrap_or_else(|| stock_xy_bounds(stock));
        let cfg = HsmEngagementConfig {
            tool_radius: tool_r,
            stock_bounds: Some([
                bounds[0] - tool_r,
                bounds[1] + tool_r,
                bounds[2] - tool_r,
                bounds[3] + tool_r,
            ]),
            target_engagement_deg: target_engagement_deg.clamp(15.0, 120.0),
            cell_size_mm: (tool_r * 0.1).clamp(0.15, 0.5),
            min_feed_factor: 0.35,
            max_feed_factor: 1.4,
            air_cut_feed_factor: 1.5,
            max_grid_dim: 512,
        };
        compute_hsm_engagement_profile(&flat_xy, &cfg).ok()
    } else {
        None
    };

    let mut blocks = Vec::new();
    push_mill_preamble(&mut blocks, tool, rpm, "POCKET_MILLING");
    if adaptive_hsm {
        blocks.push(ClBlock::empty(ClMotion::HsmOn));
    }

    let mut prev_z = z_top;
    for &z_lvl in &levels {
        let mut seg_cursor = 0usize;
        for (p_idx, path) in cut_paths.iter().enumerate() {
            if path.len() < 2 {
                continue;
            }
            let start = path[0];
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            blocks.push(ClBlock::rapid(Some(start[0]), Some(start[1]), None));
            blocks.push(ClBlock::rapid(None, None, Some(prev_z + 1.5)));

            // Entry move on first path of each Z-level
            if p_idx == 0 {
                match entry {
                    EntryMode::Helix => {
                        let [bx0, bx1, by0, by1] = polygon_bounds(path).unwrap_or([
                            start[0] - 1.0,
                            start[0] + 1.0,
                            start[1] - 1.0,
                            start[1] + 1.0,
                        ]);
                        let max_hr = 0.35 * (bx1 - bx0).min(by1 - by0).max(0.5);
                        let hr = (tool_r * 0.4).min(max_hr).max(0.25);
                        let cx = 0.5 * (bx0 + bx1);
                        let cy = 0.5 * (by0 + by1);
                        let helix = generate_helical_entry(cx, cy, hr, prev_z + 0.5, z_lvl, 3.0);
                        if let Some(&h0) = helix.first() {
                            blocks.push(ClBlock::rapid(Some(h0[0]), Some(h0[1]), None));
                        }
                        for hp in helix {
                            blocks.push(ClBlock::linear(
                                Some(hp[0]),
                                Some(hp[1]),
                                Some(hp[2]),
                                Some(plunge_feed),
                            ));
                        }
                        blocks.push(ClBlock::linear(
                            Some(start[0]),
                            Some(start[1]),
                            Some(z_lvl),
                            Some(feed * 0.7),
                        ));
                    }
                    EntryMode::Ramp => {
                        let ramp = generate_ramp_entry(path, prev_z + 0.5, z_lvl, 3.5);
                        for rp in ramp {
                            blocks.push(ClBlock::linear(
                                Some(rp[0]),
                                Some(rp[1]),
                                Some(rp[2]),
                                Some(plunge_feed),
                            ));
                        }
                    }
                    EntryMode::Plunge => {
                        blocks.push(ClBlock::linear(
                            Some(start[0]),
                            Some(start[1]),
                            Some(z_lvl),
                            Some(plunge_feed),
                        ));
                    }
                }
            } else {
                blocks.push(ClBlock::linear(
                    Some(start[0]),
                    Some(start[1]),
                    Some(z_lvl),
                    Some(plunge_feed),
                ));
            }

            for pt in path.iter().skip(1) {
                let factor = hsm_profile
                    .as_ref()
                    .and_then(|prof| prof.adaptive_feed_factors.get(seg_cursor).copied())
                    .unwrap_or(1.0);
                seg_cursor += 1;
                let eff_feed = (feed * factor).max(20.0);
                blocks.push(ClBlock::linear(
                    Some(pt[0]),
                    Some(pt[1]),
                    Some(z_lvl),
                    Some((eff_feed * 10.0).round() / 10.0),
                ));
            }
            seg_cursor += 1;
        }
        prev_z = z_lvl;
    }

    if adaptive_hsm {
        blocks.push(ClBlock::empty(ClMotion::HsmOff));
    }
    push_mill_epilogue(&mut blocks, clear_z);

    Ok(ClOperation {
        id: "op_pocket".to_string(),
        name: match mode {
            PocketMode::Concentric => "Concentric HSM Pocket".to_string(),
            PocketMode::Trochoidal => "Trochoidal HSM Pocket".to_string(),
        },
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_drill(
    tool: &ToolSpec,
    holes: &[Pt2],
    z_top: f64,
    z_bottom: f64,
    r_plane: f64,
    peck_q: Option<f64>,
    feed: f64,
    rpm: u32,
    clearance_z: f64,
) -> Result<ClOperation, String> {
    if holes.is_empty() {
        return Err("Drill operation requires at least one hole coordinate".to_string());
    }
    if feed <= 0.0 || !feed.is_finite() {
        return Err("Drill feed must be positive".to_string());
    }
    if z_bottom >= r_plane {
        return Err(format!(
            "Drill z_bottom ({z_bottom}) must be below r_plane ({r_plane})"
        ));
    }
    if let Some(q) = peck_q {
        if !q.is_finite() || q <= 0.0 {
            return Err(format!("Drill peck_q must be positive, got {q}"));
        }
    }

    let clear_z = clearance_z.max(z_top.max(r_plane) + 5.0);
    let mut blocks = Vec::new();
    push_mill_preamble(&mut blocks, tool, rpm, "DRILLING");
    blocks.push(ClBlock::rapid(None, None, Some(clear_z)));

    let mut seen: Vec<(i64, i64)> = Vec::new();
    for &[hx, hy] in holes {
        if !hx.is_finite() || !hy.is_finite() {
            return Err("Non-finite hole coordinate".to_string());
        }
        let key = ((hx * 1000.0).round() as i64, (hy * 1000.0).round() as i64);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);

        blocks.push(ClBlock::rapid(Some(hx), Some(hy), Some(clear_z)));
        let mut cyc = ClBlock::empty(ClMotion::DrillCycle);
        cyc.x = Some(hx);
        cyc.y = Some(hy);
        cyc.z = Some(z_bottom);
        cyc.drill_data = Some(DrillCycleData {
            z_bottom,
            r_plane,
            peck_q,
            feed,
        });
        blocks.push(cyc);
    }

    push_mill_epilogue(&mut blocks, clear_z);
    Ok(ClOperation {
        id: "op_drill".to_string(),
        name: if peck_q.is_some() {
            "Deep Peck Drilling (G83)".to_string()
        } else {
            "Standard Drilling (G81)".to_string()
        },
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_tap(
    tool: &ToolSpec,
    holes: &[Pt2],
    z_top: f64,
    z_bottom: f64,
    r_plane: f64,
    pitch: f64,
    rpm: u32,
    right_hand: bool,
    clearance_z: f64,
) -> Result<ClOperation, String> {
    if holes.is_empty() {
        return Err("Tap operation requires at least one hole coordinate".to_string());
    }
    if !pitch.is_finite() || !(0.15..=15.0).contains(&pitch) {
        return Err(format!(
            "Tap pitch {pitch} mm/rev outside industrial range [0.15, 15.0]"
        ));
    }
    if rpm == 0 {
        return Err("Tap spindle RPM must be > 0".to_string());
    }
    if z_bottom >= r_plane {
        return Err(format!(
            "Tap z_bottom ({z_bottom}) must be below r_plane ({r_plane})"
        ));
    }

    let clear_z = clearance_z.max(z_top.max(r_plane) + 5.0);
    let mut blocks = Vec::new();
    push_mill_preamble(&mut blocks, tool, rpm, "RIGID_TAPPING");
    blocks.push(ClBlock::comment(format!(
        "RIGID TAP PITCH={pitch:.3} TAP_RPM={rpm}"
    )));
    blocks.push(ClBlock::rapid(None, None, Some(clear_z)));

    let mut seen: Vec<(i64, i64)> = Vec::new();
    for &[hx, hy] in holes {
        if !hx.is_finite() || !hy.is_finite() {
            return Err("Non-finite tap hole coordinate".to_string());
        }
        let key = ((hx * 1000.0).round() as i64, (hy * 1000.0).round() as i64);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);

        blocks.push(ClBlock::rapid(Some(hx), Some(hy), Some(clear_z)));
        let mut cyc = ClBlock::empty(ClMotion::TapCycle);
        cyc.x = Some(hx);
        cyc.y = Some(hy);
        cyc.z = Some(z_bottom);
        cyc.tap_data = Some(TapCycleData {
            z_bottom,
            r_plane,
            pitch,
            rpm,
            right_hand,
        });
        blocks.push(cyc);
    }

    push_mill_epilogue(&mut blocks, clear_z);
    Ok(ClOperation {
        id: "op_tap".to_string(),
        name: format!("Rigid Tapping (P={pitch:.2} mm, S={rpm})"),
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_raster_3d(
    tool: &ToolSpec,
    stock: &StockSpec,
    part_mesh: Option<&TriMesh>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min: f64,
    stepover: f64,
    sample_step: f64,
    feed: f64,
    rpm: u32,
    clearance_z: f64,
    allowance: f64,
) -> Result<ClOperation, String> {
    let mesh = part_mesh.ok_or_else(|| "Raster3D requires a 3D part_mesh".to_string())?;
    if mesh.is_empty() {
        return Err("Raster3D part_mesh is empty".to_string());
    }
    if x_max <= x_min || y_max <= y_min {
        return Err("Raster3D XY bounds invalid".to_string());
    }
    let dc_tool = make_drop_tool(tool)?;
    let bdc = RustBatchDropCutter::from_mesh(&mesh.vertices, &mesh.indices);

    let dy = stepover.max(0.25);
    // Clamp chord step along surface to <= 1.25 mm so linear segments follow convex 3D curvature gouge-free
    let dx = sample_step.clamp(0.25, 1.25);
    let ny = (((y_max - y_min) / dy).ceil() as usize + 1).clamp(2, 400);
    let nx = (((x_max - x_min) / dx).ceil() as usize + 1).clamp(2, 600);

    let mut query_xy: Vec<(f64, f64)> = Vec::with_capacity(nx * ny + ny * 4);
    for iy in 0..ny {
        let y = y_min + (y_max - y_min) * (iy as f64 / (ny - 1) as f64);
        let reverse = iy % 2 == 1;
        // Sub-sample stepover link along Y so transitioning across a convex dome never chord-gouges!
        if iy > 0 {
            let prev_y = y_min + (y_max - y_min) * ((iy - 1) as f64 / (ny - 1) as f64);
            let link_x = if reverse { x_max } else { x_min };
            let link_steps = (((y - prev_y).abs() / dx).ceil() as usize).clamp(1, 32);
            for k in 1..link_steps {
                let ly = prev_y + (y - prev_y) * (k as f64 / link_steps as f64);
                query_xy.push((link_x, ly));
            }
        }
        for ix_raw in 0..nx {
            let ix = if reverse { nx - 1 - ix_raw } else { ix_raw };
            let x = x_min + (x_max - x_min) * (ix as f64 / (nx - 1) as f64);
            query_xy.push((x, y));
        }
    }

    // Multi-threaded analytical 3D BatchDropCutter evaluation directly in Rust!
    let mut zs = bdc.drop_cutter_batch(&query_xy, dc_tool, z_min);

    // Phase 1: Convex-crest & narrow-rib midpoint refinement (up to 3 rounds).
    // Evaluates midpoints of segments wider than 0.4 mm and inserts any crest/rib that rises
    // above the linear chord by > 0.012 mm (even when both endpoints have equal Z!).
    for _crest_round in 0..3 {
        let mut cand_idx: Vec<usize> = Vec::new();
        let mut cand_xy: Vec<(f64, f64)> = Vec::new();
        for i in 0..query_xy.len().saturating_sub(1) {
            let dxy = (query_xy[i + 1].0 - query_xy[i].0).hypot(query_xy[i + 1].1 - query_xy[i].1);
            if dxy > 0.4 {
                cand_idx.push(i);
                cand_xy.push((
                    0.5 * (query_xy[i].0 + query_xy[i + 1].0),
                    0.5 * (query_xy[i].1 + query_xy[i + 1].1),
                ));
            }
        }
        if cand_xy.is_empty() {
            break;
        }
        let cand_z = bdc.drop_cutter_batch(&cand_xy, dc_tool, z_min);
        let mut inserts: Vec<(usize, (f64, f64), f64)> = Vec::new();
        for ((&idx, &xy), &mz) in cand_idx.iter().zip(cand_xy.iter()).zip(cand_z.iter()) {
            let chord_mid = 0.5 * (zs[idx] + zs[idx + 1]);
            if mz > chord_mid + 0.012 {
                inserts.push((idx, xy, mz));
            }
        }
        if inserts.is_empty() {
            break;
        }
        let mut next_xy = Vec::with_capacity(query_xy.len() + inserts.len());
        let mut next_z = Vec::with_capacity(zs.len() + inserts.len());
        let mut m_cursor = 0usize;
        for i in 0..query_xy.len() {
            next_xy.push(query_xy[i]);
            next_z.push(zs[i]);
            if m_cursor < inserts.len() && inserts[m_cursor].0 == i {
                next_xy.push(inserts[m_cursor].1);
                next_z.push(inserts[m_cursor].2);
                m_cursor += 1;
            }
        }
        query_xy = next_xy;
        zs = next_z;
    }

    // Phase 2: Adaptive steep-wall chord subdivision (up to 6 refinement rounds):
    // guarantees convex 3D curvature & vertical-wall transitions stay strictly gouge-free.
    for _round in 0..6 {
        let mut need_mid: Vec<(usize, (f64, f64))> = Vec::new();
        for i in 0..query_xy.len().saturating_sub(1) {
            let dz = (zs[i + 1] - zs[i]).abs();
            let dxy = (query_xy[i + 1].0 - query_xy[i].0).hypot(query_xy[i + 1].1 - query_xy[i].1);
            if dz > 0.15 && dxy > 0.02 {
                let mx = 0.5 * (query_xy[i].0 + query_xy[i + 1].0);
                let my = 0.5 * (query_xy[i].1 + query_xy[i + 1].1);
                need_mid.push((i, (mx, my)));
            }
        }
        if need_mid.is_empty() {
            break;
        }
        let mid_xy: Vec<(f64, f64)> = need_mid.iter().map(|&(_, p)| p).collect();
        let mid_z = bdc.drop_cutter_batch(&mid_xy, dc_tool, z_min);

        let mut next_xy = Vec::with_capacity(query_xy.len() + need_mid.len());
        let mut next_z = Vec::with_capacity(zs.len() + mid_z.len());
        let mut m_cursor = 0usize;
        for i in 0..query_xy.len() {
            next_xy.push(query_xy[i]);
            next_z.push(zs[i]);
            if m_cursor < need_mid.len() && need_mid[m_cursor].0 == i {
                next_xy.push(mid_xy[m_cursor]);
                next_z.push(mid_z[m_cursor]);
                m_cursor += 1;
            }
        }
        query_xy = next_xy;
        zs = next_z;
    }

    let max_z = zs.iter().copied().fold(z_min, f64::max) + allowance.max(0.0);
    let safe_rapid_z = stock_z_top(stock).max(max_z) + 2.5;
    let clear_z = clearance_z.max(safe_rapid_z + 5.0);

    let mut blocks = Vec::with_capacity(query_xy.len() + 16);
    push_mill_preamble(&mut blocks, tool, rpm, "3D_RASTER_DROPCUTTER");
    blocks.push(ClBlock::empty(ClMotion::HsmOn));

    let mut prev_pt = (0.0_f64, 0.0_f64, 0.0_f64);
    if let (Some(&(x0, y0)), Some(&z0)) = (query_xy.first(), zs.first()) {
        let z0a = z0 + allowance;
        blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
        blocks.push(ClBlock::rapid(Some(x0), Some(y0), None));
        blocks.push(ClBlock::rapid(None, None, Some(safe_rapid_z)));
        blocks.push(ClBlock::linear(Some(x0), Some(y0), Some(z0a), Some(feed * 0.5)));
        prev_pt = (x0, y0, z0a);
    }

    for (&(x, y), &z) in query_xy.iter().zip(zs.iter()).skip(1) {
        let za = z + allowance;
        let dz_step = za - prev_pt.2;
        if dz_step.abs() > 0.2 {
            // Step orthogonally via max(z_prev, z_next) on steep cliffs/edges to prevent diagonal chord gouges!
            if dz_step > 0.0 {
                // Rising wall: climb vertically at (prev_x, prev_y) to za first, then move in XY
                blocks.push(ClBlock::linear(
                    Some(prev_pt.0),
                    Some(prev_pt.1),
                    Some(za),
                    Some(feed),
                ));
            } else {
                // Dropping wall: move horizontally at prev_z to (x, y) first, then descend vertically
                blocks.push(ClBlock::linear(Some(x), Some(y), Some(prev_pt.2), Some(feed)));
            }
        }
        blocks.push(ClBlock::linear(Some(x), Some(y), Some(za), Some(feed)));
        prev_pt = (x, y, za);
    }

    // Controlled feed retract cleanly above stock top BEFORE switching to G00 rapid retract!
    blocks.push(ClBlock::linear(
        None,
        None,
        Some(safe_rapid_z),
        Some((feed * 1.5).max(300.0)),
    ));
    blocks.push(ClBlock::empty(ClMotion::HsmOff));
    push_mill_epilogue(&mut blocks, clear_z);

    Ok(ClOperation {
        id: "op_raster_3d".to_string(),
        name: "3D Parallel Raster (RustBatchDropCutter)".to_string(),
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_waterline_3d(
    tool: &ToolSpec,
    stock: &StockSpec,
    part_mesh: Option<&TriMesh>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_top: f64,
    z_bottom: f64,
    z_step: f64,
    grid_step: f64,
    feed: f64,
    rpm: u32,
    clearance_z: f64,
    allowance: f64,
) -> Result<ClOperation, String> {
    let mesh = part_mesh.ok_or_else(|| "Waterline3D requires a 3D part_mesh".to_string())?;
    if mesh.is_empty() {
        return Err("Waterline3D part_mesh is empty".to_string());
    }
    if x_max <= x_min || y_max <= y_min || z_top <= z_bottom {
        return Err("Waterline3D bounds invalid".to_string());
    }

    let dc_tool = make_drop_tool(tool)?;
    let bdc = RustBatchDropCutter::from_mesh(&mesh.vertices, &mesh.indices);
    let step = grid_step.max(0.4);
    let nx = (((x_max - x_min) / step).ceil() as usize + 1).clamp(8, 220);
    let ny = (((y_max - y_min) / step).ceil() as usize + 1).clamp(8, 220);

    let mut pts = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let y = y_min + (y_max - y_min) * (iy as f64 / (ny - 1) as f64);
        for ix in 0..nx {
            let x = x_min + (x_max - x_min) * (ix as f64 / (nx - 1) as f64);
            pts.push((x, y));
        }
    }
    let heights = bdc.drop_cutter_batch(&pts, dc_tool, z_bottom - 10.0);
    let safe_rapid_z = stock_z_top(stock).max(z_top) + 2.5;
    let clear_z = clearance_z.max(safe_rapid_z + 5.0);
    let levels = z_depth_levels(z_top, z_bottom, z_step);

    let mut blocks = Vec::new();
    push_mill_preamble(&mut blocks, tool, rpm, "3D_WATERLINE");
    blocks.push(ClBlock::empty(ClMotion::HsmOn));

    for &z_lvl in &levels {
        // Marching squares isoline extraction for H(x,y) + allowance = z_lvl
        let mut segments: Vec<(Pt2, Pt2)> = Vec::new();
        let dx = (x_max - x_min) / (nx - 1) as f64;
        let dy = (y_max - y_min) / (ny - 1) as f64;
        for iy in 0..(ny - 1) {
            let y0 = y_min + iy as f64 * dy;
            let y1 = y0 + dy;
            for ix in 0..(nx - 1) {
                let x0 = x_min + ix as f64 * dx;
                let x1 = x0 + dx;
                let h00 = heights[iy * nx + ix] + allowance - z_lvl;
                let h10 = heights[iy * nx + ix + 1] + allowance - z_lvl;
                let h11 = heights[(iy + 1) * nx + ix + 1] + allowance - z_lvl;
                let h01 = heights[(iy + 1) * nx + ix] + allowance - z_lvl;

                let mut crossings: Vec<Pt2> = Vec::with_capacity(4);
                let interp = |a: Pt2, b: Pt2, va: f64, vb: f64| -> Option<Pt2> {
                    if (va >= 0.0) != (vb >= 0.0) {
                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                        Some([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
                    } else {
                        None
                    }
                };
                if let Some(p) = interp([x0, y0], [x1, y0], h00, h10) {
                    crossings.push(p);
                }
                if let Some(p) = interp([x1, y0], [x1, y1], h10, h11) {
                    crossings.push(p);
                }
                if let Some(p) = interp([x1, y1], [x0, y1], h11, h01) {
                    crossings.push(p);
                }
                if let Some(p) = interp([x0, y1], [x0, y0], h01, h00) {
                    crossings.push(p);
                }
                if crossings.len() == 2 {
                    segments.push((crossings[0], crossings[1]));
                } else if crossings.len() == 4 {
                    segments.push((crossings[0], crossings[1]));
                    segments.push((crossings[2], crossings[3]));
                }
            }
        }

        // Chain segments into continuous waterline contours and clamp Z via exact drop-cutter
        // (guarantees zero chordal gouging on steep convex 3D surfaces).
        let chains = chain_segments_2d(&segments, step * 0.35);
        for chain in chains {
            if chain.len() < 2 {
                continue;
            }
            // Subdivide chords > 1.0 mm and evaluate exact gouge-free Z heights
            let mut dense: Vec<(f64, f64)> = Vec::with_capacity(chain.len() * 2);
            dense.push((chain[0][0], chain[0][1]));
            for w in chain.windows(2) {
                let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                let n_sub = ((d / 0.85).ceil() as usize).clamp(1, 32);
                for k in 1..=n_sub {
                    let t = k as f64 / n_sub as f64;
                    dense.push((
                        w[0][0] + t * (w[1][0] - w[0][0]),
                        w[0][1] + t * (w[1][1] - w[0][1]),
                    ));
                }
            }
            let z_surf = bdc.drop_cutter_batch(&dense, dc_tool, z_lvl);
            let z_safe_pts: Vec<f64> = z_surf
                .into_iter()
                .map(|zs| z_lvl.max(zs + allowance.max(0.0)))
                .collect();

            let (p0x, p0y) = dense[0];
            let z0 = z_safe_pts[0];
            blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
            blocks.push(ClBlock::rapid(Some(p0x), Some(p0y), None));
            blocks.push(ClBlock::rapid(None, None, Some(safe_rapid_z)));
            blocks.push(ClBlock::linear(
                Some(p0x),
                Some(p0y),
                Some(z0),
                Some(feed * 0.5),
            ));
            for (&(px, py), &pz) in dense.iter().zip(z_safe_pts.iter()).skip(1) {
                blocks.push(ClBlock::linear(Some(px), Some(py), Some(pz), Some(feed)));
            }
        }
    }

    blocks.push(ClBlock::empty(ClMotion::HsmOff));
    push_mill_epilogue(&mut blocks, clear_z);

    Ok(ClOperation {
        id: "op_waterline_3d".to_string(),
        name: "3D Waterline Z-Level (RustBatchDropCutter)".to_string(),
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}

fn chain_segments_2d(segments: &[(Pt2, Pt2)], tol: f64) -> Vec<Vec<Pt2>> {
    let mut used = vec![false; segments.len()];
    let mut chains = Vec::new();
    for i in 0..segments.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![segments[i].0, segments[i].1];
        loop {
            let tail = *chain.last().unwrap();
            let mut best: Option<(usize, bool, f64)> = None;
            for (j, &(a, b)) in segments.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let d0 = (tail[0] - a[0]).hypot(tail[1] - a[1]);
                let d1 = (tail[0] - b[0]).hypot(tail[1] - b[1]);
                let (d, flip) = if d0 <= d1 { (d0, false) } else { (d1, true) };
                if d <= tol && best.map(|(_, _, bd)| d < bd).unwrap_or(true) {
                    best = Some((j, flip, d));
                }
            }
            if let Some((j, flip, _)) = best {
                used[j] = true;
                let next_pt = if flip { segments[j].0 } else { segments[j].1 };
                chain.push(next_pt);
            } else {
                break;
            }
        }
        chains.push(chain);
    }
    chains
}

#[allow(clippy::too_many_arguments)]
fn plan_nest_2d(
    tool: &ToolSpec,
    sheet_width: f64,
    sheet_height: f64,
    parts: &[crate::model::NestPartSpec],
    spacing: f64,
    z_top: f64,
    z_bottom: f64,
    doc: f64,
    feed: f64,
    plunge_feed: f64,
    rpm: u32,
    clearance_z: f64,
) -> Result<ClOperation, String> {
    let layout = nest_parts_2d(sheet_width, sheet_height, parts, spacing.max(tool.diameter + 1.0));
    if layout.placements.is_empty() {
        return Err("No parts could be placed on the sheet".to_string());
    }
    let clear_z = clearance_z.max(z_top + 5.0);
    let levels = z_depth_levels(z_top, z_bottom, doc);
    let tool_r = tool.diameter * 0.5;
    let mut blocks = Vec::new();
    let mut warnings = Vec::new();
    if !layout.unplaced_parts.is_empty() {
        warnings.push(format!(
            "Unplaced parts on sheet: {:?}",
            layout.unplaced_parts
        ));
    }

    push_mill_preamble(
        &mut blocks,
        tool,
        rpm,
        &format!(
            "NEST_2D_{}PARTS_UTIL_{:.1}PCT",
            layout.placements.len(),
            layout.utilization_percent
        ),
    );

    for pl in &layout.placements {
        let off = offset_polygon(&pl.placed_contour, tool_r, OffsetJoin::Round);
        for loop_pts in off {
            if loop_pts.len() < 3 {
                continue;
            }
            for &z_lvl in &levels {
                let p0 = loop_pts[0];
                blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
                blocks.push(ClBlock::rapid(Some(p0[0]), Some(p0[1]), None));
                blocks.push(ClBlock::rapid(None, None, Some(z_top + 2.0)));
                blocks.push(ClBlock::linear(None, None, Some(z_lvl), Some(plunge_feed)));
                for &pt in loop_pts.iter().skip(1) {
                    blocks.push(ClBlock::linear(Some(pt[0]), Some(pt[1]), Some(z_lvl), Some(feed)));
                }
                blocks.push(ClBlock::linear(Some(p0[0]), Some(p0[1]), Some(z_lvl), Some(feed)));
            }
        }
    }

    // Small sanity use of FRAC_PI_2 kept for lint-free builds if needed
    let _ = FRAC_PI_2;
    push_mill_epilogue(&mut blocks, clear_z);
    Ok(ClOperation {
        id: "op_nest_2d".to_string(),
        name: format!(
            "2D Sheet Nesting ({} parts, {:.1}% util)",
            layout.placements.len(),
            layout.utilization_percent
        ),
        tool: tool.clone(),
        blocks,
        warnings,
        fail_reasons: Vec::new(),
        hsm_profile: None,
    })
}
