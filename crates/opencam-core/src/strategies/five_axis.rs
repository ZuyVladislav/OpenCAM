//! 3+2 and simultaneous 5-axis kinematics (`A/B/C` trunnion & head-table),
//! RTCP (`G43.4` / `TRAORI` / `M128`), pole singularity guard (`B=0/A!=0`),
//! and fail-closed `rewind & retract` (never returns an unsafe trajectory!).

use serde::{Deserialize, Serialize};

use crate::model::{
    AxisLimits, ClBlock, ClMotion, ClOperation, FiveAxisKinematics, MachineConfig, StrategyRequest,
    ToolSpec,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RotaryAngles {
    pub a_deg: f64,
    pub b_deg: f64,
    pub c_deg: f64,
}

impl Default for RotaryAngles {
    fn default() -> Self {
        Self {
            a_deg: 0.0,
            b_deg: 0.0,
            c_deg: 0.0,
        }
    }
}

/// Normalize a 3D tool-axis vector; returns `Err` for non-finite or zero-length vectors.
pub fn normalize_axis(v: [f64; 3]) -> Result<[f64; 3], String> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return Err("Non-finite 5-axis tool vector".to_string());
    }
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len <= 1e-9 {
        return Err("Zero-length 5-axis tool vector".to_string());
    }
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

/// Forward 5-axis kinematics: maps rotary joint angles `(A, B, C)` in degrees to unit tool axis `(i, j, k)`.
pub fn forward_tool_axis(kinematics: FiveAxisKinematics, ang: RotaryAngles) -> [f64; 3] {
    match kinematics {
        FiveAxisKinematics::TrunnionAC => {
            let (sa, ca) = ang.a_deg.to_radians().sin_cos();
            let (sc, cc) = ang.c_deg.to_radians().sin_cos();
            [sa * sc, -sa * cc, ca]
        }
        FiveAxisKinematics::HeadTableBC | FiveAxisKinematics::TableTableBC => {
            let (sb, cb) = ang.b_deg.to_radians().sin_cos();
            let (sc, cc) = ang.c_deg.to_radians().sin_cos();
            [sb * cc, sb * sc, cb]
        }
    }
}

/// Validate rotary pole / singularity invariants (e.g. `B = 0` with nonzero `A` on BC machines,
/// or out-of-range joint angles).
pub fn check_rotary_limits_and_pole(
    kinematics: FiveAxisKinematics,
    ang: RotaryAngles,
    limits: &AxisLimits,
) -> Result<(), String> {
    if !ang.a_deg.is_finite() || !ang.b_deg.is_finite() || !ang.c_deg.is_finite() {
        return Err("FIVE_AXIS_NON_FINITE_ROTARY: non-finite rotary angle".to_string());
    }
    if matches!(
        kinematics,
        FiveAxisKinematics::HeadTableBC | FiveAxisKinematics::TableTableBC
    ) && ang.b_deg.abs() < 1e-3
        && ang.a_deg.abs() > 1e-3
    {
        return Err(format!(
            "FIVE_AXIS_POLE_CONFLICT: incompatible B=0 with A={:.3} on BC kinematics",
            ang.a_deg
        ));
    }
    if ang.a_deg < limits.a_min_deg - 1e-4 || ang.a_deg > limits.a_max_deg + 1e-4 {
        return Err(format!(
            "FIVE_AXIS_LIMIT_VIOLATION: A={:.3} outside [{:.1}, {:.1}]",
            ang.a_deg, limits.a_min_deg, limits.a_max_deg
        ));
    }
    if ang.b_deg < limits.b_min_deg - 1e-4 || ang.b_deg > limits.b_max_deg + 1e-4 {
        return Err(format!(
            "FIVE_AXIS_LIMIT_VIOLATION: B={:.3} outside [{:.1}, {:.1}]",
            ang.b_deg, limits.b_min_deg, limits.b_max_deg
        ));
    }
    if ang.c_deg < limits.c_min_deg - 1e-4 || ang.c_deg > limits.c_max_deg + 1e-4 {
        return Err(format!(
            "FIVE_AXIS_LIMIT_VIOLATION: C={:.3} outside [{:.1}, {:.1}]",
            ang.c_deg, limits.c_min_deg, limits.c_max_deg
        ));
    }
    Ok(())
}

/// Unwrap angle `c_base` (in `[-180, 180]`) to the closest equivalent within `[c_min, c_max]` to `prev_c`.
fn unwrap_c(c_base: f64, prev_c: f64, c_min: f64, c_max: f64) -> Option<f64> {
    let mut best: Option<(f64, f64)> = None;
    for k in -4..=4 {
        let cand = c_base + 360.0 * (k as f64);
        if cand >= c_min - 1e-4 && cand <= c_max + 1e-4 {
            let d = (cand - prev_c).abs();
            if best.map(|(bd, _)| d < bd).unwrap_or(true) {
                best = Some((d, cand));
            }
        }
    }
    best.map(|(_, v)| v)
}

/// Inverse 5-axis kinematics choosing the smooth, in-limit rotary branch closest to `prev`.
///
/// Handles the polar singularity `(0, 0, ±1)` by preserving `prev.c_deg` rather than snapping `C` to 0.
pub fn inverse_rotary_angles(
    kinematics: FiveAxisKinematics,
    axis_ijk: [f64; 3],
    prev: RotaryAngles,
    limits: &AxisLimits,
) -> Result<(RotaryAngles, bool), String> {
    let u = normalize_axis(axis_ijk)?;
    let near_pole = u[0].hypot(u[1]) < 1e-4;

    let candidates: Vec<RotaryAngles> = match kinematics {
        FiveAxisKinematics::TrunnionAC => {
            let a_pos = u[2].clamp(-1.0, 1.0).acos().to_degrees();
            if near_pole {
                let mut out = Vec::new();
                for a in [a_pos, -a_pos] {
                    if a >= limits.a_min_deg - 1e-4 && a <= limits.a_max_deg + 1e-4 {
                        let c = prev.c_deg.clamp(limits.c_min_deg, limits.c_max_deg);
                        out.push(RotaryAngles {
                            a_deg: a,
                            b_deg: 0.0,
                            c_deg: c,
                        });
                    }
                }
                out
            } else {
                let c_pos = u[0].atan2(-u[1]).to_degrees();
                let mut out = Vec::new();
                for (a, c_raw) in [(a_pos, c_pos), (-a_pos, c_pos + 180.0)] {
                    if a >= limits.a_min_deg - 1e-4 && a <= limits.a_max_deg + 1e-4 {
                        if let Some(c) = unwrap_c(c_raw, prev.c_deg, limits.c_min_deg, limits.c_max_deg)
                        {
                            out.push(RotaryAngles {
                                a_deg: a,
                                b_deg: 0.0,
                                c_deg: c,
                            });
                        }
                    }
                }
                out
            }
        }
        FiveAxisKinematics::HeadTableBC | FiveAxisKinematics::TableTableBC => {
            let b_pos = u[2].clamp(-1.0, 1.0).acos().to_degrees();
            if near_pole {
                let mut out = Vec::new();
                for b in [b_pos, -b_pos] {
                    if b >= limits.b_min_deg - 1e-4 && b <= limits.b_max_deg + 1e-4 {
                        let c = prev.c_deg.clamp(limits.c_min_deg, limits.c_max_deg);
                        out.push(RotaryAngles {
                            a_deg: 0.0,
                            b_deg: b,
                            c_deg: c,
                        });
                    }
                }
                out
            } else {
                let c_pos = u[1].atan2(u[0]).to_degrees();
                let mut out = Vec::new();
                for (b, c_raw) in [(b_pos, c_pos), (-b_pos, c_pos + 180.0)] {
                    if b >= limits.b_min_deg - 1e-4 && b <= limits.b_max_deg + 1e-4 {
                        if let Some(c) = unwrap_c(c_raw, prev.c_deg, limits.c_min_deg, limits.c_max_deg)
                        {
                            out.push(RotaryAngles {
                                a_deg: 0.0,
                                b_deg: b,
                                c_deg: c,
                            });
                        }
                    }
                }
                out
            }
        }
    };

    let best = candidates
        .into_iter()
        .min_by(|lhs, rhs| {
            let dl = (lhs.a_deg - prev.a_deg).abs()
                + (lhs.b_deg - prev.b_deg).abs()
                + (lhs.c_deg - prev.c_deg).abs();
            let dr = (rhs.a_deg - prev.a_deg).abs()
                + (rhs.b_deg - prev.b_deg).abs()
                + (rhs.c_deg - prev.c_deg).abs();
            dl.total_cmp(&dr)
        })
        .ok_or_else(|| {
            format!(
                "FIVE_AXIS_LIMIT_VIOLATION: tool axis [{:.4}, {:.4}, {:.4}] unreachable within rotary axis limits",
                u[0], u[1], u[2]
            )
        })?;

    check_rotary_limits_and_pole(kinematics, best, limits)?;
    Ok((best, near_pole))
}

pub fn plan_five_axis(
    op: &StrategyRequest,
    tool: &ToolSpec,
    machine: &MachineConfig,
) -> Result<ClOperation, String> {
    let StrategyRequest::FiveAxisSwarf {
        points,
        rtcp,
        retract_clearance_z,
        max_rotary_step_deg,
        feed,
        rpm,
        use_inverse_time_g93,
    } = op
    else {
        return Err("Expected FiveAxisSwarf request".to_string());
    };

    if points.len() < 2 {
        return Err("FiveAxisSwarf requires at least 2 points".to_string());
    }
    if *feed <= 0.0 || !feed.is_finite() {
        return Err("FiveAxisSwarf feed must be positive".to_string());
    }

    let max_step = max_rotary_step_deg.clamp(5.0, 180.0);
    let max_z = points
        .iter()
        .map(|p| p.z)
        .filter(|z| z.is_finite())
        .fold(0.0_f64, f64::max);
    let clear_z = retract_clearance_z.max(max_z + 15.0);

    let mut blocks = Vec::new();
    let mut warnings = Vec::new();
    let mut fail_reasons = Vec::new();

    // Solve all poses FIRST so we never emit a hazardous trajectory if any point fails IK/limits!
    struct SolvedPose {
        idx: usize,
        xyz: [f64; 3],
        axis: [f64; 3],
        rot: RotaryAngles,
    }
    let mut solved: Vec<SolvedPose> = Vec::with_capacity(points.len());
    let mut prev_rot = RotaryAngles::default();

    for (idx, pt) in points.iter().enumerate() {
        if !pt.x.is_finite() || !pt.y.is_finite() || !pt.z.is_finite() {
            fail_reasons.push(format!("FIVE_AXIS_NON_FINITE_XYZ at point {idx}"));
            continue;
        }
        let lim = &machine.axis_limits;
        if pt.x < lim.x_min || pt.x > lim.x_max || pt.y < lim.y_min || pt.y > lim.y_max || pt.z < lim.z_min || pt.z > lim.z_max {
            fail_reasons.push(format!(
                "FIVE_AXIS_LINEAR_LIMIT_VIOLATION at point {idx}: ({:.2}, {:.2}, {:.2})",
                pt.x, pt.y, pt.z
            ));
            continue;
        }
        match inverse_rotary_angles(machine.kinematics, [pt.i, pt.j, pt.k], prev_rot, lim) {
            Ok((rot, near_pole)) => {
                // Verify forward kinematics consistency (guard against pole degeneration)
                let fk = forward_tool_axis(machine.kinematics, rot);
                let norm_u = normalize_axis([pt.i, pt.j, pt.k]).unwrap_or([0.0, 0.0, 1.0]);
                let dot = (fk[0] * norm_u[0] + fk[1] * norm_u[1] + fk[2] * norm_u[2]).clamp(-1.0, 1.0);
                let err_deg = dot.acos().to_degrees();
                if err_deg > 0.25 {
                    fail_reasons.push(format!(
                        "FIVE_AXIS_FK_MISMATCH at point {idx}: orientation error {err_deg:.3} deg"
                    ));
                    continue;
                }
                if near_pole {
                    warnings.push(format!(
                        "Point {idx} passes near 5-axis polar singularity (tilt < 0.01 deg); C held at {:.2} deg",
                        rot.c_deg
                    ));
                }
                prev_rot = rot;
                solved.push(SolvedPose {
                    idx,
                    xyz: [pt.x, pt.y, pt.z],
                    axis: norm_u,
                    rot,
                });
            }
            Err(e) => {
                fail_reasons.push(format!("Point {idx}: {e}"));
            }
        }
    }

    // Fail-closed: refuse to emit hazardous trajectory when any point violates limits/pole invariants!
    if !fail_reasons.is_empty() {
        return Ok(ClOperation {
            id: "op_five_axis".to_string(),
            name: "5-Axis Simultaneous (BLOCKED BY KINEMATIC GUARD)".to_string(),
            tool: tool.clone(),
            blocks: vec![ClBlock::comment(
                "BLOCKED: 5-axis kinematic/limit violation detected; unsafe trajectory suppressed",
            )],
            warnings,
            fail_reasons,
            hsm_profile: None,
        });
    }

    blocks.push(ClBlock::comment("OP: 5X_SIMULTANEOUS_RTCP"));
    let mut tc = ClBlock::empty(ClMotion::ToolChange);
    tc.tool_number = Some(tool.number.max(1));
    tc.tool_offset = Some(tool.offset.max(1));
    tc.comment = Some(tool.name.clone());
    blocks.push(tc);

    let mut sp = ClBlock::empty(ClMotion::SpindleOn);
    sp.spindle_rpm = Some((*rpm).max(1) as f64);
    sp.spindle_cw = tool.right_hand;
    blocks.push(sp);

    let mut cool = ClBlock::empty(ClMotion::Coolant);
    cool.coolant_on = Some(true);
    blocks.push(cool);

    if *rtcp {
        let mut r_on = ClBlock::empty(ClMotion::RtcpOn);
        r_on.tool_offset = Some(tool.offset.max(1));
        blocks.push(r_on);
    }

    let mut rewind_events = 0usize;
    let first = &solved[0];
    let mut approach = ClBlock::rapid(Some(first.xyz[0]), Some(first.xyz[1]), Some(clear_z));
    attach_rotary(&mut approach, machine.kinematics, first.rot, first.axis);
    blocks.push(approach);

    let mut plunge = ClBlock::linear(
        Some(first.xyz[0]),
        Some(first.xyz[1]),
        Some(first.xyz[2]),
        Some((*feed * 0.5).max(50.0)),
    );
    attach_rotary(&mut plunge, machine.kinematics, first.rot, first.axis);
    blocks.push(plunge);

    let mut prev_xyz = first.xyz;
    let mut prev_ang = first.rot;
    let mut prev_u = first.axis;

    for pose in solved.iter().skip(1) {
        let idx = pose.idx;
        let xyz = pose.xyz;
        let u = pose.axis;
        let ang = pose.rot;
        let d_a = (ang.a_deg - prev_ang.a_deg).abs();
        let d_b = (ang.b_deg - prev_ang.b_deg).abs();
        let d_c = (ang.c_deg - prev_ang.c_deg).abs();
        let max_d = d_a.max(d_b).max(d_c);

        if max_d > max_step {
            // Safe Rewind & Retract off the workpiece before unwinding rotary axes!
            rewind_events += 1;
            warnings.push(format!(
                "Inserted safe rewind & retract before point {idx} (rotary delta {max_d:.2} deg > {max_step:.1} deg)"
            ));
            blocks.push(ClBlock::comment(format!(
                "SAFE REWIND & RETRACT BEFORE PT {idx} (DELTA {max_d:.1} DEG)"
            )));
            if *use_inverse_time_g93 {
                let mut g94 = ClBlock::empty(ClMotion::FeedMode);
                g94.feed_mode = Some("G94".to_string());
                blocks.push(g94);
            }
            // 1. Retract along previous tool axis to safe clearance
            let mut ret1 = ClBlock::rapid(Some(prev_xyz[0]), Some(prev_xyz[1]), Some(clear_z));
            attach_rotary(&mut ret1, machine.kinematics, prev_ang, prev_u);
            blocks.push(ret1);

            // 2. Unwind rotary axes safely in free air at clearance_z
            let mut unwind = ClBlock::rapid(Some(xyz[0]), Some(xyz[1]), Some(clear_z));
            attach_rotary(&mut unwind, machine.kinematics, ang, u);
            blocks.push(unwind);

            // 3. Re-approach safely on controlled feed
            let mut re_enter = ClBlock::linear(
                Some(xyz[0]),
                Some(xyz[1]),
                Some(xyz[2]),
                Some((*feed * 0.5).max(50.0)),
            );
            attach_rotary(&mut re_enter, machine.kinematics, ang, u);
            blocks.push(re_enter);
        } else {
            let dist = ((xyz[0] - prev_xyz[0]).powi(2)
                + (xyz[1] - prev_xyz[1]).powi(2)
                + (xyz[2] - prev_xyz[2]).powi(2))
            .sqrt();
            let mut mov = ClBlock::linear(Some(xyz[0]), Some(xyz[1]), Some(xyz[2]), Some(*feed));
            if *use_inverse_time_g93 {
                let dt_min = (dist / (*feed).max(1.0)).max(max_d / 1800.0).max(1e-4);
                mov.feed_mode = Some("G93".to_string());
                mov.feed = Some(((1.0 / dt_min).min(9999.0) * 100.0).round() / 100.0);
            }
            attach_rotary(&mut mov, machine.kinematics, ang, u);
            blocks.push(mov);
        }

        prev_xyz = xyz;
        prev_ang = ang;
        prev_u = u;
    }

    // Always restore G94 before retract/RTCP off
    if *use_inverse_time_g93 {
        let mut g94 = ClBlock::empty(ClMotion::FeedMode);
        g94.feed_mode = Some("G94".to_string());
        blocks.push(g94);
    }
    blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
    if *rtcp {
        blocks.push(ClBlock::empty(ClMotion::RtcpOff));
    }
    let mut cool_off = ClBlock::empty(ClMotion::Coolant);
    cool_off.coolant_on = Some(false);
    blocks.push(cool_off);

    Ok(ClOperation {
        id: "op_five_axis".to_string(),
        name: format!(
            "5-Axis Simultaneous RTCP ({} pts, {} rewinds)",
            solved.len(),
            rewind_events
        ),
        tool: tool.clone(),
        blocks,
        warnings,
        fail_reasons,
        hsm_profile: None,
    })
}

fn attach_rotary(
    block: &mut ClBlock,
    kinematics: FiveAxisKinematics,
    ang: RotaryAngles,
    axis_u: [f64; 3],
) {
    match kinematics {
        FiveAxisKinematics::TrunnionAC => {
            block.a = Some((ang.a_deg * 1000.0).round() / 1000.0);
            block.c = Some((ang.c_deg * 1000.0).round() / 1000.0);
        }
        FiveAxisKinematics::HeadTableBC | FiveAxisKinematics::TableTableBC => {
            block.b = Some((ang.b_deg * 1000.0).round() / 1000.0);
            block.c = Some((ang.c_deg * 1000.0).round() / 1000.0);
        }
    }
    block.tool_axis = Some(axis_u);
}
