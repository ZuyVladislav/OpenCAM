//! Volumetric 3D SDF/Voxel In-Process Workpiece (IPW) engine with 5-axis undercut support,
//! Surface Nets isosurface extraction, multi-setup IPW carry-over, and Gouge/Rest deviation mapping.

use serde::{Deserialize, Serialize};

use crate::bvh::{slerp_unit, swept_axis_arc_bounds, v_dot, v_len_sq, v_norm, v_sub, TriangleBvh, Vec3};
use crate::dexel::{CollisionEvent, MeshData};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviationMapReport {
    pub tolerance_mm: f64,
    pub vertex_count: usize,
    pub in_tolerance_count: usize,
    pub in_tolerance_percent: f64,
    pub gouge_count: usize,
    pub rest_count: usize,
    pub max_gouge_mm: f64,
    pub max_rest_mm: f64,
    /// Per-vertex RGB colors [r, g, b, ...] in 0..1: Red=Gouge, Green=In-Tol, Blue=Rest Stock.
    pub vertex_colors: Vec<f32>,
}

/// Parameters for a single simultaneous 5-axis tool sweep segment in 3D space.
#[derive(Debug, Clone, Copy)]
pub struct ToolSweep5Axis {
    pub p0: Vec3,
    pub axis0: Vec3,
    pub p1: Vec3,
    pub axis1: Vec3,
    pub tool_radius: f64,
    pub flute_length: f64,
    pub is_ball: bool,
    pub is_rapid: bool,
}

/// Optional shank & toolholder geometry above the cutting flutes for rapid collision checks.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToolAssemblyExtra {
    pub shank_length: f64,
    pub shank_radius: f64,
    pub holder_length: f64,
    pub holder_radius: f64,
}

#[inline]
fn ortho_basis_from_axis(u: Vec3) -> (Vec3, Vec3) {
    let ref_v = if u[0].abs() < 0.85 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = v_norm([
        u[1] * ref_v[2] - u[2] * ref_v[1],
        u[2] * ref_v[0] - u[0] * ref_v[2],
        u[0] * ref_v[1] - u[1] * ref_v[0],
    ]);
    let e2 = v_norm([
        u[1] * e1[2] - u[2] * e1[1],
        u[2] * e1[0] - u[0] * e1[2],
        u[0] * e1[1] - u[1] * e1[0],
    ]);
    (e1, e2)
}

/// Recorded cutting sweep with its conservative world-space AABB for exact gouge verification.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RecordedSweep {
    sweep: ToolSweep5Axis,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

impl RecordedSweep {
    pub(crate) fn from_sweep(sweep: ToolSweep5Axis) -> Self {
        let a0 = v_norm(sweep.axis0);
        let a1 = v_norm(sweep.axis1);
        let (u_min, u_max) = swept_axis_arc_bounds(a0, a1);
        let p_min = [
            sweep.p0[0].min(sweep.p1[0]),
            sweep.p0[1].min(sweep.p1[1]),
            sweep.p0[2].min(sweep.p1[2]),
        ];
        let p_max = [
            sweep.p0[0].max(sweep.p1[0]),
            sweep.p0[1].max(sweep.p1[1]),
            sweep.p0[2].max(sweep.p1[2]),
        ];
        let pad = sweep.tool_radius + 0.05;
        let aabb_min = [
            p_min[0].min(p_min[0] + sweep.flute_length * u_min[0]) - pad,
            p_min[1].min(p_min[1] + sweep.flute_length * u_min[1]) - pad,
            p_min[2].min(p_min[2] + sweep.flute_length * u_min[2]) - pad,
        ];
        let aabb_max = [
            p_max[0].max(p_max[0] + sweep.flute_length * u_max[0]) + pad,
            p_max[1].max(p_max[1] + sweep.flute_length * u_max[1]) + pad,
            p_max[2].max(p_max[2] + sweep.flute_length * u_max[2]) + pad,
        ];
        Self {
            sweep: ToolSweep5Axis {
                axis0: a0,
                axis1: a1,
                ..sweep
            },
            aabb_min,
            aabb_max,
        }
    }

    #[inline]
    pub(crate) fn contains_point(&self, p: Vec3) -> bool {
        p[0] >= self.aabb_min[0]
            && p[0] <= self.aabb_max[0]
            && p[1] >= self.aabb_min[1]
            && p[1] <= self.aabb_max[1]
            && p[2] >= self.aabb_min[2]
            && p[2] <= self.aabb_max[2]
    }

    /// Exact signed distance from point `p` to this cutting sweep (< 0 means true tool penetration).
    pub(crate) fn signed_distance(&self, p: Vec3) -> f64 {
        let s = self.sweep;
        let ang_cos = v_dot(s.axis0, s.axis1).clamp(-1.0, 1.0);
        let seg = v_sub(s.p1, s.p0);
        let seg_len_sq = v_len_sq(seg);

        // Exact analytical projection for constant tool axis (3-axis, 3+2 indexed, drilling).
        if ang_cos > 0.999_999 {
            let ax = s.axis0;
            let t = if seg_len_sq > 1e-12 {
                // Project onto the segment in the plane perpendicular to the tool axis
                // when moving laterally; along axial moves, clamp between endpoints.
                let seg_par = v_dot(seg, ax);
                let seg_perp = [
                    seg[0] - ax[0] * seg_par,
                    seg[1] - ax[1] * seg_par,
                    seg[2] - ax[2] * seg_par,
                ];
                let perp_sq = v_len_sq(seg_perp);
                if perp_sq > 1e-9 {
                    let rel0 = v_sub(p, s.p0);
                    let r0_par = v_dot(rel0, ax);
                    let r0_perp = [
                        rel0[0] - ax[0] * r0_par,
                        rel0[1] - ax[1] * r0_par,
                        rel0[2] - ax[2] * r0_par,
                    ];
                    (v_dot(r0_perp, seg_perp) / perp_sq).clamp(0.0, 1.0)
                } else {
                    (v_dot(v_sub(p, s.p0), seg) / seg_len_sq).clamp(0.0, 1.0)
                }
            } else {
                0.0
            };
            let tip0 = [
                s.p0[0] + t * seg[0],
                s.p0[1] + t * seg[1],
                s.p0[2] + t * seg[2],
            ];
            let d_t = tool_sdf_at(p, tip0, ax, s.tool_radius, s.flute_length, s.is_ball);
            // For axial plunge/drill moves also test endpoints and tip projection along axis.
            let d_0 = tool_sdf_at(p, s.p0, ax, s.tool_radius, s.flute_length, s.is_ball);
            let d_1 = tool_sdf_at(p, s.p1, ax, s.tool_radius, s.flute_length, s.is_ball);
            let mut best = d_t.min(d_0).min(d_1);
            if best < 0.05 && seg_len_sq > 1e-12 && !s.is_ball {
                // Fine local check if near axial plunge or sloped ramp endpoint
                let par = v_dot(seg, ax).abs();
                if par > 1e-6 {
                    let dist = seg_len_sq.sqrt();
                    let n = ((dist / 0.25).ceil() as usize).clamp(4, 128);
                    for i in 1..n {
                        let u = i as f64 / n as f64;
                        let tip = [
                            s.p0[0] + u * seg[0],
                            s.p0[1] + u * seg[1],
                            s.p0[2] + u * seg[2],
                        ];
                        best = best.min(tool_sdf_at(p, tip, ax, s.tool_radius, s.flute_length, false));
                    }
                }
            }
            return best;
        }

        // Simultaneous 5-axis tilting segment: dense adaptive sampling along motion + tilt angle.
        let dist = seg_len_sq.sqrt();
        let ang_deg = ang_cos.acos().to_degrees();
        let steps = ((dist / 0.25).ceil() as usize)
            .max((ang_deg / 1.5).ceil() as usize)
            .clamp(2, 240);
        let mut best = f64::INFINITY;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let tip = [
                s.p0[0] + t * seg[0],
                s.p0[1] + t * seg[1],
                s.p0[2] + t * seg[2],
            ];
            let ax = slerp_unit(s.axis0, s.axis1, t);
            best = best.min(tool_sdf_at(p, tip, ax, s.tool_radius, s.flute_length, s.is_ball));
        }
        best
    }
}

#[inline]
pub(crate) fn tool_sdf_at(p: Vec3, tip: Vec3, axis: Vec3, tool_radius: f64, flute_length: f64, is_ball: bool) -> f64 {
    let rx = p[0] - tip[0];
    let ry = p[1] - tip[1];
    let rz = p[2] - tip[2];
    let h = rx * axis[0] + ry * axis[1] + rz * axis[2];
    if is_ball {
        let ch = h.clamp(tool_radius, flute_length.max(tool_radius));
        let dx_c = rx - axis[0] * ch;
        let dy_c = ry - axis[1] * ch;
        let dz_c = rz - axis[2] * ch;
        (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c).sqrt() - tool_radius
    } else {
        let px = rx - axis[0] * h;
        let py = ry - axis[1] * h;
        let pz = rz - axis[2] * h;
        let dr = (px * px + py * py + pz * pz).sqrt() - tool_radius;
        let dh = (-h).max(h - flute_length);
        let outside = dr.max(0.0).hypot(dh.max(0.0));
        let inside = dr.max(dh).min(0.0);
        outside + inside
    }
}

#[inline]
fn clamp_pt_to_aabb(p: Vec3, bmin: Vec3, bmax: Vec3) -> Vec3 {
    [
        p[0].clamp(bmin[0], bmax[0]),
        p[1].clamp(bmin[1], bmax[1]),
        p[2].clamp(bmin[2], bmax[2]),
    ]
}

/// Find closest point `(p_seg, q_box)` between segment `s0..s1` and AABB `[bmin, bmax]`.
/// When a flat plateau of equal minimum distance exists (e.g. vertical tool parallel to a box face),
/// selects the midpoint of the plateau so the witness point sits safely inside the overlap span.
pub(crate) fn closest_point_segment_to_aabb(s0: Vec3, s1: Vec3, bmin: Vec3, bmax: Vec3) -> (Vec3, Vec3) {
    let d = v_sub(s1, s0);
    let eval = |t: f64| -> (f64, Vec3, Vec3) {
        let p = [s0[0] + t * d[0], s0[1] + t * d[1], s0[2] + t * d[2]];
        let q = clamp_pt_to_aabb(p, bmin, bmax);
        (v_len_sq(v_sub(p, q)), p, q)
    };

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..24 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if eval(m1).0 <= eval(m2).0 {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    let mut best_t = 0.5 * (lo + hi);
    let (mut best_d2, mut best_p, mut best_q) = eval(best_t);

    let mut cands = [0.0_f64; 10];
    let mut n_c = 0usize;
    cands[n_c] = 0.0;
    n_c += 1;
    cands[n_c] = 1.0;
    n_c += 1;
    for k in 0..3 {
        if d[k].abs() > 1e-9 {
            let t0 = ((bmin[k] - s0[k]) / d[k]).clamp(0.0, 1.0);
            let t1 = ((bmax[k] - s0[k]) / d[k]).clamp(0.0, 1.0);
            let (ta, tb) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            cands[n_c] = 0.5 * (ta + tb);
            n_c += 1;
            if n_c < cands.len() {
                cands[n_c] = ta;
                n_c += 1;
            }
        }
    }
    for &tc in &cands[..n_c] {
        let (d2, p, q) = eval(tc);
        if d2 < best_d2 - 1e-12
            || ((d2 - best_d2).abs() <= 1e-9 && (tc - 0.5).abs() < (best_t - 0.5).abs())
        {
            best_d2 = d2;
            best_t = tc;
            best_p = p;
            best_q = q;
        }
    }
    (best_p, best_q)
}

/// Clip segment `p0..p1` to `[bmin - pad, bmax + pad]` starting at `t >= t_min`.
pub(crate) fn slab_clip_segment_to_aabb(
    p0: Vec3,
    p1: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    pad: f64,
    t_min: f64,
) -> Option<(f64, f64)> {
    let mut t_lo = t_min.clamp(0.0, 1.0);
    let mut t_hi = 1.0_f64;
    let d = v_sub(p1, p0);
    for k in 0..3 {
        let lo = bmin[k] - pad;
        let hi = bmax[k] + pad;
        if d[k].abs() <= 1e-12 {
            if p0[k] < lo || p0[k] > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut a = (lo - p0[k]) * inv;
            let mut b = (hi - p0[k]) * inv;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t_lo = t_lo.max(a);
            t_hi = t_hi.min(b);
            if t_lo > t_hi {
                return None;
            }
        }
    }
    Some((t_lo, t_hi))
}

/// Evaluate the minimum signed distance from a tool pose `(base, axis, eff_r, length, is_ball)`
/// to the shrunk AABB `[bmin+eps, bmax-eps]`, returning `(min_sdf, closest_point_in_box)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_tool_aabb_min_sdf(
    base: Vec3,
    axis: Vec3,
    eff_r: f64,
    length: f64,
    is_ball: bool,
    bmin: Vec3,
    bmax: Vec3,
    eps: f64,
) -> Option<(f64, Vec3)> {
    let sx0 = bmin[0] + eps;
    let sx1 = bmax[0] - eps;
    let sy0 = bmin[1] + eps;
    let sy1 = bmax[1] - eps;
    let sz0 = bmin[2] + eps;
    let sz1 = bmax[2] - eps;
    if sx0 >= sx1 || sy0 >= sy1 || sz0 >= sz1 {
        return None;
    }
    let smin = [sx0, sy0, sz0];
    let smax = [sx1, sy1, sz1];

    if is_ball {
        let r_sph = eff_r.min(length);
        let c_sph = [
            base[0] + axis[0] * r_sph,
            base[1] + axis[1] * r_sph,
            base[2] + axis[2] * r_sph,
        ];
        let q_sph = clamp_pt_to_aabb(c_sph, smin, smax);
        let mut best_d = tool_sdf_at(q_sph, base, axis, eff_r, length, true);
        let mut best_q = q_sph;
        if length > r_sph + 1e-4 {
            let s0 = c_sph;
            let s1 = [
                base[0] + axis[0] * length,
                base[1] + axis[1] * length,
                base[2] + axis[2] * length,
            ];
            let (_, q_cyl) = closest_point_segment_to_aabb(s0, s1, smin, smax);
            let d_cyl = tool_sdf_at(q_cyl, base, axis, eff_r, length, true);
            if d_cyl < best_d {
                best_d = d_cyl;
                best_q = q_cyl;
            }
        }
        Some((best_d, best_q))
    } else {
        let h_lo = 0.001_f64.min(length * 0.25);
        let h_hi = (length - 0.001).max(h_lo);
        let s0 = [
            base[0] + axis[0] * h_lo,
            base[1] + axis[1] * h_lo,
            base[2] + axis[2] * h_lo,
        ];
        let s1 = [
            base[0] + axis[0] * h_hi,
            base[1] + axis[1] * h_hi,
            base[2] + axis[2] * h_hi,
        ];
        let (_, q_cyl) = closest_point_segment_to_aabb(s0, s1, smin, smax);
        let d_cyl = tool_sdf_at(q_cyl, base, axis, eff_r, length, false);
        Some((d_cyl, q_cyl))
    }
}

/// Return an exact witness point strictly inside the shrunk AABB `[bmin+eps, bmax-eps]`
/// that penetrates the tool `(base, axis, eff_r, length, is_ball)`, if any exists.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_tool_aabb_witness(
    base: Vec3,
    axis: Vec3,
    eff_r: f64,
    length: f64,
    is_ball: bool,
    bmin: Vec3,
    bmax: Vec3,
    eps: f64,
) -> Option<Vec3> {
    exact_tool_aabb_min_sdf(base, axis, eff_r, length, is_ball, bmin, bmax, eps)
        .and_then(|(d, q)| if d < 0.0 { Some(q) } else { None })
}

/// Continuous analytical sweep penetration witness along a moving 3X/5X tool segment `(p0, u0) -> (p1, u1)`
/// against AABB `[bmin, bmax]` (resolution-independent: catches arbitrary diagonal corner/edge clips).
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_swept_aabb_witness(
    p0: Vec3,
    p1: Vec3,
    u0: Vec3,
    u1: Vec3,
    base_offset: f64,
    eff_r: f64,
    length: f64,
    is_ball: bool,
    bmin: Vec3,
    bmax: Vec3,
    eps: f64,
    t_min: f64,
) -> Option<(f64, Vec3)> {
    let reach = base_offset + length + eff_r + 0.05;
    let (t_lo, t_hi) = slab_clip_segment_to_aabb(p0, p1, bmin, bmax, reach, t_min)?;
    let dp = v_sub(p1, p0);
    let ang_deg = v_dot(u0, u1).clamp(-1.0, 1.0).acos().to_degrees();

    let eval_t = |t: f64| -> Option<(f64, Vec3)> {
        let u = if ang_deg > 1e-4 { slerp_unit(u0, u1, t) } else { u0 };
        let base = [
            p0[0] + t * dp[0] + base_offset * u[0],
            p0[1] + t * dp[1] + base_offset * u[1],
            p0[2] + t * dp[2] + base_offset * u[2],
        ];
        exact_tool_aabb_min_sdf(base, u, eff_r, length, is_ball, bmin, bmax, eps)
    };

    let n_bins = if ang_deg > 1e-4 {
        ((ang_deg / 5.0).ceil() as usize).clamp(8, 36)
    } else {
        4
    };
    let mut best_t = t_lo;
    let mut best_d = f64::INFINITY;
    let mut best_q = [0.0; 3];

    let mut check_cand = |tc: f64| {
        if let Some((d, q)) = eval_t(tc) {
            if d < best_d {
                best_d = d;
                best_t = tc;
                best_q = q;
            }
        }
    };

    for i in 0..=n_bins {
        let tc = t_lo + (t_hi - t_lo) * (i as f64 / n_bins as f64);
        check_cand(tc);
    }
    // Exact analytical projection of all 8 AABB corners onto segment p0..p1 (catches grazing diagonal corner passes)
    let dp_sq = v_len_sq(dp);
    if dp_sq > 1e-12 {
        for &cx in &[bmin[0] + eps, bmax[0] - eps] {
            for &cy in &[bmin[1] + eps, bmax[1] - eps] {
                for &cz in &[bmin[2] + eps, bmax[2] - eps] {
                    let t_proj = (v_dot(v_sub([cx, cy, cz], p0), dp) / dp_sq).clamp(t_lo, t_hi);
                    check_cand(t_proj);
                }
            }
        }
    }

    // Ternary refinement around global minimum on [lo, hi]
    let span = ((t_hi - t_lo) / n_bins as f64).max(1e-6);
    let mut lo = (best_t - span).max(t_lo);
    let mut hi = (best_t + span).min(t_hi);
    for _ in 0..28 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        let r1 = eval_t(m1);
        let r2 = eval_t(m2);
        let d1 = r1.map(|v| v.0).unwrap_or(f64::INFINITY);
        let d2 = r2.map(|v| v.0).unwrap_or(f64::INFINITY);
        if let Some((d, q)) = r1 {
            if d < best_d {
                best_d = d;
                best_t = m1;
                best_q = q;
            }
        }
        if let Some((d, q)) = r2 {
            if d < best_d {
                best_d = d;
                best_t = m2;
                best_q = q;
            }
        }
        if d1 <= d2 {
            hi = m2;
        } else {
            lo = m1;
        }
    }

    if best_d < 0.0 {
        Some((best_t, best_q))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
enum InitialStockShape {
    Box {
        bmin: Vec3,
        bmax: Vec3,
    },
    Cylinder {
        z_min: f64,
        z_max: f64,
        radius: f64,
    },
    HexBar {
        z_min: f64,
        z_max: f64,
        apothem: f64,
        phase_deg: f64,
    },
}

impl InitialStockShape {
    #[inline]
    pub(crate) fn signed_distance(&self, p: Vec3) -> f64 {
        match *self {
            InitialStockShape::Box { bmin, bmax } => {
                let dx = (bmin[0] - p[0]).max(p[0] - bmax[0]);
                let dy = (bmin[1] - p[1]).max(p[1] - bmax[1]);
                let dz = (bmin[2] - p[2]).max(p[2] - bmax[2]);
                if dx <= 0.0 && dy <= 0.0 && dz <= 0.0 {
                    dx.max(dy).max(dz)
                } else {
                    let ox = dx.max(0.0);
                    let oy = dy.max(0.0);
                    let oz = dz.max(0.0);
                    (ox * ox + oy * oy + oz * oz).sqrt()
                }
            }
            InitialStockShape::Cylinder {
                z_min,
                z_max,
                radius,
            } => {
                let dr = p[0].hypot(p[1]) - radius;
                let dz = (z_min - p[2]).max(p[2] - z_max);
                if dr <= 0.0 && dz <= 0.0 {
                    dr.max(dz)
                } else {
                    dr.max(0.0).hypot(dz.max(0.0))
                }
            }
            InitialStockShape::HexBar {
                z_min,
                z_max,
                apothem,
                phase_deg,
            } => {
                let ph = phase_deg.to_radians();
                let cp = ph.cos();
                let sp = ph.sin();
                let rx = p[0] * cp + p[1] * sp;
                let ry = -p[0] * sp + p[1] * cp;
                let dh = hex_sdf_2d(rx, ry, apothem);
                let dz = (z_min - p[2]).max(p[2] - z_max);
                if dh <= 0.0 && dz <= 0.0 {
                    dh.max(dz)
                } else {
                    dh.max(0.0).hypot(dz.max(0.0))
                }
            }
        }
    }

    fn exact_tool_witness(
        &self,
        base: Vec3,
        axis: Vec3,
        eff_r: f64,
        length: f64,
        is_ball: bool,
        eps: f64,
    ) -> Option<Vec3> {
        match *self {
            InitialStockShape::Box { bmin, bmax } => {
                exact_tool_aabb_witness(base, axis, eff_r, length, is_ball, bmin, bmax, eps)
            }
            InitialStockShape::Cylinder {
                z_min,
                z_max,
                radius,
            } => {
                let r_s = radius - eps;
                let z0_s = z_min + eps;
                let z1_s = z_max - eps;
                if r_s <= 0.0 || z0_s >= z1_s {
                    return None;
                }
                let clamp_cyl = |p: Vec3| -> Vec3 {
                    let z = p[2].clamp(z0_s, z1_s);
                    let r_xy = p[0].hypot(p[1]);
                    if r_xy > r_s && r_xy > 1e-12 {
                        [p[0] * (r_s / r_xy), p[1] * (r_s / r_xy), z]
                    } else {
                        [p[0], p[1], z]
                    }
                };
                let h_lo = if is_ball {
                    eff_r.min(length)
                } else {
                    0.005_f64.min(length * 0.25)
                };
                let h_hi = (length - 0.005).max(h_lo);
                let s0 = [
                    base[0] + axis[0] * h_lo,
                    base[1] + axis[1] * h_lo,
                    base[2] + axis[2] * h_lo,
                ];
                let s1 = [
                    base[0] + axis[0] * h_hi,
                    base[1] + axis[1] * h_hi,
                    base[2] + axis[2] * h_hi,
                ];
                let d = v_sub(s1, s0);
                let eval = |t: f64| -> (f64, Vec3) {
                    let p = [s0[0] + t * d[0], s0[1] + t * d[1], s0[2] + t * d[2]];
                    let q = clamp_cyl(p);
                    (v_len_sq(v_sub(p, q)), q)
                };
                let mut lo = 0.0_f64;
                let mut hi = 1.0_f64;
                for _ in 0..24 {
                    let m1 = lo + (hi - lo) / 3.0;
                    let m2 = hi - (hi - lo) / 3.0;
                    if eval(m1).0 <= eval(m2).0 {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                let (_, mut best_q) = eval(0.5 * (lo + hi));
                if d[2].abs() > 1e-9 {
                    let t0 = ((z0_s - s0[2]) / d[2]).clamp(0.0, 1.0);
                    let t1 = ((z1_s - s0[2]) / d[2]).clamp(0.0, 1.0);
                    let (_, q_mid) = eval(0.5 * (t0 + t1));
                    if tool_sdf_at(q_mid, base, axis, eff_r, length, is_ball)
                        < tool_sdf_at(best_q, base, axis, eff_r, length, is_ball)
                    {
                        best_q = q_mid;
                    }
                }
                if tool_sdf_at(best_q, base, axis, eff_r, length, is_ball) < 0.0 {
                    Some(best_q)
                } else {
                    None
                }
            }
            InitialStockShape::HexBar {
                z_min,
                z_max,
                apothem,
                phase_deg,
            } => {
                let r_in = apothem - eps;
                let z0_s = z_min + eps;
                let z1_s = z_max - eps;
                if r_in <= 0.0 || z0_s >= z1_s {
                    return None;
                }
                let ph = phase_deg.to_radians();
                let cp = ph.cos();
                let sp = ph.sin();
                let outer = apothem / std::f64::consts::FRAC_PI_6.cos();
                let bmin = [-outer, -outer, z_min];
                let bmax = [outer, outer, z_max];
                if let Some(q) = exact_tool_aabb_witness(base, axis, eff_r, length, is_ball, bmin, bmax, eps) {
                    let rx = q[0] * cp + q[1] * sp;
                    let ry = -q[0] * sp + q[1] * cp;
                    if hex_sdf_2d(rx, ry, apothem) < -eps {
                        return Some(q);
                    }
                }
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_swept_witness(
        &self,
        p0: Vec3,
        p1: Vec3,
        u0: Vec3,
        u1: Vec3,
        base_offset: f64,
        eff_r: f64,
        length: f64,
        is_ball: bool,
        eps: f64,
        t_min: f64,
    ) -> Option<(f64, Vec3)> {
        match *self {
            InitialStockShape::Box { bmin, bmax } => exact_swept_aabb_witness(
                p0, p1, u0, u1, base_offset, eff_r, length, is_ball, bmin, bmax, eps, t_min,
            ),
            InitialStockShape::Cylinder {
                z_min,
                z_max,
                radius,
            } => {
                let bmin = [-radius, -radius, z_min];
                let bmax = [radius, radius, z_max];
                let (t_lo, t_hi) = slab_clip_segment_to_aabb(
                    p0,
                    p1,
                    bmin,
                    bmax,
                    base_offset + length + eff_r + 0.05,
                    t_min,
                )?;
                let dp = v_sub(p1, p0);
                let ang_deg = v_dot(u0, u1).clamp(-1.0, 1.0).acos().to_degrees();
                let n = ((v_len_sq(dp).sqrt() * (t_hi - t_lo) / (eff_r * 0.05).clamp(0.05, 0.25)).ceil() as usize)
                    .max((ang_deg / 2.0).ceil() as usize)
                    .clamp(4, 256);
                for i in 0..=n {
                    let t = t_lo + (t_hi - t_lo) * (i as f64 / n as f64);
                    let u = if ang_deg > 1e-4 { slerp_unit(u0, u1, t) } else { u0 };
                    let base = [
                        p0[0] + t * dp[0] + base_offset * u[0],
                        p0[1] + t * dp[1] + base_offset * u[1],
                        p0[2] + t * dp[2] + base_offset * u[2],
                    ];
                    if let Some(q) = self.exact_tool_witness(base, u, eff_r, length, is_ball, eps) {
                        return Some((t, q));
                    }
                }
                None
            }
            InitialStockShape::HexBar {
                z_min,
                z_max,
                apothem,
                ..
            } => {
                let outer = apothem / std::f64::consts::FRAC_PI_6.cos();
                let bmin = [-outer, -outer, z_min];
                let bmax = [outer, outer, z_max];
                let (t_lo, t_hi) = slab_clip_segment_to_aabb(
                    p0,
                    p1,
                    bmin,
                    bmax,
                    base_offset + length + eff_r + 0.05,
                    t_min,
                )?;
                let dp = v_sub(p1, p0);
                let ang_deg = v_dot(u0, u1).clamp(-1.0, 1.0).acos().to_degrees();
                let n = ((v_len_sq(dp).sqrt() * (t_hi - t_lo) / (eff_r * 0.05).clamp(0.05, 0.25)).ceil() as usize)
                    .max((ang_deg / 2.0).ceil() as usize)
                    .clamp(4, 256);
                for i in 0..=n {
                    let t = t_lo + (t_hi - t_lo) * (i as f64 / n as f64);
                    let u = if ang_deg > 1e-4 { slerp_unit(u0, u1, t) } else { u0 };
                    let base = [
                        p0[0] + t * dp[0] + base_offset * u[0],
                        p0[1] + t * dp[1] + base_offset * u[1],
                        p0[2] + t * dp[2] + base_offset * u[2],
                    ];
                    if let Some(q) = self.exact_tool_witness(base, u, eff_r, length, is_ball, eps) {
                        return Some((t, q));
                    }
                }
                None
            }
        }
    }
}

/// Exact 2D signed distance to a regular hexagon centered at the origin with given apothem
/// (half of across-flats width S). Orientation matches `LatheDexelStock`: corners at `k * 60°`,
/// flats perpendicular to `30° + k * 60°` (i.e. flats at `y = ±apothem`).
/// Negative inside hexagon, positive outside.
#[inline]
fn hex_sdf_2d(x: f64, y: f64, apothem: f64) -> f64 {
    const KX: f64 = -0.866_025_403_784_438_6; // -sqrt(3)/2
    const KY: f64 = 0.5;
    const KZ: f64 = 0.577_350_269_189_625_7; // tan(30 deg)
    let mut px = x.abs();
    let mut py = y.abs();
    let dot = 2.0 * (KX * px + KY * py).min(0.0);
    px -= dot * KX;
    py -= dot * KY;
    px -= px.clamp(-KZ * apothem, KZ * apothem);
    py -= apothem;
    let sign = if py < 0.0 { -1.0 } else { 1.0 };
    (px * px + py * py).sqrt() * sign
}

/// Volumetric 3D Signed-Distance-Field Voxel In-Process Workpiece (IPW) supporting true 5-axis undercuts.
#[derive(Debug, Clone)]
pub struct VoxelIpwStock {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    stock_z_min: f64,
    stock_z_max: f64,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// Negative inside stock material, positive outside (air).
    pub sdf: Vec<f32>,
    pub initial_volume_mm3: f64,
    pub removed_volume_mm3: f64,
    pub collisions: Vec<CollisionEvent>,
    recorded_sweeps: Vec<RecordedSweep>,
    has_turning_cut: bool,
    initial_shape: InitialStockShape,
    flipped: bool,
}

impl VoxelIpwStock {
    /// Create a rectangular prismatic box IPW (padded by 2 voxels on each side for clean isosurface closure).
    #[allow(clippy::too_many_arguments)]
    pub fn new_box(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        let nx = nx.clamp(12, 160);
        let ny = ny.clamp(12, 160);
        let nz = nz.clamp(12, 160);

        let pad_x = (x_max - x_min) * 0.08 + 1.5;
        let pad_y = (y_max - y_min) * 0.08 + 1.5;
        let pad_z = (z_max - z_min) * 0.08 + 1.5;
        let gx0 = x_min - pad_x;
        let gx1 = x_max + pad_x;
        let gy0 = y_min - pad_y;
        let gy1 = y_max + pad_y;
        let gz0 = z_min - pad_z;
        let gz1 = z_max + pad_z;

        let dx = (gx1 - gx0) / (nx - 1) as f64;
        let dy = (gy1 - gy0) / (ny - 1) as f64;
        let dz = (gz1 - gz0) / (nz - 1) as f64;

        let cx = 0.5 * (x_min + x_max);
        let cy = 0.5 * (y_min + y_max);
        let cz = 0.5 * (z_min + z_max);
        let hx = 0.5 * (x_max - x_min);
        let hy = 0.5 * (y_max - y_min);
        let hz = 0.5 * (z_max - z_min);

        let mut sdf = vec![0.0_f32; nx * ny * nz];
        for iz in 0..nz {
            let z = gz0 + iz as f64 * dz;
            let qz = (z - cz).abs() - hz;
            for iy in 0..ny {
                let y = gy0 + iy as f64 * dy;
                let qy = (y - cy).abs() - hy;
                let row = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let x = gx0 + ix as f64 * dx;
                    let qx = (x - cx).abs() - hx;
                    let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt();
                    let ins = qx.max(qy.max(qz)).min(0.0);
                    sdf[row + ix] = (out + ins) as f32;
                }
            }
        }

        let init_vol = (x_max - x_min).max(0.0) * (y_max - y_min).max(0.0) * (z_max - z_min).max(0.0);
        Self {
            x_min: gx0,
            x_max: gx1,
            y_min: gy0,
            y_max: gy1,
            z_min: gz0,
            z_max: gz1,
            stock_z_min: z_min,
            stock_z_max: z_max,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            sdf,
            initial_volume_mm3: init_vol,
            removed_volume_mm3: 0.0,
            collisions: Vec::new(),
            recorded_sweeps: Vec::new(),
            has_turning_cut: false,
            initial_shape: InitialStockShape::Box {
                bmin: [x_min, y_min, z_min],
                bmax: [x_max, y_max, z_max],
            },
            flipped: false,
        }
    }

    /// Create a cylindrical bar IPW along Z in [z_min..z_max] with radius `stock_radius`.
    pub fn new_cylinder(
        z_min: f64,
        z_max: f64,
        stock_radius: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        Self::new_rotational_bar(z_min, z_max, stock_radius, false, 0.0, nx, ny, nz)
    }

    /// Create a hexagonal bar IPW along Z in [z_min..z_max] with inscribed radius `apothem` (= across_flats / 2).
    pub fn new_hex_bar(
        z_min: f64,
        z_max: f64,
        apothem: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        Self::new_rotational_bar(z_min, z_max, apothem, true, 0.0, nx, ny, nz)
    }

    /// Create a hexagonal bar IPW rotated by `hex_phase_deg` around Z (0 deg = corners at k * 60 deg).
    pub fn new_hex_bar_with_phase(
        z_min: f64,
        z_max: f64,
        apothem: f64,
        hex_phase_deg: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        Self::new_rotational_bar(z_min, z_max, apothem, true, hex_phase_deg, nx, ny, nz)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_rotational_bar(
        z_min: f64,
        z_max: f64,
        stock_radius: f64,
        is_hex_bar: bool,
        hex_phase_deg: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        let nx = nx.clamp(12, 160);
        let ny = ny.clamp(12, 160);
        let nz = nz.clamp(12, 160);

        let outer_extent = if is_hex_bar {
            stock_radius / (std::f64::consts::FRAC_PI_6.cos())
        } else {
            stock_radius
        };
        let pad_r = outer_extent * 0.12 + 1.5;
        let pad_z = (z_max - z_min) * 0.08 + 1.5;
        let gx0 = -outer_extent - pad_r;
        let gx1 = outer_extent + pad_r;
        let gy0 = -outer_extent - pad_r;
        let gy1 = outer_extent + pad_r;
        let gz0 = z_min - pad_z;
        let gz1 = z_max + pad_z;

        let dx = (gx1 - gx0) / (nx - 1) as f64;
        let dy = (gy1 - gy0) / (ny - 1) as f64;
        let dz = (gz1 - gz0) / (nz - 1) as f64;

        let cz = 0.5 * (z_min + z_max);
        let hz = 0.5 * (z_max - z_min);
        let phase_rad = hex_phase_deg.to_radians();
        let cos_p = phase_rad.cos();
        let sin_p = phase_rad.sin();

        let mut sdf = vec![0.0_f32; nx * ny * nz];
        for iz in 0..nz {
            let z = gz0 + iz as f64 * dz;
            let dz_v = (z - cz).abs() - hz;
            for iy in 0..ny {
                let y = gy0 + iy as f64 * dy;
                let row = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let x = gx0 + ix as f64 * dx;
                    let dr = if is_hex_bar {
                        let rx = x * cos_p + y * sin_p;
                        let ry = -x * sin_p + y * cos_p;
                        hex_sdf_2d(rx, ry, stock_radius)
                    } else {
                        (x * x + y * y).sqrt() - stock_radius
                    };
                    let out = dr.max(0.0).hypot(dz_v.max(0.0));
                    let ins = dr.max(dz_v).min(0.0);
                    sdf[row + ix] = (out + ins) as f32;
                }
            }
        }

        let len_z = (z_max - z_min).max(0.0);
        let init_vol = if is_hex_bar {
            2.0 * 3.0_f64.sqrt() * stock_radius * stock_radius * len_z
        } else {
            std::f64::consts::PI * stock_radius * stock_radius * len_z
        };
        Self {
            x_min: gx0,
            x_max: gx1,
            y_min: gy0,
            y_max: gy1,
            z_min: gz0,
            z_max: gz1,
            stock_z_min: z_min,
            stock_z_max: z_max,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            sdf,
            initial_volume_mm3: init_vol,
            removed_volume_mm3: 0.0,
            collisions: Vec::new(),
            recorded_sweeps: Vec::new(),
            has_turning_cut: false,
            initial_shape: if is_hex_bar {
                InitialStockShape::HexBar {
                    z_min,
                    z_max,
                    apothem: stock_radius,
                    phase_deg: hex_phase_deg,
                }
            } else {
                InitialStockShape::Cylinder {
                    z_min,
                    z_max,
                    radius: stock_radius,
                }
            },
            flipped: false,
        }
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    /// Trilinear SDF sample at world point `p` (< 0 inside stock, > 0 outside/cut away).
    pub fn sample_sdf(&self, p: Vec3) -> f64 {
        let fx = (p[0] - self.x_min) / self.dx;
        let fy = (p[1] - self.y_min) / self.dy;
        let fz = (p[2] - self.z_min) / self.dz;
        if fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx > (self.nx - 1) as f64
            || fy > (self.ny - 1) as f64
            || fz > (self.nz - 1) as f64
        {
            // Outside grid bounding box -> positive distance to grid box
            let dx = (self.x_min - p[0]).max(0.0).max(p[0] - self.x_max);
            let dy = (self.y_min - p[1]).max(0.0).max(p[1] - self.y_max);
            let dz = (self.z_min - p[2]).max(0.0).max(p[2] - self.z_max);
            return (dx * dx + dy * dy + dz * dz).sqrt().max(0.1);
        }

        let fx = fx.min((self.nx - 1) as f64 - 1e-9);
        let fy = fy.min((self.ny - 1) as f64 - 1e-9);
        let fz = fz.min((self.nz - 1) as f64 - 1e-9);

        let ix = fx.floor() as usize;
        let iy = fy.floor() as usize;
        let iz = fz.floor() as usize;
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let tz = fz - iz as f64;

        let c000 = self.sdf[self.idx(ix, iy, iz)] as f64;
        let c100 = self.sdf[self.idx(ix + 1, iy, iz)] as f64;
        let c010 = self.sdf[self.idx(ix, iy + 1, iz)] as f64;
        let c110 = self.sdf[self.idx(ix + 1, iy + 1, iz)] as f64;
        let c001 = self.sdf[self.idx(ix, iy, iz + 1)] as f64;
        let c101 = self.sdf[self.idx(ix + 1, iy, iz + 1)] as f64;
        let c011 = self.sdf[self.idx(ix, iy + 1, iz + 1)] as f64;
        let c111 = self.sdf[self.idx(ix + 1, iy + 1, iz + 1)] as f64;

        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }

    /// Check whether a finite cylindrical/ball tool segment intersects remaining stock material
    /// across its full cross-section (center axis + 16-point perimeter + 8-point inner ring).
    #[allow(clippy::too_many_arguments)]
    fn segment_intersects_stock(
        &self,
        base: Vec3,
        axis: Vec3,
        radius: f64,
        length: f64,
        is_ball: bool,
        shrink: f64,
        sdf_thresh: f64,
    ) -> bool {
        if radius <= 1e-6 || length <= 1e-6 {
            return false;
        }
        let top = [
            base[0] + axis[0] * length,
            base[1] + axis[1] * length,
            base[2] + axis[2] * length,
        ];
        let pad = radius;
        if base[0].max(top[0]) + pad < self.x_min
            || base[0].min(top[0]) - pad > self.x_max
            || base[1].max(top[1]) + pad < self.y_min
            || base[1].min(top[1]) - pad > self.y_max
            || base[2].max(top[2]) + pad < self.z_min
            || base[2].min(top[2]) - pad > self.z_max
        {
            return false;
        }

        // Exact analytical CSG edge, corner & freshly-machined IPW wall check (resolution-independent across 18/36/80+ grids):
        // catches shallow edge clips (e.g. Y=24.98, 0.020mm), corner clips, and 0.005mm/0.020mm rapid hits into
        // freshly carved internal walls where coarse trilinear voxel SDF smears the cut boundary.
        let use_exact_csg = shrink < 0.05 && !self.has_turning_cut && !self.flipped;
        if use_exact_csg {
            let eff_r = (radius - shrink).max(0.05);
            if let Some(q_witness) =
                self.initial_shape
                    .exact_tool_witness(base, axis, eff_r, length, is_ball, 0.001)
            {
                let cut_away = self
                    .recorded_sweeps
                    .iter()
                    .any(|sw| sw.contains_point(q_witness) && sw.signed_distance(q_witness) < -0.002);
                if !cut_away {
                    return true;
                }
            }
        }

        let (e1, e2) = ortho_basis_from_axis(axis);
        let cell_min = self.dx.min(self.dy).min(self.dz).max(0.25);
        let step_h = (cell_min * 0.85).min(radius * 0.6).max(0.5);
        let n_h = ((length / step_h).ceil() as usize).clamp(3, 24);
        let csg_thresh = -0.0015_f64;

        // NEW-P0-04: Always probe the exact bottom face h = 0.0 (plus near-tip offset for ball/side rim)
        // so shallow rapid floor penetrations (0.005..0.020 mm) on freshly machined floors are never missed.
        let near_tip_h = (0.005 * length).min(0.02);
        let mut h_levels: Vec<f64> = Vec::with_capacity(n_h + 2);
        h_levels.push(0.0);
        if near_tip_h > 1e-6 && near_tip_h < length {
            h_levels.push(near_tip_h);
        }
        for ih in 1..=n_h {
            h_levels.push(length * (ih as f64 / n_h as f64));
        }

        for h in h_levels {
            let r_loc = if is_ball && h < radius {
                let dh = radius - h;
                (radius * radius - dh * dh).max(0.0).sqrt()
            } else {
                radius
            };
            let c = [
                base[0] + axis[0] * h,
                base[1] + axis[1] * h,
                base[2] + axis[2] * h,
            ];
            if c[0] + r_loc < self.x_min
                || c[0] - r_loc > self.x_max
                || c[1] + r_loc < self.y_min
                || c[1] - r_loc > self.y_max
                || c[2] + r_loc < self.z_min
                || c[2] - r_loc > self.z_max
            {
                continue;
            }
            let c_in_stock = if use_exact_csg {
                self.exact_csg_ipw_sdf(c) < csg_thresh
            } else {
                self.sample_sdf(c) < sdf_thresh
            };
            if c_in_stock {
                return true;
            }
            let r_probe = (r_loc - shrink).max(0.0);
            if r_probe > 1e-4 {
                let n_ring = if use_exact_csg && !self.recorded_sweeps.is_empty() {
                    72usize
                } else {
                    16usize
                };
                for k in 0..n_ring {
                    let ang = (k as f64) * (std::f64::consts::TAU / n_ring as f64);
                    let (sa, ca) = ang.sin_cos();
                    let pt = [
                        c[0] + r_probe * (ca * e1[0] + sa * e2[0]),
                        c[1] + r_probe * (ca * e1[1] + sa * e2[1]),
                        c[2] + r_probe * (ca * e1[2] + sa * e2[2]),
                    ];
                    let pt_hit = if use_exact_csg {
                        self.exact_csg_ipw_sdf(pt) < csg_thresh
                    } else {
                        self.sample_sdf(pt) < sdf_thresh
                    };
                    if pt_hit {
                        return true;
                    }
                }
                if r_probe > cell_min || use_exact_csg {
                    let r_mid = r_probe * 0.5;
                    for k in 0..16 {
                        let ang = (k as f64) * (std::f64::consts::TAU / 16.0);
                        let (sa, ca) = ang.sin_cos();
                        let pt = [
                            c[0] + r_mid * (ca * e1[0] + sa * e2[0]),
                            c[1] + r_mid * (ca * e1[1] + sa * e2[1]),
                            c[2] + r_mid * (ca * e1[2] + sa * e2[2]),
                        ];
                        let pt_hit = if use_exact_csg {
                            self.exact_csg_ipw_sdf(pt) < csg_thresh
                        } else {
                            self.sample_sdf(pt) < sdf_thresh
                        };
                        if pt_hit {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn exact_csg_ipw_sdf(&self, p: Vec3) -> f64 {
        let mut d = self.initial_shape.signed_distance(p);
        if d >= 0.0 {
            return d;
        }
        for sw in &self.recorded_sweeps {
            if sw.contains_point(p) {
                let d_cut = -sw.signed_distance(p);
                if d_cut > d {
                    d = d_cut;
                    if d >= 0.0 {
                        return d;
                    }
                }
            }
        }
        d
    }

    /// Subtract a simultaneous 5-axis oriented tool sweep from the volumetric IPW (supports undercuts!).
    pub fn apply_5axis_sweep(&mut self, sweep: ToolSweep5Axis, op_id: &str, block_index: usize) {
        self.apply_5axis_sweep_with_assembly(sweep, ToolAssemblyExtra::default(), op_id, block_index);
    }

    /// Subtract a simultaneous 5-axis sweep (or verify full cutter + shank + holder volume on rapid G00).
    pub fn apply_5axis_sweep_with_assembly(
        &mut self,
        sweep: ToolSweep5Axis,
        extra: ToolAssemblyExtra,
        op_id: &str,
        block_index: usize,
    ) {
        let a0 = v_norm(sweep.axis0);
        let a1 = v_norm(sweep.axis1);
        let dist = v_len_sq(v_sub(sweep.p1, sweep.p0)).sqrt();
        let ang_cos = v_dot(a0, a1).clamp(-1.0, 1.0);
        let ang_deg = ang_cos.acos().to_degrees();
        let cell_min = self.dx.min(self.dy).min(self.dz).max(0.25);
        let disp = v_sub(sweep.p1, sweep.p0);
        let axial_disp = v_dot(disp, a0);
        let perp_vec = [
            disp[0] - a0[0] * axial_disp,
            disp[1] - a0[1] * axial_disp,
            disp[2] - a0[2] * axial_disp,
        ];
        let is_axial_retract =
            sweep.is_rapid && axial_disp > 0.0 && v_len_sq(perp_vec).sqrt() < 1e-2 && ang_deg < 1.0;
        let is_vertical_retract =
            sweep.is_rapid && disp[2] > 0.0 && disp[0].hypot(disp[1]) < 1e-2 && ang_deg < 1.0 && a0[2] > 0.5;
        let is_pure_retract = is_axial_retract || is_vertical_retract;

        if !sweep.is_rapid {
            self.recorded_sweeps.push(RecordedSweep::from_sweep(sweep));
        }

        // Exact continuous analytical sweep check for non-retract G00 against initial stock shape minus recorded cuts
        if sweep.is_rapid && !is_pure_retract && !self.has_turning_cut && !self.flipped {
            let parts: [(&str, f64, f64, f64, bool); 3] = [
                ("cutter", 0.0, sweep.tool_radius, sweep.flute_length, sweep.is_ball),
                ("tool shank", sweep.flute_length, extra.shank_radius, extra.shank_length, false),
                (
                    "toolholder",
                    sweep.flute_length + extra.shank_length,
                    extra.holder_radius,
                    extra.holder_length,
                    false,
                ),
            ];
            for &(part_label, base_off, rad, len, is_b) in &parts {
                if rad <= 1e-4 || len <= 1e-4 {
                    continue;
                }
                let eff_r = (rad - 0.001).max(0.05);
                if let Some((t_hit, q_witness)) = self.initial_shape.exact_swept_witness(
                    sweep.p0, sweep.p1, a0, a1, base_off, eff_r, len, is_b, 0.001, 0.0,
                ) {
                    let cut_away = self
                        .recorded_sweeps
                        .iter()
                        .any(|sw| sw.contains_point(q_witness) && sw.signed_distance(q_witness) < -0.002);
                    if !cut_away {
                        let hit_tip = [
                            sweep.p0[0] + t_hit * disp[0],
                            sweep.p0[1] + t_hit * disp[1],
                            sweep.p0[2] + t_hit * disp[2],
                        ];
                        self.collisions.push(CollisionEvent {
                            severity: "error".into(),
                            code: "RAPID_IN_STOCK".into(),
                            operation_id: op_id.into(),
                            block_index,
                            x: hit_tip[0],
                            y: hit_tip[1],
                            z: hit_tip[2],
                            message: format!(
                                "5-axis rapid move ({part_label}) penetrated volumetric IPW at ({:.2}, {:.2}, {:.2})",
                                hit_tip[0], hit_tip[1], hit_tip[2]
                            ),
                        });
                        return;
                    }
                }
            }
        }

        let total_reach = sweep.flute_length
            + extra.shank_length
            + extra.holder_length
            + sweep.tool_radius.max(extra.shank_radius).max(extra.holder_radius)
            + 0.05;
        let (t_lo, t_hi) = if sweep.is_rapid {
            match slab_clip_segment_to_aabb(
                sweep.p0,
                sweep.p1,
                [self.x_min, self.y_min, self.z_min],
                [self.x_max, self.y_max, self.z_max],
                total_reach,
                0.0,
            ) {
                Some(pair) => pair,
                None => return,
            }
        } else {
            (0.0, 1.0)
        };
        let span_dist = dist * (t_hi - t_lo);
        let lin_step = if sweep.is_rapid {
            (sweep.tool_radius * 0.05).min(cell_min * 0.25).clamp(0.05, 0.25)
        } else {
            (cell_min * 0.7).max(0.25)
        };
        let max_steps = if sweep.is_rapid { 4096 } else { 400 };
        let steps = ((span_dist / lin_step).ceil() as usize)
            .max((ang_deg * (t_hi - t_lo) / if sweep.is_rapid { 1.5 } else { 3.0 }).ceil() as usize)
            .clamp(1, max_steps);

        let voxel_vol = self.dx * self.dy * self.dz;
        // Inside any finite cutter cylinder/ball, -cutter_sdf <= tool_radius exactly.
        let max_cut_val = sweep.tool_radius as f32;

        for s in 0..=steps {
            let t = t_lo + (t_hi - t_lo) * (s as f64 / steps as f64);
            let tip = [
                sweep.p0[0] + t * (sweep.p1[0] - sweep.p0[0]),
                sweep.p0[1] + t * (sweep.p1[1] - sweep.p0[1]),
                sweep.p0[2] + t * (sweep.p1[2] - sweep.p0[2]),
            ];
            let axis = if ang_deg > 1e-4 {
                slerp_unit(a0, a1, t)
            } else {
                a0
            };

            if sweep.is_rapid {
                let cell_max = self.dx.max(self.dy).max(self.dz).max(0.25);
                let retract_exempt = if sweep.tool_radius * 2.0 <= cell_max * 1.5 {
                    (cell_max * 1.5).max(sweep.flute_length)
                } else {
                    cell_max * 1.5
                };
                if is_pure_retract && axial_disp * t <= retract_exempt {
                    continue;
                }
                // On a pure +axis retract out of a freshly cut slot, shrink radial probe by voxel cell
                // margin so trilinear SDF smearing on the slot's own vertical wall does not false-flag,
                // while still catching any solid overhang above the cutter. Lateral/plunge/tilted rapids
                // use strict full-diameter (-0.003 mm) verification across the entire tool volume.
                let (c_shrink, c_thresh) = if is_pure_retract {
                    ((cell_max * 0.75).min(sweep.tool_radius * 0.65), -0.45)
                } else {
                    (0.001, -0.003)
                };
                let cutter_hit = self.segment_intersects_stock(
                    tip,
                    axis,
                    sweep.tool_radius,
                    sweep.flute_length,
                    sweep.is_ball,
                    c_shrink,
                    c_thresh,
                );
                let shank_base = [
                    tip[0] + axis[0] * sweep.flute_length,
                    tip[1] + axis[1] * sweep.flute_length,
                    tip[2] + axis[2] * sweep.flute_length,
                ];
                let shank_hit = extra.shank_length > 1e-4
                    && extra.shank_radius > 1e-4
                    && self.segment_intersects_stock(
                        shank_base,
                        axis,
                        extra.shank_radius,
                        extra.shank_length,
                        false,
                        c_shrink,
                        c_thresh,
                    );
                let holder_base = [
                    shank_base[0] + axis[0] * extra.shank_length,
                    shank_base[1] + axis[1] * extra.shank_length,
                    shank_base[2] + axis[2] * extra.shank_length,
                ];
                let holder_hit = extra.holder_length > 1e-4
                    && extra.holder_radius > 1e-4
                    && self.segment_intersects_stock(
                        holder_base,
                        axis,
                        extra.holder_radius,
                        extra.holder_length,
                        false,
                        0.001,
                        -0.003,
                    );
                if cutter_hit || shank_hit || holder_hit {
                    let part_label = if holder_hit && !cutter_hit {
                        "toolholder"
                    } else if shank_hit && !cutter_hit {
                        "tool shank"
                    } else {
                        "cutter"
                    };
                    self.collisions.push(CollisionEvent {
                        severity: "error".into(),
                        code: "RAPID_IN_STOCK".into(),
                        operation_id: op_id.into(),
                        block_index,
                        x: tip[0],
                        y: tip[1],
                        z: tip[2],
                        message: format!(
                            "5-axis rapid move ({part_label}) penetrated volumetric IPW at ({:.2}, {:.2}, {:.2})",
                            tip[0], tip[1], tip[2]
                        ),
                    });
                    break;
                }
                continue;
            }

            let top = [
                tip[0] + axis[0] * sweep.flute_length,
                tip[1] + axis[1] * sweep.flute_length,
                tip[2] + axis[2] * sweep.flute_length,
            ];
            let pad = sweep.tool_radius + cell_min * 1.2;
            let bx0 = tip[0].min(top[0]) - pad;
            let bx1 = tip[0].max(top[0]) + pad;
            let by0 = tip[1].min(top[1]) - pad;
            let by1 = tip[1].max(top[1]) + pad;
            let bz0 = tip[2].min(top[2]) - pad;
            let bz1 = tip[2].max(top[2]) + pad;

            let ix0 = (((bx0 - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
            let ix1 = (((bx1 - self.x_min) / self.dx).ceil() as isize).clamp(0, self.nx as isize - 1) as usize;
            let iy0 = (((by0 - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
            let iy1 = (((by1 - self.y_min) / self.dy).ceil() as isize).clamp(0, self.ny as isize - 1) as usize;
            let iz0 = (((bz0 - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
            let iz1 = (((bz1 - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;

            for iz in iz0..=iz1 {
                let z = self.z_min + iz as f64 * self.dz;
                let rz = z - tip[2];
                for iy in iy0..=iy1 {
                    let y = self.y_min + iy as f64 * self.dy;
                    let ry = y - tip[1];
                    let h_yz = ry * axis[1] + rz * axis[2];
                    let row = (iz * self.ny + iy) * self.nx;
                    for ix in ix0..=ix1 {
                        let idx = row + ix;
                        let prev = self.sdf[idx];
                        if prev >= max_cut_val {
                            continue;
                        }
                        let x = self.x_min + ix as f64 * self.dx;
                        let rx = x - tip[0];
                        let h = rx * axis[0] + h_yz;
                        let t_sdf = if sweep.is_ball {
                            let ch = h.clamp(sweep.tool_radius, sweep.flute_length.max(sweep.tool_radius));
                            let dx_c = rx - axis[0] * ch;
                            let dy_c = ry - axis[1] * ch;
                            let dz_c = rz - axis[2] * ch;
                            (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c).sqrt() - sweep.tool_radius
                        } else {
                            let px = rx - axis[0] * h;
                            let py = ry - axis[1] * h;
                            let pz = rz - axis[2] * h;
                            let dr = (px * px + py * py + pz * pz).sqrt() - sweep.tool_radius;
                            let dh = (-h).max(h - sweep.flute_length);
                            let outside = dr.max(0.0).hypot(dh.max(0.0));
                            let inside = dr.max(dh).min(0.0);
                            outside + inside
                        };
                        let cut_val = (-t_sdf) as f32;
                        if cut_val > prev {
                            if prev < 0.0 && cut_val >= 0.0 {
                                self.removed_volume_mm3 += voxel_vol;
                            }
                            self.sdf[idx] = cut_val;
                        }
                    }
                }
            }
        }
    }

    /// Subtract a rotationally symmetric turning (OD, facing, grooving, threading) or ID boring
    /// linear segment in (r, z) directly from the 3D SDF without gouging behind `z < z_tip`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_turning_segment(
        &mut self,
        r0: f64,
        z0: f64,
        r1: f64,
        z1: f64,
        nose_radius: f64,
        is_rapid: bool,
        is_internal: bool,
        chuck_z_limit: f64,
        op_id: &str,
        block_index: usize,
    ) {
        let dist = (r1 - r0).hypot(z1 - z0);
        let steps = ((dist / 0.15).ceil() as usize).clamp(1, 2000);
        let mut rapid_flagged = false;
        let mut chuck_flagged = false;

        if is_rapid {
            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                let r = (r0 + t * (r1 - r0)).max(0.0);
                let z = z0 + t * (z1 - z0);
                if z < chuck_z_limit - 0.1 && !chuck_flagged {
                    self.collisions.push(CollisionEvent {
                        severity: "error".into(),
                        code: "CHUCK_COLLISION".into(),
                        operation_id: op_id.into(),
                        block_index,
                        x: r * 2.0,
                        y: 0.0,
                        z,
                        message: format!("Tool Z={z:.2} penetrated chuck limit {chuck_z_limit:.2}"),
                    });
                    chuck_flagged = true;
                }
                if !rapid_flagged && self.sample_sdf([r, 0.0, z]) < -0.5 {
                    self.collisions.push(CollisionEvent {
                        severity: "error".into(),
                        code: "RAPID_IN_STOCK".into(),
                        operation_id: op_id.into(),
                        block_index,
                        x: r * 2.0,
                        y: 0.0,
                        z,
                        message: format!(
                            "Rapid G00 move inside volumetric IPW at X(diam)={:.2}, Z={:.2}",
                            r * 2.0,
                            z
                        ),
                    });
                    rapid_flagged = true;
                }
            }
            return;
        }

        if z0.min(z1) < chuck_z_limit - 0.1 {
            self.collisions.push(CollisionEvent {
                severity: "error".into(),
                code: "CHUCK_COLLISION".into(),
                operation_id: op_id.into(),
                block_index,
                x: r1.max(0.0) * 2.0,
                y: 0.0,
                z: z0.min(z1),
                message: format!("Tool Z={:.2} penetrated chuck limit {chuck_z_limit:.2}", z0.min(z1)),
            });
        }

        self.has_turning_cut = true;
        let voxel_vol = self.dx * self.dy * self.dz;
        let is_facing_cut = !is_internal && (z1 - z0).abs() < 0.05 && (r1 - r0).abs() > 0.05;

        if is_facing_cut {
            // Facing clears material in front of the plane z >= z_cut for r >= min(r0, r1).
            let z_cut = 0.5 * (z0 + z1);
            let r_lo = r0.min(r1).max(0.0);
            let iz0 = (((z_cut - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
            for iz in iz0..self.nz {
                let z = self.z_min + iz as f64 * self.dz;
                let dz_front = z - z_cut;
                if dz_front < -self.dz {
                    continue;
                }
                let dz_f32 = dz_front as f32;
                for iy in 0..self.ny {
                    let y = self.y_min + iy as f64 * self.dy;
                    let row = (iz * self.ny + iy) * self.nx;
                    for ix in 0..self.nx {
                        let idx = row + ix;
                        let prev = self.sdf[idx];
                        if prev >= dz_f32 {
                            continue;
                        }
                        let cut_val = if r_lo <= 1e-4 {
                            dz_f32
                        } else {
                            let x = self.x_min + ix as f64 * self.dx;
                            let r = x.hypot(y);
                            dz_front.min(r - r_lo) as f32
                        };
                        if cut_val > prev {
                            if prev < 0.0 && cut_val >= 0.0 {
                                self.removed_volume_mm3 += voxel_vol;
                            }
                            self.sdf[idx] = cut_val;
                        }
                    }
                }
            }
            return;
        }

        let z_seg_lo = z0.min(z1);
        let z_seg_hi = z0.max(z1);
        let re = nose_radius.max(0.0);

        if !is_internal {
            // Precompute minimum allowed outer radius r_eff(z) along the segment envelope.
            // Tip (r_t, z_t) never cuts behind z < z_seg_lo; nose-radius arc applies on [z_t, z_t + re].
            let z_hi_eff = (z_seg_hi + re).min(self.z_max);
            let iz0 = (((z_seg_lo - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
            let iz1 = (((z_hi_eff - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;
            let mut r_limit = vec![f64::INFINITY; iz1.saturating_sub(iz0) + 1];

            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                let r_t = (r0 + t * (r1 - r0)).max(0.0);
                let z_t = z0 + t * (z1 - z0);
                let j0 = (((z_t - self.z_min) / self.dz).ceil() as isize).clamp(iz0 as isize, iz1 as isize) as usize;
                let j1 = (((z_t + re - self.z_min) / self.dz).floor() as isize).clamp(iz0 as isize, iz1 as isize) as usize;
                // Ensure the tip slice itself always records r_t if inside [iz0, iz1]
                let j_tip = (((z_t - self.z_min) / self.dz).round() as isize).clamp(iz0 as isize, iz1 as isize) as usize;
                let z_tip_slice = self.z_min + j_tip as f64 * self.dz;
                if z_tip_slice >= z_seg_lo - 1e-6 && r_t < r_limit[j_tip - iz0] {
                    r_limit[j_tip - iz0] = r_t;
                }
                for jz in j0..=j1 {
                    let z_s = self.z_min + jz as f64 * self.dz;
                    if z_s < z_t - 1e-6 {
                        continue;
                    }
                    let r_eff = if re <= 1e-4 {
                        r_t
                    } else {
                        let dz_c = (z_t + re) - z_s;
                        let under = (re * re - dz_c * dz_c).max(0.0);
                        (r_t + re - under.sqrt()).max(r_t)
                    };
                    if r_eff < r_limit[jz - iz0] {
                        r_limit[jz - iz0] = r_eff;
                    }
                }
            }

            for iz in iz0..=iz1 {
                let r_lim = r_limit[iz - iz0];
                if !r_lim.is_finite() {
                    continue;
                }
                let z = self.z_min + iz as f64 * self.dz;
                if z < z_seg_lo - 1e-6 {
                    continue;
                }
                let dz_lo = z - z_seg_lo;
                let dz_hi = z_hi_eff - z;
                let z_bound = dz_lo.min(dz_hi);
                let z_bound_f32 = z_bound as f32;
                for iy in 0..self.ny {
                    let y = self.y_min + iy as f64 * self.dy;
                    let row = (iz * self.ny + iy) * self.nx;
                    for ix in 0..self.nx {
                        let idx = row + ix;
                        let prev = self.sdf[idx];
                        if prev >= z_bound_f32 {
                            continue;
                        }
                        let x = self.x_min + ix as f64 * self.dx;
                        let r = x.hypot(y);
                        let cut_val = (r - r_lim).min(z_bound) as f32;
                        if cut_val > prev {
                            if prev < 0.0 && cut_val >= 0.0 {
                                self.removed_volume_mm3 += voxel_vol;
                            }
                            self.sdf[idx] = cut_val;
                        }
                    }
                }
            }
        } else {
            // Internal boring: removes solid stock with r <= r_cut(z) within [z_seg_lo, z_seg_hi].
            let iz0 = (((z_seg_lo - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
            let iz1 = (((z_seg_hi - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;
            let mut r_bore = vec![0.0_f64; iz1.saturating_sub(iz0) + 1];

            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                let r_t = (r0 + t * (r1 - r0)).max(0.0);
                let z_t = z0 + t * (z1 - z0);
                let jz = (((z_t - self.z_min) / self.dz).round() as isize).clamp(iz0 as isize, iz1 as isize) as usize;
                if r_t > r_bore[jz - iz0] {
                    r_bore[jz - iz0] = r_t;
                }
            }

            for iz in iz0..=iz1 {
                let r_cut = r_bore[iz - iz0];
                if r_cut <= 1e-6 {
                    continue;
                }
                let z = self.z_min + iz as f64 * self.dz;
                let z_bound = (z - z_seg_lo).min(z_seg_hi - z);
                let z_bound_f32 = z_bound as f32;
                for iy in 0..self.ny {
                    let y = self.y_min + iy as f64 * self.dy;
                    let row = (iz * self.ny + iy) * self.nx;
                    for ix in 0..self.nx {
                        let idx = row + ix;
                        let prev = self.sdf[idx];
                        if prev >= z_bound_f32 {
                            continue;
                        }
                        let x = self.x_min + ix as f64 * self.dx;
                        let r = x.hypot(y);
                        if r > r_cut + self.dx * 2.0 {
                            continue;
                        }
                        let cut_val = (r_cut - r).min(z_bound) as f32;
                        if cut_val > prev {
                            if prev < 0.0 && cut_val >= 0.0 {
                                self.removed_volume_mm3 += voxel_vol;
                            }
                            self.sdf[idx] = cut_val;
                        }
                    }
                }
            }
        }
    }

    /// Subtract an axial twist drill hole with conical point angle `tip_angle_deg` from `z_start` to `z_bottom`.
    pub fn apply_drill(
        &mut self,
        z_start: f64,
        z_bottom: f64,
        drill_radius: f64,
        tip_angle_deg: f64,
    ) {
        if drill_radius <= 1e-6 {
            return;
        }
        self.has_turning_cut = true;
        let z_hi = z_start.max(z_bottom);
        let z_lo = z_start.min(z_bottom);
        let half_rad = (tip_angle_deg.clamp(20.0, 178.0) * 0.5).to_radians();
        let sin_h = half_rad.sin().max(0.05);
        let cos_h = half_rad.cos();
        let tip_h = drill_radius / (sin_h / cos_h.max(1e-6)).max(0.05);

        let pad = drill_radius + self.dx.max(self.dy) * 1.5;
        let ix0 = (((-pad - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let ix1 = (((pad - self.x_min) / self.dx).ceil() as isize).clamp(0, self.nx as isize - 1) as usize;
        let iy0 = (((-pad - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iy1 = (((pad - self.y_min) / self.dy).ceil() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iz0 = (((z_lo - self.dz - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
        let iz1 = (((z_hi + self.dz - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;
        let voxel_vol = self.dx * self.dy * self.dz;

        for iz in iz0..=iz1 {
            let z = self.z_min + iz as f64 * self.dz;
            let dz_lo = z - z_lo;
            let dz_hi = z_hi - z;
            if dz_lo < -self.dz || dz_hi < -self.dz {
                continue;
            }
            for iy in iy0..=iy1 {
                let y = self.y_min + iy as f64 * self.dy;
                let row = (iz * self.ny + iy) * self.nx;
                for ix in ix0..=ix1 {
                    let x = self.x_min + ix as f64 * self.dx;
                    let r = x.hypot(y);
                    // Exact signed distance to drill cavity (positive inside removed hole, negative in stock)
                    let cut_val = if dz_lo < 0.0 {
                        -r.hypot(-dz_lo)
                    } else if dz_lo < tip_h {
                        (dz_lo * sin_h - r * cos_h).min(dz_hi)
                    } else {
                        (drill_radius - r).min(dz_hi)
                    } as f32;
                    let prev = self.sdf[row + ix];
                    if cut_val > prev {
                        if prev < 0.0 && cut_val >= 0.0 {
                            self.removed_volume_mm3 += voxel_vol;
                        }
                        self.sdf[row + ix] = cut_val;
                    }
                }
            }
        }
    }

    /// Apply a C-axis polar/live-tooling milling or face-engraving segment in Cartesian `(x, y, z)`.
    /// The cutter axis points along `+Z`, clearing material axially above `z` within `tool_radius`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_polar_mill_segment(
        &mut self,
        x0: f64,
        y0: f64,
        z0: f64,
        x1: f64,
        y1: f64,
        z1: f64,
        tool_radius: f64,
        is_rapid: bool,
        chuck_z_limit: f64,
        op_id: &str,
        block_index: usize,
    ) {
        if z0.min(z1) < chuck_z_limit - 0.1 {
            self.collisions.push(CollisionEvent {
                severity: "error".into(),
                code: "CHUCK_COLLISION".into(),
                operation_id: op_id.into(),
                block_index,
                x: x1,
                y: y1,
                z: z0.min(z1),
                message: format!("Live mill Z={:.2} exceeded chuck limit {chuck_z_limit:.2}", z0.min(z1)),
            });
            return;
        }
        let flute_len = (self.z_max - z0.min(z1)).max(tool_radius * 2.0 + 4.0);
        self.apply_5axis_sweep(
            ToolSweep5Axis {
                p0: [x0, y0, z0],
                axis0: [0.0, 0.0, 1.0],
                p1: [x1, y1, z1],
                axis1: [0.0, 0.0, 1.0],
                tool_radius: tool_radius.max(0.1),
                flute_length: flute_len,
                is_ball: false,
                is_rapid,
            },
            op_id,
            block_index,
        );
    }

    /// Flip the volumetric IPW 180 degrees around the Y-axis for Setup 2 IPW carry-over.
    /// Mirrors in-place across the grid center (legacy mode).
    pub fn flip_for_setup2(&mut self) {
        let mut flipped = vec![1.0_f32; self.sdf.len()];
        for iz in 0..self.nz {
            let fz = self.nz - 1 - iz;
            for iy in 0..self.ny {
                for ix in 0..self.nx {
                    let fx = self.nx - 1 - ix;
                    flipped[self.idx(fx, iy, fz)] = self.sdf[self.idx(ix, iy, iz)];
                }
            }
        }
        self.sdf = flipped;
        self.collisions.clear();
        self.recorded_sweeps.clear();
        self.flipped = true;
    }

    /// Flip the volumetric IPW 180 degrees around the Y-axis aligned to `part_z_length`:
    /// maps Setup 1 `(x, y, z)` to Setup 2 `(−x, y, −part_z_length − z)`, preserving all machined
    /// OD features, grooves, threads, hex flats, and bores/through-holes.
    pub fn flip_for_setup2_with_length(&mut self, part_z_length: f64) {
        let src = self.clone();
        let mut flipped = vec![1.0_f32; self.sdf.len()];
        for iz in 0..self.nz {
            let z_new = self.z_min + iz as f64 * self.dz;
            let z_old = -part_z_length - z_new;
            // In Setup 2 face allowance zone (0 < z_new <= stock_z_max), extrapolate Setup 1's back end
            // (preserving raw OD stock and any drilled through-bore); keep air padding outside stock.
            let sample_z = if z_new > 0.0 && z_new <= self.stock_z_max {
                z_old.max(src.stock_z_min + 0.5 * src.dz)
            } else {
                z_old
            };
            for iy in 0..self.ny {
                let y_new = self.y_min + iy as f64 * self.dy;
                let row = (iz * self.ny + iy) * self.nx;
                for ix in 0..self.nx {
                    let x_new = self.x_min + ix as f64 * self.dx;
                    let mut val = src.sample_sdf([-x_new, y_new, sample_z]);
                    if z_new > self.stock_z_max {
                        // Outside Setup 2 front face allowance -> positive distance (air)
                        val = val.max(z_new - self.stock_z_max);
                    }
                    flipped[row + ix] = val as f32;
                }
            }
        }
        self.sdf = flipped;
        self.collisions.clear();
        self.recorded_sweeps.clear();
        self.flipped = true;
    }

    pub fn current_volume_mm3(&self) -> f64 {
        let v_cell = self.dx * self.dy * self.dz;
        let inside = self.sdf.iter().filter(|&&v| v < 0.0).count();
        inside as f64 * v_cell
    }

    /// Smooth dual Surface Nets isosurface extraction at `sdf == 0.0`.
    pub fn to_mesh_arrays(&self) -> MeshData {
        let cx_n = self.nx - 1;
        let cy_n = self.ny - 1;
        let cz_n = self.nz - 1;
        let mut cell_vid = vec![u32::MAX; cx_n * cy_n * cz_n];
        let mut vertices: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        const CORNERS: [(usize, usize, usize); 8] = [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        ];

        // 1. Place one averaged dual vertex in every sign-changing cell
        for iz in 0..cz_n {
            for iy in 0..cy_n {
                for ix in 0..cx_n {
                    let mut vals = [0.0_f64; 8];
                    let mut mask = 0u8;
                    for (ci, &(ox, oy, oz)) in CORNERS.iter().enumerate() {
                        let v = self.sdf[self.idx(ix + ox, iy + oy, iz + oz)] as f64;
                        vals[ci] = v;
                        if v < 0.0 {
                            mask |= 1 << ci;
                        }
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let mut sum = [0.0_f64; 3];
                    let mut cnt = 0.0_f64;
                    for &(e0, e1) in &EDGES {
                        let v0 = vals[e0];
                        let v1 = vals[e1];
                        if (v0 < 0.0) != (v1 < 0.0) {
                            let t = (v0 / (v0 - v1)).clamp(0.0, 1.0);
                            let c0 = CORNERS[e0];
                            let c1 = CORNERS[e1];
                            sum[0] += c0.0 as f64 + t * (c1.0 as f64 - c0.0 as f64);
                            sum[1] += c0.1 as f64 + t * (c1.1 as f64 - c0.1 as f64);
                            sum[2] += c0.2 as f64 + t * (c1.2 as f64 - c0.2 as f64);
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let vid = (vertices.len() / 3) as u32;
                        let px = self.x_min + (ix as f64 + sum[0] / cnt) * self.dx;
                        let py = self.y_min + (iy as f64 + sum[1] / cnt) * self.dy;
                        let pz = self.z_min + (iz as f64 + sum[2] / cnt) * self.dz;
                        vertices.push(px as f32);
                        vertices.push(py as f32);
                        vertices.push(pz as f32);
                        cell_vid[(iz * cy_n + iy) * cx_n + ix] = vid;
                    }
                }
            }
        }

        let c_idx = |x: usize, y: usize, z: usize| -> u32 { cell_vid[(z * cy_n + y) * cx_n + x] };

        let mut emit_quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
            if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                return;
            }
            if flip {
                indices.extend_from_slice(&[a, d, c, a, c, b]);
            } else {
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        };

        // 2. Emit dual quads across interior sign-changing grid edges
        for iz in 1..cz_n {
            for iy in 1..cy_n {
                for ix in 1..cx_n {
                    let v0 = self.sdf[self.idx(ix, iy, iz)] < 0.0;
                    // X-edge (ix,iy,iz) -> (ix+1,iy,iz)
                    if ix < cx_n {
                        let vx = self.sdf[self.idx(ix + 1, iy, iz)] < 0.0;
                        if v0 != vx {
                            emit_quad(
                                c_idx(ix, iy - 1, iz - 1),
                                c_idx(ix, iy, iz - 1),
                                c_idx(ix, iy, iz),
                                c_idx(ix, iy - 1, iz),
                                !v0,
                            );
                        }
                    }
                    // Y-edge (ix,iy,iz) -> (ix,iy+1,iz)
                    if iy < cy_n {
                        let vy = self.sdf[self.idx(ix, iy + 1, iz)] < 0.0;
                        if v0 != vy {
                            emit_quad(
                                c_idx(ix - 1, iy, iz - 1),
                                c_idx(ix - 1, iy, iz),
                                c_idx(ix, iy, iz),
                                c_idx(ix, iy, iz - 1),
                                !v0,
                            );
                        }
                    }
                    // Z-edge (ix,iy,iz) -> (ix,iy,iz+1)
                    if iz < cz_n {
                        let vz = self.sdf[self.idx(ix, iy, iz + 1)] < 0.0;
                        if v0 != vz {
                            emit_quad(
                                c_idx(ix - 1, iy - 1, iz),
                                c_idx(ix, iy - 1, iz),
                                c_idx(ix, iy, iz),
                                c_idx(ix - 1, iy, iz),
                                !v0,
                            );
                        }
                    }
                }
            }
        }

        MeshData { vertices, indices }
    }

    /// Compute Gouge / In-Tolerance / Rest Stock deviation map against target CAD part vertices.
    pub fn compute_deviation_map(&self, part_vertices: &[f32], tolerance_mm: f64) -> DeviationMapReport {
        let tol = tolerance_mm.max(0.005);
        let n_verts = part_vertices.len() / 3;
        let mut colors = Vec::with_capacity(n_verts * 3);
        let mut in_tol = 0usize;
        let mut gouge_cnt = 0usize;
        let mut rest_cnt = 0usize;
        let mut max_gouge = 0.0_f64;
        let mut max_rest = 0.0_f64;

        for i in 0..n_verts {
            let p = [
                part_vertices[i * 3] as f64,
                part_vertices[i * 3 + 1] as f64,
                part_vertices[i * 3 + 2] as f64,
            ];
            // sdf < 0 => point is inside remaining stock => positive rest stock (-sdf)
            // sdf > 0 => stock was cut past target surface => negative gouge (-sdf)
            let mut err = -self.sample_sdf(p);
            if err < -tol && !self.has_turning_cut && !self.recorded_sweeps.is_empty() {
                // Re-verify voxel-flagged potential gouges analytically against recorded
                // 5-axis/3+2 cutting sweeps to eliminate coarse-grid trilinear interpolation
                // artifacts at sharp steps and off-center stock edges while keeping exact
                // sensitivity to true physical tool penetration.
                let mut min_sd = f64::INFINITY;
                for rs in &self.recorded_sweeps {
                    if rs.contains_point(p) {
                        let d = rs.signed_distance(p);
                        if d < min_sd {
                            min_sd = d;
                        }
                    }
                }
                if min_sd >= -1e-4 {
                    err = 0.0;
                } else {
                    err = min_sd;
                }
            }
            let rgb = classify_deviation_color(
                err,
                tol,
                &mut in_tol,
                &mut gouge_cnt,
                &mut rest_cnt,
                &mut max_gouge,
                &mut max_rest,
            );
            colors.extend_from_slice(&rgb);
        }

        DeviationMapReport {
            tolerance_mm: tol,
            vertex_count: n_verts,
            in_tolerance_count: in_tol,
            in_tolerance_percent: if n_verts > 0 {
                (100.0 * in_tol as f64 / n_verts as f64 * 100.0).round() / 100.0
            } else {
                100.0
            },
            gouge_count: gouge_cnt,
            rest_count: rest_cnt,
            max_gouge_mm: (max_gouge * 1000.0).round() / 1000.0,
            max_rest_mm: (max_rest * 1000.0).round() / 1000.0,
            vertex_colors: colors,
        }
    }
}

/// Compute Gouge / In-Tolerance / Rest deviation map between ANY machined stock mesh and target CAD mesh via BVH.
pub fn compute_mesh_deviation_map(
    stock_vertices: &[f32],
    stock_indices: &[u32],
    part_vertices: &[f32],
    tolerance_mm: f64,
) -> DeviationMapReport {
    let bvh = TriangleBvh::build(stock_vertices, stock_indices);
    let tol = tolerance_mm.max(0.005);
    let n_verts = part_vertices.len() / 3;
    let mut colors = Vec::with_capacity(n_verts * 3);
    let mut in_tol = 0usize;
    let mut gouge_cnt = 0usize;
    let mut rest_cnt = 0usize;
    let mut max_gouge = 0.0_f64;
    let mut max_rest = 0.0_f64;

    for i in 0..n_verts {
        let p = [
            part_vertices[i * 3] as f64,
            part_vertices[i * 3 + 1] as f64,
            part_vertices[i * 3 + 2] as f64,
        ];
        // signed > 0 means part vertex is outside stock (stock cut away => gouge)
        // signed < 0 means part vertex is inside remaining stock (rest stock remaining)
        let (_u, signed) = bvh.nearest_surface_distance(p);
        let err = -signed;
        let rgb = classify_deviation_color(
            err,
            tol,
            &mut in_tol,
            &mut gouge_cnt,
            &mut rest_cnt,
            &mut max_gouge,
            &mut max_rest,
        );
        colors.extend_from_slice(&rgb);
    }

    DeviationMapReport {
        tolerance_mm: tol,
        vertex_count: n_verts,
        in_tolerance_count: in_tol,
        in_tolerance_percent: if n_verts > 0 {
            (100.0 * in_tol as f64 / n_verts as f64 * 100.0).round() / 100.0
        } else {
            100.0
        },
        gouge_count: gouge_cnt,
        rest_count: rest_cnt,
        max_gouge_mm: (max_gouge * 1000.0).round() / 1000.0,
        max_rest_mm: (max_rest * 1000.0).round() / 1000.0,
        vertex_colors: colors,
    }
}

#[inline]
fn classify_deviation_color(
    err: f64,
    tol: f64,
    in_tol: &mut usize,
    gouge_cnt: &mut usize,
    rest_cnt: &mut usize,
    max_gouge: &mut f64,
    max_rest: &mut f64,
) -> [f32; 3] {
    if err < -tol {
        *gouge_cnt += 1;
        let g = -err;
        if g > *max_gouge {
            *max_gouge = g;
        }
        // Red (gouge intensity scaled up to 1.0 mm)
        let t = ((g - tol) / 1.0).clamp(0.0, 1.0) as f32;
        [0.95, 0.35 * (1.0 - t), 0.25 * (1.0 - t)]
    } else if err > tol {
        *rest_cnt += 1;
        if err > *max_rest {
            *max_rest = err;
        }
        // Cyan -> Deep Blue (rest stock intensity scaled up to 3.0 mm)
        let t = ((err - tol) / 3.0).clamp(0.0, 1.0) as f32;
        [0.15 * (1.0 - t), 0.75 - 0.35 * t, 0.96]
    } else {
        *in_tol += 1;
        // Emerald Green (within tolerance)
        [0.16, 0.82, 0.45]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_24_sequential_operations_ipw_precision_and_no_artifacts() {
        let mut stock = VoxelIpwStock::new_box(-35.0, 35.0, -35.0, 35.0, -25.0, 0.0, 56, 56, 36);
        let mut prev_removed = stock.removed_volume_mm3;

        // 24 sequential multi-pass cuts (roughing, semi-finish, finish & tilted 5-axis passes)
        for i in 0..24 {
            let y = -18.0 + (i as f64 % 6.0) * 7.2;
            let z = -2.0 - (i / 6) as f64 * 2.0;
            let tilt = if i >= 18 { 0.15 } else { 0.0 };
            let sweep = ToolSweep5Axis {
                p0: [-22.0, y, z],
                axis0: [tilt, 0.0, 1.0],
                p1: [22.0, y, z],
                axis1: [-tilt, 0.0, 1.0],
                tool_radius: 5.0,
                flute_length: 20.0,
                is_ball: i >= 12,
                is_rapid: false,
            };
            stock.apply_5axis_sweep(sweep, &format!("op_{i:02}"), i);
            assert!(
                stock.removed_volume_mm3 + 1e-6 >= prev_removed,
                "removed volume must be monotonic at op {i}"
            );
            prev_removed = stock.removed_volume_mm3;
        }

        assert!(stock.collisions.is_empty(), "expected 0 rapid collisions");
        assert!(stock.sdf.iter().all(|v| v.is_finite()), "NaN/Inf detected in IPW SDF");
        assert!(stock.removed_volume_mm3 > 100.0);

        // Verify cleared cavity right along one of the finished pass centers (y = 3.6, z = -6.0)
        let floor_sdf = stock.sample_sdf([0.0, 3.6, -6.0]);
        assert!(floor_sdf > 0.0, "expected cleared cavity at (0, 3.6, -6), got {floor_sdf}");

        // Exact turning finish precision check (<= 0.01 mm gouge tolerance over 20 sequential passes)
        let mut lathe = VoxelIpwStock::new_cylinder(-50.0, 0.0, 25.0, 80, 80, 48);
        for pass in 0..20 {
            let r_cut = 24.0 - pass as f64 * 0.25;
            lathe.apply_turning_segment(r_cut, 1.0, r_cut, -40.0, 0.4, false, false, -52.0, "turn", pass);
        }
        // Final target OD radius = 19.25 mm; evaluate deviation on analytical cylinder points
        let mut target_verts = Vec::new();
        for iz in 0..6 {
            let z = -8.0 - iz as f64 * 5.0;
            for k in 0..16 {
                let ang = k as f64 * std::f64::consts::TAU / 16.0;
                target_verts.push((19.25 * ang.cos()) as f32);
                target_verts.push((19.25 * ang.sin()) as f32);
                target_verts.push(z as f32);
            }
        }
        let dev = lathe.compute_deviation_map(&target_verts, 0.01);
        assert!(
            dev.max_gouge_mm <= 0.01,
            "unexpected gouge {} mm (max_rest={})",
            dev.max_gouge_mm,
            dev.max_rest_mm
        );
        assert!(lathe.sdf.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_analytic_gouge_verification_filters_coarse_voxel_artifacts_only() {
        // Coarse asymmetric-like box where dx = dy ~ 7.5 mm while part sits off-center.
        let mut stock = VoxelIpwStock::new_box(-175.0, 175.0, -175.0, 175.0, -23.0, 33.0, 56, 56, 40);
        // Cut a small 45-deg pocket near [123..127, 7.8, 30.8], leaving [120, 10, 33] ~3 mm untouched.
        stock.apply_5axis_sweep(
            ToolSweep5Axis {
                p0: [126.93, 7.83, 30.83],
                axis0: [0.0, -std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
                p1: [123.07, 7.83, 30.83],
                axis1: [0.0, -std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
                tool_radius: 1.35,
                flute_length: 26.0,
                is_ball: false,
                is_rapid: false,
            },
            "tilted_face",
            0,
        );
        // 1) Untouched vertex [120, 10, 33] must NOT report a false gouge from trilinear smearing.
        let untouched = [120.0_f32, 10.0, 33.0];
        let dev_ok = stock.compute_deviation_map(&untouched, 0.08);
        assert_eq!(dev_ok.gouge_count, 0, "unexpected false gouge: {}", dev_ok.max_gouge_mm);
        assert_eq!(dev_ok.max_gouge_mm, 0.0);

        // 2) True penetration by a cutter whose voxels intersect the grid MUST still flag precisely.
        let mut fine = VoxelIpwStock::new_box(110.0, 140.0, -5.0, 25.0, 20.0, 40.0, 40, 40, 30);
        fine.apply_5axis_sweep(
            ToolSweep5Axis {
                p0: [126.93, 7.83, 30.83],
                axis0: [0.0, -std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
                p1: [123.07, 7.83, 30.83],
                axis1: [0.0, -std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
                tool_radius: 1.35,
                flute_length: 26.0,
                is_ball: false,
                is_rapid: false,
            },
            "tilted_face",
            0,
        );
        let penetrated = [125.0_f32, 6.416, 32.244];
        let dev_bad = fine.compute_deviation_map(&penetrated, 0.08);
        assert_eq!(dev_bad.gouge_count, 1, "true gouge must be detected, got dev={dev_bad:?}");
        assert!(dev_bad.max_gouge_mm > 1.2, "expected ~1.35 mm gouge, got {}", dev_bad.max_gouge_mm);
    }

    #[test]
    fn test_voxel_ipw_lateral_rapid_g00_full_diameter() {
        for (y_pos, expect_hit) in [(22.0, true), (24.0, true), (24.9, true), (25.1, false)] {
            let mut stock = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 36, 36, 20);
            let sweep = ToolSweep5Axis {
                p0: [-15.0, y_pos, -5.0],
                axis0: [0.0, 0.0, 1.0],
                p1: [15.0, y_pos, -5.0],
                axis1: [0.0, 0.0, 1.0],
                tool_radius: 5.0,
                flute_length: 20.0,
                is_ball: false,
                is_rapid: true,
            };
            stock.apply_5axis_sweep(sweep, "lat_g00", 1);
            let has_hit = stock.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK");
            assert_eq!(has_hit, expect_hit, "VoxelIpw lateral G00 at Y={y_pos} mismatch");
        }
    }

    #[test]
    fn test_re_p0_07_voxel_ipw_diagonal_corner_and_002mm_grazing_all_grids() {
        for &(nx, ny, nz) in &[(18, 18, 12), (36, 36, 18), (80, 80, 40)] {
            // 1. Diagonal corner clip (0.080 mm penetration across corner (20, 20))
            let mut st_diag = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
            st_diag.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [16.05434, 30.90359, -0.1],
                    axis0: [0.0, 0.0, 1.0],
                    p1: [30.90359, 16.05434, -0.1],
                    axis1: [0.0, 0.0, 1.0],
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: true,
                },
                "diag_corner",
                1,
            );
            assert!(
                st_diag.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"),
                "VoxelIpw {nx}x{ny}x{nz} missed 0.08mm diagonal corner G00"
            );

            // 2. Grazing 0.020 mm edge clip at Y=24.98, Z=-0.1
            let mut st_edge = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
            st_edge.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [-35.0, 24.98, -0.1],
                    axis0: [0.0, 0.0, 1.0],
                    p1: [35.0, 24.98, -0.1],
                    axis1: [0.0, 0.0, 1.0],
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: true,
                },
                "edge_002",
                2,
            );
            assert!(
                st_edge.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"),
                "VoxelIpw {nx}x{ny}x{nz} missed 0.020mm grazing edge G00"
            );

            // 3. Safe clear pass at Y=25.05, Z=-0.1 must PASS
            let mut st_safe = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
            st_safe.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [-35.0, 25.05, -0.1],
                    axis0: [0.0, 0.0, 1.0],
                    p1: [35.0, 25.05, -0.1],
                    axis1: [0.0, 0.0, 1.0],
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: true,
                },
                "safe_edge",
                3,
            );
            assert!(
                st_safe.collisions.is_empty(),
                "VoxelIpw {nx}x{ny}x{nz} false-flagged safe Y=25.05 G00"
            );

            // 4. Freshly machined internal wall Y=15.0 (after G01 pass at Y=20, R=5):
            //    0.005 mm and 0.020 mm rapid clips MUST be caught even on coarse 18x18x12 grid,
            //    while +0.020 mm clearance at Y=20.02 MUST pass cleanly.
            for &pen_mm in &[0.005_f64, 0.020_f64] {
                let mut st_fresh = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
                st_fresh.apply_5axis_sweep(
                    ToolSweep5Axis {
                        p0: [-30.0, 20.0, -10.0],
                        axis0: [0.0, 0.0, 1.0],
                        p1: [30.0, 20.0, -10.0],
                        axis1: [0.0, 0.0, 1.0],
                        tool_radius: 5.0,
                        flute_length: 25.0,
                        is_ball: false,
                        is_rapid: false,
                    },
                    "cut_wall",
                    1,
                );
                st_fresh.apply_5axis_sweep(
                    ToolSweep5Axis {
                        p0: [-30.0, 20.0 - pen_mm, -5.0],
                        axis0: [0.0, 0.0, 1.0],
                        p1: [30.0, 20.0 - pen_mm, -5.0],
                        axis1: [0.0, 0.0, 1.0],
                        tool_radius: 5.0,
                        flute_length: 25.0,
                        is_ball: false,
                        is_rapid: true,
                    },
                    "graze_fresh",
                    2,
                );
                assert!(
                    st_fresh.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"),
                    "VoxelIpw {nx}x{ny}x{nz} missed {pen_mm}mm rapid into freshly machined wall Y=15"
                );
            }
            let mut st_fresh_ok = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
            st_fresh_ok.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [-30.0, 20.0, -10.0],
                    axis0: [0.0, 0.0, 1.0],
                    p1: [30.0, 20.0, -10.0],
                    axis1: [0.0, 0.0, 1.0],
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: false,
                },
                "cut_wall_ok",
                1,
            );
            st_fresh_ok.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [-30.0, 20.02, -5.0],
                    axis0: [0.0, 0.0, 1.0],
                    p1: [30.0, 20.02, -5.0],
                    axis1: [0.0, 0.0, 1.0],
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: true,
                },
                "clear_fresh_ok",
                2,
            );
            assert!(
                st_fresh_ok.collisions.is_empty(),
                "VoxelIpw {nx}x{ny}x{nz} false-flagged safe +0.02mm pass along freshly machined wall"
            );
        }
    }
}
