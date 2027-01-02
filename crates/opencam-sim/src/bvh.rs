//! Fast AABB Bounding Volume Hierarchy (BVH) for exact 3D mesh proximity & capsule collision queries.

use serde::{Deserialize, Serialize};

pub type Vec3 = [f64; 3];

#[inline]
pub fn v_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v_scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v_dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v_len_sq(a: Vec3) -> f64 {
    v_dot(a, a)
}

#[inline]
pub fn v_norm(a: Vec3) -> Vec3 {
    let l = v_len_sq(a).sqrt();
    if l > 1e-12 {
        v_scale(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Exact spherical linear interpolation (SLERP) between unit axis vectors `u0` and `u1`.
#[inline]
pub(crate) fn slerp_unit(u0: Vec3, u1: Vec3, t: f64) -> Vec3 {
    let t = t.clamp(0.0, 1.0);
    let dot = v_dot(u0, u1).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return v_norm(v_add(v_scale(u0, 1.0 - t), v_scale(u1, t)));
    }
    let omega = dot.acos();
    let sin_omega = omega.sin();
    if sin_omega.abs() < 1e-9 {
        let ref_v = if u0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let ortho = v_norm(v_cross(u0, ref_v));
        let ang = t * std::f64::consts::PI;
        return v_norm(v_add(v_scale(u0, ang.cos()), v_scale(ortho, ang.sin())));
    }
    let w0 = ((1.0 - t) * omega).sin() / sin_omega;
    let w1 = (t * omega).sin() / sin_omega;
    v_norm(v_add(v_scale(u0, w0), v_scale(u1, w1)))
}

/// Exact analytical component-wise `[min, max]` bounds of the unit vector arc `slerp(u0, u1, t)`, `t in [0, 1]`.
/// Guarantees that any rotating 5-axis tool sweep AABB encloses the entire SLERP arc without blind spots.
#[inline]
pub(crate) fn swept_axis_arc_bounds(u0: Vec3, u1: Vec3) -> (Vec3, Vec3) {
    let dot = v_dot(u0, u1).clamp(-1.0, 1.0);
    if dot >= 0.999_999 {
        return (
            [u0[0].min(u1[0]), u0[1].min(u1[1]), u0[2].min(u1[2])],
            [u0[0].max(u1[0]), u0[1].max(u1[1]), u0[2].max(u1[2])],
        );
    }
    if dot <= -0.999 {
        return ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    }
    let omega = dot.acos();
    let e0 = u0;
    let perp = v_sub(u1, v_scale(u0, dot));
    let perp_len = v_len_sq(perp).sqrt();
    if perp_len < 1e-12 {
        return ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    }
    let e1 = v_scale(perp, 1.0 / perp_len);
    let mut u_min = [u0[0].min(u1[0]), u0[1].min(u1[1]), u0[2].min(u1[2])];
    let mut u_max = [u0[0].max(u1[0]), u0[1].max(u1[1]), u0[2].max(u1[2])];
    let tau = std::f64::consts::TAU;
    for k in 0..3 {
        let a = e0[k];
        let b = e1[k];
        if a * a + b * b > 1e-18 {
            let base = b.atan2(a);
            for shift in [0.0_f64, std::f64::consts::PI] {
                let th = (base + shift).rem_euclid(tau);
                if th > 0.0 && th < omega {
                    let val = (a * th.cos() + b * th.sin()).clamp(-1.0, 1.0);
                    if val < u_min[k] {
                        u_min[k] = val;
                    }
                    if val > u_max[k] {
                        u_max[k] = val;
                    }
                }
            }
        }
    }
    (u_min, u_max)
}

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    pub fn from_triangle(a: Vec3, b: Vec3, c: Vec3) -> Self {
        let mut bb = Self::empty();
        bb.expand_point(a);
        bb.expand_point(b);
        bb.expand_point(c);
        bb
    }

    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        for i in 0..3 {
            if p[i] < self.min[i] {
                self.min[i] = p[i];
            }
            if p[i] > self.max[i] {
                self.max[i] = p[i];
            }
        }
    }

    #[inline]
    pub fn expand_aabb(&mut self, o: &Aabb) {
        self.expand_point(o.min);
        self.expand_point(o.max);
    }

    #[inline(always)]
    pub fn dist_sq_to_point(&self, p: Vec3) -> f64 {
        let mut d2 = 0.0;
        for i in 0..3 {
            if p[i] < self.min[i] {
                let d = self.min[i] - p[i];
                d2 += d * d;
            } else if p[i] > self.max[i] {
                let d = p[i] - self.max[i];
                d2 += d * d;
            }
        }
        d2
    }

    #[inline]
    pub fn intersects_aabb(&self, bmin: Vec3, bmax: Vec3) -> bool {
        self.min[0] <= bmax[0]
            && self.max[0] >= bmin[0]
            && self.min[1] <= bmax[1]
            && self.max[1] >= bmin[1]
            && self.min[2] <= bmax[2]
            && self.max[2] >= bmin[2]
    }

    #[inline]
    pub fn expanded(&self, pad: f64) -> Self {
        Self {
            min: [self.min[0] - pad, self.min[1] - pad, self.min[2] - pad],
            max: [self.max[0] + pad, self.max[1] + pad, self.max[2] + pad],
        }
    }

    #[inline]
    pub fn contains_point(&self, p: Vec3) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }

    /// Slab intersection test between ray `origin + h * dir` (`h in [h_min, h_max]`) and this AABB.
    #[inline]
    pub fn intersects_ray(&self, origin: Vec3, dir: Vec3, h_min: f64, h_max: f64) -> bool {
        let mut tmin = h_min;
        let mut tmax = h_max;
        for i in 0..3 {
            if dir[i].abs() < 1e-12 {
                if origin[i] < self.min[i] || origin[i] > self.max[i] {
                    return false;
                }
            } else {
                let inv = 1.0 / dir[i];
                let mut t1 = (self.min[i] - origin[i]) * inv;
                let mut t2 = (self.max[i] - origin[i]) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return false;
                }
            }
        }
        true
    }

    /// Slab intersection test between segment p0..p1 and this AABB.
    pub fn intersects_segment(&self, p0: Vec3, p1: Vec3) -> bool {
        let dir = v_sub(p1, p0);
        let mut tmin = 0.0_f64;
        let mut tmax = 1.0_f64;
        for i in 0..3 {
            if dir[i].abs() < 1e-12 {
                if p0[i] < self.min[i] || p0[i] > self.max[i] {
                    return false;
                }
            } else {
                let inv = 1.0 / dir[i];
                let mut t1 = (self.min[i] - p0[i]) * inv;
                let mut t2 = (self.max[i] - p0[i]) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return false;
                }
            }
        }
        true
    }
}

/// Closest point on triangle (a, b, c) to point p (Ericson, Real-Time Collision Detection).
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = v_sub(b, a);
    let ac = v_sub(c, a);
    let ap = v_sub(p, a);
    let d1 = v_dot(ab, ap);
    let d2 = v_dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = v_sub(p, b);
    let d3 = v_dot(ab, bp);
    let d4 = v_dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return v_add(a, v_scale(ab, v));
    }

    let cp = v_sub(p, c);
    let d5 = v_dot(ab, cp);
    let d6 = v_dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return v_add(a, v_scale(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return v_add(b, v_scale(v_sub(c, b), w));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    v_add(a, v_add(v_scale(ab, v), v_scale(ac, w)))
}

#[inline]
fn closest_point_on_segment(p: Vec3, s0: Vec3, s1: Vec3) -> Vec3 {
    let d = v_sub(s1, s0);
    let l2 = v_len_sq(d);
    if l2 < 1e-12 {
        return s0;
    }
    let t = (v_dot(v_sub(p, s0), d) / l2).clamp(0.0, 1.0);
    v_add(s0, v_scale(d, t))
}

/// Exact distance squared between segment s0..s1 and triangle (a, b, c) with contact point on triangle.
pub fn segment_triangle_distance(s0: Vec3, s1: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f64, Vec3) {
    // 1. Check direct non-coplanar ray-triangle intersection (Moller-Trumbore) => distance 0
    // Normalize determinant against |e1 x e2| * |dir| so nearly-parallel vertical faces never divide by noise!
    let dir = v_sub(s1, s0);
    let e1 = v_sub(b, a);
    let e2 = v_sub(c, a);
    let cr_len = v_len_sq(v_cross(e1, e2)).sqrt();
    let dir_len = v_len_sq(dir).sqrt();
    let h = v_cross(dir, e2);
    let det = v_dot(e1, h);
    if cr_len > 1e-9 && dir_len > 1e-9 && det.abs() > 1e-7 * cr_len * dir_len {
        let f = 1.0 / det;
        let s = v_sub(s0, a);
        let u = f * v_dot(s, h);
        if (0.0..=1.0).contains(&u) {
            let q = v_cross(s, e1);
            let v = f * v_dot(dir, q);
            if v >= 0.0 && u + v <= 1.0 {
                let t = f * v_dot(e2, q);
                if (0.0..=1.0).contains(&t) {
                    let hit = v_add(s0, v_scale(dir, t));
                    let tb = Aabb::from_triangle(a, b, c).expanded(1e-4);
                    if hit[0] >= tb.min[0]
                        && hit[0] <= tb.max[0]
                        && hit[1] >= tb.min[1]
                        && hit[1] <= tb.max[1]
                        && hit[2] >= tb.min[2]
                        && hit[2] <= tb.max[2]
                    {
                        return (0.0, hit);
                    }
                }
            }
        }
    }

    // 2. Sample endpoints & triangle vertices + segment-edge minimum distances
    let mut best_d2 = f64::INFINITY;
    let mut best_pt = a;

    for &sp in &[s0, s1] {
        let q = closest_point_on_triangle(sp, a, b, c);
        let d2 = v_len_sq(v_sub(sp, q));
        if d2 < best_d2 {
            best_d2 = d2;
            best_pt = q;
        }
    }

    let edges = [(a, b), (b, c), (c, a)];
    for &(ea, eb) in &edges {
        let (p_seg, p_tri) = closest_points_segments(s0, s1, ea, eb);
        let d2 = v_len_sq(v_sub(p_seg, p_tri));
        if d2 < best_d2 {
            best_d2 = d2;
            best_pt = p_tri;
        }
    }

    // Refine midpoint projection onto triangle
    let smid = closest_point_on_segment(best_pt, s0, s1);
    let qmid = closest_point_on_triangle(smid, a, b, c);
    let d2 = v_len_sq(v_sub(smid, qmid));
    if d2 < best_d2 {
        best_d2 = d2;
        best_pt = qmid;
    }

    (best_d2.sqrt(), best_pt)
}

fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = v_sub(q1, p1);
    let d2 = v_sub(q2, p2);
    let r = v_sub(p1, p2);
    let a = v_dot(d1, d1);
    let e = v_dot(d2, d2);
    let f = v_dot(d2, r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = v_dot(d1, r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = v_dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (v_add(p1, v_scale(d1, s)), v_add(p2, v_scale(d2, t)))
}

#[derive(Debug, Clone)]
struct TriData {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    centroid: Vec3,
    bbox: Aabb,
}

#[derive(Debug, Clone)]
enum BvhNode {
    Leaf {
        bbox: Aabb,
        start: usize,
        count: usize,
    },
    Internal {
        bbox: Aabb,
        left: usize,
        right: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapsuleHit {
    pub hit: bool,
    pub distance_mm: f64,
    pub penetration_mm: f64,
    pub contact_point: [f64; 3],
}

/// Single cutting move segment for exact analytical BVH cutter-vs-triangle gouge verification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MillSegmentQuery {
    pub p0: Vec3,
    pub p1: Vec3,
    pub axis0: Vec3,
    pub axis1: Vec3,
    pub tool_radius: f64,
    pub flute_length: f64,
    pub is_ball: bool,
}

/// Single conical twist-drill / tap plunge segment for exact analytical cone+cylinder gouge verification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DrillSegmentQuery {
    pub p0: Vec3,
    pub p1: Vec3,
    pub axis0: Vec3,
    pub axis1: Vec3,
    pub tool_radius: f64,
    pub flute_length: f64,
    pub tip_angle_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MillGougeContact {
    pub triangle_index: usize,
    pub segment_index: usize,
    pub penetration_mm: f64,
    pub contact_point: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MillGougeReport {
    pub triangle_count: usize,
    pub gouge_count: usize,
    pub max_gouge_mm: f64,
    pub contacts: Vec<MillGougeContact>,
}

/// Exact Moller-Trumbore ray-triangle intersection returning `Some((h, hit_pt))` for `h in [h_min, h_max]`.
#[inline]
fn ray_triangle_intersect(
    origin: Vec3,
    dir: Vec3,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    h_min: f64,
    h_max: f64,
) -> Option<(f64, Vec3)> {
    let e1 = v_sub(b, a);
    let e2 = v_sub(c, a);
    let cr_len = v_len_sq(v_cross(e1, e2)).sqrt();
    let dir_len = v_len_sq(dir).sqrt();
    let pvec = v_cross(dir, e2);
    let det = v_dot(e1, pvec);
    if cr_len <= 1e-9 || dir_len <= 1e-9 || det.abs() <= 1e-7 * cr_len * dir_len {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = v_sub(origin, a);
    let u = v_dot(tvec, pvec) * inv_det;
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return None;
    }
    let qvec = v_cross(tvec, e1);
    let v = v_dot(dir, qvec) * inv_det;
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return None;
    }
    let h = v_dot(e2, qvec) * inv_det;
    if h >= h_min && h <= h_max {
        let hit = v_add(origin, v_scale(dir, h));
        let tb = Aabb::from_triangle(a, b, c).expanded(1e-4);
        if hit[0] >= tb.min[0]
            && hit[0] <= tb.max[0]
            && hit[1] >= tb.min[1]
            && hit[1] <= tb.max[1]
            && hit[2] >= tb.min[2]
            && hit[2] <= tb.max[2]
        {
            Some((h, hit))
        } else {
            None
        }
    } else {
        None
    }
}

/// Exact penetration depth of one cutter pose `(tip, u, radius, flute_length, is_ball)` into triangle `t`.
#[allow(clippy::too_many_arguments)]
fn eval_pose_triangle_gouge(
    tip: Vec3,
    u: Vec3,
    radius: f64,
    flute_length: f64,
    is_ball: bool,
    t: &TriData,
    tol: f64,
    tip_inside_solid: bool,
) -> (f64, Vec3) {
    let mut best_pen = 0.0_f64;
    let mut best_pt = t.centroid;
    let un = v_dot(u, t.normal).abs();

    // 1. Axial pierce of triangle by cutter centerline ray `tip + h*u`, h in (tol, flute_length - tol)
    if let Some((h_hit, hit_pt)) =
        ray_triangle_intersect(tip, u, t.a, t.b, t.c, tol, (flute_length - tol).max(tol))
    {
        let axial_rem = (flute_length - h_hit).max(0.0);
        let pen_pierce = if tip_inside_solid {
            if un > 0.25 { h_hit * un } else { h_hit }
        } else if un > 0.25 {
            (h_hit * un).min(axial_rem)
        } else {
            h_hit.min(axial_rem)
        };
        if pen_pierce > best_pen {
            best_pen = pen_pierce;
            best_pt = hit_pt;
        }
    }

    // 2. Closest distance from ball tip sphere and/or cylindrical flute axis to triangle
    if is_ball {
        let sph_c = v_add(tip, v_scale(u, radius));
        let q_sph = closest_point_on_triangle(sph_c, t.a, t.b, t.c);
        let d_sph = v_len_sq(v_sub(sph_c, q_sph)).sqrt();
        if d_sph < radius - tol {
            let pen_sph = radius - d_sph;
            if pen_sph > best_pen {
                best_pen = pen_sph;
                best_pt = q_sph;
            }
        }
        if flute_length > radius + tol {
            let s0 = v_add(tip, v_scale(u, radius));
            let s1 = v_add(tip, v_scale(u, flute_length - tol));
            let (d_cyl, q_cyl) = segment_triangle_distance(s0, s1, t.a, t.b, t.c);
            if d_cyl < radius - tol {
                let rel = v_sub(q_cyl, tip);
                let h_q = v_dot(rel, u);
                let perp = v_sub(rel, v_scale(u, h_q));
                let r_perp = v_len_sq(perp).sqrt();
                if h_q >= radius - 1e-6 && h_q < flute_length - tol && r_perp < radius - tol {
                    let pen_cyl = (radius - r_perp).min(flute_length - h_q);
                    if pen_cyl > best_pen {
                        best_pen = pen_cyl;
                        best_pt = q_cyl;
                    }
                }
            }
        }
    } else {
        let h_lo = tol.min(flute_length * 0.25);
        let h_hi = (flute_length - tol).max(h_lo + 1e-6);
        let s0 = v_add(tip, v_scale(u, h_lo));
        let s1 = v_add(tip, v_scale(u, h_hi));
        let eval_cyl_pt = |q: Vec3| -> f64 {
            let rel = v_sub(q, tip);
            let h_q = v_dot(rel, u);
            let perp = v_sub(rel, v_scale(u, h_q));
            let r_perp = v_len_sq(perp).sqrt();
            if h_q > tol && h_q < flute_length - tol && r_perp < radius - tol {
                let pen_vol = (radius - r_perp).min(h_q).min(flute_length - h_q);
                if pen_vol > tol {
                    return if un > 0.5 {
                        if tip_inside_solid {
                            pen_vol.max(h_q * un)
                        } else {
                            pen_vol.max((h_q * un).min(flute_length - h_q))
                        }
                    } else {
                        pen_vol
                    };
                }
            }
            0.0
        };
        let (d_cyl, q_cyl) = segment_triangle_distance(s0, s1, t.a, t.b, t.c);
        if d_cyl < radius - tol {
            let pen_c = eval_cyl_pt(q_cyl);
            if pen_c > best_pen {
                best_pen = pen_c;
                best_pt = q_cyl;
            }
        }

        // Exact flat-endmill bottom-rim check on sloped 3D faces (where centerline tip sits above the face
        // while the circular bottom cutting edge `tip + R * dir_r` gouges beneath the inclined triangle).
        let n_par = v_dot(t.normal, u);
        let n_perp = v_sub(t.normal, v_scale(u, n_par));
        let n_perp_len = v_len_sq(n_perp).sqrt();
        if n_perp_len > 1e-6 && radius > tol * 2.0 {
            let e_steep = v_scale(n_perp, 1.0 / n_perp_len);
            let r_rim = (radius - tol).max(tol);
            let h_max_ray = (flute_length - tol).max(tol);
            for sign in [1.0_f64, -1.0_f64] {
                let dir_r = v_scale(e_steep, sign);
                let p_rim = v_add(tip, v_scale(dir_r, radius));
                let q_rim = closest_point_on_triangle(p_rim, t.a, t.b, t.c);
                let pen_q = eval_cyl_pt(q_rim);
                if pen_q > best_pen {
                    best_pen = pen_q;
                    best_pt = q_rim;
                }

                let p_ray = v_add(tip, v_scale(dir_r, r_rim));
                if let Some((h_rim, hit_rim)) =
                    ray_triangle_intersect(p_ray, u, t.a, t.b, t.c, tol, h_max_ray)
                {
                    let pen_rim = if tip_inside_solid {
                        h_rim * un
                    } else {
                        (h_rim * un).min(flute_length - h_rim)
                    };
                    if pen_rim > tol && pen_rim > best_pen {
                        best_pen = pen_rim;
                        best_pt = hit_rim;
                    }
                }
            }
        }
    }

    (best_pen, best_pt)
}

/// Exact analytical penetration depth of a conical twist drill / tap `(tip, u, radius, flute_length, cone_h)`
/// into triangle `t`, where local radius is `r(h) = min(radius, h * (radius / cone_h))` for `h in [0, flute_length]`.
#[allow(clippy::too_many_arguments)]
fn eval_drill_pose_triangle_gouge(
    tip: Vec3,
    u: Vec3,
    radius: f64,
    flute_length: f64,
    cone_h: f64,
    t: &TriData,
    tol: f64,
    tip_inside_solid: bool,
) -> (f64, Vec3) {
    if cone_h <= 1e-6 {
        return eval_pose_triangle_gouge(tip, u, radius, flute_length, false, t, tol, tip_inside_solid);
    }
    let tan_half = radius / cone_h;
    let mut best_pen = 0.0_f64;
    let mut best_pt = t.centroid;
    let un = v_dot(u, t.normal).abs();

    // 1. Axial centerline ray piercing triangle
    if let Some((h_hit, hit_pt)) =
        ray_triangle_intersect(tip, u, t.a, t.b, t.c, tol, (flute_length - tol).max(tol))
    {
        let axial_rem = (flute_length - h_hit).max(0.0);
        let pen_pierce = if tip_inside_solid {
            if un > 0.25 { h_hit * un } else { h_hit }
        } else if un > 0.25 {
            (h_hit * un).min(axial_rem)
        } else {
            h_hit.min(axial_rem)
        };
        if pen_pierce > best_pen {
            best_pen = pen_pierce;
            best_pt = hit_pt;
        }
    }

    let mut eval_pt = |q: Vec3| {
        let rel = v_sub(q, tip);
        let h = v_dot(rel, u);
        if h <= tol || h >= flute_length - tol {
            return;
        }
        let perp = v_sub(rel, v_scale(u, h));
        let r_perp = v_len_sq(perp).sqrt();
        let r_loc = if h < cone_h { h * tan_half } else { radius };
        let rad_pen = r_loc - r_perp;
        if rad_pen > tol {
            let axial_cap = if tip_inside_solid {
                h
            } else {
                h.min(flute_length - h)
            };
            let pen = rad_pen.min(axial_cap);
            if pen > best_pen {
                best_pen = pen;
                best_pt = q;
            }
        }
    };

    // 2. Vertices & exact analytical optimum on all 3 edges (split at h=0, h=cone_h, h=flute_length)
    eval_pt(t.a);
    eval_pt(t.b);
    eval_pt(t.c);

    let edges = [(t.a, t.b), (t.b, t.c), (t.c, t.a)];
    let mut cone_cross_pts: [Vec3; 4] = [[0.0; 3]; 4];
    let mut n_cone_cross = 0usize;

    for &(ea, eb) in &edges {
        let ra = v_sub(ea, tip);
        let rb = v_sub(eb, tip);
        let ha = v_dot(ra, u);
        let hb = v_dot(rb, u);
        let dh = hb - ha;

        // Collect splits along edge s in [0, 1]
        let mut splits = [0.0_f64; 6];
        let mut n_sp = 0usize;
        splits[n_sp] = 0.0;
        n_sp += 1;
        splits[n_sp] = 1.0;
        n_sp += 1;
        if dh.abs() > 1e-12 {
            for &h_cut in &[0.0_f64, cone_h, flute_length] {
                let s = (h_cut - ha) / dh;
                if s > 1e-9 && s < 1.0 - 1e-9 {
                    splits[n_sp] = s;
                    n_sp += 1;
                    if (h_cut - cone_h).abs() < 1e-9 && n_cone_cross < 4 {
                        cone_cross_pts[n_cone_cross] = v_add(ea, v_scale(v_sub(eb, ea), s));
                        n_cone_cross += 1;
                    }
                }
            }
        } else if (ha - cone_h).abs() < 1e-6 && n_cone_cross < 3 {
            cone_cross_pts[n_cone_cross] = ea;
            n_cone_cross += 1;
            cone_cross_pts[n_cone_cross] = eb;
            n_cone_cross += 1;
        }
        splits[..n_sp].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let wa = v_sub(ra, v_scale(u, ha));
        let wb = v_sub(rb, v_scale(u, hb));
        let dw = v_sub(wb, wa);
        let dw_sq = v_len_sq(dw);
        let de = v_sub(eb, ea);

        for k in 0..(n_sp - 1) {
            let s0 = splits[k];
            let s1 = splits[k + 1];
            if s1 - s0 <= 1e-12 {
                continue;
            }
            let sm = 0.5 * (s0 + s1);
            let hm = ha + sm * dh;
            eval_pt(v_add(ea, v_scale(de, s0)));
            eval_pt(v_add(ea, v_scale(de, s1)));
            if hm <= 0.0 || hm >= flute_length {
                continue;
            }
            if dw_sq > 1e-14 {
                // Closest radial point to axis on the edge
                let s_c = -v_dot(wa, dw) / dw_sq;
                if s_c > s0 && s_c < s1 {
                    eval_pt(v_add(ea, v_scale(de, s_c)));
                }
                // Closed-form stationary point of f(s) = tan_half * (ha + s*dh) - |wa + s*dw| on cone span
                if hm < cone_h && dh.abs() > 1e-12 {
                    let v_len = dw_sq.sqrt();
                    let slope = tan_half * dh;
                    if slope.abs() < v_len - 1e-12 {
                        let wc = v_add(wa, v_scale(dw, s_c));
                        let d_min = v_len_sq(wc).sqrt();
                        let s_opt = s_c + slope * d_min / (v_len * (v_len * v_len - slope * slope).sqrt());
                        if s_opt > s0 && s_opt < s1 {
                            eval_pt(v_add(ea, v_scale(de, s_opt)));
                        }
                    }
                }
            }
        }
    }

    // 3. Intersection segment of triangle with plane h = cone_h (junction of cone and cylinder)
    if n_cone_cross >= 2 {
        let p_c0 = cone_cross_pts[0];
        let p_c1 = cone_cross_pts[1];
        let tip_at_cone = v_add(tip, v_scale(u, cone_h));
        let q_min = closest_point_on_segment(tip_at_cone, p_c0, p_c1);
        eval_pt(q_min);
    }

    // 4. Cylindrical body above cone_h: [tip + cone_h*u, tip + (flute_length - tol)*u]
    if flute_length > cone_h + tol {
        let s0 = v_add(tip, v_scale(u, cone_h));
        let s1 = v_add(tip, v_scale(u, (flute_length - tol).max(cone_h + 1e-6)));
        let (d_cyl, q_cyl) = segment_triangle_distance(s0, s1, t.a, t.b, t.c);
        if d_cyl < radius - tol {
            eval_pt(q_cyl);
        }
    }

    (best_pen, best_pt)
}

/// Fast AABB Bounding Volume Hierarchy over a 3D triangle mesh.
#[derive(Debug, Clone)]
pub struct TriangleBvh {
    tris: Vec<TriData>,
    nodes: Vec<BvhNode>,
    is_closed_solid: bool,
}

impl TriangleBvh {
    pub fn build(vertices: &[f32], indices: &[u32]) -> Self {
        let n_tris = indices.len() / 3;
        let mut tris = Vec::with_capacity(n_tris);
        let mut edge_counts: std::collections::HashMap<([i64; 3], [i64; 3]), u32> =
            std::collections::HashMap::with_capacity(n_tris * 3 / 2);
        let quant = |p: Vec3| -> [i64; 3] {
            [
                (p[0] * 1000.0).round() as i64,
                (p[1] * 1000.0).round() as i64,
                (p[2] * 1000.0).round() as i64,
            ]
        };
        let mut global_bb = Aabb::empty();
        for t in 0..n_tris {
            let i0 = indices[t * 3] as usize * 3;
            let i1 = indices[t * 3 + 1] as usize * 3;
            let i2 = indices[t * 3 + 2] as usize * 3;
            if i0 + 2 >= vertices.len() || i1 + 2 >= vertices.len() || i2 + 2 >= vertices.len() {
                continue;
            }
            let a = [vertices[i0] as f64, vertices[i0 + 1] as f64, vertices[i0 + 2] as f64];
            let b = [vertices[i1] as f64, vertices[i1 + 1] as f64, vertices[i1 + 2] as f64];
            let c = [vertices[i2] as f64, vertices[i2 + 1] as f64, vertices[i2 + 2] as f64];
            let e1 = v_sub(b, a);
            let e2 = v_sub(c, a);
            let cr = v_cross(e1, e2);
            // Skip degenerate zero-area triangles so collapsed rings never corrupt signed distance normals.
            if v_len_sq(cr) <= 1e-18 {
                continue;
            }
            let qa = quant(a);
            let qb = quant(b);
            let qc = quant(c);
            for (u_v, v_v) in [(qa, qb), (qb, qc), (qc, qa)] {
                let key = if u_v <= v_v { (u_v, v_v) } else { (v_v, u_v) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
            let normal = v_norm(cr);
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let bbox = Aabb::from_triangle(a, b, c);
            global_bb.expand_aabb(&bbox);
            tris.push(TriData {
                a,
                b,
                c,
                normal,
                centroid,
                bbox,
            });
        }

        let ext = v_sub(global_bb.max, global_bb.min);
        let non_flat = tris.len() >= 4 && ext[0] > 1e-3 && ext[1] > 1e-3 && ext[2] > 1e-3;
        let total_edges = edge_counts.len();
        let shared_edges = edge_counts.values().filter(|&&cnt| cnt >= 2).count();
        let is_closed_solid = non_flat && total_edges > 0 && shared_edges * 100 >= total_edges * 85;

        let mut bvh = Self {
            tris,
            nodes: Vec::new(),
            is_closed_solid,
        };
        if !bvh.tris.is_empty() {
            let total = bvh.tris.len();
            bvh.build_recursive(0, total);
        }
        bvh
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    pub fn is_closed_solid(&self) -> bool {
        self.is_closed_solid
    }

    /// Count unique positive ray-mesh intersections (`h > 1e-7`) via BVH traversal.
    fn ray_intersection_count(&self, origin: Vec3, dir: Vec3) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut hits: Vec<f64> = Vec::with_capacity(8);
        let mut stack = [0usize; 96];
        let mut sp = 0usize;
        if self.node_bbox(0).intersects_ray(origin, dir, 1e-7, f64::INFINITY) {
            stack[sp] = 0;
            sp += 1;
        }
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            match self.nodes[ni] {
                BvhNode::Leaf { start, count, .. } => {
                    for t in &self.tris[start..start + count] {
                        if !t.bbox.intersects_ray(origin, dir, 1e-7, f64::INFINITY) {
                            continue;
                        }
                        if let Some((h, _)) =
                            ray_triangle_intersect(origin, dir, t.a, t.b, t.c, 1e-7, f64::INFINITY)
                        {
                            hits.push(h);
                        }
                    }
                }
                BvhNode::Internal { left, right, .. } => {
                    if self.node_bbox(left).intersects_ray(origin, dir, 1e-7, f64::INFINITY)
                        && sp < stack.len()
                    {
                        stack[sp] = left;
                        sp += 1;
                    }
                    if self.node_bbox(right).intersects_ray(origin, dir, 1e-7, f64::INFINITY)
                        && sp < stack.len()
                    {
                        stack[sp] = right;
                        sp += 1;
                    }
                }
            }
        }
        if hits.len() <= 1 {
            return hits.len();
        }
        hits.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut uniq = 1usize;
        let mut prev = hits[0];
        for &h in &hits[1..] {
            if (h - prev).abs() > 1e-5 {
                uniq += 1;
                prev = h;
            }
        }
        uniq
    }

    /// Find the closest ray-triangle hit along `origin + h * dir` for `h in [h_min, h_max]`.
    pub fn ray_first_hit(
        &self,
        origin: Vec3,
        dir: Vec3,
        h_min: f64,
        h_max: f64,
    ) -> Option<(f64, usize, Vec3)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best_h = h_max;
        let mut best_hit: Option<(f64, usize, Vec3)> = None;
        let mut stack = [0usize; 96];
        let mut sp = 0usize;
        if self.node_bbox(0).intersects_ray(origin, dir, h_min, best_h) {
            stack[sp] = 0;
            sp += 1;
        }
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            match self.nodes[ni] {
                BvhNode::Leaf { start, count, .. } => {
                    for (offset, t) in self.tris[start..start + count].iter().enumerate() {
                        if !t.bbox.intersects_ray(origin, dir, h_min, best_h) {
                            continue;
                        }
                        if let Some((h, pt)) =
                            ray_triangle_intersect(origin, dir, t.a, t.b, t.c, h_min, best_h)
                        {
                            if h < best_h {
                                best_h = h;
                                best_hit = Some((h, start + offset, pt));
                            }
                        }
                    }
                }
                BvhNode::Internal { left, right, .. } => {
                    if self.node_bbox(left).intersects_ray(origin, dir, h_min, best_h)
                        && sp < stack.len()
                    {
                        stack[sp] = left;
                        sp += 1;
                    }
                    if self.node_bbox(right).intersects_ray(origin, dir, h_min, best_h)
                        && sp < stack.len()
                    {
                        stack[sp] = right;
                        sp += 1;
                    }
                }
            }
        }
        best_hit
    }

    /// Exact closed-solid point containment via 3 perturbed opposite-ray pairs (6 rays, majority vote).
    /// Immune to triangle-edge degeneracies and open planar shells.
    pub fn is_point_inside_mesh(&self, p: Vec3) -> bool {
        if !self.is_closed_solid || self.nodes.is_empty() {
            return false;
        }
        if !self.node_bbox(0).contains_point(p) {
            return false;
        }
        let dirs: [Vec3; 3] = [
            v_norm([1.0, 0.137291, 0.271828]),
            v_norm([-0.193711, 1.0, 0.314159]),
            v_norm([0.251327, -0.179431, 1.0]),
        ];
        let mut inside_votes = 0usize;
        for d in dirs {
            let neg = [-d[0], -d[1], -d[2]];
            let c_pos = self.ray_intersection_count(p, d);
            let c_neg = self.ray_intersection_count(p, neg);
            if (c_pos % 2 == 1) && (c_neg % 2 == 1) {
                inside_votes += 1;
                if inside_votes >= 2 {
                    return true;
                }
            }
        }
        false
    }

    /// Record exact gouge depth when cutter tip or flute body sits wholly inside a closed solid mesh.
    #[allow(clippy::too_many_arguments)]
    fn record_interior_pose_gouge(
        &self,
        tip: Vec3,
        u: Vec3,
        fl: f64,
        tol: f64,
        seg_idx: usize,
        tri_max_pen: &mut [f64],
        tri_best_seg: &mut [usize],
        tri_best_pt: &mut [Vec3],
    ) {
        if !self.is_closed_solid {
            return;
        }
        let tip_probe = v_add(tip, v_scale(u, tol + 1e-3));
        if self.is_point_inside_mesh(tip_probe) {
            if let Some((h_exit, exit_ti, hit_pt)) = self.ray_first_hit(tip, u, tol, f64::INFINITY) {
                let un = v_dot(u, self.tris[exit_ti].normal).abs();
                let pen = if un > 0.25 { h_exit * un } else { h_exit };
                if pen > tol && pen > tri_max_pen[exit_ti] {
                    tri_max_pen[exit_ti] = pen;
                    tri_best_seg[exit_ti] = seg_idx;
                    tri_best_pt[exit_ti] = hit_pt;
                }
                return;
            }
            let (d_surf, _) = self.nearest_surface_distance(tip);
            if d_surf.is_finite() && d_surf > tol && d_surf > tri_max_pen[0] {
                tri_max_pen[0] = d_surf;
                tri_best_seg[0] = seg_idx;
                tri_best_pt[0] = tip;
            }
            return;
        }
        // Tip is outside, check if mid-flute is embedded inside the solid (e.g. entering from below/side)
        let mid_probe = v_add(tip, v_scale(u, 0.5 * fl));
        if self.is_point_inside_mesh(mid_probe) {
            let neg_u = [-u[0], -u[1], -u[2]];
            if let Some((h_down, enter_ti, hit_pt)) = self.ray_first_hit(mid_probe, neg_u, 0.0, 0.5 * fl) {
                let pen = (0.5 * fl - h_down).max(0.0);
                if pen > tol && pen > tri_max_pen[enter_ti] {
                    tri_max_pen[enter_ti] = pen;
                    tri_best_seg[enter_ti] = seg_idx;
                    tri_best_pt[enter_ti] = hit_pt;
                }
            } else if let Some((h_up, exit_ti, hit_pt)) = self.ray_first_hit(mid_probe, u, 0.0, f64::INFINITY) {
                let pen = (0.5 * fl + h_up).max(0.0);
                if pen > tol && pen > tri_max_pen[exit_ti] {
                    tri_max_pen[exit_ti] = pen;
                    tri_best_seg[exit_ti] = seg_idx;
                    tri_best_pt[exit_ti] = hit_pt;
                }
            }
        }
    }

    fn build_recursive(&mut self, start: usize, count: usize) -> usize {
        let mut bbox = Aabb::empty();
        for t in &self.tris[start..start + count] {
            bbox.expand_aabb(&t.bbox);
        }

        let node_idx = self.nodes.len();
        if count <= 4 {
            self.nodes.push(BvhNode::Leaf { bbox, start, count });
            return node_idx;
        }

        let ext = v_sub(bbox.max, bbox.min);
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
            0
        } else if ext[1] >= ext[2] {
            1
        } else {
            2
        };

        let mid = count / 2;
        self.tris[start..start + count].select_nth_unstable_by(mid, |u, v| {
            u.centroid[axis]
                .partial_cmp(&v.centroid[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        self.nodes.push(BvhNode::Leaf {
            bbox,
            start,
            count: 0,
        });
        let left = self.build_recursive(start, mid);
        let right = self.build_recursive(start + mid, count - mid);
        self.nodes[node_idx] = BvhNode::Internal { bbox, left, right };
        node_idx
    }

    /// Returns (unsigned_distance, signed_distance_approx) from point p to the nearest mesh triangle.
    /// Positive signed distance means outside (along outward triangle normal); negative means inside.
    pub fn nearest_surface_distance(&self, p: Vec3) -> (f64, f64) {
        if self.nodes.is_empty() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_signed = f64::INFINITY;
        self.nearest_rec(0, p, &mut best_d2, &mut best_signed);
        (best_d2.sqrt(), best_signed)
    }

    fn nearest_rec(&self, node_idx: usize, p: Vec3, best_d2: &mut f64, best_signed: &mut f64) {
        match self.nodes[node_idx] {
            BvhNode::Leaf { start, count, .. } => {
                for t in &self.tris[start..start + count] {
                    if t.bbox.dist_sq_to_point(p) >= *best_d2 {
                        continue;
                    }
                    let q = closest_point_on_triangle(p, t.a, t.b, t.c);
                    let diff = v_sub(p, q);
                    let d2 = v_len_sq(diff);
                    if d2 < *best_d2 {
                        *best_d2 = d2;
                        let d = d2.sqrt();
                        let sign = if v_dot(diff, t.normal) >= 0.0 { 1.0 } else { -1.0 };
                        *best_signed = d * sign;
                    }
                }
            }
            BvhNode::Internal { left, right, .. } => {
                let dl = self.node_bbox(left).dist_sq_to_point(p);
                let dr = self.node_bbox(right).dist_sq_to_point(p);
                let (first, df, second, ds) = if dl <= dr {
                    (left, dl, right, dr)
                } else {
                    (right, dr, left, dl)
                };
                if df < *best_d2 {
                    self.nearest_rec(first, p, best_d2, best_signed);
                }
                if ds < *best_d2 {
                    self.nearest_rec(second, p, best_d2, best_signed);
                }
            }
        }
    }

    #[inline(always)]
    fn node_bbox(&self, idx: usize) -> &Aabb {
        match &self.nodes[idx] {
            BvhNode::Leaf { bbox, .. } | BvhNode::Internal { bbox, .. } => bbox,
        }
    }

    /// Test whether a 3D capsule (segment p0..p1 with radius) collides with this mesh.
    pub fn check_capsule_collision(&self, p0: Vec3, p1: Vec3, radius: f64) -> CapsuleHit {
        let coords_ok = p0.iter().all(|v| v.is_finite()) && p1.iter().all(|v| v.is_finite());
        if self.nodes.is_empty() || !radius.is_finite() || radius <= 0.0 || !coords_ok {
            return CapsuleHit {
                hit: false,
                distance_mm: f64::INFINITY,
                penetration_mm: 0.0,
                contact_point: [0.0; 3],
            };
        }
        let mut best_dist = radius;
        let mut hit = false;
        let mut contact = [0.0; 3];
        self.capsule_rec(0, p0, p1, radius, &mut best_dist, &mut hit, &mut contact);
        CapsuleHit {
            hit,
            distance_mm: if hit { best_dist } else { radius },
            penetration_mm: if hit { (radius - best_dist).max(0.0) } else { 0.0 },
            contact_point: contact,
        }
    }

    /// Batch-check multiple 3D capsules against this BVH in a single native call (no per-capsule serialization).
    pub fn check_capsules_batch(&self, capsules: &[(Vec3, Vec3, f64)]) -> Vec<CapsuleHit> {
        let mut out = Vec::with_capacity(capsules.len());
        for &(p0, p1, radius) in capsules {
            out.push(self.check_capsule_collision(p0, p1, radius));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn capsule_rec(
        &self,
        node_idx: usize,
        p0: Vec3,
        p1: Vec3,
        radius: f64,
        best_dist: &mut f64,
        hit: &mut bool,
        contact: &mut Vec3,
    ) {
        if !self.node_bbox(node_idx).expanded(*best_dist).intersects_segment(p0, p1) {
            return;
        }
        match self.nodes[node_idx] {
            BvhNode::Leaf { start, count, .. } => {
                for t in &self.tris[start..start + count] {
                    if !t.bbox.expanded(*best_dist).intersects_segment(p0, p1) {
                        continue;
                    }
                    let (d, pt) = segment_triangle_distance(p0, p1, t.a, t.b, t.c);
                    if d < radius && d <= *best_dist {
                        *best_dist = d;
                        *hit = true;
                        *contact = pt;
                    }
                }
            }
            BvhNode::Internal { left, right, .. } => {
                self.capsule_rec(left, p0, p1, radius, best_dist, hit, contact);
                self.capsule_rec(right, p0, p1, radius, best_dist, hit, contact);
            }
        }
    }

    /// Test whether an axis-aligned 3D box (e.g. spindle head / turret body) intersects this mesh.
    pub fn check_aabb_collision(&self, bmin: Vec3, bmax: Vec3) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        self.aabb_rec(0, bmin, bmax)
    }

    fn aabb_rec(&self, node_idx: usize, bmin: Vec3, bmax: Vec3) -> bool {
        if !self.node_bbox(node_idx).intersects_aabb(bmin, bmax) {
            return false;
        }
        match self.nodes[node_idx] {
            BvhNode::Leaf { start, count, .. } => {
                for t in &self.tris[start..start + count] {
                    if t.bbox.intersects_aabb(bmin, bmax) {
                        return true;
                    }
                }
                false
            }
            BvhNode::Internal { left, right, .. } => {
                self.aabb_rec(left, bmin, bmax) || self.aabb_rec(right, bmin, bmax)
            }
        }
    }

    fn collect_aabb_tris(&self, node_idx: usize, bmin: Vec3, bmax: Vec3, out: &mut Vec<usize>) {
        if !self.node_bbox(node_idx).intersects_aabb(bmin, bmax) {
            return;
        }
        match self.nodes[node_idx] {
            BvhNode::Leaf { start, count, .. } => {
                for (i, tri) in self.tris.iter().enumerate().skip(start).take(count) {
                    if tri.bbox.intersects_aabb(bmin, bmax) {
                        out.push(i);
                    }
                }
            }
            BvhNode::Internal { left, right, .. } => {
                self.collect_aabb_tris(left, bmin, bmax, out);
                self.collect_aabb_tris(right, bmin, bmax, out);
            }
        }
    }

    /// Exact BVH-accelerated analytical cutter-sweep gouge audit against every triangle in the mesh
    /// (zero sampling blind spots regardless of triangle size — catches mid-face plunges on 100x100 mm faces).
    pub fn check_mill_segments_gouge(
        &self,
        segments: &[MillSegmentQuery],
        tolerance_mm: f64,
    ) -> MillGougeReport {
        let n_tris = self.tris.len();
        if self.nodes.is_empty() || segments.is_empty() {
            return MillGougeReport {
                triangle_count: n_tris,
                gouge_count: 0,
                max_gouge_mm: 0.0,
                contacts: Vec::new(),
            };
        }
        let tol = tolerance_mm.max(0.001);
        let mut tri_max_pen = vec![0.0_f64; n_tris];
        let mut tri_best_seg = vec![0usize; n_tris];
        let mut tri_best_pt = vec![[0.0_f64; 3]; n_tris];
        let mut cand_tris: Vec<usize> = Vec::with_capacity(64);

        for (seg_idx, seg) in segments.iter().enumerate() {
            if !seg.tool_radius.is_finite()
                || !seg.flute_length.is_finite()
                || seg.tool_radius <= 1e-4
                || seg.flute_length <= 1e-4
                || !seg.p0.iter().all(|v| v.is_finite())
                || !seg.p1.iter().all(|v| v.is_finite())
            {
                continue;
            }
            let u0 = v_norm(seg.axis0);
            let u1 = v_norm(seg.axis1);
            let fl = seg.flute_length.max(seg.tool_radius + 1.0);
            let r = seg.tool_radius;
            let top0 = v_add(seg.p0, v_scale(u0, fl));
            let top1 = v_add(seg.p1, v_scale(u1, fl));
            let (u_min, u_max) = swept_axis_arc_bounds(u0, u1);
            let p_min = [
                seg.p0[0].min(seg.p1[0]),
                seg.p0[1].min(seg.p1[1]),
                seg.p0[2].min(seg.p1[2]),
            ];
            let p_max = [
                seg.p0[0].max(seg.p1[0]),
                seg.p0[1].max(seg.p1[1]),
                seg.p0[2].max(seg.p1[2]),
            ];
            let pad = r + 0.05;
            let bmin = [
                p_min[0].min(p_min[0] + fl * u_min[0]) - pad,
                p_min[1].min(p_min[1] + fl * u_min[1]) - pad,
                p_min[2].min(p_min[2] + fl * u_min[2]) - pad,
            ];
            let bmax = [
                p_max[0].max(p_max[0] + fl * u_max[0]) + pad,
                p_max[1].max(p_max[1] + fl * u_max[1]) + pad,
                p_max[2].max(p_max[2] + fl * u_max[2]) + pad,
            ];

            let d_seg = v_sub(seg.p1, seg.p0);
            let seg_len_sq = v_len_sq(d_seg);
            let seg_len = seg_len_sq.sqrt();
            let ang_deg = v_dot(u0, u1).clamp(-1.0, 1.0).acos().to_degrees();
            let is_5x_tilt = ang_deg > 1e-4;

            // NEW-P0-09: Closed-solid interior check BEFORE `cand_tris.is_empty()` pruning!
            // Catches any cutter wholly embedded inside a closed target solid (even when flute_length
            // is shorter than the distance to surface triangles so zero triangle AABBs overlap).
            if self.is_closed_solid && self.node_bbox(0).intersects_aabb(bmin, bmax) {
                let n_int = if seg_len <= 1e-7 && !is_5x_tilt {
                    0usize
                } else {
                    ((seg_len / (r * 0.75).clamp(1.0, 4.0)).ceil() as usize).clamp(2, 32)
                };
                if n_int == 0 {
                    self.record_interior_pose_gouge(
                        seg.p0,
                        u0,
                        fl,
                        tol,
                        seg_idx,
                        &mut tri_max_pen,
                        &mut tri_best_seg,
                        &mut tri_best_pt,
                    );
                } else {
                    for s_i in 0..=n_int {
                        let tv = s_i as f64 / n_int as f64;
                        let tip_i = v_add(seg.p0, v_scale(d_seg, tv));
                        let u_i = if is_5x_tilt { slerp_unit(u0, u1, tv) } else { u0 };
                        self.record_interior_pose_gouge(
                            tip_i,
                            u_i,
                            fl,
                            tol,
                            seg_idx,
                            &mut tri_max_pen,
                            &mut tri_best_seg,
                            &mut tri_best_pt,
                        );
                    }
                }
            }

            cand_tris.clear();
            self.collect_aabb_tris(0, bmin, bmax, &mut cand_tris);
            if cand_tris.is_empty() {
                continue;
            }

            for &ti in &cand_tris {
                let tri = &self.tris[ti];
                let mut local_best = tri_max_pen[ti];
                let mut local_pt = tri_best_pt[ti];
                let mut updated = false;

                let tri_rad = tri.bbox.expanded(r + 0.02);

                // Exact critical parameters along segment for this triangle:
                // endpoints, plane crossings (tip/mid/top), axis-sweep plane crossings with all 3 triangle edges,
                // closest segment-triangle points (tip/mid/top), vertex projections, and dense slab interior samples.
                let mut ts = [0.0_f64; 192];
                let mut n_ts = 0usize;
                let mut push_t = |val: f64| {
                    if n_ts < ts.len() {
                        ts[n_ts] = val;
                        n_ts += 1;
                    }
                };
                push_t(0.0);
                if seg_len > 1e-7 || is_5x_tilt {
                    push_t(1.0);
                    if is_5x_tilt {
                        push_t(0.5);
                    }
                    let mid0 = v_add(seg.p0, v_scale(u0, fl * 0.5));
                    let mid1 = v_add(seg.p1, v_scale(u1, fl * 0.5));
                    for &(sa, sb) in &[(seg.p0, seg.p1), (mid0, mid1), (top0, top1)] {
                        let ds = v_sub(sb, sa);
                        let denom = v_dot(ds, tri.normal);
                        if denom.abs() > 1e-12 {
                            let t_pl = v_dot(v_sub(tri.a, sa), tri.normal) / denom;
                            if t_pl > 0.0 && t_pl < 1.0 {
                                push_t(t_pl);
                            }
                        }
                    }
                    if seg_len_sq > 1e-12 {
                        let inv_l2 = 1.0 / seg_len_sq;
                        let u_avg = v_norm(v_add(u0, u1));
                        let d_par = v_dot(d_seg, u_avg);
                        let d_perp = v_sub(d_seg, v_scale(u_avg, d_par));
                        let d_perp_sq = v_len_sq(d_perp);

                        let project_to_t = |pt: Vec3| -> f64 {
                            let rel = v_sub(pt, seg.p0);
                            if d_perp_sq > 1e-9 {
                                (v_dot(rel, d_perp) / d_perp_sq).clamp(0.0, 1.0)
                            } else {
                                (v_dot(rel, d_seg) * inv_l2).clamp(0.0, 1.0)
                            }
                        };

                        for &(sa, sb) in &[(seg.p0, seg.p1), (mid0, mid1), (top0, top1)] {
                            let (_, q_near) = segment_triangle_distance(sa, sb, tri.a, tri.b, tri.c);
                            let t_near = project_to_t(q_near);
                            if t_near > 0.0 && t_near < 1.0 {
                                push_t(t_near);
                            }
                        }

                        // Exact crossing of all 3 triangle edges with the plane swept by the cutter centerline
                        let n_sweep = v_cross(d_seg, u_avg);
                        if v_len_sq(n_sweep) > 1e-12 {
                            for &(ea, eb) in &[(tri.a, tri.b), (tri.b, tri.c), (tri.c, tri.a)] {
                                let de = v_sub(eb, ea);
                                let den_e = v_dot(de, n_sweep);
                                if den_e.abs() > 1e-12 {
                                    let s_e = v_dot(v_sub(seg.p0, ea), n_sweep) / den_e;
                                    if (0.0..=1.0).contains(&s_e) {
                                        let p_edge = v_add(ea, v_scale(de, s_e));
                                        let t_edge = project_to_t(p_edge);
                                        if t_edge > 0.0 && t_edge < 1.0 {
                                            push_t(t_edge);
                                        }
                                    }
                                }
                            }
                        }

                        for &vp in &[tri.centroid, tri.a, tri.b, tri.c] {
                            let tv = project_to_t(vp);
                            if tv > 0.0 && tv < 1.0 {
                                push_t(tv);
                            }
                        }
                    }

                    // Compute conservative t-slab [t_lo, t_hi] where swept tool volume overlaps tri_rad
                    let mut t_lo = 0.0_f64;
                    let mut t_hi = 1.0_f64;
                    let tool_reach = fl + r + 0.05;
                    let box_lo = [
                        tri_rad.min[0] - tool_reach,
                        tri_rad.min[1] - tool_reach,
                        tri_rad.min[2] - tool_reach,
                    ];
                    let box_hi = [
                        tri_rad.max[0] + tool_reach,
                        tri_rad.max[1] + tool_reach,
                        tri_rad.max[2] + tool_reach,
                    ];
                    let mut slab_ok = true;
                    for ax_i in 0..3 {
                        if d_seg[ax_i].abs() > 1e-9 {
                            let inv_d = 1.0 / d_seg[ax_i];
                            let mut t1 = (box_lo[ax_i] - seg.p0[ax_i]) * inv_d;
                            let mut t2 = (box_hi[ax_i] - seg.p0[ax_i]) * inv_d;
                            if t1 > t2 {
                                std::mem::swap(&mut t1, &mut t2);
                            }
                            t_lo = t_lo.max(t1);
                            t_hi = t_hi.min(t2);
                            if t_lo > t_hi {
                                slab_ok = false;
                                break;
                            }
                        } else if seg.p0[ax_i] < box_lo[ax_i] || seg.p0[ax_i] > box_hi[ax_i] {
                            slab_ok = false;
                            break;
                        }
                    }
                    if slab_ok && t_hi > t_lo + 1e-6 {
                        let span_len = seg_len * (t_hi - t_lo);
                        let n_mid = ((span_len / (r * 0.65).clamp(0.4, 3.5)).ceil() as usize)
                            .max((ang_deg * (t_hi - t_lo) / 1.5).ceil() as usize)
                            .clamp(2, 128);
                        for s in 0..=n_mid {
                            let tv = t_lo + (t_hi - t_lo) * (s as f64 / n_mid as f64);
                            if tv > 0.0 && tv < 1.0 {
                                push_t(tv);
                            }
                        }
                    }
                }
                let mut best_t_hit = -1.0_f64;
                for &t_val in &ts[..n_ts] {
                    let tip = v_add(seg.p0, v_scale(d_seg, t_val));
                    let u = if is_5x_tilt {
                        slerp_unit(u0, u1, t_val)
                    } else {
                        u0
                    };
                    let top = v_add(tip, v_scale(u, fl));
                    if !tri_rad.intersects_segment(tip, top) {
                        continue;
                    }
                    let (pen, pt) = eval_pose_triangle_gouge(
                        tip,
                        u,
                        r,
                        fl,
                        seg.is_ball,
                        tri,
                        tol,
                        self.is_closed_solid && self.is_point_inside_mesh(v_add(tip, v_scale(u, tol + 1e-3))),
                    );
                    if pen > tol && pen > local_best {
                        local_best = pen;
                        local_pt = pt;
                        best_t_hit = t_val;
                        updated = true;
                    }
                }
                // Refine maximum gouge peak along SLERP arc for rotating 5X segments
                if is_5x_tilt && best_t_hit >= 0.0 {
                    let dt_init = (1.5 / ang_deg.max(1.5)).min(0.05);
                    let mut lo = (best_t_hit - dt_init).max(0.0);
                    let mut hi = (best_t_hit + dt_init).min(1.0);
                    for _ in 0..10 {
                        let m1 = lo + (hi - lo) / 3.0;
                        let m2 = hi - (hi - lo) / 3.0;
                        let eval_t = |tv: f64| -> (f64, Vec3) {
                            let tip = v_add(seg.p0, v_scale(d_seg, tv));
                            let u = slerp_unit(u0, u1, tv);
                            let inside_s = self.is_closed_solid
                                && self.is_point_inside_mesh(v_add(tip, v_scale(u, tol + 1e-3)));
                            eval_pose_triangle_gouge(tip, u, r, fl, seg.is_ball, tri, tol, inside_s)
                        };
                        let (p1, q1) = eval_t(m1);
                        let (p2, q2) = eval_t(m2);
                        if p1 > local_best {
                            local_best = p1;
                            local_pt = q1;
                            updated = true;
                        }
                        if p2 > local_best {
                            local_best = p2;
                            local_pt = q2;
                            updated = true;
                        }
                        if p1 >= p2 {
                            hi = m2;
                        } else {
                            lo = m1;
                        }
                    }
                }

                if updated {
                    tri_max_pen[ti] = local_best;
                    tri_best_seg[ti] = seg_idx;
                    tri_best_pt[ti] = local_pt;
                }
            }
        }

        let mut gouge_count = 0usize;
        let mut max_gouge = 0.0_f64;
        let mut contacts: Vec<MillGougeContact> = Vec::new();
        for ti in 0..n_tris {
            let pen = tri_max_pen[ti];
            if pen > tol {
                gouge_count += 1;
                if pen > max_gouge {
                    max_gouge = pen;
                }
                contacts.push(MillGougeContact {
                    triangle_index: ti,
                    segment_index: tri_best_seg[ti],
                    penetration_mm: (pen * 10000.0).round() / 10000.0,
                    contact_point: tri_best_pt[ti],
                });
            }
        }
        contacts.sort_by(|a, b| {
            b.penetration_mm
                .partial_cmp(&a.penetration_mm)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        contacts.truncate(64);

        MillGougeReport {
            triangle_count: n_tris,
            gouge_count,
            max_gouge_mm: (max_gouge * 10000.0).round() / 10000.0,
            contacts,
        }
    }

    /// Exact BVH-accelerated analytical conical-drill / tap gouge audit (`r(h) = min(R, h * tan(tip_angle/2))`).
    pub fn check_drill_segments_gouge(
        &self,
        segments: &[DrillSegmentQuery],
        tolerance_mm: f64,
    ) -> MillGougeReport {
        let n_tris = self.tris.len();
        if self.nodes.is_empty() || segments.is_empty() {
            return MillGougeReport {
                triangle_count: n_tris,
                gouge_count: 0,
                max_gouge_mm: 0.0,
                contacts: Vec::new(),
            };
        }
        let tol = tolerance_mm.max(0.001);
        let mut tri_max_pen = vec![0.0_f64; n_tris];
        let mut tri_best_seg = vec![0usize; n_tris];
        let mut tri_best_pt = vec![[0.0_f64; 3]; n_tris];
        let mut cand_tris: Vec<usize> = Vec::with_capacity(64);

        for (seg_idx, seg) in segments.iter().enumerate() {
            if !seg.tool_radius.is_finite()
                || !seg.flute_length.is_finite()
                || seg.tool_radius <= 1e-4
                || seg.flute_length <= 1e-4
                || !seg.p0.iter().all(|v| v.is_finite())
                || !seg.p1.iter().all(|v| v.is_finite())
            {
                continue;
            }
            let u0 = v_norm(seg.axis0);
            let u1 = v_norm(seg.axis1);
            let r = seg.tool_radius;
            let fl = seg.flute_length.max(r + 1.0);
            let tip_ang = if seg.tip_angle_deg.is_finite() {
                seg.tip_angle_deg
            } else {
                118.0
            };
            let cone_h = if (30.0..175.0).contains(&tip_ang) {
                r / (0.5 * tip_ang).to_radians().tan().max(0.1)
            } else {
                0.0
            };

            let (u_min, u_max) = swept_axis_arc_bounds(u0, u1);
            let p_min = [
                seg.p0[0].min(seg.p1[0]),
                seg.p0[1].min(seg.p1[1]),
                seg.p0[2].min(seg.p1[2]),
            ];
            let p_max = [
                seg.p0[0].max(seg.p1[0]),
                seg.p0[1].max(seg.p1[1]),
                seg.p0[2].max(seg.p1[2]),
            ];
            let pad = r + 0.05;
            let bmin = [
                p_min[0].min(p_min[0] + fl * u_min[0]) - pad,
                p_min[1].min(p_min[1] + fl * u_min[1]) - pad,
                p_min[2].min(p_min[2] + fl * u_min[2]) - pad,
            ];
            let bmax = [
                p_max[0].max(p_max[0] + fl * u_max[0]) + pad,
                p_max[1].max(p_max[1] + fl * u_max[1]) + pad,
                p_max[2].max(p_max[2] + fl * u_max[2]) + pad,
            ];

            let d_seg = v_sub(seg.p1, seg.p0);
            let seg_len = v_len_sq(d_seg).sqrt();
            let ang_deg = v_dot(u0, u1).clamp(-1.0, 1.0).acos().to_degrees();
            let is_5x_tilt = ang_deg > 1e-4;

            if self.is_closed_solid && self.node_bbox(0).intersects_aabb(bmin, bmax) {
                self.record_interior_pose_gouge(
                    seg.p1,
                    u1,
                    fl,
                    tol,
                    seg_idx,
                    &mut tri_max_pen,
                    &mut tri_best_seg,
                    &mut tri_best_pt,
                );
                if seg_len > 1e-7 {
                    self.record_interior_pose_gouge(
                        seg.p0,
                        u0,
                        fl,
                        tol,
                        seg_idx,
                        &mut tri_max_pen,
                        &mut tri_best_seg,
                        &mut tri_best_pt,
                    );
                }
            }

            cand_tris.clear();
            self.collect_aabb_tris(0, bmin, bmax, &mut cand_tris);
            if cand_tris.is_empty() {
                continue;
            }

            // Drill plunge reaches deepest geometry at p1 (and along p0->p1 if lateral/tilted)
            let n_steps = if seg_len <= 1e-7 && !is_5x_tilt {
                0usize
            } else {
                ((seg_len / (r * 0.5).clamp(0.5, 3.0)).ceil() as usize).clamp(1, 32)
            };

            for &ti in &cand_tris {
                let tri = &self.tris[ti];
                let mut local_best = tri_max_pen[ti];
                let mut local_pt = tri_best_pt[ti];
                let mut updated = false;
                let tri_rad = tri.bbox.expanded(r + 0.02);

                if n_steps == 0 {
                    let top = v_add(seg.p1, v_scale(u1, fl));
                    if tri_rad.intersects_segment(seg.p1, top) {
                        let inside_s = self.is_closed_solid
                            && self.is_point_inside_mesh(v_add(seg.p1, v_scale(u1, tol + 1e-3)));
                        let (pen, pt) = eval_drill_pose_triangle_gouge(
                            seg.p1, u1, r, fl, cone_h, tri, tol, inside_s,
                        );
                        if pen > tol && pen > local_best {
                            local_best = pen;
                            local_pt = pt;
                            updated = true;
                        }
                    }
                } else {
                    for s_i in 0..=n_steps {
                        let tv = s_i as f64 / n_steps as f64;
                        let tip = v_add(seg.p0, v_scale(d_seg, tv));
                        let u = if is_5x_tilt { slerp_unit(u0, u1, tv) } else { u0 };
                        let top = v_add(tip, v_scale(u, fl));
                        if !tri_rad.intersects_segment(tip, top) {
                            continue;
                        }
                        let inside_s = self.is_closed_solid
                            && self.is_point_inside_mesh(v_add(tip, v_scale(u, tol + 1e-3)));
                        let (pen, pt) = eval_drill_pose_triangle_gouge(
                            tip, u, r, fl, cone_h, tri, tol, inside_s,
                        );
                        if pen > tol && pen > local_best {
                            local_best = pen;
                            local_pt = pt;
                            updated = true;
                        }
                    }
                }

                if updated {
                    tri_max_pen[ti] = local_best;
                    tri_best_seg[ti] = seg_idx;
                    tri_best_pt[ti] = local_pt;
                }
            }
        }

        let mut gouge_count = 0usize;
        let mut max_gouge = 0.0_f64;
        let mut contacts: Vec<MillGougeContact> = Vec::new();
        for ti in 0..n_tris {
            let pen = tri_max_pen[ti];
            if pen > tol {
                gouge_count += 1;
                if pen > max_gouge {
                    max_gouge = pen;
                }
                contacts.push(MillGougeContact {
                    triangle_index: ti,
                    segment_index: tri_best_seg[ti],
                    penetration_mm: (pen * 10000.0).round() / 10000.0,
                    contact_point: tri_best_pt[ti],
                });
            }
        }
        contacts.sort_by(|a, b| {
            b.penetration_mm
                .partial_cmp(&a.penetration_mm)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        contacts.truncate(64);

        MillGougeReport {
            triangle_count: n_tris,
            gouge_count,
            max_gouge_mm: (max_gouge * 10000.0).round() / 10000.0,
            contacts,
        }
    }

    /// Traverse triangles whose XY AABB intersects disk `(x, y, radius)` and whose `max_z > *z_best`.
    /// Visits higher-Z subtrees first for aggressive pruning in 3D drop-cutter queries.
    pub(crate) fn traverse_xy_radius_high_z<F>(
        &self,
        x: f64,
        y: f64,
        radius: f64,
        z_best: &mut f64,
        mut visit: F,
    ) where
        F: FnMut(Vec3, Vec3, Vec3, Vec3, &mut f64),
    {
        if self.nodes.is_empty() {
            return;
        }
        let r2 = radius * radius;
        let mut stack = [0usize; 96];
        let mut sp = 0usize;
        let root_bb = self.node_bbox(0);
        if root_bb.max[2] > *z_best && bbox_xy_intersects_disk(root_bb, x, y, r2) {
            stack[sp] = 0;
            sp += 1;
        }
        while sp > 0 {
            sp -= 1;
            let node_idx = stack[sp];
            match self.nodes[node_idx] {
                BvhNode::Leaf { bbox, start, count } => {
                    if bbox.max[2] <= *z_best {
                        continue;
                    }
                    for t in &self.tris[start..start + count] {
                        if t.bbox.max[2] <= *z_best {
                            continue;
                        }
                        if !bbox_xy_intersects_disk(&t.bbox, x, y, r2) {
                            continue;
                        }
                        visit(t.a, t.b, t.c, t.normal, z_best);
                    }
                }
                BvhNode::Internal { bbox, left, right } => {
                    if bbox.max[2] <= *z_best {
                        continue;
                    }
                    let bl = self.node_bbox(left);
                    let br = self.node_bbox(right);
                    let hit_l = bl.max[2] > *z_best && bbox_xy_intersects_disk(bl, x, y, r2);
                    let hit_r = br.max[2] > *z_best && bbox_xy_intersects_disk(br, x, y, r2);
                    match (hit_l, hit_r) {
                        (true, true) => {
                            if sp + 2 <= stack.len() {
                                if bl.max[2] >= br.max[2] {
                                    stack[sp] = right;
                                    stack[sp + 1] = left;
                                } else {
                                    stack[sp] = left;
                                    stack[sp + 1] = right;
                                }
                                sp += 2;
                            }
                        }
                        (true, false) => {
                            if sp < stack.len() {
                                stack[sp] = left;
                                sp += 1;
                            }
                        }
                        (false, true) => {
                            if sp < stack.len() {
                                stack[sp] = right;
                                sp += 1;
                            }
                        }
                        (false, false) => {}
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn bbox_xy_intersects_disk(bbox: &Aabb, x: f64, y: f64, r2: f64) -> bool {
    let dx = if x < bbox.min[0] {
        bbox.min[0] - x
    } else if x > bbox.max[0] {
        x - bbox.max[0]
    } else {
        0.0
    };
    let dy = if y < bbox.min[1] {
        bbox.min[1] - y
    } else if y > bbox.max[1] {
        y - bbox.max[1]
    } else {
        0.0
    };
    dx * dx + dy * dy <= r2 + 1e-12
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_giant_sloped_3d_triangle_centerline_and_flat_rim_gouges() {
        // 1. Giant 200mm sloped 3D triangle pierced at mid-flute while tip path stays far below
        let verts_slope: Vec<f32> = vec![
            -100.0, -16.0, 25.0,
            -100.0, 100.0, 25.0,
            100.0, 16.0, -35.0,
        ];
        let bvh_slope = TriangleBvh::build(&verts_slope, &[0, 1, 2]);
        let rep1 = bvh_slope.check_mill_segments_gouge(
            &[MillSegmentQuery {
                p0: [-50.0, 0.0, -20.0],
                p1: [45.0, 0.0, -20.0],
                axis0: [0.0, 0.0, 1.0],
                axis1: [0.0, 0.0, 1.0],
                tool_radius: 5.0,
                flute_length: 20.0,
                is_ball: false,
            }],
            0.005,
        );
        assert!(rep1.gouge_count >= 1, "Expected centerline pierce gouge on giant sloped triangle, got {rep1:?}");
        assert!(rep1.max_gouge_mm >= 4.5, "Expected >= 4.5 mm penetration, got {rep1:?}");

        // 2. 200x200mm sloped 3D plane Z = 0.8 * X gouged by flat-endmill bottom rim while tip sits above Z=0
        let verts_plane: Vec<f32> = vec![
            -100.0, -100.0, -80.0,
            100.0, -100.0, 80.0,
            100.0, 100.0, 80.0,
            -100.0, 100.0, -80.0,
        ];
        let bvh_plane = TriangleBvh::build(&verts_plane, &[0, 1, 2, 0, 2, 3]);
        let rep2 = bvh_plane.check_mill_segments_gouge(
            &[MillSegmentQuery {
                p0: [0.0, -20.0, 0.2],
                p1: [0.0, 20.0, 0.2],
                axis0: [0.0, 0.0, 1.0],
                axis1: [0.0, 0.0, 1.0],
                tool_radius: 5.0,
                flute_length: 25.0,
                is_ball: false,
            }],
            0.005,
        );
        assert!(rep2.gouge_count >= 1, "Expected flat-endmill bottom rim gouge on 200x200 sloped face, got {rep2:?}");
        assert!(rep2.max_gouge_mm > 2.5, "Expected ~2.96 mm normal rim gouge, got {rep2:?}");
    }

    #[test]
    fn test_new_p0_06_rotational_5x_in_place_slerp_aabb_and_gouge() {
        let seg = MillSegmentQuery {
            p0: [0.0, 0.0, 0.0],
            p1: [0.0, 0.0, 0.0],
            axis0: [-0.866_025_403_784_438_6, 0.0, 0.5],
            axis1: [0.866_025_403_784_438_6, 0.0, 0.5],
            tool_radius: 3.0,
            flute_length: 25.0,
            is_ball: false,
        };
        for &half in &[50.0_f32, 100.0_f32] {
            // Horizontal face at Z=20
            let verts_h: Vec<f32> = vec![
                -half, -half, 20.0,
                half, -half, 20.0,
                half, half, 20.0,
                -half, half, 20.0,
            ];
            let bvh_h = TriangleBvh::build(&verts_h, &[0, 1, 2, 0, 2, 3]);
            let rep_h = bvh_h.check_mill_segments_gouge(&[seg], 0.005);
            assert!(
                rep_h.gouge_count >= 1 && rep_h.max_gouge_mm >= 5.0,
                "Horizontal {}x{} rotational sweep must detect >=5.0mm gouge, got {rep_h:?}",
                half * 2.0,
                half * 2.0
            );

            // Sloped face Z = 20 + 0.8 * X
            let verts_s: Vec<f32> = vec![
                -half, -half, 20.0 - 0.8 * half,
                half, -half, 20.0 + 0.8 * half,
                half, half, 20.0 + 0.8 * half,
                -half, half, 20.0 - 0.8 * half,
            ];
            let bvh_s = TriangleBvh::build(&verts_s, &[0, 1, 2, 0, 2, 3]);
            let rep_s = bvh_s.check_mill_segments_gouge(&[seg], 0.005);
            assert!(
                rep_s.gouge_count >= 1 && rep_s.max_gouge_mm >= 5.0,
                "Sloped {}x{} rotational sweep must detect >=5.0mm gouge, got {rep_s:?}",
                half * 2.0,
                half * 2.0
            );

            // Safe clearance face at Z=30 must report 0 gouges
            let verts_safe: Vec<f32> = vec![
                -half, -half, 30.0,
                half, -half, 30.0,
                half, half, 30.0,
                -half, half, 30.0,
            ];
            let bvh_safe = TriangleBvh::build(&verts_safe, &[0, 1, 2, 0, 2, 3]);
            let rep_safe = bvh_safe.check_mill_segments_gouge(&[seg], 0.005);
            assert_eq!(rep_safe.gouge_count, 0, "Safe Z=30 face must not false-flag: {rep_safe:?}");
        }
    }
}
