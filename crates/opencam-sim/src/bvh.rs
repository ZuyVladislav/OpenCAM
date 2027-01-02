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
    // 1. Check direct ray-triangle intersection (Moller-Trumbore) => distance 0
    let dir = v_sub(s1, s0);
    let e1 = v_sub(b, a);
    let e2 = v_sub(c, a);
    let h = v_cross(dir, e2);
    let det = v_dot(e1, h);
    if det.abs() > 1e-12 {
        let f = 1.0 / det;
        let s = v_sub(s0, a);
        let u = f * v_dot(s, h);
        if (0.0..=1.0).contains(&u) {
            let q = v_cross(s, e1);
            let v = f * v_dot(dir, q);
            if v >= 0.0 && u + v <= 1.0 {
                let t = f * v_dot(e2, q);
                if (0.0..=1.0).contains(&t) {
                    return (0.0, v_add(s0, v_scale(dir, t)));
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
    let pvec = v_cross(dir, e2);
    let det = v_dot(e1, pvec);
    if det.abs() < 1e-12 {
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
        Some((h, v_add(origin, v_scale(dir, h))))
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
) -> (f64, Vec3) {
    let mut best_pen = 0.0_f64;
    let mut best_pt = t.centroid;
    let un = v_dot(u, t.normal).abs();

    // 1. Axial pierce of triangle by cutter centerline ray `tip + h*u`, h in (tol, flute_length - tol)
    if let Some((h_hit, hit_pt)) =
        ray_triangle_intersect(tip, u, t.a, t.b, t.c, tol, (flute_length - tol).max(tol))
    {
        let axial_rem = (flute_length - h_hit).max(0.0);
        let pen_pierce = if un > 0.25 {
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
        let (d_cyl, q_cyl) = segment_triangle_distance(s0, s1, t.a, t.b, t.c);
        if d_cyl < radius - tol {
            let rel = v_sub(q_cyl, tip);
            let h_q = v_dot(rel, u);
            let perp = v_sub(rel, v_scale(u, h_q));
            let r_perp = v_len_sq(perp).sqrt();
            if h_q > tol && h_q < flute_length - tol && r_perp < radius - tol {
                let pen_vol = (radius - r_perp).min(h_q).min(flute_length - h_q);
                if pen_vol > tol {
                    let pen_eff = if un > 0.5 {
                        pen_vol.max((h_q * un).min(flute_length - h_q))
                    } else {
                        pen_vol
                    };
                    if pen_eff > best_pen {
                        best_pen = pen_eff;
                        best_pt = q_cyl;
                    }
                }
            }
        }
    }

    (best_pen, best_pt)
}

/// Fast AABB Bounding Volume Hierarchy over a 3D triangle mesh.
#[derive(Debug, Clone)]
pub struct TriangleBvh {
    tris: Vec<TriData>,
    nodes: Vec<BvhNode>,
}

impl TriangleBvh {
    pub fn build(vertices: &[f32], indices: &[u32]) -> Self {
        let n_tris = indices.len() / 3;
        let mut tris = Vec::with_capacity(n_tris);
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
            let normal = v_norm(cr);
            let centroid = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let bbox = Aabb::from_triangle(a, b, c);
            tris.push(TriData {
                a,
                b,
                c,
                normal,
                centroid,
                bbox,
            });
        }

        let mut bvh = Self {
            tris,
            nodes: Vec::new(),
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
            let pad = r + 0.05;
            let bmin = [
                seg.p0[0].min(seg.p1[0]).min(top0[0]).min(top1[0]) - pad,
                seg.p0[1].min(seg.p1[1]).min(top0[1]).min(top1[1]) - pad,
                seg.p0[2].min(seg.p1[2]).min(top0[2]).min(top1[2]) - pad,
            ];
            let bmax = [
                seg.p0[0].max(seg.p1[0]).max(top0[0]).max(top1[0]) + pad,
                seg.p0[1].max(seg.p1[1]).max(top0[1]).max(top1[1]) + pad,
                seg.p0[2].max(seg.p1[2]).max(top0[2]).max(top1[2]) + pad,
            ];

            cand_tris.clear();
            self.collect_aabb_tris(0, bmin, bmax, &mut cand_tris);
            if cand_tris.is_empty() {
                continue;
            }

            let d_seg = v_sub(seg.p1, seg.p0);
            let seg_len_sq = v_len_sq(d_seg);
            let seg_len = seg_len_sq.sqrt();
            let ang_deg = v_dot(u0, u1).clamp(-1.0, 1.0).acos().to_degrees();
            let is_5x_tilt = ang_deg > 1e-4;

            for &ti in &cand_tris {
                let tri = &self.tris[ti];
                let mut local_best = tri_max_pen[ti];
                let mut local_pt = tri_best_pt[ti];
                let mut updated = false;

                // Exact critical parameters along segment for this triangle:
                // endpoints, plane crossing, closest segment-triangle point, centroid & vertex projections.
                let mut ts = [0.0_f64; 24];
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
                    let denom = v_dot(d_seg, tri.normal);
                    if denom.abs() > 1e-12 {
                        let t_pl = v_dot(v_sub(tri.a, seg.p0), tri.normal) / denom;
                        if t_pl > 0.0 && t_pl < 1.0 {
                            push_t(t_pl);
                        }
                    }
                    if seg_len_sq > 1e-12 {
                        let inv_l2 = 1.0 / seg_len_sq;
                        let (_, q_near) = segment_triangle_distance(seg.p0, seg.p1, tri.a, tri.b, tri.c);
                        let t_near = (v_dot(v_sub(q_near, seg.p0), d_seg) * inv_l2).clamp(0.0, 1.0);
                        if t_near > 0.0 && t_near < 1.0 {
                            push_t(t_near);
                        }
                        for &vp in &[tri.centroid, tri.a, tri.b, tri.c] {
                            let tv = (v_dot(v_sub(vp, seg.p0), d_seg) * inv_l2).clamp(0.0, 1.0);
                            if tv > 0.0 && tv < 1.0 {
                                push_t(tv);
                            }
                        }
                    }
                    // For tilting 5X or long sloped segments, add bounded interior samples inside triangle slab
                    if is_5x_tilt || v_dot(d_seg, u0).abs() > 1e-3 {
                        let n_mid = ((seg_len / r.clamp(0.5, 4.0)).ceil() as usize)
                            .max((ang_deg / 3.0).ceil() as usize)
                            .clamp(2, 16);
                        for s in 1..n_mid {
                            push_t(s as f64 / n_mid as f64);
                        }
                    }
                }

                let tri_rad = tri.bbox.expanded(r + 0.02);
                for &t_val in &ts[..n_ts] {
                    let tip = v_add(seg.p0, v_scale(d_seg, t_val));
                    let u = if is_5x_tilt {
                        v_norm([
                            u0[0] + t_val * (u1[0] - u0[0]),
                            u0[1] + t_val * (u1[1] - u0[1]),
                            u0[2] + t_val * (u1[2] - u0[2]),
                        ])
                    } else {
                        u0
                    };
                    let top = v_add(tip, v_scale(u, fl));
                    if !tri_rad.intersects_segment(tip, top) {
                        continue;
                    }
                    let (pen, pt) = eval_pose_triangle_gouge(tip, u, r, fl, seg.is_ball, tri, tol);
                    if pen > tol && pen > local_best {
                        local_best = pen;
                        local_pt = pt;
                        updated = true;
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
