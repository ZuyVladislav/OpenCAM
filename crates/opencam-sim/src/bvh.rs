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
}
