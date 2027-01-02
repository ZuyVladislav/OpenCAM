//! Multi-threaded exact analytical 3D Drop-Cutter over `TriangleBvh`.
//!
//! Supports three industrial milling cutter profiles against arbitrary 3D triangle meshes
//! (exact face, edge, and vertex contact with double-sided triangle orientation):
//! - Ball-nose (`Ball`, radius `R`)
//! - Flat cylindrical endmill (`Flat`, radius `R`)
//! - Bull-nose / corner-radius toroidal endmill (`Bullnose`, radius `R`, corner radius `r`)
//!
//! Uses `rayon` work-stealing parallelism on native targets and falls back cleanly to
//! deterministic sequential execution on `wasm32`.

use crate::bvh::{TriangleBvh, Vec3};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

/// Analytical milling cutter profile for 3-axis drop-cutter CL-height computation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DropCutterTool {
    /// Spherical ball-nose endmill of radius `R > 0`.
    Ball { radius: f64 },
    /// Flat cylindrical endmill of radius `R > 0`.
    Flat { radius: f64 },
    /// Toroidal / corner-radius endmill of outer radius `R > 0` and corner radius `0 <= r <= R`.
    Bullnose { radius: f64, corner_radius: f64 },
}

impl DropCutterTool {
    /// Parse and validate cutter parameters from string type and radii.
    pub fn from_params(tool_type: &str, radius: f64, corner_radius: f64) -> Result<Self, String> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(format!("Invalid cutter radius: {radius} (must be finite and > 0)"));
        }
        let kind = tool_type.trim().to_ascii_lowercase();
        match kind.as_str() {
            "ball" | "ballmill" | "ball_endmill" | "spherical" => Ok(Self::Ball { radius }),
            "flat" | "endmill" | "cyl" | "cylindrical" | "flat_endmill" => Ok(Self::Flat { radius }),
            "bullnose" | "bull" | "torus" | "toroidal" | "corner_radius" => {
                if !corner_radius.is_finite() || corner_radius < 0.0 {
                    return Err(format!(
                        "Invalid bullnose corner_radius: {corner_radius} (must be finite and >= 0)"
                    ));
                }
                if corner_radius > radius + 1e-9 {
                    return Err(format!(
                        "Invalid bullnose corner_radius: {corner_radius} exceeds outer radius {radius}"
                    ));
                }
                let cr = corner_radius.clamp(0.0, radius);
                if cr <= 1e-9 {
                    Ok(Self::Flat { radius })
                } else if cr >= radius - 1e-9 {
                    Ok(Self::Ball { radius })
                } else {
                    Ok(Self::Bullnose {
                        radius,
                        corner_radius: cr,
                    })
                }
            }
            _ => Err(format!(
                "Unsupported tool_type '{tool_type}'; expected 'ball', 'flat', or 'bullnose'"
            )),
        }
    }

    #[inline]
    pub fn outer_radius(self) -> f64 {
        match self {
            Self::Ball { radius } | Self::Flat { radius } | Self::Bullnose { radius, .. } => radius,
        }
    }
}

/// High-speed analytical 3D Batch Drop-Cutter backed by `TriangleBvh`.
#[derive(Debug, Clone)]
pub struct RustBatchDropCutter {
    bvh: TriangleBvh,
}

impl RustBatchDropCutter {
    /// Build a drop-cutter acceleration structure directly from raw mesh arrays.
    pub fn from_mesh(vertices: &[f32], indices: &[u32]) -> Self {
        Self {
            bvh: TriangleBvh::build(vertices, indices),
        }
    }

    /// Wrap an existing `TriangleBvh`.
    pub fn from_bvh(bvh: TriangleBvh) -> Self {
        Self { bvh }
    }

    /// Number of valid non-degenerate triangles indexed in the BVH.
    pub fn triangle_count(&self) -> usize {
        self.bvh.triangle_count()
    }

    /// Exact analytical drop-cutter height `z_tip` at a single `(x, y)` location.
    ///
    /// Returns `z_min` safely if `(x, y)` is non-finite, the mesh is empty, or cutter radii are invalid.
    pub fn drop_point(&self, x: f64, y: f64, tool: DropCutterTool, z_min: f64) -> f64 {
        let z_floor = if z_min.is_finite() { z_min } else { -1e6 };
        if !x.is_finite() || !y.is_finite() || self.bvh.triangle_count() == 0 {
            return z_floor;
        }
        let radius = tool.outer_radius();
        if !radius.is_finite() || radius <= 0.0 {
            return z_floor;
        }

        // Normalize degenerate bullnose cases once outside the BVH loop.
        let norm_tool = match tool {
            DropCutterTool::Bullnose {
                radius,
                corner_radius,
            } => {
                if !corner_radius.is_finite() || corner_radius < 0.0 {
                    return z_floor;
                }
                let cr = corner_radius.clamp(0.0, radius);
                if cr <= 1e-9 {
                    DropCutterTool::Flat { radius }
                } else if cr >= radius - 1e-9 {
                    DropCutterTool::Ball { radius }
                } else {
                    DropCutterTool::Bullnose {
                        radius,
                        corner_radius: cr,
                    }
                }
            }
            other => other,
        };

        let mut z_best = z_floor;
        match norm_tool {
            DropCutterTool::Ball { radius: r } => {
                let r2 = r * r;
                self.bvh.traverse_xy_radius_high_z(x, y, r, &mut z_best, |a, b, c, n, zb| {
                    drop_ball_triangle(x, y, r, r2, a, b, c, n, zb);
                });
            }
            DropCutterTool::Flat { radius: r } => {
                let r2 = r * r;
                self.bvh.traverse_xy_radius_high_z(x, y, r, &mut z_best, |a, b, c, n, zb| {
                    drop_flat_triangle(x, y, r, r2, a, b, c, n, zb);
                });
            }
            DropCutterTool::Bullnose {
                radius: r,
                corner_radius: r2_tor,
            } => {
                let r1 = r - r2_tor;
                self.bvh.traverse_xy_radius_high_z(x, y, r, &mut z_best, |a, b, c, n, zb| {
                    drop_bullnose_triangle(x, y, r, r1, r2_tor, a, b, c, n, zb);
                });
            }
        }
        z_best
    }

    /// Evaluate a batch of `(x, y)` points using `rayon` on native targets and sequential fallback on `wasm32`.
    /// Rejects any non-finite (`NaN`/`Inf`) XY query coordinate instead of silently returning `z_min`.
    pub fn try_drop_cutter_batch(
        &self,
        points_xy: &[(f64, f64)],
        tool: DropCutterTool,
        z_min: f64,
    ) -> Result<Vec<f64>, String> {
        if !z_min.is_finite() {
            return Err(format!("Invalid z_min: {z_min} (must be finite)"));
        }
        for (i, &(x, y)) in points_xy.iter().enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!(
                    "Non-finite XY coordinate at index {i}: ({x}, {y}) (NaN/Inf rejected)"
                ));
            }
        }
        Ok(self.drop_cutter_batch(points_xy, tool, z_min))
    }

    /// Evaluate a batch of `(x, y)` points using `rayon` on native targets and sequential fallback on `wasm32`.
    pub fn drop_cutter_batch(
        &self,
        points_xy: &[(f64, f64)],
        tool: DropCutterTool,
        z_min: f64,
    ) -> Vec<f64> {
        if points_xy.is_empty() {
            return Vec::new();
        }
        let z_floor = if z_min.is_finite() { z_min } else { -1e6 };
        let radius = tool.outer_radius();
        if !radius.is_finite() || radius <= 0.0 || self.bvh.triangle_count() == 0 {
            return vec![z_floor; points_xy.len()];
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if points_xy.len() >= 128 {
                return points_xy
                    .par_iter()
                    .map(|&(x, y)| self.drop_point(x, y, tool, z_floor))
                    .collect();
            }
        }

        points_xy
            .iter()
            .map(|&(x, y)| self.drop_point(x, y, tool, z_floor))
            .collect()
    }
}

/// Convenience one-shot batch drop-cutter entry point (builds BVH and evaluates all XY points).
pub fn drop_cutter_batch(
    vertices: &[f32],
    indices: &[u32],
    points_xy: &[(f64, f64)],
    tool_type: &str,
    radius: f64,
    corner_radius: f64,
    z_min: f64,
) -> Result<Vec<f64>, String> {
    if !z_min.is_finite() {
        return Err(format!("Invalid z_min: {z_min} (must be finite)"));
    }
    let tool = DropCutterTool::from_params(tool_type, radius, corner_radius)?;
    let bdc = RustBatchDropCutter::from_mesh(vertices, indices);
    bdc.try_drop_cutter_batch(points_xy, tool, z_min)
}

/// 2D point-in-triangle check returning exact interpolated plane height `z(px, py)` if inside.
#[inline]
fn point_in_tri_xy_z(px: f64, py: f64, a: Vec3, b: Vec3, c: Vec3) -> Option<f64> {
    let v0x = b[0] - a[0];
    let v0y = b[1] - a[1];
    let v1x = c[0] - a[0];
    let v1y = c[1] - a[1];
    let det = v0x * v1y - v0y * v1x;
    if det.abs() <= 1e-18 {
        return None;
    }
    let dx = px - a[0];
    let dy = py - a[1];
    let inv = 1.0 / det;
    let u = (dx * v1y - dy * v1x) * inv;
    let v = (v0x * dy - v0y * dx) * inv;
    const EPS: f64 = 1e-11;
    if u >= -EPS && v >= -EPS && (u + v) <= 1.0 + EPS {
        Some(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
    } else {
        None
    }
}

#[inline]
fn upper_normal(n: Vec3) -> Vec3 {
    if n[2] < 0.0 {
        [-n[0], -n[1], -n[2]]
    } else {
        n
    }
}

// ---------------------------------------------------------------------------
// 1. Ball-Nose Cutter (Exact Face, Edge, Vertex)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[inline]
fn drop_ball_triangle(
    cx: f64,
    cy: f64,
    r: f64,
    r2: f64,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    raw_n: Vec3,
    z_best: &mut f64,
) {
    let n = upper_normal(raw_n);

    // 1. Interior facet contact (sphere tangent to triangle plane)
    if n[2] > 1e-12 {
        let cc_x = cx - r * n[0];
        let cc_y = cy - r * n[1];
        if let Some(cc_z) = point_in_tri_xy_z(cc_x, cc_y, a, b, c) {
            let z_cand = cc_z + r * (n[2] - 1.0);
            if z_cand > *z_best {
                *z_best = z_cand;
            }
        }
    }

    // 2. Vertices (sphere centered above vertex)
    for &v in &[a, b, c] {
        let dx = v[0] - cx;
        let dy = v[1] - cy;
        let d2 = dx * dx + dy * dy;
        if d2 <= r2 {
            let z_cand = v[2] + (r2 - d2).max(0.0).sqrt() - r;
            if z_cand > *z_best {
                *z_best = z_cand;
            }
        }
    }

    // 3. Edges (exact closed-form vertical line vs 3D edge-cylinder intersection)
    drop_ball_edge(cx, cy, r, r2, a, b, z_best);
    drop_ball_edge(cx, cy, r, r2, b, c, z_best);
    drop_ball_edge(cx, cy, r, r2, c, a, z_best);
}

#[inline]
fn drop_ball_edge(cx: f64, cy: f64, r: f64, r2: f64, p1: Vec3, p2: Vec3, z_best: &mut f64) {
    if p1[2].max(p2[2]) <= *z_best {
        return;
    }
    let ux = p1[0] - cx;
    let uy = p1[1] - cy;
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let dz = p2[2] - p1[2];

    let l_xy2 = dx * dx + dy * dy;
    if l_xy2 <= 1e-18 {
        // Vertical edge: optimum is always at top vertex (handled in vertex pass).
        return;
    }
    let l_xy = l_xy2.sqrt();
    let h_perp = (ux * dy - uy * dx) / l_xy;
    let r_eff2 = r2 - h_perp * h_perp;
    if r_eff2 < 0.0 {
        return;
    }

    let s0 = (ux * dx + uy * dy) / l_xy;
    let l_3d = (l_xy2 + dz * dz).sqrt();
    let r_eff = r_eff2.sqrt();
    let s_star = (dz / l_3d) * r_eff;
    let t_star = (s_star - s0) / l_xy;

    if t_star > 0.0 && t_star < 1.0 {
        let z_cand = p1[2] + t_star * dz + (l_xy / l_3d) * r_eff - r;
        if z_cand > *z_best {
            *z_best = z_cand;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Flat Cylindrical Endmill (Exact Face, Edge, Vertex)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[inline]
fn drop_flat_triangle(
    cx: f64,
    cy: f64,
    r: f64,
    r2: f64,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    raw_n: Vec3,
    z_best: &mut f64,
) {
    let n = upper_normal(raw_n);

    // 1. Interior facet contact: highest point of circle on triangle plane
    if n[2] > 1e-12 {
        let g = (n[0] * n[0] + n[1] * n[1]).sqrt();
        let (cc_x, cc_y) = if g <= 1e-12 {
            (cx, cy)
        } else {
            (cx - r * (n[0] / g), cy - r * (n[1] / g))
        };
        if let Some(cc_z) = point_in_tri_xy_z(cc_x, cc_y, a, b, c) {
            if cc_z > *z_best {
                *z_best = cc_z;
            }
        }
    }

    // 2. Vertices inside flat disk
    for &v in &[a, b, c] {
        if v[2] <= *z_best {
            continue;
        }
        let dx = v[0] - cx;
        let dy = v[1] - cy;
        if dx * dx + dy * dy <= r2 + 1e-12 {
            *z_best = v[2];
        }
    }

    // 3. Edges intersected with disk `d(t) <= R`
    drop_flat_edge(cx, cy, r2, a, b, z_best);
    drop_flat_edge(cx, cy, r2, b, c, z_best);
    drop_flat_edge(cx, cy, r2, c, a, z_best);
}

#[inline]
fn drop_flat_edge(cx: f64, cy: f64, r2: f64, p1: Vec3, p2: Vec3, z_best: &mut f64) {
    if p1[2].max(p2[2]) <= *z_best {
        return;
    }
    let ux = p1[0] - cx;
    let uy = p1[1] - cy;
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let dz = p2[2] - p1[2];

    let a_q = dx * dx + dy * dy;
    if a_q <= 1e-18 {
        return;
    }
    let b_q = ux * dx + uy * dy;
    let c_q = ux * ux + uy * uy - r2;
    let disc = b_q * b_q - a_q * c_q;
    if disc < 0.0 {
        return;
    }
    let sqrt_d = disc.sqrt();
    let t_lo = ((-b_q - sqrt_d) / a_q).max(0.0);
    let t_hi = ((-b_q + sqrt_d) / a_q).min(1.0);
    if t_lo <= t_hi {
        let t_best = if dz >= 0.0 { t_hi } else { t_lo };
        let z_cand = p1[2] + t_best * dz;
        if z_cand > *z_best {
            *z_best = z_cand;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Bull-Nose / Toroidal Endmill (Exact Face, Edge, Vertex)
// ---------------------------------------------------------------------------

#[inline]
fn eval_bullnose_height(dist: f64, z: f64, r: f64, r1: f64, r2_tor: f64) -> f64 {
    if dist <= r1 {
        z
    } else if dist <= r + 1e-12 {
        let dr = (dist - r1).min(r2_tor);
        z + (r2_tor * r2_tor - dr * dr).max(0.0).sqrt() - r2_tor
    } else {
        f64::NEG_INFINITY
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn drop_bullnose_triangle(
    cx: f64,
    cy: f64,
    r: f64,
    r1: f64,
    r2_tor: f64,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    raw_n: Vec3,
    z_best: &mut f64,
) {
    let n = upper_normal(raw_n);

    // 1. Interior facet contact (torus tangent to triangle plane)
    if n[2] > 1e-12 {
        let g = (n[0] * n[0] + n[1] * n[1]).sqrt();
        if g <= 1e-12 {
            if let Some(cc_z) = point_in_tri_xy_z(cx, cy, a, b, c) {
                if cc_z > *z_best {
                    *z_best = cc_z;
                }
            }
        } else {
            let ux = -n[0] / g;
            let uy = -n[1] / g;
            let shift = r1 + r2_tor * g;
            let cc_x = cx + shift * ux;
            let cc_y = cy + shift * uy;
            if let Some(cc_z) = point_in_tri_xy_z(cc_x, cc_y, a, b, c) {
                let z_cand = cc_z + r2_tor * (n[2] - 1.0);
                if z_cand > *z_best {
                    *z_best = z_cand;
                }
            }
        }
    }

    // 2. Vertices
    for &v in &[a, b, c] {
        if v[2] <= *z_best {
            continue;
        }
        let dist = (v[0] - cx).hypot(v[1] - cy);
        if dist <= r + 1e-12 {
            let z_cand = eval_bullnose_height(dist, v[2], r, r1, r2_tor);
            if z_cand > *z_best {
                *z_best = z_cand;
            }
        }
    }

    // 3. Edges (exact concave maximization over `d(t) <= R` via safeguarded Newton-Bisection)
    drop_bullnose_edge(cx, cy, r, r1, r2_tor, a, b, z_best);
    drop_bullnose_edge(cx, cy, r, r1, r2_tor, b, c, z_best);
    drop_bullnose_edge(cx, cy, r, r1, r2_tor, c, a, z_best);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn drop_bullnose_edge(
    cx: f64,
    cy: f64,
    r: f64,
    r1: f64,
    r2_tor: f64,
    p1: Vec3,
    p2: Vec3,
    z_best: &mut f64,
) {
    if p1[2].max(p2[2]) <= *z_best {
        return;
    }
    let ux = p1[0] - cx;
    let uy = p1[1] - cy;
    let dx = p2[0] - p1[0];
    let dy = p2[1] - p1[1];
    let dz = p2[2] - p1[2];

    let a_q = dx * dx + dy * dy;
    if a_q <= 1e-18 {
        return;
    }
    let b_q = ux * dx + uy * dy;
    let c_q = ux * ux + uy * uy - r * r;
    let disc = b_q * b_q - a_q * c_q;
    if disc < 0.0 {
        return;
    }
    let sqrt_d = disc.sqrt();
    let t_lo = ((-b_q - sqrt_d) / a_q).max(0.0);
    let t_hi = ((-b_q + sqrt_d) / a_q).min(1.0);
    if t_lo > t_hi {
        return;
    }

    let eval_t = |t: f64| -> f64 {
        let rx = ux + t * dx;
        let ry = uy + t * dy;
        eval_bullnose_height(rx.hypot(ry), p1[2] + t * dz, r, r1, r2_tor)
    };

    let z_lo = eval_t(t_lo);
    if z_lo > *z_best {
        *z_best = z_lo;
    }
    let z_hi = eval_t(t_hi);
    if z_hi > *z_best {
        *z_best = z_hi;
    }
    if t_hi - t_lo <= 1e-13 {
        return;
    }

    // Horizontal edge: closed-form minimum distance point
    if dz.abs() <= 1e-14 {
        let t_mid = (-b_q / a_q).clamp(t_lo, t_hi);
        let z_mid = eval_t(t_mid);
        if z_mid > *z_best {
            *z_best = z_mid;
        }
        return;
    }

    let l_xy = a_q.sqrt();
    let s0 = b_q / l_xy;
    let h_perp = (ux * dy - uy * dx) / l_xy;
    let h2 = h_perp * h_perp;
    let s_lo = s0 + t_lo * l_xy;
    let s_hi = s0 + t_hi * l_xy;

    // Special case: edge line passes directly through cutter axis (h_perp == 0) -> closed form
    if h_perp.abs() <= 1e-12 {
        let l_3d = l_xy.hypot(dz);
        let d_star = r1 + r2_tor * (dz.abs() / l_3d);
        let s_star = if dz > 0.0 { d_star } else { -d_star };
        if s_star > s_lo && s_star < s_hi {
            let z_cand = eval_t((s_star - s0) / l_xy);
            if z_cand > *z_best {
                *z_best = z_cand;
            }
        }
        return;
    }

    // Narrow to the strictly monotone toroidal branch where `sign(s) == sign(dz)` and `d(s) >= r1`.
    let s_r1 = if h2 < r1 * r1 {
        (r1 * r1 - h2).sqrt()
    } else {
        0.0
    };
    let s_max_abs = (r * r - h2).max(0.0).sqrt();
    let eps_rim = 1e-13 * r.max(1.0);
    let s_rim = (s_max_abs - eps_rim).max(0.0);

    let (mut lo, mut hi) = if dz > 0.0 {
        (s_lo.max(s_r1), s_hi.min(s_rim))
    } else {
        (s_lo.max(-s_rim), s_hi.min(-s_r1))
    };

    // Evaluate boundary of flat zone if it lies inside `[s_lo, s_hi]`.
    if dz > 0.0 && s_r1 > s_lo && s_r1 < s_hi {
        let z_r1 = eval_t((s_r1 - s0) / l_xy);
        if z_r1 > *z_best {
            *z_best = z_r1;
        }
    } else if dz < 0.0 && -s_r1 > s_lo && -s_r1 < s_hi {
        let z_r1 = eval_t((-s_r1 - s0) / l_xy);
        if z_r1 > *z_best {
            *z_best = z_r1;
        }
    }

    if lo >= hi {
        return;
    }

    let slope = dz / l_xy;
    let inv_r2 = 1.0 / r2_tor;

    // Derivative `g(s) = df/ds` and strictly negative second derivative `dg(s) = d2f/ds2`.
    let deriv = |s: f64| -> (f64, f64) {
        let d = (h2 + s * s).sqrt();
        let w = ((d - r1) * inv_r2).clamp(0.0, 1.0 - 1e-14);
        let one_minus_w2 = (1.0 - w * w).max(1e-28);
        let sq = one_minus_w2.sqrt();
        let s_over_d = s / d;
        let ratio = w / sq;
        let g = slope - ratio * s_over_d;
        let dg = -(s_over_d * s_over_d) / (r2_tor * one_minus_w2 * sq)
            - ratio * (h2 / (d * d * d));
        (g, dg)
    };

    let (g_lo, _) = deriv(lo);
    if g_lo <= 0.0 {
        let z_cand = eval_t((lo - s0) / l_xy);
        if z_cand > *z_best {
            *z_best = z_cand;
        }
        return;
    }
    let (g_hi, _) = deriv(hi);
    if g_hi >= 0.0 {
        let z_cand = eval_t((hi - s0) / l_xy);
        if z_cand > *z_best {
            *z_best = z_cand;
        }
        return;
    }

    let mut s = 0.5 * (lo + hi);
    let tol_s = 1e-13 * (1.0 + r);
    for _ in 0..24 {
        let (g, dg) = deriv(s);
        if g > 0.0 {
            lo = s;
        } else {
            hi = s;
        }
        if g.abs() <= 1e-12 || (hi - lo) <= tol_s {
            break;
        }
        let s_next = if dg.is_finite() && dg.abs() > 1e-18 {
            s - g / dg
        } else {
            0.5 * (lo + hi)
        };
        s = if s_next > lo && s_next < hi && s_next.is_finite() {
            s_next
        } else {
            0.5 * (lo + hi)
        };
    }

    let t_star = ((s - s0) / l_xy).clamp(t_lo, t_hi);
    let z_cand = eval_t(t_star);
    if z_cand > *z_best {
        *z_best = z_cand;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane_z_eq_x_mesh(size: f32) -> (Vec<f32>, Vec<u32>) {
        let verts = vec![
            -size, -size, -size,
             size, -size,  size,
             size,  size,  size,
            -size,  size, -size,
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        (verts, indices)
    }

    #[test]
    fn test_analytical_plane_z_eq_x_all_three_cutters() {
        let (verts, indices) = plane_z_eq_x_mesh(50.0);
        let bdc = RustBatchDropCutter::from_mesh(&verts, &indices);
        let r = 5.0_f64;
        let cr = 1.5_f64;

        // Ball cutter on Z=X at (0, 0): exact z_tip = R * (sqrt(2) - 1)
        let z_ball = bdc.drop_point(0.0, 0.0, DropCutterTool::Ball { radius: r }, -100.0);
        let exp_ball = r * (2.0_f64.sqrt() - 1.0);
        assert!(
            (z_ball - exp_ball).abs() < 1e-9,
            "Ball Z=X error: got {z_ball}, expected {exp_ball}"
        );

        // Flat cutter on Z=X at (0, 0): exact z_tip = R
        let z_flat = bdc.drop_point(0.0, 0.0, DropCutterTool::Flat { radius: r }, -100.0);
        assert!(
            (z_flat - r).abs() < 1e-9,
            "Flat Z=X error: got {z_flat}, expected {r}"
        );

        // Bullnose cutter on Z=X at (0, 0): exact z_tip = (R - r) + r * (sqrt(2) - 1)
        let z_bull = bdc.drop_point(
            0.0,
            0.0,
            DropCutterTool::Bullnose {
                radius: r,
                corner_radius: cr,
            },
            -100.0,
        );
        let exp_bull = (r - cr) + cr * (2.0_f64.sqrt() - 1.0);
        assert!(
            (z_bull - exp_bull).abs() < 1e-9,
            "Bullnose Z=X error: got {z_bull}, expected {exp_bull}"
        );
    }

    #[test]
    fn test_flipped_normal_plane_and_sloped_edge() {
        // Reverse winding (CW -> downward normal) must produce identical results
        let verts = vec![
            -30.0f32, -30.0, -30.0,
             30.0,  30.0,  30.0,
             30.0, -30.0,  30.0,
        ];
        let indices = vec![0, 1, 2];
        let bdc = RustBatchDropCutter::from_mesh(&verts, &indices);
        let r = 4.0;
        let z = bdc.drop_point(5.0, -2.0, DropCutterTool::Ball { radius: r }, -100.0);
        let exp = 5.0 + r * (2.0_f64.sqrt() - 1.0);
        assert!((z - exp).abs() < 1e-9, "got {z}, expected {exp}");

        // Bullnose edge contact on sharp 90-deg horizontal step edge at x=0, z=10
        let step_verts = vec![
            0.0f32, -20.0, 10.0,
            20.0, -20.0, 10.0,
            20.0,  20.0, 10.0,
            0.0,  20.0, 10.0,
        ];
        let step_idx = vec![0, 1, 2, 0, 2, 3];
        let step_bdc = RustBatchDropCutter::from_mesh(&step_verts, &step_idx);
        // At x = -4.0 with R=5, r=2 (R1=3): distance to edge x=0 is d=4 -> dr=1 -> z = 10 + sqrt(4-1) - 2
        let zb = step_bdc.drop_point(
            -4.0,
            0.0,
            DropCutterTool::Bullnose {
                radius: 5.0,
                corner_radius: 2.0,
            },
            0.0,
        );
        let exp_step = 10.0 + (3.0_f64).sqrt() - 2.0;
        assert!((zb - exp_step).abs() < 1e-9, "got {zb}, expected {exp_step}");
    }

    #[test]
    fn test_bullnose_skew_sloped_edge_matches_dense_sampling() {
        // Single narrow triangle whose highest edge is a skew sloped line (h_perp != 0, dz != 0)
        let verts = vec![
            -10.0f32, 2.0, 0.0,
             10.0,    2.0, 12.0,
             10.0,   12.0, 0.0,
        ];
        let indices = vec![0, 1, 2];
        let bdc = RustBatchDropCutter::from_mesh(&verts, &indices);
        let r = 6.0;
        let cr = 2.5;
        let r1 = r - cr;
        let z_exact = bdc.drop_point(
            0.0,
            0.0,
            DropCutterTool::Bullnose {
                radius: r,
                corner_radius: cr,
            },
            -50.0,
        );
        // Independent brute-force numerical check along edge (-10,2,0)->(10,2,12)
        let mut z_brute = -50.0_f64;
        for i in 0..=200_000 {
            let t = i as f64 / 200_000.0;
            let px = -10.0 + 20.0 * t;
            let py = 2.0;
            let pz = 12.0 * t;
            let d = px.hypot(py);
            if d <= r {
                let zc = eval_bullnose_height(d, pz, r, r1, cr);
                if zc > z_brute {
                    z_brute = zc;
                }
            }
        }
        assert!(
            (z_exact - z_brute).abs() < 1e-7,
            "Bullnose skew edge mismatch: exact={z_exact}, brute={z_brute}"
        );
    }

    #[test]
    fn test_nan_inf_and_invalid_radius_guards() {
        let (verts, indices) = plane_z_eq_x_mesh(20.0);
        let bdc = RustBatchDropCutter::from_mesh(&verts, &indices);
        // NEW-P1-05: Non-finite XY query coordinates MUST be rejected with Err
        for bad_pts in [
            vec![(0.0, 0.0), (f64::NAN, 0.0)],
            vec![(0.0, f64::INFINITY)],
            vec![(f64::NEG_INFINITY, 0.0)],
        ] {
            assert!(bdc
                .try_drop_cutter_batch(&bad_pts, DropCutterTool::Ball { radius: 3.0 }, -50.0)
                .is_err());
            assert!(drop_cutter_batch(&verts, &indices, &bad_pts, "ball", 3.0, 0.0, -50.0).is_err());
        }
        let ok = bdc
            .try_drop_cutter_batch(&[(0.0, 0.0)], DropCutterTool::Ball { radius: 3.0 }, -50.0)
            .unwrap();
        assert!((ok[0] - 3.0 * (2.0_f64.sqrt() - 1.0)).abs() < 1e-9);

        // Zero / negative / NaN radius -> Err via validated API, safe floor via direct call
        assert!(DropCutterTool::from_params("ball", 0.0, 0.0).is_err());
        assert!(DropCutterTool::from_params("flat", -2.0, 0.0).is_err());
        assert!(DropCutterTool::from_params("bullnose", f64::NAN, 1.0).is_err());
        assert!(DropCutterTool::from_params("bullnose", 4.0, 5.0).is_err());
        assert!(DropCutterTool::from_params("unknown", 4.0, 0.0).is_err());
        assert_eq!(
            bdc.drop_point(0.0, 0.0, DropCutterTool::Ball { radius: -1.0 }, -25.0),
            -25.0
        );
    }
}
