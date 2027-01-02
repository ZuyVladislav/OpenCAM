//! Pure-Rust parametric 2D/3D B-Rep CAD kernel (`BRepSolid`, analytical primitives, `Sketch2D`,
//! `extrude`, `revolve`, affine transforms, compounds, and watertight mesh generation).

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::afr::{recognize_features, AfrReport};
use crate::error::{OpenBrepError, Result};
use crate::geometry::{chord_angle_step, Curve3D, Surface3D};
use crate::math::{Aabb3, Frame3D, Transform3D, Vec2, Vec3};
use crate::step_model::{BRepBound, BRepEdgeUse, BRepFace, BRepModel};
use crate::step_parser::StepHeader;
use crate::tessellate::{
    tessellate_model, triangulate_polygon_with_holes, TessellationOptions, TessellationResult,
};

// ============================================================================
// Watertight 3D Solid Mesh Representation (used by CSG booleans & mesh solids)
// ============================================================================

/// Watertight 3D indexed triangle mesh with per-triangle `face_id` provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolidMesh {
    pub positions: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub face_ids: Vec<u32>,
}

impl SolidMesh {
    pub fn empty() -> Self {
        Self {
            positions: Vec::new(),
            triangles: Vec::new(),
            face_ids: Vec::new(),
        }
    }

    /// Compute signed tetrahedral volume relative to the first vertex for numerical stability.
    pub fn signed_volume(&self) -> f64 {
        if self.triangles.is_empty() || self.positions.is_empty() {
            return 0.0;
        }
        let o = self.positions[0];
        let mut vol6 = 0.0_f64;
        for &[i0, i1, i2] in &self.triangles {
            let p0 = self.positions[i0 as usize].sub(o);
            let p1 = self.positions[i1 as usize].sub(o);
            let p2 = self.positions[i2 as usize].sub(o);
            vol6 += p0.dot(p1.cross(p2));
        }
        vol6 / 6.0
    }

    pub fn volume(&self) -> f64 {
        self.signed_volume().abs()
    }

    pub fn surface_area(&self) -> f64 {
        let mut area = 0.0_f64;
        for &[i0, i1, i2] in &self.triangles {
            let p0 = self.positions[i0 as usize];
            let p1 = self.positions[i1 as usize];
            let p2 = self.positions[i2 as usize];
            area += 0.5 * p1.sub(p0).cross(p2.sub(p0)).norm();
        }
        area
    }

    pub fn bbox(&self) -> Aabb3 {
        let mut aabb = Aabb3::empty();
        for &p in &self.positions {
            aabb.expand_point(p);
        }
        aabb
    }

    /// Count directed edges that do not have an exact opposing twin edge `(v, u)` (0 == watertight).
    pub fn open_edge_count(&self) -> usize {
        if self.triangles.is_empty() {
            return 0;
        }
        let mut counts: FxHashMap<(u32, u32), i32> = FxHashMap::default();
        for &[a, b, c] in &self.triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u < v {
                    *counts.entry((u, v)).or_insert(0) += 1;
                } else {
                    *counts.entry((v, u)).or_insert(0) -= 1;
                }
            }
        }
        counts.values().filter(|&&c| c != 0).count()
    }

    /// True if non-empty, every directed edge has a matching opposite edge, and volume > 0.
    pub fn is_watertight(&self) -> bool {
        !self.triangles.is_empty() && self.open_edge_count() == 0 && self.volume() > 1e-9
    }

    /// Flip triangle winding so signed volume is strictly positive.
    pub fn ensure_outward_orientation(&mut self) {
        if self.signed_volume() < 0.0 {
            for tri in &mut self.triangles {
                tri.swap(1, 2);
            }
        }
    }

    /// Weld coincident vertices within `eps` and remove degenerate / zero-area triangles.
    pub fn weld_vertices(&mut self, eps: f64) {
        let tol = eps.max(1e-9);
        let inv = 1.0 / tol;
        let mut grid: FxHashMap<(i64, i64, i64), Vec<u32>> = FxHashMap::default();
        let mut new_pos: Vec<Vec3> = Vec::with_capacity(self.positions.len());
        let mut remap: Vec<u32> = vec![0; self.positions.len()];
        let tol2 = tol * tol;

        for (idx, &p) in self.positions.iter().enumerate() {
            let cx = (p.x * inv).floor() as i64;
            let cy = (p.y * inv).floor() as i64;
            let cz = (p.z * inv).floor() as i64;
            let mut found = None;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &vi in bucket {
                                if new_pos[vi as usize].dist_sq(p) <= tol2 {
                                    found = Some(vi);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            let new_idx = if let Some(vi) = found {
                vi
            } else {
                let vi = new_pos.len() as u32;
                new_pos.push(p);
                grid.entry((cx, cy, cz)).or_default().push(vi);
                vi
            };
            remap[idx] = new_idx;
        }

        let mut new_tris = Vec::with_capacity(self.triangles.len());
        let mut new_fids = Vec::with_capacity(self.face_ids.len());
        for (ti, &[a, b, c]) in self.triangles.iter().enumerate() {
            let (na, nb, nc) = (remap[a as usize], remap[b as usize], remap[c as usize]);
            if na == nb || nb == nc || nc == na {
                continue;
            }
            let pa = new_pos[na as usize];
            let pb = new_pos[nb as usize];
            let pc = new_pos[nc as usize];
            if pb.sub(pa).cross(pc.sub(pa)).norm_sq() <= 1e-18 {
                continue;
            }
            new_tris.push([na, nb, nc]);
            new_fids.push(self.face_ids.get(ti).copied().unwrap_or(0));
        }

        self.positions = new_pos;
        self.triangles = new_tris;
        self.face_ids = new_fids;
    }

    pub fn transformed(&self, xf: &Transform3D) -> Self {
        let rev = xf.reverses_orientation();
        let positions = self.positions.iter().map(|&p| xf.transform_point(p)).collect();
        let triangles = self
            .triangles
            .iter()
            .map(|&[a, b, c]| if rev { [a, c, b] } else { [a, b, c] })
            .collect();
        Self {
            positions,
            triangles,
            face_ids: self.face_ids.clone(),
        }
    }

    /// Merge another `SolidMesh` into `self` with offset face IDs.
    pub fn append(&mut self, other: &SolidMesh) {
        let v_off = self.positions.len() as u32;
        let f_off = self.face_ids.iter().copied().max().map_or(0, |m| m + 1);
        self.positions.extend_from_slice(&other.positions);
        for (ti, &[a, b, c]) in other.triangles.iter().enumerate() {
            self.triangles.push([a + v_off, b + v_off, c + v_off]);
            self.face_ids
                .push(other.face_ids.get(ti).copied().unwrap_or(0) + f_off);
        }
    }
}

// ============================================================================
// Parametric 2D Sketch (`Sketch2D`, `Contour2D`, `Segment2D`)
// ============================================================================

/// Exact 2D curve segment in a `Contour2D`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Segment2D {
    Line {
        p0: Vec2,
        p1: Vec2,
    },
    Arc {
        center: Vec2,
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        ccw: bool,
    },
}

impl Segment2D {
    pub fn start_point(&self) -> Vec2 {
        match *self {
            Self::Line { p0, .. } => p0,
            Self::Arc {
                center,
                radius,
                start_angle,
                ..
            } => {
                let (s, c) = start_angle.sin_cos();
                Vec2::new(center.x + radius * c, center.y + radius * s)
            }
        }
    }

    pub fn end_point(&self) -> Vec2 {
        match *self {
            Self::Line { p1, .. } => p1,
            Self::Arc {
                center,
                radius,
                end_angle,
                ..
            } => {
                let (s, c) = end_angle.sin_cos();
                Vec2::new(center.x + radius * c, center.y + radius * s)
            }
        }
    }

    pub fn reversed(&self) -> Self {
        match *self {
            Self::Line { p0, p1 } => Self::Line { p0: p1, p1: p0 },
            Self::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                ccw,
            } => Self::Arc {
                center,
                radius,
                start_angle: end_angle,
                end_angle: start_angle,
                ccw: !ccw,
            },
        }
    }

    /// Sample points along this segment (including start, excluding final duplicate if desired).
    pub fn sample_points(&self, chord_tol: f64) -> Vec<Vec2> {
        match *self {
            Self::Line { p0, p1 } => vec![p0, p1],
            Self::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                ccw,
            } => {
                let sweep = arc_sweep(start_angle, end_angle, ccw);
                let step = chord_angle_step(radius, chord_tol);
                let n = ((sweep.abs() / step).ceil() as usize).clamp(4, 96);
                (0..=n)
                    .map(|k| {
                        let a = start_angle + sweep * (k as f64 / n as f64);
                        let (s, c) = a.sin_cos();
                        Vec2::new(center.x + radius * c, center.y + radius * s)
                    })
                    .collect()
            }
        }
    }
}

fn arc_sweep(start_angle: f64, end_angle: f64, ccw: bool) -> f64 {
    let raw = end_angle - start_angle;
    if raw.abs() >= TAU - 1e-6 {
        return if ccw { TAU } else { -TAU };
    }
    if ccw {
        let mut d = raw.rem_euclid(TAU);
        if d < 1e-7 {
            d = TAU;
        }
        d
    } else {
        let mut d = (-raw).rem_euclid(TAU);
        if d < 1e-7 {
            d = TAU;
        }
        -d
    }
}

/// Closed 2D contour made of exact `Line` and `Arc` segments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Contour2D {
    pub segments: Vec<Segment2D>,
}

impl Contour2D {
    pub fn new(segments: Vec<Segment2D>) -> Self {
        Self { segments }
    }

    /// Build a closed polygonal contour from 2D points.
    pub fn from_points(pts: &[Vec2]) -> Result<Self> {
        let mut clean: Vec<Vec2> = Vec::with_capacity(pts.len());
        for &p in pts {
            if !p.is_finite() {
                return Err(OpenBrepError::GeometryError(
                    "non-finite 2D point in contour".into(),
                ));
            }
            if clean.last().is_none_or(|&q| q.dist(p) > 1e-7) {
                clean.push(p);
            }
        }
        while clean.len() > 2 && clean[0].dist(*clean.last().unwrap_or(&clean[0])) <= 1e-7 {
            clean.pop();
        }
        if clean.len() < 3 {
            return Err(OpenBrepError::GeometryError(
                "polygon contour requires at least 3 distinct vertices".into(),
            ));
        }
        let mut segs = Vec::with_capacity(clean.len());
        for i in 0..clean.len() {
            segs.push(Segment2D::Line {
                p0: clean[i],
                p1: clean[(i + 1) % clean.len()],
            });
        }
        Ok(Self { segments: segs })
    }

    /// Build a closed circle contour (represented as a single 360° analytical `Arc`).
    pub fn circle(cx: f64, cy: f64, radius: f64) -> Result<Self> {
        if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 1e-6 {
            return Err(OpenBrepError::GeometryError(
                "circle radius must be positive and finite".into(),
            ));
        }
        Ok(Self {
            segments: vec![Segment2D::Arc {
                center: Vec2::new(cx, cy),
                radius,
                start_angle: 0.0,
                end_angle: TAU,
                ccw: true,
            }],
        })
    }

    /// Build a centered rectangle with optional uniform corner fillet (`corner_fillet`) or chamfer (`corner_chamfer`).
    pub fn rectangle(
        cx: f64,
        cy: f64,
        width: f64,
        height: f64,
        corner_fillet: f64,
        corner_chamfer: f64,
    ) -> Result<Self> {
        if !width.is_finite() || !height.is_finite() || width <= 1e-6 || height <= 1e-6 {
            return Err(OpenBrepError::GeometryError(
                "rectangle width and height must be positive".into(),
            ));
        }
        let hw = 0.5 * width;
        let hh = 0.5 * height;
        let cf = corner_fillet.max(0.0);
        let ch = corner_chamfer.max(0.0);
        let max_c = hw.min(hh) * 0.499;
        if cf > 1e-6 {
            if cf > max_c {
                return Err(OpenBrepError::GeometryError(
                    "rectangle corner_fillet exceeds half of minimum side".into(),
                ));
            }
            let mut segs = Vec::with_capacity(8);
            // Bottom edge -> BR arc -> Right edge -> TR arc -> Top edge -> TL arc -> Left edge -> BL arc
            if hw - cf > 1e-7 {
                segs.push(Segment2D::Line {
                    p0: Vec2::new(cx - hw + cf, cy - hh),
                    p1: Vec2::new(cx + hw - cf, cy - hh),
                });
            }
            segs.push(Segment2D::Arc {
                center: Vec2::new(cx + hw - cf, cy - hh + cf),
                radius: cf,
                start_angle: -FRAC_PI_2,
                end_angle: 0.0,
                ccw: true,
            });
            if hh - cf > 1e-7 {
                segs.push(Segment2D::Line {
                    p0: Vec2::new(cx + hw, cy - hh + cf),
                    p1: Vec2::new(cx + hw, cy + hh - cf),
                });
            }
            segs.push(Segment2D::Arc {
                center: Vec2::new(cx + hw - cf, cy + hh - cf),
                radius: cf,
                start_angle: 0.0,
                end_angle: FRAC_PI_2,
                ccw: true,
            });
            if hw - cf > 1e-7 {
                segs.push(Segment2D::Line {
                    p0: Vec2::new(cx + hw - cf, cy + hh),
                    p1: Vec2::new(cx - hw + cf, cy + hh),
                });
            }
            segs.push(Segment2D::Arc {
                center: Vec2::new(cx - hw + cf, cy + hh - cf),
                radius: cf,
                start_angle: FRAC_PI_2,
                end_angle: PI,
                ccw: true,
            });
            if hh - cf > 1e-7 {
                segs.push(Segment2D::Line {
                    p0: Vec2::new(cx - hw, cy + hh - cf),
                    p1: Vec2::new(cx - hw, cy - hh + cf),
                });
            }
            segs.push(Segment2D::Arc {
                center: Vec2::new(cx - hw + cf, cy - hh + cf),
                radius: cf,
                start_angle: PI,
                end_angle: 1.5 * PI,
                ccw: true,
            });
            return Ok(Self { segments: segs });
        }
        if ch > 1e-6 {
            if ch > max_c {
                return Err(OpenBrepError::GeometryError(
                    "rectangle corner_chamfer exceeds half of minimum side".into(),
                ));
            }
            return Self::from_points(&[
                Vec2::new(cx - hw + ch, cy - hh),
                Vec2::new(cx + hw - ch, cy - hh),
                Vec2::new(cx + hw, cy - hh + ch),
                Vec2::new(cx + hw, cy + hh - ch),
                Vec2::new(cx + hw - ch, cy + hh),
                Vec2::new(cx - hw + ch, cy + hh),
                Vec2::new(cx - hw, cy + hh - ch),
                Vec2::new(cx - hw, cy - hh + ch),
            ]);
        }
        Self::from_points(&[
            Vec2::new(cx - hw, cy - hh),
            Vec2::new(cx + hw, cy - hh),
            Vec2::new(cx + hw, cy + hh),
            Vec2::new(cx - hw, cy + hh),
        ])
    }

    /// Build a stadium/obround slot along X (`width >= height`) with exact semicircular end arcs.
    pub fn slot(cx: f64, cy: f64, width: f64, height: f64) -> Result<Self> {
        if !width.is_finite() || !height.is_finite() || width <= 1e-6 || height <= 1e-6 {
            return Err(OpenBrepError::GeometryError(
                "slot width and height must be positive".into(),
            ));
        }
        if width <= height + 1e-6 {
            return Self::circle(cx, cy, 0.5 * width.min(height));
        }
        let r = 0.5 * height;
        let dx = 0.5 * width - r;
        Ok(Self {
            segments: vec![
                Segment2D::Line {
                    p0: Vec2::new(cx - dx, cy - r),
                    p1: Vec2::new(cx + dx, cy - r),
                },
                Segment2D::Arc {
                    center: Vec2::new(cx + dx, cy),
                    radius: r,
                    start_angle: -FRAC_PI_2,
                    end_angle: FRAC_PI_2,
                    ccw: true,
                },
                Segment2D::Line {
                    p0: Vec2::new(cx + dx, cy + r),
                    p1: Vec2::new(cx - dx, cy + r),
                },
                Segment2D::Arc {
                    center: Vec2::new(cx - dx, cy),
                    radius: r,
                    start_angle: FRAC_PI_2,
                    end_angle: 1.5 * PI,
                    ccw: true,
                },
            ],
        })
    }

    /// Build a regular `sides`-gon circumscribed by `radius`.
    pub fn regular_polygon(cx: f64, cy: f64, radius: f64, sides: usize) -> Result<Self> {
        if sides < 3 || !radius.is_finite() || radius <= 1e-6 {
            return Err(OpenBrepError::GeometryError(
                "regular polygon requires sides >= 3 and radius > 0".into(),
            ));
        }
        let pts: Vec<Vec2> = (0..sides)
            .map(|k| {
                let a = TAU * (k as f64 / sides as f64);
                Vec2::new(cx + radius * a.cos(), cy + radius * a.sin())
            })
            .collect();
        Self::from_points(&pts)
    }

    /// Apply a 2D chamfer of distance `d` at vertex index `vertex_idx` (between two `Line` segments).
    pub fn chamfer_vertex(&mut self, vertex_idx: usize, dist: f64) -> Result<()> {
        if dist <= 1e-6 || !dist.is_finite() {
            return Err(OpenBrepError::GeometryError(
                "2D chamfer distance must be positive".into(),
            ));
        }
        let n = self.segments.len();
        if n < 3 || vertex_idx >= n {
            return Err(OpenBrepError::GeometryError(
                "invalid vertex index for 2D chamfer".into(),
            ));
        }
        let prev_i = (vertex_idx + n - 1) % n;
        let (Segment2D::Line { p0: a0, p1: a1 }, Segment2D::Line { p0: b0, p1: b1 }) =
            (self.segments[prev_i].clone(), self.segments[vertex_idx].clone())
        else {
            return Err(OpenBrepError::GeometryError(
                "2D chamfer requires two adjacent line segments".into(),
            ));
        };
        let corner = a1;
        if corner.dist(b0) > 1e-4 {
            return Err(OpenBrepError::GeometryError(
                "contour segments are not connected at vertex".into(),
            ));
        }
        let la = corner.dist(a0);
        let lb = b1.dist(corner);
        if dist >= 0.49 * la.min(lb) {
            return Err(OpenBrepError::GeometryError(
                "2D chamfer distance exceeds adjacent segment length".into(),
            ));
        }
        let dir_in = a0.sub(corner).scale(1.0 / la);
        let dir_out = b1.sub(corner).scale(1.0 / lb);
        let c0 = corner.add(dir_in.scale(dist));
        let c1 = corner.add(dir_out.scale(dist));
        self.segments[prev_i] = Segment2D::Line { p0: a0, p1: c0 };
        self.segments[vertex_idx] = Segment2D::Line { p0: c1, p1: b1 };
        self.segments.insert(vertex_idx, Segment2D::Line { p0: c0, p1: c1 });
        Ok(())
    }

    /// Apply a 2D fillet of `radius` at vertex index `vertex_idx` (between two `Line` segments).
    pub fn fillet_vertex(&mut self, vertex_idx: usize, radius: f64) -> Result<()> {
        if radius <= 1e-6 || !radius.is_finite() {
            return Err(OpenBrepError::GeometryError(
                "2D fillet radius must be positive".into(),
            ));
        }
        let n = self.segments.len();
        if n < 3 || vertex_idx >= n {
            return Err(OpenBrepError::GeometryError(
                "invalid vertex index for 2D fillet".into(),
            ));
        }
        let prev_i = (vertex_idx + n - 1) % n;
        let (Segment2D::Line { p0: a0, p1: a1 }, Segment2D::Line { p0: b0, p1: b1 }) =
            (self.segments[prev_i].clone(), self.segments[vertex_idx].clone())
        else {
            return Err(OpenBrepError::GeometryError(
                "2D fillet requires two adjacent line segments".into(),
            ));
        };
        let corner = a1;
        if corner.dist(b0) > 1e-4 {
            return Err(OpenBrepError::GeometryError(
                "contour segments are not connected at vertex".into(),
            ));
        }
        let la = corner.dist(a0);
        let lb = b1.dist(corner);
        let u = a0.sub(corner).scale(1.0 / la);
        let v = b1.sub(corner).scale(1.0 / lb);
        let cos_theta = u.dot(v).clamp(-0.999999, 0.999999);
        let half_angle = 0.5 * cos_theta.acos();
        let tan_half = half_angle.tan();
        if tan_half < 1e-6 {
            return Err(OpenBrepError::GeometryError(
                "collinear corner cannot be filleted".into(),
            ));
        }
        let trim = radius / tan_half;
        if trim >= 0.49 * la.min(lb) {
            return Err(OpenBrepError::GeometryError(
                "2D fillet radius exceeds maximum allowed for adjacent edges".into(),
            ));
        }
        let bis = u.add(v);
        let bis_len = bis.norm();
        if bis_len < 1e-9 {
            return Err(OpenBrepError::GeometryError("degenerate corner bisector".into()));
        }
        let center_dist = radius / half_angle.sin();
        let center = corner.add(bis.scale(center_dist / bis_len));
        let t0 = corner.add(u.scale(trim));
        let t1 = corner.add(v.scale(trim));
        let a_start = (t0.y - center.y).atan2(t0.x - center.x);
        let a_end = (t1.y - center.y).atan2(t1.x - center.x);
        // Determine arc direction from corner turn sign: u_fwd = corner - a0 = -u; cross(-u, v) > 0 => CCW
        let ccw = corner.sub(a0).cross(b1.sub(corner)) > 0.0;
        self.segments[prev_i] = Segment2D::Line { p0: a0, p1: t0 };
        self.segments[vertex_idx] = Segment2D::Line { p0: t1, p1: b1 };
        self.segments.insert(
            vertex_idx,
            Segment2D::Arc {
                center,
                radius,
                start_angle: a_start,
                end_angle: a_end,
                ccw,
            },
        );
        Ok(())
    }

    /// Sample this closed contour as a 2D polygon without duplicate closing vertex.
    pub fn sample(&self, chord_tol: f64) -> Vec<Vec2> {
        let mut pts: Vec<Vec2> = Vec::new();
        for seg in &self.segments {
            let mut s = seg.sample_points(chord_tol);
            if s.is_empty() {
                continue;
            }
            if let Some(&last) = pts.last() {
                if last.dist(s[0]) < 1e-6 {
                    s.remove(0);
                }
            }
            pts.extend(s);
        }
        while pts.len() > 2 && pts[0].dist(*pts.last().unwrap_or(&pts[0])) < 1e-6 {
            pts.pop();
        }
        pts
    }

    pub fn signed_area(&self) -> f64 {
        let pts = self.sample(0.05);
        polygon_signed_area_2d(&pts)
    }

    pub fn reversed(&self) -> Self {
        Self {
            segments: self.segments.iter().rev().map(Segment2D::reversed).collect(),
        }
    }

    pub fn ensure_ccw(&mut self) {
        if self.signed_area() < 0.0 {
            *self = self.reversed();
        }
    }

    pub fn ensure_cw(&mut self) {
        if self.signed_area() > 0.0 {
            *self = self.reversed();
        }
    }

    /// Check whether the sampled polygon self-intersects.
    pub fn is_self_intersecting(&self) -> bool {
        let pts = self.sample(0.1);
        let n = pts.len();
        if n < 4 {
            return false;
        }
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = pts[j];
                let d = pts[(j + 1) % n];
                if segments_strictly_intersect_2d(a, b, c, d) {
                    return true;
                }
            }
        }
        false
    }
}

/// Complete 2D parametric sketch with one outer contour and `0..N` inner hole contours on a `Frame3D`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sketch2D {
    pub frame: Frame3D,
    pub outer: Contour2D,
    pub holes: Vec<Contour2D>,
}

impl Sketch2D {
    pub fn new(frame: Frame3D, mut outer: Contour2D) -> Self {
        outer.ensure_ccw();
        Self {
            frame,
            outer,
            holes: Vec::new(),
        }
    }

    pub fn on_xy(z_offset: f64, outer: Contour2D) -> Self {
        let frame = Frame3D::from_axes(Vec3::new(0.0, 0.0, z_offset), Some(Vec3::Z), Some(Vec3::X));
        Self::new(frame, outer)
    }

    pub fn add_hole(&mut self, mut hole: Contour2D) -> &mut Self {
        hole.ensure_cw();
        self.holes.push(hole);
        self
    }

    /// Validate non-self-intersection and strict nesting of all hole contours inside `outer`.
    pub fn validate(&self) -> Result<()> {
        if self.outer.segments.is_empty() {
            return Err(OpenBrepError::GeometryError(
                "sketch outer contour is empty".into(),
            ));
        }
        if self.outer.is_self_intersecting() {
            return Err(OpenBrepError::GeometryError(
                "sketch outer contour is self-intersecting".into(),
            ));
        }
        if self.outer.signed_area().abs() < 1e-8 {
            return Err(OpenBrepError::GeometryError(
                "sketch outer contour has zero area".into(),
            ));
        }
        let outer_poly = self.outer.sample(0.05);
        for (hi, h) in self.holes.iter().enumerate() {
            if h.is_self_intersecting() {
                return Err(OpenBrepError::GeometryError(format!(
                    "sketch hole {hi} is self-intersecting"
                )));
            }
            if h.signed_area().abs() < 1e-8 {
                return Err(OpenBrepError::GeometryError(format!(
                    "sketch hole {hi} has zero area"
                )));
            }
            let hp = h.sample(0.05);
            if let Some(&p0) = hp.first() {
                if !point_in_poly_2d(p0, &outer_poly) {
                    return Err(OpenBrepError::GeometryError(format!(
                        "sketch hole {hi} lies outside outer contour"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// 2D segment in the `(r, z)` meridional half-plane (`r >= 0`) for `revolve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ProfileSegmentRZ {
    Line {
        p0: [f64; 2],
        p1: [f64; 2],
    },
    Arc {
        center: [f64; 2],
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        ccw: bool,
    },
}

// ============================================================================
// BRepSolid (Unified Analytical B-Rep + Watertight Mesh Solid)
// ============================================================================

/// Optional structured construction recipe enabling exact analytical boolean & fillet fast-paths.
#[derive(Debug, Clone)]
pub enum SolidRecipe {
    Box {
        frame: Frame3D,
        sx: f64,
        sy: f64,
        sz: f64,
    },
    Cylinder {
        frame: Frame3D,
        radius: f64,
        height: f64,
    },
    Cone {
        frame: Frame3D,
        r_bottom: f64,
        r_top: f64,
        height: f64,
    },
    Sphere {
        frame: Frame3D,
        radius: f64,
    },
    Torus {
        frame: Frame3D,
        major_radius: f64,
        minor_radius: f64,
    },
    Extrude {
        sketch: Sketch2D,
        height: f64,
        z_start: f64,
    },
    Revolve {
        profile_rz: Vec<ProfileSegmentRZ>,
        angle_deg: f64,
        frame: Frame3D,
    },
    Compound(Vec<BRepSolid>),
    General,
}

/// Complete 3D B-Rep solid supporting exact analytical faces, watertight tessellation,
/// STEP AP214 export, 3D Booleans, fillets/chamfers, hole capping, and AFR.
#[derive(Debug, Clone)]
pub struct BRepSolid {
    pub name: String,
    pub faces: Vec<BRepFace>,
    pub mesh: Option<SolidMesh>,
    pub recipe: SolidRecipe,
}

/// Lightweight summary of a `BRepSolid` exposed to Rust, Python, and WASM callers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolidSummary {
    pub name: String,
    pub face_count: usize,
    pub edge_count: usize,
    pub triangle_count: usize,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size_mm: [f64; 3],
    pub volume_mm3: f64,
    pub surface_area_mm2: f64,
    pub is_watertight: bool,
    pub open_edge_count: usize,
    pub has_analytical_brep: bool,
}

impl BRepSolid {
    /// Wrap a watertight `SolidMesh` (e.g. from general 3D CSG) into a `BRepSolid` with merged planar faces.
    pub fn from_watertight_mesh(name: impl Into<String>, mut mesh: SolidMesh) -> Self {
        mesh.weld_vertices(1e-6);
        mesh.ensure_outward_orientation();
        let faces = mesh_to_planar_brep_faces(&mesh, 1);
        Self {
            name: name.into(),
            faces,
            mesh: Some(mesh),
            recipe: SolidRecipe::General,
        }
    }

    /// Wrap an existing parsed `BRepModel` into a `BRepSolid`.
    pub fn from_brep_model(name: impl Into<String>, model: &BRepModel) -> Self {
        Self {
            name: name.into(),
            faces: model.faces.clone(),
            mesh: None,
            recipe: SolidRecipe::General,
        }
    }

    /// Convert this solid into a `BRepModel` ready for `tessellate_model`, `recognize_features`, and STEP export.
    pub fn to_brep_model(&self) -> BRepModel {
        let mut faces = self.faces.clone();
        for (idx, f) in faces.iter_mut().enumerate() {
            f.face_index = idx as u32;
        }
        let max_shell = faces.iter().map(|f| f.shell_id).max().unwrap_or(1).max(1);
        let solid_count = match &self.recipe {
            SolidRecipe::Compound(parts) => parts.len().max(1),
            _ => 1,
        };
        BRepModel {
            header: StepHeader {
                descriptions: vec![self.name.clone()],
                file_name: format!("{}.step", self.name),
                schemas: vec!["AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }".to_owned()],
                originating_system: "openbrep".to_owned(),
                ..StepHeader::default()
            },
            unit_scale_to_mm: 1.0,
            unit_name: "mm".to_owned(),
            entity_count: faces.len() * 10,
            solid_count,
            shell_count: max_shell as usize,
            instance_count: 1,
            faces,
            wireframe_curves: Vec::new(),
        }
    }

    /// Build or return a guaranteed watertight `SolidMesh` at the requested chordal tolerance `deflection_mm`.
    pub fn to_watertight_mesh(&self, deflection_mm: f64) -> SolidMesh {
        if let Some(ref m) = self.mesh {
            if !m.triangles.is_empty() {
                return m.clone();
            }
        }
        let tol = deflection_mm.clamp(1e-3, 5.0);
        match &self.recipe {
            SolidRecipe::Box { frame, sx, sy, sz } => {
                watertight_mesh_box(*frame, *sx, *sy, *sz)
            }
            SolidRecipe::Cylinder {
                frame,
                radius,
                height,
            } => watertight_mesh_cylinder(*frame, *radius, *height, tol),
            SolidRecipe::Cone {
                frame,
                r_bottom,
                r_top,
                height,
            } => watertight_mesh_cone(*frame, *r_bottom, *r_top, *height, tol),
            SolidRecipe::Sphere { frame, radius } => watertight_mesh_sphere(*frame, *radius, tol),
            SolidRecipe::Torus {
                frame,
                major_radius,
                minor_radius,
            } => watertight_mesh_torus(*frame, *major_radius, *minor_radius, tol),
            SolidRecipe::Extrude {
                sketch,
                height,
                z_start,
            } => watertight_mesh_extrude(sketch, *height, *z_start, tol),
            SolidRecipe::Revolve {
                profile_rz,
                angle_deg,
                frame,
            } => watertight_mesh_revolve(profile_rz, *angle_deg, *frame, tol),
            SolidRecipe::Compound(parts) => {
                let mut acc = SolidMesh::empty();
                for p in parts {
                    acc.append(&p.to_watertight_mesh(tol));
                }
                acc
            }
            SolidRecipe::General => {
                let model = self.to_brep_model();
                let tess = tessellate_model(
                    &model,
                    TessellationOptions {
                        deflection_mm: tol,
                        extract_edges: false,
                        ..TessellationOptions::default()
                    },
                );
                let mut positions = Vec::with_capacity(tess.vertices.len() / 3);
                for k in (0..tess.vertices.len()).step_by(3) {
                    positions.push(Vec3::new(
                        f64::from(tess.vertices[k]),
                        f64::from(tess.vertices[k + 1]),
                        f64::from(tess.vertices[k + 2]),
                    ));
                }
                let mut triangles = Vec::with_capacity(tess.indices.len() / 3);
                for k in (0..tess.indices.len()).step_by(3) {
                    triangles.push([tess.indices[k], tess.indices[k + 1], tess.indices[k + 2]]);
                }
                let mut sm = SolidMesh {
                    positions,
                    triangles,
                    face_ids: tess.face_ids,
                };
                sm.weld_vertices(1e-4);
                sm.ensure_outward_orientation();
                sm
            }
        }
    }

    pub fn tessellate(&self, deflection_mm: f64, extract_edges: bool) -> TessellationResult {
        let model = self.to_brep_model();
        tessellate_model(
            &model,
            TessellationOptions {
                deflection_mm,
                extract_edges,
                ..TessellationOptions::default()
            },
        )
    }

    pub fn recognize_features(&self, deflection_mm: f64) -> AfrReport {
        let model = self.to_brep_model();
        let tess = tessellate_model(
            &model,
            TessellationOptions {
                deflection_mm,
                extract_edges: false,
                ..TessellationOptions::default()
            },
        );
        recognize_features(&model, &tess)
    }

    pub fn volume(&self) -> f64 {
        match &self.recipe {
            SolidRecipe::Box { sx, sy, sz, .. } => (sx * sy * sz).abs(),
            SolidRecipe::Cylinder { radius, height, .. } => PI * radius * radius * height.abs(),
            SolidRecipe::Cone {
                r_bottom,
                r_top,
                height,
                ..
            } => (PI * height.abs() / 3.0) * (r_bottom * r_bottom + r_bottom * r_top + r_top * r_top),
            SolidRecipe::Sphere { radius, .. } => (4.0 / 3.0) * PI * radius.powi(3),
            SolidRecipe::Torus {
                major_radius,
                minor_radius,
                ..
            } => 2.0 * PI * PI * major_radius * minor_radius * minor_radius,
            SolidRecipe::Revolve {
                profile_rz,
                angle_deg,
                ..
            } => exact_revolve_volume(profile_rz, *angle_deg),
            SolidRecipe::Extrude { sketch, height, .. } => {
                let outer_a = exact_contour_area(&sketch.outer).abs();
                let holes_a: f64 = sketch
                    .holes
                    .iter()
                    .map(|h| exact_contour_area(h).abs())
                    .sum();
                (outer_a - holes_a).max(0.0) * height.abs()
            }
            SolidRecipe::Compound(parts) => parts.iter().map(BRepSolid::volume).sum(),
            _ => self.to_watertight_mesh(0.05).volume(),
        }
    }

    pub fn surface_area(&self) -> f64 {
        match &self.recipe {
            SolidRecipe::Box { sx, sy, sz, .. } => 2.0 * (sx * sy + sy * sz + sx * sz),
            SolidRecipe::Cylinder { radius, height, .. } => {
                2.0 * PI * radius * (radius + height.abs())
            }
            SolidRecipe::Sphere { radius, .. } => 4.0 * PI * radius * radius,
            SolidRecipe::Torus {
                major_radius,
                minor_radius,
                ..
            } => 4.0 * PI * PI * major_radius * minor_radius,
            SolidRecipe::Compound(parts) => parts.iter().map(BRepSolid::surface_area).sum(),
            _ => self.to_watertight_mesh(0.05).surface_area(),
        }
    }

    pub fn bbox(&self) -> Aabb3 {
        self.to_watertight_mesh(0.1).bbox()
    }

    pub fn is_watertight(&self) -> bool {
        self.to_watertight_mesh(0.1).is_watertight()
    }

    pub fn summary(&self) -> SolidSummary {
        let sm = self.to_watertight_mesh(0.06);
        let bb = sm.bbox();
        let sz = bb.size();
        let open_edges = sm.open_edge_count();
        let mut uniq_edges = rustc_hash::FxHashSet::default();
        for f in &self.faces {
            for b in &f.bounds {
                for eu in &b.edges {
                    if eu.edge_curve_id != 0 {
                        uniq_edges.insert(eu.edge_curve_id);
                    }
                }
            }
        }
        SolidSummary {
            name: self.name.clone(),
            face_count: self.faces.len(),
            edge_count: uniq_edges.len(),
            triangle_count: sm.triangles.len(),
            bbox_min: if bb.is_valid() { bb.min.to_array() } else { [0.0; 3] },
            bbox_max: if bb.is_valid() { bb.max.to_array() } else { [0.0; 3] },
            size_mm: sz.to_array(),
            volume_mm3: self.volume(),
            surface_area_mm2: self.surface_area(),
            is_watertight: !sm.triangles.is_empty() && open_edges == 0 && sm.volume() > 1e-9,
            open_edge_count: open_edges,
            has_analytical_brep: self.mesh.is_none(),
        }
    }

    // ------------------------------------------------------------------------
    // Transformations & Compounds
    // ------------------------------------------------------------------------

    /// Apply an affine 3D transformation (translation, rotation, uniform scale, or mirror).
    pub fn transformed(&self, xf: &Transform3D) -> Self {
        let rev = xf.reverses_orientation();
        let s = xf.linear_scale();
        let faces: Vec<BRepFace> = self
            .faces
            .iter()
            .map(|f| {
                let mut bounds = Vec::with_capacity(f.bounds.len());
                for b in &f.bounds {
                    let mut edges: Vec<BRepEdgeUse> = b
                        .edges
                        .iter()
                        .map(|e| BRepEdgeUse {
                            edge_curve_id: e.edge_curve_id,
                            start_point: xf.transform_point(e.start_point),
                            end_point: xf.transform_point(e.end_point),
                            curve: e.curve.transformed(xf),
                            curve_same_sense: e.curve_same_sense,
                            orientation: e.orientation,
                        })
                        .collect();
                    let mut poly = b
                        .poly_loop
                        .as_ref()
                        .map(|pts| pts.iter().map(|&p| xf.transform_point(p)).collect::<Vec<_>>());
                    if rev {
                        edges.reverse();
                        for e in &mut edges {
                            e.orientation = !e.orientation;
                        }
                        if let Some(ref mut pl) = poly {
                            pl.reverse();
                        }
                    }
                    bounds.push(BRepBound {
                        is_outer: b.is_outer,
                        orientation: b.orientation,
                        edges,
                        poly_loop: poly,
                    });
                }
                BRepFace {
                    face_index: f.face_index,
                    entity_id: f.entity_id,
                    instance_id: f.instance_id,
                    shell_id: f.shell_id,
                    is_closed_shell: f.is_closed_shell,
                    is_void_shell: f.is_void_shell,
                    surface_entity_id: f.surface_entity_id,
                    surface: f.surface.transformed(xf),
                    same_sense: f.same_sense ^ rev,
                    bounds,
                    unit_scale_to_mm: f.unit_scale_to_mm,
                }
            })
            .collect();

        let mesh = self.mesh.as_ref().map(|m| m.transformed(xf));
        let recipe = if rev {
            SolidRecipe::General
        } else {
            match &self.recipe {
                SolidRecipe::Box { frame, sx, sy, sz } => SolidRecipe::Box {
                    frame: xf.transform_frame(frame),
                    sx: sx * s,
                    sy: sy * s,
                    sz: sz * s,
                },
                SolidRecipe::Cylinder {
                    frame,
                    radius,
                    height,
                } => SolidRecipe::Cylinder {
                    frame: xf.transform_frame(frame),
                    radius: radius * s,
                    height: height * s,
                },
                SolidRecipe::Cone {
                    frame,
                    r_bottom,
                    r_top,
                    height,
                } => SolidRecipe::Cone {
                    frame: xf.transform_frame(frame),
                    r_bottom: r_bottom * s,
                    r_top: r_top * s,
                    height: height * s,
                },
                SolidRecipe::Sphere { frame, radius } => SolidRecipe::Sphere {
                    frame: xf.transform_frame(frame),
                    radius: radius * s,
                },
                SolidRecipe::Torus {
                    frame,
                    major_radius,
                    minor_radius,
                } => SolidRecipe::Torus {
                    frame: xf.transform_frame(frame),
                    major_radius: major_radius * s,
                    minor_radius: minor_radius * s,
                },
                SolidRecipe::Extrude {
                    sketch,
                    height,
                    z_start,
                } if (s - 1.0).abs() < 1e-9 => SolidRecipe::Extrude {
                    sketch: Sketch2D {
                        frame: xf.transform_frame(&sketch.frame),
                        outer: sketch.outer.clone(),
                        holes: sketch.holes.clone(),
                    },
                    height: *height,
                    z_start: *z_start,
                },
                SolidRecipe::Revolve {
                    profile_rz,
                    angle_deg,
                    frame,
                } if (s - 1.0).abs() < 1e-9 => SolidRecipe::Revolve {
                    profile_rz: profile_rz.clone(),
                    angle_deg: *angle_deg,
                    frame: xf.transform_frame(frame),
                },
                SolidRecipe::Compound(parts) => {
                    SolidRecipe::Compound(parts.iter().map(|p| p.transformed(xf)).collect())
                }
                _ => SolidRecipe::General,
            }
        };

        Self {
            name: self.name.clone(),
            faces,
            mesh,
            recipe,
        }
    }

    pub fn translate(&self, dx: f64, dy: f64, dz: f64) -> Self {
        let xf = Transform3D {
            m: [
                [1.0, 0.0, 0.0, dx],
                [0.0, 1.0, 0.0, dy],
                [0.0, 0.0, 1.0, dz],
            ],
        };
        self.transformed(&xf)
    }

    pub fn rotate(&self, axis_origin: Vec3, axis_dir: Vec3, angle_deg: f64) -> Result<Self> {
        let ax = axis_dir.normalize().ok_or_else(|| {
            OpenBrepError::GeometryError("rotation axis direction cannot be zero".into())
        })?;
        let rad = angle_deg.to_radians();
        let rx = Vec3::X.rotate_around(ax, rad);
        let ry = Vec3::Y.rotate_around(ax, rad);
        let rz = Vec3::Z.rotate_around(ax, rad);
        let rot = Transform3D {
            m: [
                [rx.x, ry.x, rz.x, 0.0],
                [rx.y, ry.y, rz.y, 0.0],
                [rx.z, ry.z, rz.z, 0.0],
            ],
        };
        let to_origin = Transform3D {
            m: [
                [1.0, 0.0, 0.0, -axis_origin.x],
                [0.0, 1.0, 0.0, -axis_origin.y],
                [0.0, 0.0, 1.0, -axis_origin.z],
            ],
        };
        let back = Transform3D {
            m: [
                [1.0, 0.0, 0.0, axis_origin.x],
                [0.0, 1.0, 0.0, axis_origin.y],
                [0.0, 0.0, 1.0, axis_origin.z],
            ],
        };
        Ok(self.transformed(&back.mul(&rot).mul(&to_origin)))
    }

    pub fn mirror(&self, plane_origin: Vec3, plane_normal: Vec3) -> Result<Self> {
        let n = plane_normal.normalize().ok_or_else(|| {
            OpenBrepError::GeometryError("mirror plane normal cannot be zero".into())
        })?;
        // Householder reflection: I - 2 n n^T about plane_origin
        let d = 2.0 * n.dot(plane_origin);
        let xf = Transform3D {
            m: [
                [1.0 - 2.0 * n.x * n.x, -2.0 * n.x * n.y, -2.0 * n.x * n.z, d * n.x],
                [-2.0 * n.y * n.x, 1.0 - 2.0 * n.y * n.y, -2.0 * n.y * n.z, d * n.y],
                [-2.0 * n.z * n.x, -2.0 * n.z * n.y, 1.0 - 2.0 * n.z * n.z, d * n.z],
            ],
        };
        Ok(self.transformed(&xf))
    }

    pub fn scale(&self, factor: f64) -> Result<Self> {
        if !factor.is_finite() || factor <= 1e-9 {
            return Err(OpenBrepError::GeometryError(
                "scale factor must be positive and finite".into(),
            ));
        }
        Ok(self.transformed(&Transform3D::uniform_scale(factor)))
    }
}

/// Combine multiple solids into a multi-body compound preserving per-shell topology & metadata.
pub fn compound(solids: Vec<BRepSolid>, name: impl Into<String>) -> Result<BRepSolid> {
    if solids.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "compound requires at least one solid".into(),
        ));
    }
    let mut all_faces: Vec<BRepFace> = Vec::new();
    let mut next_shell_id = 1u32;
    let mut next_edge_off = 0u32;
    let any_mesh = solids.iter().any(|s| s.mesh.is_some());
    let mut merged_mesh = if any_mesh {
        Some(SolidMesh::empty())
    } else {
        None
    };

    for solid in &solids {
        let mut local_max_shell = 0u32;
        let mut local_max_edge = 0u32;
        for f in &solid.faces {
            local_max_shell = local_max_shell.max(f.shell_id);
            for b in &f.bounds {
                for e in &b.edges {
                    local_max_edge = local_max_edge.max(e.edge_curve_id);
                }
            }
        }
        for f in &solid.faces {
            let mut nf = f.clone();
            nf.face_index = all_faces.len() as u32;
            nf.shell_id = next_shell_id + f.shell_id.saturating_sub(1);
            for b in &mut nf.bounds {
                for e in &mut b.edges {
                    if e.edge_curve_id != 0 {
                        e.edge_curve_id += next_edge_off;
                    }
                }
            }
            all_faces.push(nf);
        }
        next_shell_id += local_max_shell.max(1);
        next_edge_off += local_max_edge + 1;
        if let Some(ref mut acc) = merged_mesh {
            acc.append(&solid.to_watertight_mesh(0.06));
        }
    }

    Ok(BRepSolid {
        name: name.into(),
        faces: all_faces,
        mesh: merged_mesh,
        recipe: SolidRecipe::Compound(solids),
    })
}

// ============================================================================
// Analytical B-Rep Primitive Constructors
// ============================================================================

/// Build an exact analytical 6-face rectangular box `[0..sx] x [0..sy] x [0..sz]` in `frame`.
pub fn make_box(sx: f64, sy: f64, sz: f64, frame: Frame3D) -> Result<BRepSolid> {
    if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-6 || sy <= 1e-6 || sz <= 1e-6
    {
        return Err(OpenBrepError::GeometryError(
            "box dimensions (sx, sy, sz) must be positive and finite".into(),
        ));
    }
    let p = |x: f64, y: f64, z: f64| frame.local_to_world(Vec3::new(x, y, z));
    let v = [
        p(0.0, 0.0, 0.0), // 0
        p(sx, 0.0, 0.0),  // 1
        p(sx, sy, 0.0),   // 2
        p(0.0, sy, 0.0),  // 3
        p(0.0, 0.0, sz),  // 4
        p(sx, 0.0, sz),   // 5
        p(sx, sy, sz),    // 6
        p(0.0, sy, sz),   // 7
    ];

    // 12 canonical undirected edges with stable IDs 1..=12
    let edge_defs: [(usize, usize); 12] = [
        (0, 1), // 1
        (1, 2), // 2
        (2, 3), // 3
        (3, 0), // 4
        (4, 5), // 5
        (5, 6), // 6
        (6, 7), // 7
        (7, 4), // 8
        (0, 4), // 9
        (1, 5), // 10
        (2, 6), // 11
        (3, 7), // 12
    ];

    let mk_eu = |eid: usize, forward: bool| -> BRepEdgeUse {
        let (ia, ib) = edge_defs[eid - 1];
        let a = v[ia];
        let b = v[ib];
        BRepEdgeUse {
            edge_curve_id: eid as u32,
            start_point: a,
            end_point: b,
            curve: Curve3D::Line {
                origin: a,
                dir: b.sub(a),
            },
            curve_same_sense: true,
            orientation: forward,
        }
    };

    type BoxFaceSpec = (Vec3, Vec3, Vec3, [(usize, bool); 4]);
    // 6 faces with CCW outer loop when viewed from outside (+normal)
    let face_specs: [BoxFaceSpec; 6] = [
        // Bottom (-Z): 0 -> 3 -> 2 -> 1
        (v[0], frame.z_axis.neg(), frame.x_axis, [(4, false), (3, false), (2, false), (1, false)]),
        // Top (+Z): 4 -> 5 -> 6 -> 7
        (v[4], frame.z_axis, frame.x_axis, [(5, true), (6, true), (7, true), (8, true)]),
        // Front (-Y): 0 -> 1 -> 5 -> 4
        (v[0], frame.y_axis.neg(), frame.x_axis, [(1, true), (10, true), (5, false), (9, false)]),
        // Back (+Y): 3 -> 7 -> 6 -> 2
        (v[3], frame.y_axis, frame.x_axis.neg(), [(12, true), (7, false), (11, false), (3, true)]),
        // Left (-X): 0 -> 4 -> 7 -> 3
        (v[0], frame.x_axis.neg(), frame.y_axis.neg(), [(9, true), (8, false), (12, false), (4, true)]),
        // Right (+X): 1 -> 2 -> 6 -> 5
        (v[1], frame.x_axis, frame.y_axis, [(2, true), (11, true), (6, false), (10, false)]),
    ];

    let mut faces = Vec::with_capacity(6);
    for (idx, (orig, n, rx, e_list)) in face_specs.into_iter().enumerate() {
        let f_frame = Frame3D::from_axes(orig, Some(n), Some(rx));
        let edges = e_list.into_iter().map(|(id, fwd)| mk_eu(id, fwd)).collect();
        faces.push(BRepFace {
            face_index: idx as u32,
            entity_id: (idx + 1) as u32,
            instance_id: 0,
            shell_id: 1,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: (idx + 1) as u32,
            surface: Surface3D::Plane { frame: f_frame },
            same_sense: true,
            bounds: vec![BRepBound {
                is_outer: true,
                orientation: true,
                edges,
                poly_loop: None,
            }],
            unit_scale_to_mm: 1.0,
        });
    }

    Ok(BRepSolid {
        name: "Box".to_owned(),
        faces,
        mesh: None,
        recipe: SolidRecipe::Box { frame, sx, sy, sz },
    })
}

/// Build an exact analytical cylinder of `radius` and `height` along `+frame.z_axis` starting at `frame.origin`.
pub fn make_cylinder(radius: f64, height: f64, frame: Frame3D) -> Result<BRepSolid> {
    if !radius.is_finite() || !height.is_finite() || radius <= 1e-6 || height <= 1e-6 {
        return Err(OpenBrepError::GeometryError(
            "cylinder radius and height must be positive and finite".into(),
        ));
    }
    let bot_frame = frame;
    let top_origin = frame.local_to_world(Vec3::new(0.0, 0.0, height));
    let top_frame = Frame3D::from_axes(top_origin, Some(frame.z_axis), Some(frame.x_axis));
    let bot_cap_frame = Frame3D::from_axes(frame.origin, Some(frame.z_axis.neg()), Some(frame.x_axis));

    let p_bot = bot_frame.local_to_world(Vec3::new(radius, 0.0, 0.0));
    let p_top = top_frame.local_to_world(Vec3::new(radius, 0.0, 0.0));

    let bot_circle = Curve3D::Circle {
        frame: bot_frame,
        radius,
    };
    let top_circle = Curve3D::Circle {
        frame: top_frame,
        radius,
    };

    // Cylinder lateral face: bounded by bottom circle (CCW +u) and top circle (CW -u)
    let cyl_face = BRepFace {
        face_index: 0,
        entity_id: 1,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 1,
        surface: Surface3D::Cylinder { frame, radius },
        same_sense: true,
        bounds: vec![
            BRepBound {
                is_outer: true,
                orientation: true,
                edges: vec![BRepEdgeUse {
                    edge_curve_id: 1,
                    start_point: p_bot,
                    end_point: p_bot,
                    curve: bot_circle.clone(),
                    curve_same_sense: true,
                    orientation: true,
                }],
                poly_loop: None,
            },
            BRepBound {
                is_outer: false,
                orientation: true,
                edges: vec![BRepEdgeUse {
                    edge_curve_id: 2,
                    start_point: p_top,
                    end_point: p_top,
                    curve: top_circle.clone(),
                    curve_same_sense: true,
                    orientation: false,
                }],
                poly_loop: None,
            },
        ],
        unit_scale_to_mm: 1.0,
    };

    // Bottom cap plane (-Z): circle reversed relative to +Z so loop is CCW looking from -Z
    let bot_face = BRepFace {
        face_index: 1,
        entity_id: 2,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 2,
        surface: Surface3D::Plane {
            frame: bot_cap_frame,
        },
        same_sense: true,
        bounds: vec![BRepBound {
            is_outer: true,
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: 1,
                start_point: p_bot,
                end_point: p_bot,
                curve: bot_circle,
                curve_same_sense: true,
                orientation: false,
            }],
            poly_loop: None,
        }],
        unit_scale_to_mm: 1.0,
    };

    // Top cap plane (+Z): circle forward
    let top_face = BRepFace {
        face_index: 2,
        entity_id: 3,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 3,
        surface: Surface3D::Plane { frame: top_frame },
        same_sense: true,
        bounds: vec![BRepBound {
            is_outer: true,
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: 2,
                start_point: p_top,
                end_point: p_top,
                curve: top_circle,
                curve_same_sense: true,
                orientation: true,
            }],
            poly_loop: None,
        }],
        unit_scale_to_mm: 1.0,
    };

    Ok(BRepSolid {
        name: "Cylinder".to_owned(),
        faces: vec![cyl_face, bot_face, top_face],
        mesh: None,
        recipe: SolidRecipe::Cylinder {
            frame,
            radius,
            height,
        },
    })
}

/// Build an exact analytical cone or frustum (`r_bottom >= 0`, `r_top >= 0`, at least one > 0) along `+frame.z_axis`.
pub fn make_cone(r_bottom: f64, r_top: f64, height: f64, frame: Frame3D) -> Result<BRepSolid> {
    if !r_bottom.is_finite()
        || !r_top.is_finite()
        || !height.is_finite()
        || r_bottom < 0.0
        || r_top < 0.0
        || height <= 1e-6
        || (r_bottom <= 1e-6 && r_top <= 1e-6)
    {
        return Err(OpenBrepError::GeometryError(
            "cone radii must be >= 0 (at least one > 0) and height > 0".into(),
        ));
    }
    if (r_bottom - r_top).abs() < 1e-7 {
        return make_cylinder(r_bottom, height, frame);
    }

    // ISO 10303-42 CONICAL_SURFACE requires semi_angle > 0 (radius grows along +Z of cone frame).
    // If r_bottom > r_top, orient cone frame along -frame.z_axis starting at z = height (with same_sense = false -> outward!).
    let (cone_frame, cone_r0, semi_angle, cone_same_sense) = if r_top > r_bottom {
        let sa = (r_top - r_bottom).atan2(height);
        (frame, r_bottom, sa, true)
    } else {
        let sa = (r_bottom - r_top).atan2(height);
        let top_orig = frame.local_to_world(Vec3::new(0.0, 0.0, height));
        let cf = Frame3D::from_axes(top_orig, Some(frame.z_axis.neg()), Some(frame.x_axis));
        (cf, r_top, sa, true)
    };

    let bot_frame = frame;
    let top_origin = frame.local_to_world(Vec3::new(0.0, 0.0, height));
    let top_frame = Frame3D::from_axes(top_origin, Some(frame.z_axis), Some(frame.x_axis));
    let bot_cap_frame = Frame3D::from_axes(frame.origin, Some(frame.z_axis.neg()), Some(frame.x_axis));

    let mut cone_bounds = Vec::new();
    let mut faces = Vec::new();

    // Note: when cone_frame has Z reversed (-frame.z_axis), its u-direction (+X -> -Y) is opposite to frame's u-direction.
    let flipped_cone = r_bottom > r_top;

    if r_bottom > 1e-6 {
        let p_bot = bot_frame.local_to_world(Vec3::new(r_bottom, 0.0, 0.0));
        let bot_circ = Curve3D::Circle {
            frame: bot_frame,
            radius: r_bottom,
        };
        cone_bounds.push(BRepBound {
            is_outer: true,
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: 1,
                start_point: p_bot,
                end_point: p_bot,
                curve: bot_circ.clone(),
                curve_same_sense: true,
                orientation: !flipped_cone,
            }],
            poly_loop: None,
        });
        faces.push(BRepFace {
            face_index: 1,
            entity_id: 2,
            instance_id: 0,
            shell_id: 1,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: 2,
            surface: Surface3D::Plane {
                frame: bot_cap_frame,
            },
            same_sense: true,
            bounds: vec![BRepBound {
                is_outer: true,
                orientation: true,
                edges: vec![BRepEdgeUse {
                    edge_curve_id: 1,
                    start_point: p_bot,
                    end_point: p_bot,
                    curve: bot_circ,
                    curve_same_sense: true,
                    orientation: false,
                }],
                poly_loop: None,
            }],
            unit_scale_to_mm: 1.0,
        });
    }

    if r_top > 1e-6 {
        let p_top = top_frame.local_to_world(Vec3::new(r_top, 0.0, 0.0));
        let top_circ = Curve3D::Circle {
            frame: top_frame,
            radius: r_top,
        };
        cone_bounds.push(BRepBound {
            is_outer: cone_bounds.is_empty(),
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: 2,
                start_point: p_top,
                end_point: p_top,
                curve: top_circ.clone(),
                curve_same_sense: true,
                orientation: flipped_cone,
            }],
            poly_loop: None,
        });
        faces.push(BRepFace {
            face_index: (faces.len() + 1) as u32,
            entity_id: (faces.len() + 2) as u32,
            instance_id: 0,
            shell_id: 1,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: (faces.len() + 2) as u32,
            surface: Surface3D::Plane { frame: top_frame },
            same_sense: true,
            bounds: vec![BRepBound {
                is_outer: true,
                orientation: true,
                edges: vec![BRepEdgeUse {
                    edge_curve_id: 2,
                    start_point: p_top,
                    end_point: p_top,
                    curve: top_circ,
                    curve_same_sense: true,
                    orientation: true,
                }],
                poly_loop: None,
            }],
            unit_scale_to_mm: 1.0,
        });
    }

    let cone_face = BRepFace {
        face_index: 0,
        entity_id: 1,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 1,
        surface: Surface3D::Cone {
            frame: cone_frame,
            radius: cone_r0,
            semi_angle,
        },
        same_sense: cone_same_sense,
        bounds: cone_bounds,
        unit_scale_to_mm: 1.0,
    };

    let mut all_faces = Vec::with_capacity(faces.len() + 1);
    all_faces.push(cone_face);
    for (i, mut f) in faces.into_iter().enumerate() {
        f.face_index = (i + 1) as u32;
        all_faces.push(f);
    }

    Ok(BRepSolid {
        name: "Cone".to_owned(),
        faces: all_faces,
        mesh: None,
        recipe: SolidRecipe::Cone {
            frame,
            r_bottom,
            r_top,
            height,
        },
    })
}

/// Alias for `make_cone` with explicit frustum radii.
pub fn make_frustum(r_bottom: f64, r_top: f64, height: f64, frame: Frame3D) -> Result<BRepSolid> {
    make_cone(r_bottom, r_top, height, frame)
}

/// Build an exact analytical sphere centered at `frame.origin` using 2 clean equatorial hemispheres
/// (Northern + Southern hemispheres sharing a single `CIRCLE` equator edge — zero poles/seams,
/// 100% valid in both `openbrep` and OpenCASCADE STEP AP214 round-trip).
pub fn make_sphere(radius: f64, frame: Frame3D) -> Result<BRepSolid> {
    if !radius.is_finite() || radius <= 1e-6 {
        return Err(OpenBrepError::GeometryError(
            "sphere radius must be positive and finite".into(),
        ));
    }
    let p_eq = frame.local_to_world(Vec3::new(radius, 0.0, 0.0));
    let eq_curve = Curve3D::Circle { frame, radius };
    let sph_surf = Surface3D::Sphere { frame, radius };

    // Northern hemisphere (v in [0, +pi/2]): equator oriented +u (CCW looking from +Z -> interior to left = north)
    let hemi_north = BRepFace {
        face_index: 0,
        entity_id: 1,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 1,
        surface: sph_surf.clone(),
        same_sense: true,
        bounds: vec![BRepBound {
            is_outer: true,
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: 1,
                start_point: p_eq,
                end_point: p_eq,
                curve: eq_curve.clone(),
                curve_same_sense: true,
                orientation: true,
            }],
            poly_loop: None,
        }],
        unit_scale_to_mm: 1.0,
    };

    // Southern hemisphere (v in [-pi/2, 0]): equator oriented -u (interior to left = south)
    let hemi_south = BRepFace {
        face_index: 1,
        entity_id: 2,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 1,
        surface: sph_surf,
        same_sense: true,
        bounds: vec![BRepBound {
            is_outer: true,
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: 1,
                start_point: p_eq,
                end_point: p_eq,
                curve: eq_curve,
                curve_same_sense: true,
                orientation: false,
            }],
            poly_loop: None,
        }],
        unit_scale_to_mm: 1.0,
    };

    Ok(BRepSolid {
        name: "Sphere".to_owned(),
        faces: vec![hemi_north, hemi_south],
        mesh: None,
        recipe: SolidRecipe::Sphere { frame, radius },
    })
}

/// Build an exact analytical torus (`major_radius > minor_radius > 0`) as 4 clean 180°×180° patches
/// (zero `SEAM_CURVE` / `PCURVE`, 100% valid in both `openbrep` and OpenCASCADE STEP round-trip).
pub fn make_torus(major_radius: f64, minor_radius: f64, frame: Frame3D) -> Result<BRepSolid> {
    if !major_radius.is_finite()
        || !minor_radius.is_finite()
        || minor_radius <= 1e-6
        || major_radius <= minor_radius + 1e-6
    {
        return Err(OpenBrepError::GeometryError(
            "torus requires major_radius > minor_radius > 0".into(),
        ));
    }
    let surf = Surface3D::Torus {
        frame,
        major_radius,
        minor_radius,
    };
    let r_out = major_radius + minor_radius;
    let r_in = major_radius - minor_radius;

    // 4 vertices at (u in {0, pi}) x (v in {0, pi})
    let p_0_0 = frame.local_to_world(Vec3::new(r_out, 0.0, 0.0));
    let p_pi_0 = frame.local_to_world(Vec3::new(-r_out, 0.0, 0.0));
    let p_0_pi = frame.local_to_world(Vec3::new(r_in, 0.0, 0.0));
    let p_pi_pi = frame.local_to_world(Vec3::new(-r_in, 0.0, 0.0));

    // Outer equator circle (v = 0, radius = R + r) split into two 180° arcs:
    // e1: u 0->pi (+Y), e2: u pi->2pi (-Y)
    let c_out = Curve3D::Circle {
        frame,
        radius: r_out,
    };
    // Inner equator circle (v = pi, radius = R - r) split into two 180° arcs:
    // e3: u 0->pi (+Y), e4: u pi->2pi (-Y)
    let c_in = Curve3D::Circle {
        frame,
        radius: r_in,
    };

    // Tube circle at u = 0 (center (+R, 0, 0), plane normal = -Y, X_ref = +X -> Y_local = +Z,
    // so t = 0 is outer (+R+r), t = pi/2 is top (+Z), t = pi is inner (+R-r), t = 3pi/2 is bottom (-Z)!)
    let tube0_frame = Frame3D::from_axes(
        frame.local_to_world(Vec3::new(major_radius, 0.0, 0.0)),
        Some(frame.y_axis.neg()),
        Some(frame.x_axis),
    );
    let c_tube0 = Curve3D::Circle {
        frame: tube0_frame,
        radius: minor_radius,
    };
    // Tube circle at u = pi (center (-R, 0, 0), plane normal = +Y, X_ref = -X -> Y_local = +Z,
    // so t = 0 is outer (-R-r), t = pi/2 is top (+Z), t = pi is inner (-R+r), t = 3pi/2 is bottom (-Z)!)
    let tubepi_frame = Frame3D::from_axes(
        frame.local_to_world(Vec3::new(-major_radius, 0.0, 0.0)),
        Some(frame.y_axis),
        Some(frame.x_axis.neg()),
    );
    let c_tubepi = Curve3D::Circle {
        frame: tubepi_frame,
        radius: minor_radius,
    };

    // 8 canonical edges:
    // 1: v=0, u: 0->pi     (p_0_0 -> p_pi_0, c_out, ss=true)
    // 2: v=0, u: pi->2pi   (p_pi_0 -> p_0_0, c_out, ss=true)
    // 3: v=pi, u: 0->pi    (p_0_pi -> p_pi_pi, c_in, ss=true)
    // 4: v=pi, u: pi->2pi  (p_pi_pi -> p_0_pi, c_in, ss=true)
    // 5: u=0, v: 0->pi     (p_0_0 -> p_0_pi, c_tube0, ss=true)   [top half +Z]
    // 6: u=0, v: pi->2pi   (p_0_pi -> p_0_0, c_tube0, ss=true)   [bot half -Z]
    // 7: u=pi, v: 0->pi    (p_pi_0 -> p_pi_pi, c_tubepi, ss=true) [top half +Z]
    // 8: u=pi, v: pi->2pi  (p_pi_pi -> p_pi_0, c_tubepi, ss=true) [bot half -Z]
    let mk = |id: u32, ori: bool| -> BRepEdgeUse {
        let (sp, ep, c) = match id {
            1 => (p_0_0, p_pi_0, c_out.clone()),
            2 => (p_pi_0, p_0_0, c_out.clone()),
            3 => (p_0_pi, p_pi_pi, c_in.clone()),
            4 => (p_pi_pi, p_0_pi, c_in.clone()),
            5 => (p_0_0, p_0_pi, c_tube0.clone()),
            6 => (p_0_pi, p_0_0, c_tube0.clone()),
            7 => (p_pi_0, p_pi_pi, c_tubepi.clone()),
            _ => (p_pi_pi, p_pi_0, c_tubepi.clone()),
        };
        BRepEdgeUse {
            edge_curve_id: id,
            start_point: sp,
            end_point: ep,
            curve: c,
            curve_same_sense: true,
            orientation: ori,
        }
    };

    // In (u, v) space, dS/du x dS/dv points OUTWARD, so CCW loop in UV is:
    // bottom (+u), right (+v), top (-u), left (-v).
    let patch_loops: [[(u32, bool); 4]; 4] = [
        // u in [0, pi], v in [0, pi] (top +Y)
        [(1, true), (7, true), (3, false), (5, false)],
        // u in [pi, 2pi], v in [0, pi] (top -Y)
        [(2, true), (5, true), (4, false), (7, false)],
        // u in [0, pi], v in [pi, 2pi] (bottom +Y)
        [(3, true), (8, true), (1, false), (6, false)],
        // u in [pi, 2pi], v in [pi, 2pi] (bottom -Y)
        [(4, true), (6, true), (2, false), (8, false)],
    ];

    let mut faces = Vec::with_capacity(4);
    for (idx, lp) in patch_loops.into_iter().enumerate() {
        faces.push(BRepFace {
            face_index: idx as u32,
            entity_id: (idx + 1) as u32,
            instance_id: 0,
            shell_id: 1,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: 1,
            surface: surf.clone(),
            same_sense: true,
            bounds: vec![BRepBound {
                is_outer: true,
                orientation: true,
                edges: lp.into_iter().map(|(id, ori)| mk(id, ori)).collect(),
                poly_loop: None,
            }],
            unit_scale_to_mm: 1.0,
        });
    }

    Ok(BRepSolid {
        name: "Torus".to_owned(),
        faces,
        mesh: None,
        recipe: SolidRecipe::Torus {
            frame,
            major_radius,
            minor_radius,
        },
    })
}

// ============================================================================
// Extrude (`Sketch2D` -> Exact Analytical B-Rep Solid)
// ============================================================================

/// Extrude a validated `Sketch2D` (outer contour + `0..N` inner hole contours) by `height`
/// along `direction_sign * frame.z_axis` (or symmetrically `[-h/2, +h/2]`).
pub fn extrude(
    sketch: &Sketch2D,
    height: f64,
    direction_sign: f64,
    symmetric: bool,
) -> Result<BRepSolid> {
    if !height.is_finite() || height <= 1e-6 {
        return Err(OpenBrepError::GeometryError(
            "extrude height must be positive and finite".into(),
        ));
    }
    let mut sk = sketch.clone();
    sk.outer.ensure_ccw();
    for h in &mut sk.holes {
        h.ensure_cw();
    }
    sk.validate()?;

    let (z0, z1) = if symmetric {
        (-0.5 * height, 0.5 * height)
    } else if direction_sign < 0.0 {
        (-height, 0.0)
    } else {
        (0.0, height)
    };

    let f = sk.frame;
    let bot_cap_frame = Frame3D::from_axes(
        f.local_to_world(Vec3::new(0.0, 0.0, z0)),
        Some(f.z_axis.neg()),
        Some(f.x_axis),
    );
    let top_cap_frame = Frame3D::from_axes(
        f.local_to_world(Vec3::new(0.0, 0.0, z1)),
        Some(f.z_axis),
        Some(f.x_axis),
    );

    let mut next_edge_id = 1u32;
    let mut bot_bounds: Vec<BRepBound> = Vec::with_capacity(1 + sk.holes.len());
    let mut top_bounds: Vec<BRepBound> = Vec::with_capacity(1 + sk.holes.len());
    let mut side_faces: Vec<BRepFace> = Vec::new();

    let mut all_contours: Vec<(bool, &Contour2D)> = Vec::with_capacity(1 + sk.holes.len());
    all_contours.push((true, &sk.outer));
    for h in &sk.holes {
        all_contours.push((false, h));
    }

    for (is_outer, contour) in all_contours {
        let n_seg = contour.segments.len();
        let is_single_circle = n_seg == 1
            && matches!(contour.segments[0], Segment2D::Arc { start_angle, end_angle, .. } if (end_angle - start_angle).abs() >= TAU - 1e-5);

        if is_single_circle {
            if let Segment2D::Arc {
                center,
                radius,
                ccw,
                ..
            } = contour.segments[0]
            {
                let c_bot = f.local_to_world(Vec3::new(center.x, center.y, z0));
                let c_top = f.local_to_world(Vec3::new(center.x, center.y, z1));
                let bot_c_frame = Frame3D::from_axes(c_bot, Some(f.z_axis), Some(f.x_axis));
                let top_c_frame = Frame3D::from_axes(c_top, Some(f.z_axis), Some(f.x_axis));
                let p_bot = bot_c_frame.local_to_world(Vec3::new(radius, 0.0, 0.0));
                let p_top = top_c_frame.local_to_world(Vec3::new(radius, 0.0, 0.0));
                let c_bot_curve = Curve3D::Circle {
                    frame: bot_c_frame,
                    radius,
                };
                let c_top_curve = Curve3D::Circle {
                    frame: top_c_frame,
                    radius,
                };
                let eid_bot = next_edge_id;
                let eid_top = next_edge_id + 1;
                next_edge_id += 2;

                // Top cap (+Z): outer CCW -> ori=true; hole CW -> ori=false
                top_bounds.push(BRepBound {
                    is_outer,
                    orientation: true,
                    edges: vec![BRepEdgeUse {
                        edge_curve_id: eid_top,
                        start_point: p_top,
                        end_point: p_top,
                        curve: c_top_curve.clone(),
                        curve_same_sense: true,
                        orientation: is_outer,
                    }],
                    poly_loop: None,
                });
                // Bottom cap (-Z): opposite sense to top cap
                bot_bounds.push(BRepBound {
                    is_outer,
                    orientation: true,
                    edges: vec![BRepEdgeUse {
                        edge_curve_id: eid_bot,
                        start_point: p_bot,
                        end_point: p_bot,
                        curve: c_bot_curve.clone(),
                        curve_same_sense: true,
                        orientation: !is_outer,
                    }],
                    poly_loop: None,
                });

                // Cylindrical wall: outer is convex (same_sense=true), hole is concave (same_sense=false)
                let _ = ccw;
                let cyl_ss = is_outer;
                side_faces.push(BRepFace {
                    face_index: 0,
                    entity_id: 0,
                    instance_id: 0,
                    shell_id: 1,
                    is_closed_shell: true,
                    is_void_shell: false,
                    surface_entity_id: 0,
                    surface: Surface3D::Cylinder {
                        frame: bot_c_frame,
                        radius,
                    },
                    same_sense: cyl_ss,
                    bounds: vec![
                        BRepBound {
                            is_outer: true,
                            orientation: true,
                            edges: vec![BRepEdgeUse {
                                edge_curve_id: eid_bot,
                                start_point: p_bot,
                                end_point: p_bot,
                                curve: c_bot_curve,
                                curve_same_sense: true,
                                orientation: is_outer,
                            }],
                            poly_loop: None,
                        },
                        BRepBound {
                            is_outer: false,
                            orientation: true,
                            edges: vec![BRepEdgeUse {
                                edge_curve_id: eid_top,
                                start_point: p_top,
                                end_point: p_top,
                                curve: c_top_curve,
                                curve_same_sense: true,
                                orientation: !is_outer,
                            }],
                            poly_loop: None,
                        },
                    ],
                    unit_scale_to_mm: 1.0,
                });
                continue;
            }
        }

        // Multi-segment contour (Line + Arc segments)
        let mut vert_eids: Vec<u32> = Vec::with_capacity(n_seg);
        let mut vert_bot: Vec<Vec3> = Vec::with_capacity(n_seg);
        let mut vert_top: Vec<Vec3> = Vec::with_capacity(n_seg);
        for seg in &contour.segments {
            let p2 = seg.start_point();
            vert_bot.push(f.local_to_world(Vec3::new(p2.x, p2.y, z0)));
            vert_top.push(f.local_to_world(Vec3::new(p2.x, p2.y, z1)));
            vert_eids.push(next_edge_id);
            next_edge_id += 1;
        }

        let mut top_edges: Vec<BRepEdgeUse> = Vec::with_capacity(n_seg);
        let mut bot_edges_fwd: Vec<BRepEdgeUse> = Vec::with_capacity(n_seg);

        for (i, seg) in contour.segments.iter().enumerate() {
            let j = (i + 1) % n_seg;
            let pb0 = vert_bot[i];
            let pb1 = vert_bot[j];
            let pt0 = vert_top[i];
            let pt1 = vert_top[j];
            let eid_bot = next_edge_id;
            let eid_top = next_edge_id + 1;
            next_edge_id += 2;
            let eid_v0 = vert_eids[i];
            let eid_v1 = vert_eids[j];

            let v0_curve = Curve3D::Line {
                origin: pb0,
                dir: pt0.sub(pb0),
            };
            let v1_curve = Curve3D::Line {
                origin: pb1,
                dir: pt1.sub(pb1),
            };

            match *seg {
                Segment2D::Line { p0, p1 } => {
                    let bot_curve = Curve3D::Line {
                        origin: pb0,
                        dir: pb1.sub(pb0),
                    };
                    let top_curve = Curve3D::Line {
                        origin: pt0,
                        dir: pt1.sub(pt0),
                    };
                    top_edges.push(BRepEdgeUse {
                        edge_curve_id: eid_top,
                        start_point: pt0,
                        end_point: pt1,
                        curve: top_curve.clone(),
                        curve_same_sense: true,
                        orientation: true,
                    });
                    bot_edges_fwd.push(BRepEdgeUse {
                        edge_curve_id: eid_bot,
                        start_point: pb0,
                        end_point: pb1,
                        curve: bot_curve.clone(),
                        curve_same_sense: true,
                        orientation: true,
                    });

                    // Outward side normal: tangent_2d = (p1 - p0), right-hand outward normal for CCW outer (or inward for CW hole)
                    // is (dy, -dx) in local XY!
                    let d2 = p1.sub(p0);
                    let side_n = f
                        .x_axis
                        .scale(d2.y)
                        .add(f.y_axis.scale(-d2.x))
                        .normalize_or(f.x_axis);
                    let side_rx = pb1.sub(pb0).normalize_or(f.x_axis);
                    let side_frame = Frame3D::from_axes(pb0, Some(side_n), Some(side_rx));
                    side_faces.push(BRepFace {
                        face_index: 0,
                        entity_id: 0,
                        instance_id: 0,
                        shell_id: 1,
                        is_closed_shell: true,
                        is_void_shell: false,
                        surface_entity_id: 0,
                        surface: Surface3D::Plane { frame: side_frame },
                        same_sense: true,
                        bounds: vec![BRepBound {
                            is_outer: true,
                            orientation: true,
                            edges: vec![
                                BRepEdgeUse {
                                    edge_curve_id: eid_bot,
                                    start_point: pb0,
                                    end_point: pb1,
                                    curve: bot_curve,
                                    curve_same_sense: true,
                                    orientation: true,
                                },
                                BRepEdgeUse {
                                    edge_curve_id: eid_v1,
                                    start_point: pb1,
                                    end_point: pt1,
                                    curve: v1_curve,
                                    curve_same_sense: true,
                                    orientation: true,
                                },
                                BRepEdgeUse {
                                    edge_curve_id: eid_top,
                                    start_point: pt0,
                                    end_point: pt1,
                                    curve: top_curve,
                                    curve_same_sense: true,
                                    orientation: false,
                                },
                                BRepEdgeUse {
                                    edge_curve_id: eid_v0,
                                    start_point: pb0,
                                    end_point: pt0,
                                    curve: v0_curve,
                                    curve_same_sense: true,
                                    orientation: false,
                                },
                            ],
                            poly_loop: None,
                        }],
                        unit_scale_to_mm: 1.0,
                    });
                }
                Segment2D::Arc {
                    center,
                    radius,
                    ccw,
                    ..
                } => {
                    let c_bot = f.local_to_world(Vec3::new(center.x, center.y, z0));
                    let c_top = f.local_to_world(Vec3::new(center.x, center.y, z1));
                    let bot_cf = Frame3D::from_axes(c_bot, Some(f.z_axis), Some(f.x_axis));
                    let top_cf = Frame3D::from_axes(c_top, Some(f.z_axis), Some(f.x_axis));
                    let bot_curve = Curve3D::Circle {
                        frame: bot_cf,
                        radius,
                    };
                    let top_curve = Curve3D::Circle {
                        frame: top_cf,
                        radius,
                    };
                    top_edges.push(BRepEdgeUse {
                        edge_curve_id: eid_top,
                        start_point: pt0,
                        end_point: pt1,
                        curve: top_curve.clone(),
                        curve_same_sense: ccw,
                        orientation: true,
                    });
                    bot_edges_fwd.push(BRepEdgeUse {
                        edge_curve_id: eid_bot,
                        start_point: pb0,
                        end_point: pb1,
                        curve: bot_curve.clone(),
                        curve_same_sense: ccw,
                        orientation: true,
                    });

                    // For a CCW arc on a CCW outer contour (or CCW concave arc on CW hole?):
                    // Right-hand side of a CCW arc is radially OUTWARD (+r -> same_sense=true).
                    // Right-hand side of a CW arc is radially INWARD (-r -> same_sense=false).
                    // Since outer contour is CCW (material on left) and hole is CW (material on left),
                    // material is ALWAYS on the left of the oriented segment -> outward normal is ALWAYS to the right!
                    // Thus ccw == true => outward normal is +radial (same_sense=true);
                    //      ccw == false => outward normal is -radial (same_sense=false)!
                    side_faces.push(BRepFace {
                        face_index: 0,
                        entity_id: 0,
                        instance_id: 0,
                        shell_id: 1,
                        is_closed_shell: true,
                        is_void_shell: false,
                        surface_entity_id: 0,
                        surface: Surface3D::Cylinder {
                            frame: bot_cf,
                            radius,
                        },
                        same_sense: ccw,
                        bounds: vec![BRepBound {
                            is_outer: true,
                            orientation: true,
                            edges: vec![
                                BRepEdgeUse {
                                    edge_curve_id: eid_bot,
                                    start_point: pb0,
                                    end_point: pb1,
                                    curve: bot_curve,
                                    curve_same_sense: ccw,
                                    orientation: true,
                                },
                                BRepEdgeUse {
                                    edge_curve_id: eid_v1,
                                    start_point: pb1,
                                    end_point: pt1,
                                    curve: v1_curve,
                                    curve_same_sense: true,
                                    orientation: true,
                                },
                                BRepEdgeUse {
                                    edge_curve_id: eid_top,
                                    start_point: pt0,
                                    end_point: pt1,
                                    curve: top_curve,
                                    curve_same_sense: ccw,
                                    orientation: false,
                                },
                                BRepEdgeUse {
                                    edge_curve_id: eid_v0,
                                    start_point: pb0,
                                    end_point: pt0,
                                    curve: v0_curve,
                                    curve_same_sense: true,
                                    orientation: false,
                                },
                            ],
                            poly_loop: None,
                        }],
                        unit_scale_to_mm: 1.0,
                    });
                }
            }
        }

        // Reverse bottom cap loop so its orientation is CCW when viewed from -Z
        let mut bot_edges_rev: Vec<BRepEdgeUse> = bot_edges_fwd.into_iter().rev().collect();
        for e in &mut bot_edges_rev {
            e.orientation = !e.orientation;
        }
        top_bounds.push(BRepBound {
            is_outer,
            orientation: true,
            edges: top_edges,
            poly_loop: None,
        });
        bot_bounds.push(BRepBound {
            is_outer,
            orientation: true,
            edges: bot_edges_rev,
            poly_loop: None,
        });
    }

    let mut all_faces = Vec::with_capacity(side_faces.len() + 2);
    all_faces.push(BRepFace {
        face_index: 0,
        entity_id: 1,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 1,
        surface: Surface3D::Plane {
            frame: bot_cap_frame,
        },
        same_sense: true,
        bounds: bot_bounds,
        unit_scale_to_mm: 1.0,
    });
    all_faces.push(BRepFace {
        face_index: 1,
        entity_id: 2,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: 2,
        surface: Surface3D::Plane {
            frame: top_cap_frame,
        },
        same_sense: true,
        bounds: top_bounds,
        unit_scale_to_mm: 1.0,
    });
    for (idx, mut sf) in side_faces.into_iter().enumerate() {
        sf.face_index = (idx + 2) as u32;
        sf.entity_id = (idx + 3) as u32;
        sf.surface_entity_id = (idx + 3) as u32;
        all_faces.push(sf);
    }

    Ok(BRepSolid {
        name: "Extrude".to_owned(),
        faces: all_faces,
        mesh: None,
        recipe: SolidRecipe::Extrude {
            sketch: sk,
            height,
            z_start: z0,
        },
    })
}

// ============================================================================
// Revolve (2D `(r, z)` Profile -> Exact Analytical B-Rep Solid)
// ============================================================================

/// Revolve a closed polygonal `(r, z)` profile (`r >= 0`) around `frame.z_axis` by `angle_deg` (`0 < angle <= 360`).
pub fn revolve_polyline(
    pts_rz: &[[f64; 2]],
    angle_deg: f64,
    frame: Frame3D,
) -> Result<BRepSolid> {
    let mut clean: Vec<[f64; 2]> = Vec::with_capacity(pts_rz.len());
    for &p in pts_rz {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(OpenBrepError::GeometryError(
                "non-finite (r, z) coordinate in revolve profile".into(),
            ));
        }
        if p[0] < -1e-5 {
            return Err(OpenBrepError::GeometryError(
                "revolve profile radius r must be >= 0".into(),
            ));
        }
        let clamped = [p[0].max(0.0), p[1]];
        if clean
            .last()
            .is_none_or(|q| (q[0] - clamped[0]).hypot(q[1] - clamped[1]) > 1e-6)
        {
            clean.push(clamped);
        }
    }
    while clean.len() > 2
        && (clean[0][0] - clean.last().unwrap()[0]).hypot(clean[0][1] - clean.last().unwrap()[1])
            <= 1e-6
    {
        clean.pop();
    }
    if clean.len() < 3 {
        return Err(OpenBrepError::GeometryError(
            "revolve profile requires at least 3 distinct (r, z) points".into(),
        ));
    }
    let segs: Vec<ProfileSegmentRZ> = (0..clean.len())
        .map(|i| ProfileSegmentRZ::Line {
            p0: clean[i],
            p1: clean[(i + 1) % clean.len()],
        })
        .collect();
    revolve(&segs, angle_deg, frame)
}

/// Revolve a general closed `(r, z)` profile (`Line` + `Arc` segments, `r >= 0`) around `frame.z_axis`
/// by `angle_deg` (`0 < angle_deg <= 360`), creating exact `Plane`, `Cylinder`, `Cone`, `Torus`, and `Sphere` faces.
pub fn revolve(
    profile_rz: &[ProfileSegmentRZ],
    angle_deg: f64,
    frame: Frame3D,
) -> Result<BRepSolid> {
    if !angle_deg.is_finite() || angle_deg <= 1e-3 || angle_deg > 360.0 + 1e-6 {
        return Err(OpenBrepError::GeometryError(
            "revolve angle_deg must be in (0, 360]".into(),
        ));
    }
    if profile_rz.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "revolve profile is empty".into(),
        ));
    }

    // Orient profile CCW in (r, z) so material lies on the LEFT of each segment -> outward normal is (dz, -dr)!
    let sampled_2d = sample_profile_rz(profile_rz, 0.05);
    let area_rz = polygon_signed_area_2d(&sampled_2d);
    if area_rz.abs() < 1e-8 {
        return Err(OpenBrepError::GeometryError(
            "revolve profile has zero area".into(),
        ));
    }
    let segs: Vec<ProfileSegmentRZ> = if area_rz < 0.0 {
        profile_rz
            .iter()
            .rev()
            .map(|s| match *s {
                ProfileSegmentRZ::Line { p0, p1 } => ProfileSegmentRZ::Line { p0: p1, p1: p0 },
                ProfileSegmentRZ::Arc {
                    center,
                    radius,
                    start_angle,
                    end_angle,
                    ccw,
                } => ProfileSegmentRZ::Arc {
                    center,
                    radius,
                    start_angle: end_angle,
                    end_angle: start_angle,
                    ccw: !ccw,
                },
            })
            .collect()
    } else {
        profile_rz.to_vec()
    };

    let full_rev = angle_deg >= 359.999;
    let angle_rad = angle_deg.min(360.0).to_radians();

    let n = segs.len();
    let mut ring_eids: Vec<Option<u32>> = vec![None; n];
    let mut next_edge_id = 1u32;

    let seg_start = |s: &ProfileSegmentRZ| -> [f64; 2] {
        match *s {
            ProfileSegmentRZ::Line { p0, .. } => p0,
            ProfileSegmentRZ::Arc {
                center,
                radius,
                start_angle,
                ..
            } => [
                (center[0] + radius * start_angle.cos()).max(0.0),
                center[1] + radius * start_angle.sin(),
            ],
        }
    };
    let seg_end = |s: &ProfileSegmentRZ| -> [f64; 2] {
        match *s {
            ProfileSegmentRZ::Line { p1, .. } => p1,
            ProfileSegmentRZ::Arc {
                center,
                radius,
                end_angle,
                ..
            } => [
                (center[0] + radius * end_angle.cos()).max(0.0),
                center[1] + radius * end_angle.sin(),
            ],
        }
    };

    for (i, s) in segs.iter().enumerate() {
        let p0 = seg_start(s);
        if p0[0] > 1e-6 {
            ring_eids[i] = Some(next_edge_id);
            next_edge_id += 1;
        }
    }

    let mut faces: Vec<BRepFace> = Vec::new();
    let mut mer0_edges: Vec<BRepEdgeUse> = Vec::new();
    let mut mer1_edges: Vec<BRepEdgeUse> = Vec::new();

    let mk_circle_at = |r: f64, z: f64| -> (Vec3, Vec3, Curve3D) {
        let c_frame = Frame3D::from_axes(
            frame.local_to_world(Vec3::new(0.0, 0.0, z)),
            Some(frame.z_axis),
            Some(frame.x_axis),
        );
        let p_start = c_frame.local_to_world(Vec3::new(r, 0.0, 0.0));
        let p_end = if full_rev {
            p_start
        } else {
            let (s, c) = angle_rad.sin_cos();
            c_frame.local_to_world(Vec3::new(r * c, r * s, 0.0))
        };
        (p_start, p_end, Curve3D::Circle { frame: c_frame, radius: r })
    };

    let pt_at_phi = |rz: [f64; 2], phi: f64| -> Vec3 {
        let (s, c) = phi.sin_cos();
        frame.local_to_world(Vec3::new(rz[0] * c, rz[0] * s, rz[1]))
    };

    for (i, seg) in segs.iter().enumerate() {
        let j = (i + 1) % n;
        let p0 = seg_start(seg);
        let p1 = seg_end(seg);
        let r0 = p0[0];
        let z0 = p0[1];
        let r1 = p1[0];
        let z1 = p1[1];
        let seg_len = (r1 - r0).hypot(z1 - z0);
        if seg_len < 1e-6 {
            continue;
        }
        // Axis segment (r0 == 0 && r1 == 0) creates no revolved face, only closes meridian caps for partial rev
        let on_axis = r0 <= 1e-6 && r1 <= 1e-6;

        let eid_m0 = if !full_rev {
            let id = next_edge_id;
            next_edge_id += 1;
            Some(id)
        } else {
            None
        };
        let eid_m1 = if !full_rev {
            let id = next_edge_id;
            next_edge_id += 1;
            Some(id)
        } else {
            None
        };

        // Build meridian curves at phi=0 and phi=angle_rad for partial revolution
        let build_meridian_curve = |phi: f64| -> (Vec3, Vec3, Curve3D, bool) {
            let a = pt_at_phi(p0, phi);
            let b = pt_at_phi(p1, phi);
            match *seg {
                ProfileSegmentRZ::Line { .. } => (
                    a,
                    b,
                    Curve3D::Line {
                        origin: a,
                        dir: b.sub(a),
                    },
                    true,
                ),
                ProfileSegmentRZ::Arc {
                    center,
                    radius,
                    ccw,
                    ..
                } => {
                    let (sp, cp) = phi.sin_cos();
                    let rad_dir = frame.x_axis.scale(cp).add(frame.y_axis.scale(sp));
                    let tang_dir = frame.x_axis.scale(-sp).add(frame.y_axis.scale(cp));
                    // Plane of meridian: X_local = rad_dir, Y_local = +Z => Z_local = rad_dir x Z = -tang_dir
                    let m_frame = Frame3D::from_axes(
                        frame.local_to_world(Vec3::new(center[0] * cp, center[0] * sp, center[1])),
                        Some(tang_dir.neg()),
                        Some(rad_dir),
                    );
                    (
                        a,
                        b,
                        Curve3D::Circle {
                            frame: m_frame,
                            radius,
                        },
                        ccw,
                    )
                }
            }
        };

        if let (Some(em0), Some(em1)) = (eid_m0, eid_m1) {
            let (a0, b0, c0, ss0) = build_meridian_curve(0.0);
            let (a1, b1, c1, ss1) = build_meridian_curve(angle_rad);
            mer0_edges.push(BRepEdgeUse {
                edge_curve_id: em0,
                start_point: a0,
                end_point: b0,
                curve: c0,
                curve_same_sense: ss0,
                orientation: true,
            });
            mer1_edges.push(BRepEdgeUse {
                edge_curve_id: em1,
                start_point: a1,
                end_point: b1,
                curve: c1,
                curve_same_sense: ss1,
                orientation: true,
            });
        }

        if on_axis {
            continue;
        }

        // Helper to assemble bounds for a revolved segment (either 1-2 ring loops for 360° or 1 closed 3/4-edge loop for partial)
        let make_rev_bounds = |ring0_ori: bool, ring1_ori: bool| -> Vec<BRepBound> {
            if full_rev {
                let mut bounds = Vec::new();
                if let Some(e0) = ring_eids[i] {
                    let (ps, pe, c) = mk_circle_at(r0, z0);
                    bounds.push(BRepBound {
                        is_outer: r0 >= r1,
                        orientation: true,
                        edges: vec![BRepEdgeUse {
                            edge_curve_id: e0,
                            start_point: ps,
                            end_point: pe,
                            curve: c,
                            curve_same_sense: true,
                            orientation: ring0_ori,
                        }],
                        poly_loop: None,
                    });
                }
                if let Some(e1) = ring_eids[j] {
                    let (ps, pe, c) = mk_circle_at(r1, z1);
                    bounds.push(BRepBound {
                        is_outer: r1 > r0,
                        orientation: true,
                        edges: vec![BRepEdgeUse {
                            edge_curve_id: e1,
                            start_point: ps,
                            end_point: pe,
                            curve: c,
                            curve_same_sense: true,
                            orientation: ring1_ori,
                        }],
                        poly_loop: None,
                    });
                }
                bounds
            } else {
                let mut loop_edges = Vec::with_capacity(4);
                let (a0, b0, c0, ss0) = build_meridian_curve(0.0);
                let (a1, b1, c1, ss1) = build_meridian_curve(angle_rad);
                // Loop: ring0 (phi 0 -> ang), mer1 (p0 -> p1), ring1 (phi ang -> 0), mer0 (p1 -> p0)
                if let Some(e0) = ring_eids[i] {
                    let (ps, pe, c) = mk_circle_at(r0, z0);
                    loop_edges.push(BRepEdgeUse {
                        edge_curve_id: e0,
                        start_point: ps,
                        end_point: pe,
                        curve: c,
                        curve_same_sense: true,
                        orientation: true,
                    });
                }
                loop_edges.push(BRepEdgeUse {
                    edge_curve_id: eid_m1.unwrap_or(0),
                    start_point: a1,
                    end_point: b1,
                    curve: c1,
                    curve_same_sense: ss1,
                    orientation: true,
                });
                if let Some(e1) = ring_eids[j] {
                    let (ps, pe, c) = mk_circle_at(r1, z1);
                    loop_edges.push(BRepEdgeUse {
                        edge_curve_id: e1,
                        start_point: ps,
                        end_point: pe,
                        curve: c,
                        curve_same_sense: true,
                        orientation: false,
                    });
                }
                loop_edges.push(BRepEdgeUse {
                    edge_curve_id: eid_m0.unwrap_or(0),
                    start_point: a0,
                    end_point: b0,
                    curve: c0,
                    curve_same_sense: ss0,
                    orientation: false,
                });
                if !ring0_ori {
                    loop_edges.reverse();
                    for e in &mut loop_edges {
                        e.orientation = !e.orientation;
                    }
                }
                vec![BRepBound {
                    is_outer: true,
                    orientation: true,
                    edges: loop_edges,
                    poly_loop: None,
                }]
            }
        };

        match *seg {
            ProfileSegmentRZ::Line { .. } => {
                let dr = r1 - r0;
                let dz = z1 - z0;
                // Outward normal in (r, z) for CCW profile is (dz, -dr)
                if dz.abs() <= 1e-6 {
                    // Horizontal planar disk or annulus (normal = -sign(dr) * Z)
                    let n_up = dr < 0.0;
                    let n_dir = if n_up { frame.z_axis } else { frame.z_axis.neg() };
                    let p_frame = Frame3D::from_axes(
                        frame.local_to_world(Vec3::new(0.0, 0.0, z0)),
                        Some(n_dir),
                        Some(frame.x_axis),
                    );
                    // For n_up (+Z): outer larger circle is CCW (+u), inner smaller circle is CW (-u)
                    let (o0, o1) = if n_up {
                        (r0 > r1, r1 > r0)
                    } else {
                        (r0 < r1, r1 < r0)
                    };
                    faces.push(BRepFace {
                        face_index: 0,
                        entity_id: 0,
                        instance_id: 0,
                        shell_id: 1,
                        is_closed_shell: true,
                        is_void_shell: false,
                        surface_entity_id: 0,
                        surface: Surface3D::Plane { frame: p_frame },
                        same_sense: true,
                        bounds: make_rev_bounds(o0, o1),
                        unit_scale_to_mm: 1.0,
                    });
                } else if dr.abs() <= 1e-6 {
                    // Vertical cylindrical wall (outward normal = +sign(dz) * radial)
                    let is_outer_wall = dz > 0.0;
                    let r = 0.5 * (r0 + r1);
                    let cyl_frame = Frame3D::from_axes(
                        frame.local_to_world(Vec3::new(0.0, 0.0, z0.min(z1))),
                        Some(frame.z_axis),
                        Some(frame.x_axis),
                    );
                    let (o0, o1) = if is_outer_wall { (true, false) } else { (false, true) };
                    faces.push(BRepFace {
                        face_index: 0,
                        entity_id: 0,
                        instance_id: 0,
                        shell_id: 1,
                        is_closed_shell: true,
                        is_void_shell: false,
                        surface_entity_id: 0,
                        surface: Surface3D::Cylinder {
                            frame: cyl_frame,
                            radius: r,
                        },
                        same_sense: is_outer_wall,
                        bounds: make_rev_bounds(o0, o1),
                        unit_scale_to_mm: 1.0,
                    });
                } else {
                    // Conical frustum / taper / chamfer!
                    // Keep semi_angle > 0 by orienting cone axis from smaller radius to larger radius.
                    let (z_small, r_small, z_large, r_large) = if r0 < r1 {
                        (z0, r0, z1, r1)
                    } else {
                        (z1, r1, z0, r0)
                    };
                    let axis_up = z_large > z_small;
                    let cone_z = if axis_up { frame.z_axis } else { frame.z_axis.neg() };
                    let cone_frame = Frame3D::from_axes(
                        frame.local_to_world(Vec3::new(0.0, 0.0, z_small)),
                        Some(cone_z),
                        Some(frame.x_axis),
                    );
                    let semi_angle = (r_large - r_small).atan2((z_large - z_small).abs());
                    let cone_surf = Surface3D::Cone {
                        frame: cone_frame,
                        radius: r_small,
                        semi_angle,
                    };
                    // Outward desired normal in (r, z) is (dz, -dr) -> world direction at u=0:
                    let desired_n = frame.x_axis.scale(dz).add(frame.z_axis.scale(-dr));
                    // Cone surface normal at midpoint:
                    let mid_p = pt_at_phi([0.5 * (r0 + r1), 0.5 * (z0 + z1)], 0.0);
                    let (um, vm) = cone_surf.project_uv(mid_p);
                    let surf_n = cone_surf.normal(um, vm);
                    let same_sense = surf_n.dot(desired_n) >= 0.0;
                    // Ring orientation consistent with dS/du x dS/dv and same_sense
                    let (o0, o1) = if dz > 0.0 { (true, false) } else { (false, true) };
                    faces.push(BRepFace {
                        face_index: 0,
                        entity_id: 0,
                        instance_id: 0,
                        shell_id: 1,
                        is_closed_shell: true,
                        is_void_shell: false,
                        surface_entity_id: 0,
                        surface: cone_surf,
                        same_sense,
                        bounds: make_rev_bounds(o0, o1),
                        unit_scale_to_mm: 1.0,
                    });
                }
            }
            ProfileSegmentRZ::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                ccw,
            } => {
                // Arc revolved around Z -> Torus (if center.r > 0) or Sphere (if center.r == 0)
                let sweep = arc_sweep(start_angle, end_angle, ccw);
                let a_mid = start_angle + 0.5 * sweep;
                // Outward normal of CCW profile is right-hand of segment tangent!
                // Segment tangent at a_mid is (-sin a, cos a) if ccw else (+sin a, -cos a).
                // Right-hand of (tr, tz) is (tz, -tr):
                // If ccw: (cos a, sin a) -> radially OUTWARD from arc center!
                // If !ccw: (-cos a, -sin a) -> radially INWARD toward arc center!
                let desired_n = if ccw {
                    frame
                        .x_axis
                        .scale(a_mid.cos())
                        .add(frame.z_axis.scale(a_mid.sin()))
                } else {
                    frame
                        .x_axis
                        .scale(-a_mid.cos())
                        .add(frame.z_axis.scale(-a_mid.sin()))
                };

                let surf = if center[0] > 1e-6 {
                    let t_frame = Frame3D::from_axes(
                        frame.local_to_world(Vec3::new(0.0, 0.0, center[1])),
                        Some(frame.z_axis),
                        Some(frame.x_axis),
                    );
                    Surface3D::Torus {
                        frame: t_frame,
                        major_radius: center[0],
                        minor_radius: radius,
                    }
                } else {
                    let s_frame = Frame3D::from_axes(
                        frame.local_to_world(Vec3::new(0.0, 0.0, center[1])),
                        Some(frame.z_axis),
                        Some(frame.x_axis),
                    );
                    Surface3D::Sphere {
                        frame: s_frame,
                        radius,
                    }
                };
                let mid_rz = [
                    (center[0] + radius * a_mid.cos()).max(0.0),
                    center[1] + radius * a_mid.sin(),
                ];
                let (um, vm) = surf.project_uv(pt_at_phi(mid_rz, 0.0));
                let same_sense = surf.normal(um, vm).dot(desired_n) >= 0.0;
                // In (u, v) of torus/sphere, v increases along +a_mid (CCW in r-z).
                // When ccw (v increases from p0 to p1): ring0 is +u (if same_sense) and ring1 is -u.
                let (o0, o1) = if ccw == same_sense {
                    (true, false)
                } else {
                    (false, true)
                };
                faces.push(BRepFace {
                    face_index: 0,
                    entity_id: 0,
                    instance_id: 0,
                    shell_id: 1,
                    is_closed_shell: true,
                    is_void_shell: false,
                    surface_entity_id: 0,
                    surface: surf,
                    same_sense,
                    bounds: make_rev_bounds(o0, o1),
                    unit_scale_to_mm: 1.0,
                });
            }
        }
    }

    // Add planar meridian end caps for partial revolutions (< 360°)
    if !full_rev && !mer0_edges.is_empty() && !mer1_edges.is_empty() {
        // Start cap at phi = 0: outward normal is -Y (pointing opposite to +phi revolution)
        // Profile is CCW in (+X, +Z), which viewed from -Y IS CCW!
        let cap0_frame = Frame3D::from_axes(frame.origin, Some(frame.y_axis.neg()), Some(frame.x_axis));
        faces.push(BRepFace {
            face_index: 0,
            entity_id: 0,
            instance_id: 0,
            shell_id: 1,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: 0,
            surface: Surface3D::Plane { frame: cap0_frame },
            same_sense: true,
            bounds: vec![BRepBound {
                is_outer: true,
                orientation: true,
                edges: mer0_edges,
                poly_loop: None,
            }],
            unit_scale_to_mm: 1.0,
        });

        // End cap at phi = angle_rad: outward normal is +tang_dir(angle_rad)
        let (sa, ca) = angle_rad.sin_cos();
        let rad1 = frame.x_axis.scale(ca).add(frame.y_axis.scale(sa));
        let tang1 = frame.x_axis.scale(-sa).add(frame.y_axis.scale(ca));
        let cap1_frame = Frame3D::from_axes(frame.origin, Some(tang1), Some(rad1));
        let mut mer1_rev: Vec<BRepEdgeUse> = mer1_edges.into_iter().rev().collect();
        for e in &mut mer1_rev {
            e.orientation = !e.orientation;
        }
        faces.push(BRepFace {
            face_index: 0,
            entity_id: 0,
            instance_id: 0,
            shell_id: 1,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: 0,
            surface: Surface3D::Plane { frame: cap1_frame },
            same_sense: true,
            bounds: vec![BRepBound {
                is_outer: true,
                orientation: true,
                edges: mer1_rev,
                poly_loop: None,
            }],
            unit_scale_to_mm: 1.0,
        });
    }

    for (idx, f) in faces.iter_mut().enumerate() {
        f.face_index = idx as u32;
        f.entity_id = (idx + 1) as u32;
        f.surface_entity_id = (idx + 1) as u32;
    }

    Ok(BRepSolid {
        name: "Revolve".to_owned(),
        faces,
        mesh: None,
        recipe: SolidRecipe::Revolve {
            profile_rz: segs,
            angle_deg: angle_deg.min(360.0),
            frame,
        },
    })
}

pub(crate) fn sample_profile_rz(segs: &[ProfileSegmentRZ], tol: f64) -> Vec<Vec2> {
    let mut pts: Vec<Vec2> = Vec::new();
    for seg in segs {
        let mut sub = match *seg {
            ProfileSegmentRZ::Line { p0, p1 } => {
                vec![Vec2::new(p0[0], p0[1]), Vec2::new(p1[0], p1[1])]
            }
            ProfileSegmentRZ::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                ccw,
            } => {
                let sweep = arc_sweep(start_angle, end_angle, ccw);
                let step = chord_angle_step(radius, tol);
                let n = ((sweep.abs() / step).ceil() as usize).clamp(6, 96);
                (0..=n)
                    .map(|k| {
                        let a = start_angle + sweep * (k as f64 / n as f64);
                        Vec2::new(
                            (center[0] + radius * a.cos()).max(0.0),
                            center[1] + radius * a.sin(),
                        )
                    })
                    .collect()
            }
        };
        if let Some(&last) = pts.last() {
            if !sub.is_empty() && last.dist(sub[0]) < 1e-6 {
                sub.remove(0);
            }
        }
        pts.extend(sub);
    }
    while pts.len() > 2 && pts[0].dist(*pts.last().unwrap_or(&pts[0])) < 1e-6 {
        pts.pop();
    }
    pts
}

// ============================================================================
// Direct Watertight Mesh Generators (Zero Open Edges, Exact Shared Seams)
// ============================================================================

fn circle_segments(radius: f64, tol: f64) -> usize {
    let step = chord_angle_step(radius, tol);
    let n = ((TAU / step).ceil() as usize).clamp(32, 128);
    // Round up to a multiple of 4 so cardinal angles (0, pi/2, pi, 3*pi/2) are exact mesh vertices.
    n.div_ceil(4) * 4
}

pub(crate) fn watertight_mesh_box(frame: Frame3D, sx: f64, sy: f64, sz: f64) -> SolidMesh {
    let p = |x: f64, y: f64, z: f64| frame.local_to_world(Vec3::new(x, y, z));
    let positions = vec![
        p(0.0, 0.0, 0.0), // 0
        p(sx, 0.0, 0.0),  // 1
        p(sx, sy, 0.0),   // 2
        p(0.0, sy, 0.0),  // 3
        p(0.0, 0.0, sz),  // 4
        p(sx, 0.0, sz),   // 5
        p(sx, sy, sz),    // 6
        p(0.0, sy, sz),   // 7
    ];
    let triangles = vec![
        [0, 3, 2], [0, 2, 1], // f0 bottom
        [4, 5, 6], [4, 6, 7], // f1 top
        [0, 1, 5], [0, 5, 4], // f2 front
        [3, 7, 6], [3, 6, 2], // f3 back
        [0, 4, 7], [0, 7, 3], // f4 left
        [1, 2, 6], [1, 6, 5], // f5 right
    ];
    let face_ids = vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5];
    SolidMesh {
        positions,
        triangles,
        face_ids,
    }
}

pub(crate) fn watertight_mesh_cylinder(
    frame: Frame3D,
    radius: f64,
    height: f64,
    tol: f64,
) -> SolidMesh {
    let n = circle_segments(radius, tol);
    let mut positions = Vec::with_capacity(2 * n + 2);
    let mut triangles = Vec::with_capacity(4 * n);
    let mut face_ids = Vec::with_capacity(4 * n);

    for i in 0..n {
        let a = TAU * (i as f64 / n as f64);
        let (s, c) = a.sin_cos();
        positions.push(frame.local_to_world(Vec3::new(radius * c, radius * s, 0.0)));
    }
    for i in 0..n {
        let a = TAU * (i as f64 / n as f64);
        let (s, c) = a.sin_cos();
        positions.push(frame.local_to_world(Vec3::new(radius * c, radius * s, height)));
    }
    let bot_c = (2 * n) as u32;
    let top_c = (2 * n + 1) as u32;
    positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, 0.0)));
    positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, height)));

    for i in 0..n {
        let next = (i + 1) % n;
        let b0 = i as u32;
        let b1 = next as u32;
        let t0 = (n + i) as u32;
        let t1 = (n + next) as u32;
        // Lateral wall (face 0)
        triangles.push([b0, b1, t1]);
        triangles.push([b0, t1, t0]);
        face_ids.extend_from_slice(&[0, 0]);
        // Bottom cap (face 1)
        triangles.push([bot_c, b1, b0]);
        face_ids.push(1);
        // Top cap (face 2)
        triangles.push([top_c, t0, t1]);
        face_ids.push(2);
    }

    SolidMesh {
        positions,
        triangles,
        face_ids,
    }
}

pub(crate) fn watertight_mesh_cone(
    frame: Frame3D,
    r_bottom: f64,
    r_top: f64,
    height: f64,
    tol: f64,
) -> SolidMesh {
    let r_max = r_bottom.max(r_top);
    let n = circle_segments(r_max, tol);
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    let mut face_ids = Vec::new();

    if r_top <= 1e-6 {
        for i in 0..n {
            let a = TAU * (i as f64 / n as f64);
            positions.push(frame.local_to_world(Vec3::new(r_bottom * a.cos(), r_bottom * a.sin(), 0.0)));
        }
        let apex = n as u32;
        let bot_c = (n + 1) as u32;
        positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, height)));
        positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, 0.0)));
        for i in 0..n {
            let next = (i + 1) % n;
            triangles.push([i as u32, next as u32, apex]);
            face_ids.push(0);
            triangles.push([bot_c, next as u32, i as u32]);
            face_ids.push(1);
        }
    } else if r_bottom <= 1e-6 {
        for i in 0..n {
            let a = TAU * (i as f64 / n as f64);
            positions.push(frame.local_to_world(Vec3::new(r_top * a.cos(), r_top * a.sin(), height)));
        }
        let apex = n as u32;
        let top_c = (n + 1) as u32;
        positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, 0.0)));
        positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, height)));
        for i in 0..n {
            let next = (i + 1) % n;
            triangles.push([apex, next as u32, i as u32]);
            face_ids.push(0);
            triangles.push([top_c, i as u32, next as u32]);
            face_ids.push(1);
        }
    } else {
        for i in 0..n {
            let a = TAU * (i as f64 / n as f64);
            positions.push(frame.local_to_world(Vec3::new(r_bottom * a.cos(), r_bottom * a.sin(), 0.0)));
        }
        for i in 0..n {
            let a = TAU * (i as f64 / n as f64);
            positions.push(frame.local_to_world(Vec3::new(r_top * a.cos(), r_top * a.sin(), height)));
        }
        let bot_c = (2 * n) as u32;
        let top_c = (2 * n + 1) as u32;
        positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, 0.0)));
        positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, height)));
        for i in 0..n {
            let next = (i + 1) % n;
            let (b0, b1, t0, t1) = (i as u32, next as u32, (n + i) as u32, (n + next) as u32);
            triangles.push([b0, b1, t1]);
            triangles.push([b0, t1, t0]);
            face_ids.extend_from_slice(&[0, 0]);
            triangles.push([bot_c, b1, b0]);
            face_ids.push(1);
            triangles.push([top_c, t0, t1]);
            face_ids.push(2);
        }
    }

    SolidMesh {
        positions,
        triangles,
        face_ids,
    }
}

pub(crate) fn watertight_mesh_sphere(frame: Frame3D, radius: f64, tol: f64) -> SolidMesh {
    let nu = circle_segments(radius, tol);
    let nv = (nu / 2).max(16);
    let mut positions = Vec::with_capacity((nv - 1) * nu + 2);
    let mut triangles = Vec::new();
    let mut face_ids = Vec::new();

    let south_idx = 0u32;
    positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, -radius)));
    for j in 1..nv {
        let lat = -FRAC_PI_2 + PI * (j as f64 / nv as f64);
        let (sl, cl) = lat.sin_cos();
        for i in 0..nu {
            let lon = TAU * (i as f64 / nu as f64);
            let (su, cu) = lon.sin_cos();
            positions.push(frame.local_to_world(Vec3::new(radius * cl * cu, radius * cl * su, radius * sl)));
        }
    }
    let north_idx = positions.len() as u32;
    positions.push(frame.local_to_world(Vec3::new(0.0, 0.0, radius)));

    let ring_v = |ring: usize, i: usize| -> u32 { (1 + ring * nu + (i % nu)) as u32 };
    for i in 0..nu {
        let fid = if i < nu / 2 { 0 } else { 1 };
        triangles.push([south_idx, ring_v(0, i + 1), ring_v(0, i)]);
        face_ids.push(fid);
    }
    for r in 0..(nv - 2) {
        for i in 0..nu {
            let fid = if i < nu / 2 { 0 } else { 1 };
            let a = ring_v(r, i);
            let b = ring_v(r, i + 1);
            let c = ring_v(r + 1, i + 1);
            let d = ring_v(r + 1, i);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            face_ids.extend_from_slice(&[fid, fid]);
        }
    }
    let last_ring = nv - 2;
    for i in 0..nu {
        let fid = if i < nu / 2 { 0 } else { 1 };
        triangles.push([ring_v(last_ring, i), ring_v(last_ring, i + 1), north_idx]);
        face_ids.push(fid);
    }

    SolidMesh {
        positions,
        triangles,
        face_ids,
    }
}

pub(crate) fn watertight_mesh_torus(
    frame: Frame3D,
    major_radius: f64,
    minor_radius: f64,
    tol: f64,
) -> SolidMesh {
    let nu = circle_segments(major_radius + minor_radius, tol);
    let nv = circle_segments(minor_radius, tol);
    let mut positions = Vec::with_capacity(nu * nv);
    let mut triangles = Vec::with_capacity(2 * nu * nv);
    let mut face_ids = Vec::with_capacity(2 * nu * nv);

    for i in 0..nu {
        let u = TAU * (i as f64 / nu as f64);
        let (su, cu) = u.sin_cos();
        for j in 0..nv {
            let v = TAU * (j as f64 / nv as f64);
            let (sv, cv) = v.sin_cos();
            let r = major_radius + minor_radius * cv;
            positions.push(frame.local_to_world(Vec3::new(r * cu, r * su, minor_radius * sv)));
        }
    }

    for i in 0..nu {
        let ni = (i + 1) % nu;
        for j in 0..nv {
            let nj = (j + 1) % nv;
            let a = (i * nv + j) as u32;
            let b = (ni * nv + j) as u32;
            let c = (ni * nv + nj) as u32;
            let d = (i * nv + nj) as u32;
            let fid = (usize::from(i >= nu / 2) + 2 * usize::from(j >= nv / 2)) as u32;
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            face_ids.extend_from_slice(&[fid, fid]);
        }
    }

    SolidMesh {
        positions,
        triangles,
        face_ids,
    }
}

pub(crate) fn watertight_mesh_extrude(
    sketch: &Sketch2D,
    height: f64,
    z_start: f64,
    tol: f64,
) -> SolidMesh {
    let z0 = z_start;
    let z1 = z_start + height;
    let f = sketch.frame;

    let mut outer_pts = sketch.outer.sample(tol);
    if polygon_signed_area_2d(&outer_pts) < 0.0 {
        outer_pts.reverse();
    }
    let mut hole_polys: Vec<Vec<Vec2>> = Vec::with_capacity(sketch.holes.len());
    for h in &sketch.holes {
        let mut hp = h.sample(tol);
        if polygon_signed_area_2d(&hp) > 0.0 {
            hp.reverse();
        }
        if hp.len() >= 3 {
            hole_polys.push(hp);
        }
    }

    let (cap_verts_2d, cap_tris) = triangulate_polygon_with_holes(&outer_pts, &hole_polys);

    // Build shared vertex table for bottom & top caps so side quads share exact edge vertices!
    let mut positions: Vec<Vec3> = Vec::with_capacity(cap_verts_2d.len() * 2 + 64);
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();

    let n_cap = cap_verts_2d.len();
    for &p2 in &cap_verts_2d {
        positions.push(f.local_to_world(Vec3::new(p2.x, p2.y, z0)));
    }
    for &p2 in &cap_verts_2d {
        positions.push(f.local_to_world(Vec3::new(p2.x, p2.y, z1)));
    }

    // Bottom cap (face 0, reversed winding) & Top cap (face 1, CCW winding)
    for k in (0..cap_tris.len()).step_by(3) {
        let (a, b, c) = (cap_tris[k], cap_tris[k + 1], cap_tris[k + 2]);
        triangles.push([a, c, b]);
        face_ids.push(0);
        triangles.push([a + n_cap as u32, b + n_cap as u32, c + n_cap as u32]);
        face_ids.push(1);
    }

    // Side walls for outer contour and every hole contour (welded cleanly onto cap vertices)
    let mut next_fid = 2u32;
    let mut rings: Vec<&[Vec2]> = Vec::with_capacity(1 + hole_polys.len());
    rings.push(&outer_pts);
    for hp in &hole_polys {
        rings.push(hp);
    }
    for ring in rings {
        let rn = ring.len();
        let base = positions.len() as u32;
        for &p2 in ring {
            positions.push(f.local_to_world(Vec3::new(p2.x, p2.y, z0)));
        }
        for &p2 in ring {
            positions.push(f.local_to_world(Vec3::new(p2.x, p2.y, z1)));
        }
        for i in 0..rn {
            let j = (i + 1) % rn;
            let b0 = base + i as u32;
            let b1 = base + j as u32;
            let t0 = base + (rn + i) as u32;
            let t1 = base + (rn + j) as u32;
            triangles.push([b0, b1, t1]);
            triangles.push([b0, t1, t0]);
            face_ids.extend_from_slice(&[next_fid, next_fid]);
        }
        next_fid += 1;
    }

    let mut sm = SolidMesh {
        positions,
        triangles,
        face_ids,
    };
    sm.weld_vertices(1e-6);
    sm.ensure_outward_orientation();
    sm
}

pub(crate) fn watertight_mesh_revolve(
    profile_rz: &[ProfileSegmentRZ],
    angle_deg: f64,
    frame: Frame3D,
    tol: f64,
) -> SolidMesh {
    let mut pts = sample_profile_rz(profile_rz, tol);
    if polygon_signed_area_2d(&pts) < 0.0 {
        pts.reverse();
    }
    let m = pts.len();
    if m < 3 {
        return SolidMesh::empty();
    }
    let max_r = pts.iter().map(|p| p.x).fold(0.5_f64, f64::max);
    let full = angle_deg >= 359.999;
    let ang_rad = angle_deg.min(360.0).to_radians();
    let nu_raw = (((ang_rad / chord_angle_step(max_r, tol)).ceil()) as usize).clamp(16, 128);
    let nu = if full {
        nu_raw.max(32).div_ceil(4) * 4
    } else {
        nu_raw.div_ceil(2) * 2
    };
    let n_slices = if full { nu } else { nu + 1 };

    let mut positions: Vec<Vec3> = Vec::with_capacity(n_slices * m);
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();

    for si in 0..n_slices {
        let phi = ang_rad * (si as f64 / nu as f64);
        let (sp, cp) = phi.sin_cos();
        for &p in &pts {
            let r = p.x.max(0.0);
            positions.push(frame.local_to_world(Vec3::new(r * cp, r * sp, p.y)));
        }
    }

    let v_idx = |si: usize, pi: usize| -> u32 { (si * m + pi) as u32 };
    for si in 0..nu {
        let ns = if full { (si + 1) % nu } else { si + 1 };
        for pi in 0..m {
            let np = (pi + 1) % m;
            let r0 = pts[pi].x;
            let r1 = pts[np].x;
            if r0 <= 1e-6 && r1 <= 1e-6 {
                continue;
            }
            let a = v_idx(si, pi);
            let b = v_idx(ns, pi);
            let c = v_idx(ns, np);
            let d = v_idx(si, np);
            if r0 <= 1e-6 {
                triangles.push([a, c, d]);
                face_ids.push(pi as u32);
            } else if r1 <= 1e-6 {
                triangles.push([a, b, c]);
                face_ids.push(pi as u32);
            } else {
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
                face_ids.extend_from_slice(&[pi as u32, pi as u32]);
            }
        }
    }

    // End caps for partial revolution
    if !full {
        let (cap_v, cap_t) = triangulate_polygon_with_holes(&pts, &[]);
        let base0 = positions.len() as u32;
        for &p in &cap_v {
            positions.push(frame.local_to_world(Vec3::new(p.x.max(0.0), 0.0, p.y)));
        }
        let base1 = positions.len() as u32;
        let (sa, ca) = ang_rad.sin_cos();
        for &p in &cap_v {
            let r = p.x.max(0.0);
            positions.push(frame.local_to_world(Vec3::new(r * ca, r * sa, p.y)));
        }
        for k in (0..cap_t.len()).step_by(3) {
            let (i0, i1, i2) = (cap_t[k], cap_t[k + 1], cap_t[k + 2]);
            triangles.push([base0 + i0, base0 + i1, base0 + i2]);
            face_ids.push(m as u32);
            triangles.push([base1 + i0, base1 + i2, base1 + i1]);
            face_ids.push((m + 1) as u32);
        }
    }

    let mut sm = SolidMesh {
        positions,
        triangles,
        face_ids,
    };
    sm.weld_vertices(1e-6);
    sm.ensure_outward_orientation();
    sm
}

// ============================================================================
// Convert Watertight Mesh -> Coplanar-Merged Planar B-Rep Faces (for STEP / AFR)
// ============================================================================

/// Convert a watertight `SolidMesh` into clean `BRepFace`s (merging adjacent coplanar triangles
/// with matching normal & `face_id` into planar faces with exact shared `edge_curve_id`s).
pub fn mesh_to_planar_brep_faces(mesh: &SolidMesh, shell_id: u32) -> Vec<BRepFace> {
    if mesh.triangles.is_empty() {
        return Vec::new();
    }
    let n_tri = mesh.triangles.len();
    let mut tri_normals: Vec<Vec3> = Vec::with_capacity(n_tri);
    for &[a, b, c] in &mesh.triangles {
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let pc = mesh.positions[c as usize];
        tri_normals.push(pb.sub(pa).cross(pc.sub(pa)).normalize_or(Vec3::Z));
    }

    // Build triangle adjacency across undirected edges
    let mut edge_to_tris: FxHashMap<(u32, u32), Vec<usize>> = FxHashMap::default();
    for (ti, &[a, b, c]) in mesh.triangles.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u < v { (u, v) } else { (v, u) };
            edge_to_tris.entry(key).or_default().push(ti);
        }
    }

    // BFS merge coplanar adjacent triangles with matching face_id & normal
    let mut visited = vec![false; n_tri];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for start in 0..n_tri {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let n0 = tri_normals[start];
        let fid0 = mesh.face_ids.get(start).copied().unwrap_or(0);
        let p_ref = mesh.positions[mesh.triangles[start][0] as usize];
        let mut queue = vec![start];
        let mut comp = vec![start];
        while let Some(cur) = queue.pop() {
            let [a, b, c] = mesh.triangles[cur];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(nbrs) = edge_to_tris.get(&key) {
                    for &nb in nbrs {
                        if visited[nb] {
                            continue;
                        }
                        if mesh.face_ids.get(nb).copied().unwrap_or(0) != fid0 {
                            continue;
                        }
                        if tri_normals[nb].dot(n0) < 0.999_995 {
                            continue;
                        }
                        let t_nb = mesh.triangles[nb];
                        let coplanar = t_nb
                            .iter()
                            .all(|&vi| (mesh.positions[vi as usize].sub(p_ref).dot(n0)).abs() < 1e-4);
                        if coplanar {
                            visited[nb] = true;
                            queue.push(nb);
                            comp.push(nb);
                        }
                    }
                }
            }
        }
        groups.push(comp);
    }

    // Assign shared canonical edge_curve_ids by undirected vertex pair (u_min, u_max)
    let mut canonical_edge_ids: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut next_eid = 1u32;
    let mut get_edge_id = |u: u32, v: u32| -> (u32, bool) {
        let (a, b, fwd) = if u < v { (u, v, true) } else { (v, u, false) };
        let id = *canonical_edge_ids.entry((a, b)).or_insert_with(|| {
            let cur = next_eid;
            next_eid += 1;
            cur
        });
        (id, fwd)
    };

    let mut faces: Vec<BRepFace> = Vec::with_capacity(groups.len());
    for group in groups {
        // Compute boundary directed edges of this coplanar patch (interior shared edges cancel out!)
        let mut dir_edge_set: FxHashMap<(u32, u32), i32> = FxHashMap::default();
        let mut avg_n = Vec3::ZERO;
        for &ti in &group {
            let [a, b, c] = mesh.triangles[ti];
            let pa = mesh.positions[a as usize];
            let pb = mesh.positions[b as usize];
            let pc = mesh.positions[c as usize];
            avg_n = avg_n.add(pb.sub(pa).cross(pc.sub(pa)));
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if let Some(cnt) = dir_edge_set.get_mut(&(v, u)) {
                    *cnt -= 1;
                    if *cnt == 0 {
                        dir_edge_set.remove(&(v, u));
                    }
                } else {
                    *dir_edge_set.entry((u, v)).or_insert(0) += 1;
                }
            }
        }
        let Some(normal) = avg_n.normalize() else {
            continue;
        };

        // Chain directed boundary edges into closed loops
        let mut adj: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for (&(u, v), &cnt) in &dir_edge_set {
            for _ in 0..cnt {
                adj.entry(u).or_default().push(v);
            }
        }
        let mut loops_v: Vec<Vec<u32>> = Vec::new();
        while let Some((&start_u, _)) = adj.iter().find(|(_, vs)| !vs.is_empty()) {
            let mut ring = vec![start_u];
            let mut cur = start_u;
            let mut guard = dir_edge_set.len() + 4;
            while guard > 0 {
                guard -= 1;
                let next_v = adj.get_mut(&cur).and_then(Vec::pop);
                let Some(nv) = next_v else { break };
                if nv == start_u {
                    break;
                }
                ring.push(nv);
                cur = nv;
            }
            if ring.len() >= 3 {
                loops_v.push(ring);
            }
        }

        // If complex non-manifold vertex caused broken chaining, fall back to individual triangles of this group
        let chain_ok = !loops_v.is_empty() && adj.values().all(Vec::is_empty);
        if !chain_ok {
            for &ti in &group {
                let [a, b, c] = mesh.triangles[ti];
                let pa = mesh.positions[a as usize];
                let pb = mesh.positions[b as usize];
                let pc = mesh.positions[c as usize];
                let Some(tn) = pb.sub(pa).cross(pc.sub(pa)).normalize() else {
                    continue;
                };
                let frame = Frame3D::from_axes(pa, Some(tn), pb.sub(pa).normalize());
                let edges = [(a, b), (b, c), (c, a)]
                    .into_iter()
                    .map(|(u, v)| {
                        let (eid, fwd) = get_edge_id(u, v);
                        let (s, e) = if fwd { (u, v) } else { (v, u) };
                        let ps = mesh.positions[s as usize];
                        let pe = mesh.positions[e as usize];
                        BRepEdgeUse {
                            edge_curve_id: eid,
                            start_point: ps,
                            end_point: pe,
                            curve: Curve3D::Line {
                                origin: ps,
                                dir: pe.sub(ps),
                            },
                            curve_same_sense: true,
                            orientation: fwd,
                        }
                    })
                    .collect();
                let fidx = faces.len() as u32;
                faces.push(BRepFace {
                    face_index: fidx,
                    entity_id: fidx + 1,
                    instance_id: 0,
                    shell_id,
                    is_closed_shell: true,
                    is_void_shell: false,
                    surface_entity_id: fidx + 1,
                    surface: Surface3D::Plane { frame },
                    same_sense: true,
                    bounds: vec![BRepBound {
                        is_outer: true,
                        orientation: true,
                        edges,
                        poly_loop: None,
                    }],
                    unit_scale_to_mm: 1.0,
                });
            }
            continue;
        }

        let p0 = mesh.positions[loops_v[0][0] as usize];
        let p1 = mesh.positions[loops_v[0][1] as usize];
        let frame = Frame3D::from_axes(p0, Some(normal), p1.sub(p0).normalize());

        // Find largest-area loop as FACE_OUTER_BOUND
        let mut loop_areas: Vec<(usize, f64)> = loops_v
            .iter()
            .enumerate()
            .map(|(li, lv)| {
                let pts2: Vec<Vec2> = lv
                    .iter()
                    .map(|&vi| {
                        let l = frame.world_to_local(mesh.positions[vi as usize]);
                        Vec2::new(l.x, l.y)
                    })
                    .collect();
                (li, polygon_signed_area_2d(&pts2).abs())
            })
            .collect();
        loop_areas.sort_by(|a, b| b.1.total_cmp(&a.1));
        let outer_li = loop_areas.first().map_or(0, |&(li, _)| li);

        let mut bounds = Vec::with_capacity(loops_v.len());
        for (li, lv) in loops_v.into_iter().enumerate() {
            let mut edges = Vec::with_capacity(lv.len());
            for k in 0..lv.len() {
                let u = lv[k];
                let v = lv[(k + 1) % lv.len()];
                let (eid, fwd) = get_edge_id(u, v);
                let (s, e) = if fwd { (u, v) } else { (v, u) };
                let ps = mesh.positions[s as usize];
                let pe = mesh.positions[e as usize];
                edges.push(BRepEdgeUse {
                    edge_curve_id: eid,
                    start_point: ps,
                    end_point: pe,
                    curve: Curve3D::Line {
                        origin: ps,
                        dir: pe.sub(ps),
                    },
                    curve_same_sense: true,
                    orientation: fwd,
                });
            }
            bounds.push(BRepBound {
                is_outer: li == outer_li,
                orientation: true,
                edges,
                poly_loop: None,
            });
        }

        let fidx = faces.len() as u32;
        faces.push(BRepFace {
            face_index: fidx,
            entity_id: fidx + 1,
            instance_id: 0,
            shell_id,
            is_closed_shell: true,
            is_void_shell: false,
            surface_entity_id: fidx + 1,
            surface: Surface3D::Plane { frame },
            same_sense: true,
            bounds,
            unit_scale_to_mm: 1.0,
        });
    }

    faces
}

// ============================================================================
// 2D Geometry Helpers
// ============================================================================

pub(crate) fn polygon_signed_area_2d(pts: &[Vec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        s += a.x * b.y - b.x * a.y;
    }
    0.5 * s
}

/// Exact analytical area of a `Contour2D` (exact circular sectors for `Arc` segments).
fn exact_contour_area(contour: &Contour2D) -> f64 {
    let mut area = 0.0_f64;
    for seg in &contour.segments {
        match *seg {
            Segment2D::Line { p0, p1 } => {
                area += 0.5 * (p0.x * p1.y - p1.x * p0.y);
            }
            Segment2D::Arc {
                center: _,
                radius,
                start_angle,
                end_angle,
                ccw,
            } => {
                let sweep = arc_sweep(start_angle, end_angle, ccw);
                if sweep.abs() >= TAU - 1e-6 {
                    area += if ccw { PI } else { -PI } * radius * radius;
                } else {
                    let p0 = seg.start_point();
                    let p1 = seg.end_point();
                    // Chord shoelace term + exact circular segment area
                    let chord_term = 0.5 * (p0.x * p1.y - p1.x * p0.y);
                    let seg_area = 0.5 * radius * radius * (sweep - sweep.sin());
                    area += chord_term + seg_area;
                }
            }
        }
    }
    area
}

/// Exact Pappus-Guldinus volume of a revolved `(r, z)` profile (`angle_deg` in `(0, 360]`).
fn exact_revolve_volume(segs: &[ProfileSegmentRZ], angle_deg: f64) -> f64 {
    let ang_rad = angle_deg.clamp(0.0, 360.0).to_radians();
    // Subdivide arcs finely (64 steps) and apply exact frustum divergence integral:
    // V = (ang_rad / 6) * |sum (z1 - z0) * (r0^2 + r0*r1 + r1^2)|
    let pts = sample_profile_rz(segs, 0.002);
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let r0 = a.x.max(0.0);
        let r1 = b.x.max(0.0);
        acc += (b.y - a.y) * (r0 * r0 + r0 * r1 + r1 * r1);
    }
    (ang_rad / 6.0) * acc.abs()
}

pub(crate) fn point_in_poly_2d(p: Vec2, poly: &[Vec2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + 1e-30) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn segments_strictly_intersect_2d(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b.sub(a);
    let cd = d.sub(c);
    let denom = ab.cross(cd);
    if denom.abs() < 1e-12 {
        return false;
    }
    let ac = c.sub(a);
    let t = ac.cross(cd) / denom;
    let u = ac.cross(ab) / denom;
    t > 1e-7 && t < 1.0 - 1e-7 && u > 1e-7 && u < 1.0 - 1e-7
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_six_analytical_primitives_watertight_and_exact_volume() {
        let f = Frame3D::default();

        let b = make_box(40.0, 25.0, 10.0, f).unwrap();
        assert!((b.volume() - 10_000.0).abs() < 1e-6);
        assert!(b.is_watertight());
        assert_eq!(b.faces.len(), 6);

        let c = make_cylinder(10.0, 30.0, f).unwrap();
        assert!((c.volume() - PI * 100.0 * 30.0).abs() < 1e-4);
        assert!(c.is_watertight());

        let cone = make_cone(12.0, 4.0, 20.0, f).unwrap();
        let exp_cone = (PI * 20.0 / 3.0) * (144.0 + 48.0 + 16.0);
        assert!((cone.volume() - exp_cone).abs() < 1e-4);
        assert!(cone.is_watertight());

        let sph = make_sphere(15.0, f).unwrap();
        assert!((sph.volume() - (4.0 / 3.0) * PI * 15.0_f64.powi(3)).abs() < 1e-3);
        assert!(sph.is_watertight());

        let tor = make_torus(25.0, 6.0, f).unwrap();
        assert!((tor.volume() - 2.0 * PI * PI * 25.0 * 36.0).abs() < 1e-3);
        assert!(tor.is_watertight());
    }

    #[test]
    fn test_sketch2d_extrude_with_holes_and_revolve_shaft() {
        let outer = Contour2D::rectangle(0.0, 0.0, 100.0, 60.0, 8.0, 0.0).unwrap();
        let mut sk = Sketch2D::on_xy(0.0, outer);
        sk.add_hole(Contour2D::circle(-20.0, 0.0, 6.0).unwrap());
        sk.add_hole(Contour2D::slot(20.0, 0.0, 24.0, 10.0).unwrap());
        let solid = extrude(&sk, 15.0, 1.0, false).unwrap();
        assert!(solid.is_watertight());
        let exp_area = 100.0 * 60.0 - (4.0 - PI) * 64.0 - PI * 36.0 - (14.0 * 10.0 + PI * 25.0);
        let exp_vol = exp_area * 15.0;
        assert!((solid.volume() - exp_vol).abs() / exp_vol < 0.005);

        // Stepped shaft revolve
        let shaft = revolve_polyline(
            &[
                [0.0, 0.0],
                [20.0, 0.0],
                [20.0, 30.0],
                [12.0, 30.0],
                [12.0, 60.0],
                [0.0, 60.0],
            ],
            360.0,
            Frame3D::default(),
        )
        .unwrap();
        let exp_shaft = PI * (400.0 * 30.0 + 144.0 * 30.0);
        assert!((shaft.volume() - exp_shaft).abs() / exp_shaft < 0.005);
        assert!(shaft.is_watertight());
    }
}
