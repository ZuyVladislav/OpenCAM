//! Analytical and NURBS 3D curves, 2D parametric curves (`PCURVE`), and 3D surfaces.

use serde::{Deserialize, Serialize};

use crate::math::{Frame3D, Transform3D, Vec2, Vec3};
use crate::nurbs::{BSplineCurve2D, BSplineCurve3D, BSplineSurface3D};

/// Canonical surface classification reported in tessellation summaries and AFR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SurfaceKind {
    Plane,
    Cylinder,
    Cone,
    Sphere,
    Torus,
    BSpline,
    Extrusion,
    Revolution,
    Offset,
    Other,
}

impl SurfaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plane => "plane",
            Self::Cylinder => "cylinder",
            Self::Cone => "cone",
            Self::Sphere => "sphere",
            Self::Torus => "torus",
            Self::BSpline => "bspline",
            Self::Extrusion => "extrusion",
            Self::Revolution => "revolution",
            Self::Offset => "offset",
            Self::Other => "other",
        }
    }
}

/// Canonical curve classification reported for extracted B-Rep edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CurveKind {
    Line,
    Circle,
    Ellipse,
    Parabola,
    Hyperbola,
    BSpline,
    Polyline,
    Other,
}

impl CurveKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Line => "line",
            Self::Circle => "circle",
            Self::Ellipse => "ellipse",
            Self::Parabola => "parabola",
            Self::Hyperbola => "hyperbola",
            Self::BSpline => "bspline",
            Self::Polyline => "polyline",
            Self::Other => "other",
        }
    }
}

/// 2D curve in surface parameter `(u, v)` space, used by STEP `PCURVE`.
#[derive(Debug, Clone)]
pub enum Curve2D {
    Line {
        origin: Vec2,
        /// Direction vector including STEP `VECTOR` magnitude.
        dir: Vec2,
    },
    Circle {
        origin: Vec2,
        x_axis: Vec2,
        y_axis: Vec2,
        radius: f64,
    },
    Ellipse {
        origin: Vec2,
        x_axis: Vec2,
        y_axis: Vec2,
        semi_axis_1: f64,
        semi_axis_2: f64,
    },
    BSpline(BSplineCurve2D),
    Polyline(Vec<Vec2>),
}

impl Curve2D {
    pub fn eval(&self, t: f64) -> Vec2 {
        match self {
            Self::Line { origin, dir } => origin.add(dir.scale(t)),
            Self::Circle {
                origin,
                x_axis,
                y_axis,
                radius,
            } => {
                let (s, c) = t.sin_cos();
                origin
                    .add(x_axis.scale(radius * c))
                    .add(y_axis.scale(radius * s))
            }
            Self::Ellipse {
                origin,
                x_axis,
                y_axis,
                semi_axis_1,
                semi_axis_2,
            } => {
                let (s, c) = t.sin_cos();
                origin
                    .add(x_axis.scale(semi_axis_1 * c))
                    .add(y_axis.scale(semi_axis_2 * s))
            }
            Self::BSpline(b) => b.eval(t),
            Self::Polyline(pts) => {
                if pts.is_empty() {
                    return Vec2::default();
                }
                if pts.len() == 1 {
                    return pts[0];
                }
                let idx_f = t.clamp(0.0, (pts.len() - 1) as f64);
                let i = (idx_f.floor() as usize).min(pts.len() - 2);
                let frac = idx_f - i as f64;
                pts[i].add(pts[i + 1].sub(pts[i]).scale(frac))
            }
        }
    }

    /// Project a 2D UV point onto this 2D curve and return parameter `t`.
    pub fn project_t(&self, p: Vec2) -> f64 {
        match self {
            Self::Line { origin, dir } => {
                let d2 = dir.norm_sq();
                if d2 > 1e-18 {
                    p.sub(*origin).dot(*dir) / d2
                } else {
                    0.0
                }
            }
            Self::Circle {
                origin,
                x_axis,
                y_axis,
                ..
            } => {
                let rel = p.sub(*origin);
                rel.dot(*y_axis)
                    .atan2(rel.dot(*x_axis))
                    .rem_euclid(std::f64::consts::TAU)
            }
            Self::Ellipse {
                origin,
                x_axis,
                y_axis,
                semi_axis_1,
                semi_axis_2,
            } => {
                let rel = p.sub(*origin);
                let lx = rel.dot(*x_axis) / semi_axis_1.max(1e-12);
                let ly = rel.dot(*y_axis) / semi_axis_2.max(1e-12);
                ly.atan2(lx).rem_euclid(std::f64::consts::TAU)
            }
            Self::BSpline(b) => {
                let (u0, u1) = b.domain();
                let n = (b.control_points.len() * 4).clamp(16, 64);
                let mut best_u = u0;
                let mut best_d2 = f64::INFINITY;
                for i in 0..=n {
                    let u = u0 + (u1 - u0) * (i as f64 / n as f64);
                    let d2 = b.eval(u).sub(p).norm_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_u = u;
                    }
                }
                best_u
            }
            Self::Polyline(pts) => {
                let mut best_t = 0.0;
                let mut best_d2 = f64::INFINITY;
                for (i, &q) in pts.iter().enumerate() {
                    let d2 = q.sub(p).norm_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = i as f64;
                    }
                }
                best_t
            }
        }
    }

    /// Sample this 2D curve between parameters `t0` and `t1` (respecting direction & periodicity).
    pub fn sample_span(&self, t0: f64, t1: f64, n_steps: usize) -> Vec<Vec2> {
        let steps = n_steps.clamp(2, 128);
        match self {
            Self::Line { .. } => vec![self.eval(t0), self.eval(t1)],
            Self::Polyline(pts) => pts.clone(),
            _ => (0..=steps)
                .map(|i| self.eval(t0 + (t1 - t0) * (i as f64 / steps as f64)))
                .collect(),
        }
    }
}

/// A `PCURVE` entry attached to a STEP `SURFACE_CURVE` / `SEAM_CURVE`.
#[derive(Debug, Clone)]
pub struct PCurveRef {
    pub basis_surface_id: u32,
    pub curve_2d: Curve2D,
}

/// 3D geometric curve supported by `openbrep`.
#[derive(Debug, Clone)]
pub enum Curve3D {
    Line {
        origin: Vec3,
        /// Direction vector (including STEP `VECTOR` magnitude).
        dir: Vec3,
    },
    Circle {
        frame: Frame3D,
        radius: f64,
    },
    Ellipse {
        frame: Frame3D,
        semi_axis_1: f64,
        semi_axis_2: f64,
    },
    Parabola {
        frame: Frame3D,
        focal_dist: f64,
    },
    Hyperbola {
        frame: Frame3D,
        semi_axis: f64,
        semi_imag_axis: f64,
    },
    BSpline(BSplineCurve3D),
    Polyline(Vec<Vec3>),
    Trimmed {
        basis: Box<Curve3D>,
        t0: f64,
        t1: f64,
        sense_agreement: bool,
    },
    SurfaceCurve {
        curve_3d: Box<Curve3D>,
        pcurves: Vec<PCurveRef>,
        is_seam: bool,
    },
    Offset {
        basis: Box<Curve3D>,
        distance: f64,
        ref_dir: Vec3,
    },
}

impl Curve3D {
    pub fn kind(&self) -> CurveKind {
        match self {
            Self::Line { .. } => CurveKind::Line,
            Self::Circle { .. } => CurveKind::Circle,
            Self::Ellipse { .. } => CurveKind::Ellipse,
            Self::Parabola { .. } => CurveKind::Parabola,
            Self::Hyperbola { .. } => CurveKind::Hyperbola,
            Self::BSpline(_) => CurveKind::BSpline,
            Self::Polyline(_) => CurveKind::Polyline,
            Self::Trimmed { basis, .. }
            | Self::SurfaceCurve {
                curve_3d: basis, ..
            }
            | Self::Offset { basis, .. } => basis.kind(),
        }
    }

    pub fn is_periodic(&self) -> bool {
        match self {
            Self::Circle { .. } | Self::Ellipse { .. } => true,
            Self::BSpline(b) => b.closed,
            Self::SurfaceCurve { curve_3d, .. } => curve_3d.is_periodic(),
            _ => false,
        }
    }

    pub fn pcurves(&self) -> &[PCurveRef] {
        match self {
            Self::SurfaceCurve { pcurves, .. } => pcurves.as_slice(),
            _ => &[],
        }
    }

    pub fn is_seam(&self) -> bool {
        matches!(self, Self::SurfaceCurve { is_seam: true, .. })
    }

    /// Evaluate 3D point on curve at parameter `t`.
    pub fn eval(&self, t: f64) -> Vec3 {
        match self {
            Self::Line { origin, dir } => origin.add(dir.scale(t)),
            Self::Circle { frame, radius } => {
                let (s, c) = t.sin_cos();
                frame.local_to_world(Vec3::new(radius * c, radius * s, 0.0))
            }
            Self::Ellipse {
                frame,
                semi_axis_1,
                semi_axis_2,
            } => {
                let (s, c) = t.sin_cos();
                frame.local_to_world(Vec3::new(semi_axis_1 * c, semi_axis_2 * s, 0.0))
            }
            Self::Parabola { frame, focal_dist } => {
                // ISO 10303-42: x = f * t^2, y = 2 * f * t
                frame.local_to_world(Vec3::new(focal_dist * t * t, 2.0 * focal_dist * t, 0.0))
            }
            Self::Hyperbola {
                frame,
                semi_axis,
                semi_imag_axis,
            } => frame.local_to_world(Vec3::new(semi_axis * t.cosh(), semi_imag_axis * t.sinh(), 0.0)),
            Self::BSpline(b) => b.eval(t),
            Self::Polyline(pts) => {
                if pts.is_empty() {
                    return Vec3::ZERO;
                }
                if pts.len() == 1 {
                    return pts[0];
                }
                let f = t.clamp(0.0, (pts.len() - 1) as f64);
                let i = (f.floor() as usize).min(pts.len() - 2);
                pts[i].add(pts[i + 1].sub(pts[i]).scale(f - i as f64))
            }
            Self::Trimmed { basis, .. }
            | Self::SurfaceCurve {
                curve_3d: basis, ..
            } => basis.eval(t),
            Self::Offset {
                basis,
                distance,
                ref_dir,
            } => {
                let p = basis.eval(t);
                let tang = basis.deriv(t).normalize_or(Vec3::X);
                let off = tang.cross(*ref_dir).normalize_or(Vec3::Z);
                p.add(off.scale(*distance))
            }
        }
    }

    /// Evaluate first derivative `dC/dt` at parameter `t`.
    pub fn deriv(&self, t: f64) -> Vec3 {
        match self {
            Self::Line { dir, .. } => *dir,
            Self::Circle { frame, radius } => {
                let (s, c) = t.sin_cos();
                frame
                    .x_axis
                    .scale(-radius * s)
                    .add(frame.y_axis.scale(radius * c))
            }
            Self::Ellipse {
                frame,
                semi_axis_1,
                semi_axis_2,
            } => {
                let (s, c) = t.sin_cos();
                frame
                    .x_axis
                    .scale(-semi_axis_1 * s)
                    .add(frame.y_axis.scale(semi_axis_2 * c))
            }
            Self::Parabola { frame, focal_dist } => frame
                .x_axis
                .scale(2.0 * focal_dist * t)
                .add(frame.y_axis.scale(2.0 * focal_dist)),
            Self::Hyperbola {
                frame,
                semi_axis,
                semi_imag_axis,
            } => frame
                .x_axis
                .scale(semi_axis * t.sinh())
                .add(frame.y_axis.scale(semi_imag_axis * t.cosh())),
            Self::BSpline(b) => b.eval_with_deriv(t).1,
            Self::Polyline(pts) => {
                if pts.len() < 2 {
                    return Vec3::X;
                }
                let f = t.clamp(0.0, (pts.len() - 1) as f64);
                let i = (f.floor() as usize).min(pts.len() - 2);
                pts[i + 1].sub(pts[i])
            }
            Self::Trimmed { basis, .. }
            | Self::SurfaceCurve {
                curve_3d: basis, ..
            }
            | Self::Offset { basis, .. } => basis.deriv(t),
        }
    }

    /// Default natural parameter domain of the curve (if bounded).
    pub fn default_domain(&self) -> (f64, f64) {
        match self {
            Self::Circle { .. } | Self::Ellipse { .. } => (0.0, std::f64::consts::TAU),
            Self::BSpline(b) => b.domain(),
            Self::Polyline(pts) => (0.0, pts.len().saturating_sub(1) as f64),
            Self::Trimmed { t0, t1, .. } => (*t0, *t1),
            Self::SurfaceCurve { curve_3d, .. } | Self::Offset { basis: curve_3d, .. } => {
                curve_3d.default_domain()
            }
            Self::Line { .. } => (0.0, 1.0),
            Self::Parabola { .. } | Self::Hyperbola { .. } => (-1.0, 1.0),
        }
    }

    /// Project a 3D point onto this curve and return parameter `t`.
    pub fn project_t(&self, p: Vec3) -> f64 {
        match self {
            Self::Line { origin, dir } => {
                let d2 = dir.norm_sq();
                if d2 > 1e-18 {
                    p.sub(*origin).dot(*dir) / d2
                } else {
                    0.0
                }
            }
            Self::Circle { frame, .. } => {
                let loc = frame.world_to_local(p);
                loc.y.atan2(loc.x).rem_euclid(std::f64::consts::TAU)
            }
            Self::Ellipse {
                frame,
                semi_axis_1,
                semi_axis_2,
            } => {
                let loc = frame.world_to_local(p);
                let u = (loc.y / semi_axis_2.max(1e-12))
                    .atan2(loc.x / semi_axis_1.max(1e-12))
                    .rem_euclid(std::f64::consts::TAU);
                // 3 Newton iterations for exact orthogonal foot on ellipse
                let mut t = u;
                for _ in 0..3 {
                    let (s, c) = t.sin_cos();
                    let ex = semi_axis_1 * c - loc.x;
                    let ey = semi_axis_2 * s - loc.y;
                    let dx = -semi_axis_1 * s;
                    let dy = semi_axis_2 * c;
                    let ddx = -semi_axis_1 * c;
                    let ddy = -semi_axis_2 * s;
                    let f = ex * dx + ey * dy;
                    let df = dx * dx + dy * dy + ex * ddx + ey * ddy;
                    if df.abs() < 1e-15 {
                        break;
                    }
                    t -= f / df;
                }
                t.rem_euclid(std::f64::consts::TAU)
            }
            Self::Parabola { frame, focal_dist } => {
                let loc = frame.world_to_local(p);
                if focal_dist.abs() > 1e-12 {
                    loc.y / (2.0 * focal_dist)
                } else {
                    0.0
                }
            }
            Self::Hyperbola {
                frame,
                semi_imag_axis,
                ..
            } => {
                let loc = frame.world_to_local(p);
                if semi_imag_axis.abs() > 1e-12 {
                    (loc.y / semi_imag_axis).asinh()
                } else {
                    0.0
                }
            }
            Self::BSpline(b) => b.project_t(p),
            Self::Polyline(pts) => {
                let mut best_t = 0.0;
                let mut best_d2 = f64::INFINITY;
                for (i, &q) in pts.iter().enumerate() {
                    let d2 = q.dist_sq(p);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = i as f64;
                    }
                }
                best_t
            }
            Self::Trimmed { basis, .. }
            | Self::SurfaceCurve {
                curve_3d: basis, ..
            }
            | Self::Offset { basis, .. } => basis.project_t(p),
        }
    }

    /// Sample the curve between two endpoint vertices `(p_start, p_end)`, respecting `same_sense` and `chord_tol`.
    pub fn sample_edge(
        &self,
        p_start: Option<Vec3>,
        p_end: Option<Vec3>,
        same_sense: bool,
        chord_tol: f64,
    ) -> Vec<Vec3> {
        let tol = chord_tol.max(1e-3);
        match self {
            Self::SurfaceCurve { curve_3d, .. } => {
                curve_3d.sample_edge(p_start, p_end, same_sense, tol)
            }
            Self::Trimmed {
                basis,
                t0,
                t1,
                sense_agreement,
            } => {
                let eff_sense = same_sense == *sense_agreement;
                let (a, b) = if eff_sense { (*t0, *t1) } else { (*t1, *t0) };
                basis.sample_param_range(a, b, tol)
            }
            Self::Line { .. } => match (p_start, p_end) {
                (Some(a), Some(b)) => vec![a, b],
                _ => vec![self.eval(0.0), self.eval(1.0)],
            },
            Self::Polyline(pts) => {
                let mut out = pts.clone();
                if !same_sense {
                    out.reverse();
                }
                out
            }
            Self::Circle { radius, .. } => {
                let tau = std::f64::consts::TAU;
                let (t0, dt) = match (p_start, p_end) {
                    (Some(a), Some(b)) if a.dist(b) > 1e-6 * radius.max(1.0) => {
                        let ta = self.project_t(a);
                        let tb = self.project_t(b);
                        let mut diff = if same_sense {
                            (tb - ta).rem_euclid(tau)
                        } else {
                            -((ta - tb).rem_euclid(tau))
                        };
                        if diff.abs() < 1e-7 {
                            diff = if same_sense { tau } else { -tau };
                        }
                        (ta, diff)
                    }
                    (Some(a), _) => {
                        let ta = self.project_t(a);
                        (ta, if same_sense { tau } else { -tau })
                    }
                    _ => (0.0, if same_sense { tau } else { -tau }),
                };
                let step_ang = chord_angle_step(*radius, tol);
                let n = ((dt.abs() / step_ang).ceil() as usize).clamp(4, 96);
                let mut pts = Vec::with_capacity(n + 1);
                for i in 0..=n {
                    pts.push(self.eval(t0 + dt * (i as f64 / n as f64)));
                }
                if let Some(a) = p_start {
                    if let Some(first) = pts.first_mut() {
                        *first = a;
                    }
                }
                if let Some(b) = p_end {
                    if let Some(last) = pts.last_mut() {
                        *last = b;
                    }
                }
                pts
            }
            Self::Ellipse {
                semi_axis_1,
                semi_axis_2,
                ..
            } => {
                let tau = std::f64::consts::TAU;
                let r_max = semi_axis_1.max(*semi_axis_2);
                let (t0, dt) = match (p_start, p_end) {
                    (Some(a), Some(b)) if a.dist(b) > 1e-6 * r_max.max(1.0) => {
                        let ta = self.project_t(a);
                        let tb = self.project_t(b);
                        let mut diff = if same_sense {
                            (tb - ta).rem_euclid(tau)
                        } else {
                            -((ta - tb).rem_euclid(tau))
                        };
                        if diff.abs() < 1e-7 {
                            diff = if same_sense { tau } else { -tau };
                        }
                        (ta, diff)
                    }
                    (Some(a), _) => (self.project_t(a), if same_sense { tau } else { -tau }),
                    _ => (0.0, if same_sense { tau } else { -tau }),
                };
                let step_ang = chord_angle_step(r_max, tol);
                let n = ((dt.abs() / step_ang).ceil() as usize).clamp(6, 96);
                let mut pts = Vec::with_capacity(n + 1);
                for i in 0..=n {
                    pts.push(self.eval(t0 + dt * (i as f64 / n as f64)));
                }
                if let Some(a) = p_start {
                    if let Some(first) = pts.first_mut() {
                        *first = a;
                    }
                }
                if let Some(b) = p_end {
                    if let Some(last) = pts.last_mut() {
                        *last = b;
                    }
                }
                pts
            }
            Self::BSpline(b) => {
                let (dom0, dom1) = b.domain();
                let (t0, t1) = match (p_start, p_end) {
                    (Some(a), Some(c)) if a.dist(c) > 1e-6 => {
                        let ta = b.project_t(a);
                        let tc = b.project_t(c);
                        if (tc - ta).abs() < 1e-6 * (dom1 - dom0).max(1.0) {
                            if same_sense { (dom0, dom1) } else { (dom1, dom0) }
                        } else {
                            (ta, tc)
                        }
                    }
                    _ => {
                        if same_sense {
                            (dom0, dom1)
                        } else {
                            (dom1, dom0)
                        }
                    }
                };
                let mut pts = b.sample_adaptive(t0, t1, tol, 96);
                if let Some(a) = p_start {
                    if let Some(first) = pts.first_mut() {
                        if first.dist(a) < 5.0 * tol.max(0.2) {
                            *first = a;
                        }
                    }
                }
                if let Some(c) = p_end {
                    if let Some(last) = pts.last_mut() {
                        if last.dist(c) < 5.0 * tol.max(0.2) {
                            *last = c;
                        }
                    }
                }
                pts
            }
            Self::Parabola { .. } | Self::Hyperbola { .. } | Self::Offset { .. } => {
                let (t0, t1) = match (p_start, p_end) {
                    (Some(a), Some(b)) => (self.project_t(a), self.project_t(b)),
                    _ => self.default_domain(),
                };
                let mut pts = self.sample_param_range(t0, t1, tol);
                if let Some(a) = p_start {
                    if let Some(first) = pts.first_mut() {
                        *first = a;
                    }
                }
                if let Some(b) = p_end {
                    if let Some(last) = pts.last_mut() {
                        *last = b;
                    }
                }
                pts
            }
        }
    }

    pub fn sample_param_range(&self, t0: f64, t1: f64, chord_tol: f64) -> Vec<Vec3> {
        match self {
            Self::Line { .. } => vec![self.eval(t0), self.eval(t1)],
            Self::BSpline(b) => b.sample_adaptive(t0, t1, chord_tol, 96),
            Self::SurfaceCurve { curve_3d, .. } => curve_3d.sample_param_range(t0, t1, chord_tol),
            Self::Circle { radius, .. } => {
                let step = chord_angle_step(*radius, chord_tol);
                let n = (((t1 - t0).abs() / step).ceil() as usize).clamp(4, 96);
                (0..=n)
                    .map(|i| self.eval(t0 + (t1 - t0) * (i as f64 / n as f64)))
                    .collect()
            }
            Self::Ellipse {
                semi_axis_1,
                semi_axis_2,
                ..
            } => {
                let step = chord_angle_step(semi_axis_1.max(*semi_axis_2), chord_tol);
                let n = (((t1 - t0).abs() / step).ceil() as usize).clamp(6, 96);
                (0..=n)
                    .map(|i| self.eval(t0 + (t1 - t0) * (i as f64 / n as f64)))
                    .collect()
            }
            _ => {
                let n = 16usize;
                (0..=n)
                    .map(|i| self.eval(t0 + (t1 - t0) * (i as f64 / n as f64)))
                    .collect()
            }
        }
    }

    /// Apply a 3D affine transform (unit scaling + assembly placement) to this curve.
    pub fn transformed(&self, xf: &Transform3D) -> Self {
        let s = xf.linear_scale();
        match self {
            Self::Line { origin, dir } => Self::Line {
                origin: xf.transform_point(*origin),
                dir: xf.transform_vector(*dir),
            },
            Self::Circle { frame, radius } => Self::Circle {
                frame: xf.transform_frame(frame),
                radius: radius * s,
            },
            Self::Ellipse {
                frame,
                semi_axis_1,
                semi_axis_2,
            } => Self::Ellipse {
                frame: xf.transform_frame(frame),
                semi_axis_1: semi_axis_1 * s,
                semi_axis_2: semi_axis_2 * s,
            },
            Self::Parabola { frame, focal_dist } => Self::Parabola {
                frame: xf.transform_frame(frame),
                focal_dist: focal_dist * s,
            },
            Self::Hyperbola {
                frame,
                semi_axis,
                semi_imag_axis,
            } => Self::Hyperbola {
                frame: xf.transform_frame(frame),
                semi_axis: semi_axis * s,
                semi_imag_axis: semi_imag_axis * s,
            },
            Self::BSpline(b) => Self::BSpline(BSplineCurve3D {
                degree: b.degree,
                control_points: b
                    .control_points
                    .iter()
                    .map(|&p| xf.transform_point(p))
                    .collect(),
                weights: b.weights.clone(),
                knots: b.knots.clone(),
                closed: b.closed,
            }),
            Self::Polyline(pts) => {
                Self::Polyline(pts.iter().map(|&p| xf.transform_point(p)).collect())
            }
            Self::Trimmed {
                basis,
                t0,
                t1,
                sense_agreement,
            } => Self::Trimmed {
                basis: Box::new(basis.transformed(xf)),
                t0: *t0,
                t1: *t1,
                sense_agreement: *sense_agreement,
            },
            Self::SurfaceCurve {
                curve_3d,
                pcurves,
                is_seam,
            } => Self::SurfaceCurve {
                curve_3d: Box::new(curve_3d.transformed(xf)),
                pcurves: pcurves.clone(),
                is_seam: *is_seam,
            },
            Self::Offset {
                basis,
                distance,
                ref_dir,
            } => Self::Offset {
                basis: Box::new(basis.transformed(xf)),
                distance: distance * s,
                ref_dir: xf.transform_vector(*ref_dir).normalize_or(Vec3::Z),
            },
        }
    }
}

/// Exact 3D surface supported by `openbrep`.
#[derive(Debug, Clone)]
pub enum Surface3D {
    Plane {
        frame: Frame3D,
    },
    Cylinder {
        frame: Frame3D,
        radius: f64,
    },
    Cone {
        frame: Frame3D,
        radius: f64,
        /// Semi-angle in radians (positive means radius grows along +Z).
        semi_angle: f64,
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
    LinearExtrusion {
        curve: Box<Curve3D>,
        /// Extrusion direction vector (including STEP `VECTOR` magnitude).
        dir: Vec3,
    },
    Revolution {
        curve: Box<Curve3D>,
        axis_origin: Vec3,
        axis_dir: Vec3,
        /// Precomputed orthonormal reference vectors orthogonal to `axis_dir` aligned with the curve.
        ref_x: Vec3,
        ref_y: Vec3,
    },
    BSpline(BSplineSurface3D),
    Offset {
        basis: Box<Surface3D>,
        distance: f64,
    },
}

impl Surface3D {
    /// Construct a `Revolution` surface with a stable reference radial frame for `project_uv`.
    pub fn new_revolution(curve: Curve3D, axis_origin: Vec3, axis_dir: Vec3) -> Self {
        let ax = axis_dir.normalize_or(Vec3::Z);
        let (t0, t1) = curve.default_domain();
        let mut best_rad = Vec3::ZERO;
        let mut best_r2 = 0.0;
        for i in 0..=8 {
            let t = t0 + (t1 - t0) * (i as f64 / 8.0);
            let p = curve.eval(t).sub(axis_origin);
            let rad = p.sub(ax.scale(p.dot(ax)));
            let r2 = rad.norm_sq();
            if r2 > best_r2 {
                best_r2 = r2;
                best_rad = rad;
            }
        }
        let ref_x = best_rad.normalize().unwrap_or_else(|| ax.any_orthogonal());
        let ref_y = ax.cross(ref_x).normalize_or(Vec3::Y);
        Self::Revolution {
            curve: Box::new(curve),
            axis_origin,
            axis_dir: ax,
            ref_x,
            ref_y,
        }
    }

    pub fn kind(&self) -> SurfaceKind {
        match self {
            Self::Plane { .. } => SurfaceKind::Plane,
            Self::Cylinder { .. } => SurfaceKind::Cylinder,
            Self::Cone { .. } => SurfaceKind::Cone,
            Self::Sphere { .. } => SurfaceKind::Sphere,
            Self::Torus { .. } => SurfaceKind::Torus,
            Self::BSpline(_) => SurfaceKind::BSpline,
            Self::LinearExtrusion { .. } => SurfaceKind::Extrusion,
            Self::Revolution { .. } => SurfaceKind::Revolution,
            Self::Offset { .. } => SurfaceKind::Offset,
        }
    }

    /// Returns `(u_period, v_period)` for periodic parameter axes (e.g., `Some(2π)` for cylinders).
    pub fn periods(&self) -> (Option<f64>, Option<f64>) {
        let tau = std::f64::consts::TAU;
        match self {
            Self::Cylinder { .. } | Self::Cone { .. } | Self::Sphere { .. } => (Some(tau), None),
            Self::Torus { .. } => (Some(tau), Some(tau)),
            Self::Revolution { curve, .. } => (Some(tau), curve.is_periodic().then_some(tau)),
            Self::BSpline(b) => {
                let (u0, u1) = b.u_domain();
                let (v0, v1) = b.v_domain();
                (
                    b.u_closed.then_some(u1 - u0).filter(|&d| d > 1e-9),
                    b.v_closed.then_some(v1 - v0).filter(|&d| d > 1e-9),
                )
            }
            Self::Offset { basis, .. } => basis.periods(),
            _ => (None, None),
        }
    }

    /// Evaluate 3D point `S(u, v)`.
    pub fn eval(&self, u: f64, v: f64) -> Vec3 {
        match self {
            Self::Plane { frame } => frame.local_to_world(Vec3::new(u, v, 0.0)),
            Self::Cylinder { frame, radius } => {
                let (su, cu) = u.sin_cos();
                frame.local_to_world(Vec3::new(radius * cu, radius * su, v))
            }
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let (su, cu) = u.sin_cos();
                let (sa, ca) = semi_angle.sin_cos();
                let r = radius + v * sa;
                frame.local_to_world(Vec3::new(r * cu, r * su, v * ca))
            }
            Self::Sphere { frame, radius } => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                frame.local_to_world(Vec3::new(radius * cv * cu, radius * cv * su, radius * sv))
            }
            Self::Torus {
                frame,
                major_radius,
                minor_radius,
            } => {
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let r = major_radius + minor_radius * cv;
                frame.local_to_world(Vec3::new(r * cu, r * su, minor_radius * sv))
            }
            Self::LinearExtrusion { curve, dir } => curve.eval(u).add(dir.scale(v)),
            Self::Revolution {
                curve,
                axis_origin,
                axis_dir,
                ..
            } => {
                let p = curve.eval(v).sub(*axis_origin);
                axis_origin.add(p.rotate_around(*axis_dir, u))
            }
            Self::BSpline(s) => s.eval(u, v),
            Self::Offset { basis, distance } => {
                basis.eval(u, v).add(basis.normal(u, v).scale(*distance))
            }
        }
    }

    /// Pole-safe unit surface normal at `(u, v)`.
    pub fn normal(&self, u: f64, v: f64) -> Vec3 {
        match self {
            Self::Plane { frame } => frame.z_axis,
            Self::Cylinder { frame, .. } => {
                let (su, cu) = u.sin_cos();
                frame.x_axis.scale(cu).add(frame.y_axis.scale(su))
            }
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let (su, cu) = u.sin_cos();
                let (sa, ca) = semi_angle.sin_cos();
                let r = radius + v * sa;
                let sign = if r < -1e-12 { -1.0 } else { 1.0 };
                let radial = frame.x_axis.scale(cu).add(frame.y_axis.scale(su));
                radial
                    .scale(ca * sign)
                    .sub(frame.z_axis.scale(sa * sign))
                    .normalize_or(frame.z_axis)
            }
            Self::Sphere { frame, .. } => {
                // Analytical normal never vanishes at north/south poles (cos(v) == 0)
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                frame
                    .x_axis
                    .scale(cv * cu)
                    .add(frame.y_axis.scale(cv * su))
                    .add(frame.z_axis.scale(sv))
                    .normalize_or(frame.z_axis)
            }
            Self::Torus {
                frame,
                major_radius,
                minor_radius,
            } => {
                // Analytical tube normal aligned with dS/du x dS/dv (handles spindle tori where R + r*cos(v) < 0)
                let (su, cu) = u.sin_cos();
                let (sv, cv) = v.sin_cos();
                let r = major_radius + minor_radius * cv;
                let sign = if r < -1e-12 { -1.0 } else { 1.0 };
                frame
                    .x_axis
                    .scale(cv * cu * sign)
                    .add(frame.y_axis.scale(cv * su * sign))
                    .add(frame.z_axis.scale(sv * sign))
                    .normalize_or(frame.z_axis)
            }
            Self::LinearExtrusion { curve, dir } => {
                let du = curve.deriv(u);
                du.cross(*dir).normalize_or(Vec3::Z)
            }
            Self::Revolution {
                curve,
                axis_origin,
                axis_dir,
                ..
            } => {
                let rel = curve.eval(v).sub(*axis_origin).rotate_around(*axis_dir, u);
                let du = axis_dir.cross(rel);
                let dv = curve.deriv(v).rotate_around(*axis_dir, u);
                if let Some(n) = du.cross(dv).normalize() {
                    return n;
                }
                // Pole on axis of revolution: use axis direction aligned with meridional tangent
                let (v0, v1) = curve.default_domain();
                let v_eps = v + if v < 0.5 * (v0 + v1) { 1e-3 } else { -1e-3 };
                let rel2 = curve.eval(v_eps).sub(*axis_origin).rotate_around(*axis_dir, u);
                let du2 = axis_dir.cross(rel2);
                let dv2 = curve.deriv(v_eps).rotate_around(*axis_dir, u);
                du2.cross(dv2).normalize_or(*axis_dir)
            }
            Self::BSpline(s) => s.normal(u, v),
            Self::Offset { basis, .. } => basis.normal(u, v),
        }
    }

    /// Project a 3D world point onto the surface's `(u, v)` parameter domain.
    pub fn project_uv(&self, p: Vec3) -> (f64, f64) {
        let tau = std::f64::consts::TAU;
        match self {
            Self::Plane { frame } => {
                let loc = frame.world_to_local(p);
                (loc.x, loc.y)
            }
            Self::Cylinder { frame, .. } => {
                let loc = frame.world_to_local(p);
                let u = loc.y.atan2(loc.x).rem_euclid(tau);
                (u, loc.z)
            }
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let loc = frame.world_to_local(p);
                let u1 = loc.y.atan2(loc.x).rem_euclid(tau);
                let r_p = loc.x.hypot(loc.y);
                let (sa, ca) = semi_angle.sin_cos();
                let v1 = (r_p - radius) * sa + loc.z * ca;
                // Also test the opposite nappe of the cone (where r(v) = radius + v*sin(a) < 0)
                let u2 = (u1 + std::f64::consts::PI).rem_euclid(tau);
                let v2 = (-r_p - radius) * sa + loc.z * ca;
                let d1 = self.eval(u1, v1).dist_sq(p);
                let d2 = self.eval(u2, v2).dist_sq(p);
                if d2 < d1 {
                    (u2, v2)
                } else {
                    (u1, v1)
                }
            }
            Self::Sphere { frame, .. } => {
                let loc = frame.world_to_local(p);
                let r_xy = loc.x.hypot(loc.y);
                let u = loc.y.atan2(loc.x).rem_euclid(tau);
                let v = loc.z.atan2(r_xy);
                (u, v)
            }
            Self::Torus {
                frame,
                major_radius,
                minor_radius,
            } => {
                let loc = frame.world_to_local(p);
                let u1 = loc.y.atan2(loc.x).rem_euclid(tau);
                let r_xy = loc.x.hypot(loc.y);
                let v1 = loc.z.atan2(r_xy - major_radius).rem_euclid(tau);
                // For spindle / self-intersecting tori (major_radius < minor_radius), check the inner branch (r < 0)
                if *major_radius < *minor_radius + 1e-6 {
                    let u2 = (u1 + std::f64::consts::PI).rem_euclid(tau);
                    let v2 = loc.z.atan2(-r_xy - major_radius).rem_euclid(tau);
                    let d1 = self.eval(u1, v1).dist_sq(p);
                    let d2 = self.eval(u2, v2).dist_sq(p);
                    if d2 < d1 {
                        return (u2, v2);
                    }
                }
                (u1, v1)
            }
            Self::LinearExtrusion { curve, dir } => {
                let d2 = dir.norm_sq();
                let c0 = curve.eval(curve.default_domain().0);
                let mut v = if d2 > 1e-18 {
                    p.sub(c0).dot(*dir) / d2
                } else {
                    0.0
                };
                let mut u = curve.project_t(p.sub(dir.scale(v)));
                // Refine for oblique extrusions
                for _ in 0..3 {
                    let cu = curve.eval(u);
                    if d2 > 1e-18 {
                        v = p.sub(cu).dot(*dir) / d2;
                    }
                    u = curve.project_t(p.sub(dir.scale(v)));
                }
                (u, v)
            }
            Self::Revolution {
                curve,
                axis_origin,
                axis_dir,
                ref_x,
                ref_y,
            } => {
                let rel = p.sub(*axis_origin);
                let u1 = rel.dot(*ref_y).atan2(rel.dot(*ref_x)).rem_euclid(tau);
                let p_unrot1 = axis_origin.add(rel.rotate_around(*axis_dir, -u1));
                let v1 = curve.project_t(p_unrot1);
                let d1 = self.eval(u1, v1).dist_sq(p);
                // Also test opposite meridian half-plane (when generatrix extends across axis)
                let u2 = (u1 + std::f64::consts::PI).rem_euclid(tau);
                let p_unrot2 = axis_origin.add(rel.rotate_around(*axis_dir, -u2));
                let v2 = curve.project_t(p_unrot2);
                let d2 = self.eval(u2, v2).dist_sq(p);
                if d2 < d1 {
                    (u2, v2)
                } else {
                    (u1, v1)
                }
            }
            Self::BSpline(s) => s.project_uv(p),
            Self::Offset { basis, .. } => basis.project_uv(p),
        }
    }

    /// Project a 3D world point onto `(u, v)` using an optional warm-start hint (fast path for NURBS edges).
    pub fn project_uv_hint(&self, p: Vec3, hint: Option<(f64, f64)>) -> (f64, f64) {
        match self {
            Self::BSpline(s) => s.project_uv_hint(p, hint),
            Self::Offset { basis, .. } => basis.project_uv_hint(p, hint),
            _ => self.project_uv(p),
        }
    }

    /// Apply an affine 3D transformation (unit scale + assembly transform) to this surface.
    pub fn transformed(&self, xf: &Transform3D) -> Self {
        let s = xf.linear_scale();
        match self {
            Self::Plane { frame } => Self::Plane {
                frame: xf.transform_frame(frame),
            },
            Self::Cylinder { frame, radius } => Self::Cylinder {
                frame: xf.transform_frame(frame),
                radius: radius * s,
            },
            Self::Cone {
                frame,
                radius,
                semi_angle,
            } => Self::Cone {
                frame: xf.transform_frame(frame),
                radius: radius * s,
                semi_angle: *semi_angle,
            },
            Self::Sphere { frame, radius } => Self::Sphere {
                frame: xf.transform_frame(frame),
                radius: radius * s,
            },
            Self::Torus {
                frame,
                major_radius,
                minor_radius,
            } => Self::Torus {
                frame: xf.transform_frame(frame),
                major_radius: major_radius * s,
                minor_radius: minor_radius * s,
            },
            Self::LinearExtrusion { curve, dir } => Self::LinearExtrusion {
                curve: Box::new(curve.transformed(xf)),
                dir: xf.transform_vector(*dir),
            },
            Self::Revolution {
                curve,
                axis_origin,
                axis_dir,
                ..
            } => Self::new_revolution(
                curve.transformed(xf),
                xf.transform_point(*axis_origin),
                xf.transform_vector(*axis_dir).normalize_or(Vec3::Z),
            ),
            Self::BSpline(b) => Self::BSpline(BSplineSurface3D {
                u_degree: b.u_degree,
                v_degree: b.v_degree,
                nu_ctrl: b.nu_ctrl,
                nv_ctrl: b.nv_ctrl,
                control_points: b
                    .control_points
                    .iter()
                    .map(|&p| xf.transform_point(p))
                    .collect(),
                weights: b.weights.clone(),
                u_knots: b.u_knots.clone(),
                v_knots: b.v_knots.clone(),
                u_closed: b.u_closed,
                v_closed: b.v_closed,
            }),
            Self::Offset { basis, distance } => Self::Offset {
                basis: Box::new(basis.transformed(xf)),
                distance: distance * s,
            },
        }
    }
}

/// Angular step (in radians) for a circular arc of `radius` at chordal tolerance `chord_tol`.
pub fn chord_angle_step(radius: f64, chord_tol: f64) -> f64 {
    let r = radius.abs().max(1e-3);
    let tol = chord_tol.clamp(1e-4, r * 0.5);
    let cos_half = (1.0 - tol / r).clamp(-1.0, 1.0);
    // Cap at 15 deg (24 segments per full revolution) so small cylinders preserve >= 98.8% exact volume
    (2.0 * cos_half.acos()).clamp(std::f64::consts::TAU / 96.0, std::f64::consts::TAU / 24.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_analytical_surfaces_eval_normal_project() {
        let f = Frame3D::default();

        // Cylinder
        let cyl = Surface3D::Cylinder {
            frame: f,
            radius: 12.5,
        };
        let p = cyl.eval(1.2, 30.0);
        let (u, v) = cyl.project_uv(p);
        assert!((u - 1.2).abs() < 1e-10);
        assert!((v - 30.0).abs() < 1e-10);
        assert!((cyl.normal(u, v).norm() - 1.0).abs() < 1e-12);

        // Cone
        let cone = Surface3D::Cone {
            frame: f,
            radius: 5.0,
            semi_angle: 0.35,
        };
        let pc = cone.eval(2.1, 14.0);
        let (uc, vc) = cone.project_uv(pc);
        assert!((uc - 2.1).abs() < 1e-10);
        assert!((vc - 14.0).abs() < 1e-10);

        // Sphere pole safety
        let sph = Surface3D::Sphere {
            frame: f,
            radius: 20.0,
        };
        let n_north = sph.normal(0.0, std::f64::consts::FRAC_PI_2);
        assert!((n_north.z - 1.0).abs() < 1e-12);
        assert!(n_north.is_finite());

        // Torus
        let tor = Surface3D::Torus {
            frame: f,
            major_radius: 30.0,
            minor_radius: 6.0,
        };
        let pt = tor.eval(0.8, 1.4);
        let (ut, vt) = tor.project_uv(pt);
        assert!((ut - 0.8).abs() < 1e-10);
        assert!((vt - 1.4).abs() < 1e-10);
    }
}
