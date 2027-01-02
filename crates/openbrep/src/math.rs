//! Compact 2D/3D vector, coordinate frame, affine transform, and AABB math primitives.

use serde::{Deserialize, Serialize};

/// 2D double-precision point / vector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y
    }

    #[inline]
    pub fn cross(self, o: Self) -> f64 {
        self.x * o.y - self.y * o.x
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn dist(self, o: Self) -> f64 {
        self.sub(o).norm()
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

/// 3D double-precision point / vector.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn to_f32_array(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn dist(self, o: Self) -> f64 {
        self.sub(o).norm()
    }

    #[inline]
    pub fn dist_sq(self, o: Self) -> f64 {
        self.sub(o).norm_sq()
    }

    #[inline]
    pub fn normalize(self) -> Option<Self> {
        let n = self.norm();
        if n > 1e-15 && n.is_finite() {
            Some(self.scale(1.0 / n))
        } else {
            None
        }
    }

    #[inline]
    pub fn normalize_or(self, fallback: Self) -> Self {
        self.normalize().unwrap_or(fallback)
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Construct any unit vector orthogonal to `self`.
    pub fn any_orthogonal(self) -> Self {
        let u = self.normalize_or(Self::Z);
        let ref_v = if u.x.abs() < 0.8 { Self::X } else { Self::Y };
        u.cross(ref_v).normalize_or(Self::Y)
    }

    /// Rodrigues rotation of vector `self` around unit axis `axis` by `angle` radians.
    pub fn rotate_around(self, axis: Self, angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        let k_dot_v = axis.dot(self);
        let k_cross_v = axis.cross(self);
        self.scale(c)
            .add(k_cross_v.scale(s))
            .add(axis.scale(k_dot_v * (1.0 - c)))
    }
}

/// Right-handed orthonormal 3D placement frame (`AXIS2_PLACEMENT_3D`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frame3D {
    pub origin: Vec3,
    pub x_axis: Vec3,
    pub y_axis: Vec3,
    pub z_axis: Vec3,
}

impl Default for Frame3D {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            x_axis: Vec3::X,
            y_axis: Vec3::Y,
            z_axis: Vec3::Z,
        }
    }
}

impl Frame3D {
    /// Build a right-handed orthonormal frame from origin, optional Z axis, and optional X ref direction.
    /// Follows ISO 10303-42 `first_proj_axis`: when `ref_x_opt` is omitted, projects world `+X`
    /// onto the plane normal to `z` (falling back to `+Y` if `z` is collinear with `±X`).
    pub fn from_axes(origin: Vec3, z_opt: Option<Vec3>, ref_x_opt: Option<Vec3>) -> Self {
        let z = z_opt.and_then(|v| v.normalize()).unwrap_or(Vec3::Z);
        let x = ref_x_opt
            .and_then(|rx| {
                let proj = rx.sub(z.scale(rx.dot(z)));
                proj.normalize()
            })
            .unwrap_or_else(|| {
                let seed = if z.x.abs() < 0.999 { Vec3::X } else { Vec3::Y };
                let proj = seed.sub(z.scale(seed.dot(z)));
                proj.normalize().unwrap_or_else(|| z.any_orthogonal())
            });
        let y = z.cross(x).normalize_or(Vec3::Y);
        Self {
            origin,
            x_axis: x,
            y_axis: y,
            z_axis: z,
        }
    }

    /// Map local point `(lx, ly, lz)` into world space.
    #[inline]
    pub fn local_to_world(&self, p: Vec3) -> Vec3 {
        self.origin
            .add(self.x_axis.scale(p.x))
            .add(self.y_axis.scale(p.y))
            .add(self.z_axis.scale(p.z))
    }

    /// Map world point into local frame coordinates.
    #[inline]
    pub fn world_to_local(&self, p: Vec3) -> Vec3 {
        let d = p.sub(self.origin);
        Vec3::new(d.dot(self.x_axis), d.dot(self.y_axis), d.dot(self.z_axis))
    }

    /// Convert frame to an affine `Transform3D` mapping local -> world.
    pub fn to_transform(&self) -> Transform3D {
        Transform3D {
            m: [
                [self.x_axis.x, self.y_axis.x, self.z_axis.x, self.origin.x],
                [self.x_axis.y, self.y_axis.y, self.z_axis.y, self.origin.y],
                [self.x_axis.z, self.y_axis.z, self.z_axis.z, self.origin.z],
            ],
        }
    }

    /// Convert inverse of orthonormal frame (world -> local).
    pub fn to_inverse_transform(&self) -> Transform3D {
        let ox = -self.origin.dot(self.x_axis);
        let oy = -self.origin.dot(self.y_axis);
        let oz = -self.origin.dot(self.z_axis);
        Transform3D {
            m: [
                [self.x_axis.x, self.x_axis.y, self.x_axis.z, ox],
                [self.y_axis.x, self.y_axis.y, self.y_axis.z, oy],
                [self.z_axis.x, self.z_axis.y, self.z_axis.z, oz],
            ],
        }
    }
}

/// 3x4 row-major affine 3D transformation (rotation + optional uniform/anisotropic scale + translation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform3D {
    pub m: [[f64; 4]; 3],
}

impl Default for Transform3D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform3D {
    pub const fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
        }
    }

    pub const fn uniform_scale(s: f64) -> Self {
        Self {
            m: [
                [s, 0.0, 0.0, 0.0],
                [0.0, s, 0.0, 0.0],
                [0.0, 0.0, s, 0.0],
            ],
        }
    }

    /// Compose `self * other` (apply `other`, then `self`).
    pub fn mul(&self, other: &Self) -> Self {
        let mut out = [[0.0_f64; 4]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = self.m[r][0] * other.m[0][c]
                    + self.m[r][1] * other.m[1][c]
                    + self.m[r][2] * other.m[2][c];
            }
            out[r][3] = self.m[r][0] * other.m[0][3]
                + self.m[r][1] * other.m[1][3]
                + self.m[r][2] * other.m[2][3]
                + self.m[r][3];
        }
        Self { m: out }
    }

    /// Determinant of the upper-left 3x3 linear block.
    pub fn det3(&self) -> f64 {
        let m = &self.m;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Mean linear scale factor `|det|^(1/3)`.
    pub fn linear_scale(&self) -> f64 {
        let d = self.det3().abs();
        if d > 1e-18 {
            d.cbrt()
        } else {
            1.0
        }
    }

    /// Whether the transform reverses handedness (`det < 0`).
    pub fn reverses_orientation(&self) -> bool {
        self.det3() < 0.0
    }

    /// Apply affine transform to a 3D point.
    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0][0] * p.x + self.m[0][1] * p.y + self.m[0][2] * p.z + self.m[0][3],
            self.m[1][0] * p.x + self.m[1][1] * p.y + self.m[1][2] * p.z + self.m[1][3],
            self.m[2][0] * p.x + self.m[2][1] * p.y + self.m[2][2] * p.z + self.m[2][3],
        )
    }

    /// Apply linear part only to a 3D direction/displacement vector.
    #[inline]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z,
            self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z,
            self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z,
        )
    }

    /// Apply transform to a surface normal (uses cofactor matrix for general affine transforms).
    pub fn transform_normal(&self, n: Vec3) -> Vec3 {
        let m = &self.m;
        // Cofactor matrix of 3x3 linear block (inverse-transpose times det)
        let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
        let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
        let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
        let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
        let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
        let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
        let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let out = Vec3::new(
            c00 * n.x + c01 * n.y + c02 * n.z,
            c10 * n.x + c11 * n.y + c12 * n.z,
            c20 * n.x + c21 * n.y + c22 * n.z,
        );
        let sign = if self.det3() < 0.0 { -1.0 } else { 1.0 };
        out.scale(sign).normalize_or(Vec3::Z)
    }

    /// Transform a placement frame (assumes orthogonal + uniform scale, preserving right-handedness).
    pub fn transform_frame(&self, f: &Frame3D) -> Frame3D {
        let origin = self.transform_point(f.origin);
        let z = self.transform_vector(f.z_axis).normalize_or(Vec3::Z);
        let x = self.transform_vector(f.x_axis);
        Frame3D::from_axes(origin, Some(z), Some(x))
    }

    /// Build `ITEM_DEFINED_TRANSFORMATION` mapping `from_frame` -> `to_frame`.
    pub fn from_frames(from_frame: &Frame3D, to_frame: &Frame3D) -> Self {
        to_frame.to_transform().mul(&from_frame.to_inverse_transform())
    }
}

/// 3D axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb3 {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb3 {
    fn default() -> Self {
        Self::empty()
    }
}

impl Aabb3 {
    pub const fn empty() -> Self {
        Self {
            min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
            && self.min.is_finite()
            && self.max.is_finite()
    }

    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        if !p.is_finite() {
            return;
        }
        if p.x < self.min.x {
            self.min.x = p.x;
        }
        if p.y < self.min.y {
            self.min.y = p.y;
        }
        if p.z < self.min.z {
            self.min.z = p.z;
        }
        if p.x > self.max.x {
            self.max.x = p.x;
        }
        if p.y > self.max.y {
            self.max.y = p.y;
        }
        if p.z > self.max.z {
            self.max.z = p.z;
        }
    }

    #[inline]
    pub fn expand_aabb(&mut self, other: &Self) {
        if other.is_valid() {
            self.expand_point(other.min);
            self.expand_point(other.max);
        }
    }

    #[inline]
    pub fn size(&self) -> Vec3 {
        if self.is_valid() {
            self.max.sub(self.min)
        } else {
            Vec3::ZERO
        }
    }

    #[inline]
    pub fn diagonal(&self) -> f64 {
        self.size().norm()
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        if self.is_valid() {
            self.min.add(self.max).scale(0.5)
        } else {
            Vec3::ZERO
        }
    }
}

/// Normalize angle difference `a - b` into `[-pi, pi]`.
#[inline]
pub fn wrap_angle_pi(mut a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    a = (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI;
    a
}
