//! 3-Axis Orthogonal Multi-Span Tri-Dexel Stock (`TriDexelStock`) for 5-Axis & Robotics IPW.
//!
//! Eliminates vertical-wall and undercut blind spots of single-direction heightfields by maintaining
//! three independent orthogonal multi-interval dexel grids along X, Y, and Z:
//! - `z_grid` (`nx * ny` rays along Z): resolves top/bottom surfaces and Z-axis undercuts
//! - `x_grid` (`ny * nz` rays along X): resolves left/right vertical walls, side pockets & T-slots
//! - `y_grid` (`nx * nz` rays along Y): resolves front/back vertical walls & inclined 5-axis bores
//!
//! Each ray stores a sorted list of disjoint solid intervals `[(lo, hi), ...]`, enabling exact
//! splitting of a solid span when a side/tilted cutter carves an undercut or through-tunnel.
//! Supports `±0.005 mm` deviation mapping by querying the dexel direction most aligned with each
//! target surface normal (zero blind spots on steep walls or overhangs).

use serde::Serialize;

use crate::bvh::slerp_unit;
use crate::dexel::{CollisionEvent, MeshData};
use crate::voxel_ipw::{
    exact_swept_aabb_witness, exact_tool_aabb_witness, slab_clip_segment_to_aabb,
    DeviationMapReport, RecordedSweep, ToolAssemblyExtra, ToolSweep5Axis,
};

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Subtract cutting interval `[cut_lo, cut_hi]` from a sorted list of disjoint solid intervals.
/// Returns total removed length along the ray.
fn subtract_interval(spans: &mut Vec<(f64, f64)>, cut_lo: f64, cut_hi: f64) -> f64 {
    if cut_hi <= cut_lo + 1e-9 || spans.is_empty() {
        return 0.0;
    }
    let mut removed = 0.0;
    let mut i = 0;
    while i < spans.len() {
        let (s_lo, s_hi) = spans[i];
        if cut_hi <= s_lo + 1e-9 {
            break;
        }
        if cut_lo >= s_hi - 1e-9 {
            i += 1;
            continue;
        }
        let ov_lo = s_lo.max(cut_lo);
        let ov_hi = s_hi.min(cut_hi);
        if ov_hi > ov_lo {
            removed += ov_hi - ov_lo;
        }
        if cut_lo <= s_lo + 1e-9 && cut_hi >= s_hi - 1e-9 {
            // Entire span removed
            spans.remove(i);
        } else if cut_lo <= s_lo + 1e-9 {
            // Trim lower end
            spans[i].0 = cut_hi;
            i += 1;
        } else if cut_hi >= s_hi - 1e-9 {
            // Trim upper end
            spans[i].1 = cut_lo;
            i += 1;
        } else {
            // Split span into two (undercut / through-tunnel!)
            spans[i].1 = cut_lo;
            spans.insert(i + 1, (cut_hi, s_hi));
            i += 2;
        }
    }
    removed
}

/// Compute exact intersection interval `[t_min, t_max]` of an axis-aligned ray `O + t * d`
/// (where `d` is unit vector along axis 0=X, 1=Y, or 2=Z) with a tilted finite tool cylinder
/// `(tip, u, radius, flute_length)` plus optional hemispherical ball tip (`is_ball`).
#[inline]
fn ray_intersect_tool(
    origin: [f64; 3],
    axis_idx: usize,
    tip: [f64; 3],
    u: [f64; 3],
    radius: f64,
    flute_length: f64,
    is_ball: bool,
) -> Option<(f64, f64)> {
    // Cylinder base starts at `tip` (or `tip + radius * u` for ball-end cutter)
    let cyl_start = if is_ball { radius.min(flute_length) } else { 0.0 };
    let cyl_end = flute_length.max(cyl_start + 1e-4);

    let mut d = [0.0_f64; 3];
    d[axis_idx] = 1.0;

    let delta = sub3(origin, tip);
    let d_dot_u = u[axis_idx];
    let delta_dot_u = dot3(delta, u);

    // Component perpendicular to tool axis u: w(t) = w0 + t * w1
    let w0 = [
        delta[0] - delta_dot_u * u[0],
        delta[1] - delta_dot_u * u[1],
        delta[2] - delta_dot_u * u[2],
    ];
    let w1 = [
        d[0] - d_dot_u * u[0],
        d[1] - d_dot_u * u[1],
        d[2] - d_dot_u * u[2],
    ];

    let r2 = radius * radius;
    let mut best: Option<(f64, f64)> = None;

    // 1. Finite cylinder intersection: ||w0 + t*w1||^2 <= R^2 AND q(t) = delta_dot_u + t*d_dot_u in [cyl_start, cyl_end]
    let a = dot3(w1, w1);
    let b = 2.0 * dot3(w0, w1);
    let c = dot3(w0, w0) - r2;

    let cyl_rad_range = if a > 1e-12 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            Some(((-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)))
        } else {
            None
        }
    } else if c <= 0.0 {
        Some((f64::NEG_INFINITY, f64::INFINITY))
    } else {
        None
    };

    if let Some((mut t0, mut t1)) = cyl_rad_range {
        if d_dot_u.abs() > 1e-12 {
            let qa = (cyl_start - delta_dot_u) / d_dot_u;
            let qb = (cyl_end - delta_dot_u) / d_dot_u;
            let (q_lo, q_hi) = if qa <= qb { (qa, qb) } else { (qb, qa) };
            t0 = t0.max(q_lo);
            t1 = t1.min(q_hi);
        } else if delta_dot_u < cyl_start || delta_dot_u > cyl_end {
            t0 = 1.0;
            t1 = -1.0;
        }
        if t1 > t0 + 1e-9 {
            best = Some((t0, t1));
        }
    }

    // 2. Optional ball-end sphere centered at `tip + radius * u`
    if is_ball {
        let center = [
            tip[0] + radius * u[0],
            tip[1] + radius * u[1],
            tip[2] + radius * u[2],
        ];
        let oc = sub3(origin, center);
        let b_s = 2.0 * oc[axis_idx];
        let c_s = dot3(oc, oc) - r2;
        let disc_s = b_s * b_s - 4.0 * c_s;
        if disc_s >= 0.0 {
            let sd = disc_s.sqrt();
            let s0 = 0.5 * (-b_s - sd);
            let s1 = 0.5 * (-b_s + sd);
            best = match best {
                Some((b0, b1)) => Some((b0.min(s0), b1.max(s1))),
                None => Some((s0, s1)),
            };
        }
    }

    best
}

#[derive(Debug, Clone, Serialize)]
pub struct TriDexelSummary {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub initial_volume_mm3: f64,
    pub current_volume_mm3: f64,
    pub removed_volume_mm3: f64,
    pub removal_percent: f64,
    pub undercut_rays_count: usize,
    pub collision_count: usize,
}

/// 3-direction orthogonal multi-span dexel stock (X, Y, Z) for 5-axis & robotics IPW.
#[derive(Debug, Clone)]
pub struct TriDexelStock {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    /// `nx * ny` rays along Z (index `ix * ny + iy`)
    pub z_grid: Vec<Vec<(f64, f64)>>,
    /// `ny * nz` rays along X (index `iy * nz + iz`)
    pub x_grid: Vec<Vec<(f64, f64)>>,
    /// `nx * nz` rays along Y (index `ix * nz + iz`)
    pub y_grid: Vec<Vec<(f64, f64)>>,
    pub initial_volume_mm3: f64,
    pub collisions: Vec<CollisionEvent>,
    recorded_sweeps: Vec<RecordedSweep>,
}

impl TriDexelStock {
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
        let (xa, xb) = if x_min.is_finite() && x_max.is_finite() {
            (x_min.min(x_max), x_min.max(x_max))
        } else {
            (-10.0, 10.0)
        };
        let (ya, yb) = if y_min.is_finite() && y_max.is_finite() {
            (y_min.min(y_max), y_min.max(y_max))
        } else {
            (-10.0, 10.0)
        };
        let (za, zb) = if z_min.is_finite() && z_max.is_finite() {
            (z_min.min(z_max), z_min.max(z_max))
        } else {
            (-10.0, 0.0)
        };
        let (x_min, x_max) = (xa, xb.max(xa + 1e-3));
        let (y_min, y_max) = (ya, yb.max(ya + 1e-3));
        let (z_min, z_max) = (za, zb.max(za + 1e-3));
        let nx = nx.clamp(8, 256);
        let ny = ny.clamp(8, 256);
        let nz = nz.clamp(8, 256);
        let dx = (x_max - x_min).max(1e-3) / nx as f64;
        let dy = (y_max - y_min).max(1e-3) / ny as f64;
        let dz = (z_max - z_min).max(1e-3) / nz as f64;

        let z_grid = vec![vec![(z_min, z_max)]; nx * ny];
        let x_grid = vec![vec![(x_min, x_max)]; ny * nz];
        let y_grid = vec![vec![(y_min, y_max)]; nx * nz];
        let initial_volume_mm3 = (x_max - x_min).max(0.0) * (y_max - y_min).max(0.0) * (z_max - z_min).max(0.0);

        Self {
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            z_grid,
            x_grid,
            y_grid,
            initial_volume_mm3,
            collisions: Vec::new(),
            recorded_sweeps: Vec::new(),
        }
    }

    #[inline]
    fn x_center(&self, ix: usize) -> f64 {
        self.x_min + (ix as f64 + 0.5) * self.dx
    }

    #[inline]
    fn y_center(&self, iy: usize) -> f64 {
        self.y_min + (iy as f64 + 0.5) * self.dy
    }

    #[inline]
    fn z_center(&self, iz: usize) -> f64 {
        self.z_min + (iz as f64 + 0.5) * self.dz
    }

    /// Compute current solid volume (mm^3) as the average across all three orthogonal dexel directions.
    pub fn current_volume_mm3(&self) -> f64 {
        let vz: f64 = self
            .z_grid
            .iter()
            .map(|sp| sp.iter().map(|(a, b)| (b - a).max(0.0)).sum::<f64>())
            .sum::<f64>()
            * self.dx
            * self.dy;
        let vx: f64 = self
            .x_grid
            .iter()
            .map(|sp| sp.iter().map(|(a, b)| (b - a).max(0.0)).sum::<f64>())
            .sum::<f64>()
            * self.dy
            * self.dz;
        let vy: f64 = self
            .y_grid
            .iter()
            .map(|sp| sp.iter().map(|(a, b)| (b - a).max(0.0)).sum::<f64>())
            .sum::<f64>()
            * self.dx
            * self.dz;
        (vx + vy + vz) / 3.0
    }

    pub fn removed_volume_mm3(&self) -> f64 {
        (self.initial_volume_mm3 - self.current_volume_mm3()).max(0.0)
    }

    pub fn removal_percent(&self) -> f64 {
        if self.initial_volume_mm3 <= 1e-9 {
            0.0
        } else {
            (self.removed_volume_mm3() / self.initial_volume_mm3 * 100.0).clamp(0.0, 100.0)
        }
    }

    /// Count rays with >= 2 disjoint intervals (true undercuts / through-tunnels captured by Tri-Dexel).
    pub fn undercut_rays_count(&self) -> usize {
        let cz = self.z_grid.iter().filter(|s| s.len() >= 2).count();
        let cx = self.x_grid.iter().filter(|s| s.len() >= 2).count();
        let cy = self.y_grid.iter().filter(|s| s.len() >= 2).count();
        cz + cx + cy
    }

    /// Check whether a 3D point `(x, y, z)` lies inside remaining material using majority vote across X/Y/Z rays.
    pub fn is_point_inside(&self, p: [f64; 3]) -> bool {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return false;
        }
        if p[0] < self.x_min
            || p[0] > self.x_max
            || p[1] < self.y_min
            || p[1] > self.y_max
            || p[2] < self.z_min
            || p[2] > self.z_max
        {
            return false;
        }
        let ix = (((p[0] - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let iy = (((p[1] - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iz = (((p[2] - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;

        let in_z = self.z_grid[ix * self.ny + iy]
            .iter()
            .any(|&(a, b)| p[2] >= a - 1e-6 && p[2] <= b + 1e-6);
        let in_x = self.x_grid[iy * self.nz + iz]
            .iter()
            .any(|&(a, b)| p[0] >= a - 1e-6 && p[0] <= b + 1e-6);
        let in_y = self.y_grid[ix * self.nz + iz]
            .iter()
            .any(|&(a, b)| p[1] >= a - 1e-6 && p[1] <= b + 1e-6);

        (in_z as u8) + (in_x as u8) + (in_y as u8) >= 2
    }

    /// Subtract one 5-axis tool pose `(tip, u, radius, flute_length, is_ball)` from all three orthogonal grids.
    fn subtract_tool_pose(
        &mut self,
        tip: [f64; 3],
        u: [f64; 3],
        radius: f64,
        flute_length: f64,
        is_ball: bool,
    ) -> f64 {
        let top = [
            tip[0] + flute_length * u[0],
            tip[1] + flute_length * u[1],
            tip[2] + flute_length * u[2],
        ];
        let pad = radius + 0.05;
        let bx0 = tip[0].min(top[0]) - pad;
        let bx1 = tip[0].max(top[0]) + pad;
        let by0 = tip[1].min(top[1]) - pad;
        let by1 = tip[1].max(top[1]) + pad;
        let bz0 = tip[2].min(top[2]) - pad;
        let bz1 = tip[2].max(top[2]) + pad;

        if bx1 < self.x_min
            || bx0 > self.x_max
            || by1 < self.y_min
            || by0 > self.y_max
            || bz1 < self.z_min
            || bz0 > self.z_max
        {
            return 0.0;
        }

        let ix0 = (((bx0 - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let ix1 = (((bx1 - self.x_min) / self.dx).ceil() as isize).clamp(0, self.nx as isize - 1) as usize;
        let iy0 = (((by0 - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iy1 = (((by1 - self.y_min) / self.dy).ceil() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iz0 = (((bz0 - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
        let iz1 = (((bz1 - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;

        let mut removed_vol = 0.0;

        // 1. Z-rays (nx * ny)
        for ix in ix0..=ix1 {
            let rx = self.x_center(ix);
            for iy in iy0..=iy1 {
                let ry = self.y_center(iy);
                if let Some((t0, t1)) = ray_intersect_tool([rx, ry, 0.0], 2, tip, u, radius, flute_length, is_ball) {
                    let rem = subtract_interval(&mut self.z_grid[ix * self.ny + iy], t0, t1);
                    removed_vol += rem * self.dx * self.dy;
                }
            }
        }

        // 2. X-rays (ny * nz)
        for iy in iy0..=iy1 {
            let ry = self.y_center(iy);
            for iz in iz0..=iz1 {
                let rz = self.z_center(iz);
                if let Some((t0, t1)) = ray_intersect_tool([0.0, ry, rz], 0, tip, u, radius, flute_length, is_ball) {
                    let rem = subtract_interval(&mut self.x_grid[iy * self.nz + iz], t0, t1);
                    removed_vol += rem * self.dy * self.dz;
                }
            }
        }

        // 3. Y-rays (nx * nz)
        for ix in ix0..=ix1 {
            let rx = self.x_center(ix);
            for iz in iz0..=iz1 {
                let rz = self.z_center(iz);
                if let Some((t0, t1)) = ray_intersect_tool([rx, 0.0, rz], 1, tip, u, radius, flute_length, is_ball) {
                    let rem = subtract_interval(&mut self.y_grid[ix * self.nz + iz], t0, t1);
                    removed_vol += rem * self.dx * self.dz;
                }
            }
        }

        removed_vol / 3.0
    }

    /// Check whether a finite cylindrical/ball tool segment intersects any solid dexel span
    /// across all three orthogonal grids (exact continuous intersection along X, Y, and Z rays).
    #[allow(clippy::too_many_arguments)]
    fn tool_segment_intersects_stock(
        &self,
        base: [f64; 3],
        u: [f64; 3],
        radius: f64,
        length: f64,
        is_ball: bool,
        shrink: f64,
        min_overlap: f64,
    ) -> bool {
        if !radius.is_finite() || !length.is_finite() || radius <= 1e-6 || length <= 1e-6 {
            return false;
        }
        let eff_r = (radius - shrink).max(0.05);
        let top = [
            base[0] + length * u[0],
            base[1] + length * u[1],
            base[2] + length * u[2],
        ];
        let pad = eff_r;
        let bx0 = base[0].min(top[0]) - pad;
        let bx1 = base[0].max(top[0]) + pad;
        let by0 = base[1].min(top[1]) - pad;
        let by1 = base[1].max(top[1]) + pad;
        let bz0 = base[2].min(top[2]) - pad;
        let bz1 = base[2].max(top[2]) + pad;

        if bx1 <= self.x_min + min_overlap
            || bx0 >= self.x_max - min_overlap
            || by1 <= self.y_min + min_overlap
            || by0 >= self.y_max - min_overlap
            || bz1 <= self.z_min + min_overlap
            || bz0 >= self.z_max - min_overlap
        {
            return false;
        }

        // Exact analytical CSG edge, corner & freshly-machined IPW wall check (resolution-independent):
        // closes shallow edge (e.g. Y=24.98, 0.020mm), corner (0.080mm diagonal), and 0.005mm/0.020mm
        // freshly-machined wall blind spots without false-flagging tilted 5X G00 vertical retracts.
        if min_overlap < 0.04 {
            let csg_thresh = -0.0015_f64;
            if let Some(q_witness) = exact_tool_aabb_witness(
                base,
                u,
                eff_r,
                length,
                is_ball,
                [self.x_min, self.y_min, self.z_min],
                [self.x_max, self.y_max, self.z_max],
                0.001,
            ) {
                let cut_away = self
                    .recorded_sweeps
                    .iter()
                    .any(|sw| sw.contains_point(q_witness) && sw.signed_distance(q_witness) <= -0.0005);
                if !cut_away {
                    return true;
                }
            }
            let ref_v = if u[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let e1 = norm3([
                u[1] * ref_v[2] - u[2] * ref_v[1],
                u[2] * ref_v[0] - u[0] * ref_v[2],
                u[0] * ref_v[1] - u[1] * ref_v[0],
            ]);
            let e2 = [
                u[1] * e1[2] - u[2] * e1[1],
                u[2] * e1[0] - u[0] * e1[2],
                u[0] * e1[1] - u[1] * e1[0],
            ];
            let cell_min = self.dx.min(self.dy).min(self.dz).max(0.25);
            let step_h = (cell_min * 0.85).min(radius * 0.6).max(0.5);
            let n_h = ((length / step_h).ceil() as usize).clamp(3, 24);
            let n_ring = if self.recorded_sweeps.is_empty() { 16usize } else { 72usize };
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
                let r_loc = if is_ball && h < eff_r {
                    let dh = eff_r - h;
                    (eff_r * eff_r - dh * dh).max(0.0).sqrt()
                } else {
                    eff_r
                };
                let c = [base[0] + h * u[0], base[1] + h * u[1], base[2] + h * u[2]];
                if c[0] + r_loc < self.x_min
                    || c[0] - r_loc > self.x_max
                    || c[1] + r_loc < self.y_min
                    || c[1] - r_loc > self.y_max
                    || c[2] + r_loc < self.z_min
                    || c[2] - r_loc > self.z_max
                {
                    continue;
                }
                if self.exact_csg_ipw_sdf(c) < csg_thresh {
                    return true;
                }
                if r_loc > 1e-4 {
                    for k in 0..n_ring {
                        let ang = (k as f64) * (std::f64::consts::TAU / n_ring as f64);
                        let (sa, ca) = ang.sin_cos();
                        let pt = [
                            c[0] + r_loc * (ca * e1[0] + sa * e2[0]),
                            c[1] + r_loc * (ca * e1[1] + sa * e2[1]),
                            c[2] + r_loc * (ca * e1[2] + sa * e2[2]),
                        ];
                        if self.exact_csg_ipw_sdf(pt) < csg_thresh {
                            return true;
                        }
                    }
                    if r_loc > self.dx.min(self.dy).min(self.dz) * 0.5 {
                        let r_mid = r_loc * 0.5;
                        for k in 0..16 {
                            let ang = (k as f64) * (std::f64::consts::TAU / 16.0);
                            let (sa, ca) = ang.sin_cos();
                            let pt = [
                                c[0] + r_mid * (ca * e1[0] + sa * e2[0]),
                                c[1] + r_mid * (ca * e1[1] + sa * e2[1]),
                                c[2] + r_mid * (ca * e1[2] + sa * e2[2]),
                            ];
                            if self.exact_csg_ipw_sdf(pt) < csg_thresh {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        }

        let ix0 = (((bx0 - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let ix1 = (((bx1 - self.x_min) / self.dx).ceil() as isize).clamp(0, self.nx as isize - 1) as usize;
        let iy0 = (((by0 - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iy1 = (((by1 - self.y_min) / self.dy).ceil() as isize).clamp(0, self.ny as isize - 1) as usize;
        let iz0 = (((bz0 - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
        let iz1 = (((bz1 - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;

        // 1. Z-rays (vertical / top-bottom engagement)
        for ix in ix0..=ix1 {
            let rx = self.x_center(ix);
            for iy in iy0..=iy1 {
                let ry = self.y_center(iy);
                if let Some((t0, t1)) = ray_intersect_tool([rx, ry, 0.0], 2, base, u, eff_r, length, is_ball) {
                    for &(s_lo, s_hi) in &self.z_grid[ix * self.ny + iy] {
                        if s_hi.min(t1) - s_lo.max(t0) > min_overlap {
                            return true;
                        }
                    }
                }
            }
        }

        // 2. X-rays (continuous lateral engagement along X)
        for iy in iy0..=iy1 {
            let ry = self.y_center(iy);
            for iz in iz0..=iz1 {
                let rz = self.z_center(iz);
                if let Some((t0, t1)) = ray_intersect_tool([0.0, ry, rz], 0, base, u, eff_r, length, is_ball) {
                    for &(s_lo, s_hi) in &self.x_grid[iy * self.nz + iz] {
                        if s_hi.min(t1) - s_lo.max(t0) > min_overlap {
                            return true;
                        }
                    }
                }
            }
        }

        // 3. Y-rays (continuous lateral engagement along Y)
        for ix in ix0..=ix1 {
            let rx = self.x_center(ix);
            for iz in iz0..=iz1 {
                let rz = self.z_center(iz);
                if let Some((t0, t1)) = ray_intersect_tool([rx, 0.0, rz], 1, base, u, eff_r, length, is_ball) {
                    for &(s_lo, s_hi) in &self.y_grid[ix * self.nz + iz] {
                        if s_hi.min(t1) - s_lo.max(t0) > min_overlap {
                            return true;
                        }
                    }
                }
            }
        }

        // 4. Sub-cell micro-cutter guard (when eff_r < cell spacing so centerline could pass between ray centers)
        if eff_r < self.dx.max(self.dy).max(self.dz) {
            for frac in [0.05_f64, 0.5, 0.95] {
                let p = [
                    base[0] + (length * frac) * u[0],
                    base[1] + (length * frac) * u[1],
                    base[2] + (length * frac) * u[2],
                ];
                if self.is_point_inside(p) {
                    return true;
                }
            }
        }

        false
    }

    #[inline]
    fn exact_csg_ipw_sdf(&self, p: [f64; 3]) -> f64 {
        let dx = (self.x_min - p[0]).max(p[0] - self.x_max);
        let dy = (self.y_min - p[1]).max(p[1] - self.y_max);
        let dz = (self.z_min - p[2]).max(p[2] - self.z_max);
        let mut d = if dx <= 0.0 && dy <= 0.0 && dz <= 0.0 {
            dx.max(dy).max(dz)
        } else {
            let ox = dx.max(0.0);
            let oy = dy.max(0.0);
            let oz = dz.max(0.0);
            (ox * ox + oy * oy + oz * oz).sqrt()
        };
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

    /// Apply a 5-axis (or 3-axis / robotics) linear tool sweep across all 3 orthogonal dexel grids.
    pub fn apply_5axis_sweep(&mut self, sweep: ToolSweep5Axis, op_id: &str, block_index: usize) {
        self.apply_5axis_sweep_with_assembly(sweep, ToolAssemblyExtra::default(), op_id, block_index);
    }

    /// Apply a 5-axis sweep with full cutter + shank + holder rapid collision verification.
    pub fn apply_5axis_sweep_with_assembly(
        &mut self,
        sweep: ToolSweep5Axis,
        extra: ToolAssemblyExtra,
        op_id: &str,
        block_index: usize,
    ) {
        if !sweep.p0.iter().all(|v| v.is_finite())
            || !sweep.p1.iter().all(|v| v.is_finite())
            || !sweep.axis0.iter().all(|v| v.is_finite())
            || !sweep.axis1.iter().all(|v| v.is_finite())
            || !sweep.tool_radius.is_finite()
            || !sweep.flute_length.is_finite()
            || sweep.tool_radius <= 1e-6
            || sweep.flute_length <= 1e-6
        {
            return;
        }
        let u0 = norm3(sweep.axis0);
        let u1 = norm3(sweep.axis1);
        let dp = sub3(sweep.p1, sweep.p0);
        let dist = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
        let ang_cos = dot3(u0, u1).clamp(-1.0, 1.0);
        let ang_deg = ang_cos.acos().to_degrees();

        // Pure retract along +tool_axis does not false-flag RAPID_IN_STOCK at the starting contact point
        let is_pure_retract = sweep.is_rapid && dist > 1e-4 && (dot3(dp, u0) / dist) > 0.96 && ang_deg < 1.0;

        if !sweep.is_rapid {
            self.recorded_sweeps.push(RecordedSweep::from_sweep(sweep));
        }

        let mut rapid_hit = false;
        let mut rapid_hit_pt = sweep.p1;
        let mut rapid_hit_part = "cutter";

        // Exact continuous analytical sweep check for non-retract G00 against stock AABB minus recorded cuts
        if sweep.is_rapid && !is_pure_retract {
            let bmin = [self.x_min, self.y_min, self.z_min];
            let bmax = [self.x_max, self.y_max, self.z_max];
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
                if let Some((t_hit, q_witness)) = exact_swept_aabb_witness(
                    sweep.p0, sweep.p1, u0, u1, base_off, eff_r, len, is_b, bmin, bmax, 0.001, 0.0,
                ) {
                    let cut_away = self
                        .recorded_sweeps
                        .iter()
                        .any(|sw| sw.contains_point(q_witness) && sw.signed_distance(q_witness) <= -0.0005);
                    if !cut_away {
                        rapid_hit = true;
                        rapid_hit_pt = [
                            sweep.p0[0] + t_hit * dp[0],
                            sweep.p0[1] + t_hit * dp[1],
                            sweep.p0[2] + t_hit * dp[2],
                        ];
                        rapid_hit_part = part_label;
                        break;
                    }
                }
            }
        }

        if !rapid_hit {
            let cell_min = self.dx.min(self.dy).min(self.dz).max(0.25);
            let total_reach = sweep.flute_length
                + extra.shank_length
                + extra.holder_length
                + sweep.tool_radius.max(extra.shank_radius).max(extra.holder_radius)
                + 0.05;
            let slab_range = if sweep.is_rapid {
                slab_clip_segment_to_aabb(
                    sweep.p0,
                    sweep.p1,
                    [self.x_min, self.y_min, self.z_min],
                    [self.x_max, self.y_max, self.z_max],
                    total_reach,
                    0.0,
                )
            } else {
                Some((0.0, 1.0))
            };

            if let Some((t_lo, t_hi)) = slab_range {
                let span_dist = dist * (t_hi - t_lo);
                let step_size = if sweep.is_rapid {
                    (sweep.tool_radius * 0.05).min(cell_min * 0.25).clamp(0.05, 0.25)
                } else {
                    (sweep.tool_radius * 0.45)
                        .min(self.dx.min(self.dy).min(self.dz) * 0.85)
                        .max(0.25)
                };
                let n_lin = (span_dist / step_size).ceil() as usize;
                let n_ang = (ang_deg * (t_hi - t_lo) / if sweep.is_rapid { 1.5 } else { 3.0 }).ceil() as usize;
                let n_steps = n_lin.max(n_ang).clamp(1, 4096);

                for s in 0..=n_steps {
                    let t = t_lo + (t_hi - t_lo) * (s as f64 / n_steps as f64);
                    if is_pure_retract && s == 0 && t_lo <= 1e-9 {
                        continue;
                    }
                    let tip = [
                        sweep.p0[0] + t * dp[0],
                        sweep.p0[1] + t * dp[1],
                        sweep.p0[2] + t * dp[2],
                    ];
                    let u = if ang_deg > 1e-4 {
                        slerp_unit(u0, u1, t)
                    } else {
                        u0
                    };

                    if sweep.is_rapid {
                        let cutter_shrink = if is_pure_retract { 0.08 } else { 0.001 };
                        let cutter_overlap = if is_pure_retract { 0.05 } else { 0.002 };
                        let cutter_hit = self.tool_segment_intersects_stock(
                            tip,
                            u,
                            sweep.tool_radius,
                            sweep.flute_length,
                            sweep.is_ball,
                            cutter_shrink,
                            cutter_overlap,
                        );
                        let shank_base = [
                            tip[0] + sweep.flute_length * u[0],
                            tip[1] + sweep.flute_length * u[1],
                            tip[2] + sweep.flute_length * u[2],
                        ];
                        let shank_hit = extra.shank_length > 1e-4
                            && extra.shank_radius > 1e-4
                            && self.tool_segment_intersects_stock(
                                shank_base,
                                u,
                                extra.shank_radius,
                                extra.shank_length,
                                false,
                                cutter_shrink,
                                cutter_overlap,
                            );
                        let holder_base = [
                            shank_base[0] + extra.shank_length * u[0],
                            shank_base[1] + extra.shank_length * u[1],
                            shank_base[2] + extra.shank_length * u[2],
                        ];
                        let holder_hit = extra.holder_length > 1e-4
                            && extra.holder_radius > 1e-4
                            && self.tool_segment_intersects_stock(
                                holder_base,
                                u,
                                extra.holder_radius,
                                extra.holder_length,
                                false,
                                0.001,
                                0.002,
                            );
                        if cutter_hit || shank_hit || holder_hit {
                            rapid_hit = true;
                            rapid_hit_pt = tip;
                            rapid_hit_part = if holder_hit && !cutter_hit {
                                "toolholder"
                            } else if shank_hit && !cutter_hit {
                                "tool shank"
                            } else {
                                "cutter"
                            };
                            break;
                        }
                    } else {
                        self.subtract_tool_pose(tip, u, sweep.tool_radius, sweep.flute_length, sweep.is_ball);
                    }
                }
            }
        }

        if rapid_hit && self.collisions.len() < 128 {
            self.collisions.push(CollisionEvent {
                severity: "ERROR".to_string(),
                code: "RAPID_IN_STOCK".to_string(),
                operation_id: op_id.to_string(),
                block_index,
                x: rapid_hit_pt[0],
                y: rapid_hit_pt[1],
                z: rapid_hit_pt[2],
                message: format!(
                    "5X Tri-Dexel rapid move (G00, {rapid_hit_part}) collides with stock at ({:.2}, {:.2}, {:.2})",
                    rapid_hit_pt[0], rapid_hit_pt[1], rapid_hit_pt[2]
                ),
            });
        }
    }

    /// Evaluate signed deviation of each target CAD vertex `(vx, vy, vz)` with outward normal `(nx, ny, nz)`
    /// against the Tri-Dexel IPW along the most aligned orthogonal dexel axis (`±0.005 mm` capable, zero blind spots).
    ///
    /// Sign convention:
    /// - `< -tolerance_mm` => gouge (material over-cut below target surface)
    /// - `|dev| <= tolerance_mm` => in tolerance
    /// - `> +tolerance_mm` => rest material (excess stock remaining above target surface)
    pub fn evaluate_deviation_map(
        &self,
        part_vertices: &[f32],
        part_normals: &[f32],
        tolerance_mm: f64,
    ) -> DeviationMapReport {
        let n_verts = part_vertices.len() / 3;
        let has_normals = part_normals.len() >= n_verts * 3;
        let mut vertex_colors: Vec<f32> = Vec::with_capacity(n_verts * 3);
        let mut gouge_count = 0usize;
        let mut rest_count = 0usize;
        let mut in_tol_count = 0usize;
        let mut max_gouge = 0.0_f64;
        let mut max_rest = 0.0_f64;

        for i in 0..n_verts {
            let vx = part_vertices[i * 3] as f64;
            let vy = part_vertices[i * 3 + 1] as f64;
            let vz = part_vertices[i * 3 + 2] as f64;
            if !vx.is_finite() || !vy.is_finite() || !vz.is_finite() {
                in_tol_count += 1;
                vertex_colors.extend_from_slice(&[0.16, 0.78, 0.36]);
                continue;
            }
            let (nx_v, ny_v, nz_v) = if has_normals {
                (
                    part_normals[i * 3] as f64,
                    part_normals[i * 3 + 1] as f64,
                    part_normals[i * 3 + 2] as f64,
                )
            } else {
                (0.0, 0.0, 1.0)
            };

            let ax = nx_v.abs();
            let ay = ny_v.abs();
            let az = nz_v.abs();

            let ix = (((vx - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
            let iy = (((vy - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
            let iz = (((vz - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;

            let (spans, coord, sign) = if az >= ax && az >= ay {
                (&self.z_grid[ix * self.ny + iy], vz, if nz_v >= 0.0 { 1.0 } else { -1.0 })
            } else if ax >= ay {
                (&self.x_grid[iy * self.nz + iz], vx, if nx_v >= 0.0 { 1.0 } else { -1.0 })
            } else {
                (&self.y_grid[ix * self.nz + iz], vy, if ny_v >= 0.0 { 1.0 } else { -1.0 })
            };

            // Signed distance along outward normal from target vertex to nearest matching dexel boundary:
            // For positive outward normal (+1), compare against upper span endpoint `hi`: dev = hi - coord
            // For negative outward normal (-1), compare against lower span endpoint `lo`: dev = coord - lo
            let dev = if spans.is_empty() {
                // Entire ray air => gouged
                -tolerance_mm * 2.0
            } else {
                let mut best_dev = f64::INFINITY;
                for &(lo, hi) in spans {
                    let candidate = if sign > 0.0 { hi - coord } else { coord - lo };
                    if candidate.abs() < best_dev.abs() {
                        best_dev = candidate;
                    }
                }
                best_dev
            };

            if dev < -tolerance_mm {
                gouge_count += 1;
                max_gouge = max_gouge.max(-dev);
                vertex_colors.extend_from_slice(&[0.92, 0.18, 0.18]);
            } else if dev > tolerance_mm {
                rest_count += 1;
                max_rest = max_rest.max(dev);
                vertex_colors.extend_from_slice(&[0.16, 0.48, 0.92]);
            } else {
                in_tol_count += 1;
                vertex_colors.extend_from_slice(&[0.16, 0.78, 0.36]);
            }
        }

        let in_tol_pct = if n_verts > 0 {
            (in_tol_count as f64 / n_verts as f64) * 100.0
        } else {
            100.0
        };

        DeviationMapReport {
            tolerance_mm,
            vertex_count: n_verts,
            in_tolerance_count: in_tol_count,
            in_tolerance_percent: (in_tol_pct * 100.0).round() / 100.0,
            gouge_count,
            rest_count,
            max_gouge_mm: (max_gouge * 10_000.0).round() / 10_000.0,
            max_rest_mm: (max_rest * 10_000.0).round() / 10_000.0,
            vertex_colors,
        }
    }

    /// Export triangulated surface quads at all X, Y, Z dexel endpoints (captures overhangs & undercuts).
    pub fn to_mesh_arrays(&self) -> MeshData {
        let mut vertices: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        let mut push_quad = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]| {
            let base = (vertices.len() / 3) as u32;
            for p in [p0, p1, p2, p3] {
                vertices.push(p[0] as f32);
                vertices.push(p[1] as f32);
                vertices.push(p[2] as f32);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };

        let hx = 0.5 * self.dx;
        let hy = 0.5 * self.dy;
        let hz = 0.5 * self.dz;

        // Z-caps (top +Z and bottom -Z faces including undercut ceilings/floors)
        for ix in 0..self.nx {
            let cx = self.x_center(ix);
            for iy in 0..self.ny {
                let cy = self.y_center(iy);
                for &(lo, hi) in &self.z_grid[ix * self.ny + iy] {
                    // Top (+Z)
                    push_quad(
                        [cx - hx, cy - hy, hi],
                        [cx + hx, cy - hy, hi],
                        [cx + hx, cy + hy, hi],
                        [cx - hx, cy + hy, hi],
                    );
                    // Bottom (-Z)
                    push_quad(
                        [cx - hx, cy - hy, lo],
                        [cx - hx, cy + hy, lo],
                        [cx + hx, cy + hy, lo],
                        [cx + hx, cy - hy, lo],
                    );
                }
            }
        }

        // X-caps (+X and -X vertical/overhang walls)
        for iy in 0..self.ny {
            let cy = self.y_center(iy);
            for iz in 0..self.nz {
                let cz = self.z_center(iz);
                for &(lo, hi) in &self.x_grid[iy * self.nz + iz] {
                    push_quad(
                        [hi, cy - hy, cz - hz],
                        [hi, cy + hy, cz - hz],
                        [hi, cy + hy, cz + hz],
                        [hi, cy - hy, cz + hz],
                    );
                    push_quad(
                        [lo, cy - hy, cz - hz],
                        [lo, cy - hy, cz + hz],
                        [lo, cy + hy, cz + hz],
                        [lo, cy + hy, cz - hz],
                    );
                }
            }
        }

        // Y-caps (+Y and -Y vertical/overhang walls)
        for ix in 0..self.nx {
            let cx = self.x_center(ix);
            for iz in 0..self.nz {
                let cz = self.z_center(iz);
                for &(lo, hi) in &self.y_grid[ix * self.nz + iz] {
                    push_quad(
                        [cx - hx, hi, cz - hz],
                        [cx - hx, hi, cz + hz],
                        [cx + hx, hi, cz + hz],
                        [cx + hx, hi, cz - hz],
                    );
                    push_quad(
                        [cx - hx, lo, cz - hz],
                        [cx + hx, lo, cz - hz],
                        [cx + hx, lo, cz + hz],
                        [cx - hx, lo, cz + hz],
                    );
                }
            }
        }

        MeshData { vertices, indices }
    }

    pub fn summary(&self) -> TriDexelSummary {
        TriDexelSummary {
            nx: self.nx,
            ny: self.ny,
            nz: self.nz,
            initial_volume_mm3: (self.initial_volume_mm3 * 100.0).round() / 100.0,
            current_volume_mm3: (self.current_volume_mm3() * 100.0).round() / 100.0,
            removed_volume_mm3: (self.removed_volume_mm3() * 100.0).round() / 100.0,
            removal_percent: (self.removal_percent() * 100.0).round() / 100.0,
            undercut_rays_count: self.undercut_rays_count(),
            collision_count: self.collisions.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tridexel_5axis_side_undercut_and_0005mm_deviation() {
        // 40x40x30 mm stock block
        let mut stock = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, 0.0, 30.0, 32, 32, 24);
        let v0 = stock.current_volume_mm3();
        assert!((v0 - 48_000.0).abs() < 1.0);

        // Carve a horizontal side tunnel along +X at Z=15 (a true undercut invisible to 1D Z-heightfields!)
        let side_pass = ToolSweep5Axis {
            p0: [-24.0, 0.0, 15.0],
            p1: [24.0, 0.0, 15.0],
            axis0: [1.0, 0.0, 0.0],
            axis1: [1.0, 0.0, 0.0],
            tool_radius: 4.0,
            flute_length: 10.0,
            is_ball: false,
            is_rapid: false,
        };
        stock.apply_5axis_sweep(side_pass, "side_bore_5x", 1);

        // Z-rays at y=0 must now be SPLIT into two intervals: [0..11] and [19..30] (true undercut!)
        assert!(stock.undercut_rays_count() > 20, "Expected split undercut rays, got {}", stock.undercut_rays_count());
        assert!(!stock.is_point_inside([0.0, 0.0, 15.0]), "Tunnel center must be air");
        assert!(stock.is_point_inside([0.0, 0.0, 26.0]), "Roof above tunnel must remain solid!");
        assert!(stock.is_point_inside([0.0, 0.0, 4.0]), "Floor below tunnel must remain solid!");
        assert!(stock.removed_volume_mm3() > 1_500.0);
        assert!(stock.collisions.is_empty());

        // Evaluate ±0.005 mm deviation on both top face (+Z) and side wall (+X): zero blind spots!
        let verts: Vec<f32> = vec![
            0.0, 10.0, 30.0, // exact top face
            20.0, 12.0, 15.0, // exact +X vertical wall
            0.0, 10.0, 29.95, // 0.05 mm excess rest on top
        ];
        let norms: Vec<f32> = vec![
            0.0, 0.0, 1.0,
            1.0, 0.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        let rep = stock.evaluate_deviation_map(&verts, &norms, 0.005);
        assert_eq!(rep.vertex_count, 3);
        assert_eq!(rep.in_tolerance_count, 2);
        assert_eq!(rep.rest_count, 1);
        assert_eq!(rep.gouge_count, 0);
        assert!((rep.max_rest_mm - 0.05).abs() < 0.005);

        let mesh = stock.to_mesh_arrays();
        assert!(mesh.vertices.len() > 1000);
        assert!(mesh.indices.len() > 1000);
    }

    #[test]
    fn test_tridexel_rapid_collision_detection() {
        let mut stock = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, 0.0, 20.0, 24, 24, 16);
        let crash = ToolSweep5Axis {
            p0: [0.0, 0.0, 30.0],
            p1: [0.0, 0.0, 5.0],
            axis0: [0.0, 0.0, 1.0],
            axis1: [0.0, 0.0, 1.0],
            tool_radius: 4.0,
            flute_length: 16.0,
            is_ball: false,
            is_rapid: true,
        };
        stock.apply_5axis_sweep(crash, "rapid_crash", 7);
        assert!(stock.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"));
    }

    #[test]
    fn test_tridexel_nan_and_inverted_bounds_safety() {
        // Inverted bounds (20..-20) must normalize safely without panicking or negative volume
        let mut stock = TriDexelStock::new_box(20.0, -20.0, 15.0, -15.0, 10.0, 0.0, 16, 16, 12);
        assert!((stock.current_volume_mm3() - 12_000.0).abs() < 1.0);

        // NaN / zero-radius sweeps must be ignored cleanly without UB or panic
        let nan_sweep = ToolSweep5Axis {
            p0: [f64::NAN, 0.0, 5.0],
            p1: [10.0, 0.0, 5.0],
            axis0: [0.0, 0.0, 1.0],
            axis1: [0.0, 0.0, 1.0],
            tool_radius: -2.0,
            flute_length: 10.0,
            is_ball: false,
            is_rapid: false,
        };
        stock.apply_5axis_sweep(nan_sweep, "bad", 1);
        assert!(!stock.is_point_inside([f64::NAN, 0.0, 5.0]));
        assert!((stock.current_volume_mm3() - 12_000.0).abs() < 1.0);
    }

    #[test]
    fn test_tridexel_lateral_rapid_g00_full_diameter_and_holder() {
        // Stock X[-20;20] Y[-20;20] Z[-10;0], D10 cutter (R=5)
        for (y_pos, expect_hit) in [(22.0, true), (24.0, true), (24.9, true), (25.1, false)] {
            let mut stock = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 36, 36, 24);
            let sweep = ToolSweep5Axis {
                p0: [-15.0, y_pos, -5.0],
                p1: [15.0, y_pos, -5.0],
                axis0: [0.0, 0.0, 1.0],
                axis1: [0.0, 0.0, 1.0],
                tool_radius: 5.0,
                flute_length: 20.0,
                is_ball: false,
                is_rapid: true,
            };
            stock.apply_5axis_sweep(sweep, "lat_g00", 1);
            let has_hit = stock.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK");
            assert_eq!(has_hit, expect_hit, "TriDexel lateral G00 at Y={y_pos} mismatch");
        }
    }

    #[test]
    fn test_re_p0_07_tridexel_diagonal_corner_and_002mm_grazing_all_grids() {
        for &(nx, ny, nz) in &[(18, 18, 12), (36, 36, 18), (80, 80, 40)] {
            // 1. Diagonal corner clip (0.080 mm penetration across corner (20, 20))
            let mut st_diag = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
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
                "TriDexel {nx}x{ny}x{nz} missed 0.08mm diagonal corner G00"
            );

            // 2. Grazing 0.020 mm edge clip at Y=24.98, Z=-0.1
            let mut st_edge = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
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
                "TriDexel {nx}x{ny}x{nz} missed 0.020mm grazing edge G00"
            );

            // 3. Safe clear pass at Y=25.05, Z=-0.1 must PASS
            let mut st_safe = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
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
                "TriDexel {nx}x{ny}x{nz} false-flagged safe Y=25.05 G00"
            );

            // 4. Freshly machined internal wall Y=15.0 (0.005 mm and 0.020 mm rapid clips)
            for &pen_mm in &[0.005_f64, 0.020_f64] {
                let mut st_fresh = TriDexelStock::new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, nx, ny, nz);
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
                    "TriDexel {nx}x{ny}x{nz} missed {pen_mm}mm rapid into freshly machined wall Y=15"
                );
            }
            // Safe +0.02mm pass along freshly machined wall AND vertical G00 retract from tilted 5X G01 top-plane exit
            let mut st_fresh_ok = TriDexelStock::new_box(-50.0, 50.0, -50.0, 50.0, 0.0, 58.0, nx, ny, nz);
            let tilt_axis = norm3([-0.4188, 0.1970, 0.8865]);
            st_fresh_ok.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [-35.616, 35.616, 43.35],
                    axis0: tilt_axis,
                    p1: [-42.534, 38.870, 58.0],
                    axis1: tilt_axis,
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: false,
                },
                "tilted_exit_g01",
                1,
            );
            st_fresh_ok.apply_5axis_sweep(
                ToolSweep5Axis {
                    p0: [-42.534, 38.870, 58.0],
                    axis0: tilt_axis,
                    p1: [-42.534, 38.870, 70.0],
                    axis1: tilt_axis,
                    tool_radius: 5.0,
                    flute_length: 25.0,
                    is_ball: false,
                    is_rapid: true,
                },
                "tilted_vertical_retract_g00",
                2,
            );
            assert!(
                st_fresh_ok.collisions.is_empty(),
                "TriDexel {nx}x{ny}x{nz} false-flagged vertical G00 retract from tilted 5X G01 exit"
            );
        }
    }
}
