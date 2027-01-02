//! Fast 2D HSM Cutter Engagement Angle & Adaptive Feed Modulation Engine.
//!
//! Tracks the remaining 2D stock geometry via a sub-cell Signed Distance Field (SDF) grid
//! carved by the swept cutter capsule along each motion step, measures the actual cutting arc
//! engagement angle (`0..180 deg`) over the leading semicircle, and computes VoluMill/iMachining-style
//! adaptive feedrate factors (`adaptive_feed_factors`) to maintain constant tool load and chip thickness.

use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI};

const ANGULAR_BINS: usize = 180;
const DEFAULT_MAX_GRID_DIM: usize = 1024;

/// Configuration for 2D HSM engagement analysis and adaptive feedrate modulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HsmEngagementConfig {
    /// Milling cutter radius in mm (`> 0`).
    pub tool_radius: f64,
    /// Optional rectangular initial stock `[x_min, x_max, y_min, y_max]` in mm.
    /// If `None`, automatically inferred from path bounds padded by `2 * tool_radius + 2.0`.
    pub stock_bounds: Option<[f64; 4]>,
    /// Target constant engagement angle in degrees (typically 30..60 deg, default 45.0).
    pub target_engagement_deg: f64,
    /// Nominal 2D SDF grid cell size in mm (auto-coarsened if exceeding `max_grid_dim`).
    pub cell_size_mm: f64,
    /// Minimum allowed adaptive feed multiplier under heavy engagement / corners (`> 0, <= 1.0`).
    pub min_feed_factor: f64,
    /// Maximum allowed adaptive feed multiplier for radial chip-thinning compensation (`>= 1.0`).
    pub max_feed_factor: f64,
    /// Feed multiplier applied to air-cut segments (`engagement <= 0.5 deg`).
    pub air_cut_feed_factor: f64,
    /// Hard cap per grid axis to prevent excessive memory allocation on huge coordinates.
    pub max_grid_dim: usize,
}

impl Default for HsmEngagementConfig {
    fn default() -> Self {
        Self {
            tool_radius: 5.0,
            stock_bounds: None,
            target_engagement_deg: 45.0,
            cell_size_mm: 0.25,
            min_feed_factor: 0.25,
            max_feed_factor: 1.5,
            air_cut_feed_factor: 1.8,
            max_grid_dim: DEFAULT_MAX_GRID_DIM,
        }
    }
}

impl HsmEngagementConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.tool_radius.is_finite() || self.tool_radius <= 0.0 {
            return Err(format!(
                "Invalid tool_radius: {} (must be finite and > 0)",
                self.tool_radius
            ));
        }
        if !self.target_engagement_deg.is_finite()
            || self.target_engagement_deg <= 0.0
            || self.target_engagement_deg > 180.0
        {
            return Err(format!(
                "Invalid target_engagement_deg: {} (must be in (0, 180])",
                self.target_engagement_deg
            ));
        }
        if !self.cell_size_mm.is_finite() || self.cell_size_mm <= 0.0 {
            return Err(format!(
                "Invalid cell_size_mm: {} (must be finite and > 0)",
                self.cell_size_mm
            ));
        }
        if !self.min_feed_factor.is_finite()
            || self.min_feed_factor <= 0.0
            || self.min_feed_factor > 1.0
        {
            return Err(format!(
                "Invalid min_feed_factor: {} (must be in (0, 1])",
                self.min_feed_factor
            ));
        }
        if !self.max_feed_factor.is_finite() || self.max_feed_factor < 1.0 {
            return Err(format!(
                "Invalid max_feed_factor: {} (must be finite and >= 1.0)",
                self.max_feed_factor
            ));
        }
        if !self.air_cut_feed_factor.is_finite() || self.air_cut_feed_factor < 1.0 {
            return Err(format!(
                "Invalid air_cut_feed_factor: {} (must be finite and >= 1.0)",
                self.air_cut_feed_factor
            ));
        }
        if let Some([x0, x1, y0, y1]) = self.stock_bounds {
            if !x0.is_finite()
                || !x1.is_finite()
                || !y0.is_finite()
                || !y1.is_finite()
                || x1 <= x0
                || y1 <= y0
            {
                return Err(format!(
                    "Invalid stock_bounds: [{x0}, {x1}, {y0}, {y1}] (require finite x_min < x_max and y_min < y_max)"
                ));
            }
        }
        Ok(())
    }
}

/// Output profile of per-segment engagement angles and adaptive feed modulation factors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HsmEngagementProfile {
    /// Peak cutting arc engagement angle (degrees, `0..=180`) reached along each segment.
    pub engagement_angles_deg: Vec<f64>,
    /// Mean cutting arc engagement angle (degrees, `0..=180`) along each segment.
    pub avg_engagement_angles_deg: Vec<f64>,
    /// Constant-load / chip-thinning adaptive feedrate multiplier for each segment.
    pub adaptive_feed_factors: Vec<f64>,
    /// Global peak engagement angle across the entire path (degrees).
    pub max_engagement_deg: f64,
    /// Mean engagement angle across engaged cutting segments (degrees).
    pub mean_engagement_deg: f64,
    /// Number of air-cut segments (`peak_engagement_deg <= 0.5`).
    pub air_cut_segments: usize,
    /// Number of segments exceeding `target_engagement_deg + 2.0`.
    pub overload_segments: usize,
    pub grid_nx: usize,
    pub grid_ny: usize,
    pub cell_size_mm: f64,
}

/// Stateful 2D SDF Stock Engagement & Adaptive Feedrate Evaluator.
#[derive(Debug, Clone)]
pub struct RustHsmEngagement {
    grid_x0: f64,
    grid_y0: f64,
    nx: usize,
    ny: usize,
    cell: f64,
    inv_cell: f64,
    /// Signed distance field: `< 0` inside remaining material, `> 0` air / removed material.
    sdf: Vec<f32>,
    cos_tab: [f64; ANGULAR_BINS],
    sin_tab: [f64; ANGULAR_BINS],
}

impl RustHsmEngagement {
    /// Create a rectangular 2D solid stock SDF map covering `[x_min, x_max] x [y_min, y_max]`.
    pub fn new(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        cell_size_mm: f64,
        max_grid_dim: usize,
    ) -> Result<Self, String> {
        if !x_min.is_finite()
            || !x_max.is_finite()
            || !y_min.is_finite()
            || !y_max.is_finite()
            || x_max <= x_min
            || y_max <= y_min
        {
            return Err("Invalid stock bounds".to_string());
        }
        if !cell_size_mm.is_finite() || cell_size_mm <= 0.0 {
            return Err("Invalid cell_size_mm".to_string());
        }

        let max_dim = max_grid_dim.clamp(16, 4096);
        let pad = (cell_size_mm * 3.0).max(0.5);
        let gx0 = x_min - pad;
        let gx1 = x_max + pad;
        let gy0 = y_min - pad;
        let gy1 = y_max + pad;
        let span_x = gx1 - gx0;
        let span_y = gy1 - gy0;

        let min_cell_x = span_x / (max_dim.saturating_sub(1).max(1) as f64);
        let min_cell_y = span_y / (max_dim.saturating_sub(1).max(1) as f64);
        let cell = cell_size_mm.max(min_cell_x).max(min_cell_y);
        let inv_cell = 1.0 / cell;

        let nx = ((span_x * inv_cell).ceil() as usize + 1).clamp(4, max_dim);
        let ny = ((span_y * inv_cell).ceil() as usize + 1).clamp(4, max_dim);

        let mut sdf = vec![0.0_f32; nx * ny];
        for iy in 0..ny {
            let y = gy0 + (iy as f64) * cell;
            let dy_out = (y_min - y).max(y - y_max);
            let row_off = iy * nx;
            for ix in 0..nx {
                let x = gx0 + (ix as f64) * cell;
                let dx_out = (x_min - x).max(x - x_max);
                // Exact signed distance to axis-aligned box: negative inside, positive outside.
                let val = if dx_out > 0.0 && dy_out > 0.0 {
                    dx_out.hypot(dy_out)
                } else {
                    dx_out.max(dy_out)
                };
                sdf[row_off + ix] = val as f32;
            }
        }

        let mut cos_tab = [0.0_f64; ANGULAR_BINS];
        let mut sin_tab = [0.0_f64; ANGULAR_BINS];
        let step_rad = PI / (ANGULAR_BINS as f64);
        for i in 0..ANGULAR_BINS {
            let phi = -FRAC_PI_2 + (i as f64 + 0.5) * step_rad;
            cos_tab[i] = phi.cos();
            sin_tab[i] = phi.sin();
        }

        Ok(Self {
            grid_x0: gx0,
            grid_y0: gy0,
            nx,
            ny,
            cell,
            inv_cell,
            sdf,
            cos_tab,
            sin_tab,
        })
    }

    pub fn grid_dims(&self) -> (usize, usize, f64) {
        (self.nx, self.ny, self.cell)
    }

    /// Bilinearly sample remaining-stock SDF (`<= 0.0` means material present; `> 0.0` means air).
    #[inline]
    pub fn sample_sdf(&self, x: f64, y: f64) -> f64 {
        if !x.is_finite() || !y.is_finite() {
            return 1e6;
        }
        let fx = (x - self.grid_x0) * self.inv_cell;
        let fy = (y - self.grid_y0) * self.inv_cell;
        if fx < 0.0 || fy < 0.0 {
            return 1e6;
        }
        let ix = fx as usize;
        let iy = fy as usize;
        if ix + 1 >= self.nx || iy + 1 >= self.ny {
            return 1e6;
        }
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let row0 = iy * self.nx + ix;
        let row1 = row0 + self.nx;
        let v00 = self.sdf[row0] as f64;
        let v10 = self.sdf[row0 + 1] as f64;
        let v01 = self.sdf[row1] as f64;
        let v11 = self.sdf[row1 + 1] as f64;
        let v0 = v00 + (v10 - v00) * tx;
        let v1 = v01 + (v11 - v01) * tx;
        v0 + (v1 - v0) * ty
    }

    /// Subtract a circular cutter footprint centered at `(cx, cy)` with radius `radius` from stock.
    pub fn carve_disk(&mut self, cx: f64, cy: f64, radius: f64) {
        if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let r_pad = radius + 2.5 * self.cell;
        let r_pad2 = r_pad * r_pad;
        let Some((ix0, ix1, iy0, iy1)) = self.clamped_bbox(cx - r_pad, cx + r_pad, cy - r_pad, cy + r_pad)
        else {
            return;
        };
        for iy in iy0..=iy1 {
            let dy = (self.grid_y0 + iy as f64 * self.cell) - cy;
            let dy2 = dy * dy;
            let row_off = iy * self.nx;
            for ix in ix0..=ix1 {
                let dx = (self.grid_x0 + ix as f64 * self.cell) - cx;
                let d2 = dx * dx + dy2;
                if d2 <= r_pad2 {
                    let val = (radius - d2.sqrt()) as f32;
                    let slot = &mut self.sdf[row_off + ix];
                    if val > *slot {
                        *slot = val;
                    }
                }
            }
        }
    }

    /// Subtract a swept cutter capsule along `(x0, y0) -> (x1, y1)` with radius `radius` from stock.
    pub fn carve_capsule(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, radius: f64) {
        if !x0.is_finite()
            || !y0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
        {
            return;
        }
        let vx = x1 - x0;
        let vy = y1 - y0;
        let seg_l2 = vx * vx + vy * vy;
        if seg_l2 <= 1e-12 {
            self.carve_disk(x0, y0, radius);
            return;
        }
        let inv_l2 = 1.0 / seg_l2;
        let r_pad = radius + 2.5 * self.cell;
        let r_pad2 = r_pad * r_pad;
        let Some((ix0, ix1, iy0, iy1)) = self.clamped_bbox(
            x0.min(x1) - r_pad,
            x0.max(x1) + r_pad,
            y0.min(y1) - r_pad,
            y0.max(y1) + r_pad,
        ) else {
            return;
        };

        for iy in iy0..=iy1 {
            let py = self.grid_y0 + iy as f64 * self.cell;
            let uy = py - y0;
            let row_off = iy * self.nx;
            for ix in ix0..=ix1 {
                let px = self.grid_x0 + ix as f64 * self.cell;
                let ux = px - x0;
                let t = ((ux * vx + uy * vy) * inv_l2).clamp(0.0, 1.0);
                let dx = ux - t * vx;
                let dy = uy - t * vy;
                let d2 = dx * dx + dy * dy;
                if d2 <= r_pad2 {
                    let val = (radius - d2.sqrt()) as f32;
                    let slot = &mut self.sdf[row_off + ix];
                    if val > *slot {
                        *slot = val;
                    }
                }
            }
        }
    }

    #[inline]
    fn clamped_bbox(
        &self,
        x_lo: f64,
        x_hi: f64,
        y_lo: f64,
        y_hi: f64,
    ) -> Option<(usize, usize, usize, usize)> {
        let fx0 = ((x_lo - self.grid_x0) * self.inv_cell).floor();
        let fx1 = ((x_hi - self.grid_x0) * self.inv_cell).ceil();
        let fy0 = ((y_lo - self.grid_y0) * self.inv_cell).floor();
        let fy1 = ((y_hi - self.grid_y0) * self.inv_cell).ceil();
        if fx1 < 0.0 || fy1 < 0.0 || fx0 >= self.nx as f64 || fy0 >= self.ny as f64 {
            return None;
        }
        let ix0 = fx0.max(0.0) as usize;
        let ix1 = (fx1.min((self.nx - 1) as f64)) as usize;
        let iy0 = fy0.max(0.0) as usize;
        let iy1 = (fy1.min((self.ny - 1) as f64)) as usize;
        if ix0 <= ix1 && iy0 <= iy1 {
            Some((ix0, ix1, iy0, iy1))
        } else {
            None
        }
    }

    /// Measure cutting engagement arc (degrees) at cutter center `(px, py)` moving in unit direction `(tx, ty)`.
    #[inline]
    fn measure_arc_deg(&self, px: f64, py: f64, tx: f64, ty: f64, radius: f64) -> f64 {
        let nx = -ty;
        let ny = tx;
        // Compensate concave bilinear SDF underestimation `(h^2 / 4R)` on circular cut boundaries
        // so tangent re-passes up to a previously carved pocket wall cleanly read 0 deg.
        let tol_curv = (0.35 * self.cell * self.cell / radius.max(1e-3))
            .clamp(1e-3, (0.05 * radius).max(1e-3));
        let r_probe = (radius - 0.5 * tol_curv).max(radius * 0.99);
        let sdf_thresh = -tol_curv;
        let mut hit_bins = 0usize;
        for i in 0..ANGULAR_BINS {
            let ct = self.cos_tab[i];
            let st = self.sin_tab[i];
            let ux = ct * tx + st * nx;
            let uy = ct * ty + st * ny;
            let qx = px + r_probe * ux;
            let qy = py + r_probe * uy;
            if self.sample_sdf(qx, qy) < sdf_thresh {
                hit_bins += 1;
            }
        }
        (hit_bins as f64) * (180.0 / ANGULAR_BINS as f64)
    }

    /// Evaluate and carve a single linear segment `(x0, y0) -> (x1, y1)`, returning `(peak_deg, avg_deg)`.
    pub fn evaluate_and_carve_segment(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        tool_radius: f64,
    ) -> (f64, f64) {
        if !x0.is_finite()
            || !y0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
            || !tool_radius.is_finite()
            || tool_radius <= 0.0
        {
            return (0.0, 0.0);
        }

        let dx = x1 - x0;
        let dy = y1 - y0;
        let seg_len = dx.hypot(dy);
        if seg_len <= 1e-9 {
            return (0.0, 0.0);
        }
        let tx = dx / seg_len;
        let ty = dy / seg_len;

        // Choose substep length small enough to catch corner spikes while staying above grid curvature error.
        let step_len = (tool_radius * 0.25)
            .min((self.cell * 2.0).max(0.25))
            .max(self.cell * 1.25);
        let n_sub = ((seg_len / step_len).ceil() as usize).clamp(1, 2048);

        let mut peak_deg = 0.0_f64;
        let mut sum_deg = 0.0_f64;
        let mut px_prev = x0;
        let mut py_prev = y0;

        for k in 1..=n_sub {
            let frac = (k as f64) / (n_sub as f64);
            let px = x0 + frac * dx;
            let py = y0 + frac * dy;
            let deg = self.measure_arc_deg(px, py, tx, ty, tool_radius);
            if deg > peak_deg {
                peak_deg = deg;
            }
            sum_deg += deg;
            self.carve_capsule(px_prev, py_prev, px, py, tool_radius);
            px_prev = px;
            py_prev = py;
        }

        (peak_deg, sum_deg / (n_sub as f64))
    }

    /// Evaluate a full continuous 2D XY toolpath and compute adaptive feedrate modulation factors.
    pub fn evaluate_path(
        &mut self,
        points_xy: &[(f64, f64)],
        cfg: &HsmEngagementConfig,
    ) -> HsmEngagementProfile {
        let n_segs = points_xy.len().saturating_sub(1);
        if n_segs == 0 {
            return HsmEngagementProfile {
                engagement_angles_deg: Vec::new(),
                avg_engagement_angles_deg: Vec::new(),
                adaptive_feed_factors: Vec::new(),
                max_engagement_deg: 0.0,
                mean_engagement_deg: 0.0,
                air_cut_segments: 0,
                overload_segments: 0,
                grid_nx: self.nx,
                grid_ny: self.ny,
                cell_size_mm: self.cell,
            };
        }

        // Initial plunge footprint at path entry
        let (sx, sy) = points_xy[0];
        if sx.is_finite() && sy.is_finite() {
            self.carve_disk(sx, sy, cfg.tool_radius);
        }

        let mut peak_angles = Vec::with_capacity(n_segs);
        let mut avg_angles = Vec::with_capacity(n_segs);
        let mut feed_factors = Vec::with_capacity(n_segs);

        let mut global_max = 0.0_f64;
        let mut engaged_sum = 0.0_f64;
        let mut engaged_cnt = 0usize;
        let mut air_cut_segments = 0usize;
        let mut overload_segments = 0usize;

        for i in 0..n_segs {
            let (x0, y0) = points_xy[i];
            let (x1, y1) = points_xy[i + 1];
            let (peak_deg, avg_deg) = if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()
            {
                self.evaluate_and_carve_segment(x0, y0, x1, y1, cfg.tool_radius)
            } else {
                (0.0, 0.0)
            };

            let factor = compute_adaptive_feed_factor(
                peak_deg,
                cfg.target_engagement_deg,
                cfg.min_feed_factor,
                cfg.max_feed_factor,
                cfg.air_cut_feed_factor,
            );

            if peak_deg > global_max {
                global_max = peak_deg;
            }
            if peak_deg <= 0.5 {
                air_cut_segments += 1;
            } else {
                engaged_sum += peak_deg;
                engaged_cnt += 1;
            }
            if peak_deg > cfg.target_engagement_deg + 2.0 {
                overload_segments += 1;
            }

            peak_angles.push((peak_deg * 100.0).round() / 100.0);
            avg_angles.push((avg_deg * 100.0).round() / 100.0);
            feed_factors.push((factor * 10000.0).round() / 10000.0);
        }

        let mean_deg = if engaged_cnt > 0 {
            engaged_sum / (engaged_cnt as f64)
        } else {
            0.0
        };

        HsmEngagementProfile {
            engagement_angles_deg: peak_angles,
            avg_engagement_angles_deg: avg_angles,
            adaptive_feed_factors: feed_factors,
            max_engagement_deg: (global_max * 100.0).round() / 100.0,
            mean_engagement_deg: (mean_deg * 100.0).round() / 100.0,
            air_cut_segments,
            overload_segments,
            grid_nx: self.nx,
            grid_ny: self.ny,
            cell_size_mm: self.cell,
        }
    }
}

/// Compute constant-load / chip-thinning adaptive feed multiplier for a measured engagement angle.
///
/// - Air cut (`engagement_deg <= 0.5`): `air_cut_feed_factor`
/// - Overload (`engagement_deg > target_deg`): constant-radial-load derating `(ae_target / ae_actual)^0.85`
///   where `ae_norm(theta) = 1 - cos(theta)`, clamped to `[min_feed_factor, 1.0]`
/// - Light cut (`0.5 < engagement_deg <= target_deg`): radial chip-thinning boost
///   `sin(min(target, 90 deg)) / sin(min(actual, 90 deg))`, clamped to `[1.0, max_feed_factor]`
#[inline]
pub fn compute_adaptive_feed_factor(
    engagement_deg: f64,
    target_engagement_deg: f64,
    min_feed_factor: f64,
    max_feed_factor: f64,
    air_cut_feed_factor: f64,
) -> f64 {
    if !engagement_deg.is_finite() || !target_engagement_deg.is_finite() {
        return 1.0;
    }
    let eng = engagement_deg.clamp(0.0, 180.0);
    let tgt = target_engagement_deg.clamp(1.0, 180.0);
    if eng <= 0.5 {
        return air_cut_feed_factor.max(1.0);
    }
    let eng_rad = eng.to_radians();
    let tgt_rad = tgt.to_radians();
    if eng > tgt {
        let ae_tgt = (1.0 - tgt_rad.cos()).max(1e-6);
        let ae_act = (1.0 - eng_rad.cos()).max(ae_tgt);
        (ae_tgt / ae_act).powf(0.85).clamp(min_feed_factor, 1.0)
    } else {
        let sin_tgt = tgt_rad.min(FRAC_PI_2).sin();
        let sin_act = eng_rad.min(FRAC_PI_2).sin().max(0.12);
        (sin_tgt / sin_act).clamp(1.0, max_feed_factor)
    }
}

/// One-shot 2D HSM engagement & adaptive feedrate profile computation.
pub fn compute_hsm_engagement_profile(
    points_xy: &[(f64, f64)],
    cfg: &HsmEngagementConfig,
) -> Result<HsmEngagementProfile, String> {
    cfg.validate()?;
    // NEW-P1-05: Strictly reject any NaN/Inf coordinate instead of silently treating it as air cut
    for (i, &(x, y)) in points_xy.iter().enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "Non-finite XY coordinate at index {i}: ({x}, {y}) (NaN/Inf rejected)"
            ));
        }
    }
    if points_xy.len() < 2 {
        return Ok(HsmEngagementProfile {
            engagement_angles_deg: Vec::new(),
            avg_engagement_angles_deg: Vec::new(),
            adaptive_feed_factors: Vec::new(),
            max_engagement_deg: 0.0,
            mean_engagement_deg: 0.0,
            air_cut_segments: 0,
            overload_segments: 0,
            grid_nx: 0,
            grid_ny: 0,
            cell_size_mm: cfg.cell_size_mm,
        });
    }

    let [x_min, x_max, y_min, y_max] = match cfg.stock_bounds {
        Some(b) => b,
        None => {
            let mut bx0 = f64::INFINITY;
            let mut bx1 = f64::NEG_INFINITY;
            let mut by0 = f64::INFINITY;
            let mut by1 = f64::NEG_INFINITY;
            for &(x, y) in points_xy {
                if x.is_finite() && y.is_finite() {
                    bx0 = bx0.min(x);
                    bx1 = bx1.max(x);
                    by0 = by0.min(y);
                    by1 = by1.max(y);
                }
            }
            if !bx0.is_finite() {
                return Ok(HsmEngagementProfile {
                    engagement_angles_deg: vec![0.0; points_xy.len() - 1],
                    avg_engagement_angles_deg: vec![0.0; points_xy.len() - 1],
                    adaptive_feed_factors: vec![cfg.air_cut_feed_factor; points_xy.len() - 1],
                    max_engagement_deg: 0.0,
                    mean_engagement_deg: 0.0,
                    air_cut_segments: points_xy.len() - 1,
                    overload_segments: 0,
                    grid_nx: 0,
                    grid_ny: 0,
                    cell_size_mm: cfg.cell_size_mm,
                });
            }
            let pad = cfg.tool_radius * 2.0 + 2.0;
            [bx0 - pad, bx1 + pad, by0 - pad, by1 + pad]
        }
    };

    let mut eng = RustHsmEngagement::new(x_min, x_max, y_min, y_max, cfg.cell_size_mm, cfg.max_grid_dim)?;
    Ok(eng.evaluate_path(points_xy, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_full_slot_180_deg_and_half_slot_90_deg_engagement() {
        // 1. Full slot straight through solid stock -> 180 deg engagement
        let cfg = HsmEngagementConfig {
            tool_radius: 5.0,
            stock_bounds: Some([0.0, 80.0, 0.0, 60.0]),
            target_engagement_deg: 45.0,
            cell_size_mm: 0.25,
            ..Default::default()
        };
        let slot_path = vec![(10.0, 30.0), (40.0, 30.0), (70.0, 30.0)];
        let prof_slot = compute_hsm_engagement_profile(&slot_path, &cfg).unwrap();
        assert_eq!(prof_slot.engagement_angles_deg.len(), 2);
        assert!(
            (prof_slot.engagement_angles_deg[0] - 180.0).abs() <= 2.5,
            "Expected ~180 deg full slot, got {:?}",
            prof_slot.engagement_angles_deg
        );
        assert!(
            prof_slot.adaptive_feed_factors[0] <= 0.30,
            "Expected heavy feed derating in 180 deg slot, got {:?}",
            prof_slot.adaptive_feed_factors
        );

        // 2. Half-width side milling along stock edge y=0 -> 90 deg engagement
        let edge_path = vec![(10.0, 0.0), (60.0, 0.0)];
        let prof_half = compute_hsm_engagement_profile(&edge_path, &cfg).unwrap();
        assert!(
            (prof_half.engagement_angles_deg[0] - 90.0).abs() <= 2.5,
            "Expected ~90 deg half-slot engagement, got {:?}",
            prof_half.engagement_angles_deg
        );
        assert!(
            prof_half.adaptive_feed_factors[0] > prof_slot.adaptive_feed_factors[0]
                && prof_half.adaptive_feed_factors[0] < 0.6,
            "Expected intermediate derating at 90 deg: {:?}",
            prof_half.adaptive_feed_factors
        );
    }

    #[test]
    fn test_corner_spike_and_air_cut_repass() {
        let cfg = HsmEngagementConfig {
            tool_radius: 5.0,
            stock_bounds: Some([0.0, 60.0, 0.0, 60.0]),
            target_engagement_deg: 45.0,
            cell_size_mm: 0.25,
            ..Default::default()
        };
        let mut eng = RustHsmEngagement::new(0.0, 60.0, 0.0, 60.0, 0.25, 1024).unwrap();
        // Pre-clear a wide pocket cavity x in [0, 35], y in [0, 30] leaving a 90-deg internal wall at x=35 & y=30
        eng.carve_capsule(5.0, 25.0, 30.0, 25.0, 5.0);

        // Pass along y=26.25 (ae = 1.25 mm = 0.25*R => theoretical 41.41 deg) toward perpendicular wall at x=35
        let (mid_peak, _) = eng.evaluate_and_carve_segment(10.0, 26.25, 25.0, 26.25, 5.0);
        let (corner_peak, _) = eng.evaluate_and_carve_segment(25.0, 26.25, 36.0, 26.25, 5.0);
        assert!(
            (mid_peak - 41.41).abs() <= 4.0,
            "Expected ~41.4 deg steady side cut, got {mid_peak}"
        );
        assert!(
            corner_peak > mid_peak + 45.0,
            "Expected sharp corner engagement spike (>85 deg), got mid={mid_peak}, corner={corner_peak}"
        );

        // Re-pass through already cleared space -> 0 deg air cut
        let (air_peak, _) = eng.evaluate_and_carve_segment(10.0, 25.0, 25.0, 25.0, 5.0);
        assert!(air_peak <= 0.5, "Expected 0 deg air cut, got {air_peak}");

        let f_mid = compute_adaptive_feed_factor(mid_peak, cfg.target_engagement_deg, 0.25, 1.5, 1.8);
        let f_corner = compute_adaptive_feed_factor(corner_peak, cfg.target_engagement_deg, 0.25, 1.5, 1.8);
        let f_air = compute_adaptive_feed_factor(air_peak, cfg.target_engagement_deg, 0.25, 1.5, 1.8);
        assert!(f_corner < f_mid && f_mid < f_air);
    }

    #[test]
    fn test_negative_and_out_of_bounds_safety() {
        let mut bad = HsmEngagementConfig {
            tool_radius: -1.0,
            ..Default::default()
        };
        assert!(compute_hsm_engagement_profile(&[(0.0, 0.0), (10.0, 0.0)], &bad).is_err());

        bad.tool_radius = 5.0;
        bad.target_engagement_deg = 0.0;
        assert!(compute_hsm_engagement_profile(&[(0.0, 0.0), (10.0, 0.0)], &bad).is_err());

        let ok_cfg = HsmEngagementConfig {
            tool_radius: 4.0,
            stock_bounds: Some([0.0, 20.0, 0.0, 20.0]),
            ..Default::default()
        };
        // Empty / 1-point / finite out-of-bounds path -> zero panics; NaN/Inf -> Err (NEW-P1-05)
        assert!(compute_hsm_engagement_profile(&[], &ok_cfg).unwrap().engagement_angles_deg.is_empty());
        assert!(compute_hsm_engagement_profile(&[(5.0, 5.0)], &ok_cfg).unwrap().engagement_angles_deg.is_empty());
        let oob = compute_hsm_engagement_profile(
            &[(-500.0, -500.0), (-400.0, -500.0), (500.0, 500.0)],
            &ok_cfg,
        )
        .unwrap();
        assert_eq!(oob.engagement_angles_deg.len(), 2);
        assert!(oob.engagement_angles_deg.iter().all(|&v| v == 0.0));
        assert!(compute_hsm_engagement_profile(
            &[(0.0, 0.0), (f64::NAN, 10.0), (20.0, 0.0)],
            &ok_cfg,
        )
        .is_err());
        assert!(compute_hsm_engagement_profile(
            &[(0.0, 0.0), (f64::INFINITY, 10.0)],
            &ok_cfg,
        )
        .is_err());
    }
}
