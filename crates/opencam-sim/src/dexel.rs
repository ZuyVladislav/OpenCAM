//! High-speed Dexel & Polar-Grid 3D CNC material removal and collision detection engine.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionEvent {
    pub severity: String,
    pub code: String,
    pub operation_id: String,
    pub block_index: usize,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshData {
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
}

/// Polar-radial Dexel workpiece model for CNC Turning and Mill-Turn (C-axis) simulation.
/// Stores outer radius R_outer(iz, itheta) and inner bore radius R_inner(iz).
#[derive(Debug, Clone)]
pub struct LatheDexelStock {
    pub z_min: f64,
    pub z_max: f64,
    pub n_z: usize,
    pub n_theta: usize,
    pub initial_volume_mm3: f64,
    pub removed_volume_mm3: f64,
    pub outer_r: Vec<f64>,
    pub inner_r: Vec<f64>,
    pub collisions: Vec<CollisionEvent>,
}

impl LatheDexelStock {
    pub fn new(
        z_min: f64,
        z_max: f64,
        stock_radius: f64,
        inner_radius: f64,
        is_hex_bar: bool,
        n_z: usize,
        n_theta: usize,
    ) -> Self {
        Self::new_with_phase(
            z_min,
            z_max,
            stock_radius,
            inner_radius,
            is_hex_bar,
            n_z,
            n_theta,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_phase(
        z_min: f64,
        z_max: f64,
        stock_radius: f64,
        inner_radius: f64,
        is_hex_bar: bool,
        n_z: usize,
        n_theta: usize,
        hex_phase_deg: f64,
    ) -> Self {
        let nz = n_z.max(20);
        let nt = n_theta.max(18);
        let mut outer_r = vec![stock_radius; nz * nt];
        if is_hex_bar {
            let apothem = stock_radius;
            let phase_rad = hex_phase_deg.to_radians();
            for it in 0..nt {
                let theta = 2.0 * PI * (it as f64) / (nt as f64);
                let sector = (theta - phase_rad).rem_euclid(PI / 3.0) - (PI / 6.0);
                let r_hex = apothem / sector.cos().max(0.5);
                for iz in 0..nz {
                    outer_r[iz * nt + it] = r_hex;
                }
            }
        }
        let inner_r = vec![inner_radius.max(0.0); nz];
        let mut s = Self {
            z_min,
            z_max,
            n_z: nz,
            n_theta: nt,
            initial_volume_mm3: 0.0,
            removed_volume_mm3: 0.0,
            outer_r,
            inner_r,
            collisions: Vec::new(),
        };
        s.initial_volume_mm3 = s.current_volume_mm3();
        s
    }

    #[inline]
    fn dz(&self) -> f64 {
        (self.z_max - self.z_min) / ((self.n_z - 1) as f64)
    }

    #[inline]
    fn z_to_idx(&self, z: f64) -> Option<usize> {
        if z < self.z_min - 1e-6 || z > self.z_max + 1e-6 {
            return None;
        }
        let frac = ((z - self.z_min) / (self.z_max - self.z_min)).clamp(0.0, 1.0);
        Some((frac * ((self.n_z - 1) as f64)).round() as usize)
    }

    pub fn current_volume_mm3(&self) -> f64 {
        let dz = self.dz();
        let dtheta = 2.0 * PI / (self.n_theta as f64);
        let mut vol = 0.0;
        for iz in 0..self.n_z {
            let ri2 = self.inner_r[iz] * self.inner_r[iz];
            let base = iz * self.n_theta;
            for it in 0..self.n_theta {
                let ro = self.outer_r[base + it];
                let ro2 = ro * ro;
                if ro2 > ri2 {
                    vol += 0.5 * (ro2 - ri2) * dtheta * dz;
                }
            }
        }
        vol
    }

    /// Apply a turning (or facing/grooving/threading/boring) linear segment in (r, z).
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
        // Skip purely axial retract off the centerline after facing (e.g. X<=0 retreating toward +Z)
        // so the machined front face ring at z0 is never collapsed to zero radius.
        if !is_rapid && !is_internal && r0 <= 1e-4 && r1 <= 1e-4 && z1 > z0 + 1e-4 {
            return;
        }
        let dist = ((r1 - r0).powi(2) + (z1 - z0).powi(2)).sqrt();
        let steps = ((dist / 0.15).ceil() as usize).clamp(1, 4000);
        let dz = self.dz();
        let dtheta = 2.0 * PI / (self.n_theta as f64);
        let mut rapid_reported = false;
        let mut chuck_reported = false;

        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            let r = (r0 + t * (r1 - r0)).max(0.0);
            let z = z0 + t * (z1 - z0);

            if z < chuck_z_limit - 0.1 && !chuck_reported {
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
                chuck_reported = true;
            }

            if let Some(iz) = self.z_to_idx(z) {
                let base = iz * self.n_theta;
                let max_ro = self.outer_r[base..base + self.n_theta]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                let ri = self.inner_r[iz];

                if is_rapid {
                    // Strict rapid-in-stock check without blind deadzone (only 0.02 mm float epsilon)
                    if r < max_ro - 0.02 && r > ri + 0.02 && !rapid_reported {
                        self.collisions.push(CollisionEvent {
                            severity: "error".into(),
                            code: "RAPID_IN_STOCK".into(),
                            operation_id: op_id.into(),
                            block_index,
                            x: r * 2.0,
                            y: 0.0,
                            z,
                            message: format!(
                                "Rapid G00 move inside stock at X(diam)={:.2}, Z={:.2} (stock D={:.2})",
                                r * 2.0,
                                z,
                                max_ro * 2.0
                            ),
                        });
                        rapid_reported = true;
                    }
                    continue;
                }

                // Turning tip geometry: programmed (r, z) is the theoretical corner tangent to +Z and +X.
                // Never gouge behind the tip into z_slice < z; apply circular nose-radius arc only on z_slice >= z.
                if !is_internal {
                    let re = nose_radius.max(0.0);
                    let is_facing_cut = (z1 - z0).abs() < 0.05 && (r1 - r0).abs() > 0.05;
                    if is_facing_cut {
                        // Facing sweeps radially at z_cut and clears all front allowance z_slice > z_cut
                        // without wiping the machined face slice itself (z_slice <= z_cut).
                        let z_cut_lo = z + 1e-3;
                        for jzu in iz..self.n_z {
                            let z_slice = self.z_min + (jzu as f64) * dz;
                            if z_slice < z_cut_lo {
                                continue;
                            }
                            let b = jzu * self.n_theta;
                            for it in 0..self.n_theta {
                                let old_r = self.outer_r[b + it];
                                if r < old_r {
                                    let new_r = r.max(self.inner_r[jzu]);
                                    self.removed_volume_mm3 +=
                                        0.5 * (old_r * old_r - new_r * new_r) * dtheta * dz;
                                    self.outer_r[b + it] = new_r;
                                }
                            }
                        }
                        continue;
                    }
                    let z_cut_lo = z - 0.5 * dz;
                    let z_cut_hi = z + re.max(0.5 * dz);
                    let span_hi = ((z_cut_hi - z) / dz).ceil() as isize;
                    let iz_i = iz as isize;
                    for d_iz in 0..=span_hi {
                        let jz = iz_i + d_iz;
                        if jz < 0 || jz >= self.n_z as isize {
                            continue;
                        }
                        let jzu = jz as usize;
                        let z_slice = self.z_min + (jzu as f64) * dz;
                        if z_slice < z_cut_lo || z_slice > z_cut_hi {
                            continue;
                        }
                        let r_eff = if re <= 1e-4 || d_iz == 0 {
                            r
                        } else {
                            // Arc center at (r + re, z + re): lower tangent curve along [z, z + re]
                            let dz_from_center = (z + re) - z_slice;
                            let under = (re * re - dz_from_center * dz_from_center).max(0.0);
                            (r + re - under.sqrt()).max(r)
                        };
                        let b = jzu * self.n_theta;
                        for it in 0..self.n_theta {
                            let old_r = self.outer_r[b + it];
                            if r_eff < old_r {
                                let new_r = r_eff.max(self.inner_r[jzu]);
                                self.removed_volume_mm3 +=
                                    0.5 * (old_r * old_r - new_r * new_r) * dtheta * dz;
                                self.outer_r[b + it] = new_r;
                            }
                        }
                    }
                } else if r > ri {
                    let new_ri = r.min(max_ro);
                    self.removed_volume_mm3 += PI * (new_ri * new_ri - ri * ri) * dz;
                    self.inner_r[iz] = new_ri;
                }
            }
        }
    }

    /// Apply axial drilling from z_start down to z_bottom with point cone angle.
    pub fn apply_drill(
        &mut self,
        z_start: f64,
        z_bottom: f64,
        drill_radius: f64,
        tip_angle_deg: f64,
    ) {
        let half_rad = (tip_angle_deg * 0.5).to_radians();
        let tip_h = drill_radius / half_rad.tan().max(0.05);
        let dz = self.dz();
        let z_hi = z_start.max(z_bottom);
        let z_lo = z_start.min(z_bottom);

        for iz in 0..self.n_z {
            let z = self.z_min + (iz as f64) * dz;
            if z > z_hi || z < z_lo {
                continue;
            }
            let dist_from_tip = z - z_lo;
            let r_cut = if dist_from_tip < tip_h {
                drill_radius * (dist_from_tip / tip_h).clamp(0.0, 1.0)
            } else {
                drill_radius
            };
            let old_ri = self.inner_r[iz];
            if r_cut > old_ri {
                let base = iz * self.n_theta;
                let max_ro = self.outer_r[base..base + self.n_theta]
                    .iter()
                    .copied()
                    .fold(0.0_f64, f64::max);
                let new_ri = r_cut.min(max_ro);
                if new_ri > old_ri {
                    self.removed_volume_mm3 += PI * (new_ri * new_ri - old_ri * old_ri) * dz;
                    self.inner_r[iz] = new_ri;
                }
            }
        }
    }

    /// Apply a Mill-Turn C-axis face/polar milling segment in Cartesian (x, y, z).
    /// Carves real hexagonal flats and face engravings into the polar Dexel grid!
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
        let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2) + (z1 - z0).powi(2)).sqrt();
        let steps = ((dist / 0.25).ceil() as usize).clamp(1, 2000);
        let dz = self.dz();
        let dtheta = 2.0 * PI / (self.n_theta as f64);
        let tr2 = tool_radius * tool_radius;

        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            let cx = x0 + t * (x1 - x0);
            let cy = y0 + t * (y1 - y0);
            let cz = z0 + t * (z1 - z0);

            if cz < chuck_z_limit - 0.1 {
                self.collisions.push(CollisionEvent {
                    severity: "error".into(),
                    code: "CHUCK_COLLISION".into(),
                    operation_id: op_id.into(),
                    block_index,
                    x: cx,
                    y: cy,
                    z: cz,
                    message: format!("Live mill Z={cz:.2} exceeded chuck limit {chuck_z_limit:.2}"),
                });
                break;
            }
            if is_rapid || cz > self.z_max {
                continue;
            }

            // Tool cuts axially from cz upward (flutes extend toward +Z)
            let iz_start = self.z_to_idx(cz).unwrap_or(0);
            let c2 = cx * cx + cy * cy;

            for it in 0..self.n_theta {
                let theta = 2.0 * PI * (it as f64) / (self.n_theta as f64);
                let ux = theta.cos();
                let uy = theta.sin();
                // Ray P(r) = (r*ux, r*uy), intersection with circle (cx, cy, tool_radius):
                // r^2 - 2*proj*r + (c2 - tr2) = 0
                let proj = cx * ux + cy * uy;
                let disc = proj * proj - (c2 - tr2);
                if disc <= 0.0 {
                    continue;
                }
                let root = disc.sqrt();
                let r_near = (proj - root).max(0.0);
                let r_far = proj + root;
                if r_far <= 0.0 {
                    continue;
                }
                // If tool touches outer rim of this sector, trim outer_r down to r_near
                for iz in iz_start..self.n_z {
                    let idx = iz * self.n_theta + it;
                    let old_r = self.outer_r[idx];
                    if r_near < old_r && r_far >= old_r - tool_radius * 2.0 {
                        let new_r = r_near.max(self.inner_r[iz]);
                        if new_r < old_r {
                            self.removed_volume_mm3 +=
                                0.5 * (old_r * old_r - new_r * new_r) * dtheta * dz;
                            self.outer_r[idx] = new_r;
                        }
                    }
                }
            }
        }
    }

    /// Flip the polar Dexel workpiece 180 degrees around the Y-axis for Setup 2 IPW carry-over.
    /// Maps Setup 1 coordinates `(x, y, z)` to Setup 2 `(−x, y, −part_z_length − z)`, preserving
    /// already machined OD shoulders, grooves, threads, hex flats, and axial bores/through-holes.
    pub fn flip_for_setup2(&mut self, part_z_length: f64) {
        let nz = self.n_z;
        let nt = self.n_theta;
        let dz = self.dz();
        let old_outer = self.outer_r.clone();
        let old_inner = self.inner_r.clone();
        let mut new_outer = vec![0.0_f64; nz * nt];
        let mut new_inner = vec![0.0_f64; nz];

        for iz in 0..nz {
            let z_new = self.z_min + (iz as f64) * dz;
            let z_old = (-part_z_length - z_new).clamp(self.z_min, self.z_max);
            let fz = ((z_old - self.z_min) / dz).clamp(0.0, (nz - 1) as f64);
            let iz0 = fz.floor() as usize;
            let iz1 = (iz0 + 1).min(nz - 1);
            let tz = fz - iz0 as f64;

            new_inner[iz] = old_inner[iz0] * (1.0 - tz) + old_inner[iz1] * tz;

            for it in 0..nt {
                let theta_new = 2.0 * PI * (it as f64) / (nt as f64);
                let theta_old = (PI - theta_new).rem_euclid(2.0 * PI);
                let ft = theta_old * (nt as f64) / (2.0 * PI);
                let it0 = (ft.floor() as usize) % nt;
                let it1 = (it0 + 1) % nt;
                let tt = ft - ft.floor();

                let r00 = old_outer[iz0 * nt + it0];
                let r01 = old_outer[iz0 * nt + it1];
                let r10 = old_outer[iz1 * nt + it0];
                let r11 = old_outer[iz1 * nt + it1];
                let r0 = r00 * (1.0 - tt) + r01 * tt;
                let r1 = r10 * (1.0 - tt) + r11 * tt;
                new_outer[iz * nt + it] = r0 * (1.0 - tz) + r1 * tz;
            }
        }

        self.outer_r = new_outer;
        self.inner_r = new_inner;
        self.collisions.clear();
    }

    /// Check 3D tool-holder clearance against unmachined stock shoulders and chuck jaws.
    #[allow(clippy::too_many_arguments)]
    pub fn check_holder_clearance(
        &mut self,
        tip_r: f64,
        tip_z: f64,
        holder_width: f64,
        holder_setback_r: f64,
        chuck_z_face: f64,
        jaw_outer_r: f64,
        op_id: &str,
        block_index: usize,
    ) {
        // Holder body occupies radial zone [tip_r + holder_setback_r .. +inf] and axial zone [tip_z - holder_width .. tip_z]
        let holder_r_min = tip_r + holder_setback_r;
        let holder_z_back = tip_z - holder_width;
        if holder_z_back < chuck_z_face && holder_r_min < jaw_outer_r {
            self.collisions.push(CollisionEvent {
                severity: "error".into(),
                code: "HOLDER_COLLISION".into(),
                operation_id: op_id.into(),
                block_index,
                x: tip_r * 2.0,
                y: 0.0,
                z: tip_z,
                message: format!(
                    "Tool holder back Z={holder_z_back:.2} hits chuck jaw face {chuck_z_face:.2} at R={holder_r_min:.2}"
                ),
            });
        }
    }

    /// Compare machined Dexel outer envelope against target CAD profile [(z, target_r)] to detect gouges.
    pub fn check_part_gouge(&mut self, target_profile: &[(f64, f64)], tol_mm: f64) -> f64 {
        if target_profile.len() < 2 {
            return 0.0;
        }
        let mut pts = target_profile.to_vec();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let dz = self.dz();
        let mut max_gouge = 0.0_f64;

        for iz in 0..self.n_z {
            let z = self.z_min + (iz as f64) * dz;
            if z < pts[0].0 + 0.3 || z > pts[pts.len() - 1].0 - 0.3 {
                continue;
            }
            // Linear interpolation of target radius at Z
            let mut target_r = pts[0].1;
            for w in pts.windows(2) {
                if w[0].0 <= z && z <= w[1].0 {
                    let span = (w[1].0 - w[0].0).abs();
                    target_r = if span < 1e-6 {
                        w[0].1.min(w[1].1)
                    } else {
                        let t = (z - w[0].0) / (w[1].0 - w[0].0);
                        w[0].1 + t * (w[1].1 - w[0].1)
                    };
                    break;
                }
            }
            let base = iz * self.n_theta;
            let min_machined_r = self.outer_r[base..base + self.n_theta]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let gouge = target_r - min_machined_r;
            if gouge > tol_mm {
                if gouge > max_gouge {
                    max_gouge = gouge;
                }
                if self.collisions.iter().filter(|c| c.code == "PART_GOUGE").count() < 5 {
                    self.collisions.push(CollisionEvent {
                        severity: "warning".into(),
                        code: "PART_GOUGE".into(),
                        operation_id: "gouge_audit".into(),
                        block_index: iz,
                        x: min_machined_r * 2.0,
                        y: 0.0,
                        z,
                        message: format!(
                            "Part gouge {gouge:.3} mm at Z={z:.2} (target R={target_r:.2}, machined R={min_machined_r:.2})"
                        ),
                    });
                }
            }
        }
        max_gouge
    }

    /// Return simplified 2D profile [(z, max_outer_r, inner_r)] for fast UI charts/snapshots.
    pub fn radial_profile(&self) -> Vec<(f64, f64, f64)> {
        let dz = self.dz();
        let mut out = Vec::with_capacity(self.n_z);
        for iz in 0..self.n_z {
            let z = self.z_min + (iz as f64) * dz;
            let base = iz * self.n_theta;
            let max_ro = self.outer_r[base..base + self.n_theta]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            out.push((z, max_ro, self.inner_r[iz]));
        }
        out
    }

    /// Generate a watertight 3D triangle mesh (flat vertices + indices) for Three.js WebGL rendering.
    pub fn to_mesh_arrays(&self) -> MeshData {
        let dz = self.dz();
        let nz = self.n_z;
        let nt = self.n_theta;

        let mut vertices: Vec<f32> = Vec::with_capacity((nz * nt * 2) * 3);
        let mut indices: Vec<u32> = Vec::with_capacity((nz * nt * 6) * 2);

        // 1. Outer surface vertices: ring iz in 0..nz, angle it in 0..nt
        for iz in 0..nz {
            let z = (self.z_min + (iz as f64) * dz) as f32;
            let base = iz * nt;
            for it in 0..nt {
                let theta = 2.0 * PI * (it as f64) / (nt as f64);
                let r = self.outer_r[base + it] as f32;
                vertices.push(r * (theta.cos() as f32));
                vertices.push(r * (theta.sin() as f32));
                vertices.push(z);
            }
        }

        // Outer quads
        for iz in 0..(nz - 1) {
            for it in 0..nt {
                let it_next = (it + 1) % nt;
                let a = (iz * nt + it) as u32;
                let b = (iz * nt + it_next) as u32;
                let c = ((iz + 1) * nt + it_next) as u32;
                let d = ((iz + 1) * nt + it) as u32;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }

        // 2. Inner bore surface vertices
        let inner_base_v = (nz * nt) as u32;
        for iz in 0..nz {
            let z = (self.z_min + (iz as f64) * dz) as f32;
            let r = self.inner_r[iz] as f32;
            for it in 0..nt {
                let theta = 2.0 * PI * (it as f64) / (nt as f64);
                vertices.push(r * (theta.cos() as f32));
                vertices.push(r * (theta.sin() as f32));
                vertices.push(z);
            }
        }

        // Inner quads (inward facing normals), skipping collapsed zero-radius tubes
        for iz in 0..(nz - 1) {
            if self.inner_r[iz] <= 1e-6 && self.inner_r[iz + 1] <= 1e-6 {
                continue;
            }
            for it in 0..nt {
                let it_next = (it + 1) % nt;
                let a = inner_base_v + (iz * nt + it) as u32;
                let b = inner_base_v + (iz * nt + it_next) as u32;
                let c = inner_base_v + ((iz + 1) * nt + it_next) as u32;
                let d = inner_base_v + ((iz + 1) * nt + it) as u32;
                if self.inner_r[iz] > 1e-6 {
                    indices.extend_from_slice(&[a, c, b]);
                }
                if self.inner_r[iz + 1] > 1e-6 {
                    indices.extend_from_slice(&[a, d, c]);
                }
            }
        }

        // 3. End caps at iz = 0 (back face) and iz = nz - 1 (front face)
        let back_open = self.inner_r[0] > 1e-6;
        let front_open = self.inner_r[nz - 1] > 1e-6;
        for it in 0..nt {
            let it_next = (it + 1) % nt;
            // Back cap (iz = 0)
            let o0 = it as u32;
            let o1 = it_next as u32;
            let i0 = inner_base_v + it as u32;
            let i1 = inner_base_v + it_next as u32;
            if back_open {
                indices.extend_from_slice(&[o0, i0, i1, o0, i1, o1]);
            } else {
                indices.extend_from_slice(&[o0, i1, o1]);
            }

            // Front cap (iz = nz - 1)
            let last = ((nz - 1) * nt) as u32;
            let fo0 = last + it as u32;
            let fo1 = last + it_next as u32;
            let fi0 = inner_base_v + last + it as u32;
            let fi1 = inner_base_v + last + it_next as u32;
            if front_open {
                indices.extend_from_slice(&[fo0, fo1, fi1, fo0, fi1, fi0]);
            } else {
                indices.extend_from_slice(&[fo0, fo1, fi1]);
            }
        }

        MeshData { vertices, indices }
    }
}

/// 3-Axis Milling Z-Dexel (Heightmap) material removal simulator.
#[derive(Debug, Clone)]
pub struct MillDexelStock {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub nx: usize,
    pub ny: usize,
    pub z_top: Vec<f64>,
    pub initial_volume_mm3: f64,
    pub removed_volume_mm3: f64,
    pub collisions: Vec<CollisionEvent>,
}

impl MillDexelStock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
        nx: usize,
        ny: usize,
    ) -> Self {
        let nx_c = nx.max(16);
        let ny_c = ny.max(16);
        let vol = (x_max - x_min).abs() * (y_max - y_min).abs() * (z_max - z_min).abs();
        Self {
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
            nx: nx_c,
            ny: ny_c,
            z_top: vec![z_max; nx_c * ny_c],
            initial_volume_mm3: vol,
            removed_volume_mm3: 0.0,
            collisions: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_mill_segment(
        &mut self,
        x0: f64,
        y0: f64,
        z0: f64,
        x1: f64,
        y1: f64,
        z1: f64,
        tool_radius: f64,
        is_ball: bool,
        is_rapid: bool,
        op_id: &str,
        block_index: usize,
    ) {
        let dx = (self.x_max - self.x_min) / ((self.nx - 1) as f64);
        let dy = (self.y_max - self.y_min) / ((self.ny - 1) as f64);
        let cell_area = dx * dy;
        let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2) + (z1 - z0).powi(2)).sqrt();
        let steps = ((dist / (dx.min(dy) * 0.6).max(0.2)).ceil() as usize).clamp(1, 3000);
        let r2 = tool_radius * tool_radius;
        let mut rapid_reported = false;
        let xy_move = (x1 - x0).hypot(y1 - y0);
        let is_pure_retract = is_rapid && (z1 > z0) && xy_move < 1e-3;
        let center_r2 = (0.5 * dx.max(dy)).powi(2);

        for s in 0..=steps {
            let t = (s as f64) / (steps as f64);
            // Skip start sample of a pure +Z vertical retract to avoid false hits
            // against discrete stair-stepped side walls left by the preceding G01 cut.
            if is_pure_retract && s == 0 {
                continue;
            }
            let cx = x0 + t * (x1 - x0);
            let cy = y0 + t * (y1 - y0);
            let cz = z0 + t * (z1 - z0);

            let ix0 = (((cx - tool_radius - self.x_min) / dx).floor() as isize).clamp(0, (self.nx - 1) as isize) as usize;
            let ix1 = (((cx + tool_radius - self.x_min) / dx).ceil() as isize).clamp(0, (self.nx - 1) as isize) as usize;
            let iy0 = (((cy - tool_radius - self.y_min) / dy).floor() as isize).clamp(0, (self.ny - 1) as isize) as usize;
            let iy1 = (((cy + tool_radius - self.y_min) / dy).ceil() as isize).clamp(0, (self.ny - 1) as isize) as usize;

            for iy in iy0..=iy1 {
                let py = self.y_min + (iy as f64) * dy;
                let dy2 = (py - cy).powi(2);
                for ix in ix0..=ix1 {
                    let px = self.x_min + (ix as f64) * dx;
                    let d2 = (px - cx).powi(2) + dy2;
                    if d2 > r2 {
                        continue;
                    }
                    let tool_z = if is_ball {
                        cz + tool_radius - (r2 - d2).sqrt()
                    } else {
                        cz
                    };
                    let idx = iy * self.nx + ix;
                    let old_z = self.z_top[idx];
                    if is_rapid {
                        // On a pure vertical +Z retract out of a cut slot/wall, check only the
                        // tool centerline cell so untouched adjacent walls don't false-flag.
                        if is_pure_retract && d2 > center_r2 {
                            continue;
                        }
                        if tool_z < old_z - 0.5 && !rapid_reported {
                            self.collisions.push(CollisionEvent {
                                severity: "error".into(),
                                code: "RAPID_IN_STOCK".into(),
                                operation_id: op_id.into(),
                                block_index,
                                x: cx,
                                y: cy,
                                z: cz,
                                message: format!("Rapid G00 move into mill stock at ({cx:.2}, {cy:.2}, {cz:.2})"),
                            });
                            rapid_reported = true;
                        }
                        continue;
                    }
                    if tool_z < old_z {
                        let new_z = tool_z.max(self.z_min);
                        self.removed_volume_mm3 += (old_z - new_z) * cell_area;
                        self.z_top[idx] = new_z;
                    }
                }
            }
        }
    }

    pub fn to_mesh_arrays(&self) -> MeshData {
        let dx = (self.x_max - self.x_min) / ((self.nx - 1) as f64);
        let dy = (self.y_max - self.y_min) / ((self.ny - 1) as f64);
        let mut vertices = Vec::with_capacity(self.nx * self.ny * 3);
        let mut indices = Vec::with_capacity((self.nx - 1) * (self.ny - 1) * 6);

        for iy in 0..self.ny {
            let y = (self.y_min + (iy as f64) * dy) as f32;
            for ix in 0..self.nx {
                let x = (self.x_min + (ix as f64) * dx) as f32;
                let z = self.z_top[iy * self.nx + ix] as f32;
                vertices.extend_from_slice(&[x, y, z]);
            }
        }

        for iy in 0..(self.ny - 1) {
            for ix in 0..(self.nx - 1) {
                let a = (iy * self.nx + ix) as u32;
                let b = (iy * self.nx + ix + 1) as u32;
                let c = ((iy + 1) * self.nx + ix + 1) as u32;
                let d = ((iy + 1) * self.nx + ix) as u32;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        MeshData { vertices, indices }
    }
}
