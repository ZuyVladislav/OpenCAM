//! Volumetric 3D SDF/Voxel In-Process Workpiece (IPW) engine with 5-axis undercut support,
//! Surface Nets isosurface extraction, multi-setup IPW carry-over, and Gouge/Rest deviation mapping.

use serde::{Deserialize, Serialize};

use crate::bvh::{v_dot, v_len_sq, v_norm, v_scale, v_sub, TriangleBvh, Vec3};
use crate::dexel::{CollisionEvent, MeshData};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviationMapReport {
    pub tolerance_mm: f64,
    pub vertex_count: usize,
    pub in_tolerance_count: usize,
    pub in_tolerance_percent: f64,
    pub gouge_count: usize,
    pub rest_count: usize,
    pub max_gouge_mm: f64,
    pub max_rest_mm: f64,
    /// Per-vertex RGB colors [r, g, b, ...] in 0..1: Red=Gouge, Green=In-Tol, Blue=Rest Stock.
    pub vertex_colors: Vec<f32>,
}

/// Parameters for a single simultaneous 5-axis tool sweep segment in 3D space.
#[derive(Debug, Clone, Copy)]
pub struct ToolSweep5Axis {
    pub p0: Vec3,
    pub axis0: Vec3,
    pub p1: Vec3,
    pub axis1: Vec3,
    pub tool_radius: f64,
    pub flute_length: f64,
    pub is_ball: bool,
    pub is_rapid: bool,
}

/// Signed distance to a finite cutter cylinder (or ball-nose cylinder) rooted at `tip` along unit `axis`.
/// Negative inside the cutter volume, positive outside.
#[inline]
fn cutter_sdf(pt: Vec3, tip: Vec3, axis: Vec3, radius: f64, flute_len: f64, is_ball: bool) -> f64 {
    let rel = v_sub(pt, tip);
    let h = v_dot(rel, axis);
    let perp = v_sub(rel, v_scale(axis, h));
    let r = v_len_sq(perp).sqrt();

    if is_ball {
        // Ball-nose endmill: hemisphere center at tip + radius * axis, cylinder up to flute_len
        let clamped_h = h.clamp(radius, flute_len.max(radius));
        let closest = [
            tip[0] + axis[0] * clamped_h,
            tip[1] + axis[1] * clamped_h,
            tip[2] + axis[2] * clamped_h,
        ];
        v_len_sq(v_sub(pt, closest)).sqrt() - radius
    } else {
        // Flat-end cylinder: h in [0, flute_len], radial r <= radius
        let dr = r - radius;
        let dh = (-h).max(h - flute_len);
        let outside = dr.max(0.0).hypot(dh.max(0.0));
        let inside = dr.max(dh).min(0.0);
        outside + inside
    }
}

/// Volumetric 3D Signed-Distance-Field Voxel In-Process Workpiece (IPW) supporting true 5-axis undercuts.
#[derive(Debug, Clone)]
pub struct VoxelIpwStock {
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
    /// Negative inside stock material, positive outside (air).
    pub sdf: Vec<f32>,
    pub initial_volume_mm3: f64,
    pub removed_volume_mm3: f64,
    pub collisions: Vec<CollisionEvent>,
}

impl VoxelIpwStock {
    /// Create a rectangular prismatic box IPW (padded by 2 voxels on each side for clean isosurface closure).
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
        let nx = nx.clamp(12, 160);
        let ny = ny.clamp(12, 160);
        let nz = nz.clamp(12, 160);

        let pad_x = (x_max - x_min) * 0.08 + 1.5;
        let pad_y = (y_max - y_min) * 0.08 + 1.5;
        let pad_z = (z_max - z_min) * 0.08 + 1.5;
        let gx0 = x_min - pad_x;
        let gx1 = x_max + pad_x;
        let gy0 = y_min - pad_y;
        let gy1 = y_max + pad_y;
        let gz0 = z_min - pad_z;
        let gz1 = z_max + pad_z;

        let dx = (gx1 - gx0) / (nx - 1) as f64;
        let dy = (gy1 - gy0) / (ny - 1) as f64;
        let dz = (gz1 - gz0) / (nz - 1) as f64;

        let cx = 0.5 * (x_min + x_max);
        let cy = 0.5 * (y_min + y_max);
        let cz = 0.5 * (z_min + z_max);
        let hx = 0.5 * (x_max - x_min);
        let hy = 0.5 * (y_max - y_min);
        let hz = 0.5 * (z_max - z_min);

        let mut sdf = vec![0.0_f32; nx * ny * nz];
        for iz in 0..nz {
            let z = gz0 + iz as f64 * dz;
            let qz = (z - cz).abs() - hz;
            for iy in 0..ny {
                let y = gy0 + iy as f64 * dy;
                let qy = (y - cy).abs() - hy;
                let row = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let x = gx0 + ix as f64 * dx;
                    let qx = (x - cx).abs() - hx;
                    let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2) + qz.max(0.0).powi(2)).sqrt();
                    let ins = qx.max(qy.max(qz)).min(0.0);
                    sdf[row + ix] = (out + ins) as f32;
                }
            }
        }

        let init_vol = (x_max - x_min).max(0.0) * (y_max - y_min).max(0.0) * (z_max - z_min).max(0.0);
        Self {
            x_min: gx0,
            x_max: gx1,
            y_min: gy0,
            y_max: gy1,
            z_min: gz0,
            z_max: gz1,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            sdf,
            initial_volume_mm3: init_vol,
            removed_volume_mm3: 0.0,
            collisions: Vec::new(),
        }
    }

    /// Create a cylindrical bar IPW along Z in [z_min..z_max] with radius `stock_radius`.
    pub fn new_cylinder(
        z_min: f64,
        z_max: f64,
        stock_radius: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> Self {
        let nx = nx.clamp(12, 160);
        let ny = ny.clamp(12, 160);
        let nz = nz.clamp(12, 160);

        let pad_r = stock_radius * 0.12 + 1.5;
        let pad_z = (z_max - z_min) * 0.08 + 1.5;
        let gx0 = -stock_radius - pad_r;
        let gx1 = stock_radius + pad_r;
        let gy0 = -stock_radius - pad_r;
        let gy1 = stock_radius + pad_r;
        let gz0 = z_min - pad_z;
        let gz1 = z_max + pad_z;

        let dx = (gx1 - gx0) / (nx - 1) as f64;
        let dy = (gy1 - gy0) / (ny - 1) as f64;
        let dz = (gz1 - gz0) / (nz - 1) as f64;

        let cz = 0.5 * (z_min + z_max);
        let hz = 0.5 * (z_max - z_min);

        let mut sdf = vec![0.0_f32; nx * ny * nz];
        for iz in 0..nz {
            let z = gz0 + iz as f64 * dz;
            let dz_v = (z - cz).abs() - hz;
            for iy in 0..ny {
                let y = gy0 + iy as f64 * dy;
                let row = (iz * ny + iy) * nx;
                for ix in 0..nx {
                    let x = gx0 + ix as f64 * dx;
                    let dr = (x * x + y * y).sqrt() - stock_radius;
                    let out = dr.max(0.0).hypot(dz_v.max(0.0));
                    let ins = dr.max(dz_v).min(0.0);
                    sdf[row + ix] = (out + ins) as f32;
                }
            }
        }

        let init_vol = std::f64::consts::PI * stock_radius * stock_radius * (z_max - z_min).max(0.0);
        Self {
            x_min: gx0,
            x_max: gx1,
            y_min: gy0,
            y_max: gy1,
            z_min: gz0,
            z_max: gz1,
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            sdf,
            initial_volume_mm3: init_vol,
            removed_volume_mm3: 0.0,
            collisions: Vec::new(),
        }
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    /// Trilinear SDF sample at world point `p` (< 0 inside stock, > 0 outside/cut away).
    pub fn sample_sdf(&self, p: Vec3) -> f64 {
        let fx = (p[0] - self.x_min) / self.dx;
        let fy = (p[1] - self.y_min) / self.dy;
        let fz = (p[2] - self.z_min) / self.dz;
        if fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx >= (self.nx - 1) as f64
            || fy >= (self.ny - 1) as f64
            || fz >= (self.nz - 1) as f64
        {
            // Outside grid bounding box -> positive distance to grid box
            let dx = (self.x_min - p[0]).max(0.0).max(p[0] - self.x_max);
            let dy = (self.y_min - p[1]).max(0.0).max(p[1] - self.y_max);
            let dz = (self.z_min - p[2]).max(0.0).max(p[2] - self.z_max);
            return (dx * dx + dy * dy + dz * dz).sqrt().max(0.1);
        }

        let ix = fx.floor() as usize;
        let iy = fy.floor() as usize;
        let iz = fz.floor() as usize;
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;
        let tz = fz - iz as f64;

        let c000 = self.sdf[self.idx(ix, iy, iz)] as f64;
        let c100 = self.sdf[self.idx(ix + 1, iy, iz)] as f64;
        let c010 = self.sdf[self.idx(ix, iy + 1, iz)] as f64;
        let c110 = self.sdf[self.idx(ix + 1, iy + 1, iz)] as f64;
        let c001 = self.sdf[self.idx(ix, iy, iz + 1)] as f64;
        let c101 = self.sdf[self.idx(ix + 1, iy, iz + 1)] as f64;
        let c011 = self.sdf[self.idx(ix, iy + 1, iz + 1)] as f64;
        let c111 = self.sdf[self.idx(ix + 1, iy + 1, iz + 1)] as f64;

        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }

    /// Subtract a simultaneous 5-axis oriented tool sweep from the volumetric IPW (supports undercuts!).
    pub fn apply_5axis_sweep(&mut self, sweep: ToolSweep5Axis, op_id: &str, block_index: usize) {
        let a0 = v_norm(sweep.axis0);
        let a1 = v_norm(sweep.axis1);
        let dist = v_len_sq(v_sub(sweep.p1, sweep.p0)).sqrt();
        let ang_cos = v_dot(a0, a1).clamp(-1.0, 1.0);
        let ang_deg = ang_cos.acos().to_degrees();
        let cell_min = self.dx.min(self.dy).min(self.dz).max(0.25);
        let steps = ((dist / (cell_min * 0.85)).ceil() as usize)
            .max((ang_deg / 3.0).ceil() as usize)
            .clamp(1, 320);

        let voxel_vol = self.dx * self.dy * self.dz;
        let mut rapid_flagged = false;

        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let tip = [
                sweep.p0[0] + t * (sweep.p1[0] - sweep.p0[0]),
                sweep.p0[1] + t * (sweep.p1[1] - sweep.p0[1]),
                sweep.p0[2] + t * (sweep.p1[2] - sweep.p0[2]),
            ];
            let axis = v_norm([
                a0[0] + t * (a1[0] - a0[0]),
                a0[1] + t * (a1[1] - a0[1]),
                a0[2] + t * (a1[2] - a0[2]),
            ]);

            if sweep.is_rapid {
                if !rapid_flagged && self.sample_sdf(tip) < -0.5 {
                    self.collisions.push(CollisionEvent {
                        severity: "error".into(),
                        code: "RAPID_IN_STOCK".into(),
                        operation_id: op_id.into(),
                        block_index,
                        x: tip[0],
                        y: tip[1],
                        z: tip[2],
                        message: format!(
                            "5-axis rapid move penetrated volumetric IPW at ({:.2}, {:.2}, {:.2})",
                            tip[0], tip[1], tip[2]
                        ),
                    });
                    rapid_flagged = true;
                }
                continue;
            }

            let top = [
                tip[0] + axis[0] * sweep.flute_length,
                tip[1] + axis[1] * sweep.flute_length,
                tip[2] + axis[2] * sweep.flute_length,
            ];
            let pad = sweep.tool_radius + cell_min * 1.2;
            let bx0 = tip[0].min(top[0]) - pad;
            let bx1 = tip[0].max(top[0]) + pad;
            let by0 = tip[1].min(top[1]) - pad;
            let by1 = tip[1].max(top[1]) + pad;
            let bz0 = tip[2].min(top[2]) - pad;
            let bz1 = tip[2].max(top[2]) + pad;

            let ix0 = (((bx0 - self.x_min) / self.dx).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
            let ix1 = (((bx1 - self.x_min) / self.dx).ceil() as isize).clamp(0, self.nx as isize - 1) as usize;
            let iy0 = (((by0 - self.y_min) / self.dy).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
            let iy1 = (((by1 - self.y_min) / self.dy).ceil() as isize).clamp(0, self.ny as isize - 1) as usize;
            let iz0 = (((bz0 - self.z_min) / self.dz).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
            let iz1 = (((bz1 - self.z_min) / self.dz).ceil() as isize).clamp(0, self.nz as isize - 1) as usize;

            for iz in iz0..=iz1 {
                let z = self.z_min + iz as f64 * self.dz;
                for iy in iy0..=iy1 {
                    let y = self.y_min + iy as f64 * self.dy;
                    let row = (iz * self.ny + iy) * self.nx;
                    for ix in ix0..=ix1 {
                        let x = self.x_min + ix as f64 * self.dx;
                        let t_sdf = cutter_sdf([x, y, z], tip, axis, sweep.tool_radius, sweep.flute_length, sweep.is_ball);
                        let cut_val = (-t_sdf) as f32;
                        let prev = self.sdf[row + ix];
                        if cut_val > prev {
                            if prev < 0.0 && cut_val >= 0.0 {
                                self.removed_volume_mm3 += voxel_vol;
                            }
                            self.sdf[row + ix] = cut_val;
                        }
                    }
                }
            }
        }
    }

    /// Flip the volumetric IPW 180 degrees around the Y-axis for Setup 2 IPW carry-over.
    pub fn flip_for_setup2(&mut self) {
        let mut flipped = vec![1.0_f32; self.sdf.len()];
        for iz in 0..self.nz {
            let fz = self.nz - 1 - iz;
            for iy in 0..self.ny {
                for ix in 0..self.nx {
                    let fx = self.nx - 1 - ix;
                    flipped[self.idx(fx, iy, fz)] = self.sdf[self.idx(ix, iy, iz)];
                }
            }
        }
        self.sdf = flipped;
    }

    pub fn current_volume_mm3(&self) -> f64 {
        let v_cell = self.dx * self.dy * self.dz;
        let inside = self.sdf.iter().filter(|&&v| v < 0.0).count();
        inside as f64 * v_cell
    }

    /// Smooth dual Surface Nets isosurface extraction at `sdf == 0.0`.
    pub fn to_mesh_arrays(&self) -> MeshData {
        let cx_n = self.nx - 1;
        let cy_n = self.ny - 1;
        let cz_n = self.nz - 1;
        let mut cell_vid = vec![u32::MAX; cx_n * cy_n * cz_n];
        let mut vertices: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        const EDGES: [(usize, usize); 12] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        const CORNERS: [(usize, usize, usize); 8] = [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        ];

        // 1. Place one averaged dual vertex in every sign-changing cell
        for iz in 0..cz_n {
            for iy in 0..cy_n {
                for ix in 0..cx_n {
                    let mut vals = [0.0_f64; 8];
                    let mut mask = 0u8;
                    for (ci, &(ox, oy, oz)) in CORNERS.iter().enumerate() {
                        let v = self.sdf[self.idx(ix + ox, iy + oy, iz + oz)] as f64;
                        vals[ci] = v;
                        if v < 0.0 {
                            mask |= 1 << ci;
                        }
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let mut sum = [0.0_f64; 3];
                    let mut cnt = 0.0_f64;
                    for &(e0, e1) in &EDGES {
                        let v0 = vals[e0];
                        let v1 = vals[e1];
                        if (v0 < 0.0) != (v1 < 0.0) {
                            let t = (v0 / (v0 - v1)).clamp(0.0, 1.0);
                            let c0 = CORNERS[e0];
                            let c1 = CORNERS[e1];
                            sum[0] += c0.0 as f64 + t * (c1.0 as f64 - c0.0 as f64);
                            sum[1] += c0.1 as f64 + t * (c1.1 as f64 - c0.1 as f64);
                            sum[2] += c0.2 as f64 + t * (c1.2 as f64 - c0.2 as f64);
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        let vid = (vertices.len() / 3) as u32;
                        let px = self.x_min + (ix as f64 + sum[0] / cnt) * self.dx;
                        let py = self.y_min + (iy as f64 + sum[1] / cnt) * self.dy;
                        let pz = self.z_min + (iz as f64 + sum[2] / cnt) * self.dz;
                        vertices.push(px as f32);
                        vertices.push(py as f32);
                        vertices.push(pz as f32);
                        cell_vid[(iz * cy_n + iy) * cx_n + ix] = vid;
                    }
                }
            }
        }

        let c_idx = |x: usize, y: usize, z: usize| -> u32 { cell_vid[(z * cy_n + y) * cx_n + x] };

        let mut emit_quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
            if a == u32::MAX || b == u32::MAX || c == u32::MAX || d == u32::MAX {
                return;
            }
            if flip {
                indices.extend_from_slice(&[a, d, c, a, c, b]);
            } else {
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        };

        // 2. Emit dual quads across interior sign-changing grid edges
        for iz in 1..cz_n {
            for iy in 1..cy_n {
                for ix in 1..cx_n {
                    let v0 = self.sdf[self.idx(ix, iy, iz)] < 0.0;
                    // X-edge (ix,iy,iz) -> (ix+1,iy,iz)
                    if ix < cx_n {
                        let vx = self.sdf[self.idx(ix + 1, iy, iz)] < 0.0;
                        if v0 != vx {
                            emit_quad(
                                c_idx(ix, iy - 1, iz - 1),
                                c_idx(ix, iy, iz - 1),
                                c_idx(ix, iy, iz),
                                c_idx(ix, iy - 1, iz),
                                !v0,
                            );
                        }
                    }
                    // Y-edge (ix,iy,iz) -> (ix,iy+1,iz)
                    if iy < cy_n {
                        let vy = self.sdf[self.idx(ix, iy + 1, iz)] < 0.0;
                        if v0 != vy {
                            emit_quad(
                                c_idx(ix - 1, iy, iz - 1),
                                c_idx(ix - 1, iy, iz),
                                c_idx(ix, iy, iz),
                                c_idx(ix, iy, iz - 1),
                                !v0,
                            );
                        }
                    }
                    // Z-edge (ix,iy,iz) -> (ix,iy,iz+1)
                    if iz < cz_n {
                        let vz = self.sdf[self.idx(ix, iy, iz + 1)] < 0.0;
                        if v0 != vz {
                            emit_quad(
                                c_idx(ix - 1, iy - 1, iz),
                                c_idx(ix, iy - 1, iz),
                                c_idx(ix, iy, iz),
                                c_idx(ix - 1, iy, iz),
                                !v0,
                            );
                        }
                    }
                }
            }
        }

        MeshData { vertices, indices }
    }

    /// Compute Gouge / In-Tolerance / Rest Stock deviation map against target CAD part vertices.
    pub fn compute_deviation_map(&self, part_vertices: &[f32], tolerance_mm: f64) -> DeviationMapReport {
        let tol = tolerance_mm.max(0.005);
        let n_verts = part_vertices.len() / 3;
        let mut colors = Vec::with_capacity(n_verts * 3);
        let mut in_tol = 0usize;
        let mut gouge_cnt = 0usize;
        let mut rest_cnt = 0usize;
        let mut max_gouge = 0.0_f64;
        let mut max_rest = 0.0_f64;

        for i in 0..n_verts {
            let p = [
                part_vertices[i * 3] as f64,
                part_vertices[i * 3 + 1] as f64,
                part_vertices[i * 3 + 2] as f64,
            ];
            // sdf < 0 => point is inside remaining stock => positive rest stock (-sdf)
            // sdf > 0 => stock was cut past target surface => negative gouge (-sdf)
            let err = -self.sample_sdf(p);
            let rgb = classify_deviation_color(
                err,
                tol,
                &mut in_tol,
                &mut gouge_cnt,
                &mut rest_cnt,
                &mut max_gouge,
                &mut max_rest,
            );
            colors.extend_from_slice(&rgb);
        }

        DeviationMapReport {
            tolerance_mm: tol,
            vertex_count: n_verts,
            in_tolerance_count: in_tol,
            in_tolerance_percent: if n_verts > 0 {
                (100.0 * in_tol as f64 / n_verts as f64 * 100.0).round() / 100.0
            } else {
                100.0
            },
            gouge_count: gouge_cnt,
            rest_count: rest_cnt,
            max_gouge_mm: (max_gouge * 1000.0).round() / 1000.0,
            max_rest_mm: (max_rest * 1000.0).round() / 1000.0,
            vertex_colors: colors,
        }
    }
}

/// Compute Gouge / In-Tolerance / Rest deviation map between ANY machined stock mesh and target CAD mesh via BVH.
pub fn compute_mesh_deviation_map(
    stock_vertices: &[f32],
    stock_indices: &[u32],
    part_vertices: &[f32],
    tolerance_mm: f64,
) -> DeviationMapReport {
    let bvh = TriangleBvh::build(stock_vertices, stock_indices);
    let tol = tolerance_mm.max(0.005);
    let n_verts = part_vertices.len() / 3;
    let mut colors = Vec::with_capacity(n_verts * 3);
    let mut in_tol = 0usize;
    let mut gouge_cnt = 0usize;
    let mut rest_cnt = 0usize;
    let mut max_gouge = 0.0_f64;
    let mut max_rest = 0.0_f64;

    for i in 0..n_verts {
        let p = [
            part_vertices[i * 3] as f64,
            part_vertices[i * 3 + 1] as f64,
            part_vertices[i * 3 + 2] as f64,
        ];
        // signed > 0 means part vertex is outside stock (stock cut away => gouge)
        // signed < 0 means part vertex is inside remaining stock (rest stock remaining)
        let (_u, signed) = bvh.nearest_surface_distance(p);
        let err = -signed;
        let rgb = classify_deviation_color(
            err,
            tol,
            &mut in_tol,
            &mut gouge_cnt,
            &mut rest_cnt,
            &mut max_gouge,
            &mut max_rest,
        );
        colors.extend_from_slice(&rgb);
    }

    DeviationMapReport {
        tolerance_mm: tol,
        vertex_count: n_verts,
        in_tolerance_count: in_tol,
        in_tolerance_percent: if n_verts > 0 {
            (100.0 * in_tol as f64 / n_verts as f64 * 100.0).round() / 100.0
        } else {
            100.0
        },
        gouge_count: gouge_cnt,
        rest_count: rest_cnt,
        max_gouge_mm: (max_gouge * 1000.0).round() / 1000.0,
        max_rest_mm: (max_rest * 1000.0).round() / 1000.0,
        vertex_colors: colors,
    }
}

#[inline]
fn classify_deviation_color(
    err: f64,
    tol: f64,
    in_tol: &mut usize,
    gouge_cnt: &mut usize,
    rest_cnt: &mut usize,
    max_gouge: &mut f64,
    max_rest: &mut f64,
) -> [f32; 3] {
    if err < -tol {
        *gouge_cnt += 1;
        let g = -err;
        if g > *max_gouge {
            *max_gouge = g;
        }
        // Red (gouge intensity scaled up to 1.0 mm)
        let t = ((g - tol) / 1.0).clamp(0.0, 1.0) as f32;
        [0.95, 0.35 * (1.0 - t), 0.25 * (1.0 - t)]
    } else if err > tol {
        *rest_cnt += 1;
        if err > *max_rest {
            *max_rest = err;
        }
        // Cyan -> Deep Blue (rest stock intensity scaled up to 3.0 mm)
        let t = ((err - tol) / 3.0).clamp(0.0, 1.0) as f32;
        [0.15 * (1.0 - t), 0.75 - 0.35 * t, 0.96]
    } else {
        *in_tol += 1;
        // Emerald Green (within tolerance)
        [0.16, 0.82, 0.45]
    }
}
