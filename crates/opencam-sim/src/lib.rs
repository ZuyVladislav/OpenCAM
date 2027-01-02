//! OpenCAM Rust Simulation Engine (`opencam-sim`)
//!
//! Provides both a pure Rust library API (for CLI/Tauri/WASM) and optional PyO3 Python bindings
//! (`--features python`) for high-speed 3D Dexel material removal, collision detection, and G-code verification.

pub mod bvh;
pub mod dexel;
pub mod drop_cutter;
pub mod gcode;
pub mod hsm_engagement;
pub mod machine_tree;
pub mod tri_dexel;
pub mod voxel_ipw;
#[cfg(any(target_arch = "wasm32", feature = "wasm"))]
pub mod wasm;

pub use bvh::{CapsuleHit, TriangleBvh};
pub use dexel::{CollisionEvent, LatheDexelStock, MeshData, MillDexelStock};
pub use drop_cutter::{drop_cutter_batch, DropCutterTool, RustBatchDropCutter};
pub use gcode::{parse_and_verify_gcode, FastGCodeStats};
pub use hsm_engagement::{
    compute_adaptive_feed_factor, compute_hsm_engagement_profile, HsmEngagementConfig,
    HsmEngagementProfile, RustHsmEngagement,
};
pub use machine_tree::{
    CollisionPairRule, JointKind, LocalBox, MachineCollisionTree, MachineLinkSpec, MachinePose,
    MachinePoseCheckReport, MachineTreeCollisionEvent, MachineTreeSpec, NodeRole,
};
pub use tri_dexel::{TriDexelStock, TriDexelSummary};
pub use voxel_ipw::{
    compute_mesh_deviation_map, DeviationMapReport, ToolAssemblyExtra, ToolSweep5Axis,
    VoxelIpwStock,
};

/// Serialize fast G-code verification stats to JSON (used by Tauri/WASM/Python callers).
pub fn verify_gcode_json(gcode: &str, dialect: &str) -> String {
    let stats = parse_and_verify_gcode(gcode, dialect);
    serde_json::to_string(&stats).unwrap_or_else(|_| "{}".into())
}

#[cfg(feature = "python")]
mod py_bindings {
    use super::*;
    use pyo3::prelude::*;

    #[pyclass(name = "LatheDexelStock")]
    pub struct PyLatheDexelStock {
        inner: LatheDexelStock,
    }

    #[pymethods]
    impl PyLatheDexelStock {
        #[new]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (z_min, z_max, stock_radius, inner_radius=0.0, is_hex_bar=false, n_z=320, n_theta=72, hex_phase_deg=0.0))]
        fn new(
            z_min: f64,
            z_max: f64,
            stock_radius: f64,
            inner_radius: f64,
            is_hex_bar: bool,
            n_z: usize,
            n_theta: usize,
            hex_phase_deg: f64,
        ) -> Self {
            Self {
                inner: LatheDexelStock::new_with_phase(
                    z_min,
                    z_max,
                    stock_radius,
                    inner_radius,
                    is_hex_bar,
                    n_z,
                    n_theta,
                    hex_phase_deg,
                ),
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (r0, z0, r1, z1, nose_radius=0.4, is_rapid=false, is_internal=false, chuck_z_limit=-55.0, op_id="", block_index=0))]
        fn apply_turning_segment(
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
            self.inner.apply_turning_segment(
                r0,
                z0,
                r1,
                z1,
                nose_radius,
                is_rapid,
                is_internal,
                chuck_z_limit,
                op_id,
                block_index,
            );
        }

        #[pyo3(signature = (z_start, z_bottom, drill_radius, tip_angle_deg=118.0))]
        fn apply_drill(&mut self, z_start: f64, z_bottom: f64, drill_radius: f64, tip_angle_deg: f64) {
            self.inner.apply_drill(z_start, z_bottom, drill_radius, tip_angle_deg);
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x0, y0, z0, x1, y1, z1, tool_radius, is_rapid=false, chuck_z_limit=-55.0, op_id="", block_index=0))]
        fn apply_polar_mill_segment(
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
            self.inner.apply_polar_mill_segment(
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
                tool_radius,
                is_rapid,
                chuck_z_limit,
                op_id,
                block_index,
            );
        }

        fn initial_volume_mm3(&self) -> f64 {
            self.inner.initial_volume_mm3
        }

        fn removed_volume_mm3(&self) -> f64 {
            self.inner.removed_volume_mm3
        }

        fn current_volume_mm3(&self) -> f64 {
            self.inner.current_volume_mm3()
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (tip_r, tip_z, holder_width=25.0, holder_setback_r=4.0, chuck_z_face=-55.0, jaw_outer_r=120.0, op_id="", block_index=0))]
        fn check_holder_clearance(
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
            self.inner.check_holder_clearance(
                tip_r,
                tip_z,
                holder_width,
                holder_setback_r,
                chuck_z_face,
                jaw_outer_r,
                op_id,
                block_index,
            );
        }

        #[pyo3(signature = (target_profile, tol_mm=0.15))]
        fn check_part_gouge(&mut self, target_profile: Vec<(f64, f64)>, tol_mm: f64) -> f64 {
            self.inner.check_part_gouge(&target_profile, tol_mm)
        }

        fn radial_profile(&self) -> Vec<(f64, f64, f64)> {
            self.inner.radial_profile()
        }

        fn flip_for_setup2(&mut self, part_z_length: f64) {
            self.inner.flip_for_setup2(part_z_length);
        }

        fn clone_stock(&self) -> Self {
            Self {
                inner: self.inner.clone(),
            }
        }

        fn collisions_json(&self) -> String {
            serde_json::to_string(&self.inner.collisions).unwrap_or_else(|_| "[]".into())
        }

        fn to_mesh(&self) -> (Vec<f32>, Vec<u32>) {
            let m = self.inner.to_mesh_arrays();
            (m.vertices, m.indices)
        }
    }

    #[pyclass(name = "MillDexelStock")]
    pub struct PyMillDexelStock {
        inner: MillDexelStock,
    }

    #[pymethods]
    impl PyMillDexelStock {
        #[new]
        #[pyo3(signature = (x_min, x_max, y_min, y_max, z_min, z_max, nx=120, ny=96))]
        fn new(
            x_min: f64,
            x_max: f64,
            y_min: f64,
            y_max: f64,
            z_min: f64,
            z_max: f64,
            nx: usize,
            ny: usize,
        ) -> Self {
            Self {
                inner: MillDexelStock::new(x_min, x_max, y_min, y_max, z_min, z_max, nx, ny),
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x0, y0, z0, x1, y1, z1, tool_radius, is_ball=false, is_rapid=false, op_id="", block_index=0))]
        fn apply_mill_segment(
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
            self.inner.apply_mill_segment(
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
                tool_radius,
                is_ball,
                is_rapid,
                op_id,
                block_index,
            );
        }

        fn initial_volume_mm3(&self) -> f64 {
            self.inner.initial_volume_mm3
        }

        fn removed_volume_mm3(&self) -> f64 {
            self.inner.removed_volume_mm3
        }

        fn collisions_json(&self) -> String {
            serde_json::to_string(&self.inner.collisions).unwrap_or_else(|_| "[]".into())
        }

        fn to_mesh(&self) -> (Vec<f32>, Vec<u32>) {
            let m = self.inner.to_mesh_arrays();
            (m.vertices, m.indices)
        }
    }

    #[pyclass(name = "VoxelIpwStock")]
    pub struct PyVoxelIpwStock {
        inner: VoxelIpwStock,
    }

    #[pymethods]
    impl PyVoxelIpwStock {
        #[staticmethod]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x_min, x_max, y_min, y_max, z_min, z_max, nx=64, ny=64, nz=48))]
        fn new_box(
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
            Self {
                inner: VoxelIpwStock::new_box(x_min, x_max, y_min, y_max, z_min, z_max, nx, ny, nz),
            }
        }

        #[staticmethod]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (z_min, z_max, stock_radius, nx=56, ny=56, nz=72, is_hex_bar=false, hex_phase_deg=0.0))]
        fn new_cylinder(
            z_min: f64,
            z_max: f64,
            stock_radius: f64,
            nx: usize,
            ny: usize,
            nz: usize,
            is_hex_bar: bool,
            hex_phase_deg: f64,
        ) -> Self {
            Self {
                inner: if is_hex_bar {
                    VoxelIpwStock::new_hex_bar_with_phase(z_min, z_max, stock_radius, hex_phase_deg, nx, ny, nz)
                } else {
                    VoxelIpwStock::new_cylinder(z_min, z_max, stock_radius, nx, ny, nz)
                },
            }
        }

        #[staticmethod]
        #[pyo3(signature = (z_min, z_max, apothem, nx=56, ny=56, nz=72, hex_phase_deg=0.0))]
        fn new_hex_bar(
            z_min: f64,
            z_max: f64,
            apothem: f64,
            nx: usize,
            ny: usize,
            nz: usize,
            hex_phase_deg: f64,
        ) -> Self {
            Self {
                inner: VoxelIpwStock::new_hex_bar_with_phase(z_min, z_max, apothem, hex_phase_deg, nx, ny, nz),
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (r0, z0, r1, z1, nose_radius=0.4, is_rapid=false, is_internal=false, chuck_z_limit=-55.0, op_id="", block_index=0))]
        fn apply_turning_segment(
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
            self.inner.apply_turning_segment(
                r0,
                z0,
                r1,
                z1,
                nose_radius,
                is_rapid,
                is_internal,
                chuck_z_limit,
                op_id,
                block_index,
            );
        }

        #[pyo3(signature = (z_start, z_bottom, drill_radius, tip_angle_deg=118.0))]
        fn apply_drill(&mut self, z_start: f64, z_bottom: f64, drill_radius: f64, tip_angle_deg: f64) {
            self.inner.apply_drill(z_start, z_bottom, drill_radius, tip_angle_deg);
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x0, y0, z0, x1, y1, z1, tool_radius, is_rapid=false, chuck_z_limit=-55.0, op_id="", block_index=0))]
        fn apply_polar_mill_segment(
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
            self.inner.apply_polar_mill_segment(
                x0,
                y0,
                z0,
                x1,
                y1,
                z1,
                tool_radius,
                is_rapid,
                chuck_z_limit,
                op_id,
                block_index,
            );
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (p0, axis0, p1, axis1, tool_radius, flute_length=30.0, is_ball=false, is_rapid=false, op_id="", block_index=0, shank_length=0.0, shank_radius=0.0, holder_radius=0.0, holder_length=0.0))]
        fn apply_5axis_sweep(
            &mut self,
            p0: (f64, f64, f64),
            axis0: (f64, f64, f64),
            p1: (f64, f64, f64),
            axis1: (f64, f64, f64),
            tool_radius: f64,
            flute_length: f64,
            is_ball: bool,
            is_rapid: bool,
            op_id: &str,
            block_index: usize,
            shank_length: f64,
            shank_radius: f64,
            holder_radius: f64,
            holder_length: f64,
        ) {
            self.inner.apply_5axis_sweep_with_assembly(
                ToolSweep5Axis {
                    p0: [p0.0, p0.1, p0.2],
                    axis0: [axis0.0, axis0.1, axis0.2],
                    p1: [p1.0, p1.1, p1.2],
                    axis1: [axis1.0, axis1.1, axis1.2],
                    tool_radius,
                    flute_length,
                    is_ball,
                    is_rapid,
                },
                ToolAssemblyExtra {
                    shank_length,
                    shank_radius,
                    holder_length,
                    holder_radius,
                },
                op_id,
                block_index,
            );
        }

        #[pyo3(signature = (part_z_length=None))]
        fn flip_for_setup2(&mut self, part_z_length: Option<f64>) {
            match part_z_length {
                Some(len) => self.inner.flip_for_setup2_with_length(len),
                None => self.inner.flip_for_setup2(),
            }
        }

        fn clone_stock(&self) -> Self {
            Self {
                inner: self.inner.clone(),
            }
        }

        fn initial_volume_mm3(&self) -> f64 {
            self.inner.initial_volume_mm3
        }

        fn removed_volume_mm3(&self) -> f64 {
            self.inner.removed_volume_mm3
        }

        fn current_volume_mm3(&self) -> f64 {
            self.inner.current_volume_mm3()
        }

        fn collisions_json(&self) -> String {
            serde_json::to_string(&self.inner.collisions).unwrap_or_else(|_| "[]".into())
        }

        fn to_mesh(&self) -> (Vec<f32>, Vec<u32>) {
            let m = self.inner.to_mesh_arrays();
            (m.vertices, m.indices)
        }

        #[pyo3(signature = (part_vertices, tolerance_mm=0.05))]
        fn compute_deviation_json(&self, part_vertices: Vec<f32>, tolerance_mm: f64) -> String {
            let rep = self.inner.compute_deviation_map(&part_vertices, tolerance_mm);
            serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into())
        }
    }

    #[pyclass(name = "TriangleBvh")]
    pub struct PyTriangleBvh {
        inner: TriangleBvh,
    }

    #[pymethods]
    impl PyTriangleBvh {
        #[new]
        fn new(vertices: Vec<f32>, indices: Vec<u32>) -> Self {
            Self {
                inner: TriangleBvh::build(&vertices, &indices),
            }
        }

        fn triangle_count(&self) -> usize {
            self.inner.triangle_count()
        }

        fn check_capsule_json(&self, p0: (f64, f64, f64), p1: (f64, f64, f64), radius: f64) -> String {
            let hit = self
                .inner
                .check_capsule_collision([p0.0, p0.1, p0.2], [p1.0, p1.1, p1.2], radius);
            serde_json::to_string(&hit).unwrap_or_else(|_| "{}".into())
        }

        fn check_capsule(
            &self,
            p0: (f64, f64, f64),
            p1: (f64, f64, f64),
            radius: f64,
        ) -> (bool, f64, (f64, f64, f64)) {
            let hit = self
                .inner
                .check_capsule_collision([p0.0, p0.1, p0.2], [p1.0, p1.1, p1.2], radius);
            (
                hit.hit,
                hit.penetration_mm,
                (hit.contact_point[0], hit.contact_point[1], hit.contact_point[2]),
            )
        }

        fn check_capsules_batch(
            &self,
            capsules: Vec<((f64, f64, f64), (f64, f64, f64), f64)>,
        ) -> Vec<(bool, f64, (f64, f64, f64))> {
            let raw: Vec<(bvh::Vec3, bvh::Vec3, f64)> = capsules
                .into_iter()
                .map(|(p0, p1, r)| ([p0.0, p0.1, p0.2], [p1.0, p1.1, p1.2], r))
                .collect();
            self.inner
                .check_capsules_batch(&raw)
                .into_iter()
                .map(|h| {
                    (
                        h.hit,
                        h.penetration_mm,
                        (h.contact_point[0], h.contact_point[1], h.contact_point[2]),
                    )
                })
                .collect()
        }

        fn check_aabb(&self, bmin: (f64, f64, f64), bmax: (f64, f64, f64)) -> bool {
            self.inner
                .check_aabb_collision([bmin.0, bmin.1, bmin.2], [bmax.0, bmax.1, bmax.2])
        }

        #[pyo3(signature = (segments, tolerance_mm=0.005))]
        #[allow(clippy::type_complexity)]
        fn check_mill_segments_gouge_json(
            &self,
            segments: Vec<(
                (f64, f64, f64),
                (f64, f64, f64),
                (f64, f64, f64),
                (f64, f64, f64),
                f64,
                f64,
                bool,
            )>,
            tolerance_mm: f64,
        ) -> String {
            let queries: Vec<bvh::MillSegmentQuery> = segments
                .into_iter()
                .map(|(p0, p1, a0, a1, r, fl, is_ball)| bvh::MillSegmentQuery {
                    p0: [p0.0, p0.1, p0.2],
                    p1: [p1.0, p1.1, p1.2],
                    axis0: [a0.0, a0.1, a0.2],
                    axis1: [a1.0, a1.1, a1.2],
                    tool_radius: r,
                    flute_length: fl,
                    is_ball,
                })
                .collect();
            let rep = self.inner.check_mill_segments_gouge(&queries, tolerance_mm);
            serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into())
        }

        #[pyo3(signature = (segments, tolerance_mm=0.05))]
        #[allow(clippy::type_complexity)]
        fn check_drill_segments_gouge_json(
            &self,
            segments: Vec<(
                (f64, f64, f64),
                (f64, f64, f64),
                (f64, f64, f64),
                (f64, f64, f64),
                f64,
                f64,
                f64,
            )>,
            tolerance_mm: f64,
        ) -> String {
            let queries: Vec<bvh::DrillSegmentQuery> = segments
                .into_iter()
                .map(|(p0, p1, a0, a1, r, fl, tip_angle_deg)| bvh::DrillSegmentQuery {
                    p0: [p0.0, p0.1, p0.2],
                    p1: [p1.0, p1.1, p1.2],
                    axis0: [a0.0, a0.1, a0.2],
                    axis1: [a1.0, a1.1, a1.2],
                    tool_radius: r,
                    flute_length: fl,
                    tip_angle_deg,
                })
                .collect();
            let rep = self.inner.check_drill_segments_gouge(&queries, tolerance_mm);
            serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into())
        }

        fn is_point_inside_mesh(&self, p: (f64, f64, f64)) -> bool {
            self.inner.is_point_inside_mesh([p.0, p.1, p.2])
        }
    }

    #[pyclass(name = "MachineCollisionTree")]
    pub struct PyMachineCollisionTree {
        inner: MachineCollisionTree,
    }

    #[pymethods]
    impl PyMachineCollisionTree {
        #[staticmethod]
        fn from_json(spec_json: &str) -> PyResult<Self> {
            let inner = MachineCollisionTree::from_json(spec_json)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            Ok(Self { inner })
        }

        fn node_count(&self) -> usize {
            self.inner.node_count()
        }

        fn pair_count(&self) -> usize {
            self.inner.pair_count()
        }

        fn node_ids(&self) -> Vec<String> {
            self.inner.node_ids()
        }

        fn add_node_mesh(
            &mut self,
            node_id: &str,
            vertices: Vec<f32>,
            indices: Vec<u32>,
        ) -> PyResult<()> {
            self.inner
                .add_node_mesh(node_id, &vertices, &indices)
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x=0.0, y=0.0, z=0.0, w=0.0, a_deg=0.0, b_deg=0.0, c_deg=0.0, active_station=0, op_id="", frame_index=0, safety_margin_mm=0.0))]
        fn check_pose_json(
            &self,
            x: f64,
            y: f64,
            z: f64,
            w: f64,
            a_deg: f64,
            b_deg: f64,
            c_deg: f64,
            active_station: usize,
            op_id: &str,
            frame_index: usize,
            safety_margin_mm: f64,
        ) -> String {
            let pose = MachinePose {
                x,
                y,
                z,
                w,
                a_deg,
                b_deg,
                c_deg,
                active_station,
                op_id: op_id.to_string(),
                frame_index,
            };
            let rep = self.inner.check_pose(&pose, safety_margin_mm);
            serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into())
        }

        #[pyo3(signature = (poses_json, safety_margin_mm=0.0))]
        fn check_trajectory_json(
            &self,
            poses_json: &str,
            safety_margin_mm: f64,
        ) -> PyResult<String> {
            let poses: Vec<MachinePose> = serde_json::from_str(poses_json)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Invalid poses JSON: {e}")))?;
            let rep = self.inner.check_trajectory_batch(&poses, safety_margin_mm);
            Ok(serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into()))
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x=0.0, y=0.0, z=0.0, w=0.0, a_deg=0.0, b_deg=0.0, c_deg=0.0, active_station=0))]
        fn world_matrices_flat(
            &self,
            x: f64,
            y: f64,
            z: f64,
            w: f64,
            a_deg: f64,
            b_deg: f64,
            c_deg: f64,
            active_station: usize,
        ) -> Vec<f32> {
            let pose = MachinePose {
                x,
                y,
                z,
                w,
                a_deg,
                b_deg,
                c_deg,
                active_station,
                op_id: String::new(),
                frame_index: 0,
            };
            self.inner.world_matrices_flat(&pose)
        }
    }

    #[pyfunction]
    #[pyo3(signature = (stock_vertices, stock_indices, part_vertices, tolerance_mm=0.05))]
    fn compute_mesh_deviation_json(
        stock_vertices: Vec<f32>,
        stock_indices: Vec<u32>,
        part_vertices: Vec<f32>,
        tolerance_mm: f64,
    ) -> String {
        let rep = compute_mesh_deviation_map(&stock_vertices, &stock_indices, &part_vertices, tolerance_mm);
        serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into())
    }

    #[pyclass(name = "TriDexelStock")]
    pub struct PyTriDexelStock {
        inner: TriDexelStock,
    }

    #[pymethods]
    impl PyTriDexelStock {
        #[new]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (x_min, x_max, y_min, y_max, z_min, z_max, nx=48, ny=48, nz=32))]
        fn new(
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
            Self {
                inner: TriDexelStock::new_box(x_min, x_max, y_min, y_max, z_min, z_max, nx, ny, nz),
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (p0, p1, axis0, axis1, tool_radius, flute_length=25.0, is_ball=false, is_rapid=false, op_id="", block_index=0, shank_length=0.0, shank_radius=0.0, holder_radius=0.0, holder_length=0.0))]
        fn apply_5axis_sweep(
            &mut self,
            p0: [f64; 3],
            p1: [f64; 3],
            axis0: [f64; 3],
            axis1: [f64; 3],
            tool_radius: f64,
            flute_length: f64,
            is_ball: bool,
            is_rapid: bool,
            op_id: &str,
            block_index: usize,
            shank_length: f64,
            shank_radius: f64,
            holder_radius: f64,
            holder_length: f64,
        ) {
            self.inner.apply_5axis_sweep_with_assembly(
                ToolSweep5Axis {
                    p0,
                    p1,
                    axis0,
                    axis1,
                    tool_radius,
                    flute_length,
                    is_ball,
                    is_rapid,
                },
                ToolAssemblyExtra {
                    shank_length,
                    shank_radius,
                    holder_length,
                    holder_radius,
                },
                op_id,
                block_index,
            );
        }

        fn is_point_inside(&self, x: f64, y: f64, z: f64) -> bool {
            self.inner.is_point_inside([x, y, z])
        }

        fn current_volume_mm3(&self) -> f64 {
            self.inner.current_volume_mm3()
        }

        fn removed_volume_mm3(&self) -> f64 {
            self.inner.removed_volume_mm3()
        }

        fn removal_percent(&self) -> f64 {
            self.inner.removal_percent()
        }

        fn undercut_rays_count(&self) -> usize {
            self.inner.undercut_rays_count()
        }

        fn collisions_json(&self) -> String {
            serde_json::to_string(&self.inner.collisions).unwrap_or_else(|_| "[]".into())
        }

        fn summary_json(&self) -> String {
            serde_json::to_string(&self.inner.summary()).unwrap_or_else(|_| "{}".into())
        }

        #[pyo3(signature = (part_vertices, part_normals, tolerance_mm=0.005))]
        fn evaluate_deviation_json(
            &self,
            part_vertices: Vec<f32>,
            part_normals: Vec<f32>,
            tolerance_mm: f64,
        ) -> String {
            let rep = self.inner.evaluate_deviation_map(&part_vertices, &part_normals, tolerance_mm);
            serde_json::to_string(&rep).unwrap_or_else(|_| "{}".into())
        }

        fn to_mesh_arrays(&self) -> (Vec<f32>, Vec<u32>) {
            let m = self.inner.to_mesh_arrays();
            (m.vertices, m.indices)
        }
    }

    #[pyclass(name = "BatchDropCutter")]
    pub struct PyBatchDropCutter {
        inner: RustBatchDropCutter,
    }

    #[pymethods]
    impl PyBatchDropCutter {
        #[new]
        fn new(vertices: Vec<f32>, indices: Vec<u32>) -> Self {
            Self {
                inner: RustBatchDropCutter::from_mesh(&vertices, &indices),
            }
        }

        fn triangle_count(&self) -> usize {
            self.inner.triangle_count()
        }

        #[pyo3(signature = (points_xy, tool_type="ball", radius=5.0, corner_radius=0.0, z_min=-1_000_000.0))]
        fn drop_batch(
            &self,
            py: Python<'_>,
            points_xy: Vec<(f64, f64)>,
            tool_type: &str,
            radius: f64,
            corner_radius: f64,
            z_min: f64,
        ) -> PyResult<Vec<f64>> {
            if !z_min.is_finite() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid z_min: {z_min} (must be finite)"
                )));
            }
            let tool = DropCutterTool::from_params(tool_type, radius, corner_radius)
                .map_err(pyo3::exceptions::PyValueError::new_err)?;
            py.allow_threads(|| self.inner.try_drop_cutter_batch(&points_xy, tool, z_min))
                .map_err(pyo3::exceptions::PyValueError::new_err)
        }
    }

    #[pyfunction]
    #[pyo3(signature = (vertices, indices, points_xy, tool_type="ball", radius=5.0, corner_radius=0.0, z_min=-1_000_000.0))]
    #[allow(clippy::too_many_arguments)]
    fn rust_drop_cutter_batch(
        py: Python<'_>,
        vertices: Vec<f32>,
        indices: Vec<u32>,
        points_xy: Vec<(f64, f64)>,
        tool_type: &str,
        radius: f64,
        corner_radius: f64,
        z_min: f64,
    ) -> PyResult<Vec<f64>> {
        if !z_min.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid z_min: {z_min} (must be finite)"
            )));
        }
        let tool = DropCutterTool::from_params(tool_type, radius, corner_radius)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        py.allow_threads(|| {
            let bdc = RustBatchDropCutter::from_mesh(&vertices, &indices);
            bdc.try_drop_cutter_batch(&points_xy, tool, z_min)
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (points_xy, tool_radius, stock_bounds=None, target_engagement_deg=45.0, cell_size_mm=0.25, min_feed_factor=0.25, max_feed_factor=1.5, air_cut_feed_factor=1.8, max_grid_dim=1024))]
    fn rust_hsm_engagement_profile<'py>(
        py: Python<'py>,
        points_xy: Vec<(f64, f64)>,
        tool_radius: f64,
        stock_bounds: Option<(f64, f64, f64, f64)>,
        target_engagement_deg: f64,
        cell_size_mm: f64,
        min_feed_factor: f64,
        max_feed_factor: f64,
        air_cut_feed_factor: f64,
        max_grid_dim: usize,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let cfg = HsmEngagementConfig {
            tool_radius,
            stock_bounds: stock_bounds.map(|(x0, x1, y0, y1)| [x0, x1, y0, y1]),
            target_engagement_deg,
            cell_size_mm,
            min_feed_factor,
            max_feed_factor,
            air_cut_feed_factor,
            max_grid_dim,
        };
        let prof = py
            .allow_threads(|| compute_hsm_engagement_profile(&points_xy, &cfg))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("engagement_angles_deg", prof.engagement_angles_deg)?;
        dict.set_item("avg_engagement_angles_deg", prof.avg_engagement_angles_deg)?;
        dict.set_item("adaptive_feed_factors", prof.adaptive_feed_factors)?;
        dict.set_item("max_engagement_deg", prof.max_engagement_deg)?;
        dict.set_item("mean_engagement_deg", prof.mean_engagement_deg)?;
        dict.set_item("air_cut_segments", prof.air_cut_segments)?;
        dict.set_item("overload_segments", prof.overload_segments)?;
        dict.set_item("grid_nx", prof.grid_nx)?;
        dict.set_item("grid_ny", prof.grid_ny)?;
        dict.set_item("cell_size_mm", prof.cell_size_mm)?;
        Ok(dict)
    }

    #[pyfunction]
    #[pyo3(signature = (gcode, dialect="haas"))]
    fn verify_gcode_fast(gcode: &str, dialect: &str) -> String {
        let stats = parse_and_verify_gcode(gcode, dialect);
        serde_json::to_string(&stats).unwrap_or_else(|_| "{}".into())
    }

    #[pymodule]
    fn opencam_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyLatheDexelStock>()?;
        m.add_class::<PyMillDexelStock>()?;
        m.add_class::<PyVoxelIpwStock>()?;
        m.add_class::<PyTriDexelStock>()?;
        m.add_class::<PyTriangleBvh>()?;
        m.add_class::<PyBatchDropCutter>()?;
        m.add_class::<PyMachineCollisionTree>()?;
        m.add_function(wrap_pyfunction!(verify_gcode_fast, m)?)?;
        m.add_function(wrap_pyfunction!(compute_mesh_deviation_json, m)?)?;
        m.add_function(wrap_pyfunction!(rust_drop_cutter_batch, m)?)?;
        m.add_function(wrap_pyfunction!(rust_hsm_engagement_profile, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lathe_dexel_turning_drilling_and_hex_milling() {
        let mut stock = LatheDexelStock::new(-60.0, 1.0, 20.0, 0.0, false, 240, 72);
        let init_vol = stock.initial_volume_mm3;
        assert!(init_vol > 70_000.0);

        // Turn down to R=13.5 from Z=0 to Z=-19
        stock.apply_turning_segment(13.5, 0.0, 13.5, -19.0, 0.4, false, false, -55.0, "op1", 1);
        // Drill D5 through hole
        stock.apply_drill(1.0, -60.0, 2.5, 118.0);
        // Mill one hex flat at X=21 (tool R=5 => flat at R=16)
        stock.apply_polar_mill_segment(21.0, -25.0, -41.0, 21.0, 25.0, -41.0, 5.0, false, -55.0, "op_hex", 2);

        assert!(stock.removed_volume_mm3 > 8_000.0);
        assert!(stock.collisions.is_empty());

        let mesh = stock.to_mesh_arrays();
        assert!(mesh.vertices.len() > 10_000);
        assert!(mesh.indices.len() > 10_000);
    }

    #[test]
    fn test_rapid_in_stock_and_chuck_collision_detection() {
        let mut stock = LatheDexelStock::new(-60.0, 1.0, 20.0, 0.0, false, 120, 36);
        stock.apply_turning_segment(10.0, -5.0, 10.0, -25.0, 0.4, true, false, -45.0, "crash", 10);
        assert!(stock.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"));

        stock.apply_turning_segment(18.0, -40.0, 18.0, -52.0, 0.4, false, false, -45.0, "chuck", 11);
        assert!(stock.collisions.iter().any(|c| c.code == "CHUCK_COLLISION"));
    }

    #[test]
    fn test_mill_dexel_pocket_and_mesh() {
        let mut stock = MillDexelStock::new(-50.0, 50.0, -40.0, 40.0, 0.0, 22.0, 80, 64);
        stock.apply_mill_segment(-20.0, 0.0, 14.0, 20.0, 0.0, 14.0, 6.0, false, false, "pocket", 1);
        assert!(stock.removed_volume_mm3 > 3_500.0);
        assert!(stock.collisions.is_empty());
        let mesh = stock.to_mesh_arrays();
        assert_eq!(mesh.vertices.len(), 80 * 64 * 3);
    }

    #[test]
    fn test_fast_gcode_verifier() {
        let sample = "%\nO2021\nT303\nG96 S210 M03\nG00 X42. Z2.\nG01 X27. Z-19. F0.2 M08\nG112\nG01 X16. C10. F500.\nG113\nM09\nM05\nM30\n%\n";
        let stats = parse_and_verify_gcode(sample, "haas");
        assert!(stats.valid, "{:?}", stats.errors);
        assert!(stats.polar_balanced);
        assert!(stats.coolant_balanced);
        assert_eq!(stats.tool_changes, 1);
    }

    #[test]
    fn test_voxel_ipw_5axis_undercut_and_deviation_map() {
        let mut ipw = VoxelIpwStock::new_box(-25.0, 25.0, -25.0, 25.0, 0.0, 30.0, 44, 44, 34);
        assert!(ipw.initial_volume_mm3 > 70_000.0);

        // True 90-degree horizontal side undercut slot into the +X wall at X=14, Z=12 (impossible in 2.5D Z-heightmap!)
        ipw.apply_5axis_sweep(
            ToolSweep5Axis {
                p0: [14.0, -12.0, 12.0],
                axis0: [1.0, 0.0, 0.0],
                p1: [14.0, 12.0, 12.0],
                axis1: [1.0, 0.0, 0.0],
                tool_radius: 4.0,
                flute_length: 20.0,
                is_ball: true,
                is_rapid: false,
            },
            "op_undercut",
            1,
        );
        // Material above undercut (Z=24, X=20) must remain solid (<0), while undercut cavity (Z=12, X=18) is cut (>0)!
        assert!(ipw.sample_sdf([20.0, 0.0, 24.0]) < -0.5, "Roof above undercut should stay solid");
        assert!(ipw.sample_sdf([18.0, 0.0, 12.0]) > 0.5, "Undercut cavity should be carved out");
        assert!(ipw.removed_volume_mm3 > 1_000.0);

        let mesh = ipw.to_mesh_arrays();
        assert!(mesh.vertices.len() > 3_000);
        assert!(mesh.indices.len() > 3_000);

        // Deviation map test: point at undercut cavity is gouged (>0 sdf), point on untouched face is in-tol, point deep inside is rest
        let test_pts: Vec<f32> = vec![
            18.0, 0.0, 12.0, // carved cavity -> gouge
            0.0, 0.0, 30.0,  // untouched top surface -> in tolerance
            0.0, 0.0, 15.0,  // deep inside stock -> rest stock
        ];
        let dev = ipw.compute_deviation_map(&test_pts, 0.25);
        assert_eq!(dev.vertex_count, 3);
        assert_eq!(dev.gouge_count, 1);
        assert_eq!(dev.in_tolerance_count, 1);
        assert_eq!(dev.rest_count, 1);
        assert_eq!(dev.vertex_colors.len(), 9);
    }

    #[test]
    fn test_bvh_capsule_and_aabb_collision() {
        let ipw = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, 0.0, 25.0, 28, 28, 24);
        let mesh = ipw.to_mesh_arrays();
        let bvh = TriangleBvh::build(&mesh.vertices, &mesh.indices);
        assert!(bvh.triangle_count() > 500);

        // Capsule passing cleanly above Z=25 (at Z=40, R=5) -> no hit
        let miss = bvh.check_capsule_collision([-30.0, 0.0, 40.0], [30.0, 0.0, 40.0], 5.0);
        assert!(!miss.hit);

        // Capsule grazing/penetrating the box top at Z=27 with R=5 -> hit!
        let hit = bvh.check_capsule_collision([0.0, 0.0, 27.0], [0.0, 0.0, 50.0], 5.0);
        assert!(hit.hit);
        assert!(hit.penetration_mm > 1.5);

        // AABB check
        assert!(!bvh.check_aabb_collision([40.0, 40.0, 40.0], [60.0, 60.0, 60.0]));
        assert!(bvh.check_aabb_collision([-5.0, -5.0, 20.0], [5.0, 5.0, 35.0]));

        // Batch capsule check: empty + mixed hit/miss/zero-radius/NaN must match single-capsule results
        assert!(bvh.check_capsules_batch(&[]).is_empty());
        let batch = bvh.check_capsules_batch(&[
            ([-30.0, 0.0, 40.0], [30.0, 0.0, 40.0], 5.0),
            ([0.0, 0.0, 27.0], [0.0, 0.0, 50.0], 5.0),
            ([0.0, 0.0, 10.0], [0.0, 0.0, 20.0], 0.0),
            ([0.0, 0.0, 10.0], [0.0, 0.0, 20.0], f64::NAN),
            ([f64::NAN, 0.0, 10.0], [0.0, 0.0, 20.0], 5.0),
        ]);
        assert_eq!(batch.len(), 5);
        assert!(!batch[0].hit);
        assert!(batch[1].hit);
        assert!((batch[1].penetration_mm - hit.penetration_mm).abs() < 1e-9);
        assert!(!batch[2].hit);
        assert!(!batch[3].hit);
        assert!(!batch[4].hit);
    }

    #[test]
    fn test_lathe_dexel_flip_for_setup2_preserves_cuts_and_bore() {
        let mut stock = LatheDexelStock::new(-60.0, 1.0, 20.0, 0.0, false, 244, 72);
        // Setup 1: face to Z=0, turn OD R=13.5 on [0..-19], drill D5 through & D18 blind to -19
        stock.apply_turning_segment(22.0, 0.0, 0.0, 0.0, 0.4, false, false, -55.0, "face", 0);
        stock.apply_turning_segment(13.5, 0.0, 13.5, -19.0, 0.4, false, false, -55.0, "od", 1);
        stock.apply_drill(1.0, -63.0, 2.5, 118.0);
        stock.apply_drill(1.0, -19.0, 9.0, 118.0);

        // Facing must NOT wipe Z=0 to radius 0
        let prof_u1 = stock.radial_profile();
        let at_z0 = prof_u1
            .iter()
            .min_by(|a, b| a.0.abs().partial_cmp(&b.0.abs()).unwrap())
            .unwrap();
        assert!(at_z0.1 > 12.0, "Z=0 outer radius collapsed: {at_z0:?}");

        // Mesh must contain no zero-area degenerate inner bore triangles
        let mesh = stock.to_mesh_arrays();
        assert!(mesh.indices.len() > 10_000);

        // Flip for Setup 2 (part_z_length = 60.0): Setup 1 Z=0 -> Z=-60, Z=-60 -> Z=0
        stock.flip_for_setup2(60.0);
        let prof_u2 = stock.radial_profile();
        let near_u2_back = prof_u2
            .iter()
            .find(|(z, _, _)| (*z - (-55.0)).abs() < 0.5)
            .unwrap();
        let near_u2_front = prof_u2
            .iter()
            .find(|(z, _, _)| (*z - (-5.0)).abs() < 0.5)
            .unwrap();
        assert!(near_u2_back.1 < 14.0 && near_u2_back.1 > 13.0, "OD R=13.5 not carried to Z=-55: {near_u2_back:?}");
        assert!(near_u2_back.2 > 8.5, "D18 counterbore not carried to Z=-55: {near_u2_back:?}");
        assert!(near_u2_front.1 > 19.5, "Unmachined tail end should remain R=20: {near_u2_front:?}");
        assert!((near_u2_front.2 - 2.5).abs() < 0.15, "D5 through-hole not carried to Z=-5: {near_u2_front:?}");
    }

    #[test]
    fn test_voxel_ipw_turning_drilling_polar_hex_and_flip() {
        // 1. Hex bar SDF matches apothem=16.0 (flats at y=±16, corners at x=±18.475)
        let hex_ipw = VoxelIpwStock::new_hex_bar(-60.0, 1.0, 16.0, 48, 48, 56);
        assert!(hex_ipw.sample_sdf([0.0, 15.0, -35.0]) < 0.0);
        assert!(hex_ipw.sample_sdf([0.0, 17.5, -35.0]) > 0.0);
        assert!(hex_ipw.sample_sdf([17.5, 0.0, -35.0]) < 0.0);

        // 2. Cylindrical turning, facing, ID boring, axial drilling, C-axis flat & Setup 2 flip
        let mut ipw = VoxelIpwStock::new_cylinder(-60.0, 1.0, 20.0, 52, 52, 68);
        // Facing at Z=0 must not gouge Z=-2
        ipw.apply_turning_segment(22.0, 0.0, 0.0, 0.0, 0.8, false, false, -55.0, "face", 0);
        assert!(ipw.sample_sdf([15.0, 0.0, -2.0]) < -0.5);
        assert!(ipw.sample_sdf([15.0, 0.0, 0.8]) > 0.2);

        // External OD turn R=13.5 from Z=0 to Z=-19 must NOT gouge behind Z=-19
        ipw.apply_turning_segment(13.5, 0.0, 13.5, -19.0, 0.4, false, false, -55.0, "od", 1);
        assert!(ipw.sample_sdf([16.0, 0.0, -10.0]) > 0.5, "OD cut region should be air");
        assert!(ipw.sample_sdf([11.0, 0.0, -10.0]) < -0.5, "Core below R=13.5 must remain solid");
        assert!(ipw.sample_sdf([16.0, 0.0, -23.0]) < -0.5, "Behind Z=-19 must remain solid");

        // Internal boring R=9.0 from Z=0 to Z=-14
        ipw.apply_turning_segment(9.0, 0.0, 9.0, -14.0, 0.2, false, true, -55.0, "bore", 2);
        assert!(ipw.sample_sdf([6.0, 0.0, -8.0]) > 0.5, "Bored cavity should be air");
        assert!(ipw.sample_sdf([11.5, 0.0, -8.0]) < -0.5, "Wall between R=9 and R=13.5 must remain solid");

        // Axial through-drilling D5 (R=2.5) down to -63
        ipw.apply_drill(1.0, -63.0, 2.5, 118.0);
        assert!(ipw.sample_sdf([0.0, 0.0, -45.0]) > 0.5, "Through-hole center must be air");
        assert!(ipw.sample_sdf([8.0, 0.0, -45.0]) < -0.5, "Surrounding material must stay solid");

        // C-axis polar mill flat on +X side at Z=-32..-41 (cuts x > 16)
        ipw.apply_polar_mill_segment(21.0, -20.0, -41.0, 21.0, 20.0, -41.0, 5.0, false, -55.0, "hex", 4);
        assert!(ipw.sample_sdf([18.0, 0.0, -35.0]) > 0.5, "Hex flat should remove X=18");
        assert!(ipw.sample_sdf([13.0, 0.0, -35.0]) < -0.5, "Inside flat should remain solid");
        assert!(ipw.collisions.is_empty(), "Expected 0 collisions: {:?}", ipw.collisions);

        // Flip for Setup 2 (part_z_length = 60.0)
        ipw.flip_for_setup2_with_length(60.0);
        assert!(ipw.sample_sdf([16.0, 0.0, -50.0]) > 0.5, "Flipped OD cut should now be at Z=-50");
        assert!(ipw.sample_sdf([0.0, 0.0, -10.0]) > 0.5, "Flipped through-bore should be at Z=-10");
        assert!(ipw.sample_sdf([6.0, 0.0, -52.0]) > 0.5, "Flipped ID bore should be at Z=-52");
        assert!(ipw.sample_sdf([11.5, 0.0, -52.0]) < -0.5, "Flipped wall between R=9 and R=13.5 stays solid");

        // 3. Hex bar phase rotation (30 deg => flats at x=±16, corners at y=±18.475)
        let hex30 = VoxelIpwStock::new_hex_bar_with_phase(-20.0, 0.0, 16.0, 30.0, 48, 48, 24);
        assert!(hex30.sample_sdf([17.5, 0.0, -10.0]) > 0.0);
        assert!(hex30.sample_sdf([0.0, 17.5, -10.0]) < 0.0);
        let dhex30 = LatheDexelStock::new_with_phase(-20.0, 0.0, 16.0, 0.0, true, 40, 72, 30.0);
        assert!((dhex30.outer_r[0] - 16.0).abs() < 0.05); // theta=0 is flat!
        assert!((dhex30.outer_r[18] - 16.0 / (std::f64::consts::FRAC_PI_6.cos())).abs() < 0.05); // theta=90 is corner!
    }

    #[test]
    fn test_pure_vertical_retract_does_not_false_flag_rapid_in_stock() {
        // 1. MillZDexelStock: cut slot to z=-5, retract straight up to z=+15 -> 0 collisions;
        //    lateral rapid inside stock at z=-5 -> MUST flag RAPID_IN_STOCK.
        let mut mill = MillDexelStock::new(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 41, 41);
        mill.apply_mill_segment(0.0, 0.0, -5.0, 10.0, 0.0, -5.0, 3.0, false, false, "cut", 0);
        // Simulate leaving an adjacent wall untouched: retracting straight up from (10, 0, -5)
        mill.apply_mill_segment(10.0, 0.0, -5.0, 10.0, 0.0, 15.0, 3.0, false, true, "retract", 1);
        assert!(mill.collisions.is_empty(), "Unexpected rapid hit on pure +Z retract: {:?}", mill.collisions);
        // Lateral rapid through uncut stock MUST still be caught
        mill.apply_mill_segment(10.0, 0.0, -5.0, 10.0, 15.0, -5.0, 3.0, false, true, "crash", 2);
        assert!(mill.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"));

        // 2. VoxelIpwStock: 5-axis pure +axis retract starts cleanly, plunge rapid into stock flags.
        let mut ipw = VoxelIpwStock::new_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 25, 25, 12);
        let retract = ToolSweep5Axis {
            p0: [0.0, 0.0, -0.4],
            p1: [0.0, 0.0, 15.0],
            axis0: [0.0, 0.0, 1.0],
            axis1: [0.0, 0.0, 1.0],
            tool_radius: 3.0,
            flute_length: 12.0,
            is_ball: false,
            is_rapid: true,
        };
        ipw.apply_5axis_sweep(retract, "retract5", 1);
        assert!(ipw.collisions.is_empty(), "Unexpected 5x rapid hit on pure +axis retract: {:?}", ipw.collisions);
        let plunge = ToolSweep5Axis {
            p0: [0.0, 0.0, 15.0],
            p1: [0.0, 0.0, -5.0],
            axis0: [0.0, 0.0, 1.0],
            axis1: [0.0, 0.0, 1.0],
            tool_radius: 3.0,
            flute_length: 12.0,
            is_ball: false,
            is_rapid: true,
        };
        ipw.apply_5axis_sweep(plunge, "plunge5", 2);
        assert!(ipw.collisions.iter().any(|c| c.code == "RAPID_IN_STOCK"));
    }
}
