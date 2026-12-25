//! OpenCAM Rust Simulation Engine (`opencam-sim`)
//!
//! Provides both a pure Rust library API (for CLI/Tauri/WASM) and optional PyO3 Python bindings
//! (`--features python`) for high-speed 3D Dexel material removal, collision detection, and G-code verification.

pub mod dexel;
pub mod gcode;
#[cfg(any(target_arch = "wasm32", feature = "wasm"))]
pub mod wasm;

pub use dexel::{CollisionEvent, LatheDexelStock, MeshData, MillDexelStock};
pub use gcode::{parse_and_verify_gcode, FastGCodeStats};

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
        #[pyo3(signature = (z_min, z_max, stock_radius, inner_radius=0.0, is_hex_bar=false, n_z=320, n_theta=72))]
        fn new(
            z_min: f64,
            z_max: f64,
            stock_radius: f64,
            inner_radius: f64,
            is_hex_bar: bool,
            n_z: usize,
            n_theta: usize,
        ) -> Self {
            Self {
                inner: LatheDexelStock::new(
                    z_min,
                    z_max,
                    stock_radius,
                    inner_radius,
                    is_hex_bar,
                    n_z,
                    n_theta,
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
        m.add_function(wrap_pyfunction!(verify_gcode_fast, m)?)?;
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
}
