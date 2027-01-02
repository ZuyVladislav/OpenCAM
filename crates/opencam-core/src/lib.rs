#![forbid(unsafe_code)]
//! OpenCAM v2.0 Pure Rust + WebAssembly CAM Kernel (`opencam-core`, 0% Python).
//!
//! Architecture layers:
//! - `model`: Domain models, CLData, 9 controllers, strategy & simulation contracts
//! - `brep`: Pluggable `BrepLoader` trait (1-line integration slot for `crates/openbrep`) + STL/OBJ/JSON/parametric meshes
//! - `offset2d`: Pure Rust 2D polygon offsets, boolean cleanup, concentric/trochoidal pockets, helical/ramp entry, 2D nesting
//! - `dxf`: Pure Rust ASCII DXF R2010 reader/writer with closed contour stitching
//! - `strategies`: 2.5D/3X milling (`RustBatchDropCutter`, `RustHsmEngagement`), turning (non-bypassable boring bar check), 5-axis kinematics & rewind
//! - `posts`: All 9 industrial CNC postprocessors with injection guards, G93->G94 reset, and adaptive arc discretization
//! - `gate`: Mandatory fail-closed `ReleaseGate` verifying final emitted G-code via `opencam-sim`
//! - `setup_sheet`: GOST-compliant HTML & JSON setup sheet generator
//! - `wasm` (feature `wasm`): Browser WebAssembly exports
//! - `server` (feature `server`): Native `axum` HTTP REST + JSON-RPC 2.0 MCP server

pub mod brep;
pub mod dxf;
pub mod gate;
pub mod model;
pub mod offset2d;
pub mod posts;
pub mod setup_sheet;
pub mod step_pipeline;
pub mod strategies;

#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(feature = "server")]
pub mod server;

pub use step_pipeline::{
    cad_to_gcode, step_to_gcode, step_to_gcode_multi, CadToGcodeRequest, StepToGcodeOptions,
    StepToGcodeResult,
};

use crate::gate::verify_final_gcode;
use crate::model::{
    ClProgram, ControllerInfo, ControllerKind, PlanAndPostRequest, PlanAndPostResponse,
    ReleaseGateStatus, SimulateGCodeRequest, SimulateGCodeResponse,
};
use crate::setup_sheet::build_setup_sheet;

pub const ENGINE_NAME: &str = "opencam-core-rust";
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// List all 9 built-in CNC controllers.
pub fn list_controllers() -> Vec<ControllerInfo> {
    posts::list_controllers()
}

/// Plan toolpath, emit G-code for the target controller, and run mandatory fail-closed `ReleaseGate`.
pub fn plan_and_post(req: &PlanAndPostRequest) -> Result<PlanAndPostResponse, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let ctrl = ControllerKind::parse_loose(&req.controller)?;
    posts::validate_post_options(&req.post_options)?;

    let op = strategies::plan_operation(
        &req.operation,
        &req.tool,
        &req.stock,
        &req.machine,
        req.part_mesh.as_ref(),
    )?;

    let upstream_fails = op.fail_reasons.clone();
    let upstream_warnings = op.warnings.clone();
    let hsm_profile = op.hsm_profile.clone();

    let program = ClProgram {
        program_number: req.post_options.program_number,
        setup_name: req.post_options.setup_name.clone(),
        wcs_code: req.post_options.wcs_code.clone(),
        operations: vec![op],
    };

    let emitted_gcode = posts::post_process(ctrl, &program, &req.machine, &req.post_options)?;

    // ALWAYS verify the final generated G-code text before issuing PASS!
    let (gate_report, _backplot) = verify_final_gcode(
        &emitted_gcode,
        ctrl,
        &req.machine,
        &req.tool,
        &req.stock,
        req.part_mesh.as_ref(),
        req.fixture_mesh.as_ref(),
        req.turning_target_profile_rz.as_deref(),
        req.gouge_tolerance_mm,
        &upstream_fails,
        &upstream_warnings,
    );

    let (sheet_doc, sheet_html) =
        build_setup_sheet(&program, ctrl, &req.machine, &req.stock, &gate_report);
    let sheet_json = serde_json::to_value(&sheet_doc).unwrap_or(serde_json::Value::Null);

    // Fail-closed contract: suppress G-code on FAIL unless `allow_draft: true` is explicitly set.
    let final_gcode = if gate_report.status == ReleaseGateStatus::Fail && !req.allow_draft {
        String::new()
    } else {
        emitted_gcode
    };

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    Ok(PlanAndPostResponse {
        engine: ENGINE_NAME.to_string(),
        python_required: false,
        controller: ctrl.key().to_string(),
        release_gate: gate_report.status,
        draft_allowed: req.allow_draft,
        gcode: final_gcode,
        warnings: gate_report.warnings.clone(),
        gate_report,
        hsm_profile,
        setup_sheet_json: sheet_json,
        setup_sheet_html: sheet_html,
        elapsed_ms,
    })
}

/// Simulate and verify arbitrary G-code text via `opencam-sim` + fail-closed `ReleaseGate`.
pub fn simulate_gcode(req: &SimulateGCodeRequest) -> Result<SimulateGCodeResponse, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let ctrl = ControllerKind::parse_loose(&req.controller)?;
    let (gate_report, backplot) = verify_final_gcode(
        &req.gcode,
        ctrl,
        &req.machine,
        &req.tool,
        &req.stock,
        req.part_mesh.as_ref(),
        req.fixture_mesh.as_ref(),
        req.turning_target_profile_rz.as_deref(),
        req.gouge_tolerance_mm,
        &[],
        &[],
    );

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0.0;

    Ok(SimulateGCodeResponse {
        engine: ENGINE_NAME.to_string(),
        python_required: false,
        controller: ctrl.key().to_string(),
        release_gate: gate_report.status,
        gate_report,
        backplot_segments: backplot.segments.len(),
        bounding_box_min: backplot.bbox_min,
        bounding_box_max: backplot.bbox_max,
        elapsed_ms,
    })
}
