//! Browser WebAssembly exports (`--target wasm32-unknown-unknown --features wasm`).
//!
//! Enables full `openbrep` + `opencam-sim` + `opencam-core` end-to-end CAD/STEP -> 9-controller
//! G-code generation & fail-closed `ReleaseGate` verification directly inside a browser
//! with zero backend server and zero Python dependencies.

use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::model::{PlanAndPostRequest, SimulateGCodeRequest};
use crate::step_pipeline::{
    cad_to_gcode, step_to_gcode, CadNodeSpec, CadToGcodeRequest, StepToGcodeOptions,
};
use crate::{list_controllers, plan_and_post, simulate_gcode};

/// End-to-end serverless browser CAM: raw STEP bytes -> `openbrep` AFR -> auto-CAM ->
/// 9 CNC postprocessors -> mandatory fail-closed `ReleaseGate`.
#[wasm_bindgen]
pub fn step_to_gcode_wasm(
    step_bytes: &[u8],
    controller: &str,
    opts_json: &str,
) -> Result<JsValue, JsValue> {
    let options: StepToGcodeOptions = if opts_json.trim().is_empty() {
        StepToGcodeOptions::default()
    } else {
        serde_json::from_str(opts_json)
            .map_err(|e| JsValue::from_str(&format!("Invalid opts_json: {e}")))?
    };
    let result =
        step_to_gcode(step_bytes, controller, &options).map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&result).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// End-to-end serverless browser Parametric 3D CAD (`openbrep`) -> CAM -> 9 CNC postprocessors ->
/// mandatory fail-closed `ReleaseGate`.
///
/// Accepts either a bare `CadNodeSpec` JSON (`{"op":"boolean_cut", ...}`) or a full
/// `CadToGcodeRequest` JSON (`{"cad": {...}, "options": {...}}`).
#[wasm_bindgen]
pub fn cad_to_gcode_wasm(cad_json: &str, controller: &str) -> Result<JsValue, JsValue> {
    let raw: serde_json::Value = serde_json::from_str(cad_json)
        .map_err(|e| JsValue::from_str(&format!("Invalid cad_json: {e}")))?;
    let req: CadToGcodeRequest = if raw.get("cad").is_some() {
        let mut r: CadToGcodeRequest = serde_json::from_value(raw)
            .map_err(|e| JsValue::from_str(&format!("Invalid CadToGcodeRequest: {e}")))?;
        if !controller.trim().is_empty() {
            r.controller = controller.to_string();
        }
        r
    } else {
        let cad: CadNodeSpec = serde_json::from_value(raw)
            .map_err(|e| JsValue::from_str(&format!("Invalid CadNodeSpec: {e}")))?;
        CadToGcodeRequest {
            cad,
            controller: if controller.trim().is_empty() {
                "fanuc".to_string()
            } else {
                controller.to_string()
            },
            options: StepToGcodeOptions::default(),
            include_step_text: true,
        }
    };
    let result = cad_to_gcode(&req).map_err(|e| JsValue::from_str(&e))?;
    serde_wasm_bindgen::to_value(&result).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Plan toolpath, post-process for any of the 9 CNC controllers, and run fail-closed ReleaseGate.
#[wasm_bindgen]
pub fn plan_and_post_wasm(req_json: &str) -> String {
    let req: PlanAndPostRequest = match serde_json::from_str(req_json) {
        Ok(r) => r,
        Err(e) => {
            return json!({
                "engine": crate::ENGINE_NAME,
                "python_required": false,
                "release_gate": "FAIL",
                "gcode": "",
                "error": format!("Invalid request JSON: {e}")
            })
            .to_string();
        }
    };

    match plan_and_post(&req) {
        Ok(resp) => serde_json::to_string(&resp).unwrap_or_else(|e| {
            json!({"release_gate": "FAIL", "gcode": "", "error": e.to_string()}).to_string()
        }),
        Err(e) => json!({
            "engine": crate::ENGINE_NAME,
            "python_required": false,
            "release_gate": "FAIL",
            "gcode": "",
            "error": e
        })
        .to_string(),
    }
}

/// Backplot and verify arbitrary G-code directly in WebAssembly via `opencam-sim`.
#[wasm_bindgen]
pub fn simulate_gcode_wasm(req_json: &str) -> String {
    let req: SimulateGCodeRequest = match serde_json::from_str(req_json) {
        Ok(r) => r,
        Err(e) => {
            return json!({
                "engine": crate::ENGINE_NAME,
                "python_required": false,
                "release_gate": "FAIL",
                "error": format!("Invalid request JSON: {e}")
            })
            .to_string();
        }
    };

    match simulate_gcode(&req) {
        Ok(resp) => serde_json::to_string(&resp).unwrap_or_else(|e| {
            json!({"release_gate": "FAIL", "error": e.to_string()}).to_string()
        }),
        Err(e) => json!({
            "engine": crate::ENGINE_NAME,
            "python_required": false,
            "release_gate": "FAIL",
            "error": e
        })
        .to_string(),
    }
}

/// Return JSON array of all 9 built-in CNC controllers supported by OpenCAM v2.0 Rust/WASM.
#[wasm_bindgen]
pub fn list_controllers_wasm() -> String {
    serde_json::to_string(&list_controllers()).unwrap_or_else(|_| "[]".to_string())
}
