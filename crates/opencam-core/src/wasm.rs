//! Browser WebAssembly exports (`--target wasm32-unknown-unknown --features wasm`).
//!
//! Enables full 9-controller G-code generation and `opencam-sim` verification directly inside
//! a browser with zero backend server and zero Python dependencies.

use serde_json::json;
use wasm_bindgen::prelude::*;

use crate::model::{PlanAndPostRequest, SimulateGCodeRequest};
use crate::{list_controllers, plan_and_post, simulate_gcode};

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
