//! WebAssembly (`wasm-bindgen`) bindings for instant serverless browser STEP viewing + AFR.

use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::afr::{recognize_features, AfrReport};
use crate::step_model::{BRepModel, StepModelSummary};
use crate::tessellate::{tessellate_model, TessellationOptions, TessellationResult};

/// Combined browser payload returned by `parse_and_tessellate_step_wasm`.
#[derive(Debug, Serialize)]
pub struct WasmStepPayload {
    pub summary: StepModelSummary,
    pub tessellation: TessellationResult,
    pub afr: AfrReport,
}

/// Parse a STEP byte buffer in the browser, tessellate all B-Rep faces & edges, and run AFR.
#[wasm_bindgen]
pub fn parse_and_tessellate_step_wasm(
    step_bytes: &[u8],
    deflection_mm: f64,
) -> Result<JsValue, JsValue> {
    let model = BRepModel::from_step_bytes(step_bytes)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let summary = model.summary();
    let opts = TessellationOptions {
        deflection_mm: if deflection_mm.is_finite() && deflection_mm > 0.0 {
            deflection_mm
        } else {
            0.1
        },
        extract_edges: true,
        ..TessellationOptions::default()
    };
    let tessellation = tessellate_model(&model, opts);
    let afr = recognize_features(&model, &tessellation);
    let payload = WasmStepPayload {
        summary,
        tessellation,
        afr,
    };
    serde_wasm_bindgen::to_value(&payload).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Parse STEP bytes and return only lightweight metadata summary (no tessellation).
#[wasm_bindgen]
pub fn inspect_step_summary_wasm(step_bytes: &[u8]) -> Result<JsValue, JsValue> {
    let model = BRepModel::from_step_bytes(step_bytes)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_wasm_bindgen::to_value(&model.summary()).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Parse STEP bytes and run Automatic Feature Recognition (AFR) in WebAssembly.
#[wasm_bindgen]
pub fn recognize_features_wasm(step_bytes: &[u8], deflection_mm: f64) -> Result<JsValue, JsValue> {
    let model = BRepModel::from_step_bytes(step_bytes)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let opts = TessellationOptions {
        deflection_mm: if deflection_mm.is_finite() && deflection_mm > 0.0 {
            deflection_mm
        } else {
            0.1
        },
        extract_edges: false,
        ..TessellationOptions::default()
    };
    let tess = tessellate_model(&model, opts);
    let afr = recognize_features(&model, &tess);
    serde_wasm_bindgen::to_value(&afr).map_err(|e| JsValue::from_str(&e.to_string()))
}
