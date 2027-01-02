//! Native HTTP REST + JSON-RPC 2.0 MCP server powered by `axum` + `serde` (0% Python).

use axum::body::Bytes;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::dxf::{extract_closed_contours, parse_dxf, write_dxf_r2010};
use crate::model::{PlanAndPostRequest, ReleaseGateStatus, SimulateGCodeRequest};
use crate::offset2d::Polygon2D;
use crate::step_pipeline::{
    cad_to_gcode, decode_base64_clean, step_to_gcode, CadNodeSpec, CadToGcodeRequest,
    StepToGcodeOptions,
};
use crate::{list_controllers, plan_and_post, simulate_gcode, ENGINE_NAME, ENGINE_VERSION};

/// Build the Axum router exposing all OpenCAM v2.0 REST and MCP endpoints.
pub fn build_router() -> Router {
    Router::new()
        .route("/api/health", get(handle_health))
        .route("/api/v2/plan_and_post", post(handle_plan_and_post))
        .route("/api/v2/step_to_gcode", post(handle_step_to_gcode))
        .route("/api/v2/cad_to_gcode", post(handle_cad_to_gcode))
        .route("/api/v2/simulate", post(handle_simulate))
        .route("/api/v2/dxf/contours", post(handle_dxf_contours))
        .route("/mcp", post(handle_mcp))
}

async fn handle_health() -> Json<Value> {
    Json(json!({
        "status": "ok",
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "python_required": false,
        "openbrep_enabled": true,
        "controllers": list_controllers(),
    }))
}

async fn handle_plan_and_post(Json(req): Json<PlanAndPostRequest>) -> Response {
    match plan_and_post(&req) {
        Ok(resp) => {
            let code = if resp.release_gate == ReleaseGateStatus::Fail && !resp.draft_allowed {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::OK
            };
            (code, Json(resp)).into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "engine": ENGINE_NAME,
                "python_required": false,
                "release_gate": "FAIL",
                "gcode": "",
                "error": err,
            })),
        )
            .into_response(),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct StepToGcodeJsonRequest {
    #[serde(default)]
    pub step_base64: Option<String>,
    #[serde(default)]
    pub step_text: Option<String>,
    #[serde(default = "default_ctrl_fanuc")]
    pub controller: String,
    #[serde(default)]
    pub options: StepToGcodeOptions,
    #[serde(default)]
    pub allow_draft: Option<bool>,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub tool_diameter_mm: Option<f64>,
    #[serde(default)]
    pub force_mode: Option<String>,
}

fn default_ctrl_fanuc() -> String {
    "fanuc".to_string()
}

fn parse_query_param(uri: &Uri, key: &str) -> Option<String> {
    let q = uri.query()?;
    for pair in q.split('&') {
        let mut it = pair.splitn(2, '=');
        let k = it.next().unwrap_or("");
        let v = it.next().unwrap_or("");
        if k.eq_ignore_ascii_case(key) && !v.is_empty() {
            return Some(v.to_string());
        }
    }
    None
}

/// `POST /api/v2/step_to_gcode`: accepts either raw STEP bytes (`?controller=fanuc&...`) or
/// JSON `{ step_base64 | step_text, controller, options }` -> returns verified G-code + AFR +
/// 3D mesh preview + Setup Sheet (HTTP 422 & `gcode=""` on any ReleaseGate FAIL without `allow_draft`).
async fn handle_step_to_gcode(uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let looks_json = content_type.contains("application/json")
        || body
            .iter()
            .find(|b| !b.is_ascii_whitespace())
            .map(|&b| b == b'{')
            .unwrap_or(false);

    let (step_bytes, controller, options) = if looks_json {
        let req: StepToGcodeJsonRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "engine": ENGINE_NAME,
                        "python_required": false,
                        "release_gate": "FAIL",
                        "gcode": "",
                        "error": format!("Invalid step_to_gcode JSON: {e}"),
                    })),
                )
                    .into_response();
            }
        };
        let bytes = if let Some(ref b64) = req.step_base64 {
            match decode_base64_clean(b64) {
                Ok(b) => b,
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "engine": ENGINE_NAME,
                            "python_required": false,
                            "release_gate": "FAIL",
                            "gcode": "",
                            "error": format!("Invalid step_base64: {e}"),
                        })),
                    )
                        .into_response();
                }
            }
        } else if let Some(ref txt) = req.step_text {
            txt.as_bytes().to_vec()
        } else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "engine": ENGINE_NAME,
                    "python_required": false,
                    "release_gate": "FAIL",
                    "gcode": "",
                    "error": "Provide 'step_base64' or 'step_text' in JSON payload, or POST raw STEP bytes",
                })),
            )
                .into_response();
        };
        let mut opts = req.options;
        if let Some(ad) = req.allow_draft {
            opts.allow_draft = ad;
        }
        if let Some(mat) = req.material {
            opts.material = mat;
        }
        if let Some(td) = req.tool_diameter_mm {
            opts.tool_diameter_mm = Some(td);
        }
        if let Some(fm) = req.force_mode {
            opts.force_mode = fm;
        }
        (bytes, req.controller, opts)
    } else {
        let ctrl = parse_query_param(&uri, "controller").unwrap_or_else(|| "fanuc".to_string());
        let mut opts = StepToGcodeOptions::default();
        if let Some(ad) = parse_query_param(&uri, "allow_draft") {
            opts.allow_draft = matches!(ad.to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }
        if let Some(mat) = parse_query_param(&uri, "material") {
            opts.material = mat;
        }
        if let Some(fm) = parse_query_param(&uri, "force_mode") {
            opts.force_mode = fm;
        }
        if let Some(td) = parse_query_param(&uri, "tool_diameter_mm").and_then(|s| s.parse().ok()) {
            opts.tool_diameter_mm = Some(td);
        }
        (body.to_vec(), ctrl, opts)
    };

    match step_to_gcode(&step_bytes, &controller, &options) {
        Ok(resp) => {
            let code = if resp.release_gate == ReleaseGateStatus::Fail && !resp.draft_allowed {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::OK
            };
            (code, Json(resp)).into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "engine": ENGINE_NAME,
                "python_required": false,
                "release_gate": "FAIL",
                "gcode": "",
                "error": err,
            })),
        )
            .into_response(),
    }
}

/// `POST /api/v2/cad_to_gcode`: evaluate parametric 3D CAD via `openbrep` (`box`, `cylinder`,
/// `extrude`, `revolve`, `boolean_cut`, `fillet`, ...) and run end-to-end CAM + `ReleaseGate`.
async fn handle_cad_to_gcode(Json(raw): Json<Value>) -> Response {
    let req: Result<CadToGcodeRequest, String> = if raw.get("cad").is_some() {
        serde_json::from_value(raw).map_err(|e| format!("Invalid CadToGcodeRequest: {e}"))
    } else {
        let controller = raw
            .get("controller")
            .and_then(|v| v.as_str())
            .unwrap_or("fanuc")
            .to_string();
        let include_step_text = raw
            .get("include_step_text")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let options: StepToGcodeOptions = raw
            .get("options")
            .cloned()
            .map(|v| serde_json::from_value(v).unwrap_or_default())
            .unwrap_or_default();
        serde_json::from_value::<CadNodeSpec>(raw)
            .map_err(|e| format!("Invalid CadNodeSpec: {e}"))
            .map(|cad| CadToGcodeRequest {
                cad,
                controller,
                options,
                include_step_text,
            })
    };

    let req = match req {
        Ok(r) => r,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "engine": ENGINE_NAME,
                    "python_required": false,
                    "release_gate": "FAIL",
                    "gcode": "",
                    "error": err,
                })),
            )
                .into_response();
        }
    };

    match cad_to_gcode(&req) {
        Ok(resp) => {
            let code = if resp.release_gate == ReleaseGateStatus::Fail && !resp.draft_allowed {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::OK
            };
            (code, Json(resp)).into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "engine": ENGINE_NAME,
                "python_required": false,
                "release_gate": "FAIL",
                "gcode": "",
                "error": err,
            })),
        )
            .into_response(),
    }
}

async fn handle_simulate(Json(req): Json<SimulateGCodeRequest>) -> Response {
    match simulate_gcode(&req) {
        Ok(resp) => {
            let code = if resp.release_gate == ReleaseGateStatus::Fail {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::OK
            };
            (code, Json(resp)).into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "engine": ENGINE_NAME,
                "python_required": false,
                "release_gate": "FAIL",
                "error": err,
            })),
        )
            .into_response(),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DxfContoursRequest {
    #[serde(default)]
    pub dxf_text: Option<String>,
    #[serde(default)]
    pub contours: Option<Vec<Polygon2D>>,
    #[serde(default = "default_dxf_chord")]
    pub chord_tol_mm: f64,
    #[serde(default = "default_dxf_stitch")]
    pub stitch_tol_mm: f64,
    #[serde(default)]
    pub emit_dxf: bool,
}

fn default_dxf_chord() -> f64 {
    0.002
}
fn default_dxf_stitch() -> f64 {
    0.05
}

#[derive(Debug, Clone, Serialize)]
pub struct DxfContoursResponse {
    pub engine: String,
    pub entity_count: usize,
    pub contour_count: usize,
    pub contours: Vec<Polygon2D>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dxf_r2010: Option<String>,
}

async fn handle_dxf_contours(Json(req): Json<DxfContoursRequest>) -> Response {
    if let Some(ref text) = req.dxf_text {
        match parse_dxf(text) {
            Ok(doc) => {
                let entity_count = doc.entities.len();
                let contours = extract_closed_contours(&doc, req.chord_tol_mm, req.stitch_tol_mm);
                let dxf_r2010 = if req.emit_dxf {
                    Some(write_dxf_r2010(&contours, &[]))
                } else {
                    None
                };
                return (
                    StatusCode::OK,
                    Json(DxfContoursResponse {
                        engine: ENGINE_NAME.to_string(),
                        entity_count,
                        contour_count: contours.len(),
                        contours,
                        dxf_r2010,
                    }),
                )
                    .into_response();
            }
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response();
            }
        }
    }

    if let Some(contours) = req.contours {
        let dxf_out = write_dxf_r2010(&contours, &[]);
        return (
            StatusCode::OK,
            Json(DxfContoursResponse {
                engine: ENGINE_NAME.to_string(),
                entity_count: contours.len(),
                contour_count: contours.len(),
                contours,
                dxf_r2010: Some(dxf_out),
            }),
        )
            .into_response();
    }

    (
        StatusCode::BAD_REQUEST,
        Json(json!({ "error": "Provide either 'dxf_text' or 'contours'" })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    #[serde(default)]
    id: Value,
    method: String,
    #[serde(default)]
    params: Value,
}

async fn handle_mcp(Json(rpc): Json<JsonRpcRequest>) -> Json<Value> {
    if rpc.jsonrpc != "2.0" {
        return Json(json!({
            "jsonrpc": "2.0",
            "id": rpc.id,
            "error": { "code": -32600, "message": "Invalid JSON-RPC version; expected 2.0" }
        }));
    }

    match rpc.method.as_str() {
        "initialize" => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc.id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": ENGINE_NAME,
                    "version": ENGINE_VERSION
                }
            }
        })),
        "notifications/initialized" | "ping" => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc.id,
            "result": {}
        })),
        "tools/list" => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc.id,
            "result": {
                "tools": [
                    {
                        "name": "opencam_list_controllers",
                        "description": "List all 9 industrial CNC controllers supported by OpenCAM v2.0 Pure Rust.",
                        "inputSchema": { "type": "object", "properties": {} }
                    },
                    {
                        "name": "cam_v2_step_to_gcode",
                        "description": "End-to-end Pure Rust STEP -> openbrep AFR -> auto-CAM -> 9 CNC posts -> fail-closed ReleaseGate (0% Python).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "step_base64": { "type": "string" },
                                "step_text": { "type": "string" },
                                "controller": { "type": "string" },
                                "options": { "type": "object" }
                            }
                        }
                    },
                    {
                        "name": "cam_v2_cad_to_gcode",
                        "description": "End-to-end Pure Rust parametric 3D CAD (openbrep) -> CAM -> 9 CNC posts -> fail-closed ReleaseGate.",
                        "inputSchema": { "type": "object", "required": ["cad"] }
                    },
                    {
                        "name": "opencam_plan_and_post",
                        "description": "Plan CAM toolpath, post-process to CNC G-code, and verify through fail-closed ReleaseGate.",
                        "inputSchema": { "type": "object", "required": ["controller", "operation"] }
                    },
                    {
                        "name": "opencam_simulate_gcode",
                        "description": "Backplot and verify CNC G-code via opencam-sim BVH/Dexel ReleaseGate.",
                        "inputSchema": { "type": "object", "required": ["gcode"] }
                    },
                    {
                        "name": "opencam_dxf_contours",
                        "description": "Parse ASCII DXF R2010 into closed 2D contours or export contours to DXF R2010.",
                        "inputSchema": { "type": "object" }
                    }
                ]
            }
        })),
        "tools/call" => {
            let tool_name = rpc
                .params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = rpc
                .params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            let payload = match tool_name {
                "opencam_list_controllers" => Ok(json!({
                    "engine": ENGINE_NAME,
                    "python_required": false,
                    "controllers": list_controllers()
                })),
                "cam_v2_step_to_gcode" => serde_json::from_value::<StepToGcodeJsonRequest>(args)
                    .map_err(|e| format!("Invalid cam_v2_step_to_gcode args: {e}"))
                    .and_then(|req| {
                        let bytes = if let Some(ref b64) = req.step_base64 {
                            decode_base64_clean(b64)?
                        } else if let Some(ref txt) = req.step_text {
                            txt.as_bytes().to_vec()
                        } else {
                            return Err("Provide 'step_base64' or 'step_text'".to_string());
                        };
                        let mut opts = req.options;
                        if let Some(ad) = req.allow_draft {
                            opts.allow_draft = ad;
                        }
                        if let Some(mat) = req.material {
                            opts.material = mat;
                        }
                        if let Some(td) = req.tool_diameter_mm {
                            opts.tool_diameter_mm = Some(td);
                        }
                        if let Some(fm) = req.force_mode {
                            opts.force_mode = fm;
                        }
                        step_to_gcode(&bytes, &req.controller, &opts)
                    })
                    .and_then(|resp| serde_json::to_value(resp).map_err(|e| e.to_string())),
                "cam_v2_cad_to_gcode" => serde_json::from_value::<CadToGcodeRequest>(args)
                    .map_err(|e| format!("Invalid cam_v2_cad_to_gcode args: {e}"))
                    .and_then(|r| cad_to_gcode(&r))
                    .and_then(|resp| serde_json::to_value(resp).map_err(|e| e.to_string())),
                "opencam_plan_and_post" => {
                    serde_json::from_value::<PlanAndPostRequest>(args)
                        .map_err(|e| format!("Invalid plan_and_post args: {e}"))
                        .and_then(|r| plan_and_post(&r))
                        .and_then(|resp| serde_json::to_value(resp).map_err(|e| e.to_string()))
                }
                "opencam_simulate_gcode" => {
                    serde_json::from_value::<SimulateGCodeRequest>(args)
                        .map_err(|e| format!("Invalid simulate_gcode args: {e}"))
                        .and_then(|r| simulate_gcode(&r))
                        .and_then(|resp| serde_json::to_value(resp).map_err(|e| e.to_string()))
                }
                "opencam_dxf_contours" => {
                    serde_json::from_value::<DxfContoursRequest>(args)
                        .map_err(|e| format!("Invalid dxf_contours args: {e}"))
                        .and_then(|r| {
                            if let Some(ref txt) = r.dxf_text {
                                let doc = parse_dxf(txt)?;
                                let contours = extract_closed_contours(
                                    &doc,
                                    r.chord_tol_mm,
                                    r.stitch_tol_mm,
                                );
                                Ok(json!({
                                    "entity_count": doc.entities.len(),
                                    "contour_count": contours.len(),
                                    "contours": contours
                                }))
                            } else if let Some(contours) = r.contours {
                                let dxf_r2010 = write_dxf_r2010(&contours, &[]);
                                Ok(json!({
                                    "contour_count": contours.len(),
                                    "dxf_r2010": dxf_r2010
                                }))
                            } else {
                                Err("Provide 'dxf_text' or 'contours'".to_string())
                            }
                        })
                }
                other => {
                    return Json(json!({
                        "jsonrpc": "2.0",
                        "id": rpc.id,
                        "error": { "code": -32601, "message": format!("Unknown MCP tool '{other}'") }
                    }));
                }
            };

            match payload {
                Ok(val) => Json(json!({
                    "jsonrpc": "2.0",
                    "id": rpc.id,
                    "result": {
                        "content": [{ "type": "text", "text": val.to_string() }],
                        "structuredContent": val,
                        "isError": false
                    }
                })),
                Err(err) => Json(json!({
                    "jsonrpc": "2.0",
                    "id": rpc.id,
                    "result": {
                        "content": [{ "type": "text", "text": err }],
                        "isError": true
                    }
                })),
            }
        }
        other => Json(json!({
            "jsonrpc": "2.0",
            "id": rpc.id,
            "error": { "code": -32601, "message": format!("Method not found: '{other}'") }
        })),
    }
}
