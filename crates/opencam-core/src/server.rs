//! Native HTTP REST + JSON-RPC 2.0 MCP server powered by `axum` + `serde` (0% Python).

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::dxf::{extract_closed_contours, parse_dxf, write_dxf_r2010};
use crate::model::{
    PlanAndPostRequest, ReleaseGateStatus, SimulateGCodeRequest,
};
use crate::offset2d::Polygon2D;
use crate::{list_controllers, plan_and_post, simulate_gcode, ENGINE_NAME, ENGINE_VERSION};

/// Build the Axum router exposing all OpenCAM v2.0 REST and MCP endpoints.
pub fn build_router() -> Router {
    Router::new()
        .route("/api/health", get(handle_health))
        .route("/api/v2/plan_and_post", post(handle_plan_and_post))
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
