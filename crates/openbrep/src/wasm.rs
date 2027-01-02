//! WebAssembly (`wasm-bindgen`) bindings for serverless in-browser 3D B-Rep CAD, Booleans,
//! Fillets/Chamfers, Hole Capping, STEP AP214 Export, STEP Doctor, Tessellation, and AFR.

use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::afr::{recognize_features, AfrReport};
use crate::boolean::{boolean_cut, boolean_intersect, boolean_union};
use crate::cad::{
    compound, extrude, make_box, make_cone, make_cylinder, make_sphere, make_torus,
    revolve_polyline, BRepSolid, Contour2D, Sketch2D, SolidSummary,
};
use crate::doctor::{diagnose_step, heal_step, StepHealOptions};
use crate::fillet::{chamfer_edges, fillet_edges, EdgeSelector};
use crate::hole_cap::{cap_holes_solid, cap_holes_step, HoleCapOptions, HoleCapReport};
use crate::math::{Frame3D, Vec2, Vec3};
use crate::step_model::{BRepModel, StepModelSummary};
use crate::step_writer::export_solid_to_step;
use crate::tessellate::{tessellate_model, TessellationOptions, TessellationResult};

/// Combined browser payload returned by `parse_and_tessellate_step_wasm`.
#[derive(Debug, Serialize)]
pub struct WasmStepPayload {
    pub summary: StepModelSummary,
    pub tessellation: TessellationResult,
    pub afr: AfrReport,
}

/// Combined browser payload returned by CAD / Boolean / Fillet / Cap operations.
#[derive(Debug, Serialize)]
pub struct WasmCadPayload {
    pub summary: SolidSummary,
    pub tessellation: TessellationResult,
    pub afr: AfrReport,
    pub step_text: String,
}

#[derive(Debug, Serialize)]
pub struct WasmHoleCapPayload {
    pub report: HoleCapReport,
    pub step_text: String,
}

#[derive(Debug, Serialize)]
pub struct WasmHealPayload {
    pub status: String,
    pub before: crate::doctor::StepHealthMetrics,
    pub after: crate::doctor::StepHealthMetrics,
    pub actions_applied: Vec<String>,
    pub issues_found: Vec<String>,
    pub healed_step_text: Option<String>,
}

fn solid_to_wasm_payload(solid: &BRepSolid, deflection_mm: f64) -> Result<JsValue, JsValue> {
    let defl = if deflection_mm.is_finite() && deflection_mm > 0.0 {
        deflection_mm
    } else {
        0.1
    };
    let summary = solid.summary();
    let tessellation = solid.tessellate(defl, true);
    let afr = solid.recognize_features(defl);
    let step_text =
        export_solid_to_step(solid).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let payload = WasmCadPayload {
        summary,
        tessellation,
        afr,
        step_text,
    };
    serde_wasm_bindgen::to_value(&payload).map_err(|e| JsValue::from_str(&e.to_string()))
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

/// Declarative JSON CAD expression tree evaluated directly in WebAssembly.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WasmCadNode {
    Box {
        sx: f64,
        sy: f64,
        sz: f64,
        origin: Option<[f64; 3]>,
        axis: Option<[f64; 3]>,
    },
    Cylinder {
        radius: f64,
        height: f64,
        origin: Option<[f64; 3]>,
        axis: Option<[f64; 3]>,
    },
    Cone {
        r_bottom: f64,
        r_top: f64,
        height: f64,
        origin: Option<[f64; 3]>,
        axis: Option<[f64; 3]>,
    },
    Sphere {
        radius: f64,
        origin: Option<[f64; 3]>,
    },
    Torus {
        major_radius: f64,
        minor_radius: f64,
        origin: Option<[f64; 3]>,
        axis: Option<[f64; 3]>,
    },
    Extrude {
        outer: WasmContour2D,
        #[serde(default)]
        holes: Vec<WasmContour2D>,
        height: f64,
        #[serde(default = "default_one")]
        direction_sign: f64,
        #[serde(default)]
        symmetric: bool,
        #[serde(default)]
        z_offset: f64,
    },
    Revolve {
        profile_rz: Vec<[f64; 2]>,
        #[serde(default = "default_360")]
        angle_deg: f64,
        origin: Option<[f64; 3]>,
        axis: Option<[f64; 3]>,
    },
    Translate {
        target: Box<WasmCadNode>,
        dx: f64,
        dy: f64,
        dz: f64,
    },
    Rotate {
        target: Box<WasmCadNode>,
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        angle_deg: f64,
    },
    Scale {
        target: Box<WasmCadNode>,
        factor: f64,
    },
    Union {
        a: Box<WasmCadNode>,
        b: Box<WasmCadNode>,
    },
    Cut {
        a: Box<WasmCadNode>,
        b: Box<WasmCadNode>,
    },
    Intersect {
        a: Box<WasmCadNode>,
        b: Box<WasmCadNode>,
    },
    Chamfer {
        target: Box<WasmCadNode>,
        d1: f64,
        d2: Option<f64>,
        #[serde(default = "default_all")]
        edge_filter: String,
    },
    Fillet {
        target: Box<WasmCadNode>,
        radius: f64,
        #[serde(default = "default_all")]
        edge_filter: String,
    },
    CapHoles {
        target: Box<WasmCadNode>,
        #[serde(default = "default_80")]
        max_diameter_mm: f64,
        #[serde(default = "default_half")]
        cap_thickness_mm: f64,
        #[serde(default)]
        z_only: bool,
    },
    Compound {
        items: Vec<WasmCadNode>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WasmContour2D {
    Rect {
        cx: f64,
        cy: f64,
        width: f64,
        height: f64,
        #[serde(default)]
        corner_fillet: f64,
        #[serde(default)]
        corner_chamfer: f64,
    },
    Circle {
        cx: f64,
        cy: f64,
        radius: f64,
    },
    Slot {
        cx: f64,
        cy: f64,
        width: f64,
        height: f64,
    },
    Polygon {
        cx: f64,
        cy: f64,
        radius: f64,
        sides: usize,
    },
    Polyline {
        points: Vec<[f64; 2]>,
    },
}

fn default_one() -> f64 {
    1.0
}
fn default_360() -> f64 {
    360.0
}
fn default_all() -> String {
    "all".to_owned()
}
fn default_80() -> f64 {
    80.0
}
fn default_half() -> f64 {
    0.5
}

fn wasm_frame(origin: Option<[f64; 3]>, axis: Option<[f64; 3]>) -> Frame3D {
    let o = origin.map_or(Vec3::ZERO, |a| Vec3::new(a[0], a[1], a[2]));
    let z = axis.map(|a| Vec3::new(a[0], a[1], a[2]));
    Frame3D::from_axes(o, z, None)
}

fn eval_contour(c: &WasmContour2D) -> crate::error::Result<Contour2D> {
    match *c {
        WasmContour2D::Rect {
            cx,
            cy,
            width,
            height,
            corner_fillet,
            corner_chamfer,
        } => Contour2D::rectangle(cx, cy, width, height, corner_fillet, corner_chamfer),
        WasmContour2D::Circle { cx, cy, radius } => Contour2D::circle(cx, cy, radius),
        WasmContour2D::Slot {
            cx,
            cy,
            width,
            height,
        } => Contour2D::slot(cx, cy, width, height),
        WasmContour2D::Polygon {
            cx,
            cy,
            radius,
            sides,
        } => Contour2D::regular_polygon(cx, cy, radius, sides),
        WasmContour2D::Polyline { ref points } => {
            let pts: Vec<Vec2> = points.iter().map(|p| Vec2::new(p[0], p[1])).collect();
            Contour2D::from_points(&pts)
        }
    }
}

fn eval_cad_node(node: &WasmCadNode) -> crate::error::Result<BRepSolid> {
    match node {
        WasmCadNode::Box {
            sx,
            sy,
            sz,
            origin,
            axis,
        } => make_box(*sx, *sy, *sz, wasm_frame(*origin, *axis)),
        WasmCadNode::Cylinder {
            radius,
            height,
            origin,
            axis,
        } => make_cylinder(*radius, *height, wasm_frame(*origin, *axis)),
        WasmCadNode::Cone {
            r_bottom,
            r_top,
            height,
            origin,
            axis,
        } => make_cone(*r_bottom, *r_top, *height, wasm_frame(*origin, *axis)),
        WasmCadNode::Sphere { radius, origin } => make_sphere(*radius, wasm_frame(*origin, None)),
        WasmCadNode::Torus {
            major_radius,
            minor_radius,
            origin,
            axis,
        } => make_torus(*major_radius, *minor_radius, wasm_frame(*origin, *axis)),
        WasmCadNode::Extrude {
            outer,
            holes,
            height,
            direction_sign,
            symmetric,
            z_offset,
        } => {
            let mut sk = Sketch2D::on_xy(*z_offset, eval_contour(outer)?);
            for h in holes {
                sk.add_hole(eval_contour(h)?);
            }
            extrude(&sk, *height, *direction_sign, *symmetric)
        }
        WasmCadNode::Revolve {
            profile_rz,
            angle_deg,
            origin,
            axis,
        } => revolve_polyline(profile_rz, *angle_deg, wasm_frame(*origin, *axis)),
        WasmCadNode::Translate { target, dx, dy, dz } => {
            Ok(eval_cad_node(target)?.translate(*dx, *dy, *dz))
        }
        WasmCadNode::Rotate {
            target,
            axis_origin,
            axis_dir,
            angle_deg,
        } => eval_cad_node(target)?.rotate(
            Vec3::new(axis_origin[0], axis_origin[1], axis_origin[2]),
            Vec3::new(axis_dir[0], axis_dir[1], axis_dir[2]),
            *angle_deg,
        ),
        WasmCadNode::Scale { target, factor } => eval_cad_node(target)?.scale(*factor),
        WasmCadNode::Union { a, b } => boolean_union(&eval_cad_node(a)?, &eval_cad_node(b)?),
        WasmCadNode::Cut { a, b } => boolean_cut(&eval_cad_node(a)?, &eval_cad_node(b)?),
        WasmCadNode::Intersect { a, b } => boolean_intersect(&eval_cad_node(a)?, &eval_cad_node(b)?),
        WasmCadNode::Chamfer {
            target,
            d1,
            d2,
            edge_filter,
        } => {
            let sel = EdgeSelector::from_filter_str(edge_filter)?;
            chamfer_edges(&eval_cad_node(target)?, *d1, d2.unwrap_or(*d1), &sel)
        }
        WasmCadNode::Fillet {
            target,
            radius,
            edge_filter,
        } => {
            let sel = EdgeSelector::from_filter_str(edge_filter)?;
            fillet_edges(&eval_cad_node(target)?, *radius, &sel)
        }
        WasmCadNode::CapHoles {
            target,
            max_diameter_mm,
            cap_thickness_mm,
            z_only,
        } => {
            let opts = HoleCapOptions {
                max_diameter_mm: *max_diameter_mm,
                cap_thickness_mm: *cap_thickness_mm,
                z_only: *z_only,
                ..HoleCapOptions::default()
            };
            let (capped, _) = cap_holes_solid(&eval_cad_node(target)?, &opts)?;
            Ok(capped)
        }
        WasmCadNode::Compound { items } => {
            let mut solids = Vec::with_capacity(items.len());
            for it in items {
                solids.push(eval_cad_node(it)?);
            }
            compound(solids, "Compound")
        }
    }
}

/// Evaluate a declarative JSON 3D CAD + Boolean + Fillet/Chamfer tree directly in the browser,
/// returning `{ summary, tessellation, afr, step_text }`.
#[wasm_bindgen]
pub fn build_cad_scene_wasm(recipe_json: &str, deflection_mm: f64) -> Result<JsValue, JsValue> {
    let node: WasmCadNode = serde_json::from_str(recipe_json)
        .map_err(|e| JsValue::from_str(&format!("invalid CAD JSON: {e}")))?;
    let solid = eval_cad_node(&node).map_err(|e| JsValue::from_str(&e.to_string()))?;
    solid_to_wasm_payload(&solid, deflection_mm)
}

/// Perform a 3D Boolean (`"union" | "cut" | "intersect"`) on two STEP byte buffers in WebAssembly.
#[wasm_bindgen]
pub fn boolean_steps_wasm(
    step_a: &[u8],
    step_b: &[u8],
    op: &str,
    deflection_mm: f64,
) -> Result<JsValue, JsValue> {
    let ma = BRepModel::from_step_bytes(step_a).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mb = BRepModel::from_step_bytes(step_b).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let sa = BRepSolid::from_brep_model("A", &ma);
    let sb = BRepSolid::from_brep_model("B", &mb);
    let res = match op.trim().to_ascii_lowercase().as_str() {
        "union" | "fuse" => boolean_union(&sa, &sb),
        "cut" | "difference" => boolean_cut(&sa, &sb),
        "intersect" | "common" => boolean_intersect(&sa, &sb),
        other => {
            return Err(JsValue::from_str(&format!(
                "unsupported boolean op '{other}'; expected union|cut|intersect"
            )))
        }
    }
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    solid_to_wasm_payload(&res, deflection_mm)
}

/// Detect and cap internal holes on a STEP buffer directly in WebAssembly.
#[wasm_bindgen]
pub fn cap_holes_step_wasm(
    step_bytes: &[u8],
    max_diameter_mm: f64,
    cap_thickness_mm: f64,
    z_only: bool,
) -> Result<JsValue, JsValue> {
    let opts = HoleCapOptions {
        max_diameter_mm,
        cap_thickness_mm,
        z_only,
        ..HoleCapOptions::default()
    };
    let (bytes, report) =
        cap_holes_step(step_bytes, &opts).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let step_text = String::from_utf8(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_wasm_bindgen::to_value(&WasmHoleCapPayload { report, step_text })
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Run read-only STEP Doctor diagnostics in WebAssembly.
#[wasm_bindgen]
pub fn diagnose_step_wasm(step_bytes: &[u8]) -> Result<JsValue, JsValue> {
    let diag = diagnose_step(step_bytes);
    serde_wasm_bindgen::to_value(&diag).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Run STEP Doctor healing in WebAssembly and return metrics, actions, and cleaned STEP AP214 text.
#[wasm_bindgen]
pub fn heal_step_wasm(step_bytes: &[u8], extrude_wireframe_mm: f64) -> Result<JsValue, JsValue> {
    let opts = StepHealOptions {
        extrude_wireframe_mm,
        ..StepHealOptions::default()
    };
    let rep = heal_step(step_bytes, &opts).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let healed_step_text = rep
        .healed_step_bytes
        .and_then(|b| String::from_utf8(b).ok());
    serde_wasm_bindgen::to_value(&WasmHealPayload {
        status: rep.status,
        before: rep.before,
        after: rep.after,
        actions_applied: rep.actions_applied,
        issues_found: rep.issues_found,
        healed_step_text,
    })
    .map_err(|e| JsValue::from_str(&e.to_string()))
}
