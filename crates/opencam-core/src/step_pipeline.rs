//! End-to-End Pure Rust `STEP -> G-code` & `Parametric CAD -> G-code` Pipeline (`0%` Python, `0%` C++).
//!
//! Pipeline stages (100% Pure Rust, native + `wasm32-unknown-unknown`):
//! 1. `openbrep`: Parse STEP AP203/214/242 (with automatic `heal_step` fallback) or evaluate
//!    parametric 3D B-Rep CAD (`box`, `cylinder`, `extrude`, `revolve`, `boolean_cut`, `fillet`, ...),
//!    tessellate into vertices/normals/indices/face_ids/edges, and run Automatic Feature Recognition (AFR).
//! 2. WCS Setup Alignment:
//!    - `rotational` parts (for turning-capable controllers): align detected `turning_axis` to `+Z`,
//!      place front face at `Z = 0`, extract guaranteed-envelope `profile_rz`, build cylindrical stock.
//!    - `prismatic` / `freeform` parts (and all parts on milling-only Heidenhain TNC): center XY at
//!      `(0, 0)`, place top face at `Z = 0`, shift all AFR features & part mesh consistently.
//! 3. Auto-CAM Planner (`opencam-core`):
//!    - Turning: Facing + `G71` / `CYCLE95` / `G85` / NC-210 Roughing + Finishing + OD Grooving +
//!      Axial Drilling + ID Boring (with non-bypassable `check_boring_bar_clearance`).
//!    - Milling 3X: Face Milling + 2.5D Outer Profile + AFR Pocket (`RustHsmEngagement`) +
//!      3D Surface `Raster3D` (`RustBatchDropCutter`) + AFR Drilling (`G81`/`G83`, accessibility-verified).
//! 4. Post-process via any of the 9 built-in Pure Rust CNC postprocessors (with injection guards,
//!    adaptive arc tolerance `<= 0.002 mm`, and `G93 -> G94` reset).
//! 5. Mandatory multi-tool fail-closed `ReleaseGate` on the **final emitted G-code text**:
//!    syntax + modal checks, 1st/single-block check, full-diameter `G81..G84`/`CYCLE81..84`/`CYCL DEF 200`,
//!    `TriangleBvh` 3D gouge check (milling) / `LatheDexelStock` profile gouge & chuck check (turning),
//!    and swept `G00` `0.02 mm` IPW stock verification.

use openbrep::{
    boolean_cut, boolean_intersect, boolean_union, chamfer_edges, compound,
    export_solid_to_step, extrude, fillet_edges, heal_step, make_box, make_cone, make_cylinder,
    make_sphere, make_torus, recognize_features, revolve_polyline, tessellate_model, AfrReport,
    BRepEdgePolyline, BRepModel, BRepSolid, Contour2D, EdgeSelector, Frame3D, PartType, Sketch2D,
    StepHealOptions, TessellationOptions, TessellationResult, TurningAxis, Vec2, Vec3,
};
use opencam_sim::bvh::MillSegmentQuery;
use opencam_sim::{DropCutterTool, RustBatchDropCutter, TriangleBvh};
use serde::{Deserialize, Serialize};

use crate::gate::{verify_final_gcode_with_tools, ParsedBackplot};
use crate::model::{
    ClBlock, ClMotion, ClOperation, ClProgram, ControllerKind, CutterComp, EntryMode,
    MachineConfig, MachineKind, PocketMode, PostOptions, ProfileSide, ReleaseGateReport,
    ReleaseGateStatus, StockSpec, StrategyRequest, ToolSpec, ToolType, TriMesh,
};
use crate::posts::{post_process, validate_post_options};
use crate::setup_sheet::build_setup_sheet;
use crate::strategies;
use crate::ENGINE_NAME;

// ============================================================================
// Public Request / Response Contracts
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepToGcodeOptions {
    #[serde(default = "default_material")]
    pub material: String,
    #[serde(default)]
    pub tool_diameter_mm: Option<f64>,
    #[serde(default = "default_deflection")]
    pub deflection_mm: f64,
    #[serde(default)]
    pub allow_draft: bool,
    #[serde(default = "default_true")]
    pub include_mesh_preview: bool,
    #[serde(default = "default_true")]
    pub include_edges: bool,
    #[serde(default = "default_gouge_tol")]
    pub gouge_tolerance_mm: f64,
    #[serde(default)]
    pub post_options: PostOptions,
    /// `"auto"` (default, driven by AFR), `"turning"`, or `"milling"`.
    #[serde(default = "default_auto")]
    pub force_mode: String,
}

fn default_material() -> String {
    "steel_45".to_string()
}
fn default_deflection() -> f64 {
    0.15
}
fn default_gouge_tol() -> f64 {
    0.02
}
fn default_auto() -> String {
    "auto".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for StepToGcodeOptions {
    fn default() -> Self {
        Self {
            material: default_material(),
            tool_diameter_mm: None,
            deflection_mm: default_deflection(),
            allow_draft: false,
            include_mesh_preview: true,
            include_edges: true,
            gouge_tolerance_mm: default_gouge_tol(),
            post_options: PostOptions::default(),
            force_mode: default_auto(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AfrSummary {
    pub part_type: String,
    pub is_rotational: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size_mm: [f64; 3],
    pub volume_mm3: f64,
    pub surface_area_mm2: f64,
    pub face_count: usize,
    pub holes_count: usize,
    pub pockets_count: usize,
    pub slots_count: usize,
    pub chamfers_count: usize,
    pub fillets_count: usize,
    pub turning_axis: Option<TurningAxis>,
    pub step_healed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshPreview {
    pub vertices: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    pub face_ids: Vec<u32>,
    pub triangle_count: usize,
    pub edge_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub edges: Vec<BRepEdgePolyline>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSummaryItem {
    pub number: u32,
    pub offset: u32,
    pub tool_type: ToolType,
    pub name: String,
    pub diameter_mm: f64,
    pub flute_length_mm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepToGcodeResult {
    pub engine: String,
    pub python_required: bool,
    pub controller: String,
    pub machining_mode: String,
    pub release_gate: ReleaseGateStatus,
    pub draft_allowed: bool,
    pub gcode: String,
    pub afr_summary: AfrSummary,
    pub setup_sheet_html: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mesh_preview: Option<MeshPreview>,
    pub cycle_time_sec: f64,
    pub tool_list: Vec<ToolSummaryItem>,
    pub operations: Vec<String>,
    pub collisions: usize,
    pub gouges: usize,
    pub gate_report: ReleaseGateReport,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exported_step_text: Option<String>,
    pub elapsed_ms: f64,
}

// ============================================================================
// Declarative Parametric CAD Tree (`cad_to_gcode`)
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum CadNodeSpec {
    Box {
        sx: f64,
        sy: f64,
        sz: f64,
        #[serde(default)]
        origin: Option<[f64; 3]>,
        #[serde(default)]
        axis: Option<[f64; 3]>,
    },
    Cylinder {
        radius: f64,
        height: f64,
        #[serde(default)]
        origin: Option<[f64; 3]>,
        #[serde(default)]
        axis: Option<[f64; 3]>,
    },
    Cone {
        r_bottom: f64,
        r_top: f64,
        height: f64,
        #[serde(default)]
        origin: Option<[f64; 3]>,
        #[serde(default)]
        axis: Option<[f64; 3]>,
    },
    Sphere {
        radius: f64,
        #[serde(default)]
        origin: Option<[f64; 3]>,
    },
    Torus {
        major_radius: f64,
        minor_radius: f64,
        #[serde(default)]
        origin: Option<[f64; 3]>,
        #[serde(default)]
        axis: Option<[f64; 3]>,
    },
    Extrude {
        outer: CadContour2D,
        #[serde(default)]
        holes: Vec<CadContour2D>,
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
        #[serde(default)]
        origin: Option<[f64; 3]>,
        #[serde(default)]
        axis: Option<[f64; 3]>,
    },
    Translate {
        target: Box<CadNodeSpec>,
        dx: f64,
        dy: f64,
        dz: f64,
    },
    Rotate {
        target: Box<CadNodeSpec>,
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        angle_deg: f64,
    },
    Scale {
        target: Box<CadNodeSpec>,
        factor: f64,
    },
    #[serde(alias = "boolean_union")]
    Union {
        a: Box<CadNodeSpec>,
        b: Box<CadNodeSpec>,
    },
    #[serde(alias = "boolean_cut")]
    Cut {
        a: Box<CadNodeSpec>,
        b: Box<CadNodeSpec>,
    },
    #[serde(alias = "boolean_intersect")]
    Intersect {
        a: Box<CadNodeSpec>,
        b: Box<CadNodeSpec>,
    },
    Chamfer {
        target: Box<CadNodeSpec>,
        d1: f64,
        #[serde(default)]
        d2: Option<f64>,
        #[serde(default = "default_all")]
        edge_filter: String,
    },
    Fillet {
        target: Box<CadNodeSpec>,
        radius: f64,
        #[serde(default = "default_all")]
        edge_filter: String,
    },
    Compound {
        items: Vec<CadNodeSpec>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CadContour2D {
    Rect {
        #[serde(default)]
        cx: f64,
        #[serde(default)]
        cy: f64,
        width: f64,
        height: f64,
        #[serde(default)]
        corner_fillet: f64,
        #[serde(default)]
        corner_chamfer: f64,
    },
    Circle {
        #[serde(default)]
        cx: f64,
        #[serde(default)]
        cy: f64,
        radius: f64,
    },
    Slot {
        #[serde(default)]
        cx: f64,
        #[serde(default)]
        cy: f64,
        width: f64,
        height: f64,
    },
    Polygon {
        #[serde(default)]
        cx: f64,
        #[serde(default)]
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
    "all".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct CadToGcodeRequest {
    pub cad: CadNodeSpec,
    #[serde(default = "default_ctrl")]
    pub controller: String,
    #[serde(default)]
    pub options: StepToGcodeOptions,
    #[serde(default)]
    pub include_step_text: bool,
}

fn default_ctrl() -> String {
    "fanuc".to_string()
}

// ============================================================================
// Pure Rust Base64 Decoder (Zero External Crate Dependencies)
// ============================================================================

/// Decode standard or URL-safe Base64 (ignoring ASCII whitespace) without `unsafe`.
pub fn decode_base64_clean(input: &str) -> Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        match b {
            b'A'..=b'Z' => vals.push(b - b'A'),
            b'a'..=b'z' => vals.push(b - b'a' + 26),
            b'0'..=b'9' => vals.push(b - b'0' + 52),
            b'+' | b'-' => vals.push(62),
            b'/' | b'_' => vals.push(63),
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => {}
            other => {
                return Err(format!("Invalid base64 byte: 0x{other:02x}"));
            }
        }
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0usize;
    while i + 4 <= vals.len() {
        let a = vals[i] as u32;
        let b = vals[i + 1] as u32;
        let c = vals[i + 2] as u32;
        let d = vals[i + 3] as u32;
        let triple = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((triple >> 16) & 0xFF) as u8);
        out.push(((triple >> 8) & 0xFF) as u8);
        out.push((triple & 0xFF) as u8);
        i += 4;
    }
    let rem = vals.len() - i;
    if rem == 2 {
        let a = vals[i] as u32;
        let b = vals[i + 1] as u32;
        let triple = (a << 18) | (b << 12);
        out.push(((triple >> 16) & 0xFF) as u8);
    } else if rem == 3 {
        let a = vals[i] as u32;
        let b = vals[i + 1] as u32;
        let c = vals[i + 2] as u32;
        let triple = (a << 18) | (b << 12) | (c << 6);
        out.push(((triple >> 16) & 0xFF) as u8);
        out.push(((triple >> 8) & 0xFF) as u8);
    } else if rem == 1 {
        return Err("Truncated base64 input (length mod 4 == 1)".to_string());
    }
    Ok(out)
}

// ============================================================================
// Material Cutting Data Lookup
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct CuttingRegime {
    mill_vc_m_min: f64,
    mill_fz_mm: f64,
    turn_vc_m_min: f64,
    turn_rough_feed: f64,
    turn_finish_feed: f64,
    drill_vc_m_min: f64,
    drill_feed_rev: f64,
}

fn regime_for_material(mat: &str) -> CuttingRegime {
    match mat.trim().to_ascii_lowercase().as_str() {
        "aluminum" | "al" | "aluminum_6061" | "al6061" | "d16t" | "amg6" => CuttingRegime {
            mill_vc_m_min: 280.0,
            mill_fz_mm: 0.06,
            turn_vc_m_min: 320.0,
            turn_rough_feed: 0.28,
            turn_finish_feed: 0.14,
            drill_vc_m_min: 110.0,
            drill_feed_rev: 0.14,
        },
        "brass" | "ls59" | "bronze" => CuttingRegime {
            mill_vc_m_min: 220.0,
            mill_fz_mm: 0.05,
            turn_vc_m_min: 240.0,
            turn_rough_feed: 0.25,
            turn_finish_feed: 0.12,
            drill_vc_m_min: 90.0,
            drill_feed_rev: 0.12,
        },
        "stainless" | "stainless_304" | "304" | "316l" | "12x18h10t" => CuttingRegime {
            mill_vc_m_min: 95.0,
            mill_fz_mm: 0.035,
            turn_vc_m_min: 130.0,
            turn_rough_feed: 0.18,
            turn_finish_feed: 0.09,
            drill_vc_m_min: 35.0,
            drill_feed_rev: 0.08,
        },
        "titanium" | "ti6al4v" | "vt6" => CuttingRegime {
            mill_vc_m_min: 55.0,
            mill_fz_mm: 0.03,
            turn_vc_m_min: 65.0,
            turn_rough_feed: 0.14,
            turn_finish_feed: 0.07,
            drill_vc_m_min: 22.0,
            drill_feed_rev: 0.06,
        },
        // Default: medium carbon steel (Steel 45 / AISI 1045 / 40X)
        _ => CuttingRegime {
            mill_vc_m_min: 150.0,
            mill_fz_mm: 0.045,
            turn_vc_m_min: 190.0,
            turn_rough_feed: 0.24,
            turn_finish_feed: 0.11,
            drill_vc_m_min: 55.0,
            drill_feed_rev: 0.10,
        },
    }
}

fn rpm_from_vc(vc_m_min: f64, diameter_mm: f64, max_rpm: u32) -> u32 {
    let raw = (1000.0 * vc_m_min) / (std::f64::consts::PI * diameter_mm.max(1.0));
    (raw.round() as u32).clamp(300, max_rpm.max(1000))
}

// ============================================================================
// Main Entry Points: `step_to_gcode` & `cad_to_gcode`
// ============================================================================

/// End-to-end Pure Rust `STEP -> openbrep -> AFR -> CAM -> 9 Posts -> Fail-Closed ReleaseGate`.
pub fn step_to_gcode(
    step_bytes: &[u8],
    controller: &str,
    options: &StepToGcodeOptions,
) -> Result<StepToGcodeResult, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    if step_bytes.is_empty() {
        return Err("STEP buffer is empty".to_string());
    }
    let ctrl = ControllerKind::parse_loose(controller)?;
    validate_post_options(&options.post_options)?;

    // 1. Parse STEP via pure-Rust openbrep (with automatic heal_step fallback)
    let (model, step_healed) = parse_step_with_heal(step_bytes)?;
    let (tess, afr) = tessellate_and_analyze(&model, options)?;

    #[allow(unused_mut)]
    let mut res = run_model_pipeline(
        &tess,
        &afr,
        step_healed,
        ctrl,
        options,
        None,
    )?;

    #[cfg(not(target_arch = "wasm32"))]
    {
        res.elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    }
    Ok(res)
}

/// Parse STEP once and run CAM + postprocessing + fail-closed `ReleaseGate` across multiple controllers.
///
/// Ideal for batch multi-controller verification (e.g. 100 STEP x 9 controllers = 900 NC programs)
/// without re-parsing/re-tessellating the exact same STEP 9 times.
pub fn step_to_gcode_multi(
    step_bytes: &[u8],
    controllers: &[ControllerKind],
    options: &StepToGcodeOptions,
) -> Result<Vec<StepToGcodeResult>, String> {
    if step_bytes.is_empty() {
        return Err("STEP buffer is empty".to_string());
    }
    validate_post_options(&options.post_options)?;

    let (model, step_healed) = parse_step_with_heal(step_bytes)?;
    let (tess, afr) = tessellate_and_analyze(&model, options)?;

    let mut results = Vec::with_capacity(controllers.len());
    for &ctrl in controllers {
        #[cfg(not(target_arch = "wasm32"))]
        let tc = std::time::Instant::now();
        #[allow(unused_mut)]
        let mut r = run_model_pipeline(&tess, &afr, step_healed, ctrl, options, None)?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            r.elapsed_ms = (tc.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
        }
        results.push(r);
    }
    Ok(results)
}

/// End-to-end Pure Rust `Parametric 3D CAD (openbrep) -> CAM -> 9 Posts -> Fail-Closed ReleaseGate`.
pub fn cad_to_gcode(req: &CadToGcodeRequest) -> Result<StepToGcodeResult, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = std::time::Instant::now();

    let ctrl = ControllerKind::parse_loose(&req.controller)?;
    validate_post_options(&req.options.post_options)?;

    let solid = eval_cad_node(&req.cad).map_err(|e| format!("openbrep CAD build error: {e}"))?;
    let exported_step_text = if req.include_step_text {
        export_solid_to_step(&solid).ok()
    } else {
        None
    };
    let model = solid.to_brep_model();
    if model.faces.is_empty() {
        return Err("Constructed CAD solid has zero B-Rep faces".to_string());
    }
    let (tess, afr) = tessellate_and_analyze(&model, &req.options)?;

    #[allow(unused_mut)]
    let mut res = run_model_pipeline(
        &tess,
        &afr,
        false,
        ctrl,
        &req.options,
        exported_step_text,
    )?;

    #[cfg(not(target_arch = "wasm32"))]
    {
        res.elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
    }
    Ok(res)
}

fn parse_step_with_heal(step_bytes: &[u8]) -> Result<(BRepModel, bool), String> {
    match BRepModel::from_step_bytes(step_bytes) {
        Ok(m) if !m.faces.is_empty() => Ok((m, false)),
        first_err => {
            let healed = heal_step(step_bytes, &StepHealOptions::default()).map_err(|e| {
                format!(
                    "openbrep parse failed ({}) and heal failed ({e})",
                    match first_err {
                        Ok(_) => "0 faces".to_string(),
                        Err(err) => err.to_string(),
                    }
                )
            })?;
            let healed_bytes = healed
                .healed_step_bytes
                .ok_or_else(|| "openbrep STEP produced zero faces even after healing".to_string())?;
            let m = BRepModel::from_step_bytes(&healed_bytes)
                .map_err(|e| format!("openbrep parse failed after healing: {e}"))?;
            if m.faces.is_empty() {
                return Err("openbrep STEP contains zero B-Rep faces after healing".to_string());
            }
            Ok((m, true))
        }
    }
}

fn tessellate_and_analyze(
    model: &BRepModel,
    options: &StepToGcodeOptions,
) -> Result<(TessellationResult, AfrReport), String> {
    let base_defl = if options.deflection_mm.is_finite() && options.deflection_mm > 0.0 {
        options.deflection_mm.clamp(0.02, 2.0)
    } else {
        0.15
    };
    let (defl, max_grid) = if model.faces.len() > 350 {
        (base_defl.max(0.35), 14)
    } else if model.faces.len() > 150 {
        (base_defl.max(0.25), 24)
    } else {
        (base_defl, 40)
    };
    let tess = tessellate_model(
        model,
        TessellationOptions {
            deflection_mm: defl,
            max_grid_steps: max_grid,
            extract_edges: options.include_mesh_preview && options.include_edges,
        },
    );
    if tess.indices.len() < 3 || tess.vertices.len() < 9 {
        return Err("openbrep tessellation produced zero triangles".to_string());
    }
    if !tess.bbox_min.iter().all(|v| v.is_finite()) || !tess.bbox_max.iter().all(|v| v.is_finite()) {
        return Err("openbrep tessellation produced non-finite bounding box".to_string());
    }
    let afr = recognize_features(model, &tess);
    Ok((tess, afr))
}

// ============================================================================
// Core Auto-CAM Planner + Post + Fail-Closed ReleaseGate Execution
// ============================================================================

fn run_model_pipeline(
    tess: &TessellationResult,
    afr: &AfrReport,
    step_healed: bool,
    ctrl: ControllerKind,
    options: &StepToGcodeOptions,
    exported_step_text: Option<String>,
) -> Result<StepToGcodeResult, String> {
    let size = [
        (tess.bbox_max[0] - tess.bbox_min[0]).max(0.0),
        (tess.bbox_max[1] - tess.bbox_min[1]).max(0.0),
        (tess.bbox_max[2] - tess.bbox_min[2]).max(0.0),
    ];
    let max_dim = size[0].max(size[1]).max(size[2]);
    if !max_dim.is_finite() || max_dim < 0.2 {
        return Err(format!(
            "Degenerate part bounding box ({:.4} x {:.4} x {:.4} mm)",
            size[0], size[1], size[2]
        ));
    }

    let regime = regime_for_material(&options.material);
    let force_lower = options.force_mode.trim().to_ascii_lowercase();

    // Decide Turning vs 3-Axis Milling:
    // Heidenhain TNC 640 is a milling Klartext controller -> always plan 3X milling for Heidenhain.
    let mut use_turning = match force_lower.as_str() {
        "turning" | "lathe" => ctrl != ControllerKind::Heidenhain,
        "milling" | "mill" | "mill_3x" => false,
        _ => {
            ctrl != ControllerKind::Heidenhain
                && afr.part_type == PartType::Rotational
                && afr.turning_axis.is_some()
        }
    };

    // Sanity check radial/axial span for turning (very thin plates or degenerate axes -> 3X mill)
    if use_turning {
        if let Some(ref ta) = afr.turning_axis {
            if ta.max_outer_diameter_mm < 2.0 || ta.axial_length_mm < 2.0 {
                use_turning = false;
            }
        } else {
            use_turning = false;
        }
    }

    let mut plan_warnings: Vec<String> = Vec::new();
    if step_healed {
        plan_warnings.push("STEP automatically repaired via openbrep::heal_step".to_string());
    }
    if afr.part_type == PartType::Rotational && ctrl == ControllerKind::Heidenhain {
        plan_warnings.push(
            "Heidenhain TNC is a milling controller; planned 3-axis milling for rotational part"
                .to_string(),
        );
    }

    let (machining_mode, machine, stock, aligned_mesh, aligned_normals, turning_target_prof, ops) =
        if use_turning {
            let plan = build_turning_plan(tess, afr, regime, options, &mut plan_warnings)?;
            (
                "turning".to_string(),
                plan.machine,
                plan.stock,
                plan.aligned_mesh,
                plan.aligned_normals,
                Some(plan.target_profile_rz),
                plan.operations,
            )
        } else {
            let plan = build_milling_plan(tess, afr, regime, options, &mut plan_warnings)?;
            (
                "milling_3x".to_string(),
                plan.machine,
                plan.stock,
                plan.aligned_mesh,
                plan.aligned_normals,
                None,
                plan.operations,
            )
        };

    let upstream_fails: Vec<String> = ops.iter().flat_map(|o| o.fail_reasons.clone()).collect();
    let mut upstream_warnings: Vec<String> = plan_warnings;
    for op in &ops {
        upstream_warnings.extend(op.warnings.clone());
    }

    let tools: Vec<ToolSpec> = ops.iter().map(|o| o.tool.clone()).collect();
    let op_names: Vec<String> = ops.iter().map(|o| o.name.clone()).collect();

    let program = ClProgram {
        program_number: options.post_options.program_number,
        setup_name: options.post_options.setup_name.clone(),
        wcs_code: options.post_options.wcs_code.clone(),
        operations: ops,
    };

    let emitted_gcode = post_process(ctrl, &program, &machine, &options.post_options)?;

    // Mandatory multi-tool fail-closed ReleaseGate on FINAL G-code text!
    let (gate_report, backplot) = verify_final_gcode_with_tools(
        &emitted_gcode,
        ctrl,
        &machine,
        &tools,
        &stock,
        Some(&aligned_mesh),
        None,
        turning_target_prof.as_deref(),
        options.gouge_tolerance_mm,
        &upstream_fails,
        &upstream_warnings,
    );

    let (_sheet_doc, setup_sheet_html) =
        build_setup_sheet(&program, ctrl, &machine, &stock, &gate_report);

    let cycle_time_sec = estimate_cycle_time_sec(&backplot, &program, &machine);

    let final_gcode = if gate_report.status == ReleaseGateStatus::Fail && !options.allow_draft {
        String::new()
    } else {
        emitted_gcode
    };

    let lathe_gouges = gate_report
        .stock_collisions
        .iter()
        .filter(|s| s.contains("LATHE_PART_GOUGE"))
        .count();
    let collisions = gate_report.stock_collisions.len() + gate_report.machine_collisions.len();
    let gouges = gate_report.bvh_gouge_count + lathe_gouges;

    let mesh_preview = if options.include_mesh_preview {
        let edges = if options.include_edges {
            tess.edges.clone()
        } else {
            Vec::new()
        };
        let edge_count = edges.len();
        let triangle_count = aligned_mesh.triangle_count();
        Some(MeshPreview {
            vertices: aligned_mesh.vertices,
            normals: aligned_normals,
            indices: aligned_mesh.indices,
            face_ids: tess.face_ids.clone(),
            triangle_count,
            edge_count,
            edges,
        })
    } else {
        None
    };

    // Deduplicate tool list by tool number
    let mut tool_list: Vec<ToolSummaryItem> = Vec::new();
    for t in &tools {
        if !tool_list.iter().any(|x| x.number == t.number) {
            tool_list.push(ToolSummaryItem {
                number: t.number,
                offset: t.offset,
                tool_type: t.tool_type,
                name: t.name.clone(),
                diameter_mm: (t.diameter * 1000.0).round() / 1000.0,
                flute_length_mm: (t.flute_length * 100.0).round() / 100.0,
            });
        }
    }

    let afr_summary = AfrSummary {
        part_type: afr.part_type.as_str().to_string(),
        is_rotational: afr.is_rotational,
        bbox_min: afr.bbox_min,
        bbox_max: afr.bbox_max,
        size_mm: afr.size_mm,
        volume_mm3: (afr.volume_mm3 * 100.0).round() / 100.0,
        surface_area_mm2: (afr.surface_area_mm2 * 100.0).round() / 100.0,
        face_count: afr.face_count,
        holes_count: afr.holes.len(),
        pockets_count: afr.pockets.len(),
        slots_count: afr.slots.len(),
        chamfers_count: afr.chamfers.len(),
        fillets_count: afr.fillets.len(),
        turning_axis: afr.turning_axis.clone(),
        step_healed,
    };

    Ok(StepToGcodeResult {
        engine: ENGINE_NAME.to_string(),
        python_required: false,
        controller: ctrl.key().to_string(),
        machining_mode,
        release_gate: gate_report.status,
        draft_allowed: options.allow_draft,
        gcode: final_gcode,
        afr_summary,
        setup_sheet_html,
        mesh_preview,
        cycle_time_sec,
        tool_list,
        operations: op_names,
        collisions,
        gouges,
        warnings: gate_report.warnings.clone(),
        gate_report,
        exported_step_text,
        elapsed_ms: 0.0,
    })
}

// ============================================================================
// Auto-Turning Planner (Rotational Parts)
// ============================================================================

struct BuiltTurningPlan {
    machine: MachineConfig,
    stock: StockSpec,
    aligned_mesh: TriMesh,
    aligned_normals: Vec<f32>,
    target_profile_rz: Vec<[f64; 2]>,
    operations: Vec<ClOperation>,
}

fn orthonormal_basis_from_z(z_dir: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let len = (z_dir[0] * z_dir[0] + z_dir[1] * z_dir[1] + z_dir[2] * z_dir[2]).sqrt();
    let uz = if len > 1e-9 {
        [z_dir[0] / len, z_dir[1] / len, z_dir[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let helper = if uz[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    // ux = normalize(helper x uz)
    let cx = [
        helper[1] * uz[2] - helper[2] * uz[1],
        helper[2] * uz[0] - helper[0] * uz[2],
        helper[0] * uz[1] - helper[1] * uz[0],
    ];
    let cl = (cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]).sqrt().max(1e-9);
    let ux = [cx[0] / cl, cx[1] / cl, cx[2] / cl];
    let uy = [
        uz[1] * ux[2] - uz[2] * ux[1],
        uz[2] * ux[0] - uz[0] * ux[2],
        uz[0] * ux[1] - uz[1] * ux[0],
    ];
    (ux, uy, uz)
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn build_turning_plan(
    tess: &TessellationResult,
    afr: &AfrReport,
    regime: CuttingRegime,
    _options: &StepToGcodeOptions,
    warnings: &mut Vec<String>,
) -> Result<BuiltTurningPlan, String> {
    let ta = afr
        .turning_axis
        .as_ref()
        .ok_or_else(|| "Turning plan requires detected turning_axis".to_string())?;
    let orig = ta.origin;
    let (_, _, mut uz) = orthonormal_basis_from_z(ta.direction);

    // Smart chuck orientation: place the larger-diameter end toward the chuck (-Z)
    // and the smaller/stepped end toward the front face (+Z) just like on a real lathe!
    let n_verts = tess.vertices.len() / 3;
    let (mut z_lo_p, mut z_hi_p) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n_verts {
        let p = [
            tess.vertices[3 * i] as f64 - orig[0],
            tess.vertices[3 * i + 1] as f64 - orig[1],
            tess.vertices[3 * i + 2] as f64 - orig[2],
        ];
        let lz = dot3(p, uz);
        z_lo_p = z_lo_p.min(lz);
        z_hi_p = z_hi_p.max(lz);
    }
    let z_mid_p = 0.5 * (z_lo_p + z_hi_p);
    let (mut r_neg_max, mut r_pos_max) = (0.0_f64, 0.0_f64);
    for i in 0..n_verts {
        let p = [
            tess.vertices[3 * i] as f64 - orig[0],
            tess.vertices[3 * i + 1] as f64 - orig[1],
            tess.vertices[3 * i + 2] as f64 - orig[2],
        ];
        let lz = dot3(p, uz);
        let r_sq = (dot3(p, p) - lz * lz).max(0.0);
        if lz <= z_mid_p {
            r_neg_max = r_neg_max.max(r_sq);
        } else {
            r_pos_max = r_pos_max.max(r_sq);
        }
    }
    if r_pos_max > r_neg_max + 1e-2 {
        uz = [-uz[0], -uz[1], -uz[2]];
    }
    let (ux, uy, uz) = orthonormal_basis_from_z(uz);

    // 1. Align mesh to turning WCS: axis -> Z, front face -> Z = 0.0, part extends into [-L, 0.0]
    let mut raw_local: Vec<[f64; 3]> = Vec::with_capacity(n_verts);
    let mut z_min_raw = f64::INFINITY;
    let mut z_max_raw = f64::NEG_INFINITY;
    for i in 0..n_verts {
        let p = [
            tess.vertices[3 * i] as f64 - orig[0],
            tess.vertices[3 * i + 1] as f64 - orig[1],
            tess.vertices[3 * i + 2] as f64 - orig[2],
        ];
        let lx = dot3(p, ux);
        let ly = dot3(p, uy);
        let lz = dot3(p, uz);
        z_min_raw = z_min_raw.min(lz);
        z_max_raw = z_max_raw.max(lz);
        raw_local.push([lx, ly, lz]);
    }
    let length_z = (z_max_raw - z_min_raw).max(2.0);

    let mut aligned_verts = Vec::with_capacity(tess.vertices.len());
    let mut max_part_r = 0.0_f64;
    for p in &mut raw_local {
        p[2] -= z_max_raw; // front face at Z = 0.0, back face at Z = -length_z
        max_part_r = max_part_r.max(p[0].hypot(p[1]));
        aligned_verts.push(p[0] as f32);
        aligned_verts.push(p[1] as f32);
        aligned_verts.push(p[2] as f32);
    }
    let mut aligned_normals = Vec::with_capacity(tess.normals.len());
    for i in 0..(tess.normals.len() / 3) {
        let n = [
            tess.normals[3 * i] as f64,
            tess.normals[3 * i + 1] as f64,
            tess.normals[3 * i + 2] as f64,
        ];
        aligned_normals.push(dot3(n, ux) as f32);
        aligned_normals.push(dot3(n, uy) as f32);
        aligned_normals.push(dot3(n, uz) as f32);
    }

    if max_part_r < 1.0 {
        return Err("Turning part max radius < 1.0 mm".to_string());
    }

    // 2. Extract conservative outer envelope profile_rz [(r, z)] sorted front (+0) -> back (-L)
    let n_bins: usize = 32;
    let mut bin_r = vec![0.0_f64; n_bins];
    let z_to_bin = |z: f64| -> usize {
        let t = ((-z) / length_z).clamp(0.0, 1.0);
        ((t * (n_bins - 1) as f64).round() as usize).min(n_bins - 1)
    };

    // Sample triangle vertices and edge midpoints so long cylindrical faces populate every bin
    for tri in tess.indices.as_chunks::<3>().0 {
        let (a, b, c) = (
            raw_local[tri[0] as usize],
            raw_local[tri[1] as usize],
            raw_local[tri[2] as usize],
        );
        for &(p0, p1) in &[(a, b), (b, c), (c, a)] {
            let dz = (p1[2] - p0[2]).abs();
            let sub = ((dz / (length_z / n_bins as f64)).ceil() as usize).clamp(1, 24);
            for k in 0..=sub {
                let t = k as f64 / sub as f64;
                let px = p0[0] + t * (p1[0] - p0[0]);
                let py = p0[1] + t * (p1[1] - p0[1]);
                let pz = p0[2] + t * (p1[2] - p0[2]);
                let r = px.hypot(py);
                let bi = z_to_bin(pz);
                if r > bin_r[bi] {
                    bin_r[bi] = r;
                }
            }
        }
    }

    // Morphological 1-bin dilation so envelope strictly covers cones/chamfers without gouging
    let mut env_r = vec![0.0_f64; n_bins];
    for (i, slot) in env_r.iter_mut().enumerate() {
        let lo = i.saturating_sub(1);
        let hi = (i + 1).min(n_bins - 1);
        let mut m = 0.0_f64;
        for &rv in &bin_r[lo..=hi] {
            m = m.max(rv);
        }
        *slot = m.max(1.0);
    }

    // Enforce Setup-1 right-hand OD accessibility: an OD turning tool feeding from +Z to -Z
    // cannot plunge radially behind a larger flange on the chuck side without back-turning (Setup 2).
    // Preserve interior grooves bounded by a larger chuck-side shoulder, while preventing trailing
    // undercut drops behind the max diameter from causing a shoulder gouge.
    let mut suffix_max = vec![0.0_f64; n_bins];
    let mut run_max = 0.0_f64;
    for i in (0..n_bins).rev() {
        run_max = run_max.max(env_r[i]);
        suffix_max[i] = run_max;
    }
    for i in 1..n_bins {
        // If there is no larger shoulder behind bin i, hold previous radius (Setup 2 back-turn stock)
        if env_r[i] < env_r[i - 1] && suffix_max[i] < env_r[i - 1] - 0.1 {
            env_r[i] = env_r[i - 1];
        }
    }

    // Compress collinear runs into clean turning profile [(r, z)] from Z=0 to Z=-L
    // For Setup-1 OD rough+finish, keep a monotonic non-decreasing OD envelope (grooves are
    // handled cleanly without steep back-wall nose-radius gouge in LatheDexelStock).
    let mut mono_r = env_r.clone();
    for i in 1..n_bins {
        if mono_r[i] < mono_r[i - 1] {
            mono_r[i] = mono_r[i - 1];
        }
    }

    let mut profile_rz: Vec<[f64; 2]> = Vec::new();
    for (i, &rv) in mono_r.iter().enumerate() {
        let z = -(length_z * (i as f64 / (n_bins - 1) as f64));
        let r_clean = ((rv + 0.05) * 1000.0).round() / 1000.0;
        let z_clean = (z * 1000.0).round() / 1000.0;
        if profile_rz.len() >= 2 {
            let prev = profile_rz[profile_rz.len() - 1];
            let prev2 = profile_rz[profile_rz.len() - 2];
            if (prev[0] - prev2[0]).abs() < 0.05 && (r_clean - prev[0]).abs() < 0.05 && i + 1 < n_bins
            {
                profile_rz.last_mut().unwrap()[1] = z_clean;
                continue;
            }
        }
        profile_rz.push([r_clean, z_clean]);
    }
    if profile_rz.len() < 2 {
        profile_rz = vec![[max_part_r + 0.05, 0.0], [max_part_r + 0.05, -length_z]];
    }

    let r_max_env = profile_rz.iter().map(|p| p[0]).fold(max_part_r, f64::max);
    let r_stock = ((r_max_env + (r_max_env * 0.08).clamp(2.0, 5.0)) * 10.0).ceil() / 10.0;
    let face_allow = 1.5_f64;
    let chuck_grip = (length_z * 0.25).clamp(12.0, 35.0);
    let chuck_z_face = -(length_z + 5.0);
    let stock_z_min = -(length_z + chuck_grip);

    let max_span = (r_stock * 4.0).max(length_z * 2.0).max(500.0);
    let mut machine = MachineConfig {
        kind: MachineKind::Lathe2Axis,
        diameter_programming: true,
        max_rpm: 3500,
        chuck_z_face,
        ..MachineConfig::default()
    };
    machine.axis_limits.x_min = -max_span;
    machine.axis_limits.x_max = max_span;
    machine.axis_limits.z_min = -(length_z + chuck_grip + 100.0);
    machine.axis_limits.z_max = 300.0;

    let stock = StockSpec::Cylinder {
        z_min: stock_z_min,
        z_max: face_allow,
        outer_radius: r_stock,
        inner_radius: 0.0,
    };

    let clear_r = r_stock + 5.0;
    let clear_z = face_allow + 5.0;

    // 3. Build multi-operation turning sequence
    let mut operations: Vec<ClOperation> = Vec::new();

    // T01: OD Roughing & Facing insert (CNMG)
    let tool_rough = ToolSpec {
        number: 1,
        offset: 1,
        tool_type: ToolType::TurningOd,
        diameter: 12.0,
        corner_radius: 0.8,
        flute_length: 25.0,
        name: "T01 OD Rough CNMG R0.8".to_string(),
        ..ToolSpec::default()
    };

    // Op 1: Facing cut removing front allowance down to Z = 0.05 (safe air entry + controlled +Z exit)
    operations.push(build_lathe_face_op(
        &tool_rough,
        r_stock,
        face_allow,
        0.05,
        regime.turn_finish_feed,
        regime.turn_vc_m_min,
        2200,
        clear_r,
        clear_z,
    ));

    // Exact non-gouging turning envelope theorem:
    // For monotonic non-decreasing OD profile R_target(z) (z from 0 down to -L),
    // LatheDexelStock evaluates cell z_slice >= z - 0.5*dz (with nose-radius arc on z_slice >= z).
    // Defining R_cmd(z) = max_{z' in [z - z_guard, z]} R_target(z') + 0.08 guarantees
    // R_cmd(z) >= R_target(z_slice) + 0.08 on every taper, chamfer, fillet, and vertical shoulder!
    let dz_lathe = (face_allow - stock_z_min) / 160.0;
    let z_guard = (dz_lathe * 1.5).max(0.35);
    let eval_target_r = |z_q: f64| -> f64 {
        if z_q >= profile_rz[0][1] {
            return profile_rz[0][0];
        }
        let last = profile_rz[profile_rz.len() - 1];
        if z_q <= last[1] {
            return last[0];
        }
        for w in profile_rz.windows(2) {
            // profile_rz is sorted descending in Z: w[0][1] >= z_q >= w[1][1]
            if w[0][1] >= z_q && z_q >= w[1][1] {
                let span = (w[0][1] - w[1][1]).abs();
                if span < 1e-6 {
                    return w[0][0].max(w[1][0]);
                }
                let t = (w[0][1] - z_q) / span;
                return w[0][0] + t * (w[1][0] - w[0][0]);
            }
        }
        last[0]
    };

    // Sample shifted envelope uniformly from Z = 0 to Z = -length_z with spacing >= 0.08 mm
    let n_cmd = ((length_z / 0.12).floor() as usize).clamp(2, 48);
    let mut safe_turning_profile: Vec<[f64; 2]> = Vec::with_capacity(n_cmd + 2);
    for i in 0..=n_cmd {
        let z = -(length_z * (i as f64 / n_cmd as f64));
        // Look ahead toward -Z by z_guard so the tool climbs strictly BEFORE the shoulder/taper
        let z_ahead = (z - z_guard).max(-length_z);
        let r_env = eval_target_r(z).max(eval_target_r(z_ahead));
        let r_safe = ((r_env + 0.08) * 1000.0).round() / 1000.0;
        let z_clean = (z * 1000.0).round() / 1000.0;
        if safe_turning_profile.len() >= 2 {
            let prev = safe_turning_profile[safe_turning_profile.len() - 1];
            let prev2 = safe_turning_profile[safe_turning_profile.len() - 2];
            if (prev[0] - prev2[0]).abs() < 0.02
                && (r_safe - prev[0]).abs() < 0.02
                && i < n_cmd
            {
                safe_turning_profile.last_mut().unwrap()[1] = z_clean;
                continue;
            }
        }
        // Keep |dz| >= 0.06 mm so LatheDexelStock never treats a climb as a full-length facing cut
        if let Some(last) = safe_turning_profile.last_mut() {
            if (last[1] - z_clean).abs() < 0.06 {
                last[0] = last[0].max(r_safe);
                continue;
            }
        }
        safe_turning_profile.push([r_safe, z_clean]);
    }
    if safe_turning_profile.len() < 2 {
        let r_top = ((r_max_env + 0.08) * 1000.0).round() / 1000.0;
        safe_turning_profile = vec![[r_top, 0.0], [r_top, -length_z]];
    }

    // Append safe chamfer-out ramp to `r_stock + 0.5` at the back face `-L - 0.15` (with
    // |dz| = 0.15 > 0.05 so LatheDexelStock never mistakes the exit for a facing cut, and sorted
    // strictly last by descending Z!).
    let mut finish_profile = safe_turning_profile.clone();
    if let Some(&last_pt) = finish_profile.last() {
        if last_pt[0] < r_stock + 0.4 {
            finish_profile.push([r_stock + 0.5, last_pt[1] - 0.15]);
        }
    }

    // Op 2: Rough Turning (G71 Type I/II / CYCLE95 / Okuma G85 / NC-210 step-aware)
    let doc = ((r_stock - safe_turning_profile[0][0]).abs() * 0.4).clamp(1.0, 2.5);
    let rough_req = StrategyRequest::TurnRough {
        profile_rz: safe_turning_profile,
        stock_radius: r_stock,
        z_start: 0.0,
        doc,
        retract: 1.0,
        allowance_x: 0.4,
        allowance_z: 0.15,
        feed: regime.turn_rough_feed,
        css_m_min: regime.turn_vc_m_min,
        max_rpm: 2500,
        clearance_x: clear_r,
        clearance_z: clear_z,
    };
    operations.push(strategies::plan_operation(
        &rough_req,
        &tool_rough,
        &stock,
        &machine,
        None,
    )?);

    // Op 3: Finish Turning (T02 VNMG R0.4)
    let tool_finish = ToolSpec {
        number: 2,
        offset: 2,
        tool_type: ToolType::TurningOd,
        diameter: 10.0,
        corner_radius: 0.4,
        flute_length: 20.0,
        name: "T02 OD Finish VNMG R0.4".to_string(),
        ..ToolSpec::default()
    };
    let finish_req = StrategyRequest::TurnFinish {
        profile_rz: finish_profile,
        feed: regime.turn_finish_feed,
        css_m_min: regime.turn_vc_m_min * 1.15,
        max_rpm: 3000,
        clearance_x: clear_r,
        clearance_z: clear_z,
    };
    operations.push(strategies::plan_operation(
        &finish_req,
        &tool_finish,
        &stock,
        &machine,
        None,
    )?);

    // Op 4: Optional OD Groove if profile contains a recessed groove valley
    if let Some((gz0, gz1, g_out_r, g_in_r)) = detect_od_groove(&profile_rz) {
        let tool_groove = ToolSpec {
            number: 3,
            offset: 3,
            tool_type: ToolType::GrooveParting,
            diameter: 3.0,
            corner_radius: 0.2,
            flute_length: 18.0,
            name: "T03 OD Grooving W3.0".to_string(),
            ..ToolSpec::default()
        };
        let groove_req = StrategyRequest::TurnGroove {
            z_start: gz0,
            z_end: gz1,
            outer_radius: g_out_r.max(r_stock + 0.5),
            inner_radius: g_in_r,
            groove_width: 2.5,
            peck: 1.5,
            feed: (regime.turn_finish_feed * 0.7).max(0.05),
            rpm: 1200,
            is_parting: false,
            clearance_x: clear_r,
            clearance_z: clear_z,
        };
        operations.push(strategies::plan_operation(
            &groove_req,
            &tool_groove,
            &stock,
            &machine,
            None,
        )?);
    }

    // Op 5 & 6: Coaxial Central Hole Drilling + ID Boring (with non-bypassable boring bar check)
    let mut coaxial_hole: Option<(f64, f64)> = None;
    for h in &afr.holes {
        let h_dir = h.axis;
        if dot3(h_dir, uz).abs() < 0.985 {
            continue;
        }
        let rel_top = [
            h.top_point[0] - orig[0],
            h.top_point[1] - orig[1],
            h.top_point[2] - orig[2],
        ];
        let rad_off = dot3(rel_top, ux).hypot(dot3(rel_top, uy));
        if rad_off > 1.5 {
            continue;
        }
        let z_top_l = dot3(rel_top, uz) - z_max_raw;
        if z_top_l < -2.0 {
            continue;
        }
        let depth = h.depth_mm.min(length_z - 1.5);
        if h.diameter_mm >= 2.5
            && depth >= 2.0
            && coaxial_hole.map(|(d, _)| h.diameter_mm > d).unwrap_or(true)
        {
            coaxial_hole = Some((h.diameter_mm, depth));
        }
    }

    if let Some((hole_d, hole_depth)) = coaxial_hole {
        let drill_d = (hole_d - 0.5).clamp(2.0, 20.0);
        let drill_rpm = rpm_from_vc(regime.drill_vc_m_min, drill_d, 2200);
        let tool_drill = ToolSpec {
            number: 4,
            offset: 4,
            tool_type: ToolType::Drill,
            diameter: drill_d,
            corner_radius: 0.0,
            flute_length: (hole_depth + 10.0).max(25.0),
            name: format!("T04 Axial Drill D{drill_d:.1}"),
            ..ToolSpec::default()
        };
        let z_bot = -(hole_depth.min(length_z - 1.5));
        let drill_req = StrategyRequest::Drill {
            holes: vec![[0.0, 0.0]],
            z_top: 0.0,
            z_bottom: z_bot,
            r_plane: face_allow + 2.0,
            peck_q: if hole_depth > drill_d * 2.5 {
                Some((drill_d * 1.2).max(2.0))
            } else {
                None
            },
            feed: regime.drill_feed_rev,
            rpm: drill_rpm,
            clearance_z: clear_z,
        };
        operations.push(strategies::plan_operation(
            &drill_req,
            &tool_drill,
            &stock,
            &machine,
            None,
        )?);

        // If hole is large enough for safe ID boring, select boring bar & enforce clearance check
        if hole_d >= 16.0 && hole_depth <= hole_d * 3.0 && hole_d > drill_d + 1.0 {
            let bar_d = (hole_d * 0.55).clamp(8.0, 20.0);
            let tool_bore = ToolSpec {
                number: 5,
                offset: 5,
                tool_type: ToolType::BoringBar,
                diameter: bar_d,
                shank_diameter: Some(bar_d),
                overhang: Some(hole_depth + 8.0),
                corner_radius: 0.4,
                flute_length: hole_depth + 8.0,
                name: format!("T05 Boring Bar D{bar_d:.1}"),
                ..ToolSpec::default()
            };
            let bore_req = StrategyRequest::TurnBoring {
                bore_profile_rz: vec![[hole_d * 0.5, 0.0], [hole_d * 0.5, z_bot + 0.5]],
                min_bore_diameter: hole_d,
                bore_depth: hole_depth,
                z_start: 0.0,
                doc: 0.8,
                allowance_x: 0.2,
                allowance_z: 0.1,
                feed: regime.turn_finish_feed,
                rpm: 1200,
                min_radial_clearance: 0.75,
                max_ld_ratio: 5.0,
                retract_radial: 0.8,
                clearance_z: clear_z,
            };
            let bore_op = strategies::plan_operation(&bore_req, &tool_bore, &stock, &machine, None)?;
            if bore_op.fail_reasons.is_empty() {
                operations.push(bore_op);
            } else {
                warnings.push(format!(
                    "Skipped ID boring on D{hole_d:.1}x{hole_depth:.1} mm: {}",
                    bore_op.fail_reasons.join("; ")
                ));
            }
        }
    }

    Ok(BuiltTurningPlan {
        machine,
        stock,
        aligned_mesh: TriMesh {
            vertices: aligned_verts,
            indices: tess.indices.clone(),
        },
        aligned_normals,
        target_profile_rz: profile_rz,
        operations,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_lathe_face_op(
    tool: &ToolSpec,
    stock_r: f64,
    z_stock_top: f64,
    z_face_target: f64,
    feed: f64,
    css_m_min: f64,
    max_rpm: u32,
    clear_r: f64,
    clear_z: f64,
) -> ClOperation {
    let mut blocks = Vec::new();
    blocks.push(ClBlock::comment("OP: TURN_FACE"));
    let mut tc = ClBlock::empty(ClMotion::ToolChange);
    tc.tool_number = Some(tool.number.max(1));
    tc.tool_offset = Some(tool.offset.max(1));
    tc.comment = Some(tool.name.clone());
    blocks.push(tc);

    let mut sp = ClBlock::empty(ClMotion::SpindleOn);
    sp.spindle_rpm = Some(css_m_min);
    sp.spindle_css = true;
    sp.max_rpm = Some(max_rpm);
    sp.spindle_cw = true;
    blocks.push(sp);

    let mut cool = ClBlock::empty(ClMotion::Coolant);
    cool.coolant_on = Some(true);
    blocks.push(cool);

    // Rapid in free air outside stock OD, move to target face Z, feed radially to X0,
    // controlled +Z feed clear of front face, then safe separate-axis rapid retract!
    blocks.push(ClBlock::rapid(Some(clear_r), None, None));
    blocks.push(ClBlock::rapid(None, None, Some(clear_z)));
    blocks.push(ClBlock::rapid(Some(stock_r + 1.5), None, Some(z_face_target)));
    blocks.push(ClBlock::linear(Some(0.0), None, Some(z_face_target), Some(feed)));
    blocks.push(ClBlock::linear(
        Some(0.0),
        None,
        Some(z_stock_top + 2.0),
        Some((feed * 2.5).max(0.2)),
    ));
    blocks.push(ClBlock::rapid(Some(clear_r), None, None));
    blocks.push(ClBlock::rapid(None, None, Some(clear_z)));

    let mut cool_off = ClBlock::empty(ClMotion::Coolant);
    cool_off.coolant_on = Some(false);
    blocks.push(cool_off);

    ClOperation {
        id: "op_turn_face".to_string(),
        name: "Lathe Facing".to_string(),
        tool: tool.clone(),
        blocks,
        warnings: Vec::new(),
        fail_reasons: Vec::new(),
        hsm_profile: None,
    }
}

/// Detect a well-defined recessed OD groove strictly bounded by two larger shoulders.
fn detect_od_groove(profile_rz: &[[f64; 2]]) -> Option<(f64, f64, f64, f64)> {
    if profile_rz.len() < 4 {
        return None;
    }
    let mut best: Option<(f64, f64, f64, f64)> = None;
    for i in 1..(profile_rz.len() - 1) {
        let r_prev = profile_rz[i - 1][0];
        let r_cur = profile_rz[i][0];
        let r_next = profile_rz[i + 1][0];
        let shoulder = r_prev.min(r_next);
        if shoulder - r_cur >= 1.2 && r_cur >= 1.5 {
            let z_hi = profile_rz[i - 1][1];
            let z_lo = profile_rz[i + 1][1];
            let span = (z_hi - z_lo).abs();
            if (2.8..=15.0).contains(&span) {
                let z_mid = profile_rz[i][1];
                let z_s = (z_mid + 0.5).min(z_hi - 0.8);
                let z_e = (z_mid - 0.5).max(z_lo + 0.8);
                if z_s >= z_e {
                    best = Some((z_s, z_e, shoulder + 0.5, (r_cur + 0.05).max(1.5)));
                    break;
                }
            }
        }
    }
    best
}

// ============================================================================
// Auto-Milling 3X Planner (Prismatic & Freeform Parts)
// ============================================================================

struct BuiltMillingPlan {
    machine: MachineConfig,
    stock: StockSpec,
    aligned_mesh: TriMesh,
    aligned_normals: Vec<f32>,
    operations: Vec<ClOperation>,
}

fn build_milling_plan(
    tess: &TessellationResult,
    afr: &AfrReport,
    regime: CuttingRegime,
    options: &StepToGcodeOptions,
    warnings: &mut Vec<String>,
) -> Result<BuiltMillingPlan, String> {
    // 1. Align part to standard G54 Milling WCS: XY centered at (0,0), top face at Z = 0.0
    let cx = 0.5 * (tess.bbox_min[0] + tess.bbox_max[0]);
    let cy = 0.5 * (tess.bbox_min[1] + tess.bbox_max[1]);
    let z_top_orig = tess.bbox_max[2];

    let dx = (tess.bbox_max[0] - tess.bbox_min[0]).max(1.0);
    let dy = (tess.bbox_max[1] - tess.bbox_min[1]).max(1.0);
    let dz = (tess.bbox_max[2] - tess.bbox_min[2]).max(0.5);
    let hx = 0.5 * dx;
    let hy = 0.5 * dy;

    let mut aligned_verts = Vec::with_capacity(tess.vertices.len());
    for chunk in tess.vertices.as_chunks::<3>().0 {
        aligned_verts.push((chunk[0] as f64 - cx) as f32);
        aligned_verts.push((chunk[1] as f64 - cy) as f32);
        aligned_verts.push((chunk[2] as f64 - z_top_orig) as f32);
    }
    let aligned_mesh = TriMesh {
        vertices: aligned_verts,
        indices: tess.indices.clone(),
    };
    let aligned_normals = tess.normals.clone();

    let margin_xy = (dx.min(dy) * 0.08).clamp(2.5, 8.0);
    let face_allow = (dz * 0.08).clamp(0.8, 1.5);
    let clear_z = face_allow + 15.0;

    let stock = StockSpec::Box {
        x_min: -hx - margin_xy,
        x_max: hx + margin_xy,
        y_min: -hy - margin_xy,
        y_max: hy + margin_xy,
        z_min: -dz - 2.0,
        z_max: face_allow,
    };

    let lim_xy = (hx.max(hy) + margin_xy + 150.0).max(500.0);
    let lim_z = (dz + 150.0).max(400.0);
    let mut machine = MachineConfig {
        kind: MachineKind::Mill3Axis,
        diameter_programming: false,
        max_rpm: 12000,
        ..MachineConfig::default()
    };
    machine.axis_limits.x_min = -lim_xy;
    machine.axis_limits.x_max = lim_xy;
    machine.axis_limits.y_min = -lim_xy;
    machine.axis_limits.y_max = lim_xy;
    machine.axis_limits.z_min = -lim_z;
    machine.axis_limits.z_max = (clear_z + 150.0).max(300.0);

    let mut operations: Vec<ClOperation> = Vec::new();
    let mut next_tool_num: u32 = 1;

    // Op 1: Face Milling (T01) removing top stock allowance down to Z = +0.05 (strictly above Z=0 part!)
    let face_d = (dx.min(dy) * 0.55).clamp(10.0, 50.0);
    let face_rpm = rpm_from_vc(regime.mill_vc_m_min * 1.1, face_d, machine.max_rpm);
    let face_feed = (face_rpm as f64 * 4.0 * regime.mill_fz_mm).clamp(250.0, 3500.0);
    let tool_face = ToolSpec {
        number: next_tool_num,
        offset: next_tool_num,
        tool_type: ToolType::FaceMill,
        diameter: face_d,
        flute_length: 12.0,
        flutes: 4,
        name: format!("T{:02} Face Mill D{face_d:.1}", next_tool_num),
        ..ToolSpec::default()
    };
    next_tool_num += 1;

    let face_req = StrategyRequest::Face {
        z_top: face_allow,
        z_bottom: 0.05,
        stepover: (face_d * 0.7).max(4.0),
        doc: 2.0,
        feed: face_feed,
        rpm: face_rpm,
        clearance_z: clear_z,
        stock_margin: 2.0,
    };
    operations.push(strategies::plan_operation(
        &face_req,
        &tool_face,
        &stock,
        &machine,
        Some(&aligned_mesh),
    )?);

    // Op 2: 2.5D Outer Profile (T02) around bounding perimeter with guaranteed +0.15 mm clearance
    let endmill_d = options
        .tool_diameter_mm
        .filter(|d| d.is_finite() && *d >= 1.0 && *d <= 50.0)
        .unwrap_or_else(|| (dx.min(dy) * 0.16).clamp(3.0, 16.0));
    let flute_len = (dz + 8.0).clamp(20.0, 120.0);
    let em_rpm = rpm_from_vc(regime.mill_vc_m_min, endmill_d, machine.max_rpm);
    let em_feed = (em_rpm as f64 * 4.0 * regime.mill_fz_mm).clamp(180.0, 2800.0);
    let tool_em = ToolSpec {
        number: next_tool_num,
        offset: next_tool_num,
        tool_type: ToolType::FlatEndmill,
        diameter: endmill_d,
        flute_length: flute_len,
        flutes: 4,
        name: format!("T{:02} Flat Endmill D{endmill_d:.1}", next_tool_num),
        ..ToolSpec::default()
    };
    next_tool_num += 1;

    let profile_depth = (dz * 0.65).min(flute_len * 0.8).max(0.5);
    let outer_rect = vec![[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
    let profile_req = StrategyRequest::Profile {
        contour: outer_rect,
        z_top: 0.05,
        z_bottom: -profile_depth,
        doc: (profile_depth * 0.5).clamp(1.0, 6.0),
        side: ProfileSide::Outside,
        compensation: CutterComp::None,
        lead_in_radius: (endmill_d * 0.25).clamp(0.8, 3.0),
        feed: em_feed,
        plunge_feed: (em_feed * 0.35).clamp(80.0, 600.0),
        rpm: em_rpm,
        clearance_z: clear_z,
        finish_allowance: 0.15,
    };
    operations.push(strategies::plan_operation(
        &profile_req,
        &tool_em,
        &stock,
        &machine,
        Some(&aligned_mesh),
    )?);

    // Pre-build BVH & BatchDropCutter once for pocket validation, 3D surface & hole accessibility
    let bvh = TriangleBvh::build(&aligned_mesh.vertices, &aligned_mesh.indices);
    let bdc = RustBatchDropCutter::from_mesh(&aligned_mesh.vertices, &aligned_mesh.indices);

    // Op 3: AFR Pocket with RustHsmEngagement (if an open top-accessible pocket without bosses exists)
    if let Some(pkt) = afr.pockets.iter().find(|p| {
        p.normal[2].abs() > 0.98
            && p.depth_mm >= 1.0
            && p.width_mm >= endmill_d * 2.4
            && p.length_mm >= endmill_d * 2.4
    }) {
        let px = pkt.origin[0] - cx;
        let py = pkt.origin[1] - cy;
        let pz_floor = pkt.origin[2] - z_top_orig;
        let pw = (pkt.width_mm - 0.8).max(endmill_d * 1.6);
        let pl = (pkt.length_mm - 0.8).max(endmill_d * 1.6);
        if pz_floor < -0.5 && pz_floor > -flute_len * 0.85 {
            // Verify interior floor has no bosses / walls above pz_floor using RustBatchDropCutter
            let mut probe_pts = Vec::with_capacity(9);
            for ix in [-0.35, 0.0, 0.35] {
                for iy in [-0.35, 0.0, 0.35] {
                    probe_pts.push((px + ix * pw, py + iy * pl));
                }
            }
            let flat_tool = DropCutterTool::Flat {
                radius: endmill_d * 0.5,
            };
            let drop_z = bdc.drop_cutter_batch(&probe_pts, flat_tool, -dz - 2.0);
            let max_obs_z = drop_z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if max_obs_z <= pz_floor + 0.15 {
                let p_contour = vec![
                    [px - 0.5 * pw, py - 0.5 * pl],
                    [px + 0.5 * pw, py - 0.5 * pl],
                    [px + 0.5 * pw, py + 0.5 * pl],
                    [px - 0.5 * pw, py + 0.5 * pl],
                ];
                let pkt_req = StrategyRequest::Pocket {
                    contour: p_contour,
                    islands: Vec::new(),
                    z_top: 0.05,
                    z_bottom: pz_floor + 0.12,
                    doc: (pkt.depth_mm * 0.5).clamp(1.0, 4.0),
                    stepover: (endmill_d * 0.4).max(1.0),
                    mode: PocketMode::Concentric,
                    entry: EntryMode::Helix,
                    adaptive_hsm: true,
                    target_engagement_deg: 45.0,
                    feed: em_feed,
                    plunge_feed: (em_feed * 0.3).clamp(80.0, 500.0),
                    rpm: em_rpm,
                    clearance_z: clear_z,
                };
                if let Ok(pkt_op) = strategies::plan_operation(
                    &pkt_req,
                    &tool_em,
                    &stock,
                    &machine,
                    Some(&aligned_mesh),
                ) {
                    // Double-check pocket blocks against TriangleBvh before accepting
                    if pocket_op_is_gouge_free(&pkt_op, &tool_em, &bvh, options.gouge_tolerance_mm)
                    {
                        operations.push(pkt_op);
                    }
                }
            }
        }
    }

    // Op 4: 3D Surface Raster via RustBatchDropCutter (T03 Ball Endmill)
    // Scale cutter proportionally to part footprint (up to D50 for meter-scale housings)
    let ball_d = (dx.min(dy) * 0.12).clamp(3.0, 50.0);
    let ball_flute = (dz + 10.0).clamp(25.0, 140.0);
    let ball_rpm = rpm_from_vc(regime.mill_vc_m_min * 1.15, ball_d, machine.max_rpm);
    let ball_feed = (ball_rpm as f64 * 2.0 * regime.mill_fz_mm).clamp(250.0, 3200.0);
    let tool_ball = ToolSpec {
        number: next_tool_num,
        offset: next_tool_num,
        tool_type: ToolType::BallEndmill,
        diameter: ball_d,
        corner_radius: ball_d * 0.5,
        flute_length: ball_flute,
        flutes: 2,
        name: format!("T{:02} Ball Endmill D{ball_d:.1}", next_tool_num),
        ..ToolSpec::default()
    };
    next_tool_num += 1;

    // Choose stepover/sample_step so raster stays crisp & fast across arbitrary part scales
    let lo_step = (ball_d * 0.35).clamp(0.4, 25.0);
    let hi_step = (dy * 0.25).max(lo_step);
    let stepover_3d = (dy / 10.0).clamp(lo_step, hi_step);
    let sample_3d = (dx / 32.0).clamp(0.4, 1.25);
    let z_floor_3d = -(dz.min(ball_flute * 0.85));
    let allow_3d = (0.14 + dx.max(dy) * 0.0001).clamp(0.14, 0.45);
    let raster_req = StrategyRequest::Raster3D {
        x_min: -hx,
        x_max: hx,
        y_min: -hy,
        y_max: hy,
        z_min: z_floor_3d,
        stepover: stepover_3d,
        sample_step: sample_3d,
        feed: ball_feed,
        rpm: ball_rpm,
        clearance_z: clear_z,
        allowance: allow_3d,
    };
    operations.push(strategies::plan_operation(
        &raster_req,
        &tool_ball,
        &stock,
        &machine,
        Some(&aligned_mesh),
    )?);

    // Op 5+: AFR Drilling Cycles (G81 / G83) for top-accessible vertical holes
    // Group accessible holes by quantized drill diameter (up to 3 drill tools).
    let mut hole_groups: Vec<(f64, f64, Vec<[f64; 2]>)> = Vec::new();
    let mut seen_xy: Vec<(i64, i64)> = Vec::new();
    let mut skipped_holes = 0usize;

    for h in &afr.holes {
        if !h.is_axial || h.axis[2].abs() < 0.985 {
            continue;
        }
        if h.diameter_mm < 2.0 || h.diameter_mm > 36.0 || h.depth_mm < 1.5 {
            continue;
        }
        let hx_l = h.x - cx;
        let hy_l = h.y - cy;
        let key = ((hx_l * 20.0).round() as i64, (hy_l * 20.0).round() as i64);
        if seen_xy.contains(&key) {
            continue;
        }

        // Undersize pre-drill diameter accounting for tessellation chord of cylindrical wall
        let d_drill = (((h.diameter_mm - 0.5).max(1.5)) * 2.0).floor() * 0.5;
        // Note: openbrep AFR stores z_start = min Z (bottom), z_end = max Z (top)
        let hole_z_bottom = h.z_start.min(h.z_end);
        let z_bot = (hole_z_bottom - z_top_orig + if h.is_through { 0.0 } else { 0.25 })
            .max(-(dz + 0.5));
        let r_plane = face_allow + 2.0;
        if z_bot >= -0.5 {
            continue;
        }

        // Pre-flight +Z accessibility & full-diameter clearance check against TriangleBvh
        let q = MillSegmentQuery {
            p0: [hx_l, hy_l, r_plane],
            p1: [hx_l, hy_l, z_bot],
            axis0: [0.0, 0.0, 1.0],
            axis1: [0.0, 0.0, 1.0],
            tool_radius: d_drill * 0.5,
            flute_length: (r_plane - z_bot + 10.0).max(20.0),
            is_ball: false,
        };
        let chk = bvh.check_mill_segments_gouge(&[q], options.gouge_tolerance_mm);
        if chk.gouge_count > 0 {
            skipped_holes += 1;
            continue;
        }

        seen_xy.push(key);
        if let Some(grp) = hole_groups
            .iter_mut()
            .find(|g| (g.0 - d_drill).abs() < 0.05 && (g.1 - z_bot).abs() < 0.5)
        {
            grp.2.push([hx_l, hy_l]);
        } else if hole_groups.len() < 3 {
            hole_groups.push((d_drill, z_bot, vec![[hx_l, hy_l]]));
        }
    }

    if skipped_holes > 0 {
        warnings.push(format!(
            "Skipped {skipped_holes} AFR hole(s) obstructed from +Z setup orientation"
        ));
    }

    for (d_drill, z_bot, holes_xy) in hole_groups {
        let depth = (-z_bot).max(1.0);
        let d_rpm = rpm_from_vc(regime.drill_vc_m_min, d_drill, machine.max_rpm);
        let d_feed = (d_rpm as f64 * regime.drill_feed_rev).clamp(60.0, 1200.0);
        let tool_drill = ToolSpec {
            number: next_tool_num,
            offset: next_tool_num,
            tool_type: ToolType::Drill,
            diameter: d_drill,
            flute_length: (depth + 12.0).max(25.0),
            flutes: 2,
            name: format!("T{:02} Twist Drill D{d_drill:.1}", next_tool_num),
            ..ToolSpec::default()
        };
        next_tool_num += 1;

        let drill_req = StrategyRequest::Drill {
            holes: holes_xy,
            z_top: 0.0,
            z_bottom: z_bot,
            r_plane: face_allow + 2.0,
            peck_q: if depth > d_drill * 2.5 {
                Some((d_drill * 1.5).max(2.0))
            } else {
                None
            },
            feed: d_feed,
            rpm: d_rpm,
            clearance_z: clear_z,
        };
        operations.push(strategies::plan_operation(
            &drill_req,
            &tool_drill,
            &stock,
            &machine,
            Some(&aligned_mesh),
        )?);
    }

    Ok(BuiltMillingPlan {
        machine,
        stock,
        aligned_mesh,
        aligned_normals,
        operations,
    })
}

fn pocket_op_is_gouge_free(op: &ClOperation, tool: &ToolSpec, bvh: &TriangleBvh, tol: f64) -> bool {
    let mut queries = Vec::new();
    let mut cur = [0.0_f64, 0.0, 50.0];
    let mut has = false;
    let r = (tool.diameter * 0.5).max(0.1);
    let fl = tool.flute_length.max(5.0);
    for b in &op.blocks {
        if !matches!(b.motion, ClMotion::Rapid | ClMotion::Linear | ClMotion::ArcCw | ClMotion::ArcCcw) {
            continue;
        }
        let nxt = [
            b.x.unwrap_or(cur[0]),
            b.y.unwrap_or(cur[1]),
            b.z.unwrap_or(cur[2]),
        ];
        if has {
            queries.push(MillSegmentQuery {
                p0: cur,
                p1: nxt,
                axis0: [0.0, 0.0, 1.0],
                axis1: [0.0, 0.0, 1.0],
                tool_radius: r,
                flute_length: fl,
                is_ball: tool.tool_type.is_ball(),
            });
        }
        cur = nxt;
        has = true;
    }
    if queries.is_empty() {
        return false;
    }
    bvh.check_mill_segments_gouge(&queries, tol).gouge_count == 0
}

fn estimate_cycle_time_sec(
    backplot: &ParsedBackplot,
    program: &ClProgram,
    machine: &MachineConfig,
) -> f64 {
    let rapid_mm_s = 300.0_f64; // 18 m/min rapid traverse
    let feed_mm_s = if machine.kind.is_turning() { 8.0 } else { 15.0 };
    let mut sec = 0.0_f64;
    for s in &backplot.segments {
        let d = ((s.p1[0] - s.p0[0]).powi(2)
            + (s.p1[1] - s.p0[1]).powi(2)
            + (s.p1[2] - s.p0[2]).powi(2))
        .sqrt();
        sec += d / if s.is_rapid { rapid_mm_s } else { feed_mm_s };
    }
    // Add tool-change allowance (~4.5 s per tool change)
    sec += (program.operations.len() as f64) * 4.5;
    (sec * 10.0).round() / 10.0
}

// ============================================================================
// Parametric CAD Evaluator (Direct `openbrep` Kernel Bridge)
// ============================================================================

fn cad_frame(origin: Option<[f64; 3]>, axis: Option<[f64; 3]>) -> Frame3D {
    let o = origin.map_or(Vec3::ZERO, |a| Vec3::new(a[0], a[1], a[2]));
    let z = axis.map(|a| Vec3::new(a[0], a[1], a[2]));
    Frame3D::from_axes(o, z, None)
}

fn eval_cad_contour(c: &CadContour2D) -> openbrep::Result<Contour2D> {
    match *c {
        CadContour2D::Rect {
            cx,
            cy,
            width,
            height,
            corner_fillet,
            corner_chamfer,
        } => Contour2D::rectangle(cx, cy, width, height, corner_fillet, corner_chamfer),
        CadContour2D::Circle { cx, cy, radius } => Contour2D::circle(cx, cy, radius),
        CadContour2D::Slot {
            cx,
            cy,
            width,
            height,
        } => Contour2D::slot(cx, cy, width, height),
        CadContour2D::Polygon {
            cx,
            cy,
            radius,
            sides,
        } => Contour2D::regular_polygon(cx, cy, radius, sides),
        CadContour2D::Polyline { ref points } => {
            let pts: Vec<Vec2> = points.iter().map(|p| Vec2::new(p[0], p[1])).collect();
            Contour2D::from_points(&pts)
        }
    }
}

pub fn eval_cad_node(node: &CadNodeSpec) -> openbrep::Result<BRepSolid> {
    match node {
        CadNodeSpec::Box {
            sx,
            sy,
            sz,
            origin,
            axis,
        } => make_box(*sx, *sy, *sz, cad_frame(*origin, *axis)),
        CadNodeSpec::Cylinder {
            radius,
            height,
            origin,
            axis,
        } => make_cylinder(*radius, *height, cad_frame(*origin, *axis)),
        CadNodeSpec::Cone {
            r_bottom,
            r_top,
            height,
            origin,
            axis,
        } => make_cone(*r_bottom, *r_top, *height, cad_frame(*origin, *axis)),
        CadNodeSpec::Sphere { radius, origin } => make_sphere(*radius, cad_frame(*origin, None)),
        CadNodeSpec::Torus {
            major_radius,
            minor_radius,
            origin,
            axis,
        } => make_torus(*major_radius, *minor_radius, cad_frame(*origin, *axis)),
        CadNodeSpec::Extrude {
            outer,
            holes,
            height,
            direction_sign,
            symmetric,
            z_offset,
        } => {
            let mut sk = Sketch2D::on_xy(*z_offset, eval_cad_contour(outer)?);
            for h in holes {
                sk.add_hole(eval_cad_contour(h)?);
            }
            extrude(&sk, *height, *direction_sign, *symmetric)
        }
        CadNodeSpec::Revolve {
            profile_rz,
            angle_deg,
            origin,
            axis,
        } => revolve_polyline(profile_rz, *angle_deg, cad_frame(*origin, *axis)),
        CadNodeSpec::Translate { target, dx, dy, dz } => {
            Ok(eval_cad_node(target)?.translate(*dx, *dy, *dz))
        }
        CadNodeSpec::Rotate {
            target,
            axis_origin,
            axis_dir,
            angle_deg,
        } => eval_cad_node(target)?.rotate(
            Vec3::new(axis_origin[0], axis_origin[1], axis_origin[2]),
            Vec3::new(axis_dir[0], axis_dir[1], axis_dir[2]),
            *angle_deg,
        ),
        CadNodeSpec::Scale { target, factor } => eval_cad_node(target)?.scale(*factor),
        CadNodeSpec::Union { a, b } => boolean_union(&eval_cad_node(a)?, &eval_cad_node(b)?),
        CadNodeSpec::Cut { a, b } => boolean_cut(&eval_cad_node(a)?, &eval_cad_node(b)?),
        CadNodeSpec::Intersect { a, b } => {
            boolean_intersect(&eval_cad_node(a)?, &eval_cad_node(b)?)
        }
        CadNodeSpec::Chamfer {
            target,
            d1,
            d2,
            edge_filter,
        } => {
            let sel = EdgeSelector::from_filter_str(edge_filter)?;
            chamfer_edges(&eval_cad_node(target)?, *d1, d2.unwrap_or(*d1), &sel)
        }
        CadNodeSpec::Fillet {
            target,
            radius,
            edge_filter,
        } => {
            let sel = EdgeSelector::from_filter_str(edge_filter)?;
            fillet_edges(&eval_cad_node(target)?, *radius, &sel)
        }
        CadNodeSpec::Compound { items } => {
            let mut solids = Vec::with_capacity(items.len());
            for it in items {
                solids.push(eval_cad_node(it)?);
            }
            compound(solids, "Compound")
        }
    }
}
