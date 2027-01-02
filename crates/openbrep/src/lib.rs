//! Pure-Rust Apache-2.0 STEP (ISO 10303-21 AP203/AP214/AP242) B-Rep kernel,
//! analytical & NURBS geometry evaluator, fast B-Rep tessellator, and Automatic Feature Recognition (AFR).
//!
//! # Quick Start
//!
//! ```rust
//! use openbrep::{parse_and_analyze_step_bytes, TessellationOptions};
//!
//! let step = br#"ISO-10303-21;
//! HEADER;
//! FILE_DESCRIPTION(('Minimal triangle face'), '2;1');
//! FILE_NAME('tri.stp', '2026-01-01', (''), (''), '', '', '');
//! FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
//! ENDSEC;
//! DATA;
//! #1 = CARTESIAN_POINT('', (0.0, 0.0, 0.0));
//! #2 = CARTESIAN_POINT('', (10.0, 0.0, 0.0));
//! #3 = CARTESIAN_POINT('', (0.0, 10.0, 0.0));
//! #4 = DIRECTION('', (0.0, 0.0, 1.0));
//! #5 = DIRECTION('', (1.0, 0.0, 0.0));
//! #6 = AXIS2_PLACEMENT_3D('', #1, #4, #5);
//! #7 = PLANE('', #6);
//! #8 = POLY_LOOP('', (#1, #2, #3));
//! #9 = FACE_OUTER_BOUND('', #8, .T.);
//! #10 = ADVANCED_FACE('', (#9), #7, .T.);
//! ENDSEC;
//! END-ISO-10303-21;
//! "#;
//!
//! let (summary, tess, afr) = parse_and_analyze_step_bytes(step, TessellationOptions::default()).unwrap();
//! assert_eq!(summary.face_count, 1);
//! assert!((tess.surface_area_mm2 - 50.0).abs() < 1e-3);
//! assert_eq!(afr.face_count, 1);
//! ```

#![forbid(unsafe_code)]

pub mod afr;
pub mod boolean;
pub mod cad;
pub mod doctor;
pub mod error;
pub mod fillet;
pub mod geometry;
pub mod hole_cap;
pub mod math;
pub mod nurbs;
pub mod step_model;
pub mod step_parser;
pub mod step_writer;
pub mod tessellate;

#[cfg(feature = "python")]
pub mod python;

#[cfg(feature = "wasm")]
pub mod wasm;

pub use afr::{
    recognize_features, AfrReport, PartType, RecognizedChamfer, RecognizedFillet, RecognizedHole,
    RecognizedPocket, RecognizedSlot, TurningAxis,
};
pub use boolean::{boolean_cut, boolean_intersect, boolean_op, boolean_union, BooleanOp};
pub use cad::{
    compound, extrude, make_box, make_cone, make_cylinder, make_frustum, make_sphere, make_torus,
    revolve, revolve_polyline, BRepSolid, Contour2D, ProfileSegmentRZ, Segment2D, Sketch2D,
    SolidMesh, SolidRecipe, SolidSummary,
};
pub use doctor::{
    diagnose_step, heal_step, sanitize_step_ascii, StepDiagnosis, StepHealOptions, StepHealReport,
    StepHealthMetrics,
};
pub use error::{OpenBrepError, Result};
pub use fillet::{chamfer_edges, fillet_edges, EdgeSelector};
pub use geometry::{Curve2D, Curve3D, CurveKind, Surface3D, SurfaceKind};
pub use hole_cap::{cap_holes_solid, cap_holes_step, HoleCapOptions, HoleCapReport, HoleCapSpec};
pub use math::{Aabb3, Frame3D, Transform3D, Vec2, Vec3};
pub use nurbs::{BSplineCurve2D, BSplineCurve3D, BSplineSurface3D};
pub use step_model::{BRepModel, StepModelSummary};
pub use step_parser::{ParseLimits, StepDocument, StepEntity, StepHeader, StepRecord, StepValue};
pub use step_writer::{
    export_model_to_step, export_model_to_step_bytes, export_solid_to_step,
    export_solid_to_step_bytes,
};
pub use tessellate::{
    tessellate_model, BRepEdgePolyline, FaceSummary, FaceTypesSummary, TessellationOptions,
    TessellationResult,
};

use std::path::Path;

/// Load and resolve a STEP file from disk into a `BRepModel`.
pub fn load_step_file(path: impl AsRef<Path>) -> Result<BRepModel> {
    let raw = std::fs::read(path.as_ref())?;
    BRepModel::from_step_bytes(&raw)
}

/// Load and resolve a STEP document from raw bytes into a `BRepModel`.
pub fn load_step_bytes(data: &[u8]) -> Result<BRepModel> {
    BRepModel::from_step_bytes(data)
}

/// Parse, tessellate, and run pure-Rust AFR on raw STEP bytes in one call.
pub fn parse_and_analyze_step_bytes(
    data: &[u8],
    options: TessellationOptions,
) -> Result<(StepModelSummary, TessellationResult, AfrReport)> {
    let model = BRepModel::from_step_bytes(data)?;
    let summary = model.summary();
    let tess = tessellate_model(&model, options);
    let afr = recognize_features(&model, &tess);
    Ok((summary, tess, afr))
}

/// Serialize a combined STEP summary + AFR report to JSON (for CLI / Tauri / JS bridges).
pub fn analyze_step_to_json(data: &[u8], options: TessellationOptions) -> Result<String> {
    #[derive(serde::Serialize)]
    struct Report {
        summary: StepModelSummary,
        afr: AfrReport,
    }
    let (summary, _tess, afr) = parse_and_analyze_step_bytes(data, options)?;
    serde_json::to_string(&Report { summary, afr })
        .map_err(|e| OpenBrepError::GeometryError(e.to_string()))
}

/// Batch-inspect multiple STEP files in parallel using Rayon (available on native targets).
#[cfg(not(target_arch = "wasm32"))]
pub fn batch_inspect_step_files<P: AsRef<Path> + Sync>(
    paths: &[P],
    options: TessellationOptions,
) -> Vec<Result<(StepModelSummary, TessellationResult, AfrReport)>> {
    use rayon::prelude::*;
    paths
        .par_iter()
        .map(|p| {
            let raw = std::fs::read(p.as_ref())?;
            parse_and_analyze_step_bytes(&raw, options)
        })
        .collect()
}
