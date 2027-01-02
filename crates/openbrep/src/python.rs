//! PyO3 Python bindings (`--features python`, `abi3-py310`) for `openbrep`:
//! STEP parser, NURBS/analytical tessellator, AFR, Parametric 2D/3D B-Rep CAD,
//! 3D Booleans, Fillets/Chamfers, Hole Capping, STEP AP214 Writer, and STEP Doctor.

use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rayon::prelude::*;

use crate::afr::{recognize_features as run_afr, AfrReport};
use crate::boolean::{boolean_cut as run_cut, boolean_intersect as run_intersect, boolean_union as run_union};
use crate::cad::{
    compound as run_compound, extrude as run_extrude, make_box as run_box, make_cone as run_cone,
    make_cylinder as run_cylinder, make_sphere as run_sphere, make_torus as run_torus,
    revolve as run_revolve, revolve_polyline as run_revolve_polyline, BRepSolid, Contour2D,
    ProfileSegmentRZ, Sketch2D,
};
use crate::doctor::{
    diagnose_step as run_diagnose, heal_step as run_heal, StepHealOptions,
};
use crate::error::OpenBrepError;
use crate::fillet::{chamfer_edges as run_chamfer, fillet_edges as run_fillet, EdgeSelector};
use crate::hole_cap::{cap_holes_solid as run_cap_solid, cap_holes_step as run_cap_step, HoleCapOptions};
use crate::math::{Frame3D, Vec2, Vec3};
use crate::step_model::{BRepModel, StepModelSummary};
use crate::step_parser::ParseLimits;
use crate::step_writer::{export_model_to_step, export_solid_to_step, export_solid_to_step_bytes};
use crate::tessellate::{tessellate_model, TessellationOptions, TessellationResult};

fn to_py_err(e: OpenBrepError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn serde_to_py<'py, T: serde::Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyAny>> {
    let json_str =
        serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let json_mod = py.import("json")?;
    json_mod.call_method1("loads", (json_str,))
}

fn tess_to_py_dict<'py>(
    py: Python<'py>,
    tess: &TessellationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("vertices", &tess.vertices)?;
    d.set_item("normals", &tess.normals)?;
    d.set_item("indices", &tess.indices)?;
    d.set_item("face_ids", &tess.face_ids)?;
    d.set_item("bbox_min", tess.bbox_min.to_vec())?;
    d.set_item("bbox_max", tess.bbox_max.to_vec())?;
    d.set_item("surface_area_mm2", tess.surface_area_mm2)?;
    d.set_item("signed_volume_mm3", tess.signed_volume_mm3)?;
    d.set_item("volume_mm3", tess.volume_mm3)?;
    d.set_item("tessellated_face_count", tess.tessellated_face_count)?;
    d.set_item("total_face_count", tess.total_face_count)?;
    d.set_item(
        "face_types_summary",
        serde_to_py(py, &tess.face_types_summary)?,
    )?;
    d.set_item("faces", serde_to_py(py, &tess.faces)?)?;
    d.set_item("edges", serde_to_py(py, &tess.edges)?)?;
    Ok(d)
}

fn frame_from_opt(
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> Frame3D {
    let o = origin.map_or(Vec3::ZERO, |a| Vec3::new(a[0], a[1], a[2]));
    let z = axis.map(|a| Vec3::new(a[0], a[1], a[2]));
    let x = ref_x.map(|a| Vec3::new(a[0], a[1], a[2]));
    Frame3D::from_axes(o, z, x)
}

fn build_selector(
    edge_filter: Option<String>,
    edge_indices: Option<Vec<usize>>,
) -> PyResult<EdgeSelector> {
    if let Some(ids) = edge_indices {
        return Ok(EdgeSelector::Indices(ids));
    }
    let f = edge_filter.unwrap_or_else(|| "all".to_owned());
    EdgeSelector::from_filter_str(&f).map_err(to_py_err)
}

fn resolve_raw_step_bytes(source: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(solid_ref) = source.extract::<PyRef<'_, PyBRepSolid>>() {
        return export_solid_to_step_bytes(&solid_ref.inner).map_err(to_py_err);
    }
    if let Ok(model_ref) = source.extract::<PyRef<'_, PyStepModel>>() {
        return export_model_to_step(&model_ref.inner, "Model")
            .map(String::into_bytes)
            .map_err(to_py_err);
    }
    if let Ok(bytes) = source.downcast::<PyBytes>() {
        return Ok(bytes.as_bytes().to_vec());
    }
    if let Ok(s) = source.extract::<String>() {
        let looks_like_step_text =
            s.contains("ISO-10303-21") || (s.contains("DATA;") && s.contains("ENDSEC;"));
        if looks_like_step_text {
            return Ok(s.into_bytes());
        }
        return std::fs::read(Path::new(&s))
            .map_err(|e| PyValueError::new_err(format!("I/O error reading '{s}': {e}")));
    }
    Err(PyValueError::new_err(
        "source must be a BRepSolid, StepModel, STEP file path (str), or STEP bytes",
    ))
}

// ============================================================================
// StepModel (Stage 1)
// ============================================================================

/// Parsed in-memory STEP B-Rep model exposed to Python.
#[pyclass(name = "StepModel")]
pub struct PyStepModel {
    inner: Arc<BRepModel>,
}

#[pymethods]
impl PyStepModel {
    #[getter]
    fn unit_name(&self) -> &str {
        &self.inner.unit_name
    }

    #[getter]
    fn unit_scale_to_mm(&self) -> f64 {
        self.inner.unit_scale_to_mm
    }

    #[getter]
    fn entity_count(&self) -> usize {
        self.inner.entity_count
    }

    #[getter]
    fn solid_count(&self) -> usize {
        self.inner.solid_count
    }

    #[getter]
    fn shell_count(&self) -> usize {
        self.inner.shell_count
    }

    #[getter]
    fn instance_count(&self) -> usize {
        self.inner.instance_count
    }

    #[getter]
    fn face_count(&self) -> usize {
        self.inner.faces.len()
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s: StepModelSummary = self.inner.summary();
        serde_to_py(py, &s)
    }

    #[pyo3(signature = (deflection_mm=0.1, extract_edges=true))]
    fn tessellate<'py>(
        &self,
        py: Python<'py>,
        deflection_mm: f64,
        extract_edges: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = TessellationOptions {
            deflection_mm,
            extract_edges,
            ..TessellationOptions::default()
        };
        let model = Arc::clone(&self.inner);
        let tess = py.allow_threads(move || tessellate_model(&model, opts));
        tess_to_py_dict(py, &tess)
    }

    #[pyo3(signature = (deflection_mm=0.1))]
    fn recognize_features<'py>(
        &self,
        py: Python<'py>,
        deflection_mm: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let opts = TessellationOptions {
            deflection_mm,
            extract_edges: false,
            ..TessellationOptions::default()
        };
        let model = Arc::clone(&self.inner);
        let afr: AfrReport = py.allow_threads(move || {
            let tess = tessellate_model(&model, opts);
            run_afr(&model, &tess)
        });
        serde_to_py(py, &afr)
    }

    /// Convert this parsed STEP model into an editable `BRepSolid`.
    #[pyo3(signature = (name="StepPart"))]
    fn to_solid(&self, name: &str) -> PyBRepSolid {
        PyBRepSolid {
            inner: Arc::new(BRepSolid::from_brep_model(name, &self.inner)),
        }
    }

    /// Export this model as ISO 10303-21 STEP AP214 text.
    #[pyo3(signature = (part_name="Part"))]
    fn export_step(&self, part_name: &str) -> PyResult<String> {
        export_model_to_step(&self.inner, part_name).map_err(to_py_err)
    }
}

// ============================================================================
// Sketch2D & BRepSolid (Stages 2 & 3)
// ============================================================================

/// Parametric 2D sketch on a datum plane with one outer contour and `0..N` inner holes.
#[pyclass(name = "Sketch2D")]
#[derive(Clone)]
pub struct PySketch2D {
    frame: Frame3D,
    outer: Option<Contour2D>,
    holes: Vec<Contour2D>,
}

#[pymethods]
impl PySketch2D {
    #[new]
    #[pyo3(signature = (plane="XY", offset_mm=0.0, origin=None, normal=None, x_axis=None))]
    fn new(
        plane: &str,
        offset_mm: f64,
        origin: Option<[f64; 3]>,
        normal: Option<[f64; 3]>,
        x_axis: Option<[f64; 3]>,
    ) -> PyResult<Self> {
        let frame = if origin.is_some() || normal.is_some() || x_axis.is_some() {
            frame_from_opt(origin, normal, x_axis)
        } else {
            match plane.trim().to_ascii_uppercase().as_str() {
                "XY" => Frame3D::from_axes(Vec3::new(0.0, 0.0, offset_mm), Some(Vec3::Z), Some(Vec3::X)),
                "XZ" => Frame3D::from_axes(Vec3::new(0.0, offset_mm, 0.0), Some(Vec3::Y), Some(Vec3::X)),
                "YZ" => Frame3D::from_axes(Vec3::new(offset_mm, 0.0, 0.0), Some(Vec3::X), Some(Vec3::Y)),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported sketch plane '{other}'; expected XY|XZ|YZ"
                    )))
                }
            }
        };
        Ok(Self {
            frame,
            outer: None,
            holes: Vec::new(),
        })
    }

    #[pyo3(signature = (cx, cy, width, height, corner_fillet=0.0, corner_chamfer=0.0))]
    fn set_outer_rect(
        &mut self,
        cx: f64,
        cy: f64,
        width: f64,
        height: f64,
        corner_fillet: f64,
        corner_chamfer: f64,
    ) -> PyResult<()> {
        let mut c =
            Contour2D::rectangle(cx, cy, width, height, corner_fillet, corner_chamfer).map_err(to_py_err)?;
        c.ensure_ccw();
        self.outer = Some(c);
        Ok(())
    }

    fn set_outer_circle(&mut self, cx: f64, cy: f64, radius: f64) -> PyResult<()> {
        let mut c = Contour2D::circle(cx, cy, radius).map_err(to_py_err)?;
        c.ensure_ccw();
        self.outer = Some(c);
        Ok(())
    }

    fn set_outer_slot(&mut self, cx: f64, cy: f64, width: f64, height: f64) -> PyResult<()> {
        let mut c = Contour2D::slot(cx, cy, width, height).map_err(to_py_err)?;
        c.ensure_ccw();
        self.outer = Some(c);
        Ok(())
    }

    fn set_outer_polygon(&mut self, cx: f64, cy: f64, radius: f64, sides: usize) -> PyResult<()> {
        let mut c = Contour2D::regular_polygon(cx, cy, radius, sides).map_err(to_py_err)?;
        c.ensure_ccw();
        self.outer = Some(c);
        Ok(())
    }

    fn set_outer_polyline(&mut self, points: Vec<[f64; 2]>) -> PyResult<()> {
        let pts: Vec<Vec2> = points.into_iter().map(|p| Vec2::new(p[0], p[1])).collect();
        let mut c = Contour2D::from_points(&pts).map_err(to_py_err)?;
        c.ensure_ccw();
        self.outer = Some(c);
        Ok(())
    }

    fn add_hole_circle(&mut self, cx: f64, cy: f64, radius: f64) -> PyResult<()> {
        let mut c = Contour2D::circle(cx, cy, radius).map_err(to_py_err)?;
        c.ensure_cw();
        self.holes.push(c);
        Ok(())
    }

    #[pyo3(signature = (cx, cy, width, height, corner_fillet=0.0, corner_chamfer=0.0))]
    fn add_hole_rect(
        &mut self,
        cx: f64,
        cy: f64,
        width: f64,
        height: f64,
        corner_fillet: f64,
        corner_chamfer: f64,
    ) -> PyResult<()> {
        let mut c =
            Contour2D::rectangle(cx, cy, width, height, corner_fillet, corner_chamfer).map_err(to_py_err)?;
        c.ensure_cw();
        self.holes.push(c);
        Ok(())
    }

    fn add_hole_slot(&mut self, cx: f64, cy: f64, width: f64, height: f64) -> PyResult<()> {
        let mut c = Contour2D::slot(cx, cy, width, height).map_err(to_py_err)?;
        c.ensure_cw();
        self.holes.push(c);
        Ok(())
    }

    fn add_hole_polygon(&mut self, cx: f64, cy: f64, radius: f64, sides: usize) -> PyResult<()> {
        let mut c = Contour2D::regular_polygon(cx, cy, radius, sides).map_err(to_py_err)?;
        c.ensure_cw();
        self.holes.push(c);
        Ok(())
    }

    fn add_hole_polyline(&mut self, points: Vec<[f64; 2]>) -> PyResult<()> {
        let pts: Vec<Vec2> = points.into_iter().map(|p| Vec2::new(p[0], p[1])).collect();
        let mut c = Contour2D::from_points(&pts).map_err(to_py_err)?;
        c.ensure_cw();
        self.holes.push(c);
        Ok(())
    }

    fn fillet_outer_vertex(&mut self, vertex_idx: usize, radius: f64) -> PyResult<()> {
        let outer = self
            .outer
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("sketch has no outer contour yet"))?;
        outer.fillet_vertex(vertex_idx, radius).map_err(to_py_err)
    }

    fn chamfer_outer_vertex(&mut self, vertex_idx: usize, dist: f64) -> PyResult<()> {
        let outer = self
            .outer
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("sketch has no outer contour yet"))?;
        outer.chamfer_vertex(vertex_idx, dist).map_err(to_py_err)
    }

    fn validate(&self) -> PyResult<bool> {
        let sk = self.build_rust_sketch()?;
        sk.validate().map_err(to_py_err)?;
        Ok(true)
    }

    #[pyo3(signature = (height, direction_sign=1.0, symmetric=false))]
    fn extrude(&self, height: f64, direction_sign: f64, symmetric: bool) -> PyResult<PyBRepSolid> {
        let sk = self.build_rust_sketch()?;
        let solid = run_extrude(&sk, height, direction_sign, symmetric).map_err(to_py_err)?;
        Ok(PyBRepSolid {
            inner: Arc::new(solid),
        })
    }
}

impl PySketch2D {
    fn build_rust_sketch(&self) -> PyResult<Sketch2D> {
        let outer = self
            .outer
            .clone()
            .ok_or_else(|| PyValueError::new_err("sketch has no outer contour"))?;
        let mut sk = Sketch2D::new(self.frame, outer);
        for h in &self.holes {
            sk.add_hole(h.clone());
        }
        Ok(sk)
    }
}

/// Pure-Rust 3D B-Rep CAD Solid exposed to Python.
#[pyclass(name = "BRepSolid")]
#[derive(Clone)]
pub struct PyBRepSolid {
    inner: Arc<BRepSolid>,
}

#[pymethods]
impl PyBRepSolid {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn volume_mm3(&self) -> f64 {
        self.inner.volume()
    }

    #[getter]
    fn surface_area_mm2(&self) -> f64 {
        self.inner.surface_area()
    }

    #[getter]
    fn bbox_min(&self) -> Vec<f64> {
        let bb = self.inner.bbox();
        if bb.is_valid() {
            bb.min.to_array().to_vec()
        } else {
            vec![0.0, 0.0, 0.0]
        }
    }

    #[getter]
    fn bbox_max(&self) -> Vec<f64> {
        let bb = self.inner.bbox();
        if bb.is_valid() {
            bb.max.to_array().to_vec()
        } else {
            vec![0.0, 0.0, 0.0]
        }
    }

    #[getter]
    fn is_watertight(&self) -> bool {
        self.inner.is_watertight()
    }

    #[getter]
    fn face_count(&self) -> usize {
        self.inner.faces.len()
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = self.inner.summary();
        serde_to_py(py, &s)
    }

    #[pyo3(signature = (deflection_mm=0.1, extract_edges=true))]
    fn tessellate<'py>(
        &self,
        py: Python<'py>,
        deflection_mm: f64,
        extract_edges: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let solid = Arc::clone(&self.inner);
        let tess = py.allow_threads(move || solid.tessellate(deflection_mm, extract_edges));
        tess_to_py_dict(py, &tess)
    }

    #[pyo3(signature = (deflection_mm=0.1))]
    fn recognize_features<'py>(
        &self,
        py: Python<'py>,
        deflection_mm: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let solid = Arc::clone(&self.inner);
        let afr = py.allow_threads(move || solid.recognize_features(deflection_mm));
        serde_to_py(py, &afr)
    }

    fn export_step(&self) -> PyResult<String> {
        export_solid_to_step(&self.inner).map_err(to_py_err)
    }

    fn export_step_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = export_solid_to_step_bytes(&self.inner).map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn translate(&self, dx: f64, dy: f64, dz: f64) -> Self {
        Self {
            inner: Arc::new(self.inner.translate(dx, dy, dz)),
        }
    }

    fn rotate(
        &self,
        axis_origin: [f64; 3],
        axis_dir: [f64; 3],
        angle_deg: f64,
    ) -> PyResult<Self> {
        let res = self
            .inner
            .rotate(
                Vec3::new(axis_origin[0], axis_origin[1], axis_origin[2]),
                Vec3::new(axis_dir[0], axis_dir[1], axis_dir[2]),
                angle_deg,
            )
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    fn mirror(&self, plane_origin: [f64; 3], plane_normal: [f64; 3]) -> PyResult<Self> {
        let res = self
            .inner
            .mirror(
                Vec3::new(plane_origin[0], plane_origin[1], plane_origin[2]),
                Vec3::new(plane_normal[0], plane_normal[1], plane_normal[2]),
            )
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    fn scale(&self, factor: f64) -> PyResult<Self> {
        let res = self.inner.scale(factor).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    fn union(&self, py: Python<'_>, other: &PyBRepSolid) -> PyResult<Self> {
        let a = Arc::clone(&self.inner);
        let b = Arc::clone(&other.inner);
        let res = py
            .allow_threads(move || run_union(&a, &b))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    fn cut(&self, py: Python<'_>, other: &PyBRepSolid) -> PyResult<Self> {
        let a = Arc::clone(&self.inner);
        let b = Arc::clone(&other.inner);
        let res = py
            .allow_threads(move || run_cut(&a, &b))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    fn intersect(&self, py: Python<'_>, other: &PyBRepSolid) -> PyResult<Self> {
        let a = Arc::clone(&self.inner);
        let b = Arc::clone(&other.inner);
        let res = py
            .allow_threads(move || run_intersect(&a, &b))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    #[pyo3(signature = (d1, d2=None, edge_filter="all", edge_indices=None))]
    fn chamfer(
        &self,
        py: Python<'_>,
        d1: f64,
        d2: Option<f64>,
        edge_filter: &str,
        edge_indices: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let sel = build_selector(Some(edge_filter.to_owned()), edge_indices)?;
        let d2_val = d2.unwrap_or(d1);
        let a = Arc::clone(&self.inner);
        let res = py
            .allow_threads(move || run_chamfer(&a, d1, d2_val, &sel))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    #[pyo3(signature = (radius, edge_filter="all", edge_indices=None))]
    fn fillet(
        &self,
        py: Python<'_>,
        radius: f64,
        edge_filter: &str,
        edge_indices: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let sel = build_selector(Some(edge_filter.to_owned()), edge_indices)?;
        let a = Arc::clone(&self.inner);
        let res = py
            .allow_threads(move || run_fillet(&a, radius, &sel))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(res),
        })
    }

    #[pyo3(signature = (hole_indices=None, min_diameter_mm=1.0, max_diameter_mm=80.0, cap_thickness_mm=0.5, recess_mm=0.02, z_only=false))]
    #[allow(clippy::too_many_arguments)]
    fn cap_holes<'py>(
        &self,
        py: Python<'py>,
        hole_indices: Option<Vec<usize>>,
        min_diameter_mm: f64,
        max_diameter_mm: f64,
        cap_thickness_mm: f64,
        recess_mm: f64,
        z_only: bool,
    ) -> PyResult<(Self, Bound<'py, PyAny>)> {
        let opts = HoleCapOptions {
            hole_indices,
            min_diameter_mm,
            max_diameter_mm,
            cap_thickness_mm,
            recess_mm,
            z_only,
        };
        let a = Arc::clone(&self.inner);
        let (capped, report) = py
            .allow_threads(move || run_cap_solid(&a, &opts))
            .map_err(to_py_err)?;
        let rep_py = serde_to_py(py, &report)?;
        Ok((
            Self {
                inner: Arc::new(capped),
            },
            rep_py,
        ))
    }
}

// ============================================================================
// Free Functions (Stage 1 + Stage 2 + Stage 3)
// ============================================================================

fn resolve_model_from_source(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
) -> PyResult<Arc<BRepModel>> {
    if let Ok(model_ref) = source.extract::<PyRef<'_, PyStepModel>>() {
        return Ok(Arc::clone(&model_ref.inner));
    }
    if let Ok(solid_ref) = source.extract::<PyRef<'_, PyBRepSolid>>() {
        return Ok(Arc::new(solid_ref.inner.to_brep_model()));
    }
    if let Ok(bytes) = source.downcast::<PyBytes>() {
        let owned = bytes.as_bytes().to_vec();
        return py
            .allow_threads(|| BRepModel::from_step_bytes(&owned))
            .map(Arc::new)
            .map_err(to_py_err);
    }
    if let Ok(s) = source.extract::<String>() {
        let looks_like_step_text =
            s.contains("ISO-10303-21") || (s.contains("DATA;") && s.contains("ENDSEC;"));
        if looks_like_step_text {
            return py
                .allow_threads(|| BRepModel::from_step_bytes(s.as_bytes()))
                .map(Arc::new)
                .map_err(to_py_err);
        }
        return py
            .allow_threads(|| {
                let raw = std::fs::read(Path::new(&s)).map_err(OpenBrepError::from)?;
                BRepModel::from_step_bytes(&raw)
            })
            .map(Arc::new)
            .map_err(to_py_err);
    }
    Err(PyValueError::new_err(
        "source must be a StepModel, BRepSolid, STEP file path (str), or STEP bytes",
    ))
}

#[pyfunction]
fn load_step_file(py: Python<'_>, path: String) -> PyResult<PyStepModel> {
    let model = py
        .allow_threads(|| {
            let raw = std::fs::read(Path::new(&path)).map_err(OpenBrepError::from)?;
            BRepModel::from_step_bytes(&raw)
        })
        .map_err(to_py_err)?;
    Ok(PyStepModel {
        inner: Arc::new(model),
    })
}

#[pyfunction]
fn load_step_bytes(py: Python<'_>, data: &Bound<'_, PyBytes>) -> PyResult<PyStepModel> {
    let owned = data.as_bytes().to_vec();
    let model = py
        .allow_threads(|| BRepModel::from_step_bytes(&owned))
        .map_err(to_py_err)?;
    Ok(PyStepModel {
        inner: Arc::new(model),
    })
}

#[pyfunction]
#[pyo3(signature = (source, name="StepPart"))]
fn solid_from_step(py: Python<'_>, source: &Bound<'_, PyAny>, name: &str) -> PyResult<PyBRepSolid> {
    let model = resolve_model_from_source(py, source)?;
    Ok(PyBRepSolid {
        inner: Arc::new(BRepSolid::from_brep_model(name, &model)),
    })
}

#[pyfunction]
#[pyo3(signature = (source, deflection_mm=0.1, extract_edges=true))]
fn tessellate_step<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    deflection_mm: f64,
    extract_edges: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = TessellationOptions {
        deflection_mm,
        extract_edges,
        ..TessellationOptions::default()
    };
    let model = resolve_model_from_source(py, source)?;
    let tess = py.allow_threads(move || tessellate_model(&model, opts));
    tess_to_py_dict(py, &tess)
}

#[pyfunction]
#[pyo3(signature = (source, deflection_mm=0.1))]
fn recognize_features<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    deflection_mm: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = TessellationOptions {
        deflection_mm,
        extract_edges: false,
        ..TessellationOptions::default()
    };
    let model = resolve_model_from_source(py, source)?;
    let afr = py.allow_threads(move || {
        let tess = tessellate_model(&model, opts);
        run_afr(&model, &tess)
    });
    serde_to_py(py, &afr)
}

#[pyfunction]
fn inspect_step_summary<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let model = resolve_model_from_source(py, source)?;
    let summary = model.summary();
    serde_to_py(py, &summary)
}

#[pyfunction]
#[pyo3(signature = (paths, deflection_mm=0.1, run_afr_flag=true, extract_edges=false))]
fn batch_inspect_steps<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    deflection_mm: f64,
    run_afr_flag: bool,
    extract_edges: bool,
) -> PyResult<Bound<'py, PyList>> {
    let opts = TessellationOptions {
        deflection_mm,
        extract_edges,
        ..TessellationOptions::default()
    };

    #[derive(serde::Serialize)]
    struct BatchItem {
        path: String,
        ok: bool,
        error: Option<String>,
        unit_name: String,
        unit_scale_to_mm: f64,
        entity_count: usize,
        face_count: usize,
        tessellated_face_count: usize,
        triangle_count: usize,
        edge_count: usize,
        bbox_min: [f64; 3],
        bbox_max: [f64; 3],
        size_mm: [f64; 3],
        surface_area_mm2: f64,
        volume_mm3: f64,
        part_type: Option<String>,
        is_rotational: Option<bool>,
        is_rotational_z: Option<bool>,
        holes_count: usize,
        pockets_count: usize,
        slots_count: usize,
        chamfers_count: usize,
        fillets_count: usize,
        elapsed_ms: f64,
    }

    let results: Vec<BatchItem> = py.allow_threads(|| {
        paths
            .par_iter()
            .map(|p| {
                let t0 = std::time::Instant::now();
                let res = std::fs::read(Path::new(p))
                    .map_err(OpenBrepError::from)
                    .and_then(|bytes| {
                        BRepModel::from_step_bytes_with_limits(&bytes, ParseLimits::default())
                    });
                match res {
                    Ok(model) => {
                        let tess = tessellate_model(&model, opts);
                        let afr = if run_afr_flag {
                            Some(run_afr(&model, &tess))
                        } else {
                            None
                        };
                        let size = [
                            tess.bbox_max[0] - tess.bbox_min[0],
                            tess.bbox_max[1] - tess.bbox_min[1],
                            tess.bbox_max[2] - tess.bbox_min[2],
                        ];
                        let ok = tess.indices.len() >= 3;
                        BatchItem {
                            path: p.clone(),
                            ok,
                            error: if ok {
                                None
                            } else {
                                Some("empty triangulation".to_owned())
                            },
                            unit_name: model.unit_name,
                            unit_scale_to_mm: model.unit_scale_to_mm,
                            entity_count: model.entity_count,
                            face_count: model.faces.len(),
                            tessellated_face_count: tess.tessellated_face_count,
                            triangle_count: tess.indices.len() / 3,
                            edge_count: tess.edges.len(),
                            bbox_min: tess.bbox_min,
                            bbox_max: tess.bbox_max,
                            size_mm: size,
                            surface_area_mm2: tess.surface_area_mm2,
                            volume_mm3: tess.volume_mm3,
                            part_type: afr.as_ref().map(|a| a.part_type.as_str().to_owned()),
                            is_rotational: afr.as_ref().map(|a| a.is_rotational),
                            is_rotational_z: afr.as_ref().map(|a| a.is_rotational_z),
                            holes_count: afr.as_ref().map_or(0, |a| a.holes.len()),
                            pockets_count: afr.as_ref().map_or(0, |a| a.pockets.len()),
                            slots_count: afr.as_ref().map_or(0, |a| a.slots.len()),
                            chamfers_count: afr.as_ref().map_or(0, |a| a.chamfers.len()),
                            fillets_count: afr.as_ref().map_or(0, |a| a.fillets.len()),
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        }
                    }
                    Err(e) => BatchItem {
                        path: p.clone(),
                        ok: false,
                        error: Some(e.to_string()),
                        unit_name: String::new(),
                        unit_scale_to_mm: 1.0,
                        entity_count: 0,
                        face_count: 0,
                        tessellated_face_count: 0,
                        triangle_count: 0,
                        edge_count: 0,
                        bbox_min: [0.0; 3],
                        bbox_max: [0.0; 3],
                        size_mm: [0.0; 3],
                        surface_area_mm2: 0.0,
                        volume_mm3: 0.0,
                        part_type: None,
                        is_rotational: None,
                        is_rotational_z: None,
                        holes_count: 0,
                        pockets_count: 0,
                        slots_count: 0,
                        chamfers_count: 0,
                        fillets_count: 0,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    },
                }
            })
            .collect()
    });

    let py_obj = serde_to_py(py, &results)?;
    Ok(py_obj.downcast_into::<PyList>()?)
}

// --- Analytical CAD Primitives ---

#[pyfunction]
#[pyo3(signature = (sx, sy, sz, origin=None, axis=None, ref_x=None))]
fn make_box(
    sx: f64,
    sy: f64,
    sz: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    let solid = run_box(sx, sy, sz, frame_from_opt(origin, axis, ref_x)).map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(solid),
    })
}

#[pyfunction]
#[pyo3(signature = (radius, height, origin=None, axis=None, ref_x=None))]
fn make_cylinder(
    radius: f64,
    height: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    let solid = run_cylinder(radius, height, frame_from_opt(origin, axis, ref_x)).map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(solid),
    })
}

#[pyfunction]
#[pyo3(signature = (r_bottom, r_top, height, origin=None, axis=None, ref_x=None))]
fn make_cone(
    r_bottom: f64,
    r_top: f64,
    height: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    let solid = run_cone(r_bottom, r_top, height, frame_from_opt(origin, axis, ref_x))
        .map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(solid),
    })
}

#[pyfunction]
#[pyo3(signature = (r_bottom, r_top, height, origin=None, axis=None, ref_x=None))]
fn make_frustum(
    r_bottom: f64,
    r_top: f64,
    height: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    make_cone(r_bottom, r_top, height, origin, axis, ref_x)
}

#[pyfunction]
#[pyo3(signature = (radius, origin=None, axis=None, ref_x=None))]
fn make_sphere(
    radius: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    let solid = run_sphere(radius, frame_from_opt(origin, axis, ref_x)).map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(solid),
    })
}

#[pyfunction]
#[pyo3(signature = (major_radius, minor_radius, origin=None, axis=None, ref_x=None))]
fn make_torus(
    major_radius: f64,
    minor_radius: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    let solid = run_torus(major_radius, minor_radius, frame_from_opt(origin, axis, ref_x))
        .map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(solid),
    })
}

// --- Extrude, Revolve & Compound ---

#[pyfunction]
#[pyo3(signature = (sketch, height, direction_sign=1.0, symmetric=false))]
fn extrude(
    sketch: &PySketch2D,
    height: f64,
    direction_sign: f64,
    symmetric: bool,
) -> PyResult<PyBRepSolid> {
    sketch.extrude(height, direction_sign, symmetric)
}

#[pyfunction]
#[pyo3(signature = (profile_rz, angle_deg=360.0, origin=None, axis=None, ref_x=None))]
fn revolve(
    profile_rz: &Bound<'_, PyAny>,
    angle_deg: f64,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    ref_x: Option<[f64; 3]>,
) -> PyResult<PyBRepSolid> {
    let frame = frame_from_opt(origin, axis, ref_x);
    // Support both list of [r, z] pairs and list of segment dicts {"kind": "line"|"arc", ...}
    if let Ok(pts) = profile_rz.extract::<Vec<[f64; 2]>>() {
        let solid = run_revolve_polyline(&pts, angle_deg, frame).map_err(to_py_err)?;
        return Ok(PyBRepSolid {
            inner: Arc::new(solid),
        });
    }
    let list = profile_rz.downcast::<PyList>()?;
    let mut segs: Vec<ProfileSegmentRZ> = Vec::with_capacity(list.len());
    for item in list.iter() {
        let d = item.downcast::<PyDict>()?;
        let kind: String = d
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("profile segment dict requires 'kind'"))?
            .extract()?;
        match kind.as_str() {
            "line" => {
                let p0: [f64; 2] = d
                    .get_item("p0")?
                    .ok_or_else(|| PyValueError::new_err("line segment requires 'p0'"))?
                    .extract()?;
                let p1: [f64; 2] = d
                    .get_item("p1")?
                    .ok_or_else(|| PyValueError::new_err("line segment requires 'p1'"))?
                    .extract()?;
                segs.push(ProfileSegmentRZ::Line { p0, p1 });
            }
            "arc" => {
                let center: [f64; 2] = d
                    .get_item("center")?
                    .ok_or_else(|| PyValueError::new_err("arc segment requires 'center'"))?
                    .extract()?;
                let radius: f64 = d
                    .get_item("radius")?
                    .ok_or_else(|| PyValueError::new_err("arc segment requires 'radius'"))?
                    .extract()?;
                let start_angle: f64 = d
                    .get_item("start_angle")?
                    .ok_or_else(|| PyValueError::new_err("arc segment requires 'start_angle'"))?
                    .extract()?;
                let end_angle: f64 = d
                    .get_item("end_angle")?
                    .ok_or_else(|| PyValueError::new_err("arc segment requires 'end_angle'"))?
                    .extract()?;
                let ccw: bool = d
                    .get_item("ccw")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(true);
                segs.push(ProfileSegmentRZ::Arc {
                    center,
                    radius,
                    start_angle,
                    end_angle,
                    ccw,
                });
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported revolve segment kind '{other}'"
                )))
            }
        }
    }
    let solid = run_revolve(&segs, angle_deg, frame).map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(solid),
    })
}

#[pyfunction]
#[pyo3(signature = (solids, name="Compound"))]
fn compound(solids: Vec<PyRef<'_, PyBRepSolid>>, name: &str) -> PyResult<PyBRepSolid> {
    let owned: Vec<BRepSolid> = solids.into_iter().map(|s| (*s.inner).clone()).collect();
    let res = run_compound(owned, name).map_err(to_py_err)?;
    Ok(PyBRepSolid {
        inner: Arc::new(res),
    })
}

// --- 3D Booleans, Fillets/Chamfers, Hole Cap, STEP Export & STEP Doctor ---

#[pyfunction]
fn boolean_union(py: Python<'_>, a: &PyBRepSolid, b: &PyBRepSolid) -> PyResult<PyBRepSolid> {
    a.union(py, b)
}

#[pyfunction]
fn boolean_cut(py: Python<'_>, a: &PyBRepSolid, b: &PyBRepSolid) -> PyResult<PyBRepSolid> {
    a.cut(py, b)
}

#[pyfunction]
fn boolean_intersect(py: Python<'_>, a: &PyBRepSolid, b: &PyBRepSolid) -> PyResult<PyBRepSolid> {
    a.intersect(py, b)
}

#[pyfunction]
#[pyo3(signature = (solid, d1, d2=None, edge_filter="all", edge_indices=None))]
fn chamfer_edges(
    py: Python<'_>,
    solid: &PyBRepSolid,
    d1: f64,
    d2: Option<f64>,
    edge_filter: &str,
    edge_indices: Option<Vec<usize>>,
) -> PyResult<PyBRepSolid> {
    solid.chamfer(py, d1, d2, edge_filter, edge_indices)
}

#[pyfunction]
#[pyo3(signature = (solid, radius, edge_filter="all", edge_indices=None))]
fn fillet_edges(
    py: Python<'_>,
    solid: &PyBRepSolid,
    radius: f64,
    edge_filter: &str,
    edge_indices: Option<Vec<usize>>,
) -> PyResult<PyBRepSolid> {
    solid.fillet(py, radius, edge_filter, edge_indices)
}

#[pyfunction]
#[pyo3(signature = (source, hole_indices=None, min_diameter_mm=1.0, max_diameter_mm=80.0, cap_thickness_mm=0.5, recess_mm=0.02, z_only=false))]
#[allow(clippy::too_many_arguments)]
fn cap_holes<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    hole_indices: Option<Vec<usize>>,
    min_diameter_mm: f64,
    max_diameter_mm: f64,
    cap_thickness_mm: f64,
    recess_mm: f64,
    z_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = HoleCapOptions {
        hole_indices,
        min_diameter_mm,
        max_diameter_mm,
        cap_thickness_mm,
        recess_mm,
        z_only,
    };
    let d = PyDict::new(py);
    if let Ok(solid_ref) = source.extract::<PyRef<'_, PyBRepSolid>>() {
        let a = Arc::clone(&solid_ref.inner);
        let (capped, report) = py
            .allow_threads(move || run_cap_solid(&a, &opts))
            .map_err(to_py_err)?;
        let step_bytes = export_solid_to_step_bytes(&capped).map_err(to_py_err)?;
        d.set_item("holes_detected", report.holes_detected)?;
        d.set_item("holes_capped", report.holes_capped)?;
        d.set_item("caps", serde_to_py(py, &report.caps)?)?;
        d.set_item("notes", serde_to_py(py, &report.notes)?)?;
        d.set_item(
            "capped_solid",
            PyBRepSolid {
                inner: Arc::new(capped),
            },
        )?;
        d.set_item("capped_step_bytes", PyBytes::new(py, &step_bytes))?;
        return Ok(d);
    }

    let raw = resolve_raw_step_bytes(source)?;
    let (capped_bytes, report) = py
        .allow_threads(move || run_cap_step(&raw, &opts))
        .map_err(to_py_err)?;
    d.set_item("holes_detected", report.holes_detected)?;
    d.set_item("holes_capped", report.holes_capped)?;
    d.set_item("caps", serde_to_py(py, &report.caps)?)?;
    d.set_item("notes", serde_to_py(py, &report.notes)?)?;
    d.set_item("capped_step_bytes", PyBytes::new(py, &capped_bytes))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (source, path=None, part_name="Part"))]
fn export_step(
    source: &Bound<'_, PyAny>,
    path: Option<String>,
    part_name: &str,
) -> PyResult<String> {
    let text = if let Ok(solid_ref) = source.extract::<PyRef<'_, PyBRepSolid>>() {
        export_solid_to_step(&solid_ref.inner).map_err(to_py_err)?
    } else if let Ok(model_ref) = source.extract::<PyRef<'_, PyStepModel>>() {
        export_model_to_step(&model_ref.inner, part_name).map_err(to_py_err)?
    } else {
        return Err(PyValueError::new_err(
            "export_step expects a BRepSolid or StepModel",
        ));
    };
    if let Some(p) = path {
        let out_p = Path::new(&p);
        if let Some(parent) = out_p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| PyValueError::new_err(format!("failed creating dir: {e}")))?;
            }
        }
        std::fs::write(out_p, text.as_bytes())
            .map_err(|e| PyValueError::new_err(format!("failed writing STEP '{p}': {e}")))?;
    }
    Ok(text)
}

#[pyfunction]
fn diagnose_step<'py>(py: Python<'py>, source: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let raw = resolve_raw_step_bytes(source)?;
    let diag = py.allow_threads(move || run_diagnose(&raw));
    serde_to_py(py, &diag)
}

#[pyfunction]
#[pyo3(signature = (source, min_edge_length_mm=1e-4, sewing_tolerances_mm=None, extrude_wireframe_mm=2.0))]
fn heal_step<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    min_edge_length_mm: f64,
    sewing_tolerances_mm: Option<Vec<f64>>,
    extrude_wireframe_mm: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let raw = resolve_raw_step_bytes(source)?;
    let opts = StepHealOptions {
        min_edge_length_mm,
        sewing_tolerances_mm: sewing_tolerances_mm.unwrap_or_else(|| vec![1e-3, 1e-2, 0.05, 0.1]),
        extrude_wireframe_mm,
    };
    let report = py
        .allow_threads(move || run_heal(&raw, &opts))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("status", &report.status)?;
    d.set_item("before", serde_to_py(py, &report.before)?)?;
    d.set_item("after", serde_to_py(py, &report.after)?)?;
    d.set_item("actions_applied", &report.actions_applied)?;
    d.set_item("issues_found", &report.issues_found)?;
    if let Some(ref bytes) = report.healed_step_bytes {
        d.set_item("healed_step_bytes", PyBytes::new(py, bytes))?;
    } else {
        d.set_item("healed_step_bytes", py.None())?;
    }
    Ok(d)
}

/// Register the `openbrep` native Python extension module.
#[pymodule]
pub fn openbrep(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyStepModel>()?;
    m.add_class::<PySketch2D>()?;
    m.add_class::<PyBRepSolid>()?;
    // Stage 1: STEP Load, Tessellate, AFR, Batch
    m.add_function(wrap_pyfunction!(load_step_file, m)?)?;
    m.add_function(wrap_pyfunction!(load_step_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(solid_from_step, m)?)?;
    m.add_function(wrap_pyfunction!(tessellate_step, m)?)?;
    m.add_function(wrap_pyfunction!(recognize_features, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_step_summary, m)?)?;
    m.add_function(wrap_pyfunction!(batch_inspect_steps, m)?)?;
    // Stage 2: Parametric 2D/3D B-Rep CAD + STEP AP214 Writer
    m.add_function(wrap_pyfunction!(make_box, m)?)?;
    m.add_function(wrap_pyfunction!(make_cylinder, m)?)?;
    m.add_function(wrap_pyfunction!(make_cone, m)?)?;
    m.add_function(wrap_pyfunction!(make_frustum, m)?)?;
    m.add_function(wrap_pyfunction!(make_sphere, m)?)?;
    m.add_function(wrap_pyfunction!(make_torus, m)?)?;
    m.add_function(wrap_pyfunction!(extrude, m)?)?;
    m.add_function(wrap_pyfunction!(revolve, m)?)?;
    m.add_function(wrap_pyfunction!(compound, m)?)?;
    m.add_function(wrap_pyfunction!(export_step, m)?)?;
    // Stage 3: 3D Booleans, Fillets/Chamfers, Hole Capping & STEP Doctor
    m.add_function(wrap_pyfunction!(boolean_union, m)?)?;
    m.add_function(wrap_pyfunction!(boolean_cut, m)?)?;
    m.add_function(wrap_pyfunction!(boolean_intersect, m)?)?;
    m.add_function(wrap_pyfunction!(chamfer_edges, m)?)?;
    m.add_function(wrap_pyfunction!(fillet_edges, m)?)?;
    m.add_function(wrap_pyfunction!(cap_holes, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_step, m)?)?;
    m.add_function(wrap_pyfunction!(heal_step, m)?)?;
    Ok(())
}
