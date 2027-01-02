//! PyO3 Python bindings (`--features python`, `abi3-py310`) for `openbrep`.

use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rayon::prelude::*;

use crate::afr::{recognize_features as run_afr, AfrReport};
use crate::error::OpenBrepError;
use crate::step_model::{BRepModel, StepModelSummary};
use crate::step_parser::ParseLimits;
use crate::tessellate::{tessellate_model, TessellationOptions, TessellationResult};

fn to_py_err(e: OpenBrepError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Convert any `serde::Serialize` value into native Python objects via `json.loads`
/// (fast, zero extra crate dependencies, preserves exact dict/list/int/float/bool/None schema).
fn serde_to_py<'py, T: serde::Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyAny>> {
    let json_str =
        serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let json_mod = py.import("json")?;
    json_mod.call_method1("loads", (json_str,))
}

/// Convert a `TessellationResult` into a Python `dict` without JSON-encoding large numeric arrays.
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

    /// Return lightweight model summary as a Python `dict`.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s: StepModelSummary = self.inner.summary();
        serde_to_py(py, &s)
    }

    /// Tessellate the model into mesh arrays, face catalog, and B-Rep edge polylines.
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

    /// Run pure-Rust Automatic Feature Recognition (AFR) on this B-Rep model.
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
}

/// Helper to resolve a Python argument that may be a `StepModel`, `bytes`, or file path `str`.
fn resolve_model_from_source(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
) -> PyResult<Arc<BRepModel>> {
    if let Ok(model_ref) = source.extract::<PyRef<'_, PyStepModel>>() {
        return Ok(Arc::clone(&model_ref.inner));
    }
    if let Ok(bytes) = source.downcast::<PyBytes>() {
        let owned = bytes.as_bytes().to_vec();
        return py
            .allow_threads(|| BRepModel::from_step_bytes(&owned))
            .map(Arc::new)
            .map_err(to_py_err);
    }
    if let Ok(s) = source.extract::<String>() {
        // Accept either a file path or raw STEP text containing `ISO-10303-21` / `DATA;`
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
        "source must be a StepModel, STEP file path (str), or STEP bytes",
    ))
}

/// Load a STEP file from disk into a `StepModel`.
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

/// Load a STEP document from raw bytes into a `StepModel`.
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

/// Parse (if needed) and tessellate a STEP file, bytes, or `StepModel`.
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

/// Run pure-Rust Automatic Feature Recognition (AFR) on a STEP file, bytes, or `StepModel`.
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

/// Return a fast header + entity + surface-type summary without running full tessellation.
#[pyfunction]
fn inspect_step_summary<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let model = resolve_model_from_source(py, source)?;
    let summary = model.summary();
    serde_to_py(py, &summary)
}

/// Inspect, tessellate, and run AFR across a batch of STEP files in parallel using Rayon (GIL released).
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

/// Register the `openbrep` native Python extension module.
#[pymodule]
pub fn openbrep(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyStepModel>()?;
    m.add_function(wrap_pyfunction!(load_step_file, m)?)?;
    m.add_function(wrap_pyfunction!(load_step_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(tessellate_step, m)?)?;
    m.add_function(wrap_pyfunction!(recognize_features, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_step_summary, m)?)?;
    m.add_function(wrap_pyfunction!(batch_inspect_steps, m)?)?;
    Ok(())
}
