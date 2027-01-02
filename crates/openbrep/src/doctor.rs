//! Pure-Rust STEP Doctor (`diagnose_step`, `heal_step`):
//!
//! 1. Sanitizes corrupt STEP ASCII payloads (NUL bytes, NaN/Inf tokens, truncated `ENDSEC;`/`END-ISO-10303-21;`).
//! 2. Diagnoses B-Rep health: solids/shells/faces/edges, free/unstitched boundary edges, degenerate
//!    micro-edges, duplicate faces, inverted closed shells, watertightness, volume, and bbox.
//! 3. Heals broken topology: removes degenerate edges & duplicate faces, sews open shells across
//!    progressive tolerances (`1e-3 -> 1e-2 -> 0.05 -> 0.1 mm`), fixes inverted shell normals via
//!    signed volume & BFS face-winding propagation, recovers 2D wireframe-only STEP into a 3D plate,
//!    and exports a clean ISO 10303-21 STEP AP214 file.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::cad::{extrude, BRepSolid, Contour2D, Sketch2D, SolidMesh};
use crate::error::Result;
use crate::math::{Frame3D, Vec2, Vec3};
use crate::step_model::{BRepFace, BRepModel};
use crate::step_writer::{export_model_to_step_bytes, export_solid_to_step_bytes};
use crate::tessellate::{tessellate_model, TessellationOptions};

/// Topological & geometric health snapshot of a STEP model.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepHealthMetrics {
    pub readable: bool,
    pub valid_brep: bool,
    pub solids: usize,
    pub shells: usize,
    pub faces: usize,
    pub edges: usize,
    pub free_edges: usize,
    pub degenerate_edges: usize,
    pub duplicate_faces: usize,
    pub inverted_shells: usize,
    pub is_watertight: bool,
    pub volume_mm3: f64,
    pub bbox_mm: [f64; 3],
}

/// Full STEP diagnostic report (read-only inspection).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepDiagnosis {
    pub metrics: StepHealthMetrics,
    pub issues_found: Vec<String>,
    pub sanitization_needed: bool,
}

/// Options controlling `heal_step`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepHealOptions {
    /// Minimum edge length threshold below which micro-edges are collapsed (default: `1e-4 mm`).
    pub min_edge_length_mm: f64,
    /// Progressive vertex-sewing tolerances in mm (default: `[1e-3, 1e-2, 0.05, 0.1]`).
    pub sewing_tolerances_mm: Vec<f64>,
    /// Plate thickness when recovering a 2D wireframe-only STEP (`0.0` disables wireframe extrusion).
    pub extrude_wireframe_mm: f64,
}

impl Default for StepHealOptions {
    fn default() -> Self {
        Self {
            min_edge_length_mm: 1e-4,
            sewing_tolerances_mm: vec![1e-3, 1e-2, 0.05, 0.1],
            extrude_wireframe_mm: 2.0,
        }
    }
}

/// Full result of `heal_step` including before/after metrics, applied actions, and healed AP214 STEP bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepHealReport {
    /// `"healthy" | "healed" | "partial" | "unrecoverable"`
    pub status: String,
    pub before: StepHealthMetrics,
    pub after: StepHealthMetrics,
    pub actions_applied: Vec<String>,
    pub issues_found: Vec<String>,
    pub healed_step_bytes: Option<Vec<u8>>,
}

/// Sanitize common STEP ASCII corruptions (NUL bytes, NaN/Inf coordinate literals, truncated footers).
pub fn sanitize_step_ascii(raw: &[u8]) -> (Vec<u8>, Vec<String>) {
    let mut actions = Vec::new();
    let mut text = String::from_utf8_lossy(raw).into_owned();
    if text.contains('\0') {
        text = text.replace('\0', "");
        actions.push("strip_nul_bytes".to_owned());
    }
    if text.contains("\r\n") || text.contains('\r') {
        text = text.replace("\r\n", "\n").replace('\r', "\n");
    }

    // Replace NaN / Inf / -Inf / 1.#IND tokens (case-insensitive word boundaries)
    let (sanitized_nan, had_nan) = replace_non_finite_tokens(&text);
    if had_nan {
        text = sanitized_nan;
        actions.push("sanitize_nan_inf_coords".to_owned());
    }

    let upper = text.to_ascii_uppercase();
    if upper.contains("ISO-10303-21;") && !upper.contains("END-ISO-10303-21;") {
        let tail = &upper[upper.len().saturating_sub(140)..];
        if !tail.contains("ENDSEC;") {
            text.push_str("\nENDSEC;\nEND-ISO-10303-21;\n");
        } else {
            text.push_str("\nEND-ISO-10303-21;\n");
        }
        actions.push("append_missing_end_iso_10303_21".to_owned());
    }

    (text.into_bytes(), actions)
}

fn replace_non_finite_tokens(input: &str) -> (String, bool) {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    let mut changed = false;
    let mut in_str = false;

    while i < n {
        let b = bytes[i];
        if b == b'\'' {
            in_str = !in_str;
            out.push('\'');
            i += 1;
            continue;
        }
        if !in_str {
            let rest = &input[i..];
            let matched_len = match_non_finite_prefix(rest, i == 0 || !is_ident_char(bytes[i - 1]));
            if let Some(mlen) = matched_len {
                let after_ok = i + mlen >= n || !is_ident_char(bytes[i + mlen]);
                if after_ok {
                    out.push_str("0.0");
                    i += mlen;
                    changed = true;
                    continue;
                }
            }
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    (out, changed)
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn match_non_finite_prefix(rest: &str, prev_boundary: bool) -> Option<usize> {
    if !prev_boundary {
        return None;
    }
    for tok in [
        "1.#QNAN", "1.#SNAN", "1.#IND", "1.#INF", "-1.#IND", "-1.#INF", "+INF", "-INF", "NAN",
        "INF",
    ] {
        if rest.len() >= tok.len() && rest[..tok.len()].eq_ignore_ascii_case(tok) {
            return Some(tok.len());
        }
    }
    None
}

/// Inspect a `BRepModel` and compute full STEP Doctor health metrics and issue list.
fn inspect_brep_model(model: &BRepModel) -> (StepHealthMetrics, Vec<String>) {
    let tess = tessellate_model(
        model,
        TessellationOptions {
            deflection_mm: 0.1,
            extract_edges: true,
            ..TessellationOptions::default()
        },
    );

    // Count degenerate micro-edges (< 1e-4 mm) and duplicate faces (same quantized centroid + normal + area)
    let mut degen_edges = 0usize;
    let mut edge_use_counts: FxHashMap<(u32, u32), usize> = FxHashMap::default();
    let mut geom_edge_counts: FxHashMap<([i64; 3], [i64; 3]), usize> = FxHashMap::default();

    for f in &model.faces {
        for b in &f.bounds {
            if let Some(ref poly) = b.poly_loop {
                for i in 0..poly.len() {
                    let a = poly[i];
                    let c = poly[(i + 1) % poly.len()];
                    if a.dist(c) < 1e-4 {
                        degen_edges += 1;
                    } else {
                        let k = quant_edge_key(a, c, 1000.0);
                        *geom_edge_counts.entry(k).or_insert(0) += 1;
                    }
                }
            }
            for eu in &b.edges {
                let is_closed_curve = eu.curve.is_periodic() && eu.start_point.dist(eu.end_point) < 1e-4;
                if !is_closed_curve && eu.start_point.dist(eu.end_point) < 1e-4 {
                    degen_edges += 1;
                }
                if eu.edge_curve_id != 0 {
                    *edge_use_counts
                        .entry((f.instance_id, eu.edge_curve_id))
                        .or_insert(0) += 1;
                } else if !is_closed_curve {
                    let k = quant_edge_key(eu.start_point, eu.end_point, 1000.0);
                    *geom_edge_counts.entry(k).or_insert(0) += 1;
                }
            }
        }
    }

    let free_edges_topo = edge_use_counts.values().filter(|&&c| c < 2).count();
    let free_edges_geom = geom_edge_counts.values().filter(|&&c| c < 2).count();
    let free_edges = if !edge_use_counts.is_empty() {
        free_edges_topo
    } else {
        free_edges_geom
    };

    // Detect duplicate faces (quantized centroid 0.01 mm + normal + area 0.01 mm^2)
    let mut seen_faces: FxHashSet<[i64; 7]> = FxHashSet::default();
    let mut duplicate_faces = 0usize;
    for f in &tess.faces {
        if f.area_mm2 < 1e-6 {
            continue;
        }
        let key = [
            (f.center[0] * 100.0).round() as i64,
            (f.center[1] * 100.0).round() as i64,
            (f.center[2] * 100.0).round() as i64,
            (f.normal[0].abs() * 100.0).round() as i64,
            (f.normal[1].abs() * 100.0).round() as i64,
            (f.normal[2].abs() * 100.0).round() as i64,
            (f.area_mm2 * 100.0).round() as i64,
        ];
        if !seen_faces.insert(key) {
            duplicate_faces += 1;
        }
    }

    // Check raw shell signed volumes BEFORE auto-flip to count inverted closed shells
    let inverted_shells = count_inverted_closed_shells(model);

    // Check mesh watertightness after welding at 1e-3 mm
    let mut sm = tess_to_solid_mesh(&tess);
    sm.weld_vertices(1e-3);
    let mesh_open_edges = sm.open_edge_count();
    let is_watertight = !sm.triangles.is_empty()
        && free_edges == 0
        && mesh_open_edges == 0
        && tess.volume_mm3 > 1e-6;

    let sz = [
        round3((tess.bbox_max[0] - tess.bbox_min[0]).max(0.0)),
        round3((tess.bbox_max[1] - tess.bbox_min[1]).max(0.0)),
        round3((tess.bbox_max[2] - tess.bbox_min[2]).max(0.0)),
    ];

    let valid_brep = !model.faces.is_empty()
        && model.solid_count >= 1
        && free_edges == 0
        && duplicate_faces == 0
        && inverted_shells == 0
        && degen_edges == 0
        && tess.volume_mm3 > 1e-4;

    let metrics = StepHealthMetrics {
        readable: !model.faces.is_empty() || !model.wireframe_curves.is_empty(),
        valid_brep,
        solids: model.solid_count,
        shells: model.shell_count,
        faces: model.faces.len(),
        edges: tess.edges.len(),
        free_edges,
        degenerate_edges: degen_edges,
        duplicate_faces,
        inverted_shells,
        is_watertight,
        volume_mm3: round3(tess.volume_mm3),
        bbox_mm: sz,
    };

    let mut issues = Vec::new();
    if model.solid_count == 0 && !model.faces.is_empty() {
        issues.push(format!(
            "Open surface/shell model without closed solids ({} faces, 0 solids).",
            model.faces.len()
        ));
    }
    if model.faces.is_empty() && !model.wireframe_curves.is_empty() {
        issues.push(format!(
            "2D wireframe-only STEP ({} curves, 0 faces, 0 solids).",
            model.wireframe_curves.len()
        ));
    }
    if free_edges > 0 {
        issues.push(format!(
            "Detected {free_edges} free/unstitched boundary edge(s)."
        ));
    }
    if degen_edges > 0 {
        issues.push(format!(
            "Detected {degen_edges} degenerate micro-edge(s) (< 0.0001 mm)."
        ));
    }
    if duplicate_faces > 0 {
        issues.push(format!("Detected {duplicate_faces} duplicate face(s)."));
    }
    if inverted_shells > 0 {
        issues.push(format!(
            "Detected {inverted_shells} inverted closed shell(s) (negative signed volume)."
        ));
    }
    if metrics.volume_mm3 < 1e-6 && !model.faces.is_empty() {
        issues.push("Zero or degenerate solid volume detected.".to_owned());
    }

    (metrics, issues)
}

fn count_inverted_closed_shells(model: &BRepModel) -> usize {
    // Evaluate raw per-shell signed volume without auto-flip using single-face sub-models
    let mut shell_groups: FxHashMap<u32, Vec<BRepFace>> = FxHashMap::default();
    for f in &model.faces {
        if f.is_closed_shell && !f.is_void_shell {
            shell_groups.entry(f.shell_id).or_default().push(f.clone());
        }
    }
    let mut inverted = 0usize;
    for mut flist in shell_groups.into_values() {
        // Compute raw signed volume across faces of this shell (mark is_closed_shell=false on temp copy
        // so `tessellate_model` returns the raw signed volume before auto-flip!)
        for (idx, f) in flist.iter_mut().enumerate() {
            f.face_index = idx as u32;
            f.is_closed_shell = false;
        }
        let tmp = BRepModel {
            header: model.header.clone(),
            unit_scale_to_mm: 1.0,
            unit_name: "mm".to_owned(),
            entity_count: flist.len(),
            solid_count: 0,
            shell_count: 1,
            instance_count: 1,
            faces: flist,
            wireframe_curves: Vec::new(),
        };
        let t = tessellate_model(
            &tmp,
            TessellationOptions {
                deflection_mm: 0.2,
                extract_edges: false,
                ..TessellationOptions::default()
            },
        );
        if t.signed_volume_mm3 < -1e-4 {
            inverted += 1;
        }
    }
    inverted
}

/// Diagnose a STEP byte buffer without modifying geometry.
pub fn diagnose_step(step_bytes: &[u8]) -> StepDiagnosis {
    let (clean, san_actions) = sanitize_step_ascii(step_bytes);
    let needs_san = !san_actions.is_empty();
    let parse_src: &[u8] = if needs_san { &clean } else { step_bytes };
    match BRepModel::from_step_bytes(parse_src) {
        Ok(model) => {
            let (mut metrics, mut issues_found) = inspect_brep_model(&model);
            if needs_san {
                metrics.valid_brep = false;
                issues_found.insert(
                    0,
                    format!(
                        "STEP ASCII syntax corruption detected ({}).",
                        san_actions.join(", ")
                    ),
                );
            }
            StepDiagnosis {
                metrics,
                issues_found,
                sanitization_needed: needs_san,
            }
        }
        Err(orig_err) => StepDiagnosis {
            metrics: StepHealthMetrics::default(),
            issues_found: vec![format!("STEP parse failed: {orig_err}")],
            sanitization_needed: needs_san,
        },
    }
}

/// Diagnose and heal a STEP byte buffer, returning before/after health metrics, applied actions,
/// and cleaned AP214 STEP bytes.
pub fn heal_step(step_bytes: &[u8], opts: &StepHealOptions) -> Result<StepHealReport> {
    let mut actions: Vec<String> = Vec::new();
    let mut issues: Vec<String> = Vec::new();

    // Stage 0: Always inspect & sanitize raw ASCII corruptions (NUL, NaN/Inf, missing END-ISO-10303-21;)
    let (clean, san_acts) = sanitize_step_ascii(step_bytes);
    let had_ascii_corruption = !san_acts.is_empty();
    if had_ascii_corruption {
        issues.push(format!(
            "Raw STEP ASCII required sanitization: {}.",
            san_acts.join(", ")
        ));
        actions.extend(san_acts);
    }
    let parse_src: &[u8] = if had_ascii_corruption { &clean } else { step_bytes };
    let model_opt = BRepModel::from_step_bytes(parse_src).ok();

    let Some(mut model) = model_opt else {
        let empty = StepHealthMetrics::default();
        issues.push("No transferable B-Rep entities found in STEP payload.".to_owned());
        return Ok(StepHealReport {
            status: "unrecoverable".to_owned(),
            before: empty.clone(),
            after: empty,
            actions_applied: actions,
            issues_found: issues,
            healed_step_bytes: None,
        });
    };

    let (before, found_issues) = inspect_brep_model(&model);
    issues.extend(found_issues);

    // Already completely healthy? Still export clean AP214 STEP bytes
    if before.valid_brep && before.is_watertight && actions.is_empty() {
        let exported = export_model_to_step_bytes(&model, "HealedPart")?;
        return Ok(StepHealReport {
            status: "healthy".to_owned(),
            before: before.clone(),
            after: before,
            actions_applied: vec!["verified_healthy_no_repair_needed".to_owned()],
            issues_found: issues,
            healed_step_bytes: Some(exported),
        });
    }

    // Stage 1: Wireframe-only 2D recovery (faces == 0, wireframe_curves >= 1)
    if model.faces.is_empty() && !model.wireframe_curves.is_empty() && opts.extrude_wireframe_mm > 0.0
    {
        if let Some((wf_solid, wf_acts)) =
            recover_wireframe_to_solid(&model, opts.extrude_wireframe_mm)
        {
            actions.extend(wf_acts);
            let healed_bytes = export_solid_to_step_bytes(&wf_solid)?;
            let after_model = BRepModel::from_step_bytes(&healed_bytes)?;
            let (after, _) = inspect_brep_model(&after_model);
            actions.push("export_healed_step_ap214".to_owned());
            let status = if after.valid_brep && after.solids >= 1 && after.free_edges == 0 {
                "healed"
            } else {
                "partial"
            };
            return Ok(StepHealReport {
                status: status.to_owned(),
                before,
                after,
                actions_applied: actions,
                issues_found: issues,
                healed_step_bytes: Some(healed_bytes),
            });
        }
    }

    // Stage 2: Remove degenerate micro-edges & duplicate faces from B-Rep topology
    let removed_edges = strip_degenerate_edges(&mut model, opts.min_edge_length_mm.max(1e-6));
    if removed_edges > 0 {
        actions.push(format!("remove_degenerate_edges({removed_edges})"));
    }
    let removed_dups = remove_duplicate_faces(&mut model);
    if removed_dups > 0 {
        actions.push(format!("remove_duplicate_faces({removed_dups})"));
    }

    // Stage 3: Fix inverted closed shells (flip `same_sense` on all faces of negative-volume shells)
    let flipped_shells = fix_inverted_shells(&mut model);
    if flipped_shells > 0 {
        actions.push(format!("fix_inverted_shell_normals({flipped_shells})"));
    }

    // Stage 4: Check if B-Rep is now clean; if still open/unstitched (free_edges > 0 or solids == 0),
    // run progressive tolerance sewing (`1e-3 -> 1e-2 -> 0.05 -> 0.1 mm`) & solid reconstruction!
    let (mid, _) = inspect_brep_model(&model);
    let healed_bytes = if mid.valid_brep && mid.free_edges == 0 && mid.solids >= 1 {
        export_model_to_step_bytes(&model, "HealedPart")?
    } else if !model.faces.is_empty() {
        let tess = tessellate_model(
            &model,
            TessellationOptions {
                deflection_mm: 0.08,
                extract_edges: false,
                ..TessellationOptions::default()
            },
        );
        let base_mesh = tess_to_solid_mesh(&tess);
        let mut best_mesh = base_mesh.clone();
        let mut best_open = best_mesh.open_edge_count();
        let mut best_tol: Option<f64> = None;

        for &tol in &opts.sewing_tolerances_mm {
            if !tol.is_finite() || tol <= 0.0 {
                continue;
            }
            let mut cand = base_mesh.clone();
            cand.weld_vertices(tol);
            harmonize_mesh_winding(&mut cand);
            cand.ensure_outward_orientation();
            let oe = cand.open_edge_count();
            if oe < best_open || (oe == 0 && best_tol.is_none()) {
                best_open = oe;
                best_mesh = cand;
                best_tol = Some(tol);
                if oe == 0 {
                    break;
                }
            }
        }

        if let Some(tol) = best_tol {
            actions.push(format!("tolerance_sewing(tol={tol}mm, open_edges={best_open})"));
            if best_open == 0 && best_mesh.volume() > 1e-6 {
                let healed_solid = BRepSolid::from_watertight_mesh("HealedPart", best_mesh);
                actions.push("reconstruct_closed_manifold_solid".to_owned());
                export_solid_to_step_bytes(&healed_solid)?
            } else {
                // Promote open shell to closed shell only if topological edge pairing improved
                if model.solid_count == 0 {
                    for f in &mut model.faces {
                        f.is_closed_shell = true;
                        if f.shell_id == 0 {
                            f.shell_id = 1;
                        }
                    }
                    model.solid_count = 1;
                }
                export_model_to_step_bytes(&model, "HealedPart")?
            }
        } else {
            export_model_to_step_bytes(&model, "HealedPart")?
        }
    } else {
        return Ok(StepHealReport {
            status: "unrecoverable".to_owned(),
            before,
            after: mid,
            actions_applied: actions,
            issues_found: issues,
            healed_step_bytes: None,
        });
    };

    actions.push("export_healed_step_ap214".to_owned());
    let after = match BRepModel::from_step_bytes(&healed_bytes) {
        Ok(after_m) => inspect_brep_model(&after_m).0,
        Err(_) => mid,
    };

    let status = if after.valid_brep && after.solids >= 1 && after.free_edges == 0 {
        "healed"
    } else if after.free_edges < before.free_edges
        || after.solids > before.solids
        || after.duplicate_faces < before.duplicate_faces
        || after.inverted_shells < before.inverted_shells
        || (after.readable && !before.readable)
        || (after.valid_brep && !before.valid_brep)
        || (after.readable && after.faces > 0)
    {
        "partial"
    } else {
        "unrecoverable"
    };

    Ok(StepHealReport {
        status: status.to_owned(),
        before,
        after,
        actions_applied: actions,
        issues_found: issues,
        healed_step_bytes: Some(healed_bytes),
    })
}

fn strip_degenerate_edges(model: &mut BRepModel, min_len: f64) -> usize {
    let mut removed = 0usize;
    for f in &mut model.faces {
        for b in &mut f.bounds {
            if let Some(ref mut poly) = b.poly_loop {
                let before = poly.len();
                let mut clean: Vec<Vec3> = Vec::with_capacity(poly.len());
                for &p in poly.iter() {
                    if clean.last().is_none_or(|&q| q.dist(p) >= min_len) {
                        clean.push(p);
                    }
                }
                while clean.len() > 2 && clean[0].dist(*clean.last().unwrap_or(&clean[0])) < min_len
                {
                    clean.pop();
                }
                removed += before.saturating_sub(clean.len());
                *poly = clean;
            } else {
                let before = b.edges.len();
                b.edges.retain(|eu| {
                    let is_closed_curve =
                        eu.curve.is_periodic() && eu.start_point.dist(eu.end_point) < min_len;
                    is_closed_curve || eu.start_point.dist(eu.end_point) >= min_len
                });
                removed += before.saturating_sub(b.edges.len());
            }
        }
        f.bounds
            .retain(|b| !b.edges.is_empty() || b.poly_loop.as_ref().is_some_and(|p| p.len() >= 3));
    }
    removed
}

fn remove_duplicate_faces(model: &mut BRepModel) -> usize {
    let tess = tessellate_model(
        model,
        TessellationOptions {
            deflection_mm: 0.15,
            extract_edges: false,
            ..TessellationOptions::default()
        },
    );
    let mut seen: FxHashSet<[i64; 7]> = FxHashSet::default();
    let mut keep = vec![true; model.faces.len()];
    let mut removed = 0usize;

    for f in &tess.faces {
        if f.area_mm2 < 1e-6 {
            continue;
        }
        let key = [
            (f.center[0] * 100.0).round() as i64,
            (f.center[1] * 100.0).round() as i64,
            (f.center[2] * 100.0).round() as i64,
            (f.normal[0].abs() * 100.0).round() as i64,
            (f.normal[1].abs() * 100.0).round() as i64,
            (f.normal[2].abs() * 100.0).round() as i64,
            (f.area_mm2 * 100.0).round() as i64,
        ];
        if !seen.insert(key) {
            if let Some(slot) = keep.get_mut(f.face_id as usize) {
                *slot = false;
                removed += 1;
            }
        }
    }

    if removed > 0 {
        let mut idx = 0usize;
        model.faces.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
        for (i, f) in model.faces.iter_mut().enumerate() {
            f.face_index = i as u32;
        }
    }
    removed
}

fn fix_inverted_shells(model: &mut BRepModel) -> usize {
    let mut shell_ids: Vec<u32> = Vec::new();
    for f in &model.faces {
        if f.is_closed_shell && !f.is_void_shell && !shell_ids.contains(&f.shell_id) {
            shell_ids.push(f.shell_id);
        }
    }

    let mut flipped_count = 0usize;
    for sid in shell_ids {
        let mut tmp_faces: Vec<BRepFace> = model
            .faces
            .iter()
            .filter(|f| f.shell_id == sid)
            .cloned()
            .collect();
        for (i, f) in tmp_faces.iter_mut().enumerate() {
            f.face_index = i as u32;
            f.is_closed_shell = false;
        }
        let tmp = BRepModel {
            header: model.header.clone(),
            unit_scale_to_mm: 1.0,
            unit_name: "mm".to_owned(),
            entity_count: tmp_faces.len(),
            solid_count: 0,
            shell_count: 1,
            instance_count: 1,
            faces: tmp_faces,
            wireframe_curves: Vec::new(),
        };
        let t = tessellate_model(
            &tmp,
            TessellationOptions {
                deflection_mm: 0.2,
                extract_edges: false,
                ..TessellationOptions::default()
            },
        );
        if t.signed_volume_mm3 < -1e-4 {
            for f in &mut model.faces {
                if f.shell_id == sid {
                    f.same_sense = !f.same_sense;
                    for b in &mut f.bounds {
                        b.edges.reverse();
                        for e in &mut b.edges {
                            e.orientation = !e.orientation;
                        }
                        if let Some(ref mut pl) = b.poly_loop {
                            pl.reverse();
                        }
                    }
                }
            }
            flipped_count += 1;
        }
    }
    flipped_count
}

/// BFS-consistent winding propagation across shared undirected edges in a manifold triangle mesh.
fn harmonize_mesh_winding(mesh: &mut SolidMesh) {
    let n = mesh.triangles.len();
    if n < 2 {
        return;
    }
    // Map undirected edge `(u_min, u_max)` -> list of `(tri_idx, directed_forward_as_min_to_max)`
    let mut edge_adj: FxHashMap<(u32, u32), Vec<(usize, bool)>> = FxHashMap::default();
    for (ti, &[a, b, c]) in mesh.triangles.iter().enumerate() {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u < v {
                edge_adj.entry((u, v)).or_default().push((ti, true));
            } else {
                edge_adj.entry((v, u)).or_default().push((ti, false));
            }
        }
    }

    let mut visited = vec![false; n];
    let mut flipped = vec![false; n];
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut queue = vec![start];
        while let Some(cur) = queue.pop() {
            let [a, b, c] = mesh.triangles[cur];
            let cur_flip = flipped[cur];
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (key, dir_cur_raw) = if u < v { ((u, v), true) } else { ((v, u), false) };
                let dir_cur = dir_cur_raw ^ cur_flip;
                if let Some(list) = edge_adj.get(&key) {
                    if list.len() != 2 {
                        continue;
                    }
                    for &(nb, dir_nb_raw) in list {
                        if visited[nb] {
                            continue;
                        }
                        // Consistent manifold orientation requires opposite edge directions across a shared edge
                        let nb_needs_flip = dir_nb_raw == dir_cur;
                        flipped[nb] = nb_needs_flip;
                        visited[nb] = true;
                        queue.push(nb);
                    }
                }
            }
        }
    }
    for (ti, &fl) in flipped.iter().enumerate() {
        if fl {
            mesh.triangles[ti].swap(1, 2);
        }
    }
}

/// Recover a 2D planar wireframe STEP (`faces == 0`, `wireframe_curves >= 1`) into a 3D plate solid.
fn recover_wireframe_to_solid(
    model: &BRepModel,
    extrude_mm: f64,
) -> Option<(BRepSolid, Vec<String>)> {
    let mut loops_3d: Vec<Vec<Vec3>> = Vec::new();
    let mut open_segs: Vec<Vec<Vec3>> = Vec::new();

    for c in &model.wireframe_curves {
        let (t0, t1) = c.default_domain();
        let pts = c.sample_param_range(t0, t1, 0.1);
        if pts.len() < 2 {
            continue;
        }
        if pts[0].dist(*pts.last().unwrap_or(&pts[0])) < 0.05 && pts.len() >= 4 {
            loops_3d.push(pts);
        } else {
            open_segs.push(pts);
        }
    }

    // Chain open segments greedily into closed loops (tolerance 0.15 mm)
    let mut used = vec![false; open_segs.len()];
    for i in 0..open_segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = open_segs[i].clone();
        for _ in 0..open_segs.len() {
            let start = chain[0];
            let end = *chain.last().unwrap_or(&start);
            if start.dist(end) < 0.15 && chain.len() >= 3 {
                break;
            }
            let mut best_j = None;
            let mut best_rev = false;
            let mut best_d = 0.2;
            for j in 0..open_segs.len() {
                if used[j] {
                    continue;
                }
                let a = open_segs[j][0];
                let b = *open_segs[j].last().unwrap_or(&a);
                let da = end.dist(a);
                let db = end.dist(b);
                if da < best_d {
                    best_d = da;
                    best_j = Some(j);
                    best_rev = false;
                }
                if db < best_d {
                    best_d = db;
                    best_j = Some(j);
                    best_rev = true;
                }
            }
            let Some(j) = best_j else { break };
            used[j] = true;
            let mut seg = open_segs[j].clone();
            if best_rev {
                seg.reverse();
            }
            chain.extend(seg.into_iter().skip(1));
        }
        if chain.len() >= 3 && chain[0].dist(*chain.last().unwrap_or(&chain[0])) < 0.25 {
            loops_3d.push(chain);
        }
    }

    if loops_3d.is_empty() {
        return None;
    }

    // Determine dominant plane (XY, XZ, or YZ) from bounding box minimum span
    let mut min_p = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max_p = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for lp in &loops_3d {
        for &p in lp {
            min_p.x = min_p.x.min(p.x);
            min_p.y = min_p.y.min(p.y);
            min_p.z = min_p.z.min(p.z);
            max_p.x = max_p.x.max(p.x);
            max_p.y = max_p.y.max(p.y);
            max_p.z = max_p.z.max(p.z);
        }
    }
    let dx = max_p.x - min_p.x;
    let dy = max_p.y - min_p.y;
    let dz = max_p.z - min_p.z;
    let frame = if dz <= dx && dz <= dy {
        Frame3D::from_axes(Vec3::new(0.0, 0.0, min_p.z), Some(Vec3::Z), Some(Vec3::X))
    } else if dy <= dx && dy <= dz {
        Frame3D::from_axes(Vec3::new(0.0, min_p.y, 0.0), Some(Vec3::Y), Some(Vec3::X))
    } else {
        Frame3D::from_axes(Vec3::new(min_p.x, 0.0, 0.0), Some(Vec3::X), Some(Vec3::Y))
    };

    let mut contours: Vec<(f64, Contour2D)> = Vec::new();
    for lp in &loops_3d {
        let pts2: Vec<Vec2> = lp
            .iter()
            .map(|&p| {
                let l = frame.world_to_local(p);
                Vec2::new(l.x, l.y)
            })
            .collect();
        if let Ok(c) = Contour2D::from_points(&pts2) {
            let area = c.signed_area().abs();
            if area > 1e-4 {
                contours.push((area, c));
            }
        }
    }
    if contours.is_empty() {
        return None;
    }
    contours.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut sk = Sketch2D::new(frame, contours[0].1.clone());
    let mut holes_added = 0usize;
    for (_, hole) in contours.into_iter().skip(1) {
        let mut trial = sk.clone();
        trial.add_hole(hole.clone());
        if trial.validate().is_ok() {
            sk = trial;
            holes_added += 1;
        }
    }
    let solid = extrude(&sk, extrude_mm, 1.0, false).ok()?;
    let acts = vec![
        format!(
            "wireframe_to_sketch({} curves -> 1 outer + {holes_added} holes)",
            model.wireframe_curves.len()
        ),
        format!("extrude_wireframe_plate({extrude_mm}mm)"),
    ];
    Some((solid, acts))
}

fn tess_to_solid_mesh(tess: &crate::tessellate::TessellationResult) -> SolidMesh {
    let mut positions = Vec::with_capacity(tess.vertices.len() / 3);
    for k in (0..tess.vertices.len()).step_by(3) {
        positions.push(Vec3::new(
            f64::from(tess.vertices[k]),
            f64::from(tess.vertices[k + 1]),
            f64::from(tess.vertices[k + 2]),
        ));
    }
    let mut triangles = Vec::with_capacity(tess.indices.len() / 3);
    for k in (0..tess.indices.len()).step_by(3) {
        triangles.push([tess.indices[k], tess.indices[k + 1], tess.indices[k + 2]]);
    }
    SolidMesh {
        positions,
        triangles,
        face_ids: tess.face_ids.clone(),
    }
}

fn quant_edge_key(a: Vec3, b: Vec3, scale: f64) -> ([i64; 3], [i64; 3]) {
    let qa = [
        (a.x * scale).round() as i64,
        (a.y * scale).round() as i64,
        (a.z * scale).round() as i64,
    ];
    let qb = [
        (b.x * scale).round() as i64,
        (b.y * scale).round() as i64,
        (b.z * scale).round() as i64,
    ];
    if qa <= qb { (qa, qb) } else { (qb, qa) }
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cad::make_box;
    use crate::step_writer::export_solid_to_step;

    #[test]
    fn test_doctor_diagnose_healthy_truncated_and_inverted_step() {
        let b = make_box(30.0, 20.0, 10.0, Frame3D::default()).unwrap();
        let healthy = export_solid_to_step(&b).unwrap();

        let diag = diagnose_step(healthy.as_bytes());
        assert!(diag.metrics.readable);
        assert!(diag.metrics.valid_brep);
        assert_eq!(diag.metrics.free_edges, 0);
        assert!((diag.metrics.volume_mm3 - 6000.0).abs() < 1.0);

        // Truncate ENDSEC / END-ISO-10303-21 -> heal_step should sanitize and recover!
        let trunc = healthy.replace("ENDSEC;\nEND-ISO-10303-21;", "");
        let healed = heal_step(trunc.as_bytes(), &StepHealOptions::default()).unwrap();
        assert!(healed.after.readable);
        assert!(healed.healed_step_bytes.is_some());
        assert!(healed
            .actions_applied
            .iter()
            .any(|a| a.contains("append_missing_end_iso_10303_21")));

        // Invert same_sense on ADVANCED_FACE lines only -> inverted shell detected & fixed!
        let inverted: String = healthy
            .lines()
            .map(|ln| {
                if ln.contains("ADVANCED_FACE(") {
                    ln.replace(",.T.);", ",.F.);")
                } else {
                    ln.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let inv_diag = diagnose_step(inverted.as_bytes());
        assert!(inv_diag.metrics.inverted_shells >= 1);
        let inv_heal = heal_step(inverted.as_bytes(), &StepHealOptions::default()).unwrap();
        assert!(inv_heal.after.readable);
        assert_eq!(inv_heal.after.inverted_shells, 0);
        assert!(
            (inv_heal.after.volume_mm3 - 6000.0).abs() < 5.0,
            "inv_heal vol={}",
            inv_heal.after.volume_mm3
        );
    }
}
