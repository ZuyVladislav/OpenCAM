//! Fast pure-Rust B-Rep tessellator with exact B-Rep edge extraction and per-triangle `face_id` maps.
//!
//! Features:
//! - Planar faces with arbitrary numbers of inner holes via hole-bridging + 2D ear-clipping.
//! - Curved analytical & NURBS faces with periodic seam unwrapping (`0 <-> 2π`), full-revolution
//!   cylinder/cone/sphere/torus detection, fast regular-grid path for rectangular UV domains,
//!   and 2D Delaunay trimmed-domain triangulation for arbitrary curved contours and side holes.
//! - Clean 3D B-Rep edge polylines, face adjacency graph, signed volume, area, and AABB.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::geometry::{chord_angle_step, CurveKind, Surface3D, SurfaceKind};
use crate::math::{wrap_angle_pi, Aabb3, Vec2, Vec3};
use crate::step_model::{BRepBound, BRepEdgeUse, BRepFace, BRepModel};

/// Tessellation quality and safety parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TessellationOptions {
    /// Chordal deviation tolerance in millimeters (default: 0.1 mm).
    pub deflection_mm: f64,
    /// Maximum UV grid subdivisions along a single parametric axis per face (default: 64).
    pub max_grid_steps: usize,
    /// Whether to extract deduplicated 3D B-Rep edge polylines (default: true).
    pub extract_edges: bool,
}

impl Default for TessellationOptions {
    fn default() -> Self {
        Self {
            deflection_mm: 0.1,
            max_grid_steps: 64,
            extract_edges: true,
        }
    }
}

/// Counts of B-Rep faces grouped by surface family.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FaceTypesSummary {
    pub plane: usize,
    pub cylinder: usize,
    pub cone: usize,
    pub sphere: usize,
    pub torus: usize,
    pub bspline: usize,
    pub other: usize,
}

/// Extracted 3D B-Rep edge polyline with adjacent face topology.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BRepEdgePolyline {
    pub edge_id: u32,
    pub curve_type: CurveKind,
    pub points: Vec<[f32; 3]>,
    pub length_mm: f64,
    pub is_closed: bool,
    pub adjacent_face_ids: Vec<u32>,
}

/// Per-face analytical and tessellation summary (also drives 3D picking and pure-Rust AFR).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceSummary {
    pub face_id: u32,
    pub entity_id: u32,
    pub surface_type: SurfaceKind,
    pub same_sense: bool,
    pub is_internal: bool,
    pub area_mm2: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub center: [f64; 3],
    pub normal: [f64; 3],
    pub axis_origin: Option<[f64; 3]>,
    pub axis_dir: Option<[f64; 3]>,
    pub radius_mm: Option<f64>,
    pub minor_radius_mm: Option<f64>,
    pub semi_angle_deg: Option<f64>,
    pub u_span_deg: f64,
    pub v_span: f64,
    pub inner_bound_count: usize,
    pub triangle_start: u32,
    pub triangle_count: u32,
    pub adjacent_face_ids: Vec<u32>,
}

/// Complete tessellation output ready for Three.js / WebGL, CAM, and AFR.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TessellationResult {
    /// Interleaved 3D vertex positions `[x0, y0, z0, x1, y1, z1, ...]` in millimeters.
    pub vertices: Vec<f32>,
    /// Interleaved unit vertex normals `[nx0, ny0, nz0, ...]`.
    pub normals: Vec<f32>,
    /// Triangle index triplets `[i0, i1, i2, ...]`.
    pub indices: Vec<u32>,
    /// Per-triangle `face_id` mapping (`face_ids.len() == indices.len() / 3`).
    pub face_ids: Vec<u32>,
    /// Deduplicated 3D B-Rep edge polylines for crisp CAD wireframe overlays.
    pub edges: Vec<BRepEdgePolyline>,
    /// Analytical metadata and triangle slices for every tessellated B-Rep face.
    pub faces: Vec<FaceSummary>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub surface_area_mm2: f64,
    pub signed_volume_mm3: f64,
    pub volume_mm3: f64,
    pub face_types_summary: FaceTypesSummary,
    pub tessellated_face_count: usize,
    pub total_face_count: usize,
}

impl TessellationResult {
    /// Return vertices as double-precision `Vec<f64>` when requested by high-precision CAM callers.
    pub fn vertices_f64(&self) -> Vec<f64> {
        self.vertices.iter().map(|&v| f64::from(v)).collect()
    }
}

/// Tessellate all B-Rep faces and extract deduplicated B-Rep edges from `model`.
pub fn tessellate_model(model: &BRepModel, options: TessellationOptions) -> TessellationResult {
    let tol = options.deflection_mm.clamp(1e-3, 10.0);
    let max_grid = options.max_grid_steps.clamp(8, 128);

    let mut vertices: Vec<f32> = Vec::with_capacity(model.faces.len() * 48);
    let mut normals: Vec<f32> = Vec::with_capacity(model.faces.len() * 48);
    let mut indices: Vec<u32> = Vec::with_capacity(model.faces.len() * 72);
    let mut face_ids: Vec<u32> = Vec::with_capacity(model.faces.len() * 24);
    let mut faces_out: Vec<FaceSummary> = Vec::with_capacity(model.faces.len());
    let mut face_types_summary = FaceTypesSummary::default();

    // Edge deduplication & face adjacency map keyed by (instance_id, edge_curve_id)
    let mut edge_to_faces: FxHashMap<(u32, u32), Vec<u32>> = FxHashMap::default();
    let mut edge_geom: FxHashMap<(u32, u32), (CurveKind, Vec<Vec3>, bool)> = FxHashMap::default();
    // Fallback quantized geometric key for POLY_LOOP / duplicate-id edges
    let mut geom_edge_to_faces: FxHashMap<[i64; 6], Vec<u32>> = FxHashMap::default();

    let mut global_aabb = Aabb3::empty();
    let mut total_area = 0.0_f64;
    let mut signed_vol6 = 0.0_f64;
    let mut tessellated_face_count = 0usize;

    // Per-shell volume & orientation tracking: (shell_id) -> (is_closed, is_void, origin_ref, signed_vol6, tri_start_indices)
    struct ShellAccum {
        is_closed: bool,
        is_void: bool,
        origin_ref: Option<Vec3>,
        vol6: f64,
        face_indices: Vec<usize>,
    }
    let mut shell_accums: FxHashMap<u32, ShellAccum> = FxHashMap::default();
    let mut any_closed_shell = false;

    for face in &model.faces {
        match face.surface.kind() {
            SurfaceKind::Plane => face_types_summary.plane += 1,
            SurfaceKind::Cylinder => face_types_summary.cylinder += 1,
            SurfaceKind::Cone => face_types_summary.cone += 1,
            SurfaceKind::Sphere => face_types_summary.sphere += 1,
            SurfaceKind::Torus => face_types_summary.torus += 1,
            SurfaceKind::BSpline => face_types_summary.bspline += 1,
            _ => face_types_summary.other += 1,
        }

        // Collect edges & adjacency
        for bound in &face.bounds {
            if let Some(ref poly) = bound.poly_loop {
                for i in 0..poly.len() {
                    let a = poly[i];
                    let b = poly[(i + 1) % poly.len()];
                    let gkey = quantize_segment_key(a, b);
                    let entry = geom_edge_to_faces.entry(gkey).or_default();
                    if !entry.contains(&face.face_index) {
                        entry.push(face.face_index);
                    }
                }
            } else {
                for eu in &bound.edges {
                    let key = (face.instance_id, eu.edge_curve_id);
                    if eu.edge_curve_id != 0 {
                        let entry = edge_to_faces.entry(key).or_default();
                        if !entry.contains(&face.face_index) {
                            entry.push(face.face_index);
                        }
                        if options.extract_edges && !edge_geom.contains_key(&key) {
                            let pts = eu.curve.sample_edge(
                                Some(eu.start_point),
                                Some(eu.end_point),
                                eu.curve_same_sense,
                                tol,
                            );
                            let closed = eu.start_point.dist(eu.end_point) < 1e-4
                                || eu.curve.is_periodic() && pts.len() > 3 && pts[0].dist(*pts.last().unwrap_or(&pts[0])) < 1e-3;
                            edge_geom.insert(key, (eu.curve.kind(), pts, closed));
                        }
                    }
                    let gkey = quantize_segment_key(eu.start_point, eu.end_point);
                    let gentry = geom_edge_to_faces.entry(gkey).or_default();
                    if !gentry.contains(&face.face_index) {
                        gentry.push(face.face_index);
                    }
                }
            }
        }

        let tri_start = face_ids.len() as u32;
        let mesh = tessellate_single_face(face, tol, max_grid);
        let tri_count = (mesh.indices.len() / 3) as u32;

        let mut face_aabb = Aabb3::empty();
        let mut face_area = 0.0_f64;
        let mut centroid_accum = Vec3::ZERO;
        let mut normal_accum = Vec3::ZERO;

        if face.is_closed_shell {
            any_closed_shell = true;
        }
        let sh_acc = shell_accums.entry(face.shell_id).or_insert_with(|| ShellAccum {
            is_closed: face.is_closed_shell,
            is_void: face.is_void_shell,
            origin_ref: None,
            vol6: 0.0,
            face_indices: Vec::new(),
        });
        sh_acc.face_indices.push(faces_out.len());

        if tri_count > 0 {
            tessellated_face_count += 1;
            let base_vert = (vertices.len() / 3) as u32;
            for (&p, &n) in mesh.positions.iter().zip(mesh.normals.iter()) {
                if sh_acc.origin_ref.is_none() && p.is_finite() {
                    sh_acc.origin_ref = Some(p);
                }
                face_aabb.expand_point(p);
                global_aabb.expand_point(p);
                vertices.push(p.x as f32);
                vertices.push(p.y as f32);
                vertices.push(p.z as f32);
                normals.push(n.x as f32);
                normals.push(n.y as f32);
                normals.push(n.z as f32);
            }
            let o_ref = sh_acc.origin_ref.unwrap_or(Vec3::ZERO);
            for k in (0..mesh.indices.len()).step_by(3) {
                let (t0, t1, t2) = (mesh.indices[k], mesh.indices[k + 1], mesh.indices[k + 2]);
                let (i0, i1, i2) = (t0 as usize, t1 as usize, t2 as usize);
                let p0 = mesh.positions[i0];
                let p1 = mesh.positions[i1];
                let p2 = mesh.positions[i2];
                let cross = p1.sub(p0).cross(p2.sub(p0));
                let a2 = cross.norm();
                if a2 > 1e-12 && a2.is_finite() {
                    let ta = 0.5 * a2;
                    face_area += ta;
                    let tri_center = p0.add(p1).add(p2).scale(1.0 / 3.0);
                    centroid_accum = centroid_accum.add(tri_center.scale(ta));
                    normal_accum = normal_accum.add(cross.scale(0.5));
                    signed_vol6 += p0.dot(p1.cross(p2));
                    let q0 = p0.sub(o_ref);
                    let q1 = p1.sub(o_ref);
                    let q2 = p2.sub(o_ref);
                    sh_acc.vol6 += q0.dot(q1.cross(q2));
                }
                indices.push(base_vert + t0);
                indices.push(base_vert + t1);
                indices.push(base_vert + t2);
                face_ids.push(face.face_index);
            }
        } else {
            // Still compute bbox from boundary points so face summary stays meaningful
            for b in &face.bounds {
                if let Some(ref poly) = b.poly_loop {
                    for &p in poly {
                        face_aabb.expand_point(p);
                        global_aabb.expand_point(p);
                    }
                }
                for eu in &b.edges {
                    face_aabb.expand_point(eu.start_point);
                    face_aabb.expand_point(eu.end_point);
                    global_aabb.expand_point(eu.start_point);
                    global_aabb.expand_point(eu.end_point);
                }
            }
        }

        total_area += face_area;
        let center = if face_area > 1e-9 {
            centroid_accum.scale(1.0 / face_area)
        } else {
            face_aabb.center()
        };
        let avg_normal = normal_accum
            .normalize()
            .unwrap_or_else(|| {
                let n0 = face.surface.normal(0.0, 0.0);
                if face.same_sense { n0 } else { n0.neg() }
            });

        let sa = extract_surface_analytics(face, &mesh, center, avg_normal);

        faces_out.push(FaceSummary {
            face_id: face.face_index,
            entity_id: face.entity_id,
            surface_type: face.surface.kind(),
            same_sense: face.same_sense,
            is_internal: sa.is_internal,
            area_mm2: face_area,
            bbox_min: if face_aabb.is_valid() {
                face_aabb.min.to_array()
            } else {
                [0.0; 3]
            },
            bbox_max: if face_aabb.is_valid() {
                face_aabb.max.to_array()
            } else {
                [0.0; 3]
            },
            center: center.to_array(),
            normal: avg_normal.to_array(),
            axis_origin: sa.axis_origin.map(Vec3::to_array),
            axis_dir: sa.axis_dir.map(Vec3::to_array),
            radius_mm: sa.radius_mm,
            minor_radius_mm: sa.minor_radius_mm,
            semi_angle_deg: sa.semi_angle_deg,
            u_span_deg: mesh.u_span_deg,
            v_span: mesh.v_span,
            inner_bound_count: face.bounds.len().saturating_sub(1),
            triangle_start: tri_start,
            triangle_count: tri_count,
            adjacent_face_ids: Vec::new(),
        });
    }

    // Populate face adjacency graph from shared EDGE_CURVE ids + quantized geometric segment fallback
    let mut adj_sets: Vec<FxHashSet<u32>> = vec![FxHashSet::default(); faces_out.len()];
    for fids in edge_to_faces.values() {
        if fids.len() >= 2 && fids.len() <= 8 {
            for &a in fids {
                for &b in fids {
                    if a != b {
                        if let Some(set) = adj_sets.get_mut(a as usize) {
                            set.insert(b);
                        }
                    }
                }
            }
        }
    }
    for fids in geom_edge_to_faces.values() {
        if fids.len() == 2 {
            let (a, b) = (fids[0], fids[1]);
            if a != b {
                if let Some(set) = adj_sets.get_mut(a as usize) {
                    set.insert(b);
                }
                if let Some(set) = adj_sets.get_mut(b as usize) {
                    set.insert(a);
                }
            }
        }
    }
    for (i, set) in adj_sets.into_iter().enumerate() {
        let mut v: Vec<u32> = set.into_iter().collect();
        v.sort_unstable();
        faces_out[i].adjacent_face_ids = v;
    }

    // Build deduplicated B-Rep edge polylines
    let mut edges_out = Vec::new();
    if options.extract_edges {
        let mut keys: Vec<(u32, u32)> = edge_geom.keys().copied().collect();
        keys.sort_unstable();
        for (idx, key) in keys.into_iter().enumerate() {
            if let Some((ctype, pts, is_closed)) = edge_geom.remove(&key) {
                if pts.len() < 2 {
                    continue;
                }
                let length: f64 = pts.windows(2).map(|w| w[0].dist(w[1])).sum();
                if length < 1e-4 {
                    continue;
                }
                let mut adj = edge_to_faces.get(&key).cloned().unwrap_or_default();
                adj.sort_unstable();
                edges_out.push(BRepEdgePolyline {
                    edge_id: idx as u32,
                    curve_type: ctype,
                    points: pts.iter().map(|p| p.to_f32_array()).collect(),
                    length_mm: length,
                    is_closed,
                    adjacent_face_ids: adj,
                });
            }
        }
        // Also append standalone wireframe curves if any (only expand AABB for wireframe-only models)
        let is_wireframe_only = tessellated_face_count == 0;
        for c in &model.wireframe_curves {
            let (t0, t1) = c.default_domain();
            let pts = c.sample_param_range(t0, t1, tol);
            if pts.len() >= 2 {
                if is_wireframe_only {
                    for &p in &pts {
                        global_aabb.expand_point(p);
                    }
                }
                let length: f64 = pts.windows(2).map(|w| w[0].dist(w[1])).sum();
                edges_out.push(BRepEdgePolyline {
                    edge_id: edges_out.len() as u32,
                    curve_type: c.kind(),
                    points: pts.iter().map(|p| p.to_f32_array()).collect(),
                    length_mm: length,
                    is_closed: c.is_periodic(),
                    adjacent_face_ids: Vec::new(),
                });
            }
        }
    }

    // Per-shell closed-volume aggregation & automatic outward orientation check for inverted CLOSED_SHELLs.
    // Open shells (OPEN_SHELL) are excluded from solid volume whenever at least one CLOSED_SHELL exists.
    let (signed_volume_mm3, volume_mm3) = if any_closed_shell {
        let mut closed_vol_sum = 0.0_f64;
        for sh in shell_accums.values() {
            if !sh.is_closed {
                continue;
            }
            let sv = sh.vol6 / 6.0;
            if sh.is_void {
                // Internal cavity shell subtracts volume; if oriented outward, flip it inward
                if sv > 1e-6 {
                    flip_shell_winding(&sh.face_indices, &mut faces_out, &mut indices, &mut normals);
                }
                closed_vol_sum -= sv.abs();
            } else {
                // Outer solid shell: if inverted (negative signed volume), flip all triangles & normals outward
                if sv < -1e-6 {
                    flip_shell_winding(&sh.face_indices, &mut faces_out, &mut indices, &mut normals);
                }
                closed_vol_sum += sv.abs();
            }
        }
        (closed_vol_sum, closed_vol_sum.abs())
    } else {
        let sv = signed_vol6 / 6.0;
        (sv, sv.abs())
    };
    let bbox_min = if global_aabb.is_valid() {
        global_aabb.min.to_array()
    } else {
        [0.0; 3]
    };
    let bbox_max = if global_aabb.is_valid() {
        global_aabb.max.to_array()
    } else {
        [0.0; 3]
    };

    TessellationResult {
        vertices,
        normals,
        indices,
        face_ids,
        edges: edges_out,
        faces: faces_out,
        bbox_min,
        bbox_max,
        surface_area_mm2: total_area,
        signed_volume_mm3,
        volume_mm3,
        face_types_summary,
        tessellated_face_count,
        total_face_count: model.faces.len(),
    }
}

fn flip_shell_winding(
    shell_face_indices: &[usize],
    faces_out: &mut [FaceSummary],
    indices: &mut [u32],
    normals: &mut [f32],
) {
    let mut flipped_verts = FxHashSet::default();
    for &fidx in shell_face_indices {
        if let Some(f) = faces_out.get_mut(fidx) {
            f.normal = [-f.normal[0], -f.normal[1], -f.normal[2]];
            let t0 = f.triangle_start as usize;
            let t1 = t0 + f.triangle_count as usize;
            for ti in t0..t1 {
                let base = ti * 3;
                if base + 2 < indices.len() {
                    indices.swap(base + 1, base + 2);
                    for vi in [indices[base], indices[base + 1], indices[base + 2]] {
                        if flipped_verts.insert(vi) {
                            let vb = (vi as usize) * 3;
                            if vb + 2 < normals.len() {
                                normals[vb] = -normals[vb];
                                normals[vb + 1] = -normals[vb + 1];
                                normals[vb + 2] = -normals[vb + 2];
                            }
                        }
                    }
                }
            }
        }
    }
}

fn quantize_segment_key(a: Vec3, b: Vec3) -> [i64; 6] {
    let qa = [
        (a.x * 100.0).round() as i64,
        (a.y * 100.0).round() as i64,
        (a.z * 100.0).round() as i64,
    ];
    let qb = [
        (b.x * 100.0).round() as i64,
        (b.y * 100.0).round() as i64,
        (b.z * 100.0).round() as i64,
    ];
    if qa <= qb {
        [qa[0], qa[1], qa[2], qb[0], qb[1], qb[2]]
    } else {
        [qb[0], qb[1], qb[2], qa[0], qa[1], qa[2]]
    }
}

struct SurfaceAnalytics {
    axis_origin: Option<Vec3>,
    axis_dir: Option<Vec3>,
    radius_mm: Option<f64>,
    minor_radius_mm: Option<f64>,
    semi_angle_deg: Option<f64>,
    is_internal: bool,
}

fn extract_surface_analytics(
    face: &BRepFace,
    mesh: &FaceMesh,
    center: Vec3,
    avg_normal: Vec3,
) -> SurfaceAnalytics {
    let _ = mesh;
    match &face.surface {
        Surface3D::Plane { frame } => SurfaceAnalytics {
            axis_origin: Some(frame.origin),
            axis_dir: Some(if face.same_sense {
                frame.z_axis
            } else {
                frame.z_axis.neg()
            }),
            radius_mm: None,
            minor_radius_mm: None,
            semi_angle_deg: None,
            is_internal: false,
        },
        Surface3D::Cylinder { frame, radius } => SurfaceAnalytics {
            axis_origin: Some(frame.origin),
            axis_dir: Some(frame.z_axis),
            radius_mm: Some(*radius),
            minor_radius_mm: None,
            semi_angle_deg: None,
            is_internal: !face.same_sense,
        },
        Surface3D::Cone {
            frame,
            radius,
            semi_angle,
        } => {
            let rel = center.sub(frame.origin);
            let axial = rel.dot(frame.z_axis);
            let r_actual = rel.sub(frame.z_axis.scale(axial)).norm();
            let r_rep = if r_actual > 1e-4 { r_actual } else { *radius };
            SurfaceAnalytics {
                axis_origin: Some(frame.origin),
                axis_dir: Some(frame.z_axis),
                radius_mm: Some(r_rep),
                minor_radius_mm: None,
                semi_angle_deg: Some(semi_angle.to_degrees().abs()),
                is_internal: !face.same_sense,
            }
        }
        Surface3D::Sphere { frame, radius } => SurfaceAnalytics {
            axis_origin: Some(frame.origin),
            axis_dir: Some(frame.z_axis),
            radius_mm: Some(*radius),
            minor_radius_mm: None,
            semi_angle_deg: None,
            is_internal: !face.same_sense,
        },
        Surface3D::Torus {
            frame,
            major_radius,
            minor_radius,
        } => SurfaceAnalytics {
            axis_origin: Some(frame.origin),
            axis_dir: Some(frame.z_axis),
            radius_mm: Some(*major_radius),
            minor_radius_mm: Some(*minor_radius),
            semi_angle_deg: None,
            is_internal: !face.same_sense,
        },
        Surface3D::Revolution {
            axis_origin,
            axis_dir,
            ..
        } => {
            let rel = center.sub(*axis_origin);
            let rad = rel.sub(axis_dir.scale(rel.dot(*axis_dir)));
            let is_internal = avg_normal.dot(rad) < 0.0;
            SurfaceAnalytics {
                axis_origin: Some(*axis_origin),
                axis_dir: Some(*axis_dir),
                radius_mm: Some(rad.norm()),
                minor_radius_mm: None,
                semi_angle_deg: None,
                is_internal,
            }
        }
        _ => SurfaceAnalytics {
            axis_origin: None,
            axis_dir: None,
            radius_mm: None,
            minor_radius_mm: None,
            semi_angle_deg: None,
            is_internal: false,
        },
    }
}

struct FaceMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    indices: Vec<u32>,
    u_span_deg: f64,
    v_span: f64,
}

impl FaceMesh {
    fn empty() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            u_span_deg: 0.0,
            v_span: 0.0,
        }
    }
}

// ============================================================================
// Per-Face Tessellation Dispatcher
// ============================================================================

fn tessellate_single_face(face: &BRepFace, tol: f64, max_grid: usize) -> FaceMesh {
    match &face.surface {
        Surface3D::Plane { .. } => tessellate_planar_face(face, tol),
        _ => tessellate_curved_face(face, tol, max_grid),
    }
}

/// Sample one B-Rep bound as an ordered closed 3D polyline.
fn sample_bound_3d(bound: &BRepBound, tol: f64) -> Vec<Vec3> {
    if let Some(ref poly) = bound.poly_loop {
        return dedup_loop_3d(poly.clone(), 1e-6);
    }
    let mut pts: Vec<Vec3> = Vec::new();
    for eu in &bound.edges {
        let mut seg = sample_edge_use_3d(eu, tol);
        if seg.is_empty() {
            continue;
        }
        if let Some(&last) = pts.last() {
            if last.dist(seg[0]) < 1e-4 {
                seg.remove(0);
            }
        }
        pts.extend(seg);
    }
    dedup_loop_3d(pts, 1e-5)
}

fn sample_edge_use_3d(eu: &BRepEdgeUse, tol: f64) -> Vec<Vec3> {
    let mut seg = eu.curve.sample_edge(
        Some(eu.start_point),
        Some(eu.end_point),
        eu.curve_same_sense,
        tol,
    );
    if !eu.orientation {
        seg.reverse();
    }
    seg
}

fn dedup_loop_3d(pts: Vec<Vec3>, eps: f64) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::with_capacity(pts.len());
    for p in pts {
        if !p.is_finite() {
            continue;
        }
        if out.last().is_none_or(|&q| q.dist(p) > eps) {
            out.push(p);
        }
    }
    while out.len() > 2 && out[0].dist(*out.last().unwrap_or(&out[0])) <= eps {
        out.pop();
    }
    out
}

fn dedup_loop_2d(pts: Vec<Vec2>, eps: f64) -> Vec<Vec2> {
    let mut out: Vec<Vec2> = Vec::with_capacity(pts.len());
    for p in pts {
        if !p.is_finite() {
            continue;
        }
        if out.last().is_none_or(|&q| q.dist(p) > eps) {
            out.push(p);
        }
    }
    while out.len() > 2 && out[0].dist(*out.last().unwrap_or(&out[0])) <= eps {
        out.pop();
    }
    out
}

// ============================================================================
// Planar Face Tessellation (arbitrary holes via Eberly hole bridging + ear clipping)
// ============================================================================

fn tessellate_planar_face(face: &BRepFace, tol: f64) -> FaceMesh {
    let Surface3D::Plane { frame } = face.surface else {
        return FaceMesh::empty();
    };
    if face.bounds.is_empty() {
        return FaceMesh::empty();
    }

    let mut loops_2d: Vec<(bool, Vec<Vec2>, f64)> = Vec::with_capacity(face.bounds.len());
    for b in &face.bounds {
        let pts3 = sample_bound_3d(b, tol);
        let pts2: Vec<Vec2> = pts3
            .into_iter()
            .map(|p| {
                let l = frame.world_to_local(p);
                Vec2::new(l.x, l.y)
            })
            .collect();
        let clean = dedup_loop_2d(pts2, 1e-5);
        if clean.len() >= 3 {
            let area = signed_area_2d(&clean);
            if area.abs() > 1e-10 {
                loops_2d.push((b.is_outer, clean, area.abs()));
            }
        }
    }
    if loops_2d.is_empty() {
        return FaceMesh::empty();
    }

    // Group loops into (outer, holes) components so planar faces with multiple disjoint islands
    // or arbitrary nested holes are all triangulated accurately.
    loops_2d.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut components: Vec<(Vec<Vec2>, Vec<Vec<Vec2>>)> = Vec::new();
    for (_, mut poly, _) in loops_2d {
        let sample_pt = polygon_interior_probe_2d(&poly);
        // Find the innermost already-added outer contour containing this loop
        let mut parent_outer: Option<usize> = None;
        for (ci, (outer_c, _)) in components.iter().enumerate() {
            if point_in_polygon_2d(sample_pt, outer_c) || point_in_polygon_2d(poly[0], outer_c) {
                parent_outer = Some(ci);
            }
        }
        if let Some(ci) = parent_outer {
            // Check whether this loop is nested inside an existing hole of `ci` (island inside a hole)
            let inside_hole = components[ci]
                .1
                .iter()
                .any(|h| point_in_polygon_2d(sample_pt, h));
            if inside_hole {
                if signed_area_2d(&poly) < 0.0 {
                    poly.reverse();
                }
                components.push((poly, Vec::new()));
            } else {
                if signed_area_2d(&poly) > 0.0 {
                    poly.reverse();
                }
                components[ci].1.push(poly);
            }
        } else {
            if signed_area_2d(&poly) < 0.0 {
                poly.reverse();
            }
            components.push((poly, Vec::new()));
        }
    }

    let mut verts_2d: Vec<Vec2> = Vec::new();
    let mut tris: Vec<u32> = Vec::new();
    for (outer, holes) in &components {
        let (cv, ct) = triangulate_polygon_with_holes(outer, holes);
        if ct.is_empty() {
            continue;
        }
        let base = verts_2d.len() as u32;
        verts_2d.extend(cv);
        for idx in ct {
            tris.push(base + idx);
        }
    }
    if tris.is_empty() {
        return FaceMesh::empty();
    }

    let n_out = if face.same_sense {
        frame.z_axis
    } else {
        frame.z_axis.neg()
    };
    if !face.same_sense {
        for k in (0..tris.len()).step_by(3) {
            tris.swap(k + 1, k + 2);
        }
    }

    let positions: Vec<Vec3> = verts_2d
        .iter()
        .map(|&p| frame.local_to_world(Vec3::new(p.x, p.y, 0.0)))
        .collect();
    let normals = vec![n_out; positions.len()];

    FaceMesh {
        positions,
        normals,
        indices: tris,
        u_span_deg: 0.0,
        v_span: 0.0,
    }
}

// ============================================================================
// Curved Face Tessellation (Cylinder, Cone, Sphere, Torus, Extrusion, Revolution, NURBS, Offset)
// ============================================================================

struct UnwrappedLoopUv {
    is_outer_hint: bool,
    pts: Vec<Vec2>,
    u_delta: f64,
    v_delta: f64,
}

fn tessellate_curved_face(face: &BRepFace, tol: f64, max_grid: usize) -> FaceMesh {
    let (u_period, v_period) = face.surface.periods();
    let tau = std::f64::consts::TAU;

    // Project all bounds into continuous unwrapped UV polylines
    let mut uv_loops: Vec<UnwrappedLoopUv> = Vec::with_capacity(face.bounds.len());
    for b in &face.bounds {
        if let Some(lp) = project_bound_to_uv(face, b, tol, u_period, v_period) {
            uv_loops.push(lp);
        }
    }

    // Special unbounded closed surface cases (sphere/torus/BSpline with 0 bounds)
    if uv_loops.is_empty() {
        return tessellate_unbounded_surface(face, tol, max_grid);
    }

    // Detect full-revolution periodic loops along U (cylinder/cone/sphere/torus/BSpline without SEAM_CURVE)
    if let Some(up) = u_period {
        let wrapping_u: Vec<&UnwrappedLoopUv> = uv_loops
            .iter()
            .filter(|lp| (lp.u_delta.abs() - up).abs() < (up * 0.08).max(0.15))
            .collect();
        if !wrapping_u.is_empty() {
            return tessellate_periodic_revolution_face(
                face,
                &uv_loops,
                up,
                v_period,
                tol,
                max_grid,
            );
        }
    }

    // Detect full-revolution periodic loops along V (e.g., toroidal pipe elbows bounded by circular tube rings |v_delta| ~ 2π)
    if let Some(vp) = v_period {
        let wrapping_v: Vec<&UnwrappedLoopUv> = uv_loops
            .iter()
            .filter(|lp| (lp.v_delta.abs() - vp).abs() < (vp * 0.08).max(0.15))
            .collect();
        if !wrapping_v.is_empty() {
            return tessellate_periodic_v_tube_face(
                face,
                &uv_loops,
                u_period,
                vp,
                tol,
                max_grid,
            );
        }
    }

    // General closed-loop UV domain (single outer contour + 0..N inner holes)
    // Align periodic loops to the outer loop's UV period band
    let mut closed_loops: Vec<(bool, Vec<Vec2>, f64)> = Vec::new();
    for lp in uv_loops {
        let clean = dedup_loop_2d(lp.pts, 1e-6);
        if clean.len() >= 3 {
            let area = signed_area_2d(&clean).abs();
            if area > 1e-10 {
                closed_loops.push((lp.is_outer_hint, clean, area));
            }
        }
    }
    if closed_loops.is_empty() {
        // Degenerate or open loops on a curved surface: fallback to bounding UV box
        return tessellate_uv_box_fallback(face, tol, max_grid);
    }

    let outer_idx = closed_loops
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.2.total_cmp(&b.2))
        .map_or(0, |(i, _)| i);

    let mut outer = closed_loops[outer_idx].1.clone();
    if signed_area_2d(&outer) < 0.0 {
        outer.reverse();
    }
    let (u_min, u_max, v_min, v_max) = bbox_2d(&outer);
    let u_mid = 0.5 * (u_min + u_max);
    let v_mid = 0.5 * (v_min + v_max);

    let mut holes: Vec<Vec<Vec2>> = Vec::new();
    for (i, (_, mut poly, _)) in closed_loops.into_iter().enumerate() {
        if i == outer_idx {
            continue;
        }
        // Shift periodic hole coordinates into the outer loop's period window
        if let Some(up) = u_period {
            let hc = polygon_centroid_2d(&poly);
            let k = ((u_mid - hc.x) / up).round();
            if k != 0.0 {
                for p in &mut poly {
                    p.x += k * up;
                }
            }
        }
        if let Some(vp) = v_period {
            let hc = polygon_centroid_2d(&poly);
            let k = ((v_mid - hc.y) / vp).round();
            if k != 0.0 {
                for p in &mut poly {
                    p.y += k * vp;
                }
            }
        }
        if signed_area_2d(&poly) > 0.0 {
            poly.reverse();
        }
        if point_in_polygon_2d(poly[0], &outer) || point_in_polygon_2d(polygon_centroid_2d(&poly), &outer) {
            holes.push(poly);
        }
    }

    let u_span_deg = if u_period.is_some() {
        (u_max - u_min).abs().min(tau).to_degrees()
    } else {
        0.0
    };
    let v_span = (v_max - v_min).abs();

    let (nu, nv, scale_u, scale_v) =
        estimate_uv_subdivisions(&face.surface, u_min, u_max, v_min, v_max, tol, max_grid);

    // Fast path: rectangular UV patch without holes (covers most fillets, cylinders, cones, NURBS)
    let box_area = (u_max - u_min) * (v_max - v_min);
    let outer_area = signed_area_2d(&outer).abs();
    if holes.is_empty() && box_area > 1e-10 && (outer_area / box_area) > 0.985 {
        return build_regular_uv_mesh(
            face, u_min, u_max, v_min, v_max, nu, nv, u_span_deg, v_span,
        );
    }

    build_trimmed_uv_mesh(
        face,
        &outer,
        &holes,
        u_min,
        u_max,
        v_min,
        v_max,
        nu,
        nv,
        scale_u,
        scale_v,
        u_span_deg,
        v_span,
    )
}

/// Project a face boundary into continuous unwrapped `(u, v)` coordinates.
fn project_bound_to_uv(
    face: &BRepFace,
    bound: &BRepBound,
    tol: f64,
    u_period: Option<f64>,
    v_period: Option<f64>,
) -> Option<UnwrappedLoopUv> {
    let mut pts_uv: Vec<Vec2> = Vec::new();
    let mut total_du = 0.0_f64;
    let mut total_dv = 0.0_f64;

    if let Some(ref poly) = bound.poly_loop {
        for &p3 in poly {
            let (u, v) = face.surface.project_uv(p3);
            push_unwrapped_uv(&mut pts_uv, u, v, u_period, v_period, &mut total_du, &mut total_dv);
        }
    } else {
        // Track duplicate edge_curve_ids within a single loop (SEAM_CURVE appears twice with opposite orientation)
        let mut edge_use_count: FxHashMap<u32, usize> = FxHashMap::default();
        for eu in &bound.edges {
            if eu.edge_curve_id != 0 {
                *edge_use_count.entry(eu.edge_curve_id).or_insert(0) += 1;
            }
        }
        let mut edge_seen_count: FxHashMap<u32, usize> = FxHashMap::default();

        for eu in &bound.edges {
            let seg3 = sample_edge_use_3d(eu, tol);
            if seg3.is_empty() {
                continue;
            }
            let is_seam_edge = eu.curve.is_seam()
                || (eu.edge_curve_id != 0 && edge_use_count.get(&eu.edge_curve_id).copied().unwrap_or(0) >= 2);
            let occ_idx = if eu.edge_curve_id != 0 {
                let c = edge_seen_count.entry(eu.edge_curve_id).or_insert(0);
                let prev = *c;
                *c += 1;
                prev
            } else {
                0
            };
            // Check if a matching PCURVE is available and consistent in 3D (critical for NURBS poles, seams, helices)
            let pcurve_uv = try_sample_pcurve_uv(face, eu, &seg3, is_seam_edge, occ_idx, pts_uv.last().copied());
            if let Some(uvs) = pcurve_uv {
                for uv in uvs {
                    if is_seam_edge {
                        // On seam edges, preserve exact PCURVE coordinates without wrapping across the seam jump
                        if uv.is_finite() {
                            if let Some(&prev) = pts_uv.last() {
                                if (uv.x - prev.x).abs() > 1e-8 || (uv.y - prev.y).abs() > 1e-8 {
                                    total_du += uv.x - prev.x;
                                    total_dv += uv.y - prev.y;
                                    pts_uv.push(uv);
                                }
                            } else {
                                pts_uv.push(uv);
                            }
                        }
                    } else {
                        push_unwrapped_uv(
                            &mut pts_uv,
                            uv.x,
                            uv.y,
                            u_period,
                            v_period,
                            &mut total_du,
                            &mut total_dv,
                        );
                    }
                }
            } else {
                for &p3 in &seg3 {
                    let hint = pts_uv.last().map(|q| (q.x, q.y));
                    let (u, v) = face.surface.project_uv_hint(p3, hint);
                    push_unwrapped_uv(
                        &mut pts_uv,
                        u,
                        v,
                        u_period,
                        v_period,
                        &mut total_du,
                        &mut total_dv,
                    );
                }
            }
        }
    }

    if pts_uv.len() < 2 {
        return None;
    }

    Some(UnwrappedLoopUv {
        is_outer_hint: bound.is_outer,
        pts: pts_uv,
        u_delta: total_du,
        v_delta: total_dv,
    })
}

fn push_unwrapped_uv(
    out: &mut Vec<Vec2>,
    u_raw: f64,
    v_raw: f64,
    u_period: Option<f64>,
    v_period: Option<f64>,
    total_du: &mut f64,
    total_dv: &mut f64,
) {
    if !u_raw.is_finite() || !v_raw.is_finite() {
        return;
    }
    if let Some(&prev) = out.last() {
        let u = if let Some(up) = u_period {
            let mut du = (u_raw - prev.x).rem_euclid(up);
            if du > 0.5 * up {
                du -= up;
            }
            prev.x + du
        } else {
            u_raw
        };
        let v = if let Some(vp) = v_period {
            let mut dv = (v_raw - prev.y).rem_euclid(vp);
            if dv > 0.5 * vp {
                dv -= vp;
            }
            prev.y + dv
        } else {
            v_raw
        };
        if (u - prev.x).abs() > 1e-8 || (v - prev.y).abs() > 1e-8 {
            *total_du += u - prev.x;
            *total_dv += v - prev.y;
            out.push(Vec2::new(u, v));
        }
    } else {
        out.push(Vec2::new(u_raw, v_raw));
    }
}

/// Try to use a STEP `PCURVE` when it matches `face.surface_entity_id` and evaluates onto `seg3`.
fn try_sample_pcurve_uv(
    face: &BRepFace,
    eu: &BRepEdgeUse,
    seg3: &[Vec3],
    is_seam_edge: bool,
    occ_idx: usize,
    prev_uv: Option<Vec2>,
) -> Option<Vec<Vec2>> {
    if face.surface_entity_id == 0 || seg3.len() < 2 {
        return None;
    }
    // Beneficial on BSpline / Sphere / Revolution / Torus / Cylinder / Cone (especially seams & helices)
    if !matches!(
        face.surface,
        Surface3D::BSpline(_)
            | Surface3D::Sphere { .. }
            | Surface3D::Revolution { .. }
            | Surface3D::Torus { .. }
            | Surface3D::Cylinder { .. }
            | Surface3D::Cone { .. }
    ) {
        return None;
    }
    let pcurves = eu.curve.pcurves();
    if pcurves.is_empty() {
        return None;
    }
    let p_first = seg3[0];
    let p_mid = seg3[seg3.len() / 2];
    let p_last = *seg3.last()?;
    let scale = face.unit_scale_to_mm;
    let tol_check = (0.35 * scale.max(1.0)).max(0.2);

    // Get surface UV bounds when BSpline for bounding 2D LINE pcurves
    let bs_bounds = match &face.surface {
        Surface3D::BSpline(b) => Some((b.u_domain(), b.v_domain())),
        _ => None,
    };

    let mut candidates: Vec<Vec<Vec2>> = Vec::new();
    for pc in pcurves {
        if pc.basis_surface_id != face.surface_entity_id {
            continue;
        }
        let sampled: Option<Vec<Vec2>> = match &pc.curve_2d {
            crate::geometry::Curve2D::BSpline(b) => {
                let (d0, d1) = b.domain();
                let uv_start = b.eval(d0);
                let uv_end = b.eval(d1);
                let s_start = face.surface.eval(uv_start.x, uv_start.y);
                let s_end = face.surface.eval(uv_end.x, uv_end.y);
                let forward_ok =
                    s_start.dist(p_first) < tol_check && s_end.dist(p_last) < tol_check;
                let reverse_ok =
                    s_start.dist(p_last) < tol_check && s_end.dist(p_first) < tol_check;
                if !forward_ok && !reverse_ok {
                    None
                } else {
                    let mut uvs = b.sample_uniform(seg3.len().clamp(4, 32));
                    if reverse_ok && !forward_ok {
                        uvs.reverse();
                    }
                    let uv_mid = uvs[uvs.len() / 2];
                    if face.surface.eval(uv_mid.x, uv_mid.y).dist(p_mid) < tol_check * 2.0 {
                        Some(uvs)
                    } else {
                        None
                    }
                }
            }
            crate::geometry::Curve2D::Polyline(pts) if pts.len() >= 2 => {
                let uv_start = pts[0];
                let uv_end = *pts.last()?;
                let s_start = face.surface.eval(uv_start.x, uv_start.y);
                let s_end = face.surface.eval(uv_end.x, uv_end.y);
                let forward_ok =
                    s_start.dist(p_first) < tol_check && s_end.dist(p_last) < tol_check;
                let reverse_ok =
                    s_start.dist(p_last) < tol_check && s_end.dist(p_first) < tol_check;
                if !forward_ok && !reverse_ok {
                    None
                } else {
                    let mut uvs = pts.clone();
                    if reverse_ok && !forward_ok {
                        uvs.reverse();
                    }
                    let uv_mid = uvs[uvs.len() / 2];
                    if face.surface.eval(uv_mid.x, uv_mid.y).dist(p_mid) < tol_check * 2.0 {
                        Some(uvs)
                    } else {
                        None
                    }
                }
            }
            crate::geometry::Curve2D::Line { origin, dir } => {
                let dlen = dir.norm();
                if dlen < 1e-12 {
                    None
                } else {
                    let (t_lo, t_hi) = if let Some(((u0, u1), (v0, v1))) = bs_bounds {
                        line_box_t_range(*origin, *dir, u0, u1, v0, v1)
                    } else {
                        (-1000.0 / dlen, 1000.0 / dlen)
                    };
                    if !t_lo.is_finite() || !t_hi.is_finite() || t_hi <= t_lo + 1e-9 {
                        None
                    } else {
                        let t_a = find_best_t_on_line2d(&face.surface, *origin, *dir, t_lo, t_hi, p_first);
                        let t_b = find_best_t_on_line2d(&face.surface, *origin, *dir, t_lo, t_hi, p_last);
                        let uv_a = origin.add(dir.scale(t_a));
                        let uv_b = origin.add(dir.scale(t_b));
                        let uv_m = origin.add(dir.scale(0.5 * (t_a + t_b)));
                        if face.surface.eval(uv_a.x, uv_a.y).dist(p_first) < tol_check
                            && face.surface.eval(uv_b.x, uv_b.y).dist(p_last) < tol_check
                            && face.surface.eval(uv_m.x, uv_m.y).dist(p_mid) < tol_check * 2.5
                        {
                            let n = seg3.len().clamp(2, 24);
                            let uvs = (0..=n)
                                .map(|k| {
                                    let f = k as f64 / n as f64;
                                    origin.add(dir.scale(t_a + (t_b - t_a) * f))
                                })
                                .collect();
                            Some(uvs)
                        } else {
                            None
                        }
                    }
                }
            }
            _ => None,
        };
        if let Some(uvs) = sampled {
            candidates.push(uvs);
        }
    }

    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return candidates.into_iter().next();
    }
    // On SEAM_CURVE with two PCURVEs (u=u0 and u=u1), pick the branch closest to prev_uv if available,
    // otherwise alternate by occurrence index
    if is_seam_edge {
        if let Some(puv) = prev_uv {
            return candidates
                .into_iter()
                .min_by(|a, b| a[0].dist(puv).total_cmp(&b[0].dist(puv)));
        }
        let pick = occ_idx % candidates.len();
        return Some(candidates.swap_remove(pick));
    }
    if let Some(puv) = prev_uv {
        return candidates
            .into_iter()
            .min_by(|a, b| a[0].dist(puv).total_cmp(&b[0].dist(puv)));
    }
    candidates.into_iter().next()
}

/// Compute `[t_lo, t_hi]` where 2D line `origin + t * dir` stays inside `[u0, u1] x [v0, v1]` (padded).
fn line_box_t_range(origin: Vec2, dir: Vec2, u0: f64, u1: f64, v0: f64, v1: f64) -> (f64, f64) {
    let pad_u = (u1 - u0).abs() * 0.05 + 1e-4;
    let pad_v = (v1 - v0).abs() * 0.05 + 1e-4;
    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;
    if dir.x.abs() > 1e-12 {
        let ta = (u0 - pad_u - origin.x) / dir.x;
        let tb = (u1 + pad_u - origin.x) / dir.x;
        t_min = t_min.max(ta.min(tb));
        t_max = t_max.min(ta.max(tb));
    }
    if dir.y.abs() > 1e-12 {
        let ta = (v0 - pad_v - origin.y) / dir.y;
        let tb = (v1 + pad_v - origin.y) / dir.y;
        t_min = t_min.max(ta.min(tb));
        t_max = t_max.min(ta.max(tb));
    }
    (t_min, t_max)
}

/// 1D coarse scan + golden-section refinement along a 2D line `origin + t * dir` onto 3D `target`.
fn find_best_t_on_line2d(
    surf: &Surface3D,
    origin: Vec2,
    dir: Vec2,
    t_lo: f64,
    t_hi: f64,
    target: Vec3,
) -> f64 {
    let n = 8usize;
    let mut best_i = 0usize;
    let mut best_d2 = f64::INFINITY;
    for i in 0..=n {
        let t = t_lo + (t_hi - t_lo) * (i as f64 / n as f64);
        let uv = origin.add(dir.scale(t));
        let d2 = surf.eval(uv.x, uv.y).dist_sq(target);
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
            if d2 < 1e-6 {
                return t;
            }
        }
    }
    let dt = (t_hi - t_lo) / n as f64;
    let mut a = (t_lo + dt * best_i.saturating_sub(1) as f64).max(t_lo);
    let mut b = (t_lo + dt * (best_i + 1).min(n) as f64).min(t_hi);
    let phi = 0.618_033_988_749_895;
    for _ in 0..8 {
        let c = b - phi * (b - a);
        let d = a + phi * (b - a);
        let uvc = origin.add(dir.scale(c));
        let uvd = origin.add(dir.scale(d));
        if surf.eval(uvc.x, uvc.y).dist_sq(target) < surf.eval(uvd.x, uvd.y).dist_sq(target) {
            b = d;
        } else {
            a = c;
        }
    }
    0.5 * (a + b)
}

/// Tessellate a full 360° periodic revolution face (cylinder/cone/sphere/torus/revolution)
/// bounded by circular parallel loops (and optional side holes).
fn tessellate_periodic_revolution_face(
    face: &BRepFace,
    uv_loops: &[UnwrappedLoopUv],
    u_period: f64,
    v_period: Option<f64>,
    tol: f64,
    max_grid: usize,
) -> FaceMesh {
    let mut ring_loops: Vec<&UnwrappedLoopUv> = Vec::new();
    let mut hole_loops: Vec<Vec<Vec2>> = Vec::new();

    for lp in uv_loops {
        if (lp.u_delta.abs() - u_period).abs() < 0.35 {
            ring_loops.push(lp);
        } else {
            let clean = dedup_loop_2d(lp.pts.clone(), 1e-6);
            if clean.len() >= 3 && signed_area_2d(&clean).abs() > 1e-10 {
                hole_loops.push(clean);
            }
        }
    }

    // Determine v-range from ring loops (for sphere with 1 ring loop, extend to the pole!)
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for lp in &ring_loops {
        for p in &lp.pts {
            v_min = v_min.min(p.y);
            v_max = v_max.max(p.y);
        }
    }

    if matches!(face.surface, Surface3D::Sphere { .. }) && (v_max - v_min) < 1e-2 {
        // Single parallel on a sphere -> spherical cap to north or south pole
        let half_pi = std::f64::consts::FRAC_PI_2;
        if let Some(lp) = ring_loops.first() {
            // Positive u_delta with same_sense -> cap above (toward +pi/2), else below (-pi/2)
            let cap_north = if lp.u_delta > 0.0 {
                v_min >= -1e-6
            } else {
                v_min > 0.0
            };
            if cap_north {
                v_max = half_pi;
            } else {
                v_min = -half_pi;
            }
        }
    } else if matches!(face.surface, Surface3D::Cone { .. }) && (v_max - v_min) < 1e-2 {
        // Single circular base on a full cone -> extends to apex where r + v*sin(a) = 0
        if let Surface3D::Cone {
            radius, semi_angle, ..
        } = face.surface
        {
            let sa = semi_angle.sin();
            if sa.abs() > 1e-6 {
                let v_apex = -radius / sa;
                v_min = v_min.min(v_apex);
                v_max = v_max.max(v_apex);
            }
        }
    }

    // Resolve periodic v-arc for Torus / periodic Revolution using loop winding (`u_delta`) & `same_sense`
    if let Some(vp) = v_period {
        if ring_loops.len() >= 2 {
            // Compute mean v (mod vp) for loops winding +u vs -u
            let mut pos_v: Option<f64> = None;
            let mut neg_v: Option<f64> = None;
            for lp in &ring_loops {
                let mv = lp.pts.iter().map(|p| p.y).sum::<f64>() / lp.pts.len().max(1) as f64;
                if lp.u_delta > 0.0 {
                    pos_v = Some(mv.rem_euclid(vp));
                } else {
                    neg_v = Some(mv.rem_euclid(vp));
                }
            }
            if let (Some(vp_pos), Some(vp_neg)) = (pos_v, neg_v) {
                // Surface lies to the left of oriented boundary:
                // same_sense == true  -> +u boundary is v_start, -u boundary is v_end (v increases)
                // same_sense == false -> -u boundary is v_start, +u boundary is v_end (v increases)
                let (v_start, v_end_raw) = if face.same_sense {
                    (vp_pos, vp_neg)
                } else {
                    (vp_neg, vp_pos)
                };
                let mut dv = (v_end_raw - v_start).rem_euclid(vp);
                if dv < 1e-4 {
                    dv = vp;
                }
                v_min = v_start;
                v_max = v_start + dv;
            } else if v_max - v_min > 0.5 * vp && v_max - v_min < vp {
                // Fallback when both rings share the same winding sign: choose the shorter arc <= pi
                let lo = v_min.rem_euclid(vp);
                let hi = v_max.rem_euclid(vp);
                let d1 = (hi - lo).rem_euclid(vp);
                let d2 = (lo - hi).rem_euclid(vp);
                if d2 < d1 {
                    v_min = hi;
                    v_max = hi + d2;
                } else {
                    v_min = lo;
                    v_max = lo + d1;
                }
            }
        } else if v_max - v_min > vp {
            v_max = v_min + vp;
        }
    }

    if !v_min.is_finite() || !v_max.is_finite() || (v_max - v_min).abs() < 1e-7 {
        return FaceMesh::empty();
    }

    let (u_min, u_max) = match &face.surface {
        Surface3D::BSpline(b) => b.u_domain(),
        Surface3D::Offset { basis, .. } => match basis.as_ref() {
            Surface3D::BSpline(b) => b.u_domain(),
            _ => (0.0, u_period),
        },
        _ => (0.0, u_period),
    };
    let u_span_deg = 360.0;
    let v_span = (v_max - v_min).abs();
    let (nu, nv, scale_u, scale_v) =
        estimate_uv_subdivisions(&face.surface, u_min, u_max, v_min, v_max, tol, max_grid);

    // Check whether all ring loops are constant-v circles (no oblique cuts!) and there are no side holes
    let rings_are_flat = ring_loops.iter().all(|lp| {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in &lp.pts {
            lo = lo.min(p.y);
            hi = hi.max(p.y);
        }
        (hi - lo) <= 0.02 * v_span.max(1.0)
    });

    if hole_loops.is_empty() && rings_are_flat {
        return build_regular_uv_mesh(face, u_min, u_max, v_min, v_max, nu, nv, u_span_deg, v_span);
    }

    // Build exact outer UV polygon from the lower and upper ring curves sampled over [0, 2π]
    let n_ring = nu.clamp(16, 64);
    let mut lower_v = vec![v_min; n_ring + 1];
    let mut upper_v = vec![v_max; n_ring + 1];

    if ring_loops.len() >= 2 && !rings_are_flat {
        // Assign each ring loop to lower or upper by mean v
        let mut sorted_rings: Vec<(&UnwrappedLoopUv, f64)> = ring_loops
            .iter()
            .map(|&lp| {
                let mv = lp.pts.iter().map(|p| p.y).sum::<f64>() / lp.pts.len().max(1) as f64;
                (lp, mv)
            })
            .collect();
        sorted_rings.sort_by(|a, b| a.1.total_cmp(&b.1));
        let lo_ring = sorted_rings[0].0;
        let hi_ring = sorted_rings.last().unwrap().0;
        for i in 0..=n_ring {
            let u = u_min + (u_max - u_min) * (i as f64 / n_ring as f64);
            lower_v[i] = sample_ring_v_at_u(lo_ring, u, u_period, v_min);
            upper_v[i] = sample_ring_v_at_u(hi_ring, u, u_period, v_max);
            if upper_v[i] < lower_v[i] {
                std::mem::swap(&mut lower_v[i], &mut upper_v[i]);
            }
        }
    }

    let mut outer = Vec::with_capacity(2 * n_ring + 2);
    for (i, &lv) in lower_v.iter().enumerate() {
        let u = u_min + (u_max - u_min) * (i as f64 / n_ring as f64);
        outer.push(Vec2::new(u, lv));
    }
    for (i, &uv_val) in upper_v.iter().enumerate().rev() {
        let u = u_min + (u_max - u_min) * (i as f64 / n_ring as f64);
        outer.push(Vec2::new(u, uv_val));
    }

    // Shift side holes into [0, 2π] (and duplicate if a hole straddles the u = 0/2π seam)
    let mut holes_shifted: Vec<Vec<Vec2>> = Vec::new();
    for mut h in hole_loops {
        if signed_area_2d(&h) > 0.0 {
            h.reverse();
        }
        let (hu0, hu1, _, _) = bbox_2d(&h);
        let shift = -((0.5 * (hu0 + hu1) / u_period).floor() * u_period);
        for p in &mut h {
            p.x += shift;
        }
        let (su0, su1, _, _) = bbox_2d(&h);
        holes_shifted.push(h.clone());
        if su0 < 0.0 {
            holes_shifted.push(h.iter().map(|p| Vec2::new(p.x + u_period, p.y)).collect());
        } else if su1 > u_period {
            holes_shifted.push(h.iter().map(|p| Vec2::new(p.x - u_period, p.y)).collect());
        }
    }

    build_trimmed_uv_mesh(
        face,
        &outer,
        &holes_shifted,
        u_min,
        u_max,
        v_min,
        v_max,
        nu,
        nv,
        scale_u,
        scale_v,
        u_span_deg,
        v_span,
    )
}

fn sample_ring_v_at_u(lp: &UnwrappedLoopUv, u_target: f64, u_period: f64, fallback: f64) -> f64 {
    let mut best_v = fallback;
    let mut best_du = f64::INFINITY;
    for p in &lp.pts {
        let du = wrap_angle_pi((p.x - u_target) * (std::f64::consts::TAU / u_period)).abs();
        if du < best_du {
            best_du = du;
            best_v = p.y;
        }
    }
    best_v
}

/// Tessellate a full-360° V-periodic tube face (e.g., toroidal pipe elbows bounded by two circular
/// cross-section rings where `|v_delta| ~ 2π`, spanning `u in [u_min, u_max]`).
fn tessellate_periodic_v_tube_face(
    face: &BRepFace,
    uv_loops: &[UnwrappedLoopUv],
    u_period: Option<f64>,
    v_period: f64,
    tol: f64,
    max_grid: usize,
) -> FaceMesh {
    let mut ring_loops: Vec<&UnwrappedLoopUv> = Vec::new();
    let mut hole_loops: Vec<Vec<Vec2>> = Vec::new();

    for lp in uv_loops {
        if (lp.v_delta.abs() - v_period).abs() < (v_period * 0.08).max(0.15) {
            ring_loops.push(lp);
        } else {
            let clean = dedup_loop_2d(lp.pts.clone(), 1e-6);
            if clean.len() >= 3 && signed_area_2d(&clean).abs() > 1e-10 {
                hole_loops.push(clean);
            }
        }
    }

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    for lp in &ring_loops {
        for p in &lp.pts {
            u_min = u_min.min(p.x);
            u_max = u_max.max(p.x);
        }
    }

    // Resolve periodic u-arc for Torus / periodic Revolution using loop winding (`v_delta`) & `same_sense`
    if let Some(up) = u_period {
        if ring_loops.len() >= 2 {
            let mut pos_u: Option<f64> = None;
            let mut neg_u: Option<f64> = None;
            for lp in &ring_loops {
                let mu = lp.pts.iter().map(|p| p.x).sum::<f64>() / lp.pts.len().max(1) as f64;
                if lp.v_delta > 0.0 {
                    pos_u = Some(mu.rem_euclid(up));
                } else {
                    neg_u = Some(mu.rem_euclid(up));
                }
            }
            if let (Some(up_pos), Some(up_neg)) = (pos_u, neg_u) {
                // In UV space, traversing +v keeps the interior to the left (-u), so:
                // same_sense == true  -> -v boundary is u_start, +v boundary is u_end
                // same_sense == false -> +v boundary is u_start, -v boundary is u_end
                let (u_start, u_end_raw) = if face.same_sense {
                    (up_neg, up_pos)
                } else {
                    (up_pos, up_neg)
                };
                let mut du = (u_end_raw - u_start).rem_euclid(up);
                if du < 1e-4 {
                    du = up;
                }
                u_min = u_start;
                u_max = u_start + du;
            } else if u_max - u_min > 0.5 * up && u_max - u_min < up {
                let lo = u_min.rem_euclid(up);
                let hi = u_max.rem_euclid(up);
                let d1 = (hi - lo).rem_euclid(up);
                let d2 = (lo - hi).rem_euclid(up);
                if d2 < d1 {
                    u_min = hi;
                    u_max = hi + d2;
                } else {
                    u_min = lo;
                    u_max = lo + d1;
                }
            }
        } else if u_max - u_min > up {
            u_max = u_min + up;
        }
    }

    if !u_min.is_finite() || !u_max.is_finite() || (u_max - u_min).abs() < 1e-7 {
        return FaceMesh::empty();
    }

    let (v_min, v_max) = match &face.surface {
        Surface3D::BSpline(b) => b.v_domain(),
        Surface3D::Offset { basis, .. } => match basis.as_ref() {
            Surface3D::BSpline(b) => b.v_domain(),
            _ => (0.0, v_period),
        },
        _ => (0.0, v_period),
    };
    let u_span_deg = if u_period.is_some() {
        (u_max - u_min).abs().min(std::f64::consts::TAU).to_degrees()
    } else {
        0.0
    };
    let v_span = (v_max - v_min).abs();
    let (nu, nv, scale_u, scale_v) =
        estimate_uv_subdivisions(&face.surface, u_min, u_max, v_min, v_max, tol, max_grid);

    if hole_loops.is_empty() {
        return build_regular_uv_mesh(face, u_min, u_max, v_min, v_max, nu, nv, u_span_deg, v_span);
    }

    let outer = vec![
        Vec2::new(u_min, v_min),
        Vec2::new(u_max, v_min),
        Vec2::new(u_max, v_max),
        Vec2::new(u_min, v_max),
    ];
    let mut holes_shifted: Vec<Vec<Vec2>> = Vec::new();
    for mut h in hole_loops {
        if signed_area_2d(&h) > 0.0 {
            h.reverse();
        }
        let (_, _, hv0, hv1) = bbox_2d(&h);
        let shift = -((0.5 * (hv0 + hv1) / v_period).floor() * v_period) + v_min;
        for p in &mut h {
            p.y += shift;
        }
        holes_shifted.push(h);
    }
    build_trimmed_uv_mesh(
        face,
        &outer,
        &holes_shifted,
        u_min,
        u_max,
        v_min,
        v_max,
        nu,
        nv,
        scale_u,
        scale_v,
        u_span_deg,
        v_span,
    )
}

fn tessellate_unbounded_surface(face: &BRepFace, tol: f64, max_grid: usize) -> FaceMesh {
    let tau = std::f64::consts::TAU;
    match &face.surface {
        Surface3D::Sphere { .. } => {
            let hp = std::f64::consts::FRAC_PI_2;
            let (nu, nv, _, _) =
                estimate_uv_subdivisions(&face.surface, 0.0, tau, -hp, hp, tol, max_grid);
            build_regular_uv_mesh(face, 0.0, tau, -hp, hp, nu, nv, 360.0, std::f64::consts::PI)
        }
        Surface3D::Torus { .. } => {
            let (nu, nv, _, _) =
                estimate_uv_subdivisions(&face.surface, 0.0, tau, 0.0, tau, tol, max_grid);
            build_regular_uv_mesh(face, 0.0, tau, 0.0, tau, nu, nv, 360.0, tau)
        }
        Surface3D::BSpline(b) => {
            let (u0, u1) = b.u_domain();
            let (v0, v1) = b.v_domain();
            let (nu, nv, _, _) =
                estimate_uv_subdivisions(&face.surface, u0, u1, v0, v1, tol, max_grid);
            build_regular_uv_mesh(face, u0, u1, v0, v1, nu, nv, 0.0, (v1 - v0).abs())
        }
        _ => FaceMesh::empty(),
    }
}

fn tessellate_uv_box_fallback(face: &BRepFace, tol: f64, max_grid: usize) -> FaceMesh {
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for b in &face.bounds {
        for p in sample_bound_3d(b, tol) {
            let (u, v) = face.surface.project_uv(p);
            if u.is_finite() && v.is_finite() {
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }
        }
    }
    if !u_min.is_finite() || (u_max - u_min) < 1e-8 || (v_max - v_min) < 1e-8 {
        return tessellate_unbounded_surface(face, tol, max_grid);
    }
    let (nu, nv, _, _) =
        estimate_uv_subdivisions(&face.surface, u_min, u_max, v_min, v_max, tol, max_grid);
    build_regular_uv_mesh(
        face,
        u_min,
        u_max,
        v_min,
        v_max,
        nu,
        nv,
        0.0,
        (v_max - v_min).abs(),
    )
}

/// Choose `(nu, nv, physical_scale_u, physical_scale_v)` based on surface curvature and `tol`.
fn estimate_uv_subdivisions(
    surf: &Surface3D,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    tol: f64,
    max_grid: usize,
) -> (usize, usize, f64, f64) {
    let du = (u1 - u0).abs().max(1e-9);
    let dv = (v1 - v0).abs().max(1e-9);
    match surf {
        Surface3D::Cylinder { radius, .. } => {
            let step = chord_angle_step(*radius, tol);
            let nu = ((du / step).ceil() as usize).clamp(4, max_grid);
            let nv = 1usize;
            (nu, nv, *radius, 1.0)
        }
        Surface3D::Cone {
            radius, semi_angle, ..
        } => {
            let r_max = (radius + v0 * semi_angle.sin())
                .abs()
                .max((radius + v1 * semi_angle.sin()).abs())
                .max(0.5);
            let step = chord_angle_step(r_max, tol);
            let nu = ((du / step).ceil() as usize).clamp(4, max_grid);
            let nv = 1usize;
            (nu, nv, r_max, 1.0)
        }
        Surface3D::Sphere { radius, .. } => {
            let step = chord_angle_step(*radius, tol);
            let nu = ((du / step).ceil() as usize).clamp(6, max_grid);
            let nv = ((dv / step).ceil() as usize).clamp(4, max_grid);
            (nu, nv, *radius, *radius)
        }
        Surface3D::Torus {
            major_radius,
            minor_radius,
            ..
        } => {
            let step_u = chord_angle_step(major_radius + minor_radius, tol);
            let step_v = chord_angle_step(*minor_radius, tol);
            let nu = ((du / step_u).ceil() as usize).clamp(6, max_grid);
            let nv = ((dv / step_v).ceil() as usize).clamp(4, max_grid);
            (nu, nv, major_radius + minor_radius, *minor_radius)
        }
        Surface3D::BSpline(b) => {
            // Measure rough physical arc length along u and v midlines
            let um = 0.5 * (u0 + u1);
            let vm = 0.5 * (v0 + v1);
            let len_u: f64 = (0..4)
                .map(|i| {
                    let a = u0 + du * (i as f64 / 4.0);
                    let c = u0 + du * ((i + 1) as f64 / 4.0);
                    b.eval(a, vm).dist(b.eval(c, vm))
                })
                .sum();
            let len_v: f64 = (0..4)
                .map(|i| {
                    let a = v0 + dv * (i as f64 / 4.0);
                    let c = v0 + dv * ((i + 1) as f64 / 4.0);
                    b.eval(um, a).dist(b.eval(um, c))
                })
                .sum();
            let nu = (b.nu_ctrl * 2)
                .max(((len_u / (tol * 12.0).max(0.5)).ceil()) as usize)
                .clamp(4, max_grid.min(48));
            let nv = (b.nv_ctrl * 2)
                .max(((len_v / (tol * 12.0).max(0.5)).ceil()) as usize)
                .clamp(4, max_grid.min(48));
            (nu, nv, (len_u / du).max(1e-3), (len_v / dv).max(1e-3))
        }
        Surface3D::LinearExtrusion { .. } => {
            let nu = 16usize.min(max_grid);
            let nv = 1usize;
            (nu, nv, 1.0, 1.0)
        }
        Surface3D::Revolution { .. } | Surface3D::Offset { .. } => {
            let nu = 24usize.min(max_grid);
            let nv = 12usize.min(max_grid);
            (nu, nv, 10.0, 10.0)
        }
        Surface3D::Plane { .. } => (1, 1, 1.0, 1.0),
    }
}

/// Fast regular `(nu + 1) x (nv + 1)` grid triangulation for untrimmed / rectangular UV patches.
#[allow(clippy::too_many_arguments)]
fn build_regular_uv_mesh(
    face: &BRepFace,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    nu: usize,
    nv: usize,
    u_span_deg: f64,
    v_span: f64,
) -> FaceMesh {
    let nu = nu.max(1);
    let nv = nv.max(1);
    let cols = nv + 1;
    let total_verts = (nu + 1) * cols;
    let mut positions = Vec::with_capacity(total_verts);
    let mut normals = Vec::with_capacity(total_verts);

    for i in 0..=nu {
        let u = u0 + (u1 - u0) * (i as f64 / nu as f64);
        for j in 0..=nv {
            let v = v0 + (v1 - v0) * (j as f64 / nv as f64);
            let p = face.surface.eval(u, v);
            let mut n = face.surface.normal(u, v);
            if !face.same_sense {
                n = n.neg();
            }
            positions.push(p);
            normals.push(n);
        }
    }

    let mut indices = Vec::with_capacity(nu * nv * 6);
    for i in 0..nu {
        for j in 0..nv {
            let a = (i * cols + j) as u32;
            let b = ((i + 1) * cols + j) as u32;
            let c = ((i + 1) * cols + j + 1) as u32;
            let d = (i * cols + j + 1) as u32;
            // Verify triangle winding against the desired surface normal in 3D (handles inverted
            // UV parameterizations such as lower cone nappes, spindle tori, and reversed revolutions)
            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let pc = positions[c as usize];
            let pd = positions[d as usize];
            let n_des1 = normals[a as usize].add(normals[b as usize]).add(normals[c as usize]);
            let geo1 = pb.sub(pa).cross(pc.sub(pa));
            let flip1 = if geo1.norm_sq() > 1e-18 {
                geo1.dot(n_des1) < 0.0
            } else {
                !face.same_sense
            };
            if flip1 {
                indices.extend_from_slice(&[a, c, b]);
            } else {
                indices.extend_from_slice(&[a, b, c]);
            }

            let n_des2 = normals[a as usize].add(normals[c as usize]).add(normals[d as usize]);
            let geo2 = pc.sub(pa).cross(pd.sub(pa));
            let flip2 = if geo2.norm_sq() > 1e-18 {
                geo2.dot(n_des2) < 0.0
            } else {
                flip1
            };
            if flip2 {
                indices.extend_from_slice(&[a, d, c]);
            } else {
                indices.extend_from_slice(&[a, c, d]);
            }
        }
    }

    FaceMesh {
        positions,
        normals,
        indices,
        u_span_deg,
        v_span,
    }
}

/// Boundary-conforming trimmed UV triangulation using physical-scaled 2D Bowyer-Watson Delaunay
/// with `point-in-domain` filtering and ear-clipping fallback.
#[allow(clippy::too_many_arguments)]
fn build_trimmed_uv_mesh(
    face: &BRepFace,
    outer: &[Vec2],
    holes: &[Vec<Vec2>],
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    nu: usize,
    nv: usize,
    scale_u: f64,
    scale_v: f64,
    u_span_deg: f64,
    v_span: f64,
) -> FaceMesh {
    let su = scale_u.abs().max(1e-3);
    let sv = scale_v.abs().max(1e-3);
    let phys_w = (u1 - u0).abs() * su;
    let phys_h = (v1 - v0).abs() * sv;
    let nu_g = nu.clamp(6, 28);
    let aspect_nv = if phys_w > 1e-6 {
        ((phys_h / (phys_w / nu_g as f64)).ceil() as usize).clamp(4, 24)
    } else {
        4
    };
    let nv_g = nv.max(aspect_nv).clamp(4, 24);
    let cell_u = (u1 - u0).abs() / nu_g as f64;
    let cell_v = (v1 - v0).abs() / nv_g as f64;
    let max_edge_phys = ((phys_w / nu_g as f64).min(phys_h / nv_g as f64) * 0.95).max(1e-3);
    const MAX_DELAUNAY_PTS: usize = 650;

    // Collect boundary vertices (subdivided to match UV grid spacing) + interior grid points
    let mut uv_pts: Vec<Vec2> = Vec::with_capacity((outer.len() * 2 + nu_g * nv_g).min(MAX_DELAUNAY_PTS));
    let mut phys_pts: Vec<Vec2> = Vec::with_capacity((outer.len() * 2 + nu_g * nv_g).min(MAX_DELAUNAY_PTS));

    let mut push_pt = |uv: Vec2| -> usize {
        if uv_pts.len() >= MAX_DELAUNAY_PTS {
            return uv_pts.len();
        }
        let pp = Vec2::new(uv.x * su, uv.y * sv);
        if !uv.is_finite() || !pp.is_finite() {
            return uv_pts.len();
        }
        // Avoid near-duplicate points that degrade Delaunay circumcircles
        let min_d2 = (max_edge_phys * 0.04).powi(2).max(1e-10);
        if phys_pts
            .iter()
            .rev()
            .take(16)
            .any(|q| q.sub(pp).norm_sq() < min_d2)
        {
            return uv_pts.len();
        }
        uv_pts.push(uv);
        phys_pts.push(pp);
        uv_pts.len()
    };

    // Subdivide outer boundary and holes in physical space
    let mut boundary_segs_phys: Vec<(Vec2, Vec2)> = Vec::new();
    let add_loop = |poly: &[Vec2],
                    push_fn: &mut dyn FnMut(Vec2) -> usize,
                    segs: &mut Vec<(Vec2, Vec2)>| {
        let stride = if poly.len() > 240 { poly.len() / 200 } else { 1 };
        let mut idx = 0usize;
        while idx < poly.len() {
            let next = (idx + stride).min(poly.len());
            let a = poly[idx];
            let b = poly[next % poly.len()];
            let pa = Vec2::new(a.x * su, a.y * sv);
            let pb = Vec2::new(b.x * su, b.y * sv);
            segs.push((pa, pb));
            let len = pa.dist(pb);
            let n_sub = ((len / max_edge_phys).ceil() as usize).clamp(1, 8);
            for k in 0..n_sub {
                let t = k as f64 / n_sub as f64;
                if push_fn(Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)) >= MAX_DELAUNAY_PTS {
                    return;
                }
            }
            idx = next;
        }
    };

    add_loop(outer, &mut push_pt, &mut boundary_segs_phys);
    for h in holes {
        // Clip hole samples to the outer UV bbox (for seam-duplicated holes)
        let clipped_pts: Vec<Vec2> = h
            .iter()
            .copied()
            .filter(|p| {
                p.x >= u0 - cell_u && p.x <= u1 + cell_u && p.y >= v0 - cell_v && p.y <= v1 + cell_v
            })
            .collect();
        if clipped_pts.len() >= 3 {
            add_loop(h, &mut push_pt, &mut boundary_segs_phys);
        }
    }

    // Add interior UV grid samples strictly inside the trimmed domain
    let clear_dist2 = (max_edge_phys * 0.25).powi(2);
    let mut count = 0usize;
    'grid: for i in 1..nu_g {
        let u = u0 + (u1 - u0) * (i as f64 / nu_g as f64);
        for j in 1..nv_g {
            let v = v0 + (v1 - v0) * (j as f64 / nv_g as f64);
            let uv = Vec2::new(u, v);
            if !point_in_domain_2d(uv, outer, holes) {
                continue;
            }
            let pp = Vec2::new(u * su, v * sv);
            if boundary_segs_phys
                .iter()
                .all(|&(a, b)| point_to_segment_dist_sq_2d(pp, a, b) > clear_dist2)
            {
                count = push_pt(uv);
            }
            if count >= MAX_DELAUNAY_PTS {
                break 'grid;
            }
        }
    }

    // Run 2D Bowyer-Watson Delaunay in physical coordinates
    let mut tris = delaunay_2d(&phys_pts);
    // Filter triangles whose centroid and edge midpoints lie inside the trimmed UV domain
    let mut kept: Vec<u32> = Vec::with_capacity(tris.len());
    let mut kept_uv_area = 0.0_f64;
    for k in (0..tris.len()).step_by(3) {
        let (t0, t1, t2) = (tris[k], tris[k + 1], tris[k + 2]);
        let (a, b, c) = (uv_pts[t0 as usize], uv_pts[t1 as usize], uv_pts[t2 as usize]);
        let centroid = Vec2::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
        if !point_in_domain_2d(centroid, outer, holes) {
            continue;
        }
        // Reject triangles whose edge midpoints cut outside a concave outer contour or across a hole
        let mab = Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        let mbc = Vec2::new(0.5 * (b.x + c.x), 0.5 * (b.y + c.y));
        let mca = Vec2::new(0.5 * (c.x + a.x), 0.5 * (c.y + a.y));
        if point_strictly_outside_2d(mab, outer)
            || point_strictly_outside_2d(mbc, outer)
            || point_strictly_outside_2d(mca, outer)
        {
            continue;
        }
        if holes.iter().any(|h| {
            point_in_polygon_strict_2d(mab, h)
                || point_in_polygon_strict_2d(mbc, h)
                || point_in_polygon_strict_2d(mca, h)
        }) {
            continue;
        }
        let area2 = b.sub(a).cross(c.sub(a));
        if area2.abs() < 1e-12 {
            continue;
        }
        kept_uv_area += 0.5 * area2.abs();
        let ccw = area2 > 0.0;
        let flip = ccw != face.same_sense;
        if flip {
            kept.extend_from_slice(&[t0, t2, t1]);
        } else {
            kept.extend_from_slice(&[t0, t1, t2]);
        }
    }

    // Check UV area consistency against expected domain area (catches skinny helical/concave ribbons)
    let expected_uv_area = (signed_area_2d(outer).abs()
        - holes
            .iter()
            .filter(|h| h.iter().any(|p| point_in_polygon_2d(*p, outer)))
            .map(|h| signed_area_2d(h).abs())
            .sum::<f64>())
    .max(0.0);

    let delaunay_bad = kept.is_empty()
        || (expected_uv_area > 1e-6
            && (kept_uv_area - expected_uv_area).abs() > expected_uv_area * 0.12);

    // Fallback: ear-clipping directly in UV space if Delaunay filtered or over-covered a skinny domain
    if delaunay_bad {
        let valid_holes: Vec<Vec<Vec2>> = holes
            .iter()
            .filter(|h| h.iter().all(|p| point_in_polygon_2d(*p, outer)))
            .cloned()
            .collect();
        // Subdivide long outer edges so curved surfaces stay smooth even in ear-clipping fallback
        let mut sub_outer = Vec::with_capacity(outer.len() * 2);
        for i in 0..outer.len() {
            let a = outer[i];
            let b = outer[(i + 1) % outer.len()];
            let pa = Vec2::new(a.x * su, a.y * sv);
            let pb = Vec2::new(b.x * su, b.y * sv);
            let n_sub = ((pa.dist(pb) / max_edge_phys).ceil() as usize).clamp(1, 16);
            for k in 0..n_sub {
                let t = k as f64 / n_sub as f64;
                sub_outer.push(Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
            }
        }
        let (ec_pts, mut ec_tris) = triangulate_polygon_with_holes(&sub_outer, &valid_holes);
        if !ec_tris.is_empty() {
            if !face.same_sense {
                for k in (0..ec_tris.len()).step_by(3) {
                    ec_tris.swap(k + 1, k + 2);
                }
            }
            uv_pts = ec_pts;
            kept = ec_tris;
        }
    } else {
        tris.clear();
    }

    if kept.is_empty() {
        return FaceMesh::empty();
    }

    let mut positions = Vec::with_capacity(uv_pts.len());
    let mut normals = Vec::with_capacity(uv_pts.len());
    for uv in &uv_pts {
        let p = face.surface.eval(uv.x, uv.y);
        let mut n = face.surface.normal(uv.x, uv.y);
        if !face.same_sense {
            n = n.neg();
        }
        positions.push(p);
        normals.push(n);
    }

    // Enforce consistent 3D winding relative to evaluated outward surface normals
    for k in (0..kept.len()).step_by(3) {
        let (i0, i1, i2) = (kept[k] as usize, kept[k + 1] as usize, kept[k + 2] as usize);
        let geo_n = positions[i1].sub(positions[i0]).cross(positions[i2].sub(positions[i0]));
        if geo_n.norm_sq() > 1e-18 {
            let n_des = normals[i0].add(normals[i1]).add(normals[i2]);
            if geo_n.dot(n_des) < 0.0 {
                kept.swap(k + 1, k + 2);
            }
        }
    }

    FaceMesh {
        positions,
        normals,
        indices: kept,
        u_span_deg,
        v_span,
    }
}

// ============================================================================
// 2D Computational Geometry: Point-in-Polygon, Hole Bridging, Ear Clipping, Bowyer-Watson Delaunay
// ============================================================================

fn bbox_2d(pts: &[Vec2]) -> (f64, f64, f64, f64) {
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in pts {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    (x0, x1, y0, y1)
}

fn signed_area_2d(pts: &[Vec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

fn polygon_centroid_2d(pts: &[Vec2]) -> Vec2 {
    if pts.is_empty() {
        return Vec2::default();
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    for p in pts {
        sx += p.x;
        sy += p.y;
    }
    let inv = 1.0 / pts.len() as f64;
    Vec2::new(sx * inv, sy * inv)
}

fn point_in_polygon_2d(p: Vec2, poly: &[Vec2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + 1e-30) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_in_polygon_strict_2d(p: Vec2, poly: &[Vec2]) -> bool {
    if !point_in_polygon_2d(p, poly) {
        return false;
    }
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        if point_to_segment_dist_sq_2d(p, a, b) < 1e-10 {
            return false;
        }
    }
    true
}

fn point_strictly_outside_2d(p: Vec2, poly: &[Vec2]) -> bool {
    if point_in_polygon_2d(p, poly) {
        return false;
    }
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        if point_to_segment_dist_sq_2d(p, a, b) < 1e-10 {
            return false;
        }
    }
    true
}

/// Return a point strictly inside a simple 2D polygon (works even for concave C/L-shapes).
fn polygon_interior_probe_2d(poly: &[Vec2]) -> Vec2 {
    let c = polygon_centroid_2d(poly);
    if point_in_polygon_2d(c, poly) {
        return c;
    }
    let n = poly.len();
    for i in 0..n {
        let a = poly[(i + n - 1) % n];
        let b = poly[i];
        let d = poly[(i + 1) % n];
        let m = Vec2::new((a.x + b.x + d.x) / 3.0, (a.y + b.y + d.y) / 3.0);
        if point_in_polygon_2d(m, poly) {
            return m;
        }
    }
    poly.first().copied().unwrap_or_default()
}

fn point_in_domain_2d(p: Vec2, outer: &[Vec2], holes: &[Vec<Vec2>]) -> bool {
    point_in_polygon_2d(p, outer) && !holes.iter().any(|h| point_in_polygon_2d(p, h))
}

fn point_to_segment_dist_sq_2d(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let ab = b.sub(a);
    let len2 = ab.norm_sq();
    if len2 < 1e-18 {
        return p.sub(a).norm_sq();
    }
    let t = (p.sub(a).dot(ab) / len2).clamp(0.0, 1.0);
    let proj = a.add(ab.scale(t));
    p.sub(proj).norm_sq()
}

/// Triangulate a CCW outer polygon with 0..N CW holes via hole-bridging + 2D ear clipping,
/// backed by exact area verification and midpoint-constrained 2D Delaunay fallback.
pub fn triangulate_polygon_with_holes(outer: &[Vec2], holes: &[Vec<Vec2>]) -> (Vec<Vec2>, Vec<u32>) {
    if outer.len() < 3 {
        return (Vec::new(), Vec::new());
    }

    let expected_area = (signed_area_2d(outer).abs()
        - holes.iter().map(|h| signed_area_2d(h).abs()).sum::<f64>())
    .max(0.0);

    let mut combined: Vec<Vec2> = outer.to_vec();

    if !holes.is_empty() {
        // Sort holes descending by rightmost X vertex (Eberly algorithm)
        let mut hole_order: Vec<(usize, usize, f64)> = holes
            .iter()
            .enumerate()
            .filter_map(|(hi, h)| {
                if h.len() < 3 {
                    return None;
                }
                let (rm_idx, rm_x) = h
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.x.total_cmp(&b.x))
                    .map(|(idx, p)| (idx, p.x))?;
                Some((hi, rm_idx, rm_x))
            })
            .collect();
        hole_order.sort_by(|a, b| b.2.total_cmp(&a.2));

        for (hi, rm_idx, _) in hole_order {
            let hole = &holes[hi];
            let m = hole[rm_idx];
            if let Some(bridge_outer_idx) = find_hole_bridge_vertex(&combined, m) {
                let mut merged = Vec::with_capacity(combined.len() + hole.len() + 2);
                merged.extend_from_slice(&combined[..=bridge_outer_idx]);
                for k in 0..hole.len() {
                    merged.push(hole[(rm_idx + k) % hole.len()]);
                }
                merged.push(hole[rm_idx]);
                merged.push(combined[bridge_outer_idx]);
                if bridge_outer_idx + 1 < combined.len() {
                    merged.extend_from_slice(&combined[bridge_outer_idx + 1..]);
                }
                combined = merged;
            }
        }
    }

    let tris = ear_clip_2d(&combined);

    // Verify exact area & zero inverted triangles; if hole bridging had any degeneracy, use constrained 2D Delaunay
    if expected_area > 1e-8 && (!holes.is_empty() || outer.len() > 4) {
        let mut pos_area = 0.0_f64;
        let mut neg_area = 0.0_f64;
        for k in (0..tris.len()).step_by(3) {
            let a = combined[tris[k] as usize];
            let b = combined[tris[k + 1] as usize];
            let c = combined[tris[k + 2] as usize];
            let ta = 0.5 * b.sub(a).cross(c.sub(a));
            if ta >= 0.0 {
                pos_area += ta;
            } else {
                neg_area += -ta;
            }
        }
        let area_err = (pos_area - expected_area).abs();
        if tris.is_empty()
            || neg_area > expected_area * 1e-4
            || area_err > expected_area * 0.012
        {
            if let Some(res) = triangulate_polygon_with_holes_delaunay(outer, holes, expected_area) {
                return res;
            }
        }
    }

    (combined, tris)
}

/// Robust midpoint-subdivided 2D Delaunay triangulation fallback for arbitrary concave polygons with holes.
fn triangulate_polygon_with_holes_delaunay(
    outer: &[Vec2],
    holes: &[Vec<Vec2>],
    expected_area: f64,
) -> Option<(Vec<Vec2>, Vec<u32>)> {
    let (x0, x1, y0, y1) = bbox_2d(outer);
    let diag = (x1 - x0).hypot(y1 - y0).max(1e-3);

    let mut best: Option<(Vec<Vec2>, Vec<u32>, f64)> = None;
    for pass in 0..2 {
        let max_seg = if pass == 0 { diag / 10.0 } else { diag / 24.0 }.max(1e-4);
        let mut pts: Vec<Vec2> = Vec::with_capacity(256);
        let mut push_unique = |p: Vec2| {
            if !p.is_finite() || pts.len() >= 1200 {
                return;
            }
            let eps2 = (diag * 1e-6).powi(2).max(1e-14);
            if !pts.iter().any(|q| q.sub(p).norm_sq() < eps2) {
                pts.push(p);
            }
        };

        let mut add_ring = |ring: &[Vec2]| {
            let n = ring.len();
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let len = a.dist(b);
                let n_sub = ((len / max_seg).ceil() as usize).clamp(1, 24);
                for k in 0..n_sub {
                    let t = k as f64 / n_sub as f64;
                    push_unique(Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
                }
            }
        };
        add_ring(outer);
        for h in holes {
            add_ring(h);
        }

        let raw_tris = delaunay_2d(&pts);
        let mut kept: Vec<u32> = Vec::with_capacity(raw_tris.len());
        let mut area = 0.0_f64;
        for k in (0..raw_tris.len()).step_by(3) {
            let (i0, i1, i2) = (raw_tris[k], raw_tris[k + 1], raw_tris[k + 2]);
            let (a, b, c) = (pts[i0 as usize], pts[i1 as usize], pts[i2 as usize]);
            let centroid = Vec2::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
            if !point_in_domain_2d(centroid, outer, holes) {
                continue;
            }
            let mab = Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
            let mbc = Vec2::new(0.5 * (b.x + c.x), 0.5 * (b.y + c.y));
            let mca = Vec2::new(0.5 * (c.x + a.x), 0.5 * (c.y + a.y));
            if point_strictly_outside_2d(mab, outer)
                || point_strictly_outside_2d(mbc, outer)
                || point_strictly_outside_2d(mca, outer)
            {
                continue;
            }
            if holes.iter().any(|h| {
                point_in_polygon_strict_2d(mab, h)
                    || point_in_polygon_strict_2d(mbc, h)
                    || point_in_polygon_strict_2d(mca, h)
            }) {
                continue;
            }
            let cross = b.sub(a).cross(c.sub(a));
            if cross.abs() < 1e-12 {
                continue;
            }
            area += 0.5 * cross.abs();
            if cross > 0.0 {
                kept.extend_from_slice(&[i0, i1, i2]);
            } else {
                kept.extend_from_slice(&[i0, i2, i1]);
            }
        }
        let err = (area - expected_area).abs();
        if !kept.is_empty() && best.as_ref().is_none_or(|b| err < b.2) {
            best = Some((pts, kept, err));
        }
        if err <= expected_area * 0.005 {
            break;
        }
    }

    best.map(|(p, t, _)| (p, t))
}

/// Find a mutually visible vertex on the CCW outer polygon for rightmost hole vertex `m`.
fn find_hole_bridge_vertex(outer: &[Vec2], m: Vec2) -> Option<usize> {
    let n = outer.len();
    if n < 3 {
        return None;
    }

    // Cast horizontal ray (+X) from `m` to find closest outward-crossing edge `a -> b`
    // (for CCW outer / CW merged holes, interior lies strictly to the LEFT of `a -> b`,
    // so an outward boundary crossed by +X satisfies `a.y <= m.y && b.y >= m.y` with `b.y > a.y`).
    let mut best_x = f64::INFINITY;
    let mut best_edge_idx = None;
    for i in 0..n {
        let a = outer[i];
        let b = outer[(i + 1) % n];
        if a.y <= m.y + 1e-12 && b.y >= m.y - 1e-12 && b.y > a.y + 1e-12 {
            let t = ((m.y - a.y) / (b.y - a.y)).clamp(0.0, 1.0);
            let ix = a.x + t * (b.x - a.x);
            if ix >= m.x - 1e-9 && ix < best_x {
                best_x = ix;
                best_edge_idx = Some(i);
            }
        }
    }

    let edge_i = match best_edge_idx {
        Some(idx) => idx,
        None => {
            // Fallback: closest vertex on outer polygon to the right (or overall)
            return outer
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.sub(m).norm_sq().total_cmp(&b.sub(m).norm_sq()))
                .map(|(i, _)| i);
        }
    };

    let a = outer[edge_i];
    let b = outer[(edge_i + 1) % n];
    let mut cand_idx = if a.x >= b.x { edge_i } else { (edge_i + 1) % n };
    let i_pt = Vec2::new(best_x, m.y);
    let mut p_cand = outer[cand_idx];

    // Check if any reflex vertex lies inside triangle (m, i_pt, p_cand)
    let mut best_angle = f64::INFINITY;
    let mut best_dist = f64::INFINITY;

    for i in 0..n {
        if i == cand_idx {
            continue;
        }
        let v = outer[i];
        if v.x < m.x - 1e-9 {
            continue;
        }
        let prev = outer[(i + n - 1) % n];
        let next = outer[(i + 1) % n];
        let is_reflex = v.sub(prev).cross(next.sub(v)) < 1e-12;
        if !is_reflex {
            continue;
        }
        if point_in_triangle_2d(v, m, i_pt, p_cand) {
            let d = v.sub(m);
            let ang = d.y.abs().atan2(d.x.max(1e-12));
            let dist = d.norm_sq();
            if ang < best_angle - 1e-9 || ((ang - best_angle).abs() <= 1e-9 && dist < best_dist) {
                best_angle = ang;
                best_dist = dist;
                cand_idx = i;
                p_cand = v;
            }
        }
    }

    // If `p_cand` appears multiple times due to prior hole bridges, pick the copy whose
    // interior angular cone `(prev -> p_cand -> next)` actually contains the ray `p_cand -> m`.
    let dir_to_m = m.sub(p_cand);
    let mut chosen = cand_idx;
    for (i, &v) in outer.iter().enumerate() {
        if v.sub(p_cand).norm_sq() < 1e-12 {
            let prev = outer[(i + n - 1) % n];
            let next = outer[(i + 1) % n];
            let e_in = p_cand.sub(prev);
            let e_out = next.sub(p_cand);
            let turn = e_in.cross(e_out);
            let left_of_in = e_in.cross(dir_to_m) >= -1e-12;
            let left_of_out = e_out.cross(dir_to_m) >= -1e-12;
            let inside_cone = if turn >= 0.0 {
                left_of_in && left_of_out
            } else {
                left_of_in || left_of_out
            };
            if inside_cone {
                chosen = i;
                break;
            }
        }
    }
    Some(chosen)
}

fn point_in_triangle_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let c1 = b.sub(a).cross(p.sub(a));
    let c2 = c.sub(b).cross(p.sub(b));
    let c3 = a.sub(c).cross(p.sub(c));
    let has_neg = c1 < -1e-12 || c2 < -1e-12 || c3 < -1e-12;
    let has_pos = c1 > 1e-12 || c2 > 1e-12 || c3 > 1e-12;
    !(has_neg && has_pos)
}

/// Robust 2D ear-clipping triangulator for a simple (or hole-bridged) CCW polygon.
fn ear_clip_2d(pts: &[Vec2]) -> Vec<u32> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![0, 1, 2];
    }

    let mut idx_ring: Vec<usize> = (0..n).collect();
    let mut tris: Vec<u32> = Vec::with_capacity((n - 2) * 3);
    let mut guard = n * n + 16;

    while idx_ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = idx_ring.len();
        let mut clipped = false;

        // Pass 1: strict ear test (positive area, no other vertex inside)
        for i in 0..m {
            let i_prev = idx_ring[(i + m - 1) % m];
            let i_curr = idx_ring[i];
            let i_next = idx_ring[(i + 1) % m];
            let a = pts[i_prev];
            let b = pts[i_curr];
            let c = pts[i_next];
            let cross = b.sub(a).cross(c.sub(a));
            if cross <= 1e-11 {
                continue;
            }
            let mut any_inside = false;
            for &k in &idx_ring {
                if k == i_prev || k == i_curr || k == i_next {
                    continue;
                }
                let p = pts[k];
                // Skip exact coincident bridge vertices
                if p.sub(a).norm_sq() < 1e-12
                    || p.sub(b).norm_sq() < 1e-12
                    || p.sub(c).norm_sq() < 1e-12
                {
                    continue;
                }
                if point_in_triangle_2d(p, a, b, c) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                tris.push(i_prev as u32);
                tris.push(i_curr as u32);
                tris.push(i_next as u32);
                idx_ring.remove(i);
                clipped = true;
                break;
            }
        }

        if clipped {
            continue;
        }

        // Pass 2: remove collinear / zero-area pinch vertices
        let mut removed_collinear = false;
        for i in 0..m {
            let a = pts[idx_ring[(i + m - 1) % m]];
            let b = pts[idx_ring[i]];
            let c = pts[idx_ring[(i + 1) % m]];
            if b.sub(a).cross(c.sub(a)).abs() <= 1e-10 {
                idx_ring.remove(i);
                removed_collinear = true;
                break;
            }
        }
        if removed_collinear {
            continue;
        }

        // Pass 3: relaxed fallback for nearly self-touching CAD contours (pick best convex ear)
        let mut best_i = None;
        let mut best_area = -1.0_f64;
        for i in 0..m {
            let a = pts[idx_ring[(i + m - 1) % m]];
            let b = pts[idx_ring[i]];
            let c = pts[idx_ring[(i + 1) % m]];
            let cr = b.sub(a).cross(c.sub(a));
            if cr > 0.0 && (best_i.is_none() || cr < best_area) {
                best_area = cr;
                best_i = Some(i);
            }
        }
        if let Some(i) = best_i {
            let i_prev = idx_ring[(i + m - 1) % m];
            let i_curr = idx_ring[i];
            let i_next = idx_ring[(i + 1) % m];
            tris.push(i_prev as u32);
            tris.push(i_curr as u32);
            tris.push(i_next as u32);
            idx_ring.remove(i);
        } else {
            break;
        }
    }

    if idx_ring.len() == 3 {
        tris.push(idx_ring[0] as u32);
        tris.push(idx_ring[1] as u32);
        tris.push(idx_ring[2] as u32);
    }

    tris
}

/// Pure-Rust Bowyer-Watson 2D Delaunay triangulation for point sets up to ~2000 vertices.
fn delaunay_2d(points: &[Vec2]) -> Vec<u32> {
    let n = points.len();
    if n < 3 {
        return Vec::new();
    }

    let (x0, x1, y0, y1) = bbox_2d(points);
    let dx = (x1 - x0).max(1e-3);
    let dy = (y1 - y0).max(1e-3);
    let delta = dx.max(dy) * 20.0;
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);

    // Super-triangle vertices appended at indices n, n+1, n+2
    let mut pts = Vec::with_capacity(n + 3);
    pts.extend_from_slice(points);
    pts.push(Vec2::new(cx - delta, cy - delta));
    pts.push(Vec2::new(cx + delta, cy - delta));
    pts.push(Vec2::new(cx, cy + delta));

    #[derive(Clone, Copy)]
    struct Tri {
        a: usize,
        b: usize,
        c: usize,
        cc_x: f64,
        cc_y: f64,
        cc_r2: f64,
    }

    let make_tri = |a: usize, b: usize, c: usize, pts: &[Vec2]| -> Option<Tri> {
        let pa = pts[a];
        let pb = pts[b];
        let pc = pts[c];
        let d = 2.0 * (pa.x * (pb.y - pc.y) + pb.x * (pc.y - pa.y) + pc.x * (pa.y - pb.y));
        if d.abs() < 1e-18 {
            return None;
        }
        let a2 = pa.x * pa.x + pa.y * pa.y;
        let b2 = pb.x * pb.x + pb.y * pb.y;
        let c2 = pc.x * pc.x + pc.y * pc.y;
        let ux = (a2 * (pb.y - pc.y) + b2 * (pc.y - pa.y) + c2 * (pa.y - pb.y)) / d;
        let uy = (a2 * (pc.x - pb.x) + b2 * (pa.x - pc.x) + c2 * (pb.x - pa.x)) / d;
        let r2 = (pa.x - ux) * (pa.x - ux) + (pa.y - uy) * (pa.y - uy);
        Some(Tri {
            a,
            b,
            c,
            cc_x: ux,
            cc_y: uy,
            cc_r2: r2,
        })
    };

    let Some(super_tri) = make_tri(n, n + 1, n + 2, &pts) else {
        return Vec::new();
    };
    let mut tris = Vec::with_capacity(n * 2 + 4);
    tris.push(super_tri);

    let mut bad_edges: Vec<(usize, usize)> = Vec::new();
    for pi in 0..n {
        let p = pts[pi];
        bad_edges.clear();
        let mut keep_idx = 0usize;
        for ti in 0..tris.len() {
            let t = tris[ti];
            let d2 = (p.x - t.cc_x) * (p.x - t.cc_x) + (p.y - t.cc_y) * (p.y - t.cc_y);
            if d2 <= t.cc_r2 * (1.0 + 1e-11) + 1e-12 {
                bad_edges.push((t.a, t.b));
                bad_edges.push((t.b, t.c));
                bad_edges.push((t.c, t.a));
            } else {
                tris[keep_idx] = t;
                keep_idx += 1;
            }
        }
        tris.truncate(keep_idx);

        // Keep only non-shared boundary edges of the polygonal cavity
        for i in 0..bad_edges.len() {
            let (u, v) = bad_edges[i];
            let mut shared = false;
            for (j, &(u2, v2)) in bad_edges.iter().enumerate() {
                if i != j && ((u == u2 && v == v2) || (u == v2 && v == u2)) {
                    shared = true;
                    break;
                }
            }
            if !shared {
                if let Some(nt) = make_tri(u, v, pi, &pts) {
                    tris.push(nt);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        if t.a < n && t.b < n && t.c < n {
            out.push(t.a as u32);
            out.push(t.b as u32);
            out.push(t.c as u32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_planar_polygon_with_two_holes_exact_area() {
        // 100x60 outer rectangle with two 10x10 square holes -> exact area = 6000 - 200 = 5800
        let outer = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 60.0),
            Vec2::new(0.0, 60.0),
        ];
        let hole1 = vec![
            Vec2::new(15.0, 20.0),
            Vec2::new(15.0, 30.0),
            Vec2::new(25.0, 30.0),
            Vec2::new(25.0, 20.0),
        ];
        let hole2 = vec![
            Vec2::new(65.0, 25.0),
            Vec2::new(65.0, 35.0),
            Vec2::new(75.0, 35.0),
            Vec2::new(75.0, 25.0),
        ];
        let (verts, tris) = triangulate_polygon_with_holes(&outer, &[hole1, hole2]);
        assert!(!tris.is_empty());
        let mut area = 0.0;
        for k in (0..tris.len()).step_by(3) {
            let a = verts[tris[k] as usize];
            let b = verts[tris[k + 1] as usize];
            let c = verts[tris[k + 2] as usize];
            area += 0.5 * b.sub(a).cross(c.sub(a));
        }
        assert!((area - 5800.0).abs() < 1e-6, "area mismatch: {area}");
    }
}
