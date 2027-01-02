//! STEP entity graph resolution into a clean in-memory B-Rep model.
//!
//! Handles unit conversion (SI & conversion-based units to millimeters), full assembly
//! hierarchies (`NEXT_ASSEMBLY_USAGE_OCCURRENCE`, `ITEM_DEFINED_TRANSFORMATION`,
//! `SHAPE_REPRESENTATION_RELATIONSHIP`, `MAPPED_ITEM`), solid/shell/faceted/surface containers,
//! and cycle/depth guards.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::error::{OpenBrepError, Result};
use crate::geometry::{Curve2D, Curve3D, PCurveRef, Surface3D};
use crate::math::{Frame3D, Transform3D, Vec2, Vec3};
use crate::nurbs::{build_knot_vector, BSplineCurve2D, BSplineCurve3D, BSplineSurface3D};
use crate::step_parser::{ParseLimits, StepDocument, StepEntity, StepHeader, StepRecord, StepValue};

/// Resolved oriented edge within a face boundary loop.
#[derive(Debug, Clone)]
pub struct BRepEdgeUse {
    /// Original STEP `#id` of the `EDGE_CURVE` (0 for synthetic `POLY_LOOP` segments).
    pub edge_curve_id: u32,
    pub start_point: Vec3,
    pub end_point: Vec3,
    pub curve: Curve3D,
    /// `EDGE_CURVE.same_sense` (whether `curve` runs from `start_point` to `end_point`).
    pub curve_same_sense: bool,
    /// `ORIENTED_EDGE.orientation` (whether the loop traverses `start -> end` or `end -> start`).
    pub orientation: bool,
}

/// Resolved face boundary (`FACE_OUTER_BOUND` or `FACE_BOUND`).
#[derive(Debug, Clone)]
pub struct BRepBound {
    pub is_outer: bool,
    pub orientation: bool,
    pub edges: Vec<BRepEdgeUse>,
    /// Direct polygon vertices when bound comes from a `POLY_LOOP` (`FACETED_BREP`).
    pub poly_loop: Option<Vec<Vec3>>,
}

/// Resolved B-Rep face (`ADVANCED_FACE` / `FACE_SURFACE` / faceted `FACE`) in millimeter world coordinates.
#[derive(Debug, Clone)]
pub struct BRepFace {
    pub face_index: u32,
    pub entity_id: u32,
    pub instance_id: u32,
    /// Monotonic shell index inside the resolved model (0 = loose/unassigned face).
    pub shell_id: u32,
    /// True when this face belongs to a `CLOSED_SHELL` / `MANIFOLD_SOLID_BREP` / `FACETED_BREP`.
    pub is_closed_shell: bool,
    /// True when this face belongs to an internal void shell of a `BREP_WITH_VOIDS`.
    pub is_void_shell: bool,
    pub surface_entity_id: u32,
    pub surface: Surface3D,
    pub same_sense: bool,
    pub bounds: Vec<BRepBound>,
    /// Scale factor applied to this face's STEP coordinate system (needed for `PCURVE` parameter alignment).
    pub unit_scale_to_mm: f64,
}

/// Top-level resolved B-Rep model ready for tessellation and AFR.
#[derive(Debug, Clone)]
pub struct BRepModel {
    pub header: StepHeader,
    pub unit_scale_to_mm: f64,
    pub unit_name: String,
    pub entity_count: usize,
    pub solid_count: usize,
    pub shell_count: usize,
    pub instance_count: usize,
    pub faces: Vec<BRepFace>,
    /// Standalone 3D wireframe curves (when a STEP file contains `GEOMETRIC_CURVE_SET` / wireframe).
    pub wireframe_curves: Vec<Curve3D>,
}

/// Lightweight metadata summary returned by `inspect_step_summary`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepModelSummary {
    pub schemas: Vec<String>,
    pub file_name: String,
    pub originating_system: String,
    pub unit_name: String,
    pub unit_scale_to_mm: f64,
    pub entity_count: usize,
    pub solid_count: usize,
    pub shell_count: usize,
    pub instance_count: usize,
    pub face_count: usize,
    pub surface_type_counts: FxHashMap<String, usize>,
}

impl BRepModel {
    /// Build a `BRepModel` directly from raw STEP bytes.
    pub fn from_step_bytes(data: &[u8]) -> Result<Self> {
        Self::from_step_bytes_with_limits(data, ParseLimits::default())
    }

    /// Build a `BRepModel` from raw STEP bytes with custom anti-DoS limits.
    pub fn from_step_bytes_with_limits(data: &[u8], limits: ParseLimits) -> Result<Self> {
        let doc = StepDocument::parse_bytes_with_limits(data, limits)?;
        Self::from_document(&doc, limits)
    }

    /// Build a `BRepModel` from a parsed `StepDocument`.
    pub fn from_document(doc: &StepDocument, limits: ParseLimits) -> Result<Self> {
        let mut resolver = Resolver::new(doc, limits);
        resolver.build_model()
    }

    /// Return a compact summary of the resolved STEP model without running tessellation.
    pub fn summary(&self) -> StepModelSummary {
        let mut surface_type_counts: FxHashMap<String, usize> = FxHashMap::default();
        for f in &self.faces {
            *surface_type_counts
                .entry(f.surface.kind().as_str().to_owned())
                .or_insert(0) += 1;
        }
        StepModelSummary {
            schemas: self.header.schemas.clone(),
            file_name: self.header.file_name.clone(),
            originating_system: self.header.originating_system.clone(),
            unit_name: self.unit_name.clone(),
            unit_scale_to_mm: self.unit_scale_to_mm,
            entity_count: self.entity_count,
            solid_count: self.solid_count,
            shell_count: self.shell_count,
            instance_count: self.instance_count,
            face_count: self.faces.len(),
            surface_type_counts,
        }
    }
}

#[derive(Debug, Clone)]
struct RepChildLink {
    child_rep: u32,
    transform: Transform3D,
}

struct Resolver<'a> {
    doc: &'a StepDocument,
    limits: ParseLimits,
    global_unit_scale: f64,
    global_unit_name: String,
    angle_scale_to_rad: f64,
    rep_unit_scales: FxHashMap<u32, f64>,
    point_cache: FxHashMap<u32, Vec3>,
    dir_cache: FxHashMap<u32, Vec3>,
    frame_cache: FxHashMap<u32, Frame3D>,
    surface_cache: FxHashMap<u32, Option<Surface3D>>,
    curve_cache: FxHashMap<u32, Option<Curve3D>>,
    solid_count: usize,
    shell_count: usize,
    instance_count: usize,
    next_shell_id: u32,
    faces: Vec<BRepFace>,
    wireframe_curves: Vec<Curve3D>,
}

impl<'a> Resolver<'a> {
    fn new(doc: &'a StepDocument, limits: ParseLimits) -> Self {
        Self {
            doc,
            limits,
            global_unit_scale: 1.0,
            global_unit_name: "mm".to_owned(),
            angle_scale_to_rad: 1.0,
            rep_unit_scales: FxHashMap::default(),
            point_cache: FxHashMap::default(),
            dir_cache: FxHashMap::default(),
            frame_cache: FxHashMap::default(),
            surface_cache: FxHashMap::default(),
            curve_cache: FxHashMap::default(),
            solid_count: 0,
            shell_count: 0,
            instance_count: 0,
            next_shell_id: 1,
            faces: Vec::new(),
            wireframe_curves: Vec::new(),
        }
    }

    fn build_model(&mut self) -> Result<BRepModel> {
        self.resolve_units();
        self.traverse_representations()?;

        // Fallback if no faces were reached via SHAPE_REPRESENTATION
        if self.faces.is_empty() {
            let scale_xf = Transform3D::uniform_scale(self.global_unit_scale);
            let scale = self.global_unit_scale;
            let mut visited = FxHashSet::default();

            let mut solid_ids: Vec<u32> = self
                .doc
                .entities
                .iter()
                .filter_map(|(&id, ent)| {
                    if ent.has_record("MANIFOLD_SOLID_BREP")
                        || ent.has_record("BREP_WITH_VOIDS")
                        || ent.has_record("SHELL_BASED_SURFACE_MODEL")
                        || ent.has_record("FACETED_BREP")
                    {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            solid_ids.sort_unstable();

            if !solid_ids.is_empty() {
                self.instance_count = 1;
                for id in solid_ids {
                    self.collect_item(id, &scale_xf, scale, 0, &mut visited, 0);
                }
            } else {
                let mut shell_ids: Vec<u32> = self
                    .doc
                    .entities
                    .iter()
                    .filter_map(|(&id, ent)| {
                        if ent.has_record("CLOSED_SHELL") || ent.has_record("OPEN_SHELL") {
                            Some(id)
                        } else {
                            None
                        }
                    })
                    .collect();
                shell_ids.sort_unstable();
                if !shell_ids.is_empty() {
                    self.instance_count = 1;
                    for id in shell_ids {
                        self.collect_shell(id, true, false, &scale_xf, scale, 0, &mut visited, 0);
                    }
                } else {
                    let mut face_ids: Vec<u32> = self
                        .doc
                        .entities
                        .iter()
                        .filter_map(|(&id, ent)| {
                            if ent.has_record("ADVANCED_FACE") || ent.has_record("FACE_SURFACE") {
                                Some(id)
                            } else {
                                None
                            }
                        })
                        .collect();
                    face_ids.sort_unstable();
                    if !face_ids.is_empty() {
                        self.instance_count = 1;
                        for id in face_ids {
                            self.collect_face(id, true, 0, false, false, &scale_xf, scale, 0);
                        }
                    }
                }
            }
        }

        if self.faces.is_empty() && self.wireframe_curves.is_empty() {
            return Err(OpenBrepError::GeometryError(
                "no B-Rep faces or curves found in STEP file".into(),
            ));
        }

        Ok(BRepModel {
            header: self.doc.header.clone(),
            unit_scale_to_mm: self.global_unit_scale,
            unit_name: self.global_unit_name.clone(),
            entity_count: self.doc.entities.len(),
            solid_count: self.solid_count,
            shell_count: self.shell_count,
            instance_count: self.instance_count.max(1),
            faces: std::mem::take(&mut self.faces),
            wireframe_curves: std::mem::take(&mut self.wireframe_curves),
        })
    }

    // ------------------------------------------------------------------------
    // Units (SI_UNIT, CONVERSION_BASED_UNIT, GLOBAL_UNIT_ASSIGNED_CONTEXT)
    // ------------------------------------------------------------------------

    fn resolve_units(&mut self) {
        // First map context_id -> (length_scale_to_mm, unit_name, angle_scale_to_rad)
        let mut ctx_scales: FxHashMap<u32, (f64, String, f64)> = FxHashMap::default();
        let mut ids: Vec<u32> = self.doc.entities.keys().copied().collect();
        ids.sort_unstable();

        for &id in &ids {
            if let Some(ent) = self.doc.get(id) {
                if let Some(guac) = ent.find_record("GLOBAL_UNIT_ASSIGNED_CONTEXT") {
                    if let Some(list) = guac.list_arg(0) {
                        let mut len_s: Option<(f64, String)> = None;
                        let mut ang_s: Option<f64> = None;
                        for item in list {
                            if let Some(uid) = item.as_ref() {
                                if len_s.is_none() {
                                    len_s = self.resolve_length_unit(uid, 0);
                                }
                                if ang_s.is_none() {
                                    ang_s = self.resolve_angle_unit(uid, 0);
                                }
                            }
                        }
                        if let Some((ls, name)) = len_s {
                            ctx_scales.insert(id, (ls, name, ang_s.unwrap_or(1.0)));
                        }
                    }
                }
            }
        }

        // Fallback: scan standalone LENGTH_UNIT / CONVERSION_BASED_UNIT / SI_UNIT
        if ctx_scales.is_empty() {
            for &id in &ids {
                if let Some((ls, name)) = self.resolve_length_unit(id, 0) {
                    self.global_unit_scale = ls;
                    self.global_unit_name = name;
                    break;
                }
            }
            for &id in &ids {
                if let Some(a) = self.resolve_angle_unit(id, 0) {
                    self.angle_scale_to_rad = a;
                    break;
                }
            }
        } else {
            // Pick deterministic first context as global default
            let mut ctx_keys: Vec<u32> = ctx_scales.keys().copied().collect();
            ctx_keys.sort_unstable();
            if let Some((ls, name, ang)) = ctx_scales.get(&ctx_keys[0]) {
                self.global_unit_scale = *ls;
                self.global_unit_name = name.clone();
                self.angle_scale_to_rad = *ang;
            }
        }

        // Bind representation -> context length scale
        for &id in &ids {
            if let Some(ent) = self.doc.get(id) {
                if let Some(rec) = self.find_shape_rep_record(ent) {
                    if let Some(ctx_id) = rec.ref_arg(2) {
                        if let Some((ls, _, _)) = ctx_scales.get(&ctx_id) {
                            self.rep_unit_scales.insert(id, *ls);
                        }
                    }
                }
            }
        }
    }

    fn resolve_length_unit(&self, id: u32, depth: usize) -> Option<(f64, String)> {
        if depth > 8 {
            return None;
        }
        let ent = self.doc.get(id)?;
        // CONVERSION_BASED_UNIT('INCH', #measure_with_unit)
        if let Some(cbu) = ent.find_record("CONVERSION_BASED_UNIT") {
            if !ent.has_record("LENGTH_UNIT") && !cbu.str_arg(0).is_some_and(is_length_unit_name) {
                return None;
            }
            let name = cbu.str_arg(0).unwrap_or("").trim().to_ascii_uppercase();
            if let Some(mwu_id) = cbu.ref_arg(1) {
                if let Some(mwu) = self.doc.get(mwu_id) {
                    let rec = mwu
                        .find_record("LENGTH_MEASURE_WITH_UNIT")
                        .or_else(|| mwu.find_record("MEASURE_WITH_UNIT"));
                    if let Some(r) = rec {
                        let factor = r.f64_arg(0)?;
                        let base_scale = r
                            .ref_arg(1)
                            .and_then(|bid| self.resolve_length_unit(bid, depth + 1))
                            .map_or(1.0, |(s, _)| s);
                        let total = factor * base_scale;
                        if total.is_finite() && total > 1e-9 {
                            let nice = if name.is_empty() {
                                format!("custom({total:.4}mm)")
                            } else {
                                name.to_ascii_lowercase()
                            };
                            return Some((total, nice));
                        }
                    }
                }
            }
            return length_unit_by_name(&name);
        }

        if let Some(si) = ent.find_record("SI_UNIT") {
            let unit_name = si.arg(1).and_then(StepValue::as_enum).unwrap_or("");
            if unit_name == "METRE" {
                let prefix = si.arg(0).and_then(StepValue::as_enum);
                return Some(match prefix {
                    Some("MILLI") => (1.0, "mm".to_owned()),
                    Some("CENTI") => (10.0, "cm".to_owned()),
                    Some("DECI") => (100.0, "dm".to_owned()),
                    Some("MICRO") => (0.001, "um".to_owned()),
                    Some("NANO") => (1e-6, "nm".to_owned()),
                    Some("KILO") => (1_000_000.0, "km".to_owned()),
                    None => (1000.0, "m".to_owned()),
                    _ => (1.0, "mm".to_owned()),
                });
            }
        }
        None
    }

    fn resolve_angle_unit(&self, id: u32, depth: usize) -> Option<f64> {
        if depth > 8 {
            return None;
        }
        let ent = self.doc.get(id)?;
        if let Some(cbu) = ent.find_record("CONVERSION_BASED_UNIT") {
            let name = cbu.str_arg(0).unwrap_or("").trim().to_ascii_uppercase();
            if ent.has_record("PLANE_ANGLE_UNIT") || name.contains("DEGREE") {
                if let Some(mwu_id) = cbu.ref_arg(1) {
                    if let Some(mwu) = self.doc.get(mwu_id) {
                        let rec = mwu
                            .find_record("PLANE_ANGLE_MEASURE_WITH_UNIT")
                            .or_else(|| mwu.find_record("MEASURE_WITH_UNIT"));
                        if let Some(r) = rec {
                            if let Some(factor) = r.f64_arg(0) {
                                if factor.is_finite() && factor > 0.0 {
                                    return Some(factor);
                                }
                            }
                        }
                    }
                }
                if name.contains("DEGREE") {
                    return Some(std::f64::consts::PI / 180.0);
                }
            }
        }
        if let Some(si) = ent.find_record("SI_UNIT") {
            if si.arg(1).and_then(StepValue::as_enum) == Some("RADIAN") {
                return Some(1.0);
            }
        }
        None
    }

    // ------------------------------------------------------------------------
    // Representations & Assembly Hierarchy
    // ------------------------------------------------------------------------

    fn find_shape_rep_record<'b>(&self, ent: &'b StepEntity) -> Option<&'b StepRecord> {
        // Ignore AP242 tessellated visual overlays so they never double-instantiate solid B-Rep parts
        if ent.has_record("TESSELLATED_SHAPE_REPRESENTATION") {
            return None;
        }
        for name in [
            "ADVANCED_BREP_SHAPE_REPRESENTATION",
            "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
            "FACETED_BREP_SHAPE_REPRESENTATION",
            "GEOMETRICALLY_BOUNDED_SURFACE_SHAPE_REPRESENTATION",
            "GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION",
            "SHAPE_REPRESENTATION",
        ] {
            if let Some(r) = ent.find_record(name) {
                return Some(r);
            }
        }
        None
    }

    fn traverse_representations(&mut self) -> Result<()> {
        let mut all_reps: Vec<u32> = Vec::new();
        let mut rep_items: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut rep_has_direct_geom: FxHashSet<u32> = FxHashSet::default();
        let mut rep_item_sets: FxHashMap<u32, FxHashSet<u32>> = FxHashMap::default();

        let mut sorted_ids: Vec<u32> = self.doc.entities.keys().copied().collect();
        sorted_ids.sort_unstable();

        for &id in &sorted_ids {
            let Some(ent) = self.doc.get(id) else {
                continue;
            };
            if let Some(rec) = self.find_shape_rep_record(ent) {
                all_reps.push(id);
                let mut items = Vec::new();
                let mut item_set = FxHashSet::default();
                if let Some(list) = rec.list_arg(1) {
                    for v in list {
                        if let Some(iid) = v.as_ref() {
                            items.push(iid);
                            item_set.insert(iid);
                            if self.is_geometric_item(iid) {
                                rep_has_direct_geom.insert(id);
                            }
                        }
                    }
                }
                rep_items.insert(id, items);
                rep_item_sets.insert(id, item_set);
            }
        }

        if all_reps.is_empty() {
            return Ok(());
        }

        // Map PRODUCT_DEFINITION -> SHAPE_REPRESENTATION via PRODUCT_DEFINITION_SHAPE + SHAPE_DEFINITION_REPRESENTATION
        let mut pds_to_pd: FxHashMap<u32, u32> = FxHashMap::default();
        let mut pd_to_reps: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for &id in &sorted_ids {
            if let Some(pds) = self.doc.get_record(id, "PRODUCT_DEFINITION_SHAPE") {
                if let Some(def) = pds.ref_arg(2) {
                    pds_to_pd.insert(id, def);
                }
            }
        }
        for &id in &sorted_ids {
            if let Some(sdr) = self.doc.get_record(id, "SHAPE_DEFINITION_REPRESENTATION") {
                if let (Some(pds_id), Some(rep_id)) = (sdr.ref_arg(0), sdr.ref_arg(1)) {
                    if let Some(&pd_id) = pds_to_pd.get(&pds_id) {
                        pd_to_reps.entry(pd_id).or_default().push(rep_id);
                    }
                }
            }
        }

        // Map relationship_id -> (parent_pd, child_pd) from CONTEXT_DEPENDENT_SHAPE_REPRESENTATION -> NAUO
        let mut rel_nauo_pds: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
        for &id in &sorted_ids {
            if let Some(cdsr) = self.doc.get_record(id, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION") {
                if let (Some(rel_id), Some(pds_id)) = (cdsr.ref_arg(0), cdsr.ref_arg(1)) {
                    if let Some(&nauo_id) = pds_to_pd.get(&pds_id) {
                        if let Some(nauo) = self
                            .doc
                            .get_record(nauo_id, "NEXT_ASSEMBLY_USAGE_OCCURRENCE")
                            .or_else(|| self.doc.get_record(nauo_id, "ASSEMBLY_COMPONENT_USAGE"))
                        {
                            if let (Some(parent_pd), Some(child_pd)) =
                                (nauo.ref_arg(3), nauo.ref_arg(4))
                            {
                                rel_nauo_pds.insert(rel_id, (parent_pd, child_pd));
                            }
                        }
                    }
                }
            }
        }

        // Build parent -> child links from REPRESENTATION_RELATIONSHIP / SHAPE_REPRESENTATION_RELATIONSHIP
        let mut children_map: FxHashMap<u32, Vec<RepChildLink>> = FxHashMap::default();
        let mut has_parent: FxHashSet<u32> = FxHashSet::default();
        let mut seen_rel_ids: FxHashSet<u32> = FxHashSet::default();

        for &id in &sorted_ids {
            let Some(ent) = self.doc.get(id) else {
                continue;
            };
            let rep_rel = ent
                .find_record("REPRESENTATION_RELATIONSHIP")
                .or_else(|| ent.find_record("SHAPE_REPRESENTATION_RELATIONSHIP"));
            let Some(rr) = rep_rel else {
                continue;
            };
            // Args: (name, desc, rep_1, rep_2)
            let (Some(rep1), Some(rep2)) = (rr.ref_arg(2), rr.ref_arg(3)) else {
                continue;
            };
            if rep1 == rep2 || !rep_items.contains_key(&rep1) || !rep_items.contains_key(&rep2) {
                continue;
            }
            if !seen_rel_ids.insert(id) {
                continue;
            }

            let idt_id = ent
                .find_record("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
                .and_then(|r| r.ref_arg(0));

            let idt_frames = idt_id.and_then(|tid| self.resolve_idt_frames(tid));

            // Determine direction (parent -> child) and transform (child -> parent)
            let (parent_rep, child_rep, xf) = if let Some(&(parent_pd, child_pd)) = rel_nauo_pds.get(&id)
            {
                let rep1_is_parent = pd_to_reps
                    .get(&parent_pd)
                    .is_some_and(|v| v.contains(&rep1));
                let rep2_is_parent = pd_to_reps
                    .get(&parent_pd)
                    .is_some_and(|v| v.contains(&rep2));
                let rep1_is_child = pd_to_reps
                    .get(&child_pd)
                    .is_some_and(|v| v.contains(&rep1));
                let rep2_is_child = pd_to_reps
                    .get(&child_pd)
                    .is_some_and(|v| v.contains(&rep2));

                if rep2_is_parent && rep1_is_child {
                    let xf = idt_frames
                        .map(|(f1, f2)| Transform3D::from_frames(&f1, &f2))
                        .unwrap_or_default();
                    (rep2, rep1, xf)
                } else if rep1_is_parent && rep2_is_child {
                    let xf = idt_frames
                        .map(|(f1, f2)| Transform3D::from_frames(&f2, &f1))
                        .unwrap_or_default();
                    (rep1, rep2, xf)
                } else {
                    // ISO 10303-41 default: rep_1 -> rep_2 via (item_1 -> item_2)
                    let xf = idt_frames
                        .map(|(f1, f2)| Transform3D::from_frames(&f1, &f2))
                        .unwrap_or_default();
                    (rep2, rep1, xf)
                }
            } else if let Some((f1, f2)) = idt_frames {
                // Check which representation owns item_1 vs item_2
                let (item1, item2) = idt_id
                    .and_then(|tid| self.doc.get_record(tid, "ITEM_DEFINED_TRANSFORMATION"))
                    .map_or((0, 0), |r| (r.ref_arg(2).unwrap_or(0), r.ref_arg(3).unwrap_or(0)));
                let rep1_has_1 = rep_item_sets.get(&rep1).is_some_and(|s| s.contains(&item1));
                let rep2_has_2 = rep_item_sets.get(&rep2).is_some_and(|s| s.contains(&item2));
                if rep1_has_1 && rep2_has_2 {
                    (rep2, rep1, Transform3D::from_frames(&f1, &f2))
                } else if rep_has_direct_geom.contains(&rep2) && !rep_has_direct_geom.contains(&rep1)
                {
                    (rep1, rep2, Transform3D::from_frames(&f2, &f1))
                } else {
                    (rep2, rep1, Transform3D::from_frames(&f1, &f2))
                }
            } else {
                // Untransformed SHAPE_REPRESENTATION_RELATIONSHIP (usually SHAPE_REP <-> ADVANCED_BREP_SHAPE_REP)
                if rep_has_direct_geom.contains(&rep2) && !rep_has_direct_geom.contains(&rep1) {
                    (rep1, rep2, Transform3D::identity())
                } else if rep_has_direct_geom.contains(&rep1) && !rep_has_direct_geom.contains(&rep2)
                {
                    (rep2, rep1, Transform3D::identity())
                } else {
                    (rep1, rep2, Transform3D::identity())
                }
            };

            children_map.entry(parent_rep).or_default().push(RepChildLink {
                child_rep,
                transform: xf,
            });
            has_parent.insert(child_rep);
        }

        // Also treat MAPPED_ITEM targets as referenced child reps
        for (&rep_id, items) in &rep_items {
            for &iid in items {
                if let Some(mi) = self.doc.get_record(iid, "MAPPED_ITEM") {
                    if let Some(rm_id) = mi.ref_arg(1) {
                        if let Some(rm) = self.doc.get_record(rm_id, "REPRESENTATION_MAP") {
                            if let Some(mapped_rep) = rm.ref_arg(1) {
                                if mapped_rep != rep_id && rep_items.contains_key(&mapped_rep) {
                                    let xf = self.resolve_mapped_item_transform(rm_id, mi.ref_arg(2));
                                    children_map.entry(rep_id).or_default().push(RepChildLink {
                                        child_rep: mapped_rep,
                                        transform: xf,
                                    });
                                    has_parent.insert(mapped_rep);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Collect all geometric items already owned by a typed child representation (e.g. ADVANCED_BREP_SHAPE_REPRESENTATION)
        // so auxiliary unparented plain SHAPE_REPRESENTATION aliases (common in AP242 exports) do not double-instantiate the same solid.
        let mut child_owned_geom: FxHashSet<u32> = FxHashSet::default();
        for &cid in &has_parent {
            if let Some(items) = rep_items.get(&cid) {
                for &iid in items {
                    if self.is_geometric_item(iid) {
                        child_owned_geom.insert(iid);
                    }
                }
            }
        }

        // Root representations: reps without parents that lead to geometry
        let mut roots: Vec<u32> = all_reps
            .iter()
            .copied()
            .filter(|id| !has_parent.contains(id))
            .filter(|id| {
                // Skip unparented plain SHAPE_REPRESENTATION that has no children and only re-lists
                // solids already instantiated by a parented ADVANCED_BREP_SHAPE_REPRESENTATION
                if children_map.contains_key(id) {
                    return true;
                }
                let is_plain_shape_rep = self
                    .doc
                    .get(*id)
                    .is_some_and(|e| e.has_record("SHAPE_REPRESENTATION") && !e.has_record("ADVANCED_BREP_SHAPE_REPRESENTATION"));
                if !is_plain_shape_rep {
                    return true;
                }
                let geom_items: Vec<u32> = rep_items
                    .get(id)
                    .map(|items| {
                        items
                            .iter()
                            .copied()
                            .filter(|&iid| self.is_geometric_item(iid))
                            .collect()
                    })
                    .unwrap_or_default();
                if geom_items.is_empty() {
                    return true;
                }
                !geom_items.iter().all(|iid| child_owned_geom.contains(iid))
            })
            .collect();
        if roots.is_empty() {
            roots = all_reps.clone();
        }

        // Visit roots; keep only those that actually contribute geometry or children
        let mut active_stack = FxHashSet::default();
        for root_id in roots {
            let scale = self
                .rep_unit_scales
                .get(&root_id)
                .copied()
                .unwrap_or(self.global_unit_scale);
            let root_xf = Transform3D::uniform_scale(scale);
            self.visit_rep(
                root_id,
                &root_xf,
                scale,
                &rep_items,
                &children_map,
                &mut active_stack,
                0,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_rep(
        &mut self,
        rep_id: u32,
        world_xf: &Transform3D,
        parent_scale: f64,
        rep_items: &FxHashMap<u32, Vec<u32>>,
        children_map: &FxHashMap<u32, Vec<RepChildLink>>,
        active_stack: &mut FxHashSet<u32>,
        depth: usize,
    ) -> Result<()> {
        if depth > self.limits.max_nesting_depth {
            return Err(OpenBrepError::LimitExceeded(format!(
                "assembly recursion depth exceeds {}",
                self.limits.max_nesting_depth
            )));
        }
        if !active_stack.insert(rep_id) {
            return Ok(()); // Cycle protection
        }

        let own_scale = self
            .rep_unit_scales
            .get(&rep_id)
            .copied()
            .unwrap_or(parent_scale);
        let eff_xf = if (own_scale - parent_scale).abs() > 1e-9 && parent_scale > 1e-12 {
            world_xf.mul(&Transform3D::uniform_scale(own_scale / parent_scale))
        } else {
            *world_xf
        };

        if let Some(items) = rep_items.get(&rep_id) {
            let mut has_geom = false;
            for &iid in items {
                if self.is_geometric_item(iid) {
                    has_geom = true;
                    break;
                }
            }
            if has_geom {
                if self.instance_count >= self.limits.max_instances {
                    active_stack.remove(&rep_id);
                    return Err(OpenBrepError::LimitExceeded(format!(
                        "assembly instance count exceeds {}",
                        self.limits.max_instances
                    )));
                }
                let inst_id = self.instance_count as u32;
                self.instance_count += 1;
                let mut visited_items = FxHashSet::default();
                for &iid in items {
                    self.collect_item(iid, &eff_xf, own_scale, inst_id, &mut visited_items, 0);
                }
            }
        }

        if let Some(links) = children_map.get(&rep_id) {
            for link in links {
                let child_xf = eff_xf.mul(&link.transform);
                self.visit_rep(
                    link.child_rep,
                    &child_xf,
                    own_scale,
                    rep_items,
                    children_map,
                    active_stack,
                    depth + 1,
                )?;
            }
        }

        active_stack.remove(&rep_id);
        Ok(())
    }

    fn is_geometric_item(&self, id: u32) -> bool {
        let Some(ent) = self.doc.get(id) else {
            return false;
        };
        ent.has_record("MANIFOLD_SOLID_BREP")
            || ent.has_record("BREP_WITH_VOIDS")
            || ent.has_record("SHELL_BASED_SURFACE_MODEL")
            || ent.has_record("FACETED_BREP")
            || ent.has_record("CLOSED_SHELL")
            || ent.has_record("OPEN_SHELL")
            || ent.has_record("GEOMETRIC_SET")
            || ent.has_record("GEOMETRIC_CURVE_SET")
            || ent.has_record("ADVANCED_FACE")
            || ent.has_record("FACE_SURFACE")
            || ent.has_record("EDGE_BASED_WIREFRAME_MODEL")
    }

    fn resolve_idt_frames(&mut self, idt_id: u32) -> Option<(Frame3D, Frame3D)> {
        let rec = self.doc.get_record(idt_id, "ITEM_DEFINED_TRANSFORMATION")?;
        let f1 = self.resolve_frame(rec.ref_arg(2)?)?;
        let f2 = self.resolve_frame(rec.ref_arg(3)?)?;
        Some((f1, f2))
    }

    fn resolve_mapped_item_transform(&mut self, rep_map_id: u32, target_id: Option<u32>) -> Transform3D {
        let origin_xf = self
            .doc
            .get_record(rep_map_id, "REPRESENTATION_MAP")
            .and_then(|r| r.ref_arg(0))
            .and_then(|ax| self.resolve_frame(ax))
            .map(|f| f.to_inverse_transform())
            .unwrap_or_default();

        let target_xf = target_id
            .and_then(|tid| self.resolve_operator_or_frame(tid))
            .unwrap_or_default();

        target_xf.mul(&origin_xf)
    }

    fn resolve_operator_or_frame(&mut self, id: u32) -> Option<Transform3D> {
        let ent = self.doc.get(id)?;
        if let Some(op) = ent
            .find_record("CARTESIAN_TRANSFORMATION_OPERATOR_3D")
            .or_else(|| ent.find_record("CARTESIAN_TRANSFORMATION_OPERATOR"))
        {
            // (name, desc, axis1, axis2, local_origin, scale, [axis3])
            let ax1 = op.ref_arg(2).and_then(|d| self.resolve_direction(d));
            let ax2 = op.ref_arg(3).and_then(|d| self.resolve_direction(d));
            let origin = op
                .ref_arg(4)
                .and_then(|p| self.resolve_point(p))
                .unwrap_or(Vec3::ZERO);
            let scale = op.f64_arg(5).unwrap_or(1.0);
            let ax3 = op.ref_arg(6).and_then(|d| self.resolve_direction(d));

            let x = ax1.and_then(|v| v.normalize()).unwrap_or(Vec3::X);
            let y_raw = ax2.unwrap_or_else(|| x.any_orthogonal());
            let y = y_raw
                .sub(x.scale(y_raw.dot(x)))
                .normalize()
                .unwrap_or_else(|| x.any_orthogonal());
            let z = ax3
                .and_then(|v| v.normalize())
                .unwrap_or_else(|| x.cross(y).normalize_or(Vec3::Z));

            let xs = x.scale(scale);
            let ys = y.scale(scale);
            let zs = z.scale(scale);
            return Some(Transform3D {
                m: [
                    [xs.x, ys.x, zs.x, origin.x],
                    [xs.y, ys.y, zs.y, origin.y],
                    [xs.z, ys.z, zs.z, origin.z],
                ],
            });
        }
        self.resolve_frame(id).map(|f| f.to_transform())
    }

    // ------------------------------------------------------------------------
    // Solids, Shells, Faces, Bounds, Edges
    // ------------------------------------------------------------------------

    fn collect_item(
        &mut self,
        id: u32,
        xf: &Transform3D,
        unit_scale: f64,
        inst_id: u32,
        visited: &mut FxHashSet<u32>,
        depth: usize,
    ) {
        if depth > self.limits.max_nesting_depth || !visited.insert(id) {
            return;
        }
        let Some(ent) = self.doc.get(id) else {
            return;
        };

        if let Some(rec) = ent.find_record("MANIFOLD_SOLID_BREP") {
            self.solid_count += 1;
            if let Some(shell_id) = rec.ref_arg(1) {
                self.collect_shell(shell_id, true, false, xf, unit_scale, inst_id, visited, depth + 1);
            }
            return;
        }
        if let Some(rec) = ent.find_record("BREP_WITH_VOIDS") {
            self.solid_count += 1;
            if let Some(outer_id) = rec.ref_arg(1) {
                self.collect_shell(outer_id, true, false, xf, unit_scale, inst_id, visited, depth + 1);
            }
            if let Some(voids) = rec.list_arg(2) {
                for v in voids {
                    if let Some(vid) = v.as_ref() {
                        self.collect_shell(vid, true, true, xf, unit_scale, inst_id, visited, depth + 1);
                    }
                }
            }
            return;
        }
        if let Some(rec) = ent.find_record("FACETED_BREP") {
            self.solid_count += 1;
            if let Some(shell_id) = rec.ref_arg(1) {
                self.collect_shell(shell_id, true, false, xf, unit_scale, inst_id, visited, depth + 1);
            }
            return;
        }
        if let Some(rec) = ent.find_record("SHELL_BASED_SURFACE_MODEL") {
            if let Some(shells) = rec.list_arg(1) {
                for s in shells {
                    if let Some(sid) = s.as_ref() {
                        self.collect_shell(sid, true, false, xf, unit_scale, inst_id, visited, depth + 1);
                    }
                }
            }
            return;
        }
        if ent.has_record("CLOSED_SHELL")
            || ent.has_record("OPEN_SHELL")
            || ent.has_record("ORIENTED_CLOSED_SHELL")
            || ent.has_record("ORIENTED_OPEN_SHELL")
        {
            self.collect_shell(id, true, false, xf, unit_scale, inst_id, visited, depth + 1);
            return;
        }
        if let Some(rec) = ent
            .find_record("GEOMETRIC_SET")
            .or_else(|| ent.find_record("GEOMETRIC_CURVE_SET"))
        {
            if let Some(elems) = rec.list_arg(1) {
                for el in elems {
                    if let Some(eid) = el.as_ref() {
                        if let Some(child_ent) = self.doc.get(eid) {
                            if child_ent.has_record("ADVANCED_FACE")
                                || child_ent.has_record("FACE_SURFACE")
                            {
                                self.collect_face(eid, true, 0, false, false, xf, unit_scale, inst_id);
                            } else if let Some(c) = self.resolve_curve_3d(eid, 0) {
                                self.wireframe_curves.push(c.transformed(xf));
                            } else {
                                self.collect_item(
                                    eid,
                                    xf,
                                    unit_scale,
                                    inst_id,
                                    visited,
                                    depth + 1,
                                );
                            }
                        }
                    }
                }
            }
            return;
        }
        if let Some(rec) = ent.find_record("EDGE_BASED_WIREFRAME_MODEL") {
            if let Some(sets) = rec.list_arg(1) {
                for s in sets {
                    if let Some(sid) = s.as_ref() {
                        if let Some(ces) = self.doc.get_record(sid, "CONNECTED_EDGE_SET") {
                            if let Some(edges) = ces.list_arg(1) {
                                for e in edges {
                                    if let Some(eid) = e.as_ref() {
                                        if let Some(ec) = self.doc.get_record(eid, "EDGE_CURVE") {
                                            if let Some(cid) = ec.ref_arg(3) {
                                                if let Some(c) = self.resolve_curve_3d(cid, 0) {
                                                    self.wireframe_curves.push(c.transformed(xf));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        if ent.has_record("ADVANCED_FACE") || ent.has_record("FACE_SURFACE") {
            self.collect_face(id, true, 0, false, false, xf, unit_scale, inst_id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_shell(
        &mut self,
        id: u32,
        orientation: bool,
        is_void: bool,
        xf: &Transform3D,
        unit_scale: f64,
        inst_id: u32,
        visited: &mut FxHashSet<u32>,
        depth: usize,
    ) {
        if depth > self.limits.max_nesting_depth || !visited.insert(id) {
            return;
        }
        let Some(ent) = self.doc.get(id) else {
            return;
        };
        if let Some(rec) = ent
            .find_record("ORIENTED_CLOSED_SHELL")
            .or_else(|| ent.find_record("ORIENTED_OPEN_SHELL"))
        {
            // (name, *, #shell, orientation)
            let ori = rec.bool_arg(3).unwrap_or(true);
            if let Some(inner) = rec.ref_arg(2) {
                self.collect_shell(
                    inner,
                    orientation == ori,
                    is_void,
                    xf,
                    unit_scale,
                    inst_id,
                    visited,
                    depth + 1,
                );
            }
            return;
        }

        let (is_closed, rec) = if let Some(r) = ent.find_record("CLOSED_SHELL") {
            (true, r)
        } else if let Some(r) = ent.find_record("OPEN_SHELL") {
            (false, r)
        } else {
            return;
        };

        self.shell_count += 1;
        let shell_uid = self.next_shell_id;
        self.next_shell_id = self.next_shell_id.saturating_add(1);
        let Some(face_list) = rec.list_arg(1) else {
            return;
        };
        for fval in face_list {
            if let Some(fid) = fval.as_ref() {
                self.collect_face(
                    fid,
                    orientation,
                    shell_uid,
                    is_closed,
                    is_void,
                    xf,
                    unit_scale,
                    inst_id,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_face(
        &mut self,
        face_id: u32,
        shell_orient: bool,
        shell_uid: u32,
        is_closed_shell: bool,
        is_void_shell: bool,
        xf: &Transform3D,
        unit_scale: f64,
        inst_id: u32,
    ) {
        let Some(ent) = self.doc.get(face_id) else {
            return;
        };

        // Support ORIENTED_FACE wrapper
        if let Some(of) = ent.find_record("ORIENTED_FACE") {
            let ori = of.bool_arg(3).unwrap_or(true);
            if let Some(inner_fid) = of.ref_arg(2) {
                if inner_fid != face_id {
                    self.collect_face(
                        inner_fid,
                        shell_orient == ori,
                        shell_uid,
                        is_closed_shell,
                        is_void_shell,
                        xf,
                        unit_scale,
                        inst_id,
                    );
                }
            }
            return;
        }

        // ADVANCED_FACE / FACE_SURFACE: (name, bounds, #face_geometry, same_sense)
        let rec = ent
            .find_record("ADVANCED_FACE")
            .or_else(|| ent.find_record("FACE_SURFACE"));

        if let Some(rec) = rec {
            let Some(surf_id) = rec.ref_arg(2) else {
                return;
            };
            let Some(surf_local) = self.resolve_surface_3d(surf_id, 0) else {
                return;
            };
            let raw_sense = rec.bool_arg(3).unwrap_or(true);
            let same_sense = (raw_sense == shell_orient) ^ xf.reverses_orientation();
            let surface = surf_local.transformed(xf);

            let mut bounds = Vec::new();
            if let Some(bound_vals) = rec.list_arg(1) {
                for bv in bound_vals {
                    if let Some(bid) = bv.as_ref() {
                        if let Some(b) = self.resolve_bound(bid, xf) {
                            bounds.push(b);
                        }
                    }
                }
            }

            let face_index = self.faces.len() as u32;
            self.faces.push(BRepFace {
                face_index,
                entity_id: face_id,
                instance_id: inst_id,
                shell_id: shell_uid,
                is_closed_shell,
                is_void_shell,
                surface_entity_id: surf_id,
                surface,
                same_sense,
                bounds,
                unit_scale_to_mm: unit_scale,
            });
            return;
        }

        // Plain faceted FACE(name, bounds) with POLY_LOOP (used by FACETED_BREP)
        if let Some(rec) = ent.find_record("FACE") {
            let mut bounds = Vec::new();
            if let Some(bound_vals) = rec.list_arg(1) {
                for bv in bound_vals {
                    if let Some(bid) = bv.as_ref() {
                        if let Some(b) = self.resolve_bound(bid, xf) {
                            bounds.push(b);
                        }
                    }
                }
            }
            if let Some(plane) = plane_from_bounds(&bounds) {
                let face_index = self.faces.len() as u32;
                self.faces.push(BRepFace {
                    face_index,
                    entity_id: face_id,
                    instance_id: inst_id,
                    shell_id: shell_uid,
                    is_closed_shell,
                    is_void_shell,
                    surface_entity_id: 0,
                    surface: Surface3D::Plane { frame: plane },
                    same_sense: shell_orient ^ xf.reverses_orientation(),
                    bounds,
                    unit_scale_to_mm: unit_scale,
                });
            }
        }
    }

    fn resolve_bound(&mut self, bound_id: u32, xf: &Transform3D) -> Option<BRepBound> {
        let ent = self.doc.get(bound_id)?;
        let (is_outer, rec) = if let Some(r) = ent.find_record("FACE_OUTER_BOUND") {
            (true, r)
        } else {
            let r = ent.find_record("FACE_BOUND")?;
            (false, r)
        };
        let loop_id = rec.ref_arg(1)?;
        let orientation = rec.bool_arg(2).unwrap_or(true);
        let loop_ent = self.doc.get(loop_id)?;

        // POLY_LOOP(name, (#pt1, #pt2, ...))
        if let Some(pl) = loop_ent.find_record("POLY_LOOP") {
            let pts_val = pl.list_arg(1)?;
            let mut pts = Vec::with_capacity(pts_val.len());
            for pv in pts_val {
                if let Some(pid) = pv.as_ref() {
                    if let Some(p) = self.resolve_point(pid) {
                        pts.push(xf.transform_point(p));
                    }
                }
            }
            if !orientation {
                pts.reverse();
            }
            return Some(BRepBound {
                is_outer,
                orientation,
                edges: Vec::new(),
                poly_loop: Some(pts),
            });
        }

        // VERTEX_LOOP (degenerate pole boundary on sphere/cone apex — valid, empty edge list)
        if loop_ent.has_record("VERTEX_LOOP") {
            return None;
        }

        // EDGE_LOOP(name, (#oe1, #oe2, ...))
        let el = loop_ent.find_record("EDGE_LOOP")?;
        let oe_list = el.list_arg(1)?;
        let mut edges = Vec::with_capacity(oe_list.len());

        for oev in oe_list {
            let Some(oe_id) = oev.as_ref() else {
                continue;
            };
            let Some(oe) = self.doc.get_record(oe_id, "ORIENTED_EDGE") else {
                continue;
            };
            // ORIENTED_EDGE(name, *, *, #edge_element, orientation)
            let Some(ec_id) = oe.ref_arg(3) else {
                continue;
            };
            let oe_orient = oe.bool_arg(4).unwrap_or(true);
            let Some(ec) = self.doc.get_record(ec_id, "EDGE_CURVE") else {
                continue;
            };
            // EDGE_CURVE(name, #v_start, #v_end, #edge_geom, same_sense)
            let v_start_id = ec.ref_arg(1);
            let v_end_id = ec.ref_arg(2);
            let Some(geom_id) = ec.ref_arg(3) else {
                continue;
            };
            let same_sense = ec.bool_arg(4).unwrap_or(true);

            let Some(curve_local) = self.resolve_curve_3d(geom_id, 0) else {
                continue;
            };
            let curve = curve_local.transformed(xf);
            let p_start = v_start_id
                .and_then(|vid| self.resolve_vertex_point(vid))
                .map(|p| xf.transform_point(p))
                .unwrap_or_else(|| curve.eval(curve.default_domain().0));
            let p_end = v_end_id
                .and_then(|vid| self.resolve_vertex_point(vid))
                .map(|p| xf.transform_point(p))
                .unwrap_or_else(|| curve.eval(curve.default_domain().1));

            edges.push(BRepEdgeUse {
                edge_curve_id: ec_id,
                start_point: p_start,
                end_point: p_end,
                curve,
                curve_same_sense: same_sense,
                orientation: oe_orient,
            });
        }

        // Apply bound orientation (flip loop order & each edge's orientation if FACE_BOUND orientation is .F.)
        if !orientation {
            edges.reverse();
            for e in &mut edges {
                e.orientation = !e.orientation;
            }
        }

        if edges.is_empty() {
            None
        } else {
            Some(BRepBound {
                is_outer,
                orientation,
                edges,
                poly_loop: None,
            })
        }
    }

    // ------------------------------------------------------------------------
    // Points, Directions, Frames
    // ------------------------------------------------------------------------

    fn resolve_vertex_point(&mut self, id: u32) -> Option<Vec3> {
        let vp = self.doc.get_record(id, "VERTEX_POINT")?;
        let pid = vp.ref_arg(1)?;
        self.resolve_point(pid)
    }

    fn resolve_point(&mut self, id: u32) -> Option<Vec3> {
        if let Some(&p) = self.point_cache.get(&id) {
            return Some(p);
        }
        let rec = self.doc.get_record(id, "CARTESIAN_POINT")?;
        let coords = rec.list_arg(1)?;
        let x = coords.first().and_then(StepValue::as_f64)?;
        let y = coords.get(1).and_then(StepValue::as_f64).unwrap_or(0.0);
        let z = coords.get(2).and_then(StepValue::as_f64).unwrap_or(0.0);
        let p = Vec3::new(x, y, z);
        if !p.is_finite() {
            return None;
        }
        self.point_cache.insert(id, p);
        Some(p)
    }

    fn resolve_point_2d(&self, id: u32) -> Option<Vec2> {
        let rec = self.doc.get_record(id, "CARTESIAN_POINT")?;
        let coords = rec.list_arg(1)?;
        let x = coords.first().and_then(StepValue::as_f64)?;
        let y = coords.get(1).and_then(StepValue::as_f64).unwrap_or(0.0);
        let p = Vec2::new(x, y);
        p.is_finite().then_some(p)
    }

    fn resolve_direction(&mut self, id: u32) -> Option<Vec3> {
        if let Some(&d) = self.dir_cache.get(&id) {
            return Some(d);
        }
        let rec = self.doc.get_record(id, "DIRECTION")?;
        let coords = rec.list_arg(1)?;
        let x = coords.first().and_then(StepValue::as_f64)?;
        let y = coords.get(1).and_then(StepValue::as_f64).unwrap_or(0.0);
        let z = coords.get(2).and_then(StepValue::as_f64).unwrap_or(0.0);
        let d = Vec3::new(x, y, z).normalize()?;
        self.dir_cache.insert(id, d);
        Some(d)
    }

    fn resolve_direction_2d(&self, id: u32) -> Option<Vec2> {
        let rec = self.doc.get_record(id, "DIRECTION")?;
        let coords = rec.list_arg(1)?;
        let x = coords.first().and_then(StepValue::as_f64)?;
        let y = coords.get(1).and_then(StepValue::as_f64).unwrap_or(0.0);
        let v = Vec2::new(x, y);
        let n = v.norm();
        if n > 1e-15 && n.is_finite() {
            Some(v.scale(1.0 / n))
        } else {
            None
        }
    }

    fn resolve_vector_3d(&mut self, id: u32) -> Option<Vec3> {
        let rec = self.doc.get_record(id, "VECTOR")?;
        let dir = self.resolve_direction(rec.ref_arg(1)?)?;
        let mag = rec.f64_arg(2).unwrap_or(1.0);
        Some(dir.scale(mag))
    }

    fn resolve_vector_2d(&self, id: u32) -> Option<Vec2> {
        let rec = self.doc.get_record(id, "VECTOR")?;
        let dir = self.resolve_direction_2d(rec.ref_arg(1)?)?;
        let mag = rec.f64_arg(2).unwrap_or(1.0);
        Some(dir.scale(mag))
    }

    fn resolve_frame(&mut self, id: u32) -> Option<Frame3D> {
        if let Some(&f) = self.frame_cache.get(&id) {
            return Some(f);
        }
        let ent = self.doc.get(id)?;
        let frame = if let Some(ax2) = ent.find_record("AXIS2_PLACEMENT_3D") {
            let origin = self.resolve_point(ax2.ref_arg(1)?)?;
            let z = ax2.ref_arg(2).and_then(|d| self.resolve_direction(d));
            let x = ax2.ref_arg(3).and_then(|d| self.resolve_direction(d));
            Frame3D::from_axes(origin, z, x)
        } else {
            let ax1 = ent.find_record("AXIS1_PLACEMENT")?;
            let origin = self.resolve_point(ax1.ref_arg(1)?)?;
            let z = ax1.ref_arg(2).and_then(|d| self.resolve_direction(d));
            Frame3D::from_axes(origin, z, None)
        };
        self.frame_cache.insert(id, frame);
        Some(frame)
    }

    fn resolve_frame_2d(&self, id: u32) -> Option<(Vec2, Vec2, Vec2)> {
        let rec = self.doc.get_record(id, "AXIS2_PLACEMENT_2D")?;
        let origin = self.resolve_point_2d(rec.ref_arg(1)?)?;
        let x = rec
            .ref_arg(2)
            .and_then(|d| self.resolve_direction_2d(d))
            .unwrap_or(Vec2::new(1.0, 0.0));
        let y = Vec2::new(-x.y, x.x);
        Some((origin, x, y))
    }

    // ------------------------------------------------------------------------
    // Curves (3D & 2D)
    // ------------------------------------------------------------------------

    fn resolve_curve_3d(&mut self, id: u32, depth: usize) -> Option<Curve3D> {
        if depth > self.limits.max_nesting_depth {
            return None;
        }
        if let Some(cached) = self.curve_cache.get(&id) {
            return cached.clone();
        }
        // Insert sentinel None to guard against cyclic entity graphs (#1 -> #2 -> #1)
        self.curve_cache.insert(id, None);
        let result = self.resolve_curve_3d_uncached(id, depth);
        self.curve_cache.insert(id, result.clone());
        result
    }

    fn resolve_curve_3d_uncached(&mut self, id: u32, depth: usize) -> Option<Curve3D> {
        let ent = self.doc.get(id)?;

        if let Some(r) = ent.find_record("LINE") {
            let origin = self.resolve_point(r.ref_arg(1)?)?;
            let dir = self.resolve_vector_3d(r.ref_arg(2)?)?;
            return Some(Curve3D::Line { origin, dir });
        }

        if let Some(r) = ent.find_record("CIRCLE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let radius = r.f64_arg(2)?;
            if radius <= 0.0 {
                return None;
            }
            return Some(Curve3D::Circle { frame, radius });
        }

        if let Some(r) = ent.find_record("ELLIPSE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let a = r.f64_arg(2)?;
            let b = r.f64_arg(3)?;
            if a <= 0.0 || b <= 0.0 {
                return None;
            }
            return Some(Curve3D::Ellipse {
                frame,
                semi_axis_1: a,
                semi_axis_2: b,
            });
        }

        if let Some(r) = ent.find_record("PARABOLA") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let focal_dist = r.f64_arg(2)?;
            return Some(Curve3D::Parabola { frame, focal_dist });
        }

        if let Some(r) = ent.find_record("HYPERBOLA") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let semi_axis = r.f64_arg(2)?;
            let semi_imag_axis = r.f64_arg(3)?;
            return Some(Curve3D::Hyperbola {
                frame,
                semi_axis,
                semi_imag_axis,
            });
        }

        if let Some(r) = ent.find_record("POLYLINE") {
            let list = r.list_arg(1)?;
            let mut pts = Vec::with_capacity(list.len());
            for v in list {
                if let Some(pid) = v.as_ref() {
                    if let Some(p) = self.resolve_point(pid) {
                        pts.push(p);
                    }
                }
            }
            return (!pts.is_empty()).then_some(Curve3D::Polyline(pts));
        }

        if let Some(r) = ent
            .find_record("SURFACE_CURVE")
            .or_else(|| ent.find_record("SEAM_CURVE"))
            .or_else(|| ent.find_record("INTERSECTION_CURVE"))
        {
            let is_seam = ent.has_record("SEAM_CURVE");
            let c3_id = r.ref_arg(1)?;
            let curve_3d = self.resolve_curve_3d(c3_id, depth + 1)?;
            let mut pcurves = Vec::new();
            if let Some(assoc) = r.list_arg(2) {
                for av in assoc {
                    if let Some(pc_id) = av.as_ref() {
                        if let Some(pc) = self.resolve_pcurve(pc_id) {
                            pcurves.push(pc);
                        }
                    }
                }
            }
            return Some(Curve3D::SurfaceCurve {
                curve_3d: Box::new(curve_3d),
                pcurves,
                is_seam,
            });
        }

        if let Some(r) = ent.find_record("TRIMMED_CURVE") {
            let basis_id = r.ref_arg(1)?;
            let basis = self.resolve_curve_3d(basis_id, depth + 1)?;
            let t0 = self.extract_trim_param(r.list_arg(2), &basis)?;
            let t1 = self.extract_trim_param(r.list_arg(3), &basis)?;
            let sense_agreement = r.bool_arg(4).unwrap_or(true);
            return Some(Curve3D::Trimmed {
                basis: Box::new(basis),
                t0,
                t1,
                sense_agreement,
            });
        }

        if let Some(r) = ent.find_record("OFFSET_CURVE_3D") {
            let basis = self.resolve_curve_3d(r.ref_arg(1)?, depth + 1)?;
            let distance = r.f64_arg(2)?;
            let ref_dir = r
                .ref_arg(4)
                .and_then(|d| self.resolve_direction(d))
                .unwrap_or(Vec3::Z);
            return Some(Curve3D::Offset {
                basis: Box::new(basis),
                distance,
                ref_dir,
            });
        }

        // B_SPLINE_CURVE / B_SPLINE_CURVE_WITH_KNOTS / RATIONAL_B_SPLINE_CURVE (simple or complex)
        if ent.has_record("B_SPLINE_CURVE_WITH_KNOTS")
            || ent.has_record("B_SPLINE_CURVE")
            || ent.has_record("BEZIER_CURVE")
            || ent.has_record("UNIFORM_CURVE")
            || ent.has_record("QUASI_UNIFORM_CURVE")
        {
            return self.resolve_bspline_curve_3d(ent).map(Curve3D::BSpline);
        }

        None
    }

    fn extract_trim_param(&mut self, list: Option<&[StepValue]>, basis: &Curve3D) -> Option<f64> {
        let items = list?;
        // Prefer explicit PARAMETER_VALUE if present
        for item in items {
            if let StepValue::TypedParam(name, inner) = item {
                if name == "PARAMETER_VALUE" {
                    if let Some(v) = inner.as_f64() {
                        let scale = if basis.is_periodic() {
                            self.angle_scale_to_rad
                        } else {
                            1.0
                        };
                        return Some(v * scale);
                    }
                }
            }
        }
        // Fallback: project CARTESIAN_POINT onto basis curve
        for item in items {
            if let Some(pid) = item.as_ref() {
                if let Some(pt) = self.resolve_point(pid) {
                    return Some(basis.project_t(pt));
                }
            }
        }
        None
    }

    fn resolve_bspline_curve_3d(&mut self, ent: &StepEntity) -> Option<BSplineCurve3D> {
        // Simple B_SPLINE_CURVE_WITH_KNOTS:
        // (name, degree, ctrl_pts, curve_form, closed, self_intersect, knot_mults, knots, knot_spec)
        // Complex entity splits B_SPLINE_CURVE(degree, ctrl_pts, curve_form, closed, self_intersect)
        // and B_SPLINE_CURVE_WITH_KNOTS(knot_mults, knots, knot_spec) and RATIONAL_B_SPLINE_CURVE(weights).
        let (degree, ctrl_list, closed, mults_val, knots_val, knot_spec) =
            if let Some(base) = ent.find_record("B_SPLINE_CURVE") {
                // In complex entities, B_SPLINE_CURVE has NO leading `name` (it's on REPRESENTATION_ITEM)
                let (deg_idx, pts_idx, closed_idx) = if base.arg(0).and_then(StepValue::as_i64).is_some()
                {
                    (0, 1, 3)
                } else {
                    (1, 2, 4)
                };
                let deg = base.arg(deg_idx)?.as_i64()?.max(1) as usize;
                let pts = base.list_arg(pts_idx)?;
                let closed = base.bool_arg(closed_idx).unwrap_or(false);
                let kwk = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS");
                let (mv, kv, ks) = if let Some(k) = kwk {
                    (k.list_arg(0), k.list_arg(1), k.arg(2).and_then(StepValue::as_enum))
                } else if ent.has_record("BEZIER_CURVE") {
                    (None, None, Some("PIECEWISE_BEZIER_KNOTS"))
                } else if ent.has_record("UNIFORM_CURVE") {
                    (None, None, Some("UNIFORM_KNOTS"))
                } else {
                    (None, None, Some("QUASI_UNIFORM_KNOTS"))
                };
                (deg, pts, closed, mv, kv, ks)
            } else if let Some(kwk) = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS") {
                let deg = kwk.arg(1)?.as_i64()?.max(1) as usize;
                let pts = kwk.list_arg(2)?;
                let closed = kwk.bool_arg(4).unwrap_or(false);
                (
                    deg,
                    pts,
                    closed,
                    kwk.list_arg(6),
                    kwk.list_arg(7),
                    kwk.arg(8).and_then(StepValue::as_enum),
                )
            } else {
                let rec = ent
                    .find_record("BEZIER_CURVE")
                    .or_else(|| ent.find_record("UNIFORM_CURVE"))
                    .or_else(|| ent.find_record("QUASI_UNIFORM_CURVE"))?;
                let deg = rec.arg(1)?.as_i64()?.max(1) as usize;
                let pts = rec.list_arg(2)?;
                let closed = rec.bool_arg(4).unwrap_or(false);
                let spec = if rec.name == "BEZIER_CURVE" {
                    Some("PIECEWISE_BEZIER_KNOTS")
                } else if rec.name == "UNIFORM_CURVE" {
                    Some("UNIFORM_KNOTS")
                } else {
                    Some("QUASI_UNIFORM_KNOTS")
                };
                (deg, pts, closed, None, None, spec)
            };

        let mut control_points = Vec::with_capacity(ctrl_list.len());
        for v in ctrl_list {
            let pid = v.as_ref()?;
            control_points.push(self.resolve_point(pid)?);
        }

        let mults: Option<Vec<i64>> =
            mults_val.map(|l| l.iter().filter_map(StepValue::as_i64).collect());
        let unique_knots: Option<Vec<f64>> =
            knots_val.map(|l| l.iter().filter_map(StepValue::as_f64).collect());

        let knots = build_knot_vector(
            control_points.len(),
            degree,
            mults.as_deref(),
            unique_knots.as_deref(),
            knot_spec,
        )?;

        let weights = ent.find_record("RATIONAL_B_SPLINE_CURVE").and_then(|r| {
            let list = r.list_arg(0).or_else(|| r.list_arg(1))?;
            let ws: Vec<f64> = list.iter().filter_map(StepValue::as_f64).collect();
            (ws.len() == control_points.len()).then_some(ws)
        });

        BSplineCurve3D::new(degree, control_points, weights, knots, closed)
    }

    fn resolve_pcurve(&self, pcurve_id: u32) -> Option<PCurveRef> {
        let rec = self.doc.get_record(pcurve_id, "PCURVE")?;
        let basis_surface_id = rec.ref_arg(1)?;
        let def_rep_id = rec.ref_arg(2)?;
        let def_rep = self.doc.get_record(def_rep_id, "DEFINITIONAL_REPRESENTATION")?;
        let items = def_rep.list_arg(1)?;
        for item in items {
            if let Some(cid) = item.as_ref() {
                if let Some(c2) = self.resolve_curve_2d(cid) {
                    return Some(PCurveRef {
                        basis_surface_id,
                        curve_2d: c2,
                    });
                }
            }
        }
        None
    }

    fn resolve_curve_2d(&self, id: u32) -> Option<Curve2D> {
        let ent = self.doc.get(id)?;
        if let Some(r) = ent.find_record("LINE") {
            let origin = self.resolve_point_2d(r.ref_arg(1)?)?;
            let dir = self.resolve_vector_2d(r.ref_arg(2)?)?;
            return Some(Curve2D::Line { origin, dir });
        }
        if let Some(r) = ent.find_record("CIRCLE") {
            let (origin, x_axis, y_axis) = self.resolve_frame_2d(r.ref_arg(1)?)?;
            let radius = r.f64_arg(2)?;
            return (radius > 0.0).then_some(Curve2D::Circle {
                origin,
                x_axis,
                y_axis,
                radius,
            });
        }
        if let Some(r) = ent.find_record("ELLIPSE") {
            let (origin, x_axis, y_axis) = self.resolve_frame_2d(r.ref_arg(1)?)?;
            let a = r.f64_arg(2)?;
            let b = r.f64_arg(3)?;
            return (a > 0.0 && b > 0.0).then_some(Curve2D::Ellipse {
                origin,
                x_axis,
                y_axis,
                semi_axis_1: a,
                semi_axis_2: b,
            });
        }
        if let Some(r) = ent.find_record("POLYLINE") {
            let list = r.list_arg(1)?;
            let pts: Vec<Vec2> = list
                .iter()
                .filter_map(|v| v.as_ref().and_then(|pid| self.resolve_point_2d(pid)))
                .collect();
            return (!pts.is_empty()).then_some(Curve2D::Polyline(pts));
        }
        if ent.has_record("B_SPLINE_CURVE_WITH_KNOTS")
            || ent.has_record("B_SPLINE_CURVE")
            || ent.has_record("BEZIER_CURVE")
            || ent.has_record("UNIFORM_CURVE")
            || ent.has_record("QUASI_UNIFORM_CURVE")
        {
            return self.resolve_bspline_curve_2d(ent).map(Curve2D::BSpline);
        }
        None
    }

    fn resolve_bspline_curve_2d(&self, ent: &StepEntity) -> Option<BSplineCurve2D> {
        let (degree, ctrl_list, mults_val, knots_val, knot_spec) =
            if let Some(base) = ent.find_record("B_SPLINE_CURVE") {
                let (deg_idx, pts_idx) = if base.arg(0).and_then(StepValue::as_i64).is_some() {
                    (0, 1)
                } else {
                    (1, 2)
                };
                let deg = base.arg(deg_idx)?.as_i64()?.max(1) as usize;
                let pts = base.list_arg(pts_idx)?;
                let kwk = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS");
                let (mv, kv, ks) = if let Some(k) = kwk {
                    (k.list_arg(0), k.list_arg(1), k.arg(2).and_then(StepValue::as_enum))
                } else {
                    (None, None, Some("QUASI_UNIFORM_KNOTS"))
                };
                (deg, pts, mv, kv, ks)
            } else if let Some(kwk) = ent.find_record("B_SPLINE_CURVE_WITH_KNOTS") {
                let deg = kwk.arg(1)?.as_i64()?.max(1) as usize;
                let pts = kwk.list_arg(2)?;
                (
                    deg,
                    pts,
                    kwk.list_arg(6),
                    kwk.list_arg(7),
                    kwk.arg(8).and_then(StepValue::as_enum),
                )
            } else {
                let rec = ent
                    .find_record("BEZIER_CURVE")
                    .or_else(|| ent.find_record("UNIFORM_CURVE"))
                    .or_else(|| ent.find_record("QUASI_UNIFORM_CURVE"))?;
                let deg = rec.arg(1)?.as_i64()?.max(1) as usize;
                let pts = rec.list_arg(2)?;
                (deg, pts, None, None, Some("QUASI_UNIFORM_KNOTS"))
            };

        let mut control_points = Vec::with_capacity(ctrl_list.len());
        for v in ctrl_list {
            let pid = v.as_ref()?;
            control_points.push(self.resolve_point_2d(pid)?);
        }
        let mults: Option<Vec<i64>> =
            mults_val.map(|l| l.iter().filter_map(StepValue::as_i64).collect());
        let unique_knots: Option<Vec<f64>> =
            knots_val.map(|l| l.iter().filter_map(StepValue::as_f64).collect());
        let knots = build_knot_vector(
            control_points.len(),
            degree,
            mults.as_deref(),
            unique_knots.as_deref(),
            knot_spec,
        )?;
        let weights = ent.find_record("RATIONAL_B_SPLINE_CURVE").and_then(|r| {
            let list = r.list_arg(0).or_else(|| r.list_arg(1))?;
            let ws: Vec<f64> = list.iter().filter_map(StepValue::as_f64).collect();
            (ws.len() == control_points.len()).then_some(ws)
        });
        BSplineCurve2D::new(degree, control_points, weights, knots)
    }

    // ------------------------------------------------------------------------
    // Surfaces (Analytical & NURBS)
    // ------------------------------------------------------------------------

    fn resolve_surface_3d(&mut self, id: u32, depth: usize) -> Option<Surface3D> {
        if depth > self.limits.max_nesting_depth {
            return None;
        }
        if let Some(cached) = self.surface_cache.get(&id) {
            return cached.clone();
        }
        self.surface_cache.insert(id, None);
        let result = self.resolve_surface_3d_uncached(id, depth);
        self.surface_cache.insert(id, result.clone());
        result
    }

    fn resolve_surface_3d_uncached(&mut self, id: u32, depth: usize) -> Option<Surface3D> {
        let ent = self.doc.get(id)?;

        if let Some(r) = ent.find_record("PLANE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            return Some(Surface3D::Plane { frame });
        }

        if let Some(r) = ent.find_record("CYLINDRICAL_SURFACE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let radius = r.f64_arg(2)?;
            if radius <= 0.0 {
                return None;
            }
            return Some(Surface3D::Cylinder { frame, radius });
        }

        if let Some(r) = ent.find_record("CONICAL_SURFACE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let radius = r.f64_arg(2)?;
            let semi_angle = r.f64_arg(3)? * self.angle_scale_to_rad;
            if radius < 0.0 || !semi_angle.is_finite() {
                return None;
            }
            return Some(Surface3D::Cone {
                frame,
                radius,
                semi_angle,
            });
        }

        if let Some(r) = ent.find_record("SPHERICAL_SURFACE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let radius = r.f64_arg(2)?;
            if radius <= 0.0 {
                return None;
            }
            return Some(Surface3D::Sphere { frame, radius });
        }

        if let Some(r) = ent.find_record("TOROIDAL_SURFACE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let major_radius = r.f64_arg(2)?;
            let minor_radius = r.f64_arg(3)?;
            if major_radius <= 0.0 || minor_radius <= 0.0 {
                return None;
            }
            return Some(Surface3D::Torus {
                frame,
                major_radius,
                minor_radius,
            });
        }

        if let Some(r) = ent.find_record("DEGENERATE_TOROIDAL_SURFACE") {
            let frame = self.resolve_frame(r.ref_arg(1)?)?;
            let major_radius = r.f64_arg(2)?;
            let minor_radius = r.f64_arg(3)?;
            if minor_radius <= 0.0 {
                return None;
            }
            return Some(Surface3D::Torus {
                frame,
                major_radius: major_radius.max(0.0),
                minor_radius,
            });
        }

        if let Some(r) = ent.find_record("SURFACE_OF_LINEAR_EXTRUSION") {
            let curve = self.resolve_curve_3d(r.ref_arg(1)?, depth + 1)?;
            let dir = self.resolve_vector_3d(r.ref_arg(2)?)?;
            return Some(Surface3D::LinearExtrusion {
                curve: Box::new(curve),
                dir,
            });
        }

        if let Some(r) = ent.find_record("SURFACE_OF_REVOLUTION") {
            let curve = self.resolve_curve_3d(r.ref_arg(1)?, depth + 1)?;
            let ax_frame = self.resolve_frame(r.ref_arg(2)?)?;
            return Some(Surface3D::new_revolution(
                curve,
                ax_frame.origin,
                ax_frame.z_axis,
            ));
        }

        if let Some(r) = ent.find_record("OFFSET_SURFACE") {
            let basis = self.resolve_surface_3d(r.ref_arg(1)?, depth + 1)?;
            let distance = r.f64_arg(2)?;
            return Some(Surface3D::Offset {
                basis: Box::new(basis),
                distance,
            });
        }

        if ent.has_record("B_SPLINE_SURFACE_WITH_KNOTS")
            || ent.has_record("B_SPLINE_SURFACE")
            || ent.has_record("BEZIER_SURFACE")
            || ent.has_record("UNIFORM_SURFACE")
            || ent.has_record("QUASI_UNIFORM_SURFACE")
        {
            return self.resolve_bspline_surface_3d(ent).map(Surface3D::BSpline);
        }

        None
    }

    fn resolve_bspline_surface_3d(&mut self, ent: &StepEntity) -> Option<BSplineSurface3D> {
        // Simple B_SPLINE_SURFACE_WITH_KNOTS:
        // (name, u_deg, v_deg, ctrl_pts_grid, surf_form, u_closed, v_closed, self_int, u_mults, v_mults, u_knots, v_knots, knot_spec)
        // Complex entity splits B_SPLINE_SURFACE(u_deg, v_deg, ctrl_pts_grid, surf_form, u_closed, v_closed, self_int)
        // and B_SPLINE_SURFACE_WITH_KNOTS(u_mults, v_mults, u_knots, v_knots, knot_spec)
        // and RATIONAL_B_SPLINE_SURFACE(weights_grid).
        let (u_deg, v_deg, grid_val, u_closed, v_closed, um_v, vm_v, uk_v, vk_v, kspec) =
            if let Some(base) = ent.find_record("B_SPLINE_SURFACE") {
                let off = usize::from(base.arg(0).and_then(StepValue::as_i64).is_none());
                let ud = base.arg(off)?.as_i64()?.max(1) as usize;
                let vd = base.arg(off + 1)?.as_i64()?.max(1) as usize;
                let grid = base.list_arg(off + 2)?;
                let uc = base.bool_arg(off + 4).unwrap_or(false);
                let vc = base.bool_arg(off + 5).unwrap_or(false);
                let kwk = ent.find_record("B_SPLINE_SURFACE_WITH_KNOTS");
                let (um, vm, uk, vk, ks) = if let Some(k) = kwk {
                    (
                        k.list_arg(0),
                        k.list_arg(1),
                        k.list_arg(2),
                        k.list_arg(3),
                        k.arg(4).and_then(StepValue::as_enum),
                    )
                } else if ent.has_record("BEZIER_SURFACE") {
                    (None, None, None, None, Some("PIECEWISE_BEZIER_KNOTS"))
                } else if ent.has_record("UNIFORM_SURFACE") {
                    (None, None, None, None, Some("UNIFORM_KNOTS"))
                } else {
                    (None, None, None, None, Some("QUASI_UNIFORM_KNOTS"))
                };
                (ud, vd, grid, uc, vc, um, vm, uk, vk, ks)
            } else if let Some(kwk) = ent.find_record("B_SPLINE_SURFACE_WITH_KNOTS") {
                let ud = kwk.arg(1)?.as_i64()?.max(1) as usize;
                let vd = kwk.arg(2)?.as_i64()?.max(1) as usize;
                let grid = kwk.list_arg(3)?;
                let uc = kwk.bool_arg(5).unwrap_or(false);
                let vc = kwk.bool_arg(6).unwrap_or(false);
                (
                    ud,
                    vd,
                    grid,
                    uc,
                    vc,
                    kwk.list_arg(8),
                    kwk.list_arg(9),
                    kwk.list_arg(10),
                    kwk.list_arg(11),
                    kwk.arg(12).and_then(StepValue::as_enum),
                )
            } else {
                let rec = ent
                    .find_record("BEZIER_SURFACE")
                    .or_else(|| ent.find_record("UNIFORM_SURFACE"))
                    .or_else(|| ent.find_record("QUASI_UNIFORM_SURFACE"))?;
                let ud = rec.arg(1)?.as_i64()?.max(1) as usize;
                let vd = rec.arg(2)?.as_i64()?.max(1) as usize;
                let grid = rec.list_arg(3)?;
                let uc = rec.bool_arg(5).unwrap_or(false);
                let vc = rec.bool_arg(6).unwrap_or(false);
                let spec = if rec.name == "BEZIER_SURFACE" {
                    Some("PIECEWISE_BEZIER_KNOTS")
                } else if rec.name == "UNIFORM_SURFACE" {
                    Some("UNIFORM_KNOTS")
                } else {
                    Some("QUASI_UNIFORM_KNOTS")
                };
                (ud, vd, grid, uc, vc, None, None, None, None, spec)
            };

        let nu_ctrl = grid_val.len();
        if nu_ctrl < 2 {
            return None;
        }
        let nv_ctrl = grid_val[0].as_list()?.len();
        if nv_ctrl < 2 || nu_ctrl.saturating_mul(nv_ctrl) > 250_000 {
            return None;
        }

        let mut control_points = Vec::with_capacity(nu_ctrl * nv_ctrl);
        for row_val in grid_val {
            let row = row_val.as_list()?;
            if row.len() != nv_ctrl {
                return None;
            }
            for pv in row {
                control_points.push(self.resolve_point(pv.as_ref()?)?);
            }
        }

        let u_mults: Option<Vec<i64>> =
            um_v.map(|l| l.iter().filter_map(StepValue::as_i64).collect());
        let v_mults: Option<Vec<i64>> =
            vm_v.map(|l| l.iter().filter_map(StepValue::as_i64).collect());
        let u_uk: Option<Vec<f64>> = uk_v.map(|l| l.iter().filter_map(StepValue::as_f64).collect());
        let v_uk: Option<Vec<f64>> = vk_v.map(|l| l.iter().filter_map(StepValue::as_f64).collect());

        let u_knots = build_knot_vector(
            nu_ctrl,
            u_deg,
            u_mults.as_deref(),
            u_uk.as_deref(),
            kspec,
        )?;
        let v_knots = build_knot_vector(
            nv_ctrl,
            v_deg,
            v_mults.as_deref(),
            v_uk.as_deref(),
            kspec,
        )?;

        let weights = ent.find_record("RATIONAL_B_SPLINE_SURFACE").and_then(|r| {
            let wgrid = r.list_arg(0).or_else(|| r.list_arg(1))?;
            if wgrid.len() != nu_ctrl {
                return None;
            }
            let mut ws = Vec::with_capacity(nu_ctrl * nv_ctrl);
            for row_v in wgrid {
                let row = row_v.as_list()?;
                if row.len() != nv_ctrl {
                    return None;
                }
                for wv in row {
                    ws.push(wv.as_f64()?);
                }
            }
            Some(ws)
        });

        BSplineSurface3D::new(
            u_deg,
            v_deg,
            nu_ctrl,
            nv_ctrl,
            control_points,
            weights,
            u_knots,
            v_knots,
            u_closed,
            v_closed,
        )
    }
}

fn is_length_unit_name(name: &str) -> bool {
    let u = name.trim().to_ascii_uppercase();
    matches!(
        u.as_str(),
        "INCH" | "INCHES" | "IN" | "FOOT" | "FEET" | "FT" | "YARD" | "CM" | "MM" | "M" | "MIL"
    )
}

fn length_unit_by_name(name_upper: &str) -> Option<(f64, String)> {
    match name_upper {
        "INCH" | "INCHES" | "IN" => Some((25.4, "inch".to_owned())),
        "FOOT" | "FEET" | "FT" => Some((304.8, "foot".to_owned())),
        "YARD" | "YD" => Some((914.4, "yard".to_owned())),
        "MIL" | "THOU" => Some((0.0254, "mil".to_owned())),
        "MM" | "MILLIMETRE" | "MILLIMETER" => Some((1.0, "mm".to_owned())),
        "CM" | "CENTIMETRE" | "CENTIMETER" => Some((10.0, "cm".to_owned())),
        "M" | "METRE" | "METER" => Some((1000.0, "m".to_owned())),
        _ => None,
    }
}

/// Fit a best-fit plane frame to a faceted `POLY_LOOP` face using Newell's method.
fn plane_from_bounds(bounds: &[BRepBound]) -> Option<Frame3D> {
    let pts = bounds
        .iter()
        .find_map(|b| b.poly_loop.as_deref())
        .filter(|p| p.len() >= 3)?;
    let mut normal = Vec3::ZERO;
    let mut centroid = Vec3::ZERO;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        centroid = centroid.add(a);
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    let origin = centroid.scale(1.0 / pts.len() as f64);
    let z = normal.normalize()?;
    let x = pts[1].sub(pts[0]).normalize();
    Some(Frame3D::from_axes(origin, Some(z), x))
}
