//! Pure-Rust ISO 10303-21 STEP AP214 (`AUTOMOTIVE_DESIGN`) Writer.
//!
//! Exports both exact analytical B-Rep solids (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus`,
//! `BSpline`, `LinearExtrusion`, `Revolution`, `Offset`) and watertight mesh/boolean B-Rep solids
//! into standards-compliant STEP files readable by both `openbrep` and OpenCASCADE (`OCP`).

use std::fmt::Write as _;

use rustc_hash::FxHashMap;

use crate::cad::BRepSolid;
use crate::error::{OpenBrepError, Result};
use crate::geometry::{Curve3D, Surface3D};
use crate::math::{Frame3D, Vec3};
use crate::nurbs::{BSplineCurve3D, BSplineSurface3D};
use crate::step_model::{BRepBound, BRepEdgeUse, BRepFace, BRepModel};

/// Export a `BRepSolid` to ISO 10303-21 STEP AP214 UTF-8 text.
pub fn export_solid_to_step(solid: &BRepSolid) -> Result<String> {
    let model = solid.to_brep_model();
    export_model_to_step(&model, &solid.name)
}

/// Export a `BRepSolid` to ISO 10303-21 STEP AP214 raw UTF-8 bytes.
pub fn export_solid_to_step_bytes(solid: &BRepSolid) -> Result<Vec<u8>> {
    Ok(export_solid_to_step(solid)?.into_bytes())
}

/// Export a `BRepModel` to ISO 10303-21 STEP AP214 UTF-8 text.
pub fn export_model_to_step(model: &BRepModel, part_name: &str) -> Result<String> {
    if model.faces.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "cannot export STEP: model contains zero B-Rep faces".into(),
        ));
    }
    let mut w = StepWriter::new(part_name);
    w.write_model(model)?;
    Ok(w.finish())
}

/// Export a `BRepModel` to ISO 10303-21 STEP AP214 raw UTF-8 bytes.
pub fn export_model_to_step_bytes(model: &BRepModel, part_name: &str) -> Result<Vec<u8>> {
    Ok(export_model_to_step(model, part_name)?.into_bytes())
}

struct StepWriter {
    part_name: String,
    next_id: u32,
    body: String,
    /// Deduplicated `VERTEX_POINT` id by quantized 3D position (0.0001 mm grid).
    vertex_cache: FxHashMap<[i64; 3], u32>,
    /// Deduplicated `EDGE_CURVE` id by `(shell_id, edge_curve_id)` -> `(entity_id, start_vid, end_vid)`.
    edge_id_cache: FxHashMap<(u32, u32), (u32, u32, u32)>,
    /// Fallback deduplicated `LINE` `EDGE_CURVE` by undirected `(v_min, v_max)` -> `(entity_id, v_start, v_end)`.
    line_edge_cache: FxHashMap<(u32, u32), (u32, u32, u32)>,
}

impl StepWriter {
    fn new(part_name: &str) -> Self {
        let clean = sanitize_step_str(if part_name.trim().is_empty() {
            "OpenBRepPart"
        } else {
            part_name.trim()
        });
        Self {
            part_name: clean,
            next_id: 1,
            body: String::with_capacity(16 * 1024),
            vertex_cache: FxHashMap::default(),
            edge_id_cache: FxHashMap::default(),
            line_edge_cache: FxHashMap::default(),
        }
    }

    fn alloc(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, expr: &str) -> u32 {
        let id = self.alloc();
        let _ = writeln!(self.body, "#{id} = {expr};");
        id
    }

    fn emit_point(&mut self, p: Vec3) -> u32 {
        self.emit(&format!(
            "CARTESIAN_POINT('',({},{},{}))",
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(p.z)
        ))
    }

    fn emit_dir(&mut self, d: Vec3) -> u32 {
        let u = d.normalize_or(Vec3::Z);
        self.emit(&format!(
            "DIRECTION('',({},{},{}))",
            fmt_f64(u.x),
            fmt_f64(u.y),
            fmt_f64(u.z)
        ))
    }

    fn emit_vector(&mut self, v: Vec3) -> u32 {
        let len = v.norm();
        let (dir, mag) = if len > 1e-12 {
            (v.scale(1.0 / len), len)
        } else {
            (Vec3::X, 1.0)
        };
        let did = self.emit_dir(dir);
        self.emit(&format!("VECTOR('',#{did},{})", fmt_f64(mag)))
    }

    fn emit_frame(&mut self, f: &Frame3D) -> u32 {
        let pid = self.emit_point(f.origin);
        let zid = self.emit_dir(f.z_axis);
        let xid = self.emit_dir(f.x_axis);
        self.emit(&format!("AXIS2_PLACEMENT_3D('',#{pid},#{zid},#{xid})"))
    }

    fn emit_axis1(&mut self, origin: Vec3, dir: Vec3) -> u32 {
        let pid = self.emit_point(origin);
        let did = self.emit_dir(dir);
        self.emit(&format!("AXIS1_PLACEMENT('',#{pid},#{did})"))
    }

    fn get_or_emit_vertex(&mut self, p: Vec3) -> u32 {
        let key = quantize_pt(p);
        if let Some(&vid) = self.vertex_cache.get(&key) {
            return vid;
        }
        let pid = self.emit_point(p);
        let vid = self.emit(&format!("VERTEX_POINT('',#{pid})"));
        self.vertex_cache.insert(key, vid);
        vid
    }

    fn emit_curve_3d(&mut self, curve: &Curve3D) -> u32 {
        match curve {
            Curve3D::Line { origin, dir } => {
                let pid = self.emit_point(*origin);
                let vid = self.emit_vector(*dir);
                self.emit(&format!("LINE('',#{pid},#{vid})"))
            }
            Curve3D::Circle { frame, radius } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!("CIRCLE('',#{aid},{})", fmt_f64(*radius)))
            }
            Curve3D::Ellipse {
                frame,
                semi_axis_1,
                semi_axis_2,
            } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!(
                    "ELLIPSE('',#{aid},{},{})",
                    fmt_f64(*semi_axis_1),
                    fmt_f64(*semi_axis_2)
                ))
            }
            Curve3D::Parabola { frame, focal_dist } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!("PARABOLA('',#{aid},{})", fmt_f64(*focal_dist)))
            }
            Curve3D::Hyperbola {
                frame,
                semi_axis,
                semi_imag_axis,
            } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!(
                    "HYPERBOLA('',#{aid},{},{})",
                    fmt_f64(*semi_axis),
                    fmt_f64(*semi_imag_axis)
                ))
            }
            Curve3D::BSpline(b) => self.emit_bspline_curve_3d(b),
            Curve3D::Polyline(pts) => {
                let pids: Vec<String> = pts.iter().map(|&p| format!("#{}", self.emit_point(p))).collect();
                self.emit(&format!("POLYLINE('',({}))", pids.join(",")))
            }
            Curve3D::Trimmed { basis, .. } | Curve3D::SurfaceCurve { curve_3d: basis, .. } => {
                self.emit_curve_3d(basis)
            }
            Curve3D::Offset {
                basis,
                distance,
                ref_dir,
            } => {
                let bid = self.emit_curve_3d(basis);
                let did = self.emit_dir(*ref_dir);
                self.emit(&format!(
                    "OFFSET_CURVE_3D('',#{bid},{},.F.,#{did})",
                    fmt_f64(*distance)
                ))
            }
        }
    }

    fn emit_bspline_curve_3d(&mut self, b: &BSplineCurve3D) -> u32 {
        let pids: Vec<String> = b
            .control_points
            .iter()
            .map(|&p| format!("#{}", self.emit_point(p)))
            .collect();
        let (mults, uknots) = compress_knots(&b.knots);
        let mult_s: Vec<String> = mults.iter().map(usize::to_string).collect();
        let knot_s: Vec<String> = uknots.iter().map(|&k| fmt_f64(k)).collect();
        let closed = if b.closed { ".T." } else { ".F." };

        if let Some(ref weights) = b.weights {
            let ws: Vec<String> = weights.iter().map(|&w| fmt_f64(w)).collect();
            self.emit(&format!(
                "( BOUNDED_CURVE() B_SPLINE_CURVE({},({}),.UNSPECIFIED.,{closed},.F.) \
                 B_SPLINE_CURVE_WITH_KNOTS(({}),({}),.UNSPECIFIED.) CURVE() \
                 GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE(({})) \
                 REPRESENTATION_ITEM('') )",
                b.degree,
                pids.join(","),
                mult_s.join(","),
                knot_s.join(","),
                ws.join(",")
            ))
        } else {
            self.emit(&format!(
                "B_SPLINE_CURVE_WITH_KNOTS('',{},({}),.UNSPECIFIED.,{closed},.F.,({}),({}),.UNSPECIFIED.)",
                b.degree,
                pids.join(","),
                mult_s.join(","),
                knot_s.join(",")
            ))
        }
    }

    fn emit_surface_3d(&mut self, surf: &Surface3D) -> u32 {
        match surf {
            Surface3D::Plane { frame } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!("PLANE('',#{aid})"))
            }
            Surface3D::Cylinder { frame, radius } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!(
                    "CYLINDRICAL_SURFACE('',#{aid},{})",
                    fmt_f64(*radius)
                ))
            }
            Surface3D::Cone {
                frame,
                radius,
                semi_angle,
            } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!(
                    "CONICAL_SURFACE('',#{aid},{},{})",
                    fmt_f64(*radius),
                    fmt_f64(semi_angle.abs())
                ))
            }
            Surface3D::Sphere { frame, radius } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!(
                    "SPHERICAL_SURFACE('',#{aid},{})",
                    fmt_f64(*radius)
                ))
            }
            Surface3D::Torus {
                frame,
                major_radius,
                minor_radius,
            } => {
                let aid = self.emit_frame(frame);
                self.emit(&format!(
                    "TOROIDAL_SURFACE('',#{aid},{},{})",
                    fmt_f64(*major_radius),
                    fmt_f64(*minor_radius)
                ))
            }
            Surface3D::LinearExtrusion { curve, dir } => {
                let cid = self.emit_curve_3d(curve);
                let vid = self.emit_vector(*dir);
                self.emit(&format!("SURFACE_OF_LINEAR_EXTRUSION('',#{cid},#{vid})"))
            }
            Surface3D::Revolution {
                curve,
                axis_origin,
                axis_dir,
                ..
            } => {
                let cid = self.emit_curve_3d(curve);
                let aid = self.emit_axis1(*axis_origin, *axis_dir);
                self.emit(&format!("SURFACE_OF_REVOLUTION('',#{cid},#{aid})"))
            }
            Surface3D::BSpline(b) => self.emit_bspline_surface_3d(b),
            Surface3D::Offset { basis, distance } => {
                let bid = self.emit_surface_3d(basis);
                self.emit(&format!("OFFSET_SURFACE('',#{bid},{},.F.)", fmt_f64(*distance)))
            }
        }
    }

    fn emit_bspline_surface_3d(&mut self, b: &BSplineSurface3D) -> u32 {
        let mut rows: Vec<String> = Vec::with_capacity(b.nu_ctrl);
        for i in 0..b.nu_ctrl {
            let mut row = Vec::with_capacity(b.nv_ctrl);
            for j in 0..b.nv_ctrl {
                let pid = self.emit_point(b.control_points[i * b.nv_ctrl + j]);
                row.push(format!("#{pid}"));
            }
            rows.push(format!("({})", row.join(",")));
        }
        let (umults, uknots) = compress_knots(&b.u_knots);
        let (vmults, vknots) = compress_knots(&b.v_knots);
        let um_s: Vec<String> = umults.iter().map(usize::to_string).collect();
        let vm_s: Vec<String> = vmults.iter().map(usize::to_string).collect();
        let uk_s: Vec<String> = uknots.iter().map(|&k| fmt_f64(k)).collect();
        let vk_s: Vec<String> = vknots.iter().map(|&k| fmt_f64(k)).collect();
        let uc = if b.u_closed { ".T." } else { ".F." };
        let vc = if b.v_closed { ".T." } else { ".F." };

        if let Some(ref weights) = b.weights {
            let mut wrows: Vec<String> = Vec::with_capacity(b.nu_ctrl);
            for i in 0..b.nu_ctrl {
                let mut row = Vec::with_capacity(b.nv_ctrl);
                for j in 0..b.nv_ctrl {
                    row.push(fmt_f64(weights[i * b.nv_ctrl + j]));
                }
                wrows.push(format!("({})", row.join(",")));
            }
            self.emit(&format!(
                "( BOUNDED_SURFACE() B_SPLINE_SURFACE({},{},({}),.UNSPECIFIED.,{uc},{vc},.F.) \
                 B_SPLINE_SURFACE_WITH_KNOTS(({}),({}),({}),({}),.UNSPECIFIED.) \
                 GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE(({})) \
                 REPRESENTATION_ITEM('') SURFACE() )",
                b.u_degree,
                b.v_degree,
                rows.join(","),
                um_s.join(","),
                vm_s.join(","),
                uk_s.join(","),
                vk_s.join(","),
                wrows.join(",")
            ))
        } else {
            self.emit(&format!(
                "B_SPLINE_SURFACE_WITH_KNOTS('',{},{},({}),.UNSPECIFIED.,{uc},{vc},.F.,({}),({}),({}),({}),.UNSPECIFIED.)",
                b.u_degree,
                b.v_degree,
                rows.join(","),
                um_s.join(","),
                vm_s.join(","),
                uk_s.join(","),
                vk_s.join(",")
            ))
        }
    }

    fn emit_edge_use(&mut self, shell_id: u32, eu: &BRepEdgeUse) -> u32 {
        let v_start = self.get_or_emit_vertex(eu.start_point);
        let v_end = self.get_or_emit_vertex(eu.end_point);

        // Reuse existing EDGE_CURVE when same (shell_id, edge_curve_id) was already emitted
        if eu.edge_curve_id != 0 {
            if let Some(&(ec_id, cached_s, cached_e)) =
                self.edge_id_cache.get(&(shell_id, eu.edge_curve_id))
            {
                let flipped = cached_s != v_start && cached_s == v_end && cached_e == v_start;
                let ori = if flipped { !eu.orientation } else { eu.orientation };
                let ori_s = if ori { ".T." } else { ".F." };
                return self.emit(&format!("ORIENTED_EDGE('',*,*,#{ec_id},{ori_s})"));
            }
            let cid = self.emit_curve_3d(&eu.curve);
            let ss = if eu.curve_same_sense { ".T." } else { ".F." };
            let ec_id = self.emit(&format!("EDGE_CURVE('',#{v_start},#{v_end},#{cid},{ss})"));
            self.edge_id_cache
                .insert((shell_id, eu.edge_curve_id), (ec_id, v_start, v_end));
            let ori_s = if eu.orientation { ".T." } else { ".F." };
            return self.emit(&format!("ORIENTED_EDGE('',*,*,#{ec_id},{ori_s})"));
        }

        // Deduplicate synthetic straight-line edges by undirected vertex pair
        if matches!(eu.curve, Curve3D::Line { .. }) && v_start != v_end {
            let key = if v_start < v_end {
                (v_start, v_end)
            } else {
                (v_end, v_start)
            };
            if let Some(&(ec_id, cs, _ce)) = self.line_edge_cache.get(&key) {
                let flipped = cs != v_start;
                let ori = if flipped { !eu.orientation } else { eu.orientation };
                let ori_s = if ori { ".T." } else { ".F." };
                return self.emit(&format!("ORIENTED_EDGE('',*,*,#{ec_id},{ori_s})"));
            }
            let cid = self.emit_curve_3d(&eu.curve);
            let ec_id = self.emit(&format!("EDGE_CURVE('',#{v_start},#{v_end},#{cid},.T.)"));
            self.line_edge_cache.insert(key, (ec_id, v_start, v_end));
            let ori_s = if eu.orientation { ".T." } else { ".F." };
            return self.emit(&format!("ORIENTED_EDGE('',*,*,#{ec_id},{ori_s})"));
        }

        let cid = self.emit_curve_3d(&eu.curve);
        let ss = if eu.curve_same_sense { ".T." } else { ".F." };
        let ec_id = self.emit(&format!("EDGE_CURVE('',#{v_start},#{v_end},#{cid},{ss})"));
        let ori_s = if eu.orientation { ".T." } else { ".F." };
        self.emit(&format!("ORIENTED_EDGE('',*,*,#{ec_id},{ori_s})"))
    }

    fn emit_bound(&mut self, shell_id: u32, bound: &BRepBound) -> Option<u32> {
        let mut oe_ids: Vec<String> = Vec::new();
        if let Some(ref poly) = bound.poly_loop {
            let n = poly.len();
            if n < 3 {
                return None;
            }
            for i in 0..n {
                let a = poly[i];
                let b = poly[(i + 1) % n];
                if a.dist(b) < 1e-7 {
                    continue;
                }
                let eu = BRepEdgeUse {
                    edge_curve_id: 0,
                    start_point: a,
                    end_point: b,
                    curve: Curve3D::Line {
                        origin: a,
                        dir: b.sub(a),
                    },
                    curve_same_sense: true,
                    orientation: true,
                };
                let oe = self.emit_edge_use(shell_id, &eu);
                oe_ids.push(format!("#{oe}"));
            }
        } else {
            for eu in &bound.edges {
                let oe = self.emit_edge_use(shell_id, eu);
                oe_ids.push(format!("#{oe}"));
            }
        }
        if oe_ids.is_empty() {
            return None;
        }
        let loop_id = self.emit(&format!("EDGE_LOOP('',({}))", oe_ids.join(",")));
        let kind = if bound.is_outer {
            "FACE_OUTER_BOUND"
        } else {
            "FACE_BOUND"
        };
        // Note: BRepBound edges in `BRepModel` already incorporate `bound.orientation`, so we emit `.T.`
        Some(self.emit(&format!("{kind}('',#{loop_id},.T.)")))
    }

    fn emit_face(&mut self, face: &BRepFace) -> u32 {
        let surf_id = self.emit_surface_3d(&face.surface);
        let mut bound_ids: Vec<String> = Vec::with_capacity(face.bounds.len());
        for b in &face.bounds {
            if let Some(bid) = self.emit_bound(face.shell_id, b) {
                bound_ids.push(format!("#{bid}"));
            }
        }
        let ss = if face.same_sense { ".T." } else { ".F." };
        self.emit(&format!(
            "ADVANCED_FACE('',({}),#{surf_id},{ss})",
            bound_ids.join(",")
        ))
    }

    fn write_model(&mut self, model: &BRepModel) -> Result<()> {
        // 1. Standard AP214 product & unit context entities
        let app_ctx = self.emit("APPLICATION_CONTEXT('automotive design')");
        self.emit(&format!(
            "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
        ));
        let prod_ctx = self.emit(&format!(
            "PRODUCT_CONTEXT('',#{},'mechanical')",
            app_ctx
        ));
        let prod = self.emit(&format!(
            "PRODUCT('{}','{}','',(#{prod_ctx}))",
            self.part_name.clone(),
            self.part_name.clone()
        ));
        let pdf = self.emit(&format!("PRODUCT_DEFINITION_FORMATION('','',#{prod})"));
        let pdc = self.emit(&format!(
            "PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"
        ));
        let pd = self.emit(&format!(
            "PRODUCT_DEFINITION('design','',#{pdf},#{pdc})"
        ));
        let pds = self.emit(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

        let len_unit = self.emit("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )");
        let ang_unit =
            self.emit("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )");
        let solid_ang_unit =
            self.emit("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )");
        let unc = self.emit(&format!(
            "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{len_unit},'distance_accuracy_value','confusion accuracy')"
        ));
        let rep_ctx = self.emit(&format!(
            "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) \
             GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{solid_ang_unit})) \
             REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY') )"
        ));
        let root_frame = self.emit_frame(&Frame3D::default());

        // 2. Group faces by shell_id while preserving deterministic order
        let mut shell_order: Vec<u32> = Vec::new();
        let mut shell_faces: FxHashMap<u32, Vec<&BRepFace>> = FxHashMap::default();
        for f in &model.faces {
            if !shell_faces.contains_key(&f.shell_id) {
                shell_order.push(f.shell_id);
            }
            shell_faces.entry(f.shell_id).or_default().push(f);
        }

        let mut shape_items: Vec<String> = vec![format!("#{root_frame}")];
        let mut open_shells: Vec<String> = Vec::new();

        for sid in shell_order {
            let Some(flist) = shell_faces.get(&sid) else {
                continue;
            };
            if flist.is_empty() {
                continue;
            }
            let is_closed = flist.iter().any(|f| f.is_closed_shell);
            let mut face_ids: Vec<String> = Vec::with_capacity(flist.len());
            for f in flist {
                let fid = self.emit_face(f);
                face_ids.push(format!("#{fid}"));
            }
            if is_closed {
                let cs_id = self.emit(&format!("CLOSED_SHELL('',({}))", face_ids.join(",")));
                let msb_id = self.emit(&format!(
                    "MANIFOLD_SOLID_BREP('{}',#{cs_id})",
                    self.part_name.clone()
                ));
                shape_items.push(format!("#{msb_id}"));
            } else {
                let os_id = self.emit(&format!("OPEN_SHELL('',({}))", face_ids.join(",")));
                open_shells.push(format!("#{os_id}"));
            }
        }

        if !open_shells.is_empty() {
            let sbsm_id = self.emit(&format!(
                "SHELL_BASED_SURFACE_MODEL('{}',({}))",
                self.part_name.clone(),
                open_shells.join(",")
            ));
            shape_items.push(format!("#{sbsm_id}"));
        }

        let rep_id = self.emit(&format!(
            "ADVANCED_BREP_SHAPE_REPRESENTATION('{}',({}),#{rep_ctx})",
            self.part_name.clone(),
            shape_items.join(",")
        ));
        self.emit(&format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep_id})"));
        Ok(())
    }

    fn finish(self) -> String {
        let mut out = String::with_capacity(self.body.len() + 512);
        let _ = writeln!(out, "ISO-10303-21;");
        let _ = writeln!(out, "HEADER;");
        let _ = writeln!(
            out,
            "FILE_DESCRIPTION(('OpenCAM openbrep AP214 B-Rep solid'),'2;1');"
        );
        let _ = writeln!(
            out,
            "FILE_NAME('{}.step','2026-01-01T00:00:00',('OpenCAM'),('OpenCAM'),'openbrep','openbrep','');",
            self.part_name
        );
        let _ = writeln!(
            out,
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));"
        );
        let _ = writeln!(out, "ENDSEC;");
        let _ = writeln!(out, "DATA;");
        out.push_str(&self.body);
        let _ = writeln!(out, "ENDSEC;");
        let _ = writeln!(out, "END-ISO-10303-21;");
        out
    }
}

fn quantize_pt(p: Vec3) -> [i64; 3] {
    [
        (p.x * 10_000.0).round() as i64,
        (p.y * 10_000.0).round() as i64,
        (p.z * 10_000.0).round() as i64,
    ]
}

fn compress_knots(knots: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let mut mults: Vec<usize> = Vec::new();
    let mut uniq: Vec<f64> = Vec::new();
    for &k in knots {
        if let Some(&last) = uniq.last() {
            if (k - last).abs() < 1e-10 {
                if let Some(m) = mults.last_mut() {
                    *m += 1;
                }
                continue;
            }
        }
        uniq.push(k);
        mults.push(1);
    }
    (mults, uniq)
}

fn fmt_f64(v: f64) -> String {
    let clean = if !v.is_finite() || v.abs() < 1e-13 {
        0.0
    } else {
        v
    };
    let s = format!("{clean:.9}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_owned()
    }
}

fn sanitize_step_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("''");
        } else if ch.is_ascii_graphic() || ch == ' ' {
            out.push(ch);
        }
    }
    if out.is_empty() {
        "Part".to_owned()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cad::{
        extrude, make_box, make_cone, make_cylinder, make_sphere, make_torus, revolve_polyline,
        Contour2D, Sketch2D,
    };
    use crate::step_model::BRepModel;
    use crate::tessellate::{tessellate_model, TessellationOptions};

    #[test]
    fn test_step_writer_roundtrip_all_primitives_extrude_and_revolve() {
        let f = Frame3D::default();
        let mut sk = Sketch2D::on_xy(0.0, Contour2D::rectangle(0.0, 0.0, 80.0, 50.0, 6.0, 0.0).unwrap());
        sk.add_hole(Contour2D::circle(0.0, 0.0, 10.0).unwrap());

        let solids = vec![
            make_box(40.0, 30.0, 20.0, f).unwrap(),
            make_cylinder(12.0, 35.0, f).unwrap(),
            make_cone(15.0, 6.0, 25.0, f).unwrap(),
            make_sphere(14.0, f).unwrap(),
            make_torus(22.0, 5.0, f).unwrap(),
            extrude(&sk, 18.0, 1.0, false).unwrap(),
            revolve_polyline(
                &[[0.0, 0.0], [18.0, 0.0], [18.0, 20.0], [10.0, 20.0], [10.0, 45.0], [0.0, 45.0]],
                360.0,
                f,
            )
            .unwrap(),
        ];

        for s in solids {
            let exp_vol = s.volume();
            let step_text = export_solid_to_step(&s).unwrap();
            assert!(step_text.starts_with("ISO-10303-21;"));
            assert!(step_text.trim_end().ends_with("END-ISO-10303-21;"));
            let parsed = BRepModel::from_step_bytes(step_text.as_bytes()).unwrap();
            let tess = tessellate_model(
                &parsed,
                TessellationOptions {
                    deflection_mm: 0.05,
                    extract_edges: true,
                    ..TessellationOptions::default()
                },
            );
            let rel = (tess.volume_mm3 - exp_vol).abs() / exp_vol.max(1e-6);
            assert!(
                rel < 0.025,
                "{}: roundtrip vol={} vs expected={} (rel={rel:.4})",
                s.name,
                tess.volume_mm3,
                exp_vol
            );
        }
    }
}
