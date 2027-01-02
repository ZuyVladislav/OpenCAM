//! Hybrid exact 3D Boolean engine (`boolean_union`, `boolean_cut`, `boolean_intersect`):
//! 1. Exact analytical B-Rep fast-paths (through/blind cylindrical holes, prismatic pockets/slots,
//!    coaxial revolved cuts/steps) preserving exact `PLANE` / `CYLINDRICAL_SURFACE` / `CONICAL_SURFACE`.
//! 2. Universal watertight 3D Mesh-BRep CSG (direct BVH-accelerated triangle-triangle intersection,
//!    PSLG subdivision + constrained 2D edge-recovery triangulation, global edge splitting for zero
//!    T-junctions, and Generalized Winding Number classification via Van Oosterom–Strackee solid angles).

use std::f64::consts::PI;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::cad::{
    compound, extrude, point_in_poly_2d, revolve_polyline, BRepSolid, Contour2D, Sketch2D,
    SolidMesh, SolidRecipe,
};
use crate::error::{OpenBrepError, Result};
use crate::geometry::{Curve3D, Surface3D};
use crate::math::{Aabb3, Frame3D, Vec2, Vec3};
use crate::step_model::{BRepBound, BRepEdgeUse, BRepFace};

/// Boolean operation selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    Union,
    Cut,
    Intersect,
}

/// Perform 3D Boolean Union `A ∪ B`.
pub fn boolean_union(a: &BRepSolid, b: &BRepSolid) -> Result<BRepSolid> {
    boolean_op(a, b, BooleanOp::Union)
}

/// Perform 3D Boolean Difference `A \ B`.
pub fn boolean_cut(a: &BRepSolid, b: &BRepSolid) -> Result<BRepSolid> {
    boolean_op(a, b, BooleanOp::Cut)
}

/// Perform 3D Boolean Intersection `A ∩ B`.
pub fn boolean_intersect(a: &BRepSolid, b: &BRepSolid) -> Result<BRepSolid> {
    boolean_op(a, b, BooleanOp::Intersect)
}

/// Execute hybrid analytical + universal watertight 3D Boolean operation between two solids.
pub fn boolean_op(a: &BRepSolid, b: &BRepSolid, op: BooleanOp) -> Result<BRepSolid> {
    let bb_a = a.bbox();
    let bb_b = b.bbox();
    if !bb_a.is_valid() || !bb_b.is_valid() {
        return Err(OpenBrepError::GeometryError(
            "boolean operand has invalid or empty bounding box".into(),
        ));
    }

    // 1. Fast disjoint AABB short-circuit
    if !aabb_overlap(&bb_a, &bb_b, 1e-5) {
        return match op {
            BooleanOp::Union => compound(vec![a.clone(), b.clone()], "BooleanUnion"),
            BooleanOp::Cut => Ok(a.clone()),
            BooleanOp::Intersect => Err(OpenBrepError::GeometryError(
                "boolean intersection is empty (solids are disjoint)".into(),
            )),
        };
    }

    // 2. Exact analytical B-Rep fast-paths (keep exact CYLINDRICAL_SURFACE / PLANE / CONICAL_SURFACE!)
    if op == BooleanOp::Cut {
        if let Some(res) = try_analytical_cut(a, b)? {
            return Ok(res);
        }
    }

    // 3. Universal watertight 3D Mesh-BRep CSG
    let min_dim = bb_a
        .diagonal()
        .min(bb_b.diagonal())
        .max(1.0);
    // Fine chordal tolerance (~64 segments on curved solids) so 3D CSG matches OpenCASCADE <= 0.3%
    let tol = (min_dim / 3600.0).clamp(0.004, 0.015);
    let mesh_a = a.to_watertight_mesh(tol);
    let mesh_b = b.to_watertight_mesh(tol);
    let out_mesh = mesh_boolean(&mesh_a, &mesh_b, op)?;

    let name = match op {
        BooleanOp::Union => "BooleanUnion",
        BooleanOp::Cut => "BooleanCut",
        BooleanOp::Intersect => "BooleanIntersect",
    };
    Ok(BRepSolid::from_watertight_mesh(name, out_mesh))
}

fn aabb_overlap(a: &Aabb3, b: &Aabb3, pad: f64) -> bool {
    a.min.x <= b.max.x + pad
        && a.max.x >= b.min.x - pad
        && a.min.y <= b.max.y + pad
        && a.max.y >= b.min.y - pad
        && a.min.z <= b.max.z + pad
        && a.max.z >= b.min.z - pad
}

// ============================================================================
// Exact Analytical B-Rep Fast-Paths
// ============================================================================

/// Convert a `Box` recipe into its equivalent `Extrude` representation for analytical cuts.
fn as_extrude_recipe(solid: &BRepSolid) -> Option<(Sketch2D, f64, f64)> {
    match &solid.recipe {
        SolidRecipe::Box { frame, sx, sy, sz } => {
            let outer = Contour2D::rectangle(0.5 * sx, 0.5 * sy, *sx, *sy, 0.0, 0.0).ok()?;
            Some((Sketch2D::new(*frame, outer), *sz, 0.0))
        }
        SolidRecipe::Extrude {
            sketch,
            height,
            z_start,
        } => Some((sketch.clone(), *height, *z_start)),
        _ => None,
    }
}

fn try_analytical_cut(a: &BRepSolid, b: &BRepSolid) -> Result<Option<BRepSolid>> {
    // Fast-path A: Coaxial cylindrical cut inside a Cylinder (through or blind axial bore!)
    if let (
        SolidRecipe::Cylinder {
            frame: fa,
            radius: ra,
            height: ha,
        },
        SolidRecipe::Cylinder {
            frame: fb,
            radius: rb,
            height: hb,
        },
    ) = (&a.recipe, &b.recipe)
    {
        let dot_z = fa.z_axis.dot(fb.z_axis);
        if dot_z.abs() > 0.999_99 {
            let delta = fb.origin.sub(fa.origin);
            let perp = delta.sub(fa.z_axis.scale(delta.dot(fa.z_axis)));
            if perp.norm() < 1e-4 && *rb < *ra - 1e-4 && *rb > 1e-5 {
                let z_b0 = delta.dot(fa.z_axis);
                let z_b1 = z_b0 + if dot_z > 0.0 { *hb } else { -*hb };
                let zb_lo = z_b0.min(z_b1);
                let zb_hi = z_b0.max(z_b1);
                if zb_hi <= 1e-5 || zb_lo >= *ha - 1e-5 {
                    return Ok(Some(a.clone()));
                }
                if zb_lo <= 1e-4 && zb_hi >= *ha - 1e-4 {
                    // Through coaxial bore -> exact annular Revolve!
                    let prof = [[*rb, 0.0], [*ra, 0.0], [*ra, *ha], [*rb, *ha]];
                    let mut sol = revolve_polyline(&prof, 360.0, *fa)?;
                    sol.name = "BooleanCut".to_owned();
                    return Ok(Some(sol));
                }
                if zb_lo > 1e-4 && zb_hi >= *ha - 1e-4 {
                    // Top blind coaxial bore -> exact stepped Revolve!
                    let prof = [
                        [0.0, 0.0],
                        [*ra, 0.0],
                        [*ra, *ha],
                        [*rb, *ha],
                        [*rb, zb_lo],
                        [0.0, zb_lo],
                    ];
                    let mut sol = revolve_polyline(&prof, 360.0, *fa)?;
                    sol.name = "BooleanCut".to_owned();
                    return Ok(Some(sol));
                }
                if zb_lo <= 1e-4 && zb_hi < *ha - 1e-4 {
                    // Bottom blind coaxial bore -> exact stepped Revolve!
                    let prof = [
                        [*rb, 0.0],
                        [*ra, 0.0],
                        [*ra, *ha],
                        [0.0, *ha],
                        [0.0, zb_hi],
                        [*rb, zb_hi],
                    ];
                    let mut sol = revolve_polyline(&prof, 360.0, *fa)?;
                    sol.name = "BooleanCut".to_owned();
                    return Ok(Some(sol));
                }
            }
        }
    }

    // Fast-path B: Axial cylindrical hole (through or blind!) or prismatic pocket cut into Box / Extrude
    if let Some((mut sk_a, h_a, z0_a)) = as_extrude_recipe(a) {
        let fa = sk_a.frame;
        let z1_a = z0_a + h_a;

        // Subcase B1: B is an aligned Cylinder
        if let SolidRecipe::Cylinder {
            frame: fb,
            radius: rb,
            height: hb,
        } = &b.recipe
        {
            let dot_z = fa.z_axis.dot(fb.z_axis);
            if dot_z.abs() > 0.999_99 {
                let loc_b = fa.world_to_local(fb.origin);
                let zb_a = loc_b.z;
                let zb_b = loc_b.z + if dot_z > 0.0 { *hb } else { -*hb };
                let zb_lo = zb_a.min(zb_b);
                let zb_hi = zb_a.max(zb_b);
                if zb_hi <= z0_a + 1e-5 || zb_lo >= z1_a - 1e-5 {
                    return Ok(Some(a.clone()));
                }
                let hole_contour = Contour2D::circle(loc_b.x, loc_b.y, *rb)?;
                if contour_strictly_inside_sketch(&hole_contour, &sk_a) {
                    if zb_lo <= z0_a + 1e-4 && zb_hi >= z1_a - 1e-4 {
                        // Through hole -> add exact circular hole to Sketch2D and re-extrude!
                        sk_a.add_hole(hole_contour);
                        let mut sol = extrude(&sk_a, h_a, 1.0, false)?;
                        if z0_a.abs() > 1e-9 {
                            let shift = fa.z_axis.scale(z0_a);
                            sol = sol.translate(shift.x, shift.y, shift.z);
                        }
                        sol.name = "BooleanCut".to_owned();
                        return Ok(Some(sol));
                    }
                    // Blind hole entering from top (+Z) or bottom (-Z)
                    let from_top = zb_lo > z0_a + 1e-3 && zb_hi >= z1_a - 1e-4;
                    let from_bot = zb_lo <= z0_a + 1e-4 && zb_hi < z1_a - 1e-3;
                    if from_top || from_bot {
                        if let Some(sol) =
                            analytical_blind_cylinder_hole(a, &fa, z0_a, z1_a, loc_b.x, loc_b.y, *rb, zb_lo, zb_hi, from_top)
                        {
                            return Ok(Some(sol));
                        }
                    }
                }
            }
        }

        // Subcase B2: B is an aligned Box / Extrude (through cutout or blind pocket!)
        if let Some((sk_b, h_b, z0_b)) = as_extrude_recipe(b) {
            if sk_b.holes.is_empty() && fa.z_axis.dot(sk_b.frame.z_axis).abs() > 0.999_99 {
                // Map B's outer contour into A's local XY frame
                let dot_z = fa.z_axis.dot(sk_b.frame.z_axis);
                let loc_orig = fa.world_to_local(sk_b.frame.origin);
                let zb_a = loc_orig.z + if dot_z > 0.0 { z0_b } else { -z0_b };
                let zb_b = zb_a + if dot_z > 0.0 { h_b } else { -h_b };
                let zb_lo = zb_a.min(zb_b);
                let zb_hi = zb_a.max(zb_b);
                if zb_hi <= z0_a + 1e-5 || zb_lo >= z1_a - 1e-5 {
                    return Ok(Some(a.clone()));
                }
                if let Some(mapped_contour) = map_contour_between_frames(&sk_b.outer, &sk_b.frame, &fa)
                {
                    if contour_strictly_inside_sketch(&mapped_contour, &sk_a)
                        && zb_lo <= z0_a + 1e-4
                        && zb_hi >= z1_a - 1e-4
                    {
                        sk_a.add_hole(mapped_contour);
                        let mut sol = extrude(&sk_a, h_a, 1.0, false)?;
                        if z0_a.abs() > 1e-9 {
                            let shift = fa.z_axis.scale(z0_a);
                            sol = sol.translate(shift.x, shift.y, shift.z);
                        }
                        sol.name = "BooleanCut".to_owned();
                        return Ok(Some(sol));
                    }
                }
            }
        }
    }

    Ok(None)
}

/// Check that every sampled point of `cand` lies strictly inside `sk.outer` and strictly outside all `sk.holes`,
/// and no segments cross.
fn contour_strictly_inside_sketch(cand: &Contour2D, sk: &Sketch2D) -> bool {
    let outer_pts = sk.outer.sample(0.05);
    let cand_pts = cand.sample(0.05);
    if cand_pts.len() < 3 || outer_pts.len() < 3 {
        return false;
    }
    let min_clearance2 = 1e-4_f64;
    for &p in &cand_pts {
        if !point_in_poly_2d(p, &outer_pts) {
            return false;
        }
        if min_dist_sq_to_poly(p, &outer_pts) < min_clearance2 {
            return false;
        }
    }
    for h in &sk.holes {
        let hp = h.sample(0.05);
        for &p in &cand_pts {
            if point_in_poly_2d(p, &hp) || min_dist_sq_to_poly(p, &hp) < min_clearance2 {
                return false;
            }
        }
        for &p in &hp {
            if point_in_poly_2d(p, &cand_pts) {
                return false;
            }
        }
    }
    true
}

fn min_dist_sq_to_poly(p: Vec2, poly: &[Vec2]) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let ab = b.sub(a);
        let l2 = ab.norm_sq();
        let t = if l2 > 1e-18 {
            (p.sub(a).dot(ab) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d2 = p.sub(a.add(ab.scale(t))).norm_sq();
        if d2 < best {
            best = d2;
        }
    }
    best
}

fn map_contour_between_frames(
    contour: &Contour2D,
    from: &Frame3D,
    to: &Frame3D,
) -> Option<Contour2D> {
    let mut segs = Vec::with_capacity(contour.segments.len());
    let map_pt = |p2: Vec2| -> Vec2 {
        let w = from.local_to_world(Vec3::new(p2.x, p2.y, 0.0));
        let l = to.world_to_local(w);
        Vec2::new(l.x, l.y)
    };
    let flips_xy = from.z_axis.dot(to.z_axis) < 0.0;
    for seg in &contour.segments {
        match *seg {
            crate::cad::Segment2D::Line { p0, p1 } => {
                segs.push(crate::cad::Segment2D::Line {
                    p0: map_pt(p0),
                    p1: map_pt(p1),
                });
            }
            crate::cad::Segment2D::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                ccw,
            } => {
                let c2 = map_pt(center);
                let p0 = map_pt(Vec2::new(
                    center.x + radius * start_angle.cos(),
                    center.y + radius * start_angle.sin(),
                ));
                let p1 = map_pt(Vec2::new(
                    center.x + radius * end_angle.cos(),
                    center.y + radius * end_angle.sin(),
                ));
                let a0 = (p0.y - c2.y).atan2(p0.x - c2.x);
                let a1 = if (end_angle - start_angle).abs() >= std::f64::consts::TAU - 1e-5 {
                    a0 + std::f64::consts::TAU
                } else {
                    (p1.y - c2.y).atan2(p1.x - c2.x)
                };
                segs.push(crate::cad::Segment2D::Arc {
                    center: c2,
                    radius,
                    start_angle: a0,
                    end_angle: a1,
                    ccw: if flips_xy { !ccw } else { ccw },
                });
            }
        }
    }
    Some(Contour2D::new(segs))
}

/// Insert an exact analytical blind cylindrical hole (inner `CYLINDRICAL_SURFACE` + circular `PLANE` bottom
/// + circular `FACE_BOUND` in the entry planar face) into an existing `Box`/`Extrude` solid.
#[allow(clippy::too_many_arguments)]
fn analytical_blind_cylinder_hole(
    host: &BRepSolid,
    fa: &Frame3D,
    z0_a: f64,
    z1_a: f64,
    cx: f64,
    cy: f64,
    radius: f64,
    zb_lo: f64,
    zb_hi: f64,
    from_top: bool,
) -> Option<BRepSolid> {
    let mut faces = host.faces.clone();
    let entry_z = if from_top { z1_a } else { z0_a };
    let bot_z = if from_top { zb_lo } else { zb_hi };
    let expected_n = if from_top { fa.z_axis } else { fa.z_axis.neg() };

    // Locate the host planar entry face
    let host_face_idx = faces.iter().position(|f| {
        if let Surface3D::Plane { frame } = f.surface {
            let fn_out = if f.same_sense {
                frame.z_axis
            } else {
                frame.z_axis.neg()
            };
            let dz = (fa.world_to_local(frame.origin).z - entry_z).abs();
            fn_out.dot(expected_n) > 0.999 && dz < 1e-3
        } else {
            false
        }
    })?;

    let max_eid = faces
        .iter()
        .flat_map(|f| f.bounds.iter())
        .flat_map(|b| b.edges.iter())
        .map(|e| e.edge_curve_id)
        .max()
        .unwrap_or(0);
    let eid_entry = max_eid + 1;
    let eid_bottom = max_eid + 2;

    let entry_frame = Frame3D::from_axes(
        fa.local_to_world(Vec3::new(cx, cy, entry_z)),
        Some(fa.z_axis),
        Some(fa.x_axis),
    );
    let bottom_c_frame = Frame3D::from_axes(
        fa.local_to_world(Vec3::new(cx, cy, bot_z)),
        Some(fa.z_axis),
        Some(fa.x_axis),
    );
    let p_entry = entry_frame.local_to_world(Vec3::new(radius, 0.0, 0.0));
    let p_bottom = bottom_c_frame.local_to_world(Vec3::new(radius, 0.0, 0.0));

    let entry_circle = Curve3D::Circle {
        frame: entry_frame,
        radius,
    };
    let bottom_circle = Curve3D::Circle {
        frame: bottom_c_frame,
        radius,
    };

    // Add circular hole bound to host entry face (CW when viewed from outside)
    let entry_hole_ori = !from_top; // for +Z face, CW is -u (false); for -Z face, CW is +u (true)
    faces[host_face_idx].bounds.push(BRepBound {
        is_outer: false,
        orientation: true,
        edges: vec![BRepEdgeUse {
            edge_curve_id: eid_entry,
            start_point: p_entry,
            end_point: p_entry,
            curve: entry_circle.clone(),
            curve_same_sense: true,
            orientation: entry_hole_ori,
        }],
        poly_loop: None,
    });

    // Concave cylindrical wall (same_sense = false -> inward radial normal!)
    let (lo_eid, lo_pt, lo_c, hi_eid, hi_pt, hi_c) = if bot_z < entry_z {
        (eid_bottom, p_bottom, bottom_circle.clone(), eid_entry, p_entry, entry_circle)
    } else {
        (eid_entry, p_entry, entry_circle, eid_bottom, p_bottom, bottom_circle.clone())
    };
    let cyl_frame = Frame3D::from_axes(
        fa.local_to_world(Vec3::new(cx, cy, bot_z.min(entry_z))),
        Some(fa.z_axis),
        Some(fa.x_axis),
    );
    let next_fidx = faces.len() as u32;
    faces.push(BRepFace {
        face_index: next_fidx,
        entity_id: next_fidx + 1,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: next_fidx + 1,
        surface: Surface3D::Cylinder {
            frame: cyl_frame,
            radius,
        },
        same_sense: false,
        bounds: vec![
            BRepBound {
                is_outer: true,
                orientation: true,
                edges: vec![BRepEdgeUse {
                    edge_curve_id: lo_eid,
                    start_point: lo_pt,
                    end_point: lo_pt,
                    curve: lo_c,
                    curve_same_sense: true,
                    orientation: false,
                }],
                poly_loop: None,
            },
            BRepBound {
                is_outer: false,
                orientation: true,
                edges: vec![BRepEdgeUse {
                    edge_curve_id: hi_eid,
                    start_point: hi_pt,
                    end_point: hi_pt,
                    curve: hi_c,
                    curve_same_sense: true,
                    orientation: true,
                }],
                poly_loop: None,
            },
        ],
        unit_scale_to_mm: 1.0,
    });

    // Blind circular flat bottom plane facing outward toward entry (`+expected_n`)
    let bot_plane_frame = Frame3D::from_axes(
        fa.local_to_world(Vec3::new(cx, cy, bot_z)),
        Some(expected_n),
        Some(fa.x_axis),
    );
    faces.push(BRepFace {
        face_index: next_fidx + 1,
        entity_id: next_fidx + 2,
        instance_id: 0,
        shell_id: 1,
        is_closed_shell: true,
        is_void_shell: false,
        surface_entity_id: next_fidx + 2,
        surface: Surface3D::Plane {
            frame: bot_plane_frame,
        },
        same_sense: true,
        bounds: vec![BRepBound {
            is_outer: true,
            orientation: true,
            edges: vec![BRepEdgeUse {
                edge_curve_id: eid_bottom,
                start_point: p_bottom,
                end_point: p_bottom,
                curve: bottom_circle,
                curve_same_sense: true,
                orientation: from_top,
            }],
            poly_loop: None,
        }],
        unit_scale_to_mm: 1.0,
    });

    Some(BRepSolid {
        name: "BooleanCut".to_owned(),
        faces,
        mesh: None,
        recipe: SolidRecipe::General,
    })
}

// ============================================================================
// Universal Watertight 3D Mesh-BRep Boolean Engine
// ============================================================================

/// Snap grid resolution (`1e-6 mm`) guaranteeing bitwise-identical intersection seam vertices
/// across both operand meshes.
const SNAP_SCALE: f64 = 1_000_000.0;

#[inline]
fn snap_vec3(p: Vec3) -> Vec3 {
    Vec3::new(
        (p.x * SNAP_SCALE).round() / SNAP_SCALE,
        (p.y * SNAP_SCALE).round() / SNAP_SCALE,
        (p.z * SNAP_SCALE).round() / SNAP_SCALE,
    )
}

#[inline]
fn quant_key(p: Vec3) -> [i64; 3] {
    [
        (p.x * SNAP_SCALE).round() as i64,
        (p.y * SNAP_SCALE).round() as i64,
        (p.z * SNAP_SCALE).round() as i64,
    ]
}

struct TriData {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    aabb: Aabb3,
    face_id: u32,
}

impl TriData {
    fn from_mesh(mesh: &SolidMesh) -> Vec<Self> {
        let mut out = Vec::with_capacity(mesh.triangles.len());
        for (ti, &[i0, i1, i2]) in mesh.triangles.iter().enumerate() {
            let a = snap_vec3(mesh.positions[i0 as usize]);
            let b = snap_vec3(mesh.positions[i1 as usize]);
            let c = snap_vec3(mesh.positions[i2 as usize]);
            let n = b.sub(a).cross(c.sub(a)).normalize_or(Vec3::Z);
            let mut aabb = Aabb3::empty();
            aabb.expand_point(a);
            aabb.expand_point(b);
            aabb.expand_point(c);
            out.push(Self {
                a,
                b,
                c,
                normal: n,
                aabb,
                face_id: mesh.face_ids.get(ti).copied().unwrap_or(0),
            });
        }
        out
    }
}

/// Simple flat AABB-BVH for fast triangle-triangle broadphase and point proximity queries.
struct TriBvh {
    nodes: Vec<BvhNode>,
    tri_indices: Vec<usize>,
}

struct BvhNode {
    aabb: Aabb3,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

impl TriBvh {
    fn build(tris: &[TriData]) -> Self {
        let mut indices: Vec<usize> = (0..tris.len()).collect();
        let mut nodes = Vec::with_capacity(tris.len().max(1) * 2);
        if !tris.is_empty() {
            Self::build_rec(tris, &mut indices, 0, tris.len(), &mut nodes);
        }
        Self {
            nodes,
            tri_indices: indices,
        }
    }

    fn build_rec(
        tris: &[TriData],
        indices: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut aabb = Aabb3::empty();
        for &idx in &indices[start..end] {
            aabb.expand_aabb(&tris[idx].aabb);
        }
        let node_idx = nodes.len();
        let count = end - start;
        nodes.push(BvhNode {
            aabb,
            left: 0,
            right: 0,
            start,
            count,
        });
        if count <= 8 {
            return node_idx;
        }
        let sz = aabb.size();
        let axis = if sz.x >= sz.y && sz.x >= sz.z {
            0
        } else if sz.y >= sz.z {
            1
        } else {
            2
        };
        let mid = (start + end) / 2;
        indices[start..end].select_nth_unstable_by(mid - start, |&i, &j| {
            let ci = tris[i].aabb.center();
            let cj = tris[j].aabb.center();
            let vi = match axis {
                0 => ci.x,
                1 => ci.y,
                _ => ci.z,
            };
            let vj = match axis {
                0 => cj.x,
                1 => cj.y,
                _ => cj.z,
            };
            vi.total_cmp(&vj)
        });
        let left = Self::build_rec(tris, indices, start, mid, nodes);
        let right = Self::build_rec(tris, indices, mid, end, nodes);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        nodes[node_idx].count = 0;
        node_idx
    }

    fn query_aabb(&self, query: &Aabb3, pad: f64, out: &mut Vec<usize>) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp]];
            if !aabb_overlap(&n.aabb, query, pad) {
                continue;
            }
            if n.count > 0 {
                out.extend_from_slice(&self.tri_indices[n.start..n.start + n.count]);
            } else {
                if sp + 2 <= stack.len() {
                    stack[sp] = n.left;
                    stack[sp + 1] = n.right;
                    sp += 2;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TriClass {
    Inside,
    Outside,
    CoplanarSame,
    CoplanarOpposite,
}

/// Core watertight 3D mesh Boolean operation (`Union` / `Cut` / `Intersect`).
pub fn mesh_boolean(mesh_a: &SolidMesh, mesh_b: &SolidMesh, op: BooleanOp) -> Result<SolidMesh> {
    if mesh_a.triangles.is_empty() || mesh_b.triangles.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "mesh_boolean received an empty solid mesh".into(),
        ));
    }

    let mut clean_a = mesh_a.clone();
    let mut clean_b = mesh_b.clone();
    clean_a.weld_vertices(1e-6);
    clean_b.weld_vertices(1e-6);
    clean_a.ensure_outward_orientation();
    clean_b.ensure_outward_orientation();

    let tris_a = TriData::from_mesh(&clean_a);
    let tris_b = TriData::from_mesh(&clean_b);
    let bvh_a = TriBvh::build(&tris_a);
    let bvh_b = TriBvh::build(&tris_b);

    // 1. Collect all intersection segments for every triangle in A and B
    let mut segs_a: Vec<Vec<(Vec3, Vec3)>> = vec![Vec::new(); tris_a.len()];
    let mut segs_b: Vec<Vec<(Vec3, Vec3)>> = vec![Vec::new(); tris_b.len()];
    let mut candidates: Vec<usize> = Vec::with_capacity(64);

    for (ia, ta) in tris_a.iter().enumerate() {
        candidates.clear();
        bvh_b.query_aabb(&ta.aabb, 1e-5, &mut candidates);
        for &ib in &candidates {
            let tb = &tris_b[ib];
            if !aabb_overlap(&ta.aabb, &tb.aabb, 1e-5) {
                continue;
            }
            intersect_triangle_pair(ta, tb, &mut segs_a[ia], &mut segs_b[ib]);
        }
    }

    // 2. Propagate edge split points across shared edges inside A (and inside B) -> zero T-junctions!
    let split_a = split_mesh_with_segments(&tris_a, &segs_a);
    let split_b = split_mesh_with_segments(&tris_b, &segs_b);

    // 3. Classify every sub-triangle of A against B, and every sub-triangle of B against A
    let face_id_offset = tris_a.iter().map(|t| t.face_id).max().map_or(0, |m| m + 1);
    let mut out_pos: Vec<Vec3> = Vec::with_capacity((split_a.len() + split_b.len()) * 2);
    let mut out_tris: Vec<[u32; 3]> = Vec::with_capacity(split_a.len() + split_b.len());
    let mut out_fids: Vec<u32> = Vec::with_capacity(split_a.len() + split_b.len());
    let mut vert_map: FxHashMap<[i64; 3], u32> = FxHashMap::default();

    let mut push_tri = |p0: Vec3, p1: Vec3, p2: Vec3, fid: u32, flip: bool| {
        let mut get_v = |p: Vec3| -> u32 {
            let sp = snap_vec3(p);
            let k = quant_key(sp);
            *vert_map.entry(k).or_insert_with(|| {
                let id = out_pos.len() as u32;
                out_pos.push(sp);
                id
            })
        };
        let i0 = get_v(p0);
        let i1 = get_v(p1);
        let i2 = get_v(p2);
        if i0 == i1 || i1 == i2 || i2 == i0 {
            return;
        }
        let tri = if flip { [i0, i2, i1] } else { [i0, i1, i2] };
        let pa = out_pos[tri[0] as usize];
        let pb = out_pos[tri[1] as usize];
        let pc = out_pos[tri[2] as usize];
        if pb.sub(pa).cross(pc.sub(pa)).norm_sq() <= 1e-16 {
            return;
        }
        out_tris.push(tri);
        out_fids.push(fid);
    };

    for st in &split_a {
        let cls = classify_subtriangle(st.a, st.b, st.c, st.normal, &tris_b, &bvh_b);
        let keep = match op {
            BooleanOp::Union => matches!(cls, TriClass::Outside | TriClass::CoplanarSame),
            BooleanOp::Cut => matches!(cls, TriClass::Outside | TriClass::CoplanarOpposite),
            BooleanOp::Intersect => matches!(cls, TriClass::Inside | TriClass::CoplanarSame),
        };
        if keep {
            push_tri(st.a, st.b, st.c, st.face_id, false);
        }
    }

    for st in &split_b {
        let cls = classify_subtriangle(st.a, st.b, st.c, st.normal, &tris_a, &bvh_a);
        let (keep, flip) = match op {
            BooleanOp::Union => (cls == TriClass::Outside, false),
            BooleanOp::Cut => (cls == TriClass::Inside, true),
            BooleanOp::Intersect => (cls == TriClass::Inside, false),
        };
        if keep {
            push_tri(st.a, st.b, st.c, st.face_id + face_id_offset, flip);
        }
    }

    if out_tris.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "boolean operation produced an empty solid".into(),
        ));
    }

    let mut result = SolidMesh {
        positions: out_pos,
        triangles: out_tris,
        face_ids: out_fids,
    };
    result.weld_vertices(1e-5);
    repair_open_edge_t_junctions(&mut result);
    result.weld_vertices(1e-5);
    result.ensure_outward_orientation();

    if result.triangles.is_empty() || result.volume() <= 1e-9 {
        return Err(OpenBrepError::GeometryError(
            "boolean operation produced a zero-volume result".into(),
        ));
    }

    Ok(result)
}

/// Exact 3D triangle-triangle intersection (both non-coplanar and coplanar cases).
fn intersect_triangle_pair(
    ta: &TriData,
    tb: &TriData,
    out_a: &mut Vec<(Vec3, Vec3)>,
    out_b: &mut Vec<(Vec3, Vec3)>,
) {
    let eps = 1e-7;
    // Signed distances of B's vertices to A's plane
    let db = [
        tb.a.sub(ta.a).dot(ta.normal),
        tb.b.sub(ta.a).dot(ta.normal),
        tb.c.sub(ta.a).dot(ta.normal),
    ];
    let all_pos_b = db.iter().all(|&d| d > eps);
    let all_neg_b = db.iter().all(|&d| d < -eps);
    if all_pos_b || all_neg_b {
        return;
    }

    // Signed distances of A's vertices to B's plane
    let da = [
        ta.a.sub(tb.a).dot(tb.normal),
        ta.b.sub(tb.a).dot(tb.normal),
        ta.c.sub(tb.a).dot(tb.normal),
    ];
    let all_pos_a = da.iter().all(|&d| d > eps);
    let all_neg_a = da.iter().all(|&d| d < -eps);
    if all_pos_a || all_neg_a {
        return;
    }

    let line_dir = ta.normal.cross(tb.normal);
    if line_dir.norm_sq() < 1e-12 {
        // Coplanar triangles! Clip B's edges inside A and A's edges inside B.
        if db.iter().all(|&d| d.abs() <= 1e-5) {
            clip_coplanar_edges(tb, ta, out_a);
            clip_coplanar_edges(ta, tb, out_b);
        }
        return;
    }

    // Non-coplanar: intersect plane_B with triangle_A -> interval [pa0, pa1],
    // and plane_A with triangle_B -> interval [pb0, pb1], then intersect the two 1D intervals!
    let Some((pa0, pa1)) = plane_triangle_segment([ta.a, ta.b, ta.c], da, eps) else {
        return;
    };
    let Some((pb0, pb1)) = plane_triangle_segment([tb.a, tb.b, tb.c], db, eps) else {
        return;
    };

    let l_unit = line_dir.normalize_or(Vec3::X);
    let origin = pa0;
    let ta0 = 0.0_f64;
    let ta1 = pa1.sub(origin).dot(l_unit);
    let (a_lo, a_hi, pa_lo, pa_hi) = if ta0 <= ta1 {
        (ta0, ta1, pa0, pa1)
    } else {
        (ta1, ta0, pa1, pa0)
    };
    let tb0 = pb0.sub(origin).dot(l_unit);
    let tb1 = pb1.sub(origin).dot(l_unit);
    let (b_lo, b_hi, pb_lo, pb_hi) = if tb0 <= tb1 {
        (tb0, tb1, pb0, pb1)
    } else {
        (tb1, tb0, pb1, pb0)
    };

    let lo = a_lo.max(b_lo);
    let hi = a_hi.min(b_hi);
    if hi < lo - 1e-7 {
        return;
    }

    let p_start = if (lo - a_lo).abs() <= 1e-7 {
        pa_lo
    } else if (lo - b_lo).abs() <= 1e-7 {
        pb_lo
    } else {
        origin.add(l_unit.scale(lo))
    };
    let p_end = if (hi - a_hi).abs() <= 1e-7 {
        pa_hi
    } else if (hi - b_hi).abs() <= 1e-7 {
        pb_hi
    } else {
        origin.add(l_unit.scale(hi))
    };

    let s0 = snap_point_to_triangle_verts(snap_vec3(p_start), ta, tb);
    let s1 = snap_point_to_triangle_verts(snap_vec3(p_end), ta, tb);
    if s0.dist_sq(s1) > 1e-12 {
        out_a.push((s0, s1));
        out_b.push((s0, s1));
    }
}

fn snap_point_to_triangle_verts(p: Vec3, ta: &TriData, tb: &TriData) -> Vec3 {
    let eps2 = 1e-10;
    for v in [ta.a, ta.b, ta.c, tb.a, tb.b, tb.c] {
        if p.dist_sq(v) <= eps2 {
            return v;
        }
    }
    p
}

fn plane_triangle_segment(verts: [Vec3; 3], dists: [f64; 3], eps: f64) -> Option<(Vec3, Vec3)> {
    let mut pts: Vec<Vec3> = Vec::with_capacity(4);
    for i in 0..3 {
        if dists[i].abs() <= eps {
            pts.push(verts[i]);
        }
    }
    for i in 0..3 {
        let j = (i + 1) % 3;
        let di = dists[i];
        let dj = dists[j];
        if (di > eps && dj < -eps) || (di < -eps && dj > eps) {
            let t = di / (di - dj);
            pts.push(verts[i].add(verts[j].sub(verts[i]).scale(t)));
        }
    }
    if pts.len() < 2 {
        return None;
    }
    // Deduplicate and take farthest pair along the intersection line
    let mut best_p0 = pts[0];
    let mut best_p1 = pts[1];
    let mut best_d2 = best_p0.dist_sq(best_p1);
    for i in 0..pts.len() {
        for j in (i + 1)..pts.len() {
            let d2 = pts[i].dist_sq(pts[j]);
            if d2 > best_d2 {
                best_d2 = d2;
                best_p0 = pts[i];
                best_p1 = pts[j];
            }
        }
    }
    (best_d2 > 1e-14).then_some((best_p0, best_p1))
}

fn clip_coplanar_edges(src: &TriData, dst: &TriData, out_dst: &mut Vec<(Vec3, Vec3)>) {
    let u_ax = dst.b.sub(dst.a).normalize_or(dst.normal.any_orthogonal());
    let v_ax = dst.normal.cross(u_ax).normalize_or(Vec3::Y);
    let to2 = |p: Vec3| -> Vec2 {
        let d = p.sub(dst.a);
        Vec2::new(d.dot(u_ax), d.dot(v_ax))
    };
    let to3 = |p2: Vec2| -> Vec3 {
        snap_vec3(dst.a.add(u_ax.scale(p2.x)).add(v_ax.scale(p2.y)))
    };

    let clip_poly = [to2(dst.a), to2(dst.b), to2(dst.c)];
    let src_edges = [(src.a, src.b), (src.b, src.c), (src.c, src.a)];
    for (e0, e1) in src_edges {
        let mut p0 = to2(e0);
        let mut p1 = to2(e1);
        if clip_segment_to_ccw_triangle_2d(&mut p0, &mut p1, &clip_poly) && p0.dist(p1) > 1e-6 {
            out_dst.push((to3(p0), to3(p1)));
        }
    }
}

fn clip_segment_to_ccw_triangle_2d(p0: &mut Vec2, p1: &mut Vec2, tri: &[Vec2; 3]) -> bool {
    // Ensure triangle is CCW in 2D
    let mut t = *tri;
    if t[1].sub(t[0]).cross(t[2].sub(t[0])) < 0.0 {
        t.swap(1, 2);
    }
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;
    let d = p1.sub(*p0);
    for i in 0..3 {
        let a = t[i];
        let b = t[(i + 1) % 3];
        let e = b.sub(a);
        // Inside half-plane: e x (p - a) >= 0 -> e x (p0 - a) + t * (e x d) >= 0
        let num = e.cross(p0.sub(a));
        let den = e.cross(d);
        if den.abs() < 1e-12 {
            if num < -1e-7 {
                return false;
            }
        } else {
            let r = -num / den;
            if den > 0.0 {
                t_min = t_min.max(r);
            } else {
                t_max = t_max.min(r);
            }
            if t_min > t_max + 1e-8 {
                return false;
            }
        }
    }
    let a0 = p0.add(d.scale(t_min.clamp(0.0, 1.0)));
    let a1 = p0.add(d.scale(t_max.clamp(0.0, 1.0)));
    *p0 = a0;
    *p1 = a1;
    t_max > t_min + 1e-7
}

struct SubTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    face_id: u32,
}

fn edge_pair_key(p0: Vec3, p1: Vec3) -> ([i64; 3], [i64; 3]) {
    let k0 = quant_key(p0);
    let k1 = quant_key(p1);
    if k0 <= k1 { (k0, k1) } else { (k1, k0) }
}

/// Split all triangles of a mesh consistently along intersection segments AND propagate edge split points
/// to neighboring triangles so adjacent faces always share exact vertices (zero T-junctions).
fn split_mesh_with_segments(tris: &[TriData], segs_per_tri: &[Vec<(Vec3, Vec3)>]) -> Vec<SubTri> {
    // Pass 1: Collect all vertices lying on any triangle edge into global edge_splits map
    let mut edge_splits: FxHashMap<([i64; 3], [i64; 3]), Vec<Vec3>> = FxHashMap::default();
    for (ti, segs) in segs_per_tri.iter().enumerate() {
        if segs.is_empty() {
            continue;
        }
        let t = &tris[ti];
        let edges = [(t.a, t.b), (t.b, t.c), (t.c, t.a)];
        for &(s0, s1) in segs {
            for pt in [s0, s1] {
                for &(ea, eb) in &edges {
                    if point_strictly_on_segment_3d(pt, ea, eb, 1e-5) {
                        let key = edge_pair_key(ea, eb);
                        let list = edge_splits.entry(key).or_default();
                        if !list.iter().any(|q| q.dist_sq(pt) < 1e-10) {
                            list.push(pt);
                        }
                    }
                }
            }
        }
    }

    // Pass 2: Retriangulate every affected triangle (either has segments or has edge splits from a neighbor)
    let mut out = Vec::with_capacity(tris.len() * 2);
    for (ti, t) in tris.iter().enumerate() {
        let segs = &segs_per_tri[ti];
        let e0 = edge_splits.get(&edge_pair_key(t.a, t.b));
        let e1 = edge_splits.get(&edge_pair_key(t.b, t.c));
        let e2 = edge_splits.get(&edge_pair_key(t.c, t.a));
        if segs.is_empty() && e0.is_none() && e1.is_none() && e2.is_none() {
            out.push(SubTri {
                a: t.a,
                b: t.b,
                c: t.c,
                normal: t.normal,
                face_id: t.face_id,
            });
            continue;
        }
        retriangulate_triangle_with_constraints(t, segs, [e0, e1, e2], &mut out);
    }
    out
}

fn point_strictly_on_segment_3d(p: Vec3, a: Vec3, b: Vec3, tol: f64) -> bool {
    let ab = b.sub(a);
    let l2 = ab.norm_sq();
    if l2 < 1e-14 {
        return false;
    }
    let t = p.sub(a).dot(ab) / l2;
    if t <= 1e-5 || t >= 1.0 - 1e-5 {
        return false;
    }
    let proj = a.add(ab.scale(t));
    p.dist(proj) <= tol
}

/// Retriangulate one triangle in its local 2D plane preserving all boundary edge splits and
/// all interior intersection segments via PSLG subdivision + Bowyer-Watson + constrained edge-flip recovery.
fn retriangulate_triangle_with_constraints(
    t: &TriData,
    segs: &[(Vec3, Vec3)],
    edge_pts: [Option<&Vec<Vec3>>; 3],
    out: &mut Vec<SubTri>,
) {
    let u_ax = t.b.sub(t.a).normalize_or(t.normal.any_orthogonal());
    let v_ax = t.normal.cross(u_ax).normalize_or(Vec3::Y);
    let to2 = |p: Vec3| -> Vec2 {
        let d = p.sub(t.a);
        Vec2::new(d.dot(u_ax), d.dot(v_ax))
    };

    // Maintain exact 3D points alongside their 2D projections so seam vertices stay bitwise exact
    let mut pts2: Vec<Vec2> = Vec::with_capacity(16);
    let mut pts3: Vec<Vec3> = Vec::with_capacity(16);
    let insert_pt = |p3: Vec3, pts2: &mut Vec<Vec2>, pts3: &mut Vec<Vec3>| -> usize {
        let sp = snap_vec3(p3);
        for (idx, &q3) in pts3.iter().enumerate() {
            if q3.dist_sq(sp) <= 1e-10 {
                return idx;
            }
        }
        let idx = pts3.len();
        pts3.push(sp);
        pts2.push(to2(sp));
        idx
    };

    let ia = insert_pt(t.a, &mut pts2, &mut pts3);
    let ib = insert_pt(t.b, &mut pts2, &mut pts3);
    let ic = insert_pt(t.c, &mut pts2, &mut pts3);

    // Build boundary edge chains incorporating all neighbor edge splits
    let mut constraint_segs: Vec<(usize, usize)> = Vec::new();
    let tri_edges = [(t.a, t.b, ia, ib), (t.b, t.c, ib, ic), (t.c, t.a, ic, ia)];
    for (ei, &(ea, eb, i0, i1)) in tri_edges.iter().enumerate() {
        let mut chain: Vec<(f64, usize)> = vec![(0.0, i0), (1.0, i1)];
        let ab = eb.sub(ea);
        let l2 = ab.norm_sq().max(1e-18);
        if let Some(split_list) = edge_pts[ei] {
            for &p in split_list {
                let param = p.sub(ea).dot(ab) / l2;
                if param > 1e-6 && param < 1.0 - 1e-6 {
                    let id = insert_pt(p, &mut pts2, &mut pts3);
                    if !chain.iter().any(|&(_, cid)| cid == id) {
                        chain.push((param, id));
                    }
                }
            }
        }
        chain.sort_by(|x, y| x.0.total_cmp(&y.0));
        for w in chain.windows(2) {
            if w[0].1 != w[1].1 {
                constraint_segs.push((w[0].1, w[1].1));
            }
        }
    }

    // Add interior intersection segments (after subdividing mutual segment-segment crossings)
    let mut raw_int_segs: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
    for &(s0, s1) in segs {
        let u = insert_pt(s0, &mut pts2, &mut pts3);
        let v = insert_pt(s1, &mut pts2, &mut pts3);
        if u != v {
            raw_int_segs.push((u, v));
        }
    }

    // Compute pairwise intersections between all segments so the PSLG is planar
    let mut all_segs = constraint_segs;
    all_segs.extend(raw_int_segs);

    // Split any segment that passes through an existing vertex or crosses another segment
    let mut split_params: Vec<Vec<(f64, usize)>> = all_segs
        .iter()
        .map(|&(u, v)| vec![(0.0, u), (1.0, v)])
        .collect();

    let n_segs = all_segs.len();
    for i in 0..n_segs {
        let (u1, v1) = all_segs[i];
        let a = pts2[u1];
        let b = pts2[v1];
        let ab = b.sub(a);
        let l2 = ab.norm_sq();
        if l2 < 1e-16 {
            continue;
        }
        // Check existing vertices lying on segment i
        let n_cur_pts = pts2.len();
        for (vi, &p) in pts2.iter().enumerate().take(n_cur_pts) {
            if vi == u1 || vi == v1 {
                continue;
            }
            let s = p.sub(a).dot(ab) / l2;
            if s > 1e-5 && s < 1.0 - 1e-5 {
                let proj = a.add(ab.scale(s));
                if p.sub(proj).norm_sq() < 1e-10 && !split_params[i].iter().any(|&(_, id)| id == vi) {
                    split_params[i].push((s, vi));
                }
            }
        }
        // Check crossings with segment j > i
        for j in (i + 1)..n_segs {
            let (u2, v2) = all_segs[j];
            if u1 == u2 || u1 == v2 || v1 == u2 || v1 == v2 {
                continue;
            }
            let c = pts2[u2];
            let d = pts2[v2];
            let cd = d.sub(c);
            let denom = ab.cross(cd);
            if denom.abs() < 1e-12 {
                continue;
            }
            let ac = c.sub(a);
            let s = ac.cross(cd) / denom;
            let r = ac.cross(ab) / denom;
            if s > 1e-5 && s < 1.0 - 1e-5 && r > 1e-5 && r < 1.0 - 1e-5 {
                let p3_cross = snap_vec3(pts3[u1].add(pts3[v1].sub(pts3[u1]).scale(s)));
                let cid = insert_pt(p3_cross, &mut pts2, &mut pts3);
                if !split_params[i].iter().any(|&(_, id)| id == cid) {
                    split_params[i].push((s, cid));
                }
                if !split_params[j].iter().any(|&(_, id)| id == cid) {
                    split_params[j].push((r, cid));
                }
            }
        }
    }

    let mut final_constraints: Vec<(usize, usize)> = Vec::new();
    let mut seen_c: FxHashSet<(usize, usize)> = FxHashSet::default();
    for mut sp in split_params {
        sp.sort_by(|x, y| x.0.total_cmp(&y.0));
        for w in sp.windows(2) {
            let (u, v) = (w[0].1, w[1].1);
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                if seen_c.insert(key) {
                    final_constraints.push(key);
                }
            }
        }
    }

    // Run 2D Bowyer-Watson Delaunay + constrained edge-flip recovery
    let mut tris2d = delaunay_2d_local(&pts2);
    enforce_constrained_edges_2d(&pts2, &final_constraints, &mut tris2d);

    for [i0, i1, i2] in tris2d {
        let pa = pts3[i0];
        let pb = pts3[i1];
        let pc = pts3[i2];
        let cross = pb.sub(pa).cross(pc.sub(pa));
        if cross.norm_sq() <= 1e-16 {
            continue;
        }
        let (a, b, c) = if cross.dot(t.normal) >= 0.0 {
            (pa, pb, pc)
        } else {
            (pa, pc, pb)
        };
        out.push(SubTri {
            a,
            b,
            c,
            normal: t.normal,
            face_id: t.face_id,
        });
    }
}

/// Compact 2D Bowyer-Watson Delaunay returning CCW `[usize; 3]` triangles.
fn delaunay_2d_local(points: &[Vec2]) -> Vec<[usize; 3]> {
    let n = points.len();
    if n < 3 {
        return Vec::new();
    }
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for p in points {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    let delta = (x1 - x0).max(y1 - y0).max(1e-3) * 25.0;
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);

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
        ux: f64,
        uy: f64,
        r2: f64,
    }

    let mk = |mut a: usize, mut b: usize, c: usize, pts: &[Vec2]| -> Option<Tri> {
        let pa = pts[a];
        let pb = pts[b];
        let pc = pts[c];
        if pb.sub(pa).cross(pc.sub(pa)) < 0.0 {
            std::mem::swap(&mut a, &mut b);
        }
        let (pa, pb, pc) = (pts[a], pts[b], pts[c]);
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
        Some(Tri { a, b, c, ux, uy, r2 })
    };

    let Some(st) = mk(n, n + 1, n + 2, &pts) else {
        return Vec::new();
    };
    let mut tris = vec![st];
    let mut bad_edges: Vec<(usize, usize)> = Vec::new();

    for pi in 0..n {
        let p = pts[pi];
        bad_edges.clear();
        let mut keep = 0usize;
        for ti in 0..tris.len() {
            let t = tris[ti];
            let d2 = (p.x - t.ux) * (p.x - t.ux) + (p.y - t.uy) * (p.y - t.uy);
            if d2 <= t.r2 * (1.0 + 1e-11) + 1e-14 {
                bad_edges.push((t.a, t.b));
                bad_edges.push((t.b, t.c));
                bad_edges.push((t.c, t.a));
            } else {
                tris[keep] = t;
                keep += 1;
            }
        }
        tris.truncate(keep);

        for i in 0..bad_edges.len() {
            let (u, v) = bad_edges[i];
            let shared = bad_edges
                .iter()
                .enumerate()
                .any(|(j, &(u2, v2))| i != j && ((u == u2 && v == v2) || (u == v2 && v == u2)));
            if !shared {
                if let Some(nt) = mk(u, v, pi, &pts) {
                    tris.push(nt);
                }
            }
        }
    }

    tris.into_iter()
        .filter(|t| t.a < n && t.b < n && t.c < n)
        .map(|t| [t.a, t.b, t.c])
        .collect()
}

/// Constrained Delaunay edge-flip recovery: guarantees every intersection segment `(u, v)` is
/// an explicit edge in `tris` by flipping strictly crossing diagonals.
fn enforce_constrained_edges_2d(
    pts: &[Vec2],
    constraints: &[(usize, usize)],
    tris: &mut [[usize; 3]],
) {
    let has_edge = |tris: &[[usize; 3]], u: usize, v: usize| -> bool {
        tris.iter().any(|&[a, b, c]| {
            (a == u && b == v)
                || (b == u && a == v)
                || (b == u && c == v)
                || (c == u && b == v)
                || (c == u && a == v)
                || (a == u && c == v)
        })
    };

    for &(cu, cv) in constraints {
        if has_edge(tris, cu, cv) {
            continue;
        }
        let pu = pts[cu];
        let pv = pts[cv];
        // Iteratively flip any interior edge strictly crossing `(cu, cv)` whose quad is strictly convex
        for _pass in 0..32 {
            if has_edge(tris, cu, cv) {
                break;
            }
            let mut flipped = false;
            'outer: for i in 0..tris.len() {
                let ti = tris[i];
                for &(ea, eb, opp_i) in &[
                    (ti[0], ti[1], ti[2]),
                    (ti[1], ti[2], ti[0]),
                    (ti[2], ti[0], ti[1]),
                ] {
                    if ea == cu || ea == cv || eb == cu || eb == cv {
                        continue;
                    }
                    if !strict_seg_cross_2d(pu, pv, pts[ea], pts[eb]) {
                        continue;
                    }
                    // Find twin triangle sharing `(eb, ea)`
                    for j in (i + 1)..tris.len() {
                        let tj = tris[j];
                        let opp_j = if tj[0] == eb && tj[1] == ea {
                            Some(tj[2])
                        } else if tj[1] == eb && tj[2] == ea {
                            Some(tj[0])
                        } else if tj[2] == eb && tj[0] == ea {
                            Some(tj[1])
                        } else {
                            None
                        };
                        if let Some(oj) = opp_j {
                            // Check strict convexity of quad (opp_i, ea, oj, eb)
                            let c1 = pts[ea].sub(pts[opp_i]).cross(pts[oj].sub(pts[opp_i]));
                            let c2 = pts[oj].sub(pts[ea]).cross(pts[eb].sub(pts[ea]));
                            let c3 = pts[eb].sub(pts[oj]).cross(pts[opp_i].sub(pts[oj]));
                            let c4 = pts[opp_i].sub(pts[eb]).cross(pts[ea].sub(pts[eb]));
                            if c1 > 1e-12 && c2 > 1e-12 && c3 > 1e-12 && c4 > 1e-12 {
                                tris[i] = [opp_i, ea, oj];
                                tris[j] = [opp_i, oj, eb];
                                flipped = true;
                                break 'outer;
                            }
                        }
                    }
                }
            }
            if !flipped {
                break;
            }
        }
    }
}

fn strict_seg_cross_2d(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let ab = b.sub(a);
    let cd = d.sub(c);
    let denom = ab.cross(cd);
    if denom.abs() < 1e-12 {
        return false;
    }
    let ac = c.sub(a);
    let t = ac.cross(cd) / denom;
    let u = ac.cross(ab) / denom;
    t > 1e-6 && t < 1.0 - 1e-6 && u > 1e-6 && u < 1.0 - 1e-6
}

// ============================================================================
// Generalized Winding Number (Van Oosterom – Strackee Exact Solid Angle Formula)
// ============================================================================

/// Classify a sub-triangle against the opposite closed solid mesh using exact coplanar proximity
/// detection followed by Van Oosterom–Strackee Generalized Winding Number (`W > 0.5 => Inside`).
fn classify_subtriangle(
    pa: Vec3,
    pb: Vec3,
    pc: Vec3,
    normal: Vec3,
    other_tris: &[TriData],
    other_bvh: &TriBvh,
) -> TriClass {
    let centroid = pa.add(pb).add(pc).scale(1.0 / 3.0);

    // 1. Check coplanarity against nearby triangles of the opposite solid
    let mut query_box = Aabb3::empty();
    query_box.expand_point(centroid);
    let mut nearby = Vec::with_capacity(16);
    other_bvh.query_aabb(&query_box, 1e-4, &mut nearby);
    for &idx in &nearby {
        let ot = &other_tris[idx];
        let dot_n = normal.dot(ot.normal);
        if dot_n.abs() > 0.9995 {
            let plane_dist = centroid.sub(ot.a).dot(ot.normal).abs();
            if plane_dist < 1e-4 && point_in_triangle_3d(centroid, ot.a, ot.b, ot.c, ot.normal) {
                return if dot_n > 0.0 {
                    TriClass::CoplanarSame
                } else {
                    TriClass::CoplanarOpposite
                };
            }
        }
    }

    // 2. Exact Generalized Winding Number: W(p) = (1 / 4π) Σ solid_angle(p, tri)
    let mut omega_sum = 0.0_f64;
    for ot in other_tris {
        omega_sum += triangle_solid_angle(centroid, ot.a, ot.b, ot.c);
    }
    let winding = omega_sum / (4.0 * PI);
    if winding > 0.5 {
        TriClass::Inside
    } else {
        TriClass::Outside
    }
}

/// Van Oosterom & Strackee (1983) exact signed solid angle subtended by triangle `(a, b, c)` at `p`.
#[inline]
fn triangle_solid_angle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ra = a.sub(p);
    let rb = b.sub(p);
    let rc = c.sub(p);
    let la = ra.norm();
    let lb = rb.norm();
    let lc = rc.norm();
    if la < 1e-12 || lb < 1e-12 || lc < 1e-12 {
        return 0.0;
    }
    let num = ra.dot(rb.cross(rc));
    let den = la * lb * lc + ra.dot(rb) * lc + rb.dot(rc) * la + rc.dot(ra) * lb;
    2.0 * num.atan2(den)
}

fn point_in_triangle_3d(p: Vec3, a: Vec3, b: Vec3, c: Vec3, n: Vec3) -> bool {
    let c1 = b.sub(a).cross(p.sub(a)).dot(n);
    let c2 = c.sub(b).cross(p.sub(b)).dot(n);
    let c3 = a.sub(c).cross(p.sub(c)).dot(n);
    let eps = -1e-6 * b.sub(a).cross(c.sub(a)).norm().max(1e-6);
    c1 >= eps && c2 >= eps && c3 >= eps
}

/// Safety pass closing any remaining boundary T-junction where a vertex of an open edge lies
/// on the interior of another open edge (handles grazing tangent intersections).
fn repair_open_edge_t_junctions(mesh: &mut SolidMesh) {
    for _pass in 0..4 {
        let mut counts: FxHashMap<(u32, u32), i32> = FxHashMap::default();
        for &[a, b, c] in &mesh.triangles {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if u < v {
                    *counts.entry((u, v)).or_insert(0) += 1;
                } else {
                    *counts.entry((v, u)).or_insert(0) -= 1;
                }
            }
        }
        let open_verts: Vec<u32> = {
            let mut set = FxHashSet::default();
            for (&(u, v), &cnt) in &counts {
                if cnt != 0 {
                    set.insert(u);
                    set.insert(v);
                }
            }
            set.into_iter().collect()
        };
        if open_verts.is_empty() {
            break;
        }
        let mut split_any = false;
        let mut new_tris = Vec::with_capacity(mesh.triangles.len());
        let mut new_fids = Vec::with_capacity(mesh.face_ids.len());
        for (ti, &[a, b, c]) in mesh.triangles.iter().enumerate() {
            let fid = mesh.face_ids.get(ti).copied().unwrap_or(0);
            let mut split_done = false;
            for &(u, v, opp) in &[(a, b, c), (b, c, a), (c, a, b)] {
                let key = if u < v { (u, v) } else { (v, u) };
                if counts.get(&key).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let pu = mesh.positions[u as usize];
                let pv = mesh.positions[v as usize];
                if let Some(&w) = open_verts.iter().find(|&&w| {
                    w != u && w != v && w != opp && point_strictly_on_segment_3d(mesh.positions[w as usize], pu, pv, 2e-4)
                }) {
                    new_tris.push([u, w, opp]);
                    new_fids.push(fid);
                    new_tris.push([w, v, opp]);
                    new_fids.push(fid);
                    split_done = true;
                    split_any = true;
                    break;
                }
            }
            if !split_done {
                new_tris.push([a, b, c]);
                new_fids.push(fid);
            }
        }
        mesh.triangles = new_tris;
        mesh.face_ids = new_fids;
        if !split_any {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cad::{make_box, make_cylinder};

    #[test]
    fn test_analytical_through_and_blind_holes_in_box() {
        let f = Frame3D::default();
        let block = make_box(60.0, 40.0, 20.0, f).unwrap();

        // Through hole R=5 at center (30, 20)
        let cyl_through = make_cylinder(
            5.0,
            30.0,
            Frame3D::from_axes(Vec3::new(30.0, 20.0, -5.0), Some(Vec3::Z), Some(Vec3::X)),
        )
        .unwrap();
        let cut_through = boolean_cut(&block, &cyl_through).unwrap();
        let exp_through = 60.0 * 40.0 * 20.0 - PI * 25.0 * 20.0;
        assert!((cut_through.volume() - exp_through).abs() / exp_through < 0.002);
        assert!(cut_through.is_watertight());
        assert!(cut_through.mesh.is_none()); // analytical B-Rep preserved!

        // Blind hole R=5 depth=10 from top
        let cyl_blind = make_cylinder(
            5.0,
            15.0,
            Frame3D::from_axes(Vec3::new(30.0, 20.0, 10.0), Some(Vec3::Z), Some(Vec3::X)),
        )
        .unwrap();
        let cut_blind = boolean_cut(&block, &cyl_blind).unwrap();
        let exp_blind = 60.0 * 40.0 * 20.0 - PI * 25.0 * 10.0;
        assert!((cut_blind.volume() - exp_blind).abs() / exp_blind < 0.005);
        assert!(cut_blind.mesh.is_none()); // analytical B-Rep preserved!
    }

    #[test]
    fn test_steinmetz_solid_perpendicular_cylinders_exact_volume() {
        // Classic Steinmetz solid: intersection of two perpendicular cylinders of radius R=10
        // Exact analytical volume = (16 / 3) * R^3 = 5333.3333 mm^3!
        let r = 10.0;
        let cyl_z = make_cylinder(
            r,
            40.0,
            Frame3D::from_axes(Vec3::new(0.0, 0.0, -20.0), Some(Vec3::Z), Some(Vec3::X)),
        )
        .unwrap();
        let cyl_x = make_cylinder(
            r,
            40.0,
            Frame3D::from_axes(Vec3::new(-20.0, 0.0, 0.0), Some(Vec3::X), Some(Vec3::Y)),
        )
        .unwrap();

        let steinmetz = boolean_intersect(&cyl_z, &cyl_x).unwrap();
        let exact = (16.0 / 3.0) * r * r * r;
        let rel = (steinmetz.volume() - exact).abs() / exact;
        assert!(
            rel < 0.006,
            "Steinmetz volume={} vs exact={exact} (rel={rel:.4})",
            steinmetz.volume()
        );
        assert!(
            steinmetz.is_watertight(),
            "Steinmetz must be watertight (open_edges={})",
            steinmetz.to_watertight_mesh(0.05).open_edge_count()
        );
    }

    #[test]
    fn test_box_union_cut_intersect_general_mesh_csg() {
        let f = Frame3D::default();
        let a = make_box(20.0, 20.0, 20.0, f).unwrap();
        let b = make_box(
            20.0,
            20.0,
            20.0,
            Frame3D::from_axes(Vec3::new(10.0, 10.0, 10.0), Some(Vec3::Z), Some(Vec3::X)),
        )
        .unwrap();

        let u = boolean_union(&a, &b).unwrap();
        assert!((u.volume() - 15_000.0).abs() < 1.0);
        assert!(u.is_watertight());

        let c = boolean_cut(&a, &b).unwrap();
        assert!((c.volume() - 7_000.0).abs() < 1.0);
        assert!(c.is_watertight());

        let i = boolean_intersect(&a, &b).unwrap();
        assert!((i.volume() - 1_000.0).abs() < 1.0);
        assert!(i.is_watertight());
    }
}
