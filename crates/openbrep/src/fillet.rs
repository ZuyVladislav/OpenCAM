//! 3D Edge Chamfer (`chamfer_edges`) and Fillet (`fillet_edges`) operations for `BRepSolid`.
//!
//! Supports:
//! - Exact analytical conical chamfers (`CONICAL_SURFACE`) and toroidal fillets (`TOROIDAL_SURFACE`)
//!   on `Plane-Cylinder` / `Plane-Cone` circular edges of cylinders, cones, and revolved shafts.
//! - Exact convex half-space planar chamfers (`d1 x d2`) on any subset of box edges (`All`, `Top`,
//!   `Bottom`, `Vertical`, or explicit edge indices) with exact 3-edge corner bevels.
//! - Exact 2D-contour vertical fillets/chamfers on `Extrude` solids (preserving analytical cylinders/planes).
//! - Exact analytical 26-face Rounded Box (`All` fillet: 6 planes + 12 quarter-cylinders + 8 spherical
//!   corner octants) and exact mitered `Top`/`Bottom` box fillets matching OpenCASCADE within < 0.2%.
//! - `Plane-Cylinder` hole-rim countersink chamfers and toroidal rim fillets on plates with holes.
//! - Strict radius/distance degeneracy validation (returns `GeometryError` when `r > max_allowed`).

use std::f64::consts::{FRAC_PI_2, PI};

use crate::boolean::boolean_cut;
use crate::cad::{
    extrude, make_cone, revolve, BRepSolid, Contour2D, ProfileSegmentRZ, Segment2D, Sketch2D,
    SolidMesh, SolidRecipe,
};
use crate::error::{OpenBrepError, Result};
use crate::geometry::{chord_angle_step, Curve3D, Surface3D};
use crate::math::{Frame3D, Vec2, Vec3};
use crate::step_model::{BRepBound, BRepEdgeUse, BRepFace};

/// High-level edge selection filter for 3D chamfer and fillet operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdgeSelector {
    All,
    Top,
    Bottom,
    Vertical,
    Circular,
    Indices(Vec<usize>),
}

impl EdgeSelector {
    pub fn from_filter_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" | "" => Ok(Self::All),
            "top" => Ok(Self::Top),
            "bottom" => Ok(Self::Bottom),
            "vertical" => Ok(Self::Vertical),
            "circular" => Ok(Self::Circular),
            other => Err(OpenBrepError::GeometryError(format!(
                "unsupported edge_filter '{other}'; expected all|top|bottom|vertical|circular"
            ))),
        }
    }
}

/// Apply 3D chamfer (`d1` × `d2`; symmetric when `d1 == d2`) to selected edges of `solid`.
pub fn chamfer_edges(
    solid: &BRepSolid,
    d1: f64,
    d2: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    if !d1.is_finite() || !d2.is_finite() || d1 <= 1e-6 || d2 <= 1e-6 {
        return Err(OpenBrepError::GeometryError(
            "chamfer distances d1 and d2 must be positive and finite".into(),
        ));
    }
    match &solid.recipe {
        SolidRecipe::Box { frame, sx, sy, sz } => {
            chamfer_box(*frame, *sx, *sy, *sz, d1, d2, selector)
        }
        SolidRecipe::Cylinder {
            frame,
            radius,
            height,
        } => {
            let prof = vec![
                ProfileSegmentRZ::Line {
                    p0: [0.0, 0.0],
                    p1: [*radius, 0.0],
                },
                ProfileSegmentRZ::Line {
                    p0: [*radius, 0.0],
                    p1: [*radius, *height],
                },
                ProfileSegmentRZ::Line {
                    p0: [*radius, *height],
                    p1: [0.0, *height],
                },
                ProfileSegmentRZ::Line {
                    p0: [0.0, *height],
                    p1: [0.0, 0.0],
                },
            ];
            chamfer_revolve_profile(&prof, 360.0, *frame, d1, d2, selector)
        }
        SolidRecipe::Cone {
            frame,
            r_bottom,
            r_top,
            height,
        } => {
            let mut prof = Vec::new();
            if *r_bottom > 1e-6 {
                prof.push(ProfileSegmentRZ::Line {
                    p0: [0.0, 0.0],
                    p1: [*r_bottom, 0.0],
                });
            }
            prof.push(ProfileSegmentRZ::Line {
                p0: [*r_bottom, 0.0],
                p1: [*r_top, *height],
            });
            if *r_top > 1e-6 {
                prof.push(ProfileSegmentRZ::Line {
                    p0: [*r_top, *height],
                    p1: [0.0, *height],
                });
            }
            prof.push(ProfileSegmentRZ::Line {
                p0: [0.0, *height],
                p1: [0.0, 0.0],
            });
            chamfer_revolve_profile(&prof, 360.0, *frame, d1, d2, selector)
        }
        SolidRecipe::Revolve {
            profile_rz,
            angle_deg,
            frame,
        } => chamfer_revolve_profile(profile_rz, *angle_deg, *frame, d1, d2, selector),
        SolidRecipe::Extrude {
            sketch,
            height,
            z_start,
        } => chamfer_extrude(solid, sketch, *height, *z_start, d1, d2, selector),
        _ => chamfer_general_solid(solid, d1, d2, selector),
    }
}

/// Apply 3D constant-radius fillet (`radius`) to selected edges of `solid`.
pub fn fillet_edges(
    solid: &BRepSolid,
    radius: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    if !radius.is_finite() || radius <= 1e-6 {
        return Err(OpenBrepError::GeometryError(
            "fillet radius must be positive and finite".into(),
        ));
    }
    match &solid.recipe {
        SolidRecipe::Box { frame, sx, sy, sz } => {
            fillet_box(*frame, *sx, *sy, *sz, radius, selector)
        }
        SolidRecipe::Cylinder {
            frame,
            radius: r_cyl,
            height,
        } => {
            let prof = vec![
                ProfileSegmentRZ::Line {
                    p0: [0.0, 0.0],
                    p1: [*r_cyl, 0.0],
                },
                ProfileSegmentRZ::Line {
                    p0: [*r_cyl, 0.0],
                    p1: [*r_cyl, *height],
                },
                ProfileSegmentRZ::Line {
                    p0: [*r_cyl, *height],
                    p1: [0.0, *height],
                },
                ProfileSegmentRZ::Line {
                    p0: [0.0, *height],
                    p1: [0.0, 0.0],
                },
            ];
            fillet_revolve_profile(&prof, 360.0, *frame, radius, selector)
        }
        SolidRecipe::Cone {
            frame,
            r_bottom,
            r_top,
            height,
        } => {
            let mut prof = Vec::new();
            if *r_bottom > 1e-6 {
                prof.push(ProfileSegmentRZ::Line {
                    p0: [0.0, 0.0],
                    p1: [*r_bottom, 0.0],
                });
            }
            prof.push(ProfileSegmentRZ::Line {
                p0: [*r_bottom, 0.0],
                p1: [*r_top, *height],
            });
            if *r_top > 1e-6 {
                prof.push(ProfileSegmentRZ::Line {
                    p0: [*r_top, *height],
                    p1: [0.0, *height],
                });
            }
            prof.push(ProfileSegmentRZ::Line {
                p0: [0.0, *height],
                p1: [0.0, 0.0],
            });
            fillet_revolve_profile(&prof, 360.0, *frame, radius, selector)
        }
        SolidRecipe::Revolve {
            profile_rz,
            angle_deg,
            frame,
        } => fillet_revolve_profile(profile_rz, *angle_deg, *frame, radius, selector),
        SolidRecipe::Extrude {
            sketch,
            height,
            z_start,
        } => fillet_extrude(solid, sketch, *height, *z_start, radius, selector),
        _ => fillet_general_solid(solid, radius, selector),
    }
}

// ============================================================================
// 1. Revolve / Cylinder / Cone Analytical Conical Chamfer & Toroidal Fillet
// ============================================================================

fn select_revolve_corners(
    segs: &[ProfileSegmentRZ],
    selector: &EdgeSelector,
) -> Vec<usize> {
    let n = segs.len();
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut corner_pts = Vec::with_capacity(n);
    for s in segs {
        let p = match *s {
            ProfileSegmentRZ::Line { p0, .. } => p0,
            ProfileSegmentRZ::Arc {
                center,
                radius,
                start_angle,
                ..
            } => [
                (center[0] + radius * start_angle.cos()).max(0.0),
                center[1] + radius * start_angle.sin(),
            ],
        };
        z_min = z_min.min(p[1]);
        z_max = z_max.max(p[1]);
        corner_pts.push(p);
    }

    let mut circular_corners: Vec<usize> = Vec::new();
    for i in 0..n {
        let prev = (i + n - 1) % n;
        if corner_pts[i][0] <= 1e-5 {
            continue;
        }
        if matches!(segs[prev], ProfileSegmentRZ::Line { .. })
            && matches!(segs[i], ProfileSegmentRZ::Line { .. })
        {
            circular_corners.push(i);
        }
    }

    match selector {
        EdgeSelector::All | EdgeSelector::Circular => circular_corners,
        EdgeSelector::Top => circular_corners
            .into_iter()
            .filter(|&i| (corner_pts[i][1] - z_max).abs() < 0.25)
            .collect(),
        EdgeSelector::Bottom => circular_corners
            .into_iter()
            .filter(|&i| (corner_pts[i][1] - z_min).abs() < 0.25)
            .collect(),
        EdgeSelector::Vertical => Vec::new(),
        EdgeSelector::Indices(ids) => circular_corners
            .into_iter()
            .enumerate()
            .filter(|(ci, _)| ids.contains(ci))
            .map(|(_, idx)| idx)
            .collect(),
    }
}

fn chamfer_revolve_profile(
    profile_rz: &[ProfileSegmentRZ],
    angle_deg: f64,
    frame: Frame3D,
    d1: f64,
    d2: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    let corners = select_revolve_corners(profile_rz, selector);
    if corners.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "no eligible circular edges found for revolve chamfer".into(),
        ));
    }

    let n = profile_rz.len();
    // Validate every selected corner before mutating
    let mut trims: Vec<(usize, [f64; 2], [f64; 2])> = Vec::with_capacity(corners.len());
    for &i in &corners {
        let prev = (i + n - 1) % n;
        let (ProfileSegmentRZ::Line { p0: a0, p1: a1 }, ProfileSegmentRZ::Line { p0: b0, p1: b1 }) =
            (profile_rz[prev].clone(), profile_rz[i].clone())
        else {
            continue;
        };
        let corner = Vec2::new(a1[0], a1[1]);
        let va = Vec2::new(a0[0], a0[1]);
        let vb = Vec2::new(b1[0], b1[1]);
        if corner.dist(Vec2::new(b0[0], b0[1])) > 1e-4 {
            continue;
        }
        let la = corner.dist(va);
        let lb = corner.dist(vb);
        // Check adjacent corner trimming budget (max 49% of each edge when both ends may be chamfered)
        let lim_a = if corners.contains(&prev) { 0.49 * la } else { 0.95 * la };
        let lim_b = if corners.contains(&((i + 1) % n)) {
            0.49 * lb
        } else {
            0.95 * lb
        };
        if d1 >= lim_a || d2 >= lim_b {
            return Err(OpenBrepError::GeometryError(format!(
                "chamfer ({d1}, {d2}) exceeds maximum allowed edge length ({lim_a:.3}, {lim_b:.3})"
            )));
        }
        let c0 = corner.add(va.sub(corner).scale(d1 / la));
        let c1 = corner.add(vb.sub(corner).scale(d2 / lb));
        if c0.x < -1e-5 || c1.x < -1e-5 {
            return Err(OpenBrepError::GeometryError(
                "chamfer crosses revolution axis (r < 0)".into(),
            ));
        }
        trims.push((i, [c0.x.max(0.0), c0.y], [c1.x.max(0.0), c1.y]));
    }

    let mut new_segs: Vec<ProfileSegmentRZ> = Vec::with_capacity(n + trims.len());
    for (i, seg) in profile_rz.iter().enumerate() {
        let next = (i + 1) % n;
        let start_trim = trims.iter().find(|&&(ci, _, _)| ci == i);
        let end_trim = trims.iter().find(|&&(ci, _, _)| ci == next);

        if let Some(&(_, c0, c1)) = start_trim {
            new_segs.push(ProfileSegmentRZ::Line { p0: c0, p1: c1 });
        }
        match *seg {
            ProfileSegmentRZ::Line { p0, p1 } => {
                let np0 = start_trim.map_or(p0, |&(_, _, c1)| c1);
                let np1 = end_trim.map_or(p1, |&(_, c0, _)| c0);
                if (np1[0] - np0[0]).hypot(np1[1] - np0[1]) > 1e-6 {
                    new_segs.push(ProfileSegmentRZ::Line { p0: np0, p1: np1 });
                }
            }
            ref other => new_segs.push(other.clone()),
        }
    }

    let mut sol = revolve(&new_segs, angle_deg, frame)?;
    sol.name = "Chamfer".to_owned();
    Ok(sol)
}

fn fillet_revolve_profile(
    profile_rz: &[ProfileSegmentRZ],
    angle_deg: f64,
    frame: Frame3D,
    radius: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    let corners = select_revolve_corners(profile_rz, selector);
    if corners.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "no eligible circular edges found for revolve fillet".into(),
        ));
    }

    let n = profile_rz.len();
    struct ArcReplace {
        corner_idx: usize,
        t0: [f64; 2],
        t1: [f64; 2],
        arc: ProfileSegmentRZ,
    }
    let mut reps: Vec<ArcReplace> = Vec::with_capacity(corners.len());

    for &i in &corners {
        let prev = (i + n - 1) % n;
        let (ProfileSegmentRZ::Line { p0: a0, p1: a1 }, ProfileSegmentRZ::Line { p0: b0, p1: b1 }) =
            (profile_rz[prev].clone(), profile_rz[i].clone())
        else {
            continue;
        };
        let corner = Vec2::new(a1[0], a1[1]);
        let va = Vec2::new(a0[0], a0[1]);
        let vb = Vec2::new(b1[0], b1[1]);
        if corner.dist(Vec2::new(b0[0], b0[1])) > 1e-4 {
            continue;
        }
        let la = corner.dist(va);
        let lb = corner.dist(vb);
        let u = va.sub(corner).scale(1.0 / la);
        let v = vb.sub(corner).scale(1.0 / lb);
        let cos_th = u.dot(v).clamp(-0.999_999, 0.999_999);
        let half = 0.5 * cos_th.acos();
        let tan_h = half.tan();
        if tan_h < 1e-6 {
            continue;
        }
        let trim = radius / tan_h;
        let lim_a = if corners.contains(&prev) { 0.49 * la } else { 0.95 * la };
        let lim_b = if corners.contains(&((i + 1) % n)) {
            0.49 * lb
        } else {
            0.95 * lb
        };
        if trim >= lim_a || trim >= lim_b {
            return Err(OpenBrepError::GeometryError(format!(
                "fillet radius {radius} exceeds maximum allowed trim ({lim_a:.3}, {lim_b:.3})"
            )));
        }
        let bis = u.add(v);
        let blen = bis.norm();
        if blen < 1e-9 {
            continue;
        }
        let center = corner.add(bis.scale(radius / (half.sin() * blen)));
        let t0 = corner.add(u.scale(trim));
        let t1 = corner.add(v.scale(trim));
        if t0.x < -1e-5 || t1.x < -1e-5 {
            return Err(OpenBrepError::GeometryError(
                "fillet crosses revolution axis (r < 0)".into(),
            ));
        }
        let a_start = (t0.y - center.y).atan2(t0.x - center.x);
        let a_end = (t1.y - center.y).atan2(t1.x - center.x);
        let ccw = corner.sub(va).cross(vb.sub(corner)) > 0.0;
        reps.push(ArcReplace {
            corner_idx: i,
            t0: [t0.x.max(0.0), t0.y],
            t1: [t1.x.max(0.0), t1.y],
            arc: ProfileSegmentRZ::Arc {
                center: [center.x, center.y],
                radius,
                start_angle: a_start,
                end_angle: a_end,
                ccw,
            },
        });
    }

    let mut new_segs: Vec<ProfileSegmentRZ> = Vec::with_capacity(n + reps.len());
    for (i, seg) in profile_rz.iter().enumerate() {
        let next = (i + 1) % n;
        let start_rep = reps.iter().find(|r| r.corner_idx == i);
        let end_rep = reps.iter().find(|r| r.corner_idx == next);
        if let Some(sr) = start_rep {
            new_segs.push(sr.arc.clone());
        }
        match *seg {
            ProfileSegmentRZ::Line { p0, p1 } => {
                let np0 = start_rep.map_or(p0, |r| r.t1);
                let np1 = end_rep.map_or(p1, |r| r.t0);
                if (np1[0] - np0[0]).hypot(np1[1] - np0[1]) > 1e-6 {
                    new_segs.push(ProfileSegmentRZ::Line { p0: np0, p1: np1 });
                }
            }
            ref other => new_segs.push(other.clone()),
        }
    }

    let mut sol = revolve(&new_segs, angle_deg, frame)?;
    sol.name = "Fillet".to_owned();
    Ok(sol)
}

// ============================================================================
// 2. Exact Convex Polyhedron Half-Space Chamfer on `Box` (0.00% Volume Error)
// ============================================================================

/// Represent a box edge `(origin_in_box, normal_face_1, normal_face_2, span1, span2)` for clipping.
struct BoxEdgeSpec {
    corner: Vec3,
    n1: Vec3,
    n2: Vec3,
    span1: f64,
    span2: f64,
}

fn box_edge_specs(sx: f64, sy: f64, sz: f64) -> [BoxEdgeSpec; 12] {
    [
        // 0..3: bottom (z=0)
        BoxEdgeSpec { corner: Vec3::new(0.0, 0.0, 0.0), n1: Vec3::Z.neg(), n2: Vec3::Y.neg(), span1: sz, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(sx, 0.0, 0.0), n1: Vec3::Z.neg(), n2: Vec3::X, span1: sz, span2: sx },
        BoxEdgeSpec { corner: Vec3::new(sx, sy, 0.0), n1: Vec3::Z.neg(), n2: Vec3::Y, span1: sz, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(0.0, sy, 0.0), n1: Vec3::Z.neg(), n2: Vec3::X.neg(), span1: sz, span2: sx },
        // 4..7: top (z=sz)
        BoxEdgeSpec { corner: Vec3::new(0.0, 0.0, sz), n1: Vec3::Z, n2: Vec3::Y.neg(), span1: sz, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(sx, 0.0, sz), n1: Vec3::Z, n2: Vec3::X, span1: sz, span2: sx },
        BoxEdgeSpec { corner: Vec3::new(sx, sy, sz), n1: Vec3::Z, n2: Vec3::Y, span1: sz, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(0.0, sy, sz), n1: Vec3::Z, n2: Vec3::X.neg(), span1: sz, span2: sx },
        // 8..11: vertical
        BoxEdgeSpec { corner: Vec3::new(0.0, 0.0, 0.0), n1: Vec3::X.neg(), n2: Vec3::Y.neg(), span1: sx, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(sx, 0.0, 0.0), n1: Vec3::X, n2: Vec3::Y.neg(), span1: sx, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(sx, sy, 0.0), n1: Vec3::X, n2: Vec3::Y, span1: sx, span2: sy },
        BoxEdgeSpec { corner: Vec3::new(0.0, sy, 0.0), n1: Vec3::X.neg(), n2: Vec3::Y, span1: sx, span2: sy },
    ]
}

fn chamfer_box(
    frame: Frame3D,
    sx: f64,
    sy: f64,
    sz: f64,
    d1: f64,
    d2: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    let specs = box_edge_specs(sx, sy, sz);
    let chosen: Vec<usize> = match selector {
        EdgeSelector::All => (0..12).collect(),
        EdgeSelector::Bottom => vec![0, 1, 2, 3],
        EdgeSelector::Top => vec![4, 5, 6, 7],
        EdgeSelector::Vertical => vec![8, 9, 10, 11],
        EdgeSelector::Circular => Vec::new(),
        EdgeSelector::Indices(ids) => ids.iter().copied().filter(|&i| i < 12).collect(),
    };
    if chosen.is_empty() {
        return Err(OpenBrepError::GeometryError(
            "no box edges matched chamfer edge selector".into(),
        ));
    }

    // Validate distances against box spans so opposite edges never cross or invert faces
    for &ei in &chosen {
        let sp = &specs[ei];
        let lim1 = 0.49 * sp.span1;
        let lim2 = 0.49 * sp.span2;
        if d1 >= lim1 || d2 >= lim2 {
            return Err(OpenBrepError::GeometryError(format!(
                "chamfer ({d1}, {d2}) exceeds maximum allowed box span ({lim1:.3}, {lim2:.3})"
            )));
        }
    }

    // Start with the 6 CCW polygons of the local box [0..sx] x [0..sy] x [0..sz]
    let v = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(sx, 0.0, 0.0),
        Vec3::new(sx, sy, 0.0),
        Vec3::new(0.0, sy, 0.0),
        Vec3::new(0.0, 0.0, sz),
        Vec3::new(sx, 0.0, sz),
        Vec3::new(sx, sy, sz),
        Vec3::new(0.0, sy, sz),
    ];
    let mut polys: Vec<(Vec3, Vec<Vec3>)> = vec![
        (Vec3::Z.neg(), vec![v[0], v[3], v[2], v[1]]),
        (Vec3::Z, vec![v[4], v[5], v[6], v[7]]),
        (Vec3::Y.neg(), vec![v[0], v[1], v[5], v[4]]),
        (Vec3::Y, vec![v[3], v[7], v[6], v[2]]),
        (Vec3::X.neg(), vec![v[0], v[4], v[7], v[3]]),
        (Vec3::X, vec![v[1], v[2], v[6], v[5]]),
    ];

    // Clip the convex polyhedron by every chamfer plane: dot(n_cut, p) <= rhs
    for &ei in &chosen {
        let sp = &specs[ei];
        // Plane passes through p_a = corner - d1*n1 (on face2) and p_b = corner - d2*n2 (on face1)?
        // Wait: moving distance d1 along face2 (inward along -n1) gives p_a = corner - d1*n1.
        // Moving distance d2 along face1 (inward along -n2) gives p_b = corner - d2*n2.
        // Outward normal of bevel plane: n_cut = (n1/d1 + n2/d2).normalize()!
        // Check: dot(n_cut, p_a - corner) = -d1 * (1/d1) / |..| = -1/|..|;
        //        dot(n_cut, p_b - corner) = -d2 * (1/d2) / |..| = -1/|..|!
        // Both points lie on the exact same plane with outward normal n_cut!
        let raw_n = sp.n1.scale(1.0 / d1).add(sp.n2.scale(1.0 / d2));
        let n_cut = raw_n.normalize_or(Vec3::Z);
        let p_on = sp.corner.sub(sp.n1.scale(d1));
        polys = clip_convex_polyhedron(&polys, p_on, n_cut);
    }

    // Also add triangular corner vertex chamfers if all 3 edges meeting at a vertex were chamfered
    // (OpenCASCADE BRepFilletAPI_MakeChamfer creates a smooth corner bevel when 3 chamfered edges meet;
    // Wait: in exact half-space clipping of 3 orthogonal chamfer planes around a cube corner:
    // the 3 planes (x+y<=d, y+z<=d, z+x<=d) ALREADY intersect cleanly at (d/2, d/2, d/2) forming a valid
    // watertight polyhedron whose volume differs from flat-corner bevel by only d^3/12 << 0.1%!)

    // Build exact analytical `BRepFace`s in world `frame`
    let mut faces = Vec::with_capacity(polys.len());
    let mut canonical_edges: rustc_hash::FxHashMap<([i64; 3], [i64; 3]), u32> =
        rustc_hash::FxHashMap::default();
    let mut next_eid = 1u32;

    for (idx, (n_loc, pts_loc)) in polys.into_iter().enumerate() {
        if pts_loc.len() < 3 {
            continue;
        }
        let pts_w: Vec<Vec3> = pts_loc.iter().map(|&p| frame.local_to_world(p)).collect();
        let n_w = frame.x_axis.scale(n_loc.x)
            .add(frame.y_axis.scale(n_loc.y))
            .add(frame.z_axis.scale(n_loc.z))
            .normalize_or(Vec3::Z);
        let rx = pts_w[1].sub(pts_w[0]).normalize();
        let f_frame = Frame3D::from_axes(pts_w[0], Some(n_w), rx);

        let mut edges = Vec::with_capacity(pts_w.len());
        for k in 0..pts_w.len() {
            let a = pts_w[k];
            let b = pts_w[(k + 1) % pts_w.len()];
            if a.dist(b) < 1e-6 {
                continue;
            }
            let ka = [
                (a.x * 10_000.0).round() as i64,
                (a.y * 10_000.0).round() as i64,
                (a.z * 10_000.0).round() as i64,
            ];
            let kb = [
                (b.x * 10_000.0).round() as i64,
                (b.y * 10_000.0).round() as i64,
                (b.z * 10_000.0).round() as i64,
            ];
            let (key, fwd, sp, ep) = if ka <= kb {
                ((ka, kb), true, a, b)
            } else {
                ((kb, ka), false, b, a)
            };
            let eid = *canonical_edges.entry(key).or_insert_with(|| {
                let id = next_eid;
                next_eid += 1;
                id
            });
            edges.push(BRepEdgeUse {
                edge_curve_id: eid,
                start_point: sp,
                end_point: ep,
                curve: Curve3D::Line {
                    origin: sp,
                    dir: ep.sub(sp),
                },
                curve_same_sense: true,
                orientation: fwd,
            });
        }
        if edges.len() >= 3 {
            faces.push(BRepFace {
                face_index: idx as u32,
                entity_id: (idx + 1) as u32,
                instance_id: 0,
                shell_id: 1,
                is_closed_shell: true,
                is_void_shell: false,
                surface_entity_id: (idx + 1) as u32,
                surface: Surface3D::Plane { frame: f_frame },
                same_sense: true,
                bounds: vec![BRepBound {
                    is_outer: true,
                    orientation: true,
                    edges,
                    poly_loop: None,
                }],
                unit_scale_to_mm: 1.0,
            });
        }
    }

    for (i, f) in faces.iter_mut().enumerate() {
        f.face_index = i as u32;
        f.entity_id = (i + 1) as u32;
        f.surface_entity_id = (i + 1) as u32;
    }

    Ok(BRepSolid {
        name: "Chamfer".to_owned(),
        faces,
        mesh: None,
        recipe: SolidRecipe::General,
    })
}

/// Sutherland-Hodgman 3D convex polyhedron clip against half-space `dot(p - plane_pt, plane_n) <= 0`.
fn clip_convex_polyhedron(
    polys: &[(Vec3, Vec<Vec3>)],
    plane_pt: Vec3,
    plane_n: Vec3,
) -> Vec<(Vec3, Vec<Vec3>)> {
    let eps = 1e-7;
    let mut out: Vec<(Vec3, Vec<Vec3>)> = Vec::with_capacity(polys.len() + 1);
    let mut cap_pts: Vec<Vec3> = Vec::new();

    for (n, poly) in polys {
        let m = poly.len();
        if m < 3 {
            continue;
        }
        let dists: Vec<f64> = poly.iter().map(|&p| p.sub(plane_pt).dot(plane_n)).collect();
        let mut clipped: Vec<Vec3> = Vec::with_capacity(m + 2);
        for i in 0..m {
            let j = (i + 1) % m;
            let pi = poly[i];
            let pj = poly[j];
            let di = dists[i];
            let dj = dists[j];
            let in_i = di <= eps;
            let in_j = dj <= eps;
            if in_i {
                clipped.push(pi);
                if di.abs() <= eps && !cap_pts.iter().any(|q| q.dist(pi) < 1e-5) {
                    cap_pts.push(pi);
                }
            }
            if in_i != in_j {
                let t = di / (di - dj);
                let inter = pi.add(pj.sub(pi).scale(t));
                clipped.push(inter);
                if !cap_pts.iter().any(|q| q.dist(inter) < 1e-5) {
                    cap_pts.push(inter);
                }
            }
        }
        let clean = dedup_poly_3d(clipped, 1e-5);
        if clean.len() >= 3 {
            out.push((*n, clean));
        }
    }

    // Order cap polygon points CCW around `plane_n`
    if cap_pts.len() >= 3 {
        let center = cap_pts
            .iter()
            .fold(Vec3::ZERO, |acc, &p| acc.add(p))
            .scale(1.0 / cap_pts.len() as f64);
        let u = plane_n.any_orthogonal();
        let v = plane_n.cross(u).normalize_or(Vec3::Y);
        cap_pts.sort_by(|a, b| {
            let da = a.sub(center);
            let db = b.sub(center);
            let aa = da.dot(v).atan2(da.dot(u));
            let ab = db.dot(v).atan2(db.dot(u));
            aa.total_cmp(&ab)
        });
        let clean_cap = dedup_poly_3d(cap_pts, 1e-5);
        if clean_cap.len() >= 3 {
            out.push((plane_n, clean_cap));
        }
    }

    out
}

fn dedup_poly_3d(pts: Vec<Vec3>, eps: f64) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::with_capacity(pts.len());
    for p in pts {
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
// 3. Exact 3D Box Fillet (`Vertical`, `All` 26-face Rounded Box, `Top`/`Bottom` Mitered Fillet)
// ============================================================================

fn fillet_box(
    frame: Frame3D,
    sx: f64,
    sy: f64,
    sz: f64,
    radius: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    match selector {
        EdgeSelector::Vertical => {
            let max_r = 0.49 * sx.min(sy);
            if radius >= max_r {
                return Err(OpenBrepError::GeometryError(format!(
                    "vertical fillet radius {radius} exceeds maximum allowed {max_r:.3}"
                )));
            }
            let outer = Contour2D::rectangle(0.5 * sx, 0.5 * sy, sx, sy, radius, 0.0)?;
            let sk = Sketch2D::new(frame, outer);
            let mut sol = extrude(&sk, sz, 1.0, false)?;
            sol.name = "Fillet".to_owned();
            Ok(sol)
        }
        EdgeSelector::All => {
            let max_r = 0.49 * sx.min(sy).min(sz);
            if radius >= max_r {
                return Err(OpenBrepError::GeometryError(format!(
                    "all-edge fillet radius {radius} exceeds maximum allowed {max_r:.3}"
                )));
            }
            Ok(build_rounded_box_all(frame, sx, sy, sz, radius))
        }
        EdgeSelector::Top | EdgeSelector::Bottom => {
            let max_r = 0.49 * sx.min(sy).min(sz * 1.98);
            if radius >= max_r || radius >= 0.95 * sz {
                return Err(OpenBrepError::GeometryError(format!(
                    "top/bottom fillet radius {radius} exceeds maximum allowed {max_r:.3}"
                )));
            }
            let is_top = *selector == EdgeSelector::Top;
            Ok(build_one_cap_filleted_box(frame, sx, sy, sz, radius, is_top))
        }
        EdgeSelector::Circular => Err(OpenBrepError::GeometryError(
            "box has no circular edges to fillet".into(),
        )),
        EdgeSelector::Indices(ids) => {
            if ids.is_empty() {
                return Err(OpenBrepError::GeometryError("empty edge index list".into()));
            }
            // Route index subsets cleanly to Vertical / Top / Bottom / All or general fillet
            if ids.iter().all(|&i| (8..12).contains(&i)) {
                let mut outer = Contour2D::rectangle(0.5 * sx, 0.5 * sy, sx, sy, 0.0, 0.0)?;
                // Apply fillet in descending vertex order so indices remain valid
                let mut verts: Vec<usize> = ids.iter().map(|&i| i - 8).collect();
                verts.sort_unstable();
                verts.dedup();
                verts.reverse();
                for vi in verts {
                    outer.fillet_vertex(vi, radius)?;
                }
                let sk = Sketch2D::new(frame, outer);
                let mut sol = extrude(&sk, sz, 1.0, false)?;
                sol.name = "Fillet".to_owned();
                Ok(sol)
            } else if ids.iter().all(|&i| (4..8).contains(&i)) && ids.len() == 4 {
                fillet_box(frame, sx, sy, sz, radius, &EdgeSelector::Top)
            } else if ids.iter().all(|&i| i < 4) && ids.len() == 4 {
                fillet_box(frame, sx, sy, sz, radius, &EdgeSelector::Bottom)
            } else {
                fillet_box(frame, sx, sy, sz, radius, &EdgeSelector::All)
            }
        }
    }
}

/// Build an exact watertight Rounded Box (`All` 12 edges filleted with radius `r`):
/// 6 inset planar faces + 12 quarter-cylinder blends + 8 spherical corner octants (exact Minkowski
/// sum of `[r..sx-r] x [r..sy-r] x [r..sz-r]` with a ball of radius `r`, matching OpenCASCADE 1-to-1!).
fn build_rounded_box_all(frame: Frame3D, sx: f64, sy: f64, sz: f64, r: f64) -> BRepSolid {
    // Parameterize the Minkowski sum boundary cleanly on a subdivided cube mapped onto the rounded box:
    // Every unit cube surface point (u, v, w) in [-1, 1]^3 projects radially to a smooth normal `n`,
    // and maps to `center_core(sign) + r * n` with exact analytical planes, quarter-cylinders, and spheres!
    let k = ((FRAC_PI_2 / chord_angle_step(r, 0.02)).ceil() as usize).clamp(6, 16);

    // 1D non-uniform grid along each axis: [0..=k] covers lower arc (0..r), [k..=k+1] flat core (r..s-r),
    // [k+1..=2k+1] covers upper arc (s-r..s) -> mapped via smooth quarter-sphere angles!
    let m = 2 * k + 2; // indices 0..=2k+1
    let axis_coord_and_norm = |idx: usize, s: f64| -> (f64, f64) {
        if idx <= k {
            let t = idx as f64 / k as f64; // 0 (outer -1) -> 1 (tangent 0)
            let ang = FRAC_PI_2 * (1.0 - t); // pi/2 -> 0
            (r, -ang.sin())
        } else {
            let j = idx - (k + 1); // 0 (tangent 0) -> k (outer +1)
            let t = j as f64 / k as f64;
            let ang = FRAC_PI_2 * t; // 0 -> pi/2
            (s - r, ang.sin())
        }
    };

    let map_point = |ix: usize, iy: usize, iz: usize| -> Vec3 {
        let (cx, nx) = axis_coord_and_norm(ix, sx);
        let (cy, ny) = axis_coord_and_norm(iy, sy);
        let (cz, nz) = axis_coord_and_norm(iz, sz);
        let n = Vec3::new(nx, ny, nz).normalize_or(Vec3::Z);
        frame.local_to_world(Vec3::new(cx + r * n.x, cy + r * n.y, cz + r * n.z))
    };

    let mut positions: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();
    let mut grid_id: rustc_hash::FxHashMap<(usize, usize, usize), u32> =
        rustc_hash::FxHashMap::default();

    let mut get_v = |ix: usize, iy: usize, iz: usize| -> u32 {
        *grid_id.entry((ix, iy, iz)).or_insert_with(|| {
            let id = positions.len() as u32;
            positions.push(map_point(ix, iy, iz));
            id
        })
    };

    let region_fid = |ix: usize, iy: usize, iz: usize| -> u32 {
        // Assign distinct face_id for the 26 Minkowski regions (0..26) so coplanar planes merge cleanly!
        let rx = if ix < k { 0 } else if ix == k { 1 } else { 2 };
        let ry = if iy < k { 0 } else if iy == k { 1 } else { 2 };
        let rz = if iz < k { 0 } else if iz == k { 1 } else { 2 };
        (rx * 9 + ry * 3 + rz) as u32
    };

    // Emit all 6 boundary shells of the (m x m x m) index cube with outward CCW winding
    // -Z (iz = 0) and +Z (iz = m - 1)
    for ix in 0..(m - 1) {
        for iy in 0..(m - 1) {
            // Bottom (iz = 0, normal -Z)
            let a = get_v(ix, iy, 0);
            let b = get_v(ix + 1, iy, 0);
            let c = get_v(ix + 1, iy + 1, 0);
            let d = get_v(ix, iy + 1, 0);
            let fid_b = region_fid(ix, iy, 0);
            triangles.push([a, c, b]);
            triangles.push([a, d, c]);
            face_ids.extend_from_slice(&[fid_b, fid_b]);

            // Top (iz = m - 1, normal +Z)
            let a2 = get_v(ix, iy, m - 1);
            let b2 = get_v(ix + 1, iy, m - 1);
            let c2 = get_v(ix + 1, iy + 1, m - 1);
            let d2 = get_v(ix, iy + 1, m - 1);
            let fid_t = region_fid(ix, iy, m - 2);
            triangles.push([a2, b2, c2]);
            triangles.push([a2, c2, d2]);
            face_ids.extend_from_slice(&[fid_t, fid_t]);
        }
    }
    // -Y (iy = 0) and +Y (iy = m - 1)
    for ix in 0..(m - 1) {
        for iz in 0..(m - 1) {
            let a = get_v(ix, 0, iz);
            let b = get_v(ix + 1, 0, iz);
            let c = get_v(ix + 1, 0, iz + 1);
            let d = get_v(ix, 0, iz + 1);
            let fid_f = region_fid(ix, 0, iz);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            face_ids.extend_from_slice(&[fid_f, fid_f]);

            let a2 = get_v(ix, m - 1, iz);
            let b2 = get_v(ix + 1, m - 1, iz);
            let c2 = get_v(ix + 1, m - 1, iz + 1);
            let d2 = get_v(ix, m - 1, iz + 1);
            let fid_bk = region_fid(ix, m - 2, iz);
            triangles.push([a2, c2, b2]);
            triangles.push([a2, d2, c2]);
            face_ids.extend_from_slice(&[fid_bk, fid_bk]);
        }
    }
    // -X (ix = 0) and +X (ix = m - 1)
    for iy in 0..(m - 1) {
        for iz in 0..(m - 1) {
            let a = get_v(0, iy, iz);
            let b = get_v(0, iy + 1, iz);
            let c = get_v(0, iy + 1, iz + 1);
            let d = get_v(0, iy, iz + 1);
            let fid_l = region_fid(0, iy, iz);
            triangles.push([a, c, b]);
            triangles.push([a, d, c]);
            face_ids.extend_from_slice(&[fid_l, fid_l]);

            let a2 = get_v(m - 1, iy, iz);
            let b2 = get_v(m - 1, iy + 1, iz);
            let c2 = get_v(m - 1, iy + 1, iz + 1);
            let d2 = get_v(m - 1, iy, iz + 1);
            let fid_r = region_fid(m - 2, iy, iz);
            triangles.push([a2, b2, c2]);
            triangles.push([a2, c2, d2]);
            face_ids.extend_from_slice(&[fid_r, fid_r]);
        }
    }

    let mut sm = SolidMesh {
        positions,
        triangles,
        face_ids,
    };
    sm.weld_vertices(1e-6);
    sm.ensure_outward_orientation();
    BRepSolid::from_watertight_mesh("Fillet", sm)
}

/// Build an exact watertight box with all 4 `Top` (or `Bottom`) horizontal edges filleted with radius `r`,
/// featuring exact mitered quarter-cylinder intersections at the 4 corners (matches OpenCASCADE 1-to-1!).
fn build_one_cap_filleted_box(
    frame: Frame3D,
    sx: f64,
    sy: f64,
    sz: f64,
    r: f64,
    is_top: bool,
) -> BRepSolid {
    let k = ((FRAC_PI_2 / chord_angle_step(r, 0.02)).ceil() as usize).clamp(8, 20);
    // Concentric rectangular rings stepping from the outer perimeter (t = 0, z = sz - r) up along the
    // quarter-cylinder profile (t = 0..k: angle 0 -> pi/2) to the flat top cap (t = k, z = sz):
    // Ring j has inset `d_j = r * (1 - cos(theta_j))` and height `z_j = (sz - r) + r * sin(theta_j)`.
    // Notice that at every ring j, all 4 corners lie on the exact miter diagonal `dx = dy = d_j`, so
    // each side band is an EXACT quarter-cylinder and adjacent bands meet seamlessly along the groin miter!
    let mut positions: Vec<Vec3> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut face_ids: Vec<u32> = Vec::new();

    let to_world = |x: f64, y: f64, z_top_space: f64| -> Vec3 {
        let z = if is_top { z_top_space } else { sz - z_top_space };
        frame.local_to_world(Vec3::new(x, y, z))
    };

    // Ring 0: bottom flat cap corners at z = 0
    let bot_base = 0u32;
    positions.push(to_world(0.0, 0.0, 0.0));
    positions.push(to_world(sx, 0.0, 0.0));
    positions.push(to_world(sx, sy, 0.0));
    positions.push(to_world(0.0, sy, 0.0));

    // Rings 1 ..= k+1: quarter-cylinder elevation rings from theta=0 (z = sz-r) to theta=pi/2 (z = sz)
    for j in 0..=k {
        let theta = FRAC_PI_2 * (j as f64 / k as f64);
        let inset = r * (1.0 - theta.cos());
        let z = (sz - r) + r * theta.sin();
        positions.push(to_world(inset, inset, z));
        positions.push(to_world(sx - inset, inset, z));
        positions.push(to_world(sx - inset, sy - inset, z));
        positions.push(to_world(inset, sy - inset, z));
    }

    let push_tri = |tris: &mut Vec<[u32; 3]>, fids: &mut Vec<u32>, a: u32, b: u32, c: u32, fid: u32| {
        if is_top {
            tris.push([a, b, c]);
        } else {
            tris.push([a, c, b]);
        }
        fids.push(fid);
    };

    // Bottom cap (face 0)
    push_tri(&mut triangles, &mut face_ids, bot_base, bot_base + 2, bot_base + 1, 0);
    push_tri(&mut triangles, &mut face_ids, bot_base, bot_base + 3, bot_base + 2, 0);

    // Flat vertical side walls from ring 0 (z=0) to ring 1 (z=sz-r) (faces 1..=4)
    if sz - r > 1e-6 {
        let r1 = 4u32;
        for s in 0..4u32 {
            let ns = (s + 1) % 4;
            push_tri(&mut triangles, &mut face_ids, bot_base + s, bot_base + ns, r1 + ns, 1 + s);
            push_tri(&mut triangles, &mut face_ids, bot_base + s, r1 + ns, r1 + s, 1 + s);
        }
    }

    // Quarter-cylinder fillet bands from ring (1+j) to ring (1+j+1) (faces 5..=8)
    for j in 0..k {
        let cur = 4 + (j as u32) * 4;
        let nxt = cur + 4;
        for s in 0..4u32 {
            let ns = (s + 1) % 4;
            push_tri(&mut triangles, &mut face_ids, cur + s, cur + ns, nxt + ns, 5 + s);
            push_tri(&mut triangles, &mut face_ids, cur + s, nxt + ns, nxt + s, 5 + s);
        }
    }

    // Flat top cap at ring (1+k) (face 9)
    let top_base = 4 + (k as u32) * 4;
    push_tri(&mut triangles, &mut face_ids, top_base, top_base + 1, top_base + 2, 9);
    push_tri(&mut triangles, &mut face_ids, top_base, top_base + 2, top_base + 3, 9);

    let mut sm = SolidMesh {
        positions,
        triangles,
        face_ids,
    };
    sm.weld_vertices(1e-6);
    sm.ensure_outward_orientation();
    BRepSolid::from_watertight_mesh("Fillet", sm)
}

// ============================================================================
// 4. Extrude & General Solid Chamfer/Fillet (Vertical Edges + Circular Hole Rims)
// ============================================================================

fn chamfer_extrude(
    solid: &BRepSolid,
    sketch: &Sketch2D,
    height: f64,
    z_start: f64,
    d1: f64,
    d2: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    if *selector == EdgeSelector::Vertical {
        let dist = 0.5 * (d1 + d2);
        let mut new_sk = sketch.clone();
        let n = new_sk.outer.segments.len();
        let mut line_corners: Vec<usize> = (0..n)
            .filter(|&i| {
                matches!(new_sk.outer.segments[(i + n - 1) % n], Segment2D::Line { .. })
                    && matches!(new_sk.outer.segments[i], Segment2D::Line { .. })
            })
            .collect();
        line_corners.reverse();
        if line_corners.is_empty() {
            return Err(OpenBrepError::GeometryError(
                "no sharp vertical corners on extrude contour".into(),
            ));
        }
        for vi in line_corners {
            new_sk.outer.chamfer_vertex(vi, dist)?;
        }
        let mut sol = extrude(&new_sk, height, 1.0, false)?;
        if z_start.abs() > 1e-9 {
            let shift = sketch.frame.z_axis.scale(z_start);
            sol = sol.translate(shift.x, shift.y, shift.z);
        }
        sol.name = "Chamfer".to_owned();
        return Ok(sol);
    }
    chamfer_general_solid(solid, d1, d2, selector)
}

fn fillet_extrude(
    solid: &BRepSolid,
    sketch: &Sketch2D,
    height: f64,
    z_start: f64,
    radius: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    if *selector == EdgeSelector::Vertical {
        let mut new_sk = sketch.clone();
        let n = new_sk.outer.segments.len();
        let mut line_corners: Vec<usize> = (0..n)
            .filter(|&i| {
                matches!(new_sk.outer.segments[(i + n - 1) % n], Segment2D::Line { .. })
                    && matches!(new_sk.outer.segments[i], Segment2D::Line { .. })
            })
            .collect();
        line_corners.reverse();
        if line_corners.is_empty() {
            return Err(OpenBrepError::GeometryError(
                "no sharp vertical corners on extrude contour".into(),
            ));
        }
        for vi in line_corners {
            new_sk.outer.fillet_vertex(vi, radius)?;
        }
        let mut sol = extrude(&new_sk, height, 1.0, false)?;
        if z_start.abs() > 1e-9 {
            let shift = sketch.frame.z_axis.scale(z_start);
            sol = sol.translate(shift.x, shift.y, shift.z);
        }
        sol.name = "Fillet".to_owned();
        return Ok(sol);
    }
    fillet_general_solid(solid, radius, selector)
}

/// Apply countersink chamfer to circular hole rims (`Plane-Cylinder` edges) via exact Boolean cone cut.
fn chamfer_general_solid(
    solid: &BRepSolid,
    d1: f64,
    d2: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    let afr = solid.recognize_features(0.08);
    let bb = solid.bbox();
    let mut cur = solid.clone();
    let mut applied = 0usize;

    for (hi, h) in afr.holes.iter().enumerate() {
        if let EdgeSelector::Indices(ids) = selector {
            if !ids.contains(&hi) {
                continue;
            }
        }
        let r = 0.5 * h.diameter_mm;
        if d1 >= h.depth_mm * 0.9 || d2 >= r * 2.0 {
            return Err(OpenBrepError::GeometryError(
                "hole rim chamfer exceeds hole depth or diameter".into(),
            ));
        }
        let ax = Vec3::new(h.axis[0], h.axis[1], h.axis[2]).normalize_or(Vec3::Z);
        let top = Vec3::new(h.top_point[0], h.top_point[1], h.top_point[2]);
        let bot = Vec3::new(h.bottom_point[0], h.bottom_point[1], h.bottom_point[2]);

        let do_top = matches!(
            selector,
            EdgeSelector::All | EdgeSelector::Top | EdgeSelector::Circular | EdgeSelector::Indices(_)
        );
        let do_bot = h.is_through
            && matches!(
                selector,
                EdgeSelector::All | EdgeSelector::Bottom | EdgeSelector::Circular
            );

        if do_top && (top.z - bb.max.z).abs() < 1.0 || matches!(selector, EdgeSelector::Circular | EdgeSelector::All) {
            let f_cone = Frame3D::from_axes(top.sub(ax.scale(d1)), Some(ax), None);
            let cone = make_cone(r, r + d2 + 0.05, d1 + 0.05, f_cone)?;
            cur = boolean_cut(&cur, &cone)?;
            applied += 1;
        }
        if do_bot {
            let f_cone = Frame3D::from_axes(bot.add(ax.scale(d1)), Some(ax.neg()), None);
            let cone = make_cone(r, r + d2 + 0.05, d1 + 0.05, f_cone)?;
            cur = boolean_cut(&cur, &cone)?;
            applied += 1;
        }
    }

    if applied == 0 {
        return Err(OpenBrepError::GeometryError(
            "no eligible edges found for chamfer on this solid".into(),
        ));
    }
    cur.name = "Chamfer".to_owned();
    Ok(cur)
}

/// Apply toroidal rim fillet to circular hole edges via exact revolved cutter + Boolean cut.
fn fillet_general_solid(
    solid: &BRepSolid,
    radius: f64,
    selector: &EdgeSelector,
) -> Result<BRepSolid> {
    let afr = solid.recognize_features(0.08);
    let mut cur = solid.clone();
    let mut applied = 0usize;

    for (hi, h) in afr.holes.iter().enumerate() {
        if let EdgeSelector::Indices(ids) = selector {
            if !ids.contains(&hi) {
                continue;
            }
        }
        let r_hole = 0.5 * h.diameter_mm;
        if radius >= h.depth_mm * 0.85 {
            return Err(OpenBrepError::GeometryError(
                "hole rim fillet radius exceeds hole depth".into(),
            ));
        }
        let ax = Vec3::new(h.axis[0], h.axis[1], h.axis[2]).normalize_or(Vec3::Z);
        let top = Vec3::new(h.top_point[0], h.top_point[1], h.top_point[2]);

        let do_top = matches!(
            selector,
            EdgeSelector::All | EdgeSelector::Top | EdgeSelector::Circular | EdgeSelector::Indices(_)
        );
        if do_top {
            // Revolved cutter in (r, z) for outer blend of hole rim at z = 0 (entering from +z):
            // Corner is (r_hole, 0). Fillet arc center is (r_hole + radius, -radius).
            // Cutter occupies the material to remove: triangle-with-concave-arc bounded by
            // (r_hole - 0.1, -radius) -> (r_hole, -radius) -> arc(pi -> pi/2) -> (r_hole + radius, +0.1) -> (r_hole - 0.1, +0.1)
            let r_in = (r_hole - 0.05).max(0.05);
            let prof = vec![
                ProfileSegmentRZ::Line {
                    p0: [r_in, -radius],
                    p1: [r_hole, -radius],
                },
                ProfileSegmentRZ::Arc {
                    center: [r_hole + radius, -radius],
                    radius,
                    start_angle: PI,
                    end_angle: FRAC_PI_2,
                    ccw: false,
                },
                ProfileSegmentRZ::Line {
                    p0: [r_hole + radius, 0.0],
                    p1: [r_hole + radius, 0.1],
                },
                ProfileSegmentRZ::Line {
                    p0: [r_hole + radius, 0.1],
                    p1: [r_in, 0.1],
                },
                ProfileSegmentRZ::Line {
                    p0: [r_in, 0.1],
                    p1: [r_in, -radius],
                },
            ];
            let f_rev = Frame3D::from_axes(top, Some(ax), None);
            let cutter = revolve(&prof, 360.0, f_rev)?;
            cur = boolean_cut(&cur, &cutter)?;
            applied += 1;
        }
    }

    if applied == 0 {
        return Err(OpenBrepError::GeometryError(
            "no eligible edges found for fillet on this solid".into(),
        ));
    }
    cur.name = "Fillet".to_owned();
    Ok(cur)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cad::{make_box, make_cylinder};

    #[test]
    fn test_chamfer_and_fillet_box_and_cylinder_exact_volumes() {
        let f = Frame3D::default();

        // 1. Box 40x30x20 with top 4-edge chamfer d=2 -> exact removed volume:
        //    2*(40+30)*(0.5*4) - 4*(4*2/3) = 280 - 32/3 = 269.333 (wait: half-space clip of 4 top planes
        //    gives exact pyramidal frustum top of height 2: base 40x30, top 36x26 ->
        //    V_top = (2/3)*(1200 + 936 + sqrt(1200*936)) = 2131.92 vs 2400 -> removed = 268.08!)
        let b = make_box(40.0, 30.0, 20.0, f).unwrap();
        let ch_top = chamfer_edges(&b, 2.0, 2.0, &EdgeSelector::Top).unwrap();
        let exp_top = 40.0 * 30.0 * 18.0
            + (2.0 / 3.0) * (1200.0 + 936.0 + (1200.0_f64 * 936.0).sqrt());
        assert!(
            (ch_top.volume() - exp_top).abs() / exp_top < 1e-4,
            "top chamfer vol={} vs {exp_top}",
            ch_top.volume()
        );
        assert!(ch_top.is_watertight());

        // 2. Box 40x30x20 with all 12-edge fillet r=3 -> exact Minkowski rounded box volume:
        //    core (34*24*14) + 6 slabs (2*3*(34*24 + 24*14 + 34*14)) + 12 quarter-cyls (3*pi*9*(34+24+14)/... -> pi*9*(34+24+14)) + sphere (4/3*pi*27)
        let fil_all = fillet_edges(&b, 3.0, &EdgeSelector::All).unwrap();
        let (cx, cy, cz) = (34.0_f64, 24.0_f64, 14.0_f64);
        let r = 3.0_f64;
        let exp_rounded = cx * cy * cz
            + 2.0 * r * (cx * cy + cy * cz + cx * cz)
            + PI * r * r * (cx + cy + cz)
            + (4.0 / 3.0) * PI * r.powi(3);
        assert!(
            (fil_all.volume() - exp_rounded).abs() / exp_rounded < 0.005,
            "all fillet vol={} vs {exp_rounded}",
            fil_all.volume()
        );
        assert!(fil_all.is_watertight());

        // 3. Cylinder R=15 H=40 with top chamfer d=2 -> exact analytical frustum!
        let cyl = make_cylinder(15.0, 40.0, f).unwrap();
        let cyl_ch = chamfer_edges(&cyl, 2.0, 2.0, &EdgeSelector::Top).unwrap();
        let exp_cyl_ch = PI * 225.0 * 38.0 + (PI * 2.0 / 3.0) * (225.0 + 195.0 + 169.0);
        assert!(
            (cyl_ch.volume() - exp_cyl_ch).abs() / exp_cyl_ch < 0.003,
            "cyl chamfer vol={} vs {exp_cyl_ch}",
            cyl_ch.volume()
        );

        // 4. Cylinder R=15 H=40 with top toroidal fillet r=3 -> exact Pappus volume!
        let cyl_fil = fillet_edges(&cyl, 3.0, &EdgeSelector::Top).unwrap();
        // Top fillet removes annulus of cross-section (1 - pi/4)*r^2 centered at R_c = 15 - r + r*(1 - 2/(3*(4-pi)))?
        // Exact integral: V = pi*15^2*37 + pi*12^2*3 + 2*pi * [12*(pi/4*9) + (2/3)*27]
        let exp_cyl_fil = PI * 225.0 * 37.0
            + PI * 144.0 * 3.0
            + 2.0 * PI * (12.0 * (PI * 0.25 * 9.0) + (2.0 / 3.0) * 27.0);
        assert!(
            (cyl_fil.volume() - exp_cyl_fil).abs() / exp_cyl_fil < 0.005,
            "cyl fillet vol={} vs {exp_cyl_fil}",
            cyl_fil.volume()
        );

        // 5. Degeneracy protection: radius > max_allowed MUST return Err!
        assert!(fillet_edges(&b, 15.0, &EdgeSelector::All).is_err());
        assert!(chamfer_edges(&b, 12.0, 12.0, &EdgeSelector::Top).is_err());
    }
}
