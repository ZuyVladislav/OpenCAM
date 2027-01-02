//! Pure-Rust Automatic Feature Recognition (AFR) directly on B-Rep topology & surfaces.
//!
//! Recognizes holes (including split 180°+180° half-cylinders, blind vs. through, flat/conical
//! drill bottoms, counterbores & countersinks), pockets & slots, chamfers & fillets, turning axis,
//! and overall part classification (`rotational` / `prismatic` / `freeform`) without OpenCASCADE.

use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};

use crate::geometry::SurfaceKind;
use crate::math::Vec3;
use crate::step_model::BRepModel;
use crate::tessellate::{FaceSummary, TessellationResult};

/// High-level manufacturing classification of a 3D B-Rep part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartType {
    Rotational,
    Prismatic,
    Freeform,
}

impl PartType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rotational => "rotational",
            Self::Prismatic => "prismatic",
            Self::Freeform => "freeform",
        }
    }
}

/// Recognized cylindrical or conical hole (full 360° or merged multi-face split hole).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizedHole {
    pub diameter_mm: f64,
    pub depth_mm: f64,
    pub axis: [f64; 3],
    pub top_point: [f64; 3],
    pub bottom_point: [f64; 3],
    pub x: f64,
    pub y: f64,
    pub z_start: f64,
    pub z_end: f64,
    pub is_axial: bool,
    pub tilt_angle_deg: f64,
    pub is_through: bool,
    /// `"through" | "flat" | "conical_drill" | "spherical" | "blind"`
    pub bottom_type: String,
    /// `"simple" | "counterbore" | "countersink" | "stepped"`
    pub step_kind: String,
    pub coaxial_group_id: Option<u32>,
    pub counterbore_diameter_mm: Option<f64>,
    pub counterbore_depth_mm: Option<f64>,
    pub countersink_diameter_mm: Option<f64>,
    pub countersink_angle_deg: Option<f64>,
    pub face_ids: Vec<u32>,
}

/// Recognized planar pocket (closed recessed floor surrounded by perpendicular walls).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizedPocket {
    pub depth_mm: f64,
    pub width_mm: f64,
    pub length_mm: f64,
    pub area_mm2: f64,
    pub origin: [f64; 3],
    pub normal: [f64; 3],
    pub is_open: bool,
    pub wall_count: usize,
    pub corner_radius_mm: Option<f64>,
    pub floor_face_id: u32,
    pub wall_face_ids: Vec<u32>,
}

/// Recognized elongated slot / keyway channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizedSlot {
    pub depth_mm: f64,
    pub width_mm: f64,
    pub length_mm: f64,
    pub area_mm2: f64,
    pub origin: [f64; 3],
    pub normal: [f64; 3],
    pub is_open: bool,
    pub floor_face_id: u32,
    pub wall_face_ids: Vec<u32>,
}

/// Recognized chamfer (narrow conical or tilted planar ~45° bevel).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizedChamfer {
    pub is_planar: bool,
    pub is_internal: bool,
    pub angle_deg: f64,
    pub width_mm: f64,
    pub diameter_mm: Option<f64>,
    pub face_id: u32,
}

/// Recognized fillet (toroidal or partial small-radius cylindrical blend).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecognizedFillet {
    pub radius_mm: f64,
    pub is_concave: bool,
    pub source_kind: String,
    pub face_id: u32,
}

/// Detected dominant turning / rotational symmetry axis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurningAxis {
    pub origin: [f64; 3],
    pub direction: [f64; 3],
    /// `"Z" | "X" | "Y" | "custom"`
    pub label: String,
    pub max_outer_diameter_mm: f64,
    pub axial_length_mm: f64,
    pub rotational_area_fraction: f64,
}

/// Full pure-Rust AFR report for a B-Rep part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AfrReport {
    pub part_type: PartType,
    pub is_rotational: bool,
    /// Rotational classification specifically around the Z spindle axis (OpenCAM parity metric).
    pub is_rotational_z: bool,
    pub turning_axis: Option<TurningAxis>,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size_mm: [f64; 3],
    pub surface_area_mm2: f64,
    pub volume_mm3: f64,
    pub face_count: usize,
    pub holes: Vec<RecognizedHole>,
    pub pockets: Vec<RecognizedPocket>,
    pub slots: Vec<RecognizedSlot>,
    pub chamfers: Vec<RecognizedChamfer>,
    pub fillets: Vec<RecognizedFillet>,
}

/// Run pure-Rust Automatic Feature Recognition on a resolved `BRepModel` and its `TessellationResult`.
pub fn recognize_features(model: &BRepModel, tess: &TessellationResult) -> AfrReport {
    let bmin = Vec3::new(tess.bbox_min[0], tess.bbox_min[1], tess.bbox_min[2]);
    let bmax = Vec3::new(tess.bbox_max[0], tess.bbox_max[1], tess.bbox_max[2]);
    let size = bmax.sub(bmin);
    let max_dim = size.x.max(size.y).max(size.z).max(1e-3);

    // 1. Turning axis & overall part classification
    let (turning_axis, is_rotational, is_rotational_z, part_type) =
        classify_part_and_turning_axis(&tess.faces, bmin, bmax, tess.surface_area_mm2);

    let main_axis_dir = turning_axis
        .as_ref()
        .map(|t| Vec3::new(t.direction[0], t.direction[1], t.direction[2]))
        .unwrap_or(Vec3::Z);

    // 2. Holes (including split 180°+180° half-cylinders, blind/through, counterbores/countersinks)
    let (holes, hole_face_ids, hole_bottom_face_ids, hole_cone_face_ids) =
        detect_holes(model, &tess.faces, main_axis_dir, bmin, bmax);

    // 3. Pockets & slots
    let (pockets, slots) = detect_pockets_and_slots(
        &tess.faces,
        &hole_face_ids,
        &hole_bottom_face_ids,
        bmin,
        bmax,
        max_dim,
    );

    // 4. Chamfers (conical & planar)
    let chamfers = detect_chamfers(&tess.faces, &hole_cone_face_ids, max_dim);

    // 5. Fillets (toroidal & partial cylindrical blends)
    let fillets = detect_fillets(&tess.faces, &hole_face_ids);

    AfrReport {
        part_type,
        is_rotational,
        is_rotational_z,
        turning_axis,
        bbox_min: tess.bbox_min,
        bbox_max: tess.bbox_max,
        size_mm: size.to_array(),
        surface_area_mm2: tess.surface_area_mm2,
        volume_mm3: tess.volume_mm3,
        face_count: tess.faces.len(),
        holes,
        pockets,
        slots,
        chamfers,
        fillets,
    }
}

// ============================================================================
// 1. Turning Axis & Part Type Classification
// ============================================================================

struct AxisCluster {
    origin: Vec3,
    dir: Vec3,
    ext_cyl_area: f64,
    total_rev_area: f64,
    max_ext_diameter: f64,
    ext_cyl_count: usize,
}

fn classify_part_and_turning_axis(
    faces: &[FaceSummary],
    bmin: Vec3,
    bmax: Vec3,
    total_area: f64,
) -> (Option<TurningAxis>, bool, bool, PartType) {
    let size = bmax.sub(bmin);
    let mut clusters: Vec<AxisCluster> = Vec::new();

    for f in faces {
        if f.area_mm2 < 0.1 {
            continue;
        }
        let is_rev_family = matches!(
            f.surface_type,
            SurfaceKind::Cylinder
                | SurfaceKind::Cone
                | SurfaceKind::Torus
                | SurfaceKind::Revolution
        );
        if !is_rev_family {
            continue;
        }
        let (Some(orig_a), Some(dir_a)) = (f.axis_origin, f.axis_dir) else {
            continue;
        };
        let orig = Vec3::new(orig_a[0], orig_a[1], orig_a[2]);
        let mut dir = Vec3::new(dir_a[0], dir_a[1], dir_a[2]).normalize_or(Vec3::Z);
        // Canonicalize axis sign for deterministic grouping
        if dir.z < -1e-4 || (dir.z.abs() <= 1e-4 && (dir.y < -1e-4 || (dir.y.abs() <= 1e-4 && dir.x < 0.0)))
        {
            dir = dir.neg();
        }
        let diam = f.radius_mm.unwrap_or(0.0) * 2.0;

        let mut matched = false;
        for cl in &mut clusters {
            if cl.dir.dot(dir).abs() > 0.995 {
                let delta = orig.sub(cl.origin);
                let perp = delta.sub(cl.dir.scale(delta.dot(cl.dir)));
                if perp.norm() < 0.35 {
                    cl.total_rev_area += f.area_mm2;
                    if f.surface_type == SurfaceKind::Cylinder && !f.is_internal {
                        cl.ext_cyl_area += f.area_mm2;
                        cl.ext_cyl_count += 1;
                        cl.max_ext_diameter = cl.max_ext_diameter.max(diam);
                    } else if f.surface_type == SurfaceKind::Cone && !f.is_internal {
                        cl.max_ext_diameter = cl.max_ext_diameter.max(diam);
                    }
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            let is_ext_cyl = f.surface_type == SurfaceKind::Cylinder && !f.is_internal;
            clusters.push(AxisCluster {
                origin: orig,
                dir,
                ext_cyl_area: if is_ext_cyl { f.area_mm2 } else { 0.0 },
                total_rev_area: f.area_mm2,
                max_ext_diameter: if !f.is_internal { diam } else { 0.0 },
                ext_cyl_count: usize::from(is_ext_cyl),
            });
        }
    }

    // Add area of perpendicular planar end faces (annular caps / shoulders) to each cluster
    let best_cluster = clusters
        .into_iter()
        .max_by(|a, b| {
            let sa = a.ext_cyl_area * 1.5 + a.total_rev_area;
            let sb = b.ext_cyl_area * 1.5 + b.total_rev_area;
            sa.total_cmp(&sb)
        });

    let mut turning_axis: Option<TurningAxis> = None;
    let mut is_rotational = false;
    let mut is_rotational_z = false;

    if let Some(cl) = best_cluster {
        let mut cap_area = 0.0;
        for f in faces {
            if f.surface_type == SurfaceKind::Plane {
                let n = Vec3::new(f.normal[0], f.normal[1], f.normal[2]);
                if n.dot(cl.dir).abs() > 0.985 {
                    cap_area += f.area_mm2;
                }
            }
        }
        let rot_area = cl.total_rev_area + cap_area;
        let rot_frac = if total_area > 1e-6 {
            (rot_area / total_area).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let label = if cl.dir.z.abs() > 0.985 {
            "Z"
        } else if cl.dir.x.abs() > 0.985 {
            "X"
        } else if cl.dir.y.abs() > 0.985 {
            "Y"
        } else {
            "custom"
        };

        let (cross_a, cross_b, axial_len) = match label {
            "Z" => (size.x, size.y, size.z),
            "X" => (size.y, size.z, size.x),
            "Y" => (size.x, size.z, size.y),
            _ => {
                // Project bbox corners onto axis
                let min_s = bmin.dot(cl.dir);
                let max_s = bmax.dot(cl.dir);
                (size.x.min(size.y), size.y.max(size.z), (max_s - min_s).abs())
            }
        };
        let cross_ratio = cross_a.min(cross_b) / cross_a.max(cross_b).max(1e-6);
        let min_cross = cross_a.min(cross_b);

        // Matches OpenCAM analyzer.py rotational criterion generalized to any spindle axis
        let has_dominant_od =
            cl.ext_cyl_count >= 1 && cl.max_ext_diameter >= 0.68 * min_cross && cross_ratio > 0.88;
        let strong_rot_share =
            cl.ext_cyl_count >= 1 && rot_frac >= 0.62 && cross_ratio > 0.82 && cl.max_ext_diameter >= 0.55 * min_cross;

        is_rotational = has_dominant_od || strong_rot_share;

        // OpenCAM analyzer.py specifically checks Z axis with axis_offset < 0.25 around (0, 0)
        // plus 6-sided hexagonal wrench flats (bolts/nuts)
        if label == "Z" {
            let xy_off = cl.origin.x.hypot(cl.origin.y);
            let xy_ratio = size.x.min(size.y) / size.x.max(size.y).max(1e-6);
            let hex_d = axial_hex_circumscribed_diameter(faces);
            let outer_hex = hex_d
                .is_some_and(|hd| xy_ratio > 0.85 && (hd >= 0.65 * size.x.max(size.y).max(1e-6) || cl.ext_cyl_count >= 1));
            if xy_off < 0.5
                && (outer_hex
                    || (cl.ext_cyl_count >= 1
                        && cl.max_ext_diameter >= 0.7 * size.x.min(size.y)
                        && xy_ratio > 0.90))
            {
                is_rotational_z = true;
                is_rotational = true;
            }
        }

        if is_rotational || cl.total_rev_area > 0.25 * total_area {
            turning_axis = Some(TurningAxis {
                origin: cl.origin.to_array(),
                direction: cl.dir.to_array(),
                label: label.to_owned(),
                max_outer_diameter_mm: round3(cl.max_ext_diameter),
                axial_length_mm: round3(axial_len),
                rotational_area_fraction: round3(rot_frac),
            });
        }
    }

    // Check freeform area share (BSpline / Sphere / large non-fillet sculpted surfaces)
    let freeform_area: f64 = faces
        .iter()
        .filter(|f| {
            matches!(
                f.surface_type,
                SurfaceKind::BSpline | SurfaceKind::Sphere | SurfaceKind::Offset
            )
        })
        .map(|f| f.area_mm2)
        .sum();
    let freeform_frac = if total_area > 1e-6 {
        freeform_area / total_area
    } else {
        0.0
    };

    let part_type = if is_rotational {
        PartType::Rotational
    } else if freeform_frac >= 0.30 {
        PartType::Freeform
    } else {
        PartType::Prismatic
    };

    (turning_axis, is_rotational, is_rotational_z, part_type)
}

/// Detect 6 regular hexagonal wrench flats parallel to the Z axis and return circumscribed diameter.
fn axial_hex_circumscribed_diameter(faces: &[FaceSummary]) -> Option<f64> {
    let mut flats: Vec<(f64, f64)> = Vec::new(); // (radial_dist, angle_deg)
    for f in faces {
        if f.surface_type != SurfaceKind::Plane || f.area_mm2 < 1.0 {
            continue;
        }
        let n = Vec3::new(f.normal[0], f.normal[1], f.normal[2]);
        if n.z.abs() > 0.05 {
            continue;
        }
        let c = Vec3::new(f.center[0], f.center[1], f.center[2]);
        let dist = (n.x * c.x + n.y * c.y).abs();
        let z_span = (f.bbox_max[2] - f.bbox_min[2]).abs();
        if dist > 2.0 && z_span > 1.0 {
            let ang = n.y.atan2(n.x).to_degrees().rem_euclid(360.0);
            flats.push((dist, ang));
        }
    }
    if flats.len() < 6 {
        return None;
    }
    let mut best_d: Option<f64> = None;
    for &(d0, _) in &flats {
        let mut angles: Vec<f64> = flats
            .iter()
            .filter(|&&(d, _)| (d - d0).abs() <= (d0 * 0.03).max(0.15))
            .map(|&(_, a)| a)
            .collect();
        angles.sort_by(|a, b| a.total_cmp(b));
        let mut uniq: Vec<f64> = Vec::new();
        for a in angles {
            if uniq.last().is_none_or(|&prev| (a - prev).abs() > 15.0) {
                uniq.push(a);
            }
        }
        if uniq.len() == 6 {
            let regular = uniq
                .windows(2)
                .all(|w| ((w[1] - w[0]) - 60.0).abs() <= 8.0);
            if regular {
                let circ_d = 2.0 * d0 / (std::f64::consts::FRAC_PI_6.cos());
                best_d = Some(best_d.map_or(circ_d, |cur| cur.max(circ_d)));
            }
        }
    }
    best_d
}

// ============================================================================
// 2. Holes (merged half-cylinders, blind vs. through, drill bottom, counterbore/countersink)
// ============================================================================

struct HoleGroup {
    radius: f64,
    origin: Vec3,
    axis: Vec3,
    s_min: f64,
    s_max: f64,
    span_deg: f64,
    face_ids: Vec<u32>,
    adj_faces: FxHashSet<u32>,
}

fn detect_holes(
    model: &BRepModel,
    faces: &[FaceSummary],
    main_axis: Vec3,
    bmin: Vec3,
    bmax: Vec3,
) -> (Vec<RecognizedHole>, FxHashSet<u32>, FxHashSet<u32>, FxHashSet<u32>) {
    let mut groups: Vec<HoleGroup> = Vec::new();
    let mut hole_face_ids: FxHashSet<u32> = FxHashSet::default();
    let mut hole_bottom_face_ids: FxHashSet<u32> = FxHashSet::default();
    let mut hole_cone_face_ids: FxHashSet<u32> = FxHashSet::default();

    for f in faces {
        if f.surface_type != SurfaceKind::Cylinder || !f.is_internal {
            continue;
        }
        let Some(r) = f.radius_mm else { continue };
        if !(0.2..=250.0).contains(&r) || f.area_mm2 < 0.05 {
            continue;
        }
        let (Some(orig_a), Some(dir_a)) = (f.axis_origin, f.axis_dir) else {
            continue;
        };
        let orig = Vec3::new(orig_a[0], orig_a[1], orig_a[2]);
        let mut axis = Vec3::new(dir_a[0], dir_a[1], dir_a[2]).normalize_or(Vec3::Z);
        if axis.z < -1e-4
            || (axis.z.abs() <= 1e-4 && (axis.y < -1e-4 || (axis.y.abs() <= 1e-4 && axis.x < 0.0)))
        {
            axis = axis.neg();
        }

        // Exact axial span [s_min, s_max] from face bbox / B-Rep boundary vertices
        let (s_lo, s_hi) = compute_face_axial_span(model, f, orig, axis);
        if s_hi - s_lo < 0.1 {
            continue;
        }
        let span = if f.u_span_deg > 1.0 {
            f.u_span_deg
        } else {
            // Estimate angular span from area / (r * height)
            let est = (f.area_mm2 / (r * (s_hi - s_lo).max(1e-6))).to_degrees();
            est.clamp(0.0, 360.0)
        };

        // Try to merge with an existing coaxial group of equal radius (handles 180°+180° split holes!)
        let mut merged = false;
        for g in &mut groups {
            if (g.radius - r).abs() > 0.08 {
                continue;
            }
            if g.axis.dot(axis).abs() < 0.995 {
                continue;
            }
            let delta = orig.sub(g.origin);
            let perp = delta.sub(g.axis.scale(delta.dot(g.axis)));
            if perp.norm() > 0.18 {
                continue;
            }
            // Project [s_lo, s_hi] onto g.axis
            let p_lo = orig.add(axis.scale(s_lo));
            let p_hi = orig.add(axis.scale(s_hi));
            let sa = p_lo.sub(g.origin).dot(g.axis);
            let sb = p_hi.sub(g.origin).dot(g.axis);
            let (ns_lo, ns_hi) = (sa.min(sb), sa.max(sb));
            // Overlapping or adjacent axially
            if ns_hi < g.s_min - 0.5 || ns_lo > g.s_max + 0.5 {
                continue;
            }
            g.s_min = g.s_min.min(ns_lo);
            g.s_max = g.s_max.max(ns_hi);
            g.span_deg = (g.span_deg + span).min(360.0);
            g.face_ids.push(f.face_id);
            for &aid in &f.adjacent_face_ids {
                g.adj_faces.insert(aid);
            }
            merged = true;
            break;
        }

        if !merged {
            let mut adj = FxHashSet::default();
            for &aid in &f.adjacent_face_ids {
                adj.insert(aid);
            }
            groups.push(HoleGroup {
                radius: r,
                origin: orig,
                axis,
                s_min: s_lo,
                s_max: s_hi,
                span_deg: span,
                face_ids: vec![f.face_id],
                adj_faces: adj,
            });
        }
    }

    // Filter groups that span >= 200° (reject 90° corner fillets!) and depth >= 0.25 mm
    let mut holes: Vec<RecognizedHole> = Vec::new();
    for g in groups {
        if g.span_deg < 200.0 {
            continue;
        }
        let mut s_min = g.s_min;
        let mut s_max = g.s_max;
        let cyl_depth = s_max - s_min;
        if cyl_depth < 0.25 {
            continue;
        }

        for &fid in &g.face_ids {
            hole_face_ids.insert(fid);
        }

        // Inspect adjacent faces at both ends (s_min and s_max) to distinguish through vs. blind
        let mut lo_cap: Option<(&str, u32, f64)> = None; // (kind, face_id, extra_depth)
        let mut hi_cap: Option<(&str, u32, f64)> = None;
        let mut lo_open = false;
        let mut hi_open = false;

        let hole_area = std::f64::consts::PI * g.radius * g.radius;
        for &aid in &g.adj_faces {
            if g.face_ids.contains(&aid) {
                continue;
            }
            let Some(af) = faces.get(aid as usize) else {
                continue;
            };
            let af_center = Vec3::new(af.center[0], af.center[1], af.center[2]);
            let rel_c = af_center.sub(g.origin);
            let s_c = rel_c.dot(g.axis);
            let rad_c = rel_c.sub(g.axis.scale(s_c)).norm();
            let near_lo = (s_c - s_min).abs() <= g.radius.max(2.0);
            let near_hi = (s_c - s_max).abs() <= g.radius.max(2.0);

            match af.surface_type {
                SurfaceKind::Plane => {
                    let n = Vec3::new(af.normal[0], af.normal[1], af.normal[2]);
                    if n.dot(g.axis).abs() > 0.96 {
                        // Small circular cap centered on the hole axis -> flat blind bottom!
                        let is_cap = rad_c <= g.radius * 0.65 + 0.3
                            && af.area_mm2 <= hole_area * 1.45 + 0.5;
                        if is_cap {
                            if (s_c - s_min).abs() < (s_c - s_max).abs() && near_lo {
                                lo_cap = Some(("flat", aid, 0.0));
                            } else if near_hi {
                                hi_cap = Some(("flat", aid, 0.0));
                            }
                        } else if (s_c - s_min).abs() < (s_c - s_max).abs() {
                            lo_open = true;
                        } else {
                            hi_open = true;
                        }
                    }
                }
                SurfaceKind::Cone if af.is_internal => {
                    if let (Some(c_orig_a), Some(c_dir_a)) = (af.axis_origin, af.axis_dir) {
                        let c_orig = Vec3::new(c_orig_a[0], c_orig_a[1], c_orig_a[2]);
                        let c_dir = Vec3::new(c_dir_a[0], c_dir_a[1], c_dir_a[2]).normalize_or(Vec3::Z);
                        let delta = c_orig.sub(g.origin);
                        let perp = delta.sub(g.axis.scale(delta.dot(g.axis)));
                        if c_dir.dot(g.axis).abs() > 0.985 && perp.norm() < 0.25 {
                            // Drill tip cone shrinks toward the axis (radius <= hole radius)
                            let r_cone = af.radius_mm.unwrap_or(g.radius);
                            let (cs_lo, cs_hi) = compute_face_axial_span(model, af, g.origin, g.axis);
                            if r_cone <= g.radius * 1.05 {
                                if cs_lo < s_min - 0.05 && (cs_hi - s_min).abs() < 0.5 {
                                    lo_cap = Some(("conical_drill", aid, (s_min - cs_lo).max(0.0)));
                                } else if cs_hi > s_max + 0.05 && (cs_lo - s_max).abs() < 0.5 {
                                    hi_cap = Some(("conical_drill", aid, (cs_hi - s_max).max(0.0)));
                                }
                            }
                        }
                    }
                }
                SurfaceKind::Sphere
                    if af.is_internal
                        && rad_c <= g.radius * 0.65 + 0.3
                        && af.area_mm2 <= hole_area * 3.0 =>
                {
                    if near_lo {
                        lo_cap = Some(("spherical", aid, 0.0));
                    } else if near_hi {
                        hi_cap = Some(("spherical", aid, 0.0));
                    }
                }
                _ => {}
            }
        }

        // Determine entry (top) vs bottom & through vs blind
        let (is_through, bottom_type, top_pt, bot_pt, axis_out) = match (lo_cap, hi_cap) {
            (Some((kind, cap_fid, extra)), None) => {
                s_min -= extra;
                hole_bottom_face_ids.insert(cap_fid);
                if kind == "conical_drill" {
                    hole_cone_face_ids.insert(cap_fid);
                }
                (
                    false,
                    kind.to_owned(),
                    g.origin.add(g.axis.scale(s_max)),
                    g.origin.add(g.axis.scale(s_min)),
                    g.axis,
                )
            }
            (None, Some((kind, cap_fid, extra))) => {
                s_max += extra;
                hole_bottom_face_ids.insert(cap_fid);
                if kind == "conical_drill" {
                    hole_cone_face_ids.insert(cap_fid);
                }
                (
                    false,
                    kind.to_owned(),
                    g.origin.add(g.axis.scale(s_min)),
                    g.origin.add(g.axis.scale(s_max)),
                    g.axis.neg(),
                )
            }
            (None, None) => {
                // Check bbox extent along hole axis as extra validation for through holes
                let p_lo = g.origin.add(g.axis.scale(s_min));
                let p_hi = g.origin.add(g.axis.scale(s_max));
                let through = lo_open && hi_open || touches_part_extents(p_lo, p_hi, g.axis, bmin, bmax);
                (
                    through,
                    if through { "through" } else { "blind" }.to_owned(),
                    p_hi,
                    p_lo,
                    g.axis,
                )
            }
            (Some((kind, cap_fid, _)), Some((_, cap_fid2, _))) => {
                hole_bottom_face_ids.insert(cap_fid);
                hole_bottom_face_ids.insert(cap_fid2);
                (
                    false,
                    kind.to_owned(),
                    g.origin.add(g.axis.scale(s_max)),
                    g.origin.add(g.axis.scale(s_min)),
                    g.axis,
                )
            }
        };

        let depth = top_pt.dist(bot_pt);
        let cos_tilt = axis_out.dot(main_axis).abs().clamp(0.0, 1.0);
        let tilt_deg = cos_tilt.acos().to_degrees();
        // Match OpenCAM analyzer.py axial hole threshold (|axis · main_axis| > 0.98, ~11.48 deg)
        let is_axial = cos_tilt > 0.98;

        holes.push(RecognizedHole {
            diameter_mm: round3(2.0 * g.radius),
            depth_mm: round3(depth),
            axis: [round6(axis_out.x), round6(axis_out.y), round6(axis_out.z)],
            top_point: [round3(top_pt.x), round3(top_pt.y), round3(top_pt.z)],
            bottom_point: [round3(bot_pt.x), round3(bot_pt.y), round3(bot_pt.z)],
            x: round3(0.5 * (top_pt.x + bot_pt.x)),
            y: round3(0.5 * (top_pt.y + bot_pt.y)),
            z_start: round3(top_pt.z.min(bot_pt.z)),
            z_end: round3(top_pt.z.max(bot_pt.z)),
            is_axial,
            tilt_angle_deg: round3(tilt_deg),
            is_through,
            bottom_type,
            step_kind: "simple".to_owned(),
            coaxial_group_id: None,
            counterbore_diameter_mm: None,
            counterbore_depth_mm: None,
            countersink_diameter_mm: None,
            countersink_angle_deg: None,
            face_ids: g.face_ids,
        });
    }

    // Group coaxial stepped holes (counterbores) and detect countersinks on top of holes
    let mut next_group_id = 1u32;
    let n_holes = holes.len();
    for i in 0..n_holes {
        for j in (i + 1)..n_holes {
            let ai = Vec3::new(holes[i].axis[0], holes[i].axis[1], holes[i].axis[2]);
            let aj = Vec3::new(holes[j].axis[0], holes[j].axis[1], holes[j].axis[2]);
            if ai.dot(aj).abs() < 0.995 {
                continue;
            }
            let pi = Vec3::new(holes[i].top_point[0], holes[i].top_point[1], holes[i].top_point[2]);
            let pj = Vec3::new(holes[j].top_point[0], holes[j].top_point[1], holes[j].top_point[2]);
            let delta = pj.sub(pi);
            let perp = delta.sub(ai.scale(delta.dot(ai)));
            if perp.norm() > 0.25 {
                continue;
            }
            let gid = holes[i]
                .coaxial_group_id
                .or(holes[j].coaxial_group_id)
                .unwrap_or_else(|| {
                    let id = next_group_id;
                    next_group_id += 1;
                    id
                });
            holes[i].coaxial_group_id = Some(gid);
            holes[j].coaxial_group_id = Some(gid);

            if (holes[i].diameter_mm - holes[j].diameter_mm).abs() > 0.3 {
                let (small, large) = if holes[i].diameter_mm < holes[j].diameter_mm {
                    (i, j)
                } else {
                    (j, i)
                };
                let large_d = holes[large].diameter_mm;
                let large_depth = holes[large].depth_mm;
                holes[small].step_kind = "counterbore".to_owned();
                holes[small].counterbore_diameter_mm = Some(large_d);
                holes[small].counterbore_depth_mm = Some(large_depth);
                holes[large].step_kind = "stepped".to_owned();
            }
        }
    }

    // Attach coaxial internal entry cones (countersinks) to holes
    for h in &mut holes {
        let h_ax = Vec3::new(h.axis[0], h.axis[1], h.axis[2]);
        let h_top = Vec3::new(h.top_point[0], h.top_point[1], h.top_point[2]);
        for f in faces {
            if f.surface_type != SurfaceKind::Cone || !f.is_internal || hole_cone_face_ids.contains(&f.face_id) {
                continue;
            }
            let (Some(c_orig_a), Some(c_dir_a), Some(c_r), Some(semi_deg)) =
                (f.axis_origin, f.axis_dir, f.radius_mm, f.semi_angle_deg)
            else {
                continue;
            };
            let c_orig = Vec3::new(c_orig_a[0], c_orig_a[1], c_orig_a[2]);
            let c_dir = Vec3::new(c_dir_a[0], c_dir_a[1], c_dir_a[2]).normalize_or(Vec3::Z);
            if c_dir.dot(h_ax).abs() < 0.99 {
                continue;
            }
            let delta = c_orig.sub(h_top);
            let perp = delta.sub(h_ax.scale(delta.dot(h_ax)));
            if perp.norm() > 0.25 {
                continue;
            }
            let f_center = Vec3::new(f.center[0], f.center[1], f.center[2]);
            if f_center.dist(h_top) <= h.diameter_mm * 1.5 + 3.0 && 2.0 * c_r > h.diameter_mm * 0.95 {
                let included = round3(2.0 * semi_deg);
                if (40.0..=140.0).contains(&included) {
                    h.countersink_diameter_mm = Some(round3(2.0 * c_r));
                    h.countersink_angle_deg = Some(included);
                    if h.step_kind == "simple" {
                        h.step_kind = "countersink".to_owned();
                    }
                    hole_cone_face_ids.insert(f.face_id);
                    break;
                }
            }
        }
    }

    holes.sort_by(|a, b| {
        a.diameter_mm
            .total_cmp(&b.diameter_mm)
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    });

    (holes, hole_face_ids, hole_bottom_face_ids, hole_cone_face_ids)
}

fn compute_face_axial_span(
    model: &BRepModel,
    f: &FaceSummary,
    origin: Vec3,
    axis: Vec3,
) -> (f64, f64) {
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    if let Some(bf) = model.faces.get(f.face_id as usize) {
        for b in &bf.bounds {
            if let Some(ref poly) = b.poly_loop {
                for &p in poly {
                    let s = p.sub(origin).dot(axis);
                    s_min = s_min.min(s);
                    s_max = s_max.max(s);
                }
            }
            for eu in &b.edges {
                for p in [eu.start_point, eu.end_point] {
                    let s = p.sub(origin).dot(axis);
                    s_min = s_min.min(s);
                    s_max = s_max.max(s);
                }
            }
        }
    }
    if s_min.is_finite() && s_max.is_finite() && s_max > s_min + 1e-6 {
        return (s_min, s_max);
    }
    // Fallback to face AABB projection
    let corners = [
        Vec3::new(f.bbox_min[0], f.bbox_min[1], f.bbox_min[2]),
        Vec3::new(f.bbox_max[0], f.bbox_min[1], f.bbox_min[2]),
        Vec3::new(f.bbox_min[0], f.bbox_max[1], f.bbox_min[2]),
        Vec3::new(f.bbox_max[0], f.bbox_max[1], f.bbox_min[2]),
        Vec3::new(f.bbox_min[0], f.bbox_min[1], f.bbox_max[2]),
        Vec3::new(f.bbox_max[0], f.bbox_min[1], f.bbox_max[2]),
        Vec3::new(f.bbox_min[0], f.bbox_max[1], f.bbox_max[2]),
        Vec3::new(f.bbox_max[0], f.bbox_max[1], f.bbox_max[2]),
    ];
    for p in corners {
        let s = p.sub(origin).dot(axis);
        s_min = s_min.min(s);
        s_max = s_max.max(s);
    }
    (s_min, s_max)
}

fn touches_part_extents(p_lo: Vec3, p_hi: Vec3, axis: Vec3, bmin: Vec3, bmax: Vec3) -> bool {
    let corners = [
        Vec3::new(bmin.x, bmin.y, bmin.z),
        Vec3::new(bmax.x, bmin.y, bmin.z),
        Vec3::new(bmin.x, bmax.y, bmin.z),
        Vec3::new(bmax.x, bmax.y, bmin.z),
        Vec3::new(bmin.x, bmin.y, bmax.z),
        Vec3::new(bmax.x, bmin.y, bmax.z),
        Vec3::new(bmin.x, bmax.y, bmax.z),
        Vec3::new(bmax.x, bmax.y, bmax.z),
    ];
    let mut part_min = f64::INFINITY;
    let mut part_max = f64::NEG_INFINITY;
    for c in corners {
        let s = c.dot(axis);
        part_min = part_min.min(s);
        part_max = part_max.max(s);
    }
    let s_lo = p_lo.dot(axis);
    let s_hi = p_hi.dot(axis);
    (s_lo - part_min).abs() < 1.5 && (part_max - s_hi).abs() < 1.5
}

// ============================================================================
// 3. Pockets & Slots
// ============================================================================

fn detect_pockets_and_slots(
    faces: &[FaceSummary],
    hole_face_ids: &FxHashSet<u32>,
    hole_bottom_face_ids: &FxHashSet<u32>,
    bmin: Vec3,
    bmax: Vec3,
    max_dim: f64,
) -> (Vec<RecognizedPocket>, Vec<RecognizedSlot>) {
    let mut pockets = Vec::new();
    let mut slots = Vec::new();

    for f in faces {
        if f.surface_type != SurfaceKind::Plane
            || f.area_mm2 < 2.0
            || hole_bottom_face_ids.contains(&f.face_id)
        {
            continue;
        }
        let n = Vec3::new(f.normal[0], f.normal[1], f.normal[2]).normalize_or(Vec3::Z);
        let center = Vec3::new(f.center[0], f.center[1], f.center[2]);

        // Must be recessed along +n relative to the part's outer bounding extent
        let part_max_n = max_projection_on_dir(bmin, bmax, n);
        let floor_n = center.dot(n);
        if part_max_n - floor_n < 0.4 {
            continue;
        }

        // Inspect adjacent walls rising in the +n direction
        let mut rising_walls: Vec<u32> = Vec::new();
        let mut planar_wall_normals: Vec<Vec3> = Vec::new();
        let mut max_wall_height = 0.0_f64;
        let mut min_corner_r: Option<f64> = None;
        let mut has_descending_wall = false;

        for &aid in &f.adjacent_face_ids {
            if hole_face_ids.contains(&aid) {
                continue;
            }
            let Some(af) = faces.get(aid as usize) else {
                continue;
            };
            let af_min = Vec3::new(af.bbox_min[0], af.bbox_min[1], af.bbox_min[2]);
            let af_max = Vec3::new(af.bbox_max[0], af.bbox_max[1], af.bbox_max[2]);
            let wall_top = max_projection_on_dir(af_min, af_max, n);
            let wall_bot = min_projection_on_dir(af_min, af_max, n);

            let is_perpendicular = match af.surface_type {
                SurfaceKind::Plane => {
                    let wn = Vec3::new(af.normal[0], af.normal[1], af.normal[2]);
                    wn.dot(n).abs() < 0.18
                }
                SurfaceKind::Cylinder => {
                    if let Some(ax_a) = af.axis_dir {
                        let ax = Vec3::new(ax_a[0], ax_a[1], ax_a[2]);
                        ax.dot(n).abs() > 0.95 && af.is_internal
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if !is_perpendicular {
                continue;
            }

            let rise = wall_top - floor_n;
            let drop = floor_n - wall_bot;
            if rise >= 0.4 && drop <= 0.35 {
                rising_walls.push(aid);
                max_wall_height = max_wall_height.max(rise);
                if af.surface_type == SurfaceKind::Plane {
                    planar_wall_normals.push(Vec3::new(af.normal[0], af.normal[1], af.normal[2]));
                } else if let Some(r) = af.radius_mm {
                    min_corner_r = Some(min_corner_r.map_or(r, |cur| cur.min(r)));
                }
            } else if drop >= 0.4 && rise <= 0.35 {
                has_descending_wall = true;
            }
        }

        if rising_walls.len() < 2 || max_wall_height < 0.4 || max_wall_height > max_dim * 1.1 {
            continue;
        }

        // Compute in-plane width & length from face AABB projected onto local plane axes
        let u_ax = n.any_orthogonal();
        let v_ax = n.cross(u_ax).normalize_or(Vec3::Y);
        let fb_min = Vec3::new(f.bbox_min[0], f.bbox_min[1], f.bbox_min[2]);
        let fb_max = Vec3::new(f.bbox_max[0], f.bbox_max[1], f.bbox_max[2]);
        let span_u = max_projection_on_dir(fb_min, fb_max, u_ax) - min_projection_on_dir(fb_min, fb_max, u_ax);
        let span_v = max_projection_on_dir(fb_min, fb_max, v_ax) - min_projection_on_dir(fb_min, fb_max, v_ax);
        let width = span_u.min(span_v);
        let length = span_u.max(span_v);
        if width < 0.5 || length < 0.5 {
            continue;
        }

        // Check whether planar walls enclose opposite sides (closed pocket vs. open slot / step)
        let has_opposing_walls = has_opposing_normals(&planar_wall_normals);
        let is_open = has_descending_wall || rising_walls.len() < 3;

        if is_open && !has_opposing_walls {
            // Simple external step / ledge (only 1-2 non-opposing walls) — not a pocket or slot
            continue;
        }

        let aspect = length / width.max(1e-6);
        let is_slot = (is_open && has_opposing_walls) || (aspect >= 2.2 && has_opposing_walls);

        if is_slot {
            slots.push(RecognizedSlot {
                depth_mm: round3(max_wall_height),
                width_mm: round3(width),
                length_mm: round3(length),
                area_mm2: round3(f.area_mm2),
                origin: [round3(center.x), round3(center.y), round3(center.z)],
                normal: [round6(n.x), round6(n.y), round6(n.z)],
                is_open,
                floor_face_id: f.face_id,
                wall_face_ids: rising_walls,
            });
        } else if rising_walls.len() >= 3 {
            pockets.push(RecognizedPocket {
                depth_mm: round3(max_wall_height),
                width_mm: round3(width),
                length_mm: round3(length),
                area_mm2: round3(f.area_mm2),
                origin: [round3(center.x), round3(center.y), round3(center.z)],
                normal: [round6(n.x), round6(n.y), round6(n.z)],
                is_open,
                wall_count: rising_walls.len(),
                corner_radius_mm: min_corner_r.map(round3),
                floor_face_id: f.face_id,
                wall_face_ids: rising_walls,
            });
        }
    }

    (pockets, slots)
}

fn has_opposing_normals(normals: &[Vec3]) -> bool {
    for i in 0..normals.len() {
        for j in (i + 1)..normals.len() {
            if normals[i].dot(normals[j]) < -0.92 {
                return true;
            }
        }
    }
    false
}

fn max_projection_on_dir(bmin: Vec3, bmax: Vec3, dir: Vec3) -> f64 {
    let x = if dir.x >= 0.0 { bmax.x } else { bmin.x };
    let y = if dir.y >= 0.0 { bmax.y } else { bmin.y };
    let z = if dir.z >= 0.0 { bmax.z } else { bmin.z };
    x * dir.x + y * dir.y + z * dir.z
}

fn min_projection_on_dir(bmin: Vec3, bmax: Vec3, dir: Vec3) -> f64 {
    let x = if dir.x >= 0.0 { bmin.x } else { bmax.x };
    let y = if dir.y >= 0.0 { bmin.y } else { bmax.y };
    let z = if dir.z >= 0.0 { bmin.z } else { bmax.z };
    x * dir.x + y * dir.y + z * dir.z
}

// ============================================================================
// 4. Chamfers (Conical & Planar ~45°)
// ============================================================================

fn detect_chamfers(
    faces: &[FaceSummary],
    hole_cone_face_ids: &FxHashSet<u32>,
    max_dim: f64,
) -> Vec<RecognizedChamfer> {
    let mut chamfers = Vec::new();
    let max_chamfer_w = (max_dim * 0.15).clamp(2.0, 12.0);

    for f in faces {
        if f.area_mm2 < 0.02 {
            continue;
        }
        match f.surface_type {
            SurfaceKind::Cone => {
                if hole_cone_face_ids.contains(&f.face_id) {
                    continue;
                }
                let semi_deg = f.semi_angle_deg.unwrap_or(0.0);
                if !(20.0..=70.0).contains(&semi_deg) {
                    continue;
                }
                let width = f.v_span.abs();
                if (0.08..=max_chamfer_w).contains(&width) {
                    chamfers.push(RecognizedChamfer {
                        is_planar: false,
                        is_internal: f.is_internal,
                        angle_deg: round3(semi_deg),
                        width_mm: round3(width),
                        diameter_mm: f.radius_mm.map(|r| round3(2.0 * r)),
                        face_id: f.face_id,
                    });
                }
            }
            SurfaceKind::Plane => {
                // Narrow tilted planar strip bridging two nearly orthogonal adjacent planes (~45°)
                let n = Vec3::new(f.normal[0], f.normal[1], f.normal[2]).normalize_or(Vec3::Z);
                let mut adj_planes: Vec<Vec3> = Vec::new();
                for &aid in &f.adjacent_face_ids {
                    if let Some(af) = faces.get(aid as usize) {
                        if af.surface_type == SurfaceKind::Plane {
                            let an = Vec3::new(af.normal[0], af.normal[1], af.normal[2])
                                .normalize_or(Vec3::Z);
                            let ang = n.dot(an).abs().clamp(0.0, 1.0).acos().to_degrees();
                            if (25.0..=65.0).contains(&ang) {
                                adj_planes.push(an);
                            }
                        }
                    }
                }
                if adj_planes.len() >= 2 {
                    // Check if any pair of adjacent planes is roughly orthogonal (~90°)
                    let mut bridges_corner = false;
                    let mut bevel_angle = 45.0;
                    for i in 0..adj_planes.len() {
                        for j in (i + 1)..adj_planes.len() {
                            if adj_planes[i].dot(adj_planes[j]).abs() < 0.2 {
                                bridges_corner = true;
                                bevel_angle =
                                    n.dot(adj_planes[i]).abs().clamp(0.0, 1.0).acos().to_degrees();
                                break;
                            }
                        }
                        if bridges_corner {
                            break;
                        }
                    }
                    if bridges_corner {
                        // Estimate strip width from bbox thickness in plane
                        let u_ax = n.any_orthogonal();
                        let v_ax = n.cross(u_ax);
                        let b0 = Vec3::new(f.bbox_min[0], f.bbox_min[1], f.bbox_min[2]);
                        let b1 = Vec3::new(f.bbox_max[0], f.bbox_max[1], f.bbox_max[2]);
                        let du = max_projection_on_dir(b0, b1, u_ax) - min_projection_on_dir(b0, b1, u_ax);
                        let dv = max_projection_on_dir(b0, b1, v_ax) - min_projection_on_dir(b0, b1, v_ax);
                        let w = du.min(dv);
                        let l = du.max(dv);
                        if (0.08..=max_chamfer_w).contains(&w) && l >= w * 1.2 {
                            chamfers.push(RecognizedChamfer {
                                is_planar: true,
                                is_internal: false,
                                angle_deg: round3(bevel_angle),
                                width_mm: round3(w),
                                diameter_mm: None,
                                face_id: f.face_id,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    chamfers
}

// ============================================================================
// 5. Fillets (Toroidal & Partial Small-Radius Cylindrical Blends)
// ============================================================================

fn detect_fillets(faces: &[FaceSummary], hole_face_ids: &FxHashSet<u32>) -> Vec<RecognizedFillet> {
    let mut fillets = Vec::new();
    for f in faces {
        if f.area_mm2 < 0.02 || hole_face_ids.contains(&f.face_id) {
            continue;
        }
        match f.surface_type {
            SurfaceKind::Torus => {
                if let Some(r_min) = f.minor_radius_mm {
                    if (0.05..=60.0).contains(&r_min) {
                        fillets.push(RecognizedFillet {
                            radius_mm: round3(r_min),
                            is_concave: f.is_internal,
                            source_kind: "torus".to_owned(),
                            face_id: f.face_id,
                        });
                    }
                }
            }
            SurfaceKind::Cylinder => {
                if let Some(r) = f.radius_mm {
                    // Partial arc cylinder (typically ~90° blend, < 175° so full shafts/holes are excluded)
                    if (0.05..=35.0).contains(&r) && f.u_span_deg > 10.0 && f.u_span_deg <= 175.0 {
                        fillets.push(RecognizedFillet {
                            radius_mm: round3(r),
                            is_concave: f.is_internal,
                            source_kind: "cylinder".to_owned(),
                            face_id: f.face_id,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    fillets
}

#[inline]
fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

#[inline]
fn round6(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1_000_000.0).round() / 1_000_000.0
    } else {
        0.0
    }
}
