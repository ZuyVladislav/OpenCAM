//! Pure Rust 2D polygon offset, boolean cleanup, concentric/trochoidal pockets,
//! helical/ramp entry, and 2D sheet nesting (0% Python / pyclipr / shapely).

use std::f64::consts::{PI, TAU};

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::overlay::FloatOverlay;
use i_overlay::float::simplify::SimplifyShape;
use i_overlay::mesh::float::outline::offset::OutlineOffset;
use i_overlay::mesh::float::style::{LineJoin, OutlineStyle};
use serde::{Deserialize, Serialize};

use crate::model::NestPartSpec;

pub type Pt2 = [f64; 2];
pub type Polygon2D = Vec<Pt2>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OffsetJoin {
    Miter,
    #[default]
    Round,
    Bevel,
}

/// Signed area of a simple polygon (> 0 for CCW, < 0 for CW).
pub fn signed_area(poly: &[Pt2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Remove non-finite and consecutive near-duplicate vertices; drop closing duplicate if present.
pub fn clean_polygon(poly: &[Pt2]) -> Polygon2D {
    let mut out: Polygon2D = Vec::with_capacity(poly.len());
    for &p in poly {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if let Some(&last) = out.last() {
            if (p[0] - last[0]).hypot(p[1] - last[1]) < 1e-7 {
                continue;
            }
        }
        out.push(p);
    }
    if out.len() >= 2 {
        let first = out[0];
        let last = out[out.len() - 1];
        if (first[0] - last[0]).hypot(first[1] - last[1]) < 1e-7 {
            out.pop();
        }
    }
    out
}

pub fn ensure_ccw(poly: &[Pt2]) -> Polygon2D {
    let mut p = clean_polygon(poly);
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    p
}

pub fn ensure_cw(poly: &[Pt2]) -> Polygon2D {
    let mut p = clean_polygon(poly);
    if signed_area(&p) > 0.0 {
        p.reverse();
    }
    p
}

pub fn polygon_bounds(poly: &[Pt2]) -> Option<[f64; 4]> {
    let mut x0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut any = false;
    for &[x, y] in poly {
        if x.is_finite() && y.is_finite() {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            any = true;
        }
    }
    if any {
        Some([x0, x1, y0, y1])
    } else {
        None
    }
}

pub fn point_in_polygon(pt: Pt2, poly: &[Pt2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let yi = poly[i][1];
        let xj = poly[j][0];
        let yj = poly[j][1];
        let intersect = ((yi > pt[1]) != (yj > pt[1]))
            && (pt[0] < (xj - xi) * (pt[1] - yi) / ((yj - yi) + 1e-30) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Remove self-intersections and normalize a raw polygon into clean simple CCW outer loops.
pub fn simplify_polygon(poly: &[Pt2]) -> Vec<Polygon2D> {
    let clean = clean_polygon(poly);
    if clean.len() < 3 {
        return Vec::new();
    }
    let shapes = clean.simplify_shape(FillRule::EvenOdd);
    shapes
        .into_iter()
        .filter_map(|shape| shape.into_iter().next())
        .map(|loop_pts| ensure_ccw(&loop_pts))
        .filter(|p| p.len() >= 3 && signed_area(p).abs() > 1e-4)
        .collect()
}

/// Offset a closed 2D polygon by `delta` (`> 0` expands outward, `< 0` shrinks inward).
///
/// Automatically cleans self-intersections and splits pinched regions into clean simple polygons.
pub fn offset_polygon(poly: &[Pt2], delta: f64, join: OffsetJoin) -> Vec<Polygon2D> {
    if !delta.is_finite() {
        return Vec::new();
    }
    let clean_loops = simplify_polygon(poly);
    if clean_loops.is_empty() {
        return Vec::new();
    }
    if delta.abs() <= 1e-9 {
        return clean_loops;
    }

    let line_join = match join {
        OffsetJoin::Miter => LineJoin::Miter(0.12),
        OffsetJoin::Round => LineJoin::Round(0.18),
        OffsetJoin::Bevel => LineJoin::Bevel,
    };

    // In i_overlay 9.5, outer contours are CCW so positive `delta` expands outward and negative shrinks inward.
    let style = OutlineStyle::new(delta).line_join(line_join);
    let mut result = Vec::new();
    for ccw_loop in clean_loops {
        let shapes = ccw_loop.outline(&style);
        for shape in shapes {
            if let Some(outer) = shape.into_iter().next() {
                let norm = ensure_ccw(&outer);
                if norm.len() >= 3 && signed_area(&norm).abs() > 1e-3 {
                    result.push(norm);
                }
            }
        }
    }
    result
}

/// Compute boolean difference `A \ B` for 2D regions (returns shapes as `(outer_ccw, holes_cw)`).
pub fn boolean_difference(
    outers: &[Polygon2D],
    subtract: &[Polygon2D],
) -> Vec<(Polygon2D, Vec<Polygon2D>)> {
    let subj: Vec<Polygon2D> = outers.iter().map(|p| ensure_ccw(p)).collect();
    if subj.is_empty() {
        return Vec::new();
    }
    if subtract.is_empty() {
        return outers
            .iter()
            .map(|p| (ensure_ccw(p), Vec::new()))
            .filter(|(p, _)| p.len() >= 3 && signed_area(p).abs() > 1e-3)
            .collect();
    }
    let clip: Vec<Polygon2D> = subtract.iter().map(|p| ensure_ccw(p)).collect();
    let shapes = FloatOverlay::with_subj_and_clip(&subj, &clip)
        .overlay(OverlayRule::Difference, FillRule::EvenOdd);

    let mut out = Vec::new();
    for shape in shapes {
        if let Some((first, rest)) = shape.split_first() {
            let outer = ensure_ccw(first);
            if outer.len() >= 3 && signed_area(&outer).abs() > 1e-3 {
                let holes: Vec<Polygon2D> = rest
                    .iter()
                    .map(|h| ensure_cw(h))
                    .filter(|h| h.len() >= 3 && signed_area(h).abs() > 1e-3)
                    .collect();
                out.push((outer, holes));
            }
        }
    }
    out
}

/// Check whether two 2D polygons intersect with non-trivial area.
pub fn polygons_overlap(a: &[Pt2], b: &[Pt2]) -> bool {
    let Some([ax0, ax1, ay0, ay1]) = polygon_bounds(a) else {
        return false;
    };
    let Some([bx0, bx1, by0, by1]) = polygon_bounds(b) else {
        return false;
    };
    if ax1 <= bx0 + 1e-6 || bx1 <= ax0 + 1e-6 || ay1 <= by0 + 1e-6 || by1 <= ay0 + 1e-6 {
        return false;
    }
    let pa = ensure_ccw(a);
    let pb = ensure_ccw(b);
    let inter = FloatOverlay::with_subj_and_clip(&pa, &pb)
        .overlay(OverlayRule::Intersect, FillRule::EvenOdd);
    inter.iter().any(|shape| {
        shape
            .first()
            .map(|loop_pts| signed_area(loop_pts).abs() > 1e-3)
            .unwrap_or(false)
    })
}

/// Generate concentric pocket offset rings (outer wall inset by `tool_radius`,
/// islands expanded by `tool_radius`, then stepped inward by `stepover`).
///
/// Returned rings are ordered **inside-out** (innermost cores first, finishing wall ring last)
/// so cutting loads build smoothly from an entry pocket outward.
pub fn generate_concentric_pocket_rings(
    outer: &[Pt2],
    islands: &[Polygon2D],
    tool_radius: f64,
    stepover: f64,
) -> Vec<Polygon2D> {
    if tool_radius <= 0.0 || stepover <= 0.0 || !tool_radius.is_finite() || !stepover.is_finite() {
        return Vec::new();
    }

    let step = stepover.clamp(0.1 * tool_radius, 1.9 * tool_radius);
    let initial_outer = offset_polygon(outer, -tool_radius, OffsetJoin::Round);
    if initial_outer.is_empty() {
        return Vec::new();
    }

    let mut expanded_islands: Vec<Polygon2D> = Vec::new();
    for isl in islands {
        expanded_islands.extend(offset_polygon(isl, tool_radius, OffsetJoin::Round));
    }

    let mut levels: Vec<Vec<Polygon2D>> = Vec::new();
    let base_regions = boolean_difference(&initial_outer, &expanded_islands);
    if base_regions.is_empty() {
        return Vec::new();
    }

    // Collect boundary loops for level 0 (outermost cleared boundary + island cleanup loops)
    let mut current_outers: Vec<Polygon2D> = Vec::new();
    let mut level0_loops: Vec<Polygon2D> = Vec::new();
    for (o, holes) in &base_regions {
        current_outers.push(o.clone());
        level0_loops.push(o.clone());
        for h in holes {
            level0_loops.push(ensure_ccw(h));
        }
    }
    levels.push(level0_loops);

    let mut cur_islands = expanded_islands;
    for _iter in 0..256 {
        let mut next_outers: Vec<Polygon2D> = Vec::new();
        for poly in &current_outers {
            next_outers.extend(offset_polygon(poly, -step, OffsetJoin::Round));
        }
        if next_outers.is_empty() {
            break;
        }
        let mut next_islands: Vec<Polygon2D> = Vec::new();
        for isl in &cur_islands {
            next_islands.extend(offset_polygon(isl, step, OffsetJoin::Round));
        }
        let regs = boolean_difference(&next_outers, &next_islands);
        if regs.is_empty() {
            break;
        }
        let mut lvl_loops: Vec<Polygon2D> = Vec::new();
        let mut next_seed: Vec<Polygon2D> = Vec::new();
        for (o, holes) in regs {
            next_seed.push(o.clone());
            lvl_loops.push(o);
            for h in holes {
                lvl_loops.push(ensure_ccw(&h));
            }
        }
        levels.push(lvl_loops);
        current_outers = next_seed;
        cur_islands = next_islands;
    }

    // Order inside-out: deepest core first, wall boundary last.
    levels.reverse();
    levels.into_iter().flatten().collect()
}

/// Generate a safe trochoidal pocket clearing path inside the tool-radius-inset boundary.
///
/// Sweeps overlapping circular trochoidal loops across horizontal lanes clipped strictly inside
/// the inset pocket polygon (and outside expanded islands), followed by a clean finish wall pass.
pub fn generate_trochoidal_pocket_paths(
    outer: &[Pt2],
    islands: &[Polygon2D],
    tool_radius: f64,
    stepover: f64,
) -> Vec<Vec<Pt2>> {
    if tool_radius <= 0.0 || !tool_radius.is_finite() {
        return Vec::new();
    }
    let inset_outers = offset_polygon(outer, -tool_radius, OffsetJoin::Round);
    if inset_outers.is_empty() {
        return Vec::new();
    }
    let mut expanded_islands = Vec::new();
    for isl in islands {
        expanded_islands.extend(offset_polygon(isl, tool_radius, OffsetJoin::Round));
    }
    let regions = boolean_difference(&inset_outers, &expanded_islands);
    if regions.is_empty() {
        return Vec::new();
    }

    let mut paths: Vec<Vec<Pt2>> = Vec::new();
    let tro_radius = (tool_radius * 0.45).max(0.5);
    let pitch = stepover.clamp(0.15 * tool_radius, 0.55 * tool_radius);
    let lane_spacing = (tro_radius * 1.45).max(pitch);
    let loop_samples = 16usize;

    for (region_outer, region_holes) in &regions {
        let Some([x0, x1, y0, y1]) = polygon_bounds(region_outer) else {
            continue;
        };
        let mut y = y0 + tro_radius;
        let mut dir = 1.0_f64;
        while y <= y1 - tro_radius + 1e-6 {
            let mut lane_pts: Vec<Pt2> = Vec::new();
            let (xs, xe) = if dir > 0.0 {
                (x0 + tro_radius, x1 - tro_radius)
            } else {
                (x1 - tro_radius, x0 + tro_radius)
            };
            let span = (xe - xs).abs();
            let n_steps = ((span / pitch).ceil() as usize).clamp(1, 512);
            for k in 0..=n_steps {
                let cx = xs + (xe - xs) * (k as f64 / n_steps as f64);
                let cy = y;
                let mut loop_inside = true;
                let mut loop_ring = Vec::with_capacity(loop_samples + 1);
                for s in 0..=loop_samples {
                    let ang = TAU * (s as f64) / (loop_samples as f64);
                    let pt = [cx + tro_radius * ang.cos(), cy + tro_radius * ang.sin()];
                    let in_outer = point_in_polygon(pt, region_outer);
                    let in_hole = region_holes.iter().any(|h| point_in_polygon(pt, h));
                    if !in_outer || in_hole {
                        loop_inside = false;
                        break;
                    }
                    loop_ring.push(pt);
                }
                if loop_inside {
                    lane_pts.extend(loop_ring);
                } else if lane_pts.len() >= 2 {
                    paths.push(std::mem::take(&mut lane_pts));
                }
            }
            if lane_pts.len() >= 2 {
                paths.push(lane_pts);
            }
            y += lane_spacing;
            dir = -dir;
        }
        // Finish contour pass around outer wall and islands
        let mut wall = region_outer.clone();
        if let Some(&first) = region_outer.first() {
            wall.push(first);
        }
        paths.push(wall);
        for hole in region_holes {
            let mut h = ensure_ccw(hole);
            if let Some(&first) = h.first() {
                h.push(first);
            }
            paths.push(h);
        }
    }
    paths
}

/// Generate a helical ramp entry from `z_start` down to `z_target` around `(cx, cy)`.
pub fn generate_helical_entry(
    cx: f64,
    cy: f64,
    helix_radius: f64,
    z_start: f64,
    z_target: f64,
    ramp_angle_deg: f64,
) -> Vec<[f64; 3]> {
    let r = helix_radius.max(0.25);
    let dz_total = (z_start - z_target).max(0.0);
    if dz_total <= 1e-6 {
        return vec![[cx + r, cy, z_target]];
    }
    let tan_a = ramp_angle_deg.clamp(1.0, 15.0).to_radians().tan();
    let dz_per_rev = (TAU * r * tan_a).max(0.25);
    let revs = (dz_total / dz_per_rev).ceil().clamp(1.0, 40.0);
    let steps_per_rev = 24usize;
    let total_steps = (revs as usize) * steps_per_rev;

    let mut pts = Vec::with_capacity(total_steps + steps_per_rev + 2);
    for i in 0..=total_steps {
        let t = (i as f64) / (total_steps as f64);
        let ang = t * revs * TAU;
        let z = z_start - t * dz_total;
        pts.push([cx + r * ang.cos(), cy + r * ang.sin(), z]);
    }
    // Flat clean-up circle at z_target
    for i in 1..=steps_per_rev {
        let ang = (i as f64) * TAU / (steps_per_rev as f64);
        pts.push([cx + r * ang.cos(), cy + r * ang.sin(), z_target]);
    }
    pts
}

/// Generate a zigzag linear ramp entry along the first edge of `contour` down to `z_target`.
pub fn generate_ramp_entry(
    contour: &[Pt2],
    z_start: f64,
    z_target: f64,
    ramp_angle_deg: f64,
) -> Vec<[f64; 3]> {
    if contour.len() < 2 {
        let p = contour.first().copied().unwrap_or([0.0, 0.0]);
        return vec![[p[0], p[1], z_start], [p[0], p[1], z_target]];
    }
    let a = contour[0];
    let b = contour[1];
    let edge_len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0);
    let dz_total = (z_start - z_target).max(0.0);
    if dz_total <= 1e-6 {
        return vec![[a[0], a[1], z_target]];
    }
    let tan_a = ramp_angle_deg.clamp(1.0, 15.0).to_radians().tan();
    let dz_per_leg = (edge_len * tan_a).max(0.25);
    let legs = ((dz_total / dz_per_leg).ceil() as usize).clamp(1, 40);
    let mut pts = Vec::with_capacity(legs + 2);
    pts.push([a[0], a[1], z_start]);
    for k in 1..=legs {
        let z = z_start - dz_total * (k as f64 / legs as f64);
        let p = if k % 2 == 1 { b } else { a };
        pts.push([p[0], p[1], z]);
    }
    if legs % 2 == 1 {
        pts.push([a[0], a[1], z_target]);
    }
    pts
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NestedPlacement {
    pub part_name: String,
    pub instance_index: usize,
    pub translate_x: f64,
    pub translate_y: f64,
    pub rotation_deg: f64,
    pub placed_contour: Polygon2D,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NestLayout {
    pub sheet_width: f64,
    pub sheet_height: f64,
    pub placements: Vec<NestedPlacement>,
    pub unplaced_parts: Vec<String>,
    pub utilization_percent: f64,
}

fn rotate_and_normalize(poly: &[Pt2], deg: f64) -> (Polygon2D, f64, f64) {
    let rad = deg.to_radians();
    let (s, c) = rad.sin_cos();
    let mut rot: Polygon2D = poly
        .iter()
        .map(|&[x, y]| [x * c - y * s, x * s + y * c])
        .collect();
    let Some([x0, x1, y0, y1]) = polygon_bounds(&rot) else {
        return (Vec::new(), 0.0, 0.0);
    };
    for p in &mut rot {
        p[0] -= x0;
        p[1] -= y0;
    }
    (rot, x1 - x0, y1 - y0)
}

/// 2D true-shape sheet nesting with 90-deg rotations, bottom-left placement, and exact
/// `i_overlay` polygon collision checks with part-to-part `spacing`.
pub fn nest_parts_2d(
    sheet_width: f64,
    sheet_height: f64,
    parts: &[NestPartSpec],
    spacing: f64,
) -> NestLayout {
    let gap = spacing.max(0.0);
    let mut items: Vec<(String, usize, Polygon2D, f64)> = Vec::new();
    for spec in parts {
        let norm = ensure_ccw(&spec.contour);
        let area = signed_area(&norm).abs();
        if norm.len() < 3 || area < 1e-3 {
            continue;
        }
        for inst in 0..spec.quantity.max(1) {
            items.push((spec.name.clone(), inst, norm.clone(), area));
        }
    }
    // Largest-area-first heuristic for higher sheet utilization.
    items.sort_by(|a, b| b.3.total_cmp(&a.3));

    let mut placements: Vec<NestedPlacement> = Vec::new();
    let mut inflated_placed: Vec<Polygon2D> = Vec::new();
    let mut unplaced_parts: Vec<String> = Vec::new();
    let mut used_area = 0.0;

    let step_grid = (gap.max(2.0)).min((sheet_width.min(sheet_height) / 16.0).max(1.0));

    for (name, inst, poly, area) in items {
        let mut best: Option<(f64, f64, f64, Polygon2D, Polygon2D)> = None;
        for &rot_deg in &[0.0_f64, 90.0_f64] {
            let (base_rot, w, h) = rotate_and_normalize(&poly, rot_deg);
            if w + 2.0 * gap > sheet_width + 1e-6 || h + 2.0 * gap > sheet_height + 1e-6 {
                continue;
            }
            let max_x = (sheet_width - w - gap).max(gap);
            let max_y = (sheet_height - h - gap).max(gap);

            // Candidate positions: shelf grid + anchor offsets from existing placements
            let mut cand_y: Vec<f64> = vec![gap];
            let mut cand_x: Vec<f64> = vec![gap];
            for p in &placements {
                if let Some([_, px1, _, py1]) = polygon_bounds(&p.placed_contour) {
                    if px1 + gap <= max_x + 1e-6 {
                        cand_x.push(px1 + gap);
                    }
                    if py1 + gap <= max_y + 1e-6 {
                        cand_y.push(py1 + gap);
                    }
                }
            }
            let mut gy = gap;
            while gy <= max_y + 1e-6 {
                cand_y.push(gy);
                gy += step_grid;
            }
            let mut gx = gap;
            while gx <= max_x + 1e-6 {
                cand_x.push(gx);
                gx += step_grid;
            }
            cand_y.sort_by(|a, b| a.total_cmp(b));
            cand_y.dedup_by(|a, b| (*a - *b).abs() < 0.25);
            cand_x.sort_by(|a, b| a.total_cmp(b));
            cand_x.dedup_by(|a, b| (*a - *b).abs() < 0.25);

            'search: for &ty in &cand_y {
                if ty + h + gap > sheet_height + 1e-6 {
                    continue;
                }
                for &tx in &cand_x {
                    if tx + w + gap > sheet_width + 1e-6 {
                        continue;
                    }
                    let moved: Polygon2D =
                        base_rot.iter().map(|&[x, y]| [x + tx, y + ty]).collect();
                    let inflated = if gap > 1e-4 {
                        offset_polygon(&moved, gap * 0.49, OffsetJoin::Bevel)
                            .into_iter()
                            .next()
                            .unwrap_or_else(|| moved.clone())
                    } else {
                        moved.clone()
                    };
                    if !inflated_placed
                        .iter()
                        .any(|ex| polygons_overlap(&inflated, ex))
                    {
                        let score = ty * sheet_width + tx;
                        let better = best
                            .as_ref()
                            .map(|(bs, _, _, _, _)| score < *bs)
                            .unwrap_or(true);
                        if better {
                            best = Some((score, tx, ty, moved, inflated));
                        }
                        break 'search;
                    }
                }
            }
        }

        if let Some((_, tx, ty, moved, inflated)) = best {
            let rot_deg = 0.0; // Rotation already baked into `moved`
            used_area += area;
            inflated_placed.push(inflated);
            placements.push(NestedPlacement {
                part_name: name,
                instance_index: inst,
                translate_x: (tx * 1000.0).round() / 1000.0,
                translate_y: (ty * 1000.0).round() / 1000.0,
                rotation_deg: rot_deg,
                placed_contour: moved,
            });
        } else {
            unplaced_parts.push(format!("{name}#{inst}"));
        }
    }

    let sheet_area = (sheet_width * sheet_height).max(1.0);
    let util = ((used_area / sheet_area) * 100.0).clamp(0.0, 100.0);
    NestLayout {
        sheet_width,
        sheet_height,
        placements,
        unplaced_parts,
        utilization_percent: (util * 100.0).round() / 100.0,
    }
}

/// Adaptive chord-tolerance arc discretization (`chord_tol <= 0.002 mm` default).
pub fn discretize_arc_2d(
    cx: f64,
    cy: f64,
    radius: f64,
    start_rad: f64,
    end_rad: f64,
    ccw: bool,
    chord_tol_mm: f64,
) -> Vec<Pt2> {
    let r = radius.abs();
    if r <= 1e-9 || !r.is_finite() {
        return Vec::new();
    }
    let tol = chord_tol_mm.clamp(1e-4, 0.05);
    let mut sweep = if ccw {
        let mut d = (end_rad - start_rad).rem_euclid(TAU);
        if d <= 1e-9 {
            d = TAU;
        }
        d
    } else {
        let mut d = (start_rad - end_rad).rem_euclid(TAU);
        if d <= 1e-9 {
            d = TAU;
        }
        -d
    };
    if !sweep.is_finite() {
        sweep = if ccw { PI } else { -PI };
    }
    let cos_half = (1.0 - tol / r).clamp(-1.0, 1.0);
    let max_dtheta = (2.0 * cos_half.acos()).max(0.005);
    let n = ((sweep.abs() / max_dtheta).ceil() as usize).clamp(2, 2048);
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let ang = start_rad + sweep * (i as f64 / n as f64);
        pts.push([cx + r * ang.cos(), cy + r * ang.sin()]);
    }
    pts
}
