//! Pure Rust ASCII DXF R2010 (`AC1024`) reader and writer (0% Python / ezdxf).
//!
//! Supports `LINE`, `ARC`, `CIRCLE`, and `LWPOLYLINE` (including `42` bulge arcs)
//! plus automatic closed 2D contour stitching for direct CAM Profile/Pocket/Nesting input.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::offset2d::{clean_polygon, discretize_arc_2d, ensure_ccw, Polygon2D, Pt2};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DxfEntity {
    Line {
        layer: String,
        start: Pt2,
        end: Pt2,
    },
    Arc {
        layer: String,
        center: Pt2,
        radius: f64,
        start_angle_deg: f64,
        end_angle_deg: f64,
    },
    Circle {
        layer: String,
        center: Pt2,
        radius: f64,
    },
    LwPolyline {
        layer: String,
        closed: bool,
        /// `(x, y, bulge)` per vertex.
        vertices: Vec<[f64; 3]>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DxfDocument {
    pub entities: Vec<DxfEntity>,
}

/// Parse an ASCII DXF file (R12..R2018+) extracting `LINE`, `ARC`, `CIRCLE`, `LWPOLYLINE`.
pub fn parse_dxf(content: &str) -> Result<DxfDocument, String> {
    let lines: Vec<&str> = content.lines().map(|l| l.trim()).collect();
    if lines.len() < 4 {
        return Err("DXF content too short".to_string());
    }

    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut i = 0;
    while i + 1 < lines.len() {
        if let Ok(code) = lines[i].parse::<i32>() {
            pairs.push((code, lines[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut entities = Vec::new();
    let mut in_entities = false;
    let mut idx = 0usize;

    while idx < pairs.len() {
        let (code, val) = pairs[idx];
        if code == 0 && val.eq_ignore_ascii_case("SECTION") {
            if idx + 1 < pairs.len()
                && pairs[idx + 1].0 == 2
                && pairs[idx + 1].1.eq_ignore_ascii_case("ENTITIES")
            {
                in_entities = true;
                idx += 2;
                continue;
            }
        } else if code == 0 && val.eq_ignore_ascii_case("ENDSEC") {
            in_entities = false;
            idx += 1;
            continue;
        } else if code == 0 && val.eq_ignore_ascii_case("EOF") {
            break;
        }

        if in_entities && code == 0 {
            let etype = val.to_ascii_uppercase();
            idx += 1;
            let start_idx = idx;
            while idx < pairs.len() && pairs[idx].0 != 0 {
                idx += 1;
            }
            let slice = &pairs[start_idx..idx];
            match etype.as_str() {
                "LINE" => {
                    if let Some(ent) = parse_line(slice) {
                        entities.push(ent);
                    }
                }
                "ARC" => {
                    if let Some(ent) = parse_arc(slice) {
                        entities.push(ent);
                    }
                }
                "CIRCLE" => {
                    if let Some(ent) = parse_circle(slice) {
                        entities.push(ent);
                    }
                }
                "LWPOLYLINE" => {
                    if let Some(ent) = parse_lwpolyline(slice) {
                        entities.push(ent);
                    }
                }
                _ => {}
            }
            continue;
        }
        idx += 1;
    }

    Ok(DxfDocument { entities })
}

fn parse_f64(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_line(pairs: &[(i32, &str)]) -> Option<DxfEntity> {
    let mut layer = "0".to_string();
    let (mut x0, mut y0, mut x1, mut y1) = (0.0, 0.0, 0.0, 0.0);
    let (mut has_s, mut has_e) = (false, false);
    for &(c, v) in pairs {
        match c {
            8 => layer = v.to_string(),
            10 => {
                x0 = parse_f64(v)?;
                has_s = true;
            }
            20 => y0 = parse_f64(v)?,
            11 => {
                x1 = parse_f64(v)?;
                has_e = true;
            }
            21 => y1 = parse_f64(v)?,
            _ => {}
        }
    }
    if has_s && has_e {
        Some(DxfEntity::Line {
            layer,
            start: [x0, y0],
            end: [x1, y1],
        })
    } else {
        None
    }
}

fn parse_arc(pairs: &[(i32, &str)]) -> Option<DxfEntity> {
    let mut layer = "0".to_string();
    let (mut cx, mut cy, mut r) = (0.0, 0.0, 0.0);
    let (mut a0, mut a1) = (0.0, 360.0);
    for &(c, v) in pairs {
        match c {
            8 => layer = v.to_string(),
            10 => cx = parse_f64(v)?,
            20 => cy = parse_f64(v)?,
            40 => r = parse_f64(v)?,
            50 => a0 = parse_f64(v)?,
            51 => a1 = parse_f64(v)?,
            _ => {}
        }
    }
    if r > 1e-6 {
        Some(DxfEntity::Arc {
            layer,
            center: [cx, cy],
            radius: r,
            start_angle_deg: a0,
            end_angle_deg: a1,
        })
    } else {
        None
    }
}

fn parse_circle(pairs: &[(i32, &str)]) -> Option<DxfEntity> {
    let mut layer = "0".to_string();
    let (mut cx, mut cy, mut r) = (0.0, 0.0, 0.0);
    for &(c, v) in pairs {
        match c {
            8 => layer = v.to_string(),
            10 => cx = parse_f64(v)?,
            20 => cy = parse_f64(v)?,
            40 => r = parse_f64(v)?,
            _ => {}
        }
    }
    if r > 1e-6 {
        Some(DxfEntity::Circle {
            layer,
            center: [cx, cy],
            radius: r,
        })
    } else {
        None
    }
}

fn parse_lwpolyline(pairs: &[(i32, &str)]) -> Option<DxfEntity> {
    let mut layer = "0".to_string();
    let mut closed = false;
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut cur_x: Option<f64> = None;
    let mut cur_y: Option<f64> = None;
    let mut cur_b: f64 = 0.0;

    let flush = |verts: &mut Vec<[f64; 3]>, x: &mut Option<f64>, y: &mut Option<f64>, b: &mut f64| {
        if let (Some(xv), Some(yv)) = (*x, *y) {
            verts.push([xv, yv, *b]);
        }
        *x = None;
        *y = None;
        *b = 0.0;
    };

    for &(c, v) in pairs {
        match c {
            8 => layer = v.to_string(),
            70 => {
                if let Ok(flags) = v.parse::<i32>() {
                    closed = (flags & 1) != 0;
                }
            }
            10 => {
                if cur_x.is_some() {
                    flush(&mut vertices, &mut cur_x, &mut cur_y, &mut cur_b);
                }
                cur_x = parse_f64(v);
            }
            20 => cur_y = parse_f64(v),
            42 => cur_b = parse_f64(v).unwrap_or(0.0),
            _ => {}
        }
    }
    flush(&mut vertices, &mut cur_x, &mut cur_y, &mut cur_b);

    if vertices.len() >= 2 {
        Some(DxfEntity::LwPolyline {
            layer,
            closed,
            vertices,
        })
    } else {
        None
    }
}

fn bulge_segment_points(p0: Pt2, p1: Pt2, bulge: f64, chord_tol_mm: f64) -> Vec<Pt2> {
    if bulge.abs() < 1e-9 {
        return vec![p0, p1];
    }
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let chord = dx.hypot(dy);
    if chord < 1e-9 {
        return vec![p0];
    }
    let theta = 4.0 * bulge.atan();
    let half = 0.5 * theta;
    let sin_half = half.sin();
    if sin_half.abs() < 1e-9 {
        return vec![p0, p1];
    }
    let radius = (0.5 * chord / sin_half).abs();
    let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let perp = [-dy / chord, dx / chord];
    let offset = 0.5 * chord * ((1.0 - bulge * bulge) / (2.0 * bulge));
    let cx = mid[0] + perp[0] * offset;
    let cy = mid[1] + perp[1] * offset;
    let a0 = (p0[1] - cy).atan2(p0[0] - cx);
    let a1 = (p1[1] - cy).atan2(p1[0] - cx);
    discretize_arc_2d(cx, cy, radius, a0, a1, bulge > 0.0, chord_tol_mm)
}

/// Extract closed 2D CCW contours from a `DxfDocument`, stitching adjacent `LINE`/`ARC` chains.
pub fn extract_closed_contours(
    doc: &DxfDocument,
    chord_tol_mm: f64,
    stitch_tol_mm: f64,
) -> Vec<Polygon2D> {
    let tol = chord_tol_mm.clamp(0.0005, 0.05);
    let stitch = stitch_tol_mm.max(1e-4);
    let mut contours: Vec<Polygon2D> = Vec::new();
    let mut open_chains: Vec<Vec<Pt2>> = Vec::new();

    for ent in &doc.entities {
        match ent {
            DxfEntity::Circle { center, radius, .. } => {
                let mut pts = discretize_arc_2d(center[0], center[1], *radius, 0.0, TAU, true, tol);
                pts.pop();
                let c = ensure_ccw(&pts);
                if c.len() >= 3 {
                    contours.push(c);
                }
            }
            DxfEntity::LwPolyline {
                closed, vertices, ..
            } => {
                let mut pts: Vec<Pt2> = Vec::new();
                let n = vertices.len();
                let segs = if *closed { n } else { n.saturating_sub(1) };
                for i in 0..segs {
                    let a = vertices[i];
                    let b = vertices[(i + 1) % n];
                    let seg = bulge_segment_points([a[0], a[1]], [b[0], b[1]], a[2], tol);
                    if i == 0 {
                        pts.extend(seg);
                    } else {
                        pts.extend(seg.into_iter().skip(1));
                    }
                }
                let is_end_closed = pts.len() >= 3 && {
                    let f = pts[0];
                    let l = pts[pts.len() - 1];
                    (f[0] - l[0]).hypot(f[1] - l[1]) <= stitch
                };
                if *closed || is_end_closed {
                    let c = ensure_ccw(&pts);
                    if c.len() >= 3 {
                        contours.push(c);
                    }
                } else if pts.len() >= 2 {
                    open_chains.push(pts);
                }
            }
            DxfEntity::Line { start, end, .. } => {
                open_chains.push(vec![*start, *end]);
            }
            DxfEntity::Arc {
                center,
                radius,
                start_angle_deg,
                end_angle_deg,
                ..
            } => {
                let pts = discretize_arc_2d(
                    center[0],
                    center[1],
                    *radius,
                    start_angle_deg.to_radians(),
                    end_angle_deg.to_radians(),
                    true,
                    tol,
                );
                if pts.len() >= 2 {
                    open_chains.push(pts);
                }
            }
        }
    }

    // Greedily stitch open chains into closed contours
    let mut used = vec![false; open_chains.len()];
    for start_i in 0..open_chains.len() {
        if used[start_i] {
            continue;
        }
        used[start_i] = true;
        let mut chain = open_chains[start_i].clone();
        loop {
            let head = chain[0];
            let tail = chain[chain.len() - 1];
            if chain.len() >= 4 && (head[0] - tail[0]).hypot(head[1] - tail[1]) <= stitch {
                break;
            }
            let mut merged = false;
            for j in 0..open_chains.len() {
                if used[j] {
                    continue;
                }
                let cand = &open_chains[j];
                let c_head = cand[0];
                let c_tail = cand[cand.len() - 1];
                if (tail[0] - c_head[0]).hypot(tail[1] - c_head[1]) <= stitch {
                    chain.extend(cand.iter().skip(1).copied());
                    used[j] = true;
                    merged = true;
                    break;
                } else if (tail[0] - c_tail[0]).hypot(tail[1] - c_tail[1]) <= stitch {
                    chain.extend(cand.iter().rev().skip(1).copied());
                    used[j] = true;
                    merged = true;
                    break;
                }
            }
            if !merged {
                break;
            }
        }
        if chain.len() >= 3 {
            let head = chain[0];
            let tail = chain[chain.len() - 1];
            if (head[0] - tail[0]).hypot(head[1] - tail[1]) <= stitch {
                let c = ensure_ccw(&clean_polygon(&chain));
                if c.len() >= 3 {
                    contours.push(c);
                }
            }
        }
    }

    contours
}

/// Write a valid ASCII DXF R2010 (`AC1024`) document from closed polygons and explicit entities.
pub fn write_dxf_r2010(contours: &[Polygon2D], extra_entities: &[DxfEntity]) -> String {
    let mut out = String::with_capacity(2048);
    // HEADER section
    out.push_str(
        "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1024\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n",
    );
    // Minimal TABLES section with Layer 0
    out.push_str(
        "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n1\n0\nLAYER\n2\n0\n70\n0\n62\n7\n6\nCONTINUOUS\n0\nENDTAB\n0\nENDSEC\n",
    );
    // ENTITIES section
    out.push_str("0\nSECTION\n2\nENTITIES\n");

    let mut handle: u32 = 0x100;
    for poly in contours {
        let clean = clean_polygon(poly);
        if clean.len() < 2 {
            continue;
        }
        handle += 1;
        out.push_str(&format!(
            "0\nLWPOLYLINE\n5\n{handle:X}\n100\nAcDbEntity\n8\nCONTOUR\n100\nAcDbPolyline\n90\n{}\n70\n1\n",
            clean.len()
        ));
        for &[x, y] in &clean {
            out.push_str(&format!("10\n{x:.6}\n20\n{y:.6}\n"));
        }
    }

    for ent in extra_entities {
        handle += 1;
        match ent {
            DxfEntity::Line { layer, start, end } => {
                out.push_str(&format!(
                    "0\nLINE\n5\n{handle:X}\n100\nAcDbEntity\n8\n{layer}\n100\nAcDbLine\n10\n{:.6}\n20\n{:.6}\n30\n0.0\n11\n{:.6}\n21\n{:.6}\n31\n0.0\n",
                    start[0], start[1], end[0], end[1]
                ));
            }
            DxfEntity::Circle {
                layer,
                center,
                radius,
            } => {
                out.push_str(&format!(
                    "0\nCIRCLE\n5\n{handle:X}\n100\nAcDbEntity\n8\n{layer}\n100\nAcDbCircle\n10\n{:.6}\n20\n{:.6}\n30\n0.0\n40\n{:.6}\n",
                    center[0], center[1], radius
                ));
            }
            DxfEntity::Arc {
                layer,
                center,
                radius,
                start_angle_deg,
                end_angle_deg,
            } => {
                out.push_str(&format!(
                    "0\nARC\n5\n{handle:X}\n100\nAcDbEntity\n8\n{layer}\n100\nAcDbCircle\n10\n{:.6}\n20\n{:.6}\n30\n0.0\n40\n{:.6}\n100\nAcDbArc\n50\n{:.6}\n51\n{:.6}\n",
                    center[0], center[1], radius, start_angle_deg, end_angle_deg
                ));
            }
            DxfEntity::LwPolyline {
                layer,
                closed,
                vertices,
            } => {
                let flag = if *closed { 1 } else { 0 };
                out.push_str(&format!(
                    "0\nLWPOLYLINE\n5\n{handle:X}\n100\nAcDbEntity\n8\n{layer}\n100\nAcDbPolyline\n90\n{}\n70\n{flag}\n",
                    vertices.len()
                ));
                for &[x, y, b] in vertices {
                    out.push_str(&format!("10\n{x:.6}\n20\n{y:.6}\n"));
                    if b.abs() > 1e-9 {
                        out.push_str(&format!("42\n{b:.6}\n"));
                    }
                }
            }
        }
    }

    out.push_str("0\nENDSEC\n0\nEOF\n");
    out
}
