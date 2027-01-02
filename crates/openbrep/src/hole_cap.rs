//! Automatic technological hole capping (`cap_holes`) for gouge-free 3X/5X CNC milling.
//!
//! Detects internal cylindrical holes via pure-Rust AFR, generates thin cylindrical cap solids
//! flush with (or slightly recessed below) each hole's open entry end (never at a blind bottom!),
//! and returns both a combined `BRepSolid` compound and clean ISO 10303-21 STEP AP214 bytes.

use serde::{Deserialize, Serialize};

use crate::afr::recognize_features;
use crate::cad::{compound, make_cylinder, BRepSolid};
use crate::error::{OpenBrepError, Result};
use crate::math::{Frame3D, Vec3};
use crate::step_model::BRepModel;
use crate::step_writer::export_solid_to_step_bytes;
use crate::tessellate::{tessellate_model, TessellationOptions};

/// Configuration for automatic hole capping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoleCapOptions {
    /// Optional explicit 0-based hole indices from AFR (when `None`, all matching holes are capped).
    pub hole_indices: Option<Vec<usize>>,
    /// Minimum hole diameter in mm (default: 1.0).
    pub min_diameter_mm: f64,
    /// Maximum hole diameter in mm (default: 80.0).
    pub max_diameter_mm: f64,
    /// Cap cylinder thickness in mm (default: 0.5).
    pub cap_thickness_mm: f64,
    /// Slight recess below the entry plane in mm so DropCutter passes never hit an elevated lip (default: 0.02).
    pub recess_mm: f64,
    /// When `true`, cap only Z-aligned holes (`|axis.z| >= 0.96`).
    pub z_only: bool,
}

impl Default for HoleCapOptions {
    fn default() -> Self {
        Self {
            hole_indices: None,
            min_diameter_mm: 1.0,
            max_diameter_mm: 80.0,
            cap_thickness_mm: 0.5,
            recess_mm: 0.02,
            z_only: false,
        }
    }
}

/// Metadata describing one generated technological hole cap cylinder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoleCapSpec {
    pub hole_id: String,
    pub center: [f64; 3],
    pub axis: [f64; 3],
    pub diameter_mm: f64,
    pub depth_mm: f64,
    /// `"through"` or `"blind"`
    pub kind: String,
    pub cap_thickness_mm: f64,
    pub z_top: f64,
}

/// Summary report returned by `cap_holes_solid` / `cap_holes_step`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoleCapReport {
    pub holes_detected: usize,
    pub holes_capped: usize,
    pub caps: Vec<HoleCapSpec>,
    pub notes: Vec<String>,
}

fn validate_opts(opts: &HoleCapOptions) -> Result<()> {
    for (name, val) in [
        ("min_diameter_mm", opts.min_diameter_mm),
        ("max_diameter_mm", opts.max_diameter_mm),
        ("cap_thickness_mm", opts.cap_thickness_mm),
        ("recess_mm", opts.recess_mm),
    ] {
        if !val.is_finite() {
            return Err(OpenBrepError::GeometryError(format!(
                "non-finite {name} in HoleCapOptions"
            )));
        }
    }
    if opts.min_diameter_mm <= 0.0
        || opts.max_diameter_mm < opts.min_diameter_mm
        || opts.max_diameter_mm > 5000.0
    {
        return Err(OpenBrepError::GeometryError(
            "hole diameter bounds must satisfy 0 < min_diameter_mm <= max_diameter_mm <= 5000"
                .into(),
        ));
    }
    if !(0.05..=100.0).contains(&opts.cap_thickness_mm) {
        return Err(OpenBrepError::GeometryError(
            "cap_thickness_mm must be in [0.05, 100.0]".into(),
        ));
    }
    if !(0.0..=50.0).contains(&opts.recess_mm) {
        return Err(OpenBrepError::GeometryError(
            "recess_mm must be in [0.0, 50.0]".into(),
        ));
    }
    Ok(())
}

/// Detect internal cylindrical holes on a `BRepSolid` and attach thin technological cap cylinders.
pub fn cap_holes_solid(
    solid: &BRepSolid,
    opts: &HoleCapOptions,
) -> Result<(BRepSolid, HoleCapReport)> {
    validate_opts(opts)?;
    let model = solid.to_brep_model();
    let tess = tessellate_model(
        &model,
        TessellationOptions {
            deflection_mm: 0.08,
            extract_edges: false,
            ..TessellationOptions::default()
        },
    );
    let afr = recognize_features(&model, &tess);

    let mut caps: Vec<HoleCapSpec> = Vec::new();
    let mut cap_solids: Vec<BRepSolid> = Vec::new();
    let mut eligible_count = 0usize;

    for (idx, h) in afr.holes.iter().enumerate() {
        if h.diameter_mm < opts.min_diameter_mm || h.diameter_mm > opts.max_diameter_mm {
            continue;
        }
        let ax = Vec3::new(h.axis[0], h.axis[1], h.axis[2]).normalize_or(Vec3::Z);
        if opts.z_only && ax.z.abs() < 0.96 {
            continue;
        }
        eligible_count += 1;
        if let Some(ref wanted) = opts.hole_indices {
            if !wanted.contains(&idx) {
                continue;
            }
        }

        let r = 0.5 * h.diameter_mm;
        let cap_t = opts.cap_thickness_mm.min(h.depth_mm.max(0.1));
        let rec = opts.recess_mm;

        // `h.top_point` is always the open entry end (and `ax` points outward from bottom toward entry)
        let entry_pt = Vec3::new(h.top_point[0], h.top_point[1], h.top_point[2]);
        let top_pt = entry_pt.sub(ax.scale(rec));
        let base_pt = top_pt.sub(ax.scale(cap_t));

        let cap_frame = Frame3D::from_axes(base_pt, Some(ax), None);
        let mut cap_cyl = make_cylinder(r, cap_t, cap_frame)?;
        cap_cyl.name = format!("hole_cap_{}", caps.len() + 1);
        cap_solids.push(cap_cyl);

        caps.push(HoleCapSpec {
            hole_id: format!("hole_cap_{}", caps.len() + 1),
            center: [round3(top_pt.x), round3(top_pt.y), round3(top_pt.z)],
            axis: [round5(ax.x), round5(ax.y), round5(ax.z)],
            diameter_mm: round3(h.diameter_mm),
            depth_mm: round3(h.depth_mm),
            kind: if h.is_through {
                "through".to_owned()
            } else {
                "blind".to_owned()
            },
            cap_thickness_mm: round3(cap_t),
            z_top: round3(top_pt.z),
        });
    }

    let mut notes = Vec::new();
    let result_solid = if cap_solids.is_empty() {
        notes.push("No internal cylindrical holes matching filter were detected.".to_owned());
        solid.clone()
    } else {
        notes.push(format!(
            "Generated {} technological hole cap(s) for gouge-free 3X/5X surface milling.",
            cap_solids.len()
        ));
        let mut parts = Vec::with_capacity(1 + cap_solids.len());
        parts.push(solid.clone());
        parts.extend(cap_solids);
        compound(parts, format!("{}_capped", solid.name))?
    };

    let report = HoleCapReport {
        holes_detected: eligible_count,
        holes_capped: caps.len(),
        caps,
        notes,
    };
    Ok((result_solid, report))
}

/// Detect and cap holes directly from raw STEP bytes, returning `(capped_step_bytes, report)`.
pub fn cap_holes_step(
    step_bytes: &[u8],
    opts: &HoleCapOptions,
) -> Result<(Vec<u8>, HoleCapReport)> {
    validate_opts(opts)?;
    let model = BRepModel::from_step_bytes(step_bytes)?;
    let solid = BRepSolid::from_brep_model("CappedPart", &model);
    let (capped, report) = cap_holes_solid(&solid, opts)?;
    let bytes = export_solid_to_step_bytes(&capped)?;
    Ok((bytes, report))
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round5(v: f64) -> f64 {
    (v * 100_000.0).round() / 100_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boolean::boolean_cut;
    use crate::cad::{make_box, make_cylinder};

    #[test]
    fn test_cap_holes_on_plate_with_through_and_blind_holes() {
        let plate = make_box(80.0, 60.0, 20.0, Frame3D::default()).unwrap();
        let h1 = make_cylinder(
            5.0,
            30.0,
            Frame3D::from_axes(Vec3::new(25.0, 30.0, -5.0), Some(Vec3::Z), Some(Vec3::X)),
        )
        .unwrap();
        let h2 = make_cylinder(
            4.0,
            12.0,
            Frame3D::from_axes(Vec3::new(55.0, 30.0, 10.0), Some(Vec3::Z), Some(Vec3::X)),
        )
        .unwrap();
        let p1 = boolean_cut(&plate, &h1).unwrap();
        let p2 = boolean_cut(&p1, &h2).unwrap();

        let (capped, rep) = cap_holes_solid(&p2, &HoleCapOptions::default()).unwrap();
        assert_eq!(rep.holes_detected, 2);
        assert_eq!(rep.holes_capped, 2);
        assert!(capped.volume() > p2.volume());
    }
}
