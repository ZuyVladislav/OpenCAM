//! Geometry & B-Rep loader abstraction (`BrepLoader`) with built-in Pure Rust `openbrep`
//! STEP (ISO 10303-21 AP203/AP214/AP242) B-Rep tessellation + STL (ASCII & Binary), OBJ,
//! JSON mesh loaders, and parametric stock meshes.

use openbrep::{heal_step, tessellate_model, BRepModel, StepHealOptions, TessellationOptions};

use crate::model::{StockSpec, TriMesh};

/// Pluggable B-Rep / mesh geometry loader interface.
pub trait BrepLoader: Send + Sync {
    fn loader_name(&self) -> &'static str;
    fn supports_extension(&self, ext: &str) -> bool;
    fn load_mesh(&self, bytes: &[u8], linear_deflection_mm: f64) -> Result<TriMesh, String>;
}

/// Registry of active geometry loaders (`openbrep` STEP, STL, OBJ, JSON by default).
pub struct BrepRegistry {
    loaders: Vec<Box<dyn BrepLoader>>,
}

impl Default for BrepRegistry {
    fn default() -> Self {
        Self::new_with_builtins()
    }
}

impl BrepRegistry {
    pub fn new_with_builtins() -> Self {
        let mut reg = Self {
            loaders: Vec::new(),
        };
        reg.register(Box::new(OpenBrepStepLoader));
        reg.register(Box::new(StlLoader));
        reg.register(Box::new(ObjLoader));
        reg.register(Box::new(JsonMeshLoader));
        reg
    }

    pub fn register(&mut self, loader: Box<dyn BrepLoader>) {
        self.loaders.push(loader);
    }

    pub fn registered_names(&self) -> Vec<&'static str> {
        self.loaders.iter().map(|l| l.loader_name()).collect()
    }

    pub fn load_by_extension(
        &self,
        ext: &str,
        bytes: &[u8],
        linear_deflection_mm: f64,
    ) -> Result<TriMesh, String> {
        let clean_ext = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        for loader in self.loaders.iter().rev() {
            if loader.supports_extension(&clean_ext) {
                return loader.load_mesh(bytes, linear_deflection_mm);
            }
        }
        Err(format!(
            "No BrepLoader registered for extension '.{clean_ext}' (available: {:?})",
            self.registered_names()
        ))
    }
}

/// Pure Rust STEP (ISO 10303-21 AP203/AP214/AP242) B-Rep loader backed by `openbrep`.
pub struct OpenBrepStepLoader;

impl BrepLoader for OpenBrepStepLoader {
    fn loader_name(&self) -> &'static str {
        "openbrep_step"
    }

    fn supports_extension(&self, ext: &str) -> bool {
        ext.eq_ignore_ascii_case("step") || ext.eq_ignore_ascii_case("stp")
    }

    fn load_mesh(&self, bytes: &[u8], linear_deflection_mm: f64) -> Result<TriMesh, String> {
        let model = match BRepModel::from_step_bytes(bytes) {
            Ok(m) if !m.faces.is_empty() => m,
            _ => {
                let healed = heal_step(bytes, &StepHealOptions::default())
                    .map_err(|e| format!("openbrep STEP heal failed: {e}"))?;
                let healed_bytes = healed
                    .healed_step_bytes
                    .ok_or_else(|| "openbrep STEP parse produced zero faces".to_string())?;
                BRepModel::from_step_bytes(&healed_bytes)
                    .map_err(|e| format!("openbrep STEP parse failed after heal: {e}"))?
            }
        };
        let defl = if linear_deflection_mm.is_finite() && linear_deflection_mm > 0.0 {
            linear_deflection_mm.clamp(0.01, 2.0)
        } else {
            0.15
        };
        let opts = TessellationOptions {
            deflection_mm: defl,
            max_grid_steps: if model.faces.len() > 250 { 20 } else { 48 },
            extract_edges: false,
        };
        let tess = tessellate_model(&model, opts);
        if tess.indices.len() < 3 {
            return Err("openbrep STEP tessellation produced zero triangles".to_string());
        }
        let mesh = TriMesh {
            vertices: tess.vertices,
            indices: tess.indices,
        };
        validate_mesh(&mesh)?;
        Ok(mesh)
    }
}

/// Pure Rust ASCII & Binary STL mesh loader.
pub struct StlLoader;

impl BrepLoader for StlLoader {
    fn loader_name(&self) -> &'static str {
        "stl"
    }

    fn supports_extension(&self, ext: &str) -> bool {
        ext.eq_ignore_ascii_case("stl")
    }

    fn load_mesh(&self, bytes: &[u8], _linear_deflection_mm: f64) -> Result<TriMesh, String> {
        parse_stl(bytes)
    }
}

/// Pure Rust Wavefront OBJ mesh loader (triangles & fan-triangulated n-gons).
pub struct ObjLoader;

impl BrepLoader for ObjLoader {
    fn loader_name(&self) -> &'static str {
        "obj"
    }

    fn supports_extension(&self, ext: &str) -> bool {
        ext.eq_ignore_ascii_case("obj")
    }

    fn load_mesh(&self, bytes: &[u8], _linear_deflection_mm: f64) -> Result<TriMesh, String> {
        let text = std::str::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 in OBJ: {e}"))?;
        parse_obj(text)
    }
}

/// Pure Rust JSON triangle mesh loader (`{"vertices": [...], "indices": [...]}`).
pub struct JsonMeshLoader;

impl BrepLoader for JsonMeshLoader {
    fn loader_name(&self) -> &'static str {
        "json_mesh"
    }

    fn supports_extension(&self, ext: &str) -> bool {
        ext.eq_ignore_ascii_case("json")
    }

    fn load_mesh(&self, bytes: &[u8], _linear_deflection_mm: f64) -> Result<TriMesh, String> {
        let mesh: TriMesh =
            serde_json::from_slice(bytes).map_err(|e| format!("Invalid JSON mesh: {e}"))?;
        validate_mesh(&mesh)?;
        Ok(mesh)
    }
}

pub fn validate_mesh(mesh: &TriMesh) -> Result<(), String> {
    if !mesh.vertices.len().is_multiple_of(3) {
        return Err("Mesh vertices length must be a multiple of 3".to_string());
    }
    if !mesh.indices.len().is_multiple_of(3) {
        return Err("Mesh indices length must be a multiple of 3".to_string());
    }
    let n_verts = (mesh.vertices.len() / 3) as u32;
    if mesh.vertices.iter().any(|v| !v.is_finite()) {
        return Err("Mesh contains non-finite vertex coordinate".to_string());
    }
    if let Some(&bad) = mesh.indices.iter().find(|&&idx| idx >= n_verts) {
        return Err(format!(
            "Mesh index {bad} out of bounds for {n_verts} vertices"
        ));
    }
    Ok(())
}

/// Parse either Binary or ASCII STL safely without `unsafe`.
pub fn parse_stl(bytes: &[u8]) -> Result<TriMesh, String> {
    if bytes.len() < 15 {
        return Err("STL buffer too small".to_string());
    }

    // Check binary STL exact size match first (robust against ASCII headers starting with "solid").
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(expected_len) = tri_count.checked_mul(50).and_then(|v| v.checked_add(84)) {
            if expected_len == bytes.len() && tri_count > 0 {
                return parse_binary_stl(bytes, tri_count);
            }
        }
    }

    if let Ok(text) = std::str::from_utf8(bytes) {
        if text.trim_start().starts_with("solid") || text.contains("facet normal") {
            return parse_ascii_stl(text);
        }
    }

    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if tri_count > 0 && bytes.len() >= 84 + tri_count.saturating_mul(50) {
            return parse_binary_stl(bytes, tri_count);
        }
    }

    Err("Unrecognized or truncated STL data".to_string())
}

fn parse_binary_stl(bytes: &[u8], tri_count: usize) -> Result<TriMesh, String> {
    let mut vertices = Vec::with_capacity(tri_count * 9);
    let mut indices = Vec::with_capacity(tri_count * 3);
    for t in 0..tri_count {
        let base = 84 + t * 50;
        if base + 50 > bytes.len() {
            return Err(format!("Truncated binary STL at triangle {t}"));
        }
        let mut tri_v = [0.0_f32; 9];
        let mut valid = true;
        for v in 0..3 {
            let v_off = base + 12 + v * 12;
            for c in 0..3 {
                let c_off = v_off + c * 4;
                let val = f32::from_le_bytes([
                    bytes[c_off],
                    bytes[c_off + 1],
                    bytes[c_off + 2],
                    bytes[c_off + 3],
                ]);
                if !val.is_finite() {
                    valid = false;
                }
                tri_v[v * 3 + c] = val;
            }
        }
        if valid {
            let base_idx = (vertices.len() / 3) as u32;
            vertices.extend_from_slice(&tri_v);
            indices.push(base_idx);
            indices.push(base_idx + 1);
            indices.push(base_idx + 2);
        }
    }
    if indices.is_empty() {
        return Err("Binary STL contained zero valid triangles".to_string());
    }
    Ok(TriMesh { vertices, indices })
}

fn parse_ascii_stl(text: &str) -> Result<TriMesh, String> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut pending: Vec<[f32; 3]> = Vec::with_capacity(3);

    for line in text.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("vertex") {
            let coords: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|tok| tok.parse::<f32>().ok())
                .collect();
            if coords.len() == 3 && coords.iter().all(|v| v.is_finite()) {
                pending.push([coords[0], coords[1], coords[2]]);
                if pending.len() == 3 {
                    let base = (vertices.len() / 3) as u32;
                    for p in pending.drain(..) {
                        vertices.extend_from_slice(&p);
                    }
                    indices.push(base);
                    indices.push(base + 1);
                    indices.push(base + 2);
                }
            }
        } else if lower.starts_with("endfacet") {
            pending.clear();
        }
    }

    if indices.is_empty() {
        return Err("ASCII STL contained zero valid triangles".to_string());
    }
    Ok(TriMesh { vertices, indices })
}

/// Parse Wavefront OBJ into a `TriMesh`.
pub fn parse_obj(text: &str) -> Result<TriMesh, String> {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        if tag == "v" {
            let vals: Vec<f32> = parts
                .take(3)
                .filter_map(|tok| tok.parse::<f32>().ok())
                .collect();
            if vals.len() == 3 && vals.iter().all(|v| v.is_finite()) {
                vertices.extend_from_slice(&vals);
            }
        } else if tag == "f" {
            let n_verts = (vertices.len() / 3) as isize;
            let mut face_idx = Vec::new();
            for tok in parts {
                let first = tok.split('/').next().unwrap_or("");
                if let Ok(raw_i) = first.parse::<isize>() {
                    let resolved = if raw_i > 0 {
                        raw_i - 1
                    } else if raw_i < 0 {
                        n_verts + raw_i
                    } else {
                        continue;
                    };
                    if resolved >= 0 && resolved < n_verts {
                        face_idx.push(resolved as u32);
                    }
                }
            }
            if face_idx.len() >= 3 {
                let v0 = face_idx[0];
                for w in face_idx[1..].windows(2) {
                    indices.push(v0);
                    indices.push(w[0]);
                    indices.push(w[1]);
                }
            }
        }
    }

    if indices.is_empty() {
        return Err("OBJ contained zero valid triangles".to_string());
    }
    Ok(TriMesh { vertices, indices })
}

/// Build an axis-aligned watertight box `TriMesh` (12 triangles, outward normals).
pub fn mesh_box(x_min: f64, x_max: f64, y_min: f64, y_max: f64, z_min: f64, z_max: f64) -> TriMesh {
    let (x0, x1) = (x_min as f32, x_max as f32);
    let (y0, y1) = (y_min as f32, y_max as f32);
    let (z0, z1) = (z_min as f32, z_max as f32);
    let vertices = vec![
        x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, // bottom 0..3
        x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1, // top 4..7
    ];
    let indices = vec![
        0, 2, 1, 0, 3, 2, // bottom (-Z)
        4, 5, 6, 4, 6, 7, // top (+Z)
        0, 1, 5, 0, 5, 4, // front (-Y)
        2, 3, 7, 2, 7, 6, // back (+Y)
        1, 2, 6, 1, 6, 5, // right (+X)
        3, 0, 4, 3, 4, 7, // left (-X)
    ];
    TriMesh { vertices, indices }
}

/// Build a parametric cylinder `TriMesh` along Z.
pub fn mesh_cylinder(z_min: f64, z_max: f64, radius: f64, segments: usize) -> TriMesh {
    let n = segments.clamp(6, 256);
    let mut vertices = Vec::with_capacity((2 * n + 2) * 3);
    let mut indices = Vec::with_capacity(4 * n * 3);

    // Center bottom (0) and center top (1)
    vertices.extend_from_slice(&[0.0, 0.0, z_min as f32]);
    vertices.extend_from_slice(&[0.0, 0.0, z_max as f32]);

    for i in 0..n {
        let ang = std::f64::consts::TAU * (i as f64) / (n as f64);
        let x = (radius * ang.cos()) as f32;
        let y = (radius * ang.sin()) as f32;
        vertices.extend_from_slice(&[x, y, z_min as f32]);
        vertices.extend_from_slice(&[x, y, z_max as f32]);
    }

    for i in 0..n {
        let next = (i + 1) % n;
        let b0 = (2 + 2 * i) as u32;
        let t0 = b0 + 1;
        let b1 = (2 + 2 * next) as u32;
        let t1 = b1 + 1;
        // Side quad
        indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
        // Bottom cap (-Z)
        indices.extend_from_slice(&[0, b1, b0]);
        // Top cap (+Z)
        indices.extend_from_slice(&[1, t0, t1]);
    }
    TriMesh { vertices, indices }
}

/// Build a parametric stock `TriMesh` directly from a `StockSpec`.
pub fn mesh_from_stock(stock: &StockSpec) -> TriMesh {
    match *stock {
        StockSpec::Box {
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
        } => mesh_box(x_min, x_max, y_min, y_max, z_min, z_max),
        StockSpec::Cylinder {
            z_min,
            z_max,
            outer_radius,
            ..
        } => mesh_cylinder(z_min, z_max, outer_radius, 48),
        StockSpec::HexBar {
            z_min,
            z_max,
            apothem,
            phase_deg,
        } => {
            let r = apothem / (std::f64::consts::FRAC_PI_6).cos();
            let mut m = mesh_cylinder(z_min, z_max, r, 6);
            if phase_deg.abs() > 1e-6 {
                let rad = phase_deg.to_radians();
                let (s, c) = rad.sin_cos();
                for chunk in m.vertices.as_chunks_mut::<3>().0 {
                    let x = chunk[0] as f64;
                    let y = chunk[1] as f64;
                    chunk[0] = (x * c - y * s) as f32;
                    chunk[1] = (x * s + y * c) as f32;
                }
            }
            m
        }
    }
}

/// Build a parametric hemisphere dome resting on a base plate (ideal for 3D DropCutter benchmarks).
pub fn mesh_hemisphere_boss(
    plate_half: f64,
    z_base: f64,
    dome_radius: f64,
    rings: usize,
    sectors: usize,
) -> TriMesh {
    let mut m = mesh_box(
        -plate_half,
        plate_half,
        -plate_half,
        plate_half,
        z_base - 5.0,
        z_base,
    );
    let r_cnt = rings.clamp(4, 64);
    let s_cnt = sectors.clamp(8, 128);
    let base_v = (m.vertices.len() / 3) as u32;

    for ir in 0..=r_cnt {
        let phi = std::f64::consts::FRAC_PI_2 * (ir as f64) / (r_cnt as f64);
        let r_ring = dome_radius * phi.cos();
        let z = z_base + dome_radius * phi.sin();
        for is in 0..s_cnt {
            let th = std::f64::consts::TAU * (is as f64) / (s_cnt as f64);
            m.vertices
                .extend_from_slice(&[(r_ring * th.cos()) as f32, (r_ring * th.sin()) as f32, z as f32]);
        }
    }

    for ir in 0..r_cnt {
        for is in 0..s_cnt {
            let next_s = (is + 1) % s_cnt;
            let a = base_v + (ir * s_cnt + is) as u32;
            let b = base_v + (ir * s_cnt + next_s) as u32;
            let c = base_v + ((ir + 1) * s_cnt + next_s) as u32;
            let d = base_v + ((ir + 1) * s_cnt + is) as u32;
            m.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    m
}
