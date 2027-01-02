# openbrep

Pure-Rust, zero-C++, Apache-2.0 STEP (ISO 10303-21 AP203 / AP214 / AP242) B-Rep parser, analytical and NURBS 3D geometry evaluator, fast B-Rep tessellator, and Automatic Feature Recognition (AFR) engine with native Rust, Python (`PyO3` `abi3-py310`), and WebAssembly (`wasm-bindgen`) targets.

## Features

- **Zero C++ / Zero OpenCASCADE / 0% GPL-LGPL**: 100% safe Rust (`#![forbid(unsafe_code)]`) with MIT / Apache-2.0 dependencies only.
- **STEP ISO 10303-21 Parser**: Streaming lexer with multi-line entities, `/* ... */` comments, complex entities `( A(...) B(...) )`, STEP string escapes (`\X2\...\X0\`, `\X4\...\X0\`, `\X\..`, `\S\.`), automatic SI / conversion-based unit scaling to millimeters, full assembly hierarchy resolution (`NEXT_ASSEMBLY_USAGE_OCCURRENCE`, `ITEM_DEFINED_TRANSFORMATION`, `MAPPED_ITEM`), cycle protection, and configurable anti-DoS limits.
- **Exact Analytical & NURBS Geometry**: `LINE`, `CIRCLE`, `ELLIPSE`, `PARABOLA`, `HYPERBOLA`, `B_SPLINE_CURVE` / `RATIONAL_B_SPLINE_CURVE` (Cox-de Boor, derivatives, adaptive chord tessellation), `PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`, `SURFACE_OF_LINEAR_EXTRUSION`, `SURFACE_OF_REVOLUTION`, `OFFSET_SURFACE`, and rational/non-rational `B_SPLINE_SURFACE` (NURBS) with pole-safe normals and UV projection.
- **Fast B-Rep Tessellation**: Planar hole-bridging + 2D ear-clipping for arbitrary holes, curved periodic-seam unwrapping, fast regular UV grids, 2D Delaunay trimmed domains, per-triangle `face_id` maps, deduplicated 3D B-Rep edge polylines, signed volume, surface area, and AABB.
- **Pure-Rust AFR**: Recognizes holes (including split 180°+180° half-cylinders, through vs. blind flat/conical drill bottoms, counterbores & countersinks), pockets, slots, conical/planar chamfers, toroidal/cylindrical fillets, dominant turning axis, and `rotational` / `prismatic` / `freeform` part classification.

## Usage

### Rust

```rust
use openbrep::{parse_and_analyze_step_bytes, TessellationOptions};

let step_bytes = std::fs::read("part.step")?;
let (summary, mesh, afr) = parse_and_analyze_step_bytes(&step_bytes, TessellationOptions::default())?;
println!(
    "Faces: {}, Triangles: {}, PartType: {:?}, Holes: {}",
    summary.face_count,
    mesh.indices.len() / 3,
    afr.part_type,
    afr.holes.len()
);
```

### Python (`PyO3`)

```bash
maturin build --release --features python --manifest-path crates/openbrep/Cargo.toml
```

```python
import openbrep

model = openbrep.load_step_file("part.step")
mesh = model.tessellate(deflection_mm=0.1)
afr = model.recognize_features()
batch = openbrep.batch_inspect_steps(["a.step", "b.step"])
```

### WebAssembly (`wasm-bindgen`)

```bash
cargo build --manifest-path crates/openbrep/Cargo.toml --target wasm32-unknown-unknown --release --features wasm
```

Exports `parse_and_tessellate_step_wasm(step_bytes, deflection_mm)`, `inspect_step_summary_wasm(step_bytes)`, and `recognize_features_wasm(step_bytes, deflection_mm)`.

## License

Licensed under the Apache License, Version 2.0.
