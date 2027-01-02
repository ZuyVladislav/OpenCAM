# `openbrep` — Pure-Rust Apache-2.0 STEP & Parametric B-Rep CAD Kernel

`openbrep` is a clean-room, 100% safe Rust (`#![forbid(unsafe_code)]`, **Apache-2.0**, zero C++/OCCT/GPL/LGPL dependencies) STEP (ISO 10303-21 AP203 / AP214 / AP242) B-Rep kernel, parametric 2D/3D CAD modeler, 3D Boolean CSG engine, fillet/chamfer engine, STEP AP214 writer, STEP Doctor, hole capper, tessellator, and Automatic Feature Recognition (AFR) library with native **PyO3** (`abi3-py310`) and **WebAssembly** (`wasm32-unknown-unknown`) bindings.

## Capabilities

- **ISO 10303-21 STEP Parser & Model Resolver (`step_parser.rs`, `step_model.rs`)**
  - Streaming tokenizer with anti-DoS limits, multi-line comment/escape decoding (`\X2\...\X0\`), complex entities, automatic SI & conversion-based unit scaling (`mm`, `cm`, `m`, `inch`, `ft`), and full assembly hierarchy traversal (`NEXT_ASSEMBLY_USAGE_OCCURRENCE`, `ITEM_DEFINED_TRANSFORMATION`, `MAPPED_ITEM`, `CARTESIAN_TRANSFORMATION_OPERATOR_3D`).
  - Supports `MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS`, `FACETED_BREP`, `SHELL_BASED_SURFACE_MODEL`, `CLOSED_SHELL`, `OPEN_SHELL`, and wireframe sets.
- **Analytical & NURBS Geometry (`geometry.rs`, `nurbs.rs`)**
  - Exact evaluation, pole-safe normals, and UV projection for `Plane`, `Cylinder`, `Cone` (dual-nappe), `Sphere`, `Torus` (including self-intersecting spindle tori), `LinearExtrusion`, `Revolution`, `Offset`, and rational/non-rational `BSplineCurve2D/3D` & `BSplineSurface3D` with `PCURVE` & `SEAM_CURVE` support.
- **Fast B-Rep Tessellator & AFR (`tessellate.rs`, `afr.rs`)**
  - Arbitrary planar polygons with nested holes (Eberly hole-bridging + area-verified Constrained 2D Delaunay), periodic U/V seam unwrapping, per-shell volume & outward orientation normalization, and pure-Rust AFR (holes including 180°+180° split holes, blind/through/conical bottoms, counterbores/countersinks, pockets, slots, chamfers, fillets, turning axis & hex wrench flats).
- **Parametric 2D/3D B-Rep CAD & STEP AP214 Writer (`cad.rs`, `step_writer.rs`)**
  - Analytical primitives with arbitrary `Frame3D` placement: `make_box`, `make_cylinder`, `make_cone` / `make_frustum`, `make_sphere`, `make_torus`.
  - Parametric `Sketch2D` (lines, arcs, circles, filleted/chamfered rectangles, slots, polygons, arbitrary inner holes with non-self-intersection validation).
  - Exact analytical `extrude`, `revolve` (`0..360°`, generating exact `Plane`/`Cylinder`/`Cone`/`Torus`/`Sphere`), `translate`, `rotate`, `mirror`, `scale`, and multi-body `compound`.
  - Pure-Rust ISO 10303-21 AP214 Writer (`export_solid_to_step`, `export_model_to_step`) with full round-trip compatibility against both `openbrep` and OpenCASCADE (`OCP`).
- **3D Booleans, Fillets/Chamfers, Hole Capping & STEP Doctor (`boolean.rs`, `fillet.rs`, `hole_cap.rs`, `doctor.rs`)**
  - Hybrid 3D `boolean_union`, `boolean_cut`, `boolean_intersect`: exact analytical B-Rep fast-paths (through/blind holes, pockets, coaxial revolved cuts) + universal watertight 3D Mesh-BRep CSG (BVH triangle-triangle intersection, PSLG subdivision, constrained 2D edge-flip recovery, zero-T-junction global edge splitting, and Van Oosterom–Strackee Generalized Winding Number).
  - 3D `chamfer_edges` (`d1 × d2`) and `fillet_edges` (`radius`) on `Plane-Plane` and `Plane-Cylinder` edges with degeneracy protection.
  - Automatic technological `cap_holes` for gouge-free 3X/5X surface milling.
  - Pure-Rust STEP Doctor (`diagnose_step`, `heal_step`): ASCII sanitization (`NUL`/`NaN`/`Inf`/truncated footers), degenerate micro-edge & duplicate face removal, progressive tolerance sewing, inverted shell normal repair, 2D wireframe-to-solid recovery, and clean AP214 export.

## Build & Test

```bash
# Rust unit + doc tests
cargo test --manifest-path crates/openbrep/Cargo.toml --locked

# Strict clippy checks across native, Python (PyO3), and WebAssembly
cargo clippy --manifest-path crates/openbrep/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path crates/openbrep/Cargo.toml --features python --lib -- -D warnings
cargo clippy --manifest-path crates/openbrep/Cargo.toml --target wasm32-unknown-unknown --features wasm -- -D warnings

# Build Python wheel (abi3-py310)
maturin build --release --features python --manifest-path crates/openbrep/Cargo.toml

# Build release WebAssembly module
cargo build --manifest-path crates/openbrep/Cargo.toml --target wasm32-unknown-unknown --release --features wasm
```

## License

Apache-2.0 — see the repository `LICENSE`.
