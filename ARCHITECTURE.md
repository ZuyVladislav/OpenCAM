# OpenCAM Architecture

This document maps the layers, data contracts, native Rust/WebAssembly acceleration boundaries, and license separation across OpenCAM.

---

## High-Level Data Flow

```mermaid
flowchart LR
    subgraph Input["1. CAD & Project Input"]
        STEP["STEP / STL / OBJ / DXF"]
        OCAM[".ocam.json / .stcp"]
    end

    subgraph Geom["2. Geometry & AFR (opencam/geometry)"]
        LOAD["loader.py (OCP / Trimesh / ezdxf)"]
        AFR["analyzer.py (B-Rep profiles, threads, hex, holes)"]
    end

    subgraph CAM["3. CAM Kernels (opencam/cam)"]
        PLAN["auto_process.py"]
        ENG["engine.py (CLData IR dispatcher)"]
        TURN["turning.py"]
        MILL["milling.py / hsm.py / five_axis.py"]
    end

    subgraph Sim["4. Native Sim (crates/opencam-sim)"]
        PYO3["PyO3: Lathe/Mill Dexel, Voxel IPW, BVH"]
        WASM["WASM: Live browser cutting"]
        VER["Fast G-code syntax & modal verifier"]
    end

    subgraph Post["5. Postprocessors (opencam/postprocessors)"]
        SDK["base.py (PostProcessor + PostProcessorConfig)"]
        DIAL["haas.py / fanuc.py / sinumerik.py"]
        PVER["verifier.py"]
    end

    subgraph App["6. Service, Reports & UI"]
        SVC["opencam/service.py"]
        REP["opencam/reports/setup_sheet.py"]
        API["FastAPI REST + MCP + CLI"]
        UI["frontend/ (Offline ES + Three.js)"]
        DESK["desktop/ (Tauri launcher + sidecar)"]
    end

    STEP --> LOAD --> AFR --> PLAN --> ENG
    OCAM --> SVC
    ENG --> TURN & MILL
    TURN & MILL -->|"SetupToolpath (CLData)"| PYO3 & SDK
    SDK --> DIAL --> PVER
    PYO3 --> SVC
    PVER --> SVC
    SVC --> REP & API
    API --> UI & DESK
    UI --> WASM
```

```text
STEP / STL / DXF
  -> opencam/geometry (OpenCASCADE OCP / Trimesh / ezdxf) -> PartAnalysis + B-Rep Face/Edge Catalog
  -> opencam/cam      (Turning / Milling / HSM / 5-Axis)  -> SetupToolpath (controller-neutral CLData IR)
  -> crates/opencam-sim (Rust PyO3 + WASM)                -> Dexel/Voxel IPW, BVH collisions, Deviation Map
  -> opencam/postprocessors (HAAS / Fanuc / Sinumerik)    -> Verified NC G-code (.nc / .mpf)
  -> opencam/reports (setup_sheet.py)                     -> Printable B&W HTML/PDF & JSON Setup Sheet
  -> opencam/service.py                                   -> Unified facade for CLI, REST, MCP, Studio & Desktop
```

---

## Layer-by-Layer Map

### 1. Geometry & Automatic Feature Recognition (`opencam/geometry/`)
- **`loader.py`**: Imports STEP AP203/AP214 via OpenCASCADE (`cadquery-ocp`), meshes (STL/OBJ/PLY) via `trimesh`, and 2D DXF contours via `ezdxf`. Produces `LoadedPart` with render vertices, triangle-to-B-Rep-face mapping, and edge catalogs for interactive 3D picking.
- **`analyzer.py`**: Extracts rotational axes, analytical B-Rep turning profiles (`Cylinder`, `Cone`, `Torus`, `Plane`, circumscribed `Hex` envelope with arc markers), threads, grooves, hex flats, and holes into `PartAnalysis`. Falls back cleanly to mesh slicing for STL inputs or environments without OCP.
- **`generator.py`**: Parametric STEP generators (`fitting`, `shaft`, `flange`, `pocket_plate`) used for demos, CI, and benchmarks.

### 2. Core Data Models & Technology Database (`opencam/models/`)
- **`project.py`**: Versioned `.ocam.json` Pydantic v2 schema (`ProjectSpec`, `SetupSpec`, `WorkpieceCoordinateSystem`, `StockSpec`, `OperationSpec`, `OperationKind`).
- **`cldata.py`**: Controller-neutral Cutter Location Data IR (`SetupToolpath`, `OperationToolpath`, `ToolpathBlock`, motion types, canned cycle structs, cutting-length & cycle-time estimators).
- **`tools.py` & `materials.py`**: Unified `ToolSpec`, `HolderSpec`, 10 GOST/ISO materials (`MaterialSpec`), and Kienzle cutting force/power/torque model (`compute_cutting_conditions`).
- **`machines.py`, `libraries.py` & `importers.py`**: Machine kinematic profiles (`AxisLimits`, `ChuckSpec`, `TurretStation`, 5-axis kinematics types), disk-backed `UserLibraryStore`, and validated CSV / JSON / ISO 13399 XML tool & holder import/export drivers.

### 3. CAM Toolpath Engine (`opencam/cam/`)
- **`engine.py`**: Dispatches `calculate_operation()`, `calculate_setup()`, and `calculate_project()` across all operation kinds.
- **`turning.py`**: Facing, OD roughing/finishing (including analytical `G02`/`G03` fillet arcs and TNRC lead-in/out), ID boring, grooving, parting, threading (`G32`/`G76`), drilling, tapping, and radial drilling.
- **`milling.py` & `hsm.py`**: Clipper2 2.5D contours/pockets, helical ramp adaptive clearing (`MILL_HSM_ADAPTIVE`), geometric rest machining (`MILL_REST_MACHINING`), OpenCAMLib 3D DropCutter/Waterline, C-axis polar hex milling, and stroke engraving.
- **`five_axis.py`**: Inverse kinematics (`AC_TABLE`, `BC_TABLE`, `B_HEAD_TURNMILL`), 3+2 tilted working planes, simultaneous RTCP/Swarf, sub-spindle transfer, and dual-turret pinch turning.
- **`auto_process.py`**: Orientation-invariant conversion from `PartAnalysis` into multi-setup `ProjectSpec`.

### 4. Native Rust Simulation & Collision Engine (`crates/opencam-sim/`)
Built as a single Rust crate (`opencam_sim`) targeting both Python (`--features python` via PyO3/maturin) and browser WebAssembly (`wasm32-unknown-unknown --features wasm`):
- **`src/dexel.rs`**: Polar-radial `LatheDexelStock` and 3-axis Z-heightmap `MillDexelStock` with watertight mesh export and collision checks.
- **`src/voxel_ipw.rs`**: Volumetric 3D SDF `VoxelIpwStock` supporting arbitrary 5-axis orientations and undercuts.
- **`src/bvh.rs`**: `TriangleBvh` spatial acceleration for holder, chuck, and fixture collision queries.
- **`src/gcode.rs`**: Fast streaming G-code verifier.
- **`src/wasm.rs`**: Zero-dependency WebAssembly bindings powering real-time frame-by-frame cutting in the browser.
- **`opencam/simulation/`**: Python orchestration wrapper (`engine.py`, `kinematics.py`, `snapshot.py`) with graceful fallback when the native wheel is absent.

### 5. Postprocessors & Verification (`opencam/postprocessors/`)
- **`base.py`**: Clean-room `PostProcessor` abstract interface, `@register_postprocessor` registry, `PostContext` modal tracker, `PostProcessorConfig` options & presets, and Cyrillic-safe comment transliteration.
- **`haas.py`, `fanuc.py`, `sinumerik.py`, `heidenhain.py`, `mazak.py`**: Controller-specific emitters producing `.nc` / `.mpf` / `.h` / `.eia` programs from `SetupToolpath`.
- **`declarative.py`**: YAML/JSON declarative postprocessor loader (`DeclarativePostDefinition`, `DeclarativePostProcessor`) enabling shop-specific M-code substitutions, headers/footers, and presets without modifying Python source.
- **`verifier.py`**: Independent static & modal verifier checking syntax, `NaN`/`Inf`, `%` delimiters, `M30`/`M02`, polar/RTCP/tilted-plane/HSM/TNRC/coolant balance, `CYCLE83` rules, safe retracts, and axis limits.

### 6. Reports, Service Layer, APIs & Frontends
- **`opencam/reports/setup_sheet.py`**: Generates strict classic B&W printable HTML/PDF and structured JSON (`SetupSheetData`) shop-floor setup sheets containing WCS, stock/chuck limits, tooling (`HolderSpec`, `D`, `Re`, max RPM), operations with Kienzle `Pc / Pmax`, and safety verification summaries.
- **`opencam/service.py`**: Stateful `OpenCAMService` facade shared without duplication across all entrypoints, including single-operation recalculation (`recalculate_operation`) that preserves cached sibling `OperationToolpath` instances and isolates cache invalidation to the target setup.
- **`opencam/api/server.py`**: FastAPI REST API hosting the frontend static assets and mounting the Streamable HTTP MCP router at `/mcp`.
- **`opencam/mcp/server.py` & `opencam/cli.py`**: Built-in MCP server (`stdio` and HTTP) and CLI (`demo`, `inspect`, `process`, `batch`, `serve`).
- **`frontend/`**: Zero-CDN offline ES module Studio with vendored Three.js (`frontend/vendor/three/`) and `frontend/wasm/opencam_sim.wasm`.
- **`desktop/`**: Standalone packaging via PyInstaller sidecar (`desktop/sidecar/`) and lightweight Rust Tauri launcher (`desktop/src-tauri/`).

---

## License Boundaries

OpenCAM enforces strict permissive-core compatibility:

| Component | License | Linking / Distribution Model |
|---|---|---|
| OpenCAM Python core (`opencam/`) | **Apache-2.0** | First-party source code |
| OpenCAM Rust engine (`crates/opencam-sim`) | **Apache-2.0** | First-party crate (PyO3 wheel + WASM) |
| OpenCAM Desktop launcher (`desktop/`) | **Apache-2.0** | First-party binary wrapper |
| OpenCASCADE (`cadquery-ocp`) | **LGPL-2.1 + OCCT Exception** | Optional dynamic package dependency (`pip install ".[cad]"`) |
| OpenCAMLib (`opencamlib`) | **LGPL-2.1** | Optional dynamic package dependency (`pip install ".[cam3d]"`) |
| Clipper2 (`pyclipr`), Trimesh, Shapely, ezdxf, FastAPI, Three.js | **BSL-1.0 / MIT / BSD-3-Clause** | Standard permissive dependencies |

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Strong copyleft (GPL/AGPL) dependencies are prohibited in this repository.
