# OpenCAM

**Open-Source Turning, Milling, Mill-Turn (C-Axis), 5-Axis RTCP & Multi-Channel CNC CAM Platform**

[![CI](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml/badge.svg)](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZuyVladislav/OpenCAM?include_prereleases)](https://github.com/ZuyVladislav/OpenCAM/releases)
[![Status](https://img.shields.io/badge/Status-v0.8.0--beta-f59e0b.svg)](#current-limitations--safety-notice)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-opencam--sim-DEA584.svg)](crates/opencam-sim/Cargo.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-10b981.svg)](opencam/mcp/server.py)

**OpenCAM** is a modular open-source (**Beta**) CAM platform for **CNC turning, 2.5D/3D milling, C-axis mill-turn, plus experimental 3+2 / 5-axis RTCP and multi-channel modules**. It combines open-source C++ CAD/CAM kernels (**OpenCASCADE**, **OpenCAMLib**, **Clipper2**) with a native **Rust + WebAssembly 3D Dexel simulation engine (`opencam-sim`)**, an interactive **Three.js 3D Studio with OpenCASCADE B-Rep face picking**, a **25-variant parametric batch pipeline**, clean-room **HAAS / Fanuc / Sinumerik** postprocessors, and a built-in **Model Context Protocol (MCP)** server.

---

## Current Limitations & Safety Notice

> **Beta Software Warning:** OpenCAM `v0.8.0-beta` is under active development and has **not yet been validated in live metal cutting on shop-floor CNC machines**. Always verify generated G-code in a controller-certified simulator (e.g., SinuTrain, Fanuc NCGuide, CIMCO, Vericut) and perform a dry run / single-block check before machining.

- **Turning & C-Axis Mill-Turn (most mature):** core multi-pass turning, grooving, threading (`G32`/`G76`), peck drilling, tapping, TNRC (`G41`/`G42`), and C-axis polar milling/engraving are geometry-verified against reference programs, with 3D chuck/tailstock/turret visualization and Rust BVH holder-vs-fixture collision detection.
- **Volumetric 3D IPW & Deviation Map (`v0.7.0`):** Rust `VoxelIpwStock` (3D SDF + Surface Nets) supports true 5-axis undercuts and Setup 1→2 IPW flip carry-over, while `TriangleBvh` + `compute_mesh_deviation_map` generate real Gouge/In-Tolerance/Rest deviation color maps (`GET /api/projects/{id}/simulation/{setup_id}/deviation`) and check 3D tool-holder & spindle-head interference against vises, chucks, and CAD parts.
- **HSM Strategies, Rest Machining & Postprocessor Config SDK (`v0.8.0`):** constant-engagement HSM pocket clearing (`MILL_HSM_ADAPTIVE`) with helical ramp entry & corner rounding, geometric rest machining (`MILL_REST_MACHINING`) via Minkowski opening, XY `G02`/`G03` arc fitting (`R` and `I/J`), controller HSM smoothing (`G187` HAAS / `G05.1 Q1` Fanuc / `CYCLE832` Sinumerik), and customizable `PostProcessorConfig` presets (`G53` vs `G28`/`SUPA`, `N`-numbering, custom headers/footers).
- **5-Axis & Multi-Channel (experimental prototype):** inverse kinematics (`AC_TABLE`/`BC_TABLE`/`B_HEAD_TURNMILL`), `G68.2`/`CYCLE800`, `G43.4`/`G234`/`TRAORI`, and `WAITM`/`M200+N` channel splitting work at the CLData/G-code level, but do **not yet** perform automatic 5-axis collision-avoidance tilting or time-synchronized dual-turret Gantt interference simulation.

### Roadmap Toward v1.0 (Shop-Floor Grade)

1. ~~**`v0.7.0` — Volumetric Simulation, Deviation Map & 3D Machine Kinematics:**~~ **(Completed in `v0.7.0-beta.0`)** Rust 3D SDF/Voxel IPW with 5-axis undercuts & Surface Nets, AABB-BVH holder/spindle/fixture collision detection, Gouge/Rest deviation colormap, and 3D Studio kinematic visualization.
2. ~~**`v0.8.0` — High-Speed Milling (HSM), Rest Machining & Post Config SDK:**~~ **(Completed in `v0.8.0-beta.0`)** Constant-engagement HSM clearing with helical ramp entry, geometric Rest Machining (corner cleanup), `G02`/`G03` arc fitting (`R` & `I/J`), controller smoothing (`G187`/`G05.1`/`CYCLE832`), and customizable `PostProcessorConfig` presets.
3. **`v0.9.0` — Real 5-Axis Collision Avoidance & Multi-Channel Gantt Sync:** 3D tool+holder+head tilting away from obstacles on arbitrary STEP meshes, plus time-based multi-channel Gantt scheduler & dual-turret collision verification.
4. **`v1.0.0` — Controller & Shop-Floor Validation:** benchmark test suite verified on SinuTrain / NCGuide / HAAS NGC simulators and documented live test cuts on real CNC hardware.

---

## Architecture

```mermaid
flowchart TD
    CAD["CAD / Mesh / 2D Input<br/>STEP (OpenCASCADE OCP) · STL/OBJ (Trimesh) · DXF (ezdxf) · .stcp Inspector"] --> AFR
    AFR["Automatic Feature Recognition (AFR)<br/>Cylinders · Cones · Grooves · ISO Threads · Hex Flats · Holes"] --> CAM
    CAM["CAM Toolpath Engine (CLData IR)<br/>Turning · Threading · Drilling · C-Axis Polar · Clipper2 2.5D · OpenCAMLib 3D"] --> SIM
    CAM --> POST["Clean-Room Postprocessors<br/>HAAS SL-30/VF · Fanuc 0i-TF/MF · Sinumerik 840D sl"]
    SIM["Rust Native Engine (crates/opencam-sim, PyO3)<br/>Polar-Radial & Z-Dexel 3D Material Removal · Collision Detector · Fast G-Code Verifier"] --> SVC
    POST --> SVC
    SVC["Unified OpenCAMService Layer<br/>Stable JSON Contracts (.ocam.json)"] --> CLI["CLI & 25-Variant Batch Pipeline<br/>opencam demo | process | batch"]
    SVC --> WEB["FastAPI + Three.js 3D Studio<br/>Interactive WebGL & Tauri Desktop"]
    SVC --> MCP["Built-in MCP Server (opencam-mcp)<br/>stdio & Streamable HTTP (/mcp)"]
```

---

## Visual Simulation Previews

Generated directly by OpenCAM's Rust `opencam-sim` 3D Dexel engine and headless engineering snapshot renderer:

### Mill-Turn Reference Fitting (M27×1.5, Hex S32, D5 Through-Bore, D18 + 70° Cone, C-Axis Engraving)

| Setup 1: Facing, OD Rough/Finish, Groove, M27×1.5 Thread, Peck Drilling | Setup 2: Tail Turning, Groove, C-Axis Polar Hex S32 & Face Engraving |
|---|---|
| ![Fitting Setup 1 Simulation](docs/images/sim_fitting_setup1.png) | ![Fitting Setup 2 Simulation](docs/images/sim_fitting_setup2.png) |

### 3-Axis Milling Benchmark (Clipper2 2.5D Contour/Pocket + OpenCAMLib 3D DropCutter + Rust Z-Dexel)

![3-Axis Pocket Plate Simulation](docs/images/sim_3axis_pocket_plate.png)

---

## Core Capabilities

### 1. CAD Geometry & Automatic Feature Recognition (AFR)
- **STEP AP203 / AP214** B-Rep import/export and triangulation via **Open CASCADE Technology (`cadquery-ocp`)**.
- **STL / OBJ / PLY** mesh loading via **Trimesh** and **DXF** 2D contour/engraving stitching via **ezdxf**.
- **B-Rep AFR**: detects rotational axes, outer/inner turning profiles, shoulders, chamfers/cones, relief grooves, ISO metric thread candidates (`M6`–`M48`), hexagonal wrench flats (with split-face normal deduplication), and axial/bolt-circle holes.
- **Built-in Parametric STEP Benchmark Generators**: `fitting` (M27×1.5 S32 hydraulic fitting), `shaft` (multi-step shaft), `flange` (6-bolt flange), `pocket_plate` (2.5D/3D milling plate with pocket, island, and 4 corner holes).

### 2. Multi-Process CAM Engine
| Domain | Operations & Cycles | Underlying OSS Engine |
|---|---|---|
| **Turning** | Facing, OD Roughing (explicit & `G71`), OD Finishing (`G01`/`G02`/`G03`, TNRC `G41`/`G42`/`G40`, `no_plunge` insert guard), ID Boring, Multi-plunge Grooving, Parting Cutoff, Threading (`G32` & `G76`), Deep Peck Drilling (`G83`/`CYCLE83`), Rigid Tapping (`G84`/`CYCLE84`) | OpenCASCADE B-Rep + Shapely + Clean-Room Turning Core |
| **Mill-Turn (C-Axis)** | Polar interpolation (`G112`/`G113`, `G12.1`/`G13.1`, `TRANSMIT`/`TRAFOOF`) hex/polygon milling from round bar, radial live-tool cross-drilling with C-indexing & spindle brake (`M14/M15`, `M68/M69`, `SPOS`), single-stroke Latin/Cyrillic face engraving | Clipper2 (`pyclipr`) + Built-in Stroke Font |
| **2.5D & 3D Milling** | Outside/Inside 2.5D Contours, Concentric Pocket Clearing (safe vertical retract), 3D Surface Raster Finishing (`PathDropCutter`), 3D Z-Level `Waterline` | Clipper2 (`pyclipr`) + **OpenCAMLib (`ocl`)** |
| **5-Axis (3+2 & RTCP)** | Inverse kinematics (`AC_TABLE`, `BC_TABLE`, `B_HEAD_TURNMILL`) with pole singularity guard & continuous angle unwrapping; 3+2 tilted working planes (`G68.2`/`G53.1`, `CYCLE800`); simultaneous 5-axis RTCP/TRAORI surface finishing (lead/tilt) & Swarf flank milling (`G43.4`, `G234`, `TRAORI`) | OpenCAM 5-Axis Kinematics & Tool-Axis Kernel |
| **Multi-Channel & Sub-Spindle** | Balanced 2-turret pinch turning (CH1 Upper + CH2 Lower) & synchronous main-to-sub-spindle workpiece transfer (`W`-axis, `COUPON`/`COUPOF`, `G114.1`, `M199`, `WAITM`/`M200+N`) with per-channel G-code splitting | OpenCAM Multi-Channel Synchronizer |
| **Auto-CAM & B-Rep Picking** | Orientation-invariant conversion of B-Rep AFR results into multi-setup `.ocam.json` projects + interactive 3D clicking of individual OpenCASCADE B-Rep faces for one-click operation creation | OpenCASCADE B-Rep Face Map + Auto-Process Engine |

### 3. Native Rust 3D Simulation, WASM Live Cutting & Collision Detection (`crates/opencam-sim`)
- **`LatheDexelStock` & `MillDexelStock`**: Polar-radial 3D Dexel (`n_z × n_theta`) and 3-axis Z-Dexel heightmap simulation exporting watertight 3D triangle meshes.
- **WebAssembly Real-Time Cutting (`frontend/wasm/opencam_sim.wasm`, ~82 KB)**: Compiled directly from Rust (`wasm32-unknown-unknown`) for zero-dependency frame-by-frame progressive 3D material removal inside Three.js at interactive frame rates.
- **Industrial Collision & Gouge Detection**: `RAPID_IN_STOCK` (`G00` crash), `CHUCK_COLLISION`, `HOLDER_COLLISION` (3D holder vs chuck jaws), and `PART_GOUGE` (Dexel vs target CAD tolerance audit).
- **Fast Rust G-Code Verifier**: Streaming parser checking syntax, tape delimiters, `M30`, modal polar balance (`G112`/`G113`, `G12.1`/`G13.1`, `TRANSMIT`/`TRAFOOF`), coolant balance (`M08`/`M09`), and axis limits.

### 4. Clean-Room CNC Postprocessors
- **`haas`**: HAAS SL-30 / ST / VF / UMC-750 (`.nc` — `G96/G97`, `G50`, `G32/G76`, `G71`, `G83/G84`, `M154/M155`, `M133/M135`, `G112/G113`, 5-axis `G234`/`G68.2`/`G53.1`, multi-channel `M199`/`M200+N`).
- **`fanuc`**: Fanuc 0i-TF / 0i-MF / 30i-B (`.nc` — 2-block `G71`, 2-block `G76`, micron `G83 Q`, `M29`/`G84`, `G12.1/G13.1`, 5-axis `G43.4`/`G68.2`/`G53.1`, multi-channel `G114.1`/`M200+N`).
- **`sinumerik`**: Siemens Sinumerik 840D sl (`.mpf` — `DIAMON`, `LIMS=`, `G33`/`CYCLE97`, `CYCLE83`/`CYCLE84`, `SETMS(2)`, `TRANSMIT`/`TRAFOOF`, 5-axis `TRAORI`/`ORIWKS`/`CYCLE800`, multi-channel `COUPON`/`COUPOF`/`WAITM`).

### 5. Open Project Format & Interoperability
- Open, versioned **`.ocam.json`** project schema validated with Pydantic v2.
- Clean-room read-only **`.stcp` inspector & migrator** (`opencam/compat/stcp_inspector.py`) to inspect container metadata and migrate operations to `.ocam.json`.

---

## Quick Start

### Installation (Python 3.10–3.12 + Rust Native Simulation Engine)

```bash
git clone https://github.com/ZuyVladislav/OpenCAM.git
cd OpenCAM

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install --upgrade pip maturin
pip install -e ".[full,dev]"

# Build & install the native Rust PyO3 simulation extension (recommended for 50x faster 3D Dexel)
maturin build --release --features python --manifest-path crates/opencam-sim/Cargo.toml --out dist-wheels
pip install --force-reinstall dist-wheels/*.whl
```

> **Note:** OpenCAM runs even without compiling Rust (falling back gracefully to NumPy), while building `crates/opencam-sim` enables full polar-radial C-axis 3D Dexel simulation and sub-millisecond verification.

---

## Usage

### 1. CLI (`opencam`)

```bash
# Run full reference Mill-Turn M27x1.5 S32 demo (STEP -> AFR -> 2 Setups -> Rust Sim -> G-code -> PNG)
opencam demo --machine haas_sl30 --post haas --out out/demo

# Inspect any STEP/STL/DXF part (AFR JSON) or .stcp container metadata
opencam inspect path/to/part.step

# Auto-CAM process an arbitrary STEP/STL model for Fanuc, HAAS, or Sinumerik
opencam process path/to/part.step --machine fanuc_0itf_turnmill --post fanuc --g71 --g76 --out out/fanuc

# Batch-generate 25 parametric variants with verified G-code, collision checks, PNGs & Markdown report
opencam batch --count 25 --out out/batch25

# Launch the interactive Three.js 3D Web CAM Studio (+ REST API + Streamable HTTP MCP)
opencam serve --host 127.0.0.1 --port 8760
```

### 2. Interactive 3D Web Studio & Native Desktop Launcher

Start the backend (`opencam serve --port 8760`) and open **`http://127.0.0.1:8760`** in any modern browser:
- Interactive **Three.js WebGL** viewport with CAD overlay, **live frame-by-frame Rust WebAssembly (`opencam_sim.wasm`) material removal**, 3-jaw chuck, color-coded toolpaths, animated tool, and live 5-axis CNC DRO (`X / Y-C / Z / A-B / Tool / RPM / Feed`).
- **Interactive 3D B-Rep Face Picking**: click any individual OpenCASCADE B-Rep face (cylinder, bore, plane, cone, torus, freeform) directly on the 3D CAD part to highlight it in gold, inspect analytical dimensions/normals, and create a parameterized CAM operation in one click (`POST /api/projects/{id}/operations/from-face`).
- **Interactive Operation & Tool Library Editor**: click any operation in the technology tree to toggle/edit parameters (`ap`, allowances, TNRC `G42`, `G71`/`G76`, engraving text, tool assignment) or modify tool dimensions/speeds & recalculate live.
- **Project Persistence**: one-click **Save `.ocam.json`** and **Open `.ocam.json`**, plus live postprocessor switching (`HAAS` / `Fanuc` / `Sinumerik`) with `.nc`/`.mpf` download.
- **Native Rust Desktop Launcher (`desktop/src-tauri/`)**: compiles to a lightweight native binary (`cargo build --manifest-path desktop/src-tauri/Cargo.toml --release`) with built-in offline Rust G-code verification (`opencam-desktop --verify part.nc haas`) and Tauri 2 configuration.

### 3. Model Context Protocol (MCP) Server (`opencam-mcp`)

OpenCAM ships with a built-in **Model Context Protocol (MCP)** server (`JSON-RPC 2.0`, protocol version `2025-03-26`) exposing the unified `OpenCAMService` layer over both **stdio** and **Streamable HTTP**.

#### Start via `stdio`
```bash
opencam-mcp --transport stdio
```

Example MCP client configuration (`mcp.json`):
```json
{
  "mcpServers": {
    "opencam": {
      "command": "opencam-mcp",
      "args": ["--transport", "stdio"]
    }
  }
}
```

#### Start via Streamable HTTP
```bash
# Standalone MCP HTTP server:
opencam-mcp --transport http --host 127.0.0.1 --port 8761
# Endpoint: POST http://127.0.0.1:8761/mcp  |  Health: GET http://127.0.0.1:8761/mcp/health

# Also mounted automatically inside OpenCAM Studio (`opencam serve --port 8760`) at:
# POST http://127.0.0.1:8760/mcp
```

#### Available MCP Tools
| Tool | Description |
|---|---|
| `cam_import_step` | Import STEP/STL/DXF geometry and return full B-Rep AFR analysis + `part_id` |
| `cam_generate_reference_part` | Generate a parametric benchmark STEP (`fitting`, `shaft`, `flange`, `pocket_plate`) |
| `cam_plan_operations` | Create a multi-setup `.ocam.json` process plan from `part_id` |
| `cam_generate_toolpath` | Compute CLData toolpaths (turning, grooving, threading, drilling, C-axis, 2.5D/3D) |
| `cam_simulate` | Run Rust 3D Dexel material removal, collision checks, and optional PNG snapshots |
| `cam_postprocess` | Output verified G-code (`.nc`/`.mpf`) for `haas`, `fanuc`, or `sinumerik` |
| `cam_batch_variants` | Execute parametric batch CAM generation with JSON & Markdown reports |
| `cam_list_machines` / `cam_list_postprocessors` | Query available CNC machine kinematic profiles and postprocessors |
| `cam_inspect_stcp` | Read-only container metadata inspection for `.stcp` projects |

---

## Development & Testing

```bash
# Python linter & full test suite
ruff check opencam tests
pytest -v

# Rust crate unit tests & Clippy lints
cargo test --manifest-path crates/opencam-sim/Cargo.toml
cargo clippy --manifest-path crates/opencam-sim/Cargo.toml --all-targets -- -D warnings
```

---

## License & Open-Source Attribution

OpenCAM is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full details and third-party open-source attributions (Open CASCADE Technology, OpenCAMLib, Clipper2/pyclipr, Trimesh, Shapely, ezdxf, FastAPI, Three.js).
