# OpenCAM

**Open-Source Turning, Milling, Mill-Turn (C-Axis), 5-Axis RTCP & Multi-Channel CNC CAM Platform**

[![CI](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml/badge.svg)](https://github.com/ZuyVladislav/OpenCAM/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZuyVladislav/OpenCAM)](https://github.com/ZuyVladislav/OpenCAM/releases)
[![Status](https://img.shields.io/badge/Pre--Release-v0.8.15-blue.svg)](PRODUCTION_MATRIX.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-opencam--sim-DEA584.svg)](crates/opencam-sim/Cargo.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-10b981.svg)](opencam/mcp/server.py)

**OpenCAM** is a modular open-source CNC CAM platform combining **OpenCASCADE**, **OpenCAMLib**, **Clipper2**, a native **Rust + WebAssembly 3D Dexel / Volumetric SDF IPW / BVH collision engine (`opencam-sim`)**, an **Independent NC-to-3D Backplotter & Reverse G-Code Verifier** across all 9 controller dialects, a **native engineering Three.js 3D Studio** (with PBR metal shaders, crisp B-Rep edges, ViewCube, Property Grid, and direct `.nc`/`.mpf`/`.eia`/`.min`/`.h` backplot upload), a **GOST/DIN/AISI 18-material & Kienzle spindle-power database**, 9 clean-room postprocessors (**Balt-System NC-210/310 / HAAS / Fanuc / Sinumerik / Heidenhain TNC 640 / Mazak SmoothX / Okuma OSP-P300 / Brother Speedio / Syntec**) plus declarative YAML/JSON post definitions, a **30-part Industrial Safety Gate & parametric STEP corpus**, and a **standalone Windows desktop bundle** (zero manual Python setup).

---

## OpenCAM Studio UI v6 (`v0.8.15`)

Studio opens in the light theme. Switch themes without losing the camera, operation or playback position. The bundled Three.js renderer uses procedural surface textures, studio reflections and contact shadows. The tool display follows the active frame. Tool and fixture graphics are illustrative and do not change collision checks.

### 1. Mill-turn machining
Inspect the insert and cutting direction on a steel fitting. Select a face or Shift-click an edge to inspect dimensions and bind geometry to an operation. Tree actions are available on hover and keyboard focus.
![Steel fitting in a three-jaw chuck with the active roughing operation and G54 datum](docs/images/studio_turnmill_pbr.png)

### 2. Five-axis inspection and postprocessor editor
Compare stock against the STEP model at ±0.01 mm. Expand the program header and footer to edit them, then collapse them to see more NC blocks. The preview highlights motion, cycles, axes, cutting data and comments alongside its independent ISO-6983 result. Click a mapped block to jump to the corresponding frame.
![Indexed prism, deviation map and active Sinumerik block alongside the editable controller profile](docs/images/studio_5axis_ipw_deviation.png)

### 3. Mold finishing and Live IPW
Scrub the timeline to inspect material removal. The sectioned BT40 drawing and the 3D cutter share tool and holder dimensions. Check stickout, gauge length and the length-to-diameter warning before exporting the tool table to CSV or JSON.
![3D mold with T06 tool assembly, cutting parameters and tool table export](docs/images/studio_3d_mold_tooling.png)

### 4. Dark CAD workspace
The ViewCube, work offset flag and toolpath legend follow the current theme. Direction arrows mark cutting passes of the active operation.
![Graphite workspace with the machined mold, fixture, paths, work coordinates and playback controls](docs/images/studio_dark_cad_theme.png)

### 5. GOST ESKD / ESTD setup sheet
![Monochrome setup sheet with chuck sketch, work offsets, cutting data and tool list](docs/images/studio_gost_setup_sheet.png)

To reproduce the five views, set `OPENCAM_TEST_CHROME` to the path of an installed Chrome executable and run `python -m pytest -s tests/test_studio_chrome.py` with the test dependencies. The test uses a temporary workspace and built-in parts. It prints the PNG output directory and checks the interface at 1280×800, 1440×900 and 1920×1080.

---

## Current Pre-Release Scope (`v0.8.15`)

See [PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md) for the complete verification matrix.

- **Core Verified Scope (Verified by 30-Part Industrial Safety Gate with Independent NC Backplotter, 0 Collisions):**
  - **Turning:** facing, roughing (`G71`/explicit), finishing (analytical B-Rep profiles with real `G02`/`G03` fillet arcs, balanced TNRC `G41`/`G42`/`G40`, `no_plunge`), ID boring & internal micro-chamfer passes, grooving, parting, threading (`G32`/`G76`), peck drilling & rigid tapping (`G81`–`G84` / `CYCLE83`–`CYCLE84`).
  - **C-Axis Mill-Turn:** polar interpolation (`G112`/`G12.1`/`G137`/`TRANSMIT`), radial C-index cross-drilling, planar & curved cylindrical/conical 3D STEP & stroke engraving (`MILL_CURVED_ENGRAVE` 4-axis C-wrap & 5-axis RTCP).
  - **2.5D/3D Milling + HSM, Multi-Part Nesting & Feedrate Optimization:** Clipper2 contours/pockets, constant-engagement HSM adaptive clearing (`MILL_HSM_ADAPTIVE`) with helical ramp entry, geometric Rest Machining (`MILL_REST_MACHINING`), Adaptive Plunge Roughing (`MILL_PLUNGE_ROUGH`), Trochoidal Slot Milling (`MILL_TROCHOIDAL_SLOT`, `G02`/`G03` constant engagement), 3D Pencil / Corner Rest Finishing (`MILL_3D_PENCIL`), OpenCAMLib 3D DropCutter/Waterline, Geodesic / Constant-Scallop 3D surface finishing (`MILL_3D_CONSTANT_SCALLOP`), XY `G02`/`G03` arc fitting (`R` & `I/J`), **Intelligent Feedrate Optimization** (`opencam/cam/feed_optimizer.py` — pre-corner deceleration, concave-only tight-arc edge-feed compensation under `G41`/`G42`, air-cut acceleration & lead-in/lead-out modulation), **Multi-Part Nesting & Multi-WCS Fixture Plate** (`opencam/cam/nesting.py` — `grid`/`compact_2d` mixed-rotation packing, non-centered-safe `single_wcs` & `multi_wcs` `G54..G59` / `G54.1 P1..P24` with **Tool-Change Consolidation** & `z_safe` retracts, `POST /api/projects/{id}/nest`), controller smoothing (`G187` / `G05.1` / `G05 P2` / `G131`/`G130` / `CYCLE832` / `M120`/`CYCL DEF 32`), safe retracts (`G53`/`G28`/`SUPA`/`M91`), and 8 clean-room postprocessors (**HAAS**, **Fanuc**, **Sinumerik 840D sl**, **Heidenhain TNC 640**, **Mazak SmoothX/Integrex**, **Okuma OSP-P300**, **Brother Speedio**, **Syntec 22TA/22MA**) with 17 `PostProcessorConfig` presets and declarative YAML/JSON post definitions.
  - **Auto 3+2 Multi-Face Indexing, Dynamic 5-Axis Trunnion, Autonomous B-Axis & Workholding:** automatic multi-face 3+2 indexing (`MILL_3PLUS2_INDEXED` from AFR `tilted_planes`/`tilted_holes` with inter-plane `world_z_safe` retracts, `G68.2`/`G53.1`/`CYCLE800`/`PLANE SPATIAL` & tilted canned drilling `G83`/`CYCLE83`/`CYCL DEF 200`), dynamic 5-axis trunnion (`AC_TABLE`/`BC_TABLE`) collision & machine-world envelope checks (`TRUNNION_HEAD_COLLISION`, `MACHINE_TRAVEL_EXCEEDED`) with live 3D cradle/platter animation and **Machine-World 5-Axis Preview Mode (`#chkMachineWorld`)** in Studio (real-time part/stock/vise/toolpath rotation around `trunnion_pivot_z` with vertical spindle), B-Rep AFR for angled holes & flats driving automatic `MILLTURN_BAXIS_FEATURE` + `VoxelIpwStock` volumetric IPW, Multi-Setup Part Flip & Workholding Optimizer (`workholding_plan` datum area scoring, thread clamping exclusion & Setup Sheet report), Setup 1 -> Setup 2 IPW carry-over (Dexel + WASM + Voxel SDF), Rust `TriangleBvh::check_capsules_batch` holder/fixture collision detection, Gouge/In-Tolerance/Rest deviation colormap, and 20-part parametric STEP corpus benchmark.
  - **Technology Database, AFR-Adaptive Templates, Economics & Modular Studio:** 18 GOST/DIN/AISI materials (`Steel 45`, `40X`, `30XGSA`, `12X18H10T`, `316L`, `D16T`, `V95/7075-T6`, `LS59-1`, `VT6`, `Inconel 718`, etc.), Kienzle cutting force & spindle power overload control, **AFR-Adaptive Process Templates** (`opencam/models/templates.py`, `templates.json`, Save/Apply/Delete with explicit Studio `Adapt to Part Geometry` toggle and automatic Kienzle & `PartAnalysis` geometry adaptation `adapt_geometry=True`), **Extended Taylor Tool-Life (`Vc * T^n * f^a * ap^b = C`) & Part/Batch Manufacturing Cost Estimator** (`GET /api/projects/{id}/economics`, interactive Studio `Sim` widget with `USD`/`EUR`/`RUB` currency & `en`/`ru` Setup Sheet section), persistent user tool/holder/machine/template libraries, STEP AP242 PMI/GD&T reader (`PartAnalysis.pmi` driving planner tolerances, Ra surface finish & threads), B-Rep face & edge picking, Undo/Redo history (`Ctrl+Z`/`Ctrl+Y`), SVG Tool+Holder & Multi-Part Nesting previews, Setup/WCS (`G54`–`G59`), single-operation recalculation with sibling CLData caching, localized printable B&W Setup Sheet (`lang=en|ru`, `paper=a4_portrait|a4_landscape`, PMI, Workholding & Economics sections, HTML/PDF & JSON), bidirectional `G-code line <-> 3D tool + WASM stock` sync player (with `WAITM`-accurate dual-turret time sync & live 5-axis trunnion + Machine-World preview), full CLI & MCP parity, and standalone Windows sidecar release (`OpenCAM-Studio-win64.zip`).
- **Experimental / Preview (`[EXP]` in UI):**
  - **Simultaneous 5-Axis RTCP / Swarf:** kinematic IK + `TRAORI`/`G43.4`/`G234`/`G169`/`FUNCTION TCPM` + volumetric IPW + automatic 5-axis collision-free tool-axis tilt optimization (`optimize_5axis_tool_axes`: Rust `TriangleBvh` obstacle avoidance, rotary-axis limit compliance & spherical smoothing).
  - **Multi-Channel (2-Turret + Sub-Spindle):** `WAITM`/`M200+N` and `COUPON`/`G114.1`/`M199` per-channel G-code splitting, time-synchronized Dual-Turret Gantt cycle scheduler (`GET /api/projects/{id}/multichannel/{setup_id}/gantt`), dynamic 3D `TURRET_TO_TURRET_COLLISION` interference detection, and offline Studio Gantt timeline.

> **Shop-Floor Safety Notice:** Always verify generated G-code in a controller-certified simulator (SinuTrain, Fanuc NCGuide, HAAS NGC, CIMCO) and execute a dry run / single-block check before cutting metal on any physical CNC machine.

---

## Architecture

```mermaid
flowchart TD
    CAD["CAD / Mesh / 2D Input<br/>STEP (OpenCASCADE OCP) · STL/OBJ (Trimesh) · DXF (ezdxf) · .stcp Inspector"] --> AFR
    AFR["Automatic Feature Recognition (AFR)<br/>Cylinders · Cones · Grooves · ISO Threads · Hex Flats · Holes"] --> CAM
    CAM["CAM Toolpath Engine (CLData IR)<br/>Turning · Threading · Drilling · C-Axis Polar · Clipper2 2.5D · OpenCAMLib 3D"] --> SIM
    CAM --> POST["Clean-Room Postprocessors<br/>HAAS · Fanuc · Sinumerik · Heidenhain · Mazak · Okuma · Brother Speedio · Syntec"]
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
- **STEP AP203 / AP214 / AP242** B-Rep import/export, triangulation, and optional **AP242 PMI/GD&T** annotation extraction (dimensional tolerances, ISO fits, Ra/Rz surface finish, thread callouts, datums) via **Open CASCADE Technology (`cadquery-ocp`)** & STEP Part 21 parser.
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
- **WebAssembly Real-Time Cutting (`frontend/wasm/opencam_sim.wasm`, ~114 KiB)**: Compiled directly from Rust (`wasm32-unknown-unknown`) for zero-dependency frame-by-frame progressive 3D material removal inside Three.js at interactive frame rates.
- **Industrial Collision & Gouge Detection**: `RAPID_IN_STOCK` (`G00` crash), `CHUCK_COLLISION`, `HOLDER_COLLISION` (3D holder vs chuck jaws), and `PART_GOUGE` (Dexel vs target CAD tolerance audit).
- **Shop-Floor Independent NC-to-3D Backplotter v2 (`opencam/simulation/backplotter.py`, `POST /api/gcode/backplot`)**: Parses raw NC text across all 8 dialects (`haas`, `fanuc`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`), supports ISO `M98 P.. L..`/`Oxxxx..M99`, HAAS `M97`, Heidenhain `CALL LBL n REP m`/`LBL n..LBL 0` (with recursion-depth & expanded-block guards), `G70 P.. Q..` finish contour replay, `G52`/`G92` local coordinate shifts, and automatic tool diameter/nose-radius parsing from shop-floor comments, validates `R`/`CR=` & `I/J/K` arcs (`chord <= 2*R + 1e-3`), builds accurate 3D Rust Dexel removal meshes, cross-checks backplotted geometry against source CLData (`compare_backplot_to_toolpath`), and supports direct `.nc`/`.mpf`/`.eia`/`.min`/`.h` upload in Studio UI.
- **Fast Rust G-Code Verifier**: Streaming parser checking syntax, tape delimiters, `M30`, modal polar balance (`G112`/`G113`, `G12.1`/`G13.1`, `TRANSMIT`/`TRAFOOF`), coolant balance (`M08`/`M09`), and axis limits.

### 4. Clean-Room CNC Postprocessors
- **`baltsystem`**: Balt-System NC-210 / NC-310 (`.nc` — turning & 3/5-axis milling, `G96/G97`, `G71`, `G76`, compact `G83` R-plane, 3+2 tilted working planes `G68.2`/`G53.1`/`G69`, `G41`–`G43`).
- **`haas`**: HAAS SL-30 / ST / VF / UMC-750 (`.nc` — `G96/G97`, `G50`, `G32/G76`, `G71`, `G83/G84`, `M154/M155`, `M133/M135`, `G112/G113`, 5-axis `G234`/`G68.2`/`G53.1`, multi-channel `M199`/`M200+N`).
- **`fanuc`**: Fanuc 0i-TF / 0i-MF / 30i-B (`.nc` — 2-block `G71`, 2-block `G76`, micron `G83 Q`, `M29`/`G84`, `G12.1/G13.1`, 5-axis `G43.4`/`G68.2`/`G53.1`, multi-channel `G114.1`/`M200+N`).
- **`sinumerik`**: Siemens Sinumerik 840D sl (`.mpf` — `DIAMON`, `LIMS=`, `G33`/`CYCLE97`, `CYCLE83`/`CYCLE84`, `SETMS(2)`, `TRANSMIT`/`TRAFOOF`, 5-axis `TRAORI`/`ORIWKS`/`CYCLE800`, multi-channel `COUPON`/`COUPOF`/`WAITM`).
- **`heidenhain`**: Heidenhain TNC 640 / iTNC 530 Klartext (`.h` — `BEGIN/END PGM`, `BLK FORM`, `TOOL CALL`, `M91`, `CR`/`CC+C`, `CYCL DEF 200`/`207`/`32`, `M120`, `PLANE SPATIAL`, `FUNCTION TCPM`).
- **`mazak`**: Mazak SmoothX / INTEGREX (`.eia` — `G71`/`G76`, `G12.1`/`G13.1`, `M200`/`M202`, `M203`/`M205`, `G05 P2`/`P0`, `G43.4`/`G68.2`/`G53.1`).
- **`okuma`**: Okuma OSP-P300L / OSP-P300M / MULTUS (`.min` — 6-digit `T`, `G85`/`G81` LAP roughing, `G71` threading, `G33`, `G137`/`G136` polar, `M110`/`M109`, `SB=` live spindle, `G169`/`G49` RTCP, `G131`/`G130` Super-NURBS, `G15 H..`/`G56 H..`, `M02`).
- **`brother`**: Brother Speedio CNC-C00/D00 (`.nc` — high-speed `G100 T.. M06`, synchronous rigid tapping `G77`/`G78` + `G80`, `G81`/`G83` + `G80`, `G05.1` smoothing, `G53` safe retracts, `G68.2`/`G53.1` & `G43.4`).
- **`syntec`**: Syntec 22TA / 22MA (`.nc` — Fanuc/ISO-compatible turn-mill & mill, `G05.1 Q1`/`Q0`, 2-block `G71`/`G76`, `G83`/`G84` + `G80`, `G12.1`/`G13.1` polar, separate `G53`/`G28` safe retracts).
- **Declarative YAML/JSON Post SDK**: shop-customizable machine definitions (`DeclarativePostDefinition`) layering presets, header/footer blocks, and token replacements over any of the 8 built-in dialects.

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

# Independently 3D-backplot & verify any CNC program (.nc/.mpf/.eia/.min/.h) across all 8 dialects
opencam backplot path/to/program.nc --dialect auto

# Generate a printable shop-floor Setup Sheet (HTML or JSON) with Taylor Economics
opencam setup-sheet path/to/part.step --out out/setup_sheet.html --lang ru --currency RUB

# Multi-part fixture-plate nesting (single_wcs or multi_wcs) with tool-change consolidation
opencam nest path/to/part.step --count 4 --mode multi_wcs --out out/nest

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
| `cam_postprocess` | Output verified G-code (`.nc`/`.mpf`/`.eia`/`.min`/`.h`) for all 8 built-in or declarative YAML controllers |
| `cam_backplot_gcode` | Independently 3D-backplot & verify raw NC G-code text or an NC file across all 8 dialects |
| `cam_estimate_economics` | Compute Extended Taylor tool life & single-part/batch manufacturing cost (`USD`/`EUR`/`RUB`) |
| `cam_generate_setup_sheet` | Generate printable HTML or structured JSON setup sheets (`lang=en|ru`, `paper`, Taylor Economics) |
| `cam_nest_project` | Multi-part fixture-plate nesting (`single_wcs`/`multi_wcs`, `grid`/`compact_2d`) with tool-change consolidation |
| `cam_apply_template` | Apply a reusable process template (`opencam://templates`) with Kienzle recalculation & AFR geometry adaptation |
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

## Documentation & Contributing

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — layer map, data flow, Rust PyO3/WASM boundaries, and license separation.
- **[ROADMAP.md](ROADMAP.md)** — Production 1.0 vs Experimental matrix, milestones (`v1.1`–`v2.0`), and modular Good First Issues / Help Wanted tasks.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — Python + Rust + WASM setup, verification commands, clean-room rules, and PR checklist.
- **[PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md)** — detailed Safety Gate capability matrix.

Issues and pull requests are welcome! Use the templates under `.github/ISSUE_TEMPLATE/` for bugs, feature requests, and clean-room postprocessor proposals.

---

## License & Open-Source Attribution

OpenCAM is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full details and third-party open-source attributions (Open CASCADE Technology, OpenCAMLib, Clipper2/pyclipr, Trimesh, Shapely, ezdxf, FastAPI, Three.js).
