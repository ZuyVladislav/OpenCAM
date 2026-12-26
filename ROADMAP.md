# OpenCAM Roadmap

OpenCAM evolves through verified engineering milestones with an explicit boundary between **Production 1.0** capabilities (covered by the 20-part Safety Gate, 20-part parametric STEP corpus, and automated tests), **Experimental / Preview** features, and **Future / Help Wanted** roadmap items.

See [PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md) for current release verification details and [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries.

---

## Capability Maturity Matrix

| Area | Production 1.0 (Verified) | Experimental / Preview (`[EXP]`) | Planned (v1.1 - v2.0 / Help Wanted) |
|---|---|---|---|
| **CAD & AFR** | STEP AP203/AP214/AP242 (OpenCASCADE OCP) + STEP AP242 PMI/GD&T reader (tolerances, ISO fits, Ra/Rz roughness, thread callouts, datums -> `PartAnalysis.pmi` & planner/Setup Sheet), analytical B-Rep turning profile (`Cylinder`/`Cone`/`Torus`/`Plane` + Hex envelope), angled B-axis feature AFR (`tilted_holes` & `tilted_planes` 15°..75° on rotational bodies), planar & curved cylindrical/conical 3D face engraving contour extraction, internal micro-chamfer detection, hex cone deduplication, STL/OBJ/PLY (Trimesh), DXF (ezdxf), B-Rep face & edge picking, 20-part parametric STEP corpus | `.stcp` read-only container inspector & migrator | Full XCAF PMI graphical presentation & semantic surface binding |
| **Turning & Mill-Turn** | Facing, OD roughing (`G71` / `G85` LAP / explicit), OD finishing with analytical `G02`/`G03` fillet arcs and balanced TNRC (`G41`/`G42`/`G40`), ID boring & internal micro-chamfer passes, grooving, parting, threading (`G32`/`G33`/`G76`/`G71` Okuma), peck drilling & rigid tapping, C-axis polar (`G112`/`G12.1`/`G137`/`TRANSMIT`), radial drilling, planar & curved cylindrical/conical 4-axis/5-axis engraving, Multi-Setup Part Flip & Workholding Optimizer (cylindrical datum area scoring, thread clamping exclusion, overhang & `chuck_z_limit` calculation -> `workholding_plan` in metadata & Setup Sheet) | Multi-channel 2-turret pinch turning & sub-spindle transfer (`WAITM`/`M200+N`, `COUPON`/`G114.1`), time-synchronized dual-turret Gantt scheduler with 3-jaw sub-spindle geometry, live 3D CH1+CH2+W animation & accurate `tSec <-> WASM LatheDexelStock` sync honoring `WAITM` barriers, autonomous B-axis turn-mill planning (`MILLTURN_BAXIS_FEATURE` with 2-branch IK, tilted `G83`/`CYCLE83` & automatic `VoxelIpwStock` volumetric IPW) | Simultaneous 5-axis turn-mill contouring |
| **Milling (2.5D / 3D / 5-Axis)** | Clipper2 2.5D contours/pockets, constant-engagement HSM adaptive clearing, geometric rest machining, Adaptive Plunge Roughing (`MILL_PLUNGE_ROUGH` for deep `L/D > 4` pockets), Trochoidal Slot Milling (`MILL_TROCHOIDAL_SLOT` with native `G02`/`G03` arcs & constant radial engagement), 3D Pencil / Corner Rest Finishing (`MILL_3D_PENCIL`, concave valley detection + gouge-guarded projection), OpenCAMLib 3D DropCutter/Waterline, Geodesic / Constant-Scallop 3D surface finishing (`MILL_3D_CONSTANT_SCALLOP`), curved cylindrical/conical 3D engraving (`MILL_CURVED_ENGRAVE`), XY arc fitting (`R` & `I/J`), 3+2 indexed positioning (`G68.2`/`G53.1`/`CYCLE800`, `PLANE SPATIAL`) | Simultaneous 5-axis RTCP (`G43.4`/`G234`/`G169`/`TRAORI`/`FUNCTION TCPM`), Swarf flank milling with gouge-safe ruled-wall guard, and batch-accelerated 5-axis collision-free tool-axis tilt optimization (`optimize_5axis_tool_axes`: Rust `TriangleBvh::check_capsules_batch` + rotary axis limits + spherical smoothing) | Multi-surface impeller barrel-cutter strategies |
| **Simulation & Verification** | Rust `LatheDexelStock` & `MillDexelStock` (PyO3 + WebAssembly), Setup 1 -> Setup 2 IPW carry-over, volumetric 3D SDF `VoxelIpwStock` (turning, boring, drilling, polar C-axis, hex bar & automatic switching for `MILLTURN_BAXIS_FEATURE`), batch-accelerated `TriangleBvh` (`check_capsules_batch`) 3-jaw chuck / per-tool `HolderSpec` / spindle-head collision detection, rotary-axis limit checker, Gouge/In-Tolerance/Rest deviation colormap, static/modal verifier + **Independent NC-to-3D Backplotter & Reverse G-Code Verifier** (`backplot_gcode` + `compare_backplot_to_toolpath`, all 8 dialects, `R`/`CR=` & `I/J/K` arc validation, `POST /api/gcode/backplot` + Studio `.nc`/`.mpf`/`.eia`/`.min`/`.h` upload) & **30-Part Industrial Safety Gate** | Live 3D dual-turret (CH1 + CH2) & 3-jaw sub-spindle W-axis animation with exact `block_index` Gantt sync on `G71`/`G76` & real-time `WAITM`-aware WASM `LatheDexelStock` material removal, interactive Gantt click-to-3D timeline & dynamic 3D `TURRET_TO_TURRET_COLLISION` simulation + 5-axis kinematics preview | Machine-specific full STEP kinematic enclosures & controller-in-the-loop verification |
| **Postprocessors** | Clean-room **HAAS NGC** (`.nc`), **Fanuc 0i-TF/0i-MF/31i** (`.nc`), **Sinumerik 840D sl / ONE** (`.mpf`), **Heidenhain TNC 640** (`.h`), **Mazak SmoothX / Integrex** (`.eia`), **Okuma OSP-P300** (`.min`), **Brother Speedio** (`.nc`, `G100`/`T.. M06`, `G77`/`G78` sync tapping, `G05.1`, `G53`), **Syntec 22TA/22MA** (`.nc`, `G05.1 Q1`, `G71`/`G76`, `G83`/`G84`, `G12.1`/`G13.1`, separate `G53`/`G28`), 17 named `PostProcessorConfig` presets, declarative YAML/JSON postprocessor definitions (`DeclarativePostDefinition`), modal arc & TNRC hardening | Multi-channel splitting presets (`CH1`/`CH2`) | Controller-certified simulator CI parity checks |
| **Studio UX & Shop Floor** | Modular offline ES + vendored Three.js UI (all 8 postprocessors + declarative YAML/JSON upload + effective config sync + Brother Speedio / Syntec / Okuma / Mazak / Heidenhain machine selectors), Undo/Redo history stack (`Ctrl+Z`/`Ctrl+Y` + toolbar buttons via `PUT /api/projects/{id}`), offline vector SVG Tool + `HolderSpec` assembly preview with `L/D > 5` chatter warning, 5-axis collision & rotary-limit playback slider inspector, interactive Dual-Turret Gantt timeline with click-to-3D & `WAITM`-synced WASM cutting in `Sim` tab, 18 GOST/DIN/AISI materials + Kienzle spindle power meter, persistent tool/holder/machine/material libraries with CSV/JSON/ISO 13399 importers, bidirectional G-code <-> 3D sync, single-operation recalculation, localized printable B&W Setup Sheet (`lang=en|ru`, `paper=a4_portrait|a4_landscape`, PMI/GD&T & Workholding Plan sections, HTML/PDF + JSON), standalone Windows sidecar bundle | macOS/Linux desktop packaging recipes | Custom multi-holder STEP 3D assembly preview |

---

## Completed Milestones (Merged into `main`)

- [x] **W1 (`#29`)** — Analytical B-Rep turning profile extraction (`Cylinder`/`Cone`/`Torus`/`Plane` + Hex envelope) and real `G02`/`G03` fillet arcs across HAAS, Fanuc, and Sinumerik.
- [x] **W2–W3 (`#32`)** — Multi-setup IPW carry-over (`Setup 1 -> Setup 2` flip in Rust Dexel + WASM + Voxel SDF) and full `VoxelIpwStock` turning, boring, drilling, polar C-axis, and hex-bar support.
- [x] **W4 (`#31`)** — 3D STEP engraving contour extraction (`DetectedEngraving`), coaxial hex cone deduplication, and internal micro-chamfer detection/machining (`DetectedChamfer`).
- [x] **W5 (`#34`)** — 10 new parametric OpenCASCADE STEP part families and automated 20-part STEP corpus benchmark (`opencam/benchmarks/step_corpus.py`).
- [x] **W6 (`#33`)** — Clean-room **Heidenhain TNC 640** (`.h`) and **Mazak SmoothX / Integrex** (`.eia`) postprocessors, 8 new named presets, automatic TNRC `G40` cancel hardening, and upgraded G-code verifier.
- [x] **W7 (`#28`)** — Single-operation CLData recalculation with cached sibling reuse and offline printable B&W Setup Sheet (HTML/PDF + JSON).
- [x] **W8 (`#30`)** — Open-source community documentation (`ROADMAP.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`) and GitHub issue/PR templates.
- [x] **v1.1 — Collision Precision & Shop-Floor Polish** — 3D 3-jaw chuck / per-tool `HolderSpec` / spindle-head BVH collisions + automatic hex `phase_angle_deg` alignment (`#36`), 5-axis collision & rotary-limit playback inspector UI, declarative YAML/JSON postprocessor definitions, and CSV / JSON / ISO 13399 XML tool & holder library import/export drivers (`#37`, `#38`).
- [x] **v1.2 — Postprocessor Ecosystem & Milling Depth** — Clean-room **Okuma OSP-P300** (`.min`) postprocessor (`G85`/`G81` LAP, `G71` threading, `G137`/`G136` polar, `G169` RTCP, `G131`/`G130` Super-NURBS) + `okuma_multus_u3000`/`okuma_mu5000v_5axis` profiles & verifier rules, curved cylindrical/conical 3D engraving (`MILL_CURVED_ENGRAVE` + B-Rep AFR + 4-axis C-wrap & 5-axis RTCP), Geodesic / Constant-Scallop 3D surface finishing (`MILL_3D_CONSTANT_SCALLOP`), and Studio post-config UI sync for all built-in and declarative posts (`#39`, `#40`).
- [x] **v2.0 Part 1 — Full 5-Axis & Multi-Channel Maturity + STEP AP242 PMI** — Automatic 5-axis collision-free tool-axis tilt optimization (`optimize_5axis_tool_axes`, `TriangleBvh` obstacle avoidance + rotary axis limits + steep/inverted cone handling + spherical smoothing), time-synchronized Dual-Turret Gantt scheduler & dynamic 3D `TURRET_TO_TURRET_COLLISION` interference simulation (`GET /api/projects/{id}/multichannel/{setup_id}/gantt` + offline Gantt timeline in Studio `Sim` tab), STEP AP242 PMI / GD&T reader (`extract_step_pmi` -> `PartAnalysis.pmi` driving planner tolerances/Ra/threads & Setup Sheet), and localized printable B&W Setup Sheet (`lang=en|ru`, `paper=a4_portrait|a4_landscape`).
- [x] **v2.0 Part 2 — Rust Batch BVH, Live Dual-Turret 3D, Live B-Axis Turn-Mill, 18 Materials & Studio UX** — Native Rust `TriangleBvh::check_capsules_batch` (zero per-candidate JSON serialization in PyO3) & Swarf ruled-wall gouge-guard (`swarf_gouge_guard`), 3-jaw sub-spindle geometry + synchronized `timeline_frames` + live 3D CH1/CH2/W animation with interactive Gantt click-to-3D, live B-axis turn-mill operations (`MILLTURN_BAXIS_FEATURE` with 2-branch B-head IK, `G68.2`/`G53.1`/`CYCLE800` & BVH checks), expanded 18-material GOST/DIN/AISI Kienzle database, and Studio Undo/Redo history stack (`Ctrl+Z`/`Ctrl+Y`) + offline SVG tool & `HolderSpec` assembly preview with `L/D > 5` chatter warning.
- [x] **v2.1 — Autonomous B-Axis & Workholding Planning, Industrial HSM Strategies & Brother Speedio / Syntec Postprocessors** — OpenCASCADE B-Rep AFR for angled holes (`tilted_holes`) and angled flats/pockets (`tilted_planes`, 15°..75°), automatic `MILLTURN_BAXIS_FEATURE` generation on `B_HEAD_TURNMILL` centers (`mazak_integrex_i200`, `okuma_multus_u3000`) with tilted `G83`/`CYCLE83` cycles & automatic `VoxelIpwStock` volumetric IPW switching, 3 new industrial HSM strategies (`MILL_PLUNGE_ROUGH`, `MILL_TROCHOIDAL_SLOT` with `G02`/`G03` arcs, `MILL_3D_PENCIL` concave corner rest finishing), Multi-Setup Part Flip & Workholding Optimizer (datum area scoring, thread clamping exclusion, overhang & `chuck_z_limit` -> `workholding_plan` in metadata & Setup Sheet), accurate `tSec <-> WASM LatheDexelStock` sync with `WAITM` barriers, and 2 new clean-room postprocessors (**Brother Speedio** `brother` + `brother_speedio_s700`, **Syntec** `syntec` + `syntec_22ta_turnmill`) with verifier rules and Studio UI wiring.
- [x] **v2.2 — Independent NC Backplotter / Reverse G-Code 3D Verifier, Helical 90° Arcs, Exact Block-to-Gantt Sync & 30-Part Industrial Safety Gate** — Independent NC-to-3D backplotter (`opencam/simulation/backplotter.py`) parsing raw G-code across all 8 dialects (`haas`, `fanuc`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`) with `G90`/`G91`, `G17`/`G18`/`G19`, `DIAMON`/`DIAMOF`, polar `G112`/`G12.1`/`TRANSMIT`/`G137`, tilted planes `G68.2`/`CYCLE800`/`PLANE SPATIAL` + `CYCL DEF 7.0 DATUM SHIFT`, `R`/`CR=` & `I/J/K` geometric arc validation (`chord <= 2*R + 1e-3`), optional Rust Dexel 3D removal mesh, CLData cross-verification (`compare_backplot_to_toolpath`), `POST /api/gcode/backplot` REST endpoint, and direct `.nc`/`.mpf`/`.eia`/`.min`/`.h` upload in Studio UI; 90° quarter-arc helical ramp entry (`_emit_helical_ramp_entry`), 3+ converging sloped-wall 3D pencil vertex miter (`_compute_pencil_vertex_offset`), exact `block_index` propagation in `multichannel_gantt.segments` for 1-to-1 `G71`/`G76` timestamp binding, Heidenhain `CYCL DEF 7.0 DATUM SHIFT` & helical Z support, and expanded **30-Part Industrial Safety Gate** (`default_30_safety_gate_cases()`) with integrated backplot cross-verification (30/30 PASS, 0.0000 mm max delta).

---

## Next / v1.2 - v2.0 Milestones

### v1.1 — Collision Precision & Shop-Floor Polish (Completed)
- [x] Full 3D 3-jaw chuck, per-tool `HolderSpec`, and spindle-head collision checks plus automatic hex `phase_angle_deg` alignment.
- [x] 5-axis collision & rotary-limit inspector UI in Studio playback slider.
- [x] Configurable postprocessor YAML/JSON machine definitions without modifying Python source.
- [x] Tool & holder library import drivers (CSV / JSON / ISO 13399).

### v1.2 — Postprocessor Ecosystem & Milling Depth (Completed)
- [x] Clean-room **Okuma OSP-P300** postprocessor & verifier rules.
- [x] 3D engraving AFR & toolpaths projecting single-stroke text onto cylindrical and conical faces.
- [x] Geodesic / constant-scallop 3D surface finishing strategies.

### v2.0 — Full 5-Axis & Multi-Channel Maturity
- [x] Automatic 5-axis collision-free tool-axis tilt optimization around arbitrary fixtures/obstacles & rotary limits (`optimize_5axis_tool_axes`), accelerated via Rust `TriangleBvh::check_capsules_batch` with Swarf ruled-wall gouge-guard.
- [x] Time-synchronized dual-turret Gantt chart, 3-jaw sub-spindle collision geometry, live 3D CH1+CH2+W animation & interactive Gantt click-to-3D (`simulate_dual_turret_gantt` + REST API + Studio `Sim` tab).
- [x] Live B-axis turn-mill operations (`MILLTURN_BAXIS_FEATURE`) on `B_HEAD_TURNMILL` centers (Mazak Integrex, Okuma MULTUS, Sinumerik).
- [x] STEP AP242 PMI/GD&T reader driving automatic tolerances, surface finish targets, and thread specs (`extract_step_pmi` -> `PartAnalysis.pmi`).
- [x] Expanded 18-material GOST/DIN/AISI Kienzle database (ISO P/M/K/N/S including 30ХГСА, 09Г2С, 316L, ВЧ50, АМг6, В95/7075-T6, ВТ6, Inconel 718).
- [x] Studio Undo/Redo history stack (`Ctrl+Z`/`Ctrl+Y`) & offline SVG tool + `HolderSpec` assembly dimensional preview with `L/D > 5` chatter warning.
- [x] Localized & print-variant Setup Sheet (`lang=en|ru`, `paper=a4_portrait|a4_landscape`, PMI section).
- [ ] Cross-platform signed installers (Windows, Linux AppImage, macOS).

---

## Modular Contributor Tasks (Good First Issues / Help Wanted)

Pick a self-contained task below and open an issue or PR referencing the scope. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and verification commands.

### 1. New Clean-Room Postprocessor (e.g. Okuma OSP-P300, Brother Speedio, Syntec)
- **Files:** `opencam/postprocessors/<dialect>.py`, `opencam/postprocessors/__init__.py`, `opencam/postprocessors/verifier.py`, `tests/test_<dialect>_post.py`
- **Interface:** Subclass `PostProcessor` in `opencam/postprocessors/base.py`, decorate with `@register_postprocessor`, honor `PostProcessorConfig` (`arc_format`, `retract_mode`, `use_line_numbers`, `hsm_smoothing_enabled`), and add modal verification rules in `verify_gcode()`.
- **Acceptance criteria:** Clean-room implementation from public controller manuals only, balanced modal states (arcs, coolant, TNRC, canned cycles), safe retracts, `pytest` coverage across turning/milling/drilling demos.

### 2. Tool & Holder Library Import Drivers (JSON / CSV / ISO 13399)
- **Files:** `opencam/models/libraries.py`, `opencam/models/tools.py`, `opencam/api/server.py`, `tests/test_tech_database_and_libraries.py`
- **Interface:** Add validated importers converting external CSV/JSON tool catalogs into `ToolSpec` and `HolderSpec` Pydantic models without altering existing `UserLibraryStore` persistence format.
- **Acceptance criteria:** Strict Pydantic validation, unit/range guards, round-trip persistence test, zero non-permissive dependencies.

### 3. 5-Axis Collision & Axis-Limit Inspector UI
- **Files:** `frontend/js/panels.js`, `frontend/js/viewport3d.js`, `frontend/styles.css`, `tests/test_modular_studio_and_gcode_sync.py`
- **Interface:** Consume `collisions` and rotary axes (`a`, `b`, `c`) from `/api/projects/{id}/simulation/{setup_id}` to highlight offending frame ranges on the playback slider and jump the 3D view straight to the collision point.
- **Acceptance criteria:** Strictly offline (no external CDN/URLs), works cleanly with both 3-axis and 5-axis payloads, passes JS syntax checks and offline frontend tests.

### 4. STEP AP242 PMI / Tolerance Annotation Reader
- **Files:** `opencam/geometry/loader.py`, `opencam/geometry/analyzer.py`, `tests/test_geometry_and_models.py`
- **Interface:** Optional OpenCASCADE XCAF reader extracting basic linear/diameter tolerances and thread annotations into `PartAnalysis` when present in a STEP file.
- **Acceptance criteria:** Graceful fallback when no PMI entities exist or when OCP is not installed, strict analytical tests using synthetic parametric files.

### 5. Expanded Workpiece Material Database Entries (GOST / DIN / AISI)
- **Files:** `opencam/models/materials.py`, `tests/test_tech_database_and_libraries.py`
- **Interface:** Add verified `MaterialSpec` entries with ISO 513 group, hardness (`HB`), density, and Kienzle constants (`kc1_1_mpa`, `mc_exponent`) sourced from open engineering handbooks.
- **Acceptance criteria:** Documented public engineering reference values, Kienzle spindle power test confirming realistic cutting forces vs baseline `steel_45`.

### 6. Setup Sheet Localization & Shop-Floor Print Variants
- **Files:** `opencam/reports/setup_sheet.py`, `tests/test_w7_studio_ux_and_setup_sheet.py`
- **Interface:** Optional `lang` parameter (`en` / `ru`) or paper-size option (`A4 portrait` / `A4 landscape`) preserving strict B&W print styling and full HTML escaping.
- **Acceptance criteria:** Zero external URLs, valid `@media print` rules, XSS escaping preserved, JSON schema backwards compatible.
