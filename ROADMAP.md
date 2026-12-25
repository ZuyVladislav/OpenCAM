# OpenCAM Roadmap

OpenCAM evolves through verified engineering milestones with an explicit boundary between **Production 1.0** capabilities (covered by the 20-part Safety Gate and automated tests), **Experimental / Preview** features, and **Future / Help Wanted** roadmap items.

See [PRODUCTION_MATRIX.md](PRODUCTION_MATRIX.md) for current release verification details and [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries.

---

## Capability Maturity Matrix

| Area | Production 1.0 (Verified) | Experimental / Preview (`[EXP]`) | Planned (v1.1 - v2.0 / Help Wanted) |
|---|---|---|---|
| **CAD & AFR** | STEP AP203/AP214 (OpenCASCADE OCP), analytical B-Rep turning profile (`Cylinder`/`Cone`/`Torus`/`Plane` + Hex envelope), STL/OBJ/PLY (Trimesh), DXF (ezdxf), B-Rep face & edge picking | `.stcp` read-only container inspector & migrator | STEP AP242 PMI / GD&T annotations, native 3D engraving AFR on curved walls, thread callout extraction from PMI |
| **Turning & Mill-Turn** | Facing, OD roughing (`G71` / explicit), OD finishing with analytical `G02`/`G03` fillet arcs and balanced TNRC (`G41`/`G42`/`G40`), ID boring, grooving, parting, threading (`G32`/`G76`), peck drilling & rigid tapping, C-axis polar (`G112`/`G12.1`/`TRANSMIT`), radial drilling, face engraving | Multi-channel 2-turret pinch turning & sub-spindle transfer (`WAITM`/`M200+N`, `COUPON`/`G114.1`) | Time-synchronized dual-turret Gantt interference simulation, automatic multi-setup part flip optimization, live B-axis turn-mill toolpaths |
| **Milling (2.5D / 3D / 5-Axis)** | Clipper2 2.5D contours/pockets, constant-engagement HSM adaptive clearing, geometric rest machining, OpenCAMLib 3D DropCutter/Waterline, XY arc fitting (`R` & `I/J`), 3+2 indexed positioning (`G68.2`/`G53.1`/`CYCLE800`) | Simultaneous 5-axis RTCP (`G43.4`/`G234`/`TRAORI`) & Swarf flank milling | Automatic 3D collision-avoidance tool-axis tilting, geodesic/scallop 3D finishing, adaptive plunge roughing |
| **Simulation & Verification** | Rust `LatheDexelStock` & `MillDexelStock` (PyO3 + WebAssembly), 3D SDF `VoxelIpwStock`, `TriangleBvh` holder/fixture collision detection, Gouge/In-Tolerance/Rest deviation colormap, static/modal G-code verifier | Live dual-turret & 5-axis kinematics preview | Multi-setup IPW carryover across Setup 1 -> Setup 2, volumetric Voxel turning for internal undercuts, holder/spindle-head swept-volume checks |
| **Postprocessors** | Clean-room HAAS NGC, Fanuc 0i-TF/0i-MF, Sinumerik 840D sl, `PostProcessorConfig` presets (`R`/`I/J`, `G28`/`G53`/`SUPA`, `N`-numbers, HSM smoothing) | Multi-channel splitting presets (`CH1`/`CH2`) | Heidenhain TNC 640 (Klartext), Mazak Mazatrol ISO / SmoothG, Okuma OSP-P300, postprocessor plugin loader |
| **Studio UX & Shop Floor** | Modular offline ES + vendored Three.js UI, Kienzle spindle power meter, persistent tool/holder/machine/material libraries, bidirectional G-code <-> 3D sync, single-operation recalculation, printable B&W Setup Sheet (HTML/PDF + JSON), standalone Windows sidecar bundle | macOS/Linux desktop packaging recipes | 5-axis collision inspector UI, tool assembly 3D preview, custom Setup Sheet templates, undo/redo history stack |

---

## Release Milestones

### v1.1 — Turning Precision & Multi-Setup Continuity
- [x] Analytical B-Rep turning profile extraction & real `G02`/`G03` fillet arcs across HAAS/Fanuc/Sinumerik (`#29`).
- [x] Single-operation CLData recalculation with cached sibling reuse & printable B&W Setup Sheet HTML/PDF (`#28`).
- [ ] Multi-setup IPW carryover (pass residual stock from Setup 1 directly into Setup 2).
- [ ] Volumetric Voxel turning mode for complex internal grooves and undercut verification.
- [ ] Expanded 20-part+ industrial benchmark corpus with automated regression baselines.

### v1.2 — Postprocessor Ecosystem & Milling Depth
- [ ] Clean-room **Heidenhain TNC 640** (Klartext) postprocessor & verifier rules.
- [ ] Clean-room **Mazak SmoothG / ISO** postprocessor & canned-cycle mappings.
- [ ] 3D engraving AFR projecting single-stroke text onto cylindrical and conical faces.
- [ ] Configurable postprocessor YAML/JSON machine definitions without modifying Python source.

### v2.0 — Full 5-Axis & Multi-Channel Maturity
- [ ] Automatic 5-axis collision-free tool-axis tilt optimization around arbitrary STEP fixtures.
- [ ] Time-synchronized dual-turret Gantt chart & dynamic turret-to-turret interference detection.
- [ ] STEP AP242 PMI/GD&T reader driving automatic tolerances, surface finish targets, and thread specs.
- [ ] Cross-platform signed installers (Windows, Linux AppImage, macOS).

---

## Modular Contributor Tasks (Good First Issues / Help Wanted)

Pick a self-contained task below and open an issue or PR referencing the scope. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and verification commands.

### 1. New Clean-Room Postprocessor (e.g. Heidenhain TNC 640, Mazak ISO, Okuma OSP)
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
