# Changelog

All notable changes to **OpenCAM Studio** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While OpenCAM is in active pre-1.0 engineering development and shop-floor validation, releases follow the `0.x.y` series.

## [0.9.8] - 2027-01-02 (Pre-1.0 Beta / Release Candidate — Final Emitted G-Code Verification & Rust BatchDropCutter/HSM)

### Added
- **Native Multi-Threaded Rust `BatchDropCutter` & `2D HSM Engagement` (`crates/opencam-sim/src/drop_cutter.rs`, `hsm_engagement.rs`, `opencam/cam/rust_accel.py`, `hsm.py`, `mold_3d.py`):**
  - Integrated native Rayon-parallel analytical Rust `BatchDropCutter` (flat, ball, and bull-nose/toroidal cutters) and 2D HSM radial engagement engine into `cam/hsm.py` and `cam/mold_3d.py` (`surface_fn_from_mesh`), with blake2b vertex/face hashing for mutation-safe BVH caching.
  - Upgraded `_ball_env_z` to a hexagonal covering lattice + multi-seed polar-radial refinement achieving `< 0.001 mm` accuracy even on `R=0.20 mm` and `R=0.40 mm` narrow bosses.
- **Post-Postprocessor Final Emitted G-Code Verification (`opencam/postprocessors/base.py`, `declarative.py`, `service.py`):**
  - Rejected coordinate/motion/multiline injections in custom `code_replacements`, `coolant_on_code`, `coolant_off_code`, `program_header_lines`, and `program_footer_lines`.
  - Audited the **final emitted NC text** across `postprocess`, `preview_postprocess`, and `download` (REST/MCP) against the clean baseline motion stream and via direct 3D simulation (`TriangleBvh` + stock + active fixtures) before emitting `release_gate=PASS`.
- **Full Strict Regression Suite (`tests/test_milestone65_astra_strict_go_v098.py`):**
  - Added 25 targeted regression tests covering post-postprocessor NC verification, full digest & immutable payload, mandatory `NOT_VERIFIED` without Rust, turning radial/subdivided/groove gouges, full-diameter `G81..G85` drilling/tapping against part & clamps, 5X SLERP BVH, swept `G00` down to `0.020 mm`, adaptive `<= 0.002 mm` arcs, blocked 5X rewind/retract, CLI gate-before-write, strict Pydantic `allow_draft`, single-block & frame-0 CIMCO crashes, modal `G84`/`G93` in Python & Rust, Swiss `S0` & sub-spindle reach, boring bar clearance before `chamfer_only`, 5-post robot FK checks, Wire EDM outward `G40`, and `G71` missing `N<P>`/`N<Q>` errors.

### Fixed
- **Rust `opencam-sim` Geometry & Verifier (#186):**
  - `bvh.rs`: added rotational 5X SLERP swept AABB (`swept_axis_arc_bounds`) + 1.5 deg intermediate SLERP sampling and ternary peak refinement catching in-place rotary gouges under large horizontal and sloped triangles.
  - `voxel_ipw.rs`, `tri_dexel.rs`: added resolution-independent continuous analytical `exact_swept_aabb_witness`, slab-clipped dense swept probing (`<= min(0.05*R, dx/4)`), catching diagonal `0.08 mm` corner clips and `0.020 mm` tangential `G00` grazes across `18×18×12`, `36×36×18`, and `80×80×40` grids.
  - `gcode.rs`: synchronized Rust `verify_gcode_fast` with Python modal tracking for `G93`/`G94`/`G95`, `S`, `F`, and `G84`/`G74`/`G77`/`G78`/`CYCLE84` (rejecting `G93+G84`, unbalanced `G93`, and modal tapping pitch drift).
- **Safety Gate, Simulators, CAM, Robotics & Packaging:**
  - `service.py`, `simulation/engine.py`: expanded SHA-256 verification digest to include all cycle parameters and raw vertex/face bytes of `part_mesh` and `fixture_assembly`; returned deep-copied immutable `SimulationResult` from `get_simulation_payload`; introduced explicit boolean `native_rust_verified` forcing `release_gate="NOT_VERIFIED"` whenever Rust `opencam_sim` is absent; restricted `is_official_setup_report=True` to non-weakened tool/holder/margin parameters.
  - `simulation/engine.py`: rewrote `_verify_analytic_turning_gouges` using exact triangle-edge Z-slicing to catch pure radial crashes (`G01 X24`), `0.1 mm` subdivided micro-segments, and OD groove gouges without false-flagging `G32`/`G76` metric threads; enabled full-diameter, full-depth `G81..G85` checks against both `part_mesh` and fixtures; enabled single-frame (`len(frames) == 1`) gouge checks.
  - `simulation/gcode_simulator.py`, `models/fixture_assembly.py`: replaced fixed 6 deg arc stepping with adaptive chordal discretization (`chord_tol <= 0.002 mm`), enabled collision/gouge checking from frame index `0` across Python/REST/MCP/CIMCO Light, and reported unresolved `G71`/`G70 P.. Q..` block labels as `valid=False`.
  - `cam/five_axis.py`, `models/cldata.py`, `cam/impeller_5axis.py`, `cli.py`: flagged unresolvable clamp-colliding 5X rewind-retract paths (`collision_free=False`, `rewind_blocked=True`, `REWIND_COLLISION_BLOCKED`), moved `opencam process` CLI simulation/gate strictly before `.nc` file write (with `--allow-draft` override), and enforced `parse_strict_bool` on ready Pydantic models (`model_copy(update={"allow_draft": "false"})`).
  - `postprocessors/verifier.py`, `cam/swiss_turn.py`, `cam/turning.py`, `cam/auto_process.py`, `robotics/postprocessors.py`, `cam/wire_edm.py`: checked every modal `G84` position and `Brother`/`Sinumerik` `G93->G94` loss; rejected `S0`/`M03 S0` and out-of-reach CH2 sub-spindle clamp positions in Swiss-Type; moved boring-bar clearance before `chamfer_only` with anti-spoof shank floor `0.84*D` and auto-sized micro boring bars for small internal chamfers; enforced unconditional FK verification against `target_poses` across all 5 robot posts; directed Wire EDM `G40` lead-out strictly along the outward contour normal.
  - `THIRD_PARTY_LICENSES.md`, `NOTICE`, `pyproject.toml`, `setup.py`, `crates/opencam-sim/pyproject.toml`, `api/server.py`: cleanly separated `cadquery-ocp` (`Apache-2.0`) from `OCCT` (`LGPL-2.1 + OCCT Exception`), bundled `LICENSE`/`NOTICE` inside `opencam_sim` wheel (with sanitized CycloneDX SBOM), and bundled `frontend/` inside `opencam` wheel so `GET /` serves HTTP 200 directly from wheel installs.

### Verified (`v0.9.8`)
- `pytest -n 6 -q --tb=short`: **`994 passed, 1 skipped, 0 failed`**; `cargo test --features wasm --locked` **`32/32 PASS`**, `clippy -D warnings` (native + wasm32 + desktop) **`0` warnings**; `ruff` & `node --check` **`0` errors**; **`133/133` (`100%`) REST ↔ MCP parity (`134` MCP tools)**; `CIMCO Light` **`36/36 PASS`** (`0` collisions); `AFR 988` **`99.19%`** (`0` regressions); `hard988` **`988/988`** + `web1000` **`991/991`** (**`17,811/17,811`** NC programs PASS, `col_files=0`, `gouge_files=0`); `opencam-desktop.exe --smoke-test` **`9/9 PASS`**; **`0`** local path strings in `opencam_sim.wasm`, `opencam-desktop.exe`, `opencam_sim-0.9.8` wheel (`LICENSE`/`NOTICE` bundled, SBOM sanitized), and `opencam-0.9.8` wheel (`frontend/` bundled, isolated `GET / -> HTTP 200`); Chrome `1440×900` (`--headless=new`, `v0.9.8`, `346` DOM IDs, `0` console errors, `0` horizontal overflow) verified.

## [0.9.7] - 2027-01-02 (Pre-1.0 Beta / Release Candidate — Strict Safety Gate & Blind-Spot-Free Geometry Core)

### Added
- **SHA-256 Version-Pinned Monotonic Release Gate (`opencam/service.py`, `postprocessors/verifier.py`, `api/server.py`, `mcp/server.py`):**
  - Pinned simulation, fixture collision, and postprocessing results to a canonical SHA-256 digest of toolpaths, tools, stock, and active fixture assemblies; mutating setup/fixtures/trim or missing verification automatically invalidates stale caches and yields `NOT_VERIFIED` (never `PASS`).
  - Enforced monotonic status priority (`FAIL > UNSUPPORTED > INCOMPLETE > NOT_VERIFIED > PASS`) so no downstream component can upgrade a negative status back to `PASS`.
  - Added strict boolean parsing for `allow_draft` across REST and MCP (string `"false"` or non-bool values are rejected/blocked; production exports strip `gcode` and return `HTTP 422` / `RELEASE_GATE_BLOCKED`).
- **Exact Analytical BVH Cutter-vs-Triangle Gouge Engine (`crates/opencam-sim/src/bvh.rs`, `simulation/engine.py`, `gcode_simulator.py`):**
  - Added `TriangleBvh::check_mill_segments_gouge` with scale-normalized Moller-Trumbore axial pierce + segment-triangle distance, eliminating large-triangle sampling blind spots (catches exact `4.0 mm` gouges on `100×100 mm` single triangles and `100×100×20 mm` boxes with `FAIL` / `HTTP 422`).
  - Added resolution-independent exact CSG edge/corner `G00` witness checks in Rust `TriDexelStock` and `VoxelIpwStock` (catches `Y=24.9, Z=-0.1` and corner `X=23.4, Y=23.4, Z=-6` across resolutions `18`, `36`, and `80`).
- **Strict Regression Suites (`tests/test_milestone62_strict_go_gate_geometry.py`, `tests/test_milestone62_strict_go_posts_cam.py`):**
  - Added 61 targeted regression tests covering every gate bypass, geometric blind spot, postprocessor synchronization edge case, CAM/CAD/robotics counterexample, and strengthened full-radius unwrapped `A/C` impeller swept tests (`0.005 mm` threshold).

### Fixed
- **Safety Gate & Geometry Core (#181):**
  - Removed global name-based gouge suppression (`_setup_has_nominal_step_undercut_ops`); turning/drilling allowances are scoped strictly by `OperationKind` and never disable sibling milling operations (`pre-drill` gouge gets `FAIL` / `HTTP 422`).
  - Isolated `custom_frames` in `check_fixture_assembly_collisions_in_setup` so ad-hoc frame queries never overwrite official setup fixture reports.
  - Enabled `TriDexelStock` verification on single-frame programs (`len(frames) >= 1`) and forced `NOT_VERIFIED` / `valid=False` whenever requested material verification did not execute.
  - Added continuous swept `G02/G03` arc subdivision and cross-`op_id` collision checking in `fixture_assembly.py`, `service.py`, and `machine_tree.rs`.
  - Upgraded `impeller_5axis.py` to an 8-tier continuous conical/ball/holder envelope covering the lower 22% flute without step caps or `0.02 mm` discounts (`0` penetrations across `D4..D8 × 5..7` blade matrix) and upgraded direct `insert_5axis_rewind_retract_moves` in `five_axis.py` to lift safely over clamps.
  - Fixed scale-normalized determinant threshold in `bvh.rs` `segment_triangle_distance`/`ray_triangle_intersect`, added exact contour-edge BVH guard in 3+2 replanner (`service.py`), and added Rust BVH chord-gouge repair loop in `generate_3d_dropcutter_toolpath` (`milling.py`).
- **Postprocessors, CAM, CAD, Robotics & Packaging:**
  - `cam/hsm.py`, `cam/mold_3d.py`: adaptive G02/G03 arc sampling (`<= 0.8 mm`, `<= 2 deg`) for HSM boss clearance and uniform 2D disk grid (`<= 0.35 mm`) in `_ball_env_z`.
  - `postprocessors/*`: synchronized modal spindle `S` and feed `F` before `G84`/`G74`/`G77`/`G78`/`CYCLE84`/`CYCL DEF 207` across all 9 posts (including `ctx.spindle_rpm` updates in `brother.py` and `sinumerik.py`) and enforced final-NC tapping `S`/`F` pitch checks in `verifier.py`.
  - `cam/swiss_turn.py`: required physical material-removal proof for `part_off` confirmation (parting tool identity, part cutoff Z window, positive feed `F > 0`, non-zero continuous radial sweep without `G00` crash).
  - `cam/five_axis_pro.py`: fixed polar singularity cone detection (`hypot(A, B) < cone`) so explicit `B=0` with nonzero `A` on `AC_TABLE` never distorts `C` or `tool_axis`.
  - `cam/turning.py`: ensured `check_boring_bar_clearance=False` / `strict_boring_clearance=False` can never silence `BORING_BAR_COLLISION` warnings, forcing `release_gate="FAIL"` (draft-only via explicit `allow_draft=True`).
  - `robotics/kinematics.py`, `robotics/postprocessors.py`: added SHA-256 `target_poses_digest` and strict length/alignment checks across all 5 robot postprocessors (`zip(..., strict=True)`) so truncated IK trajectories can never drop unreachable tails.
  - `simulation/gcode_simulator.py`: added 1/2-line `G71` multi-pass roughing expansion and `G70` finishing replay, and fixed `G76` threading feedrate (`pitch * RPM` without clamping `max(feed, 50.0)`).
  - `cam/shopfloor_edit.py`, `service.py`: evicted `f"{setup_id}:{dialect}"` G-code cache keys on trim and rejected unsafe `safe_retract_z` below cutting/stock/fixture clearance.
  - `geometry/analyzer.py`, `cad/step_doctor.py`: exact B-Rep ray-casting + logarithmic solid-classifier probing with reusable `BRepClass3d_SolidClassifier` catching thin blind-hole bottoms down to `0.01 mm`.
  - `cam/wire_edm.py`: added short local `G01 G40` lead-out + wire cut (`M50`/`M21`/`T95`) + dry `G00` + re-thread (`M60`/`M20`/`T94`) around glue tabs (eliminating interior diagonal cutting moves).
  - `robotics/waam.py`: checked physical bead overlap directly against actual emitted layer radial step `|r_i - r_{i-1}| <= 0.65 * bw` regardless of effective tilt angle.
  - `THIRD_PARTY_LICENSES.md`, `README.md`, `impeller_5axis.py`: separated `OpenBLAS (BSD-3-Clause)` from `libgfortran / GCC runtime (GPL-3.0-or-later WITH GCC-exception-3.1)`; generated dynamic default impeller/port names reflecting actual `blade_count` and `bend_angle_deg`.

### Verified (`v0.9.7`)
- `pytest -n auto --dist loadscope -q --tb=short`: **`946 passed, 1 skipped, 0 failed`**; `cargo test --features wasm --locked` **`20/20 PASS`**, `clippy -D warnings` (native + wasm32 + desktop) **`0` warnings**; `ruff` & `node --check` **`0` errors**; **`133/133` (`100%`) REST ↔ MCP parity (`134` MCP tools)**; `CIMCO Light` **`36/36 PASS`** (`0` collisions); `AFR 988` **`99.19%`** (`0` regressions); `hard988` **`988/988`** + `web1000` **`991/991`** (**`17,811/17,811`** NC programs PASS, `col_files=0`, `gouge_files=0`); `opencam-desktop.exe --smoke-test` **`9/9 PASS`**; **`0`** local path strings in `opencam_sim.wasm`, `opencam-desktop.exe`, `opencam_sim-0.9.7` wheel, and `opencam-0.9.7` wheel (`iso1832_catalog.yaml` verified); Chrome `1440×900` (`--headless=new`, `v0.9.7`, `346` DOM IDs, `0` console errors, `0` horizontal overflow) verified.

## [0.9.6] - 2026-12-31 (Pre-1.0 Beta / Release Candidate — CNC Safety Hardening)

### Added
- **Unified Machine-Verifiable NC Release Gate (`opencam/postprocessors/verifier.py`, `service.py`, `api/server.py`):**
  - Added typed `ReleaseGateStatus` (`PASS`, `FAIL`, `NOT_VERIFIED`, `UNSUPPORTED`, `INCOMPLETE`) and `evaluate_release_gate(...)` across postprocessing and NC export.
  - Industrial G-code download (`GET /api/projects/{id}/gcode/{setup_id}/download`) now blocks with `HTTP 422` whenever ISO errors (including geometrically impossible arcs), `RAPID_IN_STOCK`, collisions, or gouges fail verification; draft preview download requires explicit `?allow_draft=true` (emitting `X-OpenCAM-Draft-Export: true`) (#178).
- **Comprehensive Negative Safety Regression Suites (`tests/test_milestone60_astra_p0_geometry_gate.py`, `tests/test_milestone60_astra_p0_posts_robots_p1.py`):**
  - Added 42 targeted negative tests proving closure of all 16 P0 safety defects and 19 P1 fidelity defects across 5-axis geometry, Rust IPW simulators, ISO postprocessors, Swiss-Type, 6–8X robotics, turning, CAD/DXF/AFR, Wire EDM, and WAAM.

### Fixed
- **5-Axis Geometric Safety Core & Rust IPW Simulators (`P0-01`..`P0-08`, `P1-19`, #178):**
  - `impeller_5axis.py`: removed hardcoded `gouge_count=0` in impeller and port strategies; enforced full 4-capsule `1.0*R` tool/shank/holder collision checks and true vertex/mesh gouge counting on rounded NC coordinates + FK (`0` model vertices inside ball cutter sphere).
  - `five_axis.py`: added continuous post-rewind collision audit (`_audit_5axis_continuous_trajectory`) with automatic safe-Z lift over fixtures after `insert_5axis_rewind_retract_moves`.
  - `fixture_assembly.py`, `service.py`, `crates/opencam-sim/src/machine_tree.rs`: implemented adaptive continuous swept subdivision (`<= 0.5*R` linear, `<= 3 deg` rotary) between adjacent toolpath blocks and per-operation tool/holder assembly geometry.
  - `crates/opencam-sim/src/tri_dexel.rs`, `voxel_ipw.rs`, `dexel.rs`, `gcode_simulator.py`: full cutter + shank + holder cross-section rapid checking along entire `G00` travel (`0.1–3.0 mm` lateral stock entry caught in both `TriDexelStock` and `VoxelIpwStock`), plus removed `0.45 mm` dead zone in `LatheDexelStock` (catches `0.4 mm` rapid penetration).
  - `gcode_simulator.py`, `simulation/engine.py`: `gouge_count > 0` now forces `valid=False` and `release_gate="FAIL"`; fixed missing `cur_ax = nax` update in `_simulate_5axis_volumetric`.
  - `mold_3d.py`: exact analytical tangent-plane + multi-ring zoom contact height in `_ball_env_z` (`4.4e-16 mm` error on `Z=X`, `0` gouge).
  - `shopfloor_edit.py`: guaranteed preservation/insertion of safe retracts when trimming rapid/final segments plus arc-AABB intersection checks.
- **Postprocessors, 5X, Swiss-Type, Robotics & Turning (`P0-09`..`P0-16`):**
  - `postprocessors/haas.py`, `fanuc.py`, `mazak.py`, `okuma.py`, `syntec.py`, `baltsystem.py`, `base.py`: fixed `G84` rigid tapping feed (`pitch * RPM` in `G94` vs `pitch` in `G95`/`G99`), preserved hole `(X, Y)` coordinates, and emitted explicit `G43 H..` / `G49` on Haas mill setups.
  - All 8 ISO postprocessors (`fanuc`, `haas`, `sinumerik`, `mazak`, `okuma`, `brother`, `syntec`, `baltsystem`): enforced `G93 -> G94` feed-mode restoration before every canned drilling/tapping cycle.
  - `five_axis_pro.py`: restricted C-axis damping strictly to the polar singularity cone (`|B| < threshold`) and FK-synchronized `tool_axis` on damped blocks.
  - `swiss_turn.py`: inserted mandatory post-parting channel sync barrier (`L35`) before sub-spindle sync release (`COUPOF`/`G811`/`M73`) and CH2 retract; required confirmed parting cutting motion in `simulate_swiss_multichannel`; emitted all planned guide-bushing `W-` rechuck moves on long parts.
  - `robotics/kinematics.py`, `robotics/postprocessors.py`: replaced cross-product orientation error with exact `SO(3)` logarithm (`matrix_to_rotvec` with numerically stable 180-deg pivot), enforced full orientation error check (`<= 2.0 deg`) in J5 singularity damping, emitted 2-axis positioner `E1`/`E2` coordinates in all 5 robot dialects (`KRL`, `RAPID`, `Fanuc LS`, `INFORM`, `URScript`), and strictly rejected unreachable trajectories (`ValueError`).
  - `turning.py`: defaulted `strict_boring_clearance=True`, used real boring bar diameter as default shank diameter, and blocked bore interference (`D12` in `D10`) and insufficient radial clearance with `ValueError`.
- **Simulators, CAD/AFR, Milling, Wire EDM & WAAM Fidelity (`P1-01`..`P1-18`):**
  - `gcode_simulator.py`, `cimco_light.py`: rejected geometrically impossible arcs instead of clamping radius; ran `verify_iso6983` on expanded Macro B NC code without suppressing errors; added `kinematics`/`machine_key` profile support (`BC_TABLE`), `G91` incremental rotary axes, `G20` inch scaling (`* 25.4`), explicit `G53`/`G28` modeling, `G91 G81..G85` `L`-repeats, and Fanuc 1/2-line `G76` threading passes.
  - `simulation/engine.py`: modeled multi-pass `G71` roughing steps (`depth_of_cut`) and `U`/`W` finishing allowances.
  - `service.py`: persisted `trim_toolpath_segments` edits in project operation params across save/regenerate and invalidated stale simulation/fixture/G-code caches immediately.
  - `cam/milling.py`: replaced hardcoded 40-ring pocket limit with adaptive span-based limit + `INCOMPLETE_POCKET_RING_LIMIT` warning; fixed DropCutter default `z_floor` to `zmin` for negative-Z geometry.
  - `geometry/analyzer.py`: topological 3D gauge check (`BRepClass3d_SolidClassifier`) for `is_through` (distinguishing deep blind holes and stepped counterbores) and preserved measured hole `(x, y)` coordinates.
  - `cad/step_doctor.py`: placed hole caps on actual open entry faces for horizontal through holes and bottom-opening blind holes.
  - `geometry/loader.py`: applied DXF `$INSUNITS` scaling to mm and tessellated `LWPOLYLINE`/`POLYLINE` bulge arcs.
  - `cam/wire_edm.py`: shared arc-length glue-tab intervals between executable NC passes (`M00` tab cutoffs) and 3D simulation.
  - `robotics/waam.py`: added geometric bead-overlap stability check (`lh * tan(eff_ov) <= 0.65 * bw`) and distinct positioner (`A`) vs head (`B`) tilt NC output.
- **Packaging, Metadata & Clean Binaries (`v0.9.6`):**
  - Included `data/tooling/*.yaml` (`iso1832_catalog.yaml`) in `pyproject.toml` package-data; set classifier to `Development Status :: 4 - Beta`; updated `THIRD_PARTY_LICENSES.md` and `README.md` with transparent third-party runtime license disclosures.
  - Rebuilt `opencam_sim.wasm`, PyO3 `opencam_sim`, and `opencam-desktop.exe` (`--verify` exits non-zero on invalid NC) with `--remap-path-prefix` + symbol stripping (`0` developer/local path strings in WASM and EXE).

### Verified (`v0.9.6`)
- `pytest -q --tb=short`: **`856 passed, 1 skipped, 0 failed`**; `cargo test --features wasm --locked` **`20/20 PASS`**, `clippy -D warnings` (native + wasm32 + desktop) **`0` warnings**; `ruff` & `node --check` **`0` errors**; **`133/133` (`100%`) REST ↔ MCP parity (`134` MCP tools)**; `CIMCO Light` **`36/36 PASS`** (`0` collisions); `AFR 988` **`99.19%`** (`0` regressions); `hard988` **`988/988`** + `web1000` **`991/991`** (**`17,811/17,811`** NC programs PASS, `col_files=0`, `gouge_files=0`); `opencam-desktop.exe --smoke-test` **`9/9 PASS`**, **`0`** local path strings in WASM/EXE; Chrome `1440×900` (`--headless=new`, `v0.9.6`, `346` DOM IDs, `0` console errors, `0` horizontal overflow) verified.

## [0.9.5] - 2026-12-31 (Pre-1.0 Release Candidate)

### Added
- **Interactive G-Code ↔ 3D Live Debugger (`opencam/simulation/cimco_light.py`, `viewport3d.js`, `panels.js`):**
  - Added explicit `line_no` and full modal `g_modes` (`G00–G03`/`G81–G85`, `G17–G19`, `G90/G91`, `G93/G94`, `G40–G42.2`, RTCP, tilted plane) per backplot segment with bidirectional line ↔ 3D segment Raycaster picking, automatic line `scrollIntoView`, and 3D surface-normal arrow visualization (#175).
  - Added live manual G-code editing (`POST /api/cimco/live-edit`, MCP `cam_cimco_live_edit`) with debounced auto-recalc of 3D backplot, ISO-6983 audit, cycle-time/cutting-length deltas, and Rust `TriDexelStock` collision checks, rendered via XSS-safe DOM (`textContent`) without losing editor cursor focus (#175).
- **3D Surface Cutter Radius Compensation (`G41.2` / `G42.2` / `CUT3DF` / `LN` / `G40`):**
  - Added 3D surface-normal vector `(I, J, K)` generation on 3D (`mold_3d.py`) and 5-axis (`five_axis_pro.py`) finishing toolpaths (`ToolpathBlock.surface_normal`, `comp_3d_mode`), postprocessing for Fanuc/Haas (`G41.2`/`G42.2 X.. Y.. Z.. I.. J.. K.. D..` + `G40`), Sinumerik (`CUT3DF` + `G41`/`G42` + `A4=.. B4=.. C4=..` + `G40`/`CUT2DF`), and Heidenhain (`LN X.. Y.. Z.. NX.. NY.. NZ.. R0` + `L R0`) (#175).
  - Added geometric `±R_comp` surface-normal offset simulation in `gcode_simulator.py`, `ZERO_SURFACE_NORMAL` / balance checks in `verify_iso6983` & `CIMCO Light`, and REST/MCP `POST /api/cam/surface-comp-3d` ↔ `cam_generate_surface_comp_3d` (#175).
- **4-Axis Wire EDM (`XYUV`) 3D Ruled-Surface Cut & Slug Drop Simulation (`opencam/cam/wire_edm.py`, `viewport3d.js`, `panels.js`):**
  - Added `simulate_wire_edm_3d` computing the exact 4-axis ruled surface between lower (`XY`) and upper (`UV`) wire guides, splitting stock into a cut workpiece solid mesh and a closed 3D slug mesh with exact tetrahedral volume & center of mass, glue-tab retention (`held_by_tabs`) vs free drop (`slug_detached`), taper & `U/V` excursion limit checks, Three.js 3D viewer, and `POST /api/cam/wire-edm-4axis/simulate-3d` ↔ `cam_simulate_wire_edm_3d` (#175).
- **WAAM / DED Analytical Thermal Interpass Control & 5X Support-Free Overhang Tilt (`opencam/robotics/waam.py`, `strategies.py`):**
  - Added layer-by-layer thermal model (`Q = eta*U*I/v`, Stefan-Boltzmann radiation + convection + substrate conduction) with automatic cooling dwell insertion (`G04 P..` / `G4 F..` / `WAIT SEC` / `WaitTime`) when `T_interpass_C > max_interpass_temp_C`.
  - Added overhang detection (`overhang_deg > max_overhang_deg`) with automatic 5X torch/positioner tilt reorientation for support-free deposition, integrated into 6–8X robotics WAAM and 5X CNC WAAM (`POST /api/robotics/waam-thermal` ↔ `cam_robotics_waam_thermal`, #175).

### Fixed
- **5-Axis Flowline Boundary Normals & `G93` Inverse-Time Feed Postprocessing (`five_axis_pro.py`, `fanuc.py`, `haas.py`, `sinumerik.py`, `gcode_simulator.py`):**
  - Replaced one-sided forward differences at parametric `u=1` / `v=1` boundaries with central/clamped finite differences, eliminating degenerate horizontal boundary normals (`B85°` cliff) on 5X flowline finishing.
  - Emitted modal `G93` (with mandatory per-block ISO-6983 `F` word) on inverse-time feed moves, restored `G94` on rapids/tool changes/operation end, and added native `G93` timing in `gcode_simulator.py`.
- **CIMCO ISO Error Filter (`cimco_light.py`):** normalized severity check (`i.severity.lower() == "error"`) so all ISO-6983 errors surface accurately in debugger diagnostics.

### Verified (`v0.9.5`)
- `pytest -q --tb=short`: **`799 passed, 1 skipped, 0 failed`** (`800 passed` with headless Chrome E2E `test_studio_chrome.py`); `cargo test --features wasm --locked` **`17/17 PASS`**, `clippy -D warnings` `0` warnings, `desktop cargo check --locked` OK; `ruff` & `node --check` OK; **`133/133` (`100%`) REST ↔ MCP parity (`134` MCP tools)**; `CIMCO Light` **`36/36 PASS`** (`0` collisions); live industrial CAM oracle verification of `15/15` `v0.9.4–v0.9.5` novelties (splittered 5X impellers, 2–3CH Swiss-Type, custom DH KUKA/ABB + `E1+E2`, `G41.2`/`G42.2`, 4X Wire EDM, 5X WAAM) **`15/15 Calc+Sim OK`**, `0` gouges/collisions; `AFR 988` **`99.19%`** (`0` regressions); `hard988` **`988/988`** + `web1000` **`991/991`** (**`17,811/17,811`** NC programs PASS, `col_files=0`, `gouge_files=0`); Chrome `1440×900` (`--headless=new`, `v0.9.5`, `346` DOM IDs, `0` errors/overflow) verified.

## [0.9.4] - 2026-12-31 (Pre-1.0 Release Candidate)

### Added
- **Aerospace 5-Axis Impellers with Splitter Blades (`opencam/cam/impeller_5axis.py`):**
  - Split full-blade (`main_blades`) and shortened splitter-blade (`splitter_blades`) toolpath planning with automatic sub-channel splitting where splitter blades narrow the passage (`roughing_channels`, `subchannels_split`, `channel_narrowing_ratio`), flank/swarf finishing with lead/tilt angle control (`blade_flank`/`swarf`), hub finishing (`hub_finish`), and root fillet passes (`root_fillet`).
  - Added tapered cutter & holder collision checking via Rust `TriangleBvh`, shroud-clipped `TriDexelStock` verification (`0` collisions), and `auto_tilt_and_rewind_5axis` integration (#172).
- **2–3-Channel Swiss-Type Synchronous Simulation, Sub-Spindle Pick-Off & Guide Bushing Physics (`opencam/cam/swiss_turn.py`):**
  - Added `sub_spindle_pickoff` (`M203`/`COUPON` speed sync, `W/B` approach, collet clamp, part-off) with real 3D IPW transfer from `CH1` to `CH2` via Rust `LatheDexelStock` (`100%` volume preservation & axial coordinate flip).
  - Added physical guide bushing cantilever deflection & clearance audit (`guide_bushing` max `Z_stickout` with automatic zone re-splitting) and multi-channel sync-mark simulator (`WAITM`/`!1L10`/`!2L10`/`M210`) with cyclic deadlock and `CH1/CH2/CH3` timeline collision detection (`POST /api/swiss/simulate`, `cam_swiss_simulate`, #172).
- **Custom 6–8X Non-Orthogonal Robotics & 2-Axis `E1+E2` Tilt-Rotary Positioner (`opencam/robotics/`):**
  - Added `CustomRobotDHConfig` supporting non-orthogonal `alpha_deg`, spherically offset wrists, standard & Craig modified DH conventions, arbitrary 6-DOF `base_frame_pose`/`tool_frame_pose`, and multi-start DLS IK (`< 0.001 mm`).
  - Added coordinated 2-axis `E1+E2` tilt-rotary positioner (`solve_tilt_rotary_positioner_angles`), damped wrist-singularity avoidance (`|J5| < threshold` redistributed smoothly onto `E1/E2` and `J4/J6`), and Rust `TriangleBvh` link/positioner collision checks (`POST /api/robotics/custom-kinematics/solve`, `cam_robotics_custom_kinematics_solve`, #172).
- **Interactive 3D B-Rep Face/Edge/Tangent-Chain/Loop Picking (`opencam/geometry/loader.py`, `viewport3d.js`, `index.html`):**
  - Extended B-Rep topology map (`GET /api/parts/{id}/topology`) with per-face triangle ranges, surface types, normals, areas, edge polylines, endpoint tangents, and full face↔edge adjacency.
  - Added tangent edge chain (`select_tangent_chain`) and closed contour loop (`select_loop`) algorithms (`POST /api/parts/{id}/topology/select-chain`), multi-face `Shift+Click` & edge-chain binding (`face_ids`/`edge_chain_ids`) directly into CAM operations, plus 3D highlight & face/edge mode toggle in RU UI v6.
- **Multi-STEP 3D Fixture Assembly, X/Y/Z Drag Gizmo & Rust `MachineCollisionTree` Guard (`opencam/models/fixture_assembly.py`, `viewport3d.js`, `panels.js`):**
  - Added multi-component 3D fixture assembly with 7 built-in presets (vises, fixed/movable jaws, 3-jaw chuck, strap clamp, jig plate, step block), multi-STEP import, 6-DOF transforms (`pos_mm` + `rot_deg`), geometric snaps (`mate_to_table`, `clamp_to_stock`, `snap_to_part_face`), project persistence, and automatic compilation into a unified Rust `MachineCollisionTree` guard layer.
  - Added 100% RU UI v6 card «3D-Сборка оснастки» with interactive 3D X/Y/Z axis drag gizmo (`setPointerCapture`) and 8 new REST routes mirrored 1:1 to MCP (`129/129` REST ↔ MCP parity, `130` MCP tools).

### Fixed
- **Pre-Release Security, Geometry & Hygiene Cross-Audit (`v0.9.4`):**
  - `impeller_5axis.py`: enforced `allow_inf_nan=False`, hub/shroud inversion guard, splitter angular overlap guard, and conical cutter tip/shroud envelope validation against adjacent blades.
  - `swiss_turn.py`: hardened multi-channel sync deadlock detector against missing/unloaded partner channels (`!3L10` / `WAITM(10,1,3)` on 2CH) and `M200..M299`/`M500..M599` barriers, preserved modal `G01`/`G00` across multi-G and coordinate-only blocks, fixed `Z=0` facing stickout, added input finiteness/line limits, and accelerated timeline collision sweep to `O(N log N)`.
  - `robotics/`: enforced `allow_inf_nan=False`, non-degenerate DH link span, joint/external-axis limit ordering, non-zero tool axis, waypoint bounds, and physical Jacobian `J4 × J6` wrist-singularity detection for custom `theta_offset_deg[4]`.
  - `fixture_assembly.py`, `loader.py`, `service.py` & RU UI: restricted `step_path` strictly to `workspace_dir` (blocking `..` traversal and external temp escapes), enforced component/byte limits and finite 3-element 6-DOF transforms, preserved `keepout_*` boxes during assembly sync, made fixture BVH checks 5-axis tool-vector aware, escaped fixture/WCS labels against XSS in `panels.js`/`viewport3d.js`, and rebuilt stripped `frontend/wasm/opencam_sim.wasm` (`0` embedded local paths) and `opencam-desktop` (`v0.9.4` `.venv` auto-discovery).

### Verified (`v0.9.4`)
- `pytest -q --tb=short`: **`787 passed, 1 skipped, 0 failed`** (`788 passed` with headless Chrome E2E); `cargo test --features wasm` **`17/17 PASS`**, `clippy -D warnings` `0` warnings; `ruff` & `node --check` OK; **`129/129` (`100%`) REST ↔ MCP parity**; `CIMCO Light` **`36/36 PASS`** (`0` collisions); `opencam-desktop.exe --smoke-test` **`9/9 PASS`** (`v0.9.4`); `AFR 988` **`99.19%`** (`0` regressions); `hard988` **`988/988`** + `web1000` **`991/991`** (**`17,811/17,811`** NC programs PASS, `col_files=0`, `gouge_files=0`); Chrome `1440×900` (`--headless=new`, `v0.9.4`, `349` DOM IDs, `0` errors/overflow) verified.

## [0.9.3] - 2026-12-31 (Pre-1.0 Release Candidate)

### Added
- **5-Axis Auto-Tilt (`TriDexelStock`) & `A/B/C` Rewind/Retract (`opencam/cam/five_axis.py`):**
  - Added `check_tool_assembly_against_tridexel`, `insert_5axis_rewind_retract_moves`, and `auto_tilt_and_rewind_5axis` to eliminate holder/shank collisions and automatically retract along the tool axis, wrap/rewind `A/B/C` within machine limits, and return smoothly to the contour (#169).
- **Turning `G71 Type II` / `CYCLE95` Concave Pockets & Boring Bar Clearance (`opencam/cam/turning.py`, `fanuc.py`, `haas.py`, `sinumerik.py`):**
  - Added `analyze_od_profile_monotonicity` and native `G71 Type II` (`X` and `Z` on `N100` for Fanuc/Haas) / Sinumerik `CYCLE95` emission for non-monotonic concave OD pockets while keeping `Type I` backward-compatible (#169).
  - Added `check_boring_bar_clearance` (shank diameter, radial clearance, retract space, `L/D` chatter ratio) integrated into `generate_id_bore_toolpath` (#169).
- **CAD Technological Hole Caps & Manual Toolpath Segment Trimming (`opencam/cad/step_doctor.py`, `opencam/cam/shopfloor_edit.py`, UI v6):**
  - Added OpenCASCADE cylindrical hole detection and thin cap generation (`detect_and_cap_holes_step`, `apply_hole_caps_to_mesh`) plus 3D cap overlay in `viewport3d.js` (#169).
  - Added `ToolpathTrimSpec` and `trim_toolpath_segments` (indices / 3D bounding box) with safe rapid reconnect bridges and RU UI controls inside `#shopfloor3dEditCard` (#169).
  - Added 4 REST endpoints and mirrored MCP tools (`cam_hole_cap`, `cam_5axis_tilt_rewind`, `cam_boring_bar_check`, `cam_trim_toolpath_segments`), preserving **`100%` REST ↔ MCP parity (`119/119`, `120` MCP tools)** (#169).

### Fixed
- **3+2 Indexed Plane Safe Approach (`opencam/cam/auto_process.py`, `opencam/cam/five_axis.py`):**
  - Increased `_compute_tilted_stock_clearance` margin (`max(35.0, max_corner_proj + tool_radius_mm + 24.0)`) and separated `G00 Z_safe` from lateral `G00 X Y` in `generate_3plus2_indexed_toolpath`, eliminating diagonal corner rapids on tilted `G68.2` planes (`M03` clean in live industrial oracle verification).
- **Pre-Release Cross-Audit Hardening (`gcode_simulator.py`, `cimco_light.py`, `shopfloor_edit.py`, `five_axis.py`, `turning.py`, `step_doctor.py`, `service.py`):**
  - Fixed standalone `CIMCO Light` backplot full-stock flute clearing (`flange` `G00 Z44.` deep `T6` finishing) and numbered Heidenhain Klartext parsing (`M91`/`M92` machine retracts, `CYCL DEF 7` datum shift into `PLANE SPATIAL`, `CC`/`C`/`CR` arcs), restoring **`36/36`** collision-free 9-controller inspection with non-empty 3D trajectories across all controllers.
  - Fixed `trim_toolpath_segments` reconnect bridges to rapid above the preserved segment's start `(px, py)` and plunge cleanly before executing linear/arc blocks, added tail-trim safe retract, 3D slab box intersection, and `ConfigDict(allow_inf_nan=False)`.
  - Fixed `insert_5axis_rewind_retract_moves` to restore modal `(x, y, z)` coordinates after `5X REWIND ROTATE`, withdraw along the pure tool-axis vector first, guard `NaN`/`Inf` axes, and forward project `part_mesh` in `run_5axis_tilt_rewind`.
  - Fixed `_filter_no_plunge_profile` local slope clamping on multi-point concave pocket floors (`G71 Type II`), unique `P/Q` labels for multiple `G71` cycles, valid Sinumerik `CYCLE95` contour subroutine labels (`GOTOF` / `M17`), `project_id` STEP resolution (`part_file` / `sess.part_id`) in `apply_hole_caps`, and strict path-traversal / `NaN` validation across all new REST & MCP endpoints.
- **Regression, Rust & Oracle Verification (`v0.9.3`):**
  - `cargo test --features wasm` **`17/17 PASS`**, `clippy -D warnings` `0` warnings; `ruff` & `node --check` OK; `hard988` **`988/988 (100.00%)`** + `web1000` **`991/991 (100.00%)`** (**`17,811/17,811`** NC programs PASS, `col_files=0`, `gouge_files=0`); Chrome `1440×900` (`--headless=new`, `v0.9.3`) verified.

## [0.9.2] - 2026-12-30 (Pre-1.0 Release Candidate)

### Fixed
- **2.5D/3D Gouge Guard & Steep Vertical Drop L-Bridges (`opencam/cam/milling.py`):**
  - `_refine_cl_path_gouge_free` now verifies all horizontal and diagonal moves (`dxy > 0.15 mm`) against the 3D STL mesh and inserts safe L-bridges on steep vertical drops (`|dz| > 0.4 mm`, `|dz|/dxy > 0.8`), eliminating `flange` 3D DropCutter rim gouging (`1.005 mm -> 0.000 mm` at `0.25 mm` dense sampling) (#166).
  - `generate_2d_pocket_toolpath` now validates inter-ring direct `stepover` links and denser rings (`max_step_mm=1.0`, `max_total_points=96`) via a single batched `BatchDropCutter` pass, eliminating `flange` pocket transition gouging (`0.421 mm -> 0.000 mm`) (#166).
- **5-Axis RTCP Clearance & 3+2 / Length-Compensation Safety (`opencam/cam/five_axis.py`, `fanuc.py`, `haas.py`, `brother.py`, `mazak.py`, `syntec.py`):**
  - Guarantees both tool tip and tilted ball-center clear flat top faces (`mesh_z_top + ball_r + 0.35 mm`) on `G43.4` / `G234` simultaneous 5-axis paths when `z_base >= mesh_z_top` (#166).
  - Emits explicit `G49` before `G43.4` when `G43` is active across Fanuc-family posts (`fanuc`, `brother`, `mazak`, `syntec`) and emits machine-Z retract (`G91 G28 Z0.` / `G90`) before milling `G68.2` + `G53.1` plane indexing on Fanuc and Haas (#166).
- **Swiss-Type Live Tooling Feed Mode & 1-Channel ISO Export (`opencam/cam/swiss_turn.py`):**
  - Switches feed mode to `G98` (`G94` on Sinumerik) around live cross-milling/cross-drilling and restores `G99` (`G95`) (#166).
  - Merges adjacent Star/Tsugami sync comments into a single clean ISO-6983 comment (`M210 (!L10 - ...)`) and adds `single_channel_iso_gcode` export (#166).
- **Simulator Z-X-Z Euler Basis & Exact Mesh XY Bounding Box (`opencam/simulation/gcode_simulator.py`, `opencam/geometry/analyzer.py`):**
  - Fixes `G68.2` tilted working plane simulation to use the exact Z-X-Z Euler matrix (`Rz(I)*Rx(J)*Rz(K)`), preserves world WCS continuity across `G69`/`CYCLE800()`/`PLANE RESET`, prevents sticky `G91` on combined `G90 G68.2` blocks, and aligns `CYCLE800` MODE=57 `Z-Y-X` angle order (#166, #168).
  - Uses `loaded.mesh.bounds` for `PartAnalysis.min_x/max_x/min_y/max_y` so inflated OCC `Bnd_Box` extents cannot shift 2.5D contours off-part (fixes `S00031`), with safe B-Rep bbox fallback on `None`/faceless/`NaN`/degenerate meshes (#166, #168).
- **Pre-Release Security, Geometry & Controller Hardening (`shopfloor_edit.py`, `milling.py`, `postprocessors`, `swiss_turn.py`):**
  - Hardens `EntryPointEditSpec`, `KeepOutZoneSpec`, and `IpwTransferSpec` against `NaN`/`Inf` coordinates, zero-volume clamps, path-traversal IDs, and WCS G-code injection; converts `detour_xy` reroutes over `G02`/`G03` arcs to clean linear segments and clears stacked keep-out clamps (#168).
  - Checks 2D segment-AABB intersections in `generate_2d_contour_toolpath` geometric bypass and requires adjacent ring indices before direct pocket `stepover` links so skipped boss rings are never cut across (#168).
  - Replaces the 6-line window check with full `has_active_g43` tracking before `G43.4`/`G234`, honors `retract_mode="G53"` before `G68.2` on Fanuc/Haas, brackets Swiss CH2 `F1500.` sub-spindle approach with `G98`/`G99` (`G94`/`G95`), and syncs `Cargo.lock` workspace versions to `0.9.2` (#168).

### Verified
- **Regression, Backplot & Parity (`v0.9.2`):** `ruff` PASS; targeted & full `pytest` PASS (`tests/test_milestone52_oracle_residuals.py` covering all 5+5 residual oracle cases); `0 / 73,872` dense (`0.25 mm`) OCL gouges; `36/36` 9-controller CIMCO Light backplot PASS (`0` collisions, `0` ISO errors); `115/115` (`100%`) REST<->MCP parity; `hard988` `988/988` + `web1000` `991/991` (`17,811/17,811` NC programs PASS, `col_files=0`, `gouge_files=0`); `AFR 988` `99.19%` mean (`0` regressions).

## [0.9.1] - 2026-12-30 (Pre-1.0 Release Candidate)

### Added
- **Interactive Shop-Floor 3D Editing (`opencam/cam/shopfloor_edit.py`, `frontend/js/viewport3d.js`, `frontend/js/panels.js`):**
  - 3D entry-point drag directly in the Three.js viewport (`helical` / `ramp` / `arc` / `direct`) with live recalculation of toolpath and G-code (#163).
  - 3D clamp / vise keep-out zones (`KeepOutZoneSpec`) with 3D slab-intersection detection and automatic trajectory avoidance (`lift_over` / `detour_xy`, verified `remaining_violations == 0`) (#163).
  - Real 3D IPW transfer between setups (`G54 -> G55` with 180° part flip around `X` or `Y`) powered by native Rust `TriDexelStock` (#163).
  - Full `100%` REST<->MCP parity expanded to **`115/115` routes** (`116` MCP tools) and native RU UI v6 card `#shopfloor3dEditCard` (`336+` DOM contracts) (#163).

### Fixed & Optimized
- **3D B-Rep Gouge-Free 2.5D/3D Milling & Exact XY Bounding Box (`opencam/geometry/analyzer.py`, `opencam/cam/auto_process.py`, `opencam/cam/milling.py`, `opencam/cam/engine.py`):**
  - Exposed exact `min_x`, `max_x`, `min_y`, `max_y` in `PartAnalysis` and replaced diameter-based approximations in 3-axis contour/pocket planning (#164).
  - Added vectorized OpenCAMLib `BatchDropCutter` 3D gouge-guard (`_refine_cl_path_gouge_free`) with cached `STLSurf`, vertical-wall corner bridging, and fast geometric bypass for 2.5D contour, 2.5D pocket clearing, and 3D DropCutter (#164).
  - Extended 3-axis outer contour depth to full accessible wall height (~85% of part height) and eliminated redundant `z_safe` retracts between clear concentric pocket rings via direct `stepover` transitions.
- **3+2 / 5-Axis Safety & ISO-6983 ASCII Swiss-Type G-code (`opencam/cam/five_axis.py`, `opencam/cam/swiss_turn.py`):**
  - Combined `G00 X Y Z` safe positioning immediately after `G68.2` + `G53.1` tilted working plane activation and top-edge clearance guard for simultaneous 5-axis finishing (#164).
  - Transliterated all Swiss-Type multi-channel sync and header comments to strict ISO-6983 ASCII while preserving Russian UI Gantt labels (#164).

### Verified
- **Multi-Tool & Cross-Class 3D Verification:** `73` multi-tool milling/3+2/3D and special-class programs (`TurnMill + C-axis`, `5X Impeller/Port`, `Swiss-Type`, `4X Wire EDM`, `5X Laser/Nesting`, `Gear Skiving`, `Robotics KUKA/ABB/Fanuc`) plus 15-part 1-to-1 cycle-time & 3D STL accuracy comparison.
- **Regression, Binaries & UI QA (`v0.9.1`):** rebuilt `opencam_sim.wasm`, PyO3 `opencam_sim 0.9.1`, and `opencam-desktop.exe v0.9.1` (`--smoke-test 9/9 PASS`); `cargo test 17/17`, `clippy` native+wasm32+desktop `0` warnings; `hard988` `988/988` + `web1000` `991/991` (`17,811/17,811` NC programs PASS, `0` collisions/gouges) and AFR `99.19%` (`0` regressions); Chrome `1440x900` UI v6 QA `0` errors.

## [0.9.0] - 2026-12-30 (Pre-1.0 Release Candidate)

### Added
- **CIMCO Edit / VERICUT Light Mode (`opencam/simulation/cimco_light.py`, `frontend/js/viewport3d.js`, `frontend/js/panels.js`):**
  - Import & 3D-backplot any external `.nc`, `.tap`, `.mpf`, `.h`, `.eia`, `.min` NC file across all 9 CNC controllers (`fanuc`, `haas`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`, `baltsystem`) with ISO-6983 verification and Rust 5X `TriDexelStock` checks (#160).
  - Bidirectional `G-code line <-> 3D toolpath segment` synchronization (including Three.js raycast clicking on 3D toolpath segments), Step Forward/Back navigation, 3D active tool-axis holder indicator, and live telemetry (`X/Y/Z/A/B/C`, `F`, `S`, `T`, Kienzle spindle `kW`, and Fanuc Macro B `#100..` variable snapshot) (#160).
  - **G-code Diff (`POST /api/cimco/diff`, `cam_cimco_diff`):** unified line-by-line diff plus cycle-time delta, cutting/rapid length delta, peak spindle power delta, and 3D spatial trajectory deviation (#160).
- **Parametric ISO-1832 Insert & 3D Holder Catalog (`opencam/data/tooling/iso1832_catalog.yaml`, `opencam/models/iso1832_tooling.py`):**
  - Parametric YAML catalog of 13 ISO-1832 indexable carbide inserts (`CNMG`, `WNMG`, `DCMT`, `VNMG`, `CCMT`, `APMT`, `SPMT`, `MGMN`, `16ER`) and 12 multi-step 3D holders (`BT40`, `HSK-A63`, `VDI40`, `CAPTO C6`) with `sys._MEIPASS` PyInstaller bundling (#161).
  - ISO-1832 designation decoder, automatic insert/holder/regime selection across GOST materials via Kienzle force & deflection physics, exact 3D holder step binding to native Rust `MachineCollisionTree` collision verification, and portable `.tools.json` / `.csv` export/import (#161).
- **10 Built-in End-to-End Tutorial Projects (`opencam/tutorials/catalog.py`) & UI v6 Gallery:**
  - 10 runnable end-to-end projects from STEP/CAD through simulation to verified NC/Robot code: Turning Shaft (`G71/G76`), Mill-Turn C-Axis Fitting (`G112`), 3+2 Indexed Housing (`DMU 50`), 5X Continuous Impeller (`RTCP`), Swiss-Type 3-Channel (`!L`/`WAITM`), 4X Wire EDM (`XYUV`), Robotics KUKA KR 60-3 (`KRL`), CAD→CAM 1-Click + ESKD 2D DXF/SVG, HSM Adaptive + 3D IPW Rest (`D20→D10→D4`), and 2D True-Shape Nesting.
  - Native RU gallery `#tutorialsGalleryCard` in Studio UI v6 alongside `#cimcoLightCard` and `#iso1832ToolingCard`, preserving `100%` REST<->MCP parity (`110/110` routes, `111` MCP tools).

### Verified
- **Standalone Desktop Smoke Test (9/9 PASS):** `opencam-desktop.exe --smoke-test` verifies `/api/health`, OpenCASCADE STEP generation, bundled WASM, 910-machine & robotics & ISO-1832 YAML catalogs, 10 E2E tutorials gallery, `ezdxf` R2010 2D DXF/SVG, and Macro B + Rust `TriDexelStock`.
- **Regression & AFR Gate (`0` regressions):** `hard988` `988/988 (100.00%)` + `web1000` `991/991 (100.00%)` (`17,811/17,811` NC programs PASS, `0` collisions/gouges); B-Rep AFR on 988 STEP preserved at `99.09%–99.60%` (mean `99.19%`).
- **Rust / WASM / PyO3 & Chrome `1440x900` UI v6 QA:** rebuilt `frontend/wasm/opencam_sim.wasm` (`cargo test 17/17`, `clippy` native+wasm32+desktop `0` warnings) and PyO3 wheel (`v0.9.0`); `0` console/page errors, `0` overflow.

## [0.8.17] - 2026-12-30

### Added
- **G-Code-Driven 9-Controller Kinematic Simulator & Fanuc Macro B (`opencam/simulation/gcode_simulator.py`):**
  - Direct NC execution & kinematic frame reconstruction across all 9 CNC controllers (`fanuc`, `haas`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`, `baltsystem`): cutter radius compensation `G41/G42/G40`, 5-axis RTCP/TCPM (`G43.4`, `G234`, `G169`, `TRAORI`/`TRAFOOF`, `M128`/`M129`/`FUNCTION TCPM`), 3+2 tilted working planes (`G68.2`/`G69`, `CYCLE800`, `PLANE SPATIAL`/`PLANE RESET`), canned drilling/tapping cycles (`G81–G85`, `CYCLE81–84`, `CYCL DEF 200/207`), and `M98/M99` subprograms (#155).
  - Full safe recursive-descent **Fanuc Macro B** preprocessor (`#1..#33`, `#100..#199`, `#500..#531`, `SIN/COS/TAN/SQRT/ABS/ROUND/FIX/FUP/LN/EXP`, `IF [cond] GOTO/THEN`, nested `WHILE [cond] DO..END`, parametric `G65 Pxxxx`) (#155).
- **Rust / WASM / PyO3 3-Direction 5X Tri-Dexel IPW (`crates/opencam-sim/src/tri_dexel.rs`):**
  - Multi-interval orthogonal X/Y/Z dexel stock (`TriDexelStock`) eliminating 2.5D Z-heightfield undercut blind spots for 5-axis side slots, T-slots, overhangs, and robotics cells, with `RAPID_IN_STOCK` detection and `±0.005 mm` normal-aligned Gouge/Rest deviation mapping (#155).
- **HSM Adaptive Clearing (Kienzle) & Multistage 3D IPW Rest Machining (`opencam/cam/adaptive_rest.py`):**
  - Constant-engagement trochoidal/adaptive pocket clearing enforcing `max_engagement_deg <= 45–60°` with automatic concave corner-peeling loops and closed-loop coupling to Kienzle cutting physics (`kc1.1/mc`, spindle power, and cantilever tool deflection) (#156).
  - Progressive multi-tool **3D IPW Rest Machining** (`D20 -> D10 -> D4`) backed by live Rust `TriDexelStock` IPW carry-over between tools, eliminating `> 55%` air-cutting over cleared interior zones with ISO-6983 verified G-code (#156).
- **STEP Doctor (OpenCASCADE B-Rep Healing) & ESKD 2D Projections Exporter (`opencam/cad/step_doctor.py`):**
  - Automated B-Rep diagnostics and multi-stage healing (`ShapeFix_Shape`, adaptive `BRepBuilderAPI_Sewing`, `MakeSolid`/`ShapeFix_Solid`, STEP ASCII NaN/EOF recovery, and 2D planar wireframe-to-solid recovery — healing `5/5` recoverable broken/wireframe parts from the 10k STEP benchmark into valid closed 3D solids) (#156).
  - ESKD 1st-angle 3-view orthographic engineering drawings (`HLRBRep_Algo` visible + hidden dashed lines + automatic overall & cylindrical `Ø` dimensions) exported to crisp SVG and layered AutoCAD R2010 DXF (`VISIBLE`, `HIDDEN`, `DIMENSIONS`, `FRAME`) (#156).
- **Studio UI v6 Panels & 100% REST<->MCP Parity (`100/100` routes, `101` MCP tools):**
  - Added 3 native RU Studio UI v6 cards in `#tab-sim` (**G-code Симулятор 9 стоек + Macro B + 5X Tri-Dexel**, **Adaptive Clearing + 3D IPW Доработка D20→D10→D4**, **STEP Doctor & 2D-чертёж DXF/SVG**) preserving all `238+` baseline DOM IDs.

### Security, Packaging & Hardening
- **CAD & Fanuc Macro B Security / DoS Hardening (`opencam/cad/sketch.py`, `opencam/simulation/gcode_simulator.py`):**
  - Enforced AST complexity (`<= 64` nodes), expression length (`<= 512` chars), exponent ceiling (`|exp| <= 32`), negative-base fractional power & modulo-by-zero checks, `round(x, ndigits)` integer coercion, and finite output validation in `eval_param_expr` (zero `eval()`/`exec()`).
  - Replaced per-frame step counting with a unified global execution budget across nested `M98`/`G65` calls in `expand_macro_b`, added indirect variable addressing (`#[expr]`) and canonical Fanuc 2-argument `ATAN[y]/[x]`, chordal `G02/G03` circular/helical interpolation across `G17/G18/G19` (including full `360°` `I/J` circles without `X/Y`), corner miter bisector compensation for `G41/G42`, WCS/comment sanitization in Probing & True-Shape Nesting, and `NaN`/inverted-bounds guards in Rust `TriDexelStock` (#158).
- **Standalone Windows / Linux Bundle Readiness (`desktop/sidecar/build_sidecar.py`, `desktop/src-tauri/src/main.rs`, `.github/workflows/release.yml`):**
  - Bundled `opencam/data/{machines,robots}` YAML catalogs with `sys._MEIPASS` resolvers, `ezdxf` DXF R2010 template data (`--collect-data ezdxf`), `shapely`/`scipy` native binaries, Linux `AppImage`/`.deb` `_internal` library paths, hidden-console sidecar spawning on Windows, WASM rebuild in Windows release workflow, and extended `opencam-desktop --smoke-test` covering WASM, 910-machine & robotics YAML catalogs, `ezdxf` 2D DXF/SVG projections, and Macro B + Rust `TriDexelStock` (#159).

### Verified
- **Regression & AFR Gate (`0` regressions):** `hard988` `988/988 (100.00%)` + `web1000` `991/991 (100.00%)` (`17,811/17,811` NC programs PASS, `0` collisions, `0` gouges `> 0.01 mm`); B-Rep AFR on 988 STEP preserved at `99.09%–99.60%` (mean `99.19%`).
- **Rust / WASM / PyO3 & Chrome `1440x900` UI v6 QA:** rebuilt `frontend/wasm/opencam_sim.wasm` (`cargo test 17/17`, `clippy` native+wasm32 `0` warnings) and PyO3 wheel (`v0.8.17`); `308` DOM IDs, `0` console/page errors, `0` overflow.

## [0.8.16] - 2026-12-30

### Added
- **Cutting Physics Engine (`opencam/cam/cutting_physics.py`) & GOST Material Aliases (`opencam/models/materials.py`):**
  - **Kienzle Cutting Force, Spindle Torque & Power (`compute_kienzle_forces`):** `kc = kc1.1 * hm^(-mc)` with rake-angle & wear corrections, tangential/radial/axial/resultant forces (N), torque (N*m), cutting & spindle power (kW), load %, and MRR across all 10+ GOST grades (`45`, `40Х`, `12Х18Н10Т`, `30ХГСА`, `Д16Т`, `АМг6`, `ВТ6`, `СЧ20`, `БрАЖ9-4`, `ЛС59-1`) (#151).
  - **Cantilever Tool Deflection (`compute_tool_deflection`):** `delta = F_xy * L^3 / (3 * E * I)` for carbide/HSS/cermet/steel tools with core-diameter ratio, bending stress, safety factor, and tolerance verification (#151).
  - **Altintas-Budak Stability Lobe Diagram (`compute_altintas_sld`):** analytical regenerative chatter lobes `a_lim(n)`, unconditional stability floor, chatter margin, and vibration-free `sweet_spot_rpm` recommendation (#151).
  - **Constant-Load Feed Optimization (`optimize_feed_constant_load`):** iMachining/VoluMill-style adaptive per-segment feedrate balancing chip thinning against cutting-force, spindle-power, torque, and tool-deflection ceilings (#151).
- **CNC Touch-Probe Inspection & WCS Auto-Alignment (`opencam/cam/probing.py`):**
  - **5 Industrial Probing Systems:** **Renishaw** (`G65 P9810..P9833`), **Siemens Sinumerik** (`CYCLE977/978/979/998`), **Heidenhain** (`TCH PROBE 400..419`), **Blum** (`G65 P9700..P9725`), and **Balt-System NC-210/310/400** (`G31 + UIO` `G54–G59`) with 8 probing cycles (`z_surface`, `x_edge`, `y_edge`, `boss`, `bore`, `pocket`, `corner_xy`, `angle_align`) and an independent safety verifier (`M05` lock, balanced probe on/off, WCS target update) (#152).
- **2D True-Shape Polygonal Nesting (`opencam/cam/true_shape_nesting.py`):**
  - **NFP / Clipper2 (`pyclipr`) Engine:** true polygonal clearance offsetting, NFP-guided multi-angle rotation interlocking, Bottom-Left compaction, exact zero-overlap audit (`pyclipr` + `shapely`), sheet/bounding KIM %, automatic micro-tab (`tabs`) placement, and ISO-6983 verified batch laser/plasma/milling NC generation (#152).
- **Studio UI v6 Panels & 100% REST<->MCP Parity (`94/94` routes, `95` MCP tools):**
  - Added native RU Studio UI v6 cards in `#tab-sim` for **Cutting Physics (Kienzle + Altintas SLD SVG + iMachining load chart)**, **CNC Probing (`G54–G59` + live NC preview)**, and **2D True-Shape Nesting (interactive SVG sheet with rotated polygons, micro-tabs, KIM % & batch NC)** while preserving all `238+` baseline DOM IDs (`285` active DOM IDs) (#153).
  - Fixed mutual 3D scene cleanup between `grpCadPreview` and `grpRobotics` in `frontend/js/viewport3d.js` when switching directly from CAD preview to Robotics 6-8X cell view.
  - Refreshed `README.md` showcase (`v0.8.16`) with 5 new `1440x900` screenshots in `docs/images/` (Parametric 2D/3D CAD Modeler, Industrial Robotics 6-8X, Swiss-Type 3-Channel Gantt + 5X Impeller, Cutting Physics Kienzle/Altintas SLD, and CNC Probing + 2D True-Shape Nesting) plus an international At-a-Glance benchmark overview.

### Verified
- **Live NC Verification (`20/20` OpenCAM `.nc` programs):** `20/20` parsed, calculated & simulated cleanly (`0` syntax/axis/rapid/holder/machine collisions; cycle time within `0.21%–1.19%` of reference; `20/20` independent ISO-6983 & backplot PASS).
- **Regression & AFR Gate (`0` regressions):** `hard988` `988/988 (100.00%)` + `web1000` `991/991 (100.00%)` (`17,811/17,811` NC programs PASS, `0` collisions, `0` gouges `> 0.01 mm`); B-Rep AFR on 988 STEP preserved at `99.09%–99.60%` (mean `99.19%`).
- **Headless Chrome `1440x900` UI v6 QA:** `294` DOM IDs, `0` console/page errors, `0` horizontal overflow across all 5 new showcase views; rebuilt `frontend/wasm/opencam_sim.wasm` (`cargo test 13/13`, `clippy` native+wasm32 `0` warnings) and PyO3 wheel (`v0.8.16`).

## [0.8.15] - 2026-12-30

### Improved
- **OpenCASCADE B-Rep AFR Accuracy (`>= 99.09%` across all 5/5 feature classes on 988 industrial STEP models):**
  - **Fillets (`99.09%`):** sign-consistent cylindrical arc grouping, separation of `<= 90 deg` corner blends from `> 240 deg` split bores, 4x90 deg semicircular slot blends, extruded surface blends, and hemispherical shaft end blends (#148).
  - **Chamfers (`99.09%`):** flat beveled NURBS/BSpline entry chamfer detection while rejecting full-diagonal structural gussets (`strip_l > 1.05 * max_dim`) (#148).
  - **Pockets (`99.09%`):** topological sealed 6-face internal cavity exclusion (zero tool access), coaxial double-D shaft bore exclusion, and small 6-sided precision recess detection (#148).
  - **Bosses (`99.09%`):** fine-tooth rotational gear bosses, torus-rimmed caps, filleted flat caps, and beveled socket heads (#148).
  - **Holes (`99.60%`):** preserved with zero regressions (#148).
- **Studio UI v6 CAD 3D PBR Rendering (`frontend/js/viewport3d.js`):** switched OpenCASCADE CAD mesh preview to UV-independent satin metallic `MeshStandardMaterial` with crisp B-Rep edges (#149).
- **Full-Platform Battle Stress Suite (`tests/test_milestone45_full_platform_stress.py`):** automated end-to-end stress coverage across Swiss-Type (4 presets x guide bushing on/off), 5-axis Impeller & curved Port (Rust BVH 0 collisions), 4-axis Wire EDM (4 dialects), 5-axis Fiber Laser/Plasma, GOST 13755 Gear Skiving, all 8 industrial robots x 5 processes x 5 postprocessors + E1/E2 axes, all 4 parametric CAD presets -> STEP/IGES/STL -> 1-click CAM -> ISO-6983 verifier, and 100% REST<->MCP parity (`89/89` routes) (#149).

### Verified
- **10,000-STEP x 9-Controller Mega-Benchmark:** `9,987 / 9,987` valid STEP models `100.00% PASS` (`89,883 / 89,883` NC programs verified by independent ISO-6983/RS-274D parser & shopfloor audit, `0` collisions, `0` gouges `> 0.01 mm`).
- **Cycle-Time Parity Benchmark (`146` real industrial STEP parts):** `100.0%` within `<= 0.5%` (median `0.1037%`, mean `0.1021%`, max `0.2568%`).
- **25-Scenario Headless Chrome `1440x900` UI v6 QA:** `25/25 PASS`, `259` DOM IDs, `0` console/page/HTTP errors, `0` overflow, rebuilt `frontend/wasm/opencam_sim.wasm` and PyO3 wheel (`v0.8.15`).

## [0.8.14] - 2026-12-30

### Added
- **Built-in Parametric 2D/3D CAD Modeler on OpenCASCADE (`opencam/cad/`):**
  - **2D Parametric Sketcher & Constraint Solver (`sketch.py`):** safe AST arithmetic expression evaluator (`W/2`, `D - 4`, `sqrt(...)`), 2D primitives (`line`, `arc`, `circle`, `rect` with analytical corner fillet/chamfer, `polygon`, `slot`, `polyline`), geometric/dimensional constraints (`horizontal`, `vertical`, `coincident`, `distance`, `radius`, `equal`, `concentric`, `symmetric`, `angle`), and exact datum-plane (`XY`/`XZ`/`YZ` + offset) compilation into OpenCASCADE `TopoDS_Face` (#146).
  - **3D Feature-Tree Modeler & Exporters (`modeler.py`):** `extrude`, `cut`, `revolve`, `fillet`, `chamfer`, `hole` (blind/through/counterbore), `boolean` (`fuse`/`cut`/`common`), `pattern_linear`, `pattern_circular`, `stock_fixture`, 4 industrial parametric presets, native **STEP / IGES / STL** export, and one-click **CAD -> CAM** bridge (`POST /api/cad/to-cam`) (#146).
  - **Studio UI v6 CAD Modeler & 100% REST<->MCP Parity (`89/89` routes, `90` MCP tools):** interactive parameter grid, 2D SVG sketch preview, 3D feature tree with live suppression/rebuild, 3D PBR + B-Rep edge preview in `viewport3d.js`, STEP/IGES/STL download, and one-click «В CAM» transfer into AFR + toolpath generation while preserving all `238/238` baseline DOM IDs.

### Verified
- `100%` REST<->MCP parity (`89/89` routes), `238/238` Studio UI v6 DOM contracts, `cargo test 13/13` + `clippy` native/wasm32 `0` warnings, rebuilt `frontend/wasm/opencam_sim.wasm`, and headless Chrome `1440x900` visual QA (`v0.8.14`, CAD 3D preview + 2D sketch + one-click CAD->CAM, `0` errors, `0` overflow).

## [0.8.13] - 2026-12-30

### Added
- **Industrial Robotics CAM Core (`opencam/robotics/`):**
  - **Parametric YAML Robot Catalog** (`opencam/data/robots/catalog.yaml`): KUKA KR 60-3, KUKA KR 210 R2700-2, ABB IRB 6700-200/2.60, ABB IRB 2600-20/1.65, Fanuc M-20iD/25, Fanuc R-2000iC/210F, Yaskawa Motoman GP50, and Universal Robots UR10e.
  - **6-8X Analytical DH Kinematics, Singularity Avoidance & Reachability Map (`kinematics.py`):** exact 8-configuration analytical IK (Pieper for spherical-wrist 6R + Hawkins for offset-wrist UR10e, `< 0.01 mm` / `< 0.01 deg`), 7th linear rail (`E1`) and 8th rotary positioner (`E2`), Yoshikawa manipulability, wrist (`J5 ~ 0`), elbow and shoulder singularity/windup detection with automatic 6th-axis redundancy & external-axis avoidance, and 3D Reachability Map (#143).
  - **Robot Arm 3D Collision Checking (`collision.py`):** batched link-capsule checks against workpiece mesh, cell obstacles, and robot self-collisions via native Rust `TriangleBvh` / `MachineCollisionTree` (#143).
- **5 Robotic Process Strategies & 5 Native Controller Postprocessors (`strategies.py`, `postprocessors.py`):**
  - **Strategies:** 6-8X sculpted surface milling (6th-axis spindle redundancy), MIG/TIG/Laser welding (work/travel angles + sinusoidal weave oscillation), WAAM/DED multi-layer slicing (alternating direction, interlayer cooling dwell, volume/mass), force-controlled grinding/polishing, and spray painting (standoff, fan overlap, overshoot) (#144).
  - **Postprocessors + Independent Validator (`verify_robot_program`):** **KUKA KRL** (`.src` + `.dat`), **ABB RAPID** (`.mod` with quaternion norm check), **Fanuc LS** (`.ls`), **Yaskawa INFORM** (`.jbi`), and **URScript** (`.script`) (#144).
- **Studio UI v6 Robotics 3D Cell & 100% REST<->MCP Parity (`85/85` routes, `86` MCP tools):** live Three.js 3D animation of the 6-8X articulated robot arm, E1 linear rail, E2 rotary table, TCP path, and 3D Reachability Map cloud alongside SVG `J1..J6` & singularity-risk charts and multi-file code preview in 100% RU UI v6 while preserving all `238/238` DOM IDs.

### Verified
- Zero regressions across `1,979` industrial STEP benchmarks: `hard988` `988/988` (`100.00%`, `8,892/8,892` NC PASS, `0` collisions, `0` gouges `> 0.01 mm`), `web1000` `991/991` valid (`100.00%`, `8,919/8,919` NC PASS, `0` collisions, `0` gouges `> 0.01 mm`), AFR `98.18%–99.60%` across all 5/5 classes, `100%` REST<->MCP parity (`85/85`), `cargo test 13/13` + `clippy` native/wasm32 `0` warnings, and headless Chrome `1440x900` visual QA (`0` errors, `0` overflow).

## [0.8.12] - 2026-12-29

### Added
- **Swiss-Type Multi-Channel Automatic Lathes (`opencam/cam/swiss_turn.py`):** added full 2- and 3-channel sliding-headstock CAM planning and postprocessing for **Citizen Cincom** (`!L`), **Star Micronics** (`M200`/`!L`), **Tsugami** (`M500`/`!L`), and **Sinumerik 840D sl** (`WAITM`) with guide-bushing automatic long-shaft rechuck zones, gang/live/back stations, spindle-synchronized pickoff & parting, exact multi-channel Gantt timeline & deadlock verification, interactive Studio UI v6 2/3-channel Gantt card, and REST/MCP parity (`GET /api/swiss/presets`, `POST /api/swiss/plan-and-post`, `cam_swiss_presets`, `cam_swiss_plan_and_post`) (#139).
- **5-Axis Complex Surface Strategies (`opencam/cam/impeller_5axis.py`):** added **Impeller / Blisk / Turbine Blade 5-Axis** (hub + main/splitter blade triangulation, channel roughing, constant-scallop spiral blade-flank finishing, hub fillet finishing, smooth lead/tilt collision avoidance via native Rust `TriangleBvh`) and **Curved Internal Port Machining 5-Axis** (cubic Bezier spine with variable inlet/throat/outlet radii, Bishop-frame tubular wall mesh, dual-end spiral machining with verified throat overlap, and Rust `TriangleBvh` shank collision clearance) across Sinumerik/Fanuc/Heidenhain/Haas/Mazak/Okuma with REST/MCP parity (#140).
- **Shop-Floor Specialty Engines (`wire_edm.py`, `laser_plasma_5axis.py`, `gear_skiving.py`):**
  - **4-Axis Wire EDM XYUV:** independent upper/lower contours with automatic twist-free winding/start-vertex alignment, arc-length and vertex-pair sync, taper limit verification, multi-pass rough+skim offsets, slug-retention tabs (`M00`), and 4 postprocessors (**Fanuc Robocut**, **AgieCharmilles**, **Mitsubishi MV**, **Sodick**).
  - **5-Axis Laser / Plasma:** surface-normal-aligned cutting on tubes/domes/cones/freeform meshes with pierce height & dwell (`G04`), standoff offset, corner-angle dynamic power modulation, and assist gas control.
  - **Gear Skiving (GOST 13755-81):** exact external/internal spur & helical involute gear geometry, undercut check, crossed-axis angle `Sigma`, electronic gearbox spindle synchronization (`EGDEF`/`EGON`, `G81.4`, `G114.1`), and helical `C`-phase tracking, plus interactive Studio UI v6 card and `79/79` REST<->MCP parity (`80` MCP tools) (#141).

### Verified
- Zero regressions across industrial benchmarks: `hard988` `988/988` (`100.00%`, `8,892/8,892` NC PASS, `0` collisions, `0` gouges `> 0.01 mm`), `web1000` `991/991` valid (`100.00%`, `8,919/8,919` NC PASS, `0` collisions, `0` gouges `> 0.01 mm`), AFR `98.18%–99.60%` across all 5/5 feature classes, `100%` REST<->MCP route parity (`79/79`), `238/238` Studio UI v6 DOM contracts, and headless Chrome `1440x900` visual QA (`0` console errors, `0` overflow).

## [0.8.11] - 2026-12-29

### Added
- **100% REST-to-MCP Parity (`72/72` API Routes):** expanded `opencam/mcp/server.py` with `REST_TO_MCP_MAP`, `73` registered JSON-RPC MCP tools covering every FastAPI `/api/*` endpoint (B-Rep `from-face`/`from-edge`/`bind-geometry`, full operation CRUD, `verify-iso`, Postprocessor Builder, Machine Builder & STEP assembly import, 910+ Machine Catalog search/activation, tool/holder/machine/template libraries CRUD, multi-channel Gantt/balance, cutting calculator, feed optimization, progressive IPW step mesh, deviation map), expanded MCP resources (`machines`, `materials`, `postprocessors`, `templates`, `tools`, `holders`), and added an automated 100% REST<->MCP route parity test suite (#135, #137).
- **Full 3D Hierarchical Machine Digital Twin & Collision Tree (`MachineCollisionTree`):** implemented SE(3) forward kinematics and fast broad-phase AABB + exact 3D SAT OBB and `TriangleBvh` collision checking in Rust (`crates/opencam-sim/src/machine_tree.rs`), WebAssembly C-ABI (`wasm_machine_tree_*`), PyO3, Python simulation kinematics/engine (`opencam/simulation/kinematics.py`, `engine.py`), and Three.js WebGL (`frontend/js/viewport3d.js`) across bed, enclosure, table, A/B/C cradles, spindle head, turret with neighbor station tools, sub-spindle, tailstock, steady rest, fixture, and workpiece (#136).
- **Modular Parametric Catalog of 910 CNC Digital Twins & STEP Machine Assembly Import UI:** added 9 compact manufacturer YAML matrices (`opencam/data/machines/*.yaml`, 910 unique industrial machines across 106 global and CIS brands including Haas, DMG MORI, Mazak, Okuma, DN Solutions, Fanuc, Brother, Citizen, Star, Hermle, STAN, 16A20, IR500, BaltSystem) with `<1 ms` parametric 3D kinematic tree generation (`opencam/models/machine_catalog.py`), OpenCASCADE STEP machine assembly solid extraction (`import_step_machine_assembly`, `POST /api/machines/builder/import-step`), and native Russian UI v6 controls for catalog search/activation and 3D STEP machine preview (#137).

### Verified
- Zero regressions across industrial benchmarks with `MachineCollisionTree` active: `hard988` `988/988` (`100.00%`, `8,892/8,892` NC PASS, `0` collisions, `0` gouges `> 0.01 mm`), `web1000` `991/991` valid (`100.00%`, `8,919/8,919` NC PASS, `0` collisions, `0` gouges `> 0.01 mm`), and AFR benchmark `98.18%–99.60%` across all 5/5 feature classes.

## [0.8.10] - 2026-12-29

### Added
- **Smart 3+2 Indexed Replanning & Unified Material Removal Metrics:** upgraded `_filter_unsafe_3plus2_operations` (`opencam/service.py`) from binary drop/extend to a 4-strategy collision-free replanner (smaller cutter selection, Clipper2 inward contour inset around overhanging walls, extended flute reach within L/D <= 10, and safe 6..12 deg A/B/C normal tilt with non-gouging floor allowance and `proj.metadata['replan_3plus2']` telemetry), increasing saved 3+2 operations 3.14x (88 -> 276 across 988 complex 3+2 STEP parts) with `0` collisions and `0` gouges `> 0.01 mm`. Exposed unified `volume_removed_pct`, `in_tolerance_pct`, and `max_rest_mm` fields on `SimulationResult` and `SimulateSetupSummary` (#132).
- **3D & 5-Axis Finishing Profile Accuracy (`<= 0.005 mm`):** added surface curvature compensation (`surface_curvature_inv_mm`) and sub-5um steep-wall stepover support in `compute_constant_scallop_stepover`, vectorized `_refine_chain_chord_error` midpoint subdivision in `generate_3d_constant_scallop_toolpath`, `chord_error_mm`/`scallop_height_mm` auto-refinement in 5-axis Swarf and simultaneous RTCP surface finishing, and exact spherical Minkowski opening (`evaluate_3d_surface_rest_metrics` + 2-ring `_ball_env_z`) in `opencam/cam/mold_3d.py` (#133).
- **S-Curve Jerk & Arc Centripetal Look-Ahead Cycle Time:** added `scurve_move_time_s`, `jerk_mm_s3`, `centripetal_accel_mm_s2`, `scurve_jerk_overhead_sec`, and `centripetal_clamped_arcs` to `opencam/simulation/cycle_time.py` while preserving exact trapezoidal backward compatibility.
- **GOST 24705 Thread & ISO-6983 G41/G42 Audit Across All 9 Controllers:** added exact GOST 24705-2004 / ISO 68-1 metric thread geometry (`gost_24705_metric_thread_geometry` in `opencam/cam/turning.py`), `audit_thread_gost24705_gcode`, and strict `COMP_ON_ARC` / `COMP_OFF_ARC` checks in `opencam/postprocessors/iso_verifier.py`.

### Fixed
- **B-Rep AFR Geometric Accuracy:** fixed off-axis Z-cone diameter measurement relative to cone axis location (preventing pointed drill tips from being misclassified as chamfers), guarded `arc_groups` against duplicated faces emitted by `TopExp_Explorer` on multi-shell compounds, filtered linear 2D-extruded `BSplineSurface` walls while extending 3D B-Spline fillet recognition up to `180 mm^2`, tightened external planar chamfer concavity and through-pocket `InnerWire` wall checks, and added small/non-circular extruded boss recognition (`HOLES 99.60%`, `FILLETS 98.68%`, `CHAMFERS 98.48%`, `BOSSES 98.28%`, `POCKETS 98.18%` on 988 STEP benchmark, 0 regressions) (#131).

## [0.8.9] - 2026-12-29

### Changed
- Studio UI v6 renders directional machining marks, helical cutters, stepped collets and replaceable turning inserts. The current frame selects the displayed tool and cutting direction markers.
- The ViewCube, G54 flag and dimensioned tool assembly drawing adapt to both themes. The drawing shows a centerline, section hatching and arrowed dimensions.
- The operation toolbar and property grid use aligned controls. The postprocessor editor folds the program header and footer and highlights NC words, cycles and comments while preserving frame links.
- Expanded browser checks cover both palettes, three viewport sizes, compact and expanded post settings, and round-trip NC text.

## [0.8.8] - 2026-12-29

### Changed
- Studio UI v5 adds persistent light and dark themes, procedural HDR studio reflections, fixture contact shadows and a scale-independent work offset marker.
- The 27 px operation tree exposes actions on hover and keyboard focus. B-Rep selection now opens in the property inspector.
- The setup, tool and postprocessor panels share compact parameter grids. The main program and the profile preview both display the independent ISO-6983 result.

### Fixed
- Frame synchronization recognizes modal axis-only blocks and a repeated rapid position omitted at an operation boundary.
- The milling ViewCube follows the Z-up camera convention. The ground grid stays fixed when the trunnion rotates.
- The frontend package version now follows the application version.

### Tests
- Added a named compatibility list for 238 Studio IDs and an opt-in headless Chrome test covering both themes, panel sizing, live stock, G-code and the setup sheet.

## [0.8.7] - 2026-12-28

### Fixed
- **10,000-STEP x 9-Controller (90,000 NC) Industrial Stress-Test Hardening (100.00% Pass Rate on All Valid Parts):**
  - Added Sinumerik native `CR=<radius>` arc parsing with chord geometry validation in `opencam/postprocessors/iso_verifier.py` (#127).
  - Guarded `load_step()` in `opencam/geometry/loader.py` against degenerate/infinite OpenCASCADE `Bnd_Box` (`±1e100`) by falling back to finite triangulated mesh bounds (#127).
  - Expanded `okuma_mcr_gantry` working envelope (`±15000 x ±15000 x ±6000 mm`) in `opencam/models/machines.py` for heavy structural assemblies (#127).
  - Added Rust `TriangleBvh` cutter-body, flat-bottom face, drill-body, holder/collet/spindle-head, and dynamic trunnion clearance filter (`_filter_unsafe_3plus2_operations`) in `opencam/service.py` with automatic safe flute-length reach extension, eliminating all 918 overhanging 3+2 gouges and 64 holder/fixture/trunnion collisions across the 10,000-STEP mega-corpus (`0` collisions, `0` gouges `> 0.01 mm`, `0` ISO-6983 errors, `0` shopfloor issues).

## [0.8.6] - 2026-12-28

### Added
- **Windows NSIS Installer (`.exe`) & Release SHA-256 Checksums:** completed `desktop/packaging/windows/opencam-installer.nsi` bundling `opencam-desktop.exe` and `opencam-server/` with `.ocproj`/`.step`/`.stp`/`.iges`/`.igs`/`.nc`/`.mpf`/`.eia`/`.min`/`.h` file associations, Start Menu/Desktop shortcuts, and clean uninstaller; wired `OpenCAM-Studio-Setup-win64.exe` (`makensis`) and `SHA256SUMS.txt` into `.github/workflows/release.yml` (#124).
- **Independent ISO-6983 / RS-274D G-Code Parser-Verifier:** added standalone `opencam/postprocessors/iso_verifier.py` (`verify_iso6983`, `ISO_MODAL_GROUPS`) and `POST /api/gcode/verify-iso` verifying modal-group conflicts, arc `I/J/K/R` geometry across `G17/G18/G19`, `G41/G42/G40` & `G43/G49` balance, canned cycles across all 9 dialects, and machine axis limits (#124).
- **Studio Postprocessor Builder & Live G-Code Preview:** added `force_decimal_point`, `tool_change_style` (`auto`/`T_M06`/`M06_T`/`T_4DIGIT`), and `coolant_on_code`/`coolant_off_code` to `PostProcessorConfig`, `POST /api/projects/{id}/gcode/preview` (with ISO-6983 status), `GET /api/postprocessors/definitions/{key}/export?format=yaml|json`, and collapsible 100% RU Postprocessor Builder in Studio UI v4 (#125).
- **3D Stock Allowances, Fixture Stickout, G54 Datum Relocation & Tool CSV/JSON Export:** added per-side allowances (`±X/±Y/±Z`, radial allowance), chuck/vise stickout control, 3D `G54..G59` WCS triad with one-click relocation (`part_top_center`, `part_bottom_center`, `stock_corner`, `picked_face` B-Rep face picking) translating output G-code coordinates, and direct CSV/JSON project tool table export (`GET /api/projects/{id}/tools/export`) in the Tools panel.

## [0.8.5] - 2026-12-28

### Added
- **Heavy Vertical Turn-Mill Machine (`okuma_vtm_2000`):** added built-in `okuma_vtm_2000` (`MachineKind.MILL_TURN`, `OD <= 2200 mm`, `L <= 1400 mm`, Okuma OSP-P postprocessor) to `opencam/models/machines.py`, YAML Machine Builder template `custom_okuma_vtm_2000`, `auto_select_machine()` range (`900 < OD <= 2200 mm`), and Studio UI selector, achieving **100.00% (991/991)** pass rate with **0 collisions**, **0 gouges > 0.01 mm**, **8,919/8,919 NC PASS**, and **0 shopfloor audit issues** across the 1,000-STEP x 9-controller corpus (#121).
- **High-Precision B-Rep AFR (>= 98% across all 5 classes):** added contiguous coaxial span grouping (`>= 200 deg`) for circular holes (99.60%, 0 FN), axial & angularly contiguous fillet arc grouping (`R <= 200 mm`, torus minor radius `<= 120 mm`, 98.18%), adjacent orthogonal-face chamfer verification with mitered entry funnels & pointed cone tip filtering (98.08%), and invariant `InnerWire` adjacent-wall direction detection for through pockets/windows plus `BRepAdaptor_Curve2d` curved boss normals (98.08% / 98.08%) (#122).

### Fixed
- **Studio QA Polish:** reset compact turn-mill machine selection (`haas_sl30`) when switching back from heavy machines (`okuma_vtm_2000` / gantry) to compact lathe presets, auto-sync `#postSelect` with the auto-selected machine's default postprocessor on STEP upload, localize edge-created operation names (`Contour`/`Drill`/`Engrave` and curve types) and Russian collision pluralization in the status bar, and include the chuck assembly in turning camera auto-framing (`_recomputeSceneBounds`).

## [0.8.4] - 2026-12-28

### Added
- **Interactive B-Rep Face & Edge Picking Workflow:** enriched OpenCASCADE `BRepFaceInfo` (`x/y/z` bounds, `depth_mm`, `tilt_angle_deg`, `normal_class`, `axis_dir`, outer `boundary_xy`) and `BRepEdgeInfo`, added `OperationKind.MILL_CHAMFER` (3D edge chamfer/deburr), and exposed `POST /api/projects/{project_id}/setups/{setup_id}/operations/{op_id}/bind-geometry` to create or restrict operations (facing, pocket, contour, drill, chamfer, 3+2 tilted plane) directly from picked 3D geometry with instant toolpath and G-code recalculation.
- **Live Frame-by-Frame 3D Material Removal (WebGL + Rust/WASM):** exported `WasmVoxelHandle` (`VoxelIpwStock`) and `wasm_mill_removed_percent` from `crates/opencam-sim`, rebuilt `frontend/wasm/opencam_sim.wasm`, enabled lag-free progressive IPW stock removal during Play and slider scrubbing across rotational lathe, 3-axis mill heightfield, and 3+2 / 5-axis volumetric SDF setups (preserving `±0.01 mm` deviation maps and collision markers), and extended `/simulation/{setup_id}/step/{frame_idx}` for volumetric setups.
- **Studio Process Management & Rest Machining:** added REST APIs and compact UI v4 tree/editor controls for adding, cloning, suppressing/enabling, deleting, and drag-and-drop reordering operations, plus automatic `Rest Machining` referencing the previous cutter diameter (`source_op_id` / `prev_tool_diameter`) while preserving all 126+ DOM ID contracts.

## [0.8.3] - 2026-12-28

### Changed
- Studio UI v4 uses a compact operation tree with contextual actions, a two-column property grid, viewport layer controls and a single simulation strip with live machine coordinates.
- The 3D view separates satin steel parts from graphite fixtures with studio reflections, crisp boundary edges and a fading, antialiased grid.
- Wide screens show the GOST setup sheet in two columns. Print output keeps the original section order.

## [0.8.2] - 2026-12-28

### Changed
- **Studio UI v3 Native CAD Redesign:** refined rounded CAD geometry (`5–6px` ribbon buttons, segmented mode tabs, dropdown menus, operation cards, and Property Grid; `8px` floating 3D viewport widgets and inspector cards), custom vector-styled `select`, `checkbox`, and `range` controls (zero raw browser chrome, zero external URLs), subtle multi-layer elevation shadows, responsive container-query simulation player (`Play/Pause`, `Step +1`, `Reset`, collision track, and 8-cell CNC DRO), and full Russian UI/postprocessor/setup-sheet localization.
- **Built-in 3D & 5-Axis Studio Reference Presets:** exposed `sculpted_mold` (3D surface finishing), `multi_face_prism` (`3+2` / 5-axis AC trunnion), and `impeller_cone` (5-axis RTCP) directly in `OpenCAMService.generate_reference_part` and the Studio ribbon preset selector.
- **README Visual Showcase:** added 4 clean `1440×900` Studio showcase screenshots (`docs/images/studio_*.png`) generated strictly from built-in parametric reference parts.

## [0.8.1] - 2026-12-28

### Fixed
- **5-Axis & 3+2 Safety on Wild B-Rep Parts:** skipped synthetic 30-deg 3+2 pockets on parts with steep/underside planes (`tilt > 75 deg` / `nz < 0.05`) or horizontal-only holes (`az < 0.05`), eliminating false gouges across prismatic STEP assemblies (#112).
- **3+2 Approach & Bore Clearance Guard:** added OpenCASCADE `IntCurvesFace_ShapeIntersector` + `BRepClass3d_SolidClassifier` checks in `OpenCAMService.plan_operations` to skip side/angled holes blocked by a flange/wall, obstructed by an internal rod/core, or centered in solid material; preserved exact shallow hole depths down to `1.0 mm` (#114).

### Changed
- **B-Rep AFR Calibration (All 5 Classes `>= 95%` on 988 Open Industrial STEP Parts):** added non-axial conical chamfer detection (`0.1..2.5 mm`, `15..75 deg`), recognized planar pocket floors with `2+` concave edges and adjacent torus fillets, and raised heuristic B-spline fillet area threshold from `0.2` to `2.0 mm^2` (#113).
  - Feature agreement across `988` common industrial STEP parts: `HOLES 98.08%`, `BOSSES 96.86%`, `CHAMFERS 96.15%`, `POCKETS 95.65%`, `FILLETS 95.45%`.
- **1 000-STEP × 9-Controller Blind Verification (`9 000` NC scale):** `991/1 000` imported & generated (`9` skipped: `1` empty STEP, `1` upstream corrupt STEP, `7` empty triangulations), `8 919/8 919` NC programs passed all 9 controllers (`0` verifier/shop-floor errors), `990/991` (`99.90%`) collision-free and gouge-free `<= 0.01 mm` (sole remaining outlier: `1.52 m` 500 L water tank exceeding machine envelope).

## [0.8.0] - 2026-12-28

### Added
- **Engineering Studio UI & 3D PBR Redesign:** 4 structured workflow modes (Модель / Технология / Моделирование / Постпроцессор), Russian localization by default (RU/EN toggle), 24px/16px monochrome CAD SVG icons, 3-point studio lighting with brushed-metal PBR shaders, crisp B-Rep edges, translucent IPW stock, ViewCube, Property Grid with instant recalculation, WCS `G54–G59` selector, and color-coded toolpath legend.
- **9 Clean-Room CNC Postprocessors:** added Russian **Balt-System NC-210 / NC-310** (including 3+2 tilted planes `G68.2` / `G53.1` / `G69` and compact `G83` R-plane) alongside HAAS, Fanuc, Sinumerik 840D sl, Heidenhain TNC 640, Mazak SmoothX/Integrex, Okuma OSP-P300, Brother Speedio, and Syntec.
- **Machine Builder & 12 Digital Twin CNC Machines:** YAML + STEP machine definitions with Rust `TriangleBvh` collision checks (16А20Ф3 / Balt-System, Haas ST-20/SL-30/VF-2/UMC-750, DMG CTX/DMC/DMU 50, Swiss 2-channel `WAITM`, Okuma MU-5000V, Mazak INTEGREX i-200).
- **Expanded CAM Kernels:** deep 3D mold finishing (`Rest Machining`, `Steep & Shallow`, spiral morph, `L/D > 5` holder guard), `2/4-axis Wire EDM`, helical `Thread Milling`, `3D Deburr/Chamfer`, continuous 5-axis `Flowline/Swarf Pro` with `G93` inverse-time feed, interactive Lead-In/Lead-Out and B-Rep edge selection, TSP drilling & HSM corner optimization.
- **3D IPW Deviation Map & GOST Setup Sheets:** interactive Gouge/In-Tolerance/Rest deviation colormap (`±0.01 mm` tolerance selector), GOST cutting-regime auto-derating with spindle power/torque limits, exact kinematic cycle-time calculation, and Russian GOST ESKD/ESTD setup sheets.
- **B-Rep AFR & Large-Scale STEP Verification:** dihedral B-Rep topology for pockets, prismatic bosses, fillets, chamfers, and holes; verified across 246/246 open STEP parts × 9 controllers (`2 214/2 214` NC programs, `0` collisions, `0` gouges `> 0.01 mm`).

## [0.8.0-beta.0] - 2026-12-25
- Early multi-process CAM beta: 5-axis preview, dual-turret multi-channel groundwork, and Rust `opencam-sim` BVH/IPW integration.

## [0.7.0-beta.0] - 2026-12-25
- Turning/milling verification gate, NC backplotter, and standalone desktop packaging prototype.

## [0.6.0-beta.0] - 2026-12-25
- C-axis mill-turn polar interpolation, 2.5D/3D milling toolpaths, and WebGL Three.js Studio.

## [0.5.0] - 2026-12-25
- Core OpenCASCADE STEP AFR, turning/drilling engine, and initial postprocessors.

## [0.2.0] - 2026-12-24
- Initial OpenCAM prototype and project scaffolding.
