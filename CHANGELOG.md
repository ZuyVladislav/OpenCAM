# Changelog

All notable changes to **OpenCAM Studio** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While OpenCAM is in active pre-1.0 engineering development and shop-floor validation, releases follow the `0.x.y` series.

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
