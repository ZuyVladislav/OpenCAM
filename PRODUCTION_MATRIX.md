# OpenCAM v1.0.0 — Production vs Experimental Capability Matrix

OpenCAM explicitly separates **Production 1.0** capabilities (verified by the 20-part Industrial Safety Gate, zero-collision Rust Dexel/BVH checks, and balanced G-code modal verification) from **Experimental / Preview** modules (clearly badged `[EXP]` in Studio UI).

> **Shop-Floor Safety Rule:** Regardless of CAM software vendor, always run generated NC programs through a controller-certified simulator (SinuTrain, Fanuc NCGuide, HAAS NGC, CIMCO) and a single-block dry run before cutting metal on a new machine setup.

## Production 1.0 (Safety-Gate Verified)

| Subsystem | Scope & Verified Capabilities | Verification Evidence |
|---|---|---|
| **Turning** | Facing, OD Roughing (`G71` & explicit), OD Finishing (`G01`/`G02`/`G03`, TNRC `G41`/`G42`/`G40`, `no_plunge` guard), ID Boring, Multi-Plunge Grooving, Parting Cutoff, Threading (`G32` & `G76` with synchronized 45° pull-out) | 20-Part Safety Gate (`SG01`–`SG06`), 0 collisions, balanced TNRC & safe retracts (`G53`/`G28`/`SUPA`) |
| **Drilling & Rigid Tapping** | Deep peck drilling (`G81`/`G83`/`CYCLE83`) and rigid tapping (`G84`/`G74`/`CYCLE84`) with `M29` synchronization | Safety Gate (`SG10`–`SG13`), 0 collisions |
| **Mill-Turn (C-Axis)** | Polar interpolation (`G112`/`G113`, `G12.1`/`G13.1`, `TRANSMIT`/`TRAFOOF`) hex/flat milling, radial C-index cross-drilling with brake clamp (`M14/M15`, `M68/M69`, `SPOS`), Latin/Cyrillic face engraving | Safety Gate (`SG07`–`SG10`), coordinate-verified against reference mill-turn NC programs |
| **2.5D/3D Milling + HSM** | 2.5D Contour & Pocket (Clipper2), Constant-Engagement HSM Adaptive Clearing (`MILL_HSM_ADAPTIVE`) with helical ramp entry & corner rounding, Geometric Rest Machining (`MILL_REST_MACHINING`) via Minkowski opening, 3D DropCutter/Waterline (OpenCAMLib), XY `G02`/`G03` arc fitting (`R` & `I/J`), controller smoothing (`G187`, `G05.1 Q1/Q0`, `CYCLE832`) | Safety Gate (`SG14`–`SG17`), 0 collisions on Rust `MillDexelStock` + `TriangleBvh` |
| **3+2 Indexed Positioning** | Tilted working plane setup (`G68.2`/`G53.1`/`G69` & `CYCLE800`), B-Rep face-driven plane selection, Volumetric 3D SDF/Voxel IPW & BVH holder/head collision checks | Safety Gate (`SG18`–`SG20`), Rust `VoxelIpwStock` + `TriangleBvh` |
| **Postprocessors & Config SDK** | Clean-room **HAAS**, **Fanuc**, **Sinumerik 840D sl** with `PostProcessorConfig` presets (`R` vs `I/J`, `G28`/`G53`/`SUPA`, `N`-numbering, custom headers/footers) and static/modal G-code verifier | Verified across all 20 Safety Gate parts & 49 automated tests |
| **Technology Database** | 10 GOST/ISO materials (`Steel 45`, `40X`, `12X18H10T`, `D16T`, `LS59-1`, `BrAJ9-4`, `SCh20`, `VT6`, etc.), Kienzle $k_{c1.1}/m_c$ cutting force/power/torque calculation with spindle overload alerts, persistent disk-backed user libraries (tools, holders, machines, materials) | `tests/test_tech_database_and_libraries.py` |
| **Modular 3D Studio & Standalone Binary** | Modular ES Studio (`frontend/js/`), B-Rep face & edge picking, Setup/Stock/WCS (`G54`–`G59`), Gouge/Rest Deviation Colormap, bidirectional `G-code line <-> 3D tool + WASM stock` sync player, standalone Windows bundle (`opencam-desktop.exe` + `opencam-server.exe` sidecar, zero manual Python) | `tests/test_modular_studio_and_gcode_sync.py` + `opencam-desktop --smoke-test` |

## Experimental / Preview (`[EXP]` in UI)

| Subsystem | Current Status | What Remains for Full Production |
|---|---|---|
| **Simultaneous 5-Axis RTCP / Swarf** | Kinematics (`AC_TABLE`, `BC_TABLE`, `B_HEAD_TURNMILL`), `TRAORI`/`G43.4`/`G234` postprocessing, volumetric 3D SDF IPW with true undercuts & BVH holder checking | Automatic 3D collision-avoidance tool-axis tilting around arbitrary complex STEP walls/fixtures |
| **Multi-Channel (2-Turret + Sub-Spindle)** | Balanced pinch turning (`WAITM`/`M200+N`), synchronous sub-spindle handoff (`COUPON`/`G114.1`/`M199`), per-channel G-code splitting (`CH1`/`CH2`) | Time-synchronized Gantt cycle scheduler with dynamic dual-turret-to-turret interference simulation |
