"""Milestone 53: Pre-release security, geometry & CNC controller cross-audit regression tests for v0.9.2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from pydantic import ValidationError

from opencam.api.server import create_app
from opencam.cam.five_axis import generate_5axis_surface_toolpath
from opencam.cam.milling import generate_2d_contour_toolpath, generate_2d_pocket_toolpath
from opencam.cam.shopfloor_edit import (
    EntryPointEditSpec,
    IpwTransferSpec,
    KeepOutZoneSpec,
    apply_keep_out_zones_to_toolpath,
)
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_part
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    SetupSpec,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors import PostProcessorConfig, get_postprocessor
from opencam.postprocessors.verifier import verify_gcode
from opencam.service import OpenCAMService
from opencam.simulation.cimco_light import CimcoInspectSpec, inspect_external_nc
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic


def test_shopfloor_rejects_nan_inf_zero_clamps_and_gcode_injection(tmp_path: Path) -> None:
    # 1. NaN / Inf coordinates rejected at schema boundary
    for bad_val in (float("nan"), float("inf"), float("-inf"), 5e6):
        with pytest.raises(ValidationError):
            EntryPointEditSpec(entry_x=bad_val, entry_y=0.0)
        with pytest.raises(ValidationError):
            KeepOutZoneSpec(bmin=(0.0, 0.0, 0.0), bmax=(10.0, 10.0, bad_val))

    # 2. Zero-thickness keep-out clamps, path-traversal IDs, and control-char names rejected
    with pytest.raises(ValidationError):
        KeepOutZoneSpec(bmin=(10.0, 10.0, 0.0), bmax=(10.0, 25.0, 15.0))
    with pytest.raises(ValidationError):
        KeepOutZoneSpec(id="../escape", bmin=(0.0, 0.0, 0.0), bmax=(10.0, 10.0, 10.0))
    with pytest.raises(ValidationError):
        KeepOutZoneSpec(name="clamp)\nG00 Z-500.", bmin=(0.0, 0.0, 0.0), bmax=(10.0, 10.0, 10.0))

    # Inverted bmin > bmax is normalized cleanly on the model itself
    norm_zone = KeepOutZoneSpec(bmin=(30.0, 15.0, 20.0), bmax=(5.0, -5.0, -2.0))
    assert norm_zone.bmin == (5.0, -5.0, -2.0)
    assert norm_zone.bmax == (30.0, 15.0, 20.0)

    # 3. WCS G-code injection and identical source/target setups rejected
    for bad_wcs in ("G55\nM00\nG00 Z-500.", "G55; M30", "../G55", "M06 T01"):
        with pytest.raises(ValidationError):
            IpwTransferSpec(source_wcs="G54", target_wcs=bad_wcs)
    with pytest.raises(ValidationError):
        IpwTransferSpec(source_setup_id="setup_1", target_setup_id="setup_1")

    # 4. REST + MCP endpoints enforce 422 / error on invalid inputs & normalize fixture_boxes
    app = create_app(workspace_dir=tmp_path / "ws_sec")
    client = TestClient(app)
    pid_part = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()["part_id"]
    plan_json = client.post(
        "/api/projects/plan",
        json={"part_id": pid_part, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    ).json()
    pid = plan_json["project_id"]
    sid = plan_json["project"]["setups"][0]["id"]

    r_inj = client.post(
        f"/api/projects/{pid}/ipw-transfer",
        json={"source_setup_id": sid, "target_setup_id": "setup_2", "target_wcs": "G55\nG00 Z-500."},
    )
    assert r_inj.status_code == 422

    r_zero = client.post(
        f"/api/projects/{pid}/setups/{sid}/keep-out-zones",
        json={"id": "zero_z", "bmin": [0, 0, 5], "bmax": [10, 10, 5]},
    )
    assert r_zero.status_code == 422

    r_inv = client.post(
        f"/api/projects/{pid}/setups/{sid}/keep-out-zones",
        json={"id": "inv_box", "bmin": [20, 20, 15], "bmax": [5, 5, 0]},
    )
    assert r_inv.status_code == 200
    assert r_inv.json()["zone"]["bmin"] == [5.0, 5.0, 0.0]
    assert r_inv.json()["zone"]["bmax"] == [20.0, 20.0, 15.0]

    # MCP cam_set_entry_point validates required numbers & supports safe_z
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_mcp_sec")
    gen = svc.generate_reference_part("pocket_plate")
    mp = svc.plan_operations(gen.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    proj = svc.get_project(mp.project_id)
    mcp = OpenCAMMCPServer(svc)
    ok_ep = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cam_set_entry_point",
                "arguments": {
                    "project_id": mp.project_id,
                    "setup_id": proj.setups[0].id,
                    "op_id": proj.setups[0].operations[0].id,
                    "entry_x": 54.0,
                    "entry_y": -46.0,
                    "entry_z": 22.5,
                    "safe_z": 42.0,
                },
            },
        }
    )
    assert ok_ep is not None and not ok_ep["result"].get("isError", False)
    assert "Z42." in ok_ep["result"]["structuredContent"]["gcode"]


def test_keep_out_detour_xy_on_arcs_and_stacked_clamps() -> None:
    # Arc whose curved bulge / path crosses a clamp in detour_xy mode must not leave broken G02 I/J
    stp = SetupToolpath(
        setup_id="setup_1",
        setup_name="G54",
        program_number=1053,
        operations=[
            OperationToolpath(
                operation_id="op_arc",
                operation_name="ArcPass",
                operation_kind="mill_2d_contour",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
                    ToolpathBlock(motion=MotionType.RAPID, x=-20.0, y=0.0, z=30.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=-20.0, y=0.0, z=2.0, feed=300.0, live_tool=True),
                    ToolpathBlock(
                        motion=MotionType.ARC_CW,
                        x=20.0,
                        y=0.0,
                        z=2.0,
                        i=20.0,
                        j=0.0,
                        feed=400.0,
                        live_tool=True,
                    ),
                ],
            )
        ],
    )
    clamp_arc = KeepOutZoneSpec(
        id="clamp_arc",
        name="Прижим дуги",
        bmin=(-5.0, 12.0, 0.0),
        bmax=(5.0, 24.0, 15.0),
        clearance_mm=2.0,
        avoid_mode="detour_xy",
    )
    rep = apply_keep_out_zones_to_toolpath(stp, [clamp_arc], tool_radii_by_number={1: 4.0}, safe_z=35.0)
    assert rep.detected_intersections >= 1
    assert rep.remaining_violations == 0
    assert all(b.motion not in {MotionType.ARC_CW, MotionType.ARC_CCW} for b in stp.operations[0].blocks)

    mach = get_machine_profile("haas_vf2_mill")
    gc = get_postprocessor("fanuc").post_process(stp, mach)
    ver = verify_gcode(gc, dialect="fanuc")
    assert ver.valid, ver.issues

    # Stacked clamps: pushing endpoint above lower clamp must also clear upper overhanging clamp
    stp_stack = SetupToolpath(
        setup_id="setup_1",
        setup_name="G54",
        program_number=1054,
        operations=[
            OperationToolpath(
                operation_id="op_stack",
                operation_name="StackPass",
                operation_kind="mill_2d_pocket",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-30.0, y=0.0, z=45.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=-30.0, y=0.0, z=4.0, feed=300.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=4.0, feed=400.0, live_tool=True),
                ],
            )
        ],
    )
    zones_stack = [
        KeepOutZoneSpec(id="lower", bmin=(-8.0, -8.0, 0.0), bmax=(8.0, 8.0, 10.0), clearance_mm=1.0),
        KeepOutZoneSpec(id="upper", bmin=(-8.0, -8.0, 11.0), bmax=(8.0, 8.0, 24.0), clearance_mm=1.0),
    ]
    rep_stack = apply_keep_out_zones_to_toolpath(stp_stack, zones_stack, tool_radii_by_number={1: 3.0}, safe_z=45.0)
    assert rep_stack.remaining_violations == 0


def test_2d_contour_edge_crossing_and_pocket_skipped_boss_ring_gouge_guard() -> None:
    # Solid boss block [-12..12, -12..12, 0..10]
    boss_mesh = trimesh.creation.box(extents=(24.0, 24.0, 10.0))
    boss_mesh.apply_translation((0.0, 0.0, 5.0))

    setup = SetupSpec(
        id="s1",
        name="G54",
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0),
        stock=StockSpec(width=100.0, depth=100.0, height=12.0, material="aluminum_d16t"),
    )
    tool = ToolSpec(
        id="T01",
        number=1,
        offset=1,
        name="D8 Flat",
        category=ToolCategory.ENDMILL,
        diameter=8.0,
        flute_length=24.0,
        overall_length=60.0,
    )

    # 1. Contour whose vertices (-45, 0) and (45, 0) are far outside mesh XY bounds,
    #    but whose segment cuts straight across the boss at Y=0, Z=3.0 (below boss top Z=10.0).
    op_contour = OperationSpec(
        id="op_c",
        name="CrossContour",
        kind=OperationKind.MILL_2D_CONTOUR,
        tool_id="T01",
        params={
            "contour": [(-45.0, 0.0), (45.0, 0.0)],
            "side": "center",
            "z_top": 10.0,
            "z_bottom": 3.0,
            "z_step": 7.0,
            "z_safe": 22.0,
        },
    )
    tp_c = generate_2d_contour_toolpath(op_contour, setup, tool, mesh=boss_mesh)
    # Every cutting sample inside X in [-12, 12] must be lifted above boss top Z=10.0
    cx = cy = cz = 0.0
    for b in tp_c.blocks:
        if b.motion not in {MotionType.RAPID, MotionType.LINEAR}:
            continue
        nx = float(b.x) if b.x is not None else cx
        ny = float(b.y) if b.y is not None else cy
        nz = float(b.z) if b.z is not None else cz
        if b.motion == MotionType.LINEAR and abs(nx) < 11.5 and abs(ny) < 11.5:
            assert nz >= 10.0, f"Contour gouged boss at ({nx}, {ny}, {nz})"
        cx, cy, cz = nx, ny, nz

    # 2. Pocket with an annular wall/island blocking an intermediate concentric ring:
    #    inner cavity is open (R < 10), annular wall at 11 <= max(|x|,|y|) <= 16 rises to Z=10,
    #    outer moat 17 < max(|x|,|y|) < 34 is open at Z=0. Direct stepover must NEVER cut across the wall!
    outer_wall = trimesh.creation.box(extents=(32.0, 32.0, 10.0))
    outer_wall.apply_translation((0.0, 0.0, 5.0))
    # Build 4 bars forming a raised square ring [11..16] around an open center [-11..11]
    bars = []
    for bx, by, sx, sy in (
        (0.0, 13.5, 32.0, 5.0),
        (0.0, -13.5, 32.0, 5.0),
        (13.5, 0.0, 5.0, 22.0),
        (-13.5, 0.0, 5.0, 22.0),
    ):
        bm = trimesh.creation.box(extents=(sx, sy, 10.0))
        bm.apply_translation((bx, by, 5.0))
        bars.append(bm)
    ring_wall_mesh = trimesh.util.concatenate(bars)

    op_pocket = OperationSpec(
        id="op_p",
        name="RingWallPocket",
        kind=OperationKind.MILL_2D_POCKET,
        tool_id="T01",
        params={
            "boundary": [(-34.0, -34.0), (34.0, -34.0), (34.0, 34.0), (-34.0, 34.0)],
            "stepover": 5.0,
            "z_top": 10.0,
            "z_bottom": 4.0,
            "z_step": 6.0,
            "z_safe": 22.0,
        },
    )
    tp_p = generate_2d_pocket_toolpath(op_pocket, setup, tool, mesh=ring_wall_mesh)
    from opencamlib import ocl

    surf = ocl.STLSurf()
    rv = ring_wall_mesh.vertices
    for f in ring_wall_mesh.faces:
        surf.addTriangle(
            ocl.Triangle(
                ocl.Point(float(rv[f[0]][0]), float(rv[f[0]][1]), float(rv[f[0]][2])),
                ocl.Point(float(rv[f[1]][0]), float(rv[f[1]][1]), float(rv[f[1]][2])),
                ocl.Point(float(rv[f[2]][0]), float(rv[f[2]][1]), float(rv[f[2]][2])),
            )
        )
    cutter = ocl.CylCutter(float(tool.diameter), float(tool.overall_length))
    bdc = ocl.BatchDropCutter()
    bdc.setSTL(surf)
    bdc.setCutter(cutter)
    zs: list[float] = []
    px = py = pz = 0.0
    has_p = False
    for b in tp_p.blocks:
        if b.motion not in {MotionType.LINEAR, MotionType.RAPID}:
            continue
        nx = float(b.x) if b.x is not None else px
        ny = float(b.y) if b.y is not None else py
        nz = float(b.z) if b.z is not None else pz
        if has_p and b.motion == MotionType.LINEAR:
            dist = math.sqrt((nx - px) ** 2 + (ny - py) ** 2 + (nz - pz) ** 2)
            n_s = max(2, min(24, int(math.ceil(dist / 0.5)) + 1))
            for k in range(n_s):
                t = k / (n_s - 1)
                bdc.appendPoint(ocl.CLPoint(px + t * (nx - px), py + t * (ny - py), 0.0))
                zs.append(pz + t * (nz - pz))
        px, py, pz = nx, ny, nz
        has_p = True
    bdc.run()
    cl_pts = bdc.getCLPoints()
    mg = max((float(cl_pts[k].z) - zs[k] for k in range(len(zs))), default=0.0)
    assert mg <= 0.01, f"Pocket direct stepover gouged skipped ring wall: {mg:.4f} mm"


def test_gcode_simulator_g68_2_g90_same_line_g69_continuity_and_cycle800_zyx() -> None:
    # 1. 'G91 G28 Z0.' followed by combined 'G90 G68.2 ...' must NOT leave G91 sticky,
    #    and G69 cancel must preserve world (X, Y) continuity on subsequent modal Z retract.
    nc_fanuc = """
%
O5301
G17 G21 G40 G49 G80 G90 G54
T01 M06
S4000 M03
G91 G28 Z0.
G90 G68.2 X50.0 Y10.0 Z20.0 I90.0 J90.0 K0.0
G53.1
G00 X0.0 Y0.0 Z15.0
G01 X0.0 Y0.0 Z5.0 F300.0
G69
G00 Z80.0
M30
%
"""
    sim = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_fanuc, dialect="fanuc", run_tri_dexel=False))
    assert sim.valid, sim.issues
    # Frame 0 is the explicit G91 G28 Z0. home retract (P1-06); frames 1..3 are the tilted-plane & G69 moves
    assert len(sim.frames) == 4
    # At I=90, J=90, K=0: uz = (sin90*sin90, -cos90*sin90, cos90) = (1, 0, 0)
    # Local (0, 0, 15) -> World (50 + 15, 10, 20) = (65, 10, 20)
    # Local (0, 0, 5)  -> World (50 + 5,  10, 20) = (55, 10, 20) (proves G90 was honored, NOT G91 15+5=20!)
    assert abs(sim.frames[1].x - 65.0) < 1e-3
    assert abs(sim.frames[2].x - 55.0) < 1e-3
    # After G69, modal 'G00 Z80.0' must stay at world X=55.0, Y=10.0 (not jump back to local X=0, Y=0!)
    assert abs(sim.frames[3].x - 55.0) < 1e-3
    assert abs(sim.frames[3].y - 10.0) < 1e-3
    assert abs(sim.frames[3].z - 80.0) < 1e-3

    # 2. Sinumerik CYCLE800 MODE=57 uses Z-Y-X order: args (7, 8, 9) = (rotZ=90, rotY=45, rotX=0)
    nc_siem = """
G54 G90 G17
T1 D1 M06
S4000 M03
CYCLE800(1,"TABLE",100000,57,0,0,0,90,45,0,0,0,0,1,100,1)
G00 X0 Y0 Z10
CYCLE800()
M30
"""
    sim_s = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_siem, dialect="sinumerik", run_tri_dexel=False))
    assert sim_s.valid and len(sim_s.frames) == 1
    ax = sim_s.frames[0].tool_axis
    s45 = math.sqrt(0.5)
    assert abs(ax[0] - 0.0) < 1e-3
    assert abs(ax[1] - s45) < 1e-3
    assert abs(ax[2] - s45) < 1e-3


@pytest.mark.parametrize("post_key", ["fanuc", "brother", "mazak", "syntec", "haas"])
def test_postprocessors_g49_before_rtcp_after_long_op_and_g53_before_g68_2(post_key: str) -> None:
    # Operation 1 uses G43 and has >15 motion blocks; Operation 2 reuses the SAME tool (no TOOL_CHANGE)
    # and activates RTCP_ON -> G49 MUST still be emitted before G43.4 / G234!
    op1_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0, live_tool=True),
    ]
    for k in range(15):
        op1_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=float(k * 2), y=0.0, z=-1.0, feed=500.0, live_tool=True))
    op1_blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=25.0, live_tool=True))

    op2_blocks = [
        ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, a=15.0, c=0.0, tool_axis=(0.0, -0.2588, 0.9659), live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=5.0, a=15.0, c=0.0, feed=600.0, tool_axis=(0.0, -0.2588, 0.9659), live_tool=True),
        ToolpathBlock(motion=MotionType.RTCP_OFF, live_tool=True),
        ToolpathBlock(motion=MotionType.TILTED_PLANE_ON, x=0.0, y=0.0, z=10.0, tool_axis=(1.0, 0.0, 0.0), live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=15.0, live_tool=True),
        ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF, live_tool=True),
    ]

    stp = SetupToolpath(
        setup_id="s1",
        setup_name="G54",
        program_number=5302,
        operations=[
            OperationToolpath(operation_id="op1", operation_name="Rough3X", operation_kind="mill_2d_contour", tool_id="T01", tool_number=1, tool_offset=1, blocks=op1_blocks),
            OperationToolpath(operation_id="op2", operation_name="Finish5X", operation_kind="mill_5axis_surface", tool_id="T01", tool_number=1, tool_offset=1, blocks=op2_blocks),
        ],
    )
    mach = get_machine_profile("dmu50_5axis")
    post = get_postprocessor(post_key)
    gc = post.post_process(stp, mach)

    g43_active = False
    for raw in gc.splitlines():
        ln = raw.strip()
        if ln == "G43" or ln.startswith("G43 "):
            g43_active = True
        elif ln == "G49" or " G49" in ln:
            g43_active = False
        elif ln.startswith(("G43.4", "G234")):
            assert not g43_active, f"{post_key}: RTCP activated while G43 remained active across >15 lines"

    if post_key in {"fanuc", "haas"}:
        gc_g53 = post.post_process(stp, mach, config=PostProcessorConfig(retract_mode="G53"))
        assert "G28" not in gc_g53, f"{post_key}: G28 emitted despite retract_mode='G53'"
        assert "G53 G00 Z0." in gc_g53


@pytest.mark.parametrize(
    "preset_key",
    ["citizen_l20_xii", "star_sr20r_iv", "tsugami_b0205", "sinumerik_swiss_3ch"],
)
def test_swiss_ch2_pickoff_feed_mode_and_sinumerik_1ch_iso_cleanliness(preset_key: str) -> None:
    res = plan_and_post_swiss(SwissPartSpec(), machine_key=preset_key)
    ch2 = res.channel_programs["$2"]
    f_min = "G94" if preset_key == "sinumerik_swiss_3ch" else "G98"
    f_rev = "G95" if preset_key == "sinumerik_swiss_3ch" else "G99"

    # Verify CH2 F1500. sub-spindle approach is bracketed by mm/min -> mm/rev feed mode switch
    ch2_lines = [ln.strip() for ln in ch2.splitlines() if ln.strip()]
    f1500_idxs = [i for i, ln in enumerate(ch2_lines) if "F1500." in ln]
    assert len(f1500_idxs) == 1
    idx = f1500_idxs[0]
    assert any(ln.startswith(f_min) for ln in ch2_lines[max(0, idx - 2) : idx])
    assert any(ln.startswith(f_rev) for ln in ch2_lines[idx + 1 : idx + 4])

    # Single-channel ISO-6983 export must contain zero raw Sinumerik tokens ('N10 ;', 'COUPON', 'COUPOF', 'G94')
    iso1 = res.single_channel_iso_gcode
    for raw in iso1.splitlines():
        st = raw.strip()
        if not st or st.startswith("("):
            continue
        assert ";" not in st, f"Unconverted Sinumerik semicolon comment in 1ch ISO: {st}"
        assert not st.startswith(("COUPON", "COUPOF", "WAITM", "G94 ", "G95 ")), f"Non-Fanuc token in 1ch ISO: {st}"

    cimco = inspect_external_nc(CimcoInspectSpec(gcode=iso1, filename=f"{preset_key}_1ch.nc", dialect="fanuc"))
    assert cimco.iso_valid and len(cimco.iso_errors) == 0


def test_analyzer_and_milling_safe_fallback_on_faceless_nan_and_degenerate_meshes(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("pocket_plate")
    ld = load_part(gen.file_path)
    ld.bbox_min = (-50.0, -40.0, 0.0)
    ld.bbox_max = (50.0, 40.0, 20.0)

    # 0. None mesh fallback
    ld.mesh = None  # type: ignore[assignment]
    an0 = analyze_part(ld)
    assert (an0.min_x, an0.max_x, an0.min_y, an0.max_y) == (-50.0, 50.0, -40.0, 40.0)

    # 1. Mesh with vertices > 0 but 0 faces (trimesh.bounds is None!)
    faceless = trimesh.Trimesh(vertices=[[0.0, 0.0, 0.0], [10.0, 10.0, 5.0]], faces=[])
    assert len(faceless.vertices) == 2 and faceless.bounds is None
    ld.mesh = faceless
    an1 = analyze_part(ld)
    assert (an1.min_x, an1.max_x, an1.min_y, an1.max_y) == (-50.0, 50.0, -40.0, 40.0)

    # 2. Mesh with NaN vertex
    nan_mesh = trimesh.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [np.nan, 10.0, 5.0], [5.0, 0.0, 0.0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    ld.mesh = nan_mesh
    an2 = analyze_part(ld)
    assert (an2.min_x, an2.max_x, an2.min_y, an2.max_y) == (-50.0, 50.0, -40.0, 40.0)

    # 3. Collinear / zero-area XY mesh falls back to non-degenerate B-Rep bbox
    collinear = trimesh.Trimesh(
        vertices=[[5.0, 5.0, 0.0], [5.0, 5.0, 5.0], [5.0, 5.0, 10.0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    ld.mesh = collinear
    an3 = analyze_part(ld)
    assert (an3.min_x, an3.max_x, an3.min_y, an3.max_y) == (-50.0, 50.0, -40.0, 40.0)

    # 4. Milling & 5-axis generators also handle faceless/None-bounds mesh gracefully without TypeError
    setup = SetupSpec(id="s1", name="G54", stock=StockSpec(width=80.0, depth=60.0, height=20.0))
    tool = ToolSpec(
        id="T01",
        number=1,
        offset=1,
        name="D10 Ball",
        category=ToolCategory.BALLMILL,
        diameter=10.0,
        flute_length=25.0,
        overall_length=65.0,
    )
    tp_c = generate_2d_contour_toolpath(
        OperationSpec(id="c1", name="C", kind=OperationKind.MILL_2D_CONTOUR, tool_id="T01", params={}),
        setup,
        tool,
        mesh=faceless,
    )
    tp_p = generate_2d_pocket_toolpath(
        OperationSpec(id="p1", name="P", kind=OperationKind.MILL_2D_POCKET, tool_id="T01", params={}),
        setup,
        tool,
        mesh=faceless,
    )
    tp_5x = generate_5axis_surface_toolpath(
        OperationSpec(id="x1", name="5X", kind=OperationKind.MILL_5AXIS_SURFACE, tool_id="T01", params={}),
        setup,
        tool,
        get_machine_profile("dmu50_5axis"),
        mesh=faceless,
    )
    assert tp_c.cutting_length_mm > 0
    assert tp_p.cutting_length_mm > 0
    assert tp_5x.cutting_length_mm > 0
