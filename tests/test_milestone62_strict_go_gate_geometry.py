"""Milestone 62 (PR #1 — Strict GO) regression & adversarial safety tests.

Closes RE-P0-01..RE-P0-07, RE-P1-06, P0-01 (cone/interframe), P0-02 (direct rewind),
and RE-P2-03 (strict impeller audit without radius shrinkage or step cap).
"""

from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np
import opencam_sim as _rust_sim
import pytest
import trimesh
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.five_axis import insert_5axis_rewind_retract_moves
from opencam.cam.impeller_5axis import (
    ImpellerSpec,
    _ac_deg_to_vector,
    _build_impeller_mesh,
    _unwrap_c_angles,
    generate_impeller_blade_5axis,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import (
    CycleDrillData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    ToolpathBlock,
)
from opencam.models.fixture_assembly import (
    FixtureAssemblySpec,
    FixtureComponentSpec,
    check_fixture_assembly_collisions,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.service import OpenCAMService
from opencam.simulation import GCodeSimSpec, simulate_gcode_kinematic
from opencam.simulation.engine import SimulationFrame, _verify_analytic_mill_gouges
from opencam.simulation.kinematics import BoxFixture


def _make_box_part_project(
    svc: OpenCAMService,
    tmp_path: pathlib.Path,
    name: str,
    size_xyz: tuple[float, float, float] = (100.0, 100.0, 20.0),
    tool_diameter: float = 6.0,
) -> tuple[str, str]:
    sx, sy, sz = size_xyz
    mesh = trimesh.creation.box(extents=[sx, sy, sz])
    mesh.apply_translation([0.0, 0.0, sz * 0.5])
    stl_path = tmp_path / f"{name}.stl"
    mesh.export(stl_path)
    part_id = svc.import_part(stl_path).part_id
    tool = ToolSpec(
        id="T01",
        number=1,
        offset=1,
        name=f"Endmill D{tool_diameter:g}",
        category=ToolCategory.ENDMILL,
        diameter=tool_diameter,
        flute_length=35.0,
    )
    setup = SetupSpec(
        id="s1",
        name="Setup 1",
        stock=StockSpec(kind=StockKind.BOX, width=sx, depth=sy, height=sz),
    )
    proj = ProjectSpec(
        name=name,
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[tool],
        setups=[setup],
    )
    pid = svc.register_project(proj).project_id
    svc._projects[pid].part_id = part_id
    return pid, part_id


# ---------------------------------------------------------------------------
# RE-P0-01: Operation name ('pre-drill', 'tap', 'thread', 'groove') or sibling
# drilling MUST NEVER suppress gouge detection!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op_name", ["Midface Gouge", "pre-drill", "tap_prep", "thread_lead", "groove_clear"])
def test_re_p0_01_operation_name_never_suppresses_gouge_gate(tmp_path: pathlib.Path, op_name: str) -> None:
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)

    pid, _ = _make_box_part_project(svc, tmp_path, f"box_{op_name}", (100.0, 100.0, 20.0), tool_diameter=6.0)
    op = OperationToolpath(
        operation_id="op1",
        operation_name=op_name,
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=-25.0, y=0.0, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=-25.0, y=0.0, z=17.727, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=25.0, y=0.0, z=17.727, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0, live_tool=True),
        ],
    )
    op.recompute_metrics()
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1", setup_name="S1", program_number=6201, operations=[op]
    )

    pp = svc.postprocess(pid, setup_id="s1", postprocessor="fanuc")
    assert pp.release_gate == "FAIL"
    assert pp.all_valid is False
    assert pp.setups[0].gcode_blocked is True
    assert pp.setups[0].gcode == ""
    assert any("GOUGE_DETECTED" in r for r in pp.release_gate_reasons)
    assert client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc").status_code == 422


def test_re_p0_01_sibling_drill_op_never_disables_milling_gouge_check(tmp_path: pathlib.Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)

    pid, _ = _make_box_part_project(svc, tmp_path, "sibling_drill", (100.0, 100.0, 20.0), tool_diameter=6.0)
    op_drill = OperationToolpath(
        operation_id="op_drill",
        operation_name="Center Drill",
        operation_kind="lathe_drill",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=1500, live_tool=True),
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                x=0.0,
                y=0.0,
                z=25.0,
                drill_cycle=CycleDrillData(x=0.0, y=0.0, r_plane=22.0, z_bottom=10.0, feed=120.0),
                live_tool=True,
            ),
        ],
    )
    op_mill = OperationToolpath(
        operation_id="op_mill",
        operation_name="Adjacent Mill Pass",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=5.0, y=0.0, z=30.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=16.0, feed=100.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1", setup_name="S1", program_number=6202, operations=[op_drill, op_mill]
    )

    pp = svc.postprocess(pid, setup_id="s1", postprocessor="fanuc")
    assert pp.release_gate == "FAIL"
    assert any("GOUGE_DETECTED" in r for r in pp.release_gate_reasons)
    assert client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc").status_code == 422


# ---------------------------------------------------------------------------
# RE-P0-02: Exact BVH analytical gouge detection on large triangles (40x40,
# 100x100) and full 100x100x20 box — zero sampling blind spots!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tri_size", [40.0, 100.0, 250.0])
def test_re_p0_02_analytic_bvh_catches_4mm_gouge_on_large_triangle(tri_size: float) -> None:
    verts = [0.0, -tri_size * 0.5, 0.0, tri_size, -tri_size * 0.5, 0.0, 0.0, tri_size * 0.5, 0.0]
    idxs = [0, 1, 2]
    frames = [
        SimulationFrame(op_id="op1", op_name="Plunge", tool_number=1, motion="rapid", x=5.0, y=0.0, z=10.0, tool_radius=3.0),
        SimulationFrame(op_id="op1", op_name="Plunge", tool_number=1, motion="linear", x=10.0, y=0.0, z=-4.0, tool_radius=3.0),
        SimulationFrame(op_id="op1", op_name="Plunge", tool_number=1, motion="rapid", x=10.0, y=0.0, z=10.0, tool_radius=3.0),
    ]
    g_cnt, g_max = _verify_analytic_mill_gouges(frames, (verts, idxs), tolerance_mm=0.005, flute_length_mm=30.0)
    assert g_cnt >= 1
    assert g_max == pytest.approx(4.0, abs=0.05)


def test_re_p0_02_gcode_sim_three_vertex_flat_face_and_box_e2e(tmp_path: pathlib.Path) -> None:
    # 1) External NC simulator with 3 vertices of a large 100x100 flat triangle
    nc = "G21 G90\nG00 X5 Y0 Z10\nG01 X10 Z-4 F100\nG00 Z10\nM30\n"
    sim = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc,
            dialect="fanuc",
            tool_diameter_mm=6.0,
            stock_box=(-10.0, 110.0, -60.0, 60.0, -10.0, 0.0),
            deviation_tolerance_mm=0.005,
            target_vertices=[0.0, -50.0, 0.0, 100.0, -50.0, 0.0, 0.0, 50.0, 0.0],
            target_normals=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        )
    )
    assert sim.valid is False
    assert sim.release_gate == "FAIL"
    assert sim.deviation_map is not None
    assert sim.deviation_map["gouge_count"] >= 1
    assert sim.deviation_map["max_gouge_mm"] == pytest.approx(4.0, abs=0.05)

    # 2) End-to-end 100x100x20 box: G00 X5 Y0 Z30 -> G01 X10 Z16 -> G00 Z30 (4 mm gouge below Z20)
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)
    pid, _ = _make_box_part_project(svc, tmp_path, "box_100x100x20", (100.0, 100.0, 20.0), tool_diameter=6.0)
    op = OperationToolpath(
        operation_id="op_box",
        operation_name="Ramp Plunge",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=5.0, y=0.0, z=30.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=16.0, feed=100.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1", setup_name="S1", program_number=6203, operations=[op]
    )
    pp = svc.postprocess(pid, setup_id="s1", postprocessor="fanuc")
    sim_res = svc._projects[pid].simulations["s1"]
    assert sim_res.deviation_map is not None
    assert sim_res.deviation_map.gouge_count >= 1
    assert sim_res.deviation_map.max_gouge_mm == pytest.approx(4.0, abs=0.05)
    assert pp.release_gate == "FAIL"
    assert client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc").status_code == 422


# ---------------------------------------------------------------------------
# RE-P0-03: Strict boolean parsing in MCP / REST (allow_draft="false" NEVER True)
# ---------------------------------------------------------------------------


def test_re_p0_03_mcp_strict_boolean_blocks_string_false_and_non_bool(tmp_path: pathlib.Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    mcp = OpenCAMMCPServer(svc)

    pid, _ = _make_box_part_project(svc, tmp_path, "mcp_bool_crash", (60.0, 60.0, 20.0), tool_diameter=6.0)
    op = OperationToolpath(
        operation_id="op_crash",
        operation_name="Rapid Crash",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=5.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1", setup_name="S1", program_number=6204, operations=[op]
    )

    out_dir = tmp_path / "mcp_out"
    # allow_draft="false" MUST block both cam_download_gcode and cam_postprocess out_dir export
    resp_dl_str_false = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cam_download_gcode",
                "arguments": {"project_id": pid, "setup_id": "s1", "allow_draft": "false"},
            },
        }
    )
    assert resp_dl_str_false is not None
    assert "error" in resp_dl_str_false or resp_dl_str_false.get("result", {}).get("isError") is True

    pp_str_false = mcp._dispatch_tool(
        "cam_postprocess",
        {"project_id": pid, "setup_id": "s1", "out_dir": str(out_dir), "allow_draft": "false"},
    )
    assert pp_str_false["release_gate"] == "FAIL"
    assert pp_str_false["setups"][0]["output_file"] is None
    assert pp_str_false["setups"][0]["gcode"] == ""
    assert not out_dir.exists() or not any(out_dir.iterdir())

    # Non-boolean / string "true" / int 1 / list MUST NEVER coerce to True for allow_draft
    for bad_val in ("true", "yes", 1, ["x"]):
        with pytest.raises(ValueError, match="boolean"):
            mcp._dispatch_tool(
                "cam_download_gcode",
                {"project_id": pid, "setup_id": "s1", "allow_draft": bad_val},
            )
        with pytest.raises(ValueError, match="boolean"):
            mcp._dispatch_tool(
                "cam_postprocess",
                {"project_id": pid, "setup_id": "s1", "out_dir": str(out_dir), "allow_draft": bad_val},
            )

    # Explicit native bool True is allowed for draft inspection
    draft_ok = mcp._dispatch_tool(
        "cam_download_gcode",
        {"project_id": pid, "setup_id": "s1", "allow_draft": True},
    )
    assert draft_ok["draft_export"] is True
    assert "G00" in draft_ok["gcode"]


# ---------------------------------------------------------------------------
# RE-P0-04 + RE-P0-05 + RE-P1-06: Cryptographic version-pinned gate,
# custom_frames isolation, monotonic status preservation, single-frame G00
# ---------------------------------------------------------------------------


def test_re_p0_04_fixture_add_and_custom_frames_cannot_unlock_unsafe_nc(tmp_path: pathlib.Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)
    mcp = OpenCAMMCPServer(svc)

    tool = ToolSpec(id="T01", number=1, offset=1, name="Endmill D6", category=ToolCategory.ENDMILL, diameter=6.0, flute_length=25.0)
    setup = SetupSpec(id="s1", name="S1", stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=15.0))
    pid = svc.register_project(ProjectSpec(name="FixGate", machine_key="haas_vf2_mill", postprocessor="fanuc", tools=[tool], setups=[setup])).project_id
    op_ok = OperationToolpath(
        operation_id="op1",
        operation_name="Clean Pass",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=-35.0, y=0.0, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=-35.0, y=0.0, z=18.0, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=35.0, y=0.0, z=18.0, feed=300.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(setup_id="s1", setup_name="S1", program_number=6205, operations=[op_ok])

    # Step 1: Clean PASS -> HTTP 200
    assert client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc").status_code == 200

    # Step 2: Place a tall clamp right across the toolpath at (0, 0, Z=0..30)
    svc.upsert_fixture_component(
        pid,
        "s1",
        {
            "id": "center_clamp",
            "name": "Center Strap Clamp",
            "kind": "step_block",
            "dimensions_mm": [16.0, 16.0, 30.0],
            "pos_mm": [0.0, 0.0, 0.0],
        },
    )

    # Step 3: Download IMMEDIATELY after adding clamp MUST return HTTP 422 (stale cache invalidated + auto-checked)
    r_imm = client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc")
    assert r_imm.status_code == 422

    # Step 4: Full fixture check confirms collision
    full_rep = svc.check_fixture_assembly_collisions_in_setup(pid, "s1")
    assert full_rep["collision_free"] is False
    assert full_rep["is_official_setup_report"] is True

    # Step 5: MCP ad-hoc check with custom_frames=[] MUST NOT overwrite official fixture report
    adhoc_rep = mcp._dispatch_tool(
        "cam_check_fixture_assembly_collisions",
        {"project_id": pid, "setup_id": "s1", "custom_frames": []},
    )
    assert adhoc_rep["collision_free"] is True
    assert adhoc_rep["is_official_setup_report"] is False

    # Step 6: Download MUST STILL return HTTP 422!
    r_after = client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc")
    assert r_after.status_code == 422


@pytest.mark.parametrize(
    ("sim_gate", "expect_http"),
    [
        ("PASS", 200),
        ("NOT_VERIFIED", 422),
        ("INCOMPLETE", 422),
        ("UNSUPPORTED", 422),
        ("FAIL", 422),
    ],
)
def test_re_p0_05_monotonic_release_gate_never_upgrades_negative_status(
    tmp_path: pathlib.Path, sim_gate: str, expect_http: int
) -> None:
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)

    tool = ToolSpec(id="T01", number=1, offset=1, name="Endmill D6", category=ToolCategory.ENDMILL, diameter=6.0, flute_length=25.0)
    setup = SetupSpec(id="s1", name="S1", stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=15.0))
    pid = svc.register_project(ProjectSpec(name="MonoGate", machine_key="haas_vf2_mill", postprocessor="fanuc", tools=[tool], setups=[setup])).project_id
    op_ok = OperationToolpath(
        operation_id="op1",
        operation_name="Clean Pass",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=-20.0, y=0.0, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, z=18.0, feed=300.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(setup_id="s1", setup_name="S1", program_number=6206, operations=[op_ok])
    svc.simulate(pid, setup_id="s1", include_mesh=False)

    # Inject upstream simulation release_gate with empty collision list — downstream postprocess MUST preserve it
    sim_obj = svc._projects[pid].simulations["s1"]
    sim_obj.release_gate = sim_gate
    sim_obj.release_gate_reasons = [] if sim_gate == "PASS" else [f"SIM_INJECTED_{sim_gate}"]

    pp = svc.postprocess(pid, setup_id="s1", postprocessor="fanuc")
    assert pp.release_gate == sim_gate
    assert pp.setups[0].release_gate == sim_gate
    if sim_gate != "PASS":
        assert pp.all_valid is False
        assert pp.setups[0].gcode_blocked is True
        assert pp.setups[0].gcode == ""
    assert client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc").status_code == expect_http


def test_re_p1_06_single_frame_g00_and_unverified_sim_never_pass() -> None:
    # Single-frame rapid crash inside explicit stock_box MUST run TriDexel & return FAIL
    sim_1f = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode="G90 G00 X5 Y0 Z-4\nM30\n",
            dialect="fanuc",
            tool_diameter_mm=10.0,
            stock_box=(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0),
            run_tri_dexel=True,
        )
    )
    assert sim_1f.tri_dexel_used is True
    assert sim_1f.valid is False
    assert sim_1f.release_gate == "FAIL"

    # Program with no motion frames when TriDexel verification was requested MUST be NOT_VERIFIED
    sim_empty = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode="G21 G90\nM30\n",
            dialect="fanuc",
            stock_box=(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0),
            run_tri_dexel=True,
        )
    )
    assert sim_empty.tri_dexel_used is False
    assert sim_empty.release_gate == "NOT_VERIFIED"
    assert sim_empty.valid is False


# ---------------------------------------------------------------------------
# RE-P0-06: Swept fixture collisions across different op_id AND G02/G03 arcs
# ---------------------------------------------------------------------------


def test_re_p0_06_fixture_swept_cross_op_and_g02_arc_collisions(tmp_path: pathlib.Path) -> None:
    asm = FixtureAssemblySpec(
        setup_id="s1",
        components=[
            FixtureComponentSpec(
                id="center_clamp",
                name="Center Clamp",
                kind="step_block",
                dimensions_mm=(16.0, 16.0, 20.0),
                pos_mm=(0.0, 0.0, 0.0),
            )
        ],
    )
    # 1) Cross-op_id sweep X-50 -> X50 at Z=2 through clamp at origin
    cross_op_frames = [
        {"x": -50.0, "y": 0.0, "z": 2.0, "op_id": "op_a", "frame_index": 0},
        {"x": 50.0, "y": 0.0, "z": 2.0, "op_id": "op_b", "frame_index": 1},
    ]
    rep_cross = check_fixture_assembly_collisions(asm, cross_op_frames, tool_radius_mm=4.0, holder_radius_mm=15.0)
    assert rep_cross.collision_free is False
    assert rep_cross.collision_count >= 1
    assert rep_cross.machine_tree_hits >= 1

    # 2) G02 arc from (-50, -50, 5) to (50, -50, 5) with I50 J0 passes directly through (0, 0, 5) clamp!
    svc = OpenCAMService(workspace_dir=tmp_path)
    tool = ToolSpec(id="T01", number=1, offset=1, name="Endmill D8", category=ToolCategory.ENDMILL, diameter=8.0, flute_length=25.0)
    setup = SetupSpec(id="s1", name="S1", stock=StockSpec(kind=StockKind.BOX, width=120.0, depth=120.0, height=15.0))
    pid = svc.register_project(ProjectSpec(name="ArcFix", machine_key="haas_vf2_mill", tools=[tool], setups=[setup])).project_id
    svc.upsert_fixture_component(
        pid,
        "s1",
        {
            "id": "center_clamp",
            "name": "Center Clamp",
            "kind": "step_block",
            "dimensions_mm": [16.0, 16.0, 20.0],
            "pos_mm": [0.0, 0.0, 0.0],
        },
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="S1",
        program_number=6207,
        operations=[
            OperationToolpath(
                operation_id="op_arc",
                operation_name="G02 Arc Over Clamp",
                operation_kind="mill_contour",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                live_tool=True,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-50.0, y=-50.0, z=5.0),
                    ToolpathBlock(motion=MotionType.ARC_CW, x=50.0, y=-50.0, z=5.0, i=50.0, j=0.0, feed=400.0),
                ],
            )
        ],
    )
    rep_arc = svc.check_fixture_assembly_collisions_in_setup(pid, "s1")
    assert rep_arc["collision_free"] is False
    assert rep_arc["collision_count"] >= 1


# ---------------------------------------------------------------------------
# RE-P0-07: Rust TriDexelStock & VoxelIpwStock edge (Y=24.9, Z=-0.1) and
# corner (X=23.4, Y=23.4, Z=-6) rapid G00 detection at 18/36/80 resolutions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("res", [18, 36, 80])
def test_re_p0_07_rust_tridexel_and_voxel_edge_and_corner_rapid_all_resolutions(res: int) -> None:
    nz = max(12, res // 2)
    # Case 1: Shallow edge clip at Y=24.9, Z=-0.1 (stock [-20..20, -20..20, -20..0], flat D10 R=5)
    td1 = _rust_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, res, res, nz)
    td1.apply_5axis_sweep(
        [-35.0, 24.9, -0.1], [35.0, 24.9, -0.1], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, True, "op", 1
    )
    assert any(c["code"] == "RAPID_IN_STOCK" for c in json.loads(td1.collisions_json()))

    vx1 = _rust_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, res, res, nz)
    vx1.apply_5axis_sweep(
        (-35.0, 24.9, -0.1), (0.0, 0.0, 1.0), (35.0, 24.9, -0.1), (0.0, 0.0, 1.0), 5.0, 25.0, False, True, "op", 1
    )
    assert any(c["code"] == "RAPID_IN_STOCK" for c in json.loads(vx1.collisions_json()))

    # Case 2: Corner clip at X=23.4, Y=23.4, Z=-6 (dist to (20,20)=4.8083 mm < R=5.0, pen=0.1917 mm)
    for is_ball in (False, True):
        td2 = _rust_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, res, res, nz)
        td2.apply_5axis_sweep(
            [23.4, 23.4, 10.0], [23.4, 23.4, -6.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, is_ball, True, "op", 1
        )
        assert any(c["code"] == "RAPID_IN_STOCK" for c in json.loads(td2.collisions_json()))

        vx2 = _rust_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, res, res, nz)
        vx2.apply_5axis_sweep(
            (23.4, 23.4, 10.0), (0.0, 0.0, 1.0), (23.4, 23.4, -6.0), (0.0, 0.0, 1.0), 5.0, 25.0, is_ball, True, "op", 1
        )
        assert any(c["code"] == "RAPID_IN_STOCK" for c in json.loads(vx2.collisions_json()))

    # Case 3: Clear outside pass Y=25.1, Z=-6 MUST remain CLEAR
    td3 = _rust_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, res, res, nz)
    td3.apply_5axis_sweep(
        [-35.0, 25.1, -6.0], [35.0, 25.1, -6.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, True, "op", 1
    )
    assert len(json.loads(td3.collisions_json())) == 0

    vx3 = _rust_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, res, res, nz)
    vx3.apply_5axis_sweep(
        (-35.0, 25.1, -6.0), (0.0, 0.0, 1.0), (35.0, 25.1, -6.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, True, "op", 1
    )
    assert len(json.loads(vx3.collisions_json())) == 0


# ---------------------------------------------------------------------------
# P0-01 + RE-P2-03: Impeller D4/6, D6/6, D8/5 strict zero penetration
# (full 1.0*R, cone inscribed spheres, direct A/C interpolation <= 0.25mm / 1deg)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("tool_d", "blades"), [(4.0, 6), (6.0, 6), (8.0, 5)])
def test_p0_01_re_p2_03_impeller_strict_full_radius_cone_and_ac_interpolation(
    tool_d: float, blades: int
) -> None:
    spec = ImpellerSpec(
        blade_count=blades,
        splitter_blades=True,
        tool_diameter_mm=tool_d,
        twist_angle_deg=34.0,
    )
    res = generate_impeller_blade_5axis(spec)
    assert res.release_gate == "PASS"
    assert res.gouge_count == 0
    assert res.bvh_collisions == 0
    assert res.max_gouge_mm == 0.0

    verts, indices, _ = _build_impeller_mesh(spec)
    bvh = _rust_sim.TriangleBvh(verts, indices)
    tr = tool_d * 0.5
    taper_rad = math.radians(spec.tool_taper_half_angle_deg)

    poses: list[tuple[np.ndarray, float, float]] = []
    for ln in res.gcode.splitlines():
        m = re.search(r"G0[01]\s+X([-\d.]+)\s+Y([-\d.]+)\s+Z([-\d.]+)\s+A([-\d.]+)\s+C([-\d.]+)", ln)
        if m:
            x, y, z, a_d, c_d = map(float, m.groups())
            poses.append((np.array([x, y, z], dtype=np.float64), a_d, c_d))
    assert len(poses) >= 80

    c_unw = _unwrap_c_angles([p[2] for p in poses])
    caps = []
    for i in range(len(poses)):
        p0, a0, _ = poses[i]
        c0 = c_unw[i]
        ax0 = _ac_deg_to_vector(a0, c0)
        # Full 1.0*R ball + lower-cone inscribed spheres (including exact h=3.5 mm for D4!)
        for h in (tr, tr + 1.5, tr + 3.5):
            r_ins = tr + (h - tr) * math.sin(taper_rad)
            sc = p0 + ax0 * h
            caps.append(((float(sc[0]), float(sc[1]), float(sc[2])), (float(sc[0]), float(sc[1]), float(sc[2])), r_ins))
        if i > 0:
            pp, ap, _ = poses[i - 1]
            cp = c_unw[i - 1]
            dist = float(np.linalg.norm(p0 - pp))
            ang = max(abs(a0 - ap), abs(c0 - cp))
            n_s = max(1, max(int(math.ceil(dist / 0.25)), int(math.ceil(ang / 1.0))))
            for s in range(1, n_s):
                t = s / n_s
                pm = pp + t * (p0 - pp)
                axm = _ac_deg_to_vector(ap + t * (a0 - ap), cp + t * (c0 - cp))
                sc = pm + axm * tr
                caps.append(((float(sc[0]), float(sc[1]), float(sc[2])), (float(sc[0]), float(sc[1]), float(sc[2])), tr))

    out = bvh.check_capsules_batch(caps)
    hits = [pen for hit, pen, _ in out if hit and pen > 0.005]
    assert not hits, f"Impeller D{tool_d} B{blades} penetrated {len(hits)} pose(s), max={max(hits):.6f} mm"


# ---------------------------------------------------------------------------
# P0-02: Direct insert_5axis_rewind_retract_moves MUST clear (0,0,20) clamp
# ---------------------------------------------------------------------------


def test_p0_02_direct_insert_5axis_rewind_retract_clears_clamp() -> None:
    machine = get_machine_profile("dmu50_5axis")
    op_tp = OperationToolpath(
        operation_id="op_rw_direct",
        operation_name="Direct Rewind Test",
        operation_kind="mill_5axis_multiaxis",
        tool_id="T1",
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.LINEAR, x=-10.0, y=0.0, z=10.0, a=60.0, c=0.0, feed=600.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=10.0, a=60.0, c=180.0, feed=600.0),
        ],
    )
    # 1) Bare direct call (without extra fixtures) elevates transverse G00 to Z >= 35 mm (above Z=20 clamp)
    out_bare, events, _ = insert_5axis_rewind_retract_moves(op_tp, machine)
    assert events == 1
    rot_blk = next(b for b in out_bare.blocks if "5X REWIND ROTATE" in (b.comment or ""))
    assert (rot_blk.z or 0.0) >= 35.0

    # 2) Direct call with tall clamp at Z=55 automatically audits & clears Z=55+
    tall_clamp = BoxFixture(name="tall_clamp", bmin=(-4.0, -4.0, 0.0), bmax=(4.0, 4.0, 55.0))
    out_tall, events_t, _ = insert_5axis_rewind_retract_moves(
        op_tp, machine, extra_fixture_boxes=[tall_clamp]
    )
    assert events_t == 1
    rot_tall = next(b for b in out_tall.blocks if "5X REWIND ROTATE" in (b.comment or ""))
    assert (rot_tall.z or 0.0) > 65.0
