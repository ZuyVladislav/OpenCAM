"""Milestone 63 pre-release safety & geometry regression suite for OpenCAM v0.9.7.

Covers fail-closed NC release gate enforcement across live preview / shopfloor / 5-axis port
endpoints, strict boolean parsing across REST & MCP, solid-block drill/tap gouge detection,
360-degree full-circle arc gouge & fixture collision expansion, turning sibling-operation
exemption isolation, Rust TriangleBvh giant sloped 3D triangle mid-flute & flat-endmill rim
gouge checks, modal 5-axis singularity tracking, Swiss sub-spindle pickoff chronological & M05
interlocks, boring bar shank spoofing prevention, safe entry retract clearance, and 6-8X robot
postprocessor pose verification without digest.
"""

from __future__ import annotations

import json
from pathlib import Path

import opencam_sim as rsim
import pytest
from fastapi.testclient import TestClient
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.api.server import create_app
from opencam.cam.five_axis_pro import apply_singularity_avoidance
from opencam.cam.impeller_5axis import PortMachiningSpec, generate_port_machining_5axis
from opencam.cam.shopfloor_edit import EntryPointEditSpec, apply_entry_point_to_operation
from opencam.cam.swiss_turn import simulate_swiss_multichannel
from opencam.cam.turning import generate_id_bore_toolpath
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import (
    CycleDrillData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    ToolpathBlock,
)
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.robotics import (
    ExternalAxesConfig,
    RobotPose,
    plan_robot_joint_trajectory,
    postprocess_robot_trajectory,
)
from opencam.service import OpenCAMService


def _write_step(shape, path: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return path


def _build_gouging_mill_project(svc: OpenCAMService, tmp_path: Path) -> tuple[str, str, str]:
    """Create a solid 80x80x20 CAD block with a gouging Z=10 linear cut across its interior."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-40.0, -40.0, 0.0), 80.0, 80.0, 20.0).Shape()
    step_p = _write_step(box, tmp_path / "solid_block.step")
    part_id = svc.import_part(step_p).part_id
    tool = ToolSpec(
        id="t_em10",
        number=1,
        offset=1,
        name="Endmill D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,
        flute_length=25.0,
    )
    proj = ProjectSpec(
        name="GougingBlockTest",
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[tool],
        setups=[
            SetupSpec(
                id="s1",
                name="Setup 1",
                wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0),
                stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=20.0, material="al_6061"),
                operations=[
                    OperationSpec(
                        id="op_slot",
                        name="Outer Contour",
                        kind=OperationKind.MILL_2D_CONTOUR,
                        tool_id=tool.id,
                        params={
                            "contour": [[-45.0, -45.0], [45.0, -45.0], [45.0, 45.0], [-45.0, 45.0]],
                            "z_top": 20.0,
                            "z_bottom": 10.0,
                            "z_step": 5.0,
                            "z_safe": 32.0,
                        },
                    )
                ],
            )
        ],
    )
    pid = svc.register_project(proj).project_id
    svc._projects[pid].part_id = part_id
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="Setup 1",
        program_number=1001,
        operations=[
            OperationToolpath(
                operation_id="op_slot",
                operation_name="Gouging Pocket",
                operation_kind=OperationKind.MILL_2D_CONTOUR.value,
                tool_id=tool.id,
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-15.0, y=0.0, z=30.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=15.0, y=0.0, z=10.0, feed=300.0),
                    ToolpathBlock(motion=MotionType.RAPID, x=15.0, y=0.0, z=30.0),
                ],
            )
        ],
    )
    return pid, "s1", "op_slot"


def test_preview_postprocess_and_shopfloor_enforce_release_gate(tmp_path: Path) -> None:
    """Live G-code preview, entry-point edit, and keep-out edit must enforce release_gate without allow_draft."""
    app = create_app(workspace_dir=tmp_path / "ws")
    svc: OpenCAMService = app.state.service
    mcp = OpenCAMMCPServer(svc)
    client = TestClient(app)

    pid, sid, op_id = _build_gouging_mill_project(svc, tmp_path)

    # 1) REST POST /api/projects/{id}/gcode/preview blocks gouging NC by default
    r_prev = client.post(f"/api/projects/{pid}/gcode/preview", json={"setup_id": sid, "base_dialect": "fanuc"})
    assert r_prev.status_code == 200
    body = r_prev.json()
    assert body["release_gate"] == "FAIL"
    assert body["gcode_blocked"] is True
    assert body["gcode"] == ""

    # Explicit boolean allow_draft=True returns draft preview
    r_draft = client.post(
        f"/api/projects/{pid}/gcode/preview",
        json={"setup_id": sid, "base_dialect": "fanuc", "allow_draft": True},
    )
    assert r_draft.status_code == 200
    assert r_draft.json()["gcode_blocked"] is False
    assert "G01" in r_draft.json()["gcode"]

    # 2) MCP cam_preview_postprocess blocks gouging NC by default
    mcp_res = mcp._dispatch_tool("cam_preview_postprocess", {"project_id": pid, "setup_id": sid})
    assert mcp_res["release_gate"] == "FAIL"
    assert mcp_res["gcode_blocked"] is True
    assert mcp_res["gcode"] == ""

    # 3) Entry-point & keep-out endpoints do not leak gouging/colliding G-code without allow_draft=True
    # Attach a tall clamp spanning across the outer contour at X=-45..45 so holder collision produces FAIL
    svc._projects[pid].project.setups[0].fixture_boxes = [
        {"name": "center_clamp", "bmin": [-55.0, -10.0, 0.0], "bmax": [55.0, 10.0, 65.0]}
    ]
    r_ep = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations/{op_id}/entry-point",
        json={"entry_x": 0.0, "entry_y": 0.0, "entry_z": 18.0, "lead_mode": "helical"},
    )
    assert r_ep.status_code == 200
    assert r_ep.json()["release_gate"] == "FAIL"
    assert r_ep.json()["gcode_blocked"] is True
    assert r_ep.json()["gcode"] == ""

    r_ko = client.post(
        f"/api/projects/{pid}/setups/{sid}/keep-out-zones",
        json={"id": "c1", "name": "Clamp", "bmin": [30.0, 30.0, 0.0], "bmax": [38.0, 38.0, 24.0]},
    )
    assert r_ko.status_code == 200
    assert r_ko.json()["release_gate"] == "FAIL"
    assert r_ko.json()["gcode_blocked"] is True
    assert r_ko.json()["gcode"] == ""


def test_strict_allow_draft_boolean_parsing_rest_and_mcp(tmp_path: Path) -> None:
    """Falsy strings ('0','no','false','off','f','n') map to False; ambiguous ('1','yes','on','t') fail 422."""
    app = create_app(workspace_dir=tmp_path / "ws_bool")
    svc: OpenCAMService = app.state.service
    mcp = OpenCAMMCPServer(svc)
    client = TestClient(app)

    pid, sid, _ = _build_gouging_mill_project(svc, tmp_path)

    for falsy in ("false", "0", "no", "off", "f", "n"):
        rg = client.get(f"/api/projects/{pid}/gcode", params={"setup_id": sid, "allow_draft": falsy})
        assert rg.status_code == 200
        assert rg.json()["setups"][0]["gcode_blocked"] is True
        assert rg.json()["setups"][0]["gcode"] == ""

        rd = client.get(f"/api/projects/{pid}/gcode/{sid}/download", params={"allow_draft": falsy})
        assert rd.status_code == 422

        m_res = mcp._dispatch_tool("cam_postprocess", {"project_id": pid, "setup_id": sid, "allow_draft": falsy})
        assert m_res["setups"][0]["gcode_blocked"] is True
        assert m_res["setups"][0]["gcode"] == ""

    for bad_true in ("1", "yes", "on", "t"):
        rg_bad = client.get(f"/api/projects/{pid}/gcode", params={"setup_id": sid, "allow_draft": bad_true})
        assert rg_bad.status_code == 422
        rd_bad = client.get(f"/api/projects/{pid}/gcode/{sid}/download", params={"allow_draft": bad_true})
        assert rd_bad.status_code == 422
        rp_bad = client.post(
            f"/api/projects/{pid}/gcode/preview",
            json={"setup_id": sid, "allow_draft": bad_true},
        )
        assert rp_bad.status_code == 422
        with pytest.raises(ValueError, match="allow_draft"):
            mcp._dispatch_tool("cam_postprocess", {"project_id": pid, "setup_id": sid, "allow_draft": bad_true})


def test_port_5axis_blocks_gcode_when_release_gate_fails() -> None:
    """5-axis port machining must block G-code emission when collisions/gouges cause release_gate=='FAIL'."""
    impossible_spec = PortMachiningSpec(
        bend_angle_deg=75.0,
        throat_radius_mm=9.0,
        tool_diameter_mm=8.0,
        shank_diameter_mm=16.0,
        reach_mm=85.0,
    )
    res_blocked = generate_port_machining_5axis(impossible_spec)
    assert res_blocked.release_gate == "FAIL"
    assert res_blocked.gcode_blocked is True
    assert res_blocked.gcode == ""

    res_draft = generate_port_machining_5axis(impossible_spec.model_copy(update={"allow_draft": True}))
    assert res_draft.release_gate == "FAIL"
    assert res_draft.gcode_blocked is False
    assert len(res_draft.gcode) > 100


def test_solid_block_drilling_and_360_full_circle_arc_gouge_and_clamp_collision(tmp_path: Path) -> None:
    """Drilling into an un-holed solid block or running a 360-deg full circle into metal/clamp must FAIL."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-40.0, -40.0, 0.0), 80.0, 80.0, 20.0).Shape()
    step_p = _write_step(box, tmp_path / "solid_drill_arc.step")

    svc = OpenCAMService(workspace_dir=tmp_path / "ws_da")
    part_id = svc.import_part(step_p).part_id
    drill_tool = ToolSpec(
        id="t_dr10", number=1, offset=1, name="Drill D10", category=ToolCategory.DRILL, diameter=10.0
    )
    mill_tool = ToolSpec(
        id="t_em10", number=2, offset=2, name="Endmill D10", category=ToolCategory.ENDMILL, diameter=10.0
    )

    # Case A: Drilling 18 mm deep into solid un-holed CAD block
    proj_drill = ProjectSpec(
        name="SolidDrillAttack",
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[drill_tool],
        setups=[
            SetupSpec(
                id="s1",
                name="S1",
                stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=20.0),
                operations=[
                    OperationSpec(
                        id="op_dr",
                        name="Drill Solid",
                        kind=OperationKind.LATHE_DRILL,
                        tool_id=drill_tool.id,
                        params={"x": 0.0, "y": 0.0, "r_plane": 23.0, "z_bottom": 2.0, "diameter": 10.0},
                    )
                ],
            )
        ],
    )
    pid_dr = svc.register_project(proj_drill).project_id
    svc._projects[pid_dr].part_id = part_id
    svc.toolpaths_for_test = svc.generate_toolpath(pid_dr, setup_id="s1")
    # Inject explicit DRILL_CYCLE plunging to Z=2.0 inside Z=[0, 20] solid block
    svc._projects[pid_dr].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="S1",
        program_number=1001,
        operations=[
            OperationToolpath(
                operation_id="op_dr",
                operation_name="Drill Solid",
                operation_kind="mill_drill",
                tool_id=drill_tool.id,
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0),
                    ToolpathBlock(
                        motion=MotionType.DRILL_CYCLE,
                        x=0.0,
                        y=0.0,
                        z=2.0,
                        drill_cycle=CycleDrillData(z_bottom=2.0, r_plane=22.0, peck_step=5.0),
                    ),
                ],
            )
        ],
    )
    pp_dr = svc.postprocess(pid_dr, setup_id="s1")
    assert pp_dr.release_gate == "FAIL"
    assert pp_dr.setups[0].gcode_blocked is True

    # Case B: 360-degree full-circle G02 arc starting outside block (-48, 0, Z=10) and sweeping into block & clamp
    proj_arc = ProjectSpec(
        name="FullCircleArcAttack",
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[mill_tool],
        setups=[
            SetupSpec(
                id="s1",
                name="S1",
                stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=20.0),
                fixture_boxes=[{"name": "right_clamp", "bmin": [-35.0, -5.0, 5.0], "bmax": [-25.0, 5.0, 55.0]}],
                operations=[
                    OperationSpec(
                        id="op_arc",
                        name="Arc",
                        kind=OperationKind.MILL_2D_CONTOUR,
                        tool_id=mill_tool.id,
                        params={"z_top": 20.0, "z_bottom": 10.0},
                    )
                ],
            )
        ],
    )
    pid_arc = svc.register_project(proj_arc).project_id
    svc._projects[pid_arc].part_id = part_id
    svc._projects[pid_arc].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="S1",
        program_number=1002,
        operations=[
            OperationToolpath(
                operation_id="op_arc",
                operation_name="Arc360",
                operation_kind="mill_2d_contour",
                tool_id=mill_tool.id,
                tool_number=2,
                tool_offset=2,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-48.0, y=0.0, z=30.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=-48.0, y=0.0, z=10.0, feed=400.0),
                    # Center at (-38, 0), radius 10 -> sweeps to (-28, 0, 10) inside solid block AND right_clamp!
                    ToolpathBlock(motion=MotionType.ARC_CW, x=-48.0, y=0.0, z=10.0, i=10.0, j=0.0, feed=400.0),
                    ToolpathBlock(motion=MotionType.RAPID, x=-48.0, y=0.0, z=30.0),
                ],
            )
        ],
    )
    svc.simulate(pid_arc, setup_id="s1")
    full_sim = svc.get_simulation_payload(pid_arc, "s1")
    assert not full_sim.gouge_free
    assert not full_sim.collision_free
    pp_arc = svc.postprocess(pid_arc, setup_id="s1")
    assert pp_arc.release_gate == "FAIL"
    assert pp_arc.setups[0].gcode_blocked is True


def test_turning_sibling_air_groove_cannot_suppress_roughing_gouge(tmp_path: Path) -> None:
    """An air move in LATHE_OD_GROOVE must never exempt Z-zones for LATHE_OD_ROUGH gouges."""
    # Shaft R=20 (D40), length 60 along Z in [-60, 0]
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -60.0), gp_Dir(0.0, 0.0, 1.0)), 20.0, 60.0).Shape()
    step_p = _write_step(cyl, tmp_path / "shaft_d40.step")

    svc = OpenCAMService(workspace_dir=tmp_path / "ws_lathe")
    part_id = svc.import_part(step_p).part_id
    t_rough = ToolSpec(
        id="t_od", number=1, offset=1, name="CNMG", category=ToolCategory.TURNING_ROUGH, diameter=12.0, nose_radius=0.8
    )
    t_grv = ToolSpec(
        id="t_grv", number=2, offset=2, name="Groove 3mm", category=ToolCategory.GROOVING, diameter=3.0, nose_radius=0.2
    )
    proj = ProjectSpec(
        name="LatheExemptionIsolation",
        machine_key="haas_sl30",
        postprocessor="haas",
        tools=[t_rough, t_grv],
        setups=[
            SetupSpec(
                id="s1",
                name="Turn",
                wcs=WorkpieceCoordinateSystem(code="G54", part_z_length=60.0, chuck_z_limit=-58.0),
                stock=StockSpec(kind=StockKind.CYLINDER, diameter=44.0, length=65.0),
                operations=[
                    OperationSpec(id="op_rough", name="OD Rough", kind=OperationKind.LATHE_OD_ROUGH, tool_id=t_rough.id),
                    OperationSpec(id="op_grv", name="Air Groove", kind=OperationKind.LATHE_OD_GROOVE, tool_id=t_grv.id),
                ],
            )
        ],
    )
    pid = svc.register_project(proj).project_id
    svc._projects[pid].part_id = part_id
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="Turn",
        program_number=2001,
        operations=[
            OperationToolpath(
                operation_id="op_rough",
                operation_name="OD Rough",
                operation_kind=OperationKind.LATHE_OD_ROUGH.value,
                tool_id=t_rough.id,
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=2.0),
                    # Gouges 8 mm radially inside R=20 shaft at X=12!
                    ToolpathBlock(motion=MotionType.LINEAR, x=12.0, z=2.0, feed=0.25),
                    ToolpathBlock(motion=MotionType.LINEAR, x=12.0, z=-45.0, feed=0.25),
                    ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=2.0),
                ],
            ),
            OperationToolpath(
                operation_id="op_grv",
                operation_name="Air Groove",
                operation_kind=OperationKind.LATHE_OD_GROOVE.value,
                tool_id=t_grv.id,
                tool_number=2,
                tool_offset=2,
                blocks=[
                    # Harmless air pass outside R=20 spanning the entire Z=[-50, 0] range
                    ToolpathBlock(motion=MotionType.RAPID, x=26.0, z=0.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=25.0, z=-50.0, feed=0.1),
                    ToolpathBlock(motion=MotionType.RAPID, x=26.0, z=2.0),
                ],
            ),
        ],
    )
    pp = svc.postprocess(pid, setup_id="s1")
    assert pp.release_gate == "FAIL"
    assert pp.setups[0].gcode_blocked is True

    # Deep mid-span LATHE_OD_GROOVE into solid un-grooved cylinder (no mid-span B-Rep vertices) must also FAIL
    pid_grv = svc.register_project(proj.model_copy(deep=True)).project_id
    svc._projects[pid_grv].part_id = part_id
    svc._projects[pid_grv].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="Turn",
        program_number=2002,
        operations=[
            OperationToolpath(
                operation_id="op_grv",
                operation_name="Deep Midspan Groove",
                operation_kind=OperationKind.LATHE_OD_GROOVE.value,
                tool_id=t_grv.id,
                tool_number=2,
                tool_offset=2,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=-28.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=4.0, z=-28.0, feed=0.08),
                    ToolpathBlock(motion=MotionType.LINEAR, x=4.0, z=-32.0, feed=0.08),
                    ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=-32.0),
                ],
            )
        ],
    )
    pp_grv = svc.postprocess(pid_grv, setup_id="s1")
    assert pp_grv.release_gate == "FAIL"
    assert pp_grv.setups[0].gcode_blocked is True

    # Spherical ball-stud turning (D14 stem + D16 sphere head) must preserve equator dome & G18 arc without gouge
    stem = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 7.0, 10.0).Shape()
    ball = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, 12.0), 8.0).Shape()
    stud = BRepAlgoAPI_Fuse(stem, ball).Shape()
    stud_p = _write_step(stud, tmp_path / "ball_stud.step")
    imp_stud = svc.import_part(stud_p)
    plan_stud = svc.plan_operations(imp_stud.part_id, machine_key="haas_sl30")
    svc.generate_toolpath(plan_stud.project_id)
    pp_stud = svc.postprocess(plan_stud.project_id)
    assert pp_stud.release_gate == "PASS", pp_stud.release_gate_reasons


def test_rust_bvh_giant_sloped_3d_triangle_midflute_and_flat_rim_gouges() -> None:
    """Rust TriangleBvh must catch mid-flute pierce and flat-endmill bottom-rim gouges on 200x200 mm sloped faces."""
    # 1) Giant 200 mm sloped face piercing mid-flute (Z=-10 at X=0) while tip stays at Z=-20
    bvh_mid = rsim.TriangleBvh(
        [-50.0, -100.0, -50.0, 50.0, -100.0, 30.0, 0.0, 100.0, -10.0],
        [0, 1, 2],
    )
    rep1 = json.loads(
        bvh_mid.check_mill_segments_gouge_json(
            [((-60.0, 0.0, -20.0), (60.0, 0.0, -20.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 5.0, 30.0, False)],
            0.05,
        )
    )
    assert rep1["gouge_count"] == 1
    assert rep1["max_gouge_mm"] >= 4.9

    # 2) Giant 200x200 mm sloped plane Z = 0.8 * X where flat endmill (R=6) tip center sits at (0, 0, +0.2)
    bvh_rim = rsim.TriangleBvh(
        [-100.0, -100.0, -80.0, 100.0, -100.0, 80.0, 100.0, 100.0, 80.0, -100.0, 100.0, -80.0],
        [0, 1, 2, 0, 2, 3],
    )
    rep2 = json.loads(
        bvh_rim.check_mill_segments_gouge_json(
            [((0.0, -20.0, 0.2), (0.0, 20.0, 0.2), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 6.0, 25.0, False)],
            0.05,
        )
    )
    assert rep2["gouge_count"] >= 1
    assert rep2["max_gouge_mm"] > 2.5


def test_modal_5axis_singularity_swiss_pickoff_boring_bar_entry_and_robots() -> None:
    """Regression checks for 5X modal A/B pole, Swiss pickoff order/M05, boring bar shank, entry safe_z, and robots."""
    # 1a) Modal A=60 deg omitted on next block with B=0.0 must NOT trigger false pole damping
    tilted_blocks = [
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=10.0, a=60.0, c=0.0, feed=500.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=5.0, y=0.0, z=10.0, b=0.0, c=175.0, feed=500.0),
    ]
    out_tilted, stats_tilted = apply_singularity_avoidance(
        tilted_blocks, singularity_cone_deg=3.0, max_c_step_deg=12.0
    )
    assert stats_tilted.singular_points_smoothed == 0
    assert out_tilted[1].c == pytest.approx(175.0)

    # 1b) Modal A=0.5 deg near pole omitted on C=175 flip block MUST damp C jump
    pole_blocks = [
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=10.0, a=0.5, c=0.0, feed=500.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=1.0, y=0.0, z=10.0, c=175.0, feed=500.0),
    ]
    out_pole, stats_pole = apply_singularity_avoidance(
        pole_blocks, singularity_cone_deg=3.0, max_c_step_deg=12.0
    )
    assert stats_pole.singular_points_smoothed == 1
    assert abs(float(out_pole[1].c)) <= 12.0 + 1e-6

    # 2) Swiss pickoff: parting off BEFORE CH2 clamps or with stopped spindle M05 must fail pickoff verification
    ch_early_cutoff = {
        "CH1": "\n".join(
            [
                "M03 S3000",
                "G00 X18.0 Z30.0",
                "G01 X-0.8 Z30.0 F80.0",  # Part-off happens BEFORE !L10 sync & CH2 clamp!
                "!L10",
                "M30",
            ]
        ),
        "CH2": "\n".join(
            [
                "G00 Z40.0",
                "!L10",
                "M200",
                "G01 Z25.0 F500.0",
                "M15",  # Sub-spindle clamps AFTER part was already dropped
                "M30",
            ]
        ),
    }
    sim_early = simulate_swiss_multichannel(ch_early_cutoff, dialect="citizen", bar_diameter_mm=16.0, part_length_mm=30.0)
    assert sim_early.sub_spindle_pickoff_verified is False

    ch_stopped_spindle = {
        "CH1": "\n".join(
            [
                "M03 S3000",
                "!L10",
                "!L20",
                "M05",  # Main spindle stopped before cutoff plunge!
                "G00 X18.0 Z30.0",
                "G01 X-0.8 Z30.0 F80.0",
                "M30",
            ]
        ),
        "CH2": "\n".join(
            [
                "!L10",
                "M200",
                "G01 Z25.0 F500.0",
                "M15",
                "!L20",
                "M30",
            ]
        ),
    }
    sim_m05 = simulate_swiss_multichannel(
        ch_stopped_spindle, dialect="citizen", bar_diameter_mm=16.0, part_length_mm=30.0
    )
    assert sim_m05.sub_spindle_pickoff_verified is False

    # 3) Boring bar D12 inside D10 pilot bore cannot bypass collision check by spoofing shank_diameter_mm=2.0
    boring_tool = ToolSpec(
        id="t_bb12", number=4, offset=4, name="Boring D12", category=ToolCategory.BORING, diameter=12.0, flute_length=40.0
    )
    op_bore = OperationSpec(
        id="op_id",
        name="ID Bore",
        kind=OperationKind.LATHE_ID_BORE,
        tool_id=boring_tool.id,
        params={
            "pilot_radius": 5.0,  # D10 pilot bore < D12 boring head!
            "target_radius": 8.0,
            "z_start": 0.0,
            "z_end": -25.0,
            "boring_bar_shank_diameter_mm": 2.0,
            "min_radial_clearance_mm": -50.0,
        },
    )
    setup_bore = SetupSpec(id="sb", name="Bore", stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=50.0))
    with pytest.raises(ValueError, match="BORING_BAR_COLLISION"):
        generate_id_bore_toolpath(op_bore, setup_bore, boring_tool)
    op_bore_non_strict = op_bore.model_copy(
        update={"params": {**op_bore.params, "strict_boring_clearance": False}}
    )
    tp_bore = generate_id_bore_toolpath(op_bore_non_strict, setup_bore, boring_tool)
    assert any("BORING_BAR_COLLISION" in w for w in tp_bore.warnings)

    # 4) Manual entry point must reject safe_z below cutting/workpiece clearance
    tp_mill = OperationToolpath(
        operation_id="op_ep",
        operation_name="Pocket",
        operation_kind="mill_2d_pocket",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=5.0, feed=300.0),
        ],
    )
    with pytest.raises(ValueError, match="Unsafe entry safe_z"):
        apply_entry_point_to_operation(
            tp_mill,
            EntryPointEditSpec(entry_x=2.0, entry_y=2.0, entry_z=5.0, safe_z=-10.0, lead_mode="helical"),
            min_safe_z=10.0,
        )

    # 5) All 5 robot postprocessors must reject tampered unreachable poses even when target_poses_digest=None + E1/E2
    poses_ok = [
        RobotPose(x=1100.0, y=0.0, z=600.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, e1_tilt_deg=15.0, e2_deg=30.0),
        RobotPose(x=1150.0, y=50.0, z=600.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, e1_tilt_deg=15.0, e2_deg=45.0),
    ]
    ext_cfg = ExternalAxesConfig(
        positioner_enabled=True, e1_tilt_min_deg=-90.0, e1_tilt_max_deg=90.0, e2_rotary_table_enabled=True
    )
    traj_no_digest = plan_robot_joint_trajectory("kuka_kr60_3", poses_ok, external_axes=ext_cfg).model_copy(
        update={"target_poses_digest": None}
    )
    tampered_poses = [
        poses_ok[0],
        RobotPose(x=9999.0, y=9999.0, z=600.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, e1_tilt_deg=15.0, e2_deg=45.0),
    ]
    for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        with pytest.raises(ValueError, match="does not match target"):
            postprocess_robot_trajectory("kuka_kr60_3", traj_no_digest, tampered_poses, dialect=dialect)
