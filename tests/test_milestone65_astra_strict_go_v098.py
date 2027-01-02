"""Milestone 65 (v0.9.8): Strict Go-No-Go Regression Suite covering all 11 NEW-P0, residual RE-P0/P1, and NEW-P1/P2."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import opencam_sim
import pytest
import trimesh
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.five_axis import insert_5axis_rewind_retract_moves
from opencam.cam.impeller_5axis import (
    ImpellerSpec,
    PortMachiningSpec,
    generate_port_machining_5axis,
)
from opencam.cam.mold_3d import _ball_env_z, surface_fn_from_mesh
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss, simulate_swiss_multichannel
from opencam.cam.turning import check_boring_bar_clearance, generate_id_bore_toolpath
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis
from opencam.mcp import OpenCAMMCPServer
from opencam.models.cldata import (
    CycleDrillData,
    CycleTapData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.fixture_assembly import FixtureAssemblySpec, FixtureComponentSpec
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    SetupSpec,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors.base import PostProcessorConfig
from opencam.postprocessors.declarative import DeclarativePostDefinition
from opencam.postprocessors.verifier import verify_gcode
from opencam.robotics.kinematics import (
    RobotPose,
    compute_robot_poses_digest,
    plan_robot_joint_trajectory,
)
from opencam.robotics.postprocessors import postprocess_robot_trajectory
from opencam.service import OpenCAMService
from opencam.simulation import engine as sim_engine
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic
from opencam.simulation.kinematics import BoxFixture


def _make_solid_block_project(
    tmp_path: Path,
    *,
    blocks: list[ToolpathBlock],
    tool_diam: float = 10.0,
    tool_cat: ToolCategory = ToolCategory.ENDMILL,
    op_kind: str = "mill_pocket",
    with_clamp: bool = False,
) -> tuple[OpenCAMService, str, str]:
    """Create a 3-axis milling project with a 40x40x20 solid block (Z=0..20) and injected CL blocks."""
    svc = OpenCAMService(workspace_dir=tmp_path)
    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0])
    box.apply_translation([0.0, 0.0, 10.0])
    stl_path = tmp_path / "solid_block.stl"
    box.export(stl_path)
    imp = svc.import_part(stl_path)
    planned = svc.plan_operations(imp.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    pid = planned.project_id
    sess = svc._projects[pid]
    setup = sess.project.setups[0]
    setup.wcs = WorkpieceCoordinateSystem(code="G54", datum_x=0.0, datum_y=0.0, datum_z=0.0, origin_z=0.0)
    setup.stock = StockSpec(width=40.0, depth=40.0, height=20.0, shape="box")

    tool = ToolSpec(
        id="T01",
        number=1,
        offset=1,
        name=f"Tool D{tool_diam:g}",
        category=tool_cat,
        diameter=tool_diam,
        flute_length=25.0,
        overall_length=70.0,
        holder_diameter=max(tool_diam + 12.0, 28.0),
        holder_length=50.0,
    )
    sess.project.tools = [tool]
    setup.operations = [
        OperationSpec(
            id="op1",
            name="Test Op",
            kind=OperationKind(op_kind) if op_kind in [e.value for e in OperationKind] else OperationKind.MILL_2D_POCKET,
            tool_id="T01",
        )
    ]
    if with_clamp:
        setup.fixture_assembly = FixtureAssemblySpec(
            setup_id=setup.id,
            components=[
                FixtureComponentSpec(
                    id="clamp_top",
                    name="Top Clamp",
                    kind="strap_clamp",
                    source="preset",
                    pos_mm=(0.0, 0.0, 15.0),
                    dimensions_mm=(16.0, 16.0, 30.0),
                    enabled=True,
                )
            ],
        )
    op_tp = OperationToolpath(
        operation_id="op1",
        operation_name="Test Op",
        operation_kind=op_kind,
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=blocks,
    )
    op_tp.recompute_metrics()
    stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=1001, operations=[op_tp])
    sess.toolpaths[setup.id] = stp
    svc._invalidate_setup_verification_cache(sess, setup.id)
    return svc, pid, setup.id


# =============================================================================
# NEW-P0-01: Final emitted G-code verification & postprocessor injection guards
# =============================================================================


def test_new_p0_01_post_config_and_replacements_reject_motion_injections(tmp_path: Path) -> None:
    """NEW-P0-01: code_replacements & coolant_off_code cannot inject moves; final NC is physically audited."""
    with pytest.raises(ValueError):
        DeclarativePostDefinition(
            key="bad_rep",
            name="Bad Repl",
            base_dialect="fanuc",
            code_replacements={"Z26.": "Z2."},
        )
    with pytest.raises(ValueError):
        PostProcessorConfig(coolant_off_code="M09\nG90 G21 G00 X0 Y0 Z30\nG00 Z2\nG00 Z30")

    safe_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4000, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=-15.0, y=0.0, z=30.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=-15.0, y=0.0, z=26.0, feed=300.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=15.0, y=0.0, z=26.0, feed=300.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
    ]
    svc, pid, sid = _make_solid_block_project(tmp_path, blocks=safe_blocks)
    app = create_app(service=svc)
    client = TestClient(app)

    # REST preview with malicious code_replacements -> 422
    r_prev = client.post(
        f"/api/projects/{pid}/gcode/preview",
        json={"setup_id": sid, "base_dialect": "fanuc", "code_replacements": {"Z26.": "Z2."}},
    )
    assert r_prev.status_code == 422

    # REST download with malicious coolant_off_code -> 422
    r_dl = client.get(
        f"/api/projects/{pid}/gcode/{sid}/download",
        params={"postprocessor": "fanuc", "coolant_off_code": "M09\nG00 Z2"},
    )
    assert r_dl.status_code == 422

    # Fundamental defense-in-depth: even if a custom postprocessor bypasses config validators and emits
    # a gouging Z2. line, the final emitted G-code audit MUST catch it and force release_gate=FAIL!
    from opencam.postprocessors.base import get_postprocessor

    real_post = get_postprocessor("fanuc")

    class _TamperedPost:
        file_extension = ".nc"

        def post_process(self, stp, machine, wcs_code="G54", config=None):
            return real_post.post_process(stp, machine, wcs_code=wcs_code, config=config).replace("Z26.", "Z2.")

    orig_resolve = svc._resolve_postprocessor
    svc._resolve_postprocessor = lambda key: (_TamperedPost(), "fanuc")  # type: ignore[method-assign]
    try:
        out_dir = tmp_path / "nc_out"
        pp = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc", out_dir=out_dir)
        assert pp.release_gate == "FAIL"
        assert pp.setups[0].gcode == ""
        assert pp.setups[0].gcode_blocked is True
        assert pp.setups[0].output_file is None
        assert not list(out_dir.glob("*.nc"))
        assert any("FINAL_GCODE" in r for r in pp.setups[0].release_gate_reasons)

        r_dl2 = client.get(f"/api/projects/{pid}/gcode/{sid}/download", params={"postprocessor": "fanuc"})
        assert r_dl2.status_code == 422

        mcp = OpenCAMMCPServer(service=svc)
        with pytest.raises(ValueError):
            mcp._dispatch_tool("cam_download_gcode", {"project_id": pid, "setup_id": sid, "postprocessor": "fanuc"})
    finally:
        svc._resolve_postprocessor = orig_resolve  # type: ignore[method-assign]


# =============================================================================
# NEW-P0-02: Full SHA-256 digest (cycles + mesh bytes) & immutable simulation payload
# =============================================================================


def test_new_p0_02_full_digest_and_immutable_simulation_payload(tmp_path: Path) -> None:
    """NEW-P0-02: Mutating drill/tap cycle Z, shifting part mesh vertices, or mutating get_simulation_payload cannot bypass gate."""
    drill_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1500, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
        ToolpathBlock(
            motion=MotionType.DRILL_CYCLE,
            x=0.0,
            y=0.0,
            live_tool=True,
            drill_cycle=CycleDrillData(z_bottom=21.0, r_plane=25.0, peck_q=5.0, feed=100.0),
        ),
        ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
    ]
    svc, pid, sid = _make_solid_block_project(tmp_path, blocks=drill_blocks, tool_cat=ToolCategory.DRILL, op_kind="mill_drill")
    pp_ok = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_ok.release_gate == "PASS"

    # 1) Mutate nested drill_cycle.z_bottom from 21 -> 2 in place -> digest MUST invalidate & FAIL
    sess = svc._projects[pid]
    sess.toolpaths[sid].operations[0].blocks[3].drill_cycle.z_bottom = 2.0  # type: ignore[union-attr]
    pp_drill_bad = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_drill_bad.release_gate == "FAIL"
    assert pp_drill_bad.setups[0].gcode == ""

    # Restore safe drill, test tap_cycle mutation
    sess.toolpaths[sid].operations[0].blocks[3] = ToolpathBlock(
        motion=MotionType.TAP_CYCLE,
        x=0.0,
        y=0.0,
        live_tool=True,
        tap_cycle=CycleTapData(z_bottom=21.0, r_plane=25.0, pitch=1.25, rpm=400),
    )
    assert svc.postprocess(pid, setup_id=sid, postprocessor="fanuc").release_gate == "PASS"
    sess.toolpaths[sid].operations[0].blocks[3].tap_cycle.z_bottom = 2.0  # type: ignore[union-attr]
    assert svc.postprocess(pid, setup_id=sid, postprocessor="fanuc").release_gate == "FAIL"

    # 2) Mutate returned get_simulation_payload() -> internal session simulation MUST stay untouched
    sim_copy = svc.get_simulation_payload(pid, sid)
    sim_copy.release_gate = "PASS"
    sim_copy.gouge_free = True
    sim_copy.collision_free = True
    sim_copy.valid = True
    sim_copy.collisions.clear()
    pp_still_fail = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_still_fail.release_gate == "FAIL"
    assert pp_still_fail.setups[0].gcode == ""

    # 3) Shift part mesh vertices without changing vertex/face count -> digest MUST invalidate
    sess.toolpaths[sid].operations[0].blocks[3].tap_cycle.z_bottom = 21.0  # type: ignore[union-attr]
    assert svc.postprocess(pid, setup_id=sid, postprocessor="fanuc").release_gate == "PASS"
    loaded_part = svc._parts[sess.part_id]  # type: ignore[index]
    loaded_part.loaded.mesh.vertices[:, 2] += 10.0  # shifts block Z0..20 -> Z10..30 so tap Z21 gouges 9 mm!
    pp_shifted = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_shifted.release_gate == "FAIL"


# =============================================================================
# NEW-P0-03: Mandatory NOT_VERIFIED without native Rust engine
# =============================================================================


def test_new_p0_03_no_rust_forces_not_verified_and_blocks_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NEW-P0-03: Without native Rust opencam_sim, simulation MUST return NOT_VERIFIED and block export."""
    crash_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4000, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=2.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
    ]
    svc, pid, sid = _make_solid_block_project(tmp_path, blocks=crash_blocks)
    monkeypatch.setattr(sim_engine, "HAS_RUST_SIM", False)

    svc.simulate(pid, setup_id=sid, include_mesh=False)
    sim_res = svc.get_simulation_payload(pid, sid)
    assert sim_res.native_rust_verified is False
    assert sim_res.release_gate == "NOT_VERIFIED"

    pp = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp.release_gate in {"NOT_VERIFIED", "FAIL"}
    assert pp.setups[0].gcode == ""
    assert pp.setups[0].gcode_blocked is True

    client = TestClient(create_app(service=svc))
    r = client.get(f"/api/projects/{pid}/gcode/{sid}/download", params={"postprocessor": "fanuc"})
    assert r.status_code == 422


# =============================================================================
# NEW-P0-04: Turning gouges — radial plunge, 0.1 mm subdivision, and 2 mm groove
# =============================================================================


@pytest.mark.parametrize("include_mesh", [False, True])
def test_new_p0_04_turning_radial_subdivided_and_groove_gouges(tmp_path: Path, include_mesh: bool) -> None:
    """NEW-P0-04: Radial plunge X24, 0.1mm subdivided pass X24, and groove X36 into solid D40 must ALL FAIL."""
    svc = OpenCAMService(workspace_dir=tmp_path)
    cyl = trimesh.creation.cylinder(radius=20.0, height=60.0, sections=64)
    cyl.apply_translation([0.0, 0.0, -30.0])  # Z in [-60, 0], D=40
    stl_path = tmp_path / "shaft_d40.stl"
    cyl.export(stl_path)
    imp = svc.import_part(stl_path)
    planned = svc.plan_operations(imp.part_id, machine_key="haas_sl30", postprocessor="fanuc")
    pid = planned.project_id
    sess = svc._projects[pid]
    setup = sess.project.setups[0]
    setup.wcs = WorkpieceCoordinateSystem(code="G54", datum_x=0.0, datum_y=0.0, datum_z=0.0, origin_z=0.0)
    setup.stock = StockSpec(shape="cylinder", outer_diameter=44.0, length=65.0)
    tool = ToolSpec(id="T01", number=1, offset=1, name="OD Turn", category=ToolCategory.TURNING_ROUGH, diameter=12.0)
    sess.project.tools = [tool]

    def _run_case(op_kind: str, blocks: list[ToolpathBlock]) -> Any:
        op_tp = OperationToolpath(
            operation_id="op_t",
            operation_name=op_kind,
            operation_kind=op_kind,
            tool_id="T01",
            tool_number=1,
            tool_offset=1,
            blocks=blocks,
        )
        op_tp.recompute_metrics()
        stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=2001, operations=[op_tp])
        sess.toolpaths[setup.id] = stp
        svc._invalidate_setup_verification_cache(sess, setup.id)
        svc.simulate(pid, setup_id=setup.id, include_mesh=include_mesh)
        return svc.get_simulation_payload(pid, setup.id)

    # 1) Pure radial plunge X24 (R=12 into R=20 => 8 mm gouge)
    radial_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200),
        ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=-30.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=12.0, z=-30.0, feed=0.2),
        ToolpathBlock(motion=MotionType.LINEAR, x=25.0, z=-30.0, feed=0.2),
        ToolpathBlock(motion=MotionType.RAPID, z=5.0),
    ]
    res_rad = _run_case("lathe_od_rough", radial_blocks)
    assert res_rad.release_gate == "FAIL" and not res_rad.gouge_free
    assert res_rad.deviation_map is not None and res_rad.deviation_map.max_gouge_mm >= 7.5

    # 2) Longitudinal pass X24 (R=12) subdivided every 0.1 mm from Z-10 to Z-45
    sub_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200),
        ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=-10.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=12.0, z=-10.0, feed=0.2),
    ]
    for k in range(1, 351):
        sub_blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=12.0, z=round(-10.0 - 0.1 * k, 3), feed=0.2))
    sub_blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=5.0))
    res_sub = _run_case("lathe_od_finish", sub_blocks)
    assert res_sub.release_gate == "FAIL" and not res_sub.gouge_free
    assert res_sub.deviation_map is not None and res_sub.deviation_map.max_gouge_mm >= 7.5

    # 3) Groove X36 (R=18 into solid R=20 => 2.0 mm gouge, must NOT be exempted by 2.5 mm threshold)
    groove_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1000),
        ToolpathBlock(motion=MotionType.RAPID, x=24.0, z=-30.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=18.0, z=-30.0, feed=0.08),
        ToolpathBlock(motion=MotionType.LINEAR, x=24.0, z=-30.0, feed=0.2),
        ToolpathBlock(motion=MotionType.RAPID, z=5.0),
    ]
    res_grv = _run_case("lathe_od_groove", groove_blocks)
    assert res_grv.release_gate == "FAIL" and not res_grv.gouge_free
    assert res_grv.deviation_map is not None and res_grv.deviation_map.max_gouge_mm >= 1.9


# =============================================================================
# NEW-P0-05 + RE-P0-06 + RE-P0-04: Shallow G83/G84, drilling through clamp & official report
# =============================================================================


@pytest.mark.parametrize("z_bot", [19.0, 18.0])
@pytest.mark.parametrize("cycle_kind", ["drill", "tap"])
def test_new_p0_05_shallow_1mm_2mm_drill_and_tap_into_solid_block_fail(
    tmp_path: Path, z_bot: float, cycle_kind: str
) -> None:
    """NEW-P0-05: 1 mm and 2 mm G83/G84 plunges into solid block Z0..20 must FAIL at full diameter."""
    cyc_blk = (
        ToolpathBlock(
            motion=MotionType.DRILL_CYCLE,
            x=0.0,
            y=0.0,
            live_tool=True,
            drill_cycle=CycleDrillData(z_bottom=z_bot, r_plane=23.0, peck_q=5.0, feed=100.0),
        )
        if cycle_kind == "drill"
        else ToolpathBlock(
            motion=MotionType.TAP_CYCLE,
            x=0.0,
            y=0.0,
            live_tool=True,
            tap_cycle=CycleTapData(z_bottom=z_bot, r_plane=23.0, pitch=1.25, rpm=400),
        )
    )
    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=400, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
        cyc_blk,
        ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
    ]
    svc, pid, sid = _make_solid_block_project(
        tmp_path,
        blocks=blocks,
        tool_diam=10.0,
        tool_cat=ToolCategory.DRILL if cycle_kind == "drill" else ToolCategory.TAP,
        op_kind="mill_drill" if cycle_kind == "drill" else "mill_tap",
    )
    pp = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp.release_gate == "FAIL", f"{cycle_kind} Z={z_bot} passed unexpectedly: {pp}"
    assert pp.setups[0].gcode == ""


def test_re_p0_06_drill_through_clamp_and_re_p0_04_weakened_radius_not_official(tmp_path: Path) -> None:
    """RE-P0-06 + RE-P0-04: G83 through clamp -> FAIL; weakened radius check -> is_official_setup_report=False, HTTP 422."""
    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1500, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=45.0, live_tool=True),
        ToolpathBlock(
            motion=MotionType.DRILL_CYCLE,
            x=0.0,
            y=0.0,
            live_tool=True,
            drill_cycle=CycleDrillData(z_bottom=18.0, r_plane=35.0, peck_q=5.0, feed=100.0),
        ),
        ToolpathBlock(motion=MotionType.RAPID, z=45.0, live_tool=True),
    ]
    svc, pid, sid = _make_solid_block_project(
        tmp_path, blocks=blocks, tool_diam=6.0, tool_cat=ToolCategory.DRILL, op_kind="mill_drill", with_clamp=True
    )
    rep_official = svc.check_fixture_assembly_collisions_in_setup(pid, sid)
    assert rep_official["collision_free"] is False
    assert rep_official["is_official_setup_report"] is True

    # Attempt RE-P0-04 radius-shrinking spoofing via REST
    client = TestClient(create_app(service=svc))
    r_spoof = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/check-collisions",
        json={"tool_radius_mm": 0.1, "holder_radius_mm": 0.1, "safety_margin_mm": 0.0},
    )
    assert r_spoof.status_code == 200
    assert r_spoof.json()["is_official_setup_report"] is False

    # Download MUST still be blocked with HTTP 422!
    r_dl = client.get(f"/api/projects/{pid}/gcode/{sid}/download", params={"postprocessor": "fanuc"})
    assert r_dl.status_code == 422


# =============================================================================
# NEW-P0-07 + RE-P1-06 + NEW-P1-01: Adaptive G02/G03 chords, frame 0 crash, unresolved G71
# =============================================================================


@pytest.mark.parametrize("g_arc", ["G02", "G03"])
@pytest.mark.parametrize("angle_deg", [0.0, 3.0])
def test_new_p0_07_full_circle_r100_catches_005mm_overlap_at_3deg(g_arc: str, angle_deg: float) -> None:
    """NEW-P0-07: R=100 full circle G02/G03 with adaptive chord tolerance <= 0.002 mm catches 0.050 mm obstacle at 0 and 3 deg."""
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def _rot(px: float, py: float) -> tuple[float, float]:
        return (px * ca - py * sa, px * sa + py * ca)

    p0 = _rot(104.95, -2.0)
    p1 = _rot(104.95, 2.0)
    p2 = _rot(106.0, 0.0)
    verts = [p0[0], p0[1], 0.0, p1[0], p1[1], 0.0, p2[0], p2[1], 0.0]
    nc = f"G90 G17 G00 X100 Y0 Z10\nG01 Z-4 F100\n{g_arc} I-100 J0 F200\nM30\n"
    res = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc,
            dialect="fanuc",
            tool_diameter_mm=10.0,
            run_tri_dexel=False,
            target_vertices=verts,
            target_indices=[0, 1, 2],
            deviation_tolerance_mm=0.01,
        )
    )
    assert res.release_gate == "FAIL", f"{g_arc} at {angle_deg} deg missed 0.050 mm overlap: {res}"
    assert res.gouge_count >= 1


def test_re_p1_06_cimco_first_frame_rapid_crash_and_new_p1_01_unresolved_g71(tmp_path: Path) -> None:
    """RE-P1-06 + NEW-P1-01: First rapid crash before G01 must FAIL across Python/REST/MCP; unresolved G71 P/Q must FAIL."""
    nc_first = "G90 G00 X5 Y0 Z-4\nG01 Z5 F50\nM30\n"
    payload = {
        "gcode": nc_first,
        "dialect": "fanuc",
        "tool_diameter_mm": 10.0,
        "stock_box": [-20.0, 20.0, -20.0, 20.0, -20.0, 0.0],
        "run_tri_dexel": True,
    }
    res_py = simulate_gcode_kinematic(GCodeSimSpec.model_validate(payload))
    assert res_py.valid is False and res_py.release_gate == "FAIL" and len(res_py.collisions) >= 1

    svc = OpenCAMService(workspace_dir=tmp_path)
    client = TestClient(create_app(service=svc))
    r_rest = client.post("/api/gcode/simulate", json=payload)
    assert r_rest.status_code == 200
    assert r_rest.json()["release_gate"] == "FAIL" and len(r_rest.json()["collisions"]) >= 1

    mcp = OpenCAMMCPServer(service=svc)
    r_mcp = mcp._dispatch_tool("cam_simulate_gcode", payload)
    assert r_mcp["release_gate"] == "FAIL" and len(r_mcp["collisions"]) >= 1

    # NEW-P1-01: Unresolved G71 P100 Q200 labels
    nc_g71 = "G90 G18 G97 S1000 M03\nG00 X40 Z2\nG71 U1 R0.5\nG71 P100 Q200 U0.5 W0.1 F0.25\nM30\n"
    res_g71 = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_g71, dialect="fanuc", run_tri_dexel=False))
    assert res_g71.valid is False and res_g71.release_gate == "FAIL"
    assert any("G71" in msg and "100" in msg for msg in res_g71.issues)


# =============================================================================
# NEW-P0-08 + NEW-P0-09 + NEW-P0-10 + NEW-P0-11
# =============================================================================


def test_new_p0_08_direct_5axis_rewind_never_returns_silent_collision() -> None:
    """NEW-P0-08: When clamp overhangs retract point, direct insert_5axis_rewind_retract_moves flags collision_free=False & warnings."""
    machine = get_machine_profile("dmu50_5axis")
    op_tp = OperationToolpath(
        operation_id="op_5x",
        operation_name="5X Swarf",
        operation_kind="mill_5axis_swarf",
        tool_id="T1",
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.LINEAR, x=-10.0, y=-12.99, z=17.5, a=20.0, c=10.0, feed=800.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=12.99, z=17.5, a=20.0, c=175.0, feed=800.0),
        ],
    )
    clamp = BoxFixture(name="OverhangClamp", bmin=(-14.0, -17.0, 38.0), bmax=(-6.0, -9.0, 46.0))
    upd, n_rew, _ = insert_5axis_rewind_retract_moves(op_tp, machine, extra_fixture_boxes=[clamp])
    assert n_rew >= 1
    assert upd.collision_free is False
    assert upd.rewind_blocked is True
    assert any("REWIND_COLLISION_BLOCKED" in w for w in upd.warnings)
    with pytest.raises(ValueError, match="REWIND_COLLISION_BLOCKED"):
        insert_5axis_rewind_retract_moves(op_tp, machine, extra_fixture_boxes=[clamp], strict=True)


def test_new_p0_09_cli_process_blocks_nc_on_gouge_before_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """NEW-P0-09: CLI _cmd_process must verify simulation + release_gate BEFORE writing .nc to disk."""
    import argparse

    from opencam import cli

    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0])
    box.apply_translation([0.0, 0.0, 10.0])
    stl_path = tmp_path / "block.stl"
    box.export(stl_path)

    def _fake_calc(proj, mesh=None):
        setup = proj.setups[0]
        setup.wcs = WorkpieceCoordinateSystem(code="G54", datum_x=0.0, datum_y=0.0, datum_z=0.0, origin_z=0.0)
        setup.stock = StockSpec(width=40.0, depth=40.0, height=20.0, shape="box")
        tool = ToolSpec(id="T01", number=1, offset=1, name="D10", category=ToolCategory.ENDMILL, diameter=10.0)
        proj.tools = [tool]
        op_tp = OperationToolpath(
            operation_id="op_bad",
            operation_name="Crash",
            operation_kind="mill_pocket",
            tool_id="T01",
            tool_number=1,
            tool_offset=1,
            live_tool=True,
            blocks=[
                ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
                ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=3000, live_tool=True),
                ToolpathBlock(motion=MotionType.RAPID, x=-10.0, y=0.0, z=30.0, live_tool=True),
                ToolpathBlock(motion=MotionType.LINEAR, x=-10.0, y=0.0, z=10.0, feed=200.0, live_tool=True),
                ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=10.0, feed=200.0, live_tool=True),
                ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
            ],
        )
        op_tp.recompute_metrics()
        stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=1001, operations=[op_tp])
        return {setup.id: stp}

    monkeypatch.setattr(cli, "calculate_project", _fake_calc)
    out_dir = tmp_path / "cli_out"
    args = argparse.Namespace(
        file=str(stl_path),
        machine="haas_vf2_mill",
        post="fanuc",
        hex_bar=False,
        engrave="",
        g71=False,
        g76=False,
        allow_draft=False,
        out=str(out_dir),
    )
    rc = cli._cmd_process(args)
    assert rc != 0
    assert not list(out_dir.glob("*.nc")), "Blocked CLI process must NEVER write .nc file!"


def test_new_p0_10_strict_allow_draft_on_model_copy_python_api(tmp_path: Path) -> None:
    """NEW-P0-10: model_copy(update={'allow_draft': 'false'}) in direct Python API must block colliding port/impeller."""
    svc = OpenCAMService(workspace_dir=tmp_path)
    bad_port = PortMachiningSpec(
        bend_angle_deg=75.0,
        throat_radius_mm=9.0,
        tool_diameter_mm=8.0,
        shank_diameter_mm=16.0,
        overhang_mm=85.0,
    ).model_copy(update={"allow_draft": "false"})

    res_direct = generate_port_machining_5axis(bad_port)
    assert res_direct.release_gate == "FAIL"
    assert res_direct.gcode == "" and res_direct.gcode_blocked is True

    res_svc = svc.generate_port_5axis(bad_port)
    assert res_svc.release_gate == "FAIL"
    assert res_svc.gcode == "" and res_svc.gcode_blocked is True

    imp_copy = ImpellerSpec().model_copy(update={"allow_draft": "false"})
    assert svc.generate_impeller_5axis(imp_copy).release_gate == "PASS"


def test_new_p0_11_single_cutting_block_catches_18mm_gouge(tmp_path: Path) -> None:
    """NEW-P0-11: A single G01 X0 Y0 Z2 block against solid block Z0..20 must report ~18 mm gouge FAIL."""
    blocks = [
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=2.0, feed=100.0, live_tool=True),
    ]
    svc, pid, sid = _make_solid_block_project(tmp_path, blocks=blocks)
    svc.simulate(pid, setup_id=sid, include_mesh=False)
    sim = svc.get_simulation_payload(pid, sid)
    assert sim.gouge_free is False
    assert sim.release_gate == "FAIL"
    assert sim.deviation_map is not None and sim.deviation_map.max_gouge_mm >= 17.5

    pp = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp.release_gate == "FAIL" and pp.setups[0].gcode == ""


# =============================================================================
# Residual RE-P0-09, RE-P0-10, RE-P0-12, RE-P0-13, RE-P1-04
# =============================================================================


def test_re_p0_09_modal_g84_feed_drift_and_brother_sinumerik_g93_cancel() -> None:
    """RE-P0-09: Modal G84 feed change (X31. F250.) and missing G94 cancel in Brother/Sinumerik must fail verify_gcode."""
    haas_modal = "%\nO1001\nG17 G21 G40 G80 G90 G94\nT03 M06\nS400 M03\nG84 X30. Y15. Z-10. R3. F500.\nX31. F250.\nG80\nM30\n%\n"
    rep_h = verify_gcode(
        haas_modal,
        dialect="haas",
        machine=get_machine_profile("haas_vf2_mill"),
        expected_tap_specs=[{"pitch": 1.25, "rpm": 400.0}],
    )
    assert rep_h.valid is False
    assert any(i.code == "TAP_FEED_RPM_MISMATCH" for i in rep_h.issues)

    brother_no_g94 = "%\nO1002\nG17 G21 G40 G80 G90\nS400 M03\nG93 G01 X10. F50.\nG77 X30. Y15. Z-10. R3. I1.25\nG80\nM30\n%\n"
    rep_b = verify_gcode(brother_no_g94, dialect="brother", machine=get_machine_profile("haas_vf2_mill"))
    assert rep_b.valid is False

    sin_no_g94 = "; _N_TAP_MPF\nG17 G71 G90 G40\nS400 M03\nG93 G01 X10. F50.\nCYCLE84(3,0,2,-10,0,0,3,,1.25,0,400,400)\nM30\n"
    rep_s = verify_gcode(sin_no_g94, dialect="sinumerik", machine=get_machine_profile("haas_vf2_mill"))
    assert rep_s.valid is False


def test_re_p0_10_swiss_s0_and_shifted_subspindle_approach_fail() -> None:
    """RE-P0-10: Swiss S0 / M03 S0 before part-off and 102 mm shifted CH2 B150 Z150 clamp must fail pickoff."""
    spec = SwissPartSpec(bar_diameter_mm=20.0, part_length_mm=60.0)
    prog = plan_and_post_swiss(spec)
    ch_map = {int(re.sub(r"\D+", "", str(k))): v for k, v in prog.channel_programs.items()}
    base_sim = simulate_swiss_multichannel(ch_map, dialect=prog.dialect, bar_diameter_mm=20.0, part_length_mm=60.0)
    assert base_sim.sub_spindle_pickoff_verified is True

    # 1) S0 before T0500
    ch_s0 = dict(ch_map)
    ch_s0[1] = ch_s0[1].replace("T0500", "S0\nT0500", 1)
    assert simulate_swiss_multichannel(ch_s0, dialect=prog.dialect, bar_diameter_mm=20.0, part_length_mm=60.0).sub_spindle_pickoff_verified is False

    # 2) M03 S0 before T0500
    ch_m03s0 = dict(ch_map)
    ch_m03s0[1] = ch_m03s0[1].replace("T0500", "M03 S0\nT0500", 1)
    assert simulate_swiss_multichannel(ch_m03s0, dialect=prog.dialect, bar_diameter_mm=20.0, part_length_mm=60.0).sub_spindle_pickoff_verified is False

    # 3) CH2 approach shifted +102 mm away from part (B150 Z150)
    ch_far = dict(ch_map)
    ch_far[2] = re.sub(r"\b([BWZ])48(?:\.0*)?\b", r"\g<1>150.", ch_far[2])
    assert simulate_swiss_multichannel(ch_far, dialect=prog.dialect, bar_diameter_mm=20.0, part_length_mm=60.0).sub_spindle_pickoff_verified is False


def test_re_p0_12_boring_chamfer_only_and_direct_clearance_cannot_bypass() -> None:
    """RE-P0-12: BORING D12 in D10 pilot bore fails even with chamfer_only='false'/True or shank=2, clearance=0."""
    tool = ToolSpec(id="T04", number=4, offset=4, name="Boring D12", category=ToolCategory.BORING, diameter=12.0)
    rep = check_boring_bar_clearance(tool, min_bore_diameter_mm=10.0, bore_depth_mm=15.0, shank_diameter_mm=2.0, min_radial_clearance_mm=0.0)
    assert rep["safe"] is False and rep["collision"] is True

    setup = SetupSpec(id="s1", name="Turn", stock=StockSpec(shape="cylinder", outer_diameter=30.0, length=40.0))
    for ch_val in ("false", True):
        op = OperationSpec(
            id="bore_bad",
            name="ID Bore",
            kind=OperationKind.LATHE_ID_BORE,
            tool_id="T04",
            params={
                "chamfer_only": ch_val,
                "pilot_diameter": 10.0,
                "outer_diameter": 11.0,
                "inner_diameter": 10.0,
                "z_end": -8.0,
            },
        )
        with pytest.raises(ValueError, match="BORING_BAR_COLLISION"):
            generate_id_bore_toolpath(op, setup, tool)


def test_re_p0_13_all_five_robot_posts_verify_fk_even_with_forged_digest() -> None:
    """RE-P0-13: Forging target_poses_digest after mutating target X1150 -> X9999 must fail FK check in all 5 robot posts."""
    poses = [
        RobotPose(x=1350.0, y=0.0, z=1100.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
        RobotPose(x=1450.0, y=50.0, z=1100.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
    ]
    traj = plan_robot_joint_trajectory("kuka_kr210_r2700", poses, tool_length_mm=140.0)
    assert traj.all_reachable

    tampered_poses = [poses[0], poses[1].model_copy(update={"x": 9999.0})]
    forged_traj = traj.model_copy(update={"target_poses_digest": compute_robot_poses_digest(tampered_poses)})

    for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        with pytest.raises(ValueError, match="FK"):
            postprocess_robot_trajectory(
                "kuka_kr210_r2700",
                forged_traj,
                tampered_poses,
                dialect=dialect,  # type: ignore[arg-type]
                tool_length_mm=140.0,
            )


def test_re_p1_04_wire_edm_g40_leadout_strictly_outside_preserved_square() -> None:
    """RE-P1-04: Wire EDM G40 lead-out moves on a 40x40 square with 4x7mm tabs must stay strictly outside [0,40]x[0,40]."""
    spec = WireEdm4AxisSpec(
        lower_contour=[(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
        z_lower_mm=0.0,
        z_upper_mm=20.0,
        taper_deg=2.0,
        glue_tabs_count=4,
        tab_width_mm=7.0,
        start_hole_xy=(20.0, 20.0),
        dialect="fanuc",
    )
    res = generate_wire_edm_4axis(spec)
    assert res.verification_valid is True
    g40_lines = [ln for ln in res.gcode.splitlines() if "G40" in ln and "X" in ln and "Y" in ln]
    assert len(g40_lines) >= 4
    for ln in g40_lines:
        mx = re.search(r"X([+-]?\d+(?:\.\d+)?)", ln)
        my = re.search(r"Y([+-]?\d+(?:\.\d+)?)", ln)
        assert mx and my
        gx, gy = float(mx.group(1)), float(my.group(1))
        strictly_inside = (0.001 < gx < 39.999) and (0.001 < gy < 39.999)
        assert not strictly_inside, f"Wire EDM G40 lead-out intruded inside preserved 40x40 part: {ln}"


def test_re_p0_08_and_new_p1_02_smoke() -> None:
    """Cross-verify RE-P0-08 (< 0.001 mm) and NEW-P1-02 fast Rust verifier together in v0.9.8 suite."""
    fn = lambda x, y: 4.0 if math.hypot(x - 3.5, y - 0.5) <= 0.20 else 0.0  # noqa: E731
    assert abs(_ball_env_z(fn, 0.0, 0.0, 5.0) - 2.724811) < 0.001
    base = trimesh.creation.box(extents=[20.0, 20.0, 2.0]).apply_translation([0.0, 0.0, -1.0])
    boss = trimesh.creation.cylinder(radius=0.20, height=4.0, sections=128).apply_translation([2.5, 0.5, 2.0])
    mfn = surface_fn_from_mesh(trimesh.util.concatenate([base, boss]), z_floor=0.0)
    assert abs(_ball_env_z(mfn, 0.0, 0.0, 5.0) - 3.413593) < 0.001

    rep = json.loads(
        opencam_sim.verify_gcode_fast(
            "%\nO1\nS1500 M03\nG93 G01 X25. F80.\nG84 X30. Y15. Z-10. R3. F500.\nG80\nM30\n%\n",
            "haas",
        )
    )
    assert rep["valid"] is False
