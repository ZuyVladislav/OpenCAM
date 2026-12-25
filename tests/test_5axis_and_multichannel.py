"""Tests for 5-axis (3+2 indexed, continuous RTCP surface & swarf) and multi-channel (2-turret + sub-spindle) CAM."""

from __future__ import annotations

import pytest

from opencam.cam.auto_process import build_auto_project
from opencam.cam.engine import calculate_setup
from opencam.cam.five_axis import solve_5axis_ik, split_setup_by_channel
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.generator import generate_pocket_plate_step
from opencam.geometry.loader import load_part
from opencam.models.machines import MachineKind, get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import default_mill_tool_library, default_turnmill_tool_library
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation.engine import simulate_setup


def test_5axis_ik_kinematics_and_singularity():
    # Vertical tool axis -> singularity guard preserves previous C
    a, b, c = solve_5axis_ik((0.0, 0.0, 1.0), kinematics="AC_TABLE", prev_c=42.5)
    assert a == 0.0
    assert b is None
    assert c == pytest.approx(42.5, abs=1e-3)

    # 30-degree tilt on AC table
    a2, b2, c2 = solve_5axis_ik((0.0, -0.5, 0.8660254), kinematics="AC_TABLE", prev_c=0.0)
    assert a2 == pytest.approx(30.0, abs=0.05)
    assert b2 is None
    assert abs(c2) < 0.1

    # Continuous C-axis unwrapping across +/-180 deg branch cut
    _, _, c_prev = solve_5axis_ik((-0.1, 0.5, 0.86), kinematics="AC_TABLE", prev_c=175.0)
    _, _, c_next = solve_5axis_ik((0.1, 0.5, 0.86), kinematics="AC_TABLE", prev_c=c_prev)
    assert abs(c_next - c_prev) < 40.0

    # BC table kinematics
    a_bc, b_bc, _ = solve_5axis_ik((0.5, 0.0, 0.8660254), kinematics="BC_TABLE", prev_c=0.0)
    assert a_bc is None
    assert b_bc == pytest.approx(30.0, abs=0.05)

    # Turn-Mill B-head
    a_tm, b_tm, _ = solve_5axis_ik((0.5, 0.0, 0.8660254), kinematics="B_HEAD_TURNMILL", prev_c=0.0)
    assert a_tm is None
    assert b_tm == pytest.approx(30.0, abs=0.05)


@pytest.mark.parametrize(
    ("machine_key", "dialect", "expected_rtcp", "expected_tilted"),
    [
        ("dmu50_5axis", "sinumerik", "TRAORI", "CYCLE800"),
        ("haas_umc750_5axis", "haas", "G234", "G68.2"),
        ("haas_umc750_5axis", "fanuc", "G43.4", "G68.2"),
    ],
)
def test_5axis_3plus2_surface_and_swarf_pipeline(
    machine_key: str,
    dialect: str,
    expected_rtcp: str,
    expected_tilted: str,
):
    machine = get_machine_profile(machine_key)
    assert machine.kind == MachineKind.MILL_5AXIS
    assert machine.supports_5axis_rtcp

    tools = default_mill_tool_library()
    endmill = next(t for t in tools if t.id == "M02_ENDMILL_12")
    ballmill = next(t for t in tools if t.id == "M03_BALL_6")

    setup = SetupSpec(
        id="setup_5ax",
        name="5-Axis Impeller & Tilted Pocket",
        program_number=5001,
        stock=StockSpec(kind=StockKind.BOX, width=90.0, depth=90.0, height=40.0),
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=40.0),
        operations=[
            OperationSpec(
                id="op_3p2",
                name="3+2 Tilted Face Pocket",
                kind=OperationKind.MILL_3PLUS2_INDEXED,
                tool_id=endmill.id,
                params={
                    "plane_normal": [0.0, 0.5, 0.866025],
                    "plane_origin": [0.0, 0.0, 25.0],
                    "contour": [(-10, -10), (10, -10), (10, 10), (-10, 10)],
                    "z_top": 0.0,
                    "z_bottom": -4.0,
                    "z_step": 2.0,
                },
            ),
            OperationSpec(
                id="op_5surf",
                name="5-Axis RTCP Sculpted Dome",
                kind=OperationKind.MILL_5AXIS_SURFACE,
                tool_id=ballmill.id,
                params={
                    "lead_deg": 12.0,
                    "tilt_deg": 4.0,
                    "u_steps": 8,
                    "v_steps": 6,
                    "dome_radius": 24.0,
                    "dome_height": 10.0,
                    "z_base": 25.0,
                },
            ),
            OperationSpec(
                id="op_5swarf",
                name="5-Axis Swarf Cone Flank",
                kind=OperationKind.MILL_5AXIS_SWARF,
                tool_id=endmill.id,
                params={
                    "steps": 16,
                    "bottom_radius": 22.0,
                    "top_radius": 16.0,
                    "z_bottom": 5.0,
                    "z_top": 22.0,
                },
            ),
        ],
    )
    project = ProjectSpec(
        name="5-Axis Benchmark",
        machine_key=machine_key,
        postprocessor=dialect,
        tools=tools,
        setups=[setup],
    )

    stp = calculate_setup(setup, project)
    assert len(stp.operations) == 3
    assert all(op.is_5axis for op in stp.operations)

    post = get_postprocessor(dialect)
    gcode = post.post_process(stp, machine)
    report = verify_gcode(gcode, dialect=dialect, machine=machine)

    assert report.valid, f"Verification issues for {dialect}: {report.issues}"
    assert report.rtcp_balanced
    assert report.tilted_plane_balanced
    assert expected_rtcp in report.cycles_detected
    assert expected_tilted in report.cycles_detected
    assert "C" in gcode
    assert ("B" in gcode) or ("A" in gcode)

    sim = simulate_setup(setup, stp, project, machine, include_mesh=False)
    assert sim.is_mill_3axis
    assert len(sim.frames) > 40
    assert any(abs(f.c) > 1.0 for f in sim.frames)


@pytest.mark.parametrize("dialect", ["sinumerik", "haas", "fanuc"])
def test_multichannel_pinch_turn_and_subspindle_transfer(dialect: str):
    machine = get_machine_profile("dual_turret_subspindle")
    assert machine.kind == MachineKind.MILL_TURN_MULTICHANNEL
    assert machine.has_sub_spindle
    assert machine.channels == 2

    tools = default_turnmill_tool_library()
    od_rough = tools[0]

    setup = SetupSpec(
        id="setup_mc",
        name="Multi-Channel Pinch & Transfer",
        program_number=7001,
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=70.0),
        wcs=WorkpieceCoordinateSystem(code="G54", part_z_length=60.0, chuck_z_limit=-58.0),
        operations=[
            OperationSpec(
                id="op_pinch",
                name="Balanced 2-Turret Pinch Turning",
                kind=OperationKind.MULTICHANNEL_PINCH_TURN,
                tool_id=od_rough.id,
                params={
                    "stock_radius": 20.0,
                    "target_radius": 14.0,
                    "z_start": 1.0,
                    "z_end": -32.0,
                    "depth_of_cut": 1.5,
                    "sync_code": 20,
                },
            ),
            OperationSpec(
                id="op_handoff",
                name="Synchronous Sub-Spindle Handoff",
                kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
                tool_id=od_rough.id,
                channel=2,
                params={
                    "sync_rpm": 850,
                    "w_approach": 120.0,
                    "w_grip": 18.0,
                    "w_home": 220.0,
                    "sync_code": 50,
                },
            ),
        ],
    )
    project = ProjectSpec(
        name="Multi-Channel Benchmark",
        machine_key="dual_turret_subspindle",
        postprocessor=dialect,
        tools=tools,
        setups=[setup],
    )

    stp = calculate_setup(setup, project)
    channels = split_setup_by_channel(stp)
    assert set(channels.keys()) == {1, 2}

    post = get_postprocessor(dialect)
    gcode_ch1 = post.post_process(channels[1], machine)
    gcode_ch2 = post.post_process(channels[2], machine)

    rep1 = verify_gcode(gcode_ch1, dialect=dialect, machine=machine)
    rep2 = verify_gcode(gcode_ch2, dialect=dialect, machine=machine)
    assert rep1.valid, f"CH1 issues ({dialect}): {rep1.issues}"
    assert rep2.valid, f"CH2 issues ({dialect}): {rep2.issues}"

    # Verify synchronized wait barriers match across CH1 and CH2 for pinch passes
    assert len(rep1.sync_codes) >= 3
    for code in rep1.sync_codes:
        assert code in rep2.sync_codes

    # Verify sub-spindle synchronization & W-axis motion in CH2
    assert "W120." in gcode_ch2
    assert "W18." in gcode_ch2
    if dialect == "sinumerik":
        assert "WAITM(" in gcode_ch1
        assert "COUPON(" in gcode_ch2
        assert "COUPOF(" in gcode_ch2
    elif dialect == "haas":
        assert "M220" in gcode_ch1
        assert "M199 S850" in gcode_ch2
    elif dialect == "fanuc":
        assert "M220" in gcode_ch1
        assert "G114.1" in gcode_ch2
        assert "G114.0" in gcode_ch2

    # Simulation on combined setup should run cleanly without crashing on sync blocks
    sim = simulate_setup(setup, stp, project, machine, include_mesh=False)
    assert sim.removed_volume_mm3 > 0


def test_auto_project_5axis_dmu50(tmp_path):
    step_path = generate_pocket_plate_step(tmp_path / "plate.step")
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    project = build_auto_project(analysis, part_file=str(step_path), machine_key="dmu50_5axis")
    assert project.postprocessor == "sinumerik"
    assert len(project.setups) == 1
    assert any(op.kind == OperationKind.MILL_5AXIS_SURFACE for op in project.setups[0].operations)
    stp = calculate_setup(project.setups[0], project, mesh=loaded.mesh)
    machine = get_machine_profile("dmu50_5axis")
    gcode = get_postprocessor("sinumerik").post_process(stp, machine)
    rep = verify_gcode(gcode, dialect="sinumerik", machine=machine)
    assert rep.valid, f"Auto 5-axis issues: {rep.issues}"
    assert "TRAORI" in rep.cycles_detected
    assert "CYCLE800" in rep.cycles_detected
