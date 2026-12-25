"""Tests for W6b: 3-jaw chuck / HolderSpec / spindle-head BVH collisions and hex phase synchronization."""

from __future__ import annotations

import math

import pytest

from opencam.geometry import analyze_part, generate_fitting_step, load_part
from opencam.geometry.generator import build_fitting_shape
from opencam.models.machines import get_machine_profile
from opencam.models.project import SetupSpec, StockKind, StockSpec, WorkpieceCoordinateSystem
from opencam.service import OpenCAMService
from opencam.simulation import (
    SimulationFrame,
    build_machine_assembly,
    check_kinematic_bvh_collisions,
)
from opencam.simulation.engine import HAS_RUST_SIM, HAS_RUST_VOXEL

if HAS_RUST_SIM:
    import opencam_sim


@pytest.mark.skipif(not HAS_RUST_SIM, reason="Requires compiled Rust opencam_sim with TriangleBvh")
def test_turnmill_three_chuck_jaws_and_holder_spindle_collisions() -> None:
    machine = get_machine_profile("haas_sl30")
    setup = SetupSpec(
        id="s_chuck",
        name="Chuck Jaw Test",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=80.0),
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=60.0, chuck_z_limit=-31.5),
    )
    asm = build_machine_assembly(machine, setup)
    jaw_names = {b.name for b in asm.fixture_boxes}
    assert {"chuck_jaw_0", "chuck_jaw_1", "chuck_jaw_2"}.issubset(jaw_names)

    # Safe OD frame well clear of jaws (-31.5..-25.5) -> 0 collisions
    safe = [
        SimulationFrame(
            op_id="op_safe",
            op_name="Safe OD",
            tool_number=3,
            motion="linear",
            x=15.0,
            y=0.0,
            z=-12.0,
        )
    ]
    assert check_kinematic_bvh_collisions(safe, asm) == []

    # Intentional plunge into chuck_jaw_0 (Z=-27.0, X=16.0 -> holder at X=34..60 hits jaw [22..51, z=-31.5..-25.5])
    jaw_crash = [
        SimulationFrame(
            op_id="op_jaw_crash",
            op_name="Jaw Crash",
            tool_number=3,
            motion="linear",
            x=16.0,
            y=0.0,
            z=-27.0,
        )
    ]
    colls = check_kinematic_bvh_collisions(jaw_crash, asm)
    codes = {c["code"] for c in colls}
    assert "HOLDER_FIXTURE_COLLISION" in codes

    # Per-op bulky HolderSpec collision check against chuck jaw and spindle head collision against fixture
    bulky_holders = {
        "op_holder_crash": {
            "gauge_length_mm": 65.0,
            "body_diameter_mm": 48.0,
            "collet_diameter_mm": 32.0,
            "flute_length_mm": 12.0,
        }
    }
    holder_crash_frames = [
        SimulationFrame(
            op_id="op_holder_crash",
            op_name="Bulky Holder Crash",
            tool_number=5,
            live_tool=True,
            motion="linear",
            x=30.0,
            y=0.0,
            z=-48.0,
        )
    ]
    h_colls = check_kinematic_bvh_collisions(holder_crash_frames, asm, tool_holders=bulky_holders)
    h_codes = {c["code"] for c in h_colls}
    assert "HOLDER_FIXTURE_COLLISION" in h_codes

    # Intentional lathe spindle head / turret body crash into chuck body
    head_crash = [
        SimulationFrame(
            op_id="op_head_crash",
            op_name="Turret Crash",
            tool_number=3,
            motion="linear",
            x=-25.0,
            y=0.0,
            z=-48.0,
        )
    ]
    t_colls = check_kinematic_bvh_collisions(head_crash, asm)
    assert any(c["code"] == "SPINDLE_HEAD_FIXTURE_COLLISION" for c in t_colls)


@pytest.mark.skipif(not HAS_RUST_SIM, reason="Requires compiled Rust opencam_sim with TriangleBvh")
def test_holder_and_spindle_head_vs_part_collision() -> None:
    machine = get_machine_profile("haas_vf2_mill")
    setup = SetupSpec(
        id="s_mill",
        name="Part Collision Test",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
    )
    asm = build_machine_assembly(machine, setup)
    # Simple tall solid block mesh [-12..12, -12..12, 0..50]
    verts = [
        -12.0, -12.0, 0.0, 12.0, -12.0, 0.0, 12.0, 12.0, 0.0, -12.0, 12.0, 0.0,
        -12.0, -12.0, 50.0, 12.0, -12.0, 50.0, 12.0, 12.0, 50.0, -12.0, 12.0, 50.0,
    ]
    idxs = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
        0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
        0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    ]
    crash = [
        SimulationFrame(
            op_id="op_mill_crash",
            op_name="Short Tool Crash",
            tool_number=2,
            live_tool=True,
            motion="linear",
            x=0.0,
            y=0.0,
            z=-5.0,
            ax=0.0,
            ay=0.0,
            az=1.0,
        )
    ]
    holders = {
        "op_mill_crash": {
            "gauge_length_mm": 35.0,
            "body_diameter_mm": 36.0,
            "collet_diameter_mm": 24.0,
            "flute_length_mm": 8.0,
        }
    }
    colls = check_kinematic_bvh_collisions(crash, asm, part_mesh=(verts, idxs), tool_holders=holders)
    codes = {c["code"] for c in colls}
    assert "HOLDER_PART_COLLISION" in codes
    assert "SPINDLE_HEAD_PART_COLLISION" in codes


@pytest.mark.skipif(not HAS_RUST_VOXEL, reason="Requires compiled Rust opencam_sim with VoxelIpwStock")
def test_hex_phase_detection_and_sync_at_0_and_30_deg(tmp_path) -> None:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    # 1. Default fitting (phase_angle_deg == 0.0)
    p0 = generate_fitting_step(tmp_path / "fit_0.step")
    a0 = analyze_part(load_part(p0))
    assert a0.hex_features and a0.hex_features[0].phase_angle_deg == pytest.approx(0.0, abs=0.2)

    # 2. Same fitting rotated 30 deg around Z (phase_angle_deg == 30.0)
    shape = build_fitting_shape()
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), math.radians(30.0))
    rot_shape = BRepBuilderAPI_Transform(shape, trsf, True).Shape()
    p30 = tmp_path / "fit_30.step"
    writer = STEPControl_Writer()
    writer.Transfer(rot_shape, STEPControl_AsIs)
    writer.Write(str(p30))
    a30 = analyze_part(load_part(p30))
    assert a30.hex_features and a30.hex_features[0].phase_angle_deg == pytest.approx(30.0, abs=0.2)

    # 3. Rust Dexel & Voxel hex bars match rotated phase (theta=0 is flat at 16.0, theta=90 is corner at 18.475)
    dhex = opencam_sim.LatheDexelStock(-20.0, 0.0, 16.0, 0.0, True, 40, 72, 30.0)
    prof_r0 = dhex.to_mesh()[0]
    # First vertex is at (theta=0, z=-20) => x should equal apothem=16.0
    assert prof_r0[0] == pytest.approx(16.0, abs=0.05)

    vhex = opencam_sim.VoxelIpwStock.new_hex_bar(-20.0, 0.0, 16.0, 48, 48, 24, 30.0)
    # Point just outside flat (17.5, 0) must be outside (>0) while corner side (0, 17.5) is inside (<0)
    dev = vhex.compute_deviation_json([17.5, 0.0, -10.0, 0.0, 17.5, -10.0], 0.1)
    assert '"gouge_count":1' in dev and '"rest_count":1' in dev

    # 4. End-to-end service simulation on rotated 30-deg fitting propagates phase & stays collision-free
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_hex30")
    imp = svc.import_part(p30)
    plan = svc.plan_operations(imp.part_id, machine_key="haas_sl30", hex_bar_stock=True)
    assert plan.project.setups[0].stock.hex_phase_deg == pytest.approx(30.0, abs=0.2)
    svc.generate_toolpath(plan.project_id)
    sim_res = svc.simulate(plan.project_id, include_mesh=True)
    assert sim_res.all_collision_free is True
