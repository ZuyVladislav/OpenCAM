"""Tests for 3D machine kinematic assemblies, Rust BVH holder/head collision checks, volumetric 5-axis IPW & deviation map."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.auto_process import build_auto_project
from opencam.cam.engine import calculate_setup
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.generator import generate_pocket_plate_step
from opencam.geometry.loader import load_part
from opencam.models.machines import get_machine_profile
from opencam.models.project import SetupSpec, StockKind, StockSpec, WorkpieceCoordinateSystem
from opencam.simulation import (
    SimulationFrame,
    build_machine_assembly,
    check_kinematic_bvh_collisions,
    simulate_setup,
)
from opencam.simulation.engine import HAS_RUST_VOXEL


@pytest.mark.skipif(not HAS_RUST_VOXEL, reason="Requires compiled Rust opencam_sim with BVH & VoxelIpwStock")
def test_bvh_holder_vs_vise_fixture_collision():
    machine = get_machine_profile("haas_vf2_mill")
    setup = SetupSpec(
        id="s_vise",
        name="Vise Test",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=60.0, height=24.0),
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=24.0),
    )
    asm = build_machine_assembly(machine, setup)
    assert asm.has_vise
    assert len(asm.fixture_boxes) == 3

    # Safe toolpath high above vise jaws -> 0 collisions
    safe_frames = [
        SimulationFrame(
            op_id="op_safe",
            op_name="Safe",
            tool_number=2,
            motion="linear",
            x=0.0,
            y=0.0,
            z=18.0,
            ax=0.0,
            ay=0.0,
            az=1.0,
        )
    ]
    assert check_kinematic_bvh_collisions(safe_frames, asm) == []

    # Deliberately short tool plunging beside vise jaw so holder slams into movable jaw (+Y=38, Z=-24..+6)
    asm_short = asm.model_copy(update={"flute_length_mm": 6.0, "holder_radius_mm": 18.0})
    crash_frames = [
        SimulationFrame(
            op_id="op_crash",
            op_name="Holder Crash",
            tool_number=2,
            motion="linear",
            x=0.0,
            y=38.0,
            z=-14.0,
            ax=0.0,
            ay=0.0,
            az=1.0,
        )
    ]
    colls = check_kinematic_bvh_collisions(crash_frames, asm_short)
    assert any(c["code"] == "HOLDER_FIXTURE_COLLISION" for c in colls)


@pytest.mark.skipif(not HAS_RUST_VOXEL, reason="Requires compiled Rust opencam_sim with VoxelIpwStock")
def test_5axis_volumetric_ipw_and_deviation_api(tmp_path):
    step_path = generate_pocket_plate_step(tmp_path / "plate.step")
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    project = build_auto_project(analysis, part_file=str(step_path), machine_key="dmu50_5axis")
    machine = get_machine_profile("dmu50_5axis")
    stp = calculate_setup(project.setups[0], project, mesh=loaded.mesh)

    sim = simulate_setup(
        project.setups[0],
        stp,
        project,
        machine,
        include_mesh=True,
        part_mesh=(loaded.render_vertices, loaded.render_indices),
    )
    assert sim.is_5axis is True
    assert sim.is_volumetric_ipw is True
    assert sim.removed_volume_mm3 > 0.0
    assert len(sim.mesh_vertices) > 1000
    assert sim.kinematic_assembly is not None
    assert sim.kinematic_assembly["has_trunnion"] is True
    assert sim.deviation_map is not None
    assert sim.deviation_map.vertex_count == len(loaded.render_vertices) // 3
    assert len(sim.deviation_map.vertex_colors) == len(loaded.render_vertices)

    # Also test REST API /simulation/{setup_id}/deviation on turning fitting
    app = create_app(workspace_dir=tmp_path / "ws_dev")
    client = TestClient(app)
    pid = client.post("/api/parts/generate", json={"family": "fitting"}).json()["part_id"]
    proj_id = client.post("/api/projects/plan", json={"part_id": pid, "machine_key": "haas_sl30"}).json()["project_id"]

    r_dev = client.get(f"/api/projects/{proj_id}/simulation/setup_1/deviation?tolerance_mm=0.1")
    assert r_dev.status_code == 200, r_dev.text
    dmap = r_dev.json()["deviation_map"]
    assert dmap is not None
    assert dmap["vertex_count"] > 100
    assert len(dmap["vertex_colors"]) == dmap["vertex_count"] * 3
