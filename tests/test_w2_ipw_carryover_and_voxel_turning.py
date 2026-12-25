"""Tests for W2-W3: Setup 1 -> Setup 2 IPW carry-over and Rust VoxelIpwStock turning/drilling/C-axis support."""

from __future__ import annotations

import json

import pytest

from opencam.service import OpenCAMService
from opencam.simulation import simulate_setup
from opencam.simulation.engine import HAS_RUST_SIM, HAS_RUST_VOXEL

if HAS_RUST_SIM:
    import opencam_sim


@pytest.mark.skipif(not HAS_RUST_VOXEL, reason="Requires compiled Rust opencam_sim with VoxelIpwStock")
def test_voxel_ipw_turning_drill_polar_hex_and_flip_api() -> None:
    hex_stock = opencam_sim.VoxelIpwStock.new_hex_bar(-60.0, 1.0, 16.0, 48, 48, 56)
    assert hex_stock.initial_volume_mm3() > 50_000.0
    v_hex, i_hex = hex_stock.to_mesh()
    assert len(v_hex) > 1_000 and len(i_hex) > 1_000

    # Also verify new_cylinder(..., is_hex_bar=True) matches new_hex_bar
    hex_alias = opencam_sim.VoxelIpwStock.new_cylinder(-60.0, 1.0, 16.0, 32, 32, 36, True)
    assert hex_alias.initial_volume_mm3() == pytest.approx(hex_stock.initial_volume_mm3(), rel=1e-6)

    ipw = opencam_sim.VoxelIpwStock.new_cylinder(-60.0, 1.0, 20.0, 52, 52, 68)
    # Facing at Z=0 must leave Z=-2 intact
    ipw.apply_turning_segment(22.0, 0.0, 0.0, 0.0, 0.8, False, False, -55.0, "face", 0)
    # OD cut R=13.5 from Z=0 to Z=-19 must not gouge Z<-19
    ipw.apply_turning_segment(13.5, 0.0, 13.5, -19.0, 0.4, False, False, -55.0, "od", 1)
    # ID bore R=9.0 from Z=0 to Z=-14
    ipw.apply_turning_segment(9.0, 0.0, 9.0, -14.0, 0.2, False, True, -55.0, "bore", 2)
    # Through-hole drill D5
    ipw.apply_drill(1.0, -63.0, 2.5, 118.0)
    # C-axis polar flat at X=21 (tool R=5 => cuts x>16)
    ipw.apply_polar_mill_segment(21.0, -20.0, -41.0, 21.0, 20.0, -41.0, 5.0, False, -55.0, "hex", 4)
    assert json.loads(ipw.collisions_json()) == []
    assert ipw.removed_volume_mm3() > 10_000.0

    # Clone and flip for Setup 2 without mutating Setup 1
    vol_u1 = ipw.current_volume_mm3()
    ipw_u2 = ipw.clone_stock()
    ipw_u2.flip_for_setup2(60.0)
    assert ipw.current_volume_mm3() == pytest.approx(vol_u1, rel=1e-6)
    assert ipw_u2.current_volume_mm3() == pytest.approx(vol_u1, rel=0.08)

    # Check deviation map at flipped through-hole (Z=-10, R=0 -> gouge/air) and flipped OD wall (Z=-50, R=11.5 -> rest)
    dev = json.loads(ipw_u2.compute_deviation_json([0.0, 0.0, -10.0, 11.5, 0.0, -50.0], 0.25))
    assert dev["vertex_count"] == 2
    assert dev["gouge_count"] == 1
    assert dev["rest_count"] == 1


@pytest.mark.skipif(not HAS_RUST_SIM, reason="Requires compiled Rust opencam_sim")
def test_lathe_dexel_flip_preserves_bore_and_shoulder() -> None:
    stock = opencam_sim.LatheDexelStock(-60.0, 1.0, 20.0, 0.0, False, 244, 72)
    stock.apply_turning_segment(22.0, 0.0, 0.0, 0.0, 0.4, False, False, -55.0, "face", 0)
    stock.apply_turning_segment(0.0, 0.0, 0.0, 2.5, 0.4, False, False, -55.0, "retract", 1)
    stock.apply_turning_segment(13.5, 0.0, 13.5, -19.0, 0.4, False, False, -55.0, "od", 2)
    stock.apply_drill(1.0, -63.0, 2.5, 118.0)
    stock.apply_drill(1.0, -19.0, 9.0, 118.0)

    # Facing retract must not collapse Z=0 outer radius to 0
    prof_u1 = stock.radial_profile()
    at_z0 = min(prof_u1, key=lambda item: abs(item[0]))
    assert at_z0[1] > 12.0

    # Flip for Setup 2 (part_z_length=60.0)
    u2 = stock.clone_stock()
    u2.flip_for_setup2(60.0)
    prof_u2 = u2.radial_profile()
    back_slice = min(prof_u2, key=lambda item: abs(item[0] - (-55.0)))
    front_slice = min(prof_u2, key=lambda item: abs(item[0] - (-5.0)))
    assert 13.0 < back_slice[1] < 14.0
    assert back_slice[2] > 8.5
    assert front_slice[1] > 19.5
    assert front_slice[2] == pytest.approx(2.5, abs=0.15)


@pytest.mark.skipif(not HAS_RUST_VOXEL, reason="Requires compiled Rust opencam_sim with VoxelIpwStock")
def test_service_ipw_carryover_fitting_dexel_and_voxel(tmp_path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    imp = svc.generate_reference_part("fitting")
    plan = svc.plan_operations(imp.part_id, machine_key="haas_sl30", hex_bar_stock=False)
    svc.generate_toolpath(plan.project_id)

    # 1. Service simulate() automatically carries IPW from Setup 1 -> Setup 2
    res = svc.simulate(plan.project_id, include_mesh=True)
    assert res.all_collision_free is True
    assert len(res.setups) == 2
    s1_res, s2_res = res.setups
    s2_obj = svc._projects[plan.project_id].simulations["setup_2"]
    assert s2_obj.ipw_carried_over is True
    assert s2_res.initial_volume_mm3 < s1_res.initial_volume_mm3
    assert s2_res.final_volume_mm3 < 20_000.0
    assert s2_res.in_tolerance_percent is not None and s1_res.in_tolerance_percent is not None
    assert s2_res.in_tolerance_percent > s1_res.in_tolerance_percent
    assert s2_res.max_rest_mm is not None and s2_res.max_rest_mm < 2.0

    # Ensure carried_ipw handle is excluded from JSON serialization
    dumped = s2_obj.model_dump()
    assert "carried_ipw" not in dumped

    # 2. VoxelIpwStock turning mode with explicit Setup 1 -> Setup 2 carry-over
    mp = svc.get_part_mesh_payload(imp.part_id)
    pm = (mp["vertices"], mp["indices"])
    mach = svc._resolve_machine(plan.project.machine_key)
    st1, st2 = plan.project.setups[0], plan.project.setups[1]
    tp1 = svc._projects[plan.project_id].toolpaths[st1.id]
    tp2 = svc._projects[plan.project_id].toolpaths[st2.id]

    v1 = simulate_setup(st1, tp1, plan.project, mach, include_mesh=True, part_mesh=pm, use_volumetric_ipw=True)
    v2 = simulate_setup(
        st2,
        tp2,
        plan.project,
        mach,
        include_mesh=True,
        part_mesh=pm,
        use_volumetric_ipw=True,
        initial_ipw=v1.carried_ipw,
    )
    assert v1.is_volumetric_ipw is True and v1.collision_free is True
    assert v2.is_volumetric_ipw is True and v2.ipw_carried_over is True and v2.collision_free is True
    assert v2.final_volume_mm3 < 18_000.0
    assert v2.deviation_map is not None and v1.deviation_map is not None
    assert v2.deviation_map.in_tolerance_percent > v1.deviation_map.in_tolerance_percent
    assert v2.deviation_map.max_rest_mm < 2.0
