"""Tests for Rust volumetric 3D SDF/Voxel IPW (5-axis undercuts, Setup 1->2 flip, Gouge/Rest map) and TriangleBvh."""

from __future__ import annotations

import json

import pytest

from opencam.simulation.engine import HAS_RUST_SIM

if HAS_RUST_SIM:
    import opencam_sim


@pytest.mark.skipif(not HAS_RUST_SIM, reason="Requires compiled Rust opencam_sim extension")
def test_rust_voxel_ipw_5axis_undercut_and_flip():
    ipw = opencam_sim.VoxelIpwStock.new_box(-25.0, 25.0, -25.0, 25.0, 0.0, 30.0, 40, 40, 32)
    assert ipw.initial_volume_mm3() > 70_000.0

    # Side horizontal undercut at X=14, Z=12 along +X (cannot be represented by 2.5D Z-heightmap)
    ipw.apply_5axis_sweep(
        (14.0, -12.0, 12.0),
        (1.0, 0.0, 0.0),
        (14.0, 12.0, 12.0),
        (1.0, 0.0, 0.0),
        4.0,
        20.0,
        True,
        False,
        "op_side_undercut",
        1,
    )
    assert ipw.removed_volume_mm3() > 800.0
    assert json.loads(ipw.collisions_json()) == []

    verts, idxs = ipw.to_mesh()
    assert len(verts) > 3_000
    assert len(idxs) > 3_000

    # Rapid crash inside solid material triggers RAPID_IN_STOCK
    ipw.apply_5axis_sweep(
        (0.0, 0.0, 25.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 10.0),
        (0.0, 0.0, 1.0),
        4.0,
        20.0,
        False,
        True,
        "op_rapid_crash",
        2,
    )
    colls = json.loads(ipw.collisions_json())
    assert any(c["code"] == "RAPID_IN_STOCK" for c in colls)

    # Flip IPW for Setup 2 carry-over and verify volume preserved
    vol_before = ipw.current_volume_mm3()
    ipw.flip_for_setup2()
    assert ipw.current_volume_mm3() == pytest.approx(vol_before, rel=0.01)


@pytest.mark.skipif(not HAS_RUST_SIM, reason="Requires compiled Rust opencam_sim extension")
def test_rust_triangle_bvh_and_deviation_map():
    ipw = opencam_sim.VoxelIpwStock.new_cylinder(-40.0, 0.0, 18.0, 36, 36, 44)
    verts, idxs = ipw.to_mesh()
    bvh = opencam_sim.TriangleBvh(verts, idxs)
    assert bvh.triangle_count() > 800

    # Holder capsule safely clear of cylinder at Z=+20..+60
    clear = json.loads(bvh.check_capsule_json((0.0, 0.0, 20.0), (0.0, 0.0, 60.0), 8.0))
    assert clear["hit"] is False

    # Holder capsule colliding with cylinder wall at X=20, Z=-20 with R=6 (distance ~2mm < 6mm)
    hit = json.loads(bvh.check_capsule_json((20.0, 0.0, -20.0), (20.0, 0.0, 20.0), 6.0))
    assert hit["hit"] is True
    assert hit["penetration_mm"] > 2.5

    # Deviation map check (1 vertex on surface -> in tol, 1 inside -> rest, 1 outside -> gouge)
    sample_part_verts = [18.0, 0.0, -20.0, 0.0, 0.0, -20.0, 24.0, 0.0, -20.0]
    dev = json.loads(ipw.compute_deviation_json(sample_part_verts, 0.35))
    assert dev["vertex_count"] == 3
    assert dev["in_tolerance_count"] == 1
    assert dev["rest_count"] == 1
    assert dev["gouge_count"] == 1
    assert len(dev["vertex_colors"]) == 9

    # Mesh-to-mesh BVH deviation map works for arbitrary Dexel stock meshes too
    mdev = json.loads(opencam_sim.compute_mesh_deviation_json(verts, idxs, sample_part_verts, 0.5))
    assert mdev["vertex_count"] == 3
    assert len(mdev["vertex_colors"]) == 9
