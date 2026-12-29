"""Milestone 41 (PR #2): Full 3D Hierarchical Machine Digital Twin & Collision Tree tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opencam.models.machine_builder import (
    machine_builder_templates,
    parse_machine_definition_text,
)
from opencam.models.machines import get_machine_profile
from opencam.service import OpenCAMService
from opencam.simulation.kinematics import (
    HAS_RUST_MACHINE_TREE,
    build_machine_assembly,
    build_machine_collision_tree_spec,
    check_machine_collision_tree,
)

try:
    import opencam_sim as _rust_sim
except Exception:  # pragma: no cover
    _rust_sim = None


def _frame(
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    *,
    w: float = 0.0,
    a: float = 0.0,
    b: float = 0.0,
    c: float = 0.0,
    tool_number: int = 1,
    op_id: str = "op1",
) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z, w=w, a=a, b=b, c=c, tool_number=tool_number, op_id=op_id)


@pytest.mark.skipif(not HAS_RUST_MACHINE_TREE, reason="Native Rust MachineCollisionTree not built")
def test_rust_machine_collision_tree_all_link_collision_codes() -> None:
    """Verify Rust MachineCollisionTree catches neighbor turret tool, tailstock, steady rest, subspindle, cradle & enclosure collisions."""
    svc = OpenCAMService()

    # 1. Mill-turn with tailstock, steady rest & long neighbor boring bar on station 2
    part_fit = svc.generate_reference_part("fitting")
    plan_fit = svc.plan_operations(part_fit.part_id, machine_key="haas_sl30")
    proj_fit = svc.get_project(plan_fit.project_id)
    mach_lathe = get_machine_profile("haas_sl30")
    setup_lathe = proj_fit.setups[0]
    asm_lathe = build_machine_assembly(mach_lathe, setup_lathe)

    # Extra-long neighbor boring bar protruding across the radial gap into workpiece / chuck
    tree_spec_neighbor = build_machine_collision_tree_spec(
        mach_lathe,
        setup_lathe,
        asm_lathe,
        include_steady_rest=True,
        steady_rest_z=-30.0,
        neighbor_tool_length_mm=190.0,
    )
    tree = _rust_sim.MachineCollisionTree.from_json(json.dumps(tree_spec_neighbor))
    assert tree.node_count() >= 9
    assert tree.pair_count() >= 8
    mats = tree.world_matrices_flat(20.0, 0.0, -10.0, 0.0, 0.0, 0.0, 0.0, 1)
    assert len(mats) == tree.node_count() * 16

    # Neighbor boring bar on station 2 hits chuck/workpiece while station 1 cuts near chuck
    cols_nb = check_machine_collision_tree(
        [_frame(x=10.0, z=-75.0, tool_number=1, op_id="od_pass")],
        tree_spec_neighbor,
        assembly=asm_lathe,
    )
    assert any(c["code"] == "TURRET_NEIGHBOR_COLLISION" for c in cols_nb), cols_nb

    # Tailstock collision when turret drives past tailstock_z
    tree_spec_std = build_machine_collision_tree_spec(
        mach_lathe,
        setup_lathe,
        asm_lathe,
        include_steady_rest=True,
        steady_rest_z=-30.0,
    )
    ts_node = next(n for n in tree_spec_std["nodes"] if n["id"] == "tailstock")
    ts_z = float(ts_node["origin_mm"][2])
    cols_ts = check_machine_collision_tree(
        [_frame(x=0.0, z=ts_z + 10.0, tool_number=1, op_id="tail_hit")],
        tree_spec_std,
        assembly=asm_lathe,
    )
    # Also verify direct pose collision against tailstock when turret approaches centerline
    rep_ts = json.loads(
        _rust_sim.MachineCollisionTree.from_json(json.dumps(tree_spec_std)).check_pose_json(
            -float(next(n for n in tree_spec_std["nodes"] if n["id"] == "turret")["origin_mm"][0]),
            0.0,
            ts_z + 10.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1,
            "tail_direct",
            0,
            0.0,
        )
    )
    assert any(c["code"] == "TAILSTOCK_COLLISION" for c in rep_ts["collisions"]), (cols_ts, rep_ts)

    # Steady rest collision when turret moves across steady rest at Z=-30
    turret_x0 = float(next(n for n in tree_spec_std["nodes"] if n["id"] == "turret")["origin_mm"][0])
    rep_sr = json.loads(
        _rust_sim.MachineCollisionTree.from_json(json.dumps(tree_spec_std)).check_pose_json(
            -turret_x0 - 35.0,
            0.0,
            -56.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1,
            "steady_direct",
            0,
            0.0,
        )
    )
    assert any(c["code"] == "STEADY_REST_COLLISION" for c in rep_sr["collisions"]), rep_sr

    # 2. Sub-spindle collision on dual-spindle machine (dual_turret_subspindle)
    plan_sub = svc.plan_operations(part_fit.part_id, machine_key="dual_turret_subspindle")
    proj_sub = svc.get_project(plan_sub.project_id)
    mach_sub = get_machine_profile("dual_turret_subspindle")
    asm_sub = build_machine_assembly(mach_sub, proj_sub.setups[0])
    assert asm_sub.kinematic_tree is not None
    sub_node = next(n for n in asm_sub.kinematic_tree["nodes"] if n["id"] == "subspindle")
    sub_home_w = float(sub_node["origin_mm"][2])
    cols_sub = check_machine_collision_tree(
        [_frame(x=20.0, z=0.0, w=-(sub_home_w + abs(asm_sub.chuck_z_face) + 10.0), op_id="sub_crash")],
        asm_sub.kinematic_tree,
        assembly=asm_sub,
    )
    assert any(c["code"] == "SUBSPINDLE_COLLISION" for c in cols_sub), cols_sub

    # 3. 5-axis trunnion machine: cradle/table collision + enclosure wall collision
    part_5x = svc.generate_reference_part("multi_face_prism")
    plan_5x = svc.plan_operations(part_5x.part_id, machine_key="dmu50_5axis")
    proj_5x = svc.get_project(plan_5x.project_id)
    mach_5x = get_machine_profile("dmu50_5axis")
    asm_5x = build_machine_assembly(mach_5x, proj_5x.setups[0])
    assert asm_5x.kinematic_tree is not None

    # Plunge spindle head straight into rotary cradle/table
    cols_cradle = check_machine_collision_tree(
        [_frame(x=0.0, y=0.0, z=-150.0, a=0.0, c=0.0, op_id="plunge_cradle")],
        asm_5x.kinematic_tree,
        assembly=asm_5x,
    )
    assert any(c["code"] in {"CRADLE_HEAD_COLLISION", "HEAD_TABLE_COLLISION"} for c in cols_cradle), cols_cradle

    # Over-travel spindle head into machine enclosure wall
    enc_node = next(n for n in asm_5x.kinematic_tree["nodes"] if n["id"] == "enclosure")
    wall_x = float(enc_node["boxes"][1]["min"][0])
    cols_enc = check_machine_collision_tree(
        [_frame(x=wall_x, y=0.0, z=100.0, op_id="wall_crash")],
        asm_5x.kinematic_tree,
        assembly=asm_5x,
    )
    assert any(c["code"] == "ENCLOSURE_COLLISION" for c in cols_enc), cols_enc


@pytest.mark.skipif(not HAS_RUST_MACHINE_TREE, reason="Native Rust MachineCollisionTree not built")
def test_machine_builder_yaml_converts_to_rust_collision_tree_and_bvh_mesh() -> None:
    """User-defined Machine Builder YAML converts seamlessly into Rust MachineCollisionTree with TriangleBvh mesh."""
    tpls = machine_builder_templates()
    defn = parse_machine_definition_text(tpls["custom_3axis_mill"], fmt="yaml")
    spec = defn.to_collision_tree_spec()
    tree = _rust_sim.MachineCollisionTree.from_json(json.dumps(spec))
    assert tree.node_count() == len(defn.nodes)

    # Attach a custom triangulated obstacle box mesh to `table` node via TriangleBvh
    verts = [
        -30.0, -30.0, 0.0,
        30.0, -30.0, 0.0,
        30.0, 30.0, 0.0,
        -30.0, 30.0, 0.0,
        -30.0, -30.0, 20.0,
        30.0, -30.0, 20.0,
        30.0, 30.0, 20.0,
        -30.0, 30.0, 20.0,
    ]
    idxs = [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 2, 6, 7, 2, 7, 3, 0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2]
    tree.add_node_mesh("table", verts, idxs)
    rep_safe = json.loads(tree.check_pose_json(0.0, 0.0, 250.0, 0.0, 0.0, 0.0, 0.0, 0, "safe", 0, 0.0))
    assert rep_safe["collision_free"] is True


def test_standard_reference_parts_have_zero_false_positives_with_full_machine_tree() -> None:
    """Reference turning, milling & 5-axis setups pass with 0 collisions and include kinematic_tree payload."""
    svc = OpenCAMService()
    for fam, mkey in [
        ("fitting", "haas_sl30"),
        ("shaft", "haas_sl30"),
        ("pocket_plate", "haas_vf2_mill"),
        ("multi_face_prism", "dmu50_5axis"),
    ]:
        part = svc.generate_reference_part(fam)
        plan = svc.plan_operations(part.part_id, machine_key=mkey)
        svc.generate_toolpath(plan.project_id)
        sim = svc.simulate(plan.project_id)
        for st in sim.setups:
            assert st.collision_free, f"Unexpected collision on {fam}/{mkey}/{st.setup_id}: {st.collisions}"
            payload = svc.get_simulation_payload(plan.project_id, st.setup_id)
            assert payload.kinematic_assembly is not None
            kt = payload.kinematic_assembly.get("kinematic_tree")
            assert isinstance(kt, dict) and len(kt.get("nodes", [])) >= 6
