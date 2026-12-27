"""Milestone 4 verification tests: Open Machine Builder (YAML + STEP nodes + BVH collision check)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.geometry.generator import PocketPlateParams, generate_pocket_plate_step
from opencam.models import (
    AxisLimits,
    MachineBuilderDefinition,
    MachineKind,
    MachineNodeSpec,
    check_capsules_against_machine_nodes,
    dump_machine_definition_yaml,
    get_machine_profile,
    load_machine_definition_file,
    machine_builder_templates,
    parse_machine_definition_text,
    register_custom_machine,
    unregister_custom_machine,
)


def test_machine_builder_yaml_roundtrip_and_templates(tmp_path: Path) -> None:
    templates = machine_builder_templates()
    assert "custom_3axis_mill" in templates
    assert "custom_nc210_lathe" in templates

    for key, yml_text in templates.items():
        defn = parse_machine_definition_text(yml_text, fmt="yaml")
        assert defn.key == key
        out_file = tmp_path / f"{key}.yaml"
        out_file.write_text(dump_machine_definition_yaml(defn), encoding="utf-8")
        reloaded = load_machine_definition_file(out_file)
        assert reloaded.key == defn.key
        assert len(reloaded.nodes) == len(defn.nodes)
        profile = reloaded.to_machine_profile()
        assert profile.key == defn.key


def test_machine_builder_rejects_invalid_kinematic_trees() -> None:
    # Cycle A -> B -> A
    with pytest.raises(ValueError, match="cycle"):
        MachineBuilderDefinition(
            key="bad_cycle",
            name="Bad Cycle",
            nodes=[
                MachineNodeSpec(name="a", parent="b"),
                MachineNodeSpec(name="b", parent="a"),
            ],
        )

    # Missing parent
    with pytest.raises(ValueError, match="missing parent"):
        MachineBuilderDefinition(
            key="bad_parent",
            name="Bad Parent",
            nodes=[MachineNodeSpec(name="child", parent="ghost")],
        )

    # Duplicate node name
    with pytest.raises(ValueError, match="Duplicate"):
        MachineBuilderDefinition(
            key="bad_dup",
            name="Bad Dup",
            nodes=[MachineNodeSpec(name="bed"), MachineNodeSpec(name="bed")],
        )

    # Inverted axis limits
    with pytest.raises(ValueError, match="x_min"):
        MachineBuilderDefinition(
            key="bad_lim",
            name="Bad Lim",
            axis_limits=AxisLimits(x_min=100.0, x_max=-50.0),
        )


def test_machine_builder_step_node_loading_and_bvh_collisions(tmp_path: Path) -> None:
    """Load a real STEP solid as a custom fixture node and verify BVH collision detection + joint kinematics."""
    step_fixture = generate_pocket_plate_step(
        tmp_path / "custom_vise.step",
        PocketPlateParams(width=80.0, depth=60.0, height=20.0),
    )
    defn = MachineBuilderDefinition(
        key="step_bvh_mill",
        name="STEP BVH Test Mill",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="fanuc",
        nodes=[
            MachineNodeSpec(
                name="table",
                role="table",
                parent=None,
                joint="linear_x",
            ),
            MachineNodeSpec(
                name="vise_step",
                role="vise",
                parent="table",
                joint="fixed",
                mesh_file=step_fixture.name,
                origin_mm=(0.0, 0.0, 0.0),
                collidable=True,
            ),
        ],
    )

    # Capsule plunged directly through the STEP fixture body -> collision!
    hit_res = check_capsules_against_machine_nodes(
        defn,
        capsules=[((0.0, 0.0, 5.0), (0.0, 0.0, 35.0), 6.0)],
        base_dir=tmp_path,
        pose={"X": 0.0},
    )
    assert hit_res["triangle_count"] > 12
    assert not hit_res["collision_free"]
    assert hit_res["hit_indices"] == [0]

    # Same capsule shifted far above -> collision-free
    clear_res = check_capsules_against_machine_nodes(
        defn,
        capsules=[((0.0, 0.0, 50.0), (0.0, 0.0, 90.0), 6.0)],
        base_dir=tmp_path,
        pose={"X": 0.0},
    )
    assert clear_res["collision_free"]

    # Move table by X=+200 mm -> original (0,0,5..35) capsule is now clear!
    moved_res = check_capsules_against_machine_nodes(
        defn,
        capsules=[((0.0, 0.0, 5.0), (0.0, 0.0, 35.0), 6.0)],
        base_dir=tmp_path,
        pose={"X": 200.0},
    )
    assert moved_res["collision_free"]


def test_machine_builder_register_and_api(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    r_tpl = client.get("/api/machines/builder/templates")
    assert r_tpl.status_code == 200
    yml = r_tpl.json()["custom_3axis_mill"]

    r_val = client.post("/api/machines/builder/validate", json={"content": yml, "format": "yaml"})
    assert r_val.status_code == 200
    assert r_val.json()["valid"] is True
    assert r_val.json()["node_count"] == 4

    custom_key = "mb_api_test_mill"
    try:
        yml_custom = yml.replace("custom_3axis_mill", custom_key)
        r_reg = client.post("/api/machines/builder/register", json={"content": yml_custom, "format": "yaml"})
        assert r_reg.status_code == 200
        assert r_reg.json()["registered"] is True
        prof = get_machine_profile(custom_key)
        assert prof.key == custom_key

        # Built-in overwrite must be rejected
        with pytest.raises(ValueError, match="built-in"):
            register_custom_machine(get_machine_profile("haas_vf2_mill"))
    finally:
        unregister_custom_machine(custom_key)
