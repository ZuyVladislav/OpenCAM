"""Tests for heavy vertical turn-mill machine okuma_vtm_2000 (OD <= 2200 mm) and auto_select_machine."""

from __future__ import annotations

from pathlib import Path

from opencam.cam.auto_process import auto_select_machine
from opencam.geometry.analyzer import PartAnalysis
from opencam.geometry.generator import ShaftParams, generate_shaft_step
from opencam.models.machine_builder import machine_builder_templates, parse_machine_definition_text
from opencam.models.machines import MachineKind, get_machine_profile
from opencam.service import OpenCAMService


def test_okuma_vtm_2000_profile_builder_template_and_autoselect() -> None:
    prof = get_machine_profile("okuma_vtm_2000")
    assert prof.kind == MachineKind.MILL_TURN
    assert prof.default_postprocessor == "okuma"
    assert prof.axis_limits.x_max >= 1100.0
    assert prof.chuck is not None and prof.chuck.outer_diameter >= 1800.0

    tpls = machine_builder_templates()
    assert "custom_okuma_vtm_2000" in tpls
    parsed = parse_machine_definition_text(tpls["custom_okuma_vtm_2000"], fmt="yaml")
    assert parsed.key == "custom_okuma_vtm_2000"
    assert parsed.axis_limits.x_max >= 1100.0

    big_rot = PartAnalysis(
        part_name="Large_Tank_1520",
        is_rotational=True,
        total_length=550.0,
        max_outer_diameter=1520.0,
        min_z=0.0,
        max_z=550.0,
        volume_mm3=6.4e8,
        estimated_mass_kg_steel=5000.0,
        recommended_stock_kind="cylinder",
        recommended_stock_diameter=1540.0,
        recommended_stock_length=560.0,
    )
    assert auto_select_machine(big_rot) == "okuma_vtm_2000"

    med_rot = big_rot.model_copy(update={"max_outer_diameter": 560.0, "total_length": 480.0})
    assert auto_select_machine(med_rot) == "dmu200_5axis"


def test_large_od_rotational_part_zero_collisions_all_9_posts(tmp_path: Path) -> None:
    step_path = tmp_path / "large_drum_1520.step"
    generate_shaft_step(
        step_path,
        ShaftParams(
            total_length=550.0,
            d_base=1520.0,
            d_mid=1440.0,
            d_tip=1360.0,
            l_tip=180.0,
            l_mid=200.0,
            groove_width=12.0,
            groove_depth=8.0,
            chamfer=3.0,
            bore_diameter=0.0,
        ),
    )
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_vtm")
    imp = svc.import_part(step_path)
    plan = svc.plan_operations(imp.part_id, machine_key="auto")
    assert plan.project.machine_key == "okuma_vtm_2000"

    svc.generate_toolpath(plan.project_id)
    sim = svc.simulate(plan.project_id, include_mesh=False)
    assert sim.all_collision_free is True

    setup_id = plan.project.setups[0].id
    for dialect in (
        "baltsystem",
        "brother",
        "fanuc",
        "haas",
        "heidenhain",
        "mazak",
        "okuma",
        "sinumerik",
        "syntec",
    ):
        pp = svc.postprocess(plan.project_id, setup_id=setup_id, postprocessor=dialect)
        assert pp.all_valid is True, f"Dialect {dialect} failed on okuma_vtm_2000"
