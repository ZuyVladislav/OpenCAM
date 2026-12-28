"""Milestone 27 PR 2 tests: adaptive stepover/z_step and facemill sizing for huge gantry parts."""

from __future__ import annotations

from opencam.cam.auto_process import build_auto_project
from opencam.geometry.analyzer import PartAnalysis


def test_huge_gantry_part_uses_adaptive_step_and_large_facemill() -> None:
    huge = PartAnalysis(
        part_name="huge_20m_assembly",
        is_rotational=False,
        max_outer_diameter=20762.2,
        total_length=10350.0,
        min_z=0.0,
        max_z=10350.0,
        volume_mm3=1e11,
        estimated_mass_kg_steel=1e5,
        recommended_stock_diameter=20770.0,
    )
    proj = build_auto_project(huge, machine_key="auto")
    assert proj.machine_key == "okuma_mcr_gantry"
    ops = {o.id: o for o in proj.setups[0].operations}
    contour = ops["m_op01_contour"]
    pocket = ops["m_op02_pocket"]
    surface = ops["m_op03_surface"]
    assert float(contour.params["z_step"]) >= 5.0
    assert float(pocket.params["z_step"]) >= 5.0
    assert float(surface.params["stepover"]) >= 100.0
    assert float(surface.params["sampling"]) >= 50.0
    pocket_tool = next(t for t in proj.tools if t.id == pocket.tool_id)
    assert pocket_tool.diameter >= 200.0


def test_small_3axis_part_keeps_fine_default_steps() -> None:
    small = PartAnalysis(
        part_name="small_plate",
        is_rotational=False,
        max_outer_diameter=160.0,
        total_length=25.0,
        min_z=0.0,
        max_z=25.0,
        volume_mm3=150000.0,
        estimated_mass_kg_steel=1.2,
        recommended_stock_diameter=166.0,
    )
    proj = build_auto_project(small, machine_key="auto")
    assert proj.machine_key == "haas_vf2_mill"
    ops = {o.id: o for o in proj.setups[0].operations}
    assert ops["m_op02_pocket"].tool_id == "M02_ENDMILL_12"
    assert float(ops["m_op03_surface"].params["stepover"]) == 4.0
    assert float(ops["m_op03_surface"].params["sampling"]) == 1.0
