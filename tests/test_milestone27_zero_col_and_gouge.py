"""Milestone 27 PR 1 tests: zero-collision OD turning stickout, coaxial back-counterbore filter, and 3+2 reach sync."""

from __future__ import annotations

from opencam.cam.auto_process import (
    _filter_coaxial_back_counterbores,
    auto_select_machine,
    build_auto_project,
)
from opencam.geometry.analyzer import DetectedTiltedHole, PartAnalysis


def test_large_diameter_lathe_extends_od_tool_stickout() -> None:
    bar_220 = PartAnalysis(
        part_name="round_bar_220",
        is_rotational=True,
        max_outer_diameter=220.0,
        total_length=50.0,
        min_z=0.0,
        max_z=50.0,
        volume_mm3=1.9e6,
        estimated_mass_kg_steel=14.9,
        recommended_stock_diameter=230.0,
    )
    proj = build_auto_project(bar_220, machine_key="mazak_integrex_i200")
    for tid in ("T03_OD_ROUGH", "T04_OD_FINISH"):
        t = next(x for x in proj.tools if x.id == tid)
        assert t.flute_length >= 90.0
        assert t.overall_length >= 135.0


def test_coaxial_back_counterbore_is_filtered_out() -> None:
    outer_small = DetectedTiltedHole(
        diameter=7.14, x=120.65, y=-123.19, z=81.28,
        axis=(0.0, -1.0, 0.0), tilt_angle_deg=90.0, depth=11.43, c_angle_deg=270.0,
    )
    inner_larger = DetectedTiltedHole(
        diameter=8.0, x=120.65, y=-111.76, z=81.28,
        axis=(0.0, -1.0, 0.0), tilt_angle_deg=90.0, depth=7.62, c_angle_deg=270.0,
    )
    kept = _filter_coaxial_back_counterbores([outer_small, inner_larger])
    assert kept == [outer_small]


def test_unreachable_horizontal_hole_routes_part_to_3axis_without_fallback() -> None:
    # Large 468 mm part with only one 90-degree D10 hole whose required stickout exceeds 18xD
    big = PartAnalysis(
        part_name="as1_like_big",
        is_rotational=False,
        max_outer_diameter=468.6,
        total_length=87.0,
        min_z=0.0,
        max_z=87.0,
        volume_mm3=2.0e6,
        estimated_mass_kg_steel=15.0,
        recommended_stock_diameter=475.0,
        tilted_holes=[
            DetectedTiltedHole(
                diameter=10.0, x=0.0, y=0.0, z=60.0,
                axis=(0.0, -1.0, 0.0), tilt_angle_deg=90.0, depth=20.0, c_angle_deg=270.0,
            )
        ],
    )
    assert auto_select_machine(big) == "okuma_mcr_gantry"
