"""Regression test: never emit a synthetic 30-deg 3+2 pocket on real B-Rep tilted geometry."""

from __future__ import annotations

from opencam.cam.auto_process import build_auto_project
from opencam.geometry.analyzer import DetectedTiltedHole, DetectedTiltedPlane, PartAnalysis


def test_no_dummy_3plus2_pocket_when_tilted_planes_filtered_out() -> None:
    analysis = PartAnalysis(
        part_name="tilted_brep_part",
        is_rotational=False,
        spindle_axis="Z",
        total_length=30.0,
        max_outer_diameter=60.0,
        min_z=0.0,
        max_z=30.0,
        volume_mm3=50000.0,
        estimated_mass_kg_steel=0.39,
        recommended_stock_kind="box",
        recommended_stock_diameter=60.0,
        recommended_stock_length=30.0,
        tilted_planes=[
            DetectedTiltedPlane(
                normal=(0.0, -0.707107, -0.707107),  # underside face (nz < 0.05) -> filtered out
                origin=(0.0, 0.0, 5.0),
                width=10.0,
                length=10.0,
                area=100.0,
                depth=2.0,
                tilt_angle_deg=135.0,
                c_angle_deg=0.0,
                contour_2d=[[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]],
            )
        ],
    )
    proj = build_auto_project(analysis, machine_key="dmu50_5axis")
    op_ids = [o.id for o in proj.setups[0].operations]
    assert not any(oid.endswith("_3plus2") for oid in op_ids)


def test_no_dummy_3plus2_pocket_when_only_underside_tilted_holes_exist() -> None:
    analysis = PartAnalysis(
        part_name="underside_holes_part",
        is_rotational=False,
        spindle_axis="Z",
        total_length=25.0,
        max_outer_diameter=50.0,
        min_z=0.0,
        max_z=25.0,
        volume_mm3=35000.0,
        estimated_mass_kg_steel=0.27,
        recommended_stock_kind="box",
        recommended_stock_diameter=50.0,
        recommended_stock_length=25.0,
        tilted_holes=[
            DetectedTiltedHole(
                diameter=6.0,
                depth=12.0,
                x=0.0,
                y=0.0,
                z=2.0,
                axis=(0.0, 0.0, -1.0),
                tilt_angle_deg=180.0,
                c_angle_deg=0.0,
            )
        ],
    )
    proj = build_auto_project(analysis, machine_key="dmu50_5axis")
    op_ids = [o.id for o in proj.setups[0].operations]
    assert not any(oid.endswith("_3plus2") for oid in op_ids)
