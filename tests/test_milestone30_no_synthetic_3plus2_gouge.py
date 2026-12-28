"""Regression test: no synthetic 3+2 pocket gouging steep-walled B-Rep parts."""
from __future__ import annotations

from opencam.cam.auto_process import build_auto_project
from opencam.geometry.analyzer import DetectedTiltedPlane, PartAnalysis
from opencam.models.project import OperationKind


def test_steep_tilted_planes_do_not_trigger_dummy_30deg_pocket() -> None:
    analysis = PartAnalysis(
        part_name="steep_housing.step",
        is_rotational=False,
        part_category="milling_5axis",
        max_outer_diameter=180.0,
        total_length=22.6,
        min_x=0.0,
        max_x=72.0,
        min_y=0.0,
        max_y=56.0,
        min_z=0.0,
        max_z=22.6,
        volume_mm3=28208.0,
        estimated_mass_kg_steel=0.22,
        tilted_planes=[
            DetectedTiltedPlane(
                origin=(4.44, 33.5, 13.04),
                normal=(-0.994734, 0.0, 0.102487),
                tilt_angle_deg=84.12,
                c_angle_deg=180.0,
                width=31.0,
                length=7.05,
                area=218.46,
                is_pocket=True,
                depth=10.0,
                contour_2d=[(-15.5, -3.5), (15.5, -3.5), (15.5, 3.5), (-15.5, 3.5)],
            )
        ],
    )
    proj = build_auto_project(analysis, machine_key="haas_umc750_5axis", postprocessor="haas")
    ops = proj.setups[0].operations
    assert not any(op.id.endswith("_3plus2") and op.kind == OperationKind.MILL_3PLUS2_INDEXED for op in ops)
    assert any(op.kind == OperationKind.MILL_5AXIS_SURFACE for op in ops)
