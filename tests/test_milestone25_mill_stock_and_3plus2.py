"""Regression tests for thin-plate mill stock alignment, 3+2 cutter sizing, and hex mill reach."""

from __future__ import annotations

from opencam.cam.auto_process import build_auto_project
from opencam.geometry.analyzer import (
    DetectedCylinder,
    DetectedHex,
    DetectedTiltedPlane,
    PartAnalysis,
)


def _thin_plate_analysis(thickness: float = 3.0) -> PartAnalysis:
    return PartAnalysis(
        part_name="thin_plate_test",
        is_rotational=False,
        spindle_axis="Z",
        total_length=thickness,
        max_outer_diameter=80.0,
        min_z=0.0,
        max_z=thickness,
        volume_mm3=80.0 * 60.0 * thickness,
        estimated_mass_kg_steel=0.1,
        recommended_stock_kind="box",
        recommended_stock_diameter=80.0,
        recommended_stock_length=thickness,
    )


def test_thin_plate_3axis_stock_matches_part_top_and_clamps_depth() -> None:
    analysis = _thin_plate_analysis(thickness=3.0)
    proj = build_auto_project(analysis, machine_key="haas_vf2_mill")
    setup = proj.setups[0]
    z_top_stock = setup.wcs.origin_z + setup.stock.height
    assert abs(z_top_stock - analysis.max_z) < 1e-3
    assert setup.stock.height <= 3.5

    for op in setup.operations:
        if op.id in ("m_op01_contour", "m_op02_pocket"):
            assert op.params["z_top"] <= z_top_stock + 1e-6
            assert op.params["z_bottom"] >= setup.wcs.origin_z


def test_3plus2_small_tilted_face_picks_compact_cutter_instead_of_d12() -> None:
    analysis = _thin_plate_analysis(thickness=20.0)
    analysis.tilted_planes = [
        DetectedTiltedPlane(
            normal=(0.0, 0.707107, 0.707107),
            origin=(0.0, 10.0, 15.0),
            width=3.0,
            length=3.0,
            area=9.0,
            depth=2.0,
            tilt_angle_deg=45.0,
            c_angle_deg=0.0,
            contour_2d=[[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]],
        )
    ]
    proj = build_auto_project(analysis, machine_key="dmu50_5axis")
    face_ops = [op for op in proj.setups[0].operations if "3plus2_face" in op.id]
    assert len(face_ops) == 1
    tool_map = {t.id: t for t in proj.tools}
    chosen_tool = tool_map[face_ops[0].tool_id]
    assert chosen_tool.diameter <= 3.0


def test_long_turning_part_extends_hex_endmill_reach() -> None:
    analysis = PartAnalysis(
        part_name="long_hex_bolt",
        is_rotational=True,
        spindle_axis="Z",
        total_length=220.0,
        max_outer_diameter=20.0,
        min_z=0.0,
        max_z=220.0,
        volume_mm3=40000.0,
        estimated_mass_kg_steel=0.31,
        recommended_stock_kind="cylinder",
        recommended_stock_diameter=22.0,
        recommended_stock_length=242.0,
        cylinders=[
            DetectedCylinder(
                diameter=10.0,
                length=200.0,
                z_start=0.0,
                z_end=200.0,
                is_internal=False,
                axis_offset=0.0,
            )
        ],
        hex_features=[
            DetectedHex(
                sides=6,
                across_flats=16.0,
                circumscribed_diameter=18.475,
                z_start=200.0,
                z_end=220.0,
                width=20.0,
            )
        ],
    )
    proj = build_auto_project(analysis, machine_key="haas_sl30")
    tool_map = {t.id: t for t in proj.tools}
    for s in proj.setups:
        for op in s.operations:
            if "hex_mill" in op.id:
                z_bot = float(op.params["z_bottom"])
                assert tool_map[op.tool_id].flute_length >= max(0.0, -z_bot) + 5.0
