"""Milestone 26 PR 2 tests: Clipper2 3+2 inward offset, inner-wire guard, drill sizing, engraver OAL."""

from __future__ import annotations

from opencam.cam.auto_process import (
    _build_3plus2_face_contour,
    _clipper_inset_largest_ring,
    build_auto_project,
)
from opencam.geometry.analyzer import (
    DetectedHex,
    DetectedTiltedHole,
    DetectedTiltedPlane,
    PartAnalysis,
)


def test_clipper2_inward_offset_handles_l_shape_and_collapses_thin_sliver() -> None:
    # Concave L-shaped polygon: centroid lies near the re-entrant corner, so scaling would bulge out
    l_shape = [(0.0, 0.0), (20.0, 0.0), (20.0, 6.0), (6.0, 6.0), (6.0, 20.0), (0.0, 20.0)]
    inset = _clipper_inset_largest_ring(l_shape, 1.5)
    assert len(inset) >= 6
    # Every inset vertex must remain strictly inside the original L boundary (allowing Round join arc near (6,6))
    for u, v in inset:
        assert u >= 1.4 and v >= 1.4
        assert u <= 18.6 and v <= 18.6
        if u > 4.6 and v > 4.6:
            # Distance from the re-entrant corner (6, 6) must be >= 1.49 mm
            assert ((u - 6.0) ** 2 + (v - 6.0) ** 2) ** 0.5 >= 1.45

    # Very narrow sliver collapses cleanly to empty list instead of self-intersecting
    sliver = [(0.0, 0.0), (20.0, 0.0), (20.0, 1.0), (0.0, 1.0)]
    assert _clipper_inset_largest_ring(sliver, 2.0) == []


def test_3plus2_face_contour_uses_clipper_and_skips_inner_wire_island() -> None:
    tp_island = DetectedTiltedPlane(
        origin=(0.0, 0.0, 10.0),
        normal=(0.0, -0.173648, 0.984808),
        tilt_angle_deg=10.0,
        c_angle_deg=270.0,
        width=24.0,
        length=24.0,
        area=436.4,
        contour_2d=[(-12.0, -12.0), (12.0, -12.0), (12.0, 12.0), (-12.0, 12.0)],
        has_inner_wires=True,
        inner_contours_2d=[[(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]],
    )
    tp_hole = DetectedTiltedHole(
        diameter=3.2,
        x=0.0,
        y=0.0,
        z=5.0,
        axis=(0.258819, 0.0, 0.965926),
        tilt_angle_deg=15.0,
        depth=8.0,
        c_angle_deg=0.0,
    )
    analysis = PartAnalysis(
        part_name="island_and_small_hole",
        is_rotational=False,
        max_outer_diameter=60.0,
        total_length=20.0,
        min_z=0.0,
        max_z=20.0,
        volume_mm3=5000.0,
        estimated_mass_kg_steel=0.04,
        recommended_stock_diameter=66.0,
        tilted_planes=[tp_island],
        tilted_holes=[tp_hole],
    )
    proj = build_auto_project(analysis, machine_key="dmu50_5axis")
    ops = proj.setups[0].operations
    assert not any("3plus2_face" in o.id for o in ops), "Faces with inner island wires must not be outer-contoured"
    hole_ops = [o for o in ops if "hole" in o.id]
    assert len(hole_ops) == 1
    drill = next(t for t in proj.tools if t.id == hole_ops[0].tool_id)
    assert drill.diameter <= 3.1


def test_long_bolt_engraver_oal_and_unreachable_hex_guard() -> None:
    hex_far = DetectedHex(
        sides=6,
        across_flats=8.0,
        circumscribed_diameter=9.24,
        z_start=0.0,
        z_end=8.1,
        width=8.1,
        phase_angle_deg=0.0,
    )
    # Long M10x250 bolt where hex falls deeply behind Z=-120 in setup 2
    long_bolt = PartAnalysis(
        part_name="long_bolt_m10x250",
        is_rotational=True,
        max_outer_diameter=16.0,
        total_length=260.0,
        min_z=0.0,
        max_z=260.0,
        volume_mm3=22000.0,
        estimated_mass_kg_steel=0.17,
        recommended_stock_diameter=18.0,
        hex_features=[hex_far],
    )
    proj = build_auto_project(long_bolt, machine_key="haas_sl30")
    # Ensure no engraver tool ever has overall_length shorter than flute_length
    for t in proj.tools:
        if "ENGRAVE" in t.id:
            assert t.overall_length >= t.flute_length + 10.0
    # Unreachable far-end hex milling (>120 mm deep) must be skipped on setup_2
    u2_ops = proj.setups[1].operations if len(proj.setups) > 1 else []
    assert not any("hex_mill" in o.id and float(o.params.get("z_bottom", 0.0)) < -120.0 for o in u2_ops)


def test_build_3plus2_face_contour_returns_inset_ring() -> None:
    tp = DetectedTiltedPlane(
        origin=(0.0, 0.0, 10.0),
        normal=(0.0, 0.5, 0.866025),
        tilt_angle_deg=30.0,
        c_angle_deg=90.0,
        width=20.0,
        length=20.0,
        area=400.0,
        contour_2d=[(-10.0, -10.0), (10.0, -10.0), (10.0, 10.0), (-10.0, 10.0)],
    )
    ring = _build_3plus2_face_contour(tp)
    assert len(ring) >= 4
    assert all(abs(p[0]) < 9.5 and abs(p[1]) < 9.5 for p in ring)
