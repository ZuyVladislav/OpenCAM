"""Milestone 26 PR 4 tests: thread chuck clamp guard, small-nut 3-axis fallback, and narrow hex guard."""

from __future__ import annotations

from opencam.cam.auto_process import auto_select_machine, build_auto_project
from opencam.geometry.analyzer import (
    DetectedHex,
    DetectedThread,
    DetectedTiltedPlane,
    PartAnalysis,
)
from opencam.models.project import OperationKind


def test_full_length_bar_thread_clamped_before_chuck() -> None:
    # Smooth 24x50 bar where a full-length M24x2 thread spans 0..50 mm
    bar = PartAnalysis(
        part_name="round_bar_24x50",
        is_rotational=True,
        max_outer_diameter=24.0,
        total_length=50.0,
        min_z=0.0,
        max_z=50.0,
        volume_mm3=22619.0,
        estimated_mass_kg_steel=0.18,
        recommended_stock_diameter=28.0,
        threads=[
            DetectedThread(
                nominal_diameter=24.0,
                pitch=2.0,
                z_start=0.0,
                z_end=50.0,
                length=50.0,
                designation="M24x2",
            )
        ],
    )
    proj = build_auto_project(bar, machine_key="haas_sl30")
    s1 = proj.setups[0]
    chuck_lim = float(s1.wcs.chuck_z_limit or -1e9)
    for op in s1.operations:
        if op.kind == OperationKind.LATHE_OD_THREAD:
            assert float(op.params["z_end"]) > chuck_lim + 2.0


def test_small_part_with_only_inner_wire_planes_routes_to_3axis() -> None:
    # Tiny T-nut with only inner-wire tilted planes must not trigger a 24x24 3+2 fallback pocket
    tp_island = DetectedTiltedPlane(
        origin=(0.0, 0.0, 4.0),
        normal=(0.0, 0.5, 0.866025),
        tilt_angle_deg=30.0,
        c_angle_deg=90.0,
        width=12.0,
        length=12.0,
        area=120.0,
        contour_2d=[(-6.0, -6.0), (6.0, -6.0), (6.0, 6.0), (-6.0, 6.0)],
        has_inner_wires=True,
    )
    t_nut = PartAnalysis(
        part_name="t_nut_22mm",
        is_rotational=False,
        max_outer_diameter=22.6,
        total_length=7.1,
        min_z=0.0,
        max_z=7.1,
        volume_mm3=1800.0,
        estimated_mass_kg_steel=0.014,
        recommended_stock_diameter=26.0,
        tilted_planes=[tp_island],
    )
    assert auto_select_machine(t_nut) == "haas_vf2_mill"

    # Huge 2.9 m pallet exceeds 5-axis tilting envelopes -> routed to 3-axis gantry
    pallet = PartAnalysis(
        part_name="eur_pallet",
        is_rotational=False,
        max_outer_diameter=2867.9,
        total_length=144.0,
        min_z=0.0,
        max_z=144.0,
        volume_mm3=1e7,
        estimated_mass_kg_steel=25.0,
        recommended_stock_diameter=2875.0,
        tilted_planes=[
            DetectedTiltedPlane(
                origin=(0.0, 0.0, 100.0),
                normal=(0.0, 0.5, 0.866025),
                tilt_angle_deg=30.0,
                c_angle_deg=90.0,
                width=40.0,
                length=40.0,
                area=1600.0,
                contour_2d=[(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)],
            )
        ],
    )
    assert auto_select_machine(pallet) == "okuma_mcr_gantry"


def test_short_narrow_socket_screw_skips_unreachable_u2_hex_mill() -> None:
    screw = PartAnalysis(
        part_name="screw_m8x16",
        is_rotational=True,
        max_outer_diameter=13.0,
        total_length=24.0,
        min_z=0.0,
        max_z=24.0,
        volume_mm3=1500.0,
        estimated_mass_kg_steel=0.012,
        recommended_stock_diameter=16.0,
        hex_features=[
            DetectedHex(
                sides=6,
                across_flats=13.0,
                circumscribed_diameter=15.01,
                z_start=0.0,
                z_end=8.0,
                width=8.0,
                phase_angle_deg=0.0,
            )
        ],
    )
    proj = build_auto_project(screw, machine_key="haas_sl30")
    if len(proj.setups) > 1:
        u2_ops = proj.setups[1].operations
        assert not any(
            op.kind == OperationKind.MILLTURN_HEX_C_AXIS and float(op.params.get("z_top", 0.0)) < -15.0
            for op in u2_ops
        )
