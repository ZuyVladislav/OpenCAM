"""Tests for Milestone 37 PR1: Sinumerik CR= arc verification, unbounded Bnd_Box guard & XXL gantry machine."""

from __future__ import annotations

from opencam.cam.auto_process import auto_select_machine
from opencam.geometry.analyzer import PartAnalysis
from opencam.models.machines import get_machine_profile
from opencam.postprocessors.iso_verifier import verify_iso6983


def test_iso_verifier_accepts_sinumerik_cr_arc_radius() -> None:
    gcode = "\n".join(
        [
            "; _N_TEST_CR_MPF",
            "G54 G18 G90 G40 G95",
            "T1 D1",
            "G96 S180 M03",
            "G00 X100. Z2.",
            "G01 Z-1. F0.2",
            "G03 X110. Z-6. CR=5.",
            "G00 X140. Z50.",
            "M05",
            "M30",
        ]
    )
    rep = verify_iso6983(gcode, dialect="sinumerik")
    assert rep.valid, rep.model_dump()
    assert rep.arcs_checked == 1

    # Undersized CR= radius must still be rejected geometrically
    bad_gcode = gcode.replace("CR=5.", "CR=1.0")
    bad_rep = verify_iso6983(bad_gcode, dialect="sinumerik")
    assert not bad_rep.valid
    assert any("ARC_" in i.code for i in bad_rep.issues)


def test_gantry_limits_and_xxl_autoselect() -> None:
    gantry = get_machine_profile("okuma_mcr_gantry")
    assert gantry.axis_limits.z_max >= 1000.0
    assert gantry.axis_limits.x_max >= 2500.0

    xxl = get_machine_profile("waldrich_gantry_xl")
    assert xxl.axis_limits.x_max >= 15000.0
    assert xxl.axis_limits.z_max >= 6000.0

    # Large non-rotational part within MCR gantry envelope
    a_med = PartAnalysis(
        part_name="tank_1600",
        is_rotational=False,
        max_outer_diameter=1600.0,
        total_length=820.0,
        min_z=0.0,
        max_z=820.0,
        volume_mm3=1e8,
        estimated_mass_kg_steel=785.0,
    )
    assert auto_select_machine(a_med) == "okuma_mcr_gantry"

    # Extra-large structural part (>2400 mm span) selects XXL gantry
    a_xxl = PartAnalysis(
        part_name="bridge_14m",
        is_rotational=False,
        max_outer_diameter=14000.0,
        total_length=4000.0,
        min_z=0.0,
        max_z=4000.0,
        volume_mm3=1e10,
        estimated_mass_kg_steel=78500.0,
    )
    assert auto_select_machine(a_xxl) == "waldrich_gantry_xl"
