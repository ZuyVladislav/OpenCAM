"""Milestone 15 verification tests: Wire EDM 2/4-axis, Thread Milling & 3D Deburr/Chamfer (v3.9)."""

from __future__ import annotations

import math

from opencam.cam import (
    Deburr3DConfig,
    ThreadMillConfig,
    WireEdmConfig,
    generate_3d_deburr_chamfer_toolpath,
    generate_thread_milling_toolpath,
    generate_wire_edm_program,
)
from opencam.models.cldata import SetupToolpath
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode


def test_wire_edm_2axis_and_4axis_taper() -> None:
    square = [(10.0, 0.0), (10.0, 20.0), (-10.0, 20.0), (-10.0, 0.0)]
    nc2, rep2 = generate_wire_edm_program(square, WireEdmConfig(mode="2axis", skim_passes=2))
    assert rep2.valid, rep2.issues
    assert rep2.pass_count == 3
    assert rep2.comp_balanced and rep2.has_program_end
    assert "M20" in nc2 and "M21" in nc2

    nc4, rep4 = generate_wire_edm_program(
        square,
        WireEdmConfig(mode="4axis_taper", thickness_mm=25.0, taper_angle_deg=5.0, skim_passes=1),
    )
    assert rep4.valid, rep4.issues
    assert rep4.max_uv_mm > 1.0
    assert "U" in nc4 and "V" in nc4


def test_thread_milling_and_3d_deburr_gcode_and_backplot() -> None:
    tm = generate_thread_milling_toolpath(
        ThreadMillConfig(nominal_diameter_mm=24.0, pitch_mm=2.0, depth_mm=12.0, radial_passes=2)
    )
    assert tm.cutting_length_mm > 50.0

    edge_3d = [
        (25.0 * math.cos(k * math.pi / 8.0), 25.0 * math.sin(k * math.pi / 8.0), 2.5 * math.sin(k * math.pi / 4.0))
        for k in range(17)
    ]
    deb = generate_3d_deburr_chamfer_toolpath(edge_3d, Deburr3DConfig(chamfer_size_mm=0.6))
    assert deb.cutting_length_mm > 50.0

    for tp in (tm, deb):
        stp = SetupToolpath(setup_id="s1", setup_name="Spec", operations=[tp])
        for dialect, mkey in [("fanuc", "haas_vf2_mill"), ("baltsystem", "baltsystem_nc310_mill")]:
            m = get_machine_profile(mkey)
            nc = get_postprocessor(dialect).post_process(stp, m)
            rep = verify_gcode(nc, dialect=dialect, machine=m)
            assert rep.valid, f"{tp.operation_id}/{dialect} invalid: {rep.issues}"
            bp = backplot_gcode(nc, dialect=dialect, machine=m)
            assert bp.valid, f"{tp.operation_id}/{dialect} backplot invalid: {bp.issues}"
