"""Milestone 3 verification tests: Balt-System NC-210 / NC-310 postprocessor & verifier."""

from __future__ import annotations

from pathlib import Path

from opencam.cam import build_auto_project, calculate_project
from opencam.geometry import (
    FittingParams,
    PocketPlateParams,
    ShaftParams,
    analyze_part,
    generate_fitting_step,
    generate_pocket_plate_step,
    generate_shaft_step,
    load_part,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, list_postprocessors, verify_gcode
from opencam.simulation import (
    backplot_gcode,
    compare_backplot_to_toolpath,
    detect_gcode_dialect,
    estimate_gcode_cycle_time,
)


def test_baltsystem_registered_and_presets_available() -> None:
    keys = {p["key"] for p in list_postprocessors()}
    assert "baltsystem" in keys
    pp = get_postprocessor("baltsystem")
    assert pp.file_extension == ".nc"
    m_lathe = get_machine_profile("baltsystem_nc210_lathe")
    m_mill = get_machine_profile("baltsystem_nc310_mill")
    assert m_lathe.default_postprocessor == "baltsystem"
    assert m_mill.default_postprocessor == "baltsystem"


def test_baltsystem_nc210_shaft_step_roundtrip(tmp_path: Path) -> None:
    step_path = generate_shaft_step(tmp_path / "shaft.step", ShaftParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(
        afr,
        part_file=str(step_path),
        machine_key="baltsystem_nc210_lathe",
        postprocessor="baltsystem",
        use_g71=False,
        use_g76=False,
    )
    tps = calculate_project(proj, mesh=loaded.mesh)
    mach = get_machine_profile("baltsystem_nc210_lathe")
    pp = get_postprocessor("baltsystem")

    for setup in proj.setups:
        stp = tps[setup.id]
        gcode = pp.post_process(stp, mach, wcs_code=setup.wcs.code)
        assert "Balt-System NC-210" in gcode
        assert "(UAO," in gcode
        assert "G18 G71" in gcode
        assert "M06" in gcode
        assert "M30" in gcode
        assert detect_gcode_dialect(gcode) == "baltsystem"

        rep = verify_gcode(gcode, dialect="baltsystem", machine=mach)
        assert rep.valid, f"NC-210 verify failed on {setup.id}: {rep.issues}"
        assert "G71" not in rep.cycles_detected  # G71 is metric units on NC-210
        assert rep.tool_changes >= 1
        assert rep.has_program_end

        bp = backplot_gcode(gcode, dialect="baltsystem", machine=mach)
        assert bp.valid, f"NC-210 backplot failed on {setup.id}: {bp.issues}"
        assert bp.motion_blocks > 0
        assert bp.estimated_time_sec > 0.0

        ct = estimate_gcode_cycle_time(gcode, machine=mach, dialect="baltsystem")
        assert ct.total_time_sec > 0.0


def test_baltsystem_nc210_fitting_millturn_step(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(
        afr,
        part_file=str(step_path),
        machine_key="baltsystem_nc210_lathe",
        postprocessor="baltsystem",
        use_g71=True,
        use_g76=True,
    )
    tps = calculate_project(proj, mesh=loaded.mesh)
    mach = get_machine_profile("baltsystem_nc210_lathe")
    pp = get_postprocessor("baltsystem")

    for setup in proj.setups:
        gcode = pp.post_process(tps[setup.id], mach, wcs_code=setup.wcs.code)
        rep = verify_gcode(gcode, dialect="baltsystem", machine=mach)
        assert rep.valid, f"NC-210 fitting verify failed ({setup.id}): {rep.issues}"
        assert rep.polar_balanced
        assert rep.tnrc_balanced
        assert rep.has_safe_retract


def test_baltsystem_nc310_pocket_plate_step_roundtrip(tmp_path: Path) -> None:
    step_path = generate_pocket_plate_step(tmp_path / "pocket_plate.step", PocketPlateParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(
        afr,
        part_file=str(step_path),
        machine_key="baltsystem_nc310_mill",
        postprocessor="baltsystem",
    )
    tps = calculate_project(proj, mesh=loaded.mesh)
    setup = proj.setups[0]
    stp = tps[setup.id]
    mach = get_machine_profile("baltsystem_nc310_mill")
    gcode = get_postprocessor("baltsystem").post_process(stp, mach, wcs_code=setup.wcs.code)

    assert "Balt-System NC-310" in gcode
    assert "G17 G71" in gcode
    assert "M30" in gcode

    rep = verify_gcode(gcode, dialect="baltsystem", machine=mach)
    assert rep.valid, f"NC-310 verify failed: {rep.issues}"
    assert "G71" not in rep.cycles_detected
    assert rep.tnrc_balanced
    assert rep.has_safe_retract

    bp = backplot_gcode(gcode, dialect="baltsystem", machine=mach)
    assert bp.valid, f"NC-310 backplot failed: {bp.issues}"
    assert bp.motion_blocks > 0

    cmp_rep = compare_backplot_to_toolpath(bp, stp, machine=mach)
    assert cmp_rep.passed, f"NC-310 backplot mismatch: {cmp_rep.issues}"


def test_baltsystem_verifier_catches_lathe_g53_dogleg() -> None:
    mach = get_machine_profile("baltsystem_nc210_lathe")
    bad = "\n".join(
        [
            "; Balt-System NC-210",
            "G18 G71 G90 G95 G54",
            "T01.01 M06",
            "G53 G00 X0. Z0.",
            "M30",
        ]
    )
    rep = verify_gcode(bad, dialect="baltsystem", machine=mach)
    assert not rep.valid
    assert any(i.code == "G53_DOGLEG_RETRACT" for i in rep.issues)
