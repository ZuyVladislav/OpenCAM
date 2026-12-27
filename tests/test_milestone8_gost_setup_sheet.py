"""Milestone 8 verification tests: GOST ESKD/ESTD setup sheet (T/D/H, G54-G59, <=1% time, 3D sketches)."""

from __future__ import annotations

from pathlib import Path

from opencam.cam import build_auto_project, calculate_project
from opencam.geometry import (
    FittingParams,
    PocketPlateParams,
    analyze_part,
    generate_fitting_step,
    generate_pocket_plate_step,
    load_part,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.reports import build_setup_sheet_data, generate_setup_sheet_html
from opencam.simulation import estimate_cldata_cycle_time


def test_gost_setup_sheet_tdh_wcs_trapezoidal_and_sketches(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(afr, part_file=str(step_path), machine_key="haas_sl30", postprocessor="haas")
    mach = get_machine_profile("haas_sl30")
    tps = calculate_project(proj, mesh=loaded.mesh)
    reps = {
        s.id: verify_gcode(get_postprocessor("haas").post_process(tps[s.id], mach, wcs_code=s.wcs.code), dialect="haas", machine=mach)
        for s in proj.setups
    }

    data = build_setup_sheet_data(proj, tps, gcode_reports=reps, machine=mach, lang="ru")
    assert len(data.tools) >= 1
    assert all(t.length_offset_h == t.offset and t.radius_offset_d == t.offset for t in data.tools)
    assert len(data.wcs_table) == len(proj.setups)
    assert {w.wcs_code for w in data.wcs_table}.issubset({"G54", "G55", "G56", "G57", "G58", "G59"})

    for s in proj.setups:
        ct = estimate_cldata_cycle_time(tps[s.id], machine=mach)
        row = next(r for r in data.setups if r.setup_id == s.id)
        err_pct = 100.0 * abs(row.trapezoidal_cycle_time_sec - ct.total_time_sec) / max(ct.total_time_sec, 1e-6)
        assert err_pct <= 1.0
        assert "cutting_sec" in row.cycle_time_breakdown
        assert "tool_change_sec" in row.cycle_time_breakdown

    html = generate_setup_sheet_html(proj, tps, gcode_reports=reps, machine=mach, lang="ru")
    assert "G54-G59" in html
    assert "ГОСТ 2.104" in html
    assert "H0" in html and "D0" in html
    assert html.count("<svg ") >= len(proj.setups)
    assert "background:#ffffff" in html or "background: #ffffff" in html
    # Zero emojis / CDN dependencies
    assert "https://" not in html and "http://" not in html
    for emoji in ("🚀", "✨", "✦", "🔥"):
        assert emoji not in html


def test_gost_setup_sheet_two_sided_milling_sketches(tmp_path: Path) -> None:
    step_path = generate_pocket_plate_step(tmp_path / "plate.step", PocketPlateParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(afr, part_file=str(step_path), machine_key="haas_vf2_mill", postprocessor="fanuc")
    s1 = proj.setups[0]
    s1.wcs.code = "G54"
    s2 = s1.model_copy(deep=True)
    s2.id = "setup_2"
    s2.name = "Setup 2 (Flipped)"
    s2.program_number = s1.program_number + 1
    s2.wcs.code = "G55"
    s2.wcs.flipped = True
    proj.setups.append(s2)

    mach = get_machine_profile("haas_vf2_mill")
    tps = calculate_project(proj, mesh=loaded.mesh)
    html = generate_setup_sheet_html(proj, tps, machine=mach, lang="ru")
    assert html.count('class="setup-sketch"') == 2
    assert "G54" in html and "G55" in html
    assert "Переворот" in html or "Flipped" in html
