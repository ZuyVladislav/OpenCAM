"""Regression tests for CNC postprocessor parity, safe retracts, TNRC, G71/CYCLE83/TRANSMIT/G112, and hex bar stock."""

from __future__ import annotations

import math
import re
from pathlib import Path

from opencam.cam.auto_process import build_auto_project
from opencam.cam.engine import calculate_project
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.generator import generate_fitting_step
from opencam.geometry.loader import load_part
from opencam.models.machines import get_machine_profile
from opencam.postprocessors.base import PostProcessorConfig, get_postprocessor
from opencam.postprocessors.verifier import verify_gcode


def _build_fitting_analysis(tmp_path: Path):
    step = tmp_path / "fitting_parity.step"
    generate_fitting_step(step)
    return analyze_part(load_part(step)), str(step)


def test_haas_g112_radial_x_and_safe_toolchange_retract(tmp_path: Path) -> None:
    analysis, step = _build_fitting_analysis(tmp_path)
    proj = build_auto_project(analysis, part_file=step, machine_key="haas_sl30", use_tnrc=True)
    tps = calculate_project(proj)
    machine = get_machine_profile("haas_sl30")
    post = get_postprocessor("haas")

    # Setup 1 with G53 retract mode: verify split G53 X / G53 Z BEFORE Txx and G80 after G83
    nc1 = post.post_process(tps["setup_1"], machine, "G54", PostProcessorConfig(retract_mode="G53"))
    rep1 = verify_gcode(nc1, dialect="haas", machine=machine)
    assert rep1.valid, f"HAAS Setup 1 errors: {rep1.issues}"
    assert "G53 G00 X0. Z0." not in nc1
    assert "G53 G00 X0." in nc1 and "G53 G00 Z0." in nc1
    # Verify retract appears BEFORE every T-word tool change
    lines = [ln.strip() for ln in nc1.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if re.match(r"^T\d{3,4}$", ln):
            prev_window = "\n".join(lines[max(0, i - 4) : i])
            assert "G53 G00 Z0." in prev_window, f"Tool change {ln} at line {i+1} not preceded by G53 retract"
    # Verify G80 follows G83
    for i, ln in enumerate(lines):
        if ln.startswith("G83 "):
            assert lines[i + 1] == "G80"

    # Setup 2: verify HAAS G112 polar coordinates use radial (1x) X, not 2x stretched X
    nc2 = post.post_process(tps["setup_2"], machine, "G54", PostProcessorConfig(retract_mode="G28"))
    rep2 = verify_gcode(nc2, dialect="haas", machine=machine)
    assert rep2.valid, f"HAAS Setup 2 errors: {rep2.issues}"
    in_g112 = False
    polar_xs: list[float] = []
    for ln in nc2.splitlines():
        s = ln.strip()
        if s == "G112":
            in_g112 = True
            continue
        if s == "G113":
            in_g112 = False
            continue
        if in_g112:
            m = re.search(r"\bX([+-]?\d+(?:\.\d*)?)", s)
            if m:
                polar_xs.append(abs(float(m.group(1))))
    assert polar_xs, "Expected X coordinates inside HAAS G112"
    # Circumscribed hex + endmill + safe approach ~ 27..31 mm radial; 2x bug produced 48.5+ mm!
    assert max(polar_xs) < 35.0, f"HAAS G112 X appears diameter-doubled: max |X|={max(polar_xs)}"


def test_sinumerik_transmit_diamof_cycle83_and_rough_passes(tmp_path: Path) -> None:
    analysis, step = _build_fitting_analysis(tmp_path)
    proj = build_auto_project(
        analysis,
        part_file=step,
        machine_key="sinumerik_840d_turnmill",
        use_g71=True,
        use_g76=True,
        use_tnrc=True,
    )
    tps = calculate_project(proj)
    machine = get_machine_profile("sinumerik_840d_turnmill")
    post = get_postprocessor("sinumerik")

    mpf1 = post.post_process(tps["setup_1"], machine, "G54", PostProcessorConfig(retract_mode="G53"))
    rep1 = verify_gcode(mpf1, dialect="sinumerik", machine=machine)
    assert rep1.valid, f"Sinumerik Setup 1 errors: {rep1.issues}"
    assert "G71" not in rep1.cycles_detected, "Metric G71 header must not be detected as roughing cycle"
    assert "CYCLE83" in rep1.cycles_detected
    assert "CYCLE97" in rep1.cycles_detected
    assert "G53 G0 X0." in mpf1 and "G53 G0 Z0." in mpf1
    # Ensure rough turning emitted multiple passes (not a single plunge)
    assert mpf1.count("G1 Z-") >= 4

    mpf2 = post.post_process(tps["setup_2"], machine, "G54", PostProcessorConfig(retract_mode="SUPA"))
    rep2 = verify_gcode(mpf2, dialect="sinumerik", machine=machine)
    assert rep2.valid, f"Sinumerik Setup 2 errors: {rep2.issues}"
    assert "TRANSMIT\nDIAMOF\nG17" in mpf2
    assert "TRAFOOF\nDIAMON\nG18" in mpf2


def test_hex_bar_stock_clears_circumscribed_corners(tmp_path: Path) -> None:
    analysis, step = _build_fitting_analysis(tmp_path)
    proj = build_auto_project(analysis, part_file=step, machine_key="haas_sl30", hex_bar_stock=True)
    tps = calculate_project(proj)
    machine = get_machine_profile("haas_sl30")
    post = get_postprocessor("haas")
    nc1 = post.post_process(tps["setup_1"], machine, "G54")

    circum_d = analysis.hex_features[0].across_flats * 2.0 / math.sqrt(3.0)
    # Rapid approach moves in groove/facing must clear circumscribed hex diameter (~36.95 mm)
    for ln in nc1.splitlines():
        s = ln.strip()
        if "G00" in s and "Z-" in s and "X" in s and "G28" not in s and "G53" not in s:
            xm = re.search(r"\bX([+-]?\d+(?:\.\d*)?)", s)
            if xm:
                xv = float(xm.group(1))
                assert xv >= circum_d + 0.5, f"Rapid move {s} inside circumscribed hex diameter {circum_d:.2f}"


def test_haas_g71_type1_monotonic_and_g40_safe_leadout(tmp_path: Path) -> None:
    analysis, step = _build_fitting_analysis(tmp_path)
    proj = build_auto_project(
        analysis, part_file=step, machine_key="haas_sl30", use_g71=True, use_tnrc=True
    )
    tps = calculate_project(proj)
    machine = get_machine_profile("haas_sl30")
    post = get_postprocessor("haas")

    for sid in ("setup_1", "setup_2"):
        nc = post.post_process(tps[sid], machine, "G54")
        rep = verify_gcode(nc, dialect="haas", machine=machine)
        assert rep.valid, f"{sid} G71+TNRC errors: {rep.issues}"
        # N100 must be X-only (Type I G71, no Z word on N100)
        n100_lines = [ln.strip() for ln in nc.splitlines() if ln.strip().startswith("N100 ")]
        assert n100_lines, f"Missing N100 in {sid}"
        assert "Z" not in n100_lines[0], f"N100 should be Type I (X only), got: {n100_lines[0]}"

        # Verify G40 lead-out moves in +Z (never deeper into -Z shoulder)
        lines = [ln.strip() for ln in nc.splitlines() if ln.strip()]
        prev_z = 0.0
        for ln in lines:
            zm = re.search(r"\bZ([+-]?\d+(?:\.\d*)?)", ln)
            if "G40" in ln and zm:
                z_out = float(zm.group(1))
                assert z_out >= prev_z - 1e-3, f"G40 plunged deeper in -Z ({z_out} < {prev_z}): {ln}"
            if zm and "G28" not in ln and "G53" not in ln:
                prev_z = float(zm.group(1))


def test_verifier_catches_real_controller_hazards() -> None:
    # 1. Sinumerik TRANSMIT without DIAMOF
    bad_transmit = ";_N_TEST_MPF\nG18 G71 G90 G95 DIAMON G54\nTRANSMIT\nG17\nG1 X24. Y0. F500.\nTRAFOOF\nM30\n"
    r1 = verify_gcode(bad_transmit, dialect="sinumerik")
    assert not r1.valid and any(i.code == "TRANSMIT_WITHOUT_DIAMOF" for i in r1.issues)

    # 2. Sinumerik CYCLE83 inline feed + positive FDEP + G18 plane
    bad_c83 = ";_N_TEST_MPF\nG18 G71 G90 G95 DIAMON G54\nF0.1 CYCLE83(10.,0.,2.,-63.,,10.,,1,0,0,1,1)\nM30\n"
    r2 = verify_gcode(bad_c83, dialect="sinumerik")
    codes2 = {i.code for i in r2.issues}
    assert {"CYCLE83_INLINE_FEED", "CYCLE83_POSITIVE_FDEP", "CYCLE83_WRONG_PLANE"}.issubset(codes2)

    # 3. HAAS G53 dogleg and G83 without G80
    bad_haas = "%\nO1000\nG53 G00 X0. Z0.\nG83 Z-20. R5. F0.1 Q5.\nM30\n%\n"
    r3 = verify_gcode(bad_haas, dialect="haas")
    codes3 = {i.code for i in r3.issues}
    assert {"G53_DOGLEG_RETRACT", "DRILL_CYCLE_NO_G80"}.issubset(codes3)
