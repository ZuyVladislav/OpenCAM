"""Milestone 19: Strict G-code & Postprocessor Audit across 9 CNC dialects x 50 STEP parts."""

from __future__ import annotations

from pathlib import Path

from opencam.benchmarks import (
    ALL_9_DIALECTS,
    default_50_sprutcam_parity_cases,
    run_sprutcam_parity_50_benchmark,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import verify_gcode


def test_verifier_catches_rotary_jump_and_missing_g71_labels() -> None:
    # 1. Artificial rotary jump > 45 deg in cutting move
    nc_jump = "\n".join(
        [
            "%",
            "O1001 (JUMP TEST)",
            "G17 G21 G40 G49 G80 G90",
            "G54 G00 X0. Y0. Z50. A0. C0.",
            "G01 Z10. F500.",
            "G01 X10. Y10. A10. C65. F500.",
            "G53 G00 Z0.",
            "M30",
            "%",
        ]
    )
    rep_jump = verify_gcode(nc_jump, dialect="haas", machine=get_machine_profile("haas_umc750_5axis"))
    assert rep_jump.rotary_jumps >= 1
    assert rep_jump.max_rotary_step_deg >= 60.0
    assert any(i.code == "ROTARY_AXIS_JUMP" for i in rep_jump.issues)

    # 2. Artificial broken G71 P/Q contour reference
    nc_bad_pq = "\n".join(
        [
            "%",
            "O1002 (G71 TEST)",
            "G18 G21 G40 G80 G99",
            "G71 P100 Q999 U0.5 W0.2 D1.5 F0.25",
            "N100 G00 X20.",
            "G01 Z-20. F0.2",
            "G28 U0.",
            "G28 W0.",
            "M30",
            "%",
        ]
    )
    rep_pq = verify_gcode(nc_bad_pq, dialect="fanuc", machine=get_machine_profile("fanuc_0itf_turnmill"))
    assert not rep_pq.valid
    assert any(i.code == "G71_MISSING_PQ_LABEL" for i in rep_pq.issues)


def test_strict_audit_9_controllers_x_50_parts(tmp_path: Path) -> None:
    out_dir = tmp_path / "audit19"
    cases = default_50_sprutcam_parity_cases()
    report = run_sprutcam_parity_50_benchmark(out_dir, cases=cases, export_nc=True, run_simulation=False)
    assert report.passed_cases == 50
    assert report.passed_dialect_checks == report.total_dialect_checks

    checked = 0
    header_fails: list[str] = []
    retract_fails: list[str] = []
    balance_fails: list[str] = []
    jump_fails: list[str] = []

    case_by_id = {c.case_id: c for c in cases}
    for nc_file in sorted(out_dir.rglob("nc/*.*")):
        cid = nc_file.parent.parent.name
        spec = case_by_id[cid]
        dial = nc_file.stem.split("_")[-1]
        assert dial in ALL_9_DIALECTS
        mach = get_machine_profile(spec.machine_key)
        rep = verify_gcode(nc_file.read_text(encoding="utf-8"), dialect=dial, machine=mach)
        checked += 1

        if dial != "heidenhain" and not rep.has_safety_header:
            header_fails.append(f"{cid}/{nc_file.name}")
        if not rep.has_safe_retract:
            retract_fails.append(f"{cid}/{nc_file.name}")
        if not (
            rep.valid
            and rep.has_program_end
            and rep.polar_balanced
            and rep.rtcp_balanced
            and rep.tilted_plane_balanced
            and rep.hsm_balanced
            and rep.tnrc_balanced
            and rep.tool_length_balanced
        ):
            balance_fails.append(f"{cid}/{nc_file.name}: {[i.code for i in rep.issues]}")
        if rep.rotary_jumps > 0:
            jump_fails.append(f"{cid}/{nc_file.name}: jumps={rep.rotary_jumps} max={rep.max_rotary_step_deg}")

    assert checked >= 700
    assert not header_fails, f"Missing safety headers: {header_fails[:5]}"
    assert not retract_fails, f"Missing safe retracts: {retract_fails[:5]}"
    assert not balance_fails, f"Modal balance errors: {balance_fails[:5]}"
    assert not jump_fails, f"Rotary axis jumps detected: {jump_fails[:5]}"
