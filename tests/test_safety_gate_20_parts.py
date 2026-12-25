"""20-Part Industrial Safety Gate regression test (Turning, C-Axis, Drilling/Tapping, HSM/Rest, 3+2 Voxel IPW)."""

from __future__ import annotations

from pathlib import Path

from opencam.benchmarks import default_20_safety_gate_cases, run_safety_gate
from opencam.postprocessors import verify_gcode


def test_tnrc_unbalanced_caught_by_verifier():
    bad = "%\nO1001\nG00 X30. Z2.\nG01 G42 X27. Z-10. F0.15\nG28 U0. W0.\nM30\n%\n"
    rep = verify_gcode(bad, dialect="haas")
    assert not rep.valid
    assert not rep.tnrc_balanced
    assert any(i.code == "TNRC_UNBALANCED" for i in rep.issues)

    good = "%\nO1001\nG00 X30. Z2.\nG01 G42 X27. Z-10. F0.15\nG01 G40 X32. Z2.\nG53 G00 X0.\nG53 G00 Z0.\nM30\n%\n"
    rep_ok = verify_gcode(good, dialect="haas")
    assert rep_ok.valid
    assert rep_ok.tnrc_balanced
    assert rep_ok.has_safe_retract


def test_20_part_industrial_safety_gate_passes_zero_collisions(tmp_path: Path):
    cases = default_20_safety_gate_cases()
    assert len(cases) == 20
    rep = run_safety_gate(tmp_path / "sg20", cases=cases)

    failures = [f"{c.case_id}: {c.failure_reasons}" for c in rep.cases if not c.passed]
    assert rep.all_passed, f"Safety Gate failures ({rep.passed_cases}/{rep.total_cases}):\n" + "\n".join(failures)
    assert rep.passed_cases == 20
    assert (tmp_path / "sg20" / "safety_gate_report.md").exists()
    assert (tmp_path / "sg20" / "safety_gate_report.json").exists()
