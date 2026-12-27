"""Milestone v2.9 verification suite: 20-part 5-axis STEP Safety Gate with fixtures, clamps & BVH."""

from __future__ import annotations

from pathlib import Path

from opencam.benchmarks import default_20_5axis_safety_gate_cases, run_5axis_safety_gate


def test_5axis_20part_safety_gate_all_pass(tmp_path: Path) -> None:
    cases = default_20_5axis_safety_gate_cases()
    assert len(cases) == 20
    report = run_5axis_safety_gate(tmp_path / "sg5x", cases=cases)
    failed = [c for c in report.cases if not c.passed]
    assert report.all_passed, (
        f"5-Axis Safety Gate {report.passed_cases}/{report.total_cases} passed; failures: "
        + "; ".join(f"{c.case_id}: {c.failure_reasons}" for c in failed)
    )
    assert all(c.axis_limits_ok for c in report.cases)
    assert all(c.collision_free for c in report.cases)
    assert all(c.backplot_valid and c.backplot_matched for c in report.cases)


def test_5axis_safety_gate_non_vacuous_fixture_collision_detection(tmp_path: Path) -> None:
    """Confirm overhead clamp collides without auto_tilt_optimize and clears with auto_tilt_optimize=True."""
    base_case = next(c for c in default_20_5axis_safety_gate_cases() if c.case_id == "F5X07_rtcp_dome_dmu50_sinumerik_clamp_x")
    unopt = base_case.model_copy(update={"use_auto_tilt": False, "case_id": "F5X07_unoptimized_check"})
    rep = run_5axis_safety_gate(tmp_path / "sg5x_neg", cases=[unopt])
    assert rep.total_cases == 1
    assert not rep.cases[0].collision_free, "Expected BVH to catch overhead clamp collision without auto-tilt!"
    assert rep.cases[0].fixture_collisions > 0
