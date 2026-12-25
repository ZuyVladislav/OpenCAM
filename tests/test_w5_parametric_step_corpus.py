"""End-to-end regression test for the 20-part parametric OpenCASCADE STEP corpus."""

from __future__ import annotations

from pathlib import Path

from opencam.benchmarks import default_20_step_corpus, run_step_corpus_benchmark


def test_20_part_parametric_step_corpus_all_pass(tmp_path: Path) -> None:
    cases = default_20_step_corpus()
    assert len(cases) == 20
    categories = {c.category for c in cases}
    assert categories == {"turning", "millturn", "mill_3axis", "mill_5axis", "drill_tap_groove"}

    rep = run_step_corpus_benchmark(tmp_path / "step_corpus", cases=cases)
    failures = [f"{c.case_id}: {c.failure_reasons}" for c in rep.cases if not c.passed]
    assert rep.all_passed, f"STEP corpus failures ({rep.passed_cases}/{rep.total_cases}):\n" + "\n".join(failures)
    assert rep.passed_cases == 20
    assert (tmp_path / "step_corpus" / "step_corpus_report.json").exists()
