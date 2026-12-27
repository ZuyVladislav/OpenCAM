"""Milestone 5 verification tests: 10-part OpenCAM vs SprutCAM 20 parity benchmark suite."""

from __future__ import annotations

import json
from pathlib import Path

from opencam.benchmarks import (
    default_10_sprutcam_parity_cases,
    run_sprutcam_parity_benchmark,
)


def test_10_part_sprutcam_parity_suite_and_reports(tmp_path: Path) -> None:
    cases = default_10_sprutcam_parity_cases()
    assert len(cases) == 10

    out_dir = tmp_path / "sprutcam_parity"
    report = run_sprutcam_parity_benchmark(out_dir, cases=cases)

    assert report.total_cases == 10
    assert report.all_passed, (
        f"Parity failures: {[(c.case_id, c.failure_reasons) for c in report.cases if not c.passed]}"
    )
    assert report.passed_cases == 10
    assert report.total_opencam_cycle_time_sec > 0.0

    for c in report.cases:
        assert c.gcode_valid
        assert c.backplot_valid
        assert c.backplot_matched
        assert c.collision_free
        assert c.max_gouge_mm <= 0.01
        assert c.opencam_cycle_time_sec > 0.0
        assert c.path_opt_time_delta_pct <= 0.01
        assert c.extra_dialects_passed == c.extra_dialects_checked
        assert len(c.gcode_files) >= 1

    assert (out_dir / "parity_report.json").exists()
    assert (out_dir / "parity_report.md").exists()
    tpl = json.loads((out_dir / "sprutcam_reference_template.json").read_text(encoding="utf-8"))
    assert len(tpl) == 10
    assert "P02_fitting_de2027" in tpl

    # Verify delta calculation when SprutCAM 20 reference times are supplied
    first = cases[0]
    ref_t = report.cases[0].opencam_cycle_time_sec
    rep_ref = run_sprutcam_parity_benchmark(
        tmp_path / "sprutcam_parity_ref",
        cases=[first],
        reference_times={
            first.case_id: {
                "reference_gcode_time_sec": ref_t,
                "reference_sprutcam_time_sec": ref_t * 1.02,
            }
        },
    )
    r0 = rep_ref.cases[0]
    assert r0.cycle_time_error_pct == 0.0
    assert r0.path_efficiency_delta_pct is not None
    assert r0.path_efficiency_delta_pct <= 0.0
