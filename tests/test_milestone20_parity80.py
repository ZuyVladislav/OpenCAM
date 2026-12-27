"""Milestone 20 verification tests: 80-part STEP x 9-controller parity suite + Wire EDM."""

from __future__ import annotations

import json
from pathlib import Path

from opencam.benchmarks import (
    ALL_9_DIALECTS,
    default_80_sprutcam_parity_cases,
    run_sprutcam_parity_80_benchmark,
)


def test_80_part_9_controller_parity_suite_and_manifest(tmp_path: Path) -> None:
    cases = default_80_sprutcam_parity_cases()
    assert len(cases) == 80
    assert len(ALL_9_DIALECTS) == 9

    out_dir = tmp_path / "parity80"
    report = run_sprutcam_parity_80_benchmark(out_dir, cases=cases, export_nc=True, run_simulation=True)

    assert report.total_cases == 80
    assert report.all_passed, (
        f"80-part failures: {[(c.case_id, c.failure_reasons[:2]) for c in report.cases if not c.passed]}"
    )
    assert report.passed_cases == 80
    assert report.passed_dialect_checks == report.total_dialect_checks
    assert report.wire_edm_cases_passed == report.wire_edm_cases_total == 6
    assert report.rotary_jumps_total == 0
    assert report.max_gouge_mm <= 0.01
    assert report.total_exported_nc_files >= 1100

    assert (out_dir / "parity_80_report.json").exists()
    assert (out_dir / "parity_80_report.md").exists()
    manifest = json.loads((out_dir / "sprutcam_20_import_manifest_80.json").read_text(encoding="utf-8"))
    assert len(manifest["parts"]) == 80
    assert len(manifest["dialects"]) == 9
