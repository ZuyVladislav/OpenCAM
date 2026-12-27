"""Milestone 12 verification tests: 50-part STEP x 9-controller parity suite & SprutCAM 20 export pack."""

from __future__ import annotations

import json
from pathlib import Path

from opencam.benchmarks import (
    ALL_9_DIALECTS,
    default_50_sprutcam_parity_cases,
    run_sprutcam_parity_50_benchmark,
)


def test_50_part_9_controller_parity_suite_and_export(tmp_path: Path) -> None:
    cases = default_50_sprutcam_parity_cases()
    assert len(cases) == 50
    assert len(ALL_9_DIALECTS) == 9

    out_dir = tmp_path / "parity50"
    report = run_sprutcam_parity_50_benchmark(out_dir, cases=cases, export_nc=True, run_simulation=True)

    assert report.total_cases == 50
    assert report.all_passed, (
        f"50-part failures: {[(c.case_id, c.failure_reasons[:2]) for c in report.cases if not c.passed]}"
    )
    assert report.passed_cases == 50
    assert report.passed_dialect_checks == report.total_dialect_checks
    assert report.total_exported_nc_files >= 450
    assert report.max_gouge_mm <= 0.01

    assert (out_dir / "parity_50_report.json").exists()
    assert (out_dir / "parity_50_report.md").exists()
    manifest = json.loads((out_dir / "sprutcam_20_import_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["parts"]) == 50
    assert len(manifest["dialects"]) == 9
