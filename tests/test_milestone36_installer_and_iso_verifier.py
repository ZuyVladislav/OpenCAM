"""Milestone 36 tests: Windows NSIS installer workflow & independent ISO-6983/RS-274D verifier across all 9 controllers."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.models.machines import get_machine_profile
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.service import OpenCAMService

ROOT = Path(__file__).resolve().parent.parent
ALL_9_DIALECTS = [
    "haas",
    "fanuc",
    "sinumerik",
    "baltsystem",
    "heidenhain",
    "mazak",
    "okuma",
    "brother",
    "syntec",
]


def test_windows_nsis_installer_and_release_workflow_assets() -> None:
    nsi = (ROOT / "desktop" / "packaging" / "windows" / "opencam-installer.nsi").read_text(encoding="utf-8")
    rel = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    # NSIS installer essentials
    assert "OpenCAM-Studio-Setup-win64.exe" in nsi
    assert "opencam-desktop.exe" in nsi
    assert "opencam-server" in nsi
    for ext in (".ocproj", ".step", ".stp", ".iges", ".igs", ".nc", ".mpf", ".eia", ".min", ".h"):
        assert ext in nsi, f"Missing file association {ext} in opencam-installer.nsi"
    assert "CreateShortcut" in nsi
    assert "WriteUninstaller" in nsi
    assert "EstimatedSize" in nsi
    assert "SHChangeNotify" in nsi

    # Release workflow builds NSIS installer & SHA256SUMS.txt
    assert "makensis" in rel
    assert "OpenCAM-Studio-Setup-win64.exe" in rel
    assert "SHA256SUMS.txt" in rel
    assert "sha256sum" in rel
    assert "timeout-minutes:" in rel
    assert "concurrency:" in rel


def test_iso6983_verifier_catches_modal_arc_comp_cycle_and_axis_faults() -> None:
    # 1. Modal group conflict: G00 and G01 in the same block + G17 and G18
    rep_modal = verify_iso6983(
        "%\nO1001\nG17 G18 G21 G90\nG00 G01 X10. Y10. F200.\nM30\n%\n",
        dialect="fanuc",
    )
    assert not rep_modal.valid
    codes = {i.code for i in rep_modal.issues}
    assert "MODAL_GROUP_CONFLICT" in codes
    assert rep_modal.modal_conflicts >= 2

    # 2. Arc geometry errors: I/J radius mismatch & R too small for chord
    rep_arc_ij = verify_iso6983(
        "%\nO1002\nG17 G21 G90\nG00 X0. Y0. Z5.\nG01 Z-1. F200.\nG02 X20. Y0. I5. J0.\nM30\n%\n",
        dialect="haas",
    )
    assert not rep_arc_ij.valid
    assert any(i.code == "ARC_RADIUS_MISMATCH" for i in rep_arc_ij.issues)

    rep_arc_r = verify_iso6983(
        "%\nO1003\nG17 G21 G90\nG00 X0. Y0. Z5.\nG01 Z-1. F200.\nG02 X30. Y0. R5.\nM30\n%\n",
        dialect="haas",
    )
    assert not rep_arc_r.valid
    assert any(i.code == "ARC_R_TOO_SMALL" for i in rep_arc_r.issues)

    # 3. Unbalanced G41/G42 and G43 active at M06 + canned cycle G83 without G80
    rep_bal = verify_iso6983(
        "%\nO1004\nG17 G21 G90\nT01 M06\nG43 H01 Z20.\nG41 D01 G01 X10. F200.\nT02 M06\nG83 X20. Y20. Z-10. R2. Q3. F100.\nM30\n%\n",
        dialect="fanuc",
    )
    assert not rep_bal.valid
    bal_codes = {i.code for i in rep_bal.issues}
    assert "G43_ACTIVE_AT_M6" in bal_codes
    assert "COMP_ACTIVE_AT_M6" in bal_codes
    assert "COMP_UNBALANCED" in bal_codes
    assert "TOOL_LENGTH_UNBALANCED" in bal_codes
    assert "CANNED_CYCLE_UNBALANCED" in bal_codes

    # 4. Axis limit check against MachineProfile
    mill = get_machine_profile("haas_vf2_mill")
    rep_lim = verify_iso6983(
        "%\nO1005\nG17 G21 G90\nG00 X9999. Y0. Z10.\nM30\n%\n",
        dialect="haas",
        machine=mill,
    )
    assert not rep_lim.valid
    assert rep_lim.axis_limit_violations >= 1
    assert any(i.code == "AXIS_LIMIT_X" for i in rep_lim.issues)


@pytest.mark.parametrize("family,machine_key", [
    ("fitting", "haas_sl30"),
    ("pocket_plate", "haas_vf2_mill"),
    ("multi_face_prism", "dmu50_5axis"),
])
def test_iso6983_verifier_passes_all_9_controllers(tmp_path: Path, family: str, machine_key: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / f"ws_{family}")
    part = svc.generate_reference_part(family)
    plan = svc.plan_operations(part.part_id, machine_key=machine_key)
    svc.generate_toolpath(plan.project_id)
    machine = get_machine_profile(machine_key)
    setup_id = plan.project.setups[0].id

    for dialect in ALL_9_DIALECTS:
        # Check both R and IJ arc modes for ISO controllers (Heidenhain uses Klartext CR/C)
        arc_modes = ("R",) if dialect == "heidenhain" else ("R", "IJ")
        for arc_fmt in arc_modes:
            pp = svc.postprocess(
                plan.project_id,
                setup_id=setup_id,
                postprocessor=dialect,
                post_config={"arc_format": arc_fmt},
            )
            gcode_text = pp.setups[0].gcode
            rep = verify_iso6983(gcode_text, dialect=dialect, machine=machine)
            assert rep.valid, f"[{family}/{dialect}/{arc_fmt}] ISO errors: {rep.issues}"
            assert rep.modal_conflicts == 0
            assert rep.arc_errors == 0
            assert rep.axis_limit_violations == 0
            assert rep.cutter_comp_balanced
            assert rep.tool_length_balanced
            assert rep.canned_cycle_balanced
            assert rep.tilted_plane_balanced
            assert rep.has_program_end


def test_api_verify_iso_endpoint(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_api")
    client = TestClient(app)
    ok_resp = client.post(
        "/api/gcode/verify-iso",
        json={"gcode": "%\nO2001\nG17 G21 G40 G49 G80 G90\nG00 X0. Y0. Z10.\nG01 Z-1. F300.\nG02 X10. Y0. I5. J0.\nG00 Z10.\nM30\n%\n", "dialect": "haas"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["valid"] is True
    assert body["arcs_checked"] == 1
    assert body["arc_errors"] == 0
    assert body["modal_conflicts"] == 0
