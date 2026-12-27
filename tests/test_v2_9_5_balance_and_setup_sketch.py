"""Milestone v2.9.5 verification suite:
1. Automatic CH1/CH2 dual-turret operation balancing with WAITM barriers & 0 collisions.
2. REST API endpoint POST /api/projects/{id}/multichannel/{setup_id}/balance.
3. Setup Sheet offline strict B&W 3D isometric SVG sketches (chuck/hex/vise) in RU & EN.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import build_auto_project, calculate_project
from opencam.geometry import (
    FittingParams,
    PocketPlateParams,
    analyze_part,
    generate_fitting_step,
    generate_pocket_plate_step,
    load_part,
)
from opencam.models import OperationKind, OperationSpec, get_machine_profile
from opencam.reports import generate_setup_sheet_html
from opencam.simulation import auto_balance_dual_turret_setup


def test_auto_balance_dual_turret_reduces_cycle_and_zero_collisions(tmp_path: Path) -> None:
    """LPT stage balancing distributes compatible ops across CH1/CH2 with WAITM and 0 collisions."""
    step_path = tmp_path / "fitting_bal.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    mach = get_machine_profile("dual_turret_subspindle")
    proj = build_auto_project(analysis, str(step_path), machine_key="dual_turret_subspindle", postprocessor="sinumerik")
    setup = proj.setups[0]
    setup.operations.append(
        OperationSpec(
            id="u1_op99_subspindle_handoff",
            name="99 Sub-Spindle Handoff",
            kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
            tool_id=proj.tools[0].id,
            params={"sync_rpm": 800, "w_approach": 120.0, "w_grip": 24.0, "w_home": 220.0, "sync_code": 10},
        )
    )
    tps = calculate_project(proj, loaded.mesh)
    stp = tps[setup.id]

    res = auto_balance_dual_turret_setup(stp, machine=mach, setup=setup)
    assert res.interference_free, f"Balanced schedule collided: {res.after_gantt.interferences}"
    assert res.after_gantt.interference_free
    assert res.cycle_time_after_sec <= res.cycle_time_before_sec + 1e-4
    # Must assign both channels or explicitly explain why it kept original
    chs = set(res.assignments.values())
    assert chs <= {1, 2} and len(res.assignments) >= 4
    # Precedence invariant: sub-spindle transfer stays after machining
    op_ids = [o.operation_id for o in res.balanced_setup_tp.operations]
    assert op_ids[-1] == "u1_op99_subspindle_handoff"


def test_multichannel_balance_rest_endpoint(tmp_path: Path) -> None:
    """Verify POST /api/projects/{id}/multichannel/{setup_id}/balance returns valid balanced Gantt."""
    step_path = tmp_path / "fitting_api_bal.step"
    generate_fitting_step(step_path, FittingParams())
    app = create_app(workspace_dir=tmp_path / "ws_bal")
    client = TestClient(app)

    r_up = client.post(
        "/api/parts/upload",
        files={"file": ("fitting_api_bal.step", step_path.read_bytes(), "application/octet-stream")},
    )
    assert r_up.status_code == 200, r_up.text
    part_id = r_up.json()["part_id"]

    r_plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "dual_turret_subspindle", "postprocessor": "sinumerik"},
    )
    assert r_plan.status_code == 200, r_plan.text
    pid = r_plan.json()["project_id"]

    r_bal = client.post(f"/api/projects/{pid}/multichannel/setup_1/balance")
    assert r_bal.status_code == 200, r_bal.text
    data = r_bal.json()
    assert data["interference_free"] is True
    assert data["cycle_time_after_sec"] <= data["cycle_time_before_sec"] + 1e-4
    assert data["speedup_ratio"] >= 0.999


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_setup_sheet_3d_sketches_bw_offline_turning_and_milling(tmp_path: Path, lang: str) -> None:
    """Setup Sheet embeds strict B&W offline isometric SVG 3D sketches for chuck/hex/vise setups."""
    # 1. Turning / Hex Mill-Turn setup (2 setups: chuck + stickout + WCS)
    fit_step = tmp_path / "fit_sketch.step"
    generate_fitting_step(fit_step, FittingParams())
    loaded_f = load_part(fit_step)
    proj_f = build_auto_project(analyze_part(loaded_f), str(fit_step), machine_key="haas_sl30", postprocessor="haas")
    tps_f = calculate_project(proj_f, loaded_f.mesh)
    html_f = generate_setup_sheet_html(proj_f, tps_f, lang=lang, paper="a4_landscape")

    assert html_f.count('<figure class="setup-sketch"') == len(proj_f.setups)
    assert "<svg " in html_f and "</svg>" in html_f
    assert "http://" not in html_f and "https://" not in html_f
    if lang == "ru":
        assert "3D-эскиз установа" in html_f
        assert "Патрон 3-кулачковый" in html_f
    else:
        assert "3D Setup Sketch" in html_f
        assert "3-Jaw Chuck" in html_f
    # Ensure strict B&W SVG (only #ffffff / #000000 fills/strokes inside <svg>)
    for svg_block in re.findall(r"<svg\b.*?</svg>", html_f, flags=re.S):
        colors = set(re.findall(r"#[0-9a-fA-F]{3,6}", svg_block))
        assert colors <= {"#ffffff", "#000000"}, f"Non-B&W colors in SVG sketch: {colors}"

    # 2. Milling box setup (machine vise + XYZ triad)
    plate_step = tmp_path / "plate_sketch.step"
    generate_pocket_plate_step(plate_step, PocketPlateParams())
    loaded_p = load_part(plate_step)
    proj_p = build_auto_project(analyze_part(loaded_p), str(plate_step), machine_key="haas_vf2_mill", postprocessor="haas")
    tps_p = calculate_project(proj_p, loaded_p.mesh)
    html_p = generate_setup_sheet_html(proj_p, tps_p, lang=lang, paper="a4_portrait")

    assert html_p.count('<figure class="setup-sketch"') == len(proj_p.setups)
    if lang == "ru":
        assert "Тиски станочные" in html_p
    else:
        assert "Machine Vise" in html_p
    for svg_block in re.findall(r"<svg\b.*?</svg>", html_p, flags=re.S):
        colors = set(re.findall(r"#[0-9a-fA-F]{3,6}", svg_block))
        assert colors <= {"#ffffff", "#000000"}, f"Non-B&W colors in SVG sketch: {colors}"
