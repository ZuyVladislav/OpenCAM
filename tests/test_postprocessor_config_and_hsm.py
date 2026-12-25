"""Tests for PostProcessorConfig SDK (IJ arcs, G53 retract, N-line numbers, custom headers) & HSM smoothing codes."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import calculate_setup
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import default_mill_tool_library
from opencam.postprocessors import (
    PostProcessorConfig,
    get_post_config_preset,
    get_postprocessor,
    verify_gcode,
)


def _make_hsm_project(dialect: str) -> tuple[ProjectSpec, SetupSpec]:
    tools = default_mill_tool_library()
    em12 = next(t for t in tools if t.id == "M02_ENDMILL_12")
    setup = SetupSpec(
        id="setup_hsm",
        name="HSM Smoothing Test",
        program_number=8101,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=25.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=25.0),
        operations=[
            OperationSpec(
                id="op_hsm",
                name="HSM Pocket",
                kind=OperationKind.MILL_HSM_ADAPTIVE,
                tool_id=em12.id,
                params={
                    "boundary": [(-28, -20), (28, -20), (28, 20), (-28, 20)],
                    "z_top": 25.0,
                    "z_bottom": 21.0,
                    "z_step": 4.0,
                    "z_safe": 36.0,
                    "fit_arcs": True,
                },
            )
        ],
    )
    proj = ProjectSpec(
        name="HSM Post Test",
        machine_key="haas_vf2_mill",
        postprocessor=dialect,
        tools=tools,
        setups=[setup],
    )
    return proj, setup


@pytest.mark.parametrize(
    ("dialect", "expected_hsm_code", "expected_cancel", "ij_marker"),
    [
        ("haas", "G187", "G187", "I"),
        ("fanuc", "G05.1", "G05.1 Q0", "I"),
        ("sinumerik", "CYCLE832", "CYCLE832()", "I="),
    ],
)
def test_hsm_smoothing_ij_arcs_g53_and_line_numbers(
    dialect: str,
    expected_hsm_code: str,
    expected_cancel: str,
    ij_marker: str,
):
    proj, setup = _make_hsm_project(dialect)
    machine = get_machine_profile("haas_vf2_mill")
    stp = calculate_setup(setup, proj)

    cfg = PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.015,
        hsm_mode="finish",
        program_header_lines=["(SHOP HEADER CUSTOM)"],
        program_footer_lines=["(SHOP FOOTER CUSTOM)"],
    )

    gcode = get_postprocessor(dialect).post_process(stp, machine, config=cfg)
    rep = verify_gcode(gcode, dialect=dialect, machine=machine)

    assert rep.valid, f"{dialect} verification issues: {rep.issues}"
    assert rep.hsm_balanced
    assert rep.arcs_count >= 4
    assert expected_hsm_code in rep.cycles_detected
    assert expected_cancel in gcode
    assert ij_marker in gcode
    assert "G53 G0" in gcode
    assert "N10 " in gcode
    assert "N20 " in gcode
    assert "(SHOP HEADER CUSTOM)" in gcode
    assert "(SHOP FOOTER CUSTOM)" in gcode


def test_postprocessor_presets_and_api_overrides(tmp_path):
    cfg = get_post_config_preset("fanuc_31i_aicc")
    assert cfg.arc_format == "IJ"
    assert cfg.use_line_numbers is True

    app = create_app(workspace_dir=tmp_path / "ws_postcfg")
    client = TestClient(app)

    r_presets = client.get("/api/postprocessors/presets")
    assert r_presets.status_code == 200
    assert "haas_ngc_hsm" in r_presets.json()
    assert "sinumerik_840d_mold" in r_presets.json()

    pid = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()["part_id"]
    proj_id = client.post("/api/projects/plan", json={"part_id": pid, "machine_key": "haas_vf2_mill"}).json()["project_id"]

    r_gc = client.get(
        f"/api/projects/{proj_id}/gcode?setup_id=setup_1&postprocessor=fanuc&arc_format=IJ&retract_mode=G53&use_line_numbers=true"
    )
    assert r_gc.status_code == 200
    gc = r_gc.json()["setups"][0]["gcode"]
    assert "G53 G00 Z0." in gc
    assert "N10 " in gc
