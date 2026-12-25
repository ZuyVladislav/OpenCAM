"""Tests for Wave W6: Heidenhain TNC 640 & Mazak SmoothX postprocessors, presets, and verifier hardening."""

from __future__ import annotations

import pytest

from opencam.cam import calculate_project, calculate_setup
from opencam.cam.auto_process import build_auto_project
from opencam.geometry import FittingParams, generate_fitting_step, load_part
from opencam.geometry.analyzer import analyze_part
from opencam.models.cldata import (
    CoolantMode,
    CycleDrillData,
    CycleTapData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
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
    POST_CONFIG_PRESETS,
    PostProcessorConfig,
    get_post_config_preset,
    get_postprocessor,
    list_postprocessors,
    verify_gcode,
)

ALL_DIALECTS = ("haas", "fanuc", "sinumerik", "heidenhain", "mazak")


def test_registry_extensions_and_new_machines() -> None:
    keys = {p["key"]: p["extension"] for p in list_postprocessors()}
    assert keys["haas"] == ".nc"
    assert keys["fanuc"] == ".nc"
    assert keys["sinumerik"] == ".mpf"
    assert keys["heidenhain"] == ".h"
    assert keys["mazak"] == ".eia"

    hh_mach = get_machine_profile("heidenhain_tnc640_5axis")
    assert hh_mach.default_postprocessor == "heidenhain"
    assert hh_mach.supports_5axis_rtcp is True

    mz_mach = get_machine_profile("mazak_integrex_i200")
    assert mz_mach.default_postprocessor == "mazak"
    assert mz_mach.supports_polar_interpolation is True
    assert mz_mach.diameter_programming is True


def test_named_postprocessor_presets_present() -> None:
    expected = (
        "standard",
        "haas_ngc_hsm",
        "fanuc_31i_aicc",
        "sinumerik_840d_mold",
        "shop_safe_g53",
        "fanuc_0itf",
        "fanuc_31i_5axis",
        "haas_ngc_lathe",
        "haas_ngc_vf",
        "sinumerik_840d",
        "sinumerik_one_5axis",
        "heidenhain_tnc640",
        "mazak_smoothx_integrex",
    )
    for name in expected:
        assert name in POST_CONFIG_PRESETS
        cfg = get_post_config_preset(name)
        assert isinstance(cfg, PostProcessorConfig)


@pytest.mark.parametrize("dialect", ALL_DIALECTS)
def test_all_five_dialects_on_millturn_fitting(tmp_path, dialect: str) -> None:
    step_path = tmp_path / "fitting_w6.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)

    machine_key = "mazak_integrex_i200" if dialect == "mazak" else "haas_sl30"
    machine = get_machine_profile(machine_key)
    proj = build_auto_project(
        analysis,
        part_file=str(step_path),
        machine_key=machine_key,
        postprocessor=dialect,
        use_g71=True,
        use_g76=True,
        use_tnrc=True,
    )
    tps = calculate_project(proj, mesh=loaded.mesh, machine_profile=machine)
    post = get_postprocessor(dialect)

    for setup in proj.setups:
        cfg = PostProcessorConfig(retract_mode="G53")
        gcode = post.post_process(tps[setup.id], machine, wcs_code=setup.wcs.code, config=cfg)
        rep = verify_gcode(gcode, dialect=dialect, machine=machine)
        assert rep.valid, f"{dialect} {setup.id} errors: {rep.issues}"
        assert rep.has_safe_retract, f"{dialect} {setup.id} missing safe retract"
        assert rep.has_program_end, f"{dialect} {setup.id} missing program end"
        assert rep.tnrc_balanced, f"{dialect} {setup.id} TNRC unbalanced"
        assert rep.polar_balanced, f"{dialect} {setup.id} polar unbalanced"
        if dialect == "mazak":
            assert gcode.startswith("%\n")
            assert gcode.rstrip().endswith("%")
            assert "G53 G00 X0." in gcode
            assert "G53 G00 Z0." in gcode
        elif dialect == "heidenhain":
            assert "BEGIN PGM " in gcode
            assert "END PGM " in gcode
            assert "BLK FORM 0.1" in gcode
            assert "TOOL CALL " in gcode
            assert "M91" in gcode


@pytest.mark.parametrize("arc_format", ("R", "IJ"))
@pytest.mark.parametrize("dialect", ALL_DIALECTS)
def test_all_five_dialects_on_3axis_hsm_and_cycles(dialect: str, arc_format: str) -> None:
    tools = default_mill_tool_library()
    em12 = next(t for t in tools if t.id == "M02_ENDMILL_12")
    dr8 = next(t for t in tools if t.id == "M04_DRILL_8")
    setup = SetupSpec(
        id="setup_hsm",
        name="HSM & Drill Verification",
        program_number=6401,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=25.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=25.0),
        operations=[
            OperationSpec(
                id="op_hsm",
                name="HSM Adaptive Pocket",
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
            ),
            OperationSpec(
                id="op_drill",
                name="Corner Peck Drill",
                kind=OperationKind.LATHE_DRILL,
                tool_id=dr8.id,
                params={"diameter": 8.0, "z_start": 27.0, "z_bottom": -12.0},
            ),
        ],
    )
    proj = ProjectSpec(
        name="3-Axis W6 Test",
        machine_key="haas_vf2_mill",
        postprocessor=dialect,
        tools=tools,
        setups=[setup],
    )
    machine = get_machine_profile("haas_vf2_mill")
    stp = calculate_setup(setup, proj)
    cfg = PostProcessorConfig(arc_format=arc_format, retract_mode="G53", hsm_smoothing_enabled=True)
    gcode = get_postprocessor(dialect).post_process(stp, machine, config=cfg)
    rep = verify_gcode(gcode, dialect=dialect, machine=machine)

    assert rep.valid, f"{dialect} ({arc_format}) issues: {rep.issues}"
    assert rep.hsm_balanced
    assert rep.arcs_count >= 4
    if dialect == "heidenhain":
        assert "M120" in rep.cycles_detected
        assert "CYCL32" in rep.cycles_detected
        assert "CYCL200" in rep.cycles_detected
        assert "CYCL DEF 32.1\n" in gcode or "CYCL DEF 32.1" in gcode
    elif dialect == "mazak":
        assert "G05 P2" in gcode
        assert "G05 P0" in gcode
        assert "G05" in rep.cycles_detected


@pytest.mark.parametrize("dialect", ALL_DIALECTS)
def test_heidenhain_mazak_and_all_dialects_5axis_and_tapping(dialect: str) -> None:
    machine = get_machine_profile("heidenhain_tnc640_5axis" if dialect == "heidenhain" else "dmu50_5axis")
    stp = SetupToolpath(
        setup_id="setup_5ax",
        setup_name="5-Axis & Tapping Test",
        program_number=5501,
        operations=[
            OperationToolpath(
                operation_id="op_tilted",
                operation_name="3+2 Tilted Face",
                operation_kind="mill_3plus2_indexed",
                tool_id="M02_ENDMILL_12",
                tool_number=2,
                tool_offset=2,
                live_tool=True,
                is_5axis=True,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2, live_tool=True, comment="EM12"),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=6000),
                    ToolpathBlock(motion=MotionType.TILTED_PLANE_ON, x=0.0, y=0.0, z=0.0, a=30.0, b=0.0, c=45.0),
                    ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0, coolant=CoolantMode.FLOOD),
                    ToolpathBlock(motion=MotionType.LINEAR, x=15.0, y=10.0, z=-2.0, feed=800.0, comp_mode="left"),
                    # Deliberately omit comp_mode="off" to verify postprocessor auto-cancels TNRC!
                    ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF),
                ],
            ),
            OperationToolpath(
                operation_id="op_rtcp_tap",
                operation_name="RTCP + Rigid Tap",
                operation_kind="mill_5axis_surface",
                tool_id="M03_BALL_6",
                tool_number=3,
                tool_offset=3,
                live_tool=True,
                is_5axis=True,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=3, tool_offset=3, live_tool=True, comment="Ball6"),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=8000),
                    ToolpathBlock(motion=MotionType.RTCP_ON, tool_offset=3),
                    ToolpathBlock(motion=MotionType.LINEAR, x=5.0, y=5.0, z=10.0, a=15.0, c=20.0, feed=600.0),
                    ToolpathBlock(motion=MotionType.RTCP_OFF),
                    ToolpathBlock(
                        motion=MotionType.DRILL_CYCLE,
                        drill_cycle=CycleDrillData(z_bottom=-10.0, r_plane=2.0, peck_q=3.0, feed=120.0),
                    ),
                    ToolpathBlock(
                        motion=MotionType.TAP_CYCLE,
                        tap_cycle=CycleTapData(z_bottom=-8.0, r_plane=3.0, pitch=1.25, rpm=400, right_hand=True),
                    ),
                ],
            ),
        ],
    )
    gcode = get_postprocessor(dialect).post_process(stp, machine, config=PostProcessorConfig(arc_format="IJ", retract_mode="G53"))
    rep = verify_gcode(gcode, dialect=dialect, machine=machine)
    assert rep.valid, f"{dialect} 5-axis issues: {rep.issues}"
    assert rep.rtcp_balanced
    assert rep.tilted_plane_balanced
    assert rep.tnrc_balanced
    if dialect == "heidenhain":
        assert "PLANE SPATIAL" in gcode
        assert "PLANE RESET STAY" in gcode
        assert "FUNCTION TCPM" in gcode
        assert "FUNCTION RESET TCPM" in gcode
        assert "CYCL DEF 200" in gcode
        assert "CYCL DEF 207" in gcode
    elif dialect == "mazak":
        assert "G68.2" in gcode
        assert "G69" in gcode
        assert "G43.4" in gcode
        assert "G49" in gcode


def test_verifier_negative_cases_heidenhain_and_mazak() -> None:
    hh_bad = "\n".join(
        [
            "0 BEGIN PGM P100 MM",
            "1 TOOL CALL 1 Z S2000",
            "2 PLANE SPATIAL SPA+30 SPB+0 SPC+0 TURN FMAX SEQ- TABLE ROT",
            "3 FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS",
            "4 M120 LA10",
            "5 L X+10 Y+0 RL F0",
            "6 L X+NAN Y+0 F100",
            "7 END PGM P999 MM",
        ]
    )
    rep_hh = verify_gcode(hh_bad, dialect="heidenhain")
    assert not rep_hh.valid
    codes_hh = {i.code for i in rep_hh.issues}
    assert "MISMATCH_PGM_NAME" in codes_hh
    assert "TILTED_PLANE_UNBALANCED" in codes_hh
    assert "RTCP_UNBALANCED" in codes_hh
    assert "HSM_SMOOTHING_UNBALANCED" in codes_hh
    assert "TNRC_UNBALANCED" in codes_hh
    assert "ZERO_FEED" in codes_hh
    assert "NAN_VALUE" in codes_hh

    hh_no_bounds = "0 L X+0 Y+0 R0 FMAX M91\n1 M30\n"
    assert "MISSING_PGM_BOUNDS" in {i.code for i in verify_gcode(hh_no_bounds, dialect="heidenhain").issues}

    mz_bad = "\n".join(
        [
            "O1234 (BAD MAZAK)",
            "G53 G00 X0. Z0.",
            "G05 P2",
            "G12.1",
            "G42 G01 X20. Z-5. F0.1",
            "G83 Z-10. R2. Q2. F0.1",
            "M30",
        ]
    )
    rep_mz = verify_gcode(mz_bad, dialect="mazak", machine=get_machine_profile("mazak_integrex_i200"))
    assert not rep_mz.valid
    codes_mz = {i.code for i in rep_mz.issues}
    assert "MISSING_PERCENT" in codes_mz
    assert "G53_DOGLEG_RETRACT" in codes_mz
    assert "HSM_SMOOTHING_UNBALANCED" in codes_mz
    assert "POLAR_UNBALANCED" in codes_mz
    assert "TNRC_UNBALANCED" in codes_mz
    assert "DRILL_CYCLE_NO_G80" in codes_mz
