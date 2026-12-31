"""Comprehensive tests for OpenCAM turning/milling/mill-turn CAM engine and Fanuc/HAAS/Sinumerik postprocessors."""

from __future__ import annotations

from pathlib import Path

from opencam.cam import build_auto_project, calculate_operation, calculate_project
from opencam.geometry import (
    FittingParams,
    PocketPlateParams,
    analyze_part,
    generate_fitting_step,
    generate_pocket_plate_step,
    load_part,
)
from opencam.models import (
    OperationKind,
    OperationSpec,
    get_machine_profile,
)
from opencam.postprocessors import get_postprocessor, list_postprocessors, verify_gcode


def test_full_millturn_fitting_haas_fanuc_sinumerik(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting_m27.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)

    # 1. HAAS SL-30 (explicit G32 threading + G112 C-axis polar hex & engraving)
    proj_haas = build_auto_project(
        afr,
        part_file=str(step_path),
        machine_key="haas_sl30",
        postprocessor="haas",
        engraving_text="OC-2026",
        use_g71=False,
        use_g76=False,
    )
    assert len(proj_haas.setups) == 2
    tps_haas = calculate_project(proj_haas, mesh=loaded.mesh)

    machine_haas = get_machine_profile("haas_sl30")
    post_haas = get_postprocessor("haas")

    nc_u1 = post_haas.post_process(tps_haas["setup_1"], machine_haas)
    nc_u2 = post_haas.post_process(tps_haas["setup_2"], machine_haas)

    assert "O2021" in nc_u1
    assert "G96 S" in nc_u1
    assert "G32 Z" in nc_u1
    assert "G83 Z" in nc_u1
    assert "M30" in nc_u1

    assert "O2022" in nc_u2
    assert "M154" in nc_u2
    assert "M133 P" in nc_u2
    assert "G112" in nc_u2
    assert "G113" in nc_u2
    assert "M135" in nc_u2
    assert "M155" in nc_u2

    rep_u1 = verify_gcode(nc_u1, dialect="haas", machine=machine_haas)
    rep_u2 = verify_gcode(nc_u2, dialect="haas", machine=machine_haas)
    assert rep_u1.valid, rep_u1.issues
    assert rep_u2.valid, rep_u2.issues
    assert rep_u2.polar_balanced
    assert rep_u1.coolant_balanced
    assert rep_u2.coolant_balanced

    # 2. Fanuc 0i-TF (canned G71 roughing + G76 threading + G12.1 polar interpolation)
    proj_fanuc = build_auto_project(
        afr,
        part_file=str(step_path),
        machine_key="fanuc_0itf_turnmill",
        postprocessor="fanuc",
        use_g71=True,
        use_g76=True,
        program_base=3011,
    )
    tps_fanuc = calculate_project(proj_fanuc, mesh=loaded.mesh)
    machine_fanuc = get_machine_profile("fanuc_0itf_turnmill")
    post_fanuc = get_postprocessor("fanuc")

    fn_u1 = post_fanuc.post_process(tps_fanuc["setup_1"], machine_fanuc)
    fn_u2 = post_fanuc.post_process(tps_fanuc["setup_2"], machine_fanuc)
    assert "G71 P100 Q200" in fn_u1
    assert "G76 P" in fn_u1
    assert "G12.1" in fn_u2
    assert "G13.1" in fn_u2
    assert verify_gcode(fn_u1, dialect="fanuc", machine=machine_fanuc).valid
    assert verify_gcode(fn_u2, dialect="fanuc", machine=machine_fanuc).valid

    # 3. Siemens Sinumerik 840D sl (DIAMON + CYCLE83 + CYCLE97 + TRANSMIT/TRAFOOF)
    proj_siemens = build_auto_project(
        afr,
        part_file=str(step_path),
        machine_key="sinumerik_840d_turnmill",
        postprocessor="sinumerik",
        use_g76=True,
        program_base=4011,
    )
    tps_siemens = calculate_project(proj_siemens, mesh=loaded.mesh)
    machine_siemens = get_machine_profile("sinumerik_840d_turnmill")
    post_siemens = get_postprocessor("sinumerik")

    sn_u1 = post_siemens.post_process(tps_siemens["setup_1"], machine_siemens)
    sn_u2 = post_siemens.post_process(tps_siemens["setup_2"], machine_siemens)
    assert "DIAMON" in sn_u1
    assert "CYCLE83(" in sn_u1
    assert "CYCLE97(" in sn_u1
    assert "TRANSMIT" in sn_u2
    assert "TRAFOOF" in sn_u2
    assert verify_gcode(sn_u1, dialect="sinumerik", machine=machine_siemens).valid
    assert verify_gcode(sn_u2, dialect="sinumerik", machine=machine_siemens).valid


def test_hex_bar_stock_skips_hex_milling_and_id_boring(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting_hexbar.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)

    proj = build_auto_project(afr, machine_key="haas_sl30", hex_bar_stock=True)
    u2_kinds = [op.kind for op in proj.setups[1].operations]
    assert OperationKind.MILLTURN_HEX_C_AXIS not in u2_kinds
    assert OperationKind.MILLTURN_ENGRAVE_C_AXIS in u2_kinds

    # Explicit ID boring operation test (physically feasible D12 boring bar in D14 -> D22 bore)
    bore_op = OperationSpec(
        id="bore_18",
        name="Internal Boring D22 + Cone 70deg",
        kind=OperationKind.LATHE_ID_BORE,
        tool_id="T09_BORING_12",
        params={
            "pilot_diameter": 14.0,
            "target_diameter": 22.0,
            "z_start": 0.0,
            "z_end": -15.5,
            "cone_bottom_diameter": 14.0,
            "cone_z_end": -24.7,
        },
    )
    tp = calculate_operation(bore_op, proj.setups[0], proj)
    assert tp.cutting_length_mm > 20.0
    assert len(tp.blocks) >= 8


def test_3axis_clipper2_and_opencamlib_dropcutter_waterline(tmp_path: Path) -> None:
    plate_step = generate_pocket_plate_step(tmp_path / "plate.step", PocketPlateParams())
    loaded = load_part(plate_step)
    afr = analyze_part(loaded)

    proj = build_auto_project(afr, part_file=str(plate_step), machine_key="haas_vf2_mill", postprocessor="fanuc")
    # Also add an OpenCAMLib Waterline op to test both 3D algorithms
    proj.setups[0].operations.append(
        OperationSpec(
            id="m_op04_waterline",
            name="04 3D Waterline (OpenCAMLib)",
            kind=OperationKind.MILL_3D_WATERLINE,
            tool_id="M03_BALL_6",
            params={"z_top": 20.0, "z_bottom": 12.0, "z_step": 4.0, "sampling": 2.0},
        )
    )

    tps = calculate_project(proj, mesh=loaded.mesh)
    setup_tp = tps["setup_1"]
    assert len(setup_tp.operations) == 4
    for op_tp in setup_tp.operations:
        assert op_tp.cutting_length_mm > 10.0, f"Empty toolpath for {op_tp.operation_name}"

    machine = get_machine_profile("haas_vf2_mill")
    nc = get_postprocessor("fanuc").post_process(setup_tp, machine)
    assert "G17" in nc
    assert "M06" in nc
    rep = verify_gcode(nc, dialect="fanuc", machine=machine)
    assert rep.valid, rep.issues
    assert len(list_postprocessors()) >= 3
