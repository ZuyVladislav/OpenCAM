"""Tests for Rust Dexel 3D simulation, collision detection, PNG snapshots, .stcp inspector, batch engine, and CLI."""

from __future__ import annotations

import zlib
from pathlib import Path

from opencam.batch import default_25_fitting_variants, run_batch
from opencam.cam import build_auto_project, calculate_project
from opencam.cli import main as cli_main
from opencam.compat import inspect_stcp, stcp_to_ocam_project
from opencam.geometry import (
    FittingParams,
    PocketPlateParams,
    analyze_part,
    generate_fitting_step,
    generate_pocket_plate_step,
    load_part,
)
from opencam.models import (
    MotionType,
    OperationToolpath,
    SetupToolpath,
    ToolpathBlock,
    get_machine_profile,
)
from opencam.simulation import render_simulation_snapshot, simulate_setup


def test_turnmill_simulation_and_png_snapshot(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)

    proj = build_auto_project(afr, machine_key="haas_sl30", postprocessor="haas", engraving_text="OC-26")
    machine = get_machine_profile("haas_sl30")
    tps = calculate_project(proj, mesh=loaded.mesh)

    sim1 = simulate_setup(proj.setups[0], tps["setup_1"], proj, machine, include_mesh=True)
    sim2 = simulate_setup(proj.setups[1], tps["setup_2"], proj, machine, include_mesh=True)

    assert sim1.initial_volume_mm3 > 50_000.0
    assert sim1.removed_volume_mm3 > 8_000.0
    assert sim1.removal_percent > 10.0
    assert len(sim1.frames) > 30
    assert len(sim1.mesh_vertices) > 5_000
    assert len(sim1.mesh_indices) > 5_000

    assert sim2.removed_volume_mm3 > 5_000.0
    assert len(sim2.frames) > 50

    png1 = render_simulation_snapshot(sim1, tmp_path / "sim_u1.png")
    png2 = render_simulation_snapshot(sim2, tmp_path / "sim_u2.png")
    assert png1.exists() and png1.stat().st_size > 15_000
    assert png2.exists() and png2.stat().st_size > 15_000


def test_collision_detector_catches_rapid_crash_and_chuck_hit(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fit_coll.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(afr, machine_key="haas_sl30")
    machine = get_machine_profile("haas_sl30")

    bad_op = OperationToolpath(
        operation_id="bad_op",
        operation_name="Intentional Rapid Crash",
        operation_kind="lathe_od_rough",
        tool_id="T03_OD_ROUGH",
        tool_number=3,
        tool_offset=3,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=22.0, z=5.0),
            # Rapid plunge straight into solid stock and past chuck limit
            ToolpathBlock(motion=MotionType.RAPID, x=8.0, z=-50.0),
        ],
    )
    bad_stp = SetupToolpath(setup_id="setup_1", setup_name="Bad", operations=[bad_op])
    sim = simulate_setup(proj.setups[0], bad_stp, proj, machine, include_mesh=False)
    assert not sim.collision_free
    codes = {c.code for c in sim.collisions}
    assert "RAPID_IN_STOCK" in codes
    assert "CHUCK_COLLISION" in codes


def test_mill_3axis_dexel_simulation(tmp_path: Path) -> None:
    plate_step = generate_pocket_plate_step(tmp_path / "plate.step", PocketPlateParams())
    loaded = load_part(plate_step)
    afr = analyze_part(loaded)
    proj = build_auto_project(afr, machine_key="haas_vf2_mill", postprocessor="fanuc")
    machine = get_machine_profile("haas_vf2_mill")
    tps = calculate_project(proj, mesh=loaded.mesh)

    sim = simulate_setup(proj.setups[0], tps["setup_1"], proj, machine, include_mesh=True)
    assert sim.is_mill_3axis
    assert len(sim.frames) > 50


def test_stcp_clean_room_inspector_and_migration(tmp_path: Path) -> None:
    # Build a synthetic container with the standard zlib-compressed XML stream format
    xml_machine = b'<?xml version="1.0" encoding="UTF-8"?><HAAS_SL30 Version="20"><Info/></HAAS_SL30>'
    xml_ops = (
        b'<?xml version="1.0" encoding="UTF-8"?><Operations>'
        b'<Op Type="TLatheFaceMachining" Caption="Facing"/>'
        b'<Op Type="TLatheODTurning" Caption="OD Rough"/>'
        b'<Op Type="TLatheODThreading" Caption="Thread M27"/>'
        b'<Op Type="LatheHoleMachiningOp" Caption="Drill D5"/>'
        b"</Operations>"
    )
    blob = (
        b"\x17\x06\xf5\xe4\xd3\xc2\xb1\xa0\x16STFilesInStreamStorageZM\x00\x00"
        + zlib.compress(xml_machine)
        + b"\x00\x00\x00\x00"
        + zlib.compress(xml_ops)
    )
    stcp_file = tmp_path / "synthetic_sample.stcp"
    stcp_file.write_bytes(blob)

    rep = inspect_stcp(stcp_file)
    assert rep.container_signature == "STFilesInStreamStorageZM"
    assert rep.detected_machine == "HAAS_SL30"
    assert rep.xml_streams_found == 2
    assert len(rep.operations) == 4

    migrated = stcp_to_ocam_project(stcp_file)
    assert migrated.machine_key == "haas_sl30"
    assert len(migrated.setups[0].operations) == 4


def test_batch_pipeline_and_cli(tmp_path: Path) -> None:
    variants = default_25_fitting_variants()[:3]
    assert len(default_25_fitting_variants()) == 25

    rep = run_batch(variants, tmp_path / "batch3", render_snapshots=True)
    assert rep.succeeded == 3
    assert rep.gcode_valid_count == 3
    assert (tmp_path / "batch3" / "batch_report.json").exists()
    assert (tmp_path / "batch3" / "batch_report.md").exists()

    rc = cli_main(["demo", "--out", str(tmp_path / "cli_demo")])
    assert rc == 0
    assert (tmp_path / "cli_demo" / "fitting_m27.ocam.json").exists()
    assert (tmp_path / "cli_demo" / "fitting_m27_setup_1.nc").exists()
    assert (tmp_path / "cli_demo" / "fitting_m27_setup_2.nc").exists()
