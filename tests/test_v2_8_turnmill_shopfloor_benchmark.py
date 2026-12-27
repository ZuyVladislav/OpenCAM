"""Milestone v2.8 verification suite:
End-to-end multi-setup turn-mill shop-floor benchmark across complex parametric STEP parts
with threads (G76 / G32 / G33 / CYCLE97 / Okuma G71), grooves, hex flats, axial/radial holes,
TNRC G41/G42 balance, and synchronized sub-spindle W-axis handoff across all turn-mill dialects.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opencam.cam import build_auto_project, calculate_project
from opencam.geometry import (
    CrossDrilledHubParams,
    EccentricCamParams,
    FittingParams,
    GroovedPulleyParams,
    TaperSpindleParams,
    ThreadedNutParams,
    analyze_part,
    generate_cross_drilled_hub_step,
    generate_eccentric_cam_step,
    generate_fitting_step,
    generate_grooved_pulley_step,
    generate_taper_spindle_step,
    generate_threaded_nut_step,
    load_part,
)
from opencam.models import (
    OperationKind,
    OperationSpec,
    get_machine_profile,
)
from opencam.postprocessors import PostProcessorConfig, get_postprocessor, verify_gcode
from opencam.simulation import (
    backplot_gcode,
    compare_backplot_to_toolpath,
    simulate_dual_turret_gantt,
    simulate_setup,
)

TURNMILL_DIALECTS = [
    ("haas", "haas_sl30", ("M199",), ("M199 P0",)),
    ("fanuc", "fanuc_0itf_turnmill", ("G114.1",), ("G114.0",)),
    ("sinumerik", "sinumerik_840d_turnmill", ("COUPON",), ("COUPOF",)),
    ("mazak", "mazak_integrex_i200", ("G114.1",), ("G114.0",)),
    ("okuma", "okuma_multus_u3000", ("M151",), ("M150",)),
    ("syntec", "syntec_22ta_turnmill", ("G114.1",), ("G114.0",)),
]


@pytest.mark.parametrize(
    ("name", "gen_fn", "params"),
    [
        ("fitting_m27", generate_fitting_step, FittingParams()),
        ("cross_drilled_hub", generate_cross_drilled_hub_step, CrossDrilledHubParams()),
        ("taper_spindle", generate_taper_spindle_step, TaperSpindleParams()),
        ("grooved_pulley", generate_grooved_pulley_step, GroovedPulleyParams()),
        ("threaded_nut", generate_threaded_nut_step, ThreadedNutParams()),
        ("eccentric_cam", generate_eccentric_cam_step, EccentricCamParams()),
    ],
)
@pytest.mark.parametrize("use_canned", [True, False])
def test_turnmill_multisetup_backplot_tnrc_threads_and_subspindle(
    tmp_path: Path, name: str, gen_fn, params, use_canned: bool
) -> None:
    """Verify 0 errors across all 6 turn-mill dialects with threads, TNRC and sub-spindle handoff."""
    step_path = tmp_path / f"{name}.step"
    gen_fn(step_path, params)
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    pm = (
        loaded.mesh.vertices.astype("float32").flatten().tolist(),
        loaded.mesh.faces.astype("int32").flatten().tolist(),
    )
    cfg = PostProcessorConfig(
        arc_format="IJ" if use_canned else "R",
        retract_mode="G53" if use_canned else "G28",
        use_line_numbers=use_canned,
    )

    for dialect, mkey, exp_on, exp_off in TURNMILL_DIALECTS:
        mach = get_machine_profile(mkey)
        post = get_postprocessor(dialect)
        proj = build_auto_project(
            analysis,
            str(step_path),
            machine_key=mkey,
            postprocessor=dialect,
            use_g71=use_canned,
            use_g76=use_canned,
            use_tnrc=True,
        )
        if len(proj.setups) >= 2:
            proj.setups[0].operations.append(
                OperationSpec(
                    id="u1_op99_subspindle_handoff",
                    name="99 Sub-Spindle Handoff",
                    kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
                    tool_id=proj.tools[0].id,
                    params={
                        "sync_rpm": 800,
                        "w_approach": 120.0,
                        "w_grip": 24.0,
                        "w_home": 220.0,
                        "sync_code": 10,
                    },
                )
            )
        tps = calculate_project(proj, loaded.mesh)

        for setup in proj.setups:
            stp = tps[setup.id]
            nc = post.post_process(stp, mach, wcs_code=setup.wcs.code, config=cfg)

            vrep = verify_gcode(nc, dialect=dialect, machine=mach)
            assert vrep.valid, f"{name}/{dialect}/{setup.id} verify failed: {vrep.issues}"

            bp = backplot_gcode(nc, dialect=dialect, machine=mach)
            bp_errs = [i for i in bp.issues if i.severity == "error"]
            assert not bp_errs, f"{name}/{dialect}/{setup.id} backplot errors: {bp_errs}"

            cmp_rep = compare_backplot_to_toolpath(bp, stp, machine=mach)
            cmp_errs = [i for i in cmp_rep.issues if i.severity == "error"]
            assert not cmp_errs, f"{name}/{dialect}/{setup.id} compare errors: {cmp_errs}"

            if any(op.kind == OperationKind.LATHE_SUBSPINDLE_TRANSFER for op in setup.operations):
                assert any(tok in nc for tok in exp_on), f"{name}/{dialect} missing sync_on {exp_on}"
                assert any(tok in nc for tok in exp_off), f"{name}/{dialect} missing sync_off {exp_off}"
                assert "SUBSPINDLE_SYNC" in bp.cycles_detected

            if any(op.kind == OperationKind.LATHE_OD_THREAD for op in setup.operations):
                if use_canned:
                    t_toks = {
                        "sinumerik": ("CYCLE97", "CYCLE99"),
                        "okuma": ("G71",),
                    }.get(dialect, ("G76",))
                else:
                    t_toks = ("G33",) if dialect in {"sinumerik", "okuma"} else ("G32",)
                assert any(tok in nc for tok in t_toks), f"{name}/{dialect} missing thread {t_toks}"

            if dialect == "haas":
                sim = simulate_setup(setup, stp, proj, mach, part_mesh=pm, include_mesh=False)
                colls = [c for c in sim.collisions if c.severity == "error"]
                assert not colls, f"{name}/{dialect}/{setup.id} collisions: {colls}"


def test_subspindle_handoff_paired_barriers_zero_turret_collision(tmp_path: Path) -> None:
    """Paired CH1/CH2 CHANNEL_SYNC barriers prevent CH2 W-axis from colliding with active CH1 cutting."""
    step_path = tmp_path / "fitting_sync.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    mach = get_machine_profile("dual_turret_subspindle")
    proj = build_auto_project(analysis, str(step_path), machine_key="dual_turret_subspindle", postprocessor="sinumerik")
    proj.setups[0].operations.append(
        OperationSpec(
            id="u1_op99_subspindle_handoff",
            name="99 Sub-Spindle Handoff",
            kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
            tool_id=proj.tools[0].id,
            params={"sync_rpm": 800, "w_approach": 120.0, "w_grip": 24.0, "w_home": 220.0, "sync_code": 10},
        )
    )
    tps = calculate_project(proj, loaded.mesh)
    gantt = simulate_dual_turret_gantt(tps["setup_1"], mach, proj.setups[0])
    assert gantt.interference_free, f"Sub-spindle handoff collided with CH1: {gantt.interferences}"


def test_backplotter_subspindle_w_isolation() -> None:
    """Sub-spindle W commands inside M199/G114.1/COUPON/M151 do not corrupt turret Z bounds."""
    programs = {
        "haas": "O1001\nG18 G21 G90 G95\nG00 X30. Z2.\nG01 Z-20. F0.2\nM199 S800\nG00 W120.\nG01 W24. F800.\nG00 W220.\nM199 P0\nM30\n",
        "fanuc": "O1001\nG18 G21 G90 G95\nG00 X30. Z2.\nG01 Z-20. F0.2\nG114.1 H1 D-2\nG00 W120.\nG01 W24. F800.\nG00 W220.\nG114.0\nM30\n",
        "sinumerik": ";_N_T_MPF\nG18 G71 G90 G95 DIAMON\nG0 X30 Z2\nG1 Z-20 F0.2\nCOUPON(S2,S1,0)\nG0 W120\nG1 W24 F800\nG0 W220\nCOUPOF(S2,S1)\nM30\n",
        "okuma": "O1001\nG18 G21 G95\nG00 X30. Z2.\nG01 Z-20. F0.2\nM151\nG00 W120.\nG01 W24. F800.\nG00 W220.\nM150\nM02\n",
    }
    for dialect, nc in programs.items():
        bp = backplot_gcode(nc, dialect=dialect)
        assert bp.valid, f"{dialect} backplot invalid: {bp.issues}"
        assert "SUBSPINDLE_SYNC" in bp.cycles_detected
        z_vals = [f.z for f in bp.frames]
        assert max(z_vals) <= 5.0 and min(z_vals) >= -25.0, f"{dialect} W leaked into Z: {z_vals}"
