"""Industrial Mill-Turn tests: orientation-invariant Auto-CAM, TNRC (G42/G40), no-plunge filter, G84 tap, parting, radial C-index, and Rust holder/gouge checks."""

from __future__ import annotations

from pathlib import Path

from opencam.cam import build_auto_project, calculate_operation, calculate_project
from opencam.geometry import FittingParams, analyze_part, generate_fitting_step, load_part
from opencam.models import OperationKind, OperationSpec, SetupToolpath, get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import simulate_setup


def test_tnrc_parting_rigid_tapping_and_radial_c_index_all_controllers(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fitting_ind.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)

    proj = build_auto_project(afr, machine_key="haas_sl30", use_tnrc=True)
    setup1 = proj.setups[0]

    # Add parting, rigid tapping (G84/CYCLE84), and 4-hole radial C-axis drilling
    extra_ops = [
        OperationSpec(
            id="op_tap_m8",
            name="Rigid Tap M8x1.25",
            kind=OperationKind.LATHE_TAP,
            tool_id="T12_TAP_M8",
            params={"pitch": 1.25, "z_bottom": -16.0, "r_plane": 5.0, "rpm": 450},
        ),
        OperationSpec(
            id="op_radial_4x",
            name="Radial Cross-Drilling 4x90deg",
            kind=OperationKind.MILLTURN_RADIAL_DRILL,
            tool_id="T05_ENDMILL_10",
            params={"z_pos": -12.0, "outer_diameter": 27.0, "depth": 6.0, "angles_deg": [0, 90, 180, 270]},
        ),
        OperationSpec(
            id="op_parting",
            name="Parting Cutoff W3",
            kind=OperationKind.LATHE_PARTING,
            tool_id="T11_PARTING_3",
            params={"z_cut": -62.0, "outer_diameter": 40.0, "core_diameter": 6.0},
        ),
    ]
    setup1.operations.extend(extra_ops)

    # Check TNRC G42/G40 + G84 + radial M14/M15 + parting across HAAS, Fanuc, Sinumerik
    tps = calculate_project(proj, mesh=loaded.mesh)
    stp1 = tps["setup_1"]

    for mkey, post_key, expected_tokens in [
        ("haas_sl30", "haas", ["G42", "G40", "G84", "M14", "M15", "C90."]),
        ("fanuc_0itf_turnmill", "fanuc", ["G42", "G40", "M29 S450", "G84", "M68", "M69"]),
        ("sinumerik_840d_turnmill", "sinumerik", ["G42", "G40", "CYCLE84(", "SPOS=90."]),
    ]:
        mach = get_machine_profile(mkey)
        nc = get_postprocessor(post_key).post_process(stp1, mach)
        for tok in expected_tokens:
            assert tok in nc, f"Missing '{tok}' in {post_key} output"
        rep = verify_gcode(nc, dialect=post_key, machine=mach)
        assert rep.valid, rep.issues


def test_orientation_invariant_flipped_part_zero_collisions(tmp_path: Path) -> None:
    """Flip the part 180deg around Y so thread lies at Z=0 (mirroring real shop CAD models) and verify 0 collisions."""
    step_path = generate_fitting_step(tmp_path / "fitting_orig.step", FittingParams())
    loaded = load_part(step_path)
    # Mirror mesh vertices along Z -> Z in [0..60] inverted
    afr = analyze_part(loaded)
    # Simulate an inverted AFR where thread/counterbore sit near min_z=0 (like real CAD exports)
    L = afr.total_length
    afr_inv = afr.model_copy(deep=True)
    for c in afr_inv.cylinders:
        c.z_start, c.z_end = round(L - c.z_end, 3), round(L - c.z_start, 3)
    for h in afr_inv.hex_features:
        h.z_start, h.z_end = round(L - h.z_end, 3), round(L - h.z_start, 3)
    for g in afr_inv.grooves:
        g.z_start, g.z_end = round(L - g.z_end, 3), round(L - g.z_start, 3)
    for t in afr_inv.threads:
        t.z_start, t.z_end = round(L - t.z_end, 3), round(L - t.z_start, 3)
    for ho in afr_inv.holes:
        ho.z_start, ho.z_end = round(L - ho.z_end, 3), round(L - ho.z_start, 3)
    for cn in afr_inv.cones:
        cn.z1, cn.z2 = round(L - cn.z1, 3), round(L - cn.z2, 3)
    for pp in afr_inv.outer_profile:
        pp.z = round(L - pp.z, 3)

    proj = build_auto_project(afr_inv, machine_key="haas_sl30", postprocessor="haas")
    assert proj.metadata["afr_summary"]["setup1_origin"] == "min_z"
    mach = get_machine_profile("haas_sl30")
    tps = calculate_project(proj)
    for s in proj.setups:
        sim = simulate_setup(s, tps[s.id], proj, mach, include_mesh=False)
        assert sim.collision_free, f"Collisions on inverted part {s.id}: {sim.collisions}"


def test_rust_holder_collision_and_part_gouge_detection() -> None:
    import json

    import opencam_sim

    stock = opencam_sim.LatheDexelStock(-60.0, 1.0, 20.0, 0.0, False, 160, 36)
    # Overcut to R=11.0 when target profile is R=13.5 => 2.5mm gouge
    stock.apply_turning_segment(11.0, 0.0, 11.0, -20.0, 0.4, False, False, -55.0, "overcut", 1)
    max_gouge = stock.check_part_gouge([(-20.0, 13.5), (0.0, 13.5)], 0.15)
    assert max_gouge >= 2.0

    # Check holder collision against chuck jaw face at Z=-55
    stock.check_holder_clearance(15.0, -35.0, 25.0, 4.0, -55.0, 120.0, "holder_hit", 2)
    colls = json.loads(stock.collisions_json())
    codes = {c["code"] for c in colls}
    assert "PART_GOUGE" in codes
    assert "HOLDER_COLLISION" in codes


def test_no_plunge_guard_bridges_recessed_groove(tmp_path: Path) -> None:
    step_path = generate_fitting_step(tmp_path / "fit_np.step", FittingParams())
    loaded = load_part(step_path)
    afr = analyze_part(loaded)
    proj = build_auto_project(afr, machine_key="haas_sl30")
    # Pass a profile with a sharp undercut groove (R13.5 -> R9.0 -> R13.5)
    op = OperationSpec(
        id="fin_np",
        name="Finish with no-plunge",
        kind=OperationKind.LATHE_OD_FINISH,
        tool_id="T04_OD_FINISH",
        params={
            "profile": [[13.5, 0.0], [13.5, -10.0], [9.0, -10.1], [9.0, -13.0], [13.5, -13.1], [13.5, -20.0]],
            "no_plunge": True,
        },
    )
    tp = calculate_operation(op, proj.setups[0], proj)
    stp = SetupToolpath(setup_id="setup_1", setup_name="NoPlunge", operations=[tp])
    nc = get_postprocessor("haas").post_process(stp, get_machine_profile("haas_sl30"))
    # Tool must NOT plunge straight down to diameter 18.0 (R=9.0) at Z=-10.1
    assert "X18." not in nc
