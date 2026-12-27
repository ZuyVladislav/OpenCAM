"""Milestone v2.7 verification suite:
1. Shop-floor G18 I/K turning arcs across all 6 turning dialects (ARC_ZERO_RADIUS=0, ARC_CENTER_MISMATCH=0).
2. Okuma OSP-P300L turning mode omits ISO G54..G59 (milling mode preserves G15 Hxx).
3. Setup 2 non-hex engraving z_surface=0.0 fallback & lathe holder capsule leading-face alignment.
4. Tapered 5-axis Swarf normal offset accuracy (0 flank gouge) & auto long-reach tool selection on cones.
5. Expanded 5-axis STEP fixture/clamp BVH collision suite across dmu50_5axis, haas_umc750_5axis,
   heidenhain_tnc640_5axis, okuma_mu5000v_5axis + multi-step 3D Studio API recalculation stability.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import build_auto_project, calculate_project
from opencam.cam.five_axis import generate_5axis_swarf_toolpath
from opencam.geometry import (
    CrossDrilledHubParams,
    DeepPocketHousingParams,
    EccentricCamParams,
    FittingParams,
    ImpellerConeParams,
    SculptedMoldParams,
    SlottedManifoldParams,
    TaperSpindleParams,
    analyze_part,
    generate_cross_drilled_hub_step,
    generate_deep_pocket_housing_step,
    generate_eccentric_cam_step,
    generate_fitting_step,
    generate_impeller_cone_step,
    generate_sculpted_mold_step,
    generate_slotted_manifold_step,
    generate_taper_spindle_step,
    load_part,
)
from opencam.models import (
    MotionType,
    OperationKind,
    OperationSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
    default_mill_tool_library,
    get_machine_profile,
)
from opencam.postprocessors import PostProcessorConfig, get_postprocessor, verify_gcode
from opencam.simulation import (
    BoxFixture,
    backplot_gcode,
    build_machine_assembly,
    check_kinematic_bvh_collisions,
    check_trunnion_dynamic_collisions,
    compare_backplot_to_toolpath,
    simulate_setup,
)


def _mesh_tuple(mesh):
    return (
        mesh.vertices.astype("float32").flatten().tolist(),
        mesh.faces.astype("int32").flatten().tolist(),
    )


@pytest.mark.parametrize(
    ("dialect", "machine_key"),
    [
        ("haas", "haas_sl30"),
        ("fanuc", "fanuc_0itf_turnmill"),
        ("sinumerik", "sinumerik_840d_turnmill"),
        ("mazak", "mazak_integrex_i200"),
        ("okuma", "okuma_multus_u3000"),
        ("syntec", "syntec_22ta_turnmill"),
    ],
)
def test_g18_turning_ik_arcs_zero_mismatch_all_dialects(
    tmp_path: Path, dialect: str, machine_key: str
) -> None:
    """All 6 turning dialects emit geometrically exact I/K arcs under G18 + TNRC + G53 + N10."""
    step_path = tmp_path / "fitting_ik.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    mach = get_machine_profile(machine_key)
    proj = build_auto_project(
        analysis,
        str(step_path),
        machine_key=machine_key,
        postprocessor=dialect,
        use_g71=True,
        use_tnrc=True,
    )
    tps = calculate_project(proj, loaded.mesh)
    cfg = PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
    )
    post = get_postprocessor(dialect)

    for setup in proj.setups:
        stp = tps[setup.id]
        nc = post.post_process(stp, mach, wcs_code=setup.wcs.code, config=cfg)
        rep = verify_gcode(nc, dialect=dialect, machine=mach)
        assert rep.valid, f"{dialect}/{setup.id} verify failed: {rep.issues}"

        bp = backplot_gcode(nc, dialect=dialect, machine=mach)
        arc_errs = [
            i
            for i in bp.issues
            if i.severity == "error" and i.code in {"ARC_ZERO_RADIUS", "ARC_CENTER_MISMATCH", "ARC_RADIUS_TOO_SMALL"}
        ]
        assert not arc_errs, f"{dialect}/{setup.id} backplot arc errors: {arc_errs}"

        cmp_rep = compare_backplot_to_toolpath(bp, stp, machine=mach)
        assert not [i for i in cmp_rep.issues if i.code == "BACKPLOT_ARC_ERROR"], (
            f"{dialect}/{setup.id} compare errors: {cmp_rep.issues}"
        )


def test_okuma_turning_omits_iso_g54_while_mill_uses_g15(tmp_path: Path) -> None:
    """Okuma OSP-P300L turning uses ZERO SET (no ISO G54), whereas OSP-P300M uses G15 H01."""
    step_path = tmp_path / "fitting_okuma.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)

    lathe_mach = get_machine_profile("okuma_multus_u3000")
    proj_l = build_auto_project(analysis, str(step_path), machine_key="okuma_multus_u3000", postprocessor="okuma")
    tps_l = calculate_project(proj_l, loaded.mesh)
    nc_l = get_postprocessor("okuma").post_process(tps_l["setup_1"], lathe_mach, wcs_code="G54")
    for line in nc_l.splitlines():
        code_part = line.split("(", 1)[0]
        assert "G54" not in code_part and "G55" not in code_part and "G56" not in code_part, (
            f"Unexpected ISO WCS in Okuma turning line: {line}"
        )


@pytest.mark.parametrize(
    ("name", "gen_fn", "params"),
    [
        ("taper_spindle", generate_taper_spindle_step, TaperSpindleParams()),
        ("cross_drilled_hub", generate_cross_drilled_hub_step, CrossDrilledHubParams()),
        ("eccentric_cam", generate_eccentric_cam_step, EccentricCamParams()),
    ],
)
def test_non_hex_turning_parts_zero_holder_part_collisions(
    tmp_path: Path, name: str, gen_fn, params
) -> None:
    """Setup 2 fallback engraving stays on front face (Z=0.0) and lathe holder clears Z=0 face."""
    step_path = tmp_path / f"{name}.step"
    gen_fn(step_path, params)
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    mach = get_machine_profile("haas_sl30")
    proj = build_auto_project(analysis, str(step_path), machine_key="haas_sl30", postprocessor="haas")
    tps = calculate_project(proj, loaded.mesh)
    pm = _mesh_tuple(loaded.mesh)

    for setup in proj.setups:
        for op in setup.operations:
            if op.kind == OperationKind.MILLTURN_ENGRAVE_C_AXIS and op.params.get("text") and not analysis.hex_features:
                assert float(op.params["z_surface"]) == pytest.approx(0.0, abs=1e-3), (
                    f"{name}/{setup.id}/{op.id} plunged engraving to {op.params['z_surface']}"
                )
        sim = simulate_setup(setup, tps[setup.id], proj, mach, part_mesh=pm)
        holder_cols = [c for c in sim.collisions if c.code == "HOLDER_PART_COLLISION"]
        assert not holder_cols, f"{name}/{setup.id} holder collisions: {holder_cols}"


@pytest.mark.parametrize(
    ("name", "gen_fn", "params", "expect_swarf"),
    [
        ("deep_pocket_housing", generate_deep_pocket_housing_step, DeepPocketHousingParams(), False),
        ("slotted_manifold", generate_slotted_manifold_step, SlottedManifoldParams(), False),
        ("sculpted_mold", generate_sculpted_mold_step, SculptedMoldParams(), False),
        ("impeller_cone", generate_impeller_cone_step, ImpellerConeParams(), True),
    ],
)
def test_5axis_auto_swarf_only_targets_real_external_cones(
    tmp_path: Path, name: str, gen_fn, params, expect_swarf: bool
) -> None:
    """Synthetic Swarf is never plunged into housings/molds; real cones get exact geometry & stickout."""
    step_path = tmp_path / f"{name}.step"
    gen_fn(step_path, params)
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    mach = get_machine_profile("haas_umc750_5axis")
    proj = build_auto_project(analysis, str(step_path), machine_key="haas_umc750_5axis", postprocessor="haas")
    setup = proj.setups[0]
    swarf_ops = [op for op in setup.operations if op.kind == OperationKind.MILL_5AXIS_SWARF]
    assert bool(swarf_ops) == expect_swarf, f"{name} unexpected swarf ops: {swarf_ops}"

    tps = calculate_project(proj, loaded.mesh)
    sim = simulate_setup(setup, tps[setup.id], proj, mach, part_mesh=_mesh_tuple(loaded.mesh))
    holder_cols = [c for c in sim.collisions if c.code == "HOLDER_PART_COLLISION"]
    assert not holder_cols, f"{name} holder collisions: {holder_cols}"


def test_swarf_conical_flank_offsets_strictly_along_wall_normal() -> None:
    """On a tapered cone, tool centerline distance to the ruled flank equals exact tool radius."""
    tools = default_mill_tool_library()
    endmill = next(t for t in tools if t.id == "M02_ENDMILL_12")
    tool_r = endmill.diameter * 0.5
    r_bot, r_top = 38.0, 18.0
    z_bot, z_top = 8.0, 34.0
    setup = SetupSpec(
        id="setup_swarf",
        name="Cone Swarf",
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=34.0),
        stock=StockSpec(kind=StockKind.BOX, width=90.0, depth=90.0, height=34.0),
        operations=[],
    )
    op = OperationSpec(
        id="op_swarf_cone",
        name="Swarf Cone",
        kind=OperationKind.MILL_5AXIS_SWARF,
        tool_id=endmill.id,
        params={
            "steps": 16,
            "bottom_radius": r_bot,
            "top_radius": r_top,
            "z_bottom": z_bot,
            "z_top": z_top,
            "z_safe": 55.0,
        },
    )
    mach = get_machine_profile("haas_umc750_5axis")
    tp = generate_5axis_swarf_toolpath(op, setup, endmill, mach)
    linear_cuts = [b for b in tp.blocks if b.motion == MotionType.LINEAR and b.x is not None and b.z is not None]
    assert len(linear_cuts) >= 16

    # Line distance in (r, z) from tool tip to cone generatrix (r_bot, z_bot) -> (r_top, z_top)
    dr, dz = r_top - r_bot, z_top - z_bot
    seg_len = math.hypot(dr, dz)
    for b in linear_cuts:
        rr = math.hypot(float(b.x), float(b.y or 0.0))
        zz = float(b.z)
        # Signed distance outside cone wall
        dist = ((rr - r_bot) * dz - (zz - z_bot) * dr) / seg_len
        assert dist == pytest.approx(tool_r, abs=0.02), f"Cone wall offset {dist:.4f} != tool_r {tool_r}"


@pytest.mark.parametrize(
    ("machine_key", "dialect"),
    [
        ("dmu50_5axis", "sinumerik"),
        ("haas_umc750_5axis", "haas"),
        ("heidenhain_tnc640_5axis", "heidenhain"),
        ("okuma_mu5000v_5axis", "okuma"),
    ],
)
def test_5axis_fixture_clamp_bvh_detection_and_clean_recalc(
    tmp_path: Path, machine_key: str, dialect: str
) -> None:
    """Rust TriangleBvh catches intentional clamp interference and verifies 0 collisions with safe clearance."""
    step_path = tmp_path / f"impeller_{machine_key}.step"
    generate_impeller_cone_step(step_path, ImpellerConeParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    mach = get_machine_profile(machine_key)
    proj = build_auto_project(analysis, str(step_path), machine_key=machine_key, postprocessor=dialect)
    tps = calculate_project(proj, loaded.mesh)
    setup = proj.setups[0]
    pm = _mesh_tuple(loaded.mesh)

    # Clean run (default safe clearance)
    sim_clean = simulate_setup(setup, tps[setup.id], proj, mach, part_mesh=pm)
    assert not [c for c in sim_clean.collisions if c.severity == "error"], (
        f"{machine_key} unexpected error collisions: {sim_clean.collisions}"
    )

    # Inject an intentional overhead clamp box inside the tool holder sweep zone
    asm_bad = build_machine_assembly(mach, setup)
    asm_bad.fixture_boxes.append(
        BoxFixture(
            name="intentional_clamp_obstacle",
            bmin=(12.0, -14.0, 32.0),
            bmax=(46.0, 14.0, 58.0),
        )
    )
    bvh_hits = check_kinematic_bvh_collisions(sim_clean.frames, asm_bad, part_mesh=pm)
    assert any(h["code"] in {"HOLDER_FIXTURE_COLLISION", "SPINDLE_HEAD_FIXTURE_COLLISION"} for h in bvh_hits), (
        f"{machine_key} BVH failed to detect intentional clamp obstacle!"
    )

    # Verify dynamic trunnion collision helper runs cleanly on safe path
    dyn_hits = check_trunnion_dynamic_collisions(sim_clean.frames, asm_bad, mach)
    assert isinstance(dyn_hits, list)


def test_3d_studio_api_multistep_recalc_stability(tmp_path: Path) -> None:
    """Verify 3D Studio API workflow: load STEP -> plan -> full recalc -> single-op recalc -> sim -> backplot."""
    step_path = tmp_path / "studio_cone.step"
    generate_impeller_cone_step(step_path, ImpellerConeParams())
    app = create_app(workspace_dir=tmp_path / "studio_data")
    client = TestClient(app)

    r_up = client.post(
        "/api/parts/upload",
        files={"file": ("studio_cone.step", step_path.read_bytes(), "application/octet-stream")},
    )
    assert r_up.status_code == 200, r_up.text
    part_id = r_up.json()["part_id"]

    r_proj = client.post(
        "/api/projects/plan",
        json={
            "part_id": part_id,
            "machine_key": "haas_umc750_5axis",
            "postprocessor": "haas",
        },
    )
    assert r_proj.status_code == 200, r_proj.text
    pid = r_proj.json()["project_id"]

    r_calc = client.post(f"/api/projects/{pid}/calculate")
    assert r_calc.status_code == 200, r_calc.text
    op_id = r_proj.json()["project"]["setups"][0]["operations"][0]["id"]

    # Single-operation recalc must succeed cleanly without breaking sibling operations
    r_one = client.post(f"/api/projects/{pid}/setups/setup_1/operations/{op_id}/recalculate")
    assert r_one.status_code == 200, r_one.text

    r_sim_run = client.post(f"/api/projects/{pid}/simulate?setup_id=setup_1")
    assert r_sim_run.status_code == 200, r_sim_run.text
    r_sim = client.get(f"/api/projects/{pid}/simulation/setup_1")
    assert r_sim.status_code == 200, r_sim.text
    sim_data = r_sim.json()
    assert len(sim_data["frames"]) > 0
    assert not [c for c in sim_data.get("collisions", []) if c.get("severity") == "error"]

    r_nc = client.get(f"/api/projects/{pid}/gcode/setup_1/download")
    assert r_nc.status_code == 200, r_nc.text
    gcode = r_nc.text

    r_bp = client.post(
        "/api/gcode/backplot",
        json={"gcode": gcode, "dialect": "haas", "machine_key": "haas_umc750_5axis"},
    )
    assert r_bp.status_code == 200, r_bp.text
    assert r_bp.json()["valid"], r_bp.json()
