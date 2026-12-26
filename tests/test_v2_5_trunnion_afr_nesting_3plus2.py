"""Milestone v2.5 verification suite:
1. Dynamic 5-Axis Trunnion / Rotary Table Kinematics & Collision Check (AC_TABLE & BC_TABLE world
   transforms, TRUNNION_HEAD_COLLISION against tilted platter/yokes/bed/column, MACHINE_TRAVEL_EXCEEDED,
   and 3D viewport trunnion animation hooks).
2. AFR-Adaptive Process Templates (boundary/contour/profile/z_bottom/stock_radius/major_diameter/
   across_flats/z_min_limit adaptation with adapt_geometry=True default & False backwards compat).
3. Non-Centered single_wcs Nesting (geometric XY center + arc extrema pivot across 0/90/180/270 deg
   and mixed compact_2d rotations without drifting outside sheet margins).
4. Auto 3+2 Multi-Face STEP Indexing Planner (multi_face_prism tilted_planes + synthetic tilted_holes
   across HAAS, Fanuc, Sinumerik, Heidenhain, and Okuma with verify_gcode + backplot_gcode + 0 collisions).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import (
    NestingConfig,
    build_auto_project,
    calculate_project,
    nest_setup_toolpath,
)
from opencam.geometry import (
    FittingParams,
    MultiFacePrismParams,
    PartAnalysis,
    PocketPlateParams,
    analyze_part,
    generate_multi_face_prism_step,
    load_part,
)
from opencam.geometry.analyzer import DetectedTiltedHole, DetectedTiltedPlane
from opencam.models import (
    MotionType,
    OperationKind,
    OperationToolpath,
    SetupSpec,
    SetupToolpath,
    StockKind,
    StockSpec,
    ToolpathBlock,
    WorkpieceCoordinateSystem,
    get_machine_profile,
)
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.service import OpenCAMService
from opencam.simulation import (
    SimulationFrame,
    backplot_gcode,
    build_machine_assembly,
    check_trunnion_dynamic_collisions,
    forward_tool_axis,
    simulate_setup,
    trunnion_world_transform,
)


# ---------------------------------------------------------------------------
# 1. Dynamic 5-Axis Trunnion Kinematics & Collision Check
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("kin", "a_deg", "b_deg", "c_deg"),
    [
        ("AC_TABLE", 30.0, 0.0, 45.0),
        ("AC_TABLE", -75.0, 0.0, 135.0),
        ("AC_TABLE", 105.0, 0.0, -60.0),
        ("BC_TABLE", 0.0, 40.0, 25.0),
        ("BC_TABLE", 0.0, 110.0, -140.0),
    ],
)
def test_trunnion_world_transform_inverts_forward_tool_axis(
    kin: str, a_deg: float, b_deg: float, c_deg: float
) -> None:
    """R_{W->M} maps forward_tool_axis(A, B, C) strictly onto vertical machine spindle axis (0, 0, 1)."""
    pivot_z = -42.0
    v_w = forward_tool_axis(a_deg=a_deg, b_deg=b_deg, c_deg=c_deg, kinematics=kin)
    p0 = trunnion_world_transform((0.0, 0.0, pivot_z), a_deg, b_deg, c_deg, pivot_z, kin)
    p1 = trunnion_world_transform(
        (v_w[0], v_w[1], pivot_z + v_w[2]), a_deg, b_deg, c_deg, pivot_z, kin
    )
    dv = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    assert abs(dv[0]) < 1e-4
    assert abs(dv[1]) < 1e-4
    assert abs(dv[2] - 1.0) < 1e-4


@pytest.mark.parametrize(
    ("machine_key", "a_deg", "b_deg", "c_deg"),
    [
        ("dmu50_5axis", 95.0, 0.0, 0.0),
        ("haas_umc750_5axis", 0.0, 95.0, 0.0),
        ("heidenhain_tnc640_5axis", 95.0, 0.0, 15.0),
        ("okuma_mu5000v_5axis", -95.0, 0.0, -10.0),
    ],
)
def test_trunnion_dynamic_collision_detects_steep_tilt_head_crash(
    machine_key: str, a_deg: float, b_deg: float, c_deg: float
) -> None:
    """Steep A/B trunnion tilt positioning spindle near tilted platter rim triggers TRUNNION_HEAD_COLLISION."""
    machine = get_machine_profile(machine_key)
    setup = SetupSpec(
        id="setup_1",
        name="5-Axis Trunnion Test",
        program_number=5100,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=40.0),
        stock=StockSpec(kind=StockKind.BOX, width=84.0, depth=72.0, height=40.0),
        operations=[],
    )
    asm = build_machine_assembly(machine, setup)
    assert asm.has_trunnion is True

    # Safe upright frame at A=0, B=0 high above workpiece -> 0 collisions
    safe_frame = SimulationFrame(
        op_id="op_safe",
        op_name="Safe Top",
        tool_number=2,
        live_tool=True,
        motion="linear",
        x=0.0,
        y=0.0,
        z=40.0,
        a=0.0,
        b=0.0,
        c=0.0,
        ax=0.0,
        ay=0.0,
        az=1.0,
    )
    assert check_trunnion_dynamic_collisions([safe_frame], asm, machine) == []

    # Dangerous steep tilt where vertical spindle head sweeps directly through the raised platter/yoke
    ax_vec = forward_tool_axis(a_deg=a_deg, b_deg=b_deg, c_deg=c_deg, kinematics=machine.five_axis_kinematics)
    # Position tip near the lower workpiece flank on the side where the tilted platter rises above Z
    if machine.five_axis_kinematics == "AC_TABLE":
        tx = 0.0
        ty = 28.0 if a_deg > 0 else -28.0
    else:
        tx = -28.0 if b_deg > 0 else 28.0
        ty = 0.0
    crash_frame = SimulationFrame(
        op_id="op_steep",
        op_name="Steep Tilt Crash",
        tool_number=2,
        live_tool=True,
        motion="linear",
        x=tx,
        y=ty,
        z=-10.0,
        a=a_deg,
        b=b_deg,
        c=c_deg,
        ax=ax_vec[0],
        ay=ax_vec[1],
        az=ax_vec[2],
    )
    hits = check_trunnion_dynamic_collisions([safe_frame, crash_frame], asm, machine)
    codes = {h["code"] for h in hits}
    assert "TRUNNION_HEAD_COLLISION" in codes, f"Expected TRUNNION_HEAD_COLLISION on {machine_key}, got {hits}"
    hit = next(h for h in hits if h["code"] == "TRUNNION_HEAD_COLLISION")
    assert hit["operation_id"] == "op_steep"
    assert hit["frame_index"] == 1


def test_trunnion_dynamic_collision_detects_bed_and_travel_excursion() -> None:
    """Oversized workpiece tilted steeply catches bed crash (TRUNNION_HEAD_COLLISION) & world travel limit."""
    machine = get_machine_profile("dmu50_5axis")
    setup = SetupSpec(
        id="setup_1",
        name="Oversized 5-Axis Block",
        program_number=5101,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=60.0),
        stock=StockSpec(kind=StockKind.BOX, width=220.0, depth=220.0, height=60.0),
        operations=[],
    )
    asm = build_machine_assembly(machine, setup)
    # At A=90 deg, platter radius = 220*2.1/2 = 231 mm => bottom rim drops to pivot_z - 231 = -273 < z_min (-200)!
    # And tip at (0, 0, 260) rotates in world Y to ~-302 < y_min (-225)!
    f = SimulationFrame(
        op_id="op_over",
        op_name="Oversized Tilt",
        tool_number=2,
        live_tool=True,
        motion="linear",
        x=0.0,
        y=0.0,
        z=260.0,
        a=90.0,
        b=0.0,
        c=0.0,
        ax=0.0,
        ay=-1.0,
        az=0.0,
    )
    hits = check_trunnion_dynamic_collisions([f], asm, machine)
    codes = {h["code"] for h in hits}
    assert "TRUNNION_HEAD_COLLISION" in codes
    assert "MACHINE_TRAVEL_EXCEEDED" in codes


def test_viewport3d_contains_dynamic_trunnion_animation_hooks() -> None:
    """Verify frontend/js/viewport3d.js wires dynamic trunnion cradle/platter rotation and state hook."""
    js = Path("frontend/js/viewport3d.js").read_text(encoding="utf-8")
    assert "trunnionCradlePivot" in js
    assert "trunnionPlatterGroup" in js
    assert "__opencamTrunnionState" in js
    assert "BC_TABLE" in js


# ---------------------------------------------------------------------------
# 2. AFR-Adaptive Process Templates
# ---------------------------------------------------------------------------
def test_afr_adaptive_templates_milling_and_backwards_compat(tmp_path: Path) -> None:
    """mill_deep_pocket_hsm adapts boundary, contour & z_bottom to large vs small pocket plates."""
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_mill_tpl")

    # Large thick plate: 160 x 100 x 30 mm
    big_part = svc.generate_reference_part(
        "pocket_plate",
        params=PocketPlateParams(width=160.0, depth=100.0, height=30.0, pocket_width=100.0, pocket_depth=60.0, pocket_z=12.0).model_dump(),
    )
    p_big = svc.plan_operations(big_part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    res_big = svc.apply_process_template(p_big.project_id, "mill_deep_pocket_hsm")
    assert res_big.geometry_adapted is True
    assert "boundary" in res_big.adapted_fields
    assert "z_bottom" in res_big.adapted_fields

    # Small thin plate: 52 x 42 x 12 mm
    small_part = svc.generate_reference_part(
        "pocket_plate",
        params=PocketPlateParams(width=52.0, depth=42.0, height=12.0, pocket_width=30.0, pocket_depth=24.0, pocket_z=5.0, island_diameter=10.0).model_dump(),
    )
    p_small = svc.plan_operations(small_part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    res_small = svc.apply_process_template(p_small.project_id, "mill_deep_pocket_hsm")
    assert res_small.geometry_adapted is True

    big_b = res_big.project.setups[0].operations[0].params["boundary"]
    small_b = res_small.project.setups[0].operations[0].params["boundary"]
    big_w = max(pt[0] for pt in big_b) - min(pt[0] for pt in big_b)
    small_w = max(pt[0] for pt in small_b) - min(pt[0] for pt in small_b)
    assert big_w > 95.0, f"Expected adapted big pocket width > 95 mm, got {big_w}"
    assert small_w < 42.0, f"Expected adapted small pocket width < 42 mm, got {small_w}"

    # Thin 12 mm plate must stay safely above Z=0 bottom (never plunge through bottom!)
    small_op1_zbot = res_small.project.setups[0].operations[0].params["z_bottom"]
    small_op2_zbot = res_small.project.setups[0].operations[1].params["z_bottom"]
    assert 0.5 < small_op2_zbot < small_op1_zbot < 12.0

    # Both adapted projects must postprocess cleanly & pass backplot
    pp_big = svc.postprocess(p_big.project_id)
    pp_small = svc.postprocess(p_small.project_id)
    assert pp_big.all_valid, pp_big.setups[0].verification.issues
    assert pp_small.all_valid, pp_small.setups[0].verification.issues
    assert backplot_gcode(pp_big.setups[0].gcode, dialect="fanuc").valid
    assert backplot_gcode(pp_small.setups[0].gcode, dialect="fanuc").valid

    # Backwards compatibility: adapt_geometry=False keeps exact template coordinates
    p_raw = svc.plan_operations(small_part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    res_raw = svc.apply_process_template(p_raw.project_id, "mill_deep_pocket_hsm", adapt_geometry=False)
    assert res_raw.geometry_adapted is False
    assert res_raw.project.setups[0].operations[0].params["boundary"] == [
        [-34.0, -24.0],
        [34.0, -24.0],
        [34.0, 24.0],
        [-34.0, 24.0],
    ]
    assert res_raw.project.setups[0].operations[0].params["z_bottom"] == 10.0


def test_afr_adaptive_templates_turning_fitting_and_rest_api(tmp_path: Path) -> None:
    """turning_threaded_fitting adapts stock_radius, profile, major_diameter, across_flats & z_min_limit."""
    app = create_app(workspace_dir=tmp_path / "api_afr_tpl")
    client = TestClient(app)

    # Custom smaller fitting: M20x1.5, Hex S27, groove D17.8 (differs sharply from built-in M27 / S32)
    r_part = client.post(
        "/api/parts/generate",
        json={
            "family": "fitting",
            "params": FittingParams(
                thread_diameter=20.0,
                groove_diameter=17.8,
                hex_across_flats=27.0,
                tail_diameter=22.0,
                tail_groove_diameter=20.0,
                through_bore_diameter=4.0,
                counterbore_diameter=12.0,
            ).model_dump(),
        },
    )
    assert r_part.status_code == 200, r_part.text
    part_id = r_part.json()["part_id"]

    r_plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_sl30", "postprocessor": "haas"},
    )
    assert r_plan.status_code == 200
    pid = r_plan.json()["project_id"]

    r_apply = client.post(
        f"/api/projects/{pid}/apply-template/turning_threaded_fitting",
        json={"material_override": "steel_45", "adapt_geometry": True},
    )
    assert r_apply.status_code == 200, r_apply.text
    data = r_apply.json()
    assert data["geometry_adapted"] is True
    for expected_key in ("stock_radius", "profile", "z_min_limit", "major_diameter", "across_flats"):
        assert expected_key in data["adapted_fields"], f"Missing {expected_key} in {data['adapted_fields']}"

    ops = data["project"]["setups"][0]["operations"]
    thread_op = next(o for o in ops if o["kind"] == "lathe_od_thread")
    hex_op = next(o for o in ops if o["kind"] == "millturn_hex_c_axis")
    rough_op = next(o for o in ops if o["kind"] == "lathe_od_rough")

    assert abs(thread_op["params"]["major_diameter"] - 20.0) < 0.5
    assert abs(hex_op["params"]["across_flats"] - 27.0) < 0.5
    assert rough_op["params"]["stock_radius"] < 19.5
    assert "z_min_limit" in rough_op["params"] and rough_op["params"]["z_min_limit"] < -5.0

    # End-to-end postprocessing after adaptation must be valid
    r_pp = client.get(f"/api/projects/{pid}/gcode?setup_id=setup_1&postprocessor=haas")
    assert r_pp.status_code == 200
    assert r_pp.json()["all_valid"] is True


# ---------------------------------------------------------------------------
# 3. Non-Centered single_wcs Nesting (0 / 90 / 180 / 270 deg + arcs)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rot_deg", [0, 90, 180, 270])
def test_non_centered_single_wcs_nesting_all_rotations_stay_inside_sheet(rot_deg: int) -> None:
    """Non-centered [0..80, 0..50] contour + arc toolpath rotates cleanly around its own center in single_wcs."""
    machine = get_machine_profile("haas_vf2_mill")
    post = get_postprocessor("fanuc")
    setup = SetupSpec(
        id="setup_nc",
        name="Non-Centered Plate",
        program_number=4400,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=15.0),
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=50.0, height=15.0),
        operations=[],
    )
    # Deliberately non-centered path in X=[0..80], Y=[0..50] with leading partial-axis rapid & a G02 semicircle
    op_tp = OperationToolpath(
        operation_id="op_nc_contour",
        operation_name="Non-Centered Perimeter + Arc",
        operation_kind="mill_2d_contour",
        tool_id="M02_ENDMILL_12",
        tool_number=2,
        tool_offset=2,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=4000.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=35.0, live_tool=True),
            # Partial X-only rapid first to guard against cur_y defaulting to 0.0
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, y=0.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, z=10.0, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=80.0, y=0.0, feed=600.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=80.0, y=50.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=50.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, live_tool=True),
            # Internal semicircular arc centered at (40, 25), R=10 -> X=[30..50], Y=[25..35]
            ToolpathBlock(motion=MotionType.RAPID, z=35.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=30.0, y=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, z=10.0, feed=200.0, live_tool=True),
            ToolpathBlock(
                motion=MotionType.ARC_CW,
                x=50.0,
                y=25.0,
                i=10.0,
                j=0.0,
                feed=500.0,
                live_tool=True,
            ),
            ToolpathBlock(motion=MotionType.RAPID, z=35.0, live_tool=True),
        ],
    )
    op_tp.recompute_metrics()
    stp = SetupToolpath(setup_id="setup_nc", setup_name="Non-Centered", program_number=4400, operations=[op_tp])

    cfg = NestingConfig(
        part_count=4,
        sheet_width_mm=300.0,
        sheet_depth_mm=240.0,
        margin_x_mm=15.0,
        margin_y_mm=15.0,
        clearance_mm=12.0,
        layout_mode="grid",
        allowed_rotations_deg=[rot_deg],
        output_mode="single_wcs",
        base_wcs="G54",
        consolidate_tools=True,
        z_safe_mm=45.0,
        run_backplot=True,
    )
    res = nest_setup_toolpath(setup, stp, machine, post, "fanuc", cfg)
    assert res.placed_parts == 4
    assert res.verification.valid, f"[rot={rot_deg}] verify issues: {res.verification.issues}"
    assert res.backplot_valid is True, f"[rot={rot_deg}] backplot issues: {res.backplot_issues}"

    bp = backplot_gcode(res.gcode, dialect="fanuc", machine=machine)
    assert bp.valid
    assert bp.arcs_count == 4

    # Cutting bounds must match exact union of placement boxes (never shifted +W/2 or outside sheet margins!)
    exp_x_min = min(p.origin_x_mm for p in res.placements)
    exp_x_max = max(p.origin_x_mm + p.width_mm for p in res.placements)
    exp_y_min = min(p.origin_y_mm for p in res.placements)
    exp_y_max = max(p.origin_y_mm + p.depth_mm for p in res.placements)

    assert bp.cutting_bounds.x_min >= cfg.margin_x_mm - 0.05
    assert bp.cutting_bounds.x_max <= cfg.sheet_width_mm - cfg.margin_x_mm + 0.05
    assert bp.cutting_bounds.y_min >= cfg.margin_y_mm - 0.05
    assert bp.cutting_bounds.y_max <= cfg.sheet_depth_mm - cfg.margin_y_mm + 0.05

    assert abs(bp.cutting_bounds.x_min - exp_x_min) < 0.05
    assert abs(bp.cutting_bounds.x_max - exp_x_max) < 0.05
    assert abs(bp.cutting_bounds.y_min - exp_y_min) < 0.05
    assert abs(bp.cutting_bounds.y_max - exp_y_max) < 0.05


# ---------------------------------------------------------------------------
# 4. Auto 3+2 Multi-Face STEP Indexing Planner (5 Controllers)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("machine_key", "dialect", "plane_token"),
    [
        ("haas_umc750_5axis", "haas", "G68.2"),
        ("haas_umc750_5axis", "fanuc", "G68.2"),
        ("dmu50_5axis", "sinumerik", "CYCLE800"),
        ("heidenhain_tnc640_5axis", "heidenhain", "PLANE SPATIAL"),
        ("okuma_mu5000v_5axis", "okuma", "G68.2"),
    ],
)
def test_auto_3plus2_multi_face_prism_across_5_controllers(
    tmp_path: Path, machine_key: str, dialect: str, plane_token: str
) -> None:
    """multi_face_prism STEP auto-plans 3+2 indexed ops per tilted face with 0 collisions across 5 dialects."""
    step_path = generate_multi_face_prism_step(tmp_path / f"prism_{dialect}.step", MultiFacePrismParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    assert len(analysis.tilted_planes) >= 2, f"Expected >=2 tilted planes on multi_face_prism, got {analysis.tilted_planes}"

    project = build_auto_project(
        analysis,
        part_file=str(step_path),
        machine_key=machine_key,
        postprocessor=dialect,
    )
    setup = project.setups[0]
    indexed_ops = [op for op in setup.operations if op.kind == OperationKind.MILL_3PLUS2_INDEXED]
    assert len(indexed_ops) == len(analysis.tilted_planes)
    assert project.metadata["afr_summary"]["indexed_3plus2_faces"] == len(analysis.tilted_planes)

    # Distinct tilted planes with safe inter-plane world_z_safe
    normals = {tuple(op.params["plane_normal"]) for op in indexed_ops}
    assert len(normals) >= 2
    for op in indexed_ops:
        assert op.params["world_z_safe"] > analysis.max_z + 10.0

    machine = get_machine_profile(machine_key)
    tps = calculate_project(project, mesh=loaded.mesh)
    stp = tps[setup.id]

    post = get_postprocessor(dialect)
    gcode = post.post_process(stp, machine, wcs_code=setup.wcs.code)
    assert gcode.count(plane_token) >= 2, f"Expected >=2 '{plane_token}' blocks on {dialect}"

    ver = verify_gcode(gcode, dialect=dialect, machine=machine)
    assert ver.valid, f"[{dialect}] verify_gcode failed: {ver.issues}"

    bp = backplot_gcode(gcode, dialect=dialect, machine=machine, include_mesh=False)
    assert bp.valid, f"[{dialect}] backplot_gcode failed: {bp.issues}"
    assert bp.motion_blocks > 20

    part_mesh = (
        loaded.mesh.vertices.astype(float).ravel().tolist(),
        loaded.mesh.faces.astype(int).ravel().tolist(),
    )
    sim = simulate_setup(setup, stp, project, machine, include_mesh=False, part_mesh=part_mesh)
    assert sim.collision_free, f"[{dialect}] collisions: {[c.model_dump() for c in sim.collisions]}"
    assert sim.removed_volume_mm3 > 0.0
    # Verify frames actually include non-zero rotary angles on tilted faces
    has_rotary = any(abs(fr.a) > 5.0 or abs(fr.b) > 5.0 for fr in sim.frames)
    assert has_rotary


@pytest.mark.parametrize(
    ("machine_key", "dialect"),
    [
        ("haas_umc750_5axis", "haas"),
        ("haas_umc750_5axis", "fanuc"),
        ("dmu50_5axis", "sinumerik"),
        ("heidenhain_tnc640_5axis", "heidenhain"),
        ("okuma_mu5000v_5axis", "okuma"),
    ],
)
def test_auto_3plus2_tilted_holes_and_planes_across_5_controllers(
    machine_key: str, dialect: str
) -> None:
    """Auto 3+2 planner handles combined tilted_planes + tilted_holes with canned cycles & 0 collisions."""
    ang = math.radians(25.0)
    analysis = PartAnalysis(
        part_name="IndexedPrismWithHoles",
        is_rotational=False,
        total_length=40.0,
        max_outer_diameter=90.0,
        min_z=0.0,
        max_z=40.0,
        volume_mm3=200000.0,
        estimated_mass_kg_steel=1.57,
        recommended_stock_kind="box",
        recommended_stock_diameter=96.0,
        recommended_stock_length=44.0,
        tilted_planes=[
            DetectedTiltedPlane(
                origin=(-22.0, 0.0, 32.0),
                normal=(-math.sin(ang), 0.0, math.cos(ang)),
                tilt_angle_deg=25.0,
                c_angle_deg=180.0,
                width=40.0,
                length=30.0,
                area=1200.0,
                contour_2d=[(-12.0, -10.0), (12.0, -10.0), (12.0, 10.0), (-12.0, 10.0)],
            ),
        ],
        tilted_holes=[
            DetectedTiltedHole(
                diameter=8.0,
                x=22.0,
                y=0.0,
                z=32.0,
                axis=(math.sin(ang), 0.0, math.cos(ang)),
                tilt_angle_deg=25.0,
                depth=12.0,
                c_angle_deg=0.0,
            ),
        ],
    )
    project = build_auto_project(analysis, machine_key=machine_key, postprocessor=dialect)
    setup = project.setups[0]
    indexed_ops = [op for op in setup.operations if op.kind == OperationKind.MILL_3PLUS2_INDEXED]
    assert len(indexed_ops) == 2
    assert any(op.params.get("feature_type") == "contour" for op in indexed_ops)
    assert any(op.params.get("feature_type") == "drill" for op in indexed_ops)
    assert project.metadata["afr_summary"]["indexed_3plus2_holes"] == 1

    machine = get_machine_profile(machine_key)
    tps = calculate_project(project)
    stp = tps[setup.id]
    gcode = get_postprocessor(dialect).post_process(stp, machine, wcs_code=setup.wcs.code)

    ver = verify_gcode(gcode, dialect=dialect, machine=machine)
    assert ver.valid, f"[{dialect}] verify issues: {ver.issues}"

    bp = backplot_gcode(gcode, dialect=dialect, machine=machine, include_mesh=False)
    assert bp.valid, f"[{dialect}] backplot issues: {bp.issues}"

    sim = simulate_setup(setup, stp, project, machine, include_mesh=False)
    assert sim.collision_free, f"[{dialect}] collisions: {[c.model_dump() for c in sim.collisions]}"
    assert any(fr.motion == "drill" for fr in sim.frames)
