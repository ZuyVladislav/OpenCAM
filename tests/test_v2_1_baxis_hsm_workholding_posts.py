"""Milestone v2.1 verification suite:
1. Autonomous B-Axis AFR (tilted_holes & tilted_planes 15..75 deg), Auto-Planning, G83/CYCLE83 in tilted plane & auto VoxelIpwStock
2. Advanced Industrial Milling Strategies (MILL_PLUNGE_ROUGH, MILL_TROCHOIDAL_SLOT, MILL_3D_PENCIL)
3. Multi-Setup Part Flip & Workholding Optimizer (datum area, thread exclusion, Setup Sheet) + Dual-Turret WASM Time Sync
4. Brother Speedio (brother / brother_speedio_s700) & Syntec (syntec / syntec_22ta_turnmill) postprocessors, verifier & Studio UI
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import trimesh

from opencam.cam import (
    build_auto_project,
    calculate_setup,
    detect_concave_pencil_chains,
    generate_3d_pencil_toolpath,
    generate_plunge_roughing_toolpath,
    generate_trochoidal_slot_toolpath,
)
from opencam.geometry.analyzer import (
    DetectedCylinder,
    DetectedThread,
    PartAnalysis,
    ProfilePoint,
    analyze_part,
)
from opencam.geometry.loader import load_part
from opencam.models.cldata import (
    CycleTapData,
    MotionType,
    OperationToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile, list_machine_profiles
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import (
    ToolCategory,
    ToolSpec,
    default_mill_tool_library,
    default_turnmill_tool_library,
)
from opencam.postprocessors import (
    PostProcessorConfig,
    get_post_config_preset,
    get_postprocessor,
    list_postprocessors,
    verify_gcode,
)
from opencam.reports import build_setup_sheet_data, generate_setup_sheet_html
from opencam.simulation import simulate_setup
from opencam.simulation.engine import HAS_RUST_VOXEL

try:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    HAS_OCP = True
except Exception:  # pragma: no cover
    HAS_OCP = False


def _make_baxis_test_step(path: Path) -> Path:
    """Create a rotational cylinder (D44 x L64) with a 45deg angled flat and a 35deg angled hole."""
    # Main rotational body: Z in [0, 64], R = 22 mm
    base = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 22.0, 64.0).Shape()

    # Cut a 45deg tilted flat on the +X side around Z = 48 (normal = (sin45, 0, cos45))
    n45 = gp_Dir(math.sin(math.radians(45.0)), 0.0, math.cos(math.radians(45.0)))
    ax_flat = gp_Ax2(gp_Pnt(18.5, 0.0, 48.0), n45)
    # Build box centered in local XY around ax_flat, extending outward along +n45 to slice a crisp tilted flat
    box_raw = BRepPrimAPI_MakeBox(ax_flat, 18.0, 18.0, 14.0).Shape()
    # Shift box by (-9, -9, 0) in ax_flat frame so the flat is centered at (18.5, 0, 48)
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec

    vx = ax_flat.XDirection()
    vy = ax_flat.YDirection()
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(-9.0 * vx.X() - 9.0 * vy.X(), -9.0 * vx.Y() - 9.0 * vy.Y(), -9.0 * vx.Z() - 9.0 * vy.Z()))
    flat_cutter = BRepBuilderAPI_Transform(box_raw, tr, True).Shape()
    body = BRepAlgoAPI_Cut(base, flat_cutter).Shape()

    # Cut a 35deg angled hole (D6, R=3) entering from the -X side around Z = 44 (axis pointing outward: (-sin35, 0, cos35))
    ax_dir_in = gp_Dir(math.sin(math.radians(35.0)), 0.0, -math.cos(math.radians(35.0)))
    # Start outside at (-26, 0, 50) and drill 18 mm inward along ax_dir_in
    hole_ax = gp_Ax2(gp_Pnt(-24.0, 0.0, 48.0), ax_dir_in)
    hole_cyl = BRepPrimAPI_MakeCylinder(hole_ax, 3.0, 18.0).Shape()
    body = BRepAlgoAPI_Cut(body, hole_cyl).Shape()

    writer = STEPControl_Writer()
    writer.Transfer(body, STEPControl_AsIs)
    writer.Write(str(path))
    return path


# ---------------------------------------------------------------------------
# 1. Autonomous B-Axis AFR, Auto-Planning, Tilted G83/CYCLE83 & Auto Voxel IPW
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_OCP, reason="OpenCASCADE OCP not installed")
@pytest.mark.parametrize(
    ("machine_key", "dialect", "expected_plane", "expected_drill"),
    [
        ("mazak_integrex_i200", "mazak", "G68.2", "G83"),
        ("okuma_multus_u3000", "okuma", "G68.2", "G83"),
        ("dual_turret_subspindle", "sinumerik", "CYCLE800(", "CYCLE83("),
    ],
)
def test_autonomous_baxis_afr_autoplan_tilted_drill_and_auto_voxel_ipw(
    tmp_path: Path,
    machine_key: str,
    dialect: str,
    expected_plane: str,
    expected_drill: str,
) -> None:
    step_path = _make_baxis_test_step(tmp_path / f"baxis_part_{machine_key}.step")
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)

    assert analysis.is_rotational is True
    assert len(analysis.tilted_holes) >= 1, f"Expected angled hole in AFR, got {analysis.tilted_holes}"
    assert len(analysis.tilted_planes) >= 1, f"Expected angled flat/plane in AFR, got {analysis.tilted_planes}"

    th = analysis.tilted_holes[0]
    assert abs(th.diameter - 6.0) <= 0.2
    assert 30.0 <= th.tilt_angle_deg <= 40.0
    assert th.depth >= 3.0

    tp_feat = analysis.tilted_planes[0]
    assert 40.0 <= tp_feat.tilt_angle_deg <= 50.0
    assert tp_feat.area >= 10.0
    assert len(tp_feat.contour_2d) >= 3

    # Auto-CAM planning on B_HEAD_TURNMILL must automatically generate MILLTURN_BAXIS_FEATURE ops
    proj = build_auto_project(analysis, part_file=str(step_path), machine_key=machine_key, postprocessor=dialect)
    all_ops = [op for s in proj.setups for op in s.operations]
    baxis_ops = [op for op in all_ops if op.kind == OperationKind.MILLTURN_BAXIS_FEATURE]
    baxis_types = {op.params.get("feature_type") for op in baxis_ops}
    assert "flat" in baxis_types, f"Auto-planner missed B-axis flat on {machine_key}"
    assert "drill" in baxis_types, f"Auto-planner missed B-axis drill on {machine_key}"

    # Verify G-code contains tilted plane + G83/CYCLE83 canned drilling cycle inside tilted plane
    mach = get_machine_profile(machine_key)
    baxis_setup = next(s for s in proj.setups if any(o.kind == OperationKind.MILLTURN_BAXIS_FEATURE for o in s.operations))
    stp = calculate_setup(baxis_setup, proj, machine_profile=mach)
    nc = get_postprocessor(dialect).post_process(stp, mach, wcs_code=baxis_setup.wcs.code)
    assert expected_plane in nc, f"Missing tilted plane token '{expected_plane}' in {dialect} NC"
    assert expected_drill in nc, f"Missing tilted drill cycle '{expected_drill}' in {dialect} NC"
    rep = verify_gcode(nc, dialect=dialect, machine=mach)
    assert rep.valid, f"Invalid {dialect} auto-planned B-axis G-code: {rep.issues}"
    assert rep.tilted_plane_balanced

    # Automatic VoxelIpwStock switching when MILLTURN_BAXIS_FEATURE is present (no manual use_volumetric_ipw flag!)
    sim = simulate_setup(baxis_setup, stp, proj, mach, include_mesh=False)
    assert sim.is_5axis is True
    assert sim.removed_volume_mm3 > 0.0
    if HAS_RUST_VOXEL:
        assert sim.is_volumetric_ipw is True, "simulate_setup did not auto-switch to VoxelIpwStock for MILLTURN_BAXIS_FEATURE"


@pytest.mark.skipif(not HAS_OCP, reason="OpenCASCADE OCP not installed")
def test_non_bhead_turnmill_does_not_autoplan_baxis_features(tmp_path: Path) -> None:
    step_path = _make_baxis_test_step(tmp_path / "baxis_part_non_bhead.step")
    analysis = analyze_part(load_part(step_path))
    assert analysis.tilted_holes and analysis.tilted_planes

    proj = build_auto_project(analysis, machine_key="haas_sl30", postprocessor="haas")
    all_ops = [op for s in proj.setups for op in s.operations]
    assert not any(op.kind == OperationKind.MILLTURN_BAXIS_FEATURE for op in all_ops)


# ---------------------------------------------------------------------------
# 2. Advanced Industrial HSM Strategies (Plunge Rough, Trochoidal Slot, 3D Pencil)
# ---------------------------------------------------------------------------


def test_plunge_roughing_deep_pocket_ld_over_4_zero_collisions() -> None:
    mach = get_machine_profile("brother_speedio_s700")
    tools = default_mill_tool_library()
    long_em = ToolSpec(
        id="M_LONG_8",
        number=11,
        offset=11,
        name="Long Endmill D8 L55 (L/D=6.9)",
        category=ToolCategory.ENDMILL,
        diameter=8.0,
        flute_length=42.0,
        overall_length=55.0,
        flutes=4,
        live_tool=True,
    )
    tools.append(long_em)
    op = OperationSpec(
        id="op_plunge",
        name="01 Deep Pocket Adaptive Plunge Roughing",
        kind=OperationKind.MILL_PLUNGE_ROUGH,
        tool_id=long_em.id,
        params={
            "boundary": [(-24.0, -18.0), (24.0, -18.0), (24.0, 18.0), (-24.0, 18.0)],
            "z_top": 40.0,
            "z_bottom": 4.0,
            "z_safe": 52.0,
            "stepover": 4.5,
            "retract_shift_mm": 0.5,
        },
    )
    setup = SetupSpec(
        id="setup_plunge",
        name="Deep Pocket Plunge Rough",
        program_number=6101,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=40.0),
        stock=StockSpec(kind=StockKind.BOX, width=70.0, depth=60.0, height=40.0),
        operations=[op],
    )
    proj = ProjectSpec(name="PlungeTest", machine_key=mach.key, postprocessor="brother", tools=tools, setups=[setup])
    tp = generate_plunge_roughing_toolpath(op, setup, long_em)

    assert any("L/D" in w for w in tp.warnings)
    plunge_moves = [b for b in tp.blocks if b.motion == MotionType.LINEAR and b.z is not None and abs(b.z - 4.0) < 0.01]
    assert len(plunge_moves) >= 12

    stp = calculate_setup(setup, proj, machine_profile=mach)
    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False)
    assert sim.collision_free, f"Plunge roughing collisions: {sim.collisions}"
    assert sim.removed_volume_mm3 > 20000.0

    nc = get_postprocessor("brother").post_process(stp, mach)
    rep = verify_gcode(nc, dialect="brother", machine=mach)
    assert rep.valid, f"Invalid Brother plunge rough G-code: {rep.issues}"


def test_trochoidal_slot_milling_arcs_constant_engagement_and_narrow_edge_case() -> None:
    mach = get_machine_profile("haas_vf2_mill")
    tools = default_mill_tool_library()
    em10 = ToolSpec(
        id="M_TROCH_10",
        number=12,
        offset=12,
        name="Carbide Endmill D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,
        flute_length=25.0,
        overall_length=60.0,
        flutes=5,
        live_tool=True,
    )
    tools.append(em10)

    op = OperationSpec(
        id="op_troch",
        name="01 Trochoidal L-Slot Milling",
        kind=OperationKind.MILL_TROCHOIDAL_SLOT,
        tool_id=em10.id,
        params={
            "path": [(-25.0, -5.0), (15.0, -5.0), (15.0, 15.0)],
            "slot_width": 16.0,
            "radial_engagement_mm": 1.5,
            "z_top": 20.0,
            "z_bottom": 10.0,
            "z_step": 10.0,
            "z_safe": 32.0,
        },
    )
    setup = SetupSpec(
        id="setup_troch",
        name="Trochoidal Slot",
        program_number=6102,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=20.0),
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=60.0, height=20.0),
        operations=[op],
    )
    proj = ProjectSpec(name="TrochTest", machine_key=mach.key, postprocessor="fanuc", tools=tools, setups=[setup])
    stp = calculate_setup(setup, proj, machine_profile=mach)
    tp = stp.operations[0]

    arc_blocks = [b for b in tp.blocks if b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW}]
    assert len(arc_blocks) >= 20, f"Expected native G02/G03 trochoidal arcs, got {len(arc_blocks)}"
    assert any(b.motion == MotionType.SMOOTHING_ON for b in tp.blocks)
    assert any(b.motion == MotionType.SMOOTHING_OFF for b in tp.blocks)

    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False)
    assert sim.collision_free, f"Trochoidal slot collisions: {sim.collisions}"
    assert sim.removed_volume_mm3 > 2500.0

    nc = get_postprocessor("fanuc").post_process(stp, mach, config=PostProcessorConfig(arc_format="IJ"))
    rep = verify_gcode(nc, dialect="fanuc", machine=mach)
    assert rep.valid, f"Invalid Fanuc trochoidal G-code: {rep.issues}"
    assert rep.arcs_count >= 20
    assert rep.hsm_balanced

    # Edge case: slot_width <= tool.diameter warns cleanly without crashing
    op_narrow = op.model_copy(deep=True)
    op_narrow.params["slot_width"] = em10.diameter
    tp_narrow = generate_trochoidal_slot_toolpath(op_narrow, setup, em10)
    assert tp_narrow.warnings and len(tp_narrow.blocks) > 5


def test_3d_pencil_corner_rest_finishing_dexel_and_voxel_gouge_free() -> None:
    mach = get_machine_profile("haas_vf2_mill")
    tools = default_mill_tool_library()
    ball = next(t for t in tools if t.category == ToolCategory.BALLMILL)

    # Concave U-channel mesh with 90-degree floor-wall valleys
    setup = SetupSpec(
        id="setup_pencil",
        name="3D Pencil Corner Finishing",
        program_number=6103,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=24.0),
        stock=StockSpec(kind=StockKind.BOX, width=70.0, depth=60.0, height=24.0),
        operations=[
            OperationSpec(
                id="op_pencil",
                name="01 3D Pencil Corner Rest Finish",
                kind=OperationKind.MILL_3D_PENCIL,
                tool_id=ball.id,
                params={
                    "prev_tool_diameter": 16.0,
                    "concave_angle_min_deg": 15.0,
                    "sampling": 1.5,
                    "z_safe": 36.0,
                },
            )
        ],
    )
    proj = ProjectSpec(name="PencilTest", machine_key=mach.key, postprocessor="haas", tools=tools, setups=[setup])
    stp = calculate_setup(setup, proj, machine_profile=mach)
    tp = stp.operations[0]
    cut_pts = [b for b in tp.blocks if b.motion == MotionType.LINEAR and b.x is not None and b.y is not None]
    assert len(cut_pts) >= 10, f"Expected concave valley pencil passes, got {len(cut_pts)}"
    assert all((b.z is None or b.z >= 15.9) for b in cut_pts), "Pencil toolpath gouged below pocket floor Z=16!"

    # Verify 0 collisions in MillDexelStock
    sim_dexel = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=False)
    assert sim_dexel.collision_free, f"3D Pencil MillDexelStock collisions: {sim_dexel.collisions}"
    assert sim_dexel.removed_volume_mm3 > 0.0

    # Verify 0 collisions in VoxelIpwStock
    if HAS_RUST_VOXEL:
        sim_vox = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=True)
        assert sim_vox.is_volumetric_ipw is True
        assert sim_vox.collision_free, f"3D Pencil VoxelIpwStock collisions: {sim_vox.collisions}"
        assert sim_vox.removed_volume_mm3 > 0.0

    # Edge case: purely convex box has 0 concave valleys -> graceful warning, no crash
    convex_box = trimesh.creation.box(extents=(30.0, 30.0, 15.0))
    assert detect_concave_pencil_chains(convex_box, prev_tool_radius=6.0) == []
    tp_empty = generate_3d_pencil_toolpath(setup.operations[0], setup, ball, mesh=convex_box)
    assert tp_empty.warnings


# ---------------------------------------------------------------------------
# 3. Multi-Setup Part Flip & Workholding Optimizer + Dual-Turret WASM Time Sync
# ---------------------------------------------------------------------------


def test_workholding_optimizer_datum_area_thread_exclusion_and_setup_sheet() -> None:
    # Part A: no threads, larger cylindrical datum at max_z (D50 x L30) vs small stub at min_z (D20 x L12)
    analysis_a = PartAnalysis(
        part_name="asym_shaft",
        is_rotational=True,
        total_length=60.0,
        max_outer_diameter=50.0,
        min_z=0.0,
        max_z=60.0,
        volume_mm3=70000.0,
        estimated_mass_kg_steel=0.55,
        recommended_stock_diameter=55.0,
        recommended_stock_length=82.0,
        cylinders=[
            DetectedCylinder(diameter=20.0, z_start=0.0, z_end=18.0),
            DetectedCylinder(diameter=36.0, z_start=18.0, z_end=30.0),
            DetectedCylinder(diameter=50.0, z_start=30.0, z_end=60.0),
        ],
        outer_profile=[
            ProfilePoint(z=0.0, radius=10.0),
            ProfilePoint(z=18.0, radius=10.0),
            ProfilePoint(z=18.0, radius=18.0),
            ProfilePoint(z=30.0, radius=18.0),
            ProfilePoint(z=30.0, radius=25.0),
            ProfilePoint(z=60.0, radius=25.0),
        ],
    )
    proj_a = build_auto_project(analysis_a, machine_key="haas_sl30")
    wh_a = proj_a.metadata.get("workholding_plan")
    assert wh_a is not None
    assert wh_a["strategy"] == "2-setup part flip"
    # Setup 1 must clamp the larger max_z datum (D50), placing Setup 1 origin at min_z!
    assert wh_a["setups"]["setup_1"]["clamp_side"] == "max_z"
    assert wh_a["datum_area_max_z_mm2"] > wh_a["datum_area_min_z_mm2"]
    assert proj_a.setups[0].wcs.chuck_z_limit == wh_a["setups"]["setup_1"]["chuck_z_limit_mm"]

    # Part B: large diameter on min_z IS THREADED (M30x2), smaller smooth cylinder on max_z -> must EXCLUDE thread clamping!
    analysis_b = PartAnalysis(
        part_name="threaded_end_shaft",
        is_rotational=True,
        total_length=60.0,
        max_outer_diameter=30.0,
        min_z=0.0,
        max_z=60.0,
        volume_mm3=35000.0,
        estimated_mass_kg_steel=0.27,
        recommended_stock_diameter=35.0,
        recommended_stock_length=82.0,
        cylinders=[
            DetectedCylinder(diameter=30.0, z_start=0.0, z_end=25.0),
            DetectedCylinder(diameter=24.0, z_start=25.0, z_end=60.0),
        ],
        threads=[
            DetectedThread(nominal_diameter=30.0, pitch=2.0, z_start=0.0, z_end=22.0, length=22.0, designation="M30x2")
        ],
        outer_profile=[
            ProfilePoint(z=0.0, radius=15.0),
            ProfilePoint(z=25.0, radius=15.0),
            ProfilePoint(z=25.0, radius=12.0),
            ProfilePoint(z=60.0, radius=12.0),
        ],
    )
    proj_b = build_auto_project(analysis_b, machine_key="haas_sl30")
    wh_b = proj_b.metadata["workholding_plan"]
    assert wh_b["thread_clamping_excluded"] is True
    assert wh_b["setups"]["setup_1"]["clamp_side"] == "max_z"  # opposite to thread at min_z!
    assert "M30x2" in wh_b["excluded_thread_zones"][0]

    # Setup Sheet JSON & HTML (EN + RU) must expose workholding_plan
    mach = get_machine_profile("haas_sl30")
    tps = {s.id: calculate_setup(s, proj_b, machine_profile=mach) for s in proj_b.setups}
    ss_data = build_setup_sheet_data(proj_b, tps, machine=mach, lang="en")
    assert ss_data.workholding_plan is not None
    html_en = generate_setup_sheet_html(proj_b, tps, machine=mach, lang="en")
    html_ru = generate_setup_sheet_html(proj_b, tps, machine=mach, lang="ru")
    assert "Workholding &amp; Part-Flip Plan" in html_en
    assert "M30x2" in html_en
    assert "Схема базирования, зажима и переустанова" in html_ru


def test_dual_turret_frame_timestamps_and_wasm_time_sync_wiring() -> None:
    mach = get_machine_profile("dual_turret_subspindle")
    tools = default_turnmill_tool_library()
    setup = SetupSpec(
        id="setup_mc_sync",
        name="Dual-Turret Time Sync",
        program_number=6201,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=60.0, chuck_z_limit=-52.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=44.0, length=80.0),
        operations=[
            OperationSpec(
                id="mc_op01_pinch",
                name="01 Balanced 2-Turret Pinch Roughing",
                kind=OperationKind.MULTICHANNEL_PINCH_TURN,
                tool_id="T03_OD_ROUGH",
                params={"stock_radius": 22.0, "target_radius": 16.0, "z_start": 1.0, "z_end": -30.0, "depth_of_cut": 1.5},
            ),
            OperationSpec(
                id="mc_op02_sub",
                name="02 Sub-Spindle Handoff",
                kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
                tool_id="T03_OD_ROUGH",
                channel=2,
                params={"sync_rpm": 800, "w_approach": 120.0, "w_grip": 20.0, "w_home": 220.0},
            ),
        ],
    )
    proj = ProjectSpec(name="DualSync", machine_key=mach.key, postprocessor="sinumerik", tools=tools, setups=[setup])
    stp = calculate_setup(setup, proj, machine_profile=mach)
    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False)

    assert sim.multichannel_gantt is not None
    assert sim.multichannel_gantt["is_multichannel"] is True
    assert len(sim.multichannel_gantt["sync_barriers"]) >= 2

    # Every SimulationFrame must carry real channel + Gantt-bound t_start_sec / t_sec (honoring WAITM barriers)
    assert sim.frames
    assert all(f.t_sec is not None and f.t_start_sec is not None for f in sim.frames)
    assert {f.channel for f in sim.frames} == {1, 2}
    total_t = float(sim.multichannel_gantt["parallel_cycle_time_sec"])
    assert max(float(f.t_sec or 0.0) for f in sim.frames) <= total_t + 0.05

    # Verify non-linear event-accurate timing vs naive frame-index ratio
    n_f = len(sim.frames)
    max_dev = max(abs(float(sim.frames[i].t_sec or 0.0) - (i / max(n_f - 1, 1)) * total_t) for i in range(n_f))
    assert max_dev > 0.5, "Frame timestamps look linearly interpolated instead of reflecting real cut/WAITM durations"

    # Verify frontend WASM + viewport3d use real stepToTime & buildDualTurretFrameTimings
    root = Path(__file__).resolve().parents[1]
    vp_js = (root / "frontend" / "js" / "viewport3d.js").read_text(encoding="utf-8")
    wasm_js = (root / "frontend" / "wasm_sim.js").read_text(encoding="utf-8")
    assert "export function buildDualTurretFrameTimings" in vp_js
    assert "state.wasmSim.stepToTime(" in vp_js
    assert "(clamped / (frames.length - 1)) * totalT" not in vp_js
    assert "stepToTime(frames, tSec" in wasm_js


# ---------------------------------------------------------------------------
# 4. Brother Speedio & Syntec Clean-Room Postprocessors, Verifier & Studio UI
# ---------------------------------------------------------------------------


def test_brother_speedio_postprocessor_profile_and_verifier() -> None:
    mach = get_machine_profile("brother_speedio_s700")
    assert mach.default_postprocessor == "brother"
    assert mach.turret_positions == 21

    tools = default_mill_tool_library()
    em = next(t for t in tools if t.category == ToolCategory.ENDMILL)
    dr = next(t for t in tools if t.category == ToolCategory.DRILL)

    op_troch = OperationSpec(
        id="br_op01_troch",
        name="01 HSM Trochoidal Slot",
        kind=OperationKind.MILL_TROCHOIDAL_SLOT,
        tool_id=em.id,
        params={"path": [(-15.0, 0.0), (15.0, 0.0)], "slot_width": em.diameter + 4.0, "z_top": 10.0, "z_bottom": 4.0, "z_safe": 22.0},
    )
    setup = SetupSpec(
        id="setup_brother",
        name="Brother Speedio S700 Demo",
        program_number=7001,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=20.0),
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=60.0, height=20.0),
        operations=[op_troch],
    )
    proj = ProjectSpec(name="BrotherTest", machine_key=mach.key, postprocessor="brother", tools=tools, setups=[setup])
    stp = calculate_setup(setup, proj, machine_profile=mach)

    # Append drilling G83 + right-hand G77 + left-hand G78 high-speed synchronous tapping op
    tap_op = OperationToolpath(
        operation_id="br_op02_drill_tap",
        operation_name="02 Drill & Sync Tap M8",
        operation_kind="mill_drill_tap",
        tool_id=dr.id,
        tool_number=5,
        tool_offset=5,
        tool_comment="Tap M8x1.25",
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.COMMENT, comment="02 High-Speed Sync Tapping"),
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=5, tool_offset=5, live_tool=True, comment="Tap M8"),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1500.0, spindle_dir="CW", live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=10.0, y=10.0, z=22.0, live_tool=True),
            ToolpathBlock(
                motion=MotionType.TAP_CYCLE,
                x=10.0,
                y=10.0,
                live_tool=True,
                tap_cycle=CycleTapData(z_bottom=-14.0, r_plane=3.0, pitch=1.25, rpm=1500, right_hand=True),
            ),
            ToolpathBlock(
                motion=MotionType.TAP_CYCLE,
                x=-10.0,
                y=10.0,
                live_tool=True,
                tap_cycle=CycleTapData(z_bottom=-12.0, r_plane=3.0, pitch=1.25, rpm=1200, right_hand=False),
            ),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0, live_tool=True),
        ],
    )
    stp.operations.append(tap_op)

    post = get_postprocessor("brother")
    cfg = get_post_config_preset("brother_speedio_c00")
    nc = post.post_process(stp, mach, wcs_code="G54", config=cfg)

    assert "G100 T" in nc and "M06" in nc
    assert "G77 " in nc and "I1.25" in nc
    assert "G78 " in nc
    assert "G80" in nc
    assert "G05.1 Q1" in nc and "G05.1 Q0" in nc
    assert "G53 G00 Z0." in nc
    rep = verify_gcode(nc, dialect="brother", machine=mach)
    assert rep.valid, f"Brother Speedio G-code invalid: {rep.issues}"
    assert {"G100", "G77", "G78", "G05.1"}.issubset(set(rep.cycles_detected))
    assert rep.hsm_balanced and rep.has_safe_retract and rep.has_program_end

    # Verifier catches Brother G77 without G80 and G77 missing pitch I
    bad_no_g80 = "%\nO7002\nG17 G21 G90\nG100 T05 M06\nG77 Z-12. R3. I1.25 S1500\nG53 G00 Z0.\nM30\n%\n"
    rep_bad1 = verify_gcode(bad_no_g80, dialect="brother", machine=mach)
    assert not rep_bad1.valid and any(i.code == "DRILL_CYCLE_NO_G80" for i in rep_bad1.issues)

    bad_no_pitch = "%\nO7003\nG17 G21 G90\nG100 T05 M06\nG77 Z-12. R3. S1500\nG80\nG53 G00 Z0.\nM30\n%\n"
    rep_bad2 = verify_gcode(bad_no_pitch, dialect="brother", machine=mach)
    assert not rep_bad2.valid and any(i.code == "BROTHER_TAP_MISSING_PITCH" for i in rep_bad2.issues)


@pytest.mark.parametrize("retract_mode", ["G53", "G28"])
def test_syntec_turnmill_postprocessor_profile_and_verifier(retract_mode: str) -> None:
    mach = get_machine_profile("syntec_22ta_turnmill")
    assert mach.default_postprocessor == "syntec"

    # Build a rich turn-mill project with G71, G76, G83, G84, G12.1 polar hex & smoothing
    analysis = PartAnalysis(
        part_name="syntec_fitting",
        is_rotational=True,
        total_length=55.0,
        max_outer_diameter=36.0,
        min_z=0.0,
        max_z=55.0,
        volume_mm3=38000.0,
        estimated_mass_kg_steel=0.30,
        recommended_stock_diameter=40.0,
        recommended_stock_length=77.0,
        cylinders=[
            DetectedCylinder(diameter=24.0, z_start=35.0, z_end=55.0),
            DetectedCylinder(diameter=36.0, z_start=0.0, z_end=35.0),
        ],
        threads=[
            DetectedThread(nominal_diameter=24.0, pitch=2.0, z_start=35.0, z_end=55.0, length=20.0, designation="M24x2")
        ],
        outer_profile=[
            ProfilePoint(z=0.0, radius=18.0),
            ProfilePoint(z=35.0, radius=18.0),
            ProfilePoint(z=35.0, radius=12.0),
            ProfilePoint(z=55.0, radius=12.0),
        ],
    )
    proj = build_auto_project(
        analysis,
        machine_key="syntec_22ta_turnmill",
        postprocessor="syntec",
        use_g71=True,
        use_g76=True,
    )
    setup1 = proj.setups[0]
    setup1.operations.append(
        OperationSpec(
            id="syn_op_drill",
            name="05 Axial Peck Drill D5",
            kind=OperationKind.LATHE_DRILL,
            tool_id="T01_DRILL_5",
            params={"z_bottom": -24.0, "r_plane": 3.0, "peck_q": 5.0, "peck": True},
        )
    )
    setup1.operations.append(
        OperationSpec(
            id="syn_op_tap",
            name="06 Rigid Tap M6x1",
            kind=OperationKind.LATHE_TAP,
            tool_id="T01_DRILL_5",
            params={"z_bottom": -14.0, "r_plane": 3.0, "pitch": 1.0, "rpm": 600},
        )
    )
    setup1.operations.append(
        OperationSpec(
            id="syn_op_hex",
            name="07 C-Axis Polar Hex S30",
            kind=OperationKind.MILLTURN_HEX_C_AXIS,
            tool_id="T05_ENDMILL_10",
            params={"sides": 6, "across_flats": 30.0, "stock_diameter": 40.0, "z_top": -25.0, "z_bottom": -32.0, "use_polar": True},
        )
    )

    stp = calculate_setup(setup1, proj, machine_profile=mach)
    # Inject HSM smoothing around polar hex to verify G05.1 Q1/Q0 balance
    stp.operations[-1].blocks.insert(2, ToolpathBlock(motion=MotionType.SMOOTHING_ON, smoothing_mode="finish"))
    stp.operations[-1].blocks.append(ToolpathBlock(motion=MotionType.SMOOTHING_OFF))

    cfg = get_post_config_preset("syntec_22ta")
    cfg.retract_mode = retract_mode
    nc = get_postprocessor("syntec").post_process(stp, mach, wcs_code="G54", config=cfg)

    assert "G71 " in nc and "G76 " in nc
    assert "G83 " in nc and "G84 " in nc and "G80" in nc
    assert "G12.1" in nc and "G13.1" in nc
    assert "G05.1 Q1" in nc and "G05.1 Q0" in nc
    if retract_mode == "G53":
        assert "G53 G00 X0." in nc and "G53 G00 Z0." in nc
    else:
        assert "G28 U0." in nc and "G28 W0." in nc

    rep = verify_gcode(nc, dialect="syntec", machine=mach)
    assert rep.valid, f"Syntec G-code invalid ({retract_mode}): {rep.issues}"
    assert {"G71", "G76", "G83", "G84", "G12.1", "G05.1"}.issubset(set(rep.cycles_detected))
    assert rep.polar_balanced and rep.hsm_balanced and rep.has_safe_retract

    # Verifier catches dogleg G53 X0. Z0. on Syntec turn-mill
    dogleg_nc = "%\nO8002\nG18 G21 G99\nG53 G00 X0. Z0.\nM30\n%\n"
    rep_bad = verify_gcode(dogleg_nc, dialect="syntec", machine=mach)
    assert not rep_bad.valid and any(i.code == "G53_DOGLEG_RETRACT" for i in rep_bad.issues)


def test_studio_ui_and_registries_expose_brother_and_syntec() -> None:
    post_keys = {p["key"] for p in list_postprocessors()}
    assert {"brother", "syntec"}.issubset(post_keys)
    assert len(post_keys) >= 8

    mach_keys = {m.key for m in list_machine_profiles()}
    assert {"brother_speedio_s700", "syntec_22ta_turnmill"}.issubset(mach_keys)

    root = Path(__file__).resolve().parents[1]
    index_html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    main_js = (root / "frontend" / "js" / "main.js").read_text(encoding="utf-8")
    state_js = (root / "frontend" / "js" / "state.js").read_text(encoding="utf-8")

    assert 'value="brother"' in index_html
    assert 'value="syntec"' in index_html
    assert 'value="brother_speedio_s700"' in index_html
    assert 'value="syntec_22ta_turnmill"' in index_html
    assert 'postSel.value = "brother"' in main_js
    assert 'postSel.value = "syntec"' in main_js
    assert "mill_plunge_rough" in state_js
    assert "mill_trochoidal_slot" in state_js
    assert "mill_3d_pencil" in state_js
