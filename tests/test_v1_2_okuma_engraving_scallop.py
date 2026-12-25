"""Comprehensive tests for Milestone v1.2:
1. Clean-room Okuma OSP-P300 postprocessor (.min), machine profiles, presets & verifier rules.
2. Curved cylindrical & conical 3D engraving (AFR, analytical projection, 4-axis C-wrap & 5-axis RTCP).
3. Geodesic / Constant-Scallop 3D surface finishing (OpenCAMLib + Trimesh + Dexel/Voxel 0-collision).
4. Studio UI postprocessor config sync fix when switching from declarative YAML back to built-ins.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import (
    build_auto_project,
    calculate_operation,
    calculate_project,
    calculate_setup,
    compute_constant_scallop_stepover,
    project_polylines_to_curved_surface,
)
from opencam.geometry import FittingParams, analyze_part, generate_fitting_step, load_part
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
from opencam.models.tools import (
    ToolCategory,
    ToolSpec,
    default_mill_tool_library,
    default_turnmill_tool_library,
)
from opencam.postprocessors import (
    POST_CONFIG_PRESETS,
    DeclarativePostProcessor,
    PostProcessorConfig,
    get_post_config_preset,
    get_postprocessor,
    list_postprocessors,
    parse_post_definition_text,
    verify_gcode,
)
from opencam.simulation import bind_frames_to_gcode_lines, simulate_setup

_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Okuma OSP-P300 Postprocessor, Profiles, Presets & Verifier
# ---------------------------------------------------------------------------


def test_okuma_registry_profiles_and_presets() -> None:
    posts = {p["key"]: p for p in list_postprocessors()}
    assert "okuma" in posts
    assert posts["okuma"]["extension"] == ".min"

    multus = get_machine_profile("okuma_multus_u3000")
    assert multus.default_postprocessor == "okuma"
    assert multus.diameter_programming is True
    assert multus.supports_c_axis is True
    assert multus.supports_polar_interpolation is True

    mu5 = get_machine_profile("okuma_mu5000v_5axis")
    assert mu5.default_postprocessor == "okuma"
    assert mu5.diameter_programming is False
    assert mu5.supports_5axis_rtcp is True

    for preset_name in ("okuma_osp_p300l", "okuma_osp_p300m_5axis"):
        assert preset_name in POST_CONFIG_PRESETS
        cfg = get_post_config_preset(preset_name)
        assert isinstance(cfg, PostProcessorConfig)


def test_okuma_millturn_fitting_full_pipeline(tmp_path: Path) -> None:
    step_path = tmp_path / "fitting_okuma.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)

    mach = get_machine_profile("okuma_multus_u3000")
    proj = build_auto_project(
        analysis,
        part_file=str(step_path),
        machine_key="okuma_multus_u3000",
        postprocessor="okuma",
        use_g71=True,
        use_g76=True,
        use_tnrc=True,
    )
    tps = calculate_project(proj, mesh=loaded.mesh, machine_profile=mach)
    post = get_postprocessor("okuma")

    all_code = []
    for setup in proj.setups:
        gcode = post.post_process(
            tps[setup.id],
            mach,
            wcs_code=setup.wcs.code,
            config=get_post_config_preset("okuma_osp_p300l"),
        )
        all_code.append(gcode)
        rep = verify_gcode(gcode, dialect="okuma", machine=mach)
        assert rep.valid, f"Okuma {setup.id} issues: {rep.issues}"
        assert rep.has_safe_retract
        assert rep.has_program_end
        assert rep.polar_balanced
        assert rep.tnrc_balanced
        assert rep.coolant_balanced
        assert "G53 G00 X0." in gcode
        assert "G53 G00 Z0." in gcode
        assert gcode.strip().endswith("M02")

        sim = simulate_setup(setup, tps[setup.id], proj, mach, include_mesh=False)
        assert sim.collision_free, f"Okuma {setup.id} collisions: {sim.collisions}"
        bound = bind_frames_to_gcode_lines(sim.frames, gcode, dialect="okuma")
        assert any(ln is not None for ln in bound)

    combined = "\n".join(all_code)
    assert "G85 N100 D" in combined  # Okuma LAP roughing
    assert "N100 G81" in combined
    assert "G71 X" in combined and "M32 M73" in combined  # Okuma threading cycle
    assert "G137" in combined and "G136" in combined  # Okuma polar C-axis
    assert "M110" in combined and "M109" in combined  # C-axis engage/disengage
    assert "SB=" in combined and "M13" in combined  # Live tool speed & spindle CW
    assert "G95" in combined and "G94" in combined  # Feed/rev and feed/min


@pytest.mark.parametrize("arc_format", ("R", "IJ"))
def test_okuma_5axis_milling_rtcp_tilted_and_super_nurbs(arc_format: str) -> None:
    mach = get_machine_profile("okuma_mu5000v_5axis")
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")
    em = next(t for t in tools if t.id == "M02_ENDMILL_12")
    dr = next(t for t in tools if t.id == "M04_DRILL_8")

    setup = SetupSpec(
        id="setup_okuma_5x",
        name="Okuma MU-5000V 5-Axis Test",
        program_number=3001,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=30.0),
        operations=[
            OperationSpec(
                id="op_hsm",
                name="01 HSM Pocket",
                kind=OperationKind.MILL_HSM_ADAPTIVE,
                tool_id=em.id,
                params={
                    "boundary": [(-25, -18), (25, -18), (25, 18), (-25, 18)],
                    "z_top": 30.0,
                    "z_bottom": 26.0,
                    "z_step": 4.0,
                    "z_safe": 45.0,
                    "fit_arcs": True,
                },
            ),
            OperationSpec(
                id="op_3p2",
                name="02 3+2 Tilted Face",
                kind=OperationKind.MILL_3PLUS2_INDEXED,
                tool_id=em.id,
                params={"plane_normal": [0.0, 0.5, 0.866], "z_top": 0.0, "z_bottom": -2.0, "z_step": 2.0},
            ),
            OperationSpec(
                id="op_5x",
                name="03 5-Axis RTCP Surface",
                kind=OperationKind.MILL_5AXIS_SURFACE,
                tool_id=bm.id,
                params={"u_steps": 8, "v_steps": 4, "dome_radius": 20.0, "dome_height": 8.0, "z_base": 15.0},
            ),
            OperationSpec(
                id="op_dr",
                name="04 Peck Drill",
                kind=OperationKind.LATHE_DRILL,
                tool_id=dr.id,
                params={"diameter": 8.0, "z_start": 32.0, "z_bottom": 10.0},
            ),
        ],
    )
    proj = ProjectSpec(
        name="Okuma5X",
        machine_key="okuma_mu5000v_5axis",
        postprocessor="okuma",
        tools=tools,
        setups=[setup],
    )
    stp = calculate_setup(setup, proj, machine_profile=mach)
    cfg = PostProcessorConfig(
        arc_format=arc_format,
        retract_mode="G53",
        use_line_numbers=True,
        hsm_smoothing_enabled=True,
    )
    gcode = get_postprocessor("okuma").post_process(stp, mach, wcs_code="G54", config=cfg)
    rep = verify_gcode(gcode, dialect="okuma", machine=mach)

    assert rep.valid, f"Okuma 5-axis issues: {rep.issues}"
    assert rep.rtcp_balanced
    assert rep.tilted_plane_balanced
    assert rep.hsm_balanced
    assert rep.arcs_count > 0
    assert "G15 H01" in gcode
    assert "G56 H" in gcode
    assert "G169 H" in gcode and "G49" in gcode
    assert "G68.2 " in gcode and "G53.1" in gcode and "G69" in gcode
    assert "G131 " in gcode and "G130" in gcode
    assert "G83 " in gcode and "G80" in gcode
    assert "G169" in rep.cycles_detected
    assert "G131" in rep.cycles_detected


def test_okuma_verifier_catches_unbalanced_and_dogleg_hazards() -> None:
    mach_lathe = get_machine_profile("okuma_multus_u3000")

    bad_polar = "O1001\nG18 G21\nG137\nG01 X20. C5. F100.\nG53 G00 X0.\nG53 G00 Z0.\nM02\n"
    rep_p = verify_gcode(bad_polar, dialect="okuma", machine=mach_lathe)
    assert not rep_p.valid and not rep_p.polar_balanced
    assert any(i.code == "POLAR_UNBALANCED" for i in rep_p.issues)

    bad_rtcp = "O1002\nG17 G21\nG169 H01\nG01 X10. Y10. Z10. F500.\nG53 G00 Z0.\nM02\n"
    rep_r = verify_gcode(bad_rtcp, dialect="okuma", machine=get_machine_profile("okuma_mu5000v_5axis"))
    assert not rep_r.valid and not rep_r.rtcp_balanced
    assert any(i.code == "RTCP_UNBALANCED" for i in rep_r.issues)

    bad_hsm = "O1003\nG17 G21\nG131 E0.01\nG01 X10. F500.\nG53 G00 Z0.\nM02\n"
    rep_h = verify_gcode(bad_hsm, dialect="okuma", machine=get_machine_profile("okuma_mu5000v_5axis"))
    assert not rep_h.valid and not rep_h.hsm_balanced
    assert any(i.code == "HSM_SMOOTHING_UNBALANCED" for i in rep_h.issues)

    bad_dogleg = "O1004\nG18 G21\nG53 G00 X0. Z0.\nM02\n"
    rep_d = verify_gcode(bad_dogleg, dialect="okuma", machine=mach_lathe)
    assert not rep_d.valid
    assert any(i.code == "G53_DOGLEG_RETRACT" for i in rep_d.issues)

    bad_drill = "O1005\nG18 G21\nG83 Z-20. R2. F0.1 Q3.\nG53 G00 X0.\nG53 G00 Z0.\nM02\n"
    rep_dr = verify_gcode(bad_drill, dialect="okuma", machine=mach_lathe)
    assert not rep_dr.valid
    assert any(i.code == "DRILL_CYCLE_NO_G80" for i in rep_dr.issues)


def test_okuma_declarative_yaml_post() -> None:
    yaml_text = """
key: okuma_multus_shop
name: Okuma MULTUS High-Pressure Coolant
base_dialect: okuma
base_preset: okuma_osp_p300l
code_replacements:
  M08: M51
comment_banner: SHOP OKUMA MULTUS U3000
"""
    defn = parse_post_definition_text(yaml_text, fmt="yaml")
    assert defn.file_extension == ".min"
    post = DeclarativePostProcessor(defn)
    mach = get_machine_profile("okuma_multus_u3000")
    stp = SetupToolpath(
        setup_id="s1",
        setup_name="Okuma Decl",
        program_number=3100,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="01 Drill",
                operation_kind="lathe_drill",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, feed_mode="G99"),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200),
                    ToolpathBlock(
                        motion=MotionType.DRILL_CYCLE,
                        drill_cycle=CycleDrillData(z_bottom=-15.0, r_plane=2.0, peck_q=4.0, feed=0.12),
                        coolant=CoolantMode.FLOOD,
                    ),
                    ToolpathBlock(
                        motion=MotionType.TAP_CYCLE,
                        tap_cycle=CycleTapData(z_bottom=-10.0, r_plane=2.0, pitch=1.25, rpm=400),
                    ),
                ],
            )
        ],
    )
    nc = post.post_process(stp, mach)
    assert "SHOP OKUMA MULTUS U3000" in nc
    assert "M51" in nc
    rep = verify_gcode(nc, dialect="okuma", machine=mach)
    assert rep.valid, f"Declarative Okuma issues: {rep.issues}"


# ---------------------------------------------------------------------------
# 2. Curved Cylindrical & Conical 3D Engraving (Projection, CAM, Sim & AFR)
# ---------------------------------------------------------------------------


def test_curved_projection_math_cylinder_and_cone() -> None:
    # Cylinder R=20, depth=0.3
    cyl_strokes = project_polylines_to_curved_surface(
        polylines=[[(-5.0, -2.0), (5.0, 2.0)]],
        surface_type="cylinder",
        radius_start=20.0,
        z_start=-30.0,
        z_end=-10.0,
        depth=0.3,
        max_chord_mm=0.5,
    )
    assert len(cyl_strokes) == 1
    assert len(cyl_strokes[0]) >= 20
    for pt in cyl_strokes[0]:
        assert math.hypot(pt["x_surf"], pt["y_surf"]) == pytest.approx(20.0, abs=1e-3)
        assert math.hypot(pt["x_cut"], pt["y_cut"]) == pytest.approx(19.7, abs=1e-3)
        assert pt["nz"] == pytest.approx(0.0, abs=1e-5)
        assert math.sqrt(pt["nx"] ** 2 + pt["ny"] ** 2 + pt["nz"] ** 2) == pytest.approx(1.0, abs=1e-5)

    # Cone R(z=-30)=24 -> R(z=-5)=14 (slope k = -10/25 = -0.4), depth=0.25
    cone_strokes = project_polylines_to_curved_surface(
        polylines=[[(-4.0, -3.0), (4.0, 3.0)]],
        surface_type="cone",
        radius_start=24.0,
        radius_end=14.0,
        z_start=-30.0,
        z_end=-5.0,
        depth=0.25,
        max_chord_mm=0.5,
    )
    assert len(cone_strokes) == 1
    slope = (14.0 - 24.0) / 25.0
    for pt in cone_strokes[0]:
        expected_r = 24.0 + slope * (pt["z_surf"] - (-30.0))
        assert math.hypot(pt["x_surf"], pt["y_surf"]) == pytest.approx(expected_r, abs=1e-3)
        # Normal must be unit-length and orthogonal to cone slant generator (slope*cos, slope*sin, 1)
        th = math.radians(pt["theta_deg"])
        gen = (slope * math.cos(th), slope * math.sin(th), 1.0)
        dot_ng = pt["nx"] * gen[0] + pt["ny"] * gen[1] + pt["nz"] * gen[2]
        assert dot_ng == pytest.approx(0.0, abs=1e-4)
        # Normal points outward and slightly upward (+Z) since cone narrows toward +Z
        assert pt["nz"] > 0.3
        # Cut displacement equals depth along inward normal
        dx = pt["x_surf"] - pt["x_cut"]
        dy = pt["y_surf"] - pt["y_cut"]
        dz = pt["z_surf"] - pt["z_cut"]
        assert math.sqrt(dx * dx + dy * dy + dz * dz) == pytest.approx(0.25, abs=1e-3)


@pytest.mark.parametrize("surface_type", ("cylinder", "cone"))
def test_curved_engraving_4axis_c_wrap_posts_and_zero_collision_sim(surface_type: str) -> None:
    mach = get_machine_profile("okuma_multus_u3000")
    tools = default_turnmill_tool_library()
    eng_tool = next(t for t in tools if t.category == ToolCategory.ENGRAVER)

    params = {
        "text": "OC12",
        "surface_type": surface_type,
        "radius_start": 18.0,
        "radius_end": 14.0 if surface_type == "cone" else 18.0,
        "z_start": -32.0,
        "z_end": -8.0,
        "char_height": 3.0,
        "depth": 0.25,
        "clearance": 4.0,
        "mode": "c_axis_wrap",
    }
    setup = SetupSpec(
        id=f"setup_wrap_{surface_type}",
        name=f"Curved Wrap {surface_type}",
        program_number=3201,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=45.0, chuck_z_limit=-42.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=36.0, length=55.0, face_allowance=1.0),
        operations=[
            OperationSpec(
                id="op_curved_eng",
                name=f"01 Curved {surface_type.title()} Engraving",
                kind=OperationKind.MILL_CURVED_ENGRAVE,
                tool_id=eng_tool.id,
                params=params,
            )
        ],
    )
    proj = ProjectSpec(
        name=f"CurvedEng_{surface_type}",
        machine_key="okuma_multus_u3000",
        postprocessor="okuma",
        tools=tools,
        setups=[setup],
    )
    stp = calculate_setup(setup, proj, machine_profile=mach)
    op_tp = stp.operations[0]
    assert op_tp.cutting_length_mm > 5.0

    # Verify C-axis motion and radial variation on cone
    c_vals = [b.c for b in op_tp.blocks if b.c is not None]
    cut_xs = [b.x for b in op_tp.blocks if b.motion == MotionType.LINEAR and b.x is not None and b.x < 20.0]
    assert len(c_vals) >= 20
    assert max(c_vals) - min(c_vals) > 10.0
    if surface_type == "cone":
        assert max(cut_xs) - min(cut_xs) > 0.3

    # Postprocess & verify across Okuma, Fanuc, HAAS, Sinumerik, Mazak
    for dialect in ("okuma", "haas", "fanuc", "sinumerik", "mazak"):
        nc = get_postprocessor(dialect).post_process(stp, mach, wcs_code="G54")
        rep = verify_gcode(nc, dialect=dialect, machine=mach)
        assert rep.valid, f"{dialect} curved wrap ({surface_type}) issues: {rep.issues}"

    # Zero-collision simulation in both LatheDexelStock and VoxelIpwStock
    sim_dexel = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=False)
    assert sim_dexel.collision_free, f"Dexel collisions ({surface_type}): {sim_dexel.collisions}"
    sim_voxel = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=True)
    assert sim_voxel.collision_free, f"Voxel collisions ({surface_type}): {sim_voxel.collisions}"


@pytest.mark.parametrize("surface_type", ("cylinder", "cone"))
def test_curved_engraving_5axis_normal_rtcp_and_zero_collision_sim(surface_type: str) -> None:
    mach = get_machine_profile("okuma_mu5000v_5axis")
    tools = default_mill_tool_library()
    eng = ToolSpec(
        id="M_ENG_V60",
        number=9,
        offset=9,
        name="V-Bit Engraver D4",
        category=ToolCategory.ENGRAVER,
        diameter=4.0,
        flute_length=16.0,
        overall_length=60.0,
        live_tool=True,
    )
    tools.append(eng)

    setup = SetupSpec(
        id=f"setup_5x_eng_{surface_type}",
        name=f"5-Axis Curved Engrave {surface_type}",
        program_number=3301,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
        stock=StockSpec(kind=StockKind.BOX, width=30.0, depth=30.0, height=30.0),
        operations=[
            OperationSpec(
                id="op_5x_eng",
                name=f"01 5-Axis {surface_type.title()} Engrave",
                kind=OperationKind.MILL_CURVED_ENGRAVE,
                tool_id=eng.id,
                params={
                    "text": "OK",
                    "surface_type": surface_type,
                    "radius_start": 16.0,
                    "radius_end": 12.0 if surface_type == "cone" else 16.0,
                    "z_start": 6.0,
                    "z_end": 26.0,
                    "char_height": 3.5,
                    "depth": 0.25,
                    "clearance": 6.0,
                    "mode": "5axis_normal",
                },
            )
        ],
    )
    proj = ProjectSpec(
        name=f"Curved5X_{surface_type}",
        machine_key="okuma_mu5000v_5axis",
        postprocessor="okuma",
        tools=tools,
        setups=[setup],
    )
    stp = calculate_setup(setup, proj, machine_profile=mach)
    op_tp = stp.operations[0]
    assert op_tp.is_5axis is True
    assert any(b.motion == MotionType.RTCP_ON for b in op_tp.blocks)
    assert any(b.motion == MotionType.RTCP_OFF for b in op_tp.blocks)

    axes = [b.tool_axis for b in op_tp.blocks if b.tool_axis is not None]
    assert len(axes) >= 15
    if surface_type == "cone":
        assert all(ax[2] > 0.1 for ax in axes)

    for dialect in ("okuma", "sinumerik", "heidenhain"):
        nc = get_postprocessor(dialect).post_process(stp, mach, wcs_code="G54")
        rep = verify_gcode(nc, dialect=dialect, machine=mach)
        assert rep.valid, f"{dialect} 5-axis curved engrave issues: {rep.issues}"
        assert rep.rtcp_balanced

    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=True)
    assert sim.collision_free, f"5-axis curved engrave ({surface_type}) collisions: {sim.collisions}"


def test_afr_detects_recessed_cylindrical_and_conical_engravings(tmp_path: Path) -> None:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    # 1. Cylinder R=20, L=40 with two recessed 0.3 mm cylindrical engraving pockets
    cyl_solid = BRepPrimAPI_MakeCylinder(20.0, 40.0).Shape()
    inner_cyl = BRepPrimAPI_MakeCylinder(19.7, 40.0).Shape()
    for z_lo in (12.0, 22.0):
        # Cut shallow pocket wedge on +X wall limited to radius >= 19.7
        wedge = BRepPrimAPI_MakeBox(gp_Pnt(19.0, -2.0, z_lo), gp_Pnt(22.0, 2.0, z_lo + 4.0)).Shape()
        recess = BRepAlgoAPI_Cut(wedge, inner_cyl).Shape()
        cyl_solid = BRepAlgoAPI_Cut(cyl_solid, recess).Shape()

    cyl_step = tmp_path / "cyl_engrave.step"
    w1 = STEPControl_Writer()
    w1.Transfer(cyl_solid, STEPControl_AsIs)
    assert w1.Write(str(cyl_step)) == IFSelect_RetDone
    an_cyl = analyze_part(load_part(cyl_step))

    cyl_engs = [e for e in an_cyl.engravings if e.surface_type == "cylinder"]
    assert len(cyl_engs) >= 1, f"Expected cylindrical engraving AFR, got: {an_cyl.engravings}"
    assert cyl_engs[0].depth == pytest.approx(0.3, abs=0.06)
    assert cyl_engs[0].radius_start == pytest.approx(20.0, abs=0.1)
    assert len(cyl_engs[0].polylines_3d) >= 2

    # 2. Frustum cone R(0)=24 -> R(30)=16 with recessed conical pocket (0.3 mm normal depth)
    ax_z = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    cone_solid = BRepPrimAPI_MakeCone(ax_z, 24.0, 16.0, 30.0).Shape()
    half_ang = math.atan2(24.0 - 16.0, 30.0)
    dr_normal = 0.3 / math.cos(half_ang)
    inner_cone = BRepPrimAPI_MakeCone(ax_z, 24.0 - dr_normal, 16.0 - dr_normal, 30.0).Shape()
    for z_lo in (8.0, 16.0):
        wedge = BRepPrimAPI_MakeBox(gp_Pnt(12.0, -2.0, z_lo), gp_Pnt(26.0, 2.0, z_lo + 4.0)).Shape()
        recess = BRepAlgoAPI_Cut(wedge, inner_cone).Shape()
        cone_solid = BRepAlgoAPI_Cut(cone_solid, recess).Shape()

    cone_step = tmp_path / "cone_engrave.step"
    w2 = STEPControl_Writer()
    w2.Transfer(cone_solid, STEPControl_AsIs)
    assert w2.Write(str(cone_step)) == IFSelect_RetDone
    an_cone = analyze_part(load_part(cone_step))

    cone_engs = [e for e in an_cone.engravings if e.surface_type == "cone"]
    assert len(cone_engs) >= 1, f"Expected conical engraving AFR, got: {an_cone.engravings}"
    assert cone_engs[0].depth == pytest.approx(0.3, abs=0.08)
    assert cone_engs[0].cone_half_angle_deg is not None and cone_engs[0].cone_half_angle_deg > 10.0
    assert len(cone_engs[0].polylines_3d) >= 2


# ---------------------------------------------------------------------------
# 3. Geodesic / Constant-Scallop 3D Surface Finishing
# ---------------------------------------------------------------------------


def _build_dome_mesh(width: float = 50.0, depth: float = 50.0, base_z: float = 8.0, dome_h: float = 12.0) -> trimesh.Trimesh:
    """Create a smooth 3D sculpted dome mesh resting on a flat base for constant-scallop verification."""
    nx, ny = 33, 33
    xs = np.linspace(-width / 2.0, width / 2.0, nx)
    ys = np.linspace(-depth / 2.0, depth / 2.0, ny)
    gx, gy = np.meshgrid(xs, ys)
    r = np.hypot(gx, gy) / (min(width, depth) * 0.48)
    gz = base_z + dome_h * np.where(r < 1.0, np.maximum(0.0, np.cos(np.minimum(r, 1.0) * (math.pi / 2.0))) ** 1.35, 0.0)
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    faces = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a = iy * nx + ix
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)


def test_constant_scallop_stepover_formula() -> None:
    s_flat = compute_constant_scallop_stepover(tool_radius_mm=5.0, scallop_height_mm=0.05, cos_slope=1.0)
    expected_flat = 2.0 * math.sqrt(2.0 * 5.0 * 0.05 - 0.05**2)
    assert s_flat == pytest.approx(expected_flat, abs=1e-3)

    s_steep = compute_constant_scallop_stepover(tool_radius_mm=5.0, scallop_height_mm=0.05, cos_slope=0.5)
    assert s_steep == pytest.approx(s_flat * 0.5, abs=1e-3)

    s_fine = compute_constant_scallop_stepover(tool_radius_mm=5.0, scallop_height_mm=0.0125, cos_slope=1.0)
    assert s_fine == pytest.approx(s_flat * 0.5, abs=0.02)


@pytest.mark.parametrize("pattern", ("geodesic_offset", "adaptive_raster"))
def test_3d_constant_scallop_finishing_gouge_free_and_zero_collisions(pattern: str) -> None:
    dome = _build_dome_mesh(width=44.0, depth=44.0, base_z=8.0, dome_h=12.0)
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")

    def _build_proj(machine_key: str, post_key: str, scallop_h: float):
        setup = SetupSpec(
            id="setup_scallop",
            name=f"Constant Scallop {pattern}",
            program_number=3401,
            wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=25.0),
            stock=StockSpec(kind=StockKind.BOX, width=56.0, depth=56.0, height=22.0),
            operations=[
                OperationSpec(
                    id="op_scallop",
                    name="01 3D Constant-Scallop Finish",
                    kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
                    tool_id=bm.id,
                    params={
                        "scallop_height_mm": scallop_h,
                        "pattern": pattern,
                        "sampling": 1.6,
                        "z_safe": 36.0,
                    },
                )
            ],
        )
        proj = ProjectSpec(
            name="ScallopDome",
            machine_key=machine_key,
            postprocessor=post_key,
            tools=tools,
            setups=[setup],
        )
        return proj, setup

    proj_coarse, setup_coarse = _build_proj("haas_vf2_mill", "okuma", scallop_h=0.25)
    proj_fine, setup_fine = _build_proj("haas_vf2_mill", "okuma", scallop_h=0.06)

    tp_coarse = calculate_operation(setup_coarse.operations[0], setup_coarse, proj_coarse, mesh=dome)
    tp_fine = calculate_operation(setup_fine.operations[0], setup_fine, proj_fine, mesh=dome)

    # Finer scallop height must produce denser passes and longer total cutting path
    assert tp_fine.cutting_length_mm > tp_coarse.cutting_length_mm * 1.45
    assert any("Constant-Scallop" in (b.comment or "") for b in tp_fine.blocks)

    # Verify gouge-free Z above base surface (base_z = 8.0, ball cutter CL z >= 8.0 - 0.05)
    cut_zs = [b.z for b in tp_fine.blocks if b.motion == MotionType.LINEAR and b.z is not None]
    assert min(cut_zs) >= 7.95
    assert max(cut_zs) >= 19.5  # Reaches near dome apex Z=20.0

    # Verify 0 collisions in MillDexelStock (3-axis) AND VoxelIpwStock (5-axis)
    mach_3x = get_machine_profile("haas_vf2_mill")
    stp_3x = calculate_setup(setup_coarse, proj_coarse, mesh=dome, machine_profile=mach_3x)
    sim_dexel = simulate_setup(setup_coarse, stp_3x, proj_coarse, mach_3x, include_mesh=False, use_volumetric_ipw=False)
    assert sim_dexel.collision_free, f"MillDexelStock collisions ({pattern}): {sim_dexel.collisions}"
    assert sim_dexel.removed_volume_mm3 > 100.0

    proj_5x, setup_5x = _build_proj("okuma_mu5000v_5axis", "okuma", scallop_h=0.25)
    mach_5x = get_machine_profile("okuma_mu5000v_5axis")
    stp_5x = calculate_setup(setup_5x, proj_5x, mesh=dome, machine_profile=mach_5x)
    sim_voxel = simulate_setup(setup_5x, stp_5x, proj_5x, mach_5x, include_mesh=False, use_volumetric_ipw=True)
    assert sim_voxel.collision_free, f"VoxelIpwStock collisions ({pattern}): {sim_voxel.collisions}"
    assert sim_voxel.removed_volume_mm3 > 100.0

    # Valid G-code across dialects including Okuma Super-NURBS (G131/G130)
    for dialect in ("okuma", "haas", "fanuc", "sinumerik", "heidenhain", "mazak"):
        nc = get_postprocessor(dialect).post_process(stp_5x, mach_5x, wcs_code="G54")
        rep = verify_gcode(nc, dialect=dialect, machine=mach_5x)
        assert rep.valid, f"{dialect} constant-scallop ({pattern}) issues: {rep.issues}"
        assert rep.hsm_balanced


# ---------------------------------------------------------------------------
# 4. Studio UI: Built-in effective_config & Post Config Sync Fix (PR #38)
# ---------------------------------------------------------------------------


def test_api_postprocessors_expose_effective_config_for_all_builtins_and_yaml(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_ui_sync")
    client = TestClient(app)

    # Register a declarative YAML post with non-default settings
    r_up = client.post(
        "/api/postprocessors/definitions",
        json={
            "format": "yaml",
            "content": (
                "key: custom_yaml_ij\n"
                "name: Custom IJ N10 No-HSM\n"
                "base_dialect: fanuc\n"
                "config:\n"
                "  arc_format: IJ\n"
                "  retract_mode: G53\n"
                "  use_line_numbers: true\n"
                "  hsm_smoothing_enabled: false\n"
            ),
        },
    )
    assert r_up.status_code == 200

    r_list = client.get("/api/postprocessors")
    assert r_list.status_code == 200
    items = {p["key"]: p for p in r_list.json()}

    for builtin_key in ("haas", "fanuc", "sinumerik", "heidenhain", "mazak", "okuma"):
        assert builtin_key in items, f"Missing built-in post '{builtin_key}'"
        cfg = items[builtin_key].get("effective_config")
        assert isinstance(cfg, dict), f"Built-in post '{builtin_key}' must expose effective_config"
        assert cfg["arc_format"] in {"R", "IJ"}
        assert cfg["retract_mode"] in {"G28", "G53", "SUPA"}
        assert isinstance(cfg["use_line_numbers"], bool)
        assert isinstance(cfg["hsm_smoothing_enabled"], bool)

    assert items["haas"]["effective_config"]["retract_mode"] == "G28"
    assert items["sinumerik"]["effective_config"]["retract_mode"] == "SUPA"
    assert items["okuma"]["effective_config"]["retract_mode"] == "G53"
    assert items["custom_yaml_ij"]["effective_config"]["arc_format"] == "IJ"
    assert items["custom_yaml_ij"]["effective_config"]["use_line_numbers"] is True
    assert items["custom_yaml_ij"]["effective_config"]["hsm_smoothing_enabled"] is False


def test_studio_ui_wired_for_okuma_new_ops_and_config_reset() -> None:
    index_html = (_REPO_ROOT / "frontend/index.html").read_text(encoding="utf-8")
    main_js = (_REPO_ROOT / "frontend/js/main.js").read_text(encoding="utf-8")
    state_js = (_REPO_ROOT / "frontend/js/state.js").read_text(encoding="utf-8")

    # Okuma machine profiles & postprocessor wired in Studio UI
    assert 'value="okuma_multus_u3000"' in index_html
    assert 'value="okuma_mu5000v_5axis"' in index_html
    assert 'value="okuma"' in index_html
    assert '"okuma_mu5000v_5axis"' in state_js
    assert 'postSel.value = "okuma"' in main_js

    # New v1.2 operations wired in OP_LABELS
    assert "mill_curved_engrave:" in state_js
    assert "mill_3d_constant_scallop:" in state_js

    # PR #38 minor UX fix: syncPostConfigControls must NOT skip non-declarative built-in posts
    assert "DEFAULT_POST_CONFIG" in main_js
    assert "!entry.declarative" not in main_js
    assert "syncPostConfigControls(postSel.value)" in main_js


def test_v1_2_edge_cases_empty_invalid_multiple_lap_and_slope_adaptivity() -> None:
    # 1. Multiple Okuma LAP rough cycles must emit distinct labels (N100, N200) and support lathe I/K arcs
    from opencam.models.cldata import CycleRoughTurnData

    mach = get_machine_profile("okuma_multus_u3000")
    stp_multi = SetupToolpath(
        setup_id="s_lap2",
        setup_name="Multi LAP & IK Arc",
        program_number=3501,
        operations=[
            OperationToolpath(
                operation_id="op_lap1",
                operation_name="01 First Rough",
                operation_kind="lathe_od_rough",
                tool_id="T03",
                tool_number=3,
                tool_offset=3,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=3, tool_offset=3, feed_mode="G99"),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.CSS, spindle_speed=180, max_rpm=3000),
                    ToolpathBlock(
                        motion=MotionType.ROUGH_CYCLE,
                        rough_cycle=CycleRoughTurnData(profile_points=[(16.0, 0.0), (16.0, -20.0), (20.0, -20.0)]),
                    ),
                    ToolpathBlock(
                        motion=MotionType.ROUGH_CYCLE,
                        rough_cycle=CycleRoughTurnData(profile_points=[(14.0, 0.0), (14.0, -10.0), (16.0, -10.0)]),
                    ),
                    ToolpathBlock(motion=MotionType.LINEAR, x=15.0, z=-5.0, feed=0.15),
                    ToolpathBlock(motion=MotionType.ARC_CW, x=16.0, z=-6.0, i=0.0, k=-1.0, r=1.0),
                ],
            )
        ],
    )
    nc_ij = get_postprocessor("okuma").post_process(
        stp_multi,
        mach,
        config=PostProcessorConfig(arc_format="IJ", retract_mode="G53"),
    )
    assert "G85 N100 D" in nc_ij and "N100 G81" in nc_ij
    assert "G85 N200 D" in nc_ij and "N200 G81" in nc_ij
    assert "K-1." in nc_ij
    rep = verify_gcode(nc_ij, dialect="okuma", machine=mach)
    assert rep.valid and rep.arcs_count >= 1

    # 2. Empty engraving text & invalid modes / invalid scallop parameters
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="s_edge",
        name="Edge",
        program_number=3502,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=25.0),
        stock=StockSpec(kind=StockKind.BOX, width=50.0, depth=50.0, height=22.0),
        operations=[],
    )
    proj = ProjectSpec(name="Edge", machine_key="okuma_mu5000v_5axis", postprocessor="okuma", tools=tools, setups=[setup])

    op_empty = OperationSpec(
        id="op_e",
        name="Empty Engrave",
        kind=OperationKind.MILL_CURVED_ENGRAVE,
        tool_id=bm.id,
        params={"text": "", "surface_type": "cylinder", "radius_start": 15.0, "mode": "5axis_normal"},
    )
    tp_empty = calculate_operation(op_empty, setup, proj, machine_profile=get_machine_profile("okuma_mu5000v_5axis"))
    assert tp_empty.cutting_length_mm == 0.0

    op_bad_mode = OperationSpec(
        id="op_bm",
        name="Bad Mode",
        kind=OperationKind.MILL_CURVED_ENGRAVE,
        tool_id=bm.id,
        params={"text": "A", "mode": "unsupported_mode"},
    )
    with pytest.raises(ValueError, match="Unsupported curved engraving mode"):
        calculate_operation(op_bad_mode, setup, proj)

    dome = _build_dome_mesh(width=44.0, depth=44.0, base_z=8.0, dome_h=12.0)
    with pytest.raises(ValueError, match="scallop_height_mm must be > 0"):
        calculate_operation(
            OperationSpec(
                id="op_bh",
                name="Bad H",
                kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
                tool_id=bm.id,
                params={"scallop_height_mm": 0.0},
            ),
            setup,
            proj,
            mesh=dome,
        )

    # 3. Verify adaptive_raster genuinely tightens XY stepover on steep dome slopes vs flat skirt
    op_adapt = OperationSpec(
        id="op_adapt",
        name="Slope Adapt Check",
        kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
        tool_id=bm.id,
        params={"scallop_height_mm": 0.12, "pattern": "adaptive_raster", "sampling": 1.5},
    )
    tp_adapt = calculate_operation(op_adapt, setup, proj, mesh=dome)
    comment = next(b.comment for b in tp_adapt.blocks if b.comment and "stepXY=" in b.comment)
    step_span = comment.split("stepXY=")[1].split("mm")[0]
    lo_s, hi_s = (float(v) for v in step_span.split(".."))
    assert lo_s < hi_s * 0.9, f"Expected slope-adaptive stepover tightening on dome, got {step_span}"

    # 4. MILLTURN_ENGRAVE_C_AXIS auto-delegates when surface_type='cone'
    tm_tools = default_turnmill_tool_library()
    eng_t = next(t for t in tm_tools if t.category == ToolCategory.ENGRAVER)
    tm_proj = ProjectSpec(name="TM", machine_key="okuma_multus_u3000", postprocessor="okuma", tools=tm_tools, setups=[setup])
    op_del = OperationSpec(
        id="op_del",
        name="Delegated Cone Engrave",
        kind=OperationKind.MILLTURN_ENGRAVE_C_AXIS,
        tool_id=eng_t.id,
        params={"text": "AB", "surface_type": "cone", "radius_start": 20.0, "radius_end": 15.0, "z_start": -30.0, "z_end": -10.0},
    )
    tp_del = calculate_operation(op_del, setup, tm_proj, machine_profile=mach)
    assert tp_del.cutting_length_mm > 2.0
    assert any(b.c is not None for b in tp_del.blocks)


# ---------------------------------------------------------------------------
# 5. Hardening Regression Suite (v1.2 Review Fixes)
# ---------------------------------------------------------------------------


def test_line_numbers_never_collide_with_okuma_lap_or_fanuc_g71_labels() -> None:
    from opencam.models.cldata import CycleRoughTurnData

    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, feed_mode="G99"),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.CSS, spindle_speed=200, max_rpm=2500),
    ]
    for i in range(14):
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=22.0 - i * 0.2, z=-float(i), feed=0.2))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.ROUGH_CYCLE,
            rough_cycle=CycleRoughTurnData(
                depth_of_cut=1.5,
                retract=0.5,
                allowance_x=0.3,
                allowance_z=0.1,
                feed=0.25,
                profile_points=[(15.0, 0.0), (15.0, -20.0), (22.0, -20.0), (22.0, -40.0)],
            ),
        )
    )
    stp = SetupToolpath(
        setup_id="s_n_uniq",
        setup_name="Unique N Labels",
        program_number=3601,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="Rough",
                operation_kind="lathe_od_rough",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=blocks,
            )
        ],
    )
    cfg = PostProcessorConfig(use_line_numbers=True, line_number_start=10, line_number_step=10, retract_mode="G53")

    for dialect, mkey in (("okuma", "okuma_multus_u3000"), ("fanuc", "fanuc_0itf_turnmill")):
        mach = get_machine_profile(mkey)
        nc = get_postprocessor(dialect).post_process(stp, mach, config=cfg)
        n100_lines = [ln for ln in nc.splitlines() if ln.strip().startswith("N100 ")]
        assert len(n100_lines) == 1, f"{dialect} emitted duplicate N100 lines: {n100_lines}"
        rep = verify_gcode(nc, dialect=dialect, machine=mach)
        assert rep.valid, f"{dialect} verification failed: {rep.issues}"

    # Verifier must explicitly reject duplicate N labels and missing Okuma LAP target labels
    m_ok = get_machine_profile("okuma_multus_u3000")
    rep_dup = verify_gcode("O1001\nN100 G00 X20.\nN100 G01 Z-5. F0.2\nG53 G00 X0.\nG53 G00 Z0.\nM02\n", dialect="okuma", machine=m_ok)
    assert not rep_dup.valid and any(i.code == "DUPLICATE_N_LABEL" for i in rep_dup.issues)

    rep_missing = verify_gcode("O1001\nG85 N500 D1.5 U0.2 W0.1 F0.2\nG53 G00 X0.\nG53 G00 Z0.\nM02\n", dialect="okuma", machine=m_ok)
    assert not rep_missing.valid and any(i.code == "OKUMA_LAP_MISSING_LABEL" for i in rep_missing.issues)


def test_okuma_5axis_tool_change_safe_retract_and_g71_diametral_params() -> None:
    from opencam.models.cldata import CycleThreadData

    okuma = get_postprocessor("okuma")
    m_5ax = get_machine_profile("okuma_mu5000v_5axis")
    stp5 = SetupToolpath(
        setup_id="s_ok_tc",
        setup_name="Okuma Mill Tool Change Safety",
        program_number=3602,
        operations=[
            OperationToolpath(
                operation_id="o1",
                operation_name="Op1",
                operation_kind="mill_3d_constant_scallop",
                tool_id="M01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=8000),
                    ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=10.0, z=-5.0, feed=500.0),
                ],
            ),
            OperationToolpath(
                operation_id="o2",
                operation_name="Op2",
                operation_kind="mill_3d_constant_scallop",
                tool_id="M02",
                tool_number=2,
                tool_offset=2,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=10000),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-2.0, feed=400.0),
                ],
            ),
        ],
    )
    nc5 = okuma.post_process(stp5, m_5ax)
    assert "M05\nG49\nG53 G00 Z0.\nM01\nT02 M06" in nc5
    rep5 = verify_gcode(nc5, dialect="okuma", machine=m_5ax)
    assert rep5.valid, f"Okuma 5-axis tool change issues: {rep5.issues}"

    # Verify Okuma G71 uses diametral D, U, H parameters (2x radial CycleThreadData values)
    m_lathe = get_machine_profile("okuma_multus_u3000")
    stp_th = SetupToolpath(
        setup_id="s_ok_th",
        setup_name="Okuma G71 Thread",
        program_number=3603,
        operations=[
            OperationToolpath(
                operation_id="oth",
                operation_name="Thread",
                operation_kind="lathe_od_thread",
                tool_id="T04",
                tool_number=4,
                tool_offset=4,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=4, tool_offset=4, feed_mode="G99"),
                    ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=900),
                    ToolpathBlock(
                        motion=MotionType.THREAD_PASS,
                        thread_cycle=CycleThreadData(
                            pitch=1.5,
                            major_diameter=20.0,
                            minor_diameter=18.16,
                            z_start=0.0,
                            z_end=-20.0,
                            depth=0.92,
                            first_cut=0.3,
                            min_cut=0.05,
                            use_g76=True,
                        ),
                    ),
                ],
            )
        ],
    )
    nc_th = okuma.post_process(stp_th, m_lathe)
    g71_line = next(ln for ln in nc_th.splitlines() if ln.startswith("G71 "))
    assert "D0.6 " in g71_line and "U0.1 " in g71_line and "H1.84 " in g71_line
    assert verify_gcode(nc_th, dialect="okuma", machine=m_lathe).valid


def test_steep_cone_5axis_engraving_cylinder_voxel_zero_collisions() -> None:
    m_5ax = get_machine_profile("okuma_mu5000v_5axis")
    setup_c = SetupSpec(
        id="sc_steep",
        name="Steep 45deg Cone",
        program_number=3604,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=30.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=56.0, length=30.0, height=30.0),
        operations=[],
    )
    tool_e = ToolSpec(
        id="te",
        name="Engraver",
        category=ToolCategory.ENGRAVER,
        number=5,
        offset=5,
        diameter=1.0,
        nose_radius=0.2,
    )
    op_c = OperationSpec(
        id="oc",
        name="SteepConeEngrave",
        kind=OperationKind.MILL_CURVED_ENGRAVE,
        tool_id="te",
        params={
            "text": "OK",
            "surface_type": "cone",
            "radius_start": 28.0,
            "radius_end": 8.0,
            "z_start": 5.0,
            "z_end": 25.0,
            "depth": 0.3,
            "clearance": 4.0,
            "mode": "5axis_normal",
        },
    )
    proj_c = ProjectSpec(name="Cone5x", machine_key="okuma_mu5000v_5axis", postprocessor="okuma", tools=[tool_e], setups=[setup_c])
    tp_c = calculate_operation(op_c, setup_c, proj_c, machine_profile=m_5ax)
    # Every rapid move with XY must remain outside the outer cone + stock clearance radius
    for b in tp_c.blocks:
        if b.motion == MotionType.RAPID and b.x is not None and b.y is not None:
            assert math.hypot(b.x, b.y) >= 34.0, f"Unsafe rapid radius on steep cone: ({b.x}, {b.y}, {b.z})"

    stp_c = SetupToolpath(setup_id="sc_steep", setup_name="SteepCone", program_number=3604, operations=[tp_c])
    sim_c = simulate_setup(setup_c, stp_c, proj_c, m_5ax, include_mesh=False)
    assert sim_c.collision_free, f"Steep cone 5-axis collisions: {sim_c.collisions}"


def test_brep_cone_face_picking_uses_analytical_radii(tmp_path: Path) -> None:
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    from opencam.service import OpenCAMService

    stp_path = tmp_path / "analytical_cone.step"
    cone_shape = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 22.0, 12.0, 25.0).Shape()
    writer = STEPControl_Writer()
    writer.Transfer(cone_shape, STEPControl_AsIs)
    writer.Write(str(stp_path))

    loaded = load_part(stp_path)
    cone_faces = [f for f in loaded.face_catalog if f.surface_type == "cone"]
    assert len(cone_faces) == 1
    cf = cone_faces[0]
    assert cf.radius_start is not None and abs(cf.radius_start - 22.0) < 0.02
    assert cf.radius_end is not None and abs(cf.radius_end - 12.0) < 0.02

    svc = OpenCAMService(workspace_dir=tmp_path / "ws_cone_pick")
    imp = svc.import_part(str(stp_path))
    # 5-axis mill keeps global Z orientation (z=0 -> r=22, z=25 -> r=12)
    plan_mill = svc.plan_operations(imp.part_id, machine_key="okuma_mu5000v_5axis", postprocessor="okuma")
    added_mill = svc.add_operation_from_face(
        plan_mill.project_id, plan_mill.project.setups[0].id, cf.face_id, "mill_curved_engrave"
    )
    p_mill = added_mill["added_operation"]["params"]
    assert abs(p_mill["radius_start"] - 22.0) < 0.02
    assert abs(p_mill["radius_end"] - 12.0) < 0.02

    # Turn-mill maps global Z into local Z=[-25..0] and swaps cone radii accordingly when Z is inverted
    plan_tm = svc.plan_operations(imp.part_id, machine_key="okuma_multus_u3000", postprocessor="okuma")
    added_tm = svc.add_operation_from_face(
        plan_tm.project_id, plan_tm.project.setups[0].id, cf.face_id, "mill_curved_engrave"
    )
    p_tm = added_tm["added_operation"]["params"]
    assert sorted([round(p_tm["radius_start"], 2), round(p_tm["radius_end"], 2)]) == [12.0, 22.0]


def test_constant_scallop_hardening_margin_endmill_holes_and_lookahead() -> None:
    # Build hemisphere on flat skirt to exercise flat-to-steep transition & island avoidance
    gx, gy = np.meshgrid(np.linspace(-25.0, 25.0, 41), np.linspace(-25.0, 25.0, 41))
    rr = np.sqrt(gx**2 + gy**2)
    gz = np.where(rr < 15.0, np.sqrt(np.maximum(0.0, 15.0**2 - rr**2)), 0.0)
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    faces = []
    for i in range(40):
        for j in range(40):
            idx = i * 41 + j
            faces.append([idx, idx + 1, idx + 42])
            faces.append([idx, idx + 42, idx + 41])
    hemi = trimesh.Trimesh(vertices=verts, faces=faces)

    setup = SetupSpec(
        id="sh_hard",
        name="Scallop Hardening",
        program_number=3605,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=18.0),
        stock=StockSpec(kind=StockKind.BOX, width=54.0, depth=54.0, height=18.0),
        operations=[],
    )
    tool_ball = ToolSpec(id="tb", name="Ball6", category=ToolCategory.BALLMILL, number=1, offset=1, diameter=6.0, nose_radius=3.0)
    tool_flat = ToolSpec(id="tf", name="Flat6", category=ToolCategory.ENDMILL, number=2, offset=2, diameter=6.0, nose_radius=0.0)
    proj = ProjectSpec(name="ScallopH", machine_key="haas_vf2_mill", postprocessor="haas", tools=[tool_ball, tool_flat], setups=[setup])

    # 1. Excessive boundary_margin must raise ValueError instead of inverting the boundary
    with pytest.raises(ValueError, match="boundary_margin"):
        calculate_operation(
            OperationSpec(
                id="op_bad_m",
                name="Bad Margin",
                kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
                tool_id="tb",
                params={"scallop_height_mm": 0.1, "boundary_margin": 30.0},
            ),
            setup,
            proj,
            mesh=hemi,
        )

    # 2. Flat endmill uses slope-tangent scallop law (far tighter stepover on 45deg slopes than ballmill)
    s_ball = compute_constant_scallop_stepover(3.0, 0.05, cos_slope=0.707, tool_kind="ballmill")
    s_flat = compute_constant_scallop_stepover(3.0, 0.05, cos_slope=0.707, tool_kind="endmill")
    assert s_flat < s_ball * 0.3

    # 3. Island (holes) avoidance keeps tool centers outside island + tool radius for both patterns
    island = [(-6.0, -6.0), (6.0, -6.0), (6.0, 6.0), (-6.0, 6.0)]
    m_mill = get_machine_profile("haas_vf2_mill")
    for pat in ("geodesic_offset", "adaptive_raster"):
        op_isl = OperationSpec(
            id=f"op_isl_{pat}",
            name=f"Island {pat}",
            kind=OperationKind.MILL_3D_CONSTANT_SCALLOP,
            tool_id="tb",
            params={"scallop_height_mm": 0.2, "pattern": pat, "sampling": 1.2, "holes": [island]},
        )
        tp_isl = calculate_operation(op_isl, setup, proj, mesh=hemi)
        min_dist = min(
            math.hypot(max(0.0, abs(b.x) - 6.0), max(0.0, abs(b.y) - 6.0))
            for b in tp_isl.blocks
            if b.motion == MotionType.LINEAR and b.x is not None and b.y is not None
        )
        assert min_dist >= 2.85, f"Tool entered island in {pat}: min_dist={min_dist:.3f}"
        stp_isl = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=3605, operations=[tp_isl])
        sim_isl = simulate_setup(setup, stp_isl, proj, m_mill, include_mesh=False)
        assert sim_isl.collision_free, f"Island {pat} collisions: {sim_isl.collisions}"


