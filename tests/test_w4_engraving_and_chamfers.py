"""Regression tests for STEP 3D engraving extraction, hex cone deduplication, and internal micro-chamfers."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from opencam.cam.auto_process import build_auto_project
from opencam.cam.engine import calculate_project
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.generator import FittingParams, build_fitting_shape
from opencam.geometry.loader import load_part
from opencam.models.machines import get_machine_profile
from opencam.models.project import OperationKind
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import simulate_setup


def _generate_fitting_with_engraving_and_chamfers(out_path: Path) -> Path:
    """Build an anonymous hydraulic fitting STEP with recessed 3D face symbols and 0.2x45 internal chamfers."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakePrism
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    p = FittingParams()
    solid = build_fitting_shape(p)

    # Hex front face sits at Z = 32.0 (tail side is Z=0..32, hex is Z=32..41, thread is Z=44.2..60)
    z_hex_front = p.total_length - p.thread_length - p.groove_width - p.hex_width
    eng_depth = 0.25

    # Cut 3 small recessed glyph pockets (depth 0.25 mm) into the hex shoulder (material is at Z >= 32.0)
    for gx in (-5.0, -0.8, 3.4):
        poly = BRepBuilderAPI_MakePolygon()
        poly.Add(gp_Pnt(gx, 10.2, z_hex_front - 0.05))
        poly.Add(gp_Pnt(gx + 1.8, 10.2, z_hex_front - 0.05))
        poly.Add(gp_Pnt(gx + 1.8, 12.6, z_hex_front - 0.05))
        poly.Add(gp_Pnt(gx + 1.2, 12.6, z_hex_front - 0.05))
        poly.Add(gp_Pnt(gx + 1.2, 10.8, z_hex_front - 0.05))
        poly.Add(gp_Pnt(gx, 10.8, z_hex_front - 0.05))
        poly.Close()
        face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
        prism = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, eng_depth + 0.05)).Shape()
        solid = BRepAlgoAPI_Cut(solid, prism).Shape()

    # Add 0.2x45 deg internal micro-chamfer at counterbore entry (Z=60.0, D18.0 -> D18.4)
    cb_r = p.counterbore_d / 2.0
    ax_cb = gp_Ax2(gp_Pnt(0.0, 0.0, p.total_length - 0.2), gp_Dir(0.0, 0.0, 1.0))
    ch_cb = BRepPrimAPI_MakeCone(ax_cb, cb_r, cb_r + 0.25, 0.25).Shape()
    solid = BRepAlgoAPI_Cut(solid, ch_cb).Shape()

    # Add 0.2x45 deg internal micro-chamfer at through-bore entry (Z=0.0, D5.0 -> D5.4)
    tb_r = p.through_bore_d / 2.0
    ax_tb = gp_Ax2(gp_Pnt(0.0, 0.0, -0.05), gp_Dir(0.0, 0.0, 1.0))
    ch_tb = BRepPrimAPI_MakeCone(ax_tb, tb_r + 0.25, tb_r, 0.25).Shape()
    solid = BRepAlgoAPI_Cut(solid, ch_tb).Shape()

    # Add a chamfer on the hex face to verify duplicate coaxial cones are collapsed
    hex_r_in = p.hex_across_flats / 2.0
    hex_r_out = p.hex_across_flats / math.sqrt(3.0)
    hex_ch_h = (hex_r_out - hex_r_in) / math.tan(math.radians(60.0))
    ax_hx = gp_Ax2(gp_Pnt(0.0, 0.0, z_hex_front), gp_Dir(0.0, 0.0, 1.0))
    cone_hx = BRepPrimAPI_MakeCone(ax_hx, hex_r_in, hex_r_out + 0.2, hex_ch_h).Shape()
    # Cut exterior cone wedge outside hex face
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder

    outer_ring = BRepAlgoAPI_Cut(
        BRepPrimAPI_MakeCylinder(ax_hx, hex_r_out + 1.0, hex_ch_h).Shape(),
        cone_hx,
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, outer_ring).Shape()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(solid, STEPControl_AsIs)
    assert writer.Write(str(out_path)) == IFSelect_RetDone
    return out_path


def test_w4_afr_detects_3d_engraving_internal_chamfers_and_dedups_cones(tmp_path: Path) -> None:
    step = _generate_fitting_with_engraving_and_chamfers(tmp_path / "fitting_w4.step")
    analysis = analyze_part(load_part(step))

    # 1. Duplicate hex corner chamfer cones must be collapsed to 1
    hex_cones = [c for c in analysis.cones if not c.is_internal and abs(c.half_angle_deg - 60.0) < 1.0]
    assert len(hex_cones) == 1, f"Expected deduplicated hex chamfer cone, got: {hex_cones}"

    # 2. Both internal 0.2x45 micro-chamfers (D18 and D5) must be recognized
    int_chamfers = [c for c in analysis.chamfers if c.is_internal]
    assert any(abs(c.diameter_inner - 18.0) < 0.1 and abs(c.width - 0.2) < 0.05 for c in int_chamfers)
    assert any(abs(c.diameter_inner - 5.0) < 0.1 and abs(c.width - 0.2) < 0.05 for c in int_chamfers)

    # 3. 3D engraving pocket cluster on hex face (Z=32.0, depth=0.25) with non-empty polylines
    assert len(analysis.engravings) == 1
    eng = analysis.engravings[0]
    assert eng.z_surface == pytest.approx(32.0, abs=0.05)
    assert eng.depth == pytest.approx(0.25, abs=0.05)
    assert eng.face_count == 3
    assert len(eng.polylines) >= 3
    assert all(len(poly) >= 4 for poly in eng.polylines)


@pytest.mark.parametrize(
    ("machine_key", "dialect"),
    [
        ("haas_sl30", "haas"),
        ("fanuc_0itf_turnmill", "fanuc"),
        ("sinumerik_840d_turnmill", "sinumerik"),
    ],
)
def test_w4_auto_cam_uses_step_engraving_and_chamfers_zero_collisions(
    tmp_path: Path,
    machine_key: str,
    dialect: str,
) -> None:
    step = _generate_fitting_with_engraving_and_chamfers(tmp_path / "fitting_w4_cam.step")
    analysis = analyze_part(load_part(step))
    proj = build_auto_project(analysis, part_file=str(step), machine_key=machine_key, postprocessor=dialect)

    # Verify Setup 1 & Setup 2 include internal chamfer passes and Setup 2 uses STEP polylines
    s1_ch = [op for op in proj.setups[0].operations if op.params.get("chamfer_only")]
    s2_ch = [op for op in proj.setups[1].operations if op.params.get("chamfer_only")]
    assert len(s1_ch) == 1
    assert len(s2_ch) == 1

    eng_ops = [op for op in proj.setups[1].operations if op.kind == OperationKind.MILLTURN_ENGRAVE_C_AXIS]
    assert len(eng_ops) == 1
    assert eng_ops[0].params.get("polylines"), "Expected STEP-extracted polylines in engraving op"

    tps = calculate_project(proj)
    mach = get_machine_profile(machine_key)
    post = get_postprocessor(dialect)

    for s in proj.setups:
        nc = post.post_process(tps[s.id], mach, wcs_code=s.wcs.code)
        rep = verify_gcode(nc, dialect=dialect, machine=mach)
        assert rep.valid, f"{dialect} {s.id} issues: {rep.issues}"
        sim = simulate_setup(s, tps[s.id], proj, mach, include_mesh=False)
        assert sim.collision_free, f"{dialect} {s.id} collisions: {sim.collisions}"
