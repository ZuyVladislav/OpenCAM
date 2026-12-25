"""Regression tests for analytical B-Rep turning profile extraction and G02/G03 fillet arcs."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from opencam.cam.auto_process import _extract_setup_profile, build_auto_project
from opencam.cam.engine import calculate_project
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.generator import (
    FittingParams,
    ShaftParams,
    generate_fitting_step,
    generate_shaft_step,
)
from opencam.geometry.loader import load_part
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import simulate_setup


def _generate_filleted_shaft_step(out_path: Path) -> Path:
    """Create an anonymous stepped shaft STEP with explicit concave R1.0 and R0.5 torus fillets."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    # Profile in XZ plane (Z from 0 to 60):
    # (0,0) -> (12,0) -> (13.5,1.5) -> (13.5,15.4) -> (12.4,16.5) [R0.5 arc end at (12.4,17.0)]
    # -> (12.4,18.0) -> R1.0 concave fillet center (13.4,18.0) to (13.4,19.0)
    # -> (18.5,19.0) -> (18.5,28.0) -> (7.15,28.0) -> R1.0 concave fillet center (7.15,29.0) to (6.15,29.0)
    # -> (6.15,58.5) -> (4.65,60.0) -> (0,60.0)
    wb = BRepBuilderAPI_MakeWire()
    normal_y = gp_Dir(0.0, 1.0, 0.0)

    def _line(r0: float, z0: float, r1: float, z1: float) -> None:
        wb.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(r0, 0.0, z0), gp_Pnt(r1, 0.0, z1)).Edge())

    def _arc_quarter(rc: float, zc: float, rad: float, r0: float, z0: float, r1: float, z1: float) -> None:
        circ = gp_Circ(gp_Ax2(gp_Pnt(rc, 0.0, zc), normal_y), rad)
        wb.Add(BRepBuilderAPI_MakeEdge(circ, gp_Pnt(r0, 0.0, z0), gp_Pnt(r1, 0.0, z1)).Edge())

    _line(0.0, 0.0, 12.0, 0.0)
    _line(12.0, 0.0, 13.5, 1.5)
    _line(13.5, 1.5, 13.5, 15.4)
    _line(13.5, 15.4, 12.9, 16.0)
    _arc_quarter(12.9, 16.5, 0.5, 12.9, 16.0, 12.4, 16.5)
    _line(12.4, 16.5, 12.4, 18.0)
    _arc_quarter(13.4, 18.0, 1.0, 12.4, 18.0, 13.4, 19.0)
    _line(13.4, 19.0, 18.5, 19.0)
    _line(18.5, 19.0, 18.5, 28.0)
    _line(18.5, 28.0, 7.15, 28.0)
    _arc_quarter(7.15, 29.0, 1.0, 7.15, 28.0, 6.15, 29.0)
    _line(6.15, 29.0, 6.15, 58.5)
    _line(6.15, 58.5, 4.65, 60.0)
    _line(4.65, 60.0, 0.0, 60.0)
    _line(0.0, 60.0, 0.0, 0.0)

    face = BRepBuilderAPI_MakeFace(wb.Wire()).Face()
    axis = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    solid = BRepPrimAPI_MakeRevol(face, axis, 2.0 * math.pi).Shape()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(solid, STEPControl_AsIs)
    assert writer.Write(str(out_path)) == IFSelect_RetDone
    return out_path


def _nearest_z_error(profile: list, target_z: float) -> float:
    zs = [float(p["z"]) if isinstance(p, dict) else float(p[1]) for p in profile]
    return min(abs(z - target_z) for z in zs)


def test_fitting_brep_profile_exact_z_and_hex_envelope(tmp_path: Path) -> None:
    params = FittingParams()
    step = generate_fitting_step(tmp_path / "fitting.step", params)
    analysis = analyze_part(load_part(step))

    # Threaded side is at max_z=60.0 -> local Z=0.0 at front face
    u1_prof = _extract_setup_profile(analysis, origin_is_max_z=True, z_limit_abs=-19.5)
    u2_prof = _extract_setup_profile(analysis, origin_is_max_z=False, z_limit_abs=-41.5)

    assert _nearest_z_error(u1_prof, -params.thread_chamfer) < 0.02
    assert _nearest_z_error(u1_prof, -params.thread_length) < 0.02
    assert _nearest_z_error(u1_prof, -(params.thread_length + params.groove_width)) < 0.02

    # Circumscribed hex radius must be preserved exactly
    hex_r_circ = params.hex_across_flats / math.sqrt(3.0)
    u1_max_r = max(float(p["r"]) if isinstance(p, dict) else float(p[0]) for p in u1_prof)
    assert abs(u1_max_r - hex_r_circ) < 0.02

    # Setup 2 front tail shoulder & hex shoulder Z positions within 0.02 mm
    assert _nearest_z_error(u2_prof, -0.35) < 0.02
    assert _nearest_z_error(u2_prof, -(params.total_length - params.thread_length - params.groove_width - params.hex_width)) < 0.02


def test_shaft_brep_profile_exact_z_and_stl_fallback(tmp_path: Path) -> None:
    params = ShaftParams()
    step = generate_shaft_step(tmp_path / "shaft.step", params)
    loaded_step = load_part(step)
    a_step = analyze_part(loaded_step)

    u1_prof = _extract_setup_profile(a_step, origin_is_max_z=True, z_limit_abs=-65.0)
    assert _nearest_z_error(u1_prof, -params.chamfer) < 0.02
    assert _nearest_z_error(u1_prof, -(params.l_tip - params.groove_width)) < 0.02
    assert _nearest_z_error(u1_prof, -params.l_tip) < 0.02
    assert _nearest_z_error(u1_prof, -(params.l_tip + params.l_mid)) < 0.02

    # STL fallback (no B-Rep shape) must remain functional
    stl_path = tmp_path / "shaft.stl"
    loaded_step.mesh.export(str(stl_path))
    a_stl = analyze_part(load_part(stl_path))
    assert len(a_stl.outer_profile) >= 6
    assert a_stl.max_outer_diameter == pytest.approx(params.d_base, abs=0.3)


@pytest.mark.parametrize(
    ("machine_key", "dialect", "arc_token"),
    [
        ("haas_sl30", "haas", r"\bG0?[23]\b.*\bR\d"),
        ("fanuc_0itf_turnmill", "fanuc", r"\bG0?[23]\b.*\bR\d"),
        ("sinumerik_840d_turnmill", "sinumerik", r"\bG0?[23]\b.*\bCR=\d"),
    ],
)
def test_filleted_shaft_emits_real_gcode_arcs_and_zero_collisions(
    tmp_path: Path,
    machine_key: str,
    dialect: str,
    arc_token: str,
) -> None:
    step = _generate_filleted_shaft_step(tmp_path / "filleted_shaft.step")
    analysis = analyze_part(load_part(step))

    arc_pts = [p for p in analysis.outer_profile if p.arc in {"cw", "ccw"} and p.arc_r]
    assert len(arc_pts) >= 2, f"Expected torus fillet arcs in B-Rep profile, got: {analysis.outer_profile}"

    # Verify exact key Z positions (<= 0.02 mm)
    u1_prof = _extract_setup_profile(analysis, origin_is_max_z=False, z_limit_abs=-19.5)
    assert _nearest_z_error(u1_prof, -1.5) < 0.02
    assert _nearest_z_error(u1_prof, -15.4) < 0.02
    assert _nearest_z_error(u1_prof, -19.0) < 0.02

    proj = build_auto_project(
        analysis,
        part_file=str(step),
        machine_key=machine_key,
        postprocessor=dialect,
        use_tnrc=True,
        use_g71=True,
    )
    # Build explicit finish profile from Setup 1 with full depth covering both R0.5 and R1.0 fillets
    tps = calculate_project(proj)
    mach = get_machine_profile(machine_key)
    post = get_postprocessor(dialect)

    s1 = proj.setups[0]
    nc = post.post_process(tps[s1.id], mach, wcs_code=s1.wcs.code)
    rep = verify_gcode(nc, dialect=dialect, machine=mach)
    assert rep.valid, f"{dialect} verification issues: {rep.issues}"
    assert rep.tnrc_balanced
    assert rep.arcs_count >= 1, f"Expected G02/G03 arcs in {dialect} output:\n{nc}"
    assert any(re.search(arc_token, ln) for ln in nc.splitlines()), f"Missing {arc_token} in {dialect}:\n{nc}"

    sim = simulate_setup(s1, tps[s1.id], proj, mach, include_mesh=False)
    assert sim.collision_free, f"{dialect} collisions: {sim.collisions}"
