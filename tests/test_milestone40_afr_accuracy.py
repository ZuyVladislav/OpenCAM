"""Milestone 40 AFR geometric accuracy regression tests (pure OCP B-Rep, zero external files)."""
from __future__ import annotations

from pathlib import Path

import pytest

from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_part

try:
    from OCP.BRep import BRep_Builder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakePrism,
    )
    from OCP.Geom import Geom_Ellipse
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    HAS_OCP = True
except Exception:
    HAS_OCP = False


def _save_step(shape, path: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return path


@pytest.mark.skipif(not HAS_OCP, reason="OCP not available")
def test_off_axis_z_cone_reports_true_radii_and_rejects_drill_tip(tmp_path: Path) -> None:
    """Off-axis Z-aligned cone must measure d1/d2 from its own axis, not world (0,0)."""
    block = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 80.0, 60.0, 20.0).Shape()
    # Drill a blind hole with 118-deg pointed tip (59-deg semi-angle, r_min = 0.0) at X=50, Y=30
    ax_tip = gp_Ax2(gp_Pnt(50.0, 30.0, 10.0), gp_Dir(0.0, 0.0, 1.0))
    tip_cone = BRepPrimAPI_MakeCone(ax_tip, 0.0, 3.0, 1.803).Shape()
    ax_cyl = gp_Ax2(gp_Pnt(50.0, 30.0, 11.803), gp_Dir(0.0, 0.0, 1.0))
    hole_cyl = BRepPrimAPI_MakeCylinder(ax_cyl, 3.0, 10.0).Shape()
    cut1 = BRepAlgoAPI_Cut(block, tip_cone).Shape()
    part = BRepAlgoAPI_Cut(cut1, hole_cyl).Shape()

    step_path = _save_step(part, tmp_path / "off_axis_drill_tip.step")
    an = analyze_part(load_part(step_path))
    # Pointed drill tip has true d_in = 0.0 (< 0.15 mm), so it must NOT be reported as a chamfer
    assert len(an.chamfers) == 0, f"Unexpected chamfer from off-axis drill tip: {an.chamfers}"
    # True cone diameter should be ~6.0 mm (not ~116 mm from world origin)
    assert any(abs(max(c.d1, c.d2) - 6.0) < 0.2 and min(c.d1, c.d2) < 0.1 for c in an.cones)


@pytest.mark.skipif(not HAS_OCP, reason="OCP not available")
def test_duplicated_shell_in_compound_preserves_90deg_fillets(tmp_path: Path) -> None:
    """Identical duplicate arc faces in multi-shell compounds must not double span_sum past 155 deg."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 10.0).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    exp = TopExp_Explorer(box, TopAbs_EDGE)
    while exp.More():
        edge = _as_edge(exp.Current())
        exp.Next()
        mk.Add(3.0, edge)
    filleted = mk.Shape()

    # Duplicate the exact solid into a compound (simulating multi-shell STEP exports)
    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    builder.Add(comp, filleted)
    builder.Add(comp, filleted)

    step_path = _save_step(comp, tmp_path / "dup_fillets.step")
    an = analyze_part(load_part(step_path))
    assert len(an.fillets) >= 4, "90-degree fillets must survive duplicate faces in compound"


@pytest.mark.skipif(not HAS_OCP, reason="OCP not available")
def test_planar_bevel_chamfer_still_detected_on_convex_edge(tmp_path: Path) -> None:
    """Pure convex 45-deg edge bevels remain recognized as planar chamfers."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 40.0, 30.0, 15.0).Shape()
    ch = BRepFilletAPI_MakeChamfer(box)
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    exp = TopExp_Explorer(box, TopAbs_EDGE)
    added = 0
    while exp.More():
        edge = _as_edge(exp.Current())
        exp.Next()
        ch.Add(1.0, edge)
        added += 1
        if added >= 2:
            break
    part = ch.Shape()
    step_path = _save_step(part, tmp_path / "convex_chamfer.step")
    an = analyze_part(load_part(step_path))
    assert len(an.chamfers) >= 1
    assert any(c.is_planar for c in an.chamfers)


@pytest.mark.skipif(not HAS_OCP, reason="OCP not available")
def test_small_prismatic_boss_and_elliptic_extrusion_boss(tmp_path: Path) -> None:
    """Small 1x1 mm protruding boss and non-circular extruded profile are detected as bosses."""
    # 1. Plate with small 1.0 x 1.0 mm raised boss on top (area = 1.0 mm^2 >= 0.95)
    base = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 20.0, 20.0, 5.0).Shape()
    stud = BRepPrimAPI_MakeBox(gp_Pnt(9.5, 9.5, 5.0), 1.0, 1.0, 3.0).Shape()
    part1 = BRepAlgoAPI_Fuse(base, stud).Shape()
    an1 = analyze_part(load_part(_save_step(part1, tmp_path / "small_boss.step")))
    assert an1.bosses_count >= 1

    # 2. Single-edge non-circular elliptic extrusion (non-rotational smooth boss)
    el = Geom_Ellipse(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 14.0, 7.0)
    edge = BRepBuilderAPI_MakeEdge(el).Edge()
    wire = BRepBuilderAPI_MakeWire(edge).Wire()
    face = BRepBuilderAPI_MakeFace(wire).Face()
    prism = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, 12.0)).Shape()
    an2 = analyze_part(load_part(_save_step(prism, tmp_path / "elliptic_boss.step")))
    assert an2.bosses_count >= 1
    # Extruded 2D spline/ellipse wall must not be falsely flagged as a 3D fillet
    assert not any(f.source_kind == "bspline_fillet" for f in an2.fillets)
