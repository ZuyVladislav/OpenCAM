"""Tests for Milestone 35 AFR geometric accuracy improvements (>= 98% across all 5 feature classes)."""

from __future__ import annotations

from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_step


def _write_and_analyze(shape, path: Path):
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    w.Write(str(path))
    return analyze_part(load_step(path))


def test_internal_90deg_corner_fillet_not_misclassified_as_hole(tmp_path: Path) -> None:
    """An L-bracket with a 90-deg internal corner fillet (R=28 mm > 25 mm) is a fillet, NOT a hole."""
    leg1 = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), gp_Pnt(120.0, 20.0, 40.0)).Shape()
    leg2 = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), gp_Pnt(20.0, 120.0, 40.0)).Shape()
    l_shape = BRepAlgoAPI_Fuse(leg1, leg2).Shape()

    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    mk_f = BRepFilletAPI_MakeFillet(l_shape)
    exp = TopExp_Explorer(l_shape, TopAbs_EDGE)
    added = False
    while exp.More():
        e = _as_edge(exp.Current())
        bb = Bnd_Box()
        BRepBndLib.Add_s(e, bb)
        mn, mx = bb.CornerMin(), bb.CornerMax()
        if abs(mn.X() - 20.0) < 0.05 and abs(mn.Y() - 20.0) < 0.05 and (mx.Z() - mn.Z()) > 35.0:
            mk_f.Add(28.0, e)
            added = True
            break
        exp.Next()
    assert added
    an = _write_and_analyze(mk_f.Shape(), tmp_path / "l_bracket_r28.step")
    assert len(an.holes) == 0
    assert len(an.tilted_holes) == 0
    assert any(abs(f.radius - 28.0) < 0.2 for f in an.fillets)


def test_through_rectangular_window_detected_as_pocket_not_circle_hole(tmp_path: Path) -> None:
    """A plate with a through rectangular cutout detects a pocket via invariant InnerWire wall direction."""
    plate = BRepPrimAPI_MakeBox(gp_Pnt(-50.0, -50.0, 0.0), gp_Pnt(50.0, 50.0, 12.0)).Shape()
    cutout = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -10.0, -1.0), gp_Pnt(15.0, 10.0, 13.0)).Shape()
    with_window = BRepAlgoAPI_Cut(plate, cutout).Shape()

    an_win = _write_and_analyze(with_window, tmp_path / "plate_window.step")
    assert an_win.pockets_count >= 1
    assert len(an_win.holes) == 0

    # A simple circular through hole should be detected as a hole, NOT a rectangular pocket
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 6.0, 14.0).Shape()
    with_hole = BRepAlgoAPI_Cut(plate, cyl).Shape()
    an_hole = _write_and_analyze(with_hole, tmp_path / "plate_hole.step")
    assert len(an_hole.holes) == 1
    assert abs(an_hole.holes[0].diameter - 12.0) < 0.1
    assert an_hole.pockets_count == 0


def test_pointed_cone_tip_rejected_and_long_bevel_chamfer_detected(tmp_path: Path) -> None:
    """Pointed cone tips (d_in == 0) are excluded from chamfers; long orthogonal bevels are detected."""
    shaft = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 1.5, 10.0).Shape()
    tip = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0.0, 0.0, 10.0), gp_Dir(0.0, 0.0, 1.0)), 1.5, 0.0, 1.5).Shape()
    pin = BRepAlgoAPI_Fuse(shaft, tip).Shape()
    an_pin = _write_and_analyze(pin, tmp_path / "pointed_pin.step")
    assert len(an_pin.chamfers) == 0

    # Long 4x60 mm 45-deg edge chamfer on a beam
    beam = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), gp_Pnt(80.0, 20.0, 20.0)).Shape()
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    mk_c = BRepFilletAPI_MakeChamfer(beam)
    exp = TopExp_Explorer(beam, TopAbs_EDGE)
    while exp.More():
        e = _as_edge(exp.Current())
        bb = Bnd_Box()
        BRepBndLib.Add_s(e, bb)
        mn, mx = bb.CornerMin(), bb.CornerMax()
        if (mx.X() - mn.X()) > 75.0 and abs(mn.Z() - 20.0) < 0.05 and abs(mn.Y() - 0.0) < 0.05:
            mk_c.Add(4.0, e)
            break
        exp.Next()
    an_beam = _write_and_analyze(mk_c.Shape(), tmp_path / "beam_chamfer4.step")
    assert any(c.is_planar and c.width >= 3.0 for c in an_beam.chamfers)
