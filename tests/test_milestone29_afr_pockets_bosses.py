"""Unit tests for Milestone 29 AFR pockets, bosses, and expanded fillet detection."""
from __future__ import annotations

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_step


def test_pockets_and_bosses_counted_on_brep(tmp_path) -> None:
    # Base plate 60x60x10 with a prismatic boss on top, a blind rectangular pocket, and a through hole.
    base = BRepPrimAPI_MakeBox(gp_Pnt(-30.0, -30.0, 0.0), gp_Pnt(30.0, 30.0, 10.0)).Shape()
    boss = BRepPrimAPI_MakeBox(gp_Pnt(-24.0, -10.0, 10.0), gp_Pnt(-8.0, 10.0, 18.0)).Shape()
    part = BRepAlgoAPI_Fuse(base, boss).Shape()
    blind_pocket = BRepPrimAPI_MakeBox(gp_Pnt(6.0, -8.0, 6.0), gp_Pnt(24.0, 8.0, 12.0)).Shape()
    part = BRepAlgoAPI_Cut(part, blind_pocket).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-16.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 4.0, 20.0).Shape()
    part = BRepAlgoAPI_Cut(part, hole).Shape()

    step_file = tmp_path / "boss_pocket_part.step"
    writer = STEPControl_Writer()
    writer.Transfer(part, STEPControl_AsIs)
    writer.Write(str(step_file))

    an = analyze_part(load_step(step_file))
    assert an.bosses_count >= 1
    assert an.pockets_count >= 1


def test_through_hole_plate_and_plain_cylinder_not_false_positives(tmp_path) -> None:
    # Plain cylinder shaft has no prismatic bosses or pockets.
    shaft = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 10.0, 40.0).Shape()
    shaft_file = tmp_path / "plain_shaft.step"
    w1 = STEPControl_Writer()
    w1.Transfer(shaft, STEPControl_AsIs)
    w1.Write(str(shaft_file))
    an_shaft = analyze_part(load_step(shaft_file))
    assert an_shaft.pockets_count == 0
    assert an_shaft.bosses_count == 0

    # Plate with only a cylindrical through hole has no recessed pocket.
    plate = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), gp_Pnt(20.0, 20.0, 10.0)).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 12.0).Shape()
    plate = BRepAlgoAPI_Cut(plate, hole).Shape()
    plate_file = tmp_path / "plate_hole.step"
    w2 = STEPControl_Writer()
    w2.Transfer(plate, STEPControl_AsIs)
    w2.Write(str(plate_file))
    an_plate = analyze_part(load_step(plate_file))
    assert an_plate.pockets_count == 0
