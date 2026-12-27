"""Milestone 26 PR 3 tests: 90-degree horizontal holes in AFR and vise-safe 3+2 planning."""

from __future__ import annotations

from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.cam.auto_process import build_auto_project
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_part


def _write_shape_step(shape, path: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    assert writer.Write(str(path)) == IFSelect_RetDone
    return path


def test_horizontal_90deg_hole_detected_and_safely_planned(tmp_path: Path) -> None:
    # Vertical rail-like block (40 x 20 x 80 mm) with two strictly horizontal Y-axis holes:
    # - upper hole at Z=55 (clear of vise/table) -> planned as 3+2 horizontal drilling
    # - lower hole at Z=10 (blocked by vise) -> detected in AFR, skipped from setup 1 drilling
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -10.0, 0.0), gp_Pnt(20.0, 10.0, 80.0)).Shape()
    hole_hi = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, -12.0, 55.0), gp_Dir(0.0, 1.0, 0.0)), 3.0, 24.0).Shape()
    hole_lo = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, -12.0, 10.0), gp_Dir(0.0, 1.0, 0.0)), 3.0, 24.0).Shape()
    part = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(box, hole_hi).Shape(), hole_lo).Shape()

    step_path = _write_shape_step(part, tmp_path / "horiz_holes_block.step")
    loaded = load_part(step_path)
    afr = analyze_part(loaded)

    assert afr.is_rotational is False
    # Ordinary vertical side walls must NOT be misclassified as tilted planes
    assert len(afr.tilted_planes) == 0
    # Both 90-degree horizontal holes must be recognized in AFR
    assert len(afr.tilted_holes) == 2
    assert all(89.5 <= h.tilt_angle_deg <= 90.5 for h in afr.tilted_holes)

    proj = build_auto_project(afr, part_file=str(step_path), machine_key="dmu50_5axis")
    hole_ops = [o for o in proj.setups[0].operations if "3plus2_hole" in o.id]
    # Only the vise-clear upper hole (Z=55) should be scheduled in Setup 1
    assert len(hole_ops) == 1
    assert abs(float(hole_ops[0].params["plane_origin"][2]) - 55.0) < 0.5
    assert proj.metadata["afr_summary"]["tilted_holes"] == 2
    assert proj.metadata["afr_summary"]["indexed_3plus2_holes"] == 1
