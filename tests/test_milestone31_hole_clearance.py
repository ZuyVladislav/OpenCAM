"""Synthetic tests for 3+2 hole ray-clearance and solid-core occlusion filtering."""

from __future__ import annotations

from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.service import _filter_occluded_3plus2_holes


def _save_step(shape, path: Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    assert int(writer.Write(str(path))) == 1


def _make_project(origin: list[float], normal: list[float], depth: float) -> ProjectSpec:
    tool = ToolSpec(
        id="T1",
        number=1,
        offset=1,
        name="Drill D6",
        category=ToolCategory.DRILL,
        diameter=6.0,
        flute_length=30.0,
        overall_length=64.0,
    )
    op = OperationSpec(
        id="op_hole",
        name="3+2 Drill",
        kind=OperationKind.MILL_3PLUS2_INDEXED,
        tool_id="T1",
        params={
            "feature_type": "drill",
            "plane_origin": origin,
            "plane_normal": normal,
            "hole_depth": depth,
        },
    )
    setup = SetupSpec(
        id="setup_1",
        name="Setup 1",
        machine_key="haas_umc750_5axis",
        stock=StockSpec(kind=StockKind.BOX, width_mm=80.0, height_mm=40.0, length_mm=40.0),
        operations=[op],
    )
    return ProjectSpec(
        name="hole_clearance_test",
        machine_key="haas_umc750_5axis",
        tools=[tool],
        setups=[setup],
    )


def test_filter_drops_hole_blocked_by_flange() -> None:
    """A side hole whose +normal approach hits a solid wall ahead of entry must be filtered out."""
    body = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 30.0).Shape()
    flange = BRepPrimAPI_MakeBox(gp_Pnt(-45.0, -20.0, 0.0), 10.0, 40.0, 30.0).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-20.0, 0.0, 15.0), gp_Dir(1.0, 0.0, 0.0)), 4.0, 15.0).Shape()
    part = BRepAlgoAPI_Fuse(BRepAlgoAPI_Cut(body, bore).Shape(), flange).Shape()

    proj = _make_project(origin=[-20.0, 0.0, 15.0], normal=[-1.0, 0.0, 0.0], depth=15.0)
    _filter_occluded_3plus2_holes(proj, part)
    assert len(proj.setups[0].operations) == 0


def test_filter_drops_hole_obstructed_inside_bore() -> None:
    """A bore containing an internal rod/core intersecting the drill axis must be filtered out."""
    body = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 30.0).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-20.0, 0.0, 15.0), gp_Dir(1.0, 0.0, 0.0)), 5.0, 20.0).Shape()
    rod = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-15.0, 0.0, 15.0), gp_Dir(1.0, 0.0, 0.0)), 2.0, 15.0).Shape()
    part = BRepAlgoAPI_Fuse(BRepAlgoAPI_Cut(body, bore).Shape(), rod).Shape()

    proj = _make_project(origin=[-20.0, 0.0, 15.0], normal=[-1.0, 0.0, 0.0], depth=20.0)
    _filter_occluded_3plus2_holes(proj, part)
    assert len(proj.setups[0].operations) == 0


def test_filter_drops_solid_core_false_hole() -> None:
    """A hole whose center 0.5 mm past entry lies inside solid material must be filtered out."""
    body = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 30.0).Shape()
    proj = _make_project(origin=[-20.0, 0.0, 15.0], normal=[-1.0, 0.0, 0.0], depth=10.0)
    _filter_occluded_3plus2_holes(proj, body)
    assert len(proj.setups[0].operations) == 0


def test_filter_keeps_clear_open_side_hole() -> None:
    """An unobstructed side hole with open approach and clear bore must be kept."""
    body = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 30.0).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-20.0, 0.0, 15.0), gp_Dir(1.0, 0.0, 0.0)), 4.0, 15.0).Shape()
    part = BRepAlgoAPI_Cut(body, bore).Shape()

    proj = _make_project(origin=[-20.0, 0.0, 15.0], normal=[-1.0, 0.0, 0.0], depth=15.0)
    _filter_occluded_3plus2_holes(proj, part)
    assert len(proj.setups[0].operations) == 1
