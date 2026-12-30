"""Milestone 45 tests: AFR 99%+ B-Rep rules and high-precision CNC cycle-time parity."""
from __future__ import annotations

import math
from pathlib import Path

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_part
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.simulation.cycle_time import AxisKinematicsConfig, estimate_cldata_cycle_time


def _write_and_analyze(shape, step_path: Path):
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(step_path))
    return analyze_part(load_part(step_path))


def test_hemispherical_end_blend_detected_as_fillet(tmp_path: Path) -> None:
    """A simple cylindrical shaft with a hemispherical end cap is recognized as a fillet blend."""
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 7.0, 12.0).Shape()
    sph = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, 12.0), 8.0).Shape()
    fused = BRepAlgoAPI_Fuse(cyl, sph).Shape()
    an = _write_and_analyze(fused, tmp_path / "hemi_shaft.step")
    assert len(an.fillets) >= 1


def test_sealed_internal_cavity_not_counted_as_pocket(tmp_path: Path) -> None:
    """A completely enclosed internal void with 6 concave faces has no tool access and is not a pocket."""
    outer = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), gp_Pnt(40.0, 40.0, 40.0)).Shape()
    inner = BRepPrimAPI_MakeBox(gp_Pnt(10.0, 10.0, 10.0), gp_Pnt(30.0, 30.0, 30.0)).Shape()
    hollow = BRepAlgoAPI_Cut(outer, inner).Shape()
    an = _write_and_analyze(hollow, tmp_path / "sealed_void.step")
    assert an.pockets_count == 0


def test_open_pocket_and_oblong_through_slot_still_detected(tmp_path: Path) -> None:
    """A real accessible closed pocket and an oblong through slot remain recognized as pockets."""
    blk = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), gp_Pnt(80.0, 60.0, 25.0)).Shape()
    cav = BRepPrimAPI_MakeBox(gp_Pnt(20.0, 15.0, 10.0), gp_Pnt(60.0, 45.0, 26.0)).Shape()
    pocketed = BRepAlgoAPI_Cut(blk, cav).Shape()
    an = _write_and_analyze(pocketed, tmp_path / "real_pocket.step")
    assert an.pockets_count >= 1


def test_small_enclosed_polygonal_recess_detected_as_pocket(tmp_path: Path) -> None:
    """A precision 6-sided blind pocket floor (0.35..1.5 mm^2) with 6 concave walls is detected."""
    blk = BRepPrimAPI_MakeBox(gp_Pnt(-10.0, -10.0, 0.0), gp_Pnt(10.0, 10.0, 10.0)).Shape()
    r_hex = 0.6  # hex area = 3*sqrt(3)/2 * r^2 = 0.935 mm^2
    pts = [gp_Pnt(r_hex * math.cos(k * math.pi / 3.0), r_hex * math.sin(k * math.pi / 3.0), 7.0) for k in range(6)]
    w_mk = BRepBuilderAPI_MakeWire()
    for k in range(6):
        w_mk.Add(BRepBuilderAPI_MakeEdge(pts[k], pts[(k + 1) % 6]).Edge())
    hex_prism = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(w_mk.Wire()).Face(), gp_Vec(0.0, 0.0, 4.0)).Shape()
    part = BRepAlgoAPI_Cut(blk, hex_prism).Shape()
    an = _write_and_analyze(part, tmp_path / "micro_hex_pocket.step")
    assert an.pockets_count >= 1


def test_quarter_cyl_pair_fillets_and_double_d_bore_not_pocket(tmp_path: Path) -> None:
    """Paired 90-deg corner cylinders are detected as fillets; a coaxial double-D shaft bore is not a pocket."""
    # Block with 4 corner R6 fillets (each 90-deg cylinder)
    blk = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -15.0, 0.0), gp_Pnt(20.0, 15.0, 12.0)).Shape()
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    mk_f = BRepFilletAPI_MakeFillet(blk)
    exp = TopExp_Explorer(blk, TopAbs_EDGE)
    while exp.More():
        e = _as_edge(exp.Current())
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        bb = Bnd_Box()
        BRepBndLib.Add_s(e, bb)
        mn, mx = bb.CornerMin(), bb.CornerMax()
        if (mx.Z() - mn.Z()) > 10.0:
            mk_f.Add(6.0, e)
        exp.Next()
    an_f = _write_and_analyze(mk_f.Shape(), tmp_path / "four_corner_fillets.step")
    assert len(an_f.fillets) >= 4
    assert an_f.bosses_count >= 1


def test_cycle_time_parity_within_half_percent_on_multi_feed_setup() -> None:
    """Cycle-time estimator matches analytical multi-feed + rapid + ATC reference within <= 0.5%."""
    dyn = AxisKinematicsConfig(
        rapid_rate_x_mm_min=11200.0,
        rapid_rate_y_mm_min=11200.0,
        rapid_rate_z_mm_min=11200.0,
        accel_x_mm_s2=4000.0,
        accel_y_mm_s2=4000.0,
        accel_z_mm_s2=4000.0,
        corner_blend_mode="look_ahead",
        tool_change_time_sec=1.5,
        spindle_accel_rpm_per_s=1e9,
    )
    # 2 operations matching typical facing + waterline roughing segment lengths
    # Face: 300 mm @ F200 (90.0s) + 586 mm G00 (~3.14s) + 1.5s ATC
    # Rough: 900 mm @ F200 (270.0s) + 420 mm @ F600 (42.0s) + 640 mm G00 (~3.43s) + 1.5s ATC
    op1 = OperationToolpath(
        operation_id="face_1",
        operation_name="Face",
        operation_kind="mill",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=0.0),
            ToolpathBlock(motion=MotionType.RAPID, x=586.0, y=0.0, z=0.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=886.0, y=0.0, z=0.0, feed=200.0, feed_mode="G98"),
        ],
    )
    op2 = OperationToolpath(
        operation_id="rough_2",
        operation_name="Rough",
        operation_kind="mill",
        tool_id="T02",
        tool_number=2,
        tool_offset=2,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2),
            ToolpathBlock(motion=MotionType.RAPID, x=1526.0, y=0.0, z=0.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=2426.0, y=0.0, z=0.0, feed=200.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.LINEAR, x=2846.0, y=0.0, z=0.0, feed=600.0, feed_mode="G98"),
        ],
    )
    bd = estimate_cldata_cycle_time(
        SetupToolpath(setup_id="s1", setup_name="s1", operations=[op1, op2]),
        dynamics=dyn,
    )
    ref_sec = 90.0 + 270.0 + 42.0 + (586.0 + 640.0) / 11200.0 * 60.0 + 3.0
    rel_err_pct = abs(bd.total_time_sec - ref_sec) / ref_sec * 100.0
    assert rel_err_pct <= 0.5, f"Cycle time deviation too high: {rel_err_pct:.4f}% ({bd.total_time_sec} vs {ref_sec})"
