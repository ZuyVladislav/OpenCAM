"""Unit tests for Milestone 28 AFR parity improvements (planar chamfers, arc fillets, span filter)."""
from __future__ import annotations

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from opencam.geometry.analyzer import (
    DetectedChamfer,
    DetectedFillet,
    _detect_tilted_baxis_features,
    _extract_chamfers,
    _extract_planar_chamfers,
    analyze_part,
)


def test_detected_models_preserve_defaults() -> None:
    f = DetectedFillet(
        radius=2.0,
        z_center=0.0,
        r_center=10.0,
        z_start=-2.0,
        z_end=0.0,
        r_start=8.0,
        r_end=10.0,
    )
    assert f.is_axial_z is True
    assert f.source_kind == "torus"

    c = DetectedChamfer(
        diameter_outer=20.0,
        diameter_inner=18.0,
        z_start=0.0,
        z_end=1.0,
        angle_deg=45.0,
        width=1.0,
    )
    assert c.is_planar is False
    assert _extract_chamfers([]) == []


def test_planar_chamfers_and_cylindrical_edge_fillets_detected(tmp_path) -> None:
    # Build a 40x12x8 prismatic block with 0.5 mm 45-deg bevels on the two long top edges
    # and a 2.0 mm fillet on one long bottom edge.
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    from opencam.geometry.loader import load_step

    box = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -6.0, 0.0), gp_Pnt(20.0, 6.0, 8.0)).Shape()
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge

    mk_ch = BRepFilletAPI_MakeChamfer(box)
    exp = TopExp_Explorer(box, TopAbs_EDGE)
    seen_ch: list = []
    while exp.More():
        e = _as_edge(exp.Current())
        if not any(e.IsSame(prev) for prev in seen_ch):
            bb = Bnd_Box()
            BRepBndLib.Add_s(e, bb)
            mn, mx = bb.CornerMin(), bb.CornerMax()
            if (mx.X() - mn.X()) > 35.0 and abs(mn.Z() - 8.0) < 0.01 and abs(mx.Z() - 8.0) < 0.01:
                mk_ch.Add(0.5, e)
                seen_ch.append(e)
        exp.Next()
    assert len(seen_ch) == 2
    shape_ch = mk_ch.Shape()

    planar = _extract_planar_chamfers(shape_ch)
    assert len(planar) == 2
    assert all(ch.is_planar for ch in planar)
    assert all(not ch.is_internal for ch in planar)
    assert all(35.0 <= ch.angle_deg <= 55.0 for ch in planar)

    # Also test fillet detection on one long bottom edge
    mk_fil = BRepFilletAPI_MakeFillet(shape_ch)
    exp2 = TopExp_Explorer(shape_ch, TopAbs_EDGE)
    added_fil = False
    while exp2.More():
        e = _as_edge(exp2.Current())
        bb = Bnd_Box()
        BRepBndLib.Add_s(e, bb)
        mn, mx = bb.CornerMin(), bb.CornerMax()
        if (mx.X() - mn.X()) > 35.0 and abs(mn.Z()) < 0.01 and abs(mx.Z()) < 0.01 and mn.Y() < -5.0:
            mk_fil.Add(2.0, e)
            added_fil = True
            break
        exp2.Next()
    assert added_fil
    shape_final = mk_fil.Shape()

    step_file = tmp_path / "chamfer_fillet_block.step"
    writer = STEPControl_Writer()
    writer.Transfer(shape_final, STEPControl_AsIs)
    writer.Write(str(step_file))

    lp = load_step(step_file)
    an = analyze_part(lp)
    assert any(ch.is_planar for ch in an.chamfers)
    assert any(f.source_kind == "cyl_arc" and abs(f.radius - 2.0) < 0.1 for f in an.fillets)
    # 90-degree fillet must NOT be reported as a tilted hole
    assert len(an.tilted_holes) == 0


def test_partial_arc_does_not_create_false_tilted_hole() -> None:
    # Single flat face with no holes; helper must return empty
    poly = BRepBuilderAPI_MakePolygon(
        gp_Pnt(0, 0, 0), gp_Pnt(10, 0, 0), gp_Pnt(10, 10, 0), gp_Pnt(0, 10, 0), True
    )
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    th, tp = _detect_tilted_baxis_features(face, max_outer_radius=10.0)
    assert th == []
    assert tp == []
