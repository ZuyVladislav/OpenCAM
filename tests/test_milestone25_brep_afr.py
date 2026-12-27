"""Regression tests for B-Rep volume fallback, empty STEP guard, and regular hex AFR."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from opencam.geometry import analyzer
from opencam.geometry.loader import load_step

try:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    HAS_OCP = True
except Exception:
    HAS_OCP = False


def _write_step(shape, path: Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(path))
    assert status == 1


@pytest.mark.skipif(not HAS_OCP, reason="OCP required")
def test_empty_step_raises_value_error(tmp_path: Path) -> None:
    empty_step = tmp_path / "empty.stp"
    empty_step.write_text(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('Empty'),'2;1');\n"
        "FILE_NAME('empty.stp','2026-01-01',(''),(''),'','','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#1=PRODUCT_DEFINITION_CONTEXT('part definition',#2,'design');\n"
        "#2=APPLICATION_CONTEXT('automotive design');\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no geometric entities"):
        load_step(empty_step)


@pytest.mark.skipif(not HAS_OCP, reason="OCP required")
def test_brep_volume_positive_for_solid_box(tmp_path: Path) -> None:
    step_path = tmp_path / "box.stp"
    box = BRepPrimAPI_MakeBox(20.0, 30.0, 10.0).Shape()
    _write_step(box, step_path)
    loaded = load_step(step_path)
    assert loaded.volume_mm3 == pytest.approx(6000.0, rel=1e-2)


@pytest.mark.skipif(not HAS_OCP, reason="OCP required")
def test_hex_afr_accepts_regular_hexagon_and_rejects_irregular(tmp_path: Path) -> None:
    # 1. Regular hexagon centered at Z axis -> should detect 1 hex & rotational=True
    reg_path = tmp_path / "reg_hex.stp"
    poly = BRepBuilderAPI_MakePolygon()
    r = 12.0
    for i in range(6):
        ang = math.radians(i * 60.0)
        poly.Add(gp_Pnt(r * math.cos(ang), r * math.sin(ang), 0.0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    hex_solid = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, 15.0)).Shape()
    _write_step(hex_solid, reg_path)
    loaded_reg = load_step(reg_path)
    analysis_reg = analyzer.analyze_part(loaded_reg)
    assert len(analysis_reg.hex_features) == 1
    assert analysis_reg.is_rotational is True

    # 2. Irregular 6-sided polygon (not 60-degree spacing) -> should NOT detect a hex
    irr_path = tmp_path / "irreg_6.stp"
    poly2 = BRepBuilderAPI_MakePolygon()
    angles = [0.0, 35.0, 110.0, 180.0, 215.0, 290.0]
    for a in angles:
        ang = math.radians(a)
        poly2.Add(gp_Pnt(15.0 * math.cos(ang), 15.0 * math.sin(ang), 0.0))
    poly2.Close()
    face2 = BRepBuilderAPI_MakeFace(poly2.Wire()).Face()
    irr_solid = BRepPrimAPI_MakePrism(face2, gp_Vec(0.0, 0.0, 15.0)).Shape()
    _write_step(irr_solid, irr_path)
    loaded_irr = load_step(irr_path)
    analysis_irr = analyzer.analyze_part(loaded_irr)
    assert len(analysis_irr.hex_features) == 0
    assert analysis_irr.is_rotational is False
