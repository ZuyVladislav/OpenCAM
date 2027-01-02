"""Milestone OC-M68 tests: full pure-Rust `openbrep` CAD, 3D Booleans, Fillets/Chamfers,
STEP AP214 Writer, Hole Capping, STEP Doctor & 1-to-1 OpenCASCADE (OCP) parity + round-trip."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from opencam.geometry.loader import HAS_OCP
from opencam.geometry.openbrep_rust import (
    HAS_OPENBREP_CAD,
    boolean_cut_openbrep,
    boolean_intersect_openbrep,
    boolean_union_openbrep,
    cap_holes_openbrep,
    chamfer_edges_openbrep,
    compound_openbrep,
    create_sketch_openbrep,
    diagnose_step_openbrep,
    export_step_openbrep,
    extrude_openbrep,
    fillet_edges_openbrep,
    heal_step_openbrep,
    load_step_openbrep,
    make_box_openbrep,
    make_cone_openbrep,
    make_cylinder_openbrep,
    make_sphere_openbrep,
    make_torus_openbrep,
    openbrep_backend_info,
    recognize_step_features_openbrep,
    revolve_openbrep,
    solid_to_loaded_part_openbrep,
)

pytestmark = pytest.mark.skipif(
    not HAS_OPENBREP_CAD,
    reason="native Rust openbrep module with Stage 2/3 CAD exports not built",
)


def _ocp_volume_and_bbox(shape: object) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    vp = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, vp)
    box = Bnd_Box()
    add_opt = getattr(BRepBndLib, "AddOptimal_s", None)
    if add_opt is not None:
        add_opt(shape, box, True, False)
    else:
        BRepBndLib.Add_s(shape, box)
    p0, p1 = box.CornerMin(), box.CornerMax()
    return (
        abs(float(vp.Mass())),
        (float(p0.X()), float(p0.Y()), float(p0.Z())),
        (float(p1.X()), float(p1.Y()), float(p1.Z())),
    )


def _ocp_read_step(path: Path) -> object:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    assert reader.TransferRoots() >= 1
    shape = reader.OneShape()
    assert shape is not None and not shape.IsNull()
    return shape


def _assert_step_roundtrip_ocp_and_openbrep(
    solid: object,
    tmp_path: Path,
    name: str,
    *,
    vol_rel_tol: float = 0.005,
    bbox_abs_tol: float = 0.05,
) -> tuple[float, float]:
    """Export `solid` via pure-Rust STEP AP214 writer and verify round-trip in BOTH OCP and openbrep."""
    step_path = tmp_path / f"{name}.step"
    step_text = export_step_openbrep(solid, step_path, part_name=name)
    assert step_text.startswith("ISO-10303-21;")
    assert step_text.strip().endswith("END-ISO-10303-21;")

    rust_vol = float(solid.volume_mm3)
    rust_bmin = list(solid.bbox_min)
    rust_bmax = list(solid.bbox_max)

    # 1. Re-open with pure-Rust openbrep
    reloaded = load_step_openbrep(step_path, linear_deflection=0.05)
    assert reloaded.volume_mm3 > 0.0
    assert reloaded.volume_mm3 == pytest.approx(rust_vol, rel=max(vol_rel_tol * 2.5, 0.02))

    # 2. Re-open with live OpenCASCADE (OCP) when installed
    ocp_vol = rust_vol
    if HAS_OCP:
        ocp_shape = _ocp_read_step(step_path)
        ocp_vol, ocp_bmin, ocp_bmax = _ocp_volume_and_bbox(ocp_shape)
        assert ocp_vol == pytest.approx(rust_vol, rel=vol_rel_tol), (
            f"{name}: STEP round-trip volume mismatch rust={rust_vol:.3f} vs ocp={ocp_vol:.3f}"
        )
        for ax in range(3):
            assert abs(ocp_bmin[ax] - rust_bmin[ax]) <= bbox_abs_tol, (
                f"{name}: bbox_min[{ax}] mismatch rust={rust_bmin} vs ocp={ocp_bmin}"
            )
            assert abs(ocp_bmax[ax] - rust_bmax[ax]) <= bbox_abs_tol, (
                f"{name}: bbox_max[{ax}] mismatch rust={rust_bmax} vs ocp={ocp_bmax}"
            )
    return rust_vol, ocp_vol


# =============================================================================
# 1. All 6 Analytical Primitives + Arbitrary Placement + STEP AP214 Round-Trip
# =============================================================================


def test_primitives_ocp_parity_and_step_roundtrip(tmp_path: Path) -> None:
    box = make_box_openbrep(40.0, 25.0, 15.0, origin=[5.0, -3.0, 2.0])
    cyl = make_cylinder_openbrep(12.0, 35.0, origin=[0.0, 0.0, 0.0], axis=[0.0, 1.0, 0.0])
    cone = make_cone_openbrep(14.0, 0.0, 24.0)
    frustum = make_cone_openbrep(14.0, 6.0, 22.0)
    sphere = make_sphere_openbrep(15.0, origin=[10.0, 0.0, 0.0])
    torus = make_torus_openbrep(24.0, 5.0)

    expected = [
        ("box", box, 40.0 * 25.0 * 15.0),
        ("cylinder", cyl, math.pi * 12.0**2 * 35.0),
        ("cone", cone, (math.pi * 24.0 / 3.0) * 14.0**2),
        ("frustum", frustum, (math.pi * 22.0 / 3.0) * (14.0**2 + 14.0 * 6.0 + 6.0**2)),
        ("sphere", sphere, (4.0 / 3.0) * math.pi * 15.0**3),
        ("torus", torus, 2.0 * math.pi**2 * 24.0 * 5.0**2),
    ]

    for name, solid, exp_vol in expected:
        assert solid.is_watertight, f"{name} must be watertight"
        assert solid.volume_mm3 == pytest.approx(exp_vol, rel=1e-4), f"{name} exact volume"
        _assert_step_roundtrip_ocp_and_openbrep(solid, tmp_path, name, vol_rel_tol=0.005)


# =============================================================================
# 2. Sketch2D (Holes, Slots, Polygons, 2D Fillets/Chamfers) + Extrude + Revolve
# =============================================================================


def test_sketch2d_extrude_revolve_transforms_and_compound(tmp_path: Path) -> None:
    # 1. Extrude filleted plate with circular hole + stadium slot + validation
    sk = create_sketch_openbrep("XY", 0.0)
    sk.set_outer_rect(0.0, 0.0, 100.0, 60.0, corner_fillet=8.0)
    sk.add_hole_circle(-22.0, 0.0, 6.0)
    sk.add_hole_slot(18.0, 0.0, 26.0, 10.0)
    assert sk.validate() is True

    plate = extrude_openbrep(sk, 16.0)
    assert plate.is_watertight
    exp_area = 100.0 * 60.0 - (4.0 - math.pi) * 64.0 - math.pi * 36.0 - (16.0 * 10.0 + math.pi * 25.0)
    assert plate.volume_mm3 == pytest.approx(exp_area * 16.0, rel=1e-3)
    _assert_step_roundtrip_ocp_and_openbrep(plate, tmp_path, "extrude_plate_holes", vol_rel_tol=0.005)

    # Symmetric extrude of chamfered polygon
    sk_hex = create_sketch_openbrep("XY", 0.0)
    sk_hex.set_outer_polygon(0.0, 0.0, 20.0, 6)
    sk_hex.chamfer_outer_vertex(0, 2.0)
    hex_solid = extrude_openbrep(sk_hex, 12.0, symmetric=True)
    assert hex_solid.bbox_min[2] == pytest.approx(-6.0, abs=1e-3)
    assert hex_solid.bbox_max[2] == pytest.approx(6.0, abs=1e-3)
    assert hex_solid.is_watertight

    # Self-intersecting bowtie polyline MUST fail validation
    sk_bad = create_sketch_openbrep("XY", 0.0)
    sk_bad.set_outer_polyline([[0.0, 0.0], [20.0, 20.0], [20.0, 0.0], [0.0, 20.0]])
    with pytest.raises(ValueError, match="self-intersecting"):
        sk_bad.validate()

    # 2. Stepped shaft & flange Revolve (360 deg + partial 180 deg)
    shaft = revolve_openbrep(
        [[0.0, 0.0], [24.0, 0.0], [24.0, 14.0], [15.0, 14.0], [15.0, 48.0], [12.0, 51.0], [0.0, 51.0]],
        angle_deg=360.0,
    )
    assert shaft.is_watertight
    exp_shaft = (
        math.pi * 24.0**2 * 14.0
        + math.pi * 15.0**2 * 34.0
        + (math.pi * 3.0 / 3.0) * (15.0**2 + 15.0 * 12.0 + 12.0**2)
    )
    assert shaft.volume_mm3 == pytest.approx(exp_shaft, rel=1e-3)
    _assert_step_roundtrip_ocp_and_openbrep(shaft, tmp_path, "revolve_stepped_shaft", vol_rel_tol=0.005)

    half_ring = revolve_openbrep([[10.0, 0.0], [20.0, 0.0], [20.0, 12.0], [10.0, 12.0]], angle_deg=180.0)
    exp_half = 0.5 * math.pi * (20.0**2 - 10.0**2) * 12.0
    assert half_ring.volume_mm3 == pytest.approx(exp_half, rel=1e-3)
    assert half_ring.is_watertight

    # 3. Transforms (translate, rotate, mirror, scale) + compound
    b1 = make_box_openbrep(20.0, 10.0, 10.0)
    b2 = b1.translate(40.0, 0.0, 0.0).rotate([40.0, 0.0, 0.0], [0.0, 0.0, 1.0], 90.0)
    assert b2.volume_mm3 == pytest.approx(2000.0, rel=1e-3)
    b_mir = b1.mirror([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert b_mir.bbox_min[0] == pytest.approx(-20.0, abs=1e-3)
    assert b_mir.volume_mm3 == pytest.approx(2000.0, rel=1e-3)
    b_scaled = b1.scale(2.0)
    assert b_scaled.volume_mm3 == pytest.approx(16000.0, rel=1e-3)

    asm = compound_openbrep([b1, b2], "TwoBlockCompound")
    assert asm.volume_mm3 == pytest.approx(4000.0, rel=1e-3)
    _assert_step_roundtrip_ocp_and_openbrep(asm, tmp_path, "compound_two_blocks", vol_rel_tol=0.005)


# =============================================================================
# 3. 3D Booleans (Union, Cut, Intersect + Steinmetz Solid) vs OpenCASCADE
# =============================================================================


@pytest.mark.skipif(not HAS_OCP, reason="cadquery-ocp required for 1-to-1 Boolean oracle parity")
def test_booleans_one_to_one_against_ocp_and_steinmetz(tmp_path: Path) -> None:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    # Case A: Box - Through Hole & Box - Blind Hole (exact analytical B-Rep fast-path <= 0.05%)
    r_box = make_box_openbrep(60.0, 40.0, 20.0)
    r_through_cyl = make_cylinder_openbrep(6.0, 30.0, origin=[30.0, 20.0, -5.0])
    r_cut_through = boolean_cut_openbrep(r_box, r_through_cyl)

    o_box = BRepPrimAPI_MakeBox(60.0, 40.0, 20.0).Shape()
    o_through_cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 20, -5), gp_Dir(0, 0, 1)), 6.0, 30.0).Shape()
    o_cut_through = BRepAlgoAPI_Cut(o_box, o_through_cyl).Shape()
    o_vol_th, _, _ = _ocp_volume_and_bbox(o_cut_through)
    assert r_cut_through.volume_mm3 == pytest.approx(o_vol_th, rel=0.0005)
    assert r_cut_through.is_watertight
    _assert_step_roundtrip_ocp_and_openbrep(r_cut_through, tmp_path, "bool_cut_through", vol_rel_tol=0.002)

    r_blind_cyl = make_cylinder_openbrep(5.0, 14.0, origin=[30.0, 20.0, 8.0])
    r_cut_blind = boolean_cut_openbrep(r_box, r_blind_cyl)
    o_blind_cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(30, 20, 8), gp_Dir(0, 0, 1)), 5.0, 14.0).Shape()
    o_cut_blind = BRepAlgoAPI_Cut(o_box, o_blind_cyl).Shape()
    o_vol_bl, _, _ = _ocp_volume_and_bbox(o_cut_blind)
    assert r_cut_blind.volume_mm3 == pytest.approx(o_vol_bl, rel=0.005)
    _assert_step_roundtrip_ocp_and_openbrep(r_cut_blind, tmp_path, "bool_cut_blind", vol_rel_tol=0.005)

    # Case B: Union / Cut / Intersect of shifted overlapping boxes
    ra = make_box_openbrep(24.0, 24.0, 24.0)
    rb = make_box_openbrep(24.0, 24.0, 24.0, origin=[12.0, 12.0, 12.0])
    oa = BRepPrimAPI_MakeBox(24.0, 24.0, 24.0).Shape()
    ob = BRepPrimAPI_MakeBox(gp_Pnt(12, 12, 12), 24.0, 24.0, 24.0).Shape()

    for label, r_res, o_res in [
        ("union_boxes", boolean_union_openbrep(ra, rb), BRepAlgoAPI_Fuse(oa, ob).Shape()),
        ("cut_boxes", boolean_cut_openbrep(ra, rb), BRepAlgoAPI_Cut(oa, ob).Shape()),
        ("intersect_boxes", boolean_intersect_openbrep(ra, rb), BRepAlgoAPI_Common(oa, ob).Shape()),
    ]:
        ov, _, _ = _ocp_volume_and_bbox(o_res)
        assert r_res.is_watertight, f"{label} must be watertight"
        assert r_res.volume_mm3 == pytest.approx(ov, rel=0.005), f"{label} vol mismatch"
        _assert_step_roundtrip_ocp_and_openbrep(r_res, tmp_path, label, vol_rel_tol=0.005)

    # Case C: Steinmetz solid — intersection of two perpendicular cylinders (R=10) -> (16/3)*R^3!
    r_cz = make_cylinder_openbrep(10.0, 40.0, origin=[0.0, 0.0, -20.0], axis=[0.0, 0.0, 1.0])
    r_cx = make_cylinder_openbrep(10.0, 40.0, origin=[-20.0, 0.0, 0.0], axis=[1.0, 0.0, 0.0])
    r_stein = boolean_intersect_openbrep(r_cz, r_cx)

    o_cz = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -20), gp_Dir(0, 0, 1)), 10.0, 40.0).Shape()
    o_cx = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-20, 0, 0), gp_Dir(1, 0, 0)), 10.0, 40.0).Shape()
    o_stein = BRepAlgoAPI_Common(o_cz, o_cx).Shape()
    o_stein_vol, _, _ = _ocp_volume_and_bbox(o_stein)

    assert r_stein.is_watertight
    assert r_stein.volume_mm3 == pytest.approx(o_stein_vol, rel=0.005), (
        f"Steinmetz rust={r_stein.volume_mm3:.2f} vs ocp={o_stein_vol:.2f}"
    )
    _assert_step_roundtrip_ocp_and_openbrep(r_stein, tmp_path, "steinmetz_solid", vol_rel_tol=0.005)

    # Case D: Rounded pocket cut into a rectangular block
    sk_pock = create_sketch_openbrep("XY", 8.0)
    sk_pock.set_outer_rect(30.0, 20.0, 34.0, 22.0, corner_fillet=4.0)
    pock_tool = extrude_openbrep(sk_pock, 16.0)
    pocketed = boolean_cut_openbrep(r_box, pock_tool)
    exp_pock_vol = 60.0 * 40.0 * 20.0 - (34.0 * 22.0 - (4.0 - math.pi) * 16.0) * 12.0
    assert pocketed.is_watertight
    assert pocketed.volume_mm3 == pytest.approx(exp_pock_vol, rel=0.005)
    _assert_step_roundtrip_ocp_and_openbrep(pocketed, tmp_path, "pocketed_rounded_block", vol_rel_tol=0.005)


# =============================================================================
# 4. 3D Chamfer & Fillet vs OpenCASCADE BRepFilletAPI_MakeChamfer / MakeFillet
# =============================================================================


@pytest.mark.skipif(not HAS_OCP, reason="cadquery-ocp required for 1-to-1 Fillet/Chamfer oracle parity")
def test_chamfer_and_fillet_one_to_one_against_ocp(tmp_path: Path) -> None:
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    edge_cast = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge

    def _all_edges(sh: object) -> list[object]:
        out = []
        exp = TopExp_Explorer(sh, TopAbs_EDGE)
        while exp.More():
            out.append(edge_cast(exp.Current()))
            exp.Next()
        return out

    # 1. Box all-edge fillet (R=3) vs OCP BRepFilletAPI_MakeFillet
    r_box = make_box_openbrep(40.0, 30.0, 20.0)
    r_fil_all = fillet_edges_openbrep(r_box, 3.0, edge_filter="all")
    o_box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    mk_f = BRepFilletAPI_MakeFillet(o_box)
    for e in _all_edges(o_box):
        mk_f.Add(3.0, e)
    mk_f.Build()
    o_fil_vol, _, _ = _ocp_volume_and_bbox(mk_f.Shape())
    assert r_fil_all.is_watertight
    assert r_fil_all.volume_mm3 == pytest.approx(o_fil_vol, rel=0.01)
    _assert_step_roundtrip_ocp_and_openbrep(r_fil_all, tmp_path, "fillet_box_all", vol_rel_tol=0.005)

    # 2. Box top-edge chamfer (d=2) vs OCP BRepFilletAPI_MakeChamfer
    r_ch_top = chamfer_edges_openbrep(r_box, 2.0, edge_filter="top")
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    mk_c = BRepFilletAPI_MakeChamfer(o_box)
    for e in _all_edges(o_box):
        c = BRepAdaptor_Curve(e)
        p0, p1 = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
        if abs(p0.Z() - 20.0) < 0.1 and abs(p1.Z() - 20.0) < 0.1:
            mk_c.Add(2.0, e)
    mk_c.Build()
    o_ch_vol, _, _ = _ocp_volume_and_bbox(mk_c.Shape())
    assert r_ch_top.is_watertight
    assert r_ch_top.volume_mm3 == pytest.approx(o_ch_vol, rel=0.01)
    _assert_step_roundtrip_ocp_and_openbrep(r_ch_top, tmp_path, "chamfer_box_top", vol_rel_tol=0.005)

    # 3. Cylinder top chamfer (d=2) & top toroidal fillet (R=3) vs OCP
    r_cyl = make_cylinder_openbrep(15.0, 40.0)
    r_cyl_ch = chamfer_edges_openbrep(r_cyl, 2.0, edge_filter="top")
    r_cyl_fil = fillet_edges_openbrep(r_cyl, 3.0, edge_filter="top")

    o_cyl = BRepPrimAPI_MakeCylinder(15.0, 40.0).Shape()
    top_cyl_edges = [
        e
        for e in _all_edges(o_cyl)
        if abs(BRepAdaptor_Curve(e).Value(BRepAdaptor_Curve(e).FirstParameter()).Z() - 40.0) < 0.1
        and abs(BRepAdaptor_Curve(e).Value(BRepAdaptor_Curve(e).LastParameter()).Z() - 40.0) < 0.1
    ]
    mk_cc = BRepFilletAPI_MakeChamfer(o_cyl)
    for e in top_cyl_edges:
        mk_cc.Add(2.0, e)
    mk_cc.Build()
    o_cyl_ch_vol, _, _ = _ocp_volume_and_bbox(mk_cc.Shape())
    assert r_cyl_ch.volume_mm3 == pytest.approx(o_cyl_ch_vol, rel=0.01)
    _assert_step_roundtrip_ocp_and_openbrep(r_cyl_ch, tmp_path, "chamfer_cyl_top", vol_rel_tol=0.005)

    mk_cf = BRepFilletAPI_MakeFillet(o_cyl)
    for e in top_cyl_edges:
        mk_cf.Add(3.0, e)
    mk_cf.Build()
    o_cyl_fil_vol, _, _ = _ocp_volume_and_bbox(mk_cf.Shape())
    assert r_cyl_fil.volume_mm3 == pytest.approx(o_cyl_fil_vol, rel=0.01)
    _assert_step_roundtrip_ocp_and_openbrep(r_cyl_fil, tmp_path, "fillet_cyl_top", vol_rel_tol=0.005)

    # 4. Degeneracy protection: oversized radius / chamfer MUST raise ValueError
    with pytest.raises(ValueError, match="exceeds"):
        fillet_edges_openbrep(r_box, 18.0, edge_filter="all")
    with pytest.raises(ValueError, match="exceeds"):
        chamfer_edges_openbrep(r_cyl, 18.0, edge_filter="top")


# =============================================================================
# 5. Hole Capping, STEP Doctor & Full End-to-End Pure-Rust Pipeline (No OCP!)
# =============================================================================


def test_hole_cap_step_doctor_and_end_to_end_rust_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCAM_REQUIRE_OPENBREP", "1")
    monkeypatch.delenv("OPENCAM_BREP_BACKEND", raising=False)
    info = openbrep_backend_info()
    assert info["has_openbrep_cad"] is True
    assert info["active_backend"] == "openbrep"

    # Full CAD -> Boolean -> Cap Holes -> Export STEP -> Load -> Tessellate -> AFR strictly on Rust!
    plate = make_box_openbrep(100.0, 70.0, 20.0)
    hole1 = make_cylinder_openbrep(6.0, 30.0, origin=[30.0, 35.0, -5.0])
    hole2 = make_cylinder_openbrep(5.0, 14.0, origin=[70.0, 35.0, 10.0])
    drilled = boolean_cut_openbrep(boolean_cut_openbrep(plate, hole1), hole2)

    # Direct in-memory LoadedPart conversion without OCP
    loaded_mem = solid_to_loaded_part_openbrep(drilled, name="drilled_plate.step")
    assert loaded_mem.volume_mm3 == pytest.approx(drilled.volume_mm3, rel=0.01)

    # AFR recognizes both through & blind holes
    afr_drilled = drilled.recognize_features(0.08)
    assert len(afr_drilled["holes"]) == 2
    assert any(h["is_through"] for h in afr_drilled["holes"])
    assert any(not h["is_through"] for h in afr_drilled["holes"])

    # Technological hole caps for 3X/5X surface milling
    cap_res = cap_holes_openbrep(drilled, max_diameter_mm=20.0, cap_thickness_mm=0.6)
    assert cap_res["holes_detected"] == 2
    assert cap_res["holes_capped"] == 2
    assert len(cap_res["caps"]) == 2
    capped_step = tmp_path / "drilled_capped.step"
    capped_step.write_bytes(cap_res["capped_step_bytes"])
    if HAS_OCP:
        ocp_capped = _ocp_read_step(capped_step)
        ov, _, _ = _ocp_volume_and_bbox(ocp_capped)
        assert ov > drilled.volume_mm3

    # Pure-Rust STEP Doctor: healthy, truncated, NaN-corrupted, and inverted-shell STEP files
    clean_step_text = export_step_openbrep(drilled, tmp_path / "drilled.step")
    diag_ok = diagnose_step_openbrep(clean_step_text.encode("utf-8"))
    assert diag_ok["metrics"]["readable"] is True
    assert diag_ok["metrics"]["valid_brep"] is True
    assert diag_ok["metrics"]["free_edges"] == 0

    trunc_bytes = clean_step_text.replace("ENDSEC;\nEND-ISO-10303-21;", "").encode("utf-8")
    diag_trunc = diagnose_step_openbrep(trunc_bytes)
    assert diag_trunc["sanitization_needed"] is True
    healed_trunc = heal_step_openbrep(trunc_bytes, output_path=tmp_path / "healed_trunc.step")
    assert healed_trunc["status"] in {"healed", "healthy"}
    assert "append_missing_end_iso_10303_21" in healed_trunc["actions_applied"]
    assert (tmp_path / "healed_trunc.step").is_file()
    if HAS_OCP:
        ocp_healed = _ocp_read_step(tmp_path / "healed_trunc.step")
        hv, _, _ = _ocp_volume_and_bbox(ocp_healed)
        assert hv == pytest.approx(drilled.volume_mm3, rel=0.01)

    # Inverted closed shell healing
    box_step = export_step_openbrep(make_box_openbrep(30.0, 20.0, 10.0))
    inverted_text = "\n".join(
        ln.replace(",.T.);", ",.F.);") if "ADVANCED_FACE(" in ln else ln
        for ln in box_step.splitlines()
    )
    inv_diag = diagnose_step_openbrep(inverted_text.encode("utf-8"))
    assert inv_diag["metrics"]["inverted_shells"] >= 1
    inv_heal = heal_step_openbrep(inverted_text.encode("utf-8"), output_path=tmp_path / "healed_inv.step")
    assert inv_heal["after"]["inverted_shells"] == 0
    assert inv_heal["after"]["volume_mm3"] == pytest.approx(6000.0, rel=0.01)

    # End-to-end reload & AFR on healed STEP
    afr_reloaded = recognize_step_features_openbrep(tmp_path / "healed_trunc.step", deflection_mm=0.08)
    assert len(afr_reloaded["holes"]) == 2
