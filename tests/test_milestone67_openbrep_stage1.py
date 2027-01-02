"""Milestone OC-M67 tests: pure-Rust `openbrep` Stage 1 (STEP parser, NURBS, tessellator, AFR, PyO3, adapter)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from opencam.geometry.analyzer import analyze_part
from opencam.geometry.generator import (
    BushingParams,
    FlangeParams,
    PocketPlateParams,
    SculptedMoldParams,
    ShaftParams,
    TaperSpindleParams,
    ThreadedNutParams,
    generate_bushing_step,
    generate_flange_step,
    generate_pocket_plate_step,
    generate_sculpted_mold_step,
    generate_shaft_step,
    generate_taper_spindle_step,
    generate_threaded_nut_step,
)
from opencam.geometry.loader import HAS_OCP, load_step
from opencam.geometry.openbrep_rust import (
    HAS_OPENBREP,
    batch_inspect_steps_openbrep,
    inspect_step_summary_openbrep,
    load_step_auto,
    load_step_openbrep,
    openbrep_backend_info,
    recognize_step_features_openbrep,
    resolve_brep_backend,
    tessellate_step_openbrep,
)

pytestmark = pytest.mark.skipif(not HAS_OPENBREP, reason="native Rust openbrep module not built")


def _make_box_step(
    sx: float,
    sy: float,
    sz: float,
    *,
    unit_block: str = "( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) )",
    file_name: str = "box.stp",
) -> bytes:
    """Build a valid minimal closed 6-face faceted/planar STEP solid of dimensions sx x sy x sz."""
    return f"""ISO-10303-21;
/* Synthetic test box with multi-line entities and comments */
HEADER;
FILE_DESCRIPTION(('Synthetic box'), '2;1');
FILE_NAME('{file_name}', '2026-01-01T00:00:00', ('Test'), ('OpenCAM'), 'v1', 'Synthetic', '');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));
ENDSEC;
DATA;
#1 = {unit_block};
#2 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1)) REPRESENTATION_CONTEXT('ctx','3D') );
#10 = CARTESIAN_POINT('p000', (0.0, 0.0, 0.0));
#11 = CARTESIAN_POINT('p100', ({sx}, 0.0, 0.0));
#12 = CARTESIAN_POINT('p110', ({sx}, {sy}, 0.0));
#13 = CARTESIAN_POINT('p010', (0.0, {sy}, 0.0));
#14 = CARTESIAN_POINT('p001', (0.0, 0.0, {sz}));
#15 = CARTESIAN_POINT('p101', ({sx}, 0.0, {sz}));
#16 = CARTESIAN_POINT('p111', ({sx}, {sy}, {sz}));
#17 = CARTESIAN_POINT('p011', (0.0, {sy}, {sz}));
#20 = DIRECTION('dx', (1.0, 0.0, 0.0));
#21 = DIRECTION('dy', (0.0, 1.0, 0.0));
#22 = DIRECTION('dz', (0.0, 0.0, 1.0));
#23 = DIRECTION('nx', (-1.0, 0.0, 0.0));
#24 = DIRECTION('ny', (0.0, -1.0, 0.0));
#25 = DIRECTION('nz', (0.0, 0.0, -1.0));
#30 = AXIS2_PLACEMENT_3D('', #10, #25, #20);
#31 = AXIS2_PLACEMENT_3D('', #14, #22, #20);
#32 = AXIS2_PLACEMENT_3D('', #10, #24, #20);
#33 = AXIS2_PLACEMENT_3D('', #13, #21, #20);
#34 = AXIS2_PLACEMENT_3D('', #10, #23, #21);
#35 = AXIS2_PLACEMENT_3D('', #11, #20, #21);
#40 = PLANE('', #30);
#41 = PLANE('', #31);
#42 = PLANE('', #32);
#43 = PLANE('', #33);
#44 = PLANE('', #34);
#45 = PLANE('', #35);
#50 = POLY_LOOP('', (#10, #13, #12, #11));
#51 = POLY_LOOP('', (#14, #15, #16, #17));
#52 = POLY_LOOP('', (#10, #11, #15, #14));
#53 = POLY_LOOP('', (#13, #17, #16, #12));
#54 = POLY_LOOP('', (#10, #14, #17, #13));
#55 = POLY_LOOP('', (#11, #12, #16, #15));
#60 = FACE_OUTER_BOUND('', #50, .T.);
#61 = FACE_OUTER_BOUND('', #51, .T.);
#62 = FACE_OUTER_BOUND('', #52, .T.);
#63 = FACE_OUTER_BOUND('', #53, .T.);
#64 = FACE_OUTER_BOUND('', #54, .T.);
#65 = FACE_OUTER_BOUND('', #55, .T.);
#70 = ADVANCED_FACE('', (#60), #40, .T.);
#71 = ADVANCED_FACE('', (#61), #41, .T.);
#72 = ADVANCED_FACE('', (#62), #42, .T.);
#73 = ADVANCED_FACE('', (#63), #43, .T.);
#74 = ADVANCED_FACE('', (#64), #44, .T.);
#75 = ADVANCED_FACE('', (#65), #45, .T.);
#80 = CLOSED_SHELL('', (#70, #71, #72, #73, #74, #75));
#81 = MANIFOLD_SOLID_BREP('Box', #80);
#82 = ADVANCED_BREP_SHAPE_REPRESENTATION('BoxRep', (#81), #2);
ENDSEC;
END-ISO-10303-21;
""".encode("utf-8")


def _make_sphere_torus_nurbs_step() -> bytes:
    """Synthetic STEP with sphere, torus, and bicubic NURBS patch (tests poles & NURBS eval)."""
    return b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Analytical sphere + torus + NURBS'), '2;1');
FILE_NAME('geo_suite.stp', '2026-01-01', (''), (''), '', '', '');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );
#2 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1)) REPRESENTATION_CONTEXT('','3D') );
#10 = CARTESIAN_POINT('', (0.0, 0.0, 0.0));
#11 = CARTESIAN_POINT('', (50.0, 0.0, 0.0));
#12 = DIRECTION('', (0.0, 0.0, 1.0));
#13 = DIRECTION('', (1.0, 0.0, 0.0));
#14 = AXIS2_PLACEMENT_3D('', #10, #12, #13);
#15 = AXIS2_PLACEMENT_3D('', #11, #12, #13);
#20 = SPHERICAL_SURFACE('', #14, 15.0);
#21 = TOROIDAL_SURFACE('', #15, 20.0, 5.0);
#30 = ADVANCED_FACE('', (), #20, .T.);
#31 = ADVANCED_FACE('', (), #21, .T.);
#100 = CARTESIAN_POINT('', (100.0, 0.0, 0.0));
#101 = CARTESIAN_POINT('', (100.0, 20.0, 4.0));
#102 = CARTESIAN_POINT('', (120.0, 0.0, 4.0));
#103 = CARTESIAN_POINT('', (120.0, 20.0, 12.0));
#104 = (
  BOUNDED_SURFACE()
  B_SPLINE_SURFACE(1, 1, ((#100, #101), (#102, #103)), .UNSPECIFIED., .F., .F., .F.)
  B_SPLINE_SURFACE_WITH_KNOTS((2, 2), (2, 2), (0.0, 1.0), (0.0, 1.0), .QUASI_UNIFORM_KNOTS.)
  GEOMETRIC_REPRESENTATION_ITEM()
  RATIONAL_B_SPLINE_SURFACE(((1.0, 1.2), (1.2, 1.0)))
  REPRESENTATION_ITEM('nurbs_patch')
  SURFACE()
);
#32 = ADVANCED_FACE('', (), #104, .T.);
#40 = OPEN_SHELL('', (#30, #31, #32));
#41 = SHELL_BASED_SURFACE_MODEL('MultiSurf', (#40));
#42 = SHAPE_REPRESENTATION('Root', (#41), #2);
ENDSEC;
END-ISO-10303-21;
"""


def _make_assembly_two_boxes_step() -> bytes:
    """Synthetic STEP assembly placing two instances of one 10x10x10 box via ITEM_DEFINED_TRANSFORMATION."""
    return b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Two-instance assembly'), '2;1');
FILE_NAME('asm.stp', '2026-01-01', (''), (''), '', '', '');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );
#2 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1)) REPRESENTATION_CONTEXT('','3D') );
#10 = CARTESIAN_POINT('', (0.0, 0.0, 0.0));
#11 = CARTESIAN_POINT('', (10.0, 0.0, 0.0));
#12 = CARTESIAN_POINT('', (10.0, 10.0, 0.0));
#13 = CARTESIAN_POINT('', (0.0, 10.0, 0.0));
#14 = CARTESIAN_POINT('', (0.0, 0.0, 10.0));
#15 = CARTESIAN_POINT('', (10.0, 0.0, 10.0));
#16 = CARTESIAN_POINT('', (10.0, 10.0, 10.0));
#17 = CARTESIAN_POINT('', (0.0, 10.0, 10.0));
#18 = CARTESIAN_POINT('', (50.0, 0.0, 0.0));
#20 = DIRECTION('', (1.0, 0.0, 0.0));
#21 = DIRECTION('', (0.0, 1.0, 0.0));
#22 = DIRECTION('', (0.0, 0.0, 1.0));
#23 = DIRECTION('', (-1.0, 0.0, 0.0));
#24 = DIRECTION('', (0.0, -1.0, 0.0));
#25 = DIRECTION('', (0.0, 0.0, -1.0));
#30 = AXIS2_PLACEMENT_3D('origin', #10, #22, #20);
#31 = AXIS2_PLACEMENT_3D('shifted', #18, #22, #20);
#40 = PLANE('', #30);
#41 = AXIS2_PLACEMENT_3D('', #14, #22, #20);
#42 = PLANE('', #41);
#50 = POLY_LOOP('', (#10, #11, #12, #13));
#51 = POLY_LOOP('', (#14, #15, #16, #17));
#60 = FACE_OUTER_BOUND('', #50, .T.);
#61 = FACE_OUTER_BOUND('', #51, .T.);
#70 = ADVANCED_FACE('', (#60), #40, .F.);
#71 = ADVANCED_FACE('', (#61), #42, .T.);
#80 = OPEN_SHELL('', (#70, #71));
#81 = SHELL_BASED_SURFACE_MODEL('Plate', (#80));
#90 = ADVANCED_BREP_SHAPE_REPRESENTATION('ChildRep', (#81, #30), #2);
#91 = SHAPE_REPRESENTATION('AsmRoot', (#30, #31), #2);
#92 = ITEM_DEFINED_TRANSFORMATION('', '', #30, #30);
#93 = ITEM_DEFINED_TRANSFORMATION('', '', #30, #31);
#94 = ( REPRESENTATION_RELATIONSHIP('', '', #90, #91) REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#92) SHAPE_REPRESENTATION_RELATIONSHIP() );
#95 = ( REPRESENTATION_RELATIONSHIP('', '', #90, #91) REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#93) SHAPE_REPRESENTATION_RELATIONSHIP() );
ENDSEC;
END-ISO-10303-21;
"""


def test_step_parser_units_escapes_and_box_volume() -> None:
    import openbrep

    # 1. Millimeter box 40 x 25 x 10 -> volume 10_000 mm^3, area 3300 mm^2
    mm_bytes = _make_box_step(40.0, 25.0, 10.0, file_name=r"part_\X2\041A043E0440043F\X0\.stp")
    model = openbrep.load_step_bytes(mm_bytes)
    summary = model.summary()
    assert summary["unit_name"] == "mm"
    assert abs(summary["unit_scale_to_mm"] - 1.0) < 1e-9
    assert "Корп" in summary["file_name"]
    assert summary["face_count"] == 6

    tess = model.tessellate(0.1, True)
    sz = [tess["bbox_max"][i] - tess["bbox_min"][i] for i in range(3)]
    assert sz == pytest.approx([40.0, 25.0, 10.0], abs=1e-3)
    assert tess["surface_area_mm2"] == pytest.approx(3300.0, rel=1e-3)
    assert tess["volume_mm3"] == pytest.approx(10000.0, rel=1e-3)
    assert len(tess["face_ids"]) == len(tess["indices"]) // 3
    assert tess["face_types_summary"]["plane"] == 6

    # 2. Inch box: 2 x 1 x 0.5 inches -> 50.8 x 25.4 x 12.7 mm
    inch_step = _make_box_step(
        2.0,
        1.0,
        0.5,
        unit_block=(
            "( CONVERSION_BASED_UNIT('INCH', #99) LENGTH_UNIT() NAMED_UNIT(*) );\n"
            "#98 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
            "#99 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #98)"
        ),
    )
    inch_tess = openbrep.tessellate_step(inch_step, 0.1, False)
    inch_sz = [inch_tess["bbox_max"][i] - inch_tess["bbox_min"][i] for i in range(3)]
    assert inch_sz == pytest.approx([50.8, 25.4, 12.7], abs=1e-2)

    # 3. Meter box: 0.1 x 0.05 x 0.02 m -> 100 x 50 x 20 mm
    meter_step = _make_box_step(
        0.1,
        0.05,
        0.02,
        unit_block="( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($, .METRE.) )",
    )
    meter_tess = openbrep.tessellate_step(meter_step, 0.1, False)
    meter_sz = [meter_tess["bbox_max"][i] - meter_tess["bbox_min"][i] for i in range(3)]
    assert meter_sz == pytest.approx([100.0, 50.0, 20.0], abs=1e-2)


def test_sphere_torus_nurbs_and_assembly_transforms() -> None:
    import openbrep

    # Sphere (pole-safe) + Torus + Rational NURBS patch
    step = _make_sphere_torus_nurbs_step()
    tess = openbrep.tessellate_step(step, 0.15, False)
    assert tess["tessellated_face_count"] == 3
    assert tess["face_types_summary"]["sphere"] == 1
    assert tess["face_types_summary"]["torus"] == 1
    assert tess["face_types_summary"]["bspline"] == 1
    # Verify zero NaN/Inf vertices or normals (including sphere poles!)
    assert all(math.isfinite(v) for v in tess["vertices"])
    assert all(math.isfinite(n) for n in tess["normals"])
    # Sphere area = 4*pi*15^2 = 2827.4, Torus area = 4*pi^2*20*5 = 3947.8
    areas = {f["surface_type"]: f["area_mm2"] for f in tess["faces"]}
    assert areas["sphere"] == pytest.approx(4.0 * math.pi * 15.0**2, rel=0.04)
    assert areas["torus"] == pytest.approx(4.0 * math.pi**2 * 20.0 * 5.0, rel=0.04)
    assert areas["bspline"] > 400.0

    # Assembly with 2 transformed instances: X spans [0, 60]
    asm_step = _make_assembly_two_boxes_step()
    asm_model = openbrep.load_step_bytes(asm_step)
    assert asm_model.instance_count >= 2
    assert asm_model.face_count == 4
    asm_tess = asm_model.tessellate(0.1, False)
    assert asm_tess["bbox_min"][0] == pytest.approx(0.0, abs=1e-3)
    assert asm_tess["bbox_max"][0] == pytest.approx(60.0, abs=1e-3)


def test_corrupt_truncated_cyclic_and_dos_step_no_panic() -> None:
    import openbrep

    for bad in [
        b"",
        b"not a step file at all \x00\xff\xfe",
        b"ISO-10303-21;HEADER;ENDSEC;DATA;#1=CARTESIAN_POINT('unterminated",
        ("ISO-10303-21;HEADER;ENDSEC;DATA;#1=A(" + "(" * 80 + "1" + ")" * 80 + ");ENDSEC;").encode(),
        # Cyclic surface/curve graph #1 -> #2 -> #1
        b"ISO-10303-21;HEADER;ENDSEC;DATA;#1=OFFSET_SURFACE('',#2,1.0,.F.);#2=OFFSET_SURFACE('',#1,1.0,.F.);#3=ADVANCED_FACE('',(),#1,.T.);ENDSEC;END-ISO-10303-21;",
    ]:
        with pytest.raises(ValueError):
            openbrep.load_step_bytes(bad)


@pytest.mark.skipif(not HAS_OCP, reason="cadquery-ocp required for 1-to-1 oracle parity test")
def test_synthetic_ocp_one_to_one_parity_and_afr(tmp_path: Path) -> None:
    """1-to-1 parity check of pure-Rust `openbrep` against OpenCASCADE (OCP) on 7 synthetic CAD families."""
    cases = [
        ("shaft", generate_shaft_step(tmp_path / "shaft.step", ShaftParams()), True),
        ("bushing", generate_bushing_step(tmp_path / "bushing.step", BushingParams()), True),
        ("flange", generate_flange_step(tmp_path / "flange.step", FlangeParams()), True),
        ("taper", generate_taper_spindle_step(tmp_path / "taper.step", TaperSpindleParams()), True),
        ("hex_nut", generate_threaded_nut_step(tmp_path / "hex_nut.step", ThreadedNutParams()), True),
        ("pocket_plate", generate_pocket_plate_step(tmp_path / "pocket_plate.step", PocketPlateParams()), False),
        ("sculpted_mold", generate_sculpted_mold_step(tmp_path / "mold.step", SculptedMoldParams()), False),
    ]

    paths: list[Path] = []
    for name, step_path, expect_rotational in cases:
        paths.append(step_path)
        ocp_part = load_step(step_path, linear_deflection=0.1)
        ocp_afr = analyze_part(ocp_part)
        mb0, mb1 = ocp_part.mesh.bounds
        ocp_sz = [float(mb1[i] - mb0[i]) for i in range(3)]

        rust_tess = tessellate_step_openbrep(step_path, deflection_mm=0.1, extract_edges=True)
        rust_afr = recognize_step_features_openbrep(step_path, deflection_mm=0.1)

        rust_sz = [rust_tess["bbox_max"][i] - rust_tess["bbox_min"][i] for i in range(3)]
        max_dim = max(max(ocp_sz), 1.0)
        for ax in range(3):
            diff = abs(rust_sz[ax] - ocp_sz[ax])
            assert diff <= 0.5 or (diff / max_dim) <= 0.01, (
                f"{name}: axis {ax} bbox mismatch rust={rust_sz} vs ocp={ocp_sz}"
            )

        assert rust_tess["total_face_count"] == len(ocp_part.face_catalog), (
            f"{name}: face count mismatch"
        )
        assert rust_tess["tessellated_face_count"] == rust_tess["total_face_count"]
        assert len(rust_tess["edges"]) > 0
        if ocp_part.volume_mm3 > 10.0:
            assert rust_tess["volume_mm3"] == pytest.approx(ocp_part.volume_mm3, rel=0.05), (
                f"{name}: volume mismatch rust={rust_tess['volume_mm3']} vs ocp={ocp_part.volume_mm3}"
            )

        assert rust_afr["is_rotational_z"] == expect_rotational, (
            f"{name}: rotational mismatch rust={rust_afr['is_rotational_z']} expected={expect_rotational}"
        )
        assert rust_afr["is_rotational_z"] == ocp_afr.is_rotational

        if name == "bushing":
            assert len(rust_afr["holes"]) >= 1
            assert any(h["is_through"] for h in rust_afr["holes"])
        elif name == "flange":
            # Central bore + bolt-circle holes
            assert len(rust_afr["holes"]) >= 4
        elif name == "pocket_plate":
            assert len(rust_afr["pockets"]) >= 1
            assert len(rust_afr["holes"]) >= 2
        elif name == "sculpted_mold":
            fts = rust_tess["face_types_summary"]
            assert (fts["bspline"] + fts["sphere"] + fts["torus"] + fts["cylinder"]) >= 1

    # Verify parallel Rayon batch API across all 7 synthetic STEP files
    batch = batch_inspect_steps_openbrep(paths, deflection_mm=0.1, run_afr=True, extract_edges=False)
    assert len(batch) == len(paths)
    assert all(item["ok"] for item in batch)


def test_split_180_half_cylinder_blind_hole_and_counterbore_afr() -> None:
    """Verify pure-Rust AFR merges 180+180 deg split holes, detects flat blind bottom & counterbore."""
    import openbrep

    # Synthetic STEP with:
    # - Two 180-deg concave half-cylinders at (0,0) R=5 (D=10), z in [0, 12] + circular flat bottom at z=0
    # - One coaxial concave counterbore cylinder at (0,0) R=9 (D=18), z in [12, 16]
    step = b"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Split 180+180 blind hole with counterbore'), '2;1');
FILE_NAME('split_hole.stp', '2026-01-01', (''), (''), '', '', '');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );
#2 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1)) REPRESENTATION_CONTEXT('','3D') );
#10 = CARTESIAN_POINT('', (0.0, 0.0, 0.0));
#11 = CARTESIAN_POINT('', (0.0, 0.0, 12.0));
#12 = CARTESIAN_POINT('', (0.0, 0.0, 16.0));
#13 = DIRECTION('', (0.0, 0.0, 1.0));
#14 = DIRECTION('', (1.0, 0.0, 0.0));
#15 = AXIS2_PLACEMENT_3D('', #10, #13, #14);
#16 = AXIS2_PLACEMENT_3D('', #11, #13, #14);
#17 = AXIS2_PLACEMENT_3D('', #12, #13, #14);
#20 = CYLINDRICAL_SURFACE('', #15, 5.0);
#21 = CYLINDRICAL_SURFACE('', #16, 9.0);
#22 = PLANE('', #15);
/* Vertices for 180+180 split hole of radius 5 */
#30 = CARTESIAN_POINT('', (5.0, 0.0, 0.0));
#31 = CARTESIAN_POINT('', (-5.0, 0.0, 0.0));
#32 = CARTESIAN_POINT('', (5.0, 0.0, 12.0));
#33 = CARTESIAN_POINT('', (-5.0, 0.0, 12.0));
#34 = VERTEX_POINT('', #30);
#35 = VERTEX_POINT('', #31);
#36 = VERTEX_POINT('', #32);
#37 = VERTEX_POINT('', #33);
#40 = CIRCLE('', #15, 5.0);
#41 = CIRCLE('', #16, 5.0);
#42 = VECTOR('', #13, 1.0);
#43 = LINE('', #30, #42);
#44 = LINE('', #31, #42);
#50 = EDGE_CURVE('', #34, #35, #40, .T.);
#51 = EDGE_CURVE('', #35, #34, #40, .T.);
#52 = EDGE_CURVE('', #36, #37, #41, .T.);
#53 = EDGE_CURVE('', #37, #36, #41, .T.);
#54 = EDGE_CURVE('', #34, #36, #43, .T.);
#55 = EDGE_CURVE('', #35, #37, #44, .T.);
/* First 180 deg concave half-cylinder (same_sense = .F.) */
#60 = ORIENTED_EDGE('', *, *, #50, .T.);
#61 = ORIENTED_EDGE('', *, *, #55, .T.);
#62 = ORIENTED_EDGE('', *, *, #52, .F.);
#63 = ORIENTED_EDGE('', *, *, #54, .F.);
#64 = EDGE_LOOP('', (#60, #61, #62, #63));
#65 = FACE_OUTER_BOUND('', #64, .T.);
#66 = ADVANCED_FACE('', (#65), #20, .F.);
/* Second 180 deg concave half-cylinder (same_sense = .F.) */
#70 = ORIENTED_EDGE('', *, *, #51, .T.);
#71 = ORIENTED_EDGE('', *, *, #54, .T.);
#72 = ORIENTED_EDGE('', *, *, #53, .F.);
#73 = ORIENTED_EDGE('', *, *, #55, .F.);
#74 = EDGE_LOOP('', (#70, #71, #72, #73));
#75 = FACE_OUTER_BOUND('', #74, .T.);
#76 = ADVANCED_FACE('', (#75), #20, .F.);
/* Flat blind bottom cap at z=0 sharing edges #50 and #51 */
#80 = ORIENTED_EDGE('', *, *, #50, .T.);
#81 = ORIENTED_EDGE('', *, *, #51, .T.);
#82 = EDGE_LOOP('', (#80, #81));
#83 = FACE_OUTER_BOUND('', #82, .T.);
#84 = ADVANCED_FACE('', (#83), #22, .T.);
/* Coaxial counterbore D=18 from z=12 to z=16 */
#90 = CARTESIAN_POINT('', (9.0, 0.0, 12.0));
#91 = CARTESIAN_POINT('', (9.0, 0.0, 16.0));
#92 = VERTEX_POINT('', #90);
#93 = VERTEX_POINT('', #91);
#94 = CIRCLE('', #16, 9.0);
#95 = CIRCLE('', #17, 9.0);
#96 = EDGE_CURVE('', #92, #92, #94, .T.);
#97 = EDGE_CURVE('', #93, #93, #95, .T.);
#98 = ORIENTED_EDGE('', *, *, #96, .T.);
#99 = ORIENTED_EDGE('', *, *, #97, .F.);
#100 = EDGE_LOOP('', (#98));
#101 = EDGE_LOOP('', (#99));
#102 = FACE_BOUND('', #100, .T.);
#103 = FACE_BOUND('', #101, .T.);
#104 = ADVANCED_FACE('', (#102, #103), #21, .F.);
#110 = OPEN_SHELL('', (#66, #76, #84, #104));
#111 = SHELL_BASED_SURFACE_MODEL('SplitHole', (#110));
#112 = SHAPE_REPRESENTATION('Root', (#111), #2);
ENDSEC;
END-ISO-10303-21;
"""
    afr = openbrep.recognize_features(step, 0.1)
    holes = afr["holes"]
    assert len(holes) == 2, f"Expected merged D10 blind hole + D18 counterbore, got {holes}"
    d10 = next(h for h in holes if abs(h["diameter_mm"] - 10.0) < 0.2)
    assert d10["is_through"] is False
    assert d10["bottom_type"] == "flat"
    assert d10["depth_mm"] == pytest.approx(12.0, abs=0.2)
    assert d10["step_kind"] == "counterbore"
    assert d10["counterbore_diameter_mm"] == pytest.approx(18.0, abs=0.2)
    assert len(d10["face_ids"]) == 2


def test_openbrep_adapter_backend_env_and_loaded_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step_file = tmp_path / "plate.step"
    step_file.write_bytes(_make_box_step(80.0, 50.0, 15.0))

    monkeypatch.delenv("OPENCAM_BREP_BACKEND", raising=False)
    monkeypatch.delenv("OPENCAM_REQUIRE_OPENBREP", raising=False)
    info = openbrep_backend_info()
    assert info["has_openbrep"] is True
    assert info["active_backend"] == "openbrep"
    assert "batch_inspect_steps" in info["exports"]

    monkeypatch.setenv("OPENCAM_BREP_BACKEND", "openbrep")
    assert resolve_brep_backend() == "openbrep"

    monkeypatch.setenv("OPENCAM_REQUIRE_OPENBREP", "1")
    assert resolve_brep_backend("auto") == "openbrep"
    with pytest.raises(RuntimeError):
        resolve_brep_backend("ocp")

    monkeypatch.delenv("OPENCAM_REQUIRE_OPENBREP", raising=False)
    if HAS_OCP:
        monkeypatch.setenv("OPENCAM_BREP_BACKEND", "ocp")
        assert resolve_brep_backend() == "ocp"

    summary = inspect_step_summary_openbrep(step_file)
    assert summary["face_count"] == 6

    loaded = load_step_openbrep(step_file, linear_deflection=0.1)
    assert loaded.format == "step"
    assert loaded.size == pytest.approx((80.0, 50.0, 15.0), abs=1e-2)
    assert loaded.volume_mm3 == pytest.approx(60000.0, rel=1e-2)
    assert len(loaded.face_catalog) == 6
    assert loaded.metadata["engine"].startswith("openbrep (Rust")

    loaded_auto = load_step_auto(step_file, backend="openbrep")
    assert loaded_auto.volume_mm3 == pytest.approx(60000.0, rel=1e-2)
