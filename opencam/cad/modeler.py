"""Parametric 3D OpenCASCADE CAD Modeler, Feature Tree & STEP/IGES/STL Exporter.

Implements a clean-room parametric B-Rep feature tree directly inside OpenCAM:
- 3D Features: `extrude`, `cut`, `revolve`, `fillet`, `chamfer`, `hole` (blind/through/counterbore),
  `boolean` (`fuse`/`cut`/`common`), `pattern_linear`, `pattern_circular`, `stock_fixture`
- Full feature-tree history evaluation with per-feature status & B-Rep diagnostics
- Native OpenCASCADE STEP (AP214/AP203), IGES, and ASCII/binary STL export
- Built-in parametric CAD presets (flange bracket, revolved stepped shaft, pocketed housing, clamp fixture)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .sketch import (
    NumericExpr,
    Sketch2D,
    SketchConstraint,
    SketchEntity2D,
    SolvedSketchResult,
    compile_sketch_to_ocp_faces,
    eval_param_expr,
    plane_normal_3d,
    solve_sketch_constraints,
)

CadFeatureKind = Literal[
    "extrude",
    "cut",
    "revolve",
    "fillet",
    "chamfer",
    "hole",
    "boolean",
    "pattern_linear",
    "pattern_circular",
    "stock_fixture",
]
CadExportFormat = Literal["step", "iges", "stl"]


class CadFeature(BaseModel):
    """Single parametric 3D operation in the CAD feature tree."""

    id: str
    name: str
    kind: CadFeatureKind
    enabled: bool = True
    sketch_id: Optional[str] = None
    # Extrude / Cut
    depth_mm: NumericExpr = 20.0
    symmetric: bool = False
    direction_sign: int = Field(default=1, ge=-1, le=1)
    # Revolve
    revolve_axis: Literal["X", "Y", "Z"] = "Z"
    revolve_angle_deg: NumericExpr = 360.0
    # Fillet / Chamfer
    radius_mm: NumericExpr = 2.0
    distance_mm: NumericExpr = 1.5
    edge_filter: Literal["all", "top", "bottom", "vertical"] = "top"
    # Hole
    x_mm: NumericExpr = 0.0
    y_mm: NumericExpr = 0.0
    z_mm: NumericExpr = 0.0
    diameter_mm: NumericExpr = 10.0
    counterbore_diameter_mm: NumericExpr = 0.0
    counterbore_depth_mm: NumericExpr = 0.0
    through_all: bool = False
    # Boolean primitive (box/cylinder/cone/sphere)
    boolean_op: Literal["fuse", "cut", "common"] = "fuse"
    primitive_kind: Literal["box", "cylinder", "cone", "sphere"] = "cylinder"
    size_x_mm: NumericExpr = 40.0
    size_y_mm: NumericExpr = 40.0
    size_z_mm: NumericExpr = 20.0
    # Linear / Circular Pattern (cuts or bosses)
    pattern_op: Literal["cut_hole", "add_boss"] = "cut_hole"
    count_x: int = Field(default=2, ge=1, le=20)
    count_y: int = Field(default=2, ge=1, le=20)
    spacing_x_mm: NumericExpr = 30.0
    spacing_y_mm: NumericExpr = 30.0
    circular_count: int = Field(default=6, ge=2, le=48)
    pcd_diameter_mm: NumericExpr = 64.0
    start_angle_deg: NumericExpr = 0.0


class CadDocument(BaseModel):
    """Complete parametric 2D/3D CAD document with parameters, sketches, and feature tree."""

    name: str = "Параметрический фланец-кронштейн"
    parameters: dict[str, float] = Field(default_factory=dict)
    sketches: list[Sketch2D] = Field(default_factory=list)
    features: list[CadFeature] = Field(default_factory=list)


class CadFeatureEvalStatus(BaseModel):
    """Execution status of one feature in the CAD tree."""

    id: str
    name: str
    kind: CadFeatureKind
    enabled: bool
    ok: bool
    message: str = ""


class CadBuildResult(BaseModel):
    """Evaluated parametric 3D CAD model metrics, WebGL mesh & sketch previews."""

    name: str
    valid: bool
    parameters: dict[str, float]
    volume_mm3: float
    surface_area_mm2: float
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]
    face_count: int
    edge_count: int
    vertex_count: int
    solved_sketches: list[SolvedSketchResult]
    feature_statuses: list[CadFeatureEvalStatus]
    mesh_vertices: list[float] = Field(default_factory=list)
    mesh_indices: list[int] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


# =============================================================================
# Built-in Parametric CAD Presets
# =============================================================================


def get_cad_presets() -> dict[str, CadDocument]:
    """Return built-in industrial parametric 2D/3D CAD presets."""
    return {
        "flange_bracket": CadDocument(
            name="Фланец-кронштейн параметрический",
            parameters={
                "W": 110.0,
                "L": 90.0,
                "H": 22.0,
                "R_corner": 10.0,
                "D_center": 32.0,
                "PCD": 68.0,
                "D_bolt": 8.5,
                "R_fillet": 2.0,
            },
            sketches=[
                Sketch2D(
                    id="sk_base",
                    name="Эскиз 1: Основание",
                    plane="XY",
                    plane_offset_mm=0.0,
                    entities=[
                        SketchEntity2D(id="e_plate", kind="rect", cx=0.0, cy=0.0, width="W", height="L", corner_fillet="R_corner"),
                        SketchEntity2D(id="e_ref_circ", kind="circle", cx=0.0, cy=0.0, radius="PCD/2", construction=True),
                    ],
                    constraints=[
                        SketchConstraint(id="c_conc", kind="concentric", entity_a="e_plate", entity_b="e_ref_circ"),
                    ],
                ),
                Sketch2D(
                    id="sk_pocket",
                    name="Эскиз 2: Центральное окно",
                    plane="XY",
                    plane_offset_mm="H",
                    entities=[
                        SketchEntity2D(id="e_bore", kind="circle", cx=0.0, cy=0.0, radius="D_center/2"),
                    ],
                    constraints=[
                        SketchConstraint(id="c_r", kind="radius", entity_a="e_bore", value="D_center/2"),
                    ],
                ),
            ],
            features=[
                CadFeature(id="f1_extrude", name="Выдавливание плиты", kind="extrude", sketch_id="sk_base", depth_mm="H"),
                CadFeature(id="f2_cut", name="Центральное отверстие", kind="cut", sketch_id="sk_pocket", depth_mm="H + 2", direction_sign=-1),
                CadFeature(
                    id="f3_pat",
                    name="Круговой массив 6×Ø8.5",
                    kind="pattern_circular",
                    pattern_op="cut_hole",
                    circular_count=6,
                    pcd_diameter_mm="PCD",
                    diameter_mm="D_bolt",
                    z_mm="H",
                    depth_mm="H + 2",
                    through_all=True,
                ),
                CadFeature(id="f4_chamfer", name="Фаска верхнего контура", kind="chamfer", distance_mm=1.2, edge_filter="top"),
            ],
        ),
        "stepped_shaft_revolve": CadDocument(
            name="Ступенчатый вал (вращение)",
            parameters={"R1": 16.0, "R2": 22.0, "L1": 30.0, "L2": 45.0, "D_bore": 10.0},
            sketches=[
                Sketch2D(
                    id="sk_profile",
                    name="Эскиз 1: Профиль вала XZ",
                    plane="XZ",
                    plane_offset_mm=0.0,
                    entities=[
                        SketchEntity2D(
                            id="e_prof",
                            kind="polyline",
                            points=[
                                (0.0, 0.0),
                                ("R2", 0.0),
                                ("R2", "L2"),
                                ("R1", "L2"),
                                ("R1", "L2 + L1"),
                                (0.0, "L2 + L1"),
                            ],
                        )
                    ],
                )
            ],
            features=[
                CadFeature(id="f1_rev", name="Вращение 360° вокруг Z", kind="revolve", sketch_id="sk_profile", revolve_axis="Z", revolve_angle_deg=360.0),
                CadFeature(id="f2_hole", name="Осевое сверление", kind="hole", x_mm=0.0, y_mm=0.0, z_mm="L2 + L1", diameter_mm="D_bore", depth_mm=35.0),
                CadFeature(id="f3_ch", name="Фаска торца", kind="chamfer", distance_mm=1.5, edge_filter="top"),
            ],
        ),
        "housing_pocket_pattern": CadDocument(
            name="Корпус с карманом и массивом отверстий",
            parameters={"W": 120.0, "L": 84.0, "H": 28.0, "PW": 76.0, "PL": 46.0, "PD": 14.0},
            sketches=[
                Sketch2D(
                    id="sk_body",
                    name="Эскиз 1: Корпус",
                    plane="XY",
                    entities=[SketchEntity2D(id="e_box", kind="rect", cx=0.0, cy=0.0, width="W", height="L", corner_fillet=8.0)],
                ),
                Sketch2D(
                    id="sk_cav",
                    name="Эскиз 2: Внутренний карман",
                    plane="XY",
                    plane_offset_mm="H",
                    entities=[SketchEntity2D(id="e_cav", kind="rect", cx=0.0, cy=0.0, width="PW", height="PL", corner_fillet=6.0)],
                ),
            ],
            features=[
                CadFeature(id="f1_ext", name="Выдавливание корпуса", kind="extrude", sketch_id="sk_body", depth_mm="H"),
                CadFeature(id="f2_cut", name="Вырез кармана", kind="cut", sketch_id="sk_cav", depth_mm="PD", direction_sign=-1),
                CadFeature(
                    id="f3_lin",
                    name="Линейный массив 2×2 отверстий",
                    kind="pattern_linear",
                    pattern_op="cut_hole",
                    x_mm="-W*0.38",
                    y_mm="-L*0.36",
                    z_mm="H",
                    count_x=2,
                    count_y=2,
                    spacing_x_mm="W*0.76",
                    spacing_y_mm="L*0.72",
                    diameter_mm=7.0,
                    depth_mm="H + 2",
                    through_all=True,
                ),
                CadFeature(id="f4_fil", name="Скругление кромок", kind="fillet", radius_mm=1.8, edge_filter="top"),
            ],
        ),
        "clamp_fixture": CadDocument(
            name="Прихват-оснастка (паз + цековка)",
            parameters={"W": 100.0, "L": 36.0, "H": 18.0, "SW": 44.0, "SH": 13.0},
            sketches=[
                Sketch2D(
                    id="sk_clamp",
                    name="Эскиз 1: Планка",
                    plane="XY",
                    entities=[SketchEntity2D(id="e_bar", kind="rect", cx=0.0, cy=0.0, width="W", height="L", corner_chamfer=4.0)],
                ),
                Sketch2D(
                    id="sk_slot",
                    name="Эскиз 2: Сквозной паз",
                    plane="XY",
                    plane_offset_mm="H",
                    entities=[SketchEntity2D(id="e_slot", kind="slot", cx=0.0, cy=0.0, width="SW", height="SH")],
                ),
            ],
            features=[
                CadFeature(id="f1_ext", name="Тело прихвата", kind="extrude", sketch_id="sk_clamp", depth_mm="H"),
                CadFeature(id="f2_slot", name="Вырез паза под болт", kind="cut", sketch_id="sk_slot", depth_mm="H + 2", direction_sign=-1),
                CadFeature(id="f3_cbore", name="Отверстие с цековкой", kind="hole", x_mm="W*0.35", y_mm=0.0, z_mm="H", diameter_mm=8.0, counterbore_diameter_mm=14.0, counterbore_depth_mm=5.0, depth_mm="H + 2"),
            ],
        ),
    }


def list_cad_presets() -> list[dict[str, Any]]:
    """Return metadata & full document definitions for built-in parametric CAD presets."""
    out: list[dict[str, Any]] = []
    for key, doc in get_cad_presets().items():
        out.append(
            {
                "key": key,
                "name": doc.name,
                "parameters": doc.parameters,
                "sketch_count": len(doc.sketches),
                "feature_count": len(doc.features),
                "document": doc.model_dump(),
            }
        )
    return out


# =============================================================================
# OpenCASCADE B-Rep Feature Tree Kernel
# =============================================================================


def _shape_bbox(shape: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    return (
        (float(pmin.X()), float(pmin.Y()), float(pmin.Z())),
        (float(pmax.X()), float(pmax.Y()), float(pmax.Z())),
    )


def _shape_props(shape: Any) -> tuple[float, float, int, int, int]:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer

    vp = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, vp)
    sp = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, sp)

    def _cnt(kind: Any) -> int:
        exp = TopExp_Explorer(shape, kind)
        n = 0
        while exp.More():
            n += 1
            exp.Next()
        return n

    return float(vp.Mass()), float(sp.Mass()), _cnt(TopAbs_FACE), _cnt(TopAbs_EDGE), _cnt(TopAbs_VERTEX)


def _tessellate_shape(shape: Any, deflection: float = 0.25) -> tuple[list[float], list[int]]:
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    BRepMesh_IncrementalMesh(shape, deflection, False, 0.35, True)
    verts: list[float] = []
    indices: list[int] = []
    face_cast = getattr(TopoDS, "Face_s", None) or TopoDS.Face

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = face_cast(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            base = len(verts) // 3
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                verts.extend([round(float(p.X()), 3), round(float(p.Y()), 3), round(float(p.Z()), 3)])
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                if rev:
                    indices.extend([base + n1 - 1, base + n3 - 1, base + n2 - 1])
                else:
                    indices.extend([base + n1 - 1, base + n2 - 1, base + n3 - 1])
        exp.Next()
    return verts, indices


def _select_edges_for_blend(shape: Any, edge_filter: str) -> list[Any]:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    bmin, bmax = _shape_bbox(shape)
    z_top = bmax[2]
    z_bot = bmin[2]
    edge_cast = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    chosen: list[Any] = []
    seen_hashes: set[int] = set()

    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        e = edge_cast(exp.Current())
        exp.Next()
        try:
            c = BRepAdaptor_Curve(e)
            u0, u1 = c.FirstParameter(), c.LastParameter()
            p0 = c.Value(u0)
            p1 = c.Value(u1)
            pm = c.Value(0.5 * (u0 + u1))
            key = (round(pm.X(), 2), round(pm.Y(), 2), round(pm.Z(), 2))
            hk = hash(key)
            if hk in seen_hashes:
                continue
            seen_hashes.add(hk)
            if edge_filter == "top":
                if abs(p0.Z() - z_top) < 0.3 and abs(p1.Z() - z_top) < 0.3 and abs(pm.Z() - z_top) < 0.3:
                    chosen.append(e)
            elif edge_filter == "bottom":
                if abs(p0.Z() - z_bot) < 0.3 and abs(p1.Z() - z_bot) < 0.3 and abs(pm.Z() - z_bot) < 0.3:
                    chosen.append(e)
            elif edge_filter == "vertical":
                if abs(p0.Z() - p1.Z()) > 1.0 and math.hypot(p0.X() - p1.X(), p0.Y() - p1.Y()) < 0.3:
                    chosen.append(e)
            else:
                chosen.append(e)
        except Exception:
            continue
    return chosen


def _make_hole_tool(
    x: float,
    y: float,
    z_top: float,
    diam: float,
    depth: float,
    cb_diam: float = 0.0,
    cb_depth: float = 0.0,
) -> Any:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    r = max(0.25, diam * 0.5)
    ax = gp_Ax2(gp_Pnt(x, y, z_top + 1.0), gp_Dir(0.0, 0.0, -1.0))
    cyl = BRepPrimAPI_MakeCylinder(ax, r, max(1.0, depth + 1.0)).Shape()
    if cb_diam > diam + 0.2 and cb_depth > 0.2:
        cb_cyl = BRepPrimAPI_MakeCylinder(ax, cb_diam * 0.5, cb_depth + 1.0).Shape()
        cyl = BRepAlgoAPI_Fuse(cyl, cb_cyl).Shape()
    return cyl


def _make_primitive_shape(feat: CadFeature, params: dict[str, float]) -> Any:
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeSphere,
    )
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    ev = lambda v: eval_param_expr(v, params)  # noqa: E731
    x, y, z = ev(feat.x_mm), ev(feat.y_mm), ev(feat.z_mm)
    sx, sy, sz = max(0.5, ev(feat.size_x_mm)), max(0.5, ev(feat.size_y_mm)), max(0.5, ev(feat.size_z_mm))
    r = max(0.5, ev(feat.diameter_mm) * 0.5)
    if feat.primitive_kind == "box":
        return BRepPrimAPI_MakeBox(gp_Pnt(x - sx * 0.5, y - sy * 0.5, z), sx, sy, sz).Shape()
    if feat.primitive_kind == "sphere":
        return BRepPrimAPI_MakeSphere(gp_Pnt(x, y, z), r).Shape()
    if feat.primitive_kind == "cone":
        ax = gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0.0, 0.0, 1.0))
        return BRepPrimAPI_MakeCone(ax, r, r * 0.5, sz).Shape()
    ax = gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0.0, 0.0, 1.0))
    return BRepPrimAPI_MakeCylinder(ax, r, sz).Shape()


def build_cad_shape(doc: CadDocument) -> tuple[Any, CadBuildResult]:
    """Evaluate all 2D sketches and 3D OpenCASCADE features into a B-Rep shape & summary."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

    params = {k: float(v) for k, v in doc.parameters.items()}
    ev = lambda v: eval_param_expr(v, params)  # noqa: E731

    solved_sketches: list[SolvedSketchResult] = []
    sketch_faces: dict[str, tuple[SolvedSketchResult, list[Any]]] = {}
    for sk in doc.sketches:
        sres = solve_sketch_constraints(sk, params)
        solved_sketches.append(sres)
        sketch_faces[sk.id] = (sres, compile_sketch_to_ocp_faces(sres))

    body: Any = None
    statuses: list[CadFeatureEvalStatus] = []
    errors: list[str] = []

    for feat in doc.features:
        if not feat.enabled:
            statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=False, ok=True, message="Подавлено"))
            continue
        try:
            if feat.kind in ("extrude", "cut"):
                if not feat.sketch_id or feat.sketch_id not in sketch_faces:
                    raise ValueError(f"Sketch '{feat.sketch_id}' not found")
                sres, faces = sketch_faces[feat.sketch_id]
                if not faces:
                    raise ValueError(f"Sketch '{feat.sketch_id}' produced no closed faces")
                depth = max(0.2, ev(feat.depth_mm))
                nx, ny, nz = plane_normal_3d(sres.plane)
                sgn = -1.0 if feat.direction_sign < 0 else 1.0
                vec = gp_Vec(nx * depth * sgn, ny * depth * sgn, nz * depth * sgn)
                prism_shape: Any = None
                for face in faces:
                    f_work = face
                    if feat.symmetric:
                        tr = gp_Trsf()
                        tr.SetTranslation(gp_Vec(-0.5 * vec.X(), -0.5 * vec.Y(), -0.5 * vec.Z()))
                        f_work = BRepBuilderAPI_Transform(face, tr, True).Shape()
                    p_cur = BRepPrimAPI_MakePrism(f_work, vec).Shape()
                    prism_shape = p_cur if prism_shape is None else BRepAlgoAPI_Fuse(prism_shape, p_cur).Shape()
                if feat.kind == "extrude":
                    body = prism_shape if body is None else BRepAlgoAPI_Fuse(body, prism_shape).Shape()
                else:
                    if body is None:
                        raise ValueError("Cut feature requires an existing solid body")
                    body = BRepAlgoAPI_Cut(body, prism_shape).Shape()
                statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"h={depth:g} мм"))

            elif feat.kind == "revolve":
                if not feat.sketch_id or feat.sketch_id not in sketch_faces:
                    raise ValueError(f"Sketch '{feat.sketch_id}' not found")
                _, faces = sketch_faces[feat.sketch_id]
                if not faces:
                    raise ValueError(f"Sketch '{feat.sketch_id}' produced no closed faces")
                ang_rad = math.radians(max(5.0, min(360.0, ev(feat.revolve_angle_deg))))
                ax_dir = {"X": gp_Dir(1, 0, 0), "Y": gp_Dir(0, 1, 0), "Z": gp_Dir(0, 0, 1)}[feat.revolve_axis]
                axis = gp_Ax1(gp_Pnt(0, 0, 0), ax_dir)
                rev_shape: Any = None
                for face in faces:
                    r_cur = BRepPrimAPI_MakeRevol(face, axis, ang_rad).Shape()
                    rev_shape = r_cur if rev_shape is None else BRepAlgoAPI_Fuse(rev_shape, r_cur).Shape()
                body = rev_shape if body is None else BRepAlgoAPI_Fuse(body, rev_shape).Shape()
                statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"{math.degrees(ang_rad):.0f}°/{feat.revolve_axis}"))

            elif feat.kind == "hole":
                if body is None:
                    raise ValueError("Hole feature requires an existing solid body")
                bmin, bmax = _shape_bbox(body)
                z_top = ev(feat.z_mm) if feat.z_mm != 0.0 else bmax[2]
                depth = (bmax[2] - bmin[2] + 4.0) if feat.through_all else max(0.5, ev(feat.depth_mm))
                tool_sh = _make_hole_tool(
                    ev(feat.x_mm),
                    ev(feat.y_mm),
                    z_top,
                    ev(feat.diameter_mm),
                    depth,
                    ev(feat.counterbore_diameter_mm),
                    ev(feat.counterbore_depth_mm),
                )
                body = BRepAlgoAPI_Cut(body, tool_sh).Shape()
                statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"Ø{ev(feat.diameter_mm):g}"))

            elif feat.kind == "boolean" or feat.kind == "stock_fixture":
                prim = _make_primitive_shape(feat, params)
                if body is None:
                    body = prim
                elif feat.boolean_op == "cut":
                    body = BRepAlgoAPI_Cut(body, prim).Shape()
                elif feat.boolean_op == "common":
                    body = BRepAlgoAPI_Common(body, prim).Shape()
                else:
                    body = BRepAlgoAPI_Fuse(body, prim).Shape()
                statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"{feat.boolean_op}:{feat.primitive_kind}"))

            elif feat.kind == "pattern_linear":
                if body is None:
                    raise ValueError("Pattern feature requires an existing solid body")
                bmin, bmax = _shape_bbox(body)
                x0, y0 = ev(feat.x_mm), ev(feat.y_mm)
                z_top = ev(feat.z_mm) if feat.z_mm != 0.0 else bmax[2]
                sx, sy = ev(feat.spacing_x_mm), ev(feat.spacing_y_mm)
                diam = ev(feat.diameter_mm)
                depth = (bmax[2] - bmin[2] + 4.0) if feat.through_all else max(0.5, ev(feat.depth_mm))
                for ix in range(feat.count_x):
                    for iy in range(feat.count_y):
                        px = x0 + ix * sx
                        py = y0 + iy * sy
                        if feat.pattern_op == "add_boss":
                            from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
                            from OCP.gp import gp_Ax2

                            boss = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(px, py, z_top), gp_Dir(0, 0, 1)), diam * 0.5, depth).Shape()
                            body = BRepAlgoAPI_Fuse(body, boss).Shape()
                        else:
                            t_sh = _make_hole_tool(px, py, z_top, diam, depth)
                            body = BRepAlgoAPI_Cut(body, t_sh).Shape()
                statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"{feat.count_x}×{feat.count_y}"))

            elif feat.kind == "pattern_circular":
                if body is None:
                    raise ValueError("Circular pattern requires an existing solid body")
                bmin, bmax = _shape_bbox(body)
                cx, cy = ev(feat.x_mm), ev(feat.y_mm)
                z_top = ev(feat.z_mm) if feat.z_mm != 0.0 else bmax[2]
                pcd_r = max(1.0, ev(feat.pcd_diameter_mm) * 0.5)
                diam = ev(feat.diameter_mm)
                depth = (bmax[2] - bmin[2] + 4.0) if feat.through_all else max(0.5, ev(feat.depth_mm))
                a_start = math.radians(ev(feat.start_angle_deg))
                for k in range(feat.circular_count):
                    ang = a_start + 2.0 * math.pi * k / feat.circular_count
                    px = cx + pcd_r * math.cos(ang)
                    py = cy + pcd_r * math.sin(ang)
                    if feat.pattern_op == "add_boss":
                        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
                        from OCP.gp import gp_Ax2

                        boss = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(px, py, z_top), gp_Dir(0, 0, 1)), diam * 0.5, depth).Shape()
                        body = BRepAlgoAPI_Fuse(body, boss).Shape()
                    else:
                        t_sh = _make_hole_tool(px, py, z_top, diam, depth)
                        body = BRepAlgoAPI_Cut(body, t_sh).Shape()
                statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"{feat.circular_count}×PCD{pcd_r * 2:g}"))

            elif feat.kind == "fillet":
                if body is None:
                    raise ValueError("Fillet requires an existing solid body")
                rad = max(0.1, ev(feat.radius_mm))
                edges = _select_edges_for_blend(body, feat.edge_filter)
                applied = False
                for scale in (1.0, 0.65, 0.4):
                    try:
                        mk = BRepFilletAPI_MakeFillet(body)
                        for e in edges:
                            mk.Add(rad * scale, e)
                        mk.Build()
                        if mk.IsDone():
                            body = mk.Shape()
                            applied = True
                            statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"R{rad * scale:.2f} ({len(edges)} рёб.)"))
                            break
                    except Exception:
                        continue
                if not applied:
                    statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message="Пропущено (малый зазор кромок)"))

            elif feat.kind == "chamfer":
                if body is None:
                    raise ValueError("Chamfer requires an existing solid body")
                dist = max(0.1, ev(feat.distance_mm))
                edges = _select_edges_for_blend(body, feat.edge_filter)
                applied = False
                for scale in (1.0, 0.65, 0.4):
                    try:
                        mk = BRepFilletAPI_MakeChamfer(body)
                        for e in edges:
                            mk.Add(dist * scale, e)
                        mk.Build()
                        if mk.IsDone():
                            body = mk.Shape()
                            applied = True
                            statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message=f"C{dist * scale:.2f} ({len(edges)} рёб.)"))
                            break
                    except Exception:
                        continue
                if not applied:
                    statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=True, message="Пропущено (малый зазор кромок)"))

        except Exception as exc:
            err_msg = f"{feat.id}: {exc}"
            errors.append(err_msg)
            statuses.append(CadFeatureEvalStatus(id=feat.id, name=feat.name, kind=feat.kind, enabled=True, ok=False, message=str(exc)))

    if body is None:
        errors.append("No 3D solid body produced by CAD feature tree")
        return None, CadBuildResult(
            name=doc.name,
            valid=False,
            parameters=params,
            volume_mm3=0.0,
            surface_area_mm2=0.0,
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(0.0, 0.0, 0.0),
            size_mm=(0.0, 0.0, 0.0),
            face_count=0,
            edge_count=0,
            vertex_count=0,
            solved_sketches=solved_sketches,
            feature_statuses=statuses,
            errors=errors,
        )

    bmin, bmax = _shape_bbox(body)
    vol, area, n_f, n_e, n_v = _shape_props(body)
    verts, indices = _tessellate_shape(body)
    size_xyz = (round(bmax[0] - bmin[0], 3), round(bmax[1] - bmin[1], 3), round(bmax[2] - bmin[2], 3))

    return body, CadBuildResult(
        name=doc.name,
        valid=(len(errors) == 0 and vol > 0.0),
        parameters=params,
        volume_mm3=round(vol, 2),
        surface_area_mm2=round(area, 2),
        bbox_min_mm=(round(bmin[0], 3), round(bmin[1], 3), round(bmin[2], 3)),
        bbox_max_mm=(round(bmax[0], 3), round(bmax[1], 3), round(bmax[2], 3)),
        size_mm=size_xyz,
        face_count=n_f,
        edge_count=n_e,
        vertex_count=n_v,
        solved_sketches=solved_sketches,
        feature_statuses=statuses,
        mesh_vertices=verts,
        mesh_indices=indices,
        errors=errors,
    )


def build_cad_document(doc: CadDocument) -> CadBuildResult:
    """Build parametric 3D CAD document and return mesh & diagnostics."""
    _, res = build_cad_shape(doc)
    return res


def export_cad_shape(shape: Any, out_path: str | Path, fmt: CadExportFormat = "step") -> Path:
    """Export an OpenCASCADE TopoDS_Shape to STEP, IGES, or STL."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f_norm = fmt.strip().lower()
    if f_norm == "step":
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        status = writer.Write(str(p))
        if int(status) != 1:
            raise RuntimeError(f"OpenCASCADE STEP write failed (status={status})")
        return p
    if f_norm == "iges":
        from OCP.IGESControl import IGESControl_Controller, IGESControl_Writer

        IGESControl_Controller.Init_s()
        writer = IGESControl_Writer()
        writer.AddShape(shape)
        writer.ComputeModel()
        if not writer.Write(str(p)):
            raise RuntimeError("OpenCASCADE IGES write failed")
        return p
    if f_norm == "stl":
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.StlAPI import StlAPI_Writer

        BRepMesh_IncrementalMesh(shape, 0.15, False, 0.25, True)
        writer = StlAPI_Writer()
        writer.ASCIIMode = True
        writer.Write(shape, str(p))
        return p
    raise ValueError(f"Unsupported CAD export format '{fmt}'. Choose: step, iges, stl")


__all__ = [
    "CadBuildResult",
    "CadDocument",
    "CadExportFormat",
    "CadFeature",
    "CadFeatureEvalStatus",
    "CadFeatureKind",
    "build_cad_document",
    "build_cad_shape",
    "export_cad_shape",
    "get_cad_presets",
    "list_cad_presets",
]
