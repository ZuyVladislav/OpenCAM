"""CAD/Mesh/DXF geometry importers powered by OpenCASCADE (OCP), Trimesh, and ezdxf."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import ezdxf
import numpy as np
import trimesh
from pydantic import BaseModel, Field

try:
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GeomAbs import (
        GeomAbs_BSplineCurve,
        GeomAbs_BSplineSurface,
        GeomAbs_Circle,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Line,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    HAS_OCP = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_OCP = False


class BRepFaceInfo(BaseModel):
    """Analytical OpenCASCADE B-Rep face metadata mapped 1-to-1 to viewport triangles."""

    face_id: int
    surface_type: str  # cylinder | plane | cone | torus | sphere | bspline | other
    diameter: Optional[float] = None
    radius: Optional[float] = None
    radius_start: Optional[float] = None
    radius_end: Optional[float] = None
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    depth_mm: float = 0.0
    tilt_angle_deg: float = 0.0
    normal_class: str = "z_planar"  # z_planar | tilted | vertical | axial
    axis_dir: Optional[tuple[float, float, float]] = None
    boundary_xy: list[tuple[float, float]] = Field(default_factory=list)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    is_internal: bool = False
    area: float = 0.0
    triangle_start: int = 0
    triangle_count: int = 0
    adjacent_edge_ids: list[int] = Field(default_factory=list)
    suggested_ops: list[str] = Field(default_factory=list)


class BRepEdgeInfo(BaseModel):
    """Analytical OpenCASCADE B-Rep edge / contour chain for visual 3D edge picking."""

    edge_id: int
    curve_type: str  # circle | line | bspline | other
    radius: Optional[float] = None
    diameter: Optional[float] = None
    length_mm: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    is_closed: bool = False
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    points: list[tuple[float, float, float]] = Field(default_factory=list)
    start_tangent: tuple[float, float, float] = (1.0, 0.0, 0.0)
    end_tangent: tuple[float, float, float] = (1.0, 0.0, 0.0)
    adjacent_face_ids: list[int] = Field(default_factory=list)
    suggested_ops: list[str] = Field(default_factory=list)


class EdgeChainResult(BaseModel):
    """Ordered tangent edge chain or closed contour loop extracted from B-Rep topology."""

    mode: str  # tangent | loop
    seed_edge_id: int
    edge_ids: list[int] = Field(default_factory=list)
    is_closed: bool = False
    total_length_mm: float = 0.0
    max_corner_angle_deg: float = 0.0
    loop_face_id: Optional[int] = None
    adjacent_face_ids: list[int] = Field(default_factory=list)
    z_min: float = 0.0
    z_max: float = 0.0
    polyline_xyz: list[tuple[float, float, float]] = Field(default_factory=list)
    contour_xy: list[tuple[float, float]] = Field(default_factory=list)


class PmiDimensionalTolerance(BaseModel):
    """STEP AP242 dimensional tolerance / ISO limits-and-fits annotation."""

    name: str = ""
    nominal_mm: Optional[float] = None
    plus_mm: Optional[float] = None
    minus_mm: Optional[float] = None
    fit_class: Optional[str] = None
    kind: str = "linear"  # linear | diameter | angular | general
    raw_text: str = ""


class PmiGeometricTolerance(BaseModel):
    """STEP AP242 GD&T geometric tolerance callout (flatness, position, runout, etc.)."""

    characteristic: str
    value_mm: float
    datum_refs: list[str] = Field(default_factory=list)
    raw_text: str = ""


class PmiSurfaceFinish(BaseModel):
    """STEP AP242 surface texture / roughness requirement (Ra or Rz in micrometers)."""

    parameter: str = "Ra"  # Ra | Rz
    value_um: float
    raw_text: str = ""


class PmiThreadCallout(BaseModel):
    """STEP AP242 thread specification callout (e.g. M27x1.5-6h, M16x2-6g, G1/2)."""

    designation: str
    nominal_diameter: Optional[float] = None
    pitch: Optional[float] = None
    tolerance_class: Optional[str] = None
    is_internal: bool = False
    raw_text: str = ""


class PmiDatum(BaseModel):
    """STEP AP242 GD&T datum reference feature (A, B, C, ...)."""

    label: str
    description: str = ""


class PartPmiData(BaseModel):
    """Extracted STEP AP242 PMI / GD&T annotations (gracefully empty when absent)."""

    has_pmi: bool = False
    schema_protocol: str = ""
    source: str = "none"  # xcaf+step_p21 | step_p21 | xcaf | none
    dimensional_tolerances: list[PmiDimensionalTolerance] = Field(default_factory=list)
    geometric_tolerances: list[PmiGeometricTolerance] = Field(default_factory=list)
    surface_finishes: list[PmiSurfaceFinish] = Field(default_factory=list)
    thread_callouts: list[PmiThreadCallout] = Field(default_factory=list)
    datums: list[PmiDatum] = Field(default_factory=list)
    tightest_tolerance_mm: Optional[float] = None
    finest_ra_um: Optional[float] = None


@dataclass
class LoadedPart:
    """Loaded 3D CAD part with optional B-Rep shape, triangulated mesh, PMI, and per-face/edge picking maps."""

    path: Path
    format: str
    mesh: trimesh.Trimesh
    shape: Any = None  # OCP TopoDS_Shape when loaded from STEP
    bbox_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    volume_mm3: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    render_vertices: list[float] = field(default_factory=list)
    render_indices: list[int] = field(default_factory=list)
    triangle_face_ids: list[int] = field(default_factory=list)
    face_catalog: list[BRepFaceInfo] = field(default_factory=list)
    edge_catalog: list[BRepEdgeInfo] = field(default_factory=list)
    pmi: PartPmiData = field(default_factory=PartPmiData)

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.bbox_max[0] - self.bbox_min[0],
            self.bbox_max[1] - self.bbox_min[1],
            self.bbox_max[2] - self.bbox_min[2],
        )


def _extract_face_outer_boundary_xy(face: Any, fallback_verts: list[tuple[float, float, float]]) -> list[tuple[float, float]]:
    """Extract an ordered 2D XY outer contour of a B-Rep face for associative pocket/contour creation."""
    pts: list[tuple[float, float]] = []
    try:
        outer_wire = BRepTools.OuterWire_s(face)
        wexp = BRepTools_WireExplorer(outer_wire, face)
        while wexp.More():
            edge = wexp.Current()
            try:
                curve = BRepAdaptor_Curve(edge)
                u0 = float(curve.FirstParameter())
                u1 = float(curve.LastParameter())
                if math.isfinite(u0) and math.isfinite(u1) and abs(u1 - u0) > 1e-6:
                    ctype = curve.GetType()
                    n_seg = 1 if ctype == GeomAbs_Line else (16 if ctype == GeomAbs_Circle else 8)
                    rev = edge.Orientation() == TopAbs_REVERSED
                    for k in range(n_seg):
                        frac = (n_seg - k) / n_seg if rev else k / n_seg
                        p = curve.Value(u0 + (u1 - u0) * frac)
                        xy = (round(float(p.X()), 3), round(float(p.Y()), 3))
                        if not pts or math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) > 0.05:
                            pts.append(xy)
            except Exception:
                pass
            wexp.Next()
    except Exception:
        pts = []

    if len(pts) >= 3:
        if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.05:
            pts.pop()
        if len(pts) > 64:
            step = max(1, len(pts) // 48)
            pts = pts[::step]
        if len(pts) >= 3:
            return pts

    if fallback_verts:
        xs = [v[0] for v in fallback_verts]
        ys = [v[1] for v in fallback_verts]
        x0, x1 = round(min(xs), 3), round(max(xs), 3)
        y0, y1 = round(min(ys), 3), round(max(ys), 3)
        if (x1 - x0) > 0.2 and (y1 - y0) > 0.2:
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return []


def _classify_face_orientation(
    stype: str,
    normal: tuple[float, float, float],
    axis_dir: Optional[tuple[float, float, float]],
) -> tuple[float, str]:
    """Return (tilt_angle_deg from +Z, normal_class: z_planar|tilted|vertical|axial)."""
    ref = axis_dir if (stype in {"cylinder", "cone"} and axis_dir is not None) else normal
    nz = max(-1.0, min(1.0, abs(float(ref[2]))))
    tilt_deg = round(math.degrees(math.acos(nz)), 1)
    if stype in {"cylinder", "cone"}:
        if tilt_deg <= 5.0:
            return tilt_deg, "axial"
        if tilt_deg >= 85.0:
            return tilt_deg, "vertical"
        return tilt_deg, "tilted"
    if tilt_deg <= 5.0:
        return tilt_deg, "z_planar"
    if tilt_deg >= 85.0:
        return tilt_deg, "vertical"
    return tilt_deg, "tilted"


def _suggest_ops_for_face(
    stype: str,
    is_internal: bool,
    diameter: Optional[float],
    z_span: float,
    normal: tuple[float, float, float],
    tilt_angle_deg: float = 0.0,
) -> list[str]:
    if stype == "cylinder":
        if is_internal:
            ops = ["lathe_drill", "lathe_id_bore"]
            if tilt_angle_deg > 5.0:
                ops.insert(0, "mill_3plus2_indexed")
            else:
                ops.append("mill_2d_pocket")
            if diameter is not None and diameter <= 24.0:
                ops.append("lathe_tap")
            return ops
        if z_span <= 6.5:
            return ["lathe_od_groove", "lathe_od_finish", "mill_2d_contour", "lathe_parting"]
        return ["lathe_od_finish", "lathe_od_thread", "mill_2d_contour", "lathe_od_groove", "mill_curved_engrave"]
    if stype == "plane":
        if tilt_angle_deg <= 5.0:
            return ["lathe_face", "mill_2d_pocket", "mill_2d_contour", "mill_hsm_adaptive", "mill_rest_machining", "mill_chamfer"]
        if tilt_angle_deg >= 85.0:
            return ["mill_2d_contour", "mill_3plus2_indexed", "millturn_hex_c_axis", "mill_chamfer"]
        return ["mill_3plus2_indexed", "mill_chamfer", "millturn_hex_c_axis", "millturn_engrave_c_axis"]
    if stype in {"cone", "torus"}:
        if stype == "cone" and z_span <= 6.0:
            return ["mill_chamfer", "lathe_od_finish", "mill_2d_contour", "mill_3d_constant_scallop"]
        return ["mill_chamfer", "lathe_od_finish", "mill_curved_engrave", "mill_3d_constant_scallop", "mill_5axis_swarf"]
    if stype in {"bspline", "sphere"}:
        return ["mill_3d_constant_scallop", "mill_5axis_surface", "mill_3d_dropcutter"]
    return ["mill_3d_constant_scallop", "mill_5axis_surface", "mill_3d_dropcutter"]


def extract_brep_face_map(
    shape: Any,
    linear_deflection: float = 0.08,
    angular_deflection: float = 0.25,
) -> tuple[list[float], list[int], list[int], list[BRepFaceInfo]]:
    """Tessellate an OpenCASCADE TopoDS_Shape preserving exact 1-to-1 triangle -> B-Rep face_id mapping."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to extract B-Rep face maps.")

    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)

    vertices: list[float] = []
    indices: list[int] = []
    triangle_face_ids: list[int] = []
    face_catalog: list[BRepFaceInfo] = []

    offset = 0
    face_id = 0
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    explorer = TopExp_Explorer(shape, TopAbs_FACE)

    while explorer.More():
        face = _as_face(explorer.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbTriangles() > 0:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            face_verts: list[tuple[float, float, float]] = []
            for i in range(1, n_nodes + 1):
                pt = tri.Node(i).Transformed(trsf)
                vx, vy, vz = float(pt.X()), float(pt.Y()), float(pt.Z())
                face_verts.append((vx, vy, vz))
                vertices.extend([vx, vy, vz])

            is_rev = face.Orientation() == TopAbs_REVERSED
            n_tris = tri.NbTriangles()
            tri_start = len(triangle_face_ids)
            radial_dots: list[float] = []
            tri_normals: list[np.ndarray] = []

            for j in range(1, n_tris + 1):
                t = tri.Triangle(j)
                i1, i2, i3 = t.Get()
                if is_rev:
                    a, b, c = i1 - 1, i3 - 1, i2 - 1
                else:
                    a, b, c = i1 - 1, i2 - 1, i3 - 1
                indices.extend([offset + a, offset + b, offset + c])
                triangle_face_ids.append(face_id)

                p0 = np.asarray(face_verts[a], dtype=np.float64)
                p1 = np.asarray(face_verts[b], dtype=np.float64)
                p2 = np.asarray(face_verts[c], dtype=np.float64)
                nvec = np.cross(p1 - p0, p2 - p0)
                nlen = float(np.linalg.norm(nvec))
                if nlen > 1e-9:
                    nu = nvec / nlen
                    tri_normals.append(nu)
                    mid = (p0 + p1 + p2) / 3.0
                    radial_dots.append(float(nu[0] * mid[0] + nu[1] * mid[1]))

            # Analytical B-Rep properties
            fbox = Bnd_Box()
            BRepBndLib.Add_s(face, fbox)
            fcmin = fbox.CornerMin()
            fcmax = fbox.CornerMax()
            x_min, x_max = round(float(fcmin.X()), 3), round(float(fcmax.X()), 3)
            y_min, y_max = round(float(fcmin.Y()), 3), round(float(fcmax.Y()), 3)
            z_min, z_max = round(float(fcmin.Z()), 3), round(float(fcmax.Z()), 3)

            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            area = round(abs(float(props.Mass())), 3)
            com = props.CentreOfMass()
            center = (round(float(com.X()), 3), round(float(com.Y()), 3), round(float(com.Z()), 3))

            adaptor = BRepAdaptor_Surface(face)
            gtype = adaptor.GetType()
            stype = "other"
            radius: Optional[float] = None
            radius_start: Optional[float] = None
            radius_end: Optional[float] = None
            diameter: Optional[float] = None
            axis_dir: Optional[tuple[float, float, float]] = None
            is_internal = False
            normal = (0.0, 0.0, 1.0)

            if tri_normals:
                avg_n = np.mean(tri_normals, axis=0)
                an_len = float(np.linalg.norm(avg_n))
                if an_len > 1e-9:
                    avg_n = avg_n / an_len
                    normal = (round(float(avg_n[0]), 4), round(float(avg_n[1]), 4), round(float(avg_n[2]), 4))

            if gtype == GeomAbs_Cylinder:
                stype = "cylinder"
                cyl = adaptor.Cylinder()
                radius = round(float(cyl.Radius()), 3)
                diameter = round(radius * 2.0, 3)
                cax = cyl.Axis().Direction()
                axis_dir = (round(float(cax.X()), 4), round(float(cax.Y()), 4), round(float(cax.Z()), 4))
                # Determine internal vs external relative to cylinder axis (works for off-center holes too)
                cloc = cyl.Axis().Location()
                ax_p = np.array([float(cloc.X()), float(cloc.Y()), float(cloc.Z())], dtype=np.float64)
                ax_d = np.array([float(cax.X()), float(cax.Y()), float(cax.Z())], dtype=np.float64)
                cyl_dots: list[float] = []
                for j_idx, nu in enumerate(tri_normals):
                    t_tri = tri.Triangle(j_idx + 1)
                    i1, i2, i3 = t_tri.Get()
                    p_mid = (
                        np.asarray(face_verts[i1 - 1], dtype=np.float64)
                        + np.asarray(face_verts[i2 - 1], dtype=np.float64)
                        + np.asarray(face_verts[i3 - 1], dtype=np.float64)
                    ) / 3.0
                    rel = p_mid - ax_p
                    rad_vec = rel - np.dot(rel, ax_d) * ax_d
                    cyl_dots.append(float(np.dot(nu, rad_vec)))
                is_internal = bool(cyl_dots and (sum(cyl_dots) / len(cyl_dots)) < 0.0)
            elif gtype == GeomAbs_Plane:
                stype = "plane"
                pln = adaptor.Plane()
                ax = pln.Axis().Direction()
                sign = -1.0 if is_rev else 1.0
                normal = (round(float(ax.X()) * sign, 4), round(float(ax.Y()) * sign, 4), round(float(ax.Z()) * sign, 4))
            elif gtype == GeomAbs_Cone:
                stype = "cone"
                cone = adaptor.Cone()
                ax_dir = cone.Axis().Direction()
                axis_dir = (round(float(ax_dir.X()), 4), round(float(ax_dir.Y()), 4), round(float(ax_dir.Z()), 4))
                ax_loc = cone.Axis().Location()
                ref_r = float(cone.RefRadius())
                if abs(ax_dir.Z()) > 0.95:
                    dir_sign = 1.0 if ax_dir.Z() >= 0.0 else -1.0
                    tan_a = math.tan(float(cone.SemiAngle()))
                    loc_z = float(ax_loc.Z())
                    vz_min = min(v[2] for v in face_verts) if face_verts else z_min
                    vz_max = max(v[2] for v in face_verts) if face_verts else z_max
                    r_z0 = abs(ref_r + (vz_min - loc_z) * dir_sign * tan_a)
                    r_z1 = abs(ref_r + (vz_max - loc_z) * dir_sign * tan_a)
                    radius_start = round(r_z0, 3)
                    radius_end = round(r_z1, 3)
                    radius = round(0.5 * (r_z0 + r_z1), 3)
                else:
                    radius = round(ref_r, 3)
                diameter = round(radius * 2.0, 3)
                is_internal = bool(radial_dots and (sum(radial_dots) / len(radial_dots)) < 0.0)
            elif gtype == GeomAbs_Torus:
                stype = "torus"
                tor = adaptor.Torus()
                radius = round(float(tor.MinorRadius()), 3)
                diameter = round(float(tor.MajorRadius()) * 2.0, 3)
            elif gtype == GeomAbs_Sphere:
                stype = "sphere"
                sph = adaptor.Sphere()
                radius = round(float(sph.Radius()), 3)
                diameter = round(radius * 2.0, 3)
            elif gtype == GeomAbs_BSplineSurface:
                stype = "bspline"

            z_span = round(abs(z_max - z_min), 3)
            depth_mm = z_span
            if stype == "cylinder" and axis_dir is not None and face_verts:
                ax_arr = np.asarray(axis_dir, dtype=np.float64)
                projs = [float(v[0] * ax_arr[0] + v[1] * ax_arr[1] + v[2] * ax_arr[2]) for v in face_verts]
                depth_mm = round(max(projs) - min(projs), 3)
            tilt_angle_deg, normal_class = _classify_face_orientation(stype, normal, axis_dir)
            boundary_xy = _extract_face_outer_boundary_xy(face, face_verts)

            face_catalog.append(
                BRepFaceInfo(
                    face_id=face_id,
                    surface_type=stype,
                    diameter=diameter,
                    radius=radius,
                    radius_start=radius_start,
                    radius_end=radius_end,
                    x_min=x_min,
                    x_max=x_max,
                    y_min=y_min,
                    y_max=y_max,
                    z_min=z_min,
                    z_max=z_max,
                    depth_mm=depth_mm,
                    tilt_angle_deg=tilt_angle_deg,
                    normal_class=normal_class,
                    axis_dir=axis_dir,
                    boundary_xy=boundary_xy,
                    center=center,
                    normal=normal,
                    is_internal=is_internal,
                    area=area,
                    triangle_start=tri_start,
                    triangle_count=int(n_tris),
                    suggested_ops=_suggest_ops_for_face(
                        stype, is_internal, diameter, z_span, normal, tilt_angle_deg=tilt_angle_deg
                    ),
                )
            )
            offset += n_nodes
            face_id += 1

        explorer.Next()

    return vertices, indices, triangle_face_ids, face_catalog


def _unit_vec3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (1.0, 0.0, 0.0)
    return (round(v[0] / n, 5), round(v[1] / n, 5), round(v[2] / n, 5))


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def extract_brep_edges(
    shape: Any,
    max_edges: int = 240,
    face_catalog: Optional[list[BRepFaceInfo]] = None,
) -> list[BRepEdgeInfo]:
    """Extract deduplicated 3D OpenCASCADE B-Rep edges with tangents & adjacent face IDs."""
    if not HAS_OCP:
        return []
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face

    # Build deterministic edge_geom_key -> adjacent face_ids by walking each triangulated B-Rep face's edges
    edge_key_to_faces: dict[tuple[int, int, int, int, int, int], set[int]] = {}

    def _edge_geom_key(edge_shape: Any) -> Optional[tuple[int, int, int, int, int, int]]:
        try:
            c = BRepAdaptor_Curve(edge_shape)
            u0 = float(c.FirstParameter())
            u1 = float(c.LastParameter())
            if not math.isfinite(u0) or not math.isfinite(u1) or abs(u1 - u0) < 1e-6:
                return None
            p0 = c.Value(u0)
            pm = c.Value(0.5 * (u0 + u1))
            p1 = c.Value(u1)
            return (
                int(round(float(pm.X()) * 10)),
                int(round(float(pm.Y()) * 10)),
                int(round(float(pm.Z()) * 10)),
                int(round((float(p0.X()) + float(p1.X())) * 5)),
                int(round((float(p0.Y()) + float(p1.Y())) * 5)),
                int(round((float(p0.Z()) + float(p1.Z())) * 5)),
            )
        except Exception:
            return None

    try:
        f_exp = TopExp_Explorer(shape, TopAbs_FACE)
        fid_i = 0
        while f_exp.More():
            fc = _as_face(f_exp.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(fc, loc)
            if tri is not None and tri.NbTriangles() > 0:
                e_sub = TopExp_Explorer(fc, TopAbs_EDGE)
                while e_sub.More():
                    ek = _edge_geom_key(_as_edge(e_sub.Current()))
                    if ek is not None:
                        edge_key_to_faces.setdefault(ek, set()).add(fid_i)
                    e_sub.Next()
                fid_i += 1
            f_exp.Next()
    except Exception:
        edge_key_to_faces = {}

    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    edges: list[BRepEdgeInfo] = []
    seen_keys: dict[tuple[int, int, int, int, int, int], int] = {}
    eid = 0

    while explorer.More() and len(edges) < max_edges:
        edge = _as_edge(explorer.Current())
        try:
            curve = BRepAdaptor_Curve(edge)
            u0 = float(curve.FirstParameter())
            u1 = float(curve.LastParameter())
            if not math.isfinite(u0) or not math.isfinite(u1) or abs(u1 - u0) < 1e-6:
                explorer.Next()
                continue
            ctype = curve.GetType()
            n_pts = 2 if ctype == GeomAbs_Line else (20 if ctype == GeomAbs_Circle else 12)
            pts: list[tuple[float, float, float]] = []
            for k in range(n_pts):
                u = u0 + (u1 - u0) * (k / max(n_pts - 1, 1))
                p = curve.Value(u)
                pts.append((round(float(p.X()), 3), round(float(p.Y()), 3), round(float(p.Z()), 3)))
            if len(pts) < 2:
                explorer.Next()
                continue
            p_start, p_end = pts[0], pts[-1]
            p_mid = pts[len(pts) // 2]
            key = (
                int(round(p_mid[0] * 10)),
                int(round(p_mid[1] * 10)),
                int(round(p_mid[2] * 10)),
                int(round((p_start[0] + p_end[0]) * 5)),
                int(round((p_start[1] + p_end[1]) * 5)),
                int(round((p_start[2] + p_end[2]) * 5)),
            )
            ek_exact = _edge_geom_key(edge)
            adj_set = set(edge_key_to_faces.get(key, set()))
            if ek_exact is not None:
                adj_set |= set(edge_key_to_faces.get(ek_exact, set()))
            adj_fids = sorted(adj_set)
            if key in seen_keys:
                prev_idx = seen_keys[key]
                merged = sorted(set(edges[prev_idx].adjacent_face_ids) | adj_set)
                edges[prev_idx].adjacent_face_ids = merged
                explorer.Next()
                continue

            length = sum(_dist3(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
            if length < 0.25:
                explorer.Next()
                continue

            seen_keys[key] = len(edges)
            cname = "other"
            rad: Optional[float] = None
            diam: Optional[float] = None
            center = p_mid
            if ctype == GeomAbs_Circle:
                cname = "circle"
                circ = curve.Circle()
                rad = round(float(circ.Radius()), 3)
                diam = round(rad * 2.0, 3)
                loc = circ.Location()
                center = (round(float(loc.X()), 3), round(float(loc.Y()), 3), round(float(loc.Z()), 3))
            elif ctype == GeomAbs_Line:
                cname = "line"
                center = (
                    round(0.5 * (p_start[0] + p_end[0]), 3),
                    round(0.5 * (p_start[1] + p_end[1]), 3),
                    round(0.5 * (p_start[2] + p_end[2]), 3),
                )
            elif ctype == GeomAbs_BSplineCurve:
                cname = "bspline"

            # Unit tangents at start and end of edge polyline
            start_tan = _unit_vec3(
                (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2])
            )
            end_tan = _unit_vec3(
                (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1], pts[-1][2] - pts[-2][2])
            )

            ez_vals = [pt[2] for pt in pts]
            is_closed = bool(ctype == GeomAbs_Circle or _dist3(pts[0], pts[-1]) < 0.15)
            edge_ops = ["mill_2d_contour", "mill_chamfer", "mill_curved_engrave"]
            if cname == "circle" and diam is not None and diam <= 40.0:
                edge_ops.insert(1, "lathe_drill")

            edges.append(
                BRepEdgeInfo(
                    edge_id=eid,
                    curve_type=cname,
                    radius=rad,
                    diameter=diam,
                    length_mm=round(length, 3),
                    z_min=round(min(ez_vals), 3),
                    z_max=round(max(ez_vals), 3),
                    is_closed=is_closed,
                    center=center,
                    points=pts,
                    start_tangent=start_tan,
                    end_tangent=end_tan,
                    adjacent_face_ids=adj_fids,
                    suggested_ops=edge_ops,
                )
            )
            eid += 1
        except Exception:
            pass
        explorer.Next()

    if face_catalog:
        face_by_id = {f.face_id: f for f in face_catalog}
        for e in edges:
            for fid in e.adjacent_face_ids:
                f_obj = face_by_id.get(fid)
                if f_obj is not None and e.edge_id not in f_obj.adjacent_edge_ids:
                    f_obj.adjacent_edge_ids.append(e.edge_id)

    return edges


def _edge_oriented_endpoints(
    edge: BRepEdgeInfo,
    reversed_dir: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return (start_pt, end_pt, start_tangent, end_tangent) respecting traversal direction."""
    pts = edge.points
    if not pts:
        z = (0.0, 0.0, 0.0)
        return z, z, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    st = edge.start_tangent
    et = edge.end_tangent
    if len(pts) >= 2 and st == (1.0, 0.0, 0.0) and et == (1.0, 0.0, 0.0):
        st = _unit_vec3((pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]))
        et = _unit_vec3((pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1], pts[-1][2] - pts[-2][2]))
    if not reversed_dir:
        return pts[0], pts[-1], st, et
    return (
        pts[-1],
        pts[0],
        (-et[0], -et[1], -et[2]),
        (-st[0], -st[1], -st[2]),
    )


def _angle_between_unit_deg(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    return math.degrees(math.acos(dot))


def _assemble_chain_result(
    mode: str,
    seed_edge_id: int,
    ordered_chain: list[tuple[BRepEdgeInfo, bool]],
    *,
    is_closed: bool,
    max_corner_angle_deg: float,
    loop_face_id: Optional[int] = None,
) -> EdgeChainResult:
    polyline: list[tuple[float, float, float]] = []
    edge_ids: list[int] = []
    total_len = 0.0
    adj_faces: set[int] = set()

    for edge, is_rev in ordered_chain:
        edge_ids.append(edge.edge_id)
        total_len += float(edge.length_mm)
        adj_faces.update(edge.adjacent_face_ids)
        pts = list(reversed(edge.points)) if is_rev else list(edge.points)
        for p in pts:
            if not polyline or _dist3(polyline[-1], p) > 0.02:
                polyline.append(p)

    if is_closed and len(polyline) >= 3 and _dist3(polyline[0], polyline[-1]) > 0.02:
        polyline.append(polyline[0])

    contour_xy: list[tuple[float, float]] = []
    for p in polyline:
        xy = (round(p[0], 3), round(p[1], 3))
        if not contour_xy or math.hypot(xy[0] - contour_xy[-1][0], xy[1] - contour_xy[-1][1]) > 0.02:
            contour_xy.append(xy)
    if len(contour_xy) >= 2 and math.hypot(contour_xy[0][0] - contour_xy[-1][0], contour_xy[0][1] - contour_xy[-1][1]) < 0.05:
        contour_xy.pop()

    z_vals = [p[2] for p in polyline] or [0.0]
    return EdgeChainResult(
        mode=mode,
        seed_edge_id=seed_edge_id,
        edge_ids=edge_ids,
        is_closed=is_closed,
        total_length_mm=round(total_len, 3),
        max_corner_angle_deg=round(max_corner_angle_deg, 2),
        loop_face_id=loop_face_id,
        adjacent_face_ids=sorted(adj_faces),
        z_min=round(min(z_vals), 3),
        z_max=round(max(z_vals), 3),
        polyline_xyz=polyline,
        contour_xy=contour_xy,
    )


def select_tangent_chain(
    edges: list[BRepEdgeInfo],
    seed_edge_id: int,
    *,
    max_angle_deg: float = 25.0,
    endpoint_tol_mm: float = 0.25,
) -> EdgeChainResult:
    """Auto-collect a tangent-continuous chain of B-Rep edges starting from `seed_edge_id`."""
    if not math.isfinite(float(max_angle_deg)) or not (0.0 <= float(max_angle_deg) <= 180.0):
        raise ValueError(f"max_angle_deg must be finite and in [0, 180] (got {max_angle_deg!r}).")
    if not math.isfinite(float(endpoint_tol_mm)) or not (0.0 < float(endpoint_tol_mm) <= 50.0):
        raise ValueError(f"endpoint_tol_mm must be finite and in (0, 50] (got {endpoint_tol_mm!r}).")
    edge_by_id = {e.edge_id: e for e in edges}
    if seed_edge_id not in edge_by_id:
        raise KeyError(f"Unknown edge_id {seed_edge_id}")
    seed = edge_by_id[seed_edge_id]
    if seed.is_closed or not seed.points:
        return _assemble_chain_result("tangent", seed_edge_id, [(seed, False)], is_closed=seed.is_closed, max_corner_angle_deg=0.0)

    chain: list[tuple[BRepEdgeInfo, bool]] = [(seed, False)]
    visited: set[int] = {seed.edge_id}
    max_corner = 0.0
    is_closed = False

    def find_next(
        anchor_pt: tuple[float, float, float],
        anchor_tan: tuple[float, float, float],
    ) -> Optional[tuple[BRepEdgeInfo, bool, float]]:
        best: Optional[tuple[BRepEdgeInfo, bool, float]] = None
        for cand in edges:
            if cand.edge_id in visited or cand.is_closed or len(cand.points) < 2:
                continue
            for rev in (False, True):
                cs, _, ct_start, _ = _edge_oriented_endpoints(cand, rev)
                if _dist3(anchor_pt, cs) <= endpoint_tol_mm:
                    ang = _angle_between_unit_deg(anchor_tan, ct_start)
                    if ang <= max_angle_deg + 1e-3:
                        if best is None or ang < best[2]:
                            best = (cand, rev, ang)
        return best

    # Grow forward from tail
    while True:
        head_pt, _, _, _ = _edge_oriented_endpoints(chain[0][0], chain[0][1])
        _, tail_pt, _, tail_tan = _edge_oriented_endpoints(chain[-1][0], chain[-1][1])
        if len(chain) >= 2 and _dist3(tail_pt, head_pt) <= endpoint_tol_mm:
            is_closed = True
            break
        nxt = find_next(tail_pt, tail_tan)
        if nxt is None:
            break
        cand, rev, ang = nxt
        chain.append((cand, rev))
        visited.add(cand.edge_id)
        max_corner = max(max_corner, ang)

    # Grow backward from head if chain is still open
    if not is_closed:
        while True:
            head_pt, _, head_tan, _ = _edge_oriented_endpoints(chain[0][0], chain[0][1])
            _, tail_pt, _, _ = _edge_oriented_endpoints(chain[-1][0], chain[-1][1])
            if len(chain) >= 2 and _dist3(tail_pt, head_pt) <= endpoint_tol_mm:
                is_closed = True
                break
            back_tan = (-head_tan[0], -head_tan[1], -head_tan[2])
            prv = find_next(head_pt, back_tan)
            if prv is None:
                break
            cand, rev, ang = prv
            # Reverse `cand` so its end connects into `head_pt`
            chain.insert(0, (cand, not rev))
            visited.add(cand.edge_id)
            max_corner = max(max_corner, ang)

    head_pt, _, _, _ = _edge_oriented_endpoints(chain[0][0], chain[0][1])
    _, tail_pt, _, _ = _edge_oriented_endpoints(chain[-1][0], chain[-1][1])
    if len(chain) >= 2 and _dist3(tail_pt, head_pt) <= endpoint_tol_mm:
        is_closed = True

    return _assemble_chain_result(
        "tangent",
        seed_edge_id,
        chain,
        is_closed=is_closed,
        max_corner_angle_deg=max_corner,
    )


def select_loop(
    edges: list[BRepEdgeInfo],
    seed_edge_id: int,
    *,
    preferred_face_id: Optional[int] = None,
    endpoint_tol_mm: float = 0.25,
) -> EdgeChainResult:
    """Auto-collect a closed contour edge loop containing `seed_edge_id` (face-wire first, then coplanar graph BFS)."""
    if not math.isfinite(float(endpoint_tol_mm)) or not (0.0 < float(endpoint_tol_mm) <= 50.0):
        raise ValueError(f"endpoint_tol_mm must be finite and in (0, 50] (got {endpoint_tol_mm!r}).")
    edge_by_id = {e.edge_id: e for e in edges}
    if seed_edge_id not in edge_by_id:
        raise KeyError(f"Unknown edge_id {seed_edge_id}")
    seed = edge_by_id[seed_edge_id]
    if seed.is_closed or not seed.points:
        fid = preferred_face_id if preferred_face_id in seed.adjacent_face_ids else (
            seed.adjacent_face_ids[0] if seed.adjacent_face_ids else None
        )
        return _assemble_chain_result(
            "loop",
            seed_edge_id,
            [(seed, False)],
            is_closed=seed.is_closed,
            max_corner_angle_deg=0.0,
            loop_face_id=fid,
        )

    def _bfs_loop_in_pool(pool: list[BRepEdgeInfo]) -> Optional[list[tuple[BRepEdgeInfo, bool]]]:
        start_pt, end_pt, _, _ = _edge_oriented_endpoints(seed, False)
        # Queue elements: (current_pt, path=[(edge, rev), ...], visited_ids)
        queue: list[tuple[tuple[float, float, float], list[tuple[BRepEdgeInfo, bool]], frozenset[int]]] = [
            (end_pt, [(seed, False)], frozenset({seed.edge_id}))
        ]
        max_depth = min(len(pool), 48)
        visited_states = 0
        while queue and visited_states < 4000:
            cur_pt, path, vis = queue.pop(0)
            visited_states += 1
            if len(path) >= 2 and _dist3(cur_pt, start_pt) <= endpoint_tol_mm:
                return path
            if len(path) >= max_depth:
                continue
            for cand in pool:
                if cand.edge_id in vis or cand.is_closed or len(cand.points) < 2:
                    continue
                for rev in (False, True):
                    cs, ce, _, _ = _edge_oriented_endpoints(cand, rev)
                    if _dist3(cur_pt, cs) <= endpoint_tol_mm:
                        queue.append((ce, path + [(cand, rev)], vis | {cand.edge_id}))
        return None

    # 1) Try face-wire loops on adjacent faces (preferred_face_id first; for horizontal edges prefer Z-planar face)
    cand_faces: list[int] = []
    if preferred_face_id is not None and preferred_face_id in seed.adjacent_face_ids:
        cand_faces.append(preferred_face_id)
    seed_is_horiz = abs(seed.z_max - seed.z_min) <= 0.15
    rem_faces = [fid for fid in seed.adjacent_face_ids if fid not in cand_faces]
    if seed_is_horiz and len(rem_faces) > 1:
        def _face_z_span(fid: int) -> float:
            fe = [e for e in edges if fid in e.adjacent_face_ids]
            if not fe:
                return 1e9
            return max(e.z_max for e in fe) - min(e.z_min for e in fe)
        rem_faces.sort(key=_face_z_span)
    cand_faces.extend(rem_faces)

    found_chain: Optional[list[tuple[BRepEdgeInfo, bool]]] = None
    loop_fid: Optional[int] = None
    for fid in cand_faces:
        face_edges = [e for e in edges if fid in e.adjacent_face_ids]
        if len(face_edges) < 2:
            continue
        res = _bfs_loop_in_pool(face_edges)
        if res is not None:
            found_chain = res
            loop_fid = fid
            break

    # 2) Fallback: coplanar Z-level pool, then full edge graph
    if found_chain is None:
        z_ref = 0.5 * (seed.z_min + seed.z_max)
        coplanar_pool = [
            e for e in edges
            if abs(e.z_min - z_ref) <= 0.5 and abs(e.z_max - z_ref) <= 0.5
        ]
        if len(coplanar_pool) >= 3:
            found_chain = _bfs_loop_in_pool(coplanar_pool)
    if found_chain is None:
        found_chain = _bfs_loop_in_pool(edges)

    if found_chain is None:
        # Fallback to widest tangent chain if graph is genuinely open
        return select_tangent_chain(edges, seed_edge_id, max_angle_deg=95.0, endpoint_tol_mm=endpoint_tol_mm).model_copy(
            update={"mode": "loop"}
        )

    max_corner = 0.0
    for idx in range(len(found_chain)):
        e_cur, r_cur = found_chain[idx]
        e_nxt, r_nxt = found_chain[(idx + 1) % len(found_chain)]
        _, _, _, et = _edge_oriented_endpoints(e_cur, r_cur)
        _, _, st, _ = _edge_oriented_endpoints(e_nxt, r_nxt)
        max_corner = max(max_corner, _angle_between_unit_deg(et, st))

    return _assemble_chain_result(
        "loop",
        seed_edge_id,
        found_chain,
        is_closed=True,
        max_corner_angle_deg=max_corner,
        loop_face_id=loop_fid,
    )


def build_part_topology_map(loaded: LoadedPart) -> dict[str, Any]:
    """Return full B-Rep topology map (faces with normals/areas/triangles + edges with polylines/adjacencies)."""
    faces_out: list[dict[str, Any]] = []
    for f in loaded.face_catalog:
        fd = f.model_dump()
        fd["triangle_range"] = [f.triangle_start, f.triangle_start + f.triangle_count]
        faces_out.append(fd)
    return {
        "format": loaded.format,
        "face_count": len(faces_out),
        "edge_count": len(loaded.edge_catalog),
        "triangle_count": len(loaded.triangle_face_ids),
        "bbox_min": list(loaded.bbox_min),
        "bbox_max": list(loaded.bbox_max),
        "faces": faces_out,
        "edges": [e.model_dump() for e in loaded.edge_catalog],
        "triangle_face_ids": loaded.triangle_face_ids,
    }


def shape_to_trimesh(
    shape: Any,
    linear_deflection: float = 0.08,
    angular_deflection: float = 0.25,
) -> trimesh.Trimesh:
    """Triangulate an OpenCASCADE TopoDS_Shape into a clean Trimesh."""
    verts, idxs, _, _ = extract_brep_face_map(
        shape,
        linear_deflection=linear_deflection,
        angular_deflection=angular_deflection,
    )
    if not verts or not idxs:
        raise ValueError("OpenCASCADE shape produced empty triangulation.")

    return trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64).reshape(-1, 3),
        faces=np.asarray(idxs, dtype=np.int64).reshape(-1, 3),
        process=True,
    )


_STEP_ENTITY_RE = re.compile(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*?)\)\s*;", re.DOTALL)
_STEP_COMPLEX_RE = re.compile(r"#(\d+)\s*=\s*\((.*?)\)\s*;", re.DOTALL)
_STEP_STR_RE = re.compile(r"'((?:[^']|'')*)'")
_STEP_REF_RE = re.compile(r"#(\d+)")
_STEP_NUM_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?")

_GDT_ENTITY_MAP: dict[str, str] = {
    "FLATNESS_TOLERANCE": "flatness",
    "ROUNDNESS_TOLERANCE": "roundness",
    "CYLINDRICITY_TOLERANCE": "cylindricity",
    "CONCENTRICITY_TOLERANCE": "concentricity",
    "COAXIALITY_TOLERANCE": "concentricity",
    "POSITION_TOLERANCE": "position",
    "PERPENDICULARITY_TOLERANCE": "perpendicularity",
    "PARALLELISM_TOLERANCE": "parallelism",
    "CIRCULAR_RUNOUT_TOLERANCE": "runout",
    "RUNOUT_TOLERANCE": "runout",
    "TOTAL_RUNOUT_TOLERANCE": "total_runout",
    "SURFACE_PROFILE_TOLERANCE": "profile",
    "LINE_PROFILE_TOLERANCE": "profile",
    "SYMMETRY_TOLERANCE": "symmetry",
    "ANGULARITY_TOLERANCE": "angularity",
}

_ROUGHNESS_RE = re.compile(
    r"\b(Ra|Rz)\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(?:um|µm|μm|mcm)?\b",
    re.IGNORECASE,
)
_METRIC_THREAD_RE = re.compile(
    r"\b(M|Tr)\s*(\d+(?:\.\d+)?)\s*(?:[xX×]\s*(\d+(?:\.\d+)?))?(?:\s*[-–]\s*([0-9][A-Za-z](?:[0-9][A-Za-z])?))?\b"
)
_PIPE_THREAD_RE = re.compile(r"\b(G|R|Rp|Rc|NPT)\s*(\d+/\d+|\d+(?:\.\d+)?)\b")
_PLUS_MINUS_TEXT_RE = re.compile(
    r"(?:([ØDøR])\s*(\d+(?:\.\d+)?)\s*)?(?:±|\+/-)\s*(\d+(?:\.\d+)?)"
)
_ASYM_TOL_TEXT_RE = re.compile(
    r"(?:([ØDø])\s*)?(\d+(?:\.\d+)?)\s*\+(\d+(?:\.\d+)?)\s*/\s*-(\d+(?:\.\d+)?)"
)
_ISO_FIT_TEXT_RE = re.compile(
    r"(?:([ØDø])\s*)?(\d+(?:\.\d+)?)\s*([A-Za-z]{1,2}\d{1,2})\b"
)
_ISO_FIT_PREFIXED_LETTERS = {
    "A", "B", "C", "CD", "D", "E", "EF", "F", "FG", "G", "H", "J", "JS", "K", "M", "N", "P", "R", "S", "T", "U", "V", "X", "Y", "Z",
}
_ISO_FIT_BARE_LETTERS = {"D", "E", "F", "G", "H", "JS", "K", "N", "P", "R", "S"}

# Standard ISO 286 approximate IT grade width (mm) for 18..50 mm nominal band when numeric limits are omitted
_ISO_IT_WIDTH_MM: dict[int, float] = {
    5: 0.009,
    6: 0.016,
    7: 0.025,
    8: 0.039,
    9: 0.062,
    10: 0.100,
    11: 0.160,
}


def _step_unescape(s: str) -> str:
    return s.replace("''", "'").strip()


def _parse_step_strings(args: str) -> list[str]:
    return [_step_unescape(m.group(1)) for m in _STEP_STR_RE.finditer(args)]


def _iter_step_statements(data_text: str) -> list[tuple[int, str]]:
    """Lex ISO-10303-21 DATA entities safely respecting single-quoted strings ('...''...') and /* comments */."""
    stmts: list[tuple[int, str]] = []
    n = len(data_text)
    i = 0
    while i < n:
        ch = data_text[i]
        if ch == "/" and i + 1 < n and data_text[i + 1] == "*":
            end_c = data_text.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        if ch != "#":
            i += 1
            continue
        j = i + 1
        while j < n and data_text[j].isdigit():
            j += 1
        if j == i + 1:
            i += 1
            continue
        eid = int(data_text[i + 1 : j])
        k = j
        while k < n and data_text[k].isspace():
            k += 1
        if k >= n or data_text[k] != "=":
            i = j
            continue
        start = k + 1
        cur = start
        in_str = False
        while cur < n:
            c = data_text[cur]
            if in_str:
                if c == "'":
                    if cur + 1 < n and data_text[cur + 1] == "'":
                        cur += 2
                        continue
                    in_str = False
                cur += 1
            else:
                if c == "'":
                    in_str = True
                    cur += 1
                elif c == "/" and cur + 1 < n and data_text[cur + 1] == "*":
                    end_c = data_text.find("*/", cur + 2)
                    cur = n if end_c < 0 else end_c + 2
                elif c == ";":
                    stmts.append((eid, data_text[start:cur].strip()))
                    cur += 1
                    break
                else:
                    cur += 1
        i = cur
    return stmts


def _detect_step_length_scales(
    entities: dict[int, tuple[str, str]],
    complex_entities: dict[int, str],
) -> tuple[float, dict[int, float]]:
    """Detect STEP length unit scale factor to mm (handles INCH=25.4, METRE=1000.0, MILLIMETRE=1.0)."""
    unit_scales: dict[int, float] = {}
    for eid, (ename, args) in entities.items():
        up = f"{ename}({args})".upper()
        if "CONVERSION_BASED_UNIT" in up and "'INCH'" in up:
            unit_scales[eid] = 25.4
        elif ename == "SI_UNIT" and ".METRE." in up:
            unit_scales[eid] = 1.0 if ".MILLI." in up else 1000.0
    for cid, body in complex_entities.items():
        up = body.upper()
        if "LENGTH_UNIT" in up:
            if "'INCH'" in up or "INCH" in up and "CONVERSION_BASED_UNIT" in up:
                unit_scales[cid] = 25.4
            elif "SI_UNIT" in up and ".METRE." in up:
                unit_scales[cid] = 1.0 if ".MILLI." in up else 1000.0
    default_scale = 1.0
    if 25.4 in unit_scales.values() and 1.0 not in unit_scales.values():
        default_scale = 25.4
    elif 1000.0 in unit_scales.values() and 1.0 not in unit_scales.values():
        default_scale = 1000.0
    return default_scale, unit_scales


def _parse_measure_value(
    entity_id: int,
    entities: dict[int, tuple[str, str]],
    default_scale: float = 1.0,
    unit_scales: Optional[dict[int, float]] = None,
) -> Optional[float]:
    ent = entities.get(entity_id)
    if ent is None:
        return None
    ename, args = ent
    if "MEASURE" in ename or "VALUE" in ename:
        scale = default_scale
        if unit_scales:
            for r in _STEP_REF_RE.findall(args):
                rid = int(r)
                if rid in unit_scales:
                    scale = unit_scales[rid]
                    break
        # Look inside LENGTH_MEASURE(0.02) or plain first numeric arg
        m_wrap = re.search(r"[A-Z0-9_]*MEASURE\s*\(\s*(" + _STEP_NUM_RE.pattern + r")\s*\)", args)
        if m_wrap:
            return float(m_wrap.group(1)) * scale
        # Strip string literals & entity refs before searching plain numbers
        cleaned = _STEP_STR_RE.sub("", args)
        cleaned = _STEP_REF_RE.sub("", cleaned)
        nums = _STEP_NUM_RE.findall(cleaned)
        if nums:
            return float(nums[0]) * scale
    return None


def _parse_xcaf_pmi(path: Path) -> tuple[list[PmiDimensionalTolerance], list[PmiGeometricTolerance], list[PmiDatum]]:
    """Optional OpenCASCADE XCAF STEP AP242 GD&T reader (safely degrades when OCP/XCAF PMI absent)."""
    dim_tols: list[PmiDimensionalTolerance] = []
    geom_tols: list[PmiGeometricTolerance] = []
    datums: list[PmiDatum] = []
    if not HAS_OCP:
        return dim_tols, geom_tols, datums
    try:
        from OCP.STEPCAFControl import STEPCAFControl_Reader
        from OCP.TCollection import TCollection_ExtendedString
        from OCP.TDF import TDF_LabelSequence
        from OCP.TDocStd import TDocStd_Document
        from OCP.XCAFDoc import XCAFDoc_DocumentTool

        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
        reader = STEPCAFControl_Reader()
        if hasattr(reader, "SetGDTMode"):
            reader.SetGDTMode(True)
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            return dim_tols, geom_tols, datums
        if not reader.Transfer(doc):
            return dim_tols, geom_tols, datums

        dtool = XCAFDoc_DocumentTool.DimTolTool_s(doc.Main())
        d_labels = TDF_LabelSequence()
        dtool.GetDatumLabels(d_labels)
        for idx in range(1, d_labels.Length() + 1):
            lbl = d_labels.Value(idx)
            try:
                from OCP.XCAFDoc import XCAFDoc_Datum

                attr = XCAFDoc_Datum()
                if lbl.FindAttribute(XCAFDoc_Datum.GetID_s(), attr):
                    ident = attr.GetObject().GetIdentification()
                    if ident is not None:
                        s_id = ident.ToCString().strip()
                        if s_id:
                            datums.append(PmiDatum(label=s_id, description="XCAF Datum"))
            except Exception:
                continue

        g_labels = TDF_LabelSequence()
        dtool.GetGeomToleranceLabels(g_labels)
        for idx in range(1, g_labels.Length() + 1):
            lbl = g_labels.Value(idx)
            try:
                from OCP.XCAFDoc import XCAFDoc_GeomTolerance

                g_attr = XCAFDoc_GeomTolerance()
                if lbl.FindAttribute(XCAFDoc_GeomTolerance.GetID_s(), g_attr):
                    g_obj = g_attr.GetObject()
                    val = float(g_obj.GetValue())
                    if val > 0.0:
                        gtype = str(g_obj.GetType()).lower()
                        geom_tols.append(
                            PmiGeometricTolerance(
                                characteristic=gtype.replace("xcafdimtolobjects_geomtolerancetype_", ""),
                                value_mm=round(val, 5),
                                raw_text=f"XCAF {gtype} {val:g}",
                            )
                        )
            except Exception:
                continue
    except Exception:
        return dim_tols, geom_tols, datums
    return dim_tols, geom_tols, datums


def extract_step_pmi(path: str | Path) -> PartPmiData:
    """Extract STEP AP242 PMI / GD&T annotations (tolerances, threads, Ra/Rz, datums) with safe fallback."""
    p = Path(path)
    if not p.exists():
        return PartPmiData()

    try:
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return PartPmiData()

    if "ISO-10303-21" not in raw_text[:512]:
        return PartPmiData()

    schema_m = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", raw_text[:4096], re.IGNORECASE)
    schema_raw = schema_m.group(1) if schema_m else ""
    schema_up = schema_raw.upper()
    if "AP242" in schema_up:
        schema_proto = "AP242"
    elif "AUTOMOTIVE_DESIGN" in schema_up or "AP214" in schema_up:
        schema_proto = "AP214"
    elif "CONFIG_CONTROL_DESIGN" in schema_up or "AP203" in schema_up:
        schema_proto = "AP203"
    else:
        schema_proto = schema_raw

    # Optional OpenCASCADE XCAF pass
    xcaf_dims, xcaf_geoms, xcaf_datums = _parse_xcaf_pmi(p)

    # Index Part 21 entities from DATA section with string-safe lexer (handles ';' inside quotes & multiline)
    data_idx = raw_text.find("DATA;")
    data_text = raw_text[data_idx:] if data_idx >= 0 else raw_text
    entities: dict[int, tuple[str, str]] = {}
    complex_entities: dict[int, str] = {}

    for eid, rhs in _iter_step_statements(data_text):
        if rhs.startswith("(") and rhs.endswith(")"):
            complex_entities[eid] = rhs[1:-1]
        else:
            p_open = rhs.find("(")
            p_close = rhs.rfind(")")
            if p_open > 0 and p_close > p_open:
                ename = rhs[:p_open].strip().upper()
                if re.fullmatch(r"[A-Z0-9_]+", ename):
                    entities[eid] = (ename, rhs[p_open + 1 : p_close])

    default_len_scale, unit_scales = _detect_step_length_scales(entities, complex_entities)

    datums: list[PmiDatum] = list(xcaf_datums)
    dim_tols: list[PmiDimensionalTolerance] = list(xcaf_dims)
    geom_tols: list[PmiGeometricTolerance] = list(xcaf_geoms)
    finishes: list[PmiSurfaceFinish] = []
    threads: list[PmiThreadCallout] = []

    datum_by_id: dict[int, str] = {}

    # 1. Datums (DATUM, DATUM_FEATURE)
    for eid, (ename, args) in entities.items():
        if ename in {"DATUM", "DATUM_FEATURE"}:
            strs = [s for s in _parse_step_strings(args) if s]
            # ISO 10303-242 DATUM('name', 'desc', #owner, .F., 'A') -> last short alpha token is label
            label = ""
            for s in reversed(strs):
                if re.fullmatch(r"[A-Z]{1,2}\d?", s):
                    label = s
                    break
            if label:
                datum_by_id[eid] = label
                desc = strs[0] if strs and strs[0] != label else ""
                datums.append(PmiDatum(label=label, description=desc))

    # Map DATUM_REFERENCE / DATUM_SYSTEM to datum labels
    datum_ref_map: dict[int, list[str]] = {}
    for eid, (ename, args) in entities.items():
        if ename in {"DATUM_REFERENCE", "DATUM_REFERENCE_ELEMENT", "DATUM_SYSTEM", "DATUM_REFERENCE_COMPARTMENT"}:
            refs = [int(r) for r in _STEP_REF_RE.findall(args)]
            labels = [datum_by_id[r] for r in refs if r in datum_by_id]
            if labels:
                datum_ref_map[eid] = labels
    for eid, (ename, args) in entities.items():
        if ename in {"DATUM_SYSTEM", "DATUM_REFERENCE_COMPARTMENT"} and eid not in datum_ref_map:
            refs = [int(r) for r in _STEP_REF_RE.findall(args)]
            labels: list[str] = []
            for r in refs:
                labels.extend(datum_ref_map.get(r, []))
            if labels:
                datum_ref_map[eid] = labels

    # 2. Dimensional tolerances (PLUS_MINUS_TOLERANCE, LIMITS_AND_FITS, TOLERANCE_VALUE)
    for eid, (ename, args) in entities.items():
        if ename == "PLUS_MINUS_TOLERANCE":
            refs = [int(r) for r in _STEP_REF_RE.findall(args)]
            plus_v: Optional[float] = None
            minus_v: Optional[float] = None
            nominal_v: Optional[float] = None
            fit_cls: Optional[str] = None
            name = ""
            kind = "linear"
            for r in refs:
                if r not in entities:
                    continue
                rn, rargs = entities[r]
                if rn == "TOLERANCE_VALUE":
                    trefs = [int(x) for x in _STEP_REF_RE.findall(rargs)]
                    vals = [_parse_measure_value(tr, entities, default_len_scale, unit_scales) for tr in trefs]
                    vals_f = [v for v in vals if v is not None]
                    if len(vals_f) >= 2:
                        minus_v = round(min(vals_f[0], vals_f[1]), 5)
                        plus_v = round(max(vals_f[0], vals_f[1]), 5)
                    elif len(vals_f) == 1:
                        plus_v = round(abs(vals_f[0]), 5)
                        minus_v = round(-abs(vals_f[0]), 5)
                elif rn == "LIMITS_AND_FITS":
                    lstrs = [s for s in _parse_step_strings(rargs) if s]
                    # LIMITS_AND_FITS('hole','H','7',...) or ('H7',...)
                    joined = "".join(s for s in lstrs if re.fullmatch(r"[A-Za-z]{1,2}|\d{1,2}", s))
                    m_fit = re.search(r"([A-Za-z]{1,2}\d{1,2})", joined or " ".join(lstrs))
                    if m_fit:
                        fit_cls = m_fit.group(1)
                elif rn in {"DIMENSIONAL_SIZE", "DIMENSIONAL_LOCATION", "DIMENSIONAL_CHARACTERISTIC_REPRESENTATION"}:
                    dstrs = [s for s in _parse_step_strings(rargs) if s]
                    if dstrs:
                        name = dstrs[0]
                        if "diam" in name.lower() or "ø" in name:
                            kind = "diameter"
                    for dr in _STEP_REF_RE.findall(rargs):
                        mv = _parse_measure_value(int(dr), entities, default_len_scale, unit_scales)
                        if mv is not None and mv > 0.0:
                            nominal_v = round(mv, 4)
                            break
            if plus_v is not None or minus_v is not None or fit_cls is not None:
                dim_tols.append(
                    PmiDimensionalTolerance(
                        name=name,
                        nominal_mm=nominal_v,
                        plus_mm=plus_v,
                        minus_mm=minus_v,
                        fit_class=fit_cls,
                        kind=kind,
                        raw_text=f"{ename}({args.strip()})",
                    )
                )

    # 3. Geometric tolerances (simple entities AND AP242 complex entities)
    def _extract_gdt_from_text(ename_key: str, raw_args: str) -> None:
        char = _GDT_ENTITY_MAP.get(ename_key)
        if not char:
            return
        refs = [int(r) for r in _STEP_REF_RE.findall(raw_args)]
        val_mm: Optional[float] = None
        drefs: list[str] = []
        for r in refs:
            if val_mm is None:
                mv = _parse_measure_value(r, entities, default_len_scale, unit_scales)
                if mv is not None and mv > 0.0:
                    val_mm = mv
            if r in datum_by_id:
                drefs.append(datum_by_id[r])
            elif r in datum_ref_map:
                drefs.extend(datum_ref_map[r])
        if val_mm is not None:
            geom_tols.append(
                PmiGeometricTolerance(
                    characteristic=char,
                    value_mm=round(val_mm, 5),
                    datum_refs=list(dict.fromkeys(drefs)),
                    raw_text=f"{ename_key}({val_mm:g})",
                )
            )

    for eid, (ename, args) in entities.items():
        if ename in _GDT_ENTITY_MAP:
            _extract_gdt_from_text(ename, args)

    for cid, body in complex_entities.items():
        body_up = body.upper()
        for gname in _GDT_ENTITY_MAP:
            if gname in body_up:
                _extract_gdt_from_text(gname, body)
                break

    # 4. Textual PMI annotations (roughness Ra/Rz, threads, callout tolerances)
    pmi_text_entities = {
        "SURFACE_TEXTURE",
        "SURFACE_ROUGHNESS",
        "DRAUGHTING_CALLOUT",
        "ANNOTATION_TEXT_OCCURRENCE",
        "TEXT_LITERAL",
        "TEXT_LITERAL_WITH_EXTENT",
        "DESCRIPTIVE_REPRESENTATION_ITEM",
        "PROPERTY_DEFINITION",
        "GENERAL_PROPERTY",
        "THREAD",
    }

    for eid, (ename, args) in entities.items():
        if ename not in pmi_text_entities:
            continue
        for text in _parse_step_strings(args):
            if not text or len(text) < 2:
                continue
            # Roughness Ra / Rz
            for rm in _ROUGHNESS_RE.finditer(text):
                param = "Ra" if rm.group(1).lower() == "ra" else "Rz"
                val = float(rm.group(2).replace(",", "."))
                if 0.01 <= val <= 400.0:
                    finishes.append(PmiSurfaceFinish(parameter=param, value_um=round(val, 3), raw_text=text))

            # Metric / Trapezoidal threads
            for tm in _METRIC_THREAD_RE.finditer(text):
                prefix = tm.group(1)
                nom_d = float(tm.group(2))
                pitch = float(tm.group(3)) if tm.group(3) else None
                tclass = tm.group(4)
                if not (1.0 <= nom_d <= 300.0):
                    continue
                if pitch is not None and not (0.2 <= pitch <= 12.0):
                    continue
                # Require either explicit pitch or tolerance class to avoid false matches like "M3" labels
                if pitch is None and tclass is None:
                    continue
                desig = f"{prefix}{nom_d:g}" + (f"x{pitch:g}" if pitch is not None else "")
                is_int = bool(tclass and any(ch.isupper() for ch in tclass))
                threads.append(
                    PmiThreadCallout(
                        designation=desig,
                        nominal_diameter=nom_d,
                        pitch=pitch,
                        tolerance_class=tclass,
                        is_internal=is_int,
                        raw_text=text,
                    )
                )

            # Pipe threads (G1/2, Rp3/4, NPT1/4)
            for pm in _PIPE_THREAD_RE.finditer(text):
                desig = f"{pm.group(1)}{pm.group(2)}"
                threads.append(PmiThreadCallout(designation=desig, raw_text=text))

            # Textual asymmetric tolerance: "25.0 +0.02/-0.01" or "Ø20 +0.021/-0.000"
            for am in _ASYM_TOL_TEXT_RE.finditer(text):
                sym, nom_s, hi_s, lo_s = am.group(1), am.group(2), am.group(3), am.group(4)
                hi_v = float(hi_s)
                lo_v = -float(lo_s)
                if 0.0 <= hi_v <= 5.0 and -5.0 <= lo_v <= 0.0:
                    dim_tols.append(
                        PmiDimensionalTolerance(
                            name=text,
                            nominal_mm=float(nom_s),
                            plus_mm=round(hi_v, 5),
                            minus_mm=round(lo_v, 5),
                            kind="diameter" if sym in {"Ø", "D", "ø"} else "linear",
                            raw_text=text,
                        )
                    )

            # Textual symmetric +/- tolerance: "Ø25 ±0.02" or "+/-0.05"
            for sm in _PLUS_MINUS_TEXT_RE.finditer(text):
                sym, nom_s, tol_s = sm.group(1), sm.group(2), sm.group(3)
                tv = float(tol_s)
                if 0.0005 <= tv <= 5.0:
                    dim_tols.append(
                        PmiDimensionalTolerance(
                            name=text,
                            nominal_mm=float(nom_s) if nom_s else None,
                            plus_mm=round(tv, 5),
                            minus_mm=round(-tv, 5),
                            kind="diameter" if sym in {"Ø", "D", "ø"} else "linear",
                            raw_text=text,
                        )
                    )

            # Textual ISO fit callout: "Ø20H7", "Ø20 H7", "D30 g6" (reject false hits like "Steel 45 M8", "Sheet 2026 A4")
            for fm in _ISO_FIT_TEXT_RE.finditer(text):
                sym = fm.group(1)
                nom_v = float(fm.group(2))
                fit_s = fm.group(3)
                m_parts = re.fullmatch(r"([A-Za-z]{1,2})(\d{1,2})", fit_s)
                if not m_parts:
                    continue
                letters, grade_s = m_parts.group(1), m_parts.group(2)
                grade = int(grade_s)
                if not (4 <= grade <= 12) or not (1.0 <= nom_v <= 1000.0):
                    continue
                if sym:
                    if letters.upper() not in _ISO_FIT_PREFIXED_LETTERS:
                        continue
                else:
                    # Without explicit Ø/D prefix, require strict ISO 286 fit letters and reasonable bore/shaft size
                    if nom_v > 500.0 or letters.upper() not in _ISO_FIT_BARE_LETTERS:
                        continue
                dim_tols.append(
                    PmiDimensionalTolerance(
                        name=text,
                        nominal_mm=nom_v,
                        fit_class=fit_s,
                        kind="diameter",
                        raw_text=text,
                    )
                )

    # Deduplicate parsed items cleanly
    uniq_datums = list({d.label: d for d in datums}.values())
    uniq_finishes = list({(f.parameter, f.value_um): f for f in finishes}.values())
    uniq_threads = list({(t.designation, t.tolerance_class): t for t in threads}.values())
    uniq_geoms = list({(g.characteristic, g.value_mm, tuple(g.datum_refs)): g for g in geom_tols}.values())
    uniq_dims = list(
        {(d.nominal_mm, d.plus_mm, d.minus_mm, d.fit_class, d.kind): d for d in dim_tols}.values()
    )

    # Aggregate tightest tolerance width and finest surface finish Ra
    tol_widths: list[float] = []
    for d in uniq_dims:
        if d.plus_mm is not None and d.minus_mm is not None:
            w = abs(d.plus_mm - d.minus_mm)
            if w > 0.0:
                tol_widths.append(w)
        elif d.fit_class:
            m_it = re.search(r"(\d+)$", d.fit_class)
            if m_it:
                est = _ISO_IT_WIDTH_MM.get(int(m_it.group(1)))
                if est is not None:
                    tol_widths.append(est)
    for g in uniq_geoms:
        if g.value_mm > 0.0:
            tol_widths.append(g.value_mm)

    ra_vals: list[float] = []
    for f in uniq_finishes:
        if f.parameter == "Ra":
            ra_vals.append(f.value_um)
        elif f.parameter == "Rz":
            ra_vals.append(round(f.value_um / 4.0, 3))

    has_any = bool(uniq_dims or uniq_geoms or uniq_finishes or uniq_threads or uniq_datums)
    has_xcaf = bool(xcaf_dims or xcaf_geoms or xcaf_datums)
    source = "xcaf+step_p21" if (has_xcaf and has_any) else ("step_p21" if has_any else "none")

    return PartPmiData(
        has_pmi=has_any,
        schema_protocol=schema_proto,
        source=source,
        dimensional_tolerances=uniq_dims,
        geometric_tolerances=uniq_geoms,
        surface_finishes=uniq_finishes,
        thread_callouts=uniq_threads,
        datums=uniq_datums,
        tightest_tolerance_mm=round(min(tol_widths), 5) if tol_widths else None,
        finest_ra_um=round(min(ra_vals), 3) if ra_vals else None,
    )


def load_step(path: str | Path, linear_deflection: float = 0.08) -> LoadedPart:
    """Load an ISO-10303 STEP AP203/AP214 file via OpenCASCADE."""
    if not HAS_OCP:
        raise RuntimeError(
            "cadquery-ocp (OCP) is not installed. Install with: pip install 'opencam[cad]'"
        )
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"STEP file not found: {p}")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(p))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP file: {p} (status={status})")
    reader.TransferRoots()
    shape = reader.OneShape()

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        raise ValueError(f"STEP file contains no geometric entities (empty shape): {p}")
    cmin = box.CornerMin()
    cmax = box.CornerMax()
    xmin, ymin, zmin = float(cmin.X()), float(cmin.Y()), float(cmin.Z())
    xmax, ymax, zmax = float(cmax.X()), float(cmax.Y()), float(cmax.Z())

    r_verts, r_idxs, tri_face_ids, face_catalog = extract_brep_face_map(
        shape, linear_deflection=linear_deflection
    )
    edge_catalog = extract_brep_edges(shape, face_catalog=face_catalog)
    if not r_verts or not r_idxs:
        raise ValueError("OpenCASCADE shape produced empty triangulation.")
    mesh = trimesh.Trimesh(
        vertices=np.asarray(r_verts, dtype=np.float64).reshape(-1, 3),
        faces=np.asarray(r_idxs, dtype=np.int64).reshape(-1, 3),
        process=True,
    )
    # Guard against degenerate/infinite OpenCASCADE Bnd_Box (e.g. +/-1e100 from unbounded STEP curves)
    bbox_vals = (xmin, ymin, zmin, xmax, ymax, zmax)
    if not all(math.isfinite(v) and abs(v) < 1e6 for v in bbox_vals):
        mb_min, mb_max = mesh.bounds
        m_vals = (
            float(mb_min[0]),
            float(mb_min[1]),
            float(mb_min[2]),
            float(mb_max[0]),
            float(mb_max[1]),
            float(mb_max[2]),
        )
        if not all(math.isfinite(v) and abs(v) < 1e6 for v in m_vals):
            raise ValueError(f"STEP file has non-finite or unbounded geometry: {p}")
        xmin, ymin, zmin, xmax, ymax, zmax = m_vals
    vol = abs(float(mesh.volume)) if mesh.is_volume else 0.0
    if vol < 1e-6:
        try:
            gprops = GProp_GProps()
            BRepGProp.VolumeProperties_s(shape, gprops)
            brep_vol = abs(float(gprops.Mass()))
            if math.isfinite(brep_vol) and brep_vol > 0.0:
                vol = brep_vol
        except Exception:
            pass
    pmi_data = extract_step_pmi(p)

    return LoadedPart(
        path=p,
        format="step",
        mesh=mesh,
        shape=shape,
        bbox_min=(float(xmin), float(ymin), float(zmin)),
        bbox_max=(float(xmax), float(ymax), float(zmax)),
        volume_mm3=round(vol, 3),
        metadata={
            "engine": "OpenCASCADE (OCP)",
            "faces": int(len(mesh.faces)),
            "brep_faces": len(face_catalog),
            "brep_edges": len(edge_catalog),
            "pmi_detected": pmi_data.has_pmi,
            "step_schema": pmi_data.schema_protocol,
        },
        render_vertices=r_verts,
        render_indices=r_idxs,
        triangle_face_ids=tri_face_ids,
        face_catalog=face_catalog,
        edge_catalog=edge_catalog,
        pmi=pmi_data,
    )


def load_mesh(path: str | Path) -> LoadedPart:
    """Load STL / OBJ / PLY mesh via Trimesh."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Mesh file not found: {p}")
    loaded = trimesh.load(str(p), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.to_geometry()
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Unsupported or empty mesh in {p}")
    bmin, bmax = mesh.bounds
    vol = abs(float(mesh.volume)) if mesh.is_volume else 0.0
    return LoadedPart(
        path=p,
        format=p.suffix.lower().lstrip("."),
        mesh=mesh,
        shape=None,
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        volume_mm3=round(vol, 3),
        metadata={"engine": "Trimesh", "faces": int(len(mesh.faces))},
    )


def load_part(path: str | Path, linear_deflection: float = 0.08) -> LoadedPart:
    """Load any supported 3D CAD/Mesh file (.stp, .step, .stl, .obj, .ply)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".stp", ".step"}:
        return load_step(p, linear_deflection=linear_deflection)
    if ext in {".stl", ".obj", ".ply", ".off"}:
        return load_mesh(p)
    raise ValueError(f"Unsupported 3D part format '{ext}'. Supported: .step, .stp, .stl, .obj, .ply")


_DXF_INSUNITS_TO_MM: dict[int, float] = {
    0: 1.0,       # Unitless (assume mm)
    1: 25.4,      # Inches
    2: 304.8,     # Feet
    4: 1.0,       # Millimeters
    5: 10.0,      # Centimeters
    6: 1000.0,    # Meters
    10: 914.4,    # Yards
}


def _tessellate_dxf_bulge(
    p0: tuple[float, float],
    p1: tuple[float, float],
    bulge: float,
    arc_step_deg: float,
) -> list[tuple[float, float]]:
    """Tessellate a DXF polyline segment with non-zero bulge into XY arc points (excluding p0, including p1)."""
    if abs(bulge) < 1e-9:
        return [p1]
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    chord = math.hypot(dx, dy)
    if chord < 1e-9:
        return [p1]
    theta = 4.0 * math.atan(bulge)  # signed sweep angle in radians (+ = CCW, - = CW)
    half_theta = 0.5 * theta
    sin_half = math.sin(abs(half_theta))
    if sin_half < 1e-9:
        return [p1]
    radius = chord / (2.0 * sin_half)
    # Signed sagitta offset from chord midpoint along left unit normal
    cot_half = math.cos(half_theta) / math.sin(half_theta)
    h = 0.5 * chord * cot_half
    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    nx, ny = -dy / chord, dx / chord
    cx, cy = mx + h * nx, my + h * ny
    a0 = math.atan2(p0[1] - cy, p0[0] - cx)
    n_seg = max(4, int(math.ceil(math.degrees(abs(theta)) / max(1.0, arc_step_deg))))
    pts: list[tuple[float, float]] = []
    for k in range(1, n_seg):
        ang = a0 + theta * (k / n_seg)
        pts.append((float(cx + radius * math.cos(ang)), float(cy + radius * math.sin(ang))))
    pts.append(p1)
    return pts


def load_dxf_contours(
    path: str | Path,
    arc_step_deg: float = 5.0,
    layer: Optional[str] = None,
) -> list[list[tuple[float, float]]]:
    """Import 2D polylines/lines/arcs/circles/splines from a DXF file as XY point chains in mm."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DXF file not found: {p}")
    doc = ezdxf.readfile(str(p))
    insunits = int(doc.header.get("$INSUNITS", 4))
    scale = _DXF_INSUNITS_TO_MM.get(insunits, 1.0)
    msp = doc.modelspace()
    chains: list[list[tuple[float, float]]] = []

    for ent in msp:
        if layer and ent.dxf.layer != layer:
            continue
        etype = ent.dxftype()
        if etype == "LINE":
            s = ent.dxf.start
            e = ent.dxf.end
            chains.append([(float(s.x) * scale, float(s.y) * scale), (float(e.x) * scale, float(e.y) * scale)])
        elif etype == "LWPOLYLINE":
            raw_pts = [(float(pt[0]) * scale, float(pt[1]) * scale, float(pt[2])) for pt in ent.get_points("xyb")]
            if len(raw_pts) >= 2:
                pts: list[tuple[float, float]] = [(raw_pts[0][0], raw_pts[0][1])]
                for idx in range(len(raw_pts) - 1):
                    p0 = (raw_pts[idx][0], raw_pts[idx][1])
                    p1 = (raw_pts[idx + 1][0], raw_pts[idx + 1][1])
                    pts.extend(_tessellate_dxf_bulge(p0, p1, raw_pts[idx][2], arc_step_deg))
                if ent.closed:
                    p_last = (raw_pts[-1][0], raw_pts[-1][1])
                    p_first = (raw_pts[0][0], raw_pts[0][1])
                    if abs(p_last[0] - p_first[0]) > 1e-9 or abs(p_last[1] - p_first[1]) > 1e-9 or abs(raw_pts[-1][2]) > 1e-9:
                        pts.extend(_tessellate_dxf_bulge(p_last, p_first, raw_pts[-1][2], arc_step_deg))
                if len(pts) >= 2:
                    chains.append(pts)
        elif etype == "POLYLINE":
            raw_v = [
                (
                    float(v.dxf.location.x) * scale,
                    float(v.dxf.location.y) * scale,
                    float(getattr(v.dxf, "bulge", 0.0) or 0.0),
                )
                for v in ent.vertices
            ]
            if len(raw_v) >= 2:
                pts = [(raw_v[0][0], raw_v[0][1])]
                for idx in range(len(raw_v) - 1):
                    pts.extend(_tessellate_dxf_bulge((raw_v[idx][0], raw_v[idx][1]), (raw_v[idx + 1][0], raw_v[idx + 1][1]), raw_v[idx][2], arc_step_deg))
                if ent.is_closed:
                    p_last = (raw_v[-1][0], raw_v[-1][1])
                    p_first = (raw_v[0][0], raw_v[0][1])
                    if abs(p_last[0] - p_first[0]) > 1e-9 or abs(p_last[1] - p_first[1]) > 1e-9 or abs(raw_v[-1][2]) > 1e-9:
                        pts.extend(_tessellate_dxf_bulge(p_last, p_first, raw_v[-1][2], arc_step_deg))
                if len(pts) >= 2:
                    chains.append(pts)
        elif etype == "CIRCLE":
            c = ent.dxf.center
            r = float(ent.dxf.radius) * scale
            cx, cy = float(c.x) * scale, float(c.y) * scale
            n = max(16, int(math.ceil(360.0 / arc_step_deg)))
            pts = [
                (
                    float(cx + r * math.cos(2.0 * math.pi * k / n)),
                    float(cy + r * math.sin(2.0 * math.pi * k / n)),
                )
                for k in range(n + 1)
            ]
            chains.append(pts)
        elif etype == "ARC":
            c = ent.dxf.center
            r = float(ent.dxf.radius) * scale
            cx, cy = float(c.x) * scale, float(c.y) * scale
            a0 = float(ent.dxf.start_angle)
            a1 = float(ent.dxf.end_angle)
            if a1 < a0:
                a1 += 360.0
            n = max(6, int(math.ceil((a1 - a0) / arc_step_deg)))
            pts = [
                (
                    float(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n))),
                    float(cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))),
                )
                for k in range(n + 1)
            ]
            chains.append(pts)
        elif etype == "SPLINE":
            pts = [(float(v.x) * scale, float(v.y) * scale) for v in ent.flattening(0.05)]
            if len(pts) >= 2:
                chains.append(pts)

    return _merge_connected_segments(chains)


def _merge_connected_segments(
    chains: list[list[tuple[float, float]]],
    tol: float = 1e-3,
) -> list[list[tuple[float, float]]]:
    """Stitch adjacent LINE/ARC segments into continuous polylines."""
    if not chains:
        return []

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    remaining = [list(c) for c in chains if len(c) >= 2]
    merged: list[list[tuple[float, float]]] = []

    while remaining:
        cur = remaining.pop(0)
        changed = True
        while changed:
            changed = False
            for idx, cand in enumerate(remaining):
                if dist(cur[-1], cand[0]) <= tol:
                    cur.extend(cand[1:])
                    remaining.pop(idx)
                    changed = True
                    break
                if dist(cur[-1], cand[-1]) <= tol:
                    cur.extend(reversed(cand[:-1]))
                    remaining.pop(idx)
                    changed = True
                    break
                if dist(cur[0], cand[-1]) <= tol:
                    cur = cand[:-1] + cur
                    remaining.pop(idx)
                    changed = True
                    break
                if dist(cur[0], cand[0]) <= tol:
                    cur = list(reversed(cand[1:])) + cur
                    remaining.pop(idx)
                    changed = True
                    break
        merged.append(cur)
    return merged
