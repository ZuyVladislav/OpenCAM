"""CAD/Mesh/DXF geometry importers powered by OpenCASCADE (OCP), Trimesh, and ezdxf."""

from __future__ import annotations

import math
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
    z_min: float = 0.0
    z_max: float = 0.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    is_internal: bool = False
    area: float = 0.0
    triangle_count: int = 0
    suggested_ops: list[str] = Field(default_factory=list)


class BRepEdgeInfo(BaseModel):
    """Analytical OpenCASCADE B-Rep edge / contour chain for visual 3D edge picking."""

    edge_id: int
    curve_type: str  # circle | line | bspline | other
    radius: Optional[float] = None
    diameter: Optional[float] = None
    length_mm: float = 0.0
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    points: list[tuple[float, float, float]] = Field(default_factory=list)


@dataclass
class LoadedPart:
    """Loaded 3D CAD part with optional B-Rep shape, triangulated mesh, and per-face/edge picking maps."""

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

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.bbox_max[0] - self.bbox_min[0],
            self.bbox_max[1] - self.bbox_min[1],
            self.bbox_max[2] - self.bbox_min[2],
        )


def _suggest_ops_for_face(
    stype: str,
    is_internal: bool,
    diameter: Optional[float],
    z_span: float,
    normal: tuple[float, float, float],
) -> list[str]:
    if stype == "cylinder":
        if is_internal:
            ops = ["lathe_id_bore", "lathe_drill"]
            if diameter is not None and diameter <= 24.0:
                ops.append("lathe_tap")
            return ops
        if z_span <= 6.5:
            return ["lathe_od_groove", "lathe_od_finish", "lathe_parting"]
        return ["lathe_od_finish", "lathe_od_thread", "lathe_od_groove", "mill_curved_engrave"]
    if stype == "plane":
        if abs(normal[2]) > 0.9:
            return ["lathe_face", "mill_hsm_adaptive", "mill_rest_machining", "mill_2d_pocket", "mill_2d_contour"]
        return ["mill_3plus2_indexed", "millturn_hex_c_axis", "millturn_engrave_c_axis"]
    if stype in {"cone", "torus"}:
        return ["lathe_od_finish", "mill_curved_engrave", "mill_3d_constant_scallop", "mill_5axis_swarf"]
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
                is_internal = bool(radial_dots and (sum(radial_dots) / len(radial_dots)) < 0.0)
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

            face_catalog.append(
                BRepFaceInfo(
                    face_id=face_id,
                    surface_type=stype,
                    diameter=diameter,
                    radius=radius,
                    radius_start=radius_start,
                    radius_end=radius_end,
                    z_min=z_min,
                    z_max=z_max,
                    center=center,
                    normal=normal,
                    is_internal=is_internal,
                    area=area,
                    triangle_count=int(n_tris),
                    suggested_ops=_suggest_ops_for_face(stype, is_internal, diameter, abs(z_max - z_min), normal),
                )
            )
            offset += n_nodes
            face_id += 1

        explorer.Next()

    return vertices, indices, triangle_face_ids, face_catalog


def extract_brep_edges(shape: Any, max_edges: int = 240) -> list[BRepEdgeInfo]:
    """Extract deduplicated 3D OpenCASCADE B-Rep edges (circles, lines, splines) for visual edge/chain picking."""
    if not HAS_OCP:
        return []
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    edges: list[BRepEdgeInfo] = []
    seen_keys: set[tuple[int, int, int, int, int, int]] = set()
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
            if key in seen_keys:
                explorer.Next()
                continue
            seen_keys.add(key)

            length = sum(
                math.sqrt((pts[k + 1][0] - pts[k][0]) ** 2 + (pts[k + 1][1] - pts[k][1]) ** 2 + (pts[k + 1][2] - pts[k][2]) ** 2)
                for k in range(len(pts) - 1)
            )
            if length < 0.25:
                explorer.Next()
                continue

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

            edges.append(
                BRepEdgeInfo(
                    edge_id=eid,
                    curve_type=cname,
                    radius=rad,
                    diameter=diam,
                    length_mm=round(length, 3),
                    center=center,
                    points=pts,
                )
            )
            eid += 1
        except Exception:
            pass
        explorer.Next()

    return edges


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
    cmin = box.CornerMin()
    cmax = box.CornerMax()
    xmin, ymin, zmin = float(cmin.X()), float(cmin.Y()), float(cmin.Z())
    xmax, ymax, zmax = float(cmax.X()), float(cmax.Y()), float(cmax.Z())

    r_verts, r_idxs, tri_face_ids, face_catalog = extract_brep_face_map(
        shape, linear_deflection=linear_deflection
    )
    edge_catalog = extract_brep_edges(shape)
    if not r_verts or not r_idxs:
        raise ValueError("OpenCASCADE shape produced empty triangulation.")
    mesh = trimesh.Trimesh(
        vertices=np.asarray(r_verts, dtype=np.float64).reshape(-1, 3),
        faces=np.asarray(r_idxs, dtype=np.int64).reshape(-1, 3),
        process=True,
    )
    vol = abs(float(mesh.volume)) if mesh.is_volume else 0.0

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
        },
        render_vertices=r_verts,
        render_indices=r_idxs,
        triangle_face_ids=tri_face_ids,
        face_catalog=face_catalog,
        edge_catalog=edge_catalog,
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


def load_dxf_contours(
    path: str | Path,
    arc_step_deg: float = 5.0,
    layer: Optional[str] = None,
) -> list[list[tuple[float, float]]]:
    """Import 2D polylines/lines/arcs/circles/splines from a DXF file as XY point chains."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DXF file not found: {p}")
    doc = ezdxf.readfile(str(p))
    msp = doc.modelspace()
    chains: list[list[tuple[float, float]]] = []

    for ent in msp:
        if layer and ent.dxf.layer != layer:
            continue
        etype = ent.dxftype()
        if etype == "LINE":
            s = ent.dxf.start
            e = ent.dxf.end
            chains.append([(float(s.x), float(s.y)), (float(e.x), float(e.y))])
        elif etype == "LWPOLYLINE":
            pts = [(float(pt[0]), float(pt[1])) for pt in ent.get_points("xy")]
            if ent.closed and len(pts) >= 2 and pts[0] != pts[-1]:
                pts.append(pts[0])
            if len(pts) >= 2:
                chains.append(pts)
        elif etype == "POLYLINE":
            pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in ent.vertices]
            if ent.is_closed and len(pts) >= 2 and pts[0] != pts[-1]:
                pts.append(pts[0])
            if len(pts) >= 2:
                chains.append(pts)
        elif etype == "CIRCLE":
            c = ent.dxf.center
            r = float(ent.dxf.radius)
            n = max(16, int(math.ceil(360.0 / arc_step_deg)))
            pts = [
                (
                    float(c.x + r * math.cos(2.0 * math.pi * k / n)),
                    float(c.y + r * math.sin(2.0 * math.pi * k / n)),
                )
                for k in range(n + 1)
            ]
            chains.append(pts)
        elif etype == "ARC":
            c = ent.dxf.center
            r = float(ent.dxf.radius)
            a0 = float(ent.dxf.start_angle)
            a1 = float(ent.dxf.end_angle)
            if a1 < a0:
                a1 += 360.0
            n = max(6, int(math.ceil((a1 - a0) / arc_step_deg)))
            pts = [
                (
                    float(c.x + r * math.cos(math.radians(a0 + (a1 - a0) * k / n))),
                    float(c.y + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))),
                )
                for k in range(n + 1)
            ]
            chains.append(pts)
        elif etype == "SPLINE":
            pts = [(float(v.x), float(v.y)) for v in ent.flattening(0.05)]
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
