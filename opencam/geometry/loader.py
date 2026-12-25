"""CAD/Mesh/DXF geometry importers powered by OpenCASCADE (OCP), Trimesh, and ezdxf."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import ezdxf
import numpy as np
import trimesh

try:
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    HAS_OCP = True
except Exception:  # pragma: no cover - optional dependency fallback
    HAS_OCP = False


@dataclass
class LoadedPart:
    """Loaded 3D CAD part with optional B-Rep shape and triangulated mesh."""

    path: Path
    format: str
    mesh: trimesh.Trimesh
    shape: Any = None  # OCP TopoDS_Shape when loaded from STEP
    bbox_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    volume_mm3: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> tuple[float, float, float]:
        return (
            self.bbox_max[0] - self.bbox_min[0],
            self.bbox_max[1] - self.bbox_min[1],
            self.bbox_max[2] - self.bbox_min[2],
        )


def shape_to_trimesh(
    shape: Any,
    linear_deflection: float = 0.08,
    angular_deflection: float = 0.25,
) -> trimesh.Trimesh:
    """Triangulate an OpenCASCADE TopoDS_Shape into a clean Trimesh."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to tessellate STEP shapes.")

    BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    offset = 0

    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _as_face(explorer.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            for i in range(1, n_nodes + 1):
                pt = tri.Node(i).Transformed(trsf)
                vertices.append((pt.X(), pt.Y(), pt.Z()))
            is_rev = face.Orientation() == TopAbs_REVERSED
            n_tris = tri.NbTriangles()
            for j in range(1, n_tris + 1):
                t = tri.Triangle(j)
                i1, i2, i3 = t.Get()
                if is_rev:
                    faces.append((offset + i1 - 1, offset + i3 - 1, offset + i2 - 1))
                else:
                    faces.append((offset + i1 - 1, offset + i2 - 1, offset + i3 - 1))
            offset += n_nodes
        explorer.Next()

    if not vertices or not faces:
        raise ValueError("OpenCASCADE shape produced empty triangulation.")

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )
    return mesh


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

    mesh = shape_to_trimesh(shape, linear_deflection=linear_deflection)
    vol = abs(float(mesh.volume)) if mesh.is_volume else 0.0

    return LoadedPart(
        path=p,
        format="step",
        mesh=mesh,
        shape=shape,
        bbox_min=(float(xmin), float(ymin), float(zmin)),
        bbox_max=(float(xmax), float(ymax), float(zmax)),
        volume_mm3=round(vol, 3),
        metadata={"engine": "OpenCASCADE (OCP)", "faces": int(len(mesh.faces))},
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
