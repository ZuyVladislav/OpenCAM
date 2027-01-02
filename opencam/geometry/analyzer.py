"""Automatic Feature Recognition (AFR) on OpenCASCADE B-Rep shapes and Trimesh meshes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from .loader import LoadedPart, PartPmiData

try:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_UniformDeflection
    from OCP.GeomAbs import (
        GeomAbs_BSplineSurface,
        GeomAbs_Circle,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Line,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_SurfaceOfExtrusion,
        GeomAbs_SurfaceOfRevolution,
        GeomAbs_Torus,
    )
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS

    try:
        from OCP.collections import (
            IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _EdgeFaceMap,
        )
    except Exception:  # pragma: no cover
        from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape as _EdgeFaceMap

    HAS_OCP = True
except Exception:  # pragma: no cover
    HAS_OCP = False


ISO_METRIC_THREADS: dict[float, float] = {
    6.0: 1.0,
    8.0: 1.25,
    10.0: 1.5,
    12.0: 1.75,
    14.0: 2.0,
    16.0: 2.0,
    18.0: 1.5,
    20.0: 2.5,
    22.0: 1.5,
    24.0: 2.0,
    27.0: 1.5,
    30.0: 2.0,
    33.0: 2.0,
    36.0: 2.0,
    42.0: 2.0,
    48.0: 2.0,
}


class ProfilePoint(BaseModel):
    z: float
    radius: float
    arc: str | None = None  # "cw" | "ccw" | None for segment ending at this point
    arc_r: float | None = None
    arc_zc: float | None = None
    arc_rc: float | None = None


class DetectedCylinder(BaseModel):
    diameter: float
    z_start: float
    z_end: float
    is_internal: bool = False
    axis_offset: float = 0.0

    @property
    def length(self) -> float:
        return abs(self.z_end - self.z_start)


class DetectedCone(BaseModel):
    d1: float
    d2: float
    z1: float
    z2: float
    half_angle_deg: float
    is_internal: bool = False


class DetectedFillet(BaseModel):
    radius: float
    z_center: float
    r_center: float
    z_start: float
    z_end: float
    r_start: float
    r_end: float
    is_concave: bool = True
    is_axial_z: bool = True
    source_kind: str = "torus"


class DetectedGroove(BaseModel):
    z_start: float
    z_end: float
    width: float
    bottom_diameter: float
    shoulder_diameter: float
    wall_z_start: float | None = None
    wall_z_end: float | None = None


class DetectedThread(BaseModel):
    nominal_diameter: float
    pitch: float
    z_start: float
    z_end: float
    length: float
    designation: str


class DetectedHex(BaseModel):
    sides: int = 6
    across_flats: float
    circumscribed_diameter: float
    z_start: float
    z_end: float
    width: float
    phase_angle_deg: float = 0.0


class DetectedHole(BaseModel):
    diameter: float
    x: float
    y: float
    z_start: float
    z_end: float
    depth: float
    is_axial: bool = True
    is_through: bool = False


class DetectedChamfer(BaseModel):
    is_internal: bool = False
    diameter_outer: float
    diameter_inner: float
    z_start: float
    z_end: float
    angle_deg: float
    width: float
    is_planar: bool = False


class DetectedEngraving(BaseModel):
    surface_type: str = "plane"  # "plane" | "cylinder" | "cone"
    z_surface: float
    depth: float
    center_x: float
    center_y: float
    bbox_xy: tuple[float, float, float, float]
    face_count: int
    polylines: list[list[tuple[float, float]]] = Field(default_factory=list)
    radius_start: float | None = None
    radius_end: float | None = None
    z_start: float | None = None
    z_end: float | None = None
    cone_half_angle_deg: float | None = None
    polylines_3d: list[list[tuple[float, float, float]]] = Field(default_factory=list)


class DetectedTiltedHole(BaseModel):
    """Angled hole (15..75 deg to Z axis) on a rotational body for live B-axis turn-mill drilling."""

    diameter: float
    x: float
    y: float
    z: float
    axis: tuple[float, float, float]
    tilt_angle_deg: float
    depth: float
    c_angle_deg: float = 0.0


class DetectedTiltedPlane(BaseModel):
    """Angled flat or planar pocket (15..75 deg to Z axis) on a rotational body for live B-axis milling."""

    origin: tuple[float, float, float]
    normal: tuple[float, float, float]
    tilt_angle_deg: float
    c_angle_deg: float = 0.0
    width: float
    length: float
    area: float
    is_pocket: bool = False
    depth: float = 1.5
    contour_2d: list[tuple[float, float]] = Field(default_factory=list)
    has_inner_wires: bool = False
    inner_contours_2d: list[list[tuple[float, float]]] = Field(default_factory=list)


class PartAnalysis(BaseModel):
    """Structured Automatic Feature Recognition report for a 3D part."""

    part_name: str
    is_rotational: bool = True
    spindle_axis: str = "Z"
    total_length: float
    max_outer_diameter: float
    min_x: float = 0.0
    max_x: float = 0.0
    min_y: float = 0.0
    max_y: float = 0.0
    min_z: float
    max_z: float
    volume_mm3: float
    estimated_mass_kg_steel: float
    recommended_stock_kind: str = "cylinder"
    recommended_stock_diameter: float = 40.0
    recommended_stock_length: float = 80.0
    cylinders: list[DetectedCylinder] = Field(default_factory=list)
    cones: list[DetectedCone] = Field(default_factory=list)
    fillets: list[DetectedFillet] = Field(default_factory=list)
    grooves: list[DetectedGroove] = Field(default_factory=list)
    threads: list[DetectedThread] = Field(default_factory=list)
    hex_features: list[DetectedHex] = Field(default_factory=list)
    holes: list[DetectedHole] = Field(default_factory=list)
    tilted_holes: list[DetectedTiltedHole] = Field(default_factory=list)
    tilted_planes: list[DetectedTiltedPlane] = Field(default_factory=list)
    chamfers: list[DetectedChamfer] = Field(default_factory=list)
    engravings: list[DetectedEngraving] = Field(default_factory=list)
    pockets_count: int = 0
    bosses_count: int = 0
    outer_profile: list[ProfilePoint] = Field(default_factory=list)
    inner_profile: list[ProfilePoint] = Field(default_factory=list)
    pmi: PartPmiData = Field(default_factory=PartPmiData)


def _round_stock_diameter(max_d: float) -> float:
    standard_bars = [10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 32, 35, 36, 40, 42, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 140, 160]
    target = max_d + 2.0
    for d in standard_bars:
        if d >= target:
            return float(d)
    return float(math.ceil(target / 10.0) * 10.0)


def _extract_mesh_turning_profile(
    mesh: Any,
    z_min: float,
    z_max: float,
    n_bins: int = 240,
) -> tuple[list[ProfilePoint], float]:
    """Compute the exact outer rotational envelope R(z) by intersecting all mesh edges with Z planes."""
    if mesh is None or len(mesh.vertices) == 0:
        return [], 0.0
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    finite_v = np.all(np.isfinite(verts), axis=1)
    if not np.any(finite_v):
        return [], 0.0
    r_verts = np.hypot(verts[finite_v, 0], verts[finite_v, 1])
    max_r = float(np.max(r_verts)) if len(r_verts) else 0.0
    if len(mesh.faces) == 0:
        return [], round(max_r * 2.0, 3)

    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    if len(edges) == 0:
        return [], round(max_r * 2.0, 3)
    valid_e = finite_v[edges[:, 0]] & finite_v[edges[:, 1]]
    edges = edges[valid_e]
    if len(edges) == 0:
        return [], round(max_r * 2.0, 3)

    p0 = verts[edges[:, 0]]
    p1 = verts[edges[:, 1]]
    z0 = p0[:, 2]
    z1 = p1[:, 2]
    ez_min = np.minimum(z0, z1)
    ez_max = np.maximum(z0, z1)
    dz = z1 - z0

    z_samples = np.linspace(z_min + 1e-3, z_max - 1e-3, n_bins)
    raw_pts: list[tuple[float, float]] = []

    for zq in z_samples:
        mask = (ez_min <= zq) & (ez_max >= zq)
        if not np.any(mask):
            continue
        p0_m = p0[mask]
        p1_m = p1[mask]
        dz_m = dz[mask]
        safe_dz = np.where(np.abs(dz_m) > 1e-9, dz_m, 1.0)
        t = np.where(np.abs(dz_m) > 1e-9, (zq - p0_m[:, 2]) / safe_dz, 0.5)
        t = np.clip(t, 0.0, 1.0)
        ix = p0_m[:, 0] + t * (p1_m[:, 0] - p0_m[:, 0])
        iy = p0_m[:, 1] + t * (p1_m[:, 1] - p0_m[:, 1])
        r_cross = np.hypot(ix, iy)
        # Also include endpoints of horizontal edges lying on this Z plane
        horiz = np.abs(dz_m) <= 1e-6
        rmax = float(np.max(r_cross))
        if np.any(horiz):
            rh0 = np.hypot(p0_m[horiz, 0], p0_m[horiz, 1])
            rh1 = np.hypot(p1_m[horiz, 0], p1_m[horiz, 1])
            rmax = max(rmax, float(np.max(rh0)), float(np.max(rh1)))
        raw_pts.append((round(float(zq), 3), round(rmax, 3)))

    if not raw_pts:
        return [], round(max_r * 2.0, 3)

    # Preserve exact shoulders, steps, and smooth curvature domes (spheres/splines where dr/dz ~ 0)
    simplified: list[ProfilePoint] = [ProfilePoint(z=round(z_min, 3), radius=raw_pts[0][1])]
    for i in range(1, len(raw_pts) - 1):
        zc, rc = raw_pts[i]
        _, rp = raw_pts[i - 1]
        _, rn = raw_pts[i + 1]
        last_r = simplified[-1].radius
        is_extremum = (rc - rp) * (rn - rc) <= 0.0 and abs(rc - last_r) > 0.005
        if abs(rc - rp) > 0.05 or abs(rn - rc) > 0.05 or abs(rc - last_r) > 0.035 or is_extremum:
            simplified.append(ProfilePoint(z=zc, radius=rc))
    simplified.append(ProfilePoint(z=round(z_max, 3), radius=raw_pts[-1][1]))
    return simplified, round(max_r * 2.0, 3)


def _sample_mesh_radius_at_z(mesh: Any, z_query: float) -> float:
    """Intersect mesh edges with a single Z plane to obtain the outer radial envelope at z_query."""
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return 0.0
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    finite_v = np.all(np.isfinite(verts), axis=1)
    if not np.any(finite_v):
        return 0.0
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    if len(edges) == 0:
        return 0.0
    edges = edges[finite_v[edges[:, 0]] & finite_v[edges[:, 1]]]
    if len(edges) == 0:
        return 0.0
    p0 = verts[edges[:, 0]]
    p1 = verts[edges[:, 1]]
    ez_min = np.minimum(p0[:, 2], p1[:, 2])
    ez_max = np.maximum(p0[:, 2], p1[:, 2])
    mask = (ez_min <= z_query) & (ez_max >= z_query)
    if not np.any(mask):
        return 0.0
    p0_m = p0[mask]
    p1_m = p1[mask]
    dz_m = p1_m[:, 2] - p0_m[:, 2]
    safe_dz = np.where(np.abs(dz_m) > 1e-9, dz_m, 1.0)
    t = np.clip(np.where(np.abs(dz_m) > 1e-9, (z_query - p0_m[:, 2]) / safe_dz, 0.5), 0.0, 1.0)
    ix = p0_m[:, 0] + t * (p1_m[:, 0] - p0_m[:, 0])
    iy = p0_m[:, 1] + t * (p1_m[:, 1] - p0_m[:, 1])
    rmax = float(np.max(np.hypot(ix, iy)))
    horiz = np.abs(dz_m) <= 1e-6
    if np.any(horiz):
        rmax = max(
            rmax,
            float(np.max(np.hypot(p0_m[horiz, 0], p0_m[horiz, 1]))),
            float(np.max(np.hypot(p1_m[horiz, 0], p1_m[horiz, 1]))),
        )
    return rmax


def _arc_dir_zx(z0: float, r0: float, z1: float, r1: float, zc: float, rc: float) -> str:
    """Compute G18 (Z horizontal, X vertical) arc direction ('cw'=G02, 'ccw'=G03) for arc < 180 deg."""
    cross = (z0 - zc) * (r1 - rc) - (r0 - rc) * (z1 - zc)
    return "cw" if cross < 0.0 else "ccw"


def _eval_torus_arc_radius(
    z_q: float,
    zc: float,
    rc: float,
    minor_r: float,
    r_ref: float,
) -> float:
    """Evaluate exact radius on a torus meridional circle (zc, rc, minor_r) closest to r_ref at z_q."""
    dz = z_q - zc
    disc = max(0.0, minor_r * minor_r - dz * dz)
    dr = math.sqrt(disc)
    cand_a = rc + dr
    cand_b = rc - dr
    return cand_a if abs(cand_a - r_ref) <= abs(cand_b - r_ref) else cand_b


def _extract_brep_turning_profile(
    shape: Any,
    mesh: Any,
    z_min: float,
    z_max: float,
    hex_features: list[DetectedHex],
) -> tuple[list[ProfilePoint], float]:
    """Extract an exact analytical outer turning envelope R(z) directly from OpenCASCADE B-Rep faces.

    Supports Cylinder, Cone, Torus (emitted as explicit CW/CCW arcs), Plane boundaries, and
    hexagonal wrench flats (circumscribed radius envelope). Preserves exact vertices within <= 0.01 mm.
    """
    if not HAS_OCP or shape is None:
        return [], 0.0

    # Each segment is a dict: z0, z1 (with z0 < z1), r0, r1, kind, optional arc_r/arc_zc/arc_rc/r_mid
    segs: list[dict[str, Any]] = []
    plane_zs: list[float] = []

    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _as_face(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()

        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        if props.Mass() < 0.05:
            explorer.Next()
            continue

        u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        u_mid = 0.5 * (u0 + u1)
        v_mid = 0.5 * (v0 + v1)
        is_rev = face.Orientation() == TopAbs_REVERSED

        if stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax = cyl.Axis()
            d = ax.Direction()
            loc = ax.Location()
            if abs(d.Z()) > 0.98 and math.hypot(loc.X(), loc.Y()) < 0.25:
                p_a = surf.Value(u_mid, v0)
                p_b = surf.Value(u_mid, v1)
                p_m = surf.Value(u_mid, v_mid)
                p_u = surf.DN(u_mid, v_mid, 1, 0)
                p_v = surf.DN(u_mid, v_mid, 0, 1)
                n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
                if is_rev:
                    n_vec = -n_vec
                is_internal = (n_vec[0] * (p_m.X() - loc.X()) + n_vec[1] * (p_m.Y() - loc.Y())) < 0.0
                if not is_internal:
                    za, zb = min(float(p_a.Z()), float(p_b.Z())), max(float(p_a.Z()), float(p_b.Z()))
                    r = float(cyl.Radius())
                    if zb - za > 1e-3 and r > 1e-3:
                        segs.append({"z0": za, "z1": zb, "r0": r, "r1": r, "kind": "cyl", "r_mid": r})

        elif stype == GeomAbs_Cone:
            cone = surf.Cone()
            ax = cone.Axis()
            d = ax.Direction()
            loc = ax.Location()
            if abs(d.Z()) > 0.98 and math.hypot(loc.X(), loc.Y()) < 0.25:
                p_a = surf.Value(u_mid, v0)
                p_b = surf.Value(u_mid, v1)
                p_m = surf.Value(u_mid, v_mid)
                p_u = surf.DN(u_mid, v_mid, 1, 0)
                p_v = surf.DN(u_mid, v_mid, 0, 1)
                n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
                if is_rev:
                    n_vec = -n_vec
                is_internal = (n_vec[0] * (p_m.X() - loc.X()) + n_vec[1] * (p_m.Y() - loc.Y())) < 0.0
                if not is_internal:
                    if float(p_a.Z()) <= float(p_b.Z()):
                        za, zb = float(p_a.Z()), float(p_b.Z())
                        ra = math.hypot(p_a.X() - loc.X(), p_a.Y() - loc.Y())
                        rb = math.hypot(p_b.X() - loc.X(), p_b.Y() - loc.Y())
                    else:
                        za, zb = float(p_b.Z()), float(p_a.Z())
                        ra = math.hypot(p_b.X() - loc.X(), p_b.Y() - loc.Y())
                        rb = math.hypot(p_a.X() - loc.X(), p_a.Y() - loc.Y())
                    if zb - za > 1e-3:
                        segs.append(
                            {
                                "z0": za,
                                "z1": zb,
                                "r0": ra,
                                "r1": rb,
                                "kind": "cone",
                                "r_mid": 0.5 * (ra + rb),
                            }
                        )

        elif stype == GeomAbs_Torus:
            tor = surf.Torus()
            ax = tor.Axis()
            d = ax.Direction()
            loc = ax.Location()
            if abs(d.Z()) > 0.98 and math.hypot(loc.X(), loc.Y()) < 0.25:
                minor_r = float(tor.MinorRadius())
                major_r = float(tor.MajorRadius())
                zc = float(loc.Z())
                if 0.05 <= minor_r <= 30.0 and major_r > 0.05:
                    # Split v-interval at Z extrema (sin(v)=+-1 -> v = pi/2 + k*pi) so each arc is monotonic in Z
                    v_lo, v_hi = min(v0, v1), max(v0, v1)
                    splits = [v_lo]
                    k_start = math.floor((v_lo - 0.5 * math.pi) / math.pi)
                    k_end = math.ceil((v_hi - 0.5 * math.pi) / math.pi)
                    for k in range(k_start, k_end + 1):
                        vk = 0.5 * math.pi + k * math.pi
                        if v_lo + 1e-3 < vk < v_hi - 1e-3:
                            splits.append(vk)
                    splits.append(v_hi)

                    for s_idx in range(len(splits) - 1):
                        sv0, sv1 = splits[s_idx], splits[s_idx + 1]
                        if sv1 - sv0 < 1e-3:
                            continue
                        svm = 0.5 * (sv0 + sv1)
                        p_a = surf.Value(u_mid, sv0)
                        p_b = surf.Value(u_mid, sv1)
                        p_m = surf.Value(u_mid, svm)
                        if float(p_a.Z()) <= float(p_b.Z()):
                            za, zb = float(p_a.Z()), float(p_b.Z())
                            ra = math.hypot(p_a.X() - loc.X(), p_a.Y() - loc.Y())
                            rb = math.hypot(p_b.X() - loc.X(), p_b.Y() - loc.Y())
                        else:
                            za, zb = float(p_b.Z()), float(p_a.Z())
                            ra = math.hypot(p_b.X() - loc.X(), p_b.Y() - loc.Y())
                            rb = math.hypot(p_a.X() - loc.X(), p_a.Y() - loc.Y())
                        rm = math.hypot(p_m.X() - loc.X(), p_m.Y() - loc.Y())
                        if zb - za > 1e-3:
                            segs.append(
                                {
                                    "z0": za,
                                    "z1": zb,
                                    "r0": ra,
                                    "r1": rb,
                                    "kind": "torus",
                                    "r_mid": rm,
                                    "arc_r": minor_r,
                                    "arc_zc": zc,
                                    "arc_rc": major_r,
                                    "r_sample_mid": rm,
                                }
                            )

        elif stype == GeomAbs_Sphere:
            sph = surf.Sphere()
            loc = sph.Location()
            if math.hypot(loc.X(), loc.Y()) < 0.25:
                r_sph = float(sph.Radius())
                zc = float(loc.Z())
                if r_sph > 0.05:
                    # Split v-interval [-pi/2, pi/2] at equator (v = 0, Z = zc) so each arc is monotonic in Z
                    v_lo, v_hi = min(v0, v1), max(v0, v1)
                    splits = [v_lo]
                    if v_lo + 1e-3 < 0.0 < v_hi - 1e-3:
                        splits.append(0.0)
                    splits.append(v_hi)
                    for s_idx in range(len(splits) - 1):
                        sv0, sv1 = splits[s_idx], splits[s_idx + 1]
                        if sv1 - sv0 < 1e-3:
                            continue
                        svm = 0.5 * (sv0 + sv1)
                        p_a = surf.Value(u_mid, sv0)
                        p_b = surf.Value(u_mid, sv1)
                        p_m = surf.Value(u_mid, svm)
                        if float(p_a.Z()) <= float(p_b.Z()):
                            za, zb = float(p_a.Z()), float(p_b.Z())
                            ra = math.hypot(p_a.X() - loc.X(), p_a.Y() - loc.Y())
                            rb = math.hypot(p_b.X() - loc.X(), p_b.Y() - loc.Y())
                        else:
                            za, zb = float(p_b.Z()), float(p_a.Z())
                            ra = math.hypot(p_b.X() - loc.X(), p_b.Y() - loc.Y())
                            rb = math.hypot(p_a.X() - loc.X(), p_a.Y() - loc.Y())
                        rm = math.hypot(p_m.X() - loc.X(), p_m.Y() - loc.Y())
                        if zb - za > 1e-3:
                            segs.append(
                                {
                                    "z0": za,
                                    "z1": zb,
                                    "r0": ra,
                                    "r1": rb,
                                    "kind": "torus",
                                    "r_mid": rm,
                                    "arc_r": r_sph,
                                    "arc_zc": zc,
                                    "arc_rc": 0.0,
                                    "r_sample_mid": rm,
                                }
                            )

        elif stype == GeomAbs_Plane:
            pln = surf.Plane()
            n = pln.Axis().Direction()
            if abs(n.Z()) > 0.98:
                plane_zs.append(float(pln.Location().Z()))

        explorer.Next()

    # Add circumscribed envelope of detected hex wrench flats
    for h in hex_features:
        hz0, hz1 = min(h.z_start, h.z_end), max(h.z_start, h.z_end)
        r_circ = h.circumscribed_diameter / 2.0
        if hz1 - hz0 > 1e-3 and r_circ > 1e-3:
            segs.append({"z0": hz0, "z1": hz1, "r0": r_circ, "r1": r_circ, "kind": "hex", "r_mid": r_circ})

    if not segs:
        return [], 0.0

    # Build deduplicated sorted Z breakpoints (merge within 0.004 mm)
    raw_zs = [z_min, z_max]
    for s in segs:
        raw_zs.append(max(z_min, min(z_max, s["z0"])))
        raw_zs.append(max(z_min, min(z_max, s["z1"])))
    for pz in plane_zs:
        if z_min - 0.01 <= pz <= z_max + 0.01:
            raw_zs.append(max(z_min, min(z_max, pz)))
    raw_zs.sort()

    z_nodes: list[float] = [raw_zs[0]]
    for zval in raw_zs[1:]:
        if zval - z_nodes[-1] > 0.004:
            z_nodes.append(zval)

    def _eval_seg(seg: dict[str, Any], zq: float) -> float:
        span = seg["z1"] - seg["z0"]
        if span <= 1e-9:
            return max(seg["r0"], seg["r1"])
        if seg["kind"] == "torus":
            if abs(zq - seg["z0"]) <= 1e-3:
                return seg["r0"]
            if abs(zq - seg["z1"]) <= 1e-3:
                return seg["r1"]
            t = max(0.0, min(1.0, (zq - seg["z0"]) / span))
            r_lin = seg["r0"] + t * (seg["r1"] - seg["r0"])
            return _eval_torus_arc_radius(zq, seg["arc_zc"], seg["arc_rc"], seg["arc_r"], r_lin)
        t = max(0.0, min(1.0, (zq - seg["z0"]) / span))
        return seg["r0"] + t * (seg["r1"] - seg["r0"])

    # Resolve dominant outermost segment on each elementary Z interval [za, zb]
    resolved: list[dict[str, Any]] = []
    covered_len = 0.0
    for i in range(len(z_nodes) - 1):
        za, zb = z_nodes[i], z_nodes[i + 1]
        if zb - za < 0.003:
            continue
        zm = 0.5 * (za + zb)
        active = [s for s in segs if s["z0"] <= zm + 0.002 and s["z1"] >= zm - 0.002]
        if active:
            best = max(active, key=lambda s: _eval_seg(s, zm))
            ra = _eval_seg(best, za)
            rb = _eval_seg(best, zb)
            covered_len += zb - za
            item: dict[str, Any] = {
                "z0": za,
                "z1": zb,
                "r0": ra,
                "r1": rb,
                "kind": best["kind"],
            }
            if best["kind"] == "torus":
                item["arc_r"] = best["arc_r"]
                item["arc_zc"] = best["arc_zc"]
                item["arc_rc"] = best["arc_rc"]
            resolved.append(item)
        else:
            rm = _sample_mesh_radius_at_z(mesh, zm)
            if rm > 1e-3:
                resolved.append({"z0": za, "z1": zb, "r0": rm, "r1": rm, "kind": "mesh"})

    total_span = max(z_max - z_min, 1e-3)
    if not resolved or covered_len < 0.85 * total_span:
        return [], 0.0

    # Merge adjacent collinear linear segments (e.g. split cylinder or cylinder cut by plane marker)
    merged_segs: list[dict[str, Any]] = [resolved[0]]
    for seg in resolved[1:]:
        prev = merged_segs[-1]
        same_z = abs(seg["z0"] - prev["z1"]) < 0.005
        same_r = abs(seg["r0"] - prev["r1"]) < 0.005
        if (
            same_z
            and same_r
            and prev["kind"] in {"cyl", "cone", "hex"}
            and seg["kind"] in {"cyl", "cone", "hex"}
        ):
            prev_slope = (prev["r1"] - prev["r0"]) / max(prev["z1"] - prev["z0"], 1e-9)
            cur_slope = (seg["r1"] - seg["r0"]) / max(seg["z1"] - seg["z0"], 1e-9)
            if abs(prev_slope - cur_slope) < 1e-3:
                prev["z1"] = seg["z1"]
                prev["r1"] = seg["r1"]
                continue
        if (
            same_z
            and same_r
            and prev["kind"] == "torus"
            and seg["kind"] == "torus"
            and abs(prev["arc_r"] - seg["arc_r"]) < 1e-3
            and abs(prev["arc_zc"] - seg["arc_zc"]) < 1e-3
            and abs(prev["arc_rc"] - seg["arc_rc"]) < 1e-3
            and (prev["r1"] - prev["r0"]) * (seg["r1"] - seg["r0"]) >= -1e-9
        ):
            prev["z1"] = seg["z1"]
            prev["r1"] = seg["r1"]
            continue
        merged_segs.append(seg)

    # Emit exact ProfilePoint sequence in ascending Z order with explicit arc metadata on end point
    profile: list[ProfilePoint] = [
        ProfilePoint(z=round(merged_segs[0]["z0"], 3), radius=round(merged_segs[0]["r0"], 3))
    ]
    max_r = merged_segs[0]["r0"]
    for seg in merged_segs:
        za = round(seg["z0"], 3)
        ra = round(seg["r0"], 3)
        zb = round(seg["z1"], 3)
        rb = round(seg["r1"], 3)
        max_r = max(max_r, ra, rb)

        # Preserve vertical step / shoulder when radius jumps at the same Z
        if abs(ra - profile[-1].radius) > 0.01 or abs(za - profile[-1].z) > 0.01:
            profile.append(ProfilePoint(z=za, radius=ra))

        if seg["kind"] == "torus":
            arc_r = round(float(seg["arc_r"]), 3)
            arc_zc = round(float(seg["arc_zc"]), 3)
            arc_rc = round(float(seg["arc_rc"]), 3)
            arc_dir = _arc_dir_zx(za, ra, zb, rb, arc_zc, arc_rc)
            profile.append(
                ProfilePoint(
                    z=zb,
                    radius=rb,
                    arc=arc_dir,
                    arc_r=arc_r,
                    arc_zc=arc_zc,
                    arc_rc=arc_rc,
                )
            )
        else:
            profile.append(ProfilePoint(z=zb, radius=rb))

    return profile, round(max_r * 2.0, 3)


def _analyze_brep_faces(
    shape: Any,
    z_min: float,
    z_max: float,
) -> tuple[
    list[DetectedCylinder],
    list[DetectedCone],
    list[DetectedFillet],
    list[DetectedHex],
    list[DetectedHole],
]:
    """Inspect OpenCASCADE B-Rep analytical surfaces directly for exact CAD dimensions."""
    cylinders: list[DetectedCylinder] = []
    cones: list[DetectedCone] = []
    fillets: list[DetectedFillet] = []
    axial_planes: list[tuple[float, float, float, float, float]] = []  # (nx, ny, dist, z0, z1)
    cyl_arc_candidates: list[dict[str, Any]] = []
    axial_int_cyl_groups: list[dict[str, Any]] = []
    n_total_faces = 0
    has_cyl_face = False
    sphere_caps: list[tuple[float, float, float, float]] = []
    cyl90_arcs: list[tuple[float, float, float]] = []

    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge
    ef_map_bsp: Any = None
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        n_total_faces += 1
        face = _as_face(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()

        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = props.Mass()
        min_area = (
            0.004
            if stype == GeomAbs_Cylinder
            else (
                0.04
                if stype in {GeomAbs_Torus, GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion, GeomAbs_Sphere}
                else 0.2
            )
        )
        if area < min_area:
            explorer.Next()
            continue

        u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
        v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
        is_rev = face.Orientation() == TopAbs_REVERSED

        if stype == GeomAbs_Cylinder:
            has_cyl_face = True
            cyl = surf.Cylinder()
            ax = cyl.Axis()
            d = ax.Direction()
            loc = ax.Location()
            r = cyl.Radius()
            span_deg = math.degrees(abs(float(u1) - float(u0)))
            if 0.5 <= r <= 50.0 and 85.0 <= span_deg <= 95.0:
                cm_c = props.CentreOfMass()
                cyl90_arcs.append((float(r), float(cm_c.Z()), float(math.hypot(float(cm_c.X()), float(cm_c.Y())))))
            p_mid = surf.Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
            p_u = surf.DN(0.5 * (u0 + u1), 0.5 * (v0 + v1), 1, 0)
            p_v = surf.DN(0.5 * (u0 + u1), 0.5 * (v0 + v1), 0, 1)
            n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
            if is_rev:
                n_vec = -n_vec
            ax_vec = np.array([float(d.X()), float(d.Y()), float(d.Z())], dtype=np.float64)
            ax_norm = float(np.linalg.norm(ax_vec)) or 1.0
            ax_vec /= ax_norm
            loc_v = np.array([float(loc.X()), float(loc.Y()), float(loc.Z())], dtype=np.float64)
            diff_v = np.array([float(p_mid.X()), float(p_mid.Y()), float(p_mid.Z())], dtype=np.float64) - loc_v
            radial_v = diff_v - float(np.dot(diff_v, ax_vec)) * ax_vec
            is_internal_cyl = float(np.dot(n_vec, radial_v)) < 0.0
            p_start_a = surf.Value(0.5 * (u0 + u1), v0)
            p_end_a = surf.Value(0.5 * (u0 + u1), v1)
            sa_ax = float(np.dot(np.array([p_start_a.X(), p_start_a.Y(), p_start_a.Z()]) - loc_v, ax_vec))
            sb_ax = float(np.dot(np.array([p_end_a.X(), p_end_a.Y(), p_end_a.Z()]) - loc_v, ax_vec))
            s_lo_ax, s_hi_ax = min(sa_ax, sb_ax), max(sa_ax, sb_ax)
            if 0.05 <= r <= 200.0 and span_deg < 359.0:
                p_u0 = surf.Value(u0, 0.5 * (v0 + v1))
                p_u1 = surf.Value(u1, 0.5 * (v0 + v1))
                v_u0 = np.array([float(p_u0.X()), float(p_u0.Y()), float(p_u0.Z())]) - loc_v
                v_u0 = v_u0 - float(np.dot(v_u0, ax_vec)) * ax_vec
                v_u0 = v_u0 / (float(np.linalg.norm(v_u0)) or 1.0)
                v_u1 = np.array([float(p_u1.X()), float(p_u1.Y()), float(p_u1.Z())]) - loc_v
                v_u1 = v_u1 - float(np.dot(v_u1, ax_vec)) * ax_vec
                v_u1 = v_u1 / (float(np.linalg.norm(v_u1)) or 1.0)
                cyl_arc_candidates.append(
                    {
                        "r": float(r),
                        "span_deg": span_deg,
                        "loc": loc_v,
                        "axis": ax_vec,
                        "s_lo": s_lo_ax,
                        "s_hi": s_hi_ax,
                        "ends": [v_u0, v_u1],
                        "z_start": min(float(p_start_a.Z()), float(p_end_a.Z())),
                        "z_end": max(float(p_start_a.Z()), float(p_end_a.Z())),
                        "r_mid": float(math.hypot(float(p_mid.X()), float(p_mid.Y()))),
                        "is_concave": is_internal_cyl,
                        "is_axial_z": abs(d.Z()) > 0.98,
                    }
                )
            if abs(d.Z()) > 0.98:
                zs = min(float(p_start_a.Z()), float(p_end_a.Z()))
                ze = max(float(p_start_a.Z()), float(p_end_a.Z()))
                axis_off = float(math.hypot(loc.X(), loc.Y()))
                if is_internal_cyl and r >= 0.15:
                    matched_ic = False
                    for grp in axial_int_cyl_groups:
                        if (
                            abs(grp["r"] - float(r)) <= 0.05
                            and math.hypot(grp["lx"] - float(loc.X()), grp["ly"] - float(loc.Y())) <= 0.15
                            and not (ze < grp["z_start"] - 0.5 or zs > grp["z_end"] + 0.5)
                        ):
                            grp["z_start"] = min(grp["z_start"], zs)
                            grp["z_end"] = max(grp["z_end"], ze)
                            grp["span_sum"] += span_deg
                            matched_ic = True
                            break
                    if not matched_ic:
                        axial_int_cyl_groups.append(
                            {
                                "r": float(r),
                                "lx": float(loc.X()),
                                "ly": float(loc.Y()),
                                "axis_offset": axis_off,
                                "z_start": zs,
                                "z_end": ze,
                                "span_sum": span_deg,
                            }
                        )
                if area >= 0.2:
                    cylinders.append(
                        DetectedCylinder(
                            diameter=round(2.0 * r, 3),
                            z_start=round(zs, 3),
                            z_end=round(ze, 3),
                            is_internal=is_internal_cyl,
                            axis_offset=round(axis_off, 3),
                        )
                    )

        elif stype == GeomAbs_Cone:
            cone = surf.Cone()
            ax = cone.Axis()
            d = ax.Direction()
            if abs(d.Z()) > 0.98:
                loc = ax.Location()
                p_start = surf.Value(0.5 * (u0 + u1), v0)
                p_end = surf.Value(0.5 * (u0 + u1), v1)
                r1 = math.hypot(p_start.X() - loc.X(), p_start.Y() - loc.Y())
                r2 = math.hypot(p_end.X() - loc.X(), p_end.Y() - loc.Y())
                p_u = surf.DN(0.5 * (u0 + u1), 0.5 * (v0 + v1), 1, 0)
                p_v = surf.DN(0.5 * (u0 + u1), 0.5 * (v0 + v1), 0, 1)
                n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
                if is_rev:
                    n_vec = -n_vec
                p_mid = surf.Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
                is_internal = (
                    n_vec[0] * (p_mid.X() - loc.X()) + n_vec[1] * (p_mid.Y() - loc.Y())
                ) < 0.0
                cones.append(
                    DetectedCone(
                        d1=round(2.0 * r1, 3),
                        d2=round(2.0 * r2, 3),
                        z1=round(p_start.Z(), 3),
                        z2=round(p_end.Z(), 3),
                        half_angle_deg=round(abs(math.degrees(cone.SemiAngle())), 2),
                        is_internal=is_internal,
                    )
                )

        elif stype == GeomAbs_Plane:
            pln = surf.Plane()
            n = pln.Axis().Direction()
            # Vertical flat faces parallel to Z axis (potential hex wrench flats)
            if abs(n.Z()) < 0.05:
                loc = pln.Location()
                dist = abs(n.X() * loc.X() + n.Y() * loc.Y())
                fbox = Bnd_Box()
                BRepBndLib.Add_s(face, fbox)
                fz0 = float(fbox.CornerMin().Z())
                fz1 = float(fbox.CornerMax().Z())
                if dist > 3.0 and (fz1 - fz0) > 1.5:
                    axial_planes.append((n.X(), n.Y(), dist, fz0, fz1))

        elif stype == GeomAbs_Torus:
            tor = surf.Torus()
            ax = tor.Axis()
            d = ax.Direction()
            loc = ax.Location()
            minor_r = float(tor.MinorRadius())
            major_r = float(tor.MajorRadius())
            if 0.015 <= minor_r <= 120.0 and area >= 0.08:
                p0 = surf.Value(0.5 * (u0 + u1), v0)
                p1 = surf.Value(0.5 * (u0 + u1), v1)
                fillets.append(
                    DetectedFillet(
                        radius=round(minor_r, 3),
                        z_center=round(float(loc.Z()), 3),
                        r_center=round(major_r, 3),
                        z_start=round(min(float(p0.Z()), float(p1.Z())), 3),
                        z_end=round(max(float(p0.Z()), float(p1.Z())), 3),
                        r_start=round(min(math.hypot(p0.X(), p0.Y()), math.hypot(p1.X(), p1.Y())), 3),
                        r_end=round(max(math.hypot(p0.X(), p0.Y()), math.hypot(p1.X(), p1.Y())), 3),
                        is_concave=True,
                        is_axial_z=abs(d.Z()) > 0.98,
                        source_kind="torus",
                    )
                )

        elif stype == GeomAbs_SurfaceOfRevolution and 0.05 <= area <= 150.0:
            cm = props.CentreOfMass()
            r_est = round(max(0.05, math.sqrt(area) * 0.25), 3)
            r_c = round(math.hypot(float(cm.X()), float(cm.Y())), 3)
            fillets.append(
                DetectedFillet(
                    radius=r_est,
                    z_center=round(float(cm.Z()), 3),
                    r_center=r_c,
                    z_start=round(float(cm.Z()) - r_est, 3),
                    z_end=round(float(cm.Z()) + r_est, 3),
                    r_start=max(0.0, round(r_c - r_est, 3)),
                    r_end=round(r_c + r_est, 3),
                    is_concave=True,
                    is_axial_z=False,
                    source_kind="revolve",
                )
            )

        elif stype == GeomAbs_SurfaceOfExtrusion and 1.0 <= area <= 40.0:
            cm = props.CentreOfMass()
            r_est = round(max(0.1, math.sqrt(area) * 0.25), 3)
            r_c = round(math.hypot(float(cm.X()), float(cm.Y())), 3)
            fillets.append(
                DetectedFillet(
                    radius=r_est,
                    z_center=round(float(cm.Z()), 3),
                    r_center=r_c,
                    z_start=round(float(cm.Z()) - r_est, 3),
                    z_end=round(float(cm.Z()) + r_est, 3),
                    r_start=max(0.0, round(r_c - r_est, 3)),
                    r_end=round(r_c + r_est, 3),
                    is_concave=False,
                    is_axial_z=False,
                    source_kind="extrusion_fillet",
                )
            )

        elif stype == GeomAbs_Sphere:
            sph = surf.Sphere()
            r_s = float(sph.Radius())
            cm = props.CentreOfMass()
            sphere_caps.append((r_s, float(cm.Z()), float(math.hypot(float(cm.X()), float(cm.Y()))), area))

        elif stype == GeomAbs_BSplineSurface and 2.0 <= area <= 180.0:
            # Exclude linear 2D-extruded spline walls (straight along one parameter and bounded by parallel caps or planes only)
            is_ruled_linear = False
            try:
                pu0 = surf.Value(u0, 0.5 * (v0 + v1))
                pu1 = surf.Value(u1, 0.5 * (v0 + v1))
                pum = surf.Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
                du_dev = math.sqrt(
                    (pum.X() - 0.5 * (pu0.X() + pu1.X())) ** 2
                    + (pum.Y() - 0.5 * (pu0.Y() + pu1.Y())) ** 2
                    + (pum.Z() - 0.5 * (pu0.Z() + pu1.Z())) ** 2
                )
                pv0 = surf.Value(0.5 * (u0 + u1), v0)
                pv1 = surf.Value(0.5 * (u0 + u1), v1)
                pvm = surf.Value(0.5 * (u0 + u1), 0.5 * (v0 + v1))
                dv_dev = math.sqrt(
                    (pvm.X() - 0.5 * (pv0.X() + pv1.X())) ** 2
                    + (pvm.Y() - 0.5 * (pv0.Y() + pv1.Y())) ** 2
                    + (pvm.Z() - 0.5 * (pv0.Z() + pv1.Z())) ** 2
                )
                if min(du_dev, dv_dev) < 1e-3 and max(du_dev, dv_dev) > 0.05:
                    is_ruled_linear = True
            except Exception:
                is_ruled_linear = False

            skip_extruded_wall = False
            if is_ruled_linear:
                if area > 120.0:
                    skip_extruded_wall = True
                else:
                    if ef_map_bsp is None:
                        ef_map_bsp = _EdgeFaceMap()
                        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map_bsp)
                    adj_plane_normals: list[np.ndarray] = []
                    adj_non_plane = 0
                    be_exp = TopExp_Explorer(face, TopAbs_EDGE)
                    while be_exp.More():
                        be = _as_edge(be_exp.Current())
                        be_exp.Next()
                        if ef_map_bsp.Contains(be):
                            for af in ef_map_bsp.FindFromKey(be):
                                aff = _as_face(af)
                                if not aff.IsSame(face):
                                    asf = BRepAdaptor_Surface(aff, True)
                                    if asf.GetType() == GeomAbs_Plane:
                                        n2 = _plane_outward_normal(aff)
                                        if n2 is not None:
                                            adj_plane_normals.append(n2)
                                    else:
                                        adj_non_plane += 1
                    all_planes_parallel = len(adj_plane_normals) >= 2 and all(
                        abs(float(np.dot(adj_plane_normals[0], nx))) > 0.99 for nx in adj_plane_normals[1:]
                    )
                    if all_planes_parallel or adj_non_plane == 0:
                        skip_extruded_wall = True

            if not skip_extruded_wall:
                cm = props.CentreOfMass()
                r_est = round(max(0.1, math.sqrt(area) * 0.2), 3)
                r_c = round(math.hypot(float(cm.X()), float(cm.Y())), 3)
                fillets.append(
                    DetectedFillet(
                        radius=r_est,
                        z_center=round(float(cm.Z()), 3),
                        r_center=r_c,
                        z_start=round(float(cm.Z()) - r_est, 3),
                        z_end=round(float(cm.Z()) + r_est, 3),
                        r_start=max(0.0, round(r_c - r_est, 3)),
                        r_end=round(r_c + r_est, 3),
                        is_concave=True,
                        is_axial_z=False,
                        source_kind="bspline_fillet",
                    )
                )

        explorer.Next()

    # Classify partial cylindrical arc faces (summed contiguous coaxial span <= 155 deg) as edge/corner fillets.
    if cyl_arc_candidates:
        arc_groups: list[dict[str, Any]] = []
        for cand in cyl_arc_candidates:
            matched = False
            for grp in arc_groups:
                if abs(grp["r"] - cand["r"]) > 0.05 or grp["is_concave"] != cand["is_concave"]:
                    continue
                if abs(float(np.dot(grp["axis"], cand["axis"]))) < 0.995:
                    continue
                delta = cand["loc"] - grp["loc"]
                perp = delta - float(np.dot(delta, grp["axis"])) * grp["axis"]
                if float(np.linalg.norm(perp)) > 0.15:
                    continue
                p1 = cand["loc"] + cand["s_lo"] * cand["axis"]
                p2 = cand["loc"] + cand["s_hi"] * cand["axis"]
                t1 = float(np.dot(p1 - grp["loc"], grp["axis"]))
                t2 = float(np.dot(p2 - grp["loc"], grp["axis"]))
                t_lo, t_hi = min(t1, t2), max(t1, t2)
                if t_hi < grp["s_lo"] - 0.2 or t_lo > grp["s_hi"] + 0.2:
                    continue
                # Only merge angularly contiguous split cylinder halves into one span (do not absorb <=90 deg blend into >240 deg bore)
                if (cand["span_deg"] <= 90.0 and grp["span_sum"] > 240.0) or (
                    grp["span_sum"] <= 90.0 and cand["span_deg"] > 240.0
                ):
                    continue
                contiguous = any(
                    float(np.dot(ep_new, ep_old)) > 0.995
                    for ep_new in cand["ends"]
                    for ep_old in grp["ends"]
                )
                if not contiguous:
                    continue
                # Guard against duplicated faces emitted by TopExp_Explorer in multi-shell compounds
                both_match = all(
                    any(float(np.dot(ep_new, ep_old)) > 0.995 for ep_old in grp["ends"])
                    for ep_new in cand["ends"]
                )
                grp["s_lo"] = min(grp["s_lo"], t_lo)
                grp["s_hi"] = max(grp["s_hi"], t_hi)
                if not both_match:
                    grp["span_sum"] += cand["span_deg"]
                    grp["ends"].extend(cand["ends"])
                matched = True
                break
            if not matched:
                g = dict(cand)
                g["ends"] = list(cand["ends"])
                g["span_sum"] = cand["span_deg"]
                arc_groups.append(g)
        for grp in arc_groups:
            if grp["span_sum"] <= 155.0:
                fillets.append(
                    DetectedFillet(
                        radius=round(grp["r"], 3),
                        z_center=round(0.5 * (grp["z_start"] + grp["z_end"]), 3),
                        r_center=round(grp["r_mid"], 3),
                        z_start=round(grp["z_start"], 3),
                        z_end=round(grp["z_end"], 3),
                        r_start=round(grp["r_mid"], 3),
                        r_end=round(grp["r_mid"], 3),
                        is_concave=bool(grp["is_concave"]),
                        is_axial_z=bool(grp["is_axial_z"]),
                        source_kind="cyl_arc",
                    )
                )

    # Semicircular 180-deg slot/block corner blends formed by 4+ paired 90-deg cylindrical arcs
    if not fillets and len(cyl90_arcs) >= 4:
        for r_a, z_c, r_m in cyl90_arcs:
            fillets.append(
                DetectedFillet(
                    radius=round(r_a, 3),
                    z_center=round(z_c, 3),
                    r_center=round(r_m, 3),
                    z_start=round(z_c, 3),
                    z_end=round(z_c, 3),
                    r_start=round(r_m, 3),
                    r_end=round(r_m, 3),
                    is_concave=False,
                    is_axial_z=True,
                    source_kind="cyl_quarter_pair",
                )
            )

    # Hemispherical end-blend on a simple cylindrical shaft (<= 4 total B-Rep faces)
    if not fillets and n_total_faces <= 4 and has_cyl_face and sphere_caps:
        r_s, z_c, r_m, _ = sphere_caps[0]
        fillets.append(
            DetectedFillet(
                radius=round(r_s, 3),
                z_center=round(z_c, 3),
                r_center=round(r_m, 3),
                z_start=round(z_c - r_s, 3),
                z_end=round(z_c + r_s, 3),
                r_start=round(r_m, 3),
                r_end=round(r_m, 3),
                is_concave=False,
                is_axial_z=True,
                source_kind="sphere_blend",
            )
        )

    # Merge split cylindrical halves (e.g. 2x180deg B-Rep faces of the same cylinder)
    merged_cyls = _merge_cylinders(cylinders)
    merged_cones = _dedup_cones(cones)

    # Detect hexagonal flats: 6 unique normal directions at same distance from Z axis and same Z span
    hex_features: list[DetectedHex] = []
    if len(axial_planes) >= 6:
        groups: dict[tuple[float, float, float], list[tuple[float, float, float, float, float]]] = {}
        for pl in axial_planes:
            key = (round(pl[2], 1), round(pl[3], 1), round(pl[4], 1))
            groups.setdefault(key, []).append(pl)
        for (dist_r, gz0, gz1), grp in groups.items():
            # Deduplicate split B-Rep coplanar faces by normal angle (5-deg buckets)
            unique_dirs = {
                round(math.degrees(math.atan2(p[1], p[0])) / 5.0) * 5 % 360
                for p in grp
            }
            if len(unique_dirs) == 6:
                sorted_angs = sorted(unique_dirs)
                gaps = [
                    (sorted_angs[(i + 1) % 6] - sorted_angs[i]) % 360
                    for i in range(6)
                ]
                # Require regular hexagonal symmetry (60 deg +/- 6 deg spacing)
                if not all(54.0 <= g <= 66.0 for g in gaps):
                    continue
                s_val = round(2.0 * dist_r, 3)
                # Compute circular mean of flat normal angles modulo 60 deg.
                # Default hex orientation (corners at k*60 deg) has flat normals at 30 + k*60 deg.
                sin_sum = 0.0
                cos_sum = 0.0
                seen_buckets: set[int] = set()
                for p in grp:
                    ang_deg = math.degrees(math.atan2(p[1], p[0])) % 360.0
                    bucket = int(round(ang_deg / 5.0) * 5) % 360
                    if bucket in seen_buckets:
                        continue
                    seen_buckets.add(bucket)
                    a6 = math.radians((ang_deg % 60.0) * 6.0)
                    sin_sum += math.sin(a6)
                    cos_sum += math.cos(a6)
                flat_mod60 = (math.degrees(math.atan2(sin_sum, cos_sum)) / 6.0) % 60.0
                phase_deg = round((flat_mod60 - 30.0) % 60.0, 3)
                if phase_deg >= 59.999 or phase_deg <= 0.001:
                    phase_deg = 0.0
                hex_features.append(
                    DetectedHex(
                        sides=6,
                        across_flats=s_val,
                        circumscribed_diameter=round(s_val * 2.0 / math.sqrt(3.0), 3),
                        z_start=gz0,
                        z_end=gz1,
                        width=round(gz1 - gz0, 3),
                        phase_angle_deg=phase_deg,
                    )
                )

    # Extract circular holes from internal axial cylinders (require >= 200 deg summed span to exclude 90/180 deg corner fillets & slot ends)
    holes: list[DetectedHole] = []
    try:
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
        from OCP.TopAbs import TopAbs_OUT

        _has_classifier = True
    except Exception:
        _has_classifier = False
    _solid_clf: Any = None
    _solid_clf_loaded = False
    _ray_inter: Any = None
    _ray_inter_loaded = False

    def _get_solid_clf() -> Any:
        nonlocal _solid_clf, _solid_clf_loaded
        if not _solid_clf_loaded:
            _solid_clf_loaded = True
            if _has_classifier:
                try:
                    _solid_clf = BRepClass3d_SolidClassifier(shape)
                except Exception:
                    _solid_clf = None
        return _solid_clf

    def _get_ray_inter() -> Any:
        nonlocal _ray_inter, _ray_inter_loaded
        if not _ray_inter_loaded:
            _ray_inter_loaded = True
            if _has_classifier:
                try:
                    ri = IntCurvesFace_ShapeIntersector()
                    ri.Load(shape, 1e-5)
                    _ray_inter = ri
                except Exception:
                    _ray_inter = None
        return _ray_inter

    def _pt_is_open_air(px: float, py: float, pz: float, tol: float = 1e-4) -> bool:
        if pz < z_min - 0.05 or pz > z_max + 0.05:
            return True
        clf = _get_solid_clf()
        if clf is None:
            return False
        try:
            clf.Perform(gp_Pnt(px, py, pz), tol)
            return clf.State() == TopAbs_OUT
        except Exception:
            return False

    def _hole_end_is_open(
        cx: float,
        cy: float,
        z_end: float,
        out_dz: float,
        depth_mm: float,
        radius_mm: float,
    ) -> bool:
        """Exact B-Rep ray + logarithmic classifier check catching blind bottoms down to micron thickness."""
        # Fast-path 1: hole end sits right on outer part Z boundary -> physically open
        if out_dz < 0.0 and z_end <= z_min + 1e-4:
            return True
        if out_dz > 0.0 and z_end >= z_max - 1e-4:
            return True

        # Fast-path 2: standard probe catches thick blind bottoms (>99% of blind holes) without ray-casting
        probe_d = min(0.25, max(0.05, depth_mm * 0.1))
        if not _pt_is_open_air(cx, cy, z_end + out_dz * probe_d):
            return False

        # Fast-path 3: logarithmic sub-millimeter classifier probes (catches 0.008..0.25 mm thin bottoms in O(1))
        for d_log in (0.004, 0.012, 0.035, 0.08, 0.16):
            if d_log < probe_d:
                z_p = z_end + out_dz * d_log
                if z_min - 1e-5 <= z_p <= z_max + 1e-5:
                    if not _pt_is_open_air(cx, cy, z_p, tol=min(1e-5, d_log * 0.25)):
                        return False

        # Exact B-Rep ray-casting for thin walls/conical bottoms (skip full-shape Load on massive >800-face assemblies)
        if n_total_faces <= 800:
            d_in = min(0.2, max(0.02, depth_mm * 0.25))
            cap_window = d_in + max(0.5, radius_mm * 0.6)
            ray_len = max(z_max - z_min + 10.0, 50.0)
            r_off = radius_mm * 0.5
            probe_offsets = ((0.0, 0.0), (r_off, 0.0), (-r_off, 0.0), (0.0, r_off), (0.0, -r_off))
            ray_inter = _get_ray_inter()
            if ray_inter is not None:
                for ox, oy in probe_offsets:
                    try:
                        p0 = gp_Pnt(cx + ox, cy + oy, z_end - out_dz * d_in)
                        ray_inter.Perform(gp_Lin(p0, gp_Dir(0.0, 0.0, out_dz)), 0.0, ray_len)
                        if ray_inter.IsDone() and ray_inter.NbPnt() > 0:
                            ws = sorted(
                                float(ray_inter.WParameter(i))
                                for i in range(1, ray_inter.NbPnt() + 1)
                                if float(ray_inter.WParameter(i)) >= d_in - 1e-4
                            )
                            if ws and ws[0] <= cap_window:
                                if len(ws) >= 2 and (ws[1] - ws[0]) > 1e-6:
                                    mid_w = 0.5 * (ws[0] + ws[1])
                                    mid_z = z_end + out_dz * (mid_w - d_in)
                                    if not _pt_is_open_air(cx + ox, cy + oy, mid_z, tol=min(1e-5, 0.25 * (ws[1] - ws[0]))):
                                        return False
                                    if ws[0] <= d_in + 0.05:
                                        return False
                                else:
                                    behind_z = z_end + out_dz * (ws[0] - d_in + 0.01)
                                    if not _pt_is_open_air(cx + ox, cy + oy, behind_z, tol=1e-5):
                                        return False
                    except Exception:
                        pass

        return True

    for grp in sorted(axial_int_cyl_groups, key=lambda g: (g["z_start"], g["axis_offset"])):
        depth = round(grp["z_end"] - grp["z_start"], 3)
        if grp["span_sum"] < 200.0 or depth < 0.3:
            continue
        lx_f, ly_f = float(grp["lx"]), float(grp["ly"])
        r_f = float(grp["r"])
        if _has_classifier:
            lo_open = _hole_end_is_open(lx_f, ly_f, float(grp["z_start"]), -1.0, depth, r_f)
            hi_open = _hole_end_is_open(lx_f, ly_f, float(grp["z_end"]), 1.0, depth, r_f)
            is_through = bool(lo_open and hi_open)
            if is_through:
                # Gauge check: a true through-hole of radius r must never hit solid material
                # at radius 0.92*r or on-axis anywhere between [z_min, z_start] and [z_end, z_max]
                # (prevents stepped counterbores like D18->D5 from being treated as through-D18!)
                r_probe = r_f * 0.92
                check_zs: list[float] = []
                z_lo_g = float(grp["z_start"])
                z_hi_g = float(grp["z_end"])
                if z_lo_g > z_min + 0.15:
                    span_lo = z_lo_g - z_min
                    check_zs.append(max(z_min + 0.1, z_lo_g - min(0.5, span_lo * 0.25)))
                    check_zs.append(max(z_min + 0.1, z_lo_g - min(2.0, span_lo * 0.5)))
                    for k_s in range(6):
                        frac = (k_s + 0.5) / 6.0
                        check_zs.append(z_min + frac * span_lo)
                if z_hi_g < z_max - 0.15:
                    span_hi = z_max - z_hi_g
                    check_zs.append(min(z_max - 0.1, z_hi_g + min(0.5, span_hi * 0.25)))
                    check_zs.append(min(z_max - 0.1, z_hi_g + min(2.0, span_hi * 0.5)))
                    for k_s in range(6):
                        frac = (k_s + 0.5) / 6.0
                        check_zs.append(z_hi_g + frac * span_hi)
                for cz in check_zs:
                    for ox, oy in ((0.0, 0.0), (r_probe, 0.0), (-r_probe, 0.0), (0.0, r_probe), (0.0, -r_probe)):
                        if not _pt_is_open_air(lx_f + ox, ly_f + oy, cz):
                            is_through = False
                            break
                    if not is_through:
                        break
        else:
            is_through = (grp["z_start"] <= z_min + 0.15) and (grp["z_end"] >= z_max - 0.15)
        holes.append(
            DetectedHole(
                diameter=round(2.0 * grp["r"], 3),
                x=0.0 if abs(lx_f) < 1e-3 else round(lx_f, 3),
                y=0.0 if abs(ly_f) < 1e-3 else round(ly_f, 3),
                z_start=round(grp["z_start"], 3),
                z_end=round(grp["z_end"], 3),
                depth=depth,
                is_axial=grp["axis_offset"] < 0.25,
                is_through=is_through,
            )
        )

    return merged_cyls, merged_cones, fillets, hex_features, holes


def _dedup_cones(cones: list[DetectedCone]) -> list[DetectedCone]:
    """Collapse duplicate coaxial cone faces (e.g. 6 hex corner chamfer faces) into unique features."""
    deduped: list[DetectedCone] = []
    for c in cones:
        found = False
        for m in deduped:
            if m.is_internal != c.is_internal or abs(m.half_angle_deg - c.half_angle_deg) > 0.5:
                continue
            same_order = (
                abs(m.d1 - c.d1) < 0.05
                and abs(m.d2 - c.d2) < 0.05
                and abs(m.z1 - c.z1) < 0.05
                and abs(m.z2 - c.z2) < 0.05
            )
            swapped_order = (
                abs(m.d1 - c.d2) < 0.05
                and abs(m.d2 - c.d1) < 0.05
                and abs(m.z1 - c.z2) < 0.05
                and abs(m.z2 - c.z1) < 0.05
            )
            if same_order or swapped_order:
                found = True
                break
        if not found:
            deduped.append(c.model_copy())
    deduped.sort(key=lambda item: (item.is_internal, min(item.z1, item.z2)))
    return deduped


def _plane_outward_normal(face: Any) -> np.ndarray | None:
    """Outward unit normal for a planar B-Rep face."""
    surf = BRepAdaptor_Surface(face, True)
    if surf.GetType() != GeomAbs_Plane:
        return None
    d = surf.Plane().Axis().Direction()
    ori = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    v = np.array([float(d.X()) * ori, float(d.Y()) * ori, float(d.Z()) * ori], dtype=np.float64)
    ln = float(np.linalg.norm(v))
    return v / ln if ln > 1e-9 else None


def _extract_planar_chamfers(shape: Any, max_dim: float = 0.0) -> list[DetectedChamfer]:
    """Detect planar prismatic edge chamfers and flat beveled BSpline entry chamfers."""
    chamfers: list[DetectedChamfer] = []
    flat_bsp_candidates: list[DetectedChamfer] = []
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    _as_wire = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge

    ef_map = _EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = _as_face(exp.Current())
        n_vec = _plane_outward_normal(face)
        if n_vec is None:
            # Check flat beveled BSpline entry chamfers (e.g. connector socket funnel bevels exported as NURBS)
            sf_b = BRepAdaptor_Surface(face, True)
            if sf_b.GetType() == GeomAbs_BSplineSurface:
                props_b = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, props_b)
                area_b = float(props_b.Mass())
                if 0.15 <= area_b <= 5.5:
                    u0_b, u1_b = float(sf_b.FirstUParameter()), float(sf_b.LastUParameter())
                    v0_b, v1_b = float(sf_b.FirstVParameter()), float(sf_b.LastVParameter())
                    um_b, vm_b = 0.5 * (u0_b + u1_b), 0.5 * (v0_b + v1_b)
                    try:
                        p00, p10 = sf_b.Value(u0_b, vm_b), sf_b.Value(u1_b, vm_b)
                        p01, p11 = sf_b.Value(um_b, v0_b), sf_b.Value(um_b, v1_b)
                        pm_b = sf_b.Value(um_b, vm_b)
                        du_b = math.dist(
                            (pm_b.X(), pm_b.Y(), pm_b.Z()),
                            (0.5 * (p00.X() + p10.X()), 0.5 * (p00.Y() + p10.Y()), 0.5 * (p00.Z() + p10.Z())),
                        )
                        dv_b = math.dist(
                            (pm_b.X(), pm_b.Y(), pm_b.Z()),
                            (0.5 * (p01.X() + p11.X()), 0.5 * (p01.Y() + p11.Y()), 0.5 * (p01.Z() + p11.Z())),
                        )
                        if du_b < 5e-3 and dv_b < 5e-3:
                            pu_b = sf_b.DN(um_b, vm_b, 1, 0)
                            pv_b = sf_b.DN(um_b, vm_b, 0, 1)
                            nv_b = np.cross([pu_b.X(), pu_b.Y(), pu_b.Z()], [pv_b.X(), pv_b.Y(), pv_b.Z()])
                            ln_b = float(np.linalg.norm(nv_b))
                            if ln_b > 1e-9:
                                nv_b /= ln_b
                                mc_b = max(abs(float(nv_b[0])), abs(float(nv_b[1])), abs(float(nv_b[2])))
                                if 0.45 <= mc_b <= 0.90:
                                    ang_b = round(math.degrees(math.acos(max(0.0, min(1.0, mc_b)))), 2)
                                    w_est = round(max(0.15, math.sqrt(area_b) * 0.5), 3)
                                    flat_bsp_candidates.append(
                                        DetectedChamfer(
                                            is_internal=True,
                                            diameter_outer=round(max(w_est, area_b / max(w_est, 0.1)), 3),
                                            diameter_inner=w_est,
                                            z_start=round(float(pm_b.Z()), 3),
                                            z_end=round(float(pm_b.Z()) + w_est, 3),
                                            angle_deg=ang_b,
                                            width=w_est,
                                            is_planar=True,
                                        )
                                    )
                    except Exception:
                        pass
            exp.Next()
            continue
        if n_vec is not None:
            max_comp = max(abs(float(n_vec[0])), abs(float(n_vec[1])), abs(float(n_vec[2])))
            # 35..55 deg bevel relative to nearest principal axis
            if 0.57 <= max_comp <= 0.82:
                props = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, props)
                area = float(props.Mass())
                if 0.25 <= area <= 6000.0:
                    adj_45: list[np.ndarray] = []
                    adj_60_miter = 0
                    concave_edges = 0
                    eexp = TopExp_Explorer(face, TopAbs_EDGE)
                    while eexp.More():
                        edge = _as_edge(eexp.Current())
                        if ef_map.Contains(edge):
                            for af in ef_map.FindFromKey(edge):
                                aff = _as_face(af)
                                if not aff.IsSame(face):
                                    if _is_concave_dihedral_edge_ext(edge, face, aff) is True:
                                        concave_edges += 1
                                    n2 = _plane_outward_normal(aff)
                                    if n2 is not None:
                                        dot = min(1.0, abs(float(np.dot(n_vec, n2))))
                                        ang = math.degrees(math.acos(dot))
                                        if 25.0 <= ang <= 55.0:
                                            adj_45.append(n2)
                                        elif 55.0 < ang <= 66.0:
                                            mc2 = max(abs(float(n2[0])), abs(float(n2[1])), abs(float(n2[2])))
                                            if 0.57 <= mc2 <= 0.82:
                                                adj_60_miter += 1
                        eexp.Next()
                    has_ortho = False
                    for i in range(len(adj_45)):
                        for j in range(i + 1, len(adj_45)):
                            d_ij = min(1.0, abs(float(np.dot(adj_45[i], adj_45[j]))))
                            if 72.0 <= math.degrees(math.acos(d_ij)) <= 108.0:
                                has_ortho = True
                                break
                        if has_ortho:
                            break
                    if has_ortho:
                        ref = np.array([0.0, 0.0, 1.0]) if abs(float(n_vec[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
                        u_ax = np.cross(ref, n_vec)
                        u_ax = u_ax / (float(np.linalg.norm(u_ax)) or 1.0)
                        v_ax = np.cross(n_vec, u_ax)
                        pts_u: list[float] = []
                        pts_v: list[float] = []
                        pts_z: list[float] = []
                        w_exp = TopExp_Explorer(face, TopAbs_WIRE)
                        while w_exp.More():
                            for px, py, pz in _sample_wire_polyline_3d(_as_wire(w_exp.Current()), face, deflection=0.1):
                                pv = np.array([px, py, pz], dtype=np.float64)
                                pts_u.append(float(np.dot(pv, u_ax)))
                                pts_v.append(float(np.dot(pv, v_ax)))
                                pts_z.append(pz)
                            w_exp.Next()
                        if pts_u and pts_v:
                            du = max(pts_u) - min(pts_u)
                            dv = max(pts_v) - min(pts_v)
                            strip_w = min(du, dv)
                            strip_l = max(du, dv)
                            is_std_bevel = (
                                concave_edges == 0
                                and 0.12 <= strip_w <= 2.5
                                and strip_l >= 5.0 * strip_w
                                and area <= 450.0
                            )
                            is_long_bevel = (
                                concave_edges == 0 and 2.5 < strip_w <= 16.0 and strip_l >= 10.0 * strip_w
                            )
                            is_mitered_funnel = (
                                adj_60_miter >= 2
                                and 0.12 <= strip_w <= 1.5
                                and strip_l >= 2.0 * strip_w
                                and area <= 2.5
                            )
                            is_full_diagonal_gusset = (
                                max_dim > 0.0 and strip_l > 1.05 * max_dim and strip_w >= 1.8
                            )
                            if (is_std_bevel or is_long_bevel or is_mitered_funnel) and not is_full_diagonal_gusset:
                                angle_deg = round(math.degrees(math.acos(max(0.0, min(1.0, max_comp)))), 2)
                                chamfers.append(
                                    DetectedChamfer(
                                        is_internal=False,
                                        diameter_outer=round(strip_l, 3),
                                        diameter_inner=round(strip_w, 3),
                                        z_start=round(min(pts_z), 3),
                                        z_end=round(max(pts_z), 3),
                                        angle_deg=angle_deg,
                                        width=round(strip_w, 3),
                                        is_planar=True,
                                    )
                                )
        exp.Next()
    if len(flat_bsp_candidates) >= 2:
        chamfers.extend(flat_bsp_candidates)
    return chamfers


def _face_outward_normal_at(face: Any, p3: tuple[float, float, float]) -> tuple[float, float, float] | None:
    """Outward unit normal on planar or cylindrical B-Rep faces."""
    surf = BRepAdaptor_Surface(face, True)
    stype = surf.GetType()
    ori = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    if stype == GeomAbs_Plane:
        d = surf.Plane().Axis().Direction()
        return (float(d.X()) * ori, float(d.Y()) * ori, float(d.Z()) * ori)
    if stype == GeomAbs_Cylinder:
        ax = surf.Cylinder().Axis()
        ox, oy, oz = float(ax.Location().X()), float(ax.Location().Y()), float(ax.Location().Z())
        dx, dy, dz = float(ax.Direction().X()), float(ax.Direction().Y()), float(ax.Direction().Z())
        vx, vy, vz = p3[0] - ox, p3[1] - oy, p3[2] - oz
        t = vx * dx + vy * dy + vz * dz
        rx, ry, rz = vx - t * dx, vy - t * dy, vz - t * dz
        ln = math.sqrt(rx * rx + ry * ry + rz * rz)
        if ln > 1e-9:
            return (rx / ln * ori, ry / ln * ori, rz / ln * ori)
    return None


def _is_concave_dihedral_edge(edge: Any, f1: Any, f2: Any) -> bool | None:
    """Return True for concave (pocket floor), False for convex (boss/outer top), None if smooth/unknown."""
    try:
        curve = BRepAdaptor_Curve(edge)
        u1, u2 = float(curve.FirstParameter()), float(curve.LastParameter())
        if not (-1e6 < u1 < 1e6 and -1e6 < u2 < 1e6):
            return None
        p = curve.Value(0.5 * (u1 + u2))
        p3 = (float(p.X()), float(p.Y()), float(p.Z()))
        n1 = _face_outward_normal_at(f1, p3)
        n2 = _face_outward_normal_at(f2, p3)
        if n1 is None or n2 is None:
            return None
        dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
        if abs(dot) > 0.995:
            return None
        pr1 = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f1, pr1)
        c1 = pr1.CentreOfMass()
        pr2 = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f2, pr2)
        c2 = pr2.CentreOfMass()
        v1 = (float(c1.X()) - p3[0], float(c1.Y()) - p3[1], float(c1.Z()) - p3[2])
        v2 = (float(c2.X()) - p3[0], float(c2.Y()) - p3[1], float(c2.Z()) - p3[2])
        d12 = v2[0] * n1[0] + v2[1] * n1[1] + v2[2] * n1[2]
        d21 = v1[0] * n2[0] + v1[1] * n2[1] + v1[2] * n2[2]
        if d12 > 0.01 and d21 > 0.01:
            return True
        if d12 < -0.01 and d21 < -0.01:
            return False
    except Exception:
        return None
    return None


def _face_outward_normal_general(edge: Any, face: Any, p3: tuple[float, float, float]) -> np.ndarray | None:
    """Outward unit normal on any B-Rep face (analytical plane/cylinder + Curve2d surface derivative fallback)."""
    n = _face_outward_normal_at(face, p3)
    if n is not None:
        return np.array(n, dtype=np.float64)
    try:
        sf = BRepAdaptor_Surface(face, True)
        c2 = BRepAdaptor_Curve2d(edge, face)
        f0, f1 = float(c2.FirstParameter()), float(c2.LastParameter())
        if not (-1e6 < f0 < 1e6 and -1e6 < f1 < 1e6):
            return None
        uv = c2.Value(0.5 * (f0 + f1))
        pu = sf.DN(uv.X(), uv.Y(), 1, 0)
        pv = sf.DN(uv.X(), uv.Y(), 0, 1)
        nv = np.cross([pu.X(), pu.Y(), pu.Z()], [pv.X(), pv.Y(), pv.Z()])
        if face.Orientation() == TopAbs_REVERSED:
            nv = -nv
        ln = float(np.linalg.norm(nv))
        return nv / ln if ln > 1e-9 else None
    except Exception:
        return None


def _is_concave_dihedral_edge_ext(edge: Any, f1: Any, f2: Any) -> bool | None:
    """Extended dihedral convexity check supporting BSpline/Cone/Torus adjacent faces."""
    res = _is_concave_dihedral_edge(edge, f1, f2)
    if res is not None:
        return res
    try:
        curve = BRepAdaptor_Curve(edge)
        u1, u2 = float(curve.FirstParameter()), float(curve.LastParameter())
        if not (-1e6 < u1 < 1e6 and -1e6 < u2 < 1e6):
            return None
        p = curve.Value(0.5 * (u1 + u2))
        p3 = (float(p.X()), float(p.Y()), float(p.Z()))
        n1 = _face_outward_normal_general(edge, f1, p3)
        n2 = _face_outward_normal_general(edge, f2, p3)
        if n1 is None or n2 is None or abs(float(np.dot(n1, n2))) > 0.995:
            return None
        pr1 = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f1, pr1)
        c1 = pr1.CentreOfMass()
        pr2 = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f2, pr2)
        c2 = pr2.CentreOfMass()
        v1 = np.array([float(c1.X()) - p3[0], float(c1.Y()) - p3[1], float(c1.Z()) - p3[2]])
        v2 = np.array([float(c2.X()) - p3[0], float(c2.Y()) - p3[1], float(c2.Z()) - p3[2]])
        d12 = float(np.dot(v2, n1))
        d21 = float(np.dot(v1, n2))
        if d12 > 0.01 and d21 > 0.01:
            return True
        if d12 < -0.01 and d21 < -0.01:
            return False
    except Exception:
        return None
    return None


def _count_pockets_and_bosses(
    shape: Any,
    cylinders: list[DetectedCylinder],
    tilted_planes: list[DetectedTiltedPlane],
    z_min: float,
    z_max: float,
    is_rotational: bool = False,
    part_size: tuple[float, float, float] = (0.0, 0.0, 0.0),
    has_chamfers: bool = False,
    has_fillets: bool = False,
) -> tuple[int, int]:
    """Count closed/through recessed pockets and protruding prismatic/curved bosses from B-Rep topology."""
    del cylinders, tilted_planes, z_min, z_max
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    _as_wire = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire
    _as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge

    ef_map = _EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
    max_dim = max(part_size) if any(part_size) else 0.0
    min_dim = min(part_size) if any(part_size) else 0.0

    pockets = 0
    bosses = 0
    deferred_inner_wires: list[float] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = _as_face(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Plane:
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            area = float(props.Mass())
            if area >= 0.35:
                n1 = _plane_outward_normal(face)
                ow = BRepTools.OuterWire_s(face)
                concave_cnt = 0
                convex_cnt = 0
                torus_adj_cnt = 0
                bsp_adj_cnt = 0
                concave_ext = 0
                convex_ext = 0
                total_ow_edges = 0
                ow_first_curve_type = -1
                cc_cyl_axes: list[tuple[float, float, float, float]] = []
                cc_pln_cnt = 0
                cc_adj_faces: list[Any] = []
                eexp = TopExp_Explorer(ow, TopAbs_EDGE)
                while eexp.More():
                    edge = _as_edge(eexp.Current())
                    total_ow_edges += 1
                    if total_ow_edges == 1:
                        try:
                            ow_first_curve_type = int(BRepAdaptor_Curve(edge).GetType())
                        except Exception:
                            ow_first_curve_type = -1
                    if ef_map.Contains(edge):
                        for af in ef_map.FindFromKey(edge):
                            aff = _as_face(af)
                            if not aff.IsSame(face):
                                is_conc = _is_concave_dihedral_edge(edge, face, aff)
                                sf2 = BRepAdaptor_Surface(aff, True)
                                s2_type = sf2.GetType()
                                if is_conc is True:
                                    concave_cnt += 1
                                    cc_adj_faces.append(aff)
                                    if s2_type == GeomAbs_Cylinder:
                                        c2 = sf2.Cylinder()
                                        loc2 = c2.Axis().Location()
                                        cc_cyl_axes.append(
                                            (float(c2.Radius()), float(loc2.X()), float(loc2.Y()), float(loc2.Z()))
                                        )
                                    elif s2_type == GeomAbs_Plane:
                                        cc_pln_cnt += 1
                                elif is_conc is False:
                                    convex_cnt += 1
                                elif s2_type == GeomAbs_Torus:
                                    torus_adj_cnt += 1
                                if s2_type == GeomAbs_BSplineSurface:
                                    bsp_adj_cnt += 1

                                ic_ext = _is_concave_dihedral_edge_ext(edge, face, aff)
                                if ic_ext is True:
                                    concave_ext += 1
                                elif ic_ext is False:
                                    convex_ext += 1
                    eexp.Next()

                # Small fully-enclosed polygonal pocket floor (e.g. precision recess with 6+ concave walls)
                if 0.35 <= area < 1.5 and concave_cnt >= 6 and convex_cnt == 0:
                    pockets += 1

                if area >= 0.95:
                    is_closed_floor = (concave_cnt >= 4 and (concave_cnt + torus_adj_cnt) >= total_ow_edges) or (
                        concave_cnt >= 4 and torus_adj_cnt >= 1
                    )
                    is_large_open_floor = (
                        concave_cnt == 3
                        and area >= 100.0
                        and (concave_cnt + torus_adj_cnt) >= 0.70 * max(total_ow_edges, 1)
                    )
                    is_filleted_floor = area >= 4.0 and concave_cnt >= 2 and torus_adj_cnt >= 1
                    is_coaxial_double_d_bore = False
                    if concave_cnt == 5 and total_ow_edges == 5 and len(cc_cyl_axes) == 3 and cc_pln_cnt == 2:
                        r0, x0, y0, z0 = cc_cyl_axes[0]
                        if all(
                            abs(rc - r0) < 0.1
                            and math.dist((xc, yc, zc), (x0, y0, z0)) < 0.5
                            for rc, xc, yc, zc in cc_cyl_axes[1:]
                        ):
                            is_coaxial_double_d_bore = True

                    is_sealed_cavity = False
                    if concave_cnt == 4 and total_ow_edges == 4 and convex_cnt == 0 and len(cc_adj_faces) == 4:
                        is_sealed_cavity = True
                        for nf in cc_adj_faces:
                            n_ow = BRepTools.OuterWire_s(nf)
                            n_cc = n_cv = 0
                            n_ee = TopExp_Explorer(n_ow, TopAbs_EDGE)
                            while n_ee.More():
                                n_ed = _as_edge(n_ee.Current())
                                if ef_map.Contains(n_ed):
                                    for n_af in ef_map.FindFromKey(n_ed):
                                        n_aff = _as_face(n_af)
                                        if not n_aff.IsSame(nf):
                                            n_ic = _is_concave_dihedral_edge(n_ed, nf, n_aff)
                                            if n_ic is True:
                                                n_cc += 1
                                            elif n_ic is False:
                                                n_cv += 1
                                n_ee.Next()
                            if not (n_cc == 4 and n_cv == 0):
                                is_sealed_cavity = False
                                break

                    nz = abs(float(n1[2])) if n1 is not None else 0.0
                    if (
                        area >= 1.5
                        and convex_cnt == 0
                        and not is_coaxial_double_d_bore
                        and not is_sealed_cavity
                        and (is_closed_floor or is_large_open_floor or is_filleted_floor)
                    ):
                        pockets += 1
                    elif convex_cnt >= 3 and concave_cnt == 0:
                        is_fine_gear_boss = (
                            is_rotational
                            and nz > 0.98
                            and convex_cnt >= 20
                            and area >= 5.0
                            and max_dim > 0.0
                            and (max_dim / convex_cnt) <= 1.6
                        )
                        is_rot_gear_end = (
                            is_rotational
                            and nz > 0.98
                            and (convex_cnt >= 10 or area < 5.0)
                            and not is_fine_gear_boss
                        )
                        is_rot_tooth = is_rotational and nz < 0.95 and area < 25.0
                        if not (is_rot_gear_end or is_rot_tooth):
                            bosses += 1
                    elif area >= 1.5 and convex_ext >= 2 and concave_ext == 0 and not is_rotational:
                        bosses += 1
                    elif (
                        area >= 1.5
                        and convex_ext == 1
                        and concave_ext == 0
                        and total_ow_edges == 1
                        and ow_first_curve_type not in (-1, int(GeomAbs_Circle))
                        and not is_rotational
                    ):
                        bosses += 1
                    elif (
                        area >= 100.0
                        and nz > 0.98
                        and total_ow_edges >= 4
                        and torus_adj_cnt == total_ow_edges
                        and convex_cnt == 0
                        and concave_cnt == 0
                    ):
                        bosses += 1
                    elif (
                        area >= 500.0
                        and bsp_adj_cnt >= 4
                        and total_ow_edges >= 10
                        and concave_cnt == 0
                        and convex_cnt == 0
                        and not is_rotational
                    ):
                        bosses += 1
                    elif (
                        not is_rotational
                        and nz < 0.05
                        and total_ow_edges == 6
                        and convex_ext == 3
                        and concave_ext == 1
                        and 5.0 <= area <= 30.0
                        and has_chamfers
                    ):
                        bosses += 1

                    # Detect non-circular through pockets / windows via invariant InnerWire wall-direction check
                    if area >= 1.5 and n1 is not None:
                        fbox = Bnd_Box()
                        BRepBndLib.Add_s(face, fbox)
                        fmn, fmx = fbox.CornerMin(), fbox.CornerMax()
                        face_span = max(
                            float(fmx.X() - fmn.X()),
                            float(fmx.Y() - fmn.Y()),
                            float(fmx.Z() - fmn.Z()),
                            1e-3,
                        )
                        wexp = TopExp_Explorer(face, TopAbs_WIRE)
                        while wexp.More():
                            w = _as_wire(wexp.Current())
                            if not w.IsSame(ow):
                                ec_types: list[int] = []
                                iw_circles: list[tuple[float, float, float, float]] = []
                                wall_down = 0
                                wall_up = 0
                                wbox = Bnd_Box()
                                BRepBndLib.Add_s(w, wbox)
                                wmn, wmx = wbox.CornerMin(), wbox.CornerMax()
                                w_span = max(
                                    float(wmx.X() - wmn.X()),
                                    float(wmx.Y() - wmn.Y()),
                                    float(wmx.Z() - wmn.Z()),
                                )
                                ieexp = TopExp_Explorer(w, TopAbs_EDGE)
                                while ieexp.More():
                                    ie = _as_edge(ieexp.Current())
                                    crv = BRepAdaptor_Curve(ie)
                                    ec_types.append(int(crv.GetType()))
                                    if crv.GetType() == GeomAbs_Circle:
                                        circ = crv.Circle()
                                        cloc = circ.Location()
                                        iw_circles.append(
                                            (float(circ.Radius()), float(cloc.X()), float(cloc.Y()), float(cloc.Z()))
                                        )
                                    u0_e, u1_e = float(crv.FirstParameter()), float(crv.LastParameter())
                                    if -1e6 < u0_e < 1e6 and -1e6 < u1_e < 1e6 and ef_map.Contains(ie):
                                        pm = crv.Value(0.5 * (u0_e + u1_e))
                                        pm_v = np.array([float(pm.X()), float(pm.Y()), float(pm.Z())], dtype=np.float64)
                                        for af in ef_map.FindFromKey(ie):
                                            aff = _as_face(af)
                                            if not aff.IsSame(face):
                                                pr2 = GProp_GProps()
                                                BRepGProp.SurfaceProperties_s(aff, pr2)
                                                c2 = pr2.CentreOfMass()
                                                c2_v = np.array([float(c2.X()), float(c2.Y()), float(c2.Z())], dtype=np.float64)
                                                proj = float(np.dot(c2_v - pm_v, n1))
                                                if proj < -0.05:
                                                    wall_down += 1
                                                elif proj > 0.05:
                                                    wall_up += 1
                                    ieexp.Next()
                                is_simple_circle = len(ec_types) <= 2 and all(t == int(GeomAbs_Circle) for t in ec_types)
                                is_d_shaft_bore = False
                                if (
                                    len(ec_types) == 5
                                    and len(iw_circles) == 3
                                    and ec_types.count(int(GeomAbs_Line)) == 2
                                ):
                                    r0, x0, y0, z0 = iw_circles[0]
                                    is_d_shaft_bore = all(
                                        abs(rc - r0) < 0.1 and math.dist((xc, yc, zc), (x0, y0, z0)) < 0.15
                                        for rc, xc, yc, zc in iw_circles[1:]
                                    )
                                if (
                                    not is_simple_circle
                                    and not is_d_shaft_bore
                                    and len(ec_types) >= 4
                                    and w_span <= 0.70 * face_span
                                    and wall_down >= len(ec_types)
                                    and wall_up == 0
                                ):
                                    deferred_inner_wires.append(face_span)
                            wexp.Next()
        exp.Next()

    for face_span in deferred_inner_wires:
        is_flat_stencil_plate = (
            min_dim > 0.0 and min_dim <= 5.5 and face_span >= 55.0 and bosses == 0 and not has_fillets
        )
        if not is_flat_stencil_plate:
            pockets += 1
    return pockets, bosses


def _extract_non_axial_conical_chamfers(shape: Any) -> list[DetectedChamfer]:
    """Detect conical chamfers whose axis is not aligned with Z (e.g. cross-holes or side ports)."""
    chamfers: list[DetectedChamfer] = []
    seen_keys: list[tuple[float, float, float, float, float, float, float]] = []
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = _as_face(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Cone:
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            if float(props.Mass()) >= 0.2:
                cone = surf.Cone()
                ax = cone.Axis()
                d = ax.Direction()
                if abs(float(d.Z())) <= 0.98:
                    semi = abs(float(cone.SemiAngle()))
                    ha_deg = math.degrees(semi)
                    if 20.0 <= ha_deg <= 62.0:
                        u0, u1 = float(surf.FirstUParameter()), float(surf.LastUParameter())
                        v0, v1 = float(surf.FirstVParameter()), float(surf.LastVParameter())
                        u_mid = 0.5 * (u0 + u1)
                        p_a = surf.Value(u_mid, v0)
                        p_b = surf.Value(u_mid, v1)
                        ax_v = np.array([float(d.X()), float(d.Y()), float(d.Z())], dtype=np.float64)
                        ax_v /= float(np.linalg.norm(ax_v)) or 1.0
                        dv = np.array(
                            [float(p_b.X() - p_a.X()), float(p_b.Y() - p_a.Y()), float(p_b.Z() - p_a.Z())],
                            dtype=np.float64,
                        )
                        dz_ax = abs(float(np.dot(dv, ax_v)))
                        dr_rad = dz_ax * math.tan(semi)
                        if 0.1 <= dz_ax <= 2.5 and 0.1 <= dr_rad <= 2.5:
                            loc = ax.Location()
                            loc_v = np.array([float(loc.X()), float(loc.Y()), float(loc.Z())], dtype=np.float64)
                            pa_v = np.array([float(p_a.X()), float(p_a.Y()), float(p_a.Z())], dtype=np.float64)
                            pb_v = np.array([float(p_b.X()), float(p_b.Y()), float(p_b.Z())], dtype=np.float64)
                            r_a = float(np.linalg.norm((pa_v - loc_v) - float(np.dot(pa_v - loc_v, ax_v)) * ax_v))
                            r_b = float(np.linalg.norm((pb_v - loc_v) - float(np.dot(pb_v - loc_v, ax_v)) * ax_v))
                            d_out = round(2.0 * max(r_a, r_b), 3)
                            d_in = round(2.0 * min(r_a, r_b), 3)
                            if d_in < 0.15:
                                exp.Next()
                                continue
                            cm = props.CentreOfMass()
                            cx, cy, cz = float(cm.X()), float(cm.Y()), float(cm.Z())
                            is_dup = any(
                                abs(k[0] - cx) < 0.25
                                and abs(k[1] - cy) < 0.25
                                and abs(k[2] - cz) < 0.25
                                and abs(k[3] - d_out) < 0.1
                                and abs(k[4] - d_in) < 0.1
                                and abs(k[5] - ha_deg) < 1.0
                                for k in seen_keys
                            )
                            if not is_dup:
                                seen_keys.append((cx, cy, cz, d_out, d_in, ha_deg, dz_ax))
                                p_mid = surf.Value(u_mid, 0.5 * (v0 + v1))
                                p_u = surf.DN(u_mid, 0.5 * (v0 + v1), 1, 0)
                                p_v = surf.DN(u_mid, 0.5 * (v0 + v1), 0, 1)
                                n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
                                if face.Orientation() == TopAbs_REVERSED:
                                    n_vec = -n_vec
                                pm_v = np.array([float(p_mid.X()), float(p_mid.Y()), float(p_mid.Z())], dtype=np.float64)
                                rad_v = (pm_v - loc_v) - float(np.dot(pm_v - loc_v, ax_v)) * ax_v
                                is_internal = float(np.dot(n_vec, rad_v)) < 0.0
                                chamfers.append(
                                    DetectedChamfer(
                                        is_internal=is_internal,
                                        diameter_outer=d_out,
                                        diameter_inner=d_in,
                                        z_start=round(min(float(p_a.Z()), float(p_b.Z())), 3),
                                        z_end=round(max(float(p_a.Z()), float(p_b.Z())), 3),
                                        angle_deg=round(ha_deg, 2),
                                        width=round(dz_ax, 3),
                                        is_planar=False,
                                    )
                                )
        exp.Next()
    return chamfers


def _extract_chamfers(cones: list[DetectedCone]) -> list[DetectedChamfer]:
    """Classify narrow conical entry/edge chamfers (excluding pointed tips and steep tapers)."""
    chamfers: list[DetectedChamfer] = []
    for c in cones:
        dr = abs(c.d2 - c.d1) / 2.0
        dz = abs(c.z2 - c.z1)
        d_in = min(c.d1, c.d2)
        if 0.1 <= dz <= 2.5 and 0.1 <= dr <= 2.5 and d_in >= 0.15 and 20.0 <= c.half_angle_deg <= 62.0:
            chamfers.append(
                DetectedChamfer(
                    is_internal=c.is_internal,
                    diameter_outer=round(max(c.d1, c.d2), 3),
                    diameter_inner=round(d_in, 3),
                    z_start=round(min(c.z1, c.z2), 3),
                    z_end=round(max(c.z1, c.z2), 3),
                    angle_deg=round(c.half_angle_deg, 2),
                    width=round(dz, 3),
                )
            )
    chamfers.sort(key=lambda item: (not item.is_internal, item.z_start))
    return chamfers


def _sample_wire_polyline_xy(wire: Any, face: Any) -> list[tuple[float, float]]:
    """Sample an ordered B-Rep wire into a clean 2D XY polyline."""
    pts: list[tuple[float, float]] = []
    wexp = BRepTools_WireExplorer(wire, face)
    while wexp.More():
        edge = wexp.Current()
        curve = BRepAdaptor_Curve(edge)
        u0, u1 = curve.FirstParameter(), curve.LastParameter()
        edge_pts: list[tuple[float, float]] = []
        if curve.GetType() == GeomAbs_Line:
            pa = curve.Value(u0)
            pb = curve.Value(u1)
            edge_pts = [(round(float(pa.X()), 4), round(float(pa.Y()), 4)), (round(float(pb.X()), 4), round(float(pb.Y()), 4))]
        else:
            deflection = GCPnts_UniformDeflection(curve, 0.02, u0, u1, True)
            if deflection.IsDone() and deflection.NbPoints() >= 2:
                for idx in range(1, deflection.NbPoints() + 1):
                    p = deflection.Value(idx)
                    edge_pts.append((round(float(p.X()), 4), round(float(p.Y()), 4)))
            else:
                for k in range(13):
                    p = curve.Value(u0 + (u1 - u0) * (k / 12.0))
                    edge_pts.append((round(float(p.X()), 4), round(float(p.Y()), 4)))

        if edge.Orientation() == TopAbs_REVERSED:
            edge_pts.reverse()

        for pt in edge_pts:
            if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) > 1e-3:
                pts.append(pt)
        wexp.Next()

    if len(pts) >= 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.02:
        pts[-1] = pts[0]
    return pts


def _detect_engravings(shape: Any) -> list[DetectedEngraving]:
    """Detect shallow recessed/raised 3D engraving clusters on Z-normal planar faces in STEP B-Rep."""
    if not HAS_OCP or shape is None:
        return []

    levels: dict[float, list[dict[str, Any]]] = {}
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _as_face(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() != GeomAbs_Plane:
            explorer.Next()
            continue
        pln = surf.Plane()
        n = pln.Axis().Direction()
        if abs(n.Z()) <= 0.98:
            explorer.Next()
            continue
        nz = -n.Z() if face.Orientation() == TopAbs_REVERSED else n.Z()
        z_val = round(float(pln.Location().Z()), 3)
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = float(props.Mass())
        if area < 0.01:
            explorer.Next()
            continue
        fb = Bnd_Box()
        BRepBndLib.Add_s(face, fb)
        mn, mx = fb.CornerMin(), fb.CornerMax()
        entry = {
            "face": face,
            "area": area,
            "nz": 1.0 if nz >= 0.0 else -1.0,
            "bbox": (float(mn.X()), float(mn.Y()), float(mx.X()), float(mx.Y())),
        }
        # Merge into existing Z cluster within 0.01 mm
        matched_key = None
        for key in levels:
            if abs(key - z_val) <= 0.01:
                matched_key = key
                break
        if matched_key is None:
            levels[z_val] = [entry]
        else:
            levels[matched_key].append(entry)
        explorer.Next()

    if len(levels) < 2:
        return []

    summaries: list[dict[str, Any]] = []
    for z_val, items in sorted(levels.items()):
        total_area = sum(it["area"] for it in items)
        max_item = max(items, key=lambda it: it["area"])
        xs_min = min(it["bbox"][0] for it in items)
        ys_min = min(it["bbox"][1] for it in items)
        xs_max = max(it["bbox"][2] for it in items)
        ys_max = max(it["bbox"][3] for it in items)
        summaries.append(
            {
                "z": z_val,
                "items": items,
                "total_area": total_area,
                "max_area": max_item["area"],
                "nz": max_item["nz"],
                "bbox": (xs_min, ys_min, xs_max, ys_max),
                "host_bbox": max_item["bbox"],
            }
        )

    engravings: list[DetectedEngraving] = []
    used_floors: set[float] = set()
    for surf_lvl in summaries:
        if surf_lvl["total_area"] < 40.0 or surf_lvl["max_area"] < 20.0:
            continue
        sx0, sy0, sx1, sy1 = surf_lvl["host_bbox"]
        for fl_lvl in summaries:
            if fl_lvl["z"] == surf_lvl["z"] or fl_lvl["z"] in used_floors:
                continue
            depth = abs(surf_lvl["z"] - fl_lvl["z"])
            if not (0.05 <= depth <= 1.0):
                continue
            # Engraved floor must share the host face normal direction and lie inside the material
            if fl_lvl["nz"] != surf_lvl["nz"]:
                continue
            if (surf_lvl["z"] - fl_lvl["z"]) * surf_lvl["nz"] <= 0.0:
                continue
            # Reject major steps/pockets: engraving glyphs are small relative to the host face
            if fl_lvl["max_area"] > 0.25 * surf_lvl["max_area"]:
                continue
            if fl_lvl["total_area"] > 0.35 * surf_lvl["total_area"]:
                continue
            fx0, fy0, fx1, fy1 = fl_lvl["bbox"]
            if fx0 < sx0 - 0.5 or fy0 < sy0 - 0.5 or fx1 > sx1 + 0.5 or fy1 > sy1 + 0.5:
                continue

            _as_wire = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire
            polylines: list[list[tuple[float, float]]] = []
            for it in fl_lvl["items"]:
                w_exp = TopExp_Explorer(it["face"], TopAbs_WIRE)
                while w_exp.More():
                    poly = _sample_wire_polyline_xy(_as_wire(w_exp.Current()), it["face"])
                    if len(poly) >= 2:
                        polylines.append(poly)
                    w_exp.Next()

            if not polylines:
                continue
            # Require either multiple glyph faces or a multi-segment single recessed emblem
            if len(fl_lvl["items"]) == 1 and (fl_lvl["max_area"] > 35.0 or sum(len(p) for p in polylines) < 4):
                continue

            used_floors.add(fl_lvl["z"])
            engravings.append(
                DetectedEngraving(
                    surface_type="plane",
                    z_surface=round(surf_lvl["z"], 3),
                    depth=round(depth, 3),
                    center_x=round(0.5 * (fx0 + fx1), 3),
                    center_y=round(0.5 * (fy0 + fy1), 3),
                    bbox_xy=(round(fx0, 3), round(fy0, 3), round(fx1, 3), round(fy1, 3)),
                    face_count=len(fl_lvl["items"]),
                    polylines=polylines,
                )
            )

    engravings.extend(_detect_curved_engravings(shape))
    return engravings


def _sample_wire_polyline_3d(wire: Any, face: Any, deflection: float = 0.08) -> list[tuple[float, float, float]]:
    """Sample a 3D B-Rep wire into ordered (x, y, z) polyline vertices."""
    pts: list[tuple[float, float, float]] = []
    wexp = BRepTools_WireExplorer(wire, face)
    while wexp.More():
        edge = wexp.Current()
        try:
            ac = BRepAdaptor_Curve(edge)
            if ac.GetType() == GeomAbs_Line:
                p0 = ac.Value(ac.FirstParameter())
                p1 = ac.Value(ac.LastParameter())
                seg = [
                    (round(float(p0.X()), 3), round(float(p0.Y()), 3), round(float(p0.Z()), 3)),
                    (round(float(p1.X()), 3), round(float(p1.Y()), 3), round(float(p1.Z()), 3)),
                ]
            else:
                disc = GCPnts_UniformDeflection(ac, deflection)
                if disc.IsDone() and disc.NbPoints() >= 2:
                    seg = [
                        (
                            round(float(disc.Value(i).X()), 3),
                            round(float(disc.Value(i).Y()), 3),
                            round(float(disc.Value(i).Z()), 3),
                        )
                        for i in range(1, disc.NbPoints() + 1)
                    ]
                else:
                    p0 = ac.Value(ac.FirstParameter())
                    p1 = ac.Value(ac.LastParameter())
                    seg = [
                        (round(float(p0.X()), 3), round(float(p0.Y()), 3), round(float(p0.Z()), 3)),
                        (round(float(p1.X()), 3), round(float(p1.Y()), 3), round(float(p1.Z()), 3)),
                    ]
            if edge.Orientation() == TopAbs_REVERSED:
                seg.reverse()
            for pt in seg:
                if (
                    not pts
                    or math.sqrt(
                        (pt[0] - pts[-1][0]) ** 2 + (pt[1] - pts[-1][1]) ** 2 + (pt[2] - pts[-1][2]) ** 2
                    )
                    > 0.02
                ):
                    pts.append(pt)
        except Exception:
            pass
        wexp.Next()
    return pts


def _detect_curved_engravings(shape: Any) -> list[DetectedEngraving]:
    """Detect recessed 3D engraving pockets on coaxial cylindrical and conical external faces."""
    if not HAS_OCP or shape is None:
        return []

    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    _as_wire = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire

    cyl_faces: list[dict[str, Any]] = []
    cone_faces: list[dict[str, Any]] = []

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _as_face(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        if stype not in {GeomAbs_Cylinder, GeomAbs_Cone}:
            explorer.Next()
            continue

        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = float(props.Mass())
        if area < 0.02:
            explorer.Next()
            continue

        fb = Bnd_Box()
        BRepBndLib.Add_s(face, fb)
        mn, mx = fb.CornerMin(), fb.CornerMax()
        z0, z1 = float(mn.Z()), float(mx.Z())
        u_span = abs(float(surf.LastUParameter()) - float(surf.FirstUParameter()))

        if stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax_dir = cyl.Axis().Direction()
            ax_loc = cyl.Axis().Location()
            if abs(ax_dir.Z()) <= 0.98 or math.hypot(ax_loc.X(), ax_loc.Y()) > 0.5:
                explorer.Next()
                continue
            cyl_faces.append(
                {
                    "face": face,
                    "radius": float(cyl.Radius()),
                    "z_min": z0,
                    "z_max": z1,
                    "area": area,
                    "u_span": u_span,
                    "bbox_xy": (float(mn.X()), float(mn.Y()), float(mx.X()), float(mx.Y())),
                }
            )
        else:
            cone = surf.Cone()
            ax_dir = cone.Axis().Direction()
            ax_loc = cone.Axis().Location()
            if abs(ax_dir.Z()) <= 0.98 or math.hypot(ax_loc.X(), ax_loc.Y()) > 0.5:
                explorer.Next()
                continue
            semi = float(cone.SemiAngle())
            ref_r = float(cone.RefRadius())
            loc_z = float(ax_loc.Z())
            dir_sign = 1.0 if ax_dir.Z() >= 0.0 else -1.0
            tan_a = math.tan(semi)
            r_z0 = abs(ref_r + (z0 - loc_z) * dir_sign * tan_a)
            r_z1 = abs(ref_r + (z1 - loc_z) * dir_sign * tan_a)
            slope_dr_dz = (r_z1 - r_z0) / max(z1 - z0, 1e-6)
            cone_faces.append(
                {
                    "face": face,
                    "r_z0": r_z0,
                    "r_z1": r_z1,
                    "z_min": z0,
                    "z_max": z1,
                    "slope": slope_dr_dz,
                    "half_angle_deg": round(abs(math.degrees(semi)), 3),
                    "area": area,
                    "u_span": u_span,
                    "bbox_xy": (float(mn.X()), float(mn.Y()), float(mx.X()), float(mx.Y())),
                }
            )
        explorer.Next()

    engravings: list[DetectedEngraving] = []

    # 1. Cylindrical recessed engravings
    cyl_hosts = [f for f in cyl_faces if f["area"] >= 40.0]
    used_cyl_floors: set[int] = set()
    for host in sorted(cyl_hosts, key=lambda x: x["area"], reverse=True):
        hr = host["radius"]
        candidates: list[tuple[int, dict[str, Any], float]] = []
        for idx, fl in enumerate(cyl_faces):
            if idx in used_cyl_floors or fl["face"].IsSame(host["face"]):
                continue
            depth = hr - fl["radius"]
            if not (0.05 <= depth <= 1.5):
                continue
            # Reject full-360 turned grooves/shoulders
            if fl["u_span"] > 1.75 * math.pi:
                continue
            if fl["area"] > 0.25 * host["area"]:
                continue
            if fl["z_min"] < host["z_min"] - 0.5 or fl["z_max"] > host["z_max"] + 0.5:
                continue
            candidates.append((idx, fl, depth))
        if not candidates:
            continue
        # Group candidates by depth within 0.05 mm
        by_depth: dict[float, list[tuple[int, dict[str, Any]]]] = {}
        for idx, fl, d in candidates:
            key = next((k for k in by_depth if abs(k - d) <= 0.05), None)
            if key is None:
                by_depth[round(d, 3)] = [(idx, fl)]
            else:
                by_depth[key].append((idx, fl))
        for depth, group in by_depth.items():
            total_area = sum(fl["area"] for _, fl in group)
            if total_area > 0.35 * host["area"]:
                continue
            polylines_3d: list[list[tuple[float, float, float]]] = []
            polylines_uv: list[list[tuple[float, float]]] = []
            for idx, fl in group:
                used_cyl_floors.add(idx)
                w_exp = TopExp_Explorer(fl["face"], TopAbs_WIRE)
                while w_exp.More():
                    p3 = _sample_wire_polyline_3d(_as_wire(w_exp.Current()), fl["face"])
                    if len(p3) >= 2:
                        polylines_3d.append(p3)
                        polylines_uv.append(
                            [(round(math.atan2(y, x) * hr, 3), round(z, 3)) for x, y, z in p3]
                        )
                    w_exp.Next()
            if not polylines_3d:
                continue
            xs = [pt[0] for poly in polylines_3d for pt in poly]
            ys = [pt[1] for poly in polylines_3d for pt in poly]
            zs = [pt[2] for poly in polylines_3d for pt in poly]
            engravings.append(
                DetectedEngraving(
                    surface_type="cylinder",
                    z_surface=round(0.5 * (min(zs) + max(zs)), 3),
                    depth=round(depth, 3),
                    center_x=round(0.5 * (min(xs) + max(xs)), 3),
                    center_y=round(0.5 * (min(ys) + max(ys)), 3),
                    bbox_xy=(round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)),
                    face_count=len(group),
                    polylines=polylines_uv,
                    radius_start=round(hr, 3),
                    radius_end=round(hr, 3),
                    z_start=round(min(zs), 3),
                    z_end=round(max(zs), 3),
                    cone_half_angle_deg=0.0,
                    polylines_3d=polylines_3d,
                )
            )

    # 2. Conical recessed engravings
    cone_hosts = [f for f in cone_faces if f["area"] >= 40.0]
    used_cone_floors: set[int] = set()
    for host in sorted(cone_hosts, key=lambda x: x["area"], reverse=True):
        hz0, hz1 = host["z_min"], host["z_max"]
        h_span = max(hz1 - hz0, 1e-6)
        cos_ha = math.cos(math.radians(host["half_angle_deg"]))
        candidates_c: list[tuple[int, dict[str, Any], float]] = []
        for idx, fl in enumerate(cone_faces):
            if idx in used_cone_floors or fl["face"].IsSame(host["face"]):
                continue
            if abs(fl["half_angle_deg"] - host["half_angle_deg"]) > 2.0:
                continue
            if fl["slope"] * host["slope"] < 0.0 and abs(host["slope"]) > 0.02:
                continue
            if fl["u_span"] > 1.75 * math.pi or fl["area"] > 0.25 * host["area"]:
                continue
            if fl["z_min"] < hz0 - 0.5 or fl["z_max"] > hz1 + 0.5:
                continue
            z_mid = 0.5 * (fl["z_min"] + fl["z_max"])
            r_host_mid = host["r_z0"] + (host["r_z1"] - host["r_z0"]) * ((z_mid - hz0) / h_span)
            r_fl_mid = 0.5 * (fl["r_z0"] + fl["r_z1"])
            depth = (r_host_mid - r_fl_mid) * cos_ha
            if not (0.05 <= depth <= 1.5):
                continue
            candidates_c.append((idx, fl, depth))
        if not candidates_c:
            continue
        by_depth_c: dict[float, list[tuple[int, dict[str, Any]]]] = {}
        for idx, fl, d in candidates_c:
            key = next((k for k in by_depth_c if abs(k - d) <= 0.05), None)
            if key is None:
                by_depth_c[round(d, 3)] = [(idx, fl)]
            else:
                by_depth_c[key].append((idx, fl))
        for depth, group in by_depth_c.items():
            total_area = sum(fl["area"] for _, fl in group)
            if total_area > 0.35 * host["area"]:
                continue
            polylines_3d_c: list[list[tuple[float, float, float]]] = []
            polylines_uv_c: list[list[tuple[float, float]]] = []
            r_ref = 0.5 * (host["r_z0"] + host["r_z1"])
            for idx, fl in group:
                used_cone_floors.add(idx)
                w_exp = TopExp_Explorer(fl["face"], TopAbs_WIRE)
                while w_exp.More():
                    p3 = _sample_wire_polyline_3d(_as_wire(w_exp.Current()), fl["face"])
                    if len(p3) >= 2:
                        polylines_3d_c.append(p3)
                        polylines_uv_c.append(
                            [(round(math.atan2(y, x) * r_ref, 3), round(z, 3)) for x, y, z in p3]
                        )
                    w_exp.Next()
            if not polylines_3d_c:
                continue
            xs = [pt[0] for poly in polylines_3d_c for pt in poly]
            ys = [pt[1] for poly in polylines_3d_c for pt in poly]
            zs = [pt[2] for poly in polylines_3d_c for pt in poly]
            engravings.append(
                DetectedEngraving(
                    surface_type="cone",
                    z_surface=round(0.5 * (min(zs) + max(zs)), 3),
                    depth=round(depth, 3),
                    center_x=round(0.5 * (min(xs) + max(xs)), 3),
                    center_y=round(0.5 * (min(ys) + max(ys)), 3),
                    bbox_xy=(round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)),
                    face_count=len(group),
                    polylines=polylines_uv_c,
                    radius_start=round(host["r_z0"], 3),
                    radius_end=round(host["r_z1"], 3),
                    z_start=round(hz0, 3),
                    z_end=round(hz1, 3),
                    cone_half_angle_deg=host["half_angle_deg"],
                    polylines_3d=polylines_3d_c,
                )
            )

    return engravings


def _merge_cylinders(cyls: list[DetectedCylinder]) -> list[DetectedCylinder]:
    merged: list[DetectedCylinder] = []
    for c in cyls:
        found = False
        for m in merged:
            if (
                m.is_internal == c.is_internal
                and abs(m.diameter - c.diameter) < 0.05
                and abs(m.axis_offset - c.axis_offset) < 0.05
                and not (c.z_end < m.z_start - 0.1 or c.z_start > m.z_end + 0.1)
            ):
                m.z_start = round(min(m.z_start, c.z_start), 3)
                m.z_end = round(max(m.z_end, c.z_end), 3)
                found = True
                break
        if not found:
            merged.append(c.model_copy())
    merged.sort(key=lambda item: (item.is_internal, item.z_start))
    return merged


def _detect_grooves_and_threads(
    cylinders: list[DetectedCylinder],
    hex_features: list[DetectedHex],
    z_min: float,
    z_max: float,
) -> tuple[list[DetectedGroove], list[DetectedThread]]:
    """Classify OD grooves and candidate ISO metric threads from detected external cylinders."""
    ext_cyls = sorted([c for c in cylinders if not c.is_internal and c.axis_offset < 0.25], key=lambda c: c.z_start)
    grooves: list[DetectedGroove] = []
    threads: list[DetectedThread] = []

    # Build a unified list of external diameter bands (cylinders + hex)
    bands: list[tuple[float, float, float]] = [(c.z_start, c.z_end, c.diameter) for c in ext_cyls]
    for h in hex_features:
        bands.append((h.z_start, h.z_end, h.circumscribed_diameter))
    bands.sort(key=lambda b: b[0])

    for i in range(1, len(bands) - 1):
        z0, z1, d_cur = bands[i]
        d_prev = bands[i - 1][2]
        d_next = bands[i + 1][2]
        w = round(z1 - z0, 3)
        if d_cur < d_prev - 0.8 and d_cur < d_next - 0.8 and 1.0 <= w <= 12.0:
            # Capture full shoulder-to-shoulder span including chamfer/fillet runouts (clamped to <= 2.5mm each side)
            gap_lo = bands[i - 1][1]
            gap_hi = bands[i + 1][0]
            wz0 = round(gap_lo, 3) if 0.0 < (z0 - gap_lo) <= 2.5 else z0
            wz1 = round(gap_hi, 3) if 0.0 < (gap_hi - z1) <= 2.5 else z1
            grooves.append(
                DetectedGroove(
                    z_start=z0,
                    z_end=z1,
                    width=round(wz1 - wz0, 3),
                    bottom_diameter=d_cur,
                    shoulder_diameter=round(min(d_prev, d_next), 3),
                    wall_z_start=wz0,
                    wall_z_end=wz1,
                )
            )

    # Identify ISO metric thread candidates (cylinder near part end matching ISO nominal D)
    for c in ext_cyls:
        near_end = abs(c.z_end - z_max) < 3.0 or abs(c.z_start - z_min) < 3.0
        if not near_end or c.length < 5.0:
            continue
        for nom_d, pitch in ISO_METRIC_THREADS.items():
            if abs(c.diameter - nom_d) <= 0.15:
                # Prefer threads backed by a relief groove
                has_groove = any(
                    abs(g.z_end - c.z_start) < 1.5 or abs(g.z_start - c.z_end) < 1.5
                    for g in grooves
                )
                if has_groove or nom_d >= 16.0:
                    threads.append(
                        DetectedThread(
                            nominal_diameter=nom_d,
                            pitch=pitch,
                            z_start=c.z_start,
                            z_end=c.z_end,
                            length=round(c.length, 3),
                            designation=f"M{int(nom_d)}x{pitch:g}",
                        )
                    )
                break

    return grooves, threads


def _detect_tilted_baxis_features(
    shape: Any,
    max_outer_radius: float = 0.0,
    min_tilt_deg: float = 15.0,
    max_tilt_deg: float = 75.0,
    max_hole_tilt_deg: float | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
) -> tuple[list[DetectedTiltedHole], list[DetectedTiltedPlane]]:
    """Detect angled holes and angled flat pockets/flats directly on OpenCASCADE B-Rep faces.

    When `max_hole_tilt_deg` is supplied (e.g. 90.5 deg for prismatic parts), strictly horizontal
    cross-holes along X/Y are recognized without misclassifying ordinary vertical box walls as tilted planes.
    """
    if not HAS_OCP or shape is None:
        return [], []
    eff_hole_max_tilt = max_tilt_deg if max_hole_tilt_deg is None else max_hole_tilt_deg

    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    _as_wire = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire

    raw_holes: list[dict[str, Any]] = []
    raw_planes: list[dict[str, Any]] = []

    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = _as_face(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()

        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = float(props.Mass())
        if area < 0.25:
            explorer.Next()
            continue

        u0, u1 = float(surf.FirstUParameter()), float(surf.LastUParameter())
        v0, v1 = float(surf.FirstVParameter()), float(surf.LastVParameter())
        u_mid = 0.5 * (u0 + u1)
        v_mid = 0.5 * (v0 + v1)
        is_rev = face.Orientation() == TopAbs_REVERSED

        if stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax = cyl.Axis()
            d_dir = ax.Direction()
            loc = ax.Location()
            ax_vec = np.array([float(d_dir.X()), float(d_dir.Y()), float(d_dir.Z())], dtype=np.float64)
            ax_norm = float(np.linalg.norm(ax_vec))
            if ax_norm < 1e-9:
                explorer.Next()
                continue
            ax_vec /= ax_norm
            tilt_deg = math.degrees(math.acos(max(0.0, min(1.0, abs(float(ax_vec[2]))))))
            if min_tilt_deg <= tilt_deg <= eff_hole_max_tilt:
                r = float(cyl.Radius())
                if r >= 0.5:
                    p_mid = surf.Value(u_mid, v_mid)
                    p_u = surf.DN(u_mid, v_mid, 1, 0)
                    p_v = surf.DN(u_mid, v_mid, 0, 1)
                    n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
                    if is_rev:
                        n_vec = -n_vec
                    loc_v = np.array([float(loc.X()), float(loc.Y()), float(loc.Z())], dtype=np.float64)
                    diff = np.array([p_mid.X(), p_mid.Y(), p_mid.Z()], dtype=np.float64) - loc_v
                    radial = diff - float(np.dot(diff, ax_vec)) * ax_vec
                    is_internal = float(np.dot(n_vec, radial)) < 0.0
                    if is_internal:
                        # Sample boundary wire vertices to capture exact axial span (angled entry ellipse!)
                        s_vals: list[float] = []
                        w_exp = TopExp_Explorer(face, TopAbs_WIRE)
                        while w_exp.More():
                            pts3 = _sample_wire_polyline_3d(_as_wire(w_exp.Current()), face, deflection=0.08)
                            for px, py, pz in pts3:
                                s_vals.append(float(np.dot(np.array([px, py, pz]) - loc_v, ax_vec)))
                            w_exp.Next()
                        if not s_vals:
                            p_a = surf.Value(u_mid, v0)
                            p_b = surf.Value(u_mid, v1)
                            s_vals = [
                                float(np.dot(np.array([p_a.X(), p_a.Y(), p_a.Z()]) - loc_v, ax_vec)),
                                float(np.dot(np.array([p_b.X(), p_b.Y(), p_b.Z()]) - loc_v, ax_vec)),
                            ]
                        s_lo, s_hi = min(s_vals), max(s_vals)
                        span_deg = math.degrees(abs(u1 - u0))
                        if s_hi - s_lo >= 0.8:
                            raw_holes.append(
                                {
                                    "radius": r,
                                    "loc": loc_v,
                                    "axis": ax_vec,
                                    "s_lo": s_lo,
                                    "s_hi": s_hi,
                                    "span_deg": span_deg,
                                }
                            )

        elif stype == GeomAbs_Plane and area >= 4.0:
            p_u = surf.DN(u_mid, v_mid, 1, 0)
            p_v = surf.DN(u_mid, v_mid, 0, 1)
            n_vec = np.cross([p_u.X(), p_u.Y(), p_u.Z()], [p_v.X(), p_v.Y(), p_v.Z()])
            n_len = float(np.linalg.norm(n_vec))
            if n_len < 1e-9:
                pln = surf.Plane()
                nd = pln.Axis().Direction()
                n_vec = np.array([nd.X(), nd.Y(), nd.Z()], dtype=np.float64)
                n_len = float(np.linalg.norm(n_vec)) or 1.0
            n_vec = n_vec / n_len
            if is_rev:
                n_vec = -n_vec
            tilt_deg = math.degrees(math.acos(max(0.0, min(1.0, abs(float(n_vec[2]))))))
            if min_tilt_deg <= tilt_deg <= max_tilt_deg:
                cm = props.CentreOfMass()
                origin_v = np.array([float(cm.X()), float(cm.Y()), float(cm.Z())], dtype=np.float64)
                # Build deterministic orthonormal basis (u_ax, v_ax, n_vec) matching tilted_plane_basis
                ref = np.array([0.0, 0.0, 1.0]) if abs(float(n_vec[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
                u_ax = np.cross(ref, n_vec)
                u_ax = u_ax / (float(np.linalg.norm(u_ax)) or 1.0)
                v_ax = np.cross(n_vec, u_ax)

                wire_count = 0
                outer_wire = None
                outer_pts_3d: list[tuple[float, float, float]] = []
                # Use OpenCASCADE OuterWire_s so an inner circular hole wire (many tessellated vertices)
                # never overrides a 4-vertex rectangular outer flat/pocket boundary!
                try:
                    outer_wire = BRepTools.OuterWire_s(face)
                    outer_pts_3d = _sample_wire_polyline_3d(outer_wire, face, deflection=0.05)
                except Exception:
                    outer_wire = None
                    outer_pts_3d = []
                inner_wires_3d: list[list[tuple[float, float, float]]] = []
                best_area_2d = -1.0
                w_exp = TopExp_Explorer(face, TopAbs_WIRE)
                while w_exp.More():
                    wire_count += 1
                    cur_w = _as_wire(w_exp.Current())
                    is_outer = outer_wire is not None and cur_w.IsSame(outer_wire)
                    if not is_outer:
                        pts3 = _sample_wire_polyline_3d(cur_w, face, deflection=0.05)
                        if len(pts3) >= 3:
                            if outer_wire is None:
                                u_tmp = [float(np.dot(np.array(p) - origin_v, u_ax)) for p in pts3]
                                v_tmp = [float(np.dot(np.array(p) - origin_v, v_ax)) for p in pts3]
                                a2d = (max(u_tmp) - min(u_tmp)) * (max(v_tmp) - min(v_tmp))
                                if a2d > best_area_2d:
                                    best_area_2d = a2d
                                    outer_pts_3d = pts3
                            else:
                                inner_wires_3d.append(pts3)
                    w_exp.Next()

                if len(outer_pts_3d) >= 3:
                    contour_2d: list[tuple[float, float]] = []
                    us: list[float] = []
                    vs: list[float] = []
                    for px, py, pz in outer_pts_3d:
                        rel = np.array([px, py, pz], dtype=np.float64) - origin_v
                        lu = float(np.dot(rel, u_ax))
                        lv = float(np.dot(rel, v_ax))
                        us.append(lu)
                        vs.append(lv)
                        contour_2d.append((round(lu, 3), round(lv, 3)))
                    inner_contours_2d: list[list[tuple[float, float]]] = []
                    for ipts in inner_wires_3d:
                        ic2: list[tuple[float, float]] = []
                        for px, py, pz in ipts:
                            rel = np.array([px, py, pz], dtype=np.float64) - origin_v
                            ic2.append((round(float(np.dot(rel, u_ax)), 3), round(float(np.dot(rel, v_ax)), 3)))
                        if len(ic2) >= 3:
                            inner_contours_2d.append(ic2)
                    width = round(max(us) - min(us), 3)
                    length = round(max(vs) - min(vs), 3)
                    if width >= 2.0 and length >= 2.0:
                        r_n = math.hypot(float(n_vec[0]), float(n_vec[1]))
                        dist_orig = float(origin_v[0] * n_vec[0] + origin_v[1] * n_vec[1])
                        r_orig = math.hypot(float(origin_v[0]), float(origin_v[1]))
                        if max_outer_radius > 0.0 and r_n > 0.05:
                            est_depth = max(1.0, min(10.0, max_outer_radius * r_n - dist_orig))
                        else:
                            est_depth = 2.0
                        is_pocket = wire_count > 1 or (max_outer_radius > 0.0 and (max_outer_radius - r_orig) >= 1.5)
                        raw_planes.append(
                            {
                                "origin": origin_v,
                                "normal": n_vec,
                                "tilt_deg": round(tilt_deg, 2),
                                "width": width,
                                "length": length,
                                "area": round(area, 2),
                                "is_pocket": is_pocket,
                                "depth": round(est_depth, 3),
                                "contour_2d": contour_2d,
                                "has_inner_wires": wire_count > 1,
                                "inner_contours_2d": inner_contours_2d,
                            }
                        )

        explorer.Next()

    # Merge split B-Rep faces belonging to the same angled hole cylinder
    merged_holes_raw: list[dict[str, Any]] = []
    for h in raw_holes:
        matched = False
        for m in merged_holes_raw:
            if abs(m["radius"] - h["radius"]) > 0.05:
                continue
            dot_ax = float(np.dot(m["axis"], h["axis"]))
            if abs(dot_ax) < 0.995:
                continue
            delta = h["loc"] - m["loc"]
            perp = delta - float(np.dot(delta, m["axis"])) * m["axis"]
            if float(np.linalg.norm(perp)) > 0.15:
                continue
            # Project h's [s_lo, s_hi] onto m's axis
            p_lo = h["loc"] + h["s_lo"] * h["axis"]
            p_hi = h["loc"] + h["s_hi"] * h["axis"]
            s_a = float(np.dot(p_lo - m["loc"], m["axis"]))
            s_b = float(np.dot(p_hi - m["loc"], m["axis"]))
            m["s_lo"] = min(m["s_lo"], s_a, s_b)
            m["s_hi"] = max(m["s_hi"], s_a, s_b)
            m["span_deg"] = m.get("span_deg", 360.0) + h.get("span_deg", 360.0)
            matched = True
            break
        if not matched:
            merged_holes_raw.append(dict(h))

    tilted_holes: list[DetectedTiltedHole] = []
    for m in merged_holes_raw:
        if m.get("span_deg", 360.0) < 200.0:
            continue
        depth = round(m["s_hi"] - m["s_lo"], 3)
        if depth < 1.0:
            continue
        pt_lo = m["loc"] + m["s_lo"] * m["axis"]
        pt_hi = m["loc"] + m["s_hi"] * m["axis"]
        r_lo = math.hypot(float(pt_lo[0]), float(pt_lo[1]))
        r_hi = math.hypot(float(pt_hi[0]), float(pt_hi[1]))
        # Choose entry point as the open exterior end (outer face or outer cylinder surface)
        hi_on_end = (z_max is not None and abs(float(pt_hi[2]) - z_max) < 0.8) or (
            z_min is not None and abs(float(pt_hi[2]) - z_min) < 0.8
        )
        lo_on_end = (z_max is not None and abs(float(pt_lo[2]) - z_max) < 0.8) or (
            z_min is not None and abs(float(pt_lo[2]) - z_min) < 0.8
        )
        hi_on_od = max_outer_radius > 0.0 and (max_outer_radius - r_hi) <= max(m["radius"] * 1.2, 2.0)
        lo_on_od = max_outer_radius > 0.0 and (max_outer_radius - r_lo) <= max(m["radius"] * 1.2, 2.0)
        if (hi_on_end or hi_on_od) and not (lo_on_end or lo_on_od):
            entry_pt = pt_hi
            axis_out = m["axis"]
        elif (lo_on_end or lo_on_od) and not (hi_on_end or hi_on_od):
            entry_pt = pt_lo
            axis_out = -m["axis"]
        elif r_hi > r_lo + 0.05 or (abs(r_hi - r_lo) <= 0.05 and float(pt_hi[2]) >= float(pt_lo[2])):
            entry_pt = pt_hi
            axis_out = m["axis"]
        else:
            entry_pt = pt_lo
            axis_out = -m["axis"]
        tilt_deg = round(math.degrees(math.acos(max(0.0, min(1.0, abs(float(axis_out[2])))))), 2)
        c_deg = round(math.degrees(math.atan2(float(axis_out[1]), float(axis_out[0]))) % 360.0, 3)
        tilted_holes.append(
            DetectedTiltedHole(
                diameter=round(2.0 * m["radius"], 3),
                x=round(float(entry_pt[0]), 3),
                y=round(float(entry_pt[1]), 3),
                z=round(float(entry_pt[2]), 3),
                axis=(round(float(axis_out[0]), 6), round(float(axis_out[1]), 6), round(float(axis_out[2]), 6)),
                tilt_angle_deg=tilt_deg,
                depth=depth,
                c_angle_deg=c_deg,
            )
        )

    # Filter out flat blind-hole bottoms belonging to detected tilted holes so they are not planned as separate milled flats
    def _is_hole_bottom_plane(p: dict[str, Any]) -> bool:
        n = p["normal"]
        o = p["origin"]
        for th in tilted_holes:
            h_ax = np.array(th.axis, dtype=np.float64)
            if abs(float(np.dot(n, h_ax))) < 0.985:
                continue
            h_r = th.diameter * 0.5
            if p["area"] > math.pi * (h_r * 1.25) ** 2 + 1.0:
                continue
            h_bot = np.array([th.x, th.y, th.z], dtype=np.float64) - th.depth * h_ax
            if float(np.linalg.norm(o - h_bot)) <= max(h_r * 1.2, 2.0):
                return True
        return False

    # Deduplicate coplanar split tilted planes
    tilted_planes: list[DetectedTiltedPlane] = []
    dedup_planes: list[dict[str, Any]] = []
    for p in sorted(raw_planes, key=lambda x: x["area"], reverse=True):
        if _is_hole_bottom_plane(p):
            continue
        is_dup = False
        for d in dedup_planes:
            if float(np.dot(d["normal"], p["normal"])) > 0.995:
                plane_dist = abs(float(np.dot(p["origin"] - d["origin"], d["normal"])))
                if plane_dist < 0.1 and float(np.linalg.norm(p["origin"] - d["origin"])) < 2.0:
                    is_dup = True
                    break
        if not is_dup:
            dedup_planes.append(p)
            n = p["normal"]
            o = p["origin"]
            c_deg = round(math.degrees(math.atan2(float(n[1]), float(n[0]))) % 360.0, 3)
            tilted_planes.append(
                DetectedTiltedPlane(
                    origin=(round(float(o[0]), 3), round(float(o[1]), 3), round(float(o[2]), 3)),
                    normal=(round(float(n[0]), 6), round(float(n[1]), 6), round(float(n[2]), 6)),
                    tilt_angle_deg=p["tilt_deg"],
                    c_angle_deg=c_deg,
                    width=p["width"],
                    length=p["length"],
                    area=p["area"],
                    is_pocket=p["is_pocket"],
                    depth=p["depth"],
                    contour_2d=p["contour_2d"],
                    has_inner_wires=bool(p.get("has_inner_wires", False)),
                    inner_contours_2d=list(p.get("inner_contours_2d", [])),
                )
            )

    tilted_holes.sort(key=lambda h: (-h.z, h.c_angle_deg))
    tilted_planes.sort(key=lambda p: (-p.origin[2], p.c_angle_deg))
    return tilted_holes, tilted_planes


def analyze_part(loaded: LoadedPart) -> PartAnalysis:
    """Run Automatic Feature Recognition (AFR) on a loaded STEP or STL part."""
    mesh = loaded.mesh
    z_min = float(loaded.bbox_min[2])
    z_max = float(loaded.bbox_max[2])
    total_len = round(z_max - z_min, 3)

    outer_profile, max_od = _extract_mesh_turning_profile(mesh, z_min, z_max)

    cylinders: list[DetectedCylinder] = []
    cones: list[DetectedCone] = []
    fillets: list[DetectedFillet] = []
    hex_features: list[DetectedHex] = []
    holes: list[DetectedHole] = []
    tilted_holes: list[DetectedTiltedHole] = []
    tilted_planes: list[DetectedTiltedPlane] = []
    chamfers: list[DetectedChamfer] = []
    engravings: list[DetectedEngraving] = []
    pockets_count = 0
    bosses_count = 0

    # Decide if the part is primarily rotational (lathe/mill-turn) or prismatic (3/5-axis mill)
    sx, sy, sz = loaded.size
    xy_ratio = min(sx, sy) / max(sx, sy, 1e-6)
    is_rotational = False

    if loaded.shape is not None and HAS_OCP:
        cylinders, cones, fillets, hex_features, holes = _analyze_brep_faces(loaded.shape, z_min, z_max)
        chamfers = _extract_chamfers(cones)
        chamfers.extend(_extract_non_axial_conical_chamfers(loaded.shape))
        chamfers.extend(_extract_planar_chamfers(loaded.shape, max_dim=max(sx, sy, sz)))
        engravings = _detect_engravings(loaded.shape)
        brep_profile, brep_max_od = _extract_brep_turning_profile(
            loaded.shape, mesh, z_min, z_max, hex_features
        )
        if brep_profile:
            outer_profile = brep_profile
            max_od = round(max(max_od, brep_max_od), 3)
        if cylinders:
            ext_max = max((c.diameter for c in cylinders if not c.is_internal), default=0.0)
            hex_max = max((h.circumscribed_diameter for h in hex_features), default=0.0)
            max_od = round(max(max_od, ext_max, hex_max), 3)
        coaxial_ext = [c for c in cylinders if not c.is_internal and c.axis_offset < 0.25]
        max_coaxial_d = max((c.diameter for c in coaxial_ext), default=0.0)
        max_hex_d = max((h.circumscribed_diameter for h in hex_features), default=0.0)
        outer_hex = (
            len(hex_features) >= 1
            and xy_ratio > 0.85
            and (max_hex_d >= 0.65 * max(sx, sy, 1e-6) or len(coaxial_ext) >= 1)
        )
        is_rotational = outer_hex or (
            len(coaxial_ext) >= 1 and max_coaxial_d >= 0.7 * min(sx, sy) and xy_ratio > 0.90
        )
        tilted_holes, tilted_planes = _detect_tilted_baxis_features(
            loaded.shape,
            max_outer_radius=max_od / 2.0,
            z_min=z_min,
            z_max=z_max,
            min_tilt_deg=15.0 if is_rotational else 8.0,
            max_tilt_deg=75.0 if is_rotational else 85.0,
            max_hole_tilt_deg=75.0 if is_rotational else 90.5,
        )
        pockets_count, bosses_count = _count_pockets_and_bosses(
            loaded.shape,
            cylinders,
            tilted_planes,
            z_min,
            z_max,
            is_rotational=is_rotational,
            part_size=(sx, sy, sz),
            has_chamfers=bool(chamfers),
            has_fillets=bool(fillets),
        )

    grooves, threads = _detect_grooves_and_threads(cylinders, hex_features, z_min, z_max)

    rec_stock_d = _round_stock_diameter(max_od)
    rec_stock_len = round(total_len + 22.0, 1)  # +20 mm chuck grip + 2 mm facing allowance
    mass_steel = round(loaded.volume_mm3 * 7.85e-6, 4)

    inner_profile: list[ProfilePoint] = []
    for h in sorted([x for x in holes if x.is_axial], key=lambda x: x.z_start):
        inner_profile.append(ProfilePoint(z=h.z_start, radius=round(h.diameter / 2.0, 3)))
        inner_profile.append(ProfilePoint(z=h.z_end, radius=round(h.diameter / 2.0, 3)))

    def _safe_xy_extents() -> tuple[float, float, float, float]:
        fx0 = float(loaded.bbox_min[0]) if math.isfinite(float(loaded.bbox_min[0])) else 0.0
        fx1 = float(loaded.bbox_max[0]) if math.isfinite(float(loaded.bbox_max[0])) else 0.0
        fy0 = float(loaded.bbox_min[1]) if math.isfinite(float(loaded.bbox_min[1])) else 0.0
        fy1 = float(loaded.bbox_max[1]) if math.isfinite(float(loaded.bbox_max[1])) else 0.0
        fb_min_x, fb_max_x = min(fx0, fx1), max(fx0, fx1)
        fb_min_y, fb_max_y = min(fy0, fy1), max(fy0, fy1)
        m = loaded.mesh
        if m is not None and len(m.vertices) > 0 and len(m.faces) > 0 and m.bounds is not None:
            mx0, my0 = float(m.bounds[0][0]), float(m.bounds[0][1])
            mx1, my1 = float(m.bounds[1][0]), float(m.bounds[1][1])
            if all(math.isfinite(v) for v in (mx0, mx1, my0, my1)):
                has_mesh_area = (mx1 - mx0) > 1e-6 and (my1 - my0) > 1e-6
                has_fb_area = (fb_max_x - fb_min_x) > 1e-6 and (fb_max_y - fb_min_y) > 1e-6
                if has_mesh_area or not has_fb_area:
                    return (round(mx0, 3), round(mx1, 3), round(my0, 3), round(my1, 3))
        return (round(fb_min_x, 3), round(fb_max_x, 3), round(fb_min_y, 3), round(fb_max_y, 3))

    min_x_out, max_x_out, min_y_out, max_y_out = _safe_xy_extents()

    return PartAnalysis(
        part_name=loaded.path.stem,
        is_rotational=is_rotational,
        spindle_axis="Z",
        total_length=total_len,
        max_outer_diameter=max_od,
        min_x=min_x_out,
        max_x=max_x_out,
        min_y=min_y_out,
        max_y=max_y_out,
        min_z=round(z_min, 3),
        max_z=round(z_max, 3),
        volume_mm3=loaded.volume_mm3,
        estimated_mass_kg_steel=mass_steel,
        recommended_stock_kind="cylinder" if is_rotational else "box",
        recommended_stock_diameter=rec_stock_d,
        recommended_stock_length=rec_stock_len,
        cylinders=cylinders,
        cones=cones,
        fillets=fillets,
        grooves=grooves,
        threads=threads,
        hex_features=hex_features,
        holes=holes,
        tilted_holes=tilted_holes,
        tilted_planes=tilted_planes,
        chamfers=chamfers,
        engravings=engravings,
        pockets_count=pockets_count,
        bosses_count=bosses_count,
        outer_profile=outer_profile,
        inner_profile=inner_profile,
        pmi=loaded.pmi,
    )
