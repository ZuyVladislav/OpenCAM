"""Pure-Rust `openbrep` STEP/B-Rep/CAD/Boolean/Fillet/Doctor/AFR adapter with backend selection."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import trimesh

from .loader import (
    HAS_OCP,
    BRepEdgeInfo,
    BRepFaceInfo,
    LoadedPart,
    _classify_face_orientation,
    _suggest_ops_for_face,
    extract_step_pmi,
)
from .loader import load_step as _load_step_ocp

try:
    import openbrep as _openbrep_mod

    HAS_OPENBREP = all(
        hasattr(_openbrep_mod, name)
        for name in (
            "load_step_file",
            "load_step_bytes",
            "tessellate_step",
            "recognize_features",
            "inspect_step_summary",
            "batch_inspect_steps",
        )
    )
    HAS_OPENBREP_CAD = HAS_OPENBREP and all(
        hasattr(_openbrep_mod, name)
        for name in (
            "BRepSolid",
            "Sketch2D",
            "make_box",
            "make_cylinder",
            "make_cone",
            "make_frustum",
            "make_sphere",
            "make_torus",
            "extrude",
            "revolve",
            "compound",
            "boolean_union",
            "boolean_cut",
            "boolean_intersect",
            "chamfer_edges",
            "fillet_edges",
            "cap_holes",
            "export_step",
            "diagnose_step",
            "heal_step",
        )
    )
    OPENBREP_VERSION = str(getattr(_openbrep_mod, "__version__", "0.1.0"))
except Exception:  # pragma: no cover - optional native extension fallback
    _openbrep_mod = None
    HAS_OPENBREP = False
    HAS_OPENBREP_CAD = False
    OPENBREP_VERSION = None

_VALID_BACKENDS = {"auto", "openbrep", "ocp"}


def _env_require_openbrep() -> bool:
    raw = os.environ.get("OPENCAM_REQUIRE_OPENBREP", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _env_requested_backend(requested: str | None = None) -> str:
    raw = (requested if requested is not None else os.environ.get("OPENCAM_BREP_BACKEND", "auto"))
    val = raw.strip().lower() or "auto"
    if val not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported OPENCAM_BREP_BACKEND={raw!r}. Expected one of: auto, openbrep, ocp."
        )
    return val


def resolve_brep_backend(requested: str | None = None) -> str:
    """Resolve the active B-Rep backend (`openbrep` or `ocp`) respecting env overrides."""
    req = _env_requested_backend(requested)
    require = _env_require_openbrep()

    if require:
        if req == "ocp":
            raise RuntimeError(
                "OPENCAM_REQUIRE_OPENBREP=1 conflicts with OPENCAM_BREP_BACKEND=ocp."
            )
        if not HAS_OPENBREP:
            raise RuntimeError(
                "OPENCAM_REQUIRE_OPENBREP=1 is set, but the native Rust `openbrep` module is not available."
            )
        return "openbrep"

    if req == "openbrep":
        if not HAS_OPENBREP:
            raise RuntimeError(
                "OPENCAM_BREP_BACKEND=openbrep requested, but the native Rust `openbrep` module is not installed."
            )
        return "openbrep"

    if req == "ocp":
        if not HAS_OCP:
            raise RuntimeError(
                "OPENCAM_BREP_BACKEND=ocp requested, but cadquery-ocp (OCP) is not installed."
            )
        return "ocp"

    # auto: prefer pure-Rust openbrep when available, fall back to OpenCASCADE (OCP)
    if HAS_OPENBREP:
        return "openbrep"
    if HAS_OCP:
        return "ocp"
    raise RuntimeError(
        "No B-Rep STEP backend available. Build `crates/openbrep` or install `cadquery-ocp`."
    )


def openbrep_backend_info(requested: str | None = None) -> dict[str, Any]:
    """Inspect active and available B-Rep backends (`openbrep` Rust vs. `ocp` OpenCASCADE)."""
    req = _env_requested_backend(requested)
    require = _env_require_openbrep()
    active: str | None = None
    error: str | None = None
    try:
        active = resolve_brep_backend(req)
    except RuntimeError as exc:
        error = str(exc)

    exports = (
        sorted(n for n in dir(_openbrep_mod) if not n.startswith("_"))
        if _openbrep_mod is not None
        else []
    )
    return {
        "requested_backend": req,
        "active_backend": active,
        "require_openbrep": require,
        "has_openbrep": HAS_OPENBREP,
        "has_openbrep_cad": HAS_OPENBREP_CAD,
        "has_ocp": HAS_OCP,
        "openbrep_version": OPENBREP_VERSION,
        "exports": exports,
        "error": error,
    }


def _require_openbrep_mod() -> Any:
    if not HAS_OPENBREP or _openbrep_mod is None:
        raise RuntimeError(
            "Native Rust `openbrep` extension is not available. Build with maturin from crates/openbrep."
        )
    return _openbrep_mod


def _require_openbrep_cad_mod() -> Any:
    mod = _require_openbrep_mod()
    if not HAS_OPENBREP_CAD:
        raise RuntimeError(
            "Native Rust `openbrep` extension does not include full CAD/Boolean/Doctor exports. Rebuild crates/openbrep."
        )
    return mod


# =============================================================================
# Stage 1: STEP Parsing, Tessellation, AFR & Parallel Batch Inspection
# =============================================================================


def inspect_step_summary_openbrep(source: str | Path | bytes) -> dict[str, Any]:
    """Fast header, unit, and surface-type summary via pure-Rust `openbrep`."""
    mod = _require_openbrep_mod()
    arg = str(source) if isinstance(source, Path) else source
    return dict(mod.inspect_step_summary(arg))


def tessellate_step_openbrep(
    source: str | Path | bytes,
    deflection_mm: float = 0.1,
    extract_edges: bool = True,
) -> dict[str, Any]:
    """Tessellate a STEP file or raw bytes via pure-Rust `openbrep`."""
    mod = _require_openbrep_mod()
    arg = str(source) if isinstance(source, Path) else source
    return dict(mod.tessellate_step(arg, float(deflection_mm), bool(extract_edges)))


def recognize_step_features_openbrep(
    source: str | Path | bytes,
    deflection_mm: float = 0.1,
) -> dict[str, Any]:
    """Run pure-Rust Automatic Feature Recognition (AFR) on a STEP file or bytes."""
    mod = _require_openbrep_mod()
    arg = str(source) if isinstance(source, Path) else source
    return dict(mod.recognize_features(arg, float(deflection_mm)))


def batch_inspect_steps_openbrep(
    paths: Sequence[str | Path],
    deflection_mm: float = 0.1,
    run_afr: bool = True,
    extract_edges: bool = False,
) -> list[dict[str, Any]]:
    """Parallel Rayon batch inspection + tessellation + AFR across STEP files (GIL released)."""
    mod = _require_openbrep_mod()
    str_paths = [str(p) for p in paths]
    return list(
        mod.batch_inspect_steps(
            str_paths,
            float(deflection_mm),
            bool(run_afr),
            bool(extract_edges),
        )
    )


def _unit_vec3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (1.0, 0.0, 0.0)
    return (round(v[0] / n, 5), round(v[1] / n, 5), round(v[2] / n, 5))


def _tess_to_loaded_part(
    path: Path,
    tess: dict[str, Any],
    *,
    unit_name: str = "mm",
    unit_scale_to_mm: float = 1.0,
    step_schema: str = "AUTOMOTIVE_DESIGN",
    pmi_data: Any = None,
) -> LoadedPart:
    verts_flat: list[float] = list(tess["vertices"])
    idxs_flat: list[int] = list(tess["indices"])
    tri_face_ids: list[int] = list(tess["face_ids"])
    if not verts_flat or not idxs_flat:
        raise ValueError(f"openbrep produced empty triangulation for {path}")

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts_flat, dtype=np.float64).reshape(-1, 3),
        faces=np.asarray(idxs_flat, dtype=np.int64).reshape(-1, 3),
        process=True,
    )

    face_catalog: list[BRepFaceInfo] = []
    for f in tess.get("faces", []):
        stype = str(f.get("surface_type", "other"))
        bmin = f.get("bbox_min", [0.0, 0.0, 0.0])
        bmax = f.get("bbox_max", [0.0, 0.0, 0.0])
        center_raw = f.get("center", [0.0, 0.0, 0.0])
        normal_raw = f.get("normal", [0.0, 0.0, 1.0])
        axis_raw = f.get("axis_dir")
        normal = (
            round(float(normal_raw[0]), 4),
            round(float(normal_raw[1]), 4),
            round(float(normal_raw[2]), 4),
        )
        axis_dir = (
            (
                round(float(axis_raw[0]), 4),
                round(float(axis_raw[1]), 4),
                round(float(axis_raw[2]), 4),
            )
            if axis_raw is not None
            else None
        )
        radius = f.get("radius_mm")
        if radius is not None:
            radius = round(float(radius), 3)
        diameter = round(radius * 2.0, 3) if radius is not None else None
        is_internal = bool(f.get("is_internal", False))
        z_span = round(abs(float(bmax[2]) - float(bmin[2])), 3)
        tilt_deg, normal_class = _classify_face_orientation(stype, normal, axis_dir)
        face_catalog.append(
            BRepFaceInfo(
                face_id=int(f["face_id"]),
                surface_type=stype,
                diameter=diameter,
                radius=radius,
                x_min=round(float(bmin[0]), 3),
                x_max=round(float(bmin[0]) if len(bmax) < 1 else float(bmax[0]), 3),
                y_min=round(float(bmin[1]), 3),
                y_max=round(float(bmax[1]), 3),
                z_min=round(float(bmin[2]), 3),
                z_max=round(float(bmax[2]), 3),
                depth_mm=round(float(f.get("v_span", z_span) or z_span), 3),
                tilt_angle_deg=tilt_deg,
                normal_class=normal_class,
                axis_dir=axis_dir,
                center=(
                    round(float(center_raw[0]), 3),
                    round(float(center_raw[1]), 3),
                    round(float(center_raw[2]), 3),
                ),
                normal=normal,
                is_internal=is_internal,
                area=round(float(f.get("area_mm2", 0.0)), 3),
                triangle_start=int(f.get("triangle_start", 0)),
                triangle_count=int(f.get("triangle_count", 0)),
                suggested_ops=_suggest_ops_for_face(
                    stype, is_internal, diameter, z_span, normal, tilt_angle_deg=tilt_deg
                ),
            )
        )

    edge_catalog: list[BRepEdgeInfo] = []
    face_by_id = {f.face_id: f for f in face_catalog}
    for e in tess.get("edges", []):
        pts_raw = e.get("points", [])
        if len(pts_raw) < 2:
            continue
        pts = [
            (round(float(q[0]), 3), round(float(q[1]), 3), round(float(q[2]), 3))
            for q in pts_raw
        ]
        zs = [q[2] for q in pts]
        mid = pts[len(pts) // 2]
        st = _unit_vec3((pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]))
        et = _unit_vec3(
            (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1], pts[-1][2] - pts[-2][2])
        )
        adj_fids = [int(x) for x in e.get("adjacent_face_ids", [])]
        eid = int(e["edge_id"])
        for fid in adj_fids:
            f_obj = face_by_id.get(fid)
            if f_obj is not None and eid not in f_obj.adjacent_edge_ids:
                f_obj.adjacent_edge_ids.append(eid)
        edge_catalog.append(
            BRepEdgeInfo(
                edge_id=eid,
                curve_type=str(e.get("curve_type", "other")),
                length_mm=round(float(e.get("length_mm", 0.0)), 3),
                z_min=round(min(zs), 3),
                z_max=round(max(zs), 3),
                is_closed=bool(e.get("is_closed", False)),
                center=mid,
                points=pts,
                start_tangent=st,
                end_tangent=et,
                adjacent_face_ids=adj_fids,
                suggested_ops=["mill_2d_contour", "mill_chamfer", "mill_curved_engrave"],
            )
        )

    bmin_raw = tess["bbox_min"]
    bmax_raw = tess["bbox_max"]
    return LoadedPart(
        path=path,
        format="step",
        mesh=mesh,
        shape=None,
        bbox_min=(float(bmin_raw[0]), float(bmin_raw[1]), float(bmin_raw[2])),
        bbox_max=(float(bmax_raw[0]), float(bmax_raw[1]), float(bmax_raw[2])),
        volume_mm3=round(float(tess.get("volume_mm3", 0.0)), 3),
        metadata={
            "engine": f"openbrep (Rust {OPENBREP_VERSION})",
            "unit_name": unit_name,
            "unit_scale_to_mm": unit_scale_to_mm,
            "faces": int(len(mesh.faces)),
            "brep_faces": len(face_catalog),
            "brep_edges": len(edge_catalog),
            "pmi_detected": bool(getattr(pmi_data, "has_pmi", False)),
            "step_schema": step_schema,
        },
        render_vertices=verts_flat,
        render_indices=idxs_flat,
        triangle_face_ids=tri_face_ids,
        face_catalog=face_catalog,
        edge_catalog=edge_catalog,
        pmi=pmi_data,
    )


def load_step_openbrep(
    path: str | Path,
    linear_deflection: float = 0.08,
    extract_edges: bool = True,
) -> LoadedPart:
    """Load a STEP file into an OpenCAM `LoadedPart` using the pure-Rust `openbrep` engine."""
    mod = _require_openbrep_mod()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"STEP file not found: {p}")

    model = mod.load_step_file(str(p))
    summary = model.summary()
    tess = model.tessellate(float(linear_deflection), bool(extract_edges))
    pmi_data = extract_step_pmi(p)
    return _tess_to_loaded_part(
        p,
        dict(tess),
        unit_name=str(summary.get("unit_name", "mm")),
        unit_scale_to_mm=float(summary.get("unit_scale_to_mm", 1.0)),
        step_schema=str((summary.get("schemas") or [""])[0]),
        pmi_data=pmi_data,
    )


def load_step_auto(
    path: str | Path,
    linear_deflection: float = 0.08,
    backend: str | None = None,
) -> LoadedPart:
    """Load a STEP file using the backend selected by `OPENCAM_BREP_BACKEND` (`auto|openbrep|ocp`)."""
    active = resolve_brep_backend(backend)
    if active == "openbrep":
        return load_step_openbrep(path, linear_deflection=linear_deflection)
    return _load_step_ocp(path, linear_deflection=linear_deflection)


# =============================================================================
# Stages 2 & 3: Pure-Rust Parametric CAD, 3D Booleans, Fillets/Chamfers,
#               Hole Capping, STEP AP214 Writer & STEP Doctor
# =============================================================================


def make_box_openbrep(
    sx: float,
    sy: float,
    sz: float,
    *,
    origin: Sequence[float] | None = None,
    axis: Sequence[float] | None = None,
    ref_x: Sequence[float] | None = None,
) -> Any:
    """Create an exact analytical box `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.make_box(
        float(sx),
        float(sy),
        float(sz),
        list(origin) if origin is not None else None,
        list(axis) if axis is not None else None,
        list(ref_x) if ref_x is not None else None,
    )


def make_cylinder_openbrep(
    radius: float,
    height: float,
    *,
    origin: Sequence[float] | None = None,
    axis: Sequence[float] | None = None,
    ref_x: Sequence[float] | None = None,
) -> Any:
    """Create an exact analytical cylinder `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.make_cylinder(
        float(radius),
        float(height),
        list(origin) if origin is not None else None,
        list(axis) if axis is not None else None,
        list(ref_x) if ref_x is not None else None,
    )


def make_cone_openbrep(
    r_bottom: float,
    r_top: float,
    height: float,
    *,
    origin: Sequence[float] | None = None,
    axis: Sequence[float] | None = None,
    ref_x: Sequence[float] | None = None,
) -> Any:
    """Create an exact analytical cone or frustum `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.make_cone(
        float(r_bottom),
        float(r_top),
        float(height),
        list(origin) if origin is not None else None,
        list(axis) if axis is not None else None,
        list(ref_x) if ref_x is not None else None,
    )


def make_sphere_openbrep(
    radius: float,
    *,
    origin: Sequence[float] | None = None,
    axis: Sequence[float] | None = None,
    ref_x: Sequence[float] | None = None,
) -> Any:
    """Create an exact analytical sphere `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.make_sphere(
        float(radius),
        list(origin) if origin is not None else None,
        list(axis) if axis is not None else None,
        list(ref_x) if ref_x is not None else None,
    )


def make_torus_openbrep(
    major_radius: float,
    minor_radius: float,
    *,
    origin: Sequence[float] | None = None,
    axis: Sequence[float] | None = None,
    ref_x: Sequence[float] | None = None,
) -> Any:
    """Create an exact analytical torus `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.make_torus(
        float(major_radius),
        float(minor_radius),
        list(origin) if origin is not None else None,
        list(axis) if axis is not None else None,
        list(ref_x) if ref_x is not None else None,
    )


def create_sketch_openbrep(
    plane: str = "XY",
    offset_mm: float = 0.0,
    *,
    origin: Sequence[float] | None = None,
    normal: Sequence[float] | None = None,
    x_axis: Sequence[float] | None = None,
) -> Any:
    """Create a pure-Rust `openbrep.Sketch2D` builder."""
    mod = _require_openbrep_cad_mod()
    return mod.Sketch2D(
        plane,
        float(offset_mm),
        list(origin) if origin is not None else None,
        list(normal) if normal is not None else None,
        list(x_axis) if x_axis is not None else None,
    )


def extrude_openbrep(
    sketch: Any,
    height: float,
    *,
    direction_sign: float = 1.0,
    symmetric: bool = False,
) -> Any:
    """Extrude an `openbrep.Sketch2D` into an exact analytical `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.extrude(sketch, float(height), float(direction_sign), bool(symmetric))


def revolve_openbrep(
    profile_rz: Any,
    *,
    angle_deg: float = 360.0,
    origin: Sequence[float] | None = None,
    axis: Sequence[float] | None = None,
    ref_x: Sequence[float] | None = None,
) -> Any:
    """Revolve a 2D `(r, z)` profile into an exact analytical `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    return mod.revolve(
        profile_rz,
        float(angle_deg),
        list(origin) if origin is not None else None,
        list(axis) if axis is not None else None,
        list(ref_x) if ref_x is not None else None,
    )


def compound_openbrep(solids: Sequence[Any], name: str = "Compound") -> Any:
    """Combine multiple `openbrep.BRepSolid` instances into a multi-body compound."""
    mod = _require_openbrep_cad_mod()
    return mod.compound(list(solids), str(name))


def solid_from_step_openbrep(source: str | Path | bytes, name: str = "StepPart") -> Any:
    """Load a STEP file/bytes directly into an editable `openbrep.BRepSolid`."""
    mod = _require_openbrep_cad_mod()
    arg = str(source) if isinstance(source, Path) else source
    return mod.solid_from_step(arg, str(name))


def boolean_union_openbrep(a: Any, b: Any) -> Any:
    mod = _require_openbrep_cad_mod()
    return mod.boolean_union(a, b)


def boolean_cut_openbrep(a: Any, b: Any) -> Any:
    mod = _require_openbrep_cad_mod()
    return mod.boolean_cut(a, b)


def boolean_intersect_openbrep(a: Any, b: Any) -> Any:
    mod = _require_openbrep_cad_mod()
    return mod.boolean_intersect(a, b)


def chamfer_edges_openbrep(
    solid: Any,
    d1: float,
    d2: float | None = None,
    *,
    edge_filter: str = "all",
    edge_indices: Sequence[int] | None = None,
) -> Any:
    mod = _require_openbrep_cad_mod()
    return mod.chamfer_edges(
        solid,
        float(d1),
        float(d2) if d2 is not None else None,
        str(edge_filter),
        list(edge_indices) if edge_indices is not None else None,
    )


def fillet_edges_openbrep(
    solid: Any,
    radius: float,
    *,
    edge_filter: str = "all",
    edge_indices: Sequence[int] | None = None,
) -> Any:
    mod = _require_openbrep_cad_mod()
    return mod.fillet_edges(
        solid,
        float(radius),
        str(edge_filter),
        list(edge_indices) if edge_indices is not None else None,
    )


def cap_holes_openbrep(
    source: Any,
    *,
    hole_indices: Sequence[int] | None = None,
    min_diameter_mm: float = 1.0,
    max_diameter_mm: float = 80.0,
    cap_thickness_mm: float = 0.5,
    recess_mm: float = 0.02,
    z_only: bool = False,
) -> dict[str, Any]:
    """Generate technological hole caps on a `BRepSolid` or STEP payload in pure Rust."""
    mod = _require_openbrep_cad_mod()
    arg = str(source) if isinstance(source, Path) else source
    return dict(
        mod.cap_holes(
            arg,
            list(hole_indices) if hole_indices is not None else None,
            float(min_diameter_mm),
            float(max_diameter_mm),
            float(cap_thickness_mm),
            float(recess_mm),
            bool(z_only),
        )
    )


def export_step_openbrep(
    solid_or_model: Any,
    path: str | Path | None = None,
    part_name: str = "Part",
) -> str:
    """Export a `BRepSolid` or `StepModel` to ISO 10303-21 STEP AP214 text (and optional file)."""
    mod = _require_openbrep_cad_mod()
    return str(
        mod.export_step(
            solid_or_model,
            str(path) if path is not None else None,
            str(part_name),
        )
    )


def diagnose_step_openbrep(source: str | Path | bytes) -> dict[str, Any]:
    """Run read-only pure-Rust STEP Doctor diagnostics."""
    mod = _require_openbrep_cad_mod()
    arg = str(source) if isinstance(source, Path) else source
    return dict(mod.diagnose_step(arg))


def heal_step_openbrep(
    source: str | Path | bytes,
    *,
    output_path: str | Path | None = None,
    min_edge_length_mm: float = 1e-4,
    sewing_tolerances_mm: Sequence[float] | None = None,
    extrude_wireframe_mm: float = 2.0,
) -> dict[str, Any]:
    """Diagnose and heal a STEP file/bytes in pure Rust and optionally write healed AP214 STEP."""
    mod = _require_openbrep_cad_mod()
    arg = str(source) if isinstance(source, Path) else source
    res = dict(
        mod.heal_step(
            arg,
            float(min_edge_length_mm),
            list(sewing_tolerances_mm) if sewing_tolerances_mm is not None else None,
            float(extrude_wireframe_mm),
        )
    )
    if output_path is not None and res.get("healed_step_bytes"):
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(res["healed_step_bytes"])
        res["healed_step_path"] = str(out_p)
    return res


def solid_to_loaded_part_openbrep(
    solid: Any,
    *,
    name: str = "cad_part.step",
    linear_deflection: float = 0.08,
    extract_edges: bool = True,
) -> LoadedPart:
    """Convert an in-memory Rust `openbrep.BRepSolid` directly into an OpenCAM `LoadedPart` without OCP."""
    tess = dict(solid.tessellate(float(linear_deflection), bool(extract_edges)))
    return _tess_to_loaded_part(Path(name), tess)


def heal_step_auto(
    step_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    backend: str | None = None,
    extrude_wireframe_mm: float = 2.0,
) -> dict[str, Any]:
    """Heal a STEP file using the active B-Rep backend (`openbrep` Rust or `ocp` fallback)."""
    active = resolve_brep_backend(backend)
    src = Path(step_path)
    out_dir = Path(output_dir) if output_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if active == "openbrep":
        out_path = out_dir / f"{src.stem}_healed.step"
        return heal_step_openbrep(
            src,
            output_path=out_path,
            extrude_wireframe_mm=extrude_wireframe_mm,
        )
    from opencam.cad.step_doctor import diagnose_and_heal_step

    res = diagnose_and_heal_step(
        src,
        output_dir=out_dir,
        extrude_wireframe_mm=extrude_wireframe_mm,
    )
    return res.model_dump()


def cap_holes_auto(
    step_path: str | Path,
    *,
    output_path: str | Path | None = None,
    min_hole_diameter_mm: float = 1.0,
    max_hole_diameter_mm: float = 80.0,
    cap_thickness_mm: float = 0.5,
    recess_mm: float = 0.02,
    axis_filter: str = "all",
    backend: str | None = None,
) -> dict[str, Any]:
    """Detect and cap internal holes using the active B-Rep backend (`openbrep` Rust or `ocp`)."""
    active = resolve_brep_backend(backend)
    src = Path(step_path)
    if active == "openbrep":
        res = cap_holes_openbrep(
            src,
            min_diameter_mm=min_hole_diameter_mm,
            max_diameter_mm=max_hole_diameter_mm,
            cap_thickness_mm=cap_thickness_mm,
            recess_mm=recess_mm,
            z_only=(axis_filter == "z_only"),
        )
        if output_path is not None and res.get("capped_step_bytes"):
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(res["capped_step_bytes"])
            res["capped_path"] = str(out_p)
        return res
    from opencam.cad.step_doctor import detect_and_cap_holes_step

    res_ocp = detect_and_cap_holes_step(
        src,
        output_path=output_path,
        min_hole_diameter_mm=min_hole_diameter_mm,
        max_hole_diameter_mm=max_hole_diameter_mm,
        cap_thickness_mm=cap_thickness_mm,
        axis_filter="z_only" if axis_filter == "z_only" else "all",
        recess_mm=recess_mm,
    )
    return res_ocp.model_dump()
