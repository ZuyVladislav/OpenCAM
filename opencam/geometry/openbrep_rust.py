"""Pure-Rust `openbrep` STEP/B-Rep/AFR adapter with backend selection and OpenCAM LoadedPart bridge."""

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
    OPENBREP_VERSION = str(getattr(_openbrep_mod, "__version__", "0.1.0"))
except Exception:  # pragma: no cover - optional native extension fallback
    _openbrep_mod = None
    HAS_OPENBREP = False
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

    verts_flat: list[float] = list(tess["vertices"])
    idxs_flat: list[int] = list(tess["indices"])
    tri_face_ids: list[int] = list(tess["face_ids"])
    if not verts_flat or not idxs_flat:
        raise ValueError(f"openbrep produced empty triangulation for {p}")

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
        normal = (round(float(normal_raw[0]), 4), round(float(normal_raw[1]), 4), round(float(normal_raw[2]), 4))
        axis_dir = (
            (round(float(axis_raw[0]), 4), round(float(axis_raw[1]), 4), round(float(axis_raw[2]), 4))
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
                x_max=round(float(bmax[0]), 3),
                y_min=round(float(bmin[1]), 3),
                y_max=round(float(bmax[1]), 3),
                z_min=round(float(bmin[2]), 3),
                z_max=round(float(bmax[2]), 3),
                depth_mm=round(float(f.get("v_span", z_span) or z_span), 3),
                tilt_angle_deg=tilt_deg,
                normal_class=normal_class,
                axis_dir=axis_dir,
                center=(round(float(center_raw[0]), 3), round(float(center_raw[1]), 3), round(float(center_raw[2]), 3)),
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
        pts = [(round(float(q[0]), 3), round(float(q[1]), 3), round(float(q[2]), 3)) for q in pts_raw]
        zs = [q[2] for q in pts]
        mid = pts[len(pts) // 2]
        st = _unit_vec3((pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]))
        et = _unit_vec3((pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1], pts[-1][2] - pts[-2][2]))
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
    pmi_data = extract_step_pmi(p)

    return LoadedPart(
        path=p,
        format="step",
        mesh=mesh,
        shape=None,
        bbox_min=(float(bmin_raw[0]), float(bmin_raw[1]), float(bmin_raw[2])),
        bbox_max=(float(bmax_raw[0]), float(bmax_raw[1]), float(bmax_raw[2])),
        volume_mm3=round(float(tess.get("volume_mm3", 0.0)), 3),
        metadata={
            "engine": f"openbrep (Rust {OPENBREP_VERSION})",
            "unit_name": summary.get("unit_name", "mm"),
            "unit_scale_to_mm": summary.get("unit_scale_to_mm", 1.0),
            "faces": int(len(mesh.faces)),
            "brep_faces": len(face_catalog),
            "brep_edges": len(edge_catalog),
            "pmi_detected": pmi_data.has_pmi,
            "step_schema": (summary.get("schemas") or [""])[0],
        },
        render_vertices=verts_flat,
        render_indices=idxs_flat,
        triangle_face_ids=tri_face_ids,
        face_catalog=face_catalog,
        edge_catalog=edge_catalog,
        pmi=pmi_data,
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
