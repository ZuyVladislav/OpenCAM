"""High-performance Rust acceleration adapters for 3D Drop-Cutter & HSM Engagement Analysis.

Provides transparent dispatch to the native PyO3 module `opencam_sim` (`BatchDropCutter`,
`rust_drop_cutter_batch`, `rust_hsm_engagement_profile`) with automatic, behavior-compatible
fallback to OpenCAMLib / NumPy when an older binary without these symbols is loaded.
"""

from __future__ import annotations

import hashlib
import math
import weakref
from typing import Any, Optional, Sequence

import numpy as np
import trimesh

from opencam.models.tools import ToolSpec

try:
    import opencam_sim as _rust_sim
except Exception:  # pragma: no cover
    _rust_sim = None

try:
    from opencamlib import ocl

    HAS_OCL = True
except Exception:  # pragma: no cover
    ocl = None
    HAS_OCL = False

HAS_RUST_DROP_CUTTER = bool(
    _rust_sim is not None and hasattr(_rust_sim, "rust_drop_cutter_batch")
)
HAS_RUST_DROP_CUTTER_CLASS = bool(
    _rust_sim is not None and hasattr(_rust_sim, "BatchDropCutter")
)
HAS_RUST_HSM_ENGAGEMENT = bool(
    _rust_sim is not None and hasattr(_rust_sim, "rust_hsm_engagement_profile")
)

_MAX_BVH_CACHE = 6
_MESH_BDC_CACHE: dict[int, tuple[weakref.ReferenceType[trimesh.Trimesh], bytes, Any]] = {}


def _normalize_tool_type(tool_type: str, radius: float, corner_radius: float) -> tuple[str, float, float]:
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"Invalid cutter radius: {radius} (must be finite and > 0)")
    kind = tool_type.strip().lower()
    if kind in {"ball", "ballmill", "ball_endmill", "spherical"}:
        return ("ball", float(radius), 0.0)
    if kind in {"flat", "endmill", "cyl", "cylindrical", "flat_endmill"}:
        return ("flat", float(radius), 0.0)
    if kind in {"bullnose", "bull", "torus", "toroidal", "corner_radius"}:
        if not math.isfinite(corner_radius) or corner_radius < 0.0:
            raise ValueError(f"Invalid bullnose corner_radius: {corner_radius} (must be finite and >= 0)")
        if corner_radius > radius + 1e-9:
            raise ValueError(f"Invalid bullnose corner_radius: {corner_radius} exceeds radius {radius}")
        return ("bullnose", float(radius), float(min(max(corner_radius, 0.0), radius)))
    raise ValueError(f"Unsupported tool_type '{tool_type}'; expected 'ball', 'flat', or 'bullnose'")


def _mesh_to_flat_buffers(mesh: trimesh.Trimesh) -> tuple[list[float], list[int]]:
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32).ravel()
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32).ravel()
    return verts.tolist(), faces.tolist()


def _mesh_geometry_digest(verts: np.ndarray, faces: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(verts.tobytes())
    h.update(faces.tobytes())
    return h.digest()


def _get_or_build_rust_bdc(mesh: trimesh.Trimesh) -> Any:
    key = id(mesh)
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32).ravel()
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32).ravel()
    digest = _mesh_geometry_digest(verts, faces)
    entry = _MESH_BDC_CACHE.get(key)
    if entry is not None:
        ref, cached_digest, bdc = entry
        if ref() is mesh and cached_digest == digest:
            return bdc
    bdc = _rust_sim.BatchDropCutter(verts.tolist(), faces.tolist())
    if len(_MESH_BDC_CACHE) >= _MAX_BVH_CACHE:
        _MESH_BDC_CACHE.clear()
    try:
        _MESH_BDC_CACHE[key] = (weakref.ref(mesh), digest, bdc)
    except TypeError:
        pass
    return bdc


def _validate_finite_xy_points(xy_points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """NEW-P1-05: Strictly reject any NaN or Inf XY coordinate instead of silently substituting fallback values."""
    pts: list[tuple[float, float]] = []
    for idx, pt in enumerate(xy_points):
        fx, fy = float(pt[0]), float(pt[1])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError(f"Non-finite XY coordinate at index {idx}: ({fx}, {fy}) (NaN/Inf rejected)")
        pts.append((fx, fy))
    return pts


def _drop_cutter_ocl_or_numpy_fallback(
    mesh: trimesh.Trimesh,
    xy_points: Sequence[tuple[float, float]],
    tool_type: str,
    radius: float,
    corner_radius: float,
    z_min: float,
) -> list[float]:
    """OpenCAMLib (if available) or NumPy fallback for 3D drop-cutter evaluation."""
    if not xy_points:
        return []
    finite_pts = _validate_finite_xy_points(xy_points)
    if mesh is None or len(mesh.faces) == 0:
        return [float(z_min)] * len(finite_pts)

    finite_indices = list(range(len(finite_pts)))
    out = [float(z_min)] * len(finite_pts)

    if HAS_OCL and ocl is not None:
        stl_surf = ocl.STLSurf()
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        for f in mesh.faces:
            p0, p1, p2 = verts[f[0]], verts[f[1]], verts[f[2]]
            stl_surf.addTriangle(
                ocl.Triangle(
                    ocl.Point(float(p0[0]), float(p0[1]), float(p0[2])),
                    ocl.Point(float(p1[0]), float(p1[1]), float(p1[2])),
                    ocl.Point(float(p2[0]), float(p2[1]), float(p2[2])),
                )
            )
        diameter = 2.0 * radius
        length = max(40.0, diameter * 4.0)
        # NEW-P1-04: Match Rust drop_cutter.rs exactly — bullnose with corner_radius == radius is a BallCutter!
        if tool_type == "ball" or (tool_type == "bullnose" and abs(corner_radius - radius) <= 1e-6):
            cutter = ocl.BallCutter(diameter, length)
        elif tool_type == "bullnose" and corner_radius > 1e-6:
            cutter = ocl.BullCutter(diameter, corner_radius, length)
        else:
            cutter = ocl.CylCutter(diameter, length)
        bdc = ocl.BatchDropCutter()
        bdc.setSTL(stl_surf)
        bdc.setCutter(cutter)
        for px, py in finite_pts:
            bdc.appendPoint(ocl.CLPoint(px, py, float(z_min)))
        bdc.run()
        for out_idx, cl_pt in zip(finite_indices, bdc.getCLPoints()):
            out[out_idx] = float(cl_pt.z)
        return out

    # Pure NumPy vertex+centroid fallback when neither Rust nor OpenCAMLib is present
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = verts[np.asarray(mesh.faces, dtype=np.int64)]
    sample_pts = np.vstack([verts, tris.mean(axis=1)])
    sx, sy, sz = sample_pts[:, 0], sample_pts[:, 1], sample_pts[:, 2]
    r2 = radius * radius
    r1 = max(0.0, radius - corner_radius)
    for out_idx, (px, py) in zip(finite_indices, finite_pts):
        d2 = (sx - px) ** 2 + (sy - py) ** 2
        mask = d2 <= r2
        if not np.any(mask):
            continue
        if tool_type == "ball" or (tool_type == "bullnose" and abs(corner_radius - radius) <= 1e-6):
            z_tip = sz[mask] + np.sqrt(np.maximum(0.0, r2 - d2[mask])) - radius
        elif tool_type == "bullnose" and corner_radius > 1e-6:
            dist = np.sqrt(d2[mask])
            dr = np.clip(dist - r1, 0.0, corner_radius)
            z_tip = np.where(
                dist <= r1,
                sz[mask],
                sz[mask] + np.sqrt(np.maximum(0.0, corner_radius * corner_radius - dr * dr)) - corner_radius,
            )
        else:
            z_tip = sz[mask]
        out[out_idx] = float(max(z_min, float(np.max(z_tip))))
    return out


def drop_cutter_batch_mesh(
    mesh: trimesh.Trimesh,
    xy_points: Sequence[tuple[float, float]],
    *,
    tool_type: str = "ball",
    radius: float = 5.0,
    corner_radius: float = 0.0,
    z_min: Optional[float] = None,
    prefer_rust: bool = True,
) -> list[float]:
    """Compute exact 3D drop-cutter CL heights for `(x, y)` points over a `trimesh.Trimesh`.

    Uses multi-threaded Rust `opencam_sim.BatchDropCutter` (BVH + rayon) when available,
    falling back transparently to OpenCAMLib / NumPy otherwise.
    """
    norm_type, norm_r, norm_cr = _normalize_tool_type(tool_type, radius, corner_radius)
    if z_min is None:
        if mesh is not None and len(mesh.vertices) > 0:
            z_floor = float(mesh.bounds[0][2]) - 1.0
        else:
            z_floor = -1e6
    else:
        z_floor = float(z_min)
        if not math.isfinite(z_floor):
            raise ValueError(f"Invalid z_min: {z_min} (must be finite)")

    if not xy_points:
        return []
    pts_list = _validate_finite_xy_points(xy_points)
    if mesh is None or not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        return [z_floor] * len(pts_list)

    if prefer_rust and HAS_RUST_DROP_CUTTER:
        if HAS_RUST_DROP_CUTTER_CLASS:
            bdc = _get_or_build_rust_bdc(mesh)
            return list(bdc.drop_batch(pts_list, norm_type, norm_r, norm_cr, z_floor))
        verts_list, faces_list = _mesh_to_flat_buffers(mesh)
        return list(
            _rust_sim.rust_drop_cutter_batch(
                verts_list, faces_list, pts_list, norm_type, norm_r, norm_cr, z_floor
            )
        )

    return _drop_cutter_ocl_or_numpy_fallback(mesh, pts_list, norm_type, norm_r, norm_cr, z_floor)


def drop_cutter_mesh_z(
    mesh: trimesh.Trimesh,
    xy_points: Sequence[tuple[float, float]],
    tool: ToolSpec,
    z_floor: float,
    *,
    use_nose_radius: bool = False,
    prefer_rust: bool = True,
) -> list[float]:
    """ToolSpec-aware wrapper over `drop_cutter_batch_mesh` for 2.5D/3D CAM gouge guarding."""
    radius = max(float(tool.diameter) * 0.5, 0.2)
    cat = tool.category.value if hasattr(tool.category, "value") else str(tool.category)
    if cat == "ballmill":
        tool_type = "ball"
        corner_r = 0.0
    elif use_nose_radius and 0.05 < float(tool.nose_radius) < radius - 1e-4:
        tool_type = "bullnose"
        corner_r = float(tool.nose_radius)
    else:
        tool_type = "flat"
        corner_r = 0.0

    return drop_cutter_batch_mesh(
        mesh,
        xy_points,
        tool_type=tool_type,
        radius=radius,
        corner_radius=corner_r,
        z_min=float(z_floor),
        prefer_rust=prefer_rust,
    )


def _compute_adaptive_feed_factor_py(
    engagement_deg: float,
    target_engagement_deg: float,
    min_feed_factor: float,
    max_feed_factor: float,
    air_cut_feed_factor: float,
) -> float:
    if not math.isfinite(engagement_deg) or not math.isfinite(target_engagement_deg):
        return 1.0
    eng = max(0.0, min(180.0, engagement_deg))
    tgt = max(1.0, min(180.0, target_engagement_deg))
    if eng <= 0.5:
        return max(1.0, air_cut_feed_factor)
    eng_rad = math.radians(eng)
    tgt_rad = math.radians(tgt)
    if eng > tgt:
        ae_tgt = max(1e-6, 1.0 - math.cos(tgt_rad))
        ae_act = max(ae_tgt, 1.0 - math.cos(eng_rad))
        return max(min_feed_factor, min(1.0, (ae_tgt / ae_act) ** 0.85))
    sin_tgt = math.sin(min(tgt_rad, math.pi * 0.5))
    sin_act = max(0.12, math.sin(min(eng_rad, math.pi * 0.5)))
    return max(1.0, min(max_feed_factor, sin_tgt / sin_act))


def _hsm_engagement_python_fallback(
    points_xy: Sequence[tuple[float, float]],
    tool_radius: float,
    stock_bounds: Optional[tuple[float, float, float, float]],
    target_engagement_deg: float,
    cell_size_mm: float,
    min_feed_factor: float,
    max_feed_factor: float,
    air_cut_feed_factor: float,
    max_grid_dim: int,
) -> dict[str, Any]:
    """Pure Python/NumPy 2D SDF engagement fallback matching the Rust implementation."""
    n_segs = max(0, len(points_xy) - 1)
    if n_segs == 0:
        return {
            "engagement_angles_deg": [],
            "avg_engagement_angles_deg": [],
            "adaptive_feed_factors": [],
            "max_engagement_deg": 0.0,
            "mean_engagement_deg": 0.0,
            "air_cut_segments": 0,
            "overload_segments": 0,
            "grid_nx": 0,
            "grid_ny": 0,
            "cell_size_mm": float(cell_size_mm),
            "backend": "python",
        }

    if stock_bounds is None:
        valid_pts = [(float(x), float(y)) for x, y in points_xy if math.isfinite(x) and math.isfinite(y)]
        if not valid_pts:
            return {
                "engagement_angles_deg": [0.0] * n_segs,
                "avg_engagement_angles_deg": [0.0] * n_segs,
                "adaptive_feed_factors": [float(air_cut_feed_factor)] * n_segs,
                "max_engagement_deg": 0.0,
                "mean_engagement_deg": 0.0,
                "air_cut_segments": n_segs,
                "overload_segments": 0,
                "grid_nx": 0,
                "grid_ny": 0,
                "cell_size_mm": float(cell_size_mm),
                "backend": "python",
            }
        pad = tool_radius * 2.0 + 2.0
        xs = [p[0] for p in valid_pts]
        ys = [p[1] for p in valid_pts]
        x_min, x_max, y_min, y_max = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    else:
        x_min, x_max, y_min, y_max = (float(v) for v in stock_bounds)

    max_dim = max(16, min(4096, int(max_grid_dim)))
    gpad = max(cell_size_mm * 3.0, 0.5)
    gx0, gx1 = x_min - gpad, x_max + gpad
    gy0, gy1 = y_min - gpad, y_max + gpad
    span_x, span_y = gx1 - gx0, gy1 - gy0
    cell = max(cell_size_mm, span_x / max(1, max_dim - 1), span_y / max(1, max_dim - 1))
    inv_cell = 1.0 / cell
    nx = max(4, min(max_dim, int(math.ceil(span_x * inv_cell)) + 1))
    ny = max(4, min(max_dim, int(math.ceil(span_y * inv_cell)) + 1))

    xs_g = gx0 + np.arange(nx, dtype=np.float64) * cell
    ys_g = gy0 + np.arange(ny, dtype=np.float64) * cell
    dx_out = np.maximum(x_min - xs_g[None, :], xs_g[None, :] - x_max)
    dy_out = np.maximum(y_min - ys_g[:, None], ys_g[:, None] - y_max)
    sdf = np.where(
        (dx_out > 0.0) & (dy_out > 0.0),
        np.hypot(dx_out, dy_out),
        np.maximum(dx_out, dy_out),
    ).astype(np.float32)

    n_bins = 180
    phis = -0.5 * math.pi + (np.arange(n_bins, dtype=np.float64) + 0.5) * (math.pi / n_bins)
    cos_tab = np.cos(phis)
    sin_tab = np.sin(phis)
    tol_curv = max(1e-3, min(max(0.05 * tool_radius, 1e-3), 0.35 * cell * cell / max(tool_radius, 1e-3)))
    r_probe = max(tool_radius - 0.5 * tol_curv, tool_radius * 0.99)
    sdf_thresh = -tol_curv
    r_pad = tool_radius + 2.5 * cell

    def _carve_capsule(ax: float, ay: float, bx: float, by: float) -> None:
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        ix0 = max(0, int(math.floor((min(ax, bx) - r_pad - gx0) * inv_cell)))
        ix1 = min(nx - 1, int(math.ceil((max(ax, bx) + r_pad - gx0) * inv_cell)))
        iy0 = max(0, int(math.floor((min(ay, by) - r_pad - gy0) * inv_cell)))
        iy1 = min(ny - 1, int(math.ceil((max(ay, by) + r_pad - gy0) * inv_cell)))
        if ix0 > ix1 or iy0 > iy1:
            return
        sub_x = xs_g[ix0 : ix1 + 1][None, :]
        sub_y = ys_g[iy0 : iy1 + 1][:, None]
        ux = sub_x - ax
        uy = sub_y - ay
        if l2 <= 1e-12:
            dist = np.hypot(ux, uy)
        else:
            t = np.clip((ux * vx + uy * vy) / l2, 0.0, 1.0)
            dist = np.hypot(ux - t * vx, uy - t * vy)
        vals = (tool_radius - dist).astype(np.float32)
        sdf[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.maximum(sdf[iy0 : iy1 + 1, ix0 : ix1 + 1], vals)

    def _measure_arc(px: float, py: float, tx: float, ty: float) -> float:
        nx_v, ny_v = -ty, tx
        qx = px + r_probe * (cos_tab * tx + sin_tab * nx_v)
        qy = py + r_probe * (cos_tab * ty + sin_tab * ny_v)
        fx = (qx - gx0) * inv_cell
        fy = (qy - gy0) * inv_cell
        valid = (fx >= 0.0) & (fy >= 0.0) & (fx < nx - 1) & (fy < ny - 1)
        if not np.any(valid):
            return 0.0
        fxs = fx[valid]
        fys = fy[valid]
        ix = fxs.astype(np.int64)
        iy = fys.astype(np.int64)
        tx_i = fxs - ix
        ty_i = fys - iy
        v00 = sdf[iy, ix]
        v10 = sdf[iy, ix + 1]
        v01 = sdf[iy + 1, ix]
        v11 = sdf[iy + 1, ix + 1]
        vals = (v00 + (v10 - v00) * tx_i) * (1.0 - ty_i) + (v01 + (v11 - v01) * tx_i) * ty_i
        hits = int(np.count_nonzero(vals < sdf_thresh))
        return hits * (180.0 / n_bins)

    if math.isfinite(points_xy[0][0]) and math.isfinite(points_xy[0][1]):
        _carve_capsule(float(points_xy[0][0]), float(points_xy[0][1]), float(points_xy[0][0]), float(points_xy[0][1]))

    step_len = max(cell * 1.25, min(tool_radius * 0.25, max(cell * 2.0, 0.25)))
    peak_angles: list[float] = []
    avg_angles: list[float] = []
    feed_factors: list[float] = []
    global_max = 0.0
    engaged_sum = 0.0
    engaged_cnt = 0
    air_cut_segments = 0
    overload_segments = 0

    for i in range(n_segs):
        x0, y0 = float(points_xy[i][0]), float(points_xy[i][1])
        x1, y1 = float(points_xy[i + 1][0]), float(points_xy[i + 1][1])
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            peak_deg, avg_deg = 0.0, 0.0
        else:
            dx, dy = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len <= 1e-9:
                peak_deg, avg_deg = 0.0, 0.0
            else:
                tx, ty = dx / seg_len, dy / seg_len
                n_sub = max(1, min(2048, int(math.ceil(seg_len / step_len))))
                peak_deg = 0.0
                sum_deg = 0.0
                px_p, py_p = x0, y0
                for k in range(1, n_sub + 1):
                    frac = k / n_sub
                    px, py = x0 + frac * dx, y0 + frac * dy
                    deg = _measure_arc(px, py, tx, ty)
                    if deg > peak_deg:
                        peak_deg = deg
                    sum_deg += deg
                    _carve_capsule(px_p, py_p, px, py)
                    px_p, py_p = px, py
                avg_deg = sum_deg / n_sub

        factor = _compute_adaptive_feed_factor_py(
            peak_deg, target_engagement_deg, min_feed_factor, max_feed_factor, air_cut_feed_factor
        )
        global_max = max(global_max, peak_deg)
        if peak_deg <= 0.5:
            air_cut_segments += 1
        else:
            engaged_sum += peak_deg
            engaged_cnt += 1
        if peak_deg > target_engagement_deg + 2.0:
            overload_segments += 1
        peak_angles.append(round(peak_deg, 2))
        avg_angles.append(round(avg_deg, 2))
        feed_factors.append(round(factor, 4))

    return {
        "engagement_angles_deg": peak_angles,
        "avg_engagement_angles_deg": avg_angles,
        "adaptive_feed_factors": feed_factors,
        "max_engagement_deg": round(global_max, 2),
        "mean_engagement_deg": round(engaged_sum / engaged_cnt, 2) if engaged_cnt > 0 else 0.0,
        "air_cut_segments": air_cut_segments,
        "overload_segments": overload_segments,
        "grid_nx": nx,
        "grid_ny": ny,
        "cell_size_mm": float(cell),
        "backend": "python",
    }


def compute_hsm_engagement_profile(
    points_xy: Sequence[tuple[float, float]],
    tool_radius: float,
    *,
    stock_bounds: Optional[tuple[float, float, float, float]] = None,
    target_engagement_deg: float = 45.0,
    cell_size_mm: float = 0.25,
    min_feed_factor: float = 0.25,
    max_feed_factor: float = 1.5,
    air_cut_feed_factor: float = 1.8,
    max_grid_dim: int = 1024,
    prefer_rust: bool = True,
) -> dict[str, Any]:
    """Compute actual 2D cutter engagement angles (deg) and adaptive feedrate multipliers along an XY path."""
    if not math.isfinite(tool_radius) or tool_radius <= 0.0:
        raise ValueError(f"Invalid tool_radius: {tool_radius}")
    if not math.isfinite(target_engagement_deg) or target_engagement_deg <= 0.0 or target_engagement_deg > 180.0:
        raise ValueError(f"Invalid target_engagement_deg: {target_engagement_deg}")
    if not math.isfinite(cell_size_mm) or cell_size_mm <= 0.0:
        raise ValueError(f"Invalid cell_size_mm: {cell_size_mm}")
    if not math.isfinite(min_feed_factor) or min_feed_factor <= 0.0 or min_feed_factor > 1.0:
        raise ValueError(f"Invalid min_feed_factor: {min_feed_factor}")
    if not math.isfinite(max_feed_factor) or max_feed_factor < 1.0:
        raise ValueError(f"Invalid max_feed_factor: {max_feed_factor}")
    if not math.isfinite(air_cut_feed_factor) or air_cut_feed_factor < 1.0:
        raise ValueError(f"Invalid air_cut_feed_factor: {air_cut_feed_factor}")
    if stock_bounds is not None:
        x0, x1, y0, y1 = stock_bounds
        if not all(math.isfinite(v) for v in (x0, x1, y0, y1)) or x1 <= x0 or y1 <= y0:
            raise ValueError(f"Invalid stock_bounds: {stock_bounds}")

    pts = _validate_finite_xy_points(points_xy)
    if prefer_rust and HAS_RUST_HSM_ENGAGEMENT:
        res = dict(
            _rust_sim.rust_hsm_engagement_profile(
                pts,
                float(tool_radius),
                stock_bounds,
                float(target_engagement_deg),
                float(cell_size_mm),
                float(min_feed_factor),
                float(max_feed_factor),
                float(air_cut_feed_factor),
                int(max_grid_dim),
            )
        )
        res["backend"] = "rust"
        return res

    return _hsm_engagement_python_fallback(
        pts,
        float(tool_radius),
        stock_bounds,
        float(target_engagement_deg),
        float(cell_size_mm),
        float(min_feed_factor),
        float(max_feed_factor),
        float(air_cut_feed_factor),
        int(max_grid_dim),
    )


__all__ = [
    "HAS_RUST_DROP_CUTTER",
    "HAS_RUST_DROP_CUTTER_CLASS",
    "HAS_RUST_HSM_ENGAGEMENT",
    "compute_hsm_engagement_profile",
    "drop_cutter_batch_mesh",
    "drop_cutter_mesh_z",
]
