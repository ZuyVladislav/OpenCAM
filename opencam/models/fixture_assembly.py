"""Multi-STEP 3D Fixture Assembly Builder, Geometric Snapping & Rust MachineCollisionTree Guard.

Provides desktop-grade interactive 3D workholding assembly directly in the CAM scene:
- Multi-component fixture assembly from built-in industrial presets (machine vise, fixed/movable jaws,
  3-jaw lathe chuck, M12 strap clamp, jig plate, step block) and multiple user STEP files.
- Rigid 6-DOF placement (`pos_mm=[x, y, z]`, `rot_deg=[rx, ry, rz]`).
- Engineering snaps: `mate_to_table`, `clamp_to_stock`, and `snap_to_part_face` (using B-Rep face center/normal).
- Automatic compilation of the full multi-component assembly into a single protective guard mesh inside
  native Rust `opencam_sim.MachineCollisionTree` + per-component `TriangleBvh` collision attribution.
"""

from __future__ import annotations

import json
import math
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

try:
    import opencam_sim as _rust_sim

    HAS_RUST_MACHINE_TREE = hasattr(_rust_sim, "MachineCollisionTree")
    HAS_RUST_BVH = hasattr(_rust_sim, "TriangleBvh")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_MACHINE_TREE = False
    HAS_RUST_BVH = False

FixtureComponentKind = Literal[
    "vise",
    "jaw_fixed",
    "jaw_movable",
    "chuck_3jaw",
    "strap_clamp",
    "jig_plate",
    "step_block",
    "custom_step",
]
FixtureSnapMode = Literal["snap_to_part_face", "mate_to_table", "clamp_to_stock"]
MAX_FIXTURE_COMPONENTS = 64
MAX_FIXTURE_STEP_BYTES = 25_000_000


class FixtureComponentSpec(BaseModel):
    """Single 3D component in a multi-part workholding / fixture assembly."""

    model_config = ConfigDict(allow_inf_nan=False)

    id: str = Field(default_factory=lambda: f"fix_{uuid.uuid4().hex[:6]}")
    name: str = "Станочные тиски 125"
    kind: FixtureComponentKind = "vise"
    source: Literal["preset", "step_file", "inline_step"] = "preset"
    preset_key: Optional[str] = "machine_vise_125"
    step_filename: Optional[str] = None
    dimensions_mm: tuple[float, float, float] = (140.0, 125.0, 48.0)
    pos_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    color_hex: str = "#475569"
    enabled: bool = True
    snap_history: list[str] = Field(default_factory=list)
    # Local triangle mesh (vertices flat [x,y,z,...], indices [i0,i1,i2,...])
    mesh_vertices: list[float] = Field(default_factory=list)
    mesh_indices: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_component_geometry(self) -> "FixtureComponentSpec":
        if any(not math.isfinite(float(d)) or float(d) <= 0.0 for d in self.dimensions_mm):
            raise ValueError("dimensions_mm must contain 3 positive finite numbers.")
        if any(not math.isfinite(float(v)) or abs(float(v)) > 100_000.0 for v in self.pos_mm):
            raise ValueError("pos_mm must contain 3 finite coordinates within +-100,000 mm.")
        if any(not math.isfinite(float(v)) for v in self.rot_deg):
            raise ValueError("rot_deg must contain 3 finite Euler angles.")
        if len(self.mesh_vertices) % 3 != 0 or len(self.mesh_indices) % 3 != 0:
            raise ValueError("mesh_vertices and mesh_indices lengths must be multiples of 3.")
        return self


class FixtureAssemblySpec(BaseModel):
    """Multi-component 3D fixture assembly attached to a CAM setup."""

    model_config = ConfigDict(allow_inf_nan=False)

    setup_id: str = "setup_1"
    table_z_mm: float = 0.0
    components: list[FixtureComponentSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_assembly_limits(self) -> "FixtureAssemblySpec":
        if len(self.components) > MAX_FIXTURE_COMPONENTS:
            raise ValueError(
                f"Fixture assembly exceeds maximum component limit ({len(self.components)} > {MAX_FIXTURE_COMPONENTS})."
            )
        return self


class FixtureCollisionHit(BaseModel):
    """Detected collision between tool/holder and a specific fixture assembly component."""

    frame_index: int
    op_id: str = ""
    component_id: str
    component_name: str
    penetration_mm: float
    contact_point_mm: tuple[float, float, float]
    message: str


class FixtureCollisionReport(BaseModel):
    """Result of compiling the fixture assembly into Rust MachineCollisionTree & checking collisions."""

    setup_id: str
    engine: str
    component_count: int
    compiled_triangle_count: int
    machine_tree_nodes: int
    checked_frames: int
    collision_free: bool
    collision_count: int
    machine_tree_hits: int
    hits: list[FixtureCollisionHit] = Field(default_factory=list)
    compiled_aabb_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    compiled_aabb_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    verification_digest: Optional[str] = None
    is_official_setup_report: bool = True


# =============================================================================
# Parametric 3D Mesh Primitives & Built-in Industrial Fixture Presets
# =============================================================================


def _append_box(
    verts: list[float],
    idxs: list[int],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> None:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    corners = (
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    )
    quads = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
    )
    base = len(verts) // 3
    for c in corners:
        verts.extend([round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)])
    for a, b, c, d in quads:
        idxs.extend([base + a, base + b, base + c, base + a, base + c, base + d])


def _append_cylinder_z(
    verts: list[float],
    idxs: list[int],
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
    segments: int = 24,
) -> None:
    base = len(verts) // 3
    # Bottom center, top center, bottom ring, top ring
    verts.extend([round(cx, 3), round(cy, 3), round(z0, 3)])
    verts.extend([round(cx, 3), round(cy, 3), round(z1, 3)])
    for s in range(segments):
        ang = 2.0 * math.pi * s / segments
        px = cx + radius * math.cos(ang)
        py = cy + radius * math.sin(ang)
        verts.extend([round(px, 3), round(py, 3), round(z0, 3)])
        verts.extend([round(px, 3), round(py, 3), round(z1, 3)])
    for s in range(segments):
        sn = (s + 1) % segments
        b0 = base + 2 + 2 * s
        t0 = b0 + 1
        b1 = base + 2 + 2 * sn
        t1 = b1 + 1
        # Side quad
        idxs.extend([b0, b1, t1, b0, t1, t0])
        # Bottom cap
        idxs.extend([base, b1, b0])
        # Top cap
        idxs.extend([base + 1, t0, t1])


_PRESET_CATALOG: dict[str, dict[str, Any]] = {
    "machine_vise_125": {
        "key": "machine_vise_125",
        "name": "Тиски станочные 125 мм",
        "kind": "vise",
        "dimensions_mm": [160.0, 125.0, 52.0],
        "color_hex": "#334155",
    },
    "vise_jaw_fixed": {
        "key": "vise_jaw_fixed",
        "name": "Губка неподвижная 125×22×38",
        "kind": "jaw_fixed",
        "dimensions_mm": [125.0, 22.0, 38.0],
        "color_hex": "#64748b",
    },
    "vise_jaw_movable": {
        "key": "vise_jaw_movable",
        "name": "Губка подвижная 125×22×38",
        "kind": "jaw_movable",
        "dimensions_mm": [125.0, 22.0, 38.0],
        "color_hex": "#475569",
    },
    "chuck_3jaw_160": {
        "key": "chuck_3jaw_160",
        "name": "Патрон 3-кулачковый Ø160",
        "kind": "chuck_3jaw",
        "dimensions_mm": [160.0, 160.0, 72.0],
        "color_hex": "#3f4f63",
    },
    "strap_clamp_m12": {
        "key": "strap_clamp_m12",
        "name": "Прихват ступенчатый M12",
        "kind": "strap_clamp",
        "dimensions_mm": [90.0, 28.0, 42.0],
        "color_hex": "#b45309",
    },
    "jig_base_plate": {
        "key": "jig_base_plate",
        "name": "Плита кондукторная УСП 220×160",
        "kind": "jig_plate",
        "dimensions_mm": [220.0, 160.0, 24.0],
        "color_hex": "#4b5563",
    },
    "step_block_support": {
        "key": "step_block_support",
        "name": "Опора ступенчатая / параллелька",
        "kind": "step_block",
        "dimensions_mm": [100.0, 20.0, 32.0],
        "color_hex": "#6b7280",
    },
}


def list_fixture_presets() -> list[dict[str, Any]]:
    """Return built-in industrial workholding presets for the 3D Fixture Assembly panel."""
    return [dict(v) for v in _PRESET_CATALOG.values()]


def build_preset_fixture_mesh(
    preset_key: str,
    dimensions_mm: Optional[tuple[float, float, float]] = None,
) -> tuple[list[float], list[int]]:
    """Generate a watertight multi-solid 3D triangle mesh for an industrial workholding preset (base at Z=0)."""
    meta = _PRESET_CATALOG.get(preset_key, _PRESET_CATALOG["machine_vise_125"])
    lx, ly, lz = dimensions_mm or tuple(meta["dimensions_mm"])
    lx, ly, lz = max(8.0, float(lx)), max(8.0, float(ly)), max(6.0, float(lz))
    kind = meta["kind"]
    verts: list[float] = []
    idxs: list[int] = []

    if kind == "vise":
        base_h = lz * 0.45
        jaw_t = min(22.0, ly * 0.20)
        # Base bed
        _append_box(verts, idxs, (-lx * 0.5, -ly * 0.5, 0.0), (lx * 0.5, ly * 0.5, base_h))
        # Fixed jaw at -Y
        _append_box(verts, idxs, (-lx * 0.45, -ly * 0.5, base_h), (lx * 0.45, -ly * 0.5 + jaw_t, lz))
        # Movable jaw at +Y
        _append_box(verts, idxs, (-lx * 0.45, ly * 0.5 - jaw_t, base_h), (lx * 0.45, ly * 0.5, lz))
    elif kind == "chuck_3jaw":
        r = max(lx, ly) * 0.5
        body_h = lz * 0.65
        _append_cylinder_z(verts, idxs, 0.0, 0.0, 0.0, body_h, r, segments=28)
        # Three radial jaws at 0, 120, 240 deg
        jaw_len = r * 0.48
        jaw_w = max(12.0, r * 0.24)
        for deg in (0.0, 120.0, 240.0):
            ang = math.radians(deg)
            c, s = math.cos(ang), math.sin(ang)
            r_in = r * 0.36
            r_out = r_in + jaw_len
            # Build oriented jaw box in XY
            j_verts: list[float] = []
            j_idxs: list[int] = []
            _append_box(j_verts, j_idxs, (r_in, -jaw_w * 0.5, body_h), (r_out, jaw_w * 0.5, lz))
            base_v = len(verts) // 3
            for vi in range(0, len(j_verts), 3):
                vx, vy, vz = j_verts[vi], j_verts[vi + 1], j_verts[vi + 2]
                verts.extend([round(c * vx - s * vy, 3), round(s * vx + c * vy, 3), vz])
            idxs.extend(i + base_v for i in j_idxs)
    elif kind == "strap_clamp":
        # Rear step block + horizontal clamping bar + M12 stud
        block_h = lz * 0.72
        bar_t = max(8.0, lz * 0.28)
        _append_box(verts, idxs, (-lx * 0.5, -ly * 0.48, 0.0), (-lx * 0.15, ly * 0.48, block_h))
        _append_box(verts, idxs, (-lx * 0.48, -ly * 0.45, block_h), (lx * 0.5, ly * 0.45, block_h + bar_t))
        _append_cylinder_z(verts, idxs, -lx * 0.05, 0.0, 0.0, lz + 6.0, min(7.0, ly * 0.24), segments=14)
    else:
        # jaw_fixed, jaw_movable, jig_plate, step_block
        _append_box(verts, idxs, (-lx * 0.5, -ly * 0.5, 0.0), (lx * 0.5, ly * 0.5, lz))

    return verts, idxs


def load_fixture_step_mesh(
    *,
    step_path: Optional[str | Path] = None,
    step_content: Optional[str] = None,
    normalize_base_z: bool = True,
    linear_deflection: float = 0.25,
) -> tuple[list[float], list[int], tuple[float, float, float]]:
    """Load an external STEP fixture component via OpenCASCADE and return (verts, idxs, dimensions_mm)."""
    from opencam.geometry.loader import load_step

    if step_content:
        if len(step_content.encode("utf-8", errors="ignore")) > MAX_FIXTURE_STEP_BYTES:
            raise ValueError("STEP fixture payload exceeds 25 MB safety limit.")
        with tempfile.TemporaryDirectory() as td:
            tmp_step = Path(td) / "fixture_component.step"
            tmp_step.write_text(step_content, encoding="utf-8", errors="ignore")
            loaded = load_step(tmp_step, linear_deflection=linear_deflection)
    elif step_path is not None:
        raw_str = str(step_path)
        if any(ch in raw_str for ch in ("\x00", "\r", "\n")):
            raise ValueError("Invalid control characters in fixture step_path.")
        p = Path(step_path)
        if ".." in p.parts:
            raise ValueError("Path traversal '..' is not permitted in fixture step_path.")
        if p.suffix.lower() not in {".step", ".stp"}:
            raise ValueError(f"Unsupported fixture file extension '{p.suffix}'. Only .step/.stp are allowed.")
        if not p.is_file():
            raise FileNotFoundError(f"Fixture STEP file not found: {p}")
        if p.stat().st_size > MAX_FIXTURE_STEP_BYTES:
            raise ValueError("Fixture STEP file exceeds 25 MB safety limit.")
        loaded = load_step(p, linear_deflection=linear_deflection)
    else:
        raise ValueError("Provide either step_path or step_content for custom STEP fixture component.")

    verts = list(loaded.render_vertices)
    idxs = list(loaded.render_indices)
    if not verts or not idxs:
        verts = loaded.mesh.vertices.astype(float).ravel().tolist()
        idxs = loaded.mesh.faces.astype(int).ravel().tolist()

    arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    bmin = arr.min(axis=0)
    bmax = arr.max(axis=0)
    dims = (
        round(float(bmax[0] - bmin[0]), 3),
        round(float(bmax[1] - bmin[1]), 3),
        round(float(bmax[2] - bmin[2]), 3),
    )
    if normalize_base_z:
        # Center XY locally and place bottom face at local Z=0 for predictable snapping
        cx = 0.5 * (bmin[0] + bmax[0])
        cy = 0.5 * (bmin[1] + bmax[1])
        arr[:, 0] -= cx
        arr[:, 1] -= cy
        arr[:, 2] -= bmin[2]
    verts_out = [round(float(v), 3) for v in arr.ravel().tolist()]
    return verts_out, [int(i) for i in idxs], dims


# =============================================================================
# 6-DOF Rigid Transform & Engineering Snapping
# =============================================================================


def _euler_xyz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    ax, ay, az = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def ensure_component_mesh(comp: FixtureComponentSpec) -> FixtureComponentSpec:
    """Populate local triangle mesh if missing (from built-in preset)."""
    if comp.mesh_vertices and comp.mesh_indices:
        return comp
    pkey = comp.preset_key or "machine_vise_125"
    v, i = build_preset_fixture_mesh(pkey, comp.dimensions_mm)
    comp.mesh_vertices = v
    comp.mesh_indices = i
    return comp


def transform_component_mesh(comp: FixtureComponentSpec) -> tuple[np.ndarray, list[int]]:
    """Transform component local vertices by (rot_deg, pos_mm) into world coordinates (Nx3 array, indices)."""
    ensure_component_mesh(comp)
    pts = np.asarray(comp.mesh_vertices, dtype=np.float64).reshape(-1, 3)
    R = _euler_xyz_matrix(comp.rot_deg[0], comp.rot_deg[1], comp.rot_deg[2])
    t = np.asarray(comp.pos_mm, dtype=np.float64)
    world_pts = (pts @ R.T) + t
    return world_pts, list(comp.mesh_indices)


def component_world_aabb(comp: FixtureComponentSpec) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    wpts, _ = transform_component_mesh(comp)
    if len(wpts) == 0:
        return comp.pos_mm, comp.pos_mm
    bmin = wpts.min(axis=0)
    bmax = wpts.max(axis=0)
    return (
        (round(float(bmin[0]), 3), round(float(bmin[1]), 3), round(float(bmin[2]), 3)),
        (round(float(bmax[0]), 3), round(float(bmax[1]), 3), round(float(bmax[2]), 3)),
    )


def snap_fixture_component(
    assembly: FixtureAssemblySpec,
    component_id: str,
    mode: FixtureSnapMode,
    *,
    stock_bbox_min: Optional[tuple[float, float, float]] = None,
    stock_bbox_max: Optional[tuple[float, float, float]] = None,
    part_face: Optional[dict[str, Any]] = None,
    side: str = "auto",
    clearance_mm: float = 0.0,
    table_z_mm: Optional[float] = None,
) -> FixtureComponentSpec:
    """Apply geometric snap (`mate_to_table`, `clamp_to_stock`, `snap_to_part_face`) to one fixture node."""
    if not math.isfinite(float(clearance_mm)):
        raise ValueError("clearance_mm must be finite.")
    if table_z_mm is not None and not math.isfinite(float(table_z_mm)):
        raise ValueError("table_z_mm must be finite.")
    comp = next((c for c in assembly.components if c.id == component_id), None)
    if comp is None:
        raise KeyError(f"Fixture component '{component_id}' not found in assembly.")
    ensure_component_mesh(comp)
    if table_z_mm is not None:
        assembly.table_z_mm = float(table_z_mm)

    bmin, bmax = component_world_aabb(comp)
    px, py, pz = comp.pos_mm

    if mode == "mate_to_table":
        dz = (assembly.table_z_mm + float(clearance_mm)) - bmin[2]
        comp.pos_mm = (round(px, 3), round(py, 3), round(pz + dz, 3))
        comp.snap_history.append(f"mate_to_table(Z={assembly.table_z_mm:.2f})")
        return comp

    if mode == "clamp_to_stock":
        if stock_bbox_min is None or stock_bbox_max is None:
            raise ValueError("stock_bbox_min and stock_bbox_max are required for clamp_to_stock.")
        smin, smax = stock_bbox_min, stock_bbox_max
        scx = 0.5 * (smin[0] + smax[0])
        scy = 0.5 * (smin[1] + smax[1])
        c_cx = 0.5 * (bmin[0] + bmax[0])
        c_cy = 0.5 * (bmin[1] + bmax[1])
        eff_side = side.lower().strip()
        if eff_side == "auto":
            if comp.kind in {"vise", "jig_plate", "chuck_3jaw"}:
                eff_side = "-z"
            elif comp.kind == "jaw_fixed":
                eff_side = "-y"
            elif comp.kind == "jaw_movable":
                eff_side = "+y"
            elif comp.kind == "strap_clamp":
                eff_side = "-x"
            else:
                eff_side = "-z"

        dx, dy, dz = 0.0, 0.0, 0.0
        clr = float(clearance_mm)
        if eff_side == "-z":
            # Seat vise/plate/chuck directly beneath stock bottom face
            dx = scx - c_cx
            dy = scy - c_cy
            dz = (smin[2] - clr) - bmax[2]
        elif eff_side == "+z":
            dx = scx - c_cx
            dy = scy - c_cy
            dz = (smax[2] + clr) - bmin[2]
        elif eff_side == "-x":
            dx = (smin[0] - clr) - bmax[0]
            dy = scy - c_cy
            dz = (assembly.table_z_mm - bmin[2]) if comp.kind == "strap_clamp" else (smin[2] - bmin[2])
        elif eff_side == "+x":
            dx = (smax[0] + clr) - bmin[0]
            dy = scy - c_cy
            dz = (assembly.table_z_mm - bmin[2]) if comp.kind == "strap_clamp" else (smin[2] - bmin[2])
        elif eff_side == "-y":
            dx = scx - c_cx
            dy = (smin[1] - clr) - bmax[1]
            dz = smin[2] - bmin[2]
        elif eff_side == "+y":
            dx = scx - c_cx
            dy = (smax[1] + clr) - bmin[1]
            dz = smin[2] - bmin[2]
        else:
            raise ValueError(f"Unsupported clamp_to_stock side '{side}'. Choose: auto, -x, +x, -y, +y, -z, +z")

        comp.pos_mm = (round(px + dx, 3), round(py + dy, 3), round(pz + dz, 3))
        comp.snap_history.append(f"clamp_to_stock(side={eff_side}, clr={clr:.2f})")
        return comp

    if mode == "snap_to_part_face":
        if not part_face:
            raise ValueError("part_face metadata (center, normal) is required for snap_to_part_face.")
        fc = np.asarray(part_face.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
        fn = np.asarray(part_face.get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
        fn_len = float(np.linalg.norm(fn))
        fn = (fn / fn_len) if fn_len > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        wpts, _ = transform_component_mesh(comp)
        # Project component vertices onto outward face normal to find the closest contact vertex
        projs = wpts @ fn
        min_proj = float(projs.min())
        face_proj = float(np.dot(fc, fn))
        # Center component tangentially on face center while shifting along normal to exact contact + clearance
        c_mid = 0.5 * (wpts.min(axis=0) + wpts.max(axis=0))
        tang_delta = (fc - c_mid) - float(np.dot(fc - c_mid, fn)) * fn
        norm_delta = ((face_proj + float(clearance_mm)) - min_proj) * fn
        shift = tang_delta + norm_delta
        comp.pos_mm = (round(px + float(shift[0]), 3), round(py + float(shift[1]), 3), round(pz + float(shift[2]), 3))
        fid = part_face.get("face_id", "?")
        comp.snap_history.append(f"snap_to_part_face(face={fid}, clr={float(clearance_mm):.2f})")
        return comp

    raise ValueError(f"Unknown snap mode '{mode}'.")


# =============================================================================
# Compilation into Native Rust MachineCollisionTree & Collision Checking
# =============================================================================


def compile_fixture_assembly_mesh(
    assembly: FixtureAssemblySpec,
) -> tuple[list[float], list[int], list[tuple[FixtureComponentSpec, list[float], list[int]]], tuple[float, float, float], tuple[float, float, float]]:
    """Compile all enabled fixture components into one merged world mesh + per-component meshes."""
    merged_v: list[float] = []
    merged_i: list[int] = []
    per_comp: list[tuple[FixtureComponentSpec, list[float], list[int]]] = []
    all_pts: list[np.ndarray] = []

    for comp in assembly.components:
        if not comp.enabled:
            continue
        wpts, idxs = transform_component_mesh(comp)
        if len(wpts) == 0 or not idxs:
            continue
        all_pts.append(wpts)
        flat_v = [float(v) for v in wpts.ravel().tolist()]
        base = len(merged_v) // 3
        merged_v.extend(flat_v)
        merged_i.extend(int(idx) + base for idx in idxs)
        per_comp.append((comp, flat_v, idxs))

    if all_pts:
        cat = np.vstack(all_pts)
        bmin = (round(float(cat[:, 0].min()), 3), round(float(cat[:, 1].min()), 3), round(float(cat[:, 2].min()), 3))
        bmax = (round(float(cat[:, 0].max()), 3), round(float(cat[:, 1].max()), 3), round(float(cat[:, 2].max()), 3))
    else:
        bmin, bmax = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return merged_v, merged_i, per_comp, bmin, bmax


def build_fixture_machine_collision_tree(
    assembly: FixtureAssemblySpec,
    *,
    tool_radius_mm: float = 6.0,
    holder_radius_mm: float = 22.0,
    flute_length_mm: float = 25.0,
    holder_length_mm: float = 55.0,
    safety_margin_mm: float = 0.5,
) -> tuple[Any, int, int, tuple[float, float, float], tuple[float, float, float]]:
    """Compile the full multi-component fixture assembly into a native Rust `MachineCollisionTree` guard layer."""
    merged_v, merged_i, _, bmin, bmax = compile_fixture_assembly_mesh(assembly)
    tri_count = len(merged_i) // 3
    if not (HAS_RUST_MACHINE_TREE and _rust_sim is not None and tri_count > 0):
        return None, tri_count, 0, bmin, bmax

    spec_dict = {
        "machine_key": f"fixture_guard_{assembly.setup_id}",
        "nodes": [
            {
                "id": "machine_table",
                "parent_id": None,
                "role": "table",
                "joint": "fixed",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [],
                "collidable": False,
            },
            {
                "id": "fixture_assembly_guard",
                "parent_id": "machine_table",
                "role": "fixture",
                "joint": "fixed",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [],
                "collidable": True,
            },
            {
                "id": "spindle_x",
                "parent_id": "machine_table",
                "role": "spindle_head",
                "joint": "linear_x",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [],
                "collidable": False,
            },
            {
                "id": "spindle_y",
                "parent_id": "spindle_x",
                "role": "spindle_head",
                "joint": "linear_y",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [],
                "collidable": False,
            },
            {
                "id": "spindle_z",
                "parent_id": "spindle_y",
                "role": "spindle_head",
                "joint": "linear_z",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [],
                "collidable": False,
            },
            {
                "id": "tool_holder",
                "parent_id": "spindle_z",
                "role": "active_tool",
                "joint": "fixed",
                "origin_mm": [0.0, 0.0, 0.0],
                "boxes": [
                    {
                        "min": [-tool_radius_mm, -tool_radius_mm, 0.5],
                        "max": [tool_radius_mm, tool_radius_mm, flute_length_mm],
                    },
                    {
                        "min": [-holder_radius_mm, -holder_radius_mm, flute_length_mm],
                        "max": [holder_radius_mm, holder_radius_mm, flute_length_mm + holder_length_mm],
                    },
                ],
                "collidable": True,
            },
        ],
        "collision_pairs": [
            {
                "node_a": "tool_holder",
                "node_b": "fixture_assembly_guard",
                "code": "FIXTURE_ASSEMBLY_COLLISION",
                "min_clearance_mm": safety_margin_mm,
            }
        ],
    }
    tree = _rust_sim.MachineCollisionTree.from_json(json.dumps(spec_dict))
    tree.add_node_mesh("fixture_assembly_guard", merged_v, merged_i)
    return tree, tri_count, int(tree.node_count()), bmin, bmax


def expand_arc_segment_points(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    *,
    is_cw: bool,
    i_off: Optional[float] = None,
    j_off: Optional[float] = None,
    radius: Optional[float] = None,
    step_mm: float = 1.0,
) -> list[tuple[float, float, float]]:
    """Expand a G02/G03 XY-plane arc (I/J or R format, helical Z supported) into chordal waypoints
    including the endpoint `p1` so swept fixture & machine checks never chord straight across obstacles."""
    x0, y0, z0 = float(p0[0]), float(p0[1]), float(p0[2])
    x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])

    cx: Optional[float] = None
    cy: Optional[float] = None
    r_arc = 0.0

    if i_off is not None or j_off is not None:
        cx = x0 + float(i_off or 0.0)
        cy = y0 + float(j_off or 0.0)
        r_arc = math.hypot(x0 - cx, y0 - cy)
    elif radius is not None and math.isfinite(float(radius)) and abs(float(radius)) > 1e-6:
        r_signed = float(radius)
        r_arc = abs(r_signed)
        dx = x1 - x0
        dy = y1 - y0
        chord = math.hypot(dx, dy)
        if chord > 1e-6 and chord <= 2.0 * r_arc + 1e-4:
            half_c = chord * 0.5
            h = math.sqrt(max(0.0, r_arc * r_arc - half_c * half_c))
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            ux, uy = -dy / chord, dx / chord  # left normal to chord
            # Minor arc (r > 0): CW center lies right (-u), CCW center lies left (+u); flipped for r < 0
            choose_left = (not is_cw) if r_signed > 0.0 else is_cw
            sign = 1.0 if choose_left else -1.0
            cx = mx + sign * h * ux
            cy = my + sign * h * uy

    if cx is None or cy is None or not (math.isfinite(r_arc) and r_arc > 1e-4):
        return [(x1, y1, z1)]

    a0 = math.atan2(y0 - cy, x0 - cx)
    a1 = math.atan2(y1 - cy, x1 - cx)
    same_xy = math.hypot(x1 - x0, y1 - y0) < 1e-5
    if is_cw:
        delta = -2.0 * math.pi if same_xy else (a1 - a0)
        while delta >= 0.0:
            delta -= 2.0 * math.pi
        if delta < -2.0 * math.pi - 1e-6:
            delta += 2.0 * math.pi
    else:
        delta = 2.0 * math.pi if same_xy else (a1 - a0)
        while delta <= 0.0:
            delta += 2.0 * math.pi
        if delta > 2.0 * math.pi + 1e-6:
            delta -= 2.0 * math.pi

    arc_len = abs(delta) * r_arc
    eff_step = max(0.25, float(step_mm))
    chord_tol = 0.002
    cos_arg = max(-1.0, min(1.0, 1.0 - chord_tol / max(r_arc, 1e-6)))
    d_theta_chord = 2.0 * math.acos(cos_arg) if r_arc > chord_tol else math.radians(5.0)
    n_seg = max(
        4,
        int(math.ceil(arc_len / eff_step)),
        int(math.ceil(math.degrees(abs(delta)) / 5.0)),
        int(math.ceil(abs(delta) / max(d_theta_chord, 1e-4))),
    )
    n_seg = min(n_seg, 8192)
    pts: list[tuple[float, float, float]] = []
    for s in range(1, n_seg):
        t = s / n_seg
        ang = a0 + t * delta
        pts.append((cx + r_arc * math.cos(ang), cy + r_arc * math.sin(ang), z0 + t * (z1 - z0)))
    pts.append((x1, y1, z1))
    return pts


def check_fixture_assembly_collisions(
    assembly: FixtureAssemblySpec,
    frames: list[dict[str, Any]],
    *,
    tool_radius_mm: float = 6.0,
    holder_radius_mm: float = 22.0,
    flute_length_mm: float = 25.0,
    holder_length_mm: float = 55.0,
    safety_margin_mm: float = 0.5,
    kinematics: str = "auto",
) -> FixtureCollisionReport:
    """Compile assembly into Rust MachineCollisionTree + per-component BVH and audit all toolpath frames."""
    for pname, pval, min_v, strict in (
        ("tool_radius_mm", tool_radius_mm, 0.0, True),
        ("holder_radius_mm", holder_radius_mm, 0.0, True),
        ("flute_length_mm", flute_length_mm, 0.0, True),
        ("holder_length_mm", holder_length_mm, 0.0, True),
        ("safety_margin_mm", safety_margin_mm, 0.0, False),
    ):
        fv = float(pval)
        if not math.isfinite(fv) or (fv <= min_v if strict else fv < min_v):
            raise ValueError(f"Invalid fixture collision parameter '{pname}': {pval!r}")

    merged_v, merged_i, per_comp, bmin, bmax = compile_fixture_assembly_mesh(assembly)
    tri_count = len(merged_i) // 3
    enabled_count = len(per_comp)

    if enabled_count == 0 or not frames:
        return FixtureCollisionReport(
            setup_id=assembly.setup_id,
            engine="rust_machine_tree_bvh" if HAS_RUST_MACHINE_TREE else "analytic_fallback",
            component_count=enabled_count,
            compiled_triangle_count=tri_count,
            machine_tree_nodes=0,
            checked_frames=len(frames),
            collision_free=True,
            collision_count=0,
            machine_tree_hits=0,
            hits=[],
            compiled_aabb_min=bmin,
            compiled_aabb_max=bmax,
        )

    # Normalize per-frame tool assemblies (each operation can use its own tool radius / holder)
    norm_frames: list[dict[str, Any]] = []
    for idx, f in enumerate(frames):
        x = float(f.get("x", 0.0))
        y = float(f.get("y", 0.0))
        z = float(f.get("z", 0.0))
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError("Non-finite frame coordinates in fixture collision check.")
        from opencam.simulation.kinematics import forward_tool_axis

        fa = float(f.get("a", 0.0) or 0.0)
        fb = float(f.get("b", 0.0) or 0.0)
        fc = float(f.get("c", 0.0) or 0.0)
        has_explicit_axis = any(k in f and f[k] is not None for k in ("ax", "ay", "az", "i", "j", "k"))
        eff_kin = (
            kinematics
            if (kinematics and kinematics != "auto")
            else ("BC_TABLE" if (abs(fb) > 1e-4 and abs(fa) <= 1e-4) else "AC_TABLE")
        )
        if has_explicit_axis:
            raw_ax = float(f.get("ax", f.get("i", 0.0)) or 0.0)
            raw_ay = float(f.get("ay", f.get("j", 0.0)) or 0.0)
            raw_az = float(f.get("az", f.get("k", 1.0)) if ("az" in f or "k" in f) else 1.0)
            ax_len = math.sqrt(raw_ax * raw_ax + raw_ay * raw_ay + raw_az * raw_az)
            if not math.isfinite(ax_len) or ax_len < 1e-9:
                ux, uy, uz = 0.0, 0.0, 1.0
            else:
                ux, uy, uz = raw_ax / ax_len, raw_ay / ax_len, raw_az / ax_len
        elif abs(fa) > 1e-4 or abs(fb) > 1e-4 or abs(fc) > 1e-4:
            fk_ax = forward_tool_axis(fa, fb, fc, kinematics=eff_kin)
            fk_len = math.sqrt(fk_ax[0] ** 2 + fk_ax[1] ** 2 + fk_ax[2] ** 2) or 1.0
            ux, uy, uz = fk_ax[0] / fk_len, fk_ax[1] / fk_len, fk_ax[2] / fk_len
        else:
            ux, uy, uz = 0.0, 0.0, 1.0

        f_tr = float(f.get("tool_radius_mm", tool_radius_mm) or tool_radius_mm)
        f_hr = float(f.get("holder_radius_mm", holder_radius_mm) or holder_radius_mm)
        f_fl = float(f.get("flute_length_mm", flute_length_mm) or flute_length_mm)
        f_hl = float(f.get("holder_length_mm", holder_length_mm) or holder_length_mm)
        motion_raw = str(f.get("motion", "") or "").strip().lower()
        base_entry = {
            "x": x,
            "y": y,
            "z": z,
            "a": fa,
            "b": fb,
            "c": fc,
            "ux": ux,
            "uy": uy,
            "uz": uz,
            "explicit_axis": has_explicit_axis,
            "kinematics": eff_kin,
            "op_id": str(f.get("op_id", "")),
            "frame_index": int(f.get("frame_index", idx)),
            "tool_r": max(0.25, f_tr),
            "holder_r": max(0.5, f_hr),
            "flute_l": max(1.0, f_fl),
            "holder_l": max(1.0, f_hl),
        }
        if norm_frames and motion_raw in {"arc_cw", "arc_ccw", "g02", "g03"}:
            prev_nf = norm_frames[-1]
            arc_i = float(f["i"]) if f.get("i") is not None else None
            arc_j = float(f["j"]) if f.get("j") is not None else None
            arc_r = float(f["r"]) if f.get("r") is not None else None
            if arc_i is not None or arc_j is not None or arc_r is not None:
                arc_pts = expand_arc_segment_points(
                    (prev_nf["x"], prev_nf["y"], prev_nf["z"]),
                    (x, y, z),
                    is_cw=motion_raw in {"arc_cw", "g02"},
                    i_off=arc_i,
                    j_off=arc_j,
                    radius=arc_r,
                    step_mm=max(0.25, min(2.0, 0.5 * max(0.25, f_tr))),
                )
                n_ap = len(arc_pts)
                for k_ap, (ax_p, ay_p, az_p) in enumerate(arc_pts[:-1], start=1):
                    t_ap = k_ap / n_ap
                    mid_e = dict(base_entry)
                    mid_e["x"] = ax_p
                    mid_e["y"] = ay_p
                    mid_e["z"] = az_p
                    mid_e["a"] = prev_nf["a"] + t_ap * (fa - prev_nf["a"])
                    mid_e["b"] = prev_nf["b"] + t_ap * (fb - prev_nf["b"])
                    mid_e["c"] = prev_nf["c"] + t_ap * (fc - prev_nf["c"])
                    norm_frames.append(mid_e)
        norm_frames.append(base_entry)

    # Group contiguous segments by identical tool assembly for accurate per-operation MachineCollisionTree checks
    tree_hits = 0
    node_cnt = 0
    tree_used = False
    if HAS_RUST_MACHINE_TREE:
        groups: list[tuple[tuple[float, float, float, float], list[dict[str, Any]]]] = []
        for nf in norm_frames:
            sig = (
                round(nf["tool_r"], 3),
                round(nf["holder_r"], 3),
                round(nf["flute_l"], 3),
                round(nf["holder_l"], 3),
            )
            if groups and groups[-1][0] == sig:
                groups[-1][1].append(nf)
            else:
                groups.append((sig, [nf]))
        for (g_tr, g_hr, g_fl, g_hl), g_frames in groups:
            tree, _, g_nodes, _, _ = build_fixture_machine_collision_tree(
                assembly,
                tool_radius_mm=g_tr,
                holder_radius_mm=g_hr,
                flute_length_mm=g_fl,
                holder_length_mm=g_hl,
                safety_margin_mm=safety_margin_mm,
            )
            if tree is not None:
                tree_used = True
                node_cnt = max(node_cnt, g_nodes)
                poses_payload = [
                    {
                        "x": nf["x"],
                        "y": nf["y"],
                        "z": nf["z"],
                        "w": 0.0,
                        "a_deg": nf["a"],
                        "b_deg": nf["b"],
                        "c_deg": nf["c"],
                        "active_station": 0,
                        "op_id": nf["op_id"],
                        "frame_index": nf["frame_index"],
                    }
                    for nf in g_frames
                ]
                rep_raw = json.loads(tree.check_trajectory_json(json.dumps(poses_payload), safety_margin_mm))
                tree_hits += int(rep_raw.get("collision_count", len(rep_raw.get("collisions", []))))

    # Build continuously sub-sampled swept poses (<= 0.5*R linear, <= 3 deg rotary) between ALL consecutive frames,
    # including cross-operation transitions (different op_id) so inter-op rapid moves across clamps are never skipped.
    swept_samples: list[dict[str, Any]] = []
    for idx, cur in enumerate(norm_frames):
        if idx > 0:
            prev = norm_frames[idx - 1]
            dx = cur["x"] - prev["x"]
            dy = cur["y"] - prev["y"]
            dz = cur["z"] - prev["z"]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            dot_u = max(-1.0, min(1.0, prev["ux"] * cur["ux"] + prev["uy"] * cur["uy"] + prev["uz"] * cur["uz"]))
            ang_deg = math.degrees(math.acos(dot_u))
            rot_deg = max(abs(cur["a"] - prev["a"]), abs(cur["b"] - prev["b"]), abs(cur["c"] - prev["c"]), ang_deg)
            step_mm = max(0.25, min(2.0, 0.5 * min(prev["tool_r"], cur["tool_r"])))
            n_sub = max(1, int(math.ceil(dist / step_mm)), int(math.ceil(rot_deg / 3.0)))
            n_sub = min(n_sub, 1024)
            for s in range(1, n_sub):
                t = s / n_sub
                mx = prev["x"] + t * dx
                my = prev["y"] + t * dy
                mz = prev["z"] + t * dz
                has_rot_step = (
                    abs(cur["a"] - prev["a"]) > 1e-4
                    or abs(cur["b"] - prev["b"]) > 1e-4
                    or abs(cur["c"] - prev["c"]) > 1e-4
                )
                if has_rot_step and (not prev["explicit_axis"] or not cur["explicit_axis"]):
                    from opencam.simulation.kinematics import forward_tool_axis

                    fk_m = forward_tool_axis(
                        prev["a"] + t * (cur["a"] - prev["a"]),
                        prev["b"] + t * (cur["b"] - prev["b"]),
                        prev["c"] + t * (cur["c"] - prev["c"]),
                        kinematics=cur["kinematics"],
                    )
                    ml = math.sqrt(fk_m[0] ** 2 + fk_m[1] ** 2 + fk_m[2] ** 2) or 1.0
                    mux, muy, muz = fk_m[0] / ml, fk_m[1] / ml, fk_m[2] / ml
                else:
                    mux = (1.0 - t) * prev["ux"] + t * cur["ux"]
                    muy = (1.0 - t) * prev["uy"] + t * cur["uy"]
                    muz = (1.0 - t) * prev["uz"] + t * cur["uz"]
                    ml = math.sqrt(mux * mux + muy * muy + muz * muz)
                    if ml > 1e-9:
                        mux, muy, muz = mux / ml, muy / ml, muz / ml
                    else:
                        mux, muy, muz = 0.0, 0.0, 1.0
                swept_samples.append(
                    {
                        "x": mx,
                        "y": my,
                        "z": mz,
                        "ux": mux,
                        "uy": muy,
                        "uz": muz,
                        "op_id": cur["op_id"],
                        "frame_index": cur["frame_index"],
                        "tool_r": max(prev["tool_r"], cur["tool_r"]),
                        "holder_r": max(prev["holder_r"], cur["holder_r"]),
                        "flute_l": cur["flute_l"],
                        "holder_l": cur["holder_l"],
                    }
                )
        swept_samples.append(cur)

    # Per-component exact capsule attribution (flute + holder, 3X & 5X axis-aware, per-operation tool) via Rust TriangleBvh
    hits: list[FixtureCollisionHit] = []
    capsules: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = []
    for sp in swept_samples:
        x, y, z = sp["x"], sp["y"], sp["z"]
        ux, uy, uz = sp["ux"], sp["uy"], sp["uz"]
        fl = sp["flute_l"]
        hl = sp["holder_l"]
        tr = sp["tool_r"]
        hr = sp["holder_r"]
        capsules.append(
            (
                (x, y, z),
                (x + ux * fl, y + uy * fl, z + uz * fl),
                tr + safety_margin_mm,
            )
        )
        h_end = fl + hl
        capsules.append(
            (
                (x + ux * fl, y + uy * fl, z + uz * fl),
                (x + ux * h_end, y + uy * h_end, z + uz * h_end),
                hr + safety_margin_mm,
            )
        )

    engine = "rust_machine_tree_bvh" if (tree_used and HAS_RUST_BVH) else "analytic_fallback"
    if HAS_RUST_BVH and _rust_sim is not None:
        for comp, cv, ci in per_comp:
            bvh = _rust_sim.TriangleBvh(cv, ci)
            res = bvh.check_capsules_batch(capsules)
            seen_comp_frames: set[tuple[str, int]] = set()
            for idx, sp in enumerate(swept_samples):
                h_flute, p_flute, cp_flute = res[2 * idx]
                h_hold, p_hold, cp_hold = res[2 * idx + 1]
                if h_flute or h_hold:
                    fk = (sp["op_id"], sp["frame_index"])
                    if fk in seen_comp_frames:
                        continue
                    seen_comp_frames.add(fk)
                    pen = float(max(p_flute if h_flute else 0.0, p_hold if h_hold else 0.0))
                    cp = cp_hold if (h_hold and p_hold >= p_flute) else cp_flute
                    part_lbl = "оправки" if (h_hold and not h_flute) else "инструмента"
                    hits.append(
                        FixtureCollisionHit(
                            frame_index=sp["frame_index"],
                            op_id=sp["op_id"],
                            component_id=comp.id,
                            component_name=comp.name,
                            penetration_mm=round(pen, 3),
                            contact_point_mm=(round(float(cp[0]), 2), round(float(cp[1]), 2), round(float(cp[2]), 2)),
                            message=(
                                f"Столкновение {part_lbl} с узлом оснастки «{comp.name}» "
                                f"(проникновение {pen:.2f} мм @ X{cp[0]:.1f} Y{cp[1]:.1f} Z{cp[2]:.1f})"
                            ),
                        )
                    )
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break
    else:
        # Analytic AABB fallback over swept samples
        for comp, _, _ in per_comp:
            cbmin, cbmax = component_world_aabb(comp)
            seen_comp_frames_fb: set[tuple[str, int]] = set()
            for sp in swept_samples:
                x, y, z = sp["x"], sp["y"], sp["z"]
                r_chk = sp["holder_r"] + safety_margin_mm
                if (
                    cbmin[0] - r_chk <= x <= cbmax[0] + r_chk
                    and cbmin[1] - r_chk <= y <= cbmax[1] + r_chk
                    and cbmin[2] <= z + sp["flute_l"] + sp["holder_l"]
                    and z <= cbmax[2]
                ):
                    fk = (sp["op_id"], sp["frame_index"])
                    if fk in seen_comp_frames_fb:
                        continue
                    seen_comp_frames_fb.add(fk)
                    hits.append(
                        FixtureCollisionHit(
                            frame_index=sp["frame_index"],
                            op_id=sp["op_id"],
                            component_id=comp.id,
                            component_name=comp.name,
                            penetration_mm=round(r_chk * 0.25, 3),
                            contact_point_mm=(round(x, 2), round(y, 2), round(z, 2)),
                            message=f"Столкновение с узлом оснастки «{comp.name}»",
                        )
                    )
                    if len(hits) >= 40:
                        break

    total_cols = max(len(hits), tree_hits)
    return FixtureCollisionReport(
        setup_id=assembly.setup_id,
        engine=engine,
        component_count=enabled_count,
        compiled_triangle_count=tri_count,
        machine_tree_nodes=node_cnt,
        checked_frames=len(frames),
        collision_free=(total_cols == 0),
        collision_count=total_cols,
        machine_tree_hits=tree_hits,
        hits=hits[:40],
        compiled_aabb_min=bmin,
        compiled_aabb_max=bmax,
    )


__all__ = [
    "FixtureAssemblySpec",
    "FixtureCollisionHit",
    "FixtureCollisionReport",
    "FixtureComponentKind",
    "FixtureComponentSpec",
    "FixtureSnapMode",
    "HAS_RUST_BVH",
    "HAS_RUST_MACHINE_TREE",
    "build_fixture_machine_collision_tree",
    "build_preset_fixture_mesh",
    "check_fixture_assembly_collisions",
    "compile_fixture_assembly_mesh",
    "component_world_aabb",
    "ensure_component_mesh",
    "list_fixture_presets",
    "load_fixture_step_mesh",
    "snap_fixture_component",
    "transform_component_mesh",
]
