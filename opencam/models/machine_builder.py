"""Open Machine Builder: YAML/JSON kinematic definition + custom STEP/STL node loader + BVH collision check."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from opencam.models.machines import AxisLimits, ChuckSpec, MachineKind, MachineProfile

try:
    import yaml as _pyyaml

    HAS_YAML = True
except Exception:  # pragma: no cover
    _pyyaml = None
    HAS_YAML = False

try:
    import opencam_sim as _rust_sim

    HAS_RUST_BVH = hasattr(_rust_sim, "TriangleBvh")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_BVH = False

MachineNodeRole = Literal[
    "bed",
    "enclosure",
    "table",
    "cradle_a",
    "cradle_b",
    "rotary_c",
    "spindle",
    "spindle_head",
    "chuck",
    "vise",
    "turret",
    "turret_neighbor_tool",
    "subspindle",
    "trunnion",
    "tailstock",
    "steady_rest",
    "fixture",
    "workpiece",
    "active_tool",
    "custom",
]

KinematicJointType = Literal[
    "fixed",
    "linear_x",
    "linear_y",
    "linear_z",
    "linear_w",
    "rotary_a",
    "rotary_b",
    "rotary_c",
    "turret_index",
]


class MachineNodeSpec(BaseModel):
    """One rigid component of a CNC machine or fixture in the kinematic tree."""

    name: str = Field(min_length=1, max_length=80)
    role: MachineNodeRole = "custom"
    parent: Optional[str] = None
    joint: KinematicJointType = "fixed"
    mesh_file: Optional[str] = Field(
        default=None,
        description="Relative or absolute path to .step / .stp / .stl / .obj CAD mesh for this node",
    )
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    collidable: bool = True
    color_hex: str = "#8a94a0"
    fallback_box: Optional[tuple[tuple[float, float, float], tuple[float, float, float]]] = Field(
        default=None,
        description="Optional AABB (bmin, bmax) in node-local mm used when mesh_file is omitted",
    )


class MachineBuilderDefinition(BaseModel):
    """Complete open machine description loaded from YAML/JSON without editing Python."""

    schema_version: str = "1.0"
    key: str = Field(min_length=2, max_length=64, pattern=r"^[a-z][a-z0-9_-]{1,63}$")
    name: str = Field(min_length=2, max_length=140)
    manufacturer: str = "Custom"
    kind: MachineKind = MachineKind.MILL_3AXIS
    default_postprocessor: str = "fanuc"
    spindle_max_rpm: int = Field(default=8000, ge=100, le=100000)
    spindle_power_kw: float = Field(default=15.0, gt=0.0)
    live_tool_max_rpm: int = Field(default=4500, ge=0, le=100000)
    diameter_programming: bool = False
    supports_c_axis: bool = False
    supports_polar_interpolation: bool = False
    supports_y_axis: bool = True
    supports_5axis_rtcp: bool = False
    five_axis_kinematics: str = "AC_TABLE"
    has_sub_spindle: bool = False
    channels: int = Field(default=1, ge=1, le=2)
    turret_positions: int = Field(default=12, ge=1, le=120)
    rapid_rate_mm_min: float = Field(default=24000.0, gt=0.0)
    tool_change_pos: tuple[float, float, float] = (0.0, 0.0, 200.0)
    axis_limits: AxisLimits = Field(default_factory=AxisLimits)
    motion_dynamics: Optional[dict[str, Any]] = None
    chuck: Optional[ChuckSpec] = None
    nodes: list[MachineNodeSpec] = Field(default_factory=list)
    collision_pairs: list[tuple[str, str]] = Field(default_factory=list)

    @field_validator("axis_limits")
    @classmethod
    def _validate_axis_limits(cls, lim: AxisLimits) -> AxisLimits:
        for ax in ("x", "y", "z", "a", "b", "w"):
            lo = getattr(lim, f"{ax}_min")
            hi = getattr(lim, f"{ax}_max")
            if lo > hi:
                raise ValueError(f"Axis limit {ax}_min ({lo}) must be <= {ax}_max ({hi})")
        return lim

    @model_validator(mode="after")
    def _validate_kinematic_tree(self) -> "MachineBuilderDefinition":
        by_name: dict[str, MachineNodeSpec] = {}
        for node in self.nodes:
            if node.name in by_name:
                raise ValueError(f"Duplicate machine node name '{node.name}'")
            by_name[node.name] = node

        for node in self.nodes:
            if node.parent is not None and node.parent not in by_name:
                raise ValueError(f"Node '{node.name}' references missing parent '{node.parent}'")

        # Detect cycles in parent chain
        for node in self.nodes:
            seen: set[str] = set()
            cur: Optional[str] = node.name
            while cur is not None:
                if cur in seen:
                    raise ValueError(f"Kinematic cycle detected involving node '{cur}'")
                seen.add(cur)
                cur = by_name[cur].parent

        # Validate collision_pairs reference known nodes
        for a, b in self.collision_pairs:
            if a not in by_name:
                raise ValueError(f"Collision pair references unknown node '{a}'")
            if b not in by_name:
                raise ValueError(f"Collision pair references unknown node '{b}'")
        return self

    def to_collision_tree_spec(self, base_dir: Optional[str | Path] = None) -> dict[str, Any]:
        """Convert this builder definition directly into a Rust/WASM `MachineCollisionTree` JSON spec."""
        role_map = {
            "spindle": "spindle_head",
            "chuck": "fixture",
            "vise": "fixture",
            "trunnion": "cradle_a",
            "subspindle": "sub_spindle",
        }
        tree_nodes: list[dict[str, Any]] = []
        for n in self.nodes:
            boxes: list[dict[str, list[float]]] = []
            mesh_verts: list[float] = []
            mesh_idxs: list[int] = []
            if n.mesh_file:
                try:
                    mv, mi = load_node_mesh_world(n, base_dir=base_dir, pose={}, node_map={n.name: n})
                    mesh_verts, mesh_idxs = mv, mi
                except Exception:
                    pass
            if n.fallback_box is not None:
                bmin, bmax = n.fallback_box
                boxes.append({"min": [float(bmin[0]), float(bmin[1]), float(bmin[2])], "max": [float(bmax[0]), float(bmax[1]), float(bmax[2])]})
            tree_nodes.append(
                {
                    "id": n.name,
                    "parent_id": n.parent,
                    "role": role_map.get(n.role, n.role),
                    "joint": n.joint,
                    "origin_mm": [float(n.origin_mm[0]), float(n.origin_mm[1]), float(n.origin_mm[2])],
                    "rotation_deg": [float(n.rotation_deg[0]), float(n.rotation_deg[1]), float(n.rotation_deg[2])],
                    "joint_scale": 1.0,
                    "turret_stations": int(self.turret_positions),
                    "boxes": boxes,
                    "mesh_vertices": mesh_verts,
                    "mesh_indices": mesh_idxs,
                    "collidable": bool(n.collidable),
                    "color_hex": n.color_hex,
                }
            )
        pairs = [{"node_a": a, "node_b": b, "code": "", "min_clearance_mm": 0.0} for a, b in self.collision_pairs]
        return {
            "machine_key": self.key,
            "nodes": tree_nodes,
            "collision_pairs": pairs,
        }

    def to_machine_profile(self) -> MachineProfile:
        """Convert builder definition into a runtime MachineProfile."""
        return MachineProfile(
            key=self.key,
            name=self.name,
            manufacturer=self.manufacturer,
            kind=self.kind,
            default_postprocessor=self.default_postprocessor,
            spindle_max_rpm=self.spindle_max_rpm,
            spindle_power_kw=self.spindle_power_kw,
            live_tool_max_rpm=self.live_tool_max_rpm,
            diameter_programming=self.diameter_programming,
            supports_c_axis=self.supports_c_axis,
            supports_polar_interpolation=self.supports_polar_interpolation,
            supports_y_axis=self.supports_y_axis,
            supports_5axis_rtcp=self.supports_5axis_rtcp,
            five_axis_kinematics=self.five_axis_kinematics,
            has_sub_spindle=self.has_sub_spindle,
            channels=self.channels,
            turret_positions=self.turret_positions,
            rapid_rate_mm_min=self.rapid_rate_mm_min,
            tool_change_pos=self.tool_change_pos,
            motion_dynamics=self.motion_dynamics,
            axis_limits=self.axis_limits.model_copy(deep=True),
            chuck=self.chuck.model_copy(deep=True) if self.chuck is not None else None,
        )


def parse_machine_definition_text(text: str, fmt: str = "auto") -> MachineBuilderDefinition:
    """Parse a MachineBuilderDefinition from YAML or JSON text."""
    s = text.strip()
    if not s:
        raise ValueError("Empty machine builder definition")
    use_json = fmt == "json" or (fmt == "auto" and s.startswith("{"))
    if use_json:
        raw = json.loads(s)
    elif HAS_YAML:
        raw = _pyyaml.safe_load(s)
    else:
        raw = json.loads(s)
    if not isinstance(raw, dict):
        raise ValueError("Machine definition root must be a mapping/object")
    return MachineBuilderDefinition.model_validate(raw)


def load_machine_definition_file(path: str | Path) -> MachineBuilderDefinition:
    """Load and validate a MachineBuilderDefinition from a YAML or JSON file."""
    p = Path(path)
    fmt = "json" if p.suffix.lower() == ".json" else "yaml"
    return parse_machine_definition_text(p.read_text(encoding="utf-8"), fmt=fmt)


def dump_machine_definition_yaml(defn: MachineBuilderDefinition) -> str:
    """Serialize a MachineBuilderDefinition to clean human-editable YAML (or JSON fallback)."""
    data = defn.model_dump(mode="json", exclude_none=True)
    if HAS_YAML:
        return _pyyaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _euler_xyz_mat4(rx_deg: float, ry_deg: float, rz_deg: float, tx: float, ty: float, tz: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_z @ rot_y @ rot_x
    mat[:3, 3] = [tx, ty, tz]
    return mat


def _joint_mat4(joint: KinematicJointType, pose: dict[str, float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    if joint == "linear_x":
        mat[0, 3] = float(pose.get("X", pose.get("x", 0.0)))
    elif joint == "linear_y":
        mat[1, 3] = float(pose.get("Y", pose.get("y", 0.0)))
    elif joint == "linear_z":
        mat[2, 3] = float(pose.get("Z", pose.get("z", 0.0)))
    elif joint == "linear_w":
        mat[2, 3] = float(pose.get("W", pose.get("w", 0.0)))
    elif joint == "rotary_a":
        mat = _euler_xyz_mat4(float(pose.get("A", pose.get("a", 0.0))), 0.0, 0.0, 0.0, 0.0, 0.0)
    elif joint == "rotary_b":
        mat = _euler_xyz_mat4(0.0, float(pose.get("B", pose.get("b", 0.0))), 0.0, 0.0, 0.0, 0.0)
    elif joint == "rotary_c":
        mat = _euler_xyz_mat4(0.0, 0.0, float(pose.get("C", pose.get("c", 0.0))), 0.0, 0.0, 0.0)
    return mat


def compute_node_world_transform(
    node: MachineNodeSpec,
    node_map: dict[str, MachineNodeSpec],
    pose: Optional[dict[str, float]] = None,
) -> np.ndarray:
    """Compute cumulative 4x4 world transform for `node` along its kinematic parent chain."""
    p = pose or {}
    chain: list[MachineNodeSpec] = []
    cur: Optional[MachineNodeSpec] = node
    while cur is not None:
        chain.append(cur)
        cur = node_map[cur.parent] if cur.parent is not None else None
    chain.reverse()

    world = np.eye(4, dtype=np.float64)
    for item in chain:
        tx, ty, tz = item.origin_mm
        rx, ry, rz = item.rotation_deg
        t_static = _euler_xyz_mat4(rx, ry, rz, tx, ty, tz)
        t_joint = _joint_mat4(item.joint, p)
        world = world @ t_static @ t_joint
    return world


def _box_to_mesh(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = min(bmin[0], bmax[0]), min(bmin[1], bmax[1]), min(bmin[2], bmax[2])
    x1, y1, z1 = max(bmin[0], bmax[0]), max(bmin[1], bmax[1]), max(bmin[2], bmax[2])
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def load_node_mesh_world(
    node: MachineNodeSpec,
    base_dir: Optional[str | Path] = None,
    pose: Optional[dict[str, float]] = None,
    node_map: Optional[dict[str, MachineNodeSpec]] = None,
) -> tuple[list[float], list[int]]:
    """Load a machine node mesh (.step/.stp/.stl/.obj or fallback_box) transformed into world coords."""
    verts_arr: Optional[np.ndarray] = None
    faces_arr: Optional[np.ndarray] = None

    if node.mesh_file:
        fp = Path(node.mesh_file)
        if not fp.is_absolute() and base_dir is not None:
            fp = Path(base_dir) / fp
        if not fp.exists():
            raise FileNotFoundError(f"Machine node '{node.name}' mesh file not found: {fp}")
        suf = fp.suffix.lower()
        if suf in {".step", ".stp"}:
            from opencam.geometry.loader import load_part

            loaded = load_part(fp)
            if loaded.mesh is None or len(loaded.mesh.vertices) == 0:
                raise ValueError(f"STEP mesh for node '{node.name}' is empty: {fp}")
            verts_arr = np.asarray(loaded.mesh.vertices, dtype=np.float64)
            faces_arr = np.asarray(loaded.mesh.faces, dtype=np.int32)
        else:
            import trimesh

            tm = trimesh.load(str(fp), force="mesh")
            verts_arr = np.asarray(tm.vertices, dtype=np.float64)
            faces_arr = np.asarray(tm.faces, dtype=np.int32)
    elif node.fallback_box is not None:
        verts_arr, faces_arr = _box_to_mesh(node.fallback_box[0], node.fallback_box[1])
    else:
        return [], []

    n_map = node_map if node_map is not None else {node.name: node}
    tf = compute_node_world_transform(node, n_map, pose=pose)
    hom = np.hstack([verts_arr, np.ones((len(verts_arr), 1), dtype=np.float64)])
    transformed = (tf @ hom.T).T[:, :3]
    return transformed.astype(np.float32).ravel().tolist(), faces_arr.ravel().tolist()


def build_machine_collision_mesh(
    defn: MachineBuilderDefinition,
    base_dir: Optional[str | Path] = None,
    *,
    roles: Optional[set[str]] = None,
    exclude_roles: Optional[set[str]] = None,
    pose: Optional[dict[str, float]] = None,
) -> tuple[list[float], list[int], list[str]]:
    """Combine collidable machine/fixture nodes into a single world-space triangle mesh."""
    node_map = {n.name: n for n in defn.nodes}
    all_verts: list[float] = []
    all_idxs: list[int] = []
    included_names: list[str] = []
    v_offset = 0

    for node in defn.nodes:
        if not node.collidable:
            continue
        if roles is not None and node.role not in roles:
            continue
        if exclude_roles is not None and node.role in exclude_roles:
            continue
        verts, idxs = load_node_mesh_world(node, base_dir=base_dir, pose=pose, node_map=node_map)
        if not idxs:
            continue
        all_verts.extend(verts)
        all_idxs.extend(i + v_offset for i in idxs)
        v_offset += len(verts) // 3
        included_names.append(node.name)

    return all_verts, all_idxs, included_names


def check_capsules_against_machine_nodes(
    defn: MachineBuilderDefinition,
    capsules: list[tuple[tuple[float, float, float], tuple[float, float, float], float]],
    base_dir: Optional[str | Path] = None,
    *,
    roles: Optional[set[str]] = None,
    exclude_roles: Optional[set[str]] = None,
    pose: Optional[dict[str, float]] = None,
    clearance_mm: float = 0.0,
) -> dict[str, Any]:
    """Check 3D tool/holder capsules against loaded STEP/STL/box machine nodes via Rust TriangleBvh."""
    verts, idxs, included = build_machine_collision_mesh(
        defn,
        base_dir=base_dir,
        roles=roles,
        exclude_roles=exclude_roles,
        pose=pose,
    )
    if not idxs or not capsules:
        return {
            "collision_free": True,
            "checked_nodes": included,
            "triangle_count": len(idxs) // 3,
            "capsule_count": len(capsules),
            "hit_indices": [],
            "min_clearance_mm": None,
            "engine": "none",
        }

    if HAS_RUST_BVH:
        bvh = _rust_sim.TriangleBvh(verts, idxs)
        pad = float(clearance_mm)
        cap_tuples = [
            (
                (float(p0[0]), float(p0[1]), float(p0[2])),
                (float(p1[0]), float(p1[1]), float(p1[2])),
                float(r) + pad,
            )
            for p0, p1, r in capsules
        ]
        hit_indices = []
        max_pen = 0.0
        if hasattr(bvh, "check_capsules_batch"):
            for i, (hit, pen, _cp) in enumerate(bvh.check_capsules_batch(cap_tuples)):
                if bool(hit):
                    hit_indices.append(i)
                    max_pen = max(max_pen, float(pen))
        else:
            for i, (p0, p1, rad) in enumerate(cap_tuples):
                hit, pen, _cp = bvh.check_capsule(p0, p1, rad)
                if bool(hit):
                    hit_indices.append(i)
                    max_pen = max(max_pen, float(pen))
        return {
            "collision_free": len(hit_indices) == 0,
            "checked_nodes": included,
            "triangle_count": len(idxs) // 3,
            "capsule_count": len(capsules),
            "hit_indices": hit_indices,
            "max_penetration_mm": round(max_pen, 4),
            "engine": "rust_bvh",
        }

    # Pure-NumPy AABB fallback when compiled Rust extension is unavailable
    v_arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    tris = v_arr[np.asarray(idxs, dtype=np.int32).reshape(-1, 3)]
    tri_min = tris.min(axis=1)
    tri_max = tris.max(axis=1)
    hit_indices = []
    for i, (p0, p1, r) in enumerate(capsules):
        rad = float(r) + float(clearance_mm)
        cmin = np.minimum(np.asarray(p0), np.asarray(p1)) - rad
        cmax = np.maximum(np.asarray(p0), np.asarray(p1)) + rad
        if np.any(np.all((tri_max >= cmin) & (tri_min <= cmax), axis=1)):
            hit_indices.append(i)
    return {
        "collision_free": len(hit_indices) == 0,
        "checked_nodes": included,
        "triangle_count": len(idxs) // 3,
        "capsule_count": len(capsules),
        "hit_indices": hit_indices,
        "engine": "numpy_aabb_fallback",
    }


def machine_builder_templates() -> dict[str, str]:
    """Return starter YAML templates for custom 3-axis mill, NC-210 turn-mill, and 5-axis trunnion."""
    mill_3ax = MachineBuilderDefinition(
        key="custom_3axis_mill",
        name="Custom 3-Axis Vertical Mill",
        manufacturer="OpenCAM Builder",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="fanuc",
        spindle_max_rpm=10000,
        spindle_power_kw=15.0,
        live_tool_max_rpm=10000,
        diameter_programming=False,
        supports_y_axis=True,
        rapid_rate_mm_min=24000.0,
        axis_limits=AxisLimits(x_min=-400.0, x_max=400.0, y_min=-220.0, y_max=220.0, z_min=-250.0, z_max=250.0),
        nodes=[
            MachineNodeSpec(
                name="bed",
                role="bed",
                parent=None,
                joint="fixed",
                fallback_box=((-500.0, -350.0, -280.0), (500.0, 350.0, -120.0)),
            ),
            MachineNodeSpec(
                name="table",
                role="table",
                parent="bed",
                joint="linear_x",
                fallback_box=((-420.0, -220.0, -60.0), (420.0, 220.0, -20.0)),
            ),
            MachineNodeSpec(
                name="vise",
                role="vise",
                parent="table",
                joint="linear_y",
                fallback_box=((-90.0, -60.0, -20.0), (90.0, 60.0, 0.0)),
            ),
            MachineNodeSpec(
                name="spindle_head",
                role="spindle",
                parent="bed",
                joint="linear_z",
                origin_mm=(0.0, 0.0, 180.0),
                collidable=False,
                fallback_box=((-60.0, -60.0, 0.0), (60.0, 60.0, 140.0)),
            ),
        ],
        collision_pairs=[("spindle_head", "vise")],
    )
    turn_mill = MachineBuilderDefinition(
        key="custom_nc210_lathe",
        name="Custom NC-210 Turn-Mill Lathe",
        manufacturer="OpenCAM Builder",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="baltsystem",
        spindle_max_rpm=3200,
        spindle_power_kw=15.0,
        live_tool_max_rpm=4000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=False,
        rapid_rate_mm_min=18000.0,
        axis_limits=AxisLimits(x_min=-40.0, x_max=250.0, y_min=0.0, y_max=0.0, z_min=-500.0, z_max=200.0),
        chuck=ChuckSpec(outer_diameter=250.0, jaw_length=40.0, jaw_height=38.0, z_face=-60.0),
        nodes=[
            MachineNodeSpec(
                name="bed",
                role="bed",
                parent=None,
                joint="fixed",
                fallback_box=((-200.0, -220.0, -650.0), (200.0, 220.0, -140.0)),
            ),
            MachineNodeSpec(
                name="chuck",
                role="chuck",
                parent="bed",
                joint="rotary_c",
                fallback_box=((-125.0, -125.0, -120.0), (125.0, 125.0, -60.0)),
            ),
            MachineNodeSpec(
                name="turret",
                role="turret",
                parent="bed",
                joint="linear_z",
                origin_mm=(160.0, 0.0, 120.0),
                collidable=False,
                fallback_box=((-60.0, -90.0, -40.0), (60.0, 90.0, 40.0)),
            ),
        ],
        collision_pairs=[("turret", "chuck")],
    )
    vtm_2000 = MachineBuilderDefinition(
        key="custom_okuma_vtm_2000",
        name="Heavy Vertical Turn-Mill (Okuma VTM-2000 Class, OD <= 2200 mm)",
        manufacturer="Okuma",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="okuma",
        spindle_max_rpm=600,
        spindle_power_kw=45.0,
        live_tool_max_rpm=4500,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        turret_positions=36,
        rapid_rate_mm_min=20000.0,
        tool_change_pos=(1200.0, 0.0, 800.0),
        axis_limits=AxisLimits(
            x_min=-100.0, x_max=1250.0, y_min=-400.0, y_max=400.0, z_min=-1400.0, z_max=1400.0, c_continuous=True
        ),
        chuck=ChuckSpec(outer_diameter=2000.0, jaw_length=120.0, jaw_height=100.0, z_face=-600.0),
        nodes=[
            MachineNodeSpec(
                name="bed",
                role="bed",
                parent=None,
                joint="fixed",
                fallback_box=((-1400.0, -1400.0, -1600.0), (1400.0, 1400.0, -720.0)),
            ),
            MachineNodeSpec(
                name="chuck",
                role="chuck",
                parent="bed",
                joint="rotary_c",
                fallback_box=((-1000.0, -1000.0, -720.0), (1000.0, 1000.0, -600.0)),
            ),
            MachineNodeSpec(
                name="ram_head",
                role="spindle",
                parent="bed",
                joint="linear_z",
                origin_mm=(900.0, 0.0, 600.0),
                collidable=False,
                fallback_box=((-140.0, -140.0, 0.0), (140.0, 140.0, 420.0)),
            ),
        ],
        collision_pairs=[("ram_head", "chuck")],
    )
    return {
        "custom_3axis_mill": dump_machine_definition_yaml(mill_3ax),
        "custom_nc210_lathe": dump_machine_definition_yaml(turn_mill),
        "custom_okuma_vtm_2000": dump_machine_definition_yaml(vtm_2000),
    }


def _extract_step_solids_with_meshes(
    step_path: Path,
    *,
    linear_deflection: float = 1.2,
    max_solids: int = 32,
) -> list[dict[str, Any]]:
    """Extract individual B-Rep solids from a STEP assembly with world-space bounding boxes & triangle meshes."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise ValueError(f"Failed to read STEP machine assembly: {step_path.name}")
    reader.TransferRoots()
    shape = reader.OneShape()
    if shape.IsNull():
        raise ValueError(f"STEP machine assembly contains no geometry: {step_path.name}")

    _as_solid = getattr(TopoDS, "Solid_s", None) or TopoDS.Solid
    _as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face

    solids_shapes: list[Any] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More() and len(solids_shapes) < max_solids:
        solids_shapes.append(_as_solid(exp.Current()))
        exp.Next()
    if not solids_shapes:
        solids_shapes.append(shape)

    out: list[dict[str, Any]] = []
    for idx, solid in enumerate(solids_shapes):
        bbox = Bnd_Box()
        BRepBndLib.Add_s(solid, bbox)
        if bbox.IsVoid():
            continue
        cmin = bbox.CornerMin()
        cmax = bbox.CornerMax()
        x0, y0, z0 = float(cmin.X()), float(cmin.Y()), float(cmin.Z())
        x1, y1, z1 = float(cmax.X()), float(cmax.Y()), float(cmax.Z())
        BRepMesh_IncrementalMesh(solid, float(linear_deflection), False, 0.45, True)

        verts: list[float] = []
        idxs: list[int] = []
        v_offset = 0
        f_exp = TopExp_Explorer(solid, TopAbs_FACE)
        while f_exp.More():
            face = _as_face(f_exp.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None and tri.NbNodes() > 0 and tri.NbTriangles() > 0:
                trsf = loc.Transformation()
                rev = face.Orientation() == TopAbs_REVERSED
                for i_n in range(1, tri.NbNodes() + 1):
                    pt = tri.Node(i_n)
                    if not loc.IsIdentity():
                        pt = pt.Transformed(trsf)
                    verts.extend([round(float(pt.X()), 3), round(float(pt.Y()), 3), round(float(pt.Z()), 3)])
                for i_t in range(1, tri.NbTriangles() + 1):
                    t = tri.Triangle(i_t)
                    n1, n2, n3 = t.Get()
                    if rev:
                        idxs.extend([v_offset + n1 - 1, v_offset + n3 - 1, v_offset + n2 - 1])
                    else:
                        idxs.extend([v_offset + n1 - 1, v_offset + n2 - 1, v_offset + n3 - 1])
                v_offset += tri.NbNodes()
            f_exp.Next()

        if not verts or not idxs:
            continue
        dx, dy, dz = max(0.1, x1 - x0), max(0.1, y1 - y0), max(0.1, z1 - z0)
        out.append(
            {
                "index": idx,
                "bmin": [round(float(x0), 2), round(float(y0), 2), round(float(z0), 2)],
                "bmax": [round(float(x1), 2), round(float(y1), 2), round(float(z1), 2)],
                "center": [round(0.5 * (x0 + x1), 2), round(0.5 * (y0 + y1), 2), round(0.5 * (z0 + z1), 2)],
                "volume_est": dx * dy * dz,
                "vertices": verts,
                "indices": idxs,
            }
        )
    if not out:
        raise ValueError(f"No triangulable solids found in STEP machine assembly: {step_path.name}")
    return out


def import_step_machine_assembly(
    step_path: str | Path,
    *,
    machine_key: str,
    machine_name: Optional[str] = None,
    manufacturer: str = "Custom STEP",
    kind: MachineKind = MachineKind.MILL_3AXIS,
    default_postprocessor: str = "fanuc",
    role_overrides: Optional[dict[str, str]] = None,
    max_solids: int = 32,
) -> dict[str, Any]:
    """Import a user STEP machine assembly into a full MachineBuilderDefinition + 3D collision tree.

    Each solid body in the STEP assembly is extracted, triangulated, assigned a kinematic role
    (`bed`, `table`/`chuck`, `spindle_head`/`turret`, `enclosure`, `fixture`) either from
    `role_overrides` or geometric elevation/volume heuristics, and returned with both editable
    YAML definition and ready-to-render 3D WebGL / Rust `MachineCollisionTree` meshes.
    """
    import re

    p = Path(step_path)
    if not p.is_file():
        raise FileNotFoundError(f"STEP machine assembly file not found: {p}")

    safe_key = re.sub(r"[^a-z0-9_-]+", "_", machine_key.strip().lower()).strip("_")
    if len(safe_key) < 2 or not safe_key[0].isalpha():
        safe_key = f"step_{safe_key or 'machine'}"
    safe_key = safe_key[:64]

    solids = _extract_step_solids_with_meshes(p, max_solids=max_solids)
    z_all_min = min(s["bmin"][2] for s in solids)
    z_all_max = max(s["bmax"][2] for s in solids)
    z_span = max(1.0, z_all_max - z_all_min)
    x_all_min = min(s["bmin"][0] for s in solids)
    x_all_max = max(s["bmax"][0] for s in solids)
    y_all_min = min(s["bmin"][1] for s in solids)
    y_all_max = max(s["bmax"][1] for s in solids)

    is_mill = kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
    overrides = {str(k): str(v) for k, v in (role_overrides or {}).items()}

    role_colors = {
        "bed": "#3b4654",
        "enclosure": "#64748b",
        "table": "#4b5563",
        "chuck": "#53606e",
        "spindle_head": "#2f3b49",
        "turret": "#354150",
        "cradle_a": "#526071",
        "fixture": "#7c8a98",
        "custom": "#6b7280",
    }

    # Sort solids by elevation so the lowest large solid becomes `bed`
    sorted_solids = sorted(solids, key=lambda s: (s["bmin"][2], -s["volume_est"]))
    nodes_spec: list[MachineNodeSpec] = []
    tree_nodes: list[dict[str, Any]] = []
    nodes_summary: list[dict[str, Any]] = []
    bed_name: Optional[str] = None
    assigned_roles: set[str] = set()

    for i, s in enumerate(sorted_solids):
        rel_z = (s["center"][2] - z_all_min) / z_span
        default_name = f"solid_{i}"
        role: str
        if str(i) in overrides:
            role = overrides[str(i)]
        elif default_name in overrides:
            role = overrides[default_name]
        elif i == 0:
            role = "bed"
        elif rel_z >= 0.62 and ("spindle_head" not in assigned_roles and "turret" not in assigned_roles):
            role = "spindle_head" if is_mill else "turret"
        elif rel_z <= 0.42 and ("table" not in assigned_roles and "chuck" not in assigned_roles):
            role = "table" if is_mill else "chuck"
        else:
            role = "fixture" if i < 4 else "custom"

        if role not in role_colors:
            role = "custom"
        assigned_roles.add(role)
        node_name = role if role not in {n.name for n in nodes_spec} else f"{role}_{i}"
        if bed_name is None:
            bed_name = node_name
            parent_name = None
            joint: KinematicJointType = "fixed"
        else:
            parent_name = bed_name
            if role == "spindle_head":
                joint = "linear_z"
            elif role == "turret":
                joint = "linear_x"
            elif role == "table":
                joint = "linear_x"
            elif role == "chuck":
                joint = "rotary_c"
            else:
                joint = "fixed"

        color_hex = role_colors.get(role, "#6b7280")
        bmin_t = (float(s["bmin"][0]), float(s["bmin"][1]), float(s["bmin"][2]))
        bmax_t = (float(s["bmax"][0]), float(s["bmax"][1]), float(s["bmax"][2]))

        nodes_spec.append(
            MachineNodeSpec(
                name=node_name,
                role=role,  # type: ignore[arg-type]
                parent=parent_name,
                joint=joint,
                mesh_file=str(p.name),
                collidable=True,
                color_hex=color_hex,
                fallback_box=(bmin_t, bmax_t),
            )
        )
        rust_role = {"chuck": "fixture", "vise": "fixture", "spindle": "spindle_head"}.get(role, role)
        tree_nodes.append(
            {
                "id": node_name,
                "parent_id": parent_name,
                "role": rust_role,
                "joint": joint,
                "origin_mm": [0.0, 0.0, 0.0],
                "rotation_deg": [0.0, 0.0, 0.0],
                "joint_scale": 1.0,
                "turret_stations": 12,
                "boxes": [{"min": list(bmin_t), "max": list(bmax_t)}],
                "mesh_vertices": s["vertices"],
                "mesh_indices": s["indices"],
                "collidable": True,
                "color_hex": color_hex,
            }
        )
        nodes_summary.append(
            {
                "name": node_name,
                "role": role,
                "joint": joint,
                "vertex_count": len(s["vertices"]) // 3,
                "triangle_count": len(s["indices"]) // 3,
                "bmin": list(bmin_t),
                "bmax": list(bmax_t),
            }
        )

    pairs: list[tuple[str, str]] = []
    head_nodes = [n.name for n in nodes_spec if n.role in {"spindle_head", "turret"}]
    base_nodes = [n.name for n in nodes_spec if n.role in {"table", "chuck", "fixture", "bed"}]
    for hn in head_nodes:
        for bn in base_nodes:
            if hn != bn and (hn, bn) not in pairs:
                pairs.append((hn, bn))

    x_span = max(300.0, round(x_all_max - x_all_min, 1))
    y_span = max(250.0, round(y_all_max - y_all_min, 1))
    z_trav = max(250.0, round(z_span, 1))
    lim = AxisLimits(
        x_min=-round(x_span * 0.5, 1) if is_mill else -30.0,
        x_max=round(x_span * 0.5, 1) if is_mill else round(x_span * 0.6, 1),
        y_min=-round(y_span * 0.5, 1),
        y_max=round(y_span * 0.5, 1),
        z_min=-round(z_trav * 0.5, 1),
        z_max=round(z_trav * 0.5, 1),
        a_min=-110.0 if kind == MachineKind.MILL_5AXIS else 0.0,
        a_max=110.0 if kind == MachineKind.MILL_5AXIS else 0.0,
        c_continuous=(kind != MachineKind.MILL_3AXIS),
    )

    defn = MachineBuilderDefinition(
        key=safe_key,
        name=machine_name or f"Custom STEP Machine ({p.stem})",
        manufacturer=manufacturer,
        kind=kind,
        default_postprocessor=default_postprocessor,
        supports_c_axis=(not is_mill or kind == MachineKind.MILL_5AXIS),
        supports_5axis_rtcp=(kind == MachineKind.MILL_5AXIS),
        five_axis_kinematics="AC_TABLE" if kind == MachineKind.MILL_5AXIS else "NONE",
        axis_limits=lim,
        nodes=nodes_spec,
        collision_pairs=pairs,
    )
    tree_spec = {
        "machine_key": defn.key,
        "nodes": tree_nodes,
        "collision_pairs": [{"node_a": a, "node_b": b, "code": "", "min_clearance_mm": 0.0} for a, b in pairs],
    }
    return {
        "definition": defn,
        "profile": defn.to_machine_profile(),
        "yaml": dump_machine_definition_yaml(defn),
        "kinematic_tree": tree_spec,
        "solid_count": len(nodes_summary),
        "nodes_summary": nodes_summary,
    }


__all__ = [
    "HAS_RUST_BVH",
    "KinematicJointType",
    "MachineBuilderDefinition",
    "MachineNodeRole",
    "MachineNodeSpec",
    "build_machine_collision_mesh",
    "check_capsules_against_machine_nodes",
    "compute_node_world_transform",
    "dump_machine_definition_yaml",
    "import_step_machine_assembly",
    "load_machine_definition_file",
    "load_node_mesh_world",
    "machine_builder_templates",
    "parse_machine_definition_text",
]
