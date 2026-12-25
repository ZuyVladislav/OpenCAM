"""3D CNC material removal simulation & collision detection powered by Rust `opencam_sim` (with NumPy fallback)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from opencam.models.cldata import MotionType, SetupToolpath
from opencam.models.machines import MachineKind, MachineProfile
from opencam.models.project import ProjectSpec, SetupSpec, StockKind

try:
    import opencam_sim as _rust_sim

    HAS_RUST_SIM = True
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_SIM = False


class SimulationCollision(BaseModel):
    severity: str
    code: str
    operation_id: str
    block_index: int
    x: float
    y: float
    z: float
    message: str


class SimulationFrame(BaseModel):
    """Single animation keyframe for 3D WebGL / WASM playback & DRO readout."""

    op_id: str
    op_name: str
    tool_number: int
    live_tool: bool = False
    is_polar: bool = False
    is_internal: bool = False
    is_ball: bool = False
    tool_radius: float = 5.0
    nose_radius: float = 0.4
    tip_angle_deg: float = 118.0
    motion: str
    x: float
    y: float
    z: float
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    feed: float = 0.0
    spindle_rpm: float = 0.0


class SimulationResult(BaseModel):
    """Full simulation output: stock volume removal, collision report, animation frames, and 3D stock mesh."""

    setup_id: str
    engine: str
    is_mill_3axis: bool = False
    initial_volume_mm3: float
    removed_volume_mm3: float
    final_volume_mm3: float
    removal_percent: float
    collision_free: bool
    collisions: list[SimulationCollision] = Field(default_factory=list)
    radial_profile: list[tuple[float, float, float]] = Field(
        default_factory=list,
        description="[(z, outer_radius, inner_radius)] for rotational stock",
    )
    frames: list[SimulationFrame] = Field(default_factory=list)
    mesh_vertices: list[float] = Field(default_factory=list)
    mesh_indices: list[int] = Field(default_factory=list)


class _FallbackLatheStock:
    """Pure Python/NumPy fallback when compiled Rust extension is unavailable."""

    def __init__(self, z_min: float, z_max: float, stock_r: float, inner_r: float, n_z: int = 240) -> None:
        self.z_min = z_min
        self.z_max = z_max
        self.n_z = n_z
        self.zs = np.linspace(z_min, z_max, n_z)
        self.dz = (z_max - z_min) / (n_z - 1)
        self.outer = np.full(n_z, stock_r, dtype=np.float64)
        self.inner = np.full(n_z, inner_r, dtype=np.float64)
        self.initial_vol = float(np.sum(math.pi * (self.outer**2 - self.inner**2) * self.dz))
        self.removed_vol = 0.0
        self.collisions: list[dict[str, Any]] = []

    def apply_turning_segment(
        self,
        r0: float,
        z0: float,
        r1: float,
        z1: float,
        nose_radius: float = 0.4,
        is_rapid: bool = False,
        is_internal: bool = False,
        chuck_z_limit: float = -55.0,
        op_id: str = "",
        block_index: int = 0,
    ) -> None:
        dist = math.hypot(r1 - r0, z1 - z0)
        steps = max(1, min(600, int(math.ceil(dist / 0.25))))
        rapid_flagged = False
        for s in range(steps + 1):
            t = s / steps
            r = max(0.0, r0 + t * (r1 - r0))
            z = z0 + t * (z1 - z0)
            if z < chuck_z_limit - 0.1:
                self.collisions.append(
                    {
                        "severity": "error",
                        "code": "CHUCK_COLLISION",
                        "operation_id": op_id,
                        "block_index": block_index,
                        "x": r * 2.0,
                        "y": 0.0,
                        "z": z,
                        "message": f"Tool Z={z:.2f} penetrated chuck limit {chuck_z_limit:.2f}",
                    }
                )
                return
            if self.z_min <= z <= self.z_max:
                iz = int(round((z - self.z_min) / self.dz))
                iz = max(0, min(self.n_z - 1, iz))
                if is_rapid:
                    if r < self.outer[iz] - 0.45 and r > self.inner[iz] + 0.45 and not rapid_flagged:
                        self.collisions.append(
                            {
                                "severity": "error",
                                "code": "RAPID_IN_STOCK",
                                "operation_id": op_id,
                                "block_index": block_index,
                                "x": r * 2.0,
                                "y": 0.0,
                                "z": z,
                                "message": f"Rapid G00 move inside stock at X(diam)={r * 2:.2f}, Z={z:.2f}",
                            }
                        )
                        rapid_flagged = True
                    continue
                if not is_internal and r < self.outer[iz]:
                    new_r = max(r, self.inner[iz])
                    self.removed_vol += math.pi * (self.outer[iz] ** 2 - new_r**2) * self.dz
                    self.outer[iz] = new_r
                elif is_internal and r > self.inner[iz]:
                    new_ri = min(r, self.outer[iz])
                    self.removed_vol += math.pi * (new_ri**2 - self.inner[iz] ** 2) * self.dz
                    self.inner[iz] = new_ri

    def apply_drill(self, z_start: float, z_bottom: float, drill_r: float, tip_angle_deg: float = 118.0) -> None:
        tip_h = drill_r / max(math.tan(math.radians(tip_angle_deg / 2.0)), 0.05)
        z_hi, z_lo = max(z_start, z_bottom), min(z_start, z_bottom)
        for iz, z in enumerate(self.zs):
            if z_lo <= z <= z_hi:
                dist = z - z_lo
                rc = drill_r * min(1.0, max(0.0, dist / tip_h)) if dist < tip_h else drill_r
                if rc > self.inner[iz]:
                    nr = min(rc, self.outer[iz])
                    self.removed_vol += math.pi * (nr**2 - self.inner[iz] ** 2) * self.dz
                    self.inner[iz] = nr

    def apply_polar_mill_segment(self, *args: Any, **kwargs: Any) -> None:
        pass

    def initial_volume_mm3(self) -> float:
        return self.initial_vol

    def removed_volume_mm3(self) -> float:
        return self.removed_vol

    def current_volume_mm3(self) -> float:
        return float(np.sum(math.pi * (self.outer**2 - self.inner**2) * self.dz))

    def radial_profile(self) -> list[tuple[float, float, float]]:
        return [(float(self.zs[i]), float(self.outer[i]), float(self.inner[i])) for i in range(self.n_z)]

    def collisions_json(self) -> str:
        return json.dumps(self.collisions)

    def to_mesh(self) -> tuple[list[float], list[int]]:
        nt = 36
        verts: list[float] = []
        idxs: list[int] = []
        for iz in range(self.n_z):
            z = float(self.zs[iz])
            r = float(self.outer[iz])
            for it in range(nt):
                ang = 2.0 * math.pi * it / nt
                verts.extend([r * math.cos(ang), r * math.sin(ang), z])
        for iz in range(self.n_z - 1):
            for it in range(nt):
                itn = (it + 1) % nt
                a, b = iz * nt + it, iz * nt + itn
                c, d = (iz + 1) * nt + itn, (iz + 1) * nt + it
                idxs.extend([a, b, c, a, c, d])
        return verts, idxs


def simulate_setup(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    machine: MachineProfile,
    include_mesh: bool = True,
    n_z: int = 240,
    n_theta: int = 72,
) -> SimulationResult:
    """Execute 3D Dexel material removal & collision detection for an entire CNC setup."""
    is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}

    if is_mill:
        return _simulate_mill_3axis(setup, setup_tp, project, include_mesh=include_mesh, is_5axis=(machine.kind == MachineKind.MILL_5AXIS))
    return _simulate_turnmill(
        setup,
        setup_tp,
        project,
        include_mesh=include_mesh,
        n_z=n_z,
        n_theta=n_theta,
    )


def _simulate_turnmill(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    include_mesh: bool = True,
    n_z: int = 240,
    n_theta: int = 72,
) -> SimulationResult:
    z_max = round(setup.stock.face_allowance, 3)
    z_min = round(-setup.wcs.part_z_length, 3)
    stock_r = setup.stock.diameter / 2.0
    is_hex = setup.stock.kind == StockKind.HEX_BAR
    chuck_limit = setup.wcs.chuck_z_limit

    if HAS_RUST_SIM:
        stock: Any = _rust_sim.LatheDexelStock(
            z_min, z_max, stock_r, setup.stock.inner_diameter / 2.0, is_hex, n_z, n_theta
        )
        engine_name = "Rust opencam-sim (Dexel Polar 3D)"
    else:
        stock = _FallbackLatheStock(z_min, z_max, stock_r, setup.stock.inner_diameter / 2.0, n_z=n_z)
        engine_name = "Python NumPy Fallback"

    frames: list[SimulationFrame] = []
    cur_x, cur_y, cur_z, cur_c = stock_r + 10.0, 0.0, 15.0, 0.0
    cur_feed, cur_rpm = 0.0, 0.0

    for op_tp in setup_tp.operations:
        tool = project.get_tool(op_tp.tool_id)
        is_internal = op_tp.operation_kind == "lathe_id_bore"
        in_polar = False
        cur_x = stock_r + 10.0
        cur_y = 0.0
        cur_z = 15.0
        cur_c = 0.0

        for b_idx, b in enumerate(op_tp.blocks):
            if b.spindle_speed is not None:
                cur_rpm = b.spindle_speed
            if b.feed is not None:
                cur_feed = b.feed
            if b.motion == MotionType.POLAR_ON:
                in_polar = True
                continue
            if b.motion == MotionType.POLAR_OFF:
                in_polar = False
                continue

            if b.motion == MotionType.DRILL_CYCLE and b.drill_cycle:
                dc = b.drill_cycle
                stock.apply_drill(dc.r_plane, dc.z_bottom, tool.diameter / 2.0, tool.tip_angle_deg)
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        tool_radius=round(tool.diameter / 2.0, 3),
                        tip_angle_deg=tool.tip_angle_deg,
                        motion="drill",
                        x=0.0,
                        y=0.0,
                        z=dc.z_bottom,
                        feed=dc.feed,
                        spindle_rpm=cur_rpm,
                    )
                )
                cur_x, cur_z = 0.0, dc.r_plane
                continue

            if b.motion == MotionType.ROUGH_CYCLE and b.rough_cycle:
                rc = b.rough_cycle
                pts = rc.profile_points
                for i in range(len(pts) - 1):
                    r0, pz0 = pts[i]
                    r1, pz1 = pts[i + 1]
                    stock.apply_turning_segment(
                        r0, pz0, r1, pz1, tool.nose_radius, False, False, chuck_limit, op_tp.operation_id, b_idx
                    )
                    frames.append(
                        SimulationFrame(
                            op_id=op_tp.operation_id,
                            op_name=op_tp.operation_name,
                            tool_number=op_tp.tool_number,
                            motion="linear",
                            x=r1,
                            y=0.0,
                            z=pz1,
                            feed=rc.feed,
                            spindle_rpm=cur_rpm,
                        )
                    )
                continue

            if b.motion == MotionType.THREAD_PASS and b.thread_cycle and b.thread_cycle.use_g76:
                tc = b.thread_cycle
                stock.apply_turning_segment(
                    tc.minor_diameter / 2.0,
                    tc.z_start,
                    tc.minor_diameter / 2.0,
                    tc.z_end,
                    0.2,
                    False,
                    False,
                    chuck_limit,
                    op_tp.operation_id,
                    b_idx,
                )
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        motion="thread",
                        x=tc.minor_diameter / 2.0,
                        y=0.0,
                        z=tc.z_end,
                        feed=tc.pitch,
                        spindle_rpm=cur_rpm,
                    )
                )
                continue

            if b.motion not in {
                MotionType.RAPID,
                MotionType.LINEAR,
                MotionType.ARC_CW,
                MotionType.ARC_CCW,
                MotionType.THREAD_PASS,
            }:
                continue

            nx = cur_x if b.x is None else b.x
            ny = cur_y if b.y is None else b.y
            nz = cur_z if b.z is None else b.z
            nc = cur_c if b.c is None else b.c
            is_rapid = b.motion == MotionType.RAPID

            if in_polar or b.is_polar_coords:
                # Virtual Cartesian (X, C) for C-axis polar milling
                stock.apply_polar_mill_segment(
                    cur_x,
                    cur_c,
                    cur_z,
                    nx,
                    nc,
                    nz,
                    max(tool.diameter / 2.0, 0.15),
                    is_rapid,
                    chuck_limit,
                    op_tp.operation_id,
                    b_idx,
                )
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        live_tool=True,
                        is_polar=True,
                        tool_radius=round(max(tool.diameter / 2.0, 0.15), 3),
                        motion=b.motion.value,
                        x=nx,
                        y=nc,
                        z=nz,
                        c=nc,
                        feed=cur_feed,
                        spindle_rpm=cur_rpm,
                    )
                )
            else:
                stock.apply_turning_segment(
                    cur_x,
                    cur_z,
                    nx,
                    nz,
                    max(tool.nose_radius, 0.2),
                    is_rapid,
                    is_internal,
                    chuck_limit,
                    op_tp.operation_id,
                    b_idx,
                )
                frames.append(
                    SimulationFrame(
                        op_id=op_tp.operation_id,
                        op_name=op_tp.operation_name,
                        tool_number=op_tp.tool_number,
                        live_tool=op_tp.live_tool,
                        is_internal=is_internal,
                        tool_radius=round(tool.diameter / 2.0, 3),
                        nose_radius=round(max(tool.nose_radius, 0.2), 3),
                        motion=b.motion.value,
                        x=nx,
                        y=ny,
                        z=nz,
                        c=nc,
                        feed=cur_feed,
                        spindle_rpm=cur_rpm,
                    )
                )

            cur_x, cur_y, cur_z, cur_c = nx, ny, nz, nc

    init_v = round(float(stock.initial_volume_mm3()), 2)
    rem_v = round(float(stock.removed_volume_mm3()), 2)
    fin_v = round(float(stock.current_volume_mm3()), 2)
    pct = round(100.0 * max(0.0, init_v - fin_v) / max(init_v, 1.0), 2)
    raw_colls = json.loads(stock.collisions_json())
    collisions = [SimulationCollision(**c) for c in raw_colls]
    verts, idxs = stock.to_mesh() if include_mesh else ([], [])

    return SimulationResult(
        setup_id=setup.id,
        engine=engine_name,
        is_mill_3axis=False,
        initial_volume_mm3=init_v,
        removed_volume_mm3=rem_v,
        final_volume_mm3=fin_v,
        removal_percent=pct,
        collision_free=len(collisions) == 0,
        collisions=collisions,
        radial_profile=stock.radial_profile(),
        frames=frames,
        mesh_vertices=verts,
        mesh_indices=idxs,
    )


def _simulate_mill_3axis(
    setup: SetupSpec,
    setup_tp: SetupToolpath,
    project: ProjectSpec,
    include_mesh: bool = True,
    is_5axis: bool = False,
) -> SimulationResult:
    w = setup.stock.width / 2.0
    d = setup.stock.depth / 2.0
    h = setup.stock.height
    z_bot = setup.wcs.origin_z
    z_top = z_bot + h

    if HAS_RUST_SIM:
        stock: Any = _rust_sim.MillDexelStock(-w, w, -d, d, z_bot, z_top, 110, 90)
        engine_name = "Rust opencam-sim (5-Axis RTCP / Mill Z-Dexel 3D)" if is_5axis else "Rust opencam-sim (Mill Z-Dexel 3D)"
    else:
        stock = None
        engine_name = "Python Kinematic Playback"

    frames: list[SimulationFrame] = []
    cur_x, cur_y, cur_z = 0.0, 0.0, z_top + 15.0
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_feed, cur_rpm = 0.0, 0.0

    for op_tp in setup_tp.operations:
        tool = project.get_tool(op_tp.tool_id)
        is_ball = tool.category.value == "ballmill"
        in_tilted = False
        for b_idx, b in enumerate(op_tp.blocks):
            if b.spindle_speed is not None:
                cur_rpm = b.spindle_speed
            if b.feed is not None:
                cur_feed = b.feed
            if b.motion == MotionType.TILTED_PLANE_ON:
                in_tilted = True
                cur_a = cur_a if b.a is None else b.a
                cur_b = cur_b if b.b is None else b.b
                cur_c = cur_c if b.c is None else b.c
                continue
            if b.motion == MotionType.TILTED_PLANE_OFF:
                in_tilted = False
                continue
            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
                continue
            nx = cur_x if b.x is None else b.x
            ny = cur_y if b.y is None else b.y
            nz = cur_z if b.z is None else b.z
            na = cur_a if b.a is None else b.a
            nb = cur_b if b.b is None else b.b
            nc = cur_c if b.c is None else b.c
            if stock is not None and not in_tilted:
                stock.apply_mill_segment(
                    cur_x,
                    cur_y,
                    cur_z,
                    nx,
                    ny,
                    nz,
                    tool.diameter / 2.0,
                    is_ball,
                    b.motion == MotionType.RAPID,
                    op_tp.operation_id,
                    b_idx,
                )
            frames.append(
                SimulationFrame(
                    op_id=op_tp.operation_id,
                    op_name=op_tp.operation_name,
                    tool_number=op_tp.tool_number,
                    live_tool=True,
                    is_ball=is_ball,
                    tool_radius=round(tool.diameter / 2.0, 3),
                    motion=b.motion.value,
                    x=nx,
                    y=ny,
                    z=nz,
                    a=na,
                    b=nb,
                    c=nc,
                    feed=cur_feed,
                    spindle_rpm=cur_rpm,
                )
            )
            cur_x, cur_y, cur_z = nx, ny, nz
            cur_a, cur_b, cur_c = na, nb, nc

    if stock is not None:
        init_v = round(float(stock.initial_volume_mm3()), 2)
        rem_v = round(float(stock.removed_volume_mm3()), 2)
        fin_v = round(max(0.0, init_v - rem_v), 2)
        raw_colls = json.loads(stock.collisions_json())
        collisions = [SimulationCollision(**c) for c in raw_colls]
        verts, idxs = stock.to_mesh() if include_mesh else ([], [])
    else:
        init_v = round(setup.stock.width * setup.stock.depth * setup.stock.height, 2)
        rem_v, fin_v = 0.0, init_v
        collisions, verts, idxs = [], [], []

    pct = round(100.0 * rem_v / max(init_v, 1.0), 2)
    return SimulationResult(
        setup_id=setup.id,
        engine=engine_name,
        is_mill_3axis=True,
        initial_volume_mm3=init_v,
        removed_volume_mm3=rem_v,
        final_volume_mm3=fin_v,
        removal_percent=pct,
        collision_free=len(collisions) == 0,
        collisions=collisions,
        frames=frames,
        mesh_vertices=verts,
        mesh_indices=idxs,
    )
