"""Clean-room parametric STEP/STL benchmark part generator using OpenCASCADE (OCP)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

try:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakePrism,
        BRepPrimAPI_MakeRevol,
    )
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    HAS_OCP = True
except Exception:  # pragma: no cover
    HAS_OCP = False


class FittingParams(BaseModel):
    """Parametric Mill-Turn hydraulic/pneumatic fitting (default: M27x1.5 S32 L60)."""

    total_length: float = Field(default=60.0, gt=20.0)
    thread_diameter: float = Field(default=27.0, gt=8.0)
    thread_pitch: float = Field(default=1.5, gt=0.4)
    thread_length: float = Field(default=15.8, gt=4.0)
    thread_chamfer: float = Field(default=1.7, ge=0.0)
    groove_diameter: float = Field(default=24.8, gt=6.0)
    groove_width: float = Field(default=3.2, gt=1.0)
    hex_across_flats: float = Field(default=32.0, gt=10.0)
    hex_width: float = Field(default=9.0, gt=3.0)
    tail_d1: float = Field(default=12.3, gt=4.0)
    tail_d2: float = Field(default=12.0, gt=4.0)
    tail_d3: float = Field(default=8.0, gt=3.0)
    tail_groove_d: float = Field(default=8.0, gt=3.0)
    tail_groove_z_start: float = Field(default=10.5)
    tail_groove_z_end: float = Field(default=19.8)
    through_bore_d: float = Field(default=5.0, gt=1.0)
    counterbore_d: float = Field(default=18.0, gt=4.0)
    counterbore_depth: float = Field(default=15.5, gt=2.0)
    cone_angle_deg: float = Field(default=70.0, gt=20.0, lt=160.0)
    engraving_text: str = Field(default="OC-2026")


class ShaftParams(BaseModel):
    """Parametric multi-step turned shaft."""

    total_length: float = Field(default=90.0, gt=20.0)
    d_base: float = Field(default=36.0, gt=10.0)
    d_mid: float = Field(default=28.0, gt=8.0)
    d_tip: float = Field(default=20.0, gt=6.0)
    l_tip: float = Field(default=24.0, gt=5.0)
    l_mid: float = Field(default=34.0, gt=5.0)
    groove_width: float = Field(default=3.0, gt=1.0)
    groove_depth: float = Field(default=2.0, gt=0.5)
    chamfer: float = Field(default=1.5, ge=0.0)
    bore_diameter: float = Field(default=8.0, ge=0.0)


class FlangeParams(BaseModel):
    """Parametric bolt-circle flange for turn-mill or 3-axis milling."""

    outer_diameter: float = Field(default=90.0, gt=30.0)
    boss_diameter: float = Field(default=48.0, gt=16.0)
    flange_thickness: float = Field(default=14.0, gt=4.0)
    total_height: float = Field(default=32.0, gt=10.0)
    center_bore: float = Field(default=22.0, gt=6.0)
    bolt_circle_d: float = Field(default=70.0, gt=20.0)
    bolt_hole_d: float = Field(default=8.5, gt=2.0)
    bolt_count: int = Field(default=6, ge=3, le=12)


class PocketPlateParams(BaseModel):
    """Parametric 2.5D/3D milling test plate with pocket, island, holes, and dome."""

    width: float = Field(default=100.0, gt=30.0)
    depth: float = Field(default=80.0, gt=30.0)
    height: float = Field(default=22.0, gt=8.0)
    pocket_width: float = Field(default=64.0, gt=15.0)
    pocket_depth: float = Field(default=46.0, gt=15.0)
    pocket_z: float = Field(default=8.0, gt=2.0)
    island_diameter: float = Field(default=18.0, gt=4.0)
    hole_diameter: float = Field(default=8.0, gt=2.0)


class BushingParams(BaseModel):
    """Parametric turned bushing with stepped OD, groove, and stepped internal bore."""

    outer_diameter: float = Field(default=42.0, gt=16.0)
    step_diameter: float = Field(default=32.0, gt=12.0)
    bore_diameter: float = Field(default=18.0, gt=6.0)
    total_length: float = Field(default=48.0, gt=15.0)
    step_length: float = Field(default=20.0, gt=5.0)
    groove_width: float = Field(default=3.0, gt=1.0)
    groove_depth: float = Field(default=2.0, gt=0.5)
    chamfer: float = Field(default=1.2, ge=0.0)


class TiltedBlockParams(BaseModel):
    """Parametric 3+2 indexed machining block with angled face and blind bore."""

    width: float = Field(default=80.0, gt=30.0)
    depth: float = Field(default=70.0, gt=30.0)
    height: float = Field(default=36.0, gt=14.0)
    tilt_angle_deg: float = Field(default=30.0, gt=5.0, lt=60.0)
    bore_diameter: float = Field(default=14.0, gt=4.0)


def _write_step(shape: Any, out_path: str | Path) -> Path:
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(out))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to write STEP file {out} (status={status})")
    return out


def _make_revolved_solid(rz_points: list[tuple[float, float]]) -> Any:
    """Create a solid of revolution around +Z from a closed list of (radius, z) points."""
    wire_builder = BRepBuilderAPI_MakeWire()
    pts = [gp_Pnt(float(r), 0.0, float(z)) for r, z in rz_points]
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        if p1.Distance(p2) > 1e-6:
            wire_builder.Add(BRepBuilderAPI_MakeEdge(p1, p2).Edge())
    face = BRepBuilderAPI_MakeFace(wire_builder.Wire()).Face()
    axis = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    return BRepPrimAPI_MakeRevol(face, axis, 2.0 * math.pi).Shape()


def _make_hex_prism(across_flats: float, z_start: float, z_end: float) -> Any:
    """Build a regular hexagonal prism aligned with Z from z_start to z_end."""
    circum_r = across_flats / math.sqrt(3.0)
    poly = BRepBuilderAPI_MakePolygon()
    for k in range(6):
        ang = math.radians(60.0 * k)
        poly.Add(gp_Pnt(circum_r * math.cos(ang), circum_r * math.sin(ang), z_start))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, z_end - z_start)).Shape()


def build_fitting_shape(params: FittingParams | None = None) -> Any:
    """Build the clean-room M27x1.5 S32 hydraulic fitting B-Rep solid along Z in [0, total_length].

    Coordinate convention:
    - Z = 0.0: tail face (Setup 2 origin when facing from Z=0)
    - Z = 32.0..41.0: hex wrench flat S32 (width 9 mm)
    - Z = 41.0..44.2: thread relief groove D24.8
    - Z = 44.2..60.0: external metric thread M27x1.5 with front chamfer
    - Z = 60.0: threaded end face (Setup 1 origin when flipped)
    """
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to build B-Rep shapes.")
    p = params or FittingParams()

    L = p.total_length
    z_thread_end = L
    z_chamf = L - p.thread_chamfer
    z_groove_top = L - p.thread_length
    z_hex_top = z_groove_top - p.groove_width
    z_hex_bot = z_hex_top - p.hex_width

    r_th = p.thread_diameter / 2.0
    r_th_ch = max(r_th - p.thread_chamfer, p.counterbore_d / 2.0 + 1.0)
    r_gr = p.groove_diameter / 2.0
    r_t1 = p.tail_d1 / 2.0
    r_t2 = p.tail_d2 / 2.0
    r_t3 = p.tail_d3 / 2.0
    r_tgr = p.tail_groove_d / 2.0

    # Tail geometry from Z=0 up to z_hex_bot, plus threaded nose from z_hex_top to L
    tail_z1 = min(6.0, z_hex_bot * 0.2)
    tail_z2 = min(p.tail_groove_z_start, z_hex_bot - 10.0)
    tail_z3 = min(p.tail_groove_z_end, z_hex_bot - 4.0)

    profile: list[tuple[float, float]] = [
        (0.0, 0.0),
        (r_t3 - 0.35, 0.0),
        (r_t3, 0.35),
        (r_t3, tail_z1),
        (r_t2, tail_z1 + 1.2),
        (r_t2, tail_z2),
        (r_tgr, tail_z2),
        (r_tgr, tail_z3),
        (r_t1, tail_z3 + 0.5),
        (r_t1, z_hex_bot),
        (p.hex_across_flats / 2.0, z_hex_bot),
        (p.hex_across_flats / 2.0, z_hex_top),
        (r_gr, z_hex_top),
        (r_gr, z_groove_top),
        (r_th, z_groove_top),
        (r_th, z_chamf),
        (r_th_ch, z_thread_end),
        (0.0, z_thread_end),
    ]
    body = _make_revolved_solid(profile)

    # Fuse the hex wrench prism at z_hex_bot .. z_hex_top
    hex_solid = _make_hex_prism(p.hex_across_flats, z_hex_bot, z_hex_top)
    body = BRepAlgoAPI_Fuse(body, hex_solid).Shape()

    # Cut through-bore D5 along full Z
    bore_ax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    bore_cyl = BRepPrimAPI_MakeCylinder(bore_ax, p.through_bore_d / 2.0, L + 2.0).Shape()
    body = BRepAlgoAPI_Cut(body, bore_cyl).Shape()

    # Cut counterbore D18 + 70deg internal cone from Z = L downward
    cb_r = p.counterbore_d / 2.0
    bore_r = p.through_bore_d / 2.0
    cb_bottom_z = L - p.counterbore_depth
    cb_ax = gp_Ax2(gp_Pnt(0.0, 0.0, cb_bottom_z), gp_Dir(0.0, 0.0, 1.0))
    cb_cyl = BRepPrimAPI_MakeCylinder(cb_ax, cb_r, p.counterbore_depth + 1.0).Shape()
    body = BRepAlgoAPI_Cut(body, cb_cyl).Shape()

    cone_half = math.radians(p.cone_angle_deg / 2.0)
    cone_h = (cb_r - bore_r) / max(math.tan(cone_half), 1e-4)
    cone_z0 = max(cb_bottom_z - cone_h, 2.0)
    cone_ax = gp_Ax2(gp_Pnt(0.0, 0.0, cone_z0), gp_Dir(0.0, 0.0, 1.0))
    cone_solid = BRepPrimAPI_MakeCone(cone_ax, bore_r, cb_r, cb_bottom_z - cone_z0).Shape()
    body = BRepAlgoAPI_Cut(body, cone_solid).Shape()

    return body


def generate_fitting_step(out_path: str | Path, params: FittingParams | None = None) -> Path:
    """Generate clean parametric M27x1.5 S32 hydraulic fitting STEP file."""
    return _write_step(build_fitting_shape(params), out_path)


def generate_shaft_step(out_path: str | Path, params: ShaftParams | None = None) -> Path:
    """Generate a clean parametric multi-step turned shaft STEP file."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or ShaftParams()
    z1 = p.total_length - p.l_tip
    z2 = max(10.0, z1 - p.l_mid)
    r_tip = p.d_tip / 2.0
    r_mid = p.d_mid / 2.0
    r_base = p.d_base / 2.0
    r_gr = max(r_tip - p.groove_depth, 2.0)
    g0 = z1
    g1 = z1 + p.groove_width

    pts = [
        (0.0, 0.0),
        (r_base - p.chamfer, 0.0),
        (r_base, p.chamfer),
        (r_base, z2),
        (r_mid, z2),
        (r_mid, g0),
        (r_gr, g0),
        (r_gr, g1),
        (r_tip, g1),
        (r_tip, p.total_length - p.chamfer),
        (r_tip - p.chamfer, p.total_length),
        (0.0, p.total_length),
    ]
    solid = _make_revolved_solid(pts)
    if p.bore_diameter > 0.0:
        ax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
        bore = BRepPrimAPI_MakeCylinder(ax, p.bore_diameter / 2.0, p.total_length + 2.0).Shape()
        solid = BRepAlgoAPI_Cut(solid, bore).Shape()
    return _write_step(solid, out_path)


def generate_flange_step(out_path: str | Path, params: FlangeParams | None = None) -> Path:
    """Generate a parametric 6-bolt industrial flange STEP file."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or FlangeParams()
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
    base = BRepPrimAPI_MakeCylinder(ax, p.outer_diameter / 2.0, p.flange_thickness).Shape()
    boss = BRepPrimAPI_MakeCylinder(ax, p.boss_diameter / 2.0, p.total_height).Shape()
    solid = BRepAlgoAPI_Fuse(base, boss).Shape()

    bore_ax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    bore = BRepPrimAPI_MakeCylinder(bore_ax, p.center_bore / 2.0, p.total_height + 2.0).Shape()
    solid = BRepAlgoAPI_Cut(solid, bore).Shape()

    bc_r = p.bolt_circle_d / 2.0
    for k in range(p.bolt_count):
        ang = 2.0 * math.pi * k / p.bolt_count
        hx = bc_r * math.cos(ang)
        hy = bc_r * math.sin(ang)
        hax = gp_Ax2(gp_Pnt(hx, hy, -1.0), gp_Dir(0.0, 0.0, 1.0))
        hole = BRepPrimAPI_MakeCylinder(hax, p.bolt_hole_d / 2.0, p.flange_thickness + 2.0).Shape()
        solid = BRepAlgoAPI_Cut(solid, hole).Shape()

    return _write_step(solid, out_path)


def generate_pocket_plate_step(
    out_path: str | Path,
    params: PocketPlateParams | None = None,
) -> Path:
    """Generate a 2.5D/3D milling benchmark plate with rectangular pocket, circular island, and 4 holes."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or PocketPlateParams()
    x0, y0 = -p.width / 2.0, -p.depth / 2.0
    plate = BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, 0.0), p.width, p.depth, p.height).Shape()

    px0, py0 = -p.pocket_width / 2.0, -p.pocket_depth / 2.0
    pocket = BRepPrimAPI_MakeBox(
        gp_Pnt(px0, py0, p.height - p.pocket_z),
        p.pocket_width,
        p.pocket_depth,
        p.pocket_z + 1.0,
    ).Shape()
    solid = BRepAlgoAPI_Cut(plate, pocket).Shape()

    # Circular boss island in the pocket center
    iax = gp_Ax2(gp_Pnt(0.0, 0.0, p.height - p.pocket_z), gp_Dir(0.0, 0.0, 1.0))
    island = BRepPrimAPI_MakeCylinder(iax, p.island_diameter / 2.0, p.pocket_z * 0.7).Shape()
    solid = BRepAlgoAPI_Fuse(solid, island).Shape()

    # 4 corner mounting holes
    dx = p.width / 2.0 - 9.0
    dy = p.depth / 2.0 - 9.0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            hax = gp_Ax2(gp_Pnt(sx * dx, sy * dy, -1.0), gp_Dir(0.0, 0.0, 1.0))
            hole = BRepPrimAPI_MakeCylinder(hax, p.hole_diameter / 2.0, p.height + 2.0).Shape()
            solid = BRepAlgoAPI_Cut(solid, hole).Shape()

    return _write_step(solid, out_path)


def generate_bushing_step(out_path: str | Path, params: BushingParams | None = None) -> Path:
    """Generate a parametric stepped turning bushing with internal bore and relief groove."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or BushingParams()
    r_od = p.outer_diameter / 2.0
    r_st = p.step_diameter / 2.0
    r_gr = max(r_st - p.groove_depth, p.bore_diameter / 2.0 + 2.0)
    z_st = p.total_length - p.step_length
    g0 = z_st
    g1 = min(p.total_length - p.chamfer - 1.0, z_st + p.groove_width)

    pts = [
        (0.0, 0.0),
        (r_od - p.chamfer, 0.0),
        (r_od, p.chamfer),
        (r_od, z_st),
        (r_gr, g0),
        (r_gr, g1),
        (r_st, g1),
        (r_st, p.total_length - p.chamfer),
        (r_st - p.chamfer, p.total_length),
        (0.0, p.total_length),
    ]
    solid = _make_revolved_solid(pts)
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    bore = BRepPrimAPI_MakeCylinder(ax, p.bore_diameter / 2.0, p.total_length + 2.0).Shape()
    solid = BRepAlgoAPI_Cut(solid, bore).Shape()
    return _write_step(solid, out_path)


def generate_tilted_block_step(out_path: str | Path, params: TiltedBlockParams | None = None) -> Path:
    """Generate a 3+2 indexed benchmark block with an angled top face and centered pocket bore."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or TiltedBlockParams()
    hx, hy = p.width / 2.0, p.depth / 2.0
    drop = min(p.height * 0.45, p.depth * math.tan(math.radians(p.tilt_angle_deg)) * 0.5)
    # Build trapezoidal prism in YZ extruded along X
    poly = BRepBuilderAPI_MakePolygon()
    poly.Add(gp_Pnt(-hx, -hy, 0.0))
    poly.Add(gp_Pnt(-hx, hy, 0.0))
    poly.Add(gp_Pnt(-hx, hy, p.height - drop))
    poly.Add(gp_Pnt(-hx, -hy, p.height))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(p.width, 0.0, 0.0)).Shape()

    # Vertical through-hole
    hax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    hole = BRepPrimAPI_MakeCylinder(hax, p.bore_diameter / 2.0, p.height + 2.0).Shape()
    solid = BRepAlgoAPI_Cut(solid, hole).Shape()
    return _write_step(solid, out_path)
