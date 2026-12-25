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
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec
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


class ThreadedNutParams(BaseModel):
    """Parametric hexagonal nut with through bore and entry/edge chamfers."""

    across_flats: float = Field(default=30.0, gt=10.0)
    height: float = Field(default=16.0, gt=6.0)
    bore_diameter: float = Field(default=18.0, gt=4.0)
    chamfer: float = Field(default=0.8, ge=0.0)


class GroovedPulleyParams(BaseModel):
    """Parametric multi-groove turned pulley with hub and center bore."""

    outer_diameter: float = Field(default=72.0, gt=24.0)
    hub_diameter: float = Field(default=36.0, gt=12.0)
    total_width: float = Field(default=40.0, gt=16.0)
    rim_width: float = Field(default=28.0, gt=10.0)
    groove_count: int = Field(default=2, ge=1, le=4)
    groove_width: float = Field(default=5.0, gt=1.5)
    groove_depth: float = Field(default=6.0, gt=1.0)
    bore_diameter: float = Field(default=16.0, gt=4.0)


class TaperSpindleParams(BaseModel):
    """Parametric turned spindle with taper section, torus fillets, and relief groove."""

    total_length: float = Field(default=84.0, gt=30.0)
    base_diameter: float = Field(default=38.0, gt=14.0)
    collar_diameter: float = Field(default=28.0, gt=10.0)
    taper_large_d: float = Field(default=24.0, gt=8.0)
    taper_small_d: float = Field(default=16.0, gt=6.0)
    taper_length: float = Field(default=30.0, gt=10.0)
    fillet_r1: float = Field(default=1.0, gt=0.2)
    fillet_r2: float = Field(default=1.5, gt=0.2)
    groove_width: float = Field(default=3.0, gt=1.0)
    groove_depth: float = Field(default=1.5, gt=0.4)


class CrossDrilledHubParams(BaseModel):
    """Parametric mill-turn hub with radial cross-holes and opposing wrench flats."""

    outer_diameter: float = Field(default=46.0, gt=18.0)
    flange_diameter: float = Field(default=56.0, gt=22.0)
    total_length: float = Field(default=44.0, gt=16.0)
    bore_diameter: float = Field(default=18.0, gt=6.0)
    cross_hole_d: float = Field(default=6.0, gt=2.0)
    cross_hole_count: int = Field(default=4, ge=2, le=8)
    flats_across: float = Field(default=40.0, gt=12.0)


class EccentricCamParams(BaseModel):
    """Parametric eccentric cam/flange with offset boss, side slot, and face engraving."""

    base_diameter: float = Field(default=60.0, gt=24.0)
    base_height: float = Field(default=14.0, gt=6.0)
    boss_diameter: float = Field(default=26.0, gt=10.0)
    boss_height: float = Field(default=12.0, gt=4.0)
    eccentricity: float = Field(default=8.0, ge=0.0)
    bore_diameter: float = Field(default=12.0, gt=4.0)
    engrave_depth: float = Field(default=0.25, gt=0.05)


class DeepPocketHousingParams(BaseModel):
    """Parametric 3-axis housing with two-tier pocket, boss island, and corner bolt holes."""

    width: float = Field(default=110.0, gt=40.0)
    depth: float = Field(default=90.0, gt=40.0)
    height: float = Field(default=32.0, gt=12.0)
    outer_pocket_w: float = Field(default=76.0, gt=24.0)
    outer_pocket_d: float = Field(default=58.0, gt=24.0)
    outer_pocket_z: float = Field(default=8.0, gt=2.0)
    inner_pocket_w: float = Field(default=46.0, gt=14.0)
    inner_pocket_d: float = Field(default=34.0, gt=14.0)
    inner_pocket_z: float = Field(default=10.0, gt=2.0)
    island_diameter: float = Field(default=16.0, gt=4.0)
    hole_diameter: float = Field(default=8.0, gt=2.0)


class SculptedMoldParams(BaseModel):
    """Parametric 3D mold die block with recessed spherical cavity and cylindrical runner."""

    width: float = Field(default=96.0, gt=36.0)
    depth: float = Field(default=84.0, gt=36.0)
    height: float = Field(default=28.0, gt=12.0)
    cavity_radius: float = Field(default=28.0, gt=8.0)
    cavity_depth: float = Field(default=12.0, gt=3.0)


class SlottedManifoldParams(BaseModel):
    """Parametric hydraulic manifold block with cross-slots, counterbored ports, and chamfers."""

    width: float = Field(default=100.0, gt=40.0)
    depth: float = Field(default=72.0, gt=30.0)
    height: float = Field(default=26.0, gt=10.0)
    slot_width: float = Field(default=10.0, gt=3.0)
    slot_depth: float = Field(default=6.0, gt=2.0)
    port_diameter: float = Field(default=10.0, gt=3.0)
    cbore_diameter: float = Field(default=16.0, gt=5.0)
    cbore_depth: float = Field(default=4.0, gt=1.0)


class MultiFacePrismParams(BaseModel):
    """Parametric 3+2 indexed prism with two angled faces and angled bore holes."""

    width: float = Field(default=84.0, gt=36.0)
    depth: float = Field(default=72.0, gt=30.0)
    height: float = Field(default=40.0, gt=18.0)
    tilt_left_deg: float = Field(default=25.0, gt=5.0, lt=55.0)
    tilt_right_deg: float = Field(default=35.0, gt=5.0, lt=55.0)
    bore_diameter: float = Field(default=12.0, gt=4.0)


class ImpellerConeParams(BaseModel):
    """Parametric conical hub blank with sloped wall for 5-axis swarf/surface milling."""

    base_diameter: float = Field(default=76.0, gt=28.0)
    top_diameter: float = Field(default=36.0, gt=12.0)
    height: float = Field(default=34.0, gt=12.0)
    flange_height: float = Field(default=8.0, gt=3.0)
    bore_diameter: float = Field(default=16.0, gt=4.0)


def generate_threaded_nut_step(out_path: str | Path, params: ThreadedNutParams | None = None) -> Path:
    """Generate a parametric hexagonal nut STEP with through-bore and entry chamfers."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or ThreadedNutParams()
    solid = _make_hex_prism(p.across_flats, 0.0, p.height)
    bore_r = p.bore_diameter / 2.0
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    solid = BRepAlgoAPI_Cut(solid, BRepPrimAPI_MakeCylinder(ax, bore_r, p.height + 2.0).Shape()).Shape()
    if p.chamfer > 0.05:
        ch_bot = BRepPrimAPI_MakeCone(
            gp_Ax2(gp_Pnt(0.0, 0.0, -0.05), gp_Dir(0.0, 0.0, 1.0)),
            bore_r + p.chamfer + 0.05,
            bore_r,
            p.chamfer + 0.05,
        ).Shape()
        ch_top = BRepPrimAPI_MakeCone(
            gp_Ax2(gp_Pnt(0.0, 0.0, p.height - p.chamfer), gp_Dir(0.0, 0.0, 1.0)),
            bore_r,
            bore_r + p.chamfer + 0.05,
            p.chamfer + 0.05,
        ).Shape()
        solid = BRepAlgoAPI_Cut(solid, ch_bot).Shape()
        solid = BRepAlgoAPI_Cut(solid, ch_top).Shape()
    return _write_step(solid, out_path)


def generate_grooved_pulley_step(out_path: str | Path, params: GroovedPulleyParams | None = None) -> Path:
    """Generate a parametric multi-groove pulley STEP with hub and axial bore."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or GroovedPulleyParams()
    r_od = p.outer_diameter / 2.0
    r_hub = p.hub_diameter / 2.0
    r_gr = max(r_hub + 2.0, r_od - p.groove_depth)
    z_rim0 = (p.total_width - p.rim_width) * 0.5
    z_rim1 = z_rim0 + p.rim_width
    span = p.rim_width / (p.groove_count + 1)

    pts: list[tuple[float, float]] = [
        (0.0, 0.0),
        (r_hub - 0.8, 0.0),
        (r_hub, 0.8),
        (r_hub, z_rim0),
        (r_od - 0.8, z_rim0),
        (r_od, z_rim0 + 0.8),
    ]
    for g in range(p.groove_count):
        zc = z_rim0 + (g + 1) * span
        hw = p.groove_width * 0.5
        z0 = max(z_rim0 + 1.2, zc - hw)
        z1 = min(z_rim1 - 1.2, zc + hw)
        pts.extend([(r_od, z0), (r_gr, z0 + 0.6), (r_gr, z1 - 0.6), (r_od, z1)])
    pts.extend([
        (r_od, z_rim1 - 0.8),
        (r_od - 0.8, z_rim1),
        (r_hub, z_rim1),
        (r_hub, p.total_width - 0.8),
        (r_hub - 0.8, p.total_width),
        (0.0, p.total_width),
    ])
    solid = _make_revolved_solid(pts)
    ax = gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0))
    solid = BRepAlgoAPI_Cut(solid, BRepPrimAPI_MakeCylinder(ax, p.bore_diameter / 2.0, p.total_width + 2.0).Shape()).Shape()
    return _write_step(solid, out_path)


def generate_taper_spindle_step(out_path: str | Path, params: TaperSpindleParams | None = None) -> Path:
    """Generate a parametric tapered spindle STEP with concave torus fillets and relief groove."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or TaperSpindleParams()
    r_base = p.base_diameter / 2.0
    r_col = p.collar_diameter / 2.0
    r_tl = p.taper_large_d / 2.0
    r_ts = p.taper_small_d / 2.0
    r_gr = max(r_tl - p.groove_depth, 4.0)
    z_base_end = 22.0
    z_gr0 = z_base_end + 18.0
    z_gr1 = z_gr0 + p.groove_width
    z_taper_end = min(p.total_length - 1.0, z_gr1 + p.taper_length)
    fr1 = min(p.fillet_r1, max(0.3, (r_base - r_col) * 0.4))
    fr2 = min(p.fillet_r2, max(0.3, (r_col - r_gr) * 0.4))

    wb = BRepBuilderAPI_MakeWire()
    normal_y = gp_Dir(0.0, 1.0, 0.0)

    def _line(r0: float, z0: float, r1: float, z1: float) -> None:
        if math.hypot(r1 - r0, z1 - z0) > 1e-5:
            wb.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(r0, 0.0, z0), gp_Pnt(r1, 0.0, z1)).Edge())

    def _arc(rc: float, zc: float, rad: float, r0: float, z0: float, r1: float, z1: float) -> None:
        circ = gp_Circ(gp_Ax2(gp_Pnt(rc, 0.0, zc), normal_y), rad)
        wb.Add(BRepBuilderAPI_MakeEdge(circ, gp_Pnt(r0, 0.0, z0), gp_Pnt(r1, 0.0, z1)).Edge())

    _line(0.0, 0.0, r_base - 1.2, 0.0)
    _line(r_base - 1.2, 0.0, r_base, 1.2)
    _line(r_base, 1.2, r_base, z_base_end)
    _line(r_base, z_base_end, r_col + fr1, z_base_end)
    _arc(r_col + fr1, z_base_end + fr1, fr1, r_col + fr1, z_base_end, r_col, z_base_end + fr1)
    _line(r_col, z_base_end + fr1, r_col, z_gr0)
    _line(r_col, z_gr0, r_gr, z_gr0)
    _line(r_gr, z_gr0, r_gr, z_gr1 - fr2)
    _arc(r_gr + fr2, z_gr1 - fr2, fr2, r_gr, z_gr1 - fr2, r_gr + fr2, z_gr1)
    _line(r_gr + fr2, z_gr1, r_tl, z_gr1)
    _line(r_tl, z_gr1, r_ts, z_taper_end)
    _line(r_ts, z_taper_end, r_ts, p.total_length - 1.0)
    _line(r_ts, p.total_length - 1.0, r_ts - 1.0, p.total_length)
    _line(r_ts - 1.0, p.total_length, 0.0, p.total_length)
    _line(0.0, p.total_length, 0.0, 0.0)

    face = BRepBuilderAPI_MakeFace(wb.Wire()).Face()
    solid = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 2.0 * math.pi).Shape()
    return _write_step(solid, out_path)


def generate_cross_drilled_hub_step(out_path: str | Path, params: CrossDrilledHubParams | None = None) -> Path:
    """Generate a mill-turn hub STEP with radial cross-drilled holes and two wrench flats."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or CrossDrilledHubParams()
    r_od = p.outer_diameter / 2.0
    r_fl = p.flange_diameter / 2.0
    fl_h = min(14.0, p.total_length * 0.35)
    pts = [
        (0.0, 0.0),
        (r_fl - 1.0, 0.0),
        (r_fl, 1.0),
        (r_fl, fl_h),
        (r_od, fl_h),
        (r_od, p.total_length - 1.0),
        (r_od - 1.0, p.total_length),
        (0.0, p.total_length),
    ]
    solid = _make_revolved_solid(pts)
    bore = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), p.bore_diameter / 2.0, p.total_length + 2.0
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, bore).Shape()

    # Radial cross-drilled holes
    hz = fl_h + (p.total_length - fl_h) * 0.5
    for k in range(p.cross_hole_count):
        ang = 2.0 * math.pi * k / p.cross_hole_count
        dx, dy = math.cos(ang), math.sin(ang)
        hax = gp_Ax2(gp_Pnt(0.0, 0.0, hz), gp_Dir(dx, dy, 0.0))
        rhole = BRepPrimAPI_MakeCylinder(hax, p.cross_hole_d / 2.0, r_od + 2.0).Shape()
        solid = BRepAlgoAPI_Cut(solid, rhole).Shape()

    # Opposing wrench flats on outer sleeve
    flat_half = min(p.flats_across * 0.5, r_od - 0.8)
    for sign in (-1.0, 1.0):
        y0 = flat_half if sign > 0 else -(r_od + 4.0)
        box = BRepPrimAPI_MakeBox(gp_Pnt(-(r_od + 4.0), y0, fl_h + 1.0), (r_od + 4.0) * 2.0, r_od + 4.0 - flat_half, p.total_length - fl_h).Shape()
        solid = BRepAlgoAPI_Cut(solid, box).Shape()
    return _write_step(solid, out_path)


def generate_eccentric_cam_step(out_path: str | Path, params: EccentricCamParams | None = None) -> Path:
    """Generate an eccentric cam/flange STEP with offset boss, bore, and shallow face engraving."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or EccentricCamParams()
    base = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), p.base_diameter / 2.0, p.base_height
    ).Shape()
    boss = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(p.eccentricity, 0.0, p.base_height), gp_Dir(0.0, 0.0, 1.0)), p.boss_diameter / 2.0, p.boss_height
    ).Shape()
    solid = BRepAlgoAPI_Fuse(base, boss).Shape()
    bore = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(p.eccentricity, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), p.bore_diameter / 2.0, p.base_height + p.boss_height + 2.0
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, bore).Shape()

    # Shallow recessed mark on base front face (Z = base_height)
    for gx in (-18.0, -14.0):
        slot = BRepPrimAPI_MakeBox(gp_Pnt(gx, -3.0, p.base_height - p.engrave_depth), 2.0, 6.0, p.engrave_depth + 0.1).Shape()
        solid = BRepAlgoAPI_Cut(solid, slot).Shape()
    return _write_step(solid, out_path)


def generate_deep_pocket_housing_step(out_path: str | Path, params: DeepPocketHousingParams | None = None) -> Path:
    """Generate a 3-axis housing STEP with two-tier stepped pockets, boss island, and 4 bolt holes."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or DeepPocketHousingParams()
    solid = BRepPrimAPI_MakeBox(gp_Pnt(-p.width * 0.5, -p.depth * 0.5, 0.0), p.width, p.depth, p.height).Shape()

    p1 = BRepPrimAPI_MakeBox(
        gp_Pnt(-p.outer_pocket_w * 0.5, -p.outer_pocket_d * 0.5, p.height - p.outer_pocket_z),
        p.outer_pocket_w,
        p.outer_pocket_d,
        p.outer_pocket_z + 1.0,
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, p1).Shape()

    z_inner_bot = max(4.0, p.height - p.outer_pocket_z - p.inner_pocket_z)
    p2 = BRepPrimAPI_MakeBox(
        gp_Pnt(-p.inner_pocket_w * 0.5, -p.inner_pocket_d * 0.5, z_inner_bot),
        p.inner_pocket_w,
        p.inner_pocket_d,
        p.height - z_inner_bot + 1.0,
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, p2).Shape()

    island = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, z_inner_bot), gp_Dir(0.0, 0.0, 1.0)),
        p.island_diameter * 0.5,
        p.inner_pocket_z * 0.8,
    ).Shape()
    solid = BRepAlgoAPI_Fuse(solid, island).Shape()

    dx = p.width * 0.5 - 9.0
    dy = p.depth * 0.5 - 9.0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            hole = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(sx * dx, sy * dy, -1.0), gp_Dir(0.0, 0.0, 1.0)), p.hole_diameter * 0.5, p.height + 2.0
            ).Shape()
            solid = BRepAlgoAPI_Cut(solid, hole).Shape()
    return _write_step(solid, out_path)


def generate_sculpted_mold_step(out_path: str | Path, params: SculptedMoldParams | None = None) -> Path:
    """Generate a 3D sculpted mold block STEP with a smooth cylindrical cavity for 3D finishing."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or SculptedMoldParams()
    solid = BRepPrimAPI_MakeBox(gp_Pnt(-p.width * 0.5, -p.depth * 0.5, 0.0), p.width, p.depth, p.height).Shape()
    cyl_r = p.cavity_radius
    cyl_cz = p.height + (cyl_r - p.cavity_depth)
    cyl_len = p.width * 0.72
    cavity_ax = gp_Ax2(gp_Pnt(-cyl_len * 0.5, 0.0, cyl_cz), gp_Dir(1.0, 0.0, 0.0))
    cavity = BRepPrimAPI_MakeCylinder(cavity_ax, cyl_r, cyl_len).Shape()
    solid = BRepAlgoAPI_Cut(solid, cavity).Shape()
    return _write_step(solid, out_path)


def generate_slotted_manifold_step(out_path: str | Path, params: SlottedManifoldParams | None = None) -> Path:
    """Generate a slotted hydraulic manifold STEP with counterbored ports and entry chamfers."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or SlottedManifoldParams()
    solid = BRepPrimAPI_MakeBox(gp_Pnt(-p.width * 0.5, -p.depth * 0.5, 0.0), p.width, p.depth, p.height).Shape()

    slot_x = BRepPrimAPI_MakeBox(
        gp_Pnt(-p.width * 0.36, -p.slot_width * 0.5, p.height - p.slot_depth),
        p.width * 0.72,
        p.slot_width,
        p.slot_depth + 1.0,
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, slot_x).Shape()

    for px in (-p.width * 0.25, p.width * 0.25):
        for py in (-p.depth * 0.28, p.depth * 0.28):
            port = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(px, py, -1.0), gp_Dir(0.0, 0.0, 1.0)), p.port_diameter * 0.5, p.height + 2.0
            ).Shape()
            cb = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(px, py, p.height - p.cbore_depth), gp_Dir(0.0, 0.0, 1.0)), p.cbore_diameter * 0.5, p.cbore_depth + 1.0
            ).Shape()
            solid = BRepAlgoAPI_Cut(solid, port).Shape()
            solid = BRepAlgoAPI_Cut(solid, cb).Shape()
    return _write_step(solid, out_path)


def generate_multi_face_prism_step(out_path: str | Path, params: MultiFacePrismParams | None = None) -> Path:
    """Generate a 3+2 indexed prism STEP with two sloped faces and a vertical datum bore."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or MultiFacePrismParams()
    hx, hy = p.width * 0.5, p.depth * 0.5
    drop_l = min(p.height * 0.42, p.width * 0.35 * math.tan(math.radians(p.tilt_left_deg)))
    drop_r = min(p.height * 0.42, p.width * 0.35 * math.tan(math.radians(p.tilt_right_deg)))

    poly = BRepBuilderAPI_MakePolygon()
    poly.Add(gp_Pnt(-hx, -hy, 0.0))
    poly.Add(gp_Pnt(hx, -hy, 0.0))
    poly.Add(gp_Pnt(hx, -hy, p.height - drop_r))
    poly.Add(gp_Pnt(hx * 0.2, -hy, p.height))
    poly.Add(gp_Pnt(-hx * 0.2, -hy, p.height))
    poly.Add(gp_Pnt(-hx, -hy, p.height - drop_l))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, p.depth, 0.0)).Shape()

    bore = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), p.bore_diameter * 0.5, p.height + 2.0
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, bore).Shape()
    return _write_step(solid, out_path)


def generate_impeller_cone_step(out_path: str | Path, params: ImpellerConeParams | None = None) -> Path:
    """Generate a conical impeller hub blank STEP for 5-axis swarf/surface machining."""
    if not HAS_OCP:
        raise RuntimeError("cadquery-ocp (OCP) is required to generate STEP files.")
    p = params or ImpellerConeParams()
    r_base = p.base_diameter * 0.5
    r_top = p.top_diameter * 0.5
    pts = [
        (0.0, 0.0),
        (r_base, 0.0),
        (r_base, p.flange_height),
        (r_top, p.height),
        (0.0, p.height),
    ]
    solid = _make_revolved_solid(pts)
    bore = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), p.bore_diameter * 0.5, p.height + 2.0
    ).Shape()
    solid = BRepAlgoAPI_Cut(solid, bore).Shape()
    return _write_step(solid, out_path)
