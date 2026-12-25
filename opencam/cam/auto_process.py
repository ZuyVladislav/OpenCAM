"""Auto-CAM process planner: converts AFR PartAnalysis directly into a complete multi-setup .ocam.json project."""

from __future__ import annotations

from typing import Optional

from opencam.geometry.analyzer import PartAnalysis
from opencam.models.machines import MachineKind, get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import (
    default_mill_tool_library,
    default_turnmill_tool_library,
)


def _extract_setup_profile(
    analysis: PartAnalysis,
    flip_from_max_z: bool,
    z_limit_abs: float,
) -> list[list[float]]:
    """Convert global Z outer profile [min_z..max_z] into setup-local [radius, z<=0] list."""
    pts: list[tuple[float, float]] = []
    z_max = analysis.max_z
    z_min = analysis.min_z
    for p in analysis.outer_profile:
        local_z = round(p.z - z_max, 3) if flip_from_max_z else round(z_min - p.z, 3)
        if local_z >= z_limit_abs - 0.5:
            pts.append((round(p.radius, 3), local_z))
    pts.sort(key=lambda item: item[1], reverse=True)
    # Remove duplicate consecutive points
    cleaned: list[list[float]] = []
    for r, z in pts:
        if not cleaned or abs(r - cleaned[-1][0]) > 0.05 or abs(z - cleaned[-1][1]) > 0.05:
            cleaned.append([r, z])
    return cleaned


def build_auto_project(
    analysis: PartAnalysis,
    part_file: Optional[str] = None,
    machine_key: str = "haas_sl30",
    postprocessor: Optional[str] = None,
    hex_bar_stock: bool = False,
    engraving_text: str = "OC-2026",
    use_g71: bool = False,
    use_g76: bool = False,
    program_base: int = 2021,
) -> ProjectSpec:
    """Automatically generate a full industrial CNC process plan from a PartAnalysis."""
    machine = get_machine_profile(machine_key)
    post = postprocessor or machine.default_postprocessor

    if not analysis.is_rotational or machine.kind == MachineKind.MILL_3AXIS:
        return _build_3axis_mill_project(analysis, part_file, machine_key, post, program_base)

    tools = default_turnmill_tool_library()
    stock_d = analysis.recommended_stock_diameter
    stock_kind = StockKind.CYLINDER
    if hex_bar_stock and analysis.hex_features:
        stock_kind = StockKind.HEX_BAR
        stock_d = analysis.hex_features[0].across_flats

    L = analysis.total_length
    hex_f = analysis.hex_features[0] if analysis.hex_features else None
    thread_f = analysis.threads[0] if analysis.threads else None

    # Determine split between Setup 1 (threaded/bore side near max_z) and Setup 2 (tail/hex side near min_z)
    if hex_f:
        z_hex_u1_face = round(hex_f.z_end - analysis.max_z, 3)  # e.g. -19.0
        z_u1_limit = round(z_hex_u1_face - 0.5, 3)
        z_hex_u2_top = round(analysis.min_z - hex_f.z_start, 3)  # e.g. -32.0
        z_hex_u2_bot = round(analysis.min_z - hex_f.z_end, 3)  # e.g. -41.0
        z_u2_limit = round(z_hex_u2_bot - 0.5, 3)
    else:
        z_u1_limit = round(-L * 0.65, 3)
        z_u2_limit = round(-L * 0.55, 3)
        z_hex_u2_top = round(-L * 0.5, 3)
        z_hex_u2_bot = round(-L * 0.65, 3)

    # ---- SETUP 1 ----
    u1_profile = _extract_setup_profile(analysis, flip_from_max_z=True, z_limit_abs=z_u1_limit)
    u1_ops: list[OperationSpec] = [
        OperationSpec(
            id="u1_op01_face",
            name="01 Facing Z0",
            kind=OperationKind.LATHE_FACE,
            tool_id="T03_OD_ROUGH",
            params={"stock_radius": stock_d / 2.0, "z_start": 1.0, "z_target": 0.0, "step_z": 1.2},
        ),
        OperationSpec(
            id="u1_op02_od_rough",
            name=f"02 OD Rough Turning D{int(thread_f.nominal_diameter) if thread_f else int(analysis.max_outer_diameter)}",
            kind=OperationKind.LATHE_OD_ROUGH,
            tool_id="T03_OD_ROUGH",
            params={
                "stock_radius": stock_d / 2.0,
                "profile": u1_profile,
                "depth_of_cut": 1.0,
                "allowance_x": 0.3,
                "allowance_z": 0.15,
                "z_min_limit": z_u1_limit,
                "use_g71": use_g71,
            },
        ),
        OperationSpec(
            id="u1_op03_od_finish",
            name="03 OD Finish Turning & Chamfers",
            kind=OperationKind.LATHE_OD_FINISH,
            tool_id="T04_OD_FINISH",
            params={"profile": u1_profile, "z_min_limit": z_u1_limit},
        ),
    ]

    # Add grooves falling in Setup 1 zone
    op_idx = 4
    for g in analysis.grooves:
        g_z0 = round(g.z_end - analysis.max_z, 3)
        g_z1 = round(g.z_start - analysis.max_z, 3)
        if g_z1 >= z_u1_limit - 1.0:
            u1_ops.append(
                OperationSpec(
                    id=f"u1_op{op_idx:02d}_groove",
                    name=f"{op_idx:02d} Thread Relief Groove D{g.bottom_diameter:g}x{g.width:g}",
                    kind=OperationKind.LATHE_OD_GROOVE,
                    tool_id="T07_GROOVE_2",
                    params={
                        "z_start": g_z0,
                        "z_end": g_z1,
                        "outer_diameter": g.shoulder_diameter,
                        "bottom_diameter": g.bottom_diameter,
                        "stock_radius": stock_d / 2.0,
                    },
                )
            )
            op_idx += 1

    # Add external thread in Setup 1
    if thread_f:
        th_z_end = round(thread_f.z_start - analysis.max_z, 3)
        u1_ops.append(
            OperationSpec(
                id=f"u1_op{op_idx:02d}_thread",
                name=f"{op_idx:02d} External Thread {thread_f.designation}-6h",
                kind=OperationKind.LATHE_OD_THREAD,
                tool_id="T08_THREAD_60",
                params={
                    "major_diameter": thread_f.nominal_diameter,
                    "pitch": thread_f.pitch,
                    "z_start": 1.5,
                    "z_end": th_z_end,
                    "use_g76": use_g76,
                    "rpm": 1000,
                },
            )
        )
        op_idx += 1

    # Add axial holes (smallest through-hole first, then larger counterbore)
    axial_holes = sorted([h for h in analysis.holes if h.is_axial], key=lambda h: h.diameter)
    for h in axial_holes:
        tool_id = "T01_DRILL_5" if h.diameter <= 10.0 else "T02_DRILL_18"
        reaches_back_face = h.is_through or (h.z_start <= analysis.min_z + 0.5)
        if reaches_back_face:
            z_bot = round(-(L + 3.0), 3)
        else:
            z_bot = round(h.z_start - analysis.max_z, 3)
            # Check if an internal cone extends below this counterbore
            for cn in analysis.cones:
                if cn.is_internal and abs(max(cn.z1, cn.z2) - h.z_start) < 1.5:
                    z_bot = round(min(cn.z1, cn.z2) - analysis.max_z, 3)
        u1_ops.append(
            OperationSpec(
                id=f"u1_op{op_idx:02d}_drill_{int(round(h.diameter))}",
                name=f"{op_idx:02d} Axial Drilling D{h.diameter:g}",
                kind=OperationKind.LATHE_DRILL,
                tool_id=tool_id,
                params={
                    "z_bottom": z_bot,
                    "r_plane": 10.0,
                    "peck_q": 10.0 if h.diameter <= 8.0 else 8.0,
                    "peck": True,
                },
            )
        )
        op_idx += 1

    setup1 = SetupSpec(
        id="setup_1",
        name="Setup 1 (Threaded & Bore Side)",
        program_number=program_base,
        wcs=WorkpieceCoordinateSystem(
            code="G54",
            origin_z=analysis.max_z,
            part_z_length=L,
            flipped=True,
            chuck_z_limit=round(z_u1_limit - 12.0, 3),
        ),
        stock=StockSpec(
            kind=stock_kind,
            diameter=stock_d,
            length=analysis.recommended_stock_length,
            face_allowance=1.0,
        ),
        operations=u1_ops,
    )

    setups = [setup1]

    # ---- SETUP 2 (if hex or secondary tail features exist) ----
    need_setup2 = hex_f is not None or len(analysis.cylinders) >= 3
    if need_setup2:
        u2_profile = _extract_setup_profile(analysis, flip_from_max_z=False, z_limit_abs=z_u2_limit)
        u2_ops: list[OperationSpec] = [
            OperationSpec(
                id="u2_op01_face",
                name=f"01 Facing to Total Length L={L:g}",
                kind=OperationKind.LATHE_FACE,
                tool_id="T03_OD_ROUGH",
                params={"stock_radius": stock_d / 2.0, "z_start": 1.0, "z_target": 0.0, "step_z": 1.2},
            ),
            OperationSpec(
                id="u2_op02_od_rough",
                name="02 OD Rough Turning Tail",
                kind=OperationKind.LATHE_OD_ROUGH,
                tool_id="T03_OD_ROUGH",
                params={
                    "stock_radius": stock_d / 2.0,
                    "profile": u2_profile,
                    "depth_of_cut": 1.0,
                    "allowance_x": 0.3,
                    "allowance_z": 0.15,
                    "z_min_limit": z_u2_limit,
                    "use_g71": use_g71,
                },
            ),
            OperationSpec(
                id="u2_op03_od_finish",
                name="03 OD Finish Turning Tail",
                kind=OperationKind.LATHE_OD_FINISH,
                tool_id="T04_OD_FINISH",
                params={"profile": u2_profile, "z_min_limit": z_u2_limit},
            ),
        ]
        idx2 = 4
        for g in analysis.grooves:
            g_z0 = round(analysis.min_z - g.z_start, 3)
            g_z1 = round(analysis.min_z - g.z_end, 3)
            if g_z1 >= z_u2_limit - 1.0 and g_z0 > -L * 0.55:
                u2_ops.append(
                    OperationSpec(
                        id=f"u2_op{idx2:02d}_groove",
                        name=f"{idx2:02d} Tail Groove D{g.bottom_diameter:g}",
                        kind=OperationKind.LATHE_OD_GROOVE,
                        tool_id="T07_GROOVE_2",
                        params={
                            "z_start": g_z0,
                            "z_end": g_z1,
                            "outer_diameter": g.shoulder_diameter,
                            "bottom_diameter": g.bottom_diameter,
                            "stock_radius": stock_d / 2.0,
                        },
                    )
                )
                idx2 += 1

        if hex_f and not hex_bar_stock and machine.supports_c_axis:
            u2_ops.append(
                OperationSpec(
                    id=f"u2_op{idx2:02d}_hex_mill",
                    name=f"{idx2:02d} C-Axis Hex Milling S{hex_f.across_flats:g}",
                    kind=OperationKind.MILLTURN_HEX_C_AXIS,
                    tool_id="T05_ENDMILL_10",
                    params={
                        "sides": hex_f.sides,
                        "across_flats": hex_f.across_flats,
                        "stock_diameter": stock_d,
                        "z_top": z_hex_u2_top,
                        "z_bottom": z_hex_u2_bot,
                        "z_step": 3.0,
                        "use_polar": machine.supports_polar_interpolation,
                    },
                )
            )
            idx2 += 1

        if engraving_text and machine.supports_c_axis:
            u2_ops.append(
                OperationSpec(
                    id=f"u2_op{idx2:02d}_engrave",
                    name=f"{idx2:02d} C-Axis Face Engraving ({engraving_text})",
                    kind=OperationKind.MILLTURN_ENGRAVE_C_AXIS,
                    tool_id="T06_ENGRAVE_03",
                    params={
                        "text": engraving_text,
                        "char_height": 2.8,
                        "center_x": 0.0,
                        "center_y": round((hex_f.across_flats / 2.0) * 0.72, 2) if hex_f else 10.0,
                        "z_surface": z_hex_u2_top,
                        "depth": 0.25,
                        "use_polar": machine.supports_polar_interpolation,
                        "rpm": 4000,
                        "feed": 140.0,
                    },
                )
            )

        setup2 = SetupSpec(
            id="setup_2",
            name="Setup 2 (Tail, Hex & Engraving)",
            program_number=program_base + 1,
            wcs=WorkpieceCoordinateSystem(
                code="G54",
                origin_z=analysis.min_z,
                part_z_length=L,
                flipped=False,
                chuck_z_limit=round(z_u2_limit - 12.0, 3),
            ),
            stock=StockSpec(
                kind=stock_kind,
                diameter=stock_d,
                length=L + 1.0,
                face_allowance=1.0,
            ),
            operations=u2_ops,
        )
        setups.append(setup2)

    return ProjectSpec(
        name=f"OpenCAM — {analysis.part_name}",
        part_file=part_file,
        machine_key=machine_key,
        postprocessor=post,
        tools=tools,
        setups=setups,
        metadata={
            "afr_summary": {
                "total_length": analysis.total_length,
                "max_od": analysis.max_outer_diameter,
                "threads": [t.designation for t in analysis.threads],
                "hex": [f"S{h.across_flats:g}" for h in analysis.hex_features],
                "holes": [f"D{h.diameter:g}" for h in analysis.holes],
            }
        },
    )


def _build_3axis_mill_project(
    analysis: PartAnalysis,
    part_file: Optional[str],
    machine_key: str,
    postprocessor: str,
    program_base: int,
) -> ProjectSpec:
    tools = default_mill_tool_library()
    w = round(max(40.0, analysis.max_outer_diameter * 0.78), 1)
    d = round(max(35.0, w * 0.8), 1)
    z_top = round(analysis.max_z, 3)
    h = round(max(10.0, analysis.total_length), 1)
    z_safe = round(z_top + 12.0, 3)
    ops: list[OperationSpec] = [
        OperationSpec(
            id="m_op01_contour",
            name="01 2.5D Outer Profile Contour",
            kind=OperationKind.MILL_2D_CONTOUR,
            tool_id="M02_ENDMILL_12",
            params={
                "contour": [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)],
                "side": "outside",
                "z_top": z_top,
                "z_bottom": round(z_top - min(h * 0.5, 10.0), 3),
                "z_step": 3.5,
                "z_safe": z_safe,
            },
        ),
        OperationSpec(
            id="m_op02_pocket",
            name="02 2.5D Pocket Clearing",
            kind=OperationKind.MILL_2D_POCKET,
            tool_id="M02_ENDMILL_12",
            params={
                "boundary": [(-w * 0.32, -d * 0.28), (w * 0.32, -d * 0.28), (w * 0.32, d * 0.28), (-w * 0.32, d * 0.28)],
                "z_top": z_top,
                "z_bottom": round(z_top - min(h * 0.4, 8.0), 3),
                "z_step": 2.5,
                "z_safe": z_safe,
            },
        ),
        OperationSpec(
            id="m_op03_surface",
            name="03 3D Surface DropCutter (OpenCAMLib)",
            kind=OperationKind.MILL_3D_DROPCUTTER,
            tool_id="M03_BALL_6",
            params={"stepover": 4.0, "sampling": 1.0, "z_safe": z_safe},
        ),
    ]

    setup = SetupSpec(
        id="setup_1",
        name="Setup 1 (3-Axis Vertical Mill)",
        program_number=program_base,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=analysis.min_z, part_z_length=h),
        stock=StockSpec(kind=StockKind.BOX, width=w + 4.0, depth=d + 4.0, height=h),
        operations=ops,
    )
    return ProjectSpec(
        name=f"OpenCAM 3-Axis — {analysis.part_name}",
        part_file=part_file,
        machine_key=machine_key,
        postprocessor=postprocessor,
        tools=tools,
        setups=[setup],
    )
