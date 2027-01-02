"""Unified CAM toolpath calculation dispatcher."""

from __future__ import annotations

from typing import Optional

import trimesh

from opencam.models.cldata import OperationToolpath, SetupToolpath
from opencam.models.machines import MachineProfile, get_machine_profile
from opencam.models.project import OperationKind, OperationSpec, ProjectSpec, SetupSpec

from .feed_optimizer import optimize_operation_feedrates, optimize_setup_feedrates
from .five_axis import (
    generate_3plus2_indexed_toolpath,
    generate_5axis_surface_toolpath,
    generate_5axis_swarf_toolpath,
    generate_millturn_baxis_feature_toolpath,
    generate_multichannel_pinch_turn_toolpath,
    generate_subspindle_transfer_toolpath,
)
from .hsm import (
    generate_3d_pencil_toolpath,
    generate_hsm_adaptive_pocket_toolpath,
    generate_plunge_roughing_toolpath,
    generate_rest_machining_toolpath,
    generate_trochoidal_slot_toolpath,
)
from .lead_in_out import apply_lead_in_out_from_params
from .milling import (
    generate_2d_contour_toolpath,
    generate_2d_pocket_toolpath,
    generate_3d_constant_scallop_toolpath,
    generate_3d_dropcutter_toolpath,
    generate_3d_waterline_toolpath,
    generate_curved_engraving_toolpath,
    generate_engraving_toolpath,
    generate_millturn_hex_toolpath,
)
from .specialty import Deburr3DConfig, generate_3d_deburr_chamfer_toolpath
from .turning import (
    generate_drill_toolpath,
    generate_face_toolpath,
    generate_id_bore_toolpath,
    generate_od_finish_toolpath,
    generate_od_groove_toolpath,
    generate_od_rough_toolpath,
    generate_od_thread_toolpath,
    generate_parting_toolpath,
    generate_radial_drill_toolpath,
    generate_tap_toolpath,
)


def calculate_operation(
    op: OperationSpec,
    setup: SetupSpec,
    project: ProjectSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
    machine_profile: Optional[MachineProfile] = None,
    apply_feed_opt: bool = True,
) -> OperationToolpath:
    """Compute CLData toolpath for a single CAM operation."""
    tool = project.get_tool(op.tool_id)
    tp = _calculate_operation_raw(
        op,
        setup,
        project,
        tool=tool,
        mesh=mesh,
        same_tool_as_prev=same_tool_as_prev,
        machine_profile=machine_profile,
    )
    if apply_feed_opt and project.feed_optimization.enabled:
        optimize_operation_feedrates(tp, tool, project.feed_optimization, setup=setup)
    tp = apply_lead_in_out_from_params(tp, op.params)
    return tp


def _calculate_operation_raw(
    op: OperationSpec,
    setup: SetupSpec,
    project: ProjectSpec,
    *,
    tool,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
    machine_profile: Optional[MachineProfile] = None,
) -> OperationToolpath:
    k = op.kind

    if k == OperationKind.LATHE_FACE:
        return generate_face_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.LATHE_OD_ROUGH:
        return generate_od_rough_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev, mesh=mesh)
    if k == OperationKind.LATHE_OD_FINISH:
        return generate_od_finish_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev, mesh=mesh)
    if k == OperationKind.LATHE_ID_BORE:
        return generate_id_bore_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.LATHE_OD_GROOVE:
        return generate_od_groove_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.LATHE_PARTING:
        return generate_parting_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.LATHE_OD_THREAD:
        return generate_od_thread_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.LATHE_DRILL:
        return generate_drill_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.LATHE_TAP:
        return generate_tap_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILLTURN_HEX_C_AXIS:
        return generate_millturn_hex_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILLTURN_ENGRAVE_C_AXIS:
        machine = machine_profile if machine_profile is not None else get_machine_profile(project.machine_key)
        return generate_engraving_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev, machine=machine)
    if k == OperationKind.MILL_CURVED_ENGRAVE:
        machine = machine_profile if machine_profile is not None else get_machine_profile(project.machine_key)
        return generate_curved_engraving_toolpath(
            op, setup, tool, machine=machine, mesh=mesh, same_tool_as_prev=same_tool_as_prev
        )
    if k == OperationKind.MILLTURN_RADIAL_DRILL:
        return generate_radial_drill_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILLTURN_BAXIS_FEATURE:
        machine = machine_profile if machine_profile is not None else get_machine_profile(project.machine_key)
        return generate_millturn_baxis_feature_toolpath(
            op, setup, tool, machine=machine, same_tool_as_prev=same_tool_as_prev
        )
    if k == OperationKind.MILL_2D_CONTOUR:
        return generate_2d_contour_toolpath(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_2D_POCKET:
        return generate_2d_pocket_toolpath(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_CHAMFER:
        return _generate_chamfer_operation(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_HSM_ADAPTIVE:
        return generate_hsm_adaptive_pocket_toolpath(
            op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev
        )
    if k == OperationKind.MILL_REST_MACHINING:
        return generate_rest_machining_toolpath(
            op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev
        )
    if k == OperationKind.MILL_PLUNGE_ROUGH:
        return generate_plunge_roughing_toolpath(
            op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev
        )
    if k == OperationKind.MILL_TROCHOIDAL_SLOT:
        return generate_trochoidal_slot_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_3D_PENCIL:
        return generate_3d_pencil_toolpath(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_3D_DROPCUTTER:
        return generate_3d_dropcutter_toolpath(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_3D_WATERLINE:
        return generate_3d_waterline_toolpath(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_3D_CONSTANT_SCALLOP:
        return generate_3d_constant_scallop_toolpath(op, setup, tool, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_3PLUS2_INDEXED:
        machine = machine_profile if machine_profile is not None else get_machine_profile(project.machine_key)
        return generate_3plus2_indexed_toolpath(op, setup, tool, machine=machine, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_5AXIS_SURFACE:
        machine = machine_profile if machine_profile is not None else get_machine_profile(project.machine_key)
        return generate_5axis_surface_toolpath(op, setup, tool, machine=machine, mesh=mesh, same_tool_as_prev=same_tool_as_prev)
    if k == OperationKind.MILL_5AXIS_SWARF:
        machine = machine_profile if machine_profile is not None else get_machine_profile(project.machine_key)
        return generate_5axis_swarf_toolpath(
            op, setup, tool, machine=machine, mesh=mesh, same_tool_as_prev=same_tool_as_prev
        )
    if k == OperationKind.LATHE_SUBSPINDLE_TRANSFER:
        return generate_subspindle_transfer_toolpath(op, setup, tool)
    if k == OperationKind.MULTICHANNEL_PINCH_TURN:
        return generate_multichannel_pinch_turn_toolpath(op, setup, tool, same_tool_as_prev=same_tool_as_prev)

    raise ValueError(f"Unsupported operation kind: {k}")


def _generate_chamfer_operation(
    op: OperationSpec,
    setup: SetupSpec,
    tool,
    mesh: Optional[trimesh.Trimesh] = None,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Adapter dispatching OperationKind.MILL_CHAMFER to 3D edge deburr/chamfer engine."""
    import math

    from opencam.models.cldata import MotionType, ToolpathBlock
    from opencam.models.tools import compute_cutting_conditions

    params = op.params or {}
    stock_top = float(setup.wcs.origin_z) + (float(setup.stock.height) if setup.stock.kind.value == "box" else 0.0)
    z_top = float(params.get("z_top", stock_top))
    z_safe = max(float(params.get("z_safe", z_top + 12.0)), stock_top + 10.0)
    chamfer_size = max(0.1, min(10.0, float(params.get("chamfer_size_mm", 0.8))))
    raw_xyz = params.get("edge_points_xyz")
    pts_xyz: list[tuple[float, float, float]] = []
    if isinstance(raw_xyz, list) and len(raw_xyz) >= 2:
        pts_xyz = [(float(p[0]), float(p[1]), float(p[2])) for p in raw_xyz if len(p) >= 3]
    if len(pts_xyz) < 2:
        raw_xy = params.get("contour") or params.get("boundary") or [(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)]
        pts_xyz = [(float(p[0]), float(p[1]), z_top) for p in raw_xy if len(p) >= 2]
        if len(pts_xyz) >= 3 and pts_xyz[0] != pts_xyz[-1]:
            pts_xyz.append(pts_xyz[0])
    if len(pts_xyz) < 2:
        pts_xyz = [(-10.0, 0.0, z_top), (10.0, 0.0, z_top)]

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    if "side_offset_sign" in params:
        side_sign = -1 if int(params["side_offset_sign"]) < 0 else 1
    else:
        side_sign = 1
        if mesh is not None and len(pts_xyz) >= 2:
            mid_i = len(pts_xyz) // 2
            p_prev = pts_xyz[max(0, mid_i - 1)]
            p_next = pts_xyz[min(len(pts_xyz) - 1, mid_i + 1 if mid_i == 0 else mid_i)]
            dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            ll = math.hypot(dx, dy)
            if ll > 1e-6:
                nx, ny = -dy / ll, dx / ll
                mx, my, mz = 0.5 * (p_prev[0] + p_next[0]), 0.5 * (p_prev[1] + p_next[1]), 0.5 * (p_prev[2] + p_next[2])
                probe_d = max(1.0, float(tool.diameter))
                probe_z = mz - max(0.3, min(1.0, chamfer_size))
                p_plus = [mx + nx * probe_d, my + ny * probe_d, probe_z]
                p_minus = [mx - nx * probe_d, my - ny * probe_d, probe_z]
                try:
                    in_flags = mesh.contains([p_plus, p_minus])
                    if bool(in_flags[0]) and not bool(in_flags[1]):
                        side_sign = -1
                    elif bool(in_flags[1]) and not bool(in_flags[0]):
                        side_sign = 1
                except Exception:
                    c_xy = mesh.centroid[:2]
                    d_plus = math.hypot(p_plus[0] - float(c_xy[0]), p_plus[1] - float(c_xy[1]))
                    d_minus = math.hypot(p_minus[0] - float(c_xy[0]), p_minus[1] - float(c_xy[1]))
                    side_sign = 1 if d_plus >= d_minus else -1

    # Ensure xy_off = 0.25 * cfg.tool_diameter_mm keeps cutter radius cleanly on the air side of the edge
    eff_chamfer_d = max(0.8, float(tool.diameter) * 2.2)
    cfg = Deburr3DConfig(
        chamfer_size_mm=chamfer_size,
        tool_diameter_mm=eff_chamfer_d,
        tool_tip_angle_deg=max(30.0, min(140.0, float(params.get("tool_tip_angle_deg", tool.tip_angle_deg or 90.0)))),
        z_safe=z_safe,
        feed_mm_min=max(20.0, float(cond.feed_per_min)),
        spindle_rpm=max(100, int(cond.rpm)),
        tool_number=int(tool.number),
        side_offset_sign=side_sign,
    )
    tp = generate_3d_deburr_chamfer_toolpath(pts_xyz, cfg, operation_id=op.id)
    tp.operation_name = op.name
    tp.operation_kind = op.kind.value
    tp.tool_id = tool.id
    tp.tool_offset = tool.offset
    tp.tool_comment = tool.comment or tool.name
    if same_tool_as_prev:
        tp.blocks = [b for b in tp.blocks if b.motion != MotionType.TOOL_CHANGE]
    tp.blocks.insert(0, ToolpathBlock(motion=MotionType.COMMENT, comment=op.name))
    tp.recompute_metrics()
    return tp


def calculate_setup(
    setup: SetupSpec,
    project: ProjectSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    machine_profile: Optional[MachineProfile] = None,
) -> SetupToolpath:
    """Compute CLData for all enabled operations in a setup."""
    ops_tp: list[OperationToolpath] = []
    prev_tool_id: Optional[str] = None
    enabled_ops_by_id: dict[str, OperationSpec] = {}
    last_mill_diam: Optional[float] = None
    for op in setup.operations:
        if not op.enabled:
            continue
        effective_op = op
        if op.kind == OperationKind.MILL_REST_MACHINING:
            cur_tool = project.get_tool(op.tool_id)
            src_id = op.params.get("source_op_id")
            inferred_prev_d: Optional[float] = None
            if src_id and src_id in enabled_ops_by_id:
                src_tool = project.get_tool(enabled_ops_by_id[src_id].tool_id)
                if src_tool.diameter > cur_tool.diameter + 0.1:
                    inferred_prev_d = float(src_tool.diameter)
            elif op.params.get("auto_prev_tool") and last_mill_diam is not None and last_mill_diam > cur_tool.diameter + 0.1:
                inferred_prev_d = last_mill_diam
            if inferred_prev_d is not None:
                merged_params = dict(op.params)
                merged_params["prev_tool_diameter"] = round(inferred_prev_d, 3)
                effective_op = op.model_copy(update={"params": merged_params})

        same_tool = prev_tool_id == effective_op.tool_id
        tp = calculate_operation(
            effective_op,
            setup,
            project,
            mesh=mesh,
            same_tool_as_prev=same_tool,
            machine_profile=machine_profile,
            apply_feed_opt=False,
        )
        ops_tp.append(tp)
        prev_tool_id = effective_op.tool_id
        enabled_ops_by_id[op.id] = op
        if op.kind.value.startswith("mill_") and op.kind != OperationKind.MILL_REST_MACHINING:
            try:
                t_obj = project.get_tool(op.tool_id)
                if t_obj.diameter > 0:
                    last_mill_diam = float(t_obj.diameter)
            except KeyError:
                pass
    stp = SetupToolpath(
        setup_id=setup.id,
        setup_name=setup.name,
        program_number=setup.program_number,
        operations=ops_tp,
    )
    if project.feed_optimization.enabled:
        optimize_setup_feedrates(stp, setup, project)
    return stp


def calculate_project(
    project: ProjectSpec,
    mesh: Optional[trimesh.Trimesh] = None,
    machine_profile: Optional[MachineProfile] = None,
) -> dict[str, SetupToolpath]:
    """Compute CLData for every setup in an OpenCAM project."""
    return {
        setup.id: calculate_setup(setup, project, mesh=mesh, machine_profile=machine_profile)
        for setup in project.setups
    }
