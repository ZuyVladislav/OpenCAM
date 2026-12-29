"""Milestone 40 tests for smart 3+2 replanning and unified material removal metrics."""
from __future__ import annotations

from pathlib import Path

import pytest

from opencam.models.project import OperationKind, OperationSpec
from opencam.service import OpenCAMService, _filter_unsafe_3plus2_operations

try:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    HAS_OCP = True
except Exception:
    HAS_OCP = False


def _save_step(shape, path: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    writer.Write(str(path))
    return path


@pytest.mark.skipif(not HAS_OCP, reason="OCP not available")
def test_smart_3plus2_replan_auto_saves_overhang_face_via_clipper_inset(tmp_path: Path) -> None:
    """Automatic 5-axis planning replans an obstructed 3+2 face with Clipper2 inset + smaller tool instead of dropping."""
    base = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 15.0).Shape()
    wall = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 15.0), 10.0, 40.0, 30.0).Shape()
    part = BRepAlgoAPI_Fuse(base, wall).Shape()
    step_path = _save_step(part, tmp_path / "l_overhang.step")

    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    up = svc.import_part(step_path)
    plan_resp = svc.plan_operations(part_id=up.part_id, machine_key="dmu50_5axis")
    proj_id = plan_resp.project_id
    proj = svc._projects[proj_id].project

    stats = proj.metadata.get("replan_3plus2", {})
    assert stats.get("total_3plus2", 0) >= 1
    assert stats.get("dropped_unreachable", 0) == 0, f"Expected smart replan, got: {stats}"
    replanned_ops = [
        op
        for op in proj.setups[0].operations
        if op.kind == OperationKind.MILL_3PLUS2_INDEXED and op.params.get("replan_strategy")
    ]
    assert len(replanned_ops) >= 1
    assert replanned_ops[0].params["replan_strategy"] in {
        "smaller_tool",
        "clipper_inset",
        "extended_reach",
        "tilted_angle",
    }

    # Full toolpath generation + 3D simulation must stay strictly collision-free and gouge-free
    svc.generate_toolpath(proj_id)
    sim_resp = svc.simulate(proj_id)
    assert sim_resp.all_collision_free, f"Collisions after smart replan: {sim_resp.setups[0].collisions}"
    s0 = sim_resp.setups[0]
    assert s0.volume_removed_pct == round(s0.removal_percent, 2)
    assert s0.max_gouge_mm is None or s0.max_gouge_mm <= 0.01


@pytest.mark.skipif(not HAS_OCP, reason="OCP not available")
def test_smart_3plus2_replan_smaller_tool_clears_narrow_wall(tmp_path: Path) -> None:
    """When a large D16 cutter grazes an adjacent wall on a 3+2 shelf, Strategy 1 selects a smaller cutter."""
    base = BRepPrimAPI_MakeBox(gp_Pnt(-25.0, -25.0, 0.0), 50.0, 50.0, 12.0).Shape()
    wall = BRepPrimAPI_MakeBox(gp_Pnt(-25.0, -25.0, 12.0), 8.0, 50.0, 10.0).Shape()
    part = BRepAlgoAPI_Fuse(base, wall).Shape()
    step_path = _save_step(part, tmp_path / "narrow_wall.step")

    svc = OpenCAMService(workspace_dir=tmp_path / "ws_small")
    up = svc.import_part(step_path)
    plan_resp = svc.plan_operations(part_id=up.part_id, machine_key="dmu50_5axis")
    proj_id = plan_resp.project_id
    proj = svc._projects[proj_id].project
    loaded = svc._parts[up.part_id].loaded
    mach = svc._resolve_machine("dmu50_5axis")

    big_tool = proj.tools[0].model_copy(
        update={"id": "T_BIG16", "number": 9, "offset": 9, "name": "Endmill D16", "diameter": 16.0, "flute_length": 30.0}
    )
    proj.tools.append(big_tool)
    # Wall ends at X = -17. Contour starts at X = -11 (6 mm from wall): D16 (R=8) hits wall, D10/D8 (R<=5) clears!
    op = OperationSpec(
        id="op_narrow_shelf",
        name="3+2 Shelf Close To Wall",
        kind=OperationKind.MILL_3PLUS2_INDEXED,
        tool_id="T_BIG16",
        params={
            "feature_type": "contour",
            "plane_origin": [4.0, 0.0, 12.0],
            "plane_normal": [0.0, 0.0, 1.0],
            "contour": [[-15.0, -18.0], [18.0, -18.0], [18.0, 18.0], [-15.0, 18.0]],
            "z_top": 3.0,
            "z_bottom": 0.0,
            "z_safe": 35.0,
        },
    )
    proj.setups[0].operations = [op]
    _filter_unsafe_3plus2_operations(proj, loaded, mach)

    stats = proj.metadata.get("replan_3plus2", {})
    assert len(proj.setups[0].operations) == 1, f"Expected smaller_tool replan: {stats}"
    kept = proj.setups[0].operations[0]
    assert kept.params.get("replan_strategy") in {"smaller_tool", "clipper_inset"}
    assert proj.get_tool(kept.tool_id).diameter < 16.0 or kept.params.get("replan_strategy") == "clipper_inset"

    svc.generate_toolpath(proj_id)
    sim_resp = svc.simulate(proj_id)
    assert sim_resp.all_collision_free
    assert sim_resp.setups[0].max_gouge_mm is None or sim_resp.setups[0].max_gouge_mm <= 0.01


def test_simulation_result_exposes_unified_removal_metrics(tmp_path: Path) -> None:
    """Both SimulationResult and SimulateSetupSummary expose volume_removed_pct, in_tolerance_pct, max_rest_mm."""
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_metrics")
    demo = svc.generate_reference_part(family="multi_face_prism")
    plan_resp = svc.plan_operations(part_id=demo.part_id, machine_key="dmu50_5axis")
    svc.generate_toolpath(plan_resp.project_id)
    sim_resp = svc.simulate(plan_resp.project_id)

    assert sim_resp.all_collision_free
    assert len(sim_resp.setups) >= 1
    s0 = sim_resp.setups[0]
    assert s0.volume_removed_pct is not None
    assert s0.volume_removed_pct == round(s0.removal_percent, 2)
    assert s0.in_tolerance_pct == s0.in_tolerance_percent
    assert s0.max_rest_mm is not None and s0.max_rest_mm >= 0.0

    payload = svc.get_simulation_payload(plan_resp.project_id, s0.setup_id)
    dumped = payload.model_dump()
    assert dumped["volume_removed_pct"] == round(payload.removal_percent, 2)
    assert dumped["in_tolerance_pct"] == (payload.deviation_map.in_tolerance_percent if payload.deviation_map else None)
    assert dumped["max_rest_mm"] == (payload.deviation_map.max_rest_mm if payload.deviation_map else None)
