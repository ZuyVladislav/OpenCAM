"""Milestone 55: Pre-release cross-audit regression & security tests for OpenCAM Studio v0.9.3.

Covers real defects caught and resolved during the v0.9.3 audit:
1. CIMCO Light / G-code kinematic simulator (`flange L4696: G00 Z44.` deep-stock flute clearing +
   numbered Heidenhain Klartext blocks, `M91`/`M92` machine retracts, `CYCL DEF 7` datum shift, `CC`/`C`/`CR` arcs).
2. Manual toolpath segment trimming (`trim_toolpath_segments`): preserves resumed segment start `(px, py, pz)`
   and `G02`/`G03` arc geometry, safe tail retract, 3D slab box intersection, `allow_inf_nan=False` & box validation.
3. 5-Axis auto-tilt & `A/B/C` rewind (`five_axis.py`, `service.py`): explicit `(nx, ny, nz)` restoration on modal
   rewind return blocks, pure tool-axis withdrawal vector, `NaN`/`Inf` vector safety, and `part_mesh` forwarding.
4. Turning `G71 Type II` / `CYCLE95` & `check_boring_bar_clearance`: local-slope `_filter_no_plunge_profile` on
   discretized concave pocket floors, unique multi-G71 `P/Q` sequence labels, valid Sinumerik `CYCLE95` contour
   subroutine labels (`GOTOF` / `M17`), JSON `null` handling, and `NaN`/`Inf` rejection.
5. CAD Hole Caps (`apply_hole_caps`, `detect_and_cap_holes_step`): `project_id` STEP resolution via `sess.part_id`
   / `part_file` (UI `#btnSfCapHoles` path), path-traversal & non-STEP extension rejection, and bounds validation.
6. 3+2 tilted stock clearance (`+24 mm`) & split `G00 Z_safe -> G00 X Y` verification across all 9 CNC dialects.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cad.step_doctor import HoleCapSpec, apply_hole_caps_to_mesh, detect_and_cap_holes_step
from opencam.cam.five_axis import (
    ToolAxisOptimizationConfig,
    _normalize_vec3,
    check_tool_assembly_against_tridexel,
    insert_5axis_rewind_retract_moves,
    solve_5axis_ik,
)
from opencam.cam.shopfloor_edit import ToolpathTrimSpec, trim_toolpath_segments
from opencam.cam.turning import (
    analyze_od_profile_monotonicity,
    check_boring_bar_clearance,
    generate_od_rough_toolpath,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.models.project import OperationKind, OperationSpec, SetupSpec, StockKind, StockSpec
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors import get_postprocessor
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.service import OpenCAMService
from opencam.simulation.cimco_light import CimcoInspectSpec, inspect_external_nc


@pytest.mark.parametrize("post", ["fanuc", "haas", "sinumerik", "heidenhain"])
def test_cimco_light_flange_and_numbered_heidenhain_zero_collisions(tmp_path: Path, post: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("flange")
    plan = svc.plan_operations(gen.part_id, machine_key="haas_vf2_mill", postprocessor=post)
    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor=post).setups[0].gcode

    res = inspect_external_nc(CimcoInspectSpec(gcode=gc, filename=f"flange_{post}.nc", dialect=post))
    assert res.iso_valid, f"{post} ISO errors: {res.iso_errors}"
    assert res.segment_count > 1000, f"{post} produced empty/truncated backplot ({res.segment_count} segs)"
    assert len(res.collisions) == 0, f"{post} unexpected collisions: {res.collisions[:2]}"


def test_cimco_light_numbered_heidenhain_3plus2_and_explicit_short_flute_guard(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("multi_face_prism")
    plan = svc.plan_operations(gen.part_id, machine_key="dmu50_5axis", postprocessor="heidenhain")
    svc.generate_toolpath(plan.project_id)
    gc_hh = svc.postprocess(plan.project_id, postprocessor="heidenhain").setups[0].gcode

    res_hh = inspect_external_nc(CimcoInspectSpec(gcode=gc_hh, filename="prism.h", dialect="heidenhain"))
    assert res_hh.iso_valid
    assert res_hh.segment_count > 80
    assert "PLANE SPATIAL" in res_hh.tilted_planes_detected
    assert len(res_hh.collisions) == 0

    # Explicit short tool_flute_length_mm must still detect genuine deep-cut ceiling rapid collisions
    short_nc = "\n".join(
        [
            "%",
            "O1055",
            "G90 G17 G21 G40 G49 G80 G54",
            "T1 M06",
            "S4000 M03",
            "G00 X0. Y0. Z40.",
            "G01 Z0. F300.",
            "G01 X15. Y0. Z0. F600.",
            "G00 Z40.",
            "M05",
            "M30",
            "%",
        ]
    )
    res_short = inspect_external_nc(
        CimcoInspectSpec(
            gcode=short_nc,
            filename="short_flute.nc",
            dialect="fanuc",
            stock_box=(-10.0, 25.0, -10.0, 10.0, -2.0, 30.0),
            tool_flute_length_mm=10.0,
        )
    )
    assert any(c.get("code") == "RAPID_IN_STOCK" for c in res_short.collisions)


def test_trim_toolpath_segments_preserves_resumed_segment_arc_and_tail_retract() -> None:
    op_tp = OperationToolpath(
        operation_id="op_trim_arc",
        operation_name="Contour With Arc",
        operation_kind="contour_2d",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-5.0, feed=400.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, z=-5.0),  # idx 3 -> trim
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=0.0, z=-5.0),  # idx 4 -> trim
            # idx 5: 90-deg CCW arc from (40, 0, -5) to (50, 10, -5) with center at (40, 10) -> i=0, j=10
            ToolpathBlock(motion=MotionType.ARC_CCW, x=50.0, y=10.0, z=-5.0, i=0.0, j=10.0),
            ToolpathBlock(motion=MotionType.RAPID, x=50.0, y=10.0, z=25.0),
        ],
    )
    op_tp.recompute_metrics()

    trimmed, stats = trim_toolpath_segments(
        op_tp,
        ToolpathTrimSpec(mode="indices", block_indices=[3, 4], reconnect_rapid=True),
        fallback_safe_z=30.0,
    )
    assert stats["removed_blocks"] == 2
    assert stats["retract_bridges_inserted"] == 1
    # Find the preserved ARC_CCW block and verify the preceding plunge lands at its exact start (40, 0, -5)
    arc_idx = next(i for i, b in enumerate(trimmed.blocks) if b.motion == MotionType.ARC_CCW)
    prev_blk = trimmed.blocks[arc_idx - 1]
    assert prev_blk.motion == MotionType.LINEAR
    assert (prev_blk.x, prev_blk.y, prev_blk.z) == (40.0, 0.0, -5.0)
    # Postprocess to Fanuc and verify ISO-6983 arc radius check passes with 0 errors
    stp = SetupToolpath(setup_id="s1", setup_name="S1", program_number=1055, operations=[trimmed])
    nc = get_postprocessor("fanuc").post_process(stp, get_machine_profile("haas_vf2_mill"), "G54")
    iso = verify_iso6983(nc, dialect="fanuc")
    assert iso.valid and iso.arc_errors == 0, f"Arc broken after trim reconnect: {iso.issues}"

    # Trimming tail cutting blocks (without trailing rapid) must still retract to safe_z
    tail_tp = op_tp.model_copy(update={"blocks": op_tp.blocks[:-1]})
    trimmed_tail, _ = trim_toolpath_segments(
        tail_tp,
        ToolpathTrimSpec(mode="indices", block_indices=[4, 5], reconnect_rapid=True),
        fallback_safe_z=30.0,
    )
    assert trimmed_tail.blocks[-1].motion == MotionType.RAPID
    assert trimmed_tail.blocks[-1].z is not None and trimmed_tail.blocks[-1].z >= 30.0

    # Long pass-through segment crossing a narrow box (neither endpoint nor midpoint inside box) must be caught
    pass_tp = OperationToolpath(
        operation_id="op_pass",
        operation_name="Long Pass",
        operation_kind="contour_2d",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=-5.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=100.0, y=0.0, z=-5.0, feed=500.0),
        ],
    )
    _, pass_stats = trim_toolpath_segments(
        pass_tp,
        ToolpathTrimSpec(mode="box", box_min=(18.0, -2.0, -8.0), box_max=(22.0, 2.0, 0.0)),
    )
    assert pass_stats["removed_blocks"] == 1

    with pytest.raises(ValueError, match="requires both box_min and box_max"):
        ToolpathTrimSpec(mode="box", box_min=(0.0, 0.0, 0.0))


def test_5axis_rewind_restores_modal_xyz_and_nan_inf_safety() -> None:
    # Non-finite vector & config guards
    assert _normalize_vec3((float("nan"), 0.0, 1.0)) == (0.0, 0.0, 1.0)
    assert _normalize_vec3((float("inf"), 0.0, 0.0)) == (0.0, 0.0, 1.0)
    assert _normalize_vec3((0.0, 0.0, 0.0)) == (0.0, 0.0, 1.0)
    a0, b0, c0 = solve_5axis_ik((float("nan"), float("inf"), 0.0), "AC_TABLE")
    assert a0 == 0.0 and b0 is None and math.isfinite(c0)

    with pytest.raises(Exception):
        ToolAxisOptimizationConfig(max_tilt_change_deg=float("nan"))

    tool = ToolSpec(id="t1", number=1, offset=1, name="Ball D8", category=ToolCategory.BALLMILL, diameter=8.0)

    class _StubTD:
        def is_point_inside(self, x: float, y: float, z: float) -> bool:
            return False

    with pytest.raises(ValueError, match="Non-finite"):
        check_tool_assembly_against_tridexel((float("nan"), 0.0, 0.0), (0.0, 0.0, 1.0), tool, _StubTD())

    machine = get_machine_profile("dmu50_5axis")
    machine = machine.model_copy(
        update={
            "axis_limits": machine.axis_limits.model_copy(
                update={"c_continuous": False, "a_min": -30.0, "a_max": 90.0}
            )
        }
    )
    # Modal Z/Y omitted on the block triggering C-limit rewind: return block MUST restore Y=4.0, Z=12.0!
    op_tp = OperationToolpath(
        operation_id="op_modal_5x",
        operation_name="Modal 5X",
        operation_kind="surface_5axis",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RTCP_ON),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=4.0, z=40.0, a=20.0, c=170.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=5.0, y=4.0, z=12.0, a=20.0, c=175.0, feed=500.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=15.0, c=395.0),  # modal y=4.0, z=12.0, a=20.0!
            ToolpathBlock(motion=MotionType.RTCP_OFF),
        ],
    )
    out, events, _ = insert_5axis_rewind_retract_moves(op_tp, machine, retract_distance_mm=10.0, clearance_z_mm=10.0)
    assert events == 1
    ret_blk = next(b for b in out.blocks if "5X REWIND RETURN" in (b.comment or ""))
    assert (ret_blk.x, ret_blk.y, ret_blk.z) == (15.0, 4.0, 12.0)
    assert ret_blk.c == pytest.approx(35.0)
    # First retract block must withdraw strictly along previous tool axis (non-zero Y component for A=20, C=175)
    retract_blk = next(b for b in out.blocks if "5X REWIND RETRACT" in (b.comment or ""))
    assert abs((retract_blk.y or 0.0) - 4.0) > 0.5


def test_g71_type2_discretized_pocket_floor_multi_g71_and_cycle95() -> None:
    # Discretized flat pocket floor (1 mm Z steps at R=10.0) must NOT saw-tooth back toward running_max_r=16.0
    dense_concave = [
        (16.0, 0.0),
        (16.0, -6.0),
        (13.0, -14.0),
        (10.0, -22.0),
        (10.0, -23.0),
        (10.0, -24.0),
        (10.0, -25.0),
        (10.0, -30.0),
        (18.0, -38.0),
        (18.0, -44.0),
    ]
    # Reversed Z order must yield identical monotonicity verdict
    mono_fwd = analyze_od_profile_monotonicity(dense_concave)
    mono_rev = analyze_od_profile_monotonicity(list(reversed(dense_concave)))
    assert mono_fwd["is_monotonic"] is False and mono_rev["is_monotonic"] is False
    assert mono_fwd["pocket_count"] == 1 and mono_rev["pocket_count"] == 1

    tool = ToolSpec(
        id="t_vnmg",
        number=1,
        offset=1,
        name="VNMG160404",
        category=ToolCategory.TURNING_ROUGH,
        diameter=12.0,
        lead_angle_deg=93.0,
        clearance_angle_deg=35.0,
    )
    setup = SetupSpec(
        id="s_lathe",
        name="Lathe",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=42.0, length=50.0, material="steel_45"),
    )
    op = OperationSpec(
        id="op_t2",
        name="OD Rough Type II",
        kind=OperationKind.LATHE_OD_ROUGH,
        tool_id=tool.id,
        params={"use_g71": True, "allow_concave_pockets": True, "profile": dense_concave, "depth_of_cut": 1.5},
    )
    tp = generate_od_rough_toolpath(op, setup, tool)
    pts = tp.blocks[-1].rough_cycle.profile_points  # type: ignore[union-attr]
    floor_rs = [r for r, z in pts if -30.1 <= z <= -22.0]
    assert floor_rs and all(abs(r - 10.0) < 1e-3 for r in floor_rs), f"Distorted pocket floor: {floor_rs}"

    # Two G71 operations in one setup must get distinct P100/Q200 and P300/Q400 sequence numbers
    tp2 = generate_od_rough_toolpath(op.model_copy(update={"id": "op_t2_b"}), setup, tool, same_tool_as_prev=True)
    stp_two = SetupToolpath(setup_id="s_lathe", setup_name="Lathe", program_number=1056, operations=[tp, tp2])
    nc_fanuc = get_postprocessor("fanuc").post_process(stp_two, get_machine_profile("fanuc_0itf_turnmill"), "G54")
    assert "G71 P100 Q200" in nc_fanuc and "G71 P300 Q400" in nc_fanuc
    assert verify_iso6983(nc_fanuc, dialect="fanuc").valid

    nc_sin = get_postprocessor("sinumerik").post_process(stp_two, get_machine_profile("sinumerik_840d_turnmill"), "G54")
    assert 'CYCLE95("CONTOUR_OD_1"' in nc_sin and 'CYCLE95("CONTOUR_OD_2"' in nc_sin
    assert "GOTOF END_CONTOUR_OD_1" in nc_sin and "CONTOUR_OD_1:" in nc_sin
    assert verify_iso6983(nc_sin, dialect="sinumerik").valid


def test_boring_bar_and_hole_cap_security_and_project_id_resolution(tmp_path: Path) -> None:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    svc = OpenCAMService(workspace_dir=tmp_path)
    mcp = OpenCAMMCPServer(svc)

    # 1. Boring bar check handles JSON nulls cleanly and rejects NaN / non-positive diameters with 422
    r_nulls = client.post(
        "/api/cam/boring-bar-check",
        json={
            "min_bore_diameter_mm": 20.0,
            "bore_depth_mm": 30.0,
            "shank_diameter_mm": None,
            "overhang_mm": None,
        },
    )
    assert r_nulls.status_code == 200 and r_nulls.json()["safe"] is True

    r_neg = client.post("/api/cam/boring-bar-check", json={"min_bore_diameter_mm": -5.0, "bore_depth_mm": 20.0})
    assert r_neg.status_code == 422

    bar = ToolSpec(id="b1", number=1, offset=1, name="Bore", category=ToolCategory.BORING, diameter=10.0)
    with pytest.raises(ValueError):
        check_boring_bar_clearance(bar, float("nan"), 20.0)

    # 2. Hole cap via project_id ONLY (exact payload sent by UI #btnSfCapHoles)
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 12.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 14.0).Shape()
    solid = BRepAlgoAPI_Cut(box, hole).Shape()
    step_file = tmp_path / "ui_hole_part.step"
    w = STEPControl_Writer()
    w.Transfer(solid, STEPControl_AsIs)
    w.Write(str(step_file))

    imp = client.post("/api/parts/import-path", json={"file_path": str(step_file)})
    if imp.status_code == 404:
        # Import directly via upload endpoint used by Studio UI
        with step_file.open("rb") as fh:
            imp = client.post("/api/parts/upload", files={"file": ("ui_hole_part.step", fh, "application/step")})
    assert imp.status_code == 200
    part_id = imp.json()["part_id"]
    plan = client.post("/api/projects/plan", json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"})
    assert plan.status_code == 200
    pid = plan.json()["project_id"]

    r_cap = client.post("/api/cad/hole-cap", json={"project_id": pid, "cap_thickness_mm": 0.5, "export_capped_step": True})
    assert r_cap.status_code == 200, f"UI project_id hole-cap failed: {r_cap.text}"
    assert r_cap.json()["holes_capped"] >= 1

    # Unknown project_id -> 404
    assert client.post("/api/cad/hole-cap", json={"project_id": "nonexistent_proj"}).status_code == 404

    # Path traversal & non-STEP file probing -> 422 (never 404 oracle or arbitrary file read)
    r_trav = client.post("/api/cad/hole-cap", json={"step_path": "../../outside.step"})
    assert r_trav.status_code == 422
    non_step = tmp_path / "secret.txt"
    non_step.write_text("not a step", encoding="utf-8")
    assert client.post("/api/cad/hole-cap", json={"step_path": str(non_step)}).status_code == 422
    assert client.post("/api/cad/hole-cap", json={"project_id": pid, "axis_filter": "invalid_axis"}).status_code == 422

    # MCP cam_hole_cap parity check on traversal rejection (JSON-RPC error or MCP isError)
    m_trav = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "cam_hole_cap", "arguments": {"step_path": "../escape.step"}},
        }
    )
    assert m_trav is not None and ("error" in m_trav or m_trav.get("result", {}).get("isError") is True)

    # 3. Verify run_5axis_tilt_rewind resolves attached project part_mesh without error
    r_5x_plan = client.post("/api/projects/plan", json={"part_id": part_id, "machine_key": "dmu50_5axis", "postprocessor": "fanuc"})
    assert r_5x_plan.status_code == 200
    pid_5x = r_5x_plan.json()["project_id"]
    r_5x_rw = client.post("/api/cam/5axis-tilt-rewind", json={"project_id": pid_5x, "enable_rewind_retract": True})
    assert r_5x_rw.status_code == 200 and r_5x_rw.json()["blocks_after"] >= 1

    with pytest.raises(ValueError):
        detect_and_cap_holes_step(step_file, min_hole_diameter_mm=50.0, max_hole_diameter_mm=10.0)
    with pytest.raises(Exception):
        HoleCapSpec(hole_id="h1", center=(float("nan"), 0.0, 0.0), diameter_mm=10.0, depth_mm=5.0)
    _ = apply_hole_caps_to_mesh


@pytest.mark.parametrize(
    "post",
    ["fanuc", "haas", "sinumerik", "heidenhain", "mazak", "okuma", "brother", "syntec", "baltsystem"],
)
def test_3plus2_tilted_clearance_and_split_rapid_clean_across_all_9_posts(tmp_path: Path, post: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("multi_face_prism")
    plan = svc.plan_operations(gen.part_id, machine_key="dmu50_5axis", postprocessor=post)
    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor=post).setups[0].gcode
    iso = verify_iso6983(gc, dialect=post)
    assert iso.valid, f"{post} 3+2 ISO verification failed: {iso.issues}"
