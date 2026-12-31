"""Milestone 54 (v0.9.3 PR #1) tests: 5X auto-tilt/rewind, G71 Type II/CYCLE95, boring bar clearance, hole caps, trim."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cad.step_doctor import apply_hole_caps_to_mesh, detect_and_cap_holes_step
from opencam.cam.five_axis import (
    ToolAxisOptimizationConfig,
    auto_tilt_and_rewind_5axis,
    check_tool_assembly_against_tridexel,
    insert_5axis_rewind_retract_moves,
)
from opencam.cam.shopfloor_edit import ToolpathTrimSpec, trim_toolpath_segments
from opencam.cam.turning import (
    analyze_od_profile_monotonicity,
    check_boring_bar_clearance,
    generate_id_bore_toolpath,
    generate_od_rough_toolpath,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors import get_postprocessor
from opencam.service import OpenCAMService


def _make_mill_setup() -> tuple[SetupSpec, ToolSpec]:
    tool = ToolSpec(
        id="t1_ball8",
        number=1,
        offset=1,
        name="Фреза шаровая D8",
        category=ToolCategory.BALLMILL,
        diameter=8.0,
        flute_length=18.0,
        overall_length=65.0,
    )
    setup = SetupSpec(
        id="setup_1",
        name="Установ 1",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=40.0, material="aluminum"),
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0),
    )
    return setup, tool


def _post_nc(stp: SetupToolpath, setup: SetupSpec, dialect: str, machine_key: str = "haas_sl30") -> str:
    pp = get_postprocessor(dialect)
    return pp.post_process(stp, get_machine_profile(machine_key), setup.wcs.code)


def test_5axis_rewind_and_retract_handles_c_limit_and_large_flip() -> None:
    machine = get_machine_profile("dmu50_5axis")
    machine = machine.model_copy(
        update={
            "axis_limits": machine.axis_limits.model_copy(
                update={"c_continuous": False, "a_min": -30.0, "a_max": 110.0}
            )
        }
    )
    op_tp = OperationToolpath(
        operation_id="op_5x",
        operation_name="5X Surface",
        operation_kind="surface_5axis",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RTCP_ON),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=45.0, a=10.0, c=170.0, tool_axis=(0.0, -0.17, 0.985)),
            ToolpathBlock(
                motion=MotionType.LINEAR, x=5.0, y=0.0, z=20.0, a=15.0, c=175.0, feed=500.0, tool_axis=(0.0, -0.25, 0.968)
            ),
            # Exceeds non-continuous C limit (+395 deg) -> must retract, wrap C to +35 deg, rotate, return
            ToolpathBlock(motion=MotionType.LINEAR, x=15.0, y=0.0, z=20.0, a=15.0, c=395.0, tool_axis=(0.1, 0.24, 0.965)),
            ToolpathBlock(motion=MotionType.RTCP_OFF),
        ],
    )
    out, events, inserted = insert_5axis_rewind_retract_moves(
        op_tp, machine, retract_distance_mm=15.0, clearance_z_mm=10.0, max_axis_jump_deg=90.0
    )
    assert events >= 1
    assert inserted >= 2
    comments = [b.comment or "" for b in out.blocks]
    assert any("5X REWIND RETRACT" in c for c in comments)
    assert any("5X REWIND ROTATE" in c for c in comments)
    c_vals = [b.c for b in out.blocks if b.c is not None]
    assert all(-360.0 <= c <= 360.0 for c in c_vals)


def test_5axis_auto_tilt_and_rewind_with_tridexel() -> None:
    setup, tool = _make_mill_setup()
    machine = get_machine_profile("dmu50_5axis")
    op_tp = OperationToolpath(
        operation_id="op_5x_td",
        operation_name="5X Tilt Rewind",
        operation_kind="surface_5axis",
        tool_id=tool.id,
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RTCP_ON),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=45.0, a=0.0, c=0.0, tool_axis=(0.0, 0.0, 1.0)),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=12.0, a=0.0, c=0.0, feed=600.0, tool_axis=(0.0, 0.0, 1.0)),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=12.0, a=10.0, c=15.0, tool_axis=(0.0, 0.17, 0.985)),
            ToolpathBlock(motion=MotionType.RTCP_OFF),
        ],
    )

    class _MockTriDexel:
        """Minimal TriDexelStock stub with a raised wall right where vertical holder descends."""

        def is_point_inside(self, x: float, y: float, z: float) -> bool:
            return (-6.0 <= x <= 6.0) and (y >= 4.0) and (20.0 <= z <= 70.0)

    td = _MockTriDexel()
    hit_before, pen = check_tool_assembly_against_tridexel((0.0, 0.0, 12.0), (0.0, 0.0, 1.0), tool, td)
    assert hit_before is True
    assert pen > 0.0

    opt_tp, rep = auto_tilt_and_rewind_5axis(
        op_tp,
        setup,
        tool,
        machine,
        tridexel_stock=td,
        config=ToolAxisOptimizationConfig(
            max_tilt_change_deg=50.0,
            safety_margin_mm=1.0,
            enable_rewind_retract=True,
        ),
    )
    assert rep.collision_fixes >= 1
    assert rep.blocks_adjusted >= 1
    cut_blk = next(b for b in opt_tp.blocks if b.motion == MotionType.LINEAR and b.x == 0.0)
    assert cut_blk.tool_axis is not None
    assert math.hypot(cut_blk.tool_axis[0], cut_blk.tool_axis[1]) > 0.05


def test_g71_type2_concave_pocket_and_sinumerik_cycle95() -> None:
    concave_profile = [
        (16.0, 0.0),
        (16.0, -8.0),
        (10.0, -24.0),  # accessible concave pocket ramp (~20.5 deg) for Type II VNMG insert
        (10.0, -32.0),
        (18.0, -40.0),
        (18.0, -48.0),
    ]
    mono = analyze_od_profile_monotonicity(concave_profile)
    assert mono["is_monotonic"] is False
    assert mono["cycle_type"] == "type2"
    assert mono["pocket_count"] == 1

    tool = ToolSpec(
        id="t_od",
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
        name="Lathe Setup",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=42.0, length=50.0, material="steel_45"),
    )
    op_type2 = OperationSpec(
        id="op_r2",
        name="OD Rough Type II",
        kind=OperationKind.LATHE_OD_ROUGH,
        tool_id=tool.id,
        params={
            "use_g71": True,
            "allow_concave_pockets": True,
            "profile": concave_profile,
            "depth_of_cut": 1.5,
            "allowance_x": 0.3,
            "allowance_z": 0.15,
        },
    )
    tp = generate_od_rough_toolpath(op_type2, setup, tool)
    rc_blk = next(b for b in tp.blocks if b.motion == MotionType.ROUGH_CYCLE)
    assert rc_blk.rough_cycle is not None
    assert rc_blk.rough_cycle.cycle_type == "type2"
    assert rc_blk.rough_cycle.has_undercut_pocket is True
    assert min(r for r, _ in rc_blk.rough_cycle.profile_points) <= 10.5

    stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=1001, operations=[tp])
    nc_fanuc = _post_nc(stp, setup, "fanuc", "fanuc_0itf_turnmill")
    assert "G71 TYPE II" in nc_fanuc
    n100_fanuc = next(ln for ln in nc_fanuc.splitlines() if ln.startswith("N100 "))
    assert "X" in n100_fanuc and "Z" in n100_fanuc

    nc_haas = _post_nc(stp, setup, "haas", "haas_sl30")
    n100_haas = next(ln for ln in nc_haas.splitlines() if ln.startswith("N100 "))
    assert "X" in n100_haas and "Z" in n100_haas

    nc_sin = _post_nc(stp, setup, "sinumerik", "sinumerik_840d_turnmill")
    assert 'CYCLE95("CONTOUR_OD_1"' in nc_sin

    # Backward compatibility: default Type I stays strictly X-only on N100
    op_type1 = op_type2.model_copy(
        update={"params": {"use_g71": True, "profile": concave_profile, "depth_of_cut": 1.5}}
    )
    tp1 = generate_od_rough_toolpath(op_type1, setup, tool)
    stp1 = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=1002, operations=[tp1])
    nc_t1 = _post_nc(stp1, setup, "haas", "haas_sl30")
    n100_t1 = next(ln for ln in nc_t1.splitlines() if ln.startswith("N100 "))
    assert "X" in n100_t1 and "Z" not in n100_t1


def test_boring_bar_clearance_detection_and_strict_mode() -> None:
    bar = ToolSpec(
        id="t_bore",
        number=2,
        offset=2,
        name="Расточной резец S12",
        category=ToolCategory.BORING,
        diameter=14.0,
        flute_length=65.0,
    )
    ok = check_boring_bar_clearance(
        bar, min_bore_diameter_mm=20.0, bore_depth_mm=30.0, shank_diameter_mm=12.0, overhang_mm=40.0
    )
    assert ok["safe"] is True
    assert ok["collision"] is False
    assert ok["radial_clearance_mm"] == pytest.approx(4.0)

    tight = check_boring_bar_clearance(
        bar, min_bore_diameter_mm=13.0, bore_depth_mm=30.0, shank_diameter_mm=12.0, overhang_mm=70.0
    )
    assert tight["safe"] is False
    assert tight["insufficient_clearance"] is True
    assert tight["chatter_critical"] is True
    assert any("BORING_BAR_EXCESSIVE_LD" in w for w in tight["warnings"])

    hit = check_boring_bar_clearance(bar, min_bore_diameter_mm=11.0, bore_depth_mm=25.0, shank_diameter_mm=12.0)
    assert hit["collision"] is True
    assert any("BORING_BAR_COLLISION" in w for w in hit["warnings"])

    setup = SetupSpec(
        id="s_bore",
        name="Bore",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=40.0, material="steel_45"),
    )
    op_warn = OperationSpec(
        id="op_b",
        name="ID Bore",
        kind=OperationKind.LATHE_ID_BORE,
        tool_id=bar.id,
        params={
            "pilot_diameter": 11.0,
            "target_diameter": 20.0,
            "z_end": -20.0,
            "boring_bar_shank_diameter_mm": 12.0,
        },
    )
    # P0-16: default strict_boring_clearance=True MUST reject shank D12 entering bore D11
    with pytest.raises(ValueError, match="BORING_BAR_COLLISION"):
        generate_id_bore_toolpath(op_warn, setup, bar)

    op_non_strict = op_warn.model_copy(update={"params": {**op_warn.params, "strict_boring_clearance": False}})
    tp_warn = generate_id_bore_toolpath(op_non_strict, setup, bar)
    assert any("BORING_BAR_COLLISION" in w for w in tp_warn.warnings)


def test_step_hole_cap_detection_and_mesh_overlay(tmp_path: Path) -> None:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    box = BRepPrimAPI_MakeBox(gp_Pnt(-25.0, -25.0, 0.0), 50.0, 50.0, 15.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 6.0, 17.0).Shape()
    plate = BRepAlgoAPI_Cut(box, hole).Shape()

    src_step = tmp_path / "plate_with_hole.step"
    capped_step = tmp_path / "plate_capped.step"
    w = STEPControl_Writer()
    w.Transfer(plate, STEPControl_AsIs)
    w.Write(str(src_step))

    res = detect_and_cap_holes_step(src_step, output_path=capped_step, cap_thickness_mm=0.5)
    assert res.holes_detected >= 1
    assert res.holes_capped >= 1
    assert capped_step.exists() and capped_step.stat().st_size > 100
    assert abs(res.caps[0].diameter_mm - 12.0) < 0.2
    assert res.caps[0].kind == "through"

    hollow = trimesh.creation.box(
        extents=[50.0, 50.0, 15.0],
        transform=trimesh.transformations.translation_matrix([0, 0, 7.5]),
    )
    capped_mesh = apply_hole_caps_to_mesh(hollow, res.caps)
    assert len(capped_mesh.faces) > len(hollow.faces)
    # Verify cap disc triangles cover the hole center near z_top using native triangle containment / BVH
    cap_tris = capped_mesh.triangles[len(hollow.faces) :]
    assert float(cap_tris[:, :, 2].max()) >= 14.9
    dist_xy = np.hypot(cap_tris[:, :, 0], cap_tris[:, :, 1])
    assert float(dist_xy.min()) < 1.0
    assert abs(float(dist_xy.max()) - 6.0) < 0.2


def test_trim_toolpath_segments_indices_box_and_safety() -> None:
    op_tp = OperationToolpath(
        operation_id="op_trim",
        operation_name="Contour",
        operation_kind="contour_2d",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-5.0, feed=400.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, z=-5.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=0.0, z=-5.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=60.0, y=0.0, z=-5.0),
            ToolpathBlock(motion=MotionType.RAPID, x=60.0, y=0.0, z=25.0),
        ],
    )
    op_tp.recompute_metrics()

    trimmed, stats = trim_toolpath_segments(
        op_tp,
        ToolpathTrimSpec(mode="indices", block_indices=[3, 4], face_indices=[2], edge_indices=[5], reconnect_rapid=True),
        fallback_safe_z=30.0,
    )
    assert stats["removed_blocks"] == 2
    assert stats["retract_bridges_inserted"] == 1
    assert stats["cutting_length_after_mm"] < stats["cutting_length_before_mm"]
    assert any(b.motion == MotionType.TOOL_CHANGE for b in trimmed.blocks)
    assert any("TRIM RETRACT" in (b.comment or "") for b in trimmed.blocks)

    trimmed_box, stats_box = trim_toolpath_segments(
        op_tp,
        ToolpathTrimSpec(mode="box", box_min=(15.0, -5.0, -10.0), box_max=(45.0, 5.0, 0.0), reconnect_rapid=True),
    )
    assert stats_box["removed_blocks"] >= 2
    assert len(trimmed_box.blocks) > 0

    with pytest.raises(Exception):
        ToolpathTrimSpec(mode="box", box_min=(float("nan"), 0.0, 0.0), box_max=(10.0, 10.0, 10.0))


def test_rest_and_mcp_parity_for_m54_endpoints(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    svc = OpenCAMService(workspace_dir=tmp_path)
    mcp = OpenCAMMCPServer(svc)

    r_bb = client.post(
        "/api/cam/boring-bar-check",
        json={"min_bore_diameter_mm": 22.0, "bore_depth_mm": 28.0, "shank_diameter_mm": 12.0, "overhang_mm": 38.0},
    )
    assert r_bb.status_code == 200
    assert r_bb.json()["safe"] is True
    m_bb = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cam_boring_bar_check",
                "arguments": {"min_bore_diameter_mm": 22.0, "bore_depth_mm": 28.0, "shank_diameter_mm": 12.0},
            },
        }
    )
    assert m_bb is not None and not m_bb["result"].get("isError", False)

    r_tut = client.post("/api/tutorials/t03_mill_3plus2_indexed/run", json={})
    assert r_tut.status_code == 200
    pid = r_tut.json()["project_id"]
    proj = client.get(f"/api/projects/{pid}").json()
    sid = proj["setups"][0]["id"]
    op_id = proj["setups"][0]["operations"][0]["id"]
    r_trim = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations/{op_id}/trim-segments",
        json={"mode": "indices", "block_indices": [3, 4], "reconnect_rapid": True},
    )
    assert r_trim.status_code == 200
    assert r_trim.json()["removed_blocks"] >= 0

    r_rw = client.post(
        "/api/cam/5axis-tilt-rewind",
        json={"project_id": pid, "setup_id": sid, "operation_id": op_id, "enable_rewind_retract": True},
    )
    assert r_rw.status_code == 200
    assert "rewind_events" in r_rw.json()["report"]


def test_3plus2_tilted_plane_separates_z_safe_and_lateral_rapid(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("multi_face_prism")
    plan = svc.plan_operations(gen.part_id, machine_key="dmu50_5axis", postprocessor="fanuc")
    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor="fanuc")
    lines = gc.setups[0].gcode.splitlines()
    # Immediately after G53.1 (tilted plane activation), the first G00 must retract Z-only before X/Y rapid
    g53_hits = [i for i, ln in enumerate(lines) if ln.strip().startswith("G53.1")]
    assert g53_hits, "Expected G53.1 tilted plane block in multi_face_prism Fanuc output"
    for idx in g53_hits:
        nxt = next((lines[j].strip() for j in range(idx + 1, min(idx + 4, len(lines))) if lines[j].strip()), "")
        assert nxt.startswith("G00 Z") and "X" not in nxt and "Y" not in nxt, f"Unsafe diagonal rapid after G53.1: {nxt}"

