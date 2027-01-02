"""Milestone v2.4 verification suite:
1. Multi-Part Nesting & Multi-WCS Fixture Plate (grid & compact_2d mixed-rotation packing,
   clearance/utilization invariants, single_wcs affine XY+I/J transform, multi_wcs G54..G59 + G54.1 P1..P24,
   Tool-Change Consolidation, z_safe retracts, verify_gcode & backplot_gcode, REST API).
2. Machining Knowledge Base / Reusable Process Templates (ProcessTemplateSpec, templates.json persistence,
   3 built-in industrial templates, save-from-project, apply-to-project with automatic Kienzle recalculation
   across materials, DELETE, REST API).
3. v2.3 Edge-Case Hardening & Economics UI (concave vs convex arc feed compensation under G41/G42,
   modal Fanuc Type A G92 threading passes & G00/G01 cancel, configurable G52 reset on G54..G59/G54.1 change,
   currency selector & Setup Sheet A4 portrait wiring).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import (
    FeedOptimizerConfig,
    NestingConfig,
    compute_nesting_placements,
    optimize_operation_feedrates,
)
from opencam.models import (
    MotionType,
    OperationToolpath,
    ProcessTemplateSpec,
    ToolCategory,
    ToolpathBlock,
    ToolSpec,
    UserLibraryStore,
)
from opencam.service import OpenCAMService
from opencam.simulation import backplot_gcode


# ---------------------------------------------------------------------------
# 1. Multi-Part Nesting & Multi-WCS Fixture Plate
# ---------------------------------------------------------------------------
def test_nesting_grid_and_compact_2d_mixed_rotation_invariants() -> None:
    """compact_2d mixed-rotation packing places strictly more parts than uniform grid when residual strip fits."""
    # Part 120x70 mm on 310x210 mm sheet (margins 10 => usable 290x190, clearance 10):
    # - Grid 0 deg: cols = floor((290+10)/130)=2, rows = floor((190+10)/80)=2 => 4 parts (occupies 250x150)
    # - Grid 90 deg (70x120): cols = floor(300/80)=3, rows = floor(200/130)=1 => 3 parts
    # - compact_2d: 1 col of 0-deg (2 parts: 120x150) + 2 cols of 90-deg (140x120) or 2x2 grid + strip =>
    #   wait: usable 290x190 => 1 col of 0-deg uses X=120, rem X = 290-120-10 = 160 => 2 cols of 70 (150 <= 160)!
    #   Wait: 2+2 = 4. Try sheet 340x210 (usable 320x190):
    #   Grid 0 deg: floor(330/130)=2, rows=2 => 4 parts (uses X=250). Rem X = 320-250-10 = 60 (<70).
    #   Sheet 355x210 (usable 335x190):
    #   Grid 0 deg: floor(345/130)=2, rows=2 => 4 parts (uses X=250). Rem X = 335-250-10 = 75 (>=70)! Fits 1 part @ 90 deg => 5 parts!
    #   Grid 90 deg: floor(345/80)=4, rows=floor(200/130)=1 => 4 parts.
    cfg_grid = NestingConfig(
        part_count=8,
        sheet_width_mm=355.0,
        sheet_depth_mm=210.0,
        margin_x_mm=10.0,
        margin_y_mm=10.0,
        clearance_mm=10.0,
        layout_mode="grid",
        allowed_rotations_deg=[0, 90],
    )
    grid_places = compute_nesting_placements(120.0, 70.0, cfg_grid)
    assert len(grid_places) == 4

    cfg_compact = cfg_grid.model_copy(update={"layout_mode": "compact_2d"})
    compact_places = compute_nesting_placements(120.0, 70.0, cfg_compact)
    assert len(compact_places) == 5
    rots = {p.rotation_deg for p in compact_places}
    assert 0 in rots and 90 in rots

    # Verify strict non-overlap with clearance_mm and inside sheet margins for every placement pair
    gap = cfg_compact.clearance_mm
    for i, a in enumerate(compact_places):
        assert a.origin_x_mm >= cfg_compact.margin_x_mm - 1e-5
        assert a.origin_y_mm >= cfg_compact.margin_y_mm - 1e-5
        assert a.origin_x_mm + a.width_mm <= cfg_compact.sheet_width_mm - cfg_compact.margin_x_mm + 1e-5
        assert a.origin_y_mm + a.depth_mm <= cfg_compact.sheet_depth_mm - cfg_compact.margin_y_mm + 1e-5
        for b in compact_places[i + 1 :]:
            sep_x = max(b.origin_x_mm - (a.origin_x_mm + a.width_mm), a.origin_x_mm - (b.origin_x_mm + b.width_mm))
            sep_y = max(b.origin_y_mm - (a.origin_y_mm + a.depth_mm), a.origin_y_mm - (b.origin_y_mm + b.depth_mm))
            assert max(sep_x, sep_y) >= gap - 1e-4, f"Clearance violated between P{a.index} and P{b.index}"


def test_nesting_multi_wcs_consolidation_and_single_wcs_verification(tmp_path: Path) -> None:
    """Multi-WCS (G54..G59 + G54.1 P1..P2) with Tool-Change Consolidation vs Single-WCS G54 affine transform."""
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    part = svc.generate_reference_part("pocket_plate")
    plan = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    pid = plan.project_id

    # 8 parts => G54..G59 + G54.1 P1 + G54.1 P2
    cfg_multi_cons = NestingConfig(
        part_count=8,
        sheet_width_mm=600.0,
        sheet_depth_mm=450.0,
        clearance_mm=15.0,
        layout_mode="grid",
        output_mode="multi_wcs",
        base_wcs="G54",
        consolidate_tools=True,
        z_safe_mm=55.0,
        run_backplot=True,
    )
    res_cons = svc.nest_project(pid, cfg_multi_cons)
    assert res_cons.placed_parts == 8
    assert res_cons.unplaced_parts == 0
    assert res_cons.utilization_pct > 0.0
    assert res_cons.verification.valid, f"Verify issues: {res_cons.verification.issues}"
    assert res_cons.backplot_valid is True, f"Backplot issues: {res_cons.backplot_issues}"

    wcs_list = [p.wcs_code for p in res_cons.placements]
    assert wcs_list == ["G54", "G55", "G56", "G57", "G58", "G59", "G54.1 P1", "G54.1 P2"]
    for code in wcs_list:
        assert code in res_cons.gcode, f"Missing WCS {code} in multi-WCS G-code"
    assert "Z55." in res_cons.gcode  # safe Z inter-station retract

    # Tool-change consolidation must strictly reduce tool changes compared to non-consolidated
    cfg_multi_nocons = cfg_multi_cons.model_copy(update={"consolidate_tools": False})
    res_nocons = svc.nest_project(pid, cfg_multi_nocons)
    assert res_nocons.verification.valid
    assert res_cons.tool_changes_actual < res_nocons.tool_changes_actual
    assert res_cons.tool_changes_saved == res_cons.tool_changes_without_consolidation - res_cons.tool_changes_actual
    assert res_cons.tool_changes_saved > 0
    assert res_cons.estimated_time_saved_sec > 0.0
    assert res_cons.verification.tool_changes == res_cons.tool_changes_actual

    # Single-WCS mode with 90-deg rotation: verify affine XY + I/J backplot spans all nested stations
    cfg_single = NestingConfig(
        part_count=4,
        sheet_width_mm=500.0,
        sheet_depth_mm=400.0,
        clearance_mm=15.0,
        layout_mode="grid",
        allowed_rotations_deg=[90],
        output_mode="single_wcs",
        base_wcs="G54",
        consolidate_tools=True,
        z_safe_mm=60.0,
        run_backplot=True,
    )
    res_single = svc.nest_project(pid, cfg_single)
    assert res_single.placed_parts == 4
    assert all(p.wcs_code == "G54" and p.rotation_deg == 90 for p in res_single.placements)
    assert "G55" not in res_single.gcode
    assert res_single.verification.valid, f"Single-WCS verify issues: {res_single.verification.issues}"
    assert res_single.backplot_valid is True, f"Single-WCS backplot issues: {res_single.backplot_issues}"
    # Verify backplotted cutting bounds actually cover shifted plate stations (not stuck at origin!)
    bp = backplot_gcode(res_single.gcode, dialect="fanuc")
    assert bp.valid
    max_cx = max(p.center_x_mm for p in res_single.placements)
    max_cy = max(p.center_y_mm for p in res_single.placements)
    assert bp.cutting_bounds.x_max > max_cx
    assert bp.cutting_bounds.y_max > max_cy


@pytest.mark.parametrize(
    "dialect",
    ["haas", "fanuc", "brother", "syntec", "mazak", "okuma", "sinumerik", "heidenhain"],
)
def test_nesting_multi_wcs_across_dialects(tmp_path: Path, dialect: str) -> None:
    """Multi-WCS nesting produces verified, backplot-clean NC across all 8 built-in CNC dialects (up to 8 stations)."""
    svc = OpenCAMService(workspace_dir=tmp_path / f"ws_{dialect}")
    part = svc.generate_reference_part("pocket_plate")
    plan = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor=dialect)
    cfg = NestingConfig(
        part_count=8,
        sheet_width_mm=600.0,
        sheet_depth_mm=450.0,
        output_mode="multi_wcs",
        consolidate_tools=True,
        postprocessor=dialect,
        run_backplot=True,
    )
    res = svc.nest_project(plan.project_id, cfg)
    assert res.placed_parts == 8
    assert res.verification.valid, f"[{dialect}] verify failed: {res.verification.issues}"
    assert res.backplot_valid is True, f"[{dialect}] backplot failed: {res.backplot_issues}"
    if dialect == "heidenhain":
        assert "CYCL DEF 247" in res.gcode
        assert "Q339=+2" in res.gcode
        assert "Q339=+8" in res.gcode
    elif dialect == "okuma":
        assert "G15 H01" in res.gcode
        assert "G15 H02" in res.gcode
        assert "G15 H03" in res.gcode
        assert "G15 H08" in res.gcode
        assert "G90 G56\n" not in res.gcode
    elif dialect == "sinumerik":
        assert "G55" in res.gcode
        assert "G505" in res.gcode
        assert "G508" in res.gcode
    else:
        assert "G55" in res.gcode
        assert "G54.1 P2" in res.gcode


def test_nesting_edge_cases_and_rest_api(tmp_path: Path) -> None:
    """Oversized part returns 422, partial fit reports unplaced_parts & warnings, fill_sheet maximizes count."""
    app = create_app(workspace_dir=tmp_path / "api_ws")
    client = TestClient(app)

    r_part = client.post("/api/parts/generate", json={"family": "pocket_plate"})
    assert r_part.status_code == 200
    part_id = r_part.json()["part_id"]

    r_plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "haas"},
    )
    assert r_plan.status_code == 200
    pid = r_plan.json()["project_id"]

    # Too small sheet => 422
    r_small = client.post(
        f"/api/projects/{pid}/nest",
        json={"part_count": 2, "sheet_width_mm": 50.0, "sheet_depth_mm": 50.0},
    )
    assert r_small.status_code == 422

    # Invalid rotation => 422
    r_bad_rot = client.post(
        f"/api/projects/{pid}/nest",
        json={"part_count": 2, "allowed_rotations_deg": [45]},
    )
    assert r_bad_rot.status_code == 422

    # Partial fit & fill_sheet
    r_partial = client.post(
        f"/api/projects/{pid}/nest",
        json={"part_count": 10, "sheet_width_mm": 260.0, "sheet_depth_mm": 220.0, "clearance_mm": 10.0},
    )
    assert r_partial.status_code == 200
    d_part = r_partial.json()
    assert 1 <= d_part["placed_parts"] < 10
    assert d_part["unplaced_parts"] == 10 - d_part["placed_parts"]
    assert d_part["warnings"]
    assert d_part["verification"]["valid"] is True
    assert d_part["backplot_valid"] is True

    # fill_sheet=True fills sheet to capacity
    r_fill = client.post(
        f"/api/projects/{pid}/nest",
        json={"fill_sheet": True, "sheet_width_mm": 500.0, "sheet_depth_mm": 400.0, "clearance_mm": 12.0},
    )
    assert r_fill.status_code == 200
    assert r_fill.json()["placed_parts"] >= 6
    assert r_fill.json()["unplaced_parts"] == 0


# ---------------------------------------------------------------------------
# 2. Machining Knowledge Base / Reusable Process Templates
# ---------------------------------------------------------------------------
def test_templates_persistence_and_builtin_kienzle_recalculation(tmp_path: Path) -> None:
    """UserLibraryStore persists templates.json; applying built-in templates recalculates Kienzle per material."""
    store = UserLibraryStore(tmp_path / "libs")
    tpls = store.list_templates()
    ids = {t.id for t in tpls}
    assert {"turning_threaded_fitting", "mill_deep_pocket_hsm", "millturn_baxis_port"} <= ids
    assert (tmp_path / "libs" / "templates.json").exists()

    # Re-open from disk and confirm persistence
    store2 = UserLibraryStore(tmp_path / "libs")
    assert {t.id for t in store2.list_templates()} == ids

    # Apply mill_deep_pocket_hsm to aluminum_6061 vs steel_45 vs titanium_vt6 and verify Kienzle physics
    svc = OpenCAMService(workspace_dir=tmp_path / "svc_ws")
    part = svc.generate_reference_part("pocket_plate")
    p_al = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    p_st = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    p_ti = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")

    res_al = svc.apply_template(p_al.project_id, "mill_deep_pocket_hsm", material_override="aluminum_6061")
    res_st = svc.apply_template(p_st.project_id, "mill_deep_pocket_hsm", material_override="steel_45")
    res_ti = svc.apply_template(p_ti.project_id, "mill_deep_pocket_hsm", material_override="titanium_vt6")

    assert res_al.operations_applied == 3
    assert res_al.target_material == "aluminum_6061"
    assert res_st.target_material == "steel_45"
    assert res_ti.target_material == "titanium_vt6"

    vc_al = res_al.recalculated_regimes[0].vc_m_min
    vc_st = res_st.recalculated_regimes[0].vc_m_min
    vc_ti = res_ti.recalculated_regimes[0].vc_m_min
    assert vc_al > vc_st > vc_ti > 0.0, f"Expected Vc(Al) > Vc(Steel) > Vc(Ti), got {vc_al}, {vc_st}, {vc_ti}"

    # Verify applied template actually computes valid CLData and G-code
    pp_st = svc.postprocess(p_st.project_id)
    assert pp_st.all_valid, f"Post failed after template apply: {pp_st.setups[0].verification.issues}"

    # Verify the other two built-in templates also compute valid G-code end-to-end
    fit_part = svc.generate_reference_part("fitting")
    p_fit = svc.plan_operations(fit_part.part_id, machine_key="haas_sl30", postprocessor="haas")
    res_fit = svc.apply_template(p_fit.project_id, "turning_threaded_fitting", material_override="stainless_304")
    assert res_fit.operations_applied == 6
    assert svc.postprocess(p_fit.project_id).all_valid

    p_bax = svc.plan_operations(fit_part.part_id, machine_key="mazak_integrex_i200", postprocessor="mazak")
    res_bax = svc.apply_template(p_bax.project_id, "millturn_baxis_port", material_override="steel_40x")
    assert res_bax.operations_applied == 4
    # Template adds an extra 45-deg B-axis drilled port not present in nominal fitting CAD (honest FAIL gate unless draft)
    pp_bax_prod = svc.postprocess(p_bax.project_id)
    assert pp_bax_prod.setups[0].verification.valid
    assert pp_bax_prod.setups[0].iso_verification.valid
    pp_bax_draft = svc.postprocess(p_bax.project_id, allow_draft=True)
    assert len(pp_bax_draft.setups[0].gcode) > 100


def test_templates_rest_api_save_apply_delete_and_append(tmp_path: Path) -> None:
    """REST API: save project ops to template, apply to another project with different material, append & delete."""
    app = create_app(workspace_dir=tmp_path / "tpl_api_ws")
    client = TestClient(app)

    r_list = client.get("/api/libraries/templates")
    assert r_list.status_code == 200
    assert len(r_list.json()) >= 3

    # Create source project and save as custom template
    p1 = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()["part_id"]
    proj1 = client.post(
        "/api/projects/plan",
        json={"part_id": p1, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    ).json()["project_id"]

    r_save = client.post(
        "/api/libraries/templates",
        json={
            "project_id": proj1,
            "name": "Shop Plate Standard v1",
            "description": "Custom verified plate workflow",
            "tags": ["plate", "shop"],
        },
    )
    assert r_save.status_code == 200
    saved_tpl = r_save.json()["template"]
    tpl_id = saved_tpl["id"]
    assert tpl_id == "shop_plate_standard_v1"
    assert len(saved_tpl["operations"]) >= 2

    # Apply saved template to a brand new project in titanium_vt6
    proj2 = client.post(
        "/api/projects/plan",
        json={"part_id": p1, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    ).json()["project_id"]

    r_apply = client.post(
        f"/api/projects/{proj2}/apply-template/{tpl_id}",
        json={"replace_operations": True, "material_override": "titanium_vt6"},
    )
    assert r_apply.status_code == 200
    ap_data = r_apply.json()
    assert ap_data["target_material"] == "titanium_vt6"
    assert ap_data["operations_applied"] == len(saved_tpl["operations"])
    assert all(reg["material_key"] == "titanium_vt6" for reg in ap_data["recalculated_regimes"])

    # Append mode (replace_operations=False) preserves existing ops & generates unique op IDs
    r_append = client.post(
        f"/api/projects/{proj2}/apply-template/{tpl_id}",
        json={"replace_operations": False},
    )
    assert r_append.status_code == 200
    ops_after = r_append.json()["project"]["setups"][0]["operations"]
    assert len(ops_after) == 2 * len(saved_tpl["operations"])
    assert len({o["id"] for o in ops_after}) == len(ops_after)

    # Delete custom template & confirm 404 on second delete
    r_del = client.delete(f"/api/libraries/templates/{tpl_id}")
    assert r_del.status_code == 200
    assert all(t["id"] != tpl_id for t in r_del.json())
    assert client.delete(f"/api/libraries/templates/{tpl_id}").status_code == 404
    assert client.post(f"/api/projects/{proj2}/apply-template/{tpl_id}", json={}).status_code == 404

    # Direct ProcessTemplateSpec JSON upsert also works
    custom_spec = ProcessTemplateSpec(
        id="direct_spec_test",
        name="Direct JSON Template",
        category="milling",
        operations=[],
    )
    r_up = client.post("/api/libraries/templates", json=custom_spec.model_dump())
    assert r_up.status_code == 200
    assert any(t["id"] == "direct_spec_test" for t in r_up.json()["templates"])


# ---------------------------------------------------------------------------
# 3. v2.3 Edge-Case Hardening & Economics UI
# ---------------------------------------------------------------------------
def test_feed_optimizer_distinguishes_concave_vs_convex_arcs_under_g41_g42() -> None:
    """Under G41/G42, feedrate compensation slows tight concave (internal) arcs and never throttles convex (external) arcs."""
    tool = ToolSpec(
        id="EM10",
        number=1,
        offset=1,
        name="Endmill D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,  # r_t = 5.0 mm, r_limit = 2.5 * 5 = 12.5 mm
        flutes=4,
        live_tool=True,
    )
    cfg = FeedOptimizerConfig(
        enabled=True,
        corner_angle_threshold_deg=170.0,  # isolate arc compensation from corner decel
        arc_compensation_enabled=True,
        arc_radius_ratio_threshold=2.5,
        min_arc_feed_ratio=0.35,
        lead_in_feed_ratio=1.0,
        lead_out_feed_ratio=1.0,
        air_cut_feed_multiplier=1.0,
    )

    # Case A: G41 (comp_mode="left", material on right)
    # - ARC_CCW (G03) R=8.0 mm => CONCAVE (internal) => F = 1000 * (8-5)/8 = 375.0 mm/min
    # - ARC_CW  (G02) R=8.0 mm => CONVEX  (external) => F stays 1000.0 mm/min!
    op_g41 = OperationToolpath(
        operation_id="op_g41",
        operation_name="G41 Concave + Convex",
        operation_kind="mill_2d_contour",
        tool_id="EM10",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=5.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-5.0, feed=1000.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, comp_mode="left", feed=1000.0),
            # Concave CCW quarter arc (center at (10, 8), R=8)
            ToolpathBlock(motion=MotionType.ARC_CCW, x=18.0, y=8.0, i=0.0, j=8.0, r=8.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=18.0, y=20.0),
            # Convex CW quarter arc (center at (26, 20), R=8)
            ToolpathBlock(motion=MotionType.ARC_CW, x=26.0, y=28.0, i=8.0, j=0.0, r=8.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=28.0, comp_mode="off"),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0),
        ],
    )
    sum_g41 = optimize_operation_feedrates(op_g41, tool, cfg)
    assert sum_g41.arcs_compensated == 1  # only concave CCW arc compensated!
    ccw_blk = next(b for b in op_g41.blocks if b.motion == MotionType.ARC_CCW)
    cw_blk = next(b for b in op_g41.blocks if b.motion == MotionType.ARC_CW)
    assert ccw_blk.feed is not None and abs(ccw_blk.feed - 375.0) < 0.5
    # Convex CW arc must NOT be throttled (either restored to 1000 or modal 1000 from preceding linear)
    cw_idx = op_g41.blocks.index(cw_blk)
    eff_cw_feed = next(b.feed for b in reversed(op_g41.blocks[: cw_idx + 1]) if b.feed is not None)
    assert abs(eff_cw_feed - 1000.0) < 0.5

    # Case B: G42 (comp_mode="right", material on left) — opposite!
    # - ARC_CW  (G02) R=8.0 mm => CONCAVE (internal) => F = 375.0 mm/min
    # - ARC_CCW (G03) R=8.0 mm => CONVEX  (external) => F stays 1000.0 mm/min!
    op_g42 = OperationToolpath(
        operation_id="op_g42",
        operation_name="G42 Concave + Convex",
        operation_kind="mill_2d_contour",
        tool_id="EM10",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=5.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-5.0, feed=1000.0, feed_mode="G98"),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, comp_mode="right", feed=1000.0),
            # Convex CCW quarter arc under G42
            ToolpathBlock(motion=MotionType.ARC_CCW, x=18.0, y=8.0, i=0.0, j=8.0, r=8.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=18.0, y=20.0),
            # Concave CW quarter arc under G42
            ToolpathBlock(motion=MotionType.ARC_CW, x=26.0, y=28.0, i=8.0, j=0.0, r=8.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=28.0, comp_mode="off"),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0),
        ],
    )
    sum_g42 = optimize_operation_feedrates(op_g42, tool, cfg)
    assert sum_g42.arcs_compensated == 1  # only concave CW arc compensated!
    ccw2 = next(b for b in op_g42.blocks if b.motion == MotionType.ARC_CCW)
    cw2 = next(b for b in op_g42.blocks if b.motion == MotionType.ARC_CW)
    assert cw2.feed is not None and abs(cw2.feed - 375.0) < 0.5
    ccw2_idx = op_g42.blocks.index(ccw2)
    eff_ccw2_feed = next(b.feed for b in reversed(op_g42.blocks[: ccw2_idx + 1]) if b.feed is not None)
    assert abs(eff_ccw2_feed - 1000.0) < 0.5


def test_backplotter_modal_fanuc_type_a_g92_threading_and_cancel() -> None:
    """Fanuc Type A modal G92 X.. Z.. F.. executes subsequent X.. passes as thread cuts until G00/G01 cancels."""
    gcode = """%
O3001 (FANUC TYPE A MODAL G92 THREADING)
G18 G21 G90 G99
T0808 (T08 THREAD 60 DEG)
G97 S800 M03
G00 X32.0 Z4.0
G92 X26.4 Z-20.0 F1.5
X25.9
X25.5
X25.2
G00 X50.0 Z25.0
G01 X48.0 Z25.0 F0.2
M30
%
"""
    res = backplot_gcode(gcode, dialect="fanuc")
    assert res.valid, f"Unexpected errors: {res.issues}"
    assert "G92_THREAD" in res.cycles_detected

    thread_frames = [f for f in res.frames if f.motion == "thread"]
    assert len(thread_frames) == 4
    xs_rad = [round(f.x, 3) for f in thread_frames]
    zs = [round(f.z, 3) for f in thread_frames]
    # Diameter X26.4, X25.9, X25.5, X25.2 => radial 13.2, 12.95, 12.75, 12.6
    assert xs_rad == [13.2, 12.95, 12.75, 12.6]
    assert zs == [-20.0, -20.0, -20.0, -20.0]

    # Verify G00 cancelled modal G92 and subsequent G01 X48.0 Z25.0 is linear, not thread
    lin_frames = [f for f in res.frames if f.motion == "linear"]
    assert len(lin_frames) == 1
    assert abs(lin_frames[0].x - 24.0) < 1e-3
    assert abs(lin_frames[0].z - 25.0) < 1e-3


def test_backplotter_configurable_g52_reset_on_wcs_change(tmp_path: Path) -> None:
    """reset_g52_on_wcs_change controls whether G54..G59 / G54.1 clears active local G52 offset."""
    gcode = """%
O3002 (G52 WCS CHANGE TEST)
G17 G21 G90
T01 M06 (T01 D10 ENDMILL)
G54
G52 X50.0 Y20.0
G00 X0. Y0. Z10.
G01 Z-2. F200.
G01 X10. Y0. F500.
G00 Z10.
G55
G00 X0. Y0. Z10.
G01 Z-2. F200.
G01 X10. Y0. F500.
G00 Z25.
M30
%
"""
    # Default False: G52 persists across G55 => both passes cut from X50..60, Y20
    res_keep = backplot_gcode(gcode, dialect="fanuc", reset_g52_on_wcs_change=False)
    assert res_keep.valid
    assert abs(res_keep.cutting_bounds.x_min - 50.0) < 1e-3
    assert abs(res_keep.cutting_bounds.x_max - 60.0) < 1e-3
    assert abs(res_keep.cutting_bounds.y_min - 20.0) < 1e-3

    # True (HAAS / auto-cancel mode): G55 resets G52 to 0 => second pass cuts at X0..10, Y0
    res_reset = backplot_gcode(gcode, dialect="haas", reset_g52_on_wcs_change=True)
    assert res_reset.valid
    assert abs(res_reset.cutting_bounds.x_min - 0.0) < 1e-3
    assert abs(res_reset.cutting_bounds.x_max - 60.0) < 1e-3
    assert abs(res_reset.cutting_bounds.y_min - 0.0) < 1e-3
    assert abs(res_reset.cutting_bounds.y_max - 20.0) < 1e-3

    # REST API forwards reset_g52_on_wcs_change
    app = create_app(workspace_dir=tmp_path / "bp_ws")
    client = TestClient(app)
    r_api = client.post(
        "/api/gcode/backplot",
        json={"gcode": gcode, "dialect": "haas", "include_mesh": False, "reset_g52_on_wcs_change": True},
    )
    assert r_api.status_code == 200
    assert abs(r_api.json()["cutting_bounds"]["x_min"] - 0.0) < 1e-3


def test_economics_currency_and_a4_portrait_setup_sheet_and_ui_wiring(tmp_path: Path) -> None:
    """Currency (USD/EUR/RUB) and batch_size propagate through Economics API, Setup Sheet A4 portrait & Studio UI."""
    app = create_app(workspace_dir=tmp_path / "econ_ws")
    client = TestClient(app)

    part_id = client.post("/api/parts/generate", json={"family": "fitting"}).json()["part_id"]
    pid = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_sl30", "postprocessor": "haas"},
    ).json()["project_id"]

    for cur in ("USD", "EUR", "RUB"):
        r_ec = client.get(
            f"/api/projects/{pid}/economics",
            params={"batch_size": 250, "machine_hourly_rate": 80, "currency": cur},
        )
        assert r_ec.status_code == 200
        data = r_ec.json()
        assert data["currency"] == cur
        assert data["batch_size"] == 250

    r_sheet = client.get(
        f"/api/projects/{pid}/setup-sheet",
        params={
            "format": "html",
            "lang": "ru",
            "paper": "a4_portrait",
            "batch_size": 250,
            "machine_hourly_rate": 80,
            "currency": "RUB",
        },
    )
    assert r_sheet.status_code == 200
    html_text = r_sheet.text
    assert "A4 portrait" in html_text
    assert "RUB" in html_text
    assert "250" in html_text

    # Verify Studio frontend contains the v2.4 UI controls
    panels_js = Path("frontend/js/panels.js").read_text(encoding="utf-8")
    main_js = Path("frontend/js/main.js").read_text(encoding="utf-8")
    assert "econCurrencySelect" in panels_js
    assert "btnRunNesting" in panels_js
    assert "btnSaveTemplate" in panels_js
    assert "btnApplyTemplate" in panels_js
    assert "econCurrency" in main_js
    assert "apply-template" in panels_js
    assert "/nest" in panels_js


def test_nesting_resets_modal_xy_across_wcs_and_avoids_stale_wcs_on_tool_change(tmp_path: Path) -> None:
    """WORK_OFFSET must reset modal X/Y/Z on all 8 dialects so identical XY moves are never suppressed, and stage-2 tool changes never emit stale WCS."""
    from opencam.cam.nesting import build_nested_setup_toolpath
    from opencam.models.cldata import CoolantMode, SetupToolpath, SpindleMode
    from opencam.models.machines import get_machine_profile
    from opencam.postprocessors.base import get_postprocessor

    op_same_xy = OperationToolpath(
        operation_id="op_center_drill",
        operation_name="Center Drill",
        operation_kind="mill_drill",
        tool_id="T1",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=3000),
            ToolpathBlock(motion=MotionType.COOLANT, coolant=CoolantMode.FLOOD),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=50.0),
            ToolpathBlock(motion=MotionType.RAPID, z=5.0),
            ToolpathBlock(motion=MotionType.LINEAR, z=-10.0, feed=200.0),
            ToolpathBlock(motion=MotionType.RAPID, z=50.0),
            ToolpathBlock(motion=MotionType.COOLANT, coolant=CoolantMode.OFF),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.STOP),
        ],
    )
    stp = SetupToolpath(setup_id="s1", setup_name="S1", program_number=4101, operations=[op_same_xy])
    cfg = NestingConfig(part_count=2, output_mode="multi_wcs", consolidate_tools=True, z_safe_mm=50.0)
    placements = compute_nesting_placements(80.0, 60.0, cfg)
    nstp, _, _ = build_nested_setup_toolpath(stp, placements, cfg, is_mill=True)
    mach = get_machine_profile("haas_vf2_mill")

    for dialect in ["haas", "fanuc", "brother", "syntec", "mazak", "okuma", "sinumerik", "heidenhain"]:
        nc = get_postprocessor(dialect).post_process(nstp, mach, wcs_code="G54")
        if dialect == "heidenhain":
            marker = "Q339=+2"
        elif dialect == "okuma":
            marker = "G15 H02"
        else:
            marker = "G55"
        idx = nc.find(marker)
        assert idx >= 0, f"[{dialect}] missing second WCS marker {marker}"
        next_lines = "\n".join(nc[idx:].splitlines()[1:4])
        assert ("X0" in next_lines and "Y0" in next_lines) or ("X+0" in next_lines and "Y+0" in next_lines), (
            f"[{dialect}] suppressed X0 Y0 after WCS switch: {next_lines!r}"
        )
        # Ensure M05 was stripped between Part 1 and Part 2
        if dialect not in {"sinumerik", "heidenhain"}:
            assert "M05" not in nc[:idx], f"[{dialect}] stopped spindle before Part 2!"

    # Verify Sinumerik header maps base_wcs="G58" -> G505 (never raw G58 programmable frame)
    cfg_sinu = NestingConfig(part_count=2, output_mode="multi_wcs", base_wcs="G58", consolidate_tools=True)
    pl_sinu = compute_nesting_placements(80.0, 60.0, cfg_sinu)
    nstp_sinu, _, _ = build_nested_setup_toolpath(stp, pl_sinu, cfg_sinu, is_mill=True)
    nc_sinu = get_postprocessor("sinumerik").post_process(nstp_sinu, mach, wcs_code=pl_sinu[0].wcs_code)
    header_line = nc_sinu.splitlines()[2]
    assert "G505" in header_line and "G58" not in header_line

    # Verify Stage 2 TOOL_CHANGE does not emit stale WCS (e.g. G90 G57 before G90 G54) or duplicate G90 G54
    svc = OpenCAMService(workspace_dir=tmp_path / "stale_wcs_ws")
    part = svc.generate_reference_part("pocket_plate")
    plan = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor="haas")
    res = svc.nest_project(
        plan.project_id,
        NestingConfig(part_count=4, sheet_width_mm=500.0, sheet_depth_mm=400.0, output_mode="multi_wcs", consolidate_tools=True),
    )
    lines = res.gcode.splitlines()
    for i, ln in enumerate(lines):
        if "M06" in ln:
            window = lines[i : i + 5]
            wcs_lines = [w for w in window if w.startswith("G90 G5")]
            assert wcs_lines == ["G90 G54"], f"Expected single clean 'G90 G54' after {ln}, got {window}"


def test_nesting_z_safe_auto_lift_5axis_rotation_and_non_consolidated_tc_count() -> None:
    """Nesting auto-lifts z_safe above tall parts, transforms 5-axis tool_axis/TILTED_PLANE_ON on 90 deg, and counts M06 accurately."""
    from opencam.cam.nesting import build_nested_setup_toolpath
    from opencam.models.cldata import SetupToolpath, SpindleMode
    from opencam.models.machines import get_machine_profile
    from opencam.postprocessors.base import get_postprocessor

    # 1. Tall part Z=75..90 with requested z_safe=50 => auto-lifted >= 90
    op_tall = OperationToolpath(
        operation_id="op_tall",
        operation_name="Tall Part",
        operation_kind="mill_face",
        tool_id="T1",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=3000),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=90.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=0.0, z=75.0, feed=500.0),
            ToolpathBlock(motion=MotionType.RAPID, z=90.0),
        ],
    )
    stp_tall = SetupToolpath(setup_id="st", setup_name="Tall", program_number=4102, operations=[op_tall])
    cfg_tall = NestingConfig(part_count=2, output_mode="multi_wcs", consolidate_tools=True, z_safe_mm=50.0)
    pl_tall = compute_nesting_placements(80.0, 60.0, cfg_tall)
    nstp_tall, _, _ = build_nested_setup_toolpath(stp_tall, pl_tall, cfg_tall, is_mill=True)
    retract_zs = [
        b.z for op in nstp_tall.operations for b in op.blocks
        if b.motion == MotionType.RAPID and b.x is None and b.y is None and b.z is not None
    ]
    assert retract_zs and min(retract_zs) >= 90.0

    # 2. [T1, T2, T1] non-consolidated => reported tc_actual matches actual M06 count (6)
    def _mk(oid: str, tn: int) -> OperationToolpath:
        return OperationToolpath(
            operation_id=oid, operation_name=oid, operation_kind="mill_2d_contour",
            tool_id=f"T{tn}", tool_number=tn, tool_offset=tn,
            blocks=[
                ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=tn, tool_offset=tn),
                ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=3000),
                ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=20.0),
                ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=-2.0, feed=400.0),
            ],
        )

    stp_121 = SetupToolpath(setup_id="s121", setup_name="S121", program_number=4103, operations=[_mk("a", 1), _mk("b", 2), _mk("c", 1)])
    cfg_nocons = NestingConfig(part_count=2, output_mode="multi_wcs", consolidate_tools=False)
    pl_121 = compute_nesting_placements(80.0, 60.0, cfg_nocons)
    nstp_121, tc_no, tc_act = build_nested_setup_toolpath(stp_121, pl_121, cfg_nocons, is_mill=True)
    nc_121 = get_postprocessor("fanuc").post_process(nstp_121, get_machine_profile("haas_vf2_mill"), wcs_code="G54")
    assert tc_no == 6 and tc_act == 6 and nc_121.count("M06") == 6

    # 3. 5-axis TILTED_PLANE_ON + tool_axis + C-axis rotation by 90 deg in single_wcs
    op_5ax = OperationToolpath(
        operation_id="op_5ax",
        operation_name="5-Axis Port",
        operation_kind="mill_5axis_swarf",
        tool_id="T1",
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(
                motion=MotionType.TILTED_PLANE_ON,
                x=10.0, y=5.0, z=20.0, c=15.0,
                tool_axis=(0.707107, 0.0, 0.707107),
            ),
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=10.0, y=5.0, z=10.0, c=15.0, feed=400.0,
                tool_axis=(0.707107, 0.0, 0.707107),
            ),
            ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF),
        ],
    )
    stp_5ax = SetupToolpath(setup_id="s5", setup_name="S5", program_number=4104, operations=[op_5ax])
    cfg_5ax = NestingConfig(
        part_count=1, sheet_width_mm=300.0, sheet_depth_mm=200.0,
        output_mode="single_wcs", allowed_rotations_deg=[90],
    )
    pl_5ax = compute_nesting_placements(80.0, 60.0, cfg_5ax)
    nstp_5ax, _, _ = build_nested_setup_toolpath(stp_5ax, pl_5ax, cfg_5ax, is_mill=True)
    tp_blk = next(b for b in nstp_5ax.operations[0].blocks if b.motion == MotionType.TILTED_PLANE_ON)
    assert tp_blk.tool_axis is not None
    assert abs(tp_blk.tool_axis[0] - 0.0) < 1e-5
    assert abs(tp_blk.tool_axis[1] - 0.707107) < 1e-5
    assert abs(tp_blk.tool_axis[2] - 0.707107) < 1e-5
    assert tp_blk.c is not None and abs(tp_blk.c - 105.0) < 1e-3
    # Rot90 of (10, 5) is (-5, 10), shifted by placement center
    assert abs(tp_blk.x - (pl_5ax[0].center_x_mm - 5.0)) < 1e-3
    assert abs(tp_blk.y - (pl_5ax[0].center_y_mm + 10.0)) < 1e-3


def test_backplotter_g92_taper_radial_z_only_g28_cancel_and_extended_wcs_g52_reset() -> None:
    """G92 R is radial (not divided by 2), Z-only keeps last thread X, G28 cancels G92, and Sinumerik G505 / Okuma G15 H.. reset G52."""
    gcode_taper = """%
O3010 (G92 TAPER RADIAL + Z-ONLY + G28 CANCEL)
G18 G21 G90 G99
T0808
G97 S800 M03
G00 X32.0 Z4.0
G92 X26.0 Z-20.0 R-1.0 F1.5
X25.4
Z-22.0
G28 U0. W0.
X40.0 Z10.0
M30
%
"""
    bp = backplot_gcode(gcode_taper, dialect="fanuc")
    assert bp.valid, f"Unexpected issues: {bp.issues}"
    thread_indices = [i for i, f in enumerate(bp.frames) if f.motion == "thread"]
    # Must be exactly 3 thread passes (X26.0, X25.4, Z-22.0); X40 Z10 after G28 must NOT be a thread pass!
    assert len(thread_indices) == 3
    # Pass 1: end_x_rad = 13.0, start_x_rad = 13.0 + (-1.0) = 12.0 (radial R!)
    assert abs(bp.frames[thread_indices[0] - 1].x - 12.0) < 1e-3
    assert abs(bp.frames[thread_indices[0]].x - 13.0) < 1e-3
    # Pass 2: end_x_rad = 12.7, start_x_rad = 11.7
    assert abs(bp.frames[thread_indices[1] - 1].x - 11.7) < 1e-3
    assert abs(bp.frames[thread_indices[1]].x - 12.7) < 1e-3
    # Pass 3 (Z-only): keeps last thread X = 12.7, Z = -22.0
    assert abs(bp.frames[thread_indices[2]].x - 12.7) < 1e-3
    assert abs(bp.frames[thread_indices[2]].z - (-22.0)) < 1e-3

    # Sinumerik G505 resets G52 when reset_g52_on_wcs_change=True
    gcode_sinu = """G17 G90 G54
G52 X50. Y20.
G00 X0. Y0. Z10.
G01 Z-2. F200.
G01 X10. Y0. F500.
G00 Z10.
G505
G00 X0. Y0. Z10.
G01 Z-2. F200.
G01 X10. Y0. F500.
M30
"""
    bp_sinu = backplot_gcode(gcode_sinu, dialect="sinumerik", reset_g52_on_wcs_change=True)
    assert bp_sinu.valid and abs(bp_sinu.cutting_bounds.x_min - 0.0) < 1e-3

    # Okuma G15 H02 resets G52 when reset_g52_on_wcs_change=True
    gcode_oku = """G17 G90 G15 H01
G52 X50. Y20.
G00 X0. Y0. Z10.
G01 Z-2. F200.
G01 X10. Y0. F500.
G00 Z10.
G15 H02
G00 X0. Y0. Z10.
G01 Z-2. F200.
G01 X10. Y0. F500.
M30
"""
    bp_oku = backplot_gcode(gcode_oku, dialect="okuma", reset_g52_on_wcs_change=True)
    assert bp_oku.valid and abs(bp_oku.cutting_bounds.x_min - 0.0) < 1e-3


def test_templates_cyrillic_slug_uniqueness_and_g18_tnrc_feed_optimizer() -> None:
    """Cyrillic template display names transliterate into distinct valid IDs, and G18 turning G42 distinguishes concave fillets vs convex radii."""
    from opencam.models.templates import slugify_template_id

    s1 = slugify_template_id("Токарная втулка")
    s2 = slugify_template_id("Фрезерный корпус")
    s3 = slugify_template_id("###")
    s4 = slugify_template_id("@@@")
    assert s1 == "tokarnaya_vtulka"
    assert s2 == "frezernyy_korpus"
    assert len({s1, s2, s3, s4}) == 4

    # Turning G18 with G42 (comp_mode="right"): CCW external radius is convex (not throttled), CW internal fillet is concave (throttled)
    turn_tool = ToolSpec(
        id="T04", number=4, offset=4, name="OD Finish", category=ToolCategory.TURNING_FINISH,
        diameter=12.0, nose_radius=0.8, live_tool=False,
    )
    fcfg = FeedOptimizerConfig(
        enabled=True, corner_angle_threshold_deg=170.0, arc_compensation_enabled=True,
        arc_radius_ratio_threshold=2.5, min_arc_feed_ratio=0.35,
        lead_in_feed_ratio=1.0, lead_out_feed_ratio=1.0, air_cut_feed_multiplier=1.0,
    )
    op_turn = OperationToolpath(
        operation_id="op_g18_g42", operation_name="Turn G42", operation_kind="lathe_od_finish",
        tool_id="T04", tool_number=4, tool_offset=4, live_tool=False,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=20.0, z=2.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=12.0, z=0.0, comp_mode="right", feed=0.20, feed_mode="G99"),
            ToolpathBlock(motion=MotionType.ARC_CCW, x=13.5, z=-1.5, i=0.0, k=-1.5, r=1.5),
            ToolpathBlock(motion=MotionType.LINEAR, x=13.5, z=-18.0),
            ToolpathBlock(motion=MotionType.ARC_CW, x=15.0, z=-19.5, i=1.5, k=0.0, r=1.5),
            ToolpathBlock(motion=MotionType.LINEAR, x=20.0, z=-19.5, comp_mode="off"),
        ],
    )
    s_t = optimize_operation_feedrates(op_turn, turn_tool, fcfg)
    assert s_t.arcs_compensated == 1
    ccw_b = next(b for b in op_turn.blocks if b.motion == MotionType.ARC_CCW)
    cw_b = next(b for b in op_turn.blocks if b.motion == MotionType.ARC_CW)
    assert ccw_b.feed is None  # convex external corner kept at modal 0.20
    assert cw_b.feed is not None and abs(cw_b.feed - (0.20 * (1.5 - 0.8) / 1.5)) < 0.002
