"""Milestone v2.3 verification suite:
1. Shop-Floor NC Backplotter v2 (M98/M99/M97, Heidenhain CALL LBL REP / LBL 0, recursion guards,
   G70 P.. Q.. finish contour replay, G52 & G92 local offsets, auto tool diameter/radius comment parsing).
2. Intelligent Feedrate Optimization (corner deceleration, small-arc F_prog = F_nom*(R_arc-R_tool)/R_arc,
   air-cut & lead-in/out modulation, modal feed restoration, API & 30-part Safety Gate 0-collision check).
3. Extended Taylor Tool-Life (Vc * T^n * f^a * ap^b = C across ISO P/M/K/N/S) & Manufacturing Cost Estimator
   (single-part/batch costing, Palmgren-Miner wear aggregation, Setup Sheet en/ru, REST API & Studio UI).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.benchmarks.safety_gate import default_30_safety_gate_cases, run_safety_gate
from opencam.cam import (
    FeedOptimizerConfig,
    build_auto_project,
    calculate_project,
    optimize_operation_feedrates,
)
from opencam.geometry import FittingParams, analyze_part, generate_fitting_step, load_part
from opencam.models import (
    CostParameters,
    MotionType,
    OperationKind,
    OperationSpec,
    OperationToolpath,
    ProjectSpec,
    SetupSpec,
    SetupToolpath,
    StockKind,
    StockSpec,
    ToolCategory,
    ToolpathBlock,
    ToolSpec,
    WorkpieceCoordinateSystem,
    compute_stock_volume_mm3,
    estimate_manufacturing_economics,
    estimate_taylor_tool_life,
    get_material,
)
from opencam.reports import build_setup_sheet_data, generate_setup_sheet_html
from opencam.simulation import backplot_gcode
from opencam.simulation.engine import HAS_RUST_SIM


# ---------------------------------------------------------------------------
# 1. Shop-Floor NC Backplotter v2
# ---------------------------------------------------------------------------
def test_backplotter_iso_m98_subprograms_and_g52_grid() -> None:
    """M98 P1000 L3 with incremental Z depth and G52 grid shift + cancel G52 X0 Y0 Z0."""
    gcode = """%
O0001 (GRID POCKET SUBPROGRAM)
G90 G17 G21
T05 M06 (T05 D10 ENDMILL)
G54
G52 X0 Y0
G00 X0 Y0 Z10.
G01 Z0. F300.
M98 P1000 L3
G00 Z10.
G52 X50. Y25.
G00 X0 Y0 Z10.
G01 Z0. F300.
M98 P1000 L1
G00 Z10.
G52 X0 Y0 Z0
G00 X0 Y0
M30

O1000 (SUBPROGRAM DEPTH STEP)
G91 G01 Z-2.0 F150.
G90 G01 X20. Y0. F600.
G01 X20. Y15.
G01 X0. Y15.
G01 X0. Y0.
M99
%
"""
    res = backplot_gcode(gcode, dialect="fanuc", include_mesh=False)
    assert res.valid, f"Unexpected errors: {res.issues}"
    assert res.subprogram_calls == 4  # 3 calls at origin + 1 call at G52 X50 Y25
    assert "M98" in res.cycles_detected
    assert "G52" in res.cycles_detected
    # Incremental Z-2.0 x 3 reps => Z_min = -6.0; second pocket shifted by +50, +25 => X_max=70, Y_max=40
    assert abs(res.cutting_bounds.z_min - (-6.0)) < 1e-3
    assert abs(res.cutting_bounds.x_min - 0.0) < 1e-3
    assert abs(res.cutting_bounds.x_max - 70.0) < 1e-3
    assert abs(res.cutting_bounds.y_max - 40.0) < 1e-3
    # Tool diameter parsed from comment (T05 D10 ENDMILL) => tool_radius = 5.0
    assert 5 in res.detected_tools
    assert abs(res.detected_tools[5]["diameter_mm"] - 10.0) < 1e-3
    assert all(abs(f.tool_radius - 5.0) < 1e-3 for f in res.frames)


def test_backplotter_iso_fanuc_packed_m98_and_haas_m97() -> None:
    """Fanuc packed M98 P00021000 (L2 O1000) and HAAS local M97 P500 L2."""
    gcode_packed = """%
O0010
G90 G17
T01 M06 (8mm 4F Endmill)
G00 X0 Y0 Z5.
G01 Z0. F200.
M98 P00021000
M30

O1000
G91 G01 Z-1.5 F100.
G90 G01 X10. F400.
G01 X0.
M99
%
"""
    res_p = backplot_gcode(gcode_packed, dialect="fanuc")
    assert res_p.valid
    assert res_p.subprogram_calls == 2
    assert abs(res_p.cutting_bounds.z_min - (-3.0)) < 1e-3
    assert abs(res_p.frames[0].tool_radius - 4.0) < 1e-3

    gcode_m97 = """%
O0020 (HAAS LOCAL SUB)
G90 G17
T02 M06 (D12.0 ENDMILL)
G00 X0 Y0 Z5.
G01 Z0. F200.
M97 P500 L2
G00 Z20.
M30
N500
G91 G01 Z-3.0 F120.
G90 G01 X15. F500.
G01 X0.
M99
%
"""
    res_h = backplot_gcode(gcode_m97, dialect="haas")
    assert res_h.valid
    assert "M97" in res_h.cycles_detected
    assert res_h.subprogram_calls == 2
    assert abs(res_h.cutting_bounds.z_min - (-6.0)) < 1e-3
    assert abs(res_h.frames[0].tool_radius - 6.0) < 1e-3


def test_backplotter_iso_recursion_and_expansion_guards() -> None:
    """Self-recursive M98 and huge L-repeat must terminate cleanly with error issues."""
    recursive_nc = """%
O0001
G90 G17
M98 P1000
M30
O1000
G01 X10. F300.
M98 P1000
M99
%
"""
    res_rec = backplot_gcode(recursive_nc, dialect="fanuc", max_call_depth=6)
    assert not res_rec.valid
    assert any(i.code == "SUBPROGRAM_RECURSION_LIMIT" for i in res_rec.issues)

    huge_loop_nc = """%
O0001
G90 G17
M98 P1000 L50000
M30
O1000
G01 X10. F300.
G01 X0.
M99
%
"""
    res_exp = backplot_gcode(huge_loop_nc, dialect="fanuc", max_expanded_blocks=200)
    assert not res_exp.valid
    assert any(i.code == "MAX_EXPANDED_BLOCKS_EXCEEDED" for i in res_exp.issues)

    missing_sub_nc = """%
O0001
G90 G17
G01 X10. F300.
M98 P9999 L1
M30
%
"""
    res_miss = backplot_gcode(missing_sub_nc, dialect="fanuc")
    assert res_miss.valid  # warning only for resident controller macros
    assert any(i.code == "SUBPROGRAM_NOT_FOUND" and i.severity == "warning" for i in res_miss.issues)


def test_backplotter_heidenhain_call_lbl_rep_and_guards() -> None:
    """Heidenhain LBL n .. LBL 0 subprograms, inline repeat, tool comment parsing & recursion guard."""
    hh_prog = """0 BEGIN PGM SUBTEST MM
1 TOOL CALL 5 Z S4500 ; D12.0 BALLNOSE
2 L X+0 Y+0 Z+10 FMAX
3 L Z+0 F300
4 CALL LBL 1 REP 3
5 L Z+20 FMAX M30
6 LBL 1
7 L IZ-2.5 F150
8 L X+30 Y+0 F600
9 L X+30 Y+20
10 L X+0 Y+20
11 L X+0 Y+0
12 LBL 0
13 END PGM SUBTEST MM
"""
    res = backplot_gcode(hh_prog, dialect="heidenhain")
    assert res.valid, f"Unexpected issues: {res.issues}"
    assert "CALL_LBL" in res.cycles_detected
    assert res.subprogram_calls == 3
    assert abs(res.cutting_bounds.z_min - (-7.5)) < 1e-3
    assert abs(res.cutting_bounds.x_max - 30.0) < 1e-3
    assert abs(res.cutting_bounds.y_max - 20.0) < 1e-3
    assert 5 in res.detected_tools
    assert abs(res.detected_tools[5]["diameter_mm"] - 12.0) < 1e-3
    assert res.detected_tools[5].get("is_ball") is True
    assert all(abs(f.tool_radius - 6.0) < 1e-3 and f.is_ball for f in res.frames)

    # Inline section repeat: 1 initial pass + REP 2 => 3 total steps of IZ-2.0 => Z=-6.0
    hh_inline = """0 BEGIN PGM INLINE MM
1 TOOL DEF 2 L+0 R+8
2 TOOL CALL 2 Z S3000
3 L X+0 Y+0 Z+0 F300
4 LBL 1
5 L IZ-2.0 F150
6 L X+15 F500
7 L X+0
8 CALL LBL 1 REP 2
9 L Z+20 FMAX M30
10 END PGM INLINE MM
"""
    res_in = backplot_gcode(hh_inline, dialect="heidenhain")
    assert res_in.valid
    assert abs(res_in.cutting_bounds.z_min - (-6.0)) < 1e-3
    assert abs(res_in.frames[0].tool_radius - 8.0) < 1e-3

    # Infinite recursion guard in Heidenhain
    hh_rec = """0 BEGIN PGM REC MM
1 TOOL CALL 1 Z S3000
2 CALL LBL 1
3 M30
4 LBL 1
5 L X+10 F300
6 CALL LBL 1
7 LBL 0
8 END PGM REC MM
"""
    res_r = backplot_gcode(hh_rec, dialect="heidenhain", max_call_depth=5)
    assert not res_r.valid
    assert any(i.code == "SUBPROGRAM_RECURSION_LIMIT" for i in res_r.issues)


def test_backplotter_g70_finish_cycle_and_g92_offset() -> None:
    """G70 P100 Q200 replays turning contour with finish tool; G92 shifts & G92.1 cancels."""
    lathe_nc = """%
O2025 (G71 + G70 FINISH CYCLE)
G18 G21 G90 G99
T0303 (T03 CNMG120408 R0.8 ROUGH OD)
G96 S200 M03
G00 X42. Z2.
G71 U1.5 R0.5
G71 P100 Q200 U0.4 W0.1 F0.22
N100 G00 X20.
G01 Z0. F0.12
G01 X24. Z-2.
G01 Z-25.
N200 G01 X40. Z-25.
G00 X80. Z50.
T0404 (T04 VNMG160404 Re0.4 FINISH OD)
G96 S260 M03
G00 X42. Z2.
G70 P100 Q200
G00 X80. Z50.
M30
%
"""
    res = backplot_gcode(lathe_nc, dialect="fanuc")
    assert res.valid, f"Unexpected issues: {res.issues}"
    assert "G71" in res.cycles_detected
    assert "G70" in res.cycles_detected
    t3_frames = [f for f in res.frames if f.tool_number == 3 and f.motion == "linear"]
    t4_frames = [f for f in res.frames if f.tool_number == 4 and f.motion == "linear"]
    assert len(t3_frames) >= 4
    assert len(t4_frames) >= 4
    # Finish tool T04 should replay exact Z=-25 and X=20 radius (diameter 40)
    assert abs(min(f.z for f in t4_frames) - (-25.0)) < 1e-3
    assert abs(max(f.x for f in t4_frames) - 20.0) < 1e-3
    assert abs(t3_frames[0].nose_radius - 0.8) < 1e-3
    assert abs(t4_frames[0].nose_radius - 0.4) < 1e-3

    # G92 coordinate preset + G92.1 cancel on mill
    g92_nc = """%
O3030
G17 G90 G21
T01 M06 ; D12.0 R0.5
G00 X100. Y40. Z10.
G92 X0. Y0.
G01 Z-2. F200.
G01 X10. Y5. F500.
G92.1
G01 X10. Y5. F500.
M30
%
"""
    res_g92 = backplot_gcode(g92_nc, dialect="fanuc")
    assert res_g92.valid
    assert "G92" in res_g92.cycles_detected
    cut_xy = [(f.x, f.y) for f in res_g92.frames if f.motion == "linear"]
    # Under G92 X0 Y0 at (100,40), G01 X10 Y5 -> world (110, 45); after G92.1 -> world (10, 5)
    assert any(abs(x - 110.0) < 1e-3 and abs(y - 45.0) < 1e-3 for x, y in cut_xy)
    assert any(abs(x - 10.0) < 1e-3 and abs(y - 5.0) < 1e-3 for x, y in cut_xy)

    # Missing G70 P.. Q.. range produces explicit error
    bad_g70 = "%\nO2026\nG18 G90\nG70 P500 Q600\nM30\n%\n"
    res_bad = backplot_gcode(bad_g70, dialect="fanuc")
    assert not res_bad.valid
    assert any(i.code == "G70_CONTOUR_NOT_FOUND" for i in res_bad.issues)

    # Lathe G92 S3000 (RPM clamp) and Fanuc Type A G92 X.. Z.. F.. threading pass
    lathe_g92 = "%\nO2027\nG18 G90 G99\nG92 S3000\nT0808 (60deg Thread)\nG00 X30. Z2.\nG92 X26. Z-20. F1.5\nM30\n%\n"
    res_lg92 = backplot_gcode(lathe_g92, dialect="fanuc")
    assert res_lg92.valid
    assert "G92_THREAD" in res_lg92.cycles_detected
    assert any(f.motion == "thread" and abs(f.z - (-20.0)) < 1e-3 for f in res_lg92.frames)


@pytest.mark.skipif(not HAS_RUST_SIM, reason="Rust Dexel required for comment-driven tool-diameter mesh test")
def test_backplotter_comment_tool_diameter_drives_dexel_volume() -> None:
    """Real parsed tool diameter (D20 vs D4) from comments must materially change removed Dexel volume."""
    tpl = """%
O4001
G90 G17 G21
T01 M06 ({comment})
G00 X-20. Y0. Z5.
G01 Z-4. F200.
G01 X20. Y0. F500.
G00 Z10.
M30
%
"""
    bounds = {"x_min": -35.0, "x_max": 35.0, "y_min": -25.0, "y_max": 25.0, "z_min": -10.0, "z_max": 0.0}
    res_small = backplot_gcode(tpl.format(comment="T01 D4.0 ENDMILL"), dialect="fanuc", include_mesh=True, stock_bounds=bounds)
    res_large = backplot_gcode(tpl.format(comment="T01 D20.0 ENDMILL"), dialect="fanuc", include_mesh=True, stock_bounds=bounds)
    assert res_small.valid and res_large.valid
    assert abs(res_small.frames[0].tool_radius - 2.0) < 1e-3
    assert abs(res_large.frames[0].tool_radius - 10.0) < 1e-3
    assert res_large.removed_volume_mm3 > res_small.removed_volume_mm3 * 2.5


# ---------------------------------------------------------------------------
# 2. Intelligent Feedrate Optimization
# ---------------------------------------------------------------------------
def test_feed_optimizer_corner_deceleration_and_small_arc_formula() -> None:
    """Verify collinear pre-corner split, exact F_prog = F_nom*(R_arc-R_tool)/R_arc, and modal restore."""
    tool = ToolSpec(
        id="T05",
        number=5,
        offset=5,
        name="Endmill D10",
        category=ToolCategory.ENDMILL,
        live_tool=True,
        diameter=10.0,
        flutes=4,
    )
    setup = SetupSpec(
        id="s1",
        name="Mill",
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=100.0, height=20.0),
    )

    # Square contour (40x40 mm, 90-deg sharp corners) + small internal arc R=8.0 (< 2.5*5=12.5) + air-cut retract
    blocks = [
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=15.0, feed=800.0, feed_mode="G98", live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=0.0, z=15.0, feed=800.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=40.0, z=15.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=8.0, y=40.0, z=15.0, live_tool=True),
        # Tight 90-deg CCW internal arc of radius R=8.0: F_prog = 800 * (8 - 5) / 8 = 300.0
        ToolpathBlock(motion=MotionType.ARC_CCW, x=0.0, y=32.0, z=15.0, r=8.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=15.0, live_tool=True),
        # Pure vertical air-cut retract above stock top (z=20)
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=24.0, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
    ]
    op_tp = OperationToolpath(
        operation_id="op_sq",
        operation_name="Square + Tight Arc",
        operation_kind="mill_2d_contour",
        tool_id="T05",
        tool_number=5,
        tool_offset=5,
        live_tool=True,
        blocks=blocks,
    )
    cfg = FeedOptimizerConfig(enabled=True, corner_angle_threshold_deg=35.0, min_corner_feed_ratio=0.45)
    summary = optimize_operation_feedrates(op_tp, tool, cfg, setup=setup)

    assert summary.corners_decelerated >= 3
    assert summary.arcs_compensated == 1
    assert summary.air_cuts_accelerated >= 1
    assert summary.lead_moves_modulated >= 1
    assert summary.peak_engagement_reduction_pct >= 30.0

    # Check exact internal arc feed formula: 800 * (8 - 5) / 8 = 300.0
    arc_blks = [b for b in op_tp.blocks if b.motion == MotionType.ARC_CCW]
    assert len(arc_blks) == 1
    assert arc_blks[0].feed is not None
    assert abs(arc_blks[0].feed - 300.0) < 1e-2

    # Check modal feed restoration right after the compensated arc
    arc_idx = op_tp.blocks.index(arc_blks[0])
    after_arc = op_tp.blocks[arc_idx + 1]
    assert after_arc.motion == MotionType.LINEAR
    assert after_arc.feed is not None and abs(after_arc.feed - 800.0) < 1e-2

    # Check air-cut vertical retract accelerated above nominal 800.0
    retract_blks = [b for b in op_tp.blocks if b.motion == MotionType.LINEAR and b.z is not None and b.z > 20.5]
    assert retract_blks and retract_blks[0].feed is not None and retract_blks[0].feed > 800.0

    # Verify collinearity of pre-corner split on (0,0)->(40,0): intermediate point must lie on y=0, z=15, 0<x<40
    on_first_edge = [
        b for b in op_tp.blocks
        if b.motion == MotionType.LINEAR and b.y is not None and abs(b.y) < 1e-4 and b.z == 15.0 and b.x is not None and 0.1 < b.x < 39.9
    ]
    assert len(on_first_edge) == 1
    mid_idx = op_tp.blocks.index(on_first_edge[0])
    tail_blk = op_tp.blocks[mid_idx + 1]
    assert abs((tail_blk.x or 0.0) - 40.0) < 1e-4
    assert tail_blk.feed is not None and tail_blk.feed < 800.0

    # Edge case: ultra-tight arc R_arc <= R_tool must clamp cleanly to min_arc_feed_ratio (never <= 0)
    tight_tp = OperationToolpath(
        operation_id="op_tight",
        operation_name="Tight Arc",
        operation_kind="mill_2d_contour",
        tool_id="T05",
        tool_number=5,
        tool_offset=5,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=10.0, feed=1000.0, feed_mode="G98", live_tool=True),
            ToolpathBlock(motion=MotionType.ARC_CCW, x=14.0, y=4.0, z=10.0, r=4.0, live_tool=True),
        ],
    )
    optimize_operation_feedrates(tight_tp, tool, cfg, setup=setup)
    arc_tight = [b for b in tight_tp.blocks if b.motion == MotionType.ARC_CCW][0]
    assert arc_tight.feed is not None and abs(arc_tight.feed - 350.0) < 1e-2

    # Edge case: threading operation must never have feed altered
    thread_tp = OperationToolpath(
        operation_id="op_thr",
        operation_name="Thread M20x1.5",
        operation_kind="lathe_od_thread",
        tool_id="T08",
        tool_number=8,
        tool_offset=8,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=12.0, z=2.0),
            ToolpathBlock(motion=MotionType.THREAD_PASS, x=9.5, z=-20.0, feed=1.5),
        ],
    )
    t_sum = optimize_operation_feedrates(thread_tp, tool, cfg, setup=setup)
    assert t_sum.corners_decelerated == 0 and t_sum.arcs_compensated == 0
    assert thread_tp.blocks[1].feed == 1.5


def test_feed_optimizer_zero_collisions_on_all_30_safety_gate_cases(tmp_path: Path) -> None:
    """Enable Intelligent Feedrate Optimization across all 30 Safety Gate cases -> 0 collisions & valid G-code."""
    cases = default_30_safety_gate_cases()
    assert len(cases) == 30
    report = run_safety_gate(tmp_path / "sg30_feedopt", cases=cases, optimize_feedrates=True)
    failed = [f"{c.case_id}: {c.failure_reasons}" for c in report.cases if not c.passed]
    assert report.all_passed, f"Safety Gate with FeedOptimizer failed: {failed}"
    assert report.passed_cases == 30
    assert all(c.collision_free and c.collision_count == 0 for c in report.cases)
    assert all(c.backplot_valid and c.backplot_matched and c.backplot_arc_errors == 0 for c in report.cases)


# ---------------------------------------------------------------------------
# 3. Extended Taylor Tool-Life & Manufacturing Cost Estimator
# ---------------------------------------------------------------------------
def test_taylor_tool_life_monotonicity_and_iso_groups() -> None:
    """Verify Vc * T^n * f^a * ap^b = C monotonicity across Vc, f, ap and ISO groups N > K > P > M > S."""
    steel = get_material("steel_45")
    t_base, n, a, b, c_eff = estimate_taylor_tool_life(200.0, 0.20, 2.0, steel, ToolCategory.TURNING_ROUGH)
    t_fast, _, _, _, _ = estimate_taylor_tool_life(260.0, 0.20, 2.0, steel, ToolCategory.TURNING_ROUGH)
    t_heavy_f, _, _, _, _ = estimate_taylor_tool_life(200.0, 0.35, 2.0, steel, ToolCategory.TURNING_ROUGH)
    t_heavy_ap, _, _, _, _ = estimate_taylor_tool_life(200.0, 0.20, 4.0, steel, ToolCategory.TURNING_ROUGH)

    assert 10.0 <= t_base <= 120.0
    assert t_fast < t_base
    assert t_heavy_f < t_base
    assert t_heavy_ap < t_base
    # Verify exact equation identity: Vc * T^n * f^a * ap^b ~= C_eff
    lhs = 200.0 * (t_base ** n) * (0.20 ** a) * (2.0 ** b)
    assert abs(lhs - c_eff) / c_eff < 0.02

    # At identical speed Vc=120, tool life must order: Aluminum (N) > Steel (P) > Stainless (M) > Titanium (S)
    t_al = estimate_taylor_tool_life(120.0, 0.18, 2.0, get_material("aluminum_6061"))[0]
    t_st = estimate_taylor_tool_life(120.0, 0.18, 2.0, get_material("steel_45"))[0]
    t_ss = estimate_taylor_tool_life(120.0, 0.18, 2.0, get_material("stainless_316l"))[0]
    t_ti = estimate_taylor_tool_life(120.0, 0.18, 2.0, get_material("titanium_vt6"))[0]
    t_in = estimate_taylor_tool_life(120.0, 0.18, 2.0, get_material("inconel_718"))[0]
    assert t_al > t_st > t_ss > t_ti >= t_in


def test_stock_volume_and_batch_economics_and_setup_sheet(tmp_path: Path) -> None:
    """Verify CYLINDER/HEX_BAR/BOX volumes, batch scaling, Palmgren-Miner wear & Setup Sheet en/ru."""
    v_cyl = compute_stock_volume_mm3(StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=80.0, face_allowance=2.0))
    assert abs(v_cyl - math.pi * 20.0 * 20.0 * 82.0) < 1.0

    v_hex = compute_stock_volume_mm3(StockSpec(kind=StockKind.HEX_BAR, diameter=32.0, length=60.0, face_allowance=1.0))
    assert abs(v_hex - (math.sqrt(3.0) * 0.5 * 32.0 * 32.0 * 61.0)) < 1.0

    v_box = compute_stock_volume_mm3(StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=25.0))
    assert abs(v_box - 200000.0) < 1.0

    step_path = tmp_path / "fitting.step"
    generate_fitting_step(step_path, FittingParams())
    loaded = load_part(step_path)
    analysis = analyze_part(loaded)
    proj = build_auto_project(analysis, part_file=str(step_path), machine_key="haas_sl30", postprocessor="haas")
    tps = calculate_project(proj, mesh=loaded.mesh)

    e_small = estimate_manufacturing_economics(proj, tps, CostParameters(batch_size=10, machine_hourly_rate=70.0))
    e_large = estimate_manufacturing_economics(proj, tps, CostParameters(batch_size=1000, machine_hourly_rate=70.0))

    assert e_small.num_setups == len(proj.setups)
    assert e_small.stock_mass_kg > 0.1
    assert e_small.total_cost_per_part > e_large.total_cost_per_part
    assert abs(e_small.setup_cost_per_part - e_large.setup_cost_per_part * 100.0) < 0.05
    assert abs(sum(e_large.cost_breakdown_pct.values()) - 100.0) <= 0.5
    assert len(e_small.tools) >= 3
    assert all(t.parts_per_edge >= 1 and t.effective_tool_life_min >= 1.0 for t in e_small.tools)

    # Setup Sheet JSON & HTML in EN and RU must include Taylor & Cost sections
    sd_en = build_setup_sheet_data(proj, tps, lang="en", cost_params=CostParameters(batch_size=50))
    assert sd_en.economics is not None and sd_en.economics["batch_size"] == 50

    html_en = generate_setup_sheet_html(proj, tps, lang="en", cost_params=CostParameters(batch_size=50))
    assert "Taylor Tool Life &amp; Part Manufacturing Cost Estimate" in html_en
    assert "Parts / Edge" in html_en

    html_ru = generate_setup_sheet_html(proj, tps, lang="ru", cost_params=CostParameters(batch_size=50))
    assert "Стойкость инструмента (Тейлор) и себестоимость обработки" in html_ru
    assert "Дет. / кромку" in html_ru

    # Verify Palmgren-Miner wear aggregation when one tool is shared across two operations
    shared_tool = ToolSpec(
        id="T_SHARED",
        number=5,
        offset=5,
        name="Shared Endmill D10",
        category=ToolCategory.ENDMILL,
        live_tool=True,
        diameter=10.0,
        flutes=4,
    )
    shared_setup = SetupSpec(
        id="s_shared",
        name="Shared Tool Setup",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=20.0, material="steel_45"),
        operations=[
            OperationSpec(id="op1", name="Pocket 1", kind=OperationKind.MILL_2D_POCKET, tool_id="T_SHARED"),
            OperationSpec(id="op2", name="Pocket 2", kind=OperationKind.MILL_2D_POCKET, tool_id="T_SHARED"),
        ],
    )
    shared_proj = ProjectSpec(
        name="Shared Tool Economics",
        machine_key="haas_vf2_mill",
        postprocessor="haas",
        tools=[shared_tool],
        setups=[shared_setup],
    )
    shared_tps = {
        "s_shared": SetupToolpath(
            setup_id="s_shared",
            setup_name="Shared Tool Setup",
            operations=[
                OperationToolpath(
                    operation_id="op1",
                    operation_name="Pocket 1",
                    operation_kind="mill_2d_pocket",
                    tool_id="T_SHARED",
                    tool_number=5,
                    tool_offset=5,
                    live_tool=True,
                    cutting_length_mm=500.0,
                    estimated_time_sec=63.0,
                ),
                OperationToolpath(
                    operation_id="op2",
                    operation_name="Pocket 2",
                    operation_kind="mill_2d_pocket",
                    tool_id="T_SHARED",
                    tool_number=5,
                    tool_offset=5,
                    live_tool=True,
                    cutting_length_mm=500.0,
                    estimated_time_sec=63.0,
                ),
            ],
        )
    }
    e_shared = estimate_manufacturing_economics(shared_proj, shared_tps)
    assert len(e_shared.operations) == 2
    assert len(e_shared.tools) == 1
    expected_wear = e_shared.operations[0].edge_wear_pct_per_part + e_shared.operations[1].edge_wear_pct_per_part
    assert abs(e_shared.tools[0].edge_wear_pct_per_part - expected_wear) < 0.01


# ---------------------------------------------------------------------------
# 4. REST API & Studio UI Contract Tests
# ---------------------------------------------------------------------------
def test_api_feed_optimization_economics_and_backplot_v2(tmp_path: Path) -> None:
    """Verify REST endpoints for feed-optimization toggle, economics calculation, backplot v2 & Studio HTML."""
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    # Generate pocket plate & plan with feed optimization enabled
    p = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()
    plan = client.post(
        "/api/projects/plan",
        json={
            "part_id": p["part_id"],
            "machine_key": "haas_vf2_mill",
            "postprocessor": "fanuc",
            "optimize_feedrates": True,
        },
    ).json()
    pid = plan["project_id"]
    assert plan["project"]["feed_optimization"]["enabled"] is True

    calc = client.post(f"/api/projects/{pid}/calculate").json()
    fo = calc["setups"][0]["feed_optimization"]
    assert fo is not None and fo["enabled"] is True
    assert fo["corners_decelerated"] > 0

    # Toggle feed optimization OFF via PUT /api/projects/{id}/feed-optimization
    upd = client.put(f"/api/projects/{pid}/feed-optimization", json={"enabled": False})
    assert upd.status_code == 200
    assert upd.json()["project"]["feed_optimization"]["enabled"] is False

    # Economics endpoint with custom batch & machine rate
    econ_r = client.get(f"/api/projects/{pid}/economics?batch_size=250&machine_hourly_rate=80&currency=EUR")
    assert econ_r.status_code == 200
    econ = econ_r.json()
    assert econ["batch_size"] == 250
    assert econ["currency"] == "EUR"
    assert econ["total_cost_per_part"] > 0
    assert econ["total_batch_cost"] > econ["total_cost_per_part"] * 200
    assert len(econ["tools"]) >= 1

    # Setup sheet HTML passes batch_size through
    ss_r = client.get(f"/api/projects/{pid}/setup-sheet?format=html&lang=ru&batch_size=250")
    assert ss_r.status_code == 200
    assert "250 шт" in ss_r.text

    # Backplot v2 endpoint with M98 + G52 + tool comment
    bp_r = client.post(
        "/api/gcode/backplot",
        json={
            "gcode": "%\nO0001\nG90 G17\nT05 M06 (T05 D10 ENDMILL)\nG52 X20 Y10\nM98 P1000 L2\nG52 X0 Y0\nM30\nO1000\nG01 X10 Y0 F500\nG01 X10 Y10\nM99\n%\n",
            "dialect": "fanuc",
            "include_mesh": False,
        },
    )
    assert bp_r.status_code == 200
    bp = bp_r.json()
    assert bp["valid"] is True
    assert bp["subprogram_calls"] == 2
    assert abs(bp["cutting_bounds"]["x_max"] - 30.0) < 1e-3
    assert abs(bp["cutting_bounds"]["y_max"] - 20.0) < 1e-3

    # Studio UI includes Feed Opt checkbox and economics/feed-opt cards
    index_html = client.get("/").text
    assert 'id="chkFeedOpt"' in index_html
    assert "/api/projects/{id}/economics" in index_html
