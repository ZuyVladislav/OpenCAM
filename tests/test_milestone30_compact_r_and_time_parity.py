"""Tests for Milestone 30 compact 3+2 R-plane, time parity, and RU setup sheet localization."""
from __future__ import annotations

from opencam.models.cldata import CycleDrillData, MotionType, OperationToolpath, ToolpathBlock
from opencam.models.project import OperationKind
from opencam.reports.setup_sheet import _localize_op_name


def test_localize_op_name_ru_and_en() -> None:
    en = "01 3+2 Indexed Angled Hole #1 D7.137 (90deg)"
    assert _localize_op_name(en, "en") == en
    assert _localize_op_name(en, "ru") == "01 3+2 Наклонное отв. №1 Ø7.14 (90°)"
    assert _localize_op_name("02 3+2 Indexed Face #12 (15deg, C180deg)", "ru") == "02 3+2 Наклонная грань №12 (15°, C180°)"
    assert _localize_op_name("05 5-Axis Simultaneous RTCP Surface Finish", "ru") == "05 5-ось чистовая поверхность RTCP"


def test_drill_cycle_recompute_uses_mm_per_min_feed_for_live_tool() -> None:
    tp = OperationToolpath(
        operation_id="h1",
        operation_name="01 Hole",
        operation_kind=OperationKind.MILL_3PLUS2_INDEXED,
        tool_id="T08",
        tool_number=8,
        tool_offset=8,
        blocks=[
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                x=0.0,
                y=0.0,
                z=-15.0,
                live_tool=True,
                drill_cycle=CycleDrillData(
                    z_bottom=-15.0,
                    r_plane=5.0,
                    peck_q=4.0,
                    feed=120.0,
                    peck=True,
                ),
            )
        ],
    )
    tp.recompute_metrics()
    # Depth 20 mm at 120 mm/min = 10 s cutting (+ tool change 3 s + peck overhead 5*0.45 s)
    assert 12.0 <= tp.estimated_time_sec <= 20.0
