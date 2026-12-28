"""Regression tests for Milestone 28 shopfloor NC audit fixes across all 8 G-code dialects."""
from __future__ import annotations

import re

import pytest

from opencam.models import (
    MotionType,
    OperationKind,
    OperationSpec,
    OperationToolpath,
    ProjectSpec,
    SetupSpec,
    SetupToolpath,
    SpindleMode,
    StockKind,
    StockSpec,
    ToolCategory,
    ToolpathBlock,
    ToolSpec,
    get_machine_profile,
)
from opencam.postprocessors import get_postprocessor

ALL_GCODE_DIALECTS = [
    "baltsystem",
    "brother",
    "fanuc",
    "haas",
    "mazak",
    "okuma",
    "sinumerik",
    "syntec",
]


def _make_mill_project_and_tp(two_tools: bool = True) -> tuple[ProjectSpec, SetupSpec, SetupToolpath, object]:
    machine = get_machine_profile("haas_umc750_5axis")
    t1 = ToolSpec(id="T1", number=1, offset=1, name="FM50", category=ToolCategory.ENDMILL, diameter=50.0, live_tool=True)
    t2 = ToolSpec(id="T2", number=2, offset=2, name="EM12", category=ToolCategory.ENDMILL, diameter=12.0, live_tool=True)
    op1 = OperationSpec(id="op1", name="01 Face", kind=OperationKind.MILL_2D_CONTOUR, tool_id="T1")
    op2 = OperationSpec(id="op2", name="02 Profile", kind=OperationKind.MILL_2D_CONTOUR, tool_id="T2")
    setup = SetupSpec(
        id="s1",
        name="Setup 1",
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=100.0, height=30.0, material="steel_45"),
        operations=[op1, op2] if two_tools else [op1],
    )
    proj = ProjectSpec(id="p1", name="MillTest", machine_key=machine.key, tools=[t1, t2], setups=[setup])

    ops_tp = [
        OperationToolpath(
            operation_id="op1",
            operation_name="01 Face",
            operation_kind=OperationKind.MILL_2D_CONTOUR,
            tool_id="T1",
            tool_number=1,
            tool_offset=1,
            blocks=[
                ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
                ToolpathBlock(
                    motion=MotionType.SPINDLE,
                    spindle_mode=SpindleMode.LIVE,
                    spindle_speed=1800.0,
                    spindle_dir="CW",
                    live_tool=True,
                ),
                ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=40.0, live_tool=True),
                ToolpathBlock(motion=MotionType.LINEAR, x=50.0, y=0.0, z=28.0, feed=300.0, live_tool=True),
            ],
        )
    ]
    if two_tools:
        ops_tp.append(
            OperationToolpath(
                operation_id="op2",
                operation_name="02 Profile",
                operation_kind=OperationKind.MILL_2D_CONTOUR,
                tool_id="T2",
                tool_number=2,
                tool_offset=2,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2, live_tool=True),
                    ToolpathBlock(
                        motion=MotionType.SPINDLE,
                        spindle_mode=SpindleMode.LIVE,
                        spindle_speed=3200.0,
                        spindle_dir="CW",
                        live_tool=True,
                    ),
                    ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=40.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=20.0, z=25.0, feed=400.0, live_tool=True),
                ],
            )
        )
    stp = SetupToolpath(setup_id="s1", setup_name="Setup 1", operations=ops_tp)
    return proj, setup, stp, machine


@pytest.mark.parametrize("dialect", ALL_GCODE_DIALECTS)
def test_mill_live_spindle_emits_rpm_and_cancels_g43_before_toolchange(dialect: str) -> None:
    proj, setup, stp, machine = _make_mill_project_and_tp(two_tools=True)
    pp = get_postprocessor(dialect)
    code = pp.post_process(stp, machine, setup.wcs.code)

    # Verify spindle S... M03/M3 is emitted BEFORE the first G01 cutting move
    spindle_seen = False
    g1_seen = False
    g43_active = False
    for raw in code.splitlines():
        s = re.sub(r"\([^)]*\)", "", raw).split(";")[0].strip()
        if not s:
            continue
        if re.search(r"(?<![A-Z])S\d+", s) and re.search(r"\bM0?[34]\b", s):
            spindle_seen = True
        if re.search(r"\bG43(?:\.4)?\b", s):
            g43_active = True
        if re.search(r"\bG49\b", s):
            g43_active = False
        if re.search(r"\bM0?6\b", s) and dialect != "sinumerik":
            assert not g43_active, f"{dialect}: G43 still active before tool change line: {raw}"
        if re.search(r"\bG0?1\b", s):
            assert spindle_seen, f"{dialect}: G01 emitted before spindle start! Code:\n{code}"
            g1_seen = True
    assert g1_seen
