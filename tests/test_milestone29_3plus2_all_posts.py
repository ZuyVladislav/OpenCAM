"""Regression tests for Milestone 29 3+2 tilted working planes across all 9 postprocessors."""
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
from opencam.models.cldata import CycleDrillData
from opencam.postprocessors import get_postprocessor, verify_gcode

ALL_9_DIALECTS = [
    "baltsystem",
    "brother",
    "fanuc",
    "haas",
    "heidenhain",
    "mazak",
    "okuma",
    "sinumerik",
    "syntec",
]


def _make_3plus2_two_holes_setup() -> tuple[SetupSpec, SetupToolpath, object]:
    machine = get_machine_profile("dmu200_5axis")
    t1 = ToolSpec(id="T1", number=8, offset=8, name="D6.99", category=ToolCategory.DRILL, diameter=6.99, live_tool=True)
    op1 = OperationSpec(id="op1", name="01 3+2 Hole 1", kind=OperationKind.MILL_3PLUS2_INDEXED, tool_id="T1")
    op2 = OperationSpec(id="op2", name="02 3+2 Hole 2", kind=OperationKind.MILL_3PLUS2_INDEXED, tool_id="T1")
    setup = SetupSpec(
        id="s1",
        name="Setup 1",
        stock=StockSpec(kind=StockKind.BOX, width=300.0, depth=300.0, height=200.0, material="steel_45"),
        operations=[op1, op2],
    )
    _ = ProjectSpec(id="p1", name="3p2Test", machine_key=machine.key, tools=[t1], setups=[setup])

    def _hole_op(oid: str, name: str, x: float, y: float, z: float, tc: bool) -> OperationToolpath:
        blks: list[ToolpathBlock] = []
        if tc:
            blks.append(ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=8, tool_offset=8, live_tool=True))
            blks.append(
                ToolpathBlock(
                    motion=MotionType.SPINDLE,
                    spindle_mode=SpindleMode.RPM,
                    spindle_speed=3600.0,
                    spindle_dir="CW",
                    live_tool=True,
                )
            )
        blks.extend(
            [
                ToolpathBlock(
                    motion=MotionType.TILTED_PLANE_ON,
                    x=x,
                    y=y,
                    z=z,
                    a=90.0,
                    c=0.0,
                    tool_axis=(0.0, -1.0, 0.0),
                ),
                ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=40.0, live_tool=True),
                ToolpathBlock(
                    motion=MotionType.DRILL_CYCLE,
                    x=0.0,
                    y=0.0,
                    z=-12.0,
                    live_tool=True,
                    drill_cycle=CycleDrillData(
                        z_bottom=-12.0,
                        r_plane=25.0,
                        peck_q=4.0,
                        feed=120.0,
                        retract_mode="chip_breaking",
                    ),
                ),
                ToolpathBlock(motion=MotionType.TILTED_PLANE_OFF),
            ]
        )
        return OperationToolpath(
            operation_id=oid,
            operation_name=name,
            operation_kind=OperationKind.MILL_3PLUS2_INDEXED,
            tool_id="T1",
            tool_number=8,
            tool_offset=8,
            blocks=blks,
        )

    stp = SetupToolpath(
        setup_id="s1",
        setup_name="Setup 1",
        operations=[
            _hole_op("op1", "01 3+2 Hole 1", -120.65, -123.19, 81.28, tc=True),
            _hole_op("op2", "02 3+2 Hole 2", 120.65, -123.19, 81.28, tc=False),
        ],
    )
    return setup, stp, machine


@pytest.mark.parametrize("dialect", ALL_9_DIALECTS)
def test_3plus2_tilted_plane_distinct_origins_all_9_posts(dialect: str) -> None:
    setup, stp, machine = _make_3plus2_two_holes_setup()
    code = get_postprocessor(dialect).post_process(stp, machine, setup.wcs.code)
    vr = verify_gcode(code, dialect=dialect, machine=machine)
    assert vr.valid, f"{dialect}: verify failed: {vr.issues}"
    assert vr.tilted_plane_balanced is True

    if dialect == "sinumerik":
        assert code.count("CYCLE800(") >= 4  # 2 ON + 2 OFF
        assert "-120.65" in code and "120.65" in code
    elif dialect == "heidenhain":
        assert code.count("PLANE SPATIAL") == 2
        assert code.count("PLANE RESET") == 2
        assert "-120.65" in code and "+120.65" in code
    else:
        assert code.count("G68.2") == 2
        assert code.count("G53.1") == 2
        assert code.count("G69") == 2
        assert "-120.65" in code and "120.65" in code
        assert re.search(r"G68\.2\s+X-120\.65\s+Y-123\.19\s+Z81\.28", code)
        assert re.search(r"G68\.2\s+X120\.65\s+Y-123\.19\s+Z81\.28", code)


def test_verifier_catches_duplicate_drill_without_tilted_plane() -> None:
    bad_nc = "\n".join(
        [
            "; Balt-System NC-310",
            "G17 G71 G40 G80 G90 G94 G54",
            "T08.08 M06",
            "G97 S3600 M03",
            "G83 X0. Y0. Z-11.43 R109.56 Q4. F120.",
            "G80",
            "G83 X0. Y0. Z-11.43 R109.56 Q4. F120.",
            "G80",
            "M30",
        ]
    )
    vr = verify_gcode(bad_nc, dialect="baltsystem")
    assert not vr.valid
    assert any(it.code == "DUPLICATE_DRILL_SAME_POSE" for it in vr.issues)
