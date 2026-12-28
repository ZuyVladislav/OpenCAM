"""Unit tests for Milestone 29 inter-operation rapid/spindle dedup and setup sheet SVG layout."""
from __future__ import annotations

from opencam.cam.path_optimizer import optimize_setup_path
from opencam.models import (
    MotionType,
    OperationKind,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)


def test_optimize_setup_dedups_same_tool_redundant_z_and_spindle() -> None:
    def _op(oid: str) -> OperationToolpath:
        return OperationToolpath(
            operation_id=oid,
            operation_name=oid,
            operation_kind=OperationKind.MILL_3PLUS2_INDEXED,
            tool_id="T08",
            tool_number=8,
            tool_offset=8,
            blocks=[
                ToolpathBlock(
                    motion=MotionType.SPINDLE,
                    spindle_mode=SpindleMode.RPM,
                    spindle_speed=3600.0,
                    spindle_dir="CW",
                    live_tool=True,
                ),
                ToolpathBlock(motion=MotionType.RAPID, z=180.0, live_tool=True),
                ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=150.0, feed=200.0, live_tool=True),
                ToolpathBlock(motion=MotionType.RAPID, z=180.0, live_tool=True),
            ],
        )

    stp = SetupToolpath(setup_id="s1", setup_name="S1", operations=[_op("op1"), _op("op2"), _op("op3")])
    opt, stats = optimize_setup_path(stp)
    assert stats.rapids_merged >= 4
    # First op retains spindle start; ops 2 and 3 drop duplicate spindle & identical rapid Z180
    assert any(b.motion == MotionType.SPINDLE for b in opt.operations[0].blocks)
    assert not any(b.motion == MotionType.SPINDLE for b in opt.operations[1].blocks)
    assert not any(b.motion == MotionType.SPINDLE for b in opt.operations[2].blocks)
    assert len(opt.operations[1].blocks) == 2  # LINEAR + final RAPID Z180
