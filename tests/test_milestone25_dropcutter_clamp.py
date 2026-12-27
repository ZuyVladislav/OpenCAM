"""Regression test ensuring 3D DropCutter never drops below the stock floor Z."""

from __future__ import annotations

import pytest
import trimesh

from opencam.cam.milling import HAS_OCL, generate_3d_dropcutter_toolpath
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import default_mill_tool_library


@pytest.mark.skipif(not HAS_OCL, reason="opencamlib required")
def test_dropcutter_clamps_z_to_stock_floor() -> None:
    # Small cylinder centered on Z=[0, 5] inside a wider stock box -> corner misses geometry
    mesh = trimesh.creation.cylinder(radius=6.0, height=5.0, sections=24)
    mesh.apply_translation((0.0, 0.0, 2.5))
    tool = next(t for t in default_mill_tool_library() if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="setup_1",
        name="3-Axis Test",
        program_number=1001,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=5.0),
        stock=StockSpec(kind=StockKind.BOX, width=20.0, depth=20.0, height=5.0),
        operations=[],
    )
    op = OperationSpec(
        id="op_surf",
        name="3D Surface",
        kind=OperationKind.MILL_3D_DROPCUTTER,
        tool_id=tool.id,
        params={"stepover": 4.0, "sampling": 2.0, "z_safe": 15.0},
    )
    tp = generate_3d_dropcutter_toolpath(op, setup, tool, mesh=mesh)
    z_vals = [b.z for b in tp.blocks if b.z is not None and b.motion.value == "linear"]
    assert z_vals
    assert min(z_vals) >= 0.0
