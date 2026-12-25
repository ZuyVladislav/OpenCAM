"""Tests for HSM adaptive/trochoidal pocket clearing, helical ramp entry, geometric Rest Machining & G02/G03 arc fitting."""

from __future__ import annotations

import math

from opencam.cam import calculate_setup, compute_rest_machining_regions, fit_arcs_to_blocks
from opencam.models.cldata import MotionType, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import default_mill_tool_library
from opencam.simulation import simulate_setup


def test_arc_fitting_compresses_circular_polyline_accurately():
    # Generate a 90-degree circular arc of radius 20mm discretized into 25 linear segments
    r = 20.0
    blocks = [ToolpathBlock(motion=MotionType.RAPID, x=r, y=0.0, z=5.0)]
    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=0.0, feed=300.0))
    for k in range(1, 26):
        ang = (math.pi / 2.0) * (k / 25.0)
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(r * math.cos(ang), 4),
                y=round(r * math.sin(ang), 4),
            )
        )

    fitted = fit_arcs_to_blocks(blocks, arc_tolerance_mm=0.01)
    arcs = [b for b in fitted if b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW}]
    assert len(arcs) >= 1
    assert arcs[0].motion == MotionType.ARC_CCW
    assert abs(arcs[0].r - 20.0) < 0.05
    assert arcs[0].i is not None and arcs[0].j is not None
    # Significant block compression (25 linear blocks -> 1..2 arc blocks)
    assert len(fitted) < len(blocks) // 4


def test_hsm_adaptive_pocket_helical_entry_and_zero_collisions():
    machine = get_machine_profile("haas_vf2_mill")
    tools = default_mill_tool_library()
    em12 = next(t for t in tools if t.id == "M02_ENDMILL_12")

    setup = SetupSpec(
        id="setup_hsm",
        name="HSM Adaptive Pocket",
        program_number=8001,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=25.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=25.0),
        operations=[
            OperationSpec(
                id="op_hsm",
                name="HSM Constant-Engagement Pocket",
                kind=OperationKind.MILL_HSM_ADAPTIVE,
                tool_id=em12.id,
                params={
                    "boundary": [(-32, -24), (32, -24), (32, 24), (-32, 24)],
                    "z_top": 25.0,
                    "z_bottom": 17.0,
                    "z_step": 4.0,
                    "z_safe": 38.0,
                    "max_engagement_deg": 45.0,
                    "ramp_angle_deg": 3.0,
                    "fit_arcs": True,
                },
            )
        ],
    )
    project = ProjectSpec(
        name="HSM Benchmark",
        machine_key="haas_vf2_mill",
        postprocessor="haas",
        tools=tools,
        setups=[setup],
    )

    stp = calculate_setup(setup, project)
    blocks = stp.operations[0].blocks

    # Verify helical ramp entry (ARC_CCW with descending Z) and HSM smoothing markers
    assert any(b.motion == MotionType.SMOOTHING_ON for b in blocks)
    assert any(b.motion == MotionType.SMOOTHING_OFF for b in blocks)
    assert any(b.motion == MotionType.ARC_CCW and b.z is not None for b in blocks)
    # Verify arc fitting produced G02/G03 blocks in XY corners
    assert sum(1 for b in blocks if b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW}) >= 4

    sim = simulate_setup(setup, stp, project, machine, include_mesh=True)
    assert sim.collision_free, f"HSM collisions: {sim.collisions}"
    assert sim.removed_volume_mm3 > 8_000.0


def test_geometric_rest_machining_targets_only_uncut_corners():
    boundary = [(-30.0, -20.0), (30.0, -20.0), (30.0, 20.0), (-30.0, 20.0)]
    # Previous D16 cutter leaves 4 sharp R8 corners; D6 cutter cleans only those 4 corners!
    zones = compute_rest_machining_regions(boundary, prev_tool_diameter=16.0, cur_tool_diameter=6.0)
    assert len(zones) == 4, f"Expected 4 corner rest zones, got {len(zones)}"
    # Every rest zone must sit near a corner, NOT across the empty pocket center (0, 0)
    for z in zones:
        c = z.centroid
        assert math.hypot(c.x, c.y) > 20.0

    machine = get_machine_profile("haas_vf2_mill")
    tools = default_mill_tool_library()
    ball6 = next(t for t in tools if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="setup_rest",
        name="Rest Corner Cleanup",
        program_number=8002,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=25.0),
        stock=StockSpec(kind=StockKind.BOX, width=100.0, depth=80.0, height=25.0),
        operations=[
            OperationSpec(
                id="op_rest",
                name="Rest Corner Machining D6 after D16",
                kind=OperationKind.MILL_REST_MACHINING,
                tool_id=ball6.id,
                params={
                    "boundary": boundary,
                    "prev_tool_diameter": 16.0,
                    "z_top": 25.0,
                    "z_bottom": 19.0,
                    "z_step": 3.0,
                    "z_safe": 38.0,
                },
            )
        ],
    )
    project = ProjectSpec(name="Rest Benchmark", machine_key="haas_vf2_mill", tools=tools, setups=[setup])
    stp = calculate_setup(setup, project)
    assert stp.operations[0].cutting_length_mm > 30.0
    # Verify no cutting blocks waste time cutting through the already-empty pocket center
    cut_pts = [
        (b.x, b.y)
        for b in stp.operations[0].blocks
        if b.motion == MotionType.LINEAR and b.x is not None and b.y is not None
    ]
    assert all(math.hypot(x, y) > 12.0 for x, y in cut_pts), "Rest machining should skip empty center!"

    sim = simulate_setup(setup, stp, project, machine, include_mesh=False)
    assert sim.collision_free, f"Rest machining collisions: {sim.collisions}"
