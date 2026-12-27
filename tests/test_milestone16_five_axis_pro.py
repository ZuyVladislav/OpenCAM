"""Milestone 16 verification tests: continuous 5-axis Flowline/Swarf Pro, G93 & singularity avoidance (v3.9.5)."""

from __future__ import annotations

import math

from opencam.cam import (
    FiveAxisProConfig,
    apply_singularity_avoidance,
    generate_flowline_5axis_toolpath,
    generate_swarf_pro_toolpath,
)
from opencam.models.cldata import MotionType, SetupToolpath, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode


def _blade_surface(u: float, v: float) -> tuple[float, float, float]:
    """Twisted turbine-blade-like parametric surface for continuous 5-axis flowline testing."""
    x = -25.0 + 50.0 * u
    y = -12.0 + 24.0 * v + 4.0 * math.sin(u * math.pi)
    z = 8.0 * math.cos(u * math.pi * 0.5) + 5.0 * (v - 0.5) * math.sin(u * math.pi)
    return (x, y, z)


def test_flowline_and_swarf_pro_with_g93_feed() -> None:
    cfg = FiveAxisProConfig(u_steps=16, v_passes=4, lead_angle_deg=6.0, z_safe=50.0)
    tp_flow, st_flow = generate_flowline_5axis_toolpath(_blade_surface, cfg)
    assert tp_flow.is_5axis is True
    assert st_flow.blocks_checked > 0
    g93_blocks = [b for b in tp_flow.blocks if b.motion == MotionType.LINEAR]
    assert all(b.feed_mode == "G93" and (b.feed or 0.0) > 0.0 for b in g93_blocks)

    rail_b = [(20.0 * math.cos(k * math.pi / 12.0), 20.0 * math.sin(k * math.pi / 12.0), 0.0) for k in range(13)]
    rail_t = [(16.0 * math.cos(k * math.pi / 12.0), 16.0 * math.sin(k * math.pi / 12.0), 18.0) for k in range(13)]
    tp_swarf, st_swarf = generate_swarf_pro_toolpath(rail_b, rail_t, cfg)
    assert tp_swarf.is_5axis is True
    assert st_swarf.blocks_checked > 0

    mach = get_machine_profile("dmu50_5axis")
    for tp in (tp_flow, tp_swarf):
        stp = SetupToolpath(setup_id="s5", setup_name="5AX", operations=[tp])
        nc = get_postprocessor("sinumerik").post_process(stp, mach)
        rep = verify_gcode(nc, dialect="sinumerik", machine=mach)
        assert rep.valid, f"{tp.operation_id} sinumerik invalid: {rep.issues}"


def test_singularity_avoidance_unwraps_and_damps_pole_spike() -> None:
    blocks = [
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=0.0, b=1.0, c=175.0, live_tool=True),
        ToolpathBlock(motion=MotionType.LINEAR, x=1.0, y=0.0, z=0.0, b=0.8, c=-178.0, live_tool=True),  # unwrap +7 deg
        ToolpathBlock(motion=MotionType.LINEAR, x=2.0, y=0.0, z=0.0, b=0.5, c=-90.0, live_tool=True),   # pole spike -> damped
    ]
    out, stats = apply_singularity_avoidance(blocks, singularity_cone_deg=3.0, max_c_step_deg=10.0)
    assert stats.c_unwraps >= 1
    assert stats.singular_points_smoothed >= 1
    assert stats.max_c_step_after_deg <= 10.001
    assert out[-1].c is not None
