"""Milestone 13 verification tests: deep 3D mold kernel (rest, steep & shallow, spiral morph, L/D>5 guard)."""

from __future__ import annotations

import math

from opencam.cam import (
    Mold3DConfig,
    check_holder_clearance_deep_cavity,
    generate_3d_rest_machining_toolpath,
    generate_spiral_morph_finish_toolpath,
    generate_steep_and_shallow_toolpath,
)
from opencam.models.cldata import SetupToolpath
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode


def _mold_cavity_fn(x: float, y: float) -> float:
    """Smooth elliptical deep mold cavity with steep rim and shallow floor."""
    r = math.hypot(x / 24.0, y / 18.0)
    if r >= 1.0:
        return 0.0
    return -24.0 * math.cos(r * math.pi / 2.0) ** 1.35


def test_mold_3d_rest_steep_shallow_and_spiral_morph() -> None:
    cfg = Mold3DConfig(
        x_min=-26.0, x_max=26.0, y_min=-20.0, y_max=20.0,
        z_safe=15.0, grid_step_mm=4.0, stepover_mm=4.0, z_step_mm=4.0,
        prev_tool_radius_mm=6.0, tool_radius_mm=2.5, min_rest_mm=0.1,
    )
    tp_rest, n_rest = generate_3d_rest_machining_toolpath(_mold_cavity_fn, cfg)
    assert n_rest > 10
    assert tp_rest.cutting_length_mm > 0

    tp_ss, ss_stats = generate_steep_and_shallow_toolpath(_mold_cavity_fn, cfg)
    assert ss_stats["shallow_points"] > 0
    assert tp_ss.cutting_length_mm > 0

    tp_sp = generate_spiral_morph_finish_toolpath(_mold_cavity_fn, cfg, turns=6, points_per_turn=20)
    assert tp_sp.cutting_length_mm > 0

    for tp in (tp_rest, tp_ss, tp_sp):
        stp = SetupToolpath(setup_id="s1", setup_name="Mold", operations=[tp])
        for dialect, mkey in [("fanuc", "haas_vf2_mill"), ("baltsystem", "baltsystem_nc310_mill")]:
            m = get_machine_profile(mkey)
            nc = get_postprocessor(dialect).post_process(stp, m)
            rep = verify_gcode(nc, dialect=dialect, machine=m)
            assert rep.valid, f"{tp.operation_id}/{dialect} invalid: {rep.issues}"
            bp = backplot_gcode(nc, dialect=dialect, machine=m)
            assert bp.valid, f"{tp.operation_id}/{dialect} backplot invalid: {bp.issues}"


def test_deep_cavity_holder_clearance_ld_guard() -> None:
    cfg = Mold3DConfig(x_min=-20.0, x_max=20.0, y_min=-15.0, y_max=15.0, z_safe=10.0)
    tp_sp = generate_spiral_morph_finish_toolpath(_mold_cavity_fn, cfg, turns=4, points_per_turn=16)

    # Short stickout hits cavity rim
    short = check_holder_clearance_deep_cavity(tp_sp, _mold_cavity_fn, tool_diameter_mm=6.0, stickout_mm=16.0, holder_radius_mm=18.0)
    assert not short.collision_free
    assert short.recommended_min_stickout_mm > 16.0

    # Deep stickout (L/D > 5) clears rim and raises warning
    long_rep = check_holder_clearance_deep_cavity(tp_sp, _mold_cavity_fn, tool_diameter_mm=6.0, stickout_mm=36.0, holder_radius_mm=18.0)
    assert long_rep.deep_cavity_warning is True
    assert long_rep.l_over_d_ratio == 6.0
    assert long_rep.collision_free is True
