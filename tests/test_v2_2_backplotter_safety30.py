"""Milestone v2.2 tests: Independent NC Backplotter (8 dialects), Helical 90-deg Arcs,
3+ Wall Pencil Miter, Exact Block-to-Gantt Sync on G71/G76, REST Backplot API, and 30-Part Safety Gate.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from opencam.api import create_app
from opencam.benchmarks import (
    default_20_safety_gate_cases,
    default_30_safety_gate_cases,
    run_safety_gate,
)
from opencam.cam.hsm import _compute_pencil_vertex_offset, _emit_helical_ramp_entry
from opencam.models import ToolCategory, ToolSpec
from opencam.models.cldata import (
    CoolantMode,
    CycleDrillData,
    CycleRoughTurnData,
    CycleThreadData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.postprocessors import PostProcessorConfig, get_postprocessor
from opencam.simulation import (
    SUPPORTED_BACKPLOT_DIALECTS,
    backplot_gcode,
    compare_backplot_to_toolpath,
    detect_gcode_dialect,
    simulate_dual_turret_gantt,
    simulate_setup,
)


# ---------------------------------------------------------------------------
# 1. Helical 90-degree quarter arcs (no chord > 2*R on fractional centers)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("cx", "cy", "helix_r"),
    [
        (13.337, -7.819, 1.773),
        (-21.664, 9.413, 2.347),
        (0.123, 0.456, 4.129),
        (33.333, -16.667, 0.851),
    ],
)
def test_helical_ramp_entry_uses_90_deg_quarter_arcs_valid_in_r_format(
    cx: float,
    cy: float,
    helix_r: float,
) -> None:
    blocks: list[ToolpathBlock] = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, comment="Endmill D10"),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4000),
    ]
    end_xy = _emit_helical_ramp_entry(
        blocks=blocks,
        cx=cx,
        cy=cy,
        helix_r=helix_r,
        z_start=20.0,
        z_target=14.0,
        z_safe=32.0,
        ramp_angle_deg=3.0,
        ramp_feed=280.0,
        coolant_first=True,
    )
    assert math.hypot(end_xy[0] - (cx + helix_r), end_xy[1] - cy) < 0.01

    arc_blocks = [b for b in blocks if b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW}]
    assert len(arc_blocks) >= 4
    assert len(arc_blocks) % 4 == 0  # Clean return to start point in 90-deg quarters

    stp = SetupToolpath(
        setup_id="setup_helix",
        setup_name="Helical Quarter Arc Test",
        program_number=4100,
        operations=[
            OperationToolpath(
                operation_id="op_helix",
                operation_name="Helical Entry",
                operation_kind="mill_hsm_adaptive",
                tool_id="T02",
                tool_number=2,
                tool_offset=2,
                live_tool=True,
                blocks=blocks,
            )
        ],
    )
    mach = get_machine_profile("haas_vf2_mill")
    for dialect in ("haas", "fanuc", "sinumerik", "brother", "heidenhain"):
        post = get_postprocessor(dialect)
        nc = post.post_process(stp, mach, config=PostProcessorConfig(arc_format="R"))
        bp = backplot_gcode(nc, dialect=dialect, machine=mach)
        assert bp.valid, f"Helical R-format failed in {dialect}: {bp.issues}"
        assert bp.arcs_count == len(arc_blocks)
        for arc in bp.arcs:
            assert arc.valid
            assert arc.sweep_deg <= 95.0, f"Expected ~90-deg quarter arc, got {arc.sweep_deg} deg"
            assert arc.chord <= 2.0 * arc.radius - 0.1 * arc.radius
        cmp_r = compare_backplot_to_toolpath(bp, stp, mach)
        assert cmp_r.passed, f"Backplot/CLData mismatch in {dialect}: {cmp_r.issues}"


# ---------------------------------------------------------------------------
# 2. 3+ converging sloped walls in _compute_pencil_vertex_offset
# ---------------------------------------------------------------------------
def _make_constraint(na: np.ndarray, nb: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    na_u = na / np.linalg.norm(na)
    nb_u = nb / np.linalg.norm(nb)
    bis = na_u + nb_u
    bis_u = bis / np.linalg.norm(bis)
    cos_h = max(0.2, float(np.dot(bis_u, na_u)))
    return (bis_u, cos_h, na_u, nb_u)


def test_pencil_vertex_offset_3_and_4_converging_sloped_walls_gouge_free() -> None:
    eff_r = 3.0
    # 3 converging sloped walls (45-deg trihedral pyramid apex)
    ang_rad = math.radians(45.0)
    ca, sa = math.cos(ang_rad), math.sin(ang_rad)
    n3 = [
        np.array([sa * math.cos(math.radians(a)), sa * math.sin(math.radians(a)), ca], dtype=np.float64)
        for a in (0.0, 120.0, 240.0)
    ]
    cons3 = [_make_constraint(n3[0], n3[1]), _make_constraint(n3[1], n3[2]), _make_constraint(n3[2], n3[0])]

    dx, dy, dz_tip = _compute_pencil_vertex_offset(cons3, eff_r=eff_r, is_ball=True)
    ball_center_off = np.array([dx, dy, dz_tip + eff_r], dtype=np.float64)
    for idx, nk in enumerate(n3):
        clearance = float(np.dot(ball_center_off, nk))
        assert clearance >= eff_r, f"Ball gouged sloped wall {idx}: dot={clearance:.4f} < {eff_r}"

    # 3 asymmetric converging sloped walls (non-symmetric angles: 0, 75, 160 deg)
    n3_asym = [
        np.array([math.sin(math.radians(55.0)) * math.cos(math.radians(0.0)), math.sin(math.radians(55.0)) * math.sin(math.radians(0.0)), math.cos(math.radians(55.0))]),
        np.array([math.sin(math.radians(60.0)) * math.cos(math.radians(75.0)), math.sin(math.radians(60.0)) * math.sin(math.radians(75.0)), math.cos(math.radians(60.0))]),
        np.array([math.sin(math.radians(50.0)) * math.cos(math.radians(150.0)), math.sin(math.radians(50.0)) * math.sin(math.radians(150.0)), math.cos(math.radians(50.0))]),
    ]
    cons3_asym = [_make_constraint(n3_asym[0], n3_asym[1]), _make_constraint(n3_asym[1], n3_asym[2])]
    dx_a, dy_a, dz_a = _compute_pencil_vertex_offset(cons3_asym, eff_r=eff_r, is_ball=True)
    bc_asym = np.array([dx_a, dy_a, dz_a + eff_r], dtype=np.float64)
    for idx, nk in enumerate(n3_asym):
        nk_u = nk / np.linalg.norm(nk)
        assert float(np.dot(bc_asym, nk_u)) >= eff_r, f"Asymmetric 3-wall ball gouge on wall {idx}"

    # Flat endmill touching 3 converging walls in XY (0, 50, 100 deg -> 80-deg corner, exact gouge-free miter)
    n3_flat = [
        np.array([math.sin(math.radians(60.0)) * math.cos(math.radians(a)), math.sin(math.radians(60.0)) * math.sin(math.radians(a)), math.cos(math.radians(60.0))])
        for a in (0.0, 50.0, 100.0)
    ]
    cons3_flat = [_make_constraint(n3_flat[0], n3_flat[1]), _make_constraint(n3_flat[1], n3_flat[2])]
    dx_f, dy_f, dz_f = _compute_pencil_vertex_offset(cons3_flat, eff_r=eff_r, is_ball=False)
    assert dz_f == 0.0
    d_xy = np.array([dx_f, dy_f], dtype=np.float64)
    for idx, nk in enumerate(n3_flat):
        nxy = nk[:2] / np.linalg.norm(nk[:2])
        assert float(np.dot(d_xy, nxy)) >= eff_r - 1e-4, f"Flat endmill gouged wall {idx}: {float(np.dot(d_xy, nxy)):.4f}"

    # Acute 30-deg wedge (0, 75, 150 deg) stays safely bounded by miter clamp
    dx_ac, dy_ac, _ = _compute_pencil_vertex_offset(cons3_asym, eff_r=eff_r, is_ball=False)
    assert math.hypot(dx_ac, dy_ac) <= (eff_r + 0.005) * 2.5 + 1e-4

    # 4 converging sloped walls (square pyramid pit)
    n4 = [
        np.array([sa * math.cos(math.radians(a)), sa * math.sin(math.radians(a)), ca], dtype=np.float64)
        for a in (0.0, 90.0, 180.0, 270.0)
    ]
    cons4 = [_make_constraint(n4[i], n4[(i + 1) % 4]) for i in range(4)]
    dx4, dy4, dz4 = _compute_pencil_vertex_offset(cons4, eff_r=eff_r, is_ball=True)
    bc4 = np.array([dx4, dy4, dz4 + eff_r], dtype=np.float64)
    for idx, nk in enumerate(n4):
        assert float(np.dot(bc4, nk)) >= eff_r, f"4-wall pyramid ball gouge on wall {idx}"


# ---------------------------------------------------------------------------
# 3. Exact block_index in multichannel_gantt.segments & G71/G76 1-to-1 sync
# ---------------------------------------------------------------------------
def test_multichannel_gantt_exact_block_index_sync_on_g71_and_g76() -> None:
    mach = get_machine_profile("dual_turret_subspindle")
    setup = SetupSpec(
        id="setup_mc_g71_g76",
        name="Dual-Turret G71+G76 Block Sync",
        wcs=WorkpieceCoordinateSystem(code="G54", part_z_length=70.0, chuck_z_limit=-65.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=44.0, length=80.0, face_allowance=1.0),
    )
    tools = [
        ToolSpec(id="T01", number=1, offset=1, name="CNMG OD", category=ToolCategory.TURNING_ROUGH, diameter=12.0, nose_radius=0.8),
        ToolSpec(id="T02", number=2, offset=2, name="Thread 60", category=ToolCategory.THREADING, diameter=12.0, nose_radius=0.2),
        ToolSpec(id="T03", number=3, offset=3, name="Drill D10", category=ToolCategory.DRILL, diameter=10.0),
    ]
    proj = ProjectSpec(
        name="MC G71/G76 Sync",
        machine_key="dual_turret_subspindle",
        postprocessor="sinumerik",
        tools=tools,
        setups=[setup],
    )

    # CH1: G71 rough cycle (block 3 -> expands to many Gantt passes, 3 SimulationFrames)
    #      + WAITM(10) (block 4) + G76 thread cycle (block 5 -> many Gantt passes, 1 SimulationFrame)
    #      + post-G76 linear finish retract (block 6)
    ch1_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, channel=1),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1200, channel=1),
        ToolpathBlock(motion=MotionType.RAPID, x=23.0, z=2.0, channel=1),
        ToolpathBlock(
            motion=MotionType.ROUGH_CYCLE,
            channel=1,
            rough_cycle=CycleRoughTurnData(
                depth_of_cut=1.5,
                retract=0.5,
                allowance_x=0.4,
                allowance_z=0.1,
                feed=0.22,
                profile_points=[(12.0, 0.0), (14.0, -2.0), (14.0, -30.0), (21.0, -30.0)],
            ),
        ),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=10, channel=1),
        ToolpathBlock(
            motion=MotionType.THREAD_PASS,
            channel=1,
            thread_cycle=CycleThreadData(
                major_diameter=28.0,
                minor_diameter=26.1,
                pitch=1.5,
                depth=0.95,
                first_cut=0.25,
                min_cut=0.08,
                spring_passes=2,
                z_start=2.0,
                z_end=-24.0,
                use_g76=True,
            ),
        ),
        ToolpathBlock(motion=MotionType.LINEAR, x=23.0, z=-24.0, feed=0.15, channel=1),
    ]
    # CH2: Longer drilling op before WAITM(10) so CH1 waits at barrier 10!
    ch2_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=3, channel=2),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=800, channel=2),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, z=5.0, channel=2),
        ToolpathBlock(
            motion=MotionType.DRILL_CYCLE,
            channel=2,
            drill_cycle=CycleDrillData(z_bottom=-45.0, r_plane=2.0, peck_q=4.0, feed=0.08),
        ),
        ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=10, channel=2),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, z=25.0, channel=2),
    ]
    stp = SetupToolpath(
        setup_id=setup.id,
        setup_name=setup.name,
        program_number=4200,
        operations=[
            OperationToolpath(
                operation_id="op_ch1_g71_g76",
                operation_name="CH1 G71 + G76",
                operation_kind="lathe_od_rough",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                channel=1,
                blocks=ch1_blocks,
            ),
            OperationToolpath(
                operation_id="op_ch2_drill",
                operation_name="CH2 Deep Drill",
                operation_kind="lathe_drill",
                tool_id="T03",
                tool_number=3,
                tool_offset=3,
                channel=2,
                blocks=ch2_blocks,
            ),
        ],
    )

    gantt = simulate_dual_turret_gantt(stp, machine=mach, setup=setup)
    assert gantt.is_multichannel is True
    assert all(seg.block_index is not None for seg in gantt.segments)

    g71_segs = [s for s in gantt.segments if s.op_id == "op_ch1_g71_g76" and s.block_index == 3]
    g76_segs = [s for s in gantt.segments if s.op_id == "op_ch1_g71_g76" and s.block_index == 5]
    post_g76_segs = [s for s in gantt.segments if s.op_id == "op_ch1_g71_g76" and s.block_index == 6]
    assert len(g71_segs) >= 4, "G71 should expand into multiple Gantt cut/retract segments"
    assert len(g76_segs) >= 4, "G76 should expand into multiple Gantt pass/retract segments"
    assert len(post_g76_segs) == 1

    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False)
    g71_frames = [f for f in sim.frames if f.op_id == "op_ch1_g71_g76" and f.block_index == 3]
    g76_frames = [f for f in sim.frames if f.op_id == "op_ch1_g71_g76" and f.block_index == 5]
    post_frames = [f for f in sim.frames if f.op_id == "op_ch1_g71_g76" and f.block_index == 6]
    assert len(g71_frames) >= 4
    assert len(g76_frames) == 1
    assert len(post_frames) == 1

    # Verify exact 1-to-1 block window alignment without G71/G76 pass-count drift
    assert abs(g71_frames[0].t_start_sec - g71_segs[0].t_start) < 0.01
    assert abs(g71_frames[-1].t_sec - g71_segs[-1].t_end) < 0.01
    assert abs(g76_frames[0].t_start_sec - g76_segs[0].t_start) < 0.01
    assert abs(g76_frames[0].t_sec - g76_segs[-1].t_end) < 0.01
    assert abs(post_frames[0].t_start_sec - post_g76_segs[0].t_start) < 0.01
    assert abs(post_frames[0].t_sec - post_g76_segs[0].t_end) < 0.01

    # Barrier 10 release time must strictly separate G71 and G76
    b10 = next(b for b in gantt.sync_barriers if b.sync_code == 10)
    assert g71_frames[-1].t_sec <= b10.t_release + 0.01
    assert g76_frames[0].t_start_sec >= b10.t_release - 0.01


# ---------------------------------------------------------------------------
# 4. Independent NC Backplotter across all 8 dialects + Modalities + Fault Injection
# ---------------------------------------------------------------------------
def test_backplotter_modalities_g90_g91_planes_and_diamon_diamof() -> None:
    # G90/G91 incremental + G17/G18/G19 arcs
    nc_mill = """
%
O5001 (MODAL TEST)
G17 G90 G94
T01 M06
S3000 M03
G00 X0. Y0. Z10.
G01 Z-2. F300.
G91
G01 X10.
G01 Y5.
G90
G03 X20. Y15. R10.
G18
G02 X30. Z-2. R5.
G19
G03 Y25. Z-2. R5.
G00 Z25.
M30
%
"""
    bp = backplot_gcode(nc_mill, dialect="fanuc", include_mesh=True)
    assert bp.valid, f"Unexpected issues: {bp.issues}"
    assert bp.arcs_count == 3
    assert [a.plane for a in bp.arcs] == ["G17", "G18", "G19"]
    assert abs(bp.cutting_bounds.x_max - 30.0) < 0.05
    assert abs(bp.cutting_bounds.y_max - 25.0) < 0.05
    assert len(bp.mesh_vertices) > 0 and bp.removed_volume_mm3 > 0.0

    # HAAS G112 radial X vs Fanuc G12.1 diametral X vs Sinumerik TRANSMIT + DIAMOF
    nc_haas_g112 = """
%
O5002
G18 G90
T0101
G00 X40. Z5.
G01 X30. Z-10. F0.2
G112
G01 X15. C0. Z-5. F200.
G01 X15. C10.
G113
M30
%
"""
    bp_haas = backplot_gcode(nc_haas_g112, dialect="haas", include_mesh=True)
    assert bp_haas.valid
    assert "G112" in bp_haas.cycles_detected
    # Outside G112: X30. is diameter -> radius 15.0; inside G112: X15. is radial -> radius 15.0!
    assert abs(bp_haas.cutting_bounds.x_max - 15.0) < 0.05
    assert abs(bp_haas.cutting_bounds.y_max - 10.0) < 0.05
    assert len(bp_haas.mesh_vertices) > 0

    nc_sinu_transmit = """
; SINUMERIK TRANSMIT + DIAMOF
G18 G71 G90 G95 DIAMON G54
T="T1" D1
G0 X40. Z5.
G1 X30. Z-10. F0.2
TRANSMIT
DIAMOF
G17
G1 X15. Y0. Z-5. F200.
G1 X15. Y10.
TRAFOOF
DIAMON
G18
M30
"""
    bp_sinu = backplot_gcode(nc_sinu_transmit, dialect="auto")
    assert bp_sinu.dialect == "sinumerik"
    assert bp_sinu.valid
    assert abs(bp_sinu.cutting_bounds.x_max - 15.0) < 0.05
    assert abs(bp_sinu.cutting_bounds.y_max - 10.0) < 0.05


def test_backplotter_rejects_broken_arcs_and_catches_postprocessor_faults() -> None:
    # 1. Broken R-format arc: chord = 20 mm > 2*R = 10 mm
    bad_r = "%\nO9001\nG17 G90\nG00 X0. Y0. Z5.\nG01 Z-1. F200.\nG02 X20. Y0. R5.\nM30\n%\n"
    bp_r = backplot_gcode(bad_r, dialect="haas")
    assert not bp_r.valid
    assert any(i.code == "ARC_RADIUS_TOO_SMALL" for i in bp_r.issues)

    # 2. Broken I/J arc: r_start = 10 mm, r_end = 15 mm
    bad_ij = "%\nO9002\nG17 G90\nG00 X10. Y0. Z5.\nG01 Z-1. F200.\nG03 X0. Y15. I-10. J0.\nM30\n%\n"
    bp_ij = backplot_gcode(bad_ij, dialect="fanuc")
    assert not bp_ij.valid
    assert any(i.code == "ARC_CENTER_MISMATCH" for i in bp_ij.issues)

    # 3. Cross-verification catches 2x X-scale bug & Z sign inversion
    mach = get_machine_profile("haas_sl30")
    stp = SetupToolpath(
        setup_id="s1",
        setup_name="Fault Injection",
        program_number=9010,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="OD Turn",
                operation_kind="lathe_od_finish",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1),
                    ToolpathBlock(motion=MotionType.RAPID, x=18.0, z=2.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=15.0, z=0.0, feed=0.15),
                    ToolpathBlock(motion=MotionType.LINEAR, x=15.0, z=-25.0),
                ],
            )
        ],
    )
    # Bug A: forgot 2x diameter multiplier -> outputs X15. instead of X30. -> backplot reads radius 7.5 vs CLData 15.0
    bug_2x_nc = "%\nO9010\nG18 G90\nT0101\nG00 X18. Z2.\nG01 X15. Z0. F0.15\nG01 Z-25.\nM30\n%\n"
    cmp_2x = compare_backplot_to_toolpath(backplot_gcode(bug_2x_nc, dialect="haas", machine=mach), stp, mach)
    assert not cmp_2x.passed
    assert any(i.code == "X_DIAMETER_SCALE_MISMATCH" for i in cmp_2x.issues)

    # Bug B: Z sign inverted (+25. instead of -25.)
    bug_sign_nc = "%\nO9011\nG18 G90\nT0101\nG00 X36. Z-2.\nG01 X30. Z0. F0.15\nG01 Z25.\nM30\n%\n"
    cmp_sign = compare_backplot_to_toolpath(backplot_gcode(bug_sign_nc, dialect="haas", machine=mach), stp, mach)
    assert not cmp_sign.passed
    assert any(i.code == "Z_SIGN_INVERSION" for i in cmp_sign.issues)

    # Bug C: Empty / dropped NC program
    cmp_empty = compare_backplot_to_toolpath(backplot_gcode("%\nO9012\nM30\n%\n", dialect="haas", machine=mach), stp, mach)
    assert not cmp_empty.passed
    assert any(i.code == "BACKPLOT_EMPTY" for i in cmp_empty.issues)


@pytest.mark.parametrize("dialect", SUPPORTED_BACKPLOT_DIALECTS)
def test_backplotter_all_8_dialects_roundtrip_exact_match(dialect: str) -> None:
    machine_by_dialect = {
        "haas": "haas_sl30",
        "fanuc": "fanuc_0itf_turnmill",
        "sinumerik": "sinumerik_840d_turnmill",
        "heidenhain": "heidenhain_tnc640_5axis",
        "mazak": "mazak_integrex_i200",
        "okuma": "okuma_multus_u3000",
        "brother": "brother_speedio_s700",
        "syntec": "syntec_22ta_turnmill",
        "baltsystem": "baltsystem_nc210_lathe",
    }
    mach = get_machine_profile(machine_by_dialect[dialect])
    is_mill = not mach.diameter_programming

    if is_mill:
        blocks = [
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, comment="Endmill D10"),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4500),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, z=-4.0, feed=300.0, coolant=CoolantMode.FLOOD, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, feed=800.0, live_tool=True),
            ToolpathBlock(motion=MotionType.ARC_CCW, x=20.0, y=10.0, r=5.0, i=0.0, j=5.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=10.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0, live_tool=True),
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                x=10.0,
                y=5.0,
                drill_cycle=CycleDrillData(z_bottom=-12.0, r_plane=2.0, peck_q=4.0, feed=180.0),
                live_tool=True,
            ),
        ]
    else:
        blocks = [
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, comment="CNMG OD"),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.CSS, spindle_speed=180, max_rpm=2200),
            ToolpathBlock(motion=MotionType.RAPID, x=22.0, z=2.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=18.0, z=0.0, feed=0.18, coolant=CoolantMode.FLOOD),
            ToolpathBlock(motion=MotionType.LINEAR, x=18.0, z=-22.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=22.0, z=-22.0),
            ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=5.0),
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                drill_cycle=CycleDrillData(z_bottom=-18.0, r_plane=2.0, peck_q=5.0, feed=0.12),
            ),
        ]

    stp = SetupToolpath(
        setup_id="s_rt",
        setup_name=f"Roundtrip {dialect}",
        program_number=5100,
        operations=[
            OperationToolpath(
                operation_id="op_rt",
                operation_name="Roundtrip Op",
                operation_kind="mill_2d_contour" if is_mill else "lathe_od_finish",
                tool_id="T01",
                tool_number=2 if is_mill else 1,
                tool_offset=2 if is_mill else 1,
                live_tool=is_mill,
                blocks=blocks,
            )
        ],
    )
    post = get_postprocessor(dialect)
    nc = post.post_process(stp, mach, config=PostProcessorConfig(arc_format="R"))
    bp = backplot_gcode(nc, dialect=dialect, machine=mach, include_mesh=False)
    assert bp.valid, f"Backplot failed for {dialect}: {bp.issues}"
    cmp_r = compare_backplot_to_toolpath(bp, stp, mach, pos_tol_mm=0.1)
    assert cmp_r.passed, f"Comparison failed for {dialect}: {cmp_r.issues}"
    assert cmp_r.x_bounds_delta_mm <= 0.05
    assert cmp_r.y_bounds_delta_mm <= 0.05
    assert cmp_r.z_bounds_delta_mm <= 0.05


def test_detect_gcode_dialect_auto() -> None:
    assert detect_gcode_dialect("0 BEGIN PGM TEST MM\n1 TOOL CALL 1 Z S3000\n2 END PGM TEST MM\n") == "heidenhain"
    assert detect_gcode_dialect("G18 G71 DIAMON\nTRANSMIT\nDIAMOF\nM30\n") == "sinumerik"
    assert detect_gcode_dialect("G85 N100 D2.0 U0.4 W0.1 F0.25\nN100 G81\nG80\nM30\n") == "okuma"
    assert detect_gcode_dialect("O1001\nG112\nG113\nM30\n") == "haas"


# ---------------------------------------------------------------------------
# 5. REST API POST /api/gcode/backplot & .nc/.mpf/.h upload
# ---------------------------------------------------------------------------
def test_api_gcode_backplot_and_nc_file_upload(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    nc_mill = (
        "%\nO6001 (API BACKPLOT)\nG17 G90 G94\nT02 M06\nS4000 M03\n"
        "G00 X0. Y0. Z15.\nG01 Z-3. F250.\nG01 X30. Y0. F800.\n"
        "G03 X30. Y20. R10.\nG01 X0. Y20.\nG00 Z20.\nM30\n%\n"
    )
    r_ok = client.post("/api/gcode/backplot", json={"gcode": nc_mill, "dialect": "auto", "include_mesh": True})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["valid"] is True
    assert body["arcs_count"] == 1
    assert len(body["frames"]) >= 6
    assert len(body["mesh_vertices"]) > 0
    assert body["removed_volume_mm3"] > 0.0

    # Empty G-code -> 422
    r_empty = client.post("/api/gcode/backplot", json={"gcode": "   ", "dialect": "auto"})
    assert r_empty.status_code == 422

    # Invalid arc via REST -> valid=False with ARC_RADIUS_TOO_SMALL
    bad_nc = "%\nO6002\nG17 G90\nG00 X0. Y0. Z5.\nG01 Z-2. F200.\nG02 X40. Y0. R5.\nM30\n%\n"
    r_bad = client.post("/api/gcode/backplot", json={"gcode": bad_nc, "dialect": "haas", "include_mesh": False})
    assert r_bad.status_code == 200
    b_bad = r_bad.json()
    assert b_bad["valid"] is False
    assert any(i["code"] == "ARC_RADIUS_TOO_SMALL" for i in b_bad["issues"])

    # Direct .mpf upload via /api/parts/upload
    mpf = "; SINUMERIK UPLOAD\nG18 G71 G90 DIAMON\nG0 X40. Z5.\nG1 X30. Z-15. F0.2\nM30\n"
    r_up = client.post("/api/parts/upload", files={"file": ("part.mpf", mpf.encode("utf-8"), "text/plain")})
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert up_body["kind"] == "gcode_backplot"
    assert up_body["backplot"]["dialect"] == "sinumerik"
    assert up_body["backplot"]["valid"] is True

    # Unknown dialect -> HTTP 422
    r_bad_dialect = client.post("/api/gcode/backplot", json={"gcode": "G0 X10 Z5", "dialect": "unknown_ctrl"})
    assert r_bad_dialect.status_code == 422


def test_backplotter_sinumerik_g71_metric_and_iso_modal_hardening() -> None:
    # 1. Sinumerik G71 is metric units (mm), NOT a Fanuc lathe rough cycle
    nc_sinu_mill = "G17 G71 G90 G94\nG0 X0 Y0 Z10\nG71 G90 G0 X10 Y20 Z-2\nM30\n"
    bp_sm = backplot_gcode(nc_sinu_mill, dialect="sinumerik")
    assert bp_sm.valid and bp_sm.is_mill_3axis
    assert "G71" not in bp_sm.cycles_detected
    assert bp_sm.motion_blocks == 2
    assert abs(bp_sm.bounds.x_max - 10.0) < 1e-3 and abs(bp_sm.bounds.y_max - 20.0) < 1e-3

    # 2. Group 01 G00 automatically cancels active canned cycle G83 (no phantom drill on next XY)
    nc_cancel = "%\nO5101\nG17 G90\nG00 X10. Y10. Z50.\nG83 X10. Y10. Z-10. R2. Q3. F100.\nG00 Z50.\nX30. Y30.\nM30\n%\n"
    bp_c = backplot_gcode(nc_cancel, dialect="fanuc")
    assert bp_c.frames[-1].motion == "rapid"
    assert (bp_c.frames[-1].x, bp_c.frames[-1].y, bp_c.frames[-1].z) == (30.0, 30.0, 50.0)
    assert sum(1 for f in bp_c.frames if f.motion == "drill") == 1

    # 3. G53 G00 Z0 updates modal_motion to G00 before skipping machine-coordinate retract
    nc_g53 = "%\nO5102\nG17 G90\nG00 X0. Y0. Z10.\nG01 X10. Z-5. F200.\nG53 G00 Z0.\nX20. Y20.\nM30\n%\n"
    bp_53 = backplot_gcode(nc_g53, dialect="haas")
    assert bp_53.frames[-1].motion == "rapid"

    # 4. G91 incremental canned drilling cycle G81 + repeated hole
    nc_g91 = "%\nO5103\nG17 G90\nG00 X10. Y10. Z20.\nG91\nG81 X5. Y5. Z-12. R-18. F100.\nX10. Y0.\nG80 G90\nM30\n%\n"
    bp_91 = backplot_gcode(nc_g91, dialect="fanuc")
    drills = [f for f in bp_91.frames if f.motion == "drill"]
    assert len(drills) == 2
    assert (drills[0].x, drills[0].y, drills[0].z) == (15.0, 15.0, -10.0)
    assert (drills[1].x, drills[1].y, drills[1].z) == (25.0, 15.0, -10.0)

    # 5. Full 360-deg I/J circle & major arc R < 0 (270 deg)
    bp_360 = backplot_gcode("%\nO5104\nG17 G90\nG00 X10. Y0. Z-2.\nG02 I-10. J0. F300.\nM30\n%\n", dialect="fanuc")
    assert bp_360.valid and abs(bp_360.arcs[0].sweep_deg - 360.0) < 0.1
    assert abs(bp_360.cutting_bounds.x_min - (-10.0)) < 0.1 and abs(bp_360.cutting_bounds.y_max - 10.0) < 0.1

    bp_270 = backplot_gcode("%\nO5105\nG17 G90\nG00 X10. Y0. Z-2.\nG03 X0. Y10. R-10. F300.\nM30\n%\n", dialect="fanuc")
    assert bp_270.valid and abs(bp_270.arcs[0].sweep_deg - 270.0) < 0.1

    with pytest.raises(ValueError, match="Unsupported G-code dialect"):
        backplot_gcode("G0 X10.", dialect="bogus_ctrl")


def test_backplotter_polar_transmit_and_g112_arc_dexel_coords() -> None:
    nc_tr = (
        "G18 G71 G90 DIAMON\nTRANSMIT\nDIAMOF\nG17\n"
        "G0 X15. Y-10. Z5.\nG1 Z-4. F200.\nG1 X15. Y10.\n"
        "TRAFOOF DIAMON G18\nG0 X40. Z5.\nM30\n"
    )
    bp_tr = backplot_gcode(nc_tr, dialect="sinumerik", include_mesh=True)
    assert bp_tr.valid
    assert bp_tr.frames[0].is_polar and bp_tr.frames[0].c == -10.0
    assert bp_tr.frames[2].is_polar and bp_tr.frames[2].c == 10.0
    # After TRAFOOF DIAMON G18, virtual polar Y resets to 0 and X40 is diameter -> radius 20
    assert not bp_tr.frames[-1].is_polar
    assert bp_tr.frames[-1].x == 20.0 and bp_tr.frames[-1].y == 0.0
    assert bp_tr.removed_volume_mm3 > 500.0

    nc_g112_arc = "%\nO5201\nG18 G90\nG112\nG00 X10. C0. Z-2.\nG03 X0. C10. R10. F200.\nG113\nM30\n%\n"
    bp_g112 = backplot_gcode(nc_g112_arc, dialect="haas")
    assert bp_g112.valid and bp_g112.arcs_count == 1
    assert all(abs(f.c - f.y) < 1e-3 for f in bp_g112.frames if f.is_polar)


def test_backplotter_heidenhain_incremental_polar_cp_lp_and_m99() -> None:
    # Horizontal CR in XY without repeating unchanged Y must stay in G17 (tool axis Z), not flip to G18!
    nc_cr = "0 BEGIN PGM H1 MM\n1 TOOL CALL 1 Z S3000\n2 L X+0 Y+0 Z-5 F300\n3 CR X+20 R+10 DR+\n4 END PGM H1 MM\n"
    bp_cr = backplot_gcode(nc_cr, dialect="heidenhain")
    assert bp_cr.valid and bp_cr.arcs_count == 1
    assert bp_cr.arcs[0].plane == "G17"
    assert abs(bp_cr.cutting_bounds.z_min - (-5.0)) < 1e-3

    # Incremental IX/IY/IZ, polar LP PR/PA, helical polar CP IPA/IZ, and M99 cycle call
    nc_polar = (
        "0 BEGIN PGM H2 MM\n"
        "1 TOOL CALL 1 Z S3000\n"
        "2 L X+0 Y+0 Z+0 F300\n"
        "3 L IX+10 IY+5 IZ-2 F300\n"
        "4 CC X+10 Y+5\n"
        "5 LP PR+10 PA+0 FMAX\n"
        "6 CP IPA+90 IZ-1.5 DR+ F200\n"
        "7 CYCL DEF 200 DRILLING ~\n Q200=2 ~\n Q201=-10 ~\n Q203=+0\n"
        "8 L X+25 Y+15 FMAX M99\n"
        "9 END PGM H2 MM\n"
    )
    bp_p = backplot_gcode(nc_polar, dialect="heidenhain")
    assert bp_p.valid and bp_p.arcs_count == 1
    assert abs(bp_p.arcs[0].sweep_deg - 90.0) < 0.1
    assert abs(bp_p.arcs[0].end[0] - 10.0) < 0.05 and abs(bp_p.arcs[0].end[1] - 15.0) < 0.05
    assert abs(bp_p.arcs[0].end[2] - (-3.5)) < 0.05
    assert any(f.motion == "drill" and f.x == 25.0 and f.y == 15.0 and f.z == -10.0 for f in bp_p.frames)


def test_compare_backplot_catches_dropped_motions_inverted_arc_and_g71_shift() -> None:
    mach_m = get_machine_profile("haas_vf2_mill")
    stp = SetupToolpath(
        setup_id="s_strict",
        setup_name="Strict Geometry Verification",
        program_number=7000,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="Contour + Interior Arc",
                operation_kind="mill_2d_contour",
                tool_id="T1",
                tool_number=1,
                tool_offset=1,
                live_tool=True,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=-5.0, feed=200.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=0.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=40.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=40.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=20.0, live_tool=True),
                    ToolpathBlock(motion=MotionType.ARC_CCW, x=30.0, y=20.0, r=10.0, live_tool=True),
                ],
            )
        ],
    )
    # Fault A: Dropped >60% motions while preserving outer bbox corners
    nc_drop = "%\nO7000\nG17 G90\nG00 X0. Y0. Z10.\nG01 X0. Y0. Z-5. F200.\nG01 X40. Y40.\nM30\n%\n"
    c_drop = compare_backplot_to_toolpath(backplot_gcode(nc_drop, "haas", mach_m), stp, mach_m)
    assert not c_drop.passed
    assert any(i.code == "BACKPLOT_DROPPED_MOTIONS" for i in c_drop.issues)
    assert any(i.code == "TRAJECTORY_GEOMETRY_MISMATCH" for i in c_drop.issues)

    # Fault B: Arc direction inverted (G02 instead of G03) entirely inside outer bbox
    nc_inv = (
        "%\nO7001\nG17 G90\nG00 X0. Y0. Z10.\nG01 X0. Y0. Z-5. F200.\n"
        "G01 X40. Y0.\nG01 X40. Y40.\nG01 X0. Y40.\nG01 X0. Y0.\n"
        "G01 X10. Y20.\nG02 X30. Y20. R10.\nM30\n%\n"
    )
    c_inv = compare_backplot_to_toolpath(backplot_gcode(nc_inv, "haas", mach_m), stp, mach_m)
    assert not c_inv.passed
    assert any(i.code == "TRAJECTORY_GEOMETRY_MISMATCH" for i in c_inv.issues)
    assert c_inv.trajectory_max_dev_mm > 10.0

    # Fault C: 3.0mm crash shift on G71 rough cycle must NOT be masked by a loose tolerance
    mach_l = get_machine_profile("haas_sl30")
    stp_l = SetupToolpath(
        setup_id="s_g71_shift",
        setup_name="G71 Shift",
        program_number=7002,
        operations=[
            OperationToolpath(
                operation_id="op_l",
                operation_name="OD Rough",
                operation_kind="lathe_od_rough",
                tool_id="T1",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(
                        motion=MotionType.ROUGH_CYCLE,
                        rough_cycle=CycleRoughTurnData(
                            depth_of_cut=1.5,
                            retract=0.5,
                            allowance_x=0.4,
                            allowance_z=0.1,
                            feed=0.2,
                            profile_points=[(12.0, 0.0), (15.0, -20.0)],
                        ),
                    )
                ],
            )
        ],
    )
    nc_shift = "%\nO7002\nG18 G90\nT0101\nG71 U1.5 R0.5\nG71 P100 Q200 U0.4 W0.1 F0.2\nN100 G00 X18.\nG01 Z0.\nN200 G01 X24. Z-20.\nM30\n%\n"
    c_shift = compare_backplot_to_toolpath(backplot_gcode(nc_shift, "haas", mach_l), stp_l, mach_l)
    assert not c_shift.passed
    assert any(i.code == "X_BOUNDS_MISMATCH" for i in c_shift.issues)


@pytest.mark.parametrize(
    ("dialect", "machine_key"),
    [
        ("haas", "haas_sl30"),
        ("fanuc", "fanuc_0itf_turnmill"),
        ("sinumerik", "sinumerik_840d_turnmill"),
        ("mazak", "mazak_integrex_i200"),
        ("okuma", "okuma_multus_u3000"),
        ("syntec", "syntec_22ta_turnmill"),
    ],
)
def test_lathe_g18_ij_turning_arcs_emit_k_across_all_dialects(dialect: str, machine_key: str) -> None:
    mach = get_machine_profile(machine_key)
    stp = SetupToolpath(
        setup_id="s_g18k",
        setup_name="G18 I/K Fillet",
        program_number=8010,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="OD Fillet",
                operation_kind="lathe_od_finish",
                tool_id="T1",
                tool_number=1,
                tool_offset=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1),
                    ToolpathBlock(motion=MotionType.RAPID, x=12.0, z=2.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=10.0, z=0.0, feed=0.15),
                    ToolpathBlock(motion=MotionType.ARC_CCW, x=15.0, z=-5.0, r=5.0, i=0.0, k=-5.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=15.0, z=-15.0),
                ],
            )
        ],
    )
    post = get_postprocessor(dialect)
    nc = post.post_process(stp, mach, config=PostProcessorConfig(arc_format="IJ"))
    assert "K" in nc, f"Expected K word in G18 IJ arc for {dialect}:\n{nc}"
    bp = backplot_gcode(nc, dialect=dialect, machine=mach)
    assert bp.valid and bp.arcs_count == 1, f"G18 IJ failed for {dialect}: {bp.issues}"
    cmp_r = compare_backplot_to_toolpath(bp, stp, mach, pos_tol_mm=0.1)
    assert cmp_r.passed, f"G18 IJ mismatch for {dialect}: {cmp_r.issues}"


# ---------------------------------------------------------------------------
# 6. 30-Part Industrial Safety Gate (backward compat + backplot-verified 30/30)
# ---------------------------------------------------------------------------
def test_safety_gate_30_parts_with_backplot_verification(tmp_path: Path) -> None:
    cases_20 = default_20_safety_gate_cases()
    cases_30 = default_30_safety_gate_cases()
    assert len(cases_20) == 20
    assert len(cases_30) == 30
    assert [c.case_id for c in cases_30[:20]] == [c.case_id for c in cases_20]

    # Verify all 8 original controller dialects are represented in the 30-part suite
    core_8 = {"haas", "fanuc", "sinumerik", "heidenhain", "mazak", "okuma", "brother", "syntec"}
    dialects_covered = {c.postprocessor for c in cases_30}
    assert core_8.issubset(dialects_covered)

    report = run_safety_gate(tmp_path / "safety_gate_30", cases=cases_30)
    assert report.total_cases == 30
    assert report.passed_cases == 30, (
        f"Failed cases: {[(c.case_id, c.failure_reasons) for c in report.cases if not c.passed]}"
    )
    assert report.all_passed is True
    for c in report.cases:
        assert c.gcode_valid is True
        assert c.backplot_valid is True
        assert c.backplot_matched is True
        assert c.backplot_arc_errors == 0
        assert c.collision_free is True

    assert (tmp_path / "safety_gate_30" / "safety_gate_report.json").exists()
    md_text = (tmp_path / "safety_gate_30" / "safety_gate_report.md").read_text(encoding="utf-8")
    assert "30-Part Industrial Safety Gate Report" in md_text
    assert "`PASS` (30/30 parts)" in md_text
