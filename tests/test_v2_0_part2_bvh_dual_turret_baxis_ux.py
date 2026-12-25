"""Tests for Milestone v2.0 Part 2:
1. Rust Batch BVH Acceleration (TriangleBvh.check_capsules_batch) & Swarf Gouge-Guard
2. Live 3D Dual-Turret (CH1 + CH2) & Sub-Spindle Timeline Frames + Sub-Spindle 3-Jaw Collision Geometry
3. Live B-Axis Turn-Mill Operation (MILLTURN_BAXIS_FEATURE) & Expanded GOST/DIN/AISI Material Database (18 materials)
4. Studio UX: Undo/Redo History Stack + Tool Assembly Dimensional SVG Preview (L/D > 5 warning)
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import (
    ToolAxisOptimizationConfig,
    calculate_setup,
    generate_millturn_baxis_feature_toolpath,
    optimize_5axis_tool_axes,
)
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.machines import get_machine_profile
from opencam.models.materials import get_material, list_materials
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import (
    compute_cutting_conditions,
    default_mill_tool_library,
    default_turnmill_tool_library,
)
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import (
    BoxFixture,
    evaluate_tool_assembly_clearance,
    evaluate_tool_assembly_clearances_batch,
    simulate_dual_turret_gantt,
    simulate_setup,
)
from opencam.simulation.kinematics import _rust_sim, boxes_to_mesh

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXTERNAL_URL_RE = re.compile(r"https?://|//cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Rust Batch BVH Acceleration & Swarf Gouge-Guard
# ---------------------------------------------------------------------------


def test_rust_bvh_check_capsules_batch_matches_single_and_handles_edge_cases() -> None:
    """Native PyO3 TriangleBvh.check_capsules_batch matches check_capsule_json 1-to-1 without JSON overhead."""
    assert _rust_sim is not None and hasattr(_rust_sim, "TriangleBvh")
    box = BoxFixture(name="clamp_block", bmin=(-15.0, -15.0, 0.0), bmax=(15.0, 15.0, 25.0))
    verts, idxs = boxes_to_mesh([box])
    bvh = _rust_sim.TriangleBvh(verts, idxs)
    assert hasattr(bvh, "check_capsules_batch")
    assert hasattr(bvh, "check_capsule")

    # Edge case: empty batch returns empty list
    assert bvh.check_capsules_batch([]) == []

    capsules = [
        ((-40.0, 0.0, 40.0), (40.0, 0.0, 40.0), 4.0),  # clear above
        ((0.0, 0.0, 27.0), (0.0, 0.0, 55.0), 5.0),  # penetrating top face by ~3 mm
        ((17.0, 0.0, 12.0), (45.0, 0.0, 12.0), 4.0),  # penetrating +X face by ~2 mm
        ((0.0, 0.0, 10.0), (0.0, 0.0, 20.0), 0.0),  # zero-radius edge case -> no hit
        ((0.0, 0.0, 10.0), (0.0, 0.0, 20.0), -2.0),  # negative-radius edge case -> no hit
    ]
    batch_res = bvh.check_capsules_batch(capsules)
    assert len(batch_res) == len(capsules)

    for (p0, p1, r), (b_hit, b_pen, b_cp) in zip(capsules, batch_res):
        s_hit, s_pen, s_cp = bvh.check_capsule(p0, p1, r)
        j_res = json.loads(bvh.check_capsule_json(p0, p1, r))
        assert b_hit == s_hit == bool(j_res["hit"])
        assert abs(b_pen - s_pen) < 1e-9
        assert abs(b_pen - float(j_res["penetration_mm"])) < 1e-6
        if b_hit:
            for k in range(3):
                assert abs(b_cp[k] - s_cp[k]) < 1e-9

    assert not batch_res[0][0]
    assert batch_res[1][0] and batch_res[1][1] > 2.5
    assert batch_res[2][0] and batch_res[2][1] > 1.5
    assert not batch_res[3][0]
    assert not batch_res[4][0]


def test_batch_tool_assembly_clearance_matches_single_and_accelerates_dense_5axis() -> None:
    """evaluate_tool_assembly_clearances_batch matches single calls and optimizes dense 5-axis grids cleanly."""
    obstacle = BoxFixture(name="clamp_wall", bmin=(20.0, -35.0, 48.0), bmax=(58.0, 35.0, 96.0))
    fv, fi = boxes_to_mesh([obstacle])
    fix_bvh = _rust_sim.TriangleBvh(fv, fi)

    assert evaluate_tool_assembly_clearances_batch([], fix_bvh=fix_bvh) == []
    assert evaluate_tool_assembly_clearances_batch([((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))]) == [(False, 0.0, "")]

    poses = [
        ((x, 0.0, 22.0), (math.sin(ang), 0.0, math.cos(ang)))
        for x in (-20.0, 0.0, 15.0, 24.0)
        for ang in (-0.4, -0.1, 0.0, 0.2, 0.5)
    ]
    batch_out = evaluate_tool_assembly_clearances_batch(poses, fix_bvh=fix_bvh, safety_margin_mm=1.0)
    single_out = [
        evaluate_tool_assembly_clearance(tip, ax, fix_bvh=fix_bvh, safety_margin_mm=1.0)
        for tip, ax in poses
    ]
    assert batch_out == single_out

    # Dense 5-axis surface grid (16x10 = 160+ blocks) with fixture obstacle -> 0 collisions, fast runtime
    mach = get_machine_profile("dmu50_5axis")
    tools = default_mill_tool_library()
    bm = next(t for t in tools if t.id == "M03_BALL_6")
    setup = SetupSpec(
        id="setup_dense_5x",
        name="Dense 5-Axis Batch BVH",
        program_number=5201,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=35.0),
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
        fixture_boxes=[obstacle.model_dump()],
        operations=[
            OperationSpec(
                id="op_dense",
                name="01 Dense 5-Axis Dome",
                kind=OperationKind.MILL_5AXIS_SURFACE,
                tool_id=bm.id,
                params={
                    "lead_deg": 8.0,
                    "tilt_deg": 2.0,
                    "u_steps": 16,
                    "v_steps": 10,
                    "dome_radius": 22.0,
                    "dome_height": 8.0,
                    "z_base": 20.0,
                    "z_safe": 52.0,
                    "auto_tilt_optimize": True,
                    "max_tilt_change_deg": 75.0,
                    "max_step_deg": 14.0,
                    "tilt_safety_margin_mm": 1.0,
                },
            )
        ],
    )
    proj = ProjectSpec(name="Dense5X", machine_key="dmu50_5axis", postprocessor="sinumerik", tools=tools, setups=[setup])
    t0 = time.perf_counter()
    stp = calculate_setup(setup, proj, machine_profile=mach)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"Batch BVH 5-axis optimization took too long: {elapsed:.2f}s"

    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False, use_volumetric_ipw=True)
    assert sim.collision_free, f"Dense 5-axis still has collisions: {sim.collisions}"


def test_swarf_gouge_guard_bounds_side_deviation_and_prevents_wall_gouging() -> None:
    """Swarf gouge-guard limits lateral deviation and never tilts the cutter inward into the ruled wall."""
    mach = get_machine_profile("dmu50_5axis")
    tools = default_mill_tool_library()
    em = next(t for t in tools if t.id == "M02_ENDMILL_12")

    # Place a fixture block hovering above the +X side of the tapered cone so raw Swarf holder hits it
    clamp = {
        "name": "swarf_overhead_clamp",
        "bmin": [16.0, -25.0, 52.0],
        "bmax": [52.0, 25.0, 96.0],
    }

    def _make_swarf(auto_opt: bool, guard: bool, max_side_deg: float = 5.0, max_gouge: float = 0.04):
        setup = SetupSpec(
            id="setup_swarf_guard",
            name="Swarf Gouge-Guard",
            program_number=5202,
            wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=35.0),
            stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=30.0),
            fixture_boxes=[clamp],
            operations=[
                OperationSpec(
                    id="op_swarf",
                    name="01 Swarf Ruled Flank",
                    kind=OperationKind.MILL_5AXIS_SWARF,
                    tool_id=em.id,
                    params={
                        "steps": 24,
                        "bottom_radius": 22.0,
                        "top_radius": 18.0,
                        "z_bottom": 4.0,
                        "z_top": 24.0,
                        "z_safe": 48.0,
                        "auto_tilt_optimize": auto_opt,
                        "swarf_gouge_guard": guard,
                        "swarf_max_side_tilt_deg": max_side_deg,
                        "swarf_max_gouge_mm": max_gouge,
                        "max_tilt_change_deg": 60.0,
                    },
                )
            ],
        )
        proj = ProjectSpec(name="SwarfGuard", machine_key="dmu50_5axis", postprocessor="sinumerik", tools=tools, setups=[setup])
        return setup, proj

    # Raw Swarf collides with overhead clamp
    s_raw, p_raw = _make_swarf(auto_opt=False, guard=False)
    stp_raw = calculate_setup(s_raw, p_raw, machine_profile=mach)

    # Optimize WITH Swarf gouge-guard: side tilt must be strictly <= 5.0 deg and zero inward gouge > 0.04 mm
    opt_tp, rep = optimize_5axis_tool_axes(
        stp_raw.operations[0],
        s_raw,
        em,
        mach,
        config=ToolAxisOptimizationConfig(
            max_tilt_change_deg=60.0,
            swarf_gouge_guard=True,
            swarf_max_side_tilt_deg=5.0,
            swarf_max_gouge_mm=0.04,
            smoothing_passes=2,
        ),
        swarf_contact_length_mm=20.0,
    )
    assert rep.swarf_gouge_guarded_blocks > 0, "Expected Swarf gouge-guard to reject inward/excessive-tilt candidates"
    assert rep.max_swarf_side_deviation_deg <= 5.05, f"Exceeded Swarf side tilt limit: {rep.max_swarf_side_deviation_deg}"

    # Verify integrated Swarf pipeline with auto_tilt_optimize=True & swarf_gouge_guard=True
    s_opt, p_opt = _make_swarf(auto_opt=True, guard=True, max_side_deg=4.0, max_gouge=0.04)
    stp_opt = calculate_setup(s_opt, p_opt, machine_profile=mach)
    # Every cutting block's tool_axis must not deviate inward into the tapered cone wall
    r_bot, r_top, z_bot, z_top = 22.0, 18.0, 4.0, 24.0
    contact_l = math.hypot(r_top - r_bot, z_top - z_bot)
    for b in stp_opt.operations[0].blocks:
        if b.motion == MotionType.LINEAR and b.tool_axis is not None and b.x is not None and b.y is not None:
            ang = math.atan2(b.y, b.x)
            ca, sa = math.cos(ang), math.sin(ang)
            dr = r_top - r_bot
            dz = z_top - z_bot
            r_len = math.hypot(dr, dz)
            # Outward wall normal in radial plane perpendicular to ruled flank
            wn_raw = (dz * ca / r_len, dz * sa / r_len, -dr / r_len)
            n_comp = b.tool_axis[0] * wn_raw[0] + b.tool_axis[1] * wn_raw[1] + b.tool_axis[2] * wn_raw[2]
            if n_comp < 0.0:
                assert contact_l * (-n_comp) <= 0.055, f"Swarf wall gouge detected: {contact_l * (-n_comp):.3f} mm"
            assert math.degrees(math.asin(min(1.0, abs(n_comp)))) <= 4.15


# ---------------------------------------------------------------------------
# 2. Live 3D Dual-Turret (CH1 + CH2) & Sub-Spindle Jaw Geometry + Timeline Frames
# ---------------------------------------------------------------------------


def test_subspindle_3jaw_geometry_detects_jaw_collision_ahead_of_chuck_face() -> None:
    """Flat-faced sub-spindle + protruding 3-jaw geometry catches CH1 interference inside jaw zone and passes clear ahead."""
    mach = get_machine_profile("dual_turret_subspindle")
    setup = SetupSpec(
        id="setup_sub_jaws",
        name="Sub-Spindle Jaw Interference",
        program_number=5210,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=60.0, chuck_z_limit=-55.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=36.0, length=75.0),
        operations=[],
    )

    def _run_at_z(ch1_z: float):
        # CH1 positions to (X=26, Z=ch1_z) BEFORE barrier 50, then holds position while CH2 advances W -> 34
        # Sub-spindle face sits at W=34; protruding jaws extend forward by 14 mm to Z=20!
        op_ch1 = OperationToolpath(
            operation_id="op_ch1_linger",
            operation_name="CH1 Lingering Tool",
            operation_kind="lathe_od_finish",
            tool_id="T04_OD_FINISH",
            tool_number=4,
            tool_offset=4,
            channel=1,
            blocks=[
                ToolpathBlock(motion=MotionType.RAPID, x=26.0, z=ch1_z, channel=1),
                ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=50, channel=1),
                ToolpathBlock(motion=MotionType.LINEAR, x=26.0, z=ch1_z - 1.5, feed=0.02, channel=1),
            ],
        )
        op_ch2 = OperationToolpath(
            operation_id="op_ch2_sub",
            operation_name="CH2 Sub-Spindle Advance",
            operation_kind="lathe_subspindle_transfer",
            tool_id="T03_OD_ROUGH",
            tool_number=3,
            tool_offset=3,
            channel=2,
            blocks=[
                ToolpathBlock(motion=MotionType.RAPID, w=80.0, channel=2),
                ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=50, channel=2),
                ToolpathBlock(motion=MotionType.LINEAR, w=34.0, feed=600.0, feed_mode="G98", channel=2),
                ToolpathBlock(motion=MotionType.SUBSPINDLE_SYNC, subspindle_action="clamp", channel=2),
            ],
        )
        stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, program_number=5210, operations=[op_ch1, op_ch2])
        return simulate_dual_turret_gantt(stp, machine=mach, setup=setup, min_clearance_mm=1.0)

    # Case 1: CH1 at Z=22 (inside protruding jaw zone [11..34], well ahead of chuck face W=34) -> COLLISION!
    gantt_hit = _run_at_z(22.0)
    assert not gantt_hit.interference_free, "Expected sub-spindle protruding jaws to collide with CH1 tool at Z=22"
    assert any(h.code == "TURRET_TO_TURRET_COLLISION" for h in gantt_hit.interferences)

    # Case 2: CH1 at Z=-4 (well ahead of jaw tips at Z~11, clearance > 8 mm) -> CLEAR!
    gantt_clear = _run_at_z(-4.0)
    assert gantt_clear.interference_free, f"Expected clearance ahead of sub-spindle jaws at Z=-4: {gantt_clear.interferences}"


def test_multichannel_gantt_timeline_frames_and_rest_api(tmp_path: Path) -> None:
    """GET /api/projects/{id}/multichannel/{setup_id}/gantt emits compact synchronized CH1+CH2+W timeline_frames."""
    tools = default_turnmill_tool_library()
    setup = SetupSpec(
        id="setup_mc_anim",
        name="Dual-Turret Pinch & Sub-Spindle Handoff",
        program_number=5211,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=60.0, chuck_z_limit=-55.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=44.0, length=80.0),
        operations=[
            OperationSpec(
                id="op_pinch",
                name="01 Balanced 2-Turret Pinch Turn",
                kind=OperationKind.MULTICHANNEL_PINCH_TURN,
                tool_id="T03_OD_ROUGH",
                params={"stock_radius": 22.0, "target_radius": 16.0, "z_start": 1.0, "z_end": -32.0, "depth_of_cut": 1.5},
            ),
            OperationSpec(
                id="op_handoff",
                name="02 Sub-Spindle Transfer",
                kind=OperationKind.LATHE_SUBSPINDLE_TRANSFER,
                tool_id="T03_OD_ROUGH",
                channel=2,
                params={"sync_rpm": 800, "w_approach": 110.0, "w_grip": 20.0, "w_home": 220.0, "sync_code": 60},
            ),
        ],
    )
    proj = ProjectSpec(
        name="DualTurretLive3D",
        machine_key="dual_turret_subspindle",
        postprocessor="sinumerik",
        tools=tools,
        setups=[setup],
    )

    app = create_app(workspace_dir=tmp_path / "ws_mc_anim")
    client = TestClient(app)
    r_imp = client.post("/api/projects/import", json=proj.model_dump())
    assert r_imp.status_code == 200
    pid = r_imp.json()["project_id"]

    r_gantt = client.get(f"/api/projects/{pid}/multichannel/{setup.id}/gantt")
    assert r_gantt.status_code == 200
    data = r_gantt.json()
    assert data["is_multichannel"] is True
    assert data["ch2_azimuth_deg"] == 180.0
    assert data["subspindle_home_w"] == 220.0
    tl = data["timeline_frames"]
    assert 10 <= len(tl) <= 240, f"Expected compact timeline_frames (10..240), got {len(tl)}"
    assert tl[0]["t"] == 0.0
    assert abs(tl[-1]["t"] - data["parallel_cycle_time_sec"]) < 0.02
    # Timestamps strictly non-decreasing
    assert all(tl[i]["t"] <= tl[i + 1]["t"] for i in range(len(tl) - 1))
    # CH1, CH2, and sub-spindle W all animate across the timeline
    ch1_zs = {round(f["ch1_z"], 1) for f in tl}
    ch2_zs = {round(f["ch2_z"], 1) for f in tl}
    sub_ws = [f["subspindle_w"] for f in tl]
    assert len(ch1_zs) >= 3
    assert len(ch2_zs) >= 3
    assert min(sub_ws) <= 25.0 and max(sub_ws) >= 200.0


# ---------------------------------------------------------------------------
# 3. Live B-Axis Turn-Mill (MILLTURN_BAXIS_FEATURE) & Expanded Material Database
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("machine_key", "dialect", "expected_plane_token", "expected_cancel_token"),
    [
        ("mazak_integrex_i200", "mazak", "G68.2", "G69"),
        ("okuma_multus_u3000", "okuma", "G68.2", "G69"),
        ("dual_turret_subspindle", "sinumerik", 'CYCLE800(1,"HEAD"', "CYCLE800()"),
    ],
)
def test_millturn_baxis_feature_milling_drilling_ik_bvh_and_gcode(
    machine_key: str,
    dialect: str,
    expected_plane_token: str,
    expected_cancel_token: str,
) -> None:
    """MILLTURN_BAXIS_FEATURE supports angled milling & drilling, 2-branch B-head IK, BVH checks & valid G-code."""
    mach = get_machine_profile(machine_key)
    tools = default_turnmill_tool_library()
    em = next(t for t in tools if t.id == "T05_ENDMILL_10")
    dr = next(t for t in tools if t.id == "T01_DRILL_5")

    setup = SetupSpec(
        id="setup_baxis",
        name=f"Live B-Axis Turn-Mill ({machine_key})",
        program_number=5220,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=65.0, chuck_z_limit=-58.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=46.0, length=80.0, material="steel_40x"),
        operations=[
            OperationSpec(
                id="op_baxis_flat",
                name="01 Angled 45deg B-Axis Flat",
                kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                tool_id=em.id,
                params={
                    "feature_type": "flat",
                    "b_angle_deg": 45.0,
                    "c_angle_deg": 0.0,
                    "plane_origin": [24.0, 0.0, -15.0],
                    "width": 12.0,
                    "length": 10.0,
                    "depth": 2.0,
                    "z_step": 1.0,
                    "clearance": 12.0,
                },
            ),
            OperationSpec(
                id="op_baxis_drill",
                name="02 Angled 30deg B-Axis Cross-Drill",
                kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                tool_id=dr.id,
                params={
                    "feature_type": "drill",
                    "b_angle_deg": 35.0,
                    "c_angle_deg": 90.0,
                    "plane_origin": [0.0, 24.0, -16.0],
                    "hole_depth": 10.0,
                    "peck_q": 3.5,
                    "clearance": 10.0,
                },
            ),
        ],
    )
    proj = ProjectSpec(name="BAxisTurnMill", machine_key=machine_key, postprocessor=dialect, tools=tools, setups=[setup])
    stp = calculate_setup(setup, proj, machine_profile=mach)
    assert len(stp.operations) == 2
    assert all(op.is_5axis and op.live_tool for op in stp.operations)

    # Verify G-code syntax, tilted-plane balance, and zero errors
    nc = get_postprocessor(dialect).post_process(stp, mach, wcs_code="G54")
    assert expected_plane_token in nc
    assert expected_cancel_token in nc
    if dialect in {"mazak", "okuma"}:
        assert "G53.1" in nc
    rep = verify_gcode(nc, dialect=dialect, machine=mach)
    assert rep.valid, f"Invalid {dialect} B-axis G-code: {rep.issues}"
    assert rep.tilted_plane_balanced

    # Simulate with BVH holder/chuck checks -> 0 collisions, valid 3D tilted frames with B & tool_axis
    sim = simulate_setup(setup, stp, proj, mach, include_mesh=False)
    assert sim.is_5axis is True
    assert sim.collision_free, f"Unexpected B-axis collisions on {machine_key}: {sim.collisions}"
    b_vals = {round(f.b, 1) for f in sim.frames if abs(f.b) > 0.1}
    assert 45.0 in b_vals and 35.0 in b_vals


def test_millturn_baxis_2branch_ik_selects_valid_branch_and_bvh_catches_chuck_crash() -> None:
    """Asymmetric B-head [-30, 210] flips (-45, C=0) -> (+45, C=180), and BVH detects chuck interference."""
    mach = get_machine_profile("mazak_integrex_i200")
    tools = default_turnmill_tool_library()
    em = next(t for t in tools if t.id == "T05_ENDMILL_10")

    setup = SetupSpec(
        id="setup_baxis_edge",
        name="B-Axis 2-Branch IK & Chuck Crash",
        program_number=5221,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=0.0, part_z_length=60.0, chuck_z_limit=-52.0),
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, length=75.0),
        operations=[],
    )

    # Request plane_normal corresponding to B=-45 deg, C=0: (-sin(45), 0, cos(45)).
    # Mazak Integrex has b_min=-30 -> -45 deg is OUT of limits, so 2-branch IK must pick B=+45 deg, C=180 deg!
    op_branch = OperationSpec(
        id="op_branch",
        name="01 2-Branch IK Flip",
        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
        tool_id=em.id,
        params={
            "feature_type": "flat",
            "plane_normal": [-math.sin(math.radians(45.0)), 0.0, math.cos(math.radians(45.0))],
            "plane_origin": [-22.0, 0.0, -15.0],
            "width": 8.0,
            "length": 8.0,
            "depth": 1.0,
        },
    )
    tp_branch = generate_millturn_baxis_feature_toolpath(op_branch, setup, em, mach)
    tilt_blk = next(b for b in tp_branch.blocks if b.motion == MotionType.TILTED_PLANE_ON)
    assert tilt_blk.b is not None and mach.axis_limits.b_min <= tilt_blk.b <= mach.axis_limits.b_max
    assert abs(tilt_blk.b - 45.0) < 0.1
    assert abs(abs(tilt_blk.c or 0.0) - 180.0) < 0.1

    # Deliberate chuck collision: tilted axis pointing backward (-Z) directly into chuck jaws at Z=-52
    op_crash = OperationSpec(
        id="op_crash",
        name="02 Chuck Crash B-Axis",
        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
        tool_id=em.id,
        params={
            "feature_type": "flat",
            "plane_normal": [0.25, 0.0, -0.968],  # holder extends straight toward -Z chuck body!
            "plane_origin": [26.0, 0.0, -34.0],
            "width": 6.0,
            "length": 6.0,
            "depth": 1.0,
            "clearance": 4.0,
        },
    )
    setup.operations = [op_crash]
    proj = ProjectSpec(name="BAxisCrash", machine_key="mazak_integrex_i200", postprocessor="mazak", tools=tools, setups=[setup])
    stp_crash = calculate_setup(setup, proj, machine_profile=mach)
    sim_crash = simulate_setup(setup, stp_crash, proj, mach, include_mesh=False)
    assert not sim_crash.collision_free, "Expected BVH to catch B-axis holder/head colliding with chuck"
    assert any(
        c.code in {"HOLDER_FIXTURE_COLLISION", "SPINDLE_HEAD_FIXTURE_COLLISION"}
        for c in sim_crash.collisions
    )


def test_expanded_gost_din_aisi_material_database_and_kienzle_power_ranking() -> None:
    """Expanded material DB contains >=16 verified GOST/DIN/AISI alloys across ISO P/M/K/N/S with realistic Kienzle forces."""
    mats = list_materials()
    assert len(mats) >= 16, f"Expected >= 16 industrial materials, got {len(mats)}"

    by_key = {m.key: m for m in mats}
    required = [
        "steel_20",
        "steel_09g2s",
        "steel_45",
        "steel_40x",
        "steel_30xgsa",
        "stainless_12x18h10t",
        "stainless_304",
        "stainless_316l",
        "cast_iron_sch20",
        "cast_iron_vch50",
        "aluminum_d16t",
        "aluminum_amg6",
        "aluminum_v95",
        "aluminum_6061",
        "brass_ls59",
        "bronze_braj9",
        "titanium_vt6",
        "inconel_718",
    ]
    for rk in required:
        assert rk in by_key, f"Missing material '{rk}'"
        m = by_key[rk]
        assert m.kc1_1_mpa > 500.0
        assert 0.15 <= m.mc_exponent <= 0.35

    iso_groups = {m.iso_group for m in mats}
    assert iso_groups == {"P", "M", "K", "N", "S"}

    # Verify alias resolution for GOST/DIN/AISI shorthand
    assert get_material("7075-t6").key == "aluminum_v95"
    assert get_material("amg6").key == "aluminum_amg6"
    assert get_material("inconel").key == "inconel_718"
    assert get_material("316l").key == "stainless_316l"
    assert get_material("vch50").key == "cast_iron_vch50"
    assert get_material("30xgsa").key == "steel_30xgsa"

    # Kienzle cutting force & power ranking at fixed ap/feed/Vc
    od_tool = default_turnmill_tool_library()[2]  # CNMG120408
    forces: dict[str, float] = {}
    powers: dict[str, float] = {}
    for k in ("aluminum_amg6", "aluminum_v95", "cast_iron_sch20", "steel_45", "stainless_316l", "inconel_718"):
        cond = compute_cutting_conditions(
            od_tool,
            material=k,
            diameter_mm=50.0,
            ap_mm=2.5,
            vc_override=120.0,
            feed_override=0.2,
            spindle_power_kw=18.5,
        )
        forces[k] = cond.cutting_force_n
        powers[k] = cond.cutting_power_kw

    assert forces["inconel_718"] > forces["stainless_316l"] > forces["steel_45"] > forces["cast_iron_sch20"] > forces["aluminum_v95"] > forces["aluminum_amg6"]
    assert powers["inconel_718"] > powers["steel_45"] > powers["aluminum_amg6"]

    # Recommended cutting speeds: aluminum >> steel >> titanium > Inconel 718
    c_al = compute_cutting_conditions(od_tool, material="aluminum_v95", diameter_mm=40.0)
    c_st = compute_cutting_conditions(od_tool, material="steel_45", diameter_mm=40.0)
    c_ti = compute_cutting_conditions(od_tool, material="titanium_vt6", diameter_mm=40.0)
    c_in = compute_cutting_conditions(od_tool, material="inconel_718", diameter_mm=40.0)
    assert c_al.surface_speed_m_min > c_st.surface_speed_m_min * 2.0
    assert c_st.surface_speed_m_min > c_ti.surface_speed_m_min > c_in.surface_speed_m_min


# ---------------------------------------------------------------------------
# 4. Studio UX: Undo/Redo API Round-Trip + Tool Assembly Preview & Offline Audit
# ---------------------------------------------------------------------------


def test_studio_undo_redo_put_roundtrip_and_offline_ux_contracts(tmp_path: Path) -> None:
    """Verify Undo/Redo PUT /api/projects/{id} restoration and offline frontend UX contracts."""
    app = create_app(workspace_dir=tmp_path / "ws_ux")
    client = TestClient(app)

    # 1. Verify /api/materials returns >= 16 entries
    r_mats = client.get("/api/materials")
    assert r_mats.status_code == 200
    assert len(r_mats.json()) >= 16

    # 2. Plan project, mutate via PUT, then restore snapshot (Undo) and re-apply (Redo)
    part_res = client.post("/api/parts/generate", json={"family": "fitting"}).json()
    plan = client.post("/api/projects/plan", json={"part_id": part_res["part_id"], "machine_key": "haas_sl30"}).json()
    pid = plan["project_id"]
    snap_v0 = json.loads(json.dumps(plan["project"]))

    mutated = json.loads(json.dumps(snap_v0))
    mutated["setups"][0]["operations"][0]["enabled"] = False
    mutated["setups"][0]["stock"]["material"] = "inconel_718"
    mutated["tools"][0]["diameter"] = 6.5

    r_mut = client.put(f"/api/projects/{pid}", json=mutated)
    assert r_mut.status_code == 200
    assert r_mut.json()["project"]["setups"][0]["operations"][0]["enabled"] is False
    assert r_mut.json()["project"]["setups"][0]["stock"]["material"] == "inconel_718"
    assert r_mut.json()["project"]["tools"][0]["diameter"] == 6.5

    # Undo -> PUT snap_v0 restores exact previous state
    r_undo = client.put(f"/api/projects/{pid}", json=snap_v0)
    assert r_undo.status_code == 200
    assert r_undo.json()["project"]["setups"][0]["operations"][0]["enabled"] is True
    assert r_undo.json()["project"]["setups"][0]["stock"]["material"] == snap_v0["setups"][0]["stock"]["material"]
    assert r_undo.json()["project"]["tools"][0]["diameter"] == snap_v0["tools"][0]["diameter"]

    # Redo -> PUT mutated re-applies edit cleanly
    r_redo = client.put(f"/api/projects/{pid}", json=mutated)
    assert r_redo.status_code == 200
    assert r_redo.json()["project"]["setups"][0]["stock"]["material"] == "inconel_718"

    # 3. Verify frontend HTML/JS/CSS contracts & strict offline integrity
    html = (_REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    state_js = (_REPO_ROOT / "frontend" / "js" / "state.js").read_text(encoding="utf-8")
    main_js = (_REPO_ROOT / "frontend" / "js" / "main.js").read_text(encoding="utf-8")
    panels_js = (_REPO_ROOT / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")
    vp_js = (_REPO_ROOT / "frontend" / "js" / "viewport3d.js").read_text(encoding="utf-8")

    # Undo/Redo toolbar controls + Ctrl+Z / Ctrl+Y + PUT persistence
    assert 'id="btnUndo"' in html and 'id="btnRedo"' in html
    assert "undoStack" in state_js and "redoStack" in state_js and "pushUndoSnapshot" in state_js
    assert "performUndo" in main_js and "performRedo" in main_js and 'method: "PUT"' in main_js
    assert 'k === "z"' in main_js and 'k === "y"' in main_js

    # Tool Assembly SVG Preview + L/D > 5 warning
    assert "toolAssemblyPreview" in panels_js
    assert "toolLdWarning" in panels_js
    assert "ldRatio > 5.0" in panels_js
    assert "<svg " in panels_js

    # Live 3D Dual-Turret (CH1 + CH2) + Sub-Spindle + Gantt click-to-3D
    assert "grpToolCh2" in vp_js and "grpSubSpindle" in vp_js
    assert "updateDualTurretAtTime" in vp_js and "jumpToGanttTime" in vp_js
    assert "timeline_frames" in vp_js
    assert "onJumpToGanttTimeFn" in panels_js and "gantt-playhead" in panels_js

    # Offline invariant: zero external CDN/URLs in frontend files
    for fname, content in [
        ("index.html", html),
        ("state.js", state_js),
        ("main.js", main_js),
        ("panels.js", panels_js),
        ("viewport3d.js", vp_js),
    ]:
        assert not _EXTERNAL_URL_RE.search(content), f"External URL found in frontend/{fname}"
