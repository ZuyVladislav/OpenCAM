"""Milestone 60 (PR #1) negative & regression safety tests: P0-01..P0-08 + P1-19.

Every test reproduces an exact safety defect from the independent v0.9.5 engineering
audit and verifies geometric, kinematic, volumetric, and release-gate hardening.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import opencam_sim as _rust_sim
import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.five_axis import (
    ToolAxisOptimizationConfig,
    auto_tilt_and_rewind_5axis,
)
from opencam.cam.impeller_5axis import (
    ImpellerSpec,
    PortMachiningSpec,
    _ac_deg_to_vector,
    _build_impeller_mesh,
    generate_impeller_blade_5axis,
    generate_port_machining_5axis,
)
from opencam.cam.mold_3d import (
    Mold3DConfig,
    _ball_env_z,
    generate_3d_rest_machining_toolpath,
)
from opencam.cam.shopfloor_edit import ToolpathTrimSpec, trim_toolpath_segments
from opencam.models.cldata import MotionType, OperationToolpath, SetupToolpath, ToolpathBlock
from opencam.models.fixture_assembly import (
    FixtureAssemblySpec,
    FixtureComponentSpec,
    check_fixture_assembly_collisions,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.service import OpenCAMService
from opencam.simulation import GCodeSimSpec, simulate_gcode_kinematic
from opencam.simulation.kinematics import BoxFixture

# ---------------------------------------------------------------------------
# P0-01: Impeller (with splitters) & Port — real 1.0*R sphere/cone/holder audit
# ---------------------------------------------------------------------------


def test_p0_01_impeller_splitters_zero_vertex_penetration_and_real_gouge_audit() -> None:
    """Impeller with 6 main blades + splitters must have 0 vertices inside full 1.0*R ball."""
    spec = ImpellerSpec(blade_count=6, splitter_blades=True, tool_diameter_mm=6.0)
    res = generate_impeller_blade_5axis(spec)

    assert res.gouge_verified is True
    assert res.bvh_collisions == 0
    assert res.gouge_count == 0
    assert res.max_gouge_mm == 0.0
    assert res.release_gate == "PASS"

    # Independent geometric verification directly on the emitted NC code
    verts, _, _ = _build_impeller_mesh(spec)
    verts_np = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    tool_r = spec.tool_diameter_mm * 0.5
    checked_blocks = 0
    penetrated_blocks = 0
    max_pen = 0.0

    for ln in res.gcode.splitlines():
        m = re.search(
            r"G0[01]\s+X([-\d.]+)\s+Y([-\d.]+)\s+Z([-\d.]+)\s+A([-\d.]+)\s+C([-\d.]+)",
            ln,
        )
        if not m:
            continue
        checked_blocks += 1
        x, y, z, a_deg, c_deg = map(float, m.groups())
        ax = _ac_deg_to_vector(a_deg, c_deg)
        sphere_center = np.array([x, y, z], dtype=np.float64) + ax * tool_r
        min_dist = float(np.min(np.linalg.norm(verts_np - sphere_center, axis=1)))
        if min_dist < tool_r - 1e-4:
            penetrated_blocks += 1
            max_pen = max(max_pen, tool_r - min_dist)

    assert checked_blocks >= 100
    assert penetrated_blocks == 0, f"Found {penetrated_blocks} gouged NC pose(s), max_pen={max_pen:.4f} mm"


def test_p0_01_port_machining_real_gouge_and_shank_audit() -> None:
    """Curved port 5X machining must run real 1.0*R sphere + 1.0*R shank BVH audit."""
    port = generate_port_machining_5axis(
        PortMachiningSpec(bend_angle_deg=60.0, tool_diameter_mm=10.0)
    )
    assert port.gouge_verified is True
    assert port.gouge_count == 0
    assert port.shank_collisions == 0
    assert port.bvh_collisions == 0
    assert port.release_gate == "PASS"


# ---------------------------------------------------------------------------
# P0-02: 5-Axis rewind/retract must continuously verify G00 against clamps
# ---------------------------------------------------------------------------


def test_p0_02_five_axis_rewind_retract_clears_clamp_on_g00() -> None:
    """Exact audit scenario: DMU 50 rewind between C0 and C180 must not rapid through clamp at (0,0,20)."""
    machine = get_machine_profile("dmu50_5axis")
    clamp = BoxFixture(name="center_clamp", bmin=(-2.0, -2.0, 18.0), bmax=(2.0, 2.0, 22.0))
    setup = SetupSpec(
        id="s_rewind",
        name="Rewind Clamp Test",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=15.0),
    )
    tool = ToolSpec(
        id="T1",
        number=1,
        offset=1,
        name="Ball D6",
        category=ToolCategory.BALLMILL,
        diameter=6.0,
        flute_length=20.0,
        holder_diameter=24.0,
        holder_length=40.0,
    )
    op_tp = OperationToolpath(
        operation_id="op_rw",
        operation_name="Rewind test",
        operation_kind="mill_5axis_multiaxis",
        tool_id="T1",
        tool_number=1,
        tool_offset=1,
        is_5axis=True,
        blocks=[
            ToolpathBlock(motion=MotionType.LINEAR, x=-10.0, y=0.0, z=10.0, a=60.0, c=0.0, feed=600.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=10.0, y=0.0, z=10.0, a=60.0, c=180.0, feed=600.0),
        ],
    )
    cfg = ToolAxisOptimizationConfig(
        enable_rewind_retract=True,
        rewind_retract_distance_mm=15.0,
        rewind_clearance_z_mm=10.0,
        max_rotary_jump_deg=90.0,
    )
    opt_tp, rep = auto_tilt_and_rewind_5axis(
        op_tp,
        setup,
        tool,
        machine,
        extra_fixture_boxes=[clamp],
        config=cfg,
    )

    assert rep.rewind_events >= 1
    assert rep.remaining_collisions == 0

    # Independently sample EVERY G00 segment in opt_tp and prove zero intersection with clamp X[-2..2] Y[-2..2] Z[18..22]
    px, py, pz = -10.0, 0.0, 10.0
    have_p = False
    for blk in opt_tp.blocks:
        if blk.motion not in {MotionType.RAPID, MotionType.LINEAR}:
            continue
        nx = px if blk.x is None else float(blk.x)
        ny = py if blk.y is None else float(blk.y)
        nz = pz if blk.z is None else float(blk.z)
        if have_p and blk.motion == MotionType.RAPID:
            for k in range(41):
                t = k / 40.0
                sx = px + t * (nx - px)
                sy = py + t * (ny - py)
                sz = pz + t * (nz - pz)
                inside_clamp = (-2.0 - 3.0 <= sx <= 2.0 + 3.0) and (-2.0 - 3.0 <= sy <= 2.0 + 3.0) and (18.0 <= sz <= 22.0 + 3.0)
                assert not inside_clamp, f"Rewind G00 penetrated clamp at ({sx:.2f}, {sy:.2f}, {sz:.2f})"
        px, py, pz = nx, ny, nz
        have_p = True


# ---------------------------------------------------------------------------
# P0-03: Continuous swept fixture collision between frames + per-op tool sizing
# ---------------------------------------------------------------------------


def test_p0_03_fixture_continuous_swept_between_frames_and_per_op_tool() -> None:
    """Exact audit scenario: 10x10x20 clamp at X=0 must be caught on X=-50 -> +50 without intermediate waypoint."""
    asm = FixtureAssemblySpec(
        setup_id="s1",
        components=[
            FixtureComponentSpec(
                id="clamp_mid",
                name="Mid Clamp 10x10x20",
                kind="step_block",
                dimensions_mm=(10.0, 10.0, 20.0),
                pos_mm=(0.0, 0.0, 0.0),
            )
        ],
    )

    frames_2pt = [
        {"x": -50.0, "y": 0.0, "z": 2.0, "op_id": "op1", "frame_index": 0},
        {"x": 50.0, "y": 0.0, "z": 2.0, "op_id": "op1", "frame_index": 1},
    ]
    frames_3pt = [
        {"x": -50.0, "y": 0.0, "z": 2.0, "op_id": "op1", "frame_index": 0},
        {"x": 0.0, "y": 0.0, "z": 2.0, "op_id": "op1", "frame_index": 1},
        {"x": 50.0, "y": 0.0, "z": 2.0, "op_id": "op1", "frame_index": 2},
    ]

    rep_2pt = check_fixture_assembly_collisions(asm, frames_2pt, tool_radius_mm=3.0, holder_radius_mm=12.0)
    rep_3pt = check_fixture_assembly_collisions(asm, frames_3pt, tool_radius_mm=3.0, holder_radius_mm=12.0)

    assert rep_2pt.collision_free is False, "Continuous swept fixture check missed obstacle between X=-50 and X=+50!"
    assert rep_2pt.collision_count >= 1
    assert rep_2pt.machine_tree_hits >= 1
    assert rep_3pt.collision_free is False

    # Per-operation tool sizing: op1 uses tiny R=2 mm at Y=13 (clears clamp Y[-5..5]),
    # op2 uses large face mill R=12 mm at Y=13 (MUST hit clamp Y[-5..5]!)
    multi_op_frames = [
        {"x": -20.0, "y": 13.0, "z": 2.0, "op_id": "op_small", "frame_index": 0, "tool_radius_mm": 2.0, "holder_radius_mm": 4.0},
        {"x": 20.0, "y": 13.0, "z": 2.0, "op_id": "op_small", "frame_index": 1, "tool_radius_mm": 2.0, "holder_radius_mm": 4.0},
        {"x": -20.0, "y": 13.0, "z": 2.0, "op_id": "op_large", "frame_index": 2, "tool_radius_mm": 12.0, "holder_radius_mm": 18.0},
        {"x": 20.0, "y": 13.0, "z": 2.0, "op_id": "op_large", "frame_index": 3, "tool_radius_mm": 12.0, "holder_radius_mm": 18.0},
    ]
    rep_multi = check_fixture_assembly_collisions(asm, multi_op_frames, tool_radius_mm=2.0, holder_radius_mm=4.0)
    assert rep_multi.collision_free is False
    assert any(h.op_id == "op_large" for h in rep_multi.hits)


# ---------------------------------------------------------------------------
# P0-04: Rust TriDexelStock & VoxelIpwStock lateral rapid G00 full-diameter check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("y_pos", "expect_hit"),
    [(22.0, True), (24.0, True), (24.9, True), (25.1, False)],
)
def test_p0_04_tridexel_voxel_and_gcode_sim_catch_lateral_rapid_g00(y_pos: float, expect_hit: bool) -> None:
    """Exact audit scenario: stock Y[-20;20], D10 cutter (R=5) lateral G00 at Y=22, 24, 24.9 vs 25.1."""
    # 1) Direct Rust TriDexelStock
    td = _rust_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 36, 36, 24)
    td.apply_5axis_sweep(
        [-15.0, y_pos, -5.0],
        [15.0, y_pos, -5.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        5.0,
        20.0,
        False,
        True,
        "lat_td",
        1,
    )
    td_colls = json.loads(td.collisions_json())
    assert any(c["code"] == "RAPID_IN_STOCK" for c in td_colls) is expect_hit

    # 2) Direct Rust VoxelIpwStock
    vx = _rust_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 36, 36, 20)
    vx.apply_5axis_sweep(
        (-15.0, y_pos, -5.0),
        (0.0, 0.0, 1.0),
        (15.0, y_pos, -5.0),
        (0.0, 0.0, 1.0),
        5.0,
        20.0,
        False,
        True,
        "lat_vx",
        1,
    )
    vx_colls = json.loads(vx.collisions_json())
    assert any(c["code"] == "RAPID_IN_STOCK" for c in vx_colls) is expect_hit

    # 3) End-to-end simulate_gcode_kinematic
    nc = f"%\nO6004\nG21 G17 G90\nG00 X-15. Y{y_pos:.1f} Z-5.\nG00 X15. Y{y_pos:.1f} Z-5.\nG00 Z20.\nM30\n%\n"
    sim = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc,
            dialect="fanuc",
            stock_box=(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0),
            tool_diameter_mm=10.0,
            tool_flute_length_mm=20.0,
            run_tri_dexel=True,
        )
    )
    assert any(c["code"] == "RAPID_IN_STOCK" for c in sim.collisions) is expect_hit
    if expect_hit:
        assert sim.valid is False
        assert sim.release_gate == "FAIL"


def test_p0_04_holder_rapid_collision_detected_in_gcode_sim() -> None:
    """Rapid G00 where cutter clears stock Z but wider holder hits stock overhang must trigger RAPID_IN_STOCK."""
    nc = "%\nO6044\nG21 G17 G90\nG00 X-15. Y28. Z-15.\nG00 X15. Y28. Z-15.\nM30\n%\n"
    # Stock Y[-20;20] Z[-20;10], D10 cutter (R=5) clears at Y=28, but D30 holder (R=15, edge Y=13) hits!
    sim = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc,
            dialect="fanuc",
            stock_box=(-20.0, 20.0, -20.0, 20.0, -20.0, 10.0),
            tool_diameter_mm=10.0,
            tool_flute_length_mm=10.0,
            tool_holder_diameter_mm=30.0,
            tool_holder_length_mm=25.0,
            run_tri_dexel=True,
        )
    )
    assert sim.valid is False
    assert sim.release_gate == "FAIL"
    assert any(c["code"] == "RAPID_IN_STOCK" for c in sim.collisions)


# ---------------------------------------------------------------------------
# P0-05: Gouge > 0 MUST set valid=False and release_gate="FAIL"
# ---------------------------------------------------------------------------


def test_p0_05_gcode_simulator_fails_on_4mm_gouge() -> None:
    """Exact audit scenario: 4.0 mm gouge at tol=0.005 mm must return valid=False and release_gate='FAIL'."""
    nc = "%\nO6005\nG21 G17 G90\nG00 X5. Y0. Z10.\nG01 X10. Y0. Z-4. F100.\nG00 Z10.\nM30\n%\n"
    sim = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc,
            dialect="fanuc",
            stock_box=(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0),
            tool_diameter_mm=6.0,
            deviation_tolerance_mm=0.005,
            target_vertices=[10.0, 0.0, 0.0],
            target_normals=[0.0, 0.0, 1.0],
            run_tri_dexel=True,
        )
    )
    assert sim.tri_dexel_used is True
    assert sim.gouge_count >= 1
    assert sim.max_gouge_mm >= 3.5
    assert sim.valid is False
    assert sim.release_gate == "FAIL"
    assert any("GOUGE_DETECTED" in r for r in sim.release_gate_reasons)


# ---------------------------------------------------------------------------
# P0-06: Unified release gate blocks ISO error & RAPID_IN_STOCK in service + API
# ---------------------------------------------------------------------------


def _make_custom_mill_service_project(svc: OpenCAMService, pid: str, blocks: list[ToolpathBlock]) -> str:
    from opencam.service import _ProjectSession

    tool = ToolSpec(
        id="T01",
        number=1,
        offset=1,
        name="Endmill D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,
        flute_length=25.0,
    )
    setup = SetupSpec(
        id="s1",
        name="Setup 1",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=20.0),
        operations=[
            OperationSpec(
                id="op1",
                name="Custom Op",
                kind=OperationKind.MILL_2D_CONTOUR,
                tool_id="T01",
                enabled=True,
            )
        ],
    )
    proj = ProjectSpec(
        name="GateTest",
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[tool],
        setups=[setup],
    )
    op_tp = OperationToolpath(
        operation_id="op1",
        operation_name="Custom Op",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=blocks,
    )
    op_tp.recompute_metrics()
    sess = _ProjectSession(
        project_id=pid,
        project=proj,
        toolpaths={"s1": SetupToolpath(setup_id="s1", setup_name="Setup 1", program_number=6006, operations=[op_tp])},
    )
    svc._projects[pid] = sess
    return pid


def test_p0_06_release_gate_blocks_impossible_arc_and_rapid_crash_in_service_and_api(tmp_path) -> None:
    """Both impossible arc R3 on 20mm chord and RAPID_IN_STOCK must set all_valid=False & HTTP 422."""
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)

    # Scenario A: Impossible arc (chord=20mm, R=3mm)
    pid_arc = _make_custom_mill_service_project(
        svc,
        "proj_arc",
        [
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=18.0, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.ARC_CW, x=20.0, y=0.0, z=18.0, r=3.0, feed=300.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    res_arc = svc.postprocess(pid_arc, setup_id="s1", postprocessor="fanuc")
    assert res_arc.all_valid is False
    assert res_arc.release_gate == "FAIL"
    assert res_arc.setups[0].iso_verification.valid is False
    assert res_arc.setups[0].verification.valid is False

    r_block = client.get(f"/api/projects/{pid_arc}/gcode/s1/download?postprocessor=fanuc")
    assert r_block.status_code == 422
    r_draft = client.get(f"/api/projects/{pid_arc}/gcode/s1/download?postprocessor=fanuc&allow_draft=true")
    assert r_draft.status_code == 200
    assert r_draft.headers.get("X-OpenCAM-Draft-Export") == "true"

    # Scenario B: Rapid G00 crash directly into solid stock (Z=5 inside stock Z[0..20])
    pid_crash = _make_custom_mill_service_project(
        svc,
        "proj_crash",
        [
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=30.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=5.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    res_crash = svc.postprocess(pid_crash, setup_id="s1", postprocessor="fanuc")
    assert res_crash.all_valid is False
    assert res_crash.release_gate == "FAIL"
    assert any("RAPID_IN_STOCK" in r for r in res_crash.release_gate_reasons)

    r_block2 = client.get(f"/api/projects/{pid_crash}/gcode/s1/download?postprocessor=fanuc")
    assert r_block2.status_code == 422

    # Scenario C: Valid collision-free program passes release gate & downloads HTTP 200
    pid_ok = _make_custom_mill_service_project(
        svc,
        "proj_ok",
        [
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=18.0, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, z=18.0, feed=300.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=30.0, live_tool=True),
        ],
    )
    res_ok = svc.postprocess(pid_ok, setup_id="s1", postprocessor="fanuc")
    assert res_ok.all_valid is True
    assert res_ok.release_gate == "PASS"
    r_ok = client.get(f"/api/projects/{pid_ok}/gcode/s1/download?postprocessor=fanuc")
    assert r_ok.status_code == 200
    assert r_ok.headers.get("X-OpenCAM-Release-Gate") == "PASS"


# ---------------------------------------------------------------------------
# P0-07: Mold 3D exact ball-tip envelope height on inclined & curved surfaces
# ---------------------------------------------------------------------------


def test_p0_07_mold_3d_exact_ball_env_z_zero_gouge_on_plane_and_paraboloid() -> None:
    """Exact audit scenario: Z = X with R = 5 mm must give z_tip = 5*(sqrt(2)-1) ≈ 2.071068 mm."""
    r = 5.0
    z_exact = r * (math.sqrt(2.0) - 1.0)
    z_est = _ball_env_z(lambda x, y: x, 0.0, 0.0, r)
    assert z_est == pytest.approx(z_exact, abs=1e-5)
    assert z_est >= z_exact - 1e-6

    # Check across the entire inclined plane via rest machining toolpath (0 gouge everywhere)
    cfg = Mold3DConfig(
        x_min=-10.0,
        x_max=10.0,
        y_min=-6.0,
        y_max=6.0,
        z_safe=25.0,
        grid_step_mm=2.0,
        stepover_mm=3.0,
        prev_tool_radius_mm=10.0,
        tool_radius_mm=5.0,
        min_rest_mm=0.01,
    )
    tp, n_pts = generate_3d_rest_machining_toolpath(lambda x, y: x, cfg)
    assert n_pts > 0
    for b in tp.blocks:
        if b.motion == MotionType.LINEAR and b.x is not None and b.z is not None:
            expected_min = float(b.x) + z_exact
            assert float(b.z) >= expected_min - 1e-4, f"Gouge on Z=X at X={b.x}: Z={b.z} < {expected_min}"

    # Curved paraboloid Z = 0.05 * (X^2 + Y^2), check sphere center clearance on dense grid
    def parab(x: float, y: float) -> float:
        return 0.05 * (x * x + y * y)

    z_p = _ball_env_z(parab, 4.0, -3.0, r)
    zc = z_p + r
    for dx in np.linspace(-r, r, 41):
        for dy in np.linspace(-r, r, 41):
            if dx * dx + dy * dy <= r * r:
                zs = parab(4.0 + float(dx), -3.0 + float(dy))
                z_sph_bot = zc - math.sqrt(max(0.0, r * r - float(dx) ** 2 - float(dy) ** 2))
                assert z_sph_bot >= zs - 1e-4


# ---------------------------------------------------------------------------
# P0-08: Shopfloor trim never removes safe retract or produces low-Z rapid
# ---------------------------------------------------------------------------


def test_p0_08_shopfloor_trim_preserves_safe_retract_when_rapid_deleted() -> None:
    """Exact audit scenario: deleting G00 Z10 between cuts must inject safe retract before G00 X30."""
    op = OperationToolpath(
        operation_id="op_trim",
        operation_name="Trim Safe Retract Test",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0),
            ToolpathBlock(motion=MotionType.LINEAR, z=-5.0, feed=100.0),
            ToolpathBlock(motion=MotionType.RAPID, z=10.0),
            ToolpathBlock(motion=MotionType.RAPID, x=30.0),
            ToolpathBlock(motion=MotionType.LINEAR, z=-3.0, feed=100.0),
            ToolpathBlock(motion=MotionType.RAPID, z=10.0),
        ],
    )
    op.recompute_metrics()

    # Delete block 2 (the intermediate G00 Z10 retract)
    trimmed, meta = trim_toolpath_segments(op, ToolpathTrimSpec(mode="indices", block_indices=[2], reconnect_rapid=True))
    assert meta["removed_blocks"] == 1
    assert meta["retract_bridges_inserted"] >= 1

    # Walk modal coordinates and prove NO horizontal RAPID occurs at cutting depth (Z <= 0)
    cx, cy, cz = 0.0, 0.0, 35.0
    for b in trimmed.blocks:
        nx = cx if b.x is None else float(b.x)
        ny = cy if b.y is None else float(b.y)
        nz = cz if b.z is None else float(b.z)
        if b.motion == MotionType.RAPID and math.hypot(nx - cx, ny - cy) > 1e-3:
            assert cz >= 10.0 - 1e-3 and nz >= 10.0 - 1e-3, (
                f"Unsafe rapid move at cutting depth: ({cx},{cy},{cz}) -> ({nx},{ny},{nz})"
            )
        cx, cy, cz = nx, ny, nz

    # Delete final retract block (index 5) -> must automatically append TRIM FINAL RETRACT
    trimmed_end, meta_end = trim_toolpath_segments(
        op, ToolpathTrimSpec(mode="indices", block_indices=[5], reconnect_rapid=True)
    )
    assert meta_end["retract_bridges_inserted"] >= 1
    assert trimmed_end.blocks[-1].motion == MotionType.RAPID
    assert (trimmed_end.blocks[-1].z or 0.0) >= 20.0


# ---------------------------------------------------------------------------
# P1-19 + Fast Rust G-code verifier impossible arc
# ---------------------------------------------------------------------------


def test_p1_19_lathe_dexel_no_045mm_deadzone_and_rust_fast_arc_reject() -> None:
    """LatheDexelStock must flag 0.4 mm rapid penetration (R9.6 in R10 stock) without 0.45mm deadzone."""
    lathe = _rust_sim.LatheDexelStock(-40.0, 0.0, 10.0, 0.0, False, 120)
    lathe.apply_turning_segment(15.0, -10.0, 9.6, -10.0, 0.4, True, False, -55.0, "op_lathe", 1)
    colls = json.loads(lathe.collisions_json())
    assert any(c["code"] == "RAPID_IN_STOCK" for c in colls), f"Missed 0.4mm lathe rapid crash: {colls}"

    # Fast Rust G-code verifier must reject impossible arc R3 on 20 mm chord
    bad_nc = "%\nO1000\nG21 G17 G90\nG00 X0. Y0. Z10.\nG01 Z-2. F100.\nG02 X20. Y0. R3. F200.\nG00 Z10.\nM30\n%\n"
    fast_rep = json.loads(_rust_sim.verify_gcode_fast(bad_nc, "fanuc"))
    assert fast_rep["valid"] is False
    assert any("impossible arc" in e.lower() for e in fast_rep["errors"])
