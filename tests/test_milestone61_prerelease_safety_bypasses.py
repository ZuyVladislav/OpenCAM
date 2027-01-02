"""Milestone 61 pre-release cross-audit safety bypass regression tests.

Covers secondary safety bypass vectors across 5-axis impellers/ports, 5-axis tilted
fixture sweeps, lateral X-axis rapid checks, direct postprocess/MCP/REST release gating
on coarse flat-triangle CAD meshes, 3D mold finishing ball-envelope height, modal spindle
RPM fallback in G84 tapping, locked 6-DOF robot wrist singularity accuracy, and 8-axis
track + positioner URScript output.
"""

from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np
import opencam_sim as _rust_sim
import pytest
import trimesh
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.impeller_5axis import (
    ImpellerSpec,
    PortMachiningSpec,
    _ac_deg_to_vector,
    _build_impeller_mesh,
    _build_port_wall_mesh,
    generate_impeller_blade_5axis,
    generate_port_machining_5axis,
)
from opencam.cam.mold_3d import (
    Mold3DConfig,
    generate_spiral_morph_finish_toolpath,
    generate_steep_and_shallow_toolpath,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import (
    CycleTapData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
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
from opencam.postprocessors import get_postprocessor
from opencam.robotics.kinematics import (
    ExternalAxesConfig,
    RobotPose,
    _rotation_error_deg,
    forward_kinematics,
    get_robot_spec,
    matrix_to_euler_zyx,
    plan_robot_joint_trajectory,
)
from opencam.robotics.postprocessors import postprocess_robot_trajectory
from opencam.service import OpenCAMService


@pytest.mark.parametrize(
    ("tool_d", "blades", "twist"),
    [(4.0, 6, 30.0), (6.0, 6, 35.0), (8.0, 5, 25.0)],
)
def test_impeller_continuous_interframe_swept_zero_penetration(
    tool_d: float, blades: int, twist: float
) -> None:
    """Impeller G-code must have 0 sphere gouges not only at waypoints, but along all inter-frame sweeps."""
    spec = ImpellerSpec(
        blade_count=blades,
        splitter_blades=True,
        tool_diameter_mm=tool_d,
        twist_angle_deg=twist,
    )
    res = generate_impeller_blade_5axis(spec)
    assert res.release_gate == "PASS"
    assert res.gouge_count == 0
    assert res.bvh_collisions == 0

    verts, indices, _ = _build_impeller_mesh(spec)
    bvh = _rust_sim.TriangleBvh(verts, indices)
    tr = tool_d * 0.5
    tan_taper = math.tan(math.radians(spec.tool_taper_half_angle_deg))
    flute_l = spec.flute_length_mm
    holder_r = max(spec.holder_diameter_mm * 0.5, tr + flute_l * tan_taper + 0.5)
    poses: list[tuple[np.ndarray, float, float]] = []
    for ln in res.gcode.splitlines():
        m = re.search(
            r"G0[01]\s+X([-\d.]+)\s+Y([-\d.]+)\s+Z([-\d.]+)\s+A([-\d.]+)\s+C([-\d.]+)",
            ln,
        )
        if m:
            x, y, z, a_d, c_d = map(float, m.groups())
            poses.append((np.array([x, y, z], dtype=np.float64), a_d, c_d))

    assert len(poses) >= 80
    # Strict RE-P2-03 check: full radius (no -0.02mm discount), <=0.005mm threshold,
    # unbounded sub-stepping, direct unwrapped A/C rotary interpolation, full lower flute + cone + holder.
    swept_caps = []
    for i in range(1, len(poses)):
        p0, a0, c0 = poses[i - 1]
        p1, a1, c1 = poses[i]
        dist = float(np.linalg.norm(p1 - p0))
        da = a1 - a0
        dc = ((c1 - c0 + 180.0) % 360.0) - 180.0
        rot_span = max(abs(da), abs(dc))
        n_sub = max(1, int(math.ceil(dist / 0.5)), int(math.ceil(rot_span / 1.5)))
        for s in range(0, n_sub + 1):
            if i > 1 and s == 0:
                continue
            t = s / n_sub
            pm = p0 + t * (p1 - p0)
            am = a0 + t * da
            cm = c0 + t * dc
            axm = _ac_deg_to_vector(am, cm)
            # Full-radius ball tip + lower 22% flute + tapered cone + holder
            sc = pm + axm * tr
            swept_caps.append(
                ((float(sc[0]), float(sc[1]), float(sc[2])), (float(sc[0]), float(sc[1]), float(sc[2])), tr)
            )
            h_f0 = tr + 0.5
            h_f1 = min(flute_l * 0.25, tr + 3.0)
            for hf in (h_f0, h_f1, flute_l * 0.5, flute_l):
                p_c = pm + axm * hf
                r_c = tr + max(0.0, hf - tr) * tan_taper
                swept_caps.append(
                    ((float(p_c[0]), float(p_c[1]), float(p_c[2])), (float(p_c[0]), float(p_c[1]), float(p_c[2])), r_c)
                )
            hp0 = pm + axm * (flute_l + 0.2)
            hp1 = pm + axm * (flute_l + 30.0)
            swept_caps.append(
                ((float(hp0[0]), float(hp0[1]), float(hp0[2])), (float(hp1[0]), float(hp1[1]), float(hp1[2])), holder_r)
            )
    s_res = bvh.check_capsules_batch(swept_caps)
    hits = [pen for hit, pen, _ in s_res if hit and pen > 0.005]
    assert not hits, f"Impeller D{tool_d} B{blades} had {len(hits)} inter-frame swept hits (max={max(hits):.4f} mm)"


@pytest.mark.parametrize(("bend_deg", "tool_d"), [(45.0, 8.0), (60.0, 10.0), (75.0, 10.0)])
def test_port_machining_interframe_transfer_never_chords_through_wall(
    bend_deg: float, tool_d: float
) -> None:
    """Dual-end port machining inlet->outlet rapid transfer must bypass tubular wall cleanly."""
    pspec = PortMachiningSpec(bend_angle_deg=bend_deg, tool_diameter_mm=tool_d)
    pres = generate_port_machining_5axis(pspec)
    assert pres.release_gate == "PASS"
    assert pres.gouge_count == 0
    assert pres.bvh_collisions == 0

    pverts, pindices = _build_port_wall_mesh(pspec)
    pbvh = _rust_sim.TriangleBvh(pverts, pindices)
    tr = tool_d * 0.5
    p_pts: list[np.ndarray] = []
    for ln in pres.gcode.splitlines():
        m = re.search(
            r"G0[01]\s+X([-\d.]+)\s+Y([-\d.]+)\s+Z([-\d.]+)\s+A([-\d.]+)\s+C([-\d.]+)",
            ln,
        )
        if m:
            x, y, z = float(m.group(1)), float(m.group(2)), float(m.group(3))
            p_pts.append(np.array([x, y, z], dtype=np.float64))

    caps = []
    for i in range(1, len(p_pts)):
        p0, p1 = p_pts[i - 1], p_pts[i]
        dist = float(np.linalg.norm(p1 - p0))
        n_sub = max(1, min(80, int(math.ceil(dist / 1.0))))
        for s in range(1, n_sub):
            pm = p0 + (s / n_sub) * (p1 - p0)
            caps.append(((float(pm[0]), float(pm[1]), float(pm[2])), (float(pm[0]), float(pm[1]), float(pm[2])), tr - 0.04))
    res = pbvh.check_capsules_batch(caps)
    wall_hits = [pen for hit, pen, _ in res if hit and pen > 0.05]
    assert not wall_hits, f"Port bend={bend_deg} had {len(wall_hits)} swept wall hits (max={max(wall_hits):.3f} mm)"


def test_fixture_collision_5x_rotary_angles_without_explicit_axis_and_modal_service(
    tmp_path: pathlib.Path,
) -> None:
    """Tilted 5X sweep specified via rotary angles A/B/C (without ax/ay/az) must detect holder collision."""
    asm = FixtureAssemblySpec(
        setup_id="s1",
        components=[
            FixtureComponentSpec(
                id="tall_pillar",
                name="Tall Pillar 10x10x45",
                kind="step_block",
                dimensions_mm=(10.0, 10.0, 45.0),
                pos_mm=(0.0, 0.0, 0.0),
            )
        ],
    )
    frames_5x = [
        {"x": -50.0, "y": 25.0, "z": 5.0, "a": 45.0, "c": 0.0, "op_id": "op5x", "frame_index": 0},
        {"x": 50.0, "y": 25.0, "z": 5.0, "a": 45.0, "c": 0.0, "op_id": "op5x", "frame_index": 1},
    ]
    rep = check_fixture_assembly_collisions(asm, frames_5x, tool_radius_mm=3.0, holder_radius_mm=15.0)
    assert rep.collision_free is False
    assert rep.collision_count >= 1

    # Service-level check with modal rotary A=45 on first block and omitted A on second block
    svc = OpenCAMService(workspace_dir=tmp_path)
    tool = ToolSpec(
        id="T1",
        number=1,
        offset=1,
        name="Ball D6",
        category=ToolCategory.BALLMILL,
        diameter=6.0,
        flute_length=20.0,
        holder_diameter=30.0,
        holder_length=45.0,
    )
    setup = SetupSpec(
        id="s1",
        name="S1",
        stock=StockSpec(kind=StockKind.BOX, width=80.0, depth=80.0, height=15.0),
    )
    pid = svc.register_project(
        ProjectSpec(name="FixModal5X", machine_key="dmu50_5axis", tools=[tool], setups=[setup])
    ).project_id
    svc.upsert_fixture_component(
        pid,
        "s1",
        {
            "id": "tall_pillar",
            "name": "Tall Pillar",
            "kind": "step_block",
            "dimensions_mm": [10.0, 10.0, 45.0],
            "pos_mm": [0.0, 0.0, 0.0],
        },
    )
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1",
        setup_name="S1",
        program_number=6103,
        operations=[
            OperationToolpath(
                operation_id="op_modal_a",
                operation_name="Modal 5X",
                operation_kind="mill_5axis_multiaxis",
                tool_id="T1",
                tool_number=1,
                tool_offset=1,
                is_5axis=True,
                blocks=[
                    ToolpathBlock(motion=MotionType.RAPID, x=-50.0, y=28.0, z=5.0, a=45.0, c=0.0),
                    ToolpathBlock(motion=MotionType.LINEAR, x=50.0, y=28.0, z=5.0, feed=500.0),
                ],
            )
        ],
    )
    svc_rep = svc.check_fixture_assembly_collisions_in_setup(pid, "s1")
    assert svc_rep["collision_free"] is False


@pytest.mark.parametrize(
    ("x_pos", "expect_hit"),
    [(22.0, True), (24.0, True), (24.9, True), (-24.9, True), (25.1, False), (-25.1, False)],
)
@pytest.mark.parametrize("is_ball", [False, True])
def test_lateral_rapid_g00_along_x_axis_flat_and_ball(
    x_pos: float, expect_hit: bool, is_ball: bool
) -> None:
    """Both TriDexelStock and VoxelIpwStock must catch full-diameter lateral G00 along X axis."""
    td = _rust_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 36, 36, 24)
    td.apply_5axis_sweep(
        [x_pos, -15.0, -6.0], [x_pos, 15.0, -6.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 20.0, is_ball, True, "op", 1
    )
    assert any(c["code"] == "RAPID_IN_STOCK" for c in json.loads(td.collisions_json())) is expect_hit

    vx = _rust_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -10.0, 0.0, 36, 36, 20)
    vx.apply_5axis_sweep(
        (x_pos, -15.0, -6.0), (0.0, 0.0, 1.0), (x_pos, 15.0, -6.0), (0.0, 0.0, 1.0), 5.0, 20.0, is_ball, True, "op", 1
    )
    assert any(c["code"] == "RAPID_IN_STOCK" for c in json.loads(vx.collisions_json())) is expect_hit


def test_direct_postprocess_rest_and_mcp_block_gouge_and_incomplete_gates(
    tmp_path: pathlib.Path,
) -> None:
    """Direct postprocess/REST/MCP must catch mid-face gouge on coarse 8-vertex box & block export."""
    app = create_app(workspace_dir=tmp_path)
    svc = app.state.service
    client = TestClient(app)
    mcp = OpenCAMMCPServer(service=svc)

    # Coarse 8-vertex box (corners at +/-30, +/-30, 0..20) with a 4 mm mid-face gouge along Y=0, Z=16
    part_box = trimesh.creation.box(extents=(60.0, 60.0, 20.0))
    part_box.apply_translation([0.0, 0.0, 10.0])
    stl_path = tmp_path / "coarse_target.stl"
    part_box.export(str(stl_path))
    part_id = svc.import_part(stl_path).part_id

    tool = ToolSpec(
        id="T01", number=1, offset=1, name="D10", category=ToolCategory.ENDMILL, diameter=10.0, flute_length=25.0
    )
    setup = SetupSpec(
        id="s1",
        name="S1",
        stock=StockSpec(kind=StockKind.BOX, width=60.0, depth=60.0, height=20.0),
        operations=[OperationSpec(id="op1", name="Midface Gouge", kind=OperationKind.MILL_2D_CONTOUR, tool_id="T01")],
    )
    pid = svc.register_project(
        ProjectSpec(name="MidfaceGouge", machine_key="haas_vf2_mill", postprocessor="fanuc", tools=[tool], setups=[setup])
    ).project_id
    svc._projects[pid].part_id = part_id

    op_gouge = OperationToolpath(
        operation_id="op1",
        operation_name="Midface Gouge",
        operation_kind="mill_contour",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_speed=3000, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=-25.0, y=0.0, z=25.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=-25.0, y=0.0, z=16.0, feed=200.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=25.0, y=0.0, z=16.0, feed=300.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=25.0, live_tool=True),
        ],
    )
    op_gouge.recompute_metrics()
    svc._projects[pid].toolpaths["s1"] = SetupToolpath(
        setup_id="s1", setup_name="S1", program_number=6105, operations=[op_gouge]
    )

    # Without calling simulate(include_mesh=True) beforehand, postprocess MUST still catch the 4mm gouge!
    pp = svc.postprocess(pid, setup_id="s1", postprocessor="fanuc", out_dir=tmp_path / "out_nc")
    assert pp.all_valid is False
    assert pp.release_gate == "FAIL"
    assert pp.setups[0].output_file is None
    assert any("GOUGE_DETECTED" in r for r in pp.release_gate_reasons)

    # REST download blocked with 422; MCP cam_download_gcode blocked with ValueError
    assert client.get(f"/api/projects/{pid}/gcode/s1/download?postprocessor=fanuc").status_code == 422
    with pytest.raises(ValueError, match="RELEASE_GATE_BLOCKED"):
        mcp._dispatch_tool("cam_download_gcode", {"project_id": pid, "setup_id": "s1", "postprocessor": "fanuc"})

    # Draft override works cleanly in MCP
    draft_mcp = mcp._dispatch_tool(
        "cam_download_gcode",
        {"project_id": pid, "setup_id": "s1", "postprocessor": "fanuc", "allow_draft": True},
    )
    assert draft_mcp["draft_export"] is True
    assert "G01" in draft_mcp["gcode"]


def test_mold_3d_steep_shallow_and_spiral_morph_gouge_free_on_inclined_plane() -> None:
    """Both steep_and_shallow and spiral_morph finishing must apply _ball_env_z lift when 3D comp is off."""
    cfg = Mold3DConfig(
        x_min=-10.0,
        x_max=10.0,
        y_min=-10.0,
        y_max=10.0,
        tool_radius_mm=5.0,
        enable_3d_comp=False,
    )
    z_lift_exact = 5.0 * (math.sqrt(1.0 + 0.5**2) - 1.0)

    tp_ss, _ = generate_steep_and_shallow_toolpath(lambda x, y: 0.5 * x, cfg)
    tp_sp = generate_spiral_morph_finish_toolpath(lambda x, y: 0.5 * x, cfg, turns=4, points_per_turn=16)

    for label, tp in (("steep_shallow", tp_ss), ("spiral_morph", tp_sp)):
        checked = 0
        for b in tp.blocks:
            if b.motion == MotionType.LINEAR and b.x is not None and b.z is not None:
                checked += 1
                min_safe_z = 0.5 * float(b.x) + z_lift_exact
                assert float(b.z) >= min_safe_z - 1e-4, f"{label} gouged Z=0.5*X at X={b.x}: Z={b.z} < {min_safe_z}"
        assert checked >= 10


@pytest.mark.parametrize("post_key", ["haas", "fanuc", "mazak", "okuma", "syntec", "baltsystem"])
def test_all_iso_posts_modal_spindle_rpm_fallback_in_g84_tap(post_key: str) -> None:
    """When CycleTapData.rpm is 0, G94 tapping feed must inherit modal S400 -> F500 (1.25 * 400)."""
    machine = get_machine_profile("haas_vf2_mill")
    op = OperationToolpath(
        operation_id="op_tap_modal_s",
        operation_name="Tap Modal S400",
        operation_kind="drill",
        tool_id="T02",
        tool_number=2,
        tool_offset=7,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=7),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=400, spindle_dir="CW"),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=10.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=5.0, y=0.0, feed=100.0, feed_mode="G94"),
            ToolpathBlock(
                motion=MotionType.TAP_CYCLE,
                x=20.0,
                y=15.0,
                tap_cycle=CycleTapData(z_bottom=-12.0, r_plane=5.0, pitch=1.25, rpm=0),
            ),
        ],
    )
    nc = get_postprocessor(post_key).post_process(
        SetupToolpath(setup_id="s1", setup_name="S1", program_number=6109, operations=[op]),
        machine,
    )
    assert "F500" in nc, f"{post_key} failed modal S400 -> F500 tapping feed fallback:\n{nc}"


def test_robot_j5_locked_6dof_orientation_and_8x_track_plus_positioner_posts() -> None:
    """With optimize_redundancy=False, J5 avoidance must never rotate TCP Rz by 60 deg; 8X posts keep track + E1/E2."""
    rob = get_robot_spec("abb_irb6700_200")
    for j5_val in (1.0, 4.0, -3.0):
        poses = []
        targets = []
        for q in ([0.0, -30.0, 20.0, 15.0, j5_val, 0.0], [0.0, -30.0, 20.0, 15.0, j5_val, 180.0]):
            T, _ = forward_kinematics(rob, q, tool_length_mm=140.0)
            targets.append(T)
            rx, ry, rz = matrix_to_euler_zyx(T[:3, :3])
            poses.append(RobotPose(x=float(T[0, 3]), y=float(T[1, 3]), z=float(T[2, 3]), rx_deg=rx, ry_deg=ry, rz_deg=rz))
        traj = plan_robot_joint_trajectory(
            "abb_irb6700_200",
            poses,
            tool_length_mm=140.0,
            optimize_redundancy=False,
            avoid_singularities=True,
        )
        assert traj.all_reachable is True
        T_out, _ = forward_kinematics(rob, traj.waypoints[1].joints_deg, tool_length_mm=140.0)
        assert float(np.linalg.norm(T_out[:3, 3] - targets[1][:3, 3])) < 0.5
        assert _rotation_error_deg(T_out[:3, :3], targets[1][:3, :3]) < 1.5

    # 8-axis cell (linear track + 2-axis positioner): all 5 robot dialects must emit track AND tilt AND rotary
    ext_8x = ExternalAxesConfig(track_enabled=True, positioner_enabled=True)
    poses_8x = [
        RobotPose(x=0.0, y=0.0, z=50.0, rx_deg=180.0, ry_deg=0.0, rz_deg=0.0, e1_mm=123.4, e1_tilt_deg=18.5, e2_deg=32.5),
        RobotPose(x=20.0, y=0.0, z=50.0, rx_deg=180.0, ry_deg=0.0, rz_deg=0.0, e1_mm=234.5, e1_tilt_deg=24.5, e2_deg=41.5),
    ]
    traj_8x = plan_robot_joint_trajectory(
        "kuka_kr60_3", poses_8x, external_axes=ext_8x, tool_length_mm=140.0, optimize_redundancy=False
    )
    for dial in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        out_8x = postprocess_robot_trajectory("kuka_kr60_3", traj_8x, poses_8x, dialect=dial)
        code = "\n".join(out_8x.files.values())
        for expected_tok in ("123.4", "234.5", "18.5", "24.5", "32.5", "41.5"):
            assert expected_tok in code, f"8X dialect '{dial}' dropped external axis token {expected_tok}"


def test_hsm_adaptive_and_plunge_preserve_3d_boss_island_without_flank_clip(
    tmp_path: pathlib.Path,
) -> None:
    """2.5D HSM adaptive & plunge roughing without explicit 2D islands must carve & step-guard 3D CAD bosses."""
    from opencam.geometry import PocketPlateParams

    svc = OpenCAMService(workspace_dir=tmp_path / "ws_hsm_island")
    big_part = svc.generate_reference_part(
        "pocket_plate",
        params=PocketPlateParams(
            width=160.0,
            depth=100.0,
            height=30.0,
            pocket_width=100.0,
            pocket_depth=60.0,
            pocket_z=12.0,
        ).model_dump(),
    )
    proj = svc.plan_operations(big_part.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    svc.apply_process_template(proj.project_id, "mill_deep_pocket_hsm")
    pp = svc.postprocess(proj.project_id)
    assert pp.all_valid is True
    assert pp.release_gate == "PASS"
    assert not pp.release_gate_reasons
