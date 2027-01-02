"""Milestone 66 (v0.9.8): Pre-Release Adversarial Cross-Audit Regression Suite.

Verifies closure of second-order bypasses discovered during independent pre-release
audit ahead of OC-ASTRA-04:
1. Spaceless/spaced/dot-decimal ISO G-code, G90 G28 intermediate crash, G52/G92/G10/Macro-B
   coordinate shifts, unit/WCS swaps, and multi-tool final emitted G-code physical auditing.
2. STEP part mesh vertex mutation invalidation (separate render_vertices vs loaded.mesh)
   and immutable get_part_mesh_payload / get_simulation_payload copies.
3. Full in-memory opencam_sim absence fail-closed NOT_VERIFIED across REST, MCP, CLI, GCodeSim & CIMCO.
4. Turning deep ID-boring gouges (>= 4.0 mm, previously masked by pen < 4.0 cap) and
   sub-sampling thin-flange (0.30 mm) radial gouges across include_mesh=False and True.
5. All canned cycles G81..G85 at 0.2 mm / 1.0 mm / 2.0 mm into solid part & modal hole into clamp.
6. Rust VoxelIpwStock & TriDexelStock 0.005 mm / 0.020 mm rapid G00 detection into freshly
   machined internal IPW walls on coarse 18x18x12 grids, 5X 90..180 deg SLERP + translation BVH,
   R=0.10 mm / R=0.20 mm narrow bosses, and R=500 mm G02/G03 mid-chord sagitta accuracy.
7. Swiss-Type sub-spindle M11/M16/M111 premature unclamp rejection, all-5 robot posts FK
   tool_length_mm & damped_singularity_step orientation cap, Brother G77 missing/drifting I pitch
   in Rust verify_gcode_fast, strict boolean allow_draft rejection of non-bool truthy values,
   and concave Wire EDM G40 segment exterior clearance.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import opencam_sim
import pytest
import trimesh
from fastapi.testclient import TestClient
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.api.server import create_app
from opencam.cam.hsm import _guard_25d_linear_blocks_against_mesh
from opencam.cam.impeller_5axis import PortMachiningSpec, generate_port_machining_5axis
from opencam.cam.mold_3d import _ball_env_z
from opencam.cam.rust_accel import HAS_OCL, drop_cutter_batch_mesh
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss, simulate_swiss_multichannel
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis
from opencam.mcp import OpenCAMMCPServer
from opencam.models.cldata import (
    CoolantMode,
    CycleRoughTurnData,
    CycleThreadData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.fixture_assembly import FixtureAssemblySpec, FixtureComponentSpec
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors.base import PostProcessorConfig, get_postprocessor
from opencam.postprocessors.declarative import DeclarativePostDefinition
from opencam.postprocessors.verifier import verify_gcode
from opencam.robotics.kinematics import (
    RobotPose,
    compute_robot_poses_digest,
    plan_robot_joint_trajectory,
)
from opencam.robotics.postprocessors import postprocess_robot_trajectory
from opencam.service import OpenCAMService
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic


def _make_multitool_mill_project(
    tmp_path: Path,
    *,
    two_tools: bool = True,
    with_clamp: bool = True,
    use_step: bool = False,
) -> tuple[OpenCAMService, str, str]:
    svc = OpenCAMService(workspace_dir=tmp_path)
    if use_step:
        shape = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 20.0).Shape()
        part_path = tmp_path / "solid_block.step"
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        writer.Write(str(part_path))
    else:
        box = trimesh.creation.box(extents=[40.0, 40.0, 20.0])
        box.apply_translation([0.0, 0.0, 10.0])
        part_path = tmp_path / "solid_block.stl"
        box.export(part_path)

    imp = svc.import_part(part_path)
    planned = svc.plan_operations(imp.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    pid = planned.project_id
    sess = svc._projects[pid]
    setup = sess.project.setups[0]
    setup.wcs = WorkpieceCoordinateSystem(code="G54", datum_x=0.0, datum_y=0.0, datum_z=0.0, origin_z=0.0)
    setup.stock = StockSpec(width=40.0, depth=40.0, height=20.0, shape="box")

    t1 = ToolSpec(
        id="T01",
        number=1,
        offset=1,
        name="Endmill D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,
        flute_length=25.0,
        overall_length=70.0,
        holder_diameter=28.0,
        holder_length=50.0,
    )
    t2 = ToolSpec(
        id="T02",
        number=2,
        offset=2,
        name="Endmill D6",
        category=ToolCategory.ENDMILL,
        diameter=6.0,
        flute_length=25.0,
        overall_length=65.0,
    )
    sess.project.tools = [t1, t2] if two_tools else [t1]

    op1_blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, live_tool=True),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4000, live_tool=True),
        ToolpathBlock(motion=MotionType.RAPID, x=-15.0, y=-18.0, z=60.0, live_tool=True),
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=15.0,
            y=-18.0,
            z=26.0,
            feed=300.0,
            coolant=CoolantMode.FLOOD,
            live_tool=True,
        ),
        ToolpathBlock(motion=MotionType.RAPID, z=60.0, live_tool=True),
    ]
    ops_spec = [OperationSpec(id="op1", name="Op1", kind=OperationKind.MILL_2D_POCKET, tool_id="T01")]
    ops_tp = [
        OperationToolpath(
            operation_id="op1",
            operation_name="Op1",
            operation_kind="mill_pocket",
            tool_id="T01",
            tool_number=1,
            tool_offset=1,
            live_tool=True,
            blocks=op1_blocks,
        )
    ]
    if two_tools:
        op2_blocks = [
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=5500, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=-12.0, y=18.0, z=60.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=12.0, y=18.0, z=26.0, feed=350.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=60.0, live_tool=True),
        ]
        ops_spec.append(OperationSpec(id="op2", name="Op2", kind=OperationKind.MILL_2D_CONTOUR, tool_id="T02"))
        ops_tp.append(
            OperationToolpath(
                operation_id="op2",
                operation_name="Op2",
                operation_kind="mill_2d_contour",
                tool_id="T02",
                tool_number=2,
                tool_offset=2,
                live_tool=True,
                blocks=op2_blocks,
            )
        )

    for otp in ops_tp:
        otp.recompute_metrics()
    setup.operations = ops_spec
    if with_clamp:
        setup.fixture_assembly = FixtureAssemblySpec(
            setup_id=setup.id,
            components=[
                FixtureComponentSpec(
                    id="clamp_center",
                    name="Center Clamp",
                    kind="strap_clamp",
                    source="preset",
                    pos_mm=(0.0, 0.0, 22.0),
                    dimensions_mm=(10.0, 8.0, 8.0),
                    enabled=True,
                )
            ],
        )
    sess.toolpaths[setup.id] = SetupToolpath(
        setup_id=setup.id,
        setup_name=setup.name,
        program_number=1001,
        operations=ops_tp,
    )
    svc._invalidate_setup_verification_cache(sess, setup.id)
    return svc, pid, setup.id


def test_m66_new_p0_01_spaceless_spaced_offset_and_multitool_injections_blocked(tmp_path: Path) -> None:
    """Spaceless/spaced ISO, G90 G28 intermediate moves, G52/G92/Macro-B shifts, and multi-tool post tampering must FAIL."""
    # Legitimate shop headers/footers/replacements must remain accepted
    clean_cfg = PostProcessorConfig(
        program_header_lines=["G17 G21 G40 G49 G80 G90", "G103 P1", "(SAFE SHOP HEADER)"],
        program_footer_lines=["G53 G00 Z0", "G91 G28 Z0."],
    )
    assert len(clean_cfg.program_header_lines) == 3
    clean_decl = DeclarativePostDefinition(
        key="clean_shop_m88",
        name="Clean Shop M88",
        base_dialect="fanuc",
        config=clean_cfg,
        code_replacements={"M08": "M88", "M09": "M89"},
    )
    assert clean_decl.code_replacements["M08"] == "M88"

    # Malicious header/footer injections (spaceless, spaced, leading-dot, G90 G28 Z2, G52/G92, Macro-B, Sinumerik TRANS)
    for bad_hdr in (
        "G90G0Z2.",
        "G90G00X0Y0Z2.",
        "G 0 Z 2.",
        "g0 z 2.0",
        "G00 Z.5",
        "G90 G28 Z2.",
        "G28 Z2.",
        "G52Z-24.",
        "G52 Z -0.5",
        "G92 Z54.",
        "G10 L2 P1 Z-20.",
        "#5223=-20.",
        "TRANS Z-20",
        "G20",
    ):
        with pytest.raises(ValueError):
            PostProcessorConfig(program_header_lines=[bad_hdr])

    # Malicious code_replacements (spaceless, spaced, offset shift, WCS/unit/incremental swap, bare numeric)
    for bad_rep in (
        {"M08": "M08 G90G0Z2."},
        {"M08": "M08 G 0 Z 2."},
        {"M08": "M08 Z.5"},
        {"M08": "M08 G52Z-0.5"},
        {"M08": "M08 #5223=-20."},
        {"G54": "G55"},
        {"G21": "G20"},
        {"G90": "G91"},
        {"26.": "2."},
    ):
        with pytest.raises(ValueError):
            DeclarativePostDefinition(
                key="bad_decl",
                name="Bad Decl",
                base_dialect="fanuc",
                code_replacements=bad_rep,
            )

    # Multi-tool project with fixture_assembly must PASS cleanly when untampered
    svc, pid, sid = _make_multitool_mill_project(tmp_path, two_tools=True, with_clamp=True)
    pp_clean = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_clean.release_gate == "PASS", pp_clean.release_gate_reasons

    # Defense-in-depth on multi-tool project: custom postprocessor injecting spaceless G90G0Z2. or 0.5mm Z shift
    real_fanuc = get_postprocessor("fanuc")
    for tamper_fn in (
        lambda s: s.replace("M09", "M09\nG90G0Z2."),
        lambda s: s.replace("Z26.", "Z25.5"),
        lambda s: s.replace("Z26.", "Z2."),
    ):
        class _TamperedMultiToolPost:
            file_extension = ".nc"

            def post_process(self, stp: Any, machine: Any, wcs_code: str = "G54", config: Any = None) -> str:
                return tamper_fn(real_fanuc.post_process(stp, machine, wcs_code=wcs_code, config=config))

        orig_resolve = svc._resolve_postprocessor
        svc._resolve_postprocessor = lambda _k: (_TamperedMultiToolPost(), "fanuc")  # type: ignore[method-assign]
        try:
            pp_bad = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
            assert pp_bad.release_gate == "FAIL"
            assert pp_bad.setups[0].gcode == ""
            assert pp_bad.setups[0].gcode_blocked is True

            client = TestClient(create_app(service=svc))
            assert client.get(f"/api/projects/{pid}/gcode/{sid}/download", params={"postprocessor": "fanuc"}).status_code == 422

            mcp = OpenCAMMCPServer(service=svc)
            with pytest.raises(ValueError):
                mcp._dispatch_tool("cam_download_gcode", {"project_id": pid, "setup_id": sid, "postprocessor": "fanuc"})
        finally:
            svc._resolve_postprocessor = orig_resolve  # type: ignore[method-assign]

    # GCodeSim must physically catch G92 and G52 coordinate-shift attacks
    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0]).apply_translation([0.0, 0.0, 10.0])
    tv = np.asarray(box.vertices, dtype=np.float32).ravel().tolist()
    ti = np.asarray(box.faces, dtype=np.uint32).ravel().tolist()
    for nc_shift in (
        "G90 G00 X0 Y0 Z30.\nG92 Z54.\nG01 X15 Y0 Z26. F300.\nM30\n",
        "G90 G52 Z-24.\nG00 X-15 Y0 Z54.\nG01 X15 Y0 Z26. F300.\nM30\n",
        "G90 G00 X0 Y0 Z30.\nG90 G28 Z2.\nM30\n",
    ):
        sim_sh = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=nc_shift,
                dialect="fanuc",
                tool_diameter_mm=10.0,
                stock_box=(-20.0, 20.0, -20.0, 20.0, 0.0, 20.0),
                run_tri_dexel=True,
                target_vertices=tv,
                target_indices=ti,
            )
        )
        assert sim_sh.release_gate == "FAIL"


def test_m66_new_p0_02_step_mesh_vertex_mutation_and_immutable_part_payload(tmp_path: Path) -> None:
    """On a B-Rep STEP part (cached render_vertices), mutating loaded.mesh.vertices MUST invalidate digest & FAIL."""
    svc, pid, sid = _make_multitool_mill_project(tmp_path, two_tools=False, with_clamp=False, use_step=True)
    assert svc.postprocess(pid, setup_id=sid, postprocessor="fanuc").release_gate == "PASS"

    sess = svc._projects[pid]
    part_id = sess.part_id
    assert part_id is not None

    # 1) Mutating returned get_part_mesh_payload dict must NOT corrupt internal render_vertices
    mp1 = svc.get_part_mesh_payload(part_id)
    orig_v2 = mp1["vertices"][2]
    mp1["vertices"][2] = orig_v2 + 500.0
    mp2 = svc.get_part_mesh_payload(part_id)
    assert abs(mp2["vertices"][2] - orig_v2) < 1e-6

    # 2) Shifting loaded.mesh.vertices by +12 mm in Z (so Z=26 cut gouges 6 mm into Z=12..32 block) MUST invalidate PASS -> FAIL!
    ps = svc._parts[part_id]
    ps.loaded.mesh.vertices[:, 2] += 12.0
    pp_shifted = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_shifted.release_gate == "FAIL"
    assert pp_shifted.setups[0].gcode == ""

    # 3) Digest sensitivity for rough_cycle & thread_cycle nested fields
    setup = sess.project.setups[0]
    rc_blk = ToolpathBlock(
        motion=MotionType.ROUGH_CYCLE,
        rough_cycle=CycleRoughTurnData(depth_of_cut=2.0, profile_points=[(20.0, 0.0), (20.0, -30.0)]),
    )
    th_blk = ToolpathBlock(
        motion=MotionType.THREAD_PASS,
        thread_cycle=CycleThreadData(
            pitch=1.5, major_diameter=40.0, minor_diameter=38.0, z_start=2.0, z_end=-25.0, depth=1.0, use_g76=True
        ),
    )
    stp_cyc = SetupToolpath(
        setup_id=sid,
        setup_name="S1",
        program_number=1001,
        operations=[
            OperationToolpath(
                operation_id="op_c",
                operation_name="Cyc",
                operation_kind="lathe_od_rough",
                tool_id="T01",
                tool_number=1,
                tool_offset=1,
                blocks=[rc_blk, th_blk],
            )
        ],
    )
    d1 = svc._compute_setup_verification_digest(sess, setup, stp_cyc)
    rc_blk.rough_cycle.profile_points[1] = (12.0, -30.0)  # type: ignore[union-attr]
    d2 = svc._compute_setup_verification_digest(sess, setup, stp_cyc)
    assert d1 != d2
    th_blk.thread_cycle.minor_diameter = 24.0  # type: ignore[union-attr]
    d3 = svc._compute_setup_verification_digest(sess, setup, stp_cyc)
    assert d2 != d3


def test_m66_new_p0_03_blocked_rust_import_forces_not_verified_everywhere(tmp_path: Path) -> None:
    """Blocking `import opencam_sim` completely via sys.modules['opencam_sim']=None fails closed across all channels."""
    stl_p = tmp_path / "b.stl"
    trimesh.creation.box(extents=[40.0, 40.0, 20.0]).apply_translation([0.0, 0.0, 10.0]).export(stl_p)
    out_dir = tmp_path / "cli_out"
    script = f"""
import argparse, json, pathlib, sys
sys.modules['opencam_sim'] = None
from fastapi.testclient import TestClient
from opencam import cli
from opencam.api.server import create_app
from opencam.mcp import OpenCAMMCPServer
from opencam.service import OpenCAMService

stl = pathlib.Path(r'{str(stl_p)}')
out_d = pathlib.Path(r'{str(out_dir)}')
args = argparse.Namespace(file=str(stl), machine='haas_vf2_mill', post='fanuc', hex_bar=False, engrave='', g71=False, g76=False, allow_draft=False, out=str(out_d))
rc = cli._cmd_process(args)

svc = OpenCAMService(workspace_dir=pathlib.Path(r'{str(tmp_path / "ws")}'))
imp = svc.import_part(stl)
pl = svc.plan_operations(imp.part_id, machine_key='haas_vf2_mill', postprocessor='fanuc')
pid = pl.project_id
sid = svc.get_project(pid).setups[0].id
client = TestClient(create_app(service=svc))
mcp = OpenCAMMCPServer(service=svc)

r_prev = client.post(f'/api/projects/{{pid}}/gcode/preview', json={{'setup_id': sid, 'base_dialect': 'fanuc'}}).json()
r_pp = client.get(f'/api/projects/{{pid}}/gcode', params={{'setup_id': sid}}).json()
r_dl = client.get(f'/api/projects/{{pid}}/gcode/{{sid}}/download')
r_gsim = client.post('/api/gcode/simulate', json={{'gcode': 'G90 G00 X0 Y0 Z-5\\nM30\\n', 'dialect': 'fanuc', 'stock_box': [-20,20,-20,20,-20,0], 'run_tri_dexel': True}}).json()
mcp_blocked = False
try:
    mcp._dispatch_tool('cam_download_gcode', {{'project_id': pid, 'setup_id': sid}})
except ValueError:
    mcp_blocked = True

print(json.dumps({{
    'cli_rc': rc,
    'cli_nc_count': len(list(out_d.glob('*.nc'))),
    'prev_gate': r_prev['release_gate'],
    'prev_gcode': r_prev['gcode'],
    'pp_gate': r_pp['release_gate'],
    'pp_gcode': r_pp['setups'][0]['gcode'],
    'dl_status': r_dl.status_code,
    'mcp_blocked': mcp_blocked,
    'gsim_gate': r_gsim['release_gate'],
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    res = json.loads(lines[-1])
    assert res["cli_rc"] != 0 and res["cli_nc_count"] == 0
    assert res["prev_gate"] == "NOT_VERIFIED" and res["prev_gcode"] == ""
    assert res["pp_gate"] == "NOT_VERIFIED" and res["pp_gcode"] == ""
    assert res["dl_status"] == 422 and res["mcp_blocked"] is True
    assert res["gsim_gate"] == "NOT_VERIFIED"


@pytest.mark.parametrize("include_mesh", [False, True])
def test_m66_new_p0_04_turning_id_bore_deep_gouge_thin_collar_and_micro_subdiv(
    tmp_path: Path, include_mesh: bool
) -> None:
    """Deep 6mm ID-boring gouge (>= 4mm) and 0.30mm thin-collar gouge must FAIL for both include_mesh modes."""
    svc = OpenCAMService(workspace_dir=tmp_path)

    # 1) Hollow tube (inner R=10, outer R=25, Z in [-50, 0]) gouged to R=16 (6.0 mm ID wall gouge!)
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    v_list = [[r_v * math.cos(a), r_v * math.sin(a), z_v] for z_v in (-50.0, 0.0) for r_v in (10.0, 25.0) for a in angles]
    n_a = len(angles)
    f_list = []
    for i in range(n_a):
        ni = (i + 1) % n_a
        f_list.extend(
            [
                [i, ni, 2 * n_a + ni],
                [i, 2 * n_a + ni, 2 * n_a + i],
                [n_a + i, 3 * n_a + ni, n_a + ni],
                [n_a + i, 3 * n_a + i, 3 * n_a + ni],
                [2 * n_a + i, 2 * n_a + ni, 3 * n_a + ni],
                [2 * n_a + i, 3 * n_a + ni, 3 * n_a + i],
                [i, n_a + ni, ni],
                [i, n_a + i, n_a + ni],
            ]
        )
    tube = trimesh.Trimesh(vertices=np.array(v_list, dtype=np.float64), faces=np.array(f_list, dtype=np.int64), process=False)
    tube_stl = tmp_path / "tube.stl"
    tube.export(tube_stl)
    imp_t = svc.import_part(tube_stl)
    pid_t = svc.plan_operations(imp_t.part_id, machine_key="haas_sl30", postprocessor="fanuc").project_id
    sess_t = svc._projects[pid_t]
    setup_t = sess_t.project.setups[0]
    setup_t.wcs = WorkpieceCoordinateSystem(code="G54", datum_x=0.0, datum_y=0.0, datum_z=0.0, origin_z=0.0)
    setup_t.stock = StockSpec(shape="cylinder", outer_diameter=52.0, length=55.0)
    sess_t.project.tools = [ToolSpec(id="T02", number=2, offset=2, name="Bore", category=ToolCategory.BORING, diameter=12.0)]
    otp_id = OperationToolpath(
        operation_id="op_id6",
        operation_name="ID Bore 6mm Gouge",
        operation_kind="lathe_id_bore",
        tool_id="T02",
        tool_number=2,
        tool_offset=2,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1000),
            ToolpathBlock(motion=MotionType.RAPID, x=8.0, z=4.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=16.0, z=2.0, feed=0.15),
            ToolpathBlock(motion=MotionType.LINEAR, x=16.0, z=-30.0, feed=0.15),
            ToolpathBlock(motion=MotionType.LINEAR, x=8.0, z=-30.0, feed=0.15),
            ToolpathBlock(motion=MotionType.RAPID, x=8.0, z=5.0),
        ],
    )
    otp_id.recompute_metrics()
    sess_t.toolpaths[setup_t.id] = SetupToolpath(setup_id=setup_t.id, setup_name="S1", program_number=2001, operations=[otp_id])
    svc._invalidate_setup_verification_cache(sess_t, setup_t.id)
    svc.simulate(pid_t, setup_id=setup_t.id, include_mesh=include_mesh)
    res_id = svc.get_simulation_payload(pid_t, setup_t.id)
    assert res_id.release_gate == "FAIL" and res_id.gouge_free is False
    assert res_id.deviation_map is not None and res_id.deviation_map.max_gouge_mm >= 5.5

    # 2) Thin 0.30 mm collar (R=25 at Z=-30.25) on R=15 shaft cut straight through at X=15.2 without chuck collision
    shaft = trimesh.creation.cylinder(radius=15.0, height=60.0, sections=48).apply_translation([0.0, 0.0, -30.0])
    collar = trimesh.creation.cylinder(radius=25.0, height=0.30, sections=48).apply_translation([0.0, 0.0, -30.25])
    fl_stl = tmp_path / "thin_collar.stl"
    trimesh.util.concatenate([shaft, collar]).export(fl_stl)
    imp_f = svc.import_part(fl_stl)
    pid_f = svc.plan_operations(imp_f.part_id, machine_key="haas_sl30", postprocessor="fanuc").project_id
    sess_f = svc._projects[pid_f]
    setup_f = sess_f.project.setups[0]
    setup_f.wcs = WorkpieceCoordinateSystem(code="G54", datum_x=0.0, datum_y=0.0, datum_z=0.0, origin_z=0.0)
    setup_f.stock = StockSpec(shape="cylinder", outer_diameter=52.0, length=65.0)
    sess_f.project.tools = [ToolSpec(id="T01", number=1, offset=1, name="OD", category=ToolCategory.TURNING_ROUGH, diameter=12.0)]
    otp_col = OperationToolpath(
        operation_id="op_col",
        operation_name="Thin Collar Gouge",
        operation_kind="lathe_od_rough",
        tool_id="T01",
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=1000),
            ToolpathBlock(motion=MotionType.RAPID, x=28.0, z=5.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=15.2, z=2.0, feed=0.2),
            ToolpathBlock(motion=MotionType.LINEAR, x=15.2, z=-42.0, feed=0.2),
            ToolpathBlock(motion=MotionType.LINEAR, x=28.0, z=-42.0, feed=0.2),
            ToolpathBlock(motion=MotionType.RAPID, x=28.0, z=5.0),
        ],
    )
    otp_col.recompute_metrics()
    sess_f.toolpaths[setup_f.id] = SetupToolpath(setup_id=setup_f.id, setup_name="S1", program_number=2002, operations=[otp_col])
    svc._invalidate_setup_verification_cache(sess_f, setup_f.id)
    svc.simulate(pid_f, setup_id=setup_f.id, include_mesh=include_mesh)
    res_col = svc.get_simulation_payload(pid_f, setup_f.id)
    assert res_col.release_gate == "FAIL" and res_col.gouge_free is False
    assert res_col.deviation_map is not None and res_col.deviation_map.max_gouge_mm >= 9.0


@pytest.mark.parametrize("g_cyc", ["G81", "G82", "G83", "G84", "G85"])
def test_m66_new_p0_05_all_canned_cycles_g81_to_g85_at_02mm_into_solid(g_cyc: str) -> None:
    """All 5 canned cycles G81..G85 plunging 0.2 mm into solid target mesh Z0..20 must FAIL."""
    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0]).apply_translation([0.0, 0.0, 10.0])
    tv = np.asarray(box.vertices, dtype=np.float32).ravel().tolist()
    ti = np.asarray(box.faces, dtype=np.uint32).ravel().tolist()
    extra = " P300" if g_cyc == "G82" else (" Q2.0" if g_cyc == "G83" else "")
    nc = f"G90 G17 G21\nS400 M03\nG00 X0 Y0 Z30\n{g_cyc} X0 Y0 Z19.80 R23.{extra} F100.\nG80\nM30\n"
    res = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc,
            dialect="fanuc",
            tool_diameter_mm=10.0,
            target_vertices=tv,
            target_indices=ti,
            run_tri_dexel=False,
        )
    )
    assert res.release_gate == "FAIL" and res.gouge_count >= 1


def test_m66_rust_fresh_ipw_wall_0005mm_5x_slerp_r500_arc_and_narrow_boss() -> None:
    """Rust VoxelIpwStock & TriDexelStock 0.005mm/0.020mm fresh-wall G00 on 18x18x12, 5X SLERP, R=500 arc & R=0.10mm boss."""
    # 1) Freshly machined internal wall Y=15.0 on coarse 18x18x12 grid: 0.005 mm & 0.020 mm MUST collide; +0.020 mm MUST clear
    # Note: TriDexelStock signature is (p0, p1, axis0, axis1, ...); VoxelIpwStock signature is (p0, axis0, p1, axis1, ...)
    for pen_mm in (0.005, 0.020):
        td = opencam_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
        vx = opencam_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
        td.apply_5axis_sweep([-30.0, 20.0, -10.0], [30.0, 20.0, -10.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, False, "cut1", 1)
        vx.apply_5axis_sweep((-30.0, 20.0, -10.0), (0.0, 0.0, 1.0), (30.0, 20.0, -10.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, False, "cut1", 1)
        y_hit = 20.0 - pen_mm
        td.apply_5axis_sweep([-30.0, y_hit, -5.0], [30.0, y_hit, -5.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, True, "g00_hit", 2)
        vx.apply_5axis_sweep((-30.0, y_hit, -5.0), (0.0, 0.0, 1.0), (30.0, y_hit, -5.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, True, "g00_hit", 2)
        assert len(json.loads(td.collisions_json())) >= 1
        assert len(json.loads(vx.collisions_json())) >= 1

    vx_safe = opencam_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
    vx_safe.apply_5axis_sweep((-30.0, 20.0, -10.0), (0.0, 0.0, 1.0), (30.0, 20.0, -10.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, False, "cut1", 1)
    vx_safe.apply_5axis_sweep((-30.0, 20.02, -5.0), (0.0, 0.0, 1.0), (30.0, 20.02, -5.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, True, "g00_ok", 2)
    assert json.loads(vx_safe.collisions_json()) == []

    # 2) 5X TriangleBvh simultaneous translation + 179 deg SLERP rotation under 200x200 sloped triangle
    verts_s = [-100.0, -100.0, -60.0, 100.0, -100.0, 100.0, 100.0, 100.0, 100.0, -100.0, 100.0, -60.0]
    bvh = opencam_sim.TriangleBvh(verts_s, [0, 1, 2, 0, 2, 3])
    half_179 = math.radians(179.0 * 0.5)
    u0 = (-math.sin(half_179), 0.0, math.cos(half_179))
    u1 = (math.sin(half_179), 0.0, math.cos(half_179))
    rep_5x = json.loads(bvh.check_mill_segments_gouge_json([((-15.0, -10.0, -8.0), (15.0, 10.0, -8.0), u0, u1, 3.0, 30.0, False)], 0.005))
    assert rep_5x["gouge_count"] >= 1 and rep_5x["max_gouge_mm"] >= 1.5

    # 3) R=0.10 mm narrow pin boss in _ball_env_z and on 360-deg G02/G03 HSM arc + OCL parity
    bx, by, bh, rb = 3.17, -1.43, 4.0, 0.10
    d_near = math.hypot(bx, by) - rb
    exp_z = bh + math.sqrt(25.0 - d_near * d_near) - 5.0
    assert abs(_ball_env_z(lambda x, y: bh if math.hypot(x - bx, y - by) <= rb else 0.0, 0.0, 0.0, 5.0) - exp_z) < 0.002

    ang_pin = math.radians(73.7)
    px_p, py_p = 30.0 * math.cos(ang_pin), 30.0 * math.sin(ang_pin)
    mesh_h = trimesh.util.concatenate(
        [
            trimesh.creation.box(extents=[80.0, 80.0, 2.0]).apply_translation([0.0, 0.0, -1.0]),
            trimesh.creation.cylinder(radius=0.10, height=4.0, sections=64).apply_translation([px_p, py_p, 2.0]),
        ]
    )
    tool_h = ToolSpec(id="T1", number=1, offset=1, name="D10", category=ToolCategory.ENDMILL, diameter=10.0)
    guarded = _guard_25d_linear_blocks_against_mesh(
        [
            ToolpathBlock(motion=MotionType.RAPID, x=30.0, y=0.0, z=10.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=30.0, y=0.0, z=0.5, feed=300.0),
            ToolpathBlock(motion=MotionType.ARC_CCW, x=30.0, y=0.0, z=0.5, i=-30.0, j=0.0, feed=500.0),
        ],
        mesh_h,
        tool_h,
        z_floor=0.0,
    )
    assert max(float(b.z) for b in guarded if b.z is not None and b.motion != MotionType.RAPID) >= 4.0
    if HAS_OCL:
        pts_q = [(px_p, py_p), (px_p + 2.0, py_p), (0.0, 0.0)]
        z_rs = drop_cutter_batch_mesh(mesh_h, pts_q, tool_type="ball", radius=5.0, z_min=-5.0, prefer_rust=True)
        z_ocl = drop_cutter_batch_mesh(mesh_h, pts_q, tool_type="ball", radius=5.0, z_min=-5.0, prefer_rust=False)
        assert max(abs(a - b) for a, b in zip(z_rs, z_ocl)) < 1e-4

    # 4) R=500 full circle G03 catches 0.020 mm mid-chord obstacle at 0.125 deg
    ang = math.radians(0.125)
    ca, sa = math.cos(ang), math.sin(ang)
    rot = lambda px, py: (px * ca - py * sa, px * sa + py * ca)  # noqa: E731
    p0, p1, p2 = rot(504.980, -0.5), rot(504.980, 0.5), rot(506.0, 0.0)
    res500 = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode="G90 G17 G00 X500 Y0 Z10\nG01 Z-4 F100\nG03 I-500 J0 F200\nM30\n",
            dialect="fanuc",
            tool_diameter_mm=10.0,
            run_tri_dexel=False,
            target_vertices=[p0[0], p0[1], 0.0, p1[0], p1[1], 0.0, p2[0], p2[1], 0.0],
            target_indices=[0, 1, 2],
            deviation_tolerance_mm=0.01,
        )
    )
    assert res500.release_gate == "FAIL" and res500.gouge_count >= 1


def test_m66_swiss_unclamp_robots_fk_tool_len_brother_g77_and_strict_bool(tmp_path: Path) -> None:
    """Swiss premature M11/M16/M111 unclamp, robot FK tool_length & orientation cap, Brother G77 Rust verifier & strict bool."""
    # 1) Swiss CH2 collet unclamped right after clamp before part-off must FAIL pickoff verification
    prog_sw = plan_and_post_swiss(SwissPartSpec(bar_diameter_mm=20.0, part_length_mm=60.0))
    ch_map = {int(re.sub(r"\D+", "", str(k))): v for k, v in prog_sw.channel_programs.items()}
    for unclamp_m in ("M11", "M16", "M111"):
        ch_u = dict(ch_map)
        ch_u[2] = re.sub(r"\b(M(?:10|15|110))\b", rf"\1\n{unclamp_m}", ch_u[2], count=1)
        sim_u = simulate_swiss_multichannel(ch_u, dialect=prog_sw.dialect, bar_diameter_mm=20.0, part_length_mm=60.0)
        assert sim_u.sub_spindle_pickoff_verified is False

    # 2) Robotics FK: mismatched tool_length_mm (140 vs 350) and 155-deg flipped pose with forged damped_singularity_step=True MUST FAIL
    poses = [
        RobotPose(x=1350.0, y=0.0, z=1100.0, rx_deg=0.0, ry_deg=155.0, rz_deg=0.0),
        RobotPose(x=1450.0, y=50.0, z=1100.0, rx_deg=0.0, ry_deg=155.0, rz_deg=0.0),
    ]
    traj = plan_robot_joint_trajectory("kuka_kr210_r2700", poses, tool_length_mm=140.0)
    flipped_poses = [poses[0], poses[1].model_copy(update={"ry_deg": 0.0})]
    forged_traj = traj.model_copy(
        update={
            "waypoints": [traj.waypoints[0], traj.waypoints[1].model_copy(update={"damped_singularity_step": True})],
            "target_poses_digest": compute_robot_poses_digest(flipped_poses),
        }
    )
    for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        with pytest.raises(ValueError, match="tool_length_mm"):
            postprocess_robot_trajectory("kuka_kr210_r2700", traj, poses, dialect=dialect, tool_length_mm=350.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="orientation"):
            postprocess_robot_trajectory("kuka_kr210_r2700", forged_traj, flipped_poses, dialect=dialect, tool_length_mm=140.0)  # type: ignore[arg-type]

    # NEW-P2-01 / NEW-P0-07: Authentic J5=0 wrist singularity constructed via FK on KR210 (|J5| == 0.0 deg < 1 deg)
    from opencam.robotics.catalog import get_robot_spec
    from opencam.robotics.kinematics import forward_kinematics, matrix_to_euler_zyx

    kr210 = get_robot_spec("kuka_kr210_r2700")
    sing_poses = []
    for q_s in ([0.0, -60.0, 80.0, 0.0, 5.0, 0.0], [0.0, -60.0, 80.0, 0.0, 0.0, 0.0], [2.0, -60.0, 80.0, 0.0, 0.0, 0.0]):
        T_s, _ = forward_kinematics(kr210, q_s, tool_length_mm=140.0)
        rx_s, ry_s, rz_s = matrix_to_euler_zyx(T_s[:3, :3])
        sing_poses.append(
            RobotPose(x=float(T_s[0, 3]), y=float(T_s[1, 3]), z=float(T_s[2, 3]), rx_deg=rx_s, ry_deg=ry_s, rz_deg=rz_s)
        )
    sing_traj_no_avoid = plan_robot_joint_trajectory(
        "kuka_kr210_r2700", sing_poses, tool_length_mm=140.0, avoid_singularities=False
    )
    assert sing_traj_no_avoid.min_abs_j5_deg < 1.0
    assert sing_traj_no_avoid.singularity_warnings_final >= 1
    assert sing_traj_no_avoid.singularity_blocked is True
    with pytest.raises(ValueError, match="wrist singularity"):
        postprocess_robot_trajectory(
            "kuka_kr210_r2700", sing_traj_no_avoid, sing_poses, dialect="krl", tool_length_mm=140.0
        )

    # 3) Rust verify_gcode_fast & Python verify_gcode parity on Brother G77 missing/drifting I and modal G84 S-drift
    for nc_bad, dial in [
        ("G17 G21 G90\nS400 M03\nG77 X30. Y15. Z-10. R3.\nG80\nM30\n", "brother"),
        ("G17 G21 G90\nS400 M03\nG77 X30. Y15. Z-10. R3. I1.25\nX40. I0.5\nG80\nM30\n", "brother"),
        ("G17 G21 G90 G94\nS400 M03\nG84 X30. Y15. Z-10. R3. F500.\nX31. S800\nG80\nM30\n", "haas"),
    ]:
        assert verify_gcode(nc_bad, dialect=dial).valid is False
        assert json.loads(opencam_sim.verify_gcode_fast(nc_bad, dial))["valid"] is False

    # 4) Strict bool allow_draft on model_copy: 'true', '1', 0, 1 raise ValueError; 'false', '0', 'no' block safely
    svc = OpenCAMService(workspace_dir=tmp_path)
    bad_port = PortMachiningSpec(
        bend_angle_deg=75.0, throat_radius_mm=9.0, tool_diameter_mm=8.0, shank_diameter_mm=16.0, overhang_mm=85.0
    )
    for non_bool in ("true", "1", "yes", 0, 1):
        with pytest.raises(ValueError):
            generate_port_machining_5axis(bad_port.model_copy(update={"allow_draft": non_bool}))
        with pytest.raises(ValueError):
            svc.generate_port_5axis(bad_port.model_copy(update={"allow_draft": non_bool}))
    for falsy in ("false", "0", "no", "off"):
        res_f = generate_port_machining_5axis(bad_port.model_copy(update={"allow_draft": falsy}))
        assert res_f.release_gate == "FAIL" and res_f.gcode == "" and res_f.gcode_blocked is True

    # 5) Concave L-shape Wire EDM G40 lead-out stays strictly outside preserved L-polygon
    l_poly = [(0.0, 0.0), (40.0, 0.0), (40.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
    res_edm = generate_wire_edm_4axis(
        WireEdm4AxisSpec(
            lower_contour=l_poly,
            z_lower_mm=0.0,
            z_upper_mm=20.0,
            taper_deg=1.5,
            glue_tabs_count=4,
            tab_width_mm=5.0,
            start_hole_xy=(-5.0, -5.0),
            dialect="fanuc",
        )
    )
    assert res_edm.verification_valid is True
    for ln in res_edm.gcode.splitlines():
        if "G40" in ln and "X" in ln and "Y" in ln:
            mx = re.search(r"X([+-]?\d+(?:\.\d+)?)", ln)
            my = re.search(r"Y([+-]?\d+(?:\.\d+)?)", ln)
            assert mx and my
            gx, gy = float(mx.group(1)), float(my.group(1))
            in_l = ((0.001 < gx < 39.999) and (0.001 < gy < 17.999)) or ((0.001 < gx < 17.999) and (0.001 < gy < 39.999))
            assert not in_l, f"Concave L-part Wire EDM G40 intruded inside preserved contour: {ln}"
