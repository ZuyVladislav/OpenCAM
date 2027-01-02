"""Milestone 69 (OC-M69 / v0.9.9) — Strict-GO Closure of OC-ASTRA-04.

Fundamental regression & metamorphic tests covering ALL 10 NEW-P0 + 5 NEW-P1 + 2 NEW-P2
findings plus digest completeness across Rust (TriangleBvh, TriDexelStock, VoxelIpwStock,
BatchDropCutter, HSM, verify_gcode_fast) and Python (Service, REST, MCP, CLI, Simulator,
CIMCO Light, Verifier, Swiss-Turn, Robotics, Wire EDM).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from pydantic import ValidationError

from opencam import cli
from opencam.api.server import create_app
from opencam.cam.rust_accel import (
    compute_hsm_engagement_profile,
    drop_cutter_batch_mesh,
)
from opencam.cam.swiss_turn import (
    SwissPartSpec,
    plan_and_post_swiss,
    simulate_swiss_multichannel,
)
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis
from opencam.geometry import analyze_part, load_part
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.cldata import (
    CycleDrillData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.fixture_assembly import (
    FixtureAssemblySpec,
    FixtureComponentSpec,
    expand_arc_segment_points,
)
from opencam.models.machines import get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import ToolCategory, ToolSpec
from opencam.postprocessors.base import PostProcessorConfig
from opencam.postprocessors.declarative import DeclarativePostDefinition
from opencam.postprocessors.verifier import verify_gcode
from opencam.robotics.catalog import get_robot_spec
from opencam.robotics.kinematics import (
    RobotPose,
    compute_robot_poses_digest,
    forward_kinematics,
    matrix_to_euler_zyx,
    plan_robot_joint_trajectory,
)
from opencam.robotics.postprocessors import (
    postprocess_robot_trajectory,
    verify_robot_program,
)
from opencam.service import OpenCAMService
from opencam.simulation.cimco_light import (
    CimcoInspectSpec,
    CimcoLiveEditSpec,
    inspect_external_nc,
    live_edit_nc,
)
from opencam.simulation.engine import simulate_setup
from opencam.simulation.gcode_simulator import (
    GCodeSimSpec,
    _interpolate_arc_points,
    simulate_gcode_kinematic,
)

try:
    import opencam_sim
except Exception:  # pragma: no cover
    opencam_sim = None


def _solid_box_mesh(
    x_half: float = 20.0, y_half: float = 20.0, z_min: float = 0.0, z_max: float = 20.0
) -> trimesh.Trimesh:
    ext = [2.0 * x_half, 2.0 * y_half, z_max - z_min]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation([0.0, 0.0, 0.5 * (z_min + z_max)])
    return m


def _mesh_flat(m: trimesh.Trimesh) -> tuple[list[float], list[int]]:
    return (
        np.asarray(m.vertices, dtype=np.float32).ravel().tolist(),
        np.asarray(m.faces, dtype=np.uint32).ravel().tolist(),
    )


def _setup_multitool_project(
    tmp_path: Path, *, y_t2: float = 24.0
) -> tuple[OpenCAMService, str, str, trimesh.Trimesh]:
    """Create a 2-tool (T01 D10 + T02 D6) project on a 40x40x20 solid block.

    T01 cuts safely at Y=28 (clearance 28-5-20 = +3 mm).
    T02 cuts safely at Y=24 (clearance 24-3-20 = +1 mm), which becomes a 1.0 mm gouge if T01 remains in spindle!
    """
    svc = OpenCAMService(workspace_dir=tmp_path)
    mesh = _solid_box_mesh(20.0, 20.0, 0.0, 20.0)
    stl_path = tmp_path / "block_40x40x20.stl"
    mesh.export(stl_path)
    imp = svc.import_part(str(stl_path))
    part_id = imp.part_id

    t1 = ToolSpec(
        id="t_d10",
        number=1,
        offset=1,
        name="EM D10",
        category=ToolCategory.ENDMILL,
        diameter=10.0,
        flute_length=25.0,
        holder_diameter=25.0,
    )
    t2 = ToolSpec(
        id="t_d6",
        number=2,
        offset=2,
        name="EM D6",
        category=ToolCategory.ENDMILL,
        diameter=6.0,
        flute_length=25.0,
        holder_diameter=25.0,
    )
    op1 = OperationSpec(id="op_t1", name="Pass T1", kind=OperationKind.MILL_2D_CONTOUR, tool_id=t1.id)
    op2 = OperationSpec(id="op_t2", name="Pass T2", kind=OperationKind.MILL_2D_CONTOUR, tool_id=t2.id)
    setup = SetupSpec(
        id="setup_1",
        name="Setup 1",
        wcs=WorkpieceCoordinateSystem(code="G54"),
        stock=StockSpec(shape="box", width=44.0, depth=44.0, height=22.0),
        operations=[op1, op2],
    )
    pid = "proj_mt"
    proj = ProjectSpec(
        name="MultiToolAudit",
        part_file=str(stl_path),
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[t1, t2],
        setups=[setup],
    )
    from opencam.service import _ProjectSession

    sess = _ProjectSession(project_id=pid, project=proj, part_id=part_id)
    svc._projects[pid] = sess

    tp1 = OperationToolpath(
        operation_id=op1.id,
        operation_name=op1.name,
        operation_kind=op1.kind.value,
        tool_id=t1.id,
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, rpm=3000.0),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, rpm=3000.0),
            ToolpathBlock(motion=MotionType.RAPID, x=-15.0, y=28.0, z=40.0),
            ToolpathBlock(motion=MotionType.RAPID, x=-15.0, y=28.0, z=26.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=-15.0, y=28.0, z=10.0, feed=350.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=15.0, y=28.0, z=10.0, feed=350.0),
            ToolpathBlock(motion=MotionType.RAPID, x=15.0, y=28.0, z=40.0),
        ],
    )
    tp2 = OperationToolpath(
        operation_id=op2.id,
        operation_name=op2.name,
        operation_kind=op2.kind.value,
        tool_id=t2.id,
        tool_number=2,
        tool_offset=2,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=2, tool_offset=2, rpm=4000.0),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, rpm=4000.0),
            ToolpathBlock(motion=MotionType.RAPID, x=-12.0, y=y_t2, z=40.0),
            ToolpathBlock(motion=MotionType.RAPID, x=-12.0, y=y_t2, z=26.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=-12.0, y=y_t2, z=10.0, feed=350.0),
            ToolpathBlock(motion=MotionType.LINEAR, x=12.0, y=y_t2, z=10.0, feed=350.0),
            ToolpathBlock(motion=MotionType.RAPID, x=12.0, y=y_t2, z=40.0),
        ],
    )
    sess.toolpaths[setup.id] = SetupToolpath(setup_id=setup.id, setup_name=setup.name, wcs_code="G54", operations=[tp1, tp2])
    return svc, pid, setup.id, mesh


# ---------------------------------------------------------------------------
# NEW-P0-01 + NEW-P2-02: Machine state M06/M03/M05/H/D + extra='forbid'
# ---------------------------------------------------------------------------
def test_m69_new_p0_01_and_p2_02_machine_state_m06_m03_m05_h_d_and_strict_post_config(
    tmp_path: Path,
) -> None:
    # 1. code_replacements must reject critical machine-state mutations (M06, M03, M05, H, D, T)
    for bad_rep in [
        {"M06": "M01"},
        {"M06": ""},
        {"M03": "M05"},
        {"H02": "H01"},
        {"D02": "D01"},
        {"T02": "T01"},
    ]:
        with pytest.raises(ValidationError):
            DeclarativePostDefinition(
                key="bad_state_post",
                name="Bad State Post",
                base_dialect="fanuc",
                code_replacements=bad_rep,
            )

    # Legitimate coolant remapping remains accepted
    good_decl = DeclarativePostDefinition(
        key="good_tsc_post",
        name="Good TSC Post",
        base_dialect="fanuc",
        code_replacements={"M08": "M88", "M09": "M89"},
    )
    assert good_decl.code_replacements == {"M08": "M88", "M09": "M89"}

    # 2. coolant_on_code="M05" (spindle stop!) must be rejected
    for bad_cool in ("M05", "M03", "M04", "M06", "M30", "M00", "M01"):
        with pytest.raises(ValidationError):
            PostProcessorConfig(coolant_on_code=bad_cool)
        with pytest.raises(ValidationError):
            PostProcessorConfig(coolant_off_code=bad_cool)

    # 3. NEW-P2-02: Unknown PostProcessorConfig / DeclarativePostDefinition fields MUST raise ValidationError / HTTP 422
    with pytest.raises(ValidationError):
        PostProcessorConfig.model_validate({"program_start": "G00 Z2.", "program_end": "M30"})
    with pytest.raises(ValidationError):
        DeclarativePostDefinition.model_validate(
            {"key": "extra_test", "name": "Extra Test", "base_dialect": "fanuc", "program_start": "O1234"}
        )

    svc, pid, sid, mesh = _setup_multitool_project(tmp_path)
    app = create_app(service=svc)
    client = TestClient(app)

    # Clean multi-tool postprocess -> PASS
    pp_ok = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_ok.release_gate == "PASS", pp_ok.release_gate_reasons

    # REST preview with unknown keys program_start / program_end -> HTTP 422 (NOT silent HTTP 200!)
    r_extra = client.post(
        f"/api/projects/{pid}/gcode/preview",
        json={"setup_id": sid, "base_dialect": "fanuc", "post_config": {"program_start": "O9999"}},
    )
    assert r_extra.status_code == 422

    # REST preview with M06->M01, M03->M05, H02->H01, coolant_on_code=M05 -> HTTP 422
    for payload in [
        {"setup_id": sid, "base_dialect": "fanuc", "code_replacements": {"M06": "M01"}},
        {"setup_id": sid, "base_dialect": "fanuc", "code_replacements": {"M03": "M05"}},
        {"setup_id": sid, "base_dialect": "fanuc", "code_replacements": {"H02": "H01"}},
        {"setup_id": sid, "base_dialect": "fanuc", "post_config": {"coolant_on_code": "M05"}},
    ]:
        resp = client.post(f"/api/projects/{pid}/gcode/preview", json=payload)
        assert resp.status_code == 422, f"Expected 422 for {payload}, got {resp.status_code}: {resp.text}"

    # 4. Direct physical simulator & final NC audit: T02 M01 without M06 leaves T01 (D10) in spindle ->
    #    catches BOTH MISSING_TOOL_CHANGE_M06 AND 1.0 mm physical TriangleBvh gouge!
    clean_nc = pp_ok.setups[0].gcode
    nc_m01 = re.sub(r"\bT0?2\s+M0?6\b", "T02 M01", clean_nc)
    assert nc_m01 != clean_nc
    sim_m01 = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_m01, dialect="fanuc", run_tri_dexel=False))
    assert sim_m01.release_gate == "FAIL"
    assert any("MISSING_TOOL_CHANGE_M06" in iss for iss in sim_m01.issues)
    # Every cutting frame in the T02 section MUST still carry physical tool_number == 1 (T01 D10)!
    t2_section_frames = [fr for fr in sim_m01.frames if abs(fr.y - 24.0) < 0.1 and fr.motion != "rapid"]
    assert t2_section_frames and all(fr.tool_number == 1 for fr in t2_section_frames)

    sess = svc._projects[pid]
    setup = sess.project.setups[0]
    stp = sess.toolpaths[sid]
    machine = get_machine_profile("haas_vf2_mill")
    fails_m01, _, _ = svc._audit_final_emitted_gcode_geometry(sess, setup, stp, machine, nc_m01, "fanuc", None)
    assert any("MISSING_TOOL_CHANGE_M06" in r for r in fails_m01)
    assert any("FINAL_GCODE_GOUGE" in r for r in fails_m01)

    # 5. Spindle stopped (M05 before cut) and H02->H01 mismatch caught independently in simulator & verifier
    nc_m05 = clean_nc.replace("M03", "M05", 1)
    assert nc_m05 != clean_nc
    sim_m05 = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_m05, dialect="fanuc", run_tri_dexel=False))
    assert sim_m05.release_gate == "FAIL"
    assert any("SPINDLE_STOPPED_DURING_CUT" in iss for iss in sim_m05.issues)
    assert verify_gcode(nc_m05, dialect="fanuc").valid is False

    nc_h01 = re.sub(r"\bG43\s+H0?2\b", "G43 H01", clean_nc)
    assert nc_h01 != clean_nc
    sim_h01 = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_h01, dialect="fanuc", run_tri_dexel=False))
    assert sim_h01.release_gate == "FAIL"
    assert any("TOOL_OFFSET_MISMATCH" in iss for iss in sim_h01.issues)
    assert verify_gcode(nc_h01, dialect="fanuc").valid is False


# ---------------------------------------------------------------------------
# NEW-P0-02 + Digest Completeness: Zero except:pass & NOT_VERIFIED without Rust
# ---------------------------------------------------------------------------
def test_m69_new_p0_02_rust_outage_after_cached_sim_and_digest_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc, pid, sid, mesh = _setup_multitool_project(tmp_path)
    verts, idxs = _mesh_flat(mesh)
    sess = svc._projects[pid]
    setup = sess.project.setups[0]
    stp = sess.toolpaths[sid]

    # 1. Digest completeness: mutating OperationToolpath.tool_offset MUST change digest
    d_orig = svc._compute_setup_verification_digest(sess, setup, stp)
    orig_off = stp.operations[1].tool_offset
    stp.operations[1].tool_offset = 9
    d_mut = svc._compute_setup_verification_digest(sess, setup, stp)
    stp.operations[1].tool_offset = orig_off
    assert d_orig != d_mut

    # Fixture check digest MUST include actual check parameters (tool/holder radius, safety_margin)
    setup.fixture_assembly = FixtureAssemblySpec(
        components=[
            FixtureComponentSpec(
                id="clamp_1",
                name="Clamp",
                kind="strap_clamp",
                pos_mm=(0.0, 50.0, 10.0),
                dimensions_mm=(20.0, 20.0, 20.0),
            )
        ]
    )
    rep_std = svc.check_fixture_assembly_collisions_in_setup(pid, sid)
    rep_big = svc.check_fixture_assembly_collisions_in_setup(
        pid, sid, tool_radius_mm=12.0, holder_radius_mm=35.0, safety_margin_mm=1.0
    )
    assert rep_std["verification_digest"] != rep_big["verification_digest"]
    setup.fixture_assembly = None
    setup.fixture_boxes = []
    svc._invalidate_setup_verification_cache(sess, sid)

    # 2. Run & cache a passing simulation first
    pp_ok = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_ok.release_gate == "PASS"
    assert sid in sess.simulations

    # 3. Simulate runtime Rust failure AFTER cached simulation -> MUST force NOT_VERIFIED (HTTP 422, gcode="")!
    import opencam.simulation.engine as sim_eng

    monkeypatch.setattr(sim_eng, "HAS_RUST_SIM", False)
    monkeypatch.setattr(sim_eng, "_rust_sim", None)

    pp_no_rust = svc.postprocess(pid, setup_id=sid, postprocessor="fanuc")
    assert pp_no_rust.release_gate == "NOT_VERIFIED", pp_no_rust.release_gate_reasons
    assert pp_no_rust.setups[0].gcode == ""

    app = create_app(service=svc)
    client = TestClient(app)
    r_dl = client.get(f"/api/projects/{pid}/gcode/{sid}/download")
    assert r_dl.status_code == 422

    # 4. External G-code simulation with ONLY target_mesh (no stock_box, run_tri_dexel=False) without Rust -> NOT_VERIFIED
    ext_res = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode="G90 G00 X0 Y0 Z30\nG01 Z10 F200\nM30\n",
            dialect="fanuc",
            tool_diameter_mm=10.0,
            stock_box=None,
            run_tri_dexel=False,
            target_vertices=verts,
            target_indices=idxs,
        )
    )
    assert ext_res.release_gate == "NOT_VERIFIED"
    assert ext_res.valid is False


# ---------------------------------------------------------------------------
# NEW-P0-03: Turning radial pass to R<=0.05/R=0 & lathe_parting inside part
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("include_mesh", [False, True])
def test_m69_new_p0_03_turning_to_axis_and_parting_inside_part_body(include_mesh: bool) -> None:
    # Solid cylinder D40 (R20), Z in [-60, 0]
    cyl = trimesh.creation.cylinder(radius=20.0, height=60.0, sections=64)
    cyl.apply_translation([0.0, 0.0, -30.0])
    part_mesh = _mesh_flat(cyl)
    machine = get_machine_profile("haas_st20")
    tool = ToolSpec(id="t_od", number=1, offset=1, name="CNMG", category=ToolCategory.TURNING_FINISH, diameter=12.0)

    def _run_turn(op_kind: OperationKind, z_cut: float, r_target: float) -> tuple[bool, float]:
        op = OperationSpec(id="op_t", name="Turn", kind=op_kind, tool_id=tool.id)
        setup = SetupSpec(
            id="s1",
            name="S1",
            wcs=WorkpieceCoordinateSystem(code="G54"),
            stock=StockSpec(shape="cylinder", diameter=44.0, length=64.0),
            operations=[op],
        )
        proj = ProjectSpec(
            id="p_turn",
            name="TurnCheck",
            part_file="cyl.stl",
            machine_key="haas_st20",
            postprocessor="haas",
            tools=[tool],
            setups=[setup],
        )
        tp = OperationToolpath(
            operation_id=op.id,
            operation_name=op.name,
            operation_kind=op_kind.value,
            tool_id=tool.id,
            tool_number=1,
            tool_offset=1,
            blocks=[
                ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=z_cut),
                ToolpathBlock(motion=MotionType.LINEAR, x=r_target, z=z_cut, feed=0.2),
                ToolpathBlock(motion=MotionType.LINEAR, x=25.0, z=z_cut, feed=0.2),
                ToolpathBlock(motion=MotionType.RAPID, x=25.0, z=5.0),
            ],
        )
        stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, wcs_code="G54", operations=[tp])
        res = simulate_setup(setup, stp, proj, machine, include_mesh=include_mesh, part_mesh=part_mesh)
        max_g = res.deviation_map.max_gouge_mm if res.deviation_map else 0.0
        return res.gouge_free, max_g

    # Crashes through solid D40 at Z=-30 down to R=0.051, R=0.050, R=0.000 -> ALL MUST FAIL!
    for r_tgt, exp_g in [(0.051, 19.949), (0.050, 19.950), (0.0, 20.0)]:
        gf, mg = _run_turn(OperationKind.LATHE_OD_FINISH, -30.0, r_tgt)
        assert gf is False, f"Expected FAIL at R={r_tgt} (include_mesh={include_mesh})"
        assert abs(mg - exp_g) < 0.25, f"Expected ~{exp_g} mm gouge at R={r_tgt}, got {mg}"

    # Parting mid-body at Z=-30 to R=12 -> MUST FAIL (8 mm gouge)
    gf_part_bad, mg_part_bad = _run_turn(OperationKind.LATHE_PARTING, -30.0, 12.0)
    assert gf_part_bad is False
    assert mg_part_bad >= 7.5

    # Legitimate facing at Z=0.0 and cutoff at Z=-60.0 / Z=-62.0 -> MUST PASS
    for op_k, z_ok in [(OperationKind.LATHE_FACE, 0.0), (OperationKind.LATHE_PARTING, -60.0), (OperationKind.LATHE_PARTING, -62.0)]:
        gf_ok, mg_ok = _run_turn(op_k, z_ok, 0.0)
        assert gf_ok is True, f"False gouge ({mg_ok} mm) on valid {op_k.value} at Z={z_ok}"


# ---------------------------------------------------------------------------
# NEW-P0-04: Zero 0.020 mm floor blind spot in BOTH TriDexelStock & VoxelIpwStock
# ---------------------------------------------------------------------------
@pytest.mark.skipif(opencam_sim is None, reason="native opencam_sim required")
def test_m69_new_p0_04_ipw_floor_rapid_0005mm_0020mm_both_kernels() -> None:
    for pen_mm in (0.005, 0.020, 0.021, 0.025):
        z_back = -10.0 - pen_mm

        # 1. TriDexelStock (18x18x12)
        td = opencam_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
        td.apply_5axis_sweep([-30.0, 0.0, -10.0], [30.0, 0.0, -10.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, False, "cut", 1)
        td.apply_5axis_sweep([30.0, 0.0, z_back], [-30.0, 0.0, z_back], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, True, "rapid", 2)
        cols_td = json.loads(td.collisions_json())
        assert any(c["code"] == "RAPID_IN_STOCK" for c in cols_td), f"TriDexel missed {pen_mm} mm floor rapid!"

        # 2. VoxelIpwStock (18x18x12)
        vx = opencam_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
        vx.apply_5axis_sweep((-30.0, 0.0, -10.0), (0.0, 0.0, 1.0), (30.0, 0.0, -10.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, False, "cut", 1)
        vx.apply_5axis_sweep((30.0, 0.0, z_back), (0.0, 0.0, 1.0), (-30.0, 0.0, z_back), (0.0, 0.0, 1.0), 5.0, 25.0, False, True, "rapid", 2)
        cols_vx = json.loads(vx.collisions_json())
        assert any(c["code"] == "RAPID_IN_STOCK" for c in cols_vx), f"VoxelIPW missed {pen_mm} mm floor rapid!"

        # 3. Full G-code kinematic simulator
        nc = f"G90 G00 X-30 Y0 Z5\nG01 Z-10 F150\nG01 X30 F250\nG00 Z{z_back:.4f}\nG00 X-30\nM30\n"
        sim = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=nc,
                dialect="fanuc",
                tool_diameter_mm=10.0,
                tool_flute_length_mm=25.0,
                stock_box=(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0),
                run_tri_dexel=True,
                tri_dexel_resolution=(18, 18, 12),
            )
        )
        assert sim.release_gate == "FAIL" and len(sim.collisions) >= 1, f"GCodeSim missed {pen_mm} mm floor rapid!"

    # Positive clearance (+0.005 mm above floor) & exact floor contact (Z=-10.000) -> 0 false collisions!
    for z_safe in (-9.995, -10.000):
        td_ok = opencam_sim.TriDexelStock(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
        td_ok.apply_5axis_sweep([-30.0, 0.0, -10.0], [30.0, 0.0, -10.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, False, "cut", 1)
        td_ok.apply_5axis_sweep([30.0, 0.0, z_safe], [-30.0, 0.0, z_safe], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 5.0, 25.0, False, True, "rapid", 2)
        assert json.loads(td_ok.collisions_json()) == []
        vx_ok = opencam_sim.VoxelIpwStock.new_box(-20.0, 20.0, -20.0, 20.0, -20.0, 0.0, 18, 18, 12)
        vx_ok.apply_5axis_sweep((-30.0, 0.0, -10.0), (0.0, 0.0, 1.0), (30.0, 0.0, -10.0), (0.0, 0.0, 1.0), 5.0, 25.0, False, False, "cut", 1)
        vx_ok.apply_5axis_sweep((30.0, 0.0, z_safe), (0.0, 0.0, 1.0), (-30.0, 0.0, z_safe), (0.0, 0.0, 1.0), 5.0, 25.0, False, True, "rapid", 2)
        assert json.loads(vx_ok.collisions_json()) == []


# ---------------------------------------------------------------------------
# NEW-P0-05: Exact analytical drill cone + unified CLI release gate
# ---------------------------------------------------------------------------
@pytest.mark.skipif(opencam_sim is None, reason="native opencam_sim required")
def test_m69_new_p0_05_analytical_drill_cone_and_cli_unified_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh = _solid_box_mesh(20.0, 20.0, 0.0, 20.0)
    verts, idxs = _mesh_flat(mesh)
    bvh = opencam_sim.TriangleBvh(verts, idxs)

    # 1. Exact analytical cone check: D10 (R5), 118 deg at X=22.9, Y=0, Z=18 -> h=2, r(2)=3.32856, pen=0.42856 mm
    rep_hit = json.loads(
        bvh.check_drill_segments_gouge_json(
            [((22.9, 0.0, 23.0), (22.9, 0.0, 18.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 5.0, 25.0, 118.0)],
            0.05,
        )
    )
    assert rep_hit["gouge_count"] > 0
    assert abs(rep_hit["max_gouge_mm"] - 0.4286) < 0.002

    # Metamorphic: 90 deg drill (r(2)=2.0) at X=21.5 -> 0.5000 mm gouge; at X=22.2 -> 0 gouge
    rep_90_hit = json.loads(
        bvh.check_drill_segments_gouge_json(
            [((21.5, 0.0, 23.0), (21.5, 0.0, 18.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 5.0, 25.0, 90.0)],
            0.05,
        )
    )
    assert rep_90_hit["gouge_count"] > 0 and abs(rep_90_hit["max_gouge_mm"] - 0.5) < 0.002
    rep_90_ok = json.loads(
        bvh.check_drill_segments_gouge_json(
            [((22.2, 0.0, 23.0), (22.2, 0.0, 18.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 5.0, 25.0, 90.0)],
            0.05,
        )
    )
    assert rep_90_ok["gouge_count"] == 0

    # Clear of 118 deg cone at X=23.5 (clearance 3.5 - 3.3286 = +0.171 mm) -> 0 gouge
    rep_clear = json.loads(
        bvh.check_drill_segments_gouge_json(
            [((23.5, 0.0, 23.0), (23.5, 0.0, 18.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), 5.0, 25.0, 118.0)],
            0.05,
        )
    )
    assert rep_clear["gouge_count"] == 0

    # 2. End-to-end CLI process on G83 X22.9 Y0 Z18 R23 MUST return exit code 2 and write ZERO .nc files
    stl_path = tmp_path / "edge_block.stl"
    mesh.export(stl_path)
    loaded = load_part(stl_path)
    afr = analyze_part(loaded)

    drill = ToolSpec(
        id="t_dr10",
        number=1,
        offset=1,
        name="Drill D10 118",
        category=ToolCategory.DRILL,
        diameter=10.0,
        flute_length=35.0,
        tip_angle_deg=118.0,
    )
    op = OperationSpec(id="op_dr", name="Edge Drill", kind=OperationKind.LATHE_DRILL, tool_id=drill.id)
    setup = SetupSpec(
        id="setup_1",
        name="Setup 1",
        wcs=WorkpieceCoordinateSystem(code="G54"),
        stock=StockSpec(shape="box", width=44.0, depth=44.0, height=22.0),
        operations=[op],
    )
    proj = ProjectSpec(
        id="p_cli_cone",
        name="CliCone",
        part_file=str(stl_path),
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[drill],
        setups=[setup],
    )
    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=drill.id,
        tool_number=1,
        tool_offset=1,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, tool_offset=1, rpm=1200.0),
            ToolpathBlock(motion=MotionType.RAPID, x=22.9, y=0.0, z=30.0),
            ToolpathBlock(
                motion=MotionType.DRILL_CYCLE,
                x=22.9,
                y=0.0,
                z=18.0,
                feed=100.0,
                drill_cycle=CycleDrillData(z_bottom=18.0, r_plane=23.0, peck_q=5.0, feed=100.0, retract_mode="chip_breaking"),
            ),
            ToolpathBlock(motion=MotionType.RAPID, x=22.9, y=0.0, z=30.0),
        ],
    )
    stp = SetupToolpath(setup_id=setup.id, setup_name=setup.name, wcs_code="G54", operations=[tp])

    out_dir = tmp_path / "cli_out"
    monkeypatch.setattr(cli, "load_part", lambda _p: loaded)
    monkeypatch.setattr(cli, "analyze_part", lambda _l: afr)
    monkeypatch.setattr(cli, "build_auto_project", lambda *_a, **_kw: proj)
    monkeypatch.setattr(cli, "calculate_project", lambda *_a, **_kw: {setup.id: stp})

    args = argparse.Namespace(
        file=str(stl_path),
        out=str(out_dir),
        machine="haas_vf2_mill",
        post="fanuc",
        hex_bar=False,
        engrave=None,
        g71=False,
        g76=False,
        allow_draft=False,
    )
    rc = cli._cmd_process(args)
    assert rc == 2
    assert list(out_dir.glob("*.nc")) == []


# ---------------------------------------------------------------------------
# NEW-P0-06: Swiss-turn sub-spindle CH2 actual physical grip overlap
# ---------------------------------------------------------------------------
def test_m69_new_p0_06_swiss_pickoff_requires_real_collet_grip_overlap() -> None:
    spec = SwissPartSpec(bar_diameter_mm=20.0, part_length_mm=60.0)
    prog = plan_and_post_swiss(spec)
    assert prog.multichannel_sim.sub_spindle_pickoff_verified is True

    ch_base = dict(prog.channel_programs)
    ch2_orig = ch_base["$2"]

    # Removing approach move G01 B48.00 Z48.00 -> M15 clamps at B65 (5 mm air gap!) -> MUST FAIL
    ch2_no_approach = re.sub(r"^G01\s+[BW]48\.00\s+Z48\.00[^\n]*\n?", "", ch2_orig, flags=re.MULTILINE)
    assert ch2_no_approach != ch2_orig
    sim_air = simulate_swiss_multichannel(
        {**ch_base, "$2": ch2_no_approach},
        dialect=prog.dialect,
        bar_diameter_mm=20.0,
        part_length_mm=60.0,
    )
    assert sim_air.sub_spindle_pickoff_verified is False

    # Boundary sweep for L=60: >= 2 mm grip (B48, B57) PASS; < 2 mm grip / air (B59, B60, B65, B85) FAIL
    for z_val, expected in [(48.0, True), (57.0, True), (59.0, False), (60.0, False), (65.0, False), (85.0, False)]:
        ch2_mut = re.sub(r"([BW])48\.00\s+Z48\.00", rf"\g<1>{z_val:.2f} Z{z_val:.2f}", ch2_orig)
        sim_m = simulate_swiss_multichannel(
            {**ch_base, "$2": ch2_mut},
            dialect=prog.dialect,
            bar_diameter_mm=20.0,
            part_length_mm=60.0,
        )
        assert sim_m.sub_spindle_pickoff_verified is expected, (
            f"Expected pickoff={expected} for CH2 clamp Z={z_val} (L=60), got {sim_m.sub_spindle_pickoff_verified}"
        )


# ---------------------------------------------------------------------------
# NEW-P0-07 + NEW-P2-01: Robot joint limits (no mod 360) & true J5=0 blocking
# ---------------------------------------------------------------------------
def test_m69_new_p0_07_and_p2_01_robot_joint_limits_and_wrist_singularity() -> None:
    # 1. KUKA KR210 R2700: J1 + 360 deg (~360.77 deg vs 185 deg limit) blocked in ALL 5 dialects
    poses_kr = [
        RobotPose(x=1350.0, y=0.0, z=1100.0, rx_deg=0.0, ry_deg=155.0, rz_deg=0.0),
        RobotPose(x=1450.0, y=50.0, z=1100.0, rx_deg=0.0, ry_deg=155.0, rz_deg=0.0),
    ]
    traj_kr = plan_robot_joint_trajectory("kuka_kr210_r2700", poses_kr, tool_length_mm=140.0)
    bad_wps_kr = [
        wp.model_copy(update={"joints_deg": [wp.joints_deg[0] + 360.0, *wp.joints_deg[1:]]})
        for wp in traj_kr.waypoints
    ]
    bad_traj_kr = traj_kr.model_copy(
        update={"waypoints": bad_wps_kr, "target_poses_digest": compute_robot_poses_digest(poses_kr)}
    )
    for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        with pytest.raises(ValueError, match="joint limit violation"):
            postprocess_robot_trajectory(
                "kuka_kr210_r2700", bad_traj_kr, poses_kr, dialect=dialect, tool_length_mm=140.0  # type: ignore[arg-type]
            )

    # 2. UR10e: J1 + 720 deg (~883.127 deg vs 360 deg limit) blocked in ALL 5 dialects + verify_robot_program
    poses_ur = [
        RobotPose(x=600.0, y=0.0, z=500.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
        RobotPose(x=700.0, y=50.0, z=500.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0),
    ]
    traj_ur = plan_robot_joint_trajectory("ur10e", poses_ur, tool_length_mm=140.0)
    bad_wps_ur = [
        wp.model_copy(update={"joints_deg": [wp.joints_deg[0] + 720.0, *wp.joints_deg[1:]]})
        for wp in traj_ur.waypoints
    ]
    bad_traj_ur = traj_ur.model_copy(
        update={"waypoints": bad_wps_ur, "target_poses_digest": compute_robot_poses_digest(poses_ur)}
    )
    for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        with pytest.raises(ValueError, match="joint limit violation"):
            postprocess_robot_trajectory(
                "ur10e", bad_traj_ur, poses_ur, dialect=dialect, tool_length_mm=140.0  # type: ignore[arg-type]
            )

    # Independent verifier catches raw URScript movej([15.41348, ...]) > 360 deg!
    ur_spec = get_robot_spec("ur10e")
    raw_bad_ur = "def bad():\n  movej([15.41348, -1.5, 1.4, -1.0, 0.5, 0.5], a=1.2, v=0.8)\nend\nbad()\n"
    ver_ur = verify_robot_program(raw_bad_ur, "urscript", robot=ur_spec)
    assert ver_ur.valid is False
    assert any("exceeds catalog limit" in e for e in ver_ur.errors)

    # 3. True wrist singularity (|J5| == 0.0 deg < 1 deg) MUST block release in ALL 5 dialects!
    # 3a) KUKA KR210 spherical wrist passing through J5=0
    kr_spec = get_robot_spec("kuka_kr210_r2700")
    kr_sing_poses = []
    for q_s in ([0.0, -60.0, 80.0, 0.0, 5.0, 0.0], [0.0, -60.0, 80.0, 0.0, 0.0, 0.0], [2.0, -60.0, 80.0, 0.0, 0.0, 0.0]):
        T_s, _ = forward_kinematics(kr_spec, q_s, tool_length_mm=140.0)
        rx_s, ry_s, rz_s = matrix_to_euler_zyx(T_s[:3, :3])
        kr_sing_poses.append(
            RobotPose(x=float(T_s[0, 3]), y=float(T_s[1, 3]), z=float(T_s[2, 3]), rx_deg=rx_s, ry_deg=ry_s, rz_deg=rz_s)
        )
    for avoid_flag in (False, True):
        traj_ks = plan_robot_joint_trajectory(
            "kuka_kr210_r2700", kr_sing_poses, tool_length_mm=140.0, avoid_singularities=avoid_flag
        )
        assert traj_ks.min_abs_j5_deg < 1.0
        assert traj_ks.singularity_blocked is True
        for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
            with pytest.raises(ValueError, match="wrist singularity"):
                postprocess_robot_trajectory(
                    "kuka_kr210_r2700", traj_ks, kr_sing_poses, dialect=dialect, tool_length_mm=140.0  # type: ignore[arg-type]
                )

    # 3b) UR10e exact J5=0 configuration [-30,-90,80,-60,0,30] -> J1=-31 deg forced on singular branch
    ur_sing_poses = []
    ur_sing_qs = [[-30.0, -90.0, 80.0, -60.0, 0.0, 30.0], [-31.0, -90.0, 80.0, -60.0, 0.0, 30.0]]
    for q_u in ur_sing_qs:
        T_u, _ = forward_kinematics(ur_spec, q_u, tool_length_mm=140.0)
        rx_u, ry_u, rz_u = matrix_to_euler_zyx(T_u[:3, :3])
        ur_sing_poses.append(
            RobotPose(x=float(T_u[0, 3]), y=float(T_u[1, 3]), z=float(T_u[2, 3]), rx_deg=rx_u, ry_deg=ry_u, rz_deg=rz_u)
        )
    traj_u_base = plan_robot_joint_trajectory("ur10e", ur_sing_poses, tool_length_mm=140.0, avoid_singularities=False)
    traj_u_sing = traj_u_base.model_copy(
        update={
            "waypoints": [
                wp.model_copy(update={"joints_deg": q_u, "singularities": ["WRIST_J5_SINGULARITY"]})
                for wp, q_u in zip(traj_u_base.waypoints, ur_sing_qs)
            ],
            "target_poses_digest": compute_robot_poses_digest(ur_sing_poses),
        }
    )
    for dialect in ("krl", "rapid", "fanuc_ls", "inform", "urscript"):
        with pytest.raises(ValueError, match="wrist singularity"):
            postprocess_robot_trajectory(
                "ur10e", traj_u_sing, ur_sing_poses, dialect=dialect, tool_length_mm=140.0  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# NEW-P0-08: Wire EDM G40 lead-out strictly outside ORIGINAL preserved contour
# ---------------------------------------------------------------------------
def _point_inside_poly_2d(px: float, py: float, ring: list[tuple[float, float]], eps: float = 1e-4) -> bool:
    # Return True only if strictly inside (more than eps inside the boundary)
    n = len(ring)
    for i in range(n):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        l2 = ex * ex + ey * ey
        if l2 > 1e-12:
            t = max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / l2))
            if math.hypot(px - (ax + t * ex), py - (ay + t * ey)) <= eps:
                return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def test_m69_new_p0_08_wire_edm_g40_leadout_strictly_outside_original_contour_all_4_posts() -> None:
    rect = [(0.0, 0.0), (40.0, 0.0), (40.0, 27.0), (0.0, 27.0)]
    pent = [(0.0, 0.0), (42.0, 0.0), (46.0, 19.0), (21.0, 31.0), (0.0, 23.0)]

    for poly_name, contour in [("rect_40x27", rect), ("pentagon", pent)]:
        for dialect in ("fanuc", "agiecharmilles", "mitsubishi", "sodick"):
            res = generate_wire_edm_4axis(
                WireEdm4AxisSpec(
                    name=f"test_{poly_name}_{dialect}",
                    dialect=dialect,  # type: ignore[arg-type]
                    lower_contour=contour,
                    z_lower_mm=0.0,
                    z_upper_mm=20.0,
                    taper_deg=2.0,
                    glue_tabs_count=5,
                    tab_width_mm=5.0,
                    start_hole_xy=(-5.0, -5.0),
                )
            )
            assert res.verification_valid is True
            prev_xy: tuple[float, float] | None = None
            g40_checked = 0
            for ln in res.gcode.splitlines():
                m_x = re.search(r"\bX([+-]?\d+(?:\.\d+)?)", ln)
                m_y = re.search(r"\bY([+-]?\d+(?:\.\d+)?)", ln)
                if m_x and m_y:
                    cur_xy = (float(m_x.group(1)), float(m_y.group(1)))
                    if "G40" in ln and ln.strip().startswith("G01") and prev_xy is not None:
                        g40_checked += 1
                        for frac in (0.0, 0.5, 1.0):
                            mx = prev_xy[0] + frac * (cur_xy[0] - prev_xy[0])
                            my = prev_xy[1] + frac * (cur_xy[1] - prev_xy[1])
                            assert not _point_inside_poly_2d(mx, my, contour, eps=1e-4), (
                                f"{poly_name}/{dialect}: G40 lead-out point ({mx:.4f}, {my:.4f}) "
                                f"(frac={frac}) intrudes inside ORIGINAL contour! line={ln}"
                            )
                    prev_xy = cur_xy
            assert g40_checked >= 5, f"Expected >=5 G40 lead-outs in {poly_name}/{dialect}, got {g40_checked}"


# ---------------------------------------------------------------------------
# NEW-P0-09: Cutter wholly inside closed solid (fl=15..28) & CIMCO target_mesh
# ---------------------------------------------------------------------------
@pytest.mark.skipif(opencam_sim is None, reason="native opencam_sim required")
def test_m69_new_p0_09_cutter_wholly_inside_closed_solid_and_cimco_target_mesh(tmp_path: Path) -> None:
    mesh = _solid_box_mesh(20.0, 20.0, 0.0, 20.0)
    verts, idxs = _mesh_flat(mesh)
    nc_single = "G90 G01 X0 Y0 Z2 F100\n"

    # Every flute length (15, 17, 18 wholly inside Z0..20 AND 25, 28 piercing top Z=20) -> FAIL with ~18.0 mm depth!
    for fl in (15.0, 17.0, 18.0, 25.0, 28.0):
        sim = simulate_gcode_kinematic(
            GCodeSimSpec(
                gcode=nc_single,
                dialect="fanuc",
                tool_diameter_mm=10.0,
                tool_flute_length_mm=fl,
                run_tri_dexel=False,
                target_vertices=verts,
                target_indices=idxs,
                deviation_tolerance_mm=0.05,
            )
        )
        assert sim.release_gate == "FAIL", f"Missed interior cutter gouge at flute_length={fl} mm!"
        assert sim.gouge_count >= 1
        assert abs(sim.max_gouge_mm - 18.0) < 0.1, f"Expected ~18.0 mm depth at fl={fl}, got {sim.max_gouge_mm}"

    # CIMCO Light Inspect & Live Edit (Direct, REST, MCP) with target_mesh -> FAIL!
    ins = inspect_external_nc(
        CimcoInspectSpec(
            gcode=nc_single,
            dialect="fanuc",
            tool_diameter_mm=10.0,
            tool_flute_length_mm=15.0,
            run_tri_dexel=False,
            target_vertices=verts,
            target_indices=idxs,
        )
    )
    assert ins.valid is False and ins.release_gate == "FAIL" and ins.gouge_count >= 1 and abs(ins.max_gouge_mm - 18.0) < 0.1

    live = live_edit_nc(
        CimcoLiveEditSpec(
            gcode=nc_single,
            dialect="fanuc",
            tool_diameter_mm=10.0,
            tool_flute_length_mm=15.0,
            run_tri_dexel=False,
            target_vertices=verts,
            target_indices=idxs,
        )
    )
    assert live.inspect.valid is False and live.inspect.release_gate == "FAIL" and live.inspect.gouge_count >= 1

    svc = OpenCAMService(workspace_dir=tmp_path)
    app = create_app(service=svc)
    client = TestClient(app)
    r_ins = client.post(
        "/api/cimco/inspect",
        json={
            "gcode": nc_single,
            "dialect": "fanuc",
            "tool_diameter_mm": 10.0,
            "tool_flute_length_mm": 15.0,
            "run_tri_dexel": False,
            "target_vertices": verts,
            "target_indices": idxs,
        },
    )
    assert r_ins.status_code == 200 and r_ins.json()["valid"] is False and r_ins.json()["release_gate"] == "FAIL"

    r_live = client.post(
        "/api/cimco/live-edit",
        json={
            "gcode": nc_single,
            "dialect": "fanuc",
            "tool_diameter_mm": 10.0,
            "tool_flute_length_mm": 15.0,
            "run_tri_dexel": False,
            "target_vertices": verts,
            "target_indices": idxs,
        },
    )
    assert r_live.status_code == 200 and r_live.json()["inspect"]["valid"] is False

    mcp = OpenCAMMCPServer(svc)
    m_ins = mcp._dispatch_tool(
        "cam_cimco_inspect",
        {
            "gcode": nc_single,
            "dialect": "fanuc",
            "tool_diameter_mm": 10.0,
            "tool_flute_length_mm": 15.0,
            "run_tri_dexel": False,
            "target_vertices": verts,
            "target_indices": idxs,
        },
    )
    assert m_ins["valid"] is False and m_ins["release_gate"] == "FAIL"

    m_live = mcp._dispatch_tool(
        "cam_cimco_live_edit",
        {
            "gcode": nc_single,
            "dialect": "fanuc",
            "tool_diameter_mm": 10.0,
            "tool_flute_length_mm": 15.0,
            "run_tri_dexel": False,
            "target_vertices": verts,
            "target_indices": idxs,
        },
    )
    assert m_live["inspect"]["valid"] is False and m_live["inspect"]["release_gate"] == "FAIL"


# ---------------------------------------------------------------------------
# NEW-P0-10: Canned cycle repeat L > 500 never silently clamped to PASS
# ---------------------------------------------------------------------------
@pytest.mark.skipif(opencam_sim is None, reason="native opencam_sim required")
def test_m69_new_p0_10_canned_cycle_l503_caught_and_l_overflow_incomplete() -> None:
    mesh = _solid_box_mesh(20.0, 20.0, 0.0, 20.0)
    verts, idxs = _mesh_flat(mesh)

    # Exact audit counterexample: G91 G81 X1 Z-5 R-7 L503 starting at X-526 -> reaches X-23 (2 mm radial gouge!)
    nc_l503 = "G90 G00 X-526 Y0 Z30\nG91 G81 X1 Z-5 R-7 L503 F100\nG80\nM30\n"
    sim_503 = simulate_gcode_kinematic(
        GCodeSimSpec(
            gcode=nc_l503,
            dialect="fanuc",
            tool_diameter_mm=10.0,
            stock_box=(-20.0, 20.0, -20.0, 20.0, 0.0, 20.0),
            run_tri_dexel=True,
            target_vertices=verts,
            target_indices=idxs,
            deviation_tolerance_mm=0.05,
        )
    )
    assert sim_503.release_gate == "FAIL"
    assert sim_503.gouge_count >= 1 and sim_503.max_gouge_mm >= 1.5

    # Exceeding hard cap (L=6000 > 5000) in open air -> MUST return INCOMPLETE (never PASS!)
    nc_l6000 = "G90 G00 X0 Y0 Z50\nG91 G81 X0.01 Z-2 R-1 L6000 F100\nG80\nM30\n"
    sim_6000 = simulate_gcode_kinematic(
        GCodeSimSpec(gcode=nc_l6000, dialect="fanuc", tool_diameter_mm=6.0, run_tri_dexel=False)
    )
    assert sim_6000.release_gate == "INCOMPLETE"
    assert sim_6000.valid is False
    assert any("CYCLE_REPEAT_LIMIT_EXCEEDED" in r for r in sim_6000.release_gate_reasons)


# ---------------------------------------------------------------------------
# NEW-P1-01..05: Verifier/Rust parity, G85 feed-out, R1000 arc, bullnose=R, NaN/Inf
# ---------------------------------------------------------------------------
@pytest.mark.skipif(opencam_sim is None, reason="native opencam_sim required")
def test_m69_new_p1_01_to_05_parity_g85_r1000_bullnose_and_nan_inf() -> None:
    # NEW-P1-01 + Section 8: 100% parity across Python verify_gcode, Rust verify_gcode_fast, Simulator & CIMCO
    bad_programs = [
        # M05 inside modal G84
        ("haas", "%\nO1001\nG17 G21 G90 G94\nS400 M03\nG84 X30. Y15. Z-10. R3. F500.\nM05\nX31.\nG80\nM30\n%\n"),
        # G71 without N100/N200 labels
        ("fanuc", "%\nO1002\nG90 G18 G97 S1000 M03\nG00 X40 Z2\nG71 U1 R0.5\nG71 P100 Q200 U0.5 W0.1 F0.25\nM30\n%\n"),
        # G71 with reversed labels (N200 before N100)
        (
            "fanuc",
            "%\nO1003\nG90 G18 G97 S1000 M03\nG00 X40 Z2\nG71 U1 R0.5\nG71 P100 Q200 U0.5 W0.1 F0.25\n"
            "N200 G01 X30 Z-20\nN100 G01 X20 Z0\nM30\n%\n",
        ),
        # G93 modal G01 without inline F
        ("haas", "%\nO1004\nG17 G21 G90\nS400 M03\nG93 G01 X10. F50.\nX15.\nG94\nM30\n%\n"),
    ]
    for dial, nc in bad_programs:
        py_v = verify_gcode(nc, dialect=dial)
        rs_v = json.loads(opencam_sim.verify_gcode_fast(nc, dial))
        sim_v = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc, dialect=dial, run_tri_dexel=False))
        cim_v = inspect_external_nc(CimcoInspectSpec(gcode=nc, dialect=dial, run_tri_dexel=False))
        assert py_v.valid is False, f"Python verify_gcode accepted bad NC ({dial}): {nc}"
        assert rs_v["valid"] is False, f"Rust verify_gcode_fast accepted bad NC ({dial}): {nc}"
        assert sim_v.valid is False, f"Simulator accepted bad NC ({dial}): {nc}"
        assert cim_v.valid is False, f"CIMCO Light accepted bad NC ({dial}): {nc}"

    # NEW-P1-02: G85 boring cycle retracts at programmed feed F (linear, NOT rapid)
    nc_g85 = "G17 G21 G90 G94\nS600 M03\nG00 X0 Y0 Z10\nG85 X0 Y0 Z-10 R2 F120\nG80\nM30\n"
    sim_g85 = simulate_gcode_kinematic(GCodeSimSpec(gcode=nc_g85, dialect="fanuc", run_tri_dexel=False))
    assert sim_g85.valid is True
    # Return move from Z=-10 to Z=2 must be linear (feed), taking 12 mm / 120 mm/min = 6.0 s (total >= 12.0 s)
    retract_moves = [
        (sim_g85.frames[i - 1], sim_g85.frames[i])
        for i in range(1, len(sim_g85.frames))
        if abs(sim_g85.frames[i - 1].z - (-10.0)) < 1e-3 and abs(sim_g85.frames[i].z - 2.0) < 1e-3
    ]
    assert retract_moves and retract_moves[0][1].motion == "linear"
    assert sim_g85.estimated_time_sec >= 11.9

    # NEW-P1-03: R=1000 mm full-circle sagitta <= 0.002 mm in BOTH gcode_simulator & fixture_assembly
    pts_sim = _interpolate_arc_points(
        (1000.0, 0.0, 0.0),
        (1000.0, 0.0, 0.0),
        is_cw=True,
        plane="G17",
        ijk=(-1000.0, 0.0, None),
        r_word=None,
        chord_tol_mm=0.002,
    )
    n_sim = len(pts_sim)
    sag_sim = 1000.0 * (1.0 - math.cos(math.pi / n_sim))
    assert n_sim >= 1571 and sag_sim <= 0.002001

    pts_fix = expand_arc_segment_points(
        (1000.0, 0.0, 0.0), (1000.0, 0.0, 0.0), is_cw=True, i_off=-1000.0, j_off=0.0
    )
    n_fix = len(pts_fix)
    sag_fix = 1000.0 * (1.0 - math.cos(math.pi / n_fix))
    assert n_fix >= 1571 and sag_fix <= 0.002001

    # NEW-P1-04: Bullnose with corner_radius == radius MUST match BallCutter (0.0000 mm parity Rust vs fallback)
    xs = np.linspace(-12.0, 12.0, 32)
    ys = np.linspace(-12.0, 12.0, 32)
    gx, gy = np.meshgrid(xs, ys)
    gz = 3.0 * np.sin(0.25 * gx) * np.cos(0.25 * gy) + 0.1 * gx
    v_grid = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    f_grid = []
    for r_i in range(31):
        for c_i in range(31):
            i0 = r_i * 32 + c_i
            f_grid.append([i0, i0 + 1, i0 + 32])
            f_grid.append([i0 + 1, i0 + 33, i0 + 32])
    surf_mesh = trimesh.Trimesh(vertices=v_grid, faces=np.asarray(f_grid, dtype=np.int64), process=False)
    q_pts = [(12.857143, -2.571429), (0.0, 0.0), (5.5, -4.2)]
    z_rust = drop_cutter_batch_mesh(surf_mesh, q_pts, tool_type="bullnose", radius=4.0, corner_radius=4.0, z_min=-20.0, prefer_rust=True)
    z_fb = drop_cutter_batch_mesh(surf_mesh, q_pts, tool_type="bullnose", radius=4.0, corner_radius=4.0, z_min=-20.0, prefer_rust=False)
    z_ball = drop_cutter_batch_mesh(surf_mesh, q_pts, tool_type="ball", radius=4.0, corner_radius=0.0, z_min=-20.0, prefer_rust=True)
    for a, b, c in zip(z_rust, z_fb, z_ball):
        assert abs(a - c) < 1e-6
        assert abs(a - b) < 1e-3, f"Bullnose(r=R) Rust ({a}) vs fallback ({b}) diverged!"

    # NEW-P1-05: NaN / Inf in points_xy MUST raise ValueError in Rust & Python DropCutter and HSM
    sv, si = _mesh_flat(surf_mesh)
    for bad_pts in [[(0.0, 0.0), (float("nan"), 1.0)], [(0.0, float("inf")), (2.0, 2.0)]]:
        with pytest.raises(ValueError):
            opencam_sim.rust_drop_cutter_batch(sv, si, bad_pts, "ball", 4.0, 0.0, -20.0)
        with pytest.raises(ValueError):
            opencam_sim.BatchDropCutter(sv, si).drop_batch(bad_pts, "ball", 4.0, 0.0, -20.0)
        with pytest.raises(ValueError):
            opencam_sim.rust_hsm_engagement_profile(bad_pts, 4.0, (0.0, 20.0, 0.0, 20.0))
        with pytest.raises(ValueError):
            drop_cutter_batch_mesh(surf_mesh, bad_pts, tool_type="ball", radius=4.0, z_min=-20.0, prefer_rust=False)
        with pytest.raises(ValueError):
            compute_hsm_engagement_profile(bad_pts, tool_radius=4.0, stock_bounds=(0.0, 20.0, 0.0, 20.0), prefer_rust=False)
