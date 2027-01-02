"""Milestone 62 (v0.9.7 Strict GO) regression suite for postprocessors, CAM, CAD, robotics & packaging.

Directly tests every audit counterexample for:
- RE-P0-08: HSM G02/G03 arc boss collision checking + dense _ball_env_z grid
- RE-P0-09: Rigid tapping S/F synchronization across all posts + final-NC verifier checks
- RE-P0-10: Swiss-type part-off physical material-removal proof (Z window, parting tool, feed>0, radial sweep)
- RE-P0-11: 5-axis pole detection when B=0 is explicit alongside nonzero A (AC kinematics)
- RE-P0-12: Un-bypassable boring bar collision enforcement into release_gate=FAIL / draft-only
- RE-P0-13: Strict traj <-> poses alignment & completeness check across all 5 robot postprocessors
- RE-P1-01: External G-code simulator G71 multi-pass expansion and G76 pitch-accurate feed rate
- RE-P1-02: Full G-code cache invalidation after trim + rejection of unsafe safe_retract_z
- RE-P1-03: Exact thin blind-hole bottom detection (0.2 / 0.1 / 0.05 / 0.01 mm) in analyzer & STEP Doctor
- RE-P1-04: Wire EDM glue tabs with wire cut/re-thread and zero interior diagonal G01 cuts
- RE-P1-05: WAAM physical bead-overlap validation independent of effective tilt masking
- RE-P2-01..02: OpenBLAS vs libgfortran license separation + dynamic impeller/port default names
"""

from __future__ import annotations

import math
import pathlib
import re

import pytest
import trimesh
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from opencam.cad.step_doctor import detect_and_cap_holes_step
from opencam.cam.five_axis import forward_tool_axis
from opencam.cam.five_axis_pro import apply_singularity_avoidance
from opencam.cam.hsm import _guard_25d_linear_blocks_against_mesh
from opencam.cam.impeller_5axis import ImpellerSpec, PortMachiningSpec
from opencam.cam.mold_3d import _ball_env_z
from opencam.cam.shopfloor_edit import ToolpathTrimSpec, trim_toolpath_segments
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss, simulate_swiss_multichannel
from opencam.cam.turning import generate_id_bore_toolpath
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_step
from opencam.models.cldata import (
    CycleTapData,
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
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
from opencam.postprocessors.verifier import extract_expected_tap_specs, verify_gcode
from opencam.robotics.kinematics import RobotPose, plan_robot_joint_trajectory
from opencam.robotics.postprocessors import postprocess_robot_trajectory
from opencam.robotics.waam import WaamThermalOverhangSpec, plan_waam_thermal_and_overhang
from opencam.service import OpenCAMService
from opencam.simulation.gcode_simulator import GCodeSimSpec, simulate_gcode_kinematic


# ---------------------------------------------------------------------------
# RE-P0-08: HSM G02/G03 arc boss collision + _ball_env_z narrow boss detection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("angle_deg", [0.0, 15.0, 30.0, 45.0])
def test_re_p0_08_hsm_arc_boss_clearance_at_all_angles(angle_deg: float) -> None:
    """D10 cutter on R=30 mm circular arc at Z=0.1 must clear a 2x2x4 mm boss at 0/15/30/45 deg."""
    rad = 30.0
    a_rad = math.radians(angle_deg)
    bx, by = rad * math.cos(a_rad), rad * math.sin(a_rad)
    boss_mesh = trimesh.creation.box(extents=[2.0, 2.0, 4.0])
    boss_mesh.apply_translation([bx, by, 2.0])
    tool = ToolSpec(id="t_d10", number=1, offset=1, name="EM D10", category=ToolCategory.ENDMILL, diameter=10.0)

    blocks = [
        ToolpathBlock(motion=MotionType.RAPID, x=rad, y=0.0, z=10.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=rad, y=0.0, z=0.1, feed=300.0),
        # 90-deg CCW arc from (30, 0) to (0, 30), center at (0, 0) -> I=-30, J=0
        ToolpathBlock(
            motion=MotionType.ARC_CCW,
            x=0.0,
            y=rad,
            z=0.1,
            i=-rad,
            j=0.0,
            feed=800.0,
        ),
    ]
    lifted = _guard_25d_linear_blocks_against_mesh(blocks, boss_mesh, tool, z_floor=0.0, margin_mm=0.04)
    arc_cut_zs = [
        float(b.z)
        for b in lifted
        if b.motion in {MotionType.LINEAR, MotionType.ARC_CCW} and b.z is not None
    ]
    assert max(arc_cut_zs) >= 4.03, (
        f"RE-P0-08: Boss at {angle_deg} deg on G03 arc was NOT cleared (max_z={max(arc_cut_zs):.3f} mm)"
    )


def test_re_p0_08_ball_env_z_catches_narrow_off_ray_boss() -> None:
    """_ball_env_z with R5 ball cutter must catch a narrow R=0.4 mm, H=4 mm boss at (3.5, 0.45)."""
    boss_cx, boss_cy, boss_r, boss_h = 3.5, 0.45, 0.4, 4.0

    def surface_z(px: float, py: float) -> float:
        return boss_h if math.hypot(px - boss_cx, py - boss_cy) <= boss_r else 0.0

    z_tip = _ball_env_z(surface_z, x=0.0, y=0.0, radius=5.0)
    # Expected ball-tip lift: contact at dist ~ (3.53 - 0.4) = 3.13 mm -> sqrt(25 - 3.13^2) ~ 3.90 -> z_tip >= 4 - (5 - 3.90) ~ 2.90
    assert z_tip >= 2.85, f"RE-P0-08: _ball_env_z missed narrow boss at (3.5, 0.45): z_tip={z_tip:.3f}"


# ---------------------------------------------------------------------------
# RE-P0-09: Tapping S/F synchronization across all posts + verifier enforcement
# ---------------------------------------------------------------------------
def _make_tap_setup_toolpath(modal_rpm: int, tap_rpm: int, pitch: float = 1.25) -> SetupToolpath:
    blocks = [
        ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=3, tool_offset=3, comment="M10x1.25 Tap"),
        ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=modal_rpm, spindle_dir="CW"),
        ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=25.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=25.0, y=0.0, z=5.0, feed=80.0, feed_mode="G93"),
        ToolpathBlock(
            motion=MotionType.TAP_CYCLE,
            x=30.0,
            y=15.0,
            tap_cycle=CycleTapData(z_bottom=-10.0, r_plane=3.0, pitch=pitch, rpm=tap_rpm, right_hand=True),
        ),
        ToolpathBlock(motion=MotionType.RAPID, z=50.0),
    ]
    return SetupToolpath(
        setup_id="s1",
        setup_name="Tap Test",
        program_number=1001,
        operations=[
            OperationToolpath(
                operation_id="op1",
                operation_name="Tap M10x1.25",
                operation_kind="mill_tap",
                tool_id="t3",
                tool_number=3,
                tool_offset=3,
                blocks=blocks,
            )
        ],
    )


@pytest.mark.parametrize(
    "dialect",
    ["haas", "baltsystem", "fanuc", "mazak", "okuma", "syntec", "brother", "sinumerik", "heidenhain"],
)
def test_re_p0_09_all_posts_sync_tapping_rpm_and_feed_and_pass_verifier(dialect: str) -> None:
    """Modal S1500 followed by tap rpm=400 (pitch=1.25) and tap rpm=0 must both sync S & F cleanly."""
    machine = get_machine_profile("haas_vf2_mill")
    post = get_postprocessor(dialect)

    # Case A: explicit tap rpm=400 overriding modal S1500
    stp_400 = _make_tap_setup_toolpath(modal_rpm=1500, tap_rpm=400, pitch=1.25)
    gcode_400 = post.post_process(stp_400, machine)
    exp_400 = extract_expected_tap_specs(stp_400)
    rep_400 = verify_gcode(gcode_400, dialect=dialect, machine=machine, expected_tap_specs=exp_400)
    assert rep_400.valid is True, f"{dialect} rpm=400 failed verify_gcode: {rep_400.issues}"
    if dialect in {"haas", "baltsystem"}:
        assert "S400" in gcode_400, f"{dialect} failed to switch modal S1500 -> S400 before G84"
        assert "F500." in gcode_400 or "F500" in gcode_400

    # Case B: tap rpm=0 must inherit positive modal S1500 (never emit S0 or CYCLE84(...,0,0))
    stp_0 = _make_tap_setup_toolpath(modal_rpm=1500, tap_rpm=0, pitch=1.25)
    gcode_0 = post.post_process(stp_0, machine)
    exp_0 = extract_expected_tap_specs(stp_0)
    rep_0 = verify_gcode(gcode_0, dialect=dialect, machine=machine, expected_tap_specs=exp_0)
    assert rep_0.valid is True, f"{dialect} rpm=0 failed verify_gcode: {rep_0.issues}"
    assert "S0\n" not in gcode_0 and "S0 " not in gcode_0
    assert ",0,0)" not in gcode_0


def test_re_p0_09_verifier_rejects_mismatched_g84_s_and_f_and_zero_rpm() -> None:
    """Verifier must reject mismatched S1500 + G84 F500 (for pitch 1.25), Brother S0, and CYCLE84(...,0,0)."""
    machine = get_machine_profile("haas_vf2_mill")

    bad_haas = "\n".join([
        "%",
        "O1001",
        "G17 G21 G40 G80 G90 G94",
        "T03 M06",
        "S1500 M03",
        "G84 X30. Y15. Z-10. R3. F500.",
        "G80",
        "G28 G91 Z0.",
        "M30",
        "%",
    ])
    rep = verify_gcode(bad_haas, dialect="haas", machine=machine, expected_tap_specs=[{"pitch": 1.25, "rpm": 400.0}])
    assert rep.valid is False
    codes = {i.code for i in rep.issues if i.severity == "error"}
    assert "TAP_RPM_MISMATCH" in codes or "TAP_FEED_RPM_MISMATCH" in codes

    bad_brother = "\n".join([
        "%",
        "O1001",
        "G17 G21 G40 G80 G90 G94",
        "G100 T03 M06",
        "G77 X30. Y15. Z-10. R3. I1.25 S0",
        "G80",
        "M30",
        "%",
    ])
    rep_b = verify_gcode(bad_brother, dialect="brother", machine=machine)
    assert rep_b.valid is False
    assert any(i.code == "BROTHER_TAP_ZERO_RPM" for i in rep_b.issues)

    bad_sinu = "\n".join([
        "G17 G71 G40 G90 G94",
        'T="T3" M6',
        "S1500 M3",
        "CYCLE84(3.,0.,2.,-10.,,0,3,,1.25,0,0,0)",
        "M30",
    ])
    rep_s = verify_gcode(bad_sinu, dialect="sinumerik", machine=machine)
    assert rep_s.valid is False
    assert any(i.code == "CYCLE84_ZERO_RPM" for i in rep_s.issues)


# ---------------------------------------------------------------------------
# RE-P0-10: Swiss-type part-off physical material-removal proof
# ---------------------------------------------------------------------------
def test_re_p0_10_swiss_part_off_rejects_air_wrong_tool_zero_stroke_and_zero_feed() -> None:
    """Only genuine parting cut by parting tool in part Z window with F>0 and radial sweep passes."""
    spec = SwissPartSpec(bar_diameter_mm=20.0, part_length_mm=60.0)
    res = plan_and_post_swiss(spec)
    assert res.multichannel_sim.sub_spindle_pickoff_verified is True

    ch1 = res.channel_programs["$1"]
    ch2 = res.channel_programs["$2"]
    ch_base = {"$1": ch1, "$2": ch2}
    if "$3" in res.channel_programs:
        ch_base["$3"] = res.channel_programs["$3"]

    def _run_mut(mut_ch1: str) -> bool:
        progs = dict(ch_base)
        progs["$1"] = mut_ch1
        sim = simulate_swiss_multichannel(
            progs,
            dialect=res.dialect,
            bar_diameter_mm=spec.bar_diameter_mm,
            part_length_mm=spec.part_length_mm,
        )
        return sim.sub_spindle_pickoff_verified

    # 1. Part-off moved into air at Z600 -> False
    mut_z600 = re.sub(r"Z62\.00", "Z600.00", ch1)
    assert mut_z600 != ch1
    assert _run_mut(mut_z600) is False

    # 2. Parting tool T0500 replaced with turning tool T0100 -> False
    mut_tool = ch1.replace("T0500", "T0100")
    assert mut_tool != ch1
    assert _run_mut(mut_tool) is False

    # 3. G00 X-0.8 rapid crash followed by zero-stroke G01 X-0.8 -> False
    mut_zero_stroke = ch1.replace("G01 X-0.8 F0.045", "G00 X-0.8\nG01 X-0.8 F0.045")
    assert mut_zero_stroke != ch1
    assert _run_mut(mut_zero_stroke) is False

    # 4. Zero cutting feed F0 -> False
    mut_f0 = ch1.replace("G01 X-0.8 F0.045", "G01 X-0.8 F0")
    assert mut_f0 != ch1
    assert _run_mut(mut_f0) is False


# ---------------------------------------------------------------------------
# RE-P0-11: 5-axis pole detection when B=0 is explicit alongside nonzero A
# ---------------------------------------------------------------------------
def test_re_p0_11_ac_kinematics_explicit_b0_nonzero_a_not_treated_as_pole() -> None:
    """For AC_TABLE with A=60, B=0, C=0 -> C=175, pole damping must NOT distort C or tool_axis."""
    ax0 = forward_tool_axis(60.0, 0.0, 0.0, kinematics="AC_TABLE")
    ax1 = forward_tool_axis(60.0, 0.0, 175.0, kinematics="AC_TABLE")
    blocks = [
        ToolpathBlock(motion=MotionType.RTCP_ON),
        ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=0.0, z=10.0, a=60.0, b=0.0, c=0.0, tool_axis=ax0, feed=500.0),
        ToolpathBlock(motion=MotionType.LINEAR, x=20.0, y=0.0, z=10.0, a=60.0, b=0.0, c=175.0, tool_axis=ax1, feed=500.0),
        ToolpathBlock(motion=MotionType.RTCP_OFF),
    ]
    smoothed, stats = apply_singularity_avoidance(
        blocks,
        singularity_cone_deg=3.0,
        max_c_step_deg=10.0,
    )
    assert stats.singular_points_smoothed == 0
    cut_blocks = [b for b in smoothed if b.motion == MotionType.LINEAR]
    assert len(cut_blocks) == 2
    assert cut_blocks[1].c == pytest.approx(175.0, abs=1e-3)
    fk_ax = forward_tool_axis(float(cut_blocks[1].a or 0.0), 0.0, float(cut_blocks[1].c or 0.0), kinematics="AC_TABLE")
    assert cut_blocks[1].tool_axis is not None
    dot = sum(a * b for a, b in zip(cut_blocks[1].tool_axis, fk_ax))
    ang_err = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
    assert ang_err < 0.05, f"RE-P0-11: tool_axis diverges from FK by {ang_err:.2f} deg"


# ---------------------------------------------------------------------------
# RE-P0-12: Un-bypassable boring bar protection -> FAIL / draft-only
# ---------------------------------------------------------------------------
def test_re_p0_12_boring_bar_cannot_be_silently_disabled_and_blocks_release_gate() -> None:
    """D12 boring bar in D10 / D13 bore cannot be silenced by flags and forces release_gate=FAIL."""
    setup = SetupSpec(
        id="s1",
        name="Lathe Bore",
        stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, height=50.0, material="steel_45"),
    )
    bar_d12 = ToolSpec(
        id="t_bore12",
        number=9,
        offset=9,
        name="Boring Bar D12",
        category=ToolCategory.BORING,
        diameter=12.0,
        flute_length=40.0,
    )
    for pilot_d in (10.0, 13.0):
        # 1. check_boring_bar_clearance=False alone MUST still raise ValueError (default strict=True)
        op_no_chk = OperationSpec(
            id="op_b",
            name="ID Bore",
            kind=OperationKind.LATHE_ID_BORE,
            tool_id=bar_d12.id,
            params={
                "pilot_diameter": pilot_d,
                "target_diameter": 20.0,
                "z_start": 0.0,
                "z_end": -20.0,
                "check_boring_bar_clearance": False,
            },
        )
        with pytest.raises(ValueError, match="BORING_BAR_COLLISION"):
            generate_id_bore_toolpath(op_no_chk, setup, bar_d12)

        # 2. strict_boring_clearance=False + check_boring_bar_clearance=False MUST still emit BORING_BAR_COLLISION
        op_draft = op_no_chk.model_copy(
            update={"params": {**op_no_chk.params, "strict_boring_clearance": False}}
        )
        tp = generate_id_bore_toolpath(op_draft, setup, bar_d12)
        assert any("BORING_BAR_COLLISION" in w for w in tp.warnings)

    # 3. End-to-end through OpenCAMService: release_gate MUST be FAIL and block NC unless allow_draft=True
    svc = OpenCAMService()
    proj = ProjectSpec(
        name="BoreGateTest",
        machine_key="haas_sl30",
        postprocessor="haas",
        tools=[bar_d12],
        setups=[
            SetupSpec(
                id="s1",
                name="Lathe Bore",
                stock=StockSpec(kind=StockKind.CYLINDER, diameter=40.0, height=50.0, material="steel_45"),
                operations=[
                    OperationSpec(
                        id="op_bore_bad",
                        name="Bad ID Bore D10",
                        kind=OperationKind.LATHE_ID_BORE,
                        tool_id=bar_d12.id,
                        params={
                            "pilot_diameter": 10.0,
                            "target_diameter": 20.0,
                            "z_start": 0.0,
                            "z_end": -20.0,
                            "check_boring_bar_clearance": False,
                            "strict_boring_clearance": False,
                        },
                    )
                ],
            )
        ],
    )
    pid = svc.register_project(proj).project_id
    svc.generate_toolpath(pid, setup_id="s1")
    pp_prod = svc.postprocess(pid, postprocessor="haas", setup_id="s1", allow_draft=False)
    assert pp_prod.release_gate == "FAIL"
    assert pp_prod.setups[0].gcode_blocked is True
    assert pp_prod.setups[0].gcode == ""
    assert any("BORING_BAR_COLLISION" in r for r in pp_prod.release_gate_reasons)

    pp_draft = svc.postprocess(pid, postprocessor="haas", setup_id="s1", allow_draft=True)
    assert pp_draft.release_gate == "FAIL"
    assert pp_draft.setups[0].gcode_blocked is False
    assert len(pp_draft.setups[0].gcode) > 20


# ---------------------------------------------------------------------------
# RE-P0-13: All 5 robot postprocessors reject mismatched traj vs poses
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dialect", ["krl", "rapid", "fanuc_ls", "inform", "urscript"])
def test_re_p0_13_robot_posts_reject_truncated_or_mismatched_traj_and_poses(dialect: str) -> None:
    """Passing a 2-point IK traj alongside 3 poses (with unreachable X9999) MUST raise ValueError."""
    p1 = RobotPose(x=1200.0, y=0.0, z=900.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, motion="LIN")
    p2 = RobotPose(x=1250.0, y=50.0, z=900.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, motion="LIN")
    p3_unreachable = RobotPose(x=9999.0, y=0.0, z=900.0, rx_deg=0.0, ry_deg=180.0, rz_deg=0.0, motion="LIN")

    traj_2 = plan_robot_joint_trajectory("kuka_kr60_3", [p1, p2], tool_length_mm=140.0)
    assert traj_2.all_reachable is True

    # Length mismatch: 2 waypoints vs 3 poses (tail X9999 would silently vanish under zip())
    with pytest.raises(ValueError, match="mismatch"):
        postprocess_robot_trajectory("kuka_kr60_3", traj_2, [p1, p2, p3_unreachable], dialect=dialect)

    # Coordinate mismatch: 2 waypoints vs 2 poses where 2nd pose was swapped for X9999
    with pytest.raises(ValueError, match="mismatch"):
        postprocess_robot_trajectory("kuka_kr60_3", traj_2, [p1, p3_unreachable], dialect=dialect)


# ---------------------------------------------------------------------------
# RE-P1-01: External G-code simulator G71 multi-pass & G76 pitch-accurate feed
# ---------------------------------------------------------------------------
def test_re_p1_01_gcode_simulator_g71_multipass_and_g76_pitch_feed() -> None:
    """G71 U1 vs U2 must expand proportionally; G76 F1.5 vs F3.0 must reflect true threading feed."""
    g71_tpl = """%
O1001
G21 G90 G18
G97 S1000 M03
G00 X40. Z2.
G71 U{doc} R0.5
G71 P100 Q200 U0.5 W0.1 F0.25
N100 G00 X20.
G01 Z-30.
N200 G01 X40. Z-40.
G00 X50. Z5.
M30
%"""
    sim_u1 = simulate_gcode_kinematic(GCodeSimSpec(gcode=g71_tpl.format(doc="1.0"), dialect="fanuc", run_tri_dexel=False))
    sim_u2 = simulate_gcode_kinematic(GCodeSimSpec(gcode=g71_tpl.format(doc="2.0"), dialect="fanuc", run_tri_dexel=False))
    assert "G71" in sim_u1.canned_cycles_detected
    assert "G71" in sim_u2.canned_cycles_detected
    assert len(sim_u1.frames) > len(sim_u2.frames) * 1.4, (
        f"RE-P1-01: G71 U1 ({len(sim_u1.frames)} frames) must generate significantly more passes than U2 ({len(sim_u2.frames)})"
    )

    g76_tpl = """%
O1002
G21 G90 G18
G97 S800 M03
G00 X22. Z3.
G76 P020060 Q100 R0.05
G76 X18.0 Z-25. P1000 Q300 F{pitch}
M30
%"""
    sim_f15 = simulate_gcode_kinematic(GCodeSimSpec(gcode=g76_tpl.format(pitch="1.5"), dialect="fanuc", run_tri_dexel=False))
    sim_f30 = simulate_gcode_kinematic(GCodeSimSpec(gcode=g76_tpl.format(pitch="3.0"), dialect="fanuc", run_tri_dexel=False))
    f15_cuts = [fr.feed_mm_min for fr in sim_f15.frames if fr.motion == "linear"]
    f30_cuts = [fr.feed_mm_min for fr in sim_f30.frames if fr.motion == "linear"]
    assert f15_cuts and f30_cuts
    assert f15_cuts[0] == pytest.approx(1200.0, rel=1e-3)
    assert f30_cuts[0] == pytest.approx(2400.0, rel=1e-3)
    assert sim_f15.estimated_time_sec > sim_f30.estimated_time_sec


# ---------------------------------------------------------------------------
# RE-P1-02: Trim invalidates setup:dialect G-code cache & rejects unsafe safe_retract_z
# ---------------------------------------------------------------------------
def test_re_p1_02_trim_invalidates_gcodes_cache_and_rejects_unsafe_retract_z(tmp_path: pathlib.Path) -> None:
    """Trim must clear sess.gcodes['s1:fanuc'] and reject safe_retract_z below cutting/stock Z."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-30.0, -30.0, 0.0), 60.0, 60.0, 20.0).Shape()
    step_p = tmp_path / "trim_plate.step"
    w = STEPControl_Writer()
    w.Transfer(box, STEPControl_AsIs)
    w.Write(str(step_p))

    svc = OpenCAMService()
    part_id = svc.import_part(step_p).part_id
    tool = ToolSpec(id="t1", number=1, offset=1, name="EM D10", category=ToolCategory.ENDMILL, diameter=10.0)
    proj = ProjectSpec(
        name="TrimCacheTest",
        machine_key="haas_vf2_mill",
        postprocessor="fanuc",
        tools=[tool],
        setups=[
            SetupSpec(
                id="s1",
                name="Top",
                stock=StockSpec(kind=StockKind.BOX, width=60.0, depth=60.0, height=20.0, material="al_6061"),
                operations=[
                    OperationSpec(
                        id="op1",
                        name="Contour",
                        kind=OperationKind.MILL_2D_CONTOUR,
                        tool_id=tool.id,
                        params={"z_top": 20.0, "z_bottom": 15.0, "width": 40.0, "length": 40.0},
                    )
                ],
            )
        ],
    )
    pid = svc.register_project(proj).project_id
    sess = svc._projects[pid]
    sess.part_id = part_id
    sid = "s1"
    svc.generate_toolpath(pid, setup_id=sid)
    svc.postprocess(pid, postprocessor="fanuc", setup_id=sid)
    assert f"{sid}:fanuc" in sess.gcodes

    op_tp = sess.toolpaths[sid].operations[0]
    cut_idx = next(i for i, b in enumerate(op_tp.blocks) if b.motion == MotionType.LINEAR)

    # Unsafe safe_retract_z inside workpiece MUST raise ValueError
    with pytest.raises(ValueError, match="Unsafe safe_retract_z"):
        svc.trim_operation_toolpath_segments(
            pid,
            sid,
            op_tp.operation_id,
            {"mode": "indices", "block_indices": [cut_idx], "safe_retract_z": 1.0},
        )
    # Direct function call must also reject safe_retract_z below max_cut_z
    with pytest.raises(ValueError, match="Unsafe safe_retract_z"):
        trim_toolpath_segments(
            op_tp,
            ToolpathTrimSpec(mode="indices", block_indices=[cut_idx], safe_retract_z=-5.0),
        )

    # Valid trim MUST evict sess.gcodes['s1:fanuc'] completely
    svc.trim_operation_toolpath_segments(
        pid,
        sid,
        op_tp.operation_id,
        {"mode": "indices", "block_indices": [cut_idx]},
    )
    assert f"{sid}:fanuc" not in sess.gcodes
    assert sid not in sess.simulations


# ---------------------------------------------------------------------------
# RE-P1-03: Thin blind-hole bottoms (0.2, 0.1, 0.05, 0.01 mm) never classified as through
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bottom_thickness", [0.2, 0.1, 0.05, 0.01])
def test_re_p1_03_thin_blind_bottom_detected_accurately(
    tmp_path: pathlib.Path, bottom_thickness: float
) -> None:
    """Blind hole leaving 0.2..0.01 mm bottom must be classified blind by analyzer AND STEP Doctor."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 10.0).Shape()
    cyl = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, 0.0, bottom_thickness), gp_Dir(0.0, 0.0, 1.0)),
        4.0,
        15.0,
    ).Shape()
    part = BRepAlgoAPI_Cut(box, cyl).Shape()
    step_p = tmp_path / f"thin_blind_{bottom_thickness}.step"
    w = STEPControl_Writer()
    w.Transfer(part, STEPControl_AsIs)
    w.Write(str(step_p))

    loaded = load_step(step_p)
    ana = analyze_part(loaded)
    assert ana.holes, f"Expected blind hole in {step_p.name}"
    assert ana.holes[0].is_through is False, (
        f"RE-P1-03: analyzer misclassified blind hole with {bottom_thickness} mm bottom as through!"
    )

    cap_res = detect_and_cap_holes_step(step_p, max_hole_diameter_mm=20.0)
    assert cap_res.holes_capped >= 1
    assert cap_res.caps[0].kind == "blind", (
        f"RE-P1-03: STEP Doctor misclassified blind hole with {bottom_thickness} mm bottom as through!"
    )


# ---------------------------------------------------------------------------
# RE-P1-04: Wire EDM glue tabs never cut diagonally through part interior
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dialect", ["fanuc", "agiecharmilles", "mitsubishi", "sodick"])
def test_re_p1_04_wire_edm_glue_tabs_cut_and_rethread_without_interior_cuts(dialect: str) -> None:
    """4 glue tabs on a 40x40 square must cut wire before every G00 and never G01 across the interior."""
    sq = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]
    res = generate_wire_edm_4axis(
        WireEdm4AxisSpec(
            lower_contour=sq,
            glue_tabs_count=4,
            tab_width_mm=7.0,
            taper_deg=1.5,
            dialect=dialect,  # type: ignore[arg-type]
        )
    )
    assert res.verification_valid is True

    cut_tokens = {"M50", "M21", "T95"}
    thread_tokens = {"M60", "M20", "T94"}
    wire_threaded = False
    cur_x, cur_y = 0.0, 0.0
    for raw in res.gcode.splitlines():
        code = re.sub(r"\([^)]*\)", "", raw).strip()
        if not code:
            continue
        toks = set(code.split())
        if toks & thread_tokens:
            wire_threaded = True
            continue
        if toks & cut_tokens:
            wire_threaded = False
            continue
        mx = re.search(r"X([+-]?\d+(?:\.\d+)?)", code)
        my = re.search(r"Y([+-]?\d+(?:\.\d+)?)", code)
        nx = float(mx.group(1)) if mx else cur_x
        ny = float(my.group(1)) if my else cur_y
        if code.startswith("G00"):
            assert wire_threaded is False, f"RE-P1-04 ({dialect}): G00 move while wire is still threaded: {raw}"
        elif code.startswith("G01") and "G40" in code:
            # G01 G40 lead-out must be a short local retract (<= 0.5 mm), never a diagonal cut across the 40x40 part
            dist = math.hypot(nx - cur_x, ny - cur_y)
            assert dist <= 0.5 + 1e-4, (
                f"RE-P1-04 ({dialect}): long G01 G40 return ({dist:.2f} mm) cuts across part interior: {raw}"
            )
        cur_x, cur_y = nx, ny


# ---------------------------------------------------------------------------
# RE-P1-05: WAAM physical bead-overlap check cannot be masked by auto 5X tilt
# ---------------------------------------------------------------------------
def test_re_p1_05_waam_detached_beads_rejected_even_with_auto_5x_tilt() -> None:
    """lh=2.2, bw=1.0, ov=45 deg produces dr=2.2 mm > bw=1.0 mm -> support_free_ok MUST be False."""
    for auto_tilt in (False, True):
        res = plan_waam_thermal_and_overhang(
            WaamThermalOverhangSpec(
                layers=5,
                layer_height_mm=2.2,
                bead_width_mm=1.0,
                wall_flare_angle_deg=45.0,
                max_overhang_deg=20.0,
                auto_5x_overhang_tilt=auto_tilt,
            )
        )
        assert res.support_free_ok is False, (
            f"RE-P1-05: Detached WAAM beads (dr=2.2 > bw=1.0) marked support_free_ok=True with auto_5x_overhang_tilt={auto_tilt}"
        )


# ---------------------------------------------------------------------------
# RE-P2-01 & RE-P2-02: License separation + dynamic impeller/port names
# ---------------------------------------------------------------------------
def test_re_p2_01_and_02_licenses_split_and_dynamic_part_names() -> None:
    """THIRD_PARTY_LICENSES must separate OpenBLAS (BSD-3-Clause) and libgfortran (GPL+GCC-exception);
    ImpellerSpec & PortMachiningSpec must reflect actual blade_count and bend_angle_deg in default names.
    """
    lic_text = (pathlib.Path(__file__).resolve().parents[1] / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "| **OpenBLAS**" in lic_text
    assert "| **`libgfortran` / GCC Runtime**" in lic_text
    for line in lic_text.splitlines():
        if line.startswith("| **OpenBLAS**"):
            assert "BSD-3-Clause" in line
            assert "GPL" not in line
        if line.startswith("| **`libgfortran`"):
            assert "GPL-3.0-or-later WITH GCC-exception-3.1" in line

    imp6 = ImpellerSpec(blade_count=6, shroud_radius_outlet_mm=70.0)
    assert "6 лопаток" in imp6.name
    assert "Ø140" in imp6.name

    imp_custom = ImpellerSpec(blade_count=6, name="Custom Blisk")
    assert imp_custom.name == "Custom Blisk"

    port75 = PortMachiningSpec(port_length_mm=110.0, bend_angle_deg=75.0)
    assert "75°" in port75.name
    assert "L=110" in port75.name
