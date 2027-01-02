"""Industrial Robot Postprocessors & Independent Program Validator.

Supports 5 native robot controller languages:
1. KUKA KRL (`.src` + `.dat`)
2. ABB RAPID (`.mod`)
3. Fanuc LS (`.ls`)
4. Yaskawa INFORM (`.jbi`)
5. Universal Robots URScript (`.script`)

Each generated program is verified by `verify_robot_program` for syntax structure,
motion block integrity, NaN/Inf absence, ABB quaternion normalization, and balanced
process I/O (spindle/arc/spray on/off).
"""

from __future__ import annotations

import math
import re
from typing import Optional

from pydantic import BaseModel, Field

from .catalog import RobotControllerDialect, RobotSpec, get_robot_spec
from .kinematics import (
    RobotPose,
    RobotTrajectorySolution,
    _workpiece_to_world_transform,
    compute_robot_poses_digest,
    euler_zyx_to_matrix,
    forward_kinematics,
    matrix_to_quaternion,
    matrix_to_rotvec,
    pose_to_matrix,
    wrist_singularity_distance_deg,
)


class RobotProgramVerificationReport(BaseModel):
    """Independent syntax, balance & numeric audit for generated robot controller code."""

    dialect: RobotControllerDialect
    valid: bool
    line_count: int
    ptp_moves: int
    lin_moves: int
    process_io_balanced: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RobotPostOutput(BaseModel):
    """Generated controller files (e.g., .src + .dat for KUKA) and verification report."""

    dialect: RobotControllerDialect
    program_name: str
    primary_filename: str
    primary_code: str
    files: dict[str, str]
    verification: RobotProgramVerificationReport


def _sanitize_prog_name(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_")
    if not clean or clean[0].isdigit():
        clean = f"OCAM_{clean or 'PROG'}"
    return clean[:24].upper()


def _kuka_turn_bits(joints_deg: list[float]) -> int:
    bits = 0
    for i, q in enumerate(joints_deg[:6]):
        if q < 0.0:
            bits |= 1 << i
    return bits


def _kuka_status_from_label(label: str) -> int:
    s = 0 if (len(label) > 0 and label[0] == "F") else 1
    e = 0 if (len(label) > 1 and label[1] == "U") else 1
    w = 0 if (len(label) > 2 and label[2] == "N") else 1
    return s | (e << 1) | (w << 2)


def _abb_quadrant(deg: float) -> int:
    return int(math.floor(deg / 90.0))


def _post_kuka_krl(
    robot: RobotSpec,
    prog_name: str,
    traj: RobotTrajectorySolution,
    poses: list[RobotPose],
    tool_length_mm: float,
    process_kind: str,
) -> dict[str, str]:
    src: list[str] = [
        "&ACCESS RVP",
        "&REL 1",
        f"&COMMENT OpenCAM Robotics ({robot.name} / {process_kind})",
        f"DEF {prog_name}()",
        "  INI",
        "  BAS(#INITMOV, 0)",
        "  $BASE = BASE_DATA[1]",
        f"  $TOOL = {{X 0.0, Y 0.0, Z {tool_length_mm:.2f}, A 0.0, B 0.0, C 0.0}}",
        "  $APO.CDIS = 5.0",
        "  $VEL.CP = 0.15",
        "  PTP XHOME",
    ]
    dat: list[str] = [
        "&ACCESS RVP",
        f"DEFDAT {prog_name} PUBLIC",
        "  DECL E6AXIS XHOME={A1 0.0, A2 -90.0, A3 90.0, A4 0.0, A5 0.0, A6 0.0, E1 0.0, E2 0.0}",
    ]

    ext = traj.external_axes
    for idx, (wp, pose) in enumerate(zip(traj.waypoints, poses, strict=True), start=1):
        x, y, z, rx, ry, rz = wp.pose_world
        # KUKA ZYX Euler convention: A = Rz, B = Ry, C = Rx
        st = _kuka_status_from_label(wp.config_label)
        tn = _kuka_turn_bits(wp.joints_deg)
        if ext.positioner_enabled and ext.track_enabled:
            e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
            ext_dat = f", E1 {wp.e1_mm:.2f}, E2 {e_tilt:.2f}, E3 {wp.e2_deg:.2f}"
        elif ext.positioner_enabled:
            e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
            ext_dat = f", E1 {e_tilt:.2f}, E2 {wp.e2_deg:.2f}"
        elif ext.track_enabled or ext.turntable_enabled:
            ext_dat = f", E1 {wp.e1_mm:.2f}, E2 {wp.e2_deg:.2f}"
        else:
            ext_dat = ""
        dat.append(
            f"  DECL E6POS XP{idx}={{X {x:.3f}, Y {y:.3f}, Z {z:.3f}, A {rz:.3f}, B {ry:.3f}, C {rx:.3f}, S {st}, T {tn}{ext_dat}}}"
        )

        v_m_s = max(0.005, min(2.0, pose.feed_mm_min / 60000.0))
        if pose.process_flag in ("ARC_ON", "SPINDLE_ON", "SPRAY_ON"):
            src.append(f"  $OUT[1] = TRUE ; {pose.process_flag}")
        if pose.process_flag.startswith("DWELL:"):
            sec = float(pose.process_flag.split(":", 1)[1])
            src.append(f"  WAIT SEC {sec:.2f} ; INTERLAYER COOLING")

        if idx == 1 or pose.motion.upper() == "PTP":
            src.append(f"  PTP XP{idx}")
        else:
            src.append(f"  $VEL.CP = {v_m_s:.4f}")
            src.append(f"  LIN XP{idx} C_DIS")

        if pose.process_flag in ("ARC_OFF", "SPINDLE_OFF", "SPRAY_OFF"):
            src.append(f"  $OUT[1] = FALSE ; {pose.process_flag}")

    src.extend(["  PTP XHOME", "END"])
    dat.append("ENDDAT")
    return {
        f"{prog_name}.src": "\n".join(src) + "\n",
        f"{prog_name}.dat": "\n".join(dat) + "\n",
    }


def _post_abb_rapid(
    robot: RobotSpec,
    prog_name: str,
    traj: RobotTrajectorySolution,
    poses: list[RobotPose],
    tool_length_mm: float,
    process_kind: str,
) -> dict[str, str]:
    ext = traj.external_axes
    lines: list[str] = [
        f"MODULE {prog_name}",
        f"  ! OpenCAM Robotics ({robot.name} / {process_kind})",
        f"  PERS tooldata tCamTool := [TRUE,[[0,0,{tool_length_mm:.2f}],[1,0,0,0]],[5,[0,0,60],[1,0,0,0],0,0,0]];",
        "  PERS wobjdata wobjCam := [FALSE,TRUE,\"\",[[0,0,0],[1,0,0,0]],[[0,0,0],[1,0,0,0]]];",
    ]
    for idx, wp in enumerate(traj.waypoints, start=1):
        x, y, z, rx, ry, rz = wp.pose_world
        q1, q2, q3, q4 = matrix_to_quaternion(euler_zyx_to_matrix(rx, ry, rz))
        cf1 = _abb_quadrant(wp.joints_deg[0])
        cf4 = _abb_quadrant(wp.joints_deg[3])
        cf6 = _abb_quadrant(wp.joints_deg[5])
        cfx = _kuka_status_from_label(wp.config_label)
        if ext.positioner_enabled and ext.track_enabled:
            e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
            e1_tok = f"{wp.e1_mm:.2f}"
            e2_tok = f"{e_tilt:.2f}"
            e3_tok = f"{wp.e2_deg:.2f}"
        elif ext.positioner_enabled:
            e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
            e1_tok = f"{e_tilt:.2f}"
            e2_tok = f"{wp.e2_deg:.2f}"
            e3_tok = "9E9"
        else:
            e1_tok = f"{wp.e1_mm:.2f}" if ext.track_enabled else "9E9"
            e2_tok = f"{wp.e2_deg:.2f}" if ext.turntable_enabled else "9E9"
            e3_tok = "9E9"
        lines.append(
            f"  CONST robtarget p{idx} := [[{x:.3f},{y:.3f},{z:.3f}],"
            f"[{q1:.6f},{q2:.6f},{q3:.6f},{q4:.6f}],"
            f"[{cf1},{cf4},{cf6},{cfx}],[{e1_tok},{e2_tok},{e3_tok},9E9,9E9,9E9]];"
        )

    lines.append("  PROC main()")
    lines.append("    ConfL \\Off;")
    for idx, (wp, pose) in enumerate(zip(traj.waypoints, poses, strict=True), start=1):
        spd = max(5, min(2000, int(round(pose.feed_mm_min / 60.0))))
        if pose.process_flag in ("ARC_ON", "SPINDLE_ON", "SPRAY_ON"):
            lines.append(f"    SetDO doProcessOn, 1; ! {pose.process_flag}")
        if pose.process_flag.startswith("DWELL:"):
            sec = float(pose.process_flag.split(":", 1)[1])
            lines.append(f"    WaitTime {sec:.2f};")
        if idx == 1 or pose.motion.upper() == "PTP":
            lines.append(f"    MoveJ p{idx}, v{spd}, fine, tCamTool \\WObj:=wobjCam;")
        else:
            lines.append(f"    MoveL p{idx}, v{spd}, z5, tCamTool \\WObj:=wobjCam;")
        if pose.process_flag in ("ARC_OFF", "SPINDLE_OFF", "SPRAY_OFF"):
            lines.append(f"    SetDO doProcessOn, 0; ! {pose.process_flag}")
    lines.extend(["  ENDPROC", "ENDMODULE"])
    return {f"{prog_name}.mod": "\n".join(lines) + "\n"}


def _post_fanuc_ls(
    robot: RobotSpec,
    prog_name: str,
    traj: RobotTrajectorySolution,
    poses: list[RobotPose],
    tool_length_mm: float,
    process_kind: str,
) -> dict[str, str]:
    ext = traj.external_axes
    mn: list[str] = [
        f"   1:  ! OpenCAM Robotics ({robot.name} / {process_kind}) ;",
        "   2:  UFRAME_NUM=1 ;",
        "   3:  UTOOL_NUM=1 ;",
    ]
    ln = 4
    pos_lines: list[str] = []
    for idx, (wp, pose) in enumerate(zip(traj.waypoints, poses, strict=True), start=1):
        x, y, z, rx, ry, rz = wp.pose_world
        spd = max(5, min(2000, int(round(pose.feed_mm_min / 60.0))))
        if pose.process_flag in ("ARC_ON", "SPINDLE_ON", "SPRAY_ON"):
            mn.append(f"  {ln:2d}:  DO[1]=ON ;")
            ln += 1
        if pose.process_flag.startswith("DWELL:"):
            sec = float(pose.process_flag.split(":", 1)[1])
            mn.append(f"  {ln:2d}:  WAIT  {sec:.2f}(sec) ;")
            ln += 1
        if idx == 1 or pose.motion.upper() == "PTP":
            mn.append(f"  {ln:2d}:J P[{idx}] 50% FINE ;")
        else:
            mn.append(f"  {ln:2d}:L P[{idx}] {spd}mm/sec CNT50 ;")
        ln += 1
        if pose.process_flag in ("ARC_OFF", "SPINDLE_OFF", "SPRAY_OFF"):
            mn.append(f"  {ln:2d}:  DO[1]=OFF ;")
            ln += 1

        cfg_f = "F" if wp.config_label.startswith("F") else "N"
        cfg_u = "U" if len(wp.config_label) > 1 and wp.config_label[1] == "U" else "D"
        ext_block = ""
        if ext.positioner_enabled and ext.track_enabled:
            e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
            ext_block = f"\n\tE1 = {wp.e1_mm:8.3f} mm, E2 = {e_tilt:8.3f} deg, E3 = {wp.e2_deg:8.3f} deg"
        elif ext.positioner_enabled:
            e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
            ext_block = f"\n\tE1 = {e_tilt:8.3f} deg, E2 = {wp.e2_deg:8.3f} deg"
        elif ext.track_enabled or ext.turntable_enabled:
            ext_block = f"\n\tE1 = {wp.e1_mm:8.3f} mm, E2 = {wp.e2_deg:8.3f} deg"
        pos_lines.append(
            f"P[{idx}]{{\n"
            f"   GP1:\n"
            f"\tUF : 1, UT : 1,\tCONFIG : '{cfg_f} {cfg_u} T, 0, 0, 0',\n"
            f"\tX = {x:9.3f}  mm,\tY = {y:9.3f}  mm,\tZ = {z:9.3f}  mm,\n"
            f"\tW = {rx:8.3f} deg,\tP = {ry:8.3f} deg,\tR = {rz:8.3f} deg{ext_block}\n"
            f"}};"
        )

    header = [
        f"/PROG  {prog_name}",
        "/ATTR",
        "OWNER = MNEDITOR;",
        f"COMMENT = \"OpenCAM {process_kind}\";",
        "PROG_SIZE = 0;",
        f"LINE_COUNT = {ln - 1};",
        "DEFAULT_GROUP = 1,*,*,*,*;",
        "/MN",
    ]
    full = header + mn + ["/POS"] + pos_lines + ["/END"]
    return {f"{prog_name}.ls": "\n".join(full) + "\n"}


def _post_yaskawa_inform(
    robot: RobotSpec,
    prog_name: str,
    traj: RobotTrajectorySolution,
    poses: list[RobotPose],
    tool_length_mm: float,
    process_kind: str,
) -> dict[str, str]:
    ext = traj.external_axes
    has_ext = ext.track_enabled or ext.turntable_enabled or ext.positioner_enabled
    n = len(traj.waypoints)
    lines: list[str] = [
        "/JOB",
        f"//NAME {prog_name}",
        "//POS",
        f"///NPOS {n},{n if has_ext else 0},0,0,0,0",
        "///TOOL 0",
        "///POSTYPE ROBOT",
        "///RECTAN",
        "///RCONF 0,0,0,0,0,0,0,0",
    ]
    for idx, wp in enumerate(traj.waypoints):
        x, y, z, rx, ry, rz = wp.pose_world
        lines.append(f"C{idx:05d}={x:.3f},{y:.3f},{z:.3f},{rx:.3f},{ry:.3f},{rz:.3f}")
    if has_ext:
        for idx, wp in enumerate(traj.waypoints):
            if ext.positioner_enabled and ext.track_enabled:
                e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
                lines.append(f"EC{idx:05d}={wp.e1_mm:.2f},{e_tilt:.2f},{wp.e2_deg:.2f}")
            elif ext.positioner_enabled:
                e_tilt = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
                lines.append(f"EC{idx:05d}={e_tilt:.2f},{wp.e2_deg:.2f}")
            else:
                lines.append(f"EC{idx:05d}={wp.e1_mm:.2f},{wp.e2_deg:.2f}")

    lines.extend(
        [
            "//INST",
            "///DATE 2026/12/30 00:00",
            f"///COMM OpenCAM {robot.name} {process_kind}",
            "///ATTR SC,RW",
            "///GROUP1 RB1",
            "NOP",
        ]
    )
    for idx, (wp, pose) in enumerate(zip(traj.waypoints, poses, strict=True)):
        spd = max(5.0, min(1500.0, pose.feed_mm_min / 60.0))
        if pose.process_flag == "ARC_ON":
            lines.append("ARCON ASF#(1)")
        elif pose.process_flag in ("SPINDLE_ON", "SPRAY_ON"):
            lines.append("DOUT OT#(1) ON")
        if pose.process_flag.startswith("DWELL:"):
            sec = float(pose.process_flag.split(":", 1)[1])
            lines.append(f"TIMER T={sec:.2f}")

        ec_tok = f" +MOVJ EC{idx:05d}" if has_ext else ""
        if idx == 0 or pose.motion.upper() == "PTP":
            lines.append(f"MOVJ C{idx:05d} VJ=50.00{ec_tok}")
        else:
            lines.append(f"MOVL C{idx:05d} V={spd:.1f}{ec_tok}")

        if pose.process_flag == "ARC_OFF":
            lines.append("ARCOF AEF#(1)")
        elif pose.process_flag in ("SPINDLE_OFF", "SPRAY_OFF"):
            lines.append("DOUT OT#(1) OFF")

    lines.append("END")
    return {f"{prog_name}.jbi": "\n".join(lines) + "\n"}


def _post_urscript(
    robot: RobotSpec,
    prog_name: str,
    traj: RobotTrajectorySolution,
    poses: list[RobotPose],
    tool_length_mm: float,
    process_kind: str,
) -> dict[str, str]:
    ext = traj.external_axes
    has_ext = ext.track_enabled or ext.turntable_enabled or ext.positioner_enabled
    fn_name = prog_name.lower()
    lines: list[str] = [
        f"# OpenCAM Robotics ({robot.name} / {process_kind})",
        f"def {fn_name}():",
        f"  set_tcp(p[0.0, 0.0, {tool_length_mm * 0.001:.5f}, 0.0, 0.0, 0.0])",
        "  set_payload(3.5)",
    ]
    if has_ext:
        if ext.positioner_enabled and ext.track_enabled:
            lines.extend(
                [
                    "  def set_ext_axes_3(track_mm, tilt_deg, rot_deg):",
                    "    write_output_float_register(0, track_mm)",
                    "    write_output_float_register(1, tilt_deg)",
                    "    write_output_float_register(2, rot_deg)",
                    "    sync()",
                    "  end",
                ]
            )
        else:
            lines.extend(
                [
                    "  def set_ext_positioner(e1_val, e2_val):",
                    "    write_output_float_register(0, e1_val)",
                    "    write_output_float_register(1, e2_val)",
                    "    sync()",
                    "  end",
                ]
            )
    for idx, (wp, pose) in enumerate(zip(traj.waypoints, poses, strict=True), start=1):
        x, y, z, rx, ry, rz = wp.pose_world
        rvx, rvy, rvz = matrix_to_rotvec(euler_zyx_to_matrix(rx, ry, rz))
        v_m_s = max(0.005, min(1.0, pose.feed_mm_min / 60000.0))
        if has_ext:
            if ext.positioner_enabled and ext.track_enabled:
                e1_t = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
                lines.append(
                    f"  set_ext_axes_3({wp.e1_mm:.3f}, {e1_t:.3f}, {wp.e2_deg:.3f})  "
                    f"# E1={wp.e1_mm:.2f} mm, E2={e1_t:.2f} deg, E3={wp.e2_deg:.2f} deg"
                )
            elif ext.positioner_enabled:
                e1_v = wp.e1_tilt_deg if wp.e1_tilt_deg is not None else 0.0
                lines.append(f"  set_ext_positioner({e1_v:.3f}, {wp.e2_deg:.3f})  # E1={e1_v:.2f} deg, E2={wp.e2_deg:.2f} deg")
            else:
                lines.append(f"  set_ext_positioner({wp.e1_mm:.3f}, {wp.e2_deg:.3f})  # E1={wp.e1_mm:.2f} mm, E2={wp.e2_deg:.2f} deg")
        if pose.process_flag in ("ARC_ON", "SPINDLE_ON", "SPRAY_ON"):
            lines.append(f"  set_standard_digital_out(0, True)  # {pose.process_flag}")
        if pose.process_flag.startswith("DWELL:"):
            sec = float(pose.process_flag.split(":", 1)[1])
            lines.append(f"  sleep({sec:.2f})")
        if idx == 1 or pose.motion.upper() == "PTP":
            q_rad = ", ".join(f"{math.radians(q):.5f}" for q in wp.joints_deg)
            lines.append(f"  movej([{q_rad}], a=1.2, v=0.8)")
        else:
            lines.append(
                f"  movel(p[{x * 0.001:.5f}, {y * 0.001:.5f}, {z * 0.001:.5f}, "
                f"{rvx:.5f}, {rvy:.5f}, {rvz:.5f}], a=0.8, v={v_m_s:.4f}, r=0.002)"
            )
        if pose.process_flag in ("ARC_OFF", "SPINDLE_OFF", "SPRAY_OFF"):
            lines.append(f"  set_standard_digital_out(0, False)  # {pose.process_flag}")
    lines.extend(["end", f"{fn_name}()"])
    return {f"{fn_name}.script": "\n".join(lines) + "\n"}


def verify_robot_program(
    code: str,
    dialect: RobotControllerDialect,
    *,
    secondary_files: Optional[dict[str, str]] = None,
    robot: Optional[RobotSpec] = None,
) -> RobotProgramVerificationReport:
    """Independent syntax, quaternion, numeric and I/O balance validator for 5 robot dialects."""
    errors: list[str] = []
    warnings: list[str] = []
    lines = code.splitlines()
    text_all = code + "\n" + "\n".join((secondary_files or {}).values())

    if re.search(r"\b(nan|inf|-inf)\b", text_all, re.IGNORECASE):
        errors.append("Non-finite numeric token (NaN/Inf) found in robot program")

    ptp_cnt = 0
    lin_cnt = 0
    io_on = 0
    io_off = 0

    if dialect == "krl":
        if not re.search(r"^\s*DEF\s+\w+\s*\(\)", code, re.MULTILINE):
            errors.append("KRL .src missing DEF <name>() header")
        if not re.search(r"^\s*END\s*$", code, re.MULTILINE):
            errors.append("KRL .src missing END footer")
        ptp_cnt = len(re.findall(r"^\s*PTP\s+", code, re.MULTILINE))
        lin_cnt = len(re.findall(r"^\s*LIN\s+", code, re.MULTILINE))
        io_on = len(re.findall(r"\$OUT\[\d+\]\s*=\s*TRUE", code))
        io_off = len(re.findall(r"\$OUT\[\d+\]\s*=\s*FALSE", code))
        if secondary_files:
            dat_code = next((v for k, v in secondary_files.items() if k.lower().endswith(".dat")), "")
            if dat_code and ("DEFDAT" not in dat_code or "ENDDAT" not in dat_code):
                errors.append("KRL .dat missing DEFDAT/ENDDAT structure")
    elif dialect == "rapid":
        if "MODULE " not in code or "ENDMODULE" not in code:
            errors.append("ABB RAPID missing MODULE/ENDMODULE")
        if "PROC main()" not in code or "ENDPROC" not in code:
            errors.append("ABB RAPID missing PROC main()/ENDPROC")
        ptp_cnt = len(re.findall(r"\bMoveJ\b", code))
        lin_cnt = len(re.findall(r"\bMoveL\b", code))
        io_on = len(re.findall(r"SetDO\s+\w+,\s*1", code))
        io_off = len(re.findall(r"SetDO\s+\w+,\s*0", code))
        # Verify unit quaternion norm on all robtargets
        for m in re.finditer(
            r"CONST\s+robtarget\s+\w+\s*:=\s*\[\[[^\]]+\],\[([-\d.]+),([-\d.]+),([-\d.]+),([-\d.]+)\]",
            code,
        ):
            qnorm = math.sqrt(sum(float(m.group(i)) ** 2 for i in range(1, 5)))
            if abs(qnorm - 1.0) > 1e-3:
                errors.append(f"ABB RAPID robtarget quaternion not normalized (norm={qnorm:.5f})")
                break
    elif dialect == "fanuc_ls":
        for sec in ("/PROG", "/ATTR", "/MN", "/POS", "/END"):
            if sec not in code:
                errors.append(f"Fanuc LS missing section {sec}")
        ptp_cnt = len(re.findall(r":J\s+P\[\d+\]", code))
        lin_cnt = len(re.findall(r":L\s+P\[\d+\]", code))
        io_on = len(re.findall(r"DO\[\d+\]=ON", code))
        io_off = len(re.findall(r"DO\[\d+\]=OFF", code))
    elif dialect == "inform":
        for sec in ("/JOB", "//NAME", "//POS", "//INST", "NOP", "END"):
            if sec not in code:
                errors.append(f"Yaskawa INFORM missing {sec}")
        ptp_cnt = len(re.findall(r"^\s*MOVJ\b", code, re.MULTILINE))
        lin_cnt = len(re.findall(r"^\s*MOVL\b", code, re.MULTILINE))
        io_on = len(re.findall(r"^\s*(ARCON|DOUT\s+OT#\(\d+\)\s+ON)", code, re.MULTILINE))
        io_off = len(re.findall(r"^\s*(ARCOF|DOUT\s+OT#\(\d+\)\s+OFF)", code, re.MULTILINE))
    elif dialect == "urscript":
        if not re.search(r"^\s*def\s+\w+\(\):", code, re.MULTILINE) or not re.search(r"^\s*end\s*$", code, re.MULTILINE):
            errors.append("URScript missing def <name>(): / end block")
        ptp_cnt = len(re.findall(r"\bmovej\(", code))
        lin_cnt = len(re.findall(r"\bmovel\(", code))
        io_on = len(re.findall(r"set_standard_digital_out\(\d+,\s*True\)", code))
        io_off = len(re.findall(r"set_standard_digital_out\(\d+,\s*False\)", code))
        if robot is not None:
            for m_j in re.finditer(r"\bmovej\(\s*\[([^\]]+)\]", code):
                parts = [p.strip() for p in m_j.group(1).split(",")]
                if len(parts) >= 6:
                    for j_i in range(6):
                        q_deg = math.degrees(float(parts[j_i]))
                        lo_l, hi_l = robot.joint_limits_deg[j_i]
                        if q_deg < float(lo_l) - 0.05 or q_deg > float(hi_l) + 0.05:
                            errors.append(
                                f"URScript movej J{j_i + 1}={q_deg:.3f} deg exceeds catalog limit "
                                f"[{float(lo_l):.1f}, {float(hi_l):.1f}] deg"
                            )
                            break

    if robot is not None and dialect == "krl":
        for m_k in re.finditer(
            r"\{\s*A1\s+([+-]?\d+(?:\.\d+)?)\s*,\s*A2\s+([+-]?\d+(?:\.\d+)?)\s*,\s*A3\s+([+-]?\d+(?:\.\d+)?)"
            r"\s*,\s*A4\s+([+-]?\d+(?:\.\d+)?)\s*,\s*A5\s+([+-]?\d+(?:\.\d+)?)\s*,\s*A6\s+([+-]?\d+(?:\.\d+)?)",
            text_all,
        ):
            for j_i in range(6):
                q_deg = float(m_k.group(j_i + 1))
                lo_l, hi_l = robot.joint_limits_deg[j_i]
                if q_deg < float(lo_l) - 0.05 or q_deg > float(hi_l) + 0.05:
                    errors.append(
                        f"KRL A{j_i + 1}={q_deg:.3f} deg exceeds catalog limit "
                        f"[{float(lo_l):.1f}, {float(hi_l):.1f}] deg"
                    )
                    break

    if ptp_cnt + lin_cnt == 0:
        errors.append("Robot program contains zero motion commands")

    io_balanced = io_on == io_off
    if not io_balanced:
        errors.append(f"Unbalanced process I/O commands: ON={io_on} vs OFF={io_off}")

    return RobotProgramVerificationReport(
        dialect=dialect,
        valid=len(errors) == 0,
        line_count=len(lines),
        ptp_moves=ptp_cnt,
        lin_moves=lin_cnt,
        process_io_balanced=io_balanced,
        errors=errors,
        warnings=warnings,
    )


def postprocess_robot_trajectory(
    robot_key: str,
    traj: RobotTrajectorySolution,
    poses: list[RobotPose],
    *,
    dialect: Optional[RobotControllerDialect] = None,
    program_name: str = "OPENCAM_ROBOT",
    tool_length_mm: float = 140.0,
    process_kind: str = "milling_6_8x",
    custom_robot: Optional[RobotSpec] = None,
) -> RobotPostOutput:
    """Postprocess solved 6-8X robot trajectory into native controller files + verify."""
    robot = custom_robot if custom_robot is not None else get_robot_spec(robot_key)
    dial: RobotControllerDialect = dialect or robot.controller
    pname = _sanitize_prog_name(program_name)

    # Enforce strict 1-to-1 correspondence between requested poses and solved IK waypoints
    # so a stale/shorter cached IK trajectory can NEVER silently drop an unreachable tail!
    if len(traj.waypoints) != len(poses) or traj.waypoint_count != len(poses):
        raise ValueError(
            f"Robot trajectory waypoint mismatch for '{robot.key}' ({dial}): "
            f"solved trajectory has {len(traj.waypoints)} waypoint(s) (waypoint_count={traj.waypoint_count}), "
            f"but {len(poses)} target pose(s) were supplied."
        )
    if traj.target_poses_digest is not None:
        actual_digest = compute_robot_poses_digest(poses)
        if traj.target_poses_digest != actual_digest:
            raise ValueError(
                f"Robot trajectory pose mismatch for '{robot.key}' ({dial}): "
                "supplied target poses do not match the poses used to solve IK trajectory."
            )

    unreachable_indices = [
        wp.index
        for wp in traj.waypoints
        if wp.config_label == "ERR" or "UNREACHABLE" in (wp.singularities or [])
    ]
    if (not traj.all_reachable) or unreachable_indices or (traj.reachable_count < traj.waypoint_count):
        raise ValueError(
            f"Cannot postprocess unreachable robot trajectory for '{robot.key}' ({dial}): "
            f"{traj.reachable_count}/{traj.waypoint_count} reachable, "
            f"unreachable waypoints={unreachable_indices[:10]}"
        )

    # RE-P0-13: Always verify solved joint angles against actual target_poses via Forward Kinematics (FK)
    # across all 5 robot postprocessors — NEVER trust target_poses_digest or cached pose_world alone!
    ext_cfg = traj.external_axes
    if traj.tool_length_mm is not None and abs(float(traj.tool_length_mm) - float(tool_length_mm)) > 1e-3:
        raise ValueError(
            f"Robot trajectory tool_length_mm mismatch for '{robot.key}' ({dial}): "
            f"IK solved with {float(traj.tool_length_mm):.3f} mm, but postprocessor received {float(tool_length_mm):.3f} mm."
        )
    fk_tool_len = float(tool_length_mm)
    for idx_chk, (wp_chk, pose_chk) in enumerate(zip(traj.waypoints, poses, strict=True)):
        if len(wp_chk.joints_deg) < 6:
            raise ValueError(
                f"Robot trajectory waypoint {idx_chk} missing 6 joint angles for FK verification."
            )
        # NEW-P0-07: Strictly verify every joint angle J1..J6 against catalog [j_min, j_max]
        # WITHOUT modulo-360 reduction before generating any of the 5 robot dialects!
        q_chk = [float(q) for q in wp_chk.joints_deg[:6]]
        for j_i, q_val in enumerate(q_chk):
            lo_lim, hi_lim = robot.joint_limits_deg[j_i]
            if (not math.isfinite(q_val)) or q_val < float(lo_lim) - 1e-3 or q_val > float(hi_lim) + 1e-3:
                raise ValueError(
                    f"Robot joint limit violation at waypoint {idx_chk} for '{robot.key}' ({dial}): "
                    f"J{j_i + 1}={q_val:.3f} deg outside catalog limits [{float(lo_lim):.1f}, {float(hi_lim):.1f}] deg."
                )
        # NEW-P0-07: Block unresolved exact wrist singularity (|J5| < 1.0 deg / J4-J6 collinearity)
        # unless singularity avoidance successfully moved the waypoint outside the singular deadband.
        j5_dist_deg = wrist_singularity_distance_deg(robot, q_chk, tool_length_mm=fk_tool_len)
        if j5_dist_deg < 1.0:
            raise ValueError(
                f"Unresolved wrist singularity at waypoint {idx_chk} for '{robot.key}' ({dial}): "
                f"|J5|/J4-J6 axis distance={j5_dist_deg:.3f} deg (< 1.0 deg threshold); cannot postprocess unsafe motion."
            )
        p_adj = pose_chk.model_copy(
            update={"rz_deg": float(pose_chk.rz_deg) + float(wp_chk.rz_adjustment_deg)}
        )
        t_exp = _workpiece_to_world_transform(
            ext_cfg, float(wp_chk.e2_deg), wp_chk.e1_tilt_deg
        ) @ pose_to_matrix(p_adj)
        exp_x, exp_y, exp_z = float(t_exp[0, 3]), float(t_exp[1, 3]), float(t_exp[2, 3])

        t_fk, _ = forward_kinematics(
            robot,
            q_chk,
            external_axes=ext_cfg,
            e1_mm=float(wp_chk.e1_mm),
            tool_length_mm=fk_tool_len,
        )
        fk_x, fk_y, fk_z = float(t_fk[0, 3]), float(t_fk[1, 3]), float(t_fk[2, 3])
        fk_pos_err = math.sqrt((fk_x - exp_x) ** 2 + (fk_y - exp_y) ** 2 + (fk_z - exp_z) ** 2)
        if fk_pos_err > 2.5:
            raise ValueError(
                f"Robot trajectory FK pose mismatch at waypoint {idx_chk}: "
                f"FK(joints) TCP ({fk_x:.2f}, {fk_y:.2f}, {fk_z:.2f}) does not match "
                f"target pose ({exp_x:.2f}, {exp_y:.2f}, {exp_z:.2f}) (err={fk_pos_err:.2f} mm)."
            )
        r_fk = t_fk[:3, :3]
        r_exp = t_exp[:3, :3]
        tr_val = float(
            r_fk[0, 0] * r_exp[0, 0]
            + r_fk[1, 0] * r_exp[1, 0]
            + r_fk[2, 0] * r_exp[2, 0]
            + r_fk[0, 1] * r_exp[0, 1]
            + r_fk[1, 1] * r_exp[1, 1]
            + r_fk[2, 1] * r_exp[2, 1]
            + r_fk[0, 2] * r_exp[0, 2]
            + r_fk[1, 2] * r_exp[1, 2]
            + r_fk[2, 2] * r_exp[2, 2]
        )
        ori_diff_deg = math.degrees(math.acos(max(-1.0, min(1.0, (tr_val - 1.0) * 0.5))))
        max_ori_tol = 18.0 if (wp_chk.damped_singularity_step or wp_chk.avoidance_applied) else 10.0
        if ori_diff_deg > max_ori_tol:
            raise ValueError(
                f"Robot trajectory FK orientation mismatch at waypoint {idx_chk} "
                f"({ori_diff_deg:.2f} deg > {max_ori_tol:.1f} deg)."
            )

    if dial == "krl":
        files = _post_kuka_krl(robot, pname, traj, poses, tool_length_mm, process_kind)
        primary_fn = f"{pname}.src"
    elif dial == "rapid":
        files = _post_abb_rapid(robot, pname, traj, poses, tool_length_mm, process_kind)
        primary_fn = f"{pname}.mod"
    elif dial == "fanuc_ls":
        files = _post_fanuc_ls(robot, pname, traj, poses, tool_length_mm, process_kind)
        primary_fn = f"{pname}.ls"
    elif dial == "inform":
        files = _post_yaskawa_inform(robot, pname, traj, poses, tool_length_mm, process_kind)
        primary_fn = f"{pname}.jbi"
    else:
        files = _post_urscript(robot, pname, traj, poses, tool_length_mm, process_kind)
        primary_fn = f"{pname.lower()}.script"

    primary_code = files[primary_fn]
    sec = {k: v for k, v in files.items() if k != primary_fn}
    ver = verify_robot_program(primary_code, dial, secondary_files=sec, robot=robot)
    return RobotPostOutput(
        dialect=dial,
        program_name=pname,
        primary_filename=primary_fn,
        primary_code=primary_code,
        files=files,
        verification=ver,
    )


__all__ = [
    "RobotPostOutput",
    "RobotProgramVerificationReport",
    "postprocess_robot_trajectory",
    "verify_robot_program",
]
