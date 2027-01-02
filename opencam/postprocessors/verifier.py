"""Independent CNC G-code parser, syntax checker, and axis-limit verifier."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from opencam.models.machines import MachineProfile

_WORD_RE = re.compile(r"([A-Z])([+-]?\d+(?:\.\d*)?|\.\d+)")

ReleaseGateStatus = Literal["PASS", "FAIL", "NOT_VERIFIED", "UNSUPPORTED", "INCOMPLETE"]


_GATE_PRIORITY: dict[str, int] = {
    "PASS": 0,
    "NOT_VERIFIED": 1,
    "INCOMPLETE": 2,
    "UNSUPPORTED": 3,
    "FAIL": 4,
}


def evaluate_release_gate(
    *,
    syntax_valid: bool = True,
    syntax_errors: Optional[list[str]] = None,
    iso_valid: bool = True,
    iso_errors: Optional[list[str]] = None,
    simulation_run: bool = False,
    collision_free: bool = True,
    collision_messages: Optional[list[str]] = None,
    gouge_free: bool = True,
    gouge_count: int = 0,
    max_gouge_mm: float = 0.0,
    fixture_collision_free: bool = True,
    fixture_collision_messages: Optional[list[str]] = None,
    fixture_verified: bool = True,
    unsupported_reasons: Optional[list[str]] = None,
    incomplete_reasons: Optional[list[str]] = None,
    extra_fail_reasons: Optional[list[str]] = None,
    upstream_gate: Optional[ReleaseGateStatus] = None,
    upstream_reasons: Optional[list[str]] = None,
) -> tuple[ReleaseGateStatus, list[str]]:
    """Unified machine-checkable NC program release gate evaluator.

    Strictly monotonic: an upstream negative status (`FAIL`, `UNSUPPORTED`, `INCOMPLETE`,
    `NOT_VERIFIED`) can never be upgraded back to `PASS` by a downstream stage.
    """
    fail_reasons: list[str] = []
    if not syntax_valid:
        fail_reasons.extend(syntax_errors or ["GCODE_SYNTAX_INVALID"])
    if not iso_valid:
        fail_reasons.extend(iso_errors or ["ISO6983_VERIFICATION_FAILED"])
    if not collision_free:
        fail_reasons.extend(collision_messages or ["SIMULATION_COLLISION_DETECTED"])
    if not gouge_free or gouge_count > 0:
        fail_reasons.append(
            f"GOUGE_DETECTED: {gouge_count} gouged vertex/pose(s), max_gouge={max_gouge_mm:.4f} mm"
        )
    if not fixture_collision_free:
        fail_reasons.extend(fixture_collision_messages or ["FIXTURE_COLLISION_DETECTED"])
    if extra_fail_reasons:
        fail_reasons.extend(extra_fail_reasons)

    not_verified_reasons: list[str] = []
    if not simulation_run:
        not_verified_reasons.append("SIMULATION_NOT_EXECUTED")
    if not fixture_verified:
        not_verified_reasons.append("FIXTURE_VERIFICATION_MISSING_OR_STALE")

    if fail_reasons:
        local_gate: ReleaseGateStatus = "FAIL"
        local_reasons = list(fail_reasons)
    elif unsupported_reasons:
        local_gate = "UNSUPPORTED"
        local_reasons = list(unsupported_reasons)
    elif incomplete_reasons:
        local_gate = "INCOMPLETE"
        local_reasons = list(incomplete_reasons)
    elif not_verified_reasons:
        local_gate = "NOT_VERIFIED"
        local_reasons = list(not_verified_reasons)
    else:
        local_gate = "PASS"
        local_reasons = []

    if upstream_gate is not None and upstream_gate in _GATE_PRIORITY and upstream_gate != "PASS":
        up_msgs = list(upstream_reasons or [])
        if not up_msgs:
            up_msgs = [f"UPSTREAM_STATUS_{upstream_gate}"]
        if _GATE_PRIORITY[upstream_gate] > _GATE_PRIORITY[local_gate]:
            merged = list(dict.fromkeys([*up_msgs, *local_reasons]))
            return upstream_gate, merged
        if _GATE_PRIORITY[upstream_gate] == _GATE_PRIORITY[local_gate]:
            merged = list(dict.fromkeys([*local_reasons, *up_msgs]))
            return local_gate, merged
        # local_gate is strictly more severe than upstream_gate -> keep local_gate + preserve context
        merged = list(dict.fromkeys([*local_reasons, *up_msgs]))
        return local_gate, merged

    return local_gate, local_reasons


class GCodeIssue(BaseModel):
    severity: str  # error | warning
    line: int
    code: str
    message: str


class GCodeVerificationReport(BaseModel):
    valid: bool
    dialect: str
    line_count: int
    tool_changes: int
    cycles_detected: list[str] = Field(default_factory=list)
    x_range: tuple[float, float] = (0.0, 0.0)
    z_range: tuple[float, float] = (0.0, 0.0)
    polar_balanced: bool = True
    rtcp_balanced: bool = True
    tilted_plane_balanced: bool = True
    hsm_balanced: bool = True
    tnrc_balanced: bool = True
    tool_length_balanced: bool = True
    coolant_balanced: bool = True
    has_safety_header: bool = True
    has_safe_retract: bool = False
    has_program_end: bool = False
    max_rotary_step_deg: float = 0.0
    rotary_jumps: int = 0
    arcs_count: int = 0
    sync_codes: list[int] = Field(default_factory=list)
    issues: list[GCodeIssue] = Field(default_factory=list)


def extract_expected_tap_specs(setup_tp: Any) -> list[dict[str, float]]:
    """Extract ordered expected rigid-tapping (pitch, rpm) specs from a SetupToolpath."""
    specs: list[dict[str, float]] = []
    if setup_tp is None:
        return specs
    modal_rpm = 0.0
    for op in getattr(setup_tp, "operations", []) or []:
        for b in getattr(op, "blocks", []) or []:
            motion = getattr(b, "motion", None)
            m_val = getattr(motion, "value", str(motion)).lower() if motion is not None else ""
            if m_val == "spindle":
                smode = getattr(b, "spindle_mode", None)
                sm_val = getattr(smode, "value", str(smode)).lower() if smode is not None else ""
                if sm_val == "stop":
                    modal_rpm = 0.0
                elif sm_val in {"rpm", "live"} and getattr(b, "spindle_speed", None):
                    modal_rpm = float(b.spindle_speed)
            elif m_val == "tap_cycle" and getattr(b, "tap_cycle", None) is not None:
                tc = b.tap_cycle
                exp_rpm = float(tc.rpm) if (tc.rpm and float(tc.rpm) > 0.0) else (modal_rpm if modal_rpm > 0.0 else 400.0)
                modal_rpm = exp_rpm
                specs.append(
                    {
                        "pitch": float(tc.pitch),
                        "rpm": float(int(round(exp_rpm))),
                    }
                )
    return specs


def _verify_heidenhain(
    gcode: str,
    machine: Optional[MachineProfile] = None,
    expected_tap_specs: Optional[list[dict[str, float]]] = None,
) -> GCodeVerificationReport:
    """Verify Heidenhain TNC 640 / iTNC 530 Klartext syntax, modal balance, and safety."""
    lines = [ln.strip() for ln in gcode.splitlines() if ln.strip()]
    issues: list[GCodeIssue] = []
    cycles: set[str] = set()

    begin_pgm: Optional[str] = None
    end_pgm: Optional[str] = None
    tilted_active = False
    rtcp_active = False
    hsm_active = False
    cycl32_open = False
    tnrc_active = False
    coolant_on = False
    has_safe_retract = False
    has_m30 = False
    tool_changes = 0
    arcs_count = 0
    xs: list[float] = []
    zs: list[float] = []
    cur_spindle_rpm = 0.0
    in_cycl207 = False
    cycl207_pitch: Optional[float] = None
    tap_idx = 0

    coord_re = re.compile(r"\b([XYZ])([+-]?\d+(?:\.\d*)?|\.\d+)")
    feed_re = re.compile(r"\bF([+-]?\d+(?:\.\d*)?|\.\d+)")
    s_re = re.compile(r"\bS([+-]?\d+(?:\.\d*)?|\.\d+)")
    q239_re = re.compile(r"\bQ239\s*=\s*([+-]?\d+(?:\.\d*)?|\.\d+)")

    for idx, raw in enumerate(lines, start=1):
        # Strip optional leading block number (e.g. "12 L X+10 Y+0")
        body = re.sub(r"^\d+\s+", "", raw).strip()
        if idx == 1 and not re.match(r"BEGIN\s+PGM\s+\S+", body.upper()):
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=idx,
                    code="BEGIN_PGM_NOT_FIRST",
                    message="Heidenhain Klartext program must start with BEGIN PGM on the first line",
                )
            )
        if not body or body.startswith(";"):
            continue
        code = body.split(";", 1)[0].strip()
        if not code:
            continue
        upper = code.upper()

        if re.search(r"\b(?:NAN|INF)\b", upper):
            issues.append(GCodeIssue(severity="error", line=idx, code="NAN_VALUE", message="NaN/Inf detected in Klartext block"))

        m_beg = re.match(r"BEGIN\s+PGM\s+(\S+)", upper)
        if m_beg:
            begin_pgm = m_beg.group(1)
            continue
        m_end = re.match(r"END\s+PGM\s+(\S+)", upper)
        if m_end:
            end_pgm = m_end.group(1)
            continue
        if upper.startswith("BLK FORM"):
            continue
        if upper.startswith("TOOL CALL"):
            if re.match(r"^TOOL\s+CALL\s+\d+", upper):
                tool_changes += 1
            sm = s_re.search(upper)
            if sm:
                cur_spindle_rpm = float(sm.group(1))
            continue

        if "PLANE SPATIAL" in upper:
            tilted_active = True
            cycles.add("PLANE")
        elif "PLANE RESET" in upper:
            tilted_active = False

        if "FUNCTION TCPM" in upper:
            rtcp_active = True
            cycles.add("TCPM")
        elif "FUNCTION RESET TCPM" in upper or re.search(r"\bM129\b", upper):
            rtcp_active = False

        if re.search(r"\bM120\b", upper):
            hsm_active = True
            cycles.add("M120")
        elif re.search(r"\bM121\b", upper):
            hsm_active = False

        if "CYCL DEF 32.1" in upper:
            cycles.add("CYCL32")
            if re.search(r"\bT\d", upper):
                cycl32_open = True
            else:
                cycl32_open = False
        elif "CYCL DEF 200" in upper:
            cycles.add("CYCL200")
            in_cycl207 = False
        elif "CYCL DEF 207" in upper:
            cycles.add("CYCL207")
            in_cycl207 = True
            cycl207_pitch = None
        if in_cycl207:
            qm = q239_re.search(upper)
            if qm:
                cycl207_pitch = abs(float(qm.group(1)))
            if "CYCL CALL" in upper:
                if cur_spindle_rpm <= 0.0:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="HEIDENHAIN_TAP_ZERO_RPM",
                            message="Heidenhain CYCL DEF 207 rigid tapping executed without positive TOOL CALL S RPM",
                        )
                    )
                if cycl207_pitch is None or cycl207_pitch <= 1e-6:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="HEIDENHAIN_TAP_INVALID_PITCH",
                            message="Heidenhain CYCL DEF 207 rigid tapping missing positive Q239 pitch",
                        )
                    )
                elif expected_tap_specs and tap_idx < len(expected_tap_specs):
                    exp = expected_tap_specs[tap_idx]
                    exp_rpm = float(exp.get("rpm", 0.0))
                    exp_pitch = float(exp.get("pitch", 0.0))
                    if exp_rpm > 0.0 and abs(cur_spindle_rpm - exp_rpm) > 1.5:
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_RPM_MISMATCH",
                                message=f"Heidenhain tapping active S={cur_spindle_rpm:.1f} != expected S={exp_rpm:.1f}",
                            )
                        )
                    if exp_pitch > 0.0 and abs(cycl207_pitch - exp_pitch) > max(0.015, 0.01 * exp_pitch):
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_FEED_RPM_MISMATCH",
                                message=f"Heidenhain tapping Q239={cycl207_pitch:.4f} != expected pitch {exp_pitch:.4f}",
                            )
                        )
                tap_idx += 1
                in_cycl207 = False

        if re.search(r"\bM9[12]\b", upper):
            has_safe_retract = True
        if re.search(r"\bM30\b|\bM0?2\b", upper):
            has_m30 = True
        if re.search(r"\bM0?8\b", upper):
            coolant_on = True
        if re.search(r"\bM0?9\b", upper):
            coolant_on = False

        if re.search(r"\b(?:RL|RR)\b", upper):
            tnrc_active = True
        elif re.search(r"\bR0\b", upper):
            tnrc_active = False

        if re.match(r"^(?:CR|C)\s+", upper):
            arcs_count += 1

        for fm in feed_re.finditer(upper):
            fval = float(fm.group(1))
            if fval <= 0.0:
                issues.append(GCodeIssue(severity="error", line=idx, code="ZERO_FEED", message="Zero or negative feedrate F"))

        if not re.search(r"\bM9[12]\b", upper):
            for axis, val_s in coord_re.findall(upper):
                val = float(val_s)
                if axis == "X":
                    xs.append(val)
                    if machine and (val < machine.axis_limits.x_min - 1.0 or val > machine.axis_limits.x_max + 1.0):
                        issues.append(GCodeIssue(severity="warning", line=idx, code="X_LIMIT", message=f"X={val} outside axis limits"))
                elif axis == "Z":
                    zs.append(val)
                    if machine and (val < machine.axis_limits.z_min - 1.0 or val > machine.axis_limits.z_max + 1.0):
                        issues.append(GCodeIssue(severity="warning", line=idx, code="Z_LIMIT", message=f"Z={val} outside axis limits"))

    if begin_pgm is None or end_pgm is None:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="MISSING_PGM_BOUNDS", message="Heidenhain program must contain BEGIN PGM and END PGM"))
    elif begin_pgm != end_pgm:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="MISMATCH_PGM_NAME", message=f"BEGIN PGM '{begin_pgm}' does not match END PGM '{end_pgm}'"))
    if not has_m30 and end_pgm is None:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="NO_M30", message="Missing M30/END PGM program end"))
    if tilted_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="TILTED_PLANE_UNBALANCED", message="PLANE SPATIAL not cancelled with PLANE RESET"))
    if rtcp_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="RTCP_UNBALANCED", message="FUNCTION TCPM not cancelled with FUNCTION RESET TCPM / M129"))
    if hsm_active or cycl32_open:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="HSM_SMOOTHING_UNBALANCED", message="M120 / CYCL DEF 32 not cancelled before END PGM"))
    if tnrc_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="TNRC_UNBALANCED", message="Cutter compensation RL/RR not cancelled with R0"))
    if coolant_on:
        issues.append(GCodeIssue(severity="warning", line=len(lines), code="COOLANT_LEFT_ON", message="Coolant M8 not closed with M9"))

    has_errors = any(i.severity == "error" for i in issues)
    return GCodeVerificationReport(
        valid=not has_errors,
        dialect="heidenhain",
        line_count=len(lines),
        tool_changes=tool_changes,
        cycles_detected=sorted(cycles),
        x_range=(round(min(xs), 3), round(max(xs), 3)) if xs else (0.0, 0.0),
        z_range=(round(min(zs), 3), round(max(zs), 3)) if zs else (0.0, 0.0),
        polar_balanced=True,
        rtcp_balanced=not rtcp_active,
        tilted_plane_balanced=not tilted_active,
        hsm_balanced=not (hsm_active or cycl32_open),
        tnrc_balanced=not tnrc_active,
        coolant_balanced=not coolant_on,
        has_safe_retract=has_safe_retract,
        has_program_end=has_m30 or (end_pgm is not None),
        arcs_count=arcs_count,
        sync_codes=[],
        issues=issues,
    )


def verify_gcode(
    gcode: str,
    dialect: str = "haas",
    machine: Optional[MachineProfile] = None,
    expected_tap_specs: Optional[list[dict[str, float]]] = None,
) -> GCodeVerificationReport:
    """Verify generated G-code syntax, modal balance, 5-axis RTCP/tilted-plane & multi-channel sync."""
    if dialect.lower().strip() == "heidenhain":
        return _verify_heidenhain(gcode, machine=machine, expected_tap_specs=expected_tap_specs)

    lines = [ln.strip() for ln in gcode.splitlines() if ln.strip()]
    issues: list[GCodeIssue] = []
    cycles: set[str] = set()
    sync_codes: list[int] = []

    polar_depth = 0
    rtcp_active = False
    tilted_active = False
    hsm_active = False
    tnrc_active = False
    tool_length_active = False
    coolant_on = False
    has_safe_retract = False
    has_m30 = False
    tool_changes = 0
    arcs_count = 0
    xs: list[float] = []
    zs: list[float] = []
    is_sinumerik = dialect.lower() == "sinumerik"
    is_okuma = dialect.lower() == "okuma"
    is_brother = dialect.lower() == "brother"
    is_syntec = dialect.lower() == "syntec"
    is_baltsystem = dialect.lower() == "baltsystem"
    is_lathe_dialect = (machine is None) or (machine.diameter_programming)
    diamon_active = False
    plane_g = 18 if is_lathe_dialect else 17
    modal_motion_g: Optional[int] = None
    incremental_mode = False
    cur_x = 0.0
    cur_y = 0.0
    cur_z = 0.0
    drill_cycle_open = False
    in_transmit = False
    seen_n_labels: set[int] = set()
    okuma_lap_refs: list[tuple[int, int]] = []
    pq_cycle_refs: list[tuple[int, int, int]] = []
    modal_spindle_rpm: float = 0.0
    modal_feed_mode: str = "G95" if is_lathe_dialect else "G94"
    modal_f: Optional[float] = None
    tap_cycle_idx: int = 0
    active_tap_cycle: Optional[int] = None
    active_tap_first_pitch: Optional[float] = None
    active_tap_expected: Optional[dict[str, float]] = None
    comment_hint_pitch: Optional[float] = None
    comment_hint_rpm: Optional[float] = None
    spindle_stopped = False
    active_tool_num: Optional[int] = None
    pending_tool_num: Optional[int] = None
    pending_tool_line: Optional[int] = None
    pending_tool_suspect = False
    seen_n_label_lines: dict[int, int] = {}
    prev_rotary: dict[str, float] = {}
    max_rotary_step_deg = 0.0
    tilted_pose_sig = "BASE"
    seen_drill_poses: dict[tuple[str, float, float, float], int] = {}
    current_tool_sig = "T0"
    rotary_jumps = 0
    header_head = "\n".join(lines[:25]).upper()
    has_plane_hdr = bool(re.search(r"\bG1[789]\b", header_head))
    has_units_hdr = bool(re.search(r"\bG(21|71)\b", header_head))
    has_cancel_hdr = bool(re.search(r"\bG40\b", header_head)) and (
        is_sinumerik or bool(re.search(r"\bG80\b", header_head))
    )
    has_safety_header = has_plane_hdr and has_units_hdr and (
        has_cancel_hdr if not is_sinumerik else bool(re.search(r"\bG90\b", header_head))
    )

    for idx, raw in enumerate(lines, start=1):
        if raw.startswith("%"):
            continue
        # Inspect comments for explicit tapping pitch/rpm annotations before stripping
        comment_chunks = re.findall(r"\(([^)]*)\)", raw)
        if ";" in raw:
            comment_chunks.append(raw.split(";", 1)[1])
        for c_txt in comment_chunks:
            m_cp = re.search(r"\bPITCH\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", c_txt, re.IGNORECASE)
            if m_cp:
                comment_hint_pitch = float(m_cp.group(1))
            else:
                m_th = re.search(r"\bM\d+\s*[xX]\s*([0-9]+(?:\.[0-9]+)?)", c_txt)
                if m_th:
                    comment_hint_pitch = float(m_th.group(1))
            m_cr = re.search(r"\bTAP[_\s]*RPM\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", c_txt, re.IGNORECASE)
            if m_cr:
                comment_hint_rpm = float(m_cr.group(1))
        if raw.startswith(";"):
            continue
        # Strip parenthesized comments and trailing semicolon comments
        code = re.sub(r"\([^)]*\)", "", raw).split(";", 1)[0].strip()
        if not code:
            continue

        if "NAN" in code.upper() or "INF" in code.upper():
            issues.append(GCodeIssue(severity="error", line=idx, code="NAN_VALUE", message="NaN/Inf detected in NC block"))

        m_n_lbl = re.match(r"^N(\d+)\b", code)
        if m_n_lbl:
            n_val = int(m_n_lbl.group(1))
            if n_val in seen_n_labels:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="DUPLICATE_N_LABEL",
                        message=f"Duplicate sequence label N{n_val} (conflicts with cycle/jump target)",
                    )
                )
            seen_n_labels.add(n_val)
            seen_n_label_lines.setdefault(n_val, idx)

        if is_okuma:
            m_g85 = re.search(r"\bG85\b.*\bN(\d+)\b", code)
            if m_g85:
                okuma_lap_refs.append((idx, int(m_g85.group(1))))

        if "DIAMON" in code:
            diamon_active = True
        if "DIAMOF" in code:
            diamon_active = False
        if "TRANSMIT" in code:
            polar_depth += 1
            in_transmit = True
            cycles.add("TRANSMIT")
        if "TRAORI" in code:
            rtcp_active = True
            cycles.add("TRAORI")
        if "TRAFOOF" in code:
            if rtcp_active:
                rtcp_active = False
            else:
                polar_depth -= 1
                in_transmit = False
        if "CYCLE800()" in raw:
            tilted_active = False
        elif "CYCLE800(" in raw:
            tilted_active = True
            cycles.add("CYCLE800")
        if "CYCLE832()" in raw:
            hsm_active = False
        elif "CYCLE832(" in raw:
            hsm_active = True
            cycles.add("CYCLE832")
        if "G05.1" in code:
            if re.search(r"Q1\b", code):
                hsm_active = True
                cycles.add("G05.1")
            elif re.search(r"Q0\b", code):
                hsm_active = False
        elif re.search(r"\bG05\s+P([0-9]+)", code):
            m_g05 = re.search(r"\bG05\s+P([0-9]+)", code)
            if m_g05 and int(m_g05.group(1)) > 0:
                hsm_active = True
                cycles.add("G05")
            else:
                hsm_active = False
        if re.search(r"\bG187\b", code):
            if re.search(r"\b[PE]\d", code):
                hsm_active = True
                cycles.add("G187")
            else:
                hsm_active = False
        if "CYCLE83" in code:
            cycles.add("CYCLE83")
            if re.search(r"\bF[+-]?\d", code):
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="CYCLE83_INLINE_FEED",
                        message="Sinumerik CYCLE83 cannot have F word on the same line",
                    )
                )
            if plane_g != 17:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="CYCLE83_WRONG_PLANE",
                        message=f"Sinumerik CYCLE83 requires G17 plane (active G{plane_g})",
                    )
                )
            c83_m = re.search(r"CYCLE83\(([^)]*)\)", raw)
            if c83_m:
                args = [a.strip() for a in c83_m.group(1).split(",")]
                if len(args) >= 6 and args[3] and args[5]:
                    try:
                        dp_v = float(args[3])
                        fdep_v = float(args[5])
                        if dp_v < 0.0 and fdep_v > 0.0:
                            issues.append(
                                GCodeIssue(
                                    severity="error",
                                    line=idx,
                                    code="CYCLE83_POSITIVE_FDEP",
                                    message=f"Sinumerik CYCLE83 FDEP={fdep_v} must be negative when DP={dp_v}",
                                )
                            )
                    except ValueError:
                        pass
        if "CYCLE84" in code:
            cycles.add("CYCLE84")
            if spindle_stopped:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="SPINDLE_STOPPED_DURING_CUT",
                        message="Sinumerik CYCLE84 rigid tapping executed while spindle is stopped (M05)",
                    )
                )
            if modal_feed_mode == "G93":
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_INVERSE_TIME_MODE",
                        message="Sinumerik CYCLE84 rigid tapping executed while G93 inverse-time feed mode is active",
                    )
                )
            c84_m = re.search(r"CYCLE84\(([^)]*)\)", raw)
            if c84_m:
                c84_args = [a.strip() for a in c84_m.group(1).split(",")]
                c84_pitch: Optional[float] = None
                c84_sst: Optional[float] = None
                c84_sst1: Optional[float] = None
                if len(c84_args) > 8 and c84_args[8]:
                    try:
                        c84_pitch = abs(float(c84_args[8]))
                    except ValueError:
                        c84_pitch = None
                if len(c84_args) > 10 and c84_args[10]:
                    try:
                        c84_sst = float(c84_args[10])
                    except ValueError:
                        c84_sst = None
                if len(c84_args) > 11 and c84_args[11]:
                    try:
                        c84_sst1 = float(c84_args[11])
                    except ValueError:
                        c84_sst1 = None
                if c84_sst is None or c84_sst <= 0.0 or (c84_sst1 is not None and c84_sst1 <= 0.0):
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="CYCLE84_ZERO_RPM",
                            message=f"Sinumerik CYCLE84 tapping spindle RPM must be > 0 (got SST={c84_sst}, SST1={c84_sst1})",
                        )
                    )
                if c84_pitch is not None and c84_pitch <= 1e-6:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="CYCLE84_INVALID_PITCH",
                            message=f"Sinumerik CYCLE84 tapping pitch must be > 0 (got PIT={c84_pitch})",
                        )
                    )
                if expected_tap_specs and tap_cycle_idx < len(expected_tap_specs):
                    exp = expected_tap_specs[tap_cycle_idx]
                    exp_rpm = float(exp.get("rpm", 0.0))
                    exp_pitch = float(exp.get("pitch", 0.0))
                    if exp_rpm > 0.0 and c84_sst is not None and abs(c84_sst - exp_rpm) > 1.5:
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_RPM_MISMATCH",
                                message=f"Sinumerik CYCLE84 SST={c84_sst:.1f} != expected tapping RPM={exp_rpm:.1f}",
                            )
                        )
                    if exp_pitch > 0.0 and c84_pitch is not None and abs(c84_pitch - exp_pitch) > max(0.015, 0.01 * exp_pitch):
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_FEED_RPM_MISMATCH",
                                message=f"Sinumerik CYCLE84 PIT={c84_pitch:.4f} != expected pitch {exp_pitch:.4f}",
                            )
                        )
                if c84_sst is not None and c84_sst > 0.0:
                    modal_spindle_rpm = c84_sst
                tap_cycle_idx += 1
        for cyc_tok in ("CYCLE81", "CYCLE82", "CYCLE85", "CYCLE95"):
            if cyc_tok in code:
                cycles.add(cyc_tok)
        if "CYCLE97" in code:
            cycles.add("CYCLE97")
        if not (is_sinumerik or is_baltsystem):
            m_pq = re.search(r"\bG7[012]\b[^\n]*?\bP(\d+)\b[^\n]*?\bQ(\d+)\b", code)
            if m_pq:
                pq_cycle_refs.append((idx, int(m_pq.group(1)), int(m_pq.group(2))))
        if "COUPON" in raw:
            cycles.add("COUPON")
        if "COUPOF" in raw:
            cycles.add("COUPOF")
        waitm = re.search(r"WAITM\((\d+)", raw)
        if waitm:
            cycles.add("WAITM")
            sync_codes.append(int(waitm.group(1)))
        if re.search(r'\bT="', code) or re.search(r"\bT\d{1,2}\.\d{1,2}\b", code) or re.search(r"\bT\d{2,6}\b", code) or (
            re.search(r"\bT\d\b", code) and re.search(r"\bM0?6\b", code)
        ):
            tool_changes += 1
            comment_hint_pitch = None
            comment_hint_rpm = None
            active_tap_cycle = None
            active_tap_first_pitch = None
            active_tap_expected = None
            if modal_feed_mode == "G93":
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="G93_UNBALANCED_NO_G94",
                        message="G93 inverse-time feed mode was not cancelled with G94 before tool change",
                    )
                )

        # Skip machine-coordinate retracts (SUPA, G28, G53) for WCS axis checks
        is_supa = "SUPA" in code or "G28" in code or "G53" in code
        if is_supa:
            has_safe_retract = True
            if "G53" in code and is_lathe_dialect and re.search(r"\bX[+-]?\d", code) and re.search(r"\bZ[+-]?\d", code):
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="G53_DOGLEG_RETRACT",
                        message="Simultaneous X and Z in lathe G53 retract (dogleg hazard); retract X and Z separately",
                    )
                )

        if in_transmit and diamon_active and re.search(r"\bX[+-]?\d", code) and not is_supa:
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=idx,
                    code="TRANSMIT_WITHOUT_DIAMOF",
                    message="Sinumerik TRANSMIT motion with DIAMON active halves radial X (emit DIAMOF after TRANSMIT)",
                )
            )

        arc_g_explicit = False
        line_x_val: Optional[float] = None
        line_y_val: Optional[float] = None
        line_z_val: Optional[float] = None
        line_r_val: Optional[float] = None
        line_f_val: Optional[float] = None
        line_s_val: Optional[float] = None
        line_i_val: Optional[float] = None
        line_t_val: Optional[int] = None
        line_h_val: Optional[int] = None
        line_d_val: Optional[int] = None
        line_m_vals: set[int] = set()
        line_has_canned = False
        line_has_rotary = False
        line_g_vals: set[int] = set()
        line_is_css_or_clamp = False
        if is_sinumerik:
            m_sin_s = re.search(r"\bS\s*=\s*([+-]?\d+(?:\.\d*)?|\.\d+)", code)
            if m_sin_s:
                line_s_val = float(m_sin_s.group(1))
        for letter, val_str in _WORD_RE.findall(code):
            val = float(val_str)
            if letter == "G":
                g_int = int(round(val))
                if abs(val - g_int) < 1e-3:
                    line_g_vals.add(g_int)
                if g_int in {50, 92, 96} and abs(val - g_int) < 1e-3:
                    line_is_css_or_clamp = True
                if abs(val - 93.0) < 1e-3:
                    modal_feed_mode = "G93"
                elif abs(val - 94.0) < 1e-3:
                    modal_feed_mode = "G94"
                elif abs(val - 95.0) < 1e-3:
                    modal_feed_mode = "G95"
                elif is_lathe_dialect and abs(val - 98.0) < 1e-3:
                    modal_feed_mode = "G94"
                elif is_lathe_dialect and abs(val - 99.0) < 1e-3:
                    modal_feed_mode = "G95"
                if abs(val - 17.0) < 1e-3:
                    plane_g = 17
                elif abs(val - 18.0) < 1e-3:
                    plane_g = 18
                elif abs(val - 19.0) < 1e-3:
                    plane_g = 19
                elif abs(val - 90.0) < 1e-3:
                    incremental_mode = False
                elif abs(val - 91.0) < 1e-3:
                    incremental_mode = True
                if abs(val - 0.0) < 1e-3 or abs(val - 1.0) < 1e-3 or val in {32.0, 33.0, 80.0, 81.0, 83.0, 84.0}:
                    modal_motion_g = int(round(val))
                elif abs(val - 2.0) < 1e-3 or abs(val - 3.0) < 1e-3:
                    modal_motion_g = int(round(val))
                    arc_g_explicit = True
                    arcs_count += 1
                if val in {74.0, 81.0, 82.0, 83.0, 84.0, 85.0, 86.0, 87.0, 88.0, 89.0}:
                    line_has_canned = True
                if abs(val - 41.0) < 1e-3 or abs(val - 42.0) < 1e-3:
                    tnrc_active = True
                    cycles.add(f"G{int(round(val))}")
                elif abs(val - 40.0) < 1e-3:
                    tnrc_active = False
                if abs(val - 112.0) < 1e-3 or abs(val - 12.1) < 1e-3 or (is_okuma and abs(val - 137.0) < 1e-3):
                    polar_depth += 1
                    cycles.add(f"G{val:g}")
                elif abs(val - 113.0) < 1e-3 or abs(val - 13.1) < 1e-3 or (is_okuma and abs(val - 136.0) < 1e-3):
                    polar_depth -= 1
                elif abs(val - 43.4) < 1e-3 or abs(val - 234.0) < 1e-3 or (is_okuma and abs(val - 169.0) < 1e-3):
                    rtcp_active = True
                    tool_length_active = True
                    cycles.add(f"G{val:g}")
                elif abs(val - 43.0) < 1e-3 or abs(val - 43.5) < 1e-3:
                    tool_length_active = True
                elif abs(val - 49.0) < 1e-3 or (is_okuma and abs(val - 170.0) < 1e-3):
                    rtcp_active = False
                    tool_length_active = False
                elif is_okuma and abs(val - 131.0) < 1e-3:
                    hsm_active = True
                    cycles.add("G131")
                elif is_okuma and abs(val - 130.0) < 1e-3:
                    hsm_active = False
                elif is_okuma and abs(val - 85.0) < 1e-3:
                    cycles.add("G85")
                elif abs(val - 68.2) < 1e-3:
                    tilted_active = True
                    cycles.add("G68.2")
                elif abs(val - 53.1) < 1e-3:
                    cycles.add("G53.1")
                elif abs(val - 69.0) < 1e-3:
                    tilted_active = False
                elif abs(val - 114.1) < 1e-3:
                    cycles.add("G114.1")
                elif abs(val - 80.0) < 1e-3:
                    drill_cycle_open = False
                elif is_brother and abs(val - 100.0) < 1e-3:
                    cycles.add("G100")
                elif is_brother and val in {77.0, 78.0}:
                    drill_cycle_open = True
                    cycles.add(f"G{int(val)}")
                    if not re.search(r"\bI[+-]?\d", code) or not re.search(r"\bZ[+-]?\d", code):
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="BROTHER_TAP_MISSING_PITCH",
                                message=f"Brother G{int(val)} sync tapping requires Z depth and I pitch words",
                            )
                        )
                elif val in {81.0, 82.0, 83.0, 84.0, 85.0, 74.0}:
                    drill_cycle_open = True
                    cycles.add(f"G{int(val)}")
                elif val == 71.0:
                    # On Sinumerik 840D and Balt-System NC-210/310, G71 means metric units (mm), NOT rough turning!
                    if not (is_sinumerik or is_baltsystem):
                        cycles.add("G71")
                elif val == 72.0:
                    cycles.add("G72")
                elif val in {32.0, 33.0, 70.0, 76.0}:
                    cycles.add(f"G{int(val)}")
            elif letter == "M":
                mi = int(round(val))
                if abs(val - mi) < 1e-3:
                    line_m_vals.add(mi)
                if mi == 8:
                    coolant_on = True
                elif mi == 9:
                    coolant_on = False
                elif mi in {2, 30}:
                    has_m30 = True
                    active_tap_cycle = None
                    active_tap_first_pitch = None
                    active_tap_expected = None
                    if modal_feed_mode == "G93":
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="G93_UNBALANCED_NO_G94",
                                message="G93 inverse-time feed mode was left active at program end without G94 cancel",
                            )
                        )
                elif mi == 199:
                    cycles.add("M199")
                elif 200 <= mi <= 399:
                    cycles.add("M_SYNC")
                    sync_codes.append(mi - 200)
            elif letter == "T":
                line_t_val = int(round(val))
            elif letter == "H":
                line_h_val = int(round(val))
            elif letter == "D":
                line_d_val = int(round(val))
            elif letter in {"A", "B", "C"}:
                line_has_rotary = True
            elif letter == "S":
                line_s_val = val
            elif letter == "I":
                line_i_val = val
            elif letter == "F":
                line_f_val = val
                if val <= 0.0:
                    issues.append(GCodeIssue(severity="error", line=idx, code="ZERO_FEED", message="Zero or negative feedrate F"))
                else:
                    modal_f = val
            elif letter == "X" and not is_supa:
                xs.append(val)
                if machine and not machine.diameter_programming:
                    if val < machine.axis_limits.x_min - 1.0 or val > machine.axis_limits.x_max + 1.0:
                        issues.append(GCodeIssue(severity="warning", line=idx, code="X_LIMIT", message=f"X={val} outside axis limits"))
                elif machine and machine.diameter_programming:
                    rad = val / 2.0
                    if rad < machine.axis_limits.x_min - 1.0 or rad > machine.axis_limits.x_max + 1.0:
                        issues.append(GCodeIssue(severity="warning", line=idx, code="X_LIMIT", message=f"X(diam)={val} outside axis limits"))
            elif letter == "Z" and not is_supa:
                zs.append(val)
                if machine:
                    if val < machine.axis_limits.z_min - 1.0 or val > machine.axis_limits.z_max + 1.0:
                        issues.append(GCodeIssue(severity="warning", line=idx, code="Z_LIMIT", message=f"Z={val} outside axis limits"))

        if line_s_val is not None and not line_is_css_or_clamp:
            modal_spindle_rpm = line_s_val

        # Track physical spindle & live-tool state (M03/M04/M13/M14/M133/M134/M203/M204/M1=3/M2=3 vs M05)
        has_spindle_on_v = bool(
            line_m_vals & {3, 4, 13, 14, 23, 24, 33, 34, 133, 134, 203, 204}
        ) or bool(re.search(r"\bM[123]\s*=\s*[34]\b", code))
        has_m05_v = 5 in line_m_vals or bool(re.search(r"\bM1\s*=\s*5\b", code))
        has_m06_v = 6 in line_m_vals
        if has_spindle_on_v:
            spindle_stopped = False
        elif has_m05_v:
            spindle_stopped = True
            if pending_tool_num is not None and active_tool_num is not None and pending_tool_num != active_tool_num:
                pending_tool_suspect = True

        is_strict_lathe_machine = machine is not None and bool(machine.diameter_programming)
        if not is_sinumerik and not is_strict_lathe_machine:
            if line_t_val is not None:
                if line_t_val >= 100:
                    active_tool_num = line_t_val // 100
                    pending_tool_num = None
                    pending_tool_line = None
                    pending_tool_suspect = False
                elif has_m06_v:
                    active_tool_num = line_t_val
                    pending_tool_num = None
                    pending_tool_line = None
                    pending_tool_suspect = False
                else:
                    pending_tool_num = line_t_val
                    pending_tool_line = idx
                    if (
                        active_tool_num is None
                        or bool(line_m_vals & {0, 1, 3, 4})
                        or line_h_val is not None
                        or line_s_val is not None
                    ):
                        pending_tool_suspect = True
            elif has_m06_v and pending_tool_num is not None:
                active_tool_num = pending_tool_num
                pending_tool_num = None
                pending_tool_line = None
                pending_tool_suspect = False

            if 43 in line_g_vals and line_h_val is not None and line_h_val > 0:
                if pending_tool_num is not None and line_h_val == pending_tool_num and (
                    active_tool_num is None or pending_tool_num != active_tool_num
                ):
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="MISSING_TOOL_CHANGE_M06",
                            message=(
                                f"G43 H{line_h_val:02d} requested for T{pending_tool_num:02d} (line {pending_tool_line}) "
                                f"without M06 tool change; spindle still holds T{active_tool_num or 0:02d}"
                            ),
                        )
                    )
                    pending_tool_suspect = False
                elif active_tool_num is not None and line_h_val != active_tool_num:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TOOL_OFFSET_MISMATCH",
                            message=f"G43 H{line_h_val:02d} does not match active spindle tool T{active_tool_num:02d}",
                        )
                    )
            if (41 in line_g_vals or 42 in line_g_vals) and line_d_val is not None and line_d_val > 0:
                if pending_tool_num is not None and line_d_val == pending_tool_num and (
                    active_tool_num is None or pending_tool_num != active_tool_num
                ):
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="MISSING_TOOL_CHANGE_M06",
                            message=(
                                f"G41/G42 D{line_d_val:02d} requested for T{pending_tool_num:02d} (line {pending_tool_line}) "
                                "without M06 tool change"
                            ),
                        )
                    )
                    pending_tool_suspect = False
                elif active_tool_num is not None and line_d_val != active_tool_num and line_d_val < 100:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TOOL_OFFSET_MISMATCH",
                            message=f"G41/G42 D{line_d_val:02d} does not match active spindle tool T{active_tool_num:02d}",
                        )
                    )

        # Synchronized G93 inline-F and spindle-stopped cutting checks (parity with Rust gcode.rs & gcode_simulator.py)
        has_move_coord_v = (
            bool(re.search(r"\b[XYZ][+-]?\d", code)) or line_has_rotary
        )
        has_cutting_g_v = bool(line_g_vals & {1, 2, 3}) or (not line_g_vals and modal_motion_g in {1, 2, 3})
        if (
            modal_feed_mode == "G93"
            and has_cutting_g_v
            and has_move_coord_v
            and not line_has_canned
            and not is_supa
            and line_f_val is None
        ):
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=idx,
                    code="G93_MISSING_INLINE_F",
                    message="G93 inverse-time cutting move missing mandatory inline F word",
                )
            )
        if spindle_stopped and not is_supa and ((has_cutting_g_v and has_move_coord_v) or line_has_canned):
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=idx,
                    code="SPINDLE_STOPPED_DURING_CUT",
                    message="Cutting move or canned cycle executed while spindle is stopped (M05)",
                )
            )
        if pending_tool_num is not None and pending_tool_suspect and not is_supa and ((has_cutting_g_v and has_move_coord_v) or line_has_canned):
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=idx,
                    code="MISSING_TOOL_CHANGE_M06",
                    message=(
                        f"Cutting executed after T{pending_tool_num:02d} (line {pending_tool_line}) "
                        f"without M06 tool change; spindle still holds T{active_tool_num or 0:02d}"
                    ),
                )
            )
            pending_tool_suspect = False

        # Cancel active modal tapping cycle on G80 / explicit motion G00..G03 / other canned cycle
        if (
            (80 in line_g_vals)
            or bool(line_g_vals & {0, 1, 2, 3, 81, 82, 83, 85, 86, 87, 88, 89})
        ) and not (84 in line_g_vals or (is_brother and bool(line_g_vals & {77, 78}))):
            active_tap_cycle = None
            active_tap_first_pitch = None
            active_tap_expected = None

        # RE-P0-09: Verify rigid tapping S/F consistency directly in final NC G-code
        # (including Brother G77/G78, Sinumerik CYCLE84, and EVERY modal position of an active G84/G74 cycle!)
        if is_brother and (77 in line_g_vals or 78 in line_g_vals):
            active_tap_cycle = 77 if 77 in line_g_vals else 78
            active_tap_first_pitch = line_i_val
            active_tap_expected = (
                expected_tap_specs[tap_cycle_idx]
                if (expected_tap_specs and tap_cycle_idx < len(expected_tap_specs))
                else None
            )
            eff_s = line_s_val if line_s_val is not None else modal_spindle_rpm
            if modal_feed_mode == "G93":
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_INVERSE_TIME_MODE",
                        message="Brother G77/G78 sync tapping executed while G93 inverse-time feed mode is active",
                    )
                )
            if eff_s <= 0.0:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="BROTHER_TAP_ZERO_RPM",
                        message=f"Brother G77/G78 sync tapping requires S > 0 (got S={eff_s})",
                    )
                )
            if line_i_val is not None and line_i_val <= 0.0:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="BROTHER_TAP_INVALID_PITCH",
                        message=f"Brother G77/G78 sync tapping requires I > 0 (got I={line_i_val})",
                    )
                )
            if active_tap_expected is not None:
                exp = active_tap_expected
                exp_rpm = float(exp.get("rpm", 0.0))
                exp_pitch = float(exp.get("pitch", 0.0))
                if exp_rpm > 0.0 and abs(eff_s - exp_rpm) > 1.5:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TAP_RPM_MISMATCH",
                            message=f"Brother G77/G78 S={eff_s:.1f} != expected tapping RPM={exp_rpm:.1f}",
                        )
                    )
                if exp_pitch > 0.0 and line_i_val is not None and abs(line_i_val - exp_pitch) > max(0.015, 0.01 * exp_pitch):
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TAP_FEED_RPM_MISMATCH",
                            message=f"Brother G77/G78 pitch I={line_i_val:.4f} != expected pitch {exp_pitch:.4f}",
                        )
                    )
            tap_cycle_idx += 1
        elif (84 in line_g_vals) or (
            74 in line_g_vals
            and (
                (not is_lathe_dialect)
                or (
                    re.search(r"\bR[+-]?\d", code)
                    and re.search(r"\bZ[+-]?\d", code)
                    and not re.search(r"\bQ[+-]?\d", code)
                )
            )
        ):
            active_tap_cycle = 84 if 84 in line_g_vals else 74
            active_tap_first_pitch = None
            eff_s = line_s_val if line_s_val is not None else modal_spindle_rpm
            eff_f = line_f_val if line_f_val is not None else modal_f
            exp_spec: Optional[dict[str, float]] = None
            if expected_tap_specs and tap_cycle_idx < len(expected_tap_specs):
                exp_spec = expected_tap_specs[tap_cycle_idx]
            elif comment_hint_pitch is not None or comment_hint_rpm is not None:
                exp_spec = {
                    "pitch": float(comment_hint_pitch or 0.0),
                    "rpm": float(comment_hint_rpm or 0.0),
                }
            active_tap_expected = exp_spec
            if modal_feed_mode == "G93":
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_INVERSE_TIME_MODE",
                        message="Rigid tapping G84/G74 executed while G93 inverse-time feed mode is active",
                    )
                )
            if eff_s <= 0.0:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_ZERO_SPINDLE_RPM",
                        message=f"Rigid tapping G84/G74 has no active positive spindle speed (S={eff_s})",
                    )
                )
            if eff_f is None or eff_f <= 0.0:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_MISSING_FEED",
                        message="Rigid tapping G84/G74 missing positive feed rate F",
                    )
                )
            elif eff_s > 0.0:
                actual_pitch = (eff_f / eff_s) if modal_feed_mode == "G94" else eff_f
                active_tap_first_pitch = actual_pitch
                if modal_feed_mode == "G94" and (actual_pitch < 0.15 - 1e-6 or actual_pitch > 15.0 + 1e-6):
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TAP_FEED_RPM_MISMATCH",
                            message=(
                                f"Rigid tapping G84/G74 F={eff_f:.3f} with active S={eff_s:.1f} yields "
                                f"implausible pitch F/S={actual_pitch:.4f} mm/rev in G94"
                            ),
                        )
                    )
                if exp_spec is not None:
                    exp_rpm = float(exp_spec.get("rpm", 0.0))
                    exp_pitch = float(exp_spec.get("pitch", 0.0))
                    if exp_rpm > 0.0 and abs(eff_s - exp_rpm) > 1.5:
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_RPM_MISMATCH",
                                message=(
                                    f"Rigid tapping G84/G74 active spindle speed S={eff_s:.1f} "
                                    f"does not match commanded RPM={exp_rpm:.1f}"
                                ),
                            )
                        )
                    if exp_pitch > 0.0 and abs(actual_pitch - exp_pitch) > max(0.015, 0.01 * exp_pitch):
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_FEED_RPM_MISMATCH",
                                message=(
                                    f"Rigid tapping G84/G74 effective pitch {actual_pitch:.4f} mm/rev "
                                    f"!= expected {exp_pitch:.4f} mm/rev (F={eff_f:.3f}, S={eff_s:.1f}, {modal_feed_mode})"
                                ),
                            )
                        )
            tap_cycle_idx += 1
        elif (
            active_tap_cycle is not None
            and not is_supa
            and bool(re.search(r"\b[XYZ][+-]?\d", code))
        ):
            # RE-P0-09: Audit every modal position executed while G84/G74/G77/G78 tapping cycle remains active
            eff_s = line_s_val if line_s_val is not None else modal_spindle_rpm
            eff_f = line_f_val if line_f_val is not None else modal_f
            if modal_feed_mode == "G93":
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_INVERSE_TIME_MODE",
                        message=f"Modal rigid tapping G{active_tap_cycle} executed while G93 inverse-time feed mode is active",
                    )
                )
            if eff_s <= 0.0:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="TAP_ZERO_SPINDLE_RPM",
                        message=f"Modal rigid tapping G{active_tap_cycle} has no active positive spindle speed (S={eff_s})",
                    )
                )
            if spindle_stopped:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=idx,
                        code="SPINDLE_STOPPED_DURING_CUT",
                        message=f"Modal rigid tapping G{active_tap_cycle} executed while spindle is stopped (M05)",
                    )
                )
            if active_tap_cycle in {77, 78}:
                if line_i_val is not None and line_i_val <= 0.0:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="BROTHER_TAP_INVALID_PITCH",
                            message=f"Modal Brother G{active_tap_cycle} pitch I={line_i_val} must be > 0",
                        )
                    )
                eff_pitch = line_i_val if line_i_val is not None else active_tap_first_pitch
                if (
                    eff_pitch is not None
                    and active_tap_first_pitch is not None
                    and abs(eff_pitch - active_tap_first_pitch) > max(0.015, 0.01 * active_tap_first_pitch)
                ):
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TAP_FEED_RPM_MISMATCH",
                            message=f"Modal Brother G{active_tap_cycle} pitch I={eff_pitch:.4f} != cycle pitch {active_tap_first_pitch:.4f}",
                        )
                    )
            else:
                if eff_f is None or eff_f <= 0.0:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="TAP_MISSING_FEED",
                            message=f"Modal rigid tapping G{active_tap_cycle} missing positive feed rate F",
                        )
                    )
                elif eff_s > 0.0:
                    actual_pitch = (eff_f / eff_s) if modal_feed_mode == "G94" else eff_f
                    if modal_feed_mode == "G94" and (actual_pitch < 0.15 - 1e-6 or actual_pitch > 15.0 + 1e-6):
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_FEED_RPM_MISMATCH",
                                message=(
                                    f"Modal rigid tapping G{active_tap_cycle} F={eff_f:.3f} with S={eff_s:.1f} yields "
                                    f"implausible pitch F/S={actual_pitch:.4f} mm/rev in G94"
                                ),
                            )
                        )
                    ref_exp = active_tap_expected
                    if expected_tap_specs and tap_cycle_idx < len(expected_tap_specs):
                        ref_exp = expected_tap_specs[tap_cycle_idx]
                    if ref_exp is not None:
                        exp_rpm = float(ref_exp.get("rpm", 0.0))
                        exp_pitch = float(ref_exp.get("pitch", 0.0))
                        if exp_rpm > 0.0 and abs(eff_s - exp_rpm) > 1.5:
                            issues.append(
                                GCodeIssue(
                                    severity="error",
                                    line=idx,
                                    code="TAP_RPM_MISMATCH",
                                    message=(
                                        f"Modal rigid tapping G{active_tap_cycle} active S={eff_s:.1f} "
                                        f"!= expected RPM={exp_rpm:.1f}"
                                    ),
                                )
                            )
                        if exp_pitch > 0.0 and abs(actual_pitch - exp_pitch) > max(0.015, 0.01 * exp_pitch):
                            issues.append(
                                GCodeIssue(
                                    severity="error",
                                    line=idx,
                                    code="TAP_FEED_RPM_MISMATCH",
                                    message=(
                                        f"Modal rigid tapping G{active_tap_cycle} effective pitch {actual_pitch:.4f} mm/rev "
                                        f"!= expected {exp_pitch:.4f} mm/rev (F={eff_f:.3f}, S={eff_s:.1f}, {modal_feed_mode})"
                                    ),
                                )
                            )
                    if (
                        active_tap_first_pitch is not None
                        and abs(actual_pitch - active_tap_first_pitch) > max(0.015, 0.01 * active_tap_first_pitch)
                    ):
                        issues.append(
                            GCodeIssue(
                                severity="error",
                                line=idx,
                                code="TAP_FEED_RPM_MISMATCH",
                                message=(
                                    f"Modal rigid tapping G{active_tap_cycle} feed/RPM change shifted pitch "
                                    f"from {active_tap_first_pitch:.4f} to {actual_pitch:.4f} mm/rev"
                                ),
                            )
                        )
            tap_cycle_idx += 1

        if not arc_g_explicit and modal_motion_g in {2, 3} and not is_supa:
            if re.search(r"\b[IJK]\s*=?\s*[+-]?\d|\bR[+-]?\d|\bCR=", code):
                arcs_count += 1

        # Track rotary axis jumps on simultaneous cutting moves (skip rapid/retract/indexed planes)
        if "G68.2" in code or "CYCLE800(" in code:
            tilted_pose_sig = code.strip()
        elif "G69" in code or "CYCLE800()" in code:
            tilted_pose_sig = "BASE"
        tm_sig = re.search(r"\bT(\d+(?:\.\d+)?)", code)
        if tm_sig:
            current_tool_sig = f"T{tm_sig.group(1)}"
        dm_cycle = re.search(r"\bG8[1234]\b", code)
        if dm_cycle:
            mx_d = re.search(r"\bX([+-]?\d+(?:\.\d+)?)", code)
            my_d = re.search(r"\bY([+-]?\d+(?:\.\d+)?)", code)
            mz_d = re.search(r"\bZ([+-]?\d+(?:\.\d+)?)", code)
            if mx_d and my_d and mz_d:
                pose_key = (
                    f"{current_tool_sig}|{tilted_pose_sig}|{dm_cycle.group(0)}",
                    round(float(mx_d.group(1)), 3),
                    round(float(my_d.group(1)), 3),
                    round(float(mz_d.group(1)), 3),
                )
                if pose_key in seen_drill_poses:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="DUPLICATE_DRILL_SAME_POSE",
                            message=(
                                f"Repeated {dm_cycle.group(0)} at identical X/Y/Z "
                                f"({pose_key[1]}, {pose_key[2]}, {pose_key[3]}) without changing tilted plane/tool"
                            ),
                        )
                    )
                else:
                    seen_drill_poses[pose_key] = idx

        if not is_supa:
            mx_w = re.search(r"\bX([+-]?\d+(?:\.\d*)?|\.\d+)", code)
            my_w = re.search(r"\bY([+-]?\d+(?:\.\d*)?|\.\d+)", code)
            mz_w = re.search(r"\bZ([+-]?\d+(?:\.\d*)?|\.\d+)", code)
            mr_w = re.search(r"\bR([+-]?\d+(?:\.\d*)?|\.\d+)", code)
            if mx_w:
                line_x_val = float(mx_w.group(1))
            if my_w:
                line_y_val = float(my_w.group(1))
            if mz_w:
                line_z_val = float(mz_w.group(1))
            if mr_w:
                line_r_val = float(mr_w.group(1))
            nx_cur = (cur_x + line_x_val) if (incremental_mode and line_x_val is not None) else (cur_x if line_x_val is None else line_x_val)
            ny_cur = (cur_y + line_y_val) if (incremental_mode and line_y_val is not None) else (cur_y if line_y_val is None else line_y_val)
            nz_cur = (cur_z + line_z_val) if (incremental_mode and line_z_val is not None) else (cur_z if line_z_val is None else line_z_val)
            if (
                modal_motion_g in {2, 3}
                and not line_has_canned
                and not drill_cycle_open
                and line_r_val is not None
                and (line_x_val is not None or line_y_val is not None or line_z_val is not None)
                and not re.search(r"\b(?:I|J|K)[+-]?\d", code)
            ):
                r_abs = abs(line_r_val)
                if plane_g == 18:
                    dx_a = (nx_cur - cur_x) * (0.5 if (diamon_active or (is_lathe_dialect and not in_transmit)) else 1.0)
                    chord = math.hypot(dx_a, nz_cur - cur_z)
                elif plane_g == 19:
                    chord = math.hypot(ny_cur - cur_y, nz_cur - cur_z)
                else:
                    chord = math.hypot(nx_cur - cur_x, ny_cur - cur_y)
                if r_abs <= 1e-6 or chord > 2.0 * r_abs + 1e-3:
                    issues.append(
                        GCodeIssue(
                            severity="error",
                            line=idx,
                            code="IMPOSSIBLE_ARC_RADIUS",
                            message=f"Geometrically impossible arc R{line_r_val:.3f} for chord {chord:.3f} mm",
                        )
                    )
            cur_x, cur_y, cur_z = nx_cur, ny_cur, nz_cur

        if is_supa or "G68.2" in code or "CYCLE800" in code:
            prev_rotary.clear()
        else:
            cur_rot: dict[str, float] = {}
            for r_ax in ("A", "B", "C"):
                rm = re.search(rf"\b{r_ax}([+-]?\d+(?:\.\d*)?)", code)
                if rm:
                    cur_rot[r_ax] = float(rm.group(1))
            if modal_motion_g in {1, 2, 3} and cur_rot:
                for r_ax, r_val in cur_rot.items():
                    if r_ax in prev_rotary:
                        d_ang = abs(r_val - prev_rotary[r_ax])
                        if d_ang > 180.0:
                            d_ang = abs(d_ang - 360.0)
                        if d_ang > max_rotary_step_deg:
                            max_rotary_step_deg = d_ang
                        if d_ang > 45.0:
                            rotary_jumps += 1
                            issues.append(
                                GCodeIssue(
                                    severity="warning",
                                    line=idx,
                                    code="ROTARY_AXIS_JUMP",
                                    message=f"Axis {r_ax} jumped by {d_ang:.2f} deg in a single cutting block",
                                )
                            )
            prev_rotary.update(cur_rot)

    if not has_m30:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="NO_M30", message="Missing M30/M02 program end"))
    if polar_depth != 0:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="POLAR_UNBALANCED", message=f"Unbalanced polar mode (depth={polar_depth})"))
    if rtcp_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="RTCP_UNBALANCED", message="RTCP / TRAORI not cancelled before M30"))
    if tilted_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="TILTED_PLANE_UNBALANCED", message="Tilted plane G68.2/CYCLE800 not cancelled before M30"))
    if hsm_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="HSM_SMOOTHING_UNBALANCED", message="HSM smoothing G05.1/G187/CYCLE832 not cancelled before M30"))
    if tnrc_active:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="TNRC_UNBALANCED", message="Tool nose/cutter radius compensation G41/G42 not cancelled with G40 before M30"))
    if drill_cycle_open and not is_sinumerik:
        issues.append(GCodeIssue(severity="error", line=len(lines), code="DRILL_CYCLE_NO_G80", message="Canned drilling/tapping cycle G81/G83/G84 not cancelled with G80"))
    if coolant_on:
        issues.append(GCodeIssue(severity="warning", line=len(lines), code="COOLANT_LEFT_ON", message="Coolant M08 not closed with M09"))
    if dialect in {"haas", "fanuc", "mazak", "brother", "syntec"} and (not lines or lines[0] != "%" or lines[-1] != "%"):
        issues.append(GCodeIssue(severity="error", line=1, code="MISSING_PERCENT", message="Missing % tape delimiters"))
    if is_syntec and is_lathe_dialect:
        # Syntec turn-mill checks are already enforced by G53_DOGLEG_RETRACT, modal balance, and N-label uniqueness
        pass
    if is_okuma:
        for ref_line, target_n in okuma_lap_refs:
            if target_n not in seen_n_labels:
                issues.append(
                    GCodeIssue(
                        severity="error",
                        line=ref_line,
                        code="OKUMA_LAP_MISSING_LABEL",
                        message=f"Okuma LAP G85 references undefined contour label N{target_n}",
                    )
                )
    for ref_line, p_lbl, q_lbl in pq_cycle_refs:
        if p_lbl not in seen_n_labels or q_lbl not in seen_n_labels:
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=ref_line,
                    code="G71_MISSING_PQ_LABEL",
                    message=f"Turning cycle G70/G71/G72 references undefined block labels P{p_lbl}/Q{q_lbl}",
                )
            )
        elif seen_n_label_lines.get(q_lbl, 0) < seen_n_label_lines.get(p_lbl, 0):
            issues.append(
                GCodeIssue(
                    severity="error",
                    line=ref_line,
                    code="G71_REVERSED_PQ_LABEL",
                    message=(
                        f"Turning cycle G70/G71/G72 contour labels reversed: "
                        f"N{q_lbl} (line {seen_n_label_lines.get(q_lbl)}) precedes N{p_lbl} (line {seen_n_label_lines.get(p_lbl)})"
                    ),
                )
            )
    if not has_safety_header:
        issues.append(
            GCodeIssue(
                severity="warning",
                line=1,
                code="MISSING_SAFETY_HEADER",
                message="Program header lacks explicit plane/units/cancel safety block",
            )
        )

    has_errors = any(i.severity == "error" for i in issues)
    return GCodeVerificationReport(
        valid=not has_errors,
        dialect=dialect,
        line_count=len(lines),
        tool_changes=tool_changes,
        cycles_detected=sorted(cycles),
        x_range=(round(min(xs), 3), round(max(xs), 3)) if xs else (0.0, 0.0),
        z_range=(round(min(zs), 3), round(max(zs), 3)) if zs else (0.0, 0.0),
        polar_balanced=(polar_depth == 0),
        rtcp_balanced=not rtcp_active,
        tilted_plane_balanced=not tilted_active,
        hsm_balanced=not hsm_active,
        tnrc_balanced=not tnrc_active,
        tool_length_balanced=not tool_length_active,
        coolant_balanced=not coolant_on,
        has_safety_header=has_safety_header,
        has_safe_retract=has_safe_retract,
        has_program_end=has_m30,
        max_rotary_step_deg=round(max_rotary_step_deg, 3),
        rotary_jumps=rotary_jumps,
        arcs_count=arcs_count,
        sync_codes=sync_codes,
        issues=issues,
    )
