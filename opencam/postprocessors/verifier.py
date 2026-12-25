"""Independent CNC G-code parser, syntax checker, and axis-limit verifier."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from opencam.models.machines import MachineProfile

_WORD_RE = re.compile(r"([A-Z])([+-]?\d+(?:\.\d*)?|\.\d+)")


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
    coolant_balanced: bool = True
    has_safe_retract: bool = False
    has_program_end: bool = False
    arcs_count: int = 0
    sync_codes: list[int] = Field(default_factory=list)
    issues: list[GCodeIssue] = Field(default_factory=list)


def verify_gcode(
    gcode: str,
    dialect: str = "haas",
    machine: Optional[MachineProfile] = None,
) -> GCodeVerificationReport:
    """Verify generated G-code syntax, modal balance, 5-axis RTCP/tilted-plane & multi-channel sync."""
    lines = [ln.strip() for ln in gcode.splitlines() if ln.strip()]
    issues: list[GCodeIssue] = []
    cycles: set[str] = set()
    sync_codes: list[int] = []

    polar_depth = 0
    rtcp_active = False
    tilted_active = False
    hsm_active = False
    tnrc_active = False
    coolant_on = False
    has_safe_retract = False
    has_m30 = False
    tool_changes = 0
    arcs_count = 0
    xs: list[float] = []
    zs: list[float] = []
    is_sinumerik = dialect.lower() == "sinumerik"
    is_lathe_dialect = (machine is None) or (machine.diameter_programming)
    diamon_active = False
    plane_g = 18 if is_lathe_dialect else 17
    drill_cycle_open = False
    in_transmit = False

    for idx, raw in enumerate(lines, start=1):
        if raw.startswith(";") or raw.startswith("%"):
            continue
        # Strip parenthesized comments
        code = re.sub(r"\([^)]*\)", "", raw).strip()
        if not code:
            continue

        if "NAN" in code.upper() or "INF" in code.upper():
            issues.append(GCodeIssue(severity="error", line=idx, code="NAN_VALUE", message="NaN/Inf detected in NC block"))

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
        if "CYCLE97" in code:
            cycles.add("CYCLE97")
        if "COUPON" in raw:
            cycles.add("COUPON")
        if "COUPOF" in raw:
            cycles.add("COUPOF")
        waitm = re.search(r"WAITM\((\d+)", raw)
        if waitm:
            cycles.add("WAITM")
            sync_codes.append(int(waitm.group(1)))
        if re.search(r'\bT="', code) or re.search(r"\bT\d{2,4}\b", code):
            tool_changes += 1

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

        for letter, val_str in _WORD_RE.findall(code):
            val = float(val_str)
            if letter == "G":
                if abs(val - 17.0) < 1e-3:
                    plane_g = 17
                elif abs(val - 18.0) < 1e-3:
                    plane_g = 18
                elif abs(val - 19.0) < 1e-3:
                    plane_g = 19
                if abs(val - 2.0) < 1e-3 or abs(val - 3.0) < 1e-3:
                    arcs_count += 1
                if abs(val - 41.0) < 1e-3 or abs(val - 42.0) < 1e-3:
                    tnrc_active = True
                    cycles.add(f"G{int(round(val))}")
                elif abs(val - 40.0) < 1e-3:
                    tnrc_active = False
                if abs(val - 112.0) < 1e-3 or abs(val - 12.1) < 1e-3:
                    polar_depth += 1
                    cycles.add(f"G{val:g}")
                elif abs(val - 113.0) < 1e-3 or abs(val - 13.1) < 1e-3:
                    polar_depth -= 1
                elif abs(val - 43.4) < 1e-3 or abs(val - 234.0) < 1e-3:
                    rtcp_active = True
                    cycles.add(f"G{val:g}")
                elif abs(val - 49.0) < 1e-3:
                    rtcp_active = False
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
                elif val in {81.0, 83.0, 84.0, 74.0}:
                    drill_cycle_open = True
                    cycles.add(f"G{int(val)}")
                elif val == 71.0:
                    # On Sinumerik 840D, G71 means metric units (mm), NOT a rough turning cycle!
                    if not is_sinumerik:
                        cycles.add("G71")
                elif val in {32.0, 33.0, 70.0, 76.0}:
                    cycles.add(f"G{int(val)}")
            elif letter == "M":
                mi = int(round(val))
                if mi == 8:
                    coolant_on = True
                elif mi == 9:
                    coolant_on = False
                elif mi in {2, 30}:
                    has_m30 = True
                elif mi == 199:
                    cycles.add("M199")
                elif 200 <= mi <= 399:
                    cycles.add("M_SYNC")
                    sync_codes.append(mi - 200)
            elif letter == "F" and val <= 0.0:
                issues.append(GCodeIssue(severity="error", line=idx, code="ZERO_FEED", message="Zero or negative feedrate F"))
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
    if dialect in {"haas", "fanuc"} and (not lines or lines[0] != "%" or lines[-1] != "%"):
        issues.append(GCodeIssue(severity="error", line=1, code="MISSING_PERCENT", message="Missing % tape delimiters"))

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
        coolant_balanced=not coolant_on,
        has_safe_retract=has_safe_retract,
        has_program_end=has_m30,
        arcs_count=arcs_count,
        sync_codes=sync_codes,
        issues=issues,
    )
