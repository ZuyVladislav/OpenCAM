"""Independent ISO-6983 / RS-274D G-code parser, modal-group auditor, arc geometry checker, and axis-limit verifier.

This module is strictly decoupled from OpenCAM's postprocessor code generators and validates
NC programs purely from ISO-6983 / RS-274 modal rules and controller dialect grammar across
all 9 supported CNC controllers (HAAS, Fanuc, Sinumerik, Balt-System, Heidenhain, Mazak,
Okuma, Brother, Syntec).
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.models.machines import MachineProfile

# ISO-6983 / RS-274D modal group map (decimal G-codes encoded as normalized string keys)
ISO_MODAL_GROUPS: dict[str, int] = {
    # Group 1: Motion & canned cycles
    "0": 1, "1": 1, "2": 1, "3": 1, "32": 1, "33": 1,
    "73": 1, "74": 1, "76": 1,
    "80": 1, "81": 1, "82": 1, "83": 1, "84": 1, "85": 1, "86": 1, "87": 1, "88": 1, "89": 1,
    # Group 2: Plane selection
    "17": 2, "18": 2, "19": 2,
    # Group 3: Distance mode
    "90": 3, "91": 3,
    # Group 5: Feed rate mode
    "93": 5, "94": 5, "95": 5, "98": 5, "99": 5,
    # Group 6: Units
    "20": 6, "21": 6, "70": 6, "71": 6,
    # Group 7: Cutter / tool-nose radius compensation (2D G41/G42 + 3D surface G41.2/G42.2)
    "40": 7, "41": 7, "42": 7, "41.2": 7, "42.2": 7,
    # Group 8: Tool length offset
    "43": 8, "43.4": 8, "44": 8, "49": 8,
    # Group 12: Work coordinate systems
    "54": 12, "55": 12, "56": 12, "57": 12, "58": 12, "59": 12,
    # Group 14: Spindle speed mode (CSS vs RPM)
    "96": 14, "97": 14,
}

# G98/G99 are Group 10 (canned return plane) in milling vs Group 5 (feed/min, feed/rev) in Fanuc-A lathe.
_MILL_GROUP10 = {"98", "99"}
_NON_MODAL_G = {"4", "10", "28", "30", "50", "53", "65", "92"}

_TOKEN_RE = re.compile(r"([A-Z])([+-]?\d+(?:\.\d*)?|\.\d+)")
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")
_NAN_RE = re.compile(r"\b(?:NAN|INF)\b", re.IGNORECASE)


class IsoDiagnostic(BaseModel):
    severity: str  # "error" | "warning"
    line: int
    code: str
    message: str


class IsoVerificationReport(BaseModel):
    valid: bool
    dialect: str
    standard: str = "ISO-6983 / RS-274D"
    line_count: int = 0
    block_count: int = 0
    tool_changes: int = 0
    arcs_checked: int = 0
    arc_errors: int = 0
    modal_conflicts: int = 0
    axis_limit_violations: int = 0
    cycles_detected: list[str] = Field(default_factory=list)
    modal_state_end: dict[str, str] = Field(default_factory=dict)
    cutter_comp_balanced: bool = True
    tool_length_balanced: bool = True
    canned_cycle_balanced: bool = True
    tilted_plane_balanced: bool = True
    rtcp_balanced: bool = True
    polar_balanced: bool = True
    coolant_balanced: bool = True
    has_program_end: bool = False
    axis_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    issues: list[IsoDiagnostic] = Field(default_factory=list)


def _norm_g(val_str: str) -> str:
    """Normalize G-code numeric value: '01' -> '1', '68.2' -> '68.2', '00' -> '0'."""
    if "." in val_str:
        left, right = val_str.split(".", 1)
        left_n = str(int(left)) if left else "0"
        right_n = right.rstrip("0")
        return f"{left_n}.{right_n}" if right_n else left_n
    return str(int(val_str))


def _mask_multiline_comments(gcode: str, dialect: str) -> str:
    """Mask /* ... */ and multiline (...) comments while keeping exact 1-based line numbers."""
    out = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), gcode, flags=re.DOTALL)
    if dialect not in {"sinumerik", "heidenhain"}:
        out = re.sub(
            r"\([^)]*\)",
            lambda m: ("\n" * m.group(0).count("\n")) if "\n" in m.group(0) else m.group(0),
            out,
        )
    return out


def _strip_comments(line: str, dialect: str) -> str:
    s = line.strip()
    if not s or s == "%":
        return ""
    # Strip semicolon trailing comments (Sinumerik, Balt-System, Heidenhain, Okuma)
    if ";" in s:
        s = s.split(";", 1)[0]
    # Strip parenthetical comments only on ISO dialects where () is a comment (not Sinumerik/Heidenhain cycle args)
    if dialect not in {"sinumerik", "heidenhain"} and "(" in s:
        s = _PAREN_COMMENT_RE.sub(" ", s)
    return s.strip().upper()


def _verify_heidenhain_iso(
    gcode: str,
    machine: Optional[MachineProfile] = None,
) -> IsoVerificationReport:
    """Independent Klartext parser/auditor for Heidenhain TNC 640 / iTNC 530."""
    raw_lines = _mask_multiline_comments(gcode, "heidenhain").splitlines()
    issues: list[IsoDiagnostic] = []
    cycles: set[str] = set()
    axis_vals: dict[str, list[float]] = {a: [] for a in ("X", "Y", "Z", "A", "B", "C")}

    block_count = 0
    tool_changes = 0
    arcs_checked = 0
    arc_errors = 0
    axis_violations = 0
    comp_active = False
    tilted_active = False
    rtcp_active = False
    coolant_on = False
    has_begin = False
    has_end = False
    has_m30 = False

    cur_pos: dict[str, float] = {"X": 0.0, "Y": 0.0, "Z": 0.0}
    cc_center: Optional[tuple[float, float]] = None

    coord_re = re.compile(r"\b([XYZABC])([+-]?\d+(?:\.\d*)?|\.\d+)")
    r_re = re.compile(r"\bR([+-]?\d+(?:\.\d*)?|\.\d+)")
    feed_re = re.compile(r"\bF([+-]?\d+(?:\.\d*)?|\.\d+)")

    for idx, raw in enumerate(raw_lines, start=1):
        clean = _strip_comments(raw, "heidenhain")
        if not clean:
            continue
        block_count += 1
        # Strip optional leading line number
        body = re.sub(r"^\d+\s+", "", clean).strip()
        if not body:
            continue

        if _NAN_RE.search(body):
            issues.append(IsoDiagnostic(severity="error", line=idx, code="NAN_OR_INF", message="NaN/Inf in Klartext block"))

        if body.startswith("BEGIN PGM"):
            has_begin = True
            continue
        if body.startswith("END PGM"):
            has_end = True
            continue
        if body.startswith("BLK FORM"):
            continue
        if body.startswith("TOOL CALL"):
            if comp_active:
                issues.append(IsoDiagnostic(severity="error", line=idx, code="COMP_ACTIVE_AT_TOOL_CHANGE", message="Radius compensation RL/RR active before TOOL CALL"))
            tool_changes += 1
            continue

        if "PLANE SPATIAL" in body:
            tilted_active = True
            cycles.add("PLANE_SPATIAL")
        elif "PLANE RESET" in body:
            tilted_active = False
        if "FUNCTION TCPM" in body:
            rtcp_active = True
            cycles.add("TCPM")
        elif "FUNCTION RESET TCPM" in body or re.search(r"\bM129\b", body):
            rtcp_active = False
        if "CYCL DEF 200" in body:
            cycles.add("CYCL200")
        elif "CYCL DEF 207" in body:
            cycles.add("CYCL207")
        elif "CYCL DEF 32" in body:
            cycles.add("CYCL32")

        if re.search(r"\bM0?8\b", body):
            coolant_on = True
        if re.search(r"\bM0?9\b", body):
            coolant_on = False
        if re.search(r"\bM(?:30|0?2)\b", body):
            has_m30 = True
        if body.startswith("LN "):
            cycles.add("LN_3D")
            comp_active = True
            nx_m = re.search(r"\bNX([+-]?\d+(?:\.\d*)?|\.\d+)", body)
            ny_m = re.search(r"\bNY([+-]?\d+(?:\.\d*)?|\.\d+)", body)
            nz_m = re.search(r"\bNZ([+-]?\d+(?:\.\d*)?|\.\d+)", body)
            if nx_m or ny_m or nz_m:
                nvx = float(nx_m.group(1)) if nx_m else 0.0
                nvy = float(ny_m.group(1)) if ny_m else 0.0
                nvz = float(nz_m.group(1)) if nz_m else 0.0
                if math.sqrt(nvx * nvx + nvy * nvy + nvz * nvz) < 1e-6:
                    issues.append(
                        IsoDiagnostic(
                            severity="error",
                            line=idx,
                            code="ZERO_SURFACE_NORMAL",
                            message="Heidenhain LN 3D surface normal (NX,NY,NZ) has zero length",
                        )
                    )
        elif re.search(r"\b(?:RL|RR)\b", body):
            comp_active = True
        elif re.search(r"\bR0\b", body):
            comp_active = False

        for fm in feed_re.finditer(body):
            if float(fm.group(1)) <= 0.0:
                issues.append(IsoDiagnostic(severity="error", line=idx, code="ZERO_FEED", message="Non-positive feedrate F"))

        coords = {m.group(1): float(m.group(2)) for m in coord_re.finditer(body)}
        is_machine_ref = bool(re.search(r"\bM9[12]\b", body))

        if body.startswith("CC "):
            cc_center = (coords.get("X", cur_pos["X"]), coords.get("Y", cur_pos["Y"]))
            continue

        if body.startswith("CR "):
            arcs_checked += 1
            rm = r_re.search(body)
            nx = coords.get("X", cur_pos["X"])
            ny = coords.get("Y", cur_pos["Y"])
            chord = math.hypot(nx - cur_pos["X"], ny - cur_pos["Y"])
            if rm is None:
                arc_errors += 1
                issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_MISSING_CENTER", message="Heidenhain CR arc missing R radius"))
            else:
                rad = abs(float(rm.group(1)))
                if rad < 1e-4 or 2.0 * rad + 0.05 < chord:
                    arc_errors += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_R_TOO_SMALL", message=f"Heidenhain CR radius R={rad:.3f} < chord/2 ({chord/2.0:.3f})"))
        elif body.startswith("C "):
            arcs_checked += 1
            nx = coords.get("X", cur_pos["X"])
            ny = coords.get("Y", cur_pos["Y"])
            if cc_center is None:
                arc_errors += 1
                issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_MISSING_CENTER", message="Heidenhain C arc without prior CC center"))
            else:
                r0 = math.hypot(cur_pos["X"] - cc_center[0], cur_pos["Y"] - cc_center[1])
                r1 = math.hypot(nx - cc_center[0], ny - cc_center[1])
                if abs(r0 - r1) > 0.05:
                    arc_errors += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_RADIUS_MISMATCH", message=f"Heidenhain C arc radius mismatch: r0={r0:.3f}, r1={r1:.3f}"))

        if not is_machine_ref:
            for ax, val in coords.items():
                if ax in axis_vals:
                    axis_vals[ax].append(val)
                if ax in cur_pos:
                    cur_pos[ax] = val
            if machine is not None and not tilted_active:
                lim = machine.axis_limits
                if "X" in coords and not (lim.x_min - 1.0 <= coords["X"] <= lim.x_max + 1.0):
                    axis_violations += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="AXIS_LIMIT_X", message=f"X={coords['X']} exceeds [{lim.x_min}, {lim.x_max}]"))
                if "Y" in coords and not (lim.y_min - 1.0 <= coords["Y"] <= lim.y_max + 1.0):
                    axis_violations += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="AXIS_LIMIT_Y", message=f"Y={coords['Y']} exceeds [{lim.y_min}, {lim.y_max}]"))
                if "Z" in coords and not (lim.z_min - 1.0 <= coords["Z"] <= lim.z_max + 1.0):
                    axis_violations += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="AXIS_LIMIT_Z", message=f"Z={coords['Z']} exceeds [{lim.z_min}, {lim.z_max}]"))

    if not has_begin:
        issues.append(IsoDiagnostic(severity="error", line=1, code="MISSING_BEGIN_PGM", message="Missing BEGIN PGM header"))
    if not has_end:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="MISSING_END_PGM", message="Missing END PGM footer"))
    if comp_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="COMP_UNBALANCED", message="RL/RR not cancelled with R0"))
    if tilted_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="TILTED_PLANE_UNBALANCED", message="PLANE SPATIAL not cancelled with PLANE RESET"))
    if rtcp_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="RTCP_UNBALANCED", message="TCPM not cancelled before END PGM"))
    if coolant_on:
        issues.append(IsoDiagnostic(severity="warning", line=len(raw_lines), code="COOLANT_LEFT_ON", message="M08 left active without M09"))

    ranges = {ax: (round(min(vs), 3), round(max(vs), 3)) for ax, vs in axis_vals.items() if vs}
    return IsoVerificationReport(
        valid=not any(i.severity == "error" for i in issues),
        dialect="heidenhain",
        standard="Heidenhain Klartext / ISO-6983",
        line_count=len(raw_lines),
        block_count=block_count,
        tool_changes=tool_changes,
        arcs_checked=arcs_checked,
        arc_errors=arc_errors,
        modal_conflicts=0,
        axis_limit_violations=axis_violations,
        cycles_detected=sorted(cycles),
        modal_state_end={"tilted": "ON" if tilted_active else "OFF", "rtcp": "ON" if rtcp_active else "OFF"},
        cutter_comp_balanced=not comp_active,
        tool_length_balanced=True,
        canned_cycle_balanced=True,
        tilted_plane_balanced=not tilted_active,
        rtcp_balanced=not rtcp_active,
        polar_balanced=True,
        coolant_balanced=not coolant_on,
        has_program_end=(has_end or has_m30),
        axis_ranges=ranges,
        issues=issues,
    )


def verify_iso6983(
    gcode: str,
    dialect: str = "haas",
    machine: Optional[MachineProfile] = None,
) -> IsoVerificationReport:
    """Independently parse and audit an NC program against ISO-6983 / RS-274D modal & geometric rules."""
    d = dialect.strip().lower()
    if d == "heidenhain":
        return _verify_heidenhain_iso(gcode, machine=machine)

    raw_lines = _mask_multiline_comments(gcode, d).splitlines()
    issues: list[IsoDiagnostic] = []
    cycles: set[str] = set()
    axis_vals: dict[str, list[float]] = {a: [] for a in ("X", "Y", "Z", "A", "B", "C")}

    # Determine if lathe diameter mode is active (G18 / machine.diameter_programming)
    is_lathe_diam = bool(machine.diameter_programming) if machine is not None else False
    is_sinumerik = d == "sinumerik"
    is_okuma = d == "okuma"

    modal: dict[int, str] = {
        1: "0",    # G00
        2: "18" if is_lathe_diam else "17",
        3: "90",   # G90 absolute
        5: "94",   # G94 mm/min
        6: "21",   # G21 mm
        7: "40",   # G40 comp off
        8: "49",   # G49 tool length off
        12: "54",  # G54
        14: "97",  # G97 RPM
    }
    cur_pos: dict[str, float] = {"X": 0.0, "Y": 0.0, "Z": 0.0, "A": 0.0, "B": 0.0, "C": 0.0}
    pos_initialized: dict[str, bool] = {"X": False, "Y": False, "Z": False}

    block_count = 0
    tool_changes = 0
    arcs_checked = 0
    arc_errors = 0
    modal_conflicts = 0
    axis_violations = 0

    comp_active = False
    comp_3d_has_normal = False
    tool_len_active = False
    canned_active = False
    tilted_active = False
    rtcp_active = False
    polar_depth = 0
    coolant_on = False
    has_end = False
    last_feed = 0.0
    mcall_active = False

    seen_n_labels: set[int] = set()
    pq_refs: list[tuple[int, int, int]] = []
    lap_refs: list[tuple[int, int]] = []

    for idx, raw in enumerate(raw_lines, start=1):
        code = _strip_comments(raw, d)
        if not code:
            continue
        block_count += 1

        if _NAN_RE.search(code):
            issues.append(IsoDiagnostic(severity="error", line=idx, code="NAN_OR_INF", message="NaN or Inf literal found in NC block"))

        # Skip Sinumerik/Okuma header directives & high-level cycle invocations after tracking their state
        if code.startswith("_N_") or code.startswith("DEF "):
            continue

        # Sinumerik high-level cycle / transformation tracking
        if "CYCLE800" in code:
            if re.search(r"CYCLE800\s*\(\s*\)", code) or re.search(r"CYCLE800\s*\(\s*0", code):
                tilted_active = False
            else:
                tilted_active = True
                cycles.add("CYCLE800")
            continue
        if "CYCLE832" in code:
            cycles.add("CYCLE832")
            continue
        if re.search(r"\bCYCLE(?:81|82|83|84|95|97)\b", code):
            m_cyc = re.search(r"\b(CYCLE\d+)\b", code)
            if m_cyc:
                cycles.add(m_cyc.group(1))
            if code.startswith("MCALL"):
                mcall_active = True
            continue
        if code == "MCALL":
            mcall_active = False
            continue
        if re.search(r"\bTRAORI\b", code):
            rtcp_active = True
            cycles.add("TRAORI")
            continue
        if re.search(r"\bTRAFOOF\b", code):
            rtcp_active = False
            if polar_depth > 0:
                polar_depth -= 1
            continue
        if re.search(r"\bTRANSMIT\b", code):
            polar_depth += 1
            cycles.add("TRANSMIT")
            continue
        if re.search(r"\bCUT3D[FCS]?\b", code):
            cycles.add("CUT3DF")
            continue
        if re.search(r"\bCUT2DF?\b", code):
            continue
        if re.search(r"\bWAITM\s*\(", code) or re.search(r"\bCOUPON\b|\bCOUPOF\b", code):
            continue
        if is_sinumerik and (
            re.match(r"^(?:N\d+\s+)?[A-Z_][A-Z0-9_]*:\s*$", code)
            or re.match(r"^(?:N\d+\s+)?GOTO[FB]?\s+[A-Z_][A-Z0-9_]*", code)
        ):
            continue

        # Okuma / Balt-System / Fanuc non-numeric keyword directives (G137/G136/G138, V-vars, SUPA, etc.)
        is_supa = "SUPA" in code
        if is_supa:
            code = re.sub(r"\bSUPA\b", "", code).strip()
        if is_sinumerik and re.search(r"\bD0\b", code):
            tool_len_active = False

        # Extract word tokens (strip O-program headers and string literals)
        code_no_str = re.sub(r'"[^"]*"', " ", code)
        sinu_cr_val: Optional[float] = None
        sinu_n3: list[Optional[float]] = [None, None, None]
        if is_sinumerik:
            m_cr = re.search(r"\bCR\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", code_no_str)
            if m_cr:
                try:
                    sinu_cr_val = float(m_cr.group(1))
                except ValueError:
                    sinu_cr_val = None
                code_no_str = code_no_str[: m_cr.start()] + " " + code_no_str[m_cr.end() :]
            for ax_i, ax_lbl in enumerate(("A4", "B4", "C4")):
                m_n = re.search(rf"\b{ax_lbl}\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", code_no_str)
                if m_n:
                    try:
                        sinu_n3[ax_i] = float(m_n.group(1))
                    except ValueError:
                        sinu_n3[ax_i] = None
                    code_no_str = code_no_str[: m_n.start()] + " " + code_no_str[m_n.end() :]
            if any(v is not None for v in sinu_n3):
                nv = math.sqrt((sinu_n3[0] or 0.0) ** 2 + (sinu_n3[1] or 0.0) ** 2 + (sinu_n3[2] or 0.0) ** 2)
                if nv < 1e-6:
                    issues.append(
                        IsoDiagnostic(
                            severity="error",
                            line=idx,
                            code="ZERO_SURFACE_NORMAL",
                            message="Sinumerik CUT3DF surface normal (A4,B4,C4) has zero length",
                        )
                    )
        tokens = _TOKEN_RE.findall(code_no_str)
        if not tokens:
            continue

        # Program number line (O1000)
        if len(tokens) == 1 and tokens[0][0] == "O":
            continue

        # Collect N label
        for ltr, val_s in tokens:
            if ltr == "N":
                try:
                    seen_n_labels.add(int(float(val_s)))
                except ValueError:
                    pass
                break

        g_codes: list[str] = []
        m_codes: list[int] = []
        words: dict[str, float] = {}
        has_tool_word = False

        for ltr, val_s in tokens:
            if ltr == "G":
                g_codes.append(_norm_g(val_s))
            elif ltr == "M":
                try:
                    m_codes.append(int(float(val_s)))
                except ValueError:
                    pass
            elif ltr == "T":
                has_tool_word = True
                words[ltr] = float(val_s)
            elif ltr in ("X", "Y", "Z", "A", "B", "C", "U", "W", "I", "J", "K", "R", "F", "S", "P", "Q", "D", "H", "L"):
                try:
                    words[ltr] = float(val_s)
                except ValueError:
                    pass
        if sinu_cr_val is not None and "R" not in words:
            words["R"] = sinu_cr_val

        # Detect lathe vs mill plane from G18
        if "18" in g_codes:
            if machine is None:
                is_lathe_diam = True
            modal[2] = "18"
        elif "17" in g_codes:
            modal[2] = "17"
        elif "19" in g_codes:
            modal[2] = "19"

        # Special multi-digit dialect G-codes (not standard ISO modal groups)
        is_machine_ref = is_supa or ("53" in g_codes) or ("28" in g_codes) or ("30" in g_codes)
        is_g68_2 = "68.2" in g_codes
        is_g53_1 = "53.1" in g_codes
        if is_g68_2:
            tilted_active = True
            cycles.add("G68.2")
        if "69" in g_codes:
            tilted_active = False
        if "43.4" in g_codes or "234" in g_codes or "169" in g_codes:
            rtcp_active = True
            if "43.4" in g_codes:
                tool_len_active = True
            cycles.add("RTCP")
        if "49" in g_codes:
            tool_len_active = False
            rtcp_active = False
        if "43" in g_codes:
            tool_len_active = True
        if "112" in g_codes or "12.1" in g_codes or "137" in g_codes:
            polar_depth += 1
            cycles.add("POLAR")
        if "113" in g_codes or "13.1" in g_codes or "136" in g_codes:
            polar_depth = max(0, polar_depth - 1)

        # Check G71/G72 P/Q and Okuma G85 N labels
        if ("71" in g_codes or "72" in g_codes) and "P" in words and "Q" in words:
            pq_refs.append((idx, int(words["P"]), int(words["Q"])))
            cycles.add("G71" if "71" in g_codes else "G72")
        if is_okuma and "85" in g_codes:
            m_lap = re.search(r"\bG85\s+N(\d+)", code)
            if m_lap:
                lap_refs.append((idx, int(m_lap.group(1))))
                cycles.add("G85_LAP")

        # ISO-6983 Modal Group Conflict Audit (excluding special G53.1/G68.2/G12.1/G187/G05.1/etc.)
        seen_groups_in_block: dict[int, str] = {}
        is_mill_plane = modal[2] == "17" and not is_lathe_diam
        for gc in g_codes:
            if gc in _NON_MODAL_G or gc in {"68.2", "53.1", "69", "112", "113", "12.1", "13.1", "136", "137", "138", "187", "5.1", "5", "234", "169", "130", "131"}:
                continue
            # Skip G71/G70 when used as turning rough/finish cycle with P/Q/U/W rather than metric/inch units
            if gc in {"70", "71", "72"} and (is_lathe_diam or "P" in words or "U" in words):
                continue
            grp = ISO_MODAL_GROUPS.get(gc)
            if grp is None:
                continue
            if gc in _MILL_GROUP10 and is_mill_plane:
                grp = 10
            if grp in seen_groups_in_block and seen_groups_in_block[grp] != gc:
                modal_conflicts += 1
                issues.append(
                    IsoDiagnostic(
                        severity="error",
                        line=idx,
                        code="MODAL_GROUP_CONFLICT",
                        message=f"Conflicting ISO modal group {grp} codes G{seen_groups_in_block[grp]} and G{gc} in same block",
                    )
                )
            seen_groups_in_block[grp] = gc
            modal[grp] = gc

        # Track cutter compensation G41/G42/G41.2/G42.2/G40 (ISO-6983 requires linear G00/G01 lead-in/lead-out, never G02/G03)
        if any(gc in g_codes for gc in ("41", "42", "41.2", "42.2")):
            if modal[1] in {"2", "3"}:
                issues.append(
                    IsoDiagnostic(
                        severity="error",
                        line=idx,
                        code="COMP_ON_ARC",
                        message="Cutter radius compensation G41/G42/G41.2/G42.2 cannot be activated on a circular arc (G02/G03)",
                    )
                )
            if "41.2" in g_codes:
                cycles.add("G41.2")
            if "42.2" in g_codes:
                cycles.add("G42.2")
            if ("41.2" in g_codes or "42.2" in g_codes):
                if any(k in words for k in ("I", "J", "K")):
                    n_len = math.sqrt((words.get("I", 0.0)) ** 2 + (words.get("J", 0.0)) ** 2 + (words.get("K", 0.0)) ** 2)
                    if n_len < 1e-6:
                        issues.append(
                            IsoDiagnostic(
                                severity="error",
                                line=idx,
                                code="ZERO_SURFACE_NORMAL",
                                message="3D cutter compensation G41.2/G42.2 surface normal (I,J,K) has zero length",
                            )
                        )
                    else:
                        comp_3d_has_normal = True
                elif not comp_3d_has_normal:
                    issues.append(
                        IsoDiagnostic(
                            severity="error",
                            line=idx,
                            code="MISSING_SURFACE_NORMAL",
                            message="3D cutter compensation G41.2/G42.2 activated without surface normal (I,J,K)",
                        )
                    )
            comp_active = True
        elif "40" in g_codes:
            if comp_active and modal[1] in {"2", "3"}:
                issues.append(
                    IsoDiagnostic(
                        severity="error",
                        line=idx,
                        code="COMP_OFF_ARC",
                        message="Cutter radius compensation G40 cannot be cancelled on a circular arc (G02/G03)",
                    )
                )
            comp_active = False
            comp_3d_has_normal = False
        elif comp_active and modal[1] in {"0", "1"} and ("G41.2" in cycles or "G42.2" in cycles) and any(k in words for k in ("I", "J", "K")):
            n_len = math.sqrt((words.get("I", 0.0)) ** 2 + (words.get("J", 0.0)) ** 2 + (words.get("K", 0.0)) ** 2)
            if n_len < 1e-6:
                issues.append(
                    IsoDiagnostic(
                        severity="error",
                        line=idx,
                        code="ZERO_SURFACE_NORMAL",
                        message="3D cutter compensation surface normal (I,J,K) has zero length",
                    )
                )

        # Track canned drilling/tapping cycles G81..G89 <-> G80 (skip Okuma LAP G85)
        for gc in g_codes:
            if gc in {"81", "82", "83", "84", "86", "87", "88", "89"} or (gc == "85" and not is_okuma):
                canned_active = True
                cycles.add(f"G{gc}")
            elif gc == "73" or gc == "74" or gc == "76":
                cycles.add(f"G{gc}")
            elif gc == "80":
                canned_active = False
            elif gc in {"0", "1", "2", "3"} and canned_active:
                canned_active = False

        # Track M-codes
        if 6 in m_codes:
            if tool_len_active:
                issues.append(IsoDiagnostic(severity="error", line=idx, code="G43_ACTIVE_AT_M6", message="Tool length offset G43 active during M06 tool change"))
            if comp_active:
                issues.append(IsoDiagnostic(severity="error", line=idx, code="COMP_ACTIVE_AT_M6", message="Cutter radius compensation G41/G42 active during M06 tool change"))
            tool_changes += 1
        elif is_lathe_diam and has_tool_word and not m_codes and not any(k in words for k in ("X", "Z")):
            tool_changes += 1

        if 8 in m_codes or 7 in m_codes or 88 in m_codes:
            coolant_on = True
        if 9 in m_codes or 89 in m_codes:
            coolant_on = False
        if 30 in m_codes or 2 in m_codes:
            has_end = True

        # Track feedrate
        if "F" in words:
            if words["F"] <= 0.0:
                issues.append(IsoDiagnostic(severity="error", line=idx, code="ZERO_FEED", message=f"Non-positive feedrate F{words['F']}"))
            else:
                last_feed = words["F"]

        # Skip geometric checks on machine-coordinate retracts, cycle definitions, or plane setup
        if is_machine_ref or is_g68_2 or is_g53_1:
            continue
        if any(gc in {"71", "72", "76"} for gc in g_codes):
            continue

        # ISO-6983 G93 inverse-time feed requires non-modal F word on every cutting motion block
        if (
            modal[5] == "93"
            and modal[1] in {"1", "2", "3"}
            and not canned_active
            and "4" not in g_codes
            and any(ax in words for ax in ("X", "Y", "Z", "A", "B", "C"))
            and "F" not in words
        ):
            issues.append(
                IsoDiagnostic(
                    severity="error",
                    line=idx,
                    code="G93_MISSING_FEED",
                    message="G93 inverse-time feed mode requires non-modal F word on every cutting block",
                )
            )

        # Target coordinates for motion
        is_inc = modal[3] == "91"
        has_coord_move = any(ax in words for ax in ("X", "Y", "Z"))
        next_pos = dict(cur_pos)
        for ax in ("X", "Y", "Z", "A", "B", "C"):
            if ax in words:
                next_pos[ax] = (cur_pos[ax] + words[ax]) if is_inc else words[ax]

        # Geometric Arc Verification (G02 / G03)
        active_motion = modal[1]
        if active_motion in {"2", "3"} and (has_coord_move or any(k in words for k in ("I", "J", "K", "R"))):
            arcs_checked += 1
            plane = modal[2]
            if plane == "18":
                # ZX plane (lathe turning: X may be diameter -> convert to radius for geometry)
                x_scale = 0.5 if is_lathe_diam else 1.0
                p0_a, p0_b = cur_pos["X"] * x_scale, cur_pos["Z"]
                p1_a, p1_b = next_pos["X"] * x_scale, next_pos["Z"]
                ca_off, cb_off = words.get("I"), words.get("K")
                both_init = pos_initialized["X"] and pos_initialized["Z"]
            elif plane == "19":
                p0_a, p0_b = cur_pos["Y"], cur_pos["Z"]
                p1_a, p1_b = next_pos["Y"], next_pos["Z"]
                ca_off, cb_off = words.get("J"), words.get("K")
                both_init = pos_initialized["Y"] and pos_initialized["Z"]
            else:
                # G17 XY plane
                p0_a, p0_b = cur_pos["X"], cur_pos["Y"]
                p1_a, p1_b = next_pos["X"], next_pos["Y"]
                ca_off, cb_off = words.get("I"), words.get("J")
                both_init = pos_initialized["X"] and pos_initialized["Y"]

            chord = math.hypot(p1_a - p0_a, p1_b - p0_b)
            if "R" in words:
                rad = abs(words["R"])
                if rad < 1e-4:
                    arc_errors += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_ZERO_RADIUS", message="Arc R=0 is geometrically invalid"))
                elif both_init and chord > 1e-3 and (2.0 * rad + 0.08 < chord):
                    arc_errors += 1
                    issues.append(
                        IsoDiagnostic(
                            severity="error",
                            line=idx,
                            code="ARC_R_TOO_SMALL",
                            message=f"Arc radius R={rad:.3f} mm too small for chord {chord:.3f} mm",
                        )
                    )
            elif ca_off is not None or cb_off is not None:
                da = ca_off or 0.0
                db = cb_off or 0.0
                c_a = p0_a + da
                c_b = p0_b + db
                r_start = math.hypot(p0_a - c_a, p0_b - c_b)
                r_end = math.hypot(p1_a - c_a, p1_b - c_b)
                if r_start < 1e-4:
                    arc_errors += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_ZERO_RADIUS", message="Arc center coincides with start point (r=0)"))
                elif both_init and abs(r_start - r_end) > 0.08:
                    arc_errors += 1
                    issues.append(
                        IsoDiagnostic(
                            severity="error",
                            line=idx,
                            code="ARC_RADIUS_MISMATCH",
                            message=f"Arc I/J/K center mismatch: r_start={r_start:.3f} vs r_end={r_end:.3f} mm",
                        )
                    )
            elif has_coord_move:
                arc_errors += 1
                issues.append(IsoDiagnostic(severity="error", line=idx, code="ARC_MISSING_CENTER", message="G02/G03 block missing both R and I/J/K center words"))

        # Update position & axis ranges
        for ax in ("X", "Y", "Z", "A", "B", "C"):
            if ax in words:
                cur_pos[ax] = next_pos[ax]
                if ax in pos_initialized:
                    pos_initialized[ax] = True
                if not tilted_active and polar_depth == 0:
                    axis_vals[ax].append(cur_pos[ax])

        # Axis limits check against MachineProfile (only in base WCS, outside tilted/polar local frames)
        if machine is not None and not tilted_active and polar_depth == 0 and not is_inc:
            lim = machine.axis_limits
            if "X" in words:
                x_phys = cur_pos["X"] * 0.5 if machine.diameter_programming else cur_pos["X"]
                if not (lim.x_min - 2.0 <= x_phys <= lim.x_max + 2.0):
                    axis_violations += 1
                    issues.append(IsoDiagnostic(severity="error", line=idx, code="AXIS_LIMIT_X", message=f"X={x_phys:.2f} exceeds [{lim.x_min}, {lim.x_max}]"))
            if "Y" in words and not (lim.y_min - 2.0 <= cur_pos["Y"] <= lim.y_max + 2.0):
                axis_violations += 1
                issues.append(IsoDiagnostic(severity="error", line=idx, code="AXIS_LIMIT_Y", message=f"Y={cur_pos['Y']:.2f} exceeds [{lim.y_min}, {lim.y_max}]"))
            if "Z" in words and not (lim.z_min - 2.0 <= cur_pos["Z"] <= lim.z_max + 2.0):
                axis_violations += 1
                issues.append(IsoDiagnostic(severity="error", line=idx, code="AXIS_LIMIT_Z", message=f"Z={cur_pos['Z']:.2f} exceeds [{lim.z_min}, {lim.z_max}]"))

    # End-of-program balance checks
    if not has_end:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="MISSING_PROGRAM_END", message="Missing M30 or M02 program end"))
    if comp_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="COMP_UNBALANCED", message="G41/G42 cutter compensation not cancelled with G40"))
    if tool_len_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="TOOL_LENGTH_UNBALANCED", message="G43/G43.4 tool length compensation not cancelled with G49"))
    if canned_active and not is_sinumerik:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="CANNED_CYCLE_UNBALANCED", message="Canned cycle G81..G89 not cancelled with G80"))
    if mcall_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="MCALL_UNBALANCED", message="Sinumerik modal cycle MCALL not cancelled"))
    if tilted_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="TILTED_PLANE_UNBALANCED", message="Tilted working plane G68.2/CYCLE800 not cancelled"))
    if rtcp_active:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="RTCP_UNBALANCED", message="RTCP/TRAORI not cancelled before program end"))
    if polar_depth != 0:
        issues.append(IsoDiagnostic(severity="error", line=len(raw_lines), code="POLAR_UNBALANCED", message=f"Polar interpolation mode unbalanced (depth={polar_depth})"))
    if coolant_on:
        issues.append(IsoDiagnostic(severity="warning", line=len(raw_lines), code="COOLANT_LEFT_ON", message="Coolant M08 left active without M09"))
    for ref_line, p_lbl, q_lbl in pq_refs:
        if p_lbl not in seen_n_labels or q_lbl not in seen_n_labels:
            issues.append(IsoDiagnostic(severity="error", line=ref_line, code="CYCLE_PQ_MISSING_LABEL", message=f"Cycle P{p_lbl}/Q{q_lbl} references missing N-label"))
    for ref_line, n_lbl in lap_refs:
        if n_lbl not in seen_n_labels:
            issues.append(IsoDiagnostic(severity="error", line=ref_line, code="OKUMA_LAP_MISSING_LABEL", message=f"Okuma LAP G85 references missing N{n_lbl}"))

    # Suppress unused variable warning for last_feed (tracked for future cut-without-feed checks)
    _ = last_feed

    ranges = {ax: (round(min(vs), 3), round(max(vs), 3)) for ax, vs in axis_vals.items() if vs}
    modal_summary = {f"G_grp_{k}": f"G{v}" for k, v in sorted(modal.items())}

    return IsoVerificationReport(
        valid=not any(i.severity == "error" for i in issues),
        dialect=d,
        line_count=len(raw_lines),
        block_count=block_count,
        tool_changes=tool_changes,
        arcs_checked=arcs_checked,
        arc_errors=arc_errors,
        modal_conflicts=modal_conflicts,
        axis_limit_violations=axis_violations,
        cycles_detected=sorted(cycles),
        modal_state_end=modal_summary,
        cutter_comp_balanced=not comp_active,
        tool_length_balanced=not tool_len_active,
        canned_cycle_balanced=(not canned_active and not mcall_active),
        tilted_plane_balanced=not tilted_active,
        rtcp_balanced=not rtcp_active,
        polar_balanced=(polar_depth == 0),
        coolant_balanced=not coolant_on,
        has_program_end=has_end,
        axis_ranges=ranges,
        issues=issues,
    )


def audit_thread_gost24705_gcode(
    gcode: str,
    dialect: str,
    major_diameter_mm: float,
    pitch_mm: float,
    *,
    is_internal: bool = False,
) -> dict[str, Any]:
    """Audit emitted NC thread code (G76/G32/G33/CYCLE97/Okuma G71) against GOST 24705 / ISO 68-1 geometry."""
    from opencam.cam.turning import gost_24705_metric_thread_geometry

    geom = gost_24705_metric_thread_geometry(major_diameter_mm, pitch_mm, is_internal=is_internal)
    expected_depth = geom["radial_depth_mm"]
    expected_root_d = geom["d3_external_root_diameter_mm"]
    d = dialect.strip().lower()
    errors: list[str] = []
    detected_cycle: Optional[str] = None
    observed_pitch: Optional[float] = None
    observed_root_d: Optional[float] = None
    observed_depth: Optional[float] = None

    # 1. Sinumerik CYCLE97(PIT, MPIT, SPL, FPL, DM1, DM2, APP, ROP, TDEP, ...)
    m_c97 = re.search(r"CYCLE97\s*\(([^)]+)\)", gcode)
    if m_c97:
        detected_cycle = "CYCLE97"
        parts = [p.strip() for p in m_c97.group(1).split(",")]
        try:
            if len(parts) >= 9:
                observed_pitch = float(parts[0])
                observed_depth = float(parts[8])
                observed_root_d = float(parts[4]) - 2.0 * observed_depth
        except ValueError:
            errors.append("CYCLE97_PARSE_ERROR")
    else:
        # 2. Fanuc/Haas/Mazak/Syntec/Brother G76 (1-line or 2-line) & Okuma G71 thread cycle
        for raw in gcode.splitlines():
            code = _strip_comments(raw, d)
            if not code:
                continue
            if re.search(r"\bG76\b", code) and "X" in code and "Z" in code:
                detected_cycle = "G76"
                m_f = re.search(r"\bF([+-]?\d+(?:\.\d*)?)", code)
                m_x = re.search(r"\bX([+-]?\d+(?:\.\d*)?)", code)
                m_p = re.search(r"\bP(\d+(?:\.\d*)?)", code)
                m_k = re.search(r"\bK([+-]?\d+(?:\.\d*)?)", code)
                if m_f:
                    observed_pitch = float(m_f.group(1))
                if m_x:
                    observed_root_d = float(m_x.group(1))
                if m_k:
                    observed_depth = float(m_k.group(1))
                elif m_p:
                    pv = float(m_p.group(1))
                    observed_depth = pv / 1000.0 if pv > 20.0 else pv
                break
            if d == "okuma" and re.search(r"\bG71\b", code) and "H" in code and "F" in code:
                detected_cycle = "OKUMA_G71"
                m_f = re.search(r"\bF([+-]?\d+(?:\.\d*)?)", code)
                m_x = re.search(r"\bX([+-]?\d+(?:\.\d*)?)", code)
                m_h = re.search(r"\bH([+-]?\d+(?:\.\d*)?)", code)
                if m_f:
                    observed_pitch = float(m_f.group(1))
                if m_x:
                    observed_root_d = float(m_x.group(1))
                if m_h:
                    observed_depth = float(m_h.group(1)) * 0.5
                break

        # 3. Explicit multi-pass G32 / G33 (including Balt-System NC-210, Fanuc/Haas/Sinumerik G32/G33)
        if detected_cycle is None:
            g3x_pitches: list[float] = []
            x_before_g3x: list[float] = []
            last_x: Optional[float] = None
            for raw in gcode.splitlines():
                code = _strip_comments(raw, d)
                if not code:
                    continue
                m_x = re.search(r"\bX([+-]?\d+(?:\.\d*)?)", code)
                if m_x:
                    last_x = float(m_x.group(1))
                if re.search(r"\bG0?3[23]\b", code):
                    detected_cycle = "G33" if re.search(r"\bG0?33\b", code) else "G32"
                    m_fk = re.search(r"\b(?:F|K)([+-]?\d+(?:\.\d*)?)", code)
                    if m_fk:
                        g3x_pitches.append(float(m_fk.group(1)))
                    if last_x is not None and not re.search(r"\bX[+-]?\d", code):
                        x_before_g3x.append(last_x)
            if g3x_pitches:
                observed_pitch = g3x_pitches[-1]
            if x_before_g3x:
                observed_root_d = min(x_before_g3x) if not is_internal else max(x_before_g3x)
                observed_depth = abs(major_diameter_mm - observed_root_d) * 0.5

    if detected_cycle is None:
        errors.append("NO_THREAD_CYCLE_FOUND")
    if observed_pitch is None or abs(observed_pitch - pitch_mm) > 0.005:
        errors.append(f"PITCH_MISMATCH: expected={pitch_mm}, got={observed_pitch}")
    if not is_internal:
        if observed_root_d is not None and abs(observed_root_d - expected_root_d) > 0.025:
            errors.append(f"ROOT_DIAM_MISMATCH: expected={expected_root_d:.3f}, got={observed_root_d:.3f}")
        if observed_depth is not None and abs(observed_depth - expected_depth) > 0.02:
            errors.append(f"DEPTH_H3_MISMATCH: expected={expected_depth:.3f}, got={observed_depth:.3f}")

    return {
        "valid": len(errors) == 0,
        "dialect": d,
        "cycle": detected_cycle,
        "gost_24705": geom,
        "observed_pitch_mm": observed_pitch,
        "observed_root_diameter_mm": observed_root_d,
        "observed_depth_mm": observed_depth,
        "errors": errors,
    }
