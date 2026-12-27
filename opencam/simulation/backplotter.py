"""Independent NC-to-3D Backplotter and Reverse G-Code Verifier.

Parses final CNC program text directly across all 8 OpenCAM dialects
(`haas`, `fanuc`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`),
reconstructs 3D toolpath frames with exact modal state (`G90`/`G91`, `G17`/`G18`/`G19`,
`DIAMON`/`DIAMOF`, polar `G112`/`G12.1`/`TRANSMIT`/`G137`, tilted planes
`G68.2`/`CYCLE800`/`PLANE SPATIAL`, canned cycles, `R`/`CR=` and `I/J/K` arcs),
validates arc geometry (`chord <= 2*R + 1e-3`, center-radius consistency),
optionally computes a 3D Rust Dexel removal mesh, and cross-verifies the
backplotted 3D trajectory against source CLData (`SetupToolpath`).
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field

from opencam.models.cldata import MotionType, SetupToolpath
from opencam.models.machines import MachineKind, MachineProfile
from opencam.postprocessors.base import tilted_plane_basis
from opencam.simulation.cycle_time import CycleTimeBreakdown, estimate_gcode_cycle_time
from opencam.simulation.engine import HAS_RUST_SIM, SimulationFrame, _rust_sim
from opencam.simulation.kinematics import forward_tool_axis

_ISO_WORD_RE = re.compile(r"([A-Z]+)\s*=?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")
_HH_COORD_RE = re.compile(r"\b([XYZABC])([+-]?\d+(?:\.\d*)?|\.\d+)")
_HH_INC_COORD_RE = re.compile(r"\bI([XYZABC])([+-]?\d+(?:\.\d*)?|\.\d+)")
_HH_PARAM_RE = re.compile(r"\b(SPA|SPB|SPC|Q\d+|R|F|PR|PA|IPA)([+-]?\d+(?:\.\d*)?|\.\d+)")

SUPPORTED_BACKPLOT_DIALECTS = (
    "haas",
    "fanuc",
    "sinumerik",
    "heidenhain",
    "mazak",
    "okuma",
    "brother",
    "syntec",
    "baltsystem",
)


class BackplotIssue(BaseModel):
    """Single geometric, modal, or syntax issue detected while backplotting NC text."""

    severity: str = "error"  # error | warning
    line: int
    code: str
    message: str


class BackplotArcInfo(BaseModel):
    """Reconstructed circular/helical arc geometry and validation metadata."""

    line: int
    plane: str  # G17 | G18 | G19
    cw: bool
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    center: tuple[float, float, float]
    radius: float
    chord: float
    sweep_deg: float
    valid: bool = True


class BackplotBounds(BaseModel):
    """Axis-aligned 3D bounding box of reconstructed toolpath coordinates."""

    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    has_points: bool = False


class BackplotResult(BaseModel):
    """Full output of independent NC-to-3D backplotting."""

    valid: bool
    dialect: str
    is_mill_3axis: bool = False
    line_count: int = 0
    motion_blocks: int = 0
    subprogram_calls: int = 0
    expanded_blocks: int = 0
    tool_changes: list[dict[str, Any]] = Field(default_factory=list)
    detected_tools: dict[int, dict[str, Any]] = Field(default_factory=dict)
    cycles_detected: list[str] = Field(default_factory=list)
    arcs_count: int = 0
    arcs: list[BackplotArcInfo] = Field(default_factory=list)
    bounds: BackplotBounds = Field(default_factory=BackplotBounds)
    cutting_bounds: BackplotBounds = Field(default_factory=BackplotBounds)
    frames: list[SimulationFrame] = Field(default_factory=list)
    issues: list[BackplotIssue] = Field(default_factory=list)
    mesh_vertices: list[float] = Field(default_factory=list)
    mesh_indices: list[int] = Field(default_factory=list)
    initial_volume_mm3: float = 0.0
    removed_volume_mm3: float = 0.0
    final_volume_mm3: float = 0.0
    removal_percent: float = 0.0
    estimated_time_sec: float = 0.0
    cycle_time: Optional[CycleTimeBreakdown] = None


class BackplotComparisonIssue(BaseModel):
    """Single discrepancy found when cross-checking backplotted NC against CLData."""

    severity: str = "error"
    code: str
    message: str
    axis: Optional[str] = None
    expected: Optional[float] = None
    actual: Optional[float] = None
    delta: Optional[float] = None


class BackplotComparisonReport(BaseModel):
    """Cross-verification report comparing reconstructed NC trajectory to source CLData."""

    passed: bool
    dialect: str
    setup_id: str
    cldata_motion_count: int
    backplot_motion_count: int
    x_bounds_delta_mm: float = 0.0
    y_bounds_delta_mm: float = 0.0
    z_bounds_delta_mm: float = 0.0
    trajectory_max_dev_mm: float = 0.0
    arc_errors: int = 0
    issues: list[BackplotComparisonIssue] = Field(default_factory=list)


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_from_zxz(i_deg: float, j_deg: float, k_deg: float) -> np.ndarray:
    """Reconstruct rotation matrix R = Rz(I) * Rx(J) * Rz(K) for G68.2."""
    return _rot_z(i_deg) @ _rot_x(j_deg) @ _rot_z(k_deg)


def _mat_from_zyx(rz_deg: float, ry_deg: float, rx_deg: float) -> np.ndarray:
    """Reconstruct rotation matrix R = Rz(rz) * Ry(ry) * Rx(rx) for CYCLE800(57) & PLANE SPATIAL."""
    return _rot_z(rz_deg) @ _rot_y(ry_deg) @ _rot_x(rx_deg)


_DIALECT_EXT_HINTS: dict[str, str] = {
    ".mpf": "sinumerik",
    ".h": "heidenhain",
    ".min": "okuma",
    ".eia": "mazak",
}


def detect_gcode_dialect(gcode: str, *, filename: Optional[str] = None) -> str:
    """Heuristically identify CNC controller dialect from raw NC program text (with optional filename extension fallback)."""
    upper = gcode.upper()
    if "BEGIN PGM" in upper or "TOOL CALL" in upper or "CYCL DEF" in upper or "PLANE SPATIAL" in upper:
        return "heidenhain"
    if any(tok in upper for tok in ("DIAMON", "DIAMOF", "TRANSMIT", "CYCLE83", "CYCLE800", "TRAORI", "SUPA", "CR=")):
        return "sinumerik"
    if (
        re.search(r"\bG85\s+N\d+", upper)
        or re.search(r"\bG15\s+H\d+\b", upper)
        or any(tok in upper for tok in ("G137", "G169", "G131", "OSP-P300"))
    ):
        return "okuma"
    if any(tok in upper for tok in ("G112", "G234", "G187", "M154", "HAAS")):
        return "haas"
    if any(tok in upper for tok in ("NC-210", "NC-310", "BALT-SYSTEM", "BALTSYSTEM")):
        return "baltsystem"
    if any(tok in upper for tok in ("BROTHER", "SPEEDIO", "M298")):
        return "brother"
    if "SYNTEC" in upper:
        return "syntec"
    if any(tok in upper for tok in ("MAZAK", "SMOOTHX", "INTEGREX")):
        return "mazak"
    if filename:
        dot = filename.rfind(".")
        if dot >= 0:
            hint = _DIALECT_EXT_HINTS.get(filename[dot:].lower())
            if hint:
                return hint
    return "fanuc"


def _infer_is_lathe_program(gcode: str, dialect: str, machine: Optional[MachineProfile]) -> bool:
    if machine is not None:
        return bool(machine.diameter_programming)
    if dialect == "heidenhain":
        return False
    cleaned = "\n".join(_strip_iso_comments(line, dialect=dialect).upper() for line in gcode.splitlines())
    # In Sinumerik 840D, G71 means metric units (mm) — NOT a Fanuc lathe roughing cycle!
    lathe_tokens = (
        r"\bDIAMON\b",
        r"\bG96\b",
        r"\bG50\b",
        r"\bG76\b",
        r"\bG112\b",
        r"\bG12\.1\b",
        r"\bTRANSMIT\b",
        r"\bG137\b",
        r"\bCYCLE97\b",
    )
    if dialect not in {"sinumerik", "baltsystem"}:
        lathe_tokens = (*lathe_tokens, r"\bG71\b", r"\bG72\b", r"\bG70\s+P\d+\s+Q\d+\b")
    if any(re.search(pat, cleaned) for pat in lathe_tokens):
        return True
    if re.search(r"\bG18\b", cleaned) and not re.search(r"\bG17\b", cleaned):
        return True
    if re.search(r"\bT\d{4}\b", cleaned) and not re.search(r"\bM0?6\b", cleaned):
        return True
    return False


def _compute_bounds(pts: list[tuple[float, float, float]]) -> BackplotBounds:
    if not pts:
        return BackplotBounds(has_points=False)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    return BackplotBounds(
        x_min=round(min(xs), 4),
        x_max=round(max(xs), 4),
        y_min=round(min(ys), 4),
        y_max=round(max(ys), 4),
        z_min=round(min(zs), 4),
        z_max=round(max(zs), 4),
        has_points=True,
    )


def _plane_axes(plane: str) -> tuple[int, int, int, bool]:
    """Return (u_idx, v_idx, w_idx, invert_cw_sign) for right-handed CNC planes.

    G17 (XY, normal +Z): u=X(0), v=Y(1), w=Z(2), CW is -angle.
    G18 (ZX, normal +Y): u=Z(2), v=X(0), w=Y(1), CW is -angle in (Z, X) right-handed frame.
    G19 (YZ, normal +X): u=Y(1), v=Z(2), w=X(0), CW is -angle.
    """
    if plane == "G18":
        return (2, 0, 1, False)
    if plane == "G19":
        return (1, 2, 0, False)
    return (0, 1, 2, False)


def _interpolate_arc_3d(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    plane: str,
    cw: bool,
    line_no: int,
    r_val: Optional[float] = None,
    ijk_rel: Optional[tuple[Optional[float], Optional[float], Optional[float]]] = None,
    center_abs_uv: Optional[tuple[float, float]] = None,
    subdiv_deg: float = 15.0,
) -> tuple[list[tuple[float, float, float]], BackplotArcInfo, Optional[BackplotIssue]]:
    """Validate and discretize a 2D/3D helical circular arc in G17, G18, or G19."""
    ui, vi, wi, _ = _plane_axes(plane)
    u0, v0, w0 = start[ui], start[vi], start[wi]
    u1, v1, w1 = end[ui], end[vi], end[wi]
    du = u1 - u0
    dv = v1 - v0
    chord = math.hypot(du, dv)

    def _make_pt(u: float, v: float, w: float) -> tuple[float, float, float]:
        arr = [0.0, 0.0, 0.0]
        arr[ui] = round(u, 4)
        arr[vi] = round(v, 4)
        arr[wi] = round(w, 4)
        return (arr[0], arr[1], arr[2])

    # Mode 1: R / CR= format
    if r_val is not None:
        abs_r = abs(r_val)
        if abs_r < 1e-6:
            issue = BackplotIssue(
                severity="error",
                line=line_no,
                code="ARC_ZERO_RADIUS",
                message=f"Arc radius R={r_val} is zero or degenerate",
            )
            info = BackplotArcInfo(
                line=line_no,
                plane=plane,
                cw=cw,
                start=start,
                end=end,
                center=start,
                radius=abs_r,
                chord=round(chord, 4),
                sweep_deg=0.0,
                valid=False,
            )
            return ([end], info, issue)

        if chord > 2.0 * abs_r + 1e-3:
            issue = BackplotIssue(
                severity="error",
                line=line_no,
                code="ARC_RADIUS_TOO_SMALL",
                message=(
                    f"Arc chord ({chord:.4f} mm) exceeds 2*R ({2.0 * abs_r:.4f} mm) "
                    f"in {plane} on line {line_no}"
                ),
            )
            info = BackplotArcInfo(
                line=line_no,
                plane=plane,
                cw=cw,
                start=start,
                end=end,
                center=_make_pt(0.5 * (u0 + u1), 0.5 * (v0 + v1), 0.5 * (w0 + w1)),
                radius=round(abs_r, 4),
                chord=round(chord, 4),
                sweep_deg=0.0,
                valid=False,
            )
            return ([end], info, issue)

        if chord < 1e-6:
            # Degenerate R-format arc with identical start/end
            info = BackplotArcInfo(
                line=line_no,
                plane=plane,
                cw=cw,
                start=start,
                end=end,
                center=start,
                radius=round(abs_r, 4),
                chord=0.0,
                sweep_deg=0.0,
                valid=True,
            )
            return ([end], info, None)

        half_c = 0.5 * chord
        h_sq = max(0.0, abs_r * abs_r - half_c * half_c)
        h = math.sqrt(h_sq)
        # Unit left-normal to chord (du, dv)
        nx = -dv / chord
        ny = du / chord
        # Minor arc (R > 0): CCW center is on the left (+n), CW center is on the right (-n).
        # Major arc (R < 0): opposite side.
        side = (-1.0 if cw else 1.0) * (1.0 if r_val > 0.0 else -1.0)
        cu = 0.5 * (u0 + u1) + side * h * nx
        cv = 0.5 * (v0 + v1) + side * h * ny
        radius = abs_r
        is_full_circle = False

    # Mode 2: Absolute center (Heidenhain CC) or relative I/J/K center
    elif center_abs_uv is not None or ijk_rel is not None:
        if center_abs_uv is not None:
            cu, cv = center_abs_uv
        else:
            rel_arr = [
                ijk_rel[0] if (ijk_rel and ijk_rel[0] is not None) else 0.0,
                ijk_rel[1] if (ijk_rel and ijk_rel[1] is not None) else 0.0,
                ijk_rel[2] if (ijk_rel and ijk_rel[2] is not None) else 0.0,
            ]
            cu = u0 + rel_arr[ui]
            cv = v0 + rel_arr[vi]

        r_start = math.hypot(u0 - cu, v0 - cv)
        r_end = math.hypot(u1 - cu, v1 - cv)
        r_avg = 0.5 * (r_start + r_end)
        tol_r = max(0.05, 0.015 * max(r_start, r_end, 1.0))

        if r_start < 1e-5 or r_end < 1e-5:
            issue = BackplotIssue(
                severity="error",
                line=line_no,
                code="ARC_ZERO_RADIUS",
                message=f"I/J/K arc center coincides with start/end point (r_start={r_start:.4f}, r_end={r_end:.4f})",
            )
            info = BackplotArcInfo(
                line=line_no,
                plane=plane,
                cw=cw,
                start=start,
                end=end,
                center=_make_pt(cu, cv, w0),
                radius=round(r_avg, 4),
                chord=round(chord, 4),
                sweep_deg=0.0,
                valid=False,
            )
            return ([end], info, issue)

        if abs(r_start - r_end) > tol_r:
            issue = BackplotIssue(
                severity="error",
                line=line_no,
                code="ARC_CENTER_MISMATCH",
                message=(
                    f"Arc start radius ({r_start:.4f} mm) differs from end radius ({r_end:.4f} mm) "
                    f"by {abs(r_start - r_end):.4f} mm in {plane}"
                ),
            )
            info = BackplotArcInfo(
                line=line_no,
                plane=plane,
                cw=cw,
                start=start,
                end=end,
                center=_make_pt(cu, cv, w0),
                radius=round(r_avg, 4),
                chord=round(chord, 4),
                sweep_deg=0.0,
                valid=False,
            )
            return ([end], info, issue)

        if chord > 2.0 * r_avg + 1e-2:
            issue = BackplotIssue(
                severity="error",
                line=line_no,
                code="ARC_RADIUS_TOO_SMALL",
                message=f"Arc chord ({chord:.4f} mm) exceeds 2*R ({2.0 * r_avg:.4f} mm) in {plane}",
            )
            info = BackplotArcInfo(
                line=line_no,
                plane=plane,
                cw=cw,
                start=start,
                end=end,
                center=_make_pt(cu, cv, w0),
                radius=round(r_avg, 4),
                chord=round(chord, 4),
                sweep_deg=0.0,
                valid=False,
            )
            return ([end], info, issue)

        radius = r_avg
        is_full_circle = chord < 1e-4

    else:
        issue = BackplotIssue(
            severity="error",
            line=line_no,
            code="ARC_MISSING_CENTER_OR_RADIUS",
            message=f"Arc block on line {line_no} specifies neither R/CR= nor I/J/K center",
        )
        info = BackplotArcInfo(
            line=line_no,
            plane=plane,
            cw=cw,
            start=start,
            end=end,
            center=start,
            radius=0.0,
            chord=round(chord, 4),
            sweep_deg=0.0,
            valid=False,
        )
        return ([end], info, issue)

    # Discretize circular/helical arc
    ang0 = math.atan2(v0 - cv, u0 - cu)
    ang1 = math.atan2(v1 - cv, u1 - cu)
    if is_full_circle:
        sweep = -2.0 * math.pi if cw else 2.0 * math.pi
    else:
        if cw:
            sweep = ang1 - ang0
            if sweep >= 0.0:
                sweep -= 2.0 * math.pi
            if r_val is not None and r_val > 0.0 and abs(sweep) > math.pi + 1e-3:
                sweep += 2.0 * math.pi
        else:
            sweep = ang1 - ang0
            if sweep <= 0.0:
                sweep += 2.0 * math.pi
            if r_val is not None and r_val > 0.0 and abs(sweep) > math.pi + 1e-3:
                sweep -= 2.0 * math.pi

    sweep_deg = abs(math.degrees(sweep))
    step_deg = max(2.0, min(90.0, subdiv_deg))
    n_seg = max(2, int(math.ceil(sweep_deg / step_deg)))
    pts: list[tuple[float, float, float]] = []
    for k in range(1, n_seg + 1):
        frac = k / n_seg
        if k == n_seg and not is_full_circle:
            pts.append(end)
        else:
            ang = ang0 + sweep * frac
            pu = cu + radius * math.cos(ang)
            pv = cv + radius * math.sin(ang)
            pw = w0 + (w1 - w0) * frac
            pts.append(_make_pt(pu, pv, pw))

    info = BackplotArcInfo(
        line=line_no,
        plane=plane,
        cw=cw,
        start=start,
        end=end,
        center=_make_pt(cu, cv, 0.5 * (w0 + w1)),
        radius=round(radius, 4),
        chord=round(chord, 4),
        sweep_deg=round(sweep_deg, 2),
        valid=True,
    )
    return (pts, info, None)


def _transform_point(
    pt: tuple[float, float, float],
    tilted_active: bool,
    tilt_origin: tuple[float, float, float],
    tilt_mat: np.ndarray,
) -> tuple[float, float, float]:
    if not tilted_active:
        return pt
    v = tilt_mat @ np.array(pt, dtype=np.float64)
    return (
        round(tilt_origin[0] + float(v[0]), 4),
        round(tilt_origin[1] + float(v[1]), 4),
        round(tilt_origin[2] + float(v[2]), 4),
    )


def _strip_iso_comments(raw: str, dialect: str = "fanuc") -> str:
    s = raw.split(";", 1)[0]
    if dialect != "sinumerik":
        s = _PAREN_COMMENT_RE.sub("", s)
    return s.strip()


def _extract_comment_text(raw: str, dialect: str = "fanuc") -> str:
    """Extract human/CAM comment fragments from an NC block (parentheses and/or semicolon)."""
    parts: list[str] = []
    if dialect != "sinumerik" and dialect != "heidenhain":
        for m in _PAREN_COMMENT_RE.finditer(raw):
            inner = m.group(0)[1:-1].strip()
            if inner:
                parts.append(inner)
    if ";" in raw:
        semi = raw.split(";", 1)[1].strip()
        if semi:
            parts.append(semi)
    return " ".join(parts).strip()


_TOOL_HINT_BALL_RE = re.compile(r"\b(?:BALL(?:NOSE|MILL)?|SPHER\w*|СФЕР\w*)\b", re.IGNORECASE)
_TOOL_HINT_DRILL_RE = re.compile(r"\b(?:DRILL|SPOT\s*DRILL|CENTER\s*DRILL|CORE\s*DRILL|СВЕРЛ\w*)\b", re.IGNORECASE)
_TOOL_HINT_TURNING_RE = re.compile(
    r"\b(?:CNMG|VNMG|DNMG|WNMG|CCMT|DCMT|VCMT|TNMG|SNMG|GROOV\w*|PARTING|THREAD\w*|ROUGH\s+OD|FINISH\s+OD|BORING)\b",
    re.IGNORECASE,
)
_TOOL_HINT_TNUM_RE = re.compile(r"(?<![A-Z0-9\-])(?:TOOL(?:\s+CALL|\s+DEF)?|T)\s*0*(\d{1,4})\b", re.IGNORECASE)
_TOOL_HINT_DIA_EXPLICIT_RE = re.compile(r"(?:DIA(?:M(?:ETER)?)?|Ø|∅)\s*[=:]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_TOOL_HINT_D_SHORT_RE = re.compile(r"(?<![A-Z0-9])D(\s*[=:]?\s*)(\d+(?:\.\d+)?)(?!\s*DEG)\b", re.IGNORECASE)
_TOOL_HINT_MM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*MM\b", re.IGNORECASE)
_TOOL_HINT_MM_NON_TOOL_AFTER_RE = re.compile(
    r"^\s*(?:DEEP|DEPTH|BAR|STOCK|PLATE|BILLET|THICK(?:NESS)?|LONG|LENGTH|STEP|PASS|DOC|AP|AE|WOC|Z\b|OFFSET|RETRACT|CLEARANCE|ALLOWANCE)\b",
    re.IGNORECASE,
)
_TOOL_HINT_MM_NON_TOOL_BEFORE_RE = re.compile(
    r"\b(?:STOCK|BAR|PLATE|BILLET|DEPTH|DEEP|DOC|AP|AE|STEP|PASS|Z|OFFSET|ALLOWANCE)\s*[:=]?\s*$",
    re.IGNORECASE,
)
_TOOL_HINT_HAS_TOOL_WORD_RE = re.compile(
    r"\b(?:END\s*MILL|ENDMILL|FLAT\s*MILL|FACE\s*MILL|SLOT\s*MILL|BALL(?:NOSE|MILL)?|BULL\s*NOSE|DRILL|TAP|REAM\w*|CHAMFER|ENGRAV\w*|CUTTER|BORING|MILL|\d+F(?:L)?)\b",
    re.IGNORECASE,
)
_TOOL_HINT_D_OFFSET_CTX_RE = re.compile(r"\b(?:OFFSET|COMP(?:ENSATION)?|CORR(?:ECTOR)?|WEAR)\b", re.IGNORECASE)
_TOOL_HINT_H_CODE_RE = re.compile(r"(?<![A-Z0-9])H\s*0*\d+\b", re.IGNORECASE)
_TOOL_HINT_NOSE_EXPLICIT_RE = re.compile(
    r"\b(?:RE|CR|NR|NOSE\s*R(?:AD(?:IUS)?)?|CORNER\s*R(?:AD(?:IUS)?)?)\s*[=:]?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_TOOL_HINT_R_SHORT_RE = re.compile(r"(?<![A-Z0-9])R\s*[=:]?\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_TOOL_HINT_TIP_ANGLE_RE = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:DEG|°)", re.IGNORECASE)


def _parse_tool_hint_from_comment(comment: str) -> dict[str, Any]:
    """Parse tool diameter, nose radius, ball/drill flags, and tip angle from shop-floor NC comments."""
    if not comment or not comment.strip():
        return {}
    text = comment.strip()
    hint: dict[str, Any] = {}

    is_ball = bool(_TOOL_HINT_BALL_RE.search(text))
    is_drill = bool(_TOOL_HINT_DRILL_RE.search(text))
    is_turning = bool(_TOOL_HINT_TURNING_RE.search(text))
    if is_ball:
        hint["is_ball"] = True
    if is_drill:
        hint["is_drill"] = True

    t_match = _TOOL_HINT_TNUM_RE.search(text)
    t_num_in_comment: Optional[int] = None
    if t_match:
        t_raw = int(t_match.group(1))
        t_num_in_comment = t_raw // 100 if t_raw >= 100 else t_raw

    diam: Optional[float] = None
    # 1. Explicit DIA / DIAMETER / Ø / ∅ (highest confidence)
    m_exp = _TOOL_HINT_DIA_EXPLICIT_RE.search(text)
    if m_exp:
        val = float(m_exp.group(1))
        if 0.1 <= val <= 500.0:
            diam = val

    # 2. Explicit "<N>mm" when not describing stock/depth/stepover geometry
    if diam is None:
        has_tool_word = bool(_TOOL_HINT_HAS_TOOL_WORD_RE.search(text))
        for m_mm in _TOOL_HINT_MM_RE.finditer(text):
            after = text[m_mm.end() :]
            before = text[: m_mm.start()]
            if _TOOL_HINT_MM_NON_TOOL_AFTER_RE.search(after):
                continue
            if _TOOL_HINT_MM_NON_TOOL_BEFORE_RE.search(before) and not has_tool_word:
                continue
            if not has_tool_word and re.search(r"\b(?:STOCK|BILLET|PLATE|POCKET|DEPTH|DEEP|OP\d+)\b", text, re.IGNORECASE):
                continue
            val = float(m_mm.group(1))
            if 0.1 <= val <= 500.0:
                diam = val
                break

    # 3. Short "D10" / "D12.0" / "D=10" (skip cutter-comp register codes like "T01 D01 H01" or "D05 OFFSET")
    if diam is None:
        has_h_code = bool(_TOOL_HINT_H_CODE_RE.search(text))
        has_offset_word = bool(_TOOL_HINT_D_OFFSET_CTX_RE.search(text))
        for m_d in _TOOL_HINT_D_SHORT_RE.finditer(text):
            sep, num_str = m_d.group(1), m_d.group(2)
            has_eq = "=" in sep or ":" in sep
            has_dot = "." in num_str
            has_leading_zero = num_str.startswith("0") and not num_str.startswith("0.")
            val = float(num_str)
            if not has_eq and not has_dot:
                if has_offset_word:
                    continue
                if has_h_code and (has_leading_zero or (t_num_in_comment is not None and int(val) == t_num_in_comment)):
                    continue
                if has_leading_zero and t_num_in_comment is not None and int(val) == t_num_in_comment:
                    continue
            if 0.1 <= val <= 500.0:
                diam = val
                break

    nose_r: Optional[float] = None
    m_re = _TOOL_HINT_NOSE_EXPLICIT_RE.search(text)
    if m_re:
        val = float(m_re.group(1))
        if 0.02 <= val <= 50.0:
            nose_r = val
    else:
        m_r = _TOOL_HINT_R_SHORT_RE.search(text)
        if m_r:
            val = float(m_r.group(1))
            if 0.02 <= val <= 50.0:
                if is_ball and diam is None:
                    diam = round(2.0 * val, 4)
                    nose_r = val
                elif diam is None and not is_turning and not is_drill and val >= 1.0:
                    # Ambiguous standalone R in a milling comment can be corner radius if small or tool radius
                    nose_r = val
                else:
                    nose_r = val

    if diam is not None:
        hint["diameter_mm"] = round(diam, 4)
        hint["tool_radius_mm"] = round(diam * 0.5, 4)
    if nose_r is not None:
        hint["nose_radius_mm"] = round(nose_r, 4)

    m_ang = _TOOL_HINT_TIP_ANGLE_RE.search(text)
    if m_ang:
        ang = float(m_ang.group(1))
        if 30.0 <= ang <= 170.0:
            hint["tip_angle_deg"] = round(ang, 2)

    if hint:
        hint["source_comment"] = text
    return hint


def _merge_tool_hint(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in extra.items():
        if v is not None:
            merged[k] = v
    return merged


def _extract_tool_hints_from_lines(raw_lines: list[str], dialect: str) -> dict[int, dict[str, Any]]:
    """Pre-scan NC comments & Heidenhain TOOL DEF blocks to map tool numbers to real tool geometry."""
    hints: dict[int, dict[str, Any]] = {}
    for raw in raw_lines:
        if dialect == "heidenhain":
            body = re.sub(r"^\s*\d+\s+", "", raw).strip()
            code_u = body.split(";", 1)[0].upper().strip()
            m_td = re.match(r"^TOOL\s+DEF\s+(\d+)\b", code_u)
            if m_td:
                tnum = int(m_td.group(1))
                td_hint: dict[str, Any] = {}
                m_r = re.search(r"\bR([+-]?\d+(?:\.\d*)?)", code_u)
                if m_r:
                    rad = abs(float(m_r.group(1)))
                    if 0.05 <= rad <= 250.0:
                        td_hint["tool_radius_mm"] = round(rad, 4)
                        td_hint["diameter_mm"] = round(rad * 2.0, 4)
                c_hint = _parse_tool_hint_from_comment(_extract_comment_text(raw, dialect="heidenhain"))
                combined = _merge_tool_hint(td_hint, c_hint)
                if combined:
                    hints[tnum] = _merge_tool_hint(hints.get(tnum, {}), combined)
                continue

        comment = _extract_comment_text(raw, dialect=dialect)
        if not comment:
            continue
        parsed = _parse_tool_hint_from_comment(comment)
        if not parsed:
            continue
        m_t = _TOOL_HINT_TNUM_RE.search(comment)
        if m_t:
            t_raw = int(m_t.group(1))
            tnum = t_raw // 100 if t_raw >= 100 else t_raw
            if tnum > 0:
                hints[tnum] = _merge_tool_hint(hints.get(tnum, {}), parsed)
    return hints


def _parse_iso_words(code: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for m in _ISO_WORD_RE.finditer(code.upper()):
        out.append((m.group(1), float(m.group(2))))
    return out


def _index_iso_programs(
    raw_lines: list[str],
    dialect: str,
) -> tuple[list[tuple[int, str]], dict[int, list[tuple[int, str]]], dict[int, int]]:
    """Split ISO NC file into main program sequence, Oxxxx subprogram table, and N-line index."""
    all_indexed: list[tuple[int, str]] = [(idx + 1, ln) for idx, ln in enumerate(raw_lines)]
    subprogs: dict[int, list[tuple[int, str]]] = {}
    n_to_idx: dict[int, int] = {}

    o_headers: list[tuple[int, int]] = []  # (0-based line idx, program_number)
    for idx, raw in enumerate(raw_lines):
        code = _strip_iso_comments(raw, dialect=dialect).upper()
        if not code or code.startswith("%"):
            continue
        m_o = re.match(r"^O0*(\d+)\b", code)
        if m_o:
            o_headers.append((idx, int(m_o.group(1))))
        m_n = re.match(r"^N0*(\d+)\b", code)
        if m_n:
            n_num = int(m_n.group(1))
            if n_num not in n_to_idx:
                n_to_idx[n_num] = idx

    if not o_headers:
        return all_indexed, subprogs, n_to_idx

    # Build sections bounded by O-headers
    sections: list[tuple[int, int, int, bool]] = []  # (o_num, start_idx, end_idx, has_m30)
    for si, (start_i, o_num) in enumerate(o_headers):
        end_i = o_headers[si + 1][0] if (si + 1) < len(o_headers) else len(raw_lines)
        has_m30 = False
        for k in range(start_i + 1, end_i):
            c = _strip_iso_comments(raw_lines[k], dialect=dialect).upper()
            if re.search(r"\bM0?[23]0?\b", c) and re.search(r"\b(?:M30|M02|M2)\b", c):
                has_m30 = True
                break
        sections.append((o_num, start_i, end_i, has_m30))

    # Register every Oxxxx section in subprogs (excluding header line itself)
    for o_num, start_i, end_i, _ in sections:
        body: list[tuple[int, str]] = []
        for k in range(start_i + 1, end_i):
            c = _strip_iso_comments(raw_lines[k], dialect=dialect).upper()
            if c.startswith("%"):
                break
            body.append((k + 1, raw_lines[k]))
        subprogs[o_num] = body

    # If there is executable code BEFORE the first O-header (e.g. headerless main + trailing O1000 subprogram)
    first_o_idx = o_headers[0][0]
    pre_has_code = any(
        bool(_strip_iso_comments(raw_lines[k], dialect=dialect))
        and not _strip_iso_comments(raw_lines[k], dialect=dialect).startswith("%")
        for k in range(first_o_idx)
    )
    if pre_has_code:
        main_lines = all_indexed[:first_o_idx]
    elif len(sections) == 1:
        main_lines = all_indexed
    else:
        # Pick the first section with M30/M02 as main, else the first O-section
        main_sec = next((s for s in sections if s[3]), sections[0])
        main_lines = all_indexed[main_sec[1] : main_sec[2]]

    return main_lines, subprogs, n_to_idx


def _backplot_heidenhain(
    gcode: str,
    machine: Optional[MachineProfile] = None,
    arc_subdiv_deg: float = 15.0,
    max_call_depth: int = 16,
    max_expanded_blocks: int = 50000,
) -> BackplotResult:
    """Backplot Heidenhain TNC 640 / iTNC 530 Klartext programs into 3D frames.

    Supports LBL n .. LBL 0 subprograms (including named labels and inline section repeats
    via CALL LBL n REP m) with recursion/expansion guards, CYCL DEF 7.0 datum shifts,
    PLANE SPATIAL, polar LP/CP, and automatic tool geometry parsing from TOOL DEF / comments.
    """
    raw_lines = gcode.splitlines()
    issues: list[BackplotIssue] = []
    arcs: list[BackplotArcInfo] = []
    frames: list[SimulationFrame] = []
    tool_changes: list[dict[str, Any]] = []
    cycles: set[str] = set()
    all_pts: list[tuple[float, float, float]] = []
    cut_pts: list[tuple[float, float, float]] = []

    tool_hints = _extract_tool_hints_from_lines(raw_lines, dialect="heidenhain")
    detected_tools: dict[int, dict[str, Any]] = {k: dict(v) for k, v in tool_hints.items()}

    # Pre-scan LBL n .. LBL 0 subprograms
    all_indexed: list[tuple[int, str]] = [(idx + 1, ln) for idx, ln in enumerate(raw_lines)]
    sub_bodies: dict[str, list[tuple[int, str]]] = {}
    lbl_def_re = re.compile(r'^LBL\s+("[^"]+"|\d+)\s*$')
    call_lbl_re = re.compile(r'^CALL\s+LBL\s+("[^"]+"|\d+)(?:\s+(REP)(?:\s*(\d+))?)?\b')

    open_lbl_key: Optional[str] = None
    open_lbl_buf: list[tuple[int, str]] = []
    for ln_no, raw in all_indexed:
        body = re.sub(r"^\s*\d+\s+", "", raw).strip()
        code = body.split(";", 1)[0].rstrip("~").strip().upper()
        if not code:
            continue
        m_ld = lbl_def_re.match(code)
        if m_ld:
            key = m_ld.group(1)
            if key == "0":
                if open_lbl_key is not None:
                    sub_bodies[open_lbl_key] = list(open_lbl_buf)
                    open_lbl_key = None
                    open_lbl_buf = []
            else:
                open_lbl_key = key
                open_lbl_buf = []
            continue
        if open_lbl_key is not None:
            open_lbl_buf.append((ln_no, raw))

    cur = (0.0, 0.0, 0.0)
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_tool = 1
    cur_tool_radius = 4.0
    cur_nose_radius = 0.4
    cur_is_ball = False
    cur_tip_angle = 118.0
    spindle_axis = "Z"
    cur_rpm = 0.0
    cur_feed = 0.0
    cc_center: Optional[tuple[float, float]] = None
    tilted_active = False
    datum_shift = [0.0, 0.0, 0.0]
    tilt_origin = (0.0, 0.0, 0.0)
    tilt_mat = np.eye(3, dtype=np.float64)
    active_cycle: Optional[str] = None
    q_params: dict[int, float] = {}
    motion_blocks = 0
    subprogram_calls = 0
    expanded_blocks = 0
    aborted = False

    def _apply_tool_hint(tnum: int, line_comment: str = "") -> None:
        nonlocal cur_tool_radius, cur_nose_radius, cur_is_ball, cur_tip_angle
        base = detected_tools.get(tnum, {})
        extra = _parse_tool_hint_from_comment(line_comment)
        merged = _merge_tool_hint(base, extra)
        if merged:
            detected_tools[tnum] = merged
        cur_tool_radius = float(merged.get("tool_radius_mm", 4.0))
        cur_nose_radius = float(merged.get("nose_radius_mm", 0.4))
        cur_is_ball = bool(merged.get("is_ball", False))
        cur_tip_angle = float(merged.get("tip_angle_deg", 118.0))

    if 1 in detected_tools:
        _apply_tool_hint(1)

    def _hh_plane() -> str:
        if spindle_axis == "Y":
            return "G18"
        if spindle_axis == "X":
            return "G19"
        return "G17"

    def _hh_world_pt(local_pt: tuple[float, float, float]) -> tuple[float, float, float]:
        if tilted_active:
            return _transform_point(local_pt, True, tilt_origin, tilt_mat)
        if datum_shift[0] != 0.0 or datum_shift[1] != 0.0 or datum_shift[2] != 0.0:
            return (
                round(local_pt[0] + datum_shift[0], 4),
                round(local_pt[1] + datum_shift[1], 4),
                round(local_pt[2] + datum_shift[2], 4),
            )
        return local_pt

    def _apply_hh_coords(text_u: str) -> tuple[tuple[float, float, float], bool]:
        nonlocal cur_a, cur_b, cur_c
        abs_c = {ax: float(val) for ax, val in _HH_COORD_RE.findall(text_u)}
        inc_c = {ax: float(val) for ax, val in _HH_INC_COORD_RE.findall(text_u)}
        if not abs_c and not inc_c:
            return cur, False
        nx = abs_c["X"] if "X" in abs_c else (cur[0] + inc_c["X"] if "X" in inc_c else cur[0])
        ny = abs_c["Y"] if "Y" in abs_c else (cur[1] + inc_c["Y"] if "Y" in inc_c else cur[1])
        nz = abs_c["Z"] if "Z" in abs_c else (cur[2] + inc_c["Z"] if "Z" in inc_c else cur[2])
        if "A" in abs_c:
            cur_a = abs_c["A"]
        elif "A" in inc_c:
            cur_a += inc_c["A"]
        if "B" in abs_c:
            cur_b = abs_c["B"]
        elif "B" in inc_c:
            cur_b += inc_c["B"]
        if "C" in abs_c:
            cur_c = abs_c["C"]
        elif "C" in inc_c:
            cur_c += inc_c["C"]
        return (nx, ny, nz), True

    def _exec_active_cycle(line_no: int) -> None:
        nonlocal cur, motion_blocks
        if not active_cycle:
            return
        motion_blocks += 1
        r_pl = q_params.get(200, 2.0)
        depth = q_params.get(201, -10.0)
        surf = q_params.get(203, 0.0)
        z_r = surf + r_pl
        z_bot = surf - abs(depth) if depth < 0 else surf - depth
        p_top = _hh_world_pt((cur[0], cur[1], z_r))
        p_bot = _hh_world_pt((cur[0], cur[1], z_bot))
        _emit_frame("rapid", p_top, line_no, is_cut=False)
        _emit_frame("drill" if active_cycle == "CYCL200" else "tap", p_bot, line_no, is_cut=True)
        _emit_frame("rapid", p_top, line_no, is_cut=False)
        cur = (cur[0], cur[1], z_r)

    def _emit_frame(
        motion: str,
        world_pt: tuple[float, float, float],
        line_no: int,
        is_cut: bool = True,
    ) -> None:
        all_pts.append(world_pt)
        if is_cut:
            cut_pts.append(world_pt)
        n_vec = tilt_mat[:, 2] if tilted_active else np.array([0.0, 0.0, 1.0])
        frames.append(
            SimulationFrame(
                op_id=f"nc_T{cur_tool:02d}",
                op_name=f"NC Tool T{cur_tool:02d}",
                tool_number=cur_tool,
                live_tool=True,
                tool_radius=cur_tool_radius,
                nose_radius=cur_nose_radius,
                is_ball=cur_is_ball,
                tip_angle_deg=cur_tip_angle,
                motion=motion,
                x=round(world_pt[0], 4),
                y=round(world_pt[1], 4),
                z=round(world_pt[2], 4),
                a=round(cur_a, 3),
                b=round(cur_b, 3),
                c=round(cur_c, 3),
                ax=round(float(n_vec[0]), 5),
                ay=round(float(n_vec[1]), 5),
                az=round(float(n_vec[2]), 5),
                feed=cur_feed,
                spindle_rpm=cur_rpm,
                gcode_line=line_no,
            )
        )

    def _exec_hh_sequence(seq: list[tuple[int, str]], depth: int) -> None:
        nonlocal cur, cur_tool, spindle_axis, cur_rpm, cur_feed, cc_center
        nonlocal tilted_active, tilt_origin, tilt_mat, active_cycle, q_params
        nonlocal motion_blocks, subprogram_calls, expanded_blocks, aborted

        inline_lbl_pos: dict[str, int] = {}

        for seq_idx, (line_no, raw) in enumerate(seq):
            if aborted:
                return
            expanded_blocks += 1
            if expanded_blocks > max_expanded_blocks:
                issues.append(
                    BackplotIssue(
                        severity="error",
                        line=line_no,
                        code="MAX_EXPANDED_BLOCKS_EXCEEDED",
                        message=(
                            f"Exceeded maximum expanded NC block limit ({max_expanded_blocks}) "
                            f"— possible infinite loop or excessive REP count"
                        ),
                    )
                )
                aborted = True
                return

            body = re.sub(r"^\s*\d+\s+", "", raw).strip()
            if not body or body.startswith(";"):
                continue
            code = body.split(";", 1)[0].rstrip("~").strip()
            if not code:
                continue
            upper = code.upper()

            if re.search(r"\b(?:NAN|INF)\b", upper):
                issues.append(BackplotIssue(severity="error", line=line_no, code="NAN_VALUE", message="NaN/Inf detected"))
                continue

            if upper.startswith(("BEGIN PGM", "BLK FORM")):
                continue

            if upper.startswith(("END PGM", "M30", "M02", "M2")) or re.match(r"^STOP\s+M(?:30|0?2)\b", upper):
                return

            if upper == "STOP":
                continue

            if upper.startswith("TOOL DEF"):
                continue

            # LBL definition / LBL 0 end-of-subprogram
            m_ld = lbl_def_re.match(upper)
            if m_ld:
                lbl_k = m_ld.group(1)
                if lbl_k == "0":
                    if depth > 0:
                        return
                    continue
                inline_lbl_pos[lbl_k] = seq_idx + 1
                continue

            # CALL LBL n [REP [m]]
            m_call = call_lbl_re.match(upper)
            if m_call:
                cycles.add("CALL_LBL")
                lbl_k = m_call.group(1)
                has_rep = m_call.group(2) is not None
                rep_str = m_call.group(3)
                if depth >= max_call_depth:
                    issues.append(
                        BackplotIssue(
                            severity="error",
                            line=line_no,
                            code="SUBPROGRAM_RECURSION_LIMIT",
                            message=f"Heidenhain CALL LBL {lbl_k} exceeded max call depth ({max_call_depth})",
                        )
                    )
                    aborted = True
                    return
                if has_rep and rep_str is None and (lbl_k in inline_lbl_pos or lbl_k in sub_bodies):
                    issues.append(
                        BackplotIssue(
                            severity="error",
                            line=line_no,
                            code="SUBPROGRAM_RECURSION_LIMIT",
                            message=f"Unbounded infinite repeat 'CALL LBL {lbl_k} REP' without count",
                        )
                    )
                    aborted = True
                    return

                if lbl_k in sub_bodies:
                    reps = int(rep_str) if (rep_str is not None and int(rep_str) > 0) else 1
                    for _ in range(reps):
                        if aborted:
                            return
                        subprogram_calls += 1
                        _exec_hh_sequence(sub_bodies[lbl_k], depth + 1)
                elif lbl_k in inline_lbl_pos and inline_lbl_pos[lbl_k] <= seq_idx:
                    reps = int(rep_str) if rep_str is not None else 1
                    repeat_slice = seq[inline_lbl_pos[lbl_k] : seq_idx]
                    for _ in range(reps):
                        if aborted:
                            return
                        subprogram_calls += 1
                        _exec_hh_sequence(repeat_slice, depth + 1)
                else:
                    issues.append(
                        BackplotIssue(
                            severity="warning",
                            line=line_no,
                            code="SUBPROGRAM_NOT_FOUND",
                            message=f"Heidenhain target LBL {lbl_k} not found in program",
                        )
                    )
                continue

            m_tc = re.match(r"TOOL\s+CALL\s+(\d+)(?:\s+([XYZ]))?(?:.*?S([+-]?\d+(?:\.\d*)?))?", upper)
            if m_tc:
                cur_tool = int(m_tc.group(1))
                if m_tc.group(2):
                    spindle_axis = m_tc.group(2)
                if m_tc.group(3):
                    cur_rpm = float(m_tc.group(3))
                _apply_tool_hint(cur_tool, _extract_comment_text(raw, dialect="heidenhain"))
                tc_entry: dict[str, Any] = {
                    "line": line_no,
                    "tool": cur_tool,
                    "rpm": cur_rpm,
                    "tool_radius_mm": cur_tool_radius,
                    "nose_radius_mm": cur_nose_radius,
                }
                if cur_tool in detected_tools and "diameter_mm" in detected_tools[cur_tool]:
                    tc_entry["diameter_mm"] = detected_tools[cur_tool]["diameter_mm"]
                tool_changes.append(tc_entry)
                continue

            if "CYCL DEF 7.0" in upper:
                cycles.add("CYCL7")
                continue
            if re.match(r"CYCL\s+DEF\s+7\.[123]\b", upper):
                coords = {ax: float(val) for ax, val in _HH_COORD_RE.findall(upper)}
                inc_coords = {ax: float(val) for ax, val in _HH_INC_COORD_RE.findall(upper)}
                if "X" in coords:
                    datum_shift[0] = coords["X"]
                elif "X" in inc_coords:
                    datum_shift[0] += inc_coords["X"]
                if "Y" in coords:
                    datum_shift[1] = coords["Y"]
                elif "Y" in inc_coords:
                    datum_shift[1] += inc_coords["Y"]
                if "Z" in coords:
                    datum_shift[2] = coords["Z"]
                elif "Z" in inc_coords:
                    datum_shift[2] += inc_coords["Z"]
                if tilted_active:
                    tilt_origin = (datum_shift[0], datum_shift[1], datum_shift[2])
                continue

            if "PLANE SPATIAL" in upper:
                params = {k: float(v) for k, v in _HH_PARAM_RE.findall(upper)}
                rx = params.get("SPA", 0.0)
                ry = params.get("SPB", 0.0)
                rz = params.get("SPC", 0.0)
                tilt_mat = _mat_from_zyx(rz, ry, rx)
                tilt_origin = (datum_shift[0], datum_shift[1], datum_shift[2])
                tilted_active = True
                cycles.add("PLANE")
                continue

            if "PLANE RESET" in upper:
                tilted_active = False
                tilt_mat = np.eye(3, dtype=np.float64)
                tilt_origin = (datum_shift[0], datum_shift[1], datum_shift[2])
                continue

            if "FUNCTION TCPM" in upper:
                cycles.add("TCPM")
                continue
            if "FUNCTION RESET TCPM" in upper:
                continue

            if "CYCL DEF 200" in upper:
                active_cycle = "CYCL200"
                cycles.add("CYCL200")
                q_params = {}
                continue
            if "CYCL DEF 207" in upper:
                active_cycle = "CYCL207"
                cycles.add("CYCL207")
                q_params = {}
                continue
            if "CYCL DEF 32" in upper:
                cycles.add("CYCL32")
                continue

            # Collect Q parameters on continuation lines
            q_hits = re.findall(r"\bQ(\d+)\s*=\s*([+-]?\d+(?:\.\d*)?|\.\d+)", upper)
            if q_hits:
                for qk, qv in q_hits:
                    q_params[int(qk)] = float(qv)
                continue

            if "CYCL CALL" in upper and active_cycle:
                _exec_active_cycle(line_no)
                continue

            # CC X.. Y.. (or CC alone) arc center
            if upper == "CC" or upper.startswith("CC "):
                cc_pt, _ = _apply_hh_coords(upper)
                cc_center = (cc_pt[0], cc_pt[1])
                continue

            # Machine-coordinate safety retract M91/M92 — skip from cutting geometry
            is_mach_retract = bool(re.search(r"\bM9[12]\b", upper))
            has_m99 = bool(re.search(r"\bM99\b", upper))

            # Polar linear move: LP PR.. PA.. [Z..|IZ..]
            if re.match(r"^LP\s+", upper):
                if is_mach_retract:
                    continue
                params = {k: float(v) for k, v in _HH_PARAM_RE.findall(upper)}
                if "PR" in params or "PA" in params:
                    cx, cy = cc_center if cc_center is not None else (cur[0], cur[1])
                    pr = params.get("PR", math.hypot(cur[0] - cx, cur[1] - cy))
                    pa_rad = math.radians(params.get("PA", math.degrees(math.atan2(cur[1] - cy, cur[0] - cx))))
                    z_pt, _ = _apply_hh_coords(upper)
                    nx = cx + pr * math.cos(pa_rad)
                    ny = cy + pr * math.sin(pa_rad)
                    nz = z_pt[2]
                    motion_blocks += 1
                    is_rapid = "FMAX" in upper
                    m_f = re.search(r"\bF(\d+(?:\.\d*)?)", upper)
                    if m_f and not is_rapid:
                        cur_feed = float(m_f.group(1))
                    cur = (round(nx, 4), round(ny, 4), round(nz, 4))
                    wpt = _hh_world_pt(cur)
                    _emit_frame("rapid" if is_rapid else "linear", wpt, line_no, is_cut=(not is_rapid))
                    if has_m99 and active_cycle:
                        _exec_active_cycle(line_no)
                continue

            # Polar circular / helical arc: CP IPA.. [Z..|IZ..] DR+/DR-
            if re.match(r"^CP\s+", upper):
                params = {k: float(v) for k, v in _HH_PARAM_RE.findall(upper)}
                if "IPA" in params or "PA" in params:
                    cx, cy = cc_center if cc_center is not None else (0.0, 0.0)
                    r_cur = math.hypot(cur[0] - cx, cur[1] - cy)
                    m_f = re.search(r"\bF(\d+(?:\.\d*)?)", upper)
                    if m_f:
                        cur_feed = float(m_f.group(1))
                    z_pt, _ = _apply_hh_coords(upper)
                    nz = z_pt[2]
                    if "IPA" in params:
                        ipa = params["IPA"]
                        if "DR-" in upper:
                            cw = True
                            sweep_deg = abs(ipa)
                        elif "DR+" in upper:
                            cw = False
                            sweep_deg = abs(ipa)
                        else:
                            cw = ipa < 0.0
                            sweep_deg = abs(ipa)
                        sweep_rad = math.radians(-sweep_deg if cw else sweep_deg)
                    else:
                        ang0 = math.atan2(cur[1] - cy, cur[0] - cx)
                        ang1 = math.radians(params["PA"])
                        cw = "DR-" in upper
                        sweep_rad = ang1 - ang0
                        if cw and sweep_rad >= 0.0:
                            sweep_rad -= 2.0 * math.pi
                        elif (not cw) and sweep_rad <= 0.0:
                            sweep_rad += 2.0 * math.pi
                        sweep_deg = abs(math.degrees(sweep_rad))

                    motion_blocks += 1
                    if r_cur < 1e-5:
                        issues.append(
                            BackplotIssue(
                                severity="error",
                                line=line_no,
                                code="ARC_ZERO_RADIUS",
                                message="Heidenhain CP polar arc has zero radius from CC center",
                            )
                        )
                        continue
                    ang0 = math.atan2(cur[1] - cy, cur[0] - cx)
                    step_deg = max(2.0, min(90.0, arc_subdiv_deg))
                    n_seg = max(2, int(math.ceil(max(sweep_deg, 1.0) / step_deg)))
                    end_pt = (
                        round(cx + r_cur * math.cos(ang0 + sweep_rad), 4),
                        round(cy + r_cur * math.sin(ang0 + sweep_rad), 4),
                        round(nz, 4),
                    )
                    chord = math.hypot(end_pt[0] - cur[0], end_pt[1] - cur[1])
                    arc_info = BackplotArcInfo(
                        line=line_no,
                        plane="G17",
                        cw=cw,
                        start=cur,
                        end=end_pt,
                        center=(round(cx, 4), round(cy, 4), round(0.5 * (cur[2] + nz), 4)),
                        radius=round(r_cur, 4),
                        chord=round(chord, 4),
                        sweep_deg=round(sweep_deg, 2),
                        valid=True,
                    )
                    arcs.append(arc_info)
                    m_lbl = "arc_cw" if cw else "arc_ccw"
                    for k in range(1, n_seg + 1):
                        frac = k / n_seg
                        ang = ang0 + sweep_rad * frac
                        ap = (
                            round(cx + r_cur * math.cos(ang), 4),
                            round(cy + r_cur * math.sin(ang), 4),
                            round(cur[2] + (nz - cur[2]) * frac, 4),
                        )
                        _emit_frame(m_lbl, _hh_world_pt(ap), line_no, is_cut=True)
                    cur = end_pt
                continue

            # Arc CR (radius format) or C (center from CC)
            if re.match(r"^(?:CR|C)\s+", upper):
                motion_blocks += 1
                end_pt, _ = _apply_hh_coords(upper)
                m_f = re.search(r"\bF(\d+(?:\.\d*)?)", upper)
                if m_f:
                    cur_feed = float(m_f.group(1))
                cw = "DR-" in upper
                if upper.startswith("CR "):
                    m_r = re.search(r"\bR([+-]?\d+(?:\.\d*)?|\.\d+)", upper)
                    r_val = float(m_r.group(1)) if m_r else None
                    plane = _hh_plane()
                    arc_pts, arc_info, issue = _interpolate_arc_3d(
                        cur, end_pt, plane=plane, cw=cw, line_no=line_no, r_val=r_val, subdiv_deg=arc_subdiv_deg
                    )
                else:
                    arc_pts, arc_info, issue = _interpolate_arc_3d(
                        cur, end_pt, plane=_hh_plane(), cw=cw, line_no=line_no, center_abs_uv=cc_center, subdiv_deg=arc_subdiv_deg
                    )
                arcs.append(arc_info)
                if issue:
                    issues.append(issue)
                m_lbl = "arc_cw" if cw else "arc_ccw"
                for ap in arc_pts:
                    _emit_frame(m_lbl, _hh_world_pt(ap), line_no, is_cut=True)
                cur = end_pt
                continue

            # Linear / Rapid move L
            if re.match(r"^L\s+", upper):
                next_pt, has_coords = _apply_hh_coords(upper)
                if not has_coords:
                    continue
                if is_mach_retract:
                    continue
                motion_blocks += 1
                is_rapid = "FMAX" in upper
                m_f = re.search(r"\bF(\d+(?:\.\d*)?)", upper)
                if m_f and not is_rapid:
                    cur_feed = float(m_f.group(1))
                cur = next_pt
                wpt = _hh_world_pt(cur)
                _emit_frame("rapid" if is_rapid else "linear", wpt, line_no, is_cut=(not is_rapid))
                if has_m99 and active_cycle:
                    _exec_active_cycle(line_no)

    _exec_hh_sequence(all_indexed, depth=0)

    has_err = any(i.severity == "error" for i in issues)
    return BackplotResult(
        valid=not has_err,
        dialect="heidenhain",
        is_mill_3axis=True,
        line_count=len(raw_lines),
        motion_blocks=motion_blocks,
        subprogram_calls=subprogram_calls,
        expanded_blocks=expanded_blocks,
        tool_changes=tool_changes,
        detected_tools=detected_tools,
        cycles_detected=sorted(cycles),
        arcs_count=len(arcs),
        arcs=arcs,
        bounds=_compute_bounds(all_pts),
        cutting_bounds=_compute_bounds(cut_pts),
        frames=frames,
        issues=issues,
    )


def _backplot_iso(
    gcode: str,
    dialect: str,
    machine: Optional[MachineProfile] = None,
    arc_subdiv_deg: float = 15.0,
    max_call_depth: int = 16,
    max_expanded_blocks: int = 50000,
    reset_g52_on_wcs_change: bool = False,
) -> BackplotResult:
    """Backplot ISO G-code (HAAS, Fanuc, Sinumerik, Mazak, Okuma, Brother, Syntec) into 3D frames.

    Supports M98 P.. L.. / Oxxxx..M99 & HAAS M97 P.. L.. subprograms with recursion/expansion guards,
    G70 P.. Q.. finish contour replay, G52 & G92 local work offsets, and automatic tool diameter /
    nose-radius extraction from shop-floor comments.
    """
    raw_lines = gcode.splitlines()
    all_indexed: list[tuple[int, str]] = [(idx + 1, ln) for idx, ln in enumerate(raw_lines)]
    main_lines, subprogs, n_to_idx = _index_iso_programs(raw_lines, dialect=dialect)

    issues: list[BackplotIssue] = []
    arcs: list[BackplotArcInfo] = []
    frames: list[SimulationFrame] = []
    tool_changes: list[dict[str, Any]] = []
    cycles: set[str] = set()
    all_pts: list[tuple[float, float, float]] = []
    cut_pts: list[tuple[float, float, float]] = []

    tool_hints = _extract_tool_hints_from_lines(raw_lines, dialect=dialect)
    detected_tools: dict[int, dict[str, Any]] = {k: dict(v) for k, v in tool_hints.items()}

    is_lathe_diam_default = _infer_is_lathe_program(gcode, dialect, machine)
    is_mill = not is_lathe_diam_default
    if machine is not None:
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}

    # Modal machine state
    diam_mode = is_lathe_diam_default
    plane = "G18" if is_lathe_diam_default else "G17"
    abs_mode = True  # G90
    modal_motion = 0  # 0=G00, 1=G01, 2=G02, 3=G03, 32=G32/G33
    polar_active = False
    polar_uses_radial_x = False
    tilted_active = False
    tilt_origin = (0.0, 0.0, 0.0)
    tilt_mat = np.eye(3, dtype=np.float64)
    g52_offset = [0.0, 0.0, 0.0]
    g92_offset = [0.0, 0.0, 0.0]
    active_wcs = "G54"
    g92_thread_active = False
    g92_thread_start_x = 0.0
    g92_thread_start_z = 0.0
    g92_thread_last_x = 0.0
    g92_thread_z_end = 0.0
    g92_thread_taper = 0.0
    canned_drill_g: Optional[int] = None  # 81, 82, 83, 84, 74
    canned_r_plane: float = 2.0
    canned_z_bottom: float = -10.0
    canned_retract_mode: int = 98  # 98=initial Z, 99=R-plane
    canned_init_z: float = 0.0
    canned_r_inc: float = 0.0
    canned_z_inc: float = -10.0

    # Okuma LAP G85/N.. G81..G80 state
    okuma_lap_labels: set[int] = set()
    in_okuma_lap_contour = False
    subspindle_sync_active = False

    for raw in raw_lines:
        clean = _strip_iso_comments(raw, dialect=dialect).upper()
        if not clean:
            continue
        m_lap = re.search(r"\bG85\s+N(\d+)", clean)
        if m_lap:
            okuma_lap_labels.add(int(m_lap.group(1)))

    cur_x, cur_y, cur_z = 0.0, 0.0, 0.0
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_tool = 1
    cur_tool_radius: Optional[float] = None
    cur_nose_radius: float = 0.4
    cur_is_ball: bool = False
    cur_tip_angle: float = 118.0
    cur_rpm = 0.0
    cur_feed = 0.0
    has_pos = False
    motion_blocks = 0
    subprogram_calls = 0
    expanded_blocks = 0
    aborted = False

    def _apply_tool_hint(tnum: int, line_no: int, line_comment: str = "") -> dict[str, Any]:
        nonlocal cur_tool_radius, cur_nose_radius, cur_is_ball, cur_tip_angle
        base = detected_tools.get(tnum, {})
        extra = _parse_tool_hint_from_comment(line_comment)
        # If no inline comment on T-line and no pre-scanned hint, check immediately preceding pure-comment line
        if not extra and not base and line_no >= 2:
            prev_raw = raw_lines[line_no - 2]
            if not _strip_iso_comments(prev_raw, dialect=dialect):
                prev_c = _extract_comment_text(prev_raw, dialect=dialect)
                if prev_c and not _TOOL_HINT_TNUM_RE.search(prev_c):
                    extra = _parse_tool_hint_from_comment(prev_c)
        merged = _merge_tool_hint(base, extra)
        if merged:
            detected_tools[tnum] = merged
        cur_tool_radius = float(merged["tool_radius_mm"]) if "tool_radius_mm" in merged else None
        cur_nose_radius = float(merged.get("nose_radius_mm", 0.4))
        cur_is_ball = bool(merged.get("is_ball", False))
        cur_tip_angle = float(merged.get("tip_angle_deg", 118.0))
        return merged

    if 1 in detected_tools:
        _apply_tool_hint(1, 1)

    def _active_x_divisor() -> float:
        if is_mill or tilted_active:
            return 1.0
        if polar_active and polar_uses_radial_x:
            return 1.0
        return 2.0 if diam_mode else 1.0

    def _world_offset() -> tuple[float, float, float]:
        return (
            g52_offset[0] + g92_offset[0],
            g52_offset[1] + g92_offset[1],
            g52_offset[2] + g92_offset[2],
        )

    def _active_offset() -> tuple[float, float, float]:
        if tilted_active:
            return (0.0, 0.0, 0.0)
        return _world_offset()

    def _emit_frame(
        motion: str,
        local_pt: tuple[float, float, float],
        line_no: int,
        is_cut: bool = True,
        is_polar_frame: bool = False,
    ) -> None:
        wpt = _transform_point(local_pt, tilted_active, tilt_origin, tilt_mat)
        all_pts.append(wpt)
        if is_cut:
            cut_pts.append(wpt)
        n_vec = tilt_mat[:, 2] if tilted_active else np.array([0.0, 0.0, 1.0])
        c_out = round(local_pt[1], 4) if (is_polar_frame and not is_mill) else round(cur_c, 3)
        is_live_like = is_mill or is_polar_frame or tilted_active
        eff_tool_r = cur_tool_radius if cur_tool_radius is not None else (4.0 if is_live_like else 0.4)
        frames.append(
            SimulationFrame(
                op_id=f"nc_T{cur_tool:02d}",
                op_name=f"NC Tool T{cur_tool:02d}",
                tool_number=cur_tool,
                live_tool=is_live_like,
                is_polar=is_polar_frame,
                tool_radius=eff_tool_r,
                nose_radius=cur_nose_radius,
                is_ball=cur_is_ball,
                tip_angle_deg=cur_tip_angle,
                motion=motion,
                x=round(wpt[0], 4),
                y=round(wpt[1], 4),
                z=round(wpt[2], 4),
                a=round(cur_a, 3),
                b=round(cur_b, 3),
                c=c_out,
                ax=round(float(n_vec[0]), 5),
                ay=round(float(n_vec[1]), 5),
                az=round(float(n_vec[2]), 5),
                feed=cur_feed,
                spindle_rpm=cur_rpm,
                gcode_line=line_no,
            )
        )

    def _exec_iso_sequence(
        seq: list[tuple[int, str]],
        depth: int,
        stop_on_m99: bool = False,
    ) -> None:
        nonlocal diam_mode, plane, abs_mode, modal_motion, polar_active, polar_uses_radial_x
        nonlocal tilted_active, tilt_origin, tilt_mat, active_wcs
        nonlocal g92_thread_active, g92_thread_start_x, g92_thread_start_z, g92_thread_last_x, g92_thread_z_end, g92_thread_taper
        nonlocal canned_drill_g, canned_r_plane, canned_z_bottom, canned_retract_mode
        nonlocal canned_init_z, canned_r_inc, canned_z_inc, in_okuma_lap_contour, subspindle_sync_active
        nonlocal cur_x, cur_y, cur_z, cur_a, cur_b, cur_c, cur_tool, cur_rpm, cur_feed
        nonlocal has_pos, motion_blocks, subprogram_calls, expanded_blocks, aborted

        seq_n_to_idx: dict[int, int] = {}
        for s_i, (_, s_raw) in enumerate(seq):
            s_code = _strip_iso_comments(s_raw, dialect=dialect).upper()
            m_sn = re.match(r"^N0*(\d+)\b", s_code)
            if m_sn:
                sn_num = int(m_sn.group(1))
                if sn_num not in seq_n_to_idx:
                    seq_n_to_idx[sn_num] = s_i

        for line_no, raw in seq:
            if aborted:
                return
            expanded_blocks += 1
            if expanded_blocks > max_expanded_blocks:
                issues.append(
                    BackplotIssue(
                        severity="error",
                        line=line_no,
                        code="MAX_EXPANDED_BLOCKS_EXCEEDED",
                        message=(
                            f"Exceeded maximum expanded NC block limit ({max_expanded_blocks}) "
                            f"— possible infinite subprogram loop"
                        ),
                    )
                )
                aborted = True
                return

            code = _strip_iso_comments(raw, dialect=dialect)
            if not code or code.startswith("%"):
                continue
            upper = code.upper()

            if re.search(r"\b(?:NAN|INF)\b", upper):
                issues.append(BackplotIssue(severity="error", line=line_no, code="NAN_VALUE", message="NaN/Inf in NC block"))
                continue

            # Program number Oxxxx on its own
            if re.match(r"^O\d+\s*$", upper):
                continue

            # Extract optional leading line number Nxxx
            line_n_label: Optional[int] = None
            m_n = re.match(r"^N(\d+)\s*", upper)
            if m_n:
                line_n_label = int(m_n.group(1))
                upper = upper[m_n.end():].strip()
                if not upper:
                    continue

            # Sinumerik keywords & cycles
            if re.search(r"\bDIAMON\b", upper):
                diam_mode = True
                cycles.add("DIAMON")
                upper = re.sub(r"\bDIAMON\b", "", upper).strip()
            if re.search(r"\bDIAMOF\b", upper):
                diam_mode = False
                cycles.add("DIAMOF")
                upper = re.sub(r"\bDIAMOF\b", "", upper).strip()

            if re.search(r"\bTRANSMIT\b", upper):
                polar_active = True
                polar_uses_radial_x = not diam_mode
                plane = "G17"
                cycles.add("TRANSMIT")
                upper = re.sub(r"\bTRANSMIT\b", "", upper).strip()
            if re.search(r"\bTRAFOOF\b", upper):
                if polar_active:
                    polar_active = False
                    polar_uses_radial_x = False
                    if not is_mill:
                        cur_y = 0.0
                        plane = "G18"
                upper = re.sub(r"\bTRAFOOF\b", "", upper).strip()
            if re.search(r"\bTRAORI\b", upper):
                cycles.add("TRAORI")
                upper = re.sub(r"\bTRAORI\b", "", upper).strip()
            if not upper:
                continue

            # Sinumerik CYCLE800(...)
            m_c800 = re.search(r"CYCLE800\s*\(([^)]*)\)", upper)
            if m_c800:
                arg_str = m_c800.group(1).strip()
                cycles.add("CYCLE800")
                if not arg_str:
                    tilted_active = False
                    tilt_mat = np.eye(3, dtype=np.float64)
                    tilt_origin = (0.0, 0.0, 0.0)
                else:
                    parts = [p.strip().strip('"') for p in arg_str.split(",")]
                    if len(parts) >= 10:
                        try:
                            ox, oy, oz = float(parts[4]), float(parts[5]), float(parts[6])
                            rz, ry, rx = float(parts[7]), float(parts[8]), float(parts[9])
                            sh_x, sh_y, sh_z = _world_offset()
                            tilt_origin = (ox + sh_x, oy + sh_y, oz + sh_z)
                            tilt_mat = _mat_from_zyx(rz, ry, rx)
                            tilted_active = True
                            cur_x, cur_y, cur_z = 0.0, 0.0, 15.0
                            has_pos = True
                        except ValueError:
                            pass
                continue

            # Sinumerik CYCLE83(RTP, RFP, SDIS, DP, ...)
            m_c83 = re.search(r"CYCLE83\s*\(([^)]*)\)", upper)
            if m_c83:
                cycles.add("CYCLE83")
                parts = [p.strip() for p in m_c83.group(1).split(",")]
                if len(parts) >= 4:
                    try:
                        rtp = float(parts[0])
                        dp = float(parts[3])
                        motion_blocks += 1
                        hx = cur_x if (is_mill or tilted_active) else 0.0
                        hy = cur_y if (is_mill or tilted_active) else 0.0
                        _emit_frame("rapid", (hx, hy, rtp), line_no, is_cut=False)
                        _emit_frame("drill", (hx, hy, dp), line_no, is_cut=True)
                        _emit_frame("rapid", (hx, hy, rtp), line_no, is_cut=False)
                        cur_x, cur_y, cur_z = hx, hy, rtp
                        has_pos = True
                    except ValueError:
                        pass
                continue

            # Sinumerik CYCLE84(RTP, RFP, SDIS, DP, ...)
            m_c84 = re.search(r"CYCLE84\s*\(([^)]*)\)", upper)
            if m_c84:
                cycles.add("CYCLE84")
                parts = [p.strip() for p in m_c84.group(1).split(",")]
                if len(parts) >= 4:
                    try:
                        rtp = float(parts[0])
                        dp = float(parts[3])
                        motion_blocks += 1
                        hx = cur_x if (is_mill or tilted_active) else 0.0
                        hy = cur_y if (is_mill or tilted_active) else 0.0
                        _emit_frame("rapid", (hx, hy, rtp), line_no, is_cut=False)
                        _emit_frame("tap", (hx, hy, dp), line_no, is_cut=True)
                        _emit_frame("rapid", (hx, hy, rtp), line_no, is_cut=False)
                        cur_x, cur_y, cur_z = hx, hy, rtp
                        has_pos = True
                    except ValueError:
                        pass
                continue

            # Sinumerik CYCLE97(PIT, MPIT, SPL, FPL, DM1, DM2, ..., TDEP, ...)
            m_c97 = re.search(r"CYCLE97\s*\(([^)]*)\)", upper)
            if m_c97:
                cycles.add("CYCLE97")
                parts = [p.strip() for p in m_c97.group(1).split(",")]
                if len(parts) >= 9:
                    try:
                        z_start = float(parts[2])
                        z_end = float(parts[3])
                        dm = float(parts[4])
                        tdep = float(parts[8])
                        r_min = max(0.0, dm / 2.0 - tdep)
                        motion_blocks += 1
                        _emit_frame("rapid", (r_min, 0.0, z_start), line_no, is_cut=False)
                        _emit_frame("thread", (r_min, 0.0, z_end), line_no, is_cut=True)
                        cur_x, cur_z = r_min, z_end
                        has_pos = True
                    except ValueError:
                        pass
                continue

            if re.search(r"\bCYCLE832\b", upper):
                cycles.add("CYCLE832")
                continue

            if re.search(r"\b(?:COUPDEF|COUPON|COUPOF|WAITM|SETMS|LIMS|SPOS)\b", upper):
                if re.search(r"\bCOUPON\b", upper):
                    subspindle_sync_active = True
                    cycles.add("SUBSPINDLE_SYNC")
                elif re.search(r"\bCOUPOF\b", upper):
                    subspindle_sync_active = False
                m_spos = re.search(r"\bSPOS\s*=\s*([+-]?\d+(?:\.\d*)?)", upper)
                if m_spos:
                    cur_c = float(m_spos.group(1))
                continue

            # Sinumerik tool change T="T1"
            m_st = re.search(r'T\s*=\s*"?T?(\d+)"?', upper)
            if m_st and not re.search(r"\bG0?[0123]\b", upper):
                cur_tool = int(m_st.group(1))
                hint = _apply_tool_hint(cur_tool, line_no, _extract_comment_text(raw, dialect=dialect))
                tc_rec: dict[str, Any] = {"line": line_no, "tool": cur_tool, "nose_radius_mm": cur_nose_radius}
                if "diameter_mm" in hint:
                    tc_rec["diameter_mm"] = hint["diameter_mm"]
                    tc_rec["tool_radius_mm"] = hint["tool_radius_mm"]
                tool_changes.append(tc_rec)
                continue

            # Machine-coordinate safety retract SUPA / G53 / G28 / G30
            if re.search(r"\bSUPA\b", upper):
                continue

            # Parse all letter-value words on this ISO line
            words = _parse_iso_words(upper)
            if not words:
                continue

            g_vals = [v for k, v in words if k == "G"]
            m_vals = [int(round(v)) for k, v in words if k == "M"]
            word_map: dict[str, float] = {}
            for k, v in words:
                if k not in {"G", "M"}:
                    word_map[k] = v

            # Update spindle / feed / tool
            if "S" in word_map:
                cur_rpm = word_map["S"]
            if "F" in word_map and not any(
                (dialect not in {"sinumerik", "baltsystem"} and (abs(g - 71.0) < 1e-6 or abs(g - 72.0) < 1e-6))
                or abs(g - 76.0) < 1e-6
                or abs(g - 85.0) < 1e-6
                for g in g_vals
            ):
                cur_feed = word_map["F"]
            if "T" in word_map:
                t_val = word_map["T"]
                # Balt-System dotted format T01.01 -> integer tool 1
                if dialect == "baltsystem" or (0.0 < t_val < 100.0 and abs(t_val - round(t_val)) > 1e-4):
                    t_num = int(t_val)
                else:
                    t_raw = int(round(t_val))
                    t_num = t_raw // 100 if t_raw >= 100 else t_raw
                if t_num > 0:
                    cur_tool = t_num
                    g92_thread_active = False
                    hint = _apply_tool_hint(cur_tool, line_no, _extract_comment_text(raw, dialect=dialect))
                    tc_rec = {"line": line_no, "tool": cur_tool, "nose_radius_mm": cur_nose_radius}
                    if "diameter_mm" in hint:
                        tc_rec["diameter_mm"] = hint["diameter_mm"]
                        tc_rec["tool_radius_mm"] = hint["tool_radius_mm"]
                    tool_changes.append(tc_rec)

            # Subprogram return M99
            if 99 in m_vals:
                if stop_on_m99 or depth > 0:
                    return
                # At top level M99 ends linear scan (do not fall through into trailing subprograms)
                return

            # Subprogram call M98 P.. [L..] (Fanuc/HAAS/Mazak/Okuma/Syntec/Brother)
            if 98 in m_vals:
                cycles.add("M98")
                m_p_raw = re.search(r"\bP\s*0*(\d+)", upper)
                if m_p_raw is None or "P" not in word_map:
                    issues.append(
                        BackplotIssue(
                            severity="error",
                            line=line_no,
                            code="M98_MISSING_P",
                            message="M98 subprogram call missing P target program number",
                        )
                    )
                    continue
                p_digits = re.search(r"\bP\s*(\d+)", upper)
                p_str = p_digits.group(1) if p_digits else str(int(round(word_map["P"])))
                prog_num = int(round(word_map["P"]))
                reps = int(round(word_map["L"])) if "L" in word_map else 1

                # Support Fanuc packed Plllpppp format (e.g. M98 P00031000 => L3 O1000) when L is omitted
                if "L" not in word_map and prog_num not in subprogs and len(p_str) >= 5:
                    cand_prog = int(p_str[-4:])
                    cand_reps = int(p_str[:-4])
                    if cand_prog in subprogs and cand_reps >= 1:
                        prog_num = cand_prog
                        reps = cand_reps

                if reps <= 0:
                    continue
                if prog_num not in subprogs:
                    issues.append(
                        BackplotIssue(
                            severity="warning",
                            line=line_no,
                            code="SUBPROGRAM_NOT_FOUND",
                            message=f"Subprogram O{prog_num:04d} called by M98 was not found in NC file",
                        )
                    )
                    continue
                if depth >= max_call_depth:
                    issues.append(
                        BackplotIssue(
                            severity="error",
                            line=line_no,
                            code="SUBPROGRAM_RECURSION_LIMIT",
                            message=f"M98 P{prog_num} exceeded maximum subprogram nesting depth ({max_call_depth})",
                        )
                    )
                    aborted = True
                    return
                for _ in range(reps):
                    if aborted:
                        return
                    subprogram_calls += 1
                    _exec_iso_sequence(subprogs[prog_num], depth + 1, stop_on_m99=True)
                continue

            # HAAS local subprogram call M97 P.. [L..] -> N.. .. M99
            if 97 in m_vals:
                cycles.add("M97")
                if "P" not in word_map:
                    continue
                target_n = int(round(word_map["P"]))
                reps = int(round(word_map.get("L", 1.0)))
                if reps <= 0:
                    continue
                if target_n in seq_n_to_idx:
                    local_slice = seq[seq_n_to_idx[target_n] :]
                elif target_n in n_to_idx:
                    local_slice = all_indexed[n_to_idx[target_n] :]
                else:
                    issues.append(
                        BackplotIssue(
                            severity="warning",
                            line=line_no,
                            code="SUBPROGRAM_NOT_FOUND",
                            message=f"Local subprogram N{target_n} called by M97 was not found in NC file",
                        )
                    )
                    continue
                if depth >= max_call_depth:
                    issues.append(
                        BackplotIssue(
                            severity="error",
                            line=line_no,
                            code="SUBPROGRAM_RECURSION_LIMIT",
                            message=f"M97 P{target_n} exceeded maximum subprogram nesting depth ({max_call_depth})",
                        )
                    )
                    aborted = True
                    return
                for _ in range(reps):
                    if aborted:
                        return
                    subprogram_calls += 1
                    _exec_iso_sequence(local_slice, depth + 1, stop_on_m99=True)
                continue

            # Program end M30 / M02 — halt execution so trailing Oxxxx subprograms do not run twice
            if 30 in m_vals or 2 in m_vals:
                return

            # Handle Okuma LAP contour marker: N100 G81 .. G80
            if line_n_label is not None and line_n_label in okuma_lap_labels and any(abs(g - 81.0) < 1e-6 for g in g_vals):
                in_okuma_lap_contour = True
                cycles.add("G85_LAP")
                continue
            if in_okuma_lap_contour and any(abs(g - 80.0) < 1e-6 for g in g_vals):
                in_okuma_lap_contour = False
                continue

            # Track sub-spindle synchronization state (W axis becomes dedicated sub-spindle travel, not incremental Z)
            if 199 in m_vals:
                if "P" in word_map and abs(word_map["P"]) < 1e-6:
                    subspindle_sync_active = False
                else:
                    subspindle_sync_active = True
                    cycles.add("SUBSPINDLE_SYNC")
                continue
            if 151 in m_vals:
                subspindle_sync_active = True
                cycles.add("SUBSPINDLE_SYNC")
                continue
            if 150 in m_vals:
                subspindle_sync_active = False
                continue
            if any(abs(g - 114.1) < 1e-4 for g in g_vals):
                subspindle_sync_active = True
                cycles.add("SUBSPINDLE_SYNC")
                continue
            if any(abs(g - 114.0) < 1e-4 for g in g_vals):
                subspindle_sync_active = False
                continue

            # Track non-motion modal G-codes
            has_g53 = any(abs(g - 53.0) < 1e-6 for g in g_vals)
            has_g28 = any(abs(g - 28.0) < 1e-6 or abs(g - 30.0) < 1e-6 for g in g_vals)

            for g in g_vals:
                if abs(g - 90.0) < 1e-6:
                    abs_mode = True
                elif abs(g - 91.0) < 1e-6:
                    abs_mode = False
                elif abs(g - 98.0) < 1e-6:
                    canned_retract_mode = 98
                elif abs(g - 99.0) < 1e-6:
                    canned_retract_mode = 99
                elif abs(g - 17.0) < 1e-6:
                    plane = "G17"
                elif abs(g - 18.0) < 1e-6:
                    plane = "G18"
                elif abs(g - 19.0) < 1e-6:
                    plane = "G19"
                elif abs(g - 112.0) < 1e-6:
                    polar_active = True
                    polar_uses_radial_x = True  # HAAS G112 always programs X in radius!
                    plane = "G17"
                    cycles.add("G112")
                elif abs(g - 113.0) < 1e-6:
                    polar_active = False
                    polar_uses_radial_x = False
                    if not is_mill:
                        cur_y = 0.0
                        plane = "G18"
                elif abs(g - 12.1) < 1e-6:
                    polar_active = True
                    polar_uses_radial_x = False  # Fanuc/Mazak/Syntec/Brother G12.1 keeps diameter X on lathe
                    plane = "G17"
                    cycles.add("G12.1")
                elif abs(g - 13.1) < 1e-6:
                    polar_active = False
                    polar_uses_radial_x = False
                    if not is_mill:
                        cur_y = 0.0
                        plane = "G18"
                elif abs(g - 137.0) < 1e-6:
                    polar_active = True
                    polar_uses_radial_x = False  # Okuma G137 keeps diameter X on lathe
                    plane = "G17"
                    cycles.add("G137")
                elif abs(g - 136.0) < 1e-6:
                    polar_active = False
                    polar_uses_radial_x = False
                    if not is_mill:
                        cur_y = 0.0
                        plane = "G18"
                elif abs(g - 80.0) < 1e-6:
                    canned_drill_g = None
                    g92_thread_active = False
                elif abs(g - 69.0) < 1e-6:
                    tilted_active = False
                    tilt_mat = np.eye(3, dtype=np.float64)
                    tilt_origin = (0.0, 0.0, 0.0)
                elif abs(g - 54.1) < 1e-6:
                    p_ext = int(round(word_map.get("P", 1.0)))
                    new_wcs = f"G54.1 P{p_ext}"
                    cycles.add("G54.1")
                    if reset_g52_on_wcs_change:
                        g52_offset[0] = 0.0
                        g52_offset[1] = 0.0
                        g52_offset[2] = 0.0
                    active_wcs = new_wcs
                elif 54.0 <= g <= 59.0 and abs(g - round(g)) < 1e-6:
                    new_wcs = f"G{int(round(g))}"
                    if reset_g52_on_wcs_change:
                        g52_offset[0] = 0.0
                        g52_offset[1] = 0.0
                        g52_offset[2] = 0.0
                    active_wcs = new_wcs
                elif 505.0 <= g <= 599.0 and abs(g - round(g)) < 1e-6:
                    new_wcs = f"G{int(round(g))}"
                    if reset_g52_on_wcs_change:
                        g52_offset[0] = 0.0
                        g52_offset[1] = 0.0
                        g52_offset[2] = 0.0
                    active_wcs = new_wcs
                elif abs(g - 15.0) < 1e-6 and "H" in word_map:
                    h_wcs = int(round(word_map["H"]))
                    new_wcs = f"G15 H{h_wcs:02d}"
                    if reset_g52_on_wcs_change:
                        g52_offset[0] = 0.0
                        g52_offset[1] = 0.0
                        g52_offset[2] = 0.0
                    active_wcs = new_wcs
                elif abs(g - 41.0) < 1e-6:
                    cycles.add("G41")
                elif abs(g - 42.0) < 1e-6:
                    cycles.add("G42")
                elif abs(g - 187.0) < 1e-6:
                    cycles.add("G187")
                elif abs(g - 5.1) < 1e-6:
                    cycles.add("G05.1")
                elif abs(g - 43.4) < 1e-6:
                    cycles.add("G43.4")
                elif abs(g - 234.0) < 1e-6:
                    cycles.add("G234")
                elif abs(g - 169.0) < 1e-6:
                    cycles.add("G169")
                elif abs(g - 53.1) < 1e-6:
                    cycles.add("G53.1")
                elif abs(g - 85.0) < 1e-6:
                    cycles.add("G85")

            # Local Coordinate System Shift: G52 X.. Y.. Z.. (cancel with G52 X0 Y0 Z0)
            if any(abs(g - 52.0) < 1e-6 for g in g_vals):
                cycles.add("G52")
                x_div = _active_x_divisor()
                if "X" in word_map:
                    g52_offset[0] = word_map["X"] / x_div
                if "Y" in word_map:
                    g52_offset[1] = word_map["Y"]
                if "Z" in word_map:
                    g52_offset[2] = word_map["Z"]
                continue

            # Cancel G92 offset (G92.1)
            if any(abs(g - 92.1) < 1e-6 for g in g_vals):
                g92_offset[0] = 0.0
                g92_offset[1] = 0.0
                g92_offset[2] = 0.0
                continue

            # Work Coordinate System Preset G92 X.. Y.. Z.. (or Fanuc lathe Type A modal G92 X.. Z.. [R..] F.. threading)
            if any(abs(g - 92.0) < 1e-6 for g in g_vals):
                if (not is_mill) and "F" in word_map and ("X" in word_map or "U" in word_map or "Z" in word_map or "W" in word_map):
                    cycles.add("G92_THREAD")
                    canned_drill_g = None
                    x_div = _active_x_divisor()
                    ox, _, oz = _active_offset()
                    g92_thread_start_x = cur_x
                    g92_thread_start_z = cur_z
                    if "X" in word_map:
                        tx = (word_map["X"] / x_div + ox) if abs_mode else (cur_x + word_map["X"] / x_div)
                    elif "U" in word_map:
                        tx = cur_x + word_map["U"] / x_div
                    else:
                        tx = cur_x
                    if "Z" in word_map:
                        tz = (word_map["Z"] + oz) if abs_mode else (cur_z + word_map["Z"])
                    elif "W" in word_map:
                        tz = cur_z + word_map["W"]
                    else:
                        tz = cur_z
                    g92_thread_last_x = tx
                    g92_thread_z_end = tz
                    # Fanuc Type A G92 R is always specified as a radial taper increment (never diameter)
                    g92_thread_taper = float(word_map["R"]) if "R" in word_map else 0.0
                    g92_thread_active = True
                    motion_blocks += 1
                    if has_pos:
                        _emit_frame("rapid", (tx + g92_thread_taper, 0.0, g92_thread_start_z), line_no, is_cut=False)
                        _emit_frame("thread", (tx, 0.0, tz), line_no, is_cut=True)
                        _emit_frame("rapid", (g92_thread_start_x, 0.0, tz), line_no, is_cut=False)
                        _emit_frame("rapid", (g92_thread_start_x, 0.0, g92_thread_start_z), line_no, is_cut=False)
                        cur_x, cur_z = g92_thread_start_x, g92_thread_start_z
                    else:
                        _emit_frame("thread", (tx, 0.0, tz), line_no, is_cut=True)
                        cur_x, cur_z = tx, tz
                    has_pos = True
                    continue
                if any(ax in word_map for ax in ("X", "Y", "Z")):
                    cycles.add("G92")
                    x_div = _active_x_divisor()
                    if "X" in word_map:
                        g92_offset[0] = cur_x - (word_map["X"] / x_div) - g52_offset[0]
                    if "Y" in word_map:
                        g92_offset[1] = cur_y - word_map["Y"] - g52_offset[1]
                    if "Z" in word_map:
                        g92_offset[2] = cur_z - word_map["Z"] - g52_offset[2]
                continue

            # Update modal Group 01 motion (G00/G01/G02/G03/G32/G33) before G53/G28 skip;
            # per ISO 6983, any Group 01 motion automatically cancels an active canned drill or G92 thread cycle.
            motion_g_hit: Optional[int] = None
            for g in g_vals:
                gi = int(round(g))
                if abs(g - gi) < 1e-6 and gi in {0, 1, 2, 3, 32, 33}:
                    motion_g_hit = gi
                    canned_drill_g = None
                    g92_thread_active = False
                    if gi in {0, 1, 2, 3}:
                        modal_motion = gi
                    if gi in {32, 33}:
                        cycles.add(f"G{gi}")

            # 3+2 Tilted Working Plane: G68.2 X.. Y.. Z.. I.. J.. K..
            if any(abs(g - 68.2) < 1e-6 for g in g_vals):
                cycles.add("G68.2")
                ox = word_map.get("X", 0.0)
                oy = word_map.get("Y", 0.0)
                oz = word_map.get("Z", 0.0)
                ia = word_map.get("I", 0.0)
                jb = word_map.get("J", 0.0)
                kc = word_map.get("K", 0.0)
                sh_x, sh_y, sh_z = _world_offset()
                tilt_origin = (ox + sh_x, oy + sh_y, oz + sh_z)
                tilt_mat = _mat_from_zxz(ia, jb, kc)
                tilted_active = True
                cur_x, cur_y, cur_z = 0.0, 0.0, 15.0
                has_pos = True
                continue

            # Skip machine-coordinate retracts (G53 / G28 / G30) from cutting geometry
            # and cancel any active modal G92 threading cycle on retract.
            if has_g53 or has_g28:
                g92_thread_active = False
                continue

            # Skip dwell (G04), spindle clamp (G50), and Okuma G85 call header
            if any(
                abs(g - 4.0) < 1e-6
                or abs(g - 50.0) < 1e-6
                or abs(g - 85.0) < 1e-6
                for g in g_vals
            ):
                continue

            # Handle Fanuc/HAAS/Mazak/Syntec/Brother G70 P.. Q.. finishing cycle (NOT Sinumerik inch G70!)
            if dialect != "sinumerik" and any(abs(g - 70.0) < 1e-6 for g in g_vals):
                cycles.add("G70")
                if "P" in word_map and "Q" in word_map:
                    p_n = int(round(word_map["P"]))
                    q_n = int(round(word_map["Q"]))
                    contour_slice: Optional[list[tuple[int, str]]] = None
                    if p_n in seq_n_to_idx and q_n in seq_n_to_idx and seq_n_to_idx[p_n] <= seq_n_to_idx[q_n]:
                        contour_slice = seq[seq_n_to_idx[p_n] : seq_n_to_idx[q_n] + 1]
                    elif p_n in n_to_idx and q_n in n_to_idx and n_to_idx[p_n] <= n_to_idx[q_n]:
                        contour_slice = all_indexed[n_to_idx[p_n] : n_to_idx[q_n] + 1]
                    if contour_slice is not None:
                        if depth >= max_call_depth:
                            issues.append(
                                BackplotIssue(
                                    severity="error",
                                    line=line_no,
                                    code="SUBPROGRAM_RECURSION_LIMIT",
                                    message=f"G70 P{p_n} Q{q_n} exceeded maximum nesting depth ({max_call_depth})",
                                )
                            )
                            aborted = True
                            return
                        subprogram_calls += 1
                        _exec_iso_sequence(contour_slice, depth + 1, stop_on_m99=True)
                    else:
                        issues.append(
                            BackplotIssue(
                                severity="error",
                                line=line_no,
                                code="G70_CONTOUR_NOT_FOUND",
                                message=f"G70 contour range N{p_n}..N{q_n} not found or invalid order",
                            )
                        )
                continue

            # Handle G71 / G72 (Fanuc/HAAS rough cycle or Okuma compound threading cycle; NOT Sinumerik metric G71)
            if dialect != "sinumerik" and any(abs(g - 71.0) < 1e-6 or abs(g - 72.0) < 1e-6 for g in g_vals):
                is_g72 = any(abs(g - 72.0) < 1e-6 for g in g_vals)
                cycles.add("G72" if is_g72 else "G71")
                if not is_g72 and dialect == "okuma" and "X" in word_map and "Z" in word_map:
                    x_div = _active_x_divisor()
                    ox, _, oz = _active_offset()
                    tx = word_map["X"] / x_div + ox
                    tz = word_map["Z"] + oz
                    motion_blocks += 1
                    _emit_frame("thread", (tx, 0.0, tz), line_no, is_cut=True)
                    cur_x, cur_z = tx, tz
                    has_pos = True
                # For Fanuc/HAAS/Mazak/Brother/Syntec G71/G72, the contour N{P}..N{Q} blocks follow inline
                # and are parsed directly as actual motions!
                continue

            # Handle 2-block G76 threading cycle
            if any(abs(g - 76.0) < 1e-6 for g in g_vals):
                g92_thread_active = False
                cycles.add("G76")
                if "X" in word_map and "Z" in word_map:
                    x_div = _active_x_divisor()
                    ox, _, oz = _active_offset()
                    tx = word_map["X"] / x_div + ox
                    tz = word_map["Z"] + oz
                    motion_blocks += 1
                    _emit_frame("thread", (tx, 0.0, tz), line_no, is_cut=True)
                    cur_x, cur_z = tx, tz
                    has_pos = True
                continue

            # Canned drilling / tapping cycles: G81, G82, G83, G84, G74
            drill_g_hit = next(
                (int(round(g)) for g in g_vals if int(round(g)) in {81, 82, 83, 84, 74} and abs(g - round(g)) < 1e-6),
                None,
            )
            if drill_g_hit is not None:
                g92_thread_active = False
                if canned_drill_g is None:
                    canned_init_z = cur_z
                canned_drill_g = drill_g_hit
                cycles.add(f"G{drill_g_hit}")
                x_div = _active_x_divisor()
                ox, oy, oz = _active_offset()
                if abs_mode:
                    if "R" in word_map:
                        canned_r_plane = word_map["R"] + oz
                    if "Z" in word_map:
                        canned_z_bottom = word_map["Z"] + oz
                    hx = (word_map["X"] / x_div + ox) if "X" in word_map else (cur_x if (is_mill or tilted_active) else ox)
                    hy = (word_map["Y"] + oy) if "Y" in word_map else (cur_y if (is_mill or tilted_active) else oy)
                    r_abs = canned_r_plane
                    z_bot = canned_z_bottom
                else:
                    if "R" in word_map:
                        canned_r_inc = word_map["R"]
                    if "Z" in word_map:
                        canned_z_inc = word_map["Z"]
                    hx = cur_x + (word_map["X"] / x_div if "X" in word_map else 0.0)
                    hy = cur_y + (word_map["Y"] if "Y" in word_map else 0.0)
                    r_abs = canned_init_z + canned_r_inc
                    z_bot = r_abs + canned_z_inc
                    canned_r_plane = r_abs
                    canned_z_bottom = z_bot
                z_ret = canned_init_z if (canned_retract_mode == 98 and (is_mill or tilted_active) and has_pos) else r_abs
                motion_blocks += 1
                _emit_frame("rapid", (hx, hy, r_abs), line_no, is_cut=False)
                _emit_frame("tap" if drill_g_hit in {84, 74} else "drill", (hx, hy, z_bot), line_no, is_cut=True)
                _emit_frame("rapid", (hx, hy, z_ret), line_no, is_cut=False)
                cur_x, cur_y, cur_z = hx, hy, z_ret
                has_pos = True
                continue

            # Repeat active modal canned drill cycle on pure XY positioning lines
            if canned_drill_g is not None and motion_g_hit is None and ("X" in word_map or "Y" in word_map):
                x_div = _active_x_divisor()
                ox, oy, oz = _active_offset()
                if abs_mode:
                    hx = (word_map["X"] / x_div + ox) if "X" in word_map else cur_x
                    hy = (word_map["Y"] + oy) if "Y" in word_map else cur_y
                    r_abs = (word_map["R"] + oz) if "R" in word_map else canned_r_plane
                    z_bot = (word_map["Z"] + oz) if "Z" in word_map else canned_z_bottom
                else:
                    hx = cur_x + (word_map["X"] / x_div if "X" in word_map else 0.0)
                    hy = cur_y + (word_map["Y"] if "Y" in word_map else 0.0)
                    if "R" in word_map:
                        canned_r_inc = word_map["R"]
                    if "Z" in word_map:
                        canned_z_inc = word_map["Z"]
                    r_abs = canned_init_z + canned_r_inc
                    z_bot = r_abs + canned_z_inc
                z_ret = canned_init_z if (canned_retract_mode == 98 and (is_mill or tilted_active) and has_pos) else r_abs
                motion_blocks += 1
                _emit_frame("rapid", (hx, hy, r_abs), line_no, is_cut=False)
                _emit_frame("tap" if canned_drill_g in {84, 74} else "drill", (hx, hy, z_bot), line_no, is_cut=True)
                _emit_frame("rapid", (hx, hy, z_ret), line_no, is_cut=False)
                cur_x, cur_y, cur_z = hx, hy, z_ret
                has_pos = True
                continue

            # Repeat active modal Fanuc Type A G92 threading cycle on subsequent X../U../Z../W.. lines
            if (
                g92_thread_active
                and motion_g_hit is None
                and ("X" in word_map or "U" in word_map or "Z" in word_map or "W" in word_map)
            ):
                x_div = _active_x_divisor()
                ox, _, oz = _active_offset()
                if "X" in word_map:
                    tx = (word_map["X"] / x_div + ox) if abs_mode else (g92_thread_start_x + word_map["X"] / x_div)
                    g92_thread_last_x = tx
                elif "U" in word_map:
                    tx = g92_thread_start_x + word_map["U"] / x_div
                    g92_thread_last_x = tx
                else:
                    tx = g92_thread_last_x
                if "Z" in word_map:
                    tz = (word_map["Z"] + oz) if abs_mode else (g92_thread_start_z + word_map["Z"])
                    g92_thread_z_end = tz
                elif "W" in word_map:
                    tz = g92_thread_start_z + word_map["W"]
                    g92_thread_z_end = tz
                else:
                    tz = g92_thread_z_end
                if "R" in word_map:
                    g92_thread_taper = float(word_map["R"])
                motion_blocks += 1
                _emit_frame("rapid", (tx + g92_thread_taper, 0.0, g92_thread_start_z), line_no, is_cut=False)
                _emit_frame("thread", (tx, 0.0, tz), line_no, is_cut=True)
                _emit_frame("rapid", (g92_thread_start_x, 0.0, tz), line_no, is_cut=False)
                _emit_frame("rapid", (g92_thread_start_x, 0.0, g92_thread_start_z), line_no, is_cut=False)
                cur_x, cur_z = g92_thread_start_x, g92_thread_start_z
                has_pos = True
                continue

            # Check if any axis coordinate or arc parameter is present
            axis_keys = {"X", "Y", "Z", "U", "W", "A", "B", "C", "CR", "R", "I", "J", "K"}
            if not (axis_keys & set(word_map.keys())):
                continue
            # Ignore standalone G43/G43.4/G43.5 H.. Z.. tool length offset only if no motion & no Z
            if any(abs(g - 43.0) < 1e-6 for g in g_vals) and motion_g_hit is None and "Z" not in word_map:
                continue

            active_g = motion_g_hit if motion_g_hit is not None else modal_motion
            x_div = _active_x_divisor()
            ox, oy, oz = _active_offset()

            # Compute target position in active WCS (with G52/G92 shifts applied in G90)
            nx, ny, nz = cur_x, cur_y, cur_z
            if "X" in word_map:
                xv = word_map["X"] / x_div
                nx = (xv + ox) if abs_mode else (cur_x + xv)
            elif "U" in word_map and not is_mill:
                nx = cur_x + (word_map["U"] / x_div)

            if "Y" in word_map:
                yv = word_map["Y"]
                ny = (yv + oy) if abs_mode else (cur_y + yv)

            if "Z" in word_map:
                zv = word_map["Z"]
                nz = (zv + oz) if abs_mode else (cur_z + zv)
            elif "W" in word_map and not is_mill:
                if subspindle_sync_active:
                    # Dedicated sub-spindle W-axis positioning during handoff; leave turret Z untouched
                    if "X" not in word_map and "U" not in word_map and "Y" not in word_map:
                        continue
                else:
                    nz = cur_z + word_map["W"]

            if "A" in word_map:
                cur_a = word_map["A"] if abs_mode else (cur_a + word_map["A"])
            if "B" in word_map:
                cur_b = word_map["B"] if abs_mode else (cur_b + word_map["B"])
            if "C" in word_map:
                cv = word_map["C"]
                cur_c = cv if abs_mode else (cur_c + cv)
                # In G112 / G12.1 / G137 polar mode, C is the virtual Cartesian Y axis (mm)
                if polar_active and "Y" not in word_map:
                    ny = cur_c + oy

            start_pt = (cur_x, cur_y, cur_z)
            end_pt = (nx, ny, nz)

            if active_g in {2, 3}:
                motion_blocks += 1
                cw = active_g == 2
                r_val = word_map.get("CR", word_map.get("R"))
                ijk_rel: Optional[tuple[Optional[float], Optional[float], Optional[float]]] = None
                if r_val is None and any(k in word_map for k in ("I", "J", "K")):
                    ijk_rel = (word_map.get("I"), word_map.get("J"), word_map.get("K"))
                if not has_pos:
                    start_pt = end_pt
                arc_pts, arc_info, issue = _interpolate_arc_3d(
                    start_pt,
                    end_pt,
                    plane=plane,
                    cw=cw,
                    line_no=line_no,
                    r_val=r_val,
                    ijk_rel=ijk_rel,
                    subdiv_deg=arc_subdiv_deg,
                )
                arcs.append(arc_info)
                if issue:
                    issues.append(issue)
                m_lbl = "arc_cw" if cw else "arc_ccw"
                for ap in arc_pts:
                    _emit_frame(m_lbl, ap, line_no, is_cut=True, is_polar_frame=polar_active)
                cur_x, cur_y, cur_z = end_pt
                has_pos = True
            else:
                motion_blocks += 1
                if active_g == 0:
                    m_lbl = "rapid"
                    is_cut = False
                elif active_g in {32, 33}:
                    m_lbl = "thread"
                    is_cut = True
                else:
                    m_lbl = "linear"
                    is_cut = True
                _emit_frame(m_lbl, end_pt, line_no, is_cut=is_cut, is_polar_frame=polar_active)
                cur_x, cur_y, cur_z = end_pt
                has_pos = True

    _exec_iso_sequence(main_lines, depth=0, stop_on_m99=False)

    has_err = any(i.severity == "error" for i in issues)
    return BackplotResult(
        valid=not has_err,
        dialect=dialect,
        is_mill_3axis=is_mill,
        line_count=len(raw_lines),
        motion_blocks=motion_blocks,
        subprogram_calls=subprogram_calls,
        expanded_blocks=expanded_blocks,
        tool_changes=tool_changes,
        detected_tools=detected_tools,
        cycles_detected=sorted(cycles),
        arcs_count=len(arcs),
        arcs=arcs,
        bounds=_compute_bounds(all_pts),
        cutting_bounds=_compute_bounds(cut_pts),
        frames=frames,
        issues=issues,
    )


def _build_backplot_dexel_mesh(
    res: BackplotResult,
    stock_bounds: Optional[dict[str, float]] = None,
) -> None:
    """Populate optional 3D Rust Dexel material-removal mesh on a BackplotResult."""
    if not HAS_RUST_SIM or not res.frames:
        return
    b = res.cutting_bounds if res.cutting_bounds.has_points else res.bounds
    if not b.has_points:
        return

    if res.is_mill_3axis:
        pad_xy = 8.0
        x_min = float(stock_bounds["x_min"]) if (stock_bounds and "x_min" in stock_bounds) else (b.x_min - pad_xy)
        x_max = float(stock_bounds["x_max"]) if (stock_bounds and "x_max" in stock_bounds) else (b.x_max + pad_xy)
        y_min = float(stock_bounds["y_min"]) if (stock_bounds and "y_min" in stock_bounds) else (b.y_min - pad_xy)
        y_max = float(stock_bounds["y_max"]) if (stock_bounds and "y_max" in stock_bounds) else (b.y_max + pad_xy)
        z_min = float(stock_bounds["z_min"]) if (stock_bounds and "z_min" in stock_bounds) else (b.z_min - 5.0)
        z_max = float(stock_bounds["z_max"]) if (stock_bounds and "z_max" in stock_bounds) else (b.z_max + 2.0)
        if x_max - x_min < 10.0:
            cx = 0.5 * (x_min + x_max)
            x_min, x_max = cx - 20.0, cx + 20.0
        if y_max - y_min < 10.0:
            cy = 0.5 * (y_min + y_max)
            y_min, y_max = cy - 20.0, cy + 20.0
        if z_max - z_min < 4.0:
            z_min, z_max = z_max - 15.0, z_max + 2.0
        stock = _rust_sim.MillDexelStock(x_min, x_max, y_min, y_max, z_min, z_max, 84, 68)
        for i, f in enumerate(res.frames):
            prev = res.frames[i - 1] if (i > 0 and res.frames[i - 1].tool_number == f.tool_number) else f
            stock.apply_mill_segment(
                prev.x,
                prev.y,
                prev.z,
                f.x,
                f.y,
                f.z,
                max(f.tool_radius, 0.5),
                f.is_ball,
                f.motion == "rapid",
                f.op_id,
                i,
            )
        verts, idxs = stock.to_mesh()
        init_v = round(float(stock.initial_volume_mm3()), 2)
        rem_v = round(float(stock.removed_volume_mm3()), 2)
        fin_v = round(max(0.0, init_v - rem_v), 2)
        res.mesh_vertices = list(verts)
        res.mesh_indices = list(idxs)
        res.initial_volume_mm3 = init_v
        res.removed_volume_mm3 = rem_v
        res.final_volume_mm3 = fin_v
        res.removal_percent = round(100.0 * rem_v / max(init_v, 1.0), 2)
    else:
        z_lo = float(stock_bounds["z_min"]) if (stock_bounds and "z_min" in stock_bounds) else min(b.z_min - 5.0, -20.0)
        z_hi = float(stock_bounds["z_max"]) if (stock_bounds and "z_max" in stock_bounds) else max(b.z_max + 1.0, 2.0)
        max_r = float(stock_bounds["stock_radius"]) if (stock_bounds and "stock_radius" in stock_bounds) else max(abs(b.x_max) + 2.5, abs(b.x_min) + 2.5, 12.0)
        if z_hi - z_lo < 5.0:
            z_lo = z_hi - 30.0
        stock = _rust_sim.LatheDexelStock(z_lo, z_hi, max_r, 0.0, False, 160, 48)
        chuck_lim = z_lo - 20.0
        for i, f in enumerate(res.frames):
            prev = res.frames[i - 1] if (i > 0 and res.frames[i - 1].tool_number == f.tool_number) else f
            if f.motion == "drill":
                stock.apply_drill(max(z_hi, 2.0), f.z, max(f.tool_radius, 2.0), f.tip_angle_deg)
            elif f.is_polar:
                stock.apply_polar_mill_segment(
                    prev.x, prev.c, prev.z, f.x, f.c, f.z, max(f.tool_radius, 1.0), f.motion == "rapid", chuck_lim, f.op_id, i
                )
            else:
                stock.apply_turning_segment(
                    prev.x, prev.z, f.x, f.z, max(f.nose_radius, 0.2), f.motion == "rapid", False, chuck_lim, f.op_id, i
                )
        verts, idxs = stock.to_mesh()
        init_v = round(float(stock.initial_volume_mm3()), 2)
        fin_v = round(float(stock.current_volume_mm3()), 2)
        rem_v = round(max(0.0, init_v - fin_v), 2)
        res.mesh_vertices = list(verts)
        res.mesh_indices = list(idxs)
        res.initial_volume_mm3 = init_v
        res.removed_volume_mm3 = rem_v
        res.final_volume_mm3 = fin_v
        res.removal_percent = round(100.0 * rem_v / max(init_v, 1.0), 2)


def backplot_gcode(
    gcode: str,
    dialect: str = "auto",
    machine: Optional[MachineProfile] = None,
    include_mesh: bool = False,
    arc_subdiv_deg: float = 15.0,
    stock_bounds: Optional[dict[str, float]] = None,
    max_call_depth: int = 16,
    max_expanded_blocks: int = 50000,
    reset_g52_on_wcs_change: bool = False,
    filename: Optional[str] = None,
) -> BackplotResult:
    """Parse raw NC text independently and reconstruct 3D toolpath, arc checks, and optional Dexel mesh."""
    d_norm = dialect.strip().lower() if dialect else "auto"
    if not d_norm or d_norm == "auto":
        d_norm = detect_gcode_dialect(gcode, filename=filename)
    elif d_norm not in SUPPORTED_BACKPLOT_DIALECTS:
        raise ValueError(
            f"Unsupported G-code dialect '{dialect}'. "
            f"Supported dialects: {', '.join(SUPPORTED_BACKPLOT_DIALECTS)} or 'auto'."
        )

    if d_norm == "heidenhain":
        res = _backplot_heidenhain(
            gcode,
            machine=machine,
            arc_subdiv_deg=arc_subdiv_deg,
            max_call_depth=max_call_depth,
            max_expanded_blocks=max_expanded_blocks,
        )
    else:
        res = _backplot_iso(
            gcode,
            dialect=d_norm,
            machine=machine,
            arc_subdiv_deg=arc_subdiv_deg,
            max_call_depth=max_call_depth,
            max_expanded_blocks=max_expanded_blocks,
            reset_g52_on_wcs_change=reset_g52_on_wcs_change,
        )

    if include_mesh:
        _build_backplot_dexel_mesh(res, stock_bounds=stock_bounds)
    ct = estimate_gcode_cycle_time(gcode, machine=machine, dialect=d_norm)
    res.cycle_time = ct
    res.estimated_time_sec = ct.total_time_sec
    return res


def _extract_cldata_reference_points(
    setup_tp: SetupToolpath,
    machine: Optional[MachineProfile] = None,
) -> tuple[list[tuple[float, float, float]], int]:
    """Extract reference cutting-point cloud (in world coordinates) and motion count from source CLData."""
    pts: list[tuple[float, float, float]] = []
    motion_cnt = 0
    kin = machine.five_axis_kinematics if machine is not None else "AC_TABLE"
    is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS} if machine is not None else False

    for op in setup_tp.operations:
        cur_x, cur_y, cur_z, cur_c = 0.0, 0.0, 0.0, 0.0
        in_polar = False
        in_tilted = False
        tilt_origin = (0.0, 0.0, 0.0)
        tilt_mat = np.eye(3, dtype=np.float64)

        for b in op.blocks:
            m = b.motion
            if m == MotionType.POLAR_ON:
                in_polar = True
                continue
            if m == MotionType.POLAR_OFF:
                in_polar = False
                continue
            if m == MotionType.TILTED_PLANE_ON:
                in_tilted = True
                tilt_origin = (
                    0.0 if b.x is None else float(b.x),
                    0.0 if b.y is None else float(b.y),
                    0.0 if b.z is None else float(b.z),
                )
                ax_vec = (
                    b.tool_axis
                    if b.tool_axis is not None
                    else forward_tool_axis(b.a or 0.0, b.b or 0.0, b.c or 0.0, kin)
                )
                u, v, n = tilted_plane_basis(ax_vec)
                tilt_mat = np.column_stack([u, v, n])
                cur_x, cur_y, cur_z = 0.0, 0.0, 15.0
                continue
            if m == MotionType.TILTED_PLANE_OFF:
                in_tilted = False
                tilt_mat = np.eye(3, dtype=np.float64)
                tilt_origin = (0.0, 0.0, 0.0)
                continue

            if m == MotionType.DRILL_CYCLE and b.drill_cycle is not None:
                dc = b.drill_cycle
                motion_cnt += 1
                hx = float(b.x) if b.x is not None else (cur_x if (is_mill or in_tilted) else 0.0)
                hy = float(b.y) if b.y is not None else (cur_y if (is_mill or in_tilted) else 0.0)
                pts.append(_transform_point((hx, hy, dc.z_bottom), in_tilted, tilt_origin, tilt_mat))
                cur_x, cur_y, cur_z = hx, hy, dc.r_plane
                continue

            if m == MotionType.TAP_CYCLE and b.tap_cycle is not None:
                tc = b.tap_cycle
                motion_cnt += 1
                hx = float(b.x) if b.x is not None else (cur_x if (is_mill or in_tilted) else 0.0)
                hy = float(b.y) if b.y is not None else (cur_y if (is_mill or in_tilted) else 0.0)
                pts.append(_transform_point((hx, hy, tc.z_bottom), in_tilted, tilt_origin, tilt_mat))
                cur_x, cur_y, cur_z = hx, hy, tc.r_plane
                continue

            if m == MotionType.ROUGH_CYCLE and b.rough_cycle is not None:
                motion_cnt += 1
                for pr, pz in b.rough_cycle.profile_points:
                    pts.append((float(pr), 0.0, float(pz)))
                    cur_x, cur_z = float(pr), float(pz)
                continue

            if m == MotionType.THREAD_PASS and b.thread_cycle is not None and b.thread_cycle.use_g76:
                tc = b.thread_cycle
                motion_cnt += 1
                pts.append((tc.minor_diameter / 2.0, 0.0, tc.z_end))
                cur_x, cur_z = tc.minor_diameter / 2.0, tc.z_end
                continue

            if m not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW, MotionType.THREAD_PASS}:
                continue
            # Dedicated sub-spindle W-axis positioning does not move the cutting tool tip in (X, Y, Z)
            if b.w is not None and b.x is None and b.y is None and b.z is None:
                continue

            motion_cnt += 1
            nx = cur_x if b.x is None else float(b.x)
            ny = cur_y if b.y is None else float(b.y)
            nz = cur_z if b.z is None else float(b.z)
            nc = cur_c if b.c is None else float(b.c)
            if in_polar or b.is_polar_coords:
                ny = nc

            if m != MotionType.RAPID:
                if m in {MotionType.ARC_CW, MotionType.ARC_CCW} and (
                    b.r is not None or b.i is not None or b.j is not None or b.k is not None
                ):
                    arc_plane = "G17" if (is_mill or in_polar or in_tilted) else "G18"
                    ijk_c = (
                        (b.i, b.j, b.k)
                        if (b.i is not None or b.j is not None or b.k is not None)
                        else None
                    )
                    arc_pts, _a_info, _a_err = _interpolate_arc_3d(
                        (cur_x, cur_y, cur_z),
                        (nx, ny, nz),
                        plane=arc_plane,
                        cw=(m == MotionType.ARC_CW),
                        line_no=0,
                        r_val=b.r if ijk_c is None else None,
                        ijk_rel=ijk_c,
                    )
                    for ap in arc_pts:
                        pts.append(_transform_point(ap, in_tilted, tilt_origin, tilt_mat))
                else:
                    pts.append(_transform_point((nx, ny, nz), in_tilted, tilt_origin, tilt_mat))
            cur_x, cur_y, cur_z, cur_c = nx, ny, nz, nc

    return pts, motion_cnt


def _max_nearest_point_dist_mm(
    src_pts: list[tuple[float, float, float]],
    dst_pts: list[tuple[float, float, float]],
) -> float:
    """Compute max directed Euclidean distance from every point in `src_pts` to nearest point in `dst_pts`."""
    if not src_pts or not dst_pts:
        return 0.0
    a = np.asarray(src_pts, dtype=np.float64)
    b = np.asarray(dst_pts, dtype=np.float64)
    if len(a) > 1:
        keep_a = np.ones(len(a), dtype=bool)
        keep_a[1:] = np.any(np.abs(a[1:] - a[:-1]) > 1e-4, axis=1)
        a = a[keep_a]
    if len(b) > 1:
        keep_b = np.ones(len(b), dtype=bool)
        keep_b[1:] = np.any(np.abs(b[1:] - b[:-1]) > 1e-4, axis=1)
        b = b[keep_b]
    b_sq = np.sum(b * b, axis=1)[None, :]
    max_d2 = 0.0
    chunk = 256
    for start in range(0, len(a), chunk):
        ac = a[start : start + chunk]
        a_sq = np.sum(ac * ac, axis=1)[:, None]
        d2 = np.maximum(0.0, a_sq + b_sq - 2.0 * (ac @ b.T))
        cur_max = float(np.max(np.min(d2, axis=1)))
        if cur_max > max_d2:
            max_d2 = cur_max
    return math.sqrt(max_d2)


def compare_backplot_to_toolpath(
    backplot: BackplotResult,
    setup_tp: SetupToolpath,
    machine: Optional[MachineProfile] = None,
    pos_tol_mm: float = 1.25,
) -> BackplotComparisonReport:
    """Cross-verify backplotted NC trajectory against source CLData (`SetupToolpath`).

    Detects:
      - Broken arcs (`ARC_RADIUS_TOO_SMALL`, `ARC_CENTER_MISMATCH`, `ARC_ZERO_RADIUS`)
      - 2x diameter/radius scaling errors on X (e.g. forgotten DIAMOF or G112 scaling bug)
      - Sign inversions on X, Y, or Z
      - Dropped motion blocks / truncated NC output (`BACKPLOT_EMPTY`, `BACKPLOT_DROPPED_MOTIONS`)
      - Interior 3D geometry / arc-direction (`G02` vs `G03`) deviations (`TRAJECTORY_GEOMETRY_MISMATCH`)
      - Bounding-box mismatches across X, Y, Z beyond `pos_tol_mm`
    """
    issues: list[BackplotComparisonIssue] = []
    cl_pts, cl_motion_cnt = _extract_cldata_reference_points(setup_tp, machine=machine)
    cl_bounds = _compute_bounds(cl_pts)
    bp_bounds = backplot.cutting_bounds if backplot.cutting_bounds.has_points else backplot.bounds
    has_rough_cycle = any(
        b.motion == MotionType.ROUGH_CYCLE for op in setup_tp.operations for b in op.blocks
    )

    arc_errors = sum(
        1 for i in backplot.issues
        if i.severity == "error" and i.code.startswith("ARC_")
    )
    if arc_errors > 0:
        issues.append(
            BackplotComparisonIssue(
                severity="error",
                code="BACKPLOT_ARC_ERROR",
                message=f"Backplotter detected {arc_errors} invalid arc(s) in generated G-code",
            )
        )

    other_errors = [i for i in backplot.issues if i.severity == "error" and not i.code.startswith("ARC_")]
    for err in other_errors:
        issues.append(
            BackplotComparisonIssue(
                severity="error",
                code=f"BACKPLOT_{err.code}",
                message=f"Line {err.line}: {err.message}",
            )
        )

    if cl_motion_cnt > 0 and backplot.motion_blocks == 0:
        issues.append(
            BackplotComparisonIssue(
                severity="error",
                code="BACKPLOT_EMPTY",
                message=f"CLData has {cl_motion_cnt} motions but backplotted G-code produced 0 motions",
            )
        )
    elif not has_rough_cycle and cl_motion_cnt >= 4 and backplot.motion_blocks < max(2, int(cl_motion_cnt * 0.5)):
        issues.append(
            BackplotComparisonIssue(
                severity="error",
                code="BACKPLOT_DROPPED_MOTIONS",
                message=(
                    f"Backplotted G-code retained only {backplot.motion_blocks} motions "
                    f"out of {cl_motion_cnt} CLData motions"
                ),
                expected=float(cl_motion_cnt),
                actual=float(backplot.motion_blocks),
                delta=float(cl_motion_cnt - backplot.motion_blocks),
            )
        )

    dx_max = 0.0
    dy_max = 0.0
    dz_max = 0.0
    traj_dev_mm = 0.0

    if cl_bounds.has_points and bp_bounds.has_points:
        # Check X, Y, Z bounds against CLData with strict pos_tol_mm (no 4mm blind spot on ROUGH_CYCLE)
        axis_specs = [
            ("X", cl_bounds.x_min, cl_bounds.x_max, bp_bounds.x_min, bp_bounds.x_max),
            ("Y", cl_bounds.y_min, cl_bounds.y_max, bp_bounds.y_min, bp_bounds.y_max),
            ("Z", cl_bounds.z_min, cl_bounds.z_max, bp_bounds.z_min, bp_bounds.z_max),
        ]
        for axis_name, c_min, c_max, b_min, b_max in axis_specs:
            # Skip Y check on pure 2-axis lathes if neither CLData nor backplot uses Y
            if axis_name == "Y" and abs(c_min) < 1e-3 and abs(c_max) < 1e-3 and abs(b_min) < 1e-3 and abs(b_max) < 1e-3:
                continue
            d_min = abs(b_min - c_min)
            d_max = abs(b_max - c_max)
            d_axis = max(d_min, d_max)
            if axis_name == "X":
                dx_max = round(d_axis, 4)
            elif axis_name == "Y":
                dy_max = round(d_axis, 4)
            else:
                dz_max = round(d_axis, 4)

            if d_axis > pos_tol_mm:
                # Diagnose specific failure class: sign inversion vs 2x diameter/radius scaling error
                c_mid = 0.5 * (c_min + c_max)
                b_mid = 0.5 * (b_min + b_max)
                if abs(c_mid) > 2.0 and (c_mid * b_mid < 0.0) and abs(b_mid + c_mid) <= max(2.0, abs(c_mid) * 0.25):
                    code = f"{axis_name}_SIGN_INVERSION"
                    msg = (
                        f"{axis_name}-axis sign inversion detected: CLData [{c_min:.3f}, {c_max:.3f}] "
                        f"vs Backplot [{b_min:.3f}, {b_max:.3f}]"
                    )
                elif axis_name == "X" and c_max > 2.0 and (
                    abs((b_max / c_max) - 2.0) < 0.18 or abs((b_max / c_max) - 0.5) < 0.12
                ):
                    code = "X_DIAMETER_SCALE_MISMATCH"
                    msg = (
                        f"X-axis 2x diameter/radius scaling mismatch: CLData X_max={c_max:.3f} "
                        f"vs Backplot X_max={b_max:.3f} (ratio={b_max / c_max:.3f})"
                    )
                else:
                    code = f"{axis_name}_BOUNDS_MISMATCH"
                    msg = (
                        f"{axis_name}-axis bounds mismatch ({d_axis:.3f} mm > tol {pos_tol_mm:.2f} mm): "
                        f"CLData [{c_min:.3f}, {c_max:.3f}] vs Backplot [{b_min:.3f}, {b_max:.3f}]"
                    )
                issues.append(
                    BackplotComparisonIssue(
                        severity="error",
                        code=code,
                        message=msg,
                        axis=axis_name,
                        expected=round(c_max if d_max >= d_min else c_min, 4),
                        actual=round(b_max if d_max >= d_min else b_min, 4),
                        delta=round(d_axis, 4),
                    )
                )

        # Bidirectional 3D cutting-point cloud check catches interior arc inversions (G02 vs G03),
        # dropped pockets/holes inside the bounding box, and symmetric sign flips.
        # (Skip only for Sinumerik expanded roughing cycles which legitimately synthesize extra stock passes.)
        if not (has_rough_cycle and backplot.dialect == "sinumerik"):
            bp_cut_pts = [(f.x, f.y, f.z) for f in backplot.frames if f.motion != "rapid"]
            if not bp_cut_pts:
                bp_cut_pts = [(f.x, f.y, f.z) for f in backplot.frames]
            if cl_pts and bp_cut_pts:
                d_cl_to_bp = _max_nearest_point_dist_mm(cl_pts, bp_cut_pts)
                d_bp_to_cl = _max_nearest_point_dist_mm(bp_cut_pts, cl_pts)
                traj_dev_mm = round(max(d_cl_to_bp, d_bp_to_cl), 4)
                if traj_dev_mm > pos_tol_mm and not any(
                    i.code.endswith(("_SIGN_INVERSION", "_SCALE_MISMATCH", "_BOUNDS_MISMATCH"))
                    for i in issues
                ):
                    issues.append(
                        BackplotComparisonIssue(
                            severity="error",
                            code="TRAJECTORY_GEOMETRY_MISMATCH",
                            message=(
                                f"3D trajectory geometry deviates by {traj_dev_mm:.3f} mm "
                                f"(CL->BP={d_cl_to_bp:.3f} mm, BP->CL={d_bp_to_cl:.3f} mm > tol {pos_tol_mm:.2f} mm)"
                            ),
                            delta=traj_dev_mm,
                        )
                    )

    passed = not any(i.severity == "error" for i in issues)
    return BackplotComparisonReport(
        passed=passed,
        dialect=backplot.dialect,
        setup_id=setup_tp.setup_id,
        cldata_motion_count=cl_motion_cnt,
        backplot_motion_count=backplot.motion_blocks,
        x_bounds_delta_mm=dx_max,
        y_bounds_delta_mm=dy_max,
        z_bounds_delta_mm=dz_max,
        trajectory_max_dev_mm=traj_dev_mm,
        arc_errors=arc_errors,
        issues=issues,
    )
