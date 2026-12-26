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
    tool_changes: list[dict[str, Any]] = Field(default_factory=list)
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


def detect_gcode_dialect(gcode: str) -> str:
    """Heuristically identify CNC controller dialect from raw NC program text."""
    upper = gcode.upper()
    if "BEGIN PGM" in upper or "TOOL CALL" in upper or "CYCL DEF" in upper or "PLANE SPATIAL" in upper:
        return "heidenhain"
    if any(tok in upper for tok in ("DIAMON", "DIAMOF", "TRANSMIT", "CYCLE83", "CYCLE800", "TRAORI", "SUPA", "CR=")):
        return "sinumerik"
    if re.search(r"\bG85\s+N\d+", upper) or any(tok in upper for tok in ("G137", "G169", "G131", "OSP-P300")):
        return "okuma"
    if any(tok in upper for tok in ("G112", "G234", "G187", "M154", "HAAS")):
        return "haas"
    if any(tok in upper for tok in ("BROTHER", "SPEEDIO", "M298")):
        return "brother"
    if "SYNTEC" in upper:
        return "syntec"
    if any(tok in upper for tok in ("MAZAK", "SMOOTHX", "INTEGREX")):
        return "mazak"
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
    if dialect != "sinumerik":
        lathe_tokens = (*lathe_tokens, r"\bG71\b")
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


def _parse_iso_words(code: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for m in _ISO_WORD_RE.finditer(code.upper()):
        out.append((m.group(1), float(m.group(2))))
    return out


def _backplot_heidenhain(
    gcode: str,
    machine: Optional[MachineProfile] = None,
    arc_subdiv_deg: float = 15.0,
) -> BackplotResult:
    """Backplot Heidenhain TNC 640 / iTNC 530 Klartext programs into 3D frames."""
    raw_lines = gcode.splitlines()
    issues: list[BackplotIssue] = []
    arcs: list[BackplotArcInfo] = []
    frames: list[SimulationFrame] = []
    tool_changes: list[dict[str, Any]] = []
    cycles: set[str] = set()
    all_pts: list[tuple[float, float, float]] = []
    cut_pts: list[tuple[float, float, float]] = []

    cur = (0.0, 0.0, 0.0)
    cur_a, cur_b, cur_c = 0.0, 0.0, 0.0
    cur_tool = 1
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

    def _hh_plane() -> str:
        if spindle_axis == "Y":
            return "G18"
        if spindle_axis == "X":
            return "G19"
        return "G17"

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
        p_top = _transform_point((cur[0], cur[1], z_r), tilted_active, tilt_origin, tilt_mat)
        p_bot = _transform_point((cur[0], cur[1], z_bot), tilted_active, tilt_origin, tilt_mat)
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
                tool_radius=4.0,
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

    for line_no, raw in enumerate(raw_lines, start=1):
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

        if upper.startswith(("BEGIN PGM", "END PGM", "BLK FORM", "STOP", "M30", "M02", "M2")):
            continue

        m_tc = re.match(r"TOOL\s+CALL\s+(\d+)(?:\s+([XYZ]))?(?:.*?S([+-]?\d+(?:\.\d*)?))?", upper)
        if m_tc:
            cur_tool = int(m_tc.group(1))
            if m_tc.group(2):
                spindle_axis = m_tc.group(2)
            if m_tc.group(3):
                cur_rpm = float(m_tc.group(3))
            tool_changes.append({"line": line_no, "tool": cur_tool, "rpm": cur_rpm})
            continue

        if "CYCL DEF 7.0" in upper:
            cycles.add("CYCL7")
            continue
        if re.match(r"CYCL\s+DEF\s+7\.[123]\b", upper):
            coords = {ax: float(val) for ax, val in _HH_COORD_RE.findall(upper)}
            if "X" in coords:
                datum_shift[0] = coords["X"]
            if "Y" in coords:
                datum_shift[1] = coords["Y"]
            if "Z" in coords:
                datum_shift[2] = coords["Z"]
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
                wpt = _transform_point(cur, tilted_active, tilt_origin, tilt_mat)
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
                    _emit_frame(m_lbl, _transform_point(ap, tilted_active, tilt_origin, tilt_mat), line_no, is_cut=True)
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
                _emit_frame(m_lbl, _transform_point(ap, tilted_active, tilt_origin, tilt_mat), line_no, is_cut=True)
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
            wpt = _transform_point(cur, tilted_active, tilt_origin, tilt_mat)
            _emit_frame("rapid" if is_rapid else "linear", wpt, line_no, is_cut=(not is_rapid))
            if has_m99 and active_cycle:
                _exec_active_cycle(line_no)

    has_err = any(i.severity == "error" for i in issues)
    return BackplotResult(
        valid=not has_err,
        dialect="heidenhain",
        is_mill_3axis=True,
        line_count=len(raw_lines),
        motion_blocks=motion_blocks,
        tool_changes=tool_changes,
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
) -> BackplotResult:
    """Backplot ISO G-code (HAAS, Fanuc, Sinumerik, Mazak, Okuma, Brother, Syntec) into 3D frames."""
    raw_lines = gcode.splitlines()
    issues: list[BackplotIssue] = []
    arcs: list[BackplotArcInfo] = []
    frames: list[SimulationFrame] = []
    tool_changes: list[dict[str, Any]] = []
    cycles: set[str] = set()
    all_pts: list[tuple[float, float, float]] = []
    cut_pts: list[tuple[float, float, float]] = []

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

    # Pre-scan Okuma G85 labels & Fanuc/HAAS G71 P.. Q.. blocks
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
    cur_rpm = 0.0
    cur_feed = 0.0
    has_pos = False
    motion_blocks = 0

    def _active_x_divisor() -> float:
        if is_mill or tilted_active:
            return 1.0
        if polar_active and polar_uses_radial_x:
            return 1.0
        return 2.0 if diam_mode else 1.0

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
        frames.append(
            SimulationFrame(
                op_id=f"nc_T{cur_tool:02d}",
                op_name=f"NC Tool T{cur_tool:02d}",
                tool_number=cur_tool,
                live_tool=(is_mill or is_polar_frame or tilted_active),
                is_polar=is_polar_frame,
                tool_radius=4.0 if (is_mill or is_polar_frame or tilted_active) else 0.4,
                nose_radius=0.4,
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

    for line_no, raw in enumerate(raw_lines, start=1):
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
                # CYCLE800(1,"TABLE",100000,57,ox,oy,oz,rz,ry,rx,...)
                if len(parts) >= 10:
                    try:
                        ox, oy, oz = float(parts[4]), float(parts[5]), float(parts[6])
                        rz, ry, rx = float(parts[7]), float(parts[8]), float(parts[9])
                        tilt_origin = (ox, oy, oz)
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
            m_spos = re.search(r"\bSPOS\s*=\s*([+-]?\d+(?:\.\d*)?)", upper)
            if m_spos:
                cur_c = float(m_spos.group(1))
            continue

        # Sinumerik tool change T="T1"
        m_st = re.search(r'T\s*=\s*"?T?(\d+)"?', upper)
        if m_st and not re.search(r"\bG0?[0123]\b", upper):
            cur_tool = int(m_st.group(1))
            tool_changes.append({"line": line_no, "tool": cur_tool})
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
            (dialect != "sinumerik" and abs(g - 71.0) < 1e-6)
            or abs(g - 76.0) < 1e-6
            or abs(g - 85.0) < 1e-6
            for g in g_vals
        ):
            cur_feed = word_map["F"]
        if "T" in word_map:
            t_raw = int(round(word_map["T"]))
            t_num = t_raw // 100 if t_raw >= 100 else t_raw
            if t_num > 0:
                cur_tool = t_num
                tool_changes.append({"line": line_no, "tool": cur_tool})

        # Handle Okuma LAP contour marker: N100 G81 .. G80
        if line_n_label is not None and line_n_label in okuma_lap_labels and any(abs(g - 81.0) < 1e-6 for g in g_vals):
            in_okuma_lap_contour = True
            cycles.add("G85_LAP")
            continue
        if in_okuma_lap_contour and any(abs(g - 80.0) < 1e-6 for g in g_vals):
            in_okuma_lap_contour = False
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
            elif abs(g - 69.0) < 1e-6:
                tilted_active = False
                tilt_mat = np.eye(3, dtype=np.float64)
                tilt_origin = (0.0, 0.0, 0.0)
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

        # Update modal Group 01 motion (G00/G01/G02/G03/G32/G33) before G53/G28 skip;
        # per ISO 6983, any Group 01 motion automatically cancels an active canned drill cycle.
        motion_g_hit: Optional[int] = None
        for g in g_vals:
            gi = int(round(g))
            if abs(g - gi) < 1e-6 and gi in {0, 1, 2, 3, 32, 33}:
                motion_g_hit = gi
                canned_drill_g = None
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
            tilt_origin = (ox, oy, oz)
            tilt_mat = _mat_from_zxz(ia, jb, kc)
            tilted_active = True
            cur_x, cur_y, cur_z = 0.0, 0.0, 15.0
            has_pos = True
            continue

        # Skip machine-coordinate retracts (G53 / G28 / G30) from cutting geometry
        if has_g53 or has_g28:
            continue

        # Skip dwell (G04), coordinate preset (G50/G92), G85 call, and Fanuc G70 finish cycle
        # (In Sinumerik, G70/G71 are inch/metric unit codes and must NOT discard motion on the block!)
        if any(
            abs(g - 4.0) < 1e-6
            or abs(g - 50.0) < 1e-6
            or abs(g - 92.0) < 1e-6
            or abs(g - 85.0) < 1e-6
            or (dialect != "sinumerik" and abs(g - 70.0) < 1e-6)
            for g in g_vals
        ):
            continue

        # Handle G71 (Fanuc/HAAS rough cycle or Okuma compound threading cycle; NOT Sinumerik metric G71)
        if dialect != "sinumerik" and any(abs(g - 71.0) < 1e-6 for g in g_vals):
            cycles.add("G71")
            if dialect == "okuma" and "X" in word_map and "Z" in word_map:
                x_div = _active_x_divisor()
                tx = word_map["X"] / x_div
                tz = word_map["Z"]
                motion_blocks += 1
                _emit_frame("thread", (tx, 0.0, tz), line_no, is_cut=True)
                cur_x, cur_z = tx, tz
                has_pos = True
            # For Fanuc/HAAS/Mazak/Brother/Syntec G71, the contour N{P}..N{Q} blocks follow inline
            # and are parsed directly as actual motions!
            continue

        # Handle 2-block G76 threading cycle
        if any(abs(g - 76.0) < 1e-6 for g in g_vals):
            cycles.add("G76")
            if "X" in word_map and "Z" in word_map:
                x_div = _active_x_divisor()
                tx = word_map["X"] / x_div
                tz = word_map["Z"]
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
            if canned_drill_g is None:
                canned_init_z = cur_z
            canned_drill_g = drill_g_hit
            cycles.add(f"G{drill_g_hit}")
            x_div = _active_x_divisor()
            if abs_mode:
                if "R" in word_map:
                    canned_r_plane = word_map["R"]
                if "Z" in word_map:
                    canned_z_bottom = word_map["Z"]
                hx = (word_map["X"] / x_div) if "X" in word_map else (cur_x if (is_mill or tilted_active) else 0.0)
                hy = word_map["Y"] if "Y" in word_map else (cur_y if (is_mill or tilted_active) else 0.0)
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
            if abs_mode:
                hx = (word_map["X"] / x_div) if "X" in word_map else cur_x
                hy = word_map["Y"] if "Y" in word_map else cur_y
                r_abs = word_map.get("R", canned_r_plane)
                z_bot = word_map.get("Z", canned_z_bottom)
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

        # Check if any axis coordinate or arc parameter is present
        axis_keys = {"X", "Y", "Z", "U", "W", "A", "B", "C", "CR", "R", "I", "J", "K"}
        if not (axis_keys & set(word_map.keys())):
            continue
        # Ignore standalone G43/G43.4/G43.5 H.. Z.. tool length offset only if no motion & no Z
        if any(abs(g - 43.0) < 1e-6 for g in g_vals) and motion_g_hit is None and "Z" not in word_map:
            continue
        # Ignore pure spindle/M-code lines with unrelated words (e.g. M30)
        if 30 in m_vals or 2 in m_vals:
            continue

        active_g = motion_g_hit if motion_g_hit is not None else modal_motion
        x_div = _active_x_divisor()

        # Compute target position in active local coordinate system
        nx, ny, nz = cur_x, cur_y, cur_z
        if "X" in word_map:
            xv = word_map["X"] / x_div
            nx = xv if abs_mode else (cur_x + xv)
        elif "U" in word_map and not is_mill:
            nx = cur_x + (word_map["U"] / x_div)

        if "Y" in word_map:
            yv = word_map["Y"]
            ny = yv if abs_mode else (cur_y + yv)

        if "Z" in word_map:
            zv = word_map["Z"]
            nz = zv if abs_mode else (cur_z + zv)
        elif "W" in word_map and not is_mill:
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
                ny = cur_c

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

    has_err = any(i.severity == "error" for i in issues)
    return BackplotResult(
        valid=not has_err,
        dialect=dialect,
        is_mill_3axis=is_mill,
        line_count=len(raw_lines),
        motion_blocks=motion_blocks,
        tool_changes=tool_changes,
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
) -> BackplotResult:
    """Parse raw NC text independently and reconstruct 3D toolpath, arc checks, and optional Dexel mesh."""
    d_norm = dialect.strip().lower() if dialect else "auto"
    if not d_norm or d_norm == "auto":
        d_norm = detect_gcode_dialect(gcode)
    elif d_norm not in SUPPORTED_BACKPLOT_DIALECTS:
        raise ValueError(
            f"Unsupported G-code dialect '{dialect}'. "
            f"Supported dialects: {', '.join(SUPPORTED_BACKPLOT_DIALECTS)} or 'auto'."
        )

    if d_norm == "heidenhain":
        res = _backplot_heidenhain(gcode, machine=machine, arc_subdiv_deg=arc_subdiv_deg)
    else:
        res = _backplot_iso(gcode, dialect=d_norm, machine=machine, arc_subdiv_deg=arc_subdiv_deg)

    if include_mesh:
        _build_backplot_dexel_mesh(res, stock_bounds=stock_bounds)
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
