"""CIMCO Edit / VERICUT Light Mode: Universal 9-Controller NC Backplot, Live Telemetry & G-Code Diff.

Provides:
1. `inspect_external_nc` (`CimcoInspectSpec -> CimcoInspectResult`):
   - Imports & backplots any external CNC program (`.nc`, `.tap`, `.mpf`, `.h`, `.eia`, `.min`, `.cnc`)
     across all 9 supported controllers (`fanuc`, `haas`, `sinumerik`, `heidenhain`, `mazak`, `okuma`,
     `brother`, `syntec`, `baltsystem`).
   - Builds a bidirectional mapping between 1-based source NC lines and 3D toolpath segments
     (`line_to_segments` & per-segment `source_line`), supporting Step Forward / Step Back playback.
   - Computes per-segment live shop-floor telemetry: `X/Y/Z/A/B/C`, `F`, `S`, `T`, instantaneous
     Kienzle cutting power (`power_kw`), active RTCP/comp state, cumulative cycle time, and
     Fanuc Macro B variable trace (`#100..#531`).
   - Runs independent ISO-6983 verification and optional Rust 5X `TriDexelStock` IPW & collision checks.
2. `diff_nc_programs` (`CimcoDiffSpec -> CimcoDiffResult`):
   - Compares two NC program revisions line-by-line (`unified_diff` + structured line hunks) AND
     geometrically/technologically: cycle-time delta (sec & %), cutting/rapid path delta (mm),
     peak spindle power delta (kW), and 3D toolpath spatial deviation (`max`/`mean` mm).
"""

from __future__ import annotations

import difflib
import math
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opencam.cam.cutting_physics import CuttingPhysicsSpec, compute_kienzle_forces
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.postprocessors.verifier import verify_gcode
from opencam.simulation.gcode_simulator import (
    MAX_SIM_GCODE_CHARS,
    MAX_SIM_GCODE_LINES,
    GCodeDialect,
    GCodeSimSpec,
    simulate_gcode_kinematic,
)

_CIMCO_CRITICAL_VERIFIER_CODES: frozenset[str] = frozenset(
    {
        "TAP_FEED_RPM_MISMATCH",
        "TAP_RPM_MISMATCH",
        "TAP_INVERSE_TIME_MODE",
        "TAP_ZERO_SPINDLE_RPM",
        "TAP_MISSING_FEED",
        "BROTHER_TAP_INVALID_PITCH",
        "BROTHER_TAP_ZERO_RPM",
        "BROTHER_TAP_MISSING_PITCH",
        "CYCLE84_ZERO_RPM",
        "CYCLE84_INVALID_PITCH",
        "SPINDLE_STOPPED_DURING_CUT",
        "G93_MISSING_INLINE_F",
        "G93_UNBALANCED_NO_G94",
        "G71_MISSING_PQ_LABEL",
        "G71_REVERSED_PQ_LABEL",
        "MISSING_TOOL_CHANGE_M06",
        "TOOL_OFFSET_MISMATCH",
    }
)

MAX_LIVE_EDIT_GCODE_CHARS = 512_000
MAX_LIVE_EDIT_GCODE_LINES = 15_000

SUPPORTED_NC_EXTENSIONS: tuple[str, ...] = (
    ".nc",
    ".tap",
    ".mpf",
    ".h",
    ".eia",
    ".min",
    ".cnc",
    ".iso",
    ".txt",
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
class CimcoSegment(BaseModel):
    """Single 3D motion segment with bidirectional NC-line linkage and live telemetry."""

    index: int
    source_line: int
    line_no: int = 1
    gcode_text: str
    motion: str  # rapid | linear | arc_cw | arc_ccw | cycle_drill
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    length_mm: float
    a_deg: float = 0.0
    b_deg: float = 0.0
    c_deg: float = 0.0
    tool_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    tool_number: int = 1
    feed_mm_min: float = 0.0
    rpm: float = 0.0
    power_kw: float = 0.0
    rtcp_active: bool = False
    tilted_plane_active: bool = False
    comp_mode: str = "G40"
    comp_3d_active: bool = False
    surface_normal: Optional[tuple[float, float, float]] = None
    g_modes: list[str] = Field(default_factory=list)
    cumulative_time_sec: float = 0.0
    variables_snapshot: dict[str, float] = Field(default_factory=dict)


class CimcoInspectSpec(BaseModel):
    """Input configuration for CIMCO / VERICUT Light universal NC inspection."""

    model_config = ConfigDict(allow_inf_nan=False)

    gcode: str = Field(min_length=1, max_length=MAX_SIM_GCODE_CHARS)
    filename: str = Field(default="program.nc", max_length=256)
    dialect: GCodeDialect = "auto"
    material_key: str = "steel_45"
    tool_diameter_mm: float = Field(default=10.0, gt=0.2, le=200.0)
    tool_flute_length_mm: Optional[float] = Field(default=None, gt=1.0, le=300.0)
    comp_3d_radius_mm: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    tool_flutes: int = Field(default=4, ge=1, le=12)
    nominal_ap_mm: float = Field(default=2.0, gt=0.05, le=80.0)
    nominal_ae_ratio: float = Field(default=0.4, gt=0.02, le=1.0)
    run_tri_dexel: bool = True
    tri_dexel_resolution: tuple[int, int, int] = (32, 32, 20)
    stock_box: Optional[tuple[float, float, float, float, float, float]] = None
    target_vertices: Optional[list[float]] = None
    target_indices: Optional[list[int]] = None
    target_normals: Optional[list[float]] = None
    deviation_tolerance_mm: float = Field(default=0.05, gt=0.0, le=5.0)
    initial_variables: dict[int, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_inspect_limits(self) -> CimcoInspectSpec:
        if self.gcode.count("\n") + 1 > MAX_SIM_GCODE_LINES:
            raise ValueError(f"G-code line count exceeds limit ({MAX_SIM_GCODE_LINES})")
        rx, ry, rz = self.tri_dexel_resolution
        if not (4 <= rx <= 256 and 4 <= ry <= 256 and 4 <= rz <= 256):
            raise ValueError("tri_dexel_resolution dimensions must each be in [4, 256]")
        if self.stock_box is not None:
            if not all(math.isfinite(v) for v in self.stock_box):
                raise ValueError("stock_box values must be finite numbers")
        if len(self.initial_variables) > 2048:
            raise ValueError("initial_variables exceeds maximum entry count (2048)")
        if not all(math.isfinite(v) for v in self.initial_variables.values()):
            raise ValueError("initial_variables values must be finite numbers")
        return self


class CimcoInspectResult(BaseModel):
    """Complete CIMCO / VERICUT Light inspection payload for 3D UI & MCP."""

    valid: bool
    filename: str
    dialect: str
    source_line_count: int
    source_lines: list[str]
    segment_count: int
    cutting_segments: int
    rapid_segments: int
    arcs_count: int
    cutting_length_mm: float
    rapid_length_mm: float
    estimated_time_sec: float
    peak_power_kw: float
    avg_cutting_power_kw: float
    material_key: str
    gost_grade: str
    macro_b_used: bool
    loop_iterations: int
    rtcp_modes_detected: list[str] = Field(default_factory=list)
    tilted_planes_detected: list[str] = Field(default_factory=list)
    canned_cycles_detected: list[str] = Field(default_factory=list)
    cutter_comp_used: bool = False
    cutter_comp_balanced: bool = True
    comp_3d_used: bool = False
    comp_3d_modes_detected: list[str] = Field(default_factory=list)
    final_variables: dict[str, float] = Field(default_factory=dict)
    bounds: dict[str, float] = Field(default_factory=dict)
    tri_dexel_used: bool = False
    tri_dexel_summary: Optional[dict[str, Any]] = None
    gouge_count: int = 0
    max_gouge_mm: float = 0.0
    release_gate: Literal["PASS", "FAIL", "NOT_VERIFIED", "UNSUPPORTED", "INCOMPLETE"] = "PASS"
    release_gate_reasons: list[str] = Field(default_factory=list)
    collisions: list[dict[str, Any]] = Field(default_factory=list)
    iso_valid: bool = True
    iso_errors: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    line_to_segments: dict[str, list[int]] = Field(default_factory=dict)
    segments: list[CimcoSegment] = Field(default_factory=list)


class CimcoDiffLine(BaseModel):
    """Single aligned line entry in structured G-code diff."""

    kind: Literal["equal", "insert", "delete", "replace"]
    line_a: Optional[int] = None
    line_b: Optional[int] = None
    text_a: str = ""
    text_b: str = ""


class CimcoDiffSpec(BaseModel):
    """Input configuration for CIMCO-style G-code & 3D trajectory comparison."""

    model_config = ConfigDict(allow_inf_nan=False)

    gcode_a: str = Field(min_length=1, max_length=MAX_SIM_GCODE_CHARS)
    gcode_b: str = Field(min_length=1, max_length=MAX_SIM_GCODE_CHARS)
    label_a: str = "Ревизия A"
    label_b: str = "Ревизия B"
    dialect_a: GCodeDialect = "auto"
    dialect_b: GCodeDialect = "auto"
    material_key: str = "steel_45"
    tool_diameter_mm: float = Field(default=10.0, gt=0.2, le=200.0)


class CimcoDiffResult(BaseModel):
    """Line-by-line, cycle-time, power, and 3D spatial trajectory diff between two NC programs."""

    label_a: str
    label_b: str
    dialect_a: str
    dialect_b: str
    identical_text: bool
    lines_added: int
    lines_removed: int
    lines_changed: int

    time_a_sec: float
    time_b_sec: float
    time_delta_sec: float
    time_delta_pct: float

    cutting_length_a_mm: float
    cutting_length_b_mm: float
    cutting_length_delta_mm: float
    rapid_length_a_mm: float
    rapid_length_b_mm: float
    rapid_length_delta_mm: float

    peak_power_a_kw: float
    peak_power_b_kw: float
    peak_power_delta_kw: float

    segments_a: int
    segments_b: int
    max_trajectory_deviation_mm: float
    mean_trajectory_deviation_mm: float
    changed_3d_segments_count: int
    unified_diff: str
    diff_lines: list[CimcoDiffLine] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_EXT_DIALECT_HINT: dict[str, GCodeDialect] = {
    ".mpf": "sinumerik",
    ".h": "heidenhain",
    ".eia": "mazak",
    ".min": "okuma",
}

_VAR_ASSIGN_TRACE_RE = re.compile(r"^\s*(?:N\d+\s+)?#(\d+)\s*=\s*([+-]?\d+(?:\.\d*)?)", re.IGNORECASE)


def _infer_dialect_from_filename(filename: str, gcode: str, requested: GCodeDialect) -> GCodeDialect:
    if requested != "auto":
        return requested
    ext = Path(filename or "").suffix.lower()
    if ext in _EXT_DIALECT_HINT:
        # Still allow strong content cues to win if file extension is misleading
        up = gcode.upper()
        if ext == ".h" and "BEGIN PGM" not in up and "TOOL CALL" not in up and "G01" in up:
            return "auto"
        return _EXT_DIALECT_HINT[ext]
    return "auto"


def _estimate_segment_power_kw(
    *,
    motion: str,
    feed_mm_min: float,
    rpm: float,
    material_key: str,
    tool_diameter_mm: float,
    tool_flutes: int,
    nominal_ap_mm: float,
    nominal_ae_ratio: float,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
) -> tuple[float, str]:
    """Compute instantaneous Kienzle spindle power (kW) for a cutting segment."""
    if motion == "rapid" or feed_mm_min <= 1.0 or rpm <= 10.0:
        return 0.0, ""
    dz = p1[2] - p0[2]
    dxy = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    # Pure upward retract on G01 draws negligible cutting load
    if dz > 0.2 and dxy < 0.05:
        return 0.0, ""
    fz = max(0.004, min(1.5, feed_mm_min / max(rpm * max(tool_flutes, 1), 1.0)))
    ae = max(0.1, tool_diameter_mm * (1.0 if motion == "cycle_drill" else nominal_ae_ratio))
    ap = max(0.1, abs(dz) if motion == "cycle_drill" and abs(dz) > 0.1 else nominal_ap_mm)
    k_res = compute_kienzle_forces(
        CuttingPhysicsSpec(
            material_key=material_key,
            tool_diameter_mm=tool_diameter_mm,
            flutes=tool_flutes,
            ap_mm=min(ap, 80.0),
            ae_mm=min(ae, tool_diameter_mm),
            rpm=max(60.0, min(rpm, 60000.0)),
            fz_mm=fz,
        )
    )
    return round(float(k_res.spindle_power_kw), 3), k_res.gost_grade


def _point_to_polyline_min_dist(pt: tuple[float, float, float], pts: list[tuple[float, float, float]]) -> float:
    if not pts:
        return 0.0
    px, py, pz = pt
    best_sq = float("inf")
    for qx, qy, qz in pts:
        d2 = (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2
        if d2 < best_sq:
            best_sq = d2
            if best_sq < 1e-10:
                return 0.0
    return math.sqrt(best_sq)


# ---------------------------------------------------------------------------
# 1. Universal External NC Inspector (CIMCO Edit / VERICUT Light)
# ---------------------------------------------------------------------------
def inspect_external_nc(spec: CimcoInspectSpec) -> CimcoInspectResult:
    """Parse, backplot, verify, and build bidirectional NC-line <-> 3D-segment telemetry."""
    dialect_in = _infer_dialect_from_filename(spec.filename, spec.gcode, spec.dialect)
    sim_kwargs: dict[str, Any] = {
        "gcode": spec.gcode,
        "dialect": dialect_in,
        "stock_box": spec.stock_box,
        "tool_diameter_mm": spec.tool_diameter_mm,
        "run_tri_dexel": spec.run_tri_dexel,
        "tri_dexel_resolution": spec.tri_dexel_resolution,
        "target_vertices": spec.target_vertices,
        "target_indices": spec.target_indices,
        "target_normals": spec.target_normals,
        "deviation_tolerance_mm": spec.deviation_tolerance_mm,
        "initial_variables": spec.initial_variables,
    }
    if spec.tool_flute_length_mm is not None:
        sim_kwargs["tool_flute_length_mm"] = spec.tool_flute_length_mm
    if spec.comp_3d_radius_mm is not None:
        sim_kwargs["comp_3d_radius_mm"] = spec.comp_3d_radius_mm
    sim = simulate_gcode_kinematic(GCodeSimSpec(**sim_kwargs))
    if sim.macro_b_used:
        from opencam.simulation.gcode_simulator import expand_macro_b, mask_multiline_nc_comments

        masked = mask_multiline_nc_comments(spec.gcode, sim.dialect)
        exp_iso = expand_macro_b(masked, initial_variables=spec.initial_variables)
        iso_source = "\n".join(exp_iso.expanded_lines)
        iso_rep = verify_iso6983(iso_source, dialect=sim.dialect)
        ver_rep = verify_gcode(iso_source, dialect=sim.dialect)
    else:
        iso_rep = verify_iso6983(spec.gcode, dialect=sim.dialect)
        ver_rep = verify_gcode(spec.gcode, dialect=sim.dialect)
    iso_errors = [f"L{i.line}: {i.message}" for i in iso_rep.issues if i.severity.lower() == "error"]
    tech_errors = [
        f"L{i.line} [{i.code}]: {i.message}"
        for i in ver_rep.issues
        if i.severity.lower() == "error" and i.code in _CIMCO_CRITICAL_VERIFIER_CODES
    ]

    raw_lines = spec.gcode.splitlines()
    # Lightweight per-line literal variable tracker overlaid with final Macro B variables
    running_vars: dict[str, float] = {f"#{k}": float(v) for k, v in spec.initial_variables.items()}
    line_var_cache: dict[int, dict[str, float]] = {}
    for ln_no, txt in enumerate(raw_lines, start=1):
        m_v = _VAR_ASSIGN_TRACE_RE.match(txt)
        if m_v:
            running_vars[f"#{int(m_v.group(1))}"] = round(float(m_v.group(2)), 4)
        if running_vars:
            line_var_cache[ln_no] = dict(list(running_vars.items())[:12])

    segments: list[CimcoSegment] = []
    line_to_segments: dict[str, list[int]] = {}
    cutting_len = 0.0
    rapid_len = 0.0
    cum_time = 0.0
    peak_kw = 0.0
    cut_powers: list[float] = []
    gost_grade = ""

    frames = sim.frames
    for idx in range(1, len(frames)):
        f0 = frames[idx - 1]
        f1 = frames[idx]
        p0 = (f0.x, f0.y, f0.z)
        p1 = (f1.x, f1.y, f1.z)
        seg_len = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
        is_g93 = "G93" in f1.g_modes and f1.motion != "rapid"
        if f1.motion == "rapid":
            rapid_len += seg_len
            cum_time += (seg_len / 15000.0) * 60.0
            eff_feed_mm_min = f1.feed_mm_min
        elif is_g93 and f1.feed_mm_min > 0.05:
            cutting_len += seg_len
            dt_seg = 60.0 / f1.feed_mm_min
            cum_time += dt_seg
            eff_feed_mm_min = max(10.0, seg_len * f1.feed_mm_min)
        else:
            cutting_len += seg_len
            spd = max(f1.feed_mm_min, 50.0)
            cum_time += (seg_len / spd) * 60.0
            eff_feed_mm_min = f1.feed_mm_min

        pwr_kw, grade = _estimate_segment_power_kw(
            motion=f1.motion,
            feed_mm_min=eff_feed_mm_min,
            rpm=f1.rpm,
            material_key=spec.material_key,
            tool_diameter_mm=spec.tool_diameter_mm,
            tool_flutes=spec.tool_flutes,
            nominal_ap_mm=spec.nominal_ap_mm,
            nominal_ae_ratio=spec.nominal_ae_ratio,
            p0=p0,
            p1=p1,
        )
        if grade and not gost_grade:
            gost_grade = grade
        if pwr_kw > 0.0:
            peak_kw = max(peak_kw, pwr_kw)
            cut_powers.append(pwr_kw)

        src_ln = max(1, min(len(raw_lines), f1.source_line)) if raw_lines else 1
        src_txt = raw_lines[src_ln - 1].strip() if 1 <= src_ln <= len(raw_lines) else ""
        if src_ln in line_var_cache:
            var_snap = dict(line_var_cache[src_ln])
        elif sim.macro_b_used:
            var_snap = dict(sim.final_variables)
        else:
            var_snap = {}
        if len(var_snap) > 12:
            var_snap = dict(list(var_snap.items())[:12])

        seg_idx = len(segments)
        segments.append(
            CimcoSegment(
                index=seg_idx,
                source_line=src_ln,
                line_no=src_ln,
                gcode_text=src_txt,
                motion=f1.motion,
                p0=(round(p0[0], 4), round(p0[1], 4), round(p0[2], 4)),
                p1=(round(p1[0], 4), round(p1[1], 4), round(p1[2], 4)),
                length_mm=round(seg_len, 4),
                a_deg=f1.a_deg,
                b_deg=f1.b_deg,
                c_deg=f1.c_deg,
                tool_axis=f1.tool_axis,
                tool_number=f1.tool_number,
                feed_mm_min=f1.feed_mm_min,
                rpm=f1.rpm,
                power_kw=pwr_kw,
                rtcp_active=f1.rtcp_active,
                tilted_plane_active=f1.tilted_plane_active,
                comp_mode=f1.comp_mode,
                comp_3d_active=f1.comp_3d_active,
                surface_normal=f1.surface_normal,
                g_modes=list(f1.g_modes),
                cumulative_time_sec=round(cum_time, 3),
                variables_snapshot=var_snap,
            )
        )
        line_to_segments.setdefault(str(src_ln), []).append(seg_idx)

    if not gost_grade:
        from opencam.models.materials import get_material

        gost_grade = get_material(spec.material_key).gost_grade

    cutting_segs = sum(1 for s in segments if s.motion != "rapid")
    rapid_segs = sum(1 for s in segments if s.motion == "rapid")
    avg_kw = (sum(cut_powers) / len(cut_powers)) if cut_powers else 0.0

    # Never suppress ISO or technological machine-state errors (G84/M05/G71/G93/M06/H)
    effective_iso_valid = iso_rep.valid and len(tech_errors) == 0
    combined_issues = list(sim.issues)
    for te in tech_errors:
        if te not in combined_issues:
            combined_issues.append(te)
    combined_reasons = list(sim.release_gate_reasons)
    for ie in iso_errors:
        if ie not in combined_reasons:
            combined_reasons.append(ie)
    for te in tech_errors:
        if te not in combined_reasons:
            combined_reasons.append(te)
    if sim.release_gate == "FAIL" or not effective_iso_valid or len(sim.collisions) > 0 or sim.gouge_count > 0:
        eff_gate: Literal["PASS", "FAIL", "NOT_VERIFIED", "UNSUPPORTED", "INCOMPLETE"] = "FAIL"
    else:
        eff_gate = sim.release_gate

    return CimcoInspectResult(
        valid=sim.valid and effective_iso_valid and len(sim.collisions) == 0 and sim.gouge_count == 0 and eff_gate == "PASS",
        filename=spec.filename,
        dialect=sim.dialect,
        source_line_count=len(raw_lines),
        source_lines=raw_lines,
        segment_count=len(segments),
        cutting_segments=cutting_segs,
        rapid_segments=rapid_segs,
        arcs_count=sim.arcs_count,
        cutting_length_mm=round(cutting_len, 2),
        rapid_length_mm=round(rapid_len, 2),
        estimated_time_sec=round(cum_time if segments else sim.estimated_time_sec, 3),
        peak_power_kw=round(peak_kw, 3),
        avg_cutting_power_kw=round(avg_kw, 3),
        material_key=spec.material_key,
        gost_grade=gost_grade,
        macro_b_used=sim.macro_b_used,
        loop_iterations=sim.loop_iterations,
        rtcp_modes_detected=sim.rtcp_modes_detected,
        tilted_planes_detected=sim.tilted_planes_detected,
        canned_cycles_detected=sim.canned_cycles_detected,
        cutter_comp_used=sim.cutter_comp_used,
        cutter_comp_balanced=sim.cutter_comp_balanced,
        comp_3d_used=sim.comp_3d_used,
        comp_3d_modes_detected=sim.comp_3d_modes_detected,
        final_variables=sim.final_variables,
        bounds=sim.bounds,
        tri_dexel_used=sim.tri_dexel_used,
        tri_dexel_summary=sim.tri_dexel_summary,
        gouge_count=sim.gouge_count,
        max_gouge_mm=sim.max_gouge_mm,
        release_gate=eff_gate,
        release_gate_reasons=combined_reasons,
        collisions=sim.collisions,
        iso_valid=effective_iso_valid,
        iso_errors=(iso_errors + tech_errors)[:20],
        issues=combined_issues,
        line_to_segments=line_to_segments,
        segments=segments,
    )


# ---------------------------------------------------------------------------
# 2. G-Code & 3D Trajectory Diff (CIMCO File Compare)
# ---------------------------------------------------------------------------
def diff_nc_programs(spec: CimcoDiffSpec) -> CimcoDiffResult:
    """Compare two NC programs across text, cycle time, spindle load, and 3D trajectory geometry."""
    res_a = inspect_external_nc(
        CimcoInspectSpec(
            gcode=spec.gcode_a,
            filename="rev_a.nc",
            dialect=spec.dialect_a,
            material_key=spec.material_key,
            tool_diameter_mm=spec.tool_diameter_mm,
            run_tri_dexel=False,
        )
    )
    res_b = inspect_external_nc(
        CimcoInspectSpec(
            gcode=spec.gcode_b,
            filename="rev_b.nc",
            dialect=spec.dialect_b,
            material_key=spec.material_key,
            tool_diameter_mm=spec.tool_diameter_mm,
            run_tri_dexel=False,
        )
    )

    lines_a = spec.gcode_a.splitlines()
    lines_b = spec.gcode_b.splitlines()
    unified = "\n".join(
        difflib.unified_diff(lines_a, lines_b, fromfile=spec.label_a, tofile=spec.label_b, lineterm="")
    )

    sm = difflib.SequenceMatcher(None, lines_a, lines_b)
    diff_lines: list[CimcoDiffLine] = []
    added = removed = changed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                diff_lines.append(
                    CimcoDiffLine(
                        kind="equal",
                        line_a=i1 + k + 1,
                        line_b=j1 + k + 1,
                        text_a=lines_a[i1 + k],
                        text_b=lines_b[j1 + k],
                    )
                )
        elif tag == "delete":
            for i in range(i1, i2):
                removed += 1
                diff_lines.append(CimcoDiffLine(kind="delete", line_a=i + 1, text_a=lines_a[i]))
        elif tag == "insert":
            for j in range(j1, j2):
                added += 1
                diff_lines.append(CimcoDiffLine(kind="insert", line_b=j + 1, text_b=lines_b[j]))
        elif tag == "replace":
            span = max(i2 - i1, j2 - j1)
            for k in range(span):
                la = (i1 + k + 1) if (i1 + k) < i2 else None
                lb = (j1 + k + 1) if (j1 + k) < j2 else None
                ta = lines_a[i1 + k] if la is not None else ""
                tb = lines_b[j1 + k] if lb is not None else ""
                if la is not None and lb is not None:
                    changed += 1
                    kind: Literal["equal", "insert", "delete", "replace"] = "replace"
                elif lb is not None:
                    added += 1
                    kind = "insert"
                else:
                    removed += 1
                    kind = "delete"
                diff_lines.append(CimcoDiffLine(kind=kind, line_a=la, line_b=lb, text_a=ta, text_b=tb))

    # Symmetric 3D spatial trajectory Hausdorff-style deviation between sampled cutting endpoints
    pts_a = [s.p1 for s in res_a.segments if s.motion != "rapid"] or [s.p1 for s in res_a.segments]
    pts_b = [s.p1 for s in res_b.segments if s.motion != "rapid"] or [s.p1 for s in res_b.segments]
    # Subsample deterministically if huge (>400 points) to keep diff sub-50ms
    if len(pts_a) > 400:
        step = max(1, len(pts_a) // 400)
        pts_a = pts_a[::step]
    if len(pts_b) > 400:
        step = max(1, len(pts_b) // 400)
        pts_b = pts_b[::step]

    dists: list[float] = []
    changed_3d = 0
    if pts_a and pts_b:
        for pa in pts_a:
            d = _point_to_polyline_min_dist(pa, pts_b)
            dists.append(d)
            if d > 0.01:
                changed_3d += 1
        for pb in pts_b:
            d = _point_to_polyline_min_dist(pb, pts_a)
            dists.append(d)
            if d > 0.01:
                changed_3d += 1

    max_dev = max(dists) if dists else 0.0
    mean_dev = (sum(dists) / len(dists)) if dists else 0.0
    t_delta = res_b.estimated_time_sec - res_a.estimated_time_sec
    t_delta_pct = (t_delta / res_a.estimated_time_sec * 100.0) if res_a.estimated_time_sec > 1e-6 else 0.0

    return CimcoDiffResult(
        label_a=spec.label_a,
        label_b=spec.label_b,
        dialect_a=res_a.dialect,
        dialect_b=res_b.dialect,
        identical_text=(lines_a == lines_b),
        lines_added=added,
        lines_removed=removed,
        lines_changed=changed,
        time_a_sec=res_a.estimated_time_sec,
        time_b_sec=res_b.estimated_time_sec,
        time_delta_sec=round(t_delta, 3),
        time_delta_pct=round(t_delta_pct, 2),
        cutting_length_a_mm=res_a.cutting_length_mm,
        cutting_length_b_mm=res_b.cutting_length_mm,
        cutting_length_delta_mm=round(res_b.cutting_length_mm - res_a.cutting_length_mm, 2),
        rapid_length_a_mm=res_a.rapid_length_mm,
        rapid_length_b_mm=res_b.rapid_length_mm,
        rapid_length_delta_mm=round(res_b.rapid_length_mm - res_a.rapid_length_mm, 2),
        peak_power_a_kw=res_a.peak_power_kw,
        peak_power_b_kw=res_b.peak_power_kw,
        peak_power_delta_kw=round(res_b.peak_power_kw - res_a.peak_power_kw, 3),
        segments_a=res_a.segment_count,
        segments_b=res_b.segment_count,
        max_trajectory_deviation_mm=round(max_dev, 4),
        mean_trajectory_deviation_mm=round(mean_dev, 4),
        changed_3d_segments_count=changed_3d,
        unified_diff=unified,
        diff_lines=diff_lines[:400],
    )


# ---------------------------------------------------------------------------
# 3. Interactive Live G-Code Edit & Instant 3D Backplot Re-evaluation
# ---------------------------------------------------------------------------
class CimcoLiveEditSpec(BaseModel):
    """Input payload for live interactive G-code editing with instant backplot & Tri-Dexel audit."""

    model_config = ConfigDict(allow_inf_nan=False)

    gcode: str = Field(min_length=1, max_length=MAX_LIVE_EDIT_GCODE_CHARS)
    previous_gcode: Optional[str] = Field(default=None, max_length=MAX_LIVE_EDIT_GCODE_CHARS)
    cursor_line: Optional[int] = Field(default=None, ge=1, le=MAX_LIVE_EDIT_GCODE_LINES)
    filename: str = Field(default="live_edit.nc", max_length=256)
    dialect: GCodeDialect = "auto"
    material_key: str = "steel_45"
    tool_diameter_mm: float = Field(default=10.0, gt=0.2, le=200.0)
    tool_flute_length_mm: Optional[float] = Field(default=None, gt=1.0, le=300.0)
    comp_3d_radius_mm: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    tool_flutes: int = Field(default=4, ge=1, le=12)
    run_tri_dexel: bool = True
    tri_dexel_resolution: tuple[int, int, int] = (24, 24, 16)
    stock_box: Optional[tuple[float, float, float, float, float, float]] = None
    target_vertices: Optional[list[float]] = None
    target_indices: Optional[list[int]] = None
    target_normals: Optional[list[float]] = None
    deviation_tolerance_mm: float = Field(default=0.05, gt=0.0, le=5.0)
    initial_variables: dict[int, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_live_edit_limits(self) -> CimcoLiveEditSpec:
        if self.gcode.count("\n") + 1 > MAX_LIVE_EDIT_GCODE_LINES:
            raise ValueError(f"Live-edit G-code exceeds maximum line count ({MAX_LIVE_EDIT_GCODE_LINES})")
        if self.previous_gcode is not None and self.previous_gcode.count("\n") + 1 > MAX_LIVE_EDIT_GCODE_LINES:
            raise ValueError(f"previous_gcode exceeds maximum line count ({MAX_LIVE_EDIT_GCODE_LINES})")
        rx, ry, rz = self.tri_dexel_resolution
        if not (4 <= rx <= 160 and 4 <= ry <= 160 and 4 <= rz <= 160):
            raise ValueError("tri_dexel_resolution dimensions for live-edit must each be in [4, 160]")
        if self.stock_box is not None:
            bx0, bx1, by0, by1, bz0, bz1 = self.stock_box
            if not all(math.isfinite(v) for v in self.stock_box):
                raise ValueError("stock_box values must be finite numbers")
            if bx1 <= bx0 or by1 <= by0 or bz1 <= bz0:
                raise ValueError("stock_box must satisfy x_min < x_max, y_min < y_max, z_min < z_max")
        if len(self.initial_variables) > 1024:
            raise ValueError("initial_variables exceeds maximum entry count (1024)")
        if not all(math.isfinite(v) for v in self.initial_variables.values()):
            raise ValueError("initial_variables values must be finite numbers")
        return self


class CimcoLiveEditResult(BaseModel):
    """Instant live-edit response: updated backplot, active line<->segment link, ISO & collision deltas."""

    inspect: CimcoInspectResult
    active_segment_index: int = 0
    active_line_no: int = 1
    active_telemetry: Optional[dict[str, Any]] = None
    cycle_time_delta_sec: float = 0.0
    cutting_length_delta_mm: float = 0.0
    collision_count: int = 0
    collision_delta: int = 0
    changed_lines: list[int] = Field(default_factory=list)


def _resolve_active_segment_for_line(
    res: CimcoInspectResult, cursor_line: Optional[int]
) -> tuple[int, int]:
    if not res.segments:
        return 0, max(1, int(cursor_line or 1))
    if cursor_line is None:
        return 0, res.segments[0].line_no
    key = str(int(cursor_line))
    if key in res.line_to_segments and res.line_to_segments[key]:
        idx = res.line_to_segments[key][0]
        return idx, res.segments[idx].line_no
    # Nearest motion line to cursor
    best_idx = min(
        range(len(res.segments)),
        key=lambda i: (abs(res.segments[i].line_no - cursor_line), i),
    )
    return best_idx, res.segments[best_idx].line_no


def live_edit_nc(spec: CimcoLiveEditSpec) -> CimcoLiveEditResult:
    """Re-evaluate manually edited G-code with instant backplot, ISO audit, Tri-Dexel collisions & deltas."""
    cur = inspect_external_nc(
        CimcoInspectSpec(
            gcode=spec.gcode,
            filename=spec.filename,
            dialect=spec.dialect,
            material_key=spec.material_key,
            tool_diameter_mm=spec.tool_diameter_mm,
            tool_flute_length_mm=spec.tool_flute_length_mm,
            comp_3d_radius_mm=spec.comp_3d_radius_mm,
            tool_flutes=spec.tool_flutes,
            run_tri_dexel=spec.run_tri_dexel,
            tri_dexel_resolution=spec.tri_dexel_resolution,
            stock_box=spec.stock_box,
            target_vertices=spec.target_vertices,
            target_indices=spec.target_indices,
            target_normals=spec.target_normals,
            deviation_tolerance_mm=spec.deviation_tolerance_mm,
            initial_variables=spec.initial_variables,
        )
    )

    dt_sec = 0.0
    dlen_mm = 0.0
    dcol = 0
    changed_lines: list[int] = []
    if spec.previous_gcode is not None and spec.previous_gcode != spec.gcode:
        prev = inspect_external_nc(
            CimcoInspectSpec(
                gcode=spec.previous_gcode,
                filename=spec.filename,
                dialect=spec.dialect,
                material_key=spec.material_key,
                tool_diameter_mm=spec.tool_diameter_mm,
                tool_flute_length_mm=spec.tool_flute_length_mm,
                comp_3d_radius_mm=spec.comp_3d_radius_mm,
                tool_flutes=spec.tool_flutes,
                run_tri_dexel=spec.run_tri_dexel,
                tri_dexel_resolution=spec.tri_dexel_resolution,
                stock_box=spec.stock_box,
                initial_variables=spec.initial_variables,
            )
        )
        dt_sec = round(cur.estimated_time_sec - prev.estimated_time_sec, 3)
        dlen_mm = round(cur.cutting_length_mm - prev.cutting_length_mm, 2)
        dcol = len(cur.collisions) - len(prev.collisions)
        prev_lines = spec.previous_gcode.splitlines()
        cur_lines = spec.gcode.splitlines()
        if len(prev_lines) + len(cur_lines) <= 4000:
            sm = difflib.SequenceMatcher(None, prev_lines, cur_lines, autojunk=False)
            for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
                if tag != "equal":
                    changed_lines.extend(range(j1 + 1, j2 + 1))
        else:
            for ln_idx, cur_ln in enumerate(cur_lines):
                if ln_idx >= len(prev_lines) or prev_lines[ln_idx] != cur_ln:
                    changed_lines.append(ln_idx + 1)
                if len(changed_lines) >= 100:
                    break

    active_idx, active_ln = _resolve_active_segment_for_line(cur, spec.cursor_line)
    telemetry: Optional[dict[str, Any]] = None
    if cur.segments and 0 <= active_idx < len(cur.segments):
        seg = cur.segments[active_idx]
        telemetry = {
            "line_no": seg.line_no,
            "segment_index": seg.index,
            "x": seg.p1[0],
            "y": seg.p1[1],
            "z": seg.p1[2],
            "a_deg": seg.a_deg,
            "b_deg": seg.b_deg,
            "c_deg": seg.c_deg,
            "feed_mm_min": seg.feed_mm_min,
            "rpm": seg.rpm,
            "tool_number": seg.tool_number,
            "power_kw": seg.power_kw,
            "comp_mode": seg.comp_mode,
            "comp_3d_active": seg.comp_3d_active,
            "surface_normal": seg.surface_normal,
            "g_modes": seg.g_modes,
            "cumulative_time_sec": seg.cumulative_time_sec,
        }

    return CimcoLiveEditResult(
        inspect=cur,
        active_segment_index=active_idx,
        active_line_no=active_ln,
        active_telemetry=telemetry,
        cycle_time_delta_sec=dt_sec,
        cutting_length_delta_mm=dlen_mm,
        collision_count=len(cur.collisions),
        collision_delta=dcol,
        changed_lines=changed_lines[:100],
    )
