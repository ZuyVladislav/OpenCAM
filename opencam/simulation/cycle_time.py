"""High-precision CNC cycle time calculator with trapezoidal axis dynamics.

Models real machine-tool kinematics for both raw G-code programs and controller-neutral
CLData (`SetupToolpath`):
- Per-axis trapezoidal/triangular velocity profiles (acceleration & deceleration ramps)
- Independent (dogleg) or interpolated G00 rapid traverses per axis (X/Y/Z/W/A/B/C)
- True circular/helical arc lengths (R / CR= / I,J,K) in G17/G18/G19 planes
- Constant surface speed (G96 CSS) dynamic RPM integration along radial moves
- Tangential/corner look-ahead velocity blending between consecutive cutting segments
- ATC / turret tool change durations (with optional station-to-station index penalty)
- Spindle acceleration, deceleration, reversal (M03 <-> M04), and orientation overhead
- Dwell blocks (G04 P/X/U/F/S) across Fanuc, Haas, Sinumerik, Okuma, Mazak, NC-210/310
- Canned drilling/tapping/threading cycles (G81/G83/G84/G76/G71/G72, CYCLE81/83/84/97)
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import MotionType, SetupToolpath, SpindleMode

_ISO_WORD_RE = re.compile(r"([A-Z]+)\s*=?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")
_OP_HEADER_PAREN_RE = re.compile(r"^\(\s*\d{1,3}\s+[^)]+\)\s*$")
_OP_HEADER_SEMI_RE = re.compile(r"^;\s*\d{1,3}\s+\S+")


class AxisKinematicsConfig(BaseModel):
    """Per-axis rapid rates, accelerations, ATC, and spindle dynamics for cycle-time modeling."""

    rapid_rate_x_mm_min: float = Field(default=24000.0, gt=0.0)
    rapid_rate_y_mm_min: float = Field(default=24000.0, gt=0.0)
    rapid_rate_z_mm_min: float = Field(default=24000.0, gt=0.0)
    rapid_rate_w_mm_min: float = Field(default=20000.0, gt=0.0)
    rapid_rate_rot_deg_min: float = Field(default=10800.0, gt=0.0)  # 180 deg/s

    accel_x_mm_s2: float = Field(default=3000.0, gt=0.0)
    accel_y_mm_s2: float = Field(default=3000.0, gt=0.0)
    accel_z_mm_s2: float = Field(default=2500.0, gt=0.0)
    accel_w_mm_s2: float = Field(default=2000.0, gt=0.0)
    accel_rot_deg_s2: float = Field(default=360.0, gt=0.0)

    rapid_mode: str = Field(
        default="dogleg",
        description="dogleg (independent axes, max axis time) | interpolated (coordinated vector)",
    )
    corner_blend_mode: str = Field(
        default="look_ahead",
        description="exact_stop (stop at every block) | look_ahead (blend smooth corners)",
    )
    corner_jerk_velocity_mm_s: float = Field(
        default=18.0,
        ge=0.0,
        description="Equivalent allowable instantaneous velocity step at corners (mm/s)",
    )
    jerk_mm_s3: float = Field(
        default=0.0,
        ge=0.0,
        description="S-curve finite jerk limit (mm/s^3); 0.0 uses exact trapezoidal velocity profile",
    )
    centripetal_accel_mm_s2: float = Field(
        default=0.0,
        ge=0.0,
        description="Lateral centripetal acceleration limit on arcs v <= sqrt(a_lat * R) (mm/s^2); 0.0 disables",
    )

    tool_change_time_sec: float = Field(default=4.5, ge=0.0)
    turret_index_per_station_sec: float = Field(default=0.0, ge=0.0)
    turret_positions: int = Field(default=12, ge=1)

    spindle_accel_rpm_per_s: float = Field(default=1500.0, gt=0.0)
    spindle_orient_time_sec: float = Field(default=0.0, ge=0.0)
    spindle_concurrent_with_rapid: bool = Field(
        default=False,
        description="If True, spindle ramp starts during subsequent rapid move when overlapped",
    )

    block_overhead_sec: float = Field(default=0.0, ge=0.0)


class OperationCycleTimeBreakdown(BaseModel):
    """Timed breakdown for one operation section."""

    index: int
    label: str
    total_time_sec: float = 0.0
    cutting_time_sec: float = 0.0
    rapid_time_sec: float = 0.0
    tool_change_time_sec: float = 0.0
    spindle_time_sec: float = 0.0
    dwell_time_sec: float = 0.0
    cutting_length_mm: float = 0.0
    rapid_length_mm: float = 0.0


class CycleTimeBreakdown(BaseModel):
    """Detailed physically modeled CNC cycle-time breakdown."""

    total_time_sec: float = 0.0
    cutting_time_sec: float = 0.0
    rapid_time_sec: float = 0.0
    tool_change_time_sec: float = 0.0
    spindle_time_sec: float = 0.0
    dwell_time_sec: float = 0.0
    block_overhead_sec: float = 0.0
    ideal_constant_feed_time_sec: float = 0.0
    accel_overhead_sec: float = 0.0
    scurve_jerk_overhead_sec: float = 0.0
    centripetal_clamped_arcs: int = 0
    cutting_length_mm: float = 0.0
    rapid_length_mm: float = 0.0
    tool_change_count: int = 0
    dwell_count: int = 0
    spindle_changes: int = 0
    blocks_processed: int = 0
    dialect: str = "generic"
    rapid_mode: str = "dogleg"
    corner_blend_mode: str = "look_ahead"
    per_operation: list[OperationCycleTimeBreakdown] = Field(default_factory=list)


def default_dynamics_for_machine(machine: Any) -> AxisKinematicsConfig:
    """Derive realistic AxisKinematicsConfig defaults from a MachineProfile."""
    if machine is None:
        return AxisKinematicsConfig()

    explicit = getattr(machine, "motion_dynamics", None)
    if isinstance(explicit, AxisKinematicsConfig):
        return explicit.model_copy(deep=True)

    rapid = float(getattr(machine, "rapid_rate_mm_min", 24000.0) or 24000.0)
    kind_obj = getattr(machine, "kind", None)
    kind_val = kind_obj.value if hasattr(kind_obj, "value") else str(kind_obj or "")
    key = str(getattr(machine, "key", "") or "").lower()
    turret_pos = int(getattr(machine, "turret_positions", 12) or 12)

    if "brother" in key or rapid >= 45000.0:
        return AxisKinematicsConfig(
            rapid_rate_x_mm_min=rapid,
            rapid_rate_y_mm_min=rapid,
            rapid_rate_z_mm_min=rapid,
            accel_x_mm_s2=7500.0,
            accel_y_mm_s2=7500.0,
            accel_z_mm_s2=8500.0,
            tool_change_time_sec=1.6,
            turret_positions=turret_pos,
            spindle_accel_rpm_per_s=6000.0,
            corner_jerk_velocity_mm_s=30.0,
        )
    if "5axis" in kind_val or "dmu" in key or "umc" in key or "mu5000" in key:
        return AxisKinematicsConfig(
            rapid_rate_x_mm_min=rapid,
            rapid_rate_y_mm_min=rapid,
            rapid_rate_z_mm_min=rapid * 0.9,
            rapid_rate_rot_deg_min=14400.0,
            accel_x_mm_s2=4500.0,
            accel_y_mm_s2=4500.0,
            accel_z_mm_s2=4000.0,
            accel_rot_deg_s2=480.0,
            tool_change_time_sec=4.8,
            turret_positions=turret_pos,
            spindle_accel_rpm_per_s=3500.0,
            corner_jerk_velocity_mm_s=24.0,
        )
    if "mill_3axis" in kind_val:
        return AxisKinematicsConfig(
            rapid_rate_x_mm_min=rapid,
            rapid_rate_y_mm_min=rapid,
            rapid_rate_z_mm_min=rapid * 0.85,
            accel_x_mm_s2=3500.0,
            accel_y_mm_s2=3500.0,
            accel_z_mm_s2=3000.0,
            tool_change_time_sec=4.2,
            turret_positions=turret_pos,
            spindle_accel_rpm_per_s=2500.0,
            corner_jerk_velocity_mm_s=20.0,
        )
    # Turning / Mill-Turn default
    return AxisKinematicsConfig(
        rapid_rate_x_mm_min=rapid * 0.85,
        rapid_rate_y_mm_min=rapid * 0.5,
        rapid_rate_z_mm_min=rapid,
        rapid_rate_w_mm_min=rapid * 0.8,
        rapid_rate_rot_deg_min=10800.0,
        accel_x_mm_s2=2800.0,
        accel_y_mm_s2=1800.0,
        accel_z_mm_s2=3200.0,
        accel_w_mm_s2=2200.0,
        accel_rot_deg_s2=360.0,
        tool_change_time_sec=2.6,
        turret_index_per_station_sec=0.25,
        turret_positions=turret_pos,
        spindle_accel_rpm_per_s=1200.0,
        corner_jerk_velocity_mm_s=14.0,
    )


def trapezoidal_move_time_s(
    distance: float,
    v_max: float,
    accel: float,
    v_start: float = 0.0,
    v_end: float = 0.0,
) -> float:
    """Exact time (seconds) for a 1D trapezoidal or triangular velocity profile.

    All units must be consistent (e.g. mm, mm/s, mm/s^2 or deg, deg/s, deg/s^2).
    """
    d = abs(float(distance))
    if d <= 1e-12:
        return 0.0
    vm = max(float(v_max), 1e-9)
    a = max(float(accel), 1e-9)

    vs = max(0.0, min(float(v_start), vm))
    ve = max(0.0, min(float(v_end), vm))

    # If remaining distance cannot even decelerate from vs to ve, clamp boundary speeds physically.
    if vs > ve and (vs * vs - ve * ve) / (2.0 * a) > d:
        ve = math.sqrt(max(0.0, vs * vs - 2.0 * a * d))
    elif ve > vs and (ve * ve - vs * vs) / (2.0 * a) > d:
        ve = math.sqrt(vs * vs + 2.0 * a * d)

    d_acc = max(0.0, (vm * vm - vs * vs) / (2.0 * a))
    d_dec = max(0.0, (vm * vm - ve * ve) / (2.0 * a))

    if d_acc + d_dec >= d:
        # Triangular (acceleration-limited) profile
        v_peak = math.sqrt(max(0.0, 0.5 * (vs * vs + ve * ve) + a * d))
        t_acc = max(0.0, (v_peak - vs) / a)
        t_dec = max(0.0, (v_peak - ve) / a)
        return t_acc + t_dec

    # Full trapezoidal profile with cruise phase
    t_acc = (vm - vs) / a
    t_dec = (vm - ve) / a
    t_cruise = (d - d_acc - d_dec) / vm
    return t_acc + t_cruise + t_dec


def scurve_move_time_s(
    distance: float,
    v_max: float,
    accel: float,
    jerk: float,
    v_start: float = 0.0,
    v_end: float = 0.0,
) -> float:
    """7-segment S-curve (finite jerk) 1D motion time in seconds.

    Smoothly degenerates to `trapezoidal_move_time_s` when `jerk <= 0`.
    Accounts for acceleration ramp-up/ramp-down jerk intervals `t_j = min(a/J, sqrt(|dv|/J))`
    on both acceleration and deceleration legs, plus peak-velocity clamping on short segments.
    """
    t_trap = trapezoidal_move_time_s(distance, v_max, accel, v_start=v_start, v_end=v_end)
    j = float(jerk)
    d = abs(float(distance))
    if j <= 0.0 or d <= 1e-12:
        return t_trap

    vm = max(float(v_max), 1e-9)
    a = max(float(accel), 1e-9)
    vs = max(0.0, min(float(v_start), vm))
    ve = max(0.0, min(float(v_end), vm))

    def _ramp_time_and_dist(v0: float, v1: float) -> tuple[float, float]:
        dv = abs(v1 - v0)
        if dv <= 1e-12:
            return 0.0, 0.0
        if dv >= (a * a) / j:
            # Full acceleration saturation reached: t = dv/a + a/J
            t_r = dv / a + a / j
        else:
            # Jerk-limited triangular acceleration pulse: t = 2 * sqrt(dv / J)
            t_r = 2.0 * math.sqrt(dv / j)
        return t_r, 0.5 * (v0 + v1) * t_r

    t_acc, d_acc = _ramp_time_and_dist(vs, vm)
    t_dec, d_dec = _ramp_time_and_dist(vm, ve)
    if d_acc + d_dec <= d + 1e-12:
        return t_acc + t_dec + max(0.0, d - d_acc - d_dec) / vm

    # Short segment: binary search for peak velocity v_peak in [max(vs, ve), vm] (or min if braking)
    lo = min(vs, ve)
    hi = vm
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        _, da_m = _ramp_time_and_dist(vs, mid)
        _, dd_m = _ramp_time_and_dist(mid, ve)
        if da_m + dd_m > d:
            hi = mid
        else:
            lo = mid
    v_peak = lo
    t_a, d_a = _ramp_time_and_dist(vs, v_peak)
    t_d, d_d = _ramp_time_and_dist(v_peak, ve)
    t_rem = max(0.0, d - d_a - d_d) / max(v_peak, 1e-9)
    return max(t_trap, t_a + t_d + t_rem)


def _axis_rapid_time_s(
    deltas: dict[str, float],
    dyn: AxisKinematicsConfig,
) -> tuple[float, float]:
    """Compute (time_sec, euclidean_mm) for a G00 rapid move across active axes."""
    dx = abs(deltas.get("X", 0.0))
    dy = abs(deltas.get("Y", 0.0))
    dz = abs(deltas.get("Z", 0.0))
    dw = abs(deltas.get("W", 0.0))
    da = abs(deltas.get("A", 0.0))
    db = abs(deltas.get("B", 0.0))
    dc = abs(deltas.get("C", 0.0))

    lin_dist = math.sqrt(dx * dx + dy * dy + dz * dz + dw * dw)
    if lin_dist <= 1e-9 and max(da, db, dc) <= 1e-9:
        return 0.0, 0.0

    vx = dyn.rapid_rate_x_mm_min / 60.0
    vy = dyn.rapid_rate_y_mm_min / 60.0
    vz = dyn.rapid_rate_z_mm_min / 60.0
    vw = dyn.rapid_rate_w_mm_min / 60.0
    vr = dyn.rapid_rate_rot_deg_min / 60.0

    t_axes = [
        trapezoidal_move_time_s(dx, vx, dyn.accel_x_mm_s2),
        trapezoidal_move_time_s(dy, vy, dyn.accel_y_mm_s2),
        trapezoidal_move_time_s(dz, vz, dyn.accel_z_mm_s2),
        trapezoidal_move_time_s(dw, vw, dyn.accel_w_mm_s2),
        trapezoidal_move_time_s(da, vr, dyn.accel_rot_deg_s2),
        trapezoidal_move_time_s(db, vr, dyn.accel_rot_deg_s2),
        trapezoidal_move_time_s(dc, vr, dyn.accel_rot_deg_s2),
    ]

    if dyn.rapid_mode == "interpolated" and lin_dist > 1e-9:
        # Coordinated linear vector scaled by the slowest participating linear axis
        scale = 1.0
        for d_i, v_i, a_i in (
            (dx, vx, dyn.accel_x_mm_s2),
            (dy, vy, dyn.accel_y_mm_s2),
            (dz, vz, dyn.accel_z_mm_s2),
            (dw, vw, dyn.accel_w_mm_s2),
        ):
            if d_i > 1e-9:
                frac = d_i / lin_dist
                scale = min(scale, v_i / max(frac * max(vx, vy, vz, vw), 1e-9))
        eff_v = max(min(vx, vy, vz) * scale, 1e-3)
        eff_a = min(
            a_i / max(d_i / lin_dist, 1e-9)
            for d_i, a_i in (
                (dx, dyn.accel_x_mm_s2),
                (dy, dyn.accel_y_mm_s2),
                (dz, dyn.accel_z_mm_s2),
                (dw, dyn.accel_w_mm_s2),
            )
            if d_i > 1e-9
        )
        t_lin = trapezoidal_move_time_s(lin_dist, eff_v, eff_a)
        t_rot = max(t_axes[4:])
        return max(t_lin, t_rot), lin_dist

    # Default: dogleg (each axis runs independently at its own rapid rate and acceleration)
    return max(t_axes), lin_dist


def _spindle_transition_time_s(
    cur_rpm: float,
    cur_dir: int,
    new_rpm: float,
    new_dir: int,
    dyn: AxisKinematicsConfig,
) -> float:
    """Compute spindle acceleration/deceleration/reversal time in seconds.

    `dir`: +1 (M03 CW), -1 (M04 CCW), 0 (M05 stopped).
    """
    a = max(dyn.spindle_accel_rpm_per_s, 1.0)
    v0 = max(0.0, cur_rpm) if cur_dir != 0 else 0.0
    v1 = max(0.0, new_rpm) if new_dir != 0 else 0.0

    if cur_dir == new_dir:
        return abs(v1 - v0) / a
    if cur_dir != 0 and new_dir != 0 and cur_dir != new_dir:
        # Full stop + reverse acceleration
        return (v0 + v1) / a
    return abs(v1 - v0) / a


def _arc_length_and_tangents(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    plane: str,
    cw: bool,
    r_val: Optional[float] = None,
    ijk_rel: Optional[tuple[Optional[float], Optional[float], Optional[float]]] = None,
) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    """Compute exact circular/helical arc length and unit start/end tangent vectors."""
    if plane == "G18":
        ui, vi, wi = 2, 0, 1
    elif plane == "G19":
        ui, vi, wi = 1, 2, 0
    else:
        ui, vi, wi = 0, 1, 2

    u0, v0, w0 = start[ui], start[vi], start[wi]
    u1, v1, w1 = end[ui], end[vi], end[wi]
    du, dv, dw = u1 - u0, v1 - v0, w1 - w0
    chord = math.hypot(du, dv)

    cu = cv = None
    radius = 0.0
    is_full = False

    if r_val is not None and abs(r_val) > 1e-6:
        radius = abs(r_val)
        if chord > 2.0 * radius + 1e-3 or chord < 1e-9:
            lin = math.sqrt(du * du + dv * dv + dw * dw)
            vec = ((end[0] - start[0]) / max(lin, 1e-9), (end[1] - start[1]) / max(lin, 1e-9), (end[2] - start[2]) / max(lin, 1e-9))
            return lin, vec, vec
        half_c = 0.5 * chord
        h = math.sqrt(max(0.0, radius * radius - half_c * half_c))
        nx, ny = -dv / chord, du / chord
        side = (-1.0 if cw else 1.0) * (1.0 if r_val > 0.0 else -1.0)
        cu = 0.5 * (u0 + u1) + side * h * nx
        cv = 0.5 * (v0 + v1) + side * h * ny
    elif ijk_rel is not None:
        rel = [
            ijk_rel[0] if ijk_rel[0] is not None else 0.0,
            ijk_rel[1] if ijk_rel[1] is not None else 0.0,
            ijk_rel[2] if ijk_rel[2] is not None else 0.0,
        ]
        cu = u0 + rel[ui]
        cv = v0 + rel[vi]
        radius = 0.5 * (math.hypot(u0 - cu, v0 - cv) + math.hypot(u1 - cu, v1 - cv))
        is_full = chord < 1e-4

    if cu is None or cv is None or radius < 1e-6:
        lin = math.sqrt(du * du + dv * dv + dw * dw)
        vec = ((end[0] - start[0]) / max(lin, 1e-9), (end[1] - start[1]) / max(lin, 1e-9), (end[2] - start[2]) / max(lin, 1e-9))
        return lin, vec, vec

    if is_full:
        sweep = -2.0 * math.pi if cw else 2.0 * math.pi
        ang0 = math.atan2(v0 - cv, u0 - cu)
        ang1 = ang0 + sweep
    else:
        ang0 = math.atan2(v0 - cv, u0 - cu)
        ang1 = math.atan2(v1 - cv, u1 - cu)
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

    arc_2d = radius * abs(sweep)
    total_len = math.hypot(arc_2d, dw)
    sign_t = -1.0 if cw else 1.0

    def _tan(ang: float) -> tuple[float, float, float]:
        tu = sign_t * (-math.sin(ang)) * arc_2d
        tv = sign_t * math.cos(ang) * arc_2d
        tw = dw
        norm = math.sqrt(tu * tu + tv * tv + tw * tw) or 1.0
        arr = [0.0, 0.0, 0.0]
        arr[ui] = tu / norm
        arr[vi] = tv / norm
        arr[wi] = tw / norm
        return (arr[0], arr[1], arr[2])

    return total_len, _tan(ang0), _tan(ang1)


def _compute_corner_velocity(
    v1: float,
    v2: float,
    t1: Optional[tuple[float, float, float]],
    t2: Optional[tuple[float, float, float]],
    dyn: AxisKinematicsConfig,
) -> float:
    """Compute allowable junction speed (mm/s) between two consecutive cutting segments."""
    if dyn.corner_blend_mode == "exact_stop" or t1 is None or t2 is None:
        return 0.0
    v_lim = min(v1, v2)
    if v_lim <= 1e-9:
        return 0.0
    dot = max(-1.0, min(1.0, t1[0] * t2[0] + t1[1] * t2[1] + t1[2] * t2[2]))
    # Smooth chordal velocity change: |v2 - v1| = 2 * v * sin(theta / 2)
    sin_half = math.sqrt(max(0.0, 0.5 * (1.0 - dot)))
    if sin_half < 1e-4:
        return v_lim
    dv_allow = dyn.corner_jerk_velocity_mm_s
    if dv_allow <= 0.0:
        return 0.0
    v_corner = dv_allow / (2.0 * sin_half)
    return min(v_lim, v_corner)


def _resolve_cutting_segments_with_lookahead(
    segments: list[dict[str, Any]],
    dyn: AxisKinematicsConfig,
) -> float:
    """Assign optimal corner junction speeds via forward/backward pass and sum exact segment times."""
    if not segments:
        return 0.0
    n = len(segments)
    # Apply lateral centripetal speed limit v <= sqrt(a_lat * R) on circular arcs when configured
    a_lat = float(dyn.centripetal_accel_mm_s2)
    eff_v: list[float] = []
    for seg in segments:
        v_seg = float(seg["v"])
        r_arc = seg.get("arc_radius")
        clamped = False
        if a_lat > 0.0 and r_arc is not None and float(r_arc) > 1e-4:
            v_lat = math.sqrt(a_lat * float(r_arc))
            if v_lat < v_seg:
                v_seg = v_lat
                clamped = True
        seg["centripetal_clamped"] = clamped
        eff_v.append(v_seg)

    # Junction speeds j[0..n]
    j_v = [0.0] * (n + 1)
    for i in range(1, n):
        s_prev = segments[i - 1]
        s_cur = segments[i]
        j_v[i] = _compute_corner_velocity(
            eff_v[i - 1],
            eff_v[i],
            s_prev["t_end"],
            s_cur["t_start"],
            dyn,
        )

    # Forward pass (acceleration feasibility)
    for i in range(n):
        d = segments[i]["dist"]
        a = segments[i]["accel"]
        v_max_reach = math.sqrt(j_v[i] * j_v[i] + 2.0 * a * d)
        if j_v[i + 1] > v_max_reach:
            j_v[i + 1] = v_max_reach

    # Backward pass (deceleration feasibility)
    for i in range(n - 1, -1, -1):
        d = segments[i]["dist"]
        a = segments[i]["accel"]
        v_max_reach = math.sqrt(j_v[i + 1] * j_v[i + 1] + 2.0 * a * d)
        if j_v[i] > v_max_reach:
            j_v[i] = v_max_reach

    total = 0.0
    jerk = float(dyn.jerk_mm_s3)
    for i, seg in enumerate(segments):
        dt_trap = trapezoidal_move_time_s(
            seg["dist"],
            eff_v[i],
            seg["accel"],
            v_start=j_v[i],
            v_end=j_v[i + 1],
        )
        if jerk > 0.0:
            dt = scurve_move_time_s(
                seg["dist"],
                eff_v[i],
                seg["accel"],
                jerk,
                v_start=j_v[i],
                v_end=j_v[i + 1],
            )
            seg["jerk_ovh"] = max(0.0, dt - dt_trap)
        else:
            dt = dt_trap
            seg["jerk_ovh"] = 0.0
        seg["time"] = dt
        total += dt
    return total


def _effective_path_accel(
    t_dir: tuple[float, float, float],
    dyn: AxisKinematicsConfig,
) -> float:
    """Directional acceleration limit along unit tangent vector `t_dir`."""
    candidates = []
    for comp, a_lim in (
        (abs(t_dir[0]), dyn.accel_x_mm_s2),
        (abs(t_dir[1]), dyn.accel_y_mm_s2),
        (abs(t_dir[2]), dyn.accel_z_mm_s2),
    ):
        if comp > 1e-4:
            candidates.append(a_lim / comp)
    return min(candidates) if candidates else dyn.accel_z_mm_s2


def _strip_comments(raw: str, dialect: str) -> str:
    s = raw.split(";", 1)[0]
    if dialect != "sinumerik":
        s = _PAREN_COMMENT_RE.sub("", s)
    return s.strip()


def _parse_dwell_seconds(
    word_map: dict[str, float],
    raw_code: str,
    dialect: str,
    cur_rpm: float,
) -> float:
    """Parse G04 dwell duration in seconds across Fanuc/Haas/Sinumerik/NC-210/Okuma."""
    if "X" in word_map:
        return max(0.0, float(word_map["X"]))
    if "U" in word_map:
        return max(0.0, float(word_map["U"]))
    if "F" in word_map:
        # Sinumerik G04 F<sec> and NC-210 G04 F<sec>
        return max(0.0, float(word_map["F"]))
    if "S" in word_map:
        # Dwell in spindle revolutions
        revs = max(0.0, float(word_map["S"]))
        return revs * 60.0 / max(cur_rpm, 60.0)
    if "P" in word_map:
        p_val = max(0.0, float(word_map["P"]))
        m_p = re.search(r"\bP\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", raw_code.upper())
        has_dot = bool(m_p and "." in m_p.group(1))
        if has_dot:
            return p_val
        # Fanuc/Haas/Mazak/Syntec: integer P without decimal is milliseconds (e.g. P1500 = 1.5s)
        if dialect in {"fanuc", "haas", "mazak", "syntec", "brother", "okuma"}:
            return p_val / 1000.0 if p_val >= 10.0 else p_val
        return p_val
    return 0.0


def _detect_dialect_fast(gcode: str) -> str:
    upper = gcode.upper()
    if "BEGIN PGM" in upper or "TOOL CALL" in upper:
        return "heidenhain"
    if any(t in upper for t in ("DIAMON", "CYCLE83", "CYCLE800", "CR=")):
        return "sinumerik"
    if "NC-210" in upper or "NC-310" in upper or "BALT-SYSTEM" in upper or "BALTSYSTEM" in upper:
        return "baltsystem"
    if any(t in upper for t in ("G112", "G234", "G187", "HAAS")):
        return "haas"
    if any(t in upper for t in ("BROTHER", "SPEEDIO")):
        return "brother"
    if "MAZAK" in upper:
        return "mazak"
    if "OKUMA" in upper or "G137" in upper:
        return "okuma"
    if "SYNTEC" in upper:
        return "syntec"
    return "fanuc"


def _css_rpm_for_radius(vc_m_min: float, radius_mm: float, max_rpm: float) -> float:
    d = max(abs(radius_mm) * 2.0, 4.0)
    rpm = (1000.0 * max(vc_m_min, 1.0)) / (math.pi * d)
    return max(50.0, min(rpm, max(max_rpm, 50.0)))


def _station_index_time(
    prev_tool: Optional[int],
    new_tool: int,
    dyn: AxisKinematicsConfig,
) -> float:
    t = dyn.tool_change_time_sec
    if prev_tool is not None and dyn.turret_index_per_station_sec > 0.0 and dyn.turret_positions > 1:
        n = dyn.turret_positions
        diff = abs((new_tool - prev_tool) % n)
        steps = min(diff, n - diff)
        t += steps * dyn.turret_index_per_station_sec
    return t


def _estimate_drill_cycle_time(
    r_plane: float,
    z_bottom: float,
    peck_q: float,
    feed_mm_s: float,
    dyn: AxisKinematicsConfig,
    retract_z: float = 0.0,
    dwell_bottom_s: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Return (cut_time_s, rapid_time_s, dwell_s, cut_len_mm, rapid_len_mm) for G81/G83/CYCLE83."""
    depth = abs(r_plane - z_bottom)
    if depth <= 1e-6:
        return 0.0, 0.0, dwell_bottom_s, 0.0, 0.0
    q = max(float(peck_q), 0.0)
    if q <= 1e-6 or q >= depth:
        # Single-pass drilling (G81)
        t_cut = trapezoidal_move_time_s(depth, feed_mm_s, dyn.accel_z_mm_s2)
        t_rap = trapezoidal_move_time_s(
            max(depth, abs(retract_z - z_bottom)),
            dyn.rapid_rate_z_mm_min / 60.0,
            dyn.accel_z_mm_s2,
        )
        return t_cut, t_rap, dwell_bottom_s, depth, max(depth, abs(retract_z - z_bottom))

    # Full-retract peck drilling (G83 / CYCLE83)
    cut_time = 0.0
    rap_time = 0.0
    cut_len = 0.0
    rap_len = 0.0
    vz_rap = dyn.rapid_rate_z_mm_min / 60.0
    clearance = 1.0
    cur_depth = 0.0
    while cur_depth < depth - 1e-6:
        next_depth = min(depth, cur_depth + q)
        if cur_depth > 0.0:
            approach = max(0.0, cur_depth - clearance)
            rap_time += trapezoidal_move_time_s(approach, vz_rap, dyn.accel_z_mm_s2)
            rap_len += approach
            cut_stroke = (next_depth - cur_depth) + clearance
        else:
            cut_stroke = next_depth
        cut_time += trapezoidal_move_time_s(cut_stroke, feed_mm_s, dyn.accel_z_mm_s2)
        cut_len += cut_stroke
        # Full retract to R-plane
        rap_time += trapezoidal_move_time_s(next_depth, vz_rap, dyn.accel_z_mm_s2)
        rap_len += next_depth
        cur_depth = next_depth

    return cut_time, rap_time, dwell_bottom_s, cut_len, rap_len


def _estimate_tap_cycle_time(
    r_plane: float,
    z_bottom: float,
    pitch: float,
    rpm: float,
    dyn: AxisKinematicsConfig,
) -> tuple[float, float, float]:
    """Return (cut_time_s, spindle_rev_time_s, cut_len_mm) for rigid tapping (G84 / CYCLE84)."""
    depth = abs(r_plane - z_bottom)
    if depth <= 1e-6:
        return 0.0, 0.0, 0.0
    v_tap = max(abs(pitch) * max(rpm, 50.0) / 60.0, 0.5)
    t_down = trapezoidal_move_time_s(depth, v_tap, dyn.accel_z_mm_s2)
    t_up = trapezoidal_move_time_s(depth, v_tap, dyn.accel_z_mm_s2)
    t_rev = _spindle_transition_time_s(rpm, 1, rpm, -1, dyn)
    return t_down + t_up, t_rev, 2.0 * depth


def estimate_gcode_cycle_time(
    gcode: str,
    machine: Any = None,
    dynamics: Optional[AxisKinematicsConfig] = None,
    dialect: str = "auto",
) -> CycleTimeBreakdown:
    """Estimate exact CNC machining cycle time from raw G-code text."""
    dyn = dynamics if dynamics is not None else default_dynamics_for_machine(machine)
    d_norm = _detect_dialect_fast(gcode) if (not dialect or dialect == "auto") else dialect.lower()

    is_lathe = False
    if machine is not None:
        is_lathe = bool(getattr(machine, "diameter_programming", False))
    else:
        u = gcode.upper()
        is_lathe = any(k in u for k in ("DIAMON", "G96", "G71 ", "G76 ", "G18")) and "G17" not in u

    diam_mode = is_lathe
    abs_mode = True  # G90
    feed_mode = "G99" if is_lathe else "G98"  # G99/G95 = mm/rev, G98/G94 = mm/min
    spindle_mode = "G97"  # G97 = RPM, G96 = CSS
    spindle_max_rpm = float(getattr(machine, "spindle_max_rpm", 4000.0) or 4000.0)
    spindle_cmd = 1200.0
    cur_rpm = 0.0
    cur_dir = 0  # 0=stop, +1=M03, -1=M04
    cur_feed = 200.0 if feed_mode == "G98" else 0.2
    plane = "G18" if is_lathe else "G17"
    active_g = 0
    polar_active = False
    cur_tool: Optional[int] = None
    pending_tool: Optional[int] = None

    pos: dict[str, float] = {"X": 0.0, "Y": 0.0, "Z": 50.0, "W": 0.0, "A": 0.0, "B": 0.0, "C": 0.0}
    has_pos = False

    # Accumulators
    rapid_time = 0.0
    tc_time = 0.0
    spindle_time = 0.0
    dwell_time = 0.0
    ideal_cut_time = 0.0
    cut_len = 0.0
    rap_len = 0.0
    tc_count = 0
    dwell_count = 0
    spindle_changes = 0
    blocks_processed = 0
    pending_rapid_overlap = 0.0

    # Pending cutting segment chain for look-ahead velocity profiling
    cut_chain: list[dict[str, Any]] = []
    cut_time_total = 0.0
    jerk_ovh_total = 0.0
    centripetal_clamped = 0

    # Per-operation tracking
    cur_op = OperationCycleTimeBreakdown(index=1, label="Main")
    per_op: list[OperationCycleTimeBreakdown] = [cur_op]

    def _flush_cut_chain() -> None:
        nonlocal cut_time_total, jerk_ovh_total, centripetal_clamped
        if not cut_chain:
            return
        dt = _resolve_cutting_segments_with_lookahead(cut_chain, dyn)
        cut_time_total += dt
        for seg in cut_chain:
            seg["op"].cutting_time_sec += seg["time"]
            jerk_ovh_total += float(seg.get("jerk_ovh", 0.0))
            if seg.get("centripetal_clamped"):
                centripetal_clamped += 1
        cut_chain.clear()

    def _feed_mm_s(rad_mm: float) -> float:
        if spindle_mode == "G96":
            eff_rpm = _css_rpm_for_radius(spindle_cmd, rad_mm, spindle_max_rpm)
        else:
            eff_rpm = max(spindle_cmd if cur_dir != 0 else 1000.0, 50.0)
        if feed_mode == "G98":
            return max(cur_feed / 60.0, 0.05)
        return max((cur_feed * eff_rpm) / 60.0, 0.05)

    for raw in gcode.splitlines():
        s_strip = raw.strip()
        if not s_strip or s_strip.startswith("%"):
            continue
        # Detect top-level operation comment headers like "(01 Face)" or "; 01 Face"
        s_no_n = re.sub(r"^N\d+\s+", "", s_strip)
        if _OP_HEADER_PAREN_RE.match(s_no_n) or _OP_HEADER_SEMI_RE.match(s_no_n):
            _flush_cut_chain()
            lbl = s_no_n.strip("(); ").strip()
            if cur_op.cutting_length_mm > 0 or cur_op.rapid_length_mm > 0 or cur_op.tool_change_time_sec > 0:
                cur_op = OperationCycleTimeBreakdown(index=len(per_op) + 1, label=lbl)
                per_op.append(cur_op)
            else:
                cur_op.label = lbl
            continue

        code = _strip_comments(s_strip, d_norm).upper()
        if not code:
            continue
        blocks_processed += 1

        # Handle Sinumerik canned cycles before word splitting
        if "CYCLE83(" in code or "CYCLE81(" in code:
            _flush_cut_chain()
            m_c = re.search(r"CYCLE8[13]\(([^)]*)\)", code)
            args = [a.strip() for a in m_c.group(1).split(",")] if m_c else []
            try:
                r_pl = float(args[1]) if len(args) > 1 and args[1] else 3.0
                z_bot = float(args[3]) if len(args) > 3 and args[3] else -10.0
                peck = float(args[4]) if ("CYCLE83" in code and len(args) > 4 and args[4]) else 0.0
            except ValueError:
                r_pl, z_bot, peck = 3.0, -10.0, 0.0
            tc, tr, td, cl, rl = _estimate_drill_cycle_time(
                r_pl, z_bot, peck, _feed_mm_s(pos["X"]), dyn, retract_z=r_pl
            )
            cut_time_total += tc
            rapid_time += tr
            dwell_time += td
            cut_len += cl
            rap_len += rl
            ideal_cut_time += cl / max(_feed_mm_s(pos["X"]), 0.05)
            cur_op.cutting_time_sec += tc
            cur_op.rapid_time_sec += tr
            cur_op.dwell_time_sec += td
            cur_op.cutting_length_mm += cl
            cur_op.rapid_length_mm += rl
            continue

        if "CYCLE84(" in code:
            _flush_cut_chain()
            m_c = re.search(r"CYCLE84\(([^)]*)\)", code)
            args = [a.strip() for a in m_c.group(1).split(",")] if m_c else []
            try:
                r_pl = float(args[1]) if len(args) > 1 and args[1] else 5.0
                z_bot = float(args[3]) if len(args) > 3 and args[3] else -15.0
                pitch = float(args[7]) if len(args) > 7 and args[7] else 1.25
            except ValueError:
                r_pl, z_bot, pitch = 5.0, -15.0, 1.25
            tc, trev, cl = _estimate_tap_cycle_time(r_pl, z_bot, pitch, max(cur_rpm, 300.0), dyn)
            cut_time_total += tc
            spindle_time += trev
            cut_len += cl
            ideal_cut_time += tc
            cur_op.cutting_time_sec += tc
            cur_op.spindle_time_sec += trev
            cur_op.cutting_length_mm += cl
            continue

        words = _ISO_WORD_RE.findall(code)
        if not words:
            continue

        word_map: dict[str, float] = {}
        g_codes: list[float] = []
        m_codes: list[int] = []
        has_axis_word = False
        new_tool_word: Optional[int] = None
        new_spindle_val: Optional[float] = None
        new_dir: Optional[int] = None
        is_dwell_block = False
        block_g_motion: Optional[int] = None

        # Detect G04 before applying F/S as modal cutting parameters (G04 F<sec> / G04 S<rev>!)
        block_has_g04 = any(k == "G" and float(v) == 4.0 for k, v in words)

        for key, val_s in words:
            val = float(val_s)
            if key == "N":
                continue
            if key == "G":
                g_codes.append(val)
                if val == 90.0:
                    abs_mode = True
                elif val == 91.0:
                    abs_mode = False
                elif val in {17.0, 18.0, 19.0}:
                    plane = f"G{int(val)}"
                elif val in {94.0, 98.0} and d_norm != "fanuc_canned":
                    # On lathes G98=mm/min, G99=mm/rev; on mills G94=mm/min, G95=mm/rev
                    if val == 94.0 or (is_lathe and val == 98.0):
                        feed_mode = "G98"
                elif val == 95.0 or (is_lathe and val == 99.0):
                    feed_mode = "G99"
                elif val == 96.0:
                    spindle_mode = "G96"
                elif val == 97.0:
                    spindle_mode = "G97"
                elif val == 50.0 and is_lathe and "S" in code:
                    # Handled below via word_map
                    pass
                elif val == 4.0:
                    is_dwell_block = True
                elif val in {112.0, 12.1}:
                    polar_active = True
                elif val in {113.0, 13.1}:
                    polar_active = False
                elif val in {0.0, 1.0, 2.0, 3.0, 32.0, 33.0, 81.0, 82.0, 83.0, 84.0, 85.0}:
                    active_g = int(val)
                    block_g_motion = int(val)
                continue
            if key == "M":
                mc = int(round(val))
                m_codes.append(mc)
                if mc == 3:
                    new_dir = 1
                elif mc == 4:
                    new_dir = -1
                elif mc == 5:
                    new_dir = 0
                continue
            if key == "T":
                new_tool_word = int(round(val))
                word_map[key] = val
                continue
            if key == "S":
                if not block_has_g04:
                    new_spindle_val = val
                word_map[key] = val
                continue
            if key == "F":
                if not block_has_g04:
                    cur_feed = max(0.001, val)
                word_map[key] = val
                continue
            if key == "DIAMON":
                diam_mode = True
                continue
            if key == "DIAMOF":
                diam_mode = False
                continue
            if key in {"X", "Y", "Z", "W", "A", "B", "C", "U"}:
                has_axis_word = True
            word_map[key] = val

        # Check standalone word tokens DIAMON / DIAMOF / M06 / etc.
        if "DIAMON" in code:
            diam_mode = True
        if "DIAMOF" in code:
            diam_mode = False

        # G50 S<max_rpm> clamp on lathes
        if 50.0 in g_codes and new_spindle_val is not None:
            spindle_max_rpm = max(50.0, new_spindle_val)
            new_spindle_val = None

        # Skip pure reference-return home blocks (G28/G53) from cutting metrics
        is_ref_return = any(g in {28.0, 53.0, 30.0} for g in g_codes)

        # Tool change detection: explicit M06, Balt-System Tnn.oo, or lathe Txxxx with offset change
        is_m06 = 6 in m_codes
        if new_tool_word is not None:
            raw_t_val = word_map.get("T")
            is_dotted_t = (
                d_norm == "baltsystem"
                and raw_t_val is not None
                and abs(raw_t_val - round(raw_t_val)) > 1e-4
            )
            if is_dotted_t and raw_t_val is not None:
                t_num = int(raw_t_val)
            else:
                t_num = new_tool_word // 100 if (is_lathe and new_tool_word >= 100) else new_tool_word
            if is_m06 or (is_dotted_t and t_num != cur_tool):
                _flush_cut_chain()
                dt_tc = _station_index_time(cur_tool, t_num, dyn)
                tc_time += dt_tc
                tc_count += 1
                cur_op.tool_change_time_sec += dt_tc
                cur_tool = t_num
                pending_tool = None
            elif is_lathe and new_tool_word >= 100 and t_num != cur_tool and new_tool_word % 100 != 0:
                _flush_cut_chain()
                dt_tc = _station_index_time(cur_tool, t_num, dyn)
                tc_time += dt_tc
                tc_count += 1
                cur_op.tool_change_time_sec += dt_tc
                cur_tool = t_num
                pending_tool = None
            else:
                pending_tool = t_num
        elif is_m06 and pending_tool is not None:
            _flush_cut_chain()
            dt_tc = _station_index_time(cur_tool, pending_tool, dyn)
            tc_time += dt_tc
            tc_count += 1
            cur_op.tool_change_time_sec += dt_tc
            cur_tool = pending_tool
            pending_tool = None

        # Spindle speed / direction change
        if new_spindle_val is not None or new_dir is not None:
            if new_spindle_val is not None:
                spindle_cmd = max(0.0, new_spindle_val)
            target_dir = cur_dir if new_dir is None else new_dir
            if spindle_mode == "G96":
                target_rpm = _css_rpm_for_radius(spindle_cmd, pos["X"], spindle_max_rpm) if target_dir != 0 else 0.0
            else:
                target_rpm = min(spindle_cmd, spindle_max_rpm) if target_dir != 0 else 0.0

            if target_dir != cur_dir or abs(target_rpm - cur_rpm) > 10.0:
                dt_sp = _spindle_transition_time_s(cur_rpm, cur_dir, target_rpm, target_dir, dyn)
                if 19 in m_codes:
                    dt_sp += dyn.spindle_orient_time_sec
                if dt_sp > 0.0:
                    _flush_cut_chain()
                    if dyn.spindle_concurrent_with_rapid and target_dir != 0:
                        pending_rapid_overlap += dt_sp
                    else:
                        spindle_time += dt_sp
                        cur_op.spindle_time_sec += dt_sp
                    spindle_changes += 1
                cur_rpm = target_rpm
                cur_dir = target_dir

        # Dwell G04
        if is_dwell_block:
            _flush_cut_chain()
            dt_dw = _parse_dwell_seconds(word_map, code, d_norm, cur_rpm)
            if dt_dw > 0.0:
                dwell_time += dt_dw
                dwell_count += 1
                cur_op.dwell_time_sec += dt_dw
            continue

        # Canned drilling/tapping cycles (ISO)
        if block_g_motion in {81, 82, 83, 84} and not is_ref_return:
            _flush_cut_chain()
            # Rapid XY move to hole center first if specified
            deltas_xy: dict[str, float] = {}
            for ax in ("X", "Y"):
                if ax in word_map:
                    v_new = word_map[ax]
                    if ax == "X" and diam_mode and not polar_active:
                        v_new *= 0.5
                    deltas_xy[ax] = v_new - pos[ax] if abs_mode else v_new
                    pos[ax] = pos[ax] + deltas_xy[ax]
            if deltas_xy:
                tr_xy, rl_xy = _axis_rapid_time_s(deltas_xy, dyn)
                rapid_time += tr_xy
                rap_len += rl_xy
                cur_op.rapid_time_sec += tr_xy
                cur_op.rapid_length_mm += rl_xy

            r_pl = word_map.get("R", pos["Z"])
            z_bot = word_map.get("Z", r_pl)
            peck_q = word_map.get("Q", 0.0) if block_g_motion == 83 else 0.0
            dw_p = _parse_dwell_seconds({"P": word_map["P"]}, code, d_norm, cur_rpm) if "P" in word_map else 0.0
            if block_g_motion == 84:
                pitch = cur_feed if feed_mode == "G99" else (cur_feed / max(cur_rpm, 100.0))
                tc, trev, cl = _estimate_tap_cycle_time(r_pl, z_bot, pitch, max(cur_rpm, 200.0), dyn)
                cut_time_total += tc
                spindle_time += trev
                cut_len += cl
                ideal_cut_time += tc
                cur_op.cutting_time_sec += tc
                cur_op.spindle_time_sec += trev
                cur_op.cutting_length_mm += cl
            else:
                tc, tr, td, cl, rl = _estimate_drill_cycle_time(
                    r_pl, z_bot, peck_q, _feed_mm_s(pos["X"]), dyn, retract_z=r_pl, dwell_bottom_s=dw_p
                )
                cut_time_total += tc
                rapid_time += tr
                dwell_time += td
                cut_len += cl
                rap_len += rl
                ideal_cut_time += cl / max(_feed_mm_s(pos["X"]), 0.05)
                cur_op.cutting_time_sec += tc
                cur_op.rapid_time_sec += tr
                cur_op.dwell_time_sec += td
                cur_op.cutting_length_mm += cl
                cur_op.rapid_length_mm += rl
                if dw_p > 0.0:
                    dwell_count += 1
            pos["Z"] = r_pl
            has_pos = True
            continue

        if not has_axis_word or is_ref_return:
            continue

        # Compute target position & deltas
        next_pos = dict(pos)
        deltas: dict[str, float] = {}
        for ax in ("X", "Y", "Z", "W", "A", "B", "C"):
            if ax in word_map:
                raw_v = word_map[ax]
                if ax == "X" and diam_mode and not polar_active:
                    raw_v *= 0.5
                if abs_mode:
                    deltas[ax] = raw_v - pos[ax]
                    next_pos[ax] = raw_v
                else:
                    deltas[ax] = raw_v
                    next_pos[ax] = pos[ax] + raw_v
        if is_lathe and "U" in word_map:
            du = word_map["U"] * (0.5 if (diam_mode and not polar_active) else 1.0)
            deltas["X"] = deltas.get("X", 0.0) + du
            next_pos["X"] = pos["X"] + du

        start_xyz = (pos["X"], pos["Y"], pos["Z"])
        end_xyz = (next_pos["X"], next_pos["Y"], next_pos["Z"])

        if active_g == 0:
            _flush_cut_chain()
            if has_pos:
                tr, rl = _axis_rapid_time_s(deltas, dyn)
                if pending_rapid_overlap > 0.0:
                    if pending_rapid_overlap > tr:
                        spindle_time += pending_rapid_overlap - tr
                        cur_op.spindle_time_sec += pending_rapid_overlap - tr
                    pending_rapid_overlap = 0.0
                rapid_time += tr
                rap_len += rl
                cur_op.rapid_time_sec += tr
                cur_op.rapid_length_mm += rl
            pos = next_pos
            has_pos = True
            continue

        # Cutting moves (G01 / G02 / G03 / G32 / G33)
        if pending_rapid_overlap > 0.0:
            spindle_time += pending_rapid_overlap
            cur_op.spindle_time_sec += pending_rapid_overlap
            pending_rapid_overlap = 0.0

        mid_r = 0.5 * (abs(pos["X"]) + abs(next_pos["X"]))
        v_cut = _feed_mm_s(mid_r)

        arc_r_eff: Optional[float] = None
        if active_g in {2, 3}:
            r_val = word_map.get("CR", word_map.get("R"))
            ijk_rel = (
                (word_map.get("I"), word_map.get("J"), word_map.get("K"))
                if any(k in word_map for k in ("I", "J", "K"))
                else None
            )
            seg_len, t_start, t_end = _arc_length_and_tangents(
                start_xyz, end_xyz, plane=plane, cw=(active_g == 2), r_val=r_val, ijk_rel=ijk_rel
            )
            if r_val is not None and abs(r_val) > 1e-4:
                arc_r_eff = abs(float(r_val))
            elif ijk_rel is not None:
                i_v = float(ijk_rel[0] or 0.0)
                j_v_c = float(ijk_rel[1] or 0.0)
                k_v = float(ijk_rel[2] or 0.0)
                r_ijk = math.sqrt(i_v * i_v + j_v_c * j_v_c + k_v * k_v)
                if r_ijk > 1e-4:
                    arc_r_eff = r_ijk
        else:
            dx, dy, dz = end_xyz[0] - start_xyz[0], end_xyz[1] - start_xyz[1], end_xyz[2] - start_xyz[2]
            seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
            if seg_len > 1e-9:
                t_start = t_end = (dx / seg_len, dy / seg_len, dz / seg_len)
            else:
                t_start = t_end = (0.0, 0.0, 1.0)

        if seg_len > 1e-9:
            cut_len += seg_len
            ideal_cut_time += seg_len / max(v_cut, 1e-6)
            cur_op.cutting_length_mm += seg_len
            cut_chain.append(
                {
                    "dist": seg_len,
                    "v": v_cut,
                    "accel": _effective_path_accel(t_start, dyn),
                    "t_start": t_start,
                    "t_end": t_end,
                    "arc_radius": arc_r_eff,
                    "time": 0.0,
                    "op": cur_op,
                }
            )
        pos = next_pos
        has_pos = True

    if pending_rapid_overlap > 0.0:
        spindle_time += pending_rapid_overlap
        cur_op.spindle_time_sec += pending_rapid_overlap
    _flush_cut_chain()

    blk_ovh = blocks_processed * dyn.block_overhead_sec
    total = cut_time_total + rapid_time + tc_time + spindle_time + dwell_time + blk_ovh
    accel_ovh = max(0.0, cut_time_total - ideal_cut_time)

    # Round per-operation totals
    clean_ops: list[OperationCycleTimeBreakdown] = []
    for op in per_op:
        op.total_time_sec = round(
            op.cutting_time_sec + op.rapid_time_sec + op.tool_change_time_sec + op.spindle_time_sec + op.dwell_time_sec,
            3,
        )
        op.cutting_time_sec = round(op.cutting_time_sec, 3)
        op.rapid_time_sec = round(op.rapid_time_sec, 3)
        op.tool_change_time_sec = round(op.tool_change_time_sec, 3)
        op.spindle_time_sec = round(op.spindle_time_sec, 3)
        op.dwell_time_sec = round(op.dwell_time_sec, 3)
        op.cutting_length_mm = round(op.cutting_length_mm, 3)
        op.rapid_length_mm = round(op.rapid_length_mm, 3)
        if op.total_time_sec > 0 or op.cutting_length_mm > 0 or op.rapid_length_mm > 0:
            clean_ops.append(op)

    return CycleTimeBreakdown(
        total_time_sec=round(total, 3),
        cutting_time_sec=round(cut_time_total, 3),
        rapid_time_sec=round(rapid_time, 3),
        tool_change_time_sec=round(tc_time, 3),
        spindle_time_sec=round(spindle_time, 3),
        dwell_time_sec=round(dwell_time, 3),
        block_overhead_sec=round(blk_ovh, 3),
        ideal_constant_feed_time_sec=round(ideal_cut_time, 3),
        accel_overhead_sec=round(accel_ovh, 3),
        scurve_jerk_overhead_sec=round(jerk_ovh_total, 4),
        centripetal_clamped_arcs=centripetal_clamped,
        cutting_length_mm=round(cut_len, 3),
        rapid_length_mm=round(rap_len, 3),
        tool_change_count=tc_count,
        dwell_count=dwell_count,
        spindle_changes=spindle_changes,
        blocks_processed=blocks_processed,
        dialect=d_norm,
        rapid_mode=dyn.rapid_mode,
        corner_blend_mode=dyn.corner_blend_mode,
        per_operation=clean_ops,
    )


def estimate_cldata_cycle_time(
    setup_tp: SetupToolpath,
    machine: Any = None,
    dynamics: Optional[AxisKinematicsConfig] = None,
) -> CycleTimeBreakdown:
    """Estimate exact CNC cycle time directly from controller-neutral CLData (`SetupToolpath`)."""
    dyn = dynamics if dynamics is not None else default_dynamics_for_machine(machine)
    spindle_max_rpm = float(getattr(machine, "spindle_max_rpm", 4000.0) or 4000.0)
    is_lathe = bool(getattr(machine, "diameter_programming", False)) if machine is not None else False
    plane_default = "G18" if is_lathe else "G17"

    pos: dict[str, float] = {"X": 0.0, "Y": 0.0, "Z": 50.0, "W": 0.0, "A": 0.0, "B": 0.0, "C": 0.0}
    cur_rpm = 0.0
    cur_dir = 0
    spindle_mode = SpindleMode.RPM
    spindle_cmd = 1200.0
    cur_feed = 200.0
    feed_mode = "G99" if is_lathe else "G98"
    cur_tool: Optional[int] = None

    rapid_time = 0.0
    tc_time = 0.0
    spindle_time = 0.0
    dwell_time = 0.0
    ideal_cut_time = 0.0
    cut_time_total = 0.0
    cut_len = 0.0
    rap_len = 0.0
    tc_count = 0
    dwell_count = 0
    spindle_changes = 0
    blocks_processed = 0

    cut_chain: list[dict[str, Any]] = []
    per_op: list[OperationCycleTimeBreakdown] = []
    jerk_ovh_total = 0.0
    centripetal_clamped = 0

    def _flush(op_bd: OperationCycleTimeBreakdown) -> None:
        nonlocal cut_time_total, jerk_ovh_total, centripetal_clamped
        if not cut_chain:
            return
        dt = _resolve_cutting_segments_with_lookahead(cut_chain, dyn)
        cut_time_total += dt
        for seg in cut_chain:
            seg["op"].cutting_time_sec += seg["time"]
            jerk_ovh_total += float(seg.get("jerk_ovh", 0.0))
            if seg.get("centripetal_clamped"):
                centripetal_clamped += 1
        cut_chain.clear()

    def _feed_mm_s(rad_mm: float, is_live_or_polar: bool) -> float:
        if spindle_mode == SpindleMode.CSS and not is_live_or_polar:
            eff_rpm = _css_rpm_for_radius(spindle_cmd, rad_mm, spindle_max_rpm)
        else:
            eff_rpm = max(cur_rpm if cur_dir != 0 else 1200.0, 50.0)
        if feed_mode == "G98" or is_live_or_polar:
            return max(cur_feed / 60.0, 0.05)
        return max((cur_feed * eff_rpm) / 60.0, 0.05)

    for idx, op in enumerate(setup_tp.operations, start=1):
        op_bd = OperationCycleTimeBreakdown(index=idx, label=op.operation_name)
        per_op.append(op_bd)
        plane = "G17" if (op.is_polar or op.live_tool or op.is_5axis) else plane_default

        for b in op.blocks:
            blocks_processed += 1
            if b.feed_mode:
                feed_mode = b.feed_mode
            if b.feed is not None and b.feed > 0:
                cur_feed = float(b.feed)

            if b.motion == MotionType.TOOL_CHANGE:
                _flush(op_bd)
                tn = b.tool_number if b.tool_number is not None else op.tool_number
                dt_tc = _station_index_time(cur_tool, tn, dyn)
                tc_time += dt_tc
                tc_count += 1
                op_bd.tool_change_time_sec += dt_tc
                cur_tool = tn
                continue

            if b.motion == MotionType.SPINDLE or b.spindle_speed is not None:
                if b.spindle_mode is not None:
                    spindle_mode = b.spindle_mode
                if b.spindle_speed is not None:
                    spindle_cmd = float(b.spindle_speed)
                if b.spindle_mode == SpindleMode.STOP:
                    t_dir = 0
                elif b.spindle_dir == "M04":
                    t_dir = -1
                else:
                    t_dir = 1
                t_rpm = (
                    0.0
                    if t_dir == 0
                    else (
                        _css_rpm_for_radius(spindle_cmd, pos["X"], b.max_rpm or spindle_max_rpm)
                        if spindle_mode == SpindleMode.CSS
                        else min(spindle_cmd, b.max_rpm or spindle_max_rpm)
                    )
                )
                if t_dir != cur_dir or abs(t_rpm - cur_rpm) > 10.0:
                    dt_sp = _spindle_transition_time_s(cur_rpm, cur_dir, t_rpm, t_dir, dyn)
                    if dt_sp > 0.0:
                        _flush(op_bd)
                        spindle_time += dt_sp
                        op_bd.spindle_time_sec += dt_sp
                        spindle_changes += 1
                    cur_rpm = t_rpm
                    cur_dir = t_dir
                if b.motion == MotionType.SPINDLE:
                    continue

            if b.motion == MotionType.DWELL:
                _flush(op_bd)
                dt_dw = float(b.feed) if (b.feed is not None and b.feed > 0) else 0.5
                dwell_time += dt_dw
                dwell_count += 1
                op_bd.dwell_time_sec += dt_dw
                continue

            if b.motion == MotionType.DRILL_CYCLE and b.drill_cycle is not None:
                _flush(op_bd)
                dc = b.drill_cycle
                v_f = max((dc.feed * max(cur_rpm, 300.0)) / 60.0 if feed_mode == "G99" else dc.feed / 60.0, 0.05)
                tc, tr, td, cl, rl = _estimate_drill_cycle_time(
                    dc.r_plane, dc.z_bottom, dc.peck_q, v_f, dyn, retract_z=dc.r_plane
                )
                cut_time_total += tc
                rapid_time += tr
                dwell_time += td
                cut_len += cl
                rap_len += rl
                ideal_cut_time += cl / max(v_f, 0.05)
                op_bd.cutting_time_sec += tc
                op_bd.rapid_time_sec += tr
                op_bd.dwell_time_sec += td
                op_bd.cutting_length_mm += cl
                op_bd.rapid_length_mm += rl
                continue

            if b.motion == MotionType.TAP_CYCLE and b.tap_cycle is not None:
                _flush(op_bd)
                tc_d = b.tap_cycle
                tc, trev, cl = _estimate_tap_cycle_time(tc_d.r_plane, tc_d.z_bottom, tc_d.pitch, float(tc_d.rpm), dyn)
                cut_time_total += tc
                spindle_time += trev
                cut_len += cl
                ideal_cut_time += tc
                op_bd.cutting_time_sec += tc
                op_bd.spindle_time_sec += trev
                op_bd.cutting_length_mm += cl
                continue

            next_pos = dict(pos)
            if b.x is not None:
                next_pos["X"] = float(b.x)
            if b.y is not None:
                next_pos["Y"] = float(b.y)
            if b.c is not None and b.is_polar_coords:
                next_pos["Y"] = float(b.c)
            elif b.c is not None:
                next_pos["C"] = float(b.c)
            if b.z is not None:
                next_pos["Z"] = float(b.z)
            if b.w is not None:
                next_pos["W"] = float(b.w)
            if b.a is not None:
                next_pos["A"] = float(b.a)
            if b.b is not None:
                next_pos["B"] = float(b.b)

            deltas = {ax: next_pos[ax] - pos[ax] for ax in pos}
            if b.motion == MotionType.RAPID:
                _flush(op_bd)
                tr, rl = _axis_rapid_time_s(deltas, dyn)
                rapid_time += tr
                rap_len += rl
                op_bd.rapid_time_sec += tr
                op_bd.rapid_length_mm += rl
                pos = next_pos
                continue

            if b.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW, MotionType.THREAD_PASS}:
                s_xyz = (pos["X"], pos["Y"], pos["Z"])
                e_xyz = (next_pos["X"], next_pos["Y"], next_pos["Z"])
                arc_r_eff: Optional[float] = None
                if b.motion in {MotionType.ARC_CW, MotionType.ARC_CCW}:
                    ijk = (b.i, b.j, b.k) if (b.i is not None or b.j is not None or b.k is not None) else None
                    seg_len, ts, te = _arc_length_and_tangents(
                        s_xyz, e_xyz, plane=plane, cw=(b.motion == MotionType.ARC_CW), r_val=b.r, ijk_rel=ijk
                    )
                    if b.r is not None and abs(b.r) > 1e-4:
                        arc_r_eff = abs(float(b.r))
                    elif ijk is not None:
                        r_ijk = math.sqrt(float(ijk[0] or 0.0) ** 2 + float(ijk[1] or 0.0) ** 2 + float(ijk[2] or 0.0) ** 2)
                        if r_ijk > 1e-4:
                            arc_r_eff = r_ijk
                else:
                    dx, dy, dz = e_xyz[0] - s_xyz[0], e_xyz[1] - s_xyz[1], e_xyz[2] - s_xyz[2]
                    seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if seg_len > 1e-9:
                        ts = te = (dx / seg_len, dy / seg_len, dz / seg_len)
                    else:
                        ts = te = (0.0, 0.0, 1.0)
                if seg_len > 1e-9:
                    v_c = _feed_mm_s(0.5 * (abs(pos["X"]) + abs(next_pos["X"])), b.live_tool or b.is_polar_coords)
                    cut_len += seg_len
                    ideal_cut_time += seg_len / max(v_c, 1e-6)
                    op_bd.cutting_length_mm += seg_len
                    cut_chain.append(
                        {
                            "dist": seg_len,
                            "v": v_c,
                            "accel": _effective_path_accel(ts, dyn),
                            "t_start": ts,
                            "t_end": te,
                            "arc_radius": arc_r_eff,
                            "time": 0.0,
                            "op": op_bd,
                        }
                    )
                pos = next_pos

        _flush(op_bd)
        op_bd.total_time_sec = round(
            op_bd.cutting_time_sec + op_bd.rapid_time_sec + op_bd.tool_change_time_sec + op_bd.spindle_time_sec + op_bd.dwell_time_sec,
            3,
        )
        op_bd.cutting_time_sec = round(op_bd.cutting_time_sec, 3)
        op_bd.rapid_time_sec = round(op_bd.rapid_time_sec, 3)
        op_bd.tool_change_time_sec = round(op_bd.tool_change_time_sec, 3)
        op_bd.spindle_time_sec = round(op_bd.spindle_time_sec, 3)
        op_bd.dwell_time_sec = round(op_bd.dwell_time_sec, 3)
        op_bd.cutting_length_mm = round(op_bd.cutting_length_mm, 3)
        op_bd.rapid_length_mm = round(op_bd.rapid_length_mm, 3)

    blk_ovh = blocks_processed * dyn.block_overhead_sec
    total = cut_time_total + rapid_time + tc_time + spindle_time + dwell_time + blk_ovh
    accel_ovh = max(0.0, cut_time_total - ideal_cut_time)

    return CycleTimeBreakdown(
        total_time_sec=round(total, 3),
        cutting_time_sec=round(cut_time_total, 3),
        rapid_time_sec=round(rapid_time, 3),
        tool_change_time_sec=round(tc_time, 3),
        spindle_time_sec=round(spindle_time, 3),
        dwell_time_sec=round(dwell_time, 3),
        block_overhead_sec=round(blk_ovh, 3),
        ideal_constant_feed_time_sec=round(ideal_cut_time, 3),
        accel_overhead_sec=round(accel_ovh, 3),
        scurve_jerk_overhead_sec=round(jerk_ovh_total, 4),
        centripetal_clamped_arcs=centripetal_clamped,
        cutting_length_mm=round(cut_len, 3),
        rapid_length_mm=round(rap_len, 3),
        tool_change_count=tc_count,
        dwell_count=dwell_count,
        spindle_changes=spindle_changes,
        blocks_processed=blocks_processed,
        dialect="cldata",
        rapid_mode=dyn.rapid_mode,
        corner_blend_mode=dyn.corner_blend_mode,
        per_operation=per_op,
    )


__all__ = [
    "AxisKinematicsConfig",
    "CycleTimeBreakdown",
    "OperationCycleTimeBreakdown",
    "default_dynamics_for_machine",
    "estimate_cldata_cycle_time",
    "estimate_gcode_cycle_time",
    "scurve_move_time_s",
    "trapezoidal_move_time_s",
]
