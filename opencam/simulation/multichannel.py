"""Time-synchronized Dual-Turret Gantt scheduler and dynamic 3D turret-to-turret interference simulation."""

from __future__ import annotations

import bisect
import math
from typing import Any, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import (
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineProfile
from opencam.models.project import SetupSpec


def _split_setup_by_channel(setup_tp: SetupToolpath) -> dict[int, SetupToolpath]:
    """Partition a multi-channel SetupToolpath by channel (1, 2) without circular cam imports."""
    by_ch: dict[int, list[OperationToolpath]] = {}
    for op in setup_tp.operations:
        ch_blocks: dict[int, list[ToolpathBlock]] = {}
        for b in op.blocks:
            ch_blocks.setdefault(b.channel, []).append(b)
        for ch, blks in ch_blocks.items():
            sub_op = op.model_copy(deep=True)
            sub_op.channel = ch
            sub_op.blocks = blks
            sub_op.recompute_metrics()
            by_ch.setdefault(ch, []).append(sub_op)
    return {
        ch: SetupToolpath(
            setup_id=f"{setup_tp.setup_id}_ch{ch}",
            setup_name=f"{setup_tp.setup_name} [CH{ch}]",
            program_number=setup_tp.program_number + (ch - 1) * 100,
            operations=ops,
        )
        for ch, ops in sorted(by_ch.items())
    }


class GanttSegment(BaseModel):
    """Single timed activity block on one CNC channel (CH1 or CH2) for Gantt timeline visualization."""

    channel: int = Field(ge=1, le=2)
    op_id: str
    op_name: str
    kind: str  # cut | rapid | wait | tool_change | subspindle | sync
    t_start: float
    t_end: float
    duration_sec: float
    sync_code: Optional[int] = None
    label: str = ""
    x_start: float = 0.0
    z_start: float = 0.0
    x_end: float = 0.0
    z_end: float = 0.0
    w_start: Optional[float] = None
    w_end: Optional[float] = None
    is_axial: bool = False
    is_subspindle: bool = False
    block_index: Optional[int] = None


class SyncBarrierEvent(BaseModel):
    """Synchronization barrier (WAITM / M200+N / COUPON) aligning CH1 and CH2."""

    sync_code: int
    t_ch1_arrive: Optional[float] = None
    t_ch2_arrive: Optional[float] = None
    t_release: float
    wait_ch1_sec: float = 0.0
    wait_ch2_sec: float = 0.0
    matched: bool = True


class TurretInterferenceEvent(BaseModel):
    """Detected dynamic 3D interference between CH1 and CH2 turrets/holders/sub-spindle at coinciding time t."""

    severity: str = "error"
    code: str = "TURRET_TO_TURRET_COLLISION"
    operation_id: str
    ch1_op_id: str
    ch2_op_id: str
    t_sec: float
    t_end_sec: float
    clearance_mm: float
    penetration_mm: float
    ch1_pos: tuple[float, float, float]
    ch2_pos: tuple[float, float, float]
    x: float
    y: float
    z: float
    message: str


class MultichannelTimelineFrame(BaseModel):
    """Synchronized dual-turret + sub-spindle 3D animation keyframe at exact cycle time t."""

    t: float
    ch1_x: float
    ch1_z: float
    ch1_op_id: str = ""
    ch1_kind: str = "idle"
    ch1_parked: bool = False
    ch1_is_axial: bool = False
    ch2_x: float
    ch2_z: float
    ch2_op_id: str = ""
    ch2_kind: str = "idle"
    ch2_parked: bool = False
    ch2_is_axial: bool = False
    ch2_is_subspindle: bool = False
    subspindle_w: float = 220.0


class DualTurretGanttResult(BaseModel):
    """Complete synchronized dual-channel Gantt schedule & dynamic 3D turret interference report."""

    setup_id: str
    is_multichannel: bool = False
    channels: list[int] = Field(default_factory=list)
    ch2_azimuth_deg: float = 180.0
    subspindle_home_w: float = 220.0
    parallel_cycle_time_sec: float = 0.0
    serial_cycle_time_sec: float = 0.0
    time_saved_sec: float = 0.0
    speedup_ratio: float = 1.0
    ch1_active_sec: float = 0.0
    ch2_active_sec: float = 0.0
    ch1_wait_sec: float = 0.0
    ch2_wait_sec: float = 0.0
    ch1_utilization_pct: float = 0.0
    ch2_utilization_pct: float = 0.0
    segments: list[GanttSegment] = Field(default_factory=list)
    sync_barriers: list[SyncBarrierEvent] = Field(default_factory=list)
    timeline_frames: list[MultichannelTimelineFrame] = Field(default_factory=list)
    interference_free: bool = True
    interferences: list[TurretInterferenceEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _segment_to_segment_distance_3d(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    q0: tuple[float, float, float],
    q1: tuple[float, float, float],
) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    """Exact minimum Euclidean distance between two 3D line segments [p0, p1] and [q0, q1]."""
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
    wx, wy, wz = p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2]

    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    denom = a * c - b * b

    eps = 1e-9
    if denom < eps:
        s_num = 0.0
        s_den = 1.0
        t_num = e
        t_den = c
    else:
        s_num = b * e - c * d
        t_num = a * e - b * d
        s_den = denom
        t_den = denom
        if s_num < 0.0:
            s_num = 0.0
            t_num = e
            t_den = c
        elif s_num > s_den:
            s_num = s_den
            t_num = e + b
            t_den = c

    if t_num < 0.0:
        t_num = 0.0
        if -d < 0.0:
            s_num = 0.0
        elif -d > a:
            s_num = s_den
        else:
            s_num = -d
            s_den = a
    elif t_num > t_den:
        t_num = t_den
        if (-d + b) < 0.0:
            s_num = 0.0
        elif (-d + b) > a:
            s_num = s_den
        else:
            s_num = -d + b
            s_den = a

    sc = 0.0 if abs(s_num) < eps or abs(s_den) < eps else s_num / s_den
    tc = 0.0 if abs(t_num) < eps or abs(t_den) < eps else t_num / t_den

    cp = (p0[0] + sc * ux, p0[1] + sc * uy, p0[2] + sc * uz)
    cq = (q0[0] + tc * vx, q0[1] + tc * vy, q0[2] + tc * vz)
    dist = math.sqrt((cp[0] - cq[0]) ** 2 + (cp[1] - cq[1]) ** 2 + (cp[2] - cq[2]) ** 2)
    return dist, cp, cq


def _is_axial_op(op_tp: OperationToolpath) -> bool:
    k = op_tp.operation_kind.lower()
    return any(tok in k for tok in ("drill", "tap", "id_bore")) or op_tp.live_tool


def _compile_channel_events(
    ch_setup: SetupToolpath,
    channel: int,
    rapid_mm_min: float = 24000.0,
    home_x: float = 120.0,
    home_z: float = 120.0,
    home_w: float = 220.0,
    orig_block_indices: Optional[dict[str, list[int]]] = None,
) -> list[dict[str, Any]]:
    """Convert one channel's SetupToolpath into an ordered sequence of timed motion & sync events."""
    out_events: list[dict[str, Any]] = []
    cur_x = home_x
    cur_z = home_z
    cur_w = home_w
    cur_rpm = 1200.0
    cur_feed_mm_min = 240.0
    feed_mode = "G99"

    for op_tp in ch_setup.operations:
        is_axial = _is_axial_op(op_tp)
        is_sub = op_tp.operation_kind == "lathe_subspindle_transfer" and channel == 2
        op_orig_indices = orig_block_indices.get(op_tp.operation_id) if orig_block_indices else None
        for local_idx, b in enumerate(op_tp.blocks):
            orig_b_idx = (
                op_orig_indices[local_idx]
                if (op_orig_indices is not None and local_idx < len(op_orig_indices))
                else local_idx
            )

            def _push_ev(ev: dict[str, Any], _idx: int = orig_b_idx) -> None:
                ev["block_index"] = _idx
                out_events.append(ev)
            if b.feed_mode:
                feed_mode = b.feed_mode
            if b.spindle_speed is not None:
                if b.spindle_mode in {SpindleMode.RPM, SpindleMode.LIVE}:
                    cur_rpm = max(float(b.spindle_speed), 100.0)
                elif b.spindle_mode == SpindleMode.CSS:
                    d_ref = max(cur_x * 2.0, 20.0)
                    rpm_est = (1000.0 * float(b.spindle_speed)) / (math.pi * d_ref)
                    if b.max_rpm:
                        rpm_est = min(rpm_est, float(b.max_rpm))
                    cur_rpm = max(rpm_est, 150.0)
            if b.feed is not None:
                if feed_mode == "G98" or b.live_tool or b.is_polar_coords or is_sub:
                    cur_feed_mm_min = max(float(b.feed), 10.0)
                else:
                    cur_feed_mm_min = max(float(b.feed) * cur_rpm, 20.0)

            if b.motion == MotionType.CHANNEL_SYNC and b.sync_code is not None:
                _push_ev(
                    {
                        "type": "sync",
                        "sync_code": int(b.sync_code),
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "x": cur_x,
                        "z": cur_z,
                        "w": cur_w if is_sub else None,
                        "is_axial": is_axial,
                        "is_subspindle": is_sub,
                    }
                )
                continue

            if b.motion == MotionType.TOOL_CHANGE:
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "tool_change",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": f"T{b.tool_number or op_tp.tool_number:02d} Change",
                        "duration": 2.2,
                        "x0": home_x,
                        "z0": home_z,
                        "x1": home_x,
                        "z1": home_z,
                        "w0": cur_w if is_sub else None,
                        "w1": cur_w if is_sub else None,
                        "is_axial": is_axial,
                        "is_subspindle": is_sub,
                    }
                )
                cur_x, cur_z = home_x, home_z
                continue

            if b.motion == MotionType.SUBSPINDLE_SYNC:
                act = b.subspindle_action or "sync"
                dur = 1.2 if act in {"sync_on", "clamp", "unclamp_main"} else 0.8
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "subspindle",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": f"Sub-Spindle {act}",
                        "duration": dur,
                        "x0": cur_x,
                        "z0": cur_z,
                        "x1": cur_x,
                        "z1": cur_z,
                        "w0": cur_w,
                        "w1": cur_w,
                        "is_axial": False,
                        "is_subspindle": True,
                    }
                )
                continue

            if b.motion == MotionType.DWELL:
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "sync",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": "Dwell",
                        "duration": 0.5,
                        "x0": cur_x,
                        "z0": cur_z,
                        "x1": cur_x,
                        "z1": cur_z,
                        "w0": cur_w if is_sub else None,
                        "w1": cur_w if is_sub else None,
                        "is_axial": is_axial,
                        "is_subspindle": is_sub,
                    }
                )
                continue

            if b.motion == MotionType.DRILL_CYCLE and b.drill_cycle is not None:
                dc = b.drill_cycle
                depth = abs(dc.r_plane - dc.z_bottom)
                pecks = max(1, math.ceil(depth / max(dc.peck_q, 1.0)))
                f_mm_min = max(dc.feed * cur_rpm, 30.0)
                dur = max(0.2, (depth / f_mm_min) * 60.0 + pecks * 0.45)
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "cut",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": f"{op_tp.operation_name} (Drill)",
                        "duration": dur,
                        "x0": 0.0,
                        "z0": dc.r_plane,
                        "x1": 0.0,
                        "z1": dc.z_bottom,
                        "w0": None,
                        "w1": None,
                        "is_axial": True,
                        "is_subspindle": False,
                    }
                )
                cur_x, cur_z = 0.0, dc.r_plane
                continue

            if b.motion == MotionType.TAP_CYCLE and b.tap_cycle is not None:
                tc = b.tap_cycle
                depth = abs(tc.r_plane - tc.z_bottom)
                tap_rpm = max(float(tc.rpm), 60.0)
                f_tap = max(tc.pitch * tap_rpm, 20.0)
                dur_in = max(0.1, (depth / f_tap) * 60.0)
                dur_out = max(0.1, (depth / f_tap) * 60.0)
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "cut",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": f"{op_tp.operation_name} (Tap In)",
                        "duration": dur_in,
                        "x0": 0.0,
                        "z0": tc.r_plane,
                        "x1": 0.0,
                        "z1": tc.z_bottom,
                        "w0": None,
                        "w1": None,
                        "is_axial": True,
                        "is_subspindle": False,
                    }
                )
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "cut",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": f"{op_tp.operation_name} (Tap Out)",
                        "duration": dur_out,
                        "x0": 0.0,
                        "z0": tc.z_bottom,
                        "x1": 0.0,
                        "z1": tc.r_plane,
                        "w0": None,
                        "w1": None,
                        "is_axial": True,
                        "is_subspindle": False,
                    }
                )
                cur_x, cur_z = 0.0, tc.r_plane
                continue

            if b.motion == MotionType.ROUGH_CYCLE and b.rough_cycle is not None:
                rc = b.rough_cycle
                pts = rc.profile_points
                if len(pts) >= 2:
                    f_rough = max(rc.feed * cur_rpm, 20.0)
                    r_max = max(p[0] for p in pts)
                    r_min = min(p[0] for p in pts)
                    z_hi = max(p[1] for p in pts)
                    z_lo = min(p[1] for p in pts)
                    ap = max(rc.depth_of_cut, 0.2)
                    r_start = max(r_max, cur_x if cur_x < home_x * 0.9 else r_max + ap)
                    n_passes = max(1, min(40, int(math.ceil(max(r_start - r_min, ap) / ap))))
                    for p_idx in range(n_passes):
                        r_cut = max(r_min + rc.allowance_x, r_start - (p_idx + 1) * ap)
                        dur_cut = max(0.05, (abs(z_hi - z_lo) / f_rough) * 60.0)
                        _push_ev(
                            {
                                "type": "activity",
                                "kind": "cut",
                                "op_id": op_tp.operation_id,
                                "op_name": op_tp.operation_name,
                                "label": f"{op_tp.operation_name} (G71 P{p_idx + 1})",
                                "duration": dur_cut,
                                "x0": r_cut,
                                "z0": z_hi,
                                "x1": r_cut,
                                "z1": z_lo,
                                "w0": None,
                                "w1": None,
                                "is_axial": False,
                                "is_subspindle": False,
                            }
                        )
                        dur_ret = max(0.02, (math.hypot(rc.retract, z_hi - z_lo) / max(rapid_mm_min, 1000.0)) * 60.0)
                        _push_ev(
                            {
                                "type": "activity",
                                "kind": "rapid",
                                "op_id": op_tp.operation_id,
                                "op_name": op_tp.operation_name,
                                "label": f"{op_tp.operation_name} (G71 Retract)",
                                "duration": dur_ret,
                                "x0": r_cut + rc.retract,
                                "z0": z_lo,
                                "x1": r_cut + rc.retract,
                                "z1": z_hi,
                                "w0": None,
                                "w1": None,
                                "is_axial": False,
                                "is_subspindle": False,
                            }
                        )
                    cur_x, cur_z = r_start, z_hi
                continue

            if b.motion == MotionType.THREAD_PASS and b.thread_cycle is not None and (
                b.thread_cycle.use_g76 or (b.x is None and b.z is None)
            ):
                th = b.thread_cycle
                f_th = max(th.pitch * cur_rpm, 30.0)
                depth_total = max(th.depth, 0.5 * (th.major_diameter - th.minor_diameter), 0.1)
                n_rough = max(2, min(20, int(math.ceil((depth_total / max(th.first_cut, 0.05)) ** 1.4))))
                n_total = n_rough + max(0, int(th.spring_passes))
                r_maj = th.major_diameter / 2.0
                r_min = th.minor_diameter / 2.0
                pass_len = abs(th.z_end - th.z_start)
                dur_cut = max(0.05, (pass_len / f_th) * 60.0)
                dur_ret = max(0.02, (pass_len / max(rapid_mm_min, 1000.0)) * 60.0)
                for p_idx in range(n_total):
                    frac = min(1.0, (p_idx + 1) / max(n_rough, 1))
                    r_p = r_maj - frac * (r_maj - r_min)
                    _push_ev(
                        {
                            "type": "activity",
                            "kind": "cut",
                            "op_id": op_tp.operation_id,
                            "op_name": op_tp.operation_name,
                            "label": f"{op_tp.operation_name} (G76 P{p_idx + 1})",
                            "duration": dur_cut,
                            "x0": r_p,
                            "z0": th.z_start,
                            "x1": r_p,
                            "z1": th.z_end,
                            "w0": None,
                            "w1": None,
                            "is_axial": False,
                            "is_subspindle": False,
                        }
                    )
                    _push_ev(
                        {
                            "type": "activity",
                            "kind": "rapid",
                            "op_id": op_tp.operation_id,
                            "op_name": op_tp.operation_name,
                            "label": f"{op_tp.operation_name} (G76 Retract)",
                            "duration": dur_ret,
                            "x0": r_maj + 1.5,
                            "z0": th.z_end,
                            "x1": r_maj + 1.5,
                            "z1": th.z_start,
                            "w0": None,
                            "w1": None,
                            "is_axial": False,
                            "is_subspindle": False,
                        }
                    )
                cur_x, cur_z = r_maj + 1.5, th.z_start
                continue

            if b.motion not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW, MotionType.THREAD_PASS}:
                continue

            nx = cur_x if b.x is None else float(b.x)
            nz = cur_z if b.z is None else float(b.z)
            nw = cur_w if b.w is None else float(b.w)

            if b.w is not None and b.x is None and b.z is None:
                dist = abs(nw - cur_w)
                rate = rapid_mm_min if b.motion == MotionType.RAPID else cur_feed_mm_min
                dur = max(0.05, (dist / max(rate, 10.0)) * 60.0)
                _push_ev(
                    {
                        "type": "activity",
                        "kind": "subspindle" if b.motion != MotionType.RAPID else "rapid",
                        "op_id": op_tp.operation_id,
                        "op_name": op_tp.operation_name,
                        "label": f"W -> {nw:.1f}",
                        "duration": dur,
                        "x0": cur_x,
                        "z0": cur_z,
                        "x1": cur_x,
                        "z1": cur_z,
                        "w0": cur_w,
                        "w1": nw,
                        "is_axial": False,
                        "is_subspindle": True,
                    }
                )
                cur_w = nw
                continue

            dist = math.hypot(nx - cur_x, nz - cur_z)
            if dist < 1e-4:
                cur_x, cur_z = nx, nz
                continue
            is_rapid = b.motion == MotionType.RAPID
            rate = max(rapid_mm_min, 1000.0) if is_rapid else max(cur_feed_mm_min, 10.0)
            dur = max(0.02, (dist / rate) * 60.0)
            _push_ev(
                {
                    "type": "activity",
                    "kind": "rapid" if is_rapid else "cut",
                    "op_id": op_tp.operation_id,
                    "op_name": op_tp.operation_name,
                    "label": op_tp.operation_name,
                    "duration": dur,
                    "x0": cur_x,
                    "z0": cur_z,
                    "x1": nx,
                    "z1": nz,
                    "w0": cur_w if is_sub else None,
                    "w1": cur_w if is_sub else None,
                    "is_axial": is_axial,
                    "is_subspindle": is_sub,
                }
            )
            cur_x, cur_z = nx, nz

    return out_events


def _sample_channel_state(
    segments: list[GanttSegment],
    t: float,
    home_x: float = 120.0,
    home_z: float = 120.0,
    home_w: float = 220.0,
    starts: Optional[list[float]] = None,
) -> Optional[dict[str, Any]]:
    """Interpolate a channel's instantaneous pose (x, z, w, active flag) at time t (O(log N) via bisect)."""
    if segments:
        if starts is not None:
            pos = bisect.bisect_right(starts, t + 1e-9) - 1
            search_indices = [i for i in (pos, pos - 1, pos + 1) if 0 <= i < len(segments)]
        else:
            search_indices = list(range(len(segments)))
        for idx in search_indices:
            seg = segments[idx]
            if seg.t_start - 1e-9 <= t <= seg.t_end + 1e-9:
                span = max(seg.t_end - seg.t_start, 1e-9)
                frac = max(0.0, min(1.0, (t - seg.t_start) / span))
                x = seg.x_start + frac * (seg.x_end - seg.x_start)
                z = seg.z_start + frac * (seg.z_end - seg.z_start)
                w = None
                if seg.w_start is not None and seg.w_end is not None:
                    w = seg.w_start + frac * (seg.w_end - seg.w_start)
                return {
                    "op_id": seg.op_id,
                    "kind": seg.kind,
                    "x": x,
                    "z": z,
                    "w": w if w is not None else home_w,
                    "is_axial": seg.is_axial,
                    "is_subspindle": seg.is_subspindle,
                    "parked": seg.kind == "tool_change",
                }
    return {
        "op_id": "parked",
        "kind": "idle",
        "x": home_x,
        "z": home_z,
        "w": home_w,
        "is_axial": False,
        "is_subspindle": False,
        "parked": True,
    }


def _turret_capsules_3d(
    state: dict[str, Any],
    *,
    azimuth_rad: float,
    tool_radius_mm: float = 5.5,
    holder_length_mm: float = 42.0,
    holder_radius_mm: float = 9.0,
    turret_radius_mm: float = 22.0,
    subspindle_radius_mm: float = 42.0,
    subspindle_grip_radius_mm: float = 18.0,
    subspindle_jaw_protrusion_mm: float = 22.0,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], float]]:
    """Build 3D capsule primitives representing a channel's active tool, holder, turret, or 3-jaw sub-spindle."""
    if state["parked"]:
        return []
    ca, sa = math.cos(azimuth_rad), math.sin(azimuth_rad)
    x_r = float(state["x"])
    z = float(state["z"])

    if state["is_subspindle"]:
        w = float(state["w"])
        # Flat-faced sub-spindle chuck body starting at z=W (shifted by +radius so spherical cap never bulges past W)
        # + flat chuck face rim capsules + swept 3-jaw clamping ring protruding forward (-Z) by jaw_protrusion!
        rim_r = min(5.0, max(3.0, subspindle_radius_mm * 0.12))
        rim_arm = max(2.0, subspindle_radius_mm - rim_r)
        face_z = w + rim_r
        capsules: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] = [
            ((0.0, 0.0, w + subspindle_radius_mm), (0.0, 0.0, w + subspindle_radius_mm + 55.0), subspindle_radius_mm),
            ((-rim_arm, 0.0, face_z), (rim_arm, 0.0, face_z), rim_r),
            ((0.0, -rim_arm, face_z), (0.0, rim_arm, face_z), rim_r),
        ]
        jaw_cap_r = min(5.0, max(3.5, subspindle_radius_mm * 0.12))
        jaw_r_in = max(subspindle_grip_radius_mm + jaw_cap_r * 0.5, 10.0)
        jaw_r_out = max(jaw_r_in + 4.0, subspindle_radius_mm * 0.92 - jaw_cap_r)
        jaw_z_front = w - max(4.0, subspindle_jaw_protrusion_mm) + jaw_cap_r
        jaw_z_back = w
        # Model 3 protruding clamping jaws swept across rotation: 6 axial/radial lobes + closed swept front ring
        r_mid = 0.5 * (jaw_r_in + jaw_r_out)
        for k in range(6):
            ang = 2.0 * math.pi * k / 6.0
            ang_next = 2.0 * math.pi * ((k + 1) % 6) / 6.0
            jc, js = math.cos(ang), math.sin(ang)
            nc, ns = math.cos(ang_next), math.sin(ang_next)
            capsules.append(
                ((r_mid * jc, r_mid * js, jaw_z_front), (r_mid * jc, r_mid * js, jaw_z_back), jaw_cap_r)
            )
            capsules.append(
                ((jaw_r_in * jc, jaw_r_in * js, jaw_z_front), (jaw_r_out * jc, jaw_r_out * js, jaw_z_front), jaw_cap_r)
            )
            capsules.append(
                ((r_mid * jc, r_mid * js, jaw_z_front), (r_mid * nc, r_mid * ns, jaw_z_front), jaw_cap_r)
            )
        return capsules

    tip = (x_r * ca, x_r * sa, z)
    if state["is_axial"]:
        # Axial drill/boring bar extends along +Z from tip into holder/turret
        h_end = (tip[0], tip[1], z + holder_length_mm)
        t_end = (tip[0] + ca * 35.0, tip[1] + sa * 35.0, z + holder_length_mm + 25.0)
        return [
            (tip, h_end, tool_radius_mm),
            (h_end, t_end, holder_radius_mm),
        ]

    # Radial OD turning tool: tip at (x_r * ca, x_r * sa, z), shank extends outward along (ca, sa, 0)
    h0 = (tip[0] + ca * 2.0, tip[1] + sa * 2.0, z)
    h1 = (tip[0] + ca * holder_length_mm, tip[1] + sa * holder_length_mm, z)
    t0 = (tip[0] + ca * (holder_length_mm + 12.0), tip[1] + sa * (holder_length_mm + 12.0), z)
    t1 = (tip[0] + ca * (holder_length_mm + 60.0), tip[1] + sa * (holder_length_mm + 60.0), z)
    return [
        (tip, h0, tool_radius_mm),
        (h0, h1, holder_radius_mm),
        (t0, t1, turret_radius_mm),
    ]


def simulate_dual_turret_gantt(
    setup_tp: SetupToolpath,
    machine: Optional[MachineProfile] = None,
    setup: Optional[SetupSpec] = None,
    *,
    ch2_azimuth_deg: float = 180.0,
    min_clearance_mm: float = 1.5,
    dt_sec: float = 0.05,
    tool_radius_mm: float = 5.5,
    holder_length_mm: float = 42.0,
    holder_radius_mm: float = 9.0,
    turret_radius_mm: float = 22.0,
) -> DualTurretGanttResult:
    """Build a time-synchronized CH1/CH2 Gantt schedule and check dynamic 3D turret-to-turret interference.

    Handles:
      - Exact WAITM / M200+N barrier synchronization (`MotionType.CHANNEL_SYNC`) with explicit wait segments.
      - Sub-spindle W-axis & `COUPON`/`G114.1`/`M199` handoff timing (`MotionType.SUBSPINDLE_SYNC`).
      - Parallel vs serial cycle time, speedup ratio, per-channel utilization, and wait-time accounting.
      - Time-sampled 3D capsule-to-capsule clearance checking between CH1 and CH2 tool/holder/turret/sub-spindle.
      - Deadlock-safe handling of unmatched sync barriers (emits warning instead of hanging).
    """
    by_ch = _split_setup_by_channel(setup_tp)
    channels = sorted(by_ch.keys())
    if not channels:
        return DualTurretGanttResult(setup_id=setup_tp.setup_id)

    rapid_rate = float(machine.rapid_rate_mm_min) if machine is not None else 24000.0
    home_x = float(machine.tool_change_pos[0]) / 2.0 if machine is not None else 120.0
    home_z = float(machine.tool_change_pos[2]) if machine is not None else 120.0
    stock_r = (float(setup.stock.diameter) / 2.0) if setup is not None else 25.0
    subspindle_r = max(32.0, stock_r * 1.35)
    subspindle_jaw_protrusion = (
        min(26.0, max(18.0, float(machine.chuck.jaw_length) * 0.6))
        if (machine is not None and machine.chuck is not None)
        else 22.0
    )

    orig_idx_by_ch: dict[int, dict[str, list[int]]] = {}
    for op in setup_tp.operations:
        for b_idx, b in enumerate(op.blocks):
            orig_idx_by_ch.setdefault(b.channel, {}).setdefault(op.operation_id, []).append(b_idx)

    ev_by_ch: dict[int, list[dict[str, Any]]] = {
        ch: _compile_channel_events(
            by_ch[ch],
            ch,
            rapid_mm_min=rapid_rate,
            home_x=home_x,
            home_z=home_z,
            orig_block_indices=orig_idx_by_ch.get(ch),
        )
        for ch in channels
    }

    # Single-channel fast path (still produces valid Gantt timeline with speedup=1.0)
    if len(channels) < 2:
        ch = channels[0]
        t = 0.0
        segs: list[GanttSegment] = []
        barriers: list[SyncBarrierEvent] = []
        warnings: list[str] = []
        for ev in ev_by_ch[ch]:
            if ev["type"] == "sync":
                barriers.append(
                    SyncBarrierEvent(
                        sync_code=ev["sync_code"],
                        t_ch1_arrive=round(t, 3) if ch == 1 else None,
                        t_ch2_arrive=round(t, 3) if ch == 2 else None,
                        t_release=round(t, 3),
                        matched=False,
                    )
                )
                warnings.append(f"Unmatched sync barrier {ev['sync_code']} on CH{ch} (single-channel setup).")
                continue
            dur = float(ev["duration"])
            segs.append(
                GanttSegment(
                    channel=ch,
                    op_id=ev["op_id"],
                    op_name=ev["op_name"],
                    kind=ev["kind"],
                    t_start=round(t, 3),
                    t_end=round(t + dur, 3),
                    duration_sec=round(dur, 3),
                    label=ev["label"],
                    x_start=round(ev["x0"], 3),
                    z_start=round(ev["z0"], 3),
                    x_end=round(ev["x1"], 3),
                    z_end=round(ev["z1"], 3),
                    w_start=round(ev["w0"], 3) if ev["w0"] is not None else None,
                    w_end=round(ev["w1"], 3) if ev["w1"] is not None else None,
                    is_axial=ev["is_axial"],
                    is_subspindle=ev["is_subspindle"],
                    block_index=ev.get("block_index"),
                )
            )
            t += dur
        tot = round(t, 3)
        return DualTurretGanttResult(
            setup_id=setup_tp.setup_id,
            is_multichannel=False,
            channels=channels,
            parallel_cycle_time_sec=tot,
            serial_cycle_time_sec=tot,
            time_saved_sec=0.0,
            speedup_ratio=1.0,
            ch1_active_sec=tot if ch == 1 else 0.0,
            ch2_active_sec=tot if ch == 2 else 0.0,
            ch1_utilization_pct=100.0 if (ch == 1 and tot > 0) else 0.0,
            ch2_utilization_pct=100.0 if (ch == 2 and tot > 0) else 0.0,
            segments=segs,
            sync_barriers=barriers,
            interference_free=True,
            warnings=warnings,
        )

    # Dual-channel synchronized event scheduler (CH1 & CH2)
    ev1 = ev_by_ch.get(1, [])
    ev2 = ev_by_ch.get(2, [])
    i1 = 0
    i2 = 0
    t1 = 0.0
    t2 = 0.0
    segs1: list[GanttSegment] = []
    segs2: list[GanttSegment] = []
    barriers: list[SyncBarrierEvent] = []
    warnings: list[str] = []

    def _consume_activity(ch: int, ev: dict[str, Any], t_cur: float, out_list: list[GanttSegment]) -> float:
        dur = float(ev["duration"])
        out_list.append(
            GanttSegment(
                channel=ch,
                op_id=ev["op_id"],
                op_name=ev["op_name"],
                kind=ev["kind"],
                t_start=round(t_cur, 3),
                t_end=round(t_cur + dur, 3),
                duration_sec=round(dur, 3),
                label=ev["label"],
                x_start=round(ev["x0"], 3),
                z_start=round(ev["z0"], 3),
                x_end=round(ev["x1"], 3),
                z_end=round(ev["z1"], 3),
                w_start=round(ev["w0"], 3) if ev["w0"] is not None else None,
                w_end=round(ev["w1"], 3) if ev["w1"] is not None else None,
                is_axial=ev["is_axial"],
                is_subspindle=ev["is_subspindle"],
                block_index=ev.get("block_index"),
            )
        )
        return t_cur + dur

    def _has_sync_ahead(events: list[dict[str, Any]], start_idx: int, code: int) -> bool:
        return any(e["type"] == "sync" and e["sync_code"] == code for e in events[start_idx:])

    guard = 0
    max_iters = (len(ev1) + len(ev2) + 10) * 4
    while (i1 < len(ev1) or i2 < len(ev2)) and guard < max_iters:
        guard += 1
        # Advance non-sync activities on both channels up to their next sync barrier (or completion)
        while i1 < len(ev1) and ev1[i1]["type"] != "sync":
            t1 = _consume_activity(1, ev1[i1], t1, segs1)
            i1 += 1
        while i2 < len(ev2) and ev2[i2]["type"] != "sync":
            t2 = _consume_activity(2, ev2[i2], t2, segs2)
            i2 += 1

        # Both channels done?
        if i1 >= len(ev1) and i2 >= len(ev2):
            break

        # Both channels waiting at sync barriers
        if i1 < len(ev1) and i2 < len(ev2):
            c1 = int(ev1[i1]["sync_code"])
            c2 = int(ev2[i2]["sync_code"])
            if c1 == c2:
                t_rel = max(t1, t2)
                w1 = max(0.0, t_rel - t1)
                w2 = max(0.0, t_rel - t2)
                if w1 > 1e-4:
                    segs1.append(
                        GanttSegment(
                            channel=1,
                            op_id=ev1[i1]["op_id"],
                            op_name=ev1[i1]["op_name"],
                            kind="wait",
                            t_start=round(t1, 3),
                            t_end=round(t_rel, 3),
                            duration_sec=round(w1, 3),
                            sync_code=c1,
                            label=f"WAITM({c1})",
                            x_start=round(ev1[i1]["x"], 3),
                            z_start=round(ev1[i1]["z"], 3),
                            x_end=round(ev1[i1]["x"], 3),
                            z_end=round(ev1[i1]["z"], 3),
                            is_axial=ev1[i1]["is_axial"],
                            is_subspindle=ev1[i1]["is_subspindle"],
                            block_index=ev1[i1].get("block_index"),
                        )
                    )
                if w2 > 1e-4:
                    segs2.append(
                        GanttSegment(
                            channel=2,
                            op_id=ev2[i2]["op_id"],
                            op_name=ev2[i2]["op_name"],
                            kind="wait",
                            t_start=round(t2, 3),
                            t_end=round(t_rel, 3),
                            duration_sec=round(w2, 3),
                            sync_code=c2,
                            label=f"WAITM({c2})",
                            x_start=round(ev2[i2]["x"], 3),
                            z_start=round(ev2[i2]["z"], 3),
                            x_end=round(ev2[i2]["x"], 3),
                            z_end=round(ev2[i2]["z"], 3),
                            w_start=ev2[i2]["w"],
                            w_end=ev2[i2]["w"],
                            is_axial=ev2[i2]["is_axial"],
                            is_subspindle=ev2[i2]["is_subspindle"],
                            block_index=ev2[i2].get("block_index"),
                        )
                    )
                barriers.append(
                    SyncBarrierEvent(
                        sync_code=c1,
                        t_ch1_arrive=round(t1, 3),
                        t_ch2_arrive=round(t2, 3),
                        t_release=round(t_rel, 3),
                        wait_ch1_sec=round(w1, 3),
                        wait_ch2_sec=round(w2, 3),
                        matched=True,
                    )
                )
                t1 = t_rel
                t2 = t_rel
                i1 += 1
                i2 += 1
            else:
                # Mismatched barrier codes: release whichever barrier is unmatched in the other channel
                if not _has_sync_ahead(ev2, i2, c1):
                    barriers.append(
                        SyncBarrierEvent(sync_code=c1, t_ch1_arrive=round(t1, 3), t_release=round(t1, 3), matched=False)
                    )
                    warnings.append(f"Unmatched sync barrier {c1} on CH1 (released without partner).")
                    i1 += 1
                elif not _has_sync_ahead(ev1, i1, c2):
                    barriers.append(
                        SyncBarrierEvent(sync_code=c2, t_ch2_arrive=round(t2, 3), t_release=round(t2, 3), matched=False)
                    )
                    warnings.append(f"Unmatched sync barrier {c2} on CH2 (released without partner).")
                    i2 += 1
                else:
                    # Crossed sync order (deadlock in real CNC) -> report warning and advance CH1 to avoid infinite loop
                    warnings.append(f"Crossed sync barrier order detected: CH1 waits on {c1} while CH2 waits on {c2}.")
                    barriers.append(
                        SyncBarrierEvent(sync_code=c1, t_ch1_arrive=round(t1, 3), t_release=round(t1, 3), matched=False)
                    )
                    i1 += 1
        elif i1 < len(ev1):
            c1 = int(ev1[i1]["sync_code"])
            barriers.append(
                SyncBarrierEvent(sync_code=c1, t_ch1_arrive=round(t1, 3), t_release=round(t1, 3), matched=False)
            )
            warnings.append(f"Unmatched sync barrier {c1} on CH1 after CH2 completed.")
            i1 += 1
        elif i2 < len(ev2):
            c2 = int(ev2[i2]["sync_code"])
            barriers.append(
                SyncBarrierEvent(sync_code=c2, t_ch2_arrive=round(t2, 3), t_release=round(t2, 3), matched=False)
            )
            warnings.append(f"Unmatched sync barrier {c2} on CH2 after CH1 completed.")
            i2 += 1

    # Compute cycle-time and utilization metrics
    ch1_active = sum(s.duration_sec for s in segs1 if s.kind != "wait")
    ch2_active = sum(s.duration_sec for s in segs2 if s.kind != "wait")
    ch1_wait = sum(s.duration_sec for s in segs1 if s.kind == "wait")
    ch2_wait = sum(s.duration_sec for s in segs2 if s.kind == "wait")
    parallel_t = max(t1, t2)
    serial_t = ch1_active + ch2_active
    time_saved = max(0.0, serial_t - parallel_t)
    speedup = (serial_t / parallel_t) if parallel_t > 1e-6 else 1.0

    # Dynamic 3D turret-to-turret interference check across synchronized timeline
    sample_times: set[float] = set()
    for seg in segs1 + segs2:
        sample_times.add(seg.t_start)
        sample_times.add(seg.t_end)
        sample_times.add(0.5 * (seg.t_start + seg.t_end))
    step_dt = max(0.02, float(dt_sec))
    if parallel_t > 0.0:
        n_steps = min(4000, max(2, int(math.ceil(parallel_t / step_dt))))
        for k in range(n_steps + 1):
            sample_times.add(round(parallel_t * k / n_steps, 4))

    sorted_times = sorted(sample_times)
    ch2_rad = math.radians(float(ch2_azimuth_deg))
    interferences: list[TurretInterferenceEvent] = []
    active_hit: Optional[dict[str, Any]] = None

    def _flush_hit() -> None:
        nonlocal active_hit
        if active_hit is None:
            return
        interferences.append(
            TurretInterferenceEvent(
                operation_id=active_hit["ch1_op_id"],
                ch1_op_id=active_hit["ch1_op_id"],
                ch2_op_id=active_hit["ch2_op_id"],
                t_sec=round(active_hit["t_start"], 3),
                t_end_sec=round(active_hit["t_end"], 3),
                clearance_mm=round(active_hit["min_clearance"], 3),
                penetration_mm=round(active_hit["max_pen"], 3),
                ch1_pos=tuple(round(v, 2) for v in active_hit["p1"]),  # type: ignore[arg-type]
                ch2_pos=tuple(round(v, 2) for v in active_hit["p2"]),  # type: ignore[arg-type]
                x=round(active_hit["mid"][0], 2),
                y=round(active_hit["mid"][1], 2),
                z=round(active_hit["mid"][2], 2),
                message=(
                    f"Dynamic CH1/CH2 turret interference at t={active_hit['t_start']:.2f}-{active_hit['t_end']:.2f}s "
                    f"(penetration {active_hit['max_pen']:.2f} mm, clearance {active_hit['min_clearance']:.2f} mm) "
                    f"between {active_hit['ch1_op_id']} and {active_hit['ch2_op_id']}"
                ),
            )
        )
        active_hit = None

    starts1 = [s.t_start for s in segs1]
    starts2 = [s.t_start for s in segs2]
    for ts in sorted_times:
        st1 = _sample_channel_state(segs1, ts, home_x=home_x, home_z=home_z, starts=starts1)
        st2 = _sample_channel_state(segs2, ts, home_x=home_x, home_z=home_z, starts=starts2)
        if st1 is None or st2 is None or st1["parked"] or st2["parked"]:
            _flush_hit()
            continue

        caps1 = _turret_capsules_3d(
            st1,
            azimuth_rad=0.0,
            tool_radius_mm=tool_radius_mm,
            holder_length_mm=holder_length_mm,
            holder_radius_mm=holder_radius_mm,
            turret_radius_mm=turret_radius_mm,
            subspindle_radius_mm=subspindle_r,
            subspindle_grip_radius_mm=stock_r,
            subspindle_jaw_protrusion_mm=subspindle_jaw_protrusion,
        )
        caps2 = _turret_capsules_3d(
            st2,
            azimuth_rad=ch2_rad,
            tool_radius_mm=tool_radius_mm,
            holder_length_mm=holder_length_mm,
            holder_radius_mm=holder_radius_mm,
            turret_radius_mm=turret_radius_mm,
            subspindle_radius_mm=subspindle_r,
            subspindle_grip_radius_mm=stock_r,
            subspindle_jaw_protrusion_mm=subspindle_jaw_protrusion,
        )
        if not caps1 or not caps2:
            _flush_hit()
            continue

        min_clear = float("inf")
        worst_p1 = (0.0, 0.0, 0.0)
        worst_p2 = (0.0, 0.0, 0.0)
        for p0, p1, r1 in caps1:
            for q0, q1, r2 in caps2:
                dist, cp, cq = _segment_to_segment_distance_3d(p0, p1, q0, q1)
                clear = dist - (r1 + r2)
                if clear < min_clear:
                    min_clear = clear
                    worst_p1 = cp
                    worst_p2 = cq

        if min_clear < float(min_clearance_mm):
            pen = float(min_clearance_mm) - min_clear
            mid = (
                0.5 * (worst_p1[0] + worst_p2[0]),
                0.5 * (worst_p1[1] + worst_p2[1]),
                0.5 * (worst_p1[2] + worst_p2[2]),
            )
            if (
                active_hit is not None
                and active_hit["ch1_op_id"] == st1["op_id"]
                and active_hit["ch2_op_id"] == st2["op_id"]
                and (ts - active_hit["t_end"]) <= max(step_dt * 3.0, 0.35)
            ):
                active_hit["t_end"] = ts
                if pen > active_hit["max_pen"]:
                    active_hit["max_pen"] = pen
                    active_hit["min_clearance"] = min_clear
                    active_hit["p1"] = worst_p1
                    active_hit["p2"] = worst_p2
                    active_hit["mid"] = mid
            else:
                _flush_hit()
                active_hit = {
                    "ch1_op_id": st1["op_id"],
                    "ch2_op_id": st2["op_id"],
                    "t_start": ts,
                    "t_end": ts,
                    "min_clearance": min_clear,
                    "max_pen": pen,
                    "p1": worst_p1,
                    "p2": worst_p2,
                    "mid": mid,
                }
        else:
            _flush_hit()

    _flush_hit()

    all_segs = sorted(segs1 + segs2, key=lambda s: (s.channel, s.t_start, s.t_end))

    # Build compact synchronized timeline_frames for live 3D dual-turret + sub-spindle animation
    home_w = 220.0
    must_keep: set[float] = {0.0, round(parallel_t, 4)}
    key_times: set[float] = set(must_keep)
    for seg in all_segs:
        ts_r, te_r = round(seg.t_start, 4), round(seg.t_end, 4)
        key_times.add(ts_r)
        key_times.add(te_r)
        if seg.is_subspindle or seg.kind == "wait":
            must_keep.add(ts_r)
            must_keep.add(te_r)
    for hit in interferences:
        must_keep.add(round(hit.t_sec, 4))
        must_keep.add(round(hit.t_end_sec, 4))
        key_times.add(round(hit.t_sec, 4))
        key_times.add(round(hit.t_end_sec, 4))
    if parallel_t > 0.0:
        n_uniform = 120
        for k in range(n_uniform + 1):
            key_times.add(round(parallel_t * k / n_uniform, 4))

    sorted_key_t = sorted(key_times)
    # Keep payload compact (<= 240 keyframes) while always preserving must_keep boundaries
    if len(sorted_key_t) > 240:
        optional = [t for t in sorted_key_t if t not in must_keep]
        budget = max(20, 240 - len(must_keep))
        stride = max(1, int(math.ceil(len(optional) / budget)))
        sorted_key_t = sorted(must_keep.union(optional[::stride]))

    timeline_frames: list[MultichannelTimelineFrame] = []
    last_w = home_w
    for kt in sorted_key_t:
        s1 = _sample_channel_state(segs1, kt, home_x=home_x, home_z=home_z, home_w=home_w, starts=starts1)
        s2 = _sample_channel_state(segs2, kt, home_x=home_x, home_z=home_z, home_w=last_w, starts=starts2)
        if s1 is None or s2 is None:
            continue
        cur_w = float(s2["w"]) if s2["is_subspindle"] else last_w
        last_w = cur_w
        timeline_frames.append(
            MultichannelTimelineFrame(
                t=round(kt, 3),
                ch1_x=round(float(s1["x"]), 3),
                ch1_z=round(float(s1["z"]), 3),
                ch1_op_id=str(s1["op_id"]),
                ch1_kind=str(s1["kind"]),
                ch1_parked=bool(s1["parked"]),
                ch1_is_axial=bool(s1["is_axial"]),
                ch2_x=round(float(s2["x"]), 3),
                ch2_z=round(float(s2["z"]), 3),
                ch2_op_id=str(s2["op_id"]),
                ch2_kind=str(s2["kind"]),
                ch2_parked=bool(s2["parked"]),
                ch2_is_axial=bool(s2["is_axial"]),
                ch2_is_subspindle=bool(s2["is_subspindle"]),
                subspindle_w=round(cur_w, 3),
            )
        )

    return DualTurretGanttResult(
        setup_id=setup_tp.setup_id,
        is_multichannel=True,
        channels=channels,
        ch2_azimuth_deg=round(float(ch2_azimuth_deg), 2),
        subspindle_home_w=home_w,
        parallel_cycle_time_sec=round(parallel_t, 3),
        serial_cycle_time_sec=round(serial_t, 3),
        time_saved_sec=round(time_saved, 3),
        speedup_ratio=round(speedup, 3),
        ch1_active_sec=round(ch1_active, 3),
        ch2_active_sec=round(ch2_active, 3),
        ch1_wait_sec=round(ch1_wait, 3),
        ch2_wait_sec=round(ch2_wait, 3),
        ch1_utilization_pct=round(100.0 * ch1_active / max(parallel_t, 1e-6), 1),
        ch2_utilization_pct=round(100.0 * ch2_active / max(parallel_t, 1e-6), 1),
        segments=all_segs,
        sync_barriers=barriers,
        timeline_frames=timeline_frames,
        interference_free=len(interferences) == 0,
        interferences=interferences,
        warnings=warnings,
    )


class DualTurretBalanceResult(BaseModel):
    """Output of automatic CH1/CH2 dual-turret operation load balancing with WAITM safety barriers."""

    setup_id: str
    balanced_setup_tp: SetupToolpath
    before_gantt: DualTurretGanttResult
    after_gantt: DualTurretGanttResult
    cycle_time_before_sec: float
    cycle_time_after_sec: float
    cycle_reduction_pct: float
    speedup_ratio: float
    assignments: dict[str, int] = Field(default_factory=dict)
    barriers_inserted: int = 0
    interference_free: bool = True
    warnings: list[str] = Field(default_factory=list)


def _balance_stage_rank(op_tp: OperationToolpath) -> int:
    """Assign precedence stage so roughing/drilling always complete before finishing/threading/handoff."""
    k = (op_tp.operation_kind or "").lower()
    if k == "lathe_subspindle_transfer":
        return 4
    if any(tok in k for tok in ("face", "rough", "drill")):
        return 1
    if any(tok in k for tok in ("finish", "id_bore")):
        return 2
    return 3


def _clone_op_on_channel(op_tp: OperationToolpath, target_ch: int) -> OperationToolpath:
    cp = op_tp.model_copy(deep=True)
    cp.channel = target_ch
    for b in cp.blocks:
        if b.motion not in {MotionType.CHANNEL_SYNC, MotionType.SUBSPINDLE_SYNC}:
            b.channel = target_ch
    return cp


def _strip_leading_trailing_syncs(op_tp: OperationToolpath) -> OperationToolpath:
    cp = op_tp.model_copy(deep=True)
    cp.blocks = [b for b in cp.blocks if b.motion != MotionType.CHANNEL_SYNC]
    return cp


def _assemble_balanced_toolpath(
    setup_tp: SetupToolpath,
    stage_groups: dict[int, list[tuple[OperationToolpath, int]]],
    fixed_tail: list[OperationToolpath],
    sync_base: int,
) -> tuple[SetupToolpath, int, dict[str, int]]:
    out_ops: list[OperationToolpath] = []
    assignments: dict[str, int] = {}
    sync_cursor = int(sync_base)
    barriers_inserted = 0

    for stage in sorted(stage_groups.keys()):
        group = stage_groups[stage]
        if not group:
            continue
        has_ch1 = any(ch == 1 for _, ch in group)
        has_ch2 = any(ch == 2 for _, ch in group)
        if has_ch1 and has_ch2 and out_ops:
            sync_op = OperationToolpath(
                operation_id=f"balance_sync_{sync_cursor}",
                operation_name=f"Auto-Balance WAITM({sync_cursor})",
                operation_kind="channel_sync",
                tool_id=group[0][0].tool_id,
                tool_number=group[0][0].tool_number,
                tool_offset=group[0][0].tool_offset,
                channel=1,
                blocks=[
                    ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_cursor, channel=1),
                    ToolpathBlock(motion=MotionType.CHANNEL_SYNC, sync_code=sync_cursor, channel=2),
                ],
            )
            out_ops.append(sync_op)
            sync_cursor += 1
            barriers_inserted += 1

        for op_tp, ch in group:
            assigned_op = _clone_op_on_channel(_strip_leading_trailing_syncs(op_tp), ch)
            out_ops.append(assigned_op)
            assignments[op_tp.operation_id] = ch

    if fixed_tail:
        for tail_op in fixed_tail:
            out_ops.append(tail_op.model_copy(deep=True))
            assignments[tail_op.operation_id] = tail_op.channel

    balanced = SetupToolpath(
        setup_id=setup_tp.setup_id,
        setup_name=setup_tp.setup_name,
        program_number=setup_tp.program_number,
        operations=out_ops,
    )
    return balanced, barriers_inserted, assignments


def auto_balance_dual_turret_setup(
    setup_tp: SetupToolpath,
    machine: Optional[MachineProfile] = None,
    setup: Optional[SetupSpec] = None,
    *,
    ch2_azimuth_deg: float = 180.0,
    min_clearance_mm: float = 1.5,
    sync_base: int = 100,
) -> DualTurretBalanceResult:
    """Automatically distribute compatible operations between CH1 and CH2 to minimize cycle time.

    Uses stage-ordered Longest Processing Time (LPT) scheduling with paired WAITM barriers and
    verifies every candidate schedule against `simulate_dual_turret_gantt`. If two concurrently
    scheduled operations collide dynamically, the conflicting CH2 operation is serialized onto CH1
    until the schedule is verified 100% interference-free.
    """
    before_gantt = simulate_dual_turret_gantt(
        setup_tp,
        machine=machine,
        setup=setup,
        ch2_azimuth_deg=ch2_azimuth_deg,
        min_clearance_mm=min_clearance_mm,
    )
    if not setup_tp.operations:
        return DualTurretBalanceResult(
            setup_id=setup_tp.setup_id,
            balanced_setup_tp=setup_tp.model_copy(deep=True),
            before_gantt=before_gantt,
            after_gantt=before_gantt,
            cycle_time_before_sec=before_gantt.parallel_cycle_time_sec,
            cycle_time_after_sec=before_gantt.parallel_cycle_time_sec,
            cycle_reduction_pct=0.0,
            speedup_ratio=1.0,
            interference_free=before_gantt.interference_free,
        )

    # Separate fixed synchronized operations (e.g. sub-spindle transfer or already paired sync ops)
    fixed_tail: list[OperationToolpath] = []
    movable: list[OperationToolpath] = []
    for op in setup_tp.operations:
        has_sync = any(b.motion in {MotionType.CHANNEL_SYNC, MotionType.SUBSPINDLE_SYNC} for b in op.blocks)
        if op.operation_kind == "lathe_subspindle_transfer" or has_sync:
            fixed_tail.append(op)
        else:
            movable.append(op)

    # Measure individual duration of each movable operation using the Gantt timing engine
    op_durations: dict[str, float] = {}
    for op in movable:
        solo = SetupToolpath(
            setup_id=setup_tp.setup_id,
            setup_name=setup_tp.setup_name,
            program_number=setup_tp.program_number,
            operations=[_clone_op_on_channel(op, 1)],
        )
        g_solo = simulate_dual_turret_gantt(solo, machine=machine, setup=setup, ch2_azimuth_deg=ch2_azimuth_deg)
        op_durations[op.operation_id] = max(0.01, float(g_solo.parallel_cycle_time_sec))

    # Stage-ordered LPT assignment across CH1 and CH2
    stage_groups: dict[int, list[tuple[OperationToolpath, int]]] = {}
    by_stage: dict[int, list[OperationToolpath]] = {}
    for op in movable:
        by_stage.setdefault(_balance_stage_rank(op), []).append(op)

    for st in sorted(by_stage.keys()):
        items = sorted(by_stage[st], key=lambda o: op_durations.get(o.operation_id, 0.0), reverse=True)
        load_ch1 = 0.0
        load_ch2 = 0.0
        assigned: list[tuple[OperationToolpath, int]] = []
        for op in items:
            dur = op_durations.get(op.operation_id, 0.0)
            if load_ch1 <= load_ch2:
                assigned.append((op, 1))
                load_ch1 += dur
            else:
                assigned.append((op, 2))
                load_ch2 += dur
        stage_groups[st] = assigned

    warnings: list[str] = []
    max_repair_iters = max(4, len(movable) + 2)
    balanced_tp, barriers_cnt, assignments = _assemble_balanced_toolpath(
        setup_tp, stage_groups, fixed_tail, sync_base
    )
    after_gantt = simulate_dual_turret_gantt(
        balanced_tp,
        machine=machine,
        setup=setup,
        ch2_azimuth_deg=ch2_azimuth_deg,
        min_clearance_mm=min_clearance_mm,
    )

    for _ in range(max_repair_iters):
        if after_gantt.interference_free:
            break
        hit = after_gantt.interferences[0]
        moved = False
        for st, group in stage_groups.items():
            for idx, (op_tp, ch) in enumerate(group):
                if op_tp.operation_id == hit.ch2_op_id and ch == 2:
                    group[idx] = (op_tp, 1)
                    warnings.append(
                        f"Serialized '{op_tp.operation_id}' onto CH1 to prevent turret interference with '{hit.ch1_op_id}'."
                    )
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
        balanced_tp, barriers_cnt, assignments = _assemble_balanced_toolpath(
            setup_tp, stage_groups, fixed_tail, sync_base
        )
        after_gantt = simulate_dual_turret_gantt(
            balanced_tp,
            machine=machine,
            setup=setup,
            ch2_azimuth_deg=ch2_azimuth_deg,
            min_clearance_mm=min_clearance_mm,
        )

    t_before = float(before_gantt.parallel_cycle_time_sec)
    t_after = float(after_gantt.parallel_cycle_time_sec)
    # Keep original if original was already interference-free and faster
    if before_gantt.interference_free and t_before + 1e-4 < t_after:
        balanced_tp = setup_tp.model_copy(deep=True)
        after_gantt = before_gantt
        t_after = t_before
        barriers_cnt = 0
        assignments = {op.operation_id: op.channel for op in setup_tp.operations}
        warnings.append("Kept original schedule because it was already faster and interference-free.")

    red_pct = round(100.0 * max(0.0, t_before - t_after) / max(t_before, 1e-6), 2) if t_before > 1e-6 else 0.0
    speedup = round(t_before / max(t_after, 1e-6), 3) if t_after > 1e-6 else 1.0
    return DualTurretBalanceResult(
        setup_id=setup_tp.setup_id,
        balanced_setup_tp=balanced_tp,
        before_gantt=before_gantt,
        after_gantt=after_gantt,
        cycle_time_before_sec=round(t_before, 3),
        cycle_time_after_sec=round(t_after, 3),
        cycle_reduction_pct=red_pct,
        speedup_ratio=speedup,
        assignments=assignments,
        barriers_inserted=barriers_cnt,
        interference_free=after_gantt.interference_free,
        warnings=warnings,
    )
