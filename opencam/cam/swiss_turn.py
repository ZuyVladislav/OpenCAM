"""Swiss-Type Sliding-Headstock Multi-Channel Turning & Mill-Turn CAM Engine.

Supports 2-channel and 3-channel Swiss-type CNC automatics (Citizen Cincom, Star Micronics,
Tsugami, Sinumerik 840D sl):
- Guide bushing kinematics with automatic long-shaft rechuck / bar-pull zone splitting
- Linear gang tool post (OD turning, grooving, threading, parting) + live cross-milling/drilling
- Main spindle + sub-spindle synchronized pickoff & parting (phase/RPM lock)
- Parallel back-working on channel 2 / channel 3 overlapped with main-spindle machining
- Multi-channel synchronization codes (`!L10`/`$1/$2/$3` Citizen, `M200`/`$1/$2` Star,
  `M500`/`$1/$2` Tsugami, `WAITM(n,1,2,3)` Sinumerik)
- Exact multi-channel Gantt timeline scheduler with barrier wait analysis & deadlock verification
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from opencam.postprocessors.base import sanitize_comment

try:
    import opencam_sim as _rust_sim

    HAS_RUST_LATHE_IPW = hasattr(_rust_sim, "LatheDexelStock")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_LATHE_IPW = False

SwissDialect = Literal["citizen", "star", "tsugami", "sinumerik"]

_RU_ASCII_MAP: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def _ascii_gcode_comment(text: str) -> str:
    """Convert any Russian/Unicode label to strict ISO-6983 ASCII G-code comment."""
    out: list[str] = []
    for ch in text:
        low = ch.lower()
        if low in _RU_ASCII_MAP:
            rep = _RU_ASCII_MAP[low]
            out.append(rep.upper() if ch.isupper() else rep)
        elif 32 <= ord(ch) < 127:
            out.append(ch)
        elif ch in {"×", "·"}:
            out.append("x")
        elif ch == "Ø":
            out.append("D")
        elif ch == "°":
            out.append("deg")
        else:
            out.append(" ")
    cleaned = sanitize_comment("".join(out)).upper()
    return " ".join(cleaned.split()) or "SYNC"


class SwissMachinePreset(BaseModel):
    """Configuration of a Swiss-type sliding-headstock automatic lathe."""

    key: str
    name: str
    brand: str
    dialect: SwissDialect
    channels: int = Field(default=2, ge=2, le=3)
    max_bar_diameter_mm: float = 20.0
    guide_bushing_z_mm: float = 2.0
    guide_bushing_max_stroke_mm: float = 210.0
    max_unsupported_stickout_factor: float = 2.5
    main_spindle_max_rpm: int = 10000
    sub_spindle_max_rpm: int = 8000
    live_tool_max_rpm: int = 8000
    gang_stations: int = 6
    live_stations: int = 5
    back_stations: int = 4
    sync_prefix: str = "!L"


class SwissPartSpec(BaseModel):
    """Parametric Swiss-type workpiece specification."""

    model_config = ConfigDict(allow_inf_nan=False)

    name: str = "Прецизионный вал-штуцер Ø16×58"
    bar_diameter_mm: float = Field(default=16.0, gt=2.0, le=65.0)
    part_length_mm: float = Field(default=58.0, gt=5.0, le=450.0)
    guide_bushing_enabled: bool = True
    guide_bushing_max_stickout_mm: Optional[float] = Field(
        default=None,
        gt=5.0,
        description="Max unsupported Z cut per guide-bushing zone before bar rechuck; defaults to 2.5 * bar_diameter",
    )
    turned_steps: list[tuple[float, float]] = Field(
        default_factory=lambda: [(12.0, 18.0), (14.0, 22.0)],
        description="List of (target_diameter_mm, axial_length_mm) steps from front face",
    )
    thread_pitch_mm: Optional[float] = Field(default=1.0, gt=0.0)
    thread_length_mm: float = Field(default=12.0, ge=0.0)
    cross_flats_across_mm: Optional[float] = Field(default=12.0, gt=0.0)
    cross_flats_length_mm: float = Field(default=10.0, ge=0.0)
    cross_hole_diameter_mm: Optional[float] = Field(default=3.5, gt=0.0)
    front_drill_diameter_mm: Optional[float] = Field(default=5.0, gt=0.0)
    front_drill_depth_mm: float = Field(default=16.0, ge=0.0)
    back_bore_diameter_mm: Optional[float] = Field(default=6.0, gt=0.0)
    back_bore_depth_mm: float = Field(default=14.0, ge=0.0)
    back_chamfer_mm: float = Field(default=0.8, ge=0.0)
    parting_width_mm: float = Field(default=2.0, gt=0.5, le=6.0)
    material: str = "steel_45"


class SwissGanttSegment(BaseModel):
    """Single timed activity segment on channel 1, 2, or 3 of a Swiss-type automatic."""

    channel: int = Field(ge=1, le=3)
    op_id: str
    op_name: str
    kind: str  # cut | live_mill | wait | sync | pickoff | parting | back_work | bar_feed
    t_start: float
    t_end: float
    duration_sec: float
    tool_station: str = ""
    sync_code: Optional[str] = None
    rechuck_zone: int = 0
    label: str = ""


class SwissSyncBarrier(BaseModel):
    """Synchronization barrier aligning 2 or 3 CNC channels."""

    sync_id: int
    code: str
    label: str
    channels: list[int]
    t_arrive: dict[int, float]
    t_release: float
    wait_by_channel: dict[int, float]
    matched: bool = True


class SwissIpwProfileSample(BaseModel):
    """Axial 1D cross-section sample of the 3D turned IPW (positive Z from active spindle face)."""

    z_mm: float
    outer_radius_mm: float
    inner_radius_mm: float = 0.0


class SwissSubSpindlePickoffState(BaseModel):
    """Physical state of synchronized main->sub-spindle pickoff & 3D IPW coordinate handoff."""

    sync_rpm: int
    sync_on_code: str
    approach_axis: str = "W"
    approach_pos_mm: float
    grip_z_mm: float
    grip_length_mm: float
    collet_clamp_code: str
    part_off_z_mm: float
    part_off_width_mm: float
    ipw_engine: str = "rust_lathe_dexel"
    ch1_ipw_volume_mm3: float = 0.0
    ch2_ipw_volume_mm3: float = 0.0
    ch2_final_volume_mm3: float = 0.0
    ipw_volume_conservation_pct: float = 100.0
    ipw_transferred: bool = True
    coordinate_transform: str = "z_ch2 = part_length_mm - z_ch1"
    ch1_profile: list[SwissIpwProfileSample] = Field(default_factory=list)
    ch2_profile: list[SwissIpwProfileSample] = Field(default_factory=list)


class GuideBushingZoneTelemetry(BaseModel):
    """Single guide-bushing rechuck zone stickout & cantilever bending deflection audit."""

    zone_index: int
    z_start_mm: float
    z_end_mm: float
    stickout_mm: float
    estimated_deflection_um: float
    safe: bool = True


class GuideBushingAudit(BaseModel):
    """Physical guide-bushing stickout, deflection & bushing-face collision check."""

    enabled: bool
    bushing_z_face_mm: float
    max_stickout_mm: float
    max_observed_stickout_mm: float
    min_bushing_clearance_mm: float
    max_estimated_deflection_um: float
    deflection_limit_um: float = 25.0
    bushing_collision_risk: bool = False
    deflection_warning: bool = False
    auto_rechuck_split_applied: bool = False
    zones: list[GuideBushingZoneTelemetry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SwissDeadlockEvent(BaseModel):
    """Detected multi-channel synchronization deadlock (WAITM / !L / M210)."""

    kind: Literal["CYCLIC_DEADLOCK", "UNMATCHED_SYNC_MARK", "PARTNER_SET_MISMATCH"]
    blocked_channels: dict[int, int]
    message: str


class SwissChannelCollisionEvent(BaseModel):
    """Detected dynamic 3D interference between CH1/CH2/CH3 tools or sub-spindle on timeline."""

    t_sec: float
    t_end_sec: float
    ch_a: int
    ch_b: int
    z_mm: float
    clearance_mm: float
    penetration_mm: float
    op_a: str
    op_b: str
    message: str


class SwissMultichannelSimReport(BaseModel):
    """Independent 2-3CH timeline simulation, deadlock detection & channel-collision audit."""

    channels: list[int]
    dialect: SwissDialect
    sync_marks_resolved: list[int] = Field(default_factory=list)
    deadlock_free: bool = True
    deadlocks: list[SwissDeadlockEvent] = Field(default_factory=list)
    collision_free: bool = True
    channel_collisions: list[SwissChannelCollisionEvent] = Field(default_factory=list)
    timeline_duration_sec: float = 0.0
    spindle_sync_verified: bool = False
    sub_spindle_pickoff_verified: bool = False
    guide_bushing_audit: GuideBushingAudit
    warnings: list[str] = Field(default_factory=list)


class SwissVerificationReport(BaseModel):
    """Independent safety & synchronization audit for multi-channel Swiss-type NC programs."""

    valid: bool
    sync_balanced: bool
    spindle_sync_ok: bool
    guide_bushing_ok: bool
    deadlock_free: bool = True
    channel_collision_free: bool = True
    rechuck_zones: int
    channels_verified: list[int]
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SwissProgramResult(BaseModel):
    """Complete multi-channel Swiss-type machining plan, Gantt schedule & verified NC code."""

    machine_key: str
    machine_name: str
    dialect: SwissDialect
    channels: list[int]
    guide_bushing_enabled: bool
    guide_bushing_max_stickout_mm: float
    rechuck_count: int
    bar_diameter_mm: float
    part_length_mm: float
    parallel_cycle_time_sec: float
    serial_cycle_time_sec: float
    time_saved_sec: float
    speedup_ratio: float
    active_sec_by_channel: dict[int, float]
    wait_sec_by_channel: dict[int, float]
    utilization_by_channel: dict[int, float]
    segments: list[SwissGanttSegment]
    sync_barriers: list[SwissSyncBarrier]
    channel_programs: dict[str, str]
    combined_gcode: str
    single_channel_iso_gcode: str = ""
    verification: SwissVerificationReport
    pickoff_state: Optional[SwissSubSpindlePickoffState] = None
    guide_bushing_audit: Optional[GuideBushingAudit] = None
    multichannel_sim: Optional[SwissMultichannelSimReport] = None


_SWISS_PRESETS: dict[str, SwissMachinePreset] = {
    "citizen_l20_xii": SwissMachinePreset(
        key="citizen_l20_xii",
        name="Citizen Cincom L20-XII (3-Channel B-Axis Swiss)",
        brand="Citizen",
        dialect="citizen",
        channels=3,
        max_bar_diameter_mm=20.0,
        guide_bushing_z_mm=2.0,
        guide_bushing_max_stroke_mm=200.0,
        main_spindle_max_rpm=10000,
        sub_spindle_max_rpm=10000,
        live_tool_max_rpm=9000,
        gang_stations=6,
        live_stations=5,
        back_stations=8,
        sync_prefix="!L",
    ),
    "citizen_l32_xii": SwissMachinePreset(
        key="citizen_l32_xii",
        name="Citizen Cincom L32-XII (3-Channel Heavy Swiss)",
        brand="Citizen",
        dialect="citizen",
        channels=3,
        max_bar_diameter_mm=32.0,
        guide_bushing_z_mm=2.5,
        guide_bushing_max_stroke_mm=320.0,
        main_spindle_max_rpm=8000,
        sub_spindle_max_rpm=8000,
        live_tool_max_rpm=6000,
        gang_stations=6,
        live_stations=5,
        back_stations=8,
        sync_prefix="!L",
    ),
    "star_sr20r_iv": SwissMachinePreset(
        key="star_sr20r_iv",
        name="Star SR-20R IV (2-Channel Sliding Headstock)",
        brand="Star",
        dialect="star",
        channels=2,
        max_bar_diameter_mm=20.0,
        guide_bushing_z_mm=2.0,
        guide_bushing_max_stroke_mm=205.0,
        main_spindle_max_rpm=10000,
        sub_spindle_max_rpm=9000,
        live_tool_max_rpm=8000,
        gang_stations=6,
        live_stations=5,
        back_stations=8,
        sync_prefix="M2",
    ),
    "star_sr32j_iii": SwissMachinePreset(
        key="star_sr32j_iii",
        name="Star SR-32J III (2-Channel Swiss Ø32)",
        brand="Star",
        dialect="star",
        channels=2,
        max_bar_diameter_mm=32.0,
        guide_bushing_z_mm=2.5,
        guide_bushing_max_stroke_mm=310.0,
        main_spindle_max_rpm=8000,
        sub_spindle_max_rpm=7000,
        live_tool_max_rpm=6000,
        gang_stations=6,
        live_stations=5,
        back_stations=8,
        sync_prefix="M2",
    ),
    "tsugami_b0205": SwissMachinePreset(
        key="tsugami_b0205",
        name="Tsugami B0205-III (2-Channel Swiss)",
        brand="Tsugami",
        dialect="tsugami",
        channels=2,
        max_bar_diameter_mm=20.0,
        guide_bushing_z_mm=2.0,
        guide_bushing_max_stroke_mm=210.0,
        main_spindle_max_rpm=10000,
        sub_spindle_max_rpm=10000,
        live_tool_max_rpm=8000,
        gang_stations=6,
        live_stations=4,
        back_stations=4,
        sync_prefix="M5",
    ),
    "tsugami_ss327": SwissMachinePreset(
        key="tsugami_ss327",
        name="Tsugami SS327-5AX (3-Channel B-Axis Swiss)",
        brand="Tsugami",
        dialect="tsugami",
        channels=3,
        max_bar_diameter_mm=32.0,
        guide_bushing_z_mm=2.5,
        guide_bushing_max_stroke_mm=320.0,
        main_spindle_max_rpm=8000,
        sub_spindle_max_rpm=8000,
        live_tool_max_rpm=6000,
        gang_stations=6,
        live_stations=5,
        back_stations=8,
        sync_prefix="M5",
    ),
    "sinumerik_swiss_3ch": SwissMachinePreset(
        key="sinumerik_swiss_3ch",
        name="Sinumerik 840D sl Swiss-Type (3-Channel WAITM)",
        brand="Siemens / Swiss",
        dialect="sinumerik",
        channels=3,
        max_bar_diameter_mm=32.0,
        guide_bushing_z_mm=2.0,
        guide_bushing_max_stroke_mm=320.0,
        main_spindle_max_rpm=10000,
        sub_spindle_max_rpm=8000,
        live_tool_max_rpm=8000,
        gang_stations=6,
        live_stations=5,
        back_stations=8,
        sync_prefix="WAITM",
    ),
}


def list_swiss_presets() -> list[dict[str, Any]]:
    return [p.model_dump() for p in _SWISS_PRESETS.values()]


def get_swiss_preset(machine_key: str) -> SwissMachinePreset:
    k = machine_key.strip().lower()
    if k in _SWISS_PRESETS:
        return _SWISS_PRESETS[k].model_copy(deep=True)
    # Infer dialect from catalog machine keys (citizen_*, star_*, tsugami_*, traub_*, tornos_*)
    if k.startswith("citizen"):
        return _SWISS_PRESETS["citizen_l20_xii"].model_copy(update={"key": k})
    if k.startswith("star"):
        return _SWISS_PRESETS["star_sr20r_iv"].model_copy(update={"key": k})
    if k.startswith("tsugami"):
        return _SWISS_PRESETS["tsugami_b0205"].model_copy(update={"key": k})
    return _SWISS_PRESETS["sinumerik_swiss_3ch"].model_copy(update={"key": k})


def _format_sync_code(dialect: SwissDialect, sync_id: int, channels: list[int], current_ch: int) -> str:
    """Format controller-authentic multi-channel synchronization command."""
    others = "".join(str(c) for c in channels if c != current_ch)
    if dialect == "citizen":
        # Citizen Cincom: !2L10 (ch1 waits for ch2 at label L10), !13L20 (ch2 waits for ch1 & ch3)
        return f"!{others}L{sync_id}" if others else f"!L{sync_id}"
    if dialect == "star":
        # Star Micronics (Fanuc 31i/32i): M200 + sync_id paired with !L label
        lbl = f"!{others}L{sync_id}" if (others and len(channels) < 3) else f"!L{sync_id}"
        return f"M{200 + sync_id} ({lbl})"
    if dialect == "tsugami":
        # Tsugami Fanuc: M500 + sync_id paired with channel-scoped !L label
        lbl = f"!{others}L{sync_id}" if others else f"!L{sync_id}"
        return f"M{500 + sync_id} ({lbl})"
    # Sinumerik 840D sl: WAITM(mark, ch1, ch2[, ch3])
    ch_csv = ",".join(str(c) for c in channels)
    return f"WAITM({sync_id},{ch_csv})"


def _format_sync_label_short(dialect: SwissDialect, sync_id: int, channels: list[int]) -> str:
    if dialect == "citizen":
        return f"!L{sync_id}"
    if dialect == "star":
        return f"M{200 + sync_id}/!L{sync_id}"
    if dialect == "tsugami":
        return f"M{500 + sync_id}/!L{sync_id}"
    ch_csv = ",".join(str(c) for c in channels)
    return f"WAITM({sync_id},{ch_csv})"


def _channel_header(dialect: SwissDialect, ch: int, part: SwissPartSpec, preset: SwissMachinePreset) -> list[str]:
    if dialect == "sinumerik":
        return [
            f"; --- CHANNEL {ch} ({_ascii_gcode_comment(preset.name)}) ---",
            f"N10 ; SWISS-TYPE PART: {_ascii_gcode_comment(part.name)} (BAR D{part.bar_diameter_mm:.1f} L{part.part_length_mm:.1f})",
            "N20 G71 G18 G40 G90 G95",
        ]
    return [
        f"${ch}",
        f"O{1000 + ch * 100} ({_ascii_gcode_comment(preset.brand)} SWISS CH{ch} - D{part.bar_diameter_mm:.1f} L{part.part_length_mm:.1f})",
        "G21 G18 G40 G90 G99 G97",
    ]


def _channel_footer(dialect: SwissDialect, ch: int) -> list[str]:
    if dialect == "sinumerik":
        return ["M05", "M09", "M30"]
    return ["M05", "M09", "M30", "%"]


def _spindle_rpm(vc_m_min: float, diam_mm: float, max_rpm: int) -> int:
    raw = (1000.0 * vc_m_min) / max(math.pi * max(diam_mm, 1.0), 1.0)
    return int(max(400, min(max_rpm, round(raw, -1))))


def plan_and_post_swiss(
    part: SwissPartSpec,
    *,
    machine_key: str = "citizen_l20_xii",
    dialect_override: Optional[SwissDialect] = None,
    channels_override: Optional[int] = None,
) -> SwissProgramResult:
    """Plan guide-bushing zones, multi-channel operations, Gantt barriers, and controller NC code."""
    preset = get_swiss_preset(machine_key)
    dialect: SwissDialect = dialect_override or preset.dialect
    num_ch = int(channels_override) if channels_override in (2, 3) else preset.channels
    channels = list(range(1, num_ch + 1))

    bar_d = float(part.bar_diameter_mm)
    part_l = float(part.part_length_mm)
    max_stickout = (
        float(part.guide_bushing_max_stickout_mm)
        if part.guide_bushing_max_stickout_mm is not None
        else round(max(18.0, bar_d * preset.max_unsupported_stickout_factor), 1)
    )
    rechuck_count = 0
    if part.guide_bushing_enabled and part_l > max_stickout:
        rechuck_count = int(math.ceil(part_l / max_stickout)) - 1

    # Cutting speeds by material (carbide inserts in oil coolant on Swiss-type machines)
    vc_map = {
        "steel_45": 135.0,
        "steel_40x": 120.0,
        "stainless_12x18": 95.0,
        "aluminum_d16t": 260.0,
        "brass_ls59": 220.0,
        "titanium_vt6": 55.0,
    }
    vc = vc_map.get(part.material.lower(), 130.0)
    rpm_main = _spindle_rpm(vc, bar_d, preset.main_spindle_max_rpm)
    rpm_sub = _spindle_rpm(vc * 0.9, bar_d, preset.sub_spindle_max_rpm)
    rpm_live = min(preset.live_tool_max_rpm, 4500)

    # Channel clocks, code lines, and Gantt logs
    t_ch: dict[int, float] = {c: 0.0 for c in channels}
    active_ch: dict[int, float] = {c: 0.0 for c in channels}
    wait_ch: dict[int, float] = {c: 0.0 for c in channels}
    code_ch: dict[int, list[str]] = {c: _channel_header(dialect, c, part, preset) for c in channels}
    segments: list[SwissGanttSegment] = []
    barriers: list[SwissSyncBarrier] = []
    sync_emitted_by_ch: dict[int, list[int]] = {c: [] for c in channels}

    def add_op(
        ch: int,
        op_id: str,
        op_name: str,
        kind: str,
        dur: float,
        tool_st: str,
        lines: list[str],
        rechuck_zone: int = 0,
    ) -> None:
        d = round(max(0.25, dur), 2)
        t0 = round(t_ch[ch], 2)
        t1 = round(t0 + d, 2)
        t_ch[ch] = t1
        active_ch[ch] = round(active_ch[ch] + d, 2)
        segments.append(
            SwissGanttSegment(
                channel=ch,
                op_id=op_id,
                op_name=op_name,
                kind=kind,
                t_start=t0,
                t_end=t1,
                duration_sec=d,
                tool_station=tool_st,
                rechuck_zone=rechuck_zone,
                label=f"{tool_st} {op_name}" if tool_st else op_name,
            )
        )
        code_ch[ch].extend(lines)

    def add_sync(sync_id: int, label: str, involved: list[int]) -> None:
        involved_sorted = sorted(c for c in involved if c in channels)
        t_arr = {c: round(t_ch[c], 2) for c in involved_sorted}
        t_rel = max(t_arr.values()) if t_arr else 0.0
        waits: dict[int, float] = {}
        short_code = _format_sync_label_short(dialect, sync_id, involved_sorted)
        for c in involved_sorted:
            w = round(max(0.0, t_rel - t_arr[c]), 2)
            waits[c] = w
            if w > 0.01:
                segments.append(
                    SwissGanttSegment(
                        channel=c,
                        op_id=f"wait_L{sync_id}_ch{c}",
                        op_name=f"Ожидание {short_code}",
                        kind="wait",
                        t_start=t_arr[c],
                        t_end=t_rel,
                        duration_sec=w,
                        sync_code=short_code,
                        label=f"Ожидание {short_code} ({w:.1f} с)",
                    )
                )
                wait_ch[c] = round(wait_ch[c] + w, 2)
            t_ch[c] = t_rel
            sync_line = _format_sync_code(dialect, sync_id, involved_sorted, c)
            ascii_lbl = _ascii_gcode_comment(label)
            if dialect == "sinumerik":
                code_ch[c].append(f"{sync_line} ; {ascii_lbl}")
            elif " (" in sync_line and sync_line.endswith(")"):
                # Merge single-line ISO comment (avoid duplicate '(...)' tokens on Star/Tsugami)
                code_ch[c].append(f"{sync_line[:-1]} - {ascii_lbl})")
            else:
                code_ch[c].append(f"{sync_line} ({ascii_lbl})")
            sync_emitted_by_ch[c].append(sync_id)

        barriers.append(
            SwissSyncBarrier(
                sync_id=sync_id,
                code=short_code,
                label=label,
                channels=involved_sorted,
                t_arrive=t_arr,
                t_release=t_rel,
                wait_by_channel=waits,
                matched=True,
            )
        )

    # --- Barrier 10: Start of cycle / Guide-bushing datum ---
    add_sync(10, "Старт цикла / позиция направляющей втулки", channels)

    # =========================================================================
    # CHANNEL 1 ($1): Main spindle + Guide Bushing + Gang Tool Post + Live Mill
    # =========================================================================
    gb_z = preset.guide_bushing_z_mm
    code_ch[1].extend(
        [
            f"G50 Z{gb_z:.2f} (GUIDE BUSHING Z0 DATUM)" if dialect != "sinumerik" else f"; GUIDE BUSHING Z0={gb_z:.2f}",
            f"M03 S{rpm_main}",
            "M08",
        ]
    )

    # 1.1 Front facing & OD stepped turning across guide-bushing zones
    z_cursor = 0.0
    zone_idx = 0
    zone_budget = max_stickout if part.guide_bushing_enabled else (part_l + 1.0)
    steps = part.turned_steps or [(round(bar_d * 0.8, 2), round(part_l * 0.65, 2))]

    add_op(
        1,
        "ch1_face",
        "Торцевание у втулки (гребёнка)",
        "cut",
        dur=max(1.2, (bar_d * 0.5) / (0.08 * rpm_main / 60.0) + 0.8),
        tool_st="T0100",
        lines=[
            "T0100 (GANG OD TURN/FACE)",
            f"G00 X{bar_d + 2.0:.2f} Z0.0",
            "G01 X-0.6 F0.08",
            f"G00 X{bar_d + 2.0:.2f}",
        ],
    )
    if num_ch == 3 and part.front_drill_diameter_mm and part.front_drill_depth_mm > 0.5:
        # Synchronize CH1 & CH3 so axial drill enters center only after CH1 facing tool retracts clear
        add_sync(12, "Торец CH1 свободен -> старт осевого сверления CH3", [1, 3])

    for s_idx, (d_step, l_step) in enumerate(steps, start=1):
        d_clamped = max(2.0, min(bar_d - 0.2, float(d_step)))
        l_rem = max(1.0, float(l_step))
        while l_rem > 0.05 and z_cursor < part_l:
            seg_l = min(l_rem, zone_budget, part_l - z_cursor)
            if seg_l <= 1e-6:
                break
            z_next = round(z_cursor + seg_l, 2)
            stock_rad = max(0.2, (bar_d - d_clamped) * 0.5)
            passes = max(1, int(math.ceil(stock_rad / 1.2)))
            cut_time = passes * (seg_l / (0.10 * rpm_main / 60.0) + 0.55) + 0.6
            lines = [
                f"T0200 (GANG OD STEP {s_idx} ZONE {zone_idx + 1})",
                f"G00 X{bar_d + 1.5:.2f} Z{z_cursor:.2f}",
            ]
            for p_i in range(1, passes + 1):
                cur_d = round(bar_d - 2.0 * stock_rad * (p_i / passes), 3)
                lines.append(f"G01 X{cur_d:.3f} F0.12")
                lines.append(f"G01 Z{z_next:.2f} F0.10")
                lines.append(f"G00 X{bar_d + 1.5:.2f}")
                if p_i < passes:
                    lines.append(f"G00 Z{z_cursor:.2f}")
            add_op(
                1,
                f"ch1_turn_s{s_idx}_z{zone_idx}",
                f"Точение Ø{d_clamped:.1f} (зона {zone_idx + 1})",
                "cut",
                dur=cut_time,
                tool_st="T0200",
                lines=lines,
                rechuck_zone=zone_idx,
            )
            z_cursor = z_next
            l_rem = round(l_rem - seg_l, 2)
            zone_budget = round(zone_budget - seg_l, 2)
            if part.guide_bushing_enabled and zone_budget <= 0.1 and z_cursor < part_l - 0.5:
                zone_idx += 1
                zone_budget = max_stickout
                add_op(
                    1,
                    f"ch1_rechuck_{zone_idx}",
                    f"Перехват прутка втулкой (зона {zone_idx + 1})",
                    "bar_feed",
                    dur=2.4,
                    tool_st="GB",
                    lines=[
                        f"(GUIDE BUSHING RECHUCK ZONE {zone_idx + 1})",
                        "M05",
                        "M07 (MAIN COLLET OPEN)",
                        f"G00 W-{max_stickout:.2f}",
                        "M06 (MAIN COLLET CLOSE)",
                        f"M03 S{rpm_main}",
                    ],
                    rechuck_zone=zone_idx,
                )

    # Ensure every planned guide-bushing rechuck zone is actually emitted in CH1 NC code
    # even when OD turned_steps cover only a prefix of part_l before bar advance to parting
    if part.guide_bushing_enabled and rechuck_count > zone_idx:
        while zone_idx < rechuck_count:
            zone_idx += 1
            add_op(
                1,
                f"ch1_rechuck_{zone_idx}",
                f"Перехват прутка втулкой (зона {zone_idx + 1})",
                "bar_feed",
                dur=2.4,
                tool_st="GB",
                lines=[
                    f"(GUIDE BUSHING RECHUCK ZONE {zone_idx + 1})",
                    "M05",
                    "M07 (MAIN COLLET OPEN)",
                    f"G00 W-{max_stickout:.2f}",
                    "M06 (MAIN COLLET CLOSE)",
                    f"M03 S{rpm_main}",
                ],
                rechuck_zone=zone_idx,
            )

    # 1.2 Threading on gang station T0300
    if part.thread_pitch_mm and part.thread_length_mm > 0.5:
        th_d = min(bar_d, steps[0][0]) if steps else bar_d
        th_p = float(part.thread_pitch_mm)
        th_l = min(float(part.thread_length_mm), part_l)
        th_passes = max(4, int(math.ceil(0.65 * th_p / 0.12)))
        th_rpm = min(rpm_main, 2200)
        th_dur = th_passes * (th_l / (th_p * th_rpm / 60.0) + 0.45) + 1.0
        add_op(
            1,
            "ch1_thread",
            f"Резьба M{th_d:.0f}×{th_p:g}",
            "cut",
            dur=th_dur,
            tool_st="T0300",
            lines=[
                f"T0300 (GANG THREAD P{th_p:g})",
                f"M03 S{th_rpm}",
                f"G00 X{th_d + 2.0:.2f} Z-1.5",
                f"G92 X{th_d - 1.2 * th_p:.3f} Z{th_l:.2f} F{th_p:.3f}",
                f"G00 X{bar_d + 2.0:.2f}",
            ],
        )

    # 1.3 Live cross-milling flats on C-axis (gang live station T1100)
    if part.cross_flats_across_mm and part.cross_flats_length_mm > 0.5:
        af = min(bar_d - 0.5, float(part.cross_flats_across_mm))
        fl = min(part_l, float(part.cross_flats_length_mm))
        mill_dur = 2.0 * (fl / (360.0 / 60.0) + 1.2) + 1.6
        f_min_cmd = "G94" if dialect == "sinumerik" else "G98"
        f_rev_cmd = "G95" if dialect == "sinumerik" else "G99"
        add_op(
            1,
            "ch1_live_flats",
            f"Фрезерование лысок S{af:g} (C-ось)",
            "live_mill",
            dur=mill_dur,
            tool_st="T1100",
            lines=[
                "T1100 (GANG LIVE ENDMILL)",
                "M18 C0.0 (C-AXIS ON)",
                f"M58 S{rpm_live} (LIVE TOOL ON)",
                f"{f_min_cmd} (FEED MM/MIN FOR LIVE MILL)",
                f"G00 X{af + 10.0:.2f} Y-10.0 Z{min(z_cursor, part_l * 0.45):.2f} C0.0",
                f"G01 X{af:.2f} Y10.0 F360.",
                "G00 C180.0",
                f"G01 X{af:.2f} Y-10.0 F360.",
                f"{f_rev_cmd} (RESTORE FEED MM/REV)",
                "M60 (LIVE TOOL OFF)",
                "M20 (C-AXIS OFF)",
            ],
        )

    # 1.4 Cross-drilling on gang live station T1200
    if part.cross_hole_diameter_mm and part.cross_hole_diameter_mm > 0.3:
        hd = float(part.cross_hole_diameter_mm)
        cd_dur = (bar_d / (180.0 / 60.0)) + 1.8
        f_min_cmd = "G94" if dialect == "sinumerik" else "G98"
        f_rev_cmd = "G95" if dialect == "sinumerik" else "G99"
        add_op(
            1,
            "ch1_cross_drill",
            f"Поперечное сверление Ø{hd:g}",
            "live_mill",
            dur=cd_dur,
            tool_st="T1200",
            lines=[
                f"T1200 (LIVE CROSS DRILL D{hd:g})",
                "M18 C90.0",
                f"M58 S{min(rpm_live, 4000)}",
                f"{f_min_cmd} (FEED MM/MIN FOR LIVE DRILL)",
                f"G00 X{bar_d + 3.0:.2f} Z{part_l * 0.5:.2f}",
                "G87 X-1.0 Q2.5 F160.",
                "G80",
                f"{f_rev_cmd} (RESTORE FEED MM/REV)",
                "M60",
                "M20",
            ],
        )

    # 1.5 Front axial drilling (in CH3 after barrier L12 clears CH1 face, else CH1)
    if part.front_drill_diameter_mm and part.front_drill_depth_mm > 0.5:
        fd_ch = 3 if num_ch == 3 else 1
        fd = float(part.front_drill_diameter_mm)
        fdepth = min(part_l * 0.8, float(part.front_drill_depth_mm))
        fd_dur = (fdepth / (0.08 * rpm_main / 60.0)) + 1.6
        add_op(
            fd_ch,
            f"ch{fd_ch}_front_drill",
            f"Осевое сверление Ø{fd:g}×{fdepth:g}",
            "cut",
            dur=fd_dur,
            tool_st="T3100" if fd_ch == 3 else "T0400",
            lines=[
                f"{'T3100' if fd_ch == 3 else 'T0400'} (FRONT DRILL D{fd:g})",
                "G00 X0.0 Z-2.0",
                f"G83 Z{fdepth:.2f} Q3.0 F0.08",
                "G80",
                "G00 Z-25.0",
            ],
        )

    # =========================================================================
    # CHANNEL 2 ($2): Parallel Back-Working of Previous Part on Sub-Spindle
    # =========================================================================
    code_ch[2].extend([f"M23 S{rpm_sub} (SUB-SPINDLE CW)" if dialect != "sinumerik" else f"M2=3 S2={rpm_sub}"])
    add_op(
        2,
        "ch2_back_face",
        "Обратное торцевание (противошп.)",
        "back_work",
        dur=max(1.4, (bar_d * 0.5) / (0.08 * rpm_sub / 60.0) + 0.9),
        tool_st="T2100",
        lines=[
            "T2100 (BACK FACE/TURN)",
            f"G00 X{bar_d + 2.0:.2f} Z0.0",
            "G01 X-0.5 F0.08",
            f"G00 X{bar_d + 2.0:.2f}",
        ],
    )
    if part.back_bore_diameter_mm and part.back_bore_depth_mm > 0.5:
        bd = float(part.back_bore_diameter_mm)
        bdepth = min(part_l * 0.7, float(part.back_bore_depth_mm))
        add_op(
            2,
            "ch2_back_bore",
            f"Обратное сверление/расточка Ø{bd:g}×{bdepth:g}",
            "back_work",
            dur=(bdepth / (0.07 * rpm_sub / 60.0)) + 2.1,
            tool_st="T2200",
            lines=[
                f"T2200 (BACK BORE/DRILL D{bd:g})",
                "G00 X0.0 Z-2.0",
                f"G83 Z{bdepth:.2f} Q2.5 F0.07",
                "G80",
            ],
        )
    if part.back_chamfer_mm > 0.1:
        ch_target = 3 if num_ch == 3 else 2
        if ch_target == 3:
            # Wait for CH2 back-face/bore retract before CH3 enters sub-spindle face for chamfer
            add_sync(16, "Задняя расточка CH2 завершена -> фаска CH3", [2, 3])
        add_op(
            ch_target,
            f"ch{ch_target}_back_chamfer",
            f"Обратная фаска {part.back_chamfer_mm:g}×45°",
            "back_work",
            dur=1.9,
            tool_st="T3200" if ch_target == 3 else "T2300",
            lines=[
                f"{'T3200' if ch_target == 3 else 'T2300'} (BACK CHAMFER)",
                f"G00 X{max(2.0, bar_d - 2.0 * part.back_chamfer_mm):.2f} Z-0.5",
                f"G01 X{bar_d:.2f} Z{part.back_chamfer_mm:.2f} F0.06",
                f"G00 X{bar_d + 4.0:.2f} Z-20.0",
            ],
        )
        if ch_target == 3:
            add_sync(18, "Фаска CH3 завершена -> выгрузка CH2", [2, 3])

    add_op(
        2,
        "ch2_eject",
        "Выгрузка готовой детали из противошп.",
        "bar_feed",
        dur=1.8,
        tool_st="SUB",
        lines=[
            "M25 (SUB-SPINDLE STOP)",
            "M16 (SUB COLLET OPEN & EJECT)",
            "G04 P300",
        ],
    )

    # =========================================================================
    # Barrier 20: Synchronized Pickoff (Main + Sub-Spindle Phase Lock)
    # =========================================================================
    add_sync(20, "Синхронизация шпинделей и перехват (Pickoff)", channels)

    pick_rpm = min(rpm_main, rpm_sub, 3000)
    sync_on_cmd = (
        "G810 (SPINDLE SYNC ON)"
        if dialect == "citizen"
        else ("M72 (SPINDLE SYNC ON)" if dialect in {"star", "tsugami"} else "COUPON(S2,S1,0)")
    )
    sync_rpm_cmd = "COUPON(S2,S1,0)" if dialect == "sinumerik" else f"M203 S{pick_rpm} (SYNC RPM S1=S2)"
    sync_off_cmd = (
        "G811 (SPINDLE SYNC OFF)"
        if dialect == "citizen"
        else ("M73 (SPINDLE SYNC OFF)" if dialect in {"star", "tsugami"} else "COUPOF(S2,S1)")
    )
    approach_axis = "B" if ("B-Axis" in preset.name and dialect == "citizen") else "W"
    approach_pos = round(part_l + 5.0, 2)
    grip_len = round(min(12.0, max(4.0, part_l * 0.2)), 2)
    grip_z = round(max(1.0, part_l - grip_len), 2)
    clamp_cmd = "M15 (SUB COLLET CLAMP)"

    ch1_pick_lines = [f"M03 S{pick_rpm}"]
    if dialect != "sinumerik":
        ch1_pick_lines.append(sync_rpm_cmd)
    ch1_pick_lines.append(sync_on_cmd)
    add_op(
        1,
        "ch1_pickoff_lock",
        "Синхронизация S1=S2 перед отрезкой",
        "pickoff",
        dur=1.6,
        tool_st="S1=S2",
        lines=ch1_pick_lines,
    )
    pick_f_min = "G94" if dialect == "sinumerik" else "G98"
    pick_f_rev = "G95" if dialect == "sinumerik" else "G99"
    ch2_pick_lines = [f"M23 S{pick_rpm}"]
    if dialect != "sinumerik":
        ch2_pick_lines.append(sync_rpm_cmd)
    ch2_pick_lines.extend(
        [
            sync_on_cmd,
            f"G00 {approach_axis}{approach_pos:.2f} Z{approach_pos:.2f}",
            f"{pick_f_min} (FEED MM/MIN FOR SUB APPROACH)",
            f"G01 {approach_axis}{grip_z:.2f} Z{grip_z:.2f} F1500.",
            clamp_cmd,
            f"{pick_f_rev} (RESTORE FEED MM/REV)",
        ]
    )
    add_op(
        2,
        "ch2_pickoff_clamp",
        "Подвод противошпинделя и захват детали",
        "pickoff",
        dur=2.1,
        tool_st="SUB",
        lines=ch2_pick_lines,
    )
    if num_ch == 3:
        add_op(
            3,
            "ch3_park",
            "Отвод вспомогательного блока CH3",
            "pickoff",
            dur=0.9,
            tool_st="T3000",
            lines=["G00 Z-30.0 (CH3 SAFE PARK)"],
        )

    # =========================================================================
    # Barrier 30: Parting Cut-off on Gang Station T0500 (under active spindle sync)
    # =========================================================================
    add_sync(30, "Отрезка детали под поддержкой противошпинделя", channels)

    part_dur = (bar_d * 0.5) / (0.045 * pick_rpm / 60.0) + 1.5
    add_op(
        1,
        "ch1_parting",
        f"Отрезка резцом b={part.parting_width_mm:g} мм",
        "parting",
        dur=part_dur,
        tool_st="T0500",
        lines=[
            f"T0500 (GANG PARTING W={part.parting_width_mm:g})",
            f"G00 X{bar_d + 2.0:.2f} Z{part_l + part.parting_width_mm:.2f}",
            "G01 X-0.8 F0.045",
            f"G00 X{bar_d + 2.0:.2f}",
        ],
    )
    add_op(
        2,
        "ch2_hold_during_part",
        "Удержание детали противошпинделем при отрезке",
        "pickoff",
        dur=part_dur,
        tool_st="SUB",
        lines=[
            "(HOLD PART UNDER SPINDLE SYNC DURING CUTOFF)",
        ],
    )

    # =========================================================================
    # Barrier 35: Parting Confirmed Complete -> Release Spindle Sync & Retract CH2
    # =========================================================================
    add_sync(35, "Отрезка завершена -> снятие синхронизации и отвод противошпинделя", channels)

    add_op(
        1,
        "ch1_sync_release",
        "Снятие синхронизации S1 после отрезки",
        "pickoff",
        dur=0.4,
        tool_st="S1",
        lines=[sync_off_cmd],
    )
    add_op(
        2,
        "ch2_retract_after_part",
        "Снятие синхронизации и отвод противошпинделя",
        "pickoff",
        dur=1.2,
        tool_st="SUB",
        lines=[
            sync_off_cmd,
            "G00 Z220.0 (SUB HOME)",
        ],
    )

    # =========================================================================
    # Barrier 40: Cycle complete / Return to bar-stop
    # =========================================================================
    add_sync(40, "Завершение цикла / выход на упор прутка", channels)

    for c in channels:
        code_ch[c].extend(_channel_footer(dialect, c))

    parallel_t = round(max(t_ch.values()), 2) if t_ch else 0.0
    serial_t = round(sum(active_ch.values()), 2)
    saved_t = round(max(0.0, serial_t - parallel_t), 2)
    speedup = round(serial_t / max(parallel_t, 0.1), 2)
    util = {c: round(100.0 * active_ch[c] / max(parallel_t, 0.1), 1) for c in channels}

    channel_programs = {f"${c}": "\n".join(code_ch[c]) + "\n" for c in channels}
    combined = "\n".join(channel_programs[f"${c}"] for c in channels)

    # Single-channel ISO-6983 ASCII export (CH1) for 1-channel interpreters & backplotters
    iso_lines: list[str] = ["%", f"O{1100} ({_ascii_gcode_comment(preset.brand)} SWISS 1CH ISO - D{bar_d:.1f} L{part_l:.1f})"]
    for raw in code_ch[1]:
        st = raw.strip()
        if not st or st in {"%"} or st.startswith("$") or st.startswith("O1100"):
            continue
        if (
            st.startswith(("!", "WAITM(", "COUPON(", "COUPOF("))
            or (st.startswith("M2") and "(!L" in st)
            or (st.startswith("M5") and "(!L" in st)
        ):
            iso_lines.append(f"({st.replace('(', '[').replace(')', ']')})")
            continue
        if st.startswith(("G810", "G811", "M203", "M205", "M72", "M73", "M58", "M60", "M18", "M20", "M07", "M06")):
            iso_lines.append(f"({st.replace('(', '[').replace(')', ']')})")
            continue
        if st.startswith("G00 W"):
            iso_lines.append(f"(RECHUCK {st})")
            continue
        if st.startswith("G87 "):
            iso_lines.append(f"(LIVE CROSS DRILL {st})")
            continue
        if st.startswith(";") or re.match(r"^N\d+\s*;", st):
            clean_semi = re.sub(r"^N\d+\s*;\s*", "", st).lstrip("; ")
            iso_lines.append(f"({clean_semi.replace('(', '[').replace(')', ']')})")
            continue
        if st.startswith("N20 G71 "):
            iso_lines.append("G21 G18 G40 G90 G99 G97")
            continue
        if st.startswith("G94 "):
            iso_lines.append("G98 " + st[4:])
            continue
        if st.startswith("G95 "):
            iso_lines.append("G99 " + st[4:])
            continue
        iso_lines.append(st)
    iso_lines.append("%")
    single_channel_iso = "\n".join(iso_lines) + "\n"

    # Physical 3D IPW transfer CH1 -> CH2 (sub-spindle pickoff) & guide-bushing / timeline sim
    pickoff_state = _simulate_sub_spindle_ipw_transfer(
        part,
        bar_d=bar_d,
        part_l=part_l,
        pick_rpm=pick_rpm,
        sync_on_code=sync_rpm_cmd if dialect != "sinumerik" else sync_on_cmd,
        approach_axis=approach_axis,
        approach_pos_mm=approach_pos,
        grip_z_mm=grip_z,
        grip_length_mm=grip_len,
        collet_clamp_code=clamp_cmd,
    )
    sim_report = simulate_swiss_multichannel(
        channel_programs,
        dialect=dialect,
        bar_diameter_mm=bar_d,
        part_length_mm=part_l,
        guide_bushing_enabled=part.guide_bushing_enabled,
        guide_bushing_z_mm=preset.guide_bushing_z_mm,
        max_stickout_mm=max_stickout,
        material=part.material,
        rechuck_count_hint=rechuck_count,
    )
    gb_audit = sim_report.guide_bushing_audit

    # Independent verification of synchronization balance, spindle lock, deadlocks & guide bushing
    ver_errors: list[str] = []
    ver_warnings: list[str] = list(gb_audit.warnings)
    # Every barrier's participating channels must match (including pairwise [1,3] or [2,3] syncs on 3CH)
    sync_balanced = all(
        all(b.sync_id in sync_emitted_by_ch[c] for c in b.channels) for b in barriers
    ) and sim_report.deadlock_free
    if not sync_balanced:
        ver_errors.append(f"Sync mismatch or deadlock across channels: {sync_emitted_by_ch}")
    spindle_sync_ok = (
        (sync_on_cmd in channel_programs["$1"])
        and (sync_on_cmd in channel_programs["$2"])
        and sim_report.spindle_sync_verified
        and sim_report.sub_spindle_pickoff_verified
    )
    if not spindle_sync_ok:
        ver_errors.append("Missing synchronized spindle lock or unsafe sync release before parting completion")
    if not sim_report.deadlock_free:
        for dl in sim_report.deadlocks:
            ver_errors.append(f"Deadlock ({dl.kind}): {dl.message}")
    if not sim_report.collision_free:
        for col in sim_report.channel_collisions:
            ver_errors.append(f"Channel collision CH{col.ch_a}/CH{col.ch_b} @ t={col.t_sec}s: {col.message}")
    guide_bushing_ok = True
    if bar_d > preset.max_bar_diameter_mm + 0.05:
        ver_warnings.append(
            f"Bar diameter {bar_d:.1f} mm exceeds nominal {preset.name} capacity ({preset.max_bar_diameter_mm:.1f} mm)"
        )
    if not part.guide_bushing_enabled and part_l > max_stickout * 1.5:
        guide_bushing_ok = False
        ver_errors.append("Long part requires guide bushing enabled to avoid chatter/deflection")
    if gb_audit.bushing_collision_risk:
        guide_bushing_ok = False
        ver_errors.append("Tool enters guide-bushing face zone (bushing collision risk)")
    actual_rechuck_cmds = len(re.findall(r"\bW-\d", channel_programs["$1"]))
    if part.guide_bushing_enabled and rechuck_count > 0 and actual_rechuck_cmds < rechuck_count:
        guide_bushing_ok = False
        ver_errors.append(
            f"Guide bushing rechuck mismatch: planned {rechuck_count} W-shifts for L={part_l:.1f}mm, "
            f"but only {actual_rechuck_cmds} emitted in CH1 NC code"
        )

    verification = SwissVerificationReport(
        valid=len(ver_errors) == 0,
        sync_balanced=sync_balanced,
        spindle_sync_ok=spindle_sync_ok,
        guide_bushing_ok=guide_bushing_ok,
        deadlock_free=sim_report.deadlock_free,
        channel_collision_free=sim_report.collision_free,
        rechuck_zones=rechuck_count + 1,
        channels_verified=channels,
        errors=ver_errors,
        warnings=ver_warnings,
    )

    return SwissProgramResult(
        machine_key=preset.key,
        machine_name=preset.name,
        dialect=dialect,
        channels=channels,
        guide_bushing_enabled=part.guide_bushing_enabled,
        guide_bushing_max_stickout_mm=max_stickout,
        rechuck_count=rechuck_count,
        bar_diameter_mm=bar_d,
        part_length_mm=part_l,
        parallel_cycle_time_sec=parallel_t,
        serial_cycle_time_sec=serial_t,
        time_saved_sec=saved_t,
        speedup_ratio=speedup,
        active_sec_by_channel=active_ch,
        wait_sec_by_channel=wait_ch,
        utilization_by_channel=util,
        segments=segments,
        sync_barriers=barriers,
        channel_programs=channel_programs,
        combined_gcode=combined,
        single_channel_iso_gcode=single_channel_iso,
        verification=verification,
        pickoff_state=pickoff_state,
        guide_bushing_audit=gb_audit,
        multichannel_sim=sim_report,
    )


# =============================================================================
# Physical Sub-Spindle IPW Transfer, Guide-Bushing Deflection & 2-3CH Simulator
# =============================================================================

_MAT_YOUNGS_GPA: dict[str, float] = {
    "steel_45": 210.0,
    "steel_40x": 210.0,
    "stainless_12x18": 195.0,
    "aluminum_d16t": 72.0,
    "brass_ls59": 100.0,
    "titanium_vt6": 112.0,
}

_MAT_KC_N_MM2: dict[str, float] = {
    "steel_45": 2100.0,
    "steel_40x": 2250.0,
    "stainless_12x18": 2450.0,
    "aluminum_d16t": 850.0,
    "brass_ls59": 950.0,
    "titanium_vt6": 1950.0,
}


def _estimate_cantilever_deflection_um(
    bar_diameter_mm: float,
    stickout_mm: float,
    material: str = "steel_45",
    ap_mm: float = 1.0,
    feed_mm_rev: float = 0.10,
) -> float:
    """Euler-Bernoulli cantilever deflection delta = F_r * L^3 / (3 * E * I) in micrometers."""
    d = max(2.0, float(bar_diameter_mm))
    L = max(0.0, float(stickout_mm))
    e_mpa = _MAT_YOUNGS_GPA.get(material.lower(), 205.0) * 1000.0
    kc = _MAT_KC_N_MM2.get(material.lower(), 2100.0)
    f_radial_n = 0.42 * kc * max(0.15, ap_mm) * max(0.03, feed_mm_rev)
    inertia_mm4 = (math.pi * (d**4)) / 64.0
    delta_mm = (f_radial_n * (L**3)) / max(3.0 * e_mpa * inertia_mm4, 1e-9)
    return round(delta_mm * 1000.0, 3)


def _simulate_sub_spindle_ipw_transfer(
    part: SwissPartSpec,
    *,
    bar_d: float,
    part_l: float,
    pick_rpm: int,
    sync_on_code: str,
    approach_axis: str,
    approach_pos_mm: float,
    grip_z_mm: float,
    grip_length_mm: float,
    collet_clamp_code: str,
) -> SwissSubSpindlePickoffState:
    """Build 3D turned IPW in CH1, part-off, flip/transfer axial frame to CH2, and run CH2 back-work."""
    steps = part.turned_steps or [(round(bar_d * 0.8, 2), round(part_l * 0.65, 2))]
    bar_r = bar_d * 0.5
    ch1_profile: list[SwissIpwProfileSample] = []
    ch2_profile: list[SwissIpwProfileSample] = []

    if HAS_RUST_LATHE_IPW and _rust_sim is not None:
        engine = "rust_lathe_dexel"
        # In LatheDexelStock: Z in [-part_l, 0], where Z=0 is front face and Z=-part_l is parting plane
        stock_ch1 = _rust_sim.LatheDexelStock(-part_l, 0.0, bar_r, 0.0, False, 160, 48)
        z_cur = 0.0
        for d_step, l_step in steps:
            r_tgt = max(1.0, min(bar_r - 0.1, float(d_step) * 0.5))
            z_end = min(part_l, z_cur + max(0.5, float(l_step)))
            stock_ch1.apply_turning_segment(r_tgt, -z_cur, r_tgt, -z_end, 0.4, False, False, -part_l - 20.0, "ch1_turn", 0)
            z_cur = z_end
            if z_cur >= part_l:
                break
        if part.front_drill_diameter_mm and part.front_drill_depth_mm > 0.5:
            fdepth = min(part_l * 0.85, float(part.front_drill_depth_mm))
            stock_ch1.apply_drill(0.2, -fdepth, float(part.front_drill_diameter_mm) * 0.5, 118.0)

        ch1_vol = float(stock_ch1.current_volume_mm3())
        raw_p1 = stock_ch1.radial_profile()
        stride1 = max(1, len(raw_p1) // 24)
        for z_lathe, r_out, r_in in raw_p1[::stride1]:
            ch1_profile.append(
                SwissIpwProfileSample(
                    z_mm=round(max(0.0, min(part_l, -float(z_lathe))), 3),
                    outer_radius_mm=round(float(r_out), 3),
                    inner_radius_mm=round(float(r_in), 3),
                )
            )
        ch1_profile.sort(key=lambda s: s.z_mm)

        # Clone & physically flip 3D IPW into CH2 sub-spindle coordinate frame: z_ch2 = part_l - z_ch1
        stock_ch2 = stock_ch1.clone_stock()
        stock_ch2.flip_for_setup2(part_l)
        ch2_vol_pre = float(stock_ch2.current_volume_mm3())
        raw_p2 = stock_ch2.radial_profile()
        stride2 = max(1, len(raw_p2) // 24)
        for z_lathe, r_out, r_in in raw_p2[::stride2]:
            ch2_profile.append(
                SwissIpwProfileSample(
                    z_mm=round(max(0.0, min(part_l, -float(z_lathe))), 3),
                    outer_radius_mm=round(float(r_out), 3),
                    inner_radius_mm=round(float(r_in), 3),
                )
            )
        ch2_profile.sort(key=lambda s: s.z_mm)

        # Execute CH2 back-working operations directly on transferred IPW
        if part.back_bore_diameter_mm and part.back_bore_depth_mm > 0.5:
            bdepth = min(part_l * 0.7, float(part.back_bore_depth_mm))
            stock_ch2.apply_drill(0.2, -bdepth, float(part.back_bore_diameter_mm) * 0.5, 118.0)
        if part.back_chamfer_mm > 0.1:
            chf = min(bar_r * 0.4, float(part.back_chamfer_mm))
            stock_ch2.apply_turning_segment(bar_r - chf, 0.0, bar_r, -chf, 0.2, False, False, -part_l - 20.0, "ch2_chamfer", 0)
        ch2_vol_final = float(stock_ch2.current_volume_mm3())
    else:
        engine = "analytic_profile"
        n_samp = 24
        ch1_vol = 0.0
        dz = part_l / n_samp
        for i in range(n_samp + 1):
            z_mm = round(i * dz, 3)
            r_out = bar_r
            acc = 0.0
            for d_s, l_s in steps:
                if z_mm <= acc + l_s + 1e-6:
                    r_out = min(bar_r, float(d_s) * 0.5)
                    break
                acc += l_s
            r_in = (
                float(part.front_drill_diameter_mm) * 0.5
                if (part.front_drill_diameter_mm and z_mm <= part.front_drill_depth_mm)
                else 0.0
            )
            ch1_profile.append(SwissIpwProfileSample(z_mm=z_mm, outer_radius_mm=round(r_out, 3), inner_radius_mm=round(r_in, 3)))
            if i < n_samp:
                ch1_vol += math.pi * max(0.0, r_out * r_out - r_in * r_in) * dz
        ch2_vol_pre = ch1_vol
        for s in reversed(ch1_profile):
            ch2_profile.append(
                SwissIpwProfileSample(
                    z_mm=round(max(0.0, part_l - s.z_mm), 3),
                    outer_radius_mm=s.outer_radius_mm,
                    inner_radius_mm=s.inner_radius_mm,
                )
            )
        ch2_vol_final = max(0.0, ch2_vol_pre - math.pi * ((part.back_bore_diameter_mm or 0.0) * 0.5) ** 2 * part.back_bore_depth_mm)

    cons_pct = round(100.0 * ch2_vol_pre / max(ch1_vol, 1e-6), 2) if ch1_vol > 0 else 100.0
    return SwissSubSpindlePickoffState(
        sync_rpm=pick_rpm,
        sync_on_code=sync_on_code,
        approach_axis=approach_axis,
        approach_pos_mm=approach_pos_mm,
        grip_z_mm=grip_z_mm,
        grip_length_mm=grip_length_mm,
        collet_clamp_code=collet_clamp_code,
        part_off_z_mm=round(part_l + part.parting_width_mm, 3),
        part_off_width_mm=part.parting_width_mm,
        ipw_engine=engine,
        ch1_ipw_volume_mm3=round(ch1_vol, 2),
        ch2_ipw_volume_mm3=round(ch2_vol_pre, 2),
        ch2_final_volume_mm3=round(ch2_vol_final, 2),
        ipw_volume_conservation_pct=cons_pct,
        ipw_transferred=True,
        coordinate_transform="z_ch2 = part_length_mm - z_ch1",
        ch1_profile=ch1_profile,
        ch2_profile=ch2_profile,
    )


_RE_WAITM = re.compile(r"\bWAITM\s*\(\s*(\d+)\s*,\s*([0-9,\s]+)\)", re.IGNORECASE)
_RE_BANG_SYNC = re.compile(r"!([123]*)L(\d+)\b", re.IGNORECASE)
_RE_M_SYNC = re.compile(r"\bM([25]\d{2})\b", re.IGNORECASE)
_RE_G_WORD = re.compile(r"\bG(\d+(?:\.\d*)?)", re.IGNORECASE)
_RE_WORD = re.compile(r"\b([XYZWBFCSTGM])([-+]?\d+(?:\.\d*)?)", re.IGNORECASE)
_MOTION_G_CODES = frozenset({0, 1, 2, 3, 83, 87, 92})
_CUT_G_CODES = frozenset({1, 2, 3, 83, 87, 92})
MAX_SWISS_SIM_LINES = 25_000


def _parse_channel_program(
    ch: int,
    code: str,
    all_channels: list[int],
    bar_d: float,
    part_l: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse one Swiss CNC channel program into sync barriers and timed motion primitives."""
    lines_raw = code.splitlines()
    if len(lines_raw) > MAX_SWISS_SIM_LINES:
        raise ValueError(
            f"Channel {ch} program length ({len(lines_raw)} lines) exceeds safety limit ({MAX_SWISS_SIM_LINES})."
        )
    ops: list[dict[str, Any]] = []
    meta = {
        "has_spindle_sync": False,
        "has_sub_clamp": False,
        "has_part_off": False,
        "part_off_invalid_reasons": [],
        "has_cut": False,
        "rechuck_shifts": 0,
        "min_z_cut": 1e9,
        "max_z_cut": 0.0,
        "zone_z_ranges": [],
    }
    cur_x = bar_d + 10.0
    cur_z = -25.0 if ch == 3 else (part_l + 90.0 if ch == 2 else 0.0)
    cur_w = part_l + 90.0
    cur_tool = f"T{ch}000"
    cur_tool_is_parting = False
    tool_roles: dict[str, str] = {}
    modal_feed = 0.0
    modal_spindle_rpm: Optional[float] = None
    spindle_running = True
    sub_clamp_positions: list[float] = []
    part_off_z_min = part_l - 0.5
    part_off_z_max = part_l + 12.0
    part_off_intervals: list[tuple[float, float]] = []
    rapid_part_off_crash = False
    cur_zone_z_start = 0.0
    cur_zone_z_max = 0.0
    modal_g = 0
    in_pickoff_sync = False
    is_back_work = (ch == 2)

    for line_no, raw in enumerate(lines_raw, start=1):
        st = raw.strip()
        if not st or st.startswith((";", "%", "$")):
            continue
        upper = st.upper()
        pre_semi = upper.split(";")[0].strip()

        # 1) Sync marks: WAITM(id, 1, 2[, 3]) must be matched BEFORE stripping ISO (...) comments!
        m_waitm = _RE_WAITM.search(pre_semi)
        if m_waitm:
            sid = int(m_waitm.group(1))
            parsed_partners = {int(tok.strip()) for tok in m_waitm.group(2).split(",") if tok.strip().isdigit()}
            partners = sorted(({ch} | parsed_partners) if parsed_partners else set(all_channels))
            ops.append({"kind": "sync", "sync_id": sid, "partners": partners, "line": line_no})
            continue

        # Strip ISO (...) comments for remaining motion/sync parsing
        no_comment = re.sub(r"\([^)]*\)", " ", pre_semi).strip()

        m_bang = _RE_BANG_SYNC.search(no_comment)
        if m_bang:
            targets_str = m_bang.group(1)
            sid = int(m_bang.group(2))
            if targets_str:
                partners = sorted({ch} | {int(d) for d in targets_str})
            else:
                partners = list(all_channels)
            ops.append({"kind": "sync", "sync_id": sid, "partners": partners, "line": line_no})
            continue

        m_msync = _RE_M_SYNC.search(no_comment)
        if m_msync:
            m_val = int(m_msync.group(1))
            # M203/M204/M205 are spindle speed sync commands, NOT channel sync barriers
            if m_val in {203, 204}:
                meta["has_spindle_sync"] = True
                in_pickoff_sync = True
                ops.append({"kind": "motion", "dur": 0.6, "x0": cur_x, "x1": cur_x, "z0": cur_z, "z1": cur_z, "tool": cur_tool, "is_cut": False, "in_pickoff": True, "is_back": is_back_work, "line": line_no})
                continue
            if m_val == 205:
                in_pickoff_sync = False
                ops.append({"kind": "sync_off", "dur": 0.05, "line": line_no})
                continue
            m_sub_bang = _RE_BANG_SYNC.search(upper)
            if (200 <= m_val <= 299) or (500 <= m_val <= 599) or (m_sub_bang is not None):
                sid = int(m_sub_bang.group(2)) if m_sub_bang else (m_val - 200 if m_val < 500 else m_val - 500)
                if m_sub_bang and m_sub_bang.group(1):
                    partners = sorted({ch} | {int(d) for d in m_sub_bang.group(1)})
                else:
                    partners = list(all_channels)
                ops.append({"kind": "sync", "sync_id": sid, "partners": partners, "line": line_no})
                continue

        # 2) Spindle sync / pickoff / collet / rechuck markers
        if any(tok in no_comment for tok in ("COUPON", "G810", "M72")):
            meta["has_spindle_sync"] = True
            in_pickoff_sync = True
            ops.append({"kind": "motion", "dur": 0.6, "x0": cur_x, "x1": cur_x, "z0": cur_z, "z1": cur_z, "tool": cur_tool, "is_cut": False, "in_pickoff": True, "is_back": is_back_work, "line": line_no})
            continue
        if any(tok in no_comment for tok in ("COUPOF", "G811", "M73")):
            in_pickoff_sync = False
            ops.append({"kind": "sync_off", "dur": 0.05, "line": line_no})
            continue
        if re.search(r"\bM0?[34]\b", no_comment) or "M1=3" in no_comment or "M1=4" in no_comment:
            spindle_running = True
        elif re.search(r"\bM0?5\b", no_comment) or "M1=5" in no_comment:
            spindle_running = False
        # Track active spindle speed S (S0 / M03 S0 / S1=0 invalidates cutting & part-off)
        m_s_sin = re.search(r"\bS1\s*=\s*([+-]?\d+(?:\.\d*)?)", no_comment)
        m_s_iso = re.search(r"\bS([+-]?\d+(?:\.\d*)?)", no_comment)
        if m_s_sin:
            modal_spindle_rpm = float(m_s_sin.group(1))
        elif m_s_iso and not re.search(r"\bG(?:50|92)\b", no_comment):
            modal_spindle_rpm = float(m_s_iso.group(1))
        if re.search(r"\bM(10|15|110)\b", no_comment):
            meta["has_sub_clamp"] = True
            clamp_z_pos = cur_w if ch == 2 else cur_z
            sub_clamp_positions.append(clamp_z_pos)
            meta["sub_clamp_z_mm"] = clamp_z_pos
            ops.append({"kind": "motion", "dur": 0.5, "x0": cur_x, "x1": cur_x, "z0": cur_z, "z1": cur_z, "tool": cur_tool, "is_cut": False, "in_pickoff": True, "is_back": False, "is_sub_clamp": True, "clamp_z_mm": clamp_z_pos, "line": line_no})
            continue
        if ch == 2 and re.search(r"\bM(11|16|111)\b", no_comment):
            unclamp_z_pos = cur_w if ch == 2 else cur_z
            ops.append({"kind": "motion", "dur": 0.3, "x0": cur_x, "x1": cur_x, "z0": cur_z, "z1": cur_z, "tool": cur_tool, "is_cut": False, "in_pickoff": in_pickoff_sync, "is_back": is_back_work, "is_sub_unclamp": True, "clamp_z_mm": unclamp_z_pos, "line": line_no})
            continue
        if "RECHUCK" in upper or (ch == 1 and re.search(r"\bW-\d", no_comment)):
            if cur_zone_z_max > cur_zone_z_start:
                meta["zone_z_ranges"].append((cur_zone_z_start, cur_zone_z_max))
                cur_zone_z_start = cur_zone_z_max
            meta["rechuck_shifts"] += 1
            ops.append({"kind": "motion", "dur": 1.8, "x0": bar_d + 10.0, "x1": bar_d + 10.0, "z0": cur_z, "z1": cur_z, "tool": "GB", "is_cut": False, "in_pickoff": False, "is_back": False, "line": line_no})
            continue

        # 3) Tool selection and motions (never mark has_part_off from tool call alone!)
        t_m = re.search(r"\b(T\d{2,4})\b", no_comment)
        if t_m:
            cur_tool = t_m.group(1)
            t_station = cur_tool[:3] if len(cur_tool) >= 3 else cur_tool
            has_parting_kw = any(k in upper for k in ("PARTING", "CUTOFF", "CUT-OFF", "PART-OFF", "PART_OFF"))
            has_other_kw = any(
                k in upper
                for k in ("OD TURN", "TURNING", "FACE", "DRILL", "THREAD", "GROOV", "BORE", "BORING", "MILL", "CHAMFER")
            )
            prev_role = tool_roles.get(t_station)
            if prev_role is None:
                if has_other_kw and not has_parting_kw:
                    tool_roles[t_station] = "other"
                elif t_station == "T05" and not has_other_kw:
                    tool_roles[t_station] = "parting"
                elif has_parting_kw and not has_other_kw:
                    tool_roles[t_station] = "parting"
                else:
                    tool_roles[t_station] = "other"
            cur_tool_is_parting = (tool_roles.get(t_station) == "parting") and (
                t_station == "T05" or has_parting_kw
            )
            if "BACK" in upper or cur_tool.startswith("T2") or cur_tool == "T3200":
                is_back_work = True
            elif ch == 3 and (cur_tool.startswith("T31") or "FRONT" in upper):
                is_back_work = False

        words = {m.group(1).upper(): float(m.group(2)) for m in _RE_WORD.finditer(no_comment)}
        if "F" in words:
            modal_feed = words["F"]
        g_words = [int(round(float(gm.group(1)))) for gm in _RE_G_WORD.finditer(no_comment)]
        if 80 in g_words and modal_g in {83, 87, 92}:
            modal_g = 0
        explicit_motion_g = next((g for g in g_words if g in _MOTION_G_CODES), None)
        if explicit_motion_g is not None:
            modal_g = explicit_motion_g
        if explicit_motion_g is not None or any(ax in words for ax in ("X", "Z", "W", "B")):
            g_code = explicit_motion_g if explicit_motion_g is not None else modal_g
            nx = words.get("X", cur_x)
            nz = words.get("Z", cur_z)
            nw = words.get("W", words.get("B", cur_w))
            is_sub_retract = False
            if ch == 2 and ("W" in words or "B" in words):
                # Sub-spindle W/B approach directly moves CH2 into main-spindle Z coordinates
                is_back_work = nw > part_l + 40.0
                nz = nw
            elif ch == 2 and "Z" in words and nz >= 180.0:
                is_back_work = True
                if meta["has_sub_clamp"]:
                    is_sub_retract = True

            is_cut = g_code in _CUT_G_CODES
            is_part_off_cut = False
            in_part_off_z = (
                part_off_z_min <= nz <= part_off_z_max
                and part_off_z_min <= cur_z <= part_off_z_max
                and abs(nz - cur_z) <= 2.0
            )
            if ch == 1 and g_code == 0 and in_part_off_z and nx < min(cur_x - 1e-4, bar_d * 0.85):
                rapid_part_off_crash = True
                meta["part_off_invalid_reasons"].append(
                    f"Line {line_no}: rapid G00 plunge into bar during part-off (X{cur_x:.2f} -> X{nx:.2f} at Z{nz:.2f})"
                )
            if ch == 1 and is_cut:
                meta["has_cut"] = True
                meta["min_z_cut"] = min(meta["min_z_cut"], nz)
                meta["max_z_cut"] = max(meta["max_z_cut"], nz)
                # Part-off under sub-spindle support (in_pickoff=True) is dual-supported, not cantilevered stickout
                if not in_pickoff_sync:
                    cur_zone_z_max = max(cur_zone_z_max, nz)
            if ch == 1 and is_cut and nx <= 0.0 and nz >= part_off_z_min:
                # RE-P0-10: Strict physical material-removal proof for part-off confirmation
                if not in_part_off_z:
                    meta["part_off_invalid_reasons"].append(
                        f"Line {line_no}: part-off Z={nz:.2f} outside part cutoff plane [{part_off_z_min:.2f}, {part_off_z_max:.2f}]"
                    )
                elif not cur_tool_is_parting:
                    meta["part_off_invalid_reasons"].append(
                        f"Line {line_no}: part-off attempted with non-parting tool {cur_tool}"
                    )
                elif not spindle_running or (modal_spindle_rpm is not None and modal_spindle_rpm <= 0.0):
                    meta["part_off_invalid_reasons"].append(
                        f"Line {line_no}: part-off attempted with stopped/zero-RPM main spindle (running={spindle_running}, S={modal_spindle_rpm})"
                    )
                elif modal_feed <= 1e-9:
                    meta["part_off_invalid_reasons"].append(
                        f"Line {line_no}: part-off move has non-positive feedrate F={modal_feed:g}"
                    )
                elif cur_x <= nx + 1e-4:
                    meta["part_off_invalid_reasons"].append(
                        f"Line {line_no}: zero-stroke part-off move (X{cur_x:.2f} -> X{nx:.2f})"
                    )
                elif rapid_part_off_crash:
                    meta["part_off_invalid_reasons"].append(
                        f"Line {line_no}: part-off invalidated by preceding G00 rapid plunge into workpiece"
                    )
                else:
                    part_off_intervals.append((nx, cur_x))
                    # Check continuous radial coverage from outer stock down to centerline X<=0
                    req_outer_x = min(bar_d * 0.5, max(2.0, bar_d - 4.0))
                    merged: list[list[float]] = []
                    for lo, hi in sorted(part_off_intervals):
                        if not merged or lo > merged[-1][1] + 0.2:
                            merged.append([lo, hi])
                        else:
                            merged[-1][1] = max(merged[-1][1], hi)
                    if any(seg[0] <= 0.0 + 1e-6 and seg[1] >= req_outer_x - 1e-6 for seg in merged):
                        meta["has_part_off"] = True
                        is_part_off_cut = True
                    else:
                        meta["part_off_invalid_reasons"].append(
                            f"Line {line_no}: incomplete radial part-off sweep (need continuous X>={req_outer_x:.2f} to X<=0)"
                        )
            elif ch == 1 and is_cut and in_part_off_z and cur_tool_is_parting and spindle_running and (modal_spindle_rpm is None or modal_spindle_rpm > 0.0) and modal_feed > 1e-9 and cur_x > nx + 1e-4 and not rapid_part_off_crash:
                # Multi-peck part-off partial radial cut towards centerline
                part_off_intervals.append((nx, cur_x))

            dist = math.hypot((nx - cur_x) * 0.5, nz - cur_z)
            dur = max(0.15, (dist / 150.0) if g_code == 0 else (dist / 18.0 + 0.35))
            ops.append(
                {
                    "kind": "motion",
                    "dur": round(dur, 3),
                    "x0": cur_x,
                    "x1": nx,
                    "z0": cur_z,
                    "z1": nz,
                    "tool": cur_tool,
                    "is_cut": is_cut,
                    "in_pickoff": in_pickoff_sync,
                    "is_back": is_back_work,
                    "is_part_off_cut": is_part_off_cut,
                    "is_sub_retract": is_sub_retract,
                    "line": line_no,
                }
            )
            cur_x, cur_z, cur_w = nx, nz, nw

    if cur_zone_z_max > cur_zone_z_start:
        meta["zone_z_ranges"].append((cur_zone_z_start, cur_zone_z_max))
    return ops, meta


def simulate_swiss_multichannel(
    channel_programs: dict[str, str],
    *,
    dialect: SwissDialect = "citizen",
    bar_diameter_mm: float = 16.0,
    part_length_mm: float = 58.0,
    guide_bushing_enabled: bool = True,
    guide_bushing_z_mm: float = 2.0,
    max_stickout_mm: Optional[float] = None,
    material: str = "steel_45",
    rechuck_count_hint: int = 0,
    safety_clearance_mm: float = 2.0,
) -> SwissMultichannelSimReport:
    """Simulate 2-3CH Swiss NC programs: sync marks (WAITM/!L/M210), deadlocks, channel collisions & guide bushing."""
    for pname, pval, min_v, strict in (
        ("bar_diameter_mm", bar_diameter_mm, 0.0, True),
        ("part_length_mm", part_length_mm, 0.0, True),
        ("guide_bushing_z_mm", guide_bushing_z_mm, 0.0, False),
        ("safety_clearance_mm", safety_clearance_mm, 0.0, False),
    ):
        fv = float(pval)
        if not math.isfinite(fv) or (fv <= min_v if strict else fv < min_v):
            op_cmp = ">" if strict else ">="
            raise ValueError(f"{pname} must be finite and {op_cmp} {min_v} (got {pval!r}).")
    if max_stickout_mm is not None:
        ms_v = float(max_stickout_mm)
        if not math.isfinite(ms_v) or ms_v <= 0.0:
            raise ValueError(f"max_stickout_mm must be finite and > 0 (got {max_stickout_mm!r}).")

    # Normalize channel map keys ("$1"/"1"/1 -> int channel)
    ch_code_map: dict[int, str] = {}
    total_lines = 0
    for raw_k, code in channel_programs.items():
        digits = re.sub(r"\D+", "", str(raw_k))
        if digits:
            ch_id = int(digits)
            if 1 <= ch_id <= 3:
                code_str = str(code)
                total_lines += code_str.count("\n") + 1
                ch_code_map[ch_id] = code_str
    if total_lines > MAX_SWISS_SIM_LINES * 3:
        raise ValueError(f"Total multi-channel program length ({total_lines} lines) exceeds safety limit.")
    channels = sorted(ch_code_map.keys())
    if not channels:
        channels = [1]
        ch_code_map[1] = ""

    eff_max_stickout = (
        float(max_stickout_mm)
        if max_stickout_mm is not None
        else round(max(18.0, bar_diameter_mm * 2.5), 1)
    )

    parsed_ops: dict[int, list[dict[str, Any]]] = {}
    parsed_meta: dict[int, dict[str, Any]] = {}
    for c in channels:
        ops_c, meta_c = _parse_channel_program(c, ch_code_map[c], channels, bar_diameter_mm, part_length_mm)
        parsed_ops[c] = ops_c
        parsed_meta[c] = meta_c

    # --- Discrete-event multi-channel sync barrier & deadlock simulation ---
    pc: dict[int, int] = {c: 0 for c in channels}
    t_ch: dict[int, float] = {c: 0.0 for c in channels}
    timeline_segs: list[dict[str, Any]] = []
    resolved_syncs: list[int] = []
    deadlocks: list[SwissDeadlockEvent] = []
    part_off_start_t: Optional[float] = None
    part_off_end_t: Optional[float] = None
    sub_clamp_t: Optional[float] = None
    ch2_collet_events: list[tuple[float, bool, float]] = []
    sync_off_t_by_ch: dict[int, float] = {}
    sub_retract_t: Optional[float] = None

    def advance_channel_to_sync(c: int) -> Optional[dict[str, Any]]:
        nonlocal part_off_start_t, part_off_end_t, sub_clamp_t, sub_retract_t
        ops_c = parsed_ops[c]
        while pc[c] < len(ops_c):
            op = ops_c[pc[c]]
            if op["kind"] == "sync":
                return op
            t0 = t_ch[c]
            t1 = round(t0 + float(op["dur"]), 3)
            t_ch[c] = t1
            if op["kind"] == "sync_off":
                if c not in sync_off_t_by_ch:
                    sync_off_t_by_ch[c] = t0
                pc[c] += 1
                continue
            if c == 2 and op.get("is_sub_clamp"):
                if sub_clamp_t is None:
                    sub_clamp_t = t1
                ch2_collet_events.append((t1, True, float(op.get("clamp_z_mm", 0.0))))
            elif c == 2 and op.get("is_sub_unclamp"):
                ch2_collet_events.append((t0, False, float(op.get("clamp_z_mm", 0.0))))
            if op.get("is_part_off_cut"):
                part_off_start_t = min(part_off_start_t, t0) if part_off_start_t is not None else t0
                part_off_end_t = max(part_off_end_t, t1) if part_off_end_t is not None else t1
            if op.get("is_sub_retract") and sub_retract_t is None:
                sub_retract_t = t0
            timeline_segs.append(
                {
                    "ch": c,
                    "t0": t0,
                    "t1": t1,
                    "x0": op["x0"],
                    "x1": op["x1"],
                    "z0": op["z0"],
                    "z1": op["z1"],
                    "tool": op["tool"],
                    "is_cut": op["is_cut"],
                    "in_pickoff": op["in_pickoff"],
                    "is_back": op["is_back"],
                    "line": op["line"],
                }
            )
            pc[c] += 1
        return None

    max_iters = sum(len(v) for v in parsed_ops.values()) + 20
    for _ in range(max_iters):
        waiting: dict[int, dict[str, Any]] = {}
        for c in channels:
            w = advance_channel_to_sync(c)
            if w is not None:
                waiting[c] = w
        if not waiting:
            break

        # Find any sync group whose required channels are all waiting on the exact same sync_id
        released = False
        for c_lead, w_op in list(waiting.items()):
            sid = int(w_op["sync_id"])
            req_partners = sorted(set(w_op["partners"]))
            if not req_partners:
                req_partners = [c_lead]
            if any(p not in channels for p in req_partners):
                # Explicitly waiting on a channel that does not exist in the loaded program set
                continue
            if all(p in waiting and int(waiting[p]["sync_id"]) == sid for p in req_partners):
                # Check partner-set agreement across all participating channels
                mismatch = False
                for p in req_partners:
                    p_req = sorted(set(waiting[p]["partners"]))
                    if p_req != req_partners:
                        mismatch = True
                        break
                if mismatch:
                    deadlocks.append(
                        SwissDeadlockEvent(
                            kind="PARTNER_SET_MISMATCH",
                            blocked_channels={p: int(waiting[p]["sync_id"]) for p in waiting},
                            message=(
                                f"Sync mark L{sid} has mismatched partner sets across channels "
                                f"{ {p: waiting[p]['partners'] for p in req_partners} }"
                            ),
                        )
                    )
                    released = False
                    break
                t_rel = max(t_ch[p] for p in req_partners)
                for p in req_partners:
                    t_ch[p] = t_rel
                    pc[p] += 1
                resolved_syncs.append(sid)
                released = True
                break

        if not released:
            if not deadlocks:
                # Classify deadlock: cyclic cross-order vs unmatched missing mark
                blocked = {c: int(w["sync_id"]) for c, w in waiting.items()}
                future_syncs = {
                    c: {int(op["sync_id"]) for op in parsed_ops[c][pc[c] + 1 :] if op["kind"] == "sync"}
                    for c in channels
                }
                is_cyclic = len(waiting) >= 2 and all(
                    any(sid in future_syncs[other] for other in channels if other != c)
                    for c, sid in blocked.items()
                )
                if is_cyclic:
                    deadlocks.append(
                        SwissDeadlockEvent(
                            kind="CYCLIC_DEADLOCK",
                            blocked_channels=blocked,
                            message=f"Cyclic sync wait deadlock: channels blocked on reversed sync order {blocked}",
                        )
                    )
                else:
                    deadlocks.append(
                        SwissDeadlockEvent(
                            kind="UNMATCHED_SYNC_MARK",
                            blocked_channels=blocked,
                            message=f"Unmatched or missing partner sync mark: blocked channels {blocked}",
                        )
                    )
            break

    # --- Dynamic 3D Channel-to-Channel Collision Detection along Timeline (sorted O(N log N) sweep) ---
    collisions: list[SwissChannelCollisionEvent] = []
    # Filter to active cutting/approach segments in main-spindle workspace (back-working in sub home is separated by >90mm)
    active_segs = sorted(
        (s for s in timeline_segs if s["is_cut"] or (s["ch"] == 2 and not s["is_back"])),
        key=lambda s: (s["t0"], s["t1"]),
    )
    for i in range(len(active_segs)):
        sa = active_segs[i]
        for j in range(i + 1, len(active_segs)):
            sb = active_segs[j]
            if sb["t0"] >= sa["t1"] - 1e-3:
                break
            if sa["ch"] == sb["ch"]:
                continue
            ov_start = max(sa["t0"], sb["t0"])
            ov_end = min(sa["t1"], sb["t1"])
            if ov_end - ov_start <= 1e-3:
                continue
            # Synchronized pickoff/parting intentionally brings CH2 sub-spindle collet onto workpiece end while CH1 parts
            if sa["in_pickoff"] and sb["in_pickoff"] and {sa["ch"], sb["ch"]} == {1, 2}:
                continue
            # If one channel is working in isolated rear sub-spindle zone while the other is at main spindle
            if sa["is_back"] != sb["is_back"]:
                continue

            # Compare machine-space Z intervals and radial envelopes
            za_min, za_max = min(sa["z0"], sa["z1"]), max(sa["z0"], sa["z1"])
            zb_min, zb_max = min(sb["z0"], sb["z1"]), max(sb["z0"], sb["z1"])
            # Effective tool holder axial half-width = 4.0 mm
            z_gap = max(za_min - zb_max, zb_min - za_max) - 8.0

            ra_min, ra_max = min(abs(sa["x0"]), abs(sa["x1"])) * 0.5, max(abs(sa["x0"]), abs(sa["x1"])) * 0.5
            rb_min, rb_max = min(abs(sb["x0"]), abs(sb["x1"])) * 0.5, max(abs(sb["x0"]), abs(sb["x1"])) * 0.5
            # Tool radial clearance envelope = 3.0 mm
            r_gap = max(ra_min - rb_max, rb_min - ra_max) - 3.0

            if z_gap < safety_clearance_mm and r_gap < safety_clearance_mm:
                pen = round(max(safety_clearance_mm - z_gap, safety_clearance_mm - r_gap), 2)
                z_mid = round(0.5 * (max(za_min, zb_min) + min(za_max, zb_max)), 2)
                collisions.append(
                    SwissChannelCollisionEvent(
                        t_sec=round(ov_start, 2),
                        t_end_sec=round(ov_end, 2),
                        ch_a=min(sa["ch"], sb["ch"]),
                        ch_b=max(sa["ch"], sb["ch"]),
                        z_mm=z_mid,
                        clearance_mm=round(min(z_gap, r_gap), 2),
                        penetration_mm=pen,
                        op_a=f"{sa['tool']}@L{sa['line']}",
                        op_b=f"{sb['tool']}@L{sb['line']}",
                        message=(
                            f"Concurrent tool interference CH{sa['ch']}({sa['tool']}) vs CH{sb['ch']}({sb['tool']}) "
                            f"at Z={z_mid:.1f}mm (t={ov_start:.2f}..{ov_end:.2f}s)"
                        ),
                    )
                )
                if len(collisions) >= 20:
                    break
        if len(collisions) >= 20:
            break

    # --- Physical Guide-Bushing Stickout, Deflection & Collision Audit ---
    m1 = parsed_meta.get(1, {})
    zone_ranges: list[tuple[float, float]] = list(m1.get("zone_z_ranges") or [])
    if not zone_ranges:
        max_z_seen = max(0.0, float(m1.get("max_z_cut", 0.0))) if m1.get("has_cut") else float(part_length_mm)
        zone_ranges = [(0.0, max_z_seen)]

    zones: list[GuideBushingZoneTelemetry] = []
    max_obs_stickout = 0.0
    max_deflection_um = 0.0
    deflection_limit_um = 25.0
    gb_warnings: list[str] = []

    for z_idx, (zs, ze) in enumerate(zone_ranges):
        stickout = round(max(0.0, (ze - zs) if guide_bushing_enabled else ze), 2)
        defl = _estimate_cantilever_deflection_um(bar_diameter_mm, stickout, material)
        safe = (stickout <= eff_max_stickout + 0.5) and (defl <= deflection_limit_um)
        max_obs_stickout = max(max_obs_stickout, stickout)
        max_deflection_um = max(max_deflection_um, defl)
        zones.append(
            GuideBushingZoneTelemetry(
                zone_index=z_idx + 1,
                z_start_mm=round(zs, 2),
                z_end_mm=round(ze, 2),
                stickout_mm=stickout,
                estimated_deflection_um=defl,
                safe=safe,
            )
        )

    min_z_cut = float(m1.get("min_z_cut", 0.0))
    if min_z_cut > 1e8:
        min_z_cut = 0.0
    # Guide bushing face sits at Z = -guide_bushing_z_mm behind part Z0 datum
    min_bushing_clearance = round(min_z_cut + guide_bushing_z_mm, 3)
    bushing_col_risk = bool(guide_bushing_enabled and min_bushing_clearance < 0.0)
    deflection_warn = bool(max_obs_stickout > eff_max_stickout + 0.5 or max_deflection_um > deflection_limit_um)

    if bushing_col_risk:
        gb_warnings.append(
            f"Guide-bushing collision risk: CH1 cut reaches Z={min_z_cut:.2f}mm (bushing clearance {min_bushing_clearance:.2f}mm < 0)"
        )
    if deflection_warn:
        gb_warnings.append(
            f"Unsupported stickout {max_obs_stickout:.1f}mm > limit {eff_max_stickout:.1f}mm "
            f"(est. deflection {max_deflection_um:.1f} um > {deflection_limit_um:.1f} um): split into rechuck zones"
        )

    gb_audit = GuideBushingAudit(
        enabled=guide_bushing_enabled,
        bushing_z_face_mm=round(guide_bushing_z_mm, 2),
        max_stickout_mm=round(eff_max_stickout, 2),
        max_observed_stickout_mm=round(max_obs_stickout, 2),
        min_bushing_clearance_mm=min_bushing_clearance,
        max_estimated_deflection_um=round(max_deflection_um, 3),
        deflection_limit_um=deflection_limit_um,
        bushing_collision_risk=bushing_col_risk,
        deflection_warning=deflection_warn,
        auto_rechuck_split_applied=(rechuck_count_hint > 0 or int(m1.get("rechuck_shifts", 0)) > 0),
        zones=zones,
        warnings=gb_warnings,
    )

    spindle_sync_ver = bool(parsed_meta.get(1, {}).get("has_spindle_sync") and parsed_meta.get(2, {}).get("has_spindle_sync"))
    part_off_confirmed = bool(parsed_meta.get(1, {}).get("has_part_off") and part_off_end_t is not None)
    sub_clamp_before_part_off = bool(
        part_off_confirmed
        and sub_clamp_t is not None
        and part_off_start_t is not None
        and sub_clamp_t <= float(part_off_start_t) + 1e-3
    )
    ch1_sync_off_t = sync_off_t_by_ch.get(1)
    ch2_sync_off_t = sync_off_t_by_ch.get(2)
    sync_off_after_part_off = (
        part_off_confirmed
        and (ch1_sync_off_t is None or ch1_sync_off_t >= float(part_off_end_t) - 1e-3)
        and (ch2_sync_off_t is None or ch2_sync_off_t >= float(part_off_end_t) - 1e-3)
    )
    retract_after_part_off = (
        part_off_confirmed
        and (sub_retract_t is None or sub_retract_t >= float(part_off_end_t) - 1e-3)
    )
    # RE-P0-10: Verify sub-spindle collet clamp coordinate B/W/Z physically reaches the workpiece
    # AND remains continuously clamped across the entire [part_off_start_t, part_off_end_t] cut-off span.
    ch2_clamp_z = parsed_meta.get(2, {}).get("sub_clamp_z_mm")
    sub_held_during_part_off = False
    if part_off_confirmed and part_off_start_t is not None and part_off_end_t is not None and ch2_collet_events:
        prior_ev = [ev for ev in ch2_collet_events if ev[0] <= float(part_off_start_t) + 1e-3]
        unclamp_mid = any(
            (not ev[1]) and (float(part_off_start_t) - 1e-3 <= ev[0] < float(part_off_end_t) - 1e-3)
            for ev in ch2_collet_events
        )
        if prior_ev and prior_ev[-1][1] and not unclamp_mid:
            sub_held_during_part_off = True
            ch2_clamp_z = prior_ev[-1][2]
    # NEW-P0-06: Require genuine physical collet overlap onto the workpiece body [0.0, part_length_mm - min_grip_mm]
    # (minimum 2.0 mm grip length, or 20% for micro-parts < 10 mm). Clamping in air beyond the part end-face
    # (e.g. B65/B85 for L=60) MUST fail pickoff verification!
    min_grip_mm = min(2.0, max(0.5, 0.2 * float(part_length_mm)))
    max_valid_clamp_z = float(part_length_mm) - min_grip_mm
    sub_clamp_in_reach = bool(
        ch2_clamp_z is not None
        and (0.0 <= float(ch2_clamp_z) <= max_valid_clamp_z + 1e-6)
    )
    if spindle_sync_ver and parsed_meta.get(2, {}).get("has_sub_clamp"):
        if not sub_clamp_in_reach:
            actual_overlap = (
                (float(part_length_mm) - float(ch2_clamp_z)) if ch2_clamp_z is not None else float("nan")
            )
            gb_warnings.append(
                f"Sub-spindle pickoff unsafe: CH2 collet clamp at Z/B={ch2_clamp_z} mm yields "
                f"grip overlap {actual_overlap:.2f} mm (< min {min_grip_mm:.2f} mm; valid envelope "
                f"[0.0, {max_valid_clamp_z:.2f}] mm for L={part_length_mm:.1f} mm)"
            )
        if not part_off_confirmed:
            reasons = list(parsed_meta.get(1, {}).get("part_off_invalid_reasons") or [])
            suffix = f" ({'; '.join(reasons[:3])})" if reasons else ""
            gb_warnings.append(
                "Sub-spindle pickoff unsafe: CH1 has no confirmed part-off cutting move before sync release" + suffix
            )
        elif not sub_clamp_before_part_off:
            gb_warnings.append(
                f"Sub-spindle collet clamp occurs AFTER CH1 part-off starts "
                f"(sub_clamp={sub_clamp_t}, part_off_start={part_off_start_t})"
            )
        elif not sub_held_during_part_off:
            gb_warnings.append(
                "Sub-spindle pickoff unsafe: CH2 collet was unclamped (M11/M16/M111) before CH1 part-off completed"
            )
        elif not sync_off_after_part_off:
            gb_warnings.append(
                f"Sub-spindle sync-off occurs BEFORE CH1 part-off finishes "
                f"(part_off_end={part_off_end_t:.2f}s, ch1_off={ch1_sync_off_t}, ch2_off={ch2_sync_off_t})"
            )
        elif not retract_after_part_off:
            gb_warnings.append(
                f"Sub-spindle retract occurs BEFORE CH1 part-off finishes "
                f"(part_off_end={part_off_end_t:.2f}s, sub_retract={sub_retract_t})"
            )
    pickoff_ver = bool(
        spindle_sync_ver
        and parsed_meta.get(2, {}).get("has_sub_clamp")
        and sub_clamp_in_reach
        and part_off_confirmed
        and sub_clamp_before_part_off
        and sub_held_during_part_off
        and sync_off_after_part_off
        and retract_after_part_off
    )

    return SwissMultichannelSimReport(
        channels=channels,
        dialect=dialect,
        sync_marks_resolved=resolved_syncs,
        deadlock_free=len(deadlocks) == 0,
        deadlocks=deadlocks,
        collision_free=len(collisions) == 0,
        channel_collisions=collisions,
        timeline_duration_sec=round(max(t_ch.values()) if t_ch else 0.0, 2),
        spindle_sync_verified=spindle_sync_ver,
        sub_spindle_pickoff_verified=pickoff_ver,
        guide_bushing_audit=gb_audit,
        warnings=gb_warnings,
    )


__all__ = [
    "GuideBushingAudit",
    "GuideBushingZoneTelemetry",
    "HAS_RUST_LATHE_IPW",
    "SwissChannelCollisionEvent",
    "SwissDeadlockEvent",
    "SwissDialect",
    "SwissGanttSegment",
    "SwissIpwProfileSample",
    "SwissMachinePreset",
    "SwissMultichannelSimReport",
    "SwissPartSpec",
    "SwissProgramResult",
    "SwissSubSpindlePickoffState",
    "SwissSyncBarrier",
    "SwissVerificationReport",
    "get_swiss_preset",
    "list_swiss_presets",
    "plan_and_post_swiss",
    "simulate_swiss_multichannel",
]
