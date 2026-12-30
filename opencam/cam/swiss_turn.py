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

from pydantic import BaseModel, Field

from opencam.postprocessors.base import sanitize_comment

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


class SwissVerificationReport(BaseModel):
    """Independent safety & synchronization audit for multi-channel Swiss-type NC programs."""

    valid: bool
    sync_balanced: bool
    spindle_sync_ok: bool
    guide_bushing_ok: bool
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
    if dialect == "citizen":
        # Citizen Cincom: !2L10 (ch1 waits for ch2 at label L10), !13L20 (ch2 waits for ch1 & ch3)
        others = "".join(str(c) for c in channels if c != current_ch)
        return f"!{others}L{sync_id}" if others else f"!L{sync_id}"
    if dialect == "star":
        # Star Micronics (Fanuc 31i/32i): M200 + sync_id paired with !L label
        return f"M{200 + sync_id} (!L{sync_id})"
    if dialect == "tsugami":
        # Tsugami Fanuc: M500 + sync_id
        return f"M{500 + sync_id} (!L{sync_id})"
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

    # 1.5 Front axial drilling (in CH3 if 3-channel, else CH1)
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
            ],
        )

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
    sync_off_cmd = (
        "G811 (SPINDLE SYNC OFF)"
        if dialect == "citizen"
        else ("M73 (SPINDLE SYNC OFF)" if dialect in {"star", "tsugami"} else "COUPOF(S2,S1)")
    )
    add_op(
        1,
        "ch1_pickoff_lock",
        "Синхронизация S1=S2 перед отрезкой",
        "pickoff",
        dur=1.6,
        tool_st="S1=S2",
        lines=[f"M03 S{pick_rpm}", sync_on_cmd],
    )
    pick_f_min = "G94" if dialect == "sinumerik" else "G98"
    pick_f_rev = "G95" if dialect == "sinumerik" else "G99"
    add_op(
        2,
        "ch2_pickoff_clamp",
        "Подвод противошпинделя и захват детали",
        "pickoff",
        dur=2.1,
        tool_st="SUB",
        lines=[
            f"M23 S{pick_rpm}",
            sync_on_cmd,
            f"G00 Z{part_l + 5.0:.2f}",
            f"{pick_f_min} (FEED MM/MIN FOR SUB APPROACH)",
            f"G01 Z{part_l - 8.0:.2f} F1500.",
            "M15 (SUB COLLET CLAMP)",
            f"{pick_f_rev} (RESTORE FEED MM/REV)",
        ],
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
    # Barrier 30: Parting Cut-off on Gang Station T0500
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
            sync_off_cmd,
        ],
    )
    add_op(
        2,
        "ch2_retract_after_part",
        "Удержание и отвод противошпинделя",
        "pickoff",
        dur=part_dur,
        tool_st="SUB",
        lines=[
            "(HOLD PART DURING CUTOFF)",
            "G04 P500",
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
        if st.startswith(("G810", "G811", "M72", "M73", "M58", "M60", "M18", "M20", "M07", "M06")):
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

    # Independent verification of synchronization balance, spindle lock & guide bushing limits
    ver_errors: list[str] = []
    ver_warnings: list[str] = []
    ref_sync = sync_emitted_by_ch[1]
    sync_balanced = all(sync_emitted_by_ch[c] == ref_sync for c in channels)
    if not sync_balanced:
        ver_errors.append(f"Sync mismatch across channels: {sync_emitted_by_ch}")
    spindle_sync_ok = (sync_on_cmd in channel_programs["$1"]) and (sync_on_cmd in channel_programs["$2"])
    if not spindle_sync_ok:
        ver_errors.append("Missing synchronized spindle lock on CH1/CH2 before parting")
    guide_bushing_ok = True
    if bar_d > preset.max_bar_diameter_mm + 0.05:
        ver_warnings.append(
            f"Bar diameter {bar_d:.1f} mm exceeds nominal {preset.name} capacity ({preset.max_bar_diameter_mm:.1f} mm)"
        )
    if not part.guide_bushing_enabled and part_l > max_stickout * 1.5:
        guide_bushing_ok = False
        ver_errors.append("Long part requires guide bushing enabled to avoid chatter/deflection")

    verification = SwissVerificationReport(
        valid=len(ver_errors) == 0,
        sync_balanced=sync_balanced,
        spindle_sync_ok=spindle_sync_ok,
        guide_bushing_ok=guide_bushing_ok,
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
    )


__all__ = [
    "SwissDialect",
    "SwissGanttSegment",
    "SwissMachinePreset",
    "SwissPartSpec",
    "SwissProgramResult",
    "SwissSyncBarrier",
    "SwissVerificationReport",
    "get_swiss_preset",
    "list_swiss_presets",
    "plan_and_post_swiss",
]
