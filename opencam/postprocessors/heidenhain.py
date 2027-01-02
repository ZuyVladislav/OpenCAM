"""Clean-room Heidenhain TNC 640 / iTNC 530 Klartext Postprocessor."""

from __future__ import annotations

import math
from typing import Optional

from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineKind, MachineProfile

from .base import (
    PostContext,
    PostProcessor,
    PostProcessorConfig,
    normalize_surface_normal,
    register_postprocessor,
    resolve_tap_rpm,
    sanitize_comment,
    tilted_plane_zyx_angles,
)


def _fmt_hh(value: float, decimals: int = 3) -> str:
    """Format signed Klartext coordinate (e.g. +12.5, -3.2, +0)."""
    if abs(value) < 5e-5:
        return "+0"
    sign = "+" if value >= 0.0 else "-"
    s = f"{abs(value):.{decimals}f}".rstrip("0").rstrip(".")
    if not s or s == "0":
        return "+0"
    return f"{sign}{s}"


def _fmt_hh_unsigned(value: float, decimals: int = 3) -> str:
    if abs(value) < 5e-5:
        return "0"
    s = f"{abs(value):.{decimals}f}".rstrip("0").rstrip(".")
    return s or "0"


def _compute_blk_form(setup_tp: SetupToolpath) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for op in setup_tp.operations:
        for b in op.blocks:
            if b.x is not None:
                xs.append(float(b.x))
            if b.y is not None:
                ys.append(float(b.y))
            if b.z is not None:
                zs.append(float(b.z))
    if not xs:
        xs = [-50.0, 50.0]
    if not ys:
        ys = [-50.0, 50.0]
    if not zs:
        zs = [-30.0, 0.0]
    p_min = (math.floor(min(xs) - 5.0), math.floor(min(ys) - 5.0), math.floor(min(zs) - 5.0))
    p_max = (math.ceil(max(xs) + 5.0), math.ceil(max(ys) + 5.0), max(0.0, math.ceil(max(zs))))
    if p_max[0] <= p_min[0]:
        p_max = (p_min[0] + 20.0, p_max[1], p_max[2])
    if p_max[1] <= p_min[1]:
        p_max = (p_max[0], p_min[1] + 20.0, p_max[2])
    if p_max[2] <= p_min[2]:
        p_max = (p_max[0], p_max[1], p_min[2] + 10.0)
    return p_min, p_max


@register_postprocessor
class HeidenhainPostProcessor(PostProcessor):
    """Generates Heidenhain TNC 640 / iTNC 530 Klartext (.h) programs.

    Supports:
    - BEGIN PGM / END PGM ... MM with BLK FORM 0.1 / 0.2
    - TOOL CALL ... Z S... and safe M91 machine-coordinate retracts
    - Linear (L), circular center/end (CC + C DR-/DR+), and radius (CR) moves
    - 3+2 tilted working planes (PLANE SPATIAL / PLANE RESET STAY)
    - Simultaneous 5-axis RTCP (FUNCTION TCPM / FUNCTION RESET TCPM)
    - HSM look-ahead & tolerance (M120 / CYCL DEF 32)
    - Canned drilling (CYCL DEF 200) and rigid tapping (CYCL DEF 207)
    """

    key = "heidenhain"
    display_name = "Heidenhain TNC 640 / iTNC 530 Klartext (3-Axis & 5-Axis)"
    file_extension = ".h"

    @classmethod
    def default_config(cls) -> PostProcessorConfig:
        return PostProcessorConfig(
            arc_format="IJ",
            retract_mode="G53",
            use_line_numbers=True,
            hsm_smoothing_enabled=True,
        )

    def post_process(
        self,
        setup_tp: SetupToolpath,
        machine: MachineProfile,
        wcs_code: str = "G54",
        config: Optional[PostProcessorConfig] = None,
    ) -> str:
        cfg = config or PostProcessorConfig()
        ctx = PostContext(machine=machine, wcs_code=wcs_code, config=cfg)
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        pgm_name = f"P{setup_tp.program_number:04d}"

        p_min, p_max = _compute_blk_form(setup_tp)
        ctx.lines.append(f"BEGIN PGM {pgm_name} MM")
        ctx.lines.append(f"; {sanitize_comment(setup_tp.setup_name)}")
        for hdr in cfg.program_header_lines:
            ctx.lines.append(f"; {sanitize_comment(hdr)}")
        ctx.lines.append(f"BLK FORM 0.1 Z X{_fmt_hh(p_min[0])} Y{_fmt_hh(p_min[1])} Z{_fmt_hh(p_min[2])}")
        ctx.lines.append(f"BLK FORM 0.2 X{_fmt_hh(p_max[0])} Y{_fmt_hh(p_max[1])} Z{_fmt_hh(p_max[2])}")

        first_tool = True
        pending_rpm = 2000
        # Look ahead for first spindle speed to populate TOOL CALL cleanly
        for op in setup_tp.operations:
            for b in op.blocks:
                if b.motion == MotionType.SPINDLE and b.spindle_speed:
                    pending_rpm = max(1, int(round(b.spindle_speed)))
                    break
            else:
                continue
            break

        cur_feed_mm_min = 250.0
        for op in setup_tp.operations:
            blocks = op.blocks
            for idx, b in enumerate(blocks):
                if b.motion == MotionType.TOOL_CHANGE:
                    # Peek upcoming spindle speed for TOOL CALL S...
                    call_rpm = pending_rpm
                    for nxt in blocks[idx + 1 : idx + 6]:
                        if nxt.motion == MotionType.SPINDLE and nxt.spindle_speed:
                            call_rpm = max(1, int(round(nxt.spindle_speed)))
                            break
                    cur_feed_mm_min = self._emit_block(
                        ctx,
                        b,
                        is_mill=is_mill,
                        is_first_tool=first_tool,
                        tool_rpm=call_rpm,
                        cur_feed=cur_feed_mm_min,
                    )
                    first_tool = False
                else:
                    cur_feed_mm_min = self._emit_block(
                        ctx,
                        b,
                        is_mill=is_mill,
                        is_first_tool=first_tool,
                        tool_rpm=pending_rpm,
                        cur_feed=cur_feed_mm_min,
                    )

            if ctx.tnrc_active or ctx.comp_3d_active:
                ctx.lines.append("L R0 FMAX")
                ctx.tnrc_active = False
                ctx.comp_3d_active = False
            if ctx.rtcp_active:
                ctx.lines.append("FUNCTION RESET TCPM")
                ctx.rtcp_active = False
            if ctx.tilted_plane_active:
                ctx.lines.append("PLANE RESET STAY")
                ctx.lines.append("CYCL DEF 7.0 DATUM SHIFT")
                ctx.lines.append("CYCL DEF 7.1 X+0")
                ctx.lines.append("CYCL DEF 7.2 Y+0")
                ctx.lines.append("CYCL DEF 7.3 Z+0")
                ctx.tilted_plane_active = False
            if ctx.smoothing_active:
                ctx.lines.append("CYCL DEF 32.0 TOLERANCE")
                ctx.lines.append("CYCL DEF 32.1")
                ctx.lines.append("M121")
                ctx.smoothing_active = False
            if ctx.polar_active:
                ctx.polar_active = False

        if ctx.coolant_on:
            ctx.lines.append("M9")
            ctx.coolant_on = False
        if ctx.spindle_on or ctx.live_spindle_on:
            ctx.lines.append("M5")
            ctx.spindle_on = False
            ctx.live_spindle_on = False

        ctx.lines.append("L Z+0 R0 FMAX M91")
        ctx.lines.append("L X+0 Y+0 R0 FMAX M91")
        for ftr in cfg.program_footer_lines:
            ctx.lines.append(f"; {sanitize_comment(ftr)}")
        ctx.lines.append("M30")
        ctx.lines.append(f"END PGM {pgm_name} MM")

        numbered = [f"{i} {line}" for i, line in enumerate(ctx.lines)]
        return "\n".join(numbered) + "\n"

    def _emit_block(
        self,
        ctx: PostContext,
        b: ToolpathBlock,
        is_mill: bool,
        is_first_tool: bool,
        tool_rpm: int,
        cur_feed: float,
    ) -> float:
        m = b.motion
        if m == MotionType.COMMENT and b.comment:
            ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            return cur_feed

        if m == MotionType.WORK_OFFSET and b.wcs_code:
            raw_wcs = b.wcs_code.strip().upper()
            ctx.wcs_code = raw_wcs
            preset_num = 1
            if raw_wcs.startswith("G54.1"):
                parts = raw_wcs.split("P")
                p_idx = int(parts[1].strip()) if len(parts) > 1 and parts[1].strip().isdigit() else 1
                preset_num = 6 + p_idx
            elif raw_wcs.startswith("G") and raw_wcs[1:].isdigit():
                g_num = int(raw_wcs[1:])
                if 54 <= g_num <= 59:
                    preset_num = g_num - 53
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            ctx.lines.append("CYCL DEF 247 DATUM SETTING ~")
            ctx.lines.append(f"  Q339=+{preset_num} ; DATUM NUMBER ({raw_wcs})")
            ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.TOOL_CHANGE:
            if b.wcs_code:
                ctx.wcs_code = b.wcs_code.strip().upper()
            if not is_first_tool:
                if ctx.tnrc_active or ctx.comp_3d_active:
                    ctx.lines.append("L R0 FMAX")
                    ctx.tnrc_active = False
                    ctx.comp_3d_active = False
                if ctx.coolant_on:
                    ctx.lines.append("M9")
                    ctx.coolant_on = False
                if ctx.spindle_on or ctx.live_spindle_on:
                    ctx.lines.append("M5")
                    ctx.spindle_on = False
                    ctx.live_spindle_on = False
                ctx.lines.append("L Z+0 R0 FMAX M91")
                if ctx.config.emit_optional_stop_m01:
                    ctx.lines.append("STOP M0")
            else:
                ctx.lines.append("L Z+0 R0 FMAX M91")
            tnum = b.tool_number or 1
            eff_rpm = max(1, tool_rpm)
            ctx.lines.append(f"TOOL CALL {tnum} Z S{eff_rpm}")
            ctx.spindle_rpm = float(eff_rpm)
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.SPINDLE:
            if b.spindle_mode in {SpindleMode.RPM, SpindleMode.LIVE, SpindleMode.CSS}:
                mcode = "M3" if (b.spindle_dir or "CW") == "CW" else "M4"
                ctx.lines.append(mcode)
                if b.spindle_mode == SpindleMode.LIVE:
                    ctx.live_spindle_on = True
                else:
                    ctx.spindle_on = True
            elif b.spindle_mode == SpindleMode.STOP:
                ctx.lines.append("M5")
                ctx.spindle_on = False
                ctx.live_spindle_on = False
            return cur_feed

        if m == MotionType.RTCP_ON:
            if not ctx.rtcp_active:
                ctx.lines.append("FUNCTION TCPM F TCP AXIS POS PATHCTRL AXIS")
                ctx.rtcp_active = True
                ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.RTCP_OFF:
            if ctx.rtcp_active:
                ctx.lines.append("FUNCTION RESET TCPM")
                ctx.rtcp_active = False
                ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.TILTED_PLANE_ON:
            ox = float(b.x) if b.x is not None else 0.0
            oy = float(b.y) if b.y is not None else 0.0
            oz = float(b.z) if b.z is not None else 0.0
            if abs(ox) > 1e-4 or abs(oy) > 1e-4 or abs(oz) > 1e-4:
                ctx.lines.append("CYCL DEF 7.0 DATUM SHIFT")
                ctx.lines.append(f"CYCL DEF 7.1 X{_fmt_hh(ox)}")
                ctx.lines.append(f"CYCL DEF 7.2 Y{_fmt_hh(oy)}")
                ctx.lines.append(f"CYCL DEF 7.3 Z{_fmt_hh(oz)}")
            rz, ry, rx = tilted_plane_zyx_angles(b.tool_axis, b.a, b.b, b.c, ctx.machine.five_axis_kinematics)
            ctx.lines.append(
                f"PLANE SPATIAL SPA{_fmt_hh(rx)} SPB{_fmt_hh(ry)} SPC{_fmt_hh(rz)} TURN FMAX SEQ- TABLE ROT"
            )
            ctx.tilted_plane_active = True
            ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.TILTED_PLANE_OFF:
            if ctx.tilted_plane_active:
                ctx.lines.append("PLANE RESET STAY")
                ctx.lines.append("CYCL DEF 7.0 DATUM SHIFT")
                ctx.lines.append("CYCL DEF 7.1 X+0")
                ctx.lines.append("CYCL DEF 7.2 Y+0")
                ctx.lines.append("CYCL DEF 7.3 Z+0")
                ctx.tilted_plane_active = False
                ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.SMOOTHING_ON:
            if ctx.config.hsm_smoothing_enabled and not ctx.smoothing_active:
                tol = b.smoothing_tolerance if b.smoothing_tolerance is not None else ctx.config.hsm_tolerance_mm
                mode = b.smoothing_mode or ctx.config.hsm_mode
                hsc_mode = {"rough": 0, "semi": 1, "finish": 1}.get(mode, 1)
                ctx.lines.append("M120 LA10")
                ctx.lines.append("CYCL DEF 32.0 TOLERANCE")
                ctx.lines.append(f"CYCL DEF 32.1 T{_fmt_hh_unsigned(tol, 4)}")
                ctx.lines.append(f"CYCL DEF 32.2 HSC-MODE:{hsc_mode} TA0.1")
                ctx.smoothing_active = True
            return cur_feed

        if m == MotionType.SMOOTHING_OFF:
            if ctx.smoothing_active:
                ctx.lines.append("CYCL DEF 32.0 TOLERANCE")
                ctx.lines.append("CYCL DEF 32.1")
                ctx.lines.append("M121")
                ctx.smoothing_active = False
            return cur_feed

        if m == MotionType.POLAR_ON:
            ctx.polar_active = True
            ctx.lines.append("; Polar interpolation mapped to XY plane")
            return cur_feed

        if m == MotionType.POLAR_OFF:
            ctx.polar_active = False
            return cur_feed

        if m == MotionType.C_INDEX:
            if b.c is not None:
                ctx.lines.append(f"L C{_fmt_hh(b.c)} R0 FMAX")
                ctx.modal_c = b.c
            return cur_feed

        if m == MotionType.DRILL_CYCLE and b.drill_cycle:
            dc = b.drill_cycle
            f_mm_min = max(10.0, dc.feed if (is_mill or dc.feed >= 5.0) else dc.feed * max(tool_rpm, 200))
            depth = -abs(dc.z_bottom)
            peck = abs(dc.peck_q) if dc.retract_mode == "chip_breaking" else abs(dc.z_bottom)
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                ctx.lines.append("M8")
                ctx.coolant_on = True
            ctx.lines.append("CYCL DEF 200 DRILLING ~")
            ctx.lines.append(f"  Q200={_fmt_hh_unsigned(max(0.5, dc.r_plane))} ;SET-UP CLEARANCE ~")
            ctx.lines.append(f"  Q201={_fmt_hh(depth)} ;DEPTH ~")
            ctx.lines.append(f"  Q206={_fmt_hh_unsigned(f_mm_min, 1)} ;FEED RATE FOR PLNGNG ~")
            ctx.lines.append(f"  Q202={_fmt_hh_unsigned(max(0.5, peck))} ;PLUNGING DEPTH ~")
            ctx.lines.append("  Q210=+0 ;DWELL TIME AT TOP ~")
            ctx.lines.append("  Q203=+0 ;SURFACE COORDINATE ~")
            ctx.lines.append(f"  Q204={_fmt_hh_unsigned(max(2.0, dc.r_plane + 10.0))} ;2ND SET-UP CLEARANCE ~")
            ctx.lines.append("  Q211=+0 ;DWELL TIME AT DEPTH")
            if b.x is not None or b.y is not None:
                pos_parts = ["L"]
                if b.x is not None:
                    pos_parts.append(f"X{_fmt_hh(b.x)}")
                if b.y is not None:
                    pos_parts.append(f"Y{_fmt_hh(b.y)}")
                pos_parts.extend(["R0", "FMAX"])
                ctx.lines.append(" ".join(pos_parts))
            ctx.lines.append("CYCL CALL")
            ctx.reset_motion_modals()
            return f_mm_min

        if m == MotionType.TAP_CYCLE and b.tap_cycle:
            tc = b.tap_cycle
            eff_tap_rpm = resolve_tap_rpm(tc.rpm, ctx)
            if int(round(ctx.spindle_rpm or 0.0)) != eff_tap_rpm:
                ctx.lines.append(f"TOOL CALL Z S{eff_tap_rpm}")
                ctx.spindle_rpm = float(eff_tap_rpm)
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                ctx.lines.append("M8")
                ctx.coolant_on = True
            depth = -abs(tc.z_bottom)
            ctx.lines.append("CYCL DEF 207 RIGID TAPPING NEW ~")
            ctx.lines.append(f"  Q200={_fmt_hh_unsigned(max(1.0, tc.r_plane))} ;SET-UP CLEARANCE ~")
            ctx.lines.append(f"  Q201={_fmt_hh(depth)} ;DEPTH OF THREAD ~")
            ctx.lines.append(f"  Q239={_fmt_hh(tc.pitch if tc.right_hand else -tc.pitch)} ;PITCH ~")
            ctx.lines.append("  Q203=+0 ;SURFACE COORDINATE ~")
            ctx.lines.append(f"  Q204={_fmt_hh_unsigned(max(5.0, tc.r_plane + 10.0))} ;2ND SET-UP CLEARANCE")
            if b.x is not None or b.y is not None:
                pos_parts = ["L"]
                if b.x is not None:
                    pos_parts.append(f"X{_fmt_hh(b.x)}")
                if b.y is not None:
                    pos_parts.append(f"Y{_fmt_hh(b.y)}")
                pos_parts.extend(["R0", "FMAX"])
                ctx.lines.append(" ".join(pos_parts))
            ctx.lines.append("CYCL CALL")
            ctx.reset_motion_modals()
            return cur_feed

        if m == MotionType.ROUGH_CYCLE and b.rough_cycle:
            rc = b.rough_cycle
            f_val = max(10.0, rc.feed if (is_mill or rc.feed >= 5.0) else rc.feed * max(tool_rpm, 200))
            ctx.lines.append("; Expanded rough contour passes")
            for pr, pz in rc.profile_points:
                ctx.lines.append(f"L X{_fmt_hh(pr)} Z{_fmt_hh(pz)} R0 F{_fmt_hh_unsigned(f_val, 1)}")
            ctx.reset_motion_modals()
            return f_val

        if m not in {
            MotionType.RAPID,
            MotionType.LINEAR,
            MotionType.ARC_CW,
            MotionType.ARC_CCW,
            MotionType.THREAD_PASS,
        }:
            return cur_feed

        if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
            ctx.lines.append("M8")
            ctx.coolant_on = True
        elif b.coolant == CoolantMode.OFF and ctx.coolant_on:
            ctx.lines.append("M9")
            ctx.coolant_on = False

        comp3d_norm = normalize_surface_normal(b.surface_normal)
        if b.surface_normal is not None and comp3d_norm is None and (b.comp_3d_mode in ("left", "right") or ctx.comp_3d_active):
            raise ValueError("3D cutter radius compensation surface_normal must be a non-zero finite vector")
        comp_word = ""
        use_ln_3d = False
        if b.comp_3d_mode in ("left", "right"):
            ctx.comp_3d_active = True
            ctx.comp_3d_side = b.comp_3d_mode
            ctx.tnrc_active = True
            if comp3d_norm is None:
                comp3d_norm = (0.0, 0.0, 1.0)
            use_ln_3d = True
            comp_word = "RL" if b.comp_3d_mode == "left" else "RR"
        elif b.comp_3d_mode == "off":
            comp_word = "R0"
            ctx.comp_3d_active = False
            ctx.tnrc_active = False
        elif ctx.comp_3d_active and m == MotionType.LINEAR and comp3d_norm is not None:
            use_ln_3d = True
            comp_word = "RL" if ctx.comp_3d_side == "left" else "RR"
        elif b.comp_mode == "left":
            comp_word = "RL"
            ctx.tnrc_active = True
        elif b.comp_mode == "right":
            comp_word = "RR"
            ctx.tnrc_active = True
        elif b.comp_mode == "off":
            comp_word = "R0"
            ctx.tnrc_active = False
            ctx.comp_3d_active = False

        feed_val = cur_feed
        if b.feed is not None and m != MotionType.RAPID:
            if b.feed_mode == "G93":
                # Klartext has no G93; convert inverse-time F (1/min) to equivalent linear mm/min = dist * F
                px = ctx.modal_x if ctx.modal_x is not None else 0.0
                py = ctx.modal_y if ctx.modal_y is not None else 0.0
                pz = ctx.modal_z if ctx.modal_z is not None else 0.0
                nx = b.x if b.x is not None else px
                ny = (b.c if (ctx.polar_active and b.c is not None) else b.y)
                ny_f = ny if ny is not None else py
                nz = b.z if b.z is not None else pz
                dist_3d = math.sqrt((nx - px) ** 2 + (ny_f - py) ** 2 + (nz - pz) ** 2)
                if dist_3d > 1e-4 and float(b.feed) > 0.0:
                    feed_val = max(20.0, min(30000.0, dist_3d * float(b.feed)))
                else:
                    feed_val = max(50.0, cur_feed)
            elif is_mill or b.live_tool or b.is_polar_coords or b.feed >= 5.0:
                feed_val = max(1.0, float(b.feed))
            else:
                feed_val = max(1.0, float(b.feed) * max(tool_rpm, 200))

        # Arc handling (CC+C for IJ centers or CR for radius format)
        if m in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            dr = "DR-" if m == MotionType.ARC_CW else "DR+"
            tx = b.x if b.x is not None else (ctx.modal_x or 0.0)
            ty = (b.y if b.y is not None else (b.c if (ctx.polar_active and b.c is not None) else (ctx.modal_y or 0.0)))
            tz = b.z if b.z is not None else (ctx.modal_z or 0.0)
            has_helical_z = b.z is not None and (ctx.modal_z is None or abs(tz - ctx.modal_z) > 1e-4)
            if ctx.config.arc_format == "IJ" and (b.i is not None or b.j is not None):
                cx = (ctx.modal_x or 0.0) + (b.i or 0.0)
                cy = (ctx.modal_y or 0.0) + (b.j or 0.0)
                ctx.lines.append(f"CC X{_fmt_hh(cx)} Y{_fmt_hh(cy)}")
                parts = ["C", f"X{_fmt_hh(tx)}", f"Y{_fmt_hh(ty)}"]
                if has_helical_z:
                    parts.append(f"Z{_fmt_hh(tz)}")
                parts.append(dr)
            elif b.r is not None:
                parts = ["CR", f"X{_fmt_hh(tx)}"]
                if b.y is not None or ctx.polar_active:
                    parts.append(f"Y{_fmt_hh(ty)}")
                    if has_helical_z:
                        parts.append(f"Z{_fmt_hh(tz)}")
                else:
                    parts.append(f"Z{_fmt_hh(tz)}")
                parts.append(f"R{_fmt_hh(abs(b.r))}")
                parts.append(dr)
            else:
                cx = (ctx.modal_x or 0.0) + (b.i or 0.0)
                cy = (ctx.modal_y or 0.0) + (b.j or 0.0)
                ctx.lines.append(f"CC X{_fmt_hh(cx)} Y{_fmt_hh(cy)}")
                parts = ["C", f"X{_fmt_hh(tx)}", f"Y{_fmt_hh(ty)}"]
                if has_helical_z:
                    parts.append(f"Z{_fmt_hh(tz)}")
                parts.append(dr)

            if comp_word:
                parts.append(comp_word)
            parts.append(f"F{_fmt_hh_unsigned(feed_val, 1)}")
            ctx.lines.append(" ".join(parts))
            ctx.modal_x = tx
            ctx.modal_y = ty
            ctx.modal_z = tz
            return feed_val

        # Linear / Rapid moves
        coords: list[str] = []
        if b.x is not None:
            coords.append(f"X{_fmt_hh(b.x)}")
            ctx.modal_x = b.x
        y_val = b.c if (ctx.polar_active and b.c is not None) else b.y
        if y_val is not None:
            coords.append(f"Y{_fmt_hh(y_val)}")
            ctx.modal_y = y_val
        if b.z is not None:
            coords.append(f"Z{_fmt_hh(b.z)}")
            ctx.modal_z = b.z
        if b.a is not None:
            coords.append(f"A{_fmt_hh(b.a)}")
            ctx.modal_a = b.a
        if b.b is not None:
            coords.append(f"B{_fmt_hh(b.b)}")
            ctx.modal_b = b.b
        if b.c is not None and not ctx.polar_active:
            coords.append(f"C{_fmt_hh(b.c)}")
            ctx.modal_c = b.c

        if not coords and not comp_word and not use_ln_3d:
            return cur_feed

        if use_ln_3d and m == MotionType.LINEAR and comp3d_norm is not None:
            ln_side = comp_word if comp_word in ("RL", "RR") else ("RR" if ctx.comp_3d_side == "right" else "RL")
            parts = [
                "LN",
                *coords,
                f"NX{_fmt_hh(comp3d_norm[0], 4)}",
                f"NY{_fmt_hh(comp3d_norm[1], 4)}",
                f"NZ{_fmt_hh(comp3d_norm[2], 4)}",
                ln_side,
                f"F{_fmt_hh_unsigned(feed_val, 1)}",
            ]
            ctx.lines.append(" ".join(parts))
            return feed_val

        parts = ["L", *coords]
        if comp_word:
            parts.append(comp_word)
        if m == MotionType.RAPID:
            if not comp_word:
                parts.append("R0")
            parts.append("FMAX")
        else:
            parts.append(f"F{_fmt_hh_unsigned(feed_val, 1)}")
        ctx.lines.append(" ".join(parts))
        return feed_val
