"""Clean-room Balt-System NC-210 / NC-310 Turn-Mill & 3-Axis Milling Postprocessor.

Implemented strictly from public ISO 6983 / GOST 20999-83 conventions and open
Balt-System NC-210 / NC-310 programmer manual syntax:
- Metric units: G71 (mm) — matching Balt-System / Sinumerik convention
- Workpiece offsets: G54..G59 with documented (UAO,n) operator comments
- Feed modes: G94 (mm/min) / G95 (mm/rev)
- Spindle modes: G96 CSS (with G92 S<max_rpm> clamp) / G97 RPM
- Tool calls: T<nn>.<oo> M06 (Balt-System dotted corrector syntax)
- Comments: semicolon ';' (standard ISO/NC-210/NC-310 format)
- Safe retracts: separate-axis G53 G00 moves (no lathe dogleg)
- Canned cycles: G81 / G83 / G84 / G80, explicit G33 threading passes
- Dwell: G04 F<seconds>
"""

from __future__ import annotations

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
    apply_line_numbers,
    compute_tap_feed,
    fmt_num,
    register_postprocessor,
    resolve_tap_rpm,
    restore_g94_if_g93,
    sanitize_comment,
    sync_mill_feed_mode,
    tilted_plane_euler_zxz,
)

_WCS_TO_UAO: dict[str, int] = {
    "G54": 1,
    "G55": 2,
    "G56": 3,
    "G57": 4,
    "G58": 5,
    "G59": 6,
}


def _uao_comment(wcs_code: str) -> str:
    norm = " ".join(wcs_code.strip().upper().split())
    idx = _WCS_TO_UAO.get(norm)
    if idx is not None:
        return f"; Balt-System (UAO,{idx}) -> {norm}"
    return f"; WCS {norm}"


def _format_nc_tool(tnum: int, toff: int) -> str:
    return f"T{int(tnum):02d}.{int(toff):02d}"


@register_postprocessor
class BaltSystemPostProcessor(PostProcessor):
    """Generates Balt-System NC-210 (lathe/turn-mill) and NC-310 (3-axis mill) ISO programs."""

    key = "baltsystem"
    display_name = "Balt-System NC-210 / NC-310 (Turn-Mill & 3-Axis Mill)"
    file_extension = ".nc"

    @classmethod
    def default_config(cls) -> PostProcessorConfig:
        return PostProcessorConfig(
            arc_format="IJ",
            retract_mode="G53",
            use_line_numbers=True,
            line_number_start=10,
            line_number_step=10,
            hsm_smoothing_enabled=False,
            emit_optional_stop_m01=True,
        )

    def post_process(
        self,
        setup_tp: SetupToolpath,
        machine: MachineProfile,
        wcs_code: str = "G54",
        config: Optional[PostProcessorConfig] = None,
    ) -> str:
        cfg = config or self.default_config()
        ctx = PostContext(machine=machine, wcs_code=wcs_code.strip().upper(), config=cfg)
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        diam_mult = 2.0 if machine.diameter_programming else 1.0
        ctrl_tag = "NC-310" if is_mill else "NC-210"

        ctx.lines.append(f"; Balt-System {ctrl_tag} - P{setup_tp.program_number:04d}")
        ctx.lines.append(f"; {sanitize_comment(setup_tp.setup_name)}")
        for hdr in cfg.program_header_lines:
            ctx.lines.append(hdr)
        ctx.lines.append(_uao_comment(ctx.wcs_code))

        # G71 selects metric units (mm) on Balt-System NC-210 / NC-310
        if is_mill:
            ctx.lines.append(f"G17 G71 G40 G80 G90 G94 {ctx.wcs_code}")
        else:
            ctx.lines.append(f"G18 G71 G40 G80 G90 G95 {ctx.wcs_code}")

        first_tool = True
        for op in setup_tp.operations:
            for b in op.blocks:
                self._emit_block(
                    ctx,
                    b,
                    is_mill=is_mill,
                    diam_mult=diam_mult,
                    is_first_tool=first_tool,
                )
                if b.motion == MotionType.TOOL_CHANGE:
                    first_tool = False
            if ctx.tnrc_active:
                ctx.lines.append("G40")
                ctx.tnrc_active = False
            restore_g94_if_g93(ctx)
            if ctx.polar_active:
                ctx.lines.append("G13.1")
                if not is_mill:
                    ctx.lines.append("G18")
                ctx.polar_active = False
            if ctx.rtcp_active:
                ctx.lines.append("G49")
                ctx.rtcp_active = False
            if ctx.tilted_plane_active:
                ctx.lines.append("G69")
                ctx.tilted_plane_active = False

        if ctx.coolant_on:
            ctx.lines.append("M09")
            ctx.coolant_on = False
        if ctx.live_spindle_on:
            ctx.lines.append("M05")
            ctx.live_spindle_on = False
        if ctx.spindle_on:
            ctx.lines.append("M05")
            ctx.spindle_on = False

        # Safe separate-axis retract (avoid dogleg on lathes)
        if is_mill:
            ctx.lines.append("G53 G00 Z0.")
            ctx.lines.append("G53 G00 X0. Y0.")
        else:
            ctx.lines.append("G53 G00 X0.")
            ctx.lines.append("G53 G00 Z0.")

        for ftr in cfg.program_footer_lines:
            ctx.lines.append(ftr)
        ctx.lines.append("M30")
        return "\n".join(apply_line_numbers(ctx.lines, cfg)) + "\n"

    def _emit_block(
        self,
        ctx: PostContext,
        b: ToolpathBlock,
        is_mill: bool,
        diam_mult: float,
        is_first_tool: bool,
    ) -> None:
        m = b.motion

        if m == MotionType.COMMENT and b.comment:
            ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            return

        if m == MotionType.WORK_OFFSET and b.wcs_code:
            wcs = b.wcs_code.strip().upper()
            ctx.wcs_code = wcs
            ctx.lines.append(_uao_comment(wcs))
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            ctx.lines.append(f"G90 {wcs}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TOOL_CHANGE:
            if b.wcs_code:
                ctx.wcs_code = b.wcs_code.strip().upper()
            if not is_first_tool:
                if ctx.tnrc_active:
                    ctx.lines.append("G40")
                    ctx.tnrc_active = False
                restore_g94_if_g93(ctx)
                if ctx.coolant_on:
                    ctx.lines.append("M09")
                    ctx.coolant_on = False
                if ctx.live_spindle_on:
                    ctx.lines.append("M05")
                    ctx.live_spindle_on = False
                if b.live_tool and ctx.spindle_on:
                    ctx.lines.append("M05")
                    ctx.spindle_on = False
                if ctx.config.emit_optional_stop_m01:
                    ctx.lines.append("M01")

            tnum = b.tool_number or 1
            toff = b.tool_offset or tnum
            if is_mill:
                ctx.lines.append("G53 G00 Z0.")
            else:
                ctx.lines.append("G53 G00 X0.")
                ctx.lines.append("G53 G00 Z0.")
            ctx.lines.append(f"{_format_nc_tool(tnum, toff)} M06")
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            if b.feed_mode == "G98":
                ctx.lines.append("G94")
            elif b.feed_mode == "G99":
                ctx.lines.append("G95")
            ctx.reset_motion_modals()
            return

        if m == MotionType.SPINDLE:
            mcode = "M03" if (b.spindle_dir or "CW") == "CW" else "M04"
            if b.spindle_mode == SpindleMode.STOP:
                ctx.lines.append("M05")
                ctx.spindle_on = False
                ctx.live_spindle_on = False
                ctx.spindle_rpm = 0.0
            elif b.spindle_mode == SpindleMode.CSS:
                if b.max_rpm:
                    ctx.lines.append(f"G92 S{int(b.max_rpm)}")
                ctx.lines.append(f"G96 S{int(round(b.spindle_speed or 180))} {mcode}")
                ctx.spindle_on = True
            elif b.spindle_mode == SpindleMode.LIVE and not is_mill:
                rpm_val = int(round(b.spindle_speed or 2500))
                ctx.lines.append(f"G97 S{rpm_val} {mcode}")
                ctx.live_spindle_on = True
                ctx.spindle_rpm = float(rpm_val)
            elif b.spindle_mode == SpindleMode.RPM or (b.spindle_mode == SpindleMode.LIVE and is_mill):
                rpm_val = int(round(b.spindle_speed or 1000))
                ctx.lines.append(f"G97 S{rpm_val} {mcode}")
                ctx.spindle_on = True
                ctx.spindle_rpm = float(rpm_val)
            return

        if m == MotionType.COOLANT:
            if b.coolant in {CoolantMode.FLOOD, CoolantMode.MIST}:
                ctx.lines.append("M08")
                ctx.coolant_on = True
            else:
                if ctx.coolant_on:
                    ctx.lines.append("M09")
                    ctx.coolant_on = False
            return

        if m == MotionType.DWELL:
            dw_s = float(b.feed) if (b.feed is not None and b.feed > 0.0) else 0.5
            # Balt-System NC-210 / NC-310 dwell uses F in seconds
            ctx.lines.append(f"G04 F{fmt_num(dw_s, 2)}")
            return

        if m == MotionType.POLAR_ON:
            if not ctx.polar_active:
                ctx.lines.append("G17")
                ctx.lines.append("G12.1")
                ctx.polar_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.POLAR_OFF:
            if ctx.tnrc_active:
                ctx.lines.append("G40")
                ctx.tnrc_active = False
            restore_g94_if_g93(ctx)
            if ctx.polar_active:
                ctx.lines.append("G13.1")
                if not is_mill:
                    ctx.lines.append("G18")
                ctx.polar_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.RTCP_ON:
            if not ctx.rtcp_active:
                ctx.lines.append("G43.4")
                ctx.rtcp_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.RTCP_OFF:
            if ctx.rtcp_active:
                ctx.lines.append("G49")
                ctx.rtcp_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.TILTED_PLANE_ON:
            ox = b.x if b.x is not None else 0.0
            oy = b.y if b.y is not None else 0.0
            oz = b.z if b.z is not None else 0.0
            ia, jb, kc = tilted_plane_euler_zxz(b.tool_axis, b.a, b.b, b.c, ctx.machine.five_axis_kinematics)
            if not is_mill:
                ctx.lines.append("G17")
            ctx.lines.append(
                f"G68.2 X{fmt_num(ox)} Y{fmt_num(oy)} Z{fmt_num(oz)} I{fmt_num(ia)} J{fmt_num(jb)} K{fmt_num(kc)}"
            )
            ctx.lines.append("G53.1")
            ctx.tilted_plane_active = True
            ctx.reset_motion_modals()
            return

        if m == MotionType.TILTED_PLANE_OFF:
            if ctx.tilted_plane_active:
                ctx.lines.append("G69")
                if not is_mill:
                    ctx.lines.append("G18")
                ctx.tilted_plane_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.C_INDEX and b.c is not None:
            ctx.lines.append(f"G00 C{fmt_num(b.c, 3)}")
            ctx.modal_c = b.c
            return

        if m == MotionType.ROUGH_CYCLE and b.rough_cycle is not None:
            rc = b.rough_cycle
            pts = rc.profile_points
            if not pts:
                return
            # Safe explicit layer roughing passes compatible with every NC-210 firmware revision
            max_r = max(r for r, _ in pts)
            min_r = min(r for r, _ in pts)
            z_start = max(z for _, z in pts)
            doc = max(0.2, float(rc.depth_of_cut))
            ret = max(0.2, float(rc.retract))
            allow_x = max(0.0, float(rc.allowance_x))
            cur_r = max_r - doc
            ctx.lines.append("; Rough turning passes (explicit NC-210)")
            while cur_r >= min_r + allow_x - 1e-6:
                target_r = max(cur_r, min_r + allow_x)
                # Find furthest Z still outside target_r along monotonic shaft profile
                z_end = z_start
                for pr, pz in pts:
                    if pr + allow_x >= target_r:
                        z_end = min(z_end, pz)
                if z_end < z_start - 1e-4:
                    x_cmd = target_r * diam_mult
                    ctx.lines.append(f"G00 X{fmt_num(x_cmd)} Z{fmt_num(z_start + 1.5)}")
                    ctx.lines.append(f"G01 Z{fmt_num(z_end)} F{fmt_num(rc.feed, 3)}")
                    ctx.lines.append(f"G00 X{fmt_num((target_r + ret) * diam_mult)}")
                cur_r -= doc
            ctx.reset_motion_modals()
            return

        if m == MotionType.THREAD_PASS:
            if b.thread_cycle is not None:
                tc = b.thread_cycle
                ctx.lines.append(f"; Thread M pitch={fmt_num(tc.pitch, 3)} mm (G33)")
                n_passes = max(2, int(round(tc.depth / max(tc.first_cut * 0.55, 0.05))))
                for i in range(1, n_passes + 1):
                    frac = (i / n_passes) ** 0.5
                    r_pass = (tc.major_diameter / 2.0) - frac * tc.depth
                    ctx.lines.append(f"G00 X{fmt_num(r_pass * diam_mult)} Z{fmt_num(tc.z_start)}")
                    ctx.lines.append(f"G33 Z{fmt_num(tc.z_end)} K{fmt_num(tc.pitch, 3)}")
                    ctx.lines.append(f"G00 X{fmt_num((tc.major_diameter / 2.0 + 2.0) * diam_mult)}")
                for _ in range(max(0, tc.spring_passes)):
                    r_pass = tc.minor_diameter / 2.0
                    ctx.lines.append(f"G00 X{fmt_num(r_pass * diam_mult)} Z{fmt_num(tc.z_start)}")
                    ctx.lines.append(f"G33 Z{fmt_num(tc.z_end)} K{fmt_num(tc.pitch, 3)}")
                    ctx.lines.append(f"G00 X{fmt_num((tc.major_diameter / 2.0 + 2.0) * diam_mult)}")
                ctx.reset_motion_modals()
                return
            if b.z is not None:
                parts = ["G33"]
                if b.x is not None:
                    parts.append(f"X{fmt_num(b.x * diam_mult)}")
                parts.append(f"Z{fmt_num(b.z)}")
                if b.feed is not None:
                    parts.append(f"K{fmt_num(b.feed, 3)}")
                ctx.lines.append(" ".join(parts))
                ctx.reset_motion_modals()
                return

        if m == MotionType.DRILL_CYCLE and b.drill_cycle is not None:
            restore_g94_if_g93(ctx)
            dc = b.drill_cycle
            g_cyc = "G83" if (dc.retract_mode == "chip_breaking" and dc.peck_q > 0.0) else "G81"
            parts = [g_cyc]
            if b.x is not None:
                x_out = b.x if (is_mill or ctx.polar_active) else b.x * diam_mult
                parts.append(f"X{fmt_num(x_out)}")
            if b.y is not None:
                parts.append(f"Y{fmt_num(b.y)}")
            parts.append(f"Z{fmt_num(dc.z_bottom)}")
            parts.append(f"R{fmt_num(dc.r_plane)}")
            if g_cyc == "G83":
                parts.append(f"Q{fmt_num(dc.peck_q)}")
            parts.append(f"F{fmt_num(dc.feed, 3)}")
            ctx.lines.append(" ".join(parts))
            ctx.lines.append("G80")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TAP_CYCLE and b.tap_cycle is not None:
            restore_g94_if_g93(ctx)
            tc = b.tap_cycle
            if is_mill and b.feed_mode in {"G94", "G95"} and ctx.modal_feed_mode != b.feed_mode:
                ctx.lines.append(b.feed_mode)
                ctx.modal_feed_mode = b.feed_mode
                ctx.modal_f = None
            eff_tap_rpm = resolve_tap_rpm(tc.rpm, ctx)
            m_spin = "M03" if tc.right_hand else "M04"
            if int(round(ctx.spindle_rpm or 0.0)) != eff_tap_rpm or not (ctx.spindle_on or ctx.live_spindle_on):
                ctx.lines.append(f"G97 S{eff_tap_rpm} {m_spin}")
                ctx.spindle_rpm = float(eff_tap_rpm)
                ctx.spindle_on = True
            g_tap = "G84" if tc.right_hand else "G74"
            parts = [g_tap]
            if b.x is not None:
                x_out = b.x if (is_mill or ctx.polar_active) else b.x * diam_mult
                parts.append(f"X{fmt_num(x_out)}")
            if b.y is not None:
                parts.append(f"Y{fmt_num(b.y)}")
            tap_feed = compute_tap_feed(tc.pitch, eff_tap_rpm, ctx, is_mill=is_mill, block_feed_mode=b.feed_mode)
            parts.append(f"Z{fmt_num(tc.z_bottom)}")
            parts.append(f"R{fmt_num(tc.r_plane)}")
            parts.append(f"F{fmt_num(tap_feed, 3)}")
            ctx.lines.append(" ".join(parts))
            ctx.lines.append("G80")
            ctx.reset_motion_modals()
            return

        if m not in {MotionType.RAPID, MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW}:
            return

        # Tool nose / cutter radius compensation prefix/suffix
        comp_prefix = ""
        if b.comp_mode == "left" and not ctx.tnrc_active:
            comp_prefix = "G41 "
            ctx.tnrc_active = True
        elif b.comp_mode == "right" and not ctx.tnrc_active:
            comp_prefix = "G42 "
            ctx.tnrc_active = True
        elif b.comp_mode == "off" and ctx.tnrc_active:
            comp_prefix = "G40 "
            ctx.tnrc_active = False

        g_map = {
            MotionType.RAPID: "G00",
            MotionType.LINEAR: "G01",
            MotionType.ARC_CW: "G02",
            MotionType.ARC_CCW: "G03",
        }
        g_code = g_map[m]
        words: list[str] = []
        sync_mill_feed_mode(
            ctx,
            b.feed_mode,
            is_mill=is_mill,
            is_rapid=(m == MotionType.RAPID),
            words=words,
        )
        if comp_prefix:
            words.append(comp_prefix.strip())
        if g_code != ctx.modal_g or m in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            words.append(g_code)
            ctx.modal_g = g_code

        if b.x is not None:
            x_out = b.x if (is_mill or ctx.polar_active) else b.x * diam_mult
            words.append(f"X{fmt_num(x_out)}")
            ctx.modal_x = x_out
        if b.y is not None:
            words.append(f"Y{fmt_num(b.y)}")
            ctx.modal_y = b.y
        if b.c is not None:
            words.append(f"C{fmt_num(b.c)}")
            ctx.modal_c = b.c
        if b.z is not None:
            words.append(f"Z{fmt_num(b.z)}")
            ctx.modal_z = b.z
        if b.a is not None:
            words.append(f"A{fmt_num(b.a)}")
            ctx.modal_a = b.a
        if b.b is not None:
            words.append(f"B{fmt_num(b.b)}")
            ctx.modal_b = b.b

        if m in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            if ctx.config.arc_format == "IJ" and any(v is not None for v in (b.i, b.j, b.k)):
                if b.i is not None:
                    words.append(f"I{fmt_num(b.i)}")
                if b.j is not None:
                    words.append(f"J{fmt_num(b.j)}")
                if b.k is not None:
                    words.append(f"K{fmt_num(b.k)}")
            elif b.r is not None:
                words.append(f"R{fmt_num(b.r)}")

        if m != MotionType.RAPID and b.feed is not None:
            if ctx.modal_feed_mode == "G93" or ctx.modal_f is None or abs(b.feed - ctx.modal_f) > 1e-4:
                words.append(f"F{fmt_num(b.feed, 3)}")
                ctx.modal_f = b.feed

        if words:
            ctx.lines.append(" ".join(words))
