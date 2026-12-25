"""Clean-room Siemens Sinumerik 840D sl Turn-Mill & Milling Postprocessor."""

from __future__ import annotations

from opencam.models.cldata import (
    CoolantMode,
    MotionType,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import MachineKind, MachineProfile

from .base import PostContext, PostProcessor, fmt_num, register_postprocessor, sanitize_comment


@register_postprocessor
class SinumerikPostProcessor(PostProcessor):
    """Generates Siemens Sinumerik 840D sl MPF programs.

    Supports:
    - DIAMON / G71 / G90 / G95 / G94 / LIMS
    - G33 thread cutting & CYCLE97 thread cycle
    - CYCLE83 deep-hole peck drilling
    - TRANSMIT / TRAFOOF polar C-axis milling with SETMS(2) live spindle
    """

    key = "sinumerik"
    display_name = "Siemens Sinumerik 840D sl (Turn-Mill)"
    file_extension = ".mpf"

    def post_process(self, setup_tp: SetupToolpath, machine: MachineProfile, wcs_code: str = "G54") -> str:
        ctx = PostContext(machine=machine, wcs_code=wcs_code)
        is_mill3 = machine.kind == MachineKind.MILL_3AXIS
        diam_mult = 2.0 if machine.diameter_programming else 1.0

        ctx.lines.append(f";_N_P{setup_tp.program_number:04d}_MPF")
        ctx.lines.append(f"; {sanitize_comment(setup_tp.setup_name)}")
        if is_mill3:
            ctx.lines.append(f"G17 G71 G90 G94 {wcs_code}")
        else:
            ctx.lines.append(f"G18 G71 G90 G95 DIAMON {wcs_code}")

        first_tool = True
        for op in setup_tp.operations:
            for b in op.blocks:
                self._emit_block(ctx, b, is_mill3=is_mill3, diam_mult=diam_mult, is_first_tool=first_tool)
                if b.motion == MotionType.TOOL_CHANGE:
                    first_tool = False
            if ctx.polar_active:
                ctx.lines.append("TRAFOOF")
                ctx.lines.append("G18")
                ctx.polar_active = False

        if ctx.coolant_on:
            ctx.lines.append("M9")
            ctx.coolant_on = False
        if ctx.live_spindle_on:
            ctx.lines.append("M5")
            ctx.lines.append("SETMS(1)")
            ctx.live_spindle_on = False
        if ctx.spindle_on:
            ctx.lines.append("M5")
            ctx.spindle_on = False

        ctx.lines.append("SUPA G0 Z200.")
        ctx.lines.append("M30")
        return "\n".join(ctx.lines) + "\n"

    def _emit_block(
        self,
        ctx: PostContext,
        b: ToolpathBlock,
        is_mill3: bool,
        diam_mult: float,
        is_first_tool: bool,
    ) -> None:
        m = b.motion
        if m == MotionType.COMMENT and b.comment:
            ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            return

        if m == MotionType.TOOL_CHANGE:
            if not is_first_tool:
                if ctx.coolant_on:
                    ctx.lines.append("M9")
                    ctx.coolant_on = False
                if ctx.live_spindle_on:
                    ctx.lines.append("M5")
                    ctx.lines.append("SETMS(1)")
                    ctx.live_spindle_on = False
                if b.live_tool and ctx.spindle_on:
                    ctx.lines.append("M5")
                    ctx.spindle_on = False

            tnum = b.tool_number or 1
            toff = b.tool_offset or 1
            if not is_mill3:
                ctx.lines.append("SUPA G0 X240. Z180.")
            ctx.lines.append(f'T="T{tnum:02d}" D{toff}')
            ctx.lines.append("M6")
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            if b.feed_mode == "G98":
                ctx.lines.append("G94")
            elif b.feed_mode == "G99":
                ctx.lines.append("G95")
            if b.live_tool and not is_mill3:
                ctx.lines.append("SPOS=0")
                ctx.lines.append("SETMS(2)")
                ctx.c_axis_engaged = True
            ctx.reset_motion_modals()
            return

        if m == MotionType.SPINDLE:
            if b.spindle_mode == SpindleMode.CSS:
                if b.max_rpm:
                    ctx.lines.append(f"LIMS={int(b.max_rpm)}")
                mcode = "M3" if (b.spindle_dir or "CW") == "CW" else "M4"
                ctx.lines.append(f"G96 S{int(round(b.spindle_speed or 200))} {mcode}")
                ctx.spindle_on = True
            elif b.spindle_mode == SpindleMode.LIVE and not is_mill3:
                mcode = "M3" if (b.spindle_dir or "CW") == "CW" else "M4"
                ctx.lines.append(f"G97 S{int(round(b.spindle_speed or 3000))} {mcode}")
                ctx.live_spindle_on = True
            elif b.spindle_mode == SpindleMode.RPM:
                mcode = "M3" if (b.spindle_dir or "CW") == "CW" else "M4"
                ctx.lines.append(f"G97 S{int(round(b.spindle_speed or 1000))} {mcode}")
                ctx.spindle_on = True
            return

        if m == MotionType.POLAR_ON:
            if not ctx.polar_active:
                ctx.lines.append("TRANSMIT")
                ctx.lines.append("G17")
                ctx.polar_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.POLAR_OFF:
            if ctx.polar_active:
                ctx.lines.append("TRAFOOF")
                ctx.lines.append("G18")
                ctx.polar_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.DRILL_CYCLE and b.drill_cycle:
            dc = b.drill_cycle
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                ctx.lines.append("M8")
                ctx.coolant_on = True
            ctx.lines.append(
                f"F{fmt_num(dc.feed)} CYCLE83({fmt_num(dc.r_plane)},0.,2.,{fmt_num(dc.z_bottom)},,{fmt_num(dc.peck_q)},,1,0,0,1,1)"
            )
            ctx.reset_motion_modals()
            return

        if m == MotionType.TAP_CYCLE and b.tap_cycle:
            tc = b.tap_cycle
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                ctx.lines.append("M8")
                ctx.coolant_on = True
            dir_code = 3 if tc.right_hand else 4
            ctx.lines.append(
                f"CYCLE84({fmt_num(tc.r_plane)},0.,2.,{fmt_num(tc.z_bottom)},,0,{dir_code},,{fmt_num(tc.pitch)},0,{tc.rpm},{tc.rpm})"
            )
            ctx.reset_motion_modals()
            return

        if m == MotionType.C_INDEX:
            if b.c is not None:
                ctx.lines.append(f"SPOS={fmt_num(b.c)}")
                ctx.modal_c = b.c
            return

        if m == MotionType.ROUGH_CYCLE and b.rough_cycle:
            rc = b.rough_cycle
            ctx.lines.append(f"; Rough contour ap={fmt_num(rc.depth_of_cut)} F={fmt_num(rc.feed)}")
            for idx, (pr, pz) in enumerate(rc.profile_points):
                g = "G0" if idx == 0 else "G1"
                fword = f" F{fmt_num(rc.feed)}" if idx == 1 else ""
                ctx.lines.append(f"{g} X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}{fword}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.THREAD_PASS and b.thread_cycle and b.thread_cycle.use_g76:
            tc = b.thread_cycle
            ctx.lines.append(
                f"CYCLE97({fmt_num(tc.pitch)},0,{fmt_num(tc.z_start)},{fmt_num(tc.z_end)},"
                f"{fmt_num(tc.major_diameter)},{fmt_num(tc.major_diameter)},3,2,"
                f"{fmt_num(tc.depth)},0.02,{int(tc.thread_angle_deg // 2)},0,6,1,3,1)"
            )
            ctx.reset_motion_modals()
            return

        g_map = {
            MotionType.RAPID: "G0",
            MotionType.LINEAR: "G1",
            MotionType.ARC_CW: "G2",
            MotionType.ARC_CCW: "G3",
            MotionType.THREAD_PASS: "G33",
        }
        g_code = g_map.get(m)
        if not g_code:
            return

        words: list[str] = []
        if g_code != ctx.modal_g or g_code == "G33":
            words.append(g_code)
            ctx.modal_g = g_code

        if b.comp_mode == "left":
            words.append("G41")
        elif b.comp_mode == "right":
            words.append("G42")
        elif b.comp_mode == "off":
            words.append("G40")

        # In TRANSMIT mode Sinumerik uses Cartesian X/Y directly
        if ctx.polar_active:
            if b.x is not None:
                xv = round(b.x, 3)
                if ctx.modal_x is None or abs(xv - ctx.modal_x) > 1e-4:
                    words.append(f"X{fmt_num(xv)}")
                    ctx.modal_x = xv
            if b.c is not None:
                yv = round(b.c, 3)
                if ctx.modal_y is None or abs(yv - ctx.modal_y) > 1e-4:
                    words.append(f"Y{fmt_num(yv)}")
                    ctx.modal_y = yv
        else:
            x_scale = diam_mult if not is_mill3 else 1.0
            if b.x is not None:
                xv = round(b.x * x_scale, 3)
                if ctx.modal_x is None or abs(xv - ctx.modal_x) > 1e-4:
                    words.append(f"X{fmt_num(xv)}")
                    ctx.modal_x = xv
            if b.y is not None and (is_mill3 or ctx.machine.supports_y_axis):
                yv = round(b.y, 3)
                if ctx.modal_y is None or abs(yv - ctx.modal_y) > 1e-4:
                    words.append(f"Y{fmt_num(yv)}")
                    ctx.modal_y = yv

        if b.z is not None:
            zv = round(b.z, 3)
            if ctx.modal_z is None or abs(zv - ctx.modal_z) > 1e-4:
                words.append(f"Z{fmt_num(zv)}")
                ctx.modal_z = zv

        if b.r is not None and m in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            words.append(f"CR={fmt_num(b.r)}")

        if m == MotionType.THREAD_PASS and b.feed is not None:
            words.append(f"K{fmt_num(b.feed)}")
        elif b.feed is not None and m != MotionType.RAPID:
            fv = round(b.feed, 3)
            if ctx.modal_f is None or abs(fv - ctx.modal_f) > 1e-4:
                words.append(f"F{fmt_num(fv)}")
                ctx.modal_f = fv

        if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
            words.append("M8")
            ctx.coolant_on = True

        if words:
            ctx.lines.append(" ".join(words))
