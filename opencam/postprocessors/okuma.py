"""Clean-room Okuma OSP-P300 (OSP-P300L / OSP-P300M / MULTUS) Postprocessor."""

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

_WCS_TO_OKUMA_MILL: dict[str, str] = {
    "G54": "G15 H01",
    "G55": "G15 H02",
    "G56": "G15 H03",
    "G57": "G15 H04",
    "G58": "G15 H05",
    "G59": "G15 H06",
}


def _map_okuma_wcs(raw_wcs: str, is_mill: bool) -> str:
    norm = " ".join(raw_wcs.strip().upper().split())
    if not is_mill:
        return norm
    if norm in _WCS_TO_OKUMA_MILL:
        return _WCS_TO_OKUMA_MILL[norm]
    if norm.startswith("G54.1"):
        parts = norm.split("P")
        p_idx = int(parts[1].strip()) if len(parts) > 1 and parts[1].strip().isdigit() else 1
        return f"G15 H{6 + p_idx:02d}"
    return norm


@register_postprocessor
class OkumaPostProcessor(PostProcessor):
    """Generates Okuma OSP-P300 (.min) NC programs for Turn-Mill and 3/5-Axis Milling.

    Supports:
    - Turning & MULTUS mill-turn (6-digit T{station}{offset}{wear}, G95/G94 feed modes, separate safe retracts)
    - Okuma LAP roughing cycle (G85 N100 D.. U.. W.. F.. with N100 G81 .. G80 contour definition)
    - Okuma G71 compound threading cycle and single-pass G33 threading
    - C-axis engagement (M110/M109), live tool spindle (SB=.. M13/M14/M12), C-axis brake (M147/M146)
    - Coordinate conversion / polar C-axis milling (G137 / G136) with modal G18 restoration
    - Canned drilling/tapping (G81/G83/G84/G74) with mandatory G80 cancel
    - 3+2 tilted working planes (G68.2 / G53.1 / G69)
    - Simultaneous 5-axis TCP / RTCP control (G169 / G49)
    - Super-NURBS HSM smoothing (G131 / G130)
    - Multi-channel sync (M200+N) & sub-spindle handoff (M151/M248/M84/M150)
    """

    key = "okuma"
    display_name = "Okuma OSP-P300 (Turn-Mill & 5-Axis)"
    file_extension = ".min"

    @classmethod
    def default_config(cls) -> PostProcessorConfig:
        return PostProcessorConfig(
            arc_format="R",
            retract_mode="G53",
            use_line_numbers=False,
            hsm_smoothing_enabled=True,
            hsm_tolerance_mm=0.01,
            hsm_mode="finish",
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
        ctx = PostContext(machine=machine, wcs_code=wcs_code, config=cfg)
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        diam_mult = 2.0 if machine.diameter_programming else 1.0

        ctx.lines.append(f"O{setup_tp.program_number:04d} ({sanitize_comment(setup_tp.setup_name)})")
        for hdr in cfg.program_header_lines:
            ctx.lines.append(hdr)
        if is_mill:
            ctx.lines.append("G17 G21 G40 G49 G80 G90 G94")
        else:
            ctx.lines.append("G18 G21 G40 G80 G95")

        first_tool = True
        lap_counter = 0
        for op in setup_tp.operations:
            for b in op.blocks:
                if b.motion == MotionType.ROUGH_CYCLE and b.rough_cycle:
                    lap_counter += 1
                self._emit_block(
                    ctx,
                    b,
                    is_mill=is_mill,
                    diam_mult=diam_mult,
                    is_first_tool=first_tool,
                    lap_label=lap_counter * 100,
                )
                if b.motion == MotionType.TOOL_CHANGE:
                    first_tool = False
            if ctx.tnrc_active:
                ctx.lines.append("G40")
                ctx.tnrc_active = False
            restore_g94_if_g93(ctx)
            if ctx.polar_active:
                ctx.lines.append("G136")
                ctx.lines.append("G18")
                ctx.polar_active = False
            if ctx.rtcp_active:
                ctx.lines.append("G49")
                ctx.rtcp_active = False
            if ctx.tilted_plane_active:
                ctx.lines.append("G69")
                ctx.tilted_plane_active = False
            if ctx.smoothing_active:
                ctx.lines.append("G130")
                ctx.smoothing_active = False

        if ctx.coolant_on:
            ctx.lines.append("M09")
            ctx.coolant_on = False
        if ctx.live_spindle_on:
            ctx.lines.append("M12")
            ctx.live_spindle_on = False
        if ctx.c_axis_engaged:
            ctx.lines.append("M109")
            ctx.c_axis_engaged = False
        if ctx.spindle_on:
            ctx.lines.append("M05")
            ctx.spindle_on = False

        self._emit_safe_retract(ctx, is_mill=is_mill)

        for ftr in cfg.program_footer_lines:
            ctx.lines.append(ftr)
        ctx.lines.append("M02")
        return "\n".join(apply_line_numbers(ctx.lines, cfg)) + "\n"

    @staticmethod
    def _emit_safe_retract(ctx: PostContext, is_mill: bool) -> None:
        if is_mill:
            if ctx.config.retract_mode == "G53":
                ctx.lines.append("G53 G00 Z0.")
                ctx.lines.append("G53 G00 X0. Y0.")
            else:
                ctx.lines.append("G91 G28 Z0.")
                ctx.lines.append("G28 X0. Y0.")
                ctx.lines.append("G90")
        else:
            # Separate X then Z retracts to avoid dogleg hazards on turning centers
            if ctx.config.retract_mode == "G53":
                ctx.lines.append("G53 G00 X0.")
                ctx.lines.append("G53 G00 Z0.")
            else:
                ctx.lines.append("G28 U0.")
                ctx.lines.append("G28 W0.")

    @staticmethod
    def _map_feed_mode(feed_mode: str) -> str:
        fm = feed_mode.strip().upper()
        if fm == "G99":
            return "G95"
        if fm == "G98":
            return "G94"
        return fm

    def _emit_block(
        self,
        ctx: PostContext,
        b: ToolpathBlock,
        is_mill: bool,
        diam_mult: float,
        is_first_tool: bool,
        lap_label: int = 100,
    ) -> None:
        m = b.motion
        if m == MotionType.COMMENT and b.comment:
            ctx.lines.append(f"({sanitize_comment(b.comment)})")
            return

        if m == MotionType.WORK_OFFSET and b.wcs_code:
            ctx.wcs_code = b.wcs_code
            mapped_wcs = _map_okuma_wcs(b.wcs_code, is_mill=is_mill)
            if b.comment:
                ctx.lines.append(f"({sanitize_comment(b.comment)})")
            already_emitted = (
                not b.comment
                and bool(ctx.lines)
                and (
                    ctx.lines[-1] == f"G90 {mapped_wcs}"
                    or (len(ctx.lines) >= 2 and ctx.lines[-1].startswith("G56 ") and ctx.lines[-2] == f"G90 {mapped_wcs}")
                )
            )
            if not already_emitted:
                ctx.lines.append(f"G90 {mapped_wcs}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TOOL_CHANGE:
            if b.wcs_code:
                ctx.wcs_code = b.wcs_code
            if not is_first_tool:
                if ctx.tnrc_active:
                    ctx.lines.append("G40")
                    ctx.tnrc_active = False
                restore_g94_if_g93(ctx)
                if ctx.polar_active:
                    ctx.lines.append("G136")
                    ctx.lines.append("G18")
                    ctx.polar_active = False
                if ctx.rtcp_active:
                    ctx.lines.append("G49")
                    ctx.rtcp_active = False
                if ctx.tilted_plane_active:
                    ctx.lines.append("G69")
                    ctx.tilted_plane_active = False
                if ctx.smoothing_active:
                    ctx.lines.append("G130")
                    ctx.smoothing_active = False
                if ctx.coolant_on:
                    ctx.lines.append("M09")
                    ctx.coolant_on = False
                if ctx.live_spindle_on:
                    ctx.lines.append("M12")
                    ctx.live_spindle_on = False
                if (is_mill or b.live_tool) and ctx.spindle_on:
                    ctx.lines.append("M05")
                    ctx.spindle_on = False
                if not b.live_tool and ctx.c_axis_engaged:
                    ctx.lines.append("M109")
                    ctx.c_axis_engaged = False

            tnum = b.tool_number or 1
            toff = b.tool_offset or tnum
            if is_mill:
                if not is_first_tool:
                    if not ctx.lines or ctx.lines[-1] != "G49":
                        ctx.lines.append("G49")
                    if ctx.config.retract_mode == "G53":
                        ctx.lines.append("G53 G00 Z0.")
                    else:
                        ctx.lines.append("G91 G28 Z0.")
                        ctx.lines.append("G90")
                    if ctx.config.emit_optional_stop_m01:
                        ctx.lines.append("M01")
                wcs_mill = _map_okuma_wcs(ctx.wcs_code, is_mill=True)
                ctx.lines.append(f"T{tnum:02d} M06")
                if b.comment:
                    ctx.lines.append(f"({sanitize_comment(b.comment)})")
                ctx.lines.append(f"G90 {wcs_mill}")
                ctx.lines.append(f"G56 H{toff:02d}")
            else:
                self._emit_safe_retract(ctx, is_mill=False)
                ctx.lines.append(f"T{tnum:02d}{toff:02d}{toff:02d}")
                if b.feed_mode:
                    ctx.lines.append(self._map_feed_mode(b.feed_mode))
                if b.live_tool and not ctx.c_axis_engaged:
                    ctx.lines.append("M110")
                    ctx.lines.append("G00 C0.")
                    ctx.c_axis_engaged = True
                if b.comment:
                    ctx.lines.append(f"({sanitize_comment(b.comment)})")
                if not is_first_tool and ctx.config.emit_optional_stop_m01:
                    ctx.lines.append("M01")
            ctx.reset_motion_modals()
            return

        if m == MotionType.SPINDLE:
            if b.spindle_mode == SpindleMode.CSS:
                if b.max_rpm:
                    ctx.lines.append(f"G50 S{int(b.max_rpm)}")
                mcode = "M03" if (b.spindle_dir or "CW") == "CW" else "M04"
                ctx.lines.append(f"G96 S{int(round(b.spindle_speed or 200))} {mcode}")
                ctx.spindle_on = True
            elif b.spindle_mode == SpindleMode.LIVE and not is_mill:
                mcode = "M13" if (b.spindle_dir or "CW") == "CW" else "M14"
                ctx.lines.append(f"SB={int(round(b.spindle_speed or 3000))} {mcode}")
                ctx.live_spindle_on = True
            elif b.spindle_mode == SpindleMode.RPM or (b.spindle_mode == SpindleMode.LIVE and is_mill):
                mcode = "M03" if (b.spindle_dir or "CW") == "CW" else "M04"
                rpm_val = int(round(b.spindle_speed or (2000 if is_mill else 1000)))
                if is_mill:
                    ctx.lines.append(f"S{rpm_val} {mcode}")
                else:
                    ctx.lines.append(f"G97 S{rpm_val} {mcode}")
                ctx.spindle_on = True
                ctx.spindle_rpm = float(rpm_val)
            elif b.spindle_mode == SpindleMode.STOP:
                ctx.lines.append("M05")
                ctx.spindle_on = False
                ctx.spindle_rpm = 0.0
            return

        if m == MotionType.RTCP_ON:
            if not ctx.rtcp_active:
                toff = b.tool_offset or 1
                ctx.lines.append(f"G169 H{toff:02d}")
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

        if m == MotionType.SUBSPINDLE_SYNC:
            act = b.subspindle_action or ""
            if act == "sync_on":
                rpm = int(round(b.spindle_speed or 800))
                ctx.lines.append(f"G97 S{rpm} M03")
                ctx.lines.append("M151")
            elif act == "clamp":
                ctx.lines.append("M248")
            elif act == "unclamp_main":
                ctx.lines.append("M84")
            elif act == "sync_off":
                ctx.lines.append("M150")
            ctx.reset_motion_modals()
            return

        if m == MotionType.CHANNEL_SYNC:
            code = int(b.sync_code or 1)
            ctx.lines.append(f"M{200 + code}")
            return

        if m == MotionType.SMOOTHING_ON:
            if ctx.config.hsm_smoothing_enabled and not ctx.smoothing_active:
                tol = fmt_num(ctx.config.hsm_tolerance_mm, 3)
                ctx.lines.append(f"G131 E{tol}")
                ctx.smoothing_active = True
            return

        if m == MotionType.SMOOTHING_OFF:
            if ctx.smoothing_active:
                ctx.lines.append("G130")
                ctx.smoothing_active = False
            return

        if m == MotionType.POLAR_ON:
            if not ctx.polar_active:
                ctx.lines.append("G137")
                ctx.polar_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.POLAR_OFF:
            if ctx.tnrc_active:
                ctx.lines.append("G40")
                ctx.tnrc_active = False
            restore_g94_if_g93(ctx)
            if ctx.polar_active:
                ctx.lines.append("G136")
                ctx.lines.append("G18")
                ctx.polar_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.DRILL_CYCLE and b.drill_cycle:
            restore_g94_if_g93(ctx)
            dc = b.drill_cycle
            g_cyc = "G83" if dc.retract_mode == "chip_breaking" else "G81"
            parts = [g_cyc]
            if (is_mill or ctx.tilted_plane_active) and b.x is not None:
                parts.append(f"X{fmt_num(b.x)}")
            if (is_mill or ctx.tilted_plane_active) and b.y is not None:
                parts.append(f"Y{fmt_num(b.y)}")
            parts.extend([f"Z{fmt_num(dc.z_bottom)}", f"R{fmt_num(dc.r_plane)}", f"F{fmt_num(dc.feed)}"])
            if g_cyc == "G83":
                parts.append(f"Q{fmt_num(dc.peck_q)}")
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                parts.append("M08")
                ctx.coolant_on = True
            ctx.lines.append(" ".join(parts))
            ctx.lines.append("G80")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TAP_CYCLE and b.tap_cycle:
            restore_g94_if_g93(ctx)
            tc = b.tap_cycle
            if is_mill and b.feed_mode in {"G94", "G95"} and ctx.modal_feed_mode != b.feed_mode:
                ctx.lines.append(b.feed_mode)
                ctx.modal_feed_mode = b.feed_mode
                ctx.modal_f = None
            eff_tap_rpm = resolve_tap_rpm(tc.rpm, ctx)
            ctx.lines.append(f"M29 S{eff_tap_rpm}")
            ctx.spindle_rpm = float(eff_tap_rpm)
            g_tap = "G84" if tc.right_hand else "G74"
            parts = [g_tap]
            if (is_mill or ctx.tilted_plane_active) and b.x is not None:
                parts.append(f"X{fmt_num(b.x)}")
            if (is_mill or ctx.tilted_plane_active) and b.y is not None:
                parts.append(f"Y{fmt_num(b.y)}")
            tap_feed = compute_tap_feed(tc.pitch, eff_tap_rpm, ctx, is_mill=is_mill, block_feed_mode=b.feed_mode)
            parts.extend([f"Z{fmt_num(tc.z_bottom)}", f"R{fmt_num(tc.r_plane)}", f"F{fmt_num(tap_feed)}"])
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                parts.append("M08")
                ctx.coolant_on = True
            ctx.lines.append(" ".join(parts))
            ctx.lines.append("G80")
            ctx.reset_motion_modals()
            return

        if m == MotionType.C_INDEX:
            if b.brake_clamp is False:
                ctx.lines.append("M146")
            if b.c is not None:
                ctx.lines.append(f"G00 C{fmt_num(b.c)}")
                ctx.modal_c = b.c
            if b.brake_clamp is True:
                ctx.lines.append("M147")
            return

        if m == MotionType.ROUGH_CYCLE and b.rough_cycle:
            # Okuma LAP (Lathe Auto-Programming) OD/ID roughing: G85 calls contour N{lbl} G81 .. G80
            rc = b.rough_cycle
            pts = rc.profile_points
            if not pts:
                return
            lbl = max(100, int(lap_label))
            ctx.lines.append(
                f"G85 N{lbl} D{fmt_num(rc.depth_of_cut)} U{fmt_num(rc.allowance_x)} "
                f"W{fmt_num(rc.allowance_z)} F{fmt_num(rc.feed)}"
            )
            ctx.lines.append(f"N{lbl} G81")
            for idx, (pr, pz) in enumerate(pts):
                if idx == 0:
                    ctx.lines.append(f"G00 X{fmt_num(pr * diam_mult)}")
                    ctx.lines.append(f"G01 Z{fmt_num(pz)}")
                else:
                    ctx.lines.append(f"G01 X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}")
            ctx.lines.append("G80")
            ctx.reset_motion_modals()
            return

        if m == MotionType.THREAD_PASS and b.thread_cycle and b.thread_cycle.use_g76:
            # Okuma OSP-P300L compound threading cycle: G71 (H, D, U are diametral)
            tc = b.thread_cycle
            h_diam = round(tc.depth * 2.0, 3)
            d_diam = round(tc.first_cut * 2.0, 3)
            u_diam = round(tc.min_cut * 2.0, 3)
            ctx.lines.append(
                f"G71 X{fmt_num(tc.minor_diameter)} Z{fmt_num(tc.z_end)} "
                f"B{int(round(tc.thread_angle_deg))} D{fmt_num(d_diam)} "
                f"U{fmt_num(u_diam)} H{fmt_num(h_diam)} F{fmt_num(tc.pitch)} M32 M73"
            )
            ctx.reset_motion_modals()
            return

        g_map = {
            MotionType.RAPID: "G00",
            MotionType.LINEAR: "G01",
            MotionType.ARC_CW: "G02",
            MotionType.ARC_CCW: "G03",
            MotionType.THREAD_PASS: "G33",
        }
        g_code = g_map.get(m)
        if not g_code:
            return

        words: list[str] = []
        if not ctx.wcs_emitted and not is_mill and m == MotionType.RAPID:
            # Okuma OSP-P300L turning uses ZERO SET instead of ISO G54..G59 (G15 Hxx is mill-only)
            ctx.wcs_emitted = True

        sync_mill_feed_mode(
            ctx,
            b.feed_mode,
            is_mill=is_mill,
            is_rapid=(m == MotionType.RAPID),
            words=words,
        )

        if g_code != ctx.modal_g or g_code == "G33":
            words.append(g_code)
            ctx.modal_g = g_code

        if b.comp_mode == "left":
            words.append("G41")
            ctx.tnrc_active = True
        elif b.comp_mode == "right":
            words.append("G42")
            ctx.tnrc_active = True
        elif b.comp_mode == "off":
            words.append("G40")
            ctx.tnrc_active = False

        x_scale = 1.0 if (is_mill or ctx.tilted_plane_active) else diam_mult
        if b.x is not None:
            xv = round(b.x * x_scale, 3)
            if ctx.modal_x is None or abs(xv - ctx.modal_x) > 1e-4:
                words.append(f"X{fmt_num(xv)}")
                ctx.modal_x = xv

        if b.y is not None and (is_mill or ctx.machine.supports_y_axis):
            yv = round(b.y, 3)
            if ctx.modal_y is None or abs(yv - ctx.modal_y) > 1e-4:
                words.append(f"Y{fmt_num(yv)}")
                ctx.modal_y = yv

        if b.z is not None:
            zv = round(b.z, 3)
            if ctx.modal_z is None or abs(zv - ctx.modal_z) > 1e-4:
                words.append(f"Z{fmt_num(zv)}")
                ctx.modal_z = zv

        if b.a is not None:
            av = round(b.a, 3)
            if ctx.modal_a is None or abs(av - ctx.modal_a) > 1e-4:
                words.append(f"A{fmt_num(av)}")
                ctx.modal_a = av

        if b.b is not None:
            bv = round(b.b, 3)
            if ctx.modal_b is None or abs(bv - ctx.modal_b) > 1e-4:
                words.append(f"B{fmt_num(bv)}")
                ctx.modal_b = bv

        if b.c is not None and (not is_mill or ctx.machine.supports_5axis_rtcp or ctx.machine.supports_c_axis):
            cv = round(b.c, 3)
            if ctx.modal_c is None or abs(cv - ctx.modal_c) > 1e-4:
                words.append(f"C{fmt_num(cv)}")
                ctx.modal_c = cv

        if b.w is not None:
            wv = round(b.w, 3)
            if ctx.modal_w is None or abs(wv - ctx.modal_w) > 1e-4:
                words.append(f"W{fmt_num(wv)}")
                ctx.modal_w = wv

        if m in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            in_g18 = not is_mill and not ctx.polar_active and not ctx.tilted_plane_active
            has_ijk = b.i is not None or b.j is not None or (in_g18 and b.k is not None)
            if ctx.config.arc_format == "IJ" and has_ijk:
                words.append(f"I{fmt_num(b.i or 0.0)}")
                if in_g18:
                    words.append(f"K{fmt_num(b.k or 0.0)}")
                else:
                    words.append(f"J{fmt_num(b.j or 0.0)}")
            elif b.r is not None:
                words.append(f"R{fmt_num(b.r)}")
            elif has_ijk:
                words.append(f"I{fmt_num(b.i or 0.0)}")
                if in_g18:
                    words.append(f"K{fmt_num(b.k or 0.0)}")
                else:
                    words.append(f"J{fmt_num(b.j or 0.0)}")

        if b.feed is not None and m != MotionType.RAPID:
            fv = round(b.feed, 3)
            if ctx.modal_feed_mode == "G93" or ctx.modal_f is None or abs(fv - ctx.modal_f) > 1e-4 or m == MotionType.THREAD_PASS:
                words.append(f"F{fmt_num(fv)}")
                ctx.modal_f = fv

        if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
            words.append("M08")
            ctx.coolant_on = True
        elif b.coolant == CoolantMode.OFF and ctx.coolant_on:
            words.append("M09")
            ctx.coolant_on = False

        if words:
            ctx.lines.append(" ".join(words))
