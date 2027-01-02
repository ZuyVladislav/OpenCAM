"""Clean-room Fanuc 0i-TF / 0i-MF / 21i-TB Turn-Mill & Milling Postprocessor."""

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
    has_active_g43,
    normalize_surface_normal,
    register_postprocessor,
    resolve_tap_rpm,
    restore_g94_if_g93,
    sanitize_comment,
    sync_mill_feed_mode,
    tilted_plane_euler_zxz,
)


@register_postprocessor
class FanucPostProcessor(PostProcessor):
    """Generates Fanuc 0i-TF (Turn-Mill) and Fanuc 0i-MF (3-Axis Mill) G-code.

    Supports:
    - Fanuc 2-block G71/G70 stock removal cycles
    - Fanuc 2-block G76 threading cycle & G32 explicit threading
    - G83 deep peck drilling
    - Fanuc G12.1 / G13.1 polar coordinate interpolation with C-axis
    """

    key = "fanuc"
    display_name = "Fanuc 0i-TF / 0i-MF / 30i-B (Turn-Mill & 5-Axis)"
    file_extension = ".nc"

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
        diam_mult = 2.0 if machine.diameter_programming else 1.0

        ctx.lines.append("%")
        ctx.lines.append(f"O{setup_tp.program_number:04d} ({sanitize_comment(setup_tp.setup_name)})")
        for hdr in cfg.program_header_lines:
            ctx.lines.append(hdr)
        if is_mill:
            ctx.lines.append("G17 G21 G40 G49 G80 G90")
        else:
            ctx.lines.append("G18 G21 G40 G80 G99")

        first_tool = True
        for op in setup_tp.operations:
            for b in op.blocks:
                self._emit_block(ctx, b, is_mill=is_mill, diam_mult=diam_mult, is_first_tool=first_tool)
                if b.motion == MotionType.TOOL_CHANGE:
                    first_tool = False
            if ctx.tnrc_active or ctx.comp_3d_active:
                ctx.lines.append("G40")
                ctx.tnrc_active = False
                ctx.comp_3d_active = False
            if ctx.modal_feed_mode == "G93":
                ctx.lines.append("G94")
                ctx.modal_feed_mode = "G94"
                ctx.modal_f = None
            if ctx.polar_active:
                ctx.lines.append("G13.1")
                ctx.lines.append("G18")
                ctx.polar_active = False
            if ctx.rtcp_active:
                ctx.lines.append("G49")
                ctx.rtcp_active = False
            if ctx.tilted_plane_active:
                ctx.lines.append("G69")
                ctx.tilted_plane_active = False
            if ctx.smoothing_active:
                ctx.lines.append("G05.1 Q0")
                ctx.smoothing_active = False

        if ctx.coolant_on:
            ctx.lines.append("M09")
            ctx.coolant_on = False
        if ctx.live_spindle_on:
            ctx.lines.append("M15")
            ctx.live_spindle_on = False
        if ctx.c_axis_engaged:
            ctx.lines.append("M29")
            ctx.c_axis_engaged = False
        if ctx.spindle_on:
            ctx.lines.append("M05")
            ctx.spindle_on = False
        if is_mill and (not ctx.lines or ctx.lines[-1] != "G49"):
            ctx.lines.append("G49")

        if is_mill:
            if cfg.retract_mode == "G53":
                ctx.lines.append("G53 G00 Z0.")
                ctx.lines.append("G53 G00 X0. Y0.")
            else:
                ctx.lines.append("G91 G28 Z0.")
                ctx.lines.append("G28 X0. Y0.")
                ctx.lines.append("G90")
        else:
            if cfg.retract_mode == "G53":
                ctx.lines.append("G53 G00 X0.")
                ctx.lines.append("G53 G00 Z0.")
            else:
                ctx.lines.append("G28 U0.")
                ctx.lines.append("G28 W0.")
        for ftr in cfg.program_footer_lines:
            ctx.lines.append(ftr)
        ctx.lines.append("M30")
        ctx.lines.append("%")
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
            ctx.lines.append(f"({sanitize_comment(b.comment)})")
            return

        if m == MotionType.WORK_OFFSET and b.wcs_code:
            ctx.wcs_code = b.wcs_code
            if b.comment:
                ctx.lines.append(f"({sanitize_comment(b.comment)})")
            already_emitted = (
                not b.comment
                and bool(ctx.lines)
                and (
                    ctx.lines[-1] == f"G90 {b.wcs_code}"
                    or (len(ctx.lines) >= 2 and ctx.lines[-1].startswith("G43 ") and ctx.lines[-2] == f"G90 {b.wcs_code}")
                )
            )
            if not already_emitted:
                ctx.lines.append(f"G90 {b.wcs_code}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TOOL_CHANGE:
            if b.wcs_code:
                ctx.wcs_code = b.wcs_code
            if not is_first_tool:
                if ctx.tnrc_active or ctx.comp_3d_active:
                    ctx.lines.append("G40")
                    ctx.tnrc_active = False
                    ctx.comp_3d_active = False
                if ctx.modal_feed_mode == "G93":
                    ctx.lines.append("G94")
                    ctx.modal_feed_mode = "G94"
                    ctx.modal_f = None
                if ctx.coolant_on:
                    ctx.lines.append("M09")
                    ctx.coolant_on = False
                if ctx.live_spindle_on:
                    ctx.lines.append("M15")
                    ctx.live_spindle_on = False
                if b.live_tool and ctx.spindle_on:
                    ctx.lines.append("M05")
                    ctx.spindle_on = False
                if not b.live_tool and ctx.c_axis_engaged:
                    ctx.lines.append("M29")
                    ctx.c_axis_engaged = False

            tnum = b.tool_number or 1
            toff = b.tool_offset or tnum
            if is_mill:
                if not is_first_tool and (not ctx.lines or ctx.lines[-1] != "G49"):
                    ctx.lines.append("G49")
                    ctx.rtcp_active = False
                ctx.lines.append(f"T{tnum:02d} M06")
                if b.comment:
                    ctx.lines.append(f"({sanitize_comment(b.comment)})")
                ctx.lines.append(f"G90 {ctx.wcs_code}")
                ctx.lines.append(f"G43 H{toff:02d}")
            else:
                if ctx.config.retract_mode == "G53":
                    ctx.lines.append("G53 G00 X0.")
                    ctx.lines.append("G53 G00 Z0.")
                else:
                    ctx.lines.append("G28 U0.")
                    ctx.lines.append("G28 W0.")
                ctx.lines.append(f"T{tnum:02d}{toff:02d}")
                if b.feed_mode:
                    ctx.lines.append(b.feed_mode)
                if b.live_tool and not ctx.c_axis_engaged:
                    ctx.lines.append("M28")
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
                ctx.lines.append(f"G97 S{int(round(b.spindle_speed or 3000))} {mcode}")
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
                if is_mill and has_active_g43(ctx.lines):
                    ctx.lines.append("G49")
                ctx.lines.append(f"G43.4 H{toff:02d}")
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
            elif ctx.config.retract_mode == "G53":
                ctx.lines.append("G53 G00 Z0.")
            else:
                ctx.lines.append("G91 G28 Z0.")
                ctx.lines.append("G90")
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
                ctx.lines.append("G114.1 H1 D-2")
            elif act == "clamp":
                ctx.lines.append("M110")
            elif act == "unclamp_main":
                ctx.lines.append("M11")
            elif act == "sync_off":
                ctx.lines.append("G114.0")
            ctx.reset_motion_modals()
            return

        if m == MotionType.CHANNEL_SYNC:
            code = int(b.sync_code or 1)
            ctx.lines.append(f"M{200 + code}")
            return

        if m == MotionType.SMOOTHING_ON:
            if ctx.config.hsm_smoothing_enabled and not ctx.smoothing_active:
                mode = b.smoothing_mode or ctx.config.hsm_mode
                r_level = {"rough": 2, "semi": 5, "finish": 8}.get(mode, 5)
                ctx.lines.append(f"G05.1 Q1 R{r_level}")
                ctx.smoothing_active = True
            return

        if m == MotionType.SMOOTHING_OFF:
            if ctx.smoothing_active:
                ctx.lines.append("G05.1 Q0")
                ctx.smoothing_active = False
            return

        if m == MotionType.POLAR_ON:
            if not ctx.polar_active:
                ctx.lines.append("G12.1")
                ctx.polar_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.POLAR_OFF:
            if ctx.tnrc_active or ctx.comp_3d_active:
                ctx.lines.append("G40")
                ctx.tnrc_active = False
                ctx.comp_3d_active = False
            if ctx.modal_feed_mode == "G93":
                ctx.lines.append("G94")
                ctx.modal_feed_mode = "G94"
                ctx.modal_f = None
            if ctx.polar_active:
                ctx.lines.append("G13.1")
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
                if ctx.config.drill_q_unit == "mm":
                    parts.append(f"Q{fmt_num(dc.peck_q)}")
                else:
                    parts.append(f"Q{int(round(dc.peck_q * 1000))}")  # Fanuc Q in microns by default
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
                ctx.lines.append("M69")
            if b.c is not None:
                ctx.lines.append(f"G00 C{fmt_num(b.c)}")
                ctx.modal_c = b.c
            if b.brake_clamp is True:
                ctx.lines.append("M68")
            return

        if m == MotionType.ROUGH_CYCLE and b.rough_cycle:
            rc = b.rough_cycle
            is_type2 = getattr(rc, "cycle_type", "type1") == "type2"
            seq_idx = sum(1 for ln in ctx.lines if ln.startswith("G71 P"))
            p_num = 100 + seq_idx * 200
            q_num = p_num + 100
            if is_type2:
                ctx.lines.append(f"(G71 TYPE II - CONCAVE POCKETS: {int(getattr(rc, 'pocket_count', 1) or 1)})")
            ctx.lines.append(f"G71 U{fmt_num(rc.depth_of_cut)} R{fmt_num(rc.retract)}")
            ctx.lines.append(
                f"G71 P{p_num} Q{q_num} U{fmt_num(rc.allowance_x)} W{fmt_num(rc.allowance_z)} F{fmt_num(rc.feed)}"
            )
            pts = list(rc.profile_points)
            if len(pts) == 1:
                pts.append((pts[0][0], round(pts[0][1] - 0.1, 3)))
            for idx, (pr, pz) in enumerate(pts):
                if idx == 0:
                    if is_type2:
                        # Type II G71 requires BOTH X and Z words in the P-sequence start block
                        ctx.lines.append(f"N{p_num} G00 X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}")
                    else:
                        ctx.lines.append(f"N{p_num} G00 X{fmt_num(pr * diam_mult)}")
                        ctx.lines.append(f"G01 Z{fmt_num(pz)}")
                elif idx == len(pts) - 1:
                    ctx.lines.append(f"N{q_num} G01 X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}")
                else:
                    ctx.lines.append(f"G01 X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.THREAD_PASS and b.thread_cycle and b.thread_cycle.use_g76:
            tc = b.thread_cycle
            p_word = f"{tc.spring_passes:02d}00{int(tc.thread_angle_deg):02d}"
            q_min = int(round(tc.min_cut * 1000))
            p_depth = int(round(tc.depth * 1000))
            q_first = int(round(tc.first_cut * 1000))
            ctx.lines.append(f"G76 P{p_word} Q{q_min} R0.02")
            ctx.lines.append(
                f"G76 X{fmt_num(tc.minor_diameter)} Z{fmt_num(tc.z_end)} P{p_depth} Q{q_first} F{fmt_num(tc.pitch)}"
            )
            ctx.reset_motion_modals()
            return

        g_map = {
            MotionType.RAPID: "G00",
            MotionType.LINEAR: "G01",
            MotionType.ARC_CW: "G02",
            MotionType.ARC_CCW: "G03",
            MotionType.THREAD_PASS: "G32",
        }
        g_code = g_map.get(m)
        if not g_code:
            return

        words: list[str] = []
        if not ctx.wcs_emitted and not is_mill and m == MotionType.RAPID:
            words.append(ctx.wcs_code)
            ctx.wcs_emitted = True

        sync_mill_feed_mode(
            ctx,
            b.feed_mode,
            is_mill=is_mill,
            is_rapid=(m == MotionType.RAPID),
            words=words,
        )

        if g_code != ctx.modal_g or g_code == "G32":
            words.append(g_code)
            ctx.modal_g = g_code

        comp3d_norm = normalize_surface_normal(b.surface_normal)
        if b.surface_normal is not None and comp3d_norm is None and (b.comp_3d_mode in ("left", "right") or ctx.comp_3d_active):
            raise ValueError("3D cutter radius compensation surface_normal must be a non-zero finite vector")
        comp3d_d_reg: Optional[int] = None
        if b.comp_3d_mode in ("left", "right"):
            if comp3d_norm is None:
                comp3d_norm = (0.0, 0.0, 1.0)
            if not ctx.comp_3d_active or ctx.comp_3d_side != b.comp_3d_mode:
                words.append("G41.2" if b.comp_3d_mode == "left" else "G42.2")
                comp3d_d_reg = int(b.comp_3d_offset_register or b.tool_offset or b.tool_number or 1)
                ctx.comp_3d_active = True
                ctx.comp_3d_side = b.comp_3d_mode
                ctx.tnrc_active = True
        elif b.comp_3d_mode == "off" and ctx.comp_3d_active:
            words.append("G40")
            ctx.comp_3d_active = False
            ctx.tnrc_active = False
        elif b.comp_mode == "left":
            words.append("G41")
            ctx.tnrc_active = True
        elif b.comp_mode == "right":
            words.append("G42")
            ctx.tnrc_active = True
        elif b.comp_mode == "off":
            words.append("G40")
            ctx.tnrc_active = False
            ctx.comp_3d_active = False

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

        if m == MotionType.LINEAR and ctx.comp_3d_active and comp3d_norm is not None:
            words.append(f"I{fmt_num(comp3d_norm[0], 4)}")
            words.append(f"J{fmt_num(comp3d_norm[1], 4)}")
            words.append(f"K{fmt_num(comp3d_norm[2], 4)}")
        if comp3d_d_reg is not None:
            words.append(f"D{comp3d_d_reg:02d}")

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
            # ISO-6983: in G93 inverse-time mode F is non-modal and must be emitted on every feed block
            if ctx.modal_feed_mode == "G93" or ctx.modal_f is None or abs(fv - ctx.modal_f) > 1e-4 or m == MotionType.THREAD_PASS:
                words.append(f"F{fmt_num(fv)}")
                ctx.modal_f = fv

        if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
            words.append("M08")
            ctx.coolant_on = True

        if words:
            ctx.lines.append(" ".join(words))
