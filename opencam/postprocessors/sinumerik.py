"""Clean-room Siemens Sinumerik 840D sl Turn-Mill & Milling Postprocessor."""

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
    fmt_num,
    normalize_surface_normal,
    register_postprocessor,
    resolve_tap_rpm,
    restore_g94_if_g93,
    sanitize_comment,
    sync_mill_feed_mode,
    tilted_plane_zyx_angles,
)


def _map_sinumerik_wcs(raw_wcs: str) -> str:
    norm = " ".join(raw_wcs.strip().upper().split())
    if norm.startswith("G54.1"):
        parts = norm.split("P")
        p_idx = int(parts[1].strip()) if len(parts) > 1 and parts[1].strip().isdigit() else 1
        return f"G{506 + p_idx}"
    if norm == "G58":
        return "G505"
    if norm == "G59":
        return "G506"
    return norm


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
    display_name = "Siemens Sinumerik 840D sl (Turn-Mill, 5-Axis & Multi-Channel)"
    file_extension = ".mpf"

    @classmethod
    def default_config(cls) -> PostProcessorConfig:
        return PostProcessorConfig(
            arc_format="R",
            retract_mode="SUPA",
            use_line_numbers=False,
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
        mapped_wcs = _map_sinumerik_wcs(wcs_code)
        ctx = PostContext(machine=machine, wcs_code=mapped_wcs, config=cfg)
        is_mill = machine.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        diam_mult = 2.0 if machine.diameter_programming else 1.0

        ctx.lines.append(f";_N_P{setup_tp.program_number:04d}_MPF")
        ctx.lines.append(f"; {sanitize_comment(setup_tp.setup_name)}")
        for hdr in cfg.program_header_lines:
            ctx.lines.append(hdr)
        if is_mill:
            ctx.lines.append(f"G17 G71 G90 G94 {mapped_wcs}")
        else:
            ctx.lines.append(f"G18 G71 G90 G95 DIAMON {mapped_wcs}")

        first_tool = True
        for op in setup_tp.operations:
            for b in op.blocks:
                self._emit_block(ctx, b, is_mill=is_mill, diam_mult=diam_mult, is_first_tool=first_tool)
                if b.motion == MotionType.TOOL_CHANGE:
                    first_tool = False
            if ctx.tnrc_active or ctx.comp_3d_active:
                ctx.lines.append("G40")
                if ctx.comp_3d_active:
                    ctx.lines.append("CUT2DF")
                ctx.tnrc_active = False
                ctx.comp_3d_active = False
            if ctx.modal_feed_mode == "G93":
                ctx.lines.append("G94")
                ctx.modal_feed_mode = "G94"
                ctx.modal_f = None
            if ctx.polar_active:
                ctx.lines.append("TRAFOOF")
                if not is_mill:
                    ctx.lines.append("DIAMON")
                ctx.lines.append("G18")
                ctx.polar_active = False
            if ctx.rtcp_active:
                ctx.lines.append("TRAFOOF")
                ctx.rtcp_active = False
            if ctx.tilted_plane_active:
                ctx.lines.append("CYCLE800()")
                ctx.tilted_plane_active = False
            if ctx.smoothing_active:
                ctx.lines.append("CYCLE832()")
                ctx.smoothing_active = False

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

        if is_mill:
            ctx.lines.append("G53 G0 Z0." if cfg.retract_mode == "G53" else "SUPA G0 Z200.")
        else:
            if cfg.retract_mode == "G53":
                ctx.lines.append("G53 G0 X0.")
                ctx.lines.append("G53 G0 Z0.")
            else:
                ctx.lines.append("SUPA G0 X240.")
                ctx.lines.append("SUPA G0 Z200.")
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
            sinu_wcs = _map_sinumerik_wcs(b.wcs_code)
            ctx.wcs_code = sinu_wcs
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            if not (not b.comment and ctx.lines and ctx.lines[-1] == f"G90 {sinu_wcs}"):
                ctx.lines.append(f"G90 {sinu_wcs}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TOOL_CHANGE:
            if b.wcs_code:
                ctx.wcs_code = _map_sinumerik_wcs(b.wcs_code)
            if not is_first_tool:
                if ctx.tnrc_active or ctx.comp_3d_active:
                    ctx.lines.append("G40")
                    if ctx.comp_3d_active:
                        ctx.lines.append("CUT2DF")
                    ctx.tnrc_active = False
                    ctx.comp_3d_active = False
                if ctx.modal_feed_mode == "G93":
                    ctx.lines.append("G94")
                    ctx.modal_feed_mode = "G94"
                    ctx.modal_f = None
                if ctx.coolant_on:
                    ctx.lines.append("M9")
                    ctx.coolant_on = False
                if ctx.live_spindle_on:
                    ctx.lines.append("M5")
                    ctx.lines.append("SETMS(1)")
                    ctx.live_spindle_on = False
                if not b.live_tool and ctx.c_axis_engaged:
                    ctx.c_axis_engaged = False
                if b.live_tool and ctx.spindle_on:
                    ctx.lines.append("M5")
                    ctx.spindle_on = False

            tnum = b.tool_number or 1
            toff = b.tool_offset or 1
            if not is_mill:
                if ctx.config.retract_mode == "G53":
                    ctx.lines.append("G53 G0 X0.")
                    ctx.lines.append("G53 G0 Z0.")
                else:
                    ctx.lines.append("SUPA G0 X240.")
                    ctx.lines.append("SUPA G0 Z180.")
            ctx.lines.append(f'T="T{tnum:02d}" D{toff}')
            ctx.lines.append("M6")
            if b.comment:
                ctx.lines.append(f"; {sanitize_comment(b.comment)}")
            if b.feed_mode == "G98":
                ctx.lines.append("G94")
            elif b.feed_mode == "G99":
                ctx.lines.append("G95")
            if b.live_tool and not is_mill:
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
            elif b.spindle_mode == SpindleMode.LIVE and not is_mill:
                mcode = "M3" if (b.spindle_dir or "CW") == "CW" else "M4"
                rpm_val = int(round(b.spindle_speed or 3000))
                ctx.lines.append(f"G97 S{rpm_val} {mcode}")
                ctx.live_spindle_on = True
                ctx.spindle_rpm = float(rpm_val)
            elif b.spindle_mode == SpindleMode.RPM or (b.spindle_mode == SpindleMode.LIVE and is_mill):
                mcode = "M3" if (b.spindle_dir or "CW") == "CW" else "M4"
                rpm_val = int(round(b.spindle_speed or 1000))
                ctx.lines.append(f"G97 S{rpm_val} {mcode}")
                ctx.spindle_on = True
                ctx.spindle_rpm = float(rpm_val)
            elif b.spindle_mode == SpindleMode.STOP:
                ctx.lines.append("M5")
                ctx.spindle_on = False
                ctx.live_spindle_on = False
                ctx.spindle_rpm = 0.0
            return

        if m == MotionType.RTCP_ON:
            if not ctx.rtcp_active:
                ctx.lines.append("TRAORI")
                ctx.lines.append("ORIWKS")
                ctx.lines.append("ORIVECT")
                ctx.rtcp_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.RTCP_OFF:
            if ctx.rtcp_active:
                ctx.lines.append("TRAFOOF")
                ctx.rtcp_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.TILTED_PLANE_ON:
            ox = b.x if b.x is not None else 0.0
            oy = b.y if b.y is not None else 0.0
            oz = b.z if b.z is not None else 0.0
            rz, ry, rx = tilted_plane_zyx_angles(b.tool_axis, b.a, b.b, b.c, ctx.machine.five_axis_kinematics)
            swivel = "HEAD" if ctx.machine.five_axis_kinematics == "B_HEAD_TURNMILL" else "TABLE"
            if not is_mill:
                ctx.lines.append("DIAMOF")
                ctx.lines.append("G17")
            ctx.lines.append(
                f'CYCLE800(1,"{swivel}",100000,57,{fmt_num(ox)},{fmt_num(oy)},{fmt_num(oz)},'
                f'{fmt_num(rz)},{fmt_num(ry)},{fmt_num(rx)},0,0,0,1,100,1)'
            )
            ctx.tilted_plane_active = True
            ctx.reset_motion_modals()
            return

        if m == MotionType.TILTED_PLANE_OFF:
            if ctx.tilted_plane_active:
                ctx.lines.append("CYCLE800()")
                if not is_mill:
                    ctx.lines.append("DIAMON")
                    ctx.lines.append("G18")
                ctx.tilted_plane_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.SUBSPINDLE_SYNC:
            act = b.subspindle_action or ""
            if act == "sync_on":
                rpm = int(round(b.spindle_speed or 800))
                ctx.lines.append('COUPDEF(S2,S1,1,1,"NOC","DV")')
                ctx.lines.append("COUPON(S2,S1,0)")
                ctx.lines.append(f"S1={rpm} M1=3")
            elif act == "clamp":
                ctx.lines.append("M110")
            elif act == "unclamp_main":
                ctx.lines.append("M11")
            elif act == "sync_off":
                ctx.lines.append("COUPOF(S2,S1)")
            ctx.reset_motion_modals()
            return

        if m == MotionType.CHANNEL_SYNC:
            code = int(b.sync_code or 1)
            ctx.lines.append(f"WAITM({code},1,2)")
            return

        if m == MotionType.SMOOTHING_ON:
            if ctx.config.hsm_smoothing_enabled and not ctx.smoothing_active:
                mode = b.smoothing_mode or ctx.config.hsm_mode
                m_code = {"rough": 112003, "semi": 112002, "finish": 112001}.get(mode, 112001)
                tol = b.smoothing_tolerance if b.smoothing_tolerance is not None else ctx.config.hsm_tolerance_mm
                ctx.lines.append(f"CYCLE832({fmt_num(tol, 4)}, {m_code}, 1)")
                ctx.smoothing_active = True
            return

        if m == MotionType.SMOOTHING_OFF:
            if ctx.smoothing_active:
                ctx.lines.append("CYCLE832()")
                ctx.smoothing_active = False
            return

        if m == MotionType.POLAR_ON:
            if not ctx.polar_active:
                ctx.lines.append("TRANSMIT")
                if not is_mill:
                    ctx.lines.append("DIAMOF")
                ctx.lines.append("G17")
                ctx.polar_active = True
                ctx.reset_motion_modals()
            return

        if m == MotionType.POLAR_OFF:
            if ctx.tnrc_active or ctx.comp_3d_active:
                ctx.lines.append("G40")
                if ctx.comp_3d_active:
                    ctx.lines.append("CUT2DF")
                ctx.tnrc_active = False
                ctx.comp_3d_active = False
            if ctx.modal_feed_mode == "G93":
                ctx.lines.append("G94")
                ctx.modal_feed_mode = "G94"
                ctx.modal_f = None
            if ctx.polar_active:
                ctx.lines.append("TRAFOOF")
                if not is_mill:
                    ctx.lines.append("DIAMON")
                ctx.lines.append("G18")
                ctx.polar_active = False
                ctx.reset_motion_modals()
            return

        if m == MotionType.DRILL_CYCLE and b.drill_cycle:
            restore_g94_if_g93(ctx)
            dc = b.drill_cycle
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                ctx.lines.append("M8")
                ctx.coolant_on = True
            if not is_mill and not ctx.tilted_plane_active:
                ctx.lines.append("G17")
            if (is_mill or ctx.tilted_plane_active) and (b.x is not None or b.y is not None):
                pos_words = ["G00"]
                if b.x is not None:
                    pos_words.append(f"X{fmt_num(b.x)}")
                if b.y is not None:
                    pos_words.append(f"Y{fmt_num(b.y)}")
                ctx.lines.append(" ".join(pos_words))
            ctx.lines.append(f"F{fmt_num(dc.feed)}")
            # Sinumerik CYCLE83(RTP, RFP, SDIS, DP, DPR, FDEP, FDPR, DAM, DTB, DTS, FRF, VARI)
            # FDEP must be negative (below RFP=0) and DAM=0 when MDEP is omitted
            fdep = -abs(dc.peck_q) if dc.z_bottom < 0.0 else abs(dc.peck_q)
            ctx.lines.append(
                f"CYCLE83({fmt_num(dc.r_plane)},0.,2.,{fmt_num(dc.z_bottom)},,{fmt_num(fdep)},,0,0,0,1,1)"
            )
            if not is_mill and not ctx.tilted_plane_active:
                ctx.lines.append("G18")
            ctx.reset_motion_modals()
            return

        if m == MotionType.TAP_CYCLE and b.tap_cycle:
            restore_g94_if_g93(ctx)
            tc = b.tap_cycle
            if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
                ctx.lines.append("M8")
                ctx.coolant_on = True
            if (is_mill or ctx.tilted_plane_active) and (b.x is not None or b.y is not None):
                pos_words = ["G00"]
                if b.x is not None:
                    pos_words.append(f"X{fmt_num(b.x)}")
                if b.y is not None:
                    pos_words.append(f"Y{fmt_num(b.y)}")
                ctx.lines.append(" ".join(pos_words))
            dir_code = 3 if tc.right_hand else 4
            eff_tap_rpm = resolve_tap_rpm(tc.rpm, ctx)
            ctx.spindle_rpm = float(eff_tap_rpm)
            ctx.lines.append(
                f"CYCLE84({fmt_num(tc.r_plane)},0.,2.,{fmt_num(tc.z_bottom)},,0,{dir_code},,{fmt_num(tc.pitch)},0,{eff_tap_rpm},{eff_tap_rpm})"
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
            pts = rc.profile_points
            if getattr(rc, "cycle_type", "type1") == "type2" and pts:
                # Sinumerik 840D native CYCLE95 for non-monotonic concave OD pockets (no undercut plunge)
                c95_idx = sum(1 for ln in ctx.lines if ln.startswith("CYCLE95(")) + 1
                sub_name = f"CONTOUR_OD_{c95_idx}"
                end_name = f"END_{sub_name}"
                allow_r = rc.allowance_x / 2.0
                allow_z = rc.allowance_z
                ctx.lines.append(
                    f"; CYCLE95 concave pocket roughing (pockets={int(getattr(rc, 'pocket_count', 1) or 1)})"
                )
                ctx.lines.append(
                    f'CYCLE95("{sub_name}",{fmt_num(rc.depth_of_cut)},{fmt_num(allow_r)},'
                    f"{fmt_num(allow_z)},{fmt_num(rc.allowance_x / 2.0)},{fmt_num(rc.feed)},"
                    f"{fmt_num(rc.feed)},{fmt_num(rc.feed * 0.6)},1,0.5,0.5,0.0)"
                )
                ctx.lines.append(f"GOTOF {end_name}")
                ctx.lines.append(f"{sub_name}:")
                for idx, (pr, pz) in enumerate(pts):
                    tag = "G0" if idx == 0 else "G1"
                    ctx.lines.append(f"{tag} X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}")
                ctx.lines.append("M17")
                ctx.lines.append(f"{end_name}:")
                ctx.reset_motion_modals()
                return
            ctx.lines.append(f"; Rough turning passes ap={fmt_num(rc.depth_of_cut)} F={fmt_num(rc.feed)}")
            if pts:
                allow_r = rc.allowance_x / 2.0
                allow_z = rc.allowance_z
                offset_pts = [(round(pr + allow_r, 3), round(min(0.3, pz + allow_z), 3)) for pr, pz in pts]
                z_start = round(ctx.modal_z if ctx.modal_z is not None else 1.0, 3)
                z_min_lim = min(p[1] for p in offset_pts)
                start_r = max(
                    (ctx.modal_x / diam_mult) - 1.0 if ctx.modal_x is not None else 0.0,
                    max(p[0] for p in offset_pts),
                )
                min_r = min(p[0] for p in offset_pts)
                ap = max(rc.depth_of_cut, 0.2)
                cur_r = start_r
                first_pass = True
                while cur_r > min_r + 0.05:
                    next_r = max(min_r, round(cur_r - ap, 3))
                    z_hit = z_min_lim
                    for k in range(len(offset_pts) - 1):
                        r0, z0 = offset_pts[k]
                        r1, z1 = offset_pts[k + 1]
                        if r0 >= next_r - 1e-6:
                            z_hit = min(z_start, z0)
                            break
                        if r1 >= next_r - 1e-6:
                            frac = 0.0 if abs(r1 - r0) < 1e-9 else (next_r - r0) / (r1 - r0)
                            z_hit = min(z_start, z0 + frac * (z1 - z0))
                            break
                    if z_hit < z_start - 0.1:
                        ctx.lines.append(f"G0 X{fmt_num(next_r * diam_mult)} Z{fmt_num(z_start)}")
                        fword = f" F{fmt_num(rc.feed)}" if first_pass else ""
                        ctx.lines.append(f"G1 Z{fmt_num(z_hit)}{fword}")
                        ctx.lines.append(
                            f"G1 X{fmt_num((cur_r + rc.retract * 0.5) * diam_mult)} Z{fmt_num(z_hit + rc.retract * 0.5)}"
                        )
                        ctx.lines.append(f"G0 Z{fmt_num(z_start)}")
                        first_pass = False
                    cur_r = next_r
                p0 = offset_pts[0]
                ctx.lines.append(f"G0 X{fmt_num(max(0.0, p0[0] - 0.5) * diam_mult)} Z{fmt_num(z_start)}")
                for idx, (pr, pz) in enumerate(offset_pts):
                    fword = f" F{fmt_num(rc.feed)}" if (first_pass and idx == 0) else ""
                    ctx.lines.append(f"G1 X{fmt_num(pr * diam_mult)} Z{fmt_num(pz)}{fword}")
                last_r, last_z = offset_pts[-1]
                ctx.lines.append(f"G1 X{fmt_num((max(last_r, start_r) + 1.0) * diam_mult)} Z{fmt_num(last_z)}")
            ctx.reset_motion_modals()
            return

        if m == MotionType.THREAD_PASS and b.thread_cycle and b.thread_cycle.use_g76:
            tc = b.thread_cycle
            nrc = max(4, int(round(tc.depth / max(tc.first_cut, 0.08))))
            nid = max(1, int(tc.spring_passes))
            app = round(min(2.0, max(1.0, abs(tc.z_start))), 2)
            ctx.lines.append(
                f"CYCLE97({fmt_num(tc.pitch)},,{fmt_num(tc.z_start)},{fmt_num(tc.z_end)},"
                f"{fmt_num(tc.major_diameter)},{fmt_num(tc.major_diameter)},{fmt_num(app)},2,"
                f"{fmt_num(tc.depth)},0.02,{int(tc.thread_angle_deg // 2)},0,{nrc},{nid},3,1)"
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

        comp3d_norm = normalize_surface_normal(b.surface_normal)
        if b.surface_normal is not None and comp3d_norm is None and (b.comp_3d_mode in ("left", "right") or ctx.comp_3d_active):
            raise ValueError("3D cutter radius compensation surface_normal must be a non-zero finite vector")
        emit_cut2df_after = False
        if b.comp_3d_mode in ("left", "right"):
            if comp3d_norm is None:
                comp3d_norm = (0.0, 0.0, 1.0)
            if not ctx.comp_3d_active or ctx.comp_3d_side != b.comp_3d_mode:
                if not ctx.comp_3d_active:
                    ctx.lines.append("CUT3DF")
                words.append("G41" if b.comp_3d_mode == "left" else "G42")
                ctx.comp_3d_active = True
                ctx.comp_3d_side = b.comp_3d_mode
                ctx.tnrc_active = True
        elif b.comp_3d_mode == "off" and ctx.comp_3d_active:
            words.append("G40")
            ctx.comp_3d_active = False
            ctx.tnrc_active = False
            emit_cut2df_after = True
        elif b.comp_mode == "left":
            words.append("G41")
            ctx.tnrc_active = True
        elif b.comp_mode == "right":
            words.append("G42")
            ctx.tnrc_active = True
        elif b.comp_mode == "off":
            words.append("G40")
            if ctx.comp_3d_active:
                emit_cut2df_after = True
            ctx.tnrc_active = False
            ctx.comp_3d_active = False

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

        if not ctx.polar_active:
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
            words.append(f"A4={fmt_num(comp3d_norm[0], 4)}")
            words.append(f"B4={fmt_num(comp3d_norm[1], 4)}")
            words.append(f"C4={fmt_num(comp3d_norm[2], 4)}")

        if m in {MotionType.ARC_CW, MotionType.ARC_CCW}:
            in_g18 = not is_mill and not ctx.polar_active and not ctx.tilted_plane_active
            has_ijk = b.i is not None or b.j is not None or (in_g18 and b.k is not None)
            if ctx.config.arc_format == "IJ" and has_ijk:
                words.append(f"I={fmt_num(b.i or 0.0)}")
                if in_g18:
                    words.append(f"K={fmt_num(b.k or 0.0)}")
                else:
                    words.append(f"J={fmt_num(b.j or 0.0)}")
            elif b.r is not None:
                words.append(f"CR={fmt_num(b.r)}")
            elif has_ijk:
                words.append(f"I={fmt_num(b.i or 0.0)}")
                if in_g18:
                    words.append(f"K={fmt_num(b.k or 0.0)}")
                else:
                    words.append(f"J={fmt_num(b.j or 0.0)}")

        if m == MotionType.THREAD_PASS and b.feed is not None:
            words.append(f"K{fmt_num(b.feed)}")
        elif b.feed is not None and m != MotionType.RAPID:
            fv = round(b.feed, 3)
            if ctx.modal_feed_mode == "G93" or ctx.modal_f is None or abs(fv - ctx.modal_f) > 1e-4:
                words.append(f"F{fmt_num(fv)}")
                ctx.modal_f = fv

        if b.coolant == CoolantMode.FLOOD and not ctx.coolant_on:
            words.append("M8")
            ctx.coolant_on = True

        if words:
            ctx.lines.append(" ".join(words))
        if emit_cut2df_after:
            ctx.lines.append("CUT2DF")
