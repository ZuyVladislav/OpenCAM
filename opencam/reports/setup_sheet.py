"""Industrial CNC Setup Sheet generator (strict B&W printable HTML/PDF + JSON contract).

Zero external network/CDN dependencies. Designed for shop-floor printing and Save as PDF.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from pydantic import BaseModel, Field

from opencam import __version__
from opencam.models.cldata import SetupToolpath
from opencam.models.machines import MachineProfile, get_machine_profile
from opencam.models.materials import MaterialSpec, get_material
from opencam.models.project import OperationSpec, ProjectSpec, SetupSpec, StockKind
from opencam.models.tools import HolderSpec, ToolSpec, compute_cutting_conditions
from opencam.postprocessors.verifier import GCodeVerificationReport


class SetupSheetToolRow(BaseModel):
    tool_id: str
    number: int
    offset: int
    turret_station: int
    name: str
    category: str
    diameter_mm: float
    nose_radius_mm: float
    width_mm: float
    overall_length_mm: float
    flute_length_mm: float
    holder_name: str
    holder_taper: str
    holder_gauge_length_mm: Optional[float] = None
    max_rpm: int
    live_tool: bool = False


class SetupSheetOpRow(BaseModel):
    index: int
    operation_id: str
    name: str
    kind: str
    enabled: bool
    tool_code: str
    tool_name: str
    vc_m_min: float
    spindle_rpm: int
    feed_value: float
    feed_unit: str
    feed_mode: str
    cutting_power_kw: float
    spindle_power_limit_kw: float
    power_utilization_pct: float
    spindle_overload: bool = False
    cutting_force_n: float
    mrr_cm3_min: float
    cutting_length_mm: float
    estimated_time_sec: float
    block_count: int
    warnings: list[str] = Field(default_factory=list)


class SetupSheetSafetySummary(BaseModel):
    gcode_checked: bool = False
    gcode_valid: Optional[bool] = None
    gcode_line_count: int = 0
    tool_changes: int = 0
    arcs_count: int = 0
    cycles_detected: list[str] = Field(default_factory=list)
    tnrc_balanced: Optional[bool] = None
    polar_balanced: Optional[bool] = None
    rtcp_balanced: Optional[bool] = None
    tilted_plane_balanced: Optional[bool] = None
    hsm_balanced: Optional[bool] = None
    coolant_balanced: Optional[bool] = None
    has_safe_retract: Optional[bool] = None
    has_program_end: Optional[bool] = None
    gcode_error_count: int = 0
    gcode_warning_count: int = 0
    simulation_checked: bool = False
    collision_free: Optional[bool] = None
    collision_count: int = 0
    collision_messages: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class SetupSheetSetupData(BaseModel):
    setup_id: str
    setup_name: str
    program_number: int
    wcs_code: str
    wcs_origin_z: float
    part_z_length: float
    flipped: bool
    chuck_z_limit: Optional[float] = None
    material_key: str
    material_name: str
    material_gost: str
    material_iso_group: str
    material_hardness_hb: int
    stock_kind: str
    stock_summary: str
    face_allowance_mm: float
    total_cutting_length_mm: float
    total_time_sec: float
    operations: list[SetupSheetOpRow] = Field(default_factory=list)
    safety: SetupSheetSafetySummary = Field(default_factory=SetupSheetSafetySummary)


class SetupSheetData(BaseModel):
    schema_version: str = "1.0"
    generated_at_utc: str
    opencam_version: str = __version__
    project_name: str
    part_filename: str
    machine_key: str
    machine_name: str
    machine_manufacturer: str
    controller_dialect: str
    spindle_max_rpm: int
    live_tool_max_rpm: int
    spindle_power_kw: float
    units: str
    total_time_sec: float
    total_cutting_length_mm: float
    tools: list[SetupSheetToolRow] = Field(default_factory=list)
    setups: list[SetupSheetSetupData] = Field(default_factory=list)


def _format_time_mm_ss(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f} ({sec:.1f} s)"


def _format_stock_summary(setup: SetupSpec) -> str:
    st = setup.stock
    if st.kind == StockKind.BOX:
        return f"Box {st.width:g} x {st.depth:g} x {st.height:g} mm"
    if st.kind == StockKind.HEX_BAR:
        base = f"Hex bar S{st.diameter:g} x {st.length:g} mm"
    else:
        base = f"Cylinder D{st.diameter:g} x {st.length:g} mm"
    if st.inner_diameter > 0.0:
        base += f", ID {st.inner_diameter:g} mm"
    if st.face_allowance > 0.0:
        base += f" (face +{st.face_allowance:g} mm)"
    return base


def _estimate_ap_mm(op: OperationSpec) -> float:
    p = op.params or {}
    for key in ("depth_of_cut", "z_step", "step_z", "ap_mm"):
        val = p.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    if "finish" in op.kind.value:
        return 0.4
    return 2.0


def _resolve_material(material_key: str, materials: Optional[Mapping[str, MaterialSpec]]) -> MaterialSpec:
    k = material_key.strip().lower()
    if materials and k in materials:
        return materials[k]
    return get_material(k)


def _resolve_machine_safe(project: ProjectSpec, machine: Optional[MachineProfile]) -> MachineProfile:
    if machine is not None:
        return machine
    try:
        return get_machine_profile(project.machine_key)
    except KeyError:
        return get_machine_profile("haas_sl30")


def _build_safety_summary(
    sim: Any,
    rep: Optional[GCodeVerificationReport],
) -> SetupSheetSafetySummary:
    summary = SetupSheetSafetySummary()
    if rep is not None:
        summary.gcode_checked = True
        summary.gcode_valid = rep.valid
        summary.gcode_line_count = rep.line_count
        summary.tool_changes = rep.tool_changes
        summary.arcs_count = rep.arcs_count
        summary.cycles_detected = list(rep.cycles_detected)
        summary.tnrc_balanced = rep.tnrc_balanced
        summary.polar_balanced = rep.polar_balanced
        summary.rtcp_balanced = rep.rtcp_balanced
        summary.tilted_plane_balanced = rep.tilted_plane_balanced
        summary.hsm_balanced = rep.hsm_balanced
        summary.coolant_balanced = rep.coolant_balanced
        summary.has_safe_retract = rep.has_safe_retract
        summary.has_program_end = rep.has_program_end
        summary.gcode_error_count = sum(1 for i in rep.issues if i.severity == "error")
        summary.gcode_warning_count = sum(1 for i in rep.issues if i.severity == "warning")
        summary.issues = [f"[{i.severity.upper()}] L{i.line} {i.code}: {i.message}" for i in rep.issues]

    if sim is not None:
        summary.simulation_checked = True
        collision_free = bool(getattr(sim, "collision_free", True))
        collisions = list(getattr(sim, "collisions", []) or [])
        summary.collision_free = collision_free
        summary.collision_count = len(collisions)
        for c in collisions:
            if isinstance(c, dict):
                code = c.get("code", "COLLISION")
                op_id = c.get("operation_id", "")
                msg = c.get("message", "")
            else:
                code = getattr(c, "code", "COLLISION")
                op_id = getattr(c, "operation_id", "")
                msg = getattr(c, "message", "")
            summary.collision_messages.append(f"{code} ({op_id}): {msg}")

    return summary


def build_setup_sheet_data(
    project: ProjectSpec,
    toolpaths: Mapping[str, SetupToolpath],
    simulations: Optional[Mapping[str, Any]] = None,
    gcode_reports: Optional[Mapping[str, GCodeVerificationReport]] = None,
    *,
    setup_id: Optional[str] = None,
    machine: Optional[MachineProfile] = None,
    materials: Optional[Mapping[str, MaterialSpec]] = None,
    holders: Optional[Mapping[str, HolderSpec]] = None,
) -> SetupSheetData:
    """Build structured JSON-serializable setup sheet model from project state."""
    mach = _resolve_machine_safe(project, machine)
    sims = simulations or {}
    reps = gcode_reports or {}
    holder_map = holders or {}

    selected_setups = [s for s in project.setups if not setup_id or s.id == setup_id]
    used_tool_ids: set[str] = {
        op.tool_id for s in selected_setups for op in s.operations
    }
    tools_to_show: list[ToolSpec] = [t for t in project.tools if t.id in used_tool_ids]
    if not tools_to_show:
        tools_to_show = list(project.tools)

    tool_rows: list[SetupSheetToolRow] = []
    for t in sorted(tools_to_show, key=lambda x: (x.number, x.offset)):
        h = holder_map.get(t.holder_id) if t.holder_id else None
        mach_rpm = mach.live_tool_max_rpm if t.live_tool else mach.spindle_max_rpm
        max_rpm = min(mach_rpm, h.max_rpm) if h is not None else mach_rpm
        tool_rows.append(
            SetupSheetToolRow(
                tool_id=t.id,
                number=t.number,
                offset=t.offset,
                turret_station=t.turret_station,
                name=t.name,
                category=t.category.value,
                diameter_mm=t.diameter,
                nose_radius_mm=t.nose_radius,
                width_mm=t.width,
                overall_length_mm=t.overall_length,
                flute_length_mm=t.flute_length,
                holder_name=h.name if h is not None else f"Standard {t.holder_size:g} mm",
                holder_taper=h.taper if h is not None else "-",
                holder_gauge_length_mm=h.gauge_length_mm if h is not None else None,
                max_rpm=max_rpm,
                live_tool=t.live_tool,
            )
        )

    tool_by_id = {t.id: t for t in project.tools}
    setup_rows: list[SetupSheetSetupData] = []
    total_time = 0.0
    total_cut_len = 0.0

    for s in selected_setups:
        mat = _resolve_material(s.stock.material, materials)
        stp = toolpaths.get(s.id)
        tp_by_op_id = {op_tp.operation_id: op_tp for op_tp in (stp.operations if stp else [])}
        op_rows: list[SetupSheetOpRow] = []

        for idx, op in enumerate(s.operations, start=1):
            t = tool_by_id.get(op.tool_id)
            tp = tp_by_op_id.get(op.id)
            if t is None:
                continue
            ref_d = t.diameter if t.live_tool or t.category.value in {"drill", "tap", "endmill", "ballmill", "engraver"} else s.stock.diameter
            cond = op.cutting
            if cond is None:
                cond = compute_cutting_conditions(
                    tool=t,
                    material=s.stock.material,
                    diameter_mm=max(ref_d, 1.0),
                    max_rpm=mach.live_tool_max_rpm if t.live_tool else mach.spindle_max_rpm,
                    ap_mm=_estimate_ap_mm(op),
                    spindle_power_kw=mach.spindle_power_kw,
                    material_spec=mat,
                )
            if cond.feed_mode == "G98":
                feed_val, feed_unit = cond.feed_per_min, "mm/min"
            else:
                feed_val, feed_unit = cond.feed_per_rev, "mm/rev"

            warns = list(cond.warnings)
            if tp and tp.warnings:
                warns.extend(tp.warnings)

            op_rows.append(
                SetupSheetOpRow(
                    index=idx,
                    operation_id=op.id,
                    name=op.name,
                    kind=op.kind.value,
                    enabled=op.enabled,
                    tool_code=f"T{t.number:02d}{t.offset:02d}",
                    tool_name=t.name,
                    vc_m_min=cond.surface_speed_m_min,
                    spindle_rpm=cond.rpm,
                    feed_value=feed_val,
                    feed_unit=feed_unit,
                    feed_mode=cond.feed_mode,
                    cutting_power_kw=cond.cutting_power_kw,
                    spindle_power_limit_kw=cond.spindle_power_limit_kw,
                    power_utilization_pct=cond.power_utilization_pct,
                    spindle_overload=cond.spindle_overload,
                    cutting_force_n=cond.cutting_force_n,
                    mrr_cm3_min=cond.mrr_cm3_min,
                    cutting_length_mm=tp.cutting_length_mm if (tp and op.enabled) else 0.0,
                    estimated_time_sec=tp.estimated_time_sec if (tp and op.enabled) else 0.0,
                    block_count=len(tp.blocks) if (tp and op.enabled) else 0,
                    warnings=warns,
                )
            )

        s_time = stp.total_time_sec if stp else 0.0
        s_len = stp.total_cutting_length_mm if stp else 0.0
        total_time += s_time
        total_cut_len += s_len

        rep = reps.get(s.id) or reps.get(f"{s.id}:{project.postprocessor}")
        sim = sims.get(s.id)
        safety = _build_safety_summary(sim, rep)

        setup_rows.append(
            SetupSheetSetupData(
                setup_id=s.id,
                setup_name=s.name,
                program_number=s.program_number,
                wcs_code=s.wcs.code,
                wcs_origin_z=s.wcs.origin_z,
                part_z_length=s.wcs.part_z_length,
                flipped=s.wcs.flipped,
                chuck_z_limit=s.wcs.chuck_z_limit if mach.chuck is not None else None,
                material_key=mat.key,
                material_name=mat.name,
                material_gost=mat.gost_grade,
                material_iso_group=mat.iso_group,
                material_hardness_hb=mat.hardness_hb,
                stock_kind=s.stock.kind.value,
                stock_summary=_format_stock_summary(s),
                face_allowance_mm=s.stock.face_allowance,
                total_cutting_length_mm=round(s_len, 2),
                total_time_sec=round(s_time, 2),
                operations=op_rows,
                safety=safety,
            )
        )

    part_filename = Path(project.part_file).name if project.part_file else "-"
    return SetupSheetData(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        project_name=project.name,
        part_filename=part_filename,
        machine_key=mach.key,
        machine_name=mach.name,
        machine_manufacturer=mach.manufacturer,
        controller_dialect=project.postprocessor.upper(),
        spindle_max_rpm=mach.spindle_max_rpm,
        live_tool_max_rpm=mach.live_tool_max_rpm,
        spindle_power_kw=mach.spindle_power_kw,
        units=project.units,
        total_time_sec=round(total_time, 2),
        total_cutting_length_mm=round(total_cut_len, 2),
        tools=tool_rows,
        setups=setup_rows,
    )


def _bool_label(val: Optional[bool], ok_text: str = "OK", fail_text: str = "FAIL") -> str:
    if val is None:
        return "N/A"
    return ok_text if val else fail_text


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def generate_setup_sheet_html(
    project: ProjectSpec,
    toolpaths: Mapping[str, SetupToolpath],
    simulations: Optional[Mapping[str, Any]] = None,
    gcode_reports: Optional[Mapping[str, GCodeVerificationReport]] = None,
    *,
    setup_id: Optional[str] = None,
    machine: Optional[MachineProfile] = None,
    materials: Optional[Mapping[str, MaterialSpec]] = None,
    holders: Optional[Mapping[str, HolderSpec]] = None,
) -> str:
    """Render a strict classic B&W printable CNC Setup Sheet HTML document."""
    data = build_setup_sheet_data(
        project,
        toolpaths,
        simulations=simulations,
        gcode_reports=gcode_reports,
        setup_id=setup_id,
        machine=machine,
        materials=materials,
        holders=holders,
    )

    tool_rows_html = "\n".join(
        f"""
        <tr>
          <td class="num">T{t.number:02d}</td>
          <td class="num">{t.offset:02d}</td>
          <td class="num">{t.turret_station}</td>
          <td>{_esc(t.name)}</td>
          <td>{_esc(t.category)}</td>
          <td class="num">{t.diameter_mm:g}</td>
          <td class="num">{t.nose_radius_mm:g}</td>
          <td class="num">{t.overall_length_mm:g}</td>
          <td>{_esc(t.holder_name)}{f" ({_esc(t.holder_taper)}, L={t.holder_gauge_length_mm:g})" if t.holder_gauge_length_mm else ""}</td>
          <td class="num">{t.max_rpm}</td>
        </tr>"""
        for t in data.tools
    ) or '<tr><td colspan="10" class="center">No tools defined</td></tr>'

    setups_overview_rows = "\n".join(
        f"""
        <tr>
          <td><strong>{_esc(s.setup_name)}</strong> (O{s.program_number})</td>
          <td class="center">{_esc(s.wcs_code)}</td>
          <td>{_esc(s.material_gost)} [ISO {_esc(s.material_iso_group)}]</td>
          <td>{_esc(s.stock_summary)}</td>
          <td class="num">{f"{s.chuck_z_limit:g} mm" if s.chuck_z_limit is not None else "-"}</td>
          <td class="num">{_esc(_format_time_mm_ss(s.total_time_sec))}</td>
        </tr>"""
        for s in data.setups
    )

    setups_detail_html: list[str] = []
    for s in data.setups:
        op_rows = "\n".join(
            f"""
            <tr class="{'disabled-row' if not op.enabled else ''}">
              <td class="num">{op.index}</td>
              <td>{_esc(op.name)}<div class="sub">{_esc(op.kind)}{' [OFF]' if not op.enabled else ''}</div></td>
              <td class="center mono">{_esc(op.tool_code)}</td>
              <td class="mono">{op.vc_m_min:g} / {op.spindle_rpm} / {op.feed_value:g} {op.feed_unit}</td>
              <td class="num mono">{op.cutting_power_kw:.2f} / {op.spindle_power_limit_kw:.1f} ({op.power_utilization_pct:.0f}%){' !' if op.spindle_overload else ''}</td>
              <td class="num">{op.cutting_length_mm:.1f}</td>
              <td class="num">{op.estimated_time_sec:.1f}</td>
              <td class="num">{op.block_count}</td>
            </tr>"""
            for op in s.operations
        ) or '<tr><td colspan="8" class="center">No operations</td></tr>'

        saf = s.safety
        gc_status = "NOT CHECKED" if not saf.gcode_checked else ("PASS" if saf.gcode_valid else "FAIL")
        col_status = (
            "NOT RUN"
            if not saf.simulation_checked
            else ("0 collisions (PASS)" if saf.collision_free else f"{saf.collision_count} collision(s) (FAIL)")
        )
        cycles_text = ", ".join(saf.cycles_detected) if saf.cycles_detected else "Linear / basic"
        issues_list = saf.collision_messages + saf.issues
        issues_html = ""
        if issues_list:
            items = "".join(f"<li>{_esc(msg)}</li>" for msg in issues_list[:15])
            issues_html = f'<div class="issues"><strong>Notes / Alerts:</strong><ul>{items}</ul></div>'

        setups_detail_html.append(
            f"""
            <section class="setup-block">
              <h2>Setup: {_esc(s.setup_name)} &mdash; Program O{s.program_number} ({_esc(s.wcs_code)})</h2>
              <table class="meta-table">
                <tbody>
                  <tr>
                    <th>WCS / Origin Z</th>
                    <td>{_esc(s.wcs_code)} / Z0={s.wcs_origin_z:g} mm (Length {s.part_z_length:g} mm, {'Flipped' if s.flipped else 'Primary'})</td>
                    <th>Chuck Z Limit</th>
                    <td>{f"{s.chuck_z_limit:g} mm" if s.chuck_z_limit is not None else "N/A (milling fixture)"}</td>
                  </tr>
                  <tr>
                    <th>Material</th>
                    <td>{_esc(s.material_gost)} ({_esc(s.material_name)}, ISO {_esc(s.material_iso_group)}, {s.material_hardness_hb} HB)</td>
                    <th>Stock</th>
                    <td>{_esc(s.stock_summary)}</td>
                  </tr>
                  <tr>
                    <th>Cutting Length</th>
                    <td>{s.total_cutting_length_mm:.2f} mm</td>
                    <th>Total Cycle Time</th>
                    <td><strong>{_esc(_format_time_mm_ss(s.total_time_sec))}</strong></td>
                  </tr>
                </tbody>
              </table>

              <h3>Operation Sheet</h3>
              <table class="data-table">
                <thead>
                  <tr>
                    <th class="num">#</th>
                    <th>Operation</th>
                    <th class="center">Tool</th>
                    <th>Vc (m/min) / S (rpm) / F</th>
                    <th class="num">Kienzle Pc / Pmax (kW)</th>
                    <th class="num">Cut (mm)</th>
                    <th class="num">Time (s)</th>
                    <th class="num">Blocks</th>
                  </tr>
                </thead>
                <tbody>
                  {op_rows}
                </tbody>
              </table>

              <h3>Safety Verification Summary</h3>
              <table class="data-table safety-table">
                <thead>
                  <tr>
                    <th>G-Code Verifier</th>
                    <th>Collisions (Sim)</th>
                    <th>Cycles Detected</th>
                    <th>G41/G42 (TNRC)</th>
                    <th>Safe Retracts</th>
                    <th>Polar / RTCP / HSM</th>
                    <th>Program End</th>
                    <th class="num">Lines / Arcs</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td class="center"><strong>{_esc(gc_status)}</strong></td>
                    <td class="center">{_esc(col_status)}</td>
                    <td>{_esc(cycles_text)}</td>
                    <td class="center">{_bool_label(saf.tnrc_balanced, "Balanced", "UNBALANCED")}</td>
                    <td class="center">{_bool_label(saf.has_safe_retract, "Present", "Missing")}</td>
                    <td class="center">{_bool_label(saf.polar_balanced, "OK", "ERR")} / {_bool_label(saf.rtcp_balanced, "OK", "ERR")} / {_bool_label(saf.hsm_balanced, "OK", "ERR")}</td>
                    <td class="center">{_bool_label(saf.has_program_end, "M30/M02", "Missing")}</td>
                    <td class="num">{saf.gcode_line_count} / {saf.arcs_count}</td>
                  </tr>
                </tbody>
              </table>
              {issues_html}
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Setup Sheet - {_esc(data.project_name)}</title>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: #ffffff;
      color: #000000;
      font-family: "Times New Roman", "Arial", sans-serif;
      font-size: 11px;
      line-height: 1.35;
    }}
    .page {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 16px 20px 28px;
    }}
    .doc-header {{
      border: 1.5px solid #000000;
      padding: 10px 12px;
      margin-bottom: 12px;
    }}
    .doc-header-top {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      border-bottom: 1px solid #000000;
      padding-bottom: 5px;
      margin-bottom: 8px;
    }}
    h1 {{
      margin: 0;
      font-size: 16px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.4px;
    }}
    h2 {{
      margin: 14px 0 6px;
      font-size: 13px;
      font-weight: 700;
      border-bottom: 1px solid #000000;
      padding-bottom: 2px;
    }}
    h3 {{
      margin: 9px 0 4px;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
    }}
    .doc-meta-grid {{
      width: 100%;
      border-collapse: collapse;
    }}
    .doc-meta-grid td {{
      padding: 2px 6px 2px 0;
      vertical-align: top;
      border: none;
    }}
    .doc-meta-grid .lbl {{
      font-weight: 700;
      white-space: nowrap;
      width: 1%;
    }}
    table.data-table, table.meta-table {{
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 6px;
    }}
    table.data-table th, table.data-table td,
    table.meta-table th, table.meta-table td {{
      border: 1px solid #000000;
      padding: 4px 5px;
      text-align: left;
      vertical-align: top;
      background: #ffffff;
      color: #000000;
    }}
    table.data-table th, table.meta-table th {{
      font-weight: 700;
    }}
    .num {{ text-align: right !important; white-space: nowrap; }}
    .center {{ text-align: center !important; }}
    .mono {{ font-family: "Consolas", "Courier New", monospace; font-size: 10.5px; }}
    .sub {{ font-size: 9.5px; margin-top: 1px; }}
    .disabled-row td {{ text-decoration: line-through; }}
    .setup-block {{
      margin-top: 12px;
      page-break-inside: avoid;
      break-inside: avoid;
    }}
    .issues {{
      border: 1px solid #000000;
      padding: 5px 8px;
      margin-top: 4px;
      font-size: 10px;
    }}
    .issues ul {{
      margin: 3px 0 0 16px;
      padding: 0;
    }}
    .sign-grid {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 16px;
    }}
    .sign-grid td {{
      border: 1px solid #000000;
      padding: 6px 8px;
      width: 25%;
      height: 44px;
      vertical-align: top;
      font-size: 10px;
    }}
    .print-bar {{
      margin-top: 18px;
      padding-top: 10px;
      border-top: 1px solid #000000;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .print-btn {{
      border: 1.5px solid #000000;
      background: #ffffff;
      color: #000000;
      padding: 7px 16px;
      font-size: 12px;
      font-weight: 700;
      cursor: pointer;
    }}
    @page {{
      size: A4 landscape;
      margin: 10mm;
    }}
    @media print {{
      .no-print {{
        display: none !important;
      }}
      .page {{
        max-width: none;
        padding: 0;
      }}
      table.data-table tr {{
        page-break-inside: avoid;
        break-inside: avoid;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <header class="doc-header">
      <div class="doc-header-top">
        <h1>CNC Setup Sheet / Ведомость наладки</h1>
        <span class="mono">OpenCAM v{_esc(data.opencam_version)} | {_esc(data.generated_at_utc)}</span>
      </div>
      <table class="doc-meta-grid">
        <tbody>
          <tr>
            <td class="lbl">Project / Part:</td>
            <td><strong>{_esc(data.project_name)}</strong> ({_esc(data.part_filename)})</td>
            <td class="lbl">Machine:</td>
            <td>{_esc(data.machine_name)} ({_esc(data.machine_manufacturer)})</td>
          </tr>
          <tr>
            <td class="lbl">Controller / Post:</td>
            <td>{_esc(data.controller_dialect)}</td>
            <td class="lbl">Spindle Limits:</td>
            <td>Main {data.spindle_max_rpm} rpm / Live {data.live_tool_max_rpm} rpm / {data.spindle_power_kw:g} kW</td>
          </tr>
          <tr>
            <td class="lbl">Units:</td>
            <td>{_esc(data.units)}</td>
            <td class="lbl">Total Cycle Time:</td>
            <td><strong>{_esc(_format_time_mm_ss(data.total_time_sec))}</strong> | Cut length: {data.total_cutting_length_mm:.2f} mm</td>
          </tr>
        </tbody>
      </table>
    </header>

    <h2>Setups &amp; Workpiece Overview</h2>
    <table class="data-table">
      <thead>
        <tr>
          <th>Setup (Program)</th>
          <th class="center">WCS</th>
          <th>Material (GOST / ISO)</th>
          <th>Stock</th>
          <th class="num">Chuck Z Limit</th>
          <th class="num">Machining Time</th>
        </tr>
      </thead>
      <tbody>
        {setups_overview_rows}
      </tbody>
    </table>

    <h2>Tooling Setup List</h2>
    <table class="data-table">
      <thead>
        <tr>
          <th class="num">Tool</th>
          <th class="num">Offset</th>
          <th class="num">Stn</th>
          <th>Description</th>
          <th>Category</th>
          <th class="num">D (mm)</th>
          <th class="num">Re (mm)</th>
          <th class="num">Stickout / OAL (mm)</th>
          <th>Holder (HolderSpec)</th>
          <th class="num">Max RPM</th>
        </tr>
      </thead>
      <tbody>
        {tool_rows_html}
      </tbody>
    </table>

    {"".join(setups_detail_html)}

    <table class="sign-grid">
      <tbody>
        <tr><td>Prepared by (CAM Engineer):</td><td>Checked by (Lead Technologist):</td><td>Machine Operator / Setter:</td><td>Date / Revision:</td></tr>
      </tbody>
    </table>

    <div class="print-bar no-print">
      <span class="mono">Offline standalone document &mdash; use browser Print dialog to save as PDF.</span>
      <button type="button" class="print-btn" onclick="window.print()">Print / Save as PDF</button>
    </div>
  </div>
</body>
</html>
"""
