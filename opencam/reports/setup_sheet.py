"""Industrial CNC Setup Sheet generator (strict B&W printable HTML/PDF + JSON contract).

Zero external network/CDN dependencies. Designed for shop-floor printing and Save as PDF.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from pydantic import BaseModel, Field

from opencam import __version__
from opencam.models.cldata import SetupToolpath
from opencam.models.economics import CostParameters, estimate_manufacturing_economics
from opencam.models.machines import MachineProfile, get_machine_profile
from opencam.models.materials import MaterialSpec, get_material
from opencam.models.project import OperationSpec, ProjectSpec, SetupSpec, StockKind
from opencam.models.tools import HolderSpec, ToolSpec, compute_cutting_conditions
from opencam.postprocessors.verifier import GCodeVerificationReport
from opencam.simulation.cycle_time import estimate_cldata_cycle_time


class SetupSheetToolRow(BaseModel):
    tool_id: str
    number: int
    offset: int
    length_offset_h: int = 1
    radius_offset_d: int = 1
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


class SetupSheetWcsRow(BaseModel):
    wcs_code: str
    setup_id: str
    setup_name: str
    program_number: int
    origin_x_mm: float = 0.0
    origin_y_mm: float = 0.0
    origin_z_mm: float = 0.0
    part_z_length_mm: float = 0.0
    chuck_z_limit_mm: Optional[float] = None
    flipped: bool = False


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
    trapezoidal_cycle_time_sec: float = 0.0
    cycle_time_breakdown: dict[str, float] = Field(default_factory=dict)
    operations: list[SetupSheetOpRow] = Field(default_factory=list)
    safety: SetupSheetSafetySummary = Field(default_factory=SetupSheetSafetySummary)


class SetupSheetData(BaseModel):
    schema_version: str = "1.0"
    lang: str = "en"
    paper: str = "a4_landscape"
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
    wcs_table: list[SetupSheetWcsRow] = Field(default_factory=list)
    setups: list[SetupSheetSetupData] = Field(default_factory=list)
    pmi: Optional[dict[str, Any]] = None
    workholding_plan: Optional[dict[str, Any]] = None
    economics: Optional[dict[str, Any]] = None


_VALID_LANGS = {"en", "ru"}
_VALID_PAPERS = {"a4_portrait", "a4_landscape"}

_I18N: dict[str, dict[str, str]] = {
    "en": {
        "doc_title_prefix": "Setup Sheet",
        "h1": "CNC Setup Sheet / Ведомость наладки",
        "project_part": "Project / Part:",
        "machine": "Machine:",
        "controller_post": "Controller / Post:",
        "spindle_limits": "Spindle Limits:",
        "spindle_main": "Main",
        "spindle_live": "Live",
        "rpm_unit": "rpm",
        "kw_unit": "kW",
        "units": "Units:",
        "total_cycle_time": "Total Cycle Time:",
        "cut_length": "Cut length:",
        "setups_overview": "Setups & Workpiece Overview",
        "col_setup_prog": "Setup (Program)",
        "col_wcs": "WCS",
        "col_material": "Material (GOST / ISO)",
        "col_stock": "Stock",
        "col_chuck_limit": "Chuck Z Limit",
        "col_mach_time": "Machining Time",
        "tooling_list": "Tooling Setup List",
        "col_tool": "Tool",
        "col_offset": "Offset",
        "col_stn": "Stn",
        "col_desc": "Description",
        "col_cat": "Category",
        "col_d": "D (mm)",
        "col_re": "Re (mm)",
        "col_oal": "Stickout / OAL (mm)",
        "col_holder": "Holder (HolderSpec)",
        "col_max_rpm": "Max RPM",
        "no_tools": "No tools defined",
        "no_ops": "No operations",
        "setup_prefix": "Setup:",
        "program_word": "Program",
        "wcs_origin": "WCS / Origin Z",
        "length_word": "Length",
        "flipped_word": "Flipped",
        "primary_word": "Primary",
        "na_milling": "N/A (milling fixture)",
        "material_lbl": "Material",
        "stock_lbl": "Stock",
        "cutting_length_lbl": "Cutting Length",
        "total_cycle_lbl": "Total Cycle Time",
        "operation_sheet": "Operation Sheet",
        "col_op": "Operation",
        "col_regime": "Vc (m/min) / S (rpm) / F",
        "col_kienzle": "Kienzle Pc / Pmax (kW)",
        "col_cut_mm": "Cut (mm)",
        "col_time_s": "Time (s)",
        "col_blocks": "Blocks",
        "safety_summary": "Safety Verification Summary",
        "col_gc_ver": "G-Code Verifier",
        "col_colls": "Collisions (Sim)",
        "col_cycles": "Cycles Detected",
        "col_tnrc": "G41/G42 (TNRC)",
        "col_retracts": "Safe Retracts",
        "col_polar_rtcp": "Polar / RTCP / HSM",
        "col_prog_end": "Program End",
        "col_lines_arcs": "Lines / Arcs",
        "not_checked": "NOT CHECKED",
        "not_run": "NOT RUN",
        "pass": "PASS",
        "fail": "FAIL",
        "zero_colls_pass": "0 collisions (PASS)",
        "colls_fail_suffix": "collision(s) (FAIL)",
        "linear_basic": "Linear / basic",
        "balanced": "Balanced",
        "unbalanced": "UNBALANCED",
        "present": "Present",
        "missing": "Missing",
        "notes_alerts": "Notes / Alerts:",
        "pmi_section": "PMI / GD&T Requirements (STEP AP242)",
        "pmi_schema": "STEP Schema",
        "pmi_tight_tol": "Tightest Tolerance",
        "pmi_finest_ra": "Target Surface Finish",
        "pmi_datums": "Datum References",
        "pmi_threads": "Thread Callouts",
        "pmi_dims": "Dimensional Tolerances",
        "pmi_gdt": "Geometric Tolerances (GD&T)",
        "wh_section": "Workholding & Part-Flip Plan",
        "wh_strategy": "Strategy",
        "wh_thread_excl": "Thread Clamping Excluded",
        "wh_rationale": "Selection Rationale",
        "wh_col_setup": "Setup",
        "wh_col_datum": "Clamping Datum",
        "wh_col_area": "Datum Area (mm^2)",
        "wh_col_overhang": "Overhang / L:D",
        "wh_col_chuck": "Chuck Z Limit",
        "wh_col_notes": "Notes / Justification",
        "yes_word": "Yes",
        "no_word": "No",
        "sign_prepared": "Prepared by (CAM Engineer):",
        "sign_checked": "Checked by (Lead Technologist):",
        "sign_operator": "Machine Operator / Setter:",
        "sign_date": "Date / Revision:",
        "print_hint": "Offline standalone document — use browser Print dialog to save as PDF.",
        "print_btn": "Print / Save as PDF",
        "sec_unit": "s",
        "mm_unit": "mm",
        "um_unit": "um",
        "feed_min_unit": "mm/min",
        "feed_rev_unit": "mm/rev",
        "sketch_title": "3D Setup Sketch (Stock & Workholding)",
        "sketch_chuck": "3-Jaw Chuck",
        "sketch_vise": "Machine Vise",
        "sketch_stock": "Stock",
        "sketch_wcs": "WCS Zero",
        "sketch_stickout": "Stickout",
        "econ_section": "Taylor Tool Life & Part Manufacturing Cost Estimate",
        "econ_batch": "Batch Size / Total Batch Time",
        "econ_stock_mass": "Stock Mass / Material Price",
        "econ_cost_part": "Cost per Part",
        "econ_cost_batch": "Total Batch Cost",
        "econ_breakdown": "Cost Breakdown (Machine / Material / Tooling / Setup)",
        "econ_col_tool": "Tool",
        "econ_col_cut_s": "Cut / Part (s)",
        "econ_col_life": "Taylor Life T (min)",
        "econ_col_wear": "Wear / Part (%)",
        "econ_col_parts_edge": "Parts / Edge",
        "econ_col_edges_batch": "Edges (Batch)",
        "econ_col_cost_part": "Tool Cost / Part",
        "pcs_unit": "pcs",
        "hrs_unit": "h",
        "kg_unit": "kg",
        "min_unit": "min",
        "wcs_section": "Work Coordinate System Offsets (G54-G59)",
        "col_h": "H",
        "col_d_corr": "D",
        "col_origin_xyz": "Origin X / Y / Z (mm)",
        "col_orient": "Orientation",
        "cycle_breakdown_lbl": "Cycle Time Model (trapezoidal <=1%)",
        "gost_stamp_doc": "Document",
        "gost_stamp_part": "Part / Assembly",
        "gost_stamp_mat": "Material",
        "gost_stamp_mass": "Scale / Sheet",
        "gost_stamp_dev": "Developed",
        "gost_stamp_chk": "Checked",
        "gost_stamp_tctrl": "Tech. Ctrl",
        "gost_stamp_appr": "Approved",
    },
    "ru": {
        "doc_title_prefix": "Ведомость наладки",
        "h1": "Ведомость наладки ЧПУ",
        "project_part": "Проект / Деталь:",
        "machine": "Станок:",
        "controller_post": "Стойка ЧПУ / Постпроцессор:",
        "spindle_limits": "Пределы шпинделя:",
        "spindle_main": "Главный",
        "spindle_live": "Приводной",
        "rpm_unit": "об/мин",
        "kw_unit": "кВт",
        "units": "Единицы:",
        "total_cycle_time": "Суммарное время цикла:",
        "cut_length": "Длина резания:",
        "setups_overview": "Обзор установов и заготовки",
        "col_setup_prog": "Установ (Программа)",
        "col_wcs": "СК (WCS)",
        "col_material": "Материал (ГОСТ / ISO)",
        "col_stock": "Заготовка",
        "col_chuck_limit": "Ограничение патрона Z",
        "col_mach_time": "Машинное время",
        "tooling_list": "Ведомость инструмента и оснастки",
        "col_tool": "Инстр.",
        "col_offset": "Корр.",
        "col_stn": "Поз.",
        "col_desc": "Наименование",
        "col_cat": "Тип",
        "col_d": "D (мм)",
        "col_re": "Re (мм)",
        "col_oal": "Вылет / L (мм)",
        "col_holder": "Оправка (HolderSpec)",
        "col_max_rpm": "Макс. об/мин",
        "no_tools": "Инструмент не задан",
        "no_ops": "Операции отсутствуют",
        "setup_prefix": "Установ:",
        "program_word": "Программа",
        "wcs_origin": "СК / Ноль Z",
        "length_word": "Длина",
        "flipped_word": "Переустанов",
        "primary_word": "Основной",
        "na_milling": "Н/П (фрезерная оснастка)",
        "material_lbl": "Материал",
        "stock_lbl": "Заготовка",
        "cutting_length_lbl": "Длина резания",
        "total_cycle_lbl": "Время цикла",
        "operation_sheet": "Операционная карта",
        "col_op": "Операция",
        "col_regime": "Vc (м/мин) / S (об/мин) / F",
        "col_kienzle": "Мощность Кинцле Pc / Pmax (кВт)",
        "col_cut_mm": "Рез (мм)",
        "col_time_s": "Время (с)",
        "col_blocks": "Кадры",
        "safety_summary": "Контроль безопасности программы",
        "col_gc_ver": "Верификатор УП",
        "col_colls": "Столкновения (Сим.)",
        "col_cycles": "Обнаруженные циклы",
        "col_tnrc": "G41/G42 (Корр. радиуса)",
        "col_retracts": "Безопасный отвод",
        "col_polar_rtcp": "Polar / RTCP / HSM",
        "col_prog_end": "Конец УП",
        "col_lines_arcs": "Строки / Дуги",
        "not_checked": "НЕ ПРОВЕРЕНО",
        "not_run": "НЕ ЗАПУЩЕНО",
        "pass": "НОРМА",
        "fail": "ОШИБКА",
        "zero_colls_pass": "0 столкновений (НОРМА)",
        "colls_fail_suffix": "столкн. (ОШИБКА)",
        "linear_basic": "Линейные / базовые",
        "balanced": "Сбалансировано",
        "unbalanced": "НЕ СБАЛАНСИРОВАНО",
        "present": "Есть",
        "missing": "Отсутствует",
        "notes_alerts": "Предупреждения и замечания:",
        "pmi_section": "Требования PMI / GD&T (STEP AP242)",
        "pmi_schema": "Схема STEP",
        "pmi_tight_tol": "Минимальный допуск",
        "pmi_finest_ra": "Требуемая шероховатость",
        "pmi_datums": "Базы (Datum)",
        "pmi_threads": "Резьбовые обозначения",
        "pmi_dims": "Допуски размеров",
        "pmi_gdt": "Геометрические допуски (GD&T)",
        "wh_section": "Схема базирования, зажима и переустанова",
        "wh_strategy": "Стратегия",
        "wh_thread_excl": "Исключение зажима по резьбе",
        "wh_rationale": "Обоснование выбора базы",
        "wh_col_setup": "Установ",
        "wh_col_datum": "База зажима",
        "wh_col_area": "Площадь базы (мм^2)",
        "wh_col_overhang": "Вылет / L:D",
        "wh_col_chuck": "Ограничение патрона Z",
        "wh_col_notes": "Примечание / обоснование",
        "yes_word": "Да",
        "no_word": "Нет",
        "sign_prepared": "Подготовил (инженер-технолог ЧПУ):",
        "sign_checked": "Проверил (ведущий технолог):",
        "sign_operator": "Оператор / наладчик:",
        "sign_date": "Дата / ревизия:",
        "print_hint": "Автономный печатный бланк — используйте диалог печати браузера для сохранения в PDF.",
        "print_btn": "Печать / Сохранить в PDF",
        "sec_unit": "с",
        "mm_unit": "мм",
        "um_unit": "мкм",
        "feed_min_unit": "мм/мин",
        "feed_rev_unit": "мм/об",
        "sketch_title": "3D-эскиз установа (заготовка и зажим)",
        "sketch_chuck": "Патрон 3-кулачковый",
        "sketch_vise": "Тиски станочные",
        "sketch_stock": "Заготовка",
        "sketch_wcs": "Ноль детали",
        "sketch_stickout": "Вылет",
        "econ_section": "Стойкость инструмента (Тейлор) и себестоимость обработки",
        "econ_batch": "Партия / Время на партию",
        "econ_stock_mass": "Масса заготовки / Цена материала",
        "econ_cost_part": "Себестоимость 1 детали",
        "econ_cost_batch": "Себестоимость партии",
        "econ_breakdown": "Структура затрат (Станок / Материал / Инструмент / Переналадка)",
        "econ_col_tool": "Инструмент",
        "econ_col_cut_s": "Рез / дет. (с)",
        "econ_col_life": "Стойкость T (мин)",
        "econ_col_wear": "Износ / дет. (%)",
        "econ_col_parts_edge": "Дет. / кромку",
        "econ_col_edges_batch": "Кромок на партию",
        "econ_col_cost_part": "Инструмент / дет.",
        "pcs_unit": "шт",
        "hrs_unit": "ч",
        "kg_unit": "кг",
        "min_unit": "мин",
        "wcs_section": "Привязки рабочих систем координат (G54-G59)",
        "col_h": "H",
        "col_d_corr": "D",
        "col_origin_xyz": "Ноль X / Y / Z (мм)",
        "col_orient": "Ориентация",
        "cycle_breakdown_lbl": "Модель времени цикла (трапеция <=1%)",
        "gost_stamp_doc": "Обозначение (ГОСТ 2.104)",
        "gost_stamp_part": "Наименование",
        "gost_stamp_mat": "Материал",
        "gost_stamp_mass": "Лист / Листов",
        "gost_stamp_dev": "Разраб.",
        "gost_stamp_chk": "Пров.",
        "gost_stamp_tctrl": "Т.контр.",
        "gost_stamp_appr": "Утв.",
    },
}


def _validate_lang_paper(lang: str, paper: str) -> tuple[str, str]:
    l_norm = (lang or "en").strip().lower()
    if l_norm not in _VALID_LANGS:
        raise ValueError(f"Unsupported setup sheet language '{lang}'. Choose: en, ru")
    p_norm = (paper or "a4_landscape").strip().lower()
    if p_norm not in _VALID_PAPERS:
        raise ValueError(f"Unsupported setup sheet paper variant '{paper}'. Choose: a4_portrait, a4_landscape")
    return l_norm, p_norm


def _format_time_mm_ss(seconds: float, sec_unit: str = "s") -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f} ({sec:.1f} {sec_unit})"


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
    lang: str = "en",
    paper: str = "a4_landscape",
    cost_params: Optional[CostParameters] = None,
) -> SetupSheetData:
    """Build structured JSON-serializable setup sheet model from project state."""
    l_norm, p_norm = _validate_lang_paper(lang, paper)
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
                length_offset_h=t.offset,
                radius_offset_d=t.offset,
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
    wcs_rows: list[SetupSheetWcsRow] = []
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

            op_time_sec = tp.estimated_time_sec if (tp and op.enabled) else 0.0
            if tp and op.enabled and tp.blocks:
                op_ct = estimate_cldata_cycle_time(
                    SetupToolpath(setup_id=s.id, setup_name=s.name, operations=[tp]),
                    machine=mach,
                )
                op_time_sec = round(op_ct.total_time_sec, 2)
            op_rows.append(
                SetupSheetOpRow(
                    index=idx,
                    operation_id=op.id,
                    name=_localize_op_name(op.name, lang),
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
                    estimated_time_sec=op_time_sec,
                    block_count=len(tp.blocks) if (tp and op.enabled) else 0,
                    warnings=warns,
                )
            )

        s_time = stp.total_time_sec if stp else 0.0
        s_len = stp.total_cutting_length_mm if stp else 0.0
        trap_time = s_time
        ct_breakdown: dict[str, float] = {}
        if stp is not None and stp.operations:
            ct = estimate_cldata_cycle_time(stp, machine=mach)
            trap_time = round(ct.total_time_sec, 2)
            ct_breakdown = {
                "cutting_sec": round(ct.cutting_time_sec, 2),
                "rapid_sec": round(ct.rapid_time_sec, 2),
                "accel_overhead_sec": round(ct.accel_overhead_sec, 2),
                "tool_change_sec": round(ct.tool_change_time_sec, 2),
                "spindle_sec": round(ct.spindle_time_sec, 2),
                "dwell_sec": round(ct.dwell_time_sec, 2),
            }
            # Sync operation rows sum strictly to setup trapezoidal total_time_sec
            raw_sum = sum(r.estimated_time_sec for r in op_rows)
            if raw_sum > 1e-6 and abs(raw_sum - trap_time) / max(trap_time, 1e-6) > 0.001:
                scale = trap_time / raw_sum
                acc = 0.0
                for j, r in enumerate(op_rows):
                    if j == len(op_rows) - 1:
                        r.estimated_time_sec = round(max(0.0, trap_time - acc), 2)
                    else:
                        v = round(r.estimated_time_sec * scale, 2)
                        r.estimated_time_sec = v
                        acc += v
            s_time = trap_time
        total_time += s_time
        total_cut_len += s_len

        wcs_rows.append(
            SetupSheetWcsRow(
                wcs_code=s.wcs.code,
                setup_id=s.id,
                setup_name=s.name,
                program_number=s.program_number,
                origin_x_mm=0.0,
                origin_y_mm=0.0,
                origin_z_mm=round(s.wcs.origin_z, 3),
                part_z_length_mm=round(s.wcs.part_z_length, 3),
                chuck_z_limit_mm=round(s.wcs.chuck_z_limit, 3) if mach.chuck is not None else None,
                flipped=s.wcs.flipped,
            )
        )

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
                trapezoidal_cycle_time_sec=trap_time,
                cycle_time_breakdown=ct_breakdown,
                operations=op_rows,
                safety=safety,
            )
        )

    part_filename = Path(project.part_file).name if project.part_file else "-"
    pmi_summary = project.metadata.get("pmi_summary") if isinstance(project.metadata, dict) else None
    if not (isinstance(pmi_summary, dict) and pmi_summary.get("has_pmi")):
        pmi_summary = None
    wh_plan = project.metadata.get("workholding_plan") if isinstance(project.metadata, dict) else None
    if not (isinstance(wh_plan, dict) and wh_plan.get("setups")):
        wh_plan = None

    econ_dict: Optional[dict[str, Any]] = None
    if selected_setups:
        econ_rep = estimate_manufacturing_economics(
            project,
            toolpaths,
            params=cost_params,
            setup_id=setup_id,
            machine=mach,
            materials=materials,
        )
        econ_dict = econ_rep.model_dump()

    return SetupSheetData(
        lang=l_norm,
        paper=p_norm,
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
        wcs_table=wcs_rows,
        setups=setup_rows,
        pmi=pmi_summary,
        workholding_plan=wh_plan,
        economics=econ_dict,
    )


def _bool_label(val: Optional[bool], ok_text: str = "OK", fail_text: str = "FAIL") -> str:
    if val is None:
        return "N/A"
    return ok_text if val else fail_text


def _localize_op_name(name: str, lang: str) -> str:
    """Translate standard English CAM operation templates into shopfloor Russian."""
    if lang != "ru":
        return name
    out = name
    replacements = [
        ("3+2 Indexed Angled Hole", "3+2 Наклонное отв."),
        ("3+2 Indexed Face", "3+2 Наклонная грань"),
        ("3+2 Indexed Pocket", "3+2 Наклонный карман"),
        ("5-Axis Simultaneous RTCP Surface Finish", "5-ось чистовая поверхность RTCP"),
        ("5-Axis Swarf Cone", "5-ось обработка конуса Swarf"),
        ("2.5D Outer Profile Contour", "2.5D Наружный контур"),
        ("2.5D Pocket Clearing", "2.5D Выборка кармана"),
        ("3D Surface Finish", "3D Чистовая поверхность"),
        ("3D Roughing Waterline", "3D Черновая по слоям"),
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)
    out = re.sub(r"#(\d+)", r"№\1", out)
    out = re.sub(r"\((\d+(?:\.\d+)?)deg\)", r"(\1°)", out)
    out = re.sub(r"([ABC]?-?\d+(?:\.\d+)?)deg\b", r"\1°", out)
    out = re.sub(r"\bD(\d+(?:\.\d+)?)\b", lambda m: f"Ø{float(m.group(1)):.2f}".rstrip("0").rstrip("."), out)
    return out


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_num_safe(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:g}"
    return _esc(val)


def _localize_stock_summary(summary: str, lang: str) -> str:
    if lang != "ru":
        return summary
    return (
        summary.replace("Cylinder ", "Цилиндр ")
        .replace("Hex bar ", "Шестигранник ")
        .replace("Box ", "Плита ")
        .replace("face +", "торец +")
        .replace(" mm", " мм")
    )


def _render_pmi_section_html(pmi: Optional[dict[str, Any]], tr: Mapping[str, str]) -> str:
    if not pmi or not pmi.get("has_pmi"):
        return ""
    mm_u = _esc(tr["mm_unit"])
    um_u = _esc(tr["um_unit"])
    schema = pmi.get("schema_protocol") or "AP242"
    tight = pmi.get("tightest_tolerance_mm")
    ra = pmi.get("finest_ra_um")
    datums = [
        str(d.get("label", ""))
        for d in (pmi.get("datums") or [])
        if isinstance(d, dict) and d.get("label")
    ]
    threads = [
        f"{t.get('designation', '')}{('-' + str(t['tolerance_class'])) if t.get('tolerance_class') else ''}"
        for t in (pmi.get("thread_callouts") or [])
        if isinstance(t, dict) and t.get("designation")
    ]
    dims_fmt: list[str] = []
    for d in (pmi.get("dimensional_tolerances") or [])[:10]:
        if not isinstance(d, dict):
            continue
        nom = d.get("nominal_mm")
        pref = f"{nom:g} " if isinstance(nom, (int, float)) and not isinstance(nom, bool) else ""
        if d.get("fit_class"):
            dims_fmt.append(f"{pref}{d['fit_class']}")
        elif d.get("plus_mm") is not None and d.get("minus_mm") is not None:
            p_s = f"{d['plus_mm']:g}" if isinstance(d["plus_mm"], (int, float)) and not isinstance(d["plus_mm"], bool) else str(d["plus_mm"])
            m_s = f"{d['minus_mm']:g}" if isinstance(d["minus_mm"], (int, float)) and not isinstance(d["minus_mm"], bool) else str(d["minus_mm"])
            dims_fmt.append(f"{pref}+{p_s}/{m_s} {tr['mm_unit']}")
    gdt_fmt: list[str] = []
    for g in (pmi.get("geometric_tolerances") or [])[:10]:
        if not isinstance(g, dict):
            continue
        refs = f" [{','.join(str(x) for x in (g.get('datum_refs') or []))}]" if g.get("datum_refs") else ""
        v_raw = g.get("value_mm", "")
        v_s = f"{v_raw:g}" if isinstance(v_raw, (int, float)) and not isinstance(v_raw, bool) else str(v_raw)
        gdt_fmt.append(f"{g.get('characteristic', '')} {v_s} {tr['mm_unit']}{refs}")

    tight_html = f"{_fmt_num_safe(tight)} {mm_u}" if tight is not None else "-"
    ra_html = f"Ra {_fmt_num_safe(ra)} {um_u}" if ra is not None else "-"

    return f"""
    <h2>{_esc(tr['pmi_section'])}</h2>
    <table class="meta-table">
      <tbody>
        <tr>
          <th>{_esc(tr['pmi_schema'])}</th>
          <td>{_esc(schema)}</td>
          <th>{_esc(tr['pmi_tight_tol'])}</th>
          <td>{tight_html}</td>
        </tr>
        <tr>
          <th>{_esc(tr['pmi_finest_ra'])}</th>
          <td>{ra_html}</td>
          <th>{_esc(tr['pmi_datums'])}</th>
          <td>{_esc(', '.join(datums) if datums else '-')}</td>
        </tr>
        <tr>
          <th>{_esc(tr['pmi_threads'])}</th>
          <td>{_esc(', '.join(threads) if threads else '-')}</td>
          <th>{_esc(tr['pmi_dims'])}</th>
          <td>{_esc('; '.join(dims_fmt) if dims_fmt else '-')}</td>
        </tr>
        <tr>
          <th>{_esc(tr['pmi_gdt'])}</th>
          <td colspan="3">{_esc('; '.join(gdt_fmt) if gdt_fmt else '-')}</td>
        </tr>
      </tbody>
    </table>
    """


def _render_workholding_section_html(wh: Optional[dict[str, Any]], tr: Mapping[str, str], lang: str) -> str:
    if not wh or not isinstance(wh.get("setups"), dict):
        return ""
    mm_u = _esc(tr["mm_unit"])
    strat = wh.get("strategy") or "-"
    th_excl = tr["yes_word"] if wh.get("thread_clamping_excluded") else tr["no_word"]
    excl_list = wh.get("excluded_thread_zones") or []
    if excl_list:
        th_excl = f"{th_excl} ({', '.join(str(x) for x in excl_list[:4])})"
    rationale = wh.get("selection_rationale") or "-"

    rows_html: list[str] = []
    for sid, info in wh["setups"].items():
        if not isinstance(info, dict):
            continue
        setup_label = re.sub(r"^setup_(\d+)$", r"№\1", sid) if lang == "ru" else sid
        area = _fmt_num_safe(info.get("clamp_area_mm2", "-"))
        overhang = _fmt_num_safe(info.get("overhang_mm", "-"))
        ld = _fmt_num_safe(info.get("overhang_ld_ratio", "-"))
        cz = _fmt_num_safe(info.get("chuck_z_limit_mm", "-"))
        rows_html.append(
            f"""
            <tr>
              <td class="mono">{_esc(setup_label)}</td>
              <td>{_esc(_ru_sheet_text(info.get('clamp_feature', '-'), lang))} ({_esc(info.get('clamp_side', '-'))})</td>
              <td class="num">{area}</td>
              <td class="num">{overhang} {mm_u} (L/D {ld})</td>
              <td class="num">{cz} {mm_u}</td>
              <td>{_esc(_ru_sheet_text(info.get('rationale', '-'), lang))}</td>
            </tr>"""
        )
    if not rows_html:
        return ""

    return f"""
    <h2>{_esc(tr['wh_section'])}</h2>
    <table class="meta-table">
      <tbody>
        <tr>
          <th>{_esc(tr['wh_strategy'])}</th>
          <td>{_esc(_ru_sheet_text(strat, lang))}</td>
          <th>{_esc(tr['wh_thread_excl'])}</th>
          <td>{_esc(th_excl)}</td>
        </tr>
        <tr>
          <th>{_esc(tr['wh_rationale'])}</th>
          <td colspan="3">{_esc(_ru_sheet_text(rationale, lang))}</td>
        </tr>
      </tbody>
    </table>
    <table class="data-table">
      <thead>
        <tr>
          <th>{_esc(tr['wh_col_setup'])}</th>
          <th>{_esc(tr['wh_col_datum'])}</th>
          <th class="num">{_esc(tr['wh_col_area'])}</th>
          <th class="num">{_esc(tr['wh_col_overhang'])}</th>
          <th class="num">{_esc(tr['wh_col_chuck'])}</th>
          <th>{_esc(tr['wh_col_notes'])}</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
    """


def _render_economics_section_html(econ: Optional[dict[str, Any]], tr: Mapping[str, str], lang: str) -> str:
    if not econ:
        return ""
    cur = _esc(econ.get("currency", "USD"))
    batch_sz = int(econ.get("batch_size", 1))
    batch_h = float(econ.get("total_batch_time_hours", 0.0))
    mass_kg = float(econ.get("stock_mass_kg", 0.0))
    mat_price = float(econ.get("material_price_per_kg", 0.0))
    cost_part = float(econ.get("total_cost_per_part", 0.0))
    cost_batch = float(econ.get("total_batch_cost", 0.0))
    c_mach = float(econ.get("machine_cost_per_part", 0.0))
    c_mat = float(econ.get("material_cost_per_part", 0.0))
    c_tool = float(econ.get("tooling_cost_per_part", 0.0))
    c_setup = float(econ.get("setup_cost_per_part", 0.0))
    bd = econ.get("cost_breakdown_pct") or {}

    tool_rows_html: list[str] = []
    for t in (econ.get("tools") or []):
        if not isinstance(t, dict):
            continue
        ppe = int(t.get("parts_per_edge", 0))
        ppe_str = ">9999" if ppe >= 9999 else str(ppe)
        tool_rows_html.append(
            f"""
            <tr>
              <td class="mono">{_esc(t.get('tool_code', ''))} · {_esc(_ru_sheet_text(t.get('tool_name', ''), lang))}</td>
              <td class="num">{float(t.get('total_cutting_time_sec_per_part', 0.0)):.1f}</td>
              <td class="num">{float(t.get('effective_tool_life_min', 0.0)):.1f}</td>
              <td class="num">{float(t.get('edge_wear_pct_per_part', 0.0)):.2f}%</td>
              <td class="num"><strong>{_esc(ppe_str)}</strong></td>
              <td class="num">{int(t.get('edges_needed_for_batch', 0))}</td>
              <td class="num">{float(t.get('tool_cost_per_part', 0.0)):.3f} {cur}</td>
            </tr>"""
        )

    tools_tbl = ""
    if tool_rows_html:
        tools_tbl = f"""
        <table class="data-table">
          <thead>
            <tr>
              <th>{_esc(tr['econ_col_tool'])}</th>
              <th class="num">{_esc(tr['econ_col_cut_s'])}</th>
              <th class="num">{_esc(tr['econ_col_life'])}</th>
              <th class="num">{_esc(tr['econ_col_wear'])}</th>
              <th class="num">{_esc(tr['econ_col_parts_edge'])}</th>
              <th class="num">{_esc(tr['econ_col_edges_batch'])}</th>
              <th class="num">{_esc(tr['econ_col_cost_part'])}</th>
            </tr>
          </thead>
          <tbody>
            {"".join(tool_rows_html)}
          </tbody>
        </table>"""

    return f"""
    <h2>{_esc(tr['econ_section'])}</h2>
    <table class="meta-table">
      <tbody>
        <tr>
          <th>{_esc(tr['econ_batch'])}</th>
          <td>{batch_sz} {_esc(tr['pcs_unit'])} / {batch_h:.2f} {_esc(tr['hrs_unit'])}</td>
          <th>{_esc(tr['econ_stock_mass'])}</th>
          <td>{mass_kg:.3f} {_esc(tr['kg_unit'])} @ {mat_price:.2f} {cur}/{_esc(tr['kg_unit'])}</td>
        </tr>
        <tr>
          <th>{_esc(tr['econ_cost_part'])}</th>
          <td><strong>{cost_part:.2f} {cur}</strong></td>
          <th>{_esc(tr['econ_cost_batch'])}</th>
          <td><strong>{cost_batch:.2f} {cur}</strong> ({batch_sz} {_esc(tr['pcs_unit'])})</td>
        </tr>
        <tr>
          <th>{_esc(tr['econ_breakdown'])}</th>
          <td colspan="3" class="mono">{c_mach:.2f} ({bd.get('machine', 0)}%) / {c_mat:.2f} ({bd.get('material', 0)}%) / {c_tool:.2f} ({bd.get('tooling', 0)}%) / {c_setup:.2f} ({bd.get('setup', 0)}%) {cur}</td>
        </tr>
      </tbody>
    </table>
    {tools_tbl}
    """


def _render_setup_3d_sketch_svg(s: SetupSheetSetupData, lang: str) -> str:
    """Render a strict B&W offline isometric SVG 3D sketch of the setup with stock and workholding."""
    tr = _I18N[lang]
    is_mill = s.stock_kind == StockKind.BOX.value
    is_hex = s.stock_kind == StockKind.HEX_BAR.value
    title = _esc(tr["sketch_title"])
    flip_tag = f" / {tr['flipped_word']}" if s.flipped else ""
    wcs_lbl = _esc(f"{tr['sketch_wcs']} ({s.wcs_code}, O{s.program_number}{flip_tag})")
    stock_lbl = _esc(f"{tr['sketch_stock']}: {_localize_stock_summary(s.stock_summary, lang)}")

    if is_mill:
        vise_lbl = _esc(tr["sketch_vise"])
        svg = f"""<svg viewBox="0 0 420 170" width="420" height="170" role="img" aria-label="{title}" style="background:#ffffff;border:1px solid #000000;display:block;">
  <!-- Machine vise base (isometric B&W wireframe) -->
  <polygon points="75,112 210,136 335,96 200,72" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <polygon points="75,112 210,136 210,146 75,122" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <polygon points="210,136 335,96 335,106 210,146" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <!-- Fixed rear jaw -->
  <polygon points="152,66 232,80 250,74 170,60" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <polygon points="152,66 232,80 232,96 152,82" fill="#ffffff" stroke="#000000" stroke-width="1.1"/>
  <!-- Box workpiece/stock -->
  <polygon points="122,74 202,88 264,68 184,54" fill="#ffffff" stroke="#000000" stroke-width="1.6"/>
  <polygon points="122,74 202,88 202,114 122,100" fill="#ffffff" stroke="#000000" stroke-width="1.6"/>
  <polygon points="202,88 264,68 264,94 202,114" fill="#ffffff" stroke="#000000" stroke-width="1.6"/>
  <!-- Hatching lines on right stock face (pure B&W) -->
  <line x1="214" y1="84" x2="214" y2="110" stroke="#000000" stroke-width="0.6" stroke-dasharray="2,2"/>
  <line x1="238" y1="76" x2="238" y2="102" stroke="#000000" stroke-width="0.6" stroke-dasharray="2,2"/>
  <!-- Moving front jaw -->
  <polygon points="104,88 184,102 198,97 118,83" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <polygon points="104,88 184,102 184,120 104,106" fill="#ffffff" stroke="#000000" stroke-width="1.2"/>
  <polygon points="184,102 198,97 198,115 184,120" fill="#ffffff" stroke="#000000" stroke-width="1.1"/>
  <!-- WCS triad -->
  <circle cx="193" cy="71" r="2.8" fill="#ffffff" stroke="#000000" stroke-width="1.3"/>
  <line x1="193" y1="71" x2="193" y2="30" stroke="#000000" stroke-width="1.3"/>
  <polygon points="193,26 190,33 196,33" fill="#000000"/>
  <text x="198" y="34" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">+Z</text>
  <line x1="193" y1="71" x2="245" y2="54" stroke="#000000" stroke-width="1.3"/>
  <polygon points="249,53 241,52 244,58" fill="#000000"/>
  <text x="251" y="55" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">+Y</text>
  <line x1="193" y1="71" x2="236" y2="79" stroke="#000000" stroke-width="1.3"/>
  <polygon points="240,80 232,76 232,82" fill="#000000"/>
  <text x="242" y="83" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">+X</text>
  <!-- Labels -->
  <text x="10" y="16" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">{title}</text>
  <text x="10" y="162" font-family="Arial,sans-serif" font-size="9" fill="#000000">{vise_lbl} | {wcs_lbl}</text>
  <text x="410" y="16" text-anchor="end" font-family="Arial,sans-serif" font-size="8.5" fill="#000000">{stock_lbl}</text>
</svg>"""
    else:
        chuck_lbl = _esc(tr["sketch_chuck"])
        stick_lbl = _esc(
            f"{tr['sketch_stickout']}: {abs(s.chuck_z_limit):g} {tr['mm_unit']}"
            if s.chuck_z_limit is not None
            else f"L={s.part_z_length:g} {tr['mm_unit']}"
        )
        if is_hex:
            stock_front = '<polygon points="266,52 280,60 280,84 266,92 252,84 252,60" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>'
            stock_body = (
                '<line x1="138" y1="52" x2="266" y2="52" stroke="#000000" stroke-width="1.4"/>'
                '<line x1="138" y1="60" x2="252" y2="60" stroke="#000000" stroke-width="0.9"/>'
                '<line x1="138" y1="84" x2="252" y2="84" stroke="#000000" stroke-width="0.9"/>'
                '<line x1="138" y1="92" x2="266" y2="92" stroke="#000000" stroke-width="1.4"/>'
            )
        else:
            stock_front = '<ellipse cx="266" cy="72" rx="11" ry="22" fill="#ffffff" stroke="#000000" stroke-width="1.5"/>'
            stock_body = (
                '<line x1="138" y1="50" x2="266" y2="50" stroke="#000000" stroke-width="1.5"/>'
                '<line x1="138" y1="94" x2="266" y2="94" stroke="#000000" stroke-width="1.5"/>'
            )
        svg = f"""<svg viewBox="0 0 420 170" width="420" height="170" role="img" aria-label="{title}" style="background:#ffffff;border:1px solid #000000;display:block;">
  <!-- 3-jaw chuck body -->
  <path d="M58,34 L122,34 A18,38 0 0 1 122,110 L58,110 A18,38 0 0 1 58,34 Z" fill="#ffffff" stroke="#000000" stroke-width="1.4"/>
  <ellipse cx="122" cy="72" rx="15" ry="38" fill="#ffffff" stroke="#000000" stroke-width="1.4"/>
  <!-- 3 clamping jaws -->
  <rect x="120" y="39" width="22" height="12" fill="#ffffff" stroke="#000000" stroke-width="1.3"/>
  <rect x="120" y="93" width="22" height="12" fill="#ffffff" stroke="#000000" stroke-width="1.3"/>
  <rect x="118" y="66" width="20" height="12" fill="#ffffff" stroke="#000000" stroke-width="1.1"/>
  <!-- Centerline -->
  <line x1="36" y1="72" x2="310" y2="72" stroke="#000000" stroke-width="0.8" stroke-dasharray="8,3,1,3"/>
  <!-- Workpiece / bar stock -->
  {stock_body}
  {stock_front}
  <!-- Dimension line for stickout / chuck limit -->
  <line x1="142" y1="108" x2="142" y2="128" stroke="#000000" stroke-width="0.8"/>
  <line x1="266" y1="96" x2="266" y2="128" stroke="#000000" stroke-width="0.8"/>
  <line x1="142" y1="122" x2="266" y2="122" stroke="#000000" stroke-width="1.0"/>
  <polygon points="142,122 149,119 149,125" fill="#000000"/>
  <polygon points="266,122 259,119 259,125" fill="#000000"/>
  <text x="204" y="118" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="#000000">{stick_lbl}</text>
  <!-- WCS Z/X axes -->
  <circle cx="266" cy="72" r="2.6" fill="#ffffff" stroke="#000000" stroke-width="1.3"/>
  <line x1="266" y1="72" x2="322" y2="72" stroke="#000000" stroke-width="1.3"/>
  <polygon points="326,72 319,69 319,75" fill="#000000"/>
  <text x="329" y="75" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">+Z</text>
  <line x1="266" y1="72" x2="266" y2="28" stroke="#000000" stroke-width="1.3"/>
  <polygon points="266,24 263,31 269,31" fill="#000000"/>
  <text x="271" y="33" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">+X</text>
  <!-- Labels -->
  <text x="10" y="16" font-family="Arial,sans-serif" font-size="10" font-weight="700" fill="#000000">{title}</text>
  <text x="10" y="146" font-family="Arial,sans-serif" font-size="9" fill="#000000">{chuck_lbl} | {wcs_lbl}</text>
  <text x="10" y="160" font-family="Arial,sans-serif" font-size="9" fill="#000000">{stock_lbl}</text>
</svg>"""
    return f'<figure class="setup-sketch" style="margin:6px 0 8px 0;">{svg}</figure>'


def _ru_sheet_text(text: str, lang: str) -> str:
    s = str(text or "")
    if lang != "ru":
        return s
    s = re.sub(
        r"Excluded thread (.+?) from Setup 1 chuck jaws; clamping opposite (\w+) datum\.",
        r"Резьба \1 вне зоны зажима на первом установе. База на противоположном торце \2.",
        s,
    )
    s = re.sub(
        r"Clamp on (.+?) \((\w+) side, datum area (\d+) mm\^2, grip ([\d.]+) mm\)\.",
        r"База зажима \1 (торец \2, площадь базы \3 мм², длина зажима \4 мм).",
        s,
    )
    replacements = [
        ("cylinder D", "цилиндр Ø"),
        ("hex S", "шестигранник S"),
        ("2-setup part flip", "Два установа с переворотом"),
        ("1-setup chuck", "Один установ в патроне"),
        ("Part flipped 180 deg onto Setup 1 finished datum.", "Переворот на 180° по базе первого установа."),
        ("Use bored soft jaws / collet sleeve to protect finished thread.", "Для защиты резьбы нужны расточенные мягкие кулачки или цанговая втулка."),
        ("Overhang L/D=", "Вылет L/D="),
        ("tailstock live center recommended.", "рекомендуется вращающийся центр задней бабки."),
        ("OpenCAM — ref_fitting_", "Штуцер M27×1.5 S32 — "),
        ("OpenCAM — ref_shaft_", "Ступенчатый вал L90 — "),
        ("OpenCAM — ref_flange_", "Фланец Ø90 — "),
        ("OpenCAM — ref_pocket_plate_", "Плита с карманом 2.5D/3D — "),
        ("Balt-System NC-210 Lathe / Turn-Mill (ISO) (Balt-System)", "Балт-Систем NC-210 (Токарно-фрезерный ЧПУ)"),
        ("Balt-System NC-210 Lathe / Turn-Mill (ISO)", "Балт-Систем NC-210 (ISO)"),
        ("Setup 1 (Threaded & Bore Side)", "Установ 1 (Резьба и отверстие)"),
        ("Setup 2 (Tail, Hex & Engraving)", "Установ 2 (Хвостовик, грани S32 и гравировка)"),
        ("Setup 1", "Установ 1"),
        ("Setup 2", "Установ 2"),
        ("Twist Drill", "Сверло спиральное"),
        ("Core Drill", "Зенкер / сверло"),
        ("Roughing OD", "проходной черновой"),
        ("Finishing OD", "проходной чистовой"),
        ("Grooving Insert", "Резец канавочный"),
        ("Metric 60deg Threading OD", "Резец резьбовой наружный 60°"),
        ("Endmill", "Фреза концевая"),
        ("Engraver", "Гравер конический"),
        ("Reach ", "вылет "),
        ("Standard 25 mm", "Державка 25×25 мм (ГОСТ)"),
        ("turning_rough", "Точение черн."),
        ("turning_finish", "Точение чист."),
        ("grooving", "Канавка"),
        ("threading", "Резьба"),
        ("endmill", "Концевая фреза"),
        ("engraver", "Гравировка"),
        ("lathe_face", "Торец"),
        ("lathe_od_rough", "Точение черн."),
        ("lathe_od_finish", "Точение чист."),
        ("lathe_od_groove", "Канавка"),
        ("lathe_od_thread", "Резьба"),
        ("lathe_drill", "Сверление осевое"),
        ("drill", "Сверление"),
        ("Facing", "Торцевание"),
        ("OD Rough Turning", "Точение черн. наруж."),
        ("OD Finish Turning & Chamfers", "Точение чист. и фаски"),
        ("OD Finish Turning", "Точение чист. наруж."),
        ("Thread Relief Groove", "Канавка под резьбу"),
        ("External Thread", "Резьба наружная"),
        ("Axial Drilling", "Сверление осевое"),
        ("(140 deg)", "(140°)"),
        ("Steel 45 (Medium Carbon / C45 / AISI 1045)", "AISI 1045, "),
        ("Steel 45 (Medium Carbon / C45), ", ""),
        ("Steel 45 (Medium Carbon / C45)", "Сталь 45"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    return s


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
    lang: str = "en",
    paper: str = "a4_landscape",
    cost_params: Optional[CostParameters] = None,
) -> str:
    """Render a strict classic B&W printable CNC Setup Sheet HTML document."""
    l_norm, p_norm = _validate_lang_paper(lang, paper)
    tr = _I18N[l_norm]
    is_portrait = p_norm == "a4_portrait"
    page_css_size = "A4 portrait" if is_portrait else "A4 landscape"
    page_max_w = "794px" if is_portrait else "1120px"
    base_font_px = "10px" if is_portrait else "11px"
    cell_pad = "3px 4px" if is_portrait else "4px 5px"

    data = build_setup_sheet_data(
        project,
        toolpaths,
        simulations=simulations,
        gcode_reports=gcode_reports,
        setup_id=setup_id,
        machine=machine,
        materials=materials,
        holders=holders,
        lang=l_norm,
        paper=p_norm,
        cost_params=cost_params,
    )

    tool_rows_html = "\n".join(
        f"""
        <tr>
          <td class="num">T{t.number:02d}</td>
          <td class="num">H{t.length_offset_h:02d}</td>
          <td class="num">D{t.radius_offset_d:02d}</td>
          <td class="num">{t.turret_station}</td>
          <td>{_esc(_ru_sheet_text(t.name, l_norm))}</td>
          <td>{_esc(_ru_sheet_text(t.category, l_norm))}</td>
          <td class="num">{t.diameter_mm:g}</td>
          <td class="num">{t.nose_radius_mm:g}</td>
          <td class="num">{t.overall_length_mm:g}</td>
          <td>{_esc(_ru_sheet_text(t.holder_name, l_norm))}{f" ({_esc(t.holder_taper)}, L={t.holder_gauge_length_mm:g})" if t.holder_gauge_length_mm else ""}</td>
          <td class="num">{t.max_rpm}</td>
        </tr>"""
        for t in data.tools
    ) or f'<tr><td colspan="11" class="center">{_esc(tr["no_tools"])}</td></tr>'

    mm_u = _esc(tr["mm_unit"])
    wcs_rows_html = "\n".join(
        f"""
        <tr>
          <td class="center mono"><strong>{_esc(w.wcs_code)}</strong></td>
          <td>{_esc(_ru_sheet_text(w.setup_name, l_norm))} (O{w.program_number})</td>
          <td class="mono num">{w.origin_x_mm:g} / {w.origin_y_mm:g} / {w.origin_z_mm:g}</td>
          <td class="num">{w.part_z_length_mm:g} {mm_u}</td>
          <td class="num">{f"{w.chuck_z_limit_mm:g}" if w.chuck_z_limit_mm is not None else "-"}</td>
          <td class="center">{_esc(tr['flipped_word'] if w.flipped else tr['primary_word'])}</td>
        </tr>"""
        for w in data.wcs_table
    )
    setups_overview_rows = "\n".join(
        f"""
        <tr>
          <td><strong>{_esc(_ru_sheet_text(s.setup_name, l_norm))}</strong> (O{s.program_number})</td>
          <td class="center">{_esc(s.wcs_code)}</td>
          <td>{_esc(s.material_gost)} [ISO {_esc(s.material_iso_group)}]</td>
          <td>{_esc(_localize_stock_summary(s.stock_summary, l_norm))}</td>
          <td class="num">{f"{s.chuck_z_limit:g} {mm_u}" if s.chuck_z_limit is not None else "-"}</td>
          <td class="num">{_esc(_format_time_mm_ss(s.total_time_sec, tr["sec_unit"]))}</td>
        </tr>"""
        for s in data.setups
    )

    setups_detail_html: list[str] = []
    for s in data.setups:
        op_rows = "\n".join(
            f"""
            <tr class="{'disabled-row' if not op.enabled else ''}">
              <td class="num">{op.index}</td>
              <td>{_esc(_ru_sheet_text(op.name, l_norm))}<div class="sub">{_esc(_ru_sheet_text(op.kind, l_norm))}{' [OFF]' if not op.enabled else ''}</div></td>
              <td class="center mono">{_esc(op.tool_code)}</td>
              <td class="mono">{op.vc_m_min:g} / {op.spindle_rpm} / {op.feed_value:g} {_esc(tr['feed_min_unit'] if op.feed_unit == 'mm/min' else tr['feed_rev_unit'])}</td>
              <td class="num mono">{op.cutting_power_kw:.2f} / {op.spindle_power_limit_kw:.1f} ({op.power_utilization_pct:.0f}%){' !' if op.spindle_overload else ''}</td>
              <td class="num">{op.cutting_length_mm:.1f}</td>
              <td class="num">{op.estimated_time_sec:.1f}</td>
              <td class="num">{op.block_count}</td>
            </tr>"""
            for op in s.operations
        ) or f'<tr><td colspan="8" class="center">{_esc(tr["no_ops"])}</td></tr>'

        saf = s.safety
        gc_status = tr["not_checked"] if not saf.gcode_checked else (tr["pass"] if saf.gcode_valid else tr["fail"])
        col_status = (
            tr["not_run"]
            if not saf.simulation_checked
            else (tr["zero_colls_pass"] if saf.collision_free else f"{saf.collision_count} {tr['colls_fail_suffix']}")
        )
        cycles_text = ", ".join(saf.cycles_detected) if saf.cycles_detected else tr["linear_basic"]
        issues_list = saf.collision_messages + saf.issues
        issues_html = ""
        if issues_list:
            items = "".join(f"<li>{_esc(msg)}</li>" for msg in issues_list[:15])
            issues_html = f'<div class="issues"><strong>{_esc(tr["notes_alerts"])}</strong><ul>{items}</ul></div>'

        setups_detail_html.append(
            f"""
            <section class="setup-block">
              <h2>{_esc(tr['setup_prefix'])} {_esc(_ru_sheet_text(s.setup_name, l_norm))} &mdash; {_esc(tr['program_word'])} O{s.program_number} ({_esc(s.wcs_code)})</h2>
              <table class="meta-table">
                <tbody>
                  <tr>
                    <th>{_esc(tr['wcs_origin'])}</th>
                    <td>{_esc(s.wcs_code)} / Z0={s.wcs_origin_z:g} {mm_u} ({_esc(tr['length_word'])} {s.part_z_length:g} {mm_u}, {_esc(tr['flipped_word'] if s.flipped else tr['primary_word'])})</td>
                    <th>{_esc(tr['col_chuck_limit'])}</th>
                    <td>{f"{s.chuck_z_limit:g} {mm_u}" if s.chuck_z_limit is not None else _esc(tr['na_milling'])}</td>
                  </tr>
                  <tr>
                    <th>{_esc(tr['material_lbl'])}</th>
                    <td>{_esc(s.material_gost)} ({_esc(_ru_sheet_text(s.material_name, l_norm))}ISO {_esc(s.material_iso_group)}, {s.material_hardness_hb} HB)</td>
                    <th>{_esc(tr['stock_lbl'])}</th>
                    <td>{_esc(_localize_stock_summary(s.stock_summary, l_norm))}</td>
                  </tr>
                  <tr>
                    <th>{_esc(tr['cutting_length_lbl'])}</th>
                    <td>{s.total_cutting_length_mm:.2f} {mm_u}</td>
                    <th>{_esc(tr['total_cycle_lbl'])}</th>
                    <td><strong>{_esc(_format_time_mm_ss(s.total_time_sec, tr['sec_unit']))}</strong></td>
                  </tr>
                  {f'<tr><th>{_esc(tr["cycle_breakdown_lbl"])}</th><td colspan="3" class="mono">{"Резание" if l_norm == "ru" else "Cut"} {s.cycle_time_breakdown.get("cutting_sec", 0):.2f}{tr["sec_unit"]} | G00 {s.cycle_time_breakdown.get("rapid_sec", 0):.2f}{tr["sec_unit"]} | {"Разгон" if l_norm == "ru" else "Accel"} {s.cycle_time_breakdown.get("accel_overhead_sec", 0):.2f}{tr["sec_unit"]} | {"Смена инстр." if l_norm == "ru" else "ATC"} {s.cycle_time_breakdown.get("tool_change_sec", 0):.2f}{tr["sec_unit"]} | {"Шпиндель" if l_norm == "ru" else "Spindle"} {s.cycle_time_breakdown.get("spindle_sec", 0):.2f}{tr["sec_unit"]} | G04 {s.cycle_time_breakdown.get("dwell_sec", 0):.2f}{tr["sec_unit"]}</td></tr>' if s.cycle_time_breakdown else ''}
                </tbody>
              </table>

              {_render_setup_3d_sketch_svg(s, l_norm)}

              <h3>{_esc(tr['operation_sheet'])}</h3>
              <table class="data-table">
                <thead>
                  <tr>
                    <th class="num">#</th>
                    <th>{_esc(tr['col_op'])}</th>
                    <th class="center">{_esc(tr['col_tool'])}</th>
                    <th>{_esc(tr['col_regime'])}</th>
                    <th class="num">{_esc(tr['col_kienzle'])}</th>
                    <th class="num">{_esc(tr['col_cut_mm'])}</th>
                    <th class="num">{_esc(tr['col_time_s'])}</th>
                    <th class="num">{_esc(tr['col_blocks'])}</th>
                  </tr>
                </thead>
                <tbody>
                  {op_rows}
                </tbody>
              </table>

              <h3>{_esc(tr['safety_summary'])}</h3>
              <table class="data-table safety-table">
                <thead>
                  <tr>
                    <th>{_esc(tr['col_gc_ver'])}</th>
                    <th>{_esc(tr['col_colls'])}</th>
                    <th>{_esc(tr['col_cycles'])}</th>
                    <th>{_esc(tr['col_tnrc'])}</th>
                    <th>{_esc(tr['col_retracts'])}</th>
                    <th>{_esc(tr['col_polar_rtcp'])}</th>
                    <th>{_esc(tr['col_prog_end'])}</th>
                    <th class="num">{_esc(tr['col_lines_arcs'])}</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td class="center"><strong>{_esc(gc_status)}</strong></td>
                    <td class="center">{_esc(col_status)}</td>
                    <td>{_esc(cycles_text)}</td>
                    <td class="center">{_esc(_bool_label(saf.tnrc_balanced, tr['balanced'], tr['unbalanced']))}</td>
                    <td class="center">{_esc(_bool_label(saf.has_safe_retract, tr['present'], tr['missing']))}</td>
                    <td class="center">{_bool_label(saf.polar_balanced, "OK", "ERR")} / {_bool_label(saf.rtcp_balanced, "OK", "ERR")} / {_bool_label(saf.hsm_balanced, "OK", "ERR")}</td>
                    <td class="center">{_esc(_bool_label(saf.has_program_end, "M30/M02", tr['missing']))}</td>
                    <td class="num">{saf.gcode_line_count} / {saf.arcs_count}</td>
                  </tr>
                </tbody>
              </table>
              {issues_html}
            </section>
            """
        )

    pmi_html = _render_pmi_section_html(data.pmi, tr)
    wh_html = _render_workholding_section_html(data.workholding_plan, tr, l_norm)
    econ_html = _render_economics_section_html(data.economics, tr, l_norm)

    return f"""<!DOCTYPE html>
<html lang="{_esc(l_norm)}">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="icon" href="data:," />
  <title>{_esc(tr['doc_title_prefix'])} - {_esc(data.project_name)}</title>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: #ffffff;
      color: #000000;
      font-family: "Times New Roman", "Arial", sans-serif;
      font-size: {base_font_px};
      line-height: 1.35;
    }}
    .page {{
      max-width: {page_max_w};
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
      padding: {cell_pad};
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
    .mono {{ font-family: "Consolas", "Courier New", monospace; font-size: {"9.5px" if is_portrait else "10.5px"}; }}
    .sub {{ font-size: 9px; margin-top: 1px; }}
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
    .sheet-overview, .sheet-process {{ display: contents; }}
    @media screen and (min-width: 1320px) {{
      .page {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        grid-template-rows: auto auto 1fr;
        column-gap: 24px;
        max-width: 1840px;
        padding: 14px 18px;
        font-size: 10.5px;
        line-height: 1.14;
      }}
      .sheet-overview, .sheet-process {{ display: block; min-width: 0; overflow-x: auto; }}
      .sheet-process {{ grid-area: 1 / 2 / 4 / 3; }}
      .sheet-process .setup-block:first-child, .setup-block:first-child h2 {{ margin-top: 0; }}
      .page .mono {{ font-size: 10px; }}
      .page h3 {{ margin: 8px 0 4px; }}
      .page td {{ overflow-wrap: break-word; text-wrap: pretty; }}
      .page th {{ text-wrap: balance; }}
      .page th.num {{ white-space: normal; }}
      .page table.data-table :is(th,td), .page table.meta-table :is(th,td) {{ padding: 2px 3px; }}
      .page .setup-sketch svg {{ margin: 0 auto; height: auto; width: min(100%, 334px); }}
      .page .sheet-process .data-table :is(th,td) {{ padding-block: 1.5px; }}
      .page .sheet-process .mono {{ font-size: 9.5px; }}
      .page h2 {{ margin: 9px 0 4px; }}
      .page .sub {{ margin: 0; }}
      .page .doc-header {{ padding: 7px 9px; }}
      .page .sign-grid td {{ height: 38px; }}
      .page .print-bar {{ margin-top: 10px; padding-top: 8px; }}
      .sign-grid {{ align-self: start; }}
      .print-bar {{ align-self: start; }}
    }}
    @page {{
      size: {page_css_size};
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
      h2, h3 {{
        page-break-after: avoid;
        break-after: avoid;
      }}
      table.data-table thead, table.meta-table thead {{
        display: table-header-group;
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
    <div class="sheet-overview">
    <header class="doc-header">
      <div class="doc-header-top">
        <h1>{_esc(tr['h1'])}</h1>
        <span class="mono">OpenCAM v{_esc(data.opencam_version)} | {_esc(data.generated_at_utc)}</span>
      </div>
      <table class="doc-meta-grid">
        <tbody>
          <tr>
            <td class="lbl">{_esc(tr['project_part'])}</td>
            <td><strong>{_esc(_ru_sheet_text(data.project_name, l_norm))}</strong> ({_esc(data.part_filename)})</td>
            <td class="lbl">{_esc(tr['machine'])}</td>
            <td>{_esc(_ru_sheet_text(f"{data.machine_name} ({data.machine_manufacturer})", l_norm))}</td>
          </tr>
          <tr>
            <td class="lbl">{_esc(tr['controller_post'])}</td>
            <td>{_esc(data.controller_dialect)}</td>
            <td class="lbl">{_esc(tr['spindle_limits'])}</td>
            <td>{_esc(tr['spindle_main'])} {data.spindle_max_rpm} {_esc(tr['rpm_unit'])} / {_esc(tr['spindle_live'])} {data.live_tool_max_rpm} {_esc(tr['rpm_unit'])} / {data.spindle_power_kw:g} {_esc(tr['kw_unit'])}</td>
          </tr>
          <tr>
            <td class="lbl">{_esc(tr['units'])}</td>
            <td>{_esc(data.units)}</td>
            <td class="lbl">{_esc(tr['total_cycle_time'])}</td>
            <td><strong>{_esc(_format_time_mm_ss(data.total_time_sec, tr['sec_unit']))}</strong> | {_esc(tr['cut_length'])} {data.total_cutting_length_mm:.2f} {mm_u}</td>
          </tr>
        </tbody>
      </table>
    </header>

    <h2>{_esc(tr['setups_overview'])}</h2>
    <table class="data-table">
      <thead>
        <tr>
          <th>{_esc(tr['col_setup_prog'])}</th>
          <th class="center">{_esc(tr['col_wcs'])}</th>
          <th>{_esc(tr['col_material'])}</th>
          <th>{_esc(tr['col_stock'])}</th>
          <th class="num">{_esc(tr['col_chuck_limit'])}</th>
          <th class="num">{_esc(tr['col_mach_time'])}</th>
        </tr>
      </thead>
      <tbody>
        {setups_overview_rows}
      </tbody>
    </table>

    {pmi_html}
    {wh_html}

    <h2>{_esc(tr['wcs_section'])}</h2>
    <table class="data-table">
      <thead>
        <tr>
          <th class="center">{_esc(tr['col_wcs'])}</th>
          <th>{_esc(tr['col_setup_prog'])}</th>
          <th class="num">{_esc(tr['col_origin_xyz'])}</th>
          <th class="num">{_esc(tr['length_word'])}</th>
          <th class="num">{_esc(tr['col_chuck_limit'])}</th>
          <th class="center">{_esc(tr['col_orient'])}</th>
        </tr>
      </thead>
      <tbody>
        {wcs_rows_html}
      </tbody>
    </table>

    <h2>{_esc(tr['tooling_list'])}</h2>
    <table class="data-table">
      <thead>
        <tr>
          <th class="num">{_esc(tr['col_tool'])}</th>
          <th class="num">{_esc(tr['col_h'])}</th>
          <th class="num">{_esc(tr['col_d_corr'])}</th>
          <th class="num">{_esc(tr['col_stn'])}</th>
          <th>{_esc(tr['col_desc'])}</th>
          <th>{_esc(tr['col_cat'])}</th>
          <th class="num">{_esc(tr['col_d'])}</th>
          <th class="num">{_esc(tr['col_re'])}</th>
          <th class="num">{_esc(tr['col_oal'])}</th>
          <th>{_esc(tr['col_holder'])}</th>
          <th class="num">{_esc(tr['col_max_rpm'])}</th>
        </tr>
      </thead>
      <tbody>
        {tool_rows_html}
      </tbody>
    </table>

    </div>
    <div class="sheet-process">
    {"".join(setups_detail_html)}

    {econ_html}
    </div>

    <table class="sign-grid">
      <tbody>
        <tr>
          <td><strong>{_esc(tr['gost_stamp_doc'])}</strong><div class="mono">OC-{_esc(data.project_name[:18])}</div></td>
          <td colspan="2"><strong>{_esc(tr['gost_stamp_part'])}</strong><div>{_esc(data.part_filename)} | {_esc(_ru_sheet_text(data.machine_name, l_norm))}</div></td>
          <td><strong>{_esc(tr['gost_stamp_mass'])}</strong><div class="mono">1 / 1</div></td>
        </tr>
        <tr>
          <td>{_esc(tr['gost_stamp_dev'])}<div class="sub">{_esc(tr['sign_prepared'])}</div></td>
          <td>{_esc(tr['gost_stamp_chk'])}<div class="sub">{_esc(tr['sign_checked'])}</div></td>
          <td>{_esc(tr['gost_stamp_tctrl'])}<div class="sub">{_esc(tr['sign_operator'])}</div></td>
          <td>{_esc(tr['gost_stamp_appr'])}<div class="sub">{_esc(tr['sign_date'])}</div></td>
        </tr>
      </tbody>
    </table>

    <div class="print-bar no-print">
      <span class="mono">{_esc(tr['print_hint'])}</span>
      <button type="button" class="print-btn" onclick="window.print()">{_esc(tr['print_btn'])}</button>
    </div>
  </div>
</body>
</html>
"""
