"""Extended Taylor Tool-Life & Part Manufacturing Cost Estimator.

Implements the extended Taylor tool-life equation:
    Vc * T^n * f^a * ap^b = C
calibrated per ISO 513 workpiece material group (P / M / K / N / S) and cutting tool
category, combined with full batch manufacturing cost modeling (machine hourly rate,
tool/insert amortization, billet material cost from volume & density, and setup/changeover).
"""

from __future__ import annotations

import math
from typing import Mapping, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import SetupToolpath
from opencam.models.machines import MachineProfile, get_machine_profile
from opencam.models.materials import MaterialSpec, get_material
from opencam.models.project import OperationSpec, ProjectSpec, StockKind, StockSpec
from opencam.models.tools import ToolCategory, ToolSpec, compute_cutting_conditions

# Extended Taylor constants (n, a, b, C_ref, ref_vc_factor) for coated carbide tools per ISO 513 group
_TAYLOR_ISO_TABLE: dict[str, tuple[float, float, float, float, float]] = {
    "P": (0.25, 0.35, 0.15, 340.0, 1.00),
    "M": (0.22, 0.38, 0.18, 162.0, 0.62),
    "K": (0.26, 0.32, 0.14, 440.0, 1.05),
    "N": (0.32, 0.28, 0.12, 1580.0, 2.35),
    "S": (0.18, 0.40, 0.20, 68.0, 0.35),
}

# Reference raw bar/plate material prices (USD / kg)
_DEFAULT_MATERIAL_PRICE_BY_ISO: dict[str, float] = {
    "P": 2.2,
    "M": 6.5,
    "K": 1.8,
    "N": 5.5,
    "S": 42.0,
}

# Reference unit tool / insert cost (USD) and usable cutting edges per tool/insert
_TOOL_ECONOMICS_DEFAULTS: dict[ToolCategory, tuple[float, int, float]] = {
    # category: (unit_cost_usd, edges_per_unit, intermittent_cut_factor)
    ToolCategory.TURNING_ROUGH: (14.0, 4, 1.00),
    ToolCategory.TURNING_FINISH: (13.0, 4, 1.00),
    ToolCategory.GROOVING: (16.0, 2, 0.92),
    ToolCategory.PARTING: (15.0, 1, 0.85),
    ToolCategory.THREADING: (18.0, 3, 0.90),
    ToolCategory.BORING: (12.0, 2, 0.95),
    ToolCategory.DRILL: (24.0, 1, 0.88),
    ToolCategory.TAP: (28.0, 1, 0.82),
    ToolCategory.ENDMILL: (38.0, 1, 0.82),
    ToolCategory.BALLMILL: (44.0, 1, 0.84),
    ToolCategory.ENGRAVER: (18.0, 1, 0.85),
}


class CostParameters(BaseModel):
    """Shop-floor cost and batch production parameters."""

    batch_size: int = Field(default=100, ge=1, le=1_000_000)
    machine_hourly_rate: float = Field(default=65.0, gt=0.0, description="Machine + operator hourly rate")
    setup_hourly_rate: float = Field(default=55.0, gt=0.0, description="Setter / programmer setup hourly rate")
    setup_time_min_per_setup: float = Field(default=25.0, ge=0.0, description="Changeover/setup time per setup (min)")
    part_load_unload_sec: float = Field(default=18.0, ge=0.0, description="Manual/robot load-unload time per part (s)")
    tool_change_time_sec: float = Field(default=5.0, ge=0.0, description="Average ATC/turret index time per tool change (s)")
    material_price_per_kg: Optional[float] = Field(default=None, gt=0.0, description="Override raw material price per kg")
    scrap_allowance_pct: float = Field(default=2.0, ge=0.0, le=50.0, description="Bar-end / scrap allowance (%)")
    currency: str = Field(default="USD", min_length=1, max_length=8)
    tool_cost_overrides: dict[str, float] = Field(default_factory=dict, description="Optional tool_id -> unit cost override")


class OperationToolLifeEstimate(BaseModel):
    """Extended Taylor tool-life estimate for one CAM operation."""

    setup_id: str
    operation_id: str
    operation_name: str
    operation_kind: str
    tool_id: str
    tool_code: str
    tool_name: str
    material_key: str
    iso_group: str
    vc_m_min: float
    feed_mm: float
    ap_mm: float
    taylor_n: float
    taylor_a: float
    taylor_b: float
    taylor_c: float
    cutting_time_sec: float
    expected_tool_life_min: float
    edge_wear_pct_per_part: float
    parts_per_edge: int
    tool_cost_per_part: float
    warning: Optional[str] = None


class ToolLifeSummary(BaseModel):
    """Aggregated Palmgren-Miner wear & cost summary for one unique cutting tool across all setups."""

    tool_id: str
    tool_code: str
    tool_name: str
    category: str
    edges_per_tool: int
    unit_tool_cost: float
    cost_per_edge: float
    total_cutting_time_sec_per_part: float
    effective_tool_life_min: float
    edge_wear_pct_per_part: float
    parts_per_edge: int
    edges_needed_for_batch: int
    tool_cost_per_part: float
    tool_cost_batch: float
    warning: Optional[str] = None


class ManufacturingEconomicsReport(BaseModel):
    """Complete Taylor tool-life & single-part / batch manufacturing cost report."""

    schema_version: str = "1.0"
    project_name: str
    machine_key: str
    machine_name: str
    currency: str
    batch_size: int
    material_key: str
    material_name: str
    material_iso_group: str
    density_kg_m3: float
    stock_volume_cm3: float
    stock_mass_kg: float
    material_price_per_kg: float
    num_setups: int
    tool_change_count: int
    machining_time_sec_per_part: float
    handling_and_tc_time_sec_per_part: float
    total_cycle_time_sec_per_part: float
    total_setup_time_min: float
    total_batch_time_hours: float
    machine_cost_per_part: float
    material_cost_per_part: float
    tooling_cost_per_part: float
    setup_cost_per_part: float
    total_cost_per_part: float
    machine_cost_batch: float
    material_cost_batch: float
    tooling_cost_batch: float
    setup_cost_batch: float
    total_batch_cost: float
    cost_breakdown_pct: dict[str, float] = Field(default_factory=dict)
    operations: list[OperationToolLifeEstimate] = Field(default_factory=list)
    tools: list[ToolLifeSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def default_material_price_per_kg(mat: MaterialSpec) -> float:
    """Return realistic reference raw billet price (USD/kg) for a workpiece material."""
    k = mat.key.lower()
    if "inconel" in k:
        return 68.0
    if "titanium" in k or "vt6" in k:
        return 42.0
    if "brass" in k or "bronze" in k:
        return 9.5
    if "316" in k:
        return 7.8
    if "30xgsa" in k or "40x" in k:
        return 3.2
    return _DEFAULT_MATERIAL_PRICE_BY_ISO.get(mat.iso_group.upper(), 2.5)


def compute_stock_volume_mm3(stock: StockSpec) -> float:
    """Compute raw stock billet volume (mm^3) from StockSpec geometry."""
    if stock.kind == StockKind.BOX:
        return round(float(stock.width) * float(stock.depth) * float(stock.height), 2)
    total_len = float(stock.length) + float(stock.face_allowance)
    inner_area = math.pi * (0.5 * float(stock.inner_diameter)) ** 2 if stock.inner_diameter > 0.0 else 0.0
    if stock.kind == StockKind.HEX_BAR:
        # Regular hexagon area from across-flats S: A = (sqrt(3)/2) * S^2
        outer_area = (math.sqrt(3.0) * 0.5) * (float(stock.diameter) ** 2)
    else:
        outer_area = math.pi * (0.5 * float(stock.diameter)) ** 2
    net_area = max(1.0, outer_area - inner_area)
    return round(net_area * max(1.0, total_len), 2)


def estimate_taylor_tool_life(
    vc_m_min: float,
    feed_mm: float,
    ap_mm: float,
    material: MaterialSpec,
    tool_category: ToolCategory = ToolCategory.TURNING_ROUGH,
) -> tuple[float, float, float, float, float]:
    """Compute extended Taylor tool life T (min) and constants (n, a, b, C_eff).

    Equation: Vc * T^n * f^a * ap^b = C_eff  =>  T = (C_eff / (Vc * f^a * ap^b))^(1/n)
    """
    iso = material.iso_group.upper()
    n, a, b, c_ref, ref_vc_fac = _TAYLOR_ISO_TABLE.get(iso, _TAYLOR_ISO_TABLE["P"])
    _, _, intermittent_fac = _TOOL_ECONOMICS_DEFAULTS.get(tool_category, (20.0, 1, 0.90))
    c_eff = c_ref * (max(material.vc_factor, 0.05) / max(ref_vc_fac, 0.05)) * intermittent_fac

    vc = max(float(vc_m_min), 1.0)
    f = max(float(feed_mm), 0.015)
    ap = max(float(ap_mm), 0.1)

    denom = vc * (f ** a) * (ap ** b)
    ratio = c_eff / max(denom, 1e-6)
    if ratio <= 0.0:
        t_min = 1.0
    else:
        # Clamp exponentiation safely to realistic industrial bounds [1.0, 600.0] min
        log_t = math.log(max(ratio, 1e-9)) / n
        if log_t > math.log(600.0):
            t_min = 600.0
        elif log_t < math.log(1.0):
            t_min = 1.0
        else:
            t_min = math.exp(log_t)

    return round(t_min, 2), n, a, b, round(c_eff, 2)


def _estimate_op_ap_mm(op: OperationSpec) -> float:
    p = op.params or {}
    for key in ("depth_of_cut", "z_step", "step_z", "ap_mm", "depth"):
        val = p.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    if "finish" in op.kind.value:
        return 0.4
    if "engrave" in op.kind.value:
        return 0.25
    return 2.0


def estimate_manufacturing_economics(
    project: ProjectSpec,
    toolpaths: Mapping[str, SetupToolpath],
    params: Optional[CostParameters] = None,
    *,
    setup_id: Optional[str] = None,
    machine: Optional[MachineProfile] = None,
    materials: Optional[Mapping[str, MaterialSpec]] = None,
) -> ManufacturingEconomicsReport:
    """Compute Taylor tool life per operation/tool and full single-part & batch manufacturing cost."""
    cfg = params if params is not None else CostParameters()
    if machine is not None:
        mach = machine
    else:
        try:
            mach = get_machine_profile(project.machine_key)
        except KeyError:
            mach = get_machine_profile("haas_sl30")

    selected_setups = [s for s in project.setups if not setup_id or s.id == setup_id]
    if not selected_setups and project.setups:
        selected_setups = [project.setups[0]]

    def _get_mat(key: str) -> MaterialSpec:
        k = key.strip().lower()
        if materials and k in materials:
            return materials[k]
        return get_material(k)

    primary_setup = selected_setups[0] if selected_setups else None
    primary_mat = _get_mat(primary_setup.stock.material) if primary_setup else get_material("steel_45")

    # Compute raw billet volume once for the part (avoid double-counting flipped Setup 2 stock!)
    if primary_setup is not None:
        stock_vol_mm3 = compute_stock_volume_mm3(primary_setup.stock)
    else:
        stock_vol_mm3 = 0.0
    stock_vol_cm3 = round(stock_vol_mm3 / 1000.0, 2)
    stock_mass_kg = round((stock_vol_mm3 * 1e-9) * primary_mat.density_kg_m3, 4)
    mat_price_kg = (
        float(cfg.material_price_per_kg)
        if cfg.material_price_per_kg is not None
        else default_material_price_per_kg(primary_mat)
    )
    material_cost_part = round(stock_mass_kg * mat_price_kg * (1.0 + cfg.scrap_allowance_pct / 100.0), 4)

    tool_by_id = {t.id: t for t in project.tools}
    op_estimates: list[OperationToolLifeEstimate] = []
    warnings: list[str] = []

    # Per-tool wear accumulators (Palmgren-Miner linear wear summation)
    tool_wear_fraction: dict[str, float] = {}
    tool_cut_sec: dict[str, float] = {}
    tool_ref_obj: dict[str, ToolSpec] = {}
    tool_warns: dict[str, list[str]] = {}

    total_machining_sec = 0.0
    total_tool_changes = 0

    for setup in selected_setups:
        mat = _get_mat(setup.stock.material)
        stp = toolpaths.get(setup.id)
        tp_by_op = {o.operation_id: o for o in (stp.operations if stp else [])}
        prev_tool_id: Optional[str] = None

        for op in setup.operations:
            if not op.enabled:
                continue
            tool = tool_by_id.get(op.tool_id)
            if tool is None:
                continue
            if prev_tool_id != op.tool_id:
                total_tool_changes += 1
                prev_tool_id = op.tool_id

            tp = tp_by_op.get(op.id)
            op_total_sec = float(tp.estimated_time_sec) if tp else 10.0
            total_machining_sec += op_total_sec

            # Estimate pure in-cut time (excluding tool change & rapid positioning overhead)
            if tp is not None:
                if tp.cutting_length_mm <= 1e-3 or op_total_sec <= 1e-6:
                    in_cut_sec = 0.0
                else:
                    cut_ratio = tp.cutting_length_mm / max(tp.cutting_length_mm + tp.rapid_length_mm * 0.15, 1e-3)
                    net_motion_sec = (op_total_sec - 3.0) if op_total_sec > 3.0 else op_total_sec
                    in_cut_sec = min(op_total_sec, max(0.05, net_motion_sec * min(1.0, max(0.15, cut_ratio))))
            else:
                in_cut_sec = max(0.0, op_total_sec * 0.7)

            ap_mm = _estimate_op_ap_mm(op)
            ref_d = (
                tool.diameter
                if (tool.live_tool or tool.category in {ToolCategory.DRILL, ToolCategory.TAP, ToolCategory.ENDMILL, ToolCategory.BALLMILL, ToolCategory.ENGRAVER})
                else setup.stock.diameter
            )
            cond = op.cutting
            if cond is None:
                cond = compute_cutting_conditions(
                    tool=tool,
                    material=setup.stock.material,
                    diameter_mm=max(ref_d, 1.0),
                    max_rpm=mach.live_tool_max_rpm if tool.live_tool else mach.spindle_max_rpm,
                    ap_mm=ap_mm,
                    spindle_power_kw=mach.spindle_power_kw,
                    material_spec=mat,
                )

            is_milling_tool = tool.live_tool or tool.category in {
                ToolCategory.ENDMILL,
                ToolCategory.BALLMILL,
                ToolCategory.ENGRAVER,
            }
            feed_for_taylor = cond.fz_mm_tooth if (cond.fz_mm_tooth > 0.0 and is_milling_tool) else cond.feed_per_rev
            t_min, n_exp, a_exp, b_exp, c_eff = estimate_taylor_tool_life(
                vc_m_min=cond.surface_speed_m_min,
                feed_mm=feed_for_taylor,
                ap_mm=ap_mm,
                material=mat,
                tool_category=tool.category,
            )

            default_unit_cost, edges_per_unit, _ = _TOOL_ECONOMICS_DEFAULTS.get(tool.category, (20.0, 1, 0.90))
            unit_cost = float(cfg.tool_cost_overrides.get(tool.id, default_unit_cost))
            cost_per_edge = unit_cost / max(edges_per_unit, 1)

            wear_frac = (in_cut_sec / 60.0) / max(t_min, 0.5) if in_cut_sec > 0.0 else 0.0
            wear_pct = round(wear_frac * 100.0, 3)
            parts_per_edge = int(max(1, math.floor(1.0 / wear_frac))) if wear_frac > 1e-6 else 99999
            op_tool_cost = round(wear_frac * cost_per_edge, 4)

            op_warn: Optional[str] = None
            if t_min < 10.0 and in_cut_sec > 0.0:
                op_warn = f"Low Taylor tool life ({t_min:.1f} min) on {mat.key} — consider lowering Vc"
                warnings.append(f"{op.name} ({tool.name}): {op_warn}")

            op_estimates.append(
                OperationToolLifeEstimate(
                    setup_id=setup.id,
                    operation_id=op.id,
                    operation_name=op.name,
                    operation_kind=op.kind.value,
                    tool_id=tool.id,
                    tool_code=f"T{tool.number:02d}{tool.offset:02d}",
                    tool_name=tool.name,
                    material_key=mat.key,
                    iso_group=mat.iso_group,
                    vc_m_min=round(cond.surface_speed_m_min, 1),
                    feed_mm=round(feed_for_taylor, 4),
                    ap_mm=round(ap_mm, 2),
                    taylor_n=n_exp,
                    taylor_a=a_exp,
                    taylor_b=b_exp,
                    taylor_c=c_eff,
                    cutting_time_sec=round(in_cut_sec, 2),
                    expected_tool_life_min=t_min,
                    edge_wear_pct_per_part=wear_pct,
                    parts_per_edge=parts_per_edge,
                    tool_cost_per_part=op_tool_cost,
                    warning=op_warn,
                )
            )

            tool_wear_fraction[tool.id] = tool_wear_fraction.get(tool.id, 0.0) + wear_frac
            tool_cut_sec[tool.id] = tool_cut_sec.get(tool.id, 0.0) + in_cut_sec
            tool_ref_obj[tool.id] = tool
            if op_warn:
                tool_warns.setdefault(tool.id, []).append(op_warn)

    # Aggregate tool life summaries per unique tool
    tool_summaries: list[ToolLifeSummary] = []
    tooling_cost_part_raw = 0.0
    for tid, tool in sorted(tool_ref_obj.items(), key=lambda kv: (kv[1].number, kv[1].offset)):
        default_unit_cost, edges_per_unit, _ = _TOOL_ECONOMICS_DEFAULTS.get(tool.category, (20.0, 1, 0.90))
        unit_cost = float(cfg.tool_cost_overrides.get(tid, default_unit_cost))
        cost_per_edge = unit_cost / max(edges_per_unit, 1)
        w_frac = tool_wear_fraction.get(tid, 0.0)
        c_sec = tool_cut_sec.get(tid, 0.0)
        eff_life_min = round((c_sec / 60.0) / w_frac, 2) if (w_frac > 1e-9 and c_sec > 0.0) else 600.0
        parts_per_edge = int(max(1, math.floor(1.0 / w_frac))) if w_frac > 1e-6 else 99999
        edges_needed = int(math.ceil(cfg.batch_size * w_frac)) if w_frac > 1e-9 else 0
        t_cost_part = w_frac * cost_per_edge
        tooling_cost_part_raw += t_cost_part

        tool_summaries.append(
            ToolLifeSummary(
                tool_id=tid,
                tool_code=f"T{tool.number:02d}{tool.offset:02d}",
                tool_name=tool.name,
                category=tool.category.value,
                edges_per_tool=edges_per_unit,
                unit_tool_cost=round(unit_cost, 2),
                cost_per_edge=round(cost_per_edge, 2),
                total_cutting_time_sec_per_part=round(c_sec, 2),
                effective_tool_life_min=eff_life_min,
                edge_wear_pct_per_part=round(w_frac * 100.0, 3),
                parts_per_edge=parts_per_edge,
                edges_needed_for_batch=edges_needed,
                tool_cost_per_part=round(t_cost_part, 4),
                tool_cost_batch=round(t_cost_part * cfg.batch_size, 2),
                warning=tool_warns[tid][0] if tid in tool_warns else None,
            )
        )

    num_setups = max(1, len(selected_setups))
    handling_tc_sec = round(cfg.part_load_unload_sec * num_setups + total_tool_changes * cfg.tool_change_time_sec, 2)
    total_cycle_sec = round(total_machining_sec + handling_tc_sec, 2)
    total_setup_min = round(num_setups * cfg.setup_time_min_per_setup, 2)

    machine_cost_part = round((total_cycle_sec / 3600.0) * cfg.machine_hourly_rate, 4)
    tooling_cost_part = round(tooling_cost_part_raw, 4)
    setup_cost_batch = round((total_setup_min / 60.0) * cfg.setup_hourly_rate, 2)
    setup_cost_part = round(setup_cost_batch / cfg.batch_size, 4)
    total_cost_part = round(machine_cost_part + material_cost_part + tooling_cost_part + setup_cost_part, 4)

    machine_cost_batch = round(machine_cost_part * cfg.batch_size, 2)
    material_cost_batch = round(material_cost_part * cfg.batch_size, 2)
    tooling_cost_batch = round(tooling_cost_part * cfg.batch_size, 2)
    total_batch_cost = round(machine_cost_batch + material_cost_batch + tooling_cost_batch + setup_cost_batch, 2)
    total_batch_hours = round((total_setup_min / 60.0) + (cfg.batch_size * total_cycle_sec / 3600.0), 2)

    denom_cost = max(total_cost_part, 1e-6)
    breakdown = {
        "machine": round(100.0 * machine_cost_part / denom_cost, 1),
        "material": round(100.0 * material_cost_part / denom_cost, 1),
        "tooling": round(100.0 * tooling_cost_part / denom_cost, 1),
        "setup": round(100.0 * setup_cost_part / denom_cost, 1),
    }

    return ManufacturingEconomicsReport(
        project_name=project.name,
        machine_key=mach.key,
        machine_name=mach.name,
        currency=cfg.currency.upper(),
        batch_size=cfg.batch_size,
        material_key=primary_mat.key,
        material_name=primary_mat.name,
        material_iso_group=primary_mat.iso_group,
        density_kg_m3=primary_mat.density_kg_m3,
        stock_volume_cm3=stock_vol_cm3,
        stock_mass_kg=stock_mass_kg,
        material_price_per_kg=round(mat_price_kg, 2),
        num_setups=num_setups,
        tool_change_count=total_tool_changes,
        machining_time_sec_per_part=round(total_machining_sec, 2),
        handling_and_tc_time_sec_per_part=handling_tc_sec,
        total_cycle_time_sec_per_part=total_cycle_sec,
        total_setup_time_min=total_setup_min,
        total_batch_time_hours=total_batch_hours,
        machine_cost_per_part=round(machine_cost_part, 4),
        material_cost_per_part=round(material_cost_part, 4),
        tooling_cost_per_part=round(tooling_cost_part, 4),
        setup_cost_per_part=round(setup_cost_part, 4),
        total_cost_per_part=round(total_cost_part, 4),
        machine_cost_batch=machine_cost_batch,
        material_cost_batch=material_cost_batch,
        tooling_cost_batch=tooling_cost_batch,
        setup_cost_batch=setup_cost_batch,
        total_batch_cost=total_batch_cost,
        cost_breakdown_pct=breakdown,
        operations=op_estimates,
        tools=tool_summaries,
        warnings=warnings,
    )


__all__ = [
    "CostParameters",
    "ManufacturingEconomicsReport",
    "OperationToolLifeEstimate",
    "ToolLifeSummary",
    "compute_stock_volume_mm3",
    "default_material_price_per_kg",
    "estimate_manufacturing_economics",
    "estimate_taylor_tool_life",
]
