"""Shop-Floor Machining Knowledge Base & Reusable Process Templates.

Allows manufacturing engineers to capture verified multi-operation machining sequences
(strategies, tool requirements, cycle options, and feed-optimization presets) into
disk-persisted templates (`templates.json`) and apply them to new projects with automatic
Kienzle cutting-condition recalculation (`Vc`, `RPM`, `feed`, `Fc`, `power_kW`) for the
target project's workpiece material and machine limits.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import FeedOptimizerConfig
from opencam.models.machines import MachineProfile
from opencam.models.materials import MaterialSpec, get_material
from opencam.models.project import OperationKind, OperationSpec, ProjectSpec, SetupSpec
from opencam.models.tools import (
    ToolCategory,
    ToolSpec,
    compute_cutting_conditions,
    default_mill_tool_library,
    default_turnmill_tool_library,
)


class TemplateOperationSpec(BaseModel):
    """Single reusable CAM operation step inside a ProcessTemplateSpec."""

    name: str
    kind: OperationKind
    enabled: bool = True
    tool_id: str
    tool_category: Optional[ToolCategory] = None
    channel: int = Field(default=1, ge=1, le=2)
    params: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class ProcessTemplateSpec(BaseModel):
    """Reusable shop-floor machining process template stored in UserLibraryStore."""

    id: str = Field(..., min_length=1, max_length=96)
    name: str = Field(..., min_length=1, max_length=160)
    description: str = ""
    category: Literal["turning", "millturn", "milling", "5axis", "custom"] = "custom"
    machine_kinds: list[str] = Field(default_factory=list)
    default_material: str = "steel_45"
    tags: list[str] = Field(default_factory=list)
    builtin: bool = False
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    feed_optimization: Optional[FeedOptimizerConfig] = None
    tools: list[ToolSpec] = Field(default_factory=list)
    operations: list[TemplateOperationSpec] = Field(default_factory=list)


class TemplateRegimeSummary(BaseModel):
    """Recalculated Kienzle cutting regime for one operation after applying a template."""

    operation_id: str
    operation_name: str
    operation_kind: str
    tool_id: str
    tool_name: str
    material_key: str
    iso_group: str
    vc_m_min: float
    rpm: int
    feed_per_rev: float
    feed_per_min: float
    cutting_force_n: float
    cutting_power_kw: float
    power_utilization_pct: float
    spindle_overload: bool = False


class ApplyTemplateResult(BaseModel):
    """Response payload when a ProcessTemplateSpec is applied to a project setup."""

    project_id: str
    setup_id: str
    template_id: str
    template_name: str
    source_material: str
    target_material: str
    operations_applied: int
    tools_added: list[str] = Field(default_factory=list)
    recalculated_regimes: list[TemplateRegimeSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    project: ProjectSpec


_CYRILLIC_TRANSLIT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def slugify_template_id(name: str) -> str:
    """Create a deterministic filesystem/URL-safe slug from a template display name (ASCII + Cyrillic)."""
    raw = name.strip()
    translit = "".join(_CYRILLIC_TRANSLIT.get(ch, ch) for ch in raw.lower())
    cleaned = re.sub(r"[^a-z0-9]+", "_", translit).strip("_")
    if cleaned:
        return cleaned[:64]
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8] if raw else "default"
    return f"custom_template_{digest}"


def _pick_tools(lib: list[ToolSpec], ids: set[str]) -> list[ToolSpec]:
    return [t.model_copy(deep=True) for t in lib if t.id in ids]


def default_process_templates() -> list[ProcessTemplateSpec]:
    """Built-in industrial shop-floor machining knowledge-base templates."""
    tm_lib = default_turnmill_tool_library()
    mill_lib = default_mill_tool_library()

    fitting_tpl = ProcessTemplateSpec(
        id="turning_threaded_fitting",
        name="Threaded Hydraulic Fitting (OD + Groove + Thread + C-Axis Hex)",
        description=(
            "Complete mill-turn sequence for threaded hydraulic fittings: Z0 facing, "
            "G71/explicit OD roughing, OD finish contour, relief groove, metric external thread, "
            "and C-axis polar hex milling."
        ),
        category="millturn",
        machine_kinds=["turn_mill", "lathe_2axis", "b_head_turnmill"],
        default_material="steel_45",
        tags=["fitting", "turning", "thread", "hex", "g71", "g76"],
        builtin=True,
        tools=_pick_tools(
            tm_lib,
            {"T03_OD_ROUGH", "T04_OD_FINISH", "T07_GROOVE_2", "T08_THREAD_60", "T10_ENDMILL_8"},
        ),
        operations=[
            TemplateOperationSpec(
                name="01 Facing Z0",
                kind=OperationKind.LATHE_FACE,
                tool_id="T03_OD_ROUGH",
                tool_category=ToolCategory.TURNING_ROUGH,
                params={"stock_radius": 20.0, "z_start": 1.0, "z_target": 0.0, "step_z": 1.0},
            ),
            TemplateOperationSpec(
                name="02 OD Rough Turning",
                kind=OperationKind.LATHE_OD_ROUGH,
                tool_id="T03_OD_ROUGH",
                tool_category=ToolCategory.TURNING_ROUGH,
                params={
                    "stock_radius": 20.0,
                    "profile": [
                        [13.5, 0.0],
                        [13.5, -18.0],
                        [18.5, -18.0],
                        [18.5, -36.0],
                    ],
                    "depth_of_cut": 1.2,
                    "allowance_x": 0.4,
                    "allowance_z": 0.15,
                    "use_g71": True,
                },
            ),
            TemplateOperationSpec(
                name="03 OD Finish Turning",
                kind=OperationKind.LATHE_OD_FINISH,
                tool_id="T04_OD_FINISH",
                tool_category=ToolCategory.TURNING_FINISH,
                params={
                    "stock_radius": 20.0,
                    "profile": [
                        [12.0, 0.0],
                        [13.5, -1.5],
                        [13.5, -18.0],
                        [18.5, -18.0],
                        [18.5, -36.0],
                    ],
                    "use_tnrc": False,
                },
            ),
            TemplateOperationSpec(
                name="04 Thread Relief Groove",
                kind=OperationKind.LATHE_OD_GROOVE,
                tool_id="T07_GROOVE_2",
                tool_category=ToolCategory.GROOVING,
                params={
                    "z_start": -15.5,
                    "z_end": -18.0,
                    "outer_diameter": 27.0,
                    "bottom_diameter": 24.4,
                },
            ),
            TemplateOperationSpec(
                name="05 External Thread M27x1.5",
                kind=OperationKind.LATHE_OD_THREAD,
                tool_id="T08_THREAD_60",
                tool_category=ToolCategory.THREADING,
                params={
                    "major_diameter": 27.0,
                    "pitch": 1.5,
                    "z_start": 3.0,
                    "z_end": -16.0,
                    "use_g76": False,
                },
            ),
            TemplateOperationSpec(
                name="06 C-Axis Polar Hex S32",
                kind=OperationKind.MILLTURN_HEX_C_AXIS,
                tool_id="T10_ENDMILL_8",
                tool_category=ToolCategory.ENDMILL,
                params={
                    "across_flats": 32.0,
                    "stock_diameter": 38.0,
                    "z_start": -19.0,
                    "z_end": -33.0,
                    "step_z": 5.0,
                },
            ),
        ],
    )

    deep_pocket_tpl = ProcessTemplateSpec(
        id="mill_deep_pocket_hsm",
        name="Deep Pocket HSM (Adaptive Clearing + Plunge Rough + Finish Contour)",
        description=(
            "High-speed 3-axis milling template for deep pockets: constant-engagement HSM adaptive "
            "clearing, deep-pocket axial plunge roughing, and finish wall contouring with intelligent "
            "feedrate corner/arc control enabled."
        ),
        category="milling",
        machine_kinds=["mill_3axis", "mill_5axis"],
        default_material="aluminum_6061",
        tags=["hsm", "adaptive", "plunge", "pocket", "milling"],
        builtin=True,
        feed_optimization=FeedOptimizerConfig(
            enabled=True,
            corner_angle_threshold_deg=35.0,
            min_corner_feed_ratio=0.5,
            arc_compensation_enabled=True,
        ),
        tools=_pick_tools(mill_lib, {"M02_ENDMILL_12", "M01_ENDMILL_6"}),
        operations=[
            TemplateOperationSpec(
                name="01 HSM Adaptive Pocket Clearing",
                kind=OperationKind.MILL_HSM_ADAPTIVE,
                tool_id="M02_ENDMILL_12",
                tool_category=ToolCategory.ENDMILL,
                params={
                    "boundary": [[-34.0, -24.0], [34.0, -24.0], [34.0, 24.0], [-34.0, 24.0]],
                    "z_top": 22.0,
                    "z_bottom": 10.0,
                    "z_step": 4.0,
                    "stepover_pct": 0.22,
                    "wall_stock": 0.3,
                    "z_safe": 45.0,
                },
            ),
            TemplateOperationSpec(
                name="02 Deep Pocket Axial Plunge Rough",
                kind=OperationKind.MILL_PLUNGE_ROUGH,
                tool_id="M02_ENDMILL_12",
                tool_category=ToolCategory.ENDMILL,
                params={
                    "boundary": [[-26.0, -18.0], [26.0, -18.0], [26.0, 18.0], [-26.0, 18.0]],
                    "z_top": 10.0,
                    "z_bottom": 4.0,
                    "step_x": 6.0,
                    "step_y": 6.0,
                    "z_safe": 45.0,
                },
            ),
            TemplateOperationSpec(
                name="03 Finish Pocket Wall Contour",
                kind=OperationKind.MILL_2D_CONTOUR,
                tool_id="M01_ENDMILL_6",
                tool_category=ToolCategory.ENDMILL,
                params={
                    "contour": [[-34.0, -24.0], [34.0, -24.0], [34.0, 24.0], [-34.0, 24.0]],
                    "side": "inside",
                    "z_top": 22.0,
                    "z_bottom": 10.0,
                    "z_step": 6.0,
                    "z_safe": 45.0,
                },
            ),
        ],
    )

    baxis_port_tpl = ProcessTemplateSpec(
        id="millturn_baxis_port",
        name="B-Axis Angled Port & Turn-Mill Prep (Face + OD + 45° B-Axis Port)",
        description=(
            "Multi-tasking B-axis turn-mill sequence for angled hydraulic/sensor ports: Z0 facing, "
            "OD roughing & finishing, followed by a 45-degree tilted B-axis drilling/porting cycle "
            "with G68.2 / CYCLE800 tilted workplane."
        ),
        category="millturn",
        machine_kinds=["b_head_turnmill", "turn_mill"],
        default_material="stainless_304",
        tags=["b_axis", "angled_port", "integrex", "multus", "turnmill"],
        builtin=True,
        tools=_pick_tools(
            tm_lib,
            {"T03_OD_ROUGH", "T04_OD_FINISH", "T06_DRILL_8"},
        ),
        operations=[
            TemplateOperationSpec(
                name="01 Facing Z0",
                kind=OperationKind.LATHE_FACE,
                tool_id="T03_OD_ROUGH",
                tool_category=ToolCategory.TURNING_ROUGH,
                params={"stock_radius": 22.0, "z_start": 1.0, "z_target": 0.0, "step_z": 1.0},
            ),
            TemplateOperationSpec(
                name="02 OD Rough Turning",
                kind=OperationKind.LATHE_OD_ROUGH,
                tool_id="T03_OD_ROUGH",
                tool_category=ToolCategory.TURNING_ROUGH,
                params={
                    "stock_radius": 22.0,
                    "profile": [[18.0, 0.0], [18.0, -35.0]],
                    "depth_of_cut": 1.2,
                    "allowance_x": 0.35,
                    "allowance_z": 0.15,
                },
            ),
            TemplateOperationSpec(
                name="03 OD Finish Turning",
                kind=OperationKind.LATHE_OD_FINISH,
                tool_id="T04_OD_FINISH",
                tool_category=ToolCategory.TURNING_FINISH,
                params={
                    "stock_radius": 22.0,
                    "profile": [[16.5, 0.0], [18.0, -1.5], [18.0, -35.0]],
                },
            ),
            TemplateOperationSpec(
                name="04 B-Axis 45deg Angled Port Drill",
                kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                tool_id="T06_DRILL_8",
                tool_category=ToolCategory.DRILL,
                params={
                    "feature_type": "drill",
                    "use_canned_cycle": True,
                    "plane_origin": [18.0, 0.0, -16.0],
                    "plane_normal": [0.707107, 0.0, 0.707107],
                    "hole_depth": 14.0,
                    "peck_q": 3.5,
                },
            ),
        ],
    )

    return [fitting_tpl, deep_pocket_tpl, baxis_port_tpl]


def create_template_from_project(
    project: ProjectSpec,
    *,
    name: str,
    template_id: Optional[str] = None,
    setup_id: Optional[str] = None,
    description: str = "",
    category: Optional[Literal["turning", "millturn", "milling", "5axis", "custom"]] = None,
    tags: Optional[list[str]] = None,
    machine: Optional[MachineProfile] = None,
) -> ProcessTemplateSpec:
    """Capture a project's setup operations and referenced tools into a reusable ProcessTemplateSpec."""
    setup = next((s for s in project.setups if not setup_id or s.id == setup_id), None)
    if setup is None:
        raise KeyError(f"Setup '{setup_id}' not found in project '{project.name}'")
    if not setup.operations:
        raise ValueError(f"Setup '{setup.id}' has no operations to save into a template")

    tool_by_id = {t.id: t for t in project.tools}
    used_tools: dict[str, ToolSpec] = {}
    tpl_ops: list[TemplateOperationSpec] = []

    for op in setup.operations:
        t_obj = tool_by_id.get(op.tool_id)
        if t_obj is not None and op.tool_id not in used_tools:
            used_tools[op.tool_id] = t_obj.model_copy(deep=True)
        tpl_ops.append(
            TemplateOperationSpec(
                name=op.name,
                kind=op.kind,
                enabled=op.enabled,
                tool_id=op.tool_id,
                tool_category=t_obj.category if t_obj is not None else None,
                channel=op.channel,
                params=dict(op.params or {}),
            )
        )

    eff_cat: Literal["turning", "millturn", "milling", "5axis", "custom"]
    if category is not None:
        eff_cat = category
    elif machine is not None:
        mk = machine.kind.value
        if "5axis" in mk:
            eff_cat = "5axis"
        elif "mill_3axis" in mk:
            eff_cat = "milling"
        elif "lathe" in mk:
            eff_cat = "turning"
        else:
            eff_cat = "millturn"
    else:
        eff_cat = "custom"

    tid = slugify_template_id(template_id or name)
    return ProcessTemplateSpec(
        id=tid,
        name=name.strip(),
        description=description.strip() or f"Saved from project '{project.name}' ({setup.name})",
        category=eff_cat,
        machine_kinds=[machine.kind.value] if machine is not None else [],
        default_material=setup.stock.material,
        tags=list(tags or []),
        builtin=False,
        feed_optimization=project.feed_optimization.model_copy(deep=True)
        if project.feed_optimization.enabled
        else None,
        tools=list(used_tools.values()),
        operations=tpl_ops,
    )


def _estimate_ap_mm(op: TemplateOperationSpec) -> float:
    p = op.params or {}
    for k in ("depth_of_cut", "z_step", "step_z", "ap_mm"):
        val = p.get(k)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    if "finish" in op.kind.value:
        return 0.4
    return 2.0


def _resolve_or_add_tool(
    project: ProjectSpec,
    t_op: TemplateOperationSpec,
    tpl_tools_by_id: dict[str, ToolSpec],
    added_tool_ids: list[str],
) -> ToolSpec:
    # 1. Exact ID match in target project
    for t in project.tools:
        if t.id == t_op.tool_id:
            return t

    # 2. Match by category (prefer closest diameter to template tool if known)
    tpl_tool = tpl_tools_by_id.get(t_op.tool_id)
    want_cat = t_op.tool_category or (tpl_tool.category if tpl_tool is not None else None)
    if want_cat is not None:
        same_cat = [t for t in project.tools if t.category == want_cat]
        if same_cat:
            if tpl_tool is not None:
                same_cat.sort(key=lambda t: abs(t.diameter - tpl_tool.diameter))
            return same_cat[0]

    # 3. Import tool from template tool list into target project with free tool number
    if tpl_tool is not None:
        used_nums = {t.number for t in project.tools}
        new_num = tpl_tool.number if tpl_tool.number not in used_nums else (max(used_nums, default=0) + 1)
        cloned = tpl_tool.model_copy(
            update={"number": new_num, "offset": new_num, "turret_station": new_num}
        )
        project.tools.append(cloned)
        added_tool_ids.append(cloned.id)
        return cloned

    # 4. Ultimate fallback: first tool in project
    if project.tools:
        return project.tools[0]
    raise ValueError(f"Cannot resolve tool '{t_op.tool_id}' for template operation '{t_op.name}'")


def apply_template_to_setup(
    project: ProjectSpec,
    setup: SetupSpec,
    template: ProcessTemplateSpec,
    machine: MachineProfile,
    *,
    material_spec: Optional[MaterialSpec] = None,
    replace_operations: bool = True,
) -> tuple[list[OperationSpec], list[str], list[TemplateRegimeSummary], list[str]]:
    """Apply a ProcessTemplateSpec to a project setup with automatic Kienzle cutting recalculation.

    Returns (applied_ops, added_tool_ids, recalculated_regimes, warnings).
    """
    mat = material_spec if material_spec is not None else get_material(setup.stock.material)
    tpl_tools_by_id = {t.id: t for t in template.tools}
    added_tool_ids: list[str] = []
    applied_ops: list[OperationSpec] = []
    regimes: list[TemplateRegimeSummary] = []
    warnings: list[str] = []

    if template.machine_kinds and machine.kind.value not in template.machine_kinds:
        warnings.append(
            f"Template '{template.id}' targets {template.machine_kinds}, "
            f"applied to machine '{machine.key}' ({machine.kind.value})."
        )

    existing_ids = set() if replace_operations else {o.id for o in setup.operations}
    seq_start = 1 if replace_operations else (len(setup.operations) + 1)

    for idx, t_op in enumerate(template.operations, start=seq_start):
        tool = _resolve_or_add_tool(project, t_op, tpl_tools_by_id, added_tool_ids)
        ap_mm = _estimate_ap_mm(t_op)

        is_rotating_tool = tool.live_tool or tool.category in {
            ToolCategory.DRILL,
            ToolCategory.TAP,
            ToolCategory.ENDMILL,
            ToolCategory.BALLMILL,
            ToolCategory.ENGRAVER,
        }
        ref_diam = max(tool.diameter, 1.0) if is_rotating_tool else max(setup.stock.diameter, 10.0)
        max_rpm = machine.live_tool_max_rpm if tool.live_tool else machine.spindle_max_rpm

        cond = compute_cutting_conditions(
            tool=tool,
            material=setup.stock.material,
            diameter_mm=ref_diam,
            max_rpm=max_rpm,
            ap_mm=ap_mm,
            spindle_power_kw=machine.spindle_power_kw,
            material_spec=mat,
        )

        op_id = f"tpl_{template.id}_{idx:02d}"
        while op_id in existing_ids:
            idx += 1
            op_id = f"tpl_{template.id}_{idx:02d}"
        existing_ids.add(op_id)

        params_copy = dict(t_op.params or {})
        # Harmonize max_rpm in params if present
        if "max_rpm" in params_copy:
            params_copy["max_rpm"] = max_rpm

        new_op = OperationSpec(
            id=op_id,
            name=t_op.name,
            kind=t_op.kind,
            enabled=t_op.enabled,
            tool_id=tool.id,
            channel=t_op.channel,
            cutting=cond,
            params=params_copy,
        )
        applied_ops.append(new_op)

        if cond.spindle_overload:
            warnings.append(
                f"{new_op.name}: Kienzle power ({cond.cutting_power_kw:.2f} kW) exceeds "
                f"machine limit ({cond.spindle_power_limit_kw:.2f} kW) on {mat.key}."
            )

        regimes.append(
            TemplateRegimeSummary(
                operation_id=new_op.id,
                operation_name=new_op.name,
                operation_kind=new_op.kind.value,
                tool_id=tool.id,
                tool_name=tool.name,
                material_key=mat.key,
                iso_group=mat.iso_group,
                vc_m_min=cond.surface_speed_m_min,
                rpm=cond.rpm,
                feed_per_rev=cond.feed_per_rev,
                feed_per_min=cond.feed_per_min,
                cutting_force_n=cond.cutting_force_n,
                cutting_power_kw=cond.cutting_power_kw,
                power_utilization_pct=cond.power_utilization_pct,
                spindle_overload=cond.spindle_overload,
            )
        )

    if replace_operations:
        setup.operations = applied_ops
    else:
        setup.operations.extend(applied_ops)

    if template.feed_optimization is not None:
        project.feed_optimization = template.feed_optimization.model_copy(deep=True)

    return applied_ops, added_tool_ids, regimes, warnings


__all__ = [
    "ApplyTemplateResult",
    "ProcessTemplateSpec",
    "TemplateOperationSpec",
    "TemplateRegimeSummary",
    "apply_template_to_setup",
    "create_template_from_project",
    "default_process_templates",
    "slugify_template_id",
]
