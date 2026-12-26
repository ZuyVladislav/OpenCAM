"""Shop-Floor Machining Knowledge Base & Reusable Process Templates.

Allows manufacturing engineers to capture verified multi-operation machining sequences
(strategies, tool requirements, cycle options, and feed-optimization presets) into
disk-persisted templates (`templates.json`) and apply them to new projects with automatic
Kienzle cutting-condition recalculation (`Vc`, `RPM`, `feed`, `Fc`, `power_kW`) for the
target project's workpiece material and machine limits.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import BaseModel, Field

from opencam.models.cldata import FeedOptimizerConfig
from opencam.models.machines import MachineProfile
from opencam.models.materials import MaterialSpec, get_material
from opencam.models.project import OperationKind, OperationSpec, ProjectSpec, SetupSpec, StockKind
from opencam.models.tools import (
    ToolCategory,
    ToolSpec,
    compute_cutting_conditions,
    default_mill_tool_library,
    default_turnmill_tool_library,
)

if TYPE_CHECKING:
    from opencam.geometry.analyzer import PartAnalysis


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
    geometry_adapted: bool = False
    adapted_fields: list[str] = Field(default_factory=list)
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


def _to_setup_local_z(z_global: float, origin_is_max_z: bool, min_z: float, max_z: float) -> float:
    return round(z_global - max_z, 3) if origin_is_max_z else round(min_z - z_global, 3)


def _extract_afr_turning_profile(
    analysis: Any,
    origin_is_max_z: bool,
    z_limit_abs: float,
) -> list[Any]:
    """Convert PartAnalysis.outer_profile into setup-local [radius, z] / arc dicts clipped to z_limit_abs."""
    raw = getattr(analysis, "outer_profile", None) or []
    if not raw:
        return []
    min_z = float(analysis.min_z)
    max_z = float(analysis.max_z)
    if len(raw) == 1:
        lz = _to_setup_local_z(float(raw[0].z), origin_is_max_z, min_z, max_z)
        return [[round(float(raw[0].radius), 3), lz]] if lz >= z_limit_abs - 0.05 else []

    segs: list[dict[str, Any]] = []
    for i in range(len(raw) - 1):
        pa = raw[i]
        pb = raw[i + 1]
        za = _to_setup_local_z(float(pa.z), origin_is_max_z, min_z, max_z)
        zb = _to_setup_local_z(float(pb.z), origin_is_max_z, min_z, max_z)
        ra = round(float(pa.radius), 3)
        rb = round(float(pb.radius), 3)
        segs.append({"ra": ra, "za": za, "rb": rb, "zb": zb})

    if segs[0]["za"] < segs[-1]["zb"]:
        segs = [{"ra": s["rb"], "za": s["zb"], "rb": s["ra"], "zb": s["za"]} for s in reversed(segs)]

    cleaned: list[list[float]] = []
    for seg in segs:
        ra, za, rb, zb = seg["ra"], seg["za"], seg["rb"], seg["zb"]
        if za < z_limit_abs - 1e-4 and zb < z_limit_abs - 1e-4:
            continue
        if za >= z_limit_abs - 1e-4 and zb < z_limit_abs - 1e-4:
            t = (za - z_limit_abs) / max(za - zb, 1e-9)
            rb = round(ra + t * (rb - ra), 3)
            zb = round(z_limit_abs, 3)
        elif zb >= z_limit_abs - 1e-4 and za < z_limit_abs - 1e-4:
            t = (zb - z_limit_abs) / max(zb - za, 1e-9)
            ra = round(rb + t * (ra - rb), 3)
            za = round(z_limit_abs, 3)

        if not cleaned or abs(ra - cleaned[-1][0]) > 0.002 or abs(za - cleaned[-1][1]) > 0.002:
            cleaned.append([ra, za])
        if abs(rb - cleaned[-1][0]) > 0.002 or abs(zb - cleaned[-1][1]) > 0.002:
            cleaned.append([rb, zb])

    return cleaned


def _scale_polygon_2d(
    poly: list[Any],
    *,
    src_cx: float,
    src_cy: float,
    scale_x: float,
    scale_y: float,
    dst_cx: float,
    dst_cy: float,
) -> list[list[float]]:
    out: list[list[float]] = []
    for pt in poly:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            nx = dst_cx + (float(pt[0]) - src_cx) * scale_x
            ny = dst_cy + (float(pt[1]) - src_cy) * scale_y
            out.append([round(nx, 3), round(ny, 3)])
    return out


def _adapt_template_operations_to_afr(
    template: ProcessTemplateSpec,
    setup: SetupSpec,
    analysis: Any,
    part_bbox: Optional[tuple[tuple[float, float, float], tuple[float, float, float]]] = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Adapt geometric parameters of template operations to real AFR PartAnalysis dimensions.

    Returns (adapted_params_per_op, adapted_field_names).
    """
    adapted_list: list[dict[str, Any]] = [dict(op.params or {}) for op in template.operations]
    adapted_fields: set[str] = set()

    # --- Compute rotational / turning reference dimensions ---
    length = max(float(getattr(analysis, "total_length", 0.0) or 0.0), 10.0)
    min_z = float(getattr(analysis, "min_z", 0.0) or 0.0)
    max_z = float(getattr(analysis, "max_z", length) or length)
    max_od = max(float(getattr(analysis, "max_outer_diameter", 0.0) or 0.0), 6.0)
    rec_stock_d = max(
        float(getattr(analysis, "recommended_stock_diameter", 0.0) or 0.0),
        float(setup.stock.diameter or 0.0),
        max_od,
    )
    hex_features = list(getattr(analysis, "hex_features", None) or [])
    threads = list(getattr(analysis, "threads", None) or [])
    grooves = list(getattr(analysis, "grooves", None) or [])
    holes = list(getattr(analysis, "holes", None) or [])
    tilted_holes = list(getattr(analysis, "tilted_holes", None) or [])
    tilted_planes = list(getattr(analysis, "tilted_planes", None) or [])

    if setup.stock.kind == StockKind.HEX_BAR and hex_features:
        cut_stock_r = round(float(hex_features[0].circumscribed_diameter) * 0.5, 3)
    elif setup.stock.kind == StockKind.HEX_BAR:
        cut_stock_r = round((float(setup.stock.diameter) * 0.5) / math.cos(math.pi / 6.0), 3)
    else:
        cut_stock_r = round(rec_stock_d * 0.5, 3)

    origin_is_max_z = bool(setup.wcs.flipped)
    chuck_limit = float(setup.wcs.chuck_z_limit)
    if hex_features:
        hf = hex_features[0]
        ha = _to_setup_local_z(float(hf.z_start), origin_is_max_z, min_z, max_z)
        hb = _to_setup_local_z(float(hf.z_end), origin_is_max_z, min_z, max_z)
        hex_hi, hex_lo = max(ha, hb), min(ha, hb)
        z_min_limit_target = round(hex_hi - 0.5, 3) if hex_hi < -4.0 else round(hex_lo - 0.5, 3)
    else:
        z_min_limit_target = round(-length * 0.72, 3)
    z_min_limit_target = round(max(z_min_limit_target, chuck_limit + 2.5), 3)
    if z_min_limit_target >= -1.0:
        z_min_limit_target = round(max(-length * 0.65, chuck_limit + 2.5), 3)

    afr_profile = _extract_afr_turning_profile(analysis, origin_is_max_z, z_min_limit_target)

    # --- Compute milling 2D/Z reference dimensions across all milling ops in the template ---
    if part_bbox is not None:
        bmin, bmax = part_bbox
        part_w = max(float(bmax[0] - bmin[0]), 12.0)
        part_d = max(float(bmax[1] - bmin[1]), 12.0)
        part_cx = 0.5 * float(bmin[0] + bmax[0])
        part_cy = 0.5 * float(bmin[1] + bmax[1])
        mill_z_top = round(float(bmax[2]), 3)
        mill_z_min = round(float(bmin[2]), 3)
        part_h = max(float(bmax[2] - bmin[2]), 4.0)
    else:
        part_w = max(float(setup.stock.width) - 4.0, max_od * 0.78, 20.0)
        part_d = max(float(setup.stock.depth) - 4.0, part_w * 0.8, 20.0)
        part_cx, part_cy = 0.0, 0.0
        mill_z_top = round(max_z, 3)
        mill_z_min = round(min_z, 3)
        part_h = max(length, float(setup.stock.height), 4.0)

    # Measure template's original milling XY and Z envelope separately for outside profile vs nested pockets
    mill_2d_kinds = {
        OperationKind.MILL_2D_CONTOUR,
        OperationKind.MILL_2D_POCKET,
        OperationKind.MILL_HSM_ADAPTIVE,
        OperationKind.MILL_PLUNGE_ROUGH,
        OperationKind.MILL_REST_MACHINING,
        OperationKind.MILL_TROCHOIDAL_SLOT,
    }
    tpl_inner_xs: list[float] = []
    tpl_inner_ys: list[float] = []
    tpl_outer_xs: list[float] = []
    tpl_outer_ys: list[float] = []
    tpl_z_tops: list[float] = []
    tpl_z_bots: list[float] = []
    for t_op in template.operations:
        if t_op.kind not in mill_2d_kinds:
            continue
        p = t_op.params or {}
        is_outside_contour = (
            t_op.kind == OperationKind.MILL_2D_CONTOUR
            and str(p.get("side", "outside")).strip().lower() == "outside"
        )
        for pkey in ("boundary", "contour"):
            pts = p.get(pkey)
            if isinstance(pts, list) and len(pts) >= 3:
                for pt in pts:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        if is_outside_contour:
                            tpl_outer_xs.append(float(pt[0]))
                            tpl_outer_ys.append(float(pt[1]))
                        else:
                            tpl_inner_xs.append(float(pt[0]))
                            tpl_inner_ys.append(float(pt[1]))
        if isinstance(p.get("z_top"), (int, float)):
            tpl_z_tops.append(float(p["z_top"]))
        if isinstance(p.get("z_bottom"), (int, float)):
            tpl_z_bots.append(float(p["z_bottom"]))

    has_inner_polys = bool(tpl_inner_xs and tpl_inner_ys)
    if has_inner_polys:
        tpl_in_cx = 0.5 * (min(tpl_inner_xs) + max(tpl_inner_xs))
        tpl_in_cy = 0.5 * (min(tpl_inner_ys) + max(tpl_inner_ys))
        tpl_in_w = max(max(tpl_inner_xs) - min(tpl_inner_xs), 1.0)
        tpl_in_d = max(max(tpl_inner_ys) - min(tpl_inner_ys), 1.0)
        mill_in_sx = max(8.0, part_w * 0.72) / tpl_in_w
        mill_in_sy = max(8.0, part_d * 0.72) / tpl_in_d
    else:
        tpl_in_cx = tpl_in_cy = 0.0
        mill_in_sx = mill_in_sy = 1.0

    has_outer_polys = bool(tpl_outer_xs and tpl_outer_ys)
    if has_outer_polys:
        tpl_out_cx = 0.5 * (min(tpl_outer_xs) + max(tpl_outer_xs))
        tpl_out_cy = 0.5 * (min(tpl_outer_ys) + max(tpl_outer_ys))
        tpl_out_w = max(max(tpl_outer_xs) - min(tpl_outer_xs), 1.0)
        tpl_out_d = max(max(tpl_outer_ys) - min(tpl_outer_ys), 1.0)
        mill_out_sx = max(8.0, part_w) / tpl_out_w
        mill_out_sy = max(8.0, part_d) / tpl_out_d
    else:
        tpl_out_cx = tpl_out_cy = 0.0
        mill_out_sx = mill_out_sy = 1.0

    has_mill_z = bool(tpl_z_tops and tpl_z_bots)
    has_mill_zbot_only = bool((not tpl_z_tops) and tpl_z_bots)
    target_depth = min(max(part_h * 0.75, 2.0), max(part_h - 1.5, 1.5))
    if has_mill_z:
        tpl_z_hi = max(tpl_z_tops)
        tpl_z_lo = min(tpl_z_bots)
        tpl_z_span = max(tpl_z_hi - tpl_z_lo, 1.0)
    else:
        tpl_z_hi = mill_z_top
        tpl_z_span = max(target_depth, 1.0)

    def _map_mill_z(z_val: float) -> float:
        frac = max(0.0, min(1.0, (tpl_z_hi - z_val) / tpl_z_span))
        mapped = mill_z_top - frac * target_depth
        return round(max(mill_z_min + 1.0, min(mill_z_top, mapped)), 3)

    idx_3plus2_plane = 0
    idx_3plus2_hole = 0

    for idx, t_op in enumerate(template.operations):
        p = adapted_list[idx]
        kind = t_op.kind

        if kind == OperationKind.LATHE_FACE:
            p["stock_radius"] = cut_stock_r
            adapted_fields.add("stock_radius")

        elif kind in {OperationKind.LATHE_OD_ROUGH, OperationKind.LATHE_OD_FINISH}:
            p["stock_radius"] = cut_stock_r
            adapted_fields.add("stock_radius")
            if len(afr_profile) >= 2:
                p["profile"] = afr_profile
                adapted_fields.add("profile")
            elif isinstance(p.get("profile"), list) and len(p["profile"]) >= 2:
                raw_prof = p["profile"]
                rs = [float(pt["r"]) if isinstance(pt, dict) else float(pt[0]) for pt in raw_prof]
                zs = [float(pt["z"]) if isinstance(pt, dict) else float(pt[1]) for pt in raw_prof]
                r_max_tpl = max(rs) if rs else 1.0
                z_min_tpl = min(zs) if zs else -1.0
                r_scale = (max_od * 0.5) / max(r_max_tpl, 1e-3)
                z_scale = z_min_limit_target / min(z_min_tpl, -1e-3)
                scaled_prof: list[list[float]] = []
                for pt in raw_prof:
                    pr = float(pt["r"]) if isinstance(pt, dict) else float(pt[0])
                    pz = float(pt["z"]) if isinstance(pt, dict) else float(pt[1])
                    scaled_prof.append([round(max(1.0, pr * r_scale), 3), round(pz * z_scale, 3)])
                p["profile"] = scaled_prof
                adapted_fields.add("profile")
            p["z_min_limit"] = z_min_limit_target
            adapted_fields.add("z_min_limit")

        elif kind == OperationKind.LATHE_OD_GROOVE:
            p["stock_radius"] = cut_stock_r
            adapted_fields.add("stock_radius")
            matched_g = None
            for g in grooves:
                ga = _to_setup_local_z(float(g.z_start), origin_is_max_z, min_z, max_z)
                gb = _to_setup_local_z(float(g.z_end), origin_is_max_z, min_z, max_z)
                if min(ga, gb) >= chuck_limit + 2.0 and max(ga, gb) <= 0.5:
                    matched_g = (max(ga, gb), min(ga, gb), g)
                    break
            if matched_g is not None:
                g_hi, g_lo, g = matched_g
                p["z_start"] = g_hi
                p["z_end"] = g_lo
                p["outer_diameter"] = round(float(g.shoulder_diameter), 3)
                p["bottom_diameter"] = round(float(g.bottom_diameter), 3)
                adapted_fields.update({"z_start", "z_end", "outer_diameter", "bottom_diameter"})
            else:
                ref_od = round(float(threads[0].nominal_diameter), 3) if threads else round(max_od, 3)
                tpl_od = float(p.get("outer_diameter", ref_od) or ref_od)
                tpl_bd = float(p.get("bottom_diameter", ref_od - 2.4) or (ref_od - 2.4))
                radial_drop = max(1.0, min(ref_od * 0.2, tpl_od - tpl_bd))
                p["outer_diameter"] = ref_od
                p["bottom_diameter"] = round(max(4.0, ref_od - radial_drop), 3)
                cur_ze = float(p.get("z_end", z_min_limit_target))
                if cur_ze < z_min_limit_target:
                    gw = max(2.0, abs(float(p.get("z_start", cur_ze + 2.5)) - cur_ze))
                    p["z_end"] = round(z_min_limit_target + 0.5, 3)
                    p["z_start"] = round(min(-1.0, p["z_end"] + gw), 3)
                adapted_fields.update({"outer_diameter", "bottom_diameter"})

        elif kind == OperationKind.LATHE_OD_THREAD:
            accessible_th = None
            for th in threads:
                ta = _to_setup_local_z(float(th.z_start), origin_is_max_z, min_z, max_z)
                tb = _to_setup_local_z(float(th.z_end), origin_is_max_z, min_z, max_z)
                th_hi, th_lo = max(ta, tb), min(ta, tb)
                if th_lo >= chuck_limit + 1.5 and th_hi >= -5.0:
                    accessible_th = (th, th_lo)
                    break
            if accessible_th is not None:
                th, th_lo = accessible_th
                th_z_end = round(max(th_lo, chuck_limit + 2.5), 3)
                p["major_diameter"] = round(float(th.nominal_diameter), 3)
                p["pitch"] = round(float(th.pitch), 3)
                p["z_end"] = th_z_end
                adapted_fields.update({"major_diameter", "pitch", "z_end"})
            else:
                p["major_diameter"] = round(min(float(p.get("major_diameter", max_od)), max_od), 3)
                if float(p.get("z_end", -16.0)) < z_min_limit_target:
                    p["z_end"] = round(z_min_limit_target + 1.0, 3)
                adapted_fields.add("major_diameter")

        elif kind == OperationKind.MILLTURN_HEX_C_AXIS:
            p["stock_diameter"] = round(cut_stock_r * 2.0, 3)
            adapted_fields.add("stock_diameter")
            if hex_features:
                hf = hex_features[0]
                ha = _to_setup_local_z(float(hf.z_start), origin_is_max_z, min_z, max_z)
                hb = _to_setup_local_z(float(hf.z_end), origin_is_max_z, min_z, max_z)
                h_hi = round(max(ha, hb), 3)
                h_lo = round(max(min(ha, hb), chuck_limit + 2.0), 3)
                p["across_flats"] = round(float(hf.across_flats), 3)
                p["z_top"] = h_hi
                p["z_bottom"] = h_lo
                if "z_start" in p:
                    p["z_start"] = h_hi
                if "z_end" in p:
                    p["z_end"] = h_lo
                p["phase_angle_deg"] = round(float(hf.phase_angle_deg) % 60.0, 3)
                adapted_fields.update({"across_flats", "z_bottom"})
            else:
                safe_af = round(min(float(p.get("across_flats", max_od * 0.8)), cut_stock_r * 2.0 * 0.85), 3)
                p["across_flats"] = max(6.0, safe_af)
                adapted_fields.add("across_flats")

        elif kind == OperationKind.LATHE_DRILL:
            axial_holes = [h for h in holes if h.is_axial]
            if axial_holes:
                h = max(axial_holes, key=lambda x: x.depth)
                if h.is_through:
                    p["z_bottom"] = round(-(length + 3.0), 3)
                else:
                    ha = _to_setup_local_z(float(h.z_start), origin_is_max_z, min_z, max_z)
                    hb = _to_setup_local_z(float(h.z_end), origin_is_max_z, min_z, max_z)
                    p["z_bottom"] = round(min(ha, hb), 3)
                adapted_fields.add("z_bottom")

        elif kind == OperationKind.MILLTURN_BAXIS_FEATURE:
            ftype = str(p.get("feature_type", "drill")).lower()
            if ftype == "drill" and tilted_holes:
                th = tilted_holes[0]
                loc_z = _to_setup_local_z(float(th.z), origin_is_max_z, min_z, max_z)
                ox = float(th.x) if origin_is_max_z else -float(th.x)
                nx = float(th.axis[0]) if origin_is_max_z else -float(th.axis[0])
                nz = float(th.axis[2]) if origin_is_max_z else -float(th.axis[2])
                p["plane_origin"] = [round(ox, 3), round(float(th.y), 3), loc_z]
                p["plane_normal"] = [round(nx, 6), round(float(th.axis[1]), 6), round(nz, 6)]
                p["hole_depth"] = round(max(2.0, float(th.depth)), 3)
                adapted_fields.update({"plane_origin", "plane_normal", "hole_depth"})
            elif ftype == "flat" and tilted_planes:
                tp = tilted_planes[0]
                loc_z = _to_setup_local_z(float(tp.origin[2]), origin_is_max_z, min_z, max_z)
                ox = float(tp.origin[0]) if origin_is_max_z else -float(tp.origin[0])
                nx = float(tp.normal[0]) if origin_is_max_z else -float(tp.normal[0])
                nz = float(tp.normal[2]) if origin_is_max_z else -float(tp.normal[2])
                p["plane_origin"] = [round(ox, 3), round(float(tp.origin[1]), 3), loc_z]
                p["plane_normal"] = [round(nx, 6), round(float(tp.normal[1]), 6), round(nz, 6)]
                p["width"] = round(max(4.0, float(tp.width)), 3)
                p["length"] = round(max(4.0, float(tp.length)), 3)
                adapted_fields.update({"plane_origin", "plane_normal"})
            elif isinstance(p.get("plane_origin"), list) and len(p["plane_origin"]) == 3:
                orig = list(p["plane_origin"])
                orig[0] = round(min(float(orig[0]), max_od * 0.5), 3)
                orig[2] = round(max(z_min_limit_target + 3.0, min(-4.0, float(orig[2]))), 3)
                p["plane_origin"] = orig
                adapted_fields.add("plane_origin")

        elif kind in mill_2d_kinds:
            is_outside_contour = (
                kind == OperationKind.MILL_2D_CONTOUR
                and str(p.get("side", "outside")).strip().lower() == "outside"
            )
            if is_outside_contour and has_outer_polys:
                for pkey in ("boundary", "contour"):
                    pts = p.get(pkey)
                    if isinstance(pts, list) and len(pts) >= 3:
                        p[pkey] = _scale_polygon_2d(
                            pts,
                            src_cx=tpl_out_cx,
                            src_cy=tpl_out_cy,
                            scale_x=mill_out_sx,
                            scale_y=mill_out_sy,
                            dst_cx=part_cx,
                            dst_cy=part_cy,
                        )
                        adapted_fields.add(pkey)
            elif (not is_outside_contour) and has_inner_polys:
                for pkey in ("boundary", "contour"):
                    pts = p.get(pkey)
                    if isinstance(pts, list) and len(pts) >= 3:
                        p[pkey] = _scale_polygon_2d(
                            pts,
                            src_cx=tpl_in_cx,
                            src_cy=tpl_in_cy,
                            scale_x=mill_in_sx,
                            scale_y=mill_in_sy,
                            dst_cx=part_cx,
                            dst_cy=part_cy,
                        )
                        adapted_fields.add(pkey)
            if has_mill_z:
                if isinstance(p.get("z_top"), (int, float)):
                    p["z_top"] = _map_mill_z(float(p["z_top"]))
                if isinstance(p.get("z_bottom"), (int, float)):
                    p["z_bottom"] = _map_mill_z(float(p["z_bottom"]))
                    adapted_fields.add("z_bottom")
                if isinstance(p.get("z_top"), (int, float)) and isinstance(p.get("z_bottom"), (int, float)):
                    if p["z_bottom"] >= p["z_top"] - 0.5:
                        p["z_bottom"] = round(max(mill_z_min + 0.5, float(p["z_top"]) - 2.0), 3)
                    depth_cut = float(p["z_top"]) - float(p["z_bottom"])
                    if isinstance(p.get("z_step"), (int, float)) and float(p["z_step"]) > depth_cut:
                        p["z_step"] = round(max(0.5, depth_cut), 3)
                p["z_safe"] = round(mill_z_top + 20.0, 3)
            elif has_mill_zbot_only and isinstance(p.get("z_bottom"), (int, float)):
                p["z_bottom"] = round(max(mill_z_min + 1.0, mill_z_top - target_depth), 3)
                if isinstance(p.get("z_step"), (int, float)):
                    depth_cut = max(0.5, mill_z_top - float(p["z_bottom"]))
                    if float(p["z_step"]) > depth_cut:
                        p["z_step"] = round(depth_cut, 3)
                p["z_safe"] = round(mill_z_top + 20.0, 3)
                adapted_fields.add("z_bottom")

        elif kind == OperationKind.MILL_3PLUS2_INDEXED:
            ftype = str(p.get("feature_type", "contour")).strip().lower()
            if ftype == "drill" and tilted_holes:
                th = tilted_holes[idx_3plus2_hole % len(tilted_holes)]
                idx_3plus2_hole += 1
                p["plane_origin"] = [round(float(th.x), 3), round(float(th.y), 3), round(float(th.z), 3)]
                p["plane_normal"] = [round(float(v), 6) for v in th.axis]
                p["hole_depth"] = round(max(2.0, float(th.depth)), 3)
                p["world_z_safe"] = round(mill_z_top + 32.0, 3)
                adapted_fields.update({"plane_origin", "plane_normal", "hole_depth"})
            elif ftype != "drill" and tilted_planes:
                tp = tilted_planes[idx_3plus2_plane % len(tilted_planes)]
                idx_3plus2_plane += 1
                p["plane_origin"] = [round(float(v), 3) for v in tp.origin]
                p["plane_normal"] = [round(float(v), 6) for v in tp.normal]
                if len(tp.contour_2d) >= 3:
                    pts_2d = [(float(u), float(v)) for u, v in tp.contour_2d]
                    if len(pts_2d) >= 4 and math.hypot(pts_2d[0][0] - pts_2d[-1][0], pts_2d[0][1] - pts_2d[-1][1]) < 1e-3:
                        pts_2d = pts_2d[:-1]
                    cu = sum(pt[0] for pt in pts_2d) / len(pts_2d)
                    cv = sum(pt[1] for pt in pts_2d) / len(pts_2d)
                    p["contour"] = [
                        [round(cu + (u - cu) * 0.72, 3), round(cv + (v - cv) * 0.72, 3)]
                        for u, v in pts_2d
                    ]
                    adapted_fields.add("contour")
                p["world_z_safe"] = round(mill_z_top + 32.0, 3)
                adapted_fields.update({"plane_origin", "plane_normal"})

    return adapted_list, sorted(adapted_fields)


def apply_template_to_setup(
    project: ProjectSpec,
    setup: SetupSpec,
    template: ProcessTemplateSpec,
    machine: MachineProfile,
    *,
    material_spec: Optional[MaterialSpec] = None,
    replace_operations: bool = True,
    analysis: Optional["PartAnalysis"] = None,
    part_bbox: Optional[tuple[tuple[float, float, float], tuple[float, float, float]]] = None,
    adapt_geometry: bool = True,
    adapted_fields_out: Optional[list[str]] = None,
) -> tuple[list[OperationSpec], list[str], list[TemplateRegimeSummary], list[str]]:
    """Apply a ProcessTemplateSpec to a project setup with automatic Kienzle cutting & AFR geometry recalculation.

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

    adapted_params_list: Optional[list[dict[str, Any]]] = None
    if adapt_geometry and analysis is not None:
        adapted_params_list, adapted_names = _adapt_template_operations_to_afr(
            template, setup, analysis, part_bbox=part_bbox
        )
        if adapted_fields_out is not None:
            adapted_fields_out.extend(adapted_names)

    existing_ids = set() if replace_operations else {o.id for o in setup.operations}
    seq_start = 1 if replace_operations else (len(setup.operations) + 1)

    for op_i, t_op in enumerate(template.operations):
        idx = seq_start + op_i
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

        params_copy = (
            dict(adapted_params_list[op_i])
            if adapted_params_list is not None
            else dict(t_op.params or {})
        )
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
