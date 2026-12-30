"""Parametric ISO-1832 Indexable Insert & 3D Holder Catalog, GOST Auto-Selection, Rust Collision Tree & .tools.json/.csv I/O."""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

from opencam.models.materials import get_material
from opencam.models.tools import ToolCategory, ToolSpec

try:
    import opencam_sim as _rust_sim

    HAS_RUST_MACHINE_TREE = hasattr(_rust_sim, "MachineCollisionTree")
except Exception:  # pragma: no cover
    _rust_sim = None
    HAS_RUST_MACHINE_TREE = False

HolderInterfaceKind = Literal["BT40", "HSK-A63", "VDI40", "CAPTO C6"]
ToolingOperationKind = Literal[
    "turning_rough",
    "turning_semi",
    "turning_finish",
    "facing",
    "boring",
    "profiling",
    "grooving",
    "parting",
    "threading",
    "milling_rough",
    "milling_finish",
    "pocket",
    "contour",
    "drilling",
]

_ISO_SHAPE_MAP: dict[str, tuple[str, float]] = {
    "C": ("Ромб 80°", 80.0),
    "D": ("Ромб 55°", 55.0),
    "V": ("Ромб 35°", 35.0),
    "W": ("Тригон 80°", 80.0),
    "S": ("Квадрат 90°", 90.0),
    "T": ("Треугольник 60°", 60.0),
    "R": ("Круглая", 360.0),
    "A": ("Параллелограмм 85°", 85.0),
    "M": ("Канавочно-отрезная", 90.0),
}

_ISO_CLEARANCE_MAP: dict[str, float] = {
    "N": 0.0,
    "B": 5.0,
    "C": 7.0,
    "P": 11.0,
    "D": 15.0,
    "E": 20.0,
    "F": 25.0,
    "G": 30.0,
}

_ISO_NOSE_RADIUS_MAP: dict[str, float] = {
    "02": 0.2,
    "04": 0.4,
    "08": 0.8,
    "12": 1.2,
    "16": 1.6,
    "20": 2.0,
    "24": 2.4,
}


class Iso1832InsertSpec(BaseModel):
    """Parametric ISO-1832 indexable carbide insert specification."""

    key: str
    code: str
    family: str
    shape_name: str
    process: Literal["turning", "milling"]
    operations: list[str] = Field(default_factory=list)
    nose_angle_deg: float = Field(gt=0.0, le=360.0)
    clearance_angle_deg: float = Field(ge=0.0, le=45.0)
    ic_mm: float = Field(gt=0.5)
    thickness_mm: float = Field(gt=0.5)
    nose_radius_mm: float = Field(ge=0.05)
    edge_length_mm: float = Field(gt=1.0)
    chipbreaker: str = ""
    grade: str = ""
    coating: str = ""
    iso_groups: list[str] = Field(default_factory=list)
    vc_range_m_min: tuple[float, float] = (120.0, 260.0)
    feed_range_mm: tuple[float, float] = (0.08, 0.25)
    ap_range_mm: tuple[float, float] = (0.4, 3.0)
    lead_angle_deg: float = 90.0
    rake_angle_deg: float = 6.0
    notes: str = ""


class HolderStepGeometry(BaseModel):
    """Single 3D step segment of a tool holder body along the spindle/tool axis."""

    name: str
    z_start_mm: float
    z_end_mm: float
    diameter_mm: float = Field(gt=2.0)
    shape: Literal["cylinder", "box"] = "cylinder"


class Holder3DSpec(BaseModel):
    """Parametric 3D tool holder definition (BT40 / HSK-A63 / VDI40 / CAPTO C6)."""

    key: str
    name: str
    interface_type: HolderInterfaceKind
    clamping: str
    process: Literal["turning", "milling"]
    operations: list[str] = Field(default_factory=list)
    gauge_length_mm: float = Field(gt=10.0)
    max_rpm: int = Field(gt=500)
    balanced_grade: str = ""
    coolant_through: bool = True
    color_hex: str = "#334155"
    steps: list[HolderStepGeometry] = Field(default_factory=list)


class Iso1832RecommendSpec(BaseModel):
    """Request for automatic ISO-1832 insert + 3D holder + GOST cutting regime selection."""

    material_key: str = Field(default="steel_45", description="GOST/ISO material key")
    operation_kind: ToolingOperationKind = "turning_rough"
    interface_type: Optional[HolderInterfaceKind] = None
    tool_diameter_mm: float = Field(default=32.0, gt=2.0, le=300.0)
    flutes: int = Field(default=4, ge=1, le=20)
    overhang_mm: float = Field(default=45.0, gt=8.0, le=300.0)
    ap_mm: Optional[float] = Field(default=None, gt=0.05, le=50.0)
    ae_mm: Optional[float] = Field(default=None, gt=0.05, le=250.0)
    spindle_max_power_kw: float = Field(default=15.0, gt=0.5, le=250.0)
    spindle_max_rpm: float = Field(default=12000.0, gt=500.0, le=60000.0)


class Iso1832RecommendationResult(BaseModel):
    """Auto-selected ISO-1832 insert, 3D holder, Kienzle cutting parameters, and ready ToolSpec."""

    material_key: str
    gost_grade: str
    iso_group: str
    operation_kind: str
    insert: Iso1832InsertSpec
    holder: Holder3DSpec
    iso1832_decoded: dict[str, Any]
    vc_m_min: float
    rpm: int
    feed_per_unit_mm: float
    feed_unit: str
    feed_mm_min: float
    ap_mm: float
    ae_mm: float
    fc_peak_n: float
    spindle_power_kw: float
    torque_nm: float
    deflection_mm: float
    safety_factor: float
    overall_safe: bool
    warnings: list[str] = Field(default_factory=list)
    tool_spec: ToolSpec
    assembly_length_mm: float


class HolderObstacleBox(BaseModel):
    """Axis-aligned fixture or stock box for 3D holder collision evaluation."""

    name: str = "fixture_clamp"
    bmin: tuple[float, float, float]
    bmax: tuple[float, float, float]


class HolderPosePoint(BaseModel):
    """Single 3+2/5X tool-tip pose for Rust MachineCollisionTree verification."""

    x: float = 0.0
    y: float = 0.0
    z: float = 20.0
    a_deg: float = 0.0
    b_deg: float = 0.0
    c_deg: float = 0.0
    op_id: str = "holder_check"


class HolderCollisionCheckSpec(BaseModel):
    """Request to verify 3D holder geometry inside Rust MachineCollisionTree."""

    holder_key: str = "bt40_er32_70"
    tool_diameter_mm: float = Field(default=16.0, gt=1.0, le=200.0)
    tool_overhang_mm: float = Field(default=40.0, gt=5.0, le=300.0)
    safety_margin_mm: float = Field(default=0.5, ge=0.0, le=25.0)
    stock_bmin: tuple[float, float, float] = (-50.0, -50.0, -30.0)
    stock_bmax: tuple[float, float, float] = (50.0, 50.0, 0.0)
    obstacles: list[HolderObstacleBox] = Field(default_factory=list)
    poses: list[HolderPosePoint] = Field(
        default_factory=lambda: [
            HolderPosePoint(x=0.0, y=0.0, z=15.0),
            HolderPosePoint(x=25.0, y=0.0, z=5.0),
        ]
    )


class HolderCollisionCheckResult(BaseModel):
    """Result of Rust MachineCollisionTree verification for a 3D holder + tool assembly."""

    holder_key: str
    holder_name: str
    interface_type: str
    engine: str
    checked_poses: int
    collision_free: bool
    collision_count: int
    collisions: list[dict[str, Any]] = Field(default_factory=list)
    kinematic_tree: dict[str, Any] = Field(default_factory=dict)


class Iso1832ToolsetItem(BaseModel):
    """Portable tool assembly entry for .tools.json and .csv export/import."""

    tool_number: int = Field(default=1, ge=1, le=99)
    name: str
    insert_code: str
    holder_key: str
    interface_type: str = "BT40"
    material_key: str = "steel_45"
    operation_kind: str = "milling_rough"
    diameter_mm: float = Field(default=16.0, gt=0.5)
    nose_radius_mm: float = Field(default=0.8, ge=0.0)
    overhang_mm: float = Field(default=45.0, gt=2.0)
    gauge_length_mm: float = Field(default=70.0, gt=10.0)
    vc_m_min: float = Field(default=180.0, gt=1.0)
    rpm: int = Field(default=3500, gt=10)
    feed_mm: float = Field(default=0.12, gt=0.001)
    ap_mm: float = Field(default=2.0, gt=0.05)


def _resolve_iso1832_catalog_path() -> Path:
    """Resolve YAML catalog path both in source tree and frozen PyInstaller sidecar (sys._MEIPASS)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "opencam" / "data" / "tooling" / "iso1832_catalog.yaml"
        if bundled.is_file():
            return bundled
    return Path(__file__).resolve().parent.parent / "data" / "tooling" / "iso1832_catalog.yaml"


@lru_cache(maxsize=1)
def _load_iso1832_catalog() -> tuple[dict[str, Iso1832InsertSpec], dict[str, Holder3DSpec]]:
    path = _resolve_iso1832_catalog_path()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    inserts = {
        str(item["key"]): Iso1832InsertSpec.model_validate(item)
        for item in raw.get("inserts", [])
    }
    holders = {
        str(item["key"]): Holder3DSpec.model_validate(item)
        for item in raw.get("holders", [])
    }
    return inserts, holders


def parse_iso1832_code(code: str) -> dict[str, Any]:
    """Decode standard ISO-1832 insert designation (e.g. CNMG 120408-PM, APMT 1604PDER)."""
    clean = code.strip().upper()
    parts = clean.replace("-", " ").split()
    letters = parts[0] if parts else ""
    digits = parts[1] if len(parts) > 1 else ""
    chipbreaker = parts[2] if len(parts) > 2 else ""

    shape_code = letters[0] if len(letters) >= 1 else ""
    clear_code = letters[1] if len(letters) >= 2 else ""
    tol_code = letters[2] if len(letters) >= 3 else ""
    clamp_code = letters[3] if len(letters) >= 4 else ""

    shape_name, nose_angle = _ISO_SHAPE_MAP.get(shape_code, ("Специальная", 90.0))
    clearance_deg = _ISO_CLEARANCE_MAP.get(clear_code, 0.0)

    nose_radius_mm: Optional[float] = None
    if len(digits) >= 6 and digits[4:6] in _ISO_NOSE_RADIUS_MAP:
        nose_radius_mm = _ISO_NOSE_RADIUS_MAP[digits[4:6]]

    return {
        "code": clean,
        "shape_code": shape_code,
        "shape_name": shape_name,
        "nose_angle_deg": nose_angle,
        "clearance_code": clear_code,
        "clearance_angle_deg": clearance_deg,
        "tolerance_class": tol_code,
        "clamping_type": clamp_code,
        "size_code": digits,
        "nose_radius_mm": nose_radius_mm,
        "chipbreaker": chipbreaker,
    }


def list_iso1832_inserts(
    *,
    iso_group: Optional[str] = None,
    process: Optional[str] = None,
    operation_kind: Optional[str] = None,
    family: Optional[str] = None,
    query: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Filter and return ISO-1832 indexable inserts from YAML catalog."""
    inserts, _ = _load_iso1832_catalog()
    g_f = iso_group.strip().upper() if iso_group else None
    p_f = process.strip().lower() if process else None
    op_f = operation_kind.strip().lower() if operation_kind else None
    fam_f = family.strip().upper() if family else None
    q_f = query.strip().lower() if query else None

    out: list[dict[str, Any]] = []
    for ins in inserts.values():
        if g_f and g_f not in ins.iso_groups:
            continue
        if p_f and ins.process != p_f:
            continue
        if op_f and op_f not in ins.operations:
            continue
        if fam_f and ins.family.upper() != fam_f:
            continue
        if q_f and q_f not in f"{ins.code} {ins.shape_name} {ins.grade} {ins.notes}".lower():
            continue
        out.append(ins.model_dump())
    return out


def list_3d_holders(
    *,
    interface_type: Optional[str] = None,
    process: Optional[str] = None,
    operation_kind: Optional[str] = None,
    query: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Filter and return parametric 3D tool holders (BT40/HSK-A63/VDI40/CAPTO C6)."""
    _, holders = _load_iso1832_catalog()
    i_f = interface_type.strip().upper() if interface_type else None
    p_f = process.strip().lower() if process else None
    op_f = operation_kind.strip().lower() if operation_kind else None
    q_f = query.strip().lower() if query else None

    out: list[dict[str, Any]] = []
    for h in holders.values():
        if i_f and h.interface_type.upper() != i_f:
            continue
        if p_f and h.process != p_f:
            continue
        if op_f and op_f not in h.operations:
            continue
        if q_f and q_f not in f"{h.key} {h.name} {h.interface_type} {h.clamping}".lower():
            continue
        out.append(h.model_dump())
    return out


def get_iso1832_catalog_summary() -> dict[str, Any]:
    """Return full ISO-1832 inserts + 3D holders catalog metadata and entries."""
    inserts, holders = _load_iso1832_catalog()
    return {
        "standard": "ISO-1832 / BT40 / HSK-A63 / VDI40 / CAPTO C6",
        "catalog_path_resolved": _resolve_iso1832_catalog_path().name,
        "insert_count": len(inserts),
        "holder_count": len(holders),
        "insert_families": sorted({i.family for i in inserts.values()}),
        "holder_interfaces": sorted({h.interface_type for h in holders.values()}),
        "inserts": [i.model_dump() for i in inserts.values()],
        "holders": [h.model_dump() for h in holders.values()],
    }


def _select_best_insert(
    inserts: dict[str, Iso1832InsertSpec],
    iso_group: str,
    operation_kind: str,
) -> Iso1832InsertSpec:
    process = "milling" if operation_kind in {"milling_rough", "milling_finish", "pocket", "contour", "drilling"} else "turning"
    scored: list[tuple[int, Iso1832InsertSpec]] = []
    for ins in inserts.values():
        score = 0
        if operation_kind in ins.operations:
            score += 50
        if ins.process == process:
            score += 20
        if iso_group in ins.iso_groups:
            score += 35
            if ins.iso_groups and ins.iso_groups[0] == iso_group:
                score += 10
        if "finish" in operation_kind and ins.nose_radius_mm <= 0.45:
            score += 8
        elif "rough" in operation_kind and ins.nose_radius_mm >= 0.75:
            score += 8
        scored.append((score, ins))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def _select_best_holder(
    holders: dict[str, Holder3DSpec],
    process: str,
    operation_kind: str,
    interface_type: Optional[str],
) -> Holder3DSpec:
    i_req = interface_type.strip().upper() if interface_type else None
    scored: list[tuple[int, Holder3DSpec]] = []
    for h in holders.values():
        score = 0
        if i_req and h.interface_type.upper() == i_req:
            score += 60
        if operation_kind in h.operations:
            score += 35
        if h.process == process:
            score += 20
        scored.append((score, h))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def recommend_iso1832_tooling(spec: Iso1832RecommendSpec) -> Iso1832RecommendationResult:
    """Auto-select ISO-1832 insert, 3D holder, and GOST-calibrated Kienzle cutting regimes."""
    from opencam.cam.cutting_physics import (
        CuttingPhysicsSpec,
        compute_kienzle_forces,
        compute_tool_deflection,
    )

    inserts, holders = _load_iso1832_catalog()
    mat = get_material(spec.material_key)
    ins = _select_best_insert(inserts, mat.iso_group, spec.operation_kind)
    holder = _select_best_holder(holders, ins.process, spec.operation_kind, spec.interface_type)

    vc_mid = 0.5 * (ins.vc_range_m_min[0] + ins.vc_range_m_min[1])
    vc_scaled = max(
        ins.vc_range_m_min[0] * 0.65,
        min(ins.vc_range_m_min[1] * 1.15, vc_mid * mat.vc_factor),
    )
    if mat.iso_group == "S":
        vc_scaled = min(vc_scaled, 75.0)
    elif mat.iso_group == "N":
        vc_scaled = max(vc_scaled, 320.0)

    is_finish = "finish" in spec.operation_kind or spec.operation_kind == "profiling"
    f_lo, f_hi = ins.feed_range_mm
    feed_unit_val = (f_lo + (f_hi - f_lo) * (0.28 if is_finish else 0.62)) * mat.feed_factor
    feed_unit_val = max(f_lo * 0.7, min(f_hi * 1.1, feed_unit_val))

    ap_lo, ap_hi = ins.ap_range_mm
    ap_val = spec.ap_mm if spec.ap_mm is not None else (
        ap_lo + (ap_hi - ap_lo) * (0.22 if is_finish else 0.55)
    )
    ae_val = spec.ae_mm if spec.ae_mm is not None else (
        round(spec.tool_diameter_mm * (0.25 if is_finish else 0.45), 3)
        if ins.process == "milling"
        else round(ap_val, 3)
    )

    max_rpm_allowed = min(float(spec.spindle_max_rpm), float(holder.max_rpm))
    raw_rpm = (1000.0 * vc_scaled) / max(math.pi * spec.tool_diameter_mm, 1e-3)
    rpm = max(120, int(round(min(raw_rpm, max_rpm_allowed))))
    actual_vc = (math.pi * spec.tool_diameter_mm * rpm) / 1000.0

    phys_spec = CuttingPhysicsSpec(
        material_key=mat.key,
        process_kind=ins.process,
        tool_diameter_mm=spec.tool_diameter_mm,
        flutes=spec.flutes if ins.process == "milling" else 1,
        overhang_mm=spec.overhang_mm,
        lead_angle_deg=max(15.0, min(95.0, ins.lead_angle_deg)),
        rake_angle_deg=max(-15.0, min(28.0, ins.rake_angle_deg)),
        ap_mm=ap_val,
        ae_mm=max(0.1, min(spec.tool_diameter_mm, ae_val)),
        vc_m_min=actual_vc,
        rpm=float(rpm),
        fz_mm=feed_unit_val,
        spindle_max_power_kw=spec.spindle_max_power_kw,
        spindle_max_rpm=max_rpm_allowed,
    )
    kienzle = compute_kienzle_forces(phys_spec, material=mat)
    deflection = compute_tool_deflection(phys_spec, lateral_force_n=kienzle.f_xy_peak_n)

    warnings: list[str] = []
    if not kienzle.power_ok:
        warnings.append(
            f"Превышена мощность шпинделя ({kienzle.spindle_power_kw:.2f} кВт > {spec.spindle_max_power_kw:.1f} кВт): снизьте ap или Vc."
        )
    if not deflection.within_tolerance:
        warnings.append(
            f"Отжим инструмента {deflection.deflection_mm:.4f} мм превышает допуск {deflection.max_deflection_mm:.3f} мм: уменьшите вылет {spec.overhang_mm:.0f} мм."
        )
    if raw_rpm > max_rpm_allowed:
        warnings.append(
            f"Обороты ограничены до {rpm} об/мин (лимит державки {holder.interface_type} / шпинделя)."
        )

    cat_map: dict[str, ToolCategory] = {
        "turning_rough": ToolCategory.TURNING_ROUGH,
        "turning_semi": ToolCategory.TURNING_ROUGH,
        "turning_finish": ToolCategory.TURNING_FINISH,
        "facing": ToolCategory.TURNING_ROUGH if ins.process == "turning" else ToolCategory.ENDMILL,
        "boring": ToolCategory.BORING,
        "profiling": ToolCategory.TURNING_FINISH,
        "grooving": ToolCategory.GROOVING,
        "parting": ToolCategory.PARTING,
        "threading": ToolCategory.THREADING,
        "milling_rough": ToolCategory.ENDMILL,
        "milling_finish": ToolCategory.ENDMILL,
        "pocket": ToolCategory.ENDMILL,
        "contour": ToolCategory.ENDMILL,
        "drilling": ToolCategory.DRILL,
    }
    tool_spec = ToolSpec(
        id=f"ISO_{ins.key.upper()}_{holder.key.upper()}",
        number=1,
        offset=1,
        turret_station=1,
        name=f"{ins.code} + {holder.interface_type}",
        category=cat_map.get(spec.operation_kind, ToolCategory.ENDMILL),
        live_tool=(ins.process == "milling" and holder.interface_type == "VDI40"),
        diameter=round(spec.tool_diameter_mm, 3),
        nose_radius=round(ins.nose_radius_mm, 3),
        flutes=spec.flutes if ins.process == "milling" else 1,
        lead_angle_deg=ins.lead_angle_deg,
        clearance_angle_deg=ins.clearance_angle_deg,
        flute_length=round(min(spec.overhang_mm * 0.7, max(12.0, ins.edge_length_mm * 1.6)), 2),
        overall_length=round(spec.overhang_mm + holder.gauge_length_mm, 2),
        holder_id=holder.key,
        default_vc=round(actual_vc, 1),
        default_feed=round(feed_unit_val, 4),
        comment=f"{ins.code} ({ins.grade}, {ins.coating}) | {holder.name} | {mat.gost_grade}",
    )

    return Iso1832RecommendationResult(
        material_key=mat.key,
        gost_grade=mat.gost_grade,
        iso_group=mat.iso_group,
        operation_kind=spec.operation_kind,
        insert=ins,
        holder=holder,
        iso1832_decoded=parse_iso1832_code(ins.code),
        vc_m_min=round(actual_vc, 1),
        rpm=rpm,
        feed_per_unit_mm=round(feed_unit_val, 4),
        feed_unit="мм/зуб" if ins.process == "milling" else "мм/об",
        feed_mm_min=round(kienzle.feed_mm_min, 1),
        ap_mm=round(ap_val, 3),
        ae_mm=round(ae_val, 3),
        fc_peak_n=round(kienzle.fc_peak_n, 1),
        spindle_power_kw=round(kienzle.spindle_power_kw, 3),
        torque_nm=round(kienzle.torque_nm, 2),
        deflection_mm=round(deflection.deflection_mm, 5),
        safety_factor=round(deflection.safety_factor, 2),
        overall_safe=(kienzle.power_ok and kienzle.torque_ok and deflection.within_tolerance),
        warnings=warnings,
        tool_spec=tool_spec,
        assembly_length_mm=round(holder.gauge_length_mm + spec.overhang_mm, 2),
    )


def _mk_tree_box(bmin: tuple[float, float, float], bmax: tuple[float, float, float]) -> dict[str, list[float]]:
    return {
        "min": [round(min(bmin[0], bmax[0]), 3), round(min(bmin[1], bmax[1]), 3), round(min(bmin[2], bmax[2]), 3)],
        "max": [round(max(bmin[0], bmax[0]), 3), round(max(bmin[1], bmax[1]), 3), round(max(bmin[2], bmax[2]), 3)],
    }


def build_holder_collision_tree_spec(
    holder_key: str,
    *,
    tool_diameter_mm: float = 16.0,
    tool_overhang_mm: float = 40.0,
    stock_bmin: tuple[float, float, float] = (-50.0, -50.0, -30.0),
    stock_bmax: tuple[float, float, float] = (50.0, 50.0, 0.0),
    obstacles: Optional[list[HolderObstacleBox]] = None,
) -> tuple[Holder3DSpec, dict[str, Any]]:
    """Build a Rust MachineCollisionTree JSON specification binding exact 3D holder steps (BT40/HSK-A63/VDI40/CAPTO C6)."""
    _, holders = _load_iso1832_catalog()
    key_norm = holder_key.strip().lower()
    if key_norm not in holders:
        raise KeyError(f"Unknown holder_key '{holder_key}'. Available: {', '.join(sorted(holders))}")
    holder = holders[key_norm]

    nodes: list[dict[str, Any]] = [
        {
            "id": "bed",
            "parent_id": None,
            "role": "bed",
            "joint": "fixed",
            "origin_mm": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "boxes": [],
            "collidable": False,
            "color_hex": "#334155",
        },
        {
            "id": "workpiece",
            "parent_id": "bed",
            "role": "workpiece",
            "joint": "fixed",
            "origin_mm": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "boxes": [_mk_tree_box(stock_bmin, stock_bmax)],
            "collidable": True,
            "color_hex": "#9aa8b8",
        },
        {
            "id": "spindle_x",
            "parent_id": "bed",
            "role": "custom",
            "joint": "linear_x",
            "origin_mm": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "boxes": [],
            "collidable": False,
            "color_hex": "#334155",
        },
        {
            "id": "spindle_y",
            "parent_id": "spindle_x",
            "role": "custom",
            "joint": "linear_y",
            "origin_mm": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "boxes": [],
            "collidable": False,
            "color_hex": "#334155",
        },
        {
            "id": "spindle_z",
            "parent_id": "spindle_y",
            "role": "spindle_head",
            "joint": "linear_z",
            "origin_mm": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "boxes": [],
            "collidable": False,
            "color_hex": "#1e293b",
        },
    ]

    # Bind multi-step 3D holder body above tool overhang (tool tip is at local Z = 0)
    holder_node_ids: list[str] = []
    for idx, st in enumerate(holder.steps):
        r = st.diameter_mm / 2.0
        z0 = tool_overhang_mm + st.z_start_mm
        z1 = tool_overhang_mm + st.z_end_mm
        nid = f"holder_{st.name}_{idx}"
        holder_node_ids.append(nid)
        nodes.append(
            {
                "id": nid,
                "parent_id": "spindle_z",
                "role": "spindle_head",
                "joint": "fixed",
                "origin_mm": [0.0, 0.0, 0.0],
                "rotation_deg": [0.0, 0.0, 0.0],
                "boxes": [_mk_tree_box((-r, -r, z0), (r, r, z1))],
                "collidable": True,
                "color_hex": holder.color_hex,
            }
        )

    # Cutting tool shank/flute node (from z=0.5mm to z=tool_overhang_mm)
    tr = max(0.5, tool_diameter_mm / 2.0)
    nodes.append(
        {
            "id": "cutting_tool",
            "parent_id": "spindle_z",
            "role": "active_tool",
            "joint": "fixed",
            "origin_mm": [0.0, 0.0, 0.0],
            "rotation_deg": [0.0, 0.0, 0.0],
            "boxes": [_mk_tree_box((-tr, -tr, 0.5), (tr, tr, tool_overhang_mm))],
            "collidable": True,
            "color_hex": "#f59e0b",
        }
    )

    fixture_ids: list[str] = []
    for idx, obs in enumerate(obstacles or []):
        fid = f"fixture_{idx}_{obs.name}"
        fixture_ids.append(fid)
        nodes.append(
            {
                "id": fid,
                "parent_id": "bed",
                "role": "fixture",
                "joint": "fixed",
                "origin_mm": [0.0, 0.0, 0.0],
                "rotation_deg": [0.0, 0.0, 0.0],
                "boxes": [_mk_tree_box(obs.bmin, obs.bmax)],
                "collidable": True,
                "color_hex": "#64748b",
            }
        )

    pairs: list[dict[str, Any]] = []
    for nid in holder_node_ids:
        pairs.append(
            {
                "node_a": nid,
                "node_b": "workpiece",
                "code": "HOLDER_WORKPIECE_COLLISION",
                "min_clearance_mm": 0.0,
            }
        )
        for fid in fixture_ids:
            pairs.append(
                {
                    "node_a": nid,
                    "node_b": fid,
                    "code": "HOLDER_FIXTURE_COLLISION",
                    "min_clearance_mm": 0.0,
                }
            )
    for fid in fixture_ids:
        pairs.append(
            {
                "node_a": "cutting_tool",
                "node_b": fid,
                "code": "TOOL_FIXTURE_COLLISION",
                "min_clearance_mm": 0.0,
            }
        )

    return holder, {
        "machine_key": f"holder_3d_{holder.key}",
        "nodes": nodes,
        "collision_pairs": pairs,
    }


def check_holder_assembly_collision(spec: HolderCollisionCheckSpec) -> HolderCollisionCheckResult:
    """Verify 3D holder + cutting tool poses against stock & fixtures via Rust MachineCollisionTree."""
    holder, tree_spec = build_holder_collision_tree_spec(
        spec.holder_key,
        tool_diameter_mm=spec.tool_diameter_mm,
        tool_overhang_mm=spec.tool_overhang_mm,
        stock_bmin=spec.stock_bmin,
        stock_bmax=spec.stock_bmax,
        obstacles=spec.obstacles,
    )
    poses_payload = [
        {
            "x": float(p.x),
            "y": float(p.y),
            "z": float(p.z),
            "w": 0.0,
            "a_deg": float(p.a_deg),
            "b_deg": float(p.b_deg),
            "c_deg": float(p.c_deg),
            "active_station": 1,
            "op_id": p.op_id,
            "frame_index": idx,
        }
        for idx, p in enumerate(spec.poses)
    ]

    collisions: list[dict[str, Any]] = []
    engine = "python_aabb_fallback"
    if HAS_RUST_MACHINE_TREE and _rust_sim is not None:
        engine = "rust_machine_collision_tree"
        tree = _rust_sim.MachineCollisionTree.from_json(json.dumps(tree_spec))
        rep = json.loads(tree.check_trajectory_json(json.dumps(poses_payload), float(spec.safety_margin_mm)))
        for ev in rep.get("collisions", []):
            cp = ev.get("contact_point", [0.0, 0.0, 0.0])
            collisions.append(
                {
                    "code": str(ev.get("code", "HOLDER_COLLISION")),
                    "severity": str(ev.get("severity", "error")),
                    "frame_index": int(ev.get("frame_index", 0)),
                    "node_a": str(ev.get("node_a", "")),
                    "node_b": str(ev.get("node_b", "")),
                    "x": round(float(cp[0]), 3),
                    "y": round(float(cp[1]), 3),
                    "z": round(float(cp[2]), 3),
                    "message": str(ev.get("message", "3D holder collision detected")),
                }
            )
    else:  # pragma: no cover
        margin = float(spec.safety_margin_mm)
        node_map = {n["id"]: n for n in tree_spec["nodes"]}
        for idx, p in enumerate(spec.poses):
            for pair in tree_spec["collision_pairs"]:
                na = node_map[pair["node_a"]]
                nb = node_map[pair["node_b"]]
                for ba in na["boxes"]:
                    a0 = (ba["min"][0] + p.x - margin, ba["min"][1] + p.y - margin, ba["min"][2] + p.z - margin)
                    a1 = (ba["max"][0] + p.x + margin, ba["max"][1] + p.y + margin, ba["max"][2] + p.z + margin)
                    for bb in nb["boxes"]:
                        b0, b1 = bb["min"], bb["max"]
                        if a0[0] <= b1[0] and a1[0] >= b0[0] and a0[1] <= b1[1] and a1[1] >= b0[1] and a0[2] <= b1[2] and a1[2] >= b0[2]:
                            collisions.append(
                                {
                                    "code": pair["code"],
                                    "severity": "error",
                                    "frame_index": idx,
                                    "node_a": pair["node_a"],
                                    "node_b": pair["node_b"],
                                    "x": round(p.x, 3),
                                    "y": round(p.y, 3),
                                    "z": round(p.z, 3),
                                    "message": f"{pair['node_a']} collided with {pair['node_b']}",
                                }
                            )

    return HolderCollisionCheckResult(
        holder_key=holder.key,
        holder_name=holder.name,
        interface_type=holder.interface_type,
        engine=engine,
        checked_poses=len(spec.poses),
        collision_free=(len(collisions) == 0),
        collision_count=len(collisions),
        collisions=collisions,
        kinematic_tree=tree_spec,
    )


_CSV_FIELDS = [
    "tool_number",
    "name",
    "insert_code",
    "holder_key",
    "interface_type",
    "material_key",
    "operation_kind",
    "diameter_mm",
    "nose_radius_mm",
    "overhang_mm",
    "gauge_length_mm",
    "vc_m_min",
    "rpm",
    "feed_mm",
    "ap_mm",
]


def export_iso1832_toolset(
    items: list[Iso1832ToolsetItem],
    *,
    fmt: Literal["tools_json", "csv"] = "tools_json",
) -> dict[str, Any]:
    """Export ISO-1832 insert + 3D holder toolset to portable .tools.json or .csv."""
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for it in items:
            writer.writerow(it.model_dump())
        return {
            "format": "csv",
            "filename": "opencam_iso1832.csv",
            "count": len(items),
            "content": buf.getvalue(),
        }

    payload = {
        "format": "opencam.tools.v1",
        "standard": "ISO-1832",
        "count": len(items),
        "tools": [it.model_dump() for it in items],
    }
    return {
        "format": "tools_json",
        "filename": "opencam_iso1832.tools.json",
        "count": len(items),
        "content": json.dumps(payload, ensure_ascii=False, indent=2),
    }


def import_iso1832_toolset(
    content: str,
    *,
    fmt: Literal["auto", "tools_json", "csv"] = "auto",
) -> dict[str, Any]:
    """Import and validate portable .tools.json or .csv ISO-1832 toolset."""
    text = content.strip()
    if not text:
        raise ValueError("Empty toolset payload")

    detected = fmt
    if detected == "auto":
        detected = "tools_json" if text.startswith("{") or text.startswith("[") else "csv"

    items: list[Iso1832ToolsetItem] = []
    errors: list[str] = []

    if detected == "tools_json":
        raw = json.loads(text)
        rows = raw.get("tools", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        for idx, row in enumerate(rows, start=1):
            try:
                items.append(Iso1832ToolsetItem.model_validate(row))
            except Exception as exc:
                errors.append(f"Row {idx}: {exc}")
    else:
        reader = csv.DictReader(io.StringIO(text))
        for idx, row in enumerate(reader, start=1):
            try:
                items.append(Iso1832ToolsetItem.model_validate(row))
            except Exception as exc:
                errors.append(f"Row {idx}: {exc}")

    return {
        "format": detected,
        "imported_count": len(items),
        "error_count": len(errors),
        "errors": errors,
        "items": [it.model_dump() for it in items],
    }


__all__ = [
    "HAS_RUST_MACHINE_TREE",
    "Holder3DSpec",
    "HolderCollisionCheckResult",
    "HolderCollisionCheckSpec",
    "HolderInterfaceKind",
    "HolderObstacleBox",
    "HolderPosePoint",
    "HolderStepGeometry",
    "Iso1832InsertSpec",
    "Iso1832RecommendSpec",
    "Iso1832RecommendationResult",
    "Iso1832ToolsetItem",
    "ToolingOperationKind",
    "build_holder_collision_tree_spec",
    "check_holder_assembly_collision",
    "export_iso1832_toolset",
    "get_iso1832_catalog_summary",
    "import_iso1832_toolset",
    "list_3d_holders",
    "list_iso1832_inserts",
    "parse_iso1832_code",
    "recommend_iso1832_tooling",
]
