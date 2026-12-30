"""Modular Parametric Digital Twin Catalog (500+ Industrial CNC Machines).

Loads compact manufacturer YAML matrices from `opencam/data/machines/*.yaml`, builds
runtime `MachineProfile` objects lazily on demand, and generates full hierarchical 3D
`MachineBuilderDefinition` kinematic trees (bed, enclosure, table/chuck, A/B/C cradles,
spindle head or turret, sub-spindle/tailstock) parametrically in <1 ms without bloating
the repository with hundreds of megabytes of static CAD files.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel

from opencam.models.machine_builder import MachineBuilderDefinition, MachineNodeSpec
from opencam.models.machines import AxisLimits, ChuckSpec, MachineKind, MachineProfile


def _resolve_catalog_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "opencam" / "data" / "machines"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent.parent / "data" / "machines"


_CATALOG_DIR = _resolve_catalog_dir()


class CatalogMachineEntry(BaseModel):
    """Compact parametric specification of one CNC machine digital twin."""

    key: str
    name: str
    brand: str
    series: str = ""
    kind: MachineKind = MachineKind.MILL_3AXIS
    default_postprocessor: str = "fanuc"
    x_travel_mm: float = 600.0
    y_travel_mm: float = 400.0
    z_travel_mm: float = 500.0
    spindle_max_rpm: int = 10000
    spindle_power_kw: float = 18.5
    live_tool_max_rpm: int = 4500
    rapid_rate_mm_min: float = 30000.0
    turret_positions: int = 24
    chuck_od_mm: Optional[float] = None
    five_axis_kinematics: str = "AC_TABLE"
    has_sub_spindle: bool = False
    channels: int = 1
    supports_y_axis: bool = True

    def to_machine_profile(self) -> MachineProfile:
        """Instantiate a full runtime `MachineProfile` from this compact catalog entry."""
        is_mill = self.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}
        is_5ax = self.kind == MachineKind.MILL_5AXIS
        is_lathe_only = self.kind == MachineKind.LATHE
        is_turning = not is_mill

        if is_mill:
            hx = round(self.x_travel_mm * 0.5, 1)
            hy = round(self.y_travel_mm * 0.5, 1)
            lim = AxisLimits(
                x_min=-hx,
                x_max=hx,
                y_min=-hy,
                y_max=hy,
                z_min=-round(self.z_travel_mm * 0.5, 1),
                z_max=round(self.z_travel_mm * 0.5, 1),
                a_min=-120.0 if is_5ax else 0.0,
                a_max=120.0 if is_5ax else 0.0,
                b_min=-120.0 if is_5ax else 0.0,
                b_max=120.0 if is_5ax else 0.0,
                c_continuous=is_5ax,
            )
            chuck = None
            tc_pos = (0.0, 0.0, round(self.z_travel_mm * 0.5, 1))
        else:
            od = float(self.chuck_od_mm or max(165.0, min(self.x_travel_mm * 1.1, 630.0)))
            y_half = round(self.y_travel_mm * 0.5, 1) if (not is_lathe_only and self.y_travel_mm > 0) else 0.0
            lim = AxisLimits(
                x_min=-min(50.0, round(self.x_travel_mm * 0.25, 1)),
                x_max=round(self.x_travel_mm, 1),
                y_min=-y_half,
                y_max=y_half,
                z_min=-round(self.z_travel_mm, 1),
                z_max=round(max(200.0, self.z_travel_mm * 0.65), 1),
                w_min=-round(self.z_travel_mm, 1) if self.has_sub_spindle else 0.0,
                w_max=round(self.z_travel_mm, 1) if self.has_sub_spindle else 0.0,
                c_continuous=(not is_lathe_only),
            )
            chuck = ChuckSpec(
                outer_diameter=od,
                jaw_length=round(min(120.0, max(24.0, od * 0.14)), 1),
                jaw_height=round(min(100.0, max(20.0, od * 0.12)), 1),
                z_face=-round(min(600.0, max(45.0, self.z_travel_mm * 0.12)), 1),
            )
            tc_pos = (round(self.x_travel_mm * 0.85, 1), 0.0, round(min(450.0, self.z_travel_mm * 0.5), 1))

        return MachineProfile(
            key=self.key,
            name=self.name,
            manufacturer=self.brand,
            kind=self.kind,
            default_postprocessor=self.default_postprocessor,
            spindle_max_rpm=self.spindle_max_rpm,
            spindle_power_kw=self.spindle_power_kw,
            live_tool_max_rpm=0 if is_lathe_only else self.live_tool_max_rpm,
            diameter_programming=is_turning,
            supports_c_axis=(is_turning and not is_lathe_only),
            supports_polar_interpolation=(is_turning and not is_lathe_only),
            supports_y_axis=(is_mill or (not is_lathe_only and self.y_travel_mm > 0)),
            supports_5axis_rtcp=is_5ax,
            five_axis_kinematics=self.five_axis_kinematics if is_5ax else "NONE",
            has_sub_spindle=self.has_sub_spindle,
            channels=self.channels,
            turret_positions=self.turret_positions,
            rapid_rate_mm_min=self.rapid_rate_mm_min,
            tool_change_pos=tc_pos,
            axis_limits=lim,
            chuck=chuck,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "brand": self.brand,
            "series": self.series,
            "kind": self.kind.value,
            "default_postprocessor": self.default_postprocessor,
            "x_travel_mm": self.x_travel_mm,
            "y_travel_mm": self.y_travel_mm,
            "z_travel_mm": self.z_travel_mm,
            "spindle_max_rpm": self.spindle_max_rpm,
            "spindle_power_kw": self.spindle_power_kw,
            "chuck_od_mm": self.chuck_od_mm,
            "five_axis_kinematics": self.five_axis_kinematics if self.kind == MachineKind.MILL_5AXIS else "NONE",
            "has_sub_spindle": self.has_sub_spindle,
            "channels": self.channels,
            "turret_positions": self.turret_positions,
        }


def build_parametric_machine_definition(entry: CatalogMachineEntry) -> MachineBuilderDefinition:
    """Parametrically generate a full hierarchical 3D digital-twin `MachineBuilderDefinition` for any catalog model."""
    prof = entry.to_machine_profile()
    nodes: list[MachineNodeSpec] = []
    pairs: list[tuple[str, str]] = []

    if prof.kind in {MachineKind.MILL_3AXIS, MachineKind.MILL_5AXIS}:
        hx = max(180.0, entry.x_travel_mm * 0.5)
        hy = max(150.0, entry.y_travel_mm * 0.5)
        hz = max(180.0, entry.z_travel_mm * 0.5)
        nodes.append(
            MachineNodeSpec(
                name="bed",
                role="bed",
                parent=None,
                joint="fixed",
                color_hex="#3b4654",
                fallback_box=((-hx - 140.0, -hy - 140.0, -hz - 120.0), (hx + 140.0, hy + 140.0, -hz - 40.0)),
            )
        )
        nodes.append(
            MachineNodeSpec(
                name="enclosure",
                role="enclosure",
                parent="bed",
                joint="fixed",
                color_hex="#64748b",
                fallback_box=((-hx - 180.0, hy + 140.0, -hz - 40.0), (hx + 180.0, hy + 165.0, hz + 220.0)),
            )
        )
        nodes.append(
            MachineNodeSpec(
                name="table",
                role="table",
                parent="bed",
                joint="linear_x",
                color_hex="#4b5563",
                fallback_box=((-hx * 0.85, -hy * 0.75, -55.0), (hx * 0.85, hy * 0.75, -18.0)),
            )
        )
        if prof.kind == MachineKind.MILL_5AXIS:
            tilt_joint = "rotary_b" if prof.five_axis_kinematics == "BC_TABLE" else "rotary_a"
            tilt_role = "cradle_b" if prof.five_axis_kinematics == "BC_TABLE" else "cradle_a"
            platter_r = min(hx, hy) * 0.45
            nodes.append(
                MachineNodeSpec(
                    name="cradle",
                    role=tilt_role,
                    parent="table",
                    joint=tilt_joint,
                    origin_mm=(0.0, 0.0, -32.0),
                    color_hex="#526071",
                    fallback_box=((-platter_r - 22.0, -32.0, -24.0), (platter_r + 22.0, 32.0, 0.0)),
                )
            )
            nodes.append(
                MachineNodeSpec(
                    name="rotary_c",
                    role="rotary_c",
                    parent="cradle",
                    joint="rotary_c",
                    color_hex="#627285",
                    fallback_box=((-platter_r, -platter_r, -16.0), (platter_r, platter_r, 0.0)),
                )
            )
        nodes.append(
            MachineNodeSpec(
                name="spindle_head",
                role="spindle_head",
                parent="bed",
                joint="linear_z",
                origin_mm=(0.0, 0.0, 0.0),
                color_hex="#2f3b49",
                fallback_box=((-55.0, -55.0, 90.0), (55.0, 55.0, 210.0)),
            )
        )
        pairs.extend([("spindle_head", "table"), ("spindle_head", "enclosure")])
        if prof.kind == MachineKind.MILL_5AXIS:
            pairs.append(("spindle_head", "cradle"))
            pairs.append(("spindle_head", "rotary_c"))
    else:
        od = float(entry.chuck_od_mm or 210.0)
        r_chuck = od * 0.5
        z_len = max(250.0, entry.z_travel_mm)
        nodes.append(
            MachineNodeSpec(
                name="bed",
                role="bed",
                parent=None,
                joint="fixed",
                color_hex="#3b4654",
                fallback_box=((-r_chuck - 180.0, -r_chuck - 120.0, -z_len * 0.4), (-r_chuck - 90.0, r_chuck + 120.0, z_len * 0.8)),
            )
        )
        nodes.append(
            MachineNodeSpec(
                name="chuck",
                role="chuck",
                parent="bed",
                joint="rotary_c",
                color_hex="#53606e",
                fallback_box=((-r_chuck, -r_chuck, -95.0), (r_chuck, r_chuck, -50.0)),
            )
        )
        nodes.append(
            MachineNodeSpec(
                name="turret",
                role="turret",
                parent="bed",
                joint="linear_x",
                origin_mm=(r_chuck + 95.0, 0.0, 25.0),
                color_hex="#354150",
                fallback_box=((-45.0, -45.0, -14.0), (45.0, 45.0, 14.0)),
            )
        )
        if prof.has_sub_spindle:
            nodes.append(
                MachineNodeSpec(
                    name="subspindle",
                    role="subspindle",
                    parent="bed",
                    joint="linear_w",
                    origin_mm=(0.0, 0.0, min(z_len * 0.5, 320.0)),
                    color_hex="#424d5b",
                    fallback_box=((-r_chuck * 0.85, -r_chuck * 0.85, 0.0), (r_chuck * 0.85, r_chuck * 0.85, 65.0)),
                )
            )
            pairs.extend([("turret", "subspindle"), ("subspindle", "chuck")])
        else:
            nodes.append(
                MachineNodeSpec(
                    name="tailstock",
                    role="tailstock",
                    parent="bed",
                    joint="fixed",
                    origin_mm=(0.0, 0.0, min(z_len * 0.45, 280.0)),
                    color_hex="#5f6d7d",
                    fallback_box=((-28.0, -28.0, 0.0), (28.0, 28.0, 85.0)),
                )
            )
            pairs.append(("turret", "tailstock"))
        pairs.append(("turret", "chuck"))

    return MachineBuilderDefinition(
        key=prof.key,
        name=prof.name,
        manufacturer=prof.manufacturer,
        kind=prof.kind,
        default_postprocessor=prof.default_postprocessor,
        spindle_max_rpm=prof.spindle_max_rpm,
        spindle_power_kw=prof.spindle_power_kw,
        live_tool_max_rpm=prof.live_tool_max_rpm,
        diameter_programming=prof.diameter_programming,
        supports_c_axis=prof.supports_c_axis,
        supports_polar_interpolation=prof.supports_polar_interpolation,
        supports_y_axis=prof.supports_y_axis,
        supports_5axis_rtcp=prof.supports_5axis_rtcp,
        five_axis_kinematics=prof.five_axis_kinematics,
        has_sub_spindle=prof.has_sub_spindle,
        channels=prof.channels,
        turret_positions=prof.turret_positions,
        rapid_rate_mm_min=prof.rapid_rate_mm_min,
        tool_change_pos=prof.tool_change_pos,
        axis_limits=prof.axis_limits,
        chuck=prof.chuck,
        nodes=nodes,
        collision_pairs=pairs,
    )


@lru_cache(maxsize=1)
def _load_catalog_map() -> dict[str, CatalogMachineEntry]:
    entries: dict[str, CatalogMachineEntry] = {}
    if not _CATALOG_DIR.is_dir():
        return entries

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for yaml_path in sorted(_CATALOG_DIR.glob("*.yaml")):
        raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=loader)
        if not isinstance(raw, dict):
            continue
        file_brand = str(raw.get("brand", "Generic"))
        file_post = str(raw.get("default_postprocessor", "fanuc"))
        for series in raw.get("series") or []:
            if not isinstance(series, dict):
                continue
            series_name = str(series.get("name", ""))
            defaults = dict(series.get("defaults") or {})
            for model in series.get("models") or []:
                if not isinstance(model, dict):
                    continue
                merged = {**defaults, **model}
                key = str(merged["key"]).strip()
                if key in entries:
                    continue
                kind_raw = str(merged.get("kind", "mill_3axis")).strip().lower()
                kind_aliases = {
                    "lathe_2axis": "lathe",
                    "multichannel_mill_turn": "mill_turn_multichannel",
                }
                kind_str = kind_aliases.get(kind_raw, kind_raw)
                entry = CatalogMachineEntry(
                    key=key,
                    name=str(merged["name"]),
                    brand=str(merged.get("brand", file_brand)),
                    series=series_name,
                    kind=MachineKind(kind_str),
                    default_postprocessor=str(merged.get("default_postprocessor", file_post)),
                    x_travel_mm=float(merged.get("x", 600.0)),
                    y_travel_mm=float(merged.get("y", 0.0 if kind_str == "lathe" else 400.0)),
                    z_travel_mm=float(merged.get("z", 500.0)),
                    spindle_max_rpm=int(merged.get("rpm", 10000)),
                    spindle_power_kw=float(merged.get("power_kw", 18.5)),
                    live_tool_max_rpm=int(merged.get("live_tool_max_rpm", 6000)),
                    rapid_rate_mm_min=float(merged.get("rapid", 30000.0)),
                    turret_positions=int(merged.get("turret_positions", 24)),
                    chuck_od_mm=float(merged["chuck_od"]) if merged.get("chuck_od") is not None else None,
                    five_axis_kinematics=str(merged.get("five_axis_kinematics", "AC_TABLE")),
                    has_sub_spindle=bool(merged.get("has_sub_spindle", False)),
                    channels=int(merged.get("channels", 1)),
                )
                entries[key] = entry
    return entries


def catalog_count() -> int:
    return len(_load_catalog_map())


def get_catalog_entry(key: str) -> Optional[CatalogMachineEntry]:
    return _load_catalog_map().get(key)


def get_catalog_machine_profile(key: str) -> Optional[MachineProfile]:
    entry = _load_catalog_map().get(key)
    return entry.to_machine_profile() if entry is not None else None


def search_machine_catalog(
    *,
    brand: Optional[str] = None,
    kind: Optional[str] = None,
    controller: Optional[str] = None,
    query: Optional[str] = None,
    min_x: Optional[float] = None,
    min_od: Optional[float] = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Filter and paginate the 500+ modular CNC machine catalog."""
    all_entries = list(_load_catalog_map().values())
    brands = sorted({e.brand for e in all_entries})
    kinds = sorted({e.kind.value for e in all_entries})
    controllers = sorted({e.default_postprocessor for e in all_entries})

    q_low = (query or "").strip().lower()
    b_low = (brand or "").strip().lower()
    k_low = (kind or "").strip().lower()
    c_low = (controller or "").strip().lower()

    matched: list[CatalogMachineEntry] = []
    for e in all_entries:
        if b_low and b_low != e.brand.lower() and b_low not in e.brand.lower():
            continue
        if k_low and e.kind.value.lower() != k_low:
            continue
        if c_low and e.default_postprocessor.lower() != c_low:
            continue
        if min_x is not None and e.x_travel_mm < float(min_x):
            continue
        if min_od is not None and (e.chuck_od_mm or 0.0) < float(min_od):
            continue
        if q_low:
            hay = f"{e.key} {e.name} {e.brand} {e.series} {e.default_postprocessor} {e.kind.value}".lower()
            if not all(tok in hay for tok in q_low.split()):
                continue
        matched.append(e)

    safe_offset = max(0, int(offset))
    safe_limit = max(1, min(500, int(limit)))
    page = matched[safe_offset : safe_offset + safe_limit]
    return {
        "total": len(all_entries),
        "filtered": len(matched),
        "offset": safe_offset,
        "limit": safe_limit,
        "brands": brands,
        "kinds": kinds,
        "controllers": controllers,
        "items": [e.to_summary_dict() for e in page],
    }


__all__ = [
    "CatalogMachineEntry",
    "build_parametric_machine_definition",
    "catalog_count",
    "get_catalog_entry",
    "get_catalog_machine_profile",
    "search_machine_catalog",
]
