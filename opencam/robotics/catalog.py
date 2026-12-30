"""Parametric YAML Industrial Robot Catalog (KUKA, ABB, Fanuc, Yaskawa, UR)."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

RobotControllerDialect = Literal["krl", "rapid", "fanuc_ls", "inform", "urscript"]
RobotKinematicFamily = Literal["spherical_wrist", "ur_offset_wrist"]


class RobotDHParams(BaseModel):
    """Standard Denavit-Hartenberg parameters for a 6-axis articulated arm (mm, deg)."""

    a: list[float] = Field(..., min_length=6, max_length=6)
    d: list[float] = Field(..., min_length=6, max_length=6)
    alpha_deg: list[float] = Field(..., min_length=6, max_length=6)
    theta_offset_deg: list[float] = Field(default_factory=lambda: [0.0] * 6, min_length=6, max_length=6)


class ExternalAxesConfig(BaseModel):
    """Optional 7th (linear rail track E1) and 8th (rotary positioner E2) axes."""

    track_enabled: bool = False
    track_axis: Literal["x", "y"] = "x"
    track_limits_mm: tuple[float, float] = (-2000.0, 2000.0)
    track_pos_mm: float = 0.0
    turntable_enabled: bool = False
    turntable_center_mm: tuple[float, float, float] = (1200.0, 0.0, 450.0)
    turntable_limits_deg: tuple[float, float] = (-360.0, 360.0)
    turntable_angle_deg: float = 0.0


class RobotSpec(BaseModel):
    """Complete parametric specification of an industrial 6-axis robot."""

    key: str
    name: str
    brand: str
    controller: RobotControllerDialect
    kinematic_family: RobotKinematicFamily = "spherical_wrist"
    payload_kg: float = Field(..., gt=0.0)
    reach_mm: float = Field(..., gt=200.0)
    repeatability_mm: float = Field(default=0.05, gt=0.0)
    brand_color_hex: str = "#f97316"
    dh: RobotDHParams
    joint_limits_deg: list[tuple[float, float]] = Field(..., min_length=6, max_length=6)
    max_joint_vel_deg_s: list[float] = Field(..., min_length=6, max_length=6)
    link_radii_mm: list[float] = Field(..., min_length=6, max_length=6)
    default_track_limits_mm: tuple[float, float] = (-2000.0, 2000.0)
    default_turntable_limits_deg: tuple[float, float] = (-360.0, 360.0)


def _resolve_robot_catalog_path() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(sys._MEIPASS) / "opencam" / "data" / "robots" / "catalog.yaml"
        if bundled.is_file():
            return bundled
    return Path(__file__).resolve().parent.parent / "data" / "robots" / "catalog.yaml"


_CATALOG_PATH = _resolve_robot_catalog_path()


@lru_cache(maxsize=1)
def _load_robot_registry() -> dict[str, RobotSpec]:
    raw = yaml.safe_load(_CATALOG_PATH.read_text(encoding="utf-8")) or {}
    out: dict[str, RobotSpec] = {}
    for item in raw.get("robots", []):
        spec = RobotSpec.model_validate(item)
        out[spec.key] = spec
    return out


def list_robots(brand: str | None = None, controller: str | None = None) -> list[dict[str, Any]]:
    """Return industrial robots from the YAML catalog with optional brand/controller filter."""
    reg = _load_robot_registry()
    b_f = brand.strip().lower() if brand else None
    c_f = controller.strip().lower() if controller else None
    res: list[dict[str, Any]] = []
    for spec in reg.values():
        if b_f and b_f not in spec.brand.lower() and b_f not in spec.key.lower():
            continue
        if c_f and spec.controller.lower() != c_f:
            continue
        res.append(spec.model_dump())
    return res


def get_robot_spec(robot_key: str) -> RobotSpec:
    """Resolve robot specification by key (exact or fuzzy brand/model match)."""
    reg = _load_robot_registry()
    k = robot_key.strip().lower()
    if k in reg:
        return reg[k].model_copy(deep=True)
    for key, spec in reg.items():
        if k in key or k in spec.name.lower():
            return spec.model_copy(deep=True)
    raise KeyError(f"Unknown robot_key '{robot_key}'. Available: {', '.join(sorted(reg))}")


__all__ = [
    "ExternalAxesConfig",
    "RobotControllerDialect",
    "RobotDHParams",
    "RobotKinematicFamily",
    "RobotSpec",
    "get_robot_spec",
    "list_robots",
]
