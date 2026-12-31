"""Parametric YAML Industrial Robot Catalog (KUKA, ABB, Fanuc, Yaskawa, UR)."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

RobotControllerDialect = Literal["krl", "rapid", "fanuc_ls", "inform", "urscript"]
RobotKinematicFamily = Literal["spherical_wrist", "ur_offset_wrist", "custom_dh"]
DHConvention = Literal["standard", "modified"]


class RobotDHParams(BaseModel):
    """Standard or Modified Denavit-Hartenberg parameters for a 6-axis articulated arm (mm, deg)."""

    a: list[float] = Field(..., min_length=6, max_length=6)
    d: list[float] = Field(..., min_length=6, max_length=6)
    alpha_deg: list[float] = Field(..., min_length=6, max_length=6)
    theta_offset_deg: list[float] = Field(default_factory=lambda: [0.0] * 6, min_length=6, max_length=6)
    convention: DHConvention = "standard"


class ExternalAxesConfig(BaseModel):
    """Optional 7th/8th external axes: linear rail E1 + turntable E2, or 2-axis Tilt-Rotary Positioner (E1+E2)."""

    track_enabled: bool = False
    track_axis: Literal["x", "y"] = "x"
    track_limits_mm: tuple[float, float] = (-2000.0, 2000.0)
    track_pos_mm: float = 0.0
    turntable_enabled: bool = False
    turntable_center_mm: tuple[float, float, float] = (1200.0, 0.0, 450.0)
    turntable_limits_deg: tuple[float, float] = (-360.0, 360.0)
    turntable_angle_deg: float = 0.0
    # 2-axis synchronized Tilt-Rotary Positioner (DKP / IRBP: E1 tilt deg + E2 rotary deg)
    positioner_enabled: bool = False
    positioner_center_mm: tuple[float, float, float] = (1150.0, 0.0, 520.0)
    positioner_tilt_axis: Literal["x", "y"] = "y"
    positioner_e1_tilt_limits_deg: tuple[float, float] = (-110.0, 110.0)
    positioner_e2_rotary_limits_deg: tuple[float, float] = (-360.0, 360.0)
    positioner_e1_tilt_deg: float = 0.0
    positioner_e2_rotary_deg: float = 0.0
    optimal_tool_axis_world: tuple[float, float, float] = (0.0, 0.0, -1.0)
    positioner_table_radius_mm: float = Field(default=280.0, gt=30.0, le=1500.0)
    positioner_table_thickness_mm: float = Field(default=45.0, gt=10.0, le=300.0)


class RobotSpec(BaseModel):
    """Complete parametric specification of an industrial 6-axis robot (standard or custom DH)."""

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
    # Arbitrary 6-DOF base & tool transforms: [x, y, z, rx_deg, ry_deg, rz_deg]
    base_frame_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tool_frame_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


class CustomRobotDHConfig(BaseModel):
    """User-defined 6-8X non-standard DH kinematics (non-orthogonal axes, offset wrists, custom base/tool frames)."""

    key: str = "custom_non_ortho_6x"
    name: str = "Custom Non-Orthogonal Offset-Wrist 6X Robot"
    brand: str = "Custom"
    controller: RobotControllerDialect = "krl"
    payload_kg: float = Field(default=80.0, gt=0.0)
    reach_mm: float = Field(default=2150.0, gt=200.0)
    dh: RobotDHParams = Field(
        default_factory=lambda: RobotDHParams(
            a=[280.0, 860.0, 145.0, 42.0, 35.0, 0.0],
            d=[650.0, 0.0, 0.0, 820.0, 88.0, 160.0],
            alpha_deg=[87.0, -3.0, 88.5, -90.0, 89.0, 0.0],
            theta_offset_deg=[0.0, 90.0, 0.0, 0.0, 0.0, 0.0],
            convention="standard",
        )
    )
    joint_limits_deg: list[tuple[float, float]] = Field(
        default_factory=lambda: [
            (-185.0, 185.0),
            (-135.0, 110.0),
            (-150.0, 160.0),
            (-350.0, 350.0),
            (-125.0, 125.0),
            (-350.0, 350.0),
        ],
        min_length=6,
        max_length=6,
    )
    max_joint_vel_deg_s: list[float] = Field(
        default_factory=lambda: [140.0, 130.0, 140.0, 260.0, 240.0, 320.0],
        min_length=6,
        max_length=6,
    )
    link_radii_mm: list[float] = Field(
        default_factory=lambda: [155.0, 115.0, 95.0, 78.0, 62.0, 48.0],
        min_length=6,
        max_length=6,
    )
    base_frame_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tool_frame_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def to_robot_spec(self) -> RobotSpec:
        return RobotSpec(
            key=self.key,
            name=self.name,
            brand=self.brand,
            controller=self.controller,
            kinematic_family="custom_dh",
            payload_kg=self.payload_kg,
            reach_mm=self.reach_mm,
            dh=self.dh,
            joint_limits_deg=self.joint_limits_deg,
            max_joint_vel_deg_s=self.max_joint_vel_deg_s,
            link_radii_mm=self.link_radii_mm,
            base_frame_pose=self.base_frame_pose,
            tool_frame_pose=self.tool_frame_pose,
        )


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
    "CustomRobotDHConfig",
    "DHConvention",
    "ExternalAxesConfig",
    "RobotControllerDialect",
    "RobotDHParams",
    "RobotKinematicFamily",
    "RobotSpec",
    "get_robot_spec",
    "list_robots",
]
