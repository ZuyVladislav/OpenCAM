"""Clean-room CNC machine kinematic profiles (turning, milling, mill-turn)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MachineKind(str, Enum):
    LATHE = "lathe"
    MILL_TURN = "mill_turn"
    MILL_3AXIS = "mill_3axis"


class AxisLimits(BaseModel):
    x_min: float = -30.0
    x_max: float = 300.0
    y_min: float = -60.0
    y_max: float = 60.0
    z_min: float = -450.0
    z_max: float = 200.0
    c_continuous: bool = True


class ChuckSpec(BaseModel):
    outer_diameter: float = 250.0
    jaw_length: float = 42.0
    jaw_height: float = 38.0
    jaw_count: int = 3
    z_face: float = -50.0
    grip_z_min: float = -80.0


class TurretStation(BaseModel):
    station: int
    holder_type: str = "radial_turning"
    supports_live_tool: bool = False
    offset_x: float = 0.0
    offset_z: float = 0.0


class MachineProfile(BaseModel):
    """Open kinematic and controller profile for a CNC machine."""

    key: str
    name: str
    manufacturer: str
    kind: MachineKind
    default_postprocessor: str
    spindle_max_rpm: int = 3000
    live_tool_max_rpm: int = 4500
    diameter_programming: bool = True
    supports_c_axis: bool = True
    supports_polar_interpolation: bool = True
    supports_y_axis: bool = False
    turret_positions: int = 12
    rapid_rate_mm_min: float = 24000.0
    tool_change_pos: tuple[float, float, float] = (260.0, 0.0, 150.0)
    axis_limits: AxisLimits = Field(default_factory=AxisLimits)
    chuck: Optional[ChuckSpec] = Field(default_factory=ChuckSpec)
    stations: list[TurretStation] = Field(default_factory=list)


_BUILTIN_MACHINES: dict[str, MachineProfile] = {
    "haas_sl30": MachineProfile(
        key="haas_sl30",
        name="HAAS SL-30 Turn-Mill",
        manufacturer="HAAS",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="haas",
        spindle_max_rpm=3000,
        live_tool_max_rpm=4000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=False,
        turret_positions=12,
        rapid_rate_mm_min=24000.0,
        tool_change_pos=(267.0, 0.0, 180.0),
        axis_limits=AxisLimits(x_min=-40.0, x_max=285.0, y_min=0.0, y_max=0.0, z_min=-500.0, z_max=220.0),
        chuck=ChuckSpec(outer_diameter=254.0, jaw_length=40.0, jaw_height=38.0, z_face=-60.0),
        stations=[
            TurretStation(station=1, holder_type="axial_drill", supports_live_tool=False),
            TurretStation(station=2, holder_type="axial_collet", supports_live_tool=False),
            TurretStation(station=3, holder_type="radial_turning_25", supports_live_tool=False),
            TurretStation(station=4, holder_type="radial_turning_25", supports_live_tool=False),
            TurretStation(station=5, holder_type="axial_live_drive", supports_live_tool=True),
            TurretStation(station=6, holder_type="axial_live_highspeed", supports_live_tool=True),
            TurretStation(station=7, holder_type="radial_grooving_25", supports_live_tool=False),
            TurretStation(station=8, holder_type="radial_threading_25", supports_live_tool=False),
            TurretStation(station=9, holder_type="axial_boring_bar", supports_live_tool=False),
            TurretStation(station=10, holder_type="radial_live_drive", supports_live_tool=True),
            TurretStation(station=11, holder_type="radial_turning_20", supports_live_tool=False),
            TurretStation(station=12, holder_type="axial_drill", supports_live_tool=False),
        ],
    ),
    "fanuc_0itf_turnmill": MachineProfile(
        key="fanuc_0itf_turnmill",
        name="Fanuc 0i-TF Plus Turn-Mill (C-Axis)",
        manufacturer="Generic Fanuc",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="fanuc",
        spindle_max_rpm=3500,
        live_tool_max_rpm=4500,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        turret_positions=12,
        rapid_rate_mm_min=24000.0,
        tool_change_pos=(250.0, 0.0, 160.0),
        axis_limits=AxisLimits(x_min=-45.0, x_max=280.0, y_min=-50.0, y_max=50.0, z_min=-520.0, z_max=200.0),
        chuck=ChuckSpec(outer_diameter=210.0, jaw_length=38.0, jaw_height=34.0, z_face=-60.0),
    ),
    "sinumerik_840d_turnmill": MachineProfile(
        key="sinumerik_840d_turnmill",
        name="Turn-Mill Center (Sinumerik 840D sl)",
        manufacturer="Generic Siemens",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="sinumerik",
        spindle_max_rpm=4000,
        live_tool_max_rpm=5000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        turret_positions=12,
        rapid_rate_mm_min=30000.0,
        tool_change_pos=(240.0, 0.0, 180.0),
        axis_limits=AxisLimits(x_min=-45.0, x_max=260.0, y_min=-40.0, y_max=40.0, z_min=-500.0, z_max=200.0),
        chuck=ChuckSpec(outer_diameter=200.0, jaw_length=36.0, jaw_height=32.0, z_face=-60.0),
    ),
    "haas_vf2_mill": MachineProfile(
        key="haas_vf2_mill",
        name="3-Axis Vertical Mill (HAAS VF-2 / Fanuc 0i-MF)",
        manufacturer="HAAS",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="fanuc",
        spindle_max_rpm=8100,
        live_tool_max_rpm=8100,
        diameter_programming=False,
        supports_c_axis=False,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        turret_positions=20,
        rapid_rate_mm_min=25400.0,
        tool_change_pos=(0.0, 0.0, 200.0),
        axis_limits=AxisLimits(x_min=-380.0, x_max=380.0, y_min=-200.0, y_max=200.0, z_min=-250.0, z_max=250.0, c_continuous=False),
        chuck=None,
    ),
}


def get_machine_profile(key: str) -> MachineProfile:
    if key not in _BUILTIN_MACHINES:
        raise KeyError(f"Unknown machine profile '{key}'. Available: {sorted(_BUILTIN_MACHINES)}")
    return _BUILTIN_MACHINES[key].model_copy(deep=True)


def list_machine_profiles() -> list[MachineProfile]:
    return [m.model_copy(deep=True) for m in _BUILTIN_MACHINES.values()]
