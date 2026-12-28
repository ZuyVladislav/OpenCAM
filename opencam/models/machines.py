"""Clean-room CNC machine kinematic profiles (turning, milling, mill-turn)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class MachineKind(str, Enum):
    LATHE = "lathe"
    MILL_TURN = "mill_turn"
    MILL_TURN_MULTICHANNEL = "mill_turn_multichannel"
    MILL_3AXIS = "mill_3axis"
    MILL_5AXIS = "mill_5axis"


class AxisLimits(BaseModel):
    x_min: float = -30.0
    x_max: float = 300.0
    y_min: float = -60.0
    y_max: float = 60.0
    z_min: float = -450.0
    z_max: float = 200.0
    a_min: float = -120.0
    a_max: float = 120.0
    b_min: float = -120.0
    b_max: float = 120.0
    w_min: float = -400.0
    w_max: float = 300.0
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
    spindle_power_kw: float = 18.5
    live_tool_max_rpm: int = 4500
    diameter_programming: bool = True
    supports_c_axis: bool = True
    supports_polar_interpolation: bool = True
    supports_y_axis: bool = False
    supports_5axis_rtcp: bool = False
    five_axis_kinematics: str = "AC_TABLE"  # AC_TABLE | BC_HEAD_TABLE | B_HEAD_TURNMILL
    has_sub_spindle: bool = False
    channels: int = 1
    turret_positions: int = 12
    rapid_rate_mm_min: float = 24000.0
    tool_change_pos: tuple[float, float, float] = (260.0, 0.0, 150.0)
    motion_dynamics: Optional[dict[str, Any]] = Field(
        default=None,
        description="Optional per-axis acceleration/rapid/ATC/spindle dynamics overrides for cycle-time modeling",
    )
    axis_limits: AxisLimits = Field(default_factory=AxisLimits)
    chuck: Optional[ChuckSpec] = Field(default_factory=ChuckSpec)
    stations: list[TurretStation] = Field(default_factory=list)

    def get_motion_dynamics(self) -> Any:
        """Return AxisKinematicsConfig derived from this machine profile and optional overrides."""
        from opencam.simulation.cycle_time import AxisKinematicsConfig, default_dynamics_for_machine

        base = default_dynamics_for_machine(self)
        if self.motion_dynamics:
            return AxisKinematicsConfig(**{**base.model_dump(), **self.motion_dynamics})
        return base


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
    "dmu50_5axis": MachineProfile(
        key="dmu50_5axis",
        name="5-Axis Universal Mill (AC Trunnion, RTCP / TRAORI)",
        manufacturer="Generic 5-Axis",
        kind=MachineKind.MILL_5AXIS,
        default_postprocessor="sinumerik",
        spindle_max_rpm=18000,
        live_tool_max_rpm=18000,
        diameter_programming=False,
        supports_c_axis=True,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="AC_TABLE",
        turret_positions=30,
        rapid_rate_mm_min=36000.0,
        tool_change_pos=(0.0, 0.0, 300.0),
        axis_limits=AxisLimits(
            x_min=-250.0, x_max=250.0, y_min=-225.0, y_max=225.0, z_min=-200.0, z_max=300.0,
            a_min=-110.0, a_max=110.0, c_continuous=True,
        ),
        chuck=None,
    ),
    "haas_umc750_5axis": MachineProfile(
        key="haas_umc750_5axis",
        name="5-Axis Trunnion Mill (HAAS UMC-750 / Fanuc G43.4)",
        manufacturer="HAAS",
        kind=MachineKind.MILL_5AXIS,
        default_postprocessor="haas",
        spindle_max_rpm=12000,
        live_tool_max_rpm=12000,
        diameter_programming=False,
        supports_c_axis=True,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="BC_TABLE",
        turret_positions=40,
        rapid_rate_mm_min=30500.0,
        tool_change_pos=(0.0, 0.0, 280.0),
        axis_limits=AxisLimits(
            x_min=-380.0, x_max=380.0, y_min=-250.0, y_max=250.0, z_min=-250.0, z_max=280.0,
            b_min=-35.0, b_max=120.0, c_continuous=True,
        ),
        chuck=None,
    ),
    "dual_turret_subspindle": MachineProfile(
        key="dual_turret_subspindle",
        name="Multi-Channel Turn-Mill (2 Turrets + Sub-Spindle + B/Y-Axis)",
        manufacturer="Generic Multi-Channel",
        kind=MachineKind.MILL_TURN_MULTICHANNEL,
        default_postprocessor="sinumerik",
        spindle_max_rpm=4500,
        live_tool_max_rpm=6000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="B_HEAD_TURNMILL",
        has_sub_spindle=True,
        channels=2,
        turret_positions=24,
        rapid_rate_mm_min=30000.0,
        tool_change_pos=(250.0, 0.0, 180.0),
        axis_limits=AxisLimits(
            x_min=-50.0, x_max=280.0, y_min=-55.0, y_max=55.0, z_min=-600.0, z_max=240.0,
            b_min=-110.0, b_max=110.0, w_min=-550.0, w_max=250.0, c_continuous=True,
        ),
        chuck=ChuckSpec(outer_diameter=210.0, jaw_length=38.0, jaw_height=34.0, z_face=-60.0),
    ),
    "heidenhain_tnc640_5axis": MachineProfile(
        key="heidenhain_tnc640_5axis",
        name="5-Axis Universal Mill (Heidenhain TNC 640 Klartext)",
        manufacturer="Generic Heidenhain",
        kind=MachineKind.MILL_5AXIS,
        default_postprocessor="heidenhain",
        spindle_max_rpm=18000,
        spindle_power_kw=22.0,
        live_tool_max_rpm=18000,
        diameter_programming=False,
        supports_c_axis=True,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="AC_TABLE",
        turret_positions=30,
        rapid_rate_mm_min=36000.0,
        tool_change_pos=(0.0, 0.0, 300.0),
        axis_limits=AxisLimits(
            x_min=-300.0, x_max=300.0, y_min=-250.0, y_max=250.0, z_min=-250.0, z_max=320.0,
            a_min=-110.0, a_max=110.0, c_continuous=True,
        ),
        chuck=None,
    ),
    "mazak_integrex_i200": MachineProfile(
        key="mazak_integrex_i200",
        name="Mazak Integrex i-200 (SmoothX EIA/ISO Turn-Mill)",
        manufacturer="Mazak",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="mazak",
        spindle_max_rpm=5000,
        spindle_power_kw=22.0,
        live_tool_max_rpm=12000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="B_HEAD_TURNMILL",
        turret_positions=36,
        rapid_rate_mm_min=30000.0,
        tool_change_pos=(250.0, 0.0, 180.0),
        axis_limits=AxisLimits(
            x_min=-50.0, x_max=300.0, y_min=-100.0, y_max=100.0, z_min=-550.0, z_max=220.0,
            b_min=-30.0, b_max=210.0, c_continuous=True,
        ),
        chuck=ChuckSpec(outer_diameter=210.0, jaw_length=38.0, jaw_height=34.0, z_face=-60.0),
    ),
    "okuma_multus_u3000": MachineProfile(
        key="okuma_multus_u3000",
        name="Okuma MULTUS U3000 (OSP-P300SA Turn-Mill)",
        manufacturer="Okuma",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="okuma",
        spindle_max_rpm=5000,
        spindle_power_kw=22.0,
        live_tool_max_rpm=12000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="B_HEAD_TURNMILL",
        turret_positions=40,
        rapid_rate_mm_min=30000.0,
        tool_change_pos=(250.0, 0.0, 180.0),
        axis_limits=AxisLimits(
            x_min=-50.0, x_max=300.0, y_min=-100.0, y_max=100.0, z_min=-550.0, z_max=220.0,
            b_min=-30.0, b_max=210.0, c_continuous=True,
        ),
        chuck=ChuckSpec(outer_diameter=210.0, jaw_length=38.0, jaw_height=34.0, z_face=-60.0),
    ),
    "okuma_mu5000v_5axis": MachineProfile(
        key="okuma_mu5000v_5axis",
        name="Okuma MU-5000V (OSP-P300M 5-Axis Trunnion Mill)",
        manufacturer="Okuma",
        kind=MachineKind.MILL_5AXIS,
        default_postprocessor="okuma",
        spindle_max_rpm=15000,
        spindle_power_kw=22.0,
        live_tool_max_rpm=15000,
        diameter_programming=False,
        supports_c_axis=True,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="AC_TABLE",
        turret_positions=48,
        rapid_rate_mm_min=40000.0,
        tool_change_pos=(0.0, 0.0, 300.0),
        axis_limits=AxisLimits(
            x_min=-300.0, x_max=300.0, y_min=-250.0, y_max=250.0, z_min=-250.0, z_max=320.0,
            a_min=-110.0, a_max=110.0, c_continuous=True,
        ),
        chuck=None,
    ),
    "brother_speedio_s700": MachineProfile(
        key="brother_speedio_s700",
        name="Brother Speedio S700X1 (CNC-C00 High-Speed Mill)",
        manufacturer="Brother",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="brother",
        spindle_max_rpm=16000,
        spindle_power_kw=18.9,
        live_tool_max_rpm=16000,
        diameter_programming=False,
        supports_c_axis=False,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        turret_positions=21,
        rapid_rate_mm_min=50000.0,
        tool_change_pos=(0.0, 0.0, 150.0),
        axis_limits=AxisLimits(
            x_min=-350.0, x_max=350.0, y_min=-200.0, y_max=200.0, z_min=-150.0, z_max=150.0,
            c_continuous=False,
        ),
        chuck=None,
    ),
    "syntec_22ta_turnmill": MachineProfile(
        key="syntec_22ta_turnmill",
        name="Syntec 22TA Turn-Mill (C/Y-Axis ISO)",
        manufacturer="Syntec",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="syntec",
        spindle_max_rpm=4000,
        spindle_power_kw=18.5,
        live_tool_max_rpm=5000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        turret_positions=12,
        rapid_rate_mm_min=24000.0,
        tool_change_pos=(250.0, 0.0, 160.0),
        axis_limits=AxisLimits(
            x_min=-45.0, x_max=270.0, y_min=-50.0, y_max=50.0, z_min=-500.0, z_max=200.0,
        ),
        chuck=ChuckSpec(outer_diameter=210.0, jaw_length=38.0, jaw_height=34.0, z_face=-60.0),
    ),
    "baltsystem_nc210_lathe": MachineProfile(
        key="baltsystem_nc210_lathe",
        name="Balt-System NC-210 Lathe / Turn-Mill (ISO)",
        manufacturer="Balt-System",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="baltsystem",
        spindle_max_rpm=3000,
        spindle_power_kw=15.0,
        live_tool_max_rpm=4000,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=False,
        turret_positions=12,
        rapid_rate_mm_min=18000.0,
        tool_change_pos=(220.0, 0.0, 150.0),
        axis_limits=AxisLimits(
            x_min=-35.0, x_max=250.0, y_min=0.0, y_max=0.0, z_min=-500.0, z_max=200.0,
        ),
        chuck=ChuckSpec(outer_diameter=250.0, jaw_length=40.0, jaw_height=38.0, z_face=-60.0),
    ),
    "baltsystem_nc310_mill": MachineProfile(
        key="baltsystem_nc310_mill",
        name="Balt-System NC-310 3-Axis Mill (ISO)",
        manufacturer="Balt-System",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="baltsystem",
        spindle_max_rpm=8000,
        spindle_power_kw=15.0,
        live_tool_max_rpm=8000,
        diameter_programming=False,
        supports_c_axis=False,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        turret_positions=20,
        rapid_rate_mm_min=20000.0,
        tool_change_pos=(0.0, 0.0, 200.0),
        axis_limits=AxisLimits(
            x_min=-400.0, x_max=400.0, y_min=-220.0, y_max=220.0, z_min=-250.0, z_max=250.0,
            c_continuous=False,
        ),
        chuck=None,
    ),
    "dmu200_5axis": MachineProfile(
        key="dmu200_5axis",
        name="5-Axis Large Gantry Mill (DMU 200 Class, RTCP / TRAORI)",
        manufacturer="Generic 5-Axis",
        kind=MachineKind.MILL_5AXIS,
        default_postprocessor="sinumerik",
        spindle_max_rpm=14000,
        spindle_power_kw=35.0,
        live_tool_max_rpm=14000,
        diameter_programming=False,
        supports_c_axis=True,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="AC_TABLE",
        turret_positions=60,
        rapid_rate_mm_min=32000.0,
        tool_change_pos=(0.0, 0.0, 900.0),
        axis_limits=AxisLimits(
            x_min=-1200.0, x_max=1200.0, y_min=-1200.0, y_max=1200.0, z_min=-1200.0, z_max=1200.0,
            a_min=-110.0, a_max=110.0, c_continuous=True,
        ),
        chuck=None,
    ),
    "okuma_mcr_5axis": MachineProfile(
        key="okuma_mcr_5axis",
        name="5-Axis Heavy Double-Column Gantry (MCR 5-Axis Class)",
        manufacturer="Okuma",
        kind=MachineKind.MILL_5AXIS,
        default_postprocessor="okuma",
        spindle_max_rpm=10000,
        spindle_power_kw=37.0,
        live_tool_max_rpm=10000,
        diameter_programming=False,
        supports_c_axis=True,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        supports_5axis_rtcp=True,
        five_axis_kinematics="AC_TABLE",
        turret_positions=80,
        rapid_rate_mm_min=24000.0,
        tool_change_pos=(0.0, 0.0, 1200.0),
        axis_limits=AxisLimits(
            x_min=-2100.0, x_max=2100.0, y_min=-2100.0, y_max=2100.0, z_min=-1500.0, z_max=1500.0,
            a_min=-110.0, a_max=110.0, c_continuous=True,
        ),
        chuck=None,
    ),
    "okuma_mcr_gantry": MachineProfile(
        key="okuma_mcr_gantry",
        name="3-Axis Double-Column Gantry Mill (MCR Class)",
        manufacturer="Okuma",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="okuma",
        spindle_max_rpm=8000,
        spindle_power_kw=30.0,
        live_tool_max_rpm=8000,
        diameter_programming=False,
        supports_c_axis=False,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        turret_positions=50,
        rapid_rate_mm_min=24000.0,
        tool_change_pos=(0.0, 0.0, 500.0),
        axis_limits=AxisLimits(
            x_min=-2500.0, x_max=2500.0, y_min=-1500.0, y_max=1500.0, z_min=-1000.0, z_max=1000.0,
            c_continuous=False,
        ),
        chuck=None,
    ),
    "waldrich_gantry_xl": MachineProfile(
        key="waldrich_gantry_xl",
        name="3-Axis Extra-Heavy Portal Gantry Mill (XXL Class)",
        manufacturer="Waldrich Coburg",
        kind=MachineKind.MILL_3AXIS,
        default_postprocessor="okuma",
        spindle_max_rpm=4500,
        spindle_power_kw=75.0,
        live_tool_max_rpm=4500,
        diameter_programming=False,
        supports_c_axis=False,
        supports_polar_interpolation=False,
        supports_y_axis=True,
        turret_positions=60,
        rapid_rate_mm_min=18000.0,
        tool_change_pos=(0.0, 0.0, 1200.0),
        axis_limits=AxisLimits(
            x_min=-15000.0, x_max=15000.0, y_min=-15000.0, y_max=15000.0, z_min=-6000.0, z_max=6000.0,
            c_continuous=False,
        ),
        chuck=None,
    ),
    "okuma_vtm_2000": MachineProfile(
        key="okuma_vtm_2000",
        name="Heavy Vertical Turn-Mill Center (Okuma VTM-2000 Class, OD <= 2200 mm)",
        manufacturer="Okuma",
        kind=MachineKind.MILL_TURN,
        default_postprocessor="okuma",
        spindle_max_rpm=600,
        spindle_power_kw=45.0,
        live_tool_max_rpm=4500,
        diameter_programming=True,
        supports_c_axis=True,
        supports_polar_interpolation=True,
        supports_y_axis=True,
        turret_positions=36,
        rapid_rate_mm_min=20000.0,
        tool_change_pos=(1200.0, 0.0, 800.0),
        axis_limits=AxisLimits(
            x_min=-100.0, x_max=1250.0, y_min=-400.0, y_max=400.0, z_min=-1400.0, z_max=1400.0,
            c_continuous=True,
        ),
        chuck=ChuckSpec(outer_diameter=2000.0, jaw_length=120.0, jaw_height=100.0, z_face=-600.0),
    ),
}


_CUSTOM_MACHINES: dict[str, MachineProfile] = {}


def register_custom_machine(profile: MachineProfile) -> MachineProfile:
    """Register a user-defined MachineProfile (e.g. from Machine Builder YAML) in memory."""
    if profile.key in _BUILTIN_MACHINES:
        raise ValueError(f"Cannot overwrite built-in machine profile '{profile.key}'")
    stored = profile.model_copy(deep=True)
    _CUSTOM_MACHINES[profile.key] = stored
    return stored.model_copy(deep=True)


def unregister_custom_machine(key: str) -> bool:
    """Remove a previously registered custom machine profile."""
    return _CUSTOM_MACHINES.pop(key, None) is not None


def get_machine_profile(key: str) -> MachineProfile:
    if key in _CUSTOM_MACHINES:
        return _CUSTOM_MACHINES[key].model_copy(deep=True)
    if key not in _BUILTIN_MACHINES:
        all_keys = sorted({*_BUILTIN_MACHINES.keys(), *_CUSTOM_MACHINES.keys()})
        raise KeyError(f"Unknown machine profile '{key}'. Available: {all_keys}")
    return _BUILTIN_MACHINES[key].model_copy(deep=True)


def list_machine_profiles() -> list[MachineProfile]:
    out = [m.model_copy(deep=True) for m in _BUILTIN_MACHINES.values()]
    out.extend(m.model_copy(deep=True) for m in _CUSTOM_MACHINES.values())
    return out
