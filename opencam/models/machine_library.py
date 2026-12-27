"""Industrial 12-Machine Digital Twin Library for Machine Builder (v3.8).

Includes:
- 16A20F3 / Balt-System NC-210 (Lathe)
- Balt-System NC-310 (3-Axis VMC)
- Haas ST-20, SL-30, VF-2, UMC-750
- DMG MORI CTX beta 800, DMC 635 V, DMU 50
- Swiss 2-Channel Turn-Mill (WAITM)
- Okuma MU-5000V (5-Axis Trunnion)
- Mazak INTEGREX i-200 (B-Head Multi-Tasking)

Each definition carries full kinematics, axis limits, ATC timing, trapezoidal
motion dynamics, collision pairs, YAML serialization, and procedural STEP enclosure export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from opencam.models.machine_builder import MachineBuilderDefinition, MachineNodeSpec
from opencam.models.machines import AxisLimits, ChuckSpec, MachineKind

try:
    import yaml as _yaml
except Exception:  # pragma: no cover
    _yaml = None


def _box_nodes_lathe(bed_len: float, chuck_r: float) -> list[MachineNodeSpec]:
    return [
        MachineNodeSpec(
            name="bed",
            role="bed",
            joint="fixed",
            fallback_box=((-bed_len * 0.5, -220.0, -bed_len * 0.6), (bed_len * 0.5, 220.0, 120.0)),
            collidable=False,
        ),
        MachineNodeSpec(
            name="enclosure",
            role="custom",
            parent="bed",
            joint="fixed",
            fallback_box=((-bed_len * 0.55, -260.0, -bed_len * 0.65), (bed_len * 0.55, 260.0, 140.0)),
            collidable=False,
        ),
        MachineNodeSpec(
            name="chuck",
            role="chuck",
            parent="bed",
            joint="rotary_c",
            fallback_box=((-chuck_r, -chuck_r, -160.0), (chuck_r, chuck_r, -55.0)),
            collidable=True,
        ),
        MachineNodeSpec(
            name="turret",
            role="turret",
            parent="bed",
            joint="linear_x",
            fallback_box=((90.0, -90.0, -40.0), (220.0, 90.0, 60.0)),
            collidable=True,
        ),
    ]


def _box_nodes_mill(tx: float, ty: float, tz: float, *, trunnion: bool = False) -> list[MachineNodeSpec]:
    nodes = [
        MachineNodeSpec(
            name="bed",
            role="bed",
            joint="fixed",
            fallback_box=((-tx * 0.6, -ty * 0.6, -260.0), (tx * 0.6, ty * 0.6, -80.0)),
            collidable=False,
        ),
        MachineNodeSpec(
            name="table",
            role="table",
            parent="bed",
            joint="linear_x",
            fallback_box=((-tx * 0.45, -ty * 0.45, -40.0), (tx * 0.45, ty * 0.45, 0.0)),
            collidable=True,
        ),
        MachineNodeSpec(
            name="spindle",
            role="spindle",
            parent="bed",
            joint="linear_z",
            fallback_box=((-60.0, -60.0, 60.0), (60.0, 60.0, tz)),
            collidable=True,
        ),
    ]
    if trunnion:
        nodes.append(
            MachineNodeSpec(
                name="trunnion",
                role="trunnion",
                parent="table",
                joint="rotary_a",
                fallback_box=((-180.0, -180.0, -60.0), (180.0, 180.0, -5.0)),
                collidable=True,
            )
        )
    return nodes


def get_industrial_machine_library() -> dict[str, MachineBuilderDefinition]:
    """Return 12 industrial CNC machine digital twins keyed by machine slug."""
    defs = [
        MachineBuilderDefinition(
            key="lathe_16a20f3_baltsystem",
            name="16A20F3 (Balt-System NC-210)",
            manufacturer="Krasny Proletary / Balt-System",
            kind=MachineKind.LATHE,
            default_postprocessor="baltsystem",
            spindle_max_rpm=2500,
            spindle_power_kw=11.0,
            live_tool_max_rpm=0,
            diameter_programming=True,
            supports_y_axis=False,
            turret_positions=8,
            rapid_rate_mm_min=10000.0,
            axis_limits=AxisLimits(x_min=-10.0, x_max=220.0, y_min=0.0, y_max=0.0, z_min=-710.0, z_max=150.0),
            motion_dynamics={"accel_xy_mm_s2": 1200.0, "accel_z_mm_s2": 1200.0, "tool_change_sec": 4.5, "spindle_accel_rpm_s": 900.0},
            chuck=ChuckSpec(outer_diameter=250.0, jaw_length=45.0, z_face=-55.0),
            nodes=_box_nodes_lathe(600.0, 125.0),
            collision_pairs=[("turret", "chuck")],
        ),
        MachineBuilderDefinition(
            key="baltsystem_nc310_3axis",
            name="VMC 850 (Balt-System NC-310)",
            manufacturer="Balt-System",
            kind=MachineKind.MILL_3AXIS,
            default_postprocessor="baltsystem",
            spindle_max_rpm=10000,
            spindle_power_kw=15.0,
            live_tool_max_rpm=10000,
            turret_positions=24,
            rapid_rate_mm_min=30000.0,
            axis_limits=AxisLimits(x_min=-425.0, x_max=425.0, y_min=-255.0, y_max=255.0, z_min=-200.0, z_max=350.0),
            motion_dynamics={"accel_xy_mm_s2": 3500.0, "accel_z_mm_s2": 3000.0, "tool_change_sec": 2.8, "spindle_accel_rpm_s": 4000.0},
            nodes=_box_nodes_mill(850.0, 510.0, 320.0),
            collision_pairs=[("spindle", "table")],
        ),
        MachineBuilderDefinition(
            key="haas_st20_lathe",
            name="Haas ST-20 Turning Center",
            manufacturer="Haas Automation",
            kind=MachineKind.LATHE,
            default_postprocessor="haas",
            spindle_max_rpm=4000,
            spindle_power_kw=14.9,
            live_tool_max_rpm=0,
            diameter_programming=True,
            supports_y_axis=False,
            turret_positions=12,
            rapid_rate_mm_min=24000.0,
            axis_limits=AxisLimits(x_min=-10.0, x_max=215.0, y_min=0.0, y_max=0.0, z_min=-533.0, z_max=150.0),
            motion_dynamics={"accel_xy_mm_s2": 2800.0, "accel_z_mm_s2": 2800.0, "tool_change_sec": 2.4, "spindle_accel_rpm_s": 1800.0},
            chuck=ChuckSpec(outer_diameter=210.0, jaw_length=42.0, z_face=-52.0),
            nodes=_box_nodes_lathe(560.0, 105.0),
            collision_pairs=[("turret", "chuck")],
        ),
        MachineBuilderDefinition(
            key="haas_sl30_turnmill",
            name="Haas SL-30 Turn-Mill",
            manufacturer="Haas Automation",
            kind=MachineKind.MILL_TURN,
            default_postprocessor="haas",
            spindle_max_rpm=3400,
            spindle_power_kw=22.4,
            live_tool_max_rpm=4000,
            diameter_programming=True,
            supports_c_axis=True,
            supports_polar_interpolation=True,
            turret_positions=12,
            rapid_rate_mm_min=24000.0,
            axis_limits=AxisLimits(x_min=-10.0, x_max=280.0, y_min=-50.0, y_max=50.0, z_min=-864.0, z_max=160.0),
            motion_dynamics={"accel_xy_mm_s2": 2500.0, "accel_z_mm_s2": 2500.0, "tool_change_sec": 2.8, "spindle_accel_rpm_s": 1500.0},
            chuck=ChuckSpec(outer_diameter=254.0, jaw_length=48.0, z_face=-58.0),
            nodes=_box_nodes_lathe(640.0, 127.0),
            collision_pairs=[("turret", "chuck")],
        ),
        MachineBuilderDefinition(
            key="haas_vf2_3axis",
            name="Haas VF-2 3-Axis VMC",
            manufacturer="Haas Automation",
            kind=MachineKind.MILL_3AXIS,
            default_postprocessor="haas",
            spindle_max_rpm=8100,
            spindle_power_kw=22.4,
            live_tool_max_rpm=8100,
            turret_positions=20,
            rapid_rate_mm_min=25400.0,
            axis_limits=AxisLimits(x_min=-381.0, x_max=381.0, y_min=-203.0, y_max=203.0, z_min=-250.0, z_max=350.0),
            motion_dynamics={"accel_xy_mm_s2": 3200.0, "accel_z_mm_s2": 2800.0, "tool_change_sec": 2.8, "spindle_accel_rpm_s": 3500.0},
            nodes=_box_nodes_mill(762.0, 406.0, 300.0),
            collision_pairs=[("spindle", "table")],
        ),
        MachineBuilderDefinition(
            key="haas_umc750_5axis",
            name="Haas UMC-750 5-Axis Trunnion",
            manufacturer="Haas Automation",
            kind=MachineKind.MILL_5AXIS,
            default_postprocessor="haas",
            spindle_max_rpm=8100,
            spindle_power_kw=22.4,
            live_tool_max_rpm=8100,
            supports_c_axis=True,
            supports_5axis_rtcp=True,
            five_axis_kinematics="BC_TABLE",
            turret_positions=40,
            rapid_rate_mm_min=30500.0,
            axis_limits=AxisLimits(x_min=-381.0, x_max=381.0, y_min=-254.0, y_max=254.0, z_min=-200.0, z_max=350.0, b_min=-35.0, b_max=120.0),
            motion_dynamics={"accel_xy_mm_s2": 3500.0, "accel_z_mm_s2": 3000.0, "tool_change_sec": 2.2, "spindle_accel_rpm_s": 4000.0},
            nodes=_box_nodes_mill(762.0, 508.0, 320.0, trunnion=True),
            collision_pairs=[("spindle", "trunnion")],
        ),
        MachineBuilderDefinition(
            key="dmg_ctx_beta_800",
            name="DMG MORI CTX beta 800 (Sinumerik 840D sl)",
            manufacturer="DMG MORI",
            kind=MachineKind.MILL_TURN,
            default_postprocessor="sinumerik",
            spindle_max_rpm=5000,
            spindle_power_kw=25.0,
            live_tool_max_rpm=6000,
            diameter_programming=True,
            supports_c_axis=True,
            supports_polar_interpolation=True,
            has_sub_spindle=True,
            turret_positions=16,
            rapid_rate_mm_min=30000.0,
            axis_limits=AxisLimits(x_min=-15.0, x_max=300.0, y_min=-60.0, y_max=60.0, z_min=-800.0, z_max=180.0, w_min=-650.0, w_max=200.0),
            motion_dynamics={"accel_xy_mm_s2": 4000.0, "accel_z_mm_s2": 3800.0, "tool_change_sec": 1.9, "spindle_accel_rpm_s": 2800.0},
            chuck=ChuckSpec(outer_diameter=250.0, jaw_length=48.0, z_face=-58.0),
            nodes=_box_nodes_lathe(700.0, 125.0),
            collision_pairs=[("turret", "chuck")],
        ),
        MachineBuilderDefinition(
            key="dmg_dmc_635_v",
            name="DMG MORI DMC 635 V (3-Axis)",
            manufacturer="DMG MORI",
            kind=MachineKind.MILL_3AXIS,
            default_postprocessor="sinumerik",
            spindle_max_rpm=12000,
            spindle_power_kw=20.0,
            live_tool_max_rpm=12000,
            turret_positions=20,
            rapid_rate_mm_min=36000.0,
            axis_limits=AxisLimits(x_min=-317.0, x_max=317.0, y_min=-255.0, y_max=255.0, z_min=-220.0, z_max=310.0),
            motion_dynamics={"accel_xy_mm_s2": 5000.0, "accel_z_mm_s2": 4200.0, "tool_change_sec": 1.8, "spindle_accel_rpm_s": 6000.0},
            nodes=_box_nodes_mill(635.0, 510.0, 290.0),
            collision_pairs=[("spindle", "table")],
        ),
        MachineBuilderDefinition(
            key="dmg_dmu_50_5axis",
            name="DMG MORI DMU 50 (5-Axis)",
            manufacturer="DMG MORI",
            kind=MachineKind.MILL_5AXIS,
            default_postprocessor="sinumerik",
            spindle_max_rpm=15000,
            spindle_power_kw=25.0,
            live_tool_max_rpm=15000,
            supports_c_axis=True,
            supports_5axis_rtcp=True,
            five_axis_kinematics="BC_TABLE",
            turret_positions=30,
            rapid_rate_mm_min=42000.0,
            axis_limits=AxisLimits(x_min=-250.0, x_max=250.0, y_min=-225.0, y_max=225.0, z_min=-180.0, z_max=280.0, b_min=-10.0, b_max=110.0),
            motion_dynamics={"accel_xy_mm_s2": 6000.0, "accel_z_mm_s2": 5000.0, "tool_change_sec": 1.6, "spindle_accel_rpm_s": 7000.0},
            nodes=_box_nodes_mill(500.0, 450.0, 260.0, trunnion=True),
            collision_pairs=[("spindle", "trunnion")],
        ),
        MachineBuilderDefinition(
            key="swiss_dual_ch_waitm",
            name="Swiss 2-Channel Turn-Mill (WAITM)",
            manufacturer="Generic Swiss",
            kind=MachineKind.MILL_TURN_MULTICHANNEL,
            default_postprocessor="fanuc",
            spindle_max_rpm=10000,
            spindle_power_kw=7.5,
            live_tool_max_rpm=8000,
            diameter_programming=True,
            supports_c_axis=True,
            supports_polar_interpolation=True,
            has_sub_spindle=True,
            channels=2,
            turret_positions=24,
            rapid_rate_mm_min=32000.0,
            axis_limits=AxisLimits(x_min=-5.0, x_max=90.0, y_min=-35.0, y_max=35.0, z_min=-220.0, z_max=90.0, w_min=-180.0, w_max=90.0),
            motion_dynamics={"accel_xy_mm_s2": 6500.0, "accel_z_mm_s2": 6500.0, "tool_change_sec": 0.9, "spindle_accel_rpm_s": 5500.0},
            chuck=ChuckSpec(outer_diameter=64.0, jaw_length=25.0, z_face=-30.0),
            nodes=_box_nodes_lathe(280.0, 32.0),
            collision_pairs=[("turret", "chuck")],
        ),
        MachineBuilderDefinition(
            key="okuma_mu5000v_5axis",
            name="Okuma MU-5000V (OSP-P300 5-Axis)",
            manufacturer="Okuma",
            kind=MachineKind.MILL_5AXIS,
            default_postprocessor="okuma",
            spindle_max_rpm=15000,
            spindle_power_kw=22.0,
            live_tool_max_rpm=15000,
            supports_c_axis=True,
            supports_5axis_rtcp=True,
            five_axis_kinematics="AC_TABLE",
            turret_positions=32,
            rapid_rate_mm_min=40000.0,
            axis_limits=AxisLimits(x_min=-381.0, x_max=381.0, y_min=-230.0, y_max=230.0, z_min=-200.0, z_max=310.0, a_min=-120.0, a_max=30.0),
            motion_dynamics={"accel_xy_mm_s2": 5500.0, "accel_z_mm_s2": 4800.0, "tool_change_sec": 1.7, "spindle_accel_rpm_s": 6500.0},
            nodes=_box_nodes_mill(762.0, 460.0, 290.0, trunnion=True),
            collision_pairs=[("spindle", "trunnion")],
        ),
        MachineBuilderDefinition(
            key="mazak_integrex_i200",
            name="Mazak INTEGREX i-200 (SmoothX)",
            manufacturer="Yamazaki Mazak",
            kind=MachineKind.MILL_TURN,
            default_postprocessor="mazak",
            spindle_max_rpm=5000,
            spindle_power_kw=22.0,
            live_tool_max_rpm=12000,
            diameter_programming=True,
            supports_c_axis=True,
            supports_polar_interpolation=True,
            supports_5axis_rtcp=True,
            five_axis_kinematics="B_HEAD_TURNMILL",
            has_sub_spindle=True,
            turret_positions=36,
            rapid_rate_mm_min=38000.0,
            axis_limits=AxisLimits(x_min=-20.0, x_max=380.0, y_min=-125.0, y_max=125.0, z_min=-1000.0, z_max=200.0, b_min=-30.0, b_max=210.0, w_min=-800.0, w_max=200.0),
            motion_dynamics={"accel_xy_mm_s2": 4800.0, "accel_z_mm_s2": 4500.0, "tool_change_sec": 1.5, "spindle_accel_rpm_s": 4000.0},
            chuck=ChuckSpec(outer_diameter=210.0, jaw_length=45.0, z_face=-56.0),
            nodes=_box_nodes_lathe(760.0, 105.0),
            collision_pairs=[("turret", "chuck")],
        ),
        MachineBuilderDefinition(
            key="dmg_dmu_200_gantry_5axis",
            name="DMG MORI DMU 200 Gantry (5-Axis Large-Envelope)",
            manufacturer="DMG MORI",
            kind=MachineKind.MILL_5AXIS,
            default_postprocessor="sinumerik",
            spindle_max_rpm=14000,
            spindle_power_kw=35.0,
            live_tool_max_rpm=14000,
            supports_c_axis=True,
            supports_5axis_rtcp=True,
            five_axis_kinematics="AC_TABLE",
            turret_positions=60,
            rapid_rate_mm_min=32000.0,
            axis_limits=AxisLimits(
                x_min=-1200.0, x_max=1200.0, y_min=-1200.0, y_max=1200.0,
                z_min=-1200.0, z_max=1200.0, a_min=-110.0, a_max=110.0,
            ),
            motion_dynamics={"accel_xy_mm_s2": 2400.0, "accel_z_mm_s2": 2200.0, "tool_change_sec": 3.5, "spindle_accel_rpm_s": 4200.0},
            nodes=_box_nodes_mill(2400.0, 2400.0, 1000.0, trunnion=True),
            collision_pairs=[("spindle", "trunnion")],
        ),
        MachineBuilderDefinition(
            key="okuma_mcr_gantry_5axis",
            name="Okuma MCR-A5CII Heavy Gantry (5-Axis Large-Envelope)",
            manufacturer="Okuma",
            kind=MachineKind.MILL_5AXIS,
            default_postprocessor="okuma",
            spindle_max_rpm=10000,
            spindle_power_kw=37.0,
            live_tool_max_rpm=10000,
            supports_c_axis=True,
            supports_5axis_rtcp=True,
            five_axis_kinematics="AC_TABLE",
            turret_positions=80,
            rapid_rate_mm_min=24000.0,
            axis_limits=AxisLimits(
                x_min=-2100.0, x_max=2100.0, y_min=-2100.0, y_max=2100.0,
                z_min=-1500.0, z_max=1500.0, a_min=-110.0, a_max=110.0,
            ),
            motion_dynamics={"accel_xy_mm_s2": 1600.0, "accel_z_mm_s2": 1500.0, "tool_change_sec": 4.5, "spindle_accel_rpm_s": 2800.0},
            nodes=_box_nodes_mill(4200.0, 4200.0, 1500.0, trunnion=True),
            collision_pairs=[("spindle", "trunnion")],
        ),
        MachineBuilderDefinition(
            key="okuma_mcr_gantry_3axis",
            name="Okuma MCR-A5CII Double-Column Gantry (3-Axis)",
            manufacturer="Okuma",
            kind=MachineKind.MILL_3AXIS,
            default_postprocessor="okuma",
            spindle_max_rpm=8000,
            spindle_power_kw=30.0,
            live_tool_max_rpm=8000,
            turret_positions=50,
            rapid_rate_mm_min=24000.0,
            axis_limits=AxisLimits(
                x_min=-1500.0, x_max=1500.0, y_min=-1000.0, y_max=1000.0,
                z_min=-600.0, z_max=600.0,
            ),
            motion_dynamics={"accel_xy_mm_s2": 1800.0, "accel_z_mm_s2": 1600.0, "tool_change_sec": 4.2, "spindle_accel_rpm_s": 3000.0},
            nodes=_box_nodes_mill(3000.0, 2000.0, 600.0),
            collision_pairs=[("spindle", "table")],
        ),
    ]
    return {d.key: d for d in defs}


def export_machine_library_yaml(out_dir: str | Path) -> list[Path]:
    """Serialize all 12 industrial machine digital twins as standalone YAML files."""
    if _yaml is None:
        raise RuntimeError("PyYAML is required to export machine library YAML files")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for key, defn in get_industrial_machine_library().items():
        fp = out / f"{key}.yaml"
        fp.write_text(_yaml.safe_dump(defn.model_dump(mode="json"), sort_keys=False, allow_unicode=True), encoding="utf-8")
        written.append(fp)
    return written


def export_machine_enclosure_step(
    machine_key: str,
    out_path: str | Path,
    *,
    defn: Optional[MachineBuilderDefinition] = None,
) -> Path:
    """Export a simplified STEP enclosure solid matching a machine's working envelope."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    m = defn or get_industrial_machine_library()[machine_key]
    lim = m.axis_limits
    w = max(200.0, (lim.x_max - lim.x_min) + 220.0)
    d = max(200.0, (lim.y_max - lim.y_min) + 240.0)
    h = max(200.0, (lim.z_max - lim.z_min) + 180.0)
    box = BRepPrimAPI_MakeBox(gp_Pnt(-w * 0.5, -d * 0.5, -h * 0.5), gp_Pnt(w * 0.5, d * 0.5, h * 0.5)).Shape()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(box, STEPControl_AsIs)
    status = writer.Write(str(target))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to write machine STEP enclosure: {target}")
    return target


__all__ = [
    "export_machine_enclosure_step",
    "export_machine_library_yaml",
    "get_industrial_machine_library",
]
