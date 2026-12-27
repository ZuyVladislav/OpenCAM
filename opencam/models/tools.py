"""CNC tool library and cutting condition models."""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from .materials import MaterialSpec, get_material


class HolderSpec(BaseModel):
    """Tool holder / collet chuck definition (BT40, SK40, HSK-A63, VDI30, BMT55)."""

    id: str
    name: str
    taper: str = "BT40"  # BT40 | SK40 | HSK-A63 | VDI30 | BMT55
    gauge_length_mm: float = Field(default=65.0, gt=10.0)
    body_diameter_mm: float = Field(default=42.0, gt=8.0)
    collet_diameter_mm: float = Field(default=28.0, gt=4.0)
    max_rpm: int = Field(default=12000, gt=500)


def default_holder_library() -> list[HolderSpec]:
    """Built-in industrial tool holder & turret block catalog."""
    return [
        HolderSpec(id="H_BT40_ER32", name="BT40 ER32 Collet Chuck L70", taper="BT40", gauge_length_mm=70.0, body_diameter_mm=50.0, collet_diameter_mm=32.0, max_rpm=12000),
        HolderSpec(id="H_HSK63_SHRINK", name="HSK-A63 Shrink-Fit Slim L85", taper="HSK-A63", gauge_length_mm=85.0, body_diameter_mm=44.0, collet_diameter_mm=22.0, max_rpm=20000),
        HolderSpec(id="H_VDI30_OD", name="VDI30 Radial Turning Holder 25x25", taper="VDI30", gauge_length_mm=52.0, body_diameter_mm=38.0, collet_diameter_mm=25.0, max_rpm=6000),
        HolderSpec(id="H_BMT55_LIVE_AX", name="BMT55 Axial Live Tool ER25", taper="BMT55", gauge_length_mm=68.0, body_diameter_mm=46.0, collet_diameter_mm=26.0, max_rpm=6000),
        HolderSpec(id="H_BMT55_LIVE_RAD", name="BMT55 Radial Live Tool ER25", taper="BMT55", gauge_length_mm=62.0, body_diameter_mm=48.0, collet_diameter_mm=26.0, max_rpm=6000),
    ]


class ToolCategory(str, Enum):
    TURNING_ROUGH = "turning_rough"
    TURNING_FINISH = "turning_finish"
    GROOVING = "grooving"
    PARTING = "parting"
    THREADING = "threading"
    BORING = "boring"
    DRILL = "drill"
    TAP = "tap"
    ENDMILL = "endmill"
    BALLMILL = "ballmill"
    ENGRAVER = "engraver"


class CuttingConditions(BaseModel):
    """Spindle speed, feedrate, Kienzle cutting force/power diagnostics, and coolant parameters."""

    use_css: bool = True
    material_key: str = "steel_45"
    surface_speed_m_min: float = Field(default=210.0, gt=0.0)
    rpm: int = Field(default=1200, gt=0)
    max_rpm: int = Field(default=3000, gt=0)
    feed_per_rev: float = Field(default=0.2, gt=0.0)
    fz_mm_tooth: float = Field(default=0.0, ge=0.0)
    feed_per_min: float = Field(default=300.0, gt=0.0)
    feed_mode: str = Field(default="G99", description="G99 (mm/rev) or G98 (mm/min)")
    plunge_feed_per_min: float = Field(default=120.0, gt=0.0)
    coolant: str = Field(default="flood", description="flood | mist | off")
    spindle_dir: str = Field(default="CW", description="CW | CCW")
    mrr_cm3_min: float = Field(default=0.0, ge=0.0, description="Material removal rate Q (cm^3/min)")
    cutting_force_n: float = Field(default=0.0, ge=0.0, description="Tangential cutting force Fc (N)")
    cutting_power_kw: float = Field(default=0.0, ge=0.0, description="Required spindle power Pc (kW)")
    torque_nm: float = Field(default=0.0, ge=0.0, description="Spindle torque Mt (N*m)")
    spindle_power_limit_kw: float = Field(default=18.5, gt=0.0)
    power_utilization_pct: float = Field(default=0.0, ge=0.0)
    spindle_overload: bool = False
    torque_limit_nm: float = Field(default=0.0, ge=0.0)
    torque_overload: bool = False
    recommended_ap_mm: Optional[float] = None
    recommended_ae_mm: Optional[float] = None
    recommended_fz_mm: Optional[float] = None
    derated: bool = False
    warnings: list[str] = Field(default_factory=list)


class ToolSpec(BaseModel):
    """Unified cutting tool definition for turning, drilling, and milling."""

    id: str
    number: int = Field(ge=1, le=99)
    offset: int = Field(ge=1, le=99)
    turret_station: int = Field(default=1, ge=1, le=24)
    name: str
    category: ToolCategory
    live_tool: bool = False
    diameter: float = Field(default=10.0, gt=0.0, description="Tool diameter (mm) for drills/mills")
    nose_radius: float = Field(default=0.4, ge=0.0, description="Insert nose radius Re (mm)")
    width: float = Field(default=2.0, gt=0.0, description="Grooving insert width (mm)")
    flutes: int = Field(default=2, ge=1)
    tip_angle_deg: float = Field(default=118.0, gt=0.0, lt=180.0, description="Drill/engraver point angle")
    lead_angle_deg: float = Field(default=95.0, description="Turning insert entering angle Kr")
    clearance_angle_deg: float = Field(default=5.0)
    thread_angle_deg: float = Field(default=60.0)
    flute_length: float = Field(default=30.0, gt=0.0)
    overall_length: float = Field(default=65.0, gt=0.0)
    holder_size: float = Field(default=25.0, gt=0.0)
    holder_id: Optional[str] = Field(default=None, description="Optional linked HolderSpec ID")
    hand: str = Field(default="R", description="R | L | N")
    default_vc: float = Field(default=200.0, gt=0.0)
    default_feed: float = Field(default=0.18, gt=0.0)
    comment: Optional[str] = None

    @property
    def tip_height(self) -> float:
        """Drill point cone height h = (D / 2) / tan(angle / 2)."""
        if self.category != ToolCategory.DRILL:
            return 0.0
        half_rad = math.radians(self.tip_angle_deg / 2.0)
        return round((self.diameter / 2.0) / max(math.tan(half_rad), 1e-4), 4)


def _kienzle_power_check(
    kc1_1: float,
    mc: float,
    hm_mm: float,
    mrr_cm3_min: float,
    vc_m_min: float,
    rpm: int,
    spindle_power_kw: float,
    efficiency: float = 0.82,
    torque_limit_nm: float = 0.0,
) -> tuple[float, float, float, float, bool, list[str]]:
    """Compute Kienzle cutting force Fc (N), spindle power Pc (kW), torque Mt (Nm), and overload flags."""
    hm = max(hm_mm, 0.015)
    kc = kc1_1 * (hm ** (-mc))
    # Pc = (Q [cm^3/min] * kc [N/mm^2]) / (60000 * eta)
    pc_kw = (max(mrr_cm3_min, 0.0) * kc) / (60000.0 * max(efficiency, 0.4))
    fc_n = (pc_kw * efficiency * 60000.0) / max(vc_m_min, 1.0)
    torque = (9549.3 * pc_kw) / max(float(rpm), 1.0)
    util_pct = (100.0 * pc_kw) / max(spindle_power_kw, 0.5)
    power_ovl = pc_kw > spindle_power_kw
    torque_ovl = torque_limit_nm > 0.0 and torque > torque_limit_nm
    overload = power_ovl or torque_ovl
    warns: list[str] = []
    if power_ovl:
        warns.append(
            f"SPINDLE OVERLOAD: required {pc_kw:.2f} kW exceeds machine limit {spindle_power_kw:.1f} kW ({util_pct:.0f}%)"
        )
    elif util_pct > 85.0:
        warns.append(f"High spindle load: {pc_kw:.2f} kW ({util_pct:.0f}% of {spindle_power_kw:.1f} kW)")
    if torque_ovl:
        warns.append(
            f"TORQUE OVERLOAD: required {torque:.1f} Nm exceeds spindle limit {torque_limit_nm:.1f} Nm"
        )
    return (
        round(fc_n, 1),
        round(pc_kw, 3),
        round(torque, 2),
        round(util_pct, 1),
        overload,
        warns,
    )


def compute_cutting_conditions(
    tool: ToolSpec,
    material: str = "steel_45",
    diameter_mm: Optional[float] = None,
    max_rpm: int = 3000,
    vc_override: Optional[float] = None,
    feed_override: Optional[float] = None,
    rpm_override: Optional[int] = None,
    ap_mm: float = 2.0,
    ae_mm: Optional[float] = None,
    spindle_power_kw: float = 18.5,
    spindle_torque_limit_nm: float = 0.0,
    material_spec: Optional[MaterialSpec] = None,
) -> CuttingConditions:
    """Compute realistic CNC cutting speeds, feeds, and Kienzle cutting force/power diagnostics."""
    mat = material_spec if material_spec is not None else get_material(material)
    vc = vc_override if vc_override is not None else round(tool.default_vc * mat.vc_factor, 1)

    if tool.category in {
        ToolCategory.TURNING_ROUGH,
        ToolCategory.TURNING_FINISH,
        ToolCategory.GROOVING,
        ToolCategory.PARTING,
        ToolCategory.BORING,
    }:
        feed = feed_override if feed_override is not None else round(tool.default_feed * mat.feed_factor, 3)
        ref_d = max(diameter_mm or 30.0, 5.0)
        est_rpm = min(max_rpm, max(100, int(round((1000.0 * vc) / (math.pi * ref_d)))))
        rpm = rpm_override or est_rpm
        # Q = ap * f * Vc [cm^3/min]
        ap_eff = tool.width if tool.category in {ToolCategory.GROOVING, ToolCategory.PARTING} else max(ap_mm, 0.2)
        mrr = round(ap_eff * feed * vc, 2)
        hm = feed * math.sin(math.radians(max(20.0, min(90.0, tool.lead_angle_deg))))
        fc, pc, mt, util, ovl, warns = _kienzle_power_check(
            mat.kc1_1_mpa,
            mat.mc_exponent,
            hm,
            mrr,
            vc,
            rpm,
            spindle_power_kw,
            torque_limit_nm=spindle_torque_limit_nm,
        )
        t_ovl = spindle_torque_limit_nm > 0.0 and mt > spindle_torque_limit_nm
        return CuttingConditions(
            use_css=True,
            material_key=mat.key,
            surface_speed_m_min=vc,
            rpm=rpm,
            max_rpm=max_rpm,
            feed_per_rev=feed,
            fz_mm_tooth=feed,
            feed_per_min=round(rpm * feed, 1),
            feed_mode="G99",
            plunge_feed_per_min=round(rpm * feed * 0.5, 1),
            coolant=mat.recommended_coolant,
            mrr_cm3_min=mrr,
            cutting_force_n=fc,
            cutting_power_kw=pc,
            torque_nm=mt,
            spindle_power_limit_kw=spindle_power_kw,
            power_utilization_pct=util,
            spindle_overload=ovl,
            torque_limit_nm=spindle_torque_limit_nm,
            torque_overload=t_ovl,
            recommended_ap_mm=round(ap_eff, 2),
            recommended_fz_mm=feed,
            warnings=warns,
        )

    if tool.category in {ToolCategory.THREADING, ToolCategory.TAP}:
        rpm = rpm_override or min(1000, max_rpm)
        pitch = feed_override if feed_override is not None else 1.5
        mrr = round(0.18 * pitch * pitch * vc, 2)
        fc, pc, mt, util, ovl, warns = _kienzle_power_check(
            mat.kc1_1_mpa, mat.mc_exponent, 0.15, mrr, vc, rpm, spindle_power_kw
        )
        return CuttingConditions(
            use_css=False,
            material_key=mat.key,
            surface_speed_m_min=vc,
            rpm=rpm,
            max_rpm=max_rpm,
            feed_per_rev=pitch,
            fz_mm_tooth=pitch,
            feed_per_min=round(rpm * pitch, 1),
            feed_mode="G99",
            coolant=mat.recommended_coolant,
            mrr_cm3_min=mrr,
            cutting_force_n=fc,
            cutting_power_kw=pc,
            torque_nm=mt,
            spindle_power_limit_kw=spindle_power_kw,
            power_utilization_pct=util,
            spindle_overload=ovl,
            warnings=warns,
        )

    if tool.category == ToolCategory.DRILL:
        d = max(tool.diameter, 1.0)
        calc_rpm = min(max_rpm, max(200, int(round((1000.0 * vc) / (math.pi * d)))))
        rpm = rpm_override or calc_rpm
        feed_rev = feed_override if feed_override is not None else round(tool.default_feed * mat.feed_factor, 3)
        feed_min = round(rpm * feed_rev, 1)
        mrr = round((math.pi * d * d / 4.0) * feed_min / 1000.0, 2)
        hm = (feed_rev / 2.0) * math.sin(math.radians(tool.tip_angle_deg / 2.0))
        fc, pc, mt, util, ovl, warns = _kienzle_power_check(
            mat.kc1_1_mpa, mat.mc_exponent, hm, mrr, vc, rpm, spindle_power_kw
        )
        return CuttingConditions(
            use_css=False,
            material_key=mat.key,
            surface_speed_m_min=vc,
            rpm=rpm,
            max_rpm=max_rpm,
            feed_per_rev=feed_rev,
            fz_mm_tooth=round(feed_rev / max(tool.flutes, 2), 4),
            feed_per_min=feed_min,
            feed_mode="G99",
            coolant=mat.recommended_coolant,
            mrr_cm3_min=mrr,
            cutting_force_n=fc,
            cutting_power_kw=pc,
            torque_nm=mt,
            spindle_power_limit_kw=spindle_power_kw,
            power_utilization_pct=util,
            spindle_overload=ovl,
            warnings=warns,
        )

    # Milling / Engraving (live tool or vertical mill)
    d = max(tool.diameter, 0.3)
    calc_rpm = min(max_rpm, max(500, int(round((1000.0 * vc) / (math.pi * d)))))
    rpm = rpm_override or calc_rpm
    if feed_override is not None:
        feed_min = feed_override
        fz = round(feed_min / max(rpm * tool.flutes, 1), 4)
    else:
        fz = round(tool.default_feed * mat.feed_factor, 4)
        feed_min = round(rpm * fz * tool.flutes, 1)
    ae = ae_mm if ae_mm is not None else round(d * 0.4, 2)
    mrr = round((max(ap_mm, 0.1) * max(ae, 0.1) * feed_min) / 1000.0, 2)
    hm = fz * math.sqrt(min(1.0, max(ae, 0.05) / d))
    fc, pc, mt, util, ovl, warns = _kienzle_power_check(
        mat.kc1_1_mpa,
        mat.mc_exponent,
        hm,
        mrr,
        vc,
        rpm,
        spindle_power_kw,
        torque_limit_nm=spindle_torque_limit_nm,
    )
    t_ovl = spindle_torque_limit_nm > 0.0 and mt > spindle_torque_limit_nm
    return CuttingConditions(
        use_css=False,
        material_key=mat.key,
        surface_speed_m_min=vc,
        rpm=rpm,
        max_rpm=max_rpm,
        feed_per_rev=round(feed_min / max(rpm, 1), 4),
        fz_mm_tooth=fz,
        feed_per_min=feed_min,
        feed_mode="G98",
        plunge_feed_per_min=max(40.0, round(feed_min * 0.45, 1)),
        coolant=mat.recommended_coolant,
        mrr_cm3_min=mrr,
        cutting_force_n=fc,
        cutting_power_kw=pc,
        torque_nm=mt,
        spindle_power_limit_kw=spindle_power_kw,
        power_utilization_pct=util,
        spindle_overload=ovl,
        torque_limit_nm=spindle_torque_limit_nm,
        torque_overload=t_ovl,
        recommended_ap_mm=round(max(ap_mm, 0.1), 2),
        recommended_ae_mm=round(max(ae, 0.1), 2),
        recommended_fz_mm=fz,
        warnings=warns,
    )


def recommend_safe_cutting_conditions(
    tool: ToolSpec,
    material: str = "steel_45",
    *,
    diameter_mm: Optional[float] = None,
    max_rpm: int = 3000,
    ap_mm: float = 2.0,
    ae_mm: Optional[float] = None,
    spindle_power_kw: float = 18.5,
    spindle_torque_limit_nm: float = 0.0,
    target_util_pct: float = 82.0,
) -> CuttingConditions:
    """Auto-calculate safe Vc/fz/ap/ae/n/F clamped within target spindle power & torque envelope."""
    base = compute_cutting_conditions(
        tool,
        material=material,
        diameter_mm=diameter_mm,
        max_rpm=max_rpm,
        ap_mm=ap_mm,
        ae_mm=ae_mm,
        spindle_power_kw=spindle_power_kw,
        spindle_torque_limit_nm=spindle_torque_limit_nm,
    )
    need_derate = (
        base.power_utilization_pct > target_util_pct
        or base.torque_overload
        or (spindle_torque_limit_nm > 0.0 and base.torque_nm > spindle_torque_limit_nm * (target_util_pct / 100.0))
    )
    if not need_derate:
        return base

    ratio_p = (target_util_pct / max(base.power_utilization_pct, 1.0)) if base.power_utilization_pct > target_util_pct else 1.0
    ratio_t = (
        (spindle_torque_limit_nm * (target_util_pct / 100.0)) / max(base.torque_nm, 0.1)
        if spindle_torque_limit_nm > 0.0 and base.torque_nm > spindle_torque_limit_nm * (target_util_pct / 100.0)
        else 1.0
    )
    scale = max(0.15, min(0.95, min(ratio_p, ratio_t)))
    safe_ap = max(0.25, round(ap_mm * scale, 2))
    safe_ae = round(ae_mm * scale, 2) if ae_mm is not None else None
    if ae_mm is not None and safe_ap < 0.5:
        safe_ap = max(0.3, round(ap_mm * math.sqrt(scale), 2))
        safe_ae = max(0.2, round(ae_mm * math.sqrt(scale), 2))

    rec = compute_cutting_conditions(
        tool,
        material=material,
        diameter_mm=diameter_mm,
        max_rpm=max_rpm,
        ap_mm=safe_ap,
        ae_mm=safe_ae,
        spindle_power_kw=spindle_power_kw,
        spindle_torque_limit_nm=spindle_torque_limit_nm,
    )
    rec.derated = True
    rec.recommended_ap_mm = safe_ap
    if safe_ae is not None:
        rec.recommended_ae_mm = safe_ae
    rec.warnings.append(
        f"Auto-derated cutting depth ap {ap_mm:.2f} -> {safe_ap:.2f} mm to keep spindle load <= {target_util_pct:.0f}%"
    )
    return rec


def default_turnmill_tool_library() -> list[ToolSpec]:
    """Standard 10-tool mill-turn turret kit (drills, turning, grooving, threading, live mills)."""
    return [
        ToolSpec(
            id="T01_DRILL_5",
            number=1,
            offset=1,
            turret_station=1,
            name="Twist Drill D5.0",
            category=ToolCategory.DRILL,
            diameter=5.0,
            tip_angle_deg=118.0,
            flute_length=70.0,
            overall_length=105.0,
            default_vc=45.0,
            default_feed=0.10,
            comment="5mm Twist Drill",
        ),
        ToolSpec(
            id="T02_DRILL_18",
            number=2,
            offset=2,
            turret_station=2,
            name="Core Drill D18.0 (140 deg)",
            category=ToolCategory.DRILL,
            diameter=18.0,
            tip_angle_deg=140.0,
            flute_length=45.0,
            overall_length=85.0,
            default_vc=75.0,
            default_feed=0.14,
            comment="18mm Carbide Drill 140deg",
        ),
        ToolSpec(
            id="T03_OD_ROUGH",
            number=3,
            offset=3,
            turret_station=3,
            name="CNMG120408 Roughing OD",
            category=ToolCategory.TURNING_ROUGH,
            nose_radius=0.8,
            lead_angle_deg=95.0,
            holder_size=25.0,
            default_vc=210.0,
            default_feed=0.22,
            comment="CNMG120408 R Rough OD",
        ),
        ToolSpec(
            id="T04_OD_FINISH",
            number=4,
            offset=4,
            turret_station=4,
            name="VNMG160404 Finishing OD",
            category=ToolCategory.TURNING_FINISH,
            nose_radius=0.4,
            lead_angle_deg=93.0,
            holder_size=25.0,
            default_vc=260.0,
            default_feed=0.10,
            comment="VNMG160404 R Finish OD",
        ),
        ToolSpec(
            id="T05_ENDMILL_10",
            number=5,
            offset=5,
            turret_station=5,
            name="Endmill D10.0 Z4 Live",
            category=ToolCategory.ENDMILL,
            live_tool=True,
            diameter=10.0,
            flutes=4,
            flute_length=26.0,
            overall_length=72.0,
            default_vc=125.0,
            default_feed=0.06,
            comment="10mm 4F Endmill",
        ),
        ToolSpec(
            id="T06_ENGRAVE_03",
            number=6,
            offset=6,
            turret_station=6,
            name="Engraver V-Bit D0.3 60deg Live",
            category=ToolCategory.ENGRAVER,
            live_tool=True,
            diameter=0.3,
            flutes=2,
            tip_angle_deg=60.0,
            flute_length=12.0,
            overall_length=50.0,
            default_vc=40.0,
            default_feed=0.018,
            comment="0.3mm V-Engraver",
        ),
        ToolSpec(
            id="T07_GROOVE_2",
            number=7,
            offset=7,
            turret_station=7,
            name="Grooving Insert W2.0 Re0.2",
            category=ToolCategory.GROOVING,
            width=2.0,
            nose_radius=0.2,
            holder_size=25.0,
            default_vc=130.0,
            default_feed=0.08,
            comment="W2.0 Re0.2 Grooving",
        ),
        ToolSpec(
            id="T08_THREAD_60",
            number=8,
            offset=8,
            turret_station=8,
            name="Metric 60deg Threading OD",
            category=ToolCategory.THREADING,
            nose_radius=0.15,
            thread_angle_deg=60.0,
            holder_size=25.0,
            default_vc=85.0,
            default_feed=1.5,
            comment="60deg External Threading",
        ),
        ToolSpec(
            id="T09_BORING_12",
            number=9,
            offset=9,
            turret_station=9,
            name="Boring Bar D12 CCMT060204",
            category=ToolCategory.BORING,
            diameter=12.0,
            nose_radius=0.4,
            flute_length=45.0,
            overall_length=95.0,
            default_vc=180.0,
            default_feed=0.12,
            comment="D12 Internal Boring Bar",
        ),
        ToolSpec(
            id="T10_BALLMILL_6",
            number=10,
            offset=10,
            turret_station=10,
            name="Ballnose Mill D6.0 Z2 Live",
            category=ToolCategory.BALLMILL,
            live_tool=True,
            diameter=6.0,
            flutes=2,
            flute_length=20.0,
            overall_length=64.0,
            default_vc=110.0,
            default_feed=0.04,
            comment="6mm Ballnose Endmill",
        ),
        ToolSpec(
            id="T11_PARTING_3",
            number=11,
            offset=11,
            turret_station=11,
            name="Parting Blade W3.0 Re0.2",
            category=ToolCategory.PARTING,
            width=3.0,
            nose_radius=0.2,
            holder_size=25.0,
            default_vc=120.0,
            default_feed=0.08,
            comment="W3.0 Parting Cutoff",
        ),
        ToolSpec(
            id="T12_TAP_M8",
            number=12,
            offset=12,
            turret_station=12,
            name="Rigid Tap M8x1.25",
            category=ToolCategory.TAP,
            diameter=8.0,
            default_vc=18.0,
            default_feed=1.25,
            comment="M8x1.25 Rigid Tap",
        ),
    ]


def default_mill_tool_library() -> list[ToolSpec]:
    """Standard 3-axis vertical milling center tool kit."""
    return [
        ToolSpec(
            id="M01_FACE_50",
            number=1,
            offset=1,
            turret_station=1,
            name="Face Mill D50 Z5",
            category=ToolCategory.ENDMILL,
            live_tool=True,
            diameter=50.0,
            flutes=5,
            flute_length=12.0,
            overall_length=55.0,
            default_vc=220.0,
            default_feed=0.10,
        ),
        ToolSpec(
            id="M02_ENDMILL_12",
            number=2,
            offset=2,
            turret_station=2,
            name="Endmill D12 Z4",
            category=ToolCategory.ENDMILL,
            live_tool=True,
            diameter=12.0,
            flutes=4,
            flute_length=30.0,
            overall_length=75.0,
            default_vc=140.0,
            default_feed=0.06,
        ),
        ToolSpec(
            id="M03_BALL_6",
            number=3,
            offset=3,
            turret_station=3,
            name="Ballnose D6 Z2",
            category=ToolCategory.BALLMILL,
            live_tool=True,
            diameter=6.0,
            flutes=2,
            flute_length=20.0,
            overall_length=65.0,
            default_vc=120.0,
            default_feed=0.04,
        ),
        ToolSpec(
            id="M04_DRILL_8",
            number=4,
            offset=4,
            turret_station=4,
            name="Carbide Drill D8.0",
            category=ToolCategory.DRILL,
            live_tool=True,
            diameter=8.0,
            flutes=2,
            tip_angle_deg=140.0,
            flute_length=40.0,
            overall_length=80.0,
            default_vc=80.0,
            default_feed=0.12,
        ),
        ToolSpec(
            id="M05_ENGRAVE_03",
            number=5,
            offset=5,
            turret_station=5,
            name="V-Engraver D0.3 60deg",
            category=ToolCategory.ENGRAVER,
            live_tool=True,
            diameter=0.3,
            flutes=2,
            tip_angle_deg=60.0,
            flute_length=12.0,
            overall_length=50.0,
            default_vc=45.0,
            default_feed=0.02,
        ),
    ]
