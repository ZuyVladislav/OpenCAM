"""CNC tool library and cutting condition models."""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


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
    """Spindle speed, feedrate, and coolant parameters."""

    use_css: bool = True
    surface_speed_m_min: float = Field(default=210.0, gt=0.0)
    rpm: int = Field(default=1200, gt=0)
    max_rpm: int = Field(default=3000, gt=0)
    feed_per_rev: float = Field(default=0.2, gt=0.0)
    feed_per_min: float = Field(default=300.0, gt=0.0)
    feed_mode: str = Field(default="G99", description="G99 (mm/rev) or G98 (mm/min)")
    plunge_feed_per_min: float = Field(default=120.0, gt=0.0)
    coolant: str = Field(default="flood", description="flood | mist | off")
    spindle_dir: str = Field(default="CW", description="CW | CCW")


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


def compute_cutting_conditions(
    tool: ToolSpec,
    material: str = "steel_45",
    diameter_mm: Optional[float] = None,
    max_rpm: int = 3000,
    vc_override: Optional[float] = None,
    feed_override: Optional[float] = None,
    rpm_override: Optional[int] = None,
) -> CuttingConditions:
    """Compute realistic CNC cutting speeds and feeds for common engineering materials."""
    mat_factor = {
        "steel_45": 1.0,
        "steel_40x": 0.9,
        "stainless_304": 0.65,
        "aluminum_6061": 2.4,
        "brass_ls59": 1.8,
        "titanium_ti6al4v": 0.35,
    }.get(material.lower(), 1.0)

    vc = vc_override if vc_override is not None else round(tool.default_vc * mat_factor, 1)

    if tool.category in {
        ToolCategory.TURNING_ROUGH,
        ToolCategory.TURNING_FINISH,
        ToolCategory.GROOVING,
        ToolCategory.PARTING,
        ToolCategory.BORING,
    }:
        feed = feed_override if feed_override is not None else tool.default_feed
        ref_d = max(diameter_mm or 30.0, 5.0)
        est_rpm = min(max_rpm, max(100, int(round((1000.0 * vc) / (math.pi * ref_d)))))
        return CuttingConditions(
            use_css=True,
            surface_speed_m_min=vc,
            rpm=rpm_override or est_rpm,
            max_rpm=max_rpm,
            feed_per_rev=feed,
            feed_per_min=round(est_rpm * feed, 1),
            feed_mode="G99",
            plunge_feed_per_min=round(est_rpm * feed * 0.5, 1),
        )

    if tool.category in {ToolCategory.THREADING, ToolCategory.TAP}:
        rpm = rpm_override or min(1000, max_rpm)
        pitch = feed_override if feed_override is not None else 1.5
        return CuttingConditions(
            use_css=False,
            surface_speed_m_min=vc,
            rpm=rpm,
            max_rpm=max_rpm,
            feed_per_rev=pitch,
            feed_per_min=round(rpm * pitch, 1),
            feed_mode="G99",
        )

    if tool.category == ToolCategory.DRILL:
        d = max(tool.diameter, 1.0)
        calc_rpm = min(max_rpm, max(200, int(round((1000.0 * vc) / (math.pi * d)))))
        rpm = rpm_override or calc_rpm
        feed_rev = feed_override if feed_override is not None else tool.default_feed
        return CuttingConditions(
            use_css=False,
            surface_speed_m_min=vc,
            rpm=rpm,
            max_rpm=max_rpm,
            feed_per_rev=feed_rev,
            feed_per_min=round(rpm * feed_rev, 1),
            feed_mode="G99",
        )

    # Milling / Engraving (live tool or vertical mill)
    d = max(tool.diameter, 0.3)
    calc_rpm = min(max_rpm, max(500, int(round((1000.0 * vc) / (math.pi * d)))))
    rpm = rpm_override or calc_rpm
    if feed_override is not None:
        feed_min = feed_override
    else:
        fz = tool.default_feed
        feed_min = round(rpm * fz * tool.flutes, 1)
    return CuttingConditions(
        use_css=False,
        surface_speed_m_min=vc,
        rpm=rpm,
        max_rpm=max_rpm,
        feed_per_rev=round(feed_min / max(rpm, 1), 4),
        feed_per_min=feed_min,
        feed_mode="G98",
        plunge_feed_per_min=max(40.0, round(feed_min * 0.45, 1)),
    )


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
