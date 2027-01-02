"""Controller-neutral Cutter Location Data (CLData / IR) representation."""

from __future__ import annotations

import math
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class MotionType(str, Enum):
    RAPID = "rapid"
    LINEAR = "linear"
    ARC_CW = "arc_cw"
    ARC_CCW = "arc_ccw"
    THREAD_PASS = "thread_pass"
    DRILL_CYCLE = "drill_cycle"
    TAP_CYCLE = "tap_cycle"
    ROUGH_CYCLE = "rough_cycle"
    POLAR_ON = "polar_on"
    POLAR_OFF = "polar_off"
    C_INDEX = "c_index"
    RTCP_ON = "rtcp_on"
    RTCP_OFF = "rtcp_off"
    TILTED_PLANE_ON = "tilted_plane_on"
    TILTED_PLANE_OFF = "tilted_plane_off"
    SUBSPINDLE_SYNC = "subspindle_sync"
    CHANNEL_SYNC = "channel_sync"
    SMOOTHING_ON = "smoothing_on"
    SMOOTHING_OFF = "smoothing_off"
    SPINDLE = "spindle"
    COOLANT = "coolant"
    TOOL_CHANGE = "tool_change"
    WORK_OFFSET = "work_offset"
    COMMENT = "comment"
    DWELL = "dwell"


class SpindleMode(str, Enum):
    CSS = "css"
    RPM = "rpm"
    LIVE = "live"
    STOP = "stop"


class CoolantMode(str, Enum):
    FLOOD = "flood"
    MIST = "mist"
    OFF = "off"


class CycleDrillData(BaseModel):
    z_bottom: float
    r_plane: float = 3.0
    peck_q: float = 5.0
    feed: float = 0.10
    retract_mode: str = "chip_breaking"  # G83 peck vs G81 simple


class CycleTapData(BaseModel):
    z_bottom: float
    r_plane: float = 5.0
    pitch: float = 1.25
    rpm: int = 400
    right_hand: bool = True


class CycleThreadData(BaseModel):
    pitch: float
    major_diameter: float
    minor_diameter: float
    z_start: float
    z_end: float
    depth: float
    first_cut: float = 0.28
    min_cut: float = 0.05
    spring_passes: int = 2
    thread_angle_deg: float = 60.0
    use_g76: bool = False  # False => explicit G32 passes; True => canned G76


class CycleRoughTurnData(BaseModel):
    depth_of_cut: float = 1.5
    retract: float = 0.6
    allowance_x: float = 0.4
    allowance_z: float = 0.15
    feed: float = 0.22
    cycle_type: Literal["type1", "type2"] = "type1"
    has_undercut_pocket: bool = False
    pocket_count: int = 0
    profile_points: list[tuple[float, float]] = Field(default_factory=list, description="List of (radius_mm, z_mm)")


class ToolpathBlock(BaseModel):
    """Single atomic CLData command."""

    motion: MotionType
    x: Optional[float] = Field(default=None, description="X radial coordinate (mm) for lathe, or Cartesian X (mm) for mill/polar")
    y: Optional[float] = None
    z: Optional[float] = None
    a: Optional[float] = Field(default=None, description="A rotary axis (deg) for 5-axis trunnion")
    b: Optional[float] = Field(default=None, description="B rotary axis (deg) for 5-axis head/table")
    c: Optional[float] = Field(default=None, description="C rotary axis (deg) or virtual polar Y coordinate (mm) in G112/G12.1")
    w: Optional[float] = Field(default=None, description="W sub-spindle linear Z axis (mm)")
    tool_axis: Optional[tuple[float, float, float]] = Field(default=None, description="Unit tool orientation vector (I,J,K) for 5-axis")
    surface_normal: Optional[tuple[float, float, float]] = Field(
        default=None,
        description="Unit 3D surface normal vector (I,J,K / A4,B4,C4 / NX,NY,NZ) for 3D cutter radius compensation G41.2/G42.2/CUT3DF/LN",
    )
    comp_3d_mode: Optional[Literal["left", "right", "off"]] = Field(
        default=None,
        description="3D surface cutter radius compensation: 'left' (G41.2/CUT3DF G41), 'right' (G42.2/CUT3DF G42), 'off' (G40)",
    )
    comp_3d_offset_register: Optional[int] = Field(
        default=None,
        ge=1,
        le=999,
        description="Controller D-offset register index for 3D surface cutter radius compensation",
    )
    channel: int = Field(default=1, ge=1, le=2, description="Machine channel (1=Upper/Main, 2=Lower/Sub-spindle)")
    sync_code: Optional[int] = Field(default=None, description="Multi-channel synchronization barrier ID (WAITM / M200+N)")
    subspindle_action: Optional[str] = Field(default=None, description="sync_on | clamp | unclamp_main | retract | sync_off")
    r: Optional[float] = Field(default=None, description="Arc radius (mm)")
    i: Optional[float] = None
    j: Optional[float] = None
    k: Optional[float] = None
    feed: Optional[float] = None
    feed_mode: Optional[str] = None  # G99 / G98
    spindle_mode: Optional[SpindleMode] = None
    spindle_speed: Optional[float] = None
    max_rpm: Optional[int] = None
    spindle_dir: Optional[str] = None
    coolant: Optional[CoolantMode] = None
    tool_number: Optional[int] = None
    tool_offset: Optional[int] = None
    wcs_code: Optional[str] = Field(default=None, description="Active Work Coordinate System code (e.g. G54..G59, G54.1 P1..P24)")
    live_tool: bool = False
    is_polar_coords: bool = False
    comp_mode: Optional[str] = Field(default=None, description="Cutter/TNRC compensation: 'left' (G41), 'right' (G42), 'off' (G40)")
    brake_clamp: Optional[bool] = Field(default=None, description="Spindle C-axis brake clamp state")
    smoothing_tolerance: Optional[float] = Field(default=None, description="HSM path smoothing tolerance (mm) for G05.1/G187/CYCLE832")
    smoothing_mode: Optional[str] = Field(default=None, description="HSM smoothing mode: rough | semi | finish")
    comment: Optional[str] = None
    drill_cycle: Optional[CycleDrillData] = None
    tap_cycle: Optional[CycleTapData] = None
    thread_cycle: Optional[CycleThreadData] = None
    rough_cycle: Optional[CycleRoughTurnData] = None


def parse_strict_bool(value: object, default: bool = False, field_name: str = "allow_draft") -> bool:
    """Strictly parse a boolean flag, rejecting ambiguous strings and preventing bool('false') == True."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    raise ValueError(f"Field '{field_name}' must be a boolean (true/false), got {value!r}")


class OperationToolpath(BaseModel):
    """Computed CLData for one CAM operation."""

    operation_id: str
    operation_name: str
    operation_kind: str
    tool_id: str
    tool_number: int
    tool_offset: int
    tool_comment: str = ""
    live_tool: bool = False
    is_polar: bool = False
    is_5axis: bool = False
    channel: int = 1
    blocks: list[ToolpathBlock] = Field(default_factory=list)
    cutting_length_mm: float = 0.0
    rapid_length_mm: float = 0.0
    estimated_time_sec: float = 0.0
    collision_free: bool = True
    rewind_blocked: bool = False
    warnings: list[str] = Field(default_factory=list)

    def recompute_metrics(self, rapid_mm_min: float = 24000.0) -> None:
        cut_len = 0.0
        rap_len = 0.0
        t_sec = 3.0  # tool change overhead
        cur_x, cur_y, cur_z = 0.0, 0.0, 50.0
        cur_feed_mm_min = 200.0
        cur_rpm = 1200.0
        feed_mode = "G99"

        for b in self.blocks:
            if b.feed_mode:
                feed_mode = b.feed_mode
            if b.spindle_speed and b.spindle_mode in {SpindleMode.RPM, SpindleMode.LIVE}:
                cur_rpm = max(b.spindle_speed, 100.0)
            if b.feed:
                if feed_mode == "G98" or b.live_tool or b.is_polar_coords:
                    cur_feed_mm_min = max(b.feed, 10.0)
                else:
                    cur_feed_mm_min = max(b.feed * cur_rpm, 20.0)

            nx = cur_x if b.x is None else b.x
            ny = cur_y if b.y is None else b.y
            if b.is_polar_coords and b.c is not None:
                ny = b.c
            nz = cur_z if b.z is None else b.z
            dist = math.sqrt((nx - cur_x) ** 2 + (ny - cur_y) ** 2 + (nz - cur_z) ** 2)

            if b.motion == MotionType.RAPID:
                rap_len += dist
                t_sec += (dist / max(rapid_mm_min, 1000.0)) * 60.0
            elif b.motion in {MotionType.LINEAR, MotionType.ARC_CW, MotionType.ARC_CCW, MotionType.THREAD_PASS}:
                cut_len += dist
                if feed_mode == "G93" and b.feed and b.feed > 0.05:
                    t_sec += 60.0 / b.feed
                else:
                    t_sec += (dist / max(cur_feed_mm_min, 10.0)) * 60.0
            elif b.motion == MotionType.DRILL_CYCLE and b.drill_cycle:
                depth = abs(b.drill_cycle.r_plane - b.drill_cycle.z_bottom)
                pecks = max(1, math.ceil(depth / max(b.drill_cycle.peck_q, 1.0)))
                cut_len += depth * 1.15
                rap_len += depth * pecks * 0.5
                raw_f = float(b.drill_cycle.feed or 0.0)
                if b.live_tool or feed_mode == "G98" or raw_f > 5.0:
                    f_mm_min = max(raw_f, 10.0)
                else:
                    f_mm_min = max(raw_f * cur_rpm, 30.0)
                t_sec += (depth / f_mm_min) * 60.0 + pecks * 0.45

            cur_x, cur_y, cur_z = nx, ny, nz

        self.cutting_length_mm = round(cut_len, 2)
        self.rapid_length_mm = round(rap_len, 2)
        self.estimated_time_sec = round(t_sec, 2)


class FeedOptimizerConfig(BaseModel):
    """Configuration for intelligent feedrate optimization (corner deceleration, arc & air-cut control)."""

    enabled: bool = False
    corner_angle_threshold_deg: float = Field(default=35.0, ge=5.0, le=170.0)
    min_corner_feed_ratio: float = Field(default=0.45, ge=0.15, le=0.95)
    decel_distance_mm: float = Field(default=0.0, ge=0.0, description="0.0 = auto max(1.5, 0.5*tool_diameter)")
    arc_compensation_enabled: bool = True
    arc_radius_ratio_threshold: float = Field(default=2.5, ge=1.1, le=10.0)
    min_arc_feed_ratio: float = Field(default=0.35, ge=0.15, le=0.95)
    air_cut_feed_multiplier: float = Field(default=1.6, ge=1.0, le=4.0)
    lead_in_feed_ratio: float = Field(default=0.65, ge=0.2, le=1.0)
    lead_out_feed_ratio: float = Field(default=0.80, ge=0.2, le=1.0)
    max_feed_mm_min: Optional[float] = Field(default=None, gt=0.0)


class OperationFeedOptSummary(BaseModel):
    """Per-operation feedrate optimization metrics."""

    operation_id: str
    operation_name: str
    corners_decelerated: int = 0
    arcs_compensated: int = 0
    air_cuts_accelerated: int = 0
    lead_moves_modulated: int = 0
    original_time_sec: float = 0.0
    optimized_time_sec: float = 0.0
    estimated_time_delta_sec: float = 0.0
    peak_engagement_reduction_pct: float = 0.0


class FeedOptimizationStats(BaseModel):
    """Aggregated setup-level intelligent feedrate optimization report."""

    enabled: bool = False
    operations_optimized: int = 0
    corners_decelerated: int = 0
    arcs_compensated: int = 0
    air_cuts_accelerated: int = 0
    lead_moves_modulated: int = 0
    original_time_sec: float = 0.0
    optimized_time_sec: float = 0.0
    estimated_time_delta_sec: float = 0.0
    peak_engagement_reduction_pct: float = 0.0
    per_operation: list[OperationFeedOptSummary] = Field(default_factory=list)


class SetupToolpath(BaseModel):
    setup_id: str
    setup_name: str
    program_number: int = 1001
    operations: list[OperationToolpath] = Field(default_factory=list)
    feed_optimization: Optional[FeedOptimizationStats] = None

    @property
    def total_time_sec(self) -> float:
        return round(sum(op.estimated_time_sec for op in self.operations), 2)

    @property
    def total_cutting_length_mm(self) -> float:
        return round(sum(op.cutting_length_mm for op in self.operations), 2)
