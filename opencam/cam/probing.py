"""CNC Touch-Probe Inspection & Automatic Work-Offset (G54-G59) Alignment Generator.

Supports 5 major industrial probing controller dialects:
- Renishaw Inspection Plus (Fanuc / Haas / Mazak / Okuma): G65 P9832, P9810, P9811, P9812, P9814, P9815, P9823, P9833
- Siemens Sinumerik 840D sl / ONE: CYCLE977, CYCLE978, CYCLE979, CYCLE998
- Heidenhain TNC 640 / iTNC 530: TCH PROBE 400 / 410 / 412 / 413 / 417 / 419
- Blum-Novotest (FormControl / TC50): G65 P9700, P9710, P9721, P9722, P9724, P9725, P9701
- Balt-System NC-210 / NC-310 / NC-400: native G31 skip-signal probing with G54-G59 work-offset update
"""

from __future__ import annotations

import math
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

ProbingSystemKind = Literal["renishaw", "sinumerik", "heidenhain", "blum", "baltsystem"]
ProbingCycleKind = Literal[
    "z_surface",
    "x_edge",
    "y_edge",
    "boss",
    "bore",
    "pocket",
    "corner_xy",
    "angle_align",
]

_WCS_TO_INDEX: dict[str, int] = {
    "G54": 1,
    "G55": 2,
    "G56": 3,
    "G57": 4,
    "G58": 5,
    "G59": 6,
}


class ProbingSystemInfo(BaseModel):
    """Metadata describing a supported CNC probing system."""

    key: ProbingSystemKind
    name: str
    controllers: list[str]
    macro_family: str
    supported_cycles: list[ProbingCycleKind]
    supports_wcs_auto_set: bool = True


class ProbingOperationSpec(BaseModel):
    """Single probing cycle specification inside a setup alignment program."""

    cycle: ProbingCycleKind = "z_surface"
    label: str = ""
    nominal_x_mm: float = 0.0
    nominal_y_mm: float = 0.0
    nominal_z_mm: float = 0.0
    feature_diameter_mm: float = Field(default=30.0, gt=2.0, le=1000.0)
    feature_width_x_mm: float = Field(default=50.0, gt=2.0, le=2000.0)
    feature_width_y_mm: float = Field(default=40.0, gt=2.0, le=2000.0)
    measure_depth_z_mm: float = Field(default=-5.0, le=0.0, ge=-300.0)
    approach_clearance_mm: float = Field(default=10.0, gt=0.5, le=150.0)
    overtravel_mm: float = Field(default=5.0, gt=0.5, le=50.0)
    angle_span_mm: float = Field(default=60.0, gt=5.0, le=1000.0)
    nominal_angle_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    direction_sign: Literal[1, -1] = 1

    @field_validator("label")
    @classmethod
    def _sanitize_label(cls, v: str) -> str:
        return re.sub(r"[\r\n();%]+", " ", str(v)).strip()[:64]


class ProbingProgramSpec(BaseModel):
    """Complete probing & WCS auto-alignment program specification."""

    system: ProbingSystemKind = "renishaw"
    target_wcs: str = Field(default="G54", description="Target work offset G54..G59 to update")
    probe_tool_number: int = Field(default=99, ge=1, le=999)
    probe_length_offset: Optional[int] = Field(default=None, ge=1, le=999)
    stylus_ball_diameter_mm: float = Field(default=6.0, gt=0.5, le=25.0)
    protected_feed_mm_min: float = Field(default=1500.0, gt=50.0, le=10000.0)
    measure_feed_mm_min: float = Field(default=250.0, gt=10.0, le=2000.0)
    z_safe_mm: float = Field(default=60.0, gt=5.0, le=500.0)
    program_number: int = Field(default=9010, ge=1, le=99999)
    operations: list[ProbingOperationSpec] = Field(
        default_factory=lambda: [
            ProbingOperationSpec(cycle="z_surface", label="Торец Z0", nominal_z_mm=0.0),
            ProbingOperationSpec(cycle="bore", label="Центр отверстия X0 Y0", feature_diameter_mm=30.0, measure_depth_z_mm=-6.0),
        ]
    )

    @field_validator("target_wcs")
    @classmethod
    def _validate_wcs(cls, v: str) -> str:
        norm = v.strip().upper()
        if norm not in _WCS_TO_INDEX:
            raise ValueError(f"Unsupported target_wcs '{v}'. Allowed: G54, G55, G56, G57, G58, G59.")
        return norm


class ProbingVerificationIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    message: str


class ProbingVerificationReport(BaseModel):
    valid: bool
    system: ProbingSystemKind
    target_wcs: str
    spindle_safe: bool
    probe_activation_balanced: bool
    wcs_update_present: bool
    cycles_detected: int
    issues: list[ProbingVerificationIssue] = Field(default_factory=list)


class ProbingProgramResult(BaseModel):
    system: ProbingSystemKind
    system_name: str
    target_wcs: str
    wcs_index: int
    cycles_count: int
    estimated_time_sec: float
    gcode: str
    lines_count: int
    verification: ProbingVerificationReport


_ALL_CYCLES: list[ProbingCycleKind] = [
    "z_surface",
    "x_edge",
    "y_edge",
    "boss",
    "bore",
    "pocket",
    "corner_xy",
    "angle_align",
]

_SYSTEM_CATALOG: dict[ProbingSystemKind, ProbingSystemInfo] = {
    "renishaw": ProbingSystemInfo(
        key="renishaw",
        name="Renishaw Inspection Plus (G65 P9810..P9833)",
        controllers=["Fanuc 0i/31i", "Haas NGC", "Mazak Matrix", "Okuma OSP"],
        macro_family="G65 P9810..P9833",
        supported_cycles=_ALL_CYCLES,
    ),
    "sinumerik": ProbingSystemInfo(
        key="sinumerik",
        name="Siemens Sinumerik 840D sl / ONE (CYCLE977/978/979/998)",
        controllers=["Sinumerik 840D sl", "Sinumerik 828D", "Sinumerik ONE"],
        macro_family="CYCLE977 / CYCLE978 / CYCLE979 / CYCLE998",
        supported_cycles=_ALL_CYCLES,
    ),
    "heidenhain": ProbingSystemInfo(
        key="heidenhain",
        name="Heidenhain TNC 640 / iTNC 530 (TCH PROBE)",
        controllers=["Heidenhain TNC 640", "Heidenhain iTNC 530", "Heidenhain TNC7"],
        macro_family="TCH PROBE 400..419",
        supported_cycles=_ALL_CYCLES,
    ),
    "blum": ProbingSystemInfo(
        key="blum",
        name="Blum-Novotest FormControl / TC50 (G65 P9700..P9725)",
        controllers=["Fanuc", "Haas", "Makino", "Brother"],
        macro_family="G65 P9700..P9725",
        supported_cycles=_ALL_CYCLES,
    ),
    "baltsystem": ProbingSystemInfo(
        key="baltsystem",
        name="Балт-Систем NC-210 / NC-310 / NC-400 (G31 + G54-G59)",
        controllers=["Балт-Систем NC-210", "Балт-Систем NC-310", "Балт-Систем NC-400"],
        macro_family="G31 + UIO (G54-G59)",
        supported_cycles=_ALL_CYCLES,
    ),
}


def list_probing_systems() -> list[ProbingSystemInfo]:
    """Return catalog of all 5 supported CNC probing systems."""
    return [info.model_copy(deep=True) for info in _SYSTEM_CATALOG.values()]


def _f(v: float) -> str:
    return f"{v:.3f}"


def _generate_renishaw(spec: ProbingProgramSpec, wcs_idx: int) -> list[str]:
    h_off = spec.probe_length_offset or spec.probe_tool_number
    lines = [
        "%",
        f"O{spec.program_number:04d} (RENISHAW INSPECTION PLUS - AUTO {spec.target_wcs})",
        "G17 G40 G49 G80 G90 G21",
        "M05 (SPINDLE LOCKED OFF FOR PROBE SAFETY)",
        f"T{spec.probe_tool_number:02d} M06 (3D TOUCH PROBE BALL D{spec.stylus_ball_diameter_mm:g})",
        f"{spec.target_wcs}",
        f"G43 H{h_off:02d} Z{_f(spec.z_safe_mm)}",
        "G65 P9832 (PROBE ON)",
    ]
    pf = f"{spec.protected_feed_mm_min:.0f}"
    for idx, op in enumerate(spec.operations, start=1):
        lbl = (op.label or op.cycle).upper()
        lines.append(f"(OP {idx}: {lbl} -> {spec.target_wcs} S{wcs_idx})")
        z_app = op.nominal_z_mm + op.approach_clearance_mm
        lines.append(f"G65 P9810 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)} F{pf}")
        if op.cycle == "z_surface":
            lines.append(f"G65 P9810 Z{_f(z_app)} F{pf}")
            lines.append(f"G65 P9811 Z{_f(op.nominal_z_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}")
        elif op.cycle == "x_edge":
            x_start = op.nominal_x_mm - op.direction_sign * op.approach_clearance_mm
            lines.append(f"G65 P9810 X{_f(x_start)} Y{_f(op.nominal_y_mm)} F{pf}")
            lines.append(f"G65 P9810 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(f"G65 P9811 X{_f(op.nominal_x_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}")
        elif op.cycle == "y_edge":
            y_start = op.nominal_y_mm - op.direction_sign * op.approach_clearance_mm
            lines.append(f"G65 P9810 X{_f(op.nominal_x_mm)} Y{_f(y_start)} F{pf}")
            lines.append(f"G65 P9810 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(f"G65 P9811 Y{_f(op.nominal_y_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}")
        elif op.cycle == "bore":
            lines.append(f"G65 P9810 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(f"G65 P9814 D{_f(op.feature_diameter_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}")
        elif op.cycle == "boss":
            lines.append(f"G65 P9810 Z{_f(z_app)} F{pf}")
            lines.append(
                f"G65 P9814 D{_f(op.feature_diameter_mm)} Z{_f(op.measure_depth_z_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}"
            )
        elif op.cycle == "pocket":
            lines.append(f"G65 P9810 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(f"G65 P9812 X{_f(op.feature_width_x_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}")
            lines.append(f"G65 P9812 Y{_f(op.feature_width_y_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}")
        elif op.cycle == "corner_xy":
            lines.append(f"G65 P9810 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(
                f"G65 P9815 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)} "
                f"I{_f(op.approach_clearance_mm)} J{_f(op.approach_clearance_mm)} Q{_f(op.overtravel_mm)} S{wcs_idx}"
            )
        elif op.cycle == "angle_align":
            lines.append(f"G65 P9810 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(
                f"G65 P9823 X{_f(op.angle_span_mm)} A{_f(op.nominal_angle_deg)} Q{_f(op.overtravel_mm)} W{wcs_idx}"
            )
        lines.append(f"G65 P9810 Z{_f(spec.z_safe_mm)} F{pf}")

    lines.extend(
        [
            "G65 P9833 (PROBE OFF)",
            f"G00 Z{_f(spec.z_safe_mm)}",
            "M30",
            "%",
        ]
    )
    return lines


def _generate_sinumerik(spec: ProbingProgramSpec, wcs_idx: int) -> list[str]:
    lines = [
        f"; SINUMERIK 840D/ONE PROBING - AUTO {spec.target_wcs} (S_KNUM={wcs_idx})",
        "G17 G40 G71 G90",
        "M05 ; SPINDLE OFF",
        f'T="PROBE_T{spec.probe_tool_number}" M06',
        "D1",
        f"{spec.target_wcs}",
        f"G00 Z{_f(spec.z_safe_mm)}",
    ]
    for idx, op in enumerate(spec.operations, start=1):
        lines.append(f"; OP {idx}: {op.cycle.upper()} -> {spec.target_wcs}")
        z_app = op.nominal_z_mm + op.approach_clearance_mm
        lines.append(f"G00 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)}")
        if op.cycle == "z_surface":
            lines.append(f"G00 Z{_f(z_app)}")
            lines.append(
                f"CYCLE978(100,{wcs_idx},1,{_f(op.nominal_z_mm)},{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},3,2,1)"
            )
        elif op.cycle == "x_edge":
            x_start = op.nominal_x_mm - op.direction_sign * op.approach_clearance_mm
            lines.append(f"G00 X{_f(x_start)} Y{_f(op.nominal_y_mm)}")
            lines.append(f"G00 Z{_f(op.measure_depth_z_mm)}")
            lines.append(
                f"CYCLE978(100,{wcs_idx},1,{_f(op.nominal_x_mm)},{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},1,2,1)"
            )
        elif op.cycle == "y_edge":
            y_start = op.nominal_y_mm - op.direction_sign * op.approach_clearance_mm
            lines.append(f"G00 X{_f(op.nominal_x_mm)} Y{_f(y_start)}")
            lines.append(f"G00 Z{_f(op.measure_depth_z_mm)}")
            lines.append(
                f"CYCLE978(100,{wcs_idx},1,{_f(op.nominal_y_mm)},{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},2,2,1)"
            )
        elif op.cycle == "bore":
            lines.append(f"G00 Z{_f(op.measure_depth_z_mm)}")
            lines.append(
                f"CYCLE977(101,{wcs_idx},1,{_f(op.feature_diameter_mm)},0,0,{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},1)"
            )
        elif op.cycle == "boss":
            lines.append(f"G00 Z{_f(z_app)}")
            lines.append(
                f"CYCLE977(102,{wcs_idx},1,{_f(op.feature_diameter_mm)},0,{_f(abs(op.measure_depth_z_mm))},{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},1)"
            )
        elif op.cycle == "pocket":
            lines.append(f"G00 Z{_f(op.measure_depth_z_mm)}")
            lines.append(
                f"CYCLE977(105,{wcs_idx},1,{_f(op.feature_width_x_mm)},{_f(op.feature_width_y_mm)},0,{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},1)"
            )
        elif op.cycle == "corner_xy":
            lines.append(f"G00 Z{_f(op.measure_depth_z_mm)}")
            lines.append(
                f"CYCLE979(101,{wcs_idx},1,{_f(op.nominal_x_mm)},{_f(op.nominal_y_mm)},{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},1)"
            )
        elif op.cycle == "angle_align":
            lines.append(f"G00 Z{_f(op.measure_depth_z_mm)}")
            lines.append(
                f"CYCLE998(100105,{wcs_idx},1,{_f(op.nominal_angle_deg)},{_f(op.angle_span_mm)},{_f(op.approach_clearance_mm)},{_f(op.overtravel_mm)},1)"
            )
        lines.append(f"G00 Z{_f(spec.z_safe_mm)}")

    lines.extend([f"{spec.target_wcs} ; ACTIVATE UPDATED OFFSET", "M30"])
    return lines


def _generate_heidenhain(spec: ProbingProgramSpec, wcs_idx: int) -> list[str]:
    lines = [
        f"0 BEGIN PGM PROBE_{spec.program_number} MM",
        f"; HEIDENHAIN TCH PROBE -> PRESET {wcs_idx} ({spec.target_wcs})",
        f"1 TOOL CALL {spec.probe_tool_number} Z",
        "2 M05",
        f"3 L Z+{_f(spec.z_safe_mm)} R0 FMAX",
    ]
    ln = 4
    for op in spec.operations:
        lines.append(f"; CYCLE {op.cycle.upper()} -> {spec.target_wcs} (Q305={wcs_idx})")
        if op.cycle == "z_surface":
            lines.extend(
                [
                    f"{ln} TCH PROBE 417 DATUM IN TS AXIS ~",
                    f"    Q263=+{_f(op.nominal_x_mm)} ;1ST POINT 1ST AXIS ~",
                    f"    Q264=+{_f(op.nominal_y_mm)} ;1ST POINT 2ND AXIS ~",
                    f"    Q294=+{_f(op.nominal_z_mm)} ;1ST POINT 3RD AXIS ~",
                    f"    Q320=+{_f(op.approach_clearance_mm)} ;SET-UP CLEARANCE ~",
                    f"    Q260=+{_f(spec.z_safe_mm)} ;CLEARANCE HEIGHT ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        elif op.cycle in {"x_edge", "y_edge"}:
            axis_code = 1 if op.cycle == "x_edge" else 2
            lines.extend(
                [
                    f"{ln} TCH PROBE 419 DATUM IN ONE AXIS ~",
                    f"    Q263=+{_f(op.nominal_x_mm)} ;1ST POINT 1ST AXIS ~",
                    f"    Q264=+{_f(op.nominal_y_mm)} ;1ST POINT 2ND AXIS ~",
                    f"    Q261={_f(op.measure_depth_z_mm)} ;MEASURING HEIGHT ~",
                    f"    Q320=+{_f(op.approach_clearance_mm)} ;SET-UP CLEARANCE ~",
                    f"    Q260=+{_f(spec.z_safe_mm)} ;CLEARANCE HEIGHT ~",
                    f"    Q272=+{axis_code} ;MEASURING AXIS ~",
                    f"    Q267=+{op.direction_sign} ;TRAVERSE DIRECTION ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        elif op.cycle == "bore":
            lines.extend(
                [
                    f"{ln} TCH PROBE 412 DATUM INSIDE CIRCLE ~",
                    f"    Q321=+{_f(op.nominal_x_mm)} ;CENTER IN 1ST AXIS ~",
                    f"    Q322=+{_f(op.nominal_y_mm)} ;CENTER IN 2ND AXIS ~",
                    f"    Q262=+{_f(op.feature_diameter_mm)} ;NOMINAL DIAMETER ~",
                    f"    Q261={_f(op.measure_depth_z_mm)} ;MEASURING HEIGHT ~",
                    f"    Q320=+{_f(op.approach_clearance_mm)} ;SET-UP CLEARANCE ~",
                    f"    Q260=+{_f(spec.z_safe_mm)} ;CLEARANCE HEIGHT ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        elif op.cycle == "boss":
            lines.extend(
                [
                    f"{ln} TCH PROBE 413 DATUM OUTSIDE CIRCLE ~",
                    f"    Q321=+{_f(op.nominal_x_mm)} ;CENTER IN 1ST AXIS ~",
                    f"    Q322=+{_f(op.nominal_y_mm)} ;CENTER IN 2ND AXIS ~",
                    f"    Q262=+{_f(op.feature_diameter_mm)} ;NOMINAL DIAMETER ~",
                    f"    Q261={_f(op.measure_depth_z_mm)} ;MEASURING HEIGHT ~",
                    f"    Q320=+{_f(op.approach_clearance_mm)} ;SET-UP CLEARANCE ~",
                    f"    Q260=+{_f(spec.z_safe_mm)} ;CLEARANCE HEIGHT ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        elif op.cycle == "pocket":
            lines.extend(
                [
                    f"{ln} TCH PROBE 410 DATUM INSIDE RECTANGLE ~",
                    f"    Q321=+{_f(op.nominal_x_mm)} ;CENTER IN 1ST AXIS ~",
                    f"    Q322=+{_f(op.nominal_y_mm)} ;CENTER IN 2ND AXIS ~",
                    f"    Q323=+{_f(op.feature_width_x_mm)} ;1ST SIDE LENGTH ~",
                    f"    Q324=+{_f(op.feature_width_y_mm)} ;2ND SIDE LENGTH ~",
                    f"    Q261={_f(op.measure_depth_z_mm)} ;MEASURING HEIGHT ~",
                    f"    Q260=+{_f(spec.z_safe_mm)} ;CLEARANCE HEIGHT ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        elif op.cycle == "corner_xy":
            lines.extend(
                [
                    f"{ln} TCH PROBE 415 DATUM OUTSIDE CORNER ~",
                    f"    Q263=+{_f(op.nominal_x_mm)} ;CORNER X ~",
                    f"    Q264=+{_f(op.nominal_y_mm)} ;CORNER Y ~",
                    f"    Q261={_f(op.measure_depth_z_mm)} ;MEASURING HEIGHT ~",
                    f"    Q260=+{_f(spec.z_safe_mm)} ;CLEARANCE HEIGHT ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        elif op.cycle == "angle_align":
            lines.extend(
                [
                    f"{ln} TCH PROBE 400 BASIC ROTATION ~",
                    f"    Q263=+{_f(op.nominal_x_mm)} ;1ST POINT X ~",
                    f"    Q264=+{_f(op.nominal_y_mm)} ;1ST POINT Y ~",
                    f"    Q265=+{_f(op.nominal_x_mm + op.angle_span_mm)} ;2ND POINT X ~",
                    f"    Q266=+{_f(op.nominal_y_mm)} ;2ND POINT Y ~",
                    f"    Q261={_f(op.measure_depth_z_mm)} ;MEASURING HEIGHT ~",
                    f"    Q305=+{wcs_idx} ;NUMBER IN TABLE ({spec.target_wcs})",
                ]
            )
        ln += 1

    lines.extend(
        [
            f"{ln} L Z+{_f(spec.z_safe_mm)} R0 FMAX M30",
            f"{ln + 1} END PGM PROBE_{spec.program_number} MM",
        ]
    )
    return lines


def _generate_blum(spec: ProbingProgramSpec, wcs_idx: int) -> list[str]:
    h_off = spec.probe_length_offset or spec.probe_tool_number
    pf = f"{spec.protected_feed_mm_min:.0f}"
    mf = f"{spec.measure_feed_mm_min:.0f}"
    lines = [
        "%",
        f"O{spec.program_number:04d} (BLUM FORMCONTROL TC50 - AUTO {spec.target_wcs})",
        "G17 G40 G49 G80 G90 G21",
        "M05 (SPINDLE OFF)",
        f"T{spec.probe_tool_number:02d} M06 (BLUM TOUCH PROBE D{spec.stylus_ball_diameter_mm:g})",
        f"{spec.target_wcs}",
        f"G43 H{h_off:02d} Z{_f(spec.z_safe_mm)}",
        "G65 P9700 (BLUM PROBE ACTIVATE)",
    ]
    for idx, op in enumerate(spec.operations, start=1):
        z_app = op.nominal_z_mm + op.approach_clearance_mm
        lines.append(f"(BLUM OP {idx}: {op.cycle.upper()} -> {spec.target_wcs} S{wcs_idx})")
        lines.append(f"G65 P9710 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)} F{pf}")
        if op.cycle == "z_surface":
            lines.append(f"G65 P9710 Z{_f(z_app)} F{pf}")
            lines.append(f"G65 P9721 Z{_f(op.nominal_z_mm)} F{mf} S{wcs_idx}")
        elif op.cycle == "x_edge":
            lines.append(f"G65 P9710 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(f"G65 P9721 X{_f(op.nominal_x_mm)} F{mf} S{wcs_idx}")
        elif op.cycle == "y_edge":
            lines.append(f"G65 P9710 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(f"G65 P9721 Y{_f(op.nominal_y_mm)} F{mf} S{wcs_idx}")
        elif op.cycle in {"bore", "boss"}:
            mode = 1 if op.cycle == "bore" else 2
            lines.append(f"G65 P9710 Z{_f(op.measure_depth_z_mm if mode == 1 else z_app)} F{pf}")
            lines.append(
                f"G65 P9724 D{_f(op.feature_diameter_mm)} Z{_f(op.measure_depth_z_mm)} M{mode} F{mf} S{wcs_idx}"
            )
        elif op.cycle == "pocket":
            lines.append(f"G65 P9710 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(
                f"G65 P9722 X{_f(op.feature_width_x_mm)} Y{_f(op.feature_width_y_mm)} F{mf} S{wcs_idx}"
            )
        elif op.cycle in {"corner_xy", "angle_align"}:
            lines.append(f"G65 P9710 Z{_f(op.measure_depth_z_mm)} F{pf}")
            lines.append(
                f"G65 P9725 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)} A{_f(op.nominal_angle_deg)} F{mf} S{wcs_idx}"
            )
        lines.append(f"G65 P9710 Z{_f(spec.z_safe_mm)} F{pf}")

    lines.extend(["G65 P9701 (BLUM PROBE OFF)", f"G00 Z{_f(spec.z_safe_mm)}", "M30", "%"])
    return lines


def _generate_baltsystem(spec: ProbingProgramSpec, wcs_idx: int) -> list[str]:
    r_ball = spec.stylus_ball_diameter_mm * 0.5
    mf = f"{spec.measure_feed_mm_min:.0f}"
    lines = [
        f"; BALT-SYSTEM NC-210/310 PROBING -> {spec.target_wcs} (INDEX {wcs_idx})",
        "G17 G40 G80 G90 G71",
        "M05 ; SPINDLE OFF",
        f"T{spec.probe_tool_number}.{spec.probe_tool_number} M06",
        f"{spec.target_wcs}",
        f"G00 Z{_f(spec.z_safe_mm)}",
        f"E10={_f(r_ball)} ; STYLUS BALL RADIUS",
    ]
    for idx, op in enumerate(spec.operations, start=1):
        z_app = op.nominal_z_mm + op.approach_clearance_mm
        lines.append(f"; OP {idx}: {op.cycle.upper()} -> {spec.target_wcs}")
        if op.cycle == "z_surface":
            z_tgt = op.nominal_z_mm - op.overtravel_mm
            lines.extend(
                [
                    f"G00 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)}",
                    f"G00 Z{_f(z_app)}",
                    f"G31 Z{_f(z_tgt)} F{mf}",
                    f"(UIO, {spec.target_wcs} Z=E23-{_f(op.nominal_z_mm)})",
                    f"G00 Z{_f(spec.z_safe_mm)}",
                ]
            )
        elif op.cycle == "x_edge":
            x_start = op.nominal_x_mm - op.direction_sign * op.approach_clearance_mm
            x_tgt = op.nominal_x_mm + op.direction_sign * op.overtravel_mm
            sign_ch = "+" if op.direction_sign > 0 else "-"
            lines.extend(
                [
                    f"G00 X{_f(x_start)} Y{_f(op.nominal_y_mm)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 X{_f(x_tgt)} F{mf}",
                    f"(UIO, {spec.target_wcs} X=E21{sign_ch}E10-{_f(op.nominal_x_mm)})",
                    f"G00 Z{_f(spec.z_safe_mm)}",
                ]
            )
        elif op.cycle == "y_edge":
            y_start = op.nominal_y_mm - op.direction_sign * op.approach_clearance_mm
            y_tgt = op.nominal_y_mm + op.direction_sign * op.overtravel_mm
            sign_ch = "+" if op.direction_sign > 0 else "-"
            lines.extend(
                [
                    f"G00 X{_f(op.nominal_x_mm)} Y{_f(y_start)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 Y{_f(y_tgt)} F{mf}",
                    f"(UIO, {spec.target_wcs} Y=E22{sign_ch}E10-{_f(op.nominal_y_mm)})",
                    f"G00 Z{_f(spec.z_safe_mm)}",
                ]
            )
        elif op.cycle in {"bore", "pocket"}:
            rx = (op.feature_diameter_mm * 0.5) if op.cycle == "bore" else (op.feature_width_x_mm * 0.5)
            ry = (op.feature_diameter_mm * 0.5) if op.cycle == "bore" else (op.feature_width_y_mm * 0.5)
            lines.extend(
                [
                    f"G00 X{_f(op.nominal_x_mm)} Y{_f(op.nominal_y_mm)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 X{_f(op.nominal_x_mm - rx - op.overtravel_mm)} F{mf}",
                    "E31=E21",
                    f"G00 X{_f(op.nominal_x_mm)}",
                    f"G31 X{_f(op.nominal_x_mm + rx + op.overtravel_mm)} F{mf}",
                    "E32=E21",
                    f"G00 X{_f(op.nominal_x_mm)}",
                    f"G31 Y{_f(op.nominal_y_mm - ry - op.overtravel_mm)} F{mf}",
                    "E33=E22",
                    f"G00 Y{_f(op.nominal_y_mm)}",
                    f"G31 Y{_f(op.nominal_y_mm + ry + op.overtravel_mm)} F{mf}",
                    "E34=E22",
                    f"(UIO, {spec.target_wcs} X=(E31+E32)/2 Y=(E33+E34)/2)",
                    f"G00 Z{_f(spec.z_safe_mm)}",
                ]
            )
        elif op.cycle == "boss":
            rx = op.feature_diameter_mm * 0.5 + op.approach_clearance_mm
            lines.extend(
                [
                    f"G00 X{_f(op.nominal_x_mm - rx)} Y{_f(op.nominal_y_mm)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 X{_f(op.nominal_x_mm)} F{mf}",
                    "E31=E21+E10",
                    f"G00 Z{_f(z_app)}",
                    f"G00 X{_f(op.nominal_x_mm + rx)} Y{_f(op.nominal_y_mm)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 X{_f(op.nominal_x_mm)} F{mf}",
                    "E32=E21-E10",
                    f"(UIO, {spec.target_wcs} X=(E31+E32)/2)",
                    f"G00 Z{_f(spec.z_safe_mm)}",
                ]
            )
        elif op.cycle in {"corner_xy", "angle_align"}:
            lines.extend(
                [
                    f"G00 X{_f(op.nominal_x_mm - op.approach_clearance_mm)} Y{_f(op.nominal_y_mm)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 X{_f(op.nominal_x_mm + op.overtravel_mm)} F{mf}",
                    "E31=E21+E10",
                    f"G00 Z{_f(z_app)}",
                    f"G00 X{_f(op.nominal_x_mm + op.angle_span_mm)} Y{_f(op.nominal_y_mm - op.approach_clearance_mm)}",
                    f"G00 Z{_f(op.measure_depth_z_mm)}",
                    f"G31 Y{_f(op.nominal_y_mm + op.overtravel_mm)} F{mf}",
                    "E32=E22+E10",
                    f"(UIO, {spec.target_wcs} X=E31 Y=E32)",
                    f"G00 Z{_f(spec.z_safe_mm)}",
                ]
            )

    lines.extend([f"{spec.target_wcs}", "M30"])
    return lines


def verify_probing_program(
    gcode: str,
    system: ProbingSystemKind,
    target_wcs: str = "G54",
) -> ProbingVerificationReport:
    """Independent safety & syntax verifier for generated CNC probing programs."""
    text = gcode.upper()
    issues: list[ProbingVerificationIssue] = []

    # Strip comments before checking dangerous spindle rotation M03/M04.
    # Sinumerik uses ';' comments while '(...)' are cycle arguments (CYCLE977/978/979/998).
    code_no_comments = re.sub(r";[^\n]*", "", text)
    if system != "sinumerik":
        code_no_comments = re.sub(r"\([^)]*\)", "", code_no_comments)

    has_spindle_on = bool(re.search(r"\bM0?[34]\b", code_no_comments))
    has_spindle_off = bool(re.search(r"\bM0?5\b", code_no_comments))
    spindle_safe = (not has_spindle_on) and has_spindle_off
    if has_spindle_on:
        issues.append(
            ProbingVerificationIssue(
                severity="error",
                code="PROBE_SPINDLE_ROTATION",
                message="Запрещено включение вращения шпинделя (M03/M04) при работе измерительного щупа.",
            )
        )
    if not has_spindle_off:
        issues.append(
            ProbingVerificationIssue(
                severity="warning",
                code="PROBE_NO_M05",
                message="Отсутствует явная команда остановки шпинделя M05 перед обмером.",
            )
        )

    probe_balanced = True
    cycles_detected = 0
    wcs_norm = target_wcs.strip().upper()
    wcs_idx = _WCS_TO_INDEX.get(wcs_norm, 1)
    wcs_present = False

    if system == "renishaw":
        on_cnt = len(re.findall(r"G65\s+P9832\b", code_no_comments))
        off_cnt = len(re.findall(r"G65\s+P9833\b", code_no_comments))
        probe_balanced = on_cnt >= 1 and on_cnt == off_cnt
        cycles_detected = len(re.findall(r"G65\s+P981[1245]|G65\s+P9823", code_no_comments))
        wcs_present = (wcs_norm in code_no_comments) and bool(
            re.search(rf"\b[SW]{wcs_idx}\b", code_no_comments)
        )
    elif system == "sinumerik":
        cycles_detected = len(re.findall(r"\bCYCLE9(?:77|78|79|98)\s*\(", code_no_comments))
        wcs_present = wcs_norm in code_no_comments
    elif system == "heidenhain":
        cycles_detected = len(re.findall(r"\bTCH\s+PROBE\s+4\d\d\b", code_no_comments))
        wcs_present = bool(re.search(rf"Q305\s*=\s*\+?{wcs_idx}\b", code_no_comments))
    elif system == "blum":
        on_cnt = len(re.findall(r"G65\s+P9700\b", code_no_comments))
        off_cnt = len(re.findall(r"G65\s+P9701\b", code_no_comments))
        probe_balanced = on_cnt >= 1 and on_cnt == off_cnt
        cycles_detected = len(re.findall(r"G65\s+P972[1245]\b", code_no_comments))
        wcs_present = (wcs_norm in code_no_comments) and bool(re.search(rf"\bS{wcs_idx}\b", code_no_comments))
    elif system == "baltsystem":
        cycles_detected = len(re.findall(r"\bG31\b", code_no_comments))
        wcs_present = (wcs_norm in code_no_comments) and ("(UIO," in text)

    if not probe_balanced:
        issues.append(
            ProbingVerificationIssue(
                severity="error",
                code="PROBE_ON_OFF_MISMATCH",
                message="Несбалансированное включение/выключение измерительного щупа.",
            )
        )
    if cycles_detected == 0:
        issues.append(
            ProbingVerificationIssue(
                severity="error",
                code="PROBE_NO_CYCLES",
                message=f"Не найдены измерительные циклы для системы '{system}'.",
            )
        )
    if not wcs_present:
        issues.append(
            ProbingVerificationIssue(
                severity="error",
                code="PROBE_WCS_MISSING",
                message=f"Отсутствует автопривязка целевой системы координат {wcs_norm}.",
            )
        )

    valid = not any(it.severity == "error" for it in issues)
    return ProbingVerificationReport(
        valid=valid,
        system=system,
        target_wcs=wcs_norm,
        spindle_safe=spindle_safe,
        probe_activation_balanced=probe_balanced,
        wcs_update_present=wcs_present,
        cycles_detected=cycles_detected,
        issues=issues,
    )


def generate_probing_program(spec: ProbingProgramSpec) -> ProbingProgramResult:
    """Generate and independently verify a CNC touch-probe alignment program."""
    if not spec.operations:
        raise ValueError("ProbingProgramSpec.operations must contain at least one probing cycle.")
    wcs_idx = _WCS_TO_INDEX[spec.target_wcs]
    if spec.system == "renishaw":
        lines = _generate_renishaw(spec, wcs_idx)
    elif spec.system == "sinumerik":
        lines = _generate_sinumerik(spec, wcs_idx)
    elif spec.system == "heidenhain":
        lines = _generate_heidenhain(spec, wcs_idx)
    elif spec.system == "blum":
        lines = _generate_blum(spec, wcs_idx)
    else:
        lines = _generate_baltsystem(spec, wcs_idx)

    gcode = "\n".join(lines) + "\n"
    verification = verify_probing_program(gcode, spec.system, target_wcs=spec.target_wcs)

    # Estimate cycle time (approach + touch strokes + tool change)
    touches_per_cycle = {
        "z_surface": 1,
        "x_edge": 1,
        "y_edge": 1,
        "boss": 4,
        "bore": 4,
        "pocket": 4,
        "corner_xy": 2,
        "angle_align": 2,
    }
    est_sec = 8.0  # probe load & activate
    for op in spec.operations:
        n_touch = touches_per_cycle[op.cycle]
        stroke_mm = op.approach_clearance_mm + op.overtravel_mm
        est_sec += n_touch * (stroke_mm / spec.measure_feed_mm_min * 60.0 + 1.2)
        est_sec += (spec.z_safe_mm * 2.0) / spec.protected_feed_mm_min * 60.0

    info = _SYSTEM_CATALOG[spec.system]
    return ProbingProgramResult(
        system=spec.system,
        system_name=info.name,
        target_wcs=spec.target_wcs,
        wcs_index=wcs_idx,
        cycles_count=len(spec.operations),
        estimated_time_sec=round(math.ceil(est_sec * 10.0) / 10.0, 1),
        gcode=gcode,
        lines_count=len(lines),
        verification=verification,
    )
