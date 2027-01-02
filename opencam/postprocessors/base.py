"""Base modular CNC postprocessor interface and formatting utilities."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from opencam.models.cldata import SetupToolpath
from opencam.models.machines import MachineProfile

_TRANSLIT = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "E", "Ж": "ZH",
    "З": "Z", "И": "I", "Й": "J", "К": "K", "Л": "L", "М": "M", "Н": "N", "О": "O",
    "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U", "Ф": "F", "Х": "X", "Ц": "CZ",
    "Ч": "CH", "Ш": "SH", "Щ": "SHH", "Ъ": "", "Ы": "Y", "Ь": "", "Э": "E", "Ю": "YU",
    "Я": "YA", "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n",
    "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x",
    "ц": "cz", "ч": "ch", "ш": "sh", "щ": "shh", "ъ": "", "ы": "y", "ь": "", "э": "e",
    "ю": "yu", "я": "ya", "Ø": "D", "ø": "d", "°": "deg", "—": "-", "–": "-",
}


def sanitize_comment(text: str) -> str:
    """Transliterate Cyrillic and strip unsafe parentheses for CNC controllers."""
    out = []
    for ch in text:
        if ch in ("(", ")"):
            continue
        if ch in _TRANSLIT:
            out.append(_TRANSLIT[ch])
        elif 32 <= ord(ch) <= 126:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out).strip()


def fmt_num(value: float, decimals: int = 3) -> str:
    """Format CNC coordinate with trailing decimal point (e.g. 27.0 -> '27.', 1.500 -> '1.5')."""
    if abs(value) < 5e-5:
        value = 0.0
    s = f"{value:.{decimals}f}".rstrip("0")
    if not s.endswith("."):
        return s
    return s


def normalize_surface_normal(
    normal: Optional[tuple[float, float, float]],
) -> Optional[tuple[float, float, float]]:
    """Return unit 3D surface normal (nx, ny, nz) or None if missing/degenerate."""
    if normal is None:
        return None
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    if not (math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz)):
        return None
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    if mag < 1e-9:
        return None
    return (round(nx / mag, 5), round(ny / mag, 5), round(nz / mag, 5))


def sync_mill_feed_mode(
    ctx: PostContext,
    feed_mode: Optional[str],
    *,
    is_mill: bool,
    is_rapid: bool,
    words: list[str],
) -> None:
    """Emit modal G93 / G94 / G95 transitions on milling blocks and restore G94 before normal feeds or rapids."""
    if not is_mill:
        return
    if not is_rapid and feed_mode == "G93":
        if ctx.modal_feed_mode != "G93":
            words.append("G93")
            ctx.modal_feed_mode = "G93"
            ctx.modal_f = None
    elif not is_rapid and feed_mode == "G95":
        if ctx.modal_feed_mode != "G95":
            words.append("G95")
            ctx.modal_feed_mode = "G95"
            ctx.modal_f = None
    elif not is_rapid and feed_mode == "G94":
        if ctx.modal_feed_mode != "G94":
            words.append("G94")
            ctx.modal_feed_mode = "G94"
            ctx.modal_f = None
    elif ctx.modal_feed_mode == "G93":
        words.append("G94")
        ctx.modal_feed_mode = "G94"
        ctx.modal_f = None


def restore_g94_if_g93(ctx: PostContext) -> None:
    """Ensure active G93 inverse-time mode is cancelled back to G94 before cycles, tool change, polar off or op end."""
    if ctx.modal_feed_mode == "G93":
        ctx.lines.append("G94")
        ctx.modal_feed_mode = "G94"
        ctx.modal_f = None


def resolve_tap_rpm(
    tap_rpm: int | float | None,
    ctx: PostContext,
    *,
    default_rpm: int = 400,
) -> int:
    """Resolve effective positive spindle RPM for rigid tapping (never zero)."""
    if tap_rpm is not None and float(tap_rpm) > 0.0:
        return max(1, int(round(float(tap_rpm))))
    if ctx.spindle_rpm and float(ctx.spindle_rpm) > 0.0:
        return max(1, int(round(float(ctx.spindle_rpm))))
    return max(1, int(default_rpm))


def compute_tap_feed(
    pitch: float,
    tap_rpm: int | float | None,
    ctx: PostContext,
    *,
    is_mill: bool,
    block_feed_mode: Optional[str] = None,
) -> float:
    """Compute rigid tapping feed rate respecting modal G94 (mm/min = pitch*RPM) vs G95/G99 (mm/rev = pitch)."""
    active_mode = (block_feed_mode or ctx.modal_feed_mode or "").upper()
    if (not is_mill) or active_mode in {"G95", "G99"}:
        return float(pitch)
    rpm = float(resolve_tap_rpm(tap_rpm, ctx))
    return float(pitch) * rpm


def has_active_g43(lines: list[str]) -> bool:
    """Return True if standard G43 length compensation is active and not yet cancelled by G49."""
    for ln in reversed(lines):
        s = ln.strip()
        if s == "G49" or " G49" in s or s.startswith(("G49 ", "G43.4", "G234", "G169")):
            return False
        if s == "G43" or s.startswith("G43 ") or " G43 " in s:
            return True
    return False


def _resolve_plane_axis(
    tool_axis: Optional[tuple[float, float, float]],
    a_deg: Optional[float],
    b_deg: Optional[float],
    c_deg: Optional[float],
    kinematics: str = "AC_TABLE",
) -> tuple[float, float, float]:
    """Resolve unit tool-axis vector for a TILTED_PLANE_ON block from explicit tool_axis or rotary angles."""
    if tool_axis is not None:
        alen = math.sqrt(tool_axis[0] ** 2 + tool_axis[1] ** 2 + tool_axis[2] ** 2)
        if alen > 1e-9:
            return (tool_axis[0] / alen, tool_axis[1] / alen, tool_axis[2] / alen)
    ar = math.radians(a_deg or 0.0)
    br = math.radians(b_deg or 0.0)
    cr = math.radians(c_deg or 0.0)
    if kinematics == "AC_TABLE" and (b_deg is None or abs(b_deg) < 1e-6):
        sa, ca = math.sin(ar), math.cos(ar)
        return (sa * math.sin(cr), -sa * math.cos(cr), ca)
    sb, cb = math.sin(br), math.cos(br)
    return (sb * math.cos(cr), sb * math.sin(cr), cb)


def tilted_plane_basis(
    axis_vec: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Build deterministic right-handed orthonormal tilted working plane basis (u, v, n) matching simulation."""
    alen = math.sqrt(axis_vec[0] ** 2 + axis_vec[1] ** 2 + axis_vec[2] ** 2)
    n = (axis_vec[0] / alen, axis_vec[1] / alen, axis_vec[2] / alen) if alen > 1e-9 else (0.0, 0.0, 1.0)
    ref = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    ux = ref[1] * n[2] - ref[2] * n[1]
    uy = ref[2] * n[0] - ref[0] * n[2]
    uz = ref[0] * n[1] - ref[1] * n[0]
    ul = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
    u = (ux / ul, uy / ul, uz / ul)
    v = (
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    )
    return u, v, n


def tilted_plane_euler_zxz(
    tool_axis: Optional[tuple[float, float, float]],
    a_deg: Optional[float] = None,
    b_deg: Optional[float] = None,
    c_deg: Optional[float] = None,
    kinematics: str = "AC_TABLE",
) -> tuple[float, float, float]:
    """Compute exact Z-X-Z Euler angles (I, J, K) for Fanuc/Mazak/Okuma/Haas G68.2 so Rz(I)*Rx(J)*Rz(K) = [u, v, n]."""
    ax = _resolve_plane_axis(tool_axis, a_deg, b_deg, c_deg, kinematics)
    u, v, n = tilted_plane_basis(ax)
    j_rad = math.acos(max(-1.0, min(1.0, n[2])))
    j_deg = math.degrees(j_rad)
    if abs(math.sin(j_rad)) > 1e-6:
        i_deg = math.degrees(math.atan2(n[0], -n[1]))
        k_deg = math.degrees(math.atan2(u[2], v[2]))
    else:
        i_deg = math.degrees(math.atan2(u[1], u[0]))
        k_deg = 0.0
    return (round(i_deg, 3), round(j_deg, 3), round(k_deg, 3))


def tilted_plane_zyx_angles(
    tool_axis: Optional[tuple[float, float, float]],
    a_deg: Optional[float] = None,
    b_deg: Optional[float] = None,
    c_deg: Optional[float] = None,
    kinematics: str = "AC_TABLE",
) -> tuple[float, float, float]:
    """Compute exact Z-Y-X angles (rotZ, rotY, rotX) for Sinumerik CYCLE800(MODE=57) & Heidenhain PLANE SPATIAL."""
    ax = _resolve_plane_axis(tool_axis, a_deg, b_deg, c_deg, kinematics)
    u, v, n = tilted_plane_basis(ax)
    b_rad = math.asin(max(-1.0, min(1.0, -u[2])))
    b_out = math.degrees(b_rad)
    if abs(math.cos(b_rad)) > 1e-6:
        a_out = math.degrees(math.atan2(u[1], u[0]))
        c_out = math.degrees(math.atan2(v[2], n[2]))
    else:
        c_out = 0.0
        a_out = math.degrees(math.atan2(-v[0], v[1])) if u[2] < 0.0 else math.degrees(math.atan2(v[0], v[1]))
    return (round(a_out, 3), round(b_out, 3), round(c_out, 3))


_COOLANT_CODE_RE = re.compile(r"^(?:[Mm]\d{1,3}(?:\s+[Mm]\d{1,3})*)?$")
_ANY_NC_WORD_RE = re.compile(
    r"([A-Za-z])\s*=?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
)
_UNSAFE_MACRO_OR_FRAME_RE = re.compile(
    r"(?:#\s*(?:\d+|\[)|\$P_|\b(?:TRANS|ATRANS|ROT|AROT|SCALE|ASCALE|MIRROR|AMIRROR|CYCLE\d+|GOTO|WHILE|IF)\b"
    r"|\bCYCL\s+DEF\b|\bPLANE\s+(?:SPATIAL|EULER|RESET)\b|\bFUNCTION\s+TCPM\b|\bL\s+[XYZABC][+-]?\d)",
    re.IGNORECASE,
)
_SAFE_HEADER_G_CODES = {17, 18, 19, 21, 40, 49, 54, 64, 80, 90, 94, 98, 99, 103}
_FORBIDDEN_COORD_LETTERS = set("XYZABCUVWRIJKFS")
_FORBIDDEN_STATE_LETTERS = set("THD")
_CRITICAL_STATE_M_CODES = {
    0, 1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 19, 23, 24, 29, 30, 98, 99, 110, 111, 203, 204,
}


def _strip_nc_comments(line: str) -> str:
    no_paren = re.sub(r"\([^)]*\)", " ", line)
    no_quotes = re.sub(r'"[^"]*"', '""', no_paren)
    return no_quotes.split(";", 1)[0].strip()


def find_unsafe_nc_injection(raw_line: str, *, allow_header_modals: bool = False) -> Optional[str]:
    """Detect motion, coordinate, offset-shift, tool/spindle/offset state, unit-switch, or Macro-B tokens."""
    code = _strip_nc_comments(raw_line)
    if not code:
        return None
    if _UNSAFE_MACRO_OR_FRAME_RE.search(code):
        return f"macro/frame/cycle command in '{raw_line}'"

    words = [(m.group(1).upper(), float(m.group(2))) for m in _ANY_NC_WORD_RE.finditer(code)]
    if not words:
        return None

    if not allow_header_modals:
        for let, val in words:
            if let == "G" or let in _FORBIDDEN_COORD_LETTERS or let in _FORBIDDEN_STATE_LETTERS:
                return f"geometry/tool/offset/mode token '{let}{val:g}' in '{raw_line}'"
            if let == "M" and abs(val - round(val)) < 1e-3 and int(round(val)) in _CRITICAL_STATE_M_CODES:
                return f"critical spindle/tool-change/program-control token 'M{int(round(val)):02d}' in '{raw_line}'"
        return None

    g_ints = [int(round(val)) for let, val in words if let == "G" and abs(val - round(val)) < 1e-3]
    g_floats = [val for let, val in words if let == "G" and abs(val - round(val)) >= 1e-3]
    if g_floats:
        return f"non-integer G-code {g_floats[0]} in '{raw_line}'"

    has_supa = bool(re.search(r"\bSUPA\b", code, re.IGNORECASE))
    has_g53 = 53 in g_ints or has_supa
    has_g28_30 = 28 in g_ints or 30 in g_ints

    if has_g53:
        # Allow pure zero-coordinate machine retract such as 'G53 G00 Z0' or 'SUPA G0 Z0 D0'
        allowed_g = {0, 53, 90}
        if any(g not in allowed_g for g in g_ints):
            return f"unsafe G-code combination with G53/SUPA in '{raw_line}'"
        for let, val in words:
            if let in {"G", "N"}:
                continue
            if let == "D" and abs(val) <= 1e-6:
                continue
            if let == "M" and (abs(val - round(val)) >= 1e-3 or int(round(val)) not in _CRITICAL_STATE_M_CODES):
                continue
            if let in {"X", "Y", "Z"} and abs(val) <= 1e-6:
                continue
            return f"non-zero or unsafe axis/state '{let}{val:g}' with G53/SUPA in '{raw_line}'"
        return None

    if has_g28_30:
        # G28/G30 in G90 (or without explicit G91) traverses an intermediate WCS coordinate and can crash!
        if 91 not in g_ints or 90 in g_ints:
            return f"G28/G30 requires explicit incremental G91 and zero intermediate axes in '{raw_line}'"
        allowed_g28 = {0, 28, 30, 91}
        if any(g not in allowed_g28 for g in g_ints):
            return f"unsafe G-code combination with G28/G30 in '{raw_line}'"
        for let, val in words:
            if let in {"G", "N"}:
                continue
            if let == "M" and (abs(val - round(val)) >= 1e-3 or int(round(val)) not in _CRITICAL_STATE_M_CODES):
                continue
            if let in {"X", "Y", "Z"} and abs(val) <= 1e-6:
                continue
            return f"non-zero intermediate axis/state '{let}{val:g}' in G28/G30 header/footer '{raw_line}'"
        return None

    for g in g_ints:
        if g not in _SAFE_HEADER_G_CODES:
            return f"disallowed G-code G{g} in header/footer '{raw_line}'"
    for let, val in words:
        if let in _FORBIDDEN_COORD_LETTERS or let in _FORBIDDEN_STATE_LETTERS:
            return f"coordinate/feed/spindle/tool/offset token '{let}{val:g}' in header/footer '{raw_line}'"
        if let == "M" and abs(val - round(val)) < 1e-3 and int(round(val)) in {3, 4, 5, 6}:
            return f"critical spindle/tool-change token 'M{int(round(val)):02d}' in header/footer '{raw_line}'"
        if let in {"P", "Q", "L"} and 103 not in g_ints and 64 not in g_ints:
            return f"parameter token '{let}{val:g}' in header/footer '{raw_line}'"
    return None


class PostProcessorConfig(BaseModel):
    """Shop-customizable CNC postprocessor formatting, retract, arc & HSM smoothing options."""

    model_config = ConfigDict(extra="forbid")

    arc_format: Literal["R", "IJ"] = "R"
    retract_mode: Literal["G28", "G53", "SUPA"] = "G28"
    drill_q_unit: Literal["auto", "mm", "micron"] = "auto"
    use_line_numbers: bool = False
    line_number_start: int = Field(default=10, ge=1)
    line_number_step: int = Field(default=10, ge=1)
    hsm_smoothing_enabled: bool = True
    hsm_tolerance_mm: float = Field(default=0.01, gt=0.0, le=0.5)
    hsm_mode: Literal["rough", "semi", "finish"] = "finish"
    emit_optional_stop_m01: bool = True
    force_decimal_point: bool = True
    tool_change_style: Literal["auto", "T_M06", "M06_T", "T_4DIGIT"] = "auto"
    coolant_on_code: str = "M08"
    coolant_off_code: str = "M09"
    program_header_lines: list[str] = Field(default_factory=list)
    program_footer_lines: list[str] = Field(default_factory=list)

    @field_validator("coolant_on_code", "coolant_off_code")
    @classmethod
    def _validate_coolant_code(cls, v: str) -> str:
        raw = str(v)
        if "\n" in raw or "\r" in raw or ";" in raw:
            raise ValueError("Coolant code must be a single-line M-code token without newlines or comments")
        s = raw.strip().upper()
        if not _COOLANT_CODE_RE.match(s):
            raise ValueError(
                f"Invalid coolant code '{raw}': only empty string or M-codes (e.g. 'M08', 'M09', 'M88') are allowed"
            )
        for m in re.finditer(r"M(\d{1,3})", s):
            mi = int(m.group(1))
            if mi in _CRITICAL_STATE_M_CODES:
                raise ValueError(
                    f"Disallowed critical machine-state M-code 'M{mi:02d}' in coolant setting '{raw}' "
                    "(spindle/tool-change/program-stop M-codes cannot be injected as coolant)"
                )
        return s

    @field_validator("program_header_lines", "program_footer_lines")
    @classmethod
    def _validate_header_footer_lines(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        for ln in v:
            raw = str(ln)
            if "\n" in raw or "\r" in raw:
                raise ValueError("Header/footer lines must be single-line entries without embedded newlines")
            reason = find_unsafe_nc_injection(raw, allow_header_modals=True)
            if reason is not None:
                raise ValueError(
                    f"Unsafe motion/coordinate/offset command rejected in program header/footer ({reason}): '{raw}'"
                )
            cleaned.append(raw)
        return cleaned


POST_CONFIG_PRESETS: dict[str, PostProcessorConfig] = {
    "standard": PostProcessorConfig(),
    "haas_ngc_hsm": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
        emit_optional_stop_m01=True,
    ),
    "fanuc_31i_aicc": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G28",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
    ),
    "sinumerik_840d_mold": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="SUPA",
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
    ),
    "shop_safe_g53": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        hsm_smoothing_enabled=True,
        emit_optional_stop_m01=True,
    ),
    "fanuc_0itf": PostProcessorConfig(
        arc_format="R",
        retract_mode="G28",
        use_line_numbers=False,
        hsm_smoothing_enabled=False,
        emit_optional_stop_m01=True,
    ),
    "fanuc_31i_5axis": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.008,
        hsm_mode="finish",
    ),
    "haas_ngc_lathe": PostProcessorConfig(
        arc_format="R",
        retract_mode="G53",
        use_line_numbers=False,
        hsm_smoothing_enabled=False,
        emit_optional_stop_m01=True,
    ),
    "haas_ngc_vf": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=False,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
    ),
    "sinumerik_840d": PostProcessorConfig(
        arc_format="R",
        retract_mode="SUPA",
        use_line_numbers=False,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
    ),
    "sinumerik_one_5axis": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="SUPA",
        use_line_numbers=False,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.005,
        hsm_mode="finish",
    ),
    "heidenhain_tnc640": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
    ),
    "mazak_smoothx_integrex": PostProcessorConfig(
        arc_format="R",
        retract_mode="G53",
        use_line_numbers=False,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
        emit_optional_stop_m01=True,
    ),
    "okuma_osp_p300l": PostProcessorConfig(
        arc_format="R",
        retract_mode="G53",
        use_line_numbers=False,
        hsm_smoothing_enabled=False,
        emit_optional_stop_m01=True,
    ),
    "okuma_osp_p300m_5axis": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.008,
        hsm_mode="finish",
    ),
    "brother_speedio_c00": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=False,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
        emit_optional_stop_m01=True,
    ),
    "syntec_22ta": PostProcessorConfig(
        arc_format="R",
        retract_mode="G53",
        use_line_numbers=False,
        hsm_smoothing_enabled=True,
        hsm_tolerance_mm=0.01,
        hsm_mode="finish",
        emit_optional_stop_m01=True,
    ),
    "baltsystem_nc210_lathe": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
        hsm_smoothing_enabled=False,
        emit_optional_stop_m01=True,
    ),
    "baltsystem_nc310_mill": PostProcessorConfig(
        arc_format="IJ",
        retract_mode="G53",
        use_line_numbers=True,
        line_number_start=10,
        line_number_step=10,
        hsm_smoothing_enabled=False,
        emit_optional_stop_m01=True,
    ),
}


def get_post_config_preset(name: str) -> PostProcessorConfig:
    k = name.lower().strip()
    if k not in POST_CONFIG_PRESETS:
        raise KeyError(f"Unknown postprocessor config preset '{name}'. Available: {sorted(POST_CONFIG_PRESETS)}")
    return POST_CONFIG_PRESETS[k].model_copy(deep=True)


def list_post_config_presets() -> dict[str, dict[str, object]]:
    return {k: v.model_dump() for k, v in POST_CONFIG_PRESETS.items()}


def apply_line_numbers(lines: list[str], cfg: PostProcessorConfig) -> list[str]:
    """Prefix executable NC blocks with unique N-numbers while preserving %, O-headers, comments & existing N-labels."""
    if not cfg.use_line_numbers:
        return lines
    reserved: set[int] = set()
    for ln in lines:
        s = ln.strip()
        if s.startswith("N") and len(s) > 1 and s[1].isdigit():
            j = 1
            while j < len(s) and s[j].isdigit():
                j += 1
            reserved.add(int(s[1:j]))

    out: list[str] = []
    n = cfg.line_number_start
    for ln in lines:
        s = ln.strip()
        if (
            not s
            or s == "%"
            or s.startswith("O")
            or s.startswith(";")
            or (s.startswith("(") and s.endswith(")"))
            or (s.startswith("N") and len(s) > 1 and s[1].isdigit())
        ):
            out.append(ln)
        else:
            while n in reserved:
                n += cfg.line_number_step
            reserved.add(n)
            out.append(f"N{n} {ln}")
            n += cfg.line_number_step
    return out


_DECIMAL_AXIS_RE = re.compile(r"([XYZABCUVWRIJKFSPQ]-?\d+)\.(?!\d)")
_TOOL_TM06_RE = re.compile(r"(?<![A-Za-z0-9_.])T0*(\d{1,3})\s+M0?6(?![A-Za-z0-9_.])")
_TOOL_M06T_RE = re.compile(r"(?<![A-Za-z0-9_.])M0?6\s+T0*(\d{1,3})(?![A-Za-z0-9_.])")
_TOOL_4D_RE = re.compile(r"(?<![A-Za-z0-9_.])T(\d{2})(\d{2})(?!\d)")
_M08_RE = re.compile(r"(?<![A-Za-z0-9_.])M0?8(?![A-Za-z0-9_.])")
_M09_RE = re.compile(r"(?<![A-Za-z0-9_.])M0?9(?![A-Za-z0-9_.])")


def _transform_code_segment(segment: str, cfg: PostProcessorConfig, dialect: str) -> str:
    s = segment
    cool_on = (cfg.coolant_on_code or "").strip().upper()
    if cool_on != "M08":
        s = _M08_RE.sub(cool_on, s)
    cool_off = (cfg.coolant_off_code or "").strip().upper()
    if cool_off != "M09":
        s = _M09_RE.sub(cool_off, s)

    if cfg.tool_change_style != "auto" and dialect != "heidenhain":
        def _fmt_tc(num: int) -> str:
            if cfg.tool_change_style == "T_M06":
                return f"T{num:02d} M06"
            if cfg.tool_change_style == "M06_T":
                return f"M06 T{num:02d}"
            return f"T{num:02d}{num:02d}"

        if _TOOL_TM06_RE.search(s):
            s = _TOOL_TM06_RE.sub(lambda m: _fmt_tc(int(m.group(1))), s)
        elif _TOOL_M06T_RE.search(s):
            s = _TOOL_M06T_RE.sub(lambda m: _fmt_tc(int(m.group(1))), s)
        elif _TOOL_4D_RE.search(s):
            s = _TOOL_4D_RE.sub(lambda m: _fmt_tc(int(m.group(1))), s)

    if not cfg.force_decimal_point:
        s = _DECIMAL_AXIS_RE.sub(r"\1", s)

    return re.sub(r" {2,}", " ", s)


def apply_post_config_transforms(
    gcode: str,
    cfg: Optional[PostProcessorConfig],
    dialect: str = "fanuc",
) -> str:
    """Apply shop-level PostProcessorConfig transforms (coolant, tool-change syntax, decimal point) outside comments."""
    if cfg is None:
        return gcode
    cool_on = (cfg.coolant_on_code or "").strip().upper()
    cool_off = (cfg.coolant_off_code or "").strip().upper()
    needs_work = (
        (not cfg.force_decimal_point)
        or (cfg.tool_change_style != "auto")
        or (cool_on != "M08")
        or (cool_off != "M09")
    )
    if not needs_work:
        return gcode

    trailing_nl = gcode.endswith("\n")
    out_lines: list[str] = []
    for line in gcode.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";") or (stripped.startswith("(") and stripped.endswith(")")):
            out_lines.append(line)
            continue

        if dialect in {"sinumerik", "heidenhain"}:
            if ";" in line:
                idx = line.index(";")
                new_code = _transform_code_segment(line[:idx], cfg, dialect).rstrip()
                comment = line[idx:]
                new_line = f"{new_code} {comment}".strip() if new_code else comment
            else:
                new_line = _transform_code_segment(line, cfg, dialect).strip()
        else:
            parts = re.split(r"(\([^)]*\))", line)
            for i in range(0, len(parts), 2):
                if parts[i]:
                    parts[i] = _transform_code_segment(parts[i], cfg, dialect)
            new_line = "".join(parts).strip()

        # Drop lines that became empty (or only an N-number) after removing coolant token
        if not new_line or re.fullmatch(r"N\d+", new_line):
            continue
        out_lines.append(new_line)

    return "\n".join(out_lines) + ("\n" if trailing_nl else "")


@dataclass
class PostContext:
    """Modal state tracker for clean, non-redundant CNC G-code generation."""

    machine: MachineProfile
    wcs_code: str = "G54"
    config: PostProcessorConfig = field(default_factory=PostProcessorConfig)
    modal_g: Optional[str] = None
    modal_x: Optional[float] = None
    modal_y: Optional[float] = None
    modal_z: Optional[float] = None
    modal_a: Optional[float] = None
    modal_b: Optional[float] = None
    modal_c: Optional[float] = None
    modal_w: Optional[float] = None
    modal_f: Optional[float] = None
    modal_feed_mode: Optional[str] = None
    spindle_rpm: float = 0.0
    coolant_on: bool = False
    spindle_on: bool = False
    live_spindle_on: bool = False
    c_axis_engaged: bool = False
    polar_active: bool = False
    rtcp_active: bool = False
    tilted_plane_active: bool = False
    smoothing_active: bool = False
    tnrc_active: bool = False
    comp_3d_active: bool = False
    comp_3d_side: str = "left"
    wcs_emitted: bool = False
    lines: list[str] = field(default_factory=list)

    def reset_motion_modals(self) -> None:
        self.modal_g = None
        self.modal_x = None
        self.modal_y = None
        self.modal_z = None
        self.modal_a = None
        self.modal_b = None
        self.modal_c = None
        self.modal_w = None
        self.modal_f = None


class PostProcessor(ABC):
    """Abstract base class for clean-room CNC postprocessors."""

    key: str = "base"
    display_name: str = "Base Postprocessor"
    file_extension: str = ".nc"

    @classmethod
    def default_config(cls) -> PostProcessorConfig:
        """Default controller formatting configuration for this built-in postprocessor."""
        return PostProcessorConfig()

    @abstractmethod
    def post_process(
        self,
        setup_tp: SetupToolpath,
        machine: MachineProfile,
        wcs_code: str = "G54",
        config: Optional[PostProcessorConfig] = None,
    ) -> str:
        """Convert SetupToolpath CLData IR into controller-ready NC G-code."""


_REGISTRY: dict[str, type[PostProcessor]] = {}


def register_postprocessor(cls: type[PostProcessor]) -> type[PostProcessor]:
    _REGISTRY[cls.key] = cls
    return cls


def get_postprocessor(key: str) -> PostProcessor:
    k = key.lower().strip()
    if k not in _REGISTRY:
        raise KeyError(f"Unknown postprocessor '{key}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[k]()


def list_postprocessors() -> list[dict[str, str]]:
    return [
        {"key": cls.key, "name": cls.display_name, "extension": cls.file_extension}
        for cls in _REGISTRY.values()
    ]
