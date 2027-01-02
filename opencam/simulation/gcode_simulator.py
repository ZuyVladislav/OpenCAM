"""G-Code-Driven Kinematic CNC Simulator (9 Controllers) + Fanuc Macro B + 5X Tri-Dexel IPW.

Simulates final NC programs directly across all 9 OpenCAM controller dialects:
`fanuc`, `haas`, `sinumerik`, `heidenhain`, `mazak`, `okuma`, `brother`, `syntec`, `baltsystem`.

Key capabilities:
1. Full Fanuc Macro B preprocessor & expression evaluator (`expand_macro_b`):
   - Local arguments (`#1..#33` mapped from `G65 Pxxxx A..Z`), common (`#100..#199`),
     persistent (`#500..#531`), and current-position system variables (`#5001..#5003`).
   - Safe recursive-descent arithmetic/trigonometric expression parser (`[...]`, `+ - * / MOD`,
     `SIN/COS/TAN/ASIN/ACOS/ATAN/SQRT/ABS/ROUND/FIX/FUP/LN/EXP`).
   - Control flow: `IF [cond] GOTO n`, `IF [cond] THEN <stmt>`, `GOTO n`,
     nested `WHILE [cond] DO m ... END m` (`EQ/NE/GT/LT/GE/LE/AND/OR/XOR`),
     subprograms `M98 Pxxxx [Lnn] / M99`, and parametric macro calls `G65 Pxxxx ...`.
2. Kinematic 3/3+2/5-axis NC simulation (`simulate_gcode_kinematic`):
   - Cutter radius compensation `G41` / `G42` / `G40` with exact 2D normal offset on `G17`/`G18`/`G19`.
   - 5-axis RTCP / TCPM: `G43.4` (Fanuc/Mazak/Brother/Syntec), `G234` (Haas), `G169` (Okuma),
     `TRAORI`/`TRAFOOF` (Sinumerik), `M128`/`M129` & `FUNCTION TCPM` (Heidenhain).
   - 3+2 tilted working planes: `G68.2`/`G69`, `CYCLE800(...)`, `PLANE SPATIAL ... / PLANE RESET`.
   - Canned drilling/tapping cycles: `G81`, `G82`, `G83`, `G84`, `G85`, `G80`,
     Sinumerik `CYCLE81`–`CYCLE84`, Heidenhain `CYCL DEF 200`/`207` + `CYCL CALL`.
   - Optional 3-direction Rust `TriDexelStock` 5-axis IPW removal (zero undercut blind spots)
     and `±0.005 mm` deviation map evaluation.
"""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opencam.simulation.backplotter import SUPPORTED_BACKPLOT_DIALECTS
from opencam.simulation.engine import HAS_RUST_SIM, _rust_sim
from opencam.simulation.kinematics import forward_tool_axis


def _resolve_rust_sim() -> Any:
    """Resolve native Rust opencam_sim dynamically (fail-closed if disabled or unavailable)."""
    import opencam.simulation.engine as _eng

    if not HAS_RUST_SIM or _rust_sim is None:
        return None
    if not getattr(_eng, "HAS_RUST_SIM", True) or getattr(_eng, "_rust_sim", None) is None:
        return None
    if "opencam_sim" in sys.modules and sys.modules["opencam_sim"] is None:
        return None
    return _rust_sim


def _euler_zxz_basis(
    i_deg: float, j_deg: float, k_deg: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Compute orthonormal 3+2 tilted working-plane basis (X', Y', Z') from Fanuc/Haas G68.2 Z-X-Z Euler angles."""
    ci, si = math.cos(math.radians(i_deg)), math.sin(math.radians(i_deg))
    cj, sj = math.cos(math.radians(j_deg)), math.sin(math.radians(j_deg))
    ck, sk = math.cos(math.radians(k_deg)), math.sin(math.radians(k_deg))
    # R = Rz(I) * Rx(J) * Rz(K)
    ux = (ci * ck - si * cj * sk, si * ck + ci * cj * sk, sj * sk)
    uy = (-ci * sk - si * cj * ck, -si * sk + ci * cj * ck, sj * ck)
    uz = (si * sj, -ci * sj, cj)
    return (ux, uy, uz)


def _euler_plane_basis(
    rx_deg: float, ry_deg: float, rz_deg: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Compute orthonormal 3+2 tilted working-plane basis (X', Y', Z') from Euler angles (deg)."""
    ax = math.radians(rx_deg)
    ay = math.radians(ry_deg)
    az = math.radians(rz_deg)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    ux = (cz * cy, sz * cy, -sy)
    uy = (cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx)
    uz = (cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx)
    return (ux, uy, uz)

SUPPORTED_SIM_DIALECTS: tuple[str, ...] = tuple(SUPPORTED_BACKPLOT_DIALECTS)

GCodeDialect = Literal[
    "auto",
    "fanuc",
    "haas",
    "sinumerik",
    "heidenhain",
    "mazak",
    "okuma",
    "brother",
    "syntec",
    "baltsystem",
]

# Fanuc Macro B standard argument letter -> local variable number (#1..#33)
_G65_ARG_MAP: dict[str, int] = {
    "A": 1,
    "B": 2,
    "C": 3,
    "I": 4,
    "J": 5,
    "K": 6,
    "D": 7,
    "E": 8,
    "F": 9,
    "H": 11,
    "M": 13,
    "Q": 17,
    "R": 18,
    "S": 19,
    "T": 20,
    "U": 21,
    "V": 22,
    "W": 23,
    "X": 24,
    "Y": 25,
    "Z": 26,
}

_BLOCK_NUM_RE = re.compile(r"^\s*N(\d+)\b", re.IGNORECASE)
_PROG_HDR_RE = re.compile(r"^\s*O(\d+)\b", re.IGNORECASE)
_VAR_ASSIGN_RE = re.compile(r"^\s*#(\d+|\[[^\]]+\])\s*=\s*(.+)$")
_IF_GOTO_RE = re.compile(r"^\s*IF\s*\[(.+)\]\s*GOTO\s*(\d+)\s*$", re.IGNORECASE)
_IF_THEN_RE = re.compile(r"^\s*IF\s*\[(.+)\]\s*THEN\s+(.+)$", re.IGNORECASE)
_GOTO_RE = re.compile(r"^\s*GOTO\s*(\d+)\s*$", re.IGNORECASE)
_WHILE_RE = re.compile(r"^\s*WHILE\s*\[(.+)\]\s*DO\s*(\d+)\s*$", re.IGNORECASE)
_END_DO_RE = re.compile(r"^\s*END\s*(\d+)\s*$", re.IGNORECASE)
_WORD_RE = re.compile(r"([A-Z]+)\s*=?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


class MacroBExpandResult(BaseModel):
    """Output of Fanuc Macro B expansion & variable trace."""

    valid: bool = True
    expanded_gcode: str
    expanded_lines: list[str] = Field(default_factory=list)
    source_line_map: list[int] = Field(default_factory=list)
    macro_calls: int = 0
    subprogram_calls: int = 0
    loop_iterations: int = 0
    variables: dict[str, float] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


class GCodeSimFrame(BaseModel):
    """Single reconstructed 3/5-axis kinematic frame from NC execution."""

    frame_index: int
    source_line: int
    motion: str  # rapid | linear | arc_cw | arc_ccw | cycle_drill
    x: float
    y: float
    z: float
    a_deg: float = 0.0
    b_deg: float = 0.0
    c_deg: float = 0.0
    tool_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    tool_number: int = 1
    feed_mm_min: float = 0.0
    rpm: float = 0.0
    rtcp_active: bool = False
    tilted_plane_active: bool = False
    comp_mode: str = "G40"  # G40 | G41 | G42 | G41.2 | G42.2 | CUT3DF_G41 | CUT3DF_G42 | LN_3D
    comp_3d_active: bool = False
    surface_normal: Optional[tuple[float, float, float]] = None
    g_modes: list[str] = Field(default_factory=list)


MAX_SIM_GCODE_CHARS = 8_000_000
MAX_SIM_GCODE_LINES = 200_000

_MULTILINE_C_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_MULTILINE_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")


def mask_multiline_nc_comments(gcode: str, dialect: str) -> str:
    """Mask /* ... */ and multiline (...) comments while preserving exact 1-based line numbers."""
    out = _MULTILINE_C_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), gcode)
    if dialect not in {"sinumerik", "heidenhain"}:
        out = _MULTILINE_PAREN_COMMENT_RE.sub(
            lambda m: ("\n" * m.group(0).count("\n")) if "\n" in m.group(0) else m.group(0),
            out,
        )
    return out


class GCodeSimSpec(BaseModel):
    """Input configuration for G-code-driven kinematic + 5X Tri-Dexel IPW simulation."""

    model_config = ConfigDict(allow_inf_nan=False)

    gcode: str = Field(min_length=1, max_length=MAX_SIM_GCODE_CHARS)
    dialect: GCodeDialect = "auto"
    stock_box: Optional[tuple[float, float, float, float, float, float]] = Field(
        default=None,
        description="Optional (x_min, x_max, y_min, y_max, z_min, z_max) stock box in mm",
    )
    tool_diameter_mm: float = Field(default=10.0, gt=0.2, le=200.0)
    tool_flute_length_mm: float = Field(default=28.0, gt=1.0, le=300.0)
    tool_shank_diameter_mm: Optional[float] = Field(default=None, gt=0.2, le=200.0)
    tool_shank_length_mm: float = Field(default=0.0, ge=0.0, le=300.0)
    tool_holder_diameter_mm: Optional[float] = Field(default=None, gt=1.0, le=250.0)
    tool_holder_length_mm: float = Field(default=0.0, ge=0.0, le=300.0)
    kinematics: str = Field(
        default="auto",
        description="5-axis machine kinematics: auto | AC_TABLE | BC_TABLE | BC_HEAD_TABLE | B_HEAD_TURNMILL",
    )
    machine_key: Optional[str] = Field(
        default=None,
        description="Optional machine profile key to inherit 5-axis kinematics (e.g. dmu50_5axis, mazak_integrex_i200)",
    )
    machine_home_xyz: Optional[tuple[float, float, float]] = Field(
        default=None,
        description="Optional machine home position (X, Y, Z) in workpiece coordinates for G28/G53 modeling",
    )
    wcs_machine_offset: Optional[tuple[float, float, float]] = Field(
        default=None,
        description="Optional WCS (G54) origin in machine coordinates for exact G53 transformation",
    )
    comp_3d_radius_mm: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional 3D surface compensation offset radius R_comp (defaults to tool_diameter_mm / 2)",
    )
    is_ball_end: bool = False
    run_tri_dexel: bool = True
    tri_dexel_resolution: tuple[int, int, int] = (36, 36, 24)
    deviation_tolerance_mm: float = Field(default=0.005, gt=0.0005, le=1.0)
    target_vertices: Optional[list[float]] = None
    target_indices: Optional[list[int]] = None
    target_normals: Optional[list[float]] = None
    initial_variables: dict[int, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_sim_bounds_and_limits(self) -> GCodeSimSpec:
        if self.gcode.count("\n") + 1 > MAX_SIM_GCODE_LINES:
            raise ValueError(f"G-code line count exceeds limit ({MAX_SIM_GCODE_LINES})")
        rx, ry, rz = self.tri_dexel_resolution
        if not (4 <= rx <= 256 and 4 <= ry <= 256 and 4 <= rz <= 256):
            raise ValueError("tri_dexel_resolution dimensions must each be in [4, 256]")
        if self.stock_box is not None:
            if not all(math.isfinite(v) for v in self.stock_box):
                raise ValueError("stock_box values must be finite numbers")
        if len(self.initial_variables) > 2048:
            raise ValueError("initial_variables exceeds maximum entry count (2048)")
        if not all(math.isfinite(v) for v in self.initial_variables.values()):
            raise ValueError("initial_variables values must be finite numbers")
        return self


class GCodeSimResult(BaseModel):
    """Full output of G-code-driven 9-controller kinematic & 5X Tri-Dexel IPW simulation."""

    valid: bool
    dialect: str
    macro_b_used: bool = False
    macro_calls: int = 0
    subprogram_calls: int = 0
    loop_iterations: int = 0
    final_variables: dict[str, float] = Field(default_factory=dict)

    rtcp_modes_detected: list[str] = Field(default_factory=list)
    tilted_planes_detected: list[str] = Field(default_factory=list)
    canned_cycles_detected: list[str] = Field(default_factory=list)
    cutter_comp_used: bool = False
    cutter_comp_balanced: bool = True
    comp_3d_used: bool = False
    comp_3d_modes_detected: list[str] = Field(default_factory=list)

    frame_count: int = 0
    cutting_moves: int = 0
    rapid_moves: int = 0
    arcs_count: int = 0
    estimated_time_sec: float = 0.0
    bounds: dict[str, float] = Field(default_factory=dict)

    tri_dexel_used: bool = False
    tri_dexel_summary: Optional[dict[str, Any]] = None
    deviation_map: Optional[dict[str, Any]] = None
    gouge_count: int = 0
    max_gouge_mm: float = 0.0
    release_gate: Literal["PASS", "FAIL", "NOT_VERIFIED", "UNSUPPORTED", "INCOMPLETE"] = "PASS"
    release_gate_reasons: list[str] = Field(default_factory=list)
    collisions: list[dict[str, Any]] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    frames: list[GCodeSimFrame] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Safe Recursive-Descent Evaluator for Fanuc Macro B Arithmetic & Logic
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(#\d+)"
    r"|(#)"
    r"|(\d+(?:\.\d*)?|\.\d+)"
    r"|([A-Za-z]+)"
    r"|(\[|\]|\+|\-|\*|/|,)"
    r")"
)


class _MacroExprParser:
    """Safe recursive-descent evaluator for Fanuc Macro B `[...]` expressions."""

    def __init__(self, expr: str, env: dict[int, float]) -> None:
        self.env = env
        self.tokens: list[str] = []
        pos = 0
        s = expr.strip()
        while pos < len(s):
            m = _TOKEN_RE.match(s, pos)
            if not m:
                raise ValueError(f"Unexpected character in Macro B expression near '{s[pos:pos+12]}'")
            tok = next(g for g in m.groups() if g is not None)
            self.tokens.append(tok.upper())
            pos = m.end()
        self.idx = 0

    def _peek(self) -> Optional[str]:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def _consume(self, expected: Optional[str] = None) -> str:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of Macro B expression")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}'")
        self.idx += 1
        return tok

    def parse(self) -> float:
        if len(self.tokens) > 256:
            raise ValueError("Macro B expression exceeds maximum token count (256)")
        val = self._parse_or()
        if self.idx < len(self.tokens):
            raise ValueError(f"Unexpected trailing token '{self.tokens[self.idx]}'")
        if not math.isfinite(val):
            raise ValueError("Non-finite Macro B expression value")
        return val

    def _parse_or(self) -> float:
        val = self._parse_and()
        while self._peek() in ("OR", "XOR"):
            op = self._consume()
            rhs = self._parse_and()
            if op == "OR":
                val = 1.0 if (abs(val) > 1e-9 or abs(rhs) > 1e-9) else 0.0
            else:
                val = 1.0 if ((abs(val) > 1e-9) ^ (abs(rhs) > 1e-9)) else 0.0
        return val

    def _parse_and(self) -> float:
        val = self._parse_cmp()
        while self._peek() == "AND":
            self._consume()
            rhs = self._parse_cmp()
            val = 1.0 if (abs(val) > 1e-9 and abs(rhs) > 1e-9) else 0.0
        return val

    def _parse_cmp(self) -> float:
        val = self._parse_add()
        while self._peek() in ("EQ", "NE", "GT", "LT", "GE", "LE"):
            op = self._consume()
            rhs = self._parse_add()
            eps = 1e-7
            if op == "EQ":
                res = abs(val - rhs) <= eps
            elif op == "NE":
                res = abs(val - rhs) > eps
            elif op == "GT":
                res = val > rhs + eps
            elif op == "LT":
                res = val < rhs - eps
            elif op == "GE":
                res = val >= rhs - eps
            else:
                res = val <= rhs + eps
            val = 1.0 if res else 0.0
        return val

    def _parse_add(self) -> float:
        val = self._parse_mul()
        while self._peek() in ("+", "-"):
            op = self._consume()
            rhs = self._parse_mul()
            val = val + rhs if op == "+" else val - rhs
        return val

    def _parse_mul(self) -> float:
        val = self._parse_unary()
        while self._peek() in ("*", "/", "MOD"):
            op = self._consume()
            rhs = self._parse_unary()
            if op == "*":
                val *= rhs
            elif op == "/":
                if abs(rhs) < 1e-12:
                    raise ValueError("Macro B division by zero")
                val /= rhs
            else:
                if abs(rhs) < 1e-12:
                    raise ValueError("Macro B MOD by zero")
                val = math.fmod(val, rhs)
        return val

    def _parse_unary(self) -> float:
        if self._peek() == "+":
            self._consume()
            return self._parse_unary()
        if self._peek() == "-":
            self._consume()
            return -self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> float:
        tok = self._peek()
        if tok is None:
            raise ValueError("Expected value in Macro B expression")
        if tok == "[":
            self._consume("[")
            val = self._parse_or()
            self._consume("]")
            return val
        if tok == "#":
            # Indirect variable addressing: #[expr] (e.g. #[#100 + 1])
            self._consume("#")
            self._consume("[")
            var_num = int(round(self._parse_or()))
            self._consume("]")
            return float(self.env.get(var_num, 0.0))
        if tok.startswith("#"):
            self._consume()
            var_num = int(tok[1:])
            return float(self.env.get(var_num, 0.0))
        if tok[0].isdigit() or tok[0] == ".":
            self._consume()
            return float(tok)
        # Built-in Macro B functions (degrees for trig per Fanuc ISO standard)
        fn = self._consume()
        self._consume("[")
        arg1 = self._parse_or()
        arg2: Optional[float] = None
        if self._peek() == ",":
            self._consume(",")
            arg2 = self._parse_or()
        self._consume("]")
        # Canonical Fanuc 2-argument arctangent syntax: ATAN[y]/[x]
        if fn == "ATAN" and arg2 is None and self._peek() == "/" and self.idx + 1 < len(self.tokens) and self.tokens[self.idx + 1] == "[":
            self._consume("/")
            self._consume("[")
            arg2 = self._parse_or()
            self._consume("]")
        if fn == "SIN":
            return math.sin(math.radians(arg1))
        if fn == "COS":
            return math.cos(math.radians(arg1))
        if fn == "TAN":
            return math.tan(math.radians(arg1))
        if fn == "ASIN":
            return math.degrees(math.asin(max(-1.0, min(1.0, arg1))))
        if fn == "ACOS":
            return math.degrees(math.acos(max(-1.0, min(1.0, arg1))))
        if fn == "ATAN":
            if arg2 is not None:
                return math.degrees(math.atan2(arg1, arg2))
            return math.degrees(math.atan(arg1))
        if fn == "SQRT":
            if arg1 < 0.0:
                raise ValueError(f"SQRT of negative value {arg1}")
            return math.sqrt(arg1)
        if fn == "ABS":
            return abs(arg1)
        if fn == "ROUND":
            return float(round(arg1))
        if fn == "FIX":
            return float(math.trunc(arg1))
        if fn == "FUP":
            return float(math.ceil(arg1) if arg1 >= 0.0 else math.floor(arg1))
        if fn == "LN":
            return math.log(max(arg1, 1e-12))
        if fn == "EXP":
            return math.exp(max(-50.0, min(50.0, arg1)))
        raise ValueError(f"Unknown Macro B function '{fn}'")


def _eval_macro_expr(expr: str, env: dict[int, float]) -> float:
    return _MacroExprParser(expr, env).parse()


def _substitute_inline_expressions(line: str, env: dict[int, float]) -> str:
    """Resolve `#[expr]`, `#nnn`, and `[expr]` tokens inside a G-code block to concrete numbers."""
    cur = line
    # Pre-resolve canonical Fanuc ATAN[y]/[x] before generic innermost-bracket substitution
    for _ in range(8):
        m_atan = re.search(r"\bATAN\[([^\[\]]+)\]/\[([^\[\]]+)\]", cur, flags=re.IGNORECASE)
        if not m_atan:
            break
        val_a = _eval_macro_expr(f"ATAN[{m_atan.group(1)}]/[{m_atan.group(2)}]", env)
        cur = cur[: m_atan.start()] + f"{val_a:.4f}" + cur[m_atan.end() :]

    # Resolve indirect variable references #[inner] first, then innermost [...] brackets
    for _ in range(20):
        m_ind = re.search(r"#\[([^\[\]]+)\]", cur)
        if m_ind:
            vn = int(round(_eval_macro_expr(m_ind.group(1), env)))
            cur = cur[: m_ind.start()] + f"{float(env.get(vn, 0.0)):.4f}" + cur[m_ind.end() :]
            continue
        m = re.search(r"([A-Z]+)?\[([^\[\]]+)\]", cur, flags=re.IGNORECASE)
        if not m:
            break
        fn_prefix = (m.group(1) or "").upper()
        inner = m.group(2)
        if fn_prefix in {
            "SIN", "COS", "TAN", "ASIN", "ACOS", "ATAN", "SQRT", "ABS", "ROUND", "FIX", "FUP", "LN", "EXP"
        }:
            val = _eval_macro_expr(f"{fn_prefix}[{inner}]", env)
            cur = cur[: m.start()] + f"{val:.4f}" + cur[m.end() :]
        else:
            val = _eval_macro_expr(inner, env)
            # Keep preceding axis letter (e.g. X[#100+10] -> X25.0000)
            cur = cur[: m.start(2) - 1] + f"{val:.4f}" + cur[m.end() :]

    # Then resolve bare `#nnn` references (e.g. X#100 Z#102)
    def _rep_var(m_var: re.Match[str]) -> str:
        vn = int(m_var.group(1))
        return f"{float(env.get(vn, 0.0)):.4f}"

    return re.sub(r"#(\d+)", _rep_var, cur)


def _strip_comments_keep_code(line: str, dialect: str) -> str:
    out = re.sub(r";[^\n]*", "", line)
    if dialect != "sinumerik":
        out = re.sub(r"\([^)]*\)", "", out)
    return out.strip()


def expand_macro_b(
    gcode: str,
    *,
    initial_variables: Optional[dict[int, float]] = None,
    max_expanded_blocks: int = 12_000,
    max_call_depth: int = 16,
) -> MacroBExpandResult:
    """Expand Fanuc Macro B (`#1..#531`, `IF/GOTO/THEN`, `WHILE/DO/END`, `G65`, `M98/M99`) into flat NC lines."""
    raw_lines = gcode.splitlines()

    # Split into main program + Oxxxx subprograms
    programs: dict[int, list[tuple[int, str]]] = {}
    main_lines: list[tuple[int, str]] = []
    cur_prog: Optional[int] = None
    first_prog_seen = False

    for idx, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped == "%":
            continue
        m_o = _PROG_HDR_RE.match(stripped)
        if m_o:
            pnum = int(m_o.group(1))
            if not first_prog_seen:
                first_prog_seen = True
                cur_prog = None
                main_lines.append((idx, raw))
                continue
            cur_prog = pnum
            programs.setdefault(pnum, [])
            continue
        if cur_prog is None:
            main_lines.append((idx, raw))
        else:
            programs[cur_prog].append((idx, raw))

    # Global/persistent variables (#100..#531 + system)
    global_vars: dict[int, float] = {int(k): float(v) for k, v in (initial_variables or {}).items()}
    local_stack: list[dict[int, float]] = [{}]

    def _merged_env() -> dict[int, float]:
        env = dict(global_vars)
        env.update(local_stack[-1])
        return env

    def _set_var(vnum: int, val: float) -> None:
        if 1 <= vnum <= 33:
            local_stack[-1][vnum] = val
        else:
            global_vars[vnum] = val

    expanded_lines: list[str] = []
    source_line_map: list[int] = []
    errors: list[str] = []
    stats = {"macro_calls": 0, "sub_calls": 0, "loop_iters": 0, "total_steps": 0}
    max_total_steps = max(200, max_expanded_blocks * 4)

    def _resolve_var_lhs(lhs_token: str, env: dict[int, float]) -> int:
        s_lhs = lhs_token.strip()
        if s_lhs.startswith("[") and s_lhs.endswith("]"):
            return int(round(_eval_macro_expr(s_lhs[1:-1], env)))
        return int(s_lhs)

    def _build_label_map(lines_list: list[tuple[int, str]]) -> dict[int, int]:
        labels: dict[int, int] = {}
        for pos, (_ln, txt) in enumerate(lines_list):
            m = _BLOCK_NUM_RE.match(txt)
            if m:
                labels[int(m.group(1))] = pos
        return labels

    def _execute_stream(lines_list: list[tuple[int, str]], depth: int) -> None:
        if depth > max_call_depth:
            errors.append(f"Macro/subprogram call depth exceeded limit ({max_call_depth}).")
            return
        labels = _build_label_map(lines_list)
        # Pre-index WHILE DO m -> matching END m
        while_to_end: dict[int, int] = {}
        end_to_while: dict[int, int] = {}
        do_stack: list[tuple[int, int]] = []
        for pos, (_ln, txt) in enumerate(lines_list):
            code = _strip_comments_keep_code(txt, "fanuc")
            code_no_n = _BLOCK_NUM_RE.sub("", code).strip()
            mw = _WHILE_RE.match(code_no_n)
            if mw:
                do_stack.append((int(mw.group(2)), pos))
                continue
            me = _END_DO_RE.match(code_no_n)
            if me:
                do_num = int(me.group(1))
                for s_idx in range(len(do_stack) - 1, -1, -1):
                    if do_stack[s_idx][0] == do_num:
                        w_pos = do_stack.pop(s_idx)[1]
                        while_to_end[w_pos] = pos
                        end_to_while[pos] = w_pos
                        break

        pc = 0
        while pc < len(lines_list):
            if errors:
                return
            stats["total_steps"] += 1
            if stats["total_steps"] > max_total_steps or len(expanded_lines) >= max_expanded_blocks:
                errors.append("Macro B execution hit max block/iteration safety limit.")
                return
            src_ln, raw_txt = lines_list[pc]
            code = _strip_comments_keep_code(raw_txt, "fanuc")
            if not code:
                pc += 1
                continue
            code_no_n = _BLOCK_NUM_RE.sub("", code).strip()

            # 1. M99 returns from subprogram / macro
            if re.search(r"\bM99\b", code_no_n, re.IGNORECASE):
                return

            # 2. Variable assignment: #100 = [expr] or #[#100] = [expr]
            m_asg = _VAR_ASSIGN_RE.match(code_no_n)
            if m_asg:
                try:
                    cur_env = _merged_env()
                    vnum = _resolve_var_lhs(m_asg.group(1), cur_env)
                    val = _eval_macro_expr(m_asg.group(2), cur_env)
                    _set_var(vnum, val)
                except Exception as exc:
                    errors.append(f"Line {src_ln}: {exc}")
                    return
                pc += 1
                continue

            # 3. IF [cond] GOTO n
            m_ig = _IF_GOTO_RE.match(code_no_n)
            if m_ig:
                try:
                    cond = _eval_macro_expr(m_ig.group(1), _merged_env())
                except Exception as exc:
                    errors.append(f"Line {src_ln}: {exc}")
                    return
                if abs(cond) > 1e-9:
                    tgt = int(m_ig.group(2))
                    if tgt not in labels:
                        errors.append(f"Line {src_ln}: GOTO target N{tgt} not found.")
                        return
                    pc = labels[tgt]
                    continue
                pc += 1
                continue

            # 4. IF [cond] THEN <statement>
            m_it = _IF_THEN_RE.match(code_no_n)
            if m_it:
                try:
                    cur_env = _merged_env()
                    cond = _eval_macro_expr(m_it.group(1), cur_env)
                    if abs(cond) > 1e-9:
                        stmt = m_it.group(2).strip()
                        m_sub_asg = _VAR_ASSIGN_RE.match(stmt)
                        if m_sub_asg:
                            _set_var(_resolve_var_lhs(m_sub_asg.group(1), cur_env), _eval_macro_expr(m_sub_asg.group(2), cur_env))
                        else:
                            resolved = _substitute_inline_expressions(stmt, cur_env)
                            expanded_lines.append(resolved)
                            source_line_map.append(src_ln)
                except Exception as exc:
                    errors.append(f"Line {src_ln}: {exc}")
                    return
                pc += 1
                continue

            # 5. Unconditional GOTO n
            m_gt = _GOTO_RE.match(code_no_n)
            if m_gt:
                tgt = int(m_gt.group(1))
                if tgt not in labels:
                    errors.append(f"Line {src_ln}: GOTO target N{tgt} not found.")
                    return
                pc = labels[tgt]
                continue

            # 6. WHILE [cond] DO m
            m_wh = _WHILE_RE.match(code_no_n)
            if m_wh:
                try:
                    cond = _eval_macro_expr(m_wh.group(1), _merged_env())
                except Exception as exc:
                    errors.append(f"Line {src_ln}: {exc}")
                    return
                if abs(cond) > 1e-9:
                    stats["loop_iters"] += 1
                    pc += 1
                else:
                    end_pos = while_to_end.get(pc)
                    if end_pos is None:
                        errors.append(f"Line {src_ln}: unmatched WHILE DO {m_wh.group(2)}.")
                        return
                    pc = end_pos + 1
                continue

            # 7. END m
            m_end = _END_DO_RE.match(code_no_n)
            if m_end:
                w_pos = end_to_while.get(pc)
                if w_pos is None:
                    errors.append(f"Line {src_ln}: unmatched END {m_end.group(1)}.")
                    return
                pc = w_pos
                continue

            # 8. G65 Pxxxx A.. Z.. parametric macro call
            if re.search(r"\bG65\b", code_no_n, re.IGNORECASE):
                resolved_call = _substitute_inline_expressions(code_no_n, _merged_env())
                words = [(w.upper(), float(v)) for w, v in _WORD_RE.findall(resolved_call)]
                p_word = next((int(round(v)) for w, v in words if w == "P"), None)
                l_cnt = next((max(1, int(round(v))) for w, v in words if w == "L"), 1)
                if l_cnt > max_expanded_blocks:
                    errors.append(f"Line {src_ln}: G65 repeat count L{l_cnt} exceeds safety limit ({max_expanded_blocks}).")
                    return
                if p_word is not None and p_word in programs:
                    local_frame: dict[int, float] = {}
                    for w, v in words:
                        if w in _G65_ARG_MAP:
                            local_frame[_G65_ARG_MAP[w]] = v
                    stats["macro_calls"] += l_cnt
                    for _ in range(l_cnt):
                        if errors:
                            return
                        local_stack.append(dict(local_frame))
                        try:
                            _execute_stream(programs[p_word], depth + 1)
                        finally:
                            local_stack.pop()
                else:
                    # External controller macro (e.g. Renishaw G65 P9811) -> keep as flat NC block
                    expanded_lines.append(resolved_call)
                    source_line_map.append(src_ln)
                pc += 1
                continue

            # 9. M98 Pxxxx [Lnn] subprogram call
            if re.search(r"\bM98\b", code_no_n, re.IGNORECASE):
                resolved_sub = _substitute_inline_expressions(code_no_n, _merged_env())
                words = [(w.upper(), float(v)) for w, v in _WORD_RE.findall(resolved_sub)]
                p_word = next((int(round(v)) for w, v in words if w == "P"), None)
                l_cnt = next((max(1, int(round(v))) for w, v in words if w == "L"), 1)
                if l_cnt > max_expanded_blocks:
                    errors.append(f"Line {src_ln}: M98 repeat count L{l_cnt} exceeds safety limit ({max_expanded_blocks}).")
                    return
                if p_word is not None and p_word in programs:
                    stats["sub_calls"] += l_cnt
                    for _ in range(l_cnt):
                        if errors:
                            return
                        _execute_stream(programs[p_word], depth + 1)
                else:
                    expanded_lines.append(resolved_sub)
                    source_line_map.append(src_ln)
                pc += 1
                continue

            # 10. Normal NC block (with possible inline #nnn / [...] expressions)
            try:
                resolved_blk = _substitute_inline_expressions(raw_txt, _merged_env())
            except Exception as exc:
                errors.append(f"Line {src_ln}: {exc}")
                return
            expanded_lines.append(resolved_blk)
            source_line_map.append(src_ln)
            pc += 1

    _execute_stream(main_lines, 0)
    vars_out = {f"#{k}": round(v, 5) for k, v in sorted(global_vars.items())}
    return MacroBExpandResult(
        valid=len(errors) == 0,
        expanded_gcode="\n".join(expanded_lines) + ("\n" if expanded_lines else ""),
        expanded_lines=expanded_lines,
        source_line_map=source_line_map,
        macro_calls=stats["macro_calls"],
        subprogram_calls=stats["sub_calls"],
        loop_iterations=stats["loop_iters"],
        variables=vars_out,
        errors=errors,
    )


def _detect_dialect(gcode: str) -> str:
    up = gcode.upper()
    if "BEGIN PGM" in up or "TOOL CALL" in up or "PLANE SPATIAL" in up:
        return "heidenhain"
    if "CYCLE800" in up or "TRAORI" in up or "CYCLE81(" in up or "CYCLE83(" in up or "DIAMON" in up:
        return "sinumerik"
    if "(UIO," in up or "BALT-SYSTEM" in up or "NC-210" in up or "NC-310" in up:
        return "baltsystem"
    if "G234" in up or "G187" in up or "HAAS" in up:
        return "haas"
    if "G169" in up or "G131" in up or "OKUMA" in up:
        return "okuma"
    if "MAZAK" in up or "G05 P2" in up:
        return "mazak"
    if "G100 T" in up or "BROTHER" in up:
        return "brother"
    if "SYNTEC" in up:
        return "syntec"
    return "fanuc"


def _apply_plane_transform(
    local_pt: tuple[float, float, float],
    origin: tuple[float, float, float],
    basis: Optional[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]],
) -> tuple[float, float, float]:
    if basis is None:
        return local_pt
    bx, by, bz = basis
    lx, ly, lz = local_pt
    return (
        origin[0] + lx * bx[0] + ly * by[0] + lz * bz[0],
        origin[1] + lx * bx[1] + ly * by[1] + lz * bz[1],
        origin[2] + lx * bx[2] + ly * by[2] + lz * bz[2],
    )


def _normalize_normal_vec(nx: float, ny: float, nz: float) -> Optional[tuple[float, float, float]]:
    mag = math.sqrt(nx * nx + ny * ny + nz * nz)
    if not math.isfinite(mag) or mag < 1e-8:
        return None
    return (round(nx / mag, 5), round(ny / mag, 5), round(nz / mag, 5))


def _apply_cutter_comp_offset(
    frames: list[GCodeSimFrame],
    tool_radius: float,
    comp_3d_radius: Optional[float] = None,
) -> list[GCodeSimFrame]:
    """Apply geometric 2D G41/G42 XY radius offset AND 3D surface-normal G41.2/G42.2/CUT3DF/LN offset."""
    r_3d = tool_radius if comp_3d_radius is None else float(comp_3d_radius)
    if not frames or (tool_radius <= 1e-6 and r_3d <= 1e-6):
        return frames
    out: list[GCodeSimFrame] = []
    n = len(frames)

    def _seg_normal(p0: GCodeSimFrame, p1: GCodeSimFrame, mode: str) -> Optional[tuple[float, float]]:
        dx = p1.x - p0.x
        dy = p1.y - p0.y
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-5:
            return None
        sign = 1.0 if mode == "G41" else -1.0
        return (sign * (-dy / seg_len), sign * (dx / seg_len))

    for i, fr in enumerate(frames):
        if fr.comp_mode == "G40" or fr.motion == "rapid":
            out.append(fr)
            continue
        if fr.comp_3d_active and fr.surface_normal is not None:
            if r_3d <= 1e-6:
                out.append(fr)
                continue
            sign_3d = -1.0 if fr.comp_mode in ("G42.2", "CUT3DF_G42", "LN_RR") else 1.0
            nx, ny, nz = fr.surface_normal
            out.append(
                fr.model_copy(
                    update={
                        "x": round(fr.x + sign_3d * r_3d * nx, 4),
                        "y": round(fr.y + sign_3d * r_3d * ny, 4),
                        "z": round(fr.z + sign_3d * r_3d * nz, 4),
                    }
                )
            )
            continue
        if tool_radius <= 1e-6:
            out.append(fr)
            continue
        n_in = _seg_normal(frames[i - 1], fr, fr.comp_mode) if i > 0 else None
        n_out = (
            _seg_normal(fr, frames[i + 1], fr.comp_mode)
            if (i + 1 < n and frames[i + 1].comp_mode == fr.comp_mode and not frames[i + 1].comp_3d_active and frames[i + 1].motion != "rapid")
            else None
        )
        if n_in is not None and n_out is not None:
            # Corner miter bisector: n_miter = (n_in + n_out) / (1 + n_in . n_out), clamped to 2.0*R
            bx = n_in[0] + n_out[0]
            by = n_in[1] + n_out[1]
            blen = math.hypot(bx, by)
            if blen > 1e-4:
                dot = max(-0.75, min(1.0, n_in[0] * n_out[0] + n_in[1] * n_out[1]))
                scale = min(2.0, math.sqrt(2.0 / max(1.0 + dot, 0.25)))
                nx, ny = (bx / blen) * scale, (by / blen) * scale
            else:
                nx, ny = n_in
        elif n_in is not None:
            nx, ny = n_in
        elif n_out is not None:
            nx, ny = n_out
        else:
            out.append(fr)
            continue
        out.append(
            fr.model_copy(
                update={
                    "x": round(fr.x + nx * tool_radius, 4),
                    "y": round(fr.y + ny * tool_radius, 4),
                }
            )
        )
    return out


def _interpolate_arc_points(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    *,
    is_cw: bool,
    plane: str,
    ijk: tuple[Optional[float], Optional[float], Optional[float]],
    r_word: Optional[float],
    max_step_deg: float = 5.0,
    chord_tol_mm: float = 0.002,
) -> list[tuple[float, float, float]]:
    """Interpolate G02/G03 circular/helical arc in G17 (XY), G18 (XZ), or G19 (YZ) into chord points."""
    if plane == "G18":
        # ZX plane: G02 CW in ZX corresponds to standard CW when horizontal=Z, vertical=X -> map (u=Z, v=X, w=Y)
        u0, v0, w0 = p0[2], p0[0], p0[1]
        u1, v1, w1 = p1[2], p1[0], p1[1]
        du_c = ijk[2] or 0.0
        dv_c = ijk[0] or 0.0
        has_ij = ijk[2] is not None or ijk[0] is not None
    elif plane == "G19":
        # YZ plane: (u=Y, v=Z, w=X)
        u0, v0, w0 = p0[1], p0[2], p0[0]
        u1, v1, w1 = p1[1], p1[2], p1[0]
        du_c = ijk[1] or 0.0
        dv_c = ijk[2] or 0.0
        has_ij = ijk[1] is not None or ijk[2] is not None
    else:
        # G17 XY plane: (u=X, v=Y, w=Z)
        u0, v0, w0 = p0[0], p0[1], p0[2]
        u1, v1, w1 = p1[0], p1[1], p1[2]
        du_c = ijk[0] or 0.0
        dv_c = ijk[1] or 0.0
        has_ij = ijk[0] is not None or ijk[1] is not None

    chord = math.hypot(u1 - u0, v1 - v0)
    if has_ij:
        cu, cv = u0 + du_c, v0 + dv_c
        rad = math.hypot(u0 - cu, v0 - cv)
        r_end = math.hypot(u1 - cu, v1 - cv)
        if rad > 1e-6 and abs(r_end - rad) > max(0.05, 0.02 * rad):
            raise ValueError(
                f"Inconsistent arc center IJK: start radius {rad:.3f} mm != end radius {r_end:.3f} mm"
            )
    elif r_word is not None and abs(r_word) > 1e-6 and chord > 1e-6:
        rad = abs(r_word)
        half_c = chord * 0.5
        if rad < half_c - 1e-3:
            raise ValueError(
                f"Impossible arc radius R{r_word:.3f} for chord {chord:.3f} mm (minimum required R={half_c:.3f} mm)"
            )
        h = math.sqrt(max(0.0, rad * rad - half_c * half_c))
        mx, my = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        # Left normal to chord (u0->u1)
        nx, ny = -(v1 - v0) / chord, (u1 - u0) / chord
        # Standard ISO R-sign convention: R>0 => minor arc (<=180°), R<0 => major arc (>180°)
        # For CW minor arc, center lies to the RIGHT of chord (-n); for CCW minor, to the LEFT (+n)
        side = -1.0 if is_cw else 1.0
        if r_word < 0.0:
            side = -side
        cu, cv = mx + side * h * nx, my + side * h * ny
    else:
        return [p1]

    if rad < 1e-6:
        return [p1]

    a0 = math.atan2(v0 - cv, u0 - cu)
    a1 = math.atan2(v1 - cv, u1 - cu)
    if chord < 1e-5 and has_ij:
        # Full 360-degree circle!
        sweep = -2.0 * math.pi if is_cw else 2.0 * math.pi
    else:
        if is_cw:
            sweep = a1 - a0
            while sweep >= -1e-7:
                sweep -= 2.0 * math.pi
        else:
            sweep = a1 - a0
            while sweep <= 1e-7:
                sweep += 2.0 * math.pi

    # NEW-P0-07 / NEW-P1-03: Adaptive chordal arc discretization so sagitta <= chord_tol_mm (<= 0.002 mm)
    # even on large arcs (e.g. R=1000 mm full circle requires >= 1571 segments; cap at 8192).
    eff_chord_tol = max(1e-4, float(chord_tol_mm))
    cos_arg = max(-1.0, min(1.0, 1.0 - eff_chord_tol / max(rad, 1e-6)))
    d_theta_chord = 2.0 * math.acos(cos_arg) if rad > eff_chord_tol else math.radians(max(0.5, max_step_deg))
    d_theta = min(math.radians(min(5.0, max(0.5, max_step_deg))), max(d_theta_chord, 1e-4))
    n_seg = max(2, min(8192, int(math.ceil(abs(sweep) / max(d_theta, 1e-5)))))
    r1 = math.hypot(u1 - cu, v1 - cv)
    pts: list[tuple[float, float, float]] = []
    for k in range(1, n_seg + 1):
        t = k / n_seg
        if k == n_seg:
            pts.append(p1)
            break
        ang = a0 + sweep * t
        rk = rad + (r1 - rad) * t
        uk = cu + rk * math.cos(ang)
        vk = cv + rk * math.sin(ang)
        wk = w0 + (w1 - w0) * t
        if plane == "G18":
            pts.append((vk, wk, uk))
        elif plane == "G19":
            pts.append((wk, uk, vk))
        else:
            pts.append((uk, vk, wk))
    return pts


def simulate_gcode_kinematic(spec: GCodeSimSpec) -> GCodeSimResult:
    """Run G-code-driven kinematic simulation across all 9 CNC dialects + Macro B + Rust 5X Tri-Dexel IPW."""
    dialect = _detect_dialect(spec.gcode) if spec.dialect == "auto" else spec.dialect
    if dialect not in SUPPORTED_BACKPLOT_DIALECTS:
        raise ValueError(f"Unsupported dialect '{dialect}'. Allowed: {', '.join(SUPPORTED_BACKPLOT_DIALECTS)}")

    masked_gcode = mask_multiline_nc_comments(spec.gcode, dialect)
    macro_used = bool(
        re.search(r"(#\d+|WHILE\s*\[|IF\s*\[|GOTO\s*\d+|G65\s+P|M98\s+P)", masked_gcode, re.IGNORECASE)
    )
    if macro_used:
        exp = expand_macro_b(masked_gcode, initial_variables=spec.initial_variables)
    else:
        raw_split = masked_gcode.splitlines()
        plain_lines = [ln for ln in raw_split if ln.strip() and ln.strip() != "%"]
        plain_map = [i for i, ln in enumerate(raw_split, start=1) if ln.strip() and ln.strip() != "%"]
        exp = MacroBExpandResult(
            expanded_gcode="\n".join(plain_lines),
            expanded_lines=plain_lines,
            source_line_map=plain_map,
            variables={f"#{int(k)}": float(v) for k, v in (spec.initial_variables or {}).items()},
        )
    issues: list[str] = list(exp.errors)

    # Modal kinematic machine state
    x, y, z = 0.0, 0.0, 50.0
    a_deg, b_deg, c_deg = 0.0, 0.0, 0.0
    abs_mode = True
    unit_scale = 1.0  # 1.0 = mm (G21/G71), 25.4 = inch (G20/G70)
    plane_mode = "G17"
    motion_mode = "rapid"
    feed_mode = "G94"
    feed = 600.0
    rpm = 3000.0
    tool_num = 1
    has_active_tool_in_spindle = False
    pending_tool_num: Optional[int] = None
    pending_tool_line: Optional[int] = None
    pending_tool_suspect = False
    spindle_running: Optional[bool] = None
    incomplete_reasons: list[str] = []
    comp_mode = "G40"
    comp_used = False
    comp_3d_active = False
    comp_3d_used = False
    sinu_cut3d_enabled = False
    cur_surface_normal: Optional[tuple[float, float, float]] = None
    rtcp_active = False
    active_rtcp_code = ""
    tilted_active = False
    active_tilted_code = ""
    tilted_origin = (0.0, 0.0, 0.0)
    tilted_basis: Optional[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = None
    active_cycle: Optional[str] = None
    cycle_r = 2.0
    cycle_q = 4.0
    cycle_z = -10.0
    retract_mode = "G98"
    initial_z = 50.0
    g76_spring_passes = 2
    g71_doc = 2.0
    g71_retract = 1.0
    g71_consumed_indices: set[int] = set()
    n_label_to_idx: dict[int, int] = {}
    for _li, _rl in enumerate(exp.expanded_lines):
        _m_nl = re.match(r"^\s*N(\d+)\b", _rl.upper())
        if _m_nl and int(_m_nl.group(1)) not in n_label_to_idx:
            n_label_to_idx[int(_m_nl.group(1))] = _li

    # Resolve 5-axis kinematics from explicit kinematics or machine_key
    resolved_kinematics = (spec.kinematics or "auto").strip()
    if resolved_kinematics == "auto" and spec.machine_key:
        try:
            from opencam.models.machines import get_machine_profile

            resolved_kinematics = get_machine_profile(spec.machine_key).five_axis_kinematics
        except Exception:
            resolved_kinematics = "auto"

    if spec.machine_home_xyz is not None:
        home_x, home_y, home_z = (
            float(spec.machine_home_xyz[0]),
            float(spec.machine_home_xyz[1]),
            float(spec.machine_home_xyz[2]),
        )
    elif spec.stock_box is not None:
        home_x, home_y, home_z = 0.0, 0.0, max(float(spec.stock_box[5]) + 80.0, 150.0)
    else:
        home_x, home_y, home_z = 0.0, 0.0, 150.0

    # Heidenhain CYCL DEF 200/207 Q-parameters, datum shift & CC circle center
    hh_q: dict[int, float] = {}
    hh_cycle_kind: Optional[str] = None
    hh_datum_x, hh_datum_y, hh_datum_z = 0.0, 0.0, 0.0
    hh_cc_x, hh_cc_y = 0.0, 0.0
    hh_has_cc = False
    g52_shift = [0.0, 0.0, 0.0]
    g92_shift = [0.0, 0.0, 0.0]

    rtcp_modes: set[str] = set()
    tilted_modes: set[str] = set()
    canned_cycles: set[str] = set()
    comp_3d_modes: set[str] = set()
    frames: list[GCodeSimFrame] = []
    arcs_count = 0
    total_time_s = 0.0

    def _current_g_modes(mot: str) -> list[str]:
        mot_code = {
            "rapid": "G00",
            "linear": "G01",
            "arc_cw": "G02",
            "arc_ccw": "G03",
            "cycle_drill": active_cycle or "G81",
        }.get(mot, "G01")
        modes = [mot_code, plane_mode, "G90" if abs_mode else "G91", feed_mode, comp_mode]
        if rtcp_active:
            modes.append(active_rtcp_code or "G43.4")
        if tilted_active:
            modes.append(active_tilted_code or "G68.2")
        return modes

    def _current_axis() -> tuple[float, float, float]:
        if tilted_active and tilted_basis is not None:
            return tilted_basis[2]
        if abs(a_deg) > 1e-4 or abs(b_deg) > 1e-4 or abs(c_deg) > 1e-4:
            eff_kin = resolved_kinematics
            if eff_kin == "auto":
                eff_kin = "BC_TABLE" if (abs(b_deg) > 1e-4 and abs(a_deg) < 1e-4) else "AC_TABLE"
            ax = forward_tool_axis(a_deg, b_deg, c_deg, kinematics=eff_kin)
            return (round(ax[0], 6), round(ax[1], 6), round(ax[2], 6))
        return (0.0, 0.0, 1.0)

    def _emit(src_ln: int, mot: str, lx: float, ly: float, lz: float, cur_feed: float) -> None:
        nonlocal total_time_s
        wx, wy, wz = _apply_plane_transform((lx, ly, lz), tilted_origin, tilted_basis)
        if frames:
            prev = frames[-1]
            dist = math.sqrt((wx - prev.x) ** 2 + (wy - prev.y) ** 2 + (wz - prev.z) ** 2)
            if mot == "rapid":
                total_time_s += (dist / 15000.0) * 60.0
            elif feed_mode == "G93" and cur_feed > 0.05:
                total_time_s += 60.0 / cur_feed
            else:
                eff_f = cur_feed if cur_feed > 1e-4 else 50.0
                total_time_s += (dist / eff_f) * 60.0
        frames.append(
            GCodeSimFrame(
                frame_index=len(frames),
                source_line=src_ln,
                motion=mot,
                x=round(wx, 4),
                y=round(wy, 4),
                z=round(wz, 4),
                a_deg=round(a_deg, 3),
                b_deg=round(b_deg, 3),
                c_deg=round(c_deg, 3),
                tool_axis=_current_axis(),
                tool_number=tool_num,
                feed_mm_min=round(cur_feed, 3),
                rpm=round(rpm, 1),
                rtcp_active=rtcp_active,
                tilted_plane_active=tilted_active,
                comp_mode=comp_mode,
                comp_3d_active=comp_3d_active,
                surface_normal=cur_surface_normal if comp_3d_active else None,
                g_modes=_current_g_modes(mot),
            )
        )

    def _expand_canned_cycle(src_ln: int, cyc: str, cx: float, cy: float, cz_bot: float, cr: float, cq: float) -> None:
        z_ret = initial_z if retract_mode == "G98" else cr
        _emit(src_ln, "rapid", cx, cy, z_ret, feed)
        _emit(src_ln, "rapid", cx, cy, cr, feed)
        if cyc in ("G83", "CYCLE83", "CYCL_200") and cq > 0.1 and cz_bot < cr - 0.1:
            z_cur = cr
            while z_cur > cz_bot + 1e-4:
                z_next = max(cz_bot, z_cur - cq)
                _emit(src_ln, "cycle_drill", cx, cy, z_next, feed)
                _emit(src_ln, "rapid", cx, cy, cr, feed)
                z_cur = z_next
        else:
            _emit(src_ln, "cycle_drill", cx, cy, cz_bot, feed)
            if cyc in ("G84", "CYCLE84", "CYCL_207"):
                # Rigid tapping reverse feed out
                _emit(src_ln, "cycle_drill", cx, cy, cr, feed)
            elif cyc in ("G85", "CYCLE85"):
                # NEW-P1-02: ISO 6983 G85 boring cycle retracts at programmed feedrate F, not rapid
                _emit(src_ln, "linear", cx, cy, cr, feed)
            else:
                _emit(src_ln, "rapid", cx, cy, cr, feed)
        _emit(src_ln, "rapid", cx, cy, z_ret, feed)

    for line_idx, raw_line in enumerate(exp.expanded_lines):
        if line_idx in g71_consumed_indices:
            continue
        src_ln = exp.source_line_map[line_idx] if line_idx < len(exp.source_line_map) else (line_idx + 1)
        code = _strip_comments_keep_code(raw_line, dialect)
        if not code:
            continue
        up = code.upper()
        up_no_n = _BLOCK_NUM_RE.sub("", up).strip()

        # --- Heidenhain Klartext dialect ---
        if dialect == "heidenhain":
            hh_body = re.sub(r"^\d+\s+", "", up_no_n).strip()
            if not hh_body or hh_body.startswith(("BEGIN PGM", "END PGM", "BLK FORM")):
                continue
            if "M128" in hh_body or "FUNCTION TCPM" in hh_body:
                rtcp_active = True
                active_rtcp_code = "TCPM"
                rtcp_modes.add("M128/TCPM")
            if "M129" in hh_body or "FUNCTION RESET TCPM" in hh_body:
                rtcp_active = False
                active_rtcp_code = ""
            m_cd71 = re.search(r"CYCL DEF 7\.1\s+X([+-]?\d+(?:\.\d*)?)", hh_body)
            if m_cd71:
                hh_datum_x = float(m_cd71.group(1))
                continue
            m_cd72 = re.search(r"CYCL DEF 7\.2\s+Y([+-]?\d+(?:\.\d*)?)", hh_body)
            if m_cd72:
                hh_datum_y = float(m_cd72.group(1))
                continue
            m_cd73 = re.search(r"CYCL DEF 7\.3\s+Z([+-]?\d+(?:\.\d*)?)", hh_body)
            if m_cd73:
                hh_datum_z = float(m_cd73.group(1))
                continue
            if "PLANE SPATIAL" in hh_body:
                spa = float((re.search(r"SPA\s*([+-]?\d+(?:\.\d*)?)", hh_body) or [None, 0.0])[1])
                spb = float((re.search(r"SPB\s*([+-]?\d+(?:\.\d*)?)", hh_body) or [None, 0.0])[1])
                spc = float((re.search(r"SPC\s*([+-]?\d+(?:\.\d*)?)", hh_body) or [None, 0.0])[1])
                tilted_active = True
                active_tilted_code = "PLANE SPATIAL"
                tilted_origin = (hh_datum_x, hh_datum_y, hh_datum_z)
                tilted_basis = _euler_plane_basis(spa, spb, spc)
                a_deg, b_deg, c_deg = spa, spb, spc
                tilted_modes.add("PLANE SPATIAL")
                continue
            if "PLANE RESET" in hh_body:
                if tilted_active and tilted_basis is not None:
                    x, y, z = _apply_plane_transform((x, y, z), tilted_origin, tilted_basis)
                tilted_active = False
                tilted_basis = None
                tilted_origin = (0.0, 0.0, 0.0)
                hh_datum_x = hh_datum_y = hh_datum_z = 0.0
                a_deg = b_deg = c_deg = 0.0
                continue
            if "CYCL DEF 200" in hh_body:
                hh_cycle_kind = "CYCL_200"
                canned_cycles.add("CYCL_200")
                continue
            if "CYCL DEF 207" in hh_body:
                hh_cycle_kind = "CYCL_207"
                canned_cycles.add("CYCL_207")
                continue
            for qm in re.finditer(r"Q(\d+)\s*=\s*([+-]?\d+(?:\.\d*)?)", hh_body):
                hh_q[int(qm.group(1))] = float(qm.group(2))
            if "CYCL CALL" in hh_body and hh_cycle_kind:
                r_cl = hh_q.get(200, 2.0)
                depth = -abs(hh_q.get(201, 10.0))
                peck = abs(hh_q.get(202, 5.0))
                f_pl = abs(hh_q.get(206, feed))
                feed = f_pl if f_pl > 0 else feed
                _expand_canned_cycle(src_ln, hh_cycle_kind, x, y, depth, r_cl, peck)
                continue
            if hh_body.startswith(("LN ", "LN\t")):
                mf = re.search(r"\bF(\d+(?:\.\d*)?)", hh_body)
                if mf:
                    feed = float(mf.group(1))
                for ax_m in re.finditer(r"\b([XYZABC])([+-]?\d+(?:\.\d*)?)", hh_body):
                    ax, val = ax_m.group(1), float(ax_m.group(2))
                    if ax == "X":
                        x = val
                    elif ax == "Y":
                        y = val
                    elif ax == "Z":
                        z = val
                    elif ax == "A":
                        a_deg = val
                    elif ax == "B":
                        b_deg = val
                    elif ax == "C":
                        c_deg = val
                nx_m = re.search(r"\bNX([+-]?\d+(?:\.\d*)?)", hh_body)
                ny_m = re.search(r"\bNY([+-]?\d+(?:\.\d*)?)", hh_body)
                nz_m = re.search(r"\bNZ([+-]?\d+(?:\.\d*)?)", hh_body)
                has_any_n = bool(nx_m or ny_m or nz_m)
                n_vec = _normalize_normal_vec(
                    float(nx_m.group(1)) if nx_m else 0.0,
                    float(ny_m.group(1)) if ny_m else 0.0,
                    float(nz_m.group(1)) if nz_m else (0.0 if has_any_n else 1.0),
                )
                if n_vec is not None:
                    cur_surface_normal = n_vec
                else:
                    issues.append(f"Line {src_ln}: Zero-length 3D surface normal (NX,NY,NZ) in Heidenhain LN block.")
                hh_toks = hh_body.split()
                comp_3d_active = True
                comp_3d_used = True
                comp_used = True
                comp_mode = "LN_RR" if "RR" in hh_toks else "LN_3D"
                comp_3d_modes.add("LN")
                _emit(src_ln, "linear", x, y, z, feed)
                continue
            if "RL" in hh_body.split():
                comp_mode = "G41"
                comp_3d_active = False
                cur_surface_normal = None
                comp_used = True
            elif "RR" in hh_body.split():
                comp_mode = "G42"
                comp_3d_active = False
                cur_surface_normal = None
                comp_used = True
            elif "R0" in hh_body.split():
                comp_mode = "G40"
                comp_3d_active = False
                cur_surface_normal = None
            m_tc = re.search(r"TOOL CALL\s+(\d+)", hh_body)
            if m_tc:
                tool_num = int(m_tc.group(1))
                ms = re.search(r"S(\d+(?:\.\d*)?)", hh_body)
                if ms:
                    rpm = float(ms.group(1))
                continue
            # Skip machine-datum reference retracts M91 / M92 (Klartext equivalent of G53 / G28)
            if re.search(r"\bM9[12]\b", hh_body):
                continue
            if hh_body.startswith(("CC ", "CC\t")):
                for ax_m in re.finditer(r"\b([XY])([+-]?\d+(?:\.\d*)?)", hh_body):
                    if ax_m.group(1) == "X":
                        hh_cc_x = float(ax_m.group(2))
                    else:
                        hh_cc_y = float(ax_m.group(2))
                hh_has_cc = True
                continue
            if hh_body.startswith(("L ", "L\t", "C ", "CR ")):
                prev_pt = (x, y, z)
                is_arc_c = hh_body.startswith("C ")
                is_arc_cr = hh_body.startswith("CR ")
                is_cw = "DR-" in hh_body
                mf = re.search(r"\bF(\d+(?:\.\d*)?)", hh_body)
                if mf:
                    feed = float(mf.group(1))
                r_hh: Optional[float] = None
                if is_arc_cr:
                    mr = re.search(r"\bR([+-]?\d+(?:\.\d*)?)", hh_body)
                    if mr:
                        r_hh = float(mr.group(1))
                for ax_m in re.finditer(r"\b([XYZABC])([+-]?\d+(?:\.\d*)?)", hh_body):
                    ax, val = ax_m.group(1), float(ax_m.group(2))
                    if ax == "X":
                        x = val
                    elif ax == "Y":
                        y = val
                    elif ax == "Z":
                        z = val
                    elif ax == "A":
                        a_deg = val
                    elif ax == "B":
                        b_deg = val
                    elif ax == "C":
                        c_deg = val
                if is_arc_c or is_arc_cr:
                    arcs_count += 1
                    mot = "arc_cw" if is_cw else "arc_ccw"
                    ijk_hh = (
                        (hh_cc_x - prev_pt[0], hh_cc_y - prev_pt[1], None)
                        if (is_arc_c and hh_has_cc)
                        else (None, None, None)
                    )
                    arc_pts = _interpolate_arc_points(
                        prev_pt,
                        (x, y, z),
                        is_cw=is_cw,
                        plane="G17",
                        ijk=ijk_hh,
                        r_word=r_hh,
                    )
                    for ax_x, ax_y, ax_z in arc_pts:
                        _emit(src_ln, mot, ax_x, ax_y, ax_z, feed)
                else:
                    mot = "rapid" if "FMAX" in hh_body else "linear"
                    _emit(src_ln, mot, x, y, z, feed)
                continue
            continue

        # --- Sinumerik special directives ---
        if dialect == "sinumerik" and (
            re.match(r"^[A-Z_][A-Z0-9_]*:\s*$", up_no_n)
            or re.match(r"^GOTO[FB]?\s+[A-Z_][A-Z0-9_]*", up_no_n)
        ):
            continue
        if "TRAORI" in up_no_n:
            rtcp_active = True
            active_rtcp_code = "TRAORI"
            rtcp_modes.add("TRAORI")
            continue
        if "TRAFOOF" in up_no_n:
            rtcp_active = False
            active_rtcp_code = ""
            continue
        if re.search(r"\bCUT3D[FCS]?\b", up_no_n):
            sinu_cut3d_enabled = True
            comp_3d_modes.add("CUT3DF")
            continue
        if re.search(r"\bCUT2DF?\b", up_no_n):
            sinu_cut3d_enabled = False
            if comp_3d_active and comp_mode.startswith("CUT3DF"):
                comp_3d_active = False
                cur_surface_normal = None
            continue
        m_c800 = re.search(r"CYCLE800\s*\(([^)]*)\)", up_no_n)
        if m_c800:
            raw_args = [a.strip() for a in m_c800.group(1).split(",")]
            def _farg(i: int, default: float = 0.0) -> float:
                if i < len(raw_args) and raw_args[i]:
                    try:
                        return float(raw_args[i])
                    except ValueError:
                        return default
                return default
            if len(raw_args) <= 2 or (
                len(raw_args) >= 10
                and all(abs(_farg(idx)) < 1e-6 for idx in (4, 5, 6, 7, 8, 9))
            ):
                if tilted_active and tilted_basis is not None:
                    x, y, z = _apply_plane_transform((x, y, z), tilted_origin, tilted_basis)
                tilted_active = False
                tilted_basis = None
                tilted_origin = (0.0, 0.0, 0.0)
                a_deg = b_deg = c_deg = 0.0
            else:
                tx, ty, tz = _farg(4), _farg(5), _farg(6)
                rz, ry, rx = _farg(7), _farg(8), _farg(9)
                tilted_active = True
                active_tilted_code = "CYCLE800"
                tilted_origin = (tx, ty, tz)
                tilted_basis = _euler_plane_basis(rx, ry, rz)
                a_deg, b_deg, c_deg = rx, ry, rz
                tilted_modes.add("CYCLE800")
            continue

        m_scyc = re.search(r"CYCLE(8[1-4])\s*\(([^)]*)\)", up_no_n)
        if m_scyc:
            cname = f"CYCLE{m_scyc.group(1)}"
            canned_cycles.add(cname)
            if spindle_running is False:
                issues.append(
                    f"Line {src_ln}: SPINDLE_STOPPED_DURING_CUT: {cname} executed while spindle is stopped (M05)"
                )
            sargs = [a.strip() for a in m_scyc.group(2).split(",")]
            def _sarg(i: int, default: float) -> float:
                if i < len(sargs) and sargs[i]:
                    try:
                        return float(sargs[i])
                    except ValueError:
                        return default
                return default
            rtp = _sarg(0, 10.0)
            rfp = _sarg(1, 0.0)
            sdis = _sarg(2, 2.0)
            dp = _sarg(3, -10.0)
            fdep = abs(_sarg(5, 4.0)) if cname == "CYCLE83" else 100.0
            initial_z = rtp
            _expand_canned_cycle(src_ln, cname, x, y, dp, rfp + sdis, max(0.5, fdep))
            continue

        # Extract Sinumerik 3D surface normal components A4=, B4=, C4= before axis tokenization
        sinu_normal_parsed: Optional[tuple[float, float, float]] = None
        parse_line = up_no_n
        if dialect == "sinumerik" and ("A4=" in parse_line or "B4=" in parse_line or "C4=" in parse_line):
            vals_n = [0.0, 0.0, 0.0]
            found_n = False
            for idx_n, tag_n in enumerate(("A4", "B4", "C4")):
                m_n = re.search(rf"\b{tag_n}\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", parse_line)
                if m_n:
                    vals_n[idx_n] = float(m_n.group(1))
                    found_n = True
                    parse_line = parse_line[: m_n.start()] + " " + parse_line[m_n.end() :]
            if found_n:
                sinu_normal_parsed = _normalize_normal_vec(vals_n[0], vals_n[1], vals_n[2])
                if sinu_normal_parsed is None:
                    issues.append(f"Line {src_ln}: Zero-length 3D surface normal (A4,B4,C4) in Sinumerik CUT3DF block.")

        # --- Standard ISO / Fanuc / Haas / Mazak / Okuma / Brother / Syntec / Balt-System ---
        words = [(w.upper(), float(v)) for w, v in _WORD_RE.findall(parse_line)]
        if not words:
            continue

        g_codes = [v for w, v in words if w == "G"]
        m_codes = [int(round(v)) for w, v in words if w == "M" and abs(v - round(v)) < 1e-3]
        word_map = {w: v for w, v in words if w != "G"}

        # RTCP / TCPM & modal state detection (evaluated before G68.2 so 'G90 G68.2 ...' never leaves G91 sticky)
        for g in g_codes:
            if abs(g - 43.4) < 0.05:
                rtcp_active = True
                active_rtcp_code = "G43.4"
                rtcp_modes.add("G43.4")
            elif abs(g - 234.0) < 0.05:
                rtcp_active = True
                active_rtcp_code = "G234"
                rtcp_modes.add("G234")
            elif abs(g - 169.0) < 0.05:
                rtcp_active = True
                active_rtcp_code = "G169"
                rtcp_modes.add("G169")
            elif abs(g - 49.0) < 0.05:
                rtcp_active = False
                active_rtcp_code = ""
            elif abs(g - 41.2) < 0.05:
                comp_mode = "G41.2"
                comp_used = True
                comp_3d_active = True
                comp_3d_used = True
                comp_3d_modes.add("G41.2")
            elif abs(g - 42.2) < 0.05:
                comp_mode = "G42.2"
                comp_used = True
                comp_3d_active = True
                comp_3d_used = True
                comp_3d_modes.add("G42.2")
            elif abs(g - 41.0) < 0.05:
                comp_used = True
                if sinu_cut3d_enabled:
                    comp_mode = "CUT3DF_G41"
                    comp_3d_active = True
                    comp_3d_used = True
                    comp_3d_modes.add("CUT3DF")
                else:
                    comp_mode = "G41"
                    comp_3d_active = False
                    cur_surface_normal = None
            elif abs(g - 42.0) < 0.05:
                comp_used = True
                if sinu_cut3d_enabled:
                    comp_mode = "CUT3DF_G42"
                    comp_3d_active = True
                    comp_3d_used = True
                    comp_3d_modes.add("CUT3DF")
                else:
                    comp_mode = "G42"
                    comp_3d_active = False
                    cur_surface_normal = None
            elif abs(g - 40.0) < 0.05:
                comp_mode = "G40"
                comp_3d_active = False
                cur_surface_normal = None
            elif abs(g - 17.0) < 0.05:
                plane_mode = "G17"
            elif abs(g - 18.0) < 0.05:
                plane_mode = "G18"
            elif abs(g - 19.0) < 0.05:
                plane_mode = "G19"
            elif abs(g - 20.0) < 0.05:
                unit_scale = 25.4
            elif abs(g - 21.0) < 0.05:
                unit_scale = 1.0
            elif abs(g - 70.0) < 0.05 and ("P" not in word_map and "Q" not in word_map):
                unit_scale = 25.4
            elif abs(g - 71.0) < 0.05 and ("P" not in word_map and "Q" not in word_map and "U" not in word_map):
                unit_scale = 1.0
            elif abs(g - 90.0) < 0.05:
                abs_mode = True
            elif abs(g - 91.0) < 0.05:
                abs_mode = False
            elif abs(g - 93.0) < 0.05:
                feed_mode = "G93"
            elif abs(g - 94.0) < 0.05:
                feed_mode = "G94"
            elif abs(g - 98.0) < 0.05:
                retract_mode = "G98"
            elif abs(g - 99.0) < 0.05:
                retract_mode = "G99"
            elif abs(g - 0.0) < 0.05:
                motion_mode = "rapid"
            elif abs(g - 1.0) < 0.05:
                motion_mode = "linear"
            elif abs(g - 2.0) < 0.05:
                motion_mode = "arc_cw"
            elif abs(g - 3.0) < 0.05:
                motion_mode = "arc_ccw"
            elif abs(g - 80.0) < 0.05:
                active_cycle = None
            elif any(abs(g - c) < 0.05 for c in (81.0, 82.0, 83.0, 84.0, 85.0)):
                active_cycle = f"G{int(round(g))}"
                canned_cycles.add(active_cycle)
                initial_z = z

        # G68.2 tilted working plane (Fanuc/Haas Z-X-Z Euler angles)
        if any(abs(g - 68.2) < 0.05 for g in g_codes):
            tilted_active = True
            active_tilted_code = "G68.2"
            tilted_origin = (
                word_map.get("X", 0.0) * unit_scale,
                word_map.get("Y", 0.0) * unit_scale,
                word_map.get("Z", 0.0) * unit_scale,
            )
            rx, ry, rz = word_map.get("I", 0.0), word_map.get("J", 0.0), word_map.get("K", 0.0)
            tilted_basis = _euler_zxz_basis(rx, ry, rz)
            a_deg, b_deg, c_deg = rx, ry, rz
            tilted_modes.add("G68.2")
            continue
        if any(abs(g - 69.0) < 0.05 for g in g_codes):
            if tilted_active and tilted_basis is not None:
                x, y, z = _apply_plane_transform((x, y, z), tilted_origin, tilted_basis)
            tilted_active = False
            tilted_basis = None
            tilted_origin = (0.0, 0.0, 0.0)
            a_deg = b_deg = c_deg = 0.0

        # NEW-P0-01: Track physical machine state (M06 tool change, M03/M04/M05 spindle, G43 H / G41-42 D offsets)
        has_m06 = 6 in m_codes
        has_spindle_on = any(mc in {3, 4, 13, 14, 23, 24, 33, 34, 133, 134, 203, 204} for mc in m_codes) or bool(
            re.search(r"\bM[123]\s*=\s*[34]\b", parse_line)
        )
        has_m05 = 5 in m_codes or bool(re.search(r"\bM1\s*=\s*5\b", parse_line))
        if has_spindle_on:
            spindle_running = True
        elif has_m05:
            spindle_running = False
            if pending_tool_num is not None and pending_tool_num != tool_num:
                pending_tool_suspect = True

        if "T" in word_map:
            t_raw = int(round(word_map["T"]))
            if t_raw >= 100:
                # 4-digit lathe turret index T0101 activates tool immediately without M06
                tool_num = t_raw // 100
                has_active_tool_in_spindle = True
                pending_tool_num = None
                pending_tool_line = None
                pending_tool_suspect = False
            elif has_m06:
                tool_num = t_raw
                has_active_tool_in_spindle = True
                pending_tool_num = None
                pending_tool_line = None
                pending_tool_suspect = False
            else:
                # Milling ISO T<n> without M06 only pre-stages magazine; spindle physically keeps previous tool!
                pending_tool_num = t_raw
                pending_tool_line = src_ln
                if (
                    (not has_active_tool_in_spindle)
                    or any(mc in {0, 1, 3, 4} for mc in m_codes)
                    or ("H" in word_map)
                    or ("S" in word_map)
                ):
                    pending_tool_suspect = True
        elif has_m06 and pending_tool_num is not None:
            tool_num = pending_tool_num
            has_active_tool_in_spindle = True
            pending_tool_num = None
            pending_tool_line = None
            pending_tool_suspect = False

        if any(abs(g - 43.0) < 0.05 for g in g_codes) and "H" in word_map:
            h_num = int(round(word_map["H"]))
            if h_num > 0:
                if pending_tool_num is not None and h_num == pending_tool_num and (
                    (not has_active_tool_in_spindle) or pending_tool_num != tool_num
                ):
                    issues.append(
                        f"Line {src_ln}: MISSING_TOOL_CHANGE_M06: G43 H{h_num:02d} requested for T{pending_tool_num:02d} "
                        f"(line {pending_tool_line}) without M06 tool change; spindle still holds T{tool_num:02d}"
                    )
                    pending_tool_suspect = False
                elif has_active_tool_in_spindle and h_num != tool_num:
                    issues.append(
                        f"Line {src_ln}: TOOL_OFFSET_MISMATCH: G43 H{h_num:02d} does not match active spindle tool T{tool_num:02d}"
                    )
        if any(abs(g - 41.0) < 0.05 or abs(g - 42.0) < 0.05 for g in g_codes) and "D" in word_map:
            d_num = int(round(word_map["D"]))
            if d_num > 0:
                if pending_tool_num is not None and d_num == pending_tool_num and (
                    (not has_active_tool_in_spindle) or pending_tool_num != tool_num
                ):
                    issues.append(
                        f"Line {src_ln}: MISSING_TOOL_CHANGE_M06: G41/G42 D{d_num:02d} requested for T{pending_tool_num:02d} "
                        f"(line {pending_tool_line}) without M06 tool change; spindle still holds T{tool_num:02d}"
                    )
                    pending_tool_suspect = False
                elif has_active_tool_in_spindle and d_num != tool_num and d_num < 100:
                    issues.append(
                        f"Line {src_ln}: TOOL_OFFSET_MISMATCH: G41/G42 D{d_num:02d} does not match active spindle tool T{tool_num:02d}"
                    )

        if "S" in word_map:
            rpm = word_map["S"]
        if "F" in word_map:
            feed = word_map["F"] if feed_mode == "G93" else word_map["F"] * unit_scale

        # Fanuc / Haas G71 multi-pass OD/ID rough turning canned cycle (1-line or 2-line)
        if any(abs(g - 71.0) < 0.05 for g in g_codes) and (
            "P" in word_map or "Q" in word_map or "U" in word_map or "D" in word_map
        ):
            canned_cycles.add("G71")
            if "P" not in word_map and "Q" not in word_map:
                # First line of 2-line Fanuc G71: G71 U<doc> R<retract>
                if "U" in word_map:
                    g71_doc = max(0.05, abs(word_map["U"]) * unit_scale)
                if "R" in word_map:
                    g71_retract = max(0.1, abs(word_map["R"]) * unit_scale)
                continue
            if "D" in word_map:
                g71_doc = max(0.05, abs(word_map["D"]) * unit_scale)
            allow_x = abs(word_map.get("U", 0.0)) * unit_scale
            allow_z = abs(word_map.get("W", 0.0)) * unit_scale
            p_lbl = int(round(word_map.get("P", 0)))
            q_lbl = int(round(word_map.get("Q", 0)))
            idx_p = n_label_to_idx.get(p_lbl)
            idx_q = n_label_to_idx.get(q_lbl)
            if idx_p is None or idx_q is None or idx_q < idx_p:
                issues.append(
                    f"Line {src_ln}: Unresolved G71 contour labels N{p_lbl}..N{q_lbl} "
                    f"(P={p_lbl}, Q={q_lbl} not found or invalid order)"
                )
                continue
            if idx_p is not None and idx_q is not None and idx_q >= idx_p:
                prof_pts: list[tuple[float, float]] = []
                px_cur, pz_cur = x, z
                for ci in range(idx_p, idx_q + 1):
                    g71_consumed_indices.add(ci)
                    c_raw = re.sub(r"\([^)]*\)", "", exp.expanded_lines[ci]).split(";", 1)[0].strip().upper()
                    c_words = {m.group(1): float(m.group(2)) for m in _WORD_RE.finditer(c_raw)}
                    if "X" in c_words or "Z" in c_words:
                        px_cur = (c_words["X"] * unit_scale) if "X" in c_words else px_cur
                        pz_cur = (c_words["Z"] * unit_scale) if "Z" in c_words else pz_cur
                        prof_pts.append((px_cur, pz_cur))
                if not prof_pts:
                    issues.append(
                        f"Line {src_ln}: G71 contour N{p_lbl}..N{q_lbl} contains no X/Z geometry moves"
                    )
                if prof_pts:
                    x_start_g71, z_start_g71 = x, z
                    prof_xs = [pt[0] for pt in prof_pts]
                    prof_zs = [pt[1] for pt in prof_pts]
                    min_px, max_px = min(prof_xs), max(prof_xs)
                    min_pz = min(prof_zs)
                    is_id_rough = x_start_g71 <= min_px + 0.5
                    # G71 U<doc> is radial depth per pass -> 2*doc in diametric X programming
                    step_x = max(0.1, 2.0 * g71_doc)
                    rough_feed = (feed * rpm) if (rpm > 0.0 and 0.0 < feed <= 10.0) else (feed if feed > 0.0 else 100.0)
                    if not is_id_rough:
                        x_tgt_min = min_px + allow_x
                        n_passes = max(1, min(200, int(math.ceil(max(0.0, x_start_g71 - x_tgt_min) / step_x))))
                        for pi in range(1, n_passes + 1):
                            xp = max(x_tgt_min, x_start_g71 - pi * step_x)
                            # Compute axial Z stop where profile reaches/exceeds xp
                            z_stop = min_pz + allow_z
                            for si in range(len(prof_pts) - 1):
                                ax0, az0 = prof_pts[si]
                                ax1, az1 = prof_pts[si + 1]
                                ax0_eff = ax0 + allow_x
                                ax1_eff = ax1 + allow_x
                                if ax0_eff <= xp <= ax1_eff and abs(ax1_eff - ax0_eff) > 1e-9:
                                    t_hit = (xp - ax0_eff) / (ax1_eff - ax0_eff)
                                    z_stop = az0 + t_hit * (az1 - az0) + allow_z
                                    break
                                if ax0_eff >= xp and si > 0:
                                    z_stop = az0 + allow_z
                                    break
                            _emit(src_ln, "rapid", xp, y, z_start_g71, rough_feed)
                            _emit(src_ln, "linear", xp, y, z_stop, rough_feed)
                            _emit(src_ln, "linear", xp + 2.0 * g71_retract, y, z_stop + g71_retract, rough_feed)
                            _emit(src_ln, "rapid", xp + 2.0 * g71_retract, y, z_start_g71, rough_feed)
                    else:
                        x_tgt_max = max_px - allow_x
                        n_passes = max(1, min(200, int(math.ceil(max(0.0, x_tgt_max - x_start_g71) / step_x))))
                        for pi in range(1, n_passes + 1):
                            xp = min(x_tgt_max, x_start_g71 + pi * step_x)
                            z_stop = min_pz + allow_z
                            for si in range(len(prof_pts) - 1):
                                ax0, az0 = prof_pts[si]
                                ax1, az1 = prof_pts[si + 1]
                                ax0_eff = ax0 - allow_x
                                ax1_eff = ax1 - allow_x
                                if ax1_eff <= xp <= ax0_eff and abs(ax1_eff - ax0_eff) > 1e-9:
                                    t_hit = (xp - ax0_eff) / (ax1_eff - ax0_eff)
                                    z_stop = az0 + t_hit * (az1 - az0) + allow_z
                                    break
                            _emit(src_ln, "rapid", xp, y, z_start_g71, rough_feed)
                            _emit(src_ln, "linear", xp, y, z_stop, rough_feed)
                            _emit(src_ln, "linear", xp - 2.0 * g71_retract, y, z_stop + g71_retract, rough_feed)
                            _emit(src_ln, "rapid", xp - 2.0 * g71_retract, y, z_start_g71, rough_feed)
                    _emit(src_ln, "rapid", x_start_g71, y, z_start_g71, rough_feed)
                    x, z = x_start_g71, z_start_g71
            continue

        # Fanuc / Haas G70 finishing pass following P..Q contour
        if any(abs(g - 70.0) < 0.05 for g in g_codes) and "P" in word_map and "Q" in word_map:
            canned_cycles.add("G70")
            p_lbl = int(round(word_map["P"]))
            q_lbl = int(round(word_map["Q"]))
            idx_p = n_label_to_idx.get(p_lbl)
            idx_q = n_label_to_idx.get(q_lbl)
            if idx_p is None or idx_q is None or idx_q < idx_p:
                issues.append(
                    f"Line {src_ln}: Unresolved G70 contour labels N{p_lbl}..N{q_lbl} "
                    f"(P={p_lbl}, Q={q_lbl} not found or invalid order)"
                )
                continue
            if idx_p is not None and idx_q is not None and idx_q >= idx_p:
                x_s70, z_s70 = x, z
                px_cur, pz_cur = x, z
                fin_feed = (feed * rpm) if (rpm > 0.0 and 0.0 < feed <= 10.0) else (feed if feed > 0.0 else 100.0)
                for ci in range(idx_p, idx_q + 1):
                    c_raw = re.sub(r"\([^)]*\)", "", exp.expanded_lines[ci]).split(";", 1)[0].strip().upper()
                    c_words = {m.group(1): float(m.group(2)) for m in _WORD_RE.finditer(c_raw)}
                    if "X" in c_words or "Z" in c_words:
                        px_cur = (c_words["X"] * unit_scale) if "X" in c_words else px_cur
                        pz_cur = (c_words["Z"] * unit_scale) if "Z" in c_words else pz_cur
                        _emit(src_ln, "linear", px_cur, y, pz_cur, fin_feed)
                _emit(src_ln, "rapid", x_s70, y, z_s70, fin_feed)
                x, z = x_s70, z_s70
            continue

        # Fanuc / Haas G76 multi-pass threading canned cycle (1-line or 2-line)
        if any(abs(g - 76.0) < 0.05 for g in g_codes):
            canned_cycles.add("G76")
            if "X" not in word_map and "Z" not in word_map:
                # First line of 2-line Fanuc G76: P<mm><rr><aa> Q<dmin> R<finish>
                if "P" in word_map:
                    p_str = f"{int(round(abs(word_map['P']))):06d}"
                    g76_spring_passes = max(0, min(10, int(p_str[:2])))
                continue
            x_tgt = (word_map["X"] * unit_scale if abs_mode else x + word_map["X"] * unit_scale) if "X" in word_map else x
            z_tgt = (word_map["Z"] * unit_scale if abs_mode else z + word_map["Z"] * unit_scale) if "Z" in word_map else z
            if "K" in word_map:
                th_depth = abs(word_map["K"]) * unit_scale
            elif "P" in word_map:
                p_raw = abs(word_map["P"])
                th_depth = (p_raw / 1000.0 if p_raw > 50.0 else p_raw) * unit_scale
            else:
                th_depth = max(0.5, abs(x - x_tgt) * 0.5)
            if "D" in word_map:
                d_first = abs(word_map["D"]) * unit_scale
            elif "Q" in word_map:
                q_raw = abs(word_map["Q"])
                d_first = (q_raw / 1000.0 if q_raw > 50.0 else q_raw) * unit_scale
            else:
                d_first = max(0.15, th_depth / 4.0)
            th_depth = max(0.1, th_depth)
            d_first = max(0.05, min(th_depth, d_first))
            n_rough = max(2, min(16, int(math.ceil((th_depth / d_first) ** 1.3))))
            is_internal = x_tgt > x
            sign = -1.0 if is_internal else 1.0
            x_start_th = x_tgt + sign * 2.0 * th_depth
            x_clear = x_start_th + sign * 1.5
            z_start_th = z
            pitch_val = (word_map["E"] * unit_scale) if "E" in word_map else feed
            if pitch_val > 0.0:
                th_feed = (pitch_val * rpm) if (rpm > 0.0 and pitch_val <= 25.0) else pitch_val
            else:
                th_feed = 50.0
            for p_i in range(1, n_rough + 1):
                frac = math.sqrt(p_i / n_rough)
                xp = x_start_th - sign * 2.0 * th_depth * frac
                _emit(src_ln, "rapid", xp, y, z_start_th, th_feed)
                _emit(src_ln, "linear", xp, y, z_tgt, th_feed)
                _emit(src_ln, "rapid", x_clear, y, z_tgt, th_feed)
                _emit(src_ln, "rapid", x_clear, y, z_start_th, th_feed)
            for _sp in range(max(1, g76_spring_passes)):
                _emit(src_ln, "rapid", x_tgt, y, z_start_th, th_feed)
                _emit(src_ln, "linear", x_tgt, y, z_tgt, th_feed)
                _emit(src_ln, "rapid", x_clear, y, z_tgt, th_feed)
                _emit(src_ln, "rapid", x_clear, y, z_start_th, th_feed)
            x, z = x_clear, z_start_th
            continue

        # Model G52 (local work-coordinate shift) and G92 (workpiece datum shift) explicitly
        if any(abs(g - 52.0) < 0.05 for g in g_codes):
            for idx_s, ax_s in enumerate(("X", "Y", "Z")):
                if ax_s in word_map:
                    g52_shift[idx_s] = word_map[ax_s] * unit_scale
            continue

        if any(abs(g - 92.0) < 0.05 for g in g_codes) and any(k in word_map for k in ("X", "Y", "Z")):
            if not frames:
                if "X" in word_map:
                    x = word_map["X"] * unit_scale
                if "Y" in word_map:
                    y = word_map["Y"] * unit_scale
                if "Z" in word_map:
                    z = word_map["Z"] * unit_scale
            else:
                for idx_s, (ax_s, cur_v) in enumerate((("X", x), ("Y", y), ("Z", z))):
                    if ax_s in word_map:
                        g92_shift[idx_s] = cur_v - (word_map[ax_s] * unit_scale) - g52_shift[idx_s]
            continue

        # Model G53 (machine coordinates) and G28 (intermediate point -> machine home) explicitly
        if any(abs(g - 53.0) < 0.05 for g in g_codes):
            wcs_off = spec.wcs_machine_offset
            if wcs_off is not None:
                nx = (word_map["X"] * unit_scale - wcs_off[0]) if "X" in word_map else x
                ny = (word_map["Y"] * unit_scale - wcs_off[1]) if "Y" in word_map else y
                nz = (word_map["Z"] * unit_scale - wcs_off[2]) if "Z" in word_map else z
            else:
                nx = word_map["X"] * unit_scale if "X" in word_map else x
                ny = word_map["Y"] * unit_scale if "Y" in word_map else y
                if "Z" in word_map:
                    zm = word_map["Z"] * unit_scale
                    # Standard mill retract 'G53 G00 Z0.' moves spindle to machine top home_z;
                    # explicit non-zero machine Z (e.g. Z-5 or Z-120) moves to exact Z coordinate for collision check
                    nz = home_z if (abs(zm) < 1e-6 and "X" not in word_map and "Y" not in word_map) else zm
                else:
                    nz = z
            x, y, z = nx, ny, nz
            _emit(src_ln, "rapid", x, y, z, feed)
            continue

        if any(abs(g - 28.0) < 0.05 for g in g_codes):
            # ISO 6983 G28: Step 1 move to intermediate point (respecting G90/G91), Step 2 move named axes to machine home
            ix = ((word_map["X"] * unit_scale + g52_shift[0] + g92_shift[0]) if abs_mode else x + word_map["X"] * unit_scale) if "X" in word_map else x
            iy = ((word_map["Y"] * unit_scale + g52_shift[1] + g92_shift[1]) if abs_mode else y + word_map["Y"] * unit_scale) if "Y" in word_map else y
            iz = ((word_map["Z"] * unit_scale + g52_shift[2] + g92_shift[2]) if abs_mode else z + word_map["Z"] * unit_scale) if "Z" in word_map else z
            if abs(ix - x) > 1e-6 or abs(iy - y) > 1e-6 or abs(iz - z) > 1e-6:
                x, y, z = ix, iy, iz
                _emit(src_ln, "rapid", x, y, z, feed)
            hx = home_x if "X" in word_map else x
            hy = home_y if "Y" in word_map else y
            hz = home_z if "Z" in word_map else z
            x, y, z = hx, hy, hz
            _emit(src_ln, "rapid", x, y, z, feed)
            continue

        # Update 3D surface normal vector for G41.2/G42.2 (I,J,K) or Sinumerik CUT3DF (A4,B4,C4)
        if comp_3d_active and motion_mode not in ("arc_cw", "arc_ccw"):
            if sinu_normal_parsed is not None:
                cur_surface_normal = sinu_normal_parsed
            elif any(k in word_map for k in ("I", "J", "K")):
                n_vec = _normalize_normal_vec(
                    word_map.get("I", 0.0),
                    word_map.get("J", 0.0),
                    word_map.get("K", 0.0),
                )
                if n_vec is not None:
                    cur_surface_normal = n_vec
                else:
                    issues.append(f"Line {src_ln}: Zero-length 3D surface normal (I,J,K) in {comp_mode} block.")
            elif any(abs(g - 41.2) < 0.05 or abs(g - 42.2) < 0.05 for g in g_codes) and cur_surface_normal is None:
                issues.append(f"Line {src_ln}: {comp_mode} activated without 3D surface normal vector (I,J,K).")

        has_axis = any(k in word_map for k in ("X", "Y", "Z", "A", "B", "C"))
        has_arc_param = motion_mode in ("arc_cw", "arc_ccw") and any(k in word_map for k in ("I", "J", "K", "R"))
        if active_cycle is not None and (has_axis or "L" in word_map or "R" in word_map):
            if spindle_running is False:
                issues.append(
                    f"Line {src_ln}: SPINDLE_STOPPED_DURING_CUT: canned cycle {active_cycle} executed while spindle is stopped (M05)"
                )
            if pending_tool_num is not None and pending_tool_suspect:
                issues.append(
                    f"Line {src_ln}: MISSING_TOOL_CHANGE_M06: canned cycle {active_cycle} executed after T{pending_tool_num:02d} "
                    f"(line {pending_tool_line}) without M06; spindle still holds T{tool_num:02d}"
                )
                pending_tool_suspect = False
            if "R" in word_map:
                r_scaled = word_map["R"] * unit_scale
                cycle_r = (r_scaled + g52_shift[2] + g92_shift[2]) if abs_mode else (initial_z + r_scaled)
            if "Z" in word_map:
                z_scaled = word_map["Z"] * unit_scale
                cycle_z = (z_scaled + g52_shift[2] + g92_shift[2]) if abs_mode else (cycle_r + z_scaled)
            if "Q" in word_map:
                q_val = abs(word_map["Q"])
                cycle_q = (q_val / 1000.0 if (unit_scale == 1.0 and q_val > 100.0) else q_val) * unit_scale
            # NEW-P0-10: Never silently clamp L > 500 to PASS! Simulate honestly up to 5000 repeats;
            # if L exceeds 5000, mark release_gate = INCOMPLETE so unverified repeats can never PASS.
            max_cycle_repeat_l = 5000
            raw_l = int(round(word_map["L"])) if "L" in word_map else 1
            if raw_l < 0:
                issues.append(f"Line {src_ln}: Negative canned cycle repeat count L{raw_l}")
                continue
            if raw_l > max_cycle_repeat_l:
                incomplete_reasons.append(
                    f"Line {src_ln}: CYCLE_REPEAT_LIMIT_EXCEEDED: L={raw_l} exceeds simulator limit {max_cycle_repeat_l}"
                )
                l_count = max_cycle_repeat_l
            else:
                l_count = raw_l
            if l_count == 0:
                if "X" in word_map:
                    x = (word_map["X"] * unit_scale + g52_shift[0] + g92_shift[0]) if abs_mode else x + word_map["X"] * unit_scale
                if "Y" in word_map:
                    y = (word_map["Y"] * unit_scale + g52_shift[1] + g92_shift[1]) if abs_mode else y + word_map["Y"] * unit_scale
                continue
            dx_inc = (word_map["X"] * unit_scale) if (not abs_mode and "X" in word_map) else 0.0
            dy_inc = (word_map["Y"] * unit_scale) if (not abs_mode and "Y" in word_map) else 0.0
            for rep_i in range(l_count):
                if abs_mode:
                    if rep_i == 0:
                        if "X" in word_map:
                            x = word_map["X"] * unit_scale + g52_shift[0] + g92_shift[0]
                        if "Y" in word_map:
                            y = word_map["Y"] * unit_scale + g52_shift[1] + g92_shift[1]
                else:
                    x += dx_inc
                    y += dy_inc
                _expand_canned_cycle(src_ln, active_cycle, x, y, cycle_z, cycle_r, cycle_q)
                z = initial_z if retract_mode == "G98" else cycle_r
            continue

        if has_axis or has_arc_param:
            if motion_mode != "rapid":
                if spindle_running is False:
                    issues.append(
                        f"Line {src_ln}: SPINDLE_STOPPED_DURING_CUT: cutting motion ({motion_mode}) executed while spindle is stopped (M05)"
                    )
                if pending_tool_num is not None and pending_tool_suspect:
                    issues.append(
                        f"Line {src_ln}: MISSING_TOOL_CHANGE_M06: cutting executed after T{pending_tool_num:02d} "
                        f"(line {pending_tool_line}) without M06; spindle still holds T{tool_num:02d}"
                    )
                    pending_tool_suspect = False
            if feed_mode == "G93" and motion_mode != "rapid":
                if "F" not in word_map:
                    issues.append(f"Line {src_ln}: G93 inverse-time feed block missing mandatory non-modal F word.")
                elif word_map["F"] <= 0.0:
                    issues.append(f"Line {src_ln}: Non-positive inverse-time feedrate F{word_map['F']} in G93 mode.")
            prev_pt = (x, y, z)
            if "X" in word_map:
                x = (word_map["X"] * unit_scale + g52_shift[0] + g92_shift[0]) if abs_mode else x + word_map["X"] * unit_scale
            if "Y" in word_map:
                y = (word_map["Y"] * unit_scale + g52_shift[1] + g92_shift[1]) if abs_mode else y + word_map["Y"] * unit_scale
            if "Z" in word_map:
                z = (word_map["Z"] * unit_scale + g52_shift[2] + g92_shift[2]) if abs_mode else z + word_map["Z"] * unit_scale
            if "A" in word_map:
                a_deg = word_map["A"] if abs_mode else a_deg + word_map["A"]
            if "B" in word_map:
                b_deg = word_map["B"] if abs_mode else b_deg + word_map["B"]
            if "C" in word_map:
                c_deg = word_map["C"] if abs_mode else c_deg + word_map["C"]
            if motion_mode in ("arc_cw", "arc_ccw"):
                arcs_count += 1
                ijk_scaled = (
                    word_map["I"] * unit_scale if "I" in word_map else None,
                    word_map["J"] * unit_scale if "J" in word_map else None,
                    word_map["K"] * unit_scale if "K" in word_map else None,
                )
                r_scaled = word_map["R"] * unit_scale if "R" in word_map else None
                try:
                    arc_pts = _interpolate_arc_points(
                        prev_pt,
                        (x, y, z),
                        is_cw=(motion_mode == "arc_cw"),
                        plane=plane_mode,
                        ijk=ijk_scaled,
                        r_word=r_scaled,
                    )
                except ValueError as arc_exc:
                    issues.append(f"Line {src_ln}: {arc_exc}")
                    continue
                if feed_mode == "G93" and feed > 0.05 and len(arc_pts) > 1:
                    chord_lens: list[float] = []
                    cur_a = prev_pt
                    for pt_a in arc_pts:
                        chord_lens.append(
                            math.sqrt((pt_a[0] - cur_a[0]) ** 2 + (pt_a[1] - cur_a[1]) ** 2 + (pt_a[2] - cur_a[2]) ** 2)
                        )
                        cur_a = pt_a
                    total_arc_len = sum(chord_lens)
                    for (ax_x, ax_y, ax_z), cl_k in zip(arc_pts, chord_lens):
                        sub_f = (feed * total_arc_len / cl_k) if (total_arc_len > 1e-6 and cl_k > 1e-7) else (feed * len(arc_pts))
                        _emit(src_ln, motion_mode, ax_x, ax_y, ax_z, sub_f)
                else:
                    for ax_x, ax_y, ax_z in arc_pts:
                        _emit(src_ln, motion_mode, ax_x, ax_y, ax_z, feed)
            else:
                _emit(src_ln, motion_mode, x, y, z, feed)

    comp_balanced = comp_mode == "G40" and not comp_3d_active
    if not comp_balanced:
        issues.append(f"Cutter radius compensation ({comp_mode}) was not cancelled with G40 before program end.")

    if comp_used or comp_3d_used:
        frames = _apply_cutter_comp_offset(
            frames,
            spec.tool_diameter_mm * 0.5,
            comp_3d_radius=spec.comp_3d_radius_mm,
        )

    bounds: dict[str, float] = {}
    if frames:
        xs = [f.x for f in frames]
        ys = [f.y for f in frames]
        zs = [f.z for f in frames]
        bounds = {
            "x_min": round(min(xs), 3),
            "x_max": round(max(xs), 3),
            "y_min": round(min(ys), 3),
            "y_max": round(max(ys), 3),
            "z_min": round(min(zs), 3),
            "z_max": round(max(zs), 3),
        }

    # --- Optional Rust 5X Tri-Dexel IPW material removal & ±0.005 mm deviation map ---
    rsim = _resolve_rust_sim()
    tri_used = False
    tri_summary: Optional[dict[str, Any]] = None
    dev_map: Optional[dict[str, Any]] = None
    collisions: list[dict[str, Any]] = []
    eff_flute_for_bvh = float(spec.tool_flute_length_mm)

    if spec.run_tri_dexel and rsim is not None and hasattr(rsim, "TriDexelStock") and len(frames) >= 1:
        if spec.stock_box is not None:
            bx0, bx1, by0, by1, bz0, bz1 = spec.stock_box
        else:
            pad = max(spec.tool_diameter_mm, 10.0)
            cut_frs = [f for f in frames if f.motion != "rapid"] or frames
            rapid_frs = [f for f in frames if f.motion == "rapid"]
            bx0 = min(f.x for f in cut_frs) - pad
            bx1 = max(f.x for f in cut_frs) + pad
            by0 = min(f.y for f in cut_frs) - pad
            by1 = max(f.y for f in cut_frs) + pad
            cut_z_min = min(f.z for f in cut_frs)
            cut_z_max = max(f.z for f in cut_frs)
            bz0 = cut_z_min - 4.0
            if rapid_frs:
                rapid_z_above = [f.z for f in rapid_frs if f.z > cut_z_min + 0.5]
                if rapid_z_above:
                    bz1 = min(max(cut_z_max, 0.0), min(rapid_z_above) - 0.5)
                else:
                    bz1 = cut_z_max + 0.5
            else:
                bz1 = cut_z_max + 1.0
            if bx1 - bx0 < 10.0:
                bx0, bx1 = bx0 - 15.0, bx1 + 15.0
            if by1 - by0 < 10.0:
                by0, by1 = by0 - 15.0, by1 + 15.0
            if bz1 - bz0 < 4.0:
                bz0 = bz1 - 6.0

        nx, ny, nz = spec.tri_dexel_resolution
        td = rsim.TriDexelStock(bx0, bx1, by0, by1, bz0, bz1, nx, ny, nz)
        tr = spec.tool_diameter_mm * 0.5
        if "tool_flute_length_mm" in spec.model_fields_set:
            eff_flute = spec.tool_flute_length_mm
        else:
            eff_flute = max(spec.tool_flute_length_mm, (bz1 - bz0) + 6.0)
        eff_flute_for_bvh = eff_flute
        shank_l = float(spec.tool_shank_length_mm)
        shank_r = (
            float(spec.tool_shank_diameter_mm) * 0.5
            if spec.tool_shank_diameter_mm is not None
            else (tr if shank_l > 0.0 else 0.0)
        )
        holder_l = float(spec.tool_holder_length_mm)
        holder_r = (
            float(spec.tool_holder_diameter_mm) * 0.5
            if spec.tool_holder_diameter_mm is not None
            else (max(tr * 2.0, 18.0) if holder_l > 0.0 else 0.0)
        )
        # RE-P1-06: Always check frame 0 first (even when len(frames) >= 2) so an initial
        # rapid crash into stock (e.g. G00 X5 Y0 Z-4 followed by G01 Z5) is never skipped.
        if frames:
            f_init = frames[0]
            td.apply_5axis_sweep(
                [f_init.x, f_init.y, f_init.z],
                [f_init.x, f_init.y, f_init.z],
                list(f_init.tool_axis),
                list(f_init.tool_axis),
                tr,
                eff_flute,
                spec.is_ball_end,
                f_init.motion == "rapid",
                f"nc_line_{f_init.source_line}",
                f_init.source_line,
                shank_l,
                shank_r,
                holder_r,
                holder_l,
            )
            for i in range(1, len(frames)):
                f0, f1 = frames[i - 1], frames[i]
                td.apply_5axis_sweep(
                    [f0.x, f0.y, f0.z],
                    [f1.x, f1.y, f1.z],
                    list(f0.tool_axis),
                    list(f1.tool_axis),
                    tr,
                    eff_flute,
                    spec.is_ball_end,
                    f1.motion == "rapid",
                    f"nc_line_{f1.source_line}",
                    f1.source_line,
                    shank_l,
                    shank_r,
                    holder_r,
                    holder_l,
                )
        tri_used = True
        tri_summary = json.loads(td.summary_json())
        collisions = json.loads(td.collisions_json())
        if spec.target_vertices:
            norms = spec.target_normals or ([0.0, 0.0, 1.0] * (len(spec.target_vertices) // 3))
            dev_map = json.loads(
                td.evaluate_deviation_json(spec.target_vertices, norms, spec.deviation_tolerance_mm)
            )

    # Exact analytical BVH cutter-vs-triangle gouge check (zero sampling blind spots on coarse flat faces)
    target_mesh_requested = bool(spec.target_vertices)
    bvh_verified = False
    if target_mesh_requested and rsim is not None and hasattr(rsim, "TriangleBvh"):
        if len(frames) == 0:
            bvh_verified = True
        else:
            n_tv = len(spec.target_vertices) // 3
            tri_indices: Optional[list[int]] = None
            if spec.target_indices and len(spec.target_indices) >= 3:
                tri_indices = list(spec.target_indices)
            elif n_tv == 3:
                tri_indices = [0, 1, 2]
            elif n_tv >= 4:
                # Infer planar face triangulation only when all supplied target vertices are coplanar
                pts_t = [
                    (
                        float(spec.target_vertices[3 * k]),
                        float(spec.target_vertices[3 * k + 1]),
                        float(spec.target_vertices[3 * k + 2]),
                    )
                    for k in range(n_tv)
                ]
                p0t, p1t = pts_t[0], pts_t[1]
                e1t = (p1t[0] - p0t[0], p1t[1] - p0t[1], p1t[2] - p0t[2])
                plane_n: Optional[tuple[float, float, float]] = None
                for cand_p in pts_t[2:]:
                    e2t = (cand_p[0] - p0t[0], cand_p[1] - p0t[1], cand_p[2] - p0t[2])
                    cr = (
                        e1t[1] * e2t[2] - e1t[2] * e2t[1],
                        e1t[2] * e2t[0] - e1t[0] * e2t[2],
                        e1t[0] * e2t[1] - e1t[1] * e2t[0],
                    )
                    cl = math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
                    if cl > 1e-6:
                        plane_n = (cr[0] / cl, cr[1] / cl, cr[2] / cl)
                        break
                if plane_n is not None:
                    max_off = max(
                        abs(
                            (pt[0] - p0t[0]) * plane_n[0]
                            + (pt[1] - p0t[1]) * plane_n[1]
                            + (pt[2] - p0t[2]) * plane_n[2]
                        )
                        for pt in pts_t
                    )
                    if max_off <= 1e-4:
                        # Sort vertices cyclically around centroid in the plane to form a clean triangle fan
                        cx_p = sum(p[0] for p in pts_t) / n_tv
                        cy_p = sum(p[1] for p in pts_t) / n_tv
                        cz_p = sum(p[2] for p in pts_t) / n_tv
                        ref_v = (1.0, 0.0, 0.0) if abs(plane_n[0]) < 0.85 else (0.0, 1.0, 0.0)
                        u_p = (
                            plane_n[1] * ref_v[2] - plane_n[2] * ref_v[1],
                            plane_n[2] * ref_v[0] - plane_n[0] * ref_v[2],
                            plane_n[0] * ref_v[1] - plane_n[1] * ref_v[0],
                        )
                        ul = math.sqrt(u_p[0] ** 2 + u_p[1] ** 2 + u_p[2] ** 2) or 1.0
                        u_p = (u_p[0] / ul, u_p[1] / ul, u_p[2] / ul)
                        v_p = (
                            plane_n[1] * u_p[2] - plane_n[2] * u_p[1],
                            plane_n[2] * u_p[0] - plane_n[0] * u_p[2],
                            plane_n[0] * u_p[1] - plane_n[1] * u_p[0],
                        )
                        order = sorted(
                            range(n_tv),
                            key=lambda idx_v: math.atan2(
                                (pts_t[idx_v][0] - cx_p) * v_p[0]
                                + (pts_t[idx_v][1] - cy_p) * v_p[1]
                                + (pts_t[idx_v][2] - cz_p) * v_p[2],
                                (pts_t[idx_v][0] - cx_p) * u_p[0]
                                + (pts_t[idx_v][1] - cy_p) * u_p[1]
                                + (pts_t[idx_v][2] - cz_p) * u_p[2],
                            ),
                        )
                        tri_indices = []
                        for k_f in range(1, n_tv - 1):
                            tri_indices.extend([order[0], order[k_f], order[k_f + 1]])

            if tri_indices:
                tr_bvh = spec.tool_diameter_mm * 0.5
                cut_segs = []
                if frames and frames[0].motion != "rapid":
                    f0 = frames[0]
                    cut_segs.append(
                        ((f0.x, f0.y, f0.z), (f0.x, f0.y, f0.z), f0.tool_axis, f0.tool_axis, tr_bvh, eff_flute_for_bvh, spec.is_ball_end)
                    )
                for i in range(1, len(frames)):
                    f0, f1 = frames[i - 1], frames[i]
                    if f1.motion == "rapid":
                        continue
                    cut_segs.append(
                        ((f0.x, f0.y, f0.z), (f1.x, f1.y, f1.z), f0.tool_axis, f1.tool_axis, tr_bvh, eff_flute_for_bvh, spec.is_ball_end)
                    )
                if not cut_segs:
                    bvh_verified = True
                else:
                    bvh_t = rsim.TriangleBvh(spec.target_vertices, tri_indices)
                    if hasattr(bvh_t, "check_mill_segments_gouge_json"):
                        g_rep = json.loads(
                            bvh_t.check_mill_segments_gouge_json(cut_segs, spec.deviation_tolerance_mm)
                        )
                        bvh_verified = True
                        b_cnt = int(g_rep.get("gouge_count", 0))
                        b_max = round(float(g_rep.get("max_gouge_mm", 0.0)), 4)
                        if b_cnt > 0:
                            if dev_map is None:
                                dev_map = {
                                    "tolerance_mm": spec.deviation_tolerance_mm,
                                    "vertex_count": n_tv,
                                    "in_tolerance_count": max(0, n_tv - b_cnt),
                                    "in_tolerance_percent": round(100.0 * max(0, n_tv - b_cnt) / max(1, n_tv), 2),
                                    "gouge_count": b_cnt,
                                    "rest_count": 0,
                                    "max_gouge_mm": b_max,
                                    "max_rest_mm": 0.0,
                                    "vertex_colors": [],
                                }
                            else:
                                dev_map["gouge_count"] = max(int(dev_map.get("gouge_count", 0)), b_cnt)
                                dev_map["max_gouge_mm"] = max(float(dev_map.get("max_gouge_mm", 0.0)), b_max)
            elif tri_used:
                # Vertex-only target point cloud without face triangulation: evaluated via TriDexel deviation map
                bvh_verified = True

    cutting_moves = sum(1 for f in frames if f.motion != "rapid")
    rapid_moves = sum(1 for f in frames if f.motion == "rapid")
    gouge_count = int(dev_map.get("gouge_count", 0)) if dev_map else 0
    max_gouge_mm = float(dev_map.get("max_gouge_mm", 0.0)) if dev_map else 0.0

    gate_reasons: list[str] = []
    if issues:
        gate_reasons.extend(issues)
    if collisions:
        gate_reasons.extend(str(c.get("message") or c.get("code") or "COLLISION") for c in collisions)
    if gouge_count > 0:
        msg = (
            f"GOUGE_DETECTED: {gouge_count} triangle/vertex gouge(s) "
            f"(max_gouge={max_gouge_mm:.4f} mm > tol={spec.deviation_tolerance_mm:.4f} mm)"
        )
        gate_reasons.append(msg)
        issues.append(msg)

    if gate_reasons:
        release_gate: Literal["PASS", "FAIL", "NOT_VERIFIED", "UNSUPPORTED", "INCOMPLETE"] = "FAIL"
    elif incomplete_reasons:
        release_gate = "INCOMPLETE"
        gate_reasons.extend(incomplete_reasons)
        issues.extend(incomplete_reasons)
    elif (
        (spec.run_tri_dexel and not tri_used)
        or (spec.stock_box is not None and not tri_used)
        or (target_mesh_requested and not bvh_verified)
    ):
        release_gate = "NOT_VERIFIED"
        if target_mesh_requested and not bvh_verified:
            gate_reasons.append("TARGET_MESH_VERIFICATION_NOT_EXECUTED")
        else:
            gate_reasons.append("MATERIAL_SIMULATION_NOT_EXECUTED")
    else:
        release_gate = "PASS"

    return GCodeSimResult(
        valid=(len(issues) == 0 and len(collisions) == 0 and gouge_count == 0 and release_gate == "PASS"),
        dialect=dialect,
        macro_b_used=macro_used,
        macro_calls=exp.macro_calls,
        subprogram_calls=exp.subprogram_calls,
        loop_iterations=exp.loop_iterations,
        final_variables=exp.variables,
        rtcp_modes_detected=sorted(rtcp_modes),
        tilted_planes_detected=sorted(tilted_modes),
        canned_cycles_detected=sorted(canned_cycles),
        cutter_comp_used=comp_used,
        cutter_comp_balanced=comp_balanced,
        comp_3d_used=comp_3d_used,
        comp_3d_modes_detected=sorted(comp_3d_modes),
        frame_count=len(frames),
        cutting_moves=cutting_moves,
        rapid_moves=rapid_moves,
        arcs_count=arcs_count,
        estimated_time_sec=round(total_time_s, 3),
        bounds=bounds,
        tri_dexel_used=tri_used,
        tri_dexel_summary=tri_summary,
        deviation_map=dev_map,
        gouge_count=gouge_count,
        max_gouge_mm=round(max_gouge_mm, 4),
        release_gate=release_gate,
        release_gate_reasons=gate_reasons,
        collisions=collisions,
        issues=issues,
        frames=frames,
    )
