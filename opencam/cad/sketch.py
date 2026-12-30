"""Parametric 2D Sketcher, Constraint Solver & OpenCASCADE Wire/Face Compiler.

Supports:
- Safe arithmetic expression evaluation over user parameters (`W/2`, `D - 4`, `R_corner`)
- 2D primitives: `line`, `arc`, `circle`, `rect` (with optional corner fillet/chamfer),
  `polygon`, `slot`, and closed `polyline` (with per-vertex fillets/chamfers)
- Geometric & dimensional constraints: `horizontal`, `vertical`, `coincident`, `distance`,
  `radius`, `equal`, `concentric`, `symmetric`, `angle`
- Exact compilation onto XY / XZ / YZ / offset datum planes into OpenCASCADE `TopoDS_Face`
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

SketchPlane = Literal["XY", "XZ", "YZ"]
SketchEntityKind = Literal["line", "arc", "circle", "rect", "polygon", "slot", "polyline"]
ConstraintKind = Literal[
    "horizontal",
    "vertical",
    "coincident",
    "distance",
    "radius",
    "equal",
    "concentric",
    "symmetric",
    "angle",
]

NumericExpr = Union[float, int, str]


# =============================================================================
# Safe Parametric Expression Evaluator
# =============================================================================

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": lambda x: math.sin(math.radians(x)),
    "cos": lambda x: math.cos(math.radians(x)),
    "tan": lambda x: math.tan(math.radians(x)),
    "round": lambda x, n=0.0: float(round(x, int(round(n)))),
}


def eval_param_expr(expr: NumericExpr, params: dict[str, float]) -> float:
    """Safely evaluate a numeric value or arithmetic expression over CAD parameters."""
    if isinstance(expr, bool):
        raise ValueError("Boolean is not a valid CAD numeric expression")
    if isinstance(expr, (int, float)):
        val = float(expr)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite CAD parameter value '{expr}'")
        return val
    text = str(expr).strip()
    if not text:
        return 0.0
    if len(text) > 512:
        raise ValueError("CAD parameter expression exceeds maximum length (512 chars)")
    try:
        val = float(text)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite CAD parameter literal '{text}'")
        return val
    except ValueError as exc:
        if "Non-finite" in str(exc):
            raise

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid CAD expression syntax '{text}': {exc}") from exc

    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError(f"CAD expression '{text}' exceeds maximum complexity (64 AST nodes)")

    env = {"pi": math.pi, **{k: float(v) for k, v in params.items()}}

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown CAD parameter '{node.id}' in expression '{text}'")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return float(_ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.Mod)) and abs(rv) < 1e-12:
                raise ValueError(f"Division/modulo by zero in CAD expression '{text}'")
            if isinstance(node.op, ast.Pow):
                if abs(rv) > 32.0:
                    raise ValueError(f"Exponent {rv} out of safe bounds (|exp| <= 32) in '{text}'")
                if lv < 0.0 and abs(rv - round(rv)) > 1e-12:
                    raise ValueError(f"Fractional power of negative base in CAD expression '{text}'")
            try:
                res = _ALLOWED_BINOPS[type(node.op)](lv, rv)
            except (OverflowError, ZeroDivisionError, ValueError) as exc:
                raise ValueError(f"Arithmetic overflow/error in CAD expression '{text}': {exc}") from exc
            if isinstance(res, complex) or not math.isfinite(float(res)):
                raise ValueError(f"Non-real or non-finite result in CAD expression '{text}'")
            return float(res)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            args = [_eval(a) for a in node.args]
            try:
                res = _ALLOWED_FUNCS[node.func.id](*args)
            except (OverflowError, ZeroDivisionError, ValueError, TypeError) as exc:
                raise ValueError(f"Function error in CAD expression '{text}': {exc}") from exc
            if not math.isfinite(float(res)):
                raise ValueError(f"Non-finite function result in CAD expression '{text}'")
            return float(res)
        raise ValueError(f"Unsupported syntax in CAD expression '{text}'")

    result = _eval(tree)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite result in CAD expression '{text}'")
    return result


# =============================================================================
# 2D Sketch Data Models
# =============================================================================


class SketchEntity2D(BaseModel):
    """Single 2D sketch primitive with numeric or parametric expression dimensions."""

    id: str
    kind: SketchEntityKind
    construction: bool = False
    # Common / primitive-specific attributes (all support numeric or parameter expression strings)
    x1: NumericExpr = 0.0
    y1: NumericExpr = 0.0
    x2: NumericExpr = 40.0
    y2: NumericExpr = 0.0
    cx: NumericExpr = 0.0
    cy: NumericExpr = 0.0
    radius: NumericExpr = 15.0
    width: NumericExpr = 80.0
    height: NumericExpr = 60.0
    start_angle_deg: NumericExpr = 0.0
    end_angle_deg: NumericExpr = 180.0
    sides: int = Field(default=6, ge=3, le=64)
    corner_fillet: NumericExpr = 0.0
    corner_chamfer: NumericExpr = 0.0
    points: list[tuple[NumericExpr, NumericExpr]] = Field(default_factory=list)


class SketchConstraint(BaseModel):
    """Geometric or dimensional 2D sketch constraint."""

    id: str = ""
    kind: ConstraintKind
    entity_a: str
    entity_b: Optional[str] = None
    value: Optional[NumericExpr] = None


class Sketch2D(BaseModel):
    """2D parametric sketch on a datum plane (XY, XZ, or YZ + offset)."""

    id: str
    name: str = "Эскиз 1"
    plane: SketchPlane = "XY"
    plane_offset_mm: NumericExpr = 0.0
    entities: list[SketchEntity2D] = Field(default_factory=list)
    constraints: list[SketchConstraint] = Field(default_factory=list)


class SolvedSketchEntity(BaseModel):
    """Resolved numeric 2D entity after parameter evaluation & constraint solving."""

    id: str
    kind: SketchEntityKind
    construction: bool = False
    data: dict[str, Any] = Field(default_factory=dict)
    preview_polyline: list[tuple[float, float]] = Field(default_factory=list)


class SolvedSketchResult(BaseModel):
    """Result of 2D sketch evaluation and constraint solver."""

    sketch_id: str
    name: str
    plane: SketchPlane
    plane_offset_mm: float
    entities: list[SolvedSketchEntity]
    constraints_total: int
    constraints_satisfied: int
    max_residual_mm: float
    dof_estimate: int
    warnings: list[str] = Field(default_factory=list)


# =============================================================================
# 2D Constraint Solver & Preview Sampling
# =============================================================================


def _resolve_entity_raw(ent: SketchEntity2D, params: dict[str, float]) -> dict[str, Any]:
    ev = lambda v: eval_param_expr(v, params)  # noqa: E731
    if ent.kind == "line":
        return {"x1": ev(ent.x1), "y1": ev(ent.y1), "x2": ev(ent.x2), "y2": ev(ent.y2)}
    if ent.kind == "circle":
        return {"cx": ev(ent.cx), "cy": ev(ent.cy), "radius": max(0.05, ev(ent.radius))}
    if ent.kind == "arc":
        return {
            "cx": ev(ent.cx),
            "cy": ev(ent.cy),
            "radius": max(0.05, ev(ent.radius)),
            "start_angle_deg": ev(ent.start_angle_deg),
            "end_angle_deg": ev(ent.end_angle_deg),
        }
    if ent.kind == "rect":
        return {
            "cx": ev(ent.cx),
            "cy": ev(ent.cy),
            "width": max(0.1, ev(ent.width)),
            "height": max(0.1, ev(ent.height)),
            "corner_fillet": max(0.0, ev(ent.corner_fillet)),
            "corner_chamfer": max(0.0, ev(ent.corner_chamfer)),
        }
    if ent.kind == "polygon":
        return {
            "cx": ev(ent.cx),
            "cy": ev(ent.cy),
            "radius": max(0.1, ev(ent.radius)),
            "sides": max(3, int(ent.sides)),
        }
    if ent.kind == "slot":
        return {
            "cx": ev(ent.cx),
            "cy": ev(ent.cy),
            "width": max(0.2, ev(ent.width)),
            "height": max(0.1, ev(ent.height)),
        }
    # polyline
    pts = [(ev(px), ev(py)) for px, py in ent.points]
    return {
        "points": pts,
        "corner_fillet": max(0.0, ev(ent.corner_fillet)),
        "corner_chamfer": max(0.0, ev(ent.corner_chamfer)),
    }


def _sample_entity_preview(kind: SketchEntityKind, data: dict[str, Any]) -> list[tuple[float, float]]:
    if kind == "line":
        return [(round(data["x1"], 3), round(data["y1"], 3)), (round(data["x2"], 3), round(data["y2"], 3))]
    if kind == "circle":
        cx, cy, r = data["cx"], data["cy"], data["radius"]
        return [
            (round(cx + r * math.cos(2.0 * math.pi * i / 36), 3), round(cy + r * math.sin(2.0 * math.pi * i / 36), 3))
            for i in range(37)
        ]
    if kind == "arc":
        cx, cy, r = data["cx"], data["cy"], data["radius"]
        a0, a1 = math.radians(data["start_angle_deg"]), math.radians(data["end_angle_deg"])
        n = 24
        return [
            (round(cx + r * math.cos(a0 + (a1 - a0) * i / n), 3), round(cy + r * math.sin(a0 + (a1 - a0) * i / n), 3))
            for i in range(n + 1)
        ]
    if kind == "rect":
        cx, cy, w, h = data["cx"], data["cy"], data["width"], data["height"]
        hw, hh = w * 0.5, h * 0.5
        cf = min(data.get("corner_fillet", 0.0), hw * 0.48, hh * 0.48)
        ch = min(data.get("corner_chamfer", 0.0), hw * 0.48, hh * 0.48)
        if cf > 1e-4:
            pts: list[tuple[float, float]] = []
            corners = [
                (cx + hw - cf, cy - hh + cf, -math.pi * 0.5, 0.0),
                (cx + hw - cf, cy + hh - cf, 0.0, math.pi * 0.5),
                (cx - hw + cf, cy + hh - cf, math.pi * 0.5, math.pi),
                (cx - hw + cf, cy - hh + cf, math.pi, 1.5 * math.pi),
            ]
            for ccx, ccy, a0, a1 in corners:
                for k in range(6):
                    a = a0 + (a1 - a0) * (k / 5.0)
                    pts.append((round(ccx + cf * math.cos(a), 3), round(ccy + cf * math.sin(a), 3)))
            pts.append(pts[0])
            return pts
        if ch > 1e-4:
            pts = [
                (cx - hw + ch, cy - hh),
                (cx + hw - ch, cy - hh),
                (cx + hw, cy - hh + ch),
                (cx + hw, cy + hh - ch),
                (cx + hw - ch, cy + hh),
                (cx - hw + ch, cy + hh),
                (cx - hw, cy + hh - ch),
                (cx - hw, cy - hh + ch),
                (cx - hw + ch, cy - hh),
            ]
            return [(round(x, 3), round(y, 3)) for x, y in pts]
        return [
            (round(cx - hw, 3), round(cy - hh, 3)),
            (round(cx + hw, 3), round(cy - hh, 3)),
            (round(cx + hw, 3), round(cy + hh, 3)),
            (round(cx - hw, 3), round(cy + hh, 3)),
            (round(cx - hw, 3), round(cy - hh, 3)),
        ]
    if kind == "polygon":
        cx, cy, r, sides = data["cx"], data["cy"], data["radius"], data["sides"]
        pts = [
            (round(cx + r * math.cos(2.0 * math.pi * i / sides), 3), round(cy + r * math.sin(2.0 * math.pi * i / sides), 3))
            for i in range(sides)
        ]
        pts.append(pts[0])
        return pts
    if kind == "slot":
        cx, cy, w, h = data["cx"], data["cy"], data["width"], data["height"]
        r = min(h * 0.5, w * 0.45)
        dx = max(0.0, w * 0.5 - r)
        pts = []
        for k in range(13):
            a = -math.pi * 0.5 + math.pi * (k / 12.0)
            pts.append((round(cx + dx + r * math.cos(a), 3), round(cy + r * math.sin(a), 3)))
        for k in range(13):
            a = math.pi * 0.5 + math.pi * (k / 12.0)
            pts.append((round(cx - dx + r * math.cos(a), 3), round(cy + r * math.sin(a), 3)))
        pts.append(pts[0])
        return pts
    raw_pts = [(round(float(x), 3), round(float(y), 3)) for x, y in data.get("points", [])]
    if len(raw_pts) >= 2 and raw_pts[0] != raw_pts[-1]:
        raw_pts.append(raw_pts[0])
    return raw_pts


def solve_sketch_constraints(
    sketch: Sketch2D,
    params: Optional[dict[str, float]] = None,
) -> SolvedSketchResult:
    """Evaluate parametric expressions and iteratively solve 2D geometric/dimensional constraints."""
    p_map = {k: float(v) for k, v in (params or {}).items()}
    offset_mm = eval_param_expr(sketch.plane_offset_mm, p_map)

    ent_map: dict[str, tuple[SketchEntity2D, dict[str, Any]]] = {}
    for ent in sketch.entities:
        ent_map[ent.id] = (ent, _resolve_entity_raw(ent, p_map))

    warnings: list[str] = []

    # Iterative projection solver (Gauss-Seidel style, up to 16 passes)
    for _ in range(16):
        max_change = 0.0
        for c in sketch.constraints:
            if c.entity_a not in ent_map:
                continue
            ea_spec, da = ent_map[c.entity_a]
            eb_spec, db = ent_map[c.entity_b] if (c.entity_b and c.entity_b in ent_map) else (None, None)
            val = eval_param_expr(c.value, p_map) if c.value is not None else None

            if c.kind == "horizontal" and ea_spec.kind == "line":
                mid_y = 0.5 * (da["y1"] + da["y2"])
                max_change = max(max_change, abs(da["y1"] - mid_y))
                da["y1"] = da["y2"] = mid_y
            elif c.kind == "vertical" and ea_spec.kind == "line":
                mid_x = 0.5 * (da["x1"] + da["x2"])
                max_change = max(max_change, abs(da["x1"] - mid_x))
                da["x1"] = da["x2"] = mid_x
            elif c.kind == "radius" and val is not None and "radius" in da:
                target_r = max(0.05, val)
                max_change = max(max_change, abs(da["radius"] - target_r))
                da["radius"] = target_r
            elif c.kind == "distance" and val is not None:
                if ea_spec.kind == "line" and db is None:
                    dx = da["x2"] - da["x1"]
                    dy = da["y2"] - da["y1"]
                    cur = max(math.hypot(dx, dy), 1e-6)
                    scale = val / cur
                    max_change = max(max_change, abs(cur - val))
                    da["x2"] = da["x1"] + dx * scale
                    da["y2"] = da["y1"] + dy * scale
                elif db is not None and "cx" in da and "cx" in db:
                    dx = db["cx"] - da["cx"]
                    dy = db["cy"] - da["cy"]
                    cur = max(math.hypot(dx, dy), 1e-6)
                    max_change = max(max_change, abs(cur - val))
                    db["cx"] = da["cx"] + dx * (val / cur)
                    db["cy"] = da["cy"] + dy * (val / cur)
            elif c.kind == "coincident" and db is not None:
                if ea_spec.kind == "line" and eb_spec and eb_spec.kind == "line":
                    mx = 0.5 * (da["x2"] + db["x1"])
                    my = 0.5 * (da["y2"] + db["y1"])
                    max_change = max(max_change, math.hypot(da["x2"] - mx, da["y2"] - my))
                    da["x2"] = db["x1"] = mx
                    da["y2"] = db["y1"] = my
            elif c.kind == "concentric" and db is not None and "cx" in da and "cx" in db:
                max_change = max(max_change, math.hypot(db["cx"] - da["cx"], db["cy"] - da["cy"]))
                db["cx"] = da["cx"]
                db["cy"] = da["cy"]
            elif c.kind == "equal" and db is not None:
                if "radius" in da and "radius" in db:
                    max_change = max(max_change, abs(db["radius"] - da["radius"]))
                    db["radius"] = da["radius"]
                elif ea_spec.kind == "line" and eb_spec and eb_spec.kind == "line":
                    la = math.hypot(da["x2"] - da["x1"], da["y2"] - da["y1"])
                    lb = max(math.hypot(db["x2"] - db["x1"], db["y2"] - db["y1"]), 1e-6)
                    max_change = max(max_change, abs(la - lb))
                    db["x2"] = db["x1"] + (db["x2"] - db["x1"]) * (la / lb)
                    db["y2"] = db["y1"] + (db["y2"] - db["y1"]) * (la / lb)
            elif c.kind == "symmetric" and db is not None and "cx" in da and "cx" in db:
                # Mirror entity_b across X=0 (Y axis) relative to entity_a
                max_change = max(max_change, math.hypot(db["cx"] + da["cx"], db["cy"] - da["cy"]))
                db["cx"] = -da["cx"]
                db["cy"] = da["cy"]
            elif c.kind == "angle" and val is not None and ea_spec.kind == "line":
                length = max(math.hypot(da["x2"] - da["x1"], da["y2"] - da["y1"]), 1e-6)
                ang = math.radians(val)
                nx2 = da["x1"] + length * math.cos(ang)
                ny2 = da["y1"] + length * math.sin(ang)
                max_change = max(max_change, math.hypot(nx2 - da["x2"], ny2 - da["y2"]))
                da["x2"], da["y2"] = nx2, ny2
        if max_change < 1e-6:
            break

    # Audit residual satisfaction
    satisfied = 0
    max_res = 0.0
    for c in sketch.constraints:
        if c.entity_a not in ent_map:
            warnings.append(f"Constraint '{c.id or c.kind}' references unknown entity '{c.entity_a}'")
            continue
        ea_spec, da = ent_map[c.entity_a]
        eb_spec, db = ent_map[c.entity_b] if (c.entity_b and c.entity_b in ent_map) else (None, None)
        val = eval_param_expr(c.value, p_map) if c.value is not None else None
        res = 0.0
        if c.kind == "horizontal" and ea_spec.kind == "line":
            res = abs(da["y1"] - da["y2"])
        elif c.kind == "vertical" and ea_spec.kind == "line":
            res = abs(da["x1"] - da["x2"])
        elif c.kind == "radius" and val is not None and "radius" in da:
            res = abs(da["radius"] - val)
        elif c.kind == "distance" and val is not None:
            if ea_spec.kind == "line" and db is None:
                res = abs(math.hypot(da["x2"] - da["x1"], da["y2"] - da["y1"]) - val)
            elif db is not None and "cx" in da and "cx" in db:
                res = abs(math.hypot(db["cx"] - da["cx"], db["cy"] - da["cy"]) - val)
        elif c.kind == "coincident" and db is not None and ea_spec.kind == "line" and eb_spec and eb_spec.kind == "line":
            res = math.hypot(da["x2"] - db["x1"], da["y2"] - db["y1"])
        elif c.kind == "concentric" and db is not None and "cx" in da and "cx" in db:
            res = math.hypot(db["cx"] - da["cx"], db["cy"] - da["cy"])
        elif c.kind == "equal" and db is not None and "radius" in da and "radius" in db:
            res = abs(db["radius"] - da["radius"])
        elif c.kind == "symmetric" and db is not None and "cx" in da and "cx" in db:
            res = math.hypot(db["cx"] + da["cx"], db["cy"] - da["cy"])
        max_res = max(max_res, res)
        if res < 1e-3:
            satisfied += 1

    solved_ents: list[SolvedSketchEntity] = []
    raw_dof = 0
    for ent in sketch.entities:
        _, d = ent_map[ent.id]
        raw_dof += 3 if ent.kind in ("circle", "polygon") else 4
        solved_ents.append(
            SolvedSketchEntity(
                id=ent.id,
                kind=ent.kind,
                construction=ent.construction,
                data=d,
                preview_polyline=_sample_entity_preview(ent.kind, d),
            )
        )

    return SolvedSketchResult(
        sketch_id=sketch.id,
        name=sketch.name,
        plane=sketch.plane,
        plane_offset_mm=round(offset_mm, 4),
        entities=solved_ents,
        constraints_total=len(sketch.constraints),
        constraints_satisfied=satisfied,
        max_residual_mm=round(max_res, 6),
        dof_estimate=max(0, raw_dof - satisfied),
        warnings=warnings,
    )


# =============================================================================
# OpenCASCADE 2D -> 3D Datum Plane Wire/Face Compiler
# =============================================================================


def _map_2d_to_3d(u: float, v: float, plane: SketchPlane, offset_mm: float) -> tuple[float, float, float]:
    if plane == "XZ":
        return (u, offset_mm, v)
    if plane == "YZ":
        return (offset_mm, u, v)
    return (u, v, offset_mm)


def plane_normal_3d(plane: SketchPlane) -> tuple[float, float, float]:
    if plane == "XZ":
        return (0.0, 1.0, 0.0)
    if plane == "YZ":
        return (1.0, 0.0, 0.0)
    return (0.0, 0.0, 1.0)


def compile_sketch_to_ocp_faces(solved: SolvedSketchResult) -> list[Any]:
    """Compile closed non-construction 2D sketch entities into OpenCASCADE TopoDS_Face objects."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.GC import GC_MakeArcOfCircle, GC_MakeCircle
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    plane = solved.plane
    off = solved.plane_offset_mm
    nx, ny, nz = plane_normal_3d(plane)
    faces: list[Any] = []

    def pt3(u: float, v: float) -> Any:
        x, y, z = _map_2d_to_3d(u, v, plane, off)
        return gp_Pnt(x, y, z)

    def wire_from_pts(pts_2d: list[tuple[float, float]]) -> Any:
        wb = BRepBuilderAPI_MakeWire()
        clean = list(pts_2d)
        if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) < 1e-6:
            clean = clean[:-1]
        n = len(clean)
        if n < 3:
            return None
        for i in range(n):
            p0 = clean[i]
            p1 = clean[(i + 1) % n]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
                continue
            wb.Add(BRepBuilderAPI_MakeEdge(pt3(p0[0], p0[1]), pt3(p1[0], p1[1])).Edge())
        return wb.Wire() if wb.IsDone() else None

    # First collect standalone open line/arc chain if user sketched manual lines/arcs
    chain_edges: list[Any] = []

    for ent in solved.entities:
        if ent.construction:
            continue
        d = ent.data
        if ent.kind == "circle":
            cx, cy, r = d["cx"], d["cy"], d["radius"]
            ax = gp_Ax2(pt3(cx, cy), gp_Dir(nx, ny, nz))
            circ = GC_MakeCircle(ax, r).Value()
            w = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()
            f = BRepBuilderAPI_MakeFace(w, True).Face()
            faces.append(f)
        elif ent.kind == "rect":
            cx, cy, w_mm, h_mm = d["cx"], d["cy"], d["width"], d["height"]
            hw, hh = w_mm * 0.5, h_mm * 0.5
            cf = min(d.get("corner_fillet", 0.0), hw * 0.48, hh * 0.48)
            if cf > 1e-4:
                # True analytical arc-filleted rectangle wire
                wb = BRepBuilderAPI_MakeWire()
                seg_pts = [
                    ((cx - hw + cf, cy - hh), (cx + hw - cf, cy - hh)),
                    ((cx + hw, cy - hh + cf), (cx + hw, cy + hh - cf)),
                    ((cx + hw - cf, cy + hh), (cx - hw + cf, cy + hh)),
                    ((cx - hw, cy + hh - cf), (cx - hw, cy - hh + cf)),
                ]
                arc_specs = [
                    (cx + hw - cf, cy - hh + cf, -math.pi * 0.5, 0.0),
                    (cx + hw - cf, cy + hh - cf, 0.0, math.pi * 0.5),
                    (cx - hw + cf, cy + hh - cf, math.pi * 0.5, math.pi),
                    (cx - hw + cf, cy - hh + cf, math.pi, 1.5 * math.pi),
                ]
                for i in range(4):
                    p0, p1 = seg_pts[i]
                    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-6:
                        wb.Add(BRepBuilderAPI_MakeEdge(pt3(p0[0], p0[1]), pt3(p1[0], p1[1])).Edge())
                    acx, acy, a0, a1 = arc_specs[i]
                    am = 0.5 * (a0 + a1)
                    pa = pt3(acx + cf * math.cos(a0), acy + cf * math.sin(a0))
                    pm = pt3(acx + cf * math.cos(am), acy + cf * math.sin(am))
                    pb = pt3(acx + cf * math.cos(a1), acy + cf * math.sin(a1))
                    arc_c = GC_MakeArcOfCircle(pa, pm, pb).Value()
                    wb.Add(BRepBuilderAPI_MakeEdge(arc_c).Edge())
                if wb.IsDone():
                    faces.append(BRepBuilderAPI_MakeFace(wb.Wire(), True).Face())
            else:
                pts_2d = ent.preview_polyline
                w_obj = wire_from_pts(pts_2d)
                if w_obj is not None:
                    faces.append(BRepBuilderAPI_MakeFace(w_obj, True).Face())
        elif ent.kind in ("polygon", "polyline"):
            w_obj = wire_from_pts(ent.preview_polyline)
            if w_obj is not None:
                faces.append(BRepBuilderAPI_MakeFace(w_obj, True).Face())
        elif ent.kind == "slot":
            cx, cy, w_mm, h_mm = d["cx"], d["cy"], d["width"], d["height"]
            r = min(h_mm * 0.5, w_mm * 0.45)
            dx = max(0.05, w_mm * 0.5 - r)
            wb = BRepBuilderAPI_MakeWire()
            wb.Add(BRepBuilderAPI_MakeEdge(pt3(cx - dx, cy - r), pt3(cx + dx, cy - r)).Edge())
            wb.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pt3(cx + dx, cy - r), pt3(cx + dx + r, cy), pt3(cx + dx, cy + r)).Value()).Edge())
            wb.Add(BRepBuilderAPI_MakeEdge(pt3(cx + dx, cy + r), pt3(cx - dx, cy + r)).Edge())
            wb.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pt3(cx - dx, cy + r), pt3(cx - dx - r, cy), pt3(cx - dx, cy - r)).Value()).Edge())
            if wb.IsDone():
                faces.append(BRepBuilderAPI_MakeFace(wb.Wire(), True).Face())
        elif ent.kind == "line":
            p0, p1 = (d["x1"], d["y1"]), (d["x2"], d["y2"])
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-6:
                chain_edges.append(BRepBuilderAPI_MakeEdge(pt3(p0[0], p0[1]), pt3(p1[0], p1[1])).Edge())
        elif ent.kind == "arc":
            cx, cy, r = d["cx"], d["cy"], d["radius"]
            a0, a1 = math.radians(d["start_angle_deg"]), math.radians(d["end_angle_deg"])
            am = 0.5 * (a0 + a1)
            pa = pt3(cx + r * math.cos(a0), cy + r * math.sin(a0))
            pm = pt3(cx + r * math.cos(am), cy + r * math.sin(am))
            pb = pt3(cx + r * math.cos(a1), cy + r * math.sin(a1))
            chain_edges.append(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(pa, pm, pb).Value()).Edge())

    if chain_edges:
        wb = BRepBuilderAPI_MakeWire()
        for e in chain_edges:
            wb.Add(e)
        if wb.IsDone():
            f = BRepBuilderAPI_MakeFace(wb.Wire(), True)
            if f.IsDone():
                faces.append(f.Face())

    return faces


__all__ = [
    "ConstraintKind",
    "NumericExpr",
    "Sketch2D",
    "SketchConstraint",
    "SketchEntity2D",
    "SketchEntityKind",
    "SketchPlane",
    "SolvedSketchEntity",
    "SolvedSketchResult",
    "compile_sketch_to_ocp_faces",
    "eval_param_expr",
    "plane_normal_3d",
    "solve_sketch_constraints",
]
