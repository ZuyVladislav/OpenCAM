"""Clean-room CNC Turning CAM toolpath generator (facing, roughing, finishing, boring, grooving, threading, drilling)."""

from __future__ import annotations

import math
from typing import Any, Optional

from opencam.models.cldata import (
    CoolantMode,
    CycleDrillData,
    CycleRoughTurnData,
    CycleTapData,
    CycleThreadData,
    MotionType,
    OperationToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.project import OperationSpec, SetupSpec
from opencam.models.tools import CuttingConditions, ToolSpec, compute_cutting_conditions


def _clip_profile_to_z_limit(
    profile: list[tuple[float, float]],
    z_min_limit: float,
) -> list[tuple[float, float]]:
    """Clip a turning profile (sorted descending Z) cleanly at z_min_limit with linear interpolation."""
    if not profile:
        return []
    pts = sorted(profile, key=lambda p: p[1], reverse=True)
    clipped: list[tuple[float, float]] = []
    for i, (r, z) in enumerate(pts):
        if z >= z_min_limit - 1e-6:
            clipped.append((round(r, 3), round(z, 3)))
        else:
            if i > 0 and pts[i - 1][1] > z_min_limit + 1e-6:
                r_prev, z_prev = pts[i - 1]
                t = (z_prev - z_min_limit) / max(z_prev - z, 1e-9)
                r_lim = round(r_prev + t * (r - r_prev), 3)
                clipped.append((r_lim, round(z_min_limit, 3)))
            break
    if not clipped:
        clipped.append((round(pts[0][0], 3), round(max(pts[0][1], z_min_limit), 3)))
    return clipped


def _monotonic_od_profile(profile: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Build strictly monotonic non-decreasing R(z) envelope required by Fanuc/HAAS Type I G71."""
    if len(profile) <= 1:
        return list(profile)
    pts = sorted(profile, key=lambda p: p[1], reverse=True)
    mono: list[tuple[float, float]] = [(round(pts[0][0], 3), round(pts[0][1], 3))]
    max_r = pts[0][0]
    for r, z in pts[1:]:
        r_eff = max(r, max_r)
        max_r = r_eff
        r_rd, z_rd = round(r_eff, 3), round(z, 3)
        if abs(r_rd - mono[-1][0]) > 0.01 or abs(z_rd - mono[-1][1]) > 0.01:
            mono.append((r_rd, z_rd))
    return mono


def analyze_od_profile_monotonicity(profile: list[tuple[float, float]]) -> dict[str, Any]:
    """Detect non-monotonic concave OD pockets requiring G71 Type II or Sinumerik CYCLE95."""
    if len(profile) < 2:
        return {
            "is_monotonic": True,
            "cycle_type": "type1",
            "pocket_count": 0,
            "concave_indices": [],
        }
    pts = sorted(((float(r), float(z)) for r, z in profile), key=lambda p: p[1], reverse=True)
    max_r = pts[0][0]
    concave_indices: list[int] = []
    in_pocket = False
    pocket_count = 0
    for idx in range(1, len(pts)):
        r = pts[idx][0]
        if r < max_r - 1e-3:
            concave_indices.append(idx)
            if not in_pocket:
                pocket_count += 1
                in_pocket = True
        else:
            max_r = max(max_r, r)
            if in_pocket and r >= max_r - 1e-3:
                in_pocket = False
    is_mono = len(concave_indices) == 0
    return {
        "is_monotonic": is_mono,
        "cycle_type": "type1" if is_mono else "type2",
        "pocket_count": pocket_count,
        "concave_indices": concave_indices,
    }


def check_boring_bar_clearance(
    tool: ToolSpec,
    min_bore_diameter_mm: float,
    bore_depth_mm: float,
    *,
    shank_diameter_mm: Optional[float] = None,
    overhang_mm: Optional[float] = None,
    min_radial_clearance_mm: float = 0.75,
    max_ld_ratio: float = 5.0,
    retract_radial_mm: float = 0.5,
) -> dict[str, Any]:
    """Check boring bar shank clearance, radial retract space, and L/D chatter ratio inside a bore."""
    for pname, pval in (
        ("min_bore_diameter_mm", min_bore_diameter_mm),
        ("bore_depth_mm", bore_depth_mm),
        ("min_radial_clearance_mm", min_radial_clearance_mm),
        ("max_ld_ratio", max_ld_ratio),
        ("retract_radial_mm", retract_radial_mm),
    ):
        if pval is None or not math.isfinite(float(pval)):
            raise ValueError(f"Invalid or non-finite {pname} in check_boring_bar_clearance")
    if float(min_bore_diameter_mm) <= 0.0:
        raise ValueError("min_bore_diameter_mm must be > 0")
    if float(bore_depth_mm) < 0.0:
        raise ValueError("bore_depth_mm must be >= 0")
    if float(min_radial_clearance_mm) < 0.0:
        raise ValueError("min_radial_clearance_mm must be >= 0")
    if float(max_ld_ratio) <= 0.0:
        raise ValueError("max_ld_ratio must be > 0")
    if shank_diameter_mm is not None and (not math.isfinite(float(shank_diameter_mm)) or float(shank_diameter_mm) <= 0.0):
        raise ValueError("shank_diameter_mm must be finite and > 0")
    if overhang_mm is not None and (not math.isfinite(float(overhang_mm)) or float(overhang_mm) <= 0.0):
        raise ValueError("overhang_mm must be finite and > 0")

    d_bore = float(min_bore_diameter_mm)
    depth = float(bore_depth_mm)

    raw_shank = shank_diameter_mm
    if raw_shank is None:
        raw_shank = getattr(tool, "shank_diameter", None)
    d_tool = max(2.0, float(tool.diameter or 8.0))
    is_boring_cat = getattr(getattr(tool, "category", None), "value", "") == "boring"
    if raw_shank is None or float(raw_shank) <= 0.0:
        if is_boring_cat:
            # Never fabricate a smaller shank to fit the bore: a D12 boring bar has a 12 mm shank!
            d_shank = d_tool
        else:
            d_shank = d_tool * 0.65
    else:
        # Prevent physically impossible thin-needle shank spoofing (< 0.84 * cutting head D) on boring bars
        # while preserving standard ISO boring holders (e.g. S12 shank with D_min=14 mm cutting head: 12/14 = 0.857).
        d_shank = max(d_tool * 0.84, float(raw_shank)) if is_boring_cat else float(raw_shank)

    if overhang_mm is None or float(overhang_mm) <= 0.0:
        raw_flute = float(getattr(tool, "flute_length", 0.0) or 0.0)
        eff_overhang = max(depth + 5.0, raw_flute)
    else:
        eff_overhang = float(overhang_mm)

    radial_clearance = round((d_bore - d_shank) * 0.5, 3)
    retract_clearance = round(radial_clearance - max(0.0, float(retract_radial_mm)), 3)
    ld_ratio = round(eff_overhang / max(d_shank, 0.1), 2)
    min_required_bore = round(d_shank + 2.0 * float(min_radial_clearance_mm), 3)

    # RE-P0-12: Both effective shank diameter (bounded below by 0.84*d_tool against shank spoofing)
    # and physical bore clearance must pass — e.g. D12 boring bar can NEVER pass a D10 bore even with shank=2, clearance=0.
    collision = d_shank >= d_bore - 0.05 or radial_clearance < 0.0
    insufficient_clearance = (not collision) and (radial_clearance < float(min_radial_clearance_mm))
    retract_collision = (not collision) and (retract_clearance < 0.0)
    chatter_warning = ld_ratio > float(max_ld_ratio) * 0.8
    chatter_critical = ld_ratio > float(max_ld_ratio)

    warnings: list[str] = []
    if collision:
        warnings.append(
            f"BORING_BAR_COLLISION: boring bar shank D{d_shank:.2f} mm (tool D{d_tool:.2f}) "
            f"interferes with bore D{d_bore:.2f} mm."
        )
    elif insufficient_clearance:
        warnings.append(
            f"BORING_BAR_TIGHT_CLEARANCE: radial clearance {radial_clearance:.2f} mm < {min_radial_clearance_mm:.2f} mm "
            f"(min required bore D{min_required_bore:.2f} mm)."
        )
    if retract_collision:
        warnings.append(
            f"BORING_BAR_RETRACT_INTERFERENCE: retract {retract_radial_mm:.2f} mm exceeds clearance {radial_clearance:.2f} mm."
        )
    if chatter_critical:
        warnings.append(
            f"BORING_BAR_EXCESSIVE_LD: L/D={ld_ratio:.2f} > {max_ld_ratio:.2f} "
            f"(overhang {eff_overhang:.1f} mm / shank D{d_shank:.1f} mm)."
        )
    elif chatter_warning:
        warnings.append(
            f"BORING_BAR_CHATTER_RISK: L/D={ld_ratio:.2f} approaches limit {max_ld_ratio:.2f}; "
            "consider carbide shank or reduced depth of cut."
        )

    return {
        "safe": not (collision or insufficient_clearance or retract_collision),
        "collision": collision or retract_collision,
        "insufficient_clearance": insufficient_clearance,
        "chatter_warning": chatter_warning,
        "chatter_critical": chatter_critical,
        "min_bore_diameter_mm": round(d_bore, 3),
        "shank_diameter_mm": round(d_shank, 3),
        "overhang_mm": round(eff_overhang, 3),
        "bore_depth_mm": round(depth, 3),
        "radial_clearance_mm": radial_clearance,
        "retract_clearance_mm": retract_clearance,
        "min_required_bore_mm": min_required_bore,
        "ld_ratio": ld_ratio,
        "warnings": warnings,
    }


def _pt_rz(item: Any) -> tuple[float, float]:
    if isinstance(item, dict):
        return float(item["r"]), float(item["z"])
    return float(item[0]), float(item[1])


def _arc_dir_zx(z0: float, r0: float, z1: float, r1: float, zc: float, rc: float) -> str:
    cross = (z0 - zc) * (r1 - rc) - (r0 - rc) * (z1 - zc)
    return "cw" if cross < 0.0 else "ccw"


def _eval_arc_r_at_z(z_q: float, zc: float, rc: float, arc_r: float, r_ref: float) -> float:
    dz = z_q - zc
    dr = math.sqrt(max(0.0, arc_r * arc_r - dz * dz))
    cand_a = rc + dr
    cand_b = rc - dr
    return cand_a if abs(cand_a - r_ref) <= abs(cand_b - r_ref) else cand_b


def _solve_arc_ik_from_endpoints(
    r0: float,
    z0: float,
    r1: float,
    z1: float,
    arc_r: float,
    is_cw: bool,
    hint_rc: Optional[float] = None,
    hint_zc: Optional[float] = None,
) -> tuple[float, float, float]:
    """Compute exact G18 incremental center (i, k) and effective radius matching (r0, z0) -> (r1, z1).

    In G18 (Z-X turning plane), i = rc - r0 (radial incremental) and k = zc - z0 (axial incremental).
    Uses (hint_rc, hint_zc) when geometrically consistent with both rounded endpoints; otherwise
    solves analytically for the circle center matching arc direction (CW/CCW) and radius.
    """
    if hint_rc is not None and hint_zc is not None:
        d0 = math.hypot(r0 - hint_rc, z0 - hint_zc)
        d1 = math.hypot(r1 - hint_rc, z1 - hint_zc)
        if d0 > 0.01 and d1 > 0.01 and abs(d0 - d1) <= 0.005:
            return (round(hint_rc - r0, 4), round(hint_zc - z0, 4), round(0.5 * (d0 + d1), 4))

    dr = r1 - r0
    dz = z1 - z0
    chord = math.hypot(dr, dz)
    if chord < 1e-6:
        r_eff = max(float(arc_r), 0.01)
        return (0.0, round(r_eff, 4), round(r_eff, 4))

    r_eff = max(float(arc_r), chord * 0.5 + 1e-4)
    h = math.sqrt(max(0.0, r_eff * r_eff - (chord * 0.5) ** 2))
    mr = 0.5 * (r0 + r1)
    mz = 0.5 * (z0 + z1)
    # Unit normal perpendicular to chord (dz, dr) in (z, r) plane
    nz = -dr / chord
    nr = dz / chord

    candidates = [
        (mr + h * nr, mz + h * nz),
        (mr - h * nr, mz - h * nz),
    ]
    target_dir = "cw" if is_cw else "ccw"
    dir_matches = [
        (rc, zc)
        for rc, zc in candidates
        if _arc_dir_zx(z0, r0, z1, r1, zc, rc) == target_dir
    ]
    pool = dir_matches if dir_matches else candidates
    if hint_rc is not None and hint_zc is not None:
        rc, zc = min(pool, key=lambda c: math.hypot(c[0] - hint_rc, c[1] - hint_zc))
    else:
        rc, zc = pool[0]

    return (round(rc - r0, 4), round(zc - z0, 4), round(r_eff, 4))


def _clip_profile_items_to_z_limit(
    profile: list[Any],
    z_min_limit: float,
) -> list[Any]:
    """Clip a mixed [r, z] / arc-dict profile cleanly at z_min_limit while preserving arc segments."""
    if not profile:
        return []
    clipped: list[Any] = []
    for i, item in enumerate(profile):
        r, z = _pt_rz(item)
        if z >= z_min_limit - 1e-6:
            if isinstance(item, dict):
                clipped.append({**item, "r": round(r, 3), "z": round(z, 3)})
            else:
                clipped.append([round(r, 3), round(z, 3)])
        else:
            if i > 0:
                r_prev, z_prev = _pt_rz(profile[i - 1])
                if z_prev > z_min_limit + 1e-6:
                    t = (z_prev - z_min_limit) / max(z_prev - z, 1e-9)
                    r_lin = r_prev + t * (r - r_prev)
                    if (
                        isinstance(item, dict)
                        and item.get("arc") in {"cw", "ccw"}
                        and item.get("arc_r")
                        and item.get("arc_zc") is not None
                        and item.get("arc_rc") is not None
                    ):
                        zc = float(item["arc_zc"])
                        rc = float(item["arc_rc"])
                        arc_r = float(item["arc_r"])
                        r_lim = round(_eval_arc_r_at_z(z_min_limit, zc, rc, arc_r, r_lin), 3)
                        z_lim = round(z_min_limit, 3)
                        arc_dir = _arc_dir_zx(z_prev, r_prev, z_lim, r_lim, zc, rc)
                        clipped.append({**item, "r": r_lim, "z": z_lim, "arc": arc_dir})
                    else:
                        clipped.append([round(r_lin, 3), round(z_min_limit, 3)])
            break
    if not clipped:
        r0, z0 = _pt_rz(profile[0])
        clipped.append([round(r0, 3), round(max(z0, z_min_limit), 3)])
    return clipped


def _filter_no_plunge_profile_items(
    profile: list[Any],
    lead_angle_deg: float = 95.0,
    clearance_angle_deg: float = 5.0,
    max_accessible_drop_deg: Optional[float] = None,
) -> list[Any]:
    """Prevent turning insert back-edge gouging on mixed linear/arc profiles."""
    if len(profile) <= 2:
        return list(profile)
    # Allow finish inserts (e.g. VNMG 35-deg) to follow 45-deg relief groove entries while bridging vertical drops
    drop_limit_deg = max(clearance_angle_deg, 2.0)
    if max_accessible_drop_deg is not None:
        drop_limit_deg = max(drop_limit_deg, max_accessible_drop_deg)
    max_back_slope = math.tan(math.radians(drop_limit_deg))

    first_r, first_z = _pt_rz(profile[0])
    filtered: list[Any] = [[round(first_r, 3), round(first_z, 3)]]
    running_max_r = first_r
    prev_r, prev_z = first_r, first_z
    bridging = False

    for item in profile[1:]:
        r, z = _pt_rz(item)
        dz = abs(prev_z - z)
        is_arc = isinstance(item, dict) and item.get("arc") in {"cw", "ccw"} and bool(item.get("arc_r"))
        if r >= running_max_r - 1e-4:
            filtered.append({**item, "r": round(r, 3), "z": round(z, 3)} if is_arc and not bridging else [round(r, 3), round(z, 3)])
            running_max_r = r
            prev_r, prev_z = r, z
            bridging = False
        elif max_accessible_drop_deg is not None:
            # Check local descent slope from previous kept point
            if r >= prev_r - 1e-4 or (dz > 1e-6 and (prev_r - r) / dz <= max_back_slope + 1e-3):
                # Keep arc only when not distorted by prior bridging
                if is_arc and not bridging:
                    filtered.append({**item, "r": round(r, 3), "z": round(z, 3)})
                else:
                    filtered.append([round(r, 3), round(z, 3)])
                prev_r, prev_z = r, z
                bridging = False
            else:
                clamped_r = max(r, prev_r - dz * math.tan(math.radians(max(clearance_angle_deg, 2.0))))
                filtered.append([round(clamped_r, 3), round(z, 3)])
                prev_r, prev_z = clamped_r, z
                bridging = True
        else:
            clamped_r = max(r, running_max_r - dz * max_back_slope)
            filtered.append([round(clamped_r, 3), round(z, 3)])
            prev_r, prev_z = clamped_r, z
            bridging = True
    return filtered


def _filter_tnrc_micro_segments(
    profile: list[Any],
    min_seg_len: float,
) -> list[Any]:
    """Merge micro-segments shorter than min_seg_len so G41/G42 TNRC never triggers Alarm 367."""
    if len(profile) <= 2 or min_seg_len <= 0.0:
        return list(profile)

    def _rz(item: Any) -> tuple[float, float]:
        if isinstance(item, dict):
            return float(item["r"]), float(item["z"])
        return float(item[0]), float(item[1])

    kept: list[Any] = [profile[0]]
    for item in profile[1:-1]:
        if isinstance(item, dict) and item.get("arc"):
            kept.append(item)
            continue
        r_prev, z_prev = _rz(kept[-1])
        r_cur, z_cur = _rz(item)
        if math.hypot(r_cur - r_prev, z_cur - z_prev) >= min_seg_len:
            kept.append(item)
    kept.append(profile[-1])
    return kept


def _effective_stock_radius(setup: SetupSpec, fallback_r: Optional[float] = None) -> float:
    """Return circumscribed outer radius of stock (for HEX_BAR, corners exceed across-flats S by 2/sqrt(3))."""
    if fallback_r is not None:
        return float(fallback_r)
    base_r = setup.stock.diameter / 2.0
    if setup.stock.kind.value == "hex_bar":
        return round(base_r / math.cos(math.pi / 6.0), 3)
    return round(base_r, 3)


def _filter_no_plunge_profile(
    profile: list[tuple[float, float]],
    lead_angle_deg: float = 95.0,
    clearance_angle_deg: float = 5.0,
) -> list[tuple[float, float]]:
    """Prevent turning insert back-edge gouging by bridging recessed grooves steeper than insert clearance."""
    if len(profile) <= 2:
        return list(profile)
    pts = sorted(profile, key=lambda p: p[1], reverse=True)
    max_back_slope = math.tan(math.radians(max(clearance_angle_deg, 2.0)))
    filtered: list[tuple[float, float]] = [pts[0]]
    running_max_r = pts[0][0]
    for r, z in pts[1:]:
        dz = abs(filtered[-1][1] - z)
        if r >= running_max_r - 1e-4:
            filtered.append((r, z))
            running_max_r = r
        else:
            clamped_r = max(r, filtered[-1][0] - dz * max_back_slope)
            filtered.append((round(clamped_r, 3), z))
    return filtered


def _interp_profile_radius(profile: list[tuple[float, float]], z_query: float) -> float:
    """Evaluate outer radius R(z) on a piecewise-linear profile sorted from high Z (0) to low Z (<0)."""
    if not profile:
        return 0.0
    pts = sorted(profile, key=lambda p: p[1], reverse=True)  # descending Z: 0.0 -> -60.0
    if z_query >= pts[0][1]:
        return pts[0][0]
    if z_query <= pts[-1][1]:
        return pts[-1][0]
    for i in range(len(pts) - 1):
        r0, z0 = pts[i]
        r1, z1 = pts[i + 1]
        if z0 >= z_query >= z1:
            if abs(z0 - z1) < 1e-9:
                return max(r0, r1)
            t = (z0 - z_query) / (z0 - z1)
            return r0 + t * (r1 - r0)
    return pts[-1][0]


def _profile_z_for_radius(
    profile: list[tuple[float, float]],
    target_r: float,
    z_start: float,
    z_min_limit: float,
) -> float:
    """Find the deepest Z >= z_min_limit that a longitudinal cut at radius target_r can travel before hitting profile."""
    pts = sorted(profile, key=lambda p: p[1], reverse=True)
    # Walk from z_start downward along profile segments
    z_stop = z_min_limit
    for i in range(len(pts) - 1):
        r0, z0 = pts[i]
        r1, z1 = pts[i + 1]
        if z0 < z_min_limit and z1 < z_min_limit:
            continue
        if r0 >= target_r - 1e-6:
            return max(z_min_limit, min(z_start, z0))
        if r1 >= target_r - 1e-6:
            if abs(r1 - r0) < 1e-9:
                z_hit = z1
            else:
                frac = (target_r - r0) / (r1 - r0)
                z_hit = z0 + frac * (z1 - z0)
            return max(z_min_limit, min(z_start, z_hit))
    return z_stop


def _turning_header_blocks(
    op: OperationSpec,
    tool: ToolSpec,
    cond: CuttingConditions,
    same_tool_as_prev: bool = False,
) -> list[ToolpathBlock]:
    blocks: list[ToolpathBlock] = [
        ToolpathBlock(motion=MotionType.COMMENT, comment=op.name),
    ]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=False,
                feed_mode=cond.feed_mode,
                comment=tool.comment or tool.name,
            )
        )
    if cond.use_css:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.SPINDLE,
                spindle_mode=SpindleMode.CSS,
                spindle_speed=cond.surface_speed_m_min,
                max_rpm=cond.max_rpm,
                spindle_dir=cond.spindle_dir,
            )
        )
    else:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.SPINDLE,
                spindle_mode=SpindleMode.RPM,
                spindle_speed=float(cond.rpm),
                max_rpm=cond.max_rpm,
                spindle_dir=cond.spindle_dir,
            )
        )
    return blocks


def generate_face_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Multi-pass CNC facing operation down to Z=0.0 with center nose-radius overtravel."""
    params = op.params
    stock_r = _effective_stock_radius(setup, params.get("stock_radius"))
    z_stock = float(params.get("z_start", setup.stock.face_allowance))
    z_target = float(params.get("z_target", 0.0))
    step_z = float(params.get("step_z", 1.2))
    x_clearance = float(params.get("x_clearance", 2.8))
    z_clearance = float(params.get("z_clearance", 3.1))
    overtravel_r = -max(0.24, tool.nose_radius * 0.6)
    max_rpm = int(params.get("max_rpm", 3000))
    is_interrupted = setup.stock.kind.value == "hex_bar"

    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        stock_r * 2.0,
        max_rpm=max_rpm,
        vc_override=round(tool.default_vc * 0.85, 1) if is_interrupted else None,
        feed_override=round(tool.default_feed * 0.88, 3) if is_interrupted else None,
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    x_safe = round(stock_r + x_clearance, 3)
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=x_safe, z=round(z_clearance, 3)))

    # Determine facing Z passes
    z_levels: list[float] = []
    if z_stock <= z_target + 1e-4:
        z_levels = [z_target]
    else:
        cur = z_stock
        while cur - step_z > z_target + 0.05:
            cur = round(cur - step_z, 3)
            z_levels.append(cur)
        z_levels.append(round(z_target, 3))

    first = True
    for zl in z_levels:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=zl))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(overtravel_r, 3),
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, z=round(zl + 2.8, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_clearance, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=x_safe))
        first = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def _sample_g18_arc_rz(
    r0: float,
    z0: float,
    r1: float,
    z1: float,
    arc_r: float,
    is_cw: bool,
    hint_rc: Optional[float] = None,
    hint_zc: Optional[float] = None,
    max_step_mm: float = 0.35,
) -> list[tuple[float, float]]:
    """Sample intermediate (r, z) points (excluding start, including end) along a G18 turning arc."""
    i_off, k_off, r_eff = _solve_arc_ik_from_endpoints(
        r0, z0, r1, z1, arc_r, is_cw=is_cw, hint_rc=hint_rc, hint_zc=hint_zc
    )
    rc = r0 + i_off
    zc = z0 + k_off
    if r_eff <= 1e-4:
        return [(round(r1, 3), round(z1, 3))]
    a0 = math.atan2(r0 - rc, z0 - zc)
    a1 = math.atan2(r1 - rc, z1 - zc)
    da = a1 - a0
    if is_cw:
        while da > 1e-6:
            da -= 2.0 * math.pi
        if da < -math.pi - 1e-3:
            da += 2.0 * math.pi
    else:
        while da < -1e-6:
            da += 2.0 * math.pi
        if da > math.pi + 1e-3:
            da -= 2.0 * math.pi
    arc_len = abs(da) * r_eff
    n_seg = max(2, min(48, int(math.ceil(max(arc_len / max(max_step_mm, 0.1), abs(da) / math.radians(6.0))))))
    pts: list[tuple[float, float]] = []
    for k in range(1, n_seg):
        ang = a0 + da * (k / n_seg)
        pts.append((round(rc + r_eff * math.sin(ang), 3), round(zc + r_eff * math.cos(ang), 3)))
    pts.append((round(r1, 3), round(z1, 3)))
    return pts


def _expand_raw_profile_arcs_to_rz(
    raw_profile: list[Any],
    max_step_mm: float = 0.35,
) -> list[tuple[float, float]]:
    """Expand mixed turning profile items (including G02/G03 convex/concave arcs) into dense (r, z) polyline."""
    if not raw_profile:
        return []
    out: list[tuple[float, float]] = [_pt_rz(raw_profile[0])]
    for item in raw_profile[1:]:
        r1, z1 = _pt_rz(item)
        if isinstance(item, dict) and item.get("arc") in {"cw", "ccw"} and item.get("arc_r"):
            r0, z0 = out[-1]
            arc_pts = _sample_g18_arc_rz(
                r0,
                z0,
                r1,
                z1,
                float(item["arc_r"]),
                is_cw=(item["arc"] == "cw"),
                hint_rc=float(item["arc_rc"]) if item.get("arc_rc") is not None else None,
                hint_zc=float(item["arc_zc"]) if item.get("arc_zc") is not None else None,
                max_step_mm=max_step_mm,
            )
            out.extend(arc_pts)
        else:
            out.append((r1, z1))
    return out


def _guard_turning_profile_against_mesh(
    items: list[Any],
    setup: SetupSpec,
    mesh: Any,
    z_min_limit: float,
    *,
    as_items: bool = False,
) -> list[Any]:
    """Ensure OD turning profile never gouges non-analytic/curved 3D CAD surfaces (e.g. spheres/toroids/B-splines).

    Transforms `mesh` into setup-local lathe coordinates and compares every profile segment against the exact
    triangle-edge radial envelope R_mesh(z). Clean segments (including G02/G03 arcs) stay untouched; any segment
    passing > 0.03 mm inside the actual 3D part is subdivided and lifted strictly onto the outer 3D envelope.
    """
    if mesh is None or not items or len(items) < 2:
        return items
    try:
        import numpy as np

        verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3).copy()
        faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
        if len(verts) == 0 or len(faces) == 0:
            return items
    except Exception:
        return items

    z_min_v = float(np.min(verts[:, 2]))
    z_max_v = float(np.max(verts[:, 2]))
    orig_z = float(setup.wcs.origin_z)
    if setup.wcs.flipped:
        ref_z = orig_z if (abs(orig_z) > 1e-6 or z_max_v <= 1e-3) else float(setup.wcs.part_z_length)
        verts[:, 2] -= ref_z
    elif z_max_v <= 1e-3 and z_min_v < -1e-3 and abs(orig_z) <= 1e-6:
        verts[:, 2] -= z_max_v
    else:
        verts[:, 0] = -verts[:, 0]
        verts[:, 2] = orig_z - verts[:, 2]

    vz = verts[:, 2]
    vr = np.hypot(verts[:, 0], verts[:, 1])
    z_part_min = float(np.min(vz))
    z_part_max = float(np.max(vz))

    # Build sorted unique triangle edge intervals (eza <= ezb) for exact plane-Z slicing
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e_lo = np.minimum(edges[:, 0], edges[:, 1])
    e_hi = np.maximum(edges[:, 0], edges[:, 1])
    _, uniq_idx = np.unique(e_lo * len(verts) + e_hi, return_index=True)
    edges = edges[uniq_idx]
    za_raw = vz[edges[:, 0]]
    zb_raw = vz[edges[:, 1]]
    ra_raw = vr[edges[:, 0]]
    rb_raw = vr[edges[:, 1]]
    swap = za_raw > zb_raw
    eza = np.where(swap, zb_raw, za_raw)
    ezb = np.where(swap, za_raw, zb_raw)
    era = np.where(swap, rb_raw, ra_raw)
    erb = np.where(swap, ra_raw, rb_raw)

    def _slice_max_r(zq: float) -> float:
        m = (eza <= zq + 1e-6) & (ezb >= zq - 1e-6)
        if not np.any(m):
            return 0.0
        dz_m = ezb[m] - eza[m]
        flat = dz_m <= 1e-9
        r_i = np.where(
            flat,
            np.maximum(era[m], erb[m]),
            era[m] + np.clip((zq - eza[m]) / np.where(flat, 1.0, dz_m), 0.0, 1.0) * (erb[m] - era[m]),
        )
        return float(np.max(r_i))

    def _safe_mesh_r(zq: float) -> float:
        if zq <= z_part_min + 0.08 or zq >= z_part_max - 0.08:
            return 0.0
        # Minimum across [zq - 0.08, zq, zq + 0.08] preserves crisp vertical shoulders without false inflation
        return min(_slice_max_r(zq - 0.08), _slice_max_r(zq), _slice_max_r(zq + 0.08))

    def _mk_pt(r_val: float, z_val: float) -> Any:
        return [round(r_val, 3), round(z_val, 3)] if as_items else (round(r_val, 3), round(z_val, 3))

    r_first, z_first = _pt_rz(items[0])
    rm0 = _safe_mesh_r(z_first)
    if rm0 > r_first + 0.03:
        out: list[Any] = [_mk_pt(rm0 + 0.02, z_first)]
        prev_r, prev_z = round(rm0 + 0.02, 3), z_first
    else:
        out = [items[0]]
        prev_r, prev_z = r_first, z_first

    for item in items[1:]:
        r1, z1 = _pt_rz(item)
        if as_items and isinstance(item, dict) and item.get("arc") in {"cw", "ccw"} and item.get("arc_r"):
            arc_pts = _sample_g18_arc_rz(
                prev_r,
                prev_z,
                r1,
                z1,
                float(item["arc_r"]),
                is_cw=(item["arc"] == "cw"),
                hint_rc=float(item["arc_rc"]) if item.get("arc_rc") is not None else None,
                hint_zc=float(item["arc_zc"]) if item.get("arc_zc") is not None else None,
                max_step_mm=0.4,
            )
            arc_gouges = any(_safe_mesh_r(pz) > pr + 0.035 for pr, pz in arc_pts)
            if not arc_gouges:
                out.append(item)
                prev_r, prev_z = r1, z1
                continue
            for pr, pz in arc_pts:
                rm = _safe_mesh_r(pz)
                r_safe = max(pr, rm + 0.02) if rm > pr + 0.03 else pr
                out.append(_mk_pt(r_safe, pz))
            prev_r, prev_z = _pt_rz(out[-1])
            continue

        dz = z1 - prev_z
        if abs(dz) <= 1e-4:
            rm = _safe_mesh_r(z1)
            if rm > min(prev_r, r1) + 0.03:
                r1_safe = max(r1, rm + 0.02)
                if rm > prev_r + 0.03:
                    out[-1] = _mk_pt(max(prev_r, rm + 0.02), prev_z)
                out.append(_mk_pt(r1_safe, z1))
                prev_r, prev_z = round(r1_safe, 3), z1
            else:
                out.append(item)
                prev_r, prev_z = r1, z1
            continue

        n_s = max(2, min(96, int(math.ceil(abs(dz) / 0.15))))
        samples: list[tuple[float, float, float]] = []
        any_gouge = False
        for k in range(1, n_s + 1):
            frac = k / n_s
            zq = prev_z + frac * dz
            rq = prev_r + frac * (r1 - prev_r)
            rm = _safe_mesh_r(zq)
            if rm > rq + 0.03:
                any_gouge = True
            samples.append((rq, zq, rm))
        if not any_gouge:
            out.append(item)
            prev_r, prev_z = r1, z1
        else:
            sub_pts: list[tuple[float, float]] = [(prev_r, prev_z)]
            for rq, zq, rm in samples:
                r_safe = max(rq, rm + 0.02) if rm > rq + 0.03 else rq
                sub_pts.append((round(r_safe, 3), round(zq, 3)))
            # Safe L-step bridge on steep convex lifts/drops so diagonal chords never clip curved bosses
            refined_sub: list[tuple[float, float]] = [sub_pts[0]]
            for a_pt, b_pt in zip(sub_pts, sub_pts[1:]):
                if abs(b_pt[0] - a_pt[0]) > 0.18 and abs(b_pt[1] - a_pt[1]) > 0.015:
                    zm = 0.5 * (a_pt[1] + b_pt[1])
                    rm_mid = _safe_mesh_r(zm)
                    r_lin = 0.5 * (a_pt[0] + b_pt[0])
                    if rm_mid > r_lin + 0.02:
                        r_hi = round(max(a_pt[0], b_pt[0], rm_mid + 0.02), 3)
                        if b_pt[0] >= a_pt[0]:
                            refined_sub.append((r_hi, a_pt[1]))
                        else:
                            refined_sub.append((r_hi, b_pt[1]))
                refined_sub.append(b_pt)
            for rp, zp in refined_sub[1:]:
                out.append(_mk_pt(rp, zp))
            prev_r, prev_z = _pt_rz(out[-1])

    return out


def generate_od_rough_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
    mesh: Any = None,
) -> OperationToolpath:
    """OD longitudinal rough turning: either explicit step-down passes or canned G71 cycle."""
    params = op.params
    stock_r = _effective_stock_radius(setup, params.get("stock_radius"))
    raw_profile: list[Any] = params.get("profile", [])
    profile = _expand_raw_profile_arcs_to_rz(raw_profile, max_step_mm=0.35)
    if not profile:
        # Fallback simple step profile
        profile = [(13.5, 0.0), (13.5, -19.0), (18.5, -19.0), (18.5, -27.0)]

    ap = float(params.get("depth_of_cut", 1.0))
    allow_r = float(params.get("allowance_x", 0.3))
    allow_z = float(params.get("allowance_z", 0.15))
    z_start = float(params.get("z_start", 1.0))
    z_min_limit = float(params.get("z_min_limit", min(p[1] for p in profile)))
    retract = float(params.get("retract", 0.6))
    use_g71 = bool(params.get("use_g71", False))
    max_rpm = int(params.get("max_rpm", 3000))
    is_interrupted = setup.stock.kind.value == "hex_bar"

    # Clip strictly to z_min_limit first so grooves/back shoulders beyond limit never leak into roughing
    clipped_profile = _clip_profile_to_z_limit(profile, z_min_limit)
    if mesh is not None:
        clipped_profile = _guard_turning_profile_against_mesh(
            clipped_profile, setup, mesh, z_min_limit, as_items=False
        )
    no_plunge = bool(params.get("no_plunge", True))
    base_profile = (
        _filter_no_plunge_profile(clipped_profile, tool.lead_angle_deg, tool.clearance_angle_deg)
        if no_plunge
        else clipped_profile
    )
    offset_profile = [(round(r + allow_r, 3), round(min(0.3, z + allow_z), 3)) for r, z in base_profile]
    min_r = min(p[0] for p in offset_profile)

    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        stock_r * 2.0,
        max_rpm=max_rpm,
        ap_mm=ap,
        vc_override=round(tool.default_vc * 0.85, 1) if is_interrupted else None,
        feed_override=round(tool.default_feed * 0.88, 3) if is_interrupted else None,
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    if use_g71:
        allow_concave = bool(params.get("allow_concave_pockets", False) or params.get("g71_type") == "type2")
        mono_info = analyze_od_profile_monotonicity(base_profile)
        if allow_concave and not mono_info["is_monotonic"]:
            # Type II G71 / Sinumerik CYCLE95 preserves concave pockets while _filter_no_plunge_profile guards undercuts
            dedup: list[tuple[float, float]] = []
            for r, z in sorted(base_profile, key=lambda p: p[1], reverse=True):
                r_rd, z_rd = round(r, 3), round(z, 3)
                if not dedup or abs(r_rd - dedup[-1][0]) > 1e-3 or abs(z_rd - dedup[-1][1]) > 1e-3:
                    dedup.append((r_rd, z_rd))
            g71_profile = dedup
            cycle_type = "type2"
            has_pocket = True
            pocket_count = int(mono_info["pocket_count"])
        else:
            # Type I G71 requires a strictly monotonic non-decreasing R(z) profile clipped to z_min_limit
            g71_profile = _monotonic_od_profile(base_profile)
            cycle_type = "type1"
            has_pocket = False
            pocket_count = 0
        if len(g71_profile) == 1:
            g71_profile = [g71_profile[0], (g71_profile[0][0], round(g71_profile[0][1] - 0.1, 3))]
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=round(stock_r + 1.0, 3),
                z=round(z_start, 3),
                coolant=CoolantMode.FLOOD,
            )
        )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.ROUGH_CYCLE,
                rough_cycle=CycleRoughTurnData(
                    depth_of_cut=ap,
                    retract=retract,
                    allowance_x=allow_r * 2.0,
                    allowance_z=allow_z,
                    feed=cond.feed_per_rev,
                    cycle_type=cycle_type,
                    has_undercut_pocket=has_pocket,
                    pocket_count=pocket_count,
                    profile_points=g71_profile,
                ),
            )
        )
    else:
        cur_r = stock_r
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=round(stock_r + 0.5, 3),
                z=round(z_start, 3),
            )
        )
        first = True
        while cur_r > min_r + 0.05:
            next_r = max(min_r, round(cur_r - ap, 3))
            z_hit = _profile_z_for_radius(offset_profile, next_r, z_start, z_min_limit)
            if z_hit < z_start - 0.1:
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=next_r))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        z=round(z_hit, 3),
                        feed=cond.feed_per_rev if first else None,
                        coolant=CoolantMode.FLOOD if first else None,
                    )
                )
                # Step out to previous pass radius + 45deg relief retract
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(cur_r, 3)))
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.LINEAR,
                        x=round(cur_r + retract * 0.5, 3),
                        z=round(z_hit + retract * 0.5, 3),
                    )
                )
                blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_start, 3)))
                first = False
            cur_r = next_r

        # Semi-finish contouring pass along offset profile
        p0 = offset_profile[0]
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(max(0.0, p0[0] - 0.5), 3), z=round(z_start, 3)))
        for idx, (pr, pz) in enumerate(offset_profile):
            if pz < z_min_limit - 0.01:
                pz = z_min_limit
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.LINEAR,
                    x=round(pr, 3),
                    z=round(pz, 3),
                    feed=cond.feed_per_rev if (first and idx == 0) else None,
                    coolant=CoolantMode.FLOOD if (first and idx == 0) else None,
                )
            )
        # Clear out radially
        last_r, last_z = offset_profile[-1]
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(max(last_r, stock_r) + 0.5, 3),
                z=round(max(last_z, z_min_limit), 3),
            )
        )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_od_finish_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
    mesh: Any = None,
) -> OperationToolpath:
    """OD finish contour turning supporting linear chamfers and G02/G03 fillet arcs."""
    params = op.params
    raw_profile: list[Any] = params.get("profile", [])
    if not raw_profile:
        raw_profile = [[9.0, 0.0], [11.8, 0.0], [13.5, -1.7], [13.5, -19.0], [18.5, -19.0]]
    z_min_limit = float(params.get("z_min_limit", -1000.0))
    use_tnrc = bool(params.get("use_tnrc", False))
    no_plunge = bool(params.get("no_plunge", True))
    max_rpm = int(params.get("max_rpm", 3000))
    stock_r = _effective_stock_radius(setup)

    raw_profile = _clip_profile_items_to_z_limit(raw_profile, z_min_limit)
    if no_plunge:
        # Finish turning inserts (35-deg VNMG etc.) cleanly machine 45-deg relief entries while bridging steeper drops
        max_drop_deg = 46.0 if tool.category.value == "turning_finish" else None
        raw_profile = _filter_no_plunge_profile_items(
            raw_profile, tool.lead_angle_deg, tool.clearance_angle_deg, max_accessible_drop_deg=max_drop_deg
        )
    if mesh is not None:
        raw_profile = _guard_turning_profile_against_mesh(
            raw_profile, setup, mesh, z_min_limit, as_items=True
        )

    if use_tnrc:
        # Convert fillets smaller than insert nose radius to linear moves to prevent TNRC Alarm 367
        sanitized: list[Any] = []
        for item in raw_profile:
            if isinstance(item, dict) and item.get("arc") in {"cw", "ccw"} and item.get("arc_r"):
                if float(item["arc_r"]) <= tool.nose_radius + 0.01:
                    sanitized.append([round(float(item["r"]), 3), round(float(item["z"]), 3)])
                    continue
            sanitized.append(item)
        # Remove micro-segments shorter than 2*Re to prevent HAAS/Fanuc Alarm 367 (TNRC interference)
        raw_profile = _filter_tnrc_micro_segments(sanitized, max(0.85, tool.nose_radius * 2.1))

    feed_ovr = params.get("feed_override")
    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        stock_r * 2.0,
        max_rpm=max_rpm,
        feed_override=float(feed_ovr) if feed_ovr is not None else None,
        ap_mm=0.35,
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    first_pt = raw_profile[0]
    r0 = float(first_pt["r"]) if isinstance(first_pt, dict) else float(first_pt[0])
    z0 = float(first_pt["z"]) if isinstance(first_pt, dict) else float(first_pt[1])
    face_start_r = float(params.get("face_start_radius", max(0.0, r0 - 1.8)))
    if z0 >= -0.05 and face_start_r < r0 - 0.4:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=round(max(0.0, face_start_r), 3),
                z=round(z0 + 2.0, 3),
            )
        )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(max(0.0, face_start_r), 3),
                z=round(z0, 3),
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD,
                comp_mode="right" if use_tnrc else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(r0, 3), z=round(z0, 3)))
    else:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.RAPID,
                x=round(max(0.0, r0 - 1.5), 3),
                z=round(z0 + 2.0, 3),
            )
        )
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(r0, 3),
                z=round(z0, 3),
                feed=cond.feed_per_rev,
                coolant=CoolantMode.FLOOD,
                comp_mode="right" if use_tnrc else None,
            )
        )

    last_r, last_z = r0, z0
    for item in raw_profile[1:]:
        if isinstance(item, dict):
            pr = float(item["r"])
            pz = max(float(item["z"]), z_min_limit)
            arc = item.get("arc")
            arc_r = item.get("arc_r")
            if arc in {"cw", "ccw"} and arc_r:
                r0_rd = round(last_r, 3)
                z0_rd = round(last_z, 3)
                r1_rd = round(pr, 3)
                z1_rd = round(pz, 3)
                hint_rc = float(item["arc_rc"]) if item.get("arc_rc") is not None else None
                hint_zc = float(item["arc_zc"]) if item.get("arc_zc") is not None else None
                i_val, k_val, r_eff = _solve_arc_ik_from_endpoints(
                    r0_rd,
                    z0_rd,
                    r1_rd,
                    z1_rd,
                    float(arc_r),
                    is_cw=(arc == "cw"),
                    hint_rc=hint_rc,
                    hint_zc=hint_zc,
                )
                blocks.append(
                    ToolpathBlock(
                        motion=MotionType.ARC_CW if arc == "cw" else MotionType.ARC_CCW,
                        x=r1_rd,
                        z=z1_rd,
                        r=round(r_eff, 3),
                        i=round(i_val, 3),
                        k=round(k_val, 3),
                    )
                )
            else:
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(pr, 3), z=round(pz, 3)))
        else:
            pr = float(item[0])
            pz = max(float(item[1]), z_min_limit)
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(pr, 3), z=round(pz, 3)))
        last_r, last_z = pr, pz

    # Safe radial lead-out strictly away from shoulder/chuck (+X, +0.5mm in +Z; NEVER deeper in -Z!)
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(max(last_r, stock_r) + 2.0, 3),
            z=round(last_z + 0.5, 3),
            comp_mode="off" if use_tnrc else None,
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_id_bore_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Internal boring rough + finish operation (cylindrical, tapered bores, and micro-chamfers)."""
    params = op.params

    # Always run physical boring-bar clearance audit BEFORE any early branch (including chamfer_only);
    # caller flags can NEVER silently emit a physically colliding boring bar without BORING_BAR_COLLISION.
    def _bore_bool(raw_v: Any, default: bool) -> bool:
        if raw_v is None:
            return default
        if isinstance(raw_v, bool):
            return raw_v
        if isinstance(raw_v, str):
            low = raw_v.strip().lower()
            if low in {"false", "0", "no", "off", "f", "n", ""}:
                return False
            if low in {"true", "1", "yes", "on", "t", "y"}:
                return True
        raise ValueError(f"Expected boolean flag in ID boring operation params, got {raw_v!r}")

    chamfer_only = _bore_bool(params.get("chamfer_only"), False)
    z_start = float(params.get("z_start", 0.0))
    if chamfer_only:
        r_out = float(params.get("outer_diameter", 18.4)) / 2.0
        r_in = float(params.get("inner_diameter", 18.0)) / 2.0
        z_end = float(params.get("z_end", -0.2))
        pilot_d_cand = float(params.get("pilot_diameter", r_in * 2.0))
        min_bore_d = min(pilot_d_cand, r_in * 2.0)
        bore_depth = abs(z_start - z_end)
    else:
        pilot_r = float(params.get("pilot_diameter", 10.0)) / 2.0
        target_r = float(params.get("target_diameter", 18.0)) / 2.0
        z_end = float(params.get("z_end", -15.5))
        cone_bottom_r = float(params.get("cone_bottom_diameter", target_r * 2.0)) / 2.0
        cone_z_end = float(params.get("cone_z_end", z_end))
        ap = float(params.get("depth_of_cut", 1.0))
        min_bore_d = min(pilot_r * 2.0, target_r * 2.0, cone_bottom_r * 2.0)
        bore_depth = abs(max(z_start - z_end, z_start - cone_z_end))

    bore_warnings: list[str] = []
    raw_user_shank = params.get("boring_bar_shank_diameter_mm")
    eff_shank_param = (
        max(float(tool.diameter or 0.0), float(raw_user_shank))
        if raw_user_shank is not None
        else max(2.0, float(tool.diameter or 8.0))
    )
    eff_min_rad_clr = max(0.5, float(params.get("min_radial_clearance_mm", 0.75)))
    bb_rep = check_boring_bar_clearance(
        tool,
        min_bore_diameter_mm=min_bore_d,
        bore_depth_mm=bore_depth,
        shank_diameter_mm=eff_shank_param,
        overhang_mm=params.get("boring_bar_overhang_mm"),
        min_radial_clearance_mm=eff_min_rad_clr,
        max_ld_ratio=float(params.get("max_ld_ratio", 5.0)),
        retract_radial_mm=0.5,
    )
    has_critical_bore_violation = bool(
        bb_rep["collision"]
        or bb_rep["insufficient_clearance"]
        or float(bb_rep.get("retract_clearance_mm", 0.0)) < 0.0
    )
    chk_enabled = _bore_bool(params.get("check_boring_bar_clearance"), True)
    strict_enabled = _bore_bool(params.get("strict_boring_clearance"), True)
    if chk_enabled:
        bore_warnings.extend(bb_rep["warnings"])
    elif has_critical_bore_violation:
        bore_warnings.extend(bb_rep["warnings"])
        if not any("BORING_BAR_COLLISION" in w.upper() for w in bore_warnings):
            bore_warnings.append(
                f"BORING_BAR_COLLISION: shank D{bb_rep['shank_diameter_mm']:.2f} mm cannot safely clear "
                f"bore D{min_bore_d:.2f} mm (draft-only; check_boring_bar_clearance=False override)."
            )
    if has_critical_bore_violation and not any("BORING_BAR_COLLISION" in w.upper() for w in bore_warnings):
        bore_warnings.append(
            f"BORING_BAR_COLLISION: shank D{bb_rep['shank_diameter_mm']:.2f} mm has insufficient clearance "
            f"in bore D{min_bore_d:.2f} mm (min_radial={bb_rep['radial_clearance_mm']:.2f} mm, "
            f"retract={bb_rep['retract_clearance_mm']:.2f} mm)."
        )
    if strict_enabled and has_critical_bore_violation:
        raise ValueError(
            "; ".join(bore_warnings)
            or f"BORING_BAR_COLLISION: tool D{tool.diameter:.2f} cannot clear bore D{min_bore_d:.2f} mm"
        )

    if chamfer_only:
        z_front = z_start
        max_rpm = int(params.get("max_rpm", 3000))
        r_clear = round(max(0.4, r_in - 0.5), 3)
        cond = op.cutting or compute_cutting_conditions(
            tool, setup.stock.material, max(r_out * 2.0, 5.0), max_rpm=max_rpm, ap_mm=max(0.2, abs(r_out - r_in))
        )
        blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)
        # Keep all G00 moves strictly clear of the front face (Z >= z_front + 3.0)
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(r_out + 0.5, 3), z=round(z_front + 3.0, 3)))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(r_out, 3),
                z=round(z_front + 0.3, 3),
                feed=round(cond.feed_per_rev * 0.65, 3),
                coolant=CoolantMode.FLOOD,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(r_out, 3), z=round(z_front, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(r_in, 3), z=round(z_end, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=r_clear, z=round(z_end, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=r_clear, z=round(z_front + 1.5, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_clear, z=round(z_front + 3.0, 3)))

        tp = OperationToolpath(
            operation_id=op.id,
            operation_name=op.name,
            operation_kind=op.kind.value,
            tool_id=tool.id,
            tool_number=tool.number,
            tool_offset=tool.offset,
            tool_comment=tool.comment or tool.name,
            blocks=blocks,
            warnings=bore_warnings,
        )
        tp.recompute_metrics()
        return tp

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, target_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(pilot_r, 3), z=round(z_start + 3.0, 3)))

    cur_r = pilot_r
    first = True
    while cur_r < target_r - 0.15:
        next_r = min(target_r - 0.15, round(cur_r + ap, 3))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=next_r))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                z=round(z_end, 3),
                feed=cond.feed_per_rev if first else None,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(max(pilot_r, next_r - 0.6), 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_start + 2.0, 3)))
        first = False
        cur_r = next_r

    # Final ID finish pass including optional internal cone
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=round(target_r, 3), z=round(z_start + 2.0, 3)))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(target_r, 3),
            z=round(z_end, 3),
            feed=round(cond.feed_per_rev * 0.75, 3),
            coolant=CoolantMode.FLOOD if first else None,
        )
    )
    if abs(cone_z_end - z_end) > 0.1:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(cone_bottom_r, 3),
                z=round(cone_z_end, 3),
            )
        )
    blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(max(0.5, cone_bottom_r - 0.5), 3)))
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=round(z_start + 3.0, 3)))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
        warnings=bore_warnings,
    )
    tp.recompute_metrics()
    return tp


def generate_od_groove_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Multi-plunge OD grooving with stepover and wall cleanup."""
    params = op.params
    z_start = float(params.get("z_start", -15.8))
    z_end = float(params.get("z_end", -19.0))
    wall_z_hi = float(params.get("wall_z_hi", max(z_start, z_end)))
    wall_z_lo = float(params.get("wall_z_lo", min(z_start, z_end)))
    outer_r = float(params.get("outer_diameter", 27.0)) / 2.0
    bottom_r = float(params.get("bottom_diameter", 24.8)) / 2.0
    stock_r = _effective_stock_radius(setup, params.get("stock_radius"))
    ins_w = max(tool.width, 0.5)
    step_z = float(params.get("step_z", round(ins_w * 0.82, 3)))
    max_rpm = int(params.get("max_rpm", 3000))

    cond = op.cutting or compute_cutting_conditions(
        tool, setup.stock.material, outer_r * 2.0, max_rpm=max_rpm
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    # Bottom flat span vs full shoulder-to-shoulder span (including fillets/tapered walls)
    z_hi = max(z_start, z_end)
    z_lo = min(z_start, z_end)
    eff_hi = max(z_hi, wall_z_hi)
    eff_lo = min(z_lo, wall_z_lo)
    full_w = eff_hi - eff_lo
    safe_r = round(max(stock_r, outer_r) + 1.2, 3)

    # Tool reference at left edge of insert: right edge sits at zp + ins_w.
    # Ensure right edge never exceeds eff_hi (prevents gouging adjacent thread/shoulder)
    if full_w >= ins_w + 0.05:
        z_first = round(min(z_hi, eff_hi) - ins_w, 3)
        z_last = round(max(eff_lo, z_lo), 3)
        # If bottom flat itself is narrower than ins_w but full_w accommodates it, center cleanly inside [eff_lo, eff_hi]
        if z_first < z_last:
            z_mid = round(0.5 * (eff_hi + eff_lo) - 0.5 * ins_w, 3)
            plunges = [max(eff_lo, min(eff_hi - ins_w, z_mid))]
        else:
            plunges = [z_first]
            cur_z = z_first
            while cur_z - step_z > z_last + 0.05:
                cur_z = round(cur_z - step_z, 3)
                plunges.append(cur_z)
            if abs(plunges[-1] - z_last) > 0.05:
                plunges.append(z_last)
    else:
        # Narrow groove: single centered plunge without overcutting either wall
        z_center = round(0.5 * (eff_hi + eff_lo) - 0.5 * ins_w, 3)
        plunges = [z_center]

    first = True
    for zp in plunges:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r, z=zp))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=round(bottom_r, 3),
                feed=cond.feed_per_rev if first else None,
                coolant=CoolantMode.FLOOD if first else None,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(bottom_r + 0.3, 3), z=round(zp + 0.2, 3)))
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r))
        first = False

    # Tapered wall / chamfer cleanup pass when groove walls slope outward (e.g. 60-deg tail groove)
    has_hi_taper = (eff_hi - z_hi) > 0.25
    has_lo_taper = (z_lo - eff_lo) > 0.25
    if (has_hi_taper or has_lo_taper) and full_w >= ins_w + 0.2:
        # Right/front wall taper (leading edge of insert at eff_hi - ins_w -> z_hi - ins_w)
        if has_hi_taper:
            dz_hi = eff_hi - z_hi
            r_chamf_hi = max(bottom_r, round(outer_r - dz_hi, 3))
            z_hi_end = round(max(eff_lo, z_hi - ins_w), 3)
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r, z=round(eff_hi - ins_w, 3)))
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(outer_r + 0.2, 3), z=round(eff_hi - ins_w, 3)))
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(r_chamf_hi, 3), z=z_hi_end))
            if r_chamf_hi > bottom_r + 0.05:
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(bottom_r, 3), z=z_hi_end))
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(bottom_r, 3), z=round(z_lo, 3)))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r))
        # Left/back wall taper (left edge of insert at eff_lo -> z_lo)
        if has_lo_taper:
            dz_lo = z_lo - eff_lo
            r_chamf_lo = max(bottom_r, round(outer_r - dz_lo, 3))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r, z=round(eff_lo, 3)))
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(outer_r + 0.2, 3), z=round(eff_lo, 3)))
            blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(r_chamf_lo, 3), z=round(z_lo, 3)))
            if r_chamf_lo > bottom_r + 0.05:
                blocks.append(ToolpathBlock(motion=MotionType.LINEAR, x=round(bottom_r, 3), z=round(z_lo, 3)))
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=safe_r))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def gost_24705_metric_thread_geometry(
    major_diameter_mm: float,
    pitch_mm: float,
    *,
    is_internal: bool = False,
) -> dict[str, float]:
    """Exact GOST 24705-2004 / ISO 68-1 60-deg metric thread basic profile dimensions.

    - Fundamental triangle height: H = (sqrt(3)/2) * P = 0.8660254038 * P
    - Pitch diameter: d2 = d - 3/4 * H = d - 0.6495190528 * P
    - Basic minor diameter (nut D1): D1 = d - 5/4 * H = d - 1.0825317547 * P (H1 = 0.5412658774 * P)
    - External thread root diameter (bolt d3): d3 = d - 17/12 * H = d - 1.2268693220 * P (h3 = 0.6134346610 * P)
    """
    d = float(major_diameter_mm)
    p = max(float(pitch_mm), 0.1)
    h_tri = 0.5 * math.sqrt(3.0) * p
    d2 = d - 0.75 * h_tri
    d1 = d - 1.25 * h_tri
    h1 = 0.625 * h_tri
    d3 = d - (17.0 / 12.0) * h_tri
    h3 = (17.0 / 24.0) * h_tri
    return {
        "major_diameter_mm": round(d, 4),
        "pitch_mm": round(p, 4),
        "H_mm": round(h_tri, 5),
        "d2_pitch_diameter_mm": round(d2, 4),
        "d1_minor_diameter_mm": round(d1, 4),
        "d3_external_root_diameter_mm": round(d3, 4),
        "H1_internal_depth_mm": round(h1, 4),
        "h3_external_depth_mm": round(h3, 4),
        "radial_depth_mm": round(h1 if is_internal else h3, 4),
        "target_diameter_mm": round(d if is_internal else d3, 4),
    }


def generate_od_thread_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """External metric/imperial thread turning with constant chip-area degressive passes (G32 or G76)."""
    params = op.params
    major_d = float(params.get("major_diameter", 27.0))
    pitch = float(params.get("pitch", 1.5))
    z_start = float(params.get("z_start", 1.5))
    z_end = float(params.get("z_end", -15.8))
    # GOST 24705 / ISO 68-1 external thread radial depth h3 = (17/24)*H = 0.61343466 * P
    gost_geom = gost_24705_metric_thread_geometry(major_d, pitch, is_internal=False)
    thread_depth = float(params.get("thread_depth", round(gost_geom["h3_external_depth_mm"], 3)))
    first_cut = float(params.get("first_cut", round(min(0.32, thread_depth * 0.34), 3)))
    min_cut = float(params.get("min_cut", 0.05))
    spring_passes = int(params.get("spring_passes", 2))
    use_g76 = bool(params.get("use_g76", False))
    stock_r = _effective_stock_radius(setup, params.get("stock_radius"))
    retract_r = round(max(major_d / 2.0 + 1.8, stock_r + 1.0), 3)

    cond = op.cutting or compute_cutting_conditions(
        tool,
        setup.stock.material,
        major_d,
        feed_override=pitch,
        rpm_override=int(params.get("rpm", 1000)),
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    minor_d = round(major_d - 2.0 * thread_depth, 3)
    if use_g76:
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r, z=round(z_start, 3), coolant=CoolantMode.FLOOD))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.THREAD_PASS,
                thread_cycle=CycleThreadData(
                    pitch=pitch,
                    major_diameter=major_d,
                    minor_diameter=minor_d,
                    z_start=z_start,
                    z_end=z_end,
                    depth=thread_depth,
                    first_cut=first_cut,
                    min_cut=min_cut,
                    spring_passes=spring_passes,
                    thread_angle_deg=tool.thread_angle_deg,
                    use_g76=True,
                ),
            )
        )
    else:
        # Degressive constant-area pass schedule: cumulative depth a_k = a_1 * sqrt(k)
        depths: list[float] = []
        cum = 0.0
        k = 1
        while cum < thread_depth - 1e-4:
            target = first_cut * math.sqrt(k)
            inc = max(min_cut, target - cum)
            cum = min(thread_depth, round(cum + inc, 3))
            depths.append(cum)
            k += 1
            if k > 24:
                break
        for _ in range(spring_passes):
            depths.append(round(thread_depth, 3))

        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r, z=round(z_start, 3)))
        first = True
        for d_val in depths:
            pass_r = round(major_d / 2.0 - d_val, 3)
            # Flank infeed Z offset (modified flank 29.5 deg)
            z_flank = round(z_start - (thread_depth - d_val) * 0.05, 3)
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=pass_r))
            # 45-deg synchronized pull-out chamfer ending at z_end cleanly up to retract_r (never rapid through shoulder)
            pullout_r = retract_r
            pullout_dz = round(min(1.0, max(0.4, (major_d / 2.0 + 0.8) - pass_r) * 0.5), 3)
            z_pull_start = round(min(z_start - 0.5, z_end + pullout_dz), 3)
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.THREAD_PASS,
                    z=z_pull_start,
                    feed=pitch,
                    coolant=CoolantMode.FLOOD if first else None,
                )
            )
            blocks.append(
                ToolpathBlock(
                    motion=MotionType.THREAD_PASS,
                    x=pullout_r,
                    z=round(z_end, 3),
                    feed=pitch,
                )
            )
            blocks.append(ToolpathBlock(motion=MotionType.RAPID, z=z_flank))
            first = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_drill_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Axial CNC drilling cycle (G83 peck drilling / CYCLE83) with optional tip breakthrough."""
    params = op.params
    z_bottom = float(params.get("z_bottom", -25.0))
    if params.get("add_tip_compensation", False):
        z_bottom = round(z_bottom - tool.tip_height - 1.0, 3)
    r_plane = float(params.get("r_plane", 10.0))
    peck_q = float(params.get("peck_q", round(max(2.0, tool.diameter * 0.8), 2)))
    hole_x = float(params.get("x", 0.0))
    hole_y = float(params.get("y", 0.0))
    use_peck = bool(params.get("peck", True))

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, tool.diameter)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    blocks.append(
        ToolpathBlock(
            motion=MotionType.RAPID,
            x=round(hole_x, 3),
            y=round(hole_y, 3) if hole_y != 0.0 else None,
            z=round(r_plane, 3),
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.DRILL_CYCLE,
            x=round(hole_x, 3),
            y=round(hole_y, 3) if hole_y != 0.0 else None,
            z=round(z_bottom, 3),
            coolant=CoolantMode.FLOOD,
            drill_cycle=CycleDrillData(
                z_bottom=round(z_bottom, 3),
                r_plane=round(r_plane, 3),
                peck_q=round(peck_q, 3),
                feed=cond.feed_per_rev if cond.feed_mode == "G99" else cond.feed_per_min,
                retract_mode="chip_breaking" if use_peck else "simple",
            ),
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_parting_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Cutoff / parting operation with reduced core feed near centerline and nose overtravel."""
    params = op.params
    z_cut = float(params.get("z_cut", -(setup.wcs.part_z_length + tool.width)))
    outer_r = float(params.get("outer_diameter", setup.stock.diameter)) / 2.0
    core_r = float(params.get("core_diameter", 6.0)) / 2.0
    retract_r = round(outer_r + 2.0, 3)
    overtravel_r = -max(0.3, tool.nose_radius * 1.5)

    cond = op.cutting or compute_cutting_conditions(tool, setup.stock.material, outer_r * 2.0)
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)

    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r, z=round(z_cut, 3)))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(core_r, 3),
            feed=cond.feed_per_rev,
            coolant=CoolantMode.FLOOD,
        )
    )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.LINEAR,
            x=round(overtravel_r, 3),
            feed=round(max(0.03, cond.feed_per_rev * 0.5), 3),
        )
    )
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=retract_r))

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_tap_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Rigid axial tapping cycle (G84 / CYCLE84) with synchronized pitch feed."""
    params = op.params
    pitch = float(params.get("pitch", tool.default_feed))
    z_bottom = float(params.get("z_bottom", -18.0))
    r_plane = float(params.get("r_plane", 5.0))
    rpm = int(params.get("rpm", 450))
    right_hand = bool(params.get("right_hand", True))

    cond = op.cutting or compute_cutting_conditions(
        tool, setup.stock.material, tool.diameter, feed_override=pitch, rpm_override=rpm
    )
    blocks = _turning_header_blocks(op, tool, cond, same_tool_as_prev=same_tool_as_prev)
    blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=0.0, z=round(r_plane, 3)))
    blocks.append(
        ToolpathBlock(
            motion=MotionType.TAP_CYCLE,
            x=0.0,
            z=round(z_bottom, 3),
            coolant=CoolantMode.FLOOD,
            tap_cycle=CycleTapData(
                z_bottom=round(z_bottom, 3),
                r_plane=round(r_plane, 3),
                pitch=round(pitch, 3),
                rpm=rpm,
                right_hand=right_hand,
            ),
        )
    )

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp


def generate_radial_drill_toolpath(
    op: OperationSpec,
    setup: SetupSpec,
    tool: ToolSpec,
    same_tool_as_prev: bool = False,
) -> OperationToolpath:
    """Radial live-tool drilling on OD at indexed C-axis angles with spindle brake clamp."""
    params = op.params
    z_pos = float(params.get("z_pos", -20.0))
    outer_r = float(params.get("outer_diameter", setup.stock.diameter)) / 2.0
    depth = float(params.get("depth", 8.0))
    angles = [float(a) for a in params.get("angles_deg", [0.0, 90.0, 180.0, 270.0])]
    rpm = int(params.get("rpm", 2500))
    feed_mm_min = float(params.get("feed", 180.0))

    r_safe = round(outer_r + 4.0, 3)
    r_bottom = round(max(1.0, outer_r - depth), 3)

    blocks: list[ToolpathBlock] = [
        ToolpathBlock(motion=MotionType.COMMENT, comment=op.name),
    ]
    if not same_tool_as_prev:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.TOOL_CHANGE,
                tool_number=tool.number,
                tool_offset=tool.offset,
                live_tool=True,
                feed_mode="G98",
                comment=tool.comment or tool.name,
            )
        )
    blocks.append(
        ToolpathBlock(
            motion=MotionType.SPINDLE,
            spindle_mode=SpindleMode.LIVE,
            spindle_speed=float(rpm),
            spindle_dir="CW",
            live_tool=True,
        )
    )
    first = True
    for ang in angles:
        blocks.append(
            ToolpathBlock(
                motion=MotionType.C_INDEX,
                c=round(ang, 3),
                brake_clamp=True,
                live_tool=True,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_safe, z=round(z_pos, 3), live_tool=True))
        blocks.append(
            ToolpathBlock(
                motion=MotionType.LINEAR,
                x=r_bottom,
                feed=feed_mm_min if first else None,
                coolant=CoolantMode.FLOOD if first else None,
                live_tool=True,
            )
        )
        blocks.append(ToolpathBlock(motion=MotionType.RAPID, x=r_safe, live_tool=True))
        blocks.append(ToolpathBlock(motion=MotionType.C_INDEX, brake_clamp=False, live_tool=True))
        first = False

    tp = OperationToolpath(
        operation_id=op.id,
        operation_name=op.name,
        operation_kind=op.kind.value,
        tool_id=tool.id,
        tool_number=tool.number,
        tool_offset=tool.offset,
        tool_comment=tool.comment or tool.name,
        live_tool=True,
        blocks=blocks,
    )
    tp.recompute_metrics()
    return tp
