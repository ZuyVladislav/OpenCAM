"""Auto-CAM process planner: orientation-invariant conversion of AFR PartAnalysis into multi-setup .ocam.json."""

from __future__ import annotations

import math
from typing import Any, Optional

from opencam.geometry.analyzer import PartAnalysis
from opencam.models.machines import MachineKind, MachineProfile, get_machine_profile
from opencam.models.project import (
    OperationKind,
    OperationSpec,
    ProjectSpec,
    SetupSpec,
    StockKind,
    StockSpec,
    WorkpieceCoordinateSystem,
)
from opencam.models.tools import (
    ToolCategory,
    ToolSpec,
    default_mill_tool_library,
    default_turnmill_tool_library,
)


def _select_boring_tool_for_bore(tools: list[ToolSpec], min_bore_d: float) -> Optional[str]:
    """Select an existing or auto-sized carbide boring bar that physically clears `min_bore_d`."""
    if min_bore_d < 3.6:
        return None
    if min_bore_d >= 13.6:
        return "T09_BORING_12"
    d_bar = max(2.0, round(min(min_bore_d - 1.6, min_bore_d * 0.70), 1))
    tid = f"T_BORE_D{str(d_bar).replace('.', '_')}"
    if any(t.id == tid for t in tools):
        return tid
    base = next((t for t in tools if t.id == "T09_BORING_12"), None)
    next_num = max((t.number for t in tools), default=12) + 1
    if base is not None:
        new_tool = base.model_copy(
            update={
                "id": tid,
                "number": next_num,
                "offset": next_num,
                "turret_station": next_num,
                "name": f"Micro Boring Bar D{d_bar:g}",
                "diameter": d_bar,
                "nose_radius": min(0.2, base.nose_radius),
                "flute_length": round(min(30.0, d_bar * 4.0), 1),
                "comment": f"Carbide Micro Boring Bar D{d_bar:g}",
            }
        )
    else:
        new_tool = ToolSpec(
            id=tid,
            number=next_num,
            offset=next_num,
            turret_station=next_num,
            name=f"Micro Boring Bar D{d_bar:g}",
            category=ToolCategory.BORING,
            diameter=d_bar,
            nose_radius=0.2,
            flute_length=round(min(30.0, d_bar * 4.0), 1),
            comment=f"Carbide Micro Boring Bar D{d_bar:g}",
        )
    tools.append(new_tool)
    return tid


def _to_local_z(z_global: float, origin_is_max_z: bool, min_z: float, max_z: float) -> float:
    """Map global part Z in [min_z..max_z] to setup-local lathe Z <= 0 (Z=0 at front face)."""
    return round(z_global - max_z, 3) if origin_is_max_z else round(min_z - z_global, 3)


def _arc_dir_local_zx(z0: float, r0: float, z1: float, r1: float, zc: float, rc: float) -> str:
    """Compute G18 (Z horizontal, X vertical) arc direction ('cw'=G02, 'ccw'=G03) in setup coordinates."""
    cross = (z0 - zc) * (r1 - rc) - (r0 - rc) * (z1 - zc)
    return "cw" if cross < 0.0 else "ccw"


def _eval_arc_r_at_z(z_q: float, zc: float, rc: float, arc_r: float, r_ref: float) -> float:
    dz = z_q - zc
    dr = math.sqrt(max(0.0, arc_r * arc_r - dz * dz))
    cand_a = rc + dr
    cand_b = rc - dr
    return cand_a if abs(cand_a - r_ref) <= abs(cand_b - r_ref) else cand_b


def _extract_setup_profile(
    analysis: PartAnalysis,
    origin_is_max_z: bool,
    z_limit_abs: float,
) -> list[Any]:
    """Convert global Z outer profile [min_z..max_z] into setup-local profile descending from Z=0.

    Linear points are emitted as [radius, z]. Analytical torus fillets are emitted as dicts:
    {"r": radius, "z": z, "arc": "cw"|"ccw", "arc_r": float, "arc_zc": float, "arc_rc": float}.
    """
    raw = analysis.outer_profile
    if not raw:
        return []
    if len(raw) == 1:
        lz = _to_local_z(raw[0].z, origin_is_max_z, analysis.min_z, analysis.max_z)
        return [[round(raw[0].radius, 3), lz]] if lz >= z_limit_abs - 0.05 else []

    # Build oriented segments in setup-local Z (descending: 0.0 -> -L)
    segs: list[dict[str, Any]] = []
    for i in range(len(raw) - 1):
        pa = raw[i]
        pb = raw[i + 1]
        za = _to_local_z(pa.z, origin_is_max_z, analysis.min_z, analysis.max_z)
        zb = _to_local_z(pb.z, origin_is_max_z, analysis.min_z, analysis.max_z)
        ra = round(float(pa.radius), 3)
        rb = round(float(pb.radius), 3)

        arc_meta: dict[str, float] | None = None
        if pb.arc in {"cw", "ccw"} and pb.arc_r and pb.arc_zc is not None and pb.arc_rc is not None:
            arc_meta = {
                "arc_r": float(pb.arc_r),
                "arc_zc": _to_local_z(pb.arc_zc, origin_is_max_z, analysis.min_z, analysis.max_z),
                "arc_rc": float(pb.arc_rc),
            }

        segs.append({"ra": ra, "za": za, "rb": rb, "zb": zb, "arc_meta": arc_meta})

    # Ensure traversal runs from front face (local_z ~ 0) toward chuck (local_z < 0),
    # even if caller flipped profile Z coordinates without re-sorting the list.
    if segs[0]["za"] < segs[-1]["zb"]:
        segs = [
            {"ra": s["rb"], "za": s["zb"], "rb": s["ra"], "zb": s["za"], "arc_meta": s["arc_meta"]}
            for s in reversed(segs)
        ]

    cleaned: list[Any] = []
    for seg in segs:
        ra, za, rb, zb = seg["ra"], seg["za"], seg["rb"], seg["zb"]
        arc_meta = seg["arc_meta"]

        if za < z_limit_abs - 1e-4 and zb < z_limit_abs - 1e-4:
            continue

        # Clip segment against z_limit_abs when crossing the chuck-side Z boundary
        if za >= z_limit_abs - 1e-4 and zb < z_limit_abs - 1e-4:
            t = (za - z_limit_abs) / max(za - zb, 1e-9)
            r_lin = ra + t * (rb - ra)
            if arc_meta is not None:
                rb = round(
                    _eval_arc_r_at_z(z_limit_abs, arc_meta["arc_zc"], arc_meta["arc_rc"], arc_meta["arc_r"], r_lin),
                    3,
                )
            else:
                rb = round(r_lin, 3)
            zb = round(z_limit_abs, 3)
        elif zb >= z_limit_abs - 1e-4 and za < z_limit_abs - 1e-4:
            t = (zb - z_limit_abs) / max(zb - za, 1e-9)
            r_lin = rb + t * (ra - rb)
            if arc_meta is not None:
                ra = round(
                    _eval_arc_r_at_z(z_limit_abs, arc_meta["arc_zc"], arc_meta["arc_rc"], arc_meta["arc_r"], r_lin),
                    3,
                )
            else:
                ra = round(r_lin, 3)
            za = round(z_limit_abs, 3)

        if not cleaned:
            cleaned.append([ra, za])
        else:
            prev = cleaned[-1]
            pr = float(prev["r"]) if isinstance(prev, dict) else float(prev[0])
            pz = float(prev["z"]) if isinstance(prev, dict) else float(prev[1])
            if abs(ra - pr) > 0.002 or abs(za - pz) > 0.002:
                cleaned.append([ra, za])

        prev = cleaned[-1]
        pr = float(prev["r"]) if isinstance(prev, dict) else float(prev[0])
        pz = float(prev["z"]) if isinstance(prev, dict) else float(prev[1])
        if abs(rb - pr) <= 0.002 and abs(zb - pz) <= 0.002:
            continue

        if arc_meta is not None:
            arc_r = round(arc_meta["arc_r"], 3)
            arc_zc = round(arc_meta["arc_zc"], 3)
            arc_rc = round(arc_meta["arc_rc"], 3)
            arc_dir = _arc_dir_local_zx(pz, pr, zb, rb, arc_zc, arc_rc)
            cleaned.append(
                {
                    "r": rb,
                    "z": zb,
                    "arc": arc_dir,
                    "arc_r": arc_r,
                    "arc_zc": arc_zc,
                    "arc_rc": arc_rc,
                }
            )
        else:
            cleaned.append([rb, zb])

    return cleaned


def _is_thread_cylinder(cyl: Any, threads: list[Any]) -> bool:
    """Return True if an external cylinder overlaps any detected thread zone (excluded from hard chuck clamping)."""
    for th in threads:
        ov_lo = max(min(cyl.z_start, cyl.z_end), min(th.z_start, th.z_end))
        ov_hi = min(max(cyl.z_start, cyl.z_end), max(th.z_start, th.z_end))
        if ov_hi - ov_lo >= 1.0:
            return True
    return False


def _best_clamping_base_on_side(
    analysis: PartAnalysis,
    clamp_at_min_z: bool,
    stock_d: float,
    hex_bar_stock: bool,
    is_raw_bar: bool = True,
) -> dict[str, Any]:
    """Evaluate the strongest non-threaded cylindrical (or hex) clamping datum on a chosen end of a rotational part."""
    z_mid = 0.5 * (analysis.min_z + analysis.max_z)
    L = max(analysis.total_length, 1.0)
    candidates: list[dict[str, Any]] = []
    excluded_threads: list[str] = []

    for c in analysis.cylinders:
        if c.is_internal or c.axis_offset >= 0.25 or c.length < 3.0:
            continue
        c_mid = 0.5 * (c.z_start + c.z_end)
        on_side = (c_mid <= z_mid + 1.0) if clamp_at_min_z else (c_mid >= z_mid - 1.0)
        if not on_side:
            continue
        if _is_thread_cylinder(c, analysis.threads):
            excluded_threads.append(f"Thread D{c.diameter:g} Z[{c.z_start:g}..{c.z_end:g}]")
            continue
        grip_len = min(c.length, 32.0)
        area = math.pi * c.diameter * grip_len
        candidates.append(
            {
                "feature": f"cylinder D{c.diameter:g}",
                "diameter_mm": round(c.diameter, 3),
                "length_mm": round(c.length, 3),
                "grip_length_mm": round(grip_len, 3),
                "area_mm2": round(area, 2),
                "z_start": c.z_start,
                "z_end": c.z_end,
                "soft_jaws": False,
            }
        )

    for h in analysis.hex_features:
        h_mid = 0.5 * (h.z_start + h.z_end)
        on_side = (h_mid <= z_mid + 1.0) if clamp_at_min_z else (h_mid >= z_mid - 1.0)
        if not on_side or h.width < 3.0:
            continue
        grip_len = min(h.width, 30.0)
        area = math.pi * h.across_flats * grip_len
        candidates.append(
            {
                "feature": f"hex S{h.across_flats:g}",
                "diameter_mm": round(h.across_flats, 3),
                "length_mm": round(h.width, 3),
                "grip_length_mm": round(grip_len, 3),
                "area_mm2": round(area, 2),
                "z_start": h.z_start,
                "z_end": h.z_end,
                "soft_jaws": False,
            }
        )

    if candidates:
        best = max(candidates, key=lambda x: (x["area_mm2"], x["diameter_mm"]))
        best["excluded_threads"] = excluded_threads
        return best

    # Fallback: in Setup 1 raw bar stock always provides a full cylindrical/hex clamping grip beyond part tail
    if is_raw_bar:
        grip_len = round(min(28.0, max(16.0, L * 0.32)), 2)
        feat_lbl = f"raw hex bar S{stock_d:g}" if hex_bar_stock else f"raw bar D{stock_d:g}"
        return {
            "feature": feat_lbl,
            "diameter_mm": round(stock_d, 3),
            "length_mm": grip_len,
            "grip_length_mm": grip_len,
            "area_mm2": round(math.pi * stock_d * grip_len, 2),
            "z_start": analysis.min_z if clamp_at_min_z else analysis.max_z - grip_len,
            "z_end": analysis.min_z + grip_len if clamp_at_min_z else analysis.max_z,
            "soft_jaws": False,
            "excluded_threads": excluded_threads,
        }

    # Setup 2 fallback when only threaded diameter exists on the clamped side -> soft bored jaws / collet sleeve
    th_d = analysis.threads[0].nominal_diameter if analysis.threads else analysis.max_outer_diameter
    grip_len = round(min(22.0, max(10.0, L * 0.28)), 2)
    return {
        "feature": f"soft jaws / sleeve over D{th_d:g} (thread protected)",
        "diameter_mm": round(th_d, 3),
        "length_mm": grip_len,
        "grip_length_mm": grip_len,
        "area_mm2": round(math.pi * th_d * grip_len, 2),
        "z_start": analysis.min_z if clamp_at_min_z else analysis.max_z - grip_len,
        "z_end": analysis.min_z + grip_len if clamp_at_min_z else analysis.max_z,
        "soft_jaws": True,
        "excluded_threads": excluded_threads,
    }


def evaluate_workholding_plan(
    analysis: PartAnalysis,
    stock_d: float,
    hex_bar_stock: bool,
) -> tuple[bool, dict[str, Any]]:
    """Optimize clamping side (maximizing non-threaded cylindrical datum area, excluding thread clamping)."""
    z_mid = 0.5 * (analysis.min_z + analysis.max_z)
    base_min_z = _best_clamping_base_on_side(analysis, clamp_at_min_z=True, stock_d=stock_d, hex_bar_stock=hex_bar_stock, is_raw_bar=True)
    base_max_z = _best_clamping_base_on_side(analysis, clamp_at_min_z=False, stock_d=stock_d, hex_bar_stock=hex_bar_stock, is_raw_bar=True)

    excluded_zones: list[str] = []
    for th in analysis.threads:
        excluded_zones.append(f"{th.designation} Z[{th.z_start:g}..{th.z_end:g}]")

    if analysis.threads:
        th = analysis.threads[0]
        th_mid = 0.5 * (th.z_start + th.z_end)
        # Never clamp the threaded end in Setup 1 — clamp the opposite side and machine the thread first!
        u1_at_max_z = th_mid >= z_mid
        side_reason = (
            f"Excluded thread {th.designation} from Setup 1 chuck jaws; clamping opposite "
            f"{'min_z' if u1_at_max_z else 'max_z'} datum."
        )
    else:
        area_min = float(base_min_z["area_mm2"])
        area_max = float(base_max_z["area_mm2"])
        if abs(area_min - area_max) > 15.0:
            # Clamp the side with the larger cylindrical datum surface area in Setup 1
            u1_at_max_z = area_min >= area_max
            side_reason = (
                f"Selected {'min_z' if u1_at_max_z else 'max_z'} clamping side for larger non-threaded "
                f"datum area ({max(area_min, area_max):.0f} vs {min(area_min, area_max):.0f} mm^2)."
            )
        else:
            axial = [h for h in analysis.holes if h.is_axial and not h.is_through]
            if axial:
                big = max(axial, key=lambda h: h.diameter)
                u1_at_max_z = 0.5 * (big.z_start + big.z_end) >= z_mid
            else:
                u1_at_max_z = True
            side_reason = "Balanced datum areas; oriented primary bore/feature toward Setup 1 front face."

    chosen_u1_base = base_min_z if u1_at_max_z else base_max_z
    chosen_u2_base = _best_clamping_base_on_side(
        analysis,
        clamp_at_min_z=not u1_at_max_z,
        stock_d=stock_d,
        hex_bar_stock=hex_bar_stock,
        is_raw_bar=False,
    )

    plan_stub: dict[str, Any] = {
        "setup1_origin": "max_z" if u1_at_max_z else "min_z",
        "thread_clamping_excluded": bool(analysis.threads),
        "excluded_thread_zones": excluded_zones,
        "selection_rationale": side_reason,
        "datum_area_min_z_mm2": round(float(base_min_z["area_mm2"]), 2),
        "datum_area_max_z_mm2": round(float(base_max_z["area_mm2"]), 2),
        "_u1_base": chosen_u1_base,
        "_u2_base": chosen_u2_base,
    }
    return u1_at_max_z, plan_stub


def _finalize_setup_workholding(
    base_info: dict[str, Any],
    z_mach_limit: float,
    part_length: float,
    clamp_side: str,
    is_setup2: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Compute safe overhang, L/D ratio, and chuck_z_limit for a setup from its clamping datum."""
    min_jaw_clearance = 12.0
    grip_len = float(base_info["grip_length_mm"])
    clamp_d = max(float(base_info["diameter_mm"]), 1.0)
    # Overhang must clear all machined features by >= 12 mm so tool/holder never strikes chuck jaws
    min_safe_overhang = abs(z_mach_limit) + min_jaw_clearance
    overhang = round(max(min_safe_overhang, part_length - grip_len), 3)
    chuck_z_limit = round(-overhang, 3)
    ld_ratio = round(overhang / clamp_d, 2)
    tailstock_rec = ld_ratio > 3.5

    rationale_parts = [
        f"Clamp on {base_info['feature']} ({clamp_side} side, datum area {base_info['area_mm2']:.0f} mm^2, grip {grip_len:g} mm)."
    ]
    if base_info.get("soft_jaws"):
        rationale_parts.append("Use bored soft jaws / collet sleeve to protect finished thread.")
    if tailstock_rec:
        rationale_parts.append(f"Overhang L/D={ld_ratio:.2f} > 3.5: tailstock live center recommended.")
    elif is_setup2:
        rationale_parts.append("Part flipped 180 deg onto Setup 1 finished datum.")

    return chuck_z_limit, {
        "clamp_side": clamp_side,
        "clamp_feature": base_info["feature"],
        "clamp_diameter_mm": round(clamp_d, 3),
        "clamp_length_mm": round(grip_len, 3),
        "clamp_area_mm2": round(float(base_info["area_mm2"]), 2),
        "overhang_mm": overhang,
        "overhang_ld_ratio": ld_ratio,
        "chuck_z_limit_mm": chuck_z_limit,
        "soft_jaws_recommended": bool(base_info.get("soft_jaws", False)),
        "tailstock_recommended": tailstock_rec,
        "rationale": " ".join(rationale_parts),
    }


def _detect_setup1_at_max_z(analysis: PartAnalysis) -> bool:
    """Automatically determine whether Setup 1 (primary threaded/counterbored end) lies at max_z or min_z."""
    u1_at_max_z, _ = evaluate_workholding_plan(
        analysis,
        stock_d=analysis.recommended_stock_diameter,
        hex_bar_stock=False,
    )
    return u1_at_max_z


def _map_global_point_and_normal(
    pt: tuple[float, float, float],
    normal: tuple[float, float, float],
    origin_is_max_z: bool,
    min_z: float,
    max_z: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Transform a 3D point and unit normal from global part coordinates into setup-local lathe coordinates."""
    gx, gy, gz = float(pt[0]), float(pt[1]), float(pt[2])
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    if origin_is_max_z:
        return (round(gx, 3), round(gy, 3), round(gz - max_z, 3)), (round(nx, 6), round(ny, 6), round(nz, 6))
    return (round(-gx, 3), round(gy, 3), round(min_z - gz, 3)), (round(-nx, 6), round(ny, 6), round(-nz, 6))


def _remap_tilted_contour_2d(
    contour_2d: list[tuple[float, float]],
    glob_normal: tuple[float, float, float],
    loc_normal: tuple[float, float, float],
    origin_is_max_z: bool,
) -> list[list[float]]:
    """Re-project a global tilted-plane 2D contour into the setup-local tilted_plane_basis(loc_normal)."""
    if not contour_2d:
        return []
    if origin_is_max_z:
        return [[round(float(u), 3), round(float(v), 3)] for u, v in contour_2d]
    from opencam.postprocessors.base import tilted_plane_basis

    u_g, v_g, _ = tilted_plane_basis(glob_normal)
    u_l, v_l, _ = tilted_plane_basis(loc_normal)
    out: list[list[float]] = []
    for lu, lv in contour_2d:
        dx = lu * u_g[0] + lv * v_g[0]
        dy = lu * u_g[1] + lv * v_g[1]
        dz = lu * u_g[2] + lv * v_g[2]
        # 180-deg flip about Y axis maps (dx, dy, dz) -> (-dx, dy, -dz)
        rx, ry, rz = -dx, dy, -dz
        nu = rx * u_l[0] + ry * u_l[1] + rz * u_l[2]
        nv = rx * v_l[0] + ry * v_l[1] + rz * v_l[2]
        out.append([round(nu, 3), round(nv, 3)])
    return out


def _is_hole_reachable_3plus2(
    th_feat: Any,
    stock_bmin: tuple[float, float, float],
    stock_bmax: tuple[float, float, float],
    drill_diameter: float = 8.0,
) -> tuple[bool, float, float, float]:
    """Check whether an angled/horizontal hole is safely drillable in Setup 1.

    Returns (reachable, z_safe_local, stock_top_local, needed_drill_fl).
    """
    ax, ay, az = float(th_feat.axis[0]), float(th_feat.axis[1]), float(th_feat.axis[2])
    if az < -0.01:
        return False, 0.0, 0.0, 0.0
    z_stock_bot = float(stock_bmin[2])
    req_d = round(max(1.0, float(th_feat.diameter) - 0.15), 2)
    is_horiz = abs(az) <= 0.175
    if is_horiz:
        if float(th_feat.diameter) > 20.0:
            return False, 0.0, 0.0, 0.0
        if (float(th_feat.z) - z_stock_bot) < 24.0:
            return False, 0.0, 0.0, 0.0
    h_orig = (round(float(th_feat.x), 3), round(float(th_feat.y), 3), round(float(th_feat.z), 3))
    h_norm = (round(ax, 6), round(ay, 6), round(az, 6))
    z_safe_loc, stock_top_loc = _compute_tilted_stock_clearance(
        h_orig,
        h_norm,
        [(0.0, 0.0)],
        stock_bmin,
        stock_bmax,
        tool_radius_mm=max(min(drill_diameter, req_d) * 0.5, 2.0),
    )
    needed_drill_fl = round(max(float(th_feat.depth) + 8.0, stock_top_loc + 6.0), 1)
    if needed_drill_fl > max(40.0, req_d * 18.0):
        return False, z_safe_loc, stock_top_loc, needed_drill_fl
    # Cap excessive horizontal drill stickout so spindle head cannot swing into vise/fixture
    if is_horiz and needed_drill_fl > 160.0:
        return False, z_safe_loc, stock_top_loc, needed_drill_fl
    return True, z_safe_loc, stock_top_loc, needed_drill_fl


def _filter_coaxial_back_counterbores(holes: list[Any]) -> list[Any]:
    """Exclude larger coaxial holes buried behind a smaller entry hole along +axis.

    A twist drill cannot enter a smaller outer hole and cut a larger internal step
    behind it without gouging the outer bore wall.
    """
    kept: list[Any] = []
    for h in holes:
        hx, hy, hz = float(h.x), float(h.y), float(h.z)
        ax, ay, az = float(h.axis[0]), float(h.axis[1]), float(h.axis[2])
        d_cur = float(h.diameter)
        occluded = False
        for o in holes:
            if o is h:
                continue
            ox, oy, oz = float(o.x), float(o.y), float(o.z)
            oax, oay, oaz = float(o.axis[0]), float(o.axis[1]), float(o.axis[2])
            if abs(ax * oax + ay * oay + az * oaz) < 0.99:
                continue
            dx, dy, dz = ox - hx, oy - hy, oz - hz
            proj = dx * ax + dy * ay + dz * az
            if proj <= 0.5:
                continue
            px, py, pz = dx - proj * ax, dy - proj * ay, dz - proj * az
            if math.sqrt(px * px + py * py + pz * pz) > 0.5:
                continue
            if float(o.diameter) < d_cur - 0.15:
                occluded = True
                break
        if not occluded:
            kept.append(h)
    return kept


def _has_reachable_3plus2_features(analysis: PartAnalysis) -> bool:
    """Return True if at least one millable tilted plane or vise-clear drillable angled/horizontal hole exists."""
    for tp in analysis.tilted_planes:
        if getattr(tp, "has_inner_wires", False):
            continue
        nz = float(tp.normal[2])
        if nz < 0.05:
            continue
        contour = _build_3plus2_face_contour(tp)
        if len(contour) >= 3:
            us = [float(pt[0]) for pt in contour]
            vs = [float(pt[1]) for pt in contour]
            if min(max(us) - min(us), max(vs) - min(vs)) >= 1.2:
                return True
    w = round(max(60.0, float(analysis.max_outer_diameter or 0.0) * 1.15), 1)
    h = round(max(2.0, float(analysis.total_length or 0.0)), 1)
    z_top = round(float(analysis.max_z), 3)
    z_bot = round(z_top - h, 3)
    half = (w + 6.0) * 0.5
    stock_bmin = (-half, -half, z_bot)
    stock_bmax = (half, half, z_top)
    for th in _filter_coaxial_back_counterbores(list(analysis.tilted_holes)):
        ok, _, _, _ = _is_hole_reachable_3plus2(th, stock_bmin, stock_bmax)
        if ok:
            return True
    return False


def auto_select_machine(analysis: PartAnalysis) -> str:
    """Select the smallest built-in CNC machine whose working envelope safely covers the part bbox.

    Accounts for the square stock pad (+6 mm) and conservative tilted swing radius on 3+2 / 5-axis parts
    so large assemblies are never assigned to compact trunnion machines like dmu50_5axis.
    """
    od = max(0.0, float(analysis.max_outer_diameter or 0.0))
    length = max(0.0, float(analysis.total_length or 0.0))
    if analysis.is_rotational:
        if od <= 200.0 and length <= 500.0:
            return "haas_sl30"
        if od <= 380.0 and length <= 800.0:
            return "mazak_integrex_i200"
        if od <= 900.0 and length <= 800.0:
            return "dmu200_5axis"
        if od <= 2200.0 and length <= 1400.0:
            return "okuma_vtm_2000"
        return "okuma_mcr_gantry"

    stock_span = max(60.0, od * 1.15) + 6.0
    has_tilted = _has_reachable_3plus2_features(analysis)
    if has_tilted:
        # Worst-case Z excursion of stock corners/fixture under AC/BC trunnion tilt up to ~90 deg
        tilted_swing_r = math.hypot(stock_span * 0.5, stock_span * 0.5) + length
        if stock_span <= 300.0 and length <= 180.0 and tilted_swing_r <= 145.0:
            return "dmu50_5axis"
        if stock_span <= 420.0 and length <= 220.0 and tilted_swing_r <= 210.0:
            return "haas_umc750_5axis"
        if stock_span <= 1150.0 and length <= 800.0:
            return "dmu200_5axis"
        if stock_span <= 2400.0 and length <= 650.0:
            return "okuma_mcr_5axis"
        return "okuma_mcr_gantry"

    if stock_span <= 380.0 and length <= 240.0:
        return "haas_vf2_mill"
    return "okuma_mcr_gantry"


def build_auto_project(
    analysis: PartAnalysis,
    part_file: Optional[str] = None,
    machine_key: str = "haas_sl30",
    postprocessor: Optional[str] = None,
    hex_bar_stock: bool = False,
    engraving_text: str = "OC-2026",
    use_g71: bool = False,
    use_g76: bool = False,
    use_tnrc: bool = False,
    program_base: int = 2021,
    machine_profile: Optional[MachineProfile] = None,
) -> ProjectSpec:
    """Automatically generate an orientation-invariant industrial CNC process plan from a PartAnalysis."""
    if machine_key == "auto":
        machine_key = auto_select_machine(analysis)
    machine = machine_profile if machine_profile is not None else get_machine_profile(machine_key)
    post = postprocessor or machine.default_postprocessor

    if machine.kind == MachineKind.MILL_5AXIS:
        return _build_5axis_mill_project(analysis, part_file, machine_key, post, program_base, machine=machine)

    if not analysis.is_rotational or machine.kind == MachineKind.MILL_3AXIS:
        return _build_3axis_mill_project(analysis, part_file, machine_key, post, program_base)

    tools = default_turnmill_tool_library()
    stock_d = analysis.recommended_stock_diameter
    stock_kind = StockKind.CYLINDER
    cut_stock_r = round(stock_d / 2.0, 3)
    if hex_bar_stock and analysis.hex_features:
        stock_kind = StockKind.HEX_BAR
        stock_d = analysis.hex_features[0].across_flats
        # Turning rapid/cutting envelopes must clear the circumscribed corner radius of the hex bar!
        cut_stock_r = round(analysis.hex_features[0].circumscribed_diameter / 2.0, 3)
    # On large-diameter bars/flanges (OD > 170 mm), extend OD turning tool stickout so turret/head clears
    # the outer stock rim when facing down to spindle center X=0.
    if cut_stock_r > 85.0:
        min_turn_fl = round(cut_stock_r - 20.0, 1)
        min_turn_oal = round(cut_stock_r + 25.0, 1)
        tools = [
            t.model_copy(
                update={
                    "flute_length": max(t.flute_length, min_turn_fl),
                    "overall_length": max(t.overall_length, min_turn_oal),
                }
            )
            if t.id in {"T03_OD_ROUGH", "T04_OD_FINISH"}
            else t
            for t in tools
        ]

    max_rpm = int(machine.spindle_max_rpm)

    L = analysis.total_length
    hex_f = analysis.hex_features[0] if analysis.hex_features else None
    thread_f = analysis.threads[0] if analysis.threads else None

    # Orientation-invariant Workholding Optimizer (maximizes non-threaded cylindrical datum area)
    u1_at_max_z, wh_stub = evaluate_workholding_plan(
        analysis,
        stock_d=stock_d,
        hex_bar_stock=hex_bar_stock,
    )
    u2_at_max_z = not u1_at_max_z
    hex_phase_global = float(hex_f.phase_angle_deg) if hex_f else 0.0
    # When setup.wcs.flipped is False (origin at min_z), viewport maps (x, y, z) -> (-x, y, -z), reflecting hex phase.
    hex_phase_u1 = round(hex_phase_global % 60.0, 3) if u1_at_max_z else round((-hex_phase_global) % 60.0, 3)
    hex_phase_u2 = round(hex_phase_global % 60.0, 3) if u2_at_max_z else round((-hex_phase_global) % 60.0, 3)
    if hex_phase_u1 >= 59.999 or hex_phase_u1 <= 0.001:
        hex_phase_u1 = 0.0
    if hex_phase_u2 >= 59.999 or hex_phase_u2 <= 0.001:
        hex_phase_u2 = 0.0

    if hex_f:
        h1_a = _to_local_z(hex_f.z_start, u1_at_max_z, analysis.min_z, analysis.max_z)
        h1_b = _to_local_z(hex_f.z_end, u1_at_max_z, analysis.min_z, analysis.max_z)
        z_hex_u1_front = max(h1_a, h1_b)  # closest to Z=0 in Setup 1 (e.g. -19.0)
        z_u1_limit = round(z_hex_u1_front - 0.5, 3)

        h2_a = _to_local_z(hex_f.z_start, u2_at_max_z, analysis.min_z, analysis.max_z)
        h2_b = _to_local_z(hex_f.z_end, u2_at_max_z, analysis.min_z, analysis.max_z)
        z_hex_u2_top = max(h2_a, h2_b)  # e.g. -32.0
        z_hex_u2_bot = min(h2_a, h2_b)  # e.g. -41.0
        z_u2_limit = round(z_hex_u2_bot - 0.5, 3)
    else:
        z_u1_limit = round(-L * 0.65, 3)
        z_u2_limit = round(-L * 0.55, 3)
        z_hex_u2_top = round(-L * 0.5, 3)
        z_hex_u2_bot = round(-L * 0.65, 3)

    # ---- SETUP 1 ----
    pmi = analysis.pmi
    pmi_tight_tol = pmi.tightest_tolerance_mm if (pmi and pmi.has_pmi) else None
    pmi_ra = pmi.finest_ra_um if (pmi and pmi.has_pmi) else None
    pmi_fine_mode = bool(
        (pmi_ra is not None and pmi_ra <= 1.6)
        or (pmi_tight_tol is not None and pmi_tight_tol <= 0.05)
    )
    rough_allow_x = 0.2 if pmi_fine_mode else 0.3
    rough_allow_z = 0.1 if pmi_fine_mode else 0.15
    finish_feed_override: Optional[float] = None
    if pmi_ra is not None and pmi_ra > 0.0:
        # Bauer-Schmaltz kinematic roughness: Ra(um) ~= f^2 / (32 * Re) * 1000 => f <= sqrt(32 * Re * Ra / 1000)
        finish_tool = next((t for t in tools if t.id == "T04_OD_FINISH"), None)
        re_mm = finish_tool.nose_radius if finish_tool is not None else 0.4
        f_max = math.sqrt((32.0 * max(re_mm, 0.2) * pmi_ra) / 1000.0)
        default_f = finish_tool.default_feed if finish_tool is not None else 0.12
        f_target = round(max(0.04, f_max * 0.92), 3)
        if f_target < default_f:
            finish_feed_override = f_target

    u1_profile = _extract_setup_profile(analysis, origin_is_max_z=u1_at_max_z, z_limit_abs=z_u1_limit)
    u1_bore_r = max((h.diameter / 2.0 for h in analysis.holes if h.is_axial), default=0.0)
    od_finish_params: dict[str, Any] = {
        "profile": u1_profile,
        "z_min_limit": z_u1_limit,
        "use_tnrc": use_tnrc,
        "no_plunge": True,
        "face_start_radius": round(max(0.0, u1_bore_r), 3),
        "max_rpm": max_rpm,
    }
    if finish_feed_override is not None:
        od_finish_params["feed_override"] = finish_feed_override
    if pmi_ra is not None:
        od_finish_params["pmi_target_ra_um"] = pmi_ra
    if pmi_tight_tol is not None:
        od_finish_params["pmi_tolerance_mm"] = pmi_tight_tol

    u1_ops: list[OperationSpec] = [
        OperationSpec(
            id="u1_op01_face",
            name="01 Facing Z0",
            kind=OperationKind.LATHE_FACE,
            tool_id="T03_OD_ROUGH",
            params={"stock_radius": cut_stock_r, "z_start": 1.0, "z_target": 0.0, "step_z": 1.2, "max_rpm": max_rpm},
        ),
    ]
    if machine.kind == MachineKind.MILL_TURN_MULTICHANNEL and stock_kind != StockKind.HEX_BAR:
        prof_radii = [
            float(pt["r"]) if isinstance(pt, dict) else float(pt[0])
            for pt in u1_profile
            if (float(pt["r"]) if isinstance(pt, dict) else float(pt[0])) >= 4.0
        ]
        min_prof_r = min(prof_radii) if prof_radii else (analysis.max_outer_diameter / 2.0 - 3.0)
        target_pinch_r = round(max(6.0, min(cut_stock_r - 3.0, min_prof_r + rough_allow_x)), 3)
        u1_ops.append(
            OperationSpec(
                id="u1_op02_pinch_rough",
                name="02 Balanced 2-Turret Pinch Roughing (CH1/CH2)",
                kind=OperationKind.MULTICHANNEL_PINCH_TURN,
                tool_id="T03_OD_ROUGH",
                params={
                    "stock_radius": cut_stock_r,
                    "target_radius": target_pinch_r,
                    "z_start": 1.0,
                    "z_end": round(max(z_u1_limit, -32.0), 3),
                    "depth_of_cut": 1.5,
                    "sync_code": 20,
                },
            )
        )
    else:
        u1_ops.append(
            OperationSpec(
                id="u1_op02_od_rough",
                name=f"02 OD Rough Turning D{int(thread_f.nominal_diameter) if thread_f else int(analysis.max_outer_diameter)}",
                kind=OperationKind.LATHE_OD_ROUGH,
                tool_id="T03_OD_ROUGH",
                params={
                    "stock_radius": cut_stock_r,
                    "profile": u1_profile,
                    "depth_of_cut": 1.0,
                    "allowance_x": rough_allow_x,
                    "allowance_z": rough_allow_z,
                    "z_min_limit": z_u1_limit,
                    "use_g71": use_g71,
                    "no_plunge": True,
                    "max_rpm": max_rpm,
                },
            )
        )
    u1_ops.append(
        OperationSpec(
            id="u1_op03_od_finish",
            name="03 OD Finish Turning & Chamfers",
            kind=OperationKind.LATHE_OD_FINISH,
            tool_id="T04_OD_FINISH",
            params=od_finish_params,
        )
    )

    op_idx = 4
    u1_groove_zones: list[tuple[float, float]] = []
    for g in analysis.grooves:
        ga = _to_local_z(g.z_start, u1_at_max_z, analysis.min_z, analysis.max_z)
        gb = _to_local_z(g.z_end, u1_at_max_z, analysis.min_z, analysis.max_z)
        g_hi, g_lo = max(ga, gb), min(ga, gb)
        wz_s = g.wall_z_start if (g.wall_z_start is not None and 0.0 <= g.z_start - g.wall_z_start <= 2.5) else g.z_start
        wz_e = g.wall_z_end if (g.wall_z_end is not None and 0.0 <= g.wall_z_end - g.z_end <= 2.5) else g.z_end
        wza = _to_local_z(wz_s, u1_at_max_z, analysis.min_z, analysis.max_z)
        wzb = _to_local_z(wz_e, u1_at_max_z, analysis.min_z, analysis.max_z)
        w_hi, w_lo = max(wza, wzb), min(wza, wzb)
        if g_lo >= z_u1_limit - 1.5 and g_hi <= 0.5:
            u1_groove_zones.append((w_hi, w_lo))
            u1_ops.append(
                OperationSpec(
                    id=f"u1_op{op_idx:02d}_groove",
                    name=f"{op_idx:02d} Thread Relief Groove D{g.bottom_diameter:g}x{g.width:g}",
                    kind=OperationKind.LATHE_OD_GROOVE,
                    tool_id="T07_GROOVE_2",
                    params={
                        "z_start": g_hi,
                        "z_end": g_lo,
                        "wall_z_hi": w_hi,
                        "wall_z_lo": w_lo,
                        "outer_diameter": g.shoulder_diameter,
                        "bottom_diameter": g.bottom_diameter,
                        "stock_radius": cut_stock_r,
                        "max_rpm": max_rpm,
                    },
                )
            )
            op_idx += 1

    if thread_f:
        ta = _to_local_z(thread_f.z_start, u1_at_max_z, analysis.min_z, analysis.max_z)
        tb = _to_local_z(thread_f.z_end, u1_at_max_z, analysis.min_z, analysis.max_z)
        th_z_end = min(ta, tb)
        # Extend thread runout 0.4mm into adjacent relief groove when present (matches shop practice)
        for gw_hi, gw_lo in u1_groove_zones:
            if abs(gw_hi - th_z_end) <= 1.6 and gw_lo < th_z_end - 0.5:
                th_z_end = round(max(gw_lo + 0.5, th_z_end - 0.4), 3)
                break
        # Strictly clamp thread end away from Setup 1 chuck jaws so full-length bars never crash into chuck
        th_z_end = round(max(th_z_end, z_u1_limit + 0.5), 3)
        if th_z_end <= -4.0:
            pmi_th = None
            if pmi and pmi.thread_callouts:
                for tc in pmi.thread_callouts:
                    if (
                        not tc.is_internal
                        and tc.nominal_diameter is not None
                        and abs(tc.nominal_diameter - thread_f.nominal_diameter) <= 0.6
                    ):
                        pmi_th = tc
                        break
            eff_pitch = pmi_th.pitch if (pmi_th and pmi_th.pitch) else thread_f.pitch
            eff_class = pmi_th.tolerance_class if (pmi_th and pmi_th.tolerance_class) else "6h"
            eff_desig = f"M{int(round(thread_f.nominal_diameter))}x{eff_pitch:g}"
            th_params: dict[str, Any] = {
                "major_diameter": thread_f.nominal_diameter,
                "pitch": eff_pitch,
                "z_start": 1.5,
                "z_end": th_z_end,
                "use_g76": use_g76,
                "rpm": 1000,
            }
            if pmi_th is not None:
                th_params["spring_passes"] = 3
                th_params["pmi_thread_class"] = eff_class
            u1_ops.append(
                OperationSpec(
                    id=f"u1_op{op_idx:02d}_thread",
                    name=f"{op_idx:02d} External Thread {eff_desig}-{eff_class}",
                    kind=OperationKind.LATHE_OD_THREAD,
                    tool_id="T08_THREAD_60",
                    params=th_params,
                )
            )
            op_idx += 1

    # Axial holes ordered smallest first (through pilot before large counterbore)
    axial_holes = sorted([h for h in analysis.holes if h.is_axial], key=lambda h: h.diameter)
    tools_by_id = {t.id: t for t in tools}
    back_z = analysis.min_z if u1_at_max_z else analysis.max_z
    for h in axial_holes:
        tool_id = "T01_DRILL_5" if h.diameter <= 10.0 else "T02_DRILL_18"
        drill_tool = tools_by_id.get(tool_id)
        reaches_back_face = h.is_through or (abs(h.z_start - back_z) <= 0.6 or abs(h.z_end - back_z) <= 0.6)
        if reaches_back_face:
            z_bot = round(-(L + 3.0), 3)
        else:
            ha = _to_local_z(h.z_start, u1_at_max_z, analysis.min_z, analysis.max_z)
            hb = _to_local_z(h.z_end, u1_at_max_z, analysis.min_z, analysis.max_z)
            cyl_bot = min(ha, hb)
            z_bot = cyl_bot
            # Extend depth to include any mating internal bottom cone (e.g. 70deg drill seat)
            for cn in analysis.cones:
                if cn.is_internal:
                    c1 = _to_local_z(cn.z1, u1_at_max_z, analysis.min_z, analysis.max_z)
                    c2 = _to_local_z(cn.z2, u1_at_max_z, analysis.min_z, analysis.max_z)
                    c_hi, c_lo = max(c1, c2), min(c1, c2)
                    if abs(c_hi - cyl_bot) < 1.5 and c_lo < cyl_bot:
                        z_bot = c_lo
                        # When drill point angle matches the mating cone angle (e.g. 140deg drill on 70deg half-angle seat),
                        # push tip to cyl_bot - tip_height so full diameter reaches exact shoulder depth.
                        if drill_tool is not None and abs(cn.half_angle_deg - drill_tool.tip_angle_deg * 0.5) <= 5.0:
                            z_bot = min(z_bot, round(cyl_bot - drill_tool.tip_height, 3))
        u1_ops.append(
            OperationSpec(
                id=f"u1_op{op_idx:02d}_drill_{int(round(h.diameter))}",
                name=f"{op_idx:02d} Axial Drilling D{h.diameter:g}",
                kind=OperationKind.LATHE_DRILL,
                tool_id=tool_id,
                params={
                    "z_bottom": z_bot,
                    "r_plane": 10.0,
                    "peck_q": 10.0 if h.diameter <= 8.0 else 8.0,
                    "peck": True,
                },
            )
        )
        op_idx += 1

    # Internal entry micro-chamfers accessible from Setup 1 front face (Z ~ 0)
    u1_axial_hole_ds = [
        float(h.diameter)
        for h in analysis.holes
        if h.is_axial
        and max(
            _to_local_z(h.z_start, u1_at_max_z, analysis.min_z, analysis.max_z),
            _to_local_z(h.z_end, u1_at_max_z, analysis.min_z, analysis.max_z),
        )
        >= -1.0
    ]
    for ch in analysis.chamfers:
        if not ch.is_internal or ch.is_planar:
            continue
        # Only chamfer genuine central bore openings matching an actual axial bore at this face
        # (never bore into solid inner bearing races or recessed annular grooves).
        if u1_axial_hole_ds and not any(d >= float(ch.diameter_inner) - 0.6 for d in u1_axial_hole_ds):
            continue
        ca = _to_local_z(ch.z_start, u1_at_max_z, analysis.min_z, analysis.max_z)
        cb = _to_local_z(ch.z_end, u1_at_max_z, analysis.min_z, analysis.max_z)
        c_hi, c_lo = max(ca, cb), min(ca, cb)
        if abs(c_hi) <= 0.15 and c_lo < c_hi - 0.05:
            bore_tid = _select_boring_tool_for_bore(tools, float(ch.diameter_inner))
            if bore_tid is not None:
                u1_ops.append(
                    OperationSpec(
                        id=f"u1_op{op_idx:02d}_id_chamfer_{int(round(ch.diameter_inner))}",
                        name=f"{op_idx:02d} ID Chamfer D{ch.diameter_inner:g} {ch.width:g}x{ch.angle_deg:g}deg",
                        kind=OperationKind.LATHE_ID_BORE,
                        tool_id=bore_tid,
                        params={
                            "chamfer_only": True,
                            "outer_diameter": ch.diameter_outer,
                            "inner_diameter": ch.diameter_inner,
                            "z_start": c_hi,
                            "z_end": c_lo,
                            "max_rpm": max_rpm,
                        },
                    )
                )
                op_idx += 1

    # Autonomous B-Axis feature planning for B_HEAD_TURNMILL centers (Integrex, MULTUS, dual-turret)
    supports_baxis = machine.five_axis_kinematics == "B_HEAD_TURNMILL"
    u2_baxis_planes: list[Any] = []
    u2_baxis_holes: list[Any] = []
    if supports_baxis:
        for p_idx, tp_feat in enumerate(analysis.tilted_planes, start=1):
            loc_orig, loc_norm = _map_global_point_and_normal(
                tp_feat.origin, tp_feat.normal, u1_at_max_z, analysis.min_z, analysis.max_z
            )
            # Feature is accessible in Setup 1 only if within Z reach AND facing forward (+Z, not toward chuck)
            if loc_orig[2] >= z_u1_limit - 1.0 and loc_norm[2] >= -0.05:
                feat_depth = round(max(1.0, tp_feat.depth), 3)
                # Offset plane origin outward by +depth along normal so z_local=-depth lands ON the finished CAD face (0 gouge!)
                top_orig = [
                    round(loc_orig[0] + feat_depth * loc_norm[0], 3),
                    round(loc_orig[1] + feat_depth * loc_norm[1], 3),
                    round(loc_orig[2] + feat_depth * loc_norm[2], 3),
                ]
                b_params: dict[str, Any] = {
                    "feature_type": "flat",
                    "plane_origin": top_orig,
                    "plane_normal": list(loc_norm),
                    "width": round(max(4.0, tp_feat.width), 3),
                    "length": round(max(4.0, tp_feat.length), 3),
                    "depth": feat_depth,
                    "z_step": round(min(1.5, max(0.5, feat_depth)), 3),
                    "clearance": 12.0,
                }
                if len(tp_feat.contour_2d) >= 3:
                    b_params["contour"] = _remap_tilted_contour_2d(
                        tp_feat.contour_2d, tp_feat.normal, loc_norm, u1_at_max_z
                    )
                u1_ops.append(
                    OperationSpec(
                        id=f"u1_op{op_idx:02d}_baxis_flat_{p_idx}",
                        name=f"{op_idx:02d} B-Axis Tilted {'Pocket' if tp_feat.is_pocket else 'Flat'} ({tp_feat.tilt_angle_deg:g}deg)",
                        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                        tool_id="T05_ENDMILL_10",
                        params=b_params,
                    )
                )
                op_idx += 1
            else:
                u2_baxis_planes.append(tp_feat)

        for h_idx, th_feat in enumerate(analysis.tilted_holes, start=1):
            loc_orig, loc_norm = _map_global_point_and_normal(
                (th_feat.x, th_feat.y, th_feat.z), th_feat.axis, u1_at_max_z, analysis.min_z, analysis.max_z
            )
            if loc_orig[2] >= z_u1_limit - 1.0 and loc_norm[2] >= -0.05:
                drill_tid = "T01_DRILL_5" if th_feat.diameter <= 10.0 else "T02_DRILL_18"
                u1_ops.append(
                    OperationSpec(
                        id=f"u1_op{op_idx:02d}_baxis_drill_{h_idx}",
                        name=f"{op_idx:02d} B-Axis Angled Hole D{th_feat.diameter:g} ({th_feat.tilt_angle_deg:g}deg)",
                        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                        tool_id=drill_tid,
                        params={
                            "feature_type": "drill",
                            "use_canned_cycle": True,
                            "plane_origin": list(loc_orig),
                            "plane_normal": list(loc_norm),
                            "hole_depth": round(max(2.0, th_feat.depth), 3),
                            "peck_q": round(min(4.0, max(1.5, th_feat.diameter * 0.7)), 2),
                            "r_plane": 2.5,
                            "clearance": 12.0,
                        },
                    )
                )
                op_idx += 1
            else:
                u2_baxis_holes.append(th_feat)

    u1_chuck_z_limit, u1_wh_entry = _finalize_setup_workholding(
        wh_stub["_u1_base"],
        z_mach_limit=z_u1_limit,
        part_length=L,
        clamp_side="min_z" if u1_at_max_z else "max_z",
        is_setup2=False,
    )

    setup1 = SetupSpec(
        id="setup_1",
        name="Setup 1 (Threaded & Bore Side)",
        program_number=program_base,
        wcs=WorkpieceCoordinateSystem(
            code="G54",
            origin_z=analysis.max_z if u1_at_max_z else analysis.min_z,
            part_z_length=L,
            flipped=u1_at_max_z,
            chuck_z_limit=u1_chuck_z_limit,
        ),
        stock=StockSpec(
            kind=stock_kind,
            diameter=stock_d,
            length=analysis.recommended_stock_length,
            face_allowance=1.0,
            hex_phase_deg=hex_phase_u1 if stock_kind == StockKind.HEX_BAR else 0.0,
        ),
        operations=u1_ops,
    )

    setups = [setup1]
    workholding_setups: dict[str, Any] = {"setup_1": u1_wh_entry}

    # ---- SETUP 2 ----
    need_setup2 = hex_f is not None or len(analysis.cylinders) >= 3 or bool(u2_baxis_planes) or bool(u2_baxis_holes)
    if need_setup2:
        u2_profile = _extract_setup_profile(analysis, origin_is_max_z=u2_at_max_z, z_limit_abs=z_u2_limit)
        u2_bore_r = min((h.diameter / 2.0 for h in analysis.holes if h.is_axial), default=0.0)
        u2_od_finish_params: dict[str, Any] = {
            "profile": u2_profile,
            "z_min_limit": z_u2_limit,
            "use_tnrc": use_tnrc,
            "no_plunge": True,
            "face_start_radius": round(max(0.0, u2_bore_r), 3),
            "max_rpm": max_rpm,
        }
        if finish_feed_override is not None:
            u2_od_finish_params["feed_override"] = finish_feed_override
        if pmi_ra is not None:
            u2_od_finish_params["pmi_target_ra_um"] = pmi_ra
        if pmi_tight_tol is not None:
            u2_od_finish_params["pmi_tolerance_mm"] = pmi_tight_tol

        u2_ops: list[OperationSpec] = [
            OperationSpec(
                id="u2_op01_face",
                name=f"01 Facing to Total Length L={L:g}",
                kind=OperationKind.LATHE_FACE,
                tool_id="T03_OD_ROUGH",
                params={"stock_radius": cut_stock_r, "z_start": 1.0, "z_target": 0.0, "step_z": 1.2, "max_rpm": max_rpm},
            ),
            OperationSpec(
                id="u2_op02_od_rough",
                name="02 OD Rough Turning Tail",
                kind=OperationKind.LATHE_OD_ROUGH,
                tool_id="T03_OD_ROUGH",
                params={
                    "stock_radius": cut_stock_r,
                    "profile": u2_profile,
                    "depth_of_cut": 1.0,
                    "allowance_x": rough_allow_x,
                    "allowance_z": rough_allow_z,
                    "z_min_limit": z_u2_limit,
                    "use_g71": use_g71,
                    "no_plunge": True,
                    "max_rpm": max_rpm,
                },
            ),
            OperationSpec(
                id="u2_op03_od_finish",
                name="03 OD Finish Turning Tail",
                kind=OperationKind.LATHE_OD_FINISH,
                tool_id="T04_OD_FINISH",
                params=u2_od_finish_params,
            ),
        ]
        idx2 = 4
        for g in analysis.grooves:
            ga = _to_local_z(g.z_start, u2_at_max_z, analysis.min_z, analysis.max_z)
            gb = _to_local_z(g.z_end, u2_at_max_z, analysis.min_z, analysis.max_z)
            g_hi, g_lo = max(ga, gb), min(ga, gb)
            wz_s = g.wall_z_start if (g.wall_z_start is not None and 0.0 <= g.z_start - g.wall_z_start <= 2.5) else g.z_start
            wz_e = g.wall_z_end if (g.wall_z_end is not None and 0.0 <= g.wall_z_end - g.z_end <= 2.5) else g.z_end
            wza = _to_local_z(wz_s, u2_at_max_z, analysis.min_z, analysis.max_z)
            wzb = _to_local_z(wz_e, u2_at_max_z, analysis.min_z, analysis.max_z)
            w_hi, w_lo = max(wza, wzb), min(wza, wzb)
            if g_lo >= z_u2_limit - 1.0 and g_hi > z_hex_u2_top + 1.0:
                u2_ops.append(
                    OperationSpec(
                        id=f"u2_op{idx2:02d}_groove",
                        name=f"{idx2:02d} Tail Groove D{g.bottom_diameter:g}",
                        kind=OperationKind.LATHE_OD_GROOVE,
                        tool_id="T07_GROOVE_2",
                        params={
                            "z_start": g_hi,
                            "z_end": g_lo,
                            "wall_z_hi": w_hi,
                            "wall_z_lo": w_lo,
                            "outer_diameter": g.shoulder_diameter,
                            "bottom_diameter": g.bottom_diameter,
                            "stock_radius": cut_stock_r,
                            "max_rpm": max_rpm,
                        },
                    )
                )
                idx2 += 1

        hex_holder_r = float(next((t.holder_size for t in tools if t.id == "T05_ENDMILL_10"), 25.0)) * 0.5
        hex_reachable_u2 = (
            z_hex_u2_bot >= -120.0
            and not (hex_f is not None and z_hex_u2_top < -15.0 and (hex_f.across_flats * 0.5) < hex_holder_r)
        )
        if hex_f and not hex_bar_stock and machine.supports_c_axis and hex_reachable_u2:
            hex_tool_id = "T05_ENDMILL_10"
            hex_tool = next((t for t in tools if t.id == hex_tool_id), None)
            needed_hex_reach = round(max(0.0, -float(z_hex_u2_bot)) + 6.0, 1)
            if hex_tool is not None and hex_tool.flute_length < needed_hex_reach:
                hex_long = hex_tool.model_copy(
                    update={
                        "id": "T05_ENDMILL_10_LONG",
                        "number": max((t.number for t in tools), default=9) + 1,
                        "offset": max((t.offset for t in tools), default=9) + 1,
                        "name": f"Endmill D{hex_tool.diameter:g} Reach {needed_hex_reach:g}mm",
                        "comment": f"EM D{hex_tool.diameter:g} L{int(math.ceil(needed_hex_reach))}",
                        "flute_length": needed_hex_reach,
                        "overall_length": round(needed_hex_reach + 35.0, 1),
                    }
                )
                tools = list(tools) + [hex_long]
                hex_tool_id = hex_long.id
            u2_ops.append(
                OperationSpec(
                    id=f"u2_op{idx2:02d}_hex_mill",
                    name=f"{idx2:02d} C-Axis Hex Milling S{hex_f.across_flats:g}",
                    kind=OperationKind.MILLTURN_HEX_C_AXIS,
                    tool_id=hex_tool_id,
                    params={
                        "sides": hex_f.sides,
                        "across_flats": hex_f.across_flats,
                        "stock_diameter": round(cut_stock_r * 2.0, 3),
                        "z_top": z_hex_u2_top,
                        "z_bottom": z_hex_u2_bot,
                        "z_step": 3.0,
                        "phase_angle_deg": hex_phase_u2,
                        "use_polar": machine.supports_polar_interpolation,
                    },
                )
            )
            idx2 += 1

        # Internal entry micro-chamfers accessible from Setup 2 front face (Z ~ 0)
        u2_axial_hole_ds = [
            float(h.diameter)
            for h in analysis.holes
            if h.is_axial
            and max(
                _to_local_z(h.z_start, u2_at_max_z, analysis.min_z, analysis.max_z),
                _to_local_z(h.z_end, u2_at_max_z, analysis.min_z, analysis.max_z),
            )
            >= -1.0
        ]
        for ch in analysis.chamfers:
            if not ch.is_internal or ch.is_planar:
                continue
            if u2_axial_hole_ds and not any(d >= float(ch.diameter_inner) - 0.6 for d in u2_axial_hole_ds):
                continue
            ca = _to_local_z(ch.z_start, u2_at_max_z, analysis.min_z, analysis.max_z)
            cb = _to_local_z(ch.z_end, u2_at_max_z, analysis.min_z, analysis.max_z)
            c_hi, c_lo = max(ca, cb), min(ca, cb)
            if abs(c_hi) <= 0.15 and c_lo < c_hi - 0.05:
                bore_tid2 = _select_boring_tool_for_bore(tools, float(ch.diameter_inner))
                if bore_tid2 is not None:
                    u2_ops.append(
                        OperationSpec(
                            id=f"u2_op{idx2:02d}_id_chamfer_{int(round(ch.diameter_inner))}",
                            name=f"{idx2:02d} ID Chamfer D{ch.diameter_inner:g} {ch.width:g}x{ch.angle_deg:g}deg",
                            kind=OperationKind.LATHE_ID_BORE,
                            tool_id=bore_tid2,
                            params={
                                "chamfer_only": True,
                                "outer_diameter": ch.diameter_outer,
                                "inner_diameter": ch.diameter_inner,
                                "z_start": c_hi,
                                "z_end": c_lo,
                                "max_rpm": max_rpm,
                            },
                        )
                    )
                    idx2 += 1

        # Prefer real 3D engraving contours extracted from STEP faces over fallback text
        step_engraving = None
        for eng in analysis.engravings:
            ez_local = _to_local_z(eng.z_surface, u2_at_max_z, analysis.min_z, analysis.max_z)
            if eng.polylines and z_u2_limit - 1.0 <= ez_local <= 0.5:
                step_engraving = (eng, ez_local)
                break

        if step_engraving is not None and machine.supports_c_axis:
            eng, ez_local = step_engraving
            if ez_local >= -60.0:
                x_sign = 1.0 if u2_at_max_z else -1.0
                local_polylines = [
                    [(round(x_sign * float(px), 4), round(float(py), 4)) for px, py in stroke]
                    for stroke in eng.polylines
                ]
                eng_tool_id = "T06_ENGRAVE_03"
                eng_tool = next((t for t in tools if t.id == eng_tool_id), None)
                needed_reach = round(max(0.0, -float(ez_local)) + float(eng.depth) + 8.0, 1)
                if eng_tool is not None and eng_tool.flute_length < needed_reach:
                    eng_long = eng_tool.model_copy(
                        update={
                            "id": "T06_ENGRAVE_03_LONG",
                            "number": max((t.number for t in tools), default=9) + 1,
                            "offset": max((t.offset for t in tools), default=9) + 1,
                            "name": f"Engraver Reach {needed_reach:g}mm",
                            "comment": f"ENGRAVE L{int(math.ceil(needed_reach))}",
                            "flute_length": needed_reach,
                            "overall_length": round(needed_reach + 35.0, 1),
                        }
                    )
                    tools = list(tools) + [eng_long]
                    eng_tool_id = eng_long.id
                u2_ops.append(
                    OperationSpec(
                        id=f"u2_op{idx2:02d}_engrave",
                        name=f"{idx2:02d} C-Axis 3D Face Engraving (STEP {eng.face_count} faces)",
                        kind=OperationKind.MILLTURN_ENGRAVE_C_AXIS,
                        tool_id=eng_tool_id,
                        params={
                            "polylines": local_polylines,
                            "center_x": round(x_sign * eng.center_x, 3),
                            "center_y": eng.center_y,
                            "z_surface": ez_local,
                            "depth": eng.depth,
                            "use_polar": machine.supports_polar_interpolation,
                            "rpm": 4000,
                            "feed": 140.0,
                        },
                    )
                )
                idx2 += 1
        elif engraving_text and machine.supports_c_axis:
            # When no hex shoulder exists, engrave on the accessible front face (Z=0.0)
            # instead of z_hex_u2_top (which defaults to -L*0.5 inside the solid).
            if hex_f is not None:
                eng_z = z_hex_u2_top
                eng_cy = round((hex_f.across_flats / 2.0) * 0.68, 2)
                # Ensure engraver holder/shank clears narrow shoulders and stays within practical axial reach
                holder_r = float(next((t.holder_size for t in tools if t.id == "T06_ENGRAVE_03"), 25.0)) * 0.5
                hex_r = hex_f.across_flats * 0.5
                can_engrave = eng_z >= -60.0 and hex_r >= 2.5 and not (eng_z < -15.0 and hex_r < holder_r)
            else:
                eng_z = 0.0
                u2_face_r = max(
                    (
                        (float(pt["r"]) if isinstance(pt, dict) else float(pt[0]))
                        for pt in u2_profile
                        if (float(pt["z"]) if isinstance(pt, dict) else float(pt[1])) >= -0.2
                    ),
                    default=0.0,
                )
                if u2_face_r <= 0.0:
                    u2_face_r = cut_stock_r
                annulus_w = u2_face_r - u2_bore_r
                eng_cy = round(u2_bore_r + annulus_w * 0.52, 2)
                can_engrave = annulus_w >= 4.0 and (eng_cy + 1.4 <= u2_face_r - 0.5)
            if can_engrave:
                eng_tool_id2 = "T06_ENGRAVE_03"
                eng_tool2 = next((t for t in tools if t.id == eng_tool_id2), None)
                needed_reach2 = round(max(0.0, -float(eng_z)) + 0.25 + 8.0, 1)
                if eng_tool2 is not None and eng_tool2.flute_length < needed_reach2:
                    eng_long2 = eng_tool2.model_copy(
                        update={
                            "id": "T06_ENGRAVE_03_LONG",
                            "number": max((t.number for t in tools), default=9) + 1,
                            "offset": max((t.offset for t in tools), default=9) + 1,
                            "name": f"Engraver Reach {needed_reach2:g}mm",
                            "comment": f"ENGRAVE L{int(math.ceil(needed_reach2))}",
                            "flute_length": needed_reach2,
                            "overall_length": round(needed_reach2 + 35.0, 1),
                        }
                    )
                    tools = list(tools) + [eng_long2]
                    eng_tool_id2 = eng_long2.id
                u2_ops.append(
                    OperationSpec(
                        id=f"u2_op{idx2:02d}_engrave",
                        name=f"{idx2:02d} C-Axis Face Engraving ({engraving_text})",
                        kind=OperationKind.MILLTURN_ENGRAVE_C_AXIS,
                        tool_id=eng_tool_id2,
                        params={
                            "text": engraving_text,
                            "char_height": 2.4,
                            "center_x": 0.0,
                            "center_y": eng_cy,
                            "z_surface": eng_z,
                            "depth": 0.25,
                            "use_polar": machine.supports_polar_interpolation,
                            "rpm": 4000,
                            "feed": 140.0,
                        },
                    )
                )
                idx2 += 1

        if supports_baxis:
            for p_idx, tp_feat in enumerate(u2_baxis_planes, start=1):
                loc_orig, loc_norm = _map_global_point_and_normal(
                    tp_feat.origin, tp_feat.normal, u2_at_max_z, analysis.min_z, analysis.max_z
                )
                if loc_norm[2] < -0.05 or loc_orig[2] < z_u2_limit - 1.0:
                    continue
                feat_depth = round(max(1.0, tp_feat.depth), 3)
                top_orig = [
                    round(loc_orig[0] + feat_depth * loc_norm[0], 3),
                    round(loc_orig[1] + feat_depth * loc_norm[1], 3),
                    round(loc_orig[2] + feat_depth * loc_norm[2], 3),
                ]
                b_params2: dict[str, Any] = {
                    "feature_type": "flat",
                    "plane_origin": top_orig,
                    "plane_normal": list(loc_norm),
                    "width": round(max(4.0, tp_feat.width), 3),
                    "length": round(max(4.0, tp_feat.length), 3),
                    "depth": feat_depth,
                    "z_step": round(min(1.5, max(0.5, feat_depth)), 3),
                    "clearance": 12.0,
                }
                if len(tp_feat.contour_2d) >= 3:
                    b_params2["contour"] = _remap_tilted_contour_2d(
                        tp_feat.contour_2d, tp_feat.normal, loc_norm, u2_at_max_z
                    )
                u2_ops.append(
                    OperationSpec(
                        id=f"u2_op{idx2:02d}_baxis_flat_{p_idx}",
                        name=f"{idx2:02d} B-Axis Tilted {'Pocket' if tp_feat.is_pocket else 'Flat'} ({tp_feat.tilt_angle_deg:g}deg)",
                        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                        tool_id="T05_ENDMILL_10",
                        params=b_params2,
                    )
                )
                idx2 += 1

            for h_idx, th_feat in enumerate(u2_baxis_holes, start=1):
                loc_orig, loc_norm = _map_global_point_and_normal(
                    (th_feat.x, th_feat.y, th_feat.z), th_feat.axis, u2_at_max_z, analysis.min_z, analysis.max_z
                )
                if loc_norm[2] < -0.05 or loc_orig[2] < z_u2_limit - 1.0:
                    continue
                drill_tid = "T01_DRILL_5" if th_feat.diameter <= 10.0 else "T02_DRILL_18"
                u2_ops.append(
                    OperationSpec(
                        id=f"u2_op{idx2:02d}_baxis_drill_{h_idx}",
                        name=f"{idx2:02d} B-Axis Angled Hole D{th_feat.diameter:g} ({th_feat.tilt_angle_deg:g}deg)",
                        kind=OperationKind.MILLTURN_BAXIS_FEATURE,
                        tool_id=drill_tid,
                        params={
                            "feature_type": "drill",
                            "use_canned_cycle": True,
                            "plane_origin": list(loc_orig),
                            "plane_normal": list(loc_norm),
                            "hole_depth": round(max(2.0, th_feat.depth), 3),
                            "peck_q": round(min(4.0, max(1.5, th_feat.diameter * 0.7)), 2),
                            "r_plane": 2.5,
                            "clearance": 12.0,
                        },
                    )
                )
                idx2 += 1

        u2_chuck_z_limit, u2_wh_entry = _finalize_setup_workholding(
            wh_stub["_u2_base"],
            z_mach_limit=z_u2_limit,
            part_length=L,
            clamp_side="max_z" if u1_at_max_z else "min_z",
            is_setup2=True,
        )
        workholding_setups["setup_2"] = u2_wh_entry

        setup2 = SetupSpec(
            id="setup_2",
            name="Setup 2 (Tail, Hex & Engraving)",
            program_number=program_base + 1,
            wcs=WorkpieceCoordinateSystem(
                code="G54",
                origin_z=analysis.max_z if u2_at_max_z else analysis.min_z,
                part_z_length=L,
                flipped=u2_at_max_z,
                chuck_z_limit=u2_chuck_z_limit,
            ),
            stock=StockSpec(
                kind=stock_kind,
                diameter=stock_d,
                length=L + 1.0,
                face_allowance=1.0,
                hex_phase_deg=hex_phase_u2 if stock_kind == StockKind.HEX_BAR else 0.0,
            ),
            operations=u2_ops,
        )
        setups.append(setup2)

    workholding_plan = {
        "strategy": "2-setup part flip" if len(setups) >= 2 else "1-setup chuck",
        "setup1_origin": wh_stub["setup1_origin"],
        "thread_clamping_excluded": wh_stub["thread_clamping_excluded"],
        "excluded_thread_zones": wh_stub["excluded_thread_zones"],
        "selection_rationale": wh_stub["selection_rationale"],
        "datum_area_min_z_mm2": wh_stub["datum_area_min_z_mm2"],
        "datum_area_max_z_mm2": wh_stub["datum_area_max_z_mm2"],
        "setups": workholding_setups,
    }

    proj_meta: dict[str, Any] = {
        "afr_summary": {
            "total_length": analysis.total_length,
            "max_od": analysis.max_outer_diameter,
            "setup1_origin": "max_z" if u1_at_max_z else "min_z",
            "threads": [t.designation for t in analysis.threads],
            "hex": [f"S{h.across_flats:g}" for h in analysis.hex_features],
            "holes": [f"D{h.diameter:g}" for h in analysis.holes],
            "tilted_holes": len(analysis.tilted_holes),
            "tilted_planes": len(analysis.tilted_planes),
            "internal_chamfers": sum(1 for c in analysis.chamfers if c.is_internal),
            "engravings": len(analysis.engravings),
            "pmi_detected": bool(pmi and pmi.has_pmi),
        },
        "workholding_plan": workholding_plan,
    }
    if pmi and pmi.has_pmi:
        proj_meta["pmi_summary"] = pmi.model_dump()

    return ProjectSpec(
        name=f"OpenCAM — {analysis.part_name}",
        part_file=part_file,
        machine_key=machine_key,
        postprocessor=post,
        tools=tools,
        setups=setups,
        metadata=proj_meta,
    )


def _build_3axis_mill_project(
    analysis: PartAnalysis,
    part_file: Optional[str],
    machine_key: str,
    postprocessor: str,
    program_base: int,
) -> ProjectSpec:
    tools = default_mill_tool_library()
    has_xy_bbox = (analysis.max_x - analysis.min_x) > 0.5 and (analysis.max_y - analysis.min_y) > 0.5
    if has_xy_bbox:
        x_lo = round(float(analysis.min_x), 3)
        x_hi = round(float(analysis.max_x), 3)
        y_lo = round(float(analysis.min_y), 3)
        y_hi = round(float(analysis.max_y), 3)
        w = round(max(1.0, x_hi - x_lo), 3)
        d = round(max(1.0, y_hi - y_lo), 3)
        cx = round(0.5 * (x_lo + x_hi), 3)
        cy = round(0.5 * (y_lo + y_hi), 3)
    else:
        w = round(max(40.0, analysis.max_outer_diameter * 0.78), 1)
        d = round(max(35.0, w * 0.8), 1)
        cx, cy = 0.0, 0.0
        x_lo, x_hi = round(-w / 2.0, 3), round(w / 2.0, 3)
        y_lo, y_hi = round(-d / 2.0, 3), round(d / 2.0, 3)
    z_top = round(analysis.max_z, 3)
    h = round(max(2.0, analysis.total_length), 1)
    z_stock_bot = round(z_top - h, 3)
    z_safe = round(z_top + 12.0, 3)
    # Machine up to 80% of accessible outer wall height on standard-height parts (h <= 32 mm,
    # strictly within D12 flute_length = 30 mm with >= 8 mm holder/vise clearance), while capping
    # contour depth on tall parts (h > 32 mm) so the holder never collides with top edges.
    if max(w, d) > 800.0:
        contour_depth = min(h * 0.4, 24.0)
    elif h <= 32.0:
        contour_depth = min(h * 0.80, 22.0)
    else:
        contour_depth = min(h * 0.5, 10.0)
    contour_z_bot = round(max(z_stock_bot + 0.1, z_top - contour_depth), 3)
    contour_z_step = round(max(0.5, contour_depth / (3.0 if contour_depth > 10.0 else 2.0)), 3)
    pocket_depth = min(h * 0.4, 8.0) if max(w, d) <= 800.0 else min(h * 0.35, 20.0)
    pocket_z_bot = round(max(z_stock_bot + 0.2, z_top - pocket_depth), 3)
    pocket_z_step = round(max(0.5, pocket_depth / (2.0 if max(w, d) <= 800.0 else 3.0)), 3)
    pmi = analysis.pmi
    pmi_fine = bool(
        pmi
        and pmi.has_pmi
        and (
            (pmi.finest_ra_um is not None and pmi.finest_ra_um <= 1.6)
            or (pmi.tightest_tolerance_mm is not None and pmi.tightest_tolerance_mm <= 0.05)
        )
    )
    max_span = max(w, d)
    if max_span <= 250.0:
        stepover_3d = 2.4 if pmi_fine else 4.0
        sampling_3d = 1.0
    else:
        stepover_3d = round(max(4.0, max_span / 28.0), 2)
        sampling_3d = round(max(1.0, max_span / 60.0), 2)

    # Use a proportionally sized face/endmill on large gantry parts (>600 mm) so concentric pocket
    # clearing and G-code stay compact instead of emitting tens of thousands of D12 passes.
    pocket_tool_id = "M02_ENDMILL_12"
    contour_tool_id = "M02_ENDMILL_12"
    if max_span > 600.0:
        base_em = next((t for t in tools if t.id == "M02_ENDMILL_12"), tools[0])
        big_d = round(max(50.0, min(500.0, max_span * 0.08)), 0)
        big_id = f"M_FACEMILL_{int(big_d)}"
        big_tool = base_em.model_copy(
            update={
                "id": big_id,
                "number": max((t.number for t in tools), default=5) + 1,
                "offset": max((t.offset for t in tools), default=5) + 1,
                "name": f"Facemill D{big_d:g} (Large Gantry)",
                "comment": f"FM D{big_d:g}",
                "diameter": big_d,
                "flute_length": round(max(40.0, min(h + 10.0, big_d * 0.8)), 1),
                "overall_length": round(max(90.0, big_d * 1.4), 1),
            }
        )
        tools = list(tools) + [big_tool]
        pocket_tool_id = big_id
        contour_tool_id = big_id

    ops: list[OperationSpec] = [
        OperationSpec(
            id="m_op01_contour",
            name="01 2.5D Outer Profile Contour",
            kind=OperationKind.MILL_2D_CONTOUR,
            tool_id=contour_tool_id,
            params={
                "contour": [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)],
                "side": "outside",
                "z_top": z_top,
                "z_bottom": contour_z_bot,
                "z_step": contour_z_step,
                "z_safe": z_safe,
            },
        ),
        OperationSpec(
            id="m_op02_pocket",
            name="02 2.5D Pocket Clearing",
            kind=OperationKind.MILL_2D_POCKET,
            tool_id=pocket_tool_id,
            params={
                "boundary": [
                    (round(cx - w * 0.32, 3), round(cy - d * 0.28, 3)),
                    (round(cx + w * 0.32, 3), round(cy - d * 0.28, 3)),
                    (round(cx + w * 0.32, 3), round(cy + d * 0.28, 3)),
                    (round(cx - w * 0.32, 3), round(cy + d * 0.28, 3)),
                ],
                "z_top": z_top,
                "z_bottom": pocket_z_bot,
                "z_step": pocket_z_step,
                "z_safe": z_safe,
            },
        ),
        OperationSpec(
            id="m_op03_surface",
            name="03 3D Surface DropCutter (OpenCAMLib)",
            kind=OperationKind.MILL_3D_DROPCUTTER,
            tool_id=(
                "M03_BALL_6_LONG"
                if next((t for t in tools if t.id == "M03_BALL_6"), None) is not None
                and next((t for t in tools if t.id == "M03_BALL_6")).flute_length < h + 4.0
                else "M03_BALL_6"
            ),
            params={"stepover": stepover_3d, "sampling": sampling_3d, "z_safe": z_safe},
        ),
    ]
    ball_tool = next((t for t in tools if t.id == "M03_BALL_6"), None)
    if ball_tool is not None and ball_tool.flute_length < h + 4.0:
        ball_reach = round(h + 6.0, 1)
        tools = list(tools) + [
            ball_tool.model_copy(
                update={
                    "id": "M03_BALL_6_LONG",
                    "number": max((t.number for t in tools), default=5) + 1,
                    "offset": max((t.offset for t in tools), default=5) + 1,
                    "name": f"Ball Endmill D{ball_tool.diameter:g} Long",
                    "comment": f"BALL D{ball_tool.diameter:g} L{int(math.ceil(ball_reach))}",
                    "flute_length": ball_reach,
                }
            )
        ]

    setup = SetupSpec(
        id="setup_1",
        name="Setup 1 (3-Axis Vertical Mill)",
        program_number=program_base,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=z_stock_bot, part_z_length=h),
        stock=StockSpec(kind=StockKind.BOX, width=w + 4.0, depth=d + 4.0, height=h),
        operations=ops,
    )
    meta_3x: dict[str, Any] = {}
    if pmi and pmi.has_pmi:
        meta_3x["pmi_summary"] = pmi.model_dump()
    return ProjectSpec(
        name=f"OpenCAM 3-Axis — {analysis.part_name}",
        part_file=part_file,
        machine_key=machine_key,
        postprocessor=postprocessor,
        tools=tools,
        setups=[setup],
        metadata=meta_3x,
    )


def _poly_abs_area_2d(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def _clipper_inset_largest_ring(
    pts: list[tuple[float, float]],
    inset_mm: float,
) -> list[list[float]]:
    """Inset a 2D closed polygon inward via Clipper2 and return the largest surviving ring."""
    if len(pts) < 3:
        return []
    if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3:
        pts = pts[:-1]
    if len(pts) < 3:
        return []
    if inset_mm <= 1e-4:
        return [[round(p[0], 3), round(p[1], 3)] for p in pts]
    try:
        from opencam.cam.milling import _clipper_offset_polygon

        rings = _clipper_offset_polygon(pts, -abs(inset_mm))
    except Exception:
        return []
    if not rings:
        return []
    best = max(rings, key=_poly_abs_area_2d)
    out: list[list[float]] = []
    for px, py in best:
        rx, ry = round(float(px), 3), round(float(py), 3)
        if not out or math.hypot(rx - out[-1][0], ry - out[-1][1]) > 0.15:
            out.append([rx, ry])
    if len(out) >= 4 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 0.15:
        out = out[:-1]
    return out if len(out) >= 3 else []


def _build_3plus2_face_contour(tp_feat: Any, scale: float = 0.68) -> list[list[float]]:
    """Build a clean inset 2D contour in tilted-plane (u, v) coordinates strictly inside the face boundary.

    Uses real Clipper2 inward offsetting on arbitrary concave/annular boundaries so tool paths
    never bulge outside the face perimeter.
    """
    raw = getattr(tp_feat, "contour_2d", None) or []
    if len(raw) >= 3:
        pts = [(float(p[0]), float(p[1])) for p in raw]
        if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3:
            pts = pts[:-1]
        if len(pts) >= 3:
            us = [p[0] for p in pts]
            vs = [p[1] for p in pts]
            min_span = min(max(us) - min(us), max(vs) - min(vs))
            inset_mm = max(0.25, min_span * (1.0 - scale) * 0.5)
            ring = _clipper_inset_largest_ring(pts, inset_mm)
            if len(ring) >= 3:
                return ring
            # Retry with a minimal safe margin before falling back to an empty skip
            return _clipper_inset_largest_ring(pts, min(0.25, min_span * 0.1))
    hw = round(max(4.0, min(float(tp_feat.width) * 0.34, 24.0)), 3)
    hl = round(max(4.0, min(float(tp_feat.length) * 0.34, 24.0)), 3)
    return [[-hw, -hl], [hw, -hl], [hw, hl], [-hw, hl]]


def _ray_aabb_max_exit_t(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> float:
    """Return max positive parameter t where ray (origin + t * direction) exits AABB [bmin, bmax], or 0.0 if missed."""
    t_near = -1e18
    t_far = 1e18
    for i in range(3):
        di = direction[i]
        oi = origin[i]
        if abs(di) < 1e-9:
            if oi < bmin[i] - 1e-6 or oi > bmax[i] + 1e-6:
                return 0.0
        else:
            t1 = (bmin[i] - oi) / di
            t2 = (bmax[i] - oi) / di
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_near:
                t_near = t1
            if t2 < t_far:
                t_far = t2
            if t_near > t_far + 1e-6:
                return 0.0
    return max(0.0, t_far) if t_far > 0.0 else 0.0


def _compute_tilted_stock_clearance(
    plane_origin: tuple[float, float, float],
    plane_normal: tuple[float, float, float],
    local_points_2d: list[tuple[float, float]],
    stock_bmin: tuple[float, float, float],
    stock_bmax: tuple[float, float, float],
    tool_radius_mm: float,
) -> tuple[float, float]:
    """Compute guaranteed collision-free (z_safe_local, stock_top_local) along a 3+2 tilted plane normal.

    - `z_safe_local` lies strictly beyond the supporting separating plane of all 8 stock box corners
      plus tool radius margin, mathematically guaranteeing 0 RAPID_IN_STOCK at any tilt angle (0..85 deg).
    - `stock_top_local` is the maximum positive stock thickness along +normal above the feature points.
    """
    from opencam.postprocessors.base import tilted_plane_basis

    u_vec, v_vec, n_vec = tilted_plane_basis(plane_normal)
    ox, oy, oz = plane_origin

    # Separating hyperplane over all 8 corners of the box stock
    max_corner_proj = 0.0
    for sx in (stock_bmin[0], stock_bmax[0]):
        for sy in (stock_bmin[1], stock_bmax[1]):
            for sz in (stock_bmin[2], stock_bmax[2]):
                proj = (sx - ox) * n_vec[0] + (sy - oy) * n_vec[1] + (sz - oz) * n_vec[2]
                if proj > max_corner_proj:
                    max_corner_proj = proj

    z_safe_local = round(max(35.0, max_corner_proj + tool_radius_mm + 24.0), 2)

    # Exact local stock height above the actual feature points (expanded by tool_radius)
    pts = local_points_2d or [(0.0, 0.0)]
    exp_bmin = (stock_bmin[0] - tool_radius_mm, stock_bmin[1] - tool_radius_mm, stock_bmin[2])
    exp_bmax = (stock_bmax[0] + tool_radius_mm, stock_bmax[1] + tool_radius_mm, stock_bmax[2])
    max_exit = 0.0
    for lu, lv in pts:
        pw = (
            ox + lu * u_vec[0] + lv * v_vec[0],
            oy + lu * u_vec[1] + lv * v_vec[1],
            oz + lu * u_vec[2] + lv * v_vec[2],
        )
        t_exit = _ray_aabb_max_exit_t(pw, n_vec, exp_bmin, exp_bmax)
        if t_exit > max_exit:
            max_exit = t_exit

    return z_safe_local, round(max_exit, 2)


def _build_5axis_mill_project(
    analysis: PartAnalysis,
    part_file: Optional[str],
    machine_key: str,
    postprocessor: str,
    program_base: int,
    machine: Optional[MachineProfile] = None,
) -> ProjectSpec:
    from opencam.cam.five_axis import solve_5axis_ik_within_limits

    mach = machine if machine is not None else get_machine_profile(machine_key)
    tools = default_mill_tool_library()
    w = round(max(60.0, analysis.max_outer_diameter * 1.15), 1)
    d = round(max(60.0, w), 1)
    h = round(max(2.0, analysis.total_length), 1)
    z_top = round(analysis.max_z, 3)
    z_stock_bot = round(z_top - h, 3)
    z_safe = round(z_top + 25.0, 3)
    world_z_safe = round(z_top + 32.0, 3)
    stock_w = w + 6.0
    stock_d = d + 6.0
    stock_bmin = (-stock_w * 0.5, -stock_d * 0.5, z_stock_bot)
    stock_bmax = (stock_w * 0.5, stock_d * 0.5, z_top)

    pmi = analysis.pmi
    pmi_fine = bool(
        pmi
        and pmi.has_pmi
        and (
            (pmi.finest_ra_um is not None and pmi.finest_ra_um <= 1.6)
            or (pmi.tightest_tolerance_mm is not None and pmi.tightest_tolerance_mm <= 0.05)
        )
    )

    ops: list[OperationSpec] = []
    op_num = 1

    # Auto 3+2 Multi-Face STEP Indexing: plan indexed tilted-plane operations from AFR tilted_planes & tilted_holes
    reachable_planes: list[Any] = []
    for tp_feat in analysis.tilted_planes:
        nx, ny, nz = float(tp_feat.normal[0]), float(tp_feat.normal[1]), float(tp_feat.normal[2])
        if nz < 0.05:
            continue
        _, _, _, ok_lim = solve_5axis_ik_within_limits((nx, ny, nz), mach)
        if ok_lim:
            reachable_planes.append(tp_feat)
    reachable_planes.sort(key=lambda p: (round(float(p.c_angle_deg), 1), round(float(p.tilt_angle_deg), 1)))

    reachable_holes: list[Any] = []
    for th_feat in _filter_coaxial_back_counterbores(list(analysis.tilted_holes)):
        ax, ay, az = float(th_feat.axis[0]), float(th_feat.axis[1]), float(th_feat.axis[2])
        ok_reach, _, _, _ = _is_hole_reachable_3plus2(th_feat, stock_bmin, stock_bmax, drill_diameter=8.0)
        if not ok_reach:
            continue
        _, _, _, ok_lim = solve_5axis_ik_within_limits((ax, ay, az), mach)
        if ok_lim:
            reachable_holes.append(th_feat)
    reachable_holes.sort(key=lambda h_f: (round(float(h_f.c_angle_deg), 1), round(float(h_f.tilt_angle_deg), 1)))

    mill_tool = next((t for t in tools if t.id == "M02_ENDMILL_12"), tools[0])
    drill_tool = next((t for t in tools if t.id == "M04_DRILL_8"), tools[0])

    for f_idx, tp_feat in enumerate(reachable_planes, start=1):
        # Skip simple outer-perimeter 3+2 profiling on faces containing inner island/boss cutouts
        # to avoid shearing interior raised geometry.
        if getattr(tp_feat, "has_inner_wires", False):
            continue
        face_contour = _build_3plus2_face_contour(tp_feat)
        if len(face_contour) < 3:
            continue
        us = [float(pt[0]) for pt in face_contour]
        vs = [float(pt[1]) for pt in face_contour]
        span_u = (max(us) - min(us)) if us else 0.0
        span_v = (max(vs) - min(vs)) if vs else 0.0
        min_span = min(span_u, span_v)
        # Skip degenerate slivers too tiny for endmill profiling without gouging neighbors
        if min_span < 1.2:
            continue

        # Pick a cutter sized to fit inside the face contour instead of blindly using D12
        face_tool = mill_tool
        if min_span < mill_tool.diameter * 1.25:
            target_d = round(max(0.8, min(6.0, min_span * 0.4)), 1)
            compact_id = f"M_ENDMILL_{int(round(target_d * 10))}"
            existing = next((t for t in tools if t.id == compact_id), None)
            if existing is None:
                existing = mill_tool.model_copy(
                    update={
                        "id": compact_id,
                        "number": max((t.number for t in tools), default=5) + 1,
                        "offset": max((t.offset for t in tools), default=5) + 1,
                        "name": f"Endmill D{target_d:g} (3+2 Face)",
                        "comment": f"EM D{target_d:g}",
                        "diameter": target_d,
                        "flute_length": round(max(12.0, min(40.0, max(h * 0.5, target_d * 4.0))), 1),
                        "overall_length": round(max(45.0, target_d * 8.0), 1),
                    }
                )
                tools = list(tools) + [existing]
            face_tool = existing

        # Offset contour inward by tool radius (+0.12 mm guard for discretization) via Clipper2
        # so the cutter periphery stays strictly inside concave/angled faces.
        tool_r = face_tool.diameter * 0.5
        if len(face_contour) >= 3:
            offset_ring = _clipper_inset_largest_ring(
                [(float(pt[0]), float(pt[1])) for pt in face_contour],
                tool_r + 0.12,
            )
            if not offset_ring:
                continue
            face_contour = offset_ring

        p_orig = (round(float(tp_feat.origin[0]), 3), round(float(tp_feat.origin[1]), 3), round(float(tp_feat.origin[2]), 3))
        p_norm = (round(float(tp_feat.normal[0]), 6), round(float(tp_feat.normal[1]), 6), round(float(tp_feat.normal[2]), 6))
        z_safe_loc, stock_top_loc = _compute_tilted_stock_clearance(
            p_orig,
            p_norm,
            [(pt[0], pt[1]) for pt in face_contour],
            stock_bmin,
            stock_bmax,
            tool_radius_mm=max(tool_r, 2.0),
        )
        face_z_top = round(max(2.0, stock_top_loc + 1.0), 2)
        # Skip unrealistically deep narrow cuts where cutter deflection or holder interference is guaranteed
        if face_z_top > max(16.0, face_tool.diameter * 10.0):
            continue
        if face_tool.flute_length < face_z_top + 2.0:
            if face_tool.diameter < 2.0:
                continue
            needed_fl = round(face_z_top + 4.0, 1)
            long_id = f"{face_tool.id}_FL{int(math.ceil(needed_fl))}"
            existing_long = next((t for t in tools if t.id == long_id), None)
            if existing_long is None:
                existing_long = face_tool.model_copy(
                    update={
                        "id": long_id,
                        "number": max((t.number for t in tools), default=5) + 1,
                        "offset": max((t.offset for t in tools), default=5) + 1,
                        "name": f"{face_tool.name} L{int(math.ceil(needed_fl))}",
                        "flute_length": needed_fl,
                        "overall_length": round(needed_fl + 35.0, 1),
                    }
                )
                tools = list(tools) + [existing_long]
            face_tool = existing_long
        base_step = 1.0 if pmi_fine else 2.0
        face_z_step = round(max(base_step, min(6.0, face_z_top / 4.0)), 2) if face_z_top > 6.0 else base_step
        ops.append(
            OperationSpec(
                id=f"m5_op{op_num:02d}_3plus2_face{f_idx}",
                name=(
                    f"{op_num:02d} 3+2 Indexed Face #{f_idx} "
                    f"({tp_feat.tilt_angle_deg:g}deg, C{tp_feat.c_angle_deg:g}deg)"
                ),
                kind=OperationKind.MILL_3PLUS2_INDEXED,
                tool_id=face_tool.id,
                params={
                    "feature_type": "contour",
                    "plane_normal": list(p_norm),
                    "plane_origin": list(p_orig),
                    "contour": face_contour,
                    "z_top": face_z_top,
                    "z_bottom": 0.0,
                    "z_step": face_z_step,
                    "z_safe": z_safe_loc,
                    "world_z_safe": world_z_safe,
                },
            )
        )
        op_num += 1

    for h_idx, th_feat in enumerate(reachable_holes, start=1):
        h_orig = (round(float(th_feat.x), 3), round(float(th_feat.y), 3), round(float(th_feat.z), 3))
        h_norm = (round(float(th_feat.axis[0]), 6), round(float(th_feat.axis[1]), 6), round(float(th_feat.axis[2]), 6))
        ok_reach, z_safe_loc, stock_top_loc, needed_drill_fl = _is_hole_reachable_3plus2(
            th_feat, stock_bmin, stock_bmax, drill_diameter=drill_tool.diameter
        )
        if not ok_reach:
            continue
        req_d = round(max(1.0, float(th_feat.diameter) - 0.15), 2)
        hole_tool = drill_tool
        if req_d < drill_tool.diameter - 0.05 or drill_tool.flute_length < needed_drill_fl:
            use_d = min(drill_tool.diameter, req_d)
            sized_id = f"M_DRILL_{int(round(use_d * 10))}_FL{int(math.ceil(needed_drill_fl))}"
            existing_dr = next((t for t in tools if t.id == sized_id), None)
            if existing_dr is None:
                existing_dr = drill_tool.model_copy(
                    update={
                        "id": sized_id,
                        "number": max((t.number for t in tools), default=5) + 1,
                        "offset": max((t.offset for t in tools), default=5) + 1,
                        "name": f"Drill D{use_d:g} (3+2 Hole)",
                        "comment": f"DRILL D{use_d:g}",
                        "diameter": use_d,
                        "flute_length": needed_drill_fl,
                        "overall_length": round(needed_drill_fl + 34.0, 1),
                    }
                )
                tools = list(tools) + [existing_dr]
            hole_tool = existing_dr
        # Keep G00 clearance at z_safe_loc above the full stock envelope, but set the
        # local G68.2/CYCLE800 G83 R-plane compactly (3..5 mm) above the hole entry
        # to eliminate 50..100 mm of air-pecking on large prismatic parts.
        hole_r_plane = round(min(z_safe_loc - 2.0, max(3.0, min(5.0, hole_tool.diameter * 0.5 + 1.5))), 2)
        ops.append(
            OperationSpec(
                id=f"m5_op{op_num:02d}_3plus2_hole{h_idx}",
                name=(
                    f"{op_num:02d} 3+2 Indexed Angled Hole #{h_idx} "
                    f"D{th_feat.diameter:g} ({th_feat.tilt_angle_deg:g}deg)"
                ),
                kind=OperationKind.MILL_3PLUS2_INDEXED,
                tool_id=hole_tool.id,
                params={
                    "feature_type": "drill",
                    "use_canned_cycle": True,
                    "plane_normal": list(h_norm),
                    "plane_origin": list(h_orig),
                    "hole_depth": round(max(1.0, float(th_feat.depth)), 3),
                    "r_plane": hole_r_plane,
                    "stock_top_local": round(stock_top_loc, 2),
                    "peck_q": round(min(4.0, max(1.5, float(th_feat.diameter) * 0.7)), 2),
                    "z_safe": z_safe_loc,
                    "world_z_safe": world_z_safe,
                },
            )
        )
        op_num += 1

    ext_swarf_cones = [
        c
        for c in analysis.cones
        if (not c.is_internal) and abs(c.z2 - c.z1) >= 10.0 and max(c.d1, c.d2) >= 20.0
    ]

    # Fallback single tilted pocket only when no real steep/underside planes or
    # horizontal/underside holes were filtered out; downstream BVH safety filter in
    # OpenCAMService verifies it never gouges the real B-Rep part.
    has_indexed_features = bool(ops)
    has_steep_or_underside_planes = bool(analysis.tilted_planes) and all(
        float(tp.tilt_angle_deg) > 75.0 or float(tp.normal[2]) < 0.05
        for tp in analysis.tilted_planes
    )
    has_unreached_holes_only = (
        not analysis.tilted_planes
        and bool(analysis.tilted_holes)
        and all(float(th.axis[2]) < 0.05 for th in analysis.tilted_holes)
    )
    if not has_indexed_features and not has_steep_or_underside_planes and not has_unreached_holes_only:
        fb_orig = (0.0, 0.0, round(z_top, 2))
        fb_norm = (0.0, 0.5, 0.866025)
        fb_contour = [(-12.0, -12.0), (12.0, -12.0), (12.0, 12.0), (-12.0, 12.0)]
        fb_z_safe, fb_stock_top = _compute_tilted_stock_clearance(
            fb_orig, fb_norm, fb_contour, stock_bmin, stock_bmax, tool_radius_mm=6.0
        )
        fb_z_top = round(max(2.0, fb_stock_top + 1.0), 2)
        ops.append(
            OperationSpec(
                id=f"m5_op{op_num:02d}_3plus2",
                name=f"{op_num:02d} 3+2 Indexed Tilted Plane Pocket",
                kind=OperationKind.MILL_3PLUS2_INDEXED,
                tool_id="M02_ENDMILL_12",
                params={
                    "plane_normal": list(fb_norm),
                    "plane_origin": list(fb_orig),
                    "contour": fb_contour,
                    "z_top": fb_z_top,
                    "z_bottom": 0.0,
                    "z_step": round(max(2.0, fb_z_top / 4.0), 2),
                    "z_safe": max(24.0, fb_z_safe),
                    "world_z_safe": world_z_safe,
                },
            )
        )
        op_num += 1

    ops.append(
        OperationSpec(
            id=f"m5_op{op_num:02d}_surface_rtcp",
            name=f"{op_num:02d} 5-Axis Simultaneous RTCP Surface Finish",
            kind=OperationKind.MILL_5AXIS_SURFACE,
            tool_id="M03_BALL_6",
            params={
                "lead_deg": 10.0,
                "tilt_deg": 3.0,
                "u_steps": 20 if pmi_fine else 14,
                "v_steps": 12 if pmi_fine else 8,
                "dome_radius": round(min(w, d) * 0.35, 2),
                "dome_height": round(min(12.0, h * 0.35), 2),
                "z_base": round(z_top, 2),
                "z_safe": z_safe,
            },
        )
    )
    op_num += 1
    if ext_swarf_cones:
        sc = max(ext_swarf_cones, key=lambda c: abs(c.z2 - c.z1) * max(c.d1, c.d2))
        if sc.z1 <= sc.z2:
            sc_z_bot, sc_r_bot = float(sc.z1), float(sc.d1) * 0.5
            sc_z_top, sc_r_top = float(sc.z2), float(sc.d2) * 0.5
        else:
            sc_z_bot, sc_r_bot = float(sc.z2), float(sc.d2) * 0.5
            sc_z_top, sc_r_top = float(sc.z1), float(sc.d1) * 0.5
        sc_h = max(sc_z_top - sc_z_bot, 1e-6)
        # Stay 2 mm clear of the lower cone base shoulder and trim flush at top edge
        trim_bot = min(2.0, sc_h * 0.1)
        t_bot = trim_bot / sc_h
        r_bot_eff = sc_r_bot + (sc_r_top - sc_r_bot) * t_bot
        z_bot_eff = sc_z_bot + trim_bot
        # Ensure flute/stickout clears the tapered cone shoulder and holder overhang
        dr_cone = abs(r_bot_eff - sc_r_top)
        dz_cone = max(sc_z_top - z_bot_eff, 1e-6)
        rule_len = math.hypot(dr_cone, dz_cone)
        tilt_tan = dr_cone / dz_cone if r_bot_eff > sc_r_top else 0.0
        swarf_tool_id = mill_tool.id
        min_flute = round(rule_len + 16.0 * tilt_tan + 4.0, 1)
        if mill_tool.flute_length < min_flute:
            swarf_tool = mill_tool.model_copy(
                update={
                    "id": "M05_ENDMILL_12_LONG",
                    "number": max((t.number for t in tools), default=4) + 1,
                    "offset": max((t.offset for t in tools), default=4) + 1,
                    "name": f"Endmill D{mill_tool.diameter:g} Long Swarf",
                    "comment": f"D{mill_tool.diameter:g} L{int(math.ceil(min_flute))} SWARF",
                    "flute_length": min_flute,
                }
            )
            tools = list(tools) + [swarf_tool]
            swarf_tool_id = swarf_tool.id
        ops.append(
            OperationSpec(
                id=f"m5_op{op_num:02d}_swarf",
                name=f"{op_num:02d} 5-Axis Swarf Flank Milling",
                kind=OperationKind.MILL_5AXIS_SWARF,
                tool_id=swarf_tool_id,
                params={
                    "steps": 96 if pmi_fine else 72,
                    "bottom_radius": round(r_bot_eff, 2),
                    "top_radius": round(sc_r_top, 2),
                    "z_bottom": round(z_bot_eff, 2),
                    "z_top": round(sc_z_top, 2),
                    "z_safe": z_safe,
                },
            )
        )
    setup = SetupSpec(
        id="setup_1",
        name="Setup 1 (5-Axis 3+2 Indexed & Simultaneous RTCP)",
        program_number=program_base,
        wcs=WorkpieceCoordinateSystem(code="G54", origin_z=z_stock_bot, part_z_length=h),
        stock=StockSpec(kind=StockKind.BOX, width=w + 6.0, depth=d + 6.0, height=h),
        operations=ops,
    )
    meta_5x: dict[str, Any] = {
        "afr_summary": {
            "total_length": analysis.total_length,
            "max_od": analysis.max_outer_diameter,
            "tilted_planes": len(analysis.tilted_planes),
            "tilted_holes": len(analysis.tilted_holes),
            "indexed_3plus2_faces": len(reachable_planes),
            "indexed_3plus2_holes": len(reachable_holes),
            "pmi_detected": bool(pmi and pmi.has_pmi),
        }
    }
    if pmi and pmi.has_pmi:
        meta_5x["pmi_summary"] = pmi.model_dump()
    return ProjectSpec(
        name=f"OpenCAM 5-Axis — {analysis.part_name}",
        part_file=part_file,
        machine_key=machine_key,
        postprocessor=postprocessor,
        tools=tools,
        setups=[setup],
        metadata=meta_5x,
    )
