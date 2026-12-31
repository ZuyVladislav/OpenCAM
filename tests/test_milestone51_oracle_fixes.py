"""Milestone 51 PR 2: Regression tests for live CNC oracle fixes.

Covers:
1. Exact PartAnalysis XY bounding box (min_x/max_x/min_y/max_y) and gouge-free 2.5D outer contour.
2. 3D mesh gouge-guard on 2.5D contour, 2.5D pocket clearing, and 3D DropCutter (including vertical walls).
3. Safe XYZ positioning after 3+2 tilted working plane activation (G68.2 + G53.1).
4. Strict ISO-6983 ASCII G-code comments in Swiss-Type multi-channel programs while preserving RU UI labels.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opencam.cam.engine import calculate_setup
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss
from opencam.geometry.analyzer import analyze_part
from opencam.geometry.loader import load_part
from opencam.models.cldata import MotionType
from opencam.service import OpenCAMService


def _check_ball_or_cyl_mid_segment_gouges(
    mesh,
    blocks,
    *,
    tool_diameter: float,
    overall_length: float,
    is_ball: bool,
    z_floor: float,
) -> float:
    from opencamlib import ocl

    surf = ocl.STLSurf()
    verts = mesh.vertices
    for f in mesh.faces:
        surf.addTriangle(
            ocl.Triangle(
                ocl.Point(float(verts[f[0]][0]), float(verts[f[0]][1]), float(verts[f[0]][2])),
                ocl.Point(float(verts[f[1]][0]), float(verts[f[1]][1]), float(verts[f[1]][2])),
                ocl.Point(float(verts[f[2]][0]), float(verts[f[2]][1]), float(verts[f[2]][2])),
            )
        )
    cutter = (
        ocl.BallCutter(float(tool_diameter), float(overall_length))
        if is_ball
        else ocl.CylCutter(float(tool_diameter), float(overall_length))
    )
    segs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    cx = cy = cz = 0.0
    has_pos = False
    for b in blocks:
        if b.motion not in {MotionType.LINEAR, MotionType.RAPID}:
            continue
        nx = float(b.x) if b.x is not None else cx
        ny = float(b.y) if b.y is not None else cy
        nz = float(b.z) if b.z is not None else cz
        if has_pos and b.motion == MotionType.LINEAR:
            segs.append(((cx, cy, cz), (nx, ny, nz)))
        cx, cy, cz = nx, ny, nz
        has_pos = True
    if not segs:
        return 0.0
    bdc = ocl.BatchDropCutter()
    bdc.setSTL(surf)
    bdc.setCutter(cutter)
    zs_interp: list[float] = []
    for p0, p1 in segs:
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            mx = p0[0] + t * (p1[0] - p0[0])
            my = p0[1] + t * (p1[1] - p0[1])
            mz = p0[2] + t * (p1[2] - p0[2])
            bdc.appendPoint(ocl.CLPoint(mx, my, float(z_floor)))
            zs_interp.append(mz)
    bdc.run()
    cl = bdc.getCLPoints()
    max_g = 0.0
    for k, mz in enumerate(zs_interp):
        g = float(cl[k].z) - mz
        if g > max_g:
            max_g = g
    return max_g


def test_part_analysis_exposes_exact_xy_bbox_and_contour_never_gouges(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("pocket_plate")
    loaded = load_part(gen.file_path)
    an = analyze_part(loaded)

    assert abs(an.min_x - (-50.0)) <= 0.05
    assert abs(an.max_x - 50.0) <= 0.05
    assert abs(an.min_y - (-40.0)) <= 0.05
    assert abs(an.max_y - 40.0) <= 0.05

    plan = svc.plan_operations(gen.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    proj = svc.get_project(plan.project_id)
    contour_op = proj.setups[0].operations[0]
    xs = [pt[0] for pt in contour_op.params["contour"]]
    ys = [pt[1] for pt in contour_op.params["contour"]]
    assert min(xs) <= -50.0 + 1e-3 and max(xs) >= 50.0 - 1e-3
    assert min(ys) <= -40.0 + 1e-3 and max(ys) >= 40.0 - 1e-3


@pytest.mark.parametrize("preset", ["pocket_plate", "sculpted_mold", "flange"])
def test_3axis_mill_ops_zero_mid_segment_gouge(tmp_path: Path, preset: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part(preset)
    loaded = load_part(gen.file_path)
    plan = svc.plan_operations(gen.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    proj = svc.get_project(plan.project_id)
    setup_tp = calculate_setup(proj.setups[0], proj, mesh=loaded.mesh)
    z_floor = float(proj.setups[0].wcs.origin_z)

    for op_tp in setup_tp.operations:
        tool = proj.get_tool(op_tp.tool_id)
        max_gouge = _check_ball_or_cyl_mid_segment_gouges(
            loaded.mesh,
            op_tp.blocks,
            tool_diameter=tool.diameter,
            overall_length=tool.overall_length,
            is_ball=(tool.category.value == "ballmill"),
            z_floor=z_floor,
        )
        assert max_gouge <= 0.01, f"{preset} / {op_tp.operation_name} mid-segment gouge={max_gouge:.4f} mm"


def test_3plus2_tilted_plane_positions_xyz_together_after_g53_1(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("multi_face_prism")
    plan = svc.plan_operations(gen.part_id, machine_key="dmu50_5axis", postprocessor="fanuc")
    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor="fanuc").setups[0].gcode
    lines = [ln.strip() for ln in gc.splitlines() if ln.strip()]
    g53_indices = [i for i, ln in enumerate(lines) if ln == "G53.1"]
    assert len(g53_indices) >= 1
    for idx in g53_indices:
        nxt = lines[idx + 1]
        nxt2 = lines[idx + 2] if idx + 2 < len(lines) else ""
        safe_z_then_xy = nxt.startswith("G00 Z") and ("X" in nxt2 and "Y" in nxt2)
        safe_xyz = nxt.startswith("G00 ") and "X" in nxt and "Y" in nxt and "Z" in nxt
        assert safe_z_then_xy or safe_xyz, (
            f"Expected safe Z->XY or XYZ rapid immediately after G53.1, got: {nxt} / {nxt2}"
        )


@pytest.mark.parametrize(
    "preset_key",
    ["citizen_l20_xii", "star_sr20r_iv", "tsugami_b0205", "sinumerik_swiss_3ch"],
)
def test_swiss_gcode_comments_are_strict_iso6983_ascii(preset_key: str) -> None:
    res = plan_and_post_swiss(SwissPartSpec(), machine_key=preset_key)
    assert res.combined_gcode.strip()
    non_ascii = [ch for ch in res.combined_gcode if ord(ch) >= 128]
    assert not non_ascii, f"Non-ASCII characters found in {preset_key} G-code: {set(non_ascii)}"
    assert any(any(ord(c) >= 128 for c in b.label) for b in res.sync_barriers)
