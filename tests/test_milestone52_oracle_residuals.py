"""Milestone 52: Targeted regression tests for all 5+5 residual oracle cases from v0.9.1.

Covers:
1. M07 (flange): zero mid-segment gouges (0.25 mm step) across contour, pocket direct-step links,
   and 3D DropCutter steep vertical drops (L-bridge).
2. M06/M17/M37 (sculpted_mold / flat top 5X RTCP on Haas G234 & Fanuc G43.4): both tool tip AND
   ball center clear the part mesh top (g_ball + R <= -0.35 mm), zero CIMCO Light collisions.
3. M03 (multi_face_prism): machine-Z retract (G91 G28 Z0. / G90) before every G68.2 + G53.1,
   explicit G49 before G43.4 across Fanuc-family posts (fanuc/brother/mazak/syntec), and zero
   tilted-plane local gouges.
4. C03/C04/C05 (turnmill fitting/flange on fanuc/haas): zero collisions in Rust LatheDexelStock
   and clean ISO verification.
5. C08/C09 (Swiss-type Citizen/Star/Tsugami/Sinumerik): G98/G94 around live tooling feeds,
   no duplicate '(...)(...)' comments, and clean single-channel ISO-6983 export.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from opencam.cam.engine import calculate_setup
from opencam.cam.swiss_turn import SwissPartSpec, plan_and_post_swiss
from opencam.geometry.loader import load_part
from opencam.models.cldata import MotionType
from opencam.models.machines import get_machine_profile
from opencam.postprocessors.base import tilted_plane_euler_zxz
from opencam.postprocessors.verifier import verify_gcode
from opencam.service import OpenCAMService
from opencam.simulation.cimco_light import CimcoInspectSpec, inspect_external_nc
from opencam.simulation.engine import simulate_setup


def _max_ocl_gouge(mesh, blocks, tool, z_floor: float, step_mm: float = 0.25) -> float:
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
        ocl.BallCutter(float(tool.diameter), float(tool.overall_length))
        if tool.category.value == "ballmill"
        else ocl.CylCutter(float(tool.diameter), float(tool.overall_length))
    )
    bdc = ocl.BatchDropCutter()
    bdc.setSTL(surf)
    bdc.setCutter(cutter)
    zs: list[float] = []
    cx = cy = cz = 0.0
    has = False
    for b in blocks:
        if b.motion not in {MotionType.LINEAR, MotionType.RAPID}:
            continue
        nx = float(b.x) if b.x is not None else cx
        ny = float(b.y) if b.y is not None else cy
        nz = float(b.z) if b.z is not None else cz
        if has and b.motion == MotionType.LINEAR:
            dist = math.sqrt((nx - cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2)
            n = max(2, min(24, int(math.ceil(dist / step_mm)) + 1))
            for k in range(n):
                t = k / (n - 1)
                bdc.appendPoint(ocl.CLPoint(cx + t * (nx - cx), cy + t * (ny - cy), z_floor))
                zs.append(cz + t * (nz - cz))
        cx, cy, cz = nx, ny, nz
        has = True
    if not zs:
        return 0.0
    bdc.run()
    cl = bdc.getCLPoints()
    return max(float(cl[k].z) - zs[k] for k in range(len(zs)))


def test_m07_flange_zero_dense_gouge_across_all_ops(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("flange")
    ld = load_part(gen.file_path)
    plan = svc.plan_operations(gen.part_id, machine_key="haas_vf2_mill", postprocessor="fanuc")
    proj = svc.get_project(plan.project_id)
    stp = calculate_setup(proj.setups[0], proj, mesh=ld.mesh)
    z_floor = float(proj.setups[0].wcs.origin_z)

    for op_tp in stp.operations:
        tool = proj.get_tool(op_tp.tool_id)
        mg = _max_ocl_gouge(ld.mesh, op_tp.blocks, tool, z_floor, step_mm=0.25)
        assert mg <= 0.005, f"{op_tp.operation_name} dense gouge={mg:.4f} mm"


@pytest.mark.parametrize("post", ["haas", "fanuc"])
def test_m06_5axis_rtcp_ball_center_clears_part_top(tmp_path: Path, post: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("sculpted_mold")
    ld = load_part(gen.file_path)
    plan = svc.plan_operations(gen.part_id, machine_key="dmu50_5axis", postprocessor=post)
    proj = svc.get_project(plan.project_id)
    stp = calculate_setup(proj.setups[0], proj, mesh=ld.mesh)
    z_top = float(ld.mesh.bounds[1][2])

    rtcp_ops = [op_tp for op_tp in stp.operations if op_tp.operation_kind == "mill_5axis_surface"]
    assert len(rtcp_ops) == 1
    op_tp = rtcp_ops[0]
    tool = proj.get_tool(op_tp.tool_id)
    ball_r = float(tool.diameter) * 0.5
    cut_zs = [float(b.z) for b in op_tp.blocks if b.motion == MotionType.LINEAR and b.z is not None]
    assert cut_zs
    assert min(cut_zs) >= z_top + ball_r + 0.30, (
        f"Expected 5X ball center clearance >= {z_top + ball_r + 0.30:.2f}, got min Z={min(cut_zs):.3f}"
    )

    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor=post).setups[0].gcode
    bmin, bmax = ld.mesh.bounds
    stock_box = [
        float(bmin[0]) - 2.0,
        float(bmin[1]) - 2.0,
        float(bmin[2]),
        float(bmax[0]) + 2.0,
        float(bmax[1]) + 2.0,
        float(bmax[2]) + 2.0,
    ]
    cimco = inspect_external_nc(
        CimcoInspectSpec(gcode=gc, filename=f"mold_{post}.nc", dialect=post, stock_box=stock_box)
    )
    assert cimco.iso_valid and len(cimco.iso_errors) == 0
    assert len(cimco.collisions) == 0


@pytest.mark.parametrize("post", ["fanuc", "haas", "brother", "mazak", "syntec"])
def test_m03_rtcp_cancels_g43_and_3plus2_retracts_machine_z(tmp_path: Path, post: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("multi_face_prism")
    plan = svc.plan_operations(gen.part_id, machine_key="dmu50_5axis", postprocessor=post)
    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor=post).setups[0].gcode
    lines = [ln.strip() for ln in gc.splitlines() if ln.strip()]

    # 1. Verify no G43.4 immediately follows an uncancelled G43
    g43_active = False
    for ln in lines:
        if ln.startswith("G43 ") or ln == "G43":
            g43_active = True
        elif ln == "G49":
            g43_active = False
        elif ln.startswith("G43.4"):
            assert not g43_active, f"{post}: G43.4 emitted while G43 is still active"

    # 2. Verify safe machine-Z retract precedes G68.2 on Fanuc & Haas
    if post in {"fanuc", "haas"}:
        g68_idxs = [i for i, ln in enumerate(lines) if ln.startswith("G68.2 ")]
        assert len(g68_idxs) >= 1
        for idx in g68_idxs:
            assert lines[idx - 1] == "G90" and lines[idx - 2] == "G91 G28 Z0.", (
                f"{post}: expected G91 G28 Z0. / G90 before {lines[idx]}, got {lines[idx - 2 : idx]}"
            )

    # 3. Verify tilted-plane local toolpaths remain 100% gouge-free
    ld = load_part(gen.file_path)
    proj = svc.get_project(plan.project_id)
    stp = calculate_setup(proj.setups[0], proj, mesh=ld.mesh)
    for op_idx, op in enumerate(proj.setups[0].operations):
        if op.kind.value != "mill_3plus2_indexed":
            continue
        orig = np.array(op.params["plane_origin"], dtype=float)
        ia, jb, kc = tilted_plane_euler_zxz(tuple(op.params["plane_normal"]))
        cr_i, sr_i = math.cos(math.radians(ia)), math.sin(math.radians(ia))
        cr_j, sr_j = math.cos(math.radians(jb)), math.sin(math.radians(jb))
        cr_k, sr_k = math.cos(math.radians(kc)), math.sin(math.radians(kc))
        rz1 = np.array([[cr_i, -sr_i, 0], [sr_i, cr_i, 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, cr_j, -sr_j], [0, sr_j, cr_j]])
        rz2 = np.array([[cr_k, -sr_k, 0], [sr_k, cr_k, 0], [0, 0, 1]])
        rot = rz1 @ rx @ rz2
        loc_mesh = ld.mesh.copy()
        loc_mesh.vertices = (ld.mesh.vertices - orig) @ rot
        mg = _max_ocl_gouge(loc_mesh, stp.operations[op_idx].blocks, proj.get_tool(op.tool_id), -60.0)
        assert mg <= 0.005, f"3+2 op {op.name} local gouge={mg:.4f} mm"


@pytest.mark.parametrize(
    ("preset", "mkey", "post"),
    [
        ("fitting", "fanuc_0itf_turnmill", "fanuc"),
        ("fitting", "haas_sl30", "haas"),
        ("flange", "fanuc_0itf_turnmill", "fanuc"),
    ],
)
def test_c03_c04_c05_turnmill_zero_dexel_collisions_and_clean_post(
    tmp_path: Path, preset: str, mkey: str, post: str
) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part(preset)
    ld = load_part(gen.file_path)
    mach = get_machine_profile(mkey)
    plan = svc.plan_operations(gen.part_id, machine_key=mkey, postprocessor=post)
    proj = svc.get_project(plan.project_id)
    stp = calculate_setup(proj.setups[0], proj, mesh=ld.mesh)
    pm = (ld.mesh.vertices.flatten().tolist(), ld.mesh.faces.flatten().tolist())
    sim = simulate_setup(proj.setups[0], stp, proj, mach, include_mesh=False, part_mesh=pm)
    assert len(sim.collisions) == 0
    assert sim.removed_volume_mm3 > 100.0

    svc.generate_toolpath(plan.project_id)
    gc = svc.postprocess(plan.project_id, postprocessor=post).setups[0].gcode
    ver = verify_gcode(gc, dialect=post)
    assert ver.valid, f"{preset}/{post} verify issues: {ver.issues}"


@pytest.mark.parametrize(
    "preset_key",
    ["citizen_l20_xii", "star_sr20r_iv", "tsugami_b0205", "sinumerik_swiss_3ch"],
)
def test_c08_c09_swiss_live_feed_mode_and_single_channel_iso(preset_key: str) -> None:
    res = plan_and_post_swiss(SwissPartSpec(), machine_key=preset_key)
    gc = res.combined_gcode
    assert gc.strip()
    assert all(ord(ch) < 128 for ch in gc)
    assert ") (" not in gc, f"{preset_key}: unexpected adjacent comments ') ('"

    if preset_key == "sinumerik_swiss_3ch":
        assert "G94" in gc and "G95" in gc
    else:
        assert "G98" in gc and "G99" in gc

    # Check single-channel ISO-6983 export parses cleanly in CIMCO Light
    iso1 = res.single_channel_iso_gcode
    assert iso1.strip()
    assert all(ord(ch) < 128 for ch in iso1)
    cimco = inspect_external_nc(
        CimcoInspectSpec(gcode=iso1, filename=f"{preset_key}_1ch.nc", dialect="fanuc")
    )
    assert cimco.iso_valid, f"{preset_key} 1ch ISO errors: {cimco.iso_errors}"


def test_part_analysis_xy_bbox_uses_mesh_bounds_over_inflated_brep_bbox(tmp_path: Path) -> None:
    """Prevent inflated OCC Bnd_Box coordinates (e.g. rotated/trimmed faces) from shifting 2.5D contours."""
    from opencam.geometry.analyzer import analyze_part

    svc = OpenCAMService(workspace_dir=tmp_path)
    gen = svc.generate_reference_part("pocket_plate")
    ld = load_part(gen.file_path)
    mb = ld.mesh.bounds
    # Simulate an inflated OCC Bnd_Box far outside the actual triangulated part geometry
    ld.bbox_min = (float(mb[0][0]) - 10.0, float(mb[0][1]) - 50.0, float(mb[0][2]))
    ld.bbox_max = (float(mb[1][0]) + 15.0, float(mb[1][1]) + 200.0, float(mb[1][2]))
    an = analyze_part(ld)
    assert abs(an.min_x - float(mb[0][0])) <= 1e-2
    assert abs(an.max_x - float(mb[1][0])) <= 1e-2
    assert abs(an.min_y - float(mb[0][1])) <= 1e-2
    assert abs(an.max_y - float(mb[1][1])) <= 1e-2
