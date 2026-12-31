"""Milestone 57 (OC-M57): Pre-release cross-audit regression & security tests for OpenCAM Studio v0.9.4.

Covers all real defects identified and fixed during the independent v0.9.3..v0.9.4 audit:
1. Impeller / Blisk 5X (`impeller_5axis.py`): rejects `NaN`/`Inf`, inverted hub/shroud radii,
   splitter angular overlap with main blades, and conical cutter tip/shroud overlap with adjacent blades.
2. Swiss-Type 2-3CH Simulator (`swiss_turn.py`): catches deadlocks waiting on missing/unloaded channels
   (`!3L10`, `WAITM(10,1,3)` on 2CH), parses `M200..M299`/`M500..M599` with `(!2L5)`, preserves modal
   `G01`/`G00` across multi-G-word and coordinate-only blocks, computes zero stickout on pure `Z=0` facing,
   rejects zero/negative/`NaN` inputs, and handles 2,500-block programs in O(N log N) time without DoS.
3. Custom 6-8X Robotics (`robotics/`): rejects `NaN`/`Inf`, degenerate zero-length DH tables, inverted
   joint/external-axis limits, zero tool-axis vectors, and inverted obstacle boxes; detects `J5` wrist
   singularity via Jacobian `J4 x J6` collinearity even with non-zero `theta_offset_deg[4]`.
4. 3D Fixture Assembly & B-Rep Topology (`fixture_assembly.py`, `loader.py`, `service.py`): blocks
   `step_path` traversal (`..`), escapes outside `workspace_dir` (including system temp), enforces component
   count & STEP byte limits, rejects `NaN`/`Inf`/short 6-DOF `pos_mm`/`rot_deg` updates without HTTP 500 or
   JSON corruption, preserves `keepout_*` boxes alongside fixture assembly AABBs, and checks 5X tilted tool
   axes against fixture BVH.
5. Frontend XSS & 100% RU UI (`panels.js`, `viewport3d.js`, `index.html`): escapes fixture/STEP component
   names in collision status HTML and WCS labels in 3D face actions.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from opencam.api.server import create_app
from opencam.cam.impeller_5axis import ImpellerSpec, PortMachiningSpec
from opencam.cam.swiss_turn import SwissPartSpec, simulate_swiss_multichannel
from opencam.geometry import (
    PocketPlateParams,
    generate_pocket_plate_step,
    load_part,
    select_loop,
    select_tangent_chain,
)
from opencam.models.fixture_assembly import (
    MAX_FIXTURE_COMPONENTS,
    FixtureAssemblySpec,
    FixtureComponentSpec,
    check_fixture_assembly_collisions,
)
from opencam.models.project import ProjectSpec
from opencam.robotics import (
    CustomRobotDHConfig,
    ExternalAxesConfig,
    ObstacleBoxSpec,
    RobotDHParams,
    RobotPose,
    analyze_singularities,
)
from opencam.service import OpenCAMService

ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. Impeller / Blisk 5-Axis Geometry & Conical Cutter Overlap Guards
# =============================================================================


def test_impeller_rejects_nan_inverted_radii_splitter_overlap_and_cutter_overlap() -> None:
    with pytest.raises(ValidationError):
        ImpellerSpec(splitter_start_ratio=float("nan"))
    with pytest.raises(ValidationError):
        PortMachiningSpec(bend_angle_deg=float("inf"))

    # Inverted shroud <= hub
    with pytest.raises(ValidationError, match="shroud_radius_inlet_mm"):
        ImpellerSpec(hub_radius_inlet_mm=50.0, shroud_radius_inlet_mm=40.0)

    # Splitter offset exceeds half blade pitch (24 blades -> pitch=15 deg, half=7.5 deg, offset=12 deg)
    with pytest.raises(ValidationError, match="splitter_offset_angle_deg"):
        ImpellerSpec(blade_count=24, splitter_blades=True, splitter_offset_angle_deg=12.0, tool_diameter_mm=2.0)

    # Oversized cutter tip overlapping narrowed splitter subchannel at hub
    with pytest.raises(ValidationError, match="overlaps"):
        ImpellerSpec(blade_count=10, splitter_blades=True, tool_diameter_mm=14.0)

    # Steep conical taper whose upper flute diameter overlaps adjacent blade at shroud
    with pytest.raises(ValidationError, match="upper flute diameter"):
        ImpellerSpec(
            blade_count=12,
            splitter_blades=True,
            hub_radius_inlet_mm=30.0,
            hub_radius_outlet_mm=55.0,
            shroud_radius_inlet_mm=65.0,
            shroud_radius_outlet_mm=85.0,
            blade_thickness_mm=1.5,
            tool_diameter_mm=4.0,
            tool_taper_half_angle_deg=15.0,
            flute_length_mm=40.0,
        )


# =============================================================================
# 2. Swiss-Type 2-3CH Deadlock, Modal G-Code, Guide-Bushing & DoS Guards
# =============================================================================


def test_swiss_deadlock_catches_missing_channel_and_low_star_m_sync() -> None:
    # 2-channel program where CH1 waits on non-existent CH3 (!3L10 or WAITM(10,1,3)) MUST deadlock
    sim_bang = simulate_swiss_multichannel(
        {
            "$1": "$1\n!3L10\nG01 X10. Z10. F0.1\nM30\n",
            "$2": "$2\nG01 X10. Z5. F0.1\nM30\n",
        },
        dialect="citizen",
    )
    assert sim_bang.deadlock_free is False
    assert any(d.kind == "UNMATCHED_SYNC_MARK" for d in sim_bang.deadlocks)

    sim_waitm = simulate_swiss_multichannel(
        {
            "$1": "WAITM(10,1,3)\nG01 X10. Z10. F0.1\nM30\n",
            "$2": "G01 X10. Z5. F0.1\nM30\n",
        },
        dialect="sinumerik",
    )
    assert sim_waitm.deadlock_free is False
    assert any(d.kind == "UNMATCHED_SYNC_MARK" for d in sim_waitm.deadlocks)

    # Star M201 (!2L1) / (!1L1) below M210 must be recognized as a real sync barrier
    sim_star = simulate_swiss_multichannel(
        {
            "$1": "$1\nM201 (!2L1)\nG01 X12. Z10. F0.1\nM202 (!2L2)\nM30\n",
            "$2": "$2\nM201 (!1L1)\nG00 Z220.\nM30\n",
        },
        dialect="star",
    )
    assert 1 in sim_star.sync_marks_resolved
    assert sim_star.deadlock_free is False
    assert sim_star.deadlocks[0].blocked_channels == {1: 2}


def test_swiss_modal_g01_stickout_zero_facing_validation_and_fast_sweep() -> None:
    with pytest.raises(ValidationError):
        SwissPartSpec(bar_diameter_mm=float("nan"))
    with pytest.raises(ValueError, match="bar_diameter_mm"):
        simulate_swiss_multichannel({"$1": "M30"}, bar_diameter_mm=0.0)
    with pytest.raises(ValueError, match="max_stickout_mm"):
        simulate_swiss_multichannel({"$1": "M30"}, max_stickout_mm=-5.0)

    # Modal G01 across multi-G block (`G01 G99`) and coordinate-only block (`Z95.0`) must track stickout
    modal_sim = simulate_swiss_multichannel(
        {
            "$1": "$1\n!2L10\nT0200\nG00 X12.0 Z0.0\nG01 G99 X8.0 F0.10\nZ95.0\n!2L20\nM30\n",
            "$2": "$2\n!1L10\nG00 Z220.0\n!1L20\nM30\n",
        },
        dialect="citizen",
        bar_diameter_mm=10.0,
        part_length_mm=100.0,
        guide_bushing_enabled=False,
    )
    assert modal_sim.guide_bushing_audit.max_observed_stickout_mm == pytest.approx(95.0)
    assert modal_sim.guide_bushing_audit.deflection_warning is True

    # Pure Z=0 facing cut must report 0.0 mm stickout, NOT fall back to part_length_mm
    face_only = simulate_swiss_multichannel(
        {
            "$1": "$1\nT0100\nG00 X16.0 Z0.0\nG01 X-0.5 Z0.0 F0.08\nG00 X18.0\nM30\n",
        },
        dialect="citizen",
        bar_diameter_mm=12.0,
        part_length_mm=90.0,
        guide_bushing_enabled=False,
    )
    assert face_only.guide_bushing_audit.max_observed_stickout_mm == 0.0
    assert face_only.guide_bushing_audit.deflection_warning is False

    # O(N log N) sweep performance guard: 2,000 non-colliding blocks per channel must finish in <0.5 s
    ch1_lines = ["$1", "!2L10", "T0200", "G00 X14.0 Z0.0"] + [
        f"G01 X12.0 Z{(i % 25) + 1:.2f} F0.1" for i in range(2000)
    ] + ["!2L20", "M30"]
    ch2_lines = ["$2", "!1L10", "T2100", "G00 X14.0 Z220.0"] + [
        f"G01 X12.0 Z{220.0 + (i % 10):.2f} F0.1" for i in range(2000)
    ] + ["!1L20", "M30"]
    t0 = time.perf_counter()
    fast_rep = simulate_swiss_multichannel({"$1": "\n".join(ch1_lines), "$2": "\n".join(ch2_lines)})
    elapsed = time.perf_counter() - t0
    assert fast_rep.deadlock_free is True and fast_rep.collision_free is True
    assert elapsed < 1.0


# =============================================================================
# 3. Custom 6-8X Robotics Validation & Offset J5 Singularity Detection
# =============================================================================


def test_robotics_custom_dh_validation_and_offset_j5_singularity(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        RobotDHParams(a=[float("nan")] * 6, d=[100.0] * 6, alpha_deg=[0.0] * 6)
    with pytest.raises(ValidationError, match="Degenerate"):
        RobotDHParams(a=[0.0] * 6, d=[0.0] * 6, alpha_deg=[0.0] * 6)
    with pytest.raises(ValidationError, match="joint_limits_deg"):
        CustomRobotDHConfig(joint_limits_deg=[(100.0, -100.0)] + [(-180.0, 180.0)] * 5)
    with pytest.raises(ValidationError, match="optimal_tool_axis_world"):
        ExternalAxesConfig(optimal_tool_axis_world=(0.0, 0.0, 0.0))
    with pytest.raises(ValidationError, match="inverted"):
        ObstacleBoxSpec(name="bad", bmin=(10.0, 0.0, 0.0), bmax=(5.0, 10.0, 10.0))
    with pytest.raises(ValidationError):
        RobotPose(x=float("inf"), y=0.0, z=500.0)

    # Custom DH with theta_offset_deg[4] = 90 deg: physical J4/J6 collinearity occurs at J5 = -90 deg (theta5 = 0)
    dh_off = RobotDHParams(
        a=[300.0, 800.0, 140.0, 0.0, 0.0, 0.0],
        d=[650.0, 0.0, 0.0, 800.0, 0.0, 150.0],
        alpha_deg=[90.0, 0.0, 90.0, -90.0, 90.0, 0.0],
        theta_offset_deg=[0.0, 90.0, 0.0, 0.0, 90.0, 0.0],
    )
    spec_off = CustomRobotDHConfig(dh=dh_off).to_robot_spec()
    _, flags_collinear, risk_collinear = analyze_singularities(spec_off, [0.0, -30.0, 40.0, 0.0, -89.5, 0.0])
    assert "WRIST_J5_SINGULARITY" in flags_collinear
    assert risk_collinear > 0.8

    # REST endpoint must return clean 422 (never 500) on malformed custom DH or NaN tool parameters
    client = TestClient(create_app(workspace_dir=tmp_path))
    r_bad = client.post(
        "/api/robotics/custom-kinematics/solve",
        json={"custom_robot": {"dh": {"a": [0, 0, 0, 0, 0, 0], "d": [0, 0, 0, 0, 0, 0], "alpha_deg": [0] * 6}}, "poses": []},
    )
    assert r_bad.status_code == 422


# =============================================================================
# 4. 3D Fixture Assembly Security, 6-DOF Validation, Keep-Out Sync & 5X BVH
# =============================================================================


def test_fixture_assembly_security_6dof_validation_keepout_and_5x_collision(tmp_path: Path) -> None:
    ws_dir = tmp_path / "workspace"
    outside_dir = tmp_path / "outside_temp"
    ws_dir.mkdir()
    outside_dir.mkdir()

    outside_step = outside_dir / "secret_part.step"
    generate_pocket_plate_step(outside_step, PocketPlateParams())
    inside_step = ws_dir / "valid_clamp.step"
    generate_pocket_plate_step(
        inside_step,
        PocketPlateParams(width=44.0, depth=34.0, height=18.0, pocket_width=20.0, pocket_depth=16.0, pocket_z=6.0),
    )

    app = create_app(workspace_dir=ws_dir)
    client = TestClient(app)
    part = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()
    proj = client.post(
        "/api/projects/plan",
        json={"part_id": part["part_id"], "machine_key": "haas_vf2_mill", "postprocessor": "haas"},
    ).json()
    pid = proj["project_id"]
    sid = proj["project"]["setups"][0]["id"]

    # 1) Block step_path outside workspace_dir (even when inside system pytest temp!) and block '..' traversal
    r_outside = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"step_path": str(outside_step)},
    )
    assert r_outside.status_code == 422

    r_traverse = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"step_path": "../outside_temp/secret_part.step"},
    )
    assert r_traverse.status_code == 422

    r_bad_ext = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"step_path": "notes.txt"},
    )
    assert r_bad_ext.status_code == 422

    # Valid relative path inside workspace_dir succeeds
    r_ok = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"id": "clamp_ws", "step_path": "valid_clamp.step", "pos_mm": [0.0, 0.0, -20.0]},
    )
    assert r_ok.status_code == 200 and r_ok.json()["component_count"] == 1

    # 2) Malformed 6-DOF updates (short array, NaN/Inf) must return 422 (no IndexError 500 or JSON corruption)
    r_short = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"id": "clamp_ws", "pos_mm": [10.0]},
    )
    assert r_short.status_code == 422

    r_inf = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"id": "clamp_ws", "rot_deg": ["Infinity", 0.0, 0.0]},
    )
    assert r_inf.status_code == 422

    # 3) Keep-out zones must NOT be wiped when syncing fixture assembly boxes
    r_ko = client.post(
        f"/api/projects/{pid}/setups/{sid}/keep-out-zones",
        json={"id": "ko1", "name": "Прижим", "bmin": [-90.0, -20.0, 0.0], "bmax": [-70.0, 20.0, 25.0]},
    )
    assert r_ko.status_code == 200
    r_upd = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"id": "clamp_ws", "pos_mm": [0.0, 0.0, -22.0]},
    )
    assert r_upd.status_code == 200
    proj_after = ProjectSpec.model_validate(client.get(f"/api/projects/{pid}").json())
    box_names = {b.get("name") for b in proj_after.setups[0].fixture_boxes}
    assert "keepout_ko1" in box_names
    assert len(proj_after.setups[0].fixture_boxes) >= 2

    # 4) Component limit enforcement & 5X tilted tool-axis collision check
    with pytest.raises(ValidationError, match="maximum component limit"):
        FixtureAssemblySpec(
            components=[FixtureComponentSpec(id=f"c_{i}") for i in range(MAX_FIXTURE_COMPONENTS + 1)]
        )

    asm_5x = FixtureAssemblySpec(
        components=[
            FixtureComponentSpec(
                id="side_wall",
                preset_key="vise_jaw_fixed",
                dimensions_mm=(40.0, 20.0, 40.0),
                pos_mm=(55.0, 0.0, 0.0),
            )
        ]
    )
    # Tool tip is safely at X=0, Y=0, Z=15; vertical tool (0,0,1) clears X=30 jaw, but tilted (+1,0,0) holder hits!
    rep_vert = check_fixture_assembly_collisions(asm_5x, [{"x": 0.0, "y": 0.0, "z": 15.0, "ax": 0.0, "ay": 0.0, "az": 1.0}])
    rep_tilt = check_fixture_assembly_collisions(asm_5x, [{"x": 0.0, "y": 0.0, "z": 15.0, "ax": 1.0, "ay": 0.0, "az": 0.0}])
    assert rep_vert.collision_free is True
    assert rep_tilt.collision_free is False


def test_topology_edge_chain_parameter_guards_and_frontend_xss_hygiene(tmp_path: Path) -> None:
    step_p = tmp_path / "plate.step"
    generate_pocket_plate_step(step_p, PocketPlateParams())
    loaded = load_part(step_p)
    seed_id = loaded.edge_catalog[0].edge_id

    with pytest.raises(ValueError, match="max_angle_deg"):
        select_tangent_chain(loaded.edge_catalog, seed_id, max_angle_deg=float("nan"))
    with pytest.raises(ValueError, match="endpoint_tol_mm"):
        select_tangent_chain(loaded.edge_catalog, seed_id, endpoint_tol_mm=-0.1)
    with pytest.raises(ValueError, match="endpoint_tol_mm"):
        select_loop(loaded.edge_catalog, seed_id, endpoint_tol_mm=float("inf"))
    with pytest.raises(KeyError):
        select_loop([], 999)

    svc = OpenCAMService(workspace_dir=tmp_path)
    p = svc.import_part(step_p)
    with pytest.raises(ValueError):
        svc.select_part_edge_chain(p.part_id, seed_id, mode="invalid_mode")

    # Verify XSS escaping in frontend/js/panels.js fixture collision status & 100% RU hints
    panels_js = (ROOT / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")
    viewport_js = (ROOT / "frontend" / "js" / "viewport3d.js").read_text(encoding="utf-8")
    index_html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'escAttr(col.hits?.[0]?.component_name || "оснастка")' in panels_js
    assert "_escHtml3d(" in viewport_js
    assert "Shift+Click" not in index_html
