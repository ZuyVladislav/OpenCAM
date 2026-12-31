"""Milestone 45 full-platform battle stress suite across all CAM, Robotics, CAD and MCP subsystems."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from opencam.api.server import create_app
from opencam.cad.modeler import (
    build_cad_document,
    build_cad_shape,
    export_cad_shape,
    get_cad_presets,
)
from opencam.cam.gear_skiving import GearSkivingSpec, generate_gear_skiving
from opencam.cam.impeller_5axis import (
    ImpellerSpec,
    PortMachiningSpec,
    generate_impeller_blade_5axis,
    generate_port_machining_5axis,
)
from opencam.cam.laser_plasma_5axis import LaserPlasma5AxisSpec, generate_laser_plasma_5axis
from opencam.cam.swiss_turn import SwissPartSpec, list_swiss_presets, plan_and_post_swiss
from opencam.cam.wire_edm import WireEdm4AxisSpec, generate_wire_edm_4axis
from opencam.mcp import OpenCAMMCPServer
from opencam.mcp.server import REST_TO_MCP_MAP
from opencam.postprocessors.iso_verifier import verify_iso6983
from opencam.robotics.catalog import ExternalAxesConfig, list_robots
from opencam.robotics.postprocessors import verify_robot_program
from opencam.robotics.strategies import RoboticsProcessSpec, plan_and_post_robotics
from opencam.service import OpenCAMService


def test_stress_swiss_type_all_presets_and_dialects() -> None:
    """Stress-test all Swiss-Type presets across 2/3-channel sync and guide bushing modes."""
    presets = list_swiss_presets()
    assert len(presets) >= 4
    for preset in presets:
        mkey = preset["key"] if isinstance(preset, dict) else preset.key
        for gb in (True, False):
            spec = SwissPartSpec(
                bar_diameter_mm=16.0,
                part_length_mm=42.0,
                guide_bushing_enabled=gb,
            )
            res = plan_and_post_swiss(spec, machine_key=mkey)
            assert res.verification.valid, f"Swiss preset {mkey} (gb={gb}) failed: {res.verification}"
            assert res.sync_barriers and len(res.sync_barriers) >= 1
            assert len(res.segments) >= 2
            assert res.channel_programs and all(len(p) > 60 for p in res.channel_programs.values())


def test_stress_impeller_and_port_5axis_zero_collisions() -> None:
    """Stress-test 5-axis Impeller (with/without splitters) and 65-deg curved Port machining with Rust BVH."""
    for splitter in (False, True):
        imp = generate_impeller_blade_5axis(
            ImpellerSpec(
                blade_count=6,
                splitter_blades=splitter,
                hub_radius_inlet_mm=18.0,
                hub_radius_outlet_mm=24.0,
                shroud_radius_inlet_mm=44.0,
                shroud_radius_outlet_mm=56.0,
                axial_length_mm=32.0,
                twist_angle_deg=28.0,
            )
        )
        assert imp.bvh_collisions == 0, f"Impeller collision (splitter={splitter}): {imp.bvh_collisions}"
        assert imp.gouge_count == 0
        assert imp.total_points >= 40
        assert len(imp.gcode) > 200

    port = generate_port_machining_5axis(
        PortMachiningSpec(
            inlet_diameter_mm=34.0,
            outlet_diameter_mm=28.0,
            bend_angle_deg=65.0,
            centerline_length_mm=110.0,
            tool_diameter_mm=10.0,
        )
    )
    assert port.bvh_collisions == 0
    assert port.shank_collisions == 0
    assert port.gouge_count == 0
    assert port.overlap_verified is True
    assert len(port.gcode) > 200


def test_stress_wire_edm_laser_plasma_and_gear_skiving() -> None:
    """Stress-test 4-axis Wire EDM (4 dialects), 5-axis Laser/Plasma, and GOST 13755 Gear Skiving."""
    for dialect in ("fanuc", "agiecharmilles", "mitsubishi", "sodick"):
        edm = generate_wire_edm_4axis(
            WireEdm4AxisSpec(
                z_lower_mm=0.0,
                z_upper_mm=30.0,
                taper_deg=3.5,
                dialect=dialect,
                tab_width_mm=1.2,
                skim_passes=2,
            )
        )
        assert edm.verification_valid is True, f"Wire EDM {dialect} errors: {edm.verification_errors}"
        assert edm.taper_within_limit is True
        assert len(edm.gcode) > 120
        assert edm.synced_point_count >= 12

    for process in ("fiber_laser", "plasma"):
        lp = generate_laser_plasma_5axis(
            LaserPlasma5AxisSpec(
                process=process,
                thickness_mm=6.0,
                cut_power_w=3000.0 if process == "fiber_laser" else 12000.0,
                pierce_delay_sec=0.35,
            )
        )
        assert lp.pierce_verified is True
        assert lp.standoff_verified is True
        assert lp.point_count >= 12
        assert len(lp.gcode) > 80

    for internal, helix, tool_helix in ((False, 0.0, 20.0), (False, 18.0, 0.0), (True, 0.0, 20.0)):
        gear = generate_gear_skiving(
            GearSkivingSpec(
                module_mm=2.0,
                teeth_work=28,
                face_width_mm=18.0,
                helix_angle_work_deg=helix,
                helix_angle_tool_deg=tool_helix,
                internal=internal,
            )
        )
        assert gear.sync_verified is True
        assert gear.sigma_angle_ok is True
        assert gear.geometry.pitch_diameter_mm == pytest.approx(
            56.0 / (1.0 if helix == 0.0 else 0.9510565), rel=0.02
        )
        assert len(gear.passes) >= 3
        assert len(gear.gcode) > 120


def test_stress_robotics_all_8_robots_5_strategies_5_posts() -> None:
    """Stress-test all 8 industrial robots across 5 processes, 5 postprocessors and E1/E2 external axes."""
    robots = list_robots()
    assert len(robots) >= 8
    processes = ("milling_6_8x", "welding", "waam_ded", "grinding_polishing", "painting")
    dialects = ("krl", "rapid", "fanuc_ls", "inform", "urscript")

    # 1. All 8 robots across varied processes, dialects and E1/E2 external axes
    for idx, rob in enumerate(robots):
        rkey = rob["key"] if isinstance(rob, dict) else rob.key
        reach = float(rob["reach_mm"] if isinstance(rob, dict) else rob.reach_mm)
        ext = ExternalAxesConfig(
            track_enabled=(idx % 2 == 0),
            turntable_enabled=(idx % 3 == 0),
        )
        res = plan_and_post_robotics(
            RoboticsProcessSpec(
                robot_key=rkey,
                process=processes[idx % len(processes)],
                dialect=dialects[idx % len(dialects)],
                workpiece_center_mm=(round(reach * 0.58, 1), 0.0, round(reach * 0.34, 1)),
                external_axes=ext,
                include_reachability_map=(idx == 0),
            )
        )
        assert res.collisions.collision_free is True, f"Robot {rkey} collision!"
        assert res.trajectory.reachable_count == res.trajectory.waypoint_count
        rep = verify_robot_program(res.post.primary_code, res.post.dialect)
        assert rep.valid is True, f"Robot post invalid for {rkey}/{res.post.dialect}: {rep.errors}"

    # 2. Full 5 processes x 5 post dialects = 25-combination matrix on KUKA KR60-3
    kuka_key = robots[0]["key"] if isinstance(robots[0], dict) else robots[0].key
    for proc in processes:
        for dial in dialects:
            res = plan_and_post_robotics(
                RoboticsProcessSpec(
                    robot_key=kuka_key,
                    process=proc,
                    dialect=dial,
                    include_reachability_map=False,
                )
            )
            assert res.collisions.collision_free is True
            assert verify_robot_program(res.post.primary_code, res.post.dialect).valid is True


def test_stress_cad_all_presets_export_cam_and_iso6983(tmp_path: Path) -> None:
    """Stress-test all 4 CAD presets -> parametric rebuild -> STEP/IGES/STL -> 1-click CAM -> ISO-6983."""
    presets = get_cad_presets()
    assert len(presets) >= 4
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_cad_stress")

    for key, doc in presets.items():
        mut = doc.model_copy(deep=True)
        for p_name, p_val in list(mut.parameters.items())[:1]:
            mut.parameters[p_name] = round(float(p_val) * 1.05, 3)

        built = build_cad_document(mut)
        assert built.valid is True, f"CAD preset {key} failed: {built.errors}"
        assert built.volume_mm3 > 10.0 and built.face_count >= 5

        shape, _ = build_cad_shape(mut)
        for fmt in ("step", "iges", "stl"):
            out_f = tmp_path / f"{key}.{fmt}"
            export_cad_shape(shape, out_f, fmt=fmt)
            assert out_f.exists() and out_f.stat().st_size > 100

        cam_res = svc.cad_to_cam_project(mut.model_dump(), postprocessor="fanuc")
        assert cam_res.get("project_id")
        pid = cam_res["project_id"]
        nc = svc.postprocess(pid, postprocessor="fanuc")
        assert nc.all_valid is True and nc.setups
        gcode = nc.setups[0].gcode
        assert len(gcode) > 100
        iso = verify_iso6983(gcode, dialect="fanuc")
        assert iso.valid is True, f"ISO-6983 failed for CAD preset {key}: {iso.issues}"


def test_stress_100pct_rest_mcp_parity(tmp_path: Path) -> None:
    """Verify full REST <-> MCP parity remains 100% intact (>= 89 routes)."""
    app = create_app(workspace_dir=tmp_path / "ws_parity")
    rest_routes = {
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/")
        for method in sorted(route.methods or ())
        if method not in {"HEAD", "OPTIONS"}
    }
    assert len(rest_routes) >= 89
    assert set(REST_TO_MCP_MAP.keys()) == rest_routes
    mcp = OpenCAMMCPServer(OpenCAMService(workspace_dir=tmp_path / "ws_mcp"))
    assert len(mcp.tools) >= len(rest_routes)
