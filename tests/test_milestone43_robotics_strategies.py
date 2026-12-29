"""Tests for Milestone 43 PR #2: 5 Robotics Strategies + 5 Native Robot Postprocessors + Validator."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.mcp.server import OpenCAMMCPServer
from opencam.robotics import (
    ExternalAxesConfig,
    RoboticsProcessSpec,
    plan_and_post_robotics,
    verify_robot_program,
)
from opencam.service import OpenCAMService


@pytest.mark.parametrize(
    ("robot_key", "process", "expected_dialect", "expected_ext", "expected_tokens"),
    [
        ("kuka_kr60_3", "milling_6_8x", "krl", ".src", ["DEF ", "PTP ", "LIN ", "$OUT[1] = TRUE", "$OUT[1] = FALSE", "END"]),
        ("abb_irb6700_200", "welding", "rapid", ".mod", ["MODULE ", "CONST robtarget", "MoveJ ", "MoveL ", "SetDO doProcessOn, 1", "ENDMODULE"]),
        ("fanuc_m20id_25", "waam_ded", "fanuc_ls", ".ls", ["/PROG", "/MN", "/POS", "DO[1]=ON", "WAIT", "/END"]),
        ("yaskawa_gp50", "grinding_polishing", "inform", ".jbi", ["/JOB", "//NAME", "//POS", "MOVJ ", "MOVL ", "DOUT OT#(1) ON", "END"]),
        ("ur10e", "painting", "urscript", ".script", ["def ", "set_tcp(", "movej(", "movel(p[", "set_standard_digital_out(0, True)", "end"]),
    ],
)
def test_five_strategies_and_five_robot_postprocessors(
    robot_key: str,
    process: str,
    expected_dialect: str,
    expected_ext: str,
    expected_tokens: list[str],
) -> None:
    spec = RoboticsProcessSpec(
        robot_key=robot_key,
        process=process,  # type: ignore[arg-type]
        include_reachability_map=(process == "milling_6_8x"),
    )
    res = plan_and_post_robotics(spec)
    assert res.dialect == expected_dialect
    assert res.post.primary_filename.endswith(expected_ext)
    assert res.trajectory.all_reachable is True
    assert res.trajectory.singularity_warnings_final == 0
    assert res.collisions.collision_free is True
    assert res.post.verification.valid is True
    assert res.post.verification.process_io_balanced is True
    assert res.post.verification.ptp_moves >= 1
    assert res.post.verification.lin_moves >= 5
    for tok in expected_tokens:
        assert tok in res.post.primary_code

    # KUKA KRL must emit both .src and .dat files
    if expected_dialect == "krl":
        assert any(fn.endswith(".dat") for fn in res.post.files)
        dat_code = next(v for k, v in res.post.files.items() if k.endswith(".dat"))
        assert "DEFDAT " in dat_code and "DECL E6POS XP1=" in dat_code and "ENDDAT" in dat_code
        assert res.reachability is not None and res.reachability.reachable_cells > 0


def test_waam_ded_multilayer_metrics_and_kuka_e1_e2_axes() -> None:
    spec = RoboticsProcessSpec(
        robot_key="kuka_kr210_r2700",
        process="waam_ded",
        dialect="krl",
        waam_layers=5,
        layer_height_mm=2.5,
        interlayer_dwell_sec=5.0,
        workpiece_center_mm=(1400.0, 0.0, 680.0),
        external_axes=ExternalAxesConfig(track_enabled=True, turntable_enabled=True, turntable_center_mm=(1400.0, 0.0, 500.0)),
    )
    res = plan_and_post_robotics(spec)
    assert res.trajectory.all_reachable is True
    assert res.post.verification.valid is True
    assert res.process_metrics["waam_layers"] == 5
    assert res.process_metrics["deposited_volume_cm3"] > 10.0
    assert "WAIT SEC 5.00" in res.post.primary_code
    dat_code = next(v for k, v in res.post.files.items() if k.endswith(".dat"))
    assert "E1 " in dat_code and "E2 " in dat_code


def test_welding_weave_and_validator_catches_errors() -> None:
    spec = RoboticsProcessSpec(
        robot_key="yaskawa_gp50",
        process="welding",
        dialect="inform",
        work_angle_deg=45.0,
        travel_angle_deg=15.0,
        weave_amplitude_mm=4.0,
        weave_wavelength_mm=15.0,
    )
    res = plan_and_post_robotics(spec)
    assert res.post.verification.valid is True
    assert "ARCON " in res.post.primary_code and "ARCOF " in res.post.primary_code
    assert res.process_metrics["weave_cycles"] >= 4

    # Validator catches broken I/O balance, NaN, and unnormalized ABB quaternion
    bad_krl = "DEF BAD()\n  $OUT[1] = TRUE\n  PTP XP1\nEND\n"
    rep_krl = verify_robot_program(bad_krl, "krl")
    assert rep_krl.valid is False
    assert rep_krl.process_io_balanced is False

    bad_abb = (
        "MODULE BAD\n"
        "  CONST robtarget p1 := [[100,0,500],[2.0,0,0,0],[0,0,0,0],[9E9,9E9,9E9,9E9,9E9,9E9]];\n"
        "  PROC main()\n    MoveJ p1, v100, fine, tCamTool;\n  ENDPROC\nENDMODULE\n"
    )
    rep_abb = verify_robot_program(bad_abb, "rapid")
    assert rep_abb.valid is False
    assert any("quaternion" in e.lower() for e in rep_abb.errors)


def test_robotics_strategies_rest_and_mcp_roundtrip(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_plan = client.post(
        "/api/robotics/plan-and-post",
        json={"robot_key": "fanuc_r2000ic_210f", "process": "painting", "dialect": "fanuc_ls"},
    )
    assert r_plan.status_code == 200
    data = r_plan.json()
    assert data["post"]["verification"]["valid"] is True
    assert data["collisions"]["collision_free"] is True

    r_ver = client.post(
        "/api/robotics/verify-program",
        json={"code": data["post"]["primary_code"], "dialect": "fanuc_ls"},
    )
    assert r_ver.status_code == 200 and r_ver.json()["valid"] is True

    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)
    resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "cam_robotics_plan_and_post",
                "arguments": {"spec": {"robot_key": "abb_irb2600_20", "process": "welding", "dialect": "rapid"}},
            },
        }
    )
    assert resp is not None and "result" in resp
    mcp_res = json.loads(resp["result"]["content"][0]["text"])
    assert mcp_res["post"]["verification"]["valid"] is True
    assert mcp_res["trajectory"]["all_reachable"] is True
