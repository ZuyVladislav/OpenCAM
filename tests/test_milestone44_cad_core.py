"""Tests for Milestone 44 PR #1: Built-in Parametric 2D/3D OpenCASCADE CAD Modeler."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cad import (
    CadFeature,
    Sketch2D,
    SketchConstraint,
    SketchEntity2D,
    build_cad_document,
    build_cad_shape,
    eval_param_expr,
    export_cad_shape,
    get_cad_presets,
    solve_sketch_constraints,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.service import OpenCAMService


def test_parametric_expression_evaluator_and_2d_constraint_solver() -> None:
    params = {"W": 100.0, "R": 12.5}
    assert eval_param_expr("W/2 + R", params) == pytest.approx(62.5)
    assert eval_param_expr("sqrt(16) * 2", params) == pytest.approx(8.0)

    sk = Sketch2D(
        id="sk_test",
        entities=[
            SketchEntity2D(id="l1", kind="line", x1=0.0, y1=0.0, x2=30.0, y2=4.0),
            SketchEntity2D(id="l2", kind="line", x1=32.0, y1=3.0, x2=35.0, y2=25.0),
            SketchEntity2D(id="c1", kind="circle", cx=10.0, cy=10.0, radius=8.0),
            SketchEntity2D(id="c2", kind="circle", cx=12.0, cy=14.0, radius=5.0),
        ],
        constraints=[
            SketchConstraint(id="c_h", kind="horizontal", entity_a="l1"),
            SketchConstraint(id="c_v", kind="vertical", entity_a="l2"),
            SketchConstraint(id="c_d", kind="distance", entity_a="l1", value="W/2"),
            SketchConstraint(id="c_r", kind="radius", entity_a="c1", value="R"),
            SketchConstraint(id="c_eq", kind="equal", entity_a="c1", entity_b="c2"),
            SketchConstraint(id="c_con", kind="concentric", entity_a="c1", entity_b="c2"),
        ],
    )
    solved = solve_sketch_constraints(sk, params)
    assert solved.constraints_satisfied == 6
    assert solved.max_residual_mm < 1e-3
    by_id = {e.id: e.data for e in solved.entities}
    assert abs(by_id["l1"]["y1"] - by_id["l1"]["y2"]) < 1e-4
    assert abs(by_id["l2"]["x1"] - by_id["l2"]["x2"]) < 1e-4
    assert by_id["c2"]["radius"] == pytest.approx(12.5, abs=1e-3)
    assert by_id["c2"]["cx"] == pytest.approx(by_id["c1"]["cx"], abs=1e-3)


@pytest.mark.parametrize(
    "preset_key",
    ["flange_bracket", "stepped_shaft_revolve", "housing_pocket_pattern", "clamp_fixture"],
)
def test_all_builtin_cad_presets_build_valid_brep_and_export(preset_key: str, tmp_path) -> None:
    doc = get_cad_presets()[preset_key]
    shape, res = build_cad_shape(doc)
    assert shape is not None
    assert res.valid is True
    assert res.volume_mm3 > 1000.0
    assert res.face_count >= 5
    assert len(res.mesh_vertices) > 90
    assert len(res.mesh_indices) > 90
    assert all(f.ok for f in res.feature_statuses)

    for fmt, ext, marker in (
        ("step", ".step", "ISO-10303-21"),
        ("iges", ".iges", "S      1"),
        ("stl", ".stl", "solid"),
    ):
        out = export_cad_shape(shape, tmp_path / f"{preset_key}{ext}", fmt=fmt)  # type: ignore[arg-type]
        assert out.exists() and out.stat().st_size > 200
        text = out.read_text(encoding="utf-8", errors="replace")
        assert marker in text


def test_cad_boolean_and_parametric_update_changes_volume() -> None:
    base_doc = get_cad_presets()["flange_bracket"].model_copy(deep=True)
    base_doc.features.append(
        CadFeature(
            id="f5_boss",
            name="Доп. бобышка (Boolean Fuse)",
            kind="boolean",
            boolean_op="fuse",
            primitive_kind="cylinder",
            x_mm=0.0,
            y_mm=0.0,
            z_mm="H",
            diameter_mm=44.0,
            size_z_mm=10.0,
        )
    )
    r1 = build_cad_document(base_doc)
    assert r1.valid is True

    # Double plate thickness H: volume must increase substantially
    base_doc.parameters["H"] = 36.0
    r2 = build_cad_document(base_doc)
    assert r2.valid is True
    assert r2.volume_mm3 > r1.volume_mm3 * 1.35
    assert r2.size_mm[2] == pytest.approx(46.0, abs=0.5)


def test_cad_to_cam_one_click_rest_and_mcp(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_pre = client.get("/api/cad/presets")
    assert r_pre.status_code == 200 and len(r_pre.json()) >= 4

    r_bld = client.post("/api/cad/build", json={"preset_key": "housing_pocket_pattern"})
    assert r_bld.status_code == 200 and r_bld.json()["valid"] is True

    r_exp = client.post("/api/cad/export", json={"preset_key": "stepped_shaft_revolve", "format": "step"})
    assert r_exp.status_code == 200 and "ISO-10303-21" in r_exp.json()["content"]

    r_cam = client.post(
        "/api/cad/to-cam",
        json={"preset_key": "flange_bracket", "machine_key": "auto", "auto_calculate": True},
    )
    assert r_cam.status_code == 200
    cam_data = r_cam.json()
    assert cam_data["part_id"] and cam_data["project_id"]
    assert cam_data["calculation"] is not None

    # Verify generated G-code for the CAD-created project
    r_gc = client.get(f"/api/projects/{cam_data['project_id']}/gcode")
    assert r_gc.status_code == 200
    gc_setups = r_gc.json()["setups"]
    assert len(gc_setups) >= 1 and len(gc_setups[0]["gcode"]) > 100

    # MCP round-trip
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)
    resp = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 44,
            "method": "tools/call",
            "params": {"name": "cam_cad_to_cam", "arguments": {"preset_key": "stepped_shaft_revolve", "auto_calculate": True}},
        }
    )
    assert resp is not None and "result" in resp
    mcp_data = json.loads(resp["result"]["content"][0]["text"])
    assert mcp_data["project_id"] and mcp_data["cad_build"]["valid"] is True
