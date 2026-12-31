"""Tests for interactive 3D OpenCASCADE B-Rep face picking & face-driven CAM operation creation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.geometry.generator import generate_fitting_step
from opencam.geometry.loader import load_part


def test_brep_face_map_extraction_on_fitting_step(tmp_path):
    step_path = generate_fitting_step(tmp_path / "fitting.step")
    loaded = load_part(step_path)

    assert len(loaded.face_catalog) >= 12
    assert len(loaded.triangle_face_ids) * 3 == len(loaded.render_indices)
    assert len(loaded.render_vertices) % 3 == 0
    assert max(loaded.triangle_face_ids) == len(loaded.face_catalog) - 1

    types = {f.surface_type for f in loaded.face_catalog}
    assert "cylinder" in types
    assert "plane" in types

    ext_cyls = [f for f in loaded.face_catalog if f.surface_type == "cylinder" and not f.is_internal]
    int_cyls = [f for f in loaded.face_catalog if f.surface_type == "cylinder" and f.is_internal]
    assert ext_cyls, "Expected external cylindrical faces"
    assert int_cyls, "Expected internal bore cylindrical faces"
    assert any("lathe_od_finish" in f.suggested_ops for f in ext_cyls)
    assert any("lathe_id_bore" in f.suggested_ops for f in int_cyls)


def test_api_mesh_face_catalog_and_add_operation_from_face(tmp_path):
    app = create_app(workspace_dir=tmp_path / "ws_faces")
    client = TestClient(app)

    # 1. Generate parametric fitting & inspect mesh face picking payload
    r_gen = client.post("/api/parts/generate", json={"family": "fitting"})
    assert r_gen.status_code == 200
    part_id = r_gen.json()["part_id"]

    r_mesh = client.get(f"/api/parts/{part_id}/mesh")
    assert r_mesh.status_code == 200
    mesh_data = r_mesh.json()
    assert len(mesh_data["faces"]) >= 12
    assert len(mesh_data["triangle_face_ids"]) == len(mesh_data["indices"]) // 3

    # 2. Plan project on HAAS SL-30
    r_plan = client.post("/api/projects/plan", json={"part_id": part_id, "machine_key": "haas_sl30"})
    assert r_plan.status_code == 200
    proj_id = r_plan.json()["project_id"]
    orig_op_count = len(r_plan.json()["project"]["setups"][0]["operations"])

    # 3. Pick an external cylindrical face and add a turning operation directly from it
    ext_cyl = next(f for f in mesh_data["faces"] if f["surface_type"] == "cylinder" and not f["is_internal"])
    r_add = client.post(
        f"/api/projects/{proj_id}/operations/from-face",
        json={"setup_id": "setup_1", "face_id": ext_cyl["face_id"], "action": "lathe_od_finish"},
    )
    assert r_add.status_code == 200, r_add.text
    payload = r_add.json()
    assert payload["added_operation"]["kind"] == "lathe_od_finish"
    assert len(payload["project"]["setups"][0]["operations"]) == orig_op_count + 1
    assert payload["toolpath"]["setups"][0]["operation_count"] == orig_op_count + 1

    # 4. Also pick a flat/tilted plane on DMU 50 5-axis machine and create a 3+2 indexed operation
    r_plan5 = client.post("/api/projects/plan", json={"part_id": part_id, "machine_key": "dmu50_5axis"})
    assert r_plan5.status_code == 200
    proj5_id = r_plan5.json()["project_id"]
    plane_face = next(
        f for f in mesh_data["faces"] if f["surface_type"] == "plane" and f["normal"][2] > 0.1
    )
    r_add5 = client.post(
        f"/api/projects/{proj5_id}/operations/from-face",
        json={"setup_id": "setup_1", "face_id": plane_face["face_id"], "action": "mill_3plus2_indexed"},
    )
    assert r_add5.status_code == 200, r_add5.text
    assert r_add5.json()["added_operation"]["kind"] == "mill_3plus2_indexed"

    # Verify G-code stays valid after face-driven operation addition
    r_gc = client.get(f"/api/projects/{proj5_id}/gcode?setup_id=setup_1&postprocessor=sinumerik")
    assert r_gc.status_code == 200
    assert r_gc.json()["all_valid"]
    assert "CYCLE800" in r_gc.json()["setups"][0]["gcode"]
