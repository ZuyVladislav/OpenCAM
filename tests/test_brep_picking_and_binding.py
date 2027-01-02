"""Tests for interactive B-Rep face/edge picking metadata, chamfer creation, and operation geometry binding."""

from __future__ import annotations

from fastapi.testclient import TestClient

from opencam.api.server import create_app


def test_brep_face_and_edge_metadata_and_create_ops(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_brep_ops")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "pocket_plate"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    mesh = client.get(f"/api/parts/{part_id}/mesh")
    assert mesh.status_code == 200
    mp = mesh.json()
    faces = mp["faces"]
    edges = mp["edges"]
    assert len(faces) >= 6
    assert len(edges) >= 8

    # Every B-Rep face carries full geometry metadata for the 3D inspector card
    planar_z = [f for f in faces if f["surface_type"] == "plane" and f["normal_class"] == "z_planar"]
    assert planar_z, "Expected at least one Z-planar face on pocket_plate"
    top_face = max(planar_z, key=lambda f: f["z_max"])
    assert top_face["tilt_angle_deg"] <= 5.0
    assert len(top_face["boundary_xy"]) >= 3
    assert top_face["x_max"] > top_face["x_min"]

    top_edges = [e for e in edges if float(e["z_min"]) >= float(top_face["z_max"]) - 0.5]
    assert len(top_edges) >= 2, "Expected at least two top-face accessible edges on pocket_plate"
    edge0 = top_edges[0]
    assert "z_min" in edge0 and "z_max" in edge0
    assert "mill_chamfer" in edge0["suggested_ops"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    )
    assert plan.status_code == 200
    proj_id = plan.json()["project_id"]
    setup_id = plan.json()["project"]["setups"][0]["id"]
    init_ops = len(plan.json()["project"]["setups"][0]["operations"])

    # 1. Create chamfer from B-Rep edge
    r_chamf = client.post(
        f"/api/projects/{proj_id}/operations/from-edge",
        json={"setup_id": setup_id, "edge_id": edge0["edge_id"], "action": "mill_chamfer"},
    )
    assert r_chamf.status_code == 200, r_chamf.text
    added_chamf = r_chamf.json()["added_operation"]
    assert added_chamf["kind"] == "mill_chamfer"
    assert added_chamf["params"]["source_edge_id"] == edge0["edge_id"]
    assert len(added_chamf["params"]["edge_points_xyz"]) >= 2

    # 2. Create face-milling operation from top Z-planar face (uses real boundary_xy)
    r_face = client.post(
        f"/api/projects/{proj_id}/operations/from-face",
        json={"setup_id": setup_id, "face_id": top_face["face_id"], "action": "lathe_face"},
    )
    assert r_face.status_code == 200, r_face.text
    added_face = r_face.json()["added_operation"]
    assert added_face["kind"] == "mill_2d_pocket"
    assert added_face["params"]["source_face_id"] == top_face["face_id"]
    assert len(added_face["params"]["boundary"]) >= 3

    # 3. Restrict/bind existing operation to a picked face and verify G-code recalculation
    target_op_id = added_face["id"]
    r_bind = client.post(
        f"/api/projects/{proj_id}/setups/{setup_id}/operations/{target_op_id}/bind-geometry",
        json={"face_id": top_face["face_id"]},
    )
    assert r_bind.status_code == 200, r_bind.text
    bd = r_bind.json()
    assert bd["operation_id"] == target_op_id
    assert "boundary" in bd["updated_fields"]
    assert len(bd["project"]["setups"][0]["operations"]) == init_ops + 2

    # 4. Bind chamfer operation to a different accessible top edge
    edge1 = top_edges[1]
    r_bind_e = client.post(
        f"/api/projects/{proj_id}/setups/{setup_id}/operations/{added_chamf['id']}/bind-geometry",
        json={"edge_id": edge1["edge_id"]},
    )
    assert r_bind_e.status_code == 200, r_bind_e.text
    assert r_bind_e.json()["operation"]["params"]["source_edge_id"] == edge1["edge_id"]

    # 5. Postprocess and verify valid Fanuc G-code after geometry binding
    gc = client.get(f"/api/projects/{proj_id}/gcode?setup_id={setup_id}&postprocessor=fanuc")
    assert gc.status_code == 200
    assert gc.json()["all_valid"] is True
    assert "G01" in gc.json()["setups"][0]["gcode"]


def test_brep_picking_tilted_3plus2_face_and_drill_binding(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_brep_3plus2")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "multi_face_prism"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    mp = client.get(f"/api/parts/{part_id}/mesh").json()
    tilted_faces = [f for f in mp["faces"] if f["normal_class"] == "tilted"]
    assert tilted_faces, "Expected tilted B-Rep face on multi_face_prism"
    tf = tilted_faces[0]
    assert 5.0 < tf["tilt_angle_deg"] < 85.0
    assert "mill_3plus2_indexed" in tf["suggested_ops"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "dmu50_5axis", "postprocessor": "sinumerik"},
    )
    assert plan.status_code == 200
    proj_id = plan.json()["project_id"]
    setup_id = plan.json()["project"]["setups"][0]["id"]

    r_3p2 = client.post(
        f"/api/projects/{proj_id}/operations/from-face",
        json={"setup_id": setup_id, "face_id": tf["face_id"], "action": "mill_3plus2_indexed"},
    )
    assert r_3p2.status_code == 200, r_3p2.text
    op = r_3p2.json()["added_operation"]
    assert op["kind"] == "mill_3plus2_indexed"
    assert op["params"]["source_face_id"] == tf["face_id"]

    gc = client.get(f"/api/projects/{proj_id}/gcode?setup_id={setup_id}&postprocessor=sinumerik")
    assert gc.status_code == 200
    assert gc.json()["all_valid"] is True
    assert "CYCLE800" in gc.json()["setups"][0]["gcode"]
