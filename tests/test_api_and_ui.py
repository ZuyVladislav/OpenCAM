"""Integration tests for FastAPI REST API, 3D Web Studio static serving, and mounted Streamable HTTP MCP."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api import create_app


def test_studio_rest_api_and_frontend_end_to_end(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "studio_ws")
    client = TestClient(app)

    # 1. Health & static Web Studio UI
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    idx = client.get("/")
    assert idx.status_code == 200
    assert "OpenCAM Studio" in idx.text

    # 2. Machines & Postprocessors endpoints
    assert len(client.get("/api/machines").json()) >= 4
    assert len(client.get("/api/postprocessors").json()) >= 3

    # 3. Generate reference M27x1.5 fitting -> fetch 3D mesh -> plan -> calculate -> simulate -> download NC
    gen = client.post("/api/parts/generate", json={"family": "fitting"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    mesh = client.get(f"/api/parts/{part_id}/mesh")
    assert mesh.status_code == 200
    assert len(mesh.json()["vertices"]) > 300

    plan = client.post(
        "/api/projects/plan",
        json={
            "part_id": part_id,
            "machine_key": "haas_sl30",
            "postprocessor": "haas",
            "engraving_text": "OC-26",
        },
    )
    assert plan.status_code == 200
    project_id = plan.json()["project_id"]

    calc = client.post(f"/api/projects/{project_id}/calculate")
    assert calc.status_code == 200
    assert len(calc.json()["setups"]) == 2

    sim = client.post(f"/api/projects/{project_id}/simulate")
    assert sim.status_code == 200
    assert len(sim.json()["setups"]) == 2

    sim_payload = client.get(f"/api/projects/{project_id}/simulation/setup_1")
    assert sim_payload.status_code == 200
    assert len(sim_payload.json()["mesh_vertices"]) > 1000

    # Switch postprocessor on the fly to Sinumerik
    gc = client.get(f"/api/projects/{project_id}/gcode?setup_id=setup_2&postprocessor=sinumerik")
    assert gc.status_code == 200
    assert gc.json()["all_valid"]
    assert "TRANSMIT" in gc.json()["setups"][0]["gcode"]

    dl = client.get(f"/api/projects/{project_id}/gcode/setup_1/download?postprocessor=haas")
    assert dl.status_code == 200
    assert "O2021" in dl.text

    # 4. Mounted Streamable HTTP MCP endpoint inside the same server
    mcp_h = client.get("/mcp/health")
    assert mcp_h.status_code == 200
    assert "cam_import_step" in mcp_h.json()["tools"]

    # 5. Live project edit + .ocam.json export/import roundtrip
    got_proj = client.get(f"/api/projects/{project_id}").json()
    assert len(got_proj["setups"]) == 2
    # Toggle an operation parameter and re-apply via PUT
    got_proj["setups"][0]["operations"][2]["params"]["use_tnrc"] = True
    put_res = client.put(f"/api/projects/{project_id}", json=got_proj)
    assert put_res.status_code == 200
    gc_tnrc = client.get(f"/api/projects/{project_id}/gcode?setup_id=setup_1&postprocessor=haas").json()
    assert "G42" in gc_tnrc["setups"][0]["gcode"]

    imp_res = client.post("/api/projects/import", json=got_proj)
    assert imp_res.status_code == 200
    imp_pid = imp_res.json()["project_id"]
    assert client.post(f"/api/projects/{imp_pid}/calculate").status_code == 200

    # 6. Batch endpoint
    batch = client.post("/api/batch", json={"count": 2, "render_snapshots": False})
    assert batch.status_code == 200
    assert batch.json()["succeeded"] == 2
    assert batch.json()["gcode_valid_count"] == 2
