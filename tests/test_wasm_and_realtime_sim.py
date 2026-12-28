"""Tests for Rust WebAssembly build artifact and progressive frame-by-frame material removal API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api import create_app

ROOT = Path(__file__).resolve().parent.parent


def test_wasm_module_present_and_valid_magic_header() -> None:
    wasm_path = ROOT / "frontend" / "wasm" / "opencam_sim.wasm"
    assert wasm_path.exists(), "Compiled Rust WASM module missing"
    data = wasm_path.read_bytes()
    assert data[:4] == b"\x00asm", "Invalid WebAssembly binary magic header"
    assert len(data) > 20_000


def test_progressive_step_simulation_api(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_step")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "fitting"}).json()
    plan = client.post(
        "/api/projects/plan",
        json={"part_id": gen["part_id"], "machine_key": "haas_sl30", "postprocessor": "haas"},
    ).json()
    pid = plan["project_id"]

    sim = client.get(f"/api/projects/{pid}/simulation/setup_1").json()
    n_frames = len(sim["frames"])
    assert n_frames > 20

    # Early frame should have less material removed than final frame
    early = client.get(f"/api/projects/{pid}/simulation/setup_1/step/2").json()
    final = client.get(f"/api/projects/{pid}/simulation/setup_1/step/{n_frames - 1}").json()

    assert len(early["vertices"]) > 1000
    assert len(final["vertices"]) > 1000
    assert final["removed_percent"] > early["removed_percent"]

    # Static WASM file must be served cleanly by FastAPI
    wasm_resp = client.get("/static/wasm/opencam_sim.wasm")
    assert wasm_resp.status_code == 200
    assert wasm_resp.content[:4] == b"\x00asm"
    assert early["mode"] in {"lathe", "voxel"}


def test_progressive_step_simulation_mill_and_5axis_voxel_with_deviation(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_step_mill_5ax")
    client = TestClient(app)

    # 1. 3-axis milling heightfield progressive removal
    g_mill = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()
    p_mill = client.post(
        "/api/projects/plan",
        json={"part_id": g_mill["part_id"], "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    ).json()
    sim_m = client.get(f"/api/projects/{p_mill['project_id']}/simulation/setup_1").json()
    nm = len(sim_m["frames"])
    assert nm > 15
    m_early = client.get(f"/api/projects/{p_mill['project_id']}/simulation/setup_1/step/1").json()
    m_final = client.get(f"/api/projects/{p_mill['project_id']}/simulation/setup_1/step/{nm - 1}").json()
    assert m_final["mode"] == "mill"
    assert len(m_final["vertices"]) > 1000
    assert m_final["removed_percent"] > m_early["removed_percent"]

    # 2. 3+2 / 5-axis volumetric voxel IPW progressive removal + +-0.01 mm deviation map preserved
    g_5ax = client.post("/api/parts/generate", json={"family": "multi_face_prism"}).json()
    p_5ax = client.post(
        "/api/projects/plan",
        json={"part_id": g_5ax["part_id"], "machine_key": "dmu50_5axis", "postprocessor": "sinumerik"},
    ).json()
    pid5 = p_5ax["project_id"]
    sim_5 = client.get(f"/api/projects/{pid5}/simulation/setup_1").json()
    assert sim_5["is_volumetric_ipw"] is True
    n5 = len(sim_5["frames"])
    assert n5 > 15

    v_early = client.get(f"/api/projects/{pid5}/simulation/setup_1/step/1").json()
    v_final = client.get(f"/api/projects/{pid5}/simulation/setup_1/step/{n5 - 1}").json()
    assert v_final["mode"] == "voxel"
    assert len(v_early["vertices"]) > 500
    assert len(v_final["vertices"]) > 500
    assert v_final["removed_percent"] > v_early["removed_percent"]

    dev = client.get(f"/api/projects/{pid5}/simulation/setup_1/deviation?tolerance_mm=0.01").json()
    dm = dev["deviation_map"]
    assert dm is not None
    assert dm["tolerance_mm"] == 0.01
    assert dm["vertex_count"] > 100
    assert sim_5["collision_free"] is True
