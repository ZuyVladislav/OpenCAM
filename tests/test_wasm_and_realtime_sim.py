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
