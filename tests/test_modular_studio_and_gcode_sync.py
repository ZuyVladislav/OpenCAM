"""Tests for modular Studio UI ES modules, B-Rep edge picking catalog, WCS G54-G59 setup config, and G-code <-> 3D frame sync."""

from __future__ import annotations

from fastapi.testclient import TestClient

from opencam.api.server import create_app


def test_modular_frontend_es_modules_and_brep_edges_and_gcode_sync(tmp_path):
    app = create_app(workspace_dir=tmp_path / "ws_mod_ui")
    client = TestClient(app)

    # 1. Verify modular frontend files & offline vendored Three.js are served cleanly (0 CDN dependencies)
    idx = client.get("/")
    assert idx.status_code == 200
    assert "cdn.jsdelivr.net" not in idx.text
    assert "/static/vendor/three/three.module.js" in idx.text
    assert "/static/js/main.js" in idx.text
    for asset in (
        "js/state.js",
        "js/viewport3d.js",
        "js/gcode_sync.js",
        "js/panels.js",
        "js/main.js",
        "vendor/three/three.module.js",
        "vendor/three/OrbitControls.js",
    ):
        r = client.get(f"/static/{asset}")
        assert r.status_code == 200, f"Missing frontend asset {asset}"

    # 2. Generate part & verify B-Rep edge catalog in /mesh payload
    pid = client.post("/api/parts/generate", json={"family": "fitting"}).json()["part_id"]
    mesh = client.get(f"/api/parts/{pid}/mesh").json()
    assert len(mesh["edges"]) >= 10
    assert any(e["curve_type"] == "circle" for e in mesh["edges"])

    # 3. Plan project, update Setup WCS to G55 & material to aluminum_d16t
    proj_id = client.post("/api/projects/plan", json={"part_id": pid, "machine_key": "haas_sl30"}).json()["project_id"]
    r_upd = client.put(
        f"/api/projects/{proj_id}/setups/setup_1",
        json={"wcs_code": "G55", "material": "aluminum_d16t", "stock_diameter": 42.0},
    )
    assert r_upd.status_code == 200, r_upd.text
    s1 = r_upd.json()["project"]["setups"][0]
    assert s1["wcs"]["code"] == "G55"
    assert s1["stock"]["material"] == "aluminum_d16t"

    # 4. Verify G-code uses G55 and SimulationFrames are synchronously bound to 1-based gcode_line numbers!
    sim = client.get(f"/api/projects/{proj_id}/simulation/setup_1").json()
    frames = sim["frames"]
    assert len(frames) > 20
    bound = [f["gcode_line"] for f in frames if f.get("gcode_line") is not None]
    assert len(bound) == len(frames)
    assert bound[0] < bound[-1]

    gc = client.get(f"/api/projects/{proj_id}/gcode?setup_id=setup_1&postprocessor=haas").json()["setups"][0]["gcode"]
    assert "G55" in gc


def test_modal_axes_and_repeated_rapid_at_operation_boundary():
    from opencam.simulation.engine import SimulationFrame, bind_frames_to_gcode_lines

    def frame(op, motion, x, z):
        return SimulationFrame(op_id=op, op_name=op, motion=motion, x=x, y=0, z=z, tool_number=2)

    frames = [
        frame("one", "rapid", 0, 72),
        frame("two", "rapid", 0, 72),
        frame("two", "rapid", 0, 35),
        frame("two", "linear", 0, 8),
        frame("two", "linear", -24, 8),
        frame("two", "linear", -24, 5),
        frame("two", "rapid", -24, 35),
    ]
    program = """; 01 A
G0 Z72.
; 02 B
CYCLE800()
G0 Z35.
G1 Z8. F401.1
N70 X-24.
Z5. F401.1
G0 Z35.
M30"""
    assert bind_frames_to_gcode_lines(frames, program, "sinumerik") == [2, 2, 5, 6, 7, 8, 9]
