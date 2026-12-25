"""Regression tests for B-Rep Face Picker tool selection, API hardening, DXF E2E, custom libraries, G-code sync, and Dexel tip geometry."""

from __future__ import annotations

from pathlib import Path

import ezdxf
from fastapi.testclient import TestClient

from opencam.api.server import create_app


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(workspace_dir=tmp_path / "ws")
    return TestClient(app)


def test_face_picker_selects_correct_tool_categories(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    part = client.post("/api/parts/generate", json={"family": "fitting"}).json()
    mesh = client.get(f"/api/parts/{part['part_id']}/mesh").json()
    plan = client.post("/api/projects/plan", json={"part_id": part["part_id"], "machine_key": "haas_sl30"}).json()
    pid = plan["project_id"]
    tools_by_id = {t["id"]: t for t in plan["project"]["tools"]}
    face_id = mesh["faces"][0]["face_id"]

    checks = [
        ("lathe_od_finish", "turning_finish"),
        ("lathe_face", "turning_rough"),
        ("lathe_od_groove", "grooving"),
        ("lathe_od_thread", "threading"),
        ("millturn_engrave_c_axis", "engraver"),
    ]
    for action, expected_cat in checks:
        r = client.post(
            f"/api/projects/{pid}/operations/from-face",
            json={"setup_id": "setup_1", "face_id": face_id, "action": action},
        )
        assert r.status_code == 200, f"{action}: {r.text}"
        added = r.json()["added_operation"]
        actual_cat = tools_by_id[added["tool_id"]]["category"]
        assert actual_cat == expected_cat, f"{action} picked {added['tool_id']} ({actual_cat}) != {expected_cat}"


def test_api_validation_no_500_and_wcs_injection_blocked(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    part = client.post("/api/parts/generate", json={"family": "fitting"}).json()
    plan = client.post("/api/projects/plan", json={"part_id": part["part_id"], "machine_key": "haas_sl30"}).json()
    pid = plan["project_id"]
    tool = plan["project"]["tools"][2]

    # 1. cutting-calc non-positive overrides -> 422 (never 500)
    assert client.post("/api/cutting-calc", json={"tool": tool, "vc_override": 0}).status_code == 422
    assert client.post("/api/cutting-calc", json={"tool": tool, "feed_override": -0.2}).status_code == 422

    # 2. invalid gcode post options -> 422 (never 500)
    assert client.get(f"/api/projects/{pid}/gcode?arc_format=INVALID").status_code == 422
    assert client.get(f"/api/projects/{pid}/gcode?retract_mode=G999").status_code == 422
    assert client.get(f"/api/projects/{pid}/gcode/setup_1/download?retract_mode=G999").status_code == 422

    # 3. invalid batch variant -> 422 (never 500)
    assert client.post("/api/batch", json={"variants": [{"name": "bad", "unknown_field": 123}]}).status_code == 422

    # 4. WCS G-code injection & negative stock -> 400
    assert (
        client.put(
            f"/api/projects/{pid}/setups/setup_1",
            json={"wcs_code": "G54\nM30\n(INJECTED)"},
        ).status_code
        == 400
    )
    assert (
        client.put(
            f"/api/projects/{pid}/setups/setup_1",
            json={"stock_diameter": -10.0},
        ).status_code
        == 400
    )
    assert client.get(f"/api/projects/{pid}/simulation/setup_1/deviation?tolerance_mm=0").status_code == 422

    # 5. Corrupted .stcp -> 422 and uploaded garbage cleaned up
    ws = tmp_path / "ws"
    before = set(ws.iterdir())
    r_stcp = client.post(
        "/api/parts/upload",
        files={"file": ("broken.stcp", b"not a valid stcp binary", "application/octet-stream")},
    )
    assert r_stcp.status_code == 422
    assert set(ws.iterdir()) == before


def test_dxf_upload_e2e_and_custom_material_machine_libraries(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Valid DXF upload -> mesh -> plan -> calculate -> gcode
    dxf_path = tmp_path / "contour.dxf"
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (60, 0), (60, 40), (0, 40), (0, 0)], close=True)
    doc.saveas(dxf_path)

    r_up = client.post("/api/parts/upload", files={"file": ("contour.dxf", dxf_path.read_bytes(), "application/dxf")})
    assert r_up.status_code == 200, r_up.text
    dxf_id = r_up.json()["part_id"]
    r_mesh = client.get(f"/api/parts/{dxf_id}/mesh")
    assert r_mesh.status_code == 200 and len(r_mesh.json()["edges"]) >= 1
    r_plan = client.post("/api/projects/plan", json={"part_id": dxf_id, "machine_key": "haas_vf2_mill"})
    assert r_plan.status_code == 200, r_plan.text

    # 2. Custom material is respected by /api/cutting-calc and can be deleted
    r_mat = client.post(
        "/api/materials",
        json={
            "key": "qa_superalloy",
            "name": "QA SuperAlloy",
            "gost_grade": "QA-99",
            "iso_group": "S",
            "hardness_hb": 350,
            "density_kg_m3": 8200.0,
            "vc_factor": 0.4,
            "feed_factor": 0.7,
            "kc1_1_mpa": 2800.0,
            "mc_exponent": 0.25,
            "recommended_coolant": "flood",
        },
    )
    assert r_mat.status_code == 200
    tool = r_plan.json()["project"]["tools"][0]
    r_calc = client.post("/api/cutting-calc", json={"tool": tool, "material": "qa_superalloy"})
    assert r_calc.status_code == 200
    assert r_calc.json()["material_key"] == "qa_superalloy"
    assert client.delete("/api/materials/qa_superalloy").status_code == 200

    # 3. Custom machine works in /api/projects/plan and can be deleted
    machines = client.get("/api/machines").json()
    custom_m = dict(machines[0])
    custom_m["key"] = "qa_custom_lathe"
    custom_m["name"] = "QA Custom Lathe"
    assert client.post("/api/libraries/machines", json=custom_m).status_code == 200
    part = client.post("/api/parts/generate", json={"family": "shaft"}).json()
    r_cplan = client.post("/api/projects/plan", json={"part_id": part["part_id"], "machine_key": "qa_custom_lathe"})
    assert r_cplan.status_code == 200, r_cplan.text
    assert client.delete("/api/libraries/machines/qa_custom_lathe").status_code == 200

    # 4. Batch tool library save (1 request)
    tools = r_cplan.json()["project"]["tools"]
    assert client.post("/api/libraries/tools/batch", json=tools).status_code == 200


def test_per_operation_gcode_frame_sync_and_sinumerik_header_excluded(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    part = client.post("/api/parts/generate", json={"family": "fitting"}).json()
    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part["part_id"], "machine_key": "sinumerik_840d_turnmill", "postprocessor": "sinumerik"},
    ).json()
    pid = plan["project_id"]
    client.post(f"/api/projects/{pid}/calculate")
    sim2 = client.get(f"/api/projects/{pid}/simulation/setup_2").json()
    gc2 = client.get(f"/api/projects/{pid}/gcode?setup_id=setup_2&postprocessor=sinumerik").json()["setups"][0]

    lines = gc2["gcode"].splitlines()
    frame_lines = gc2["frame_gcode_lines"]
    assert len(frame_lines) == len(sim2["frames"])
    # No frame may point to Sinumerik metric header G18 G71 G90 G95 DIAMON
    for ln in frame_lines:
        if ln is not None:
            assert "DIAMON" not in lines[ln - 1], f"Frame mapped to DIAMON header line {ln}: {lines[ln - 1]}"
    # Engraving frames must map inside the engraving section (after engraving header comment)
    engrave_header_ln = next(i + 1 for i, s in enumerate(lines) if "Engraving" in s)
    engrave_frame_lines = [
        frame_lines[i] for i, f in enumerate(sim2["frames"]) if "engrave" in f["op_id"]
    ]
    assert engrave_frame_lines and min(engrave_frame_lines) > engrave_header_ln


def test_rust_lathe_dexel_facing_does_not_gouge_behind_z0() -> None:
    import opencam_sim

    stock = opencam_sim.LatheDexelStock(-60.0, 2.0, 20.0, 0.0, False, 240, 36)
    # Facing pass strictly at Z=0.0 from R=22 down to R=0 with Re=0.8mm must NOT destroy Z=-0.6mm!
    stock.apply_turning_segment(22.0, 0.0, 0.0, 0.0, 0.8, False, False, -55.0, "face", 1)
    prof = stock.radial_profile()
    # Slices behind Z=-0.4mm must still have full outer stock radius (~20.0mm)
    behind = [r_out for (z, r_out, _) in prof if -2.0 <= z <= -0.4]
    assert behind and min(behind) > 19.5, f"Facing at Z=0 gouged behind Z=-0.4: min_r={min(behind)}"

