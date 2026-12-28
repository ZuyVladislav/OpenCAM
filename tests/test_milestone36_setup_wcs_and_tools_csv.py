"""Tests for Milestone 36: Stock side allowances, fixture stickout, 3D G54 datum shift & tool CSV/JSON export."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.postprocessors import verify_iso6983


def test_mill_stock_allowances_stickout_and_g54_datum_shift(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "pocket_plate"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    )
    assert plan.status_code == 200
    project_id = plan.json()["project_id"]

    # Baseline G-code at datum (0, 0, 0)
    gc_base = client.get(f"/api/projects/{project_id}/gcode?setup_id=setup_1&postprocessor=fanuc")
    assert gc_base.status_code == 200
    base_nc = gc_base.json()["setups"][0]["gcode"]

    # Apply side allowances (+X/-X/+Y/-Y/+Z/-Z) & vise stickout
    upd_allow = client.put(
        f"/api/projects/{project_id}/setups/setup_1",
        json={
            "allow_x_pos": 5.0,
            "allow_x_neg": 5.0,
            "allow_y_pos": 4.0,
            "allow_y_neg": 4.0,
            "allow_z_top": 2.0,
            "allow_z_bottom": 3.0,
            "stickout_mm": 18.0,
        },
    )
    assert upd_allow.status_code == 200, upd_allow.text
    st = upd_allow.json()["project"]["setups"][0]["stock"]
    assert st["allow_x_pos"] == 5.0
    assert st["allow_z_top"] == 2.0
    assert st["stickout_mm"] == 18.0
    # Pocket plate is 100x80x22 -> with +10/+8/+5 allowances stock becomes 110x88x27
    assert st["width"] == 110.0
    assert st["depth"] == 88.0
    assert st["height"] == 27.0

    # Relocate G54 to stock corner
    upd_corner = client.put(
        f"/api/projects/{project_id}/setups/setup_1",
        json={"datum_preset": "stock_corner"},
    )
    assert upd_corner.status_code == 200, upd_corner.text
    wcs = upd_corner.json()["project"]["setups"][0]["wcs"]
    assert wcs["datum_preset"] == "stock_corner"
    assert wcs["datum_x"] < -40.0
    assert wcs["datum_y"] < -30.0

    # Verify G-code reflects G54 datum shift and stays ISO-6983 valid
    gc_shifted = client.get(f"/api/projects/{project_id}/gcode?setup_id=setup_1&postprocessor=fanuc")
    assert gc_shifted.status_code == 200
    shifted_nc = gc_shifted.json()["setups"][0]["gcode"]
    assert shifted_nc != base_nc
    assert "WCS G54 DATUM SHIFT" in shifted_nc
    iso_rep = verify_iso6983(shifted_nc, dialect="fanuc")
    assert iso_rep.valid, iso_rep.model_dump()

    # Relocate G54 onto a picked B-Rep face
    mesh = client.get(f"/api/parts/{part_id}/mesh")
    assert mesh.status_code == 200
    face_id = mesh.json()["faces"][0]["face_id"]
    upd_face = client.put(
        f"/api/projects/{project_id}/setups/setup_1",
        json={"datum_preset": "picked_face", "datum_face_id": face_id},
    )
    assert upd_face.status_code == 200, upd_face.text
    assert upd_face.json()["project"]["setups"][0]["wcs"]["datum_preset"] == "picked_face"


def test_lathe_radial_allowance_stickout_and_project_tools_csv_json_export(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "fitting"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_sl30", "postprocessor": "haas"},
    )
    assert plan.status_code == 200
    project_id = plan.json()["project_id"]

    upd = client.put(
        f"/api/projects/{project_id}/setups/setup_1",
        json={"radial_allowance": 3.0, "stickout_mm": 72.0, "datum_z": -2.0, "datum_preset": "custom"},
    )
    assert upd.status_code == 200, upd.text
    s0 = upd.json()["project"]["setups"][0]
    assert s0["stock"]["radial_allowance"] == 3.0
    assert s0["stock"]["stickout_mm"] == 72.0
    assert s0["wcs"]["chuck_z_limit"] == -72.0
    assert s0["wcs"]["datum_z"] == -2.0

    # Export project tool table as CSV and JSON, then re-import into library
    exp_csv = client.get(f"/api/projects/{project_id}/tools/export?format=csv")
    assert exp_csv.status_code == 200
    assert "text/csv" in exp_csv.headers.get("content-type", "")
    csv_lines = [ln for ln in exp_csv.text.splitlines() if ln.strip()]
    assert len(csv_lines) >= 2
    assert "diameter" in csv_lines[0].lower()

    exp_json = client.get(f"/api/projects/{project_id}/tools/export?format=json")
    assert exp_json.status_code == 200
    tools_list = json.loads(exp_json.text)
    assert isinstance(tools_list, list) and len(tools_list) >= 3

    imp = client.post(
        "/api/libraries/tools/import",
        json={"content": exp_csv.text, "format": "csv", "merge": True, "strict": False},
    )
    assert imp.status_code == 200, imp.text
    assert imp.json()["imported_count"] >= 3

    # Verify turning G-code with datum_z shift is valid and contains shift marker
    gc = client.get(f"/api/projects/{project_id}/gcode?setup_id=setup_1&postprocessor=haas")
    assert gc.status_code == 200
    nc = gc.json()["setups"][0]["gcode"]
    assert "WCS G54 DATUM SHIFT" in nc
    assert re.search(r"Z-?\d+", nc)
    iso_rep = verify_iso6983(nc, dialect="haas")
    assert iso_rep.valid, iso_rep.model_dump()
