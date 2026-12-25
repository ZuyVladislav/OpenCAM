"""Tests for Wave W7: single-operation recalculation, printable Setup Sheet (HTML/JSON), and offline Studio UX."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.reports import SetupSheetData, generate_setup_sheet_html
from opencam.service import OpenCAMService

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
_EXTERNAL_URL_RE = re.compile(r"https?://|//cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr", re.IGNORECASE)


def _create_fitting_project(client: TestClient) -> tuple[str, str]:
    gen = client.post("/api/parts/generate", json={"family": "fitting"})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]
    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_sl30", "postprocessor": "haas"},
    )
    assert plan.status_code == 200
    return part_id, plan.json()["project_id"]


def test_single_operation_recalculate_reuses_other_toolpaths(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_recalc")
    part = svc.generate_reference_part("fitting")
    plan = svc.plan_operations(part.part_id, machine_key="haas_sl30", postprocessor="haas")
    pid = plan.project_id
    svc.generate_toolpath(pid)
    svc.simulate(pid, include_mesh=False)
    svc.postprocess(pid, postprocessor="haas")

    sess = svc._projects[pid]
    s1 = sess.project.setups[0]
    assert len(s1.operations) >= 3
    # Pick an interior turning rough/finish operation
    target_op = s1.operations[2]
    orig_tp_by_id = {op_tp.operation_id: op_tp for op_tp in sess.toolpaths["setup_1"].operations}
    assert target_op.id in orig_tp_by_id
    assert "setup_1" in sess.simulations
    assert "setup_2" in sess.simulations
    assert "setup_1:haas" in sess.gcodes
    assert "setup_2:haas" in sess.gcodes

    # Mutate target operation parameter (toggle TNRC G42 / depth_of_cut)
    updated_op = target_op.model_copy(deep=True)
    updated_op.params["use_tnrc"] = True
    if "depth_of_cut" in updated_op.params:
        updated_op.params["depth_of_cut"] = max(0.5, float(updated_op.params["depth_of_cut"]) * 0.5)

    from opencam.cam import calculate_operation as real_calc_op

    calls: list[str] = []

    def spy_calc_op(op, *args, **kwargs):
        calls.append(op.id)
        return real_calc_op(op, *args, **kwargs)

    with patch("opencam.service.calculate_operation", side_effect=spy_calc_op):
        res = svc.recalculate_operation(pid, "setup_1", target_op.id, updated_op=updated_op)

    # Strictly only target operation recalculated
    assert calls == [target_op.id]
    assert res.recalculated_count == 1
    assert res.reused_count == sum(1 for o in s1.operations if o.enabled and o.id != target_op.id)
    assert res.recalc_ms >= 0.0

    # All other OperationToolpath objects must be identical (exact same cached instances)
    new_tp_by_id = {op_tp.operation_id: op_tp for op_tp in sess.toolpaths["setup_1"].operations}
    assert new_tp_by_id[target_op.id] is not orig_tp_by_id[target_op.id]
    for oid, orig_obj in orig_tp_by_id.items():
        if oid != target_op.id:
            assert new_tp_by_id[oid] is orig_obj

    # Cache invalidated ONLY for setup_1
    assert "setup_1" not in sess.simulations
    assert "setup_1:haas" not in sess.gcodes
    assert "setup_2" in sess.simulations
    assert "setup_2:haas" in sess.gcodes

    # Updated G-code reflects the single-op edit (G42)
    gc_after = svc.postprocess(pid, setup_id="setup_1", postprocessor="haas").setups[0].gcode
    assert "G42" in gc_after

    # Disable operation -> 0 calls to calculate_operation, all remaining reused
    disabled_op = updated_op.model_copy(deep=True)
    disabled_op.enabled = False
    calls.clear()
    with patch("opencam.service.calculate_operation", side_effect=spy_calc_op):
        res_off = svc.recalculate_operation(pid, "setup_1", target_op.id, updated_op=disabled_op)
    assert calls == []
    assert res_off.recalculated_count == 0
    assert target_op.id not in {o.operation_id for o in sess.toolpaths["setup_1"].operations}
    for oid, orig_obj in orig_tp_by_id.items():
        if oid != target_op.id:
            assert any(o is orig_obj for o in sess.toolpaths["setup_1"].operations)

    # Re-enable operation -> only target operation recalculated
    reenabled_op = updated_op.model_copy(deep=True)
    reenabled_op.enabled = True
    calls.clear()
    with patch("opencam.service.calculate_operation", side_effect=spy_calc_op):
        res_on = svc.recalculate_operation(pid, "setup_1", target_op.id, updated_op=reenabled_op)
    assert calls == [target_op.id]
    assert res_on.recalculated_count == 1
    assert target_op.id in {o.operation_id for o in sess.toolpaths["setup_1"].operations}


def test_recalculate_operation_rest_endpoint_and_errors(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_api_recalc")
    client = TestClient(app)
    _, pid = _create_fitting_project(client)

    calc = client.post(f"/api/projects/{pid}/calculate")
    assert calc.status_code == 200
    proj = client.get(f"/api/projects/{pid}").json()
    op = proj["setups"][0]["operations"][1]

    # Empty body recalculate (quick refresh)
    r_quick = client.post(f"/api/projects/{pid}/setups/setup_1/operations/{op['id']}/recalculate")
    assert r_quick.status_code == 200, r_quick.text
    body = r_quick.json()
    assert body["op_id"] == op["id"]
    assert body["recalculated_count"] == 1
    assert body["reused_count"] >= 1
    assert body["recalc_ms"] >= 0.0
    assert body["setup_summary"]["setup_id"] == "setup_1"

    # Error handling
    assert client.post(f"/api/projects/missing/setups/setup_1/operations/{op['id']}/recalculate").status_code == 404
    assert client.post(f"/api/projects/{pid}/setups/setup_99/operations/{op['id']}/recalculate").status_code == 404
    assert client.post(f"/api/projects/{pid}/setups/setup_1/operations/no_such_op/recalculate").status_code == 404

    bad_op = dict(op)
    bad_op["tool_id"] = "NON_EXISTENT_TOOL"
    assert client.post(f"/api/projects/{pid}/setups/setup_1/operations/{op['id']}/recalculate", json=bad_op).status_code == 404


def test_setup_sheet_html_and_json_endpoints(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_setup_sheet")
    client = TestClient(app)
    _, pid = _create_fitting_project(client)

    # Run simulation so safety summary includes collision status
    assert client.post(f"/api/projects/{pid}/simulate").status_code == 200

    # HTML format (default)
    r_html = client.get(f"/api/projects/{pid}/setup-sheet?format=html")
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    html_text = r_html.text

    # Zero external URLs / CDN
    assert _EXTERNAL_URL_RE.search(html_text) is None, "Setup sheet HTML must be 100% offline"
    # Classic printable B&W style rules
    assert "@media print" in html_text
    assert "window.print()" in html_text
    assert "Print / Save as PDF" in html_text
    assert "#ffffff" in html_text.lower()
    assert "#000000" in html_text.lower()

    # Key engineering sections and values
    for token in (
        "Tooling Setup List",
        "Operation Sheet",
        "Safety Verification Summary",
        "G54",
        "Chuck Z Limit",
        "Kienzle Pc / Pmax",
        "HAAS SL-30",
        "T01",
        "PASS",
        "0 collisions",
    ):
        assert token in html_text, f"Missing '{token}' in setup sheet HTML"

    # Must not leak workspace absolute directory paths
    assert str(tmp_path) not in html_text

    # JSON format
    r_json = client.get(f"/api/projects/{pid}/setup-sheet?format=json")
    assert r_json.status_code == 200
    parsed = SetupSheetData.model_validate(r_json.json())
    assert len(parsed.setups) == 2
    assert len(parsed.tools) >= 3
    assert parsed.total_time_sec > 0
    assert parsed.setups[0].wcs_code == "G54"
    assert parsed.setups[0].chuck_z_limit is not None
    assert parsed.setups[0].safety.gcode_valid is True
    assert parsed.setups[0].safety.collision_free is True
    assert any(op.cutting_power_kw > 0 for op in parsed.setups[0].operations)

    # Filtered setup_id
    r_s1 = client.get(f"/api/projects/{pid}/setup-sheet?format=json&setup_id=setup_1")
    assert r_s1.status_code == 200
    assert len(r_s1.json()["setups"]) == 1
    assert r_s1.json()["setups"][0]["setup_id"] == "setup_1"

    # Invalid format -> 422, missing project/setup -> 404
    assert client.get(f"/api/projects/{pid}/setup-sheet?format=xml").status_code == 422
    assert client.get("/api/projects/missing/setup-sheet").status_code == 404
    assert client.get(f"/api/projects/{pid}/setup-sheet?setup_id=setup_99").status_code == 404


def test_setup_sheet_xss_escaping_and_milling_project(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_mill_sheet")
    part = svc.generate_reference_part("pocket_plate")
    plan = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill", postprocessor="haas")
    proj = svc.get_project(plan.project_id)
    proj.name = 'Plate <script>alert("x")</script>'
    proj.setups[0].operations[0].name = "Face <b>top</b>"
    svc.update_project(plan.project_id, proj)

    html_out = svc.generate_setup_sheet(plan.project_id, fmt="html")
    assert isinstance(html_out, str)
    assert "<script>alert" not in html_out
    assert "&lt;script&gt;alert" in html_out
    assert "&lt;b&gt;top&lt;/b&gt;" in html_out
    assert "N/A (milling fixture)" in html_out

    # Direct function API contract
    sess = svc._projects[plan.project_id]
    direct_html = generate_setup_sheet_html(sess.project, sess.toolpaths, sess.simulations, {})
    assert "Tooling Setup List" in direct_html


def test_frontend_offline_clean_and_w7_controls_present() -> None:
    checked_files = [
        _FRONTEND_DIR / "index.html",
        _FRONTEND_DIR / "styles.css",
        _FRONTEND_DIR / "wasm_sim.js",
        *sorted((_FRONTEND_DIR / "js").glob("*.js")),
    ]
    assert len(checked_files) >= 6
    for fp in checked_files:
        content = fp.read_text(encoding="utf-8")
        assert _EXTERNAL_URL_RE.search(content) is None, f"External URL found in {fp.name}"

    index_html = (_FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    panels_js = (_FRONTEND_DIR / "js" / "panels.js").read_text(encoding="utf-8")
    main_js = (_FRONTEND_DIR / "js" / "main.js").read_text(encoding="utf-8")

    assert 'id="btnSetupSheet"' in index_html
    assert "Apply &amp; Recalc Op" in panels_js
    assert "op-recalc-btn" in panels_js
    assert "op-toggle" in panels_js
    assert "/setup-sheet" in main_js
    assert "/recalculate" in main_js


@pytest.mark.parametrize("bad_fmt", ["pdf", "csv", ""])
def test_setup_sheet_rejects_unsupported_formats(tmp_path: Path, bad_fmt: str) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws_bad_fmt")
    part = svc.generate_reference_part("shaft")
    plan = svc.plan_operations(part.part_id, machine_key="haas_sl30")
    with pytest.raises(ValueError):
        svc.generate_setup_sheet(plan.project_id, fmt=bad_fmt)
