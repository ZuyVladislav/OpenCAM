"""Milestone 23: Interactive Technologist UX-2 contracts & GOST ESKD/ESTD setup sheet."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ux2_property_grid_instant_recalc_wcs_and_tool_filter() -> None:
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    main_js = (REPO_ROOT / "frontend" / "js" / "main.js").read_text(encoding="utf-8")
    panels_js = (REPO_ROOT / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")
    i18n_js = (REPO_ROOT / "frontend" / "js" / "i18n.js").read_text(encoding="utf-8")

    # Property Grid instant WCS G54..G59 & instant recalc hooks
    assert 'id="propWcsSelect"' in html
    for wcs in ("G54", "G55", "G56", "G57", "G58", "G59"):
        assert f'value="{wcs}"' in html
    assert "lbl_wcs" in i18n_js
    assert 'getElementById("propWcsSelect")' in main_js
    assert '["chkHexBar", "chkG71", "chkG76", "chkTnrc"]' in main_js

    # Tool filter & single machine-spec card in Setup tab
    assert 'id="toolFilterInput"' in panels_js
    assert panels_js.count('id="machineInfoCard"') == 1


def test_gost_setup_sheet_ru_has_wcs_tools_and_rub(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_m23")
    client = TestClient(app)
    pid = client.post("/api/parts/generate", json={"family": "fitting"}).json()["part_id"]
    proj_id = client.post("/api/projects/plan", json={"part_id": pid, "machine_key": "baltsystem_nc210_lathe"}).json()["project_id"]
    client.put(f"/api/projects/{proj_id}/setups/setup_1", json={"wcs_code": "G56", "material": "steel_40x"})
    r = client.get(f"/api/projects/{proj_id}/setup-sheet?format=html&lang=ru&paper=a4_landscape&currency=RUB")
    assert r.status_code == 200
    body = r.text
    assert '<html lang="ru">' in body
    assert "G56" in body
    assert "RUB" in body
    assert "налад" in body.lower() or "ведомост" in body.lower()
