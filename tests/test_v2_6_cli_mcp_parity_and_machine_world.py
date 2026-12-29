"""Milestone v2.6 tests: CLI parity, MCP server parity, AFR template checkbox, and 5-Axis Machine-World 3D transform."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from opencam import cli
from opencam.geometry import PocketPlateParams, generate_pocket_plate_step
from opencam.mcp import OpenCAMMCPServer, create_mcp_router
from opencam.service import OpenCAMService
from opencam.simulation.kinematics import forward_tool_axis, trunnion_world_transform

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. CLI Parity Tests (backplot, setup-sheet, nest)
# ---------------------------------------------------------------------------


def test_cli_backplot_valid_invalid_and_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good_nc = tmp_path / "good_mill.nc"
    good_nc.write_text(
        "%\n"
        "O1001 (V2.6 CLI BACKPLOT TEST)\n"
        "G21 G17 G40 G49 G80 G90\n"
        "T01 M06\n"
        "G54\n"
        "S8000 M03\n"
        "G00 X0.0 Y0.0 Z25.0\n"
        "G01 Z-2.0 F400.\n"
        "G01 X20.0 Y0.0 F800.\n"
        "G02 X20.0 Y20.0 I0.0 J10.0\n"
        "G00 Z25.0\n"
        "M05\n"
        "M30\n"
        "%\n",
        encoding="utf-8",
    )
    json_out = tmp_path / "bp_full.json"

    rc = cli.main(["backplot", str(good_nc), "--dialect", "auto", "--json-out", str(json_out)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["arcs_count"] == 1
    assert out["frame_count"] >= 4
    assert json_out.is_file()
    full = json.loads(json_out.read_text(encoding="utf-8"))
    assert full["valid"] is True
    assert len(full["frames"]) == out["frame_count"]

    # Heidenhain conversational dialect explicit check
    hh_file = tmp_path / "prog.h"
    hh_file.write_text(
        "0 BEGIN PGM TEST MM\n"
        "1 TOOL CALL 1 Z S6000\n"
        "2 L X+0 Y+0 Z+30 FMAX M3\n"
        "3 L Z-5 F300\n"
        "4 L X+40 Y+0 F600\n"
        "5 L Z+30 FMAX M30\n"
        "6 END PGM TEST MM\n",
        encoding="utf-8",
    )
    rc_hh = cli.main(["backplot", str(hh_file), "--dialect", "heidenhain"])
    assert rc_hh == 0
    out_hh = json.loads(capsys.readouterr().out)
    assert out_hh["dialect"] == "heidenhain"
    assert out_hh["valid"] is True

    # Invalid arc geometry (chord 40mm > 2 * R=5mm) -> exit code 1 with issues
    bad_nc = tmp_path / "bad_arc.nc"
    bad_nc.write_text(
        "G21 G17 G90\n"
        "T01 M06\n"
        "G00 X0. Y0. Z10.\n"
        "G01 Z-2. F300.\n"
        "G02 X40. Y0. R5. F500.\n"
        "M30\n",
        encoding="utf-8",
    )
    rc_bad = cli.main(["backplot", str(bad_nc), "--dialect", "fanuc"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["valid"] is False
    assert len(out_bad["issues"]) >= 1

    # Missing file -> exit code 1
    rc_miss = cli.main(["backplot", str(tmp_path / "does_not_exist.nc")])
    assert rc_miss == 1
    err_txt = capsys.readouterr().err
    assert "not found" in err_txt.lower()

    # Empty file -> exit code 1
    empty_nc = tmp_path / "empty.nc"
    empty_nc.write_text("   \n", encoding="utf-8")
    rc_empty = cli.main(["backplot", str(empty_nc)])
    assert rc_empty == 1
    assert "empty" in capsys.readouterr().err.lower()


def test_cli_setup_sheet_html_ru_rub_and_json_en_eur(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    step_file = generate_pocket_plate_step(tmp_path / "plate.step", PocketPlateParams())

    out_ru = tmp_path / "sheets" / "plate_ru.html"
    rc_ru = cli.main(
        [
            "setup-sheet",
            str(step_file),
            "--out",
            str(out_ru),
            "--lang",
            "ru",
            "--currency",
            "RUB",
            "--batch-size",
            "50",
            "--machine-rate",
            "4500",
        ]
    )
    assert rc_ru == 0
    summary_ru = json.loads(capsys.readouterr().out)
    assert summary_ru["lang"] == "ru"
    assert summary_ru["currency"] == "RUB"
    assert summary_ru["machine"] == "haas_vf2_mill"
    assert summary_ru["total_cost_per_part"] > 0.0
    assert out_ru.is_file()
    html_ru = out_ru.read_text(encoding="utf-8")
    assert "RUB" in html_ru
    assert "Карта наладки" in html_ru or "Ведомость" in html_ru or "Наладка" in html_ru

    out_json = tmp_path / "sheets" / "plate_en.json"
    rc_json = cli.main(
        [
            "setup-sheet",
            str(step_file),
            "--out",
            str(out_json),
            "--lang",
            "en",
            "--currency",
            "EUR",
        ]
    )
    assert rc_json == 0
    summary_json = json.loads(capsys.readouterr().out)
    assert summary_json["format"] == "json"
    assert summary_json["currency"] == "EUR"
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["economics"]["currency"] == "EUR"
    assert len(parsed["setups"]) >= 1

    # Missing STEP file -> exit code 1
    assert cli.main(["setup-sheet", str(tmp_path / "missing.step"), "--out", str(tmp_path / "x.html")]) == 1


def test_cli_nest_multi_wcs_and_single_wcs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    step_file = generate_pocket_plate_step(tmp_path / "nest_plate.step", PocketPlateParams())

    out_multi = tmp_path / "nest_multi"
    rc_multi = cli.main(
        [
            "nest",
            str(step_file),
            "--count",
            "4",
            "--mode",
            "multi_wcs",
            "--out",
            str(out_multi),
            "--sheet-width",
            "500",
            "--sheet-depth",
            "400",
        ]
    )
    assert rc_multi == 0
    summary_m = json.loads(capsys.readouterr().out)
    assert summary_m["placed_parts"] == 4
    assert summary_m["output_mode"] == "multi_wcs"
    assert summary_m["valid"] is True
    assert summary_m["backplot_valid"] is True
    assert summary_m["tool_changes_saved"] >= 0
    nc_path = Path(summary_m["nc_file"])
    rep_path = Path(summary_m["report_file"])
    assert nc_path.is_file()
    assert rep_path.is_file()
    nc_text = nc_path.read_text(encoding="utf-8")
    for wcs in ("G54", "G55", "G56", "G57"):
        assert wcs in nc_text

    out_single = tmp_path / "nest_single"
    rc_single = cli.main(
        [
            "nest",
            str(step_file),
            "--count",
            "3",
            "--mode",
            "single_wcs",
            "--layout",
            "compact_2d",
            "--out",
            str(out_single),
            "--sheet-width",
            "500",
            "--sheet-depth",
            "400",
        ]
    )
    assert rc_single == 0
    summary_s = json.loads(capsys.readouterr().out)
    assert summary_s["placed_parts"] == 3
    assert summary_s["output_mode"] == "single_wcs"
    assert summary_s["layout_mode"] == "compact_2d"
    assert summary_s["valid"] is True

    # Missing STEP -> exit code 1
    assert cli.main(["nest", str(tmp_path / "no_part.step"), "--count", "2", "--mode", "multi_wcs", "--out", str(tmp_path / "x")]) == 1


# ---------------------------------------------------------------------------
# 2. MCP Server Parity Tests (5 new tools + HTTP /mcp + validation errors)
# ---------------------------------------------------------------------------


def test_mcp_v2_6_five_new_tools_over_streamable_http(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp_ws")
    mcp = OpenCAMMCPServer(svc)

    app = FastAPI()
    app.include_router(create_mcp_router(mcp))
    client = TestClient(app)

    # Health check exposes all new tools
    health = client.get("/mcp/health")
    assert health.status_code == 200
    h_tools = set(health.json()["tools"])
    expected_new = {
        "cam_backplot_gcode",
        "cam_estimate_economics",
        "cam_generate_setup_sheet",
        "cam_nest_project",
        "cam_apply_template",
    }
    assert expected_new.issubset(h_tools)

    def rpc(req_id: int, method: str, params: dict | None = None) -> dict:
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        r = client.post("/mcp", json=payload)
        assert r.status_code == 200
        return r.json()

    # tools/list & resources/list (including opencam://templates)
    tools_res = rpc(1, "tools/list")["result"]["tools"]
    assert expected_new.issubset({t["name"] for t in tools_res})

    res_list = rpc(2, "resources/list")["result"]["resources"]
    assert any(r["uri"] == "opencam://templates" for r in res_list)
    tpl_res = rpc(3, "resources/read", {"uri": "opencam://templates"})["result"]
    templates = json.loads(tpl_res["contents"][0]["text"])
    assert len(templates) >= 1

    # Build a 3-axis pocket plate project via MCP
    part = rpc(
        4,
        "tools/call",
        {"name": "cam_generate_reference_part", "arguments": {"family": "pocket_plate"}},
    )["result"]["structuredContent"]
    plan = rpc(
        5,
        "tools/call",
        {
            "name": "cam_plan_operations",
            "arguments": {"part_id": part["part_id"], "machine_key": "haas_vf2_mill", "postprocessor": "haas"},
        },
    )["result"]["structuredContent"]
    project_id = plan["project_id"]

    # Tool 1: cam_estimate_economics
    econ_resp = rpc(
        6,
        "tools/call",
        {
            "name": "cam_estimate_economics",
            "arguments": {
                "project_id": project_id,
                "batch_size": 250,
                "machine_hourly_rate": 80.0,
                "currency": "EUR",
            },
        },
    )
    assert "error" not in econ_resp, econ_resp
    econ = econ_resp["result"]["structuredContent"]
    assert econ["currency"] == "EUR"
    assert econ["batch_size"] == 250
    assert econ["total_cost_per_part"] > 0
    assert len(econ["tools"]) >= 1

    # Tool 2: cam_generate_setup_sheet (HTML + file write, and JSON)
    sheet_html_path = tmp_path / "mcp_sheet_ru.html"
    sheet_resp = rpc(
        7,
        "tools/call",
        {
            "name": "cam_generate_setup_sheet",
            "arguments": {
                "project_id": project_id,
                "format": "html",
                "lang": "ru",
                "currency": "RUB",
                "out_path": str(sheet_html_path),
            },
        },
    )
    assert "error" not in sheet_resp, sheet_resp
    sheet_data = sheet_resp["result"]["structuredContent"]
    assert sheet_data["format"] == "html"
    assert sheet_data["lang"] == "ru"
    assert sheet_data["currency"] == "RUB"
    assert sheet_html_path.is_file()
    assert "RUB" in sheet_data["html"]

    sheet_json_resp = rpc(
        8,
        "tools/call",
        {
            "name": "cam_generate_setup_sheet",
            "arguments": {"project_id": project_id, "format": "json", "lang": "en", "currency": "USD"},
        },
    )
    assert "error" not in sheet_json_resp, sheet_json_resp
    assert sheet_json_resp["result"]["structuredContent"]["setup_sheet"]["economics"]["currency"] == "USD"

    # Tool 3: cam_nest_project (multi_wcs + out_dir)
    nest_dir = tmp_path / "mcp_nest_out"
    nest_resp = rpc(
        9,
        "tools/call",
        {
            "name": "cam_nest_project",
            "arguments": {
                "project_id": project_id,
                "part_count": 4,
                "output_mode": "multi_wcs",
                "sheet_width_mm": 500.0,
                "sheet_depth_mm": 400.0,
                "consolidate_tools": True,
                "out_dir": str(nest_dir),
            },
        },
    )
    assert "error" not in nest_resp, nest_resp
    nest_data = nest_resp["result"]["structuredContent"]
    assert nest_data["placed_parts"] == 4
    assert nest_data["verification"]["valid"] is True
    assert nest_data["backplot_valid"] is True
    assert Path(nest_data["output_file"]).is_file()

    # Tool 4: cam_backplot_gcode (both inline gcode text and file_path)
    bp_resp = rpc(
        10,
        "tools/call",
        {
            "name": "cam_backplot_gcode",
            "arguments": {"gcode": nest_data["gcode"], "dialect": "haas"},
        },
    )
    assert "error" not in bp_resp, bp_resp
    bp_data = bp_resp["result"]["structuredContent"]
    assert bp_data["valid"] is True
    assert bp_data["dialect"] == "haas"
    assert len(bp_data["frames"]) > 10

    bp_file_resp = rpc(
        11,
        "tools/call",
        {
            "name": "cam_backplot_gcode",
            "arguments": {"file_path": nest_data["output_file"], "dialect": "auto"},
        },
    )
    assert "error" not in bp_file_resp, bp_file_resp
    assert bp_file_resp["result"]["structuredContent"]["valid"] is True

    # Tool 5: cam_apply_template (both adapt_geometry=True and adapt_geometry=False)
    mill_tpl = next(
        (t for t in templates if t.get("category") in {"milling_3axis", "milling", "pocket"} or "pocket" in t["id"].lower()),
        templates[0],
    )
    tpl_adapt_resp = rpc(
        12,
        "tools/call",
        {
            "name": "cam_apply_template",
            "arguments": {
                "project_id": project_id,
                "template_id": mill_tpl["id"],
                "material_override": "aluminum_6061",
                "adapt_geometry": True,
            },
        },
    )
    assert "error" not in tpl_adapt_resp, tpl_adapt_resp
    tpl_adapt = tpl_adapt_resp["result"]["structuredContent"]
    assert tpl_adapt["target_material"] == "aluminum_6061"
    assert tpl_adapt["operations_applied"] >= 1

    tpl_raw_resp = rpc(
        13,
        "tools/call",
        {
            "name": "cam_apply_template",
            "arguments": {
                "project_id": project_id,
                "template_id": mill_tpl["id"],
                "adapt_geometry": False,
            },
        },
    )
    assert "error" not in tpl_raw_resp, tpl_raw_resp
    assert tpl_raw_resp["result"]["structuredContent"]["geometry_adapted"] is False


def test_mcp_v2_6_validation_and_error_paths(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp_err_ws")
    mcp = OpenCAMMCPServer(svc)
    app = FastAPI()
    app.include_router(create_mcp_router(mcp))
    client = TestClient(app)

    def call_tool(req_id: int, name: str, arguments: dict) -> dict:
        r = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
        )
        assert r.status_code == 200
        return r.json()

    # Empty gcode & missing file_path -> -32602
    r1 = call_tool(1, "cam_backplot_gcode", {"gcode": "   "})
    assert r1["error"]["code"] == -32602

    # Non-existent file_path -> -32602
    r2 = call_tool(2, "cam_backplot_gcode", {"file_path": str(tmp_path / "nope.nc")})
    assert r2["error"]["code"] == -32602

    # Invalid dialect -> -32602
    r3 = call_tool(3, "cam_backplot_gcode", {"gcode": "G00 X0 Y0 Z10", "dialect": "unknown_ctrl"})
    assert r3["error"]["code"] == -32602

    # Invalid economics batch_size=0 -> -32602
    r4 = call_tool(4, "cam_estimate_economics", {"project_id": "proj_x", "batch_size": 0})
    assert r4["error"]["code"] == -32602

    # Unknown project_id for economics -> error
    r5 = call_tool(5, "cam_estimate_economics", {"project_id": "proj_missing"})
    assert "error" in r5
    assert "Unknown project_id" in r5["error"]["message"]

    # Invalid setup sheet format -> -32602
    part = svc.generate_reference_part("pocket_plate")
    proj = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill")
    r6 = call_tool(6, "cam_generate_setup_sheet", {"project_id": proj.project_id, "format": "pdf"})
    assert r6["error"]["code"] == -32602

    # Invalid nesting base_wcs -> -32602
    r7 = call_tool(7, "cam_nest_project", {"project_id": proj.project_id, "base_wcs": "G99"})
    assert r7["error"]["code"] == -32602

    # Missing template_id for cam_apply_template -> -32602
    r8 = call_tool(8, "cam_apply_template", {"project_id": proj.project_id})
    assert r8["error"]["code"] == -32602

    # Unknown template_id -> error
    r9 = call_tool(9, "cam_apply_template", {"project_id": proj.project_id, "template_id": "tpl_nonexistent"})
    assert "error" in r9


# ---------------------------------------------------------------------------
# 3. Studio UI Controls & 5-Axis Machine-World 3D Transform Parity Tests
# ---------------------------------------------------------------------------


def test_ui_machine_world_and_adapt_geometry_controls_present() -> None:
    html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    vp_js = (REPO_ROOT / "frontend" / "js" / "viewport3d.js").read_text(encoding="utf-8")
    main_js = (REPO_ROOT / "frontend" / "js" / "main.js").read_text(encoding="utf-8")
    panels_js = (REPO_ROOT / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")

    # Machine World toggle & Three.js hierarchy
    assert 'id="chkMachineWorld"' in html
    assert "Machine World" in html
    assert "workpiecePivot" in vp_js
    assert "workpiecePlatter" in vp_js
    assert "workpieceLocalOffset" in vp_js
    assert "export function setMachineWorldMode" in vp_js
    assert "export function trunnionWorldTransform" in vp_js
    assert "setMachineWorldMode" in main_js
    assert 'getElementById("chkMachineWorld")' in main_js

    # Setup / Templates Adapt to Part Geometry checkbox
    assert 'id="chkTplAdaptGeom"' in panels_js
    assert "Adapt to Part Geometry" in panels_js
    assert "adapt_geometry: adaptGeometry" in panels_js


def test_machine_world_js_transform_matches_python_kinematics_exact() -> None:
    """Verify JS trunnionWorldTransform matches Python trunnion_world_transform 1-to-1 and aligns tool axis to +Z."""
    vp_src = (REPO_ROOT / "frontend" / "js" / "viewport3d.js").read_text(encoding="utf-8")
    start_idx = vp_src.index("export function trunnionWorldTransform(")
    end_idx = vp_src.index("function _isMachineWorldSupported()")
    fn_src = vp_src[start_idx:end_idx].replace("export function ", "function ")

    cases = [
        # (pt, a_deg, b_deg, c_deg, pivot_z, kin)
        ((15.0, -22.5, 18.0), 30.0, 0.0, 45.0, -42.0, "AC_TABLE"),
        ((-30.0, 12.0, -5.0), -65.0, 0.0, 135.0, -38.0, "AC_TABLE"),
        ((25.0, 14.0, 10.0), 0.0, 40.0, -60.0, -40.0, "BC_TABLE"),
        ((-18.0, -9.0, 22.0), 0.0, -55.0, 210.0, -35.0, "BC_TABLE"),
        ((10.0, 20.0, 5.0), 0.0, 25.0, 90.0, -40.0, "BC_HEAD_TABLE"),
        # Pivot center must remain invariant under all rotations
        ((0.0, 0.0, -42.0), 47.5, 0.0, 123.4, -42.0, "AC_TABLE"),
        ((0.0, 0.0, -38.0), 0.0, -52.0, -77.0, -38.0, "BC_TABLE"),
    ]

    node_script = (
        fn_src
        + "\nconst cases = "
        + json.dumps(cases)
        + ";\n"
        + "const out = cases.map(([pt, a, b, c, pz, kin]) => trunnionWorldTransform(pt[0], pt[1], pt[2], a, b, c, pz, kin));\n"
        + "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "-e", node_script],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == len(cases)

    for (pt, a_deg, b_deg, c_deg, pivot_z, kin), js_pt in zip(cases, js_results):
        py_pt = trunnion_world_transform(pt, a_deg, b_deg, c_deg, pivot_z, kin)
        assert js_pt["x"] == pytest.approx(py_pt[0], abs=1e-6)
        assert js_pt["y"] == pytest.approx(py_pt[1], abs=1e-6)
        assert js_pt["z"] == pytest.approx(py_pt[2], abs=1e-6)

        # Verify pivot point invariance
        if pt == (0.0, 0.0, pivot_z):
            assert js_pt["x"] == pytest.approx(0.0, abs=1e-9)
            assert js_pt["y"] == pytest.approx(0.0, abs=1e-9)
            assert js_pt["z"] == pytest.approx(pivot_z, abs=1e-9)

        # For tilting rotary tables (AC_TABLE / BC_TABLE), R_{W->M} maps tool axis to vertical (0, 0, 1)
        if kin in {"AC_TABLE", "BC_TABLE"}:
            ax_w = forward_tool_axis(a_deg, b_deg, c_deg, kin)
            tip_m = trunnion_world_transform(pt, a_deg, b_deg, c_deg, pivot_z, kin)
            top_m = trunnion_world_transform(
                (pt[0] + ax_w[0] * 10.0, pt[1] + ax_w[1] * 10.0, pt[2] + ax_w[2] * 10.0),
                a_deg,
                b_deg,
                c_deg,
                pivot_z,
                kin,
            )
            axis_m = ((top_m[0] - tip_m[0]) / 10.0, (top_m[1] - tip_m[1]) / 10.0, (top_m[2] - tip_m[2]) / 10.0)
            assert math.isclose(axis_m[0], 0.0, abs_tol=1e-4)
            assert math.isclose(axis_m[1], 0.0, abs_tol=1e-4)
            assert math.isclose(axis_m[2], 1.0, abs_tol=1e-4)


def test_backplot_auto_dialect_uses_extension_and_okuma_g15(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI & MCP backplot --dialect auto must honor .mpf/.min/.eia/.h extension hints and Okuma G15 Hn."""
    mpf = tmp_path / "minimal.mpf"
    mpf.write_text("G90 G54\nT1 D1\nM6\nS3000 M3\nG0 X0 Y0 Z20\nG1 Z-2 F200\nG1 X30 F500\nM30\n", encoding="utf-8")

    okuma_min = tmp_path / "minimal.min"
    okuma_min.write_text("G90 G15 H1\nT01 M06\nS3000 M03\nG00 X0 Y0 Z20\nG01 Z-2 F200\nG01 X30 F500\nM02\n", encoding="utf-8")

    mazak_eia = tmp_path / "minimal.eia"
    mazak_eia.write_text("G90 G54\nT01 M06\nS3000 M03\nG00 X0 Y0 Z20\nG01 Z-2 F200\nG01 X30 F500\nM30\n", encoding="utf-8")

    for path, expected_dialect in ((mpf, "sinumerik"), (okuma_min, "okuma"), (mazak_eia, "mazak")):
        rc = cli.main(["backplot", str(path), "--dialect", "auto"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["dialect"] == expected_dialect
        assert out["valid"] is True

    # MCP cam_backplot_gcode with file_path must behave identically
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    mcp = OpenCAMMCPServer(svc)
    for path, expected_dialect in ((mpf, "sinumerik"), (okuma_min, "okuma"), (mazak_eia, "mazak")):
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "cam_backplot_gcode", "arguments": {"file_path": str(path), "dialect": "auto"}},
            }
        )
        assert resp is not None and "error" not in resp
        assert resp["result"]["structuredContent"]["dialect"] == expected_dialect


def test_cli_nest_tiny_sheet_does_not_create_empty_out_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    step_file = generate_pocket_plate_step(tmp_path / "plate.step", PocketPlateParams())
    out_dir = tmp_path / "should_not_exist"
    rc = cli.main(
        [
            "nest",
            str(step_file),
            "--count",
            "4",
            "--mode",
            "multi_wcs",
            "--sheet-width",
            "50",
            "--sheet-depth",
            "50",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 1
    assert "does not fit" in capsys.readouterr().err.lower()
    assert not out_dir.exists()


def test_mcp_null_optional_params_and_missing_required_params_and_stdio(tmp_path: Path) -> None:
    """MCP tools must treat JSON null optionals as defaults, reject missing required params with -32602, and work over stdio."""
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp_null_ws")
    mcp = OpenCAMMCPServer(svc)
    part = svc.generate_reference_part("pocket_plate")
    proj = svc.plan_operations(part.part_id, machine_key="haas_vf2_mill")
    pid = proj.project_id
    tpl_id = next(
        (t["id"] for t in svc.list_library_templates() if "pocket" in t["id"].lower()),
        svc.list_library_templates()[0]["id"],
    )

    def call(name: str, arguments: dict) -> dict:
        resp = mcp.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        )
        assert resp is not None
        return resp

    # 1. JSON null optional parameters must fall back to defaults (no -32000 TypeError!)
    r_bp = call(
        "cam_backplot_gcode",
        {"gcode": "G21 G17 G90\nG00 X0 Y0 Z10\nG01 X20 F500\nM30\n", "dialect": None, "arc_subdiv_deg": None, "max_call_depth": None},
    )
    assert "error" not in r_bp, r_bp
    assert r_bp["result"]["structuredContent"]["valid"] is True

    r_sheet = call(
        "cam_generate_setup_sheet",
        {"project_id": pid, "format": None, "lang": None, "paper": None, "batch_size": None, "machine_hourly_rate": None, "currency": None},
    )
    assert "error" not in r_sheet, r_sheet
    assert r_sheet["result"]["structuredContent"]["format"] == "html"
    assert r_sheet["result"]["structuredContent"]["currency"] == "USD"

    # adapt_geometry=None must preserve default True (not silently flip to False via bool(None))
    r_tpl = call(
        "cam_apply_template",
        {"project_id": pid, "template_id": tpl_id, "adapt_geometry": None, "replace_operations": None},
    )
    assert "error" not in r_tpl, r_tpl
    assert r_tpl["result"]["structuredContent"]["geometry_adapted"] is True

    # 2. Missing required parameters across tools must return JSON-RPC -32602 (not -32000 KeyError)
    for tool_name in ("cam_import_step", "cam_plan_operations", "cam_generate_toolpath", "cam_simulate", "cam_postprocess", "cam_batch_variants", "cam_inspect_stcp"):
        err_resp = call(tool_name, {})
        assert err_resp["error"]["code"] == -32602, f"{tool_name} returned {err_resp}"

    # 3. Live stdio transport smoke check
    req_line = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "cam_backplot_gcode",
                "arguments": {"gcode": "G21 G17 G90\nG00 X0 Y0 Z10\nG01 X25 F400\nM30\n"},
            },
        }
    )
    proc = subprocess.run(
        [sys.executable, "-m", "opencam.mcp.server", "--transport", "stdio", "--workspace", str(tmp_path / "stdio_ws")],
        input=req_line + "\n",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["id"] == 7
    assert parsed["result"]["structuredContent"]["valid"] is True
