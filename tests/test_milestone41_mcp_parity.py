"""Milestone 41 (PR #1): 100% REST <-> MCP parity audit and end-to-end JSON-RPC verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.mcp import OpenCAMMCPServer
from opencam.mcp.server import REST_TO_MCP_MAP
from opencam.service import OpenCAMService


def _collect_rest_api_routes(tmp_path: Path) -> set[tuple[str, str]]:
    app = create_app(workspace_dir=tmp_path / "app_ws")
    routes: set[tuple[str, str]] = set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        if not route.path.startswith("/api/"):
            continue
        for method in sorted(route.methods or ()):
            if method in {"HEAD", "OPTIONS"}:
                continue
            routes.add((method, route.path))
    return routes


def test_mcp_100pct_rest_route_parity(tmp_path: Path) -> None:
    """Every FastAPI `/api/*` endpoint must have a registered MCP tool in `REST_TO_MCP_MAP`."""
    rest_routes = _collect_rest_api_routes(tmp_path)
    assert len(rest_routes) >= 69

    mapped_routes = set(REST_TO_MCP_MAP.keys())
    missing_from_mcp = sorted(rest_routes - mapped_routes)
    stale_in_map = sorted(mapped_routes - rest_routes)
    assert not missing_from_mcp, f"REST endpoints missing from MCP REST_TO_MCP_MAP: {missing_from_mcp}"
    assert not stale_in_map, f"Stale entries in REST_TO_MCP_MAP not in FastAPI app: {stale_in_map}"

    mcp = OpenCAMMCPServer(OpenCAMService(workspace_dir=tmp_path / "mcp_ws"))
    tool_by_name = {t["name"]: t for t in mcp.tools}
    assert len(tool_by_name) == len(mcp.tools), "Duplicate MCP tool names detected"

    for (method, path), tool_name in REST_TO_MCP_MAP.items():
        assert tool_name in tool_by_name, f"Mapped tool '{tool_name}' for {method} {path} not registered"
        schema = tool_by_name[tool_name].get("inputSchema")
        assert isinstance(schema, dict) and schema.get("type") == "object"
        assert isinstance(tool_by_name[tool_name].get("description"), str)
        assert tool_by_name[tool_name]["description"].strip()


def test_mcp_health_and_resources_full_coverage(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    health = client.get("/mcp/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["rest_parity_count"] == len(REST_TO_MCP_MAP)
    assert payload["tool_count"] >= payload["rest_parity_count"]

    def rpc(req_id: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            body["params"] = params
        resp = client.post("/mcp", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert "error" not in data, data
        return data["result"]

    res_list = rpc(1, "resources/list")["resources"]
    uris = {r["uri"] for r in res_list}
    expected_uris = {
        "opencam://machines",
        "opencam://materials",
        "opencam://postprocessors",
        "opencam://templates",
        "opencam://tools",
        "opencam://holders",
    }
    assert expected_uris <= uris
    for idx, uri in enumerate(sorted(expected_uris), start=10):
        content = rpc(idx, "resources/read", {"uri": uri})["contents"][0]["text"]
        parsed = json.loads(content)
        assert isinstance(parsed, list)


def test_mcp_all_new_tool_groups_end_to_end(tmp_path: Path) -> None:
    """Exercise every new REST-parity MCP tool group end-to-end via JSON-RPC `tools/call`."""
    svc = OpenCAMService(workspace_dir=tmp_path / "e2e_ws")
    mcp = OpenCAMMCPServer(svc)
    seq = 0

    def call(tool: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal seq
        seq += 1
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": seq,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments or {}},
            }
        )
        assert resp is not None
        assert "error" not in resp, f"MCP tool {tool} failed: {resp}"
        return resp["result"]["structuredContent"]

    # 1. Health, materials, cutting calculator
    h = call("cam_health")
    assert h["status"] == "ok" and h["machines"] >= 10
    mats = call("cam_list_materials")["materials"]
    assert any(m["key"] == "steel_45" for m in mats)

    custom_mat = dict(mats[0])
    custom_mat["key"] = "custom_mcp_alloy"
    custom_mat["name"] = "Custom MCP Alloy"
    assert any(m["key"] == "custom_mcp_alloy" for m in call("cam_upsert_material", {"material": custom_mat})["materials"])
    calc = call(
        "cam_cutting_calc",
        {
            "tool": {
                "id": "T10",
                "number": 10,
                "offset": 10,
                "name": "EM10",
                "category": "endmill",
                "diameter": 10.0,
                "flutes": 4,
            },
            "material": "steel_45",
            "machine_key": "haas_vf2_mill",
            "ap_mm": 2.0,
            "ae_mm": 5.0,
        },
    )
    assert calc["rpm"] > 0 and calc["feed_per_min"] > 0
    assert all(m["key"] != "custom_mcp_alloy" for m in call("cam_delete_material", {"material_key": "custom_mcp_alloy"})["materials"])

    # 2. Machine Builder templates, validate & register
    mb_tpls = call("cam_machine_builder_templates")["templates"]
    assert len(mb_tpls) >= 2
    sample_yaml = next(iter(mb_tpls.values()))
    val = call("cam_machine_builder_validate", {"content": sample_yaml, "format": "yaml"})
    assert val["valid"] is True and val["node_count"] >= 2
    reg = call("cam_machine_builder_register", {"content": sample_yaml.replace(val["key"], "mcp_custom_mill_41"), "format": "yaml"})
    assert reg["registered"] is True and reg["profile"]["key"] == "mcp_custom_mill_41"

    # 3. Libraries CRUD (tools, holders, machines, templates)
    tool_obj = {
        "id": "T_MCP_1",
        "number": 11,
        "offset": 11,
        "name": "MCP Endmill D8",
        "category": "endmill",
        "diameter": 8.0,
        "flutes": 4,
    }
    assert any(t["id"] == "T_MCP_1" for t in call("cam_lib_upsert_tool", {"tool": tool_obj})["tools"])
    assert any(t["id"] == "T_MCP_1" for t in call("cam_lib_list_tools")["tools"])
    tool_obj2 = {
        "id": "T_MCP_2",
        "number": 12,
        "offset": 12,
        "name": "MCP Drill D6",
        "category": "drill",
        "diameter": 6.0,
        "flutes": 2,
    }
    assert any(t["id"] == "T_MCP_2" for t in call("cam_lib_upsert_tools_batch", {"tools": [tool_obj2]})["tools"])
    exported_tools = call("cam_lib_export_tools", {"format": "csv"})
    assert "T_MCP_1" in exported_tools["content"]
    imp_tools = call("cam_lib_import_tools", {"content": exported_tools["content"], "format": "csv", "merge": True})
    assert imp_tools["library_count"] >= 1
    assert all(t["id"] != "T_MCP_2" for t in call("cam_lib_delete_tool", {"tool_id": "T_MCP_2"})["tools"])

    holder_obj = {
        "id": "H_MCP_1",
        "name": "BT40 ER32 MCP",
        "taper": "BT40",
        "gauge_length_mm": 80.0,
        "body_diameter_mm": 50.0,
        "collet_diameter_mm": 32.0,
    }
    assert any(hd["id"] == "H_MCP_1" for hd in call("cam_lib_upsert_holder", {"holder": holder_obj})["holders"])
    assert any(hd["id"] == "H_MCP_1" for hd in call("cam_lib_list_holders")["holders"])
    holder_obj2 = {
        "id": "H_MCP_2",
        "name": "HSK63 MCP",
        "taper": "HSK63A",
        "gauge_length_mm": 90.0,
        "body_diameter_mm": 42.0,
        "collet_diameter_mm": 25.0,
    }
    assert any(hd["id"] == "H_MCP_2" for hd in call("cam_lib_upsert_holders_batch", {"holders": [holder_obj2]})["holders"])
    exported_holders = call("cam_lib_export_holders", {"format": "json"})
    assert "H_MCP_1" in exported_holders["content"]
    imp_holders = call("cam_lib_import_holders", {"content": exported_holders["content"], "format": "json", "merge": True})
    assert imp_holders["library_count"] >= 1
    assert all(hd["id"] != "H_MCP_2" for hd in call("cam_lib_delete_holder", {"holder_id": "H_MCP_2"})["holders"])

    lib_machines = call("cam_lib_list_machines")["machines"]
    assert len(lib_machines) >= 10
    custom_mach = dict(lib_machines[0])
    custom_mach["key"] = "mcp_lib_machine_41"
    custom_mach["name"] = "MCP Library Machine 41"
    assert any(m["key"] == "mcp_lib_machine_41" for m in call("cam_lib_upsert_machine", {"machine": custom_mach})["machines"])
    assert all(m["key"] != "mcp_lib_machine_41" for m in call("cam_lib_delete_machine", {"machine_key": "mcp_lib_machine_41"})["machines"])

    # 4. Postprocessor Builder, Presets & ISO-6983 Verifier
    presets = call("cam_list_post_presets")["presets"]
    assert len(presets) >= 5
    post_def = {
        "key": "mcp_custom_fanuc",
        "name": "MCP Custom Fanuc",
        "base_dialect": "fanuc",
        "comment_banner": "MCP PARITY POST",
        "post_config": {"arc_format": "ijk", "use_line_numbers": True, "line_number_step": 10},
    }
    call("cam_upsert_post_definition", {"definition": post_def})
    assert any(d["key"] == "mcp_custom_fanuc" for d in call("cam_list_post_definitions")["definitions"])
    exp_post = call("cam_export_post_definition", {"key": "mcp_custom_fanuc", "format": "yaml"})
    assert "mcp_custom_fanuc" in exp_post["content"]
    iso_res = call(
        "cam_verify_iso_gcode",
        {
            "gcode": "%\nO1001\nG21 G17 G40 G49 G80 G90\nT01 M06\nG54\nS6000 M03\nG00 X0. Y0. Z20.\nG01 Z-2. F300.\nG01 X25. F600.\nG00 Z20.\nM05\nM30\n%\n",
            "dialect": "fanuc",
        },
    )
    assert iso_res["valid"] is True

    # 5. Part Mesh, Project CRUD, Setup Update, Face/Edge/Bind Geometry, Operation CRUD, Simulation & Post Preview
    part = call("cam_generate_reference_part", {"family": "pocket_plate"})
    part_id = part["part_id"]
    mesh = call("cam_get_part_mesh", {"part_id": part_id, "include_geometry": False})
    assert mesh["face_count"] > 0 and mesh["edge_count"] > 0

    proj = call("cam_plan_operations", {"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"})
    pid = proj["project_id"]
    got_proj = call("cam_get_project", {"project_id": pid})
    assert got_proj["machine_key"] == "haas_vf2_mill"
    setup_id = got_proj["setups"][0]["id"]

    # Import & Update project roundtrip
    upd_proj = call("cam_update_project", {"project_id": pid, "project": got_proj})
    assert upd_proj["project_id"] == pid
    imported = call("cam_import_project", {"project": {**got_proj, "name": "MCP Imported Project 41"}})
    assert imported["project_id"] and imported["project"]["name"] == "MCP Imported Project 41"

    # Update setup datum/material
    upd_setup = call("cam_update_setup", {"project_id": pid, "setup_id": setup_id, "wcs_code": "G55", "allow_z_top": 1.5})
    assert upd_setup["project"]["setups"][0]["wcs"]["code"] == "G55"

    # From face, from edge, bind geometry
    face_id = mesh["faces"][0]["face_id"]
    edge_id = mesh["edges"][0]["edge_id"]
    from_face = call("cam_add_operation_from_face", {"project_id": pid, "setup_id": setup_id, "face_id": face_id})
    assert from_face["added_operation"]["id"]
    from_edge = call("cam_add_operation_from_edge", {"project_id": pid, "setup_id": setup_id, "edge_id": edge_id})
    assert from_edge["added_operation"]["id"]

    # Operation CRUD: add, clone, move, suppress, bind, recalculate, delete
    added = call("cam_add_operation", {"project_id": pid, "setup_id": setup_id, "kind": "mill_2d_contour", "name": "MCP Contour Op"})
    op_id = added["added_operation"]["id"]
    bound = call("cam_bind_geometry_to_operation", {"project_id": pid, "setup_id": setup_id, "op_id": op_id, "face_id": face_id})
    assert bound["operation"]["id"] == op_id
    cloned = call("cam_clone_operation", {"project_id": pid, "setup_id": setup_id, "op_id": op_id})
    clone_id = cloned["cloned_operation"]["id"]
    assert clone_id != op_id
    moved = call("cam_move_operation", {"project_id": pid, "setup_id": setup_id, "op_id": clone_id, "direction": "up"})
    assert moved["project"]["machine_key"] == "haas_vf2_mill"
    suppressed = call("cam_suppress_operation", {"project_id": pid, "setup_id": setup_id, "op_id": clone_id, "enabled": False})
    assert any(o["id"] == clone_id and o["enabled"] is False for o in suppressed["project"]["setups"][0]["operations"])
    recalc = call("cam_recalculate_operation", {"project_id": pid, "setup_id": setup_id, "op_id": op_id})
    assert recalc["project_id"] == pid
    deleted = call("cam_delete_operation", {"project_id": pid, "setup_id": setup_id, "op_id": clone_id})
    assert all(o["id"] != clone_id for o in deleted["project"]["setups"][0]["operations"])

    # Feed optimization & Templates save/list/delete
    fo_res = call("cam_update_feed_optimization", {"project_id": pid, "config": {"enabled": True, "max_boost_ratio": 1.25}})
    assert fo_res["project_id"] == pid
    saved_tpl = call("cam_lib_save_or_upsert_template", {"project_id": pid, "name": "MCP Plate Template"})
    tpl_id = saved_tpl["template"]["id"]
    assert any(t["id"] == tpl_id for t in call("cam_lib_list_templates")["templates"])
    assert all(t["id"] != tpl_id for t in call("cam_lib_delete_template", {"template_id": tpl_id})["templates"])

    # Simulation payload, deviation map, progressive step mesh
    call("cam_generate_toolpath", {"project_id": pid})
    call("cam_simulate", {"project_id": pid, "setup_id": setup_id})
    sim_payload = call("cam_get_simulation_payload", {"project_id": pid, "setup_id": setup_id})
    assert sim_payload["setup_id"] == setup_id and sim_payload["frame_count"] > 0
    dev = call("cam_get_deviation_map", {"project_id": pid, "setup_id": setup_id, "tolerance_mm": 0.05})
    assert "deviation_map" in dev
    step_mesh = call("cam_simulation_step_mesh", {"project_id": pid, "setup_id": setup_id, "frame_idx": 1})
    assert step_mesh["frame_idx"] == 1 and step_mesh["vertex_count"] > 0

    # Postprocessor live preview, download & project tool export
    preview = call(
        "cam_preview_postprocess",
        {"project_id": pid, "setup_id": setup_id, "postprocessor": "mcp_custom_fanuc"},
    )
    assert "MCP PARITY POST" in preview["gcode"] and preview["iso_verification"]["valid"] is True
    dl = call(
        "cam_download_gcode",
        {"project_id": pid, "setup_id": setup_id, "postprocessor": "fanuc", "out_path": str(tmp_path / "dl.nc")},
    )
    assert Path(dl["output_file"]).is_file() and "M30" in dl["gcode"]
    proj_tools = call("cam_export_project_tools", {"project_id": pid, "format": "json"})
    assert len(json.loads(proj_tools["content"])) >= 1

    # Cleanup custom post definition
    assert all(d["key"] != "mcp_custom_fanuc" for d in call("cam_delete_post_definition", {"key": "mcp_custom_fanuc"})["definitions"])

    # 6. Multi-channel Gantt & Balance on a turn-mill fitting
    fit = call("cam_generate_reference_part", {"family": "fitting"})
    fit_proj = call("cam_plan_operations", {"part_id": fit["part_id"], "machine_key": "mazak_integrex_i200", "postprocessor": "mazak"})
    fit_pid = fit_proj["project_id"]
    call("cam_generate_toolpath", {"project_id": fit_pid})
    gantt = call("cam_multichannel_gantt", {"project_id": fit_pid, "setup_id": "setup_1"})
    assert gantt["setup_id"] == "setup_1" and gantt["parallel_cycle_time_sec"] > 0
    bal = call("cam_multichannel_balance", {"project_id": fit_pid, "setup_id": "setup_1"})
    assert bal["setup_id"] == "setup_1" and bal["cycle_time_after_sec"] > 0
