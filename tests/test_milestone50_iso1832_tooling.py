"""Tests for Milestone 50 PR 2: ISO-1832 Inserts, 3D Holders (BT40/HSK-A63/VDI40/CAPTO C6), Rust Collision Tree & .tools.json/.csv."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.mcp.server import REST_TO_MCP_MAP, OpenCAMMCPServer
from opencam.models.iso1832_tooling import (
    HAS_RUST_MACHINE_TREE,
    HolderCollisionCheckSpec,
    HolderObstacleBox,
    HolderPosePoint,
    Iso1832RecommendSpec,
    Iso1832ToolsetItem,
    check_holder_assembly_collision,
    export_iso1832_toolset,
    get_iso1832_catalog_summary,
    import_iso1832_toolset,
    parse_iso1832_code,
    recommend_iso1832_tooling,
)
from opencam.service import OpenCAMService


def test_iso1832_yaml_catalog_and_decoder() -> None:
    summary = get_iso1832_catalog_summary()
    assert summary["insert_count"] >= 12
    assert summary["holder_count"] >= 12

    families = set(summary["insert_families"])
    for required in ("CNMG", "WNMG", "DCMT", "VNMG", "APMT", "SPMT", "CCMT"):
        assert required in families, f"Missing ISO-1832 insert family: {required}"

    interfaces = set(summary["holder_interfaces"])
    for iface in ("BT40", "HSK-A63", "VDI40", "CAPTO C6"):
        assert iface in interfaces, f"Missing 3D holder interface: {iface}"

    decoded = parse_iso1832_code("CNMG 120408-PM")
    assert decoded["shape_code"] == "C"
    assert decoded["nose_angle_deg"] == 80.0
    assert decoded["clearance_angle_deg"] == 0.0
    assert decoded["nose_radius_mm"] == 0.8
    assert decoded["chipbreaker"] == "PM"


def test_iso1832_gost_auto_selection_across_materials() -> None:
    # Steel 45 rough turning -> CNMG/WNMG + CAPTO C6
    rec_st45 = recommend_iso1832_tooling(
        Iso1832RecommendSpec(
            material_key="steel_45",
            operation_kind="turning_rough",
            interface_type="CAPTO C6",
            tool_diameter_mm=40.0,
        )
    )
    assert rec_st45.iso_group == "P"
    assert rec_st45.insert.family in {"CNMG", "WNMG"}
    assert rec_st45.holder.interface_type == "CAPTO C6"
    assert rec_st45.vc_m_min >= 140.0
    assert rec_st45.spindle_power_kw > 0.0
    assert rec_st45.deflection_mm > 0.0

    # Aluminum D16T milling pocket -> APMT polished + HSK-A63
    rec_d16 = recommend_iso1832_tooling(
        Iso1832RecommendSpec(
            material_key="aluminum_d16t",
            operation_kind="pocket",
            interface_type="HSK-A63",
            tool_diameter_mm=16.0,
            flutes=3,
        )
    )
    assert rec_d16.iso_group == "N"
    assert rec_d16.insert.family == "APMT"
    assert rec_d16.holder.interface_type == "HSK-A63"
    assert rec_d16.vc_m_min >= 320.0

    # Titanium VT6 finish turning -> CCMT SM + VDI40, low Vc
    rec_vt6 = recommend_iso1832_tooling(
        Iso1832RecommendSpec(
            material_key="titanium_vt6",
            operation_kind="turning_finish",
            interface_type="VDI40",
            tool_diameter_mm=28.0,
        )
    )
    assert rec_vt6.iso_group == "S"
    assert rec_vt6.insert.family == "CCMT"
    assert rec_vt6.holder.interface_type == "VDI40"
    assert rec_vt6.vc_m_min <= 80.0


def test_3d_holder_rust_machine_collision_tree_safe_and_hit() -> None:
    # Safe pose well above stock & fixture -> 0 collisions
    safe_res = check_holder_assembly_collision(
        HolderCollisionCheckSpec(
            holder_key="bt40_er32_70",
            tool_diameter_mm=16.0,
            tool_overhang_mm=45.0,
            stock_bmin=(-50.0, -50.0, -30.0),
            stock_bmax=(50.0, 50.0, 0.0),
            obstacles=[HolderObstacleBox(name="clamp", bmin=(-60.0, 55.0, -20.0), bmax=(60.0, 75.0, 15.0))],
            poses=[HolderPosePoint(x=0.0, y=0.0, z=10.0)],
        )
    )
    if HAS_RUST_MACHINE_TREE:
        assert safe_res.engine == "rust_machine_collision_tree"
    assert safe_res.collision_free is True
    assert safe_res.collision_count == 0
    assert len(safe_res.kinematic_tree["nodes"]) >= 8

    # Unsafe pose where holder flange hits tall fixture clamp -> collision caught!
    hit_res = check_holder_assembly_collision(
        HolderCollisionCheckSpec(
            holder_key="hsk_a63_er32_100",
            tool_diameter_mm=16.0,
            tool_overhang_mm=30.0,
            stock_bmin=(-50.0, -50.0, -30.0),
            stock_bmax=(50.0, 50.0, 0.0),
            obstacles=[HolderObstacleBox(name="tall_clamp", bmin=(-40.0, 10.0, 0.0), bmax=(40.0, 45.0, 75.0))],
            poses=[HolderPosePoint(x=0.0, y=0.0, z=5.0)],
        )
    )
    assert hit_res.collision_free is False
    assert hit_res.collision_count >= 1
    assert any("HOLDER" in c["code"] for c in hit_res.collisions)


def test_iso1832_tools_json_and_csv_roundtrip() -> None:
    items = [
        Iso1832ToolsetItem(
            tool_number=1,
            name="CNMG 120408-PM + CAPTO C6",
            insert_code="CNMG 120408-PM",
            holder_key="capto_c6_dclnl_25",
            interface_type="CAPTO C6",
            material_key="steel_45",
            operation_kind="turning_rough",
            diameter_mm=32.0,
            nose_radius_mm=0.8,
            overhang_mm=45.0,
            gauge_length_mm=65.0,
            vc_m_min=240.0,
            rpm=2387,
            feed_mm=0.32,
            ap_mm=2.5,
        ),
        Iso1832ToolsetItem(
            tool_number=2,
            name="APMT 1604PDER-M2 + HSK-A63",
            insert_code="APMT 1604PDER-M2",
            holder_key="hsk_a63_shrink12_85",
            interface_type="HSK-A63",
            material_key="stainless_12x18h10t",
            operation_kind="pocket",
            diameter_mm=16.0,
            nose_radius_mm=0.8,
            overhang_mm=42.0,
            gauge_length_mm=85.0,
            vc_m_min=160.0,
            rpm=3183,
            feed_mm=0.11,
            ap_mm=3.0,
        ),
    ]

    exp_json = export_iso1832_toolset(items, fmt="tools_json")
    assert exp_json["filename"].endswith(".tools.json")
    imp_json = import_iso1832_toolset(exp_json["content"], fmt="auto")
    assert imp_json["imported_count"] == 2
    assert imp_json["error_count"] == 0
    assert imp_json["items"][0]["insert_code"] == "CNMG 120408-PM"

    exp_csv = export_iso1832_toolset(items, fmt="csv")
    assert exp_csv["filename"].endswith(".csv")
    imp_csv = import_iso1832_toolset(exp_csv["content"], fmt="auto")
    assert imp_csv["imported_count"] == 2
    assert imp_csv["error_count"] == 0
    assert imp_csv["items"][1]["holder_key"] == "hsk_a63_shrink12_85"


def test_iso1832_rest_and_mcp_parity(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path / "ws")
    app = create_app(workspace_dir=tmp_path / "ws_api")
    client = TestClient(app)

    r_cat = client.get("/api/tooling/iso1832/catalog", params={"interface_type": "BT40"})
    assert r_cat.status_code == 200
    assert r_cat.json()["holder_count"] >= 3

    r_rec = client.post(
        "/api/tooling/iso1832/recommend",
        json={"material_key": "steel_40x", "operation_kind": "milling_rough", "interface_type": "BT40"},
    )
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert rec["holder"]["interface_type"] == "BT40"

    r_col = client.post(
        "/api/tooling/iso1832/collision-check",
        json={"holder_key": rec["holder"]["key"], "tool_diameter_mm": 16.0, "tool_overhang_mm": 45.0},
    )
    assert r_col.status_code == 200
    assert r_col.json()["collision_free"] is True

    mcp = OpenCAMMCPServer(svc)
    for route in (
        ("GET", "/api/tooling/iso1832/catalog"),
        ("POST", "/api/tooling/iso1832/recommend"),
        ("POST", "/api/tooling/iso1832/collision-check"),
        ("POST", "/api/tooling/iso1832/export"),
        ("POST", "/api/tooling/iso1832/import"),
    ):
        assert route in REST_TO_MCP_MAP

    mcp_rec = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 71,
            "method": "tools/call",
            "params": {
                "name": "cam_iso1832_recommend",
                "arguments": {"material_key": "steel_45", "operation_kind": "turning_rough", "interface_type": "VDI40"},
            },
        }
    )
    assert mcp_rec is not None and "result" in mcp_rec
    assert mcp_rec["result"]["structuredContent"]["holder"]["interface_type"] == "VDI40"
