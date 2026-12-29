"""Milestone 41 (PR #3): Modular 500+ CNC Machine Digital Twin Catalog & STEP Assembly Import tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.geometry import PocketPlateParams, generate_pocket_plate_step
from opencam.mcp import OpenCAMMCPServer
from opencam.models.machine_catalog import (
    build_parametric_machine_definition,
    catalog_count,
    get_catalog_entry,
    search_machine_catalog,
)
from opencam.models.machines import get_machine_profile
from opencam.service import OpenCAMService


def test_modular_catalog_has_500_plus_unique_digital_twins_and_compact_yaml() -> None:
    """Catalog must deliver 500+ unique real CNC machines across key world & CIS brands in compact YAML."""
    total = catalog_count()
    assert total >= 500, f"Expected >= 500 catalog machines, got {total}"

    yaml_dir = Path(__file__).resolve().parent.parent / "opencam" / "data" / "machines"
    yaml_files = list(yaml_dir.glob("*.yaml"))
    assert len(yaml_files) >= 6
    total_kb = sum(p.stat().st_size for p in yaml_files) / 1024.0
    assert total_kb < 300.0, f"Catalog YAML size bloated: {total_kb:.1f} KB"

    all_res = search_machine_catalog(limit=500, offset=0)
    assert all_res["total"] == total
    brands_lower = {b.lower() for b in all_res["brands"]}
    for required_brand in ("haas", "dmg mori", "mazak", "okuma", "dn solutions", "fanuc", "citizen", "star", "стан"):
        assert any(required_brand in b for b in brands_lower), f"Missing required brand '{required_brand}'"

    # Specific iconic models including Russian/CIS STAN, 16A20, IR500
    for key in (
        "haas_umc750_ss",
        "dmg_dmu65_mb",
        "mazak_integrex_i200hs",
        "okuma_mu6300v",
        "dns_dvf5000",
        "fanuc_robodrill_d21mib5_5ax",
        "citizen_l20_viii",
        "star_sr20r_iv",
        "stan_500v_5x",
        "ru_16a20f3_nc210",
        "ir500pmf4",
    ):
        entry = get_catalog_entry(key)
        assert entry is not None, f"Missing catalog model '{key}'"
        prof = get_machine_profile(key)
        assert prof.key == key
        defn = build_parametric_machine_definition(entry)
        assert len(defn.nodes) >= 4
        tree_spec = defn.to_collision_tree_spec()
        assert len(tree_spec["nodes"]) == len(defn.nodes)


def test_catalog_rest_and_mcp_search_activate_and_step_machine_import(tmp_path: Path) -> None:
    """Test REST & MCP endpoints for catalog search/activation and custom STEP machine assembly import."""
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    # 1. REST search & filter
    r_stan = client.get("/api/machines/catalog", params={"query": "СТАН", "limit": 20})
    assert r_stan.status_code == 200
    d_stan = r_stan.json()
    assert d_stan["total"] >= 500
    assert d_stan["filtered"] >= 10
    assert any("stan_" in item["key"] for item in d_stan["items"])

    r_16a20 = client.get("/api/machines/catalog", params={"query": "16А20"})
    assert r_16a20.status_code == 200
    assert r_16a20.json()["filtered"] >= 2

    # 2. REST activate digital twin -> usable directly in plan_operations
    r_act = client.post("/api/machines/catalog/stan_500v_5x/activate")
    assert r_act.status_code == 200
    act = r_act.json()
    assert act["activated"] is True
    assert act["profile"]["key"] == "stan_500v_5x"
    assert len(act["kinematic_tree"]["nodes"]) >= 5

    # 3. Create a valid STEP assembly file locally and import it via multipart REST upload
    step_machine = generate_pocket_plate_step(tmp_path / "custom_vmc_frame.step", PocketPlateParams())
    with step_machine.open("rb") as fh:
        r_imp = client.post(
            "/api/machines/builder/import-step",
            files={"file": ("custom_vmc_frame.step", fh, "application/step")},
            data={
                "machine_key": "custom_step_vmc_41",
                "machine_name": "Custom STEP VMC 41",
                "kind": "mill_3axis",
                "default_postprocessor": "baltsystem",
            },
        )
    assert r_imp.status_code == 200, r_imp.text
    imp = r_imp.json()
    assert imp["registered"] is True
    assert imp["profile"]["key"] == "custom_step_vmc_41"
    assert imp["solid_count"] >= 1
    assert len(imp["kinematic_tree"]["nodes"]) == imp["solid_count"]
    assert len(imp["kinematic_tree"]["nodes"][0]["mesh_vertices"]) >= 24

    # 4. Verify MCP counterparts work identically via JSON-RPC
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp_ws")
    mcp = OpenCAMMCPServer(svc)

    def call_mcp(tool: str, arguments: dict) -> dict:
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )
        assert resp is not None and "error" not in resp, resp
        return resp["result"]["structuredContent"]

    m_cat = call_mcp("cam_machine_catalog_search", {"brand": "Citizen", "limit": 10})
    assert m_cat["filtered"] >= 20
    m_act = call_mcp("cam_machine_catalog_activate", {"key": "citizen_l20_viii"})
    assert m_act["activated"] is True and m_act["profile"]["has_sub_spindle"] is True
    m_step = call_mcp(
        "cam_machine_builder_import_step",
        {
            "file_path": str(step_machine),
            "machine_key": "mcp_step_vmc_41",
            "machine_name": "MCP STEP VMC",
            "kind": "mill_3axis",
            "include_meshes": False,
        },
    )
    assert m_step["registered"] is True and m_step["solid_count"] >= 1
    # Verify returned kinematic_tree loads cleanly into Rust MachineCollisionTree when built
    try:
        import opencam_sim

        if hasattr(opencam_sim, "MachineCollisionTree"):
            tree = opencam_sim.MachineCollisionTree.from_json(json.dumps(imp["kinematic_tree"]))
            assert tree.node_count() == imp["solid_count"]
    except ImportError:
        pass
