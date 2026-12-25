"""Tests for engineering material database (GOST/ISO), Kienzle cutting power/overload checks, and persistent user libraries."""

from __future__ import annotations

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.models import (
    HolderSpec,
    ToolCategory,
    ToolSpec,
    UserLibraryStore,
    compute_cutting_conditions,
    default_mill_tool_library,
    default_turnmill_tool_library,
    get_material,
    list_materials,
)


def test_material_database_and_kienzle_spindle_power_control():
    mats = list_materials()
    keys = {m.key for m in mats}
    for req in ("steel_45", "steel_40x", "stainless_12x18h10t", "aluminum_d16t", "brass_ls59", "titanium_vt6"):
        assert req in keys

    od_rough = default_turnmill_tool_library()[2]  # CNMG120408
    c_steel = compute_cutting_conditions(od_rough, material="steel_45", diameter_mm=40.0, ap_mm=2.0, spindle_power_kw=18.5)
    c_d16t = compute_cutting_conditions(od_rough, material="aluminum_d16t", diameter_mm=40.0, ap_mm=2.0, spindle_power_kw=18.5)
    c_ti = compute_cutting_conditions(od_rough, material="titanium_vt6", diameter_mm=40.0, ap_mm=2.0, spindle_power_kw=18.5)

    # Aluminum runs much faster than Steel 45, Titanium much slower
    assert c_d16t.surface_speed_m_min > c_steel.surface_speed_m_min * 2.0
    assert c_ti.surface_speed_m_min < c_steel.surface_speed_m_min * 0.5
    assert c_steel.cutting_force_n > 500.0
    assert c_steel.cutting_power_kw > 1.0
    assert not c_steel.spindle_overload

    # Heavy cut on weak 3.5 kW spindle must trigger SPINDLE OVERLOAD warning!
    em50 = default_mill_tool_library()[0]  # Face Mill D50
    c_heavy = compute_cutting_conditions(
        em50,
        material="stainless_12x18h10t",
        ap_mm=4.5,
        ae_mm=40.0,
        max_rpm=6000,
        spindle_power_kw=3.5,
    )
    assert c_heavy.spindle_overload is True
    assert c_heavy.power_utilization_pct > 100.0
    assert any("OVERLOAD" in w for w in c_heavy.warnings)

    # Alias lookup works
    assert get_material("d16t").key == "aluminum_d16t"


def test_persistent_user_libraries_and_rest_api(tmp_path):
    store = UserLibraryStore(tmp_path / "libs")
    assert len(store.list_tools()) >= 15
    assert len(store.list_holders()) >= 5
    assert len(store.list_machines()) >= 7

    custom_tool = ToolSpec(
        id="USER_EM_16",
        number=16,
        offset=16,
        name="User Carbide Endmill D16 Z5",
        category=ToolCategory.ENDMILL,
        live_tool=True,
        diameter=16.0,
        flutes=5,
        holder_id="H_BT40_ER32",
        default_vc=165.0,
        default_feed=0.08,
    )
    store.upsert_tool(custom_tool)

    # Re-open from disk -> custom tool persists!
    store2 = UserLibraryStore(tmp_path / "libs")
    assert any(t.id == "USER_EM_16" and t.holder_id == "H_BT40_ER32" for t in store2.list_tools())

    custom_holder = HolderSpec(
        id="H_USER_SK40",
        name="SK40 Hydraulic Chuck L80",
        taper="SK40",
        gauge_length_mm=80.0,
        body_diameter_mm=48.0,
        collet_diameter_mm=24.0,
        max_rpm=18000,
    )
    store2.upsert_holder(custom_holder)
    assert any(h.id == "H_USER_SK40" for h in UserLibraryStore(tmp_path / "libs").list_holders())

    # REST API verification
    app = create_app(workspace_dir=tmp_path / "ws_api")
    client = TestClient(app)

    assert client.get("/api/materials").status_code == 200
    assert len(client.get("/api/materials").json()) >= 10

    r_add = client.post("/api/libraries/tools", json=custom_tool.model_dump())
    assert r_add.status_code == 200
    assert any(t["id"] == "USER_EM_16" for t in client.get("/api/libraries/tools").json())

    r_calc = client.post(
        "/api/cutting-calc",
        json={
            "tool": custom_tool.model_dump(),
            "material": "steel_40x",
            "machine_key": "haas_vf2_mill",
            "ap_mm": 3.0,
            "ae_mm": 6.0,
        },
    )
    assert r_calc.status_code == 200
    data = r_calc.json()
    assert data["cutting_power_kw"] > 0.5
    assert data["mrr_cm3_min"] > 5.0
    assert data["material_key"] == "steel_40x"
