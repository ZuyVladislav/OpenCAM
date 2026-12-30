"""Milestone 46 (PR 1) tests: Cutting Physics (Kienzle / Tool Deflection / Altintas SLD / Constant-Load Feed) + GOST Materials."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.cutting_physics import (
    CuttingPhysicsSpec,
    LoadOptimizationSegment,
    LoadOptimizationSpec,
    analyze_cutting_physics,
    compute_kienzle_forces,
    compute_tool_deflection,
    optimize_feed_constant_load,
)
from opencam.mcp.server import REST_TO_MCP_MAP, OpenCAMMCPServer
from opencam.models.materials import get_material
from opencam.service import OpenCAMService

REQUIRED_GOST_ALIASES = [
    ("45", "steel_45"),
    ("40Х", "steel_40x"),
    ("12Х18Н10Т", "stainless_12x18h10t"),
    ("30ХГСА", "steel_30xgsa"),
    ("Д16Т", "aluminum_d16t"),
    ("АМг6", "aluminum_amg6"),
    ("ВТ6", "titanium_vt6"),
    ("СЧ20", "cast_iron_sch20"),
    ("БрАЖ9-4", "bronze_braj9"),
    ("ЛС59-1", "brass_ls59"),
]


@pytest.mark.parametrize(("alias", "expected_key"), REQUIRED_GOST_ALIASES)
def test_gost_material_aliases_and_kienzle_properties(alias: str, expected_key: str) -> None:
    mat = get_material(alias)
    assert mat.key == expected_key
    assert mat.kc1_1_mpa > 500.0
    assert 0.15 <= mat.mc_exponent <= 0.35
    assert 0.15 <= mat.radial_force_ratio_kr <= 0.65
    assert 0.10 <= mat.axial_force_ratio_ka <= 0.45
    assert mat.thermal_conductivity_w_mk > 5.0


def test_kienzle_forces_torque_and_power_consistency() -> None:
    spec_steel = CuttingPhysicsSpec(
        material_key="12Х18Н10Т",
        tool_diameter_mm=12.0,
        flutes=4,
        overhang_mm=40.0,
        ap_mm=4.0,
        ae_mm=6.0,
        vc_m_min=110.0,
        fz_mm=0.06,
        spindle_efficiency=0.85,
    )
    res_steel = compute_kienzle_forces(spec_steel)
    assert res_steel.material_key == "stainless_12x18h10t"
    assert res_steel.kc_effective_mpa > res_steel.kc1_1_mpa  # hm < 1 mm => kc > kc1.1
    assert res_steel.f_resultant_peak_n > res_steel.f_xy_peak_n > res_steel.fc_peak_n > 0.0

    # Verify torque and power identities: M = Fc_avg * D / 2000, Pc = Fc_avg * Vc / 60000
    expected_torque = res_steel.fc_avg_n * (spec_steel.tool_diameter_mm * 0.5) / 1000.0
    expected_pc = res_steel.fc_avg_n * res_steel.vc_m_min / 60_000.0
    assert math.isclose(res_steel.torque_nm, expected_torque, rel_tol=1e-2)
    assert math.isclose(res_steel.cutting_power_kw, expected_pc, rel_tol=1e-2)
    assert math.isclose(res_steel.spindle_power_kw, res_steel.cutting_power_kw / 0.85, rel_tol=1e-2)

    # Aluminum D16T must yield significantly lower specific cutting force than Stainless 12X18H10T
    res_alu = compute_kienzle_forces(spec_steel.model_copy(update={"material_key": "Д16Т"}))
    assert res_alu.kc_effective_mpa < res_steel.kc_effective_mpa * 0.45
    assert res_alu.fc_peak_n < res_steel.fc_peak_n * 0.45


def test_tool_deflection_cubic_overhang_scaling_and_material_stiffness() -> None:
    spec_short = CuttingPhysicsSpec(tool_diameter_mm=10.0, overhang_mm=30.0, tool_material="carbide")
    spec_long = spec_short.model_copy(update={"overhang_mm": 60.0})
    spec_hss = spec_short.model_copy(update={"tool_material": "hss"})

    d_short = compute_tool_deflection(spec_short, lateral_force_n=400.0)
    d_long = compute_tool_deflection(spec_long, lateral_force_n=400.0)
    d_hss = compute_tool_deflection(spec_hss, lateral_force_n=400.0)

    # Doubling overhang L -> 8x deflection (F * L^3 / 3EI)
    assert math.isclose(d_long.deflection_mm / d_short.deflection_mm, 8.0, rel_tol=1e-3)
    # Carbide E=600 GPa vs HSS E=210 GPa -> HSS deflects ~2.857x more
    assert math.isclose(d_hss.deflection_mm / d_short.deflection_mm, 600_000.0 / 210_000.0, rel_tol=1e-3)
    assert d_short.safety_factor > d_long.safety_factor


def test_altintas_sld_lobes_chatter_detection_and_sweet_spot() -> None:
    # Conservative shallow pass -> stable
    safe_rep = analyze_cutting_physics(
        CuttingPhysicsSpec(
            material_key="Д16Т",
            tool_diameter_mm=16.0,
            flutes=4,
            overhang_mm=35.0,
            ap_mm=1.2,
            ae_mm=4.0,
            rpm=8000.0,
            fz_mm=0.06,
        )
    )
    assert len(safe_rep.sld.lobe_curve) == 96
    assert safe_rep.sld.a_lim_min_mm > 0.0
    assert safe_rep.sld.sweet_spot_ap_mm >= safe_rep.sld.a_lim_min_mm
    assert safe_rep.sld.status == "stable"
    assert safe_rep.overall_safe is True

    # Aggressive deep pass with long slender overhang in Titanium VT6 -> chatter risk & deflection warning
    risk_rep = analyze_cutting_physics(
        CuttingPhysicsSpec(
            material_key="ВТ6",
            tool_diameter_mm=8.0,
            flutes=4,
            overhang_mm=65.0,
            ap_mm=14.0,
            ae_mm=6.0,
            rpm=3200.0,
            fz_mm=0.08,
            max_deflection_mm=0.02,
        )
    )
    assert risk_rep.sld.status == "chatter_risk"
    assert risk_rep.deflection.within_tolerance is False
    assert risk_rep.overall_safe is False
    assert len(risk_rep.warnings) >= 2
    assert len(risk_rep.recommendations) >= 2


def test_constant_load_imachining_feed_optimization_reduces_peaks_and_cv() -> None:
    phys = CuttingPhysicsSpec(
        material_key="40Х",
        tool_diameter_mm=16.0,
        flutes=4,
        overhang_mm=40.0,
        ap_mm=3.0,
        ae_mm=4.8,
        vc_m_min=135.0,
        fz_mm=0.06,
        max_deflection_mm=0.045,
    )
    segs = [
        LoadOptimizationSegment(segment_id=1, label="Light wall", length_mm=60.0, ae_mm=1.6),
        LoadOptimizationSegment(segment_id=2, label="Nominal", length_mm=40.0, ae_mm=4.8),
        LoadOptimizationSegment(segment_id=3, label="Full slot corner", length_mm=15.0, ae_mm=16.0),
        LoadOptimizationSegment(segment_id=4, label="Light finish", length_mm=50.0, ae_mm=2.0),
    ]
    res = optimize_feed_constant_load(LoadOptimizationSpec(physics=phys, segments=segs))
    assert len(res.segments) == 4
    # Light segments accelerated, full-slot corner decelerated
    assert res.segments[0].opt_feed_mm_min > res.segments[0].base_feed_mm_min
    assert res.segments[2].opt_feed_mm_min < res.segments[2].base_feed_mm_min
    assert res.opt_peak_force_n < res.base_peak_force_n
    assert res.peak_force_reduction_pct > 15.0
    assert res.opt_force_cv < res.base_force_cv
    assert res.opt_cycle_time_s < res.base_cycle_time_s
    assert res.max_deflection_after_mm <= res.max_deflection_before_mm


def test_physics_rest_and_mcp_100_percent_parity(tmp_path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r1 = client.post(
        "/api/physics/analyze",
        json={"material_key": "45", "tool_diameter_mm": 12.0, "ap_mm": 4.0, "ae_mm": 4.8},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["kienzle"]["material_key"] == "steel_45"
    assert len(d1["sld"]["lobe_curve"]) == 96

    r2 = client.post(
        "/api/physics/optimize-load",
        json={"physics": {"material_key": "30ХГСА", "tool_diameter_mm": 10.0, "ap_mm": 4.0, "ae_mm": 3.0}},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["material_key"] == "steel_30xgsa"
    assert len(d2["segments"]) == 10
    assert d2["opt_peak_force_n"] <= d2["base_peak_force_n"]

    # Verify MCP direct execution + 100% REST<->MCP parity
    assert ("POST", "/api/physics/analyze") in REST_TO_MCP_MAP
    assert ("POST", "/api/physics/optimize-load") in REST_TO_MCP_MAP

    mcp = OpenCAMMCPServer(svc)
    resp1 = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "cam_physics_analyze", "arguments": {"material_key": "БрАЖ9-4", "ap_mm": 3.0}},
        }
    )
    assert resp1 is not None and not resp1["result"]["isError"]
    assert resp1["result"]["structuredContent"]["kienzle"]["material_key"] == "bronze_braj9"

    resp2 = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "cam_physics_optimize_load", "arguments": {"physics": {"material_key": "ЛС59-1"}}},
        }
    )
    assert resp2 is not None and not resp2["result"]["isError"]
    assert resp2["result"]["structuredContent"]["material_key"] == "brass_ls59"
