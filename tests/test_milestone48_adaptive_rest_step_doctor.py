"""Milestone 48 (PR 2) tests: HSM Adaptive Clearing (engagement <= 45-60 deg + Kienzle),
Multistage 3D IPW Rest Machining (D20->D10->D4), OpenCASCADE STEP Doctor, and 2D DXF/SVG Projections.
"""

from __future__ import annotations

import io

import ezdxf
import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cad import (
    build_cad_shape,
    diagnose_and_heal_step,
    export_2d_projections_dxf_svg,
    export_cad_shape,
    get_cad_presets,
)
from opencam.cam import (
    AdaptiveClearingSpec,
    MultistageIpwRestSpec,
    generate_adaptive_clearing_kienzle,
    generate_multistage_ipw_rest,
)
from opencam.mcp.server import OpenCAMMCPServer


class TestAdaptiveClearingKienzle:
    """Verify trochoidal/adaptive pocket clearing with engagement ceiling and Kienzle load coupling."""

    @pytest.mark.parametrize(
        ("material", "target_eng"),
        [("steel_45", 45.0), ("ti_vt6", 35.0), ("al_d16t", 55.0)],
    )
    def test_engagement_ceiling_and_kienzle_physics(self, material: str, target_eng: float) -> None:
        res = generate_adaptive_clearing_kienzle(
            AdaptiveClearingSpec(
                pocket_width_mm=84.0,
                pocket_height_mm=58.0,
                corner_radius_mm=4.0,
                z_top_mm=0.0,
                z_bottom_mm=-10.0,
                stepdown_mm=5.0,
                tool_diameter_mm=12.0,
                material_key=material,
                max_engagement_deg=target_eng,
                dialect="fanuc",
            )
        )
        assert res.valid, res.iso_errors
        assert res.iso_valid
        assert res.max_engagement_deg_actual <= target_eng + 0.15
        assert res.trochoidal_loops_count > 0
        assert res.peak_force_n > 10.0
        assert res.peak_power_kw > 0.05
        assert res.spindle_power_load_pct <= 100.5
        assert res.deflection_ok is True
        assert res.cutting_length_mm > 100.0
        assert "G01" in res.gcode


class TestMultistageIpwRestMachining:
    """Verify D20 -> D10 -> D4 progressive 3D IPW rest machining eliminates air-cutting."""

    def test_d20_to_d10_to_d4_rest_with_rust_tridexel(self) -> None:
        res = generate_multistage_ipw_rest(
            MultistageIpwRestSpec(
                tool_diameters_mm=[20.0, 10.0, 4.0],
                z_top_mm=0.0,
                z_bottom_mm=-8.0,
                stepdown_mm=4.0,
                material_key="steel_45",
                dialect="fanuc",
                use_rust_tridexel=True,
                tridexel_resolution=(40, 40, 12),
            )
        )
        assert res.valid, res.iso_errors
        assert res.iso_valid
        assert res.tridexel_used is True
        assert res.tridexel_final_removed_pct > 5.0
        assert len(res.stages) == 3

        s0, s1, s2 = res.stages
        assert s0.tool_diameter_mm == 20.0 and not s0.is_rest_stage
        assert s1.tool_diameter_mm == 10.0 and s1.is_rest_stage
        assert s2.tool_diameter_mm == 4.0 and s2.is_rest_stage

        # Rest stages must drastically eliminate air-cutting compared to full-pocket clearing
        assert s1.air_cut_eliminated_pct > 45.0
        assert s2.air_cut_eliminated_pct > 60.0
        assert res.total_air_cut_eliminated_pct > 55.0
        assert res.final_unmachined_pct < 5.0
        assert "T01 M06" in res.gcode and "T02 M06" in res.gcode and "T03 M06" in res.gcode


class TestStepDoctorAnd2DProjections:
    """Verify OpenCASCADE STEP Doctor healing and ESKD 3-view DXF/SVG 2D engineering drawings."""

    def test_step_doctor_heals_unstitched_open_faces_into_closed_solid(self, tmp_path) -> None:
        from OCP.BRep import BRep_Builder
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS_Compound

        # Deliberately break a solid box into 6 disconnected free faces (0 solids, 24 free edges)
        box = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)
        exp = TopExp_Explorer(box, TopAbs_FACE)
        while exp.More():
            builder.Add(comp, exp.Current())
            exp.Next()

        broken_step = tmp_path / "broken_open_faces.step"
        writer = STEPControl_Writer()
        writer.Transfer(comp, STEPControl_AsIs)
        writer.Write(str(broken_step))

        rep = diagnose_and_heal_step(broken_step, output_dir=tmp_path / "healed")
        assert rep.before.readable is True
        assert rep.before.solids == 0
        assert rep.before.free_edges > 0
        assert rep.status == "healed"
        assert rep.after.valid_brep is True
        assert rep.after.solids == 1
        assert rep.after.free_edges == 0
        assert rep.after.volume_mm3 == pytest.approx(24000.0, rel=0.01)
        assert rep.healed_step_path is not None
        assert rep.healed_step_bytes > 500

    def test_step_doctor_recovers_truncated_iso_footer(self, tmp_path) -> None:
        presets = get_cad_presets()
        shape, _ = build_cad_shape(presets["flange_bracket"])
        good_step = tmp_path / "flange.step"
        export_cad_shape(shape, good_step, fmt="step")

        # Truncate END-ISO-10303-21; footer to simulate corrupted export
        raw = good_step.read_text(encoding="utf-8")
        cut_idx = raw.upper().rfind("END-ISO-10303-21;")
        assert cut_idx > 0
        trunc_step = tmp_path / "flange_truncated.step"
        trunc_step.write_text(raw[:cut_idx], encoding="utf-8")

        rep = diagnose_and_heal_step(trunc_step, output_dir=tmp_path / "healed_trunc")
        assert rep.status in {"healthy", "healed"}
        assert rep.after.solids >= 1
        assert "append_missing_end_iso_10303_21" in rep.actions_applied

    def test_export_2d_projections_dxf_and_svg_with_dimensions(self, tmp_path) -> None:
        presets = get_cad_presets()
        shape, _ = build_cad_shape(presets["flange_bracket"])
        res = export_2d_projections_dxf_svg(
            shape=shape,
            part_name="Фланец-кронштейн",
            output_dir=tmp_path / "draw2d",
        )
        assert res.valid is True
        assert len(res.views) == 3
        assert {v.name for v in res.views} == {"front", "top", "side"}
        assert res.total_visible_curves >= 12
        assert res.dimensions_count >= 6
        assert len(res.detected_diameters_mm) >= 1
        assert "<svg" in res.svg_content and "</svg>" in res.svg_content

        # Parse generated DXF back via ezdxf to prove strict AutoCAD R2010 validity
        dxf_doc = ezdxf.read(io.StringIO(res.dxf_content))
        layer_names = {layer.dxf.name for layer in dxf_doc.layers}
        assert {"VISIBLE", "HIDDEN", "DIMENSIONS", "FRAME"}.issubset(layer_names)
        assert len(list(dxf_doc.modelspace())) >= 20


class TestRestAndMcpParityPR2:
    """Verify REST & MCP endpoints for Adaptive Clearing, IPW Rest, STEP Doctor & 2D Projections."""

    def test_rest_and_mcp_endpoints(self, tmp_path) -> None:
        app = create_app(workspace_dir=tmp_path)
        client = TestClient(app)

        r1 = client.post(
            "/api/cam/adaptive-clearing",
            json={"pocket_width_mm": 70.0, "pocket_height_mm": 50.0, "max_engagement_deg": 45.0},
        )
        assert r1.status_code == 200
        assert r1.json()["valid"] is True

        r2 = client.post(
            "/api/cam/ipw-rest-machining",
            json={"tool_diameters_mm": [20.0, 10.0, 4.0], "tridexel_resolution": [28, 28, 10]},
        )
        assert r2.status_code == 200
        assert r2.json()["total_air_cut_eliminated_pct"] > 45.0

        r3 = client.post("/api/cad/step-doctor", json={"preset_key": "flange_bracket"})
        assert r3.status_code == 200
        assert r3.json()["status"] in {"healthy", "healed"}

        r4 = client.post("/api/cad/projections-2d", json={"preset_key": "flange_bracket"})
        assert r4.status_code == 200
        assert r4.json()["valid"] is True
        assert "<svg" in r4.json()["svg_content"]

        # MCP JSON-RPC parity call
        mcp = OpenCAMMCPServer()
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 482,
                "method": "tools/call",
                "params": {
                    "name": "cam_adaptive_clearing",
                    "arguments": {"pocket_width_mm": 64.0, "pocket_height_mm": 44.0, "max_engagement_deg": 45.0},
                },
            }
        )
        assert resp is not None and "result" in resp
        assert resp["result"]["isError"] is False
