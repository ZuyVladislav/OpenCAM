"""Milestone 50 (PR 1) tests: CIMCO Edit / VERICUT Light Mode.

Verifies:
- Universal external NC import & 3D backplot (.nc / .tap / .mpf / .h / .eia / .min) across all 9 controllers.
- Bidirectional line <-> 3D-segment index (`line_to_segments` & per-segment `source_line`).
- Live shop-floor telemetry per segment: X/Y/Z/A/B/C, F, S, T, instantaneous Kienzle kW, and Macro B `#100..`.
- G-code Diff: unified diff, cycle-time delta (sec & %), cutting/rapid delta, peak kW delta, and 3D spatial deviation.
- REST (`/api/cimco/inspect`, `/api/cimco/import-file`, `/api/cimco/diff`) & 100% MCP parity.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.mcp.server import OpenCAMMCPServer
from opencam.simulation import (
    SUPPORTED_SIM_DIALECTS,
    CimcoDiffSpec,
    CimcoInspectSpec,
    diff_nc_programs,
    inspect_external_nc,
)


class TestCimcoLightInspector:
    """Verify universal 9-controller NC backplot, bidirectional line linkage, and live kW/Macro B telemetry."""

    @pytest.mark.parametrize(
        ("dialect", "ext"),
        [
            ("fanuc", ".nc"),
            ("haas", ".tap"),
            ("sinumerik", ".mpf"),
            ("heidenhain", ".h"),
            ("mazak", ".eia"),
            ("okuma", ".min"),
            ("brother", ".nc"),
            ("syntec", ".nc"),
            ("baltsystem", ".nc"),
        ],
    )
    def test_all_9_controllers_and_file_extensions(self, dialect: str, ext: str) -> None:
        if dialect == "heidenhain":
            nc = (
                "BEGIN PGM CIMCO_TEST MM\n"
                "TOOL CALL 2 Z S4500\n"
                "L Z+25 R0 FMAX\n"
                "L X+0 Y+0 R0 FMAX\n"
                "L Z-3 R0 F300\n"
                "L X+45 Y+0 R0 F650\n"
                "L X+45 Y+30 R0 F650\n"
                "L Z+25 R0 FMAX\n"
                "M30\n"
                "END PGM CIMCO_TEST MM\n"
            )
        elif dialect == "sinumerik":
            nc = (
                "G54 G90 G17\n"
                "T1 D1 M06\n"
                "S3800 M03\n"
                "G00 X0 Y0 Z20\n"
                "G01 Z-3 F300\n"
                "G01 X50 Y0 F700\n"
                "G01 X50 Y25 F700\n"
                "G00 Z20\n"
                "M30\n"
            )
        else:
            nc = (
                "%\n"
                "O5010\n"
                "G90 G17 G54 G40 G49 G80\n"
                f"{'T1.1 M06' if dialect == 'baltsystem' else 'T01 M06'}\n"
                "S4000 M03\n"
                "G00 X0.0 Y0.0 Z20.0\n"
                "G01 Z-3.0 F300.0\n"
                "G01 X50.0 Y0.0 F720.0\n"
                "G01 X50.0 Y30.0 F720.0\n"
                "G00 Z20.0\n"
                "M30\n"
                "%\n"
            )

        res = inspect_external_nc(
            CimcoInspectSpec(
                gcode=nc,
                filename=f"part_{dialect}{ext}",
                dialect=dialect,
                material_key="steel_45",
                tool_diameter_mm=10.0,
                run_tri_dexel=True,
                tri_dexel_resolution=(24, 24, 16),
            )
        )
        assert res.valid, (dialect, res.issues, res.collisions)
        assert res.dialect == dialect
        assert res.segment_count >= 3
        assert res.cutting_segments >= 2
        assert res.cutting_length_mm > 50.0
        assert res.peak_power_kw > 0.05
        assert res.estimated_time_sec > 1.0
        # Bidirectional mapping: every mapped segment points back to its exact source line
        assert len(res.line_to_segments) >= 3
        for ln_str, seg_indices in res.line_to_segments.items():
            ln_int = int(ln_str)
            for s_idx in seg_indices:
                assert res.segments[s_idx].source_line == ln_int

    def test_macro_b_live_variables_and_5x_telemetry(self) -> None:
        nc = """O5020
#100 = 0
#101 = 20.0
G90 G17 G54
S4200 M03
G43.4 H1
WHILE [#100 LT 2] DO1
  G00 X[#100 * #101] Y0.0 Z15.0 A15.0 C0.0
  G01 Z-4.0 F320.0
  G01 Y25.0 F680.0
  G01 Z2.0 F900.0
  G00 Z15.0
  #100 = [#100 + 1]
END1
G49
M30
"""
        res = inspect_external_nc(
            CimcoInspectSpec(
                gcode=nc,
                filename="macro5x.tap",
                dialect="fanuc",
                material_key="ti_vt6",
                run_tri_dexel=True,
                tri_dexel_resolution=(24, 24, 16),
            )
        )
        assert res.valid, (res.issues, res.collisions)
        assert res.macro_b_used is True
        assert res.loop_iterations == 2
        assert res.final_variables["#100"] == pytest.approx(2.0)
        assert res.final_variables["#101"] == pytest.approx(20.0)
        assert any(s.rtcp_active and abs(s.a_deg - 15.0) < 0.1 for s in res.segments)
        assert any(s.power_kw > 0.05 and "#100" in s.variables_snapshot for s in res.segments)
        assert len(SUPPORTED_SIM_DIALECTS) == 9


class TestCimcoGcodeDiff:
    """Verify G-code Diff computes text hunks, cycle-time delta, kW delta, and 3D trajectory deviation."""

    def test_diff_detects_feed_speedup_and_spatial_path_shift(self) -> None:
        nc_a = """O6001
G90 G17 G54
S3000 M03
G00 X0.0 Y0.0 Z10.0
G01 Z-3.0 F250.0
G01 X60.0 Y0.0 F400.0
G01 X60.0 Y40.0 F400.0
G00 Z10.0
M30
"""
        # Revision B: doubles feedrate (faster time, higher kW) and shifts Y wall from 40 -> 45 mm (5 mm 3D delta)
        nc_b = """O6001
G90 G17 G54
S3000 M03
G00 X0.0 Y0.0 Z10.0
G01 Z-3.0 F250.0
G01 X60.0 Y0.0 F800.0
G01 X60.0 Y45.0 F800.0
G00 Z10.0
M30
"""
        diff = diff_nc_programs(
            CimcoDiffSpec(
                gcode_a=nc_a,
                gcode_b=nc_b,
                label_a="Старая УП",
                label_b="Новая УП",
                dialect_a="fanuc",
                dialect_b="fanuc",
            )
        )
        assert diff.identical_text is False
        assert diff.lines_changed == 2
        assert diff.time_delta_sec < -3.0
        assert diff.time_delta_pct < -20.0
        assert diff.cutting_length_delta_mm == pytest.approx(5.0, abs=0.1)
        assert diff.peak_power_delta_kw > 0.0
        assert diff.max_trajectory_deviation_mm == pytest.approx(5.0, abs=0.1)
        assert diff.changed_3d_segments_count >= 1
        assert "-G01 X60.0 Y40.0 F400.0" in diff.unified_diff
        assert "+G01 X60.0 Y45.0 F800.0" in diff.unified_diff


class TestCimcoRestAndMcpParity:
    """Verify REST JSON + multipart upload and MCP tool execution for CIMCO Light mode."""

    def test_rest_inspect_upload_diff_and_mcp(self, tmp_path) -> None:
        app = create_app(workspace_dir=tmp_path)
        client = TestClient(app)

        nc = "%\nO5099\nG90 G17 G54\nS3500 M03\nG00 X0 Y0 Z10\nG01 Z-2 F300\nG01 X40 Y0 F600\nG00 Z10\nM30\n%\n"
        r1 = client.post("/api/cimco/inspect", json={"gcode": nc, "filename": "shop.tap", "run_tri_dexel": False})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["valid"] is True
        assert d1["segment_count"] >= 3

        # Multipart .mpf file upload
        r2 = client.post(
            "/api/cimco/import-file?run_tri_dexel=false",
            files={"file": ("test_siem.mpf", nc.encode("utf-8"), "text/plain")},
        )
        assert r2.status_code == 200
        assert r2.json()["filename"] == "test_siem.mpf"

        r3 = client.post("/api/cimco/diff", json={"gcode_a": nc, "gcode_b": nc.replace("F600", "F900")})
        assert r3.status_code == 200
        assert r3.json()["time_delta_sec"] < 0.0

        # MCP JSON-RPC parity call
        nc_disk = tmp_path / "disk_prog.nc"
        nc_disk.write_text(nc, encoding="utf-8")
        mcp = OpenCAMMCPServer()
        resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 501,
                "method": "tools/call",
                "params": {"name": "cam_cimco_import_file", "arguments": {"file_path": str(nc_disk), "run_tri_dexel": False}},
            }
        )
        assert resp is not None and "result" in resp
        assert resp["result"]["isError"] is False
