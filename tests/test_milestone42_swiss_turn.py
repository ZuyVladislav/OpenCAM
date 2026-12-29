"""Tests for Milestone 42 PR #1: Swiss-Type Multi-Channel Automatic Lathes."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam.swiss_turn import (
    SwissPartSpec,
    get_swiss_preset,
    list_swiss_presets,
    plan_and_post_swiss,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.service import OpenCAMService


def test_swiss_presets_catalog_complete() -> None:
    presets = list_swiss_presets()
    keys = {p["key"] for p in presets}
    assert len(presets) >= 7
    assert {
        "citizen_l20_xii",
        "citizen_l32_xii",
        "star_sr20r_iv",
        "star_sr32j_iii",
        "tsugami_b0205",
        "tsugami_ss327",
        "sinumerik_swiss_3ch",
    }.issubset(keys)
    l20 = get_swiss_preset("citizen_l20_xii")
    assert l20.channels == 3
    assert l20.guide_bushing_z_mm > 0.0
    assert l20.gang_stations >= 5


@pytest.mark.parametrize(
    ("machine_key", "expected_sync_token", "expected_channels"),
    [
        ("citizen_l20_xii", "!23L10", [1, 2, 3]),
        ("star_sr20r_iv", "M210", [1, 2]),
        ("tsugami_b0205", "M510", [1, 2]),
        ("sinumerik_swiss_3ch", "WAITM(10,1,2,3)", [1, 2, 3]),
    ],
)
def test_swiss_all_dialects_sync_and_verification(
    machine_key: str,
    expected_sync_token: str,
    expected_channels: list[int],
) -> None:
    part = SwissPartSpec(
        name="precision_valve_pin",
        bar_diameter_mm=16.0,
        part_length_mm=58.0,
        guide_bushing_enabled=True,
        turned_steps=[(10.0, 22.0), (14.0, 28.0)],
        cross_hole_diameter_mm=3.0,
        back_bore_diameter_mm=4.5,
        back_bore_depth_mm=14.0,
        back_chamfer_mm=0.6,
        material="stainless_12x18",
    )
    res = plan_and_post_swiss(part, machine_key=machine_key)
    assert res.channels == expected_channels
    assert res.verification.valid is True
    assert res.verification.sync_balanced is True
    assert res.verification.spindle_sync_ok is True
    assert res.verification.guide_bushing_ok is True
    assert res.speedup_ratio >= 1.1
    assert res.parallel_cycle_time_sec < res.serial_cycle_time_sec
    assert len(res.sync_barriers) >= 4
    assert expected_sync_token in res.channel_programs["$1"]
    for c in expected_channels:
        prog = res.channel_programs[f"${c}"]
        assert f"${c}" in prog or f"CHANNEL {c}" in prog
        assert len(prog.splitlines()) >= 10


def test_swiss_long_shaft_auto_rechuck_with_guide_bushing() -> None:
    part = SwissPartSpec(
        bar_diameter_mm=12.0,
        part_length_mm=135.0,
        guide_bushing_enabled=True,
        turned_steps=[(8.0, 50.0), (10.0, 65.0), (11.5, 20.0)],
    )
    res = plan_and_post_swiss(part, machine_key="citizen_l20_xii")
    assert res.rechuck_count >= 2
    assert res.verification.rechuck_zones == res.rechuck_count + 1
    assert res.verification.valid is True
    assert any(seg.kind == "bar_feed" for seg in res.segments)
    assert "RECHUCK" in res.channel_programs["$1"]


def test_swiss_without_guide_bushing_long_part_flagged() -> None:
    part = SwissPartSpec(
        bar_diameter_mm=16.0,
        part_length_mm=195.0,
        guide_bushing_enabled=False,
        turned_steps=[(12.0, 150.0)],
    )
    res = plan_and_post_swiss(part, machine_key="star_sr20r_iv")
    assert res.verification.guide_bushing_ok is False
    assert res.verification.valid is False
    assert any("guide bushing" in err.lower() for err in res.verification.errors)


def test_swiss_channels_override_2_vs_3() -> None:
    part = SwissPartSpec(bar_diameter_mm=20.0, part_length_mm=50.0)
    r2 = plan_and_post_swiss(part, machine_key="citizen_l20_xii", channels_override=2)
    r3 = plan_and_post_swiss(part, machine_key="citizen_l20_xii", channels_override=3)
    assert r2.channels == [1, 2]
    assert r3.channels == [1, 2, 3]
    assert "$3" not in r2.channel_programs
    assert "$3" in r3.channel_programs
    assert re.search(r"!2L10", r2.channel_programs["$1"])
    assert re.search(r"!23L10", r3.channel_programs["$1"])


def test_swiss_rest_and_mcp_roundtrip(tmp_path) -> None:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)

    r_presets = client.get("/api/swiss/presets")
    assert r_presets.status_code == 200
    presets = r_presets.json()
    assert len(presets) >= 7

    r_plan = client.post(
        "/api/swiss/plan-and-post",
        json={
            "machine_key": "tsugami_ss327",
            "part_spec": {
                "bar_diameter_mm": 24.0,
                "part_length_mm": 74.0,
                "guide_bushing_enabled": True,
                "turned_steps": [[18.0, 30.0], [21.0, 35.0]],
            },
        },
    )
    assert r_plan.status_code == 200
    data = r_plan.json()
    assert data["channels"] == [1, 2, 3]
    assert data["verification"]["valid"] is True
    assert "$1" in data["channel_programs"] and "$3" in data["channel_programs"]

    # MCP round-trip
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)
    resp1 = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "cam_swiss_presets", "arguments": {}},
        }
    )
    assert resp1 is not None and "result" in resp1
    mcp_presets = json.loads(resp1["result"]["content"][0]["text"])
    assert len(mcp_presets) == len(presets)

    resp2 = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "cam_swiss_plan_and_post",
                "arguments": {
                    "machine_key": "citizen_l20_xii",
                    "part_spec": {"bar_diameter_mm": 16.0, "part_length_mm": 64.0},
                },
            },
        }
    )
    assert resp2 is not None and "result" in resp2
    mcp_plan = json.loads(resp2["result"]["content"][0]["text"])
    assert mcp_plan["verification"]["valid"] is True
    assert mcp_plan["speedup_ratio"] >= 1.1
