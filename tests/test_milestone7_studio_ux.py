"""Milestone 7 verification tests: interactive Studio UX (edge ops, move op, lead-in/out)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.cam import LeadInOutConfig, apply_lead_in_out, apply_lead_in_out_from_params
from opencam.models.cldata import (
    MotionType,
    OperationToolpath,
    SetupToolpath,
    SpindleMode,
    ToolpathBlock,
)
from opencam.models.machines import get_machine_profile
from opencam.postprocessors import get_postprocessor, verify_gcode
from opencam.simulation import backplot_gcode


def _base_mill_op() -> OperationToolpath:
    return OperationToolpath(
        operation_id="op_lead",
        operation_name="01 Pocket",
        operation_kind="mill_2d_contour",
        tool_id="t1",
        tool_number=1,
        tool_offset=1,
        live_tool=True,
        blocks=[
            ToolpathBlock(motion=MotionType.TOOL_CHANGE, tool_number=1, live_tool=True),
            ToolpathBlock(motion=MotionType.SPINDLE, spindle_mode=SpindleMode.RPM, spindle_speed=4500, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, x=0.0, y=0.0, z=15.0, live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=-4.0, live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=0.0, z=-4.0, feed=900.0, feed_mode="G98", live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=40.0, y=25.0, z=-4.0, feed=900.0, feed_mode="G98", live_tool=True),
            ToolpathBlock(motion=MotionType.LINEAR, x=0.0, y=25.0, z=-4.0, feed=900.0, feed_mode="G98", live_tool=True),
            ToolpathBlock(motion=MotionType.RAPID, z=15.0, live_tool=True),
        ],
    )


def test_lead_in_out_modes_produce_valid_gcode_and_backplot() -> None:
    mach = get_machine_profile("haas_vf2_mill")
    base = _base_mill_op()

    for cfg in [
        LeadInOutConfig(entry_mode="ramp", ramp_angle_deg=5.0, lead_out_type="linear", lead_out_radius_mm=2.5),
        LeadInOutConfig(entry_mode="helix", helix_radius_mm=2.0, helix_pitch_mm=2.0, lead_out_type="tangent_arc"),
        LeadInOutConfig(entry_mode="tangent_arc", lead_in_radius_mm=3.0, lead_out_type="tangent_arc", lead_out_radius_mm=3.0),
        LeadInOutConfig(lead_in_type="linear", lead_in_radius_mm=2.0, entry_x=2.0, entry_y=1.0),
    ]:
        mod = apply_lead_in_out(base, cfg)
        assert len(mod.blocks) > len(base.blocks)
        stp = SetupToolpath(setup_id="s1", setup_name="S1", operations=[mod])
        for dialect, mkey in [("fanuc", "haas_vf2_mill"), ("baltsystem", "baltsystem_nc310_mill")]:
            m = get_machine_profile(mkey)
            nc = get_postprocessor(dialect).post_process(stp, m)
            rep = verify_gcode(nc, dialect=dialect, machine=m)
            assert rep.valid, f"{cfg.entry_mode}/{dialect} invalid: {rep.issues}"
            bp = backplot_gcode(nc, dialect=dialect, machine=m)
            assert bp.valid, f"{cfg.entry_mode}/{dialect} backplot invalid: {bp.issues}"

    # Default noop leaves toolpath untouched
    same = apply_lead_in_out_from_params(base, {"entry_mode": "plunge", "lead_in_type": "none"})
    assert len(same.blocks) == len(base.blocks)
    assert mach.rapid_rate_mm_min > 0


def test_api_move_operation_and_add_from_edge(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "flange", "params": {}})
    assert gen.status_code == 200
    part_id = gen.json()["part_id"]

    mesh_resp = client.get(f"/api/parts/{part_id}/mesh")
    assert mesh_resp.status_code == 200
    edges = mesh_resp.json().get("edges", [])
    assert len(edges) >= 1
    edge_id = edges[0]["edge_id"]

    plan = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    )
    assert plan.status_code == 200
    proj_id = plan.json()["project_id"]
    setup = plan.json()["project"]["setups"][0]
    setup_id = setup["id"]

    # Add contour from B-Rep edge
    edge_op = client.post(
        f"/api/projects/{proj_id}/operations/from-edge",
        json={"setup_id": setup_id, "edge_id": edge_id, "action": "mill_2d_contour"},
    )
    assert edge_op.status_code == 200, edge_op.text
    added = edge_op.json()["added_operation"]
    assert added["params"]["entry_mode"] == "tangent_arc"
    ops_before = [o["id"] for o in edge_op.json()["project"]["setups"][0]["operations"]]
    assert len(ops_before) >= 2

    # Move last op up, then back down
    last_id = ops_before[-1]
    mv_up = client.post(
        f"/api/projects/{proj_id}/setups/{setup_id}/operations/{last_id}/move",
        json={"direction": "up"},
    )
    assert mv_up.status_code == 200
    assert mv_up.json()["moved"] is True
    ops_after_up = [o["id"] for o in mv_up.json()["project"]["setups"][0]["operations"]]
    assert ops_after_up[-2] == last_id

    mv_dn = client.post(
        f"/api/projects/{proj_id}/setups/{setup_id}/operations/{last_id}/move",
        json={"direction": "down"},
    )
    assert mv_dn.status_code == 200
    assert mv_dn.json()["moved"] is True
    ops_after_dn = [o["id"] for o in mv_dn.json()["project"]["setups"][0]["operations"]]
    assert ops_after_dn == ops_before


def test_studio_ui_milestone7_controls_and_clean_cad_style() -> None:
    root = Path(__file__).resolve().parent.parent
    panels_js = (root / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")
    vp_js = (root / "frontend" / "js" / "viewport3d.js").read_text(encoding="utf-8")
    css = (root / "frontend" / "styles.css").read_text(encoding="utf-8")

    assert "op-move-btn" in panels_js
    assert "edEntryMode" in panels_js
    assert "edLeadIn" in panels_js
    assert "edLeadOut" in panels_js
    assert "edEntryX" in panels_js
    assert "btnSetEntryFromEdge" in vp_js
    assert "operations/from-edge" in vp_js
    assert ".op-move-btn" in css

    for txt in (panels_js, vp_js):
        for emoji in ("🚀", "✨", "✦", "🔥"):
            assert emoji not in txt
