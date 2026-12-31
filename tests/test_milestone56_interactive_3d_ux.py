"""Tests for Milestone OC-M56 (PR #2): Interactive 3D CAD/CAM UX.

Covers:
1. B-Rep topological map (faces with surface_type/normal/area/triangle_range/adjacent_edges &
   edges with curve_type/polyline/tangents/adjacent_faces), automatic tangent edge chain
   (`select_tangent_chain`) & closed contour loop (`select_loop`), and binding multi-face
   (`face_ids`) & edge chains (`edge_chain_ids`) directly to CAM operations.
2. Multi-STEP 3D Fixture Assembly (`fixture_assembly.py`): built-in industrial presets +
   importing multiple external STEP files into one assembly, 6-DOF pos/rot transforms,
   geometric snaps (`mate_to_table`, `clamp_to_stock`, `snap_to_part_face`), compilation into
   native Rust `MachineCollisionTree` guard layer + per-component `TriangleBvh` collision check,
   and project save/load roundtrip.
3. REST + MCP 100% roundtrip verification for all new OC-M56 PR #2 endpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app
from opencam.geometry import (
    BRepEdgeInfo,
    PocketPlateParams,
    ShaftParams,
    generate_pocket_plate_step,
    generate_shaft_step,
    load_part,
    select_loop,
    select_tangent_chain,
)
from opencam.mcp.server import OpenCAMMCPServer
from opencam.models.fixture_assembly import (
    HAS_RUST_MACHINE_TREE,
    FixtureAssemblySpec,
    FixtureComponentSpec,
    check_fixture_assembly_collisions,
    snap_fixture_component,
)
from opencam.models.project import ProjectSpec
from opencam.service import OpenCAMService

# =============================================================================
# 1. B-Rep Topology Map, Tangent Edge Chain, Closed Loop & Multi-Geom Binding
# =============================================================================


def test_brep_topology_map_and_closed_loop_selection(tmp_path: Path) -> None:
    step_path = tmp_path / "pocket_plate.step"
    generate_pocket_plate_step(step_path, PocketPlateParams())
    loaded = load_part(step_path)

    assert len(loaded.face_catalog) >= 10
    assert len(loaded.edge_catalog) >= 20
    # Every edge must report adjacent B-Rep faces and every face must report adjacent edges
    assert all(len(e.adjacent_face_ids) >= 1 for e in loaded.edge_catalog)
    assert all(len(f.adjacent_edge_ids) >= 1 for f in loaded.face_catalog)
    assert all(f.triangle_count > 0 for f in loaded.face_catalog)

    # Pick an open horizontal linear edge on a planar Z face -> select_loop must close the XY wire loop
    horiz_line_edges = [
        e for e in loaded.edge_catalog
        if e.curve_type == "line" and not e.is_closed and abs(e.z_max - e.z_min) < 0.1
    ]
    assert horiz_line_edges
    loop = select_loop(loaded.edge_catalog, horiz_line_edges[0].edge_id)
    assert loop.mode == "loop"
    assert loop.is_closed is True
    assert len(loop.edge_ids) >= 4
    assert loop.total_length_mm > 20.0
    assert loop.loop_face_id is not None
    assert len(loop.contour_xy) >= 4


def test_select_tangent_chain_smooth_rounded_contour_vs_sharp_corner() -> None:
    # Build a synthetic rounded-corner contour: straight line -> 90deg quarter-arc -> straight line (G1 tangent!)
    # plus a sharp 90deg branch that must NOT be followed when max_angle_deg=20
    arc_pts = [
        (round(20.0 + 5.0 * math.sin(a), 3), round(5.0 - 5.0 * math.cos(a), 3), 10.0)
        for a in [k * (math.pi * 0.5 / 8.0) for k in range(9)]
    ]
    edges = [
        BRepEdgeInfo(
            edge_id=0,
            curve_type="line",
            length_mm=20.0,
            z_min=10.0,
            z_max=10.0,
            points=[(0.0, 0.0, 10.0), (20.0, 0.0, 10.0)],
            start_tangent=(1.0, 0.0, 0.0),
            end_tangent=(1.0, 0.0, 0.0),
            adjacent_face_ids=[0, 1],
        ),
        BRepEdgeInfo(
            edge_id=1,
            curve_type="circle",
            length_mm=7.854,
            z_min=10.0,
            z_max=10.0,
            points=arc_pts,
            start_tangent=(1.0, 0.0, 0.0),
            end_tangent=(0.0, 1.0, 0.0),
            adjacent_face_ids=[0, 2],
        ),
        BRepEdgeInfo(
            edge_id=2,
            curve_type="line",
            length_mm=15.0,
            z_min=10.0,
            z_max=10.0,
            points=[(25.0, 5.0, 10.0), (25.0, 20.0, 10.0)],
            start_tangent=(0.0, 1.0, 0.0),
            end_tangent=(0.0, 1.0, 0.0),
            adjacent_face_ids=[0, 3],
        ),
        # Sharp 90-degree spur at (25, 20, 10) going -X
        BRepEdgeInfo(
            edge_id=3,
            curve_type="line",
            length_mm=25.0,
            z_min=10.0,
            z_max=10.0,
            points=[(25.0, 20.0, 10.0), (0.0, 20.0, 10.0)],
            start_tangent=(-1.0, 0.0, 0.0),
            end_tangent=(-1.0, 0.0, 0.0),
            adjacent_face_ids=[0, 4],
        ),
    ]

    tc = select_tangent_chain(edges, seed_edge_id=0, max_angle_deg=20.0)
    assert tc.edge_ids == [0, 1, 2]
    assert tc.is_closed is False
    assert tc.max_corner_angle_deg <= 15.0
    assert tc.total_length_mm > 40.0
    assert len(tc.polyline_xyz) >= 10


def test_bind_multi_face_ids_and_edge_chain_to_cam_operations(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    part = svc.generate_reference_part("pocket_plate")
    part_id = part.part_id
    topo = svc.get_part_topology(part_id)
    assert topo["face_count"] >= 10 and topo["edge_count"] >= 20

    plan = svc.plan_operations(part_id, machine_key="haas_vf2_mill", postprocessor="haas")
    pid = plan.project_id
    setup = plan.project.setups[0]
    pocket_op = next(o for o in setup.operations if o.kind.value in {"mill_2d_pocket", "mill_2d_contour"})

    # 1) Multi-face Shift+Click binding
    planar_faces = [f["face_id"] for f in topo["faces"] if f["surface_type"] == "plane"][:2]
    assert len(planar_faces) == 2
    res_f = svc.bind_geometry_to_operation(pid, setup.id, pocket_op.id, face_ids=planar_faces)
    assert res_f["geometry"]["kind"] == "faces"
    assert res_f["operation"]["params"]["selected_face_ids"] == planar_faces
    assert "selected_face_ids" in res_f["updated_fields"]

    # 2) Loop edge chain binding (use horizontal top/pocket edge so XY loop has >=4 corners)
    line_edge = next(
        e for e in topo["edges"]
        if e["curve_type"] == "line" and not e["is_closed"] and abs(e["z_max"] - e["z_min"]) < 0.1
    )
    loop = svc.select_part_edge_chain(part_id, seed_edge_id=line_edge["edge_id"], mode="loop")
    assert loop["is_closed"] is True and len(loop["edge_ids"]) >= 4

    res_e = svc.bind_geometry_to_operation(pid, setup.id, pocket_op.id, edge_chain_ids=loop["edge_ids"])
    assert res_e["geometry"]["kind"] == "edge_chain"
    assert res_e["operation"]["params"]["selected_edge_chain_ids"] == loop["edge_ids"]
    assert res_e["toolpath"]["setups"][0]["operation_count"] >= 1
    assert res_e["toolpath"]["setups"][0]["total_cutting_length_mm"] > 10.0


# =============================================================================
# 2. Multi-STEP 3D Fixture Assembly, Snapping, Rust MachineTree & Persistence
# =============================================================================


def test_multi_step_fixture_assembly_snaps_rust_collision_and_persistence(tmp_path: Path) -> None:
    svc = OpenCAMService(workspace_dir=tmp_path)
    part = svc.generate_reference_part("pocket_plate")
    part_id = part.part_id
    plan = svc.plan_operations(part_id, machine_key="haas_vf2_mill", postprocessor="haas")
    pid = plan.project_id
    sid = plan.project.setups[0].id

    # Generate two real external STEP files to import into the 3D fixture assembly
    step1 = tmp_path / "custom_jaw_step1.step"
    step2 = tmp_path / "custom_clamp_step2.step"
    generate_pocket_plate_step(
        step1,
        PocketPlateParams(width=44.0, depth=34.0, height=24.0, pocket_width=22.0, pocket_depth=18.0, pocket_z=6.0),
    )
    generate_shaft_step(
        step2,
        ShaftParams(total_length=38.0, d_base=24.0, d_mid=18.0, d_tip=14.0, l_tip=12.0, l_mid=14.0, bore_diameter=0.0),
    )

    # 1) Add built-in vise preset + STEP #1 (via inline STEP text) + STEP #2 (via file path)
    asm1 = svc.upsert_fixture_component(pid, sid, {"id": "vise_main", "preset_key": "machine_vise_125"})
    assert asm1["component_count"] == 1
    asm2 = svc.upsert_fixture_component(
        pid,
        sid,
        {
            "id": "jaw_step_1",
            "name": "Кастомная губка STEP-1",
            "step_filename": step1.name,
            "step_content": step1.read_text(encoding="utf-8", errors="ignore"),
            "pos_mm": [0.0, 50.0, 10.0],
        },
    )
    assert asm2["component_count"] == 2
    asm3 = svc.upsert_fixture_component(
        pid,
        sid,
        {
            "id": "clamp_step_2",
            "name": "Упор-прижим STEP-2",
            "step_path": str(step2),
            "pos_mm": [-70.0, 0.0, 5.0],
            "rot_deg": [0.0, 0.0, 90.0],
        },
    )
    assert asm3["component_count"] == 3
    for comp in asm3["components"]:
        assert comp["triangle_count"] >= 12

    # 2) Geometric snaps: mate_to_table, clamp_to_stock, snap_to_part_face
    snapped_tbl = svc.snap_fixture_component_in_setup(pid, sid, "vise_main", "mate_to_table", table_z_mm=-52.0)
    vise_comp = next(c for c in snapped_tbl["components"] if c["id"] == "vise_main")
    assert abs(vise_comp["world_aabb_min"][2] - (-52.0)) < 0.05

    snapped_stock = svc.snap_fixture_component_in_setup(pid, sid, "clamp_step_2", "clamp_to_stock", side="-x", clearance_mm=1.0)
    clamp_comp = next(c for c in snapped_stock["components"] if c["id"] == "clamp_step_2")
    part_bmin_x = svc.get_part_topology(part_id, include_triangles=False)["bbox_min"][0]
    assert abs(clamp_comp["world_aabb_max"][0] - (part_bmin_x - 1.0)) < 0.1

    topo = svc.get_part_topology(part_id, include_triangles=False)
    top_face = max(topo["faces"], key=lambda f: f["z_max"])
    snapped_face = svc.snap_fixture_component_in_setup(
        pid, sid, "jaw_step_1", "snap_to_part_face", face_id=top_face["face_id"], clearance_mm=0.5
    )
    assert any("snap_to_part_face" in h for h in snapped_face["snapped_component"]["snap_history"])

    # 3) Compile entire multi-STEP assembly into Rust MachineCollisionTree & audit clean vs crash frames
    clean_rep = svc.check_fixture_assembly_collisions_in_setup(
        pid,
        sid,
        custom_frames=[{"x": 0.0, "y": 0.0, "z": 160.0, "op_id": "op_safe", "frame_index": 0}],
    )
    if HAS_RUST_MACHINE_TREE:
        assert clean_rep["engine"] == "rust_machine_tree_bvh"
        assert clean_rep["machine_tree_nodes"] == 6
    assert clean_rep["compiled_triangle_count"] > 100
    assert clean_rep["collision_free"] is True

    # Deliberately plunge tool into the imported STEP #2 clamp component
    cx = 0.5 * (clamp_comp["world_aabb_min"][0] + clamp_comp["world_aabb_max"][0])
    cy = 0.5 * (clamp_comp["world_aabb_min"][1] + clamp_comp["world_aabb_max"][1])
    cz = 0.5 * (clamp_comp["world_aabb_min"][2] + clamp_comp["world_aabb_max"][2])
    hit_rep = svc.check_fixture_assembly_collisions_in_setup(
        pid,
        sid,
        custom_frames=[{"x": cx, "y": cy, "z": cz, "op_id": "op_crash", "frame_index": 7}],
    )
    assert hit_rep["collision_free"] is False
    assert hit_rep["collision_count"] >= 1
    if HAS_RUST_MACHINE_TREE:
        assert hit_rep["machine_tree_hits"] >= 1
    assert any(h["component_id"] == "clamp_step_2" for h in hit_rep["hits"])

    # 4) Save & reload project roundtrip preserves full 3D fixture assembly
    proj_file = tmp_path / "saved_with_fixtures.ocam.json"
    proj_obj = ProjectSpec.model_validate(svc.get_project(pid))
    proj_obj.save(proj_file)
    reloaded = ProjectSpec.load(proj_file)
    assert reloaded.setups[0].fixture_assembly is not None
    assert len(reloaded.setups[0].fixture_assembly.components) == 3
    assert {c.id for c in reloaded.setups[0].fixture_assembly.components} == {"vise_main", "jaw_step_1", "clamp_step_2"}


def test_fixture_assembly_direct_api_and_path_traversal_guard(tmp_path: Path) -> None:
    # Direct unit test of FixtureAssemblySpec with 3-jaw chuck + strap clamp
    asm = FixtureAssemblySpec(
        setup_id="setup_1",
        table_z_mm=0.0,
        components=[
            FixtureComponentSpec(id="chuck1", name="Патрон 3-кулачковый", kind="chuck_3jaw", preset_key="chuck_3jaw_160"),
            FixtureComponentSpec(id="clamp1", name="Прихват M12", kind="strap_clamp", preset_key="strap_clamp_m12"),
        ],
    )
    snap_fixture_component(asm, "chuck1", "mate_to_table", table_z_mm=0.0)
    snap_fixture_component(asm, "clamp1", "clamp_to_stock", stock_bbox_min=(-30, -30, 72), stock_bbox_max=(30, 30, 102), side="+x")
    rep = check_fixture_assembly_collisions(asm, [{"x": 0.0, "y": 0.0, "z": 120.0}])
    assert rep.collision_free is True
    assert rep.compiled_triangle_count > 100

    # REST security guard against arbitrary filesystem read via step_path
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    part = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()
    proj = client.post(
        "/api/projects/plan",
        json={"part_id": part["part_id"], "machine_key": "haas_vf2_mill", "postprocessor": "haas"},
    ).json()
    pid = proj["project_id"]
    sid = proj["project"]["setups"][0]["id"]

    bad_resp = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"step_path": "/etc/passwd"},
    )
    assert bad_resp.status_code == 422


# =============================================================================
# 3. REST + MCP Roundtrip for All New OC-M56 PR #2 Endpoints
# =============================================================================


def test_milestone56_pr2_rest_and_mcp_roundtrip(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "rest")
    client = TestClient(app)

    part = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()
    part_id = part["part_id"]
    proj = client.post(
        "/api/projects/plan",
        json={"part_id": part_id, "machine_key": "haas_vf2_mill", "postprocessor": "haas"},
    ).json()
    pid = proj["project_id"]
    sid = proj["project"]["setups"][0]["id"]

    # REST: topology & select-chain
    r_topo = client.get(f"/api/parts/{part_id}/topology")
    assert r_topo.status_code == 200
    topo = r_topo.json()
    assert topo["face_count"] >= 10 and topo["edge_count"] >= 20
    seed_e = next(e["edge_id"] for e in topo["edges"] if e["curve_type"] == "line" and not e["is_closed"])

    r_chain = client.post(
        f"/api/parts/{part_id}/topology/select-chain",
        json={"seed_edge_id": seed_e, "mode": "loop"},
    )
    assert r_chain.status_code == 200
    assert r_chain.json()["is_closed"] is True

    # REST: fixture presets, upsert, snap, check-collisions, delete
    assert len(client.get("/api/fixtures/presets").json()) >= 7
    r_add = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components",
        json={"id": "rest_vise", "preset_key": "machine_vise_125", "pos_mm": [0, 0, -55]},
    )
    assert r_add.status_code == 200 and r_add.json()["component_count"] == 1
    r_snap = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/snap",
        json={"component_id": "rest_vise", "mode": "mate_to_table", "table_z_mm": -60.0},
    )
    assert r_snap.status_code == 200
    r_col = client.post(
        f"/api/projects/{pid}/setups/{sid}/fixture-assembly/check-collisions",
        json={"safety_margin_mm": 0.5},
    )
    assert r_col.status_code == 200 and r_col.json()["compiled_triangle_count"] > 20
    r_del = client.delete(f"/api/projects/{pid}/setups/{sid}/fixture-assembly/components/rest_vise")
    assert r_del.status_code == 200 and r_del.json()["component_count"] == 0

    # MCP roundtrip
    svc = OpenCAMService(workspace_dir=tmp_path / "mcp")
    mcp = OpenCAMMCPServer(svc)

    def call(tool: str, arguments: dict | None = None) -> dict:
        resp = mcp.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments or {}}}
        )
        assert resp is not None and "result" in resp, f"MCP {tool} failed: {resp}"
        return json.loads(resp["result"]["content"][0]["text"])

    mp = call("cam_generate_reference_part", {"family": "pocket_plate"})
    m_topo = call("cam_get_part_topology", {"part_id": mp["part_id"]})
    assert m_topo["face_count"] >= 10
    m_e = next(e["edge_id"] for e in m_topo["edges"] if e["curve_type"] == "line" and not e["is_closed"])
    m_loop = call("cam_select_edge_chain", {"part_id": mp["part_id"], "seed_edge_id": m_e, "mode": "loop"})
    assert m_loop["is_closed"] is True

    m_proj = call("cam_plan_operations", {"part_id": mp["part_id"], "machine_key": "haas_vf2_mill", "postprocessor": "haas"})
    mpid = m_proj["project_id"]
    msid = m_proj["project"]["setups"][0]["id"]
    assert len(call("cam_fixture_presets")) >= 7
    m_add = call("cam_upsert_fixture_component", {"project_id": mpid, "setup_id": msid, "component": {"id": "mcp_clamp", "preset_key": "strap_clamp_m12"}})
    assert m_add["component_count"] == 1
    m_get = call("cam_get_fixture_assembly", {"project_id": mpid, "setup_id": msid})
    assert m_get["component_count"] == 1
    m_snap = call("cam_snap_fixture_component", {"project_id": mpid, "setup_id": msid, "component_id": "mcp_clamp", "mode": "clamp_to_stock", "side": "-x"})
    assert m_snap["component_count"] == 1
    m_col = call("cam_check_fixture_assembly_collisions", {"project_id": mpid, "setup_id": msid})
    assert m_col["compiled_triangle_count"] > 20
    m_del = call("cam_delete_fixture_component", {"project_id": mpid, "setup_id": msid, "component_id": "mcp_clamp"})
    assert m_del["component_count"] == 0
