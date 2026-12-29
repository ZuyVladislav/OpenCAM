"""Tests for Studio process management (add, clone, suppress, reorder, delete, Rest Machining) and DOM ID contracts."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "frontend" / "index.html"


def test_process_management_lifecycle_and_rest_machining(tmp_path: Path) -> None:
    app = create_app(workspace_dir=tmp_path / "ws_proc_mgr")
    client = TestClient(app)

    gen = client.post("/api/parts/generate", json={"family": "pocket_plate"}).json()
    plan = client.post(
        "/api/projects/plan",
        json={"part_id": gen["part_id"], "machine_key": "haas_vf2_mill", "postprocessor": "fanuc"},
    ).json()
    pid = plan["project_id"]
    setup = plan["project"]["setups"][0]
    sid = setup["id"]
    orig_ops = setup["operations"]
    assert len(orig_ops) >= 2
    first_op = orig_ops[0]

    # 1. Add a 2.5D pocket operation explicitly
    r_add = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations",
        json={"kind": "mill_2d_pocket", "after_op_id": first_op["id"]},
    )
    assert r_add.status_code == 200, r_add.text
    added_pocket = r_add.json()["added_operation"]
    assert added_pocket["kind"] == "mill_2d_pocket"

    # 2. Add Rest Machining referencing the previous cutter automatically
    r_rest = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations",
        json={
            "kind": "mill_rest_machining",
            "after_op_id": added_pocket["id"],
            "source_op_id": added_pocket["id"],
        },
    )
    assert r_rest.status_code == 200, r_rest.text
    rest_op = r_rest.json()["added_operation"]
    assert rest_op["kind"] == "mill_rest_machining"
    assert rest_op["params"]["source_op_id"] == added_pocket["id"]
    tools_by_id = {t["id"]: t for t in r_rest.json()["project"]["tools"]}
    prev_d = tools_by_id[added_pocket["tool_id"]]["diameter"]
    rest_d = tools_by_id[rest_op["tool_id"]]["diameter"]
    assert rest_d < prev_d, f"Rest cutter D{rest_d} must be smaller than previous cutter D{prev_d}"
    assert rest_op["params"]["prev_tool_diameter"] >= prev_d - 1e-3

    # 3. Clone an operation
    r_clone = client.post(f"/api/projects/{pid}/setups/{sid}/operations/{added_pocket['id']}/clone")
    assert r_clone.status_code == 200, r_clone.text
    cloned_op = r_clone.json()["cloned_operation"]
    assert cloned_op["id"] != added_pocket["id"]
    assert "(copy)" in cloned_op["name"]

    # 4. Suppress and re-enable an operation
    r_sup = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations/{cloned_op['id']}/suppress",
        json={"enabled": False},
    )
    assert r_sup.status_code == 200, r_sup.text
    assert r_sup.json()["enabled"] is False
    active_ids = [o["id"] for o in r_sup.json()["toolpath"]["setups"][0]["operations"]]
    assert cloned_op["id"] not in active_ids

    r_ena = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations/{cloned_op['id']}/suppress",
        json={"enabled": True},
    )
    assert r_ena.status_code == 200, r_ena.text
    assert r_ena.json()["enabled"] is True

    # 5. Reorder operation via target_index
    r_move = client.post(
        f"/api/projects/{pid}/setups/{sid}/operations/{cloned_op['id']}/move",
        json={"target_index": 0},
    )
    assert r_move.status_code == 200, r_move.text
    assert r_move.json()["project"]["setups"][0]["operations"][0]["id"] == cloned_op["id"]

    # 6. Delete cloned operation
    r_del = client.delete(f"/api/projects/{pid}/setups/{sid}/operations/{cloned_op['id']}")
    assert r_del.status_code == 200, r_del.text
    rem_ids = [o["id"] for o in r_del.json()["project"]["setups"][0]["operations"]]
    assert cloned_op["id"] not in rem_ids

    # 7. Final G-code verification passes cleanly
    gc = client.get(f"/api/projects/{pid}/gcode?setup_id={sid}&postprocessor=fanuc")
    assert gc.status_code == 200
    assert gc.json()["all_valid"] is True
    assert gc.json()["setups"][0]["iso_verification"]["valid"] is True


def test_studio_dom_id_contracts_preserved() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', html))
    # Preserve all core Studio UI v4 DOM IDs (126+ across index.html + panels)
    required_static_ids = {
        "engineStatus",
        "modeTabs",
        "btnUndo",
        "btnRedo",
        "btnSaveProj",
        "projUpload",
        "sheetLangSelect",
        "sheetPaperSelect",
        "partPreset",
        "btnGenerate",
        "fileUpload",
        "btnRibSetup",
        "btnRibTools",
        "btnRecalc",
        "btnRibSim",
        "btnRibCollisions",
        "btnRibPost",
        "btnSetupSheet",
        "btnDownload",
        "ribbonOpMenu",
        "workspaceGrid",
        "panelLeft",
        "cycleTimeBadge",
        "btnToggleLeft",
        "btnExpandLeft",
        "setupTabs",
        "treeSummaryNodes",
        "opList",
        "maturityBadge",
        "machineSelect",
        "postSelect",
        "propWcsSelect",
        "engraveInput",
        "chkHexBar",
        "chkG71",
        "chkG76",
        "chkTnrc",
        "chkFeedOpt",
        "afrBox",
        "splitterLeft",
        "viewportWrap",
        "btnFitView",
        "btnMaxViewport",
        "visPart",
        "visEdges",
        "visStock",
        "visChuck",
        "visPaths",
        "visTool",
        "chkGougeMap",
        "chkLiveCut",
        "lblMachineWorld",
        "chkMachineWorld",
        "btnToggleLegend",
        "viewport3d",
        "viewCubeWidget",
        "vcHomeIso",
        "viewCubeInner",
        "xyzTriadSvg",
        "triadLineX",
        "triadLineY",
        "triadLineZ",
        "toolpathLegend",
        "btnCloseLegend",
        "tpShowRapid",
        "tpShowLeadIn",
        "tpShowCut",
        "tpShowRetract",
        "tpShowActive",
        "deviationLegend",
        "devTolSelect",
        "devStats",
        "toastBar",
        "faceInspector",
        "faceTitle",
        "btnClearFace",
        "faceDetails",
        "faceActions",
        "btnPlay",
        "btnStepSim",
        "btnResetSim",
        "simSpeed",
        "simCollisionTrack",
        "simSlider",
        "btnPrevIssue",
        "btnNextIssue",
        "simStepLabel",
        "droX",
        "droY",
        "droZ",
        "droAB",
        "droT",
        "droS",
        "droF",
        "droCollision",
        "splitterRight",
        "panelRight",
        "rightPanelTitle",
        "btnToggleRight",
        "tab-gcode",
        "cfgArcFmt",
        "cfgRetract",
        "cfgLineNums",
        "cfgHsmSmooth",
        "postDefUpload",
        "btnCopyGCode",
        "gcodeMeta",
        "gcodeLineBadge",
        "gcodeView",
        "tab-setup",
        "setupConfigBox",
        "tab-opedit",
        "opEditorBox",
        "tab-tools",
        "toolTableBox",
        "tab-sim",
        "simReportBox",
        "tab-api",
        "statusBar",
        "statusPartInfo",
        "statusOpInfo",
        "statusMetrics",
        "statusNavHint",
    }
    missing = required_static_ids - ids
    assert not missing, f"Missing required DOM IDs in index.html: {sorted(missing)}"

    panels_js = (ROOT / "frontend" / "js" / "panels.js").read_text(encoding="utf-8")
    for dynamic_id in (
        "treeAddOpSelect",
        "btnTreeAddOp",
        "btnTreeAddRest",
        "btnTreeCloneOp",
        "btnTreeSuppressOp",
        "btnTreeDeleteOp",
        "btnOpClone",
        "btnOpAddRest",
        "btnOpDelete",
        "edRestSourceOp",
    ):
        assert dynamic_id in panels_js, f"Missing process management control ID {dynamic_id} in panels.js"
