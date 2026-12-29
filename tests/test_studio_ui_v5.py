"""Контракты Studio между разметкой, динамическими панелями и пакетом приложения."""

from __future__ import annotations

import json
import re
from pathlib import Path

from opencam import __version__

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "frontend"
# Независимый список из 0.8.7, включая условные поля инспектора и вкладок.
BASELINE_IDS = frozenset(
    """
    afrBox btnApplyOp btnApplySetup btnApplyTemplate btnApplyTools btnBindGeomToOp btnClearFace
    btnCloseLegend btnCopyGCode btnDatumBotCenter btnDatumCorner btnDatumPickedFace btnDatumTopCenter
    btnDeleteTemplate btnDownload btnExpandLeft btnExportToolsCsv btnExportToolsJson btnFaceSetG54
    btnFitView btnGenerate btnLoadNestedGCode btnMaxViewport btnNextIssue btnOpAddRest btnOpClone
    btnOpDelete btnPbExportJson btnPbExportYaml btnPbReset btnPbSave btnPlay btnPrevIssue btnRecalc
    btnRedo btnRefreshEcon btnResetSim btnRibCollisions btnRibPost btnRibSetup btnRibSim btnRibTools
    btnRunNesting btnSaveProj btnSaveTemplate btnSaveUserLib btnSetEntryFromEdge btnSetupSheet
    btnStepSim btnToggleLeft btnToggleLegend btnTogglePostBuilder btnToggleRight btnTreeAddOp
    btnTreeAddRest btnTreeCloneOp btnTreeDeleteOp btnTreeSuppressOp btnUndo cfgAllowXn cfgAllowXp
    cfgAllowYn cfgAllowYp cfgAllowZn cfgAllowZp cfgArcFmt cfgChuckZ cfgDatumX cfgDatumY cfgDatumZ
    cfgFaceAllow cfgHsmSmooth cfgLineNums cfgMat cfgRadialAllow cfgRetract cfgStickout cfgStockD
    cfgStockDiam cfgStockH cfgStockKind cfgStockW cfgWcs chkFeedOpt chkG71 chkG76 chkGougeMap chkHexBar
    chkLiveCut chkMachineWorld chkTnrc chkTplAdaptGeom cycleTimeBadge devStats devTolSelect
    deviationLegend droAB droCollision droF droS droT droX droY droZ econBatchInput econCurrencySelect
    econRateInput economicsCard edEntryMode edEntryX edEntryY edHelixPitch edHelixR edLeadIn edLeadInR
    edLeadOut edLeadOutR edOpEnabled edOpName edOpTool edRampDeg edRestSourceOp engineStatus
    engraveInput faceActions faceDetails faceInspector faceTitle feedOptCard fileUpload
    ganttTimeReadout gcodeIsoBadge gcodeLineBadge gcodeMeta gcodeView holderCatalogUpload
    lblMachineWorld leadInOutCard machineInfoCard machineSelect maturityBadge modeTabs
    multichannelGanttCard nestClearance nestConsolidate nestCount nestLayout nestOutputMode
    nestResultBox nestSheetD nestSheetW nestingCard opEditorBox opList panelLeft panelRight partPreset
    pbCoolantOff pbCoolantOn pbDecimalPoint pbDialect pbEmitM01 pbFooter pbHeader pbKey pbLineStep
    pbLiveTag pbName pbToolChange postBuilderBox postDefUpload postSelect powerMeterCard projUpload
    propWcsSelect ribbonOpMenu rightPanelTitle setupConfigBox setupTabs sheetLangSelect
    sheetPaperSelect simCollisionTrack simReportBox simSlider simSpeed simStepLabel splitterLeft
    splitterRight statusBar statusMetrics statusNavHint statusOpInfo statusPartInfo stockDimsFields
    tab-api tab-gcode tab-opedit tab-setup tab-sim tab-tools templatesCard toastBar toolAssemblyPreview
    toolCatalogUpload toolFilterInput toolLdWarning toolPreviewSlot toolTableBox toolpathLegend
    tpShowActive tpShowCut tpShowLeadIn tpShowRapid tpShowRetract tplNameInput tplSelect
    treeAddOpSelect treeSummaryNodes triadLblX triadLblY triadLblZ triadLineX triadLineY triadLineZ
    vcHomeIso viewCubeInner viewCubeWidget viewport3d viewportWrap visChuck visEdges visPart visPaths
    visStock visTool wcsDatumCard workspaceGrid xyzTriadSvg
    """.split()
)


def test_studio_ui_id_compatibility() -> None:
    pattern = re.compile(r'(?<![\w-])id="([a-zA-Z][a-zA-Z0-9_-]*)"')
    static = pattern.findall((WEB / "index.html").read_text(encoding="utf-8"))
    assert len(static) == len(set(static))
    dynamic = {name for p in (WEB / "js").glob("*.js") for name in pattern.findall(p.read_text(encoding="utf-8"))}
    assert len(BASELINE_IDS) == 238
    assert not BASELINE_IDS.difference(static, dynamic)
    assert "ipwState" in static


def test_studio_versions_and_showcase() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert __version__ == "0.8.12"
    assert json.loads((WEB / "package.json").read_text(encoding="utf-8"))["version"] == __version__
    assert f'id="engineStatus">v{__version__}<' in html
    for theme in ("light", "dark"):
        assert f'data-palette="{theme}"' in html
    for script in ("build-appimage.sh", "build-deb.sh"):
        assert __version__ in (ROOT / "desktop/packaging/linux" / script).read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("turnmill_pbr", "5axis_ipw_deviation", "3d_mold_tooling", "dark_cad_theme", "gost_setup_sheet"):
        path = f"docs/images/studio_{name}.png"
        assert path in readme
        data = (ROOT / path).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert int.from_bytes(data[16:20], "big") == 1440
        assert int.from_bytes(data[20:24], "big") == 900
        assert len(data) > 40_000
