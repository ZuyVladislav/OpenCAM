"""Contract and syntax tests for the native CAD/CAM Studio UI (SprutCAM 20 / Siemens NX style)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from opencam.api.server import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
_EXTERNAL_URL_RE = re.compile(r"https?://|//cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr", re.IGNORECASE)
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2728\u2726\u26A1]",
)
_NEON_HEX_RE = re.compile(r"#(38bdf8|22d3ee|c084fc|0ea5e9|0d9488|facc15)\b", re.IGNORECASE)


def test_native_cad_ui_no_ai_styling_or_emoji() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    css = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")
    js_files = sorted((FRONTEND_DIR / "js").glob("*.js"))
    assert len(js_files) >= 5

    # Offline invariant and zero emoji across all UI files
    for fp in [FRONTEND_DIR / "index.html", FRONTEND_DIR / "styles.css", *js_files]:
        content = fp.read_text(encoding="utf-8")
        assert _EXTERNAL_URL_RE.search(content) is None, f"External URL found in {fp.name}"
        assert _EMOJI_RE.search(content) is None, f"Emoji character found in {fp.name}"

    # Zero glassmorphism, decorative gradients, or pill-shaped buttons/badges in CSS;
    # subtle native CAD elevation shadows (rgba alpha <= 0.25) are permitted, neon glows are forbidden.
    css_lower = css.lower()
    assert "backdrop-filter" not in css_lower
    assert "linear-gradient" not in css_lower
    assert "radial-gradient" not in css_lower
    assert "border-radius: 99" not in css_lower
    assert re.search(r"box-shadow\s*:[^;]*#[0-9a-f]{3,8}", css_lower) is None
    assert _NEON_HEX_RE.search(css) is None

    # No neon accents in HTML or JS UI modules
    assert _NEON_HEX_RE.search(html) is None
    for fp in js_files:
        text = fp.read_text(encoding="utf-8")
        assert _NEON_HEX_RE.search(text) is None, f"Neon hex found in {fp.name}"

    # No stray Unicode arrow/refresh symbols used as toolbar icons in HTML/panels
    for bad_glyph in ("&#8630;", "&#8631;", "&#9664;", "&#9654;", "↻"):
        assert bad_glyph not in html, f"Unicode icon glyph {bad_glyph} left in index.html"
    assert "↻" not in (FRONTEND_DIR / "js" / "panels.js").read_text(encoding="utf-8")


def test_native_cad_ui_viewcube_triad_tree_and_dock_contracts() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    css = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")
    panels_js = (FRONTEND_DIR / "js" / "panels.js").read_text(encoding="utf-8")
    vp_js = (FRONTEND_DIR / "js" / "viewport3d.js").read_text(encoding="utf-8")
    gcode_js = (FRONTEND_DIR / "js" / "gcode_sync.js").read_text(encoding="utf-8")
    main_js = (FRONTEND_DIR / "js" / "main.js").read_text(encoding="utf-8")

    # ViewCube + live XYZ triad
    for token in (
        'id="viewCubeWidget"',
        'id="viewCubeInner"',
        'id="vcHomeIso"',
        'id="xyzTriadSvg"',
        'id="triadLineX"',
        'id="triadLineY"',
        'id="triadLineZ"',
        'data-view="front"',
        'data-view="back"',
        'data-view="left"',
        'data-view="right"',
        'data-view="top"',
        'data-view="bottom"',
    ):
        assert token in html, f"Missing ViewCube/triad element {token}"
    assert "_updateViewCubeAndTriad" in vp_js
    assert 'mode === "back"' in vp_js and 'mode === "bottom"' in vp_js

    # Collapsible NX-style dock panels and maximize 3D toggle
    for token in (
        'id="workspaceGrid"',
        'id="panelLeft"',
        'id="btnToggleLeft"',
        'id="btnExpandLeft"',
        'id="panelRight"',
        'class="panel panel-right collapsed"',
        'id="btnToggleRight"',
        'id="btnMaxViewport"',
        'id="btnCopyGCode"',
        'id="gcodeLineBadge"',
        'id="treeSummaryNodes"',
    ):
        assert token in html, f"Missing dock/layout control {token}"
    assert ".workspace.left-collapsed" in css
    assert ".panel-right.collapsed .right-content" in css
    assert "openRightTab" in main_js
    assert "setLeftCollapsed" in main_js
    assert "setRightCollapsed" in main_js
    assert "gcodeLineBadge" in gcode_js

    # Monochrome SVG icons in technology tree
    assert "getOperationIconSvg" in panels_js
    assert "_TREE_ICON_PART" in panels_js
    assert "_TREE_ICON_STOCK" in panels_js
    assert "_TREE_ICON_FIX" in panels_js
    assert "_RECALC_SVG" in panels_js
    assert "opencam:open-tab" in panels_js

    # Serve check over FastAPI TestClient
    app = create_app()
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert 'id="viewCubeWidget"' in resp.text
    assert 'id="xyzTriadSvg"' in resp.text


def test_frontend_js_modules_syntax_and_static_serving() -> None:
    node_bin = shutil.which("node")
    if node_bin:
        for fp in sorted((FRONTEND_DIR / "js").glob("*.js")):
            proc = subprocess.run(
                [node_bin, "--check", str(fp)],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"JS syntax error in {fp.name}: {proc.stderr}"


def test_sprutcam_pro_ui_ru_icons_pbr_and_toolpath_legend() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    css = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")
    icons_js = (FRONTEND_DIR / "js" / "icons.js").read_text(encoding="utf-8")
    i18n_js = (FRONTEND_DIR / "js" / "i18n.js").read_text(encoding="utf-8")
    vp_js = (FRONTEND_DIR / "js" / "viewport3d.js").read_text(encoding="utf-8")
    main_js = (FRONTEND_DIR / "js" / "main.js").read_text(encoding="utf-8")

    # 1. Russian SprutCAM 20 terminology across HTML & i18n
    for ru_term in (
        "Заготовка",
        "Оснастка",
        "Установ",
        "Траектории",
        "Инструмент",
        "Точение",
        "Сверление",
        "Эрозия",
        "Коллизии",
        "Постпроцессор",
        "Карта наладки",
        "Дерево техпроцесса",
        "Инспектор свойств",
    ):
        assert ru_term in html, f"Missing Russian CAD/CAM term '{ru_term}' in index.html"
    for afr_term in ("Отверстия", "Карман", "Бобышка", "Паз", "Торец", "Канавка", "Резьба", "Фаска"):
        assert afr_term in i18n_js or afr_term in (FRONTEND_DIR / "js" / "panels.js").read_text(encoding="utf-8")

    # 2. Unified 24px ribbon & 16px tree CAD SVG icon pack (stroke 1.5px)
    assert 'width="24" height="24"' in icons_js
    assert 'width="16" height="16"' in icons_js
    assert 'stroke-width="1.5"' in icons_js
    for key in ("turning", "milling", "drilling", "wire_edm", "calculate", "simulate", "collisions", "postproc", "setup_sheet"):
        assert f"{key}:" in icons_js
    assert "mountRibbonIcons" in main_js

    # 3. PBR brushed metal + B-Rep crisp edges + SprutCAM 20 toolpath color coding & legend
    assert "createBrushedMetalTexture" in vp_js
    assert "getPartMetalPreset" in vp_js
    assert "LineDashedMaterial" in vp_js
    assert "_buildSprutToolpathGeometry" in vp_js
    assert "_updateActiveFrameHighlight" in vp_js
    assert "setPathSubLayerVisibility" in vp_js
    assert "fitCameraToScene" in vp_js
    for token in (
        'id="toolpathLegend"',
        'id="btnToggleLegend"',
        'id="tpShowRapid"',
        'id="tpShowLeadIn"',
        'id="tpShowCut"',
        'id="tpShowRetract"',
        'id="tpShowActive"',
        'id="statusBar"',
        'id="devTolSelect"',
        'id="deviationLegend"',
    ):
        assert token in html, f"Missing SprutCAM legend/status element {token}"
    assert "refreshDeviationMap" in main_js
    assert ".tp-legend" in css
    assert ".status-bar" in css


def test_studio_ui_v3_rounded_cad_controls_dropdown_and_presets() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    css = (FRONTEND_DIR / "styles.css").read_text(encoding="utf-8")
    i18n_js = (FRONTEND_DIR / "js" / "i18n.js").read_text(encoding="utf-8")
    main_js = (FRONTEND_DIR / "js" / "main.js").read_text(encoding="utf-8")

    # Native rounded radii (5px, 6px, 8px) and subtle elevation tokens
    assert "--r-sm: 5px" in css
    assert "--r-md: 6px" in css
    assert "--r-lg: 8px" in css
    assert "--elev-float:" in css

    # Custom styled select, checkbox, and range slider (no raw default browser look)
    assert "select {" in css and "appearance: none;" in css
    assert 'input[type="checkbox"]' in css
    assert 'input[type="range"]' in css

    # Rounded ribbon dropdown menu, frame-step player button, and built-in 3D/5-axis presets
    assert 'id="ribbonOpMenu"' in html
    assert ".rib-dropdown-menu" in css and ".rib-menu-item" in css
    assert "showRibbonOpMenu" in main_js
    assert 'id="btnStepSim"' in html
    for preset in ("fitting", "pocket_plate", "sculpted_mold", "multi_face_prism", "impeller_cone"):
        assert f'value="{preset}"' in html
    assert "СЕРИЯ 1.0" not in html and "СЕРИЯ 1.0" not in i18n_js

    # README showcase images exist and are linked
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for img_name in (
        "studio_turnmill_pbr.png",
        "studio_5axis_ipw_deviation.png",
        "studio_3d_mold_tooling.png",
        "studio_gost_setup_sheet.png",
    ):
        img_path = REPO_ROOT / "docs" / "images" / img_name
        assert img_path.is_file() and img_path.stat().st_size > 40_000, f"Missing showcase image {img_name}"
        assert f"docs/images/{img_name}" in readme, f"Showcase image {img_name} not linked in README.md"



