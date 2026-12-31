"""Проверка Studio в Chrome. OPENCAM_TEST_CHROME указывает на исполняемый файл браузера."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import pytest
import uvicorn

from opencam.api.server import create_app


def check_hidden(pid):
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    visible = []
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @callback
    def inspect(hwnd, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(owner))
        if owner.value == pid and user.IsWindowVisible(ctypes.c_void_p(hwnd)):
            visible.append(hwnd)
        return True

    assert user.EnumWindows(inspect, 0)
    print("visible", pid, len(visible))
    assert not visible


def wait_for(probe, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = probe()
        if value:
            return value
        time.sleep(0.15)
    raise TimeoutError("Studio не перешла в ожидаемое состояние")


class Studio:
    """Одно изолированное окно headless и одна вкладка для всех размеров и деталей."""

    def __init__(self, ws):
        self.ws = ws
        self.seq = 0
        self.errors = []
        for domain in ("Page", "Runtime", "Network", "Log"):
            self.call(f"{domain}.enable")

    def call(self, method, **params):
        self.seq += 1
        self.ws.send(json.dumps({"id": self.seq, "method": method, "params": params}))
        while True:
            event = json.loads(self.ws.recv(timeout=40))
            if event.get("id") == self.seq:
                assert "error" not in event, event
                return event["result"]
            name = event.get("method")
            data = event.get("params", {})
            if name == "Runtime.exceptionThrown":
                self.errors.append(data["exceptionDetails"].get("exception", {}).get("description", "exception"))
            if name == "Runtime.consoleAPICalled" and data["type"] == "error":
                self.errors.append(str(data["args"])[:300])
            if name == "Log.entryAdded" and data["entry"]["level"] == "error":
                self.errors.append(data["entry"]["text"])
            if name == "Network.responseReceived" and data["response"]["status"] >= 400:
                self.errors.append((data["response"]["url"], data["response"]["status"]))
            if name == "Network.loadingFailed" and not data.get("canceled"):
                self.errors.append(data["errorText"])

    def js(self, expression):
        reply = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        assert not self.errors, self.errors
        assert "exceptionDetails" not in reply, reply.get("exceptionDetails")
        return reply["result"].get("value")

    def ready(self, condition):
        try:
            wait_for(lambda: self.js(f"Boolean({condition})"))
        except TimeoutError as exc:
            raise AssertionError((condition, self.errors)) from exc

    def click(self, selector):
        self.js(f"document.querySelector({json.dumps(selector)}).click()")

    def select(self, selector, value, change=True):
        self.js(f"document.querySelector({json.dumps(selector)}).value={json.dumps(value)}")
        if change:
            self.js(f"document.querySelector({json.dumps(selector)}).dispatchEvent(new Event('change',{{bubbles:true}}))")

    def seek(self, frame):
        self.js(f"simSlider.value={frame - 1}; simSlider.dispatchEvent(new Event('input',{{bubbles:true}}))")
        self.ready(f"S.frameIdx === {frame - 1} && window.__opencamLiveIpwState?.frameIdx === S.frameIdx")

    def load(self, family):
        self.select("#partPreset", family, False)
        self.js("window.previous = S.projectId; window.oldListing = gcodeView.firstElementChild")
        self.click("#btnGenerate")
        self.ready("S.projectId && previous !== S.projectId && oldListing !== gcodeView.firstElementChild && +simSlider.max>1")

    def resize(self, width, height):
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
        self.js("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))")

    def layout(self, name):
        issues = self.js("""(() => {
          const problems = [];
          const selectors = [
            "body", ".workspace", ".ribbon-bar", ".topbar-row-modes", ".quick-utils", ".rib-btn", ".op-card",
            ".op-name", ".op-list", ".tree-node-val", ".tree-ops-bar", ".prop-grid", ".viewport-wrap",
            ".viewport-overlay-top", ".sim-bar", ".sim-controls", ".dro-grid", ".dro-grid > div", ".right-content",
            ".panel-header", ".tab-pane.active", ".sim-report", ".stat-card", ".face-inspector", ".face-actions",
            ".post-cfg-bar", ".pb-grid", ".pb-field", ".pb-actions", ".gcode-view", ".gc-code", ".gcode-meta",
            ".tool-preview-card", ".tool-fields", ".tool-row-head", ".tool-commands", ".tool-commands .btn",
            ".tp-legend", ".dev-legend", ".status-bar", ".status-item", ".form-row", ".datum-presets"
          ];
          for (const el of document.querySelectorAll(selectors.join(","))) {
            if (!el.clientWidth) continue;
            if (el.scrollWidth > el.clientWidth + 1) problems.push([el.id || el.className, el.scrollWidth-el.clientWidth]);
          }
          for (const el of document.querySelectorAll(".op-card")) {
            if (el.offsetHeight !== 27) problems.push("row height");
          }
          for (const el of document.querySelectorAll(".ribbon-bar,.topbar-row-modes,.sim-bar,.status-bar,.workspace,.dro-grid")) {
            if (el.scrollHeight > el.clientHeight+1) problems.push([el.className, "height"]);
          }
          const canvas = viewport3d.getBoundingClientRect();
          for (const el of document.querySelectorAll(".viewport-overlay-top,.viewcube-widget,.tp-legend,.dev-legend")) {
            if (!el.offsetWidth) continue;
            const r = el.getBoundingClientRect();
            if (r.left < canvas.left || r.right > canvas.right || r.bottom > canvas.bottom) problems.push(el.className);
          }
          if (canvas.width < 460 || canvas.height < 440) problems.push("canvas");
          if (engineStatus.textContent !== "v0.9.3") problems.push("version");
          if (document.querySelectorAll("[id]").length !== new Set([...document.querySelectorAll("[id]")].map(e=>e.id)).size)
            problems.push("duplicate id");
          return problems;
        })()""")
        print(name, self.js("[innerWidth,innerHeight,document.documentElement.dataset.theme,simStepLabel.textContent]"), issues)
        assert not issues, (name, issues)

    def matrix(self, name):
        for w, h in [(1280, 800), (1920, 1080), (1440, 900)]:
            self.resize(w, h)
            self.layout(name)

    def themes(self, name):
        self.matrix(name)
        self.click('[data-palette="dark"]')
        self.matrix(f"{name} dark")
        self.click('[data-palette="light"]')

    def capture(self, name, folder):
        self.ready("document.readyState === 'complete' && (!document.getElementById('toastBar') || !toastBar.offsetWidth)")
        self.js("document.fonts.ready.then(()=>true)")
        self.resize(1440, 900)
        if name != "gost_setup_sheet":
            self.layout(name)
        image = base64.b64decode(self.call("Page.captureScreenshot", format="png", fromSurface=True)["data"])
        assert image[16:24] == bytes.fromhex("000005a000000384") and len(image) > 40000
        (folder / f"studio_{name}.png").write_bytes(image)


def check_dual_turret(ui):
    # На копии встроенного штуцера проверяем независимую перемотку каналов.
    result = ui.js("""(async () => {
      const {state:s,apiJson} = await import('/static/js/state.js');
      const vp = await import('/static/js/viewport3d.js');
      const setup = structuredClone(s.project.setups[0]);
      const rough = s.project.tools.find(t=>t.category==='turning_rough');
      const drill = setup.operations.find(op=>op.kind==='lathe_drill');
      setup.operations = [{id:'pinch', name:'Pinch', kind:'multichannel_pinch_turn',
        tool_id:rough.id, params:{stock_radius:20, target_radius:14, z_end:-25, depth_of_cut:1.5}}, drill];
      const project = {...s.project, machine_key:'dual_turret_subspindle', postprocessor:'sinumerik', setups:[setup]};
      const imported = await apiJson('/api/projects/import', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(project)
      });
      const root = '/api/projects/'+imported.project_id;
      s.simPayload = await apiJson(root+'/simulation/'+setup.id);
      s.ganttPayload = await apiJson(root+'/multichannel/'+setup.id+'/gantt');
      s.project = project;
      vp.renderSceneGeometry();
      let scene = s.partMeshRef;
      while (scene.parent) scene = scene.parent;
      const tools = ['CH1','CH2'].map(name=>scene.getObjectByName(name));
      const timeline = s.ganttPayload.timeline_frames;
      const tl = timeline.filter(k=>!k.ch1_parked && !k.ch2_parked && k.ch1_op_id==='pinch' && k.ch2_op_id==='pinch');
      const axial = timeline.find(k=>k.ch1_op_id===drill.id && !k.ch1_parked);
      if (!tl.length) return 'empty timeline';
      const mid = tl[Math.floor(tl.length/2)];
      if (!axial) return 'missing drill';
      vp.updateDualTurretAtTime(mid.t);
      const secondTool = tools[1].children[0];
      vp.updateDualTurretAtTime(axial.t);
      if (tools[0].userData.toolNumber!==s.project.tools.find(t=>t.id===drill.tool_id).number ||
          !secondTool || tools[1].children[0]!==secondTool) return 'tool change';
      for (const k of [mid,tl[0],mid]) {
        vp.updateDualTurretAtTime(k.t);
        if (!tools.every(g=>g.visible && g.children.length && g.userData.toolNumber===rough.number)) {
          return tools.map(g=>[g.visible,g.children.length,g.userData.toolNumber]);
        }
        if (Math.abs(tools[0].position.x-k.ch1_x)>.01 || Math.abs(tools[1].position.x+k.ch2_x)>.01)
          return 'position';
      }
      return true;
    })()""")
    assert result is True, result


def exercise(ui, url, folder):
    ui.resize(1440, 900)
    ui.call("Page.navigate", url=url)
    ui.ready("document.querySelector('#opList .op-card') && +simSlider.max>1 && document.querySelector('#gcodeIsoBadge')")
    ui.js("import('/static/js/state.js').then(m=>{window.S=m.state})")
    assert ui.js("document.documentElement.dataset.theme") == "light"
    ui.click('[data-mode="model"]')
    if ui.js("machineSelect.value") != "baltsystem_nc210_lathe":
        ui.js("window.oldListing=gcodeView.firstElementChild")
        ui.select("#machineSelect", "baltsystem_nc210_lathe")
        ui.ready("S.project.machine_key==='baltsystem_nc210_lathe' && gcodeView.firstElementChild!==oldListing")
    fitting = ui.js("S.projectId")
    ui.click(".op-card:nth-child(4) .op-name")
    ui.click("#btnToggleRight")
    ui.seek(68)
    ui.matrix("turn")
    assert ui.js("""(() => {
      const row = document.querySelector(".op-card:nth-child(4)");
      const controls = row.querySelector(".op-controls");
      const clone = controls.querySelector(".op-clone-btn");
      clone.focus();
      const buttons = controls.getBoundingClientRect();
      const name = row.querySelector(".op-name").getBoundingClientRect();
      const ok = getComputedStyle(controls).opacity === "1" && name.right <= buttons.left
        && buttons.right <= row.getBoundingClientRect().right && row.offsetHeight === 27;
      clone.blur();
      return ok;
    })()""")
    ui.click(".op-card:nth-child(2) .op-name")
    ui.seek(18)
    ui.click("#btnToggleRight")
    ui.click("#btnFitView")
    ui.ready("panelRight.classList.contains('collapsed')")
    ui.capture("turnmill_pbr", folder)
    ui.click(".op-card:nth-child(4) .op-name")
    ui.seek(68)
    ui.click("#btnToggleRight")
    ui.click('[data-palette="dark"]')
    assert ui.js("localStorage.getItem('opencam.theme') === 'dark' && document.documentElement.dataset.theme === 'dark'")
    assert ui.js("S.frameIdx===67 && !ipwState.hidden")
    ui.matrix("turn dark")
    ui.click('[data-palette="light"]')
    assert ui.js("localStorage.getItem('opencam.theme') === 'light' && document.documentElement.dataset.theme === 'light'")
    ui.click("#btnToggleLegend")
    ui.load("multi_face_prism")
    ui.click(".op-card:nth-child(2) .op-name")
    ui.click('[data-mode="post"]')
    ui.click(".layers summary")
    ui.click("#chkGougeMap")
    ui.ready("devStats.innerText.includes('%') && deviationLegend.offsetWidth && devTolSelect.value==='0.01'")
    ui.click(".layers summary")
    ui.js("window.oldListing=gcodeView.firstElementChild")
    ui.click("#btnTogglePostBuilder")
    ui.ready("oldListing!==gcodeView.firstElementChild && gcodeIsoBadge.textContent==='ISO-6983: OK'")
    ui.seek(53)
    assert ui.js("document.querySelector('.active-line .gc-code').textContent.trim().length > 0 && S.gcodeText.includes('X24.074')")
    ui.seek(39)
    assert ui.js("""[...gcodeView.querySelectorAll('.gc-code')].map(line=>line.textContent).join('\\n')
      === S.gcodeText.trimEnd()""")
    assert ui.js("""['gc-word','gc-motion','gc-cycle','gc-axis','gc-feed','gc-mode','gc-comment'].every(
        cls=>gcodeView.querySelector('.'+cls)) && !gcodeView.querySelector('.gc-cycle + .gc-comment')""")
    assert ui.js("gcodeView.clientHeight >= 22*18 && !document.querySelector('.pb-advanced').open")
    ui.click(".pb-advanced summary")
    assert ui.js("pbHeader.offsetWidth && pbFooter.offsetWidth && gcodeView.clientHeight >= 16*18")
    ui.themes("post expanded")
    ui.click(".pb-advanced summary")
    ui.themes("post")
    ui.click("#btnFitView")
    ui.js("document.querySelector('.gc-line:nth-child(35)').scrollIntoView({block:'start'})")
    assert ui.js("""(() => {
      const active = gcodeView.querySelector('.active-line').getBoundingClientRect();
      const box = gcodeView.getBoundingClientRect();
      return active.top>=box.top && active.bottom<=box.bottom;
    })()""")
    assert ui.js("Number(document.querySelector('.active-line').dataset.ln)===S.simPayload.frames[S.frameIdx].gcode_line")
    ui.capture("5axis_ipw_deviation", folder)
    ui.click("#btnTogglePostBuilder")
    ui.click('[data-tab="setup"]')
    ui.themes("setup")
    assert ui.js("chkTplAdaptGeom.offsetWidth === 13")
    ui.click('[data-tab="sim"]')
    ui.themes("simulation")
    ui.click('[data-tab="opedit"]')
    ui.themes("editor")
    assert ui.js("edOpEnabled.offsetWidth === 13")
    ui.click('[data-tab="api"]')
    ui.themes("api")
    ui.click('[data-tab="setup"]')
    ui.js("window.__opencamPickFace(S.partMeshPayload.faces[0].face_id)")
    ui.ready("faceInspector.offsetWidth && document.querySelector('#btnBindGeomToOp') && document.querySelector('#btnFaceSetG54')")
    ui.themes("face")
    ui.js("window.__opencamPickEdge(S.partMeshPayload.edges[0].edge_id)")
    ui.ready("faceInspector.offsetWidth && document.querySelector('#btnSetEntryFromEdge')")
    ui.themes("edge")
    ui.click("#btnClearFace")
    ui.click("#chkGougeMap")
    ui.load("sculpted_mold")
    ui.click(".op-card:nth-child(3) .op-name")
    ui.click("#btnRibTools")
    ui.click('.tool-row[data-tidx="5"] .tool-row-head')
    ui.seek(1650)
    ui.ready("!ipwState.hidden && window.__opencamLiveIpwState.removedPercent>0 && toolPreviewSlot.innerText.includes('BT40')")
    assert ui.js("""['Ø42','Ø6.0','G=55','L=44.2','Σ 99'].every(s=>toolAssemblyPreview.textContent.includes(s))
        && toolAssemblyPreview.querySelectorAll('marker,pattern').length===2""")
    ui.matrix("tools")
    ui.click("#btnFitView")
    ui.capture("3d_mold_tooling", folder)
    ui.click('[data-palette="dark"]')
    ui.matrix("tools dark")
    ui.click("#btnToggleRight")
    ui.click("#btnToggleLegend")
    ui.click("#btnFitView")
    ui.capture("dark_cad_theme", folder)
    ui.call("Page.reload")
    ui.ready("document.querySelector('#gcodeIsoBadge') && +simSlider.max>1")
    assert ui.js("document.documentElement.dataset.theme") == "dark"
    check_dual_turret(ui)
    assert ui.js(r"""import('/static/js/gcode_sync.js').then(({renderGCodeListing}) => {
      const block = 'N30G00X-1.25Y+.8Z2. A0B90C180 F123 S2100 T2 M3 (G71 <img src=x>) G01 G02 G03 ; G83';
      const program = block + '\nCYCLE800(1,"TABLE",2) G83 G71';
      renderGCodeListing(program, 'sinumerik', {valid:true}, []);
      const rows = gcodeView.querySelectorAll('.gc-code');
      const n = (cls) => gcodeView.querySelectorAll('.gc-'+cls).length;
      return rows[0].textContent===block && rows[1].textContent===program.split('\n')[1]
        && !gcodeView.querySelector('img') && n('comment')===2 && n('motion')===4 && n('axis')===6
        && n('cycle')===3 && n('feed')===2 && n('mode')===2;
    })""")
    ui.call("Page.navigate", url=f"{url}api/projects/{fitting}/setup-sheet?format=html&lang=ru&paper=a4_landscape&currency=RUB&setup_id=setup_1")
    ui.ready("document.querySelector('.page .print-bar') && document.body.innerText.includes('v0.9.3')")
    assert ui.js("document.body.scrollHeight<=900 && ![...document.querySelectorAll('td,th,table')].some(e=>e.scrollWidth>e.clientWidth+1)")
    ui.capture("gost_setup_sheet", folder)
    ui.call("Emulation.setEmulatedMedia", media="print")
    assert ui.js("getComputedStyle(document.querySelector('.print-bar')).display==='none' && getComputedStyle(document.querySelector('.page')).display==='block'")


@pytest.mark.skipif(not os.environ.get("OPENCAM_TEST_CHROME"), reason="Задайте OPENCAM_TEST_CHROME для проверки WebGL")
def test_studio_chrome(tmp_path):
    from websockets.sync.client import connect

    chrome = Path(os.environ["OPENCAM_TEST_CHROME"]).resolve(strict=True)
    profile = tmp_path / "profile"
    folder = tmp_path / "images"
    folder.mkdir()
    print("PNG", folder)
    flags = [
        "--headless=new", "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1",
        "--no-default-browser-check", "--no-first-run", "--disable-extensions", "--disable-background-networking",
        "--disable-sync", "--disable-component-update", f"--user-data-dir={profile}",
        "--window-size=1440,900", "--force-device-scale-factor=1", "--lang=ru-RU", "about:blank",
    ]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        server = uvicorn.Server(uvicorn.Config(create_app(workspace_dir=tmp_path / "parts"), log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            wait_for(lambda: server.started)
            with (tmp_path / "chrome.log").open("w") as log, subprocess.Popen(
                [str(chrome), *flags], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as proc:
                try:
                    marker = profile / "DevToolsActivePort"
                    wait_for(lambda: marker.exists() and marker.stat().st_size > 8)
                    port = int(marker.read_text().splitlines()[0])
                    with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                        tab = next(t for t in json.load(response) if t["type"] == "page")
                    with connect(tab["webSocketDebuggerUrl"], max_size=32 * 1024**2) as ws:
                        check_hidden(proc.pid)
                        ui = Studio(ws)
                        try:
                            exercise(ui, url, folder)
                            check_hidden(proc.pid)
                            assert not ui.errors
                        finally:
                            ws.send(json.dumps({"id": ui.seq + 1, "method": "Browser.close"}))
                finally:
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        proc.wait(timeout=5)
                assert proc.returncode == 0
        finally:
            server.should_exit = True
            thread.join(timeout=8)
            assert not thread.is_alive()
