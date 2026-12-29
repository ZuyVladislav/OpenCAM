/**
 * OpenCAM Studio — Модульная точка входа и оркестратор интерфейса
 */

import { WasmStockSimulator } from "/static/wasm_sim.js";
import {
  buildGCodeQueryParams,
  buildPostBuilderDefinition,
  highlightActiveGCodeLine,
  initGCodeSync,
  isPostBuilderOpen,
  populatePostBuilderFromEntry,
  previewPostBuilderGCode,
  refreshGCode,
  renderGCodeListing,
} from "./gcode_sync.js";
import { UI_STRINGS, getLang, t, translateOpKind, translateOpName } from "./i18n.js";
import { HUD_ICONS, RIBBON_ICONS_24, getOperationIcon16 } from "./icons.js";
import { initPanels, matchesOpCategory, renderAFR, renderProjectTree, renderSimReport } from "./panels.js";
import {
  EXPERIMENTAL_MACHINES,
  apiJson,
  clearHistory,
  cloneProjectSnapshot,
  popUndoSnapshot,
  pushUndoSnapshot,
  state,
} from "./state.js";
import {
  clearSelectionUI,
  fitCameraToScene,
  highlightCollisionPoint,
  initViewport,
  jumpToGanttTime,
  renderSceneGeometry,
  refreshViewportTheme,
  setCameraPreset,
  setLayerVisibility,
  setMachineWorldMode,
  setPathSubLayerVisibility,
  updateDualTurretAtTime,
  updatePlaybackFrame,
} from "./viewport3d.js";

const themeButtons = document.querySelectorAll("[data-palette]");
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeButtons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.palette === theme)));
  refreshViewportTheme();
}
applyTheme(document.documentElement.dataset.theme || "light");
themeButtons.forEach((button) => button.addEventListener("click", () => {
  const theme = button.dataset.palette;
  applyTheme(theme);
  try { localStorage.setItem("opencam.theme", theme); } catch { /* Только на текущий сеанс. */ }
}));

window.addEventListener("opencam:inspect-geometry", () => {
  if (viewport.classList.contains("maximized")) setMaximized(false);
  setLeftCollapsed(false);
  document.getElementById("faceInspector").scrollIntoView({ block: "nearest" });
});

// Монтирование единого набора векторных CAD SVG-иконок 24px в командную ленту
function mountRibbonIcons() {
  document.querySelectorAll("[data-rib-icon]").forEach((el) => {
    const key = el.dataset.ribIcon;
    if (RIBBON_ICONS_24[key]) {
      el.innerHTML = RIBBON_ICONS_24[key];
    }
  });
}
mountRibbonIcons();
document.querySelectorAll("[data-hud]").forEach((el) => {
  el.insertAdjacentHTML("afterbegin", HUD_ICONS[el.dataset.hud]);
});

const layers = document.querySelector(".layers");
const maximize = document.getElementById("btnMaxViewport");
const viewport = document.getElementById("viewportWrap");

function updateHudLabels(lang) {
  const labels = lang === "en"
    ? { iso: "Isometric", side: "Side", front: "Front", top: "Top", fit: "Fit model",
        maximize: "Maximize viewport", restore: "Restore layout (Esc)", layers: "Layers", legend: "Toolpath legend" }
    : { iso: "Изометрия", side: "Вид сбоку", front: "Вид спереди", top: "Вид сверху", fit: "Вписать модель",
        maximize: "Развернуть 3D-вид", restore: "Восстановить панели (Esc)", layers: "Слои", legend: "Легенда траекторий" };
  document.querySelectorAll("[data-hud]").forEach((el) => {
    el.title = labels[el.dataset.hud];
    el.setAttribute("aria-label", el.title);
  });
}

function setMaximized(active) {
  viewport.classList.toggle("maximized", active);
  maximize.dataset.hud = active ? "restore" : "maximize";
  maximize.innerHTML = HUD_ICONS[maximize.dataset.hud];
  maximize.setAttribute("aria-pressed", String(active));
  updateHudLabels(getLang());
  for (const el of document.querySelectorAll(".topbar, .panel, .splitter, .status-bar")) el.inert = active;
  notifyViewportResize();
}

maximize.addEventListener("click", () => setMaximized(!viewport.classList.contains("maximized")));
for (const event of ["pointerdown", "focusin"]) {
  document.addEventListener(event, (ev) => {
    if (layers.open && !layers.contains(ev.target)) layers.open = false;
  });
}
document.addEventListener("keydown", (ev) => {
  if (ev.key !== "Escape") return;
  if (layers.open) {
    layers.open = false;
    layers.querySelector("summary").focus();
  } else if (viewport.classList.contains("maximized")) {
    setMaximized(false);
    maximize.focus();
  }
});

let toastTimer = null;
function showToast(msg, isError = false) {
  const el = document.getElementById("toastBar");
  if (!el) return;
  el.textContent = String(msg);
  el.className = `toast-bar ${isError ? "toast-err" : "toast-ok"}`;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.style.display = "none"; }, isError ? 5000 : 2600);
}

async function runSafe(fn) {
  try {
    return await fn();
  } catch (err) {
    console.error("OpenCAM Studio error:", err);
    showToast(err?.message || String(err), true);
    return null;
  }
}

window.addEventListener("opencam:error", (e) => showToast(e.detail, true));
window.addEventListener("opencam:toast", (e) => showToast(e.detail, false));

let activeIssueIdx = -1;
let _historyBusy = false;
let _lastTpSummary = null;

function updateUndoRedoButtons() {
  const btnUndo = document.getElementById("btnUndo");
  const btnRedo = document.getElementById("btnRedo");
  if (btnUndo) {
    btnUndo.disabled = _historyBusy || state.undoStack.length === 0;
    const top = state.undoStack[state.undoStack.length - 1];
    btnUndo.title = top ? `${t("undo_label")}: ${top.label} (Ctrl+Z)` : `${t("undo_label")} (Ctrl+Z)`;
  }
  if (btnRedo) {
    btnRedo.disabled = _historyBusy || state.redoStack.length === 0;
    const top = state.redoStack[state.redoStack.length - 1];
    btnRedo.title = top ? `${t("redo_label")}: ${top.label} (Ctrl+Y)` : `${t("redo_label")} (Ctrl+Y)`;
  }
}

function recordUndoPoint(label) {
  if (!state.project) return;
  pushUndoSnapshot(label);
  updateUndoRedoButtons();
}

function rollbackUndoPoint(restoreProject = false) {
  popUndoSnapshot(restoreProject);
  updateUndoRedoButtons();
}

async function applyHistorySnapshot(snap, direction) {
  if (!snap || !state.projectId) return;
  _historyBusy = true;
  updateUndoRedoButtons();
  try {
    const updated = await apiJson(`/api/projects/${state.projectId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(snap.project),
    });
    state.project = updated.project;
    state.selectedOpId = snap.selectedOpId ?? null;
    const targetSetup = snap.activeSetupId || state.activeSetupId;
    await selectSetup(targetSetup);
    showToast(`${direction}: ${snap.label}`);
  } finally {
    _historyBusy = false;
    updateUndoRedoButtons();
  }
}

async function performUndo() {
  if (_historyBusy || !state.undoStack.length || !state.projectId || !state.project) return;
  const snap = state.undoStack.pop();
  const currentSnap = {
    label: snap.label,
    activeSetupId: state.activeSetupId,
    selectedOpId: state.selectedOpId,
    project: cloneProjectSnapshot(state.project),
  };
  state.redoStack.push(currentSnap);
  try {
    await applyHistorySnapshot(snap, t("undone_toast"));
  } catch (err) {
    state.redoStack.pop();
    state.undoStack.push(snap);
    updateUndoRedoButtons();
    throw err;
  }
}

async function performRedo() {
  if (_historyBusy || !state.redoStack.length || !state.projectId || !state.project) return;
  const snap = state.redoStack.pop();
  const currentSnap = {
    label: snap.label,
    activeSetupId: state.activeSetupId,
    selectedOpId: state.selectedOpId,
    project: cloneProjectSnapshot(state.project),
  };
  state.undoStack.push(currentSnap);
  try {
    await applyHistorySnapshot(snap, t("redone_toast"));
  } catch (err) {
    state.undoStack.pop();
    state.redoStack.push(snap);
    updateUndoRedoButtons();
    throw err;
  }
}

function setActiveIssueHighlight(idx) {
  document.querySelectorAll(".issue-card").forEach((el) => {
    el.classList.toggle("active-issue", Number(el.dataset.issueIdx) === idx);
  });
  document.querySelectorAll(".sim-collision-marker").forEach((el) => {
    el.classList.toggle("active-issue", Number(el.dataset.issueIdx) === idx);
  });
}

function jumpToCollision(issue, idx = -1) {
  if (!issue) return;
  state.playing = false;
  const playBtn = document.getElementById("btnPlay");
  if (playBtn) {
    playBtn.textContent = t("btn_play");
    playBtn.classList.remove("is-playing");
  }
  activeIssueIdx = idx;
  const frameIdx = Number(issue.frame_index ?? issue.block_index ?? 0);
  updatePlaybackFrame(frameIdx);
  highlightCollisionPoint(issue, true);
  setActiveIssueHighlight(idx);
  const frameWord = getLang() === "en" ? "frame" : "кадр";
  showToast(`${issue.code} (${frameWord} ${frameIdx + 1}): ${issue.message}`, true);
}

function stepCollisionIssue(delta) {
  const issues = state.simPayload?.collisions || [];
  if (!issues.length) return;
  const next = activeIssueIdx < 0 ? 0 : (activeIssueIdx + delta + issues.length) % issues.length;
  jumpToCollision(issues[next], next);
}

const DEFAULT_POST_CONFIG = {
  arc_format: "R",
  retract_mode: "G28",
  use_line_numbers: false,
  hsm_smoothing_enabled: true,
};

function syncPostConfigControls(postKey) {
  const entry = (state.postprocessors || []).find((p) => p.key === postKey);
  const cfg = { ...DEFAULT_POST_CONFIG, ...(entry?.effective_config || {}) };
  const arcEl = document.getElementById("cfgArcFmt");
  const retEl = document.getElementById("cfgRetract");
  const lnEl = document.getElementById("cfgLineNums");
  const hsmEl = document.getElementById("cfgHsmSmooth");
  if (arcEl && cfg.arc_format) arcEl.value = cfg.arc_format;
  if (retEl && cfg.retract_mode) retEl.value = cfg.retract_mode;
  if (lnEl && typeof cfg.use_line_numbers === "boolean") lnEl.checked = cfg.use_line_numbers;
  if (hsmEl && typeof cfg.hsm_smoothing_enabled === "boolean") hsmEl.checked = cfg.hsm_smoothing_enabled;
  if (entry) populatePostBuilderFromEntry(entry);
}

const _POST_LABELS_RU = {
  haas: "HAAS NGC",
  fanuc: "Fanuc 0i/30i",
  sinumerik: "Sinumerik 840D sl",
  baltsystem: "Балт-Систем NC-210",
  heidenhain: "Heidenhain TNC 640",
  mazak: "Mazak SmoothX",
  okuma: "Okuma OSP-P300",
  brother: "Brother Speedio",
  syntec: "Syntec 22TA/MA",
};

function renderPostprocessorOptions(selectedKey = null) {
  const sel = document.getElementById("postSelect");
  if (!sel || !state.postprocessors?.length) return;
  const prev = selectedKey || sel.value;
  const isRu = getLang() !== "en";
  sel.innerHTML = state.postprocessors
    .map((p) => {
      const tag = p.declarative ? "[YAML] " : "";
      const lbl = isRu && !p.declarative ? (_POST_LABELS_RU[p.key] || p.name) : p.name;
      return `<option value="${_escapeHtml(p.key)}" title="${_escapeHtml(p.extension)}">${_escapeHtml(tag + lbl)}</option>`;
    })
    .join("");
  if (state.postprocessors.some((p) => p.key === prev)) {
    sel.value = prev;
  }
}

async function refreshPostprocessorSelect(selectedKey = null) {
  const sel = document.getElementById("postSelect");
  if (!sel) return;
  const prev = selectedKey || sel.value;
  const list = await apiJson("/api/postprocessors");
  state.postprocessors = list;
  renderPostprocessorOptions(prev);
  syncPostConfigControls(sel.value);
}

function updateMaturityBadge() {
  const mk = document.getElementById("machineSelect").value;
  const badge = document.getElementById("maturityBadge");
  if (!badge) return;
  if (EXPERIMENTAL_MACHINES.has(mk)) {
    badge.textContent = t("exp_badge");
    badge.className = "machine-state experimental";
  } else {
    badge.textContent = t("prod_badge");
    badge.className = "machine-state";
  }
}

async function refreshEconomics(
  batchSize = state.econBatchSize,
  machineRate = state.econMachineRate,
  currency = state.econCurrency
) {
  if (!state.projectId) {
    state.economicsPayload = null;
    return;
  }
  state.econBatchSize = batchSize;
  state.econMachineRate = machineRate;
  state.econCurrency = String(currency || "RUB").toUpperCase();
  try {
    state.economicsPayload = await apiJson(
      `/api/projects/${state.projectId}/economics?batch_size=${encodeURIComponent(state.econBatchSize)}&machine_hourly_rate=${encodeURIComponent(state.econMachineRate)}&currency=${encodeURIComponent(state.econCurrency)}`
    );
  } catch {
    state.economicsPayload = null;
  }
  renderSimReport();
}

async function selectSetup(setupId) {
  state.activeSetupId = setupId;
  activeIssueIdx = -1;
  const tpSummary = await apiJson(`/api/projects/${state.projectId}/calculate`, { method: "POST" });
  _lastTpSummary = tpSummary;
  const activeTp = tpSummary?.setups?.find((s) => s.setup_id === setupId);
  state.feedOptStats = activeTp?.feed_optimization || null;
  const chkFeed = document.getElementById("chkFeedOpt");
  if (chkFeed && state.project?.feed_optimization) {
    chkFeed.checked = Boolean(state.project.feed_optimization.enabled);
  }
  const activeSetupObj = state.project?.setups?.find((s) => s.id === setupId);
  const propWcs = document.getElementById("propWcsSelect");
  if (propWcs && activeSetupObj?.wcs?.code) {
    propWcs.value = activeSetupObj.wcs.code;
  }
  renderProjectTree(tpSummary);
  state.simPayload = await apiJson(`/api/projects/${state.projectId}/simulation/${setupId}`);
  state.ganttPayload = state.simPayload?.multichannel_gantt || null;
  const activeMach = (state.machines || []).find((m) => m.key === state.project?.machine_key);
  if (!state.ganttPayload && (activeMach?.channels >= 2 || state.project?.machine_key === "dual_turret_subspindle")) {
    try {
      state.ganttPayload = await apiJson(
        `/api/projects/${state.projectId}/multichannel/${encodeURIComponent(setupId)}/gantt`
      );
    } catch {
      state.ganttPayload = null;
    }
  }
  try {
    state.economicsPayload = await apiJson(
      `/api/projects/${state.projectId}/economics?batch_size=${encodeURIComponent(state.econBatchSize)}&machine_hourly_rate=${encodeURIComponent(state.econMachineRate)}&currency=${encodeURIComponent(state.econCurrency)}`
    );
  } catch {
    state.economicsPayload = null;
  }
  renderSceneGeometry();
  renderSimReport();
  if (state.ganttPayload?.is_multichannel && state.ganttPayload?.timeline_frames?.length) {
    updateDualTurretAtTime(0);
  }
  await refreshGCode();
}

async function saveProjectEditsAndRecalc() {
  if (!state.projectId || !state.project) return;
  const updated = await apiJson(`/api/projects/${state.projectId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(state.project),
  });
  state.project = updated.project;
  await selectSetup(state.activeSetupId);
}

async function recalculateSingleOperation(opId, updatedOp = null) {
  if (!state.projectId || !state.activeSetupId || !opId) return;
  const opts = { method: "POST" };
  if (updatedOp !== null) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(updatedOp);
  }
  const url = `/api/projects/${state.projectId}/setups/${encodeURIComponent(state.activeSetupId)}/operations/${encodeURIComponent(opId)}/recalculate`;
  const res = await apiJson(url, opts);
  state.project = res.project;
  _lastTpSummary = res;
  renderProjectTree(res);
  const dro = document.getElementById("droCollision");
  if (dro) {
    dro.textContent = t("dro_stale");
    dro.classList.remove("error");
    dro.classList.add("stale");
  }
  await refreshGCode();
  showToast(`${t("recalc_op_toast")} за ${res.recalc_ms} мс (${t("reused_ops")}: ${res.reused_count})`);
  return res;
}

async function planAndCalculate(preserveSetupPrefs = false, forceAutoMachine = false) {
  if (!state.partId) return;
  updateMaturityBadge();
  const prevWcs = preserveSetupPrefs ? state.project?.setups?.[0]?.wcs?.code : null;
  const prevMat = preserveSetupPrefs ? state.project?.setups?.[0]?.stock?.material : null;
  const machineKey = forceAutoMachine ? "auto" : document.getElementById("machineSelect").value;
  const postKey = forceAutoMachine ? null : document.getElementById("postSelect").value;
  const plan = await apiJson("/api/projects/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      part_id: state.partId,
      machine_key: machineKey,
      ...(postKey ? { postprocessor: postKey } : {}),
      hex_bar_stock: document.getElementById("chkHexBar").checked,
      engraving_text: document.getElementById("engraveInput").value || "OC-2026",
      use_g71: document.getElementById("chkG71").checked,
      use_g76: document.getElementById("chkG76").checked,
      use_tnrc: document.getElementById("chkTnrc").checked,
      optimize_feedrates: Boolean(document.getElementById("chkFeedOpt")?.checked),
    }),
  });
  state.projectId = plan.project_id;
  state.project = plan.project;
  const machSel = document.getElementById("machineSelect");
  if (machSel && plan.project?.machine_key && [...machSel.options].some((o) => o.value === plan.project.machine_key)) {
    const machChanged = machSel.value !== plan.project.machine_key;
    machSel.value = plan.project.machine_key;
    updateMaturityBadge();
    if (forceAutoMachine && machChanged) {
      const mInfo = (state.machines || []).find((m) => m.key === plan.project.machine_key);
      const defPost = plan.project.postprocessor || mInfo?.default_postprocessor || plan.project.default_postprocessor;
      const postSel = document.getElementById("postSelect");
      if (postSel && defPost && [...postSel.options].some((o) => o.value === defPost)) {
        postSel.value = defPost;
        syncPostConfigControls(defPost);
      }
    }
  }
  state.selectedOpId = null;
  state.opCategoryFilter = null;
  document.querySelectorAll(".rib-cat-btn").forEach((b) => b.classList.remove("active"));
  state.nestingResult = null;
  state.activeSetupId = plan.project.setups[0]?.id || "setup_1";
  clearHistory();
  updateUndoRedoButtons();

  if (preserveSetupPrefs && (prevWcs || prevMat) && state.activeSetupId) {
    const upd = await apiJson(`/api/projects/${state.projectId}/setups/${state.activeSetupId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        wcs_code: prevWcs || undefined,
        material: prevMat || undefined,
      }),
    });
    state.project = upd.project;
  }
  await selectSetup(state.activeSetupId);
}

async function loadPresetPart() {
  const presetSel = document.getElementById("partPreset");
  const family = presetSel.value;
  if (family === "__uploaded__") return;
  const upOpt = presetSel.querySelector('option[value="__uploaded__"]');
  if (upOpt) upOpt.remove();
  if (family === "pocket_plate" || family === "sculpted_mold") {
    document.getElementById("machineSelect").value = "haas_vf2_mill";
    document.getElementById("postSelect").value = family === "sculpted_mold" ? "sinumerik" : "fanuc";
  } else if (family === "multi_face_prism") {
    document.getElementById("machineSelect").value = "dmu50_5axis";
    document.getElementById("postSelect").value = "sinumerik";
  } else if (family === "impeller_cone") {
    document.getElementById("machineSelect").value = "okuma_mu5000v_5axis";
    document.getElementById("postSelect").value = "okuma";
  } else if (
    !["haas_sl30", "16a20f3_baltsystem", "mazak_integrex_i200", "okuma_multus_u3000", "dual_turret_subspindle"].includes(
      document.getElementById("machineSelect").value
    )
  ) {
    document.getElementById("machineSelect").value = "haas_sl30";
    document.getElementById("postSelect").value = "haas";
  }
  syncPostConfigControls(document.getElementById("postSelect").value);
  const res = await apiJson("/api/parts/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ family }),
  });
  state.partId = res.part_id;
  state.analysis = res.analysis;
  state.partMeshPayload = await apiJson(`/api/parts/${res.part_id}/mesh`);
  renderAFR();
  await planAndCalculate();
}

window.__opencamLoadCadPartIntoCam = async (camRes) => {
  if (!camRes || !camRes.part_id) return;
  state.partId = camRes.part_id;
  state.analysis = camRes.analysis;
  state.partMeshPayload = await apiJson(`/api/parts/${camRes.part_id}/mesh`);
  renderAFR();
  await planAndCalculate(false, true);
};

// ---- Подключение командной ленты (24px CAD SVG + выпадающее меню операций) ----
function hideRibbonOpMenu() {
  const menu = document.getElementById("ribbonOpMenu");
  if (menu) menu.style.display = "none";
}

function showRibbonOpMenu(anchorBtn, cat, matchedOps) {
  const menu = document.getElementById("ribbonOpMenu");
  if (!menu || !anchorBtn || !matchedOps.length) {
    hideRibbonOpMenu();
    return;
  }
  const isRu = getLang() !== "en";
  const catHeaders = {
    turning: isRu ? "Токарные переходы установа" : "Turning operations",
    milling: isRu ? "Фрезерные и 5-осевые переходы" : "Milling & 5-axis operations",
    drilling: isRu ? "Осевые и сверлильные переходы" : "Drilling & boring operations",
    edm: isRu ? "Переходы электроэрозии" : "Wire EDM operations",
  };
  const tools = state.project?.tools || [];
  const itemsHtml = matchedOps
    .map((op) => {
      const tool = tools.find((tl) => tl.id === op.tool_id);
      const tnum = tool ? `T${String(tool.number).padStart(2, "0")}` : "T01";
      const activeCls = state.selectedOpId === op.id ? "active" : "";
      const title = _escapeHtml(translateOpName(op.name));
      const sub = _escapeHtml(translateOpKind(op.kind));
      return `
        <button type="button" class="rib-menu-item ${activeCls}" role="menuitem" data-menu-op-id="${_escapeHtml(op.id)}">
          <span class="rib-menu-ico">${getOperationIcon16(op.kind)}</span>
          <span class="rib-menu-body">
            <span class="rib-menu-name">${title}</span>
            <span class="rib-menu-sub">${sub}</span>
          </span>
          <span class="rib-menu-tag mono">${tnum}</span>
        </button>`;
    })
    .join("");
  const resetLabel = isRu ? "Показать все операции дерева" : "Show all tree operations";
  menu.innerHTML = `
    <div class="rib-menu-head">${_escapeHtml(catHeaders[cat] || "")}</div>
    <div class="rib-menu-list">${itemsHtml}</div>
    <div class="rib-menu-foot">
      <button type="button" class="rib-menu-clear" data-clear-cat="1">${_escapeHtml(resetLabel)}</button>
    </div>
  `;
  const rect = anchorBtn.getBoundingClientRect();
  const leftPx = Math.max(8, Math.min(window.innerWidth - 280, Math.round(rect.left)));
  menu.style.left = `${leftPx}px`;
  menu.style.top = `${Math.round(rect.bottom + 4)}px`;
  menu.style.display = "block";

  menu.querySelectorAll("[data-menu-op-id]").forEach((item) => {
    item.addEventListener("click", () => {
      state.selectedOpId = item.dataset.menuOpId;
      setLeftCollapsed(false);
      if (_lastTpSummary) renderProjectTree(_lastTpSummary);
      openRightTab("opedit");
      hideRibbonOpMenu();
    });
  });
  menu.querySelector("[data-clear-cat]")?.addEventListener("click", () => {
    state.opCategoryFilter = null;
    document.querySelectorAll(".rib-cat-btn").forEach((b) => b.classList.remove("active"));
    if (_lastTpSummary) renderProjectTree(_lastTpSummary);
    hideRibbonOpMenu();
  });
}

document.addEventListener("pointerdown", (ev) => {
  const menu = document.getElementById("ribbonOpMenu");
  if (!menu || menu.style.display === "none") return;
  if (menu.contains(ev.target) || ev.target.closest?.(".rib-cat-btn")) return;
  hideRibbonOpMenu();
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") hideRibbonOpMenu();
});

document.querySelectorAll(".rib-cat-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const cat = btn.dataset.opCat;
    const isRu = getLang() !== "en";
    if (state.opCategoryFilter === cat) {
      state.opCategoryFilter = null;
      btn.classList.remove("active");
      hideRibbonOpMenu();
      if (_lastTpSummary) renderProjectTree(_lastTpSummary);
      return;
    }
    const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
    const ops = setup?.operations || [];
    const matched = ops.filter((o) => matchesOpCategory(o.kind, cat));
    if (!matched.length) {
      hideRibbonOpMenu();
      const catNames = {
        turning: isRu ? "токарных операций" : "turning operations",
        milling: isRu ? "фрезерных 2.5D/3D/5-осевых операций" : "milling operations",
        drilling: isRu ? "операций сверления" : "drilling operations",
        edm: isRu ? "операций проволочной электроэрозии" : "Wire EDM operations",
      };
      showToast(
        isRu
          ? `В текущем установе нет ${catNames[cat] || "подходящих операций"}`
          : `No ${catNames[cat] || "matching operations"} in active setup`
      );
      return;
    }
    state.opCategoryFilter = cat;
    document.querySelectorAll(".rib-cat-btn").forEach((b) => b.classList.toggle("active", b === btn));
    state.selectedOpId = matched[0].id;
    setLeftCollapsed(false);
    if (_lastTpSummary) renderProjectTree(_lastTpSummary);
    openRightTab("opedit");
    showRibbonOpMenu(btn, cat, matched);
  });
});

document.getElementById("btnRibSetup")?.addEventListener("click", () => {
  document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === "tech"));
  openRightTab("setup");
});
document.getElementById("btnRibTools")?.addEventListener("click", () => {
  document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === "tech"));
  openRightTab("tools");
});
document.getElementById("btnRibPost")?.addEventListener("click", () => {
  document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === "post"));
  openRightTab("gcode");
});
document.getElementById("btnRibSim")?.addEventListener("click", () => {
  document.querySelectorAll(".mode-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === "sim"));
  openRightTab("sim");
  if (!state.playing && state.simPayload?.frames?.length) {
    state.playing = true;
    const playBtn = document.getElementById("btnPlay");
    if (playBtn) {
      playBtn.textContent = t("btn_pause");
      playBtn.classList.add("is-playing");
    }
  }
});
document.getElementById("btnRibCollisions")?.addEventListener("click", () => {
  openRightTab("sim");
  const issues = state.simPayload?.collisions || [];
  if (issues.length) {
    jumpToCollision(issues[0], 0);
  } else {
    showToast(getLang() === "en" ? "0 collisions verified" : "Проверка завершена: столкновений не обнаружено (0)");
  }
});

// ---- Основные элементы управления ----
document.getElementById("btnGenerate").addEventListener("click", () => runSafe(loadPresetPart));
document.getElementById("btnRecalc").addEventListener("click", () => runSafe(() => planAndCalculate(true)));

// Мгновенный пересчёт траектории при правке параметров в RU Property Grid (UX-2)
["chkHexBar", "chkG71", "chkG76", "chkTnrc"].forEach((id) => {
  document.getElementById(id)?.addEventListener("change", () => {
    if (!state.partId) return;
    runSafe(async () => {
      recordUndoPoint(`Правка ${id}`);
      await planAndCalculate(true);
      showToast(getLang() === "en" ? "Toolpath recalculated" : "Траектория пересчитана");
    });
  });
});
document.getElementById("engraveInput")?.addEventListener("change", () => {
  if (!state.partId) return;
  runSafe(async () => {
    recordUndoPoint("Текст гравировки");
    await planAndCalculate(true);
    showToast(getLang() === "en" ? "Engraving updated" : "Гравировка обновлена");
  });
});
document.getElementById("propWcsSelect")?.addEventListener("change", (e) => {
  if (!state.projectId || !state.activeSetupId) return;
  const wcs = String(e.target.value || "G54");
  runSafe(async () => {
    recordUndoPoint(`СК ${wcs}`);
    const res = await apiJson(`/api/projects/${state.projectId}/setups/${state.activeSetupId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ wcs_code: wcs }),
    });
    state.project = res.project;
    await selectSetup(state.activeSetupId);
    showToast(getLang() === "en" ? `Active WCS set to ${wcs}` : `Установлена рабочая СК: ${wcs}`);
  });
});
document.getElementById("chkFeedOpt")?.addEventListener("change", (e) => {
  if (!state.projectId || !state.project) return;
  const enabled = Boolean(e.target.checked);
  const isRu = getLang() !== "en";
  runSafe(async () => {
    recordUndoPoint(enabled ? (isRu ? "Включить оптимизацию подач" : "Enable Feed Optimization") : (isRu ? "Отключить оптимизацию подач" : "Disable Feed Optimization"));
    const cfg = { ...(state.project.feed_optimization || {}), enabled };
    const upd = await apiJson(`/api/projects/${state.projectId}/feed-optimization`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    });
    state.project = upd.project;
    await selectSetup(state.activeSetupId);
    showToast(
      enabled
        ? (isRu ? "Оптимизация подач включена (углы и дуги)" : "Feedrate optimization enabled")
        : (isRu ? "Оптимизация подач отключена" : "Feedrate optimization disabled")
    );
  });
});
document.getElementById("btnUndo")?.addEventListener("click", () => runSafe(performUndo));
document.getElementById("btnRedo")?.addEventListener("click", () => runSafe(performRedo));
window.addEventListener("keydown", (e) => {
  if (!(e.ctrlKey || e.metaKey)) return;
  const tag = (document.activeElement?.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || document.activeElement?.isContentEditable) return;
  const k = e.key.toLowerCase();
  if (k === "z" && !e.shiftKey) {
    e.preventDefault();
    runSafe(performUndo);
  } else if (k === "y" || (k === "z" && e.shiftKey)) {
    e.preventDefault();
    runSafe(performRedo);
  }
});
document.getElementById("postSelect").addEventListener("change", (e) => {
  syncPostConfigControls(e.target.value);
  runSafe(refreshGCode);
});
document.getElementById("cfgArcFmt")?.addEventListener("change", () => runSafe(refreshGCode));
document.getElementById("cfgRetract")?.addEventListener("change", () => runSafe(refreshGCode));
document.getElementById("cfgLineNums")?.addEventListener("change", () => runSafe(refreshGCode));
document.getElementById("cfgHsmSmooth")?.addEventListener("change", () => runSafe(refreshGCode));
document.getElementById("postDefUpload")?.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  await runSafe(async () => {
    const content = await file.text();
    const res = await apiJson("/api/postprocessors/definitions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content, format: "auto" }),
    });
    const key = res.definition.key;
    await refreshPostprocessorSelect(key);
    populatePostBuilderFromEntry({ ...res.definition, declarative: true });
    await refreshGCode();
    showToast(`Загружен постпроцессор «${res.definition.name}» (${key})`);
  });
  e.target.value = "";
});

// ---- Конструктор постпроцессоров в Studio UI v4 ----
let _pbDebounceTimer = null;
function schedulePostBuilderPreview() {
  if (!isPostBuilderOpen() || !state.projectId) return;
  if (_pbDebounceTimer) clearTimeout(_pbDebounceTimer);
  _pbDebounceTimer = setTimeout(() => {
    runSafe(previewPostBuilderGCode);
  }, 200);
}

function serializePostDefYaml(defn) {
  const esc = (v) => {
    if (typeof v === "boolean" || typeof v === "number") return String(v);
    const s = String(v ?? "");
    if (!s || /[:#{}\[\]"'\n\r]|^\s|\s$/.test(s) || /^(true|false|null|yes|no|on|off)$/i.test(s)) {
      return JSON.stringify(s);
    }
    return s;
  };
  const lines = [
    `key: ${esc(defn.key)}`,
    `name: ${esc(defn.name)}`,
    `base_dialect: ${esc(defn.base_dialect)}`,
    "config:",
  ];
  for (const [k, v] of Object.entries(defn.config || {})) {
    if (Array.isArray(v)) {
      if (!v.length) {
        lines.push(`  ${k}: []`);
      } else {
        lines.push(`  ${k}:`);
        for (const item of v) lines.push(`    - ${esc(item)}`);
      }
    } else {
      lines.push(`  ${k}: ${esc(v)}`);
    }
  }
  return lines.join("\n") + "\n";
}

function triggerTextDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

document.getElementById("btnTogglePostBuilder")?.addEventListener("click", () => {
  const box = document.getElementById("postBuilderBox");
  const btn = document.getElementById("btnTogglePostBuilder");
  if (!box) return;
  const willOpen = box.style.display === "none";
  box.style.display = willOpen ? "flex" : "none";
  btn?.classList.toggle("active", willOpen);
  btn?.setAttribute("aria-expanded", String(willOpen));
  if (willOpen) {
    const curKey = document.getElementById("postSelect")?.value;
    const entry = (state.postprocessors || []).find((p) => p.key === curKey);
    if (entry) populatePostBuilderFromEntry(entry);
    runSafe(previewPostBuilderGCode);
  } else {
    runSafe(refreshGCode);
  }
});

[
  "pbDialect",
  "pbToolChange",
  "pbCoolantOn",
  "pbCoolantOff",
  "pbLineStep",
  "pbDecimalPoint",
  "pbEmitM01",
  "pbHeader",
  "pbFooter",
].forEach((id) => {
  const el = document.getElementById(id);
  if (!el) return;
  el.addEventListener("change", schedulePostBuilderPreview);
  if (el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
    el.addEventListener("input", schedulePostBuilderPreview);
  }
});

document.getElementById("btnPbSave")?.addEventListener("click", () => {
  runSafe(async () => {
    const defn = buildPostBuilderDefinition();
    const res = await apiJson("/api/postprocessors/definitions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ definition: defn }),
    });
    const savedKey = res.definition.key;
    await refreshPostprocessorSelect(savedKey);
    populatePostBuilderFromEntry({ ...res.definition, declarative: true });
    await previewPostBuilderGCode();
    showToast(`Профиль постпроцессора «${res.definition.name}» сохранён (${savedKey})`);
  });
});

document.getElementById("btnPbExportYaml")?.addEventListener("click", () => {
  const defn = buildPostBuilderDefinition();
  triggerTextDownload(`${defn.key}.yaml`, serializePostDefYaml(defn), "text/yaml;charset=utf-8");
  showToast(`Экспортирован профиль ${defn.key}.yaml`);
});

document.getElementById("btnPbExportJson")?.addEventListener("click", () => {
  const defn = buildPostBuilderDefinition();
  triggerTextDownload(`${defn.key}.json`, JSON.stringify(defn, null, 2) + "\n", "application/json;charset=utf-8");
  showToast(`Экспортирован профиль ${defn.key}.json`);
});

document.getElementById("btnPbReset")?.addEventListener("click", () => {
  const curKey = document.getElementById("postSelect")?.value;
  syncPostConfigControls(curKey);
  runSafe(previewPostBuilderGCode);
  showToast("Параметры конструктора сброшены к профилю стойки");
});

document.getElementById("machineSelect").addEventListener("change", (e) => {
  const mk = e.target.value;
  const postSel = document.getElementById("postSelect");
  if (mk === "dmu50_5axis" || mk === "sinumerik_840d_turnmill" || mk === "dual_turret_subspindle") {
    postSel.value = "sinumerik";
  } else if (mk === "heidenhain_tnc640_5axis") {
    postSel.value = "heidenhain";
  } else if (mk === "mazak_integrex_i200") {
    postSel.value = "mazak";
  } else if (mk === "okuma_multus_u3000" || mk === "okuma_mu5000v_5axis" || mk === "okuma_vtm_2000" || mk === "okuma_mcr_gantry" || mk === "okuma_mcr_5axis") {
    postSel.value = "okuma";
  } else if (mk === "brother_speedio_s700") {
    postSel.value = "brother";
  } else if (mk === "syntec_22ta_turnmill") {
    postSel.value = "syntec";
  } else if (mk === "fanuc_0itf_turnmill") {
    postSel.value = "fanuc";
  } else if (mk === "baltsystem_nc210_lathe" || mk === "baltsystem_nc310_mill") {
    postSel.value = "baltsystem";
  } else {
    postSel.value = "haas";
  }
  syncPostConfigControls(postSel.value);
  updateMaturityBadge();
  if (state.partId) {
    runSafe(() => planAndCalculate(true));
  }
});

document.getElementById("btnSetupSheet")?.addEventListener("click", () => {
  if (!state.projectId) return;
  const lang = document.getElementById("sheetLangSelect")?.value || "ru";
  const paper = document.getElementById("sheetPaperSelect")?.value || "a4_landscape";
  window.open(
    `/api/projects/${state.projectId}/setup-sheet?format=html&lang=${encodeURIComponent(lang)}&paper=${encodeURIComponent(paper)}&batch_size=${encodeURIComponent(state.econBatchSize)}&machine_hourly_rate=${encodeURIComponent(state.econMachineRate)}&currency=${encodeURIComponent(state.econCurrency)}`,
    "_blank",
    "noopener"
  );
});

document.getElementById("btnDownload").addEventListener("click", () => {
  if (!state.projectId) return;
  window.open(`/api/projects/${state.projectId}/gcode/${state.activeSetupId}/download?${buildGCodeQueryParams()}`, "_blank");
});

document.getElementById("btnSaveProj").addEventListener("click", () => {
  if (!state.project) return;
  const blob = new Blob([JSON.stringify(state.project, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${(state.project.name || "project").replace(/[^a-zA-Z0-9_-]/g, "_")}.ocam.json`;
  a.click();
});

document.getElementById("projUpload").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  await runSafe(async () => {
    const parsed = JSON.parse(await file.text());
    const imported = await apiJson("/api/projects/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parsed),
    });
    state.partId = null;
    state.analysis = null;
    state.partMeshPayload = null;
    const afrBox = document.getElementById("afrBox");
    if (afrBox) afrBox.innerHTML = `<div class="afr-row"><span>Проект</span><span>${_escapeHtml(imported.project.name)}</span></div>`;
    state.projectId = imported.project_id;
    state.project = imported.project;
    state.selectedOpId = null;
    state.activeSetupId = imported.project.setups[0]?.id || "setup_1";
    clearHistory();
    updateUndoRedoButtons();
    await selectSetup(state.activeSetupId);
  });
});

const NC_BACKPLOT_EXTS = new Set([".nc", ".mpf", ".eia", ".min", ".h"]);

function _escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _inferDialectFromExt(ext) {
  if (ext === ".mpf") return "sinumerik";
  if (ext === ".h") return "heidenhain";
  if (ext === ".eia") return "mazak";
  if (ext === ".min") return "okuma";
  return "auto";
}

async function loadBackplotFromNCFile(file) {
  const gcodeText = await file.text();
  const ext = (file.name.match(/\.[^.]+$/)?.[0] || "").toLowerCase();
  const dialectHint = _inferDialectFromExt(ext);
  const bp = await apiJson("/api/gcode/backplot", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      gcode: gcodeText,
      dialect: dialectHint,
      include_mesh: true,
    }),
  });

  state.playing = false;
  const playBtn = document.getElementById("btnPlay");
  if (playBtn) {
    playBtn.textContent = t("btn_play");
    playBtn.classList.remove("is-playing");
  }
  state.partId = null;
  state.projectId = null;
  state.project = null;
  state.analysis = null;
  state.partMeshPayload = null;
  state.ganttPayload = null;
  state.feedOptStats = null;
  state.economicsPayload = null;
  state.selectedOpId = null;
  activeIssueIdx = -1;
  clearHistory();
  updateUndoRedoButtons();

  const frames = bp.frames || [];
  const lineToFrameIdx = new Map();
  for (let i = 0; i < frames.length; i++) {
    const ln = frames[i].gcode_line;
    if (ln != null && !lineToFrameIdx.has(ln)) lineToFrameIdx.set(ln, i);
  }
  const collisions = (bp.issues || []).map((iss) => {
    const fi = lineToFrameIdx.get(iss.line) ?? 0;
    const f = frames[fi] || { x: 0, y: 0, z: 0 };
    return {
      severity: iss.severity || "error",
      code: iss.code || "BACKPLOT_ERROR",
      operation_id: `line_${iss.line}`,
      block_index: fi,
      frame_index: fi,
      frame_end_index: fi,
      x: f.x ?? 0,
      y: f.y ?? 0,
      z: f.z ?? 0,
      message: `Стр.${iss.line}: ${iss.message}`,
    };
  });

  state.simPayload = {
    setup_id: "nc_backplot",
    engine: `Независимый контроль УП (${String(bp.dialect || "iso").toUpperCase()}) + Rust Dexel`,
    is_mill_3axis: Boolean(bp.is_mill_3axis),
    is_5axis: false,
    is_volumetric_ipw: false,
    initial_volume_mm3: bp.initial_volume_mm3 || 0,
    removed_volume_mm3: bp.removed_volume_mm3 || 0,
    final_volume_mm3: bp.final_volume_mm3 || 0,
    removal_percent: bp.removal_percent || 0,
    collision_free: Boolean(bp.valid) && collisions.length === 0,
    collisions,
    frames,
    mesh_vertices: bp.mesh_vertices || [],
    mesh_indices: bp.mesh_indices || [],
    kinematic_assembly: null,
    axis_limits: null,
    deviation_map: null,
    multichannel_gantt: null,
  };

  const b = bp.cutting_bounds?.has_points ? bp.cutting_bounds : bp.bounds;
  const setupTabs = document.getElementById("setupTabs");
  if (setupTabs) {
    setupTabs.innerHTML = `<button class="setup-tab active">Контроль УП</button>`;
  }
  const cycleBadge = document.getElementById("cycleTimeBadge");
  if (cycleBadge) cycleBadge.textContent = `${frames.length} ${t("unit_fr")}`;

  const opList = document.getElementById("opList");
  if (opList) {
    const tcList = bp.tool_changes || [];
    if (tcList.length) {
      opList.innerHTML = tcList
        .map((tc, idx) => {
          const dimInfo = tc.diameter_mm != null
            ? ` | Ø${Number(tc.diameter_mm).toFixed(1)}`
            : (tc.nose_radius_mm != null ? ` | R${Number(tc.nose_radius_mm).toFixed(2)}` : "");
          return `<div class="op-item"><div class="op-title">T${String(tc.tool).padStart(2, "0")} · Стр. ${tc.line}</div><div class="op-meta">Смена инстр. №${idx + 1}${dimInfo}</div></div>`;
        })
        .join("");
    } else {
      opList.innerHTML = `<div class="op-item"><div class="op-title">${_escapeHtml(file.name)}</div><div class="op-meta">${bp.motion_blocks} ходов | ${bp.arcs_count} дуг</div></div>`;
    }
  }

  const afrBox = document.getElementById("afrBox");
  if (afrBox) {
    afrBox.innerHTML = `
      <div class="afr-row"><span>Режим</span><span><strong>Контроль УП</strong></span></div>
      <div class="afr-row"><span>Файл</span><span>${_escapeHtml(file.name)}</span></div>
      <div class="afr-row"><span>Стойка ЧПУ</span><span>${_escapeHtml(String(bp.dialect || "").toUpperCase())}</span></div>
      <div class="afr-row"><span>Кадров / дуг</span><span>${frames.length} / ${bp.arcs_count}</span></div>
      ${bp.subprogram_calls ? `<div class="afr-row"><span>Подпрограммы</span><span>${bp.subprogram_calls} (${bp.expanded_blocks} кадр.)</span></div>` : ""}
      <div class="afr-row"><span>Диапазон X</span><span>${b.x_min.toFixed(2)} .. ${b.x_max.toFixed(2)} мм</span></div>
      <div class="afr-row"><span>Диапазон Y</span><span>${b.y_min.toFixed(2)} .. ${b.y_max.toFixed(2)} мм</span></div>
      <div class="afr-row"><span>Диапазон Z</span><span>${b.z_min.toFixed(2)} .. ${b.z_max.toFixed(2)} мм</span></div>
      <div class="afr-row"><span>Статус</span><span class="${bp.valid ? "ok-tag" : "err-tag"}">${bp.valid ? "ПРОВЕРЕНО" : `ОШИБОК: ${collisions.length}`}</span></div>
    `;
  }

  renderSceneGeometry();
  renderSimReport();
  renderGCodeListing(
    gcodeText,
    bp.dialect,
    {
      valid: bp.valid,
      line_count: bp.line_count,
      arcs_count: bp.arcs_count,
      cycles_detected: bp.cycles_detected,
      issues: bp.issues || [],
      badge: bp.valid ? "BACKPLOT PASS" : "BACKPLOT ERRORS",
    },
    frames
  );
  openRightTab("gcode");
  showToast(
    `Проверена УП ${file.name} (${String(bp.dialect).toUpperCase()}): ${frames.length} кадров, ${bp.arcs_count} дуг${bp.valid ? "" : `, ошибок: ${collisions.length}`}`,
    !bp.valid
  );
}

document.getElementById("fileUpload").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const ext = (file.name.match(/\.[^.]+$/)?.[0] || "").toLowerCase();
  await runSafe(async () => {
    if (NC_BACKPLOT_EXTS.has(ext)) {
      await loadBackplotFromNCFile(file);
      return;
    }
    const fd = new FormData();
    fd.append("file", file);
    const res = await apiJson("/api/parts/upload", { method: "POST", body: fd });
    if (res.kind === "stcp") {
      showToast(`Проанализирован проект .stcp: станок=${res.inspection.detected_machine}, операций=${res.inspection.operations.length}`);
      return;
    }
    state.partId = res.part_id;
    state.analysis = res.analysis;
    state.partMeshPayload = null;
    state.partMeshPayload = await apiJson(`/api/parts/${res.part_id}/mesh`);
    const presetSel = document.getElementById("partPreset");
    if (presetSel) {
      const cleanName = String(file.name || res.part_name || "STEP").replace(/^upload_[0-9a-f]{6,12}_/i, "");
      let upOpt = presetSel.querySelector('option[value="__uploaded__"]');
      if (!upOpt) {
        upOpt = document.createElement("option");
        upOpt.value = "__uploaded__";
        presetSel.insertBefore(upOpt, presetSel.firstChild);
      }
      upOpt.textContent = cleanName;
      upOpt.title = cleanName;
      presetSel.value = "__uploaded__";
    }
    if (res.format === "dxf") {
      document.getElementById("machineSelect").value = "haas_vf2_mill";
      document.getElementById("postSelect").value = "haas";
      syncPostConfigControls("haas");
      renderAFR();
      await planAndCalculate(false, false);
    } else {
      renderAFR();
      await planAndCalculate(false, true);
    }
  });
  e.target.value = "";
});

document.getElementById("btnPlay").addEventListener("click", () => {
  state.playing = !state.playing;
  const playBtn = document.getElementById("btnPlay");
  playBtn.textContent = state.playing ? t("btn_pause") : t("btn_play");
  playBtn.classList.toggle("is-playing", state.playing);
});
document.getElementById("btnStepSim")?.addEventListener("click", () => {
  const frames = state.simPayload?.frames || [];
  if (!frames.length) return;
  state.playing = false;
  const playBtn = document.getElementById("btnPlay");
  if (playBtn) {
    playBtn.textContent = t("btn_play");
    playBtn.classList.remove("is-playing");
  }
  const nextIdx = Math.min(frames.length - 1, Number(state.frameIdx || 0) + 1);
  updatePlaybackFrame(nextIdx);
});
document.getElementById("btnResetSim").addEventListener("click", () => {
  state.playing = false;
  const playBtn = document.getElementById("btnPlay");
  playBtn.textContent = t("btn_play");
  playBtn.classList.remove("is-playing");
  updatePlaybackFrame(0);
});
document.getElementById("simSlider").addEventListener("input", (e) => {
  state.playing = false;
  const playBtn = document.getElementById("btnPlay");
  playBtn.textContent = t("btn_play");
  playBtn.classList.remove("is-playing");
  updatePlaybackFrame(Number(e.target.value));
});
document.getElementById("btnPrevIssue")?.addEventListener("click", () => stepCollisionIssue(-1));
document.getElementById("btnNextIssue")?.addEventListener("click", () => stepCollisionIssue(1));

document.querySelectorAll(".mini-btn, .vc-face, .vc-home-btn").forEach((b) => {
  if (b.dataset.view) b.addEventListener("click", () => setCameraPreset(b.dataset.view));
});
document.getElementById("btnFitView")?.addEventListener("click", () => fitCameraToScene("iso"));
document.getElementById("btnClearFace")?.addEventListener("click", clearSelectionUI);
document.getElementById("visPart")?.addEventListener("change", (e) => setLayerVisibility("part", e.target.checked));
document.getElementById("visEdges")?.addEventListener("change", (e) => setLayerVisibility("edges", e.target.checked));
document.getElementById("visStock")?.addEventListener("change", (e) => setLayerVisibility("stock", e.target.checked));
document.getElementById("visChuck")?.addEventListener("change", (e) => setLayerVisibility("chuck", e.target.checked));
document.getElementById("visPaths")?.addEventListener("change", (e) => setLayerVisibility("paths", e.target.checked));
document.getElementById("visTool")?.addEventListener("change", (e) => setLayerVisibility("tool", e.target.checked));
async function refreshDeviationMap() {
  if (!state.projectId || !state.simPayload) return;
  const tol = Number(document.getElementById("devTolSelect")?.value || 0.01);
  try {
    const res = await apiJson(
      `/api/projects/${state.projectId}/simulation/${state.activeSetupId}/deviation?tolerance_mm=${encodeURIComponent(tol)}`
    );
    state.simPayload.deviation_map = res?.deviation_map || res;
    renderSceneGeometry();
    renderSimReport();
  } catch (err) {
    showToast(err?.message || String(err), true);
  }
}

document.getElementById("chkGougeMap")?.addEventListener("change", (e) => {
  if (!state.simPayload) return;
  if (e.target.checked) {
    runSafe(refreshDeviationMap);
  } else {
    renderSceneGeometry();
  }
});
document.getElementById("devTolSelect")?.addEventListener("change", () => {
  if (document.getElementById("chkGougeMap")?.checked) {
    runSafe(refreshDeviationMap);
  }
});
document.getElementById("chkLiveCut")?.addEventListener("change", () => {
  if (state.simPayload) renderSceneGeometry();
});
document.getElementById("chkMachineWorld")?.addEventListener("change", (e) => {
  setMachineWorldMode(e.target.checked);
});

// Переключатель легенды и подслоёв траекторий СПРУТКАМ 20
function setLegendVisible(visible) {
  const leg = document.getElementById("toolpathLegend");
  const btn = document.getElementById("btnToggleLegend");
  leg.style.display = visible ? "flex" : "none";
  leg.parentElement.classList.toggle("paths-hidden", !visible);
  btn.classList.toggle("active", visible);
  btn.setAttribute("aria-pressed", String(visible));
}
document.getElementById("btnToggleLegend")?.addEventListener("click", () => {
  const leg = document.getElementById("toolpathLegend");
  const isOpen = leg && leg.style.display !== "none";
  setLegendVisible(!isOpen);
});
document.getElementById("btnCloseLegend")?.addEventListener("click", () => setLegendVisible(false));
document.getElementById("tpShowRapid")?.addEventListener("change", (e) => setPathSubLayerVisibility("rapid", e.target.checked));
document.getElementById("tpShowLeadIn")?.addEventListener("change", (e) => setPathSubLayerVisibility("leadIn", e.target.checked));
document.getElementById("tpShowCut")?.addEventListener("change", (e) => setPathSubLayerVisibility("cut", e.target.checked));
document.getElementById("tpShowRetract")?.addEventListener("change", (e) => setPathSubLayerVisibility("retract", e.target.checked));
document.getElementById("tpShowActive")?.addEventListener("change", (e) => setPathSubLayerVisibility("active", e.target.checked));

function getTabTitle(tabId) {
  return t(`tab_title_${tabId}`);
}

function notifyViewportResize() {
  window.dispatchEvent(new Event("resize"));
  requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
}

function setLeftCollapsed(collapsed) {
  const left = document.getElementById("panelLeft");
  const ws = document.getElementById("workspaceGrid");
  left?.classList.toggle("collapsed", collapsed);
  ws?.classList.toggle("left-collapsed", collapsed);
  notifyViewportResize();
}

function openRightTab(tabId) {
  if (viewport.classList.contains("maximized")) setMaximized(false);
  const right = document.getElementById("panelRight");
  if (!right) return;
  right.classList.remove("collapsed");
  document.querySelectorAll(".rtab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  const titleEl = document.getElementById("rightPanelTitle");
  if (titleEl) titleEl.textContent = getTabTitle(tabId);
  if (tabId === "gcode") {
    requestAnimationFrame(() => {
      document.querySelector("#gcodeView .gc-line.active-line")?.scrollIntoView({ block: "center" });
    });
  }
  notifyViewportResize();
}

function setRightCollapsed(collapsed) {
  const right = document.getElementById("panelRight");
  if (!right) return;
  right.classList.toggle("collapsed", collapsed);
  notifyViewportResize();
}

document.getElementById("btnToggleLeft")?.addEventListener("click", () => setLeftCollapsed(true));
document.getElementById("btnExpandLeft")?.addEventListener("click", () => setLeftCollapsed(false));
document.getElementById("btnToggleRight")?.addEventListener("click", () => setRightCollapsed(true));
document.getElementById("btnCopyGCode")?.addEventListener("click", async () => {
  if (!state.gcodeText) return;
  try {
    await navigator.clipboard.writeText(state.gcodeText);
    showToast(t("copied_toast"));
  } catch {
    showToast(t("copy_err_toast"), true);
  }
});

// ---- Переключение языка RU / EN и режимы СПРУТКАМ 20 ----
function applyUiLanguage(lang) {
  updateHudLabels(lang);
  const dict = UI_STRINGS[lang] || UI_STRINGS.ru;
  document.documentElement.lang = lang === "en" ? "en" : "ru";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (dict[key]) el.textContent = dict[key];
  });
  const activeTabBtn = document.querySelector(".rtab.active");
  const titleEl = document.getElementById("rightPanelTitle");
  if (titleEl && activeTabBtn?.dataset.tab) {
    titleEl.textContent = getTabTitle(activeTabBtn.dataset.tab);
  }
  updateMaturityBadge();
  renderPostprocessorOptions();
  updateUndoRedoButtons();
  if (state.analysis) renderAFR();
  if (_lastTpSummary) renderProjectTree(_lastTpSummary);
  if (state.simPayload) renderSimReport();
}

document.getElementById("sheetLangSelect")?.addEventListener("change", (e) => {
  applyUiLanguage(e.target.value);
});

document.querySelectorAll(".mode-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const mode = btn.dataset.mode;
    if (mode === "model") {
      setLeftCollapsed(false);
      setRightCollapsed(true);
    } else if (mode === "tech") {
      setLeftCollapsed(false);
      openRightTab("opedit");
    } else if (mode === "sim") {
      openRightTab("sim");
    } else if (mode === "post") {
      openRightTab("gcode");
    }
  });
});

function initPanelSplitters() {
  const grid = document.getElementById("workspaceGrid");
  const sLeft = document.getElementById("splitterLeft");
  const sRight = document.getElementById("splitterRight");
  const rightPanel = document.getElementById("panelRight");
  const rightContent = rightPanel?.querySelector(".right-content");
  if (!grid) return;

  const bindDrag = (handle, onMove, onReset) => {
    if (!handle) return;
    handle.addEventListener("dblclick", () => {
      onReset?.();
      notifyViewportResize();
    });
    handle.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      handle.classList.add("dragging");
      handle.setPointerCapture?.(ev.pointerId);
      const move = (e) => {
        onMove(e.clientX);
        window.dispatchEvent(new Event("resize"));
      };
      const up = () => {
        handle.classList.remove("dragging");
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    });
  };

  bindDrag(
    sLeft,
    (x) => {
      const w = Math.max(216, Math.min(420, x));
      grid.style.setProperty("--left-w", `${w}px`);
    },
    () => grid.style.removeProperty("--left-w")
  );
  bindDrag(
    sRight,
    (x) => {
      if (!rightPanel || rightPanel.classList.contains("collapsed") || !rightContent) return;
      const w = Math.max(270, Math.min(540, window.innerWidth - x - 30));
      rightContent.style.width = `${w}px`;
    },
    () => {
      if (rightContent) rightContent.style.removeProperty("width");
    }
  );
}
initPanelSplitters();
applyUiLanguage(document.getElementById("sheetLangSelect")?.value || "ru");

window.addEventListener("opencam:open-tab", (e) => {
  if (e?.detail) openRightTab(String(e.detail));
});
window.addEventListener("opencam:project-updated", async () => {
  await selectSetup(state.activeSetupId);
});

document.querySelectorAll(".rtab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const right = document.getElementById("panelRight");
    const isAlreadyActive = btn.classList.contains("active");
    if (right && !right.classList.contains("collapsed") && isAlreadyActive) {
      setRightCollapsed(true);
      return;
    }
    openRightTab(btn.dataset.tab);
  });
});

// ---- Запуск Studio ----
(async function boot() {
  initViewport({
    onFrameChanged: (frame) => highlightActiveGCodeLine(frame),
    onOperationAdded: () => selectSetup(state.activeSetupId),
    onBeforeMutate: (label) => recordUndoPoint(label),
    onRollbackMutate: (restore) => rollbackUndoPoint(restore),
    onCollisionMarkerClick: (issue, idx) => jumpToCollision(issue, idx),
  });
  initGCodeSync((frameIdx) => updatePlaybackFrame(frameIdx));
  initPanels({
    onSelectSetup: selectSetup,
    onSaveProject: saveProjectEditsAndRecalc,
    onRecalcOperation: recalculateSingleOperation,
    onJumpToCollision: (issue, idx) => jumpToCollision(issue, idx),
    onJumpToGanttTime: (tSec, segMeta) => jumpToGanttTime(tSec, segMeta),
    onBeforeMutate: (label) => recordUndoPoint(label),
    onRollbackMutate: (restore) => rollbackUndoPoint(restore),
    onRefreshEconomics: (batchSize, machineRate, currency) =>
      runSafe(() => refreshEconomics(batchSize, machineRate, currency)),
    onLoadNestedGCode: (nr) => {
      if (!nr?.gcode) return;
      renderGCodeListing(
        nr.gcode,
        nr.dialect || "iso",
        {
          ...(nr.verification || {}),
          badge: `NESTED ${nr.placed_parts}x ${String(nr.output_mode || "").toUpperCase()}`,
        },
        []
      );
      openRightTab("gcode");
      showToast(`Загружена УП раскроя (${nr.placed_parts} шт., смен инстр.: ${nr.tool_changes_actual}, экономия: ${nr.tool_changes_saved})`);
    },
  });
  updateUndoRedoButtons();

  try {
    state.wasmSim = await WasmStockSimulator.load("/static/wasm/opencam_sim.wasm");
  } catch (err) {
    console.warn("WASM simulator unavailable, using static mesh:", err);
  }

  const [health, mats, holders, templates, machines] = await Promise.all([
    apiJson("/api/health"),
    apiJson("/api/materials"),
    apiJson("/api/libraries/holders"),
    apiJson("/api/libraries/templates").catch(() => []),
    apiJson("/api/machines").catch(() => []),
  ]);
  state.materials = mats;
  state.holders = holders;
  state.templates = templates || [];
  state.machines = machines || [];
  await refreshPostprocessorSelect();
  document.getElementById("engineStatus").textContent = `v${health.version}`;
  document.getElementById("engineStatus").title =
    `v${health.version} | ${health.rust_sim_enabled ? "Rust Dexel/BVH" : "Python"}${state.wasmSim ? " + WASM" : ""} | OpenCASCADE + OpenCAMLib`;

  updateMaturityBadge();
  await loadPresetPart();
})();
