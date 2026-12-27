/**
 * Industrial Technologist Panels:
 * - Technology Tree & AFR Summary
 * - Setup / Stock / Material / Fixtures / WCS (G54-G59) Configurator
 * - Operation Editor with Live Kienzle Cutting Speed/Feed & Spindle Power Meter
 * - Tool & Holder Library Editor (persists to UserLibraryStore)
 * - Volumetric Simulation & Gouge/Rest Deviation Report
 */

import { apiJson, state } from "./state.js";

let onSelectSetupFn = null;
let onSaveProjectFn = null;
let onRecalcOperationFn = null;
let onJumpToCollisionFn = null;
let onJumpToGanttTimeFn = null;
let onBeforeMutateFn = null;
let onRollbackMutateFn = null;
let onRefreshEconomicsFn = null;
let onLoadNestedGCodeFn = null;

function escAttr(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getOperationIconSvg(kind) {
  const k = String(kind || "").toLowerCase();
  const base = 'width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
  if (k.includes("face")) {
    return `<svg ${base}><path d="M2 12h12"/><path d="M3 5h10v4H3z"/><path d="M12 3v9"/></svg>`;
  }
  if (k.includes("groove") || k.includes("parting")) {
    return `<svg ${base}><path d="M2 12h4V7h4v5h4"/><path d="M8 2v4"/><path d="M6.5 4.5L8 6l1.5-1.5"/></svg>`;
  }
  if (k.includes("thread")) {
    return `<svg ${base}><path d="M2 11l2-4 2 4 2-4 2 4 2-4 2 4"/><path d="M2 13.5h12"/></svg>`;
  }
  if (k.includes("drill") || k.includes("tap") || k.includes("bore")) {
    return `<svg ${base}><path d="M6 2h4v6.5L8 12 6 8.5z"/><path d="M2 13.5h12"/></svg>`;
  }
  if (k.includes("od_") || k.includes("lathe")) {
    return `<svg ${base}><path d="M2 12h12v-5H7V5H2z"/><path d="M12 2.5l-4 3"/></svg>`;
  }
  if (k.includes("pocket") || k.includes("rest") || k.includes("hsm") || k.includes("trochoidal")) {
    return `<svg ${base}><rect x="2" y="3" width="12" height="10" rx="1"/><rect x="5" y="6" width="6" height="4"/></svg>`;
  }
  if (k.includes("contour") || k.includes("engrave") || k.includes("hex")) {
    return `<svg ${base}><polygon points="8,2 13.5,5 13.5,11 8,14 2.5,11 2.5,5"/></svg>`;
  }
  if (k.includes("5axis") || k.includes("3plus2") || k.includes("baxis")) {
    return `<svg ${base}><path d="M4 13h8"/><path d="M8 13V9"/><path d="M8 9l4-5"/><circle cx="12" cy="4" r="1.5"/></svg>`;
  }
  if (k.includes("3d") || k.includes("dropcutter") || k.includes("scallop") || k.includes("pencil")) {
    return `<svg ${base}><path d="M2 11c2.5-5 5.5 2 8-4 1.5-2.5 2.5-2 4-1"/><path d="M2 13.5h12"/></svg>`;
  }
  return `<svg ${base}><rect x="3" y="3" width="10" height="10"/><path d="M3 8h10"/></svg>`;
}

const _TREE_ICON_PART = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true"><path d="M8 2l5.5 3v6L8 14l-5.5-3V5z"/><path d="M2.5 5L8 8l5.5-3"/><path d="M8 8v6"/></svg>';
const _TREE_ICON_STOCK = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="2 1.5" aria-hidden="true"><rect x="2.5" y="3" width="11" height="10"/></svg>';
const _TREE_ICON_FIX = '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true"><path d="M2 12h12"/><path d="M3.5 12V7h3v5"/><path d="M9.5 12V7h3v5"/><path d="M6.5 9h3"/></svg>';
const _RECALC_SVG = '<svg width="11" height="11" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9"/><path d="M13.5 2.5v3h-3"/></svg>';
const _MOVE_UP_SVG = '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 10L8 5.5l4.5 4.5"/></svg>';
const _MOVE_DOWN_SVG = '<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 6L8 10.5 12.5 6"/></svg>';

export function initPanels({
  onSelectSetup,
  onSaveProject,
  onRecalcOperation,
  onJumpToCollision,
  onJumpToGanttTime,
  onBeforeMutate,
  onRollbackMutate,
  onRefreshEconomics,
  onLoadNestedGCode,
}) {
  onSelectSetupFn = onSelectSetup;
  onSaveProjectFn = onSaveProject;
  onRecalcOperationFn = onRecalcOperation;
  onJumpToCollisionFn = onJumpToCollision || null;
  onJumpToGanttTimeFn = onJumpToGanttTime || null;
  onBeforeMutateFn = onBeforeMutate || null;
  onRollbackMutateFn = onRollbackMutate || null;
  onRefreshEconomicsFn = onRefreshEconomics || null;
  onLoadNestedGCodeFn = onLoadNestedGCode || null;
}

export function renderAFR() {
  const a = state.analysis;
  const box = document.getElementById("afrBox");
  if (!a || !box) return;
  const rows = [
    ["Part", a.part_name],
    ["Class", a.is_rotational ? "Rotational (Mill-Turn)" : "Prismatic (Milling)"],
    ["Length / Max OD", `${a.total_length} mm / D${a.max_outer_diameter}`],
    ["Rec. Stock", `${a.recommended_stock_kind} D${a.recommended_stock_diameter}x${a.recommended_stock_length}`],
    ["Steel Mass", `${a.estimated_mass_kg_steel} kg`],
    ["Threads", a.threads.map((t) => t.designation).join(", ") || "None"],
    ["Hex Flats", a.hex_features.map((h) => `S${h.across_flats} (W=${h.width})`).join(", ") || "None"],
    ["Grooves", a.grooves.map((g) => `D${g.bottom_diameter}x${g.width}`).join(", ") || "None"],
    ["Holes", a.holes.map((h) => `D${h.diameter}`).join(", ") || "None"],
  ];
  if (a.pmi && a.pmi.has_pmi) {
    const pmiParts = [];
    if (a.pmi.tightest_tolerance_mm != null) pmiParts.push(`Tol ${a.pmi.tightest_tolerance_mm}mm`);
    if (a.pmi.finest_ra_um != null) pmiParts.push(`Ra ${a.pmi.finest_ra_um}um`);
    if (a.pmi.datums?.length) pmiParts.push(`Datum ${a.pmi.datums.map((d) => d.label).join(",")}`);
    rows.push(["PMI (AP242)", pmiParts.join(" | ") || a.pmi.schema_protocol || "Detected"]);
  }
  box.innerHTML = rows.map(([k, v]) => `<div class="afr-row"><span>${escAttr(k)}</span><span>${escAttr(v)}</span></div>`).join("");
}

export function renderProjectTree(tpSummary) {
  const tabsEl = document.getElementById("setupTabs");
  const setups = state.project?.setups || [];
  tabsEl.innerHTML = setups
    .map(
      (s) =>
        `<button class="setup-tab ${s.id === state.activeSetupId ? "active" : ""}" data-sid="${s.id}">${s.name.split("(")[0].trim()} (${s.wcs?.code || "G54"})</button>`
    )
    .join("");
  tabsEl.querySelectorAll(".setup-tab").forEach((btn) => {
    btn.addEventListener("click", () => onSelectSetupFn?.(btn.dataset.sid));
  });

  const activeTp = tpSummary?.setups?.find((s) => s.setup_id === state.activeSetupId);
  document.getElementById("cycleTimeBadge").textContent = activeTp ? `${activeTp.total_time_sec} s` : "-- s";

  const setup = setups.find((s) => s.id === state.activeSetupId);
  const specOps = setup?.operations || [];
  const tpById = new Map((activeTp?.operations || []).map((o) => [o.id, o]));

  const summaryEl = document.getElementById("treeSummaryNodes");
  if (summaryEl && setup) {
    const partLabel = state.analysis?.part_name || state.project?.name || "Workpiece";
    const stk = setup.stock || {};
    const stockLabel = stk.kind === "box"
      ? `Box ${stk.width || 0}x${stk.depth || 0}x${stk.height || 0} (${stk.material || ""})`
      : `${stk.kind || "cyl"} D${stk.diameter || 0} (${stk.material || ""})`;
    const isMill = Boolean(state.simPayload?.is_mill_3axis) || stk.kind === "box";
    const fixLabel = isMill ? "Vise / Table" : "3-Jaw Chuck";
    summaryEl.innerHTML = `
      <div class="tree-node" title="${escAttr(partLabel)}">${_TREE_ICON_PART}<span class="tree-node-label">Part</span><span class="tree-node-val">${escAttr(partLabel)}</span></div>
      <div class="tree-node" title="${escAttr(stockLabel)}">${_TREE_ICON_STOCK}<span class="tree-node-label">Stock</span><span class="tree-node-val mono">${escAttr(stockLabel)}</span></div>
      <div class="tree-node" title="${escAttr(fixLabel)}">${_TREE_ICON_FIX}<span class="tree-node-label">Fixtures</span><span class="tree-node-val">${escAttr(fixLabel)}</span></div>
    `;
  }

  const list = document.getElementById("opList");
  list.innerHTML = specOps
    .map((op, opIdx) => {
      const m = tpById.get(op.id);
      const tool = (state.project?.tools || []).find((t) => t.id === op.tool_id);
      const tnum = m ? m.tool_number : (tool ? tool.number : 1);
      const isLive = m ? m.live_tool : Boolean(tool?.live_tool);
      const isPolar = m ? m.is_polar : false;
      const isExp = op.kind.includes("5axis") || op.kind.includes("multichannel") || op.kind.includes("subspindle");
      return `
      <div class="op-card ${op.enabled ? "" : "disabled-op"} ${state.selectedOpId === op.id ? "selected-op" : ""}" data-op-id="${escAttr(op.id)}">
        <div class="op-top">
          <div class="op-top-left">
            <input type="checkbox" class="op-toggle" data-op-id="${escAttr(op.id)}" title="Enable / disable operation" ${op.enabled ? "checked" : ""} />
            <span class="op-icon">${getOperationIconSvg(op.kind)}</span>
            <span class="op-name" title="${escAttr(op.name)}">${escAttr(op.name)}</span>
          </div>
          <span class="op-controls">
            ${isExp ? '<span class="badge badge-exp">EXP</span>' : ""}
            <span class="badge ${isLive ? "badge-live" : ""}">T${String(tnum).padStart(2, "0")}${isPolar ? " C" : ""}</span>
            <button type="button" class="op-move-btn" data-op-id="${escAttr(op.id)}" data-dir="up" title="Move operation up" aria-label="Move operation up" ${opIdx === 0 ? "disabled" : ""}>${_MOVE_UP_SVG}</button>
            <button type="button" class="op-move-btn" data-op-id="${escAttr(op.id)}" data-dir="down" title="Move operation down" aria-label="Move operation down" ${opIdx === specOps.length - 1 ? "disabled" : ""}>${_MOVE_DOWN_SVG}</button>
            <button type="button" class="op-recalc-btn" data-op-id="${escAttr(op.id)}" title="Recalculate this operation only" aria-label="Recalculate operation">${_RECALC_SVG}</button>
          </span>
        </div>
        <div class="op-meta mono">
          <span>${m ? `${m.cutting_length_mm} mm` : "disabled"}</span>
          <span>${m ? `${m.estimated_time_sec} s` : "--"}</span>
          <span>${m ? `${m.block_count} blk` : ""}</span>
        </div>
      </div>`;
    })
    .join("");

  list.querySelectorAll(".op-move-btn").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (!state.projectId || !state.activeSetupId) return;
      const opId = btn.dataset.opId;
      const dir = btn.dataset.dir;
      btn.disabled = true;
      let pushed = false;
      try {
        onBeforeMutateFn?.(`Move operation ${opId} ${dir}`);
        pushed = true;
        const res = await apiJson(
          `/api/projects/${state.projectId}/setups/${state.activeSetupId}/operations/${encodeURIComponent(opId)}/move`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ direction: dir }),
          }
        );
        state.project = res.project;
        renderProjectTree(res.toolpath);
        window.dispatchEvent(new CustomEvent("opencam:project-updated", { detail: res }));
      } catch (err) {
        if (pushed) onRollbackMutateFn?.(false);
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      } finally {
        btn.disabled = false;
      }
    });
  });

  list.querySelectorAll(".op-toggle").forEach((chk) => {
    chk.addEventListener("click", (ev) => ev.stopPropagation());
    chk.addEventListener("change", async (ev) => {
      ev.stopPropagation();
      const opId = chk.dataset.opId;
      const target = specOps.find((o) => o.id === opId);
      if (!target) return;
      const updated = { ...target, enabled: chk.checked, params: { ...(target.params || {}) } };
      chk.disabled = true;
      let pushed = false;
      try {
        onBeforeMutateFn?.(`${chk.checked ? "Enable" : "Disable"} ${target.name}`);
        pushed = true;
        if (onRecalcOperationFn) {
          await onRecalcOperationFn(opId, updated);
        } else {
          target.enabled = chk.checked;
          await onSaveProjectFn?.();
        }
      } catch (err) {
        if (pushed) onRollbackMutateFn?.(false);
        chk.checked = !chk.checked;
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      } finally {
        chk.disabled = false;
      }
    });
  });

  list.querySelectorAll(".op-recalc-btn").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const opId = btn.dataset.opId;
      btn.disabled = true;
      try {
        if (onRecalcOperationFn) {
          await onRecalcOperationFn(opId, null);
        } else {
          await onSaveProjectFn?.();
        }
      } catch (err) {
        window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
      } finally {
        btn.disabled = false;
      }
    });
  });

  list.querySelectorAll(".op-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedOpId = card.dataset.opId;
      list.querySelectorAll(".op-card").forEach((el) => {
        el.classList.toggle("selected-op", el.dataset.opId === state.selectedOpId);
      });
      renderOperationEditor();
      window.dispatchEvent(new CustomEvent("opencam:open-tab", { detail: "opedit" }));
    });
  });

  if (!state.selectedOpId && specOps.length) {
    state.selectedOpId = specOps[0].id;
    list.querySelector(`.op-card[data-op-id="${state.selectedOpId}"]`)?.classList.add("selected-op");
  }
  renderSetupConfigPanel();
  renderOperationEditor();
  renderToolTable();
}

export function renderSetupConfigPanel() {
  const box = document.getElementById("setupConfigBox");
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  if (!box || !setup) return;

  const wcsOpts = ["G54", "G55", "G56", "G57", "G58", "G59"]
    .map((c) => `<option value="${c}" ${setup.wcs.code === c ? "selected" : ""}>${c}</option>`)
    .join("");

  const matOpts = (state.materials || [])
    .map((m) => `<option value="${m.key}" ${setup.stock.material === m.key ? "selected" : ""}>[${m.iso_group}] ${m.gost_grade}</option>`)
    .join("");

  const kindOpts = ["cylinder", "hex_bar", "box"]
    .map((k) => `<option value="${k}" ${setup.stock.kind === k ? "selected" : ""}>${k}</option>`)
    .join("");

  const renderStockFields = (kindVal) => {
    const dimsEl = document.getElementById("stockDimsFields");
    if (!dimsEl) return;
    if (kindVal === "box") {
      dimsEl.innerHTML = `
        <div class="form-row"><label>Width X (mm)</label><input id="cfgStockW" type="number" step="1" min="1" value="${setup.stock.width || 100}" /></div>
        <div class="form-row"><label>Depth Y (mm)</label><input id="cfgStockD" type="number" step="1" min="1" value="${setup.stock.depth || 80}" /></div>
        <div class="form-row"><label>Height Z (mm)</label><input id="cfgStockH" type="number" step="1" min="1" value="${setup.stock.height || 22}" /></div>
      `;
    } else {
      dimsEl.innerHTML = `
        <div class="form-row"><label>Stock D / S (mm)</label><input id="cfgStockDiam" type="number" step="0.5" min="1" value="${setup.stock.diameter || 40}" /></div>
        <div class="form-row"><label>Face Allow (mm)</label><input id="cfgFaceAllow" type="number" step="0.2" min="0" value="${setup.stock.face_allowance ?? 1.0}" /></div>
        <div class="form-row"><label>Chuck Z Limit</label><input id="cfgChuckZ" type="number" step="1" value="${setup.wcs.chuck_z_limit}" /></div>
      `;
    }
  };

  const tplOpts = (state.templates || [])
    .map(
      (t) =>
        `<option value="${escAttr(t.id)}">[${escAttr(t.category || "custom")}] ${escAttr(t.name)} (${(t.operations || []).length} ops)</option>`
    )
    .join("");

  const renderNestSvg = (nr) => {
    if (!nr || !nr.placements?.length) return "";
    const sw = Math.max(10, Number(nr.sheet_width_mm || 400));
    const sd = Math.max(10, Number(nr.sheet_depth_mm || 300));
    const pad = 12;
    const vbW = 300;
    const vbH = 140;
    const sc = Math.min((vbW - 2 * pad) / sw, (vbH - 2 * pad) / sd);
    const ox = (vbW - sw * sc) * 0.5;
    const oy = (vbH - sd * sc) * 0.5;
    const rects = nr.placements
      .map((p) => {
        const rx = ox + Number(p.origin_x_mm) * sc;
        const ry = oy + (sd - Number(p.origin_y_mm) - Number(p.depth_mm)) * sc;
        const rw = Math.max(4, Number(p.width_mm) * sc);
        const rh = Math.max(4, Number(p.depth_mm) * sc);
        const lbl = `${p.index}:${p.wcs_code}`;
        return `
          <rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}"
            fill="#e3ecf6" stroke="#1b5e9f" stroke-width="1.2" rx="1" />
          <text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + rh * 0.5 + 3).toFixed(1)}"
            text-anchor="middle" fill="#1c2430" font-size="8.5" font-family="monospace">${escAttr(lbl)}</text>`;
      })
      .join("");
    return `
      <svg class="nest-svg" viewBox="0 0 ${vbW} ${vbH}" role="img" aria-label="Fixture plate nesting layout">
        <rect x="${ox.toFixed(1)}" y="${oy.toFixed(1)}" width="${(sw * sc).toFixed(1)}" height="${(sd * sc).toFixed(1)}"
          fill="#f8fafc" stroke="#64748b" stroke-dasharray="3 2" stroke-width="1" />
        ${rects}
      </svg>`;
  };

  const renderNestSummaryHtml = (nr) => {
    if (!nr) return '<div style="color:#556171;font-size:10.5px;margin-top:4px">Configure sheet &amp; click Run Nesting to generate consolidated multi-part NC.</div>';
    const vOk = Boolean(nr.verification?.valid);
    const bpOk = nr.backplot_valid !== false;
    return `
      ${renderNestSvg(nr)}
      <div class="mono" style="font-size:11px">
        <div>Placed: <strong>${nr.placed_parts}/${nr.requested_parts}</strong> | Sheet util: <strong>${Number(nr.utilization_pct).toFixed(1)}%</strong></div>
        <div>Tool changes: <strong>${nr.tool_changes_actual}</strong> (saved <span class="ok-tag">${nr.tool_changes_saved}</span>, ${Number(nr.estimated_time_saved_sec).toFixed(0)}s)</div>
        <div>Verify: <span class="${vOk ? "ok-tag" : "err-tag"}">${vOk ? "PASS" : "FAIL"}</span> | Backplot: <span class="${bpOk ? "ok-tag" : "err-tag"}">${bpOk ? "PASS" : "FAIL"}</span></div>
      </div>
      <button id="btnLoadNestedGCode" type="button" class="mini-btn" style="width:100%;margin-top:6px">Load Nested NC into G-Code Tab</button>
    `;
  };

  box.innerHTML = `
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">WCS &amp; Material</div>
      <div class="form-row"><label>Work Offset (WCS)</label><select id="cfgWcs">${wcsOpts}</select></div>
      <div class="form-row"><label>Material (GOST/ISO)</label><select id="cfgMat">${matOpts}</select></div>
    </div>
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">Stock &amp; Fixture Envelope</div>
      <div class="form-row"><label>Stock Kind</label><select id="cfgStockKind">${kindOpts}</select></div>
      <div id="stockDimsFields"></div>
    </div>
    <button id="btnApplySetup" class="btn btn-accent" style="width:100%;margin-bottom:8px">Apply Setup &amp; Recalculate</button>

    <div id="templatesCard" class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">Process Templates (Knowledge Base)</div>
      <div class="form-row">
        <select id="tplSelect" style="width:100%">${tplOpts || '<option value="">No templates</option>'}</select>
      </div>
      <div class="form-row" style="margin-bottom:6px">
        <label title="Adapt template Z-levels, pocket boundaries, hole patterns, and turning diameters to the loaded part's AFR geometry"><input id="chkTplAdaptGeom" type="checkbox" ${state.tplAdaptGeometry !== false ? "checked" : ""} style="width:auto;margin-right:4px" />Adapt to Part Geometry</label>
      </div>
      <div class="tpl-actions">
        <button id="btnApplyTemplate" type="button" class="btn btn-primary">Apply Template</button>
        <button id="btnDeleteTemplate" type="button" class="mini-btn" title="Delete selected template">Delete</button>
      </div>
      <div class="form-row" style="margin-top:8px;margin-bottom:0">
        <input id="tplNameInput" type="text" placeholder="New template name..." style="width:100%" />
        <button id="btnSaveTemplate" type="button" class="mini-btn" style="white-space:nowrap">Save Template</button>
      </div>
    </div>

    <div id="nestingCard" class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">Multi-Part Nesting &amp; Multi-WCS</div>
      <div class="nest-grid-2">
        <label class="mono">Parts<input id="nestCount" type="number" min="1" max="64" value="${Number(state.nestCfg?.part_count || 4)}" /></label>
        <label class="mono">Clearance (mm)<input id="nestClearance" type="number" min="0" max="200" step="1" value="${Number(state.nestCfg?.clearance_mm ?? 12)}" /></label>
        <label class="mono">Sheet X (mm)<input id="nestSheetW" type="number" min="20" max="5000" step="10" value="${Number(state.nestCfg?.sheet_width_mm || 400)}" /></label>
        <label class="mono">Sheet Y (mm)<input id="nestSheetD" type="number" min="20" max="5000" step="10" value="${Number(state.nestCfg?.sheet_depth_mm || 300)}" /></label>
        <label class="mono">Layout
          <select id="nestLayout">
            <option value="grid" ${state.nestCfg?.layout_mode === "grid" ? "selected" : ""}>Grid</option>
            <option value="compact_2d" ${state.nestCfg?.layout_mode === "compact_2d" ? "selected" : ""}>Compact 2D (0/90°)</option>
          </select>
        </label>
        <label class="mono">WCS Mode
          <select id="nestOutputMode">
            <option value="multi_wcs" ${state.nestCfg?.output_mode !== "single_wcs" ? "selected" : ""}>Multi-WCS (G54..)</option>
            <option value="single_wcs" ${state.nestCfg?.output_mode === "single_wcs" ? "selected" : ""}>Single WCS (G54)</option>
          </select>
        </label>
      </div>
      <div class="form-row" style="margin-bottom:6px">
        <label><input id="nestConsolidate" type="checkbox" ${state.nestCfg?.consolidate_tools !== false ? "checked" : ""} style="width:auto;margin-right:4px" />Consolidate Tool Changes</label>
        <button id="btnRunNesting" type="button" class="btn btn-primary">Run Nesting</button>
      </div>
      <div id="nestResultBox">${renderNestSummaryHtml(state.nestingResult)}</div>
    </div>
  `;

  renderStockFields(setup.stock.kind);
  document.getElementById("cfgStockKind").addEventListener("change", (e) => {
    renderStockFields(e.target.value);
  });

  document.getElementById("btnApplySetup").addEventListener("click", async () => {
    let pushed = false;
    try {
      onBeforeMutateFn?.("Update setup configuration");
      pushed = true;
      const selectedKind = document.getElementById("cfgStockKind").value;
      const body = {
        wcs_code: document.getElementById("cfgWcs").value,
        material: document.getElementById("cfgMat").value,
        stock_kind: selectedKind,
      };
      if (selectedKind === "box") {
        body.stock_width = Number(document.getElementById("cfgStockW").value);
        body.stock_depth = Number(document.getElementById("cfgStockD").value);
        body.stock_height = Number(document.getElementById("cfgStockH").value);
      } else {
        body.stock_diameter = Number(document.getElementById("cfgStockDiam").value);
        body.face_allowance = Number(document.getElementById("cfgFaceAllow").value);
        body.chuck_z_limit = Number(document.getElementById("cfgChuckZ").value);
      }
      const res = await apiJson(`/api/projects/${state.projectId}/setups/${state.activeSetupId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      state.project = res.project;
      state.nestingResult = null;
      await onSelectSetupFn?.(state.activeSetupId);
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnSaveTemplate")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    const nameEl = document.getElementById("tplNameInput");
    const name = (nameEl?.value || "").trim() || `${state.project?.name || "Shop"} Template`;
    try {
      const res = await apiJson("/api/libraries/templates", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_id: state.projectId,
          setup_id: state.activeSetupId,
          name,
        }),
      });
      state.templates = res.templates || state.templates;
      renderSetupConfigPanel();
      const sel = document.getElementById("tplSelect");
      if (sel && res.template?.id) sel.value = res.template.id;
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: `Saved template '${res.template?.name || name}'` }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("chkTplAdaptGeom")?.addEventListener("change", (e) => {
    state.tplAdaptGeometry = Boolean(e.target.checked);
  });

  document.getElementById("btnApplyTemplate")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    const tplId = document.getElementById("tplSelect")?.value;
    if (!tplId) return;
    const adaptGeometry = Boolean(document.getElementById("chkTplAdaptGeom")?.checked ?? true);
    state.tplAdaptGeometry = adaptGeometry;
    let pushed = false;
    try {
      onBeforeMutateFn?.(`Apply template ${tplId}`);
      pushed = true;
      const res = await apiJson(`/api/projects/${state.projectId}/apply-template/${encodeURIComponent(tplId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          setup_id: state.activeSetupId,
          replace_operations: true,
          adapt_geometry: adaptGeometry,
        }),
      });
      state.project = res.project;
      state.selectedOpId = null;
      state.nestingResult = null;
      await onSelectSetupFn?.(state.activeSetupId);
      const adaptSuffix = res.geometry_adapted
        ? `, AFR adapted (${(res.adapted_fields || []).length})`
        : (!adaptGeometry ? ", raw geometry" : "");
      const warnSuffix =
        Array.isArray(res.warnings) && res.warnings.length > 0
          ? ` | Warnings (${res.warnings.length}): ${res.warnings[0]}`
          : "";
      window.dispatchEvent(
        new CustomEvent("opencam:toast", {
          detail: `Applied '${res.template_name}' (${res.operations_applied} ops, Kienzle -> ${res.target_material}${adaptSuffix})${warnSuffix}`,
        })
      );
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnDeleteTemplate")?.addEventListener("click", async () => {
    const tplId = document.getElementById("tplSelect")?.value;
    if (!tplId) return;
    try {
      const updated = await apiJson(`/api/libraries/templates/${encodeURIComponent(tplId)}`, {
        method: "DELETE",
      });
      state.templates = updated || [];
      renderSetupConfigPanel();
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: `Deleted template '${tplId}'` }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  const bindLoadNested = () => {
    document.getElementById("btnLoadNestedGCode")?.addEventListener("click", () => {
      if (state.nestingResult && onLoadNestedGCodeFn) {
        onLoadNestedGCodeFn(state.nestingResult);
      }
    });
  };
  bindLoadNested();

  document.getElementById("btnRunNesting")?.addEventListener("click", async () => {
    if (!state.projectId) return;
    const btn = document.getElementById("btnRunNesting");
    btn.disabled = true;
    btn.textContent = "Nesting...";
    try {
      const cfg = {
        setup_id: state.activeSetupId,
        base_wcs: setup.wcs_code || "G54",
        part_count: Math.max(1, Math.round(Number(document.getElementById("nestCount")?.value || 4))),
        sheet_width_mm: Math.max(20, Number(document.getElementById("nestSheetW")?.value || 400)),
        sheet_depth_mm: Math.max(20, Number(document.getElementById("nestSheetD")?.value || 300)),
        clearance_mm: Math.max(0, Number(document.getElementById("nestClearance")?.value || 12)),
        layout_mode: document.getElementById("nestLayout")?.value || "grid",
        output_mode: document.getElementById("nestOutputMode")?.value || "multi_wcs",
        consolidate_tools: Boolean(document.getElementById("nestConsolidate")?.checked),
        postprocessor: document.getElementById("postSelect")?.value || undefined,
      };
      state.nestCfg = { ...cfg };
      const nr = await apiJson(`/api/projects/${state.projectId}/nest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg),
      });
      state.nestingResult = nr;
      const resEl = document.getElementById("nestResultBox");
      if (resEl) {
        resEl.innerHTML = renderNestSummaryHtml(nr);
        bindLoadNested();
      }
      window.dispatchEvent(
        new CustomEvent("opencam:toast", {
          detail: `Nested ${nr.placed_parts} parts (${nr.utilization_pct}% util, saved ${nr.tool_changes_saved} TC)`,
        })
      );
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Nesting";
    }
  });
}

export async function renderOperationEditor() {
  const box = document.getElementById("opEditorBox");
  const setup = state.project?.setups?.find((s) => s.id === state.activeSetupId);
  const op = setup?.operations?.find((o) => o.id === state.selectedOpId);
  if (!op || !box) return;

  const toolOpts = (state.project.tools || [])
    .map((t) => `<option value="${t.id}" ${t.id === op.tool_id ? "selected" : ""}>T${String(t.number).padStart(2, "0")} — ${t.name}</option>`)
    .join("");

  const leadKeys = new Set([
    "entry_mode",
    "lead_in_type",
    "lead_out_type",
    "lead_in_radius_mm",
    "lead_out_radius_mm",
    "ramp_angle_deg",
    "helix_radius_mm",
    "helix_pitch_mm",
    "entry_x",
    "entry_y",
  ]);
  const editableKeys = Object.entries(op.params || {}).filter(
    ([k, v]) => !leadKeys.has(k) && (typeof v === "number" || typeof v === "string" || typeof v === "boolean")
  );
  const p = op.params || {};
  const entryMode = p.entry_mode || "plunge";
  const leadInType = p.lead_in_type || "none";
  const leadOutType = p.lead_out_type || "none";

  const paramRows = editableKeys
    .map(([k, v]) => {
      if (typeof v === "boolean") {
        return `<div class="form-row"><label>${k}</label><input type="checkbox" data-param="${k}" data-type="bool" ${v ? "checked" : ""} /></div>`;
      }
      const itype = typeof v === "number" ? "number" : "text";
      return `<div class="form-row"><label>${k}</label><input type="${itype}" step="any" data-param="${k}" data-type="${itype}" value="${v}" /></div>`;
    })
    .join("");

  box.innerHTML = `
    <div class="stat-card">
      <div class="form-row"><label>Name</label><input id="edOpName" type="text" value="${op.name}" /></div>
      <div class="form-row"><label>Kind</label><span class="mono">${op.kind}</span></div>
      <div class="form-row"><label>Enabled</label><input id="edOpEnabled" type="checkbox" ${op.enabled ? "checked" : ""} /></div>
      <div class="form-row"><label>Tool</label><select id="edOpTool">${toolOpts}</select></div>
    </div>
    <div id="powerMeterCard" class="stat-card mono" style="font-size:11px">Calculating Kienzle spindle load...</div>
    <div class="stat-card" id="leadInOutCard">
      <div style="font-weight:700;margin-bottom:6px">Entry / Lead-In &amp; Lead-Out</div>
      <div class="form-row"><label>Entry Mode</label>
        <select id="edEntryMode">
          <option value="plunge" ${entryMode === "plunge" ? "selected" : ""}>Plunge</option>
          <option value="ramp" ${entryMode === "ramp" ? "selected" : ""}>Ramp (zig-zag)</option>
          <option value="helix" ${entryMode === "helix" ? "selected" : ""}>Helix (spiral)</option>
          <option value="tangent_arc" ${entryMode === "tangent_arc" ? "selected" : ""}>Tangent Arc</option>
        </select>
      </div>
      <div class="form-row"><label>Lead-In</label>
        <select id="edLeadIn">
          <option value="none" ${leadInType === "none" ? "selected" : ""}>None</option>
          <option value="tangent_arc" ${leadInType === "tangent_arc" ? "selected" : ""}>Tangent Arc</option>
          <option value="linear" ${leadInType === "linear" ? "selected" : ""}>Linear</option>
          <option value="helical" ${leadInType === "helical" ? "selected" : ""}>Helical</option>
        </select>
      </div>
      <div class="form-row"><label>Lead-In R (mm)</label><input id="edLeadInR" type="number" step="0.2" min="0.2" value="${p.lead_in_radius_mm ?? 3.0}" /></div>
      <div class="form-row"><label>Lead-Out</label>
        <select id="edLeadOut">
          <option value="none" ${leadOutType === "none" ? "selected" : ""}>None</option>
          <option value="tangent_arc" ${leadOutType === "tangent_arc" ? "selected" : ""}>Tangent Arc</option>
          <option value="linear" ${leadOutType === "linear" ? "selected" : ""}>Linear</option>
        </select>
      </div>
      <div class="form-row"><label>Lead-Out R (mm)</label><input id="edLeadOutR" type="number" step="0.2" min="0.2" value="${p.lead_out_radius_mm ?? 3.0}" /></div>
      <div class="form-row"><label>Ramp Angle (deg)</label><input id="edRampDeg" type="number" step="0.5" min="0.5" max="30" value="${p.ramp_angle_deg ?? 3.0}" /></div>
      <div class="form-row"><label>Helix R / Pitch</label>
        <span class="mono" style="display:flex;gap:4px">
          <input id="edHelixR" type="number" step="0.2" min="0.2" value="${p.helix_radius_mm ?? 2.0}" style="width:58px" />
          <input id="edHelixPitch" type="number" step="0.2" min="0.1" value="${p.helix_pitch_mm ?? 1.5}" style="width:58px" />
        </span>
      </div>
      <div class="form-row"><label>Entry X / Y (mm)</label>
        <span class="mono" style="display:flex;gap:4px">
          <input id="edEntryX" type="number" step="0.5" placeholder="auto" value="${p.entry_x ?? ""}" style="width:58px" />
          <input id="edEntryY" type="number" step="0.5" placeholder="auto" value="${p.entry_y ?? ""}" style="width:58px" />
        </span>
      </div>
    </div>
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">Operation Parameters</div>
      ${paramRows || '<div style="color:#556171">Geometry-driven parameters</div>'}
    </div>
    <button id="btnApplyOp" class="btn btn-accent" style="width:100%">Apply &amp; Recalc Op</button>
  `;

  document.getElementById("btnApplyOp").addEventListener("click", async () => {
    const btn = document.getElementById("btnApplyOp");
    let pushed = false;
    try {
      const nextParams = { ...(op.params || {}) };
      box.querySelectorAll("[data-param]").forEach((inp) => {
        const k = inp.dataset.param;
        const t = inp.dataset.type;
        if (t === "bool") nextParams[k] = inp.checked;
        else if (t === "number") nextParams[k] = Number(inp.value);
        else nextParams[k] = inp.value;
      });
      nextParams.entry_mode = document.getElementById("edEntryMode")?.value || "plunge";
      nextParams.lead_in_type = document.getElementById("edLeadIn")?.value || "none";
      nextParams.lead_in_radius_mm = Number(document.getElementById("edLeadInR")?.value || 3.0);
      nextParams.lead_out_type = document.getElementById("edLeadOut")?.value || "none";
      nextParams.lead_out_radius_mm = Number(document.getElementById("edLeadOutR")?.value || 3.0);
      nextParams.ramp_angle_deg = Number(document.getElementById("edRampDeg")?.value || 3.0);
      nextParams.helix_radius_mm = Number(document.getElementById("edHelixR")?.value || 2.0);
      nextParams.helix_pitch_mm = Number(document.getElementById("edHelixPitch")?.value || 1.5);
      const exRaw = document.getElementById("edEntryX")?.value;
      const eyRaw = document.getElementById("edEntryY")?.value;
      if (exRaw !== "" && exRaw != null) nextParams.entry_x = Number(exRaw);
      else delete nextParams.entry_x;
      if (eyRaw !== "" && eyRaw != null) nextParams.entry_y = Number(eyRaw);
      else delete nextParams.entry_y;
      const updatedOp = {
        ...op,
        name: document.getElementById("edOpName").value,
        enabled: document.getElementById("edOpEnabled").checked,
        tool_id: document.getElementById("edOpTool").value,
        params: nextParams,
      };
      onBeforeMutateFn?.(`Edit op ${op.name}`);
      pushed = true;
      btn.disabled = true;
      btn.textContent = "Recalculating Op...";
      if (onRecalcOperationFn) {
        await onRecalcOperationFn(op.id, updatedOp);
      } else {
        Object.assign(op, updatedOp);
        await onSaveProjectFn?.();
      }
      btn.textContent = "Apply & Recalc Op";
      btn.disabled = false;
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(false);
      btn.textContent = "Apply & Recalc Op";
      btn.disabled = false;
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  // Live Kienzle cutting condition & spindle power calculation
  const tool = (state.project.tools || []).find((t) => t.id === op.tool_id);
  const meterEl = document.getElementById("powerMeterCard");
  if (tool && meterEl) {
    try {
      const calc = await apiJson("/api/cutting-calc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tool,
          material: setup.stock?.material || "steel_45",
          machine_key: state.project.machine_key || "haas_sl30",
          diameter_mm: setup.stock?.diameter || 35.0,
          ap_mm: Number(op.params?.depth_of_cut || op.params?.z_step || 2.0),
        }),
      });
      const pct = Math.min(100, calc.power_utilization_pct || 0);
      const cls = calc.spindle_overload ? "err-tag" : (pct > 80 ? "warn-tag" : "ok-tag");
      meterEl.innerHTML = `
        <div style="font-weight:700;margin-bottom:4px">Cutting Regime &amp; Spindle Power (${calc.material_key})</div>
        <div>Vc=${calc.surface_speed_m_min} m/min | S=${calc.rpm} RPM | F=${calc.feed_per_min} mm/min</div>
        <div>Fc=${calc.cutting_force_n} N | Q=${calc.mrr_cm3_min} cm³/min | Mt=${calc.torque_nm} Nm</div>
        <div class="${cls}">Power: ${calc.cutting_power_kw} / ${calc.spindle_power_limit_kw} kW (${calc.power_utilization_pct}%)</div>
        <div class="power-bar"><div class="power-fill ${calc.spindle_overload ? "over" : ""}" style="width:${pct}%"></div></div>
      `;
    } catch {
      meterEl.textContent = "Spindle power estimator unavailable.";
    }
  }
}

function _resolveToolHolder(tool) {
  if (!tool) return null;
  if (tool.holder_id) {
    const found = (state.holders || []).find((h) => h.id === tool.holder_id);
    if (found) return found;
  }
  return {
    id: "DEFAULT",
    name: tool.live_tool ? "Default Collet Chuck" : "Default Turret Block",
    taper: tool.live_tool ? "BT40" : "VDI30",
    gauge_length_mm: 55.0,
    body_diameter_mm: 42.0,
    collet_diameter_mm: 26.0,
    max_rpm: 12000,
  };
}

function _safePosNum(val, fallback, minVal = 0.01) {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.max(minVal, n) : fallback;
}

function _buildToolAssemblyPreviewHtml(tool) {
  if (!tool) return "";
  const holder = _resolveToolHolder(tool);
  const cat = String(tool.category || "endmill");
  const isTurning = ["turning_rough", "turning_finish", "grooving", "parting", "threading"].includes(cat);

  const d = _safePosNum(tool.diameter, 10, 0.3);
  const fluteL = _safePosNum(tool.flute_length, 24, 4);
  const oal = Math.max(fluteL + 10, _safePosNum(tool.overall_length, 65, 14));
  const gaugeL = _safePosNum(holder.gauge_length_mm, 55, 20);
  const bodyD = _safePosNum(holder.body_diameter_mm, 42, 16);
  const colletD = Math.min(bodyD, _safePosNum(holder.collet_diameter_mm, 26, 10));

  // Exposed stickout from collet face to tool tip
  const stickout = isTurning
    ? Math.max(18, Number(tool.holder_size || 25) * 1.4)
    : Math.max(fluteL + 6, Math.round(oal * 0.68 * 10) / 10);
  const totalReach = Math.round((gaugeL + stickout) * 10) / 10;
  const effD = isTurning ? Math.max(8, Number(tool.holder_size || 25)) : d;
  const ldRatio = stickout / Math.max(effD, 0.3);
  const isSlender = !isTurning && ldRatio > 5.0;

  // Compute uniform pixel scaling into 310x170 SVG viewport (vertical assembly: taper top -> tip bottom)
  const svgW = 310;
  const svgH = 170;
  const cx = 132;
  const taperH = 18;
  const topPad = 10;
  const botPad = 14;
  const availH = svgH - topPad - botPad - taperH;
  const availW = 148;
  const scale = Math.min(availH / Math.max(totalReach, 20), availW / Math.max(bodyD, d, 20));

  const yTaperTop = topPad;
  const yGaugeTop = yTaperTop + taperH;
  const colletH = Math.min(gaugeL * 0.32, 18);
  const bodyH = Math.max(6, gaugeL - colletH);
  const yBodyBot = yGaugeTop + bodyH * scale;
  const yColletBot = yGaugeTop + gaugeL * scale;
  const yTip = yColletBot + stickout * scale;
  const yFluteTop = Math.max(yColletBot, yTip - fluteL * scale);

  const rBody = Math.max(10, (bodyD * 0.5) * scale);
  const rCollet = Math.max(7, (colletD * 0.5) * scale);
  const rTool = Math.max(2.5, (effD * 0.5) * scale);
  const rTaperTop = Math.max(8, rBody * 0.52);
  const rTaperBot = Math.max(11, rBody * 0.88);

  const stickColor = isSlender ? "#b91c1c" : "#1b5e9f";
  const fluteColor = isSlender ? "#dc2626" : "#d97706";

  // Build category-specific tool tip geometry
  let toolShapeSvg = "";
  if (isTurning) {
    // Turning shank + diamond/grooving insert
    toolShapeSvg = `
      <rect x="${(cx - rTool).toFixed(1)}" y="${yColletBot.toFixed(1)}" width="${(rTool * 2).toFixed(1)}" height="${Math.max(4, yTip - yColletBot - 8).toFixed(1)}" fill="#cbd5e1" stroke="#334155" stroke-width="1" />
      <polygon points="${(cx - rTool * 0.8).toFixed(1)},${(yTip - 10).toFixed(1)} ${(cx + rTool * 0.9).toFixed(1)},${(yTip - 6).toFixed(1)} ${cx.toFixed(1)},${yTip.toFixed(1)}" fill="#d97706" stroke="#78350f" stroke-width="1" />
    `;
  } else {
    const shankH = Math.max(0, yFluteTop - yColletBot);
    const shankSvg = shankH > 0.5
      ? `<rect x="${(cx - rTool).toFixed(1)}" y="${yColletBot.toFixed(1)}" width="${(rTool * 2).toFixed(1)}" height="${shankH.toFixed(1)}" fill="#cbd5e1" stroke="#334155" stroke-width="0.9" />`
      : "";
    if (cat === "drill" || cat === "engraver") {
      const angRad = (Math.max(30, Math.min(160, Number(tool.tip_angle_deg || 118))) * Math.PI) / 360;
      const tipH = Math.min(Math.max(4, yTip - yFluteTop), rTool / Math.max(Math.tan(angRad), 0.25));
      const yConeTop = yTip - tipH;
      toolShapeSvg = `
        ${shankSvg}
        <rect x="${(cx - rTool).toFixed(1)}" y="${yFluteTop.toFixed(1)}" width="${(rTool * 2).toFixed(1)}" height="${Math.max(1, yConeTop - yFluteTop).toFixed(1)}" fill="${fluteColor}" fill-opacity="0.72" stroke="${stickColor}" stroke-width="1" />
        <polygon points="${(cx - rTool).toFixed(1)},${yConeTop.toFixed(1)} ${(cx + rTool).toFixed(1)},${yConeTop.toFixed(1)} ${cx.toFixed(1)},${yTip.toFixed(1)}" fill="${fluteColor}" stroke="#78350f" stroke-width="1" />
      `;
    } else if (cat === "ballmill") {
      const ballR = Math.min(rTool, Math.max(2, yTip - yFluteTop));
      const yCylBot = yTip - ballR;
      toolShapeSvg = `
        ${shankSvg}
        <rect x="${(cx - rTool).toFixed(1)}" y="${yFluteTop.toFixed(1)}" width="${(rTool * 2).toFixed(1)}" height="${Math.max(1, yCylBot - yFluteTop).toFixed(1)}" fill="${fluteColor}" fill-opacity="0.72" stroke="${stickColor}" stroke-width="1" />
        <path d="M ${(cx - rTool).toFixed(1)} ${yCylBot.toFixed(1)} A ${rTool.toFixed(1)} ${ballR.toFixed(1)} 0 0 0 ${(cx + rTool).toFixed(1)} ${yCylBot.toFixed(1)} Z" fill="${fluteColor}" stroke="#78350f" stroke-width="1" />
      `;
    } else {
      toolShapeSvg = `
        ${shankSvg}
        <rect x="${(cx - rTool).toFixed(1)}" y="${yFluteTop.toFixed(1)}" width="${(rTool * 2).toFixed(1)}" height="${Math.max(2, yTip - yFluteTop).toFixed(1)}" fill="${fluteColor}" fill-opacity="0.72" stroke="${stickColor}" stroke-width="1" />
      `;
    }
  }

  const dimX1 = cx + Math.max(rBody, rTool) + 18;
  const dimX2 = dimX1 + 56;
  const warnBanner = isSlender
    ? `<div id="toolLdWarning" class="tool-ld-warning">WARNING: Slender stickout L/D = ${ldRatio.toFixed(1)} &gt; 5.0 — high chatter &amp; deflection risk!</div>`
    : `<div id="toolLdWarning" class="tool-ld-ok">Rigid assembly: L/D = ${ldRatio.toFixed(1)} (&le; 5.0)</div>`;

  return `
    <div id="toolAssemblyPreview" class="tool-preview-card">
      <div class="tool-preview-head">
        <span>T${String(tool.number).padStart(2, "0")} Assembly Preview</span>
        <span class="badge">${escAttr(holder.taper)}</span>
      </div>
      <svg class="tool-preview-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Tool and holder assembly profile">
        <!-- Centerline -->
        <line x1="${cx}" y1="4" x2="${cx}" y2="${svgH - 4}" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="0.9" />
        <!-- Spindle Taper -->
        <polygon points="${(cx - rTaperTop).toFixed(1)},${yTaperTop.toFixed(1)} ${(cx + rTaperTop).toFixed(1)},${yTaperTop.toFixed(1)} ${(cx + rTaperBot).toFixed(1)},${yGaugeTop.toFixed(1)} ${(cx - rTaperBot).toFixed(1)},${yGaugeTop.toFixed(1)}" fill="#e2e8f0" stroke="#334155" stroke-width="1" />
        <!-- Holder Body -->
        <rect x="${(cx - rBody).toFixed(1)}" y="${yGaugeTop.toFixed(1)}" width="${(rBody * 2).toFixed(1)}" height="${(yBodyBot - yGaugeTop).toFixed(1)}" rx="1" fill="#cbd5e1" stroke="#334155" stroke-width="1.1" />
        <!-- Collet Nut -->
        <rect x="${(cx - rCollet).toFixed(1)}" y="${yBodyBot.toFixed(1)}" width="${(rCollet * 2).toFixed(1)}" height="${Math.max(4, yColletBot - yBodyBot).toFixed(1)}" rx="1" fill="#e3ecf6" stroke="#1b5e9f" stroke-width="1" />
        <!-- Cutting Tool -->
        ${toolShapeSvg}
        <!-- Dimension: Gauge Length -->
        <line x1="${dimX1.toFixed(1)}" y1="${yGaugeTop.toFixed(1)}" x2="${dimX1.toFixed(1)}" y2="${yColletBot.toFixed(1)}" stroke="#475569" stroke-width="1" />
        <line x1="${(dimX1 - 4).toFixed(1)}" y1="${yGaugeTop.toFixed(1)}" x2="${(dimX1 + 4).toFixed(1)}" y2="${yGaugeTop.toFixed(1)}" stroke="#475569" stroke-width="1" />
        <line x1="${(dimX1 - 4).toFixed(1)}" y1="${yColletBot.toFixed(1)}" x2="${(dimX1 + 4).toFixed(1)}" y2="${yColletBot.toFixed(1)}" stroke="#475569" stroke-width="1" />
        <text x="${(dimX1 + 5).toFixed(1)}" y="${((yGaugeTop + yColletBot) * 0.5 + 3).toFixed(1)}" fill="#1c2430" font-size="9.5" font-family="monospace">G=${gaugeL.toFixed(0)}</text>
        <!-- Dimension: Stickout -->
        <line x1="${dimX1.toFixed(1)}" y1="${yColletBot.toFixed(1)}" x2="${dimX1.toFixed(1)}" y2="${yTip.toFixed(1)}" stroke="${stickColor}" stroke-width="1.2" />
        <line x1="${(dimX1 - 4).toFixed(1)}" y1="${yTip.toFixed(1)}" x2="${(dimX1 + 4).toFixed(1)}" y2="${yTip.toFixed(1)}" stroke="${stickColor}" stroke-width="1.2" />
        <text x="${(dimX1 + 5).toFixed(1)}" y="${((yColletBot + yTip) * 0.5 + 3).toFixed(1)}" fill="${stickColor}" font-size="9.5" font-family="monospace">L=${stickout.toFixed(1)}</text>
        <!-- Dimension: Total Reach -->
        <line x1="${dimX2.toFixed(1)}" y1="${yGaugeTop.toFixed(1)}" x2="${dimX2.toFixed(1)}" y2="${yTip.toFixed(1)}" stroke="#64748b" stroke-width="0.9" stroke-dasharray="2 2" />
        <text x="${(dimX2 + 4).toFixed(1)}" y="${((yGaugeTop + yTip) * 0.5 + 3).toFixed(1)}" fill="#475569" font-size="9" font-family="monospace">Tot ${totalReach.toFixed(0)}</text>
        <!-- Left Labels: Taper / Body / Tool D -->
        <text x="6" y="${(yGaugeTop - 4).toFixed(1)}" fill="#475569" font-size="9" font-family="monospace">${escAttr(holder.taper)}</text>
        <text x="6" y="${((yGaugeTop + yBodyBot) * 0.5 + 3).toFixed(1)}" fill="#1c2430" font-size="9" font-family="monospace">Ø${bodyD.toFixed(0)}</text>
        <text x="6" y="${((yColletBot + yTip) * 0.5 + 3).toFixed(1)}" fill="#92400e" font-size="9.5" font-family="monospace">D${effD.toFixed(1)}</text>
      </svg>
      <div class="tool-preview-metrics mono">
        <span>Holder: <strong>${escAttr(holder.name)}</strong></span>
        <span>Flute: ${fluteL.toFixed(1)} mm</span>
        <span>Stickout: ${stickout.toFixed(1)} mm</span>
        <span>L/D: <strong>${ldRatio.toFixed(2)}</strong></span>
      </div>
      ${warnBanner}
    </div>
  `;
}

export function renderToolTable() {
  const box = document.getElementById("toolTableBox");
  const tools = state.project?.tools || [];
  if (!box || !tools.length) return;
  const selIdx = Math.max(0, Math.min(tools.length - 1, Number(state.selectedToolIdx || 0)));
  state.selectedToolIdx = selIdx;

  const holderOpts = (hid) =>
    `<option value="">-- default --</option>` +
    (state.holders || [])
      .map((h) => `<option value="${escAttr(h.id)}" ${hid === h.id ? "selected" : ""}>${escAttr(h.taper)}: ${escAttr(h.name)}</option>`)
      .join("");

  box.innerHTML = `
    <div id="toolPreviewSlot">${_buildToolAssemblyPreviewHtml(tools[selIdx])}</div>
    ${tools
      .map(
        (t, idx) => `
      <div class="tool-row ${idx === selIdx ? "selected-tool" : ""}" data-tidx="${idx}">
        <div class="tool-row-head">
          <span>T${String(t.number).padStart(2, "0")} — ${escAttr(t.name)}</span>
          <span class="badge">${escAttr(t.category)}</span>
        </div>
        <div class="tool-fields mono">
          <label>D (mm)<input type="number" step="0.1" data-tf="diameter" value="${t.diameter}" /></label>
          <label>Re (mm)<input type="number" step="0.05" data-tf="nose_radius" value="${t.nose_radius}" /></label>
          <label>Flute L<input type="number" step="1" data-tf="flute_length" value="${t.flute_length ?? 30}" /></label>
          <label>OAL (mm)<input type="number" step="1" data-tf="overall_length" value="${t.overall_length ?? 65}" /></label>
          <label>Vc (m/min)<input type="number" step="5" data-tf="default_vc" value="${t.default_vc}" /></label>
          <label>Feed<input type="number" step="0.01" data-tf="default_feed" value="${t.default_feed}" /></label>
        </div>
        <div class="form-row" style="margin-top:5px;margin-bottom:0">
          <label>Holder</label>
          <select data-th="${idx}" style="width:185px">${holderOpts(t.holder_id)}</select>
        </div>
      </div>`
      )
      .join("")}
    <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap">
      <button id="btnApplyTools" class="btn btn-accent" style="flex:1">Apply &amp; Recalc</button>
      <button id="btnSaveUserLib" class="btn btn-ghost" title="Persist tools to User Library">Save to Library</button>
      <label class="btn btn-ghost file-btn" title="Import CSV, JSON, or ISO 13399 XML tool catalog">
        Import Tools
        <input id="toolCatalogUpload" type="file" accept=".csv,.json,.xml" hidden />
      </label>
      <label class="btn btn-ghost file-btn" title="Import CSV, JSON, or ISO 13399 XML tool holder catalog">
        Import Holders
        <input id="holderCatalogUpload" type="file" accept=".csv,.json,.xml" hidden />
      </label>
    </div>
  `;

  const refreshPreview = (idx) => {
    state.selectedToolIdx = idx;
    box.querySelectorAll(".tool-row").forEach((r) => {
      r.classList.toggle("selected-tool", Number(r.dataset.tidx) === idx);
    });
    const row = box.querySelector(`.tool-row[data-tidx="${idx}"]`);
    const baseTool = tools[idx];
    if (!row || !baseTool) return;
    const draft = { ...baseTool };
    row.querySelectorAll("[data-tf]").forEach((inp) => {
      const v = Number(inp.value);
      if (Number.isFinite(v) && v > 0) draft[inp.dataset.tf] = v;
    });
    const hSel = row.querySelector(`[data-th="${idx}"]`);
    if (hSel) draft.holder_id = hSel.value || null;
    const slot = document.getElementById("toolPreviewSlot");
    if (slot) slot.innerHTML = _buildToolAssemblyPreviewHtml(draft);
  };

  box.querySelectorAll(".tool-row").forEach((row) => {
    const idx = Number(row.dataset.tidx);
    row.addEventListener("click", () => refreshPreview(idx));
    row.querySelectorAll("input, select").forEach((el) => {
      el.addEventListener("input", () => refreshPreview(idx));
      el.addEventListener("change", () => refreshPreview(idx));
    });
  });

  document.getElementById("btnApplyTools").addEventListener("click", async () => {
    const btn = document.getElementById("btnApplyTools");
    let pushed = false;
    try {
      const updates = collectValidatedToolUpdates(box);
      onBeforeMutateFn?.("Update tools & holders");
      pushed = true;
      applyValidatedToolUpdates(updates);
      btn.textContent = "Recalculating...";
      await onSaveProjectFn?.();
      btn.textContent = "Applied!";
      setTimeout(() => { btn.textContent = "Apply & Recalc"; }, 1200);
    } catch (err) {
      if (pushed) onRollbackMutateFn?.(true);
      btn.textContent = "Apply & Recalc";
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("btnSaveUserLib").addEventListener("click", async () => {
    const btn = document.getElementById("btnSaveUserLib");
    try {
      syncToolInputs(box);
      btn.disabled = true;
      await apiJson("/api/libraries/tools/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.project.tools),
      });
      btn.textContent = "Saved!";
      setTimeout(() => {
        btn.textContent = "Save to Library";
        btn.disabled = false;
      }, 1400);
    } catch (err) {
      btn.disabled = false;
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    }
  });

  document.getElementById("toolCatalogUpload")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      const res = await apiJson("/api/libraries/tools/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content, format: "auto", merge: true, strict: false }),
      });
      if (state.project && Array.isArray(res.tools) && res.tools.length) {
        onBeforeMutateFn?.("Import tool catalog");
        const byId = new Map((state.project.tools || []).map((t) => [t.id, t]));
        for (const t of res.tools) byId.set(t.id, t);
        state.project.tools = Array.from(byId.values());
        renderToolTable();
        renderOperationEditor();
      }
      const msg = `Imported ${res.imported_count} tool(s) (${res.detected_format})${res.skipped_count ? `, skipped ${res.skipped_count}` : ""}`;
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: msg }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    } finally {
      e.target.value = "";
    }
  });

  document.getElementById("holderCatalogUpload")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      const res = await apiJson("/api/libraries/holders/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content, format: "auto", merge: true, strict: false }),
      });
      if (Array.isArray(res.library_holders)) {
        state.holders = res.library_holders;
        renderToolTable();
      }
      const msg = `Imported ${res.imported_count} holder(s) (${res.detected_format})${res.skipped_count ? `, skipped ${res.skipped_count}` : ""}`;
      window.dispatchEvent(new CustomEvent("opencam:toast", { detail: msg }));
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
    } finally {
      e.target.value = "";
    }
  });
}

function collectValidatedToolUpdates(box) {
  const updates = [];
  const allowZeroFields = new Set(["nose_radius"]);
  box.querySelectorAll(".tool-row").forEach((row) => {
    const idx = Number(row.dataset.tidx);
    const t = state.project.tools[idx];
    if (!t) return;
    const fields = {};
    row.querySelectorAll("[data-tf]").forEach((inp) => {
      const key = inp.dataset.tf;
      const raw = String(inp.value ?? "").trim();
      const v = Number(raw);
      const minOk = allowZeroFields.has(key) ? v >= 0 : v > 0;
      if (raw === "" || !Number.isFinite(v) || !minOk) {
        throw new Error(
          `Invalid value for T${String(t.number).padStart(2, "0")} ${key}: must be ${allowZeroFields.has(key) ? ">= 0" : "> 0"}`
        );
      }
      fields[key] = v;
    });
    const hSel = row.querySelector(`[data-th="${idx}"]`);
    updates.push({ idx, fields, holder_id: hSel ? (hSel.value || null) : t.holder_id });
  });
  return updates;
}

function applyValidatedToolUpdates(updates) {
  for (const u of updates) {
    const t = state.project.tools[u.idx];
    if (!t) continue;
    Object.assign(t, u.fields);
    t.holder_id = u.holder_id;
  }
}

function syncToolInputs(box) {
  applyValidatedToolUpdates(collectValidatedToolUpdates(box));
}

function _renderRotaryAxisBar(label, minVal, maxVal, limMin, limMax) {
  const span = Math.max(limMax - limMin, 1e-3);
  const exceeded = minVal < limMin - 1e-3 || maxVal > limMax + 1e-3;
  const leftPct = Math.max(0, Math.min(100, ((minVal - limMin) / span) * 100));
  const rightPct = Math.max(leftPct + 1.5, Math.min(100, ((maxVal - limMin) / span) * 100));
  const cls = exceeded ? "err-tag" : "ok-tag";
  return `
    <div class="axis-bar-row mono">
      <div class="axis-bar-head">
        <span><strong>${label}</strong> [${minVal.toFixed(1)}° .. ${maxVal.toFixed(1)}°]</span>
        <span class="${cls}">Limit [${limMin}°, ${limMax}°]</span>
      </div>
      <div class="axis-bar-track">
        <div class="axis-bar-fill ${exceeded ? "over" : ""}" style="left:${leftPct}%;width:${Math.min(100 - leftPct, rightPct - leftPct)}%"></div>
      </div>
    </div>
  `;
}

function _renderMultichannelGantt(gantt) {
  if (!gantt || !gantt.is_multichannel) return "";
  const totalT = Math.max(Number(gantt.parallel_cycle_time_sec || 0), 0.1);
  const segs = gantt.segments || [];
  const barriers = gantt.sync_barriers || [];
  const hits = gantt.interferences || [];

  const renderLane = (chNum, title) => {
    const chSegs = segs.filter((s) => Number(s.channel) === chNum);
    const bars = chSegs
      .map((s, sIdx) => {
        const tStart = Number(s.t_start || 0);
        const tEnd = Number(s.t_end || tStart);
        const tMid = 0.5 * (tStart + tEnd);
        const leftPct = Math.max(0, Math.min(100, (tStart / totalT) * 100));
        const widthPct = Math.max(0.8, Math.min(100 - leftPct, (Number(s.duration_sec) / totalT) * 100));
        const tip = `${title} ${s.kind}: ${s.label || s.op_name} (${tStart.toFixed(2)}s - ${tEnd.toFixed(2)}s) — click to inspect 3D`;
        return `<div class="gantt-seg gantt-${escAttr(s.kind)}" data-ch="${chNum}" data-seg-idx="${sIdx}" data-op-id="${escAttr(s.op_id)}" data-t-start="${tStart.toFixed(4)}" data-t-end="${tEnd.toFixed(4)}" data-t-mid="${tMid.toFixed(4)}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%" title="${escAttr(tip)}"></div>`;
      })
      .join("");
    const bLines = barriers
      .map((b) => {
        const xPct = Math.max(0, Math.min(100, (Number(b.t_release) / totalT) * 100));
        return `<div class="gantt-barrier ${b.matched ? "" : "unmatched"}" style="left:${xPct.toFixed(2)}%" title="SYNC ${escAttr(b.sync_code)} @ ${Number(b.t_release).toFixed(2)}s"></div>`;
      })
      .join("");
    const hitMarks = hits
      .map((h, hIdx) => {
        const tStart = Number(h.t_sec || 0);
        const tEnd = Number(h.t_end_sec || tStart);
        const tMid = 0.5 * (tStart + tEnd);
        const lPct = Math.max(0, Math.min(100, (tStart / totalT) * 100));
        const wPct = Math.max(1.5, Math.min(100 - lPct, ((tEnd - tStart) / totalT) * 100));
        return `<div class="gantt-hit" data-hit-idx="${hIdx}" data-t-mid="${tMid.toFixed(4)}" style="left:${lPct.toFixed(2)}%;width:${wPct.toFixed(2)}%" title="${escAttr(h.message)} — click to jump 3D"></div>`;
      })
      .join("");
    return `
      <div class="gantt-lane">
        <div class="gantt-lane-lbl mono">${escAttr(title)}</div>
        <div class="gantt-track">${bars}${bLines}${hitMarks}<div class="gantt-playhead" style="left:0%"></div></div>
      </div>
    `;
  };

  const statusCls = gantt.interference_free ? "ok-tag" : "err-tag";
  const statusTxt = gantt.interference_free
    ? "0 turret interferences"
    : `${hits.length} TURRET_TO_TURRET_COLLISION`;

  return `
    <div id="multichannelGanttCard" class="stat-card gantt-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <strong>Dual-Turret Gantt (CH1 / CH2)</strong>
        <span class="pill mono">${Number(gantt.speedup_ratio || 1).toFixed(2)}x speedup</span>
      </div>
      <div class="mono" style="font-size:11px;margin-bottom:6px">
        <div>Parallel: <strong>${Number(gantt.parallel_cycle_time_sec).toFixed(2)} s</strong> | Serial: ${Number(gantt.serial_cycle_time_sec).toFixed(2)} s (saved ${Number(gantt.time_saved_sec).toFixed(2)} s)</div>
        <div>CH1 util: ${Number(gantt.ch1_utilization_pct).toFixed(0)}% (wait ${Number(gantt.ch1_wait_sec).toFixed(2)}s) | CH2 util: ${Number(gantt.ch2_utilization_pct).toFixed(0)}% (wait ${Number(gantt.ch2_wait_sec).toFixed(2)}s)</div>
        <div>Barriers: ${barriers.length} | <span class="${statusCls}">${escAttr(statusTxt)}</span></div>
      </div>
      <div id="ganttTimeReadout" class="gantt-time-readout mono">Click any Gantt segment to jump 3D dual-turret &amp; sub-spindle</div>
      ${renderLane(1, "CH1")}
      ${renderLane(2, "CH2")}
      <div class="gantt-axis mono">
        <span>0.0s</span>
        <span>${(totalT * 0.5).toFixed(1)}s</span>
        <span>${totalT.toFixed(1)}s</span>
      </div>
      <div class="gantt-legend mono">
        <span><i class="gantt-dot gantt-cut"></i>Cut</span>
        <span><i class="gantt-dot gantt-rapid"></i>Rapid</span>
        <span><i class="gantt-dot gantt-wait"></i>WAITM</span>
        <span><i class="gantt-dot gantt-subspindle"></i>Sub-Spindle</span>
        <span><i class="gantt-dot gantt-hit"></i>Collision</span>
      </div>
    </div>
  `;
}

function _renderFeedOptCard(fo) {
  if (!fo || !fo.enabled) return "";
  const delta = Number(fo.estimated_time_delta_sec || 0);
  const deltaSign = delta > 0 ? "+" : "";
  return `
    <div id="feedOptCard" class="stat-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
        <strong>Intelligent Feedrate Optimization</strong>
        <span class="pill mono ok-tag">ACTIVE</span>
      </div>
      <div class="mono" style="font-size:11px">
        <div>Corners decelerated: <strong>${Number(fo.corners_decelerated || 0)}</strong> | Small arcs comp.: <strong>${Number(fo.arcs_compensated || 0)}</strong></div>
        <div>Air-cuts accelerated: <strong>${Number(fo.air_cuts_accelerated || 0)}</strong> | Lead-in/out: <strong>${Number(fo.lead_moves_modulated || 0)}</strong></div>
        <div>Cycle delta: <strong>${deltaSign}${delta.toFixed(2)} s</strong> (${Number(fo.original_time_sec || 0).toFixed(1)}s &rarr; ${Number(fo.optimized_time_sec || 0).toFixed(1)}s)</div>
        <div>Peak engagement reduction: <span class="ok-tag">-${Number(fo.peak_engagement_reduction_pct || 0).toFixed(1)}%</span></div>
      </div>
    </div>
  `;
}

function _renderEconomicsCard(econ) {
  if (!econ) return "";
  const curRaw = String(econ.currency || state.econCurrency || "USD").toUpperCase();
  const cur = escAttr(curRaw);
  const curOpts = ["USD", "EUR", "RUB"]
    .map((c) => `<option value="${c}" ${curRaw === c ? "selected" : ""}>${c}</option>`)
    .join("");
  const bd = econ.cost_breakdown_pct || {};
  const toolsRows = (econ.tools || [])
    .slice(0, 8)
    .map((t) => {
      const ppe = Number(t.parts_per_edge || 0);
      const ppeStr = ppe >= 9999 ? "&gt;9999" : String(ppe);
      const cls = t.warning ? "warn-tag" : "";
      return `
        <tr>
          <td class="mono">${escAttr(t.tool_code)}</td>
          <td class="${cls}">${Number(t.effective_tool_life_min || 0).toFixed(1)}m</td>
          <td><strong>${ppeStr}</strong></td>
          <td>${Number(t.tool_cost_per_part || 0).toFixed(2)} ${cur}</td>
        </tr>`;
    })
    .join("");
  return `
    <div id="economicsCard" class="stat-card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
        <strong>Taylor Tool Life &amp; Cost Estimator</strong>
        <span class="pill mono">${cur}</span>
      </div>
      <div class="econ-inputs">
        <label class="mono">Batch <input id="econBatchInput" type="number" min="1" max="1000000" step="10" value="${Number(econ.batch_size || state.econBatchSize || 100)}" /></label>
        <label class="mono">Rate/h <input id="econRateInput" type="number" min="1" step="5" value="${Number(state.econMachineRate || 65)}" /></label>
        <label class="mono">Curr <select id="econCurrencySelect" title="Cost Currency">${curOpts}</select></label>
        <button id="btnRefreshEcon" type="button" class="mini-btn">Recalc</button>
      </div>
      <div class="mono" style="font-size:11px;margin-top:6px">
        <div><strong>1 Part:</strong> <span class="ok-tag">${Number(econ.total_cost_per_part || 0).toFixed(2)} ${cur}</span> | <strong>Batch (${Number(econ.batch_size || 1)}):</strong> ${Number(econ.total_batch_cost || 0).toFixed(2)} ${cur}</div>
        <div>Stock: ${escAttr(econ.material_key)} (${Number(econ.stock_mass_kg || 0).toFixed(3)} kg @ ${Number(econ.material_price_per_kg || 0).toFixed(2)} ${cur}/kg)</div>
        <div>Cycle: ${Number(econ.total_cycle_time_sec_per_part || 0).toFixed(1)}s/part | Batch time: ${Number(econ.total_batch_time_hours || 0).toFixed(2)} h</div>
        <div>Breakdown: Mach ${Number(bd.machine || 0)}% | Mat ${Number(bd.material || 0)}% | Tool ${Number(bd.tooling || 0)}% | Setup ${Number(bd.setup || 0)}%</div>
      </div>
      ${
        toolsRows
          ? `<table class="econ-table mono"><thead><tr><th>Tool</th><th>T (min)</th><th>Pcs/Edge</th><th>Cost/Pc</th></tr></thead><tbody>${toolsRows}</tbody></table>`
          : ""
      }
    </div>
  `;
}

export function renderSimReport() {
  const sim = state.simPayload;
  if (!sim) return;
  const dro = document.getElementById("droCollision");
  dro.textContent = sim.collision_free ? "COLLISION-FREE" : `${sim.collisions.length} ISSUES`;
  dro.classList.remove("stale");
  dro.classList.toggle("error", !sim.collision_free);

  const frames = sim.frames || [];
  let rotaryHtml = "";
  if (frames.length) {
    let aMin = Infinity, aMax = -Infinity, bMin = Infinity, bMax = -Infinity, cMin = Infinity, cMax = -Infinity;
    for (const f of frames) {
      const a = Number(f.a || 0);
      const b = Number(f.b || 0);
      const c = f.is_polar ? 0 : Number(f.c || 0);
      if (a < aMin) aMin = a;
      if (a > aMax) aMax = a;
      if (b < bMin) bMin = b;
      if (b > bMax) bMax = b;
      if (c < cMin) cMin = c;
      if (c > cMax) cMax = c;
    }
    const hasRotaryMotion =
      sim.is_5axis ||
      Math.abs(aMin) > 1e-3 || Math.abs(aMax) > 1e-3 ||
      Math.abs(bMin) > 1e-3 || Math.abs(bMax) > 1e-3 ||
      Math.abs(cMin) > 1e-3 || Math.abs(cMax) > 1e-3;
    const lim = sim.axis_limits;
    if (hasRotaryMotion && lim) {
      rotaryHtml = `
        <div class="stat-card">
          <div><strong>Rotary Envelope &amp; Axis Limits (${sim.is_5axis ? "5-Axis" : "C-Axis"}):</strong></div>
          ${_renderRotaryAxisBar("A", aMin, aMax, lim.a_min, lim.a_max)}
          ${_renderRotaryAxisBar("B", bMin, bMax, lim.b_min, lim.b_max)}
          <div class="axis-bar-row mono">
            <div class="axis-bar-head">
              <span><strong>C</strong> [${cMin.toFixed(1)}° .. ${cMax.toFixed(1)}°]</span>
              <span class="ok-tag">${lim.c_continuous ? "Continuous 360°" : "Indexed [-360°, 360°]"}</span>
            </div>
          </div>
        </div>
      `;
    }
  }

  const collHtml = sim.collisions.length
    ? sim.collisions
        .map((c, idx) => {
          const isLimit = c.code === "ROTARY_LIMIT_EXCEEDED";
          const fStart = Number(c.frame_index ?? c.block_index ?? 0);
          const fEnd = Number(c.frame_end_index ?? fStart);
          const rangeLabel = fEnd > fStart ? `Frames ${fStart + 1}-${fEnd + 1}` : `Frame ${fStart + 1}`;
          return `
            <div class="stat-card issue-card ${isLimit ? "issue-limit" : ""}" data-issue-idx="${idx}" title="Click to jump 3D viewport to this issue">
              <div class="issue-card-head">
                <span class="${isLimit ? "warn-tag" : "err-tag"}">${escAttr(c.code)}</span>
                <span class="pill mono">${rangeLabel}</span>
              </div>
              <div>(${escAttr(c.operation_id)}) ${escAttr(c.message)}</div>
              <div class="mono" style="font-size:10px;color:#556171;margin-top:3px">
                XYZ (${Number(c.x || 0).toFixed(2)}, ${Number(c.y || 0).toFixed(2)}, ${Number(c.z || 0).toFixed(2)}) — click to inspect 3D
              </div>
            </div>
          `;
        })
        .join("")
    : `<div class="stat-card"><span class="ok-tag">PASS — 0 collisions detected</span> (Dexel/Voxel IPW, Rotary Limits &amp; Rust BVH Fixture/Holder clearance verified)</div>`;

  const dev = sim.deviation_map;
  const devHtml = dev
    ? `<div class="stat-card">
        <div><strong>Deviation Map (±${dev.tolerance_mm} mm):</strong></div>
        <div><strong>In-Tolerance:</strong> <span class="ok-tag">${dev.in_tolerance_percent}%</span> (${dev.in_tolerance_count} / ${dev.vertex_count})</div>
        <div><strong>Max Gouge:</strong> <span class="${dev.max_gouge_mm > dev.tolerance_mm ? "err-tag" : "ok-tag"}">${dev.max_gouge_mm} mm</span> (${dev.gouge_count} verts)</div>
        <div><strong>Max Rest Stock:</strong> ${dev.max_rest_mm} mm (${dev.rest_count} verts)</div>
      </div>`
    : "";

  const ganttHtml = _renderMultichannelGantt(state.ganttPayload || sim.multichannel_gantt);
  const feedOptHtml = _renderFeedOptCard(state.feedOptStats);
  const econHtml = _renderEconomicsCard(state.economicsPayload);
  const box = document.getElementById("simReportBox");
  box.innerHTML = `
    <div class="stat-card">
      <div><strong>Engine:</strong> ${sim.engine}</div>
      <div><strong>Initial Stock:</strong> ${(sim.initial_volume_mm3 / 1000).toFixed(2)} cm³</div>
      <div><strong>Material Removed:</strong> ${(sim.removed_volume_mm3 / 1000).toFixed(2)} cm³ (${sim.removal_percent}%)</div>
      <div><strong>Final Part Volume:</strong> ${(sim.final_volume_mm3 / 1000).toFixed(2)} cm³</div>
      <div><strong>Simulation Frames:</strong> ${frames.length}</div>
    </div>
    ${feedOptHtml}
    ${econHtml}
    ${ganttHtml}
    ${rotaryHtml}
    ${devHtml}
    ${collHtml}
  `;

  const triggerEconRefresh = async () => {
    const bVal = Math.max(1, Math.round(Number(box.querySelector("#econBatchInput")?.value || 100)));
    const rVal = Math.max(1, Number(box.querySelector("#econRateInput")?.value || 65));
    const cVal = String(box.querySelector("#econCurrencySelect")?.value || state.econCurrency || "USD").toUpperCase();
    state.econBatchSize = bVal;
    state.econMachineRate = rVal;
    state.econCurrency = cVal;
    if (onRefreshEconomicsFn) {
      await onRefreshEconomicsFn(bVal, rVal, cVal);
    }
  };

  box.querySelector("#btnRefreshEcon")?.addEventListener("click", triggerEconRefresh);
  box.querySelector("#econCurrencySelect")?.addEventListener("change", triggerEconRefresh);
  box.querySelector("#econBatchInput")?.addEventListener("change", triggerEconRefresh);
  box.querySelector("#econRateInput")?.addEventListener("change", triggerEconRefresh);

  box.querySelectorAll(".issue-card").forEach((card) => {
    card.addEventListener("click", () => {
      const idx = Number(card.dataset.issueIdx);
      const issue = sim.collisions[idx];
      if (issue && onJumpToCollisionFn) onJumpToCollisionFn(issue, idx);
    });
  });

  box.querySelectorAll(".gantt-seg").forEach((segEl) => {
    segEl.addEventListener("click", () => {
      box.querySelectorAll(".gantt-seg").forEach((el) => el.classList.remove("active-gantt-seg"));
      segEl.classList.add("active-gantt-seg");
      const tMid = Number(segEl.dataset.tMid || 0);
      if (onJumpToGanttTimeFn) {
        onJumpToGanttTimeFn(tMid, {
          opId: segEl.dataset.opId || "",
          channel: Number(segEl.dataset.ch || 1),
          tStart: Number(segEl.dataset.tStart || 0),
          tEnd: Number(segEl.dataset.tEnd || 0),
        });
      }
    });
  });

  box.querySelectorAll(".gantt-hit").forEach((hitEl) => {
    hitEl.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const tMid = Number(hitEl.dataset.tMid || 0);
      if (onJumpToGanttTimeFn) onJumpToGanttTimeFn(tMid, null);
    });
  });
}
