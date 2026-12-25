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

function escAttr(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function initPanels({ onSelectSetup, onSaveProject, onRecalcOperation, onJumpToCollision }) {
  onSelectSetupFn = onSelectSetup;
  onSaveProjectFn = onSaveProject;
  onRecalcOperationFn = onRecalcOperation;
  onJumpToCollisionFn = onJumpToCollision || null;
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

  const list = document.getElementById("opList");
  list.innerHTML = specOps
    .map((op) => {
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
            <span class="op-name" title="${escAttr(op.name)}">${escAttr(op.name)}</span>
          </div>
          <span class="op-controls">
            ${isExp ? '<span class="badge badge-exp">EXP</span>' : ""}
            <span class="badge ${isLive ? "badge-live" : ""}">T${String(tnum).padStart(2, "0")}${isPolar ? " C" : ""}</span>
            <button type="button" class="op-recalc-btn" data-op-id="${escAttr(op.id)}" title="Recalculate this operation only">↻</button>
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

  list.querySelectorAll(".op-toggle").forEach((chk) => {
    chk.addEventListener("click", (ev) => ev.stopPropagation());
    chk.addEventListener("change", async (ev) => {
      ev.stopPropagation();
      const opId = chk.dataset.opId;
      const target = specOps.find((o) => o.id === opId);
      if (!target) return;
      const updated = { ...target, enabled: chk.checked, params: { ...(target.params || {}) } };
      chk.disabled = true;
      try {
        if (onRecalcOperationFn) {
          await onRecalcOperationFn(opId, updated);
        } else {
          target.enabled = chk.checked;
          await onSaveProjectFn?.();
        }
      } catch (err) {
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
      document.querySelector('.rtab[data-tab="opedit"]')?.click();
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
    <button id="btnApplySetup" class="btn btn-accent" style="width:100%">Apply Setup &amp; Recalculate</button>
  `;

  renderStockFields(setup.stock.kind);
  document.getElementById("cfgStockKind").addEventListener("change", (e) => {
    renderStockFields(e.target.value);
  });

  document.getElementById("btnApplySetup").addEventListener("click", async () => {
    try {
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
      await onSelectSetupFn?.(state.activeSetupId);
    } catch (err) {
      window.dispatchEvent(new CustomEvent("opencam:error", { detail: err?.message || String(err) }));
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

  const editableKeys = Object.entries(op.params || {}).filter(
    ([, v]) => typeof v === "number" || typeof v === "string" || typeof v === "boolean"
  );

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
    <div class="stat-card">
      <div style="font-weight:700;margin-bottom:6px">Operation Parameters</div>
      ${paramRows || '<div style="color:#8fa1b5">Geometry-driven parameters</div>'}
    </div>
    <button id="btnApplyOp" class="btn btn-accent" style="width:100%">Apply &amp; Recalc Op</button>
  `;

  document.getElementById("btnApplyOp").addEventListener("click", async () => {
    const btn = document.getElementById("btnApplyOp");
    try {
      const nextParams = { ...(op.params || {}) };
      box.querySelectorAll("[data-param]").forEach((inp) => {
        const k = inp.dataset.param;
        const t = inp.dataset.type;
        if (t === "bool") nextParams[k] = inp.checked;
        else if (t === "number") nextParams[k] = Number(inp.value);
        else nextParams[k] = inp.value;
      });
      const updatedOp = {
        ...op,
        name: document.getElementById("edOpName").value,
        enabled: document.getElementById("edOpEnabled").checked,
        tool_id: document.getElementById("edOpTool").value,
        params: nextParams,
      };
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

export function renderToolTable() {
  const box = document.getElementById("toolTableBox");
  const tools = state.project?.tools || [];
  if (!box || !tools.length) return;
  const holderOpts = (hid) =>
    `<option value="">-- default --</option>` +
    (state.holders || [])
      .map((h) => `<option value="${h.id}" ${hid === h.id ? "selected" : ""}>${h.taper}: ${h.name}</option>`)
      .join("");

  box.innerHTML = `
    ${tools
      .map(
        (t, idx) => `
      <div class="tool-row" data-tidx="${idx}">
        <div class="tool-row-head">
          <span>T${String(t.number).padStart(2, "0")} — ${t.name}</span>
          <span class="badge">${t.category}</span>
        </div>
        <div class="tool-fields mono">
          <label>D (mm)<input type="number" step="0.1" data-tf="diameter" value="${t.diameter}" /></label>
          <label>Re (mm)<input type="number" step="0.05" data-tf="nose_radius" value="${t.nose_radius}" /></label>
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

  document.getElementById("btnApplyTools").addEventListener("click", async () => {
    const btn = document.getElementById("btnApplyTools");
    try {
      syncToolInputs(box);
      btn.textContent = "Recalculating...";
      await onSaveProjectFn?.();
      btn.textContent = "Applied!";
      setTimeout(() => { btn.textContent = "Apply & Recalc"; }, 1200);
    } catch (err) {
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

function syncToolInputs(box) {
  box.querySelectorAll(".tool-row").forEach((row) => {
    const idx = Number(row.dataset.tidx);
    const t = state.project.tools[idx];
    row.querySelectorAll("[data-tf]").forEach((inp) => { t[inp.dataset.tf] = Number(inp.value); });
    const hSel = row.querySelector(`[data-th="${idx}"]`);
    if (hSel) t.holder_id = hSel.value || null;
  });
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
      .map((s) => {
        const leftPct = Math.max(0, Math.min(100, (Number(s.t_start) / totalT) * 100));
        const widthPct = Math.max(0.8, Math.min(100 - leftPct, (Number(s.duration_sec) / totalT) * 100));
        const tip = `${title} ${s.kind}: ${s.label || s.op_name} (${Number(s.t_start).toFixed(2)}s - ${Number(s.t_end).toFixed(2)}s)`;
        return `<div class="gantt-seg gantt-${escAttr(s.kind)}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%" title="${escAttr(tip)}"></div>`;
      })
      .join("");
    const bLines = barriers
      .map((b) => {
        const xPct = Math.max(0, Math.min(100, (Number(b.t_release) / totalT) * 100));
        return `<div class="gantt-barrier ${b.matched ? "" : "unmatched"}" style="left:${xPct.toFixed(2)}%" title="SYNC ${escAttr(b.sync_code)} @ ${Number(b.t_release).toFixed(2)}s"></div>`;
      })
      .join("");
    const hitMarks = hits
      .map((h) => {
        const lPct = Math.max(0, Math.min(100, (Number(h.t_sec) / totalT) * 100));
        const wPct = Math.max(1.5, Math.min(100 - lPct, ((Number(h.t_end_sec) - Number(h.t_sec)) / totalT) * 100));
        return `<div class="gantt-hit" style="left:${lPct.toFixed(2)}%;width:${wPct.toFixed(2)}%" title="${escAttr(h.message)}"></div>`;
      })
      .join("");
    return `
      <div class="gantt-lane">
        <div class="gantt-lane-lbl mono">${escAttr(title)}</div>
        <div class="gantt-track">${bars}${bLines}${hitMarks}</div>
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
              <div class="mono" style="font-size:10.5px;color:#94a3b8;margin-top:3px">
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
  const box = document.getElementById("simReportBox");
  box.innerHTML = `
    <div class="stat-card">
      <div><strong>Engine:</strong> ${sim.engine}</div>
      <div><strong>Initial Stock:</strong> ${(sim.initial_volume_mm3 / 1000).toFixed(2)} cm³</div>
      <div><strong>Material Removed:</strong> ${(sim.removed_volume_mm3 / 1000).toFixed(2)} cm³ (${sim.removal_percent}%)</div>
      <div><strong>Final Part Volume:</strong> ${(sim.final_volume_mm3 / 1000).toFixed(2)} cm³</div>
      <div><strong>Simulation Frames:</strong> ${frames.length}</div>
    </div>
    ${ganttHtml}
    ${rotaryHtml}
    ${devHtml}
    ${collHtml}
  `;

  box.querySelectorAll(".issue-card").forEach((card) => {
    card.addEventListener("click", () => {
      const idx = Number(card.dataset.issueIdx);
      const issue = sim.collisions[idx];
      if (issue && onJumpToCollisionFn) onJumpToCollisionFn(issue, idx);
    });
  });
}
