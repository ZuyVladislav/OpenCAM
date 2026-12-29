/**
 * Синхронный проигрыватель УП (G-код) <-> 3D-моделирование:
 * - Нумерованный вывод кадров управляющей программы
 * - Клик по кадру переводит 3D-инструмент, активный сегмент и Rust WASM IPW к этой точке
 * - Воспроизведение 3D подсвечивает и прокручивает активную строку G-кода
 */

import { getLang, t, translateOpName } from "./i18n.js";
import { apiJson, state } from "./state.js";

let jumpToFrameFn = null;

export function initGCodeSync(jumpToFrame) {
  jumpToFrameFn = jumpToFrame;
}

export function buildGCodeQueryParams() {
  const post = document.getElementById("postSelect").value;
  const arcFmt = document.getElementById("cfgArcFmt")?.value || "R";
  const retract = document.getElementById("cfgRetract")?.value || "G28";
  const lineNums = document.getElementById("cfgLineNums")?.checked ? "true" : "false";
  const hsmSmooth = document.getElementById("cfgHsmSmooth")?.checked ? "true" : "false";
  const decPt = document.getElementById("pbDecimalPoint")?.checked !== false ? "true" : "false";
  const tcStyle = document.getElementById("pbToolChange")?.value || "auto";
  const coolOn = encodeURIComponent((document.getElementById("pbCoolantOn")?.value ?? "M08").trim());
  const coolOff = encodeURIComponent((document.getElementById("pbCoolantOff")?.value ?? "M09").trim());
  const lineStep = Math.max(1, Number(document.getElementById("pbLineStep")?.value || 10));
  return (
    `postprocessor=${encodeURIComponent(post)}&arc_format=${arcFmt}&retract_mode=${retract}` +
    `&use_line_numbers=${lineNums}&line_number_step=${lineStep}&hsm_smoothing_enabled=${hsmSmooth}` +
    `&force_decimal_point=${decPt}&tool_change_style=${tcStyle}&coolant_on_code=${coolOn}&coolant_off_code=${coolOff}`
  );
}

export function isPostBuilderOpen() {
  const box = document.getElementById("postBuilderBox");
  return Boolean(box && box.style.display !== "none");
}

function parseLinesField(raw) {
  return String(raw || "")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function readPostBuilderConfig() {
  return {
    arc_format: document.getElementById("cfgArcFmt")?.value || "R",
    retract_mode: document.getElementById("cfgRetract")?.value || "G28",
    use_line_numbers: Boolean(document.getElementById("cfgLineNums")?.checked),
    line_number_start: Math.max(1, Number(document.getElementById("pbLineStep")?.value || 10)),
    line_number_step: Math.max(1, Number(document.getElementById("pbLineStep")?.value || 10)),
    hsm_smoothing_enabled: Boolean(document.getElementById("cfgHsmSmooth")?.checked),
    force_decimal_point: document.getElementById("pbDecimalPoint")?.checked !== false,
    tool_change_style: document.getElementById("pbToolChange")?.value || "auto",
    coolant_on_code: (document.getElementById("pbCoolantOn")?.value ?? "M08").trim(),
    coolant_off_code: (document.getElementById("pbCoolantOff")?.value ?? "M09").trim(),
    emit_optional_stop_m01: document.getElementById("pbEmitM01")?.checked !== false,
    program_header_lines: parseLinesField(document.getElementById("pbHeader")?.value),
    program_footer_lines: parseLinesField(document.getElementById("pbFooter")?.value),
  };
}

export function buildPostBuilderDefinition() {
  const dialect = document.getElementById("pbDialect")?.value || "fanuc";
  const rawKey = (document.getElementById("pbKey")?.value || "").trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_");
  const reserved = new Set(["haas", "fanuc", "sinumerik", "heidenhain", "mazak", "okuma", "brother", "syntec", "baltsystem"]);
  const key = rawKey && !reserved.has(rawKey) && /^[a-z]/.test(rawKey) ? rawKey : `${dialect}_shop`;
  const name = (document.getElementById("pbName")?.value || "").trim() || `${dialect.toUpperCase()} (Цеховой)`;
  return {
    key,
    name,
    base_dialect: dialect,
    config: readPostBuilderConfig(),
  };
}

export function populatePostBuilderFromEntry(entry) {
  if (!entry) return;
  const cfg = entry.effective_config || entry.config || {};
  const dialect = entry.base_dialect || entry.key || "fanuc";
  const keyEl = document.getElementById("pbKey");
  const nameEl = document.getElementById("pbName");
  const dialEl = document.getElementById("pbDialect");
  const tcEl = document.getElementById("pbToolChange");
  const cOnEl = document.getElementById("pbCoolantOn");
  const cOffEl = document.getElementById("pbCoolantOff");
  const stepEl = document.getElementById("pbLineStep");
  const decEl = document.getElementById("pbDecimalPoint");
  const m01El = document.getElementById("pbEmitM01");
  const hdrEl = document.getElementById("pbHeader");
  const ftrEl = document.getElementById("pbFooter");

  if (keyEl) keyEl.value = entry.declarative ? entry.key : `${dialect}_shop`;
  if (dialEl && [...dialEl.options].some((o) => o.value === dialect)) dialEl.value = dialect;
  if (nameEl) {
    const baseName = dialEl?.selectedOptions[0]?.textContent || dialect.toUpperCase();
    nameEl.value = entry.declarative ? entry.name : `${baseName} · ${getLang() === "en" ? "Shop" : "Цех"}`;
  }
  if (tcEl) tcEl.value = cfg.tool_change_style || "auto";
  if (cOnEl) cOnEl.value = cfg.coolant_on_code ?? "M08";
  if (cOffEl) cOffEl.value = cfg.coolant_off_code ?? "M09";
  if (stepEl) stepEl.value = String(cfg.line_number_step || 10);
  if (decEl) decEl.checked = cfg.force_decimal_point !== false;
  if (m01El) m01El.checked = cfg.emit_optional_stop_m01 !== false;
  if (hdrEl) hdrEl.value = Array.isArray(cfg.program_header_lines) ? cfg.program_header_lines.join("\n") : "";
  if (ftrEl) ftrEl.value = Array.isArray(cfg.program_footer_lines) ? cfg.program_footer_lines.join("\n") : "";
}

function escapeHtml(str) {
  return String(str ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// Сначала разбираем исходную строку. Экранирование каждого фрагмента ровно
// один раз сохраняет исходный текст, в том числе при импорте произвольной УП.
const blockToken = /;.*|"(?:[^"]|"")*"|(?:CYCLE\d+|TRAORI|TRAFOOF|SUPA)\b|\([^)]*(?:\)|$)|T\s*=\s*"[^"]*"|[GMFSTXYZABCIJKRN][+-]?(?:\d+\.?\d*|\.\d+)|[A-Z_]+/gi;

function formatBlock(text) {
  let html = "", offset = 0, cycle = false;
  for (const { 0: raw, index } of text.matchAll(blockToken)) {
    const token = raw.toUpperCase();
    let kind;
    if (token[0] === ";" || (token[0] === "(" && !cycle)) kind = "comment";
    else if (/^(CYCLE\d+|TRAORI|TRAFOOF)$/.test(token) || /^G(?:7[0-689]|8\d)$/.test(token)) kind = "cycle";
    else if (/^G0?[0-3]$/.test(token)) kind = "motion";
    else if (/^G\d|^SUPA$/.test(token)) kind = "word";
    else if (/^[XYZABCIJKR][+\-.\d]/.test(token)) kind = "axis";
    else if (/^[FS][+\-.\d]/.test(token)) kind = "feed";
    else if (/^[TM][\d=\s]/.test(token)) kind = "mode";
    else if (/^N\d/.test(token)) kind = "number";
    cycle = /^CYCLE\d+$/.test(token);
    html += escapeHtml(text.slice(offset, index));
    const body = kind === "axis" ? `<b>${raw[0]}</b>${escapeHtml(raw.slice(1))}` : escapeHtml(raw);
    html += kind ? `<span class="gc-${kind}">${body}</span>` : body;
    offset = index + raw.length;
  }
  return html + escapeHtml(text.slice(offset));
}

function localizeBadgeText(rawBadge, valid) {
  if (getLang() === "en") return rawBadge || (valid ? "VERIFIED PASS" : "ERRORS");
  if (!rawBadge) return valid ? t("gcode_verified") : t("gcode_errors");
  const up = String(rawBadge).toUpperCase();
  if (up === "VERIFIED PASS") return "УП ПРОВЕРЕНА";
  if (up === "ERRORS") return "ОШИБКИ УП";
  if (up === "BACKPLOT PASS") return "КОНТРОЛЬ УП: OK";
  if (up === "BACKPLOT ERRORS") return "КОНТРОЛЬ УП: ОШИБКИ";
  return rawBadge.replace(/^NESTED\s+/i, "РАСКРОЙ ");
}

export function renderGCodeListing(gcodeText, dialect, meta, frames, isoMeta = null) {
  state.gcodeText = gcodeText || "";
  const valid = Boolean(meta?.valid);
  const lines = state.gcodeText.replace(/\r?\n$/, "").split("\n");
  const lineCount = Number(meta?.line_count ?? lines.length);
  const arcsCount = Number(meta?.arcs_count ?? 0);
  const cycles = Array.isArray(meta?.cycles_detected) ? meta.cycles_detected : [];
  const badgeText = localizeBadgeText(meta?.badge, valid);
  const isoBadgeHtml = isoMeta
    ? `<span id="gcodeIsoBadge" class="${isoMeta.valid ? "ok-tag" : "err-tag"}" title="Независимый ISO-6983 парсер-верификатор">${
        isoMeta.valid ? "ISO-6983: OK" : `ISO-6983: ${isoMeta.error_count} ош.`
      }</span>`
    : "";

  const metaEl = document.getElementById("gcodeMeta");
  if (metaEl) {
    metaEl.innerHTML = `
      <span class="${valid ? "ok-tag" : "err-tag"}">${escapeHtml(badgeText)}</span>
      ${isoBadgeHtml}
      <span class="pill">${escapeHtml(String(dialect || "iso").toUpperCase())}</span>
      <span class="pill">${lineCount} ${escapeHtml(t("unit_lines"))}</span>
      ${arcsCount ? `<span class="pill">${arcsCount} ${escapeHtml(t("unit_arcs"))}</span>` : ""}
      <span class="pill gc-cycles">${escapeHtml(cycles.join(", ") || t("gcode_linear"))}</span>
    `;
  }

  // Обратный индекс: номер строки G-кода -> индекс первого кадра симуляции
  state.lineToFrame = new Map();
  const flist = Array.isArray(frames) ? frames : [];
  for (let i = 0; i < flist.length; i++) {
    const ln = flist[i].gcode_line;
    if (ln != null && !state.lineToFrame.has(ln)) {
      state.lineToFrame.set(ln, i);
    }
  }

  // Карта диагностических сообщений по строкам
  const issueByLine = new Map();
  const issues = Array.isArray(meta?.issues) ? meta.issues : [];
  for (const iss of issues) {
    if (iss?.line != null) {
      const ln = Number(iss.line);
      const prev = issueByLine.get(ln);
      const msg = `${iss.code || "ОШИБКА"}: ${iss.message || ""}`;
      issueByLine.set(ln, prev ? `${prev} | ${msg}` : msg);
    }
  }

  const view = document.getElementById("gcodeView");
  if (!view) return;
  view.innerHTML = lines
    .map((text, idx) => {
      const ln = idx + 1;
      const mappedFrame = state.lineToFrame.has(ln) ? state.lineToFrame.get(ln) : "";
      const clickable = mappedFrame !== "" ? "gc-clickable" : "";
      const errMsg = issueByLine.get(ln);
      const errCls = errMsg ? " gc-error" : "";
      const titleAttr = errMsg ? ` title="${escapeHtml(errMsg)}"` : "";
      return `<div class="gc-line ${clickable}${errCls}" data-ln="${ln}" data-frame="${mappedFrame}"${titleAttr}><span class="gc-ln">${String(ln).padStart(3, " ")}</span><span class="gc-code">${formatBlock(text)}</span></div>`;
    })
    .join("");

  view.querySelectorAll(".gc-line").forEach((row) => {
    row.addEventListener("click", () => {
      const fStr = row.dataset.frame;
      if (fStr === "" || !jumpToFrameFn) return;
      state.playing = false;
      const btn = document.getElementById("btnPlay");
      if (btn) {
        btn.textContent = t("btn_play");
        btn.classList.remove("is-playing");
      }
      jumpToFrameFn(Number(fStr));
    });
  });

  if (flist.length && flist[state.frameIdx]) {
    highlightActiveGCodeLine(flist[state.frameIdx]);
  }
}

let listingRevision = 0;

export async function previewPostBuilderGCode() {
  if (!state.projectId) return;
  const dialect = document.getElementById("pbDialect")?.value || document.getElementById("postSelect")?.value || "fanuc";
  const cfg = readPostBuilderConfig();
  const revision = ++listingRevision;
  const res = await apiJson(`/api/projects/${state.projectId}/gcode/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      setup_id: state.activeSetupId,
      base_dialect: dialect,
      post_config: cfg,
    }),
  });
  if (revision !== listingRevision) return;
  const frames = state.simPayload?.frames || [];
  if (Array.isArray(res.frame_gcode_lines) && res.frame_gcode_lines.length === frames.length) {
    for (let i = 0; i < frames.length; i++) {
      frames[i].gcode_line = res.frame_gcode_lines[i];
    }
  }
  renderGCodeListing(res.gcode, res.dialect, res.verification, frames, res.iso_verification);
}

export async function refreshGCode() {
  if (!state.projectId) return;
  if (isPostBuilderOpen()) {
    await previewPostBuilderGCode();
    return;
  }
  const qs = buildGCodeQueryParams();
  const revision = ++listingRevision;
  const res = await apiJson(`/api/projects/${state.projectId}/gcode?setup_id=${state.activeSetupId}&${qs}`);
  const s = res.setups[0];
  if (!s) return;

  if (revision !== listingRevision) return;
  const frames = state.simPayload?.frames || [];
  if (Array.isArray(s.frame_gcode_lines) && s.frame_gcode_lines.length === frames.length) {
    for (let i = 0; i < frames.length; i++) {
      frames[i].gcode_line = s.frame_gcode_lines[i];
    }
  }

  renderGCodeListing(s.gcode, s.dialect, s.verification, frames, s.iso_verification);
}

export function highlightActiveGCodeLine(frame) {
  const view = document.getElementById("gcodeView");
  const badge = document.getElementById("gcodeLineBadge");
  if (!view || !frame?.gcode_line) return;
  const prev = view.querySelector(".gc-line.active-line");
  if (prev) prev.classList.remove("active-line");
  const cur = view.querySelector(`.gc-line[data-ln="${frame.gcode_line}"]`);
  if (cur) {
    cur.classList.add("active-line");
    if (badge) {
      const total = view.querySelectorAll(".gc-line").length;
      const opDisplay = frame.op_name ? translateOpName(frame.op_name) : (frame.op_id || "");
      badge.title = opDisplay;
      if (getLang() === "en") {
        const opTag = opDisplay ? ` | Op: ${opDisplay}` : "";
        badge.textContent = `Line ${frame.gcode_line} / ${total}${opTag}`;
      } else {
        const opTag = opDisplay ? `  ·  ${opDisplay.replace("3+2 Наклонная грань", "3+2 Грань")}` : "";
        badge.textContent = `Строка ${frame.gcode_line} / ${total}${opTag}`;
      }
    }
    if (state.playing || view.offsetParent !== null) {
      cur.scrollIntoView({ block: "nearest" });
    }
  }
}
