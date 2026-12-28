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
  return `postprocessor=${post}&arc_format=${arcFmt}&retract_mode=${retract}&use_line_numbers=${lineNums}&hsm_smoothing_enabled=${hsmSmooth}`;
}

function escapeHtml(str) {
  return String(str ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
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

export function renderGCodeListing(gcodeText, dialect, meta, frames) {
  state.gcodeText = gcodeText || "";
  const valid = Boolean(meta?.valid);
  const lineCount = Number(meta?.line_count ?? state.gcodeText.split("\n").length);
  const arcsCount = Number(meta?.arcs_count ?? 0);
  const cycles = Array.isArray(meta?.cycles_detected) ? meta.cycles_detected : [];
  const badgeText = localizeBadgeText(meta?.badge, valid);

  const metaEl = document.getElementById("gcodeMeta");
  if (metaEl) {
    metaEl.innerHTML = `
      <span class="${valid ? "ok-tag" : "err-tag"}">${escapeHtml(badgeText)}</span>
      <span class="pill">${escapeHtml(String(dialect || "iso").toUpperCase())}</span>
      <span class="pill">${lineCount} ${escapeHtml(t("unit_lines"))}</span>
      ${arcsCount ? `<span class="pill">${arcsCount} ${escapeHtml(t("unit_arcs"))}</span>` : ""}
      <span class="pill">${escapeHtml(cycles.join(", ") || t("gcode_linear"))}</span>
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

  const lines = state.gcodeText.split("\n");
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
      return `<div class="gc-line ${clickable}${errCls}" data-ln="${ln}" data-frame="${mappedFrame}"${titleAttr}><span class="gc-ln">${String(ln).padStart(3, " ")}</span><span class="gc-code">${escapeHtml(text)}</span></div>`;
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

export async function refreshGCode() {
  if (!state.projectId) return;
  const qs = buildGCodeQueryParams();
  const res = await apiJson(`/api/projects/${state.projectId}/gcode?setup_id=${state.activeSetupId}&${qs}`);
  const s = res.setups[0];
  if (!s) return;

  const frames = state.simPayload?.frames || [];
  if (Array.isArray(s.frame_gcode_lines) && s.frame_gcode_lines.length === frames.length) {
    for (let i = 0; i < frames.length; i++) {
      frames[i].gcode_line = s.frame_gcode_lines[i];
    }
  }

  renderGCodeListing(s.gcode, s.dialect, s.verification, frames);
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
      if (getLang() === "en") {
        const opTag = opDisplay ? ` | Op: ${opDisplay}` : "";
        badge.textContent = `Line ${frame.gcode_line} / ${total}${opTag}`;
      } else {
        const opTag = opDisplay ? ` | Операция: ${opDisplay}` : "";
        badge.textContent = `Строка ${frame.gcode_line} / ${total}${opTag}`;
      }
    }
    if (state.playing || view.offsetParent !== null) {
      cur.scrollIntoView({ block: "nearest" });
    }
  }
}
