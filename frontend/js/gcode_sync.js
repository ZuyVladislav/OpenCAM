/**
 * Synchronous G-Code <-> 3D Simulation Playback Player:
 * - Renders clickable numbered NC lines
 * - Clicking any G-code line jumps the 3D tool & Rust WASM material removal to that exact frame
 * - Playing 3D simulation highlights & scrolls the active G-code line live
 */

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
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

export async function refreshGCode() {
  if (!state.projectId) return;
  const qs = buildGCodeQueryParams();
  const res = await apiJson(`/api/projects/${state.projectId}/gcode?setup_id=${state.activeSetupId}&${qs}`);
  const s = res.setups[0];
  if (!s) return;
  state.gcodeText = s.gcode;

  const v = s.verification;
  document.getElementById("gcodeMeta").innerHTML = `
    <span class="${v.valid ? "ok-tag" : "err-tag"}">${v.valid ? "VERIFIED PASS" : "ERRORS"}</span>
    <span class="pill">${s.dialect.toUpperCase()}</span>
    <span class="pill">${v.line_count} lines</span>
    ${v.arcs_count ? `<span class="pill">${v.arcs_count} arcs</span>` : ""}
    <span class="pill">${v.cycles_detected.join(", ") || "Linear"}</span>
  `;

  // Sync fresh per-operation frame -> G-code line bindings returned by server
  const frames = state.simPayload?.frames || [];
  if (Array.isArray(s.frame_gcode_lines) && s.frame_gcode_lines.length === frames.length) {
    for (let i = 0; i < frames.length; i++) {
      frames[i].gcode_line = s.frame_gcode_lines[i];
    }
  }

  // Build reverse index: gcode_line -> earliest frame index
  state.lineToFrame = new Map();
  for (let i = 0; i < frames.length; i++) {
    const ln = frames[i].gcode_line;
    if (ln != null && !state.lineToFrame.has(ln)) {
      state.lineToFrame.set(ln, i);
    }
  }

  const lines = s.gcode.split("\n");
  const view = document.getElementById("gcodeView");
  view.innerHTML = lines
    .map((text, idx) => {
      const ln = idx + 1;
      const mappedFrame = state.lineToFrame.has(ln) ? state.lineToFrame.get(ln) : "";
      const clickable = mappedFrame !== "" ? "gc-clickable" : "";
      return `<div class="gc-line ${clickable}" data-ln="${ln}" data-frame="${mappedFrame}"><span class="gc-ln">${String(ln).padStart(3, " ")}</span><span class="gc-code">${escapeHtml(text)}</span></div>`;
    })
    .join("");

  view.querySelectorAll(".gc-line").forEach((row) => {
    row.addEventListener("click", () => {
      const fStr = row.dataset.frame;
      if (fStr === "" || !jumpToFrameFn) return;
      state.playing = false;
      const btn = document.getElementById("btnPlay");
      if (btn) btn.textContent = "Play";
      jumpToFrameFn(Number(fStr));
    });
  });

  if (frames.length && frames[state.frameIdx]) {
    highlightActiveGCodeLine(frames[state.frameIdx]);
  }
}

export function highlightActiveGCodeLine(frame) {
  const view = document.getElementById("gcodeView");
  if (!view || !frame?.gcode_line) return;
  const prev = view.querySelector(".gc-line.active-line");
  if (prev) prev.classList.remove("active-line");
  const cur = view.querySelector(`.gc-line[data-ln="${frame.gcode_line}"]`);
  if (cur) {
    cur.classList.add("active-line");
    if (state.playing) {
      cur.scrollIntoView({ block: "nearest" });
    }
  }
}
