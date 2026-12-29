import { getLang } from "./i18n.js";
import { state } from "./state.js";

function _resolveToolHolder(tool) {
  if (!tool) return null;
  if (tool.holder_id) {
    const found = (state.holders || []).find((h) => h.id === tool.holder_id);
    if (found) return found;
  }
  const isRu = getLang() !== "en";
  return {
    id: "DEFAULT",
    name: tool.live_tool
      ? (isRu ? "Цанговый патрон (стандарт)" : "Default Collet Chuck")
      : (isRu ? "Револьверный блок VDI" : "Default Turret Block"),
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

// Единые размеры сборки для чертежа и пространственной модели, в миллиметрах.
export function toolAssembly(tool) {
  const holder = _resolveToolHolder(tool);
  const cat = String(tool.category || "endmill");
  const isTurning = ["turning_rough", "turning_finish", "grooving", "parting", "threading"].includes(cat);

  const d = _safePosNum(tool.diameter, 10, 0.3);
  const fluteL = _safePosNum(tool.flute_length, 24, 4);
  const oal = Math.max(fluteL + 10, _safePosNum(tool.overall_length, 65, 14));
  const gaugeL = _safePosNum(holder.gauge_length_mm, 55, 20);
  const bodyD = _safePosNum(holder.body_diameter_mm, 42, 16);
  const colletD = Math.min(bodyD, _safePosNum(holder.collet_diameter_mm, 26, 10));

  const stickout = isTurning
    ? Math.max(18, Number(tool.holder_size || 25) * 1.4)
    : Math.max(fluteL + 6, Math.round(oal * 0.68 * 10) / 10);
  const totalReach = Math.round((gaugeL + stickout) * 10) / 10;
  const effD = isTurning ? Math.max(8, Number(tool.holder_size || 25)) : d;
  return { holder, cat, isTurning, d, fluteL, gaugeL, bodyD, colletD, stickout, totalReach, effD };
}
